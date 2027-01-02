//! Reusable native `objc2-metal` MSL matvec, batch-matvec, and fused SwiGLU/GeGLU library.
//!
//! Adapted from Magnitude (`magnitudedev/magnitude`, Apache-2.0):
//! * `inference/seismic/native-library/metal/gemv.h:369-470` — simdgroup GEMV
//!   (`LANES ∈ {8, 16, 32}`, zero threadgroup barriers in the K-loop, `simd_sum` /
//!   `simd_shuffle_xor` butterfly reduction, single per-block header load).
//! * `inference/seismic/native-library/metal/projection.h:5543-5922` — multi-row `matvec_batch`
//!   keeping each decoded weight block in registers across up to 8 activation rows (`nr <= 8`).
//! * `inference/seismic/native-library/metal/packets.h:127-147` — exact `byte_floats` /
//!   `unsigned_bytes` (`| 0x64006400u`) unpacking primitive.
//! * `inference/seismic/backends/metal/src/profile.rs:522-545` — safe-math MSL compilation via
//!   [`crate::metal_concurrent::compile_safe_msl_library`] (`MTLMathMode::Safe` + `Precise`).
//!
//! Decodes directly from raw GGUF AoS blocks with zero repacking across the 14 formats used by
//! the priority model roster: `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, `Q3_K`, `Q4_0`, `Q5_0`, `Q5_1`,
//! `Q8_0`, `IQ4_NL`, `MXFP4`, `BF16`, `F16`, and `F32`.
//!
//! Every MSL kernel uses scalar `uint tid [[thread_index_in_threadgroup]]` alongside
//! `uint3 wg [[threadgroup_position_in_grid]]` (never `[[thread_position_in_threadgroup]]`).

use bytemuck::{Pod, Zeroable};
use tllm_gguf::GgmlType;

#[cfg(target_os = "macos")]
use anyhow::{bail, Result};
#[cfg(target_os = "macos")]
use objc2::rc::Retained;
#[cfg(target_os = "macos")]
use objc2::runtime::ProtocolObject;
#[cfg(target_os = "macos")]
use objc2_metal::{MTLBuffer, MTLComputePipelineState, MTLDevice, MTLLibrary};

#[cfg(target_os = "macos")]
use crate::metal_concurrent::{
    compile_fast_msl_library, compile_safe_msl_library, create_compute_pipeline, ConcurrentEncoder,
};

/// Maximum activation rows handled per threadgroup in the multi-row batch kernels.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) const BATCH_ROWS: usize = 8;

/// Number of `u32` words per `mul_mat_id` job record:
/// `[expert_id, count (1..=8), x_row[0..8], out_slot[0..8]]`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) const MMI_JOB_STRIDE: usize = 18;

/// All 14 GGUF formats covered by the reusable native Metal MSL matvec library.
pub(crate) const SUPPORTED_TYPES: [GgmlType; 14] = [
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::Q4_0,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::IQ4NL,
    GgmlType::MXFP4,
    GgmlType::BF16,
    GgmlType::F16,
    GgmlType::F32,
];

/// Inline parameter block (`[[buffer(3)]]`) for matvec and batch-matvec kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MatvecParams {
    pub n_in: u32,
    pub n_out: u32,
    pub n_rows: u32,
    pub byte_off: u32,
    pub out_off: u32,
    pub row_bytes: u32,
    /// `0` = linear, `1` = fused `relu2` (`max(v, 0)^2`).
    pub epilogue: u32,
    /// Cross-TG Split-K factor (`<= 1` = no split-K).
    pub k_splits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct SplitKReduceParams {
    pub total: u32,
    pub k_splits: u32,
    pub out_off: u32,
    pub epilogue: u32,
}

/// Inline parameter block (`[[buffer(4)]]`) for 3-D expert `mul_mat_id` kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MulMatIdParams {
    pub n_in: u32,
    pub n_out: u32,
    pub n_groups: u32,
    pub byte_off: u32,
    pub row_bytes: u32,
    pub exp_stride_bytes: u32,
    /// `0` = linear, `1` = fused `relu2` (`max(v, 0)^2`).
    pub epilogue: u32,
    pub _p: u32,
}

/// Inline parameter block (`[[buffer(4)]]`) for fused gate+up+activation kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GateUpParams {
    pub n_in: u32,
    pub n_out: u32,
    pub n_rows: u32,
    pub byte_off_g: u32,
    pub byte_off_u: u32,
    pub out_off: u32,
    pub row_bytes: u32,
    /// `0` = SiLU (`SwiGLU`), `1` = GeLU-tanh (`GeGLU`).
    pub act: u32,
}

/// Fused activation kind for `gate_up` kernels.
#[cfg(target_os = "macos")]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateUpAct {
    Silu = 0,
    Gelu = 1,
}

/// Kernel name slug for a supported [`GgmlType`].
pub(crate) fn type_slug(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q4K => "q4k",
        GgmlType::Q5K => "q5k",
        GgmlType::Q6K => "q6k",
        GgmlType::Q2K => "q2k",
        GgmlType::Q3K => "q3k",
        GgmlType::Q4_0 => "q4_0",
        GgmlType::Q5_0 => "q5_0",
        GgmlType::Q5_1 => "q5_1",
        GgmlType::Q8_0 => "q8_0",
        GgmlType::IQ4NL => "iq4nl",
        GgmlType::MXFP4 => "mxfp4",
        GgmlType::BF16 => "bf16",
        GgmlType::F16 => "f16",
        GgmlType::F32 => "f32",
        _ => return None,
    })
}

/// Byte stride of one row of `n_in` elements in `ty`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[inline]
pub(crate) fn row_bytes_for(ty: GgmlType, n_in: usize) -> usize {
    ty.bytes_for(n_in as u64)
}

/// Whether `(ty, n_in, byte_off)` satisfies the alignment and block-size preconditions of the
/// native MSL matvec kernels.
///
/// `F32` accepts any `n_in > 0` with `byte_off % 4 == 0` (routing unaligned shapes to the scalar
/// fallback kernel automatically).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn is_supported_type(ty: GgmlType, n_in: usize, byte_off: u64) -> bool {
    if n_in == 0 {
        return false;
    }
    match ty {
        GgmlType::Q4K | GgmlType::Q5K => n_in.is_multiple_of(256) && byte_off.is_multiple_of(16),
        GgmlType::Q2K => n_in.is_multiple_of(256) && byte_off.is_multiple_of(4),
        GgmlType::Q6K | GgmlType::Q3K => n_in.is_multiple_of(256) && byte_off.is_multiple_of(2),
        GgmlType::Q8_0 | GgmlType::Q5_1 => n_in.is_multiple_of(32) && byte_off.is_multiple_of(4),
        GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::IQ4NL => n_in.is_multiple_of(32) && byte_off.is_multiple_of(2),
        GgmlType::MXFP4 => n_in.is_multiple_of(32),
        GgmlType::BF16 | GgmlType::F16 => n_in.is_multiple_of(4) && byte_off.is_multiple_of(4),
        GgmlType::F32 => byte_off.is_multiple_of(4),
        _ => false,
    }
}

/// Select `(lanes_per_row, rows_per_threadgroup)` for single-row (`B=1`) matvec and gate+up.
///
/// Always returns `lanes ∈ {8, 16, 32}` and `rows_per_tg = 128 / lanes ∈ {16, 8, 4}`.
/// On Apple Silicon (e.g. 76-core M2 Ultra), 256-element K-quant super-blocks at `n_in = 2560`
/// (10 blocks) suffer 33% tail waste under `l32`; `l8` gives balanced iterations, 16 rows/TG, and
/// coalesced reads.
pub(crate) fn select_lanes(ty: GgmlType, n_in: usize, n_out: usize) -> (usize, usize) {
    let n_blocks = match ty {
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q2K | GgmlType::Q3K => n_in / 256,
        GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 | GgmlType::IQ4NL | GgmlType::MXFP4 => {
            n_in / 32
        }
        GgmlType::BF16 | GgmlType::F16 => n_in / 8,
        GgmlType::F32 => n_in / 4,
        _ => 1,
    };
    if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q2K | GgmlType::Q3K) && n_out >= 1024 {
        return (8, 16);
    }
    if ty == GgmlType::Q8_0 && n_blocks >= 16 && !n_blocks.is_multiple_of(32) && n_blocks.is_multiple_of(16) {
        return (16, 8);
    }
    if n_in >= 2048 && n_blocks >= 8 {
        (32, 4)
    } else if n_in >= 1024 && n_blocks >= 4 {
        (16, 8)
    } else {
        (8, 16)
    }
}

#[cfg(target_os = "macos")]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct TypePipes {
    l8: usize,
    l16: usize,
    l32: usize,
    batch: usize,
    gu_l8: usize,
    gu_l16: usize,
    gu_l32: usize,
    gu_batch: usize,
    mmi_l8: usize,
    mmi_b8: usize,
}

#[cfg(target_os = "macos")]
impl TypePipes {
    #[inline]
    fn for_lanes(&self, lanes: usize) -> usize {
        match lanes {
            8 => self.l8,
            16 => self.l16,
            _ => self.l32,
        }
    }

    #[inline]
    #[allow(dead_code)]
    fn gu_for_lanes(&self, lanes: usize) -> usize {
        match lanes {
            8 => self.gu_l8,
            16 => self.gu_l16,
            _ => self.gu_l32,
        }
    }
}

/// Compiled `MTLComputePipelineState` table for all 14 GGUF formats (macOS only).
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
struct MmaPipes {
    m8: usize,
    m16: usize,
    m32: usize,
    m32_n32: usize,
}

#[cfg(target_os = "macos")]
pub(crate) struct MatvecPipelines {
    all: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    by_type: [TypePipes; 14],
    q4k_l8_r2: usize,
    q4k_l16_r2_s2: usize,
    q5k_l8_r2: usize,
    q6k_llama_r2: usize,
    q8_0_l8_r2_s4: usize,
    q8_0_v4_r2_s2: usize,
    q8_0_v4_r4_s2: usize,
    q5_0_l8_r2: usize,
    q5_1_l8_r2: usize,
    q5_0_v4_r4_s2: usize,
    q5_1_v4_r4_s2: usize,
    q4k_mmi_r2: usize,
    q5_0_mmi_r2: usize,
    q5_1_mmi_r2: usize,
    q8_0_mmi_r2: usize,
    q5_0_mmi_v4_r4_s2: usize,
    q5_1_mmi_v4_r4_s2: usize,
    q5_0_mmi_b8_fast: usize,
    q5_1_mmi_b8_fast: usize,
    q4k_mma: MmaPipes,
    q6k_mma: MmaPipes,
    q5_0_mma: MmaPipes,
    q5_1_mma: MmaPipes,
    q8_0_mma: MmaPipes,
    splitk_reduce: usize,
    f32_scalar: usize,
    f32_scalar_batch: usize,
    f32_scalar_mmi: usize,
    f32_scalar_mmi_b8: usize,
    #[allow(dead_code)]
    f32_scalar_gu: usize,
    #[allow(dead_code)]
    f32_scalar_gu_batch: usize,
}

#[cfg(target_os = "macos")]
impl MatvecPipelines {
    fn add_pipe(
        device: &ProtocolObject<dyn MTLDevice>,
        lib: &ProtocolObject<dyn MTLLibrary>,
        all: &mut Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        entry: &str,
    ) -> Result<usize> {
        let pipe = create_compute_pipeline(device, lib, entry)?;
        let width = pipe.threadExecutionWidth();
        if width != 32 {
            bail!("metal_matvec: unexpected threadExecutionWidth {width} for '{entry}' (expected 32)");
        }
        let idx = all.len();
        all.push(pipe);
        Ok(idx)
    }

    fn slot_of(ty: GgmlType) -> Option<usize> {
        SUPPORTED_TYPES.iter().position(|&t| t == ty)
    }

    #[inline]
    fn get(&self, idx: usize) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.all[idx]
    }
}

/// Compile the reusable native Metal MSL matvec library using dual libraries:
/// * `compile_fast_msl_library` (`MTLMathMode::Fast`) for pure linear GEMV, `R=2`, batch, and
///   `mul_mat_id` (with optional `relu2`) kernels.
/// * `compile_safe_msl_library` (`MTLMathMode::Safe` + `Precise`) for nonlinear `gate_up` kernels.
#[cfg(target_os = "macos")]
pub(crate) fn compile_matvec_library(device: &ProtocolObject<dyn MTLDevice>) -> Result<MatvecPipelines> {
    let fast_lib = compile_fast_msl_library(device, &build_matvec_fast_msl())?;
    let safe_lib = compile_safe_msl_library(device, &build_matvec_safe_msl())?;
    let mut all = Vec::with_capacity(SUPPORTED_TYPES.len() * 10 + 48);
    let mut slots = Vec::with_capacity(SUPPORTED_TYPES.len());
    for ty in SUPPORTED_TYPES {
        let slug = type_slug(ty).expect("SUPPORTED_TYPES entries have slugs");
        let p = format!("mmv_{slug}");
        slots.push(TypePipes {
            l8: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("{p}_l8"))?,
            l16: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("{p}_l16"))?,
            l32: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("{p}_l32"))?,
            batch: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("{p}_batch"))?,
            gu_l8: MatvecPipelines::add_pipe(device, &safe_lib, &mut all, &format!("{p}_gu_l8"))?,
            gu_l16: MatvecPipelines::add_pipe(device, &safe_lib, &mut all, &format!("{p}_gu_l16"))?,
            gu_l32: MatvecPipelines::add_pipe(device, &safe_lib, &mut all, &format!("{p}_gu_l32"))?,
            gu_batch: MatvecPipelines::add_pipe(device, &safe_lib, &mut all, &format!("{p}_gu_batch"))?,
            mmi_l8: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("{p}_mmi_l8"))?,
            mmi_b8: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("{p}_mmi_b8"))?,
        });
    }
    let by_type: [TypePipes; 14] =
        slots.try_into().unwrap_or_else(|_| unreachable!("SUPPORTED_TYPES has exactly 14 entries"));
    let q4k_l8_r2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q4k_l8_r2")?;
    let q4k_l16_r2_s2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q4k_l16_r2_s2")?;
    let q5k_l8_r2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5k_l8_r2")?;
    let q6k_llama_r2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q6k_llama_r2")?;
    let q8_0_l8_r2_s4 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q8_0_l8_r2_s4")?;
    let q8_0_v4_r2_s2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q8_0_v4_r2_s2")?;
    let q8_0_v4_r4_s2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q8_0_v4_r4_s2")?;
    let q5_0_l8_r2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_0_l8_r2")?;
    let q5_1_l8_r2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_1_l8_r2")?;
    let q5_0_v4_r4_s2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_0_v4_r4_s2")?;
    let q5_1_v4_r4_s2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_1_v4_r4_s2")?;
    let q4k_mmi_r2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q4k_mmi_l8_r2")?;
    let q5_0_mmi_r2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_0_mmi_l8_r2")?;
    let q5_1_mmi_r2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_1_mmi_l8_r2")?;
    let q8_0_mmi_r2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q8_0_mmi_l8_r2")?;
    let q5_0_mmi_v4_r4_s2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_0_mmi_v4_r4_s2")?;
    let q5_1_mmi_v4_r4_s2 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_1_mmi_v4_r4_s2")?;
    let q5_0_mmi_b8_fast = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_0_mmi_b8_fast")?;
    let q5_1_mmi_b8_fast = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_q5_1_mmi_b8_fast")?;
    let mut add_mma = |slug: &str| -> Result<MmaPipes> {
        Ok(MmaPipes {
            m8: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("mmv_mma_{slug}_m8"))?,
            m16: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("mmv_mma_{slug}_m16"))?,
            m32: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("mmv_mma_{slug}_m32"))?,
            m32_n32: MatvecPipelines::add_pipe(device, &fast_lib, &mut all, &format!("mmv_mma_{slug}_m32_n32"))?,
        })
    };
    let q4k_mma = add_mma("q4k")?;
    let q6k_mma = add_mma("q6k")?;
    let q5_0_mma = add_mma("q5_0")?;
    let q5_1_mma = add_mma("q5_1")?;
    let q8_0_mma = add_mma("q8_0")?;
    let splitk_reduce = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_splitk_reduce")?;
    let f32_scalar = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_f32_scalar")?;
    let f32_scalar_batch = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_f32_scalar_batch")?;
    let f32_scalar_mmi = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_f32_scalar_mmi")?;
    let f32_scalar_mmi_b8 = MatvecPipelines::add_pipe(device, &fast_lib, &mut all, "mmv_f32_scalar_mmi_b8")?;
    let f32_scalar_gu = MatvecPipelines::add_pipe(device, &safe_lib, &mut all, "mmv_f32_scalar_gu")?;
    let f32_scalar_gu_batch = MatvecPipelines::add_pipe(device, &safe_lib, &mut all, "mmv_f32_scalar_gu_batch")?;
    Ok(MatvecPipelines {
        all,
        by_type,
        q4k_l8_r2,
        q4k_l16_r2_s2,
        q5k_l8_r2,
        q6k_llama_r2,
        q8_0_l8_r2_s4,
        q8_0_v4_r2_s2,
        q8_0_v4_r4_s2,
        q5_0_l8_r2,
        q5_1_l8_r2,
        q5_0_v4_r4_s2,
        q5_1_v4_r4_s2,
        q4k_mmi_r2,
        q5_0_mmi_r2,
        q5_1_mmi_r2,
        q8_0_mmi_r2,
        q5_0_mmi_v4_r4_s2,
        q5_1_mmi_v4_r4_s2,
        q5_0_mmi_b8_fast,
        q5_1_mmi_b8_fast,
        q4k_mma,
        q6k_mma,
        q5_0_mma,
        q5_1_mma,
        q8_0_mma,
        splitk_reduce,
        f32_scalar,
        f32_scalar_batch,
        f32_scalar_mmi,
        f32_scalar_mmi_b8,
        f32_scalar_gu,
        f32_scalar_gu_batch,
    })
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_matvec_inner(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    w: &ProtocolObject<dyn MTLBuffer>,
    w_bind_off: usize,
    w_rem_off: u32,
    x: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    out: &ProtocolObject<dyn MTLBuffer>,
    out_off: usize,
    n_in: usize,
    n_out: usize,
    epilogue: u32,
) -> Result<()> {
    if n_out == 0 {
        return Ok(());
    }
    let abs_off = w_bind_off as u64 + w_rem_off as u64;
    if !is_supported_type(ty, n_in, abs_off) {
        bail!("metal_matvec: unsupported matvec shape/alignment ({ty:?}, n_in={n_in}, off={abs_off})");
    }
    let Some(slot) = MatvecPipelines::slot_of(ty) else {
        bail!("metal_matvec: unsupported weight type {ty:?}");
    };
    let (pipe_idx, rows_per_tg, tg_size) = if ty == GgmlType::F32
        && (!n_in.is_multiple_of(4) || !abs_off.is_multiple_of(16) || !x_off.is_multiple_of(16))
    {
        (pipes.f32_scalar, 4, 128)
    } else if ty == GgmlType::Q8_0 && n_out >= 8192 && n_out.is_multiple_of(2) {
        (pipes.q8_0_l8_r2_s4, 32, 128)
    } else if ty == GgmlType::Q8_0 && n_out >= 512 && n_in >= 512 {
        (pipes.q8_0_v4_r4_s2, 8, 64)
    } else if ty == GgmlType::Q8_0 && n_out >= 256 && n_out.is_multiple_of(2) && n_in >= 512 {
        (pipes.q8_0_v4_r2_s2, 4, 64)
    } else if ty == GgmlType::Q6K && n_in >= 512 && n_out >= 2048 && n_out.is_multiple_of(2) {
        (pipes.q6k_llama_r2, 4, 64)
    } else if ty == GgmlType::Q4K && n_out >= 16384 && n_out.is_multiple_of(2) {
        (pipes.q4k_l8_r2, 32, 128)
    } else if ty == GgmlType::Q4K && n_out >= 512 && n_out.is_multiple_of(2) && n_in.is_multiple_of(512) {
        (pipes.q4k_l16_r2_s2, 8, 64)
    } else if ty == GgmlType::Q4K && n_out >= 2048 && n_out.is_multiple_of(2) {
        (pipes.q4k_l8_r2, 32, 128)
    } else if ty == GgmlType::Q5K && n_out >= 16384 && n_out.is_multiple_of(2) {
        (pipes.q5k_l8_r2, 32, 128)
    } else if ty == GgmlType::Q5_0 && n_out >= 128 && n_in >= 256 {
        (pipes.q5_0_v4_r4_s2, 8, 64)
    } else if ty == GgmlType::Q5_1 && n_out >= 128 && n_in >= 256 {
        (pipes.q5_1_v4_r4_s2, 8, 64)
    } else if ty == GgmlType::Q5_0 && n_out >= 2048 && n_out.is_multiple_of(2) {
        (pipes.q5_0_l8_r2, 32, 128)
    } else if ty == GgmlType::Q5_1 && n_out >= 2048 && n_out.is_multiple_of(2) {
        (pipes.q5_1_l8_r2, 32, 128)
    } else {
        let (lanes, rpt) = select_lanes(ty, n_in, n_out);
        (pipes.by_type[slot].for_lanes(lanes), rpt, 128)
    };
    let params = MatvecParams {
        n_in: n_in as u32,
        n_out: n_out as u32,
        n_rows: 1,
        byte_off: w_rem_off,
        out_off: out_off as u32,
        row_bytes: row_bytes_for(ty, n_in) as u32,
        epilogue,
        k_splits: 1,
    };
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees Metal buffer lifetimes and bounds
    unsafe {
        ce.dispatch_threadgroups(
            pipes.get(pipe_idx),
            &[(w, w_bind_off), (x, x_off), (out, 0)],
            Some((bytemuck::bytes_of(&params), 3)),
            (n_out.div_ceil(rows_per_tg), 1, 1),
            (tg_size, 1, 1),
        )
    }
}

/// Dispatch single-row (`B=1`) matvec: `out[out_off..out_off+n_out] = W * x[x_off..x_off+n_in]`.
///
/// # Safety
///
/// Caller must ensure `w`, `x`, and `out` outlive the command buffer, offsets satisfy Metal buffer
/// alignment requirements (`x_off` 16-byte aligned for vectorized paths, `w_bind_off` 256-byte
/// aligned), and slices are in bounds.
#[cfg(target_os = "macos")]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_matvec(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    w: &ProtocolObject<dyn MTLBuffer>,
    w_bind_off: usize,
    w_rem_off: u32,
    x: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    out: &ProtocolObject<dyn MTLBuffer>,
    out_off: usize,
    n_in: usize,
    n_out: usize,
) -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — forwards caller preconditions
    unsafe { dispatch_matvec_inner(ce, pipes, ty, w, w_bind_off, w_rem_off, x, x_off, out, out_off, n_in, n_out, 0) }
}

/// Dispatch multi-row matvec: `out[out_off + r * n_out + o] = dot(W[o, :], x[r, :])` for `r < n_rows`.
///
/// Automatically delegates `n_rows == 1` to [`dispatch_matvec`]. For `n_rows >= 2`, each weight
/// block is decoded once and reused across up to [`BATCH_ROWS`] (8) activation rows.
///
/// # Safety
///
/// Same preconditions as [`dispatch_matvec`].
#[cfg(target_os = "macos")]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_matvec_batch(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    w: &ProtocolObject<dyn MTLBuffer>,
    w_bind_off: usize,
    w_rem_off: u32,
    x: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    out: &ProtocolObject<dyn MTLBuffer>,
    out_off: usize,
    n_in: usize,
    n_out: usize,
    n_rows: usize,
) -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — forwards caller preconditions
    unsafe {
        dispatch_matvec_batch_epilogue(
            ce, pipes, ty, w, w_bind_off, w_rem_off, x, x_off, out, out_off, n_in, n_out, n_rows, 0,
        )
    }
}

/// Dispatch single- or multi-row matvec with optional fused `relu2` (`epilogue = 1`) epilogue.
///
/// # Safety
///
/// Same preconditions as [`dispatch_matvec`].
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_matvec_batch_epilogue(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    w: &ProtocolObject<dyn MTLBuffer>,
    w_bind_off: usize,
    w_rem_off: u32,
    x: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    out: &ProtocolObject<dyn MTLBuffer>,
    out_off: usize,
    n_in: usize,
    n_out: usize,
    n_rows: usize,
    epilogue: u32,
) -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — forwards caller preconditions
    unsafe {
        dispatch_matvec_batch_splitk(
            ce, pipes, ty, w, w_bind_off, w_rem_off, x, x_off, out, out_off, n_in, n_out, n_rows, epilogue, None, 0,
        )
    }
}

/// Dispatch single- or multi-row matvec with optional fused `relu2` epilogue and cross-TG Split-K
/// MMA when `splitk_buf` is provided and `gx * gz` would under-saturate a dual-die Apple GPU.
///
/// # Safety
///
/// Same preconditions as [`dispatch_matvec`]; if `splitk_buf` is `Some`, it must hold at least
/// `splitk_cap_floats` `f32` elements and outlive the command buffer.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_matvec_batch_splitk(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    w: &ProtocolObject<dyn MTLBuffer>,
    w_bind_off: usize,
    w_rem_off: u32,
    x: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    out: &ProtocolObject<dyn MTLBuffer>,
    out_off: usize,
    n_in: usize,
    n_out: usize,
    n_rows: usize,
    epilogue: u32,
    splitk_buf: Option<&ProtocolObject<dyn MTLBuffer>>,
    splitk_cap_floats: usize,
) -> Result<()> {
    if n_out == 0 || n_rows == 0 {
        return Ok(());
    }
    if n_rows == 1 {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — forwards caller preconditions
        return unsafe {
            dispatch_matvec_inner(
                ce, pipes, ty, w, w_bind_off, w_rem_off, x, x_off, out, out_off, n_in, n_out, epilogue,
            )
        };
    }
    let abs_off = w_bind_off as u64 + w_rem_off as u64;
    if !is_supported_type(ty, n_in, abs_off) {
        bail!("metal_matvec: unsupported batch matvec shape/alignment ({ty:?}, n_in={n_in}, off={abs_off})");
    }
    let Some(slot) = MatvecPipelines::slot_of(ty) else {
        bail!("metal_matvec: unsupported weight type {ty:?}");
    };
    let mma_choice = if n_in.is_multiple_of(64) && n_out >= 256 {
        match ty {
            GgmlType::Q4K => Some(pipes.q4k_mma),
            GgmlType::Q6K => Some(pipes.q6k_mma),
            GgmlType::Q5_0 => Some(pipes.q5_0_mma),
            GgmlType::Q5_1 => Some(pipes.q5_1_mma),
            GgmlType::Q8_0 => Some(pipes.q8_0_mma),
            _ => None,
        }
    } else {
        None
    };
    let (pipe_idx, rows_per_tg, z_rows, can_splitk) = if let Some(mp) = mma_choice {
        if n_rows > 16 {
            if n_out <= 4096 {
                (mp.m32_n32, 32, 32, true)
            } else {
                (mp.m32, 64, 32, false)
            }
        } else if n_rows > 8 {
            (mp.m16, 64, 16, false)
        } else {
            (mp.m8, 32, 8, true)
        }
    } else if ty == GgmlType::F32
        && (!n_in.is_multiple_of(4) || !abs_off.is_multiple_of(16) || !x_off.is_multiple_of(16))
    {
        (pipes.f32_scalar_batch, 4, BATCH_ROWS, false)
    } else {
        (pipes.by_type[slot].batch, BATCH_ROWS, BATCH_ROWS, false)
    };
    let gx = n_out.div_ceil(rows_per_tg);
    let gz = n_rows.div_ceil(z_rows);
    let n_steps = n_in / 64;
    let total = n_rows * n_out;
    let k_splits = if can_splitk && splitk_buf.is_some() && n_steps >= 8 && gx * gz < 304 {
        let want = 304usize.div_ceil(gx * gz).clamp(1, 8);
        let max_fit = (splitk_cap_floats / total.max(1)).min(n_steps / 2);
        want.min(max_fit).max(1)
    } else {
        1
    };
    if k_splits > 1 {
        let sk_buf = splitk_buf.unwrap();
        let params = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: n_rows as u32,
            byte_off: w_rem_off,
            out_off: 0,
            row_bytes: row_bytes_for(ty, n_in) as u32,
            epilogue: 0,
            k_splits: k_splits as u32,
        };
        let rprm =
            SplitKReduceParams { total: total as u32, k_splits: k_splits as u32, out_off: out_off as u32, epilogue };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees Metal buffer lifetimes and bounds
        unsafe {
            ce.dispatch_threadgroups(
                pipes.get(pipe_idx),
                &[(w, w_bind_off), (x, x_off), (sk_buf, 0)],
                Some((bytemuck::bytes_of(&params), 3)),
                (gx, k_splits, gz),
                (128, 1, 1),
            )?;
            ce.barrier();
            ce.dispatch_threadgroups(
                pipes.get(pipes.splitk_reduce),
                &[(sk_buf, 0), (out, 0)],
                Some((bytemuck::bytes_of(&rprm), 2)),
                (total.div_ceil(256), 1, 1),
                (256, 1, 1),
            )
        }
    } else {
        let params = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: n_rows as u32,
            byte_off: w_rem_off,
            out_off: out_off as u32,
            row_bytes: row_bytes_for(ty, n_in) as u32,
            epilogue,
            k_splits: 1,
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees Metal buffer lifetimes and bounds
        unsafe {
            ce.dispatch_threadgroups(
                pipes.get(pipe_idx),
                &[(w, w_bind_off), (x, x_off), (out, 0)],
                Some((bytemuck::bytes_of(&params), 3)),
                (gx, 1, gz),
                (128, 1, 1),
            )
        }
    }
}

/// X-grid threadgroup count for `mmv_{slug}_mmi_b8` (used by `nemh_group_jobs` to write indirect
/// dispatch arguments).
#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn mul_mat_id_batch_gx(ty: GgmlType, n_in: usize, n_out: usize, abs_off: u64) -> usize {
    let rpt = if ty == GgmlType::F32 && (!n_in.is_multiple_of(4) || !abs_off.is_multiple_of(16)) { 4 } else { 8 };
    n_out.div_ceil(rpt)
}

/// Dispatch single-row-per-job (`nr == 1`, `m == 1` decode) 3-D expert `mul_mat_id` with optional
/// fused `relu2` (`epilogue = 1`) epilogue.
///
/// # Safety
///
/// Caller must ensure buffers outlive the command buffer and job indices are in bounds.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_mul_mat_id(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    w: &ProtocolObject<dyn MTLBuffer>,
    w_bind_off: usize,
    w_rem_off: u32,
    exp_stride_bytes: usize,
    x: &ProtocolObject<dyn MTLBuffer>,
    jobs: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    n_in: usize,
    n_out: usize,
    n_groups: usize,
    epilogue: u32,
) -> Result<()> {
    if n_out == 0 || n_groups == 0 {
        return Ok(());
    }
    let abs_off = w_bind_off as u64 + w_rem_off as u64;
    if !is_supported_type(ty, n_in, abs_off) {
        bail!("metal_matvec: unsupported mul_mat_id shape/alignment ({ty:?}, n_in={n_in}, off={abs_off})");
    }
    let Some(slot) = MatvecPipelines::slot_of(ty) else {
        bail!("metal_matvec: unsupported weight type {ty:?}");
    };
    let (pipe_idx, rows_per_tg, tg_size) =
        if ty == GgmlType::F32 && (!n_in.is_multiple_of(4) || !abs_off.is_multiple_of(16)) {
            (pipes.f32_scalar_mmi, 4, 128)
        } else if ty == GgmlType::Q5_0 && n_in >= 256 {
            (pipes.q5_0_mmi_v4_r4_s2, 8, 64)
        } else if ty == GgmlType::Q5_1 && n_in >= 256 {
            (pipes.q5_1_mmi_v4_r4_s2, 8, 64)
        } else if n_out >= 1024 && n_out.is_multiple_of(2) {
            match ty {
                GgmlType::Q5_0 => (pipes.q5_0_mmi_r2, 32, 128),
                GgmlType::Q5_1 => (pipes.q5_1_mmi_r2, 32, 128),
                GgmlType::Q4K => (pipes.q4k_mmi_r2, 32, 128),
                GgmlType::Q8_0 => (pipes.q8_0_mmi_r2, 32, 128),
                _ => (pipes.by_type[slot].mmi_l8, 16, 128),
            }
        } else {
            (pipes.by_type[slot].mmi_l8, 16, 128)
        };
    let params = MulMatIdParams {
        n_in: n_in as u32,
        n_out: n_out as u32,
        n_groups: n_groups as u32,
        byte_off: w_rem_off,
        row_bytes: row_bytes_for(ty, n_in) as u32,
        exp_stride_bytes: exp_stride_bytes as u32,
        epilogue,
        _p: 0,
    };
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees Metal buffer lifetimes and bounds
    unsafe {
        ce.dispatch_threadgroups(
            pipes.get(pipe_idx),
            &[(w, w_bind_off), (x, 0), (jobs, 0), (out, 0)],
            Some((bytemuck::bytes_of(&params), 4)),
            (n_out.div_ceil(rows_per_tg), 1, n_groups),
            (tg_size, 1, 1),
        )
    }
}

/// Dispatch expert-grouped (`1 <= nr <= 8` rows/job) 3-D expert `mul_mat_id` using an indirect
/// threadgroup count buffer written by `nemh_group_jobs`.
///
/// # Safety
///
/// Caller must ensure buffers outlive the command buffer and indirect args are valid.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_mul_mat_id_indirect(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    w: &ProtocolObject<dyn MTLBuffer>,
    w_bind_off: usize,
    w_rem_off: u32,
    exp_stride_bytes: usize,
    x: &ProtocolObject<dyn MTLBuffer>,
    jobs: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    indirect_buf: &ProtocolObject<dyn MTLBuffer>,
    indirect_off: usize,
    n_in: usize,
    n_out: usize,
    max_groups: usize,
    epilogue: u32,
) -> Result<()> {
    if n_out == 0 || max_groups == 0 {
        return Ok(());
    }
    let abs_off = w_bind_off as u64 + w_rem_off as u64;
    if !is_supported_type(ty, n_in, abs_off) {
        bail!("metal_matvec: unsupported indirect mul_mat_id ({ty:?}, n_in={n_in}, off={abs_off})");
    }
    let Some(slot) = MatvecPipelines::slot_of(ty) else {
        bail!("metal_matvec: unsupported weight type {ty:?}");
    };
    let (pipe_idx, tg_size) = if ty == GgmlType::F32 && (!n_in.is_multiple_of(4) || !abs_off.is_multiple_of(16)) {
        (pipes.f32_scalar_mmi_b8, 128)
    } else if ty == GgmlType::Q5_0 && n_in >= 256 {
        (pipes.q5_0_mmi_b8_fast, 64)
    } else if ty == GgmlType::Q5_1 && n_in >= 256 {
        (pipes.q5_1_mmi_b8_fast, 64)
    } else {
        (pipes.by_type[slot].mmi_b8, 128)
    };
    let params = MulMatIdParams {
        n_in: n_in as u32,
        n_out: n_out as u32,
        n_groups: max_groups as u32,
        byte_off: w_rem_off,
        row_bytes: row_bytes_for(ty, n_in) as u32,
        exp_stride_bytes: exp_stride_bytes as u32,
        epilogue,
        _p: 0,
    };
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees Metal buffer lifetimes and bounds
    unsafe {
        ce.dispatch_indirect(
            pipes.get(pipe_idx),
            &[(w, w_bind_off), (x, 0), (jobs, 0), (out, 0)],
            Some((bytemuck::bytes_of(&params), 4)),
            indirect_buf,
            indirect_off,
            (tg_size, 1, 1),
        )
    }
}

/// Dispatch fused SwiGLU projection: `out = silu(W_gate * x) * (W_up * x)`.
///
/// # Safety
///
/// Caller must ensure `wg`, `wu`, `x`, and `out` outlive the command buffer, offsets satisfy Metal
/// buffer alignment requirements, and slices are in bounds.
#[cfg(target_os = "macos")]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_gate_up_silu(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    wg: &ProtocolObject<dyn MTLBuffer>,
    wg_bind_off: usize,
    wg_rem_off: u32,
    wu: &ProtocolObject<dyn MTLBuffer>,
    wu_bind_off: usize,
    wu_rem_off: u32,
    x: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    out: &ProtocolObject<dyn MTLBuffer>,
    out_off: usize,
    n_in: usize,
    n_out: usize,
    n_rows: usize,
) -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — forwards caller preconditions
    unsafe {
        dispatch_gate_up_inner(
            ce,
            pipes,
            ty,
            GateUpAct::Silu,
            wg,
            wg_bind_off,
            wg_rem_off,
            wu,
            wu_bind_off,
            wu_rem_off,
            x,
            x_off,
            out,
            out_off,
            n_in,
            n_out,
            n_rows,
        )
    }
}

/// Dispatch fused GeGLU (tanh-GELU) projection: `out = gelu_tanh(W_gate * x) * (W_up * x)`.
///
/// # Safety
///
/// Caller must ensure `wg`, `wu`, `x`, and `out` outlive the command buffer, offsets satisfy Metal
/// buffer alignment requirements, and slices are in bounds.
#[cfg(target_os = "macos")]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_gate_up_gelu(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    wg: &ProtocolObject<dyn MTLBuffer>,
    wg_bind_off: usize,
    wg_rem_off: u32,
    wu: &ProtocolObject<dyn MTLBuffer>,
    wu_bind_off: usize,
    wu_rem_off: u32,
    x: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    out: &ProtocolObject<dyn MTLBuffer>,
    out_off: usize,
    n_in: usize,
    n_out: usize,
    n_rows: usize,
) -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — forwards caller preconditions
    unsafe {
        dispatch_gate_up_inner(
            ce,
            pipes,
            ty,
            GateUpAct::Gelu,
            wg,
            wg_bind_off,
            wg_rem_off,
            wu,
            wu_bind_off,
            wu_rem_off,
            x,
            x_off,
            out,
            out_off,
            n_in,
            n_out,
            n_rows,
        )
    }
}

#[cfg(target_os = "macos")]
#[allow(dead_code, clippy::too_many_arguments)]
unsafe fn dispatch_gate_up_inner(
    ce: &mut ConcurrentEncoder,
    pipes: &MatvecPipelines,
    ty: GgmlType,
    act: GateUpAct,
    wg: &ProtocolObject<dyn MTLBuffer>,
    wg_bind_off: usize,
    wg_rem_off: u32,
    wu: &ProtocolObject<dyn MTLBuffer>,
    wu_bind_off: usize,
    wu_rem_off: u32,
    x: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    out: &ProtocolObject<dyn MTLBuffer>,
    out_off: usize,
    n_in: usize,
    n_out: usize,
    n_rows: usize,
) -> Result<()> {
    if n_out == 0 || n_rows == 0 {
        return Ok(());
    }
    let off_g = wg_bind_off as u64 + wg_rem_off as u64;
    let off_u = wu_bind_off as u64 + wu_rem_off as u64;
    if !is_supported_type(ty, n_in, off_g) || !is_supported_type(ty, n_in, off_u) {
        bail!("metal_matvec: unsupported gate_up shape/alignment ({ty:?}, n_in={n_in}, off_g={off_g}, off_u={off_u})");
    }
    let Some(slot) = MatvecPipelines::slot_of(ty) else {
        bail!("metal_matvec: unsupported weight type {ty:?}");
    };
    let use_f32_scalar = ty == GgmlType::F32
        && (!n_in.is_multiple_of(4)
            || !off_g.is_multiple_of(16)
            || !off_u.is_multiple_of(16)
            || !x_off.is_multiple_of(16));
    let (pipe_idx, rows_per_tg, z_groups) = if n_rows >= 2 {
        let (idx, rpt) =
            if use_f32_scalar { (pipes.f32_scalar_gu_batch, 4) } else { (pipes.by_type[slot].gu_batch, BATCH_ROWS) };
        (idx, rpt, n_rows.div_ceil(BATCH_ROWS))
    } else if use_f32_scalar {
        (pipes.f32_scalar_gu, 4, 1)
    } else {
        let (lanes, rpt) = select_lanes(ty, n_in, n_out);
        (pipes.by_type[slot].gu_for_lanes(lanes), rpt, 1)
    };
    let params = GateUpParams {
        n_in: n_in as u32,
        n_out: n_out as u32,
        n_rows: n_rows as u32,
        byte_off_g: wg_rem_off,
        byte_off_u: wu_rem_off,
        out_off: out_off as u32,
        row_bytes: row_bytes_for(ty, n_in) as u32,
        act: act as u32,
    };
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees Metal buffer lifetimes and bounds
    unsafe {
        ce.dispatch_threadgroups(
            pipes.get(pipe_idx),
            &[(wg, wg_bind_off), (wu, wu_bind_off), (x, x_off), (out, 0)],
            Some((bytemuck::bytes_of(&params), 4)),
            (n_out.div_ceil(rows_per_tg), 1, z_groups),
            (128, 1, 1),
        )
    }
}

/// Exact `byte_floats` / `unsigned_bytes` primitive (shared with `metal_concurrent` on macOS).
#[cfg(not(target_os = "macos"))]
const BYTE_FLOATS_MSL_FALLBACK: &str = r#"inline float4 byte_floats(uint word, half offset) {
    half2 even = as_type<half2>((word & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    half2 odd = as_type<half2>(((word >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    return float4(even.x, odd.x, even.y, odd.y);
}
inline float4 unsigned_bytes(uint word) { return byte_floats(word, 1024.0h); }
"#;

const MSL_PREAMBLE_LINEAR: &str = r#"
struct MatvecParams {
    uint n_in;
    uint n_out;
    uint n_rows;
    uint byte_off;
    uint out_off;
    uint row_bytes;
    uint epilogue;
    uint k_splits;
};

struct SplitKReduceParams {
    uint total;
    uint k_splits;
    uint out_off;
    uint epilogue;
};

struct MulMatIdParams {
    uint n_in;
    uint n_out;
    uint n_groups;
    uint byte_off;
    uint row_bytes;
    uint exp_stride_bytes;
    uint epilogue;
    uint _p;
};

inline float apply_epilogue(float v, uint ep) {
    if (ep == 1u) {
        float r = max(v, 0.0f);
        return r * r;
    }
    return v;
}

inline float4 signed_bytes(uint word) { return byte_floats(word ^ 0x80808080u, 1152.0h); }
inline float4 q4_bytes(uint word)     { return byte_floats(word, 1032.0h); }
inline float4 q5_bytes(uint word)     { return byte_floats(word, 1040.0h); }
inline float4 q3_bytes(uint word)     { return byte_floats(word, 1028.0h); }
inline float4 q6_bytes(uint word)     { return byte_floats(word, 1056.0h); }

inline uint sc_byte(uint k, uint s0, uint s1, uint s2) {
    uint w = (k < 4u) ? s0 : ((k < 8u) ? s1 : s2);
    return (w >> ((k & 3u) * 8u)) & 0xffu;
}

inline uint2 q4k_sc_mn(uint k, uint s0, uint s1, uint s2) {
    uint q0 = sc_byte(k, s0, s1, s2);
    uint q4 = sc_byte(k + 4u, s0, s1, s2);
    if (k < 4u) {
        return uint2(q0 & 63u, q4 & 63u);
    }
    uint qm = sc_byte(k - 4u, s0, s1, s2);
    return uint2((q4 & 0x0fu) | ((qm >> 6u) << 4u), (q4 >> 4u) | ((q0 >> 6u) << 4u));
}

inline uint qh_spread(uint t) {
    return (((t & 0xfu) * 0x00204081u) & 0x01010101u) << 4u;
}

inline uint load_u32_1b(const device uchar* base, ulong off) {
    const device uchar* p = base + off;
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline uint load_u32_2b(const device uchar* base, ulong off) {
    const device ushort* p = reinterpret_cast<const device ushort*>(base + off);
    return uint(p[0]) | (uint(p[1]) << 16u);
}

inline float load_f16_2b(const device uchar* base, ulong off) {
    return float(*reinterpret_cast<const device half*>(base + off));
}

// OCP MXFP4 E8M0 scale halved (because E2M1 LUT stores doubled integers 0,1,2,3,4,6,8,12).
inline float e8m0_half(uint e) {
    if (e == 0u) {
        return as_type<float>(0x00400000u) * 0.5f;
    }
    return as_type<float>(e << 23u) * 0.5f;
}

// Branchless doubled E2M1 LUT matching `tllm_core::ops::MXFP4_VALUES * 2.0`.
inline float mxfp4_kv(uint n) {
    uint m = n & 7u;
    uint w = select(0x03020100u, 0x0c080604u, (m & 4u) != 0u);
    float v = float((w >> ((m & 3u) * 8u)) & 0xffu);
    return select(v, -v, (n & 8u) != 0u);
}

inline float4 mxfp4_kv4(uint w) {
    return float4(mxfp4_kv(w), mxfp4_kv(w >> 8u), mxfp4_kv(w >> 16u), mxfp4_kv(w >> 24u));
}

// Non-linear 4-bit lookup table matching `tllm_core::ops::KVALUES_IQ4NL`.
constant float IQ4NL_LUT[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

inline float4 iq4nl_vec4(uint w) {
    return float4(
        IQ4NL_LUT[w & 0x0fu],
        IQ4NL_LUT[(w >> 8u) & 0x0fu],
        IQ4NL_LUT[(w >> 16u) & 0x0fu],
        IQ4NL_LUT[(w >> 24u) & 0x0fu]);
}

template <uint LANES>
inline float reduce_lanes(float v) {
    if (LANES == 32u) {
        return simd_sum(v);
    }
    if (LANES >= 16u) v += simd_shuffle_xor(v, ushort(8));
    if (LANES >= 8u)  v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}
"#;

const MSL_PREAMBLE_NONLINEAR: &str = r#"
struct GateUpParams {
    uint n_in;
    uint n_out;
    uint n_rows;
    uint byte_off_g;
    uint byte_off_u;
    uint out_off;
    uint row_bytes;
    uint act;
};

inline float silu_f32(float g) {
    return g / (1.0f + exp(-g));
}

inline float gelu_tanh_f32(float g) {
    float inner = clamp(0.7978845608f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
    return 0.5f * g * (1.0f + tanh(inner));
}

inline float apply_gate_act(float g, float u, uint act) {
    return ((act == 0u) ? silu_f32(g) : gelu_tanh_f32(g)) * u;
}
"#;

fn push_msl_header(s: &mut String, include_mma: bool) {
    s.push_str("#include <metal_stdlib>\n");
    if include_mma {
        s.push_str("#include <metal_simdgroup_matrix>\n");
    }
    s.push_str("using namespace metal;\n\n");
    #[cfg(target_os = "macos")]
    s.push_str(crate::metal_concurrent::METAL_BYTE_FLOATS_MSL);
    #[cfg(not(target_os = "macos"))]
    s.push_str(BYTE_FLOATS_MSL_FALLBACK);
    s.push_str(MSL_PREAMBLE_LINEAR);
}

/// Build the fast-math (`MTLMathMode::Fast`) MSL source covering pure linear GEMV, `R=2`,
/// multi-row batch, `simdgroup_half8x8` MMA, and 3-D expert `mul_mat_id` kernels (plus optional
/// `relu2` epilogue).
pub(crate) fn build_matvec_fast_msl() -> String {
    let mut s = String::with_capacity(144 * 1024);
    push_msl_header(&mut s, true);

    for &ty in &SUPPORTED_TYPES {
        let slug = type_slug(ty).expect("SUPPORTED_TYPES entries have slugs");
        let body_fn = row_dot_body_fn(ty);
        for &lanes in &[8usize, 16, 32] {
            push_fast_single_kernel(&mut s, slug, lanes, &body_fn(lanes));
        }
        // Unroll the inner `for (r < nr)` loop with uniform compile-time indices `0..7` so
        // `acc[0..7]` and `xr[0..7]` stay 100% in hardware registers (zero stack spills) while
        // skipping `r >= nr` with zero divergence (uniform `nr` across the threadgroup).
        let bbody = unroll_uniform_b8(&batch_dot_body(ty).replace("(r0 + r)", "xr[r]"));
        push_fast_batch_and_mmi_kernels(&mut s, slug, &bbody);
    }

    s.push_str(MSL_R2_FAST_KERNELS);
    s.push_str(MSL_V4_COALESCED_AND_MMA_KERNELS);
    s.push_str(MSL_F32_SCALAR_FAST_FALLBACKS);
    s
}

/// Build the safe-math (`MTLMathMode::Safe` + `Precise`) MSL source covering nonlinear fused
/// `gate_up` (`SwiGLU` / `GeGLU`) kernels.
pub(crate) fn build_matvec_safe_msl() -> String {
    let mut s = String::with_capacity(48 * 1024);
    push_msl_header(&mut s, false);
    s.push_str(MSL_PREAMBLE_NONLINEAR);

    for &ty in &SUPPORTED_TYPES {
        let slug = type_slug(ty).expect("SUPPORTED_TYPES entries have slugs");
        let body_fn = row_dot_body_fn(ty);
        for &lanes in &[8usize, 16, 32] {
            push_safe_gu_kernel(&mut s, slug, lanes, &body_fn(lanes));
        }
        let bbody = batch_dot_body(ty).replace("(r0 + r)", "xr[r]");
        push_safe_gu_batch_kernel(&mut s, slug, &bbody);
    }

    s.push_str(MSL_F32_SCALAR_SAFE_FALLBACKS);
    s
}

type RowDotBodyFn = Box<dyn Fn(usize) -> String>;

fn push_fast_single_kernel(s: &mut String, slug: &str, lanes: usize, body: &str) {
    let rpt = 128 / lanes;
    s.push_str(&format!(
        r#"
inline float mmv_row_dot_{slug}_l{lanes}(
    const device uchar* w,
    ulong row_off,
    const device float4* x4,
    uint n_in,
    uint lane)
{{
    float acc = 0.0f;
{body}
    return acc;
}}

kernel void mmv_{slug}_l{lanes}(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{{
    uint sub = tid / {lanes}u;
    uint lane = tid % {lanes}u;
    uint row = wg.x * {rpt}u + sub;
    bool valid = (row < p.n_out);
    float acc = 0.0f;
    if (valid) {{
        ulong row_off = ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes);
        acc = mmv_row_dot_{slug}_l{lanes}(w, row_off, x4, p.n_in, lane);
    }}
    acc = reduce_lanes<{lanes}u>(acc);
    if (valid && lane == 0u) out[p.out_off + row] = apply_epilogue(acc, p.epilogue);
}}
"#
    ));
}

/// Transform `for (uint r = 0u; r < nr; ++r) { BODY }` inside a batch dot body into an
/// 8-way uniform-branch unroll where every `r` is a compile-time constant (`0u..7u`).
/// This keeps `acc[0..7]` and `xr[0..7]` in hardware registers (eliminating Apple AGX stack
/// spills) while executing zero wasted work when `nr < 8` (since `nr` is TG-uniform).
fn unroll_uniform_b8(src: &str) -> String {
    let needle = "for (uint r = 0u; r < nr; ++r) {";
    let Some(pos) = src.find(needle) else {
        return src.to_string();
    };
    let body_start = pos + needle.len();
    let mut depth = 1i32;
    let mut body_end = body_start;
    for (i, ch) in src[body_start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    body_end = body_start + i;
                    break;
                }
            }
            _ => {}
        }
    }
    let inner = &src[body_start..body_end];
    let mut out = String::with_capacity(src.len() + inner.len() * 8);
    out.push_str(&src[..pos]);
    for r in 0..8u32 {
        let step = inner.replace("[r]", &format!("[{r}u]"));
        if r == 0 {
            out.push_str("{ ");
            out.push_str(&step);
            out.push_str(" }\n");
        } else {
            out.push_str(&format!("        if (nr > {r}u) {{ {step} }}\n"));
        }
    }
    out.push_str(&src[body_end + 1..]);
    out
}

fn push_fast_batch_and_mmi_kernels(s: &mut String, slug: &str, body: &str) {
    s.push_str(&format!(
        r#"
inline void mmv_row_dot_{slug}_b8(
    const device uchar* w,
    ulong row_off,
    const device float4* x4,
    uint n_in,
    uint lane,
    thread const uint (&xr)[8],
    uint nr,
    thread float (&acc)[8])
{{
    uint stride4 = n_in >> 2u;
{body}
}}

kernel void mmv_{slug}_batch(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    uint xr[8] = {{r0, r0 + 1u, r0 + 2u, r0 + 3u, r0 + 4u, r0 + 5u, r0 + 6u, r0 + 7u}};
    float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    if (valid) {{
        ulong row_off = ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes);
        mmv_row_dot_{slug}_b8(w, row_off, x4, p.n_in, lane, xr, nr, acc);
    }}
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {{
        if (r < nr) {{
            float v = reduce_lanes<16u>(acc[r]);
            if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = apply_epilogue(v, p.epilogue);
        }}
    }}
}}

kernel void mmv_{slug}_mmi_l8(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb];
    uint x_row = jobs[jb + 2u];
    uint out_slot = jobs[jb + 10u];
    uint sub = tid >> 3u;
    uint lane = tid & 7u;
    uint row = wg.x * 16u + sub;
    bool valid = (row < p.n_out);
    float acc = 0.0f;
    if (valid) {{
        ulong row_off = ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row) * ulong(p.row_bytes);
        const device float4* xr4 = x4 + ulong(x_row) * ulong(p.n_in >> 2u);
        acc = mmv_row_dot_{slug}_l8(w, row_off, xr4, p.n_in, lane);
    }}
    acc = reduce_lanes<8u>(acc);
    if (valid && lane == 0u) out[ulong(out_slot) * ulong(p.n_out) + ulong(row)] = apply_epilogue(acc, p.epilogue);
}}

kernel void mmv_{slug}_mmi_b8(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb];
    uint nr = min(8u, jobs[jb + 1u]);
    if (nr == 0u) return;
    uint xr[8];
    uint os[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {{
        xr[r] = (r < nr) ? jobs[jb + 2u + r] : 0u;
        os[r] = (r < nr) ? jobs[jb + 10u + r] : 0u;
    }}
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    if (valid) {{
        ulong row_off = ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row) * ulong(p.row_bytes);
        mmv_row_dot_{slug}_b8(w, row_off, x4, p.n_in, lane, xr, nr, acc);
    }}
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {{
        if (r < nr) {{
            float v = reduce_lanes<16u>(acc[r]);
            if (valid && lane == 0u) out[ulong(os[r]) * ulong(p.n_out) + ulong(row)] = apply_epilogue(v, p.epilogue);
        }}
    }}
}}
"#
    ));
}

fn push_safe_gu_kernel(s: &mut String, slug: &str, lanes: usize, body: &str) {
    let rpt = 128 / lanes;
    s.push_str(&format!(
        r#"
inline float mmv_row_dot_{slug}_l{lanes}(
    const device uchar* w,
    ulong row_off,
    const device float4* x4,
    uint n_in,
    uint lane)
{{
    float acc = 0.0f;
{body}
    return acc;
}}

kernel void mmv_{slug}_gu_l{lanes}(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x4 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{{
    uint sub = tid / {lanes}u;
    uint lane = tid % {lanes}u;
    uint row = wg.x * {rpt}u + sub;
    bool valid = (row < p.n_out);
    float acc_g = 0.0f, acc_u = 0.0f;
    if (valid) {{
        ulong r_stride = ulong(row) * ulong(p.row_bytes);
        acc_g = mmv_row_dot_{slug}_l{lanes}(wg_buf, ulong(p.byte_off_g) + r_stride, x4, p.n_in, lane);
        acc_u = mmv_row_dot_{slug}_l{lanes}(wu_buf, ulong(p.byte_off_u) + r_stride, x4, p.n_in, lane);
    }}
    acc_g = reduce_lanes<{lanes}u>(acc_g);
    acc_u = reduce_lanes<{lanes}u>(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = apply_gate_act(acc_g, acc_u, p.act);
}}
"#
    ));
}

fn push_safe_gu_batch_kernel(s: &mut String, slug: &str, body: &str) {
    s.push_str(&format!(
        r#"
inline void mmv_row_dot_{slug}_b8(
    const device uchar* w,
    ulong row_off,
    const device float4* x4,
    uint n_in,
    uint lane,
    thread const uint* xr,
    uint nr,
    thread float* acc)
{{
    uint stride4 = n_in >> 2u;
{body}
}}

kernel void mmv_{slug}_gu_batch(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x4 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    uint xr[8];
    for (uint r = 0u; r < nr; ++r) xr[r] = r0 + r;
    float acc_g[8] = {{0, 0, 0, 0, 0, 0, 0, 0}};
    float acc_u[8] = {{0, 0, 0, 0, 0, 0, 0, 0}};
    if (valid) {{
        ulong r_stride = ulong(row) * ulong(p.row_bytes);
        mmv_row_dot_{slug}_b8(wg_buf, ulong(p.byte_off_g) + r_stride, x4, p.n_in, lane, xr, nr, acc_g);
        mmv_row_dot_{slug}_b8(wu_buf, ulong(p.byte_off_u) + r_stride, x4, p.n_in, lane, xr, nr, acc_u);
    }}
    for (uint r = 0u; r < nr; ++r) {{
        float vg = reduce_lanes<16u>(acc_g[r]);
        float vu = reduce_lanes<16u>(acc_u[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = apply_gate_act(vg, vu, p.act);
    }}
}}
"#
    ));
}

fn row_dot_body_fn(ty: GgmlType) -> RowDotBodyFn {
    match ty {
        GgmlType::Q4K => Box::new(q4k_row_dot),
        GgmlType::Q5K => Box::new(q5k_row_dot),
        GgmlType::Q6K => Box::new(q6k_row_dot),
        GgmlType::Q2K => Box::new(q2k_row_dot),
        GgmlType::Q3K => Box::new(q3k_row_dot),
        GgmlType::Q4_0 => Box::new(q4_0_row_dot),
        GgmlType::Q5_0 => Box::new(q5_0_row_dot),
        GgmlType::Q5_1 => Box::new(q5_1_row_dot),
        GgmlType::Q8_0 => Box::new(q8_0_row_dot),
        GgmlType::IQ4NL => Box::new(iq4nl_row_dot),
        GgmlType::MXFP4 => Box::new(mxfp4_row_dot),
        GgmlType::BF16 => Box::new(bf16_row_dot),
        GgmlType::F16 => Box::new(f16_row_dot),
        GgmlType::F32 => Box::new(f32_row_dot),
        _ => unreachable!("unsupported type in row_dot_body_fn"),
    }
}

fn q4k_row_dot(lanes: usize) -> String {
    if lanes == 8 {
        r#"    uint n_blocks = n_in >> 8u;
    const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + row_off);
    const float4 one = float4(1.0f);
    uint c = lane >> 1u;
    uint sh0 = 2u * c, sh1 = sh0 + 1u;
    uint v0 = 0u, xo = c * 16u + (lane & 1u) * 4u;
    for (uint b = 0u; b < n_blocks; ++b, v0 += 9u, xo += 64u) {
        uint4 hdr = row_w4[v0];
        uint4 qv = row_w4[v0 + 1u + lane];
        half2 dd = as_type<half2>(hdr.x);
        float d = float(dd.x), dm = float(dd.y);
        uint2 a = q4k_sc_mn(sh0, hdr.y, hdr.z, hdr.w);
        uint2 bb = q4k_sc_mn(sh1, hdr.y, hdr.z, hdr.w);
        float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
        float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
        float dql = dot(unsigned_bytes(qv.x & 0x0f0f0f0fu), xl0)
                  + dot(unsigned_bytes(qv.y & 0x0f0f0f0fu), xl1)
                  + dot(unsigned_bytes(qv.z & 0x0f0f0f0fu), xl2)
                  + dot(unsigned_bytes(qv.w & 0x0f0f0f0fu), xl3);
        float dqh = dot(unsigned_bytes((qv.x >> 4u) & 0x0f0f0f0fu), xh0)
                  + dot(unsigned_bytes((qv.y >> 4u) & 0x0f0f0f0fu), xh1)
                  + dot(unsigned_bytes((qv.z >> 4u) & 0x0f0f0f0fu), xh2)
                  + dot(unsigned_bytes((qv.w >> 4u) & 0x0f0f0f0fu), xh3);
        acc += (d * float(a.x)) * dql - (dm * float(a.y)) * dot(xl0 + xl1 + xl2 + xl3, one)
             + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * dot(xh0 + xh1 + xh2 + xh3, one);
    }"#
        .to_string()
    } else {
        format!(
            r#"    uint n_blocks = n_in >> 8u;
    uint n_items = n_blocks * 8u;
    const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + row_off);
    const float4 one = float4(1.0f);
    for (uint it = lane; it < n_items; it += {lanes}u) {{
        uint b = it >> 3u, j = it & 7u, v0 = b * 9u, c = j >> 1u;
        uint4 hdr = row_w4[v0];
        uint4 qv = row_w4[v0 + 1u + j];
        half2 dd = as_type<half2>(hdr.x);
        float d = float(dd.x), dm = float(dd.y);
        uint2 a = q4k_sc_mn(2u * c, hdr.y, hdr.z, hdr.w);
        uint2 bb = q4k_sc_mn(2u * c + 1u, hdr.y, hdr.z, hdr.w);
        uint xo = b * 64u + c * 16u + (j & 1u) * 4u;
        float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
        float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
        float dql = dot(unsigned_bytes(qv.x & 0x0f0f0f0fu), xl0)
                  + dot(unsigned_bytes(qv.y & 0x0f0f0f0fu), xl1)
                  + dot(unsigned_bytes(qv.z & 0x0f0f0f0fu), xl2)
                  + dot(unsigned_bytes(qv.w & 0x0f0f0f0fu), xl3);
        float dqh = dot(unsigned_bytes((qv.x >> 4u) & 0x0f0f0f0fu), xh0)
                  + dot(unsigned_bytes((qv.y >> 4u) & 0x0f0f0f0fu), xh1)
                  + dot(unsigned_bytes((qv.z >> 4u) & 0x0f0f0f0fu), xh2)
                  + dot(unsigned_bytes((qv.w >> 4u) & 0x0f0f0f0fu), xh3);
        acc += (d * float(a.x)) * dql - (dm * float(a.y)) * dot(xl0 + xl1 + xl2 + xl3, one)
             + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * dot(xh0 + xh1 + xh2 + xh3, one);
    }}"#
        )
    }
}

fn q5k_row_dot(lanes: usize) -> String {
    if lanes == 8 {
        r#"    uint n_blocks = n_in >> 8u;
    const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + row_off);
    const float4 one = float4(1.0f);
    const uint m = 0x0f0f0f0fu, hm = 0x01010101u;
    uint c = lane >> 1u, sh = 2u * c, shh = sh + 1u, hv_off = 1u + (lane & 1u);
    uint v0 = 0u, xo = c * 16u + (lane & 1u) * 4u;
    for (uint b = 0u; b < n_blocks; ++b, v0 += 11u, xo += 64u) {
        uint4 hdr = row_w4[v0];
        uint4 hv = row_w4[v0 + hv_off];
        uint4 qv = row_w4[v0 + 3u + lane];
        half2 dd = as_type<half2>(hdr.x);
        float d = float(dd.x), dm = float(dd.y);
        uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w);
        uint2 bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
        float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
        float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
        float dql = dot(unsigned_bytes((qv.x & m) | (((hv.x >> sh) & hm) << 4u)), xl0)
                  + dot(unsigned_bytes((qv.y & m) | (((hv.y >> sh) & hm) << 4u)), xl1)
                  + dot(unsigned_bytes((qv.z & m) | (((hv.z >> sh) & hm) << 4u)), xl2)
                  + dot(unsigned_bytes((qv.w & m) | (((hv.w >> sh) & hm) << 4u)), xl3);
        float dqh = dot(unsigned_bytes(((qv.x >> 4u) & m) | (((hv.x >> shh) & hm) << 4u)), xh0)
                  + dot(unsigned_bytes(((qv.y >> 4u) & m) | (((hv.y >> shh) & hm) << 4u)), xh1)
                  + dot(unsigned_bytes(((qv.z >> 4u) & m) | (((hv.z >> shh) & hm) << 4u)), xh2)
                  + dot(unsigned_bytes(((qv.w >> 4u) & m) | (((hv.w >> shh) & hm) << 4u)), xh3);
        acc += (d * float(a.x)) * dql - (dm * float(a.y)) * dot(xl0 + xl1 + xl2 + xl3, one)
             + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * dot(xh0 + xh1 + xh2 + xh3, one);
    }"#
        .to_string()
    } else {
        format!(
            r#"    uint n_blocks = n_in >> 8u;
    uint n_items = n_blocks * 8u;
    const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + row_off);
    const float4 one = float4(1.0f);
    const uint m = 0x0f0f0f0fu, hm = 0x01010101u;
    for (uint it = lane; it < n_items; it += {lanes}u) {{
        uint b = it >> 3u, j = it & 7u, v0 = b * 11u, c = j >> 1u;
        uint sh = 2u * c, shh = sh + 1u;
        uint4 hdr = row_w4[v0];
        uint4 hv = row_w4[v0 + 1u + (j & 1u)];
        uint4 qv = row_w4[v0 + 3u + j];
        half2 dd = as_type<half2>(hdr.x);
        float d = float(dd.x), dm = float(dd.y);
        uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w);
        uint2 bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
        uint xo = b * 64u + c * 16u + (j & 1u) * 4u;
        float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
        float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
        float dql = dot(unsigned_bytes((qv.x & m) | (((hv.x >> sh) & hm) << 4u)), xl0)
                  + dot(unsigned_bytes((qv.y & m) | (((hv.y >> sh) & hm) << 4u)), xl1)
                  + dot(unsigned_bytes((qv.z & m) | (((hv.z >> sh) & hm) << 4u)), xl2)
                  + dot(unsigned_bytes((qv.w & m) | (((hv.w >> sh) & hm) << 4u)), xl3);
        float dqh = dot(unsigned_bytes(((qv.x >> 4u) & m) | (((hv.x >> shh) & hm) << 4u)), xh0)
                  + dot(unsigned_bytes(((qv.y >> 4u) & m) | (((hv.y >> shh) & hm) << 4u)), xh1)
                  + dot(unsigned_bytes(((qv.z >> 4u) & m) | (((hv.z >> shh) & hm) << 4u)), xh2)
                  + dot(unsigned_bytes(((qv.w >> 4u) & m) | (((hv.w >> shh) & hm) << 4u)), xh3);
        acc += (d * float(a.x)) * dql - (dm * float(a.y)) * dot(xl0 + xl1 + xl2 + xl3, one)
             + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * dot(xh0 + xh1 + xh2 + xh3, one);
    }}"#
        )
    }
}

fn q6k_row_dot(lanes: usize) -> String {
    if lanes == 8 {
        r#"    uint n_blocks = n_in >> 8u;
    uint lane_b = lane >> 2u, j = lane & 3u, half_idx = j >> 1u, is_idx = j & 1u;
    ulong b = row_off + ulong(lane_b) * 210ul;
    uint xo = lane_b * 64u + half_idx * 32u + is_idx * 4u;
    for (uint b_idx = lane_b; b_idx < n_blocks; b_idx += 2u, b += 420ul, xo += 128u) {
        float d = load_f16_2b(w, b + 208ul);
        const device char* sc_ptr = reinterpret_cast<const device char*>(w + b + 192ul + ulong(half_idx) * 8ul);
        float ds0 = d * float(sc_ptr[is_idx + 0u]), ds2 = d * float(sc_ptr[is_idx + 2u]);
        float ds4 = d * float(sc_ptr[is_idx + 4u]), ds6 = d * float(sc_ptr[is_idx + 6u]);
        ulong ql_base = b + ulong(half_idx) * 64ul + ulong(is_idx) * 16ul;
        ulong qh_base = b + 128ul + ulong(half_idx) * 32ul + ulong(is_idx) * 16ul;
        float p0 = 0.0f, p2 = 0.0f, p4 = 0.0f, p6 = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            uint ql0 = load_u32_2b(w, ql_base + ulong(i) * 4ul);
            uint ql32 = load_u32_2b(w, ql_base + 32ul + ulong(i) * 4ul);
            uint qhw = load_u32_2b(w, qh_base + ulong(i) * 4ul);
            p0 += dot(q6_bytes((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u)), x4[xo + i]);
            p2 += dot(q6_bytes((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u)), x4[xo + 8u + i]);
            p4 += dot(q6_bytes(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u)), x4[xo + 16u + i]);
            p6 += dot(q6_bytes(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u)), x4[xo + 24u + i]);
        }
        acc += ds0 * p0 + ds2 * p2 + ds4 * p4 + ds6 * p6;
    }"#
        .to_string()
    } else {
        format!(
            r#"    uint n_blocks = n_in >> 8u;
    uint n_items = n_blocks * 4u;
    for (uint it = lane; it < n_items; it += {lanes}u) {{
        uint b_idx = it >> 2u, j = it & 3u, half_idx = j >> 1u, is_idx = j & 1u;
        ulong b = row_off + ulong(b_idx) * 210ul;
        float d = load_f16_2b(w, b + 208ul);
        const device char* sc_ptr = reinterpret_cast<const device char*>(w + b + 192ul + ulong(half_idx) * 8ul);
        float ds0 = d * float(sc_ptr[is_idx + 0u]), ds2 = d * float(sc_ptr[is_idx + 2u]);
        float ds4 = d * float(sc_ptr[is_idx + 4u]), ds6 = d * float(sc_ptr[is_idx + 6u]);
        ulong ql_base = b + ulong(half_idx) * 64ul + ulong(is_idx) * 16ul;
        ulong qh_base = b + 128ul + ulong(half_idx) * 32ul + ulong(is_idx) * 16ul;
        uint xo = b_idx * 64u + half_idx * 32u + is_idx * 4u;
        float p0 = 0.0f, p2 = 0.0f, p4 = 0.0f, p6 = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {{
            uint ql0 = load_u32_2b(w, ql_base + ulong(i) * 4ul);
            uint ql32 = load_u32_2b(w, ql_base + 32ul + ulong(i) * 4ul);
            uint qhw = load_u32_2b(w, qh_base + ulong(i) * 4ul);
            p0 += dot(q6_bytes((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u)), x4[xo + i]);
            p2 += dot(q6_bytes((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u)), x4[xo + 8u + i]);
            p4 += dot(q6_bytes(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u)), x4[xo + 16u + i]);
            p6 += dot(q6_bytes(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u)), x4[xo + 24u + i]);
        }}
        acc += ds0 * p0 + ds2 * p2 + ds4 * p4 + ds6 * p6;
    }}"#
        )
    }
}

fn q2k_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n_blocks = n_in >> 8u;
    uint n_items = n_blocks * 8u;
    const device uint* w_u32 = reinterpret_cast<const device uint*>(w + row_off);
    const float4 one = float4(1.0f);
    for (uint it = lane; it < n_items; it += {lanes}u) {{
        uint b_idx = it >> 3u, j = it & 7u;
        uint bw = b_idx * 21u;
        uint h = j >> 2u, jj = j & 3u, sh = jj * 2u;
        half2 dm = as_type<half2>(w_u32[bw + 20u]);
        float d = float(dm.x), dmin = float(dm.y);
        uint is0 = h * 8u + jj * 2u;
        uint sw = w_u32[bw + (is0 >> 2u)] >> ((is0 & 3u) * 8u);
        uint qbase = bw + 4u + h * 8u;
        uint xo = b_idx * 64u + h * 32u + jj * 8u;
        for (uint g = 0u; g < 2u; ++g) {{
            uint sc = (sw >> (g * 8u)) & 0xffu;
            float dl = d * float(sc & 15u);
            float ml = dmin * float(sc >> 4u);
            float dq = 0.0f, sx = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {{
                uint wv = w_u32[qbase + g * 4u + i];
                float4 xv = x4[xo + g * 4u + i];
                dq += dot(unsigned_bytes((wv >> sh) & 0x03030303u), xv);
                sx += dot(xv, one);
            }}
            acc += dl * dq - ml * sx;
        }}
    }}"#
    )
}

fn q3k_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n_blocks = n_in >> 8u;
    uint n_items = n_blocks * 8u;
    for (uint it = lane; it < n_items; it += {lanes}u) {{
        uint b_idx = it >> 3u, j = it & 7u;
        ulong b = row_off + ulong(b_idx) * 110ul;
        uint h = j >> 2u, jj = j & 3u, sh = jj * 2u, bi = h * 4u + jj;
        float d = load_f16_2b(w, b + 108ul);
        uint a0 = load_u32_2b(w, b + 96ul);
        uint a1 = load_u32_2b(w, b + 100ul);
        uint tmp = load_u32_2b(w, b + 104ul);
        uint is0 = h * 8u + jj * 2u;
        uint kw = is0 >> 2u;
        uint uw = ((select(a0, a1, (kw & 1u) == 1u) >> ((kw >> 1u) * 4u)) & 0x0f0f0f0fu)
                | (((tmp >> (kw * 2u)) & 0x03030303u) << 4u);
        uint sw = uw >> ((is0 & 3u) * 8u);
        ulong qbase = b + 32ul + ulong(h) * 32ul;
        uint xo = b_idx * 64u + h * 32u + jj * 8u;
        for (uint g = 0u; g < 2u; ++g) {{
            float dl = d * (float((sw >> (g * 8u)) & 0xffu) - 32.0f);
            float dq = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {{
                uint wi = g * 4u + i;
                uint qw = load_u32_2b(w, qbase + ulong(wi) * 4ul);
                uint hw = load_u32_2b(w, b + ulong(wi) * 4ul);
                uint t = ((qw >> sh) & 0x03030303u) | (((hw >> bi) & 0x01010101u) << 2u);
                dq += dot(q3_bytes(t), x4[xo + wi]);
            }}
            acc += dl * dq;
        }}
    }}"#
    )
}

fn q4_0_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n_blocks = n_in >> 5u;
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += {lanes}u) {{
        ulong b = row_off + ulong(b_idx) * 18ul;
        float d = load_f16_2b(w, b);
        uint xb = b_idx * 8u;
        float s0 = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {{
            uint wv = load_u32_2b(w, b + 2ul + ulong(i) * 4ul);
            s0 += dot(q4_bytes(wv & 0x0f0f0f0fu), x4[xb + i])
                + dot(q4_bytes((wv >> 4u) & 0x0f0f0f0fu), x4[xb + 4u + i]);
        }}
        acc += d * s0;
    }}"#
    )
}

fn q5_0_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n_blocks = n_in >> 5u;
    const device ushort* p0 = reinterpret_cast<const device ushort*>(w + row_off);
    const float4 one = float4(1.0f);
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += {lanes}u) {{
        uint bo = b_idx * 11u;
        float d = float(as_type<half>(p0[bo]));
        uint qh = uint(p0[bo + 1u]) | (uint(p0[bo + 2u]) << 16u);
        uint xb = b_idx * 8u;
        float s0 = 0.0f, sx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {{
            uint wv = uint(p0[bo + 3u + i * 2u]) | (uint(p0[bo + 4u + i * 2u]) << 16u);
            uint e = i * 4u;
            uint q0 = (wv & 0x0f0f0f0fu) | qh_spread(qh >> e);
            uint q1 = ((wv >> 4u) & 0x0f0f0f0fu) | qh_spread(qh >> (e + 16u));
            float4 x0 = x4[xb + i], x1 = x4[xb + 4u + i];
            sx += dot(x0 + x1, one);
            s0 += dot(unsigned_bytes(q0), x0) + dot(unsigned_bytes(q1), x1);
        }}
        acc += d * (s0 - 16.0f * sx);
    }}"#
    )
}

fn q5_1_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n_blocks = n_in >> 5u;
    const device uint* w_u32 = reinterpret_cast<const device uint*>(w + row_off);
    const float4 one = float4(1.0f);
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += {lanes}u) {{
        uint bw = b_idx * 6u;
        half2 dm = as_type<half2>(w_u32[bw]);
        float d = float(dm.x), mn = float(dm.y);
        uint qh = w_u32[bw + 1u];
        uint xb = b_idx * 8u;
        float s0 = 0.0f, sx = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {{
            uint wv = w_u32[bw + 2u + i];
            uint e = i * 4u;
            uint q0 = (wv & 0x0f0f0f0fu) | qh_spread((qh >> e) & 0xfu);
            uint q1 = ((wv >> 4u) & 0x0f0f0f0fu) | qh_spread((qh >> (e + 16u)) & 0xfu);
            float4 x0 = x4[xb + i], x1 = x4[xb + 4u + i];
            s0 += dot(unsigned_bytes(q0), x0) + dot(unsigned_bytes(q1), x1);
            sx += dot(x0 + x1, one);
        }}
        acc += d * s0 + mn * sx;
    }}"#
    )
}

fn q8_0_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n_blocks = n_in >> 5u;
    const device uint* w_u32 = reinterpret_cast<const device uint*>(w);
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += {lanes}u) {{
        ulong b = row_off + ulong(b_idx) * 34ul;
        ulong wb = b >> 2ul;
        bool odd = (b & 2ul) != 0ul;
        uint w0 = w_u32[wb], w1 = w_u32[wb + 1ul], w2 = w_u32[wb + 2ul], w3 = w_u32[wb + 3ul];
        uint w4 = w_u32[wb + 4ul], w5 = w_u32[wb + 5ul], w6 = w_u32[wb + 6ul], w7 = w_u32[wb + 7ul];
        uint w8 = w_u32[wb + 8ul];
        float d = float(as_type<half>(ushort(odd ? (w0 >> 16u) : (w0 & 0xffffu))));
        uint xb = b_idx * 8u;
        float s0 = dot(signed_bytes(odd ? w1 : ((w0 >> 16u) | (w1 << 16u))), x4[xb])
                 + dot(signed_bytes(odd ? w2 : ((w1 >> 16u) | (w2 << 16u))), x4[xb + 1u])
                 + dot(signed_bytes(odd ? w3 : ((w2 >> 16u) | (w3 << 16u))), x4[xb + 2u])
                 + dot(signed_bytes(odd ? w4 : ((w3 >> 16u) | (w4 << 16u))), x4[xb + 3u])
                 + dot(signed_bytes(odd ? w5 : ((w4 >> 16u) | (w5 << 16u))), x4[xb + 4u])
                 + dot(signed_bytes(odd ? w6 : ((w5 >> 16u) | (w6 << 16u))), x4[xb + 5u])
                 + dot(signed_bytes(odd ? w7 : ((w6 >> 16u) | (w7 << 16u))), x4[xb + 6u])
                 + dot(signed_bytes(odd ? w8 : ((w7 >> 16u) | (w8 << 16u))), x4[xb + 7u]);
        acc += d * s0;
    }}"#
    )
}

fn iq4nl_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n_blocks = n_in >> 5u;
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += {lanes}u) {{
        ulong b = row_off + ulong(b_idx) * 18ul;
        float d = load_f16_2b(w, b);
        uint xb = b_idx * 8u;
        float s0 = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {{
            uint wv = load_u32_2b(w, b + 2ul + ulong(i) * 4ul);
            s0 += dot(iq4nl_vec4(wv & 0x0f0f0f0fu), x4[xb + i])
                + dot(iq4nl_vec4((wv >> 4u) & 0x0f0f0f0fu), x4[xb + 4u + i]);
        }}
        acc += d * s0;
    }}"#
    )
}

fn mxfp4_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n_blocks = n_in >> 5u;
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += {lanes}u) {{
        ulong b = row_off + ulong(b_idx) * 17ul;
        float d = e8m0_half(uint(w[b]));
        uint xb = b_idx * 8u;
        float s0 = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {{
            uint wv = load_u32_1b(w, b + 1ul + ulong(i) * 4ul);
            s0 += dot(mxfp4_kv4(wv & 0x0f0f0f0fu), x4[xb + i])
                + dot(mxfp4_kv4((wv >> 4u) & 0x0f0f0f0fu), x4[xb + 4u + i]);
        }}
        acc += d * s0;
    }}"#
    )
}

fn bf16_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n4 = n_in >> 2u;
    const device uint* row_u = reinterpret_cast<const device uint*>(w + row_off);
    for (uint i = lane; i < n4; i += {lanes}u) {{
        uint w0 = row_u[i * 2u], w1 = row_u[i * 2u + 1u];
        float4 q = float4(
            as_type<float>((w0 & 0xffffu) << 16u),
            as_type<float>(w0 & 0xffff0000u),
            as_type<float>((w1 & 0xffffu) << 16u),
            as_type<float>(w1 & 0xffff0000u));
        acc += dot(q, x4[i]);
    }}"#
    )
}

fn f16_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n4 = n_in >> 2u;
    const device uint* row_u = reinterpret_cast<const device uint*>(w + row_off);
    for (uint i = lane; i < n4; i += {lanes}u) {{
        half2 h0 = as_type<half2>(row_u[i * 2u]);
        half2 h1 = as_type<half2>(row_u[i * 2u + 1u]);
        acc += dot(float4(h0.x, h0.y, h1.x, h1.y), x4[i]);
    }}"#
    )
}

fn f32_row_dot(lanes: usize) -> String {
    format!(
        r#"    uint n4 = n_in >> 2u;
    const device float4* row_f4 = reinterpret_cast<const device float4*>(w + row_off);
    for (uint i = lane; i < n4; i += {lanes}u) {{
        acc += dot(row_f4[i], x4[i]);
    }}"#
    )
}

fn batch_dot_body(ty: GgmlType) -> String {
    match ty {
        GgmlType::Q4K => r#"    uint n_blocks = n_in >> 8u, n_items = n_blocks * 8u;
    const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + row_off);
    const float4 one = float4(1.0f);
    for (uint it = lane; it < n_items; it += 16u) {
        uint b = it >> 3u, j = it & 7u, v0 = b * 9u, c = j >> 1u;
        uint4 hdr = row_w4[v0];
        uint4 qv = row_w4[v0 + 1u + j];
        half2 dd = as_type<half2>(hdr.x);
        float d = float(dd.x), dm = float(dd.y);
        uint2 a = q4k_sc_mn(2u * c, hdr.y, hdr.z, hdr.w);
        uint2 bb = q4k_sc_mn(2u * c + 1u, hdr.y, hdr.z, hdr.w);
        float kl = d * float(a.x), ml = dm * float(a.y), kh = d * float(bb.x), mh = dm * float(bb.y);
        float4 ql0 = unsigned_bytes(qv.x & 0x0f0f0f0fu), ql1 = unsigned_bytes(qv.y & 0x0f0f0f0fu);
        float4 ql2 = unsigned_bytes(qv.z & 0x0f0f0f0fu), ql3 = unsigned_bytes(qv.w & 0x0f0f0f0fu);
        float4 qh0 = unsigned_bytes((qv.x >> 4u) & 0x0f0f0f0fu), qh1 = unsigned_bytes((qv.y >> 4u) & 0x0f0f0f0fu);
        float4 qh2 = unsigned_bytes((qv.z >> 4u) & 0x0f0f0f0fu), qh3 = unsigned_bytes((qv.w >> 4u) & 0x0f0f0f0fu);
        uint xo_base = b * 64u + c * 16u + (j & 1u) * 4u;
        for (uint r = 0u; r < nr; ++r) {
            uint xo = (r0 + r) * stride4 + xo_base;
            float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
            float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
            acc[r] += kl * (dot(ql0, xl0) + dot(ql1, xl1) + dot(ql2, xl2) + dot(ql3, xl3))
                    - ml * dot(xl0 + xl1 + xl2 + xl3, one)
                    + kh * (dot(qh0, xh0) + dot(qh1, xh1) + dot(qh2, xh2) + dot(qh3, xh3))
                    - mh * dot(xh0 + xh1 + xh2 + xh3, one);
        }
    }"#
        .to_string(),
        GgmlType::Q5K => r#"    uint n_blocks = n_in >> 8u, n_items = n_blocks * 8u;
    const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + row_off);
    const float4 one = float4(1.0f);
    const uint m = 0x0f0f0f0fu, hm = 0x01010101u;
    for (uint it = lane; it < n_items; it += 16u) {
        uint b = it >> 3u, j = it & 7u, v0 = b * 11u, c = j >> 1u;
        uint sh = 2u * c, shh = sh + 1u;
        uint4 hdr = row_w4[v0], hv = row_w4[v0 + 1u + (j & 1u)], qv = row_w4[v0 + 3u + j];
        half2 dd = as_type<half2>(hdr.x);
        float d = float(dd.x), dm = float(dd.y);
        uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w), bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
        float kl = d * float(a.x), ml = dm * float(a.y), kh = d * float(bb.x), mh = dm * float(bb.y);
        float4 ql0 = unsigned_bytes((qv.x & m) | (((hv.x >> sh) & hm) << 4u));
        float4 ql1 = unsigned_bytes((qv.y & m) | (((hv.y >> sh) & hm) << 4u));
        float4 ql2 = unsigned_bytes((qv.z & m) | (((hv.z >> sh) & hm) << 4u));
        float4 ql3 = unsigned_bytes((qv.w & m) | (((hv.w >> sh) & hm) << 4u));
        float4 qh0 = unsigned_bytes(((qv.x >> 4u) & m) | (((hv.x >> shh) & hm) << 4u));
        float4 qh1 = unsigned_bytes(((qv.y >> 4u) & m) | (((hv.y >> shh) & hm) << 4u));
        float4 qh2 = unsigned_bytes(((qv.z >> 4u) & m) | (((hv.z >> shh) & hm) << 4u));
        float4 qh3 = unsigned_bytes(((qv.w >> 4u) & m) | (((hv.w >> shh) & hm) << 4u));
        uint xo_base = b * 64u + c * 16u + (j & 1u) * 4u;
        for (uint r = 0u; r < nr; ++r) {
            uint xo = (r0 + r) * stride4 + xo_base;
            float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
            float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
            acc[r] += kl * (dot(ql0, xl0) + dot(ql1, xl1) + dot(ql2, xl2) + dot(ql3, xl3))
                    - ml * dot(xl0 + xl1 + xl2 + xl3, one)
                    + kh * (dot(qh0, xh0) + dot(qh1, xh1) + dot(qh2, xh2) + dot(qh3, xh3))
                    - mh * dot(xh0 + xh1 + xh2 + xh3, one);
        }
    }"#
        .to_string(),
        GgmlType::Q6K => r#"    uint n_blocks = n_in >> 8u, n_items = n_blocks * 4u;
    for (uint it = lane; it < n_items; it += 16u) {
        uint b_idx = it >> 2u, j = it & 3u, half_idx = j >> 1u, is_idx = j & 1u;
        ulong b = row_off + ulong(b_idx) * 210ul;
        float d = load_f16_2b(w, b + 208ul);
        const device char* sc_ptr = reinterpret_cast<const device char*>(w + b + 192ul + ulong(half_idx) * 8ul);
        float ds0 = d * float(sc_ptr[is_idx + 0u]), ds2 = d * float(sc_ptr[is_idx + 2u]);
        float ds4 = d * float(sc_ptr[is_idx + 4u]), ds6 = d * float(sc_ptr[is_idx + 6u]);
        ulong ql_base = b + ulong(half_idx) * 64ul + ulong(is_idx) * 16ul;
        ulong qh_base = b + 128ul + ulong(half_idx) * 32ul + ulong(is_idx) * 16ul;
        uint xo_base = b_idx * 64u + half_idx * 32u + is_idx * 4u;
        for (uint i = 0u; i < 4u; ++i) {
            uint ql0 = load_u32_2b(w, ql_base + ulong(i) * 4ul);
            uint ql32 = load_u32_2b(w, ql_base + 32ul + ulong(i) * 4ul);
            uint qhw = load_u32_2b(w, qh_base + ulong(i) * 4ul);
            float4 q1 = ds0 * q6_bytes((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u));
            float4 q2 = ds2 * q6_bytes((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u));
            float4 q3 = ds4 * q6_bytes(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u));
            float4 q4 = ds6 * q6_bytes(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u));
            for (uint r = 0u; r < nr; ++r) {
                uint xo = (r0 + r) * stride4 + xo_base + i;
                acc[r] += dot(q1, x4[xo]) + dot(q2, x4[xo + 8u]) + dot(q3, x4[xo + 16u]) + dot(q4, x4[xo + 24u]);
            }
        }
    }"#
        .to_string(),
        GgmlType::Q2K => r#"    uint n_blocks = n_in >> 8u, n_items = n_blocks * 8u;
    const device uint* w_u32 = reinterpret_cast<const device uint*>(w + row_off);
    const float4 one = float4(1.0f);
    for (uint it = lane; it < n_items; it += 16u) {
        uint b_idx = it >> 3u, j = it & 7u, bw = b_idx * 21u;
        uint h = j >> 2u, jj = j & 3u, sh = jj * 2u;
        half2 dm = as_type<half2>(w_u32[bw + 20u]);
        float d = float(dm.x), dmin = float(dm.y);
        uint is0 = h * 8u + jj * 2u;
        uint sw = w_u32[bw + (is0 >> 2u)] >> ((is0 & 3u) * 8u);
        uint qbase = bw + 4u + h * 8u;
        uint xo_base = b_idx * 64u + h * 32u + jj * 8u;
        for (uint g = 0u; g < 2u; ++g) {
            uint sc = (sw >> (g * 8u)) & 0xffu;
            float dl = d * float(sc & 15u), ml = dmin * float(sc >> 4u);
            for (uint i = 0u; i < 4u; ++i) {
                uint wv = w_u32[qbase + g * 4u + i];
                float4 qv = unsigned_bytes((wv >> sh) & 0x03030303u);
                for (uint r = 0u; r < nr; ++r) {
                    float4 xv = x4[(r0 + r) * stride4 + xo_base + g * 4u + i];
                    acc[r] += dl * dot(qv, xv) - ml * dot(xv, one);
                }
            }
        }
    }"#
        .to_string(),
        GgmlType::Q3K => r#"    uint n_blocks = n_in >> 8u, n_items = n_blocks * 8u;
    for (uint it = lane; it < n_items; it += 16u) {
        uint b_idx = it >> 3u, j = it & 7u;
        ulong b = row_off + ulong(b_idx) * 110ul;
        uint h = j >> 2u, jj = j & 3u, sh = jj * 2u, bi = h * 4u + jj;
        float d = load_f16_2b(w, b + 108ul);
        uint a0 = load_u32_2b(w, b + 96ul), a1 = load_u32_2b(w, b + 100ul), tmp = load_u32_2b(w, b + 104ul);
        uint is0 = h * 8u + jj * 2u, kw = is0 >> 2u;
        uint uw = ((select(a0, a1, (kw & 1u) == 1u) >> ((kw >> 1u) * 4u)) & 0x0f0f0f0fu)
                | (((tmp >> (kw * 2u)) & 0x03030303u) << 4u);
        uint sw = uw >> ((is0 & 3u) * 8u);
        ulong qbase = b + 32ul + ulong(h) * 32ul;
        uint xo_base = b_idx * 64u + h * 32u + jj * 8u;
        for (uint g = 0u; g < 2u; ++g) {
            float dl = d * (float((sw >> (g * 8u)) & 0xffu) - 32.0f);
            for (uint i = 0u; i < 4u; ++i) {
                uint wi = g * 4u + i;
                uint qw = load_u32_2b(w, qbase + ulong(wi) * 4ul);
                uint hw = load_u32_2b(w, b + ulong(wi) * 4ul);
                float4 qv = dl * q3_bytes(((qw >> sh) & 0x03030303u) | (((hw >> bi) & 0x01010101u) << 2u));
                for (uint r = 0u; r < nr; ++r) {
                    acc[r] += dot(qv, x4[(r0 + r) * stride4 + xo_base + wi]);
                }
            }
        }
    }"#
        .to_string(),
        GgmlType::Q4_0 => r#"    uint n_blocks = n_in >> 5u;
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += 16u) {
        ulong b = row_off + ulong(b_idx) * 18ul;
        float d = load_f16_2b(w, b);
        uint xb_base = b_idx * 8u;
        for (uint i = 0u; i < 4u; ++i) {
            uint wv = load_u32_2b(w, b + 2ul + ulong(i) * 4ul);
            float4 q0 = d * q4_bytes(wv & 0x0f0f0f0fu);
            float4 q1 = d * q4_bytes((wv >> 4u) & 0x0f0f0f0fu);
            for (uint r = 0u; r < nr; ++r) {
                uint xb = (r0 + r) * stride4 + xb_base + i;
                acc[r] += dot(q0, x4[xb]) + dot(q1, x4[xb + 4u]);
            }
        }
    }"#
        .to_string(),
        GgmlType::Q5_0 => r#"    uint n_blocks = n_in >> 5u;
    const device ushort* p0 = reinterpret_cast<const device ushort*>(w + row_off);
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += 16u) {
        uint bo = b_idx * 11u;
        float d = float(as_type<half>(p0[bo]));
        uint qh = uint(p0[bo + 1u]) | (uint(p0[bo + 2u]) << 16u);
        uint xb_base = b_idx * 8u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint wv = uint(p0[bo + 3u + i * 2u]) | (uint(p0[bo + 4u + i * 2u]) << 16u);
            uint e = i * 4u;
            float4 q0 = d * q5_bytes((wv & 0x0f0f0f0fu) | qh_spread(qh >> e));
            float4 q1 = d * q5_bytes(((wv >> 4u) & 0x0f0f0f0fu) | qh_spread(qh >> (e + 16u)));
            for (uint r = 0u; r < nr; ++r) {
                uint xb = (r0 + r) * stride4 + xb_base + i;
                acc[r] += dot(q0, x4[xb]) + dot(q1, x4[xb + 4u]);
            }
        }
    }"#
        .to_string(),
        GgmlType::Q5_1 => r#"    uint n_blocks = n_in >> 5u;
    const device uint* w_u32 = reinterpret_cast<const device uint*>(w + row_off);
    const float4 one = float4(1.0f);
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += 16u) {
        uint bw = b_idx * 6u;
        half2 dm = as_type<half2>(w_u32[bw]);
        float d = float(dm.x), mn = float(dm.y);
        uint qh = w_u32[bw + 1u];
        uint xb_base = b_idx * 8u;
        for (uint i = 0u; i < 4u; ++i) {
            uint wv = w_u32[bw + 2u + i];
            uint e = i * 4u;
            float4 q0 = d * unsigned_bytes((wv & 0x0f0f0f0fu) | qh_spread((qh >> e) & 0xfu));
            float4 q1 = d * unsigned_bytes(((wv >> 4u) & 0x0f0f0f0fu) | qh_spread((qh >> (e + 16u)) & 0xfu));
            for (uint r = 0u; r < nr; ++r) {
                uint xb = (r0 + r) * stride4 + xb_base + i;
                float4 x0 = x4[xb], x1 = x4[xb + 4u];
                acc[r] += dot(q0, x0) + dot(q1, x1) + mn * dot(x0 + x1, one);
            }
        }
    }"#
        .to_string(),
        GgmlType::Q8_0 => r#"    uint n_blocks = n_in >> 5u;
    const device uint* w_u32 = reinterpret_cast<const device uint*>(w);
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += 16u) {
        ulong b = row_off + ulong(b_idx) * 34ul;
        ulong wb = b >> 2ul;
        bool odd = (b & 2ul) != 0ul;
        uint w0 = w_u32[wb], w1 = w_u32[wb + 1ul], w2 = w_u32[wb + 2ul], w3 = w_u32[wb + 3ul];
        uint w4 = w_u32[wb + 4ul], w5 = w_u32[wb + 5ul], w6 = w_u32[wb + 6ul], w7 = w_u32[wb + 7ul];
        uint w8 = w_u32[wb + 8ul];
        float d = float(as_type<half>(ushort(odd ? (w0 >> 16u) : (w0 & 0xffffu))));
        float4 q0 = d * signed_bytes(odd ? w1 : ((w0 >> 16u) | (w1 << 16u)));
        float4 q1 = d * signed_bytes(odd ? w2 : ((w1 >> 16u) | (w2 << 16u)));
        float4 q2 = d * signed_bytes(odd ? w3 : ((w2 >> 16u) | (w3 << 16u)));
        float4 q3 = d * signed_bytes(odd ? w4 : ((w3 >> 16u) | (w4 << 16u)));
        float4 q4 = d * signed_bytes(odd ? w5 : ((w4 >> 16u) | (w5 << 16u)));
        float4 q5 = d * signed_bytes(odd ? w6 : ((w5 >> 16u) | (w6 << 16u)));
        float4 q6 = d * signed_bytes(odd ? w7 : ((w6 >> 16u) | (w7 << 16u)));
        float4 q7 = d * signed_bytes(odd ? w8 : ((w7 >> 16u) | (w8 << 16u)));
        uint xb_base = b_idx * 8u;
        for (uint r = 0u; r < nr; ++r) {
            uint xb = (r0 + r) * stride4 + xb_base;
            acc[r] += dot(q0, x4[xb]) + dot(q1, x4[xb + 1u]) + dot(q2, x4[xb + 2u]) + dot(q3, x4[xb + 3u])
                    + dot(q4, x4[xb + 4u]) + dot(q5, x4[xb + 5u]) + dot(q6, x4[xb + 6u]) + dot(q7, x4[xb + 7u]);
        }
    }"#
        .to_string(),
        GgmlType::IQ4NL => r#"    uint n_blocks = n_in >> 5u;
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += 16u) {
        ulong b = row_off + ulong(b_idx) * 18ul;
        float d = load_f16_2b(w, b);
        uint xb_base = b_idx * 8u;
        for (uint i = 0u; i < 4u; ++i) {
            uint wv = load_u32_2b(w, b + 2ul + ulong(i) * 4ul);
            float4 q0 = d * iq4nl_vec4(wv & 0x0f0f0f0fu);
            float4 q1 = d * iq4nl_vec4((wv >> 4u) & 0x0f0f0f0fu);
            for (uint r = 0u; r < nr; ++r) {
                uint xb = (r0 + r) * stride4 + xb_base + i;
                acc[r] += dot(q0, x4[xb]) + dot(q1, x4[xb + 4u]);
            }
        }
    }"#
        .to_string(),
        GgmlType::MXFP4 => r#"    uint n_blocks = n_in >> 5u;
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += 16u) {
        ulong b = row_off + ulong(b_idx) * 17ul;
        float d = e8m0_half(uint(w[b]));
        uint xb_base = b_idx * 8u;
        for (uint i = 0u; i < 4u; ++i) {
            uint wv = load_u32_1b(w, b + 1ul + ulong(i) * 4ul);
            float4 q0 = d * mxfp4_kv4(wv & 0x0f0f0f0fu);
            float4 q1 = d * mxfp4_kv4((wv >> 4u) & 0x0f0f0f0fu);
            for (uint r = 0u; r < nr; ++r) {
                uint xb = (r0 + r) * stride4 + xb_base + i;
                acc[r] += dot(q0, x4[xb]) + dot(q1, x4[xb + 4u]);
            }
        }
    }"#
        .to_string(),
        GgmlType::BF16 => r#"    const device uint* row_u = reinterpret_cast<const device uint*>(w + row_off);
    for (uint i = lane; i < stride4; i += 16u) {
        uint w0 = row_u[i * 2u], w1 = row_u[i * 2u + 1u];
        float4 q = float4(
            as_type<float>((w0 & 0xffffu) << 16u),
            as_type<float>(w0 & 0xffff0000u),
            as_type<float>((w1 & 0xffffu) << 16u),
            as_type<float>(w1 & 0xffff0000u));
        for (uint r = 0u; r < nr; ++r) {
            acc[r] += dot(q, x4[(r0 + r) * stride4 + i]);
        }
    }"#
        .to_string(),
        GgmlType::F16 => r#"    const device uint* row_u = reinterpret_cast<const device uint*>(w + row_off);
    for (uint i = lane; i < stride4; i += 16u) {
        half2 h0 = as_type<half2>(row_u[i * 2u]);
        half2 h1 = as_type<half2>(row_u[i * 2u + 1u]);
        float4 q = float4(h0.x, h0.y, h1.x, h1.y);
        for (uint r = 0u; r < nr; ++r) {
            acc[r] += dot(q, x4[(r0 + r) * stride4 + i]);
        }
    }"#
        .to_string(),
        GgmlType::F32 => r#"    const device float4* row_f4 = reinterpret_cast<const device float4*>(w + row_off);
    for (uint i = lane; i < stride4; i += 16u) {
        float4 q = row_f4[i];
        for (uint r = 0u; r < nr; ++r) {
            acc[r] += dot(q, x4[(r0 + r) * stride4 + i]);
        }
    }"#
        .to_string(),
        _ => unreachable!("unsupported type in batch_dot_body"),
    }
}

/// High-bandwidth `R=2` rows-per-lane-group GEMV and `mul_mat_id` kernels compiled in `fast_lib`.
const MSL_R2_FAST_KERNELS: &str = r#"
inline void mmv_q4k_r2_pair(
    const device uchar* base0,
    ulong row_bytes,
    bool valid1,
    const device float4* x4,
    uint n_blocks,
    uint lane,
    thread float& acc0,
    thread float& acc1)
{
    const device uint4* r0 = reinterpret_cast<const device uint4*>(base0);
    const device uint4* r1 = reinterpret_cast<const device uint4*>(base0 + row_bytes);
    const float4 one = float4(1.0f);
    uint c = lane >> 1u, sh0 = 2u * c, sh1 = sh0 + 1u;
    uint xo = c * 16u + (lane & 1u) * 4u, v0 = 0u;
    for (uint b = 0u; b < n_blocks; ++b, v0 += 9u, xo += 64u) {
        uint4 hdr0 = r0[v0], qv0 = r0[v0 + 1u + lane];
        uint4 hdr1 = uint4(0u), qv1 = uint4(0u);
        if (valid1) { hdr1 = r1[v0]; qv1 = r1[v0 + 1u + lane]; }
        half2 dd0 = as_type<half2>(hdr0.x), dd1 = as_type<half2>(hdr1.x);
        float d0 = float(dd0.x), dm0 = float(dd0.y), d1 = float(dd1.x), dm1 = float(dd1.y);
        uint2 a0 = q4k_sc_mn(sh0, hdr0.y, hdr0.z, hdr0.w), b0 = q4k_sc_mn(sh1, hdr0.y, hdr0.z, hdr0.w);
        uint2 a1 = q4k_sc_mn(sh0, hdr1.y, hdr1.z, hdr1.w), b1 = q4k_sc_mn(sh1, hdr1.y, hdr1.z, hdr1.w);
        {
            float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
            float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
            float dql0 = dot(unsigned_bytes(qv0.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv0.y & 0x0f0f0f0fu), xl1)
                       + dot(unsigned_bytes(qv0.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv0.w & 0x0f0f0f0fu), xl3);
            acc0 += (d0 * float(a0.x)) * dql0 - (dm0 * float(a0.y)) * sxl;
            if (valid1) {
                float dql1 = dot(unsigned_bytes(qv1.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv1.y & 0x0f0f0f0fu), xl1)
                           + dot(unsigned_bytes(qv1.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv1.w & 0x0f0f0f0fu), xl3);
                acc1 += (d1 * float(a1.x)) * dql1 - (dm1 * float(a1.y)) * sxl;
            }
        }
        {
            float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
            float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
            float dqh0 = dot(unsigned_bytes((qv0.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv0.y >> 4u) & 0x0f0f0f0fu), xh1)
                       + dot(unsigned_bytes((qv0.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv0.w >> 4u) & 0x0f0f0f0fu), xh3);
            acc0 += (d0 * float(b0.x)) * dqh0 - (dm0 * float(b0.y)) * sxh;
            if (valid1) {
                float dqh1 = dot(unsigned_bytes((qv1.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv1.y >> 4u) & 0x0f0f0f0fu), xh1)
                           + dot(unsigned_bytes((qv1.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv1.w >> 4u) & 0x0f0f0f0fu), xh3);
                acc1 += (d1 * float(b1.x)) * dqh1 - (dm1 * float(b1.y)) * sxh;
            }
        }
    }
}

inline void mmv_q5_0_r2_pair(
    const device uchar* base0,
    ulong row_bytes,
    bool valid1,
    const device float4* x4,
    uint n_blocks,
    uint lane,
    thread float& acc0,
    thread float& acc1)
{
    const device ushort* p0 = reinterpret_cast<const device ushort*>(base0);
    const device ushort* p1 = reinterpret_cast<const device ushort*>(base0 + row_bytes);
    const float4 one = float4(1.0f);
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += 8u) {
        uint bo = b_idx * 11u;
        float d0 = float(as_type<half>(p0[bo]));
        uint qh0 = uint(p0[bo + 1u]) | (uint(p0[bo + 2u]) << 16u);
        float d1 = 0.0f;
        uint qh1 = 0u;
        if (valid1) {
            d1 = float(as_type<half>(p1[bo]));
            qh1 = uint(p1[bo + 1u]) | (uint(p1[bo + 2u]) << 16u);
        }
        uint xb = b_idx * 8u;
        float s0 = 0.0f, s1 = 0.0f, sx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint w0 = uint(p0[bo + 3u + i * 2u]) | (uint(p0[bo + 4u + i * 2u]) << 16u);
            uint e = i * 4u;
            float4 x0 = x4[xb + i], x1 = x4[xb + 4u + i];
            sx += dot(x0 + x1, one);
            s0 += dot(unsigned_bytes((w0 & 0x0f0f0f0fu) | qh_spread(qh0 >> e)), x0)
                + dot(unsigned_bytes(((w0 >> 4u) & 0x0f0f0f0fu) | qh_spread(qh0 >> (e + 16u))), x1);
            if (valid1) {
                uint w1 = uint(p1[bo + 3u + i * 2u]) | (uint(p1[bo + 4u + i * 2u]) << 16u);
                s1 += dot(unsigned_bytes((w1 & 0x0f0f0f0fu) | qh_spread(qh1 >> e)), x0)
                    + dot(unsigned_bytes(((w1 >> 4u) & 0x0f0f0f0fu) | qh_spread(qh1 >> (e + 16u))), x1);
            }
        }
        float sub16 = 16.0f * sx;
        acc0 += d0 * (s0 - sub16);
        if (valid1) acc1 += d1 * (s1 - sub16);
    }
}

inline void mmv_q5_1_r2_pair(
    const device uchar* base0,
    ulong row_bytes,
    bool valid1,
    const device float4* x4,
    uint n_blocks,
    uint lane,
    thread float& acc0,
    thread float& acc1)
{
    const device uint* u0 = reinterpret_cast<const device uint*>(base0);
    const device uint* u1 = reinterpret_cast<const device uint*>(base0 + row_bytes);
    const float4 one = float4(1.0f);
    for (uint b_idx = lane; b_idx < n_blocks; b_idx += 8u) {
        uint bw = b_idx * 6u;
        half2 dm0 = as_type<half2>(u0[bw]);
        float d0 = float(dm0.x), mn0 = float(dm0.y);
        uint qh0 = u0[bw + 1u];
        float d1 = 0.0f, mn1 = 0.0f;
        uint qh1 = 0u;
        if (valid1) {
            half2 dm1 = as_type<half2>(u1[bw]);
            d1 = float(dm1.x); mn1 = float(dm1.y);
            qh1 = u1[bw + 1u];
        }
        uint xb = b_idx * 8u;
        float s0 = 0.0f, s1 = 0.0f, sx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint w0 = u0[bw + 2u + i];
            uint e = i * 4u;
            float4 x0 = x4[xb + i], x1 = x4[xb + 4u + i];
            sx += dot(x0 + x1, one);
            s0 += dot(unsigned_bytes((w0 & 0x0f0f0f0fu) | qh_spread((qh0 >> e) & 0xfu)), x0)
                + dot(unsigned_bytes(((w0 >> 4u) & 0x0f0f0f0fu) | qh_spread((qh0 >> (e + 16u)) & 0xfu)), x1);
            if (valid1) {
                uint w1 = u1[bw + 2u + i];
                s1 += dot(unsigned_bytes((w1 & 0x0f0f0f0fu) | qh_spread((qh1 >> e) & 0xfu)), x0)
                    + dot(unsigned_bytes(((w1 >> 4u) & 0x0f0f0f0fu) | qh_spread((qh1 >> (e + 16u)) & 0xfu)), x1);
            }
        }
        acc0 += d0 * s0 + mn0 * sx;
        if (valid1) acc1 += d1 * s1 + mn1 * sx;
    }
}

inline void mmv_q8_0_r2_pair(
    const device uchar* base0,
    ulong row_bytes,
    bool valid1,
    const device float4* x4,
    uint n_blocks,
    uint lane,
    thread float& acc0,
    thread float& acc1)
{
    const device uchar* r0 = base0;
    const device uchar* r1 = base0 + row_bytes;
    const ulong qoff = 2ul + ulong(lane) * 4ul;
    for (uint b = 0u; b < n_blocks; ++b, r0 += 34ul, r1 += 34ul) {
        const float d0 = load_f16_2b(r0, 0ul);
        const char4 q0 = *reinterpret_cast<const device char4*>(r0 + qoff);
        float d1 = 0.0f;
        char4 q1 = char4(0);
        if (valid1) {
            d1 = load_f16_2b(r1, 0ul);
            q1 = *reinterpret_cast<const device char4*>(r1 + qoff);
        }
        const float4 xv = x4[b * 8u + lane];
        acc0 += d0 * dot(float4(q0), xv);
        if (valid1) acc1 += d1 * dot(float4(q1), xv);
    }
}

kernel void mmv_q4k_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 3u, lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u, row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        mmv_q4k_r2_pair(base0, ulong(p.row_bytes), valid1, x4, p.n_in >> 8u, lane, acc0, acc1);
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (lane == 0u) {
        if (valid0) out[p.out_off + row0] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[p.out_off + row1] = apply_epilogue(acc1, p.epilogue);
    }
}

kernel void mmv_q5k_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 3u, lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u, row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        uint n_blocks = p.n_in >> 8u;
        const device uchar* base = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        const device uint4* r0 = reinterpret_cast<const device uint4*>(base);
        const device uint4* r1 = reinterpret_cast<const device uint4*>(base + ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        const uint m = 0x0f0f0f0fu, hm = 0x01010101u;
        uint c = lane >> 1u, sh = 2u * c, shh = sh + 1u, hv_off = 1u + (lane & 1u);
        uint xo = c * 16u + (lane & 1u) * 4u, v0 = 0u;
        for (uint b = 0u; b < n_blocks; ++b, v0 += 11u, xo += 64u) {
            uint4 hdr0 = r0[v0], hv0 = r0[v0 + hv_off], qv0 = r0[v0 + 3u + lane];
            uint4 hdr1 = uint4(0u), hv1 = uint4(0u), qv1 = uint4(0u);
            if (valid1) { hdr1 = r1[v0]; hv1 = r1[v0 + hv_off]; qv1 = r1[v0 + 3u + lane]; }
            half2 dd0 = as_type<half2>(hdr0.x), dd1 = as_type<half2>(hdr1.x);
            float d0 = float(dd0.x), dm0 = float(dd0.y), d1 = float(dd1.x), dm1 = float(dd1.y);
            uint2 a0 = q4k_sc_mn(sh, hdr0.y, hdr0.z, hdr0.w), b0 = q4k_sc_mn(shh, hdr0.y, hdr0.z, hdr0.w);
            uint2 a1 = q4k_sc_mn(sh, hdr1.y, hdr1.z, hdr1.w), b1 = q4k_sc_mn(shh, hdr1.y, hdr1.z, hdr1.w);
            {
                float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                float dql0 = dot(unsigned_bytes((qv0.x & m) | (((hv0.x >> sh) & hm) << 4u)), xl0)
                           + dot(unsigned_bytes((qv0.y & m) | (((hv0.y >> sh) & hm) << 4u)), xl1)
                           + dot(unsigned_bytes((qv0.z & m) | (((hv0.z >> sh) & hm) << 4u)), xl2)
                           + dot(unsigned_bytes((qv0.w & m) | (((hv0.w >> sh) & hm) << 4u)), xl3);
                acc0 += (d0 * float(a0.x)) * dql0 - (dm0 * float(a0.y)) * sxl;
                if (valid1) {
                    float dql1 = dot(unsigned_bytes((qv1.x & m) | (((hv1.x >> sh) & hm) << 4u)), xl0)
                               + dot(unsigned_bytes((qv1.y & m) | (((hv1.y >> sh) & hm) << 4u)), xl1)
                               + dot(unsigned_bytes((qv1.z & m) | (((hv1.z >> sh) & hm) << 4u)), xl2)
                               + dot(unsigned_bytes((qv1.w & m) | (((hv1.w >> sh) & hm) << 4u)), xl3);
                    acc1 += (d1 * float(a1.x)) * dql1 - (dm1 * float(a1.y)) * sxl;
                }
            }
            {
                float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                float dqh0 = dot(unsigned_bytes(((qv0.x >> 4u) & m) | (((hv0.x >> shh) & hm) << 4u)), xh0)
                           + dot(unsigned_bytes(((qv0.y >> 4u) & m) | (((hv0.y >> shh) & hm) << 4u)), xh1)
                           + dot(unsigned_bytes(((qv0.z >> 4u) & m) | (((hv0.z >> shh) & hm) << 4u)), xh2)
                           + dot(unsigned_bytes(((qv0.w >> 4u) & m) | (((hv0.w >> shh) & hm) << 4u)), xh3);
                acc0 += (d0 * float(b0.x)) * dqh0 - (dm0 * float(b0.y)) * sxh;
                if (valid1) {
                    float dqh1 = dot(unsigned_bytes(((qv1.x >> 4u) & m) | (((hv1.x >> shh) & hm) << 4u)), xh0)
                               + dot(unsigned_bytes(((qv1.y >> 4u) & m) | (((hv1.y >> shh) & hm) << 4u)), xh1)
                               + dot(unsigned_bytes(((qv1.z >> 4u) & m) | (((hv1.z >> shh) & hm) << 4u)), xh2)
                               + dot(unsigned_bytes(((qv1.w >> 4u) & m) | (((hv1.w >> shh) & hm) << 4u)), xh3);
                    acc1 += (d1 * float(b1.x)) * dqh1 - (dm1 * float(b1.y)) * sxh;
                }
            }
        }
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (lane == 0u) {
        if (valid0) out[p.out_off + row0] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[p.out_off + row1] = apply_epilogue(acc1, p.epilogue);
    }
}

kernel void mmv_q6k_llama_r2(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sgitg = tid >> 5u, tiisg = tid & 31u;
    constexpr uchar kmask1 = 0x03u, kmask2 = 0x0Cu, kmask3 = 0x30u, kmask4 = 0xC0u;
    const uint nb = p.n_in >> 8u;
    const uint first_row = (wg.x * 2u + sgitg) * 2u;
    const bool valid0 = (first_row < p.n_out), valid1 = (first_row + 1u < p.n_out);
    float sumf0 = 0.0f, sumf1 = 0.0f;
    if (valid0) {
        const ulong rb = ulong(p.row_bytes);
        const device uchar* row0 = w + ulong(p.byte_off) + ulong(first_row) * rb;
        const device uchar* row1 = row0 + rb;
        const uint t = tiisg >> 1u, ix = tiisg & 1u, ip = t >> 3u, il = t & 7u, l0 = 4u * il;
        const uint is = 8u * ip + (l0 >> 4u);
        const uint y_offset = 128u * ip + l0, q_offset_l = 64u * ip + l0, q_offset_h = 32u * ip + l0;
        float yl[16];
        for (uint i = ix; i < nb; i += 2u) {
            const ulong boff = ulong(i) * 210ul;
            const device float* y = x + i * 256u + y_offset;
            #pragma unroll
            for (uint l = 0u; l < 4u; ++l) {
                yl[4u * l + 0u] = y[l + 0u]; yl[4u * l + 1u] = y[l + 32u];
                yl[4u * l + 2u] = y[l + 64u]; yl[4u * l + 3u] = y[l + 96u];
            }
            {
                uint q1w = load_u32_2b(row0, boff + q_offset_l), q2w = load_u32_2b(row0, boff + q_offset_l + 32ul);
                uint qhw = load_u32_2b(row0, boff + 128ul + q_offset_h);
                const device char* sp = reinterpret_cast<const device char*>(row0 + boff + 192ul + is);
                float d0 = load_f16_2b(row0, boff + 208ul);
                float4 sums = float4(0.0f);
                #pragma unroll
                for (uint l = 0u; l < 4u; ++l) {
                    uchar v1 = uchar(q1w >> (l * 8u)), v2 = uchar(q2w >> (l * 8u)), vh = uchar(qhw >> (l * 8u));
                    sums.x += yl[4u * l + 0u] * float(int((v1 & 0x0Fu) | ((vh & kmask1) << 4u)) - 32);
                    sums.y += yl[4u * l + 1u] * float(int((v2 & 0x0Fu) | ((vh & kmask2) << 2u)) - 32);
                    sums.z += yl[4u * l + 2u] * float(int((v1 >> 4u)   | ((vh & kmask3) << 0u)) - 32);
                    sums.w += yl[4u * l + 3u] * float(int((v2 >> 4u)   | ((vh & kmask4) >> 2u)) - 32);
                }
                sumf0 += d0 * (sums.x * float(sp[0]) + sums.y * float(sp[2]) + sums.z * float(sp[4]) + sums.w * float(sp[6]));
            }
            if (valid1) {
                uint q1w = load_u32_2b(row1, boff + q_offset_l), q2w = load_u32_2b(row1, boff + q_offset_l + 32ul);
                uint qhw = load_u32_2b(row1, boff + 128ul + q_offset_h);
                const device char* sp = reinterpret_cast<const device char*>(row1 + boff + 192ul + is);
                float d1 = load_f16_2b(row1, boff + 208ul);
                float4 sums = float4(0.0f);
                #pragma unroll
                for (uint l = 0u; l < 4u; ++l) {
                    uchar v1 = uchar(q1w >> (l * 8u)), v2 = uchar(q2w >> (l * 8u)), vh = uchar(qhw >> (l * 8u));
                    sums.x += yl[4u * l + 0u] * float(int((v1 & 0x0Fu) | ((vh & kmask1) << 4u)) - 32);
                    sums.y += yl[4u * l + 1u] * float(int((v2 & 0x0Fu) | ((vh & kmask2) << 2u)) - 32);
                    sums.z += yl[4u * l + 2u] * float(int((v1 >> 4u)   | ((vh & kmask3) << 0u)) - 32);
                    sums.w += yl[4u * l + 3u] * float(int((v2 >> 4u)   | ((vh & kmask4) >> 2u)) - 32);
                }
                sumf1 += d1 * (sums.x * float(sp[0]) + sums.y * float(sp[2]) + sums.z * float(sp[4]) + sums.w * float(sp[6]));
            }
        }
    }
    float res0 = simd_sum(sumf0), res1 = simd_sum(sumf1);
    if (tiisg == 0u) {
        if (valid0) out[p.out_off + first_row] = apply_epilogue(res0, p.epilogue);
        if (valid1) out[p.out_off + first_row + 1u] = apply_epilogue(res1, p.epilogue);
    }
}

kernel void mmv_q8_0_l8_r2_s4(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 3u, lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u, row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        mmv_q8_0_r2_pair(base0, ulong(p.row_bytes), valid1, x4, p.n_in >> 5u, lane, acc0, acc1);
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (lane == 0u) {
        if (valid0) out[p.out_off + row0] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[p.out_off + row1] = apply_epilogue(acc1, p.epilogue);
    }
}

kernel void mmv_q8_0_v4_r2_s2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sgitg = tid >> 5u, tiisg = tid & 31u;
    const uint row0 = (wg.x * 2u + sgitg) * 2u, row1 = row0 + 1u;
    const bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const uint n_blocks = p.n_in >> 5u;
        const uint ib0 = tiisg >> 3u, il = tiisg & 7u;
        const ulong rb = ulong(p.row_bytes);
        const device uchar* r0 = w + ulong(p.byte_off) + ulong(row0) * rb + ulong(ib0) * 34ul;
        const device uchar* r1 = r0 + rb;
        const ulong qoff = 2ul + ulong(il) * 4ul;
        for (uint b = ib0; b < n_blocks; b += 4u, r0 += 136ul, r1 += 136ul) {
            const float d0 = load_f16_2b(r0, 0ul);
            const char4 q0 = *reinterpret_cast<const device char4*>(r0 + qoff);
            float d1 = 0.0f; char4 q1 = char4(0);
            if (valid1) {
                d1 = load_f16_2b(r1, 0ul);
                q1 = *reinterpret_cast<const device char4*>(r1 + qoff);
            }
            const float4 xv = x4[b * 8u + il];
            acc0 += d0 * dot(float4(q0), xv);
            if (valid1) acc1 += d1 * dot(float4(q1), xv);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (tiisg == 0u) {
        if (valid0) out[p.out_off + row0] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[p.out_off + row1] = apply_epilogue(acc1, p.epilogue);
    }
}

kernel void mmv_q5_0_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 3u, lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u, row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        mmv_q5_0_r2_pair(base0, ulong(p.row_bytes), valid1, x4, p.n_in >> 5u, lane, acc0, acc1);
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (lane == 0u) {
        if (valid0) out[p.out_off + row0] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[p.out_off + row1] = apply_epilogue(acc1, p.epilogue);
    }
}

kernel void mmv_q5_1_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 3u, lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u, row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        mmv_q5_1_r2_pair(base0, ulong(p.row_bytes), valid1, x4, p.n_in >> 5u, lane, acc0, acc1);
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (lane == 0u) {
        if (valid0) out[p.out_off + row0] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[p.out_off + row1] = apply_epilogue(acc1, p.epilogue);
    }
}

kernel void mmv_q4k_mmi_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb], x_row = jobs[jb + 2u], out_slot = jobs[jb + 10u];
    uint sub = tid >> 3u, lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u, row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row0) * ulong(p.row_bytes);
        const device float4* xr4 = x4 + ulong(x_row) * ulong(p.n_in >> 2u);
        mmv_q4k_r2_pair(base0, ulong(p.row_bytes), valid1, xr4, p.n_in >> 8u, lane, acc0, acc1);
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (lane == 0u) {
        ulong ob = ulong(out_slot) * ulong(p.n_out);
        if (valid0) out[ob + ulong(row0)] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[ob + ulong(row1)] = apply_epilogue(acc1, p.epilogue);
    }
}

kernel void mmv_q5_0_mmi_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb], x_row = jobs[jb + 2u], out_slot = jobs[jb + 10u];
    uint sub = tid >> 3u, lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u, row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row0) * ulong(p.row_bytes);
        const device float4* xr4 = x4 + ulong(x_row) * ulong(p.n_in >> 2u);
        mmv_q5_0_r2_pair(base0, ulong(p.row_bytes), valid1, xr4, p.n_in >> 5u, lane, acc0, acc1);
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (lane == 0u) {
        ulong ob = ulong(out_slot) * ulong(p.n_out);
        if (valid0) out[ob + ulong(row0)] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[ob + ulong(row1)] = apply_epilogue(acc1, p.epilogue);
    }
}

kernel void mmv_q5_1_mmi_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb], x_row = jobs[jb + 2u], out_slot = jobs[jb + 10u];
    uint sub = tid >> 3u, lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u, row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row0) * ulong(p.row_bytes);
        const device float4* xr4 = x4 + ulong(x_row) * ulong(p.n_in >> 2u);
        mmv_q5_1_r2_pair(base0, ulong(p.row_bytes), valid1, xr4, p.n_in >> 5u, lane, acc0, acc1);
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (lane == 0u) {
        ulong ob = ulong(out_slot) * ulong(p.n_out);
        if (valid0) out[ob + ulong(row0)] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[ob + ulong(row1)] = apply_epilogue(acc1, p.epilogue);
    }
}

kernel void mmv_q8_0_mmi_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb], x_row = jobs[jb + 2u], out_slot = jobs[jb + 10u];
    uint sub = tid >> 3u, lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u, row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out), valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row0) * ulong(p.row_bytes);
        const device float4* xr4 = x4 + ulong(x_row) * ulong(p.n_in >> 2u);
        mmv_q8_0_r2_pair(base0, ulong(p.row_bytes), valid1, xr4, p.n_in >> 5u, lane, acc0, acc1);
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (lane == 0u) {
        ulong ob = ulong(out_slot) * ulong(p.n_out);
        if (valid0) out[ob + ulong(row0)] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[ob + ulong(row1)] = apply_epilogue(acc1, p.epilogue);
    }
}
"#;

const MSL_V4_COALESCED_AND_MMA_KERNELS: &str = r#"
// Coalesced Q4_K R=2 (NSG=2, 64 threads, 16 lanes/row -> 8 rows/TG) for medium n_out (512..16384).
kernel void mmv_q4k_l16_r2_s2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row0 = wg.x * 8u + sub * 2u;
    uint row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out);
    bool valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        uint n_blocks = p.n_in >> 8u;
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        const device uint4* r0 = reinterpret_cast<const device uint4*>(base0);
        const device uint4* r1 = reinterpret_cast<const device uint4*>(base0 + ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        uint b0 = lane >> 3u;
        uint j = lane & 7u;
        uint c = j >> 1u;
        uint sh0 = 2u * c, sh1 = sh0 + 1u;
        uint v0 = b0 * 9u;
        uint xo = b0 * 64u + c * 16u + (j & 1u) * 4u;
        for (uint b = b0; b < n_blocks; b += 2u, v0 += 18u, xo += 128u) {
            uint4 hdr0 = r0[v0], qv0 = r0[v0 + 1u + j];
            uint4 hdr1 = uint4(0u), qv1 = uint4(0u);
            if (valid1) { hdr1 = r1[v0]; qv1 = r1[v0 + 1u + j]; }
            half2 dd0 = as_type<half2>(hdr0.x), dd1 = as_type<half2>(hdr1.x);
            float d0 = float(dd0.x), dm0 = float(dd0.y), d1 = float(dd1.x), dm1 = float(dd1.y);
            uint2 a0 = q4k_sc_mn(sh0, hdr0.y, hdr0.z, hdr0.w), bb0 = q4k_sc_mn(sh1, hdr0.y, hdr0.z, hdr0.w);
            uint2 a1 = q4k_sc_mn(sh0, hdr1.y, hdr1.z, hdr1.w), bb1 = q4k_sc_mn(sh1, hdr1.y, hdr1.z, hdr1.w);
            {
                float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                float dql0 = dot(unsigned_bytes(qv0.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv0.y & 0x0f0f0f0fu), xl1)
                           + dot(unsigned_bytes(qv0.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv0.w & 0x0f0f0f0fu), xl3);
                acc0 += (d0 * float(a0.x)) * dql0 - (dm0 * float(a0.y)) * sxl;
                if (valid1) {
                    float dql1 = dot(unsigned_bytes(qv1.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv1.y & 0x0f0f0f0fu), xl1)
                               + dot(unsigned_bytes(qv1.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv1.w & 0x0f0f0f0fu), xl3);
                    acc1 += (d1 * float(a1.x)) * dql1 - (dm1 * float(a1.y)) * sxl;
                }
            }
            {
                float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                float dqh0 = dot(unsigned_bytes((qv0.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv0.y >> 4u) & 0x0f0f0f0fu), xh1)
                           + dot(unsigned_bytes((qv0.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv0.w >> 4u) & 0x0f0f0f0fu), xh3);
                acc0 += (d0 * float(bb0.x)) * dqh0 - (dm0 * float(bb0.y)) * sxh;
                if (valid1) {
                    float dqh1 = dot(unsigned_bytes((qv1.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv1.y >> 4u) & 0x0f0f0f0fu), xh1)
                               + dot(unsigned_bytes((qv1.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv1.w >> 4u) & 0x0f0f0f0fu), xh3);
                    acc1 += (d1 * float(bb1.x)) * dqh1 - (dm1 * float(bb1.y)) * sxh;
                }
            }
        }
    }
    acc0 = reduce_lanes<16u>(acc0);
    acc1 = reduce_lanes<16u>(acc1);
    if (lane == 0u) {
        if (valid0) out[p.out_off + row0] = apply_epilogue(acc0, p.epilogue);
        if (valid1) out[p.out_off + row1] = apply_epilogue(acc1, p.epilogue);
    }
}

// Coalesced Q8_0 NR0=4 (NSG=2, 64 threads = 8 rows/TG, 4x X reuse, packed_char4).
kernel void mmv_q8_0_v4_r4_s2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sgitg = tid >> 5u;
    const uint tiisg = tid & 31u;
    const uint row0 = (wg.x * 2u + sgitg) * 4u;
    const uint valid_rows = (row0 < p.n_out) ? min(4u, p.n_out - row0) : 0u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (valid_rows > 0u) {
        const uint n_blocks = p.n_in >> 5u;
        const uint ib0 = tiisg >> 3u;
        const uint il = tiisg & 7u;
        const ulong rb = ulong(p.row_bytes);
        const device uchar* r0 = w + ulong(p.byte_off) + ulong(row0) * rb + ulong(ib0) * 34ul;
        const device uchar* r1 = r0 + rb;
        const device uchar* r2 = r1 + rb;
        const device uchar* r3 = r2 + rb;
        const ulong qoff = 2ul + ulong(il) * 4ul;
        if (valid_rows == 4u) {
            for (uint b = ib0; b < n_blocks; b += 4u, r0 += 136ul, r1 += 136ul, r2 += 136ul, r3 += 136ul) {
                const float4 xv = x4[b * 8u + il];
                const float d0 = load_f16_2b(r0, 0ul);
                const float d1 = load_f16_2b(r1, 0ul);
                const float d2 = load_f16_2b(r2, 0ul);
                const float d3 = load_f16_2b(r3, 0ul);
                const packed_char4 q0 = *reinterpret_cast<const device packed_char4*>(r0 + qoff);
                const packed_char4 q1 = *reinterpret_cast<const device packed_char4*>(r1 + qoff);
                const packed_char4 q2 = *reinterpret_cast<const device packed_char4*>(r2 + qoff);
                const packed_char4 q3 = *reinterpret_cast<const device packed_char4*>(r3 + qoff);
                acc0 += d0 * dot(float4(q0), xv);
                acc1 += d1 * dot(float4(q1), xv);
                acc2 += d2 * dot(float4(q2), xv);
                acc3 += d3 * dot(float4(q3), xv);
            }
        } else {
            for (uint b = ib0; b < n_blocks; b += 4u, r0 += 136ul, r1 += 136ul, r2 += 136ul) {
                const float4 xv = x4[b * 8u + il];
                acc0 += load_f16_2b(r0, 0ul) * dot(float4(*reinterpret_cast<const device packed_char4*>(r0 + qoff)), xv);
                if (valid_rows > 1u) acc1 += load_f16_2b(r1, 0ul) * dot(float4(*reinterpret_cast<const device packed_char4*>(r1 + qoff)), xv);
                if (valid_rows > 2u) acc2 += load_f16_2b(r2, 0ul) * dot(float4(*reinterpret_cast<const device packed_char4*>(r2 + qoff)), xv);
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0u) {
        if (valid_rows > 0u) out[p.out_off + row0 + 0u] = apply_epilogue(acc0, p.epilogue);
        if (valid_rows > 1u) out[p.out_off + row0 + 1u] = apply_epilogue(acc1, p.epilogue);
        if (valid_rows > 2u) out[p.out_off + row0 + 2u] = apply_epilogue(acc2, p.epilogue);
        if (valid_rows > 3u) out[p.out_off + row0 + 3u] = apply_epilogue(acc3, p.epilogue);
    }
}

// Coalesced Q5_0 NR0=4 (8 lanes/block, ib += 4): ZERO tail waste on nb % 4 == 0 (e.g. 2688 -> nb=84),
// ONLY 1 float4 register for x, ZERO simd_shuffle, ZERO inner-loop divergence!
inline void mmv_q5_0_r4_sg(
    const device uchar* base0,
    ulong rb,
    uint valid_rows,
    const device float4* x4,
    uint n_blocks,
    uint tiisg,
    thread float (&acc)[4])
{
    const uint ib0 = tiisg >> 3u;
    const uint il = tiisg & 7u;
    const ulong q_off = 6ul + ulong(il & 3u) * 4ul;
    const uint nib_sh = il & 4u;
    const uint qh_sh = il * 4u;
    const device uchar* r0 = base0 + ulong(ib0) * 22ul;
    const device uchar* r1 = r0 + rb;
    const device uchar* r2 = r1 + rb;
    const device uchar* r3 = r2 + rb;
    if (valid_rows == 4u) {
        for (uint ib = ib0; ib < n_blocks; ib += 4u, r0 += 88ul, r1 += 88ul, r2 += 88ul, r3 += 88ul) {
            const float4 xv = x4[ib * 8u + il];
            const float d0 = load_f16_2b(r0, 0ul);
            const float d1 = load_f16_2b(r1, 0ul);
            const float d2 = load_f16_2b(r2, 0ul);
            const float d3 = load_f16_2b(r3, 0ul);
            const uint qh0 = load_u32_2b(r0, 2ul), wv0 = load_u32_2b(r0, q_off);
            const uint qh1 = load_u32_2b(r1, 2ul), wv1 = load_u32_2b(r1, q_off);
            const uint qh2 = load_u32_2b(r2, 2ul), wv2 = load_u32_2b(r2, q_off);
            const uint qh3 = load_u32_2b(r3, 2ul), wv3 = load_u32_2b(r3, q_off);
            acc[0] += d0 * dot(q5_bytes(((wv0 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh0 >> qh_sh) & 0xfu)), xv);
            acc[1] += d1 * dot(q5_bytes(((wv1 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh1 >> qh_sh) & 0xfu)), xv);
            acc[2] += d2 * dot(q5_bytes(((wv2 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh2 >> qh_sh) & 0xfu)), xv);
            acc[3] += d3 * dot(q5_bytes(((wv3 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh3 >> qh_sh) & 0xfu)), xv);
        }
    } else {
        for (uint ib = ib0; ib < n_blocks; ib += 4u, r0 += 88ul, r1 += 88ul, r2 += 88ul) {
            const float4 xv = x4[ib * 8u + il];
            {
                const float d0 = load_f16_2b(r0, 0ul);
                const uint qh0 = load_u32_2b(r0, 2ul), wv0 = load_u32_2b(r0, q_off);
                acc[0] += d0 * dot(q5_bytes(((wv0 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh0 >> qh_sh) & 0xfu)), xv);
            }
            if (valid_rows > 1u) {
                const float d1 = load_f16_2b(r1, 0ul);
                const uint qh1 = load_u32_2b(r1, 2ul), wv1 = load_u32_2b(r1, q_off);
                acc[1] += d1 * dot(q5_bytes(((wv1 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh1 >> qh_sh) & 0xfu)), xv);
            }
            if (valid_rows > 2u) {
                const float d2 = load_f16_2b(r2, 0ul);
                const uint qh2 = load_u32_2b(r2, 2ul), wv2 = load_u32_2b(r2, q_off);
                acc[2] += d2 * dot(q5_bytes(((wv2 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh2 >> qh_sh) & 0xfu)), xv);
            }
        }
    }
}

// Exact llama.cpp coalesced Q5_1 NR0=4 helper: 2 lanes per 24-byte block (NQ=16 -> 384B burst!),
// ONLY 2 64-bit loads/block (packed_uint2 hdr + packed_ushort4 qs), ZERO simd_shuffle!
inline float mmv_q5_1_dot_half(const device uchar* qb, float sumy, thread const float (&yl)[16], uint il) {
    packed_uint2 hdr = *reinterpret_cast<const device packed_uint2*>(qb);
    half2 dm = as_type<half2>(hdr.x);
    uint qh = hdr.y;
    packed_ushort4 q4 = *reinterpret_cast<const device packed_ushort4*>(qb + 8ul + ulong(il));
    uint qhl = qh >> il;
    uint qhh = qh >> (il + 16u);
    float a0 = yl[0] * float((q4.x & 0x000Fu) | ((qhl << 4u) & 0x0010u))
             + yl[2] * float((q4.y & 0x000Fu) | ((qhl << 2u) & 0x0010u))
             + yl[4] * float((q4.z & 0x000Fu) | ((qhl      ) & 0x0010u))
             + yl[6] * float((q4.w & 0x000Fu) | ((qhl >> 2u) & 0x0010u));
    float a1 = yl[1] * float((q4.x & 0x0F00u) | ((qhl << 11u) & 0x1000u))
             + yl[3] * float((q4.y & 0x0F00u) | ((qhl <<  9u) & 0x1000u))
             + yl[5] * float((q4.z & 0x0F00u) | ((qhl <<  7u) & 0x1000u))
             + yl[7] * float((q4.w & 0x0F00u) | ((qhl <<  5u) & 0x1000u));
    float a2 = yl[8]  * float((q4.x & 0x00F0u) | ((qhh << 8u) & 0x0100u))
             + yl[10] * float((q4.y & 0x00F0u) | ((qhh << 6u) & 0x0100u))
             + yl[12] * float((q4.z & 0x00F0u) | ((qhh << 4u) & 0x0100u))
             + yl[14] * float((q4.w & 0x00F0u) | ((qhh << 2u) & 0x0100u));
    float a3 = yl[9]  * float((q4.x & 0xF000u) | ((qhh << 15u) & 0x10000u))
             + yl[11] * float((q4.y & 0xF000u) | ((qhh << 13u) & 0x10000u))
             + yl[13] * float((q4.z & 0xF000u) | ((qhh << 11u) & 0x10000u))
             + yl[15] * float((q4.w & 0xF000u) | ((qhh <<  9u) & 0x10000u));
    return float(dm.x) * (a0 + a1 + a2 + a3) + float(dm.y) * sumy;
}

inline void mmv_q5_1_r4_sg(
    const device uchar* base0,
    ulong rb,
    uint valid_rows,
    const device float4* x4,
    uint n_blocks,
    uint tiisg,
    thread float (&acc)[4])
{
    const uint ix = tiisg >> 1u;
    const uint il = (tiisg & 1u) * 8u;
    const uint il4 = (tiisg & 1u) * 2u;
    const device uchar* r0 = base0 + ulong(ix) * 24ul;
    const device uchar* r1 = r0 + rb;
    const device uchar* r2 = r1 + rb;
    const device uchar* r3 = r2 + rb;
    const float4 one = float4(1.0f);
    float yl[16];
    if (valid_rows == 4u) {
        for (uint ib = ix; ib < n_blocks; ib += 16u, r0 += 384ul, r1 += 384ul, r2 += 384ul, r3 += 384ul) {
            uint xb = ib * 8u + il4;
            float4 v0 = x4[xb], v1 = x4[xb + 1u], v2 = x4[xb + 4u], v3 = x4[xb + 5u];
            float sumy = dot(v0 + v1 + v2 + v3, one);
            yl[0] = v0.x; yl[1] = v0.y * (1.0f / 256.0f); yl[2] = v0.z; yl[3] = v0.w * (1.0f / 256.0f);
            yl[4] = v1.x; yl[5] = v1.y * (1.0f / 256.0f); yl[6] = v1.z; yl[7] = v1.w * (1.0f / 256.0f);
            yl[8] = v2.x * (1.0f / 16.0f); yl[9]  = v2.y * (1.0f / 4096.0f);
            yl[10] = v2.z * (1.0f / 16.0f); yl[11] = v2.w * (1.0f / 4096.0f);
            yl[12] = v3.x * (1.0f / 16.0f); yl[13] = v3.y * (1.0f / 4096.0f);
            yl[14] = v3.z * (1.0f / 16.0f); yl[15] = v3.w * (1.0f / 4096.0f);
            acc[0] += mmv_q5_1_dot_half(r0, sumy, yl, il);
            acc[1] += mmv_q5_1_dot_half(r1, sumy, yl, il);
            acc[2] += mmv_q5_1_dot_half(r2, sumy, yl, il);
            acc[3] += mmv_q5_1_dot_half(r3, sumy, yl, il);
        }
    } else {
        for (uint ib = ix; ib < n_blocks; ib += 16u, r0 += 384ul, r1 += 384ul, r2 += 384ul) {
            uint xb = ib * 8u + il4;
            float4 v0 = x4[xb], v1 = x4[xb + 1u], v2 = x4[xb + 4u], v3 = x4[xb + 5u];
            float sumy = dot(v0 + v1 + v2 + v3, one);
            yl[0] = v0.x; yl[1] = v0.y * (1.0f / 256.0f); yl[2] = v0.z; yl[3] = v0.w * (1.0f / 256.0f);
            yl[4] = v1.x; yl[5] = v1.y * (1.0f / 256.0f); yl[6] = v1.z; yl[7] = v1.w * (1.0f / 256.0f);
            yl[8] = v2.x * (1.0f / 16.0f); yl[9]  = v2.y * (1.0f / 4096.0f);
            yl[10] = v2.z * (1.0f / 16.0f); yl[11] = v2.w * (1.0f / 4096.0f);
            yl[12] = v3.x * (1.0f / 16.0f); yl[13] = v3.y * (1.0f / 4096.0f);
            yl[14] = v3.z * (1.0f / 16.0f); yl[15] = v3.w * (1.0f / 4096.0f);
            acc[0] += mmv_q5_1_dot_half(r0, sumy, yl, il);
            if (valid_rows > 1u) acc[1] += mmv_q5_1_dot_half(r1, sumy, yl, il);
            if (valid_rows > 2u) acc[2] += mmv_q5_1_dot_half(r2, sumy, yl, il);
        }
    }
}

kernel void mmv_q5_0_v4_r4_s2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sg = tid >> 5u, tiisg = tid & 31u;
    uint row0 = (wg.x * 2u + sg) * 4u;
    uint valid_rows = (row0 < p.n_out) ? min(4u, p.n_out - row0) : 0u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_rows > 0u) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        mmv_q5_0_r4_sg(base0, ulong(p.row_bytes), valid_rows, x4, p.n_in >> 5u, tiisg, acc);
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float tot = simd_sum(acc[r]);
        if (tiisg == 0u && r < valid_rows) out[p.out_off + row0 + r] = apply_epilogue(tot, p.epilogue);
    }
}

kernel void mmv_q5_1_v4_r4_s2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sg = tid >> 5u, tiisg = tid & 31u;
    uint row0 = (wg.x * 2u + sg) * 4u;
    uint valid_rows = (row0 < p.n_out) ? min(4u, p.n_out - row0) : 0u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_rows > 0u) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        mmv_q5_1_r4_sg(base0, ulong(p.row_bytes), valid_rows, x4, p.n_in >> 5u, tiisg, acc);
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float tot = simd_sum(acc[r]);
        if (tiisg == 0u && r < valid_rows) out[p.out_off + row0 + r] = apply_epilogue(tot, p.epilogue);
    }
}

kernel void mmv_q5_0_mmi_v4_r4_s2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb], x_row = jobs[jb + 2u], out_slot = jobs[jb + 10u];
    uint sg = tid >> 5u, tiisg = tid & 31u;
    uint row0 = (wg.x * 2u + sg) * 4u;
    uint valid_rows = (row0 < p.n_out) ? min(4u, p.n_out - row0) : 0u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_rows > 0u) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row0) * ulong(p.row_bytes);
        const device float4* xr4 = x4 + ulong(x_row) * ulong(p.n_in >> 2u);
        mmv_q5_0_r4_sg(base0, ulong(p.row_bytes), valid_rows, xr4, p.n_in >> 5u, tiisg, acc);
    }
    ulong ob = ulong(out_slot) * ulong(p.n_out);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float tot = simd_sum(acc[r]);
        if (tiisg == 0u && r < valid_rows) out[ob + ulong(row0 + r)] = apply_epilogue(tot, p.epilogue);
    }
}

kernel void mmv_q5_1_mmi_v4_r4_s2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb], x_row = jobs[jb + 2u], out_slot = jobs[jb + 10u];
    uint sg = tid >> 5u, tiisg = tid & 31u;
    uint row0 = (wg.x * 2u + sg) * 4u;
    uint valid_rows = (row0 < p.n_out) ? min(4u, p.n_out - row0) : 0u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_rows > 0u) {
        const device uchar* base0 = w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row0) * ulong(p.row_bytes);
        const device float4* xr4 = x4 + ulong(x_row) * ulong(p.n_in >> 2u);
        mmv_q5_1_r4_sg(base0, ulong(p.row_bytes), valid_rows, xr4, p.n_in >> 5u, tiisg, acc);
    }
    ulong ob = ulong(out_slot) * ulong(p.n_out);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float tot = simd_sum(acc[r]);
        if (tiisg == 0u && r < valid_rows) out[ob + ulong(row0 + r)] = apply_epilogue(tot, p.epilogue);
    }
}

// Fast coalesced grouped MMI (64 threads = 8 rows/TG, low-register shared acc[8], zero xr/os arrays).
kernel void mmv_q5_0_mmi_b8_fast(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb];
    uint nr = min(8u, jobs[jb + 1u]);
    if (nr == 0u) return;
    uint sg = tid >> 5u, tiisg = tid & 31u;
    uint row0 = (wg.x * 2u + sg) * 4u;
    uint valid_rows = (row0 < p.n_out) ? min(4u, p.n_out - row0) : 0u;
    uint n_blocks = p.n_in >> 5u;
    ulong stride4 = ulong(p.n_in >> 2u);
    const ulong rb = ulong(p.row_bytes);
    const device uchar* base0 = w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row0) * rb;
    const uint ib0 = tiisg >> 3u;
    const uint il = tiisg & 7u;
    const ulong q_off = 6ul + ulong(il & 3u) * 4ul;
    const uint nib_sh = il & 4u;
    const uint qh_sh = il * 4u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (nr == 1u) {
        const device float4* xr4 = x4 + ulong(jobs[jb + 2u]) * stride4;
        if (valid_rows == 4u) {
            const device uchar* r0 = base0 + ulong(ib0) * 22ul;
            const device uchar* r1 = r0 + rb;
            const device uchar* r2 = r1 + rb;
            const device uchar* r3 = r2 + rb;
            for (uint ib = ib0; ib < n_blocks; ib += 4u, r0 += 88ul, r1 += 88ul, r2 += 88ul, r3 += 88ul) {
                const float4 xv = xr4[ib * 8u + il];
                const float d0 = load_f16_2b(r0, 0ul), d1 = load_f16_2b(r1, 0ul);
                const float d2 = load_f16_2b(r2, 0ul), d3 = load_f16_2b(r3, 0ul);
                const uint qh0 = load_u32_2b(r0, 2ul), wv0 = load_u32_2b(r0, q_off);
                const uint qh1 = load_u32_2b(r1, 2ul), wv1 = load_u32_2b(r1, q_off);
                const uint qh2 = load_u32_2b(r2, 2ul), wv2 = load_u32_2b(r2, q_off);
                const uint qh3 = load_u32_2b(r3, 2ul), wv3 = load_u32_2b(r3, q_off);
                acc[0] += d0 * dot(q5_bytes(((wv0 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh0 >> qh_sh) & 0xfu)), xv);
                acc[1] += d1 * dot(q5_bytes(((wv1 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh1 >> qh_sh) & 0xfu)), xv);
                acc[2] += d2 * dot(q5_bytes(((wv2 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh2 >> qh_sh) & 0xfu)), xv);
                acc[3] += d3 * dot(q5_bytes(((wv3 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh3 >> qh_sh) & 0xfu)), xv);
            }
        } else if (valid_rows > 0u) {
            const device uchar* rp = base0 + ulong(ib0) * 22ul;
            for (uint ib = ib0; ib < n_blocks; ib += 4u, rp += 88ul) {
                const float4 xv = xr4[ib * 8u + il];
                for (uint r = 0u; r < valid_rows; ++r) {
                    const device uchar* rr = rp + rb * ulong(r);
                    acc[r] += load_f16_2b(rr, 0ul) * dot(q5_bytes(((load_u32_2b(rr, q_off) >> nib_sh) & 0x0f0f0f0fu) | qh_spread((load_u32_2b(rr, 2ul) >> qh_sh) & 0xfu)), xv);
                }
            }
        }
        ulong ob = ulong(jobs[jb + 10u]) * ulong(p.n_out);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float tot = simd_sum(acc[r]);
            if (tiisg == 0u && r < valid_rows) out[ob + ulong(row0 + r)] = apply_epilogue(tot, p.epilogue);
        }
        return;
    }

    if (nr == 2u) {
        const device float4* xa = x4 + ulong(jobs[jb + 2u]) * stride4;
        const device float4* xb_ptr = x4 + ulong(jobs[jb + 3u]) * stride4;
        if (valid_rows == 4u) {
            const device uchar* r0 = base0 + ulong(ib0) * 22ul;
            const device uchar* r1 = r0 + rb;
            const device uchar* r2 = r1 + rb;
            const device uchar* r3 = r2 + rb;
            for (uint ib = ib0; ib < n_blocks; ib += 4u, r0 += 88ul, r1 += 88ul, r2 += 88ul, r3 += 88ul) {
                const float4 xva = xa[ib * 8u + il], xvb = xb_ptr[ib * 8u + il];
                const float d0 = load_f16_2b(r0, 0ul), d1 = load_f16_2b(r1, 0ul);
                const float d2 = load_f16_2b(r2, 0ul), d3 = load_f16_2b(r3, 0ul);
                const uint qh0 = load_u32_2b(r0, 2ul), wv0 = load_u32_2b(r0, q_off);
                const uint qh1 = load_u32_2b(r1, 2ul), wv1 = load_u32_2b(r1, q_off);
                const uint qh2 = load_u32_2b(r2, 2ul), wv2 = load_u32_2b(r2, q_off);
                const uint qh3 = load_u32_2b(r3, 2ul), wv3 = load_u32_2b(r3, q_off);
                const float4 fq0 = d0 * q5_bytes(((wv0 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh0 >> qh_sh) & 0xfu));
                const float4 fq1 = d1 * q5_bytes(((wv1 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh1 >> qh_sh) & 0xfu));
                const float4 fq2 = d2 * q5_bytes(((wv2 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh2 >> qh_sh) & 0xfu));
                const float4 fq3 = d3 * q5_bytes(((wv3 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh3 >> qh_sh) & 0xfu));
                acc[0] += dot(fq0, xva); acc[4] += dot(fq0, xvb);
                acc[1] += dot(fq1, xva); acc[5] += dot(fq1, xvb);
                acc[2] += dot(fq2, xva); acc[6] += dot(fq2, xvb);
                acc[3] += dot(fq3, xva); acc[7] += dot(fq3, xvb);
            }
        } else if (valid_rows > 0u) {
            const device uchar* rp = base0 + ulong(ib0) * 22ul;
            for (uint ib = ib0; ib < n_blocks; ib += 4u, rp += 88ul) {
                const float4 xva = xa[ib * 8u + il], xvb = xb_ptr[ib * 8u + il];
                for (uint r = 0u; r < valid_rows; ++r) {
                    const device uchar* rr = rp + rb * ulong(r);
                    const float4 fq = load_f16_2b(rr, 0ul) * q5_bytes(((load_u32_2b(rr, q_off) >> nib_sh) & 0x0f0f0f0fu) | qh_spread((load_u32_2b(rr, 2ul) >> qh_sh) & 0xfu));
                    acc[r] += dot(fq, xva);
                    acc[r + 4u] += dot(fq, xvb);
                }
            }
        }
        ulong ob0 = ulong(jobs[jb + 10u]) * ulong(p.n_out), ob1 = ulong(jobs[jb + 11u]) * ulong(p.n_out);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float t0 = simd_sum(acc[r]);
            float t1 = simd_sum(acc[r + 4u]);
            if (tiisg == 0u && r < valid_rows) {
                out[ob0 + ulong(row0 + r)] = apply_epilogue(t0, p.epilogue);
                out[ob1 + ulong(row0 + r)] = apply_epilogue(t1, p.epilogue);
            }
        }
        return;
    }

    // General nr in 3..=8: preloaded xr/os + coalesced 8-lanes/block!
    uint xr[8], os[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        xr[k] = (k < nr) ? jobs[jb + 2u + k] : 0u;
        os[k] = (k < nr) ? jobs[jb + 10u + k] : 0u;
    }
    for (uint r = 0u; r < valid_rows; ++r) {
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) acc[k] = 0.0f;
        const device uchar* rp = base0 + rb * ulong(r) + ulong(ib0) * 22ul;
        for (uint ib = ib0; ib < n_blocks; ib += 4u, rp += 88ul) {
            const float d = load_f16_2b(rp, 0ul);
            const uint qh = load_u32_2b(rp, 2ul);
            const uint wv = load_u32_2b(rp, q_off);
            const float4 fq = d * q5_bytes(((wv >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh >> qh_sh) & 0xfu));
            const uint xb = ib * 8u + il;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                if (k < nr) {
                    acc[k] += dot(fq, x4[ulong(xr[k]) * stride4 + ulong(xb)]);
                }
            }
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            if (k < nr) {
                float tot = simd_sum(acc[k]);
                if (tiisg == 0u) out[ulong(os[k]) * ulong(p.n_out) + ulong(row0 + r)] = apply_epilogue(tot, p.epilogue);
            }
        }
    }
}

kernel void mmv_q5_1_mmi_b8_fast(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb];
    uint nr = min(8u, jobs[jb + 1u]);
    if (nr == 0u) return;
    uint sg = tid >> 5u, tiisg = tid & 31u;
    uint row0 = (wg.x * 2u + sg) * 4u;
    uint valid_rows = (row0 < p.n_out) ? min(4u, p.n_out - row0) : 0u;
    uint n_blocks = p.n_in >> 5u;
    ulong stride4 = ulong(p.n_in >> 2u);
    const ulong rb = ulong(p.row_bytes);
    const device uchar* base0 = w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row0) * rb;
    const uint ib0 = tiisg >> 3u;
    const uint il = tiisg & 7u;
    const uint w_idx = 2u + (il & 3u);
    const uint nib_sh = il & 4u;
    const uint qh_sh = il * 4u;
    const float4 one = float4(1.0f);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (nr == 1u) {
        const device float4* xr4 = x4 + ulong(jobs[jb + 2u]) * stride4;
        if (valid_rows == 4u) {
            const device uint* u0 = reinterpret_cast<const device uint*>(base0 + ulong(ib0) * 24ul);
            const device uint* u1 = reinterpret_cast<const device uint*>(base0 + rb + ulong(ib0) * 24ul);
            const device uint* u2 = reinterpret_cast<const device uint*>(base0 + rb * 2ul + ulong(ib0) * 24ul);
            const device uint* u3 = reinterpret_cast<const device uint*>(base0 + rb * 3ul + ulong(ib0) * 24ul);
            for (uint ib = ib0; ib < n_blocks; ib += 4u, u0 += 24u, u1 += 24u, u2 += 24u, u3 += 24u) {
                const float4 xv = xr4[ib * 8u + il];
                const float sx = dot(xv, one);
                const half2 dm0 = as_type<half2>(u0[0]), dm1 = as_type<half2>(u1[0]);
                const half2 dm2 = as_type<half2>(u2[0]), dm3 = as_type<half2>(u3[0]);
                const uint qh0 = u0[1], wv0 = u0[w_idx];
                const uint qh1 = u1[1], wv1 = u1[w_idx];
                const uint qh2 = u2[1], wv2 = u2[w_idx];
                const uint qh3 = u3[1], wv3 = u3[w_idx];
                acc[0] += float(dm0.x) * dot(unsigned_bytes(((wv0 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh0 >> qh_sh) & 0xfu)), xv) + float(dm0.y) * sx;
                acc[1] += float(dm1.x) * dot(unsigned_bytes(((wv1 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh1 >> qh_sh) & 0xfu)), xv) + float(dm1.y) * sx;
                acc[2] += float(dm2.x) * dot(unsigned_bytes(((wv2 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh2 >> qh_sh) & 0xfu)), xv) + float(dm2.y) * sx;
                acc[3] += float(dm3.x) * dot(unsigned_bytes(((wv3 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh3 >> qh_sh) & 0xfu)), xv) + float(dm3.y) * sx;
            }
        } else if (valid_rows > 0u) {
            const device uchar* rp = base0 + ulong(ib0) * 24ul;
            for (uint ib = ib0; ib < n_blocks; ib += 4u, rp += 96ul) {
                const float4 xv = xr4[ib * 8u + il];
                const float sx = dot(xv, one);
                for (uint r = 0u; r < valid_rows; ++r) {
                    const device uint* ur = reinterpret_cast<const device uint*>(rp + rb * ulong(r));
                    const half2 dm = as_type<half2>(ur[0]);
                    acc[r] += float(dm.x) * dot(unsigned_bytes(((ur[w_idx] >> nib_sh) & 0x0f0f0f0fu) | qh_spread((ur[1] >> qh_sh) & 0xfu)), xv) + float(dm.y) * sx;
                }
            }
        }
        ulong ob = ulong(jobs[jb + 10u]) * ulong(p.n_out);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float tot = simd_sum(acc[r]);
            if (tiisg == 0u && r < valid_rows) out[ob + ulong(row0 + r)] = apply_epilogue(tot, p.epilogue);
        }
        return;
    }

    if (nr == 2u) {
        const device float4* xa = x4 + ulong(jobs[jb + 2u]) * stride4;
        const device float4* xb_ptr = x4 + ulong(jobs[jb + 3u]) * stride4;
        if (valid_rows == 4u) {
            const device uint* u0 = reinterpret_cast<const device uint*>(base0 + ulong(ib0) * 24ul);
            const device uint* u1 = reinterpret_cast<const device uint*>(base0 + rb + ulong(ib0) * 24ul);
            const device uint* u2 = reinterpret_cast<const device uint*>(base0 + rb * 2ul + ulong(ib0) * 24ul);
            const device uint* u3 = reinterpret_cast<const device uint*>(base0 + rb * 3ul + ulong(ib0) * 24ul);
            for (uint ib = ib0; ib < n_blocks; ib += 4u, u0 += 24u, u1 += 24u, u2 += 24u, u3 += 24u) {
                const float4 xva = xa[ib * 8u + il], xvb = xb_ptr[ib * 8u + il];
                const float sxa = dot(xva, one), sxb = dot(xvb, one);
                const half2 dm0 = as_type<half2>(u0[0]), dm1 = as_type<half2>(u1[0]);
                const half2 dm2 = as_type<half2>(u2[0]), dm3 = as_type<half2>(u3[0]);
                const uint qh0 = u0[1], wv0 = u0[w_idx];
                const uint qh1 = u1[1], wv1 = u1[w_idx];
                const uint qh2 = u2[1], wv2 = u2[w_idx];
                const uint qh3 = u3[1], wv3 = u3[w_idx];
                const float4 fq0 = float(dm0.x) * unsigned_bytes(((wv0 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh0 >> qh_sh) & 0xfu));
                const float4 fq1 = float(dm1.x) * unsigned_bytes(((wv1 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh1 >> qh_sh) & 0xfu));
                const float4 fq2 = float(dm2.x) * unsigned_bytes(((wv2 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh2 >> qh_sh) & 0xfu));
                const float4 fq3 = float(dm3.x) * unsigned_bytes(((wv3 >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh3 >> qh_sh) & 0xfu));
                acc[0] += dot(fq0, xva) + float(dm0.y) * sxa; acc[4] += dot(fq0, xvb) + float(dm0.y) * sxb;
                acc[1] += dot(fq1, xva) + float(dm1.y) * sxa; acc[5] += dot(fq1, xvb) + float(dm1.y) * sxb;
                acc[2] += dot(fq2, xva) + float(dm2.y) * sxa; acc[6] += dot(fq2, xvb) + float(dm2.y) * sxb;
                acc[3] += dot(fq3, xva) + float(dm3.y) * sxa; acc[7] += dot(fq3, xvb) + float(dm3.y) * sxb;
            }
        } else if (valid_rows > 0u) {
            const device uchar* rp = base0 + ulong(ib0) * 24ul;
            for (uint ib = ib0; ib < n_blocks; ib += 4u, rp += 96ul) {
                const float4 xva = xa[ib * 8u + il], xvb = xb_ptr[ib * 8u + il];
                const float sxa = dot(xva, one), sxb = dot(xvb, one);
                for (uint r = 0u; r < valid_rows; ++r) {
                    const device uint* ur = reinterpret_cast<const device uint*>(rp + rb * ulong(r));
                    const half2 dm = as_type<half2>(ur[0]);
                    const float4 fq = float(dm.x) * unsigned_bytes(((ur[w_idx] >> nib_sh) & 0x0f0f0f0fu) | qh_spread((ur[1] >> qh_sh) & 0xfu));
                    acc[r] += dot(fq, xva) + float(dm.y) * sxa;
                    acc[r + 4u] += dot(fq, xvb) + float(dm.y) * sxb;
                }
            }
        }
        ulong ob0 = ulong(jobs[jb + 10u]) * ulong(p.n_out), ob1 = ulong(jobs[jb + 11u]) * ulong(p.n_out);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float t0 = simd_sum(acc[r]);
            float t1 = simd_sum(acc[r + 4u]);
            if (tiisg == 0u && r < valid_rows) {
                out[ob0 + ulong(row0 + r)] = apply_epilogue(t0, p.epilogue);
                out[ob1 + ulong(row0 + r)] = apply_epilogue(t1, p.epilogue);
            }
        }
        return;
    }

    uint xr[8], os[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        xr[k] = (k < nr) ? jobs[jb + 2u + k] : 0u;
        os[k] = (k < nr) ? jobs[jb + 10u + k] : 0u;
    }
    for (uint r = 0u; r < valid_rows; ++r) {
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) acc[k] = 0.0f;
        const device uint* ur = reinterpret_cast<const device uint*>(base0 + rb * ulong(r) + ulong(ib0) * 24ul);
        for (uint ib = ib0; ib < n_blocks; ib += 4u, ur += 24u) {
            const half2 dm = as_type<half2>(ur[0]);
            const uint qh = ur[1], wv = ur[w_idx];
            const float4 fq = float(dm.x) * unsigned_bytes(((wv >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh >> qh_sh) & 0xfu));
            const float mn = float(dm.y);
            const uint xb = ib * 8u + il;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                if (k < nr) {
                    const float4 xv = x4[ulong(xr[k]) * stride4 + ulong(xb)];
                    acc[k] += dot(fq, xv) + mn * dot(xv, one);
                }
            }
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            if (k < nr) {
                float tot = simd_sum(acc[k]);
                if (tiisg == 0u) out[ulong(os[k]) * ulong(p.n_out) + ulong(row0 + r)] = apply_epilogue(tot, p.epilogue);
            }
        }
    }
}

// =========================================================================
// llama.cpp-style pre-swizzled simdgroup_half8x8 MMA kernels (B >= 2)
// =========================================================================

inline void mmv_deq16_q4k(
    const device uchar* row_ptr, uint ch16, thread half4 (&out)[4])
{
    uint b = ch16 >> 4u, sub = ch16 & 15u;
    uint c = sub >> 2u, hi = (sub >> 1u) & 1u, lh = sub & 1u;
    const device uint4* rw4 = reinterpret_cast<const device uint4*>(row_ptr);
    uint v0 = b * 9u;
    uint4 hdr = rw4[v0];
    uint4 qv = rw4[v0 + 1u + 2u * c + lh];
    half2 dd = as_type<half2>(hdr.x);
    uint2 sc = q4k_sc_mn(2u * c + hi, hdr.y, hdr.z, hdr.w);
    float dl = float(dd.x) * float(sc.x);
    float nml = -float(dd.y) * float(sc.y);
    uint sh = hi * 4u;
    out[0] = half4(fma(unsigned_bytes((qv.x >> sh) & 0x0f0f0f0fu), dl, nml));
    out[1] = half4(fma(unsigned_bytes((qv.y >> sh) & 0x0f0f0f0fu), dl, nml));
    out[2] = half4(fma(unsigned_bytes((qv.z >> sh) & 0x0f0f0f0fu), dl, nml));
    out[3] = half4(fma(unsigned_bytes((qv.w >> sh) & 0x0f0f0f0fu), dl, nml));
}

inline void mmv_deq16_q6k(
    const device uchar* row_ptr, uint ch16, thread half4 (&out)[4])
{
    uint b = ch16 >> 4u, sub = ch16 & 15u;
    uint half_idx = sub >> 3u, q = (sub >> 1u) & 3u, lh = sub & 1u;
    uint ql_sh = (q >= 2u) ? 4u : 0u, qh_sh = q * 2u;
    ulong blk = ulong(b) * 210ul;
    float d = load_f16_2b(row_ptr, blk + 208ul);
    const device char* sp = reinterpret_cast<const device char*>(row_ptr + blk + 192ul + ulong(half_idx) * 8ul);
    float sc = d * float(sp[q * 2u + lh]);
    ulong ql_base = blk + ulong(half_idx) * 64ul + ((q & 1u) ? 32ul : 0ul) + ulong(lh) * 16ul;
    ulong qh_base = blk + 128ul + ulong(half_idx) * 32ul + ulong(lh) * 16ul;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint ql = load_u32_2b(row_ptr, ql_base + ulong(i) * 4ul);
        uint qh = load_u32_2b(row_ptr, qh_base + ulong(i) * 4ul);
        uint u = ((ql >> ql_sh) & 0x0f0f0f0fu) | (((qh >> qh_sh) & 0x03030303u) << 4u);
        out[i] = half4(q6_bytes(u) * sc);
    }
}

inline void mmv_deq16_q5_0(
    const device uchar* row_ptr, uint ch16, thread half4 (&out)[4])
{
    uint b = ch16 >> 1u, hb = ch16 & 1u;
    const device ushort* p0 = reinterpret_cast<const device ushort*>(row_ptr);
    uint bo = b * 11u;
    float d = float(as_type<half>(p0[bo]));
    float nmd = -16.0f * d;
    uint qh = uint(p0[bo + 1u]) | (uint(p0[bo + 2u]) << 16u);
    uint qh_sh_base = hb * 16u;
    uint nib_sh = hb * 4u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint wv = uint(p0[bo + 3u + i * 2u]) | (uint(p0[bo + 4u + i * 2u]) << 16u);
        uint q = ((wv >> nib_sh) & 0x0f0f0f0fu) | qh_spread(qh >> (qh_sh_base + i * 4u));
        out[i] = half4(fma(unsigned_bytes(q), d, nmd));
    }
}

inline void mmv_deq16_q5_1(
    const device uchar* row_ptr, uint ch16, thread half4 (&out)[4])
{
    uint b = ch16 >> 1u, hb = ch16 & 1u;
    const device uint* u0 = reinterpret_cast<const device uint*>(row_ptr);
    uint bw = b * 6u;
    half2 dm = as_type<half2>(u0[bw]);
    float d = float(dm.x), mn = float(dm.y);
    uint qh = u0[bw + 1u];
    uint qh_sh_base = hb * 16u;
    uint nib_sh = hb * 4u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint wv = u0[bw + 2u + i];
        uint q = ((wv >> nib_sh) & 0x0f0f0f0fu) | qh_spread((qh >> (qh_sh_base + i * 4u)) & 0xfu);
        out[i] = half4(fma(unsigned_bytes(q), d, mn));
    }
}

inline void mmv_deq16_q8_0(
    const device uchar* row_ptr, uint ch16, thread half4 (&out)[4])
{
    uint b = ch16 >> 1u, hb = ch16 & 1u;
    const device uchar* bp = row_ptr + ulong(b) * 34ul;
    float d = load_f16_2b(bp, 0ul);
    const device packed_char4* qp = reinterpret_cast<const device packed_char4*>(bp + 2ul + ulong(hb) * 16ul);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        out[i] = half4(float4(qp[i]) * d);
    }
}

inline void mmv_store_sa16(threadgroup half* sa, uint n_blks, uint ik0, uint nb, uint n_loc, thread const half4 (&q)[4]) {
    uint b0 = ik0 * n_blks * 64u + nb * 64u + n_loc;
    sa[b0 +  0u] = q[0].x; sa[b0 +  8u] = q[0].y; sa[b0 + 16u] = q[0].z; sa[b0 + 24u] = q[0].w;
    sa[b0 + 32u] = q[1].x; sa[b0 + 40u] = q[1].y; sa[b0 + 48u] = q[1].z; sa[b0 + 56u] = q[1].w;
    uint b1 = (ik0 + 1u) * n_blks * 64u + nb * 64u + n_loc;
    sa[b1 +  0u] = q[2].x; sa[b1 +  8u] = q[2].y; sa[b1 + 16u] = q[2].z; sa[b1 + 24u] = q[2].w;
    sa[b1 + 32u] = q[3].x; sa[b1 + 40u] = q[3].y; sa[b1 + 48u] = q[3].z; sa[b1 + 56u] = q[3].w;
}

// m8: NR0=32, NR1=8, NK=64 (128 threads, 4 simdgroups each owning 8x8 tile -> 8 MMAs/barrier).
#define MMV_DEF_MMA_M8(NAME, DEQ_FN) \
kernel void NAME( \
    const device uchar* w [[buffer(0)]], \
    const device float4* x4 [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant MatvecParams& p [[buffer(3)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup half sa[2048]; \
    threadgroup half sb[512]; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint n0_tg = wg.x * 32u; \
    uint r0 = wg.z * 8u; \
    uint nr = min(8u, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_ch16 = p.n_in >> 4u; \
    uint rn = tid >> 2u, il = tid & 3u; \
    uint nb = rn >> 3u, n_loc = rn & 7u; \
    uint row = n0_tg + rn; \
    bool valid_r = (row < p.n_out); \
    const device uchar* rptr = w + ulong(p.byte_off) + ulong(min(row, p.n_out - 1u)) * ulong(p.row_bytes); \
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    uint n_ks = max(p.k_splits, 1u); \
    uint ks = wg.y; \
    uint n_steps = (n_ch16 + 3u) >> 2u; \
    uint steps_per = (n_steps + n_ks - 1u) / n_ks; \
    uint ch_start = min(ks * steps_per * 4u, n_ch16); \
    uint ch_end = min((ks + 1u) * steps_per * 4u, n_ch16); \
    ulong out_base = (n_ks > 1u) ? (ulong(ks) * ulong(p.n_rows) * ulong(p.n_out)) : ulong(p.out_off); \
    for (uint ch = ch_start; ch < ch_end; ch += 4u) { \
        half4 q[4] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)}; \
        if (valid_r) DEQ_FN(rptr, ch + il, q); \
        uint m_row = tid >> 4u; \
        uint k4 = tid & 15u; \
        float4 xv = (m_row < nr) ? x4[ulong(r0 + m_row) * ulong(n4) + ulong(ch * 4u + k4)] : float4(0.0f); \
        half4 xh = half4(clamp(xv, -65504.0f, 65504.0f)); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        mmv_store_sa16(sa, 4u, il * 2u, nb, n_loc, q); \
        uint ik_x = k4 >> 1u, kl_x = (k4 & 1u) * 4u; \
        *reinterpret_cast<threadgroup half4*>(sb + ik_x * 64u + m_row * 8u + kl_x) = xh; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        simdgroup_half8x8 ma, mb_m; \
        _Pragma("unroll") \
        for (uint ik = 0u; ik < 8u; ++ik) { \
            simdgroup_load(ma, sb + ik * 64u, 8ul, ulong2(0, 0), false); \
            simdgroup_load(mb_m, sa + ik * 256u + sg * 64u, 8ul, ulong2(0, 0), false); \
            simdgroup_multiply_accumulate(mc, ma, mb_m, mc); \
        } \
    } \
    if (p.epilogue == 0u && nr == 8u && n0_tg + 32u <= p.n_out) { \
        simdgroup_store(mc, out + out_base + ulong(r0) * ulong(p.n_out) + ulong(n0_tg + sg * 8u), ulong(p.n_out), ulong2(0, 0), false); \
    } else { \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        threadgroup float* cs = reinterpret_cast<threadgroup float*>(sa) + sg * 64u; \
        simdgroup_store(mc, cs, 8ul, ulong2(0, 0), false); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        uint m0 = lane >> 3u, m1 = m0 + 4u; \
        uint ncol = n0_tg + sg * 8u + (lane & 7u); \
        if (ncol < p.n_out) { \
            if (m0 < nr) out[out_base + ulong(r0 + m0) * ulong(p.n_out) + ulong(ncol)] = apply_epilogue(cs[lane], p.epilogue); \
            if (m1 < nr) out[out_base + ulong(r0 + m1) * ulong(p.n_out) + ulong(ncol)] = apply_epilogue(cs[lane + 32u], p.epilogue); \
        } \
    } \
}

// m16: NR0=64, NR1=16, NK=32 (128 threads, 2x2 simdgroups: each owns 1x4 = 4 8x8 tiles).
#define MMV_DEF_MMA_M16(NAME, DEQ_FN) \
kernel void NAME( \
    const device uchar* w [[buffer(0)]], \
    const device float4* x4 [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant MatvecParams& p [[buffer(3)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup half sa[2048]; \
    threadgroup half sb[512]; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint sg_n = sg & 1u, sg_m = sg >> 1u; \
    uint n0_tg = wg.x * 64u; \
    uint r0 = wg.z * 16u; \
    uint nr = min(16u, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_ch16 = p.n_in >> 4u; \
    uint rn = tid >> 1u, il = tid & 1u; \
    uint nb = rn >> 3u, n_loc = rn & 7u; \
    uint row = n0_tg + rn; \
    bool valid_r = (row < p.n_out); \
    const device uchar* rptr = w + ulong(p.byte_off) + ulong(min(row, p.n_out - 1u)) * ulong(p.row_bytes); \
    simdgroup_float8x8 mc[4]; \
    _Pragma("unroll") \
    for (uint j = 0u; j < 4u; ++j) mc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    for (uint ch = 0u; ch < n_ch16; ch += 2u) { \
        half4 q[4] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)}; \
        if (valid_r) DEQ_FN(rptr, ch + il, q); \
        uint m_row = tid >> 3u, k4 = tid & 7u; \
        float4 xv = (m_row < nr) ? x4[ulong(r0 + m_row) * ulong(n4) + ulong(ch * 4u + k4)] : float4(0.0f); \
        half4 xh = half4(clamp(xv, -65504.0f, 65504.0f)); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        mmv_store_sa16(sa, 8u, il * 2u, nb, n_loc, q); \
        uint ik_x = k4 >> 1u, kl_x = (k4 & 1u) * 4u, mb_x = m_row >> 3u, ml_x = m_row & 7u; \
        *reinterpret_cast<threadgroup half4*>(sb + ik_x * 128u + mb_x * 64u + ml_x * 8u + kl_x) = xh; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        simdgroup_half8x8 ma, mb_m[4]; \
        _Pragma("unroll") \
        for (uint ik = 0u; ik < 4u; ++ik) { \
            simdgroup_load(ma, sb + ik * 128u + sg_m * 64u, 8ul, ulong2(0, 0), false); \
            _Pragma("unroll") \
            for (uint j = 0u; j < 4u; ++j) { \
                simdgroup_load(mb_m[j], sa + ik * 512u + (sg_n * 4u + j) * 64u, 8ul, ulong2(0, 0), false); \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < 4u; ++j) { \
                simdgroup_multiply_accumulate(mc[j], ma, mb_m[j], mc[j]); \
            } \
        } \
    } \
    if (p.epilogue == 0u && nr == 16u && n0_tg + 64u <= p.n_out) { \
        _Pragma("unroll") \
        for (uint j = 0u; j < 4u; ++j) { \
            simdgroup_store(mc[j], out + ulong(p.out_off) + ulong(r0 + sg_m * 8u) * ulong(p.n_out) + ulong(n0_tg + (sg_n * 4u + j) * 8u), ulong(p.n_out), ulong2(0, 0), false); \
        } \
    } else { \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        threadgroup float* cs = reinterpret_cast<threadgroup float*>(sa) + sg * 256u; \
        _Pragma("unroll") \
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(mc[j], cs + j * 64u, 8ul, ulong2(0, 0), false); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        uint m0 = sg_m * 8u + (lane >> 3u), m1 = m0 + 4u; \
        _Pragma("unroll") \
        for (uint j = 0u; j < 4u; ++j) { \
            uint ncol = n0_tg + (sg_n * 4u + j) * 8u + (lane & 7u); \
            if (ncol < p.n_out) { \
                if (m0 < nr) out[ulong(p.out_off) + ulong(r0 + m0) * ulong(p.n_out) + ulong(ncol)] = apply_epilogue(cs[j * 64u + lane], p.epilogue); \
                if (m1 < nr) out[ulong(p.out_off) + ulong(r0 + m1) * ulong(p.n_out) + ulong(ncol)] = apply_epilogue(cs[j * 64u + lane + 32u], p.epilogue); \
            } \
        } \
    } \
}

// m32: NR0=64, NR1=32, NK=32 (exact llama.cpp mul_mm geometry: 2x2 simdgroups, 8 8x8 tiles/sg!).
#define MMV_DEF_MMA_M32(NAME, DEQ_FN) \
kernel void NAME( \
    const device uchar* w [[buffer(0)]], \
    const device float4* x4 [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant MatvecParams& p [[buffer(3)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup half sa[2048]; \
    threadgroup half sb[1024]; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint sg_n = sg & 1u, sg_m = sg >> 1u; \
    uint n0_tg = wg.x * 64u; \
    uint r0 = wg.z * 32u; \
    uint nr = min(32u, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_ch16 = p.n_in >> 4u; \
    uint rn = tid >> 1u, il = tid & 1u; \
    uint nb = rn >> 3u, n_loc = rn & 7u; \
    uint row = n0_tg + rn; \
    bool valid_r = (row < p.n_out); \
    const device uchar* rptr = w + ulong(p.byte_off) + ulong(min(row, p.n_out - 1u)) * ulong(p.row_bytes); \
    simdgroup_float8x8 mc[8]; \
    _Pragma("unroll") \
    for (uint j = 0u; j < 8u; ++j) mc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    for (uint ch = 0u; ch < n_ch16; ch += 2u) { \
        half4 q[4] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)}; \
        if (valid_r) DEQ_FN(rptr, ch + il, q); \
        uint m_a = tid >> 3u, k4 = tid & 7u; \
        uint m_b = m_a + 16u; \
        float4 xva = (m_a < nr) ? x4[ulong(r0 + m_a) * ulong(n4) + ulong(ch * 4u + k4)] : float4(0.0f); \
        float4 xvb = (m_b < nr) ? x4[ulong(r0 + m_b) * ulong(n4) + ulong(ch * 4u + k4)] : float4(0.0f); \
        half4 xha = half4(clamp(xva, -65504.0f, 65504.0f)); \
        half4 xhb = half4(clamp(xvb, -65504.0f, 65504.0f)); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        mmv_store_sa16(sa, 8u, il * 2u, nb, n_loc, q); \
        uint ik_x = k4 >> 1u, kl_x = (k4 & 1u) * 4u; \
        *reinterpret_cast<threadgroup half4*>(sb + ik_x * 256u + (m_a >> 3u) * 64u + (m_a & 7u) * 8u + kl_x) = xha; \
        *reinterpret_cast<threadgroup half4*>(sb + ik_x * 256u + (m_b >> 3u) * 64u + (m_b & 7u) * 8u + kl_x) = xhb; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        simdgroup_half8x8 ma[2], mb_m[4]; \
        _Pragma("unroll") \
        for (uint ik = 0u; ik < 4u; ++ik) { \
            simdgroup_load(ma[0], sb + ik * 256u + (sg_m * 2u + 0u) * 64u, 8ul, ulong2(0, 0), false); \
            simdgroup_load(ma[1], sb + ik * 256u + (sg_m * 2u + 1u) * 64u, 8ul, ulong2(0, 0), false); \
            _Pragma("unroll") \
            for (uint j = 0u; j < 4u; ++j) { \
                simdgroup_load(mb_m[j], sa + ik * 512u + (sg_n * 4u + j) * 64u, 8ul, ulong2(0, 0), false); \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < 4u; ++j) { \
                simdgroup_multiply_accumulate(mc[j],      ma[0], mb_m[j], mc[j]); \
                simdgroup_multiply_accumulate(mc[j + 4u], ma[1], mb_m[j], mc[j + 4u]); \
            } \
        } \
    } \
    if (p.epilogue == 0u && nr == 32u && n0_tg + 64u <= p.n_out) { \
        _Pragma("unroll") \
        for (uint mi = 0u; mi < 2u; ++mi) { \
            _Pragma("unroll") \
            for (uint j = 0u; j < 4u; ++j) { \
                simdgroup_store(mc[mi * 4u + j], out + ulong(p.out_off) + ulong(r0 + (sg_m * 2u + mi) * 8u) * ulong(p.n_out) + ulong(n0_tg + (sg_n * 4u + j) * 8u), ulong(p.n_out), ulong2(0, 0), false); \
            } \
        } \
    } else { \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        threadgroup float* cs = reinterpret_cast<threadgroup float*>(sa) + sg * 256u; \
        _Pragma("unroll") \
        for (uint mi = 0u; mi < 2u; ++mi) { \
            _Pragma("unroll") \
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(mc[mi * 4u + j], cs + j * 64u, 8ul, ulong2(0, 0), false); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            uint m0 = (sg_m * 2u + mi) * 8u + (lane >> 3u), m1 = m0 + 4u; \
            _Pragma("unroll") \
            for (uint j = 0u; j < 4u; ++j) { \
                uint ncol = n0_tg + (sg_n * 4u + j) * 8u + (lane & 7u); \
                if (ncol < p.n_out) { \
                    if (m0 < nr) out[ulong(p.out_off) + ulong(r0 + m0) * ulong(p.n_out) + ulong(ncol)] = apply_epilogue(cs[j * 64u + lane], p.epilogue); \
                    if (m1 < nr) out[ulong(p.out_off) + ulong(r0 + m1) * ulong(p.n_out) + ulong(ncol)] = apply_epilogue(cs[j * 64u + lane + 32u], p.epilogue); \
                } \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } \
}

// m32_n32: NR0=32, NR1=32, NK=64 (higher TG count for n_out <= 4096 on 76-core Ultra!).
#define MMV_DEF_MMA_M32_N32(NAME, DEQ_FN) \
kernel void NAME( \
    const device uchar* w [[buffer(0)]], \
    const device float4* x4 [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant MatvecParams& p [[buffer(3)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup half sa[2048]; \
    threadgroup half sb[2048]; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint sg_n = sg & 1u, sg_m = sg >> 1u; \
    uint n0_tg = wg.x * 32u; \
    uint r0 = wg.z * 32u; \
    uint nr = min(32u, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_ch16 = p.n_in >> 4u; \
    uint rn = tid >> 2u, il = tid & 3u; \
    uint nb = rn >> 3u, n_loc = rn & 7u; \
    uint row = n0_tg + rn; \
    bool valid_r = (row < p.n_out); \
    const device uchar* rptr = w + ulong(p.byte_off) + ulong(min(row, p.n_out - 1u)) * ulong(p.row_bytes); \
    simdgroup_float8x8 mc[4]; \
    _Pragma("unroll") \
    for (uint j = 0u; j < 4u; ++j) mc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    uint n_ks = max(p.k_splits, 1u); \
    uint ks = wg.y; \
    uint n_steps = (n_ch16 + 3u) >> 2u; \
    uint steps_per = (n_steps + n_ks - 1u) / n_ks; \
    uint ch_start = min(ks * steps_per * 4u, n_ch16); \
    uint ch_end = min((ks + 1u) * steps_per * 4u, n_ch16); \
    ulong out_base = (n_ks > 1u) ? (ulong(ks) * ulong(p.n_rows) * ulong(p.n_out)) : ulong(p.out_off); \
    for (uint ch = ch_start; ch < ch_end; ch += 4u) { \
        half4 q[4] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)}; \
        if (valid_r) DEQ_FN(rptr, ch + il, q); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        mmv_store_sa16(sa, 4u, il * 2u, nb, n_loc, q); \
        _Pragma("unroll") \
        for (uint pass = 0u; pass < 4u; ++pass) { \
            uint idx = tid + pass * 128u; \
            uint m_row = idx >> 4u, k4 = idx & 15u; \
            float4 xv = (m_row < nr) ? x4[ulong(r0 + m_row) * ulong(n4) + ulong(ch * 4u + k4)] : float4(0.0f); \
            uint ik_x = k4 >> 1u, kl_x = (k4 & 1u) * 4u; \
            *reinterpret_cast<threadgroup half4*>(sb + ik_x * 256u + (m_row >> 3u) * 64u + (m_row & 7u) * 8u + kl_x) = half4(clamp(xv, -65504.0f, 65504.0f)); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        simdgroup_half8x8 ma[2], mb_m[2]; \
        _Pragma("unroll") \
        for (uint ik = 0u; ik < 8u; ++ik) { \
            simdgroup_load(ma[0], sb + ik * 256u + (sg_m * 2u + 0u) * 64u, 8ul, ulong2(0, 0), false); \
            simdgroup_load(ma[1], sb + ik * 256u + (sg_m * 2u + 1u) * 64u, 8ul, ulong2(0, 0), false); \
            simdgroup_load(mb_m[0], sa + ik * 256u + (sg_n * 2u + 0u) * 64u, 8ul, ulong2(0, 0), false); \
            simdgroup_load(mb_m[1], sa + ik * 256u + (sg_n * 2u + 1u) * 64u, 8ul, ulong2(0, 0), false); \
            simdgroup_multiply_accumulate(mc[0], ma[0], mb_m[0], mc[0]); \
            simdgroup_multiply_accumulate(mc[1], ma[0], mb_m[1], mc[1]); \
            simdgroup_multiply_accumulate(mc[2], ma[1], mb_m[0], mc[2]); \
            simdgroup_multiply_accumulate(mc[3], ma[1], mb_m[1], mc[3]); \
        } \
    } \
    if (p.epilogue == 0u && nr == 32u && n0_tg + 32u <= p.n_out) { \
        _Pragma("unroll") \
        for (uint mi = 0u; mi < 2u; ++mi) { \
            _Pragma("unroll") \
            for (uint j = 0u; j < 2u; ++j) { \
                simdgroup_store(mc[mi * 2u + j], out + out_base + ulong(r0 + (sg_m * 2u + mi) * 8u) * ulong(p.n_out) + ulong(n0_tg + (sg_n * 2u + j) * 8u), ulong(p.n_out), ulong2(0, 0), false); \
            } \
        } \
    } else { \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        threadgroup float* cs = reinterpret_cast<threadgroup float*>(sa) + sg * 256u; \
        _Pragma("unroll") \
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(mc[j], cs + j * 64u, 8ul, ulong2(0, 0), false); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        _Pragma("unroll") \
        for (uint mi = 0u; mi < 2u; ++mi) { \
            uint m0 = (sg_m * 2u + mi) * 8u + (lane >> 3u), m1 = m0 + 4u; \
            _Pragma("unroll") \
            for (uint j = 0u; j < 2u; ++j) { \
                uint ncol = n0_tg + (sg_n * 2u + j) * 8u + (lane & 7u); \
                if (ncol < p.n_out) { \
                    uint off = (mi * 2u + j) * 64u; \
                    if (m0 < nr) out[out_base + ulong(r0 + m0) * ulong(p.n_out) + ulong(ncol)] = apply_epilogue(cs[off + lane], p.epilogue); \
                    if (m1 < nr) out[out_base + ulong(r0 + m1) * ulong(p.n_out) + ulong(ncol)] = apply_epilogue(cs[off + lane + 32u], p.epilogue); \
                } \
            } \
        } \
    } \
}

kernel void mmv_splitk_reduce(
    const device float* part [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant SplitKReduceParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint gid = wg.x * 256u + tid;
    if (gid >= p.total) return;
    float acc = 0.0f;
    for (uint s = 0u; s < p.k_splits; ++s) {
        acc += part[ulong(s) * ulong(p.total) + ulong(gid)];
    }
    out[ulong(p.out_off) + ulong(gid)] = apply_epilogue(acc, p.epilogue);
}

MMV_DEF_MMA_M8(mmv_mma_q4k_m8, mmv_deq16_q4k)
MMV_DEF_MMA_M16(mmv_mma_q4k_m16, mmv_deq16_q4k)
MMV_DEF_MMA_M32(mmv_mma_q4k_m32, mmv_deq16_q4k)
MMV_DEF_MMA_M32_N32(mmv_mma_q4k_m32_n32, mmv_deq16_q4k)

MMV_DEF_MMA_M8(mmv_mma_q6k_m8, mmv_deq16_q6k)
MMV_DEF_MMA_M16(mmv_mma_q6k_m16, mmv_deq16_q6k)
MMV_DEF_MMA_M32(mmv_mma_q6k_m32, mmv_deq16_q6k)
MMV_DEF_MMA_M32_N32(mmv_mma_q6k_m32_n32, mmv_deq16_q6k)

MMV_DEF_MMA_M8(mmv_mma_q5_0_m8, mmv_deq16_q5_0)
MMV_DEF_MMA_M16(mmv_mma_q5_0_m16, mmv_deq16_q5_0)
MMV_DEF_MMA_M32(mmv_mma_q5_0_m32, mmv_deq16_q5_0)
MMV_DEF_MMA_M32_N32(mmv_mma_q5_0_m32_n32, mmv_deq16_q5_0)

MMV_DEF_MMA_M8(mmv_mma_q5_1_m8, mmv_deq16_q5_1)
MMV_DEF_MMA_M16(mmv_mma_q5_1_m16, mmv_deq16_q5_1)
MMV_DEF_MMA_M32(mmv_mma_q5_1_m32, mmv_deq16_q5_1)
MMV_DEF_MMA_M32_N32(mmv_mma_q5_1_m32_n32, mmv_deq16_q5_1)

MMV_DEF_MMA_M8(mmv_mma_q8_0_m8, mmv_deq16_q8_0)
MMV_DEF_MMA_M16(mmv_mma_q8_0_m16, mmv_deq16_q8_0)
MMV_DEF_MMA_M32(mmv_mma_q8_0_m32, mmv_deq16_q8_0)
MMV_DEF_MMA_M32_N32(mmv_mma_q8_0_m32_n32, mmv_deq16_q8_0)

#undef MMV_DEF_MMA_M8
#undef MMV_DEF_MMA_M16
#undef MMV_DEF_MMA_M32
#undef MMV_DEF_MMA_M32_N32
"#;

const MSL_F32_SCALAR_FAST_FALLBACKS: &str = r#"
kernel void mmv_f32_scalar(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 5u;
    uint lane = tid & 31u;
    uint row = wg.x * 4u + sub;
    bool valid = (row < p.n_out);
    float acc = 0.0f;
    if (valid) {
        const device float* row_f = reinterpret_cast<const device float*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < p.n_in; i += 32u) {
            acc += row_f[i] * x[i];
        }
    }
    acc = simd_sum(acc);
    if (valid && lane == 0u) out[p.out_off + row] = apply_epilogue(acc, p.epilogue);
}

kernel void mmv_f32_scalar_batch(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 5u;
    uint lane = tid & 31u;
    uint row = wg.x * 4u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        const device float* row_f = reinterpret_cast<const device float*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < p.n_in; i += 32u) {
            float q = row_f[i];
            for (uint r = 0u; r < nr; ++r) {
                acc[r] += q * x[(r0 + r) * p.n_in + i];
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float v = simd_sum(acc[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = apply_epilogue(v, p.epilogue);
    }
}

kernel void mmv_f32_scalar_mmi(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb], x_row = jobs[jb + 2u], out_slot = jobs[jb + 10u];
    uint sub = tid >> 5u, lane = tid & 31u;
    uint row = wg.x * 4u + sub;
    bool valid = (row < p.n_out);
    float acc = 0.0f;
    if (valid) {
        const device float* row_f = reinterpret_cast<const device float*>(
            w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row) * ulong(p.row_bytes));
        const device float* xr = x + ulong(x_row) * ulong(p.n_in);
        for (uint i = lane; i < p.n_in; i += 32u) acc += row_f[i] * xr[i];
    }
    acc = simd_sum(acc);
    if (valid && lane == 0u) out[ulong(out_slot) * ulong(p.n_out) + ulong(row)] = apply_epilogue(acc, p.epilogue);
}

kernel void mmv_f32_scalar_mmi_b8(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* jobs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MulMatIdParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint g = wg.z;
    if (g >= p.n_groups) return;
    uint jb = g * 18u;
    uint eid = jobs[jb], nr = min(8u, jobs[jb + 1u]);
    if (nr == 0u) return;
    uint xr[8], os[8];
    for (uint r = 0u; r < nr; ++r) { xr[r] = jobs[jb + 2u + r]; os[r] = jobs[jb + 10u + r]; }
    uint sub = tid >> 5u, lane = tid & 31u;
    uint row = wg.x * 4u + sub;
    bool valid = (row < p.n_out);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        const device float* row_f = reinterpret_cast<const device float*>(
            w + ulong(p.byte_off) + ulong(eid) * ulong(p.exp_stride_bytes) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < p.n_in; i += 32u) {
            float q = row_f[i];
            for (uint r = 0u; r < nr; ++r) acc[r] += q * x[ulong(xr[r]) * ulong(p.n_in) + ulong(i)];
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float v = simd_sum(acc[r]);
        if (valid && lane == 0u) out[ulong(os[r]) * ulong(p.n_out) + ulong(row)] = apply_epilogue(v, p.epilogue);
    }
}
"#;

const MSL_F32_SCALAR_SAFE_FALLBACKS: &str = r#"
kernel void mmv_f32_scalar_gu(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 5u;
    uint lane = tid & 31u;
    uint row = wg.x * 4u + sub;
    bool valid = (row < p.n_out);
    float acc_g = 0.0f, acc_u = 0.0f;
    if (valid) {
        ulong r_stride = ulong(row) * ulong(p.row_bytes);
        const device float* gf = reinterpret_cast<const device float*>(wg_buf + ulong(p.byte_off_g) + r_stride);
        const device float* uf = reinterpret_cast<const device float*>(wu_buf + ulong(p.byte_off_u) + r_stride);
        for (uint i = lane; i < p.n_in; i += 32u) {
            float xv = x[i];
            acc_g += gf[i] * xv;
            acc_u += uf[i] * xv;
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = apply_gate_act(acc_g, acc_u, p.act);
}

kernel void mmv_f32_scalar_gu_batch(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 5u;
    uint lane = tid & 31u;
    uint row = wg.x * 4u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        ulong r_stride = ulong(row) * ulong(p.row_bytes);
        const device float* gf = reinterpret_cast<const device float*>(wg_buf + ulong(p.byte_off_g) + r_stride);
        const device float* uf = reinterpret_cast<const device float*>(wu_buf + ulong(p.byte_off_u) + r_stride);
        for (uint i = lane; i < p.n_in; i += 32u) {
            float gq = gf[i], uq = uf[i];
            for (uint r = 0u; r < nr; ++r) {
                float xv = x[(r0 + r) * p.n_in + i];
                acc_g[r] += gq * xv;
                acc_u[r] += uq * xv;
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float vg = simd_sum(acc_g[r]);
        float vu = simd_sum(acc_u[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = apply_gate_act(vg, vu, p.act);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn check_msl_source(src: &str) -> usize {
        let mut depth: isize = 0;
        for (idx, ch) in src.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    assert!(depth >= 0, "unmatched '}}' at byte {idx}");
                }
                _ => {}
            }
        }
        assert_eq!(depth, 0, "unbalanced braces in generated MSL (final depth {depth})");
        assert!(
            !src.contains("[[thread_position_in_threadgroup]]"),
            "MSL must use scalar [[thread_index_in_threadgroup]], not [[thread_position_in_threadgroup]]"
        );
        let mut kernel_count = 0usize;
        for part in src.split("kernel void ").skip(1) {
            kernel_count += 1;
            let (name, rest) = part.split_once('(').expect("kernel signature opening '('");
            let mut paren = 1isize;
            let mut sig_end = None;
            for (idx, ch) in rest.char_indices() {
                match ch {
                    '(' => paren += 1,
                    ')' => {
                        paren -= 1;
                        if paren == 0 {
                            sig_end = Some(idx);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let sig_end = sig_end.unwrap_or_else(|| panic!("kernel {name} missing closing ')'"));
            let sig = &rest[..sig_end];
            assert!(
                sig.contains("uint3 wg [[threadgroup_position_in_grid]]"),
                "kernel {name} missing uint3 wg [[threadgroup_position_in_grid]]"
            );
            assert!(
                sig.contains("[[thread_index_in_threadgroup]]"),
                "kernel {name} missing scalar [[thread_index_in_threadgroup]]"
            );
            let after_sig = &rest[sig_end + 1..];
            let body_start = after_sig.find('{').unwrap_or_else(|| panic!("kernel {name} missing opening '{{'"));
            let mut kdepth = 0isize;
            let mut closed = false;
            for ch in after_sig[body_start..].chars() {
                match ch {
                    '{' => kdepth += 1,
                    '}' => {
                        kdepth -= 1;
                        if kdepth == 0 {
                            closed = true;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            assert!(closed && kdepth == 0, "kernel {name} has unbalanced braces");
        }
        kernel_count
    }

    #[test]
    fn generated_msl_covers_all_14_types_balanced_braces_and_scalar_tid() {
        let fast = build_matvec_fast_msl();
        let safe = build_matvec_safe_msl();

        // Fast library must not contain transcendental nonlinearities (`exp(`, `tanh(`).
        assert!(!fast.contains("tanh("), "fast MSL must not contain tanh");
        assert!(!fast.contains("exp("), "fast MSL must not contain exp");

        let fast_kernels = check_msl_source(&fast);
        let safe_kernels = check_msl_source(&safe);
        // Fast: 14 * (l8, l16, l32, batch, mmi_l8, mmi_b8) + 7 R=2 GEMV + 4 R=2 MMI + 7 v4/l16 fast + 4 f32 scalar.
        // Note: 20 MMA kernels are instantiated via macros (`MMV_DEF_MMA_*`), so `split("kernel void ")`
        // counts the 4 macro definitions + all explicit kernels.
        assert_eq!(fast_kernels, 14 * 6 + 7 + 4 + 9 + 4 + 4);
        // Safe: 14 * (gu_l8, gu_l16, gu_l32, gu_batch) + 2 f32 scalar gu.
        assert_eq!(safe_kernels, 14 * 4 + 2);

        let expected = [
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::IQ4NL,
            GgmlType::MXFP4,
            GgmlType::BF16,
            GgmlType::F16,
            GgmlType::F32,
        ];
        assert_eq!(SUPPORTED_TYPES, expected);
        for ty in expected {
            let slug = type_slug(ty).expect("slug present");
            for suffix in ["l8", "l16", "l32", "batch", "mmi_l8", "mmi_b8"] {
                let entry = format!("kernel void mmv_{slug}_{suffix}(");
                assert!(fast.contains(&entry), "missing generated fast kernel {entry}");
            }
            for suffix in ["gu_l8", "gu_l16", "gu_l32", "gu_batch"] {
                let entry = format!("kernel void mmv_{slug}_{suffix}(");
                assert!(safe.contains(&entry), "missing generated safe kernel {entry}");
            }
        }
        for entry in [
            "kernel void mmv_q4k_l8_r2(",
            "kernel void mmv_q5k_l8_r2(",
            "kernel void mmv_q6k_llama_r2(",
            "kernel void mmv_q8_0_l8_r2_s4(",
            "kernel void mmv_q8_0_v4_r2_s2(",
            "kernel void mmv_q5_0_l8_r2(",
            "kernel void mmv_q5_1_l8_r2(",
            "kernel void mmv_q4k_mmi_l8_r2(",
            "kernel void mmv_q5_0_mmi_l8_r2(",
            "kernel void mmv_q5_1_mmi_l8_r2(",
            "kernel void mmv_q8_0_mmi_l8_r2(",
            "kernel void mmv_f32_scalar(",
            "kernel void mmv_f32_scalar_batch(",
            "kernel void mmv_f32_scalar_mmi(",
            "kernel void mmv_f32_scalar_mmi_b8(",
        ] {
            assert!(fast.contains(entry), "missing fast kernel {entry}");
        }
        for entry in ["kernel void mmv_f32_scalar_gu(", "kernel void mmv_f32_scalar_gu_batch("] {
            assert!(safe.contains(entry), "missing safe kernel {entry}");
        }
    }

    #[test]
    fn select_lanes_returns_valid_geometry_for_all_types() {
        for &ty in &SUPPORTED_TYPES {
            for &n_in in &[256usize, 512, 1024, 2048, 2560, 4096, 8192] {
                for &n_out in &[64usize, 512, 1024, 4096, 32768] {
                    let (lanes, rows_per_tg) = select_lanes(ty, n_in, n_out);
                    assert!(
                        matches!(lanes, 8 | 16 | 32),
                        "invalid lanes {lanes} for ({ty:?}, n_in={n_in}, n_out={n_out})"
                    );
                    assert!(lanes.is_power_of_two());
                    assert!(rows_per_tg > 0, "rows_per_tg must be non-zero");
                    assert_eq!(lanes * rows_per_tg, 128);
                }
            }
        }
        // Proven M2 Ultra heuristic checks:
        assert_eq!(select_lanes(GgmlType::Q4K, 2560, 10240), (8, 16));
        assert_eq!(select_lanes(GgmlType::Q5K, 2560, 4096), (8, 16));
        assert_eq!(select_lanes(GgmlType::Q6K, 2560, 4096), (8, 16));
        assert_eq!(select_lanes(GgmlType::Q8_0, 1536, 4096), (16, 8));
        assert_eq!(select_lanes(GgmlType::BF16, 4096, 4096), (32, 4));
    }

    #[test]
    fn supported_type_alignment_rules_match_loads() {
        assert!(is_supported_type(GgmlType::Q4K, 256, 16));
        assert!(!is_supported_type(GgmlType::Q4K, 256, 8));
        assert!(is_supported_type(GgmlType::Q5K, 256, 0));
        assert!(!is_supported_type(GgmlType::Q5K, 128, 0));
        assert!(is_supported_type(GgmlType::Q6K, 256, 2));
        assert!(is_supported_type(GgmlType::Q3K, 256, 2));
        assert!(is_supported_type(GgmlType::Q2K, 256, 4));
        assert!(!is_supported_type(GgmlType::Q2K, 256, 2));
        assert!(is_supported_type(GgmlType::Q8_0, 32, 4));
        assert!(!is_supported_type(GgmlType::Q8_0, 32, 2));
        assert!(is_supported_type(GgmlType::Q4_0, 32, 2));
        assert!(is_supported_type(GgmlType::Q5_0, 32, 2));
        assert!(is_supported_type(GgmlType::Q5_1, 32, 4));
        assert!(is_supported_type(GgmlType::IQ4NL, 32, 2));
        assert!(is_supported_type(GgmlType::MXFP4, 32, 1));
        assert!(is_supported_type(GgmlType::BF16, 4, 4));
        assert!(is_supported_type(GgmlType::F16, 4, 4));
        assert!(is_supported_type(GgmlType::F32, 3, 4));
    }
}
