//! Native `objc2-metal` `ConcurrentEncoder` fast path for Gemma 4 (`gemma4`: E2B / E4B) on Apple Silicon.
//!
//! Adapted from Magnitude (`magnitudedev/magnitude`, Apache-2.0):
//! * `inference/seismic/backends/metal/src/direct.rs:546-630` — single `MTLDispatchType::Concurrent`
//!   encoder per forward step with lazy `MTLBarrierScope::Buffers` barriers only between dependent
//!   stages (`wq`/`wk`/`wv` concurrent, `gate`/`up` concurrent, `lm_head` chunks concurrent).
//! * `inference/seismic/native-library/metal/gemv.h:369-470` — simdgroup GEMV (`LANES ∈ {8, 16, 32}`,
//!   zero threadgroup barriers in the K-loop, `simd_sum` / `simd_shuffle_xor` butterfly reduction).
//! * `inference/seismic/native-library/metal/projection.h:5543-5922` — multi-row `matvec_batch`
//!   kernel keeping each weight block loaded once across up to 8 activation rows, eliminating the
//!   `GEMM_MIN_ROWS = 8` cliff for speculative verify (`m = 5`) and small prefill chunks.
//! * `inference/seismic/native-library/metal/packets.h:127-147` — exact `byte_floats`
//!   (`| 0x64006400u`) unpacking; pure linear GEMV/MMA kernels compile with
//!   `compile_fast_msl_library` (`MTLMathMode::Fast`) while nonlinear kernels compile with
//!   `compile_safe_msl_library` (`MTLMathMode::Safe`).
//!
//! Decodes directly from raw GGUF AoS blocks (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`),
//! passes kernel params inline via `setBytes` (no `PARAM_SLOTS` ring), and reads logits / greedy
//! argmax directly from unified `MTLResourceOptions::StorageModeShared` memory (no `wgpu` poll/map).
//!
//! `TLLM_G4_NO_METAL_CONCURRENT=1` disables this fast path and falls back to the `wgpu` graph.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice, MTLLibrary};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;
use tllm_gguf::GgmlType;

use crate::backend::{GpuWeightBuffer, WgpuAccel};
use crate::cpu::{CpuGgufBackend, Gemma4Desc, InkWRef};
use crate::gpu_gemma4::BatchOut;
use crate::gpu_gemma4_shaders::G4_MAX_HD;
use crate::gpu_sample::{
    parse_record, SampleReq, FLAG_GUMBEL, FLAG_SUMS, SAMPLE_CHUNK, SAMPLE_K, SAMPLE_MAX_PARTS, SAMPLE_STRIDE,
};
use crate::metal_concurrent::{
    compile_fast_msl_library, compile_safe_msl_library, contents_f32, contents_f32_mut, create_compute_pipeline,
    new_command_queue, pooled, raw_device, ConcurrentEncoder, METAL_BYTE_FLOATS_MSL,
};
use crate::metal_mem::{alloc_shared, raw_buffer};

/// Rows of the logits buffer (verify batch / prompt-logprob window).
const MAX_LOGIT_ROWS: usize = 32;
/// Split-KV partitions of one decode attention and the shortest attended span that is split.
const MAX_SPLITS: usize = 16;
const SPLIT_MIN_LEN: usize = 512;
/// Maximum rows processed per threadgroup in the batched matvec kernel (weights loaded once).
const BATCH_ROWS: usize = 8;
/// Maximum hidden width (`float4`s) supported by the fused `add_rms` threadgroup cache (`1024 * 4 = 4096`).
const ADDRMS_MAX_DIM: usize = 4096;

/// Wrapper giving retained `MTLBuffer` handles `Send + Sync` so `WgpuBackend` keeps its bounds.
struct MtlBuf(Retained<ProtocolObject<dyn MTLBuffer>>);

// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal buffers are immutable handles synchronized by command encoding
unsafe impl Send for MtlBuf {}
// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal buffers are immutable handles synchronized by command encoding
unsafe impl Sync for MtlBuf {}

impl MtlBuf {
    #[inline]
    fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.0
    }
}

struct MtlDevice(Retained<ProtocolObject<dyn MTLDevice>>);

// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — MTLDevice is thread-safe per Apple Metal documentation
unsafe impl Send for MtlDevice {}
// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — MTLDevice is thread-safe per Apple Metal documentation
unsafe impl Sync for MtlDevice {}

/// Retained `(MTLBuffer, 256B-aligned bind offset, remainder byte_off, rows)` for one weight chunk.
struct MtlWeightChunk {
    buf: MtlBuf,
    bind_off: usize,
    rem_off: u32,
    rows: usize,
}

struct MtlWeight {
    ty: GgmlType,
    n_in: usize,
    chunks: Vec<MtlWeightChunk>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatvecMslParams {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    byte_off: u32,
    out_off: u32,
    row_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GateUpMslParams {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    byte_off_g: u32,
    byte_off_u: u32,
    out_off: u32,
    row_bytes: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddRmsMatvecMslParams {
    n_in: u32,
    n_out: u32,
    byte_off_a: u32,
    byte_off_b: u32,
    out_off: u32,
    row_bytes: u32,
    eps: f32,
    post_eps: f32,
    scale: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopyMslParams {
    len: u32,
    src_off: u32,
    dst_off: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemMslParams {
    len: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsMslParams {
    n_rows: u32,
    dim: u32,
    eps: f32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkvMslParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_rot: u32,
    pos: u32,
    eps: f32,
    row_off: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnSplitMslParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    len: u32,
    k_start: u32,
    scale: f32,
    n_splits: u32,
    chunk: u32,
    direct: u32,
    fuse_qnorm: u32,
    n_rot: u32,
    eps: f32,
    row_off: u32,
    part_off: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnPrefillMslParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_tokens: u32,
    start_pos: u32,
    window: u32,
    scale: f32,
    fuse_qnorm: u32,
    n_rot: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnCombineMslParams {
    n_qh: u32,
    hd: u32,
    n_splits: u32,
    row_off: u32,
    part_off: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PleGateMslParams {
    n_ple: u32,
    len: u32,
    row: u32,
    off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PleInMslParams {
    n_rows: u32,
    dim: u32,
    n_ple: u32,
    eps: f32,
    byte_off: u32,
    ple_row: u32,
    ple_off: u32,
    row_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddRmsMslParams {
    n_rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    scale: f32,
    has_next: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScaleSoftcapMslParams {
    len: u32,
    scale: f32,
    cap: f32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgmaxMslParams {
    vocab: u32,
    n_parts: u32,
    scale: f32,
    cap: f32,
    stride: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SampleRowMslParam {
    k: u32,
    inv_t: f32,
    seed_lo: u32,
    seed_hi: u32,
    flags: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SampleBatchMslParams {
    vocab: u32,
    stride: u32,
    n_parts: u32,
    n_rows: u32,
    scale: f32,
    cap: f32,
    _p0: u32,
    _p1: u32,
    rows: [SampleRowMslParam; MAX_LOGIT_ROWS],
}

#[derive(Clone, Copy)]
struct LanePipes {
    l8: usize,
    l16: usize,
    l32: usize,
    batch: usize,
}

#[derive(Clone, Copy)]
struct QuantExtraPipes {
    gu_l8: usize,
    gu_l16: usize,
    gu_l32: usize,
    gu_batch: usize,
    addrms: usize,
    gu_addrms: usize,
}

#[derive(Clone, Copy)]
struct MmaBatchPipes {
    m8: usize,
    m16: usize,
    m32: usize,
    m8_k2: usize,
    m16_k2: usize,
    m32_k2: usize,
}

#[derive(Clone, Copy)]
struct MmaGuPipes {
    m8: usize,
    m16: usize,
    m32: usize,
}

struct MtlPipes {
    all: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    q4k: LanePipes,
    q5k: LanePipes,
    q6k: LanePipes,
    q8_0: LanePipes,
    bf16: LanePipes,
    f16: LanePipes,
    f32_v4: LanePipes,
    q4k_l8_r2: usize,
    q5k_l8_r2: usize,
    #[allow(dead_code)]
    q8_0_l16_r2: usize,
    q8_0_l8_r2_s4: usize,
    q8_0_v4_r2_s2: usize,
    #[allow(dead_code)]
    q4k_llama_r2: usize,
    q6k_llama_r2: usize,
    #[allow(dead_code)]
    q8_0_llama_r2: usize,
    f32_sg1: usize,
    q4k_x: QuantExtraPipes,
    q5k_x: QuantExtraPipes,
    q6k_x: QuantExtraPipes,
    q8_0_x: QuantExtraPipes,
    bf16_gu: LanePipes,
    f16_gu: LanePipes,
    f32_gu: LanePipes,
    f32_sc: usize,
    f32_sc_batch: usize,
    q4k_mma: MmaBatchPipes,
    q5k_mma: MmaBatchPipes,
    q6k_mma: MmaBatchPipes,
    q8_0_mma: MmaBatchPipes,
    bf16_mma: MmaBatchPipes,
    f16_mma: MmaBatchPipes,
    f32_mma: MmaBatchPipes,
    q4k_gu_mma: MmaGuPipes,
    q5k_gu_mma: MmaGuPipes,
    q6k_gu_mma: MmaGuPipes,
    q8_0_gu_mma: MmaGuPipes,
    copy: usize,
    rms_norm: usize,
    rms_add: usize,
    gelu_mul: usize,
    qkv: usize,
    attn_split: usize,
    attn_combine: usize,
    attn_prefill: usize,
    ple_gate: usize,
    ple_in: usize,
    ple_in_q4k: usize,
    ple_in_q6k: usize,
    ple_in_q8_0: usize,
    ple_in_bf16: usize,
    ple_in_f16: usize,
    add_rms: usize,
    add_rms4: usize,
    add_rms2: usize,
    scale_softcap: usize,
    argmax_part: usize,
    argmax_final: usize,
    sample_part: usize,
    sample_final: usize,
}

impl MtlPipes {
    // NLL-safe helper so `lanes` doesn't capture `add` across later calls.
    fn add_pipe(
        device: &ProtocolObject<dyn MTLDevice>,
        lib: &ProtocolObject<dyn MTLLibrary>,
        all: &mut Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        entry: &str,
    ) -> Result<usize> {
        let pipe = create_compute_pipeline(device, lib, entry)?;
        let width = pipe.threadExecutionWidth();
        if width != 32 {
            bail!("metal: unexpected threadExecutionWidth {width} for '{entry}' (expected 32)");
        }
        let idx = all.len();
        all.push(pipe);
        Ok(idx)
    }

    fn compile(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        // Pure linear multiply-add kernels (no tanh/rsqrt/exp/softcap/gelu) compile with fast math;
        // all nonlinear and fused-norm/gelu kernels stay in the safe-math library.
        let fast_lib = compile_fast_msl_library(device, &build_fast_msl_source())?;
        let safe_lib = compile_safe_msl_library(device, &build_safe_msl_source())?;
        let mut all = Vec::with_capacity(165);
        let lanes = |lib: &ProtocolObject<dyn MTLLibrary>,
                     all: &mut Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
                     prefix: &str|
         -> Result<LanePipes> {
            Ok(LanePipes {
                l8: Self::add_pipe(device, lib, all, &format!("{prefix}_l8"))?,
                l16: Self::add_pipe(device, lib, all, &format!("{prefix}_l16"))?,
                l32: Self::add_pipe(device, lib, all, &format!("{prefix}_l32"))?,
                batch: Self::add_pipe(device, lib, all, &format!("{prefix}_batch"))?,
            })
        };
        let mma_batch = |all: &mut Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
                         prefix: &str|
         -> Result<MmaBatchPipes> {
            Ok(MmaBatchPipes {
                m8: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_m8"))?,
                m16: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_m16"))?,
                m32: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_m32"))?,
                m8_k2: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_m8_k2"))?,
                m16_k2: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_m16_k2"))?,
                m32_k2: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_m32_k2"))?,
            })
        };
        // Fused matvec/MMA kernels with clamped tanh ([-15, 15]) and positive-eps rsqrt are NaN-free
        // under MTLMathMode::Fast and recover full AGX FMA/dot-product throughput on Q/K/V and gate+up.
        let mma_gu = |all: &mut Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
                      prefix: &str|
         -> Result<MmaGuPipes> {
            Ok(MmaGuPipes {
                m8: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_gu_m8"))?,
                m16: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_gu_m16"))?,
                m32: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_gu_m32"))?,
            })
        };
        let qextra = |all: &mut Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
                      prefix: &str|
         -> Result<QuantExtraPipes> {
            Ok(QuantExtraPipes {
                gu_l8: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_gu_l8"))?,
                gu_l16: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_gu_l16"))?,
                gu_l32: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_gu_l32"))?,
                gu_batch: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_gu_batch"))?,
                addrms: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_addrms"))?,
                gu_addrms: Self::add_pipe(device, &fast_lib, all, &format!("{prefix}_gu_addrms"))?,
            })
        };
        let q4k = lanes(&fast_lib, &mut all, "g4_mv_q4k")?;
        let q5k = lanes(&fast_lib, &mut all, "g4_mv_q5k")?;
        let q6k = lanes(&fast_lib, &mut all, "g4_mv_q6k")?;
        let q8_0 = lanes(&fast_lib, &mut all, "g4_mv_q8_0")?;
        let bf16 = lanes(&fast_lib, &mut all, "g4_mv_bf16")?;
        let f16 = lanes(&fast_lib, &mut all, "g4_mv_f16")?;
        let f32_v4 = lanes(&fast_lib, &mut all, "g4_mv_f32")?;
        let q4k_l8_r2 = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_q4k_l8_r2")?;
        let q5k_l8_r2 = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_q5k_l8_r2")?;
        let q8_0_l16_r2 = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_q8_0_l16_r2")?;
        let q8_0_l8_r2_s4 = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_q8_0_l8_r2_s4")?;
        let q8_0_v4_r2_s2 = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_q8_0_v4_r2_s2")?;
        let q4k_llama_r2 = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_q4k_llama_r2")?;
        let q6k_llama_r2 = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_q6k_llama_r2")?;
        let q8_0_llama_r2 = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_q8_0_llama_r2")?;
        let f32_sg1 = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_f32_sg1")?;
        let q4k_x = qextra(&mut all, "g4_mv_q4k")?;
        let q5k_x = qextra(&mut all, "g4_mv_q5k")?;
        let q6k_x = qextra(&mut all, "g4_mv_q6k")?;
        let q8_0_x = qextra(&mut all, "g4_mv_q8_0")?;
        let bf16_gu = lanes(&fast_lib, &mut all, "g4_mv_bf16_gu")?;
        let f16_gu = lanes(&fast_lib, &mut all, "g4_mv_f16_gu")?;
        let f32_gu = lanes(&fast_lib, &mut all, "g4_mv_f32_gu")?;
        let f32_sc = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_f32_scalar")?;
        let f32_sc_batch = Self::add_pipe(device, &fast_lib, &mut all, "g4_mv_f32_scalar_batch")?;
        let q4k_mma = mma_batch(&mut all, "g4_mma_q4k")?;
        let q5k_mma = mma_batch(&mut all, "g4_mma_q5k")?;
        let q6k_mma = mma_batch(&mut all, "g4_mma_q6k")?;
        let q8_0_mma = mma_batch(&mut all, "g4_mma_q8_0")?;
        let bf16_mma = mma_batch(&mut all, "g4_mma_bf16")?;
        let f16_mma = mma_batch(&mut all, "g4_mma_f16")?;
        let f32_mma = mma_batch(&mut all, "g4_mma_f32")?;
        let q4k_gu_mma = mma_gu(&mut all, "g4_mma_q4k")?;
        let q5k_gu_mma = mma_gu(&mut all, "g4_mma_q5k")?;
        let q6k_gu_mma = mma_gu(&mut all, "g4_mma_q6k")?;
        let q8_0_gu_mma = mma_gu(&mut all, "g4_mma_q8_0")?;
        let copy = Self::add_pipe(device, &safe_lib, &mut all, "g4_copy")?;
        let rms_norm = Self::add_pipe(device, &safe_lib, &mut all, "g4_rms_norm")?;
        let rms_add = Self::add_pipe(device, &safe_lib, &mut all, "g4_rms_add")?;
        let gelu_mul = Self::add_pipe(device, &safe_lib, &mut all, "g4_gelu_mul")?;
        let qkv = Self::add_pipe(device, &safe_lib, &mut all, "g4_qkv")?;
        let attn_split = Self::add_pipe(device, &safe_lib, &mut all, "g4_attn_split")?;
        let attn_combine = Self::add_pipe(device, &safe_lib, &mut all, "g4_attn_combine")?;
        let attn_prefill = Self::add_pipe(device, &safe_lib, &mut all, "g4_attn_prefill")?;
        let ple_gate = Self::add_pipe(device, &safe_lib, &mut all, "g4_ple_gate")?;
        let ple_in = Self::add_pipe(device, &fast_lib, &mut all, "g4_ple_in")?;
        let ple_in_q4k = Self::add_pipe(device, &fast_lib, &mut all, "g4_ple_in_q4k")?;
        let ple_in_q6k = Self::add_pipe(device, &fast_lib, &mut all, "g4_ple_in_q6k")?;
        let ple_in_q8_0 = Self::add_pipe(device, &fast_lib, &mut all, "g4_ple_in_q8_0")?;
        let ple_in_bf16 = Self::add_pipe(device, &fast_lib, &mut all, "g4_ple_in_bf16")?;
        let ple_in_f16 = Self::add_pipe(device, &fast_lib, &mut all, "g4_ple_in_f16")?;
        let add_rms = Self::add_pipe(device, &safe_lib, &mut all, "g4_add_rms")?;
        let add_rms4 = Self::add_pipe(device, &safe_lib, &mut all, "g4_add_rms4")?;
        let add_rms2 = Self::add_pipe(device, &safe_lib, &mut all, "g4_add_rms2")?;
        let scale_softcap = Self::add_pipe(device, &safe_lib, &mut all, "g4_scale_softcap")?;
        let argmax_part = Self::add_pipe(device, &safe_lib, &mut all, "g4_argmax_part")?;
        let argmax_final = Self::add_pipe(device, &safe_lib, &mut all, "g4_argmax_final")?;
        let sample_part = Self::add_pipe(device, &safe_lib, &mut all, "g4_sample_part")?;
        let sample_final = Self::add_pipe(device, &safe_lib, &mut all, "g4_sample_final")?;
        Ok(Self {
            all,
            q4k,
            q5k,
            q6k,
            q8_0,
            bf16,
            f16,
            f32_v4,
            q4k_l8_r2,
            q5k_l8_r2,
            q8_0_l16_r2,
            q8_0_l8_r2_s4,
            q8_0_v4_r2_s2,
            q4k_llama_r2,
            q6k_llama_r2,
            q8_0_llama_r2,
            f32_sg1,
            q4k_x,
            q5k_x,
            q6k_x,
            q8_0_x,
            bf16_gu,
            f16_gu,
            f32_gu,
            f32_sc,
            f32_sc_batch,
            q4k_mma,
            q5k_mma,
            q6k_mma,
            q8_0_mma,
            bf16_mma,
            f16_mma,
            f32_mma,
            q4k_gu_mma,
            q5k_gu_mma,
            q6k_gu_mma,
            q8_0_gu_mma,
            copy,
            rms_norm,
            rms_add,
            gelu_mul,
            qkv,
            attn_split,
            attn_combine,
            attn_prefill,
            ple_gate,
            ple_in,
            ple_in_q4k,
            ple_in_q6k,
            ple_in_q8_0,
            ple_in_bf16,
            ple_in_f16,
            add_rms,
            add_rms4,
            add_rms2,
            scale_softcap,
            argmax_part,
            argmax_final,
            sample_part,
            sample_final,
        })
    }

    #[inline]
    fn get(&self, idx: usize) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.all[idx]
    }

    fn select_matvec(
        &self,
        ty: GgmlType,
        n_in: usize,
        n_out: usize,
        rows: usize,
        aligned16: bool,
        no_sg_mma: bool,
    ) -> (usize, usize, usize, usize) {
        if rows >= 2 {
            if !no_sg_mma {
                let mma = match ty {
                    GgmlType::Q4K => Some((self.q4k_mma, true)),
                    GgmlType::Q5K => Some((self.q5k_mma, true)),
                    GgmlType::Q6K => Some((self.q6k_mma, true)),
                    GgmlType::Q8_0 => Some((self.q8_0_mma, (n_in / 32).is_multiple_of(2))),
                    GgmlType::BF16 => Some((self.bf16_mma, n_in.is_multiple_of(64))),
                    GgmlType::F16 => Some((self.f16_mma, n_in.is_multiple_of(64))),
                    GgmlType::F32 if n_in >= 512 && n_out >= 1024 && n_in.is_multiple_of(4) && aligned16 => {
                        Some((self.f32_mma, n_in.is_multiple_of(64)))
                    }
                    _ => None,
                };
                if let Some((mp, can_k2)) = mma {
                    let batch_rows = if rows > 16 {
                        32
                    } else if rows > 8 {
                        16
                    } else {
                        8
                    };
                    let gz = rows.div_ceil(batch_rows);
                    let use_k2 = can_k2 && n_out.div_ceil(32) * gz < 152;
                    let (idx, rows_per_tg) = match (batch_rows, use_k2) {
                        (8, false) => (mp.m8, 32),
                        (16, false) => (mp.m16, 32),
                        (32, false) => (mp.m32, 32),
                        (8, true) => (mp.m8_k2, 16),
                        (16, true) => (mp.m16_k2, 16),
                        (32, true) => (mp.m32_k2, 16),
                        _ => unreachable!(),
                    };
                    return (idx, rows_per_tg, batch_rows, 128);
                }
            }
            let (idx, rows_per_tg) = match ty {
                GgmlType::Q4K => (self.q4k.batch, 8),
                GgmlType::Q5K => (self.q5k.batch, 8),
                GgmlType::Q6K => (self.q6k.batch, 8),
                GgmlType::Q8_0 => (self.q8_0.batch, 8),
                GgmlType::BF16 => (self.bf16.batch, 8),
                GgmlType::F16 => (self.f16.batch, 8),
                GgmlType::F32 if n_in.is_multiple_of(4) && aligned16 => (self.f32_v4.batch, 8),
                GgmlType::F32 => (self.f32_sc_batch, 4),
                _ => unreachable!("unsupported type checked at init"),
            };
            return (idx, rows_per_tg, BATCH_ROWS, 128);
        }
        let lp = match ty {
            GgmlType::Q4K => self.q4k,
            GgmlType::Q5K => self.q5k,
            GgmlType::Q6K => self.q6k,
            GgmlType::Q8_0 => self.q8_0,
            GgmlType::BF16 => self.bf16,
            GgmlType::F16 => self.f16,
            GgmlType::F32 if n_in.is_multiple_of(4) && aligned16 => self.f32_v4,
            GgmlType::F32 => return (self.f32_sc, 4, 1, 128),
            _ => unreachable!("unsupported type checked at init"),
        };
        let n_blocks = match ty {
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => n_in / 256,
            GgmlType::Q8_0 => n_in / 32,
            GgmlType::BF16 | GgmlType::F16 => n_in / 8,
            GgmlType::F32 => n_in / 4,
            _ => 1,
        };
        // Wave 4B/9C-Metal: proven M2 Ultra routing.
        // - Q8_0: char4 coalesced R=2 kernels (`l8_r2_s4`: 728.9 GB/s @ nr=262144, 674.4 GB/s @
        //   nr=10240; `v4_r2_s2`: 357.5 GB/s @ nr=2560, +52% vs l8_r2_s4).
        // - Q6K: `q6k_llama_r2` only for large outputs (`>= 16384`, 558 GB/s); interior projections
        //   fall through to `l8` (16 rows/TG, 128 thr).
        // - Q4K: avoid scalar `q4k_llama_r2`; route `>= 16384` to `q4k_l8_r2` and `>= 1024` to `l8`.
        if ty == GgmlType::Q8_0 && n_out >= 8192 && n_out.is_multiple_of(2) {
            return (self.q8_0_l8_r2_s4, 32, 1, 128);
        }
        if ty == GgmlType::Q8_0 && n_out >= 256 && n_out.is_multiple_of(2) && n_in >= 512 {
            return (self.q8_0_v4_r2_s2, 4, 1, 64);
        }
        if ty == GgmlType::Q6K && n_in >= 512 && n_out >= 16384 && n_out.is_multiple_of(2) {
            return (self.q6k_llama_r2, 4, 1, 64);
        }
        if ty == GgmlType::F32
            && n_in <= 1024
            && n_in.is_multiple_of(128)
            && n_in.is_multiple_of(4)
            && aligned16
            && n_out >= 1024
        {
            return (self.f32_sg1, 4, 1, 128);
        }
        if n_out >= 16384 && ty == GgmlType::Q4K {
            return (self.q4k_l8_r2, 32, 1, 128);
        }
        if n_out >= 16384 && ty == GgmlType::Q5K {
            return (self.q5k_l8_r2, 32, 1, 128);
        }
        // On Apple Silicon (76 cores on M2 Ultra), K-quants at n_in=2560 (10 blocks) suffer 33%
        // tail waste under l32; l8 gives 10 balanced iters, 16 rows/TG, and coalesced 128B reads.
        if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) && n_out >= 1024 {
            return (lp.l8, 16, 1, 128);
        }
        if ty == GgmlType::Q8_0 && n_blocks >= 16 && !n_blocks.is_multiple_of(32) && n_blocks.is_multiple_of(16) {
            return (lp.l16, 8, 1, 128);
        }
        if n_in >= 2048 && n_blocks >= 8 {
            (lp.l32, 4, 1, 128)
        } else if n_in >= 1024 && n_blocks >= 4 {
            (lp.l16, 8, 1, 128)
        } else {
            (lp.l8, 16, 1, 128)
        }
    }

    fn select_gate_up(
        &self,
        ty: GgmlType,
        n_in: usize,
        n_out: usize,
        rows: usize,
        aligned16: bool,
        no_sg_mma: bool,
    ) -> Option<(usize, usize, usize)> {
        if rows >= 2 && !no_sg_mma {
            let gu_mma = match ty {
                GgmlType::Q4K => Some(self.q4k_gu_mma),
                GgmlType::Q5K => Some(self.q5k_gu_mma),
                GgmlType::Q6K => Some(self.q6k_gu_mma),
                GgmlType::Q8_0 => Some(self.q8_0_gu_mma),
                _ => None,
            };
            if let Some(gp) = gu_mma {
                let (idx, batch_rows) = if rows > 16 {
                    (gp.m32, 32)
                } else if rows > 8 {
                    (gp.m16, 16)
                } else {
                    (gp.m8, 8)
                };
                return Some((idx, 32, batch_rows));
            }
        }
        let lp = match ty {
            GgmlType::Q4K => LanePipes {
                l8: self.q4k_x.gu_l8,
                l16: self.q4k_x.gu_l16,
                l32: self.q4k_x.gu_l32,
                batch: self.q4k_x.gu_batch,
            },
            GgmlType::Q5K => LanePipes {
                l8: self.q5k_x.gu_l8,
                l16: self.q5k_x.gu_l16,
                l32: self.q5k_x.gu_l32,
                batch: self.q5k_x.gu_batch,
            },
            GgmlType::Q6K => LanePipes {
                l8: self.q6k_x.gu_l8,
                l16: self.q6k_x.gu_l16,
                l32: self.q6k_x.gu_l32,
                batch: self.q6k_x.gu_batch,
            },
            GgmlType::Q8_0 => LanePipes {
                l8: self.q8_0_x.gu_l8,
                l16: self.q8_0_x.gu_l16,
                l32: self.q8_0_x.gu_l32,
                batch: self.q8_0_x.gu_batch,
            },
            GgmlType::BF16 => self.bf16_gu,
            GgmlType::F16 => self.f16_gu,
            GgmlType::F32 if n_in.is_multiple_of(4) && aligned16 => self.f32_gu,
            _ => return None,
        };
        if rows >= 2 {
            return Some((lp.batch, 8, BATCH_ROWS));
        }
        let n_blocks = match ty {
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => n_in / 256,
            GgmlType::Q8_0 => n_in / 32,
            GgmlType::BF16 | GgmlType::F16 => n_in / 8,
            GgmlType::F32 => n_in / 4,
            _ => 1,
        };
        if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) && n_out >= 1024 {
            return Some((lp.l8, 16, 1));
        }
        if ty == GgmlType::Q8_0 && n_blocks >= 16 && !n_blocks.is_multiple_of(32) && n_blocks.is_multiple_of(16) {
            return Some((lp.l16, 8, 1));
        }
        if n_in >= 2048 && n_blocks >= 8 {
            Some((lp.l32, 4, 1))
        } else if n_in >= 1024 && n_blocks >= 4 {
            Some((lp.l16, 8, 1))
        } else {
            Some((lp.l8, 16, 1))
        }
    }

    fn quant_extra(&self, ty: GgmlType) -> Option<QuantExtraPipes> {
        match ty {
            GgmlType::Q4K => Some(self.q4k_x),
            GgmlType::Q5K => Some(self.q5k_x),
            GgmlType::Q6K => Some(self.q6k_x),
            GgmlType::Q8_0 => Some(self.q8_0_x),
            _ => None,
        }
    }
}

struct MtlLayerBufs {
    attn_norm: MtlBuf,
    qkw: MtlBuf,
    post_attn: MtlBuf,
    ffn_norm: MtlBuf,
    post_ffn: MtlBuf,
    ple_post: Option<MtlBuf>,
}

struct MtlSeq {
    k: Vec<Option<MtlBuf>>,
    v: Vec<Option<MtlBuf>>,
    cap: usize,
    len: usize,
}

struct MtlScratch {
    m_cap: usize,
    x: MtlBuf,
    x_alt: MtlBuf,
    xn: MtlBuf,
    xf: MtlBuf,
    q: MtlBuf,
    k: MtlBuf,
    v: MtlBuf,
    attn: MtlBuf,
    o: MtlBuf,
    f: MtlBuf,
    dg: MtlBuf,
    du: MtlBuf,
    dmid: MtlBuf,
    ple_raw: MtlBuf,
    ple_proj: MtlBuf,
    ple_in: MtlBuf,
    pgt: MtlBuf,
    pg: MtlBuf,
    pj: MtlBuf,
    cos_s: MtlBuf,
    sin_s: MtlBuf,
    cos_g: MtlBuf,
    sin_g: MtlBuf,
    logits: MtlBuf,
    argmax_part: MtlBuf,
    argmax_out: MtlBuf,
}

struct MtlDims {
    n: usize,
    n_layers: usize,
    n_ple: usize,
    max_q: usize,
    max_kv: usize,
    max_ff: usize,
    half_s: usize,
    half_g: usize,
    n_rot_s: usize,
    n_rot_g: usize,
    max_tokens: usize,
    logit_rows: usize,
    attn_part_stride: usize,
}

fn upload_f32_shared(device: &ProtocolObject<dyn MTLDevice>, label: &str, data: &[f32]) -> Result<MtlBuf> {
    let bytes = std::mem::size_of_val(data);
    let buf = alloc_shared(device, bytes, label)?;
    if !data.is_empty() {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — freshly allocated StorageModeShared buffer
        let dst = unsafe { contents_f32_mut(&buf, data.len()) };
        dst.copy_from_slice(data);
    }
    Ok(MtlBuf(buf))
}

fn alloc_f32_shared(device: &ProtocolObject<dyn MTLDevice>, label: &str, floats: usize) -> Result<MtlBuf> {
    let buf = alloc_shared(device, floats.max(4) * 4, label)?;
    Ok(MtlBuf(buf))
}

impl MtlScratch {
    fn allocate(device: &ProtocolObject<dyn MTLDevice>, vocab: usize, dm: &MtlDims, m: usize) -> Result<Self> {
        let n = dm.n;
        let b = |label: &str, floats: usize| alloc_f32_shared(device, label, floats);
        let ple_row = (dm.n_layers * dm.n_ple).max(4);
        Ok(Self {
            m_cap: m,
            x: b("g4m_x", m * n)?,
            x_alt: b("g4m_x_alt", m * n)?,
            xn: b("g4m_xn", m * n)?,
            xf: b("g4m_xf", n)?,
            q: b("g4m_q", m * dm.max_q)?,
            k: b("g4m_k", m * dm.max_kv)?,
            v: b("g4m_v", m * dm.max_kv)?,
            attn: b("g4m_attn", m * dm.max_q)?,
            o: b("g4m_o", m * n)?,
            f: b("g4m_f", m * n)?,
            dg: b("g4m_dg", m * dm.max_ff)?,
            du: b("g4m_du", m * dm.max_ff)?,
            dmid: b("g4m_dmid", m * dm.max_ff)?,
            ple_raw: b("g4m_ple_raw", m * ple_row)?,
            ple_proj: b("g4m_ple_proj", m * ple_row)?,
            ple_in: b("g4m_ple_in", m * ple_row)?,
            pgt: b("g4m_pgt", m * dm.n_ple.max(4))?,
            pg: b("g4m_pg", m * dm.n_ple.max(4))?,
            pj: b("g4m_pj", m * n)?,
            cos_s: b("g4m_cos_s", m * dm.half_s)?,
            sin_s: b("g4m_sin_s", m * dm.half_s)?,
            cos_g: b("g4m_cos_g", m * dm.half_g)?,
            sin_g: b("g4m_sin_g", m * dm.half_g)?,
            logits: b("g4m_logits", dm.logit_rows * vocab)?,
            argmax_part: b("g4m_argmax_part", m * SAMPLE_MAX_PARTS * 2)?,
            argmax_out: b("g4m_argmax_out", (m * 2).max(4))?,
        })
    }
}

fn supported_type(ty: GgmlType, n_in: usize, off: u64) -> bool {
    if !off.is_multiple_of(4) {
        return false;
    }
    match ty {
        GgmlType::Q4K | GgmlType::Q5K => n_in.is_multiple_of(256) && off.is_multiple_of(16),
        GgmlType::Q6K => n_in.is_multiple_of(256),
        GgmlType::Q8_0 => n_in.is_multiple_of(32),
        GgmlType::BF16 | GgmlType::F16 => n_in.is_multiple_of(4),
        GgmlType::F32 => n_in > 0,
        _ => false,
    }
}

fn extract_weight(gw: &GpuWeightBuffer, w: &InkWRef) -> Option<MtlWeight> {
    if gw.scale != 1.0 || gw.chunks.is_empty() {
        return None;
    }
    let mut chunks = Vec::with_capacity(gw.chunks.len());
    for c in &gw.chunks {
        if !supported_type(gw.ty, w.n_in, c.buf.off) {
            return None;
        }
        let raw = raw_buffer(&c.buf.buf)?;
        let bind_off = (c.buf.off & !255u64) as usize;
        let rem_off = (c.buf.off - bind_off as u64) as u32;
        chunks.push(MtlWeightChunk { buf: MtlBuf(raw), bind_off, rem_off, rows: c.rows });
    }
    Some(MtlWeight { ty: gw.ty, n_in: w.n_in, chunks })
}

struct MtlPleDesc {
    inp_gate_name: String,
    proj_name: String,
}

struct MtlLayerDesc {
    wq_name: String,
    wk_name: String,
    wv_name: Option<String>,
    wo_name: String,
    gate_name: String,
    up_name: String,
    down_name: String,
    ple: Option<MtlPleDesc>,
    out_scale: f32,
    hd: usize,
    n_head: usize,
    n_kv: usize,
    swa: bool,
    has_kv: bool,
    kv_src: usize,
    n_rot: usize,
    ff: usize,
}

struct MtlDesc {
    layers: Vec<MtlLayerDesc>,
    lm_head_name: String,
    ple_model_proj_name: Option<String>,
    eps: f32,
    window: usize,
    #[allow(dead_code)]
    rope_base: f64,
    #[allow(dead_code)]
    rope_base_swa: f64,
    #[allow(dead_code)]
    rope_freqs: Option<Vec<f32>>,
    vocab: usize,
    vocab_unpadded: usize,
    logit_scale: f32,
    final_softcap: f32,
}

impl MtlDesc {
    fn from_gemma4(d: &Gemma4Desc) -> Self {
        Self {
            layers: d
                .layers
                .iter()
                .map(|l| MtlLayerDesc {
                    wq_name: l.wq.name.clone(),
                    wk_name: l.wk.name.clone(),
                    wv_name: l.wv.as_ref().map(|w| w.name.clone()),
                    wo_name: l.wo.name.clone(),
                    gate_name: l.gate.name.clone(),
                    up_name: l.up.name.clone(),
                    down_name: l.down.name.clone(),
                    ple: l
                        .ple
                        .as_ref()
                        .map(|p| MtlPleDesc { inp_gate_name: p.inp_gate.name.clone(), proj_name: p.proj.name.clone() }),
                    out_scale: l.out_scale,
                    hd: l.hd,
                    n_head: l.n_head,
                    n_kv: l.n_kv,
                    swa: l.swa,
                    has_kv: l.has_kv,
                    kv_src: l.kv_src,
                    n_rot: l.n_rot,
                    ff: l.ff,
                })
                .collect(),
            lm_head_name: d.lm_head.name.clone(),
            ple_model_proj_name: d.ple_model_proj.as_ref().map(|w| w.name.clone()),
            eps: d.eps,
            window: d.window,
            rope_base: d.rope_base,
            rope_base_swa: d.rope_base_swa,
            rope_freqs: d.rope_freqs.clone(),
            vocab: d.vocab,
            vocab_unpadded: d.vocab_unpadded,
            logit_scale: d.logit_scale,
            final_softcap: d.final_softcap,
        }
    }
}

/// Native Metal `ConcurrentEncoder` Gemma 4 executor (macOS Apple Silicon).
pub(crate) struct MetalGemma4 {
    device: MtlDevice,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipes: MtlPipes,
    desc: MtlDesc,
    dims: MtlDims,
    weights: HashMap<String, MtlWeight>,
    layers: Vec<MtlLayerBufs>,
    out_norm: MtlBuf,
    ple_norm: MtlBuf,
    dummy: MtlBuf,
    dummy_rw: MtlBuf,
    attn_part: MtlBuf,
    attn_part_rows: usize,
    sample_part: Option<MtlBuf>,
    sample_out: Option<MtlBuf>,
    sample_rows: usize,
    inv_freq_s: Vec<f64>,
    inv_freq_g: Vec<f64>,
    prep_overridden: Vec<bool>,
    s: MtlScratch,
    seqs: HashMap<SeqId, MtlSeq>,
    chunk_cap: usize,
    sample_req: Option<SampleReq>,
    sample_out_cand: Option<SampleCandidates>,
    logits_unscaled: bool,
    no_addrms_fuse: bool,
    no_metal_batch: bool,
    no_sg_mma: bool,
}

impl MetalGemma4 {
    /// Attempt to build the native Metal fast path. Returns `None` (falling back to `wgpu`) when
    /// disabled via `TLLM_G4_NO_METAL_CONCURRENT=1`, on non-Metal backends, when any weight lacks a
    /// retained `MTLBuffer`, or on unsupported quant formats/alignments.
    pub(crate) fn new(desc: &Gemma4Desc, accel: &WgpuAccel, chunk_cap: usize) -> Option<Self> {
        if std::env::var("TLLM_G4_NO_METAL_CONCURRENT").is_ok_and(|v| v == "1") {
            return None;
        }
        let raw_dev = raw_device(&accel.device)?;
        let queue = match new_command_queue(&raw_dev) {
            Ok(q) => q,
            Err(err) => {
                tracing::warn!(%err, "Gemma4 Metal ConcurrentEncoder disabled: command queue failed");
                return None;
            }
        };
        let pipes = match MtlPipes::compile(&raw_dev) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(%err, "Gemma4 Metal ConcurrentEncoder disabled: MSL compile failed");
                return None;
            }
        };

        let mut weights = HashMap::new();
        let mut grab = |w: &InkWRef| -> bool {
            if weights.contains_key(&w.name) {
                return true;
            }
            let Some(gw) = accel.weights.get(&w.name) else {
                return false;
            };
            let Some(mw) = extract_weight(gw, w) else {
                let first = gw.chunks.first();
                tracing::info!(
                    tensor = %w.name,
                    ty = ?gw.ty,
                    scale = gw.scale,
                    n_chunks = gw.chunks.len(),
                    n_in = w.n_in,
                    off = first.map_or(0, |c| c.buf.off),
                    has_raw = first.is_some_and(|c| raw_buffer(&c.buf.buf).is_some()),
                    "Gemma4 Metal ConcurrentEncoder disabled: weight unavailable or unsupported alignment/type"
                );
                return false;
            };
            weights.insert(w.name.clone(), mw);
            true
        };

        if !grab(&desc.lm_head) {
            return None;
        }
        if let Some(mp) = &desc.ple_model_proj {
            if !grab(mp) {
                return None;
            }
        }
        let (mut max_q, mut max_kv, mut max_ff, mut max_hd, mut max_nh) = (1usize, 1usize, 1usize, 1usize, 1usize);
        let (mut rot_s, mut rot_g) = (0usize, 0usize);
        for l in &desc.layers {
            if l.hd > G4_MAX_HD || !l.hd.is_multiple_of(8) {
                return None;
            }
            if !grab(&l.wq) || !grab(&l.wo) || !grab(&l.gate) || !grab(&l.up) || !grab(&l.down) {
                return None;
            }
            if l.has_kv {
                if !grab(&l.wk) {
                    return None;
                }
                if let Some(wv) = &l.wv {
                    if !grab(wv) {
                        return None;
                    }
                }
            }
            if let Some(p) = &l.ple {
                if !grab(&p.inp_gate) || !grab(&p.proj) {
                    return None;
                }
            }
            let rot = if l.swa { &mut rot_s } else { &mut rot_g };
            *rot = l.n_rot;
            max_q = max_q.max(l.n_head * l.hd);
            max_hd = max_hd.max(l.hd);
            max_nh = max_nh.max(l.n_head);
            max_ff = max_ff.max(l.ff);
            if l.has_kv {
                max_kv = max_kv.max(l.n_kv * l.hd);
            }
        }

        let lim = accel.max_single_buf as usize;
        let max_tokens = desc.max_context.max(512).min(lim / (max_kv * 4)).max(1);
        let logit_rows = MAX_LOGIT_ROWS.min((lim / (desc.vocab * 4)).max(1));
        let attn_part_stride = max_nh * MAX_SPLITS * (max_hd + 2);
        let dims = MtlDims {
            n: desc.hidden,
            n_layers: desc.layers.len(),
            n_ple: desc.n_ple,
            max_q,
            max_kv,
            max_ff,
            half_s: (rot_s / 2).max(1),
            half_g: (rot_g / 2).max(1),
            n_rot_s: rot_s,
            n_rot_g: rot_g,
            max_tokens,
            logit_rows,
            attn_part_stride,
        };

        let layers: Result<Vec<MtlLayerBufs>> = desc
            .layers
            .iter()
            .map(|l| {
                Ok(MtlLayerBufs {
                    attn_norm: upload_f32_shared(&raw_dev, "g4m_attn_norm", &l.attn_norm)?,
                    qkw: upload_f32_shared(&raw_dev, "g4m_qkw", &l.qk_norm)?,
                    post_attn: upload_f32_shared(&raw_dev, "g4m_post_attn", &l.post_attn_norm)?,
                    ffn_norm: upload_f32_shared(&raw_dev, "g4m_ffn_norm", &l.ffn_norm)?,
                    post_ffn: upload_f32_shared(&raw_dev, "g4m_post_ffn", &l.post_ffn_norm)?,
                    ple_post: match &l.ple {
                        Some(p) => Some(upload_f32_shared(&raw_dev, "g4m_ple_post", &p.post_norm)?),
                        None => None,
                    },
                })
            })
            .collect();
        let layers = layers.ok()?;
        let out_norm = upload_f32_shared(&raw_dev, "g4m_out_norm", &desc.output_norm).ok()?;
        let ple_norm = upload_f32_shared(&raw_dev, "g4m_ple_norm", &desc.ple_proj_norm).ok()?;
        let dummy = upload_f32_shared(&raw_dev, "g4m_dummy", &[0.0; 4]).ok()?;
        let dummy_rw = alloc_f32_shared(&raw_dev, "g4m_dummy_rw", 4).ok()?;
        let attn_part = alloc_f32_shared(&raw_dev, "g4m_attn_part", attn_part_stride).ok()?;
        let s = MtlScratch::allocate(&raw_dev, desc.vocab, &dims, 1).ok()?;

        tracing::info!(
            layers = desc.layers.len(),
            weights = weights.len(),
            "Gemma4 native Metal ConcurrentEncoder fast path enabled"
        );
        if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
            eprintln!("[gemma4] native Metal ConcurrentEncoder enabled ({} weights)", weights.len());
        }

        let make_inv_freq = |n_rot: usize, base: f64, freqs: Option<&[f32]>| -> Vec<f64> {
            let n_rot = n_rot.max(2);
            let half = n_rot / 2;
            (0..half)
                .map(|k| {
                    let mut inv = 1.0 / base.powf((2 * k) as f64 / n_rot as f64);
                    if let Some(&f) = freqs.and_then(|ff| ff.get(k)) {
                        if f != 0.0 {
                            inv /= f as f64;
                        }
                    }
                    inv
                })
                .collect()
        };
        let inv_freq_s = make_inv_freq(dims.n_rot_s, desc.rope_base_swa, None);
        let inv_freq_g = make_inv_freq(dims.n_rot_g, desc.rope_base, desc.rope_freqs.as_deref());

        Some(Self {
            device: MtlDevice(raw_dev),
            queue,
            pipes,
            desc: MtlDesc::from_gemma4(desc),
            dims,
            weights,
            layers,
            out_norm,
            ple_norm,
            dummy,
            dummy_rw,
            attn_part,
            attn_part_rows: 1,
            sample_part: None,
            sample_out: None,
            sample_rows: 0,
            inv_freq_s,
            inv_freq_g,
            prep_overridden: Vec::with_capacity(MAX_LOGIT_ROWS),
            s,
            seqs: HashMap::new(),
            chunk_cap,
            sample_req: None,
            sample_out_cand: None,
            logits_unscaled: false,
            no_addrms_fuse: std::env::var_os("TLLM_G4_NO_ADDRMS_FUSE").is_some(),
            no_metal_batch: std::env::var("TLLM_G4_NO_METAL_BATCH").is_ok_and(|v| v == "1"),
            no_sg_mma: std::env::var("TLLM_G4_NO_SG_MMA").is_ok_and(|v| v == "1"),
        })
    }

    pub(crate) fn can_sample(&self) -> bool {
        self.desc.vocab_unpadded > 0
    }

    pub(crate) fn set_sample_request(&mut self, req: Option<SampleReq>) {
        self.sample_req = req;
        self.sample_out_cand = None;
    }

    pub(crate) fn take_sample_result(&mut self) -> Option<SampleCandidates> {
        self.sample_req = None;
        self.sample_out_cand.take()
    }

    pub(crate) fn read_logits_row(&self) -> Result<Vec<f32>> {
        self.read_logits_row_at(0)
    }

    pub(crate) fn read_logits_row_at(&self, row: usize) -> Result<Vec<f32>> {
        if row >= self.dims.logit_rows {
            bail!("logits row {row} >= logit_rows {}", self.dims.logit_rows);
        }
        let vocab = self.desc.vocab;
        let vu = self.desc.vocab_unpadded;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — previous command buffer completed synchronously
        let slice = unsafe { contents_f32(self.s.logits.raw(), (row + 1) * vocab) };
        let mut out = slice[row * vocab..row * vocab + vu].to_vec();
        if self.logits_unscaled {
            let scale = self.desc.logit_scale;
            let cap = self.desc.final_softcap;
            for v in &mut out {
                let mut x = *v * scale;
                if cap > 0.0 {
                    x = cap * (x / cap).clamp(-15.0, 15.0).tanh();
                }
                *v = x;
            }
        }
        Ok(out)
    }

    fn ensure_attn_part(&mut self, rows: usize) -> Result<()> {
        if self.attn_part_rows >= rows {
            return Ok(());
        }
        let new_rows = rows.next_power_of_two().min(self.dims.logit_rows.max(rows));
        self.attn_part = alloc_f32_shared(&self.device.0, "g4m_attn_part", new_rows * self.dims.attn_part_stride)?;
        self.attn_part_rows = new_rows;
        Ok(())
    }

    fn ensure_sample_bufs(&mut self, rows: usize) -> Result<()> {
        if self.sample_rows >= rows && self.sample_part.is_some() && self.sample_out.is_some() {
            return Ok(());
        }
        let n_parts = self.desc.vocab_unpadded.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
        let new_rows = rows.next_power_of_two().min(MAX_LOGIT_ROWS).max(rows);
        self.sample_part =
            Some(alloc_f32_shared(&self.device.0, "g4m_sample_part", new_rows * n_parts * SAMPLE_STRIDE)?);
        self.sample_out = Some(alloc_f32_shared(&self.device.0, "g4m_sample_out", new_rows * SAMPLE_STRIDE)?);
        self.sample_rows = new_rows;
        Ok(())
    }

    /// Zero-allocation host preparation: dequantize token embeddings and PLE token rows directly
    /// from the GGUF mmap into `StorageModeShared` Metal buffers and fill RoPE tables from
    /// precomputed inverse frequencies (no per-token `Vec` allocations or `powf` calls).
    fn prepare_inputs(
        &mut self,
        inner: &CpuGgufBackend,
        tokens: &[u32],
        start_pos: usize,
        positions: Option<&[usize]>,
        overrides: &[(usize, Arc<Vec<f32>>)],
    ) -> Result<()> {
        let m = tokens.len();
        let h = self.dims.n;
        let vocab = self.desc.vocab;
        let emb_t = inner.gguf.tensor("token_embd.weight")?;
        let emb_bytes = inner.gguf.tensor_bytes(emb_t)?;
        let emb_rb = emb_t.ty.bytes_for(h as u64);
        let sc = (h as f32).sqrt();

        self.prep_overridden.clear();
        if !overrides.is_empty() {
            self.prep_overridden.resize(m, false);
        }

        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — previous command buffer completed synchronously
        unsafe {
            let x_dst = contents_f32_mut(self.s.x.raw(), m * h);
            for (ti, &tok) in tokens.iter().enumerate() {
                if tok as usize >= vocab {
                    bail!("token {tok} >= vocab {vocab}");
                }
                let src = &emb_bytes[tok as usize * emb_rb..(tok as usize + 1) * emb_rb];
                let row = &mut x_dst[ti * h..(ti + 1) * h];
                tllm_core::ops::dequant_gguf_row(emb_t.ty, src, row)?;
                for v in row.iter_mut() {
                    *v *= sc;
                }
            }
            for (off, flat) in overrides {
                for s in 0..flat.len() / h.max(1) {
                    if off + s < m {
                        x_dst[(off + s) * h..(off + s + 1) * h].copy_from_slice(&flat[s * h..(s + 1) * h]);
                        self.prep_overridden[off + s] = true;
                    }
                }
            }

            let n_ple = self.dims.n_ple;
            if n_ple > 0 {
                let ple_t = inner.gguf.tensor("per_layer_token_embd.weight")?;
                let ple_bytes = inner.gguf.tensor_bytes(ple_t)?;
                let ple_row = n_ple * self.dims.n_layers;
                let ple_rb = ple_t.ty.bytes_for(ple_row as u64);
                let tok_scale = (n_ple as f32).sqrt() / std::f32::consts::SQRT_2;
                let ple_dst = contents_f32_mut(self.s.ple_raw.raw(), m * ple_row);
                for (ti, &tok) in tokens.iter().enumerate() {
                    let id = if self.prep_overridden.get(ti).copied().unwrap_or(false) { 0 } else { tok as usize };
                    let src = &ple_bytes[id * ple_rb..(id + 1) * ple_rb];
                    let row = &mut ple_dst[ti * ple_row..(ti + 1) * ple_row];
                    tllm_core::ops::dequant_gguf_row(ple_t.ty, src, row)?;
                    for v in row.iter_mut() {
                        *v *= tok_scale;
                    }
                }
            }

            let hs = self.dims.half_s;
            let hg = self.dims.half_g;
            let cs_dst = contents_f32_mut(self.s.cos_s.raw(), m * hs);
            let ss_dst = contents_f32_mut(self.s.sin_s.raw(), m * hs);
            let cg_dst = contents_f32_mut(self.s.cos_g.raw(), m * hg);
            let sg_dst = contents_f32_mut(self.s.sin_g.raw(), m * hg);
            for ti in 0..m {
                let pos = positions.map_or(start_pos + ti, |p| p[ti]) as f64;
                for (k, &inv) in self.inv_freq_s.iter().enumerate() {
                    let (sn, cs) = (pos * inv).sin_cos();
                    cs_dst[ti * hs + k] = cs as f32;
                    ss_dst[ti * hs + k] = sn as f32;
                }
                for (k, &inv) in self.inv_freq_g.iter().enumerate() {
                    let (sn, cs) = (pos * inv).sin_cos();
                    cg_dst[ti * hg + k] = cs as f32;
                    sg_dst[ti * hg + k] = sn as f32;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    pub(crate) fn truncate_seq(&mut self, seq: SeqId, new_len: usize) {
        if let Some(gs) = self.seqs.get_mut(&seq) {
            gs.len = gs.len.min(new_len);
        }
    }

    fn ensure_scratch(&mut self, m: usize) -> Result<()> {
        if self.s.m_cap >= m {
            return Ok(());
        }
        let new_m = m.next_power_of_two().min(self.chunk_cap.max(m));
        self.s = MtlScratch::allocate(&self.device.0, self.desc.vocab, &self.dims, new_m)?;
        Ok(())
    }

    fn ensure_seq(&mut self, seq: SeqId, need: usize) -> Result<()> {
        if need > self.dims.max_tokens {
            bail!("context {need} exceeds the Metal KV buffer limit ({} tokens)", self.dims.max_tokens);
        }
        let n_layers = self.desc.layers.len();
        let gs = self.seqs.entry(seq).or_insert_with(|| MtlSeq {
            k: (0..n_layers).map(|_| None).collect(),
            v: (0..n_layers).map(|_| None).collect(),
            cap: 0,
            len: 0,
        });
        if need <= gs.cap {
            return Ok(());
        }
        let new_cap = need.max(gs.cap * 2).max(1024).min(self.dims.max_tokens).max(need);
        let mut old_keep: Vec<MtlBuf> = Vec::new();
        let mut ce = if gs.len > 0 { Some(ConcurrentEncoder::begin(&self.queue, Some("g4m_kv_grow"))?) } else { None };
        for (il, l) in self.desc.layers.iter().enumerate() {
            if !l.has_kv {
                continue;
            }
            let kvd = l.n_kv * l.hd;
            for (slot, label) in [(&mut gs.k[il], "g4m_kc"), (&mut gs.v[il], "g4m_vc")] {
                let nb = alloc_f32_shared(&self.device.0, label, new_cap * kvd)?;
                if let (Some(old), Some(enc)) = (slot.as_ref(), ce.as_mut()) {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — old stays alive in old_keep until wait completes
                    unsafe {
                        enc.blit_copy(old.raw(), 0, nb.raw(), 0, gs.len * kvd * 4)?;
                    }
                }
                if let Some(old) = slot.replace(nb) {
                    old_keep.push(old);
                }
            }
        }
        if let Some(enc) = ce {
            enc.end_commit_and_wait()?;
        }
        drop(old_keep);
        gs.cap = new_cap;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tokens(
        &mut self,
        inner: &mut CpuGgufBackend,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_logits: bool,
        overrides: &[(usize, Arc<Vec<f32>>)],
    ) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        let per_token = all_logits && need_logits && tokens.len() > 1;
        let cap = if per_token { self.chunk_cap.min(self.dims.logit_rows) } else { self.chunk_cap };
        let n_dim = self.dims.n;
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let n = (tokens.len() - off).min(cap);
            let is_last = off + n == tokens.len();
            let mut ov: Vec<(usize, Arc<Vec<f32>>)> = Vec::new();
            for (o, flat) in overrides {
                let rows = flat.len() / n_dim.max(1);
                for r in 0..rows {
                    let at = o + r;
                    if at >= off && at < off + n {
                        ov.push((at - off, Arc::new(flat[r * n_dim..(r + 1) * n_dim].to_vec())));
                    }
                }
            }
            let rows = self.run_chunk(
                inner,
                seq,
                &tokens[off..off + n],
                start_pos + off,
                need_logits && (per_token || is_last),
                per_token,
                &ov,
            )?;
            out.extend(rows);
            off += n;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &mut self,
        inner: &mut CpuGgufBackend,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_rows: bool,
        overrides: &[(usize, Arc<Vec<f32>>)],
    ) -> Result<Vec<Vec<f32>>> {
        let m = tokens.len();
        let sample_req = if need_logits && !all_rows && m == 1 { self.sample_req.take() } else { None };
        let t_start = std::time::Instant::now();
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        self.ensure_scratch(m)?;
        self.ensure_seq(seq, start_pos + m)?;
        {
            let gs = self.seqs.get_mut(&seq).unwrap();
            if gs.len < start_pos {
                bail!("Gemma4 Metal state is at {} but the batch starts at {start_pos}", gs.len);
            }
            gs.len = start_pos;
        }
        self.prepare_inputs(inner, tokens, start_pos, None, overrides)?;
        let vu = self.desc.vocab_unpadded;
        let greedy_gpu = sample_req.as_ref().is_some_and(|r| r.k == 1 && !r.sums && !r.gumbel);
        let sample_gpu = sample_req.is_some() && !greedy_gpu && vu.div_ceil(SAMPLE_CHUNK) <= SAMPLE_MAX_PARTS;
        if sample_gpu {
            self.ensure_sample_bufs(1)?;
        }
        drop(book);
        let t_prep = t_start.elapsed();

        let desc = &self.desc;
        let vocab = desc.vocab;
        let n_rows = if !need_logits {
            0
        } else if all_rows {
            m
        } else {
            1
        };
        let need_ss = n_rows > 0 && ((desc.logit_scale - 1.0).abs() > f32::EPSILON || desc.final_softcap > 0.0);
        // Both `argmax_part` and `sample_part` apply scale/softcap in registers on the fly, avoiding
        // a 262k-element read+write pass + barrier on decode steps.
        let fold_ss_in_sample = (greedy_gpu || sample_gpu) && need_ss;
        self.logits_unscaled = fold_ss_in_sample;
        let gs = self.seqs.remove(&seq).unwrap();

        let encode_res = pooled(|| -> Result<usize> {
            let _rec = crate::profile::scope(crate::profile::Bucket::Record);
            let mut ce = ConcurrentEncoder::begin(&self.queue, Some("g4m_forward"))?;
            self.encode_graph(&mut ce, &gs, m, start_pos, n_rows)?;
            if !fold_ss_in_sample && need_ss {
                ce.barrier();
                let len = n_rows * vocab;
                let prm =
                    ScaleSoftcapMslParams { len: len as u32, scale: desc.logit_scale, cap: desc.final_softcap, _p: 0 };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.scale_softcap),
                        &[(self.s.logits.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 1)),
                        (len.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    )?;
                }
            }
            if greedy_gpu {
                ce.barrier();
                let n_parts = vu.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
                let prm = ArgmaxMslParams {
                    vocab: vu as u32,
                    n_parts: n_parts as u32,
                    scale: desc.logit_scale,
                    cap: desc.final_softcap,
                    stride: vocab as u32,
                    _p: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.argmax_part),
                        &[(self.s.logits.raw(), 0), (self.s.argmax_part.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (n_parts, 1, 1),
                        (256, 1, 1),
                    )?;
                    ce.barrier();
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.argmax_final),
                        &[(self.s.argmax_part.raw(), 0), (self.s.argmax_out.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (1, 1, 1),
                        (256, 1, 1),
                    )?;
                }
            } else if let (true, Some(req), Some(sp), Some(so)) =
                (sample_gpu, sample_req.as_ref(), self.sample_part.as_ref(), self.sample_out.as_ref())
            {
                ce.barrier();
                let n_parts = vu.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
                let mut rows = [SampleRowMslParam::zeroed(); MAX_LOGIT_ROWS];
                rows[0] = SampleRowMslParam {
                    k: req.k.clamp(1, SAMPLE_K) as u32,
                    inv_t: req.inv_t,
                    seed_lo: req.seed as u32,
                    seed_hi: (req.seed >> 32) as u32,
                    flags: if req.sums { FLAG_SUMS } else { 0 } | if req.gumbel { FLAG_GUMBEL } else { 0 },
                    _p: 0,
                };
                let prm = SampleBatchMslParams {
                    vocab: vu as u32,
                    stride: vocab as u32,
                    n_parts: n_parts as u32,
                    n_rows: 1,
                    scale: if fold_ss_in_sample { desc.logit_scale } else { 1.0 },
                    cap: if fold_ss_in_sample { desc.final_softcap } else { 0.0 },
                    _p0: 0,
                    _p1: 0,
                    rows,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.sample_part),
                        &[(self.s.logits.raw(), 0), (sp.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (n_parts, 1, 1),
                        (256, 1, 1),
                    )?;
                    ce.barrier();
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.sample_final),
                        &[(sp.raw(), 0), (so.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (1, 1, 1),
                        (256, 1, 1),
                    )?;
                }
            }
            let stats = ce.stats();
            crate::profile::note_dispatches(stats.dispatches);
            let t_rec = t_start.elapsed();
            ce.end_commit_and_wait()?;
            if std::env::var_os("TLLM_G4_TIMING").is_some() {
                eprintln!(
                    "[g4m] m={m} disp={} bar={} prep {:.2}ms rec {:.2}ms done {:.2}ms",
                    stats.dispatches,
                    stats.barriers,
                    t_prep.as_secs_f64() * 1e3,
                    t_rec.as_secs_f64() * 1e3,
                    t_start.elapsed().as_secs_f64() * 1e3
                );
            }
            Ok(stats.dispatches)
        });

        let mut gs = gs;
        if let Err(e) = encode_res {
            self.seqs.insert(seq, gs);
            return Err(e);
        }
        gs.len = start_pos + m;
        self.seqs.insert(seq, gs);

        if let Some(req) = sample_req {
            if greedy_gpu {
                // Direct unified-memory readback of the 8-byte argmax result (no full-row scan, no wgpu poll/map).
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
                let words = unsafe { contents_f32(self.s.argmax_out.raw(), 2) };
                let best_val = words[0];
                let best_id = words[1].to_bits();
                self.sample_out_cand = Some(SampleCandidates {
                    vocab: vu as u32,
                    max: best_val,
                    sum_exp_t: 0.0,
                    sum_exp_1: 0.0,
                    gumbel_token: 0,
                    gumbel_logit: 0.0,
                    ids: vec![best_id],
                    logits: vec![best_val],
                });
            } else if let (true, Some(so)) = (sample_gpu, self.sample_out.as_ref()) {
                // Direct unified-memory readback of the 544-byte GPU sample record (no 262k CPU scan!).
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
                let fwords = unsafe { contents_f32(so.raw(), SAMPLE_STRIDE) };
                let uwords: &[u32] = bytemuck::cast_slice(fwords);
                self.sample_out_cand = Some(parse_record(uwords, vu));
            } else {
                // CPU fallback only if vocab > SAMPLE_MAX_PARTS * SAMPLE_CHUNK (524,288).
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
                let row = unsafe { contents_f32(self.s.logits.raw(), vu) };
                self.sample_out_cand = Some(sample_candidates_cpu(row, &req));
            }
            return Ok(vec![]);
        }

        if n_rows == 0 {
            return Ok(vec![]);
        }
        // Zero-copy unified-memory readback of logits directly from `self.s.logits`!
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
        let raw = unsafe { contents_f32(self.s.logits.raw(), n_rows * vocab) };
        Ok(raw.chunks_exact(vocab).map(|c| c[..vu].to_vec()).collect())
    }

    /// Multi-user batched single-token decode: shares each weight read across up to `BATCH_ROWS = 8`
    /// users (`1x` for `B <= 8`, `ceil(B / 8)` for `B > 8`) inside ONE `ConcurrentEncoder`, issuing
    /// per-sequence `g4_qkv` / `g4_attn_split` / `g4_attn_combine` concurrently with zero barriers
    /// between users.
    ///
    /// Returns `Ok(None)` without mutating state when disabled (`TLLM_G4_NO_METAL_BATCH=1`), when
    /// `items.len() < 2` or `> logit_rows`, on duplicate `SeqId`s, or when any sequence is missing
    /// or needs KV cache growth.
    pub(crate) fn forward_decode_batch(
        &mut self,
        inner: &mut CpuGgufBackend,
        items: &[(SeqId, u32, usize, Option<SampleReq>)],
    ) -> Result<Option<Vec<BatchOut>>> {
        let b_len = items.len();
        if b_len < 2 || b_len > self.dims.logit_rows || self.no_metal_batch {
            return Ok(None);
        }
        for (i, &(seq, _tok, pos, _req)) in items.iter().enumerate() {
            if pos + 1 > self.dims.max_tokens {
                return Ok(None);
            }
            let Some(gs) = self.seqs.get(&seq) else {
                return Ok(None);
            };
            if gs.cap < pos + 1 || gs.len < pos {
                return Ok(None);
            }
            if items[..i].iter().any(|&(prev, _, _, _)| prev == seq) {
                return Ok(None);
            }
        }
        self.sample_req = None;
        self.sample_out_cand = None;

        let t_start = std::time::Instant::now();
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        let mut tokens_arr = [0u32; MAX_LOGIT_ROWS];
        let mut pos_arr = [0usize; MAX_LOGIT_ROWS];
        for (i, &(_, tok, pos, _)) in items.iter().enumerate() {
            tokens_arr[i] = tok;
            pos_arr[i] = pos;
        }
        let tokens = &tokens_arr[..b_len];
        let positions = &pos_arr[..b_len];
        self.ensure_scratch(b_len)?;

        let need_part = positions.iter().any(|&pos| {
            let len = pos + 1;
            self.desc.layers.iter().any(|l| {
                let w = if l.swa { self.desc.window } else { 0 };
                let k_start = if w > 0 { len.saturating_sub(w) } else { 0 };
                len - k_start > SPLIT_MIN_LEN
            })
        });
        if need_part {
            self.ensure_attn_part(b_len)?;
        }
        self.prepare_inputs(inner, tokens, 0, Some(positions), &[])?;

        let is_greedy_gpu =
            |r: &Option<SampleReq>| r.as_ref().is_some_and(|req| req.k == 1 && !req.sums && !req.gumbel);
        let is_sampled_gpu =
            |r: &Option<SampleReq>| r.as_ref().is_some_and(|req| !(req.k == 1 && !req.sums && !req.gumbel));
        let vocab = self.desc.vocab;
        let vu = self.desc.vocab_unpadded;
        let can_gpu_sample = vu.div_ceil(SAMPLE_CHUNK) <= SAMPLE_MAX_PARTS;
        let any_sampled = can_gpu_sample && items.iter().any(|(_, _, _, r)| is_sampled_gpu(r));
        let all_greedy = !any_sampled && items.iter().all(|(_, _, _, r)| is_greedy_gpu(r));
        let any_greedy = items.iter().any(|(_, _, _, r)| is_greedy_gpu(r));
        let any_full = items.iter().any(|(_, _, _, r)| r.is_none() || (!can_gpu_sample && is_sampled_gpu(r)));
        if any_sampled {
            self.ensure_sample_bufs(b_len)?;
        }
        drop(book);
        let t_prep = t_start.elapsed();

        let desc = &self.desc;
        let need_ss = (desc.logit_scale - 1.0).abs() > f32::EPSILON || desc.final_softcap > 0.0;
        let apply_ss_buf = any_full && need_ss;
        self.logits_unscaled = !apply_ss_buf && need_ss;

        let mut batch_seqs: Vec<(SeqId, MtlSeq, usize)> = Vec::with_capacity(b_len);
        for &(seq, _tok, pos, _req) in items {
            let mut gs = self.seqs.remove(&seq).unwrap();
            gs.len = pos;
            batch_seqs.push((seq, gs, pos));
        }

        let encode_res = pooled(|| -> Result<usize> {
            let _rec = crate::profile::scope(crate::profile::Bucket::Record);
            let mut ce = ConcurrentEncoder::begin(&self.queue, Some("g4m_decode_batch"))?;
            self.encode_decode_batch(&mut ce, &batch_seqs)?;
            if apply_ss_buf {
                ce.barrier();
                let len = b_len * vocab;
                let prm =
                    ScaleSoftcapMslParams { len: len as u32, scale: desc.logit_scale, cap: desc.final_softcap, _p: 0 };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.scale_softcap),
                        &[(self.s.logits.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 1)),
                        (len.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    )?;
                }
            }
            if any_sampled {
                if let (Some(sp), Some(so)) = (self.sample_part.as_ref(), self.sample_out.as_ref()) {
                    ce.barrier();
                    let n_parts = vu.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
                    let (scale, cap) = if apply_ss_buf { (1.0, 0.0) } else { (desc.logit_scale, desc.final_softcap) };
                    let mut rows = [SampleRowMslParam::zeroed(); MAX_LOGIT_ROWS];
                    for (b, &(_, _, _, req)) in items.iter().enumerate() {
                        if let Some(r) = req {
                            rows[b] = SampleRowMslParam {
                                k: r.k.clamp(1, SAMPLE_K) as u32,
                                inv_t: r.inv_t,
                                seed_lo: r.seed as u32,
                                seed_hi: (r.seed >> 32) as u32,
                                flags: if r.sums { FLAG_SUMS } else { 0 } | if r.gumbel { FLAG_GUMBEL } else { 0 },
                                _p: 0,
                            };
                        } else {
                            rows[b].k = 1;
                        }
                    }
                    let prm = SampleBatchMslParams {
                        vocab: vu as u32,
                        stride: vocab as u32,
                        n_parts: n_parts as u32,
                        n_rows: b_len as u32,
                        scale,
                        cap,
                        _p0: 0,
                        _p1: 0,
                        rows,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.pipes.get(self.pipes.sample_part),
                            &[(self.s.logits.raw(), 0), (sp.raw(), 0)],
                            Some((bytemuck::bytes_of(&prm), 2)),
                            (n_parts, b_len, 1),
                            (256, 1, 1),
                        )?;
                        ce.barrier();
                        ce.dispatch_threadgroups(
                            self.pipes.get(self.pipes.sample_final),
                            &[(sp.raw(), 0), (so.raw(), 0)],
                            Some((bytemuck::bytes_of(&prm), 2)),
                            (b_len, 1, 1),
                            (256, 1, 1),
                        )?;
                    }
                }
            } else if all_greedy || any_greedy {
                ce.barrier();
                let n_parts = vu.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
                let (scale, cap) = if apply_ss_buf { (1.0, 0.0) } else { (desc.logit_scale, desc.final_softcap) };
                let prm = ArgmaxMslParams {
                    vocab: vu as u32,
                    n_parts: n_parts as u32,
                    scale,
                    cap,
                    stride: vocab as u32,
                    _p: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.argmax_part),
                        &[(self.s.logits.raw(), 0), (self.s.argmax_part.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (n_parts, b_len, 1),
                        (256, 1, 1),
                    )?;
                    ce.barrier();
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.argmax_final),
                        &[(self.s.argmax_part.raw(), 0), (self.s.argmax_out.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (b_len, 1, 1),
                        (256, 1, 1),
                    )?;
                }
            }
            let stats = ce.stats();
            crate::profile::note_dispatches(stats.dispatches);
            let t_rec = t_start.elapsed();
            ce.end_commit_and_wait()?;
            if std::env::var_os("TLLM_G4_TIMING").is_some() {
                eprintln!(
                    "[g4m-batch] B={b_len} disp={} bar={} prep {:.2}ms rec {:.2}ms done {:.2}ms",
                    stats.dispatches,
                    stats.barriers,
                    t_prep.as_secs_f64() * 1e3,
                    t_rec.as_secs_f64() * 1e3,
                    t_start.elapsed().as_secs_f64() * 1e3
                );
            }
            Ok(stats.dispatches)
        });

        let ok = encode_res.is_ok();
        for (seq, mut gs, pos) in batch_seqs {
            if ok {
                gs.len = pos + 1;
            }
            self.seqs.insert(seq, gs);
        }
        encode_res?;

        let mut out = Vec::with_capacity(b_len);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
        let argmax_words =
            if !any_sampled && any_greedy { unsafe { contents_f32(self.s.argmax_out.raw(), b_len * 2) } } else { &[] };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
        let sample_words: &[u32] = if let (true, Some(so)) = (any_sampled, self.sample_out.as_ref()) {
            bytemuck::cast_slice(unsafe { contents_f32(so.raw(), b_len * SAMPLE_STRIDE) })
        } else {
            &[]
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
        let logits_all = if any_full { unsafe { contents_f32(self.s.logits.raw(), b_len * vocab) } } else { &[] };
        for (b, &(_, _, _, req)) in items.iter().enumerate() {
            if any_sampled && req.is_some() {
                let rec = &sample_words[b * SAMPLE_STRIDE..(b + 1) * SAMPLE_STRIDE];
                out.push(BatchOut::Candidates(parse_record(rec, vu)));
            } else if !any_sampled && is_greedy_gpu(&req) {
                let best_val = argmax_words[b * 2];
                let best_id = argmax_words[b * 2 + 1].to_bits();
                out.push(BatchOut::Candidates(SampleCandidates {
                    vocab: vu as u32,
                    max: best_val,
                    sum_exp_t: 0.0,
                    sum_exp_1: 0.0,
                    gumbel_token: 0,
                    gumbel_logit: 0.0,
                    ids: vec![best_id],
                    logits: vec![best_val],
                }));
            } else {
                let row = &logits_all[b * vocab..b * vocab + vu];
                if let Some(r) = req {
                    out.push(BatchOut::Candidates(sample_candidates_cpu(row, &r)));
                } else {
                    out.push(BatchOut::Full(row.to_vec()));
                }
            }
        }
        Ok(Some(out))
    }

    fn encode_decode_batch(&self, ce: &mut ConcurrentEncoder, batch_seqs: &[(SeqId, MtlSeq, usize)]) -> Result<()> {
        let b_len = batch_seqs.len();
        let s = &self.s;
        let desc = &self.desc;
        let dm = &self.dims;
        let (n, n_layers, n_ple) = (dm.n, dm.n_layers, dm.n_ple);
        let mut pending_ple_rms_add = false;
        let mut split_info: Vec<usize> = Vec::with_capacity(b_len);

        if n_ple > 0 {
            let mp = desc.ple_model_proj_name.as_deref().context("per-layer model projection")?;
            self.dispatch_matmul(ce, mp, &s.x, &s.ple_proj, b_len, 0)?;
            self.dispatch_rms(ce, &s.x, &self.layers[0].attn_norm, &s.xn, b_len, n, desc.eps)?;
            ce.barrier();
            pending_ple_rms_add = true;
        } else {
            self.dispatch_rms(ce, &s.x, &self.layers[0].attn_norm, &s.xn, b_len, n, desc.eps)?;
            ce.barrier();
        }

        for (il, l) in desc.layers.iter().enumerate() {
            let lb = &self.layers[il];
            // Shared weight reads across all B users (1x for B <= 8, ceil(B / 8) for B > 8).
            self.dispatch_matmul(ce, &l.wq_name, &s.xn, &s.q, b_len, 0)?;
            if l.has_kv {
                self.dispatch_matmul(ce, &l.wk_name, &s.xn, &s.k, b_len, 0)?;
                if let Some(wv_name) = &l.wv_name {
                    self.dispatch_matmul(ce, wv_name, &s.xn, &s.v, b_len, 0)?;
                }
            }
            let v_buf = if l.has_kv && l.wv_name.is_some() { &s.v } else { &s.k };
            if pending_ple_rms_add {
                self.dispatch_rms_add(
                    ce,
                    &s.ple_proj,
                    &self.ple_norm,
                    &s.ple_raw,
                    &s.ple_in,
                    b_len * n_layers,
                    n_ple,
                    desc.eps * n as f32,
                )?;
                pending_ple_rms_add = false;
            }
            ce.barrier();

            let (cos, sin) = if l.swa { (&s.cos_s, &s.sin_s) } else { (&s.cos_g, &s.sin_g) };
            let fuse_qnorm = !l.has_kv && l.n_rot.is_multiple_of(8) && l.hd.is_multiple_of(4);
            if !fuse_qnorm {
                let slots = if l.has_kv { l.n_head + 2 * l.n_kv } else { l.n_head };
                for (b, (_, gs, pos)) in batch_seqs.iter().enumerate() {
                    let kc = gs.k[l.kv_src].as_ref().context("missing K cache")?;
                    let vc = gs.v[l.kv_src].as_ref().context("missing V cache")?;
                    let qkv_prm = QkvMslParams {
                        n_qh: l.n_head as u32,
                        n_kvh: if l.has_kv { l.n_kv as u32 } else { 0 },
                        hd: l.hd as u32,
                        n_rot: l.n_rot as u32,
                        pos: *pos as u32,
                        eps: desc.eps,
                        row_off: b as u32,
                        _p: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.pipes.get(self.pipes.qkv),
                            &[
                                (s.q.raw(), 0),
                                (s.k.raw(), 0),
                                (v_buf.raw(), 0),
                                (lb.qkw.raw(), 0),
                                (cos.raw(), 0),
                                (sin.raw(), 0),
                                (kc.raw(), 0),
                                (vc.raw(), 0),
                            ],
                            Some((bytemuck::bytes_of(&qkv_prm), 8)),
                            (slots, 1, 1),
                            (128, 1, 1),
                        )?;
                    }
                }
                ce.barrier();
            }

            let window = if l.swa { desc.window } else { 0 };
            let (qkw_b, cos_b, sin_b) =
                if fuse_qnorm { (&lb.qkw, cos, sin) } else { (&self.dummy, &self.dummy, &self.dummy) };
            split_info.clear();
            let mut any_split = false;
            for (b, (_, gs, pos)) in batch_seqs.iter().enumerate() {
                let kc = gs.k[l.kv_src].as_ref().context("missing K cache")?;
                let vc = gs.v[l.kv_src].as_ref().context("missing V cache")?;
                let len = *pos + 1;
                let k_start = if window > 0 { len.saturating_sub(window) } else { 0 };
                let span = len - k_start;
                let (n_splits, chunk) = if span <= SPLIT_MIN_LEN {
                    (1, span.max(1))
                } else {
                    let chunk = span.div_ceil(MAX_SPLITS).max(128).next_multiple_of(128);
                    (span.div_ceil(chunk), chunk)
                };
                if n_splits > 1 {
                    any_split = true;
                }
                split_info.push(n_splits);
                let ap = AttnSplitMslParams {
                    n_qh: l.n_head as u32,
                    n_kvh: l.n_kv as u32,
                    hd: l.hd as u32,
                    len: len as u32,
                    k_start: k_start as u32,
                    scale: 1.0,
                    n_splits: n_splits as u32,
                    chunk: chunk as u32,
                    direct: u32::from(n_splits == 1),
                    fuse_qnorm: u32::from(fuse_qnorm),
                    n_rot: l.n_rot as u32,
                    eps: desc.eps,
                    row_off: b as u32,
                    part_off: (b * dm.attn_part_stride) as u32,
                    _p0: 0,
                    _p1: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.attn_split),
                        &[
                            (s.q.raw(), 0),
                            (kc.raw(), 0),
                            (vc.raw(), 0),
                            (s.attn.raw(), 0),
                            (self.attn_part.raw(), 0),
                            (qkw_b.raw(), 0),
                            (cos_b.raw(), 0),
                            (sin_b.raw(), 0),
                        ],
                        Some((bytemuck::bytes_of(&ap), 8)),
                        (l.n_head, n_splits, 1),
                        (128, 1, 1),
                    )?;
                }
            }
            if any_split {
                ce.barrier();
                for (b, &n_splits) in split_info.iter().enumerate() {
                    if n_splits <= 1 {
                        continue;
                    }
                    let cp = AttnCombineMslParams {
                        n_qh: l.n_head as u32,
                        hd: l.hd as u32,
                        n_splits: n_splits as u32,
                        row_off: b as u32,
                        part_off: (b * dm.attn_part_stride) as u32,
                        _p: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.pipes.get(self.pipes.attn_combine),
                            &[(self.attn_part.raw(), 0), (s.attn.raw(), 0)],
                            Some((bytemuck::bytes_of(&cp), 2)),
                            (l.n_head, 1, 1),
                            (128, 1, 1),
                        )?;
                    }
                }
            }
            ce.barrier();

            self.dispatch_matmul(ce, &l.wo_name, &s.attn, &s.o, b_len, 0)?;
            ce.barrier();

            self.dispatch_add_rms(ce, &s.x, &s.o, &lb.post_attn, b_len, 1.0, Some((&lb.ffn_norm, &s.xn)))?;
            ce.barrier();
            if !self.try_dispatch_gate_up_gelu(ce, &l.gate_name, &l.up_name, &s.xn, &s.dmid, b_len)? {
                self.dispatch_matmul(ce, &l.gate_name, &s.xn, &s.dg, b_len, 0)?;
                self.dispatch_matmul(ce, &l.up_name, &s.xn, &s.du, b_len, 0)?;
                ce.barrier();
                let len = b_len * l.ff;
                let ep = ElemMslParams { len: len as u32, _p: 0 };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.gelu_mul),
                        &[(s.dg.raw(), 0), (s.du.raw(), 0), (s.dmid.raw(), 0)],
                        Some((bytemuck::bytes_of(&ep), 3)),
                        (len.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    )?;
                }
            }
            ce.barrier();

            self.dispatch_matmul(ce, &l.down_name, &s.dmid, &s.f, b_len, 0)?;
            ce.barrier();

            let next = Some(match self.layers.get(il + 1) {
                Some(nb) => (&nb.attn_norm, &s.xn),
                None => (&self.out_norm, &s.xn),
            });
            if let (Some(p), Some(post)) = (&l.ple, &lb.ple_post) {
                if self.dispatch_ple_proj(ce, il, p, &s.x, &lb.post_ffn, b_len)? {
                    self.dispatch_add_rms2(ce, &s.x, &lb.post_ffn, post, b_len, l.out_scale, next)?;
                } else {
                    self.dispatch_add_rms(ce, &s.x, &s.f, &lb.post_ffn, b_len, 1.0, None)?;
                    ce.barrier();
                    self.dispatch_matmul(ce, &p.inp_gate_name, &s.x, &s.pgt, b_len, 0)?;
                    ce.barrier();
                    let plen = b_len * n_ple;
                    let gp = PleGateMslParams {
                        n_ple: n_ple as u32,
                        len: plen as u32,
                        row: (n_layers * n_ple) as u32,
                        off: (il * n_ple) as u32,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.pipes.get(self.pipes.ple_gate),
                            &[(s.pgt.raw(), 0), (s.ple_in.raw(), 0), (s.pg.raw(), 0)],
                            Some((bytemuck::bytes_of(&gp), 3)),
                            (plen.div_ceil(256), 1, 1),
                            (256, 1, 1),
                        )?;
                    }
                    ce.barrier();
                    self.dispatch_matmul(ce, &p.proj_name, &s.pg, &s.pj, b_len, 0)?;
                    ce.barrier();
                    self.dispatch_add_rms(ce, &s.x, &s.pj, post, b_len, l.out_scale, next)?;
                }
            } else {
                self.dispatch_add_rms(ce, &s.x, &s.f, &lb.post_ffn, b_len, l.out_scale, next)?;
            }
            ce.barrier();
        }

        let lm = self.weights.get(&desc.lm_head_name).context("Metal LM head missing")?;
        if lm.chunks.len() == 1 {
            self.dispatch_matmul(ce, &desc.lm_head_name, &s.xn, &s.logits, b_len, 0)?;
        } else {
            for ri in 0..b_len {
                self.dispatch_copy(ce, &s.xn, &s.xf, n, ri * n, 0)?;
                ce.barrier();
                self.dispatch_matmul(ce, &desc.lm_head_name, &s.xf, &s.logits, 1, ri * desc.vocab)?;
                ce.barrier();
            }
        }
        Ok(())
    }

    fn dispatch_matmul(
        &self,
        ce: &mut ConcurrentEncoder,
        w_name: &str,
        x: &MtlBuf,
        out: &MtlBuf,
        rows: usize,
        out_off: usize,
    ) -> Result<()> {
        let mw = self.weights.get(w_name).context("Metal weight missing")?;
        if mw.chunks.len() == 1 {
            let c = &mw.chunks[0];
            return self.dispatch_matmul_chunk(ce, mw.ty, c, mw.n_in, c.rows, x, out, rows, out_off);
        }
        // Encode all chunks (e.g. chunked LM head) concurrently inside the same group!
        let mut row_start = 0usize;
        for c in &mw.chunks {
            self.dispatch_matmul_chunk(ce, mw.ty, c, mw.n_in, c.rows, x, out, rows, out_off + row_start)?;
            row_start += c.rows;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_matmul_chunk(
        &self,
        ce: &mut ConcurrentEncoder,
        ty: GgmlType,
        c: &MtlWeightChunk,
        n_in: usize,
        n_out: usize,
        x: &MtlBuf,
        out: &MtlBuf,
        rows: usize,
        out_off: usize,
    ) -> Result<()> {
        let row_bytes = ty.bytes_for(n_in as u64);
        let (pipe_idx, rows_per_tg, batch_rows, tg_size) =
            self.pipes.select_matvec(ty, n_in, n_out, rows, c.rem_off.is_multiple_of(16), self.no_sg_mma);
        let gx = n_out.div_ceil(rows_per_tg);
        let gz = if rows >= 2 { rows.div_ceil(batch_rows) } else { 1 };
        let prm = MatvecMslParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: rows as u32,
            byte_off: c.rem_off,
            out_off: out_off as u32,
            row_bytes: row_bytes as u32,
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(pipe_idx),
                &[(c.buf.raw(), c.bind_off), (x.raw(), 0), (out.raw(), 0)],
                Some((bytemuck::bytes_of(&prm), 3)),
                (gx, 1, gz),
                (tg_size, 1, 1),
            )
        }
    }

    fn try_dispatch_gate_up_gelu(
        &self,
        ce: &mut ConcurrentEncoder,
        g_name: &str,
        u_name: &str,
        x: &MtlBuf,
        out: &MtlBuf,
        rows: usize,
    ) -> Result<bool> {
        let mg = self.weights.get(g_name).context("Metal gate weight missing")?;
        let mu = self.weights.get(u_name).context("Metal up weight missing")?;
        if mg.ty != mu.ty || mg.n_in != mu.n_in || mg.chunks.len() != 1 || mu.chunks.len() != 1 {
            return Ok(false);
        }
        let (cg, cu) = (&mg.chunks[0], &mu.chunks[0]);
        if cg.rows != cu.rows {
            return Ok(false);
        }
        let aligned16 = cg.rem_off.is_multiple_of(16) && cu.rem_off.is_multiple_of(16);
        let Some((pipe_idx, rows_per_tg, batch_rows)) =
            self.pipes.select_gate_up(mg.ty, mg.n_in, cg.rows, rows, aligned16, self.no_sg_mma)
        else {
            return Ok(false);
        };
        let row_bytes = mg.ty.bytes_for(mg.n_in as u64);
        let gx = cg.rows.div_ceil(rows_per_tg);
        let gz = if rows >= 2 { rows.div_ceil(batch_rows) } else { 1 };
        let prm = GateUpMslParams {
            n_in: mg.n_in as u32,
            n_out: cg.rows as u32,
            n_rows: rows as u32,
            byte_off_g: cg.rem_off,
            byte_off_u: cu.rem_off,
            out_off: 0,
            row_bytes: row_bytes as u32,
            _p: 0,
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(pipe_idx),
                &[(cg.buf.raw(), cg.bind_off), (cu.buf.raw(), cu.bind_off), (x.raw(), 0), (out.raw(), 0)],
                Some((bytemuck::bytes_of(&prm), 4)),
                (gx, 1, gz),
                (128, 1, 1),
            )?;
        }
        Ok(true)
    }

    fn can_addrms_weight(&self, w_name: &str) -> bool {
        let Some(mw) = self.weights.get(w_name) else { return false };
        mw.chunks.len() == 1
            && mw.n_in <= ADDRMS_MAX_DIM
            && mw.n_in.is_multiple_of(4)
            && self.pipes.quant_extra(mw.ty).is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_addrms_matmul(
        &self,
        ce: &mut ConcurrentEncoder,
        w_name: &str,
        x_in: &MtlBuf,
        r1: &MtlBuf,
        w1: &MtlBuf,
        r2: Option<(&MtlBuf, &MtlBuf)>,
        w_next: &MtlBuf,
        x_out: &MtlBuf,
        out: &MtlBuf,
        scale: f32,
        write_x: bool,
    ) -> Result<()> {
        let mw = self.weights.get(w_name).context("Metal weight missing")?;
        let c = &mw.chunks[0];
        let pipe_idx = self.pipes.quant_extra(mw.ty).context("unsupported addrms quant")?.addrms;
        let gx = c.rows.div_ceil(16);
        let (r2_buf, w2_buf, has_r2) = match r2 {
            Some((r, w)) => (r, w, 1u32),
            None => (&self.dummy, &self.dummy, 0u32),
        };
        let prm = AddRmsMatvecMslParams {
            n_in: mw.n_in as u32,
            n_out: c.rows as u32,
            byte_off_a: c.rem_off,
            byte_off_b: 0,
            out_off: 0,
            row_bytes: mw.ty.bytes_for(mw.n_in as u64) as u32,
            eps: self.desc.eps,
            post_eps: self.desc.eps,
            scale,
            flags: has_r2 | (u32::from(write_x) << 1),
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(pipe_idx),
                &[
                    (c.buf.raw(), c.bind_off),
                    (x_in.raw(), 0),
                    (r1.raw(), 0),
                    (w1.raw(), 0),
                    (r2_buf.raw(), 0),
                    (w2_buf.raw(), 0),
                    (w_next.raw(), 0),
                    (x_out.raw(), 0),
                    (out.raw(), 0),
                ],
                Some((bytemuck::bytes_of(&prm), 9)),
                (gx, 1, 1),
                (128, 1, 1),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_dispatch_addrms_gate_up(
        &self,
        ce: &mut ConcurrentEncoder,
        g_name: &str,
        u_name: &str,
        x_in: &MtlBuf,
        o: &MtlBuf,
        w_post: &MtlBuf,
        w_next: &MtlBuf,
        x_out: &MtlBuf,
        out: &MtlBuf,
    ) -> Result<bool> {
        let mg = self.weights.get(g_name).context("Metal gate weight missing")?;
        let mu = self.weights.get(u_name).context("Metal up weight missing")?;
        if mg.ty != mu.ty
            || mg.n_in != mu.n_in
            || mg.chunks.len() != 1
            || mu.chunks.len() != 1
            || mg.n_in > ADDRMS_MAX_DIM
            || !mg.n_in.is_multiple_of(4)
        {
            return Ok(false);
        }
        let (cg, cu) = (&mg.chunks[0], &mu.chunks[0]);
        if cg.rows != cu.rows || cg.rows < 1024 {
            return Ok(false);
        }
        let Some(qx) = self.pipes.quant_extra(mg.ty) else {
            return Ok(false);
        };
        let prm = AddRmsMatvecMslParams {
            n_in: mg.n_in as u32,
            n_out: cg.rows as u32,
            byte_off_a: cg.rem_off,
            byte_off_b: cu.rem_off,
            out_off: 0,
            row_bytes: mg.ty.bytes_for(mg.n_in as u64) as u32,
            eps: self.desc.eps,
            post_eps: self.desc.eps,
            scale: 1.0,
            flags: 2u32, // single residual (add_rms), write_x_out = true on wg.x == 0
        };
        // 256 threads, l8 -> 32 rows/TG (halves threadgroup x_sh recompute on FFN gate+up).
        let gx = cg.rows.div_ceil(32);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(qx.gu_addrms),
                &[
                    (cg.buf.raw(), cg.bind_off),
                    (cu.buf.raw(), cu.bind_off),
                    (x_in.raw(), 0),
                    (o.raw(), 0),
                    (w_post.raw(), 0),
                    (self.dummy.raw(), 0),
                    (self.dummy.raw(), 0),
                    (w_next.raw(), 0),
                    (x_out.raw(), 0),
                    (out.raw(), 0),
                ],
                Some((bytemuck::bytes_of(&prm), 10)),
                (gx, 1, 1),
                (256, 1, 1),
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_rms_add(
        &self,
        ce: &mut ConcurrentEncoder,
        x: &MtlBuf,
        w: &MtlBuf,
        add_src: &MtlBuf,
        out: &MtlBuf,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let prm = RmsMslParams { n_rows: rows as u32, dim: dim as u32, eps, _p: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(self.pipes.rms_add),
                &[(x.raw(), 0), (w.raw(), 0), (add_src.raw(), 0), (out.raw(), 0)],
                Some((bytemuck::bytes_of(&prm), 4)),
                (rows, 1, 1),
                (256, 1, 1),
            )
        }
    }

    fn dispatch_copy(
        &self,
        ce: &mut ConcurrentEncoder,
        src: &MtlBuf,
        dst: &MtlBuf,
        len: usize,
        src_off: usize,
        dst_off: usize,
    ) -> Result<()> {
        let prm = CopyMslParams { len: len as u32, src_off: src_off as u32, dst_off: dst_off as u32, _p: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(self.pipes.copy),
                &[(src.raw(), 0), (dst.raw(), 0)],
                Some((bytemuck::bytes_of(&prm), 2)),
                (len.div_ceil(256), 1, 1),
                (256, 1, 1),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_rms(
        &self,
        ce: &mut ConcurrentEncoder,
        x: &MtlBuf,
        w: &MtlBuf,
        out: &MtlBuf,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let prm = RmsMslParams { n_rows: rows as u32, dim: dim as u32, eps, _p: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(self.pipes.rms_norm),
                &[(x.raw(), 0), (w.raw(), 0), (out.raw(), 0)],
                Some((bytemuck::bytes_of(&prm), 3)),
                (rows, 1, 1),
                (256, 1, 1),
            )
        }
    }

    fn dispatch_add_rms(
        &self,
        ce: &mut ConcurrentEncoder,
        x: &MtlBuf,
        o: &MtlBuf,
        w_post: &MtlBuf,
        m: usize,
        scale: f32,
        next: Option<(&MtlBuf, &MtlBuf)>,
    ) -> Result<()> {
        let dim = self.dims.n;
        let eps = self.desc.eps;
        let prm = AddRmsMslParams {
            n_rows: m as u32,
            dim: dim as u32,
            eps,
            post_eps: eps,
            scale,
            has_next: u32::from(next.is_some()),
        };
        let (wn, xn) = next.unwrap_or((&self.dummy, &self.dummy_rw));
        let pipe = if dim.is_multiple_of(4) && dim <= 8192 { self.pipes.add_rms4 } else { self.pipes.add_rms };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(pipe),
                &[(x.raw(), 0), (o.raw(), 0), (w_post.raw(), 0), (wn.raw(), 0), (xn.raw(), 0)],
                Some((bytemuck::bytes_of(&prm), 5)),
                (m, 1, 1),
                (256, 1, 1),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_ple_proj(
        &self,
        ce: &mut ConcurrentEncoder,
        il: usize,
        p: &MtlPleDesc,
        x_cur: &MtlBuf,
        post_ffn: &MtlBuf,
        m: usize,
    ) -> Result<bool> {
        let dm = &self.dims;
        let (n, n_ple) = (dm.n, dm.n_ple);
        let mw = self.weights.get(&p.inp_gate_name).context("Metal weight missing")?;
        if m >= 8
            || std::env::var_os("TLLM_G4_NO_PLE_FUSE").is_some()
            || mw.chunks.len() != 1
            || !n_ple.is_multiple_of(4)
            || !n.is_multiple_of(4)
        {
            return Ok(false);
        }
        let c = &mw.chunks[0];
        let (pipe_idx, gx) = match mw.ty {
            GgmlType::F32 if c.rem_off.is_multiple_of(16) && n <= 8192 => (self.pipes.ple_in, n_ple / 2),
            GgmlType::Q4K if c.rem_off.is_multiple_of(16) && n.is_multiple_of(256) && n <= ADDRMS_MAX_DIM => {
                (self.pipes.ple_in_q4k, n_ple / 4)
            }
            GgmlType::Q6K if c.rem_off.is_multiple_of(2) && n.is_multiple_of(256) && n <= ADDRMS_MAX_DIM => {
                (self.pipes.ple_in_q6k, n_ple / 4)
            }
            GgmlType::Q8_0 if c.rem_off.is_multiple_of(4) && n.is_multiple_of(32) && n <= ADDRMS_MAX_DIM => {
                (self.pipes.ple_in_q8_0, n_ple / 4)
            }
            GgmlType::BF16 if c.rem_off.is_multiple_of(4) && n <= ADDRMS_MAX_DIM => (self.pipes.ple_in_bf16, n_ple / 4),
            GgmlType::F16 if c.rem_off.is_multiple_of(4) && n <= ADDRMS_MAX_DIM => (self.pipes.ple_in_f16, n_ple / 4),
            _ => return Ok(false),
        };
        let prm = PleInMslParams {
            n_rows: m as u32,
            dim: n as u32,
            n_ple: n_ple as u32,
            eps: self.desc.eps,
            byte_off: c.rem_off,
            ple_row: (dm.n_layers * n_ple) as u32,
            ple_off: (il * n_ple) as u32,
            row_bytes: mw.ty.bytes_for(n as u64) as u32,
        };
        let s = &self.s;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(pipe_idx),
                &[
                    (x_cur.raw(), 0),
                    (s.f.raw(), 0),
                    (post_ffn.raw(), 0),
                    (c.buf.raw(), c.bind_off),
                    (s.ple_in.raw(), 0),
                    (s.pg.raw(), 0),
                ],
                Some((bytemuck::bytes_of(&prm), 6)),
                (gx, m, 1),
                (128, 1, 1),
            )?;
        }
        ce.barrier();
        self.dispatch_matmul(ce, &p.proj_name, &s.pg, &s.pj, m, 0)?;
        ce.barrier();
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_add_rms2(
        &self,
        ce: &mut ConcurrentEncoder,
        x_cur: &MtlBuf,
        post_ffn: &MtlBuf,
        post: &MtlBuf,
        m: usize,
        out_scale: f32,
        next: Option<(&MtlBuf, &MtlBuf)>,
    ) -> Result<()> {
        let eps = self.desc.eps;
        let prm2 = AddRmsMslParams {
            n_rows: m as u32,
            dim: self.dims.n as u32,
            eps,
            post_eps: eps,
            scale: out_scale,
            has_next: u32::from(next.is_some()),
        };
        let (wn, xn) = next.unwrap_or((&self.dummy, &self.dummy_rw));
        let s = &self.s;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.pipes.get(self.pipes.add_rms2),
                &[
                    (x_cur.raw(), 0),
                    (s.f.raw(), 0),
                    (post_ffn.raw(), 0),
                    (s.pj.raw(), 0),
                    (post.raw(), 0),
                    (wn.raw(), 0),
                    (xn.raw(), 0),
                ],
                Some((bytemuck::bytes_of(&prm2), 7)),
                (m, 1, 1),
                (256, 1, 1),
            )
        }
    }

    fn encode_graph(
        &self,
        ce: &mut ConcurrentEncoder,
        gs: &MtlSeq,
        m: usize,
        pos0: usize,
        n_rows: usize,
    ) -> Result<()> {
        let s = &self.s;
        let desc = &self.desc;
        let dm = &self.dims;
        let (n, n_layers, n_ple) = (dm.n, dm.n_layers, dm.n_ple);
        let mut x_in_alt = false;
        let mut pending_ple_rms_add = false;
        // Deferred post-FFN residual + RMS norm fused into the next layer's Q/K/V projections (m == 1).
        let mut pending_addrms: Option<(&MtlBuf, Option<&MtlBuf>, f32, &MtlBuf)> = None;

        if n_ple > 0 {
            let mp = desc.ple_model_proj_name.as_deref().context("per-layer model projection")?;
            // Model projection and layer-0 attention input norm are independent: encode concurrently!
            self.dispatch_matmul(ce, mp, &s.x, &s.ple_proj, m, 0)?;
            self.dispatch_rms(ce, &s.x, &self.layers[0].attn_norm, &s.xn, m, n, desc.eps)?;
            ce.barrier();
            // `rms_add(ple_proj, ple_norm, ple_raw -> ple_in)` overlaps with Layer 0 Q/K/V below.
            pending_ple_rms_add = true;
        } else {
            self.dispatch_rms(ce, &s.x, &self.layers[0].attn_norm, &s.xn, m, n, desc.eps)?;
            ce.barrier();
        }

        for (il, l) in desc.layers.iter().enumerate() {
            let lb = &self.layers[il];
            let (x_cur, x_alt) = if x_in_alt { (&s.x_alt, &s.x) } else { (&s.x, &s.x_alt) };
            // Q, K, V projections all read `xn` (or fused `x_cur`/`f`/`pj`) and write disjoint buffers.
            if let Some((w1, w2_opt, scale, w_next)) = pending_addrms.take() {
                let r2 = w2_opt.map(|w2| (&s.pj, w2));
                self.dispatch_addrms_matmul(ce, &l.wq_name, x_cur, &s.f, w1, r2, w_next, x_alt, &s.q, scale, true)?;
                if l.has_kv {
                    self.dispatch_addrms_matmul(
                        ce, &l.wk_name, x_cur, &s.f, w1, r2, w_next, x_alt, &s.k, scale, false,
                    )?;
                    if let Some(wv_name) = &l.wv_name {
                        self.dispatch_addrms_matmul(
                            ce, wv_name, x_cur, &s.f, w1, r2, w_next, x_alt, &s.v, scale, false,
                        )?;
                    }
                }
                x_in_alt = !x_in_alt;
            } else {
                self.dispatch_matmul(ce, &l.wq_name, &s.xn, &s.q, m, 0)?;
                if l.has_kv {
                    self.dispatch_matmul(ce, &l.wk_name, &s.xn, &s.k, m, 0)?;
                    if let Some(wv_name) = &l.wv_name {
                        self.dispatch_matmul(ce, wv_name, &s.xn, &s.v, m, 0)?;
                    }
                }
            }
            let v_buf = if l.has_kv && l.wv_name.is_some() { &s.v } else { &s.k };
            if pending_ple_rms_add {
                self.dispatch_rms_add(
                    ce,
                    &s.ple_proj,
                    &self.ple_norm,
                    &s.ple_raw,
                    &s.ple_in,
                    m * n_layers,
                    n_ple,
                    desc.eps * n as f32,
                )?;
                pending_ple_rms_add = false;
            }
            ce.barrier();

            let (cos, sin) = if l.swa { (&s.cos_s, &s.sin_s) } else { (&s.cos_g, &s.sin_g) };
            let kc = gs.k[l.kv_src].as_ref().context("missing K cache")?;
            let vc = gs.v[l.kv_src].as_ref().context("missing V cache")?;
            // Shared-KV layers own no K/V writeback, so fuse Q RMSNorm + RoPE directly into attention
            // and skip `g4_qkv` + its barrier. On owned-KV layers with `n_splits == 1`, fuse Q norm +
            // RoPE into attention as well (`g4_qkv` still runs K/V writeback + barrier with `n_qh = 0`).
            let can_fuse_qnorm = l.n_rot.is_multiple_of(8) && l.hd.is_multiple_of(4);
            let n_splits_m1 = if m == 1 {
                let len = pos0 + 1;
                let window = if l.swa { desc.window } else { 0 };
                let k_start = if window > 0 { len.saturating_sub(window) } else { 0 };
                let span = len - k_start;
                if span <= SPLIT_MIN_LEN {
                    1
                } else {
                    let chunk = span.div_ceil(MAX_SPLITS).max(128).next_multiple_of(128);
                    span.div_ceil(chunk)
                }
            } else {
                1
            };
            let fuse_qnorm = can_fuse_qnorm && (!l.has_kv || n_splits_m1 == 1);
            if l.has_kv || !fuse_qnorm {
                let qkv_nq = if fuse_qnorm { 0 } else { l.n_head };
                let qkv_prm = QkvMslParams {
                    n_qh: qkv_nq as u32,
                    n_kvh: if l.has_kv { l.n_kv as u32 } else { 0 },
                    hd: l.hd as u32,
                    n_rot: l.n_rot as u32,
                    pos: pos0 as u32,
                    eps: desc.eps,
                    row_off: 0,
                    _p: 0,
                };
                let slots = qkv_nq + if l.has_kv { 2 * l.n_kv } else { 0 };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.qkv),
                        &[
                            (s.q.raw(), 0),
                            (s.k.raw(), 0),
                            (v_buf.raw(), 0),
                            (lb.qkw.raw(), 0),
                            (cos.raw(), 0),
                            (sin.raw(), 0),
                            (kc.raw(), 0),
                            (vc.raw(), 0),
                        ],
                        Some((bytemuck::bytes_of(&qkv_prm), 8)),
                        (slots, m, 1),
                        (128, 1, 1),
                    )?;
                }
                ce.barrier();
            }

            let window = if l.swa { desc.window } else { 0 };
            let (qkw_b, cos_b, sin_b) =
                if fuse_qnorm { (&lb.qkw, cos, sin) } else { (&self.dummy, &self.dummy, &self.dummy) };
            if m == 1 {
                let len = pos0 + 1;
                let k_start = if window > 0 { len.saturating_sub(window) } else { 0 };
                let span = len - k_start;
                let (n_splits, chunk) = if span <= SPLIT_MIN_LEN {
                    (1, span.max(1))
                } else {
                    let chunk = span.div_ceil(MAX_SPLITS).max(128).next_multiple_of(128);
                    (span.div_ceil(chunk), chunk)
                };
                let ap = AttnSplitMslParams {
                    n_qh: l.n_head as u32,
                    n_kvh: l.n_kv as u32,
                    hd: l.hd as u32,
                    len: len as u32,
                    k_start: k_start as u32,
                    scale: 1.0,
                    n_splits: n_splits as u32,
                    chunk: chunk as u32,
                    direct: u32::from(n_splits == 1),
                    fuse_qnorm: u32::from(fuse_qnorm),
                    n_rot: l.n_rot as u32,
                    eps: desc.eps,
                    row_off: 0,
                    part_off: 0,
                    _p0: 0,
                    _p1: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.attn_split),
                        &[
                            (s.q.raw(), 0),
                            (kc.raw(), 0),
                            (vc.raw(), 0),
                            (s.attn.raw(), 0),
                            (self.attn_part.raw(), 0),
                            (qkw_b.raw(), 0),
                            (cos_b.raw(), 0),
                            (sin_b.raw(), 0),
                        ],
                        Some((bytemuck::bytes_of(&ap), 8)),
                        (l.n_head, n_splits, 1),
                        (128, 1, 1),
                    )?;
                }
                if n_splits > 1 {
                    ce.barrier();
                    let cp = AttnCombineMslParams {
                        n_qh: l.n_head as u32,
                        hd: l.hd as u32,
                        n_splits: n_splits as u32,
                        row_off: 0,
                        part_off: 0,
                        _p: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.pipes.get(self.pipes.attn_combine),
                            &[(self.attn_part.raw(), 0), (s.attn.raw(), 0)],
                            Some((bytemuck::bytes_of(&cp), 2)),
                            (l.n_head, 1, 1),
                            (128, 1, 1),
                        )?;
                    }
                }
            } else {
                let ap = AttnPrefillMslParams {
                    n_qh: l.n_head as u32,
                    n_kvh: l.n_kv as u32,
                    hd: l.hd as u32,
                    n_tokens: m as u32,
                    start_pos: pos0 as u32,
                    window: window as u32,
                    scale: 1.0,
                    fuse_qnorm: u32::from(fuse_qnorm),
                    n_rot: l.n_rot as u32,
                    eps: desc.eps,
                    _p0: 0,
                    _p1: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.attn_prefill),
                        &[
                            (s.q.raw(), 0),
                            (kc.raw(), 0),
                            (vc.raw(), 0),
                            (s.attn.raw(), 0),
                            (qkw_b.raw(), 0),
                            (cos_b.raw(), 0),
                            (sin_b.raw(), 0),
                        ],
                        Some((bytemuck::bytes_of(&ap), 7)),
                        (l.n_head, m, 1),
                        (128, 1, 1),
                    )?;
                }
            }
            ce.barrier();

            self.dispatch_matmul(ce, &l.wo_name, &s.attn, &s.o, m, 0)?;
            ce.barrier();

            let (x_cur, x_alt) = if x_in_alt { (&s.x_alt, &s.x) } else { (&s.x, &s.x_alt) };
            let did_gu_addrms = m == 1
                && !self.no_addrms_fuse
                && self.try_dispatch_addrms_gate_up(
                    ce,
                    &l.gate_name,
                    &l.up_name,
                    x_cur,
                    &s.o,
                    &lb.post_attn,
                    &lb.ffn_norm,
                    x_alt,
                    &s.dmid,
                )?;
            if did_gu_addrms {
                x_in_alt = !x_in_alt;
                ce.barrier();
            } else {
                self.dispatch_add_rms(ce, x_cur, &s.o, &lb.post_attn, m, 1.0, Some((&lb.ffn_norm, &s.xn)))?;
                ce.barrier();
                if !self.try_dispatch_gate_up_gelu(ce, &l.gate_name, &l.up_name, &s.xn, &s.dmid, m)? {
                    // `gate` and `up` both read `xn` and write disjoint buffers: encode CONCURRENTLY!
                    self.dispatch_matmul(ce, &l.gate_name, &s.xn, &s.dg, m, 0)?;
                    self.dispatch_matmul(ce, &l.up_name, &s.xn, &s.du, m, 0)?;
                    ce.barrier();
                    let len = m * l.ff;
                    let ep = ElemMslParams { len: len as u32, _p: 0 };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.pipes.get(self.pipes.gelu_mul),
                            &[(s.dg.raw(), 0), (s.du.raw(), 0), (s.dmid.raw(), 0)],
                            Some((bytemuck::bytes_of(&ep), 3)),
                            (len.div_ceil(256), 1, 1),
                            (256, 1, 1),
                        )?;
                    }
                }
                ce.barrier();
            }

            self.dispatch_matmul(ce, &l.down_name, &s.dmid, &s.f, m, 0)?;
            ce.barrier();

            let (x_cur, _x_alt) = if x_in_alt { (&s.x_alt, &s.x) } else { (&s.x, &s.x_alt) };
            let next_layer = desc.layers.get(il + 1);
            let next = Some(match self.layers.get(il + 1) {
                Some(nb) => (&nb.attn_norm, &s.xn),
                None => (&self.out_norm, &s.xn),
            });
            let can_defer_next = m == 1
                && !self.no_addrms_fuse
                && next_layer.is_some_and(|nl| {
                    self.can_addrms_weight(&nl.wq_name)
                        && (!nl.has_kv
                            || (self.can_addrms_weight(&nl.wk_name)
                                && nl.wv_name.as_deref().is_none_or(|wv| self.can_addrms_weight(wv))))
                });
            if let (Some(p), Some(post)) = (&l.ple, &lb.ple_post) {
                if self.dispatch_ple_proj(ce, il, p, x_cur, &lb.post_ffn, m)? {
                    if can_defer_next {
                        pending_addrms = Some((&lb.post_ffn, Some(post), l.out_scale, &self.layers[il + 1].attn_norm));
                    } else {
                        self.dispatch_add_rms2(ce, x_cur, &lb.post_ffn, post, m, l.out_scale, next)?;
                        ce.barrier();
                    }
                    continue;
                }
                self.dispatch_add_rms(ce, x_cur, &s.f, &lb.post_ffn, m, 1.0, None)?;
                ce.barrier();
                self.dispatch_matmul(ce, &p.inp_gate_name, x_cur, &s.pgt, m, 0)?;
                ce.barrier();
                let plen = m * n_ple;
                let gp = PleGateMslParams {
                    n_ple: n_ple as u32,
                    len: plen as u32,
                    row: (n_layers * n_ple) as u32,
                    off: (il * n_ple) as u32,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.pipes.get(self.pipes.ple_gate),
                        &[(s.pgt.raw(), 0), (s.ple_in.raw(), 0), (s.pg.raw(), 0)],
                        Some((bytemuck::bytes_of(&gp), 3)),
                        (plen.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    )?;
                }
                ce.barrier();
                self.dispatch_matmul(ce, &p.proj_name, &s.pg, &s.pj, m, 0)?;
                ce.barrier();
                self.dispatch_add_rms(ce, x_cur, &s.pj, post, m, l.out_scale, next)?;
            } else if can_defer_next {
                pending_addrms = Some((&lb.post_ffn, None, l.out_scale, &self.layers[il + 1].attn_norm));
                continue;
            } else {
                self.dispatch_add_rms(ce, x_cur, &s.f, &lb.post_ffn, m, l.out_scale, next)?;
            }
            ce.barrier();
        }

        if n_rows == 1 {
            if m == 1 {
                // `s.xn` already holds the single normalized hidden row at offset 0 — skip copy + barrier!
                self.dispatch_matmul(ce, &desc.lm_head_name, &s.xn, &s.logits, 1, 0)?;
            } else {
                self.dispatch_copy(ce, &s.xn, &s.xf, n, (m - 1) * n, 0)?;
                ce.barrier();
                self.dispatch_matmul(ce, &desc.lm_head_name, &s.xf, &s.logits, 1, 0)?;
            }
        } else if n_rows > 1 {
            // Chunked LM head rows are dispatched concurrently per row.
            let lm = self.weights.get(&desc.lm_head_name).context("Metal LM head missing")?;
            if lm.chunks.len() == 1 {
                self.dispatch_matmul(ce, &desc.lm_head_name, &s.xn, &s.logits, n_rows, 0)?;
            } else {
                for ri in 0..n_rows {
                    self.dispatch_copy(ce, &s.xn, &s.xf, n, ri * n, 0)?;
                    ce.barrier();
                    self.dispatch_matmul(ce, &desc.lm_head_name, &s.xf, &s.logits, 1, ri * desc.vocab)?;
                    ce.barrier();
                }
            }
        }
        Ok(())
    }
}

/// CPU fallback over the zero-copy unified-memory logits row when stochastic sampling or top-K > 1
/// is requested (matches `gpu_sample.rs`'s tie-breaking and log-sum-exp contract).
fn sample_candidates_cpu(logits: &[f32], req: &SampleReq) -> SampleCandidates {
    let mut best_val = f32::NEG_INFINITY;
    let mut best_id = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val || (v == best_val && (i as u32) < best_id) {
            best_val = v;
            best_id = i as u32;
        }
    }
    let mut sum_exp_t = 0.0f32;
    let mut sum_exp_1 = 0.0f32;
    if req.sums {
        for &v in logits {
            let d = v - best_val;
            sum_exp_t += (d * req.inv_t).exp();
            sum_exp_1 += d.exp();
        }
    }
    let mut gumbel_token = 0u32;
    let mut gumbel_logit = 0.0f32;
    if req.gumbel {
        let mut best_g = f32::NEG_INFINITY;
        let lo = req.seed as u32;
        let hi = (req.seed >> 32) as u32;
        for (i, &v) in logits.iter().enumerate() {
            let h = hash2(i as u32 ^ lo, hi);
            let u = ((h >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0);
            let g = v * req.inv_t - (-u.ln()).ln();
            if g > best_g || (g == best_g && (i as u32) < gumbel_token) {
                best_g = g;
                gumbel_token = i as u32;
                gumbel_logit = v;
            }
        }
    }
    let k = req.k.clamp(1, logits.len());
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    if k == 1 {
        top.push((best_val, best_id));
    } else {
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        idx.select_nth_unstable_by(k - 1, |&a, &b| {
            logits[b as usize].total_cmp(&logits[a as usize]).then_with(|| a.cmp(&b))
        });
        idx.truncate(k);
        idx.sort_unstable_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then_with(|| a.cmp(&b)));
        for id in idx {
            top.push((logits[id as usize], id));
        }
    }
    SampleCandidates {
        vocab: logits.len() as u32,
        max: best_val,
        sum_exp_t,
        sum_exp_1,
        gumbel_token,
        gumbel_logit,
        ids: top.iter().map(|&(_, id)| id).collect(),
        logits: top.iter().map(|&(v, _)| v).collect(),
    }
}

#[inline]
fn hash2(mut a: u32, mut b: u32) -> u32 {
    a ^= a >> 16;
    a = a.wrapping_mul(0x7feb_352du32);
    a ^= a >> 15;
    b ^= b >> 16;
    b = b.wrapping_mul(0x846c_a68bu32);
    let mut h = a ^ b;
    h ^= h >> 16;
    h = h.wrapping_mul(0x2c1b_3c6du32);
    h ^= h >> 15;
    h
}

/// Generate the fast-math MSL source for linear GEMV/MMA kernels and fused matvec/PLE kernels
/// (all nonlinearities are clamped to `[-15, 15]` or positive-`eps` `rsqrt`, preventing `NaN`).
fn build_fast_msl_source() -> String {
    let mut s = String::with_capacity(160 * 1024);
    s.push_str("#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n\n");
    s.push_str(METAL_BYTE_FLOATS_MSL);
    s.push_str(MSL_COMMON_LINEAR);
    s.push_str(MSL_COMMON_NONLINEAR);
    // Simdgroup GEMV (`m == 1`, LANES ∈ {8, 16, 32}) + fused GeGLU + batched matvec (`m >= 2`).
    for lanes in [8usize, 16, 32] {
        push_q4k_gemv(&mut s, lanes);
        push_q5k_gemv(&mut s, lanes);
        push_q6k_gemv(&mut s, lanes);
        push_q8_0_gemv(&mut s, lanes);
        push_bf16_gemv(&mut s, lanes);
        push_f16_gemv(&mut s, lanes);
        push_f32_gemv(&mut s, lanes);
        push_q4k_gu(&mut s, lanes);
        push_q5k_gu(&mut s, lanes);
        push_q6k_gu(&mut s, lanes);
        push_q8_0_gu(&mut s, lanes);
        push_bf16_gu(&mut s, lanes);
        push_f16_gu(&mut s, lanes);
        push_f32_gu(&mut s, lanes);
    }
    push_r2_lm_head_gemvs(&mut s);
    push_wave4b_gemvs(&mut s);
    for ty in ["q4k", "q5k", "q6k", "q8_0"] {
        push_addrms_kernel(&mut s, ty, false);
        push_addrms_kernel(&mut s, ty, true);
    }
    s.push_str(MSL_BATCH_MATVECS);
    s.push_str(MSL_BATCH_GATE_UP);
    s.push_str(MSL_SG_MMA_DEFS);
    s.push_str(MSL_SG_MMA_MV_KERNELS);
    s.push_str(MSL_SG_MMA_GU_KERNELS);
    s.push_str(MSL_SG_MMA_UNDEFS);
    s.push_str(MSL_PLE_IN_KERNELS);
    s
}

/// Generate the safe-math MSL source for attention, standalone norms, softcap, argmax, and sampling.
fn build_safe_msl_source() -> String {
    let mut s = String::with_capacity(48 * 1024);
    s.push_str("#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n\n");
    s.push_str(METAL_BYTE_FLOATS_MSL);
    s.push_str(MSL_COMMON_LINEAR);
    s.push_str(MSL_COMMON_NONLINEAR);
    s.push_str(MSL_GEMMA4_OPS);
    s
}

const MSL_COMMON_LINEAR: &str = r#"
struct MatvecParams {
    uint n_in;
    uint n_out;
    uint n_rows;
    uint byte_off;
    uint out_off;
    uint row_bytes;
};

struct GateUpParams {
    uint n_in;
    uint n_out;
    uint n_rows;
    uint byte_off_g;
    uint byte_off_u;
    uint out_off;
    uint row_bytes;
    uint _p;
};

struct AddRmsMatvecParams {
    uint n_in;
    uint n_out;
    uint byte_off_a;
    uint byte_off_b;
    uint out_off;
    uint row_bytes;
    float eps;
    float post_eps;
    float scale;
    uint flags;
};

struct CopyParams {
    uint len;
    uint src_off;
    uint dst_off;
    uint _p;
};

struct ElemParams {
    uint len;
    uint _p;
};

struct RmsParams {
    uint n_rows;
    uint dim;
    float eps;
    uint _p;
};

struct QkvParams {
    uint n_qh;
    uint n_kvh;
    uint hd;
    uint n_rot;
    uint pos;
    float eps;
    uint row_off;
    uint _p;
};

struct AttnSplitParams {
    uint n_qh;
    uint n_kvh;
    uint hd;
    uint len;
    uint k_start;
    float scale;
    uint n_splits;
    uint chunk;
    uint direct;
    uint fuse_qnorm;
    uint n_rot;
    float eps;
    uint row_off;
    uint part_off;
    uint _p0;
    uint _p1;
};

struct AttnPrefillParams {
    uint n_qh;
    uint n_kvh;
    uint hd;
    uint n_tokens;
    uint start_pos;
    uint window;
    float scale;
    uint fuse_qnorm;
    uint n_rot;
    float eps;
    uint _p0;
    uint _p1;
};

struct AttnCombineParams {
    uint n_qh;
    uint hd;
    uint n_splits;
    uint row_off;
    uint part_off;
    uint _p;
};

struct PleGateParams {
    uint n_ple;
    uint len;
    uint row;
    uint off;
};

struct PleInParams {
    uint n_rows;
    uint dim;
    uint n_ple;
    float eps;
    uint byte_off;
    uint ple_row;
    uint ple_off;
    uint row_bytes;
};

struct AddRmsParams {
    uint n_rows;
    uint dim;
    float eps;
    float post_eps;
    float scale;
    uint has_next;
};

struct ScaleSoftcapParams {
    uint len;
    float scale;
    float cap;
    uint _p;
};

struct ArgmaxParams {
    uint vocab;
    uint n_parts;
    float scale;
    float cap;
    uint stride;
    uint _p;
};

struct SampleRowParam {
    uint k;
    float inv_t;
    uint seed_lo;
    uint seed_hi;
    uint flags;
    uint _p;
};

struct SampleBatchParams {
    uint vocab;
    uint stride;
    uint n_parts;
    uint n_rows;
    float scale;
    float cap;
    uint _p0;
    uint _p1;
    SampleRowParam rows[32];
};

inline float4 signed_bytes(uint word) { return byte_floats(word ^ 0x80808080u, 1152.0h); }
inline float4 q6_bytes(uint word) { return byte_floats(word, 1056.0h); }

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

inline uint load_u32_2b(const device uchar* base, ulong off) {
    const device ushort* p = reinterpret_cast<const device ushort*>(base + off);
    return uint(p[0]) | (uint(p[1]) << 16u);
}

inline float load_f16_2b(const device uchar* base, ulong off) {
    return float(*reinterpret_cast<const device half*>(base + off));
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

const MSL_COMMON_NONLINEAR: &str = r#"
inline float gelu_tanh_f32(float g) {
    float inner = clamp(0.7978845608f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
    return 0.5f * g * (1.0f + tanh(inner));
}

inline float tg_sum_256(float v, uint lane, uint sg, threadgroup float* smem) {
    float s = simd_sum(v);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? smem[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) smem[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float tg_sum_128(float v, uint lane, uint sg, threadgroup float* smem) {
    float s = simd_sum(v);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 4u) ? smem[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) smem[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float tg_max_128(float v, uint lane, uint sg, threadgroup float* smem) {
    float m = simd_max(v);
    if (lane == 0u) smem[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 4u) ? smem[lane] : -3.0e38f;
        t = simd_max(t);
        if (lane == 0u) smem[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

template <uint NT>
inline void load_x_addrms(
    const device float4* x_in,
    const device float4* r1,
    const device float4* w1,
    const device float4* r2,
    const device float4* w2,
    const device float4* w_next,
    device float4* x_out,
    threadgroup half4* x_sh,
    threadgroup float* smem,
    uint dim,
    float eps,
    float post_eps,
    float scale,
    uint flags,
    bool write_x,
    uint tid,
    uint lane,
    uint sg)
{
    // Stream from L1 (dim <= 4096 -> <= 16 KiB total) without per-thread float4 arrays so
    // register pressure stays low and GEMV occupancy remains high across all 76 cores.
    uint d4 = dim >> 2u;
    bool has_r2 = (flags & 1u) != 0u;
    float ss1 = 0.0f, ss2 = 0.0f;
    for (uint i = tid; i < d4; i += NT) {
        float4 v1 = r1[i];
        ss1 += dot(v1, v1);
        if (has_r2) {
            float4 v2 = r2[i];
            ss2 += dot(v2, v2);
        }
    }
    float inv1, inv2 = 0.0f;
    if (NT == 256u) {
        float t1 = tg_sum_256(ss1, lane, sg, smem);
        inv1 = rsqrt(t1 / float(dim) + post_eps);
        if (has_r2) {
            float t2 = tg_sum_256(ss2, lane, sg, smem);
            inv2 = rsqrt(t2 / float(dim) + post_eps);
        }
    } else if (has_r2) {
        float s1 = simd_sum(ss1);
        float s2 = simd_sum(ss2);
        if (lane == 0u) {
            smem[sg] = s1;
            smem[4u + sg] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t1 = simd_sum((lane < 4u) ? smem[lane] : 0.0f);
            float t2 = simd_sum((lane < 4u) ? smem[4u + lane] : 0.0f);
            if (lane == 0u) {
                smem[0] = t1;
                smem[4] = t2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv1 = rsqrt(smem[0] / float(dim) + post_eps);
        inv2 = rsqrt(smem[4] / float(dim) + post_eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float t1 = tg_sum_128(ss1, lane, sg, smem);
        inv1 = rsqrt(t1 / float(dim) + post_eps);
    }
    float ssx = 0.0f;
    for (uint i = tid; i < d4; i += NT) {
        float4 nx = x_in[i] + r1[i] * inv1 * w1[i];
        if (has_r2) {
            nx += r2[i] * inv2 * w2[i];
        }
        nx *= scale;
        if (write_x) x_out[i] = nx;
        ssx += dot(nx, nx);
    }
    float tx = (NT == 256u) ? tg_sum_256(ssx, lane, sg, smem) : tg_sum_128(ssx, lane, sg, smem);
    float invx = rsqrt(tx / float(dim) + eps);
    for (uint i = tid; i < d4; i += NT) {
        float4 nx = x_in[i] + r1[i] * inv1 * w1[i];
        if (has_r2) {
            nx += r2[i] * inv2 * w2[i];
        }
        nx *= scale;
        x_sh[i] = half4(nx * invx * w_next[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"#;

fn push_q4k_gemv(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    let body = if lanes == 8 {
        r#"        uint c = lane >> 1u;
        uint sh0 = 2u * c;
        uint sh1 = sh0 + 1u;
        uint xo_lane = c * 16u + (lane & 1u) * 4u;
        if (n_blocks > 0u) {
            uint v0 = 0u;
            uint xo = xo_lane;
            uint4 hdr = row_w4[0u];
            uint4 qv = row_w4[1u + lane];
            for (uint b = 0u; b < n_blocks; ++b, v0 += 9u, xo += 64u) {
                uint4 nhdr = uint4(0u), nqv = uint4(0u);
                if (b + 1u < n_blocks) {
                    nhdr = row_w4[v0 + 9u];
                    nqv = row_w4[v0 + 10u + lane];
                }
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x);
                float dm = float(dd.y);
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
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                acc += (d * float(a.x)) * dql - (dm * float(a.y)) * sxl
                     + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * sxh;
                hdr = nhdr;
                qv = nqv;
            }
        }"#
        .to_string()
    } else {
        format!(
            r#"        uint n_items = n_blocks * 8u;
        if (lane < n_items) {{
            uint nb0 = lane >> 3u;
            uint nj0 = lane & 7u;
            uint nv0 = nb0 * 9u;
            uint4 hdr = row_w4[nv0];
            uint4 qv = row_w4[nv0 + 1u + nj0];
            for (uint it = lane; it < n_items; it += {lanes}u) {{
                uint nit = it + {lanes}u;
                uint4 nhdr = uint4(0u), nqv = uint4(0u);
                if (nit < n_items) {{
                    uint nv = (nit >> 3u) * 9u;
                    nhdr = row_w4[nv];
                    nqv = row_w4[nv + 1u + (nit & 7u)];
                }}
                uint b = it >> 3u;
                uint j = it & 7u;
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x);
                float dm = float(dd.y);
                uint c = j >> 1u;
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
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                acc += (d * float(a.x)) * dql - (dm * float(a.y)) * sxl
                     + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * sxh;
                hdr = nhdr;
                qv = nqv;
            }}
        }}"#
        )
    };
    s.push_str(&format!(
        r#"
kernel void g4_mv_q4k_l{lanes}(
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
        uint n_blocks = p.n_in >> 8u;
        const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
{body}
    }}
    acc = reduce_lanes<{lanes}u>(acc);
    if (valid && lane == 0u) out[p.out_off + row] = acc;
}}
"#
    ));
}

fn push_q5k_gemv(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    let body = if lanes == 8 {
        r#"        uint c = lane >> 1u;
        uint sh = 2u * c;
        uint shh = sh + 1u;
        uint hv_off = 1u + (lane & 1u);
        uint xo_lane = c * 16u + (lane & 1u) * 4u;
        if (n_blocks > 0u) {
            uint v0 = 0u;
            uint xo = xo_lane;
            uint4 hdr = row_w4[0u];
            uint4 hv = row_w4[hv_off];
            uint4 qv = row_w4[3u + lane];
            for (uint b = 0u; b < n_blocks; ++b, v0 += 11u, xo += 64u) {
                uint4 nhdr = uint4(0u), nhv = uint4(0u), nqv = uint4(0u);
                if (b + 1u < n_blocks) {
                    nhdr = row_w4[v0 + 11u];
                    nhv = row_w4[v0 + 11u + hv_off];
                    nqv = row_w4[v0 + 14u + lane];
                }
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x);
                float dm = float(dd.y);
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
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                acc += (d * float(a.x)) * dql - (dm * float(a.y)) * sxl
                     + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * sxh;
                hdr = nhdr;
                hv = nhv;
                qv = nqv;
            }
        }"#
        .to_string()
    } else {
        format!(
            r#"        uint n_items = n_blocks * 8u;
        if (lane < n_items) {{
            uint nb0 = lane >> 3u;
            uint nj0 = lane & 7u;
            uint nv0 = nb0 * 11u;
            uint4 hdr = row_w4[nv0];
            uint4 hv = row_w4[nv0 + 1u + (nj0 & 1u)];
            uint4 qv = row_w4[nv0 + 3u + nj0];
            for (uint it = lane; it < n_items; it += {lanes}u) {{
                uint nit = it + {lanes}u;
                uint4 nhdr = uint4(0u), nhv = uint4(0u), nqv = uint4(0u);
                if (nit < n_items) {{
                    uint nv = (nit >> 3u) * 11u;
                    uint nj = nit & 7u;
                    nhdr = row_w4[nv];
                    nhv = row_w4[nv + 1u + (nj & 1u)];
                    nqv = row_w4[nv + 3u + nj];
                }}
                uint b = it >> 3u;
                uint j = it & 7u;
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x);
                float dm = float(dd.y);
                uint c = j >> 1u;
                uint sh = 2u * c;
                uint shh = sh + 1u;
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
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                acc += (d * float(a.x)) * dql - (dm * float(a.y)) * sxl
                     + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * sxh;
                hdr = nhdr;
                hv = nhv;
                qv = nqv;
            }}
        }}"#
        )
    };
    s.push_str(&format!(
        r#"
kernel void g4_mv_q5k_l{lanes}(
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
        uint n_blocks = p.n_in >> 8u;
        const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        const uint m = 0x0f0f0f0fu;
        const uint hm = 0x01010101u;
{body}
    }}
    acc = reduce_lanes<{lanes}u>(acc);
    if (valid && lane == 0u) out[p.out_off + row] = acc;
}}
"#
    ));
}

fn push_q6k_gemv(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    let body = if lanes == 8 {
        r#"        uint lane_b = lane >> 2u;
        uint j = lane & 3u;
        uint half_idx = j >> 1u;
        uint is_idx = j & 1u;
        ulong b = row_off + ulong(lane_b) * 210ul;
        uint xo = lane_b * 64u + half_idx * 32u + is_idx * 4u;
        for (uint b_idx = lane_b; b_idx < n_blocks; b_idx += 2u, b += 420ul, xo += 128u) {
            float d = load_f16_2b(w, b + 208ul);
            const device char* sc_ptr = reinterpret_cast<const device char*>(w + b + 192ul + ulong(half_idx) * 8ul);
            float ds0 = d * float(sc_ptr[is_idx + 0u]);
            float ds2 = d * float(sc_ptr[is_idx + 2u]);
            float ds4 = d * float(sc_ptr[is_idx + 4u]);
            float ds6 = d * float(sc_ptr[is_idx + 6u]);
            ulong ql_base = b + ulong(half_idx) * 64ul + ulong(is_idx) * 16ul;
            ulong qh_base = b + 128ul + ulong(half_idx) * 32ul + ulong(is_idx) * 16ul;
            float p0 = 0.0f, p2 = 0.0f, p4 = 0.0f, p6 = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                uint ql0 = load_u32_2b(w, ql_base + ulong(i) * 4ul);
                uint ql32 = load_u32_2b(w, ql_base + 32ul + ulong(i) * 4ul);
                uint qhw = load_u32_2b(w, qh_base + ulong(i) * 4ul);
                float4 q1 = q6_bytes((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u));
                float4 q2 = q6_bytes((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u));
                float4 q3 = q6_bytes(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u));
                float4 q4 = q6_bytes(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u));
                p0 += dot(q1, x4[xo + i]);
                p2 += dot(q2, x4[xo + 8u + i]);
                p4 += dot(q3, x4[xo + 16u + i]);
                p6 += dot(q4, x4[xo + 24u + i]);
            }
            acc += ds0 * p0 + ds2 * p2 + ds4 * p4 + ds6 * p6;
        }"#
        .to_string()
    } else {
        format!(
            r#"        uint n_items = n_blocks * 4u;
        for (uint it = lane; it < n_items; it += {lanes}u) {{
            uint b_idx = it >> 2u;
            uint j = it & 3u;
            ulong b = row_off + ulong(b_idx) * 210ul;
            uint half_idx = j >> 1u;
            uint is_idx = j & 1u;
            float d = load_f16_2b(w, b + 208ul);
            const device char* sc_ptr = reinterpret_cast<const device char*>(w + b + 192ul + ulong(half_idx) * 8ul);
            float ds0 = d * float(sc_ptr[is_idx + 0u]);
            float ds2 = d * float(sc_ptr[is_idx + 2u]);
            float ds4 = d * float(sc_ptr[is_idx + 4u]);
            float ds6 = d * float(sc_ptr[is_idx + 6u]);
            ulong ql_base = b + ulong(half_idx) * 64ul + ulong(is_idx) * 16ul;
            ulong qh_base = b + 128ul + ulong(half_idx) * 32ul + ulong(is_idx) * 16ul;
            uint xo = b_idx * 64u + half_idx * 32u + is_idx * 4u;
            float p0 = 0.0f, p2 = 0.0f, p4 = 0.0f, p6 = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {{
                uint ql0 = load_u32_2b(w, ql_base + ulong(i) * 4ul);
                uint ql32 = load_u32_2b(w, ql_base + 32ul + ulong(i) * 4ul);
                uint qhw = load_u32_2b(w, qh_base + ulong(i) * 4ul);
                float4 q1 = q6_bytes((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u));
                float4 q2 = q6_bytes((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u));
                float4 q3 = q6_bytes(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u));
                float4 q4 = q6_bytes(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u));
                p0 += dot(q1, x4[xo + i]);
                p2 += dot(q2, x4[xo + 8u + i]);
                p4 += dot(q3, x4[xo + 16u + i]);
                p6 += dot(q4, x4[xo + 24u + i]);
            }}
            acc += ds0 * p0 + ds2 * p2 + ds4 * p4 + ds6 * p6;
        }}"#
        )
    };
    s.push_str(&format!(
        r#"
kernel void g4_mv_q6k_l{lanes}(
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
        uint n_blocks = p.n_in >> 8u;
        ulong row_off = ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes);
{body}
    }}
    acc = reduce_lanes<{lanes}u>(acc);
    if (valid && lane == 0u) out[p.out_off + row] = acc;
}}
"#
    ));
}

fn push_q8_0_gemv(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    let step_wb = (lanes * 34) / 4;
    s.push_str(&format!(
        r#"
kernel void g4_mv_q8_0_l{lanes}(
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
        uint n_blocks = p.n_in >> 5u;
        const device uint* w_u32 = reinterpret_cast<const device uint*>(w + ulong(p.byte_off));
        ulong row_off = ulong(row) * ulong(p.row_bytes);
        if (lane < n_blocks) {{
            ulong b0 = row_off + ulong(lane) * 34ul;
            ulong wb = b0 >> 2ul;
            bool odd = (b0 & 2ul) != 0ul;
            uint w0 = w_u32[wb], w1 = w_u32[wb + 1ul], w2 = w_u32[wb + 2ul], w3 = w_u32[wb + 3ul];
            uint w4 = w_u32[wb + 4ul], w5 = w_u32[wb + 5ul], w6 = w_u32[wb + 6ul], w7 = w_u32[wb + 7ul];
            uint w8 = w_u32[wb + 8ul];
            for (uint b_idx = lane; b_idx < n_blocks; b_idx += {lanes}u, wb += {step_wb}ul) {{
                uint nw0 = 0u, nw1 = 0u, nw2 = 0u, nw3 = 0u, nw4 = 0u, nw5 = 0u, nw6 = 0u, nw7 = 0u, nw8 = 0u;
                if (b_idx + {lanes}u < n_blocks) {{
                    ulong nwb = wb + {step_wb}ul;
                    nw0 = w_u32[nwb]; nw1 = w_u32[nwb + 1ul]; nw2 = w_u32[nwb + 2ul]; nw3 = w_u32[nwb + 3ul];
                    nw4 = w_u32[nwb + 4ul]; nw5 = w_u32[nwb + 5ul]; nw6 = w_u32[nwb + 6ul]; nw7 = w_u32[nwb + 7ul];
                    nw8 = w_u32[nwb + 8ul];
                }}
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
                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                w4 = nw4; w5 = nw5; w6 = nw6; w7 = nw7; w8 = nw8;
            }}
        }}
    }}
    acc = reduce_lanes<{lanes}u>(acc);
    if (valid && lane == 0u) out[p.out_off + row] = acc;
}}
"#
    ));
}

/// `R=2` rows-per-lane-group GEMV kernels specialized for large output projections (`lm_head`):
/// each lane-group loads `x4` ONCE and issues two independent weight row streams in parallel
/// (2x MLP, 2x activation reuse, split `xl`/`xh` to avoid register spills).
fn push_r2_lm_head_gemvs(s: &mut String) {
    s.push_str(
        r#"
kernel void g4_mv_q4k_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 3u;
    uint lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u;
    uint row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out);
    bool valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        uint n_blocks = p.n_in >> 8u;
        const device uchar* base = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        const device uint4* row0_w4 = reinterpret_cast<const device uint4*>(base);
        const device uint4* row1_w4 = reinterpret_cast<const device uint4*>(base + ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        uint c = lane >> 1u;
        uint sh0 = 2u * c;
        uint sh1 = sh0 + 1u;
        uint xo = c * 16u + (lane & 1u) * 4u;
        uint v0 = 0u;
        for (uint b = 0u; b < n_blocks; ++b, v0 += 9u, xo += 64u) {
            uint4 hdr0 = row0_w4[v0];
            uint4 qv0 = row0_w4[v0 + 1u + lane];
            uint4 hdr1 = uint4(0u), qv1 = uint4(0u);
            if (valid1) {
                hdr1 = row1_w4[v0];
                qv1 = row1_w4[v0 + 1u + lane];
            }
            half2 dd0 = as_type<half2>(hdr0.x);
            float d0 = float(dd0.x), dm0 = float(dd0.y);
            uint2 a0 = q4k_sc_mn(sh0, hdr0.y, hdr0.z, hdr0.w);
            uint2 b0 = q4k_sc_mn(sh1, hdr0.y, hdr0.z, hdr0.w);
            half2 dd1 = as_type<half2>(hdr1.x);
            float d1 = float(dd1.x), dm1 = float(dd1.y);
            uint2 a1 = q4k_sc_mn(sh0, hdr1.y, hdr1.z, hdr1.w);
            uint2 b1 = q4k_sc_mn(sh1, hdr1.y, hdr1.z, hdr1.w);
            {
                float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                float dql0 = dot(unsigned_bytes(qv0.x & 0x0f0f0f0fu), xl0)
                           + dot(unsigned_bytes(qv0.y & 0x0f0f0f0fu), xl1)
                           + dot(unsigned_bytes(qv0.z & 0x0f0f0f0fu), xl2)
                           + dot(unsigned_bytes(qv0.w & 0x0f0f0f0fu), xl3);
                acc0 += (d0 * float(a0.x)) * dql0 - (dm0 * float(a0.y)) * sxl;
                if (valid1) {
                    float dql1 = dot(unsigned_bytes(qv1.x & 0x0f0f0f0fu), xl0)
                               + dot(unsigned_bytes(qv1.y & 0x0f0f0f0fu), xl1)
                               + dot(unsigned_bytes(qv1.z & 0x0f0f0f0fu), xl2)
                               + dot(unsigned_bytes(qv1.w & 0x0f0f0f0fu), xl3);
                    acc1 += (d1 * float(a1.x)) * dql1 - (dm1 * float(a1.y)) * sxl;
                }
            }
            {
                float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                float dqh0 = dot(unsigned_bytes((qv0.x >> 4u) & 0x0f0f0f0fu), xh0)
                           + dot(unsigned_bytes((qv0.y >> 4u) & 0x0f0f0f0fu), xh1)
                           + dot(unsigned_bytes((qv0.z >> 4u) & 0x0f0f0f0fu), xh2)
                           + dot(unsigned_bytes((qv0.w >> 4u) & 0x0f0f0f0fu), xh3);
                acc0 += (d0 * float(b0.x)) * dqh0 - (dm0 * float(b0.y)) * sxh;
                if (valid1) {
                    float dqh1 = dot(unsigned_bytes((qv1.x >> 4u) & 0x0f0f0f0fu), xh0)
                               + dot(unsigned_bytes((qv1.y >> 4u) & 0x0f0f0f0fu), xh1)
                               + dot(unsigned_bytes((qv1.z >> 4u) & 0x0f0f0f0fu), xh2)
                               + dot(unsigned_bytes((qv1.w >> 4u) & 0x0f0f0f0fu), xh3);
                    acc1 += (d1 * float(b1.x)) * dqh1 - (dm1 * float(b1.y)) * sxh;
                }
            }
        }
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (valid0 && lane == 0u) out[p.out_off + row0] = acc0;
    if (valid1 && lane == 0u) out[p.out_off + row1] = acc1;
}

kernel void g4_mv_q5k_l8_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 3u;
    uint lane = tid & 7u;
    uint row0 = wg.x * 32u + sub * 2u;
    uint row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out);
    bool valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        uint n_blocks = p.n_in >> 8u;
        const device uchar* base = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        const device uint4* row0_w4 = reinterpret_cast<const device uint4*>(base);
        const device uint4* row1_w4 = reinterpret_cast<const device uint4*>(base + ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        const uint m = 0x0f0f0f0fu;
        const uint hm = 0x01010101u;
        uint c = lane >> 1u;
        uint sh = 2u * c;
        uint shh = sh + 1u;
        uint hv_off = 1u + (lane & 1u);
        uint xo = c * 16u + (lane & 1u) * 4u;
        uint v0 = 0u;
        for (uint b = 0u; b < n_blocks; ++b, v0 += 11u, xo += 64u) {
            uint4 hdr0 = row0_w4[v0];
            uint4 hv0 = row0_w4[v0 + hv_off];
            uint4 qv0 = row0_w4[v0 + 3u + lane];
            uint4 hdr1 = uint4(0u), hv1 = uint4(0u), qv1 = uint4(0u);
            if (valid1) {
                hdr1 = row1_w4[v0];
                hv1 = row1_w4[v0 + hv_off];
                qv1 = row1_w4[v0 + 3u + lane];
            }
            half2 dd0 = as_type<half2>(hdr0.x);
            float d0 = float(dd0.x), dm0 = float(dd0.y);
            uint2 a0 = q4k_sc_mn(sh, hdr0.y, hdr0.z, hdr0.w);
            uint2 b0 = q4k_sc_mn(shh, hdr0.y, hdr0.z, hdr0.w);
            half2 dd1 = as_type<half2>(hdr1.x);
            float d1 = float(dd1.x), dm1 = float(dd1.y);
            uint2 a1 = q4k_sc_mn(sh, hdr1.y, hdr1.z, hdr1.w);
            uint2 b1 = q4k_sc_mn(shh, hdr1.y, hdr1.z, hdr1.w);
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
    if (valid0 && lane == 0u) out[p.out_off + row0] = acc0;
    if (valid1 && lane == 0u) out[p.out_off + row1] = acc1;
}

kernel void g4_mv_q8_0_l16_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row0 = wg.x * 16u + sub * 2u;
    uint row1 = row0 + 1u;
    bool valid0 = (row0 < p.n_out);
    bool valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        uint n_blocks = p.n_in >> 5u;
        const device uint* w_u32 = reinterpret_cast<const device uint*>(w + ulong(p.byte_off));
        ulong row_off0 = ulong(row0) * ulong(p.row_bytes);
        ulong row_off1 = row_off0 + ulong(p.row_bytes);
        ulong base0 = row_off0 + ulong(lane) * 34ul;
        ulong base1 = row_off1 + ulong(lane) * 34ul;
        ulong wb0 = base0 >> 2ul;
        ulong wb1 = base1 >> 2ul;
        bool odd0 = (base0 & 2ul) != 0ul;
        bool odd1 = (base1 & 2ul) != 0ul;
        for (uint b_idx = lane; b_idx < n_blocks; b_idx += 16u, wb0 += 136ul, wb1 += 136ul) {
            uint a0 = w_u32[wb0], a1 = w_u32[wb0 + 1ul], a2 = w_u32[wb0 + 2ul], a3 = w_u32[wb0 + 3ul];
            uint a4 = w_u32[wb0 + 4ul], a5 = w_u32[wb0 + 5ul], a6 = w_u32[wb0 + 6ul], a7 = w_u32[wb0 + 7ul];
            uint a8 = w_u32[wb0 + 8ul];
            uint b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u, b5 = 0u, b6 = 0u, b7 = 0u, b8 = 0u;
            if (valid1) {
                b0 = w_u32[wb1]; b1 = w_u32[wb1 + 1ul]; b2 = w_u32[wb1 + 2ul]; b3 = w_u32[wb1 + 3ul];
                b4 = w_u32[wb1 + 4ul]; b5 = w_u32[wb1 + 5ul]; b6 = w_u32[wb1 + 6ul]; b7 = w_u32[wb1 + 7ul];
                b8 = w_u32[wb1 + 8ul];
            }
            float d0 = float(as_type<half>(ushort(odd0 ? (a0 >> 16u) : (a0 & 0xffffu))));
            float d1 = float(as_type<half>(ushort(odd1 ? (b0 >> 16u) : (b0 & 0xffffu))));
            uint xb = b_idx * 8u;
            float s0 = 0.0f, s1 = 0.0f;
            {
                float4 xv0 = x4[xb], xv1 = x4[xb + 1u], xv2 = x4[xb + 2u], xv3 = x4[xb + 3u];
                s0 += dot(signed_bytes(odd0 ? a1 : ((a0 >> 16u) | (a1 << 16u))), xv0)
                    + dot(signed_bytes(odd0 ? a2 : ((a1 >> 16u) | (a2 << 16u))), xv1)
                    + dot(signed_bytes(odd0 ? a3 : ((a2 >> 16u) | (a3 << 16u))), xv2)
                    + dot(signed_bytes(odd0 ? a4 : ((a3 >> 16u) | (a4 << 16u))), xv3);
                if (valid1) {
                    s1 += dot(signed_bytes(odd1 ? b1 : ((b0 >> 16u) | (b1 << 16u))), xv0)
                        + dot(signed_bytes(odd1 ? b2 : ((b1 >> 16u) | (b2 << 16u))), xv1)
                        + dot(signed_bytes(odd1 ? b3 : ((b2 >> 16u) | (b3 << 16u))), xv2)
                        + dot(signed_bytes(odd1 ? b4 : ((b3 >> 16u) | (b4 << 16u))), xv3);
                }
            }
            {
                float4 xv4 = x4[xb + 4u], xv5 = x4[xb + 5u], xv6 = x4[xb + 6u], xv7 = x4[xb + 7u];
                s0 += dot(signed_bytes(odd0 ? a5 : ((a4 >> 16u) | (a5 << 16u))), xv4)
                    + dot(signed_bytes(odd0 ? a6 : ((a5 >> 16u) | (a6 << 16u))), xv5)
                    + dot(signed_bytes(odd0 ? a7 : ((a6 >> 16u) | (a7 << 16u))), xv6)
                    + dot(signed_bytes(odd0 ? a8 : ((a7 >> 16u) | (a8 << 16u))), xv7);
                if (valid1) {
                    s1 += dot(signed_bytes(odd1 ? b5 : ((b4 >> 16u) | (b5 << 16u))), xv4)
                        + dot(signed_bytes(odd1 ? b6 : ((b5 >> 16u) | (b6 << 16u))), xv5)
                        + dot(signed_bytes(odd1 ? b7 : ((b6 >> 16u) | (b7 << 16u))), xv6)
                        + dot(signed_bytes(odd1 ? b8 : ((b7 >> 16u) | (b8 << 16u))), xv7);
                }
            }
            acc0 += d0 * s0;
            acc1 += d1 * s1;
        }
    }
    acc0 = reduce_lanes<16u>(acc0);
    acc1 = reduce_lanes<16u>(acc1);
    if (valid0 && lane == 0u) out[p.out_off + row0] = acc0;
    if (valid1 && lane == 0u) out[p.out_off + row1] = acc1;
}

kernel void g4_mv_q8_0_l8_r2_s4(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sub = tid >> 3u;
    const uint lane = tid & 7u;
    const uint row0 = wg.x * 32u + sub * 2u;
    const uint row1 = row0 + 1u;
    const bool valid0 = (row0 < p.n_out);
    const bool valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const uint n_blocks = p.n_in >> 5u;
        const ulong rb = ulong(p.row_bytes);
        const device uchar* r0 = w + ulong(p.byte_off) + ulong(row0) * rb;
        const device uchar* r1 = r0 + rb;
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
            if (valid1) {
                acc1 += d1 * dot(float4(q1), xv);
            }
        }
    }
    acc0 = reduce_lanes<8u>(acc0);
    acc1 = reduce_lanes<8u>(acc1);
    if (valid0 && lane == 0u) out[p.out_off + row0] = acc0;
    if (valid1 && lane == 0u) out[p.out_off + row1] = acc1;
}

kernel void g4_mv_q8_0_v4_r2_s2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sgitg = tid >> 5u;
    const uint tiisg = tid & 31u;
    const uint row0 = (wg.x * 2u + sgitg) * 2u;
    const uint row1 = row0 + 1u;
    const bool valid0 = (row0 < p.n_out);
    const bool valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const uint n_blocks = p.n_in >> 5u;
        const uint ib0 = tiisg >> 3u;
        const uint il = tiisg & 7u;
        const ulong rb = ulong(p.row_bytes);
        const device uchar* r0 = w + ulong(p.byte_off) + ulong(row0) * rb + ulong(ib0) * 34ul;
        const device uchar* r1 = r0 + rb;
        const ulong qoff = 2ul + ulong(il) * 4ul;
        for (uint b = ib0; b < n_blocks; b += 4u, r0 += 136ul, r1 += 136ul) {
            const float d0 = load_f16_2b(r0, 0ul);
            const char4 q0 = *reinterpret_cast<const device char4*>(r0 + qoff);
            float d1 = 0.0f;
            char4 q1 = char4(0);
            if (valid1) {
                d1 = load_f16_2b(r1, 0ul);
                q1 = *reinterpret_cast<const device char4*>(r1 + qoff);
            }
            const float4 xv = x4[b * 8u + il];
            acc0 += d0 * dot(float4(q0), xv);
            if (valid1) {
                acc1 += d1 * dot(float4(q1), xv);
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (tiisg == 0u) {
        if (valid0) out[p.out_off + row0] = acc0;
        if (valid1) out[p.out_off + row1] = acc1;
    }
}
"#,
    );
}

/// Wave 4B/9C-Metal GEMV kernels:
/// - `g4_mv_q4k_llama_r2`: NSG=2 (64 threads/TG), NR0=2 rows/sg (4 rows/TG), verbatim from
///   `llama.cpp`'s `kernel_mul_mv_q4_K_f32_impl`: nibbles kept in-place, `1/256` & `1/16` factored
///   outside the inner loop, branchless `ushort sc16[4]` scale unpack once per block.
/// - `g4_mv_q6k_llama_r2`: NSG=2 (64 threads/TG), NR0=2 rows/sg (4 rows/TG), `uint` 2-byte aligned
///   loads + dual-row issue + `i+2` software prefetch adopted from `llama.cpp`.
/// - `g4_mv_q8_0_llama_r2`: NSG=2 (64 threads/TG), NR0=2 rows/sg (4 rows/TG), coalesced 8-byte
///   `qs` reads (`load_u32_2b` + `signed_bytes`), `half` scale, dual-row issue + `ib+8` prefetch.
/// - `g4_mv_f32_sg1`: NSG=4 (128 threads/TG), 1 row/sg (4 rows/TG), `float4` dot.
fn push_wave4b_gemvs(s: &mut String) {
    s.push_str(
        r#"
kernel void g4_mv_q4k_llama_r2(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sgitg = tid >> 5u;
    const uint tiisg = tid & 31u;

    constexpr ushort kmask1 = 0x3f3f;
    constexpr ushort kmask2 = 0x0f0f;
    constexpr ushort kmask3 = 0xc0c0;

    const uint ix = tiisg >> 3u;  // 0...3
    const uint it = tiisg & 7u;   // 0...7
    const uint iq = it >> 2u;     // 0 or 1
    const uint ir = it & 3u;      // 0...3

    const uint nb = p.n_in >> 8u;
    const uint first_row = (wg.x * 2u + sgitg) * 2u;
    const bool valid0 = (first_row < p.n_out);
    const bool valid1 = (first_row + 1u < p.n_out);

    float sumf0 = 0.0f;
    float sumf1 = 0.0f;

    if (valid0) {
        const ulong rb = ulong(p.row_bytes);
        const device uchar* row0 = w + ulong(p.byte_off) + ulong(first_row) * rb;
        const device uchar* row1 = row0 + rb;
        const device float* y4 = x + ix * 256u + 64u * iq + 8u * ir;

        float yl[16];
        float yh[16];
        ushort sc16[4];
        thread const uchar* sc8 = reinterpret_cast<thread const uchar*>(sc16);

        for (uint ib = ix; ib < nb; ib += 4u) {
            float4 sumy = float4(0.0f);

            for (short i = 0; i < 8; ++i) {
                yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
                yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
                yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
                yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
            }

            const ulong boff = ulong(ib) * 144ul;

            {
                const device half*   dh = reinterpret_cast<const device half*>(row0 + boff);
                const device ushort* sc = reinterpret_cast<const device ushort*>(row0 + boff + 4ul) + iq;
                const device ushort* q1 = reinterpret_cast<const device ushort*>(row0 + boff + 16ul) + 16u * iq + 4u * ir;
                const device ushort* q2 = q1 + 32u;

                sc16[0] = ushort(sc[0] & kmask1);
                sc16[1] = ushort(sc[2] & kmask1);
                sc16[2] = ushort(((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2));
                sc16[3] = ushort(((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2));

                float4 acc1 = float4(0.0f);
                float4 acc2 = float4(0.0f);

                #pragma unroll
                for (short i = 0; i < 4; ++i) {
                    acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                    acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                    acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                    acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                    acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                    acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                    acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                    acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
                }

                sumf0 += float(dh[0]) * ((acc1[0] + (1.0f / 256.0f) * acc1[1]) * float(sc8[0]) +
                                         (acc1[2] + (1.0f / 256.0f) * acc1[3]) * float(sc8[1]) * (1.0f / 16.0f) +
                                         (acc2[0] + (1.0f / 256.0f) * acc2[1]) * float(sc8[4]) +
                                         (acc2[2] + (1.0f / 256.0f) * acc2[3]) * float(sc8[5]) * (1.0f / 16.0f)) -
                         float(dh[1]) * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3]) +
                                         sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));
            }
            if (valid1) {
                const device half*   dh = reinterpret_cast<const device half*>(row1 + boff);
                const device ushort* sc = reinterpret_cast<const device ushort*>(row1 + boff + 4ul) + iq;
                const device ushort* q1 = reinterpret_cast<const device ushort*>(row1 + boff + 16ul) + 16u * iq + 4u * ir;
                const device ushort* q2 = q1 + 32u;

                sc16[0] = ushort(sc[0] & kmask1);
                sc16[1] = ushort(sc[2] & kmask1);
                sc16[2] = ushort(((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2));
                sc16[3] = ushort(((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2));

                float4 acc1 = float4(0.0f);
                float4 acc2 = float4(0.0f);

                #pragma unroll
                for (short i = 0; i < 4; ++i) {
                    acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                    acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                    acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                    acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                    acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                    acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                    acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                    acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
                }

                sumf1 += float(dh[0]) * ((acc1[0] + (1.0f / 256.0f) * acc1[1]) * float(sc8[0]) +
                                         (acc1[2] + (1.0f / 256.0f) * acc1[3]) * float(sc8[1]) * (1.0f / 16.0f) +
                                         (acc2[0] + (1.0f / 256.0f) * acc2[1]) * float(sc8[4]) +
                                         (acc2[2] + (1.0f / 256.0f) * acc2[3]) * float(sc8[5]) * (1.0f / 16.0f)) -
                         float(dh[1]) * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3]) +
                                         sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));
            }

            y4 += 4u * 256u;
        }
    }

    float res0 = simd_sum(sumf0);
    float res1 = simd_sum(sumf1);
    if (tiisg == 0u) {
        if (valid0) out[p.out_off + first_row] = res0;
        if (valid1) out[p.out_off + first_row + 1u] = res1;
    }
}

kernel void g4_mv_q6k_llama_r2(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sgitg = tid >> 5u;
    const uint tiisg = tid & 31u;

    constexpr uchar kmask1 = 0x03u;
    constexpr uchar kmask2 = 0x0Cu;
    constexpr uchar kmask3 = 0x30u;
    constexpr uchar kmask4 = 0xC0u;

    const uint nb = p.n_in >> 8u;
    const uint first_row = (wg.x * 2u + sgitg) * 2u;
    const bool valid0 = (first_row < p.n_out);
    const bool valid1 = (first_row + 1u < p.n_out);

    float sumf0 = 0.0f;
    float sumf1 = 0.0f;

    if (valid0) {
        const ulong rb = ulong(p.row_bytes);
        const device uchar* row0 = w + ulong(p.byte_off) + ulong(first_row) * rb;
        const device uchar* row1 = row0 + rb;

        const uint t  = tiisg >> 1u;
        const uint ix = tiisg & 1u;
        const uint ip = t >> 3u;
        const uint il = t & 7u;
        const uint l0 = 4u * il;
        const uint is = 8u * ip + (l0 >> 4u);

        const uint y_offset   = 128u * ip + l0;
        const uint q_offset_l =  64u * ip + l0;
        const uint q_offset_h =  32u * ip + l0;

        if (ix < nb) {
            const ulong boff0 = ulong(ix) * 210ul;
            uint q1w0 = load_u32_2b(row0, boff0 + q_offset_l);
            uint q2w0 = load_u32_2b(row0, boff0 + q_offset_l + 32ul);
            uint qhw0 = load_u32_2b(row0, boff0 + 128ul + q_offset_h);
            const device char* s0p = reinterpret_cast<const device char*>(row0 + boff0 + 192ul + is);
            char4 sc0 = char4(s0p[0], s0p[2], s0p[4], s0p[6]);
            float d0 = load_f16_2b(row0, boff0 + 208ul);

            uint q1w1 = 0u, q2w1 = 0u, qhw1 = 0u;
            char4 sc1 = char4(0);
            float d1 = 0.0f;
            if (valid1) {
                q1w1 = load_u32_2b(row1, boff0 + q_offset_l);
                q2w1 = load_u32_2b(row1, boff0 + q_offset_l + 32ul);
                qhw1 = load_u32_2b(row1, boff0 + 128ul + q_offset_h);
                const device char* s1p = reinterpret_cast<const device char*>(row1 + boff0 + 192ul + is);
                sc1 = char4(s1p[0], s1p[2], s1p[4], s1p[6]);
                d1 = load_f16_2b(row1, boff0 + 208ul);
            }

            float yl[16];
            for (uint i = ix; i < nb; i += 2u) {
                const uint ni = i + 2u;
                uint nq1w0 = 0u, nq2w0 = 0u, nqhw0 = 0u;
                char4 nsc0 = char4(0);
                float nd0 = 0.0f;
                uint nq1w1 = 0u, nq2w1 = 0u, nqhw1 = 0u;
                char4 nsc1 = char4(0);
                float nd1 = 0.0f;
                if (ni < nb) {
                    const ulong nboff = ulong(ni) * 210ul;
                    nq1w0 = load_u32_2b(row0, nboff + q_offset_l);
                    nq2w0 = load_u32_2b(row0, nboff + q_offset_l + 32ul);
                    nqhw0 = load_u32_2b(row0, nboff + 128ul + q_offset_h);
                    const device char* ns0p = reinterpret_cast<const device char*>(row0 + nboff + 192ul + is);
                    nsc0 = char4(ns0p[0], ns0p[2], ns0p[4], ns0p[6]);
                    nd0 = load_f16_2b(row0, nboff + 208ul);
                    if (valid1) {
                        nq1w1 = load_u32_2b(row1, nboff + q_offset_l);
                        nq2w1 = load_u32_2b(row1, nboff + q_offset_l + 32ul);
                        nqhw1 = load_u32_2b(row1, nboff + 128ul + q_offset_h);
                        const device char* ns1p = reinterpret_cast<const device char*>(row1 + nboff + 192ul + is);
                        nsc1 = char4(ns1p[0], ns1p[2], ns1p[4], ns1p[6]);
                        nd1 = load_f16_2b(row1, nboff + 208ul);
                    }
                }

                const device float* y = x + i * 256u + y_offset;
                #pragma unroll
                for (uint l = 0u; l < 4u; ++l) {
                    yl[4u * l + 0u] = y[l +  0u];
                    yl[4u * l + 1u] = y[l + 32u];
                    yl[4u * l + 2u] = y[l + 64u];
                    yl[4u * l + 3u] = y[l + 96u];
                }

                {
                    float4 sums = float4(0.0f);
                    #pragma unroll
                    for (uint l = 0u; l < 4u; ++l) {
                        uchar v1 = uchar(q1w0 >> (l * 8u));
                        uchar v2 = uchar(q2w0 >> (l * 8u));
                        uchar vh = uchar(qhw0 >> (l * 8u));
                        sums.x += yl[4u * l + 0u] * float(int((v1 & 0x0Fu) | ((vh & kmask1) << 4u)) - 32);
                        sums.y += yl[4u * l + 1u] * float(int((v2 & 0x0Fu) | ((vh & kmask2) << 2u)) - 32);
                        sums.z += yl[4u * l + 2u] * float(int((v1 >> 4u)   | ((vh & kmask3) << 0u)) - 32);
                        sums.w += yl[4u * l + 3u] * float(int((v2 >> 4u)   | ((vh & kmask4) >> 2u)) - 32);
                    }
                    sumf0 += d0 * (sums.x * float(sc0.x) + sums.y * float(sc0.y) + sums.z * float(sc0.z) + sums.w * float(sc0.w));
                }
                if (valid1) {
                    float4 sums = float4(0.0f);
                    #pragma unroll
                    for (uint l = 0u; l < 4u; ++l) {
                        uchar v1 = uchar(q1w1 >> (l * 8u));
                        uchar v2 = uchar(q2w1 >> (l * 8u));
                        uchar vh = uchar(qhw1 >> (l * 8u));
                        sums.x += yl[4u * l + 0u] * float(int((v1 & 0x0Fu) | ((vh & kmask1) << 4u)) - 32);
                        sums.y += yl[4u * l + 1u] * float(int((v2 & 0x0Fu) | ((vh & kmask2) << 2u)) - 32);
                        sums.z += yl[4u * l + 2u] * float(int((v1 >> 4u)   | ((vh & kmask3) << 0u)) - 32);
                        sums.w += yl[4u * l + 3u] * float(int((v2 >> 4u)   | ((vh & kmask4) >> 2u)) - 32);
                    }
                    sumf1 += d1 * (sums.x * float(sc1.x) + sums.y * float(sc1.y) + sums.z * float(sc1.z) + sums.w * float(sc1.w));
                }

                q1w0 = nq1w0; q2w0 = nq2w0; qhw0 = nqhw0; sc0 = nsc0; d0 = nd0;
                q1w1 = nq1w1; q2w1 = nq2w1; qhw1 = nqhw1; sc1 = nsc1; d1 = nd1;
            }
        }
    }

    float res0 = simd_sum(sumf0);
    float res1 = simd_sum(sumf1);
    if (tiisg == 0u) {
        if (valid0) out[p.out_off + first_row] = res0;
        if (valid1) out[p.out_off + first_row + 1u] = res1;
    }
}

kernel void g4_mv_q8_0_llama_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sgitg = tid >> 5u;
    const uint tiisg = tid & 31u;

    const uint nb = p.n_in >> 5u;
    const uint first_row = (wg.x * 2u + sgitg) * 2u;
    const bool valid0 = (first_row < p.n_out);
    const bool valid1 = (first_row + 1u < p.n_out);

    float sumf0 = 0.0f;
    float sumf1 = 0.0f;

    if (valid0) {
        const ulong rb = ulong(p.row_bytes);
        const device uchar* row0 = w + ulong(p.byte_off) + ulong(first_row) * rb;
        const device uchar* row1 = row0 + rb;

        const uint il  = tiisg & 3u;
        const uint ib0 = tiisg >> 2u;

        if (ib0 < nb) {
            const ulong boff0 = ulong(ib0) * 34ul;
            uint w0_0 = load_u32_2b(row0, boff0 + 2ul + ulong(il) * 8ul);
            uint w1_0 = load_u32_2b(row0, boff0 + 6ul + ulong(il) * 8ul);
            float d0 = load_f16_2b(row0, boff0);
            uint w0_1 = 0u, w1_1 = 0u;
            float d1 = 0.0f;
            if (valid1) {
                w0_1 = load_u32_2b(row1, boff0 + 2ul + ulong(il) * 8ul);
                w1_1 = load_u32_2b(row1, boff0 + 6ul + ulong(il) * 8ul);
                d1 = load_f16_2b(row1, boff0);
            }

            for (uint ib = ib0; ib < nb; ib += 8u) {
                const uint nib = ib + 8u;
                uint nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
                float nd0 = 0.0f, nd1 = 0.0f;
                if (nib < nb) {
                    const ulong nboff = ulong(nib) * 34ul;
                    nw0_0 = load_u32_2b(row0, nboff + 2ul + ulong(il) * 8ul);
                    nw1_0 = load_u32_2b(row0, nboff + 6ul + ulong(il) * 8ul);
                    nd0 = load_f16_2b(row0, nboff);
                    if (valid1) {
                        nw0_1 = load_u32_2b(row1, nboff + 2ul + ulong(il) * 8ul);
                        nw1_1 = load_u32_2b(row1, nboff + 6ul + ulong(il) * 8ul);
                        nd1 = load_f16_2b(row1, nboff);
                    }
                }

                const uint xb = ib * 8u + il * 2u;
                const float4 yl0 = x4[xb];
                const float4 yl1 = x4[xb + 1u];

                sumf0 += d0 * (dot(signed_bytes(w0_0), yl0) + dot(signed_bytes(w1_0), yl1));
                if (valid1) {
                    sumf1 += d1 * (dot(signed_bytes(w0_1), yl0) + dot(signed_bytes(w1_1), yl1));
                }

                w0_0 = nw0_0; w1_0 = nw1_0; d0 = nd0;
                w0_1 = nw0_1; w1_1 = nw1_1; d1 = nd1;
            }
        }
    }

    float res0 = simd_sum(sumf0);
    float res1 = simd_sum(sumf1);
    if (tiisg == 0u) {
        if (valid0) out[p.out_off + first_row] = res0;
        if (valid1) out[p.out_off + first_row + 1u] = res1;
    }
}

kernel void g4_mv_f32_sg1(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = wg.x * 4u + sg;
    const bool valid = (row < p.n_out);
    float acc = 0.0f;
    if (valid) {
        const uint n4 = p.n_in >> 2u;
        const device float4* row_f4 = reinterpret_cast<const device float4*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += 32u) {
            acc += dot(row_f4[i], x4[i]);
        }
    }
    acc = simd_sum(acc);
    if (valid && lane == 0u) out[p.out_off + row] = acc;
}

kernel void g4_mv_f32_sg_r2(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row0 = wg.x * 8u + sg * 2u;
    const uint row1 = row0 + 1u;
    const bool valid0 = (row0 < p.n_out);
    const bool valid1 = (row1 < p.n_out);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (valid0) {
        const uint n4 = p.n_in >> 2u;
        const device uchar* base = w + ulong(p.byte_off) + ulong(row0) * ulong(p.row_bytes);
        const device float4* r0 = reinterpret_cast<const device float4*>(base);
        const device float4* r1 = reinterpret_cast<const device float4*>(base + ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += 32u) {
            float4 xv = x4[i];
            acc0 += dot(r0[i], xv);
            if (valid1) acc1 += dot(r1[i], xv);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (valid0) out[p.out_off + row0] = acc0;
        if (valid1) out[p.out_off + row1] = acc1;
    }
}
"#,
    );
}

fn push_bf16_gemv(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    s.push_str(&format!(
        r#"
kernel void g4_mv_bf16_l{lanes}(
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
        uint n4 = p.n_in >> 2u;
        const device uint* row_u = reinterpret_cast<const device uint*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += {lanes}u) {{
            uint w0 = row_u[i * 2u];
            uint w1 = row_u[i * 2u + 1u];
            float4 q = float4(
                as_type<float>((w0 & 0xffffu) << 16u),
                as_type<float>(w0 & 0xffff0000u),
                as_type<float>((w1 & 0xffffu) << 16u),
                as_type<float>(w1 & 0xffff0000u));
            acc += dot(q, x4[i]);
        }}
    }}
    acc = reduce_lanes<{lanes}u>(acc);
    if (valid && lane == 0u) out[p.out_off + row] = acc;
}}
"#
    ));
}

fn push_f16_gemv(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    s.push_str(&format!(
        r#"
kernel void g4_mv_f16_l{lanes}(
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
        uint n4 = p.n_in >> 2u;
        const device uint* row_u = reinterpret_cast<const device uint*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += {lanes}u) {{
            half2 h0 = as_type<half2>(row_u[i * 2u]);
            half2 h1 = as_type<half2>(row_u[i * 2u + 1u]);
            acc += dot(float4(h0.x, h0.y, h1.x, h1.y), x4[i]);
        }}
    }}
    acc = reduce_lanes<{lanes}u>(acc);
    if (valid && lane == 0u) out[p.out_off + row] = acc;
}}
"#
    ));
}

fn push_f32_gemv(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    s.push_str(&format!(
        r#"
kernel void g4_mv_f32_l{lanes}(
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
        uint n4 = p.n_in >> 2u;
        const device float4* row_f4 = reinterpret_cast<const device float4*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += {lanes}u) {{
            acc += dot(row_f4[i], x4[i]);
        }}
    }}
    acc = reduce_lanes<{lanes}u>(acc);
    if (valid && lane == 0u) out[p.out_off + row] = acc;
}}
"#
    ));
}

fn push_q4k_gu(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    let body = q4k_gu_loop(lanes, "x4");
    s.push_str(&format!(
        r#"
kernel void g4_mv_q4k_gu_l{lanes}(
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
        uint n_blocks = p.n_in >> 8u;
        const device uint4* row_g4 = reinterpret_cast<const device uint4*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device uint4* row_u4 = reinterpret_cast<const device uint4*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
{body}
    }}
    acc_g = reduce_lanes<{lanes}u>(acc_g);
    acc_u = reduce_lanes<{lanes}u>(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = gelu_tanh_f32(acc_g) * acc_u;
}}
"#
    ));
}

fn q4k_gu_loop(lanes: usize, x_var: &str) -> String {
    if lanes == 8 {
        format!(
            r#"        uint c = lane >> 1u;
        uint sh0 = 2u * c;
        uint sh1 = sh0 + 1u;
        uint xo_lane = c * 16u + (lane & 1u) * 4u;
        uint v0 = 0u;
        uint xo = xo_lane;
        for (uint b = 0u; b < n_blocks; ++b, v0 += 9u, xo += 64u) {{
            // Dual-issue gate and up DRAM loads before computing either accumulator (2x MLP);
            // split xl/xh scopes to halve live activation registers and preserve occupancy.
            uint4 hdr_g = row_g4[v0];
            uint4 qv_g = row_g4[v0 + 1u + lane];
            uint4 hdr_u = row_u4[v0];
            uint4 qv_u = row_u4[v0 + 1u + lane];
            half2 dd_g = as_type<half2>(hdr_g.x);
            half2 dd_u = as_type<half2>(hdr_u.x);
            float dg = float(dd_g.x), dmg = float(dd_g.y);
            float du = float(dd_u.x), dmu = float(dd_u.y);
            {{
                float4 xl0 = float4({x_var}[xo]), xl1 = float4({x_var}[xo + 1u]), xl2 = float4({x_var}[xo + 2u]), xl3 = float4({x_var}[xo + 3u]);
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                uint2 ag = q4k_sc_mn(sh0, hdr_g.y, hdr_g.z, hdr_g.w);
                uint2 au = q4k_sc_mn(sh0, hdr_u.y, hdr_u.z, hdr_u.w);
                float dql_g = dot(unsigned_bytes(qv_g.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv_g.y & 0x0f0f0f0fu), xl1)
                            + dot(unsigned_bytes(qv_g.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv_g.w & 0x0f0f0f0fu), xl3);
                float dql_u = dot(unsigned_bytes(qv_u.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv_u.y & 0x0f0f0f0fu), xl1)
                            + dot(unsigned_bytes(qv_u.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv_u.w & 0x0f0f0f0fu), xl3);
                acc_g += (dg * float(ag.x)) * dql_g - (dmg * float(ag.y)) * sxl;
                acc_u += (du * float(au.x)) * dql_u - (dmu * float(au.y)) * sxl;
            }}
            {{
                float4 xh0 = float4({x_var}[xo + 8u]), xh1 = float4({x_var}[xo + 9u]), xh2 = float4({x_var}[xo + 10u]), xh3 = float4({x_var}[xo + 11u]);
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                uint2 bg = q4k_sc_mn(sh1, hdr_g.y, hdr_g.z, hdr_g.w);
                uint2 bu = q4k_sc_mn(sh1, hdr_u.y, hdr_u.z, hdr_u.w);
                float dqh_g = dot(unsigned_bytes((qv_g.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv_g.y >> 4u) & 0x0f0f0f0fu), xh1)
                            + dot(unsigned_bytes((qv_g.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv_g.w >> 4u) & 0x0f0f0f0fu), xh3);
                float dqh_u = dot(unsigned_bytes((qv_u.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv_u.y >> 4u) & 0x0f0f0f0fu), xh1)
                            + dot(unsigned_bytes((qv_u.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv_u.w >> 4u) & 0x0f0f0f0fu), xh3);
                acc_g += (dg * float(bg.x)) * dqh_g - (dmg * float(bg.y)) * sxh;
                acc_u += (du * float(bu.x)) * dqh_u - (dmu * float(bu.y)) * sxh;
            }}
        }}"#
        )
    } else {
        format!(
            r#"        uint n_items = n_blocks * 8u;
        for (uint it = lane; it < n_items; it += {lanes}u) {{
            uint b = it >> 3u;
            uint j = it & 7u;
            uint v0 = b * 9u;
            uint c = j >> 1u;
            uint xo = b * 64u + c * 16u + (j & 1u) * 4u;
            // Dual-issue gate and up DRAM loads before computing either accumulator (2x MLP);
            // split xl/xh scopes to halve live activation registers and preserve occupancy.
            uint4 hdr_g = row_g4[v0];
            uint4 qv_g = row_g4[v0 + 1u + j];
            uint4 hdr_u = row_u4[v0];
            uint4 qv_u = row_u4[v0 + 1u + j];
            half2 dd_g = as_type<half2>(hdr_g.x);
            half2 dd_u = as_type<half2>(hdr_u.x);
            float dg = float(dd_g.x), dmg = float(dd_g.y);
            float du = float(dd_u.x), dmu = float(dd_u.y);
            {{
                float4 xl0 = float4({x_var}[xo]), xl1 = float4({x_var}[xo + 1u]), xl2 = float4({x_var}[xo + 2u]), xl3 = float4({x_var}[xo + 3u]);
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                uint2 ag = q4k_sc_mn(2u * c, hdr_g.y, hdr_g.z, hdr_g.w);
                uint2 au = q4k_sc_mn(2u * c, hdr_u.y, hdr_u.z, hdr_u.w);
                float dql_g = dot(unsigned_bytes(qv_g.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv_g.y & 0x0f0f0f0fu), xl1)
                            + dot(unsigned_bytes(qv_g.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv_g.w & 0x0f0f0f0fu), xl3);
                float dql_u = dot(unsigned_bytes(qv_u.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv_u.y & 0x0f0f0f0fu), xl1)
                            + dot(unsigned_bytes(qv_u.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv_u.w & 0x0f0f0f0fu), xl3);
                acc_g += (dg * float(ag.x)) * dql_g - (dmg * float(ag.y)) * sxl;
                acc_u += (du * float(au.x)) * dql_u - (dmu * float(au.y)) * sxl;
            }}
            {{
                float4 xh0 = float4({x_var}[xo + 8u]), xh1 = float4({x_var}[xo + 9u]), xh2 = float4({x_var}[xo + 10u]), xh3 = float4({x_var}[xo + 11u]);
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                uint2 bg = q4k_sc_mn(2u * c + 1u, hdr_g.y, hdr_g.z, hdr_g.w);
                uint2 bu = q4k_sc_mn(2u * c + 1u, hdr_u.y, hdr_u.z, hdr_u.w);
                float dqh_g = dot(unsigned_bytes((qv_g.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv_g.y >> 4u) & 0x0f0f0f0fu), xh1)
                            + dot(unsigned_bytes((qv_g.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv_g.w >> 4u) & 0x0f0f0f0fu), xh3);
                float dqh_u = dot(unsigned_bytes((qv_u.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv_u.y >> 4u) & 0x0f0f0f0fu), xh1)
                            + dot(unsigned_bytes((qv_u.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv_u.w >> 4u) & 0x0f0f0f0fu), xh3);
                acc_g += (dg * float(bg.x)) * dqh_g - (dmg * float(bg.y)) * sxh;
                acc_u += (du * float(bu.x)) * dqh_u - (dmu * float(bu.y)) * sxh;
            }}
        }}"#
        )
    }
}

fn push_q5k_gu(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    let body = q5k_gu_loop(lanes, "x4");
    s.push_str(&format!(
        r#"
kernel void g4_mv_q5k_gu_l{lanes}(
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
        uint n_blocks = p.n_in >> 8u;
        const device uint4* row_g4 = reinterpret_cast<const device uint4*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device uint4* row_u4 = reinterpret_cast<const device uint4*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        const uint m = 0x0f0f0f0fu;
        const uint hm = 0x01010101u;
{body}
    }}
    acc_g = reduce_lanes<{lanes}u>(acc_g);
    acc_u = reduce_lanes<{lanes}u>(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = gelu_tanh_f32(acc_g) * acc_u;
}}
"#
    ));
}

fn q5k_gu_loop(lanes: usize, x_var: &str) -> String {
    if lanes == 8 {
        format!(
            r#"        uint c = lane >> 1u;
        uint sh = 2u * c, shh = sh + 1u;
        uint hv_off = 1u + (lane & 1u);
        uint v0 = 0u, xo = c * 16u + (lane & 1u) * 4u;
        for (uint b = 0u; b < n_blocks; ++b, v0 += 11u, xo += 64u) {{
            float4 xl0 = float4({x_var}[xo]), xl1 = float4({x_var}[xo + 1u]), xl2 = float4({x_var}[xo + 2u]), xl3 = float4({x_var}[xo + 3u]);
            float4 xh0 = float4({x_var}[xo + 8u]), xh1 = float4({x_var}[xo + 9u]), xh2 = float4({x_var}[xo + 10u]), xh3 = float4({x_var}[xo + 11u]);
            float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
            float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
            {{
                uint4 hdr = row_g4[v0], hv = row_g4[v0 + hv_off], qv = row_g4[v0 + 3u + lane];
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x), dm = float(dd.y);
                uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w), bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
                float dql = dot(unsigned_bytes((qv.x & m) | (((hv.x >> sh) & hm) << 4u)), xl0)
                          + dot(unsigned_bytes((qv.y & m) | (((hv.y >> sh) & hm) << 4u)), xl1)
                          + dot(unsigned_bytes((qv.z & m) | (((hv.z >> sh) & hm) << 4u)), xl2)
                          + dot(unsigned_bytes((qv.w & m) | (((hv.w >> sh) & hm) << 4u)), xl3);
                float dqh = dot(unsigned_bytes(((qv.x >> 4u) & m) | (((hv.x >> shh) & hm) << 4u)), xh0)
                          + dot(unsigned_bytes(((qv.y >> 4u) & m) | (((hv.y >> shh) & hm) << 4u)), xh1)
                          + dot(unsigned_bytes(((qv.z >> 4u) & m) | (((hv.z >> shh) & hm) << 4u)), xh2)
                          + dot(unsigned_bytes(((qv.w >> 4u) & m) | (((hv.w >> shh) & hm) << 4u)), xh3);
                acc_g += (d * float(a.x)) * dql - (dm * float(a.y)) * sxl + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * sxh;
            }}
            {{
                uint4 hdr = row_u4[v0], hv = row_u4[v0 + hv_off], qv = row_u4[v0 + 3u + lane];
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x), dm = float(dd.y);
                uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w), bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
                float dql = dot(unsigned_bytes((qv.x & m) | (((hv.x >> sh) & hm) << 4u)), xl0)
                          + dot(unsigned_bytes((qv.y & m) | (((hv.y >> sh) & hm) << 4u)), xl1)
                          + dot(unsigned_bytes((qv.z & m) | (((hv.z >> sh) & hm) << 4u)), xl2)
                          + dot(unsigned_bytes((qv.w & m) | (((hv.w >> sh) & hm) << 4u)), xl3);
                float dqh = dot(unsigned_bytes(((qv.x >> 4u) & m) | (((hv.x >> shh) & hm) << 4u)), xh0)
                          + dot(unsigned_bytes(((qv.y >> 4u) & m) | (((hv.y >> shh) & hm) << 4u)), xh1)
                          + dot(unsigned_bytes(((qv.z >> 4u) & m) | (((hv.z >> shh) & hm) << 4u)), xh2)
                          + dot(unsigned_bytes(((qv.w >> 4u) & m) | (((hv.w >> shh) & hm) << 4u)), xh3);
                acc_u += (d * float(a.x)) * dql - (dm * float(a.y)) * sxl + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * sxh;
            }}
        }}"#
        )
    } else {
        format!(
            r#"        uint n_items = n_blocks * 8u;
        for (uint it = lane; it < n_items; it += {lanes}u) {{
            uint b = it >> 3u, j = it & 7u, v0 = b * 11u, c = j >> 1u;
            uint sh = 2u * c, shh = sh + 1u;
            uint xo = b * 64u + c * 16u + (j & 1u) * 4u;
            float4 xl0 = float4({x_var}[xo]), xl1 = float4({x_var}[xo + 1u]), xl2 = float4({x_var}[xo + 2u]), xl3 = float4({x_var}[xo + 3u]);
            float4 xh0 = float4({x_var}[xo + 8u]), xh1 = float4({x_var}[xo + 9u]), xh2 = float4({x_var}[xo + 10u]), xh3 = float4({x_var}[xo + 11u]);
            float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
            float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
            {{
                uint4 hdr = row_g4[v0], hv = row_g4[v0 + 1u + (j & 1u)], qv = row_g4[v0 + 3u + j];
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x), dm = float(dd.y);
                uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w), bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
                float dql = dot(unsigned_bytes((qv.x & m) | (((hv.x >> sh) & hm) << 4u)), xl0)
                          + dot(unsigned_bytes((qv.y & m) | (((hv.y >> sh) & hm) << 4u)), xl1)
                          + dot(unsigned_bytes((qv.z & m) | (((hv.z >> sh) & hm) << 4u)), xl2)
                          + dot(unsigned_bytes((qv.w & m) | (((hv.w >> sh) & hm) << 4u)), xl3);
                float dqh = dot(unsigned_bytes(((qv.x >> 4u) & m) | (((hv.x >> shh) & hm) << 4u)), xh0)
                          + dot(unsigned_bytes(((qv.y >> 4u) & m) | (((hv.y >> shh) & hm) << 4u)), xh1)
                          + dot(unsigned_bytes(((qv.z >> 4u) & m) | (((hv.z >> shh) & hm) << 4u)), xh2)
                          + dot(unsigned_bytes(((qv.w >> 4u) & m) | (((hv.w >> shh) & hm) << 4u)), xh3);
                acc_g += (d * float(a.x)) * dql - (dm * float(a.y)) * sxl + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * sxh;
            }}
            {{
                uint4 hdr = row_u4[v0], hv = row_u4[v0 + 1u + (j & 1u)], qv = row_u4[v0 + 3u + j];
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x), dm = float(dd.y);
                uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w), bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
                float dql = dot(unsigned_bytes((qv.x & m) | (((hv.x >> sh) & hm) << 4u)), xl0)
                          + dot(unsigned_bytes((qv.y & m) | (((hv.y >> sh) & hm) << 4u)), xl1)
                          + dot(unsigned_bytes((qv.z & m) | (((hv.z >> sh) & hm) << 4u)), xl2)
                          + dot(unsigned_bytes((qv.w & m) | (((hv.w >> sh) & hm) << 4u)), xl3);
                float dqh = dot(unsigned_bytes(((qv.x >> 4u) & m) | (((hv.x >> shh) & hm) << 4u)), xh0)
                          + dot(unsigned_bytes(((qv.y >> 4u) & m) | (((hv.y >> shh) & hm) << 4u)), xh1)
                          + dot(unsigned_bytes(((qv.z >> 4u) & m) | (((hv.z >> shh) & hm) << 4u)), xh2)
                          + dot(unsigned_bytes(((qv.w >> 4u) & m) | (((hv.w >> shh) & hm) << 4u)), xh3);
                acc_u += (d * float(a.x)) * dql - (dm * float(a.y)) * sxl + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * sxh;
            }}
        }}"#
        )
    }
}

fn push_q6k_gu(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    let body = q6k_gu_loop(lanes, "x4");
    s.push_str(&format!(
        r#"
kernel void g4_mv_q6k_gu_l{lanes}(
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
        uint n_blocks = p.n_in >> 8u;
        ulong row_off_g = ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes);
        ulong row_off_u = ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes);
{body}
    }}
    acc_g = reduce_lanes<{lanes}u>(acc_g);
    acc_u = reduce_lanes<{lanes}u>(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = gelu_tanh_f32(acc_g) * acc_u;
}}
"#
    ));
}

fn q6k_gu_loop(lanes: usize, x_var: &str) -> String {
    let inner = |w_buf: &str, ro: &str, acc: &str| {
        format!(
            r#"            {{
                ulong b = {ro} + ulong(b_idx) * 210ul;
                float d = load_f16_2b({w_buf}, b + 208ul);
                const device char* sc_ptr = reinterpret_cast<const device char*>({w_buf} + b + 192ul + ulong(half_idx) * 8ul);
                float ds0 = d * float(sc_ptr[is_idx + 0u]), ds2 = d * float(sc_ptr[is_idx + 2u]);
                float ds4 = d * float(sc_ptr[is_idx + 4u]), ds6 = d * float(sc_ptr[is_idx + 6u]);
                ulong ql_base = b + ulong(half_idx) * 64ul + ulong(is_idx) * 16ul;
                ulong qh_base = b + 128ul + ulong(half_idx) * 32ul + ulong(is_idx) * 16ul;
                float p0 = 0.0f, p2 = 0.0f, p4 = 0.0f, p6 = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {{
                    uint ql0 = load_u32_2b({w_buf}, ql_base + ulong(i) * 4ul);
                    uint ql32 = load_u32_2b({w_buf}, ql_base + 32ul + ulong(i) * 4ul);
                    uint qhw = load_u32_2b({w_buf}, qh_base + ulong(i) * 4ul);
                    p0 += dot(q6_bytes((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u)), float4({x_var}[xo + i]));
                    p2 += dot(q6_bytes((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u)), float4({x_var}[xo + 8u + i]));
                    p4 += dot(q6_bytes(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u)), float4({x_var}[xo + 16u + i]));
                    p6 += dot(q6_bytes(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u)), float4({x_var}[xo + 24u + i]));
                }}
                {acc} += ds0 * p0 + ds2 * p2 + ds4 * p4 + ds6 * p6;
            }}"#
        )
    };
    let g = inner("wg_buf", "row_off_g", "acc_g");
    let u = inner("wu_buf", "row_off_u", "acc_u");
    if lanes == 8 {
        format!(
            r#"        uint lane_b = lane >> 2u, j = lane & 3u, half_idx = j >> 1u, is_idx = j & 1u;
        uint xo = lane_b * 64u + half_idx * 32u + is_idx * 4u;
        for (uint b_idx = lane_b; b_idx < n_blocks; b_idx += 2u, xo += 128u) {{
{g}
{u}
        }}"#
        )
    } else {
        format!(
            r#"        uint n_items = n_blocks * 4u;
        for (uint it = lane; it < n_items; it += {lanes}u) {{
            uint b_idx = it >> 2u, j = it & 3u, half_idx = j >> 1u, is_idx = j & 1u;
            uint xo = b_idx * 64u + half_idx * 32u + is_idx * 4u;
{g}
{u}
        }}"#
        )
    }
}

fn push_q8_0_gu(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    let body = q8_0_gu_loop(lanes, "x4");
    s.push_str(&format!(
        r#"
kernel void g4_mv_q8_0_gu_l{lanes}(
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
        uint n_blocks = p.n_in >> 5u;
        const device uint* g_u32 = reinterpret_cast<const device uint*>(wg_buf + ulong(p.byte_off_g));
        const device uint* u_u32 = reinterpret_cast<const device uint*>(wu_buf + ulong(p.byte_off_u));
        ulong row_off = ulong(row) * ulong(p.row_bytes);
{body}
    }}
    acc_g = reduce_lanes<{lanes}u>(acc_g);
    acc_u = reduce_lanes<{lanes}u>(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = gelu_tanh_f32(acc_g) * acc_u;
}}
"#
    ));
}

fn q8_0_gu_loop(lanes: usize, x_var: &str) -> String {
    format!(
        r#"        for (uint b_idx = lane; b_idx < n_blocks; b_idx += {lanes}u) {{
            ulong b = row_off + ulong(b_idx) * 34ul;
            ulong wb = b >> 2ul;
            bool odd = (b & 2ul) != 0ul;
            uint xb = b_idx * 8u;
            // Dual-issue gate and up loads per half (g0..g4/u0..u4 then g5..g8/u5..u8)
            // so 2x MLP is preserved while keeping peak register pressure low.
            uint g0 = g_u32[wb], g1 = g_u32[wb + 1ul], g2 = g_u32[wb + 2ul], g3 = g_u32[wb + 3ul], g4 = g_u32[wb + 4ul];
            uint u0 = u_u32[wb], u1 = u_u32[wb + 1ul], u2 = u_u32[wb + 2ul], u3 = u_u32[wb + 3ul], u4 = u_u32[wb + 4ul];
            float dg = float(as_type<half>(ushort(odd ? (g0 >> 16u) : (g0 & 0xffffu))));
            float du = float(as_type<half>(ushort(odd ? (u0 >> 16u) : (u0 & 0xffffu))));
            float sum_g = 0.0f, sum_u = 0.0f;
            {{
                float4 xv0 = float4({x_var}[xb]), xv1 = float4({x_var}[xb + 1u]), xv2 = float4({x_var}[xb + 2u]), xv3 = float4({x_var}[xb + 3u]);
                sum_g += dot(signed_bytes(odd ? g1 : ((g0 >> 16u) | (g1 << 16u))), xv0)
                       + dot(signed_bytes(odd ? g2 : ((g1 >> 16u) | (g2 << 16u))), xv1)
                       + dot(signed_bytes(odd ? g3 : ((g2 >> 16u) | (g3 << 16u))), xv2)
                       + dot(signed_bytes(odd ? g4 : ((g3 >> 16u) | (g4 << 16u))), xv3);
                sum_u += dot(signed_bytes(odd ? u1 : ((u0 >> 16u) | (u1 << 16u))), xv0)
                       + dot(signed_bytes(odd ? u2 : ((u1 >> 16u) | (u2 << 16u))), xv1)
                       + dot(signed_bytes(odd ? u3 : ((u2 >> 16u) | (u3 << 16u))), xv2)
                       + dot(signed_bytes(odd ? u4 : ((u3 >> 16u) | (u4 << 16u))), xv3);
            }}
            {{
                uint g5 = g_u32[wb + 5ul], g6 = g_u32[wb + 6ul], g7 = g_u32[wb + 7ul], g8 = g_u32[wb + 8ul];
                uint u5 = u_u32[wb + 5ul], u6 = u_u32[wb + 6ul], u7 = u_u32[wb + 7ul], u8 = u_u32[wb + 8ul];
                float4 xv4 = float4({x_var}[xb + 4u]), xv5 = float4({x_var}[xb + 5u]), xv6 = float4({x_var}[xb + 6u]), xv7 = float4({x_var}[xb + 7u]);
                sum_g += dot(signed_bytes(odd ? g5 : ((g4 >> 16u) | (g5 << 16u))), xv4)
                       + dot(signed_bytes(odd ? g6 : ((g5 >> 16u) | (g6 << 16u))), xv5)
                       + dot(signed_bytes(odd ? g7 : ((g6 >> 16u) | (g7 << 16u))), xv6)
                       + dot(signed_bytes(odd ? g8 : ((g7 >> 16u) | (g8 << 16u))), xv7);
                sum_u += dot(signed_bytes(odd ? u5 : ((u4 >> 16u) | (u5 << 16u))), xv4)
                       + dot(signed_bytes(odd ? u6 : ((u5 >> 16u) | (u6 << 16u))), xv5)
                       + dot(signed_bytes(odd ? u7 : ((u6 >> 16u) | (u7 << 16u))), xv6)
                       + dot(signed_bytes(odd ? u8 : ((u7 >> 16u) | (u8 << 16u))), xv7);
            }}
            acc_g += dg * sum_g;
            acc_u += du * sum_u;
        }}"#
    )
}

fn push_bf16_gu(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    s.push_str(&format!(
        r#"
kernel void g4_mv_bf16_gu_l{lanes}(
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
        uint n4 = p.n_in >> 2u;
        const device uint* g_u = reinterpret_cast<const device uint*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device uint* u_u = reinterpret_cast<const device uint*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += {lanes}u) {{
            float4 xv = x4[i];
            uint g0 = g_u[i * 2u], g1 = g_u[i * 2u + 1u];
            uint u0 = u_u[i * 2u], u1 = u_u[i * 2u + 1u];
            acc_g += dot(float4(as_type<float>((g0 & 0xffffu) << 16u), as_type<float>(g0 & 0xffff0000u),
                                as_type<float>((g1 & 0xffffu) << 16u), as_type<float>(g1 & 0xffff0000u)), xv);
            acc_u += dot(float4(as_type<float>((u0 & 0xffffu) << 16u), as_type<float>(u0 & 0xffff0000u),
                                as_type<float>((u1 & 0xffffu) << 16u), as_type<float>(u1 & 0xffff0000u)), xv);
        }}
    }}
    acc_g = reduce_lanes<{lanes}u>(acc_g);
    acc_u = reduce_lanes<{lanes}u>(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = gelu_tanh_f32(acc_g) * acc_u;
}}
"#
    ));
}

fn push_f16_gu(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    s.push_str(&format!(
        r#"
kernel void g4_mv_f16_gu_l{lanes}(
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
        uint n4 = p.n_in >> 2u;
        const device uint* g_u = reinterpret_cast<const device uint*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device uint* u_u = reinterpret_cast<const device uint*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += {lanes}u) {{
            float4 xv = x4[i];
            half2 g0 = as_type<half2>(g_u[i * 2u]), g1 = as_type<half2>(g_u[i * 2u + 1u]);
            half2 u0 = as_type<half2>(u_u[i * 2u]), u1 = as_type<half2>(u_u[i * 2u + 1u]);
            acc_g += dot(float4(g0.x, g0.y, g1.x, g1.y), xv);
            acc_u += dot(float4(u0.x, u0.y, u1.x, u1.y), xv);
        }}
    }}
    acc_g = reduce_lanes<{lanes}u>(acc_g);
    acc_u = reduce_lanes<{lanes}u>(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = gelu_tanh_f32(acc_g) * acc_u;
}}
"#
    ));
}

fn push_f32_gu(s: &mut String, lanes: usize) {
    let rpt = 128 / lanes;
    s.push_str(&format!(
        r#"
kernel void g4_mv_f32_gu_l{lanes}(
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
        uint n4 = p.n_in >> 2u;
        const device float4* g_f4 = reinterpret_cast<const device float4*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device float4* u_f4 = reinterpret_cast<const device float4*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += {lanes}u) {{
            float4 xv = x4[i];
            acc_g += dot(g_f4[i], xv);
            acc_u += dot(u_f4[i], xv);
        }}
    }}
    acc_g = reduce_lanes<{lanes}u>(acc_g);
    acc_u = reduce_lanes<{lanes}u>(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = gelu_tanh_f32(acc_g) * acc_u;
}}
"#
    ));
}

/// Fused `add_rms` (or `add_rms2`) + `l8` GEMV (128 threads = 16 rows/TG for Q/K/V) or
/// `l8` `gate + up + gelu_mul` (256 threads = 32 rows/TG for FFN). `wg.x == 0` writes `x_out`.
fn push_addrms_kernel(s: &mut String, ty: &str, is_gu: bool) {
    let nt = if is_gu { 256usize } else { 128usize };
    let rpt = nt / 8;
    let name = if is_gu { format!("g4_mv_{ty}_gu_addrms") } else { format!("g4_mv_{ty}_addrms") };
    let args = if is_gu {
        r#"    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x_in [[buffer(2)]],
    const device float4* r1 [[buffer(3)]],
    const device float4* w1 [[buffer(4)]],
    const device float4* r2 [[buffer(5)]],
    const device float4* w2 [[buffer(6)]],
    const device float4* w_next [[buffer(7)]],
    device float4* x_out [[buffer(8)]],
    device float* out [[buffer(9)]],
    constant AddRmsMatvecParams& p [[buffer(10)]],"#
    } else {
        r#"    const device uchar* w [[buffer(0)]],
    const device float4* x_in [[buffer(1)]],
    const device float4* r1 [[buffer(2)]],
    const device float4* w1 [[buffer(3)]],
    const device float4* r2 [[buffer(4)]],
    const device float4* w2 [[buffer(5)]],
    const device float4* w_next [[buffer(6)]],
    device float4* x_out [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant AddRmsMatvecParams& p [[buffer(9)]],"#
    };
    let dot_body = if is_gu {
        match ty {
            "q4k" => format!(
                r#"        uint n_blocks = p.n_in >> 8u;
        const device uint4* row_g4 = reinterpret_cast<const device uint4*>(wg_buf + ulong(p.byte_off_a) + ulong(row) * ulong(p.row_bytes));
        const device uint4* row_u4 = reinterpret_cast<const device uint4*>(wu_buf + ulong(p.byte_off_b) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
{}"#,
                q4k_gu_loop(8, "x_sh")
            ),
            "q5k" => format!(
                r#"        uint n_blocks = p.n_in >> 8u;
        const device uint4* row_g4 = reinterpret_cast<const device uint4*>(wg_buf + ulong(p.byte_off_a) + ulong(row) * ulong(p.row_bytes));
        const device uint4* row_u4 = reinterpret_cast<const device uint4*>(wu_buf + ulong(p.byte_off_b) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        const uint m = 0x0f0f0f0fu;
        const uint hm = 0x01010101u;
{}"#,
                q5k_gu_loop(8, "x_sh")
            ),
            "q6k" => format!(
                r#"        uint n_blocks = p.n_in >> 8u;
        ulong row_off_g = ulong(p.byte_off_a) + ulong(row) * ulong(p.row_bytes);
        ulong row_off_u = ulong(p.byte_off_b) + ulong(row) * ulong(p.row_bytes);
{}"#,
                q6k_gu_loop(8, "x_sh")
            ),
            _ => format!(
                r#"        uint n_blocks = p.n_in >> 5u;
        const device uint* g_u32 = reinterpret_cast<const device uint*>(wg_buf + ulong(p.byte_off_a));
        const device uint* u_u32 = reinterpret_cast<const device uint*>(wu_buf + ulong(p.byte_off_b));
        ulong row_off = ulong(row) * ulong(p.row_bytes);
{}"#,
                q8_0_gu_loop(8, "x_sh")
            ),
        }
    } else {
        match ty {
            "q4k" => r#"        uint n_blocks = p.n_in >> 8u;
        const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + ulong(p.byte_off_a) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        uint c = lane >> 1u, sh0 = 2u * c, sh1 = sh0 + 1u;
        if (n_blocks > 0u) {
            uint v0 = 0u, xo = c * 16u + (lane & 1u) * 4u;
            uint4 hdr = row_w4[0u], qv = row_w4[1u + lane];
            for (uint b = 0u; b < n_blocks; ++b, v0 += 9u, xo += 64u) {
                uint4 nhdr = uint4(0u), nqv = uint4(0u);
                if (b + 1u < n_blocks) {
                    nhdr = row_w4[v0 + 9u];
                    nqv = row_w4[v0 + 10u + lane];
                }
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x), dm = float(dd.y);
                uint2 a = q4k_sc_mn(sh0, hdr.y, hdr.z, hdr.w), bb = q4k_sc_mn(sh1, hdr.y, hdr.z, hdr.w);
                float4 xl0 = float4(x_sh[xo]), xl1 = float4(x_sh[xo + 1u]), xl2 = float4(x_sh[xo + 2u]), xl3 = float4(x_sh[xo + 3u]);
                float4 xh0 = float4(x_sh[xo + 8u]), xh1 = float4(x_sh[xo + 9u]), xh2 = float4(x_sh[xo + 10u]), xh3 = float4(x_sh[xo + 11u]);
                float dql = dot(unsigned_bytes(qv.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv.y & 0x0f0f0f0fu), xl1)
                          + dot(unsigned_bytes(qv.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv.w & 0x0f0f0f0fu), xl3);
                float dqh = dot(unsigned_bytes((qv.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv.y >> 4u) & 0x0f0f0f0fu), xh1)
                          + dot(unsigned_bytes((qv.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv.w >> 4u) & 0x0f0f0f0fu), xh3);
                acc += (d * float(a.x)) * dql - (dm * float(a.y)) * dot(xl0 + xl1 + xl2 + xl3, one)
                     + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * dot(xh0 + xh1 + xh2 + xh3, one);
                hdr = nhdr;
                qv = nqv;
            }
        }"#.to_string(),
            "q5k" => r#"        uint n_blocks = p.n_in >> 8u;
        const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + ulong(p.byte_off_a) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        const uint m = 0x0f0f0f0fu, hm = 0x01010101u;
        uint c = lane >> 1u, sh = 2u * c, shh = sh + 1u, hv_off = 1u + (lane & 1u);
        uint v0 = 0u, xo = c * 16u + (lane & 1u) * 4u;
        for (uint b = 0u; b < n_blocks; ++b, v0 += 11u, xo += 64u) {
            uint4 hdr = row_w4[v0], hv = row_w4[v0 + hv_off], qv = row_w4[v0 + 3u + lane];
            half2 dd = as_type<half2>(hdr.x);
            float d = float(dd.x), dm = float(dd.y);
            uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w), bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
            float4 xl0 = float4(x_sh[xo]), xl1 = float4(x_sh[xo + 1u]), xl2 = float4(x_sh[xo + 2u]), xl3 = float4(x_sh[xo + 3u]);
            float4 xh0 = float4(x_sh[xo + 8u]), xh1 = float4(x_sh[xo + 9u]), xh2 = float4(x_sh[xo + 10u]), xh3 = float4(x_sh[xo + 11u]);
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
        }"#.to_string(),
            "q6k" => r#"        uint n_blocks = p.n_in >> 8u;
        ulong row_off = ulong(p.byte_off_a) + ulong(row) * ulong(p.row_bytes);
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
                p0 += dot(q6_bytes((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u)), float4(x_sh[xo + i]));
                p2 += dot(q6_bytes((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u)), float4(x_sh[xo + 8u + i]));
                p4 += dot(q6_bytes(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u)), float4(x_sh[xo + 16u + i]));
                p6 += dot(q6_bytes(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u)), float4(x_sh[xo + 24u + i]));
            }
            acc += ds0 * p0 + ds2 * p2 + ds4 * p4 + ds6 * p6;
        }"#.to_string(),
            _ => r#"        uint n_blocks = p.n_in >> 5u;
        const device uint* w_u32 = reinterpret_cast<const device uint*>(w + ulong(p.byte_off_a));
        ulong row_off = ulong(row) * ulong(p.row_bytes);
        for (uint b_idx = lane; b_idx < n_blocks; b_idx += 8u) {
            ulong b = row_off + ulong(b_idx) * 34ul;
            ulong wb = b >> 2ul;
            bool odd = (b & 2ul) != 0ul;
            uint w0 = w_u32[wb], w1 = w_u32[wb + 1ul], w2 = w_u32[wb + 2ul], w3 = w_u32[wb + 3ul];
            uint w4 = w_u32[wb + 4ul], w5 = w_u32[wb + 5ul], w6 = w_u32[wb + 6ul], w7 = w_u32[wb + 7ul];
            uint w8 = w_u32[wb + 8ul];
            float d = float(as_type<half>(ushort(odd ? (w0 >> 16u) : (w0 & 0xffffu))));
            uint xb = b_idx * 8u;
            float s0 = dot(signed_bytes(odd ? w1 : ((w0 >> 16u) | (w1 << 16u))), float4(x_sh[xb]))
                     + dot(signed_bytes(odd ? w2 : ((w1 >> 16u) | (w2 << 16u))), float4(x_sh[xb + 1u]))
                     + dot(signed_bytes(odd ? w3 : ((w2 >> 16u) | (w3 << 16u))), float4(x_sh[xb + 2u]))
                     + dot(signed_bytes(odd ? w4 : ((w3 >> 16u) | (w4 << 16u))), float4(x_sh[xb + 3u]))
                     + dot(signed_bytes(odd ? w5 : ((w4 >> 16u) | (w5 << 16u))), float4(x_sh[xb + 4u]))
                     + dot(signed_bytes(odd ? w6 : ((w5 >> 16u) | (w6 << 16u))), float4(x_sh[xb + 5u]))
                     + dot(signed_bytes(odd ? w7 : ((w6 >> 16u) | (w7 << 16u))), float4(x_sh[xb + 6u]))
                     + dot(signed_bytes(odd ? w8 : ((w7 >> 16u) | (w8 << 16u))), float4(x_sh[xb + 7u]));
            acc += d * s0;
        }"#.to_string(),
        }
    };
    let acc_decl = if is_gu { "float acc_g = 0.0f, acc_u = 0.0f;" } else { "float acc = 0.0f;" };
    let reduce_out = if is_gu {
        r#"    acc_g = reduce_lanes<8u>(acc_g);
    acc_u = reduce_lanes<8u>(acc_u);
    if (valid && lane == 0u) out[p.out_off + row] = gelu_tanh_f32(acc_g) * acc_u;"#
    } else {
        r#"    acc = reduce_lanes<8u>(acc);
    if (valid && lane == 0u) out[p.out_off + row] = acc;"#
    };
    let smem_sz = 8;
    s.push_str(&format!(
        r#"
kernel void {name}(
{args}
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane_sg [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{{
    threadgroup half4 x_sh[1024];
    threadgroup float smem[{smem_sz}];
    bool write_x = (wg.x == 0u) && ((p.flags & 2u) != 0u);
    load_x_addrms<{nt}u>(x_in, r1, w1, r2, w2, w_next, x_out, x_sh, smem,
                         p.n_in, p.eps, p.post_eps, p.scale, p.flags, write_x, tid, lane_sg, sg);
    uint sub = tid >> 3u;
    uint lane = tid & 7u;
    uint row = wg.x * {rpt}u + sub;
    bool valid = (row < p.n_out);
    {acc_decl}
    if (valid) {{
{dot_body}
    }}
{reduce_out}
}}
"#
    ));
}

/// Multi-row batched matvec kernels (`m >= 2`): each weight block is loaded and unpacked ONCE
/// across up to 8 activation rows (`nr = min(8, n_rows - wg.z * 8)`), eliminating the
/// `GEMM_MIN_ROWS = 8` cliff on `m = 5` speculative verify and small prefill chunks.
const MSL_BATCH_MATVECS: &str = r#"
kernel void g4_mv_q4k_batch(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n_blocks = p.n_in >> 8u;
        uint n_items = n_blocks * 8u;
        uint stride4 = p.n_in >> 2u;
        const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        for (uint it = lane; it < n_items; it += 16u) {
            uint b = it >> 3u;
            uint j = it & 7u;
            uint v0 = b * 9u;
            uint4 hdr = row_w4[v0];
            uint4 qv = row_w4[v0 + 1u + j];
            half2 dd = as_type<half2>(hdr.x);
            float d = float(dd.x);
            float dm = float(dd.y);
            uint c = j >> 1u;
            uint2 a = q4k_sc_mn(2u * c, hdr.y, hdr.z, hdr.w);
            uint2 bb = q4k_sc_mn(2u * c + 1u, hdr.y, hdr.z, hdr.w);
            float kl = d * float(a.x), ml = dm * float(a.y);
            float kh = d * float(bb.x), mh = dm * float(bb.y);
            float4 ql0 = unsigned_bytes(qv.x & 0x0f0f0f0fu);
            float4 ql1 = unsigned_bytes(qv.y & 0x0f0f0f0fu);
            float4 ql2 = unsigned_bytes(qv.z & 0x0f0f0f0fu);
            float4 ql3 = unsigned_bytes(qv.w & 0x0f0f0f0fu);
            float4 qh0 = unsigned_bytes((qv.x >> 4u) & 0x0f0f0f0fu);
            float4 qh1 = unsigned_bytes((qv.y >> 4u) & 0x0f0f0f0fu);
            float4 qh2 = unsigned_bytes((qv.z >> 4u) & 0x0f0f0f0fu);
            float4 qh3 = unsigned_bytes((qv.w >> 4u) & 0x0f0f0f0fu);
            uint xo_base = b * 64u + c * 16u + (j & 1u) * 4u;
            for (uint r = 0u; r < nr; ++r) {
                uint xo = (r0 + r) * stride4 + xo_base;
                float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
                float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
                float dql = dot(ql0, xl0) + dot(ql1, xl1) + dot(ql2, xl2) + dot(ql3, xl3);
                float dqh = dot(qh0, xh0) + dot(qh1, xh1) + dot(qh2, xh2) + dot(qh3, xh3);
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                acc[r] += kl * dql - ml * sxl + kh * dqh - mh * sxh;
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float v = reduce_lanes<16u>(acc[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = v;
    }
}

kernel void g4_mv_q5k_batch(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n_blocks = p.n_in >> 8u;
        uint n_items = n_blocks * 8u;
        uint stride4 = p.n_in >> 2u;
        const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        const uint m = 0x0f0f0f0fu;
        const uint hm = 0x01010101u;
        for (uint it = lane; it < n_items; it += 16u) {
            uint b = it >> 3u;
            uint j = it & 7u;
            uint v0 = b * 11u;
            uint4 hdr = row_w4[v0];
            uint4 hv = row_w4[v0 + 1u + (j & 1u)];
            uint4 qv = row_w4[v0 + 3u + j];
            half2 dd = as_type<half2>(hdr.x);
            float d = float(dd.x);
            float dm = float(dd.y);
            uint c = j >> 1u;
            uint sh = 2u * c;
            uint shh = sh + 1u;
            uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w);
            uint2 bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
            float kl = d * float(a.x), ml = dm * float(a.y);
            float kh = d * float(bb.x), mh = dm * float(bb.y);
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
                float dql = dot(ql0, xl0) + dot(ql1, xl1) + dot(ql2, xl2) + dot(ql3, xl3);
                float dqh = dot(qh0, xh0) + dot(qh1, xh1) + dot(qh2, xh2) + dot(qh3, xh3);
                float sxl = dot(xl0 + xl1 + xl2 + xl3, one);
                float sxh = dot(xh0 + xh1 + xh2 + xh3, one);
                acc[r] += kl * dql - ml * sxl + kh * dqh - mh * sxh;
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float v = reduce_lanes<16u>(acc[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = v;
    }
}

kernel void g4_mv_q6k_batch(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n_blocks = p.n_in >> 8u;
        uint n_items = n_blocks * 4u;
        uint stride4 = p.n_in >> 2u;
        ulong row_off = ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes);
        for (uint it = lane; it < n_items; it += 16u) {
            uint b_idx = it >> 2u;
            uint j = it & 3u;
            ulong b = row_off + ulong(b_idx) * 210ul;
            uint half_idx = j >> 1u;
            uint is_idx = j & 1u;
            float d = load_f16_2b(w, b + 208ul);
            const device char* sc_ptr = reinterpret_cast<const device char*>(w + b + 192ul + ulong(half_idx) * 8ul);
            float ds0 = d * float(sc_ptr[is_idx + 0u]);
            float ds2 = d * float(sc_ptr[is_idx + 2u]);
            float ds4 = d * float(sc_ptr[is_idx + 4u]);
            float ds6 = d * float(sc_ptr[is_idx + 6u]);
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
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float v = reduce_lanes<16u>(acc[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = v;
    }
}

kernel void g4_mv_q8_0_batch(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n_blocks = p.n_in >> 5u;
        uint stride4 = p.n_in >> 2u;
        const device uint* w_u32 = reinterpret_cast<const device uint*>(w + ulong(p.byte_off));
        ulong row_off = ulong(row) * ulong(p.row_bytes);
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
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float v = reduce_lanes<16u>(acc[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = v;
    }
}

kernel void g4_mv_bf16_batch(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n4 = p.n_in >> 2u;
        const device uint* row_u = reinterpret_cast<const device uint*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += 16u) {
            uint w0 = row_u[i * 2u];
            uint w1 = row_u[i * 2u + 1u];
            float4 q = float4(
                as_type<float>((w0 & 0xffffu) << 16u),
                as_type<float>(w0 & 0xffff0000u),
                as_type<float>((w1 & 0xffffu) << 16u),
                as_type<float>(w1 & 0xffff0000u));
            for (uint r = 0u; r < nr; ++r) {
                acc[r] += dot(q, x4[(r0 + r) * n4 + i]);
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float v = reduce_lanes<16u>(acc[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = v;
    }
}

kernel void g4_mv_f16_batch(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n4 = p.n_in >> 2u;
        const device uint* row_u = reinterpret_cast<const device uint*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += 16u) {
            half2 h0 = as_type<half2>(row_u[i * 2u]);
            half2 h1 = as_type<half2>(row_u[i * 2u + 1u]);
            float4 q = float4(h0.x, h0.y, h1.x, h1.y);
            for (uint r = 0u; r < nr; ++r) {
                acc[r] += dot(q, x4[(r0 + r) * n4 + i]);
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float v = reduce_lanes<16u>(acc[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = v;
    }
}

kernel void g4_mv_f32_batch(
    const device uchar* w [[buffer(0)]],
    const device float4* x4 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatvecParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u;
    uint lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u;
    uint nr = min(8u, p.n_rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n4 = p.n_in >> 2u;
        const device float4* row_f4 = reinterpret_cast<const device float4*>(w + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += 16u) {
            float4 q = row_f4[i];
            for (uint r = 0u; r < nr; ++r) {
                acc[r] += dot(q, x4[(r0 + r) * n4 + i]);
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float v = reduce_lanes<16u>(acc[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = v;
    }
}

kernel void g4_mv_f32_scalar(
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
    if (valid && lane == 0u) out[p.out_off + row] = acc;
}

kernel void g4_mv_f32_scalar_batch(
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
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = v;
    }
}
"#;

const MSL_BATCH_GATE_UP: &str = r#"
kernel void g4_mv_q4k_gu_batch(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x4 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u, lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u, nr = min(8u, p.n_rows - r0);
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n_blocks = p.n_in >> 8u, n_items = n_blocks * 8u, stride4 = p.n_in >> 2u;
        const device uint4* row_g4 = reinterpret_cast<const device uint4*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device uint4* row_u4 = reinterpret_cast<const device uint4*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        for (uint it = lane; it < n_items; it += 16u) {
            uint b = it >> 3u, j = it & 7u, v0 = b * 9u, c = j >> 1u;
            uint xo_base = b * 64u + c * 16u + (j & 1u) * 4u;
            for (uint pass = 0u; pass < 2u; ++pass) {
                const device uint4* rw = (pass == 0u) ? row_g4 : row_u4;
                uint4 hdr = rw[v0], qv = rw[v0 + 1u + j];
                half2 dd = as_type<half2>(hdr.x);
                float d = float(dd.x), dm = float(dd.y);
                uint2 a = q4k_sc_mn(2u * c, hdr.y, hdr.z, hdr.w);
                uint2 bb = q4k_sc_mn(2u * c + 1u, hdr.y, hdr.z, hdr.w);
                float kl = d * float(a.x), ml = dm * float(a.y);
                float kh = d * float(bb.x), mh = dm * float(bb.y);
                float4 ql0 = unsigned_bytes(qv.x & 0x0f0f0f0fu), ql1 = unsigned_bytes(qv.y & 0x0f0f0f0fu);
                float4 ql2 = unsigned_bytes(qv.z & 0x0f0f0f0fu), ql3 = unsigned_bytes(qv.w & 0x0f0f0f0fu);
                float4 qh0 = unsigned_bytes((qv.x >> 4u) & 0x0f0f0f0fu), qh1 = unsigned_bytes((qv.y >> 4u) & 0x0f0f0f0fu);
                float4 qh2 = unsigned_bytes((qv.z >> 4u) & 0x0f0f0f0fu), qh3 = unsigned_bytes((qv.w >> 4u) & 0x0f0f0f0fu);
                for (uint r = 0u; r < nr; ++r) {
                    uint xo = (r0 + r) * stride4 + xo_base;
                    float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
                    float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
                    float v = kl * (dot(ql0, xl0) + dot(ql1, xl1) + dot(ql2, xl2) + dot(ql3, xl3))
                            - ml * dot(xl0 + xl1 + xl2 + xl3, one)
                            + kh * (dot(qh0, xh0) + dot(qh1, xh1) + dot(qh2, xh2) + dot(qh3, xh3))
                            - mh * dot(xh0 + xh1 + xh2 + xh3, one);
                    if (pass == 0u) acc_g[r] += v; else acc_u[r] += v;
                }
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float vg = reduce_lanes<16u>(acc_g[r]);
        float vu = reduce_lanes<16u>(acc_u[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = gelu_tanh_f32(vg) * vu;
    }
}

kernel void g4_mv_q5k_gu_batch(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x4 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u, lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u, nr = min(8u, p.n_rows - r0);
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n_blocks = p.n_in >> 8u, n_items = n_blocks * 8u, stride4 = p.n_in >> 2u;
        const device uint4* row_g4 = reinterpret_cast<const device uint4*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device uint4* row_u4 = reinterpret_cast<const device uint4*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        const uint m = 0x0f0f0f0fu, hm = 0x01010101u;
        for (uint it = lane; it < n_items; it += 16u) {
            uint b = it >> 3u, j = it & 7u, v0 = b * 11u, c = j >> 1u;
            uint sh = 2u * c, shh = sh + 1u;
            uint xo_base = b * 64u + c * 16u + (j & 1u) * 4u;
            for (uint pass = 0u; pass < 2u; ++pass) {
                const device uint4* rw = (pass == 0u) ? row_g4 : row_u4;
                uint4 hdr = rw[v0], hv = rw[v0 + 1u + (j & 1u)], qv = rw[v0 + 3u + j];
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
                for (uint r = 0u; r < nr; ++r) {
                    uint xo = (r0 + r) * stride4 + xo_base;
                    float4 xl0 = x4[xo], xl1 = x4[xo + 1u], xl2 = x4[xo + 2u], xl3 = x4[xo + 3u];
                    float4 xh0 = x4[xo + 8u], xh1 = x4[xo + 9u], xh2 = x4[xo + 10u], xh3 = x4[xo + 11u];
                    float v = kl * (dot(ql0, xl0) + dot(ql1, xl1) + dot(ql2, xl2) + dot(ql3, xl3))
                            - ml * dot(xl0 + xl1 + xl2 + xl3, one)
                            + kh * (dot(qh0, xh0) + dot(qh1, xh1) + dot(qh2, xh2) + dot(qh3, xh3))
                            - mh * dot(xh0 + xh1 + xh2 + xh3, one);
                    if (pass == 0u) acc_g[r] += v; else acc_u[r] += v;
                }
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float vg = reduce_lanes<16u>(acc_g[r]);
        float vu = reduce_lanes<16u>(acc_u[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = gelu_tanh_f32(vg) * vu;
    }
}

kernel void g4_mv_q6k_gu_batch(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x4 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u, lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u, nr = min(8u, p.n_rows - r0);
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n_blocks = p.n_in >> 8u, n_items = n_blocks * 4u, stride4 = p.n_in >> 2u;
        ulong row_off_g = ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes);
        ulong row_off_u = ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes);
        for (uint it = lane; it < n_items; it += 16u) {
            uint b_idx = it >> 2u, j = it & 3u, half_idx = j >> 1u, is_idx = j & 1u;
            uint xo_base = b_idx * 64u + half_idx * 32u + is_idx * 4u;
            for (uint pass = 0u; pass < 2u; ++pass) {
                const device uchar* wb = (pass == 0u) ? wg_buf : wu_buf;
                ulong b = ((pass == 0u) ? row_off_g : row_off_u) + ulong(b_idx) * 210ul;
                float d = load_f16_2b(wb, b + 208ul);
                const device char* sc_ptr = reinterpret_cast<const device char*>(wb + b + 192ul + ulong(half_idx) * 8ul);
                float ds0 = d * float(sc_ptr[is_idx + 0u]), ds2 = d * float(sc_ptr[is_idx + 2u]);
                float ds4 = d * float(sc_ptr[is_idx + 4u]), ds6 = d * float(sc_ptr[is_idx + 6u]);
                ulong ql_base = b + ulong(half_idx) * 64ul + ulong(is_idx) * 16ul;
                ulong qh_base = b + 128ul + ulong(half_idx) * 32ul + ulong(is_idx) * 16ul;
                for (uint i = 0u; i < 4u; ++i) {
                    uint ql0 = load_u32_2b(wb, ql_base + ulong(i) * 4ul);
                    uint ql32 = load_u32_2b(wb, ql_base + 32ul + ulong(i) * 4ul);
                    uint qhw = load_u32_2b(wb, qh_base + ulong(i) * 4ul);
                    float4 q1 = ds0 * q6_bytes((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u));
                    float4 q2 = ds2 * q6_bytes((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u));
                    float4 q3 = ds4 * q6_bytes(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u));
                    float4 q4 = ds6 * q6_bytes(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u));
                    for (uint r = 0u; r < nr; ++r) {
                        uint xo = (r0 + r) * stride4 + xo_base + i;
                        float v = dot(q1, x4[xo]) + dot(q2, x4[xo + 8u]) + dot(q3, x4[xo + 16u]) + dot(q4, x4[xo + 24u]);
                        if (pass == 0u) acc_g[r] += v; else acc_u[r] += v;
                    }
                }
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float vg = reduce_lanes<16u>(acc_g[r]);
        float vu = reduce_lanes<16u>(acc_u[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = gelu_tanh_f32(vg) * vu;
    }
}

kernel void g4_mv_q8_0_gu_batch(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x4 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u, lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u, nr = min(8u, p.n_rows - r0);
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n_blocks = p.n_in >> 5u, stride4 = p.n_in >> 2u;
        const device uint* g_u32 = reinterpret_cast<const device uint*>(wg_buf + ulong(p.byte_off_g));
        const device uint* u_u32 = reinterpret_cast<const device uint*>(wu_buf + ulong(p.byte_off_u));
        ulong row_off = ulong(row) * ulong(p.row_bytes);
        for (uint b_idx = lane; b_idx < n_blocks; b_idx += 16u) {
            ulong b = row_off + ulong(b_idx) * 34ul;
            ulong wb = b >> 2ul;
            bool odd = (b & 2ul) != 0ul;
            uint xb_base = b_idx * 8u;
            for (uint pass = 0u; pass < 2u; ++pass) {
                const device uint* w_u32 = (pass == 0u) ? g_u32 : u_u32;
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
                for (uint r = 0u; r < nr; ++r) {
                    uint xb = (r0 + r) * stride4 + xb_base;
                    float v = dot(q0, x4[xb]) + dot(q1, x4[xb + 1u]) + dot(q2, x4[xb + 2u]) + dot(q3, x4[xb + 3u])
                            + dot(q4, x4[xb + 4u]) + dot(q5, x4[xb + 5u]) + dot(q6, x4[xb + 6u]) + dot(q7, x4[xb + 7u]);
                    if (pass == 0u) acc_g[r] += v; else acc_u[r] += v;
                }
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float vg = reduce_lanes<16u>(acc_g[r]);
        float vu = reduce_lanes<16u>(acc_u[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = gelu_tanh_f32(vg) * vu;
    }
}

kernel void g4_mv_bf16_gu_batch(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x4 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u, lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u, nr = min(8u, p.n_rows - r0);
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n4 = p.n_in >> 2u;
        const device uint* g_u = reinterpret_cast<const device uint*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device uint* u_u = reinterpret_cast<const device uint*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += 16u) {
            uint g0 = g_u[i * 2u], g1 = g_u[i * 2u + 1u];
            uint u0 = u_u[i * 2u], u1 = u_u[i * 2u + 1u];
            float4 qg = float4(as_type<float>((g0 & 0xffffu) << 16u), as_type<float>(g0 & 0xffff0000u),
                               as_type<float>((g1 & 0xffffu) << 16u), as_type<float>(g1 & 0xffff0000u));
            float4 qu = float4(as_type<float>((u0 & 0xffffu) << 16u), as_type<float>(u0 & 0xffff0000u),
                               as_type<float>((u1 & 0xffffu) << 16u), as_type<float>(u1 & 0xffff0000u));
            for (uint r = 0u; r < nr; ++r) {
                float4 xv = x4[(r0 + r) * n4 + i];
                acc_g[r] += dot(qg, xv);
                acc_u[r] += dot(qu, xv);
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float vg = reduce_lanes<16u>(acc_g[r]);
        float vu = reduce_lanes<16u>(acc_u[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = gelu_tanh_f32(vg) * vu;
    }
}

kernel void g4_mv_f16_gu_batch(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x4 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u, lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u, nr = min(8u, p.n_rows - r0);
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n4 = p.n_in >> 2u;
        const device uint* g_u = reinterpret_cast<const device uint*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device uint* u_u = reinterpret_cast<const device uint*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += 16u) {
            half2 g0 = as_type<half2>(g_u[i * 2u]), g1 = as_type<half2>(g_u[i * 2u + 1u]);
            half2 u0 = as_type<half2>(u_u[i * 2u]), u1 = as_type<half2>(u_u[i * 2u + 1u]);
            float4 qg = float4(g0.x, g0.y, g1.x, g1.y);
            float4 qu = float4(u0.x, u0.y, u1.x, u1.y);
            for (uint r = 0u; r < nr; ++r) {
                float4 xv = x4[(r0 + r) * n4 + i];
                acc_g[r] += dot(qg, xv);
                acc_u[r] += dot(qu, xv);
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float vg = reduce_lanes<16u>(acc_g[r]);
        float vu = reduce_lanes<16u>(acc_u[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = gelu_tanh_f32(vg) * vu;
    }
}

kernel void g4_mv_f32_gu_batch(
    const device uchar* wg_buf [[buffer(0)]],
    const device uchar* wu_buf [[buffer(1)]],
    const device float4* x4 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sub = tid >> 4u, lane = tid & 15u;
    uint row = wg.x * 8u + sub;
    bool valid = (row < p.n_out);
    uint r0 = wg.z * 8u, nr = min(8u, p.n_rows - r0);
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint n4 = p.n_in >> 2u;
        const device float4* g_f4 = reinterpret_cast<const device float4*>(wg_buf + ulong(p.byte_off_g) + ulong(row) * ulong(p.row_bytes));
        const device float4* u_f4 = reinterpret_cast<const device float4*>(wu_buf + ulong(p.byte_off_u) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < n4; i += 16u) {
            float4 qg = g_f4[i], qu = u_f4[i];
            for (uint r = 0u; r < nr; ++r) {
                float4 xv = x4[(r0 + r) * n4 + i];
                acc_g[r] += dot(qg, xv);
                acc_u[r] += dot(qu, xv);
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        float vg = reduce_lanes<16u>(acc_g[r]);
        float vu = reduce_lanes<16u>(acc_u[r]);
        if (valid && lane == 0u) out[ulong(p.out_off) + ulong(r0 + r) * ulong(p.n_out) + ulong(row)] = gelu_tanh_f32(vg) * vu;
    }
}
"#;

/// Apple Silicon `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8` matrix-unit
/// batched decode and prefill kernels (`m >= 2`).
///
/// Follows llama.cpp `kernel_mul_mm`: weights stay in raw GGUF AoS layout (zero repack) and are
/// dequantized directly to `half` in `threadgroup` memory (applying `d * sc` and `-dm * mn` in FP32
/// before converting to `half`); activations are cast directly to `half` (clamped to FP16 max to
/// guard outliers). `simdgroup_float8x8` accumulators stay purely in registers across the entire
/// K-loop with zero `simdgroup_store` or `simdgroup_barrier` inside the MV K-loop, and results are
/// written out once after the loop (direct device `simdgroup_store` on full tiles).
const MSL_SG_MMA_DEFS: &str = r#"
// Unpack 8 bytes (w0, w1) into exact integer halfs offset by `offset`, apply `fma(dl, val, neg_ml)`
// in FP32, and store 8 `half`s to 16-byte-aligned `dst`.
// offset: 1024.0h -> [0,255], 1056.0h -> [-32,31], 1152.0h -> [-128,127].
inline void mma_dequant_u8_h8(
    uint w0,
    uint w1,
    half offset,
    float dl,
    float neg_ml,
    threadgroup half* dst)
{
    half2 e0 = as_type<half2>((w0 & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    half2 o0 = as_type<half2>(((w0 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    half2 e1 = as_type<half2>((w1 & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    half2 o1 = as_type<half2>(((w1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(dst);
    d2[0] = half2(half(fma(dl, float(e0.x), neg_ml)), half(fma(dl, float(o0.x), neg_ml)));
    d2[1] = half2(half(fma(dl, float(e0.y), neg_ml)), half(fma(dl, float(o0.y), neg_ml)));
    d2[2] = half2(half(fma(dl, float(e1.x), neg_ml)), half(fma(dl, float(o1.x), neg_ml)));
    d2[3] = half2(half(fma(dl, float(e1.y), neg_ml)), half(fma(dl, float(o1.y), neg_ml)));
}

inline void mma_zero_h8(threadgroup half* dst) {
    threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(dst);
    d2[0] = half2(0.0h);
    d2[1] = half2(0.0h);
    d2[2] = half2(0.0h);
    d2[3] = half2(0.0h);
}

template <uint M_TILES, uint K_TILE, bool SPLIT_K>
inline void mma_stage_xs(
    const device float4* x4,
    uint n4,
    uint r0,
    uint nr,
    uint ch,
    uint tid,
    threadgroup half* xs)
{
    const uint K4 = K_TILE >> 2u;
    const uint M_TILE = M_TILES * 8u;
    const uint K_SPLITS = SPLIT_K ? 2u : 1u;
    const uint N_VEC = K_SPLITS * M_TILE * K4;
    uint k4_ch = ch * K4;
    for (uint idx = tid; idx < N_VEC; idx += 128u) {
        uint xc4 = idx & (K4 - 1u);
        uint row_all = idx / K4;
        uint ks_i = SPLIT_K ? (row_all / M_TILE) : 0u;
        uint xr = SPLIT_K ? (row_all - ks_i * M_TILE) : row_all;
        uint k4 = k4_ch + ks_i * K4 + xc4;
        float4 v = (xr < nr && k4 < n4)
            ? x4[ulong(r0 + xr) * ulong(n4) + ulong(k4)]
            : float4(0.0f);
        float4 vc = clamp(v, -65504.0f, 65504.0f);
        threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(xs + idx * 4u);
        d2[0] = half2(half(vc.x), half(vc.y));
        d2[1] = half2(half(vc.z), half(vc.w));
    }
}

inline void mma_load_q4k_chunk(
    const device uchar* w,
    uint byte_off,
    uint row_bytes,
    uint n_out,
    uint n0_sg,
    uint my_ch,
    uint sg,
    uint lane,
    threadgroup half* ws_sg)
{
    uint r = lane >> 2u;
    uint t = lane & 3u;
    uint row = n0_sg + r;
    bool valid = (row < n_out);
    uint b = my_ch >> 2u;
    uint c = my_ch & 3u;
    uint v0 = b * 9u;
    uint2 qv2 = uint2(0u);
    float dl_l = 0.0f, neg_ml_l = 0.0f, dl_h = 0.0f, neg_ml_h = 0.0f;
    if (valid) {
        const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + ulong(byte_off) + ulong(row) * ulong(row_bytes));
        const device uint2* qs2 = reinterpret_cast<const device uint2*>(row_w4 + v0 + 1u + 2u * c);
        qv2 = qs2[t];
        if (t == 0u) {
            uint4 hdr = row_w4[v0];
            half2 dd = as_type<half2>(hdr.x);
            float d = float(dd.x), dm = float(dd.y);
            uint2 a = q4k_sc_mn(2u * c, hdr.y, hdr.z, hdr.w);
            uint2 bb = q4k_sc_mn(2u * c + 1u, hdr.y, hdr.z, hdr.w);
            dl_l = d * float(a.x);
            neg_ml_l = -dm * float(a.y);
            dl_h = d * float(bb.x);
            neg_ml_h = -dm * float(bb.y);
        }
    }
    ushort leader = ushort(r * 4u);
    dl_l = simd_shuffle(dl_l, leader);
    neg_ml_l = simd_shuffle(neg_ml_l, leader);
    dl_h = simd_shuffle(dl_h, leader);
    neg_ml_h = simd_shuffle(neg_ml_h, leader);
    threadgroup half* ws_row_l = ws_sg + sg * 512u + r * 64u + t * 8u;
    threadgroup half* ws_row_h = ws_row_l + 32u;
    if (valid) {
        mma_dequant_u8_h8(qv2.x & 0x0f0f0f0fu, qv2.y & 0x0f0f0f0fu, 1024.0h, dl_l, neg_ml_l, ws_row_l);
        mma_dequant_u8_h8((qv2.x >> 4u) & 0x0f0f0f0fu, (qv2.y >> 4u) & 0x0f0f0f0fu, 1024.0h, dl_h, neg_ml_h, ws_row_h);
    } else {
        mma_zero_h8(ws_row_l);
        mma_zero_h8(ws_row_h);
    }
}

inline void mma_load_q5k_chunk(
    const device uchar* w,
    uint byte_off,
    uint row_bytes,
    uint n_out,
    uint n0_sg,
    uint my_ch,
    uint sg,
    uint lane,
    threadgroup half* ws_sg)
{
    const uint m = 0x0f0f0f0fu;
    const uint hm = 0x01010101u;
    uint r = lane >> 2u;
    uint t = lane & 3u;
    uint row = n0_sg + r;
    bool valid = (row < n_out);
    uint b = my_ch >> 2u;
    uint c = my_ch & 3u;
    uint sh = 2u * c;
    uint shh = sh + 1u;
    uint v0 = b * 11u;
    uint2 qv2 = uint2(0u), hv2 = uint2(0u);
    float dl_l = 0.0f, neg_ml_l = 0.0f, dl_h = 0.0f, neg_ml_h = 0.0f;
    if (valid) {
        const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w + ulong(byte_off) + ulong(row) * ulong(row_bytes));
        const device uint2* hv_u2 = reinterpret_cast<const device uint2*>(row_w4 + v0 + 1u);
        const device uint2* qs2 = reinterpret_cast<const device uint2*>(row_w4 + v0 + 3u + 2u * c);
        hv2 = hv_u2[t];
        qv2 = qs2[t];
        if (t == 0u) {
            uint4 hdr = row_w4[v0];
            half2 dd = as_type<half2>(hdr.x);
            float d = float(dd.x), dm = float(dd.y);
            uint2 a = q4k_sc_mn(sh, hdr.y, hdr.z, hdr.w);
            uint2 bb = q4k_sc_mn(shh, hdr.y, hdr.z, hdr.w);
            dl_l = d * float(a.x);
            neg_ml_l = -dm * float(a.y);
            dl_h = d * float(bb.x);
            neg_ml_h = -dm * float(bb.y);
        }
    }
    ushort leader = ushort(r * 4u);
    dl_l = simd_shuffle(dl_l, leader);
    neg_ml_l = simd_shuffle(neg_ml_l, leader);
    dl_h = simd_shuffle(dl_h, leader);
    neg_ml_h = simd_shuffle(neg_ml_h, leader);
    threadgroup half* ws_row_l = ws_sg + sg * 512u + r * 64u + t * 8u;
    threadgroup half* ws_row_h = ws_row_l + 32u;
    if (valid) {
        mma_dequant_u8_h8(
            (qv2.x & m) | (((hv2.x >> sh) & hm) << 4u),
            (qv2.y & m) | (((hv2.y >> sh) & hm) << 4u),
            1024.0h, dl_l, neg_ml_l, ws_row_l);
        mma_dequant_u8_h8(
            ((qv2.x >> 4u) & m) | (((hv2.x >> shh) & hm) << 4u),
            ((qv2.y >> 4u) & m) | (((hv2.y >> shh) & hm) << 4u),
            1024.0h, dl_h, neg_ml_h, ws_row_h);
    } else {
        mma_zero_h8(ws_row_l);
        mma_zero_h8(ws_row_h);
    }
}

inline void mma_load_q6k_chunk(
    const device uchar* w,
    uint byte_off,
    uint row_bytes,
    uint n_out,
    uint n0_sg,
    uint my_ch,
    uint sg,
    uint lane,
    threadgroup half* ws_sg)
{
    uint r = lane >> 2u;
    uint t = lane & 3u;
    uint row = n0_sg + r;
    bool valid = (row < n_out);
    uint b = my_ch >> 3u;
    uint q = my_ch & 7u;
    uint half_idx = q >> 2u;
    uint quarter = q & 3u;
    uint ql_shift = (quarter >= 2u) ? 4u : 0u;
    uint qh_shift = quarter * 2u;
    threadgroup half* ws_row = ws_sg + sg * 256u + r * 32u + t * 8u;
    if (valid) {
        ulong blk = ulong(byte_off) + ulong(row) * ulong(row_bytes) + ulong(b) * 210ul;
        ulong ql_base = blk + ulong(half_idx) * 64ul + ((quarter & 1u) ? 32ul : 0ul);
        ulong qh_base = blk + 128ul + ulong(half_idx) * 32ul;
        uint ql0 = load_u32_2b(w, ql_base + ulong(t) * 8ul);
        uint ql1 = load_u32_2b(w, ql_base + ulong(t) * 8ul + 4ul);
        uint qh0 = load_u32_2b(w, qh_base + ulong(t) * 8ul);
        uint qh1 = load_u32_2b(w, qh_base + ulong(t) * 8ul + 4ul);
        uint u0 = ((ql0 >> ql_shift) & 0x0f0f0f0fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4u);
        uint u1 = ((ql1 >> ql_shift) & 0x0f0f0f0fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4u);
        float d = load_f16_2b(w, blk + 208ul);
        const device char* sc_ptr = reinterpret_cast<const device char*>(w + blk + 192ul + ulong(half_idx) * 8ul);
        float sc = d * float(sc_ptr[quarter * 2u + (t >> 1u)]);
        mma_dequant_u8_h8(u0, u1, 1056.0h, sc, 0.0f, ws_row);
    } else {
        mma_zero_h8(ws_row);
    }
}

inline void mma_load_q8_0_chunk(
    const device uchar* w,
    uint byte_off,
    uint row_bytes,
    uint n_out,
    uint n0_sg,
    uint my_b,
    uint n_blocks,
    uint sg,
    uint lane,
    threadgroup half* ws_sg)
{
    uint r = lane >> 2u;
    uint t = lane & 3u;
    uint row = n0_sg + r;
    bool valid = (row < n_out) && (my_b < n_blocks);
    uint u0 = 0u, u1 = 0u;
    float d = 0.0f;
    if (valid) {
        const device uint* w_u32 = reinterpret_cast<const device uint*>(w + ulong(byte_off));
        ulong blk = ulong(row) * ulong(row_bytes) + ulong(my_b) * 34ul;
        ulong wb = blk >> 2ul;
        bool odd = (blk & 2ul) != 0ul;
        uint w_a = w_u32[wb + ulong(t) * 2ul];
        uint w_b = w_u32[wb + ulong(t) * 2ul + 1ul];
        uint w_c = w_u32[wb + ulong(t) * 2ul + 2ul];
        u0 = (odd ? w_b : ((w_a >> 16u) | (w_b << 16u))) ^ 0x80808080u;
        u1 = (odd ? w_c : ((w_b >> 16u) | (w_c << 16u))) ^ 0x80808080u;
        if (t == 0u) {
            d = float(as_type<half>(ushort(odd ? (w_a >> 16u) : (w_a & 0xffffu))));
        }
    }
    d = simd_shuffle(d, ushort(r * 4u));
    threadgroup half* ws_row = ws_sg + sg * 256u + r * 32u + t * 8u;
    if (valid) {
        mma_dequant_u8_h8(u0, u1, 1152.0h, d, 0.0f, ws_row);
    } else {
        mma_zero_h8(ws_row);
    }
}

inline void mma_load_bf16_chunk(
    const device uchar* w,
    uint byte_off,
    uint row_bytes,
    uint n_out,
    uint n_in,
    uint n0_sg,
    uint my_ch,
    uint sg,
    uint lane,
    threadgroup half* ws_sg)
{
    uint r = lane >> 2u;
    uint t = lane & 3u;
    uint row = n0_sg + r;
    bool r_valid = (row < n_out);
    uint k_base = my_ch * 32u + t * 8u;
    threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(ws_sg + sg * 256u + r * 32u + t * 8u);
    if (r_valid && k_base < n_in) {
        const device uint* row_u = reinterpret_cast<const device uint*>(w + ulong(byte_off) + ulong(row) * ulong(row_bytes));
        uint u0 = k_base >> 1u;
        uint w0 = row_u[u0], w1 = row_u[u0 + 1u];
        float4 wf0 = clamp(float4(
            as_type<float>((w0 & 0xffffu) << 16u), as_type<float>(w0 & 0xffff0000u),
            as_type<float>((w1 & 0xffffu) << 16u), as_type<float>(w1 & 0xffff0000u)),
            -65504.0f, 65504.0f);
        d2[0] = half2(half(wf0.x), half(wf0.y));
        d2[1] = half2(half(wf0.z), half(wf0.w));
        if (k_base + 4u < n_in) {
            uint w2 = row_u[u0 + 2u], w3 = row_u[u0 + 3u];
            float4 wf1 = clamp(float4(
                as_type<float>((w2 & 0xffffu) << 16u), as_type<float>(w2 & 0xffff0000u),
                as_type<float>((w3 & 0xffffu) << 16u), as_type<float>(w3 & 0xffff0000u)),
                -65504.0f, 65504.0f);
            d2[2] = half2(half(wf1.x), half(wf1.y));
            d2[3] = half2(half(wf1.z), half(wf1.w));
        } else {
            d2[2] = half2(0.0h);
            d2[3] = half2(0.0h);
        }
    } else {
        d2[0] = half2(0.0h);
        d2[1] = half2(0.0h);
        d2[2] = half2(0.0h);
        d2[3] = half2(0.0h);
    }
}

inline void mma_load_f16_chunk(
    const device uchar* w,
    uint byte_off,
    uint row_bytes,
    uint n_out,
    uint n_in,
    uint n0_sg,
    uint my_ch,
    uint sg,
    uint lane,
    threadgroup half* ws_sg)
{
    uint r = lane >> 2u;
    uint t = lane & 3u;
    uint row = n0_sg + r;
    bool r_valid = (row < n_out);
    uint k_base = my_ch * 32u + t * 8u;
    threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(ws_sg + sg * 256u + r * 32u + t * 8u);
    if (r_valid && k_base < n_in) {
        const device uint* row_u = reinterpret_cast<const device uint*>(w + ulong(byte_off) + ulong(row) * ulong(row_bytes));
        uint u0 = k_base >> 1u;
        d2[0] = as_type<half2>(row_u[u0]);
        d2[1] = as_type<half2>(row_u[u0 + 1u]);
        if (k_base + 4u < n_in) {
            d2[2] = as_type<half2>(row_u[u0 + 2u]);
            d2[3] = as_type<half2>(row_u[u0 + 3u]);
        } else {
            d2[2] = half2(0.0h);
            d2[3] = half2(0.0h);
        }
    } else {
        d2[0] = half2(0.0h);
        d2[1] = half2(0.0h);
        d2[2] = half2(0.0h);
        d2[3] = half2(0.0h);
    }
}

inline void mma_load_f32_chunk(
    const device uchar* w,
    uint byte_off,
    uint row_bytes,
    uint n_out,
    uint n_in,
    uint n0_sg,
    uint my_ch,
    uint sg,
    uint lane,
    threadgroup half* ws_sg)
{
    uint r = lane >> 2u;
    uint t = lane & 3u;
    uint row = n0_sg + r;
    bool r_valid = (row < n_out);
    uint k_base = my_ch * 32u + t * 8u;
    threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(ws_sg + sg * 256u + r * 32u + t * 8u);
    if (r_valid && k_base < n_in) {
        const device float4* row_f4 = reinterpret_cast<const device float4*>(w + ulong(byte_off) + ulong(row) * ulong(row_bytes));
        uint f0 = k_base >> 2u;
        float4 wf0 = clamp(row_f4[f0], -65504.0f, 65504.0f);
        d2[0] = half2(half(wf0.x), half(wf0.y));
        d2[1] = half2(half(wf0.z), half(wf0.w));
        if (k_base + 4u < n_in) {
            float4 wf1 = clamp(row_f4[f0 + 1u], -65504.0f, 65504.0f);
            d2[2] = half2(half(wf1.x), half(wf1.y));
            d2[3] = half2(half(wf1.z), half(wf1.w));
        } else {
            d2[2] = half2(0.0h);
            d2[3] = half2(0.0h);
        }
    } else {
        d2[0] = half2(0.0h);
        d2[1] = half2(0.0h);
        d2[2] = half2(0.0h);
        d2[3] = half2(0.0h);
    }
}

#define G4_MMA_ACCUM_TILE(MT, K_TILE, XS_PTR, WS_PTR, MC) \
    do { \
        simdgroup_half8x8 _ma[MT]; \
        simdgroup_half8x8 _mb; \
        _Pragma("unroll") \
        for (uint _ks = 0u; _ks < ((K_TILE) >> 3u); ++_ks) { \
            simdgroup_load(_mb, (WS_PTR) + _ks * 8u, ulong(K_TILE), ulong2(0, 0), true); \
            _Pragma("unroll") \
            for (uint _mt = 0u; _mt < (MT); ++_mt) { \
                simdgroup_load(_ma[_mt], (XS_PTR) + _mt * (8u * (K_TILE)) + _ks * 8u, ulong(K_TILE), ulong2(0, 0), false); \
            } \
            _Pragma("unroll") \
            for (uint _mt = 0u; _mt < (MT); ++_mt) { \
                simdgroup_multiply_accumulate((MC)[_mt], _ma[_mt], _mb, (MC)[_mt]); \
            } \
        } \
    } while (0)

#define G4_MMA_STORE_MV(MT, SK, OUT, OUT_OFF, N_OUT, N_ROWS, R0, NR, N0_TG, SG, LANE, CS_BASE, MC) \
    do { \
        if (SK) { \
            threadgroup float* _cs_sg = (CS_BASE) + (SG) * ((MT) * 64u); \
            _Pragma("unroll") \
            for (uint _mt = 0u; _mt < (MT); ++_mt) { \
                simdgroup_store((MC)[_mt], _cs_sg + _mt * 64u, 8ul, ulong2(0, 0), false); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if ((SG) < 2u) { \
                threadgroup float* _cs_o = (CS_BASE) + ((SG) + 2u) * ((MT) * 64u); \
                uint _m0b = (LANE) >> 3u; \
                uint _m1b = _m0b + 4u; \
                uint _nrow = (N0_TG) + (SG) * 8u + ((LANE) & 7u); \
                if (_nrow < (N_OUT)) { \
                    _Pragma("unroll") \
                    for (uint _mt = 0u; _mt < (MT); ++_mt) { \
                        uint _m0 = _mt * 8u + _m0b; \
                        uint _m1 = _mt * 8u + _m1b; \
                        uint _off = _mt * 64u; \
                        if (_m0 < (NR)) (OUT)[ulong(OUT_OFF) + ulong((R0) + _m0) * ulong(N_OUT) + ulong(_nrow)] = _cs_sg[_off + (LANE)] + _cs_o[_off + (LANE)]; \
                        if (_m1 < (NR)) (OUT)[ulong(OUT_OFF) + ulong((R0) + _m1) * ulong(N_OUT) + ulong(_nrow)] = _cs_sg[_off + (LANE) + 32u] + _cs_o[_off + (LANE) + 32u]; \
                    } \
                } \
            } \
        } else { \
            uint _n0sg = (N0_TG) + (SG) * 8u; \
            if (((R0) + (MT) * 8u <= (N_ROWS)) && ((N0_TG) + 32u <= (N_OUT))) { \
                _Pragma("unroll") \
                for (uint _mt = 0u; _mt < (MT); ++_mt) { \
                    simdgroup_store((MC)[_mt], (OUT) + ulong(OUT_OFF) + ulong((R0) + _mt * 8u) * ulong(N_OUT) + ulong(_n0sg), ulong(N_OUT), ulong2(0, 0), false); \
                } \
            } else { \
                threadgroup float* _cs_sg = (CS_BASE) + (SG) * ((MT) * 64u); \
                _Pragma("unroll") \
                for (uint _mt = 0u; _mt < (MT); ++_mt) { \
                    simdgroup_store((MC)[_mt], _cs_sg + _mt * 64u, 8ul, ulong2(0, 0), false); \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                uint _m0b = (LANE) >> 3u; \
                uint _m1b = _m0b + 4u; \
                uint _nrow = _n0sg + ((LANE) & 7u); \
                if (_nrow < (N_OUT)) { \
                    _Pragma("unroll") \
                    for (uint _mt = 0u; _mt < (MT); ++_mt) { \
                        uint _m0 = _mt * 8u + _m0b; \
                        uint _m1 = _mt * 8u + _m1b; \
                        uint _off = _mt * 64u; \
                        if (_m0 < (NR)) (OUT)[ulong(OUT_OFF) + ulong((R0) + _m0) * ulong(N_OUT) + ulong(_nrow)] = _cs_sg[_off + (LANE)]; \
                        if (_m1 < (NR)) (OUT)[ulong(OUT_OFF) + ulong((R0) + _m1) * ulong(N_OUT) + ulong(_nrow)] = _cs_sg[_off + (LANE) + 32u]; \
                    } \
                } \
            } \
        } \
    } while (0)

#define G4_MMA_STORE_GU(MT, OUT, OUT_OFF, N_OUT, R0, NR, N0_TG, SG, LANE, CS_BASE, AG, AU) \
    do { \
        threadgroup float* _cs_g = (CS_BASE) + (SG) * 128u; \
        threadgroup float* _cs_u = _cs_g + 64u; \
        uint _m0b = (LANE) >> 3u; \
        uint _m1b = _m0b + 4u; \
        uint _nrow = (N0_TG) + (SG) * 8u + ((LANE) & 7u); \
        _Pragma("unroll") \
        for (uint _mt = 0u; _mt < (MT); ++_mt) { \
            simdgroup_store((AG)[_mt], _cs_g, 8ul, ulong2(0, 0), false); \
            simdgroup_store((AU)[_mt], _cs_u, 8ul, ulong2(0, 0), false); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            if (_nrow < (N_OUT)) { \
                uint _m0 = _mt * 8u + _m0b; \
                uint _m1 = _mt * 8u + _m1b; \
                if (_m0 < (NR)) (OUT)[ulong(OUT_OFF) + ulong((R0) + _m0) * ulong(N_OUT) + ulong(_nrow)] = gelu_tanh_f32(_cs_g[(LANE)]) * _cs_u[(LANE)]; \
                if (_m1 < (NR)) (OUT)[ulong(OUT_OFF) + ulong((R0) + _m1) * ulong(N_OUT) + ulong(_nrow)] = gelu_tanh_f32(_cs_g[(LANE) + 32u]) * _cs_u[(LANE) + 32u]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)

#define G4_MMA_K64_MV(NAME, LOAD_FN, MT, SK, XS_N, SHMEM_F4) \
kernel void NAME( \
    const device uchar* w [[buffer(0)]], \
    const device float4* x4 [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant MatvecParams& p [[buffer(3)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float4 shmem[SHMEM_F4]; \
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(shmem); \
    threadgroup half* ws_sg = xs + (XS_N); \
    const uint M_TILE = (MT) * 8u; \
    const uint K_SPLITS = (SK) ? 2u : 1u; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint k_id = (SK) ? (sg >> 1u) : 0u; \
    uint n_id = (SK) ? (sg & 1u) : sg; \
    uint n0_tg = wg.x * ((SK) ? 16u : 32u); \
    uint r0 = wg.z * M_TILE; \
    uint nr = min(M_TILE, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_chunks = p.n_in >> 6u; \
    simdgroup_float8x8 mc[MT]; \
    _Pragma("unroll") \
    for (uint mt = 0u; mt < (MT); ++mt) { \
        mc[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    } \
    for (uint ch = 0u; ch < n_chunks; ch += K_SPLITS) { \
        mma_stage_xs<MT, 64u, SK>(x4, n4, r0, nr, ch, tid, xs); \
        LOAD_FN(w, p.byte_off, p.row_bytes, p.n_out, n0_tg + n_id * 8u, ch + k_id, sg, lane, ws_sg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 64u, xs + k_id * M_TILE * 64u, ws_sg + sg * 512u, mc); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    threadgroup float* cs_base = reinterpret_cast<threadgroup float*>(shmem); \
    G4_MMA_STORE_MV(MT, SK, out, p.out_off, p.n_out, p.n_rows, r0, nr, n0_tg, sg, lane, cs_base, mc); \
}

#define G4_MMA_K64_GU(NAME, LOAD_FN, MT, XS_N, SHMEM_F4) \
kernel void NAME( \
    const device uchar* wg_buf [[buffer(0)]], \
    const device uchar* wu_buf [[buffer(1)]], \
    const device float4* x4 [[buffer(2)]], \
    device float* out [[buffer(3)]], \
    constant GateUpParams& p [[buffer(4)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float4 shmem[SHMEM_F4]; \
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(shmem); \
    threadgroup half* ws_sg = xs + (XS_N); \
    const uint M_TILE = (MT) * 8u; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint n0_tg = wg.x * 32u; \
    uint r0 = wg.z * M_TILE; \
    uint nr = min(M_TILE, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_chunks = p.n_in >> 6u; \
    simdgroup_float8x8 ag[MT]; \
    simdgroup_float8x8 au[MT]; \
    _Pragma("unroll") \
    for (uint mt = 0u; mt < (MT); ++mt) { \
        ag[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        au[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    } \
    for (uint ch = 0u; ch < n_chunks; ++ch) { \
        mma_stage_xs<MT, 64u, false>(x4, n4, r0, nr, ch, tid, xs); \
        LOAD_FN(wg_buf, p.byte_off_g, p.row_bytes, p.n_out, n0_tg + sg * 8u, ch, sg, lane, ws_sg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 64u, xs, ws_sg + sg * 512u, ag); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        LOAD_FN(wu_buf, p.byte_off_u, p.row_bytes, p.n_out, n0_tg + sg * 8u, ch, sg, lane, ws_sg); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 64u, xs, ws_sg + sg * 512u, au); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    threadgroup float* cs_base = reinterpret_cast<threadgroup float*>(shmem); \
    G4_MMA_STORE_GU(MT, out, p.out_off, p.n_out, r0, nr, n0_tg, sg, lane, cs_base, ag, au); \
}

#define G4_MMA_Q6K_MV(NAME, MT, SK, XS_N, SHMEM_F4) \
kernel void NAME( \
    const device uchar* w [[buffer(0)]], \
    const device float4* x4 [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant MatvecParams& p [[buffer(3)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float4 shmem[SHMEM_F4]; \
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(shmem); \
    threadgroup half* ws_sg = xs + (XS_N); \
    const uint M_TILE = (MT) * 8u; \
    const uint K_SPLITS = (SK) ? 2u : 1u; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint k_id = (SK) ? (sg >> 1u) : 0u; \
    uint n_id = (SK) ? (sg & 1u) : sg; \
    uint n0_tg = wg.x * ((SK) ? 16u : 32u); \
    uint r0 = wg.z * M_TILE; \
    uint nr = min(M_TILE, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_chunks = p.n_in >> 5u; \
    simdgroup_float8x8 mc[MT]; \
    _Pragma("unroll") \
    for (uint mt = 0u; mt < (MT); ++mt) { \
        mc[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    } \
    for (uint ch = 0u; ch < n_chunks; ch += K_SPLITS) { \
        mma_stage_xs<MT, 32u, SK>(x4, n4, r0, nr, ch, tid, xs); \
        mma_load_q6k_chunk(w, p.byte_off, p.row_bytes, p.n_out, n0_tg + n_id * 8u, ch + k_id, sg, lane, ws_sg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 32u, xs + k_id * M_TILE * 32u, ws_sg + sg * 256u, mc); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    threadgroup float* cs_base = reinterpret_cast<threadgroup float*>(shmem); \
    G4_MMA_STORE_MV(MT, SK, out, p.out_off, p.n_out, p.n_rows, r0, nr, n0_tg, sg, lane, cs_base, mc); \
}

#define G4_MMA_Q6K_GU(NAME, MT, XS_N, SHMEM_F4) \
kernel void NAME( \
    const device uchar* wg_buf [[buffer(0)]], \
    const device uchar* wu_buf [[buffer(1)]], \
    const device float4* x4 [[buffer(2)]], \
    device float* out [[buffer(3)]], \
    constant GateUpParams& p [[buffer(4)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float4 shmem[SHMEM_F4]; \
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(shmem); \
    threadgroup half* ws_sg = xs + (XS_N); \
    const uint M_TILE = (MT) * 8u; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint n0_tg = wg.x * 32u; \
    uint r0 = wg.z * M_TILE; \
    uint nr = min(M_TILE, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_chunks = p.n_in >> 5u; \
    simdgroup_float8x8 ag[MT]; \
    simdgroup_float8x8 au[MT]; \
    _Pragma("unroll") \
    for (uint mt = 0u; mt < (MT); ++mt) { \
        ag[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        au[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    } \
    for (uint ch = 0u; ch < n_chunks; ++ch) { \
        mma_stage_xs<MT, 32u, false>(x4, n4, r0, nr, ch, tid, xs); \
        mma_load_q6k_chunk(wg_buf, p.byte_off_g, p.row_bytes, p.n_out, n0_tg + sg * 8u, ch, sg, lane, ws_sg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 32u, xs, ws_sg + sg * 256u, ag); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        mma_load_q6k_chunk(wu_buf, p.byte_off_u, p.row_bytes, p.n_out, n0_tg + sg * 8u, ch, sg, lane, ws_sg); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 32u, xs, ws_sg + sg * 256u, au); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    threadgroup float* cs_base = reinterpret_cast<threadgroup float*>(shmem); \
    G4_MMA_STORE_GU(MT, out, p.out_off, p.n_out, r0, nr, n0_tg, sg, lane, cs_base, ag, au); \
}

#define G4_MMA_Q8_0_MV(NAME, MT, SK, XS_N, SHMEM_F4) \
kernel void NAME( \
    const device uchar* w [[buffer(0)]], \
    const device float4* x4 [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant MatvecParams& p [[buffer(3)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float4 shmem[SHMEM_F4]; \
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(shmem); \
    threadgroup half* ws_sg = xs + (XS_N); \
    const uint M_TILE = (MT) * 8u; \
    const uint K_SPLITS = (SK) ? 2u : 1u; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint k_id = (SK) ? (sg >> 1u) : 0u; \
    uint n_id = (SK) ? (sg & 1u) : sg; \
    uint n0_tg = wg.x * ((SK) ? 16u : 32u); \
    uint r0 = wg.z * M_TILE; \
    uint nr = min(M_TILE, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_blocks = p.n_in >> 5u; \
    simdgroup_float8x8 mc[MT]; \
    _Pragma("unroll") \
    for (uint mt = 0u; mt < (MT); ++mt) { \
        mc[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    } \
    for (uint ch = 0u; ch < n_blocks; ch += K_SPLITS) { \
        mma_stage_xs<MT, 32u, SK>(x4, n4, r0, nr, ch, tid, xs); \
        mma_load_q8_0_chunk(w, p.byte_off, p.row_bytes, p.n_out, n0_tg + n_id * 8u, ch + k_id, n_blocks, sg, lane, ws_sg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 32u, xs + k_id * M_TILE * 32u, ws_sg + sg * 256u, mc); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    threadgroup float* cs_base = reinterpret_cast<threadgroup float*>(shmem); \
    G4_MMA_STORE_MV(MT, SK, out, p.out_off, p.n_out, p.n_rows, r0, nr, n0_tg, sg, lane, cs_base, mc); \
}

#define G4_MMA_Q8_0_GU(NAME, MT, XS_N, SHMEM_F4) \
kernel void NAME( \
    const device uchar* wg_buf [[buffer(0)]], \
    const device uchar* wu_buf [[buffer(1)]], \
    const device float4* x4 [[buffer(2)]], \
    device float* out [[buffer(3)]], \
    constant GateUpParams& p [[buffer(4)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float4 shmem[SHMEM_F4]; \
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(shmem); \
    threadgroup half* ws_sg = xs + (XS_N); \
    const uint M_TILE = (MT) * 8u; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint n0_tg = wg.x * 32u; \
    uint r0 = wg.z * M_TILE; \
    uint nr = min(M_TILE, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_blocks = p.n_in >> 5u; \
    simdgroup_float8x8 ag[MT]; \
    simdgroup_float8x8 au[MT]; \
    _Pragma("unroll") \
    for (uint mt = 0u; mt < (MT); ++mt) { \
        ag[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        au[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    } \
    for (uint ch = 0u; ch < n_blocks; ++ch) { \
        mma_stage_xs<MT, 32u, false>(x4, n4, r0, nr, ch, tid, xs); \
        mma_load_q8_0_chunk(wg_buf, p.byte_off_g, p.row_bytes, p.n_out, n0_tg + sg * 8u, ch, n_blocks, sg, lane, ws_sg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 32u, xs, ws_sg + sg * 256u, ag); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        mma_load_q8_0_chunk(wu_buf, p.byte_off_u, p.row_bytes, p.n_out, n0_tg + sg * 8u, ch, n_blocks, sg, lane, ws_sg); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 32u, xs, ws_sg + sg * 256u, au); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    threadgroup float* cs_base = reinterpret_cast<threadgroup float*>(shmem); \
    G4_MMA_STORE_GU(MT, out, p.out_off, p.n_out, r0, nr, n0_tg, sg, lane, cs_base, ag, au); \
}

#define G4_MMA_K32_F_MV(NAME, LOAD_FN, MT, SK, XS_N, SHMEM_F4) \
kernel void NAME( \
    const device uchar* w [[buffer(0)]], \
    const device float4* x4 [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant MatvecParams& p [[buffer(3)]], \
    uint3 wg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float4 shmem[SHMEM_F4]; \
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(shmem); \
    threadgroup half* ws_sg = xs + (XS_N); \
    const uint M_TILE = (MT) * 8u; \
    const uint K_SPLITS = (SK) ? 2u : 1u; \
    uint sg = tid >> 5u, lane = tid & 31u; \
    uint k_id = (SK) ? (sg >> 1u) : 0u; \
    uint n_id = (SK) ? (sg & 1u) : sg; \
    uint n0_tg = wg.x * ((SK) ? 16u : 32u); \
    uint r0 = wg.z * M_TILE; \
    uint nr = min(M_TILE, p.n_rows - r0); \
    uint n4 = p.n_in >> 2u; \
    uint n_chunks = (p.n_in + 31u) >> 5u; \
    simdgroup_float8x8 mc[MT]; \
    _Pragma("unroll") \
    for (uint mt = 0u; mt < (MT); ++mt) { \
        mc[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    } \
    for (uint ch = 0u; ch < n_chunks; ch += K_SPLITS) { \
        mma_stage_xs<MT, 32u, SK>(x4, n4, r0, nr, ch, tid, xs); \
        LOAD_FN(w, p.byte_off, p.row_bytes, p.n_out, p.n_in, n0_tg + n_id * 8u, ch + k_id, sg, lane, ws_sg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        G4_MMA_ACCUM_TILE(MT, 32u, xs + k_id * M_TILE * 32u, ws_sg + sg * 256u, mc); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    threadgroup float* cs_base = reinterpret_cast<threadgroup float*>(shmem); \
    G4_MMA_STORE_MV(MT, SK, out, p.out_off, p.n_out, p.n_rows, r0, nr, n0_tg, sg, lane, cs_base, mc); \
}

"#;

const MSL_SG_MMA_MV_KERNELS: &str = r#"
G4_MMA_K64_MV(g4_mma_q4k_m8,     mma_load_q4k_chunk, 1u, false,  512, 320)
G4_MMA_K64_MV(g4_mma_q4k_m16,    mma_load_q4k_chunk, 2u, false, 1024, 384)
G4_MMA_K64_MV(g4_mma_q4k_m32,    mma_load_q4k_chunk, 4u, false, 2048, 512)
G4_MMA_K64_MV(g4_mma_q4k_m8_k2,  mma_load_q4k_chunk, 1u, true,  1024, 384)
G4_MMA_K64_MV(g4_mma_q4k_m16_k2, mma_load_q4k_chunk, 2u, true,  2048, 512)
G4_MMA_K64_MV(g4_mma_q4k_m32_k2, mma_load_q4k_chunk, 4u, true,  4096, 768)

G4_MMA_K64_MV(g4_mma_q5k_m8,     mma_load_q5k_chunk, 1u, false,  512, 320)
G4_MMA_K64_MV(g4_mma_q5k_m16,    mma_load_q5k_chunk, 2u, false, 1024, 384)
G4_MMA_K64_MV(g4_mma_q5k_m32,    mma_load_q5k_chunk, 4u, false, 2048, 512)
G4_MMA_K64_MV(g4_mma_q5k_m8_k2,  mma_load_q5k_chunk, 1u, true,  1024, 384)
G4_MMA_K64_MV(g4_mma_q5k_m16_k2, mma_load_q5k_chunk, 2u, true,  2048, 512)
G4_MMA_K64_MV(g4_mma_q5k_m32_k2, mma_load_q5k_chunk, 4u, true,  4096, 768)

G4_MMA_Q6K_MV(g4_mma_q6k_m8,     1u, false,  256, 160)
G4_MMA_Q6K_MV(g4_mma_q6k_m16,    2u, false,  512, 192)
G4_MMA_Q6K_MV(g4_mma_q6k_m32,    4u, false, 1024, 256)
G4_MMA_Q6K_MV(g4_mma_q6k_m8_k2,  1u, true,   512, 192)
G4_MMA_Q6K_MV(g4_mma_q6k_m16_k2, 2u, true,  1024, 256)
G4_MMA_Q6K_MV(g4_mma_q6k_m32_k2, 4u, true,  2048, 384)

G4_MMA_Q8_0_MV(g4_mma_q8_0_m8,     1u, false,  256, 160)
G4_MMA_Q8_0_MV(g4_mma_q8_0_m16,    2u, false,  512, 192)
G4_MMA_Q8_0_MV(g4_mma_q8_0_m32,    4u, false, 1024, 256)
G4_MMA_Q8_0_MV(g4_mma_q8_0_m8_k2,  1u, true,   512, 192)
G4_MMA_Q8_0_MV(g4_mma_q8_0_m16_k2, 2u, true,  1024, 256)
G4_MMA_Q8_0_MV(g4_mma_q8_0_m32_k2, 4u, true,  2048, 384)

G4_MMA_K32_F_MV(g4_mma_bf16_m8,     mma_load_bf16_chunk, 1u, false,  256, 160)
G4_MMA_K32_F_MV(g4_mma_bf16_m16,    mma_load_bf16_chunk, 2u, false,  512, 192)
G4_MMA_K32_F_MV(g4_mma_bf16_m32,    mma_load_bf16_chunk, 4u, false, 1024, 256)
G4_MMA_K32_F_MV(g4_mma_bf16_m8_k2,  mma_load_bf16_chunk, 1u, true,   512, 192)
G4_MMA_K32_F_MV(g4_mma_bf16_m16_k2, mma_load_bf16_chunk, 2u, true,  1024, 256)
G4_MMA_K32_F_MV(g4_mma_bf16_m32_k2, mma_load_bf16_chunk, 4u, true,  2048, 384)

G4_MMA_K32_F_MV(g4_mma_f16_m8,     mma_load_f16_chunk, 1u, false,  256, 160)
G4_MMA_K32_F_MV(g4_mma_f16_m16,    mma_load_f16_chunk, 2u, false,  512, 192)
G4_MMA_K32_F_MV(g4_mma_f16_m32,    mma_load_f16_chunk, 4u, false, 1024, 256)
G4_MMA_K32_F_MV(g4_mma_f16_m8_k2,  mma_load_f16_chunk, 1u, true,   512, 192)
G4_MMA_K32_F_MV(g4_mma_f16_m16_k2, mma_load_f16_chunk, 2u, true,  1024, 256)
G4_MMA_K32_F_MV(g4_mma_f16_m32_k2, mma_load_f16_chunk, 4u, true,  2048, 384)

G4_MMA_K32_F_MV(g4_mma_f32_m8,     mma_load_f32_chunk, 1u, false,  256, 160)
G4_MMA_K32_F_MV(g4_mma_f32_m16,    mma_load_f32_chunk, 2u, false,  512, 192)
G4_MMA_K32_F_MV(g4_mma_f32_m32,    mma_load_f32_chunk, 4u, false, 1024, 256)
G4_MMA_K32_F_MV(g4_mma_f32_m8_k2,  mma_load_f32_chunk, 1u, true,   512, 192)
G4_MMA_K32_F_MV(g4_mma_f32_m16_k2, mma_load_f32_chunk, 2u, true,  1024, 256)
G4_MMA_K32_F_MV(g4_mma_f32_m32_k2, mma_load_f32_chunk, 4u, true,  2048, 384)
"#;

const MSL_SG_MMA_GU_KERNELS: &str = r#"
G4_MMA_K64_GU(g4_mma_q4k_gu_m8,  mma_load_q4k_chunk, 1u,         512, 320)
G4_MMA_K64_GU(g4_mma_q4k_gu_m16, mma_load_q4k_chunk, 2u,        1024, 384)
G4_MMA_K64_GU(g4_mma_q4k_gu_m32, mma_load_q4k_chunk, 4u,        2048, 512)

G4_MMA_K64_GU(g4_mma_q5k_gu_m8,  mma_load_q5k_chunk, 1u,         512, 320)
G4_MMA_K64_GU(g4_mma_q5k_gu_m16, mma_load_q5k_chunk, 2u,        1024, 384)
G4_MMA_K64_GU(g4_mma_q5k_gu_m32, mma_load_q5k_chunk, 4u,        2048, 512)

G4_MMA_Q6K_GU(g4_mma_q6k_gu_m8,  1u,         256, 160)
G4_MMA_Q6K_GU(g4_mma_q6k_gu_m16, 2u,         512, 192)
G4_MMA_Q6K_GU(g4_mma_q6k_gu_m32, 4u,        1024, 256)

G4_MMA_Q8_0_GU(g4_mma_q8_0_gu_m8,  1u,         256, 160)
G4_MMA_Q8_0_GU(g4_mma_q8_0_gu_m16, 2u,         512, 192)
G4_MMA_Q8_0_GU(g4_mma_q8_0_gu_m32, 4u,        1024, 256)
"#;

const MSL_SG_MMA_UNDEFS: &str = r#"
#undef G4_MMA_ACCUM_TILE
#undef G4_MMA_STORE_MV
#undef G4_MMA_STORE_GU
#undef G4_MMA_K64_MV
#undef G4_MMA_K64_GU
#undef G4_MMA_Q6K_MV
#undef G4_MMA_Q6K_GU
#undef G4_MMA_Q8_0_MV
#undef G4_MMA_Q8_0_GU
#undef G4_MMA_K32_F_MV
"#;

/// Fused PLE input-gate kernels (`post_ffn_rms_add -> inp_gate -> gelu_tanh * ple_in`) compiled in
/// `fast_lib` for F32, Q4_K, Q6_K, Q8_0, BF16, and F16 weights.
const MSL_PLE_IN_KERNELS: &str = r#"
kernel void g4_ple_in(
    const device float4* x4 [[buffer(0)]],
    const device float4* f4 [[buffer(1)]],
    const device float4* w1_4 [[buffer(2)]],
    const device uchar* w_bytes [[buffer(3)]],
    const device float* ple [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant PleInParams& p [[buffer(6)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint t = wg.y;
    uint j0 = wg.x * 2u;
    uint d4 = p.dim >> 2u;
    uint base4 = t * d4;
    threadgroup float red[4];
    threadgroup float red0[4];
    threadgroup float red1[4];
    const device float4* w4 = reinterpret_cast<const device float4*>(w_bytes + ulong(p.byte_off));
    ulong woff0 = ulong(j0) * ulong(d4);
    ulong woff1 = ulong(j0 + 1u) * ulong(d4);
    float a0 = 0.0f, a1 = 0.0f;
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        float4 v = f4[base4 + i];
        ss += dot(v, v);
    }
    float s_ss = simd_sum(ss);
    if (lane == 0u) red[sg] = s_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t_ss = simd_sum((lane < 4u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = t_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(red[0] / float(p.dim) + p.eps);
    for (uint i = tid; i < d4; i += 128u) {
        float4 x1 = x4[base4 + i] + f4[base4 + i] * inv * w1_4[i];
        a0 += dot(w4[woff0 + i], x1);
        a1 += dot(w4[woff1 + i], x1);
    }
    float sa0 = simd_sum(a0);
    float sa1 = simd_sum(a1);
    if (lane == 0u) {
        red0[sg] = sa0;
        red1[sg] = sa1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s0 = simd_sum((lane < 4u) ? red0[lane] : 0.0f);
        float s1 = simd_sum((lane < 4u) ? red1[lane] : 0.0f);
        if (lane == 0u) {
            uint po = t * p.ple_row + p.ple_off + j0;
            uint oo = t * p.n_ple + j0;
            out[oo + 0u] = gelu_tanh_f32(s0) * ple[po + 0u];
            out[oo + 1u] = gelu_tanh_f32(s1) * ple[po + 1u];
        }
    }
}

inline void ple_load_x1_128(
    const device float4* x4,
    const device float4* f4,
    const device float4* w1_4,
    threadgroup half4* x_sh,
    threadgroup float* red,
    uint base4,
    uint d4,
    uint dim,
    float eps,
    uint tid,
    uint lane,
    uint sg)
{
    float4 fv[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint i = tid + k * 128u;
        if (i < d4) {
            float4 v = f4[base4 + i];
            fv[k] = v;
            ss += dot(v, v);
        }
    }
    float s_ss = simd_sum(ss);
    if (lane == 0u) red[sg] = s_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t_ss = simd_sum((lane < 4u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = t_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(red[0] / float(dim) + eps);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint i = tid + k * 128u;
        if (i < d4) {
            x_sh[i] = half4(x4[base4 + i] + fv[k] * inv * w1_4[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void g4_ple_in_q4k(
    const device float4* x4 [[buffer(0)]],
    const device float4* f4 [[buffer(1)]],
    const device float4* w1_4 [[buffer(2)]],
    const device uchar* w_bytes [[buffer(3)]],
    const device float* ple [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant PleInParams& p [[buffer(6)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 x_sh[1024];
    threadgroup float red[4];
    uint t = wg.y;
    uint d4 = p.dim >> 2u;
    ple_load_x1_128(x4, f4, w1_4, x_sh, red, t * d4, d4, p.dim, p.eps, tid, lane, sg);
    uint row = wg.x * 4u + sg;
    float acc = 0.0f;
    if (row < p.n_ple) {
        uint n_blocks = p.dim >> 8u;
        uint n_items = n_blocks * 8u;
        const device uint4* row_w4 = reinterpret_cast<const device uint4*>(w_bytes + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        const float4 one = float4(1.0f);
        for (uint it = lane; it < n_items; it += 32u) {
            uint b = it >> 3u, j = it & 7u, v0 = b * 9u, c = j >> 1u;
            uint4 hdr = row_w4[v0], qv = row_w4[v0 + 1u + j];
            half2 dd = as_type<half2>(hdr.x);
            float d = float(dd.x), dm = float(dd.y);
            uint2 a = q4k_sc_mn(2u * c, hdr.y, hdr.z, hdr.w);
            uint2 bb = q4k_sc_mn(2u * c + 1u, hdr.y, hdr.z, hdr.w);
            uint xo = b * 64u + c * 16u + (j & 1u) * 4u;
            float4 xl0 = float4(x_sh[xo]), xl1 = float4(x_sh[xo + 1u]), xl2 = float4(x_sh[xo + 2u]), xl3 = float4(x_sh[xo + 3u]);
            float4 xh0 = float4(x_sh[xo + 8u]), xh1 = float4(x_sh[xo + 9u]), xh2 = float4(x_sh[xo + 10u]), xh3 = float4(x_sh[xo + 11u]);
            float dql = dot(unsigned_bytes(qv.x & 0x0f0f0f0fu), xl0) + dot(unsigned_bytes(qv.y & 0x0f0f0f0fu), xl1)
                      + dot(unsigned_bytes(qv.z & 0x0f0f0f0fu), xl2) + dot(unsigned_bytes(qv.w & 0x0f0f0f0fu), xl3);
            float dqh = dot(unsigned_bytes((qv.x >> 4u) & 0x0f0f0f0fu), xh0) + dot(unsigned_bytes((qv.y >> 4u) & 0x0f0f0f0fu), xh1)
                      + dot(unsigned_bytes((qv.z >> 4u) & 0x0f0f0f0fu), xh2) + dot(unsigned_bytes((qv.w >> 4u) & 0x0f0f0f0fu), xh3);
            acc += (d * float(a.x)) * dql - (dm * float(a.y)) * dot(xl0 + xl1 + xl2 + xl3, one)
                 + (d * float(bb.x)) * dqh - (dm * float(bb.y)) * dot(xh0 + xh1 + xh2 + xh3, one);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u && row < p.n_ple) {
        out[t * p.n_ple + row] = gelu_tanh_f32(acc) * ple[t * p.ple_row + p.ple_off + row];
    }
}

kernel void g4_ple_in_q6k(
    const device float4* x4 [[buffer(0)]],
    const device float4* f4 [[buffer(1)]],
    const device float4* w1_4 [[buffer(2)]],
    const device uchar* w_bytes [[buffer(3)]],
    const device float* ple [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant PleInParams& p [[buffer(6)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 x_sh[1024];
    threadgroup float red[4];
    uint t = wg.y;
    uint d4 = p.dim >> 2u;
    ple_load_x1_128(x4, f4, w1_4, x_sh, red, t * d4, d4, p.dim, p.eps, tid, lane, sg);
    uint row = wg.x * 4u + sg;
    float acc = 0.0f;
    if (row < p.n_ple) {
        uint n_blocks = p.dim >> 8u;
        uint n_items = n_blocks * 4u;
        ulong row_off = ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes);
        for (uint it = lane; it < n_items; it += 32u) {
            uint b_idx = it >> 2u, j = it & 3u, half_idx = j >> 1u, is_idx = j & 1u;
            ulong b = row_off + ulong(b_idx) * 210ul;
            float d = load_f16_2b(w_bytes, b + 208ul);
            const device char* sc_ptr = reinterpret_cast<const device char*>(w_bytes + b + 192ul + ulong(half_idx) * 8ul);
            float ds0 = d * float(sc_ptr[is_idx + 0u]), ds2 = d * float(sc_ptr[is_idx + 2u]);
            float ds4 = d * float(sc_ptr[is_idx + 4u]), ds6 = d * float(sc_ptr[is_idx + 6u]);
            ulong ql_base = b + ulong(half_idx) * 64ul + ulong(is_idx) * 16ul;
            ulong qh_base = b + 128ul + ulong(half_idx) * 32ul + ulong(is_idx) * 16ul;
            uint xo = b_idx * 64u + half_idx * 32u + is_idx * 4u;
            float p0 = 0.0f, p2 = 0.0f, p4 = 0.0f, p6 = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                uint ql0 = load_u32_2b(w_bytes, ql_base + ulong(i) * 4ul);
                uint ql32 = load_u32_2b(w_bytes, ql_base + 32ul + ulong(i) * 4ul);
                uint qhw = load_u32_2b(w_bytes, qh_base + ulong(i) * 4ul);
                p0 += dot(q6_bytes((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u)), float4(x_sh[xo + i]));
                p2 += dot(q6_bytes((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u)), float4(x_sh[xo + 8u + i]));
                p4 += dot(q6_bytes(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u)), float4(x_sh[xo + 16u + i]));
                p6 += dot(q6_bytes(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u)), float4(x_sh[xo + 24u + i]));
            }
            acc += ds0 * p0 + ds2 * p2 + ds4 * p4 + ds6 * p6;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u && row < p.n_ple) {
        out[t * p.n_ple + row] = gelu_tanh_f32(acc) * ple[t * p.ple_row + p.ple_off + row];
    }
}

kernel void g4_ple_in_q8_0(
    const device float4* x4 [[buffer(0)]],
    const device float4* f4 [[buffer(1)]],
    const device float4* w1_4 [[buffer(2)]],
    const device uchar* w_bytes [[buffer(3)]],
    const device float* ple [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant PleInParams& p [[buffer(6)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 x_sh[1024];
    threadgroup float red[4];
    uint t = wg.y;
    uint d4 = p.dim >> 2u;
    ple_load_x1_128(x4, f4, w1_4, x_sh, red, t * d4, d4, p.dim, p.eps, tid, lane, sg);
    uint row = wg.x * 4u + sg;
    float acc = 0.0f;
    if (row < p.n_ple) {
        uint n_blocks = p.dim >> 5u;
        const device uint* w_u32 = reinterpret_cast<const device uint*>(w_bytes + ulong(p.byte_off));
        ulong row_off = ulong(row) * ulong(p.row_bytes);
        for (uint b_idx = lane; b_idx < n_blocks; b_idx += 32u) {
            ulong b = row_off + ulong(b_idx) * 34ul;
            ulong wb = b >> 2ul;
            bool odd = (b & 2ul) != 0ul;
            uint w0 = w_u32[wb], w1 = w_u32[wb + 1ul], w2 = w_u32[wb + 2ul], w3 = w_u32[wb + 3ul];
            uint w4 = w_u32[wb + 4ul], w5 = w_u32[wb + 5ul], w6 = w_u32[wb + 6ul], w7 = w_u32[wb + 7ul];
            uint w8 = w_u32[wb + 8ul];
            float d = float(as_type<half>(ushort(odd ? (w0 >> 16u) : (w0 & 0xffffu))));
            uint xb = b_idx * 8u;
            float s0 = dot(signed_bytes(odd ? w1 : ((w0 >> 16u) | (w1 << 16u))), float4(x_sh[xb]))
                     + dot(signed_bytes(odd ? w2 : ((w1 >> 16u) | (w2 << 16u))), float4(x_sh[xb + 1u]))
                     + dot(signed_bytes(odd ? w3 : ((w2 >> 16u) | (w3 << 16u))), float4(x_sh[xb + 2u]))
                     + dot(signed_bytes(odd ? w4 : ((w3 >> 16u) | (w4 << 16u))), float4(x_sh[xb + 3u]))
                     + dot(signed_bytes(odd ? w5 : ((w4 >> 16u) | (w5 << 16u))), float4(x_sh[xb + 4u]))
                     + dot(signed_bytes(odd ? w6 : ((w5 >> 16u) | (w6 << 16u))), float4(x_sh[xb + 5u]))
                     + dot(signed_bytes(odd ? w7 : ((w6 >> 16u) | (w7 << 16u))), float4(x_sh[xb + 6u]))
                     + dot(signed_bytes(odd ? w8 : ((w7 >> 16u) | (w8 << 16u))), float4(x_sh[xb + 7u]));
            acc += d * s0;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u && row < p.n_ple) {
        out[t * p.n_ple + row] = gelu_tanh_f32(acc) * ple[t * p.ple_row + p.ple_off + row];
    }
}

kernel void g4_ple_in_bf16(
    const device float4* x4 [[buffer(0)]],
    const device float4* f4 [[buffer(1)]],
    const device float4* w1_4 [[buffer(2)]],
    const device uchar* w_bytes [[buffer(3)]],
    const device float* ple [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant PleInParams& p [[buffer(6)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 x_sh[1024];
    threadgroup float red[4];
    uint t = wg.y;
    uint d4 = p.dim >> 2u;
    ple_load_x1_128(x4, f4, w1_4, x_sh, red, t * d4, d4, p.dim, p.eps, tid, lane, sg);
    uint row = wg.x * 4u + sg;
    float acc = 0.0f;
    if (row < p.n_ple) {
        const device uint* row_u = reinterpret_cast<const device uint*>(w_bytes + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < d4; i += 32u) {
            uint w0 = row_u[i * 2u], w1 = row_u[i * 2u + 1u];
            float4 q = float4(
                as_type<float>((w0 & 0xffffu) << 16u), as_type<float>(w0 & 0xffff0000u),
                as_type<float>((w1 & 0xffffu) << 16u), as_type<float>(w1 & 0xffff0000u));
            acc += dot(q, float4(x_sh[i]));
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u && row < p.n_ple) {
        out[t * p.n_ple + row] = gelu_tanh_f32(acc) * ple[t * p.ple_row + p.ple_off + row];
    }
}

kernel void g4_ple_in_f16(
    const device float4* x4 [[buffer(0)]],
    const device float4* f4 [[buffer(1)]],
    const device float4* w1_4 [[buffer(2)]],
    const device uchar* w_bytes [[buffer(3)]],
    const device float* ple [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant PleInParams& p [[buffer(6)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 x_sh[1024];
    threadgroup float red[4];
    uint t = wg.y;
    uint d4 = p.dim >> 2u;
    ple_load_x1_128(x4, f4, w1_4, x_sh, red, t * d4, d4, p.dim, p.eps, tid, lane, sg);
    uint row = wg.x * 4u + sg;
    float acc = 0.0f;
    if (row < p.n_ple) {
        const device uint* row_u = reinterpret_cast<const device uint*>(w_bytes + ulong(p.byte_off) + ulong(row) * ulong(p.row_bytes));
        for (uint i = lane; i < d4; i += 32u) {
            half2 h0 = as_type<half2>(row_u[i * 2u]), h1 = as_type<half2>(row_u[i * 2u + 1u]);
            acc += dot(float4(h0.x, h0.y, h1.x, h1.y), float4(x_sh[i]));
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u && row < p.n_ple) {
        out[t * p.n_ple + row] = gelu_tanh_f32(acc) * ple[t * p.ple_row + p.ple_off + row];
    }
}
"#;

const MSL_GEMMA4_OPS: &str = r#"
kernel void g4_copy(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.len) return;
    dst[p.dst_off + gid] = src[p.src_off + gid];
}

kernel void g4_rms_norm(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = wg.x;
    if (row >= p.n_rows) return;
    threadgroup float smem[8];
    uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = x[base + i];
        ss += v * v;
    }
    float total = tg_sum_256(ss, lane, sg, smem);
    float inv = rsqrt(total / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 256u) {
        out[base + i] = x[base + i] * inv * w[i];
    }
}

kernel void g4_rms_add(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* add_src [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RmsParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = wg.x;
    if (row >= p.n_rows) return;
    threadgroup float smem[8];
    uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = x[base + i];
        ss += v * v;
    }
    float total = tg_sum_256(ss, lane, sg, smem);
    float inv = rsqrt(total / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 256u) {
        out[base + i] = x[base + i] * inv * w[i] + add_src[base + i];
    }
}

kernel void g4_gelu_mul(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.len) return;
    out[gid] = gelu_tanh_f32(gate[gid]) * up[gid];
}

kernel void g4_qkv(
    device float* q [[buffer(0)]],
    const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]],
    const device float* qkw [[buffer(3)]],
    const device float* cos_tbl [[buffer(4)]],
    const device float* sin_tbl [[buffer(5)]],
    device float* kc [[buffer(6)]],
    device float* vc [[buffer(7)]],
    constant QkvParams& p [[buffer(8)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint slot = wg.x;
    uint t = wg.y;
    uint t_src = p.row_off + t;
    uint hd = p.hd;
    uint nq = p.n_qh;
    uint nk = p.n_kvh;
    uint kvd = nk * hd;
    uint q_dim = nq * hd;
    uint kind = 0u;
    uint h = slot;
    if (slot >= nq + nk) {
        kind = 2u;
        h = slot - nq - nk;
    } else if (slot >= nq) {
        kind = 1u;
        h = slot - nq;
    }
    threadgroup float hs[512];
    threadgroup float red[4];
    float ss = 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float val = (kind == 0u) ? q[t_src * q_dim + h * hd + d]
                  : (kind == 1u) ? k[t_src * kvd + h * hd + d]
                                 : v[t_src * kvd + h * hd + d];
        hs[d] = val;
        ss += val * val;
    }
    float total = tg_sum_128(ss, lane, sg, red);
    float inv = rsqrt(total / float(hd) + p.eps);
    for (uint d = tid; d < hd; d += 128u) {
        float w = (kind < 2u) ? qkw[kind * hd + d] : 1.0f;
        hs[d] = hs[d] * inv * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kind != 2u) {
        uint half_r = p.n_rot >> 1u;
        for (uint i = tid; i < half_r; i += 128u) {
            float c = cos_tbl[t_src * half_r + i];
            float sn = sin_tbl[t_src * half_r + i];
            float x0 = hs[i];
            float x1 = hs[half_r + i];
            hs[i] = x0 * c - x1 * sn;
            hs[half_r + i] = x1 * c + x0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint d = tid; d < hd; d += 128u) {
        if (kind == 0u) q[t_src * q_dim + h * hd + d] = hs[d];
        else if (kind == 1u) kc[(p.pos + t) * kvd + h * hd + d] = hs[d];
        else vc[(p.pos + t) * kvd + h * hd + d] = hs[d];
    }
}

kernel void g4_attn_split(
    const device float4* q [[buffer(0)]],
    const device float4* kc [[buffer(1)]],
    const device float4* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* part [[buffer(4)]],
    const device float4* qkw [[buffer(5)]],
    const device float4* cos_tbl [[buffer(6)]],
    const device float4* sin_tbl [[buffer(7)]],
    constant AttnSplitParams& p [[buffer(8)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint lane_sg [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = wg.x;
    uint sp = wg.y;
    uint hd = p.hd;
    uint hd4 = hd >> 2u;
    uint group = max(p.n_qh / p.n_kvh, 1u);
    uint kvh = min(h / group, p.n_kvh - 1u);
    uint kvd4 = p.n_kvh * hd4;
    uint lo = p.k_start + sp * p.chunk;
    uint hi = min(lo + p.chunk, p.len);

    threadgroup float4 qs[128];
    threadgroup float pbuf[1024];
    threadgroup float pr[128];
    threadgroup float red[4];

    uint q_base4 = p.row_off * p.n_qh * hd4;
    if (t < hd4) qs[t] = q[q_base4 + h * hd4 + t];
    if (p.fuse_qnorm != 0u) {
        float ss = (t < hd4) ? dot(qs[t], qs[t]) : 0.0f;
        float total = tg_sum_128(ss, lane_sg, sg, red);
        float inv = rsqrt(total / float(hd) + p.eps);
        if (t < hd4) qs[t] = qs[t] * inv * qkw[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r4 = p.n_rot >> 3u;
        uint ct_off = p.row_off * half_r4;
        for (uint i4 = t; i4 < half_r4; i4 += 128u) {
            float4 c = cos_tbl[ct_off + i4];
            float4 sn = sin_tbl[ct_off + i4];
            float4 x0 = qs[i4];
            float4 x1 = qs[half_r4 + i4];
            qs[i4] = x0 * c - x1 * sn;
            qs[half_r4 + i4] = x1 * c + x0 * sn;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ps = t >> 3u;
    uint lane = t & 7u;
    float m = -3.0e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint start = lo; start < hi; start += 128u) {
        uint n = min(128u, hi - start);
        uint n_pb = (n + 15u) >> 4u;
        for (uint pb = 0u; pb < n_pb; ++pb) {
            uint pl = pb * 16u + ps;
            float partial = 0.0f;
            if (pl < n) {
                uint base = (start + pl) * kvd4 + kvh * hd4;
                uint d = lane;
                for (; d + 8u < hd4; d += 16u) {
                    partial += dot(qs[d], kc[base + d]) + dot(qs[d + 8u], kc[base + d + 8u]);
                }
                if (d < hd4) partial += dot(qs[d], kc[base + d]);
            }
            pbuf[pb * 128u + t] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = -3.0e38f;
        if (t < n) {
            uint b0 = (t >> 4u) * 128u + (t & 15u) * 8u;
            float sum = 0.0f;
            for (uint i = 0u; i < 8u; ++i) sum += pbuf[b0 + i];
            s = sum * p.scale;
        }
        float bm = max(m, tg_max_128(s, lane_sg, sg, red));
        float corr = exp(m - bm);
        float pv = (t < n) ? exp(s - bm) : 0.0f;
        pr[t] = pv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        l = l * corr + tg_sum_128(pv, lane_sg, sg, red);
        acc *= corr;
        if (t < hd4) {
            uint j = 0u;
            for (; j + 4u <= n; j += 4u) {
                uint vb = (start + j) * kvd4 + kvh * hd4 + t;
                acc += (pr[j] * vc[vb] + pr[j + 1u] * vc[vb + kvd4])
                     + (pr[j + 2u] * vc[vb + 2u * kvd4] + pr[j + 3u] * vc[vb + 3u * kvd4]);
            }
            for (; j < n; ++j) {
                acc += pr[j] * vc[(start + j) * kvd4 + kvh * hd4 + t];
            }
        }
        m = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.direct != 0u) {
        float inv = 1.0f / max(l, 1.0e-30f);
        if (t < hd4) {
            float4 r = acc * inv;
            uint o = (p.row_off * p.n_qh + h) * hd + 4u * t;
            out[o] = r.x; out[o + 1u] = r.y; out[o + 2u] = r.z; out[o + 3u] = r.w;
        }
    } else {
        uint pb0 = p.part_off + (h * p.n_splits + sp) * (hd + 2u);
        if (t < hd4) {
            part[pb0 + 4u * t] = acc.x; part[pb0 + 4u * t + 1u] = acc.y;
            part[pb0 + 4u * t + 2u] = acc.z; part[pb0 + 4u * t + 3u] = acc.w;
        }
        if (t == 0u) {
            part[pb0 + hd] = m;
            part[pb0 + hd + 1u] = l;
        }
    }
}

kernel void g4_attn_prefill(
    const device float4* q [[buffer(0)]],
    const device float4* kc [[buffer(1)]],
    const device float4* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device float4* qkw [[buffer(4)]],
    const device float4* cos_tbl [[buffer(5)]],
    const device float4* sin_tbl [[buffer(6)]],
    constant AttnPrefillParams& p [[buffer(7)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint lane_sg [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = wg.x;
    uint qt = wg.y;
    if (qt >= p.n_tokens) return;
    uint hd = p.hd;
    uint hd4 = hd >> 2u;
    uint group = max(p.n_qh / p.n_kvh, 1u);
    uint kvh = min(h / group, p.n_kvh - 1u);
    uint kvd4 = p.n_kvh * hd4;
    uint len = p.start_pos + qt + 1u;
    uint lo = (p.window > 0u && len > p.window) ? (len - p.window) : 0u;
    uint hi = len;

    threadgroup float4 qs[128];
    threadgroup float pbuf[1024];
    threadgroup float pr[128];
    threadgroup float red[4];

    if (t < hd4) qs[t] = q[(qt * p.n_qh + h) * hd4 + t];
    if (p.fuse_qnorm != 0u) {
        float ss = (t < hd4) ? dot(qs[t], qs[t]) : 0.0f;
        float total = tg_sum_128(ss, lane_sg, sg, red);
        float inv = rsqrt(total / float(hd) + p.eps);
        if (t < hd4) qs[t] = qs[t] * inv * qkw[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r4 = p.n_rot >> 3u;
        uint ct_off = qt * half_r4;
        for (uint i4 = t; i4 < half_r4; i4 += 128u) {
            float4 c = cos_tbl[ct_off + i4];
            float4 sn = sin_tbl[ct_off + i4];
            float4 x0 = qs[i4];
            float4 x1 = qs[half_r4 + i4];
            qs[i4] = x0 * c - x1 * sn;
            qs[half_r4 + i4] = x1 * c + x0 * sn;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ps = t >> 3u;
    uint lane = t & 7u;
    float m = -3.0e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint start = lo; start < hi; start += 128u) {
        uint n = min(128u, hi - start);
        uint n_pb = (n + 15u) >> 4u;
        for (uint pb = 0u; pb < n_pb; ++pb) {
            uint pl = pb * 16u + ps;
            float partial = 0.0f;
            if (pl < n) {
                uint base = (start + pl) * kvd4 + kvh * hd4;
                uint d = lane;
                for (; d + 8u < hd4; d += 16u) {
                    partial += dot(qs[d], kc[base + d]) + dot(qs[d + 8u], kc[base + d + 8u]);
                }
                if (d < hd4) partial += dot(qs[d], kc[base + d]);
            }
            pbuf[pb * 128u + t] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = -3.0e38f;
        if (t < n) {
            uint b0 = (t >> 4u) * 128u + (t & 15u) * 8u;
            float sum = 0.0f;
            for (uint i = 0u; i < 8u; ++i) sum += pbuf[b0 + i];
            s = sum * p.scale;
        }
        float bm = max(m, tg_max_128(s, lane_sg, sg, red));
        float corr = exp(m - bm);
        float pv = (t < n) ? exp(s - bm) : 0.0f;
        pr[t] = pv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        l = l * corr + tg_sum_128(pv, lane_sg, sg, red);
        acc *= corr;
        if (t < hd4) {
            uint j = 0u;
            for (; j + 4u <= n; j += 4u) {
                uint vb = (start + j) * kvd4 + kvh * hd4 + t;
                acc += (pr[j] * vc[vb] + pr[j + 1u] * vc[vb + kvd4])
                     + (pr[j + 2u] * vc[vb + 2u * kvd4] + pr[j + 3u] * vc[vb + 3u * kvd4]);
            }
            for (; j < n; ++j) {
                acc += pr[j] * vc[(start + j) * kvd4 + kvh * hd4 + t];
            }
        }
        m = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv = 1.0f / max(l, 1.0e-30f);
    if (t < hd4) {
        float4 r = acc * inv;
        uint o = (qt * p.n_qh + h) * hd + 4u * t;
        out[o] = r.x; out[o + 1u] = r.y; out[o + 2u] = r.z; out[o + 3u] = r.w;
    }
}

kernel void g4_attn_combine(
    const device float* part [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant AttnCombineParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    uint h = wg.x;
    uint hd = p.hd;
    uint ns = p.n_splits;
    uint pb_base = p.part_off;
    uint o_base = p.row_off * p.n_qh * hd;
    float mx = -3.0e38f;
    for (uint s = 0u; s < ns; ++s) {
        mx = max(mx, part[pb_base + (h * ns + s) * (hd + 2u) + hd]);
    }
    float ltot = 0.0f;
    for (uint s = 0u; s < ns; ++s) {
        uint b = pb_base + (h * ns + s) * (hd + 2u);
        ltot += part[b + hd + 1u] * exp(part[b + hd] - mx);
    }
    float inv = 1.0f / max(ltot, 1.0e-30f);
    for (uint d = t; d < hd; d += 128u) {
        float a = 0.0f;
        for (uint s = 0u; s < ns; ++s) {
            uint b = pb_base + (h * ns + s) * (hd + 2u);
            a += part[b + d] * exp(part[b + hd] - mx);
        }
        out[o_base + h * hd + d] = a * inv;
    }
}

kernel void g4_ple_gate(
    const device float* gt [[buffer(0)]],
    const device float* ple [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant PleGateParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.len) return;
    uint t = gid / p.n_ple;
    uint j = gid - t * p.n_ple;
    out[gid] = gelu_tanh_f32(gt[gid]) * ple[t * p.row + p.off + j];
}

kernel void g4_add_rms(
    device float* x [[buffer(0)]],
    const device float* o [[buffer(1)]],
    const device float* w_post [[buffer(2)]],
    const device float* w_next [[buffer(3)]],
    device float* xn [[buffer(4)]],
    constant AddRmsParams& p [[buffer(5)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = wg.x;
    if (row >= p.n_rows) return;
    threadgroup float smem[8];
    uint dim = p.dim;
    uint base = row * dim;
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = o[base + i];
        ss += v * v;
    }
    float inv_o = rsqrt(tg_sum_256(ss, lane, sg, smem) / float(dim) + p.post_eps);
    float ssx = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float nx = (x[base + i] + o[base + i] * inv_o * w_post[i]) * p.scale;
        x[base + i] = nx;
        ssx += nx * nx;
    }
    if (p.has_next != 0u) {
        float inv = rsqrt(tg_sum_256(ssx, lane, sg, smem) / float(dim) + p.eps);
        for (uint i = tid; i < dim; i += 256u) {
            xn[base + i] = x[base + i] * inv * w_next[i];
        }
    }
}

kernel void g4_add_rms4(
    device float4* x [[buffer(0)]],
    const device float4* o [[buffer(1)]],
    const device float4* w_post [[buffer(2)]],
    const device float4* w_next [[buffer(3)]],
    device float4* xn [[buffer(4)]],
    constant AddRmsParams& p [[buffer(5)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = wg.x;
    if (row >= p.n_rows) return;
    threadgroup float smem[8];
    uint d4 = p.dim >> 2u;
    uint b4 = row * d4;
    float4 xv[8], ov[8];
    float ss = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        uint idx = tid + k * 256u;
        if (idx < d4) {
            xv[k] = x[b4 + idx];
            ov[k] = o[b4 + idx];
            ss += dot(ov[k], ov[k]);
        } else {
            xv[k] = float4(0.0f);
            ov[k] = float4(0.0f);
        }
    }
    float inv_o = rsqrt(tg_sum_256(ss, lane, sg, smem) / float(p.dim) + p.post_eps);
    float ssx = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        uint idx = tid + k * 256u;
        if (idx < d4) {
            float4 nx = (xv[k] + ov[k] * inv_o * w_post[idx]) * p.scale;
            xv[k] = nx;
            x[b4 + idx] = nx;
            ssx += dot(nx, nx);
        }
    }
    if (p.has_next != 0u) {
        float inv = rsqrt(tg_sum_256(ssx, lane, sg, smem) / float(p.dim) + p.eps);
        for (uint k = 0u; k < 8u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < d4) {
                xn[b4 + idx] = xv[k] * inv * w_next[idx];
            }
        }
    }
}

kernel void g4_add_rms2(
    device float4* x [[buffer(0)]],
    const device float4* f [[buffer(1)]],
    const device float4* w1 [[buffer(2)]],
    const device float4* pv [[buffer(3)]],
    const device float4* w2 [[buffer(4)]],
    const device float4* w_next [[buffer(5)]],
    device float4* xn [[buffer(6)]],
    constant AddRmsParams& p [[buffer(7)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = wg.x;
    if (row >= p.n_rows) return;
    threadgroup float smem[24];
    uint d4 = p.dim >> 2u;
    uint b4 = row * d4;
    if (d4 <= 768u) {
        float4 xv[3], fv[3], pr[3];
        float ssf = 0.0f, ssp = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 3u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < d4) {
                xv[k] = x[b4 + idx];
                fv[k] = f[b4 + idx];
                pr[k] = pv[b4 + idx];
                ssf += dot(fv[k], fv[k]);
                ssp += dot(pr[k], pr[k]);
            } else {
                xv[k] = float4(0.0f);
                fv[k] = float4(0.0f);
                pr[k] = float4(0.0f);
            }
        }
        // Combined ssf + ssp reduction (1 barrier pair into smem[0..7] and smem[8..15]).
        float sf = simd_sum(ssf);
        float sp = simd_sum(ssp);
        if (lane == 0u) {
            smem[sg] = sf;
            smem[8u + sg] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tf = (lane < 8u) ? smem[lane] : 0.0f;
            float tp = (lane < 8u) ? smem[8u + lane] : 0.0f;
            tf = simd_sum(tf);
            tp = simd_sum(tp);
            if (lane == 0u) {
                smem[0] = tf;
                smem[8] = tp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_f = rsqrt(smem[0] / float(p.dim) + p.post_eps);
        float inv_p = rsqrt(smem[8] / float(p.dim) + p.post_eps);
        float ssx = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 3u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < d4) {
                float4 x1 = xv[k] + fv[k] * inv_f * w1[idx];
                float4 nx = (x1 + pr[k] * inv_p * w2[idx]) * p.scale;
                xv[k] = nx;
                x[b4 + idx] = nx;
                ssx += dot(nx, nx);
            }
        }
        if (p.has_next != 0u) {
            float sx = simd_sum(ssx);
            if (lane == 0u) smem[16u + sg] = sx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tx = (lane < 8u) ? smem[16u + lane] : 0.0f;
                tx = simd_sum(tx);
                if (lane == 0u) smem[16] = tx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = rsqrt(smem[16] / float(p.dim) + p.eps);
            #pragma unroll
            for (uint k = 0u; k < 3u; ++k) {
                uint idx = tid + k * 256u;
                if (idx < d4) {
                    xn[b4 + idx] = xv[k] * inv * w_next[idx];
                }
            }
        }
        return;
    }
    float ssf = 0.0f, ssp = 0.0f;
    for (uint idx = tid; idx < d4; idx += 256u) {
        float4 fv = f[b4 + idx];
        float4 pr = pv[b4 + idx];
        ssf += dot(fv, fv);
        ssp += dot(pr, pr);
    }
    float sf = simd_sum(ssf);
    float sp = simd_sum(ssp);
    if (lane == 0u) {
        smem[sg] = sf;
        smem[8u + sg] = sp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tf = (lane < 8u) ? smem[lane] : 0.0f;
        float tp = (lane < 8u) ? smem[8u + lane] : 0.0f;
        tf = simd_sum(tf);
        tp = simd_sum(tp);
        if (lane == 0u) {
            smem[0] = tf;
            smem[8] = tp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_f = rsqrt(smem[0] / float(p.dim) + p.post_eps);
    float inv_p = rsqrt(smem[8] / float(p.dim) + p.post_eps);
    float ssx = 0.0f;
    for (uint idx = tid; idx < d4; idx += 256u) {
        float4 x1 = x[b4 + idx] + f[b4 + idx] * inv_f * w1[idx];
        float4 nx = (x1 + pv[b4 + idx] * inv_p * w2[idx]) * p.scale;
        x[b4 + idx] = nx;
        ssx += dot(nx, nx);
    }
    if (p.has_next != 0u) {
        float sx = simd_sum(ssx);
        if (lane == 0u) smem[16u + sg] = sx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tx = (lane < 8u) ? smem[16u + lane] : 0.0f;
            tx = simd_sum(tx);
            if (lane == 0u) smem[16] = tx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(smem[16] / float(p.dim) + p.eps);
        for (uint idx = tid; idx < d4; idx += 256u) {
            xn[b4 + idx] = x[b4 + idx] * inv * w_next[idx];
        }
    }
}

kernel void g4_scale_softcap(
    device float* a [[buffer(0)]],
    constant ScaleSoftcapParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.len) return;
    float v = a[gid] * p.scale;
    if (p.cap > 0.0f) {
        v = p.cap * tanh(clamp(v / p.cap, -15.0f, 15.0f));
    }
    a[gid] = v;
}

inline bool argmax_better(float av, uint ai, float bv, uint bi) {
    return av > bv || (av == bv && ai < bi);
}

kernel void g4_argmax_part(
    const device float* logits [[buffer(0)]],
    device float* part [[buffer(1)]],
    constant ArgmaxParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = wg.y;
    uint lbase = b * p.stride;
    uint pbase = b * p.n_parts * 2u;
    float best_v = -3.0e38f;
    uint best_i = 0xffffffffu;
    // Because scale > 0 and tanh(v / cap) are monotonic, argmax on raw unscaled logits is exact.
    // Read float4 (4x fewer loads) and apply scale/softcap once to the winner in g4_argmax_final.
    uint stride = p.n_parts * 256u;
    if ((p.stride & 3u) == 0u) {
        uint n4 = p.vocab >> 2u;
        const device float4* logits4 = reinterpret_cast<const device float4*>(logits + lbase);
        for (uint i4 = wg.x * 256u + tid; i4 < n4; i4 += stride) {
            float4 v = logits4[i4];
            uint base_i = i4 << 2u;
            if (argmax_better(v.x, base_i,      best_v, best_i)) { best_v = v.x; best_i = base_i; }
            if (argmax_better(v.y, base_i + 1u, best_v, best_i)) { best_v = v.y; best_i = base_i + 1u; }
            if (argmax_better(v.z, base_i + 2u, best_v, best_i)) { best_v = v.z; best_i = base_i + 2u; }
            if (argmax_better(v.w, base_i + 3u, best_v, best_i)) { best_v = v.w; best_i = base_i + 3u; }
        }
        uint tail_base = n4 << 2u;
        if (wg.x == 0u && tid < (p.vocab - tail_base)) {
            uint i = tail_base + tid;
            float v = logits[lbase + i];
            if (argmax_better(v, i, best_v, best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (uint i = wg.x * 256u + tid; i < p.vocab; i += stride) {
            float v = logits[lbase + i];
            if (argmax_better(v, i, best_v, best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && argmax_better(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        part[pbase + wg.x * 2u] = sv[0];
        part[pbase + wg.x * 2u + 1u] = as_type<float>(si[0]);
    }
}

kernel void g4_argmax_final(
    const device float* part [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant ArgmaxParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = wg.x;
    uint pbase = b * p.n_parts * 2u;
    float best_v = -3.0e38f;
    uint best_i = 0xffffffffu;
    for (uint i = tid; i < p.n_parts; i += 256u) {
        float v = part[pbase + i * 2u];
        uint id = as_type<uint>(part[pbase + i * 2u + 1u]);
        if (argmax_better(v, id, best_v, best_i)) {
            best_v = v;
            best_i = id;
        }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && argmax_better(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float v = sv[0];
        if (p.scale != 1.0f || p.cap > 0.0f) {
            v *= p.scale;
            if (p.cap > 0.0f) {
                v = p.cap * tanh(clamp(v / p.cap, -15.0f, 15.0f));
            }
        }
        out[b * 2u] = v;
        out[b * 2u + 1u] = as_type<float>(si[0]);
    }
}

inline uint sample_hash2(uint a, uint b) {
    uint x = (a * 0x9E3779B1u) ^ (b + 0x7F4A7C15u);
    x ^= (x >> 16u);
    x *= 0x85EBCA6Bu;
    x ^= (x >> 13u);
    x *= 0xC2B2AE35u;
    x ^= (x >> 16u);
    return x;
}

inline float sample_gumbel_noise(uint idx, uint lo, uint hi) {
    uint h = sample_hash2(sample_hash2(idx, lo), hi);
    float u = (float(h >> 8u) + 0.5f) * (1.0f / 16777216.0f);
    return -log(-log(u));
}

inline float sample_apply_ss(float v, float scale, float cap) {
    if (scale != 1.0f) v *= scale;
    if (cap > 0.0f) v = cap * tanh(clamp(v / cap, -15.0f, 15.0f));
    return v;
}

struct SampleBest3 {
    float v;
    uint i;
    uint e;
};

inline SampleBest3 sample_reduce_best_256(
    float v,
    uint i,
    uint e,
    uint lane,
    uint sg,
    threadgroup float* sv,
    threadgroup uint* si,
    threadgroup uint* se)
{
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(v, off);
        uint oi = simd_shuffle_xor(i, off);
        uint oe = simd_shuffle_xor(e, off);
        if (argmax_better(ov, oi, v, i)) {
            v = ov; i = oi; e = oe;
        }
    }
    if (lane == 0u) {
        sv[sg] = v; si[sg] = i; se[sg] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? sv[lane] : -3.0e38f;
        uint ti = (lane < 8u) ? si[lane] : 0xffffffffu;
        uint te = (lane < 8u) ? se[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(tv, off);
            uint oi = simd_shuffle_xor(ti, off);
            uint oe = simd_shuffle_xor(te, off);
            if (argmax_better(ov, oi, tv, ti)) {
                tv = ov; ti = oi; te = oe;
            }
        }
        if (lane == 0u) {
            sv[0] = tv; si[0] = ti; se[0] = te;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SampleBest3 res = { sv[0], si[0], se[0] };
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline SampleBest3 sample_reduce_best_256_db(
    float v,
    uint i,
    uint e,
    uint lane,
    uint sg,
    threadgroup float* sv,
    threadgroup uint* si,
    threadgroup uint* se)
{
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(v, off);
        uint oi = simd_shuffle_xor(i, off);
        uint oe = simd_shuffle_xor(e, off);
        if (argmax_better(ov, oi, v, i)) {
            v = ov; i = oi; e = oe;
        }
    }
    if (lane == 0u) {
        sv[sg] = v; si[sg] = i; se[sg] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? sv[lane] : -3.0e38f;
        uint ti = (lane < 8u) ? si[lane] : 0xffffffffu;
        uint te = (lane < 8u) ? se[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(tv, off);
            uint oi = simd_shuffle_xor(ti, off);
            uint oe = simd_shuffle_xor(te, off);
            if (argmax_better(ov, oi, tv, ti)) {
                tv = ov; ti = oi; te = oe;
            }
        }
        if (lane == 0u) {
            sv[0] = tv; si[0] = ti; se[0] = te;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return { sv[0], si[0], se[0] };
}

kernel void g4_sample_part(
    const device float* logits [[buffer(0)]],
    device uint* part [[buffer(1)]],
    constant SampleBatchParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr float SENT = -3.0e38f;
    constexpr float VALID = -1.0e38f;
    constexpr uint STRIDE = 136u;
    constexpr uint KMAX = 64u;
    constexpr uint NONE = 0xffffffffu;

    uint b = wg.y;
    SampleRowParam rp = p.rows[b];
    uint lbase = b * p.stride;
    uint base = wg.x * 1024u;
    uint o = (b * p.n_parts + wg.x) * STRIDE;
    bool do_ss = (p.scale != 1.0f || p.cap > 0.0f);

    float v[4];
    float bv = SENT;
    uint bi = NONE;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint gi = base + j * 256u + tid;
        float x = SENT;
        if (gi < p.vocab) {
            x = logits[lbase + gi];
            if (do_ss) x = sample_apply_ss(x, p.scale, p.cap);
        }
        v[j] = x;
        if (x > bv) { bv = x; bi = gi; }
    }

    threadgroup float sv[16];
    threadgroup uint si[16];
    threadgroup uint se[16];

    for (uint r = 0u; r < rp.k; ++r) {
        uint db = (r & 1u) * 8u;
        SampleBest3 best = sample_reduce_best_256_db(bv, bi, 0u, lane, sg, sv + db, si + db, se + db);
        if (tid == 0u) {
            part[o + r] = as_type<uint>(best.v);
            part[o + KMAX + r] = best.i;
        }
        if (r == 0u) {
            float s1 = 0.0f;
            float st = 0.0f;
            if ((rp.flags & 1u) != 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (v[j] > VALID) {
                        float dl = v[j] - best.v;
                        s1 += exp(dl);
                        st += exp(dl * rp.inv_t);
                    }
                }
            }
            float p1 = simd_sum(s1);
            float pt = simd_sum(st);
            if (lane == 0u) { sv[8u + sg] = p1; si[8u + sg] = as_type<uint>(pt); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t1 = simd_sum((lane < 8u) ? sv[8u + lane] : 0.0f);
                float tt = simd_sum((lane < 8u) ? as_type<float>(si[8u + lane]) : 0.0f);
                if (lane == 0u) {
                    part[o + 2u * KMAX] = as_type<uint>(best.v);
                    part[o + 2u * KMAX + 1u] = as_type<uint>(tt);
                    part[o + 2u * KMAX + 2u] = as_type<uint>(t1);
                }
            }
            float gs = SENT;
            uint gi_best = NONE;
            if ((rp.flags & 2u) != 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (v[j] > VALID) {
                        uint id = base + j * 256u + tid;
                        float sc = v[j] * rp.inv_t + sample_gumbel_noise(id, rp.seed_lo, rp.seed_hi);
                        if (argmax_better(sc, id, gs, gi_best)) {
                            gs = sc;
                            gi_best = id;
                        }
                    }
                }
            }
            SampleBest3 g = sample_reduce_best_256_db(gs, gi_best, 0u, lane, sg, sv, si, se);
            if (tid == 0u) {
                part[o + 2u * KMAX + 3u] = as_type<uint>(g.v);
                part[o + 2u * KMAX + 4u] = g.i;
                float gl = 0.0f;
                if (g.i != NONE) {
                    gl = logits[lbase + g.i];
                    if (do_ss) gl = sample_apply_ss(gl, p.scale, p.cap);
                }
                part[o + 2u * KMAX + 5u] = as_type<uint>(gl);
            }
        }
        if (bi == best.i) {
            bv = SENT;
            bi = NONE;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint gi = base + j * 256u + tid;
                if (gi == best.i) v[j] = SENT;
                if (v[j] > bv) { bv = v[j]; bi = gi; }
            }
        }
    }
}

kernel void g4_sample_final(
    const device uint* part [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant SampleBatchParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr float SENT = -3.0e38f;
    constexpr float VALID = -1.0e38f;
    constexpr uint STRIDE = 136u;
    constexpr uint KMAX = 64u;
    constexpr uint NONE = 0xffffffffu;

    uint b = wg.x;
    SampleRowParam rp = p.rows[b];
    uint np = p.n_parts;
    uint pbase = b * np * STRIDE;
    uint obase = b * STRIDE;

    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup uint se[8];

    float mx = SENT;
    for (uint w = tid; w < np; w += 256u) {
        mx = max(mx, as_type<float>(part[pbase + w * STRIDE + 2u * KMAX]));
    }
    float gmax = sample_reduce_best_256(mx, 0u, 0u, lane, sg, sv, si, se).v;

    float sum_t = 0.0f;
    float sum_1 = 0.0f;
    if ((rp.flags & 1u) != 0u) {
        float a = 0.0f, bb = 0.0f;
        for (uint w = tid; w < np; w += 256u) {
            uint mo = pbase + w * STRIDE + 2u * KMAX;
            float dm = as_type<float>(part[mo]) - gmax;
            a += as_type<float>(part[mo + 1u]) * exp(dm * rp.inv_t);
            bb += as_type<float>(part[mo + 2u]) * exp(dm);
        }
        sum_t = tg_sum_256(a, lane, sg, sv);
        sum_1 = tg_sum_256(bb, lane, sg, sv);
    }

    float g_score = 0.0f;
    uint g_id = 0u;
    float g_logit = 0.0f;
    if ((rp.flags & 2u) != 0u) {
        float gs = SENT;
        uint gi = NONE;
        uint ge = 0u;
        for (uint w = tid; w < np; w += 256u) {
            uint mo = pbase + w * STRIDE + 2u * KMAX;
            float sc = as_type<float>(part[mo + 3u]);
            uint id = part[mo + 4u];
            if (id != NONE && argmax_better(sc, id, gs, gi)) {
                gs = sc; gi = id; ge = w;
            }
        }
        SampleBest3 g = sample_reduce_best_256(gs, gi, ge, lane, sg, sv, si, se);
        g_score = g.v;
        g_id = g.i;
        if (g.i != NONE) {
            g_logit = as_type<float>(part[pbase + g.e * STRIDE + 2u * KMAX + 5u]);
        }
    }

    // Each thread caches its owned part(s) (tid and tid+256) in registers so only the winning
    // thread per rank reads the next entry from global memory (256x fewer global reads).
    uint h0 = 0u, h1 = 0u;
    float v0 = SENT, v1 = SENT;
    uint i0 = NONE, i1 = NONE;
    if (tid < np) {
        uint po = pbase + tid * STRIDE;
        v0 = as_type<float>(part[po]);
        i0 = part[po + KMAX];
    }
    if (tid + 256u < np) {
        uint po = pbase + (tid + 256u) * STRIDE;
        v1 = as_type<float>(part[po]);
        i1 = part[po + KMAX];
    }
    uint n_out = 0u;
    for (uint r = 0u; r < rp.k; ++r) {
        float bv = SENT;
        uint bi = NONE;
        uint be = 0u;
        if (tid < np && h0 < rp.k && v0 > VALID) {
            bv = v0; bi = i0; be = tid;
        }
        if (tid + 256u < np && h1 < rp.k && v1 > VALID && argmax_better(v1, i1, bv, bi)) {
            bv = v1; bi = i1; be = tid + 256u;
        }
        SampleBest3 best = sample_reduce_best_256(bv, bi, be, lane, sg, sv, si, se);
        if (best.v > VALID) {
            if (tid == 0u) {
                out[obase + 8u + r] = best.i;
                out[obase + 8u + KMAX + r] = as_type<uint>(best.v);
            }
            if (best.e == tid) {
                h0 += 1u;
                if (h0 < rp.k) {
                    uint po = pbase + tid * STRIDE;
                    v0 = as_type<float>(part[po + h0]);
                    i0 = part[po + KMAX + h0];
                } else {
                    v0 = SENT; i0 = NONE;
                }
            } else if (best.e == tid + 256u) {
                h1 += 1u;
                if (h1 < rp.k) {
                    uint po = pbase + (tid + 256u) * STRIDE;
                    v1 = as_type<float>(part[po + h1]);
                    i1 = part[po + KMAX + h1];
                } else {
                    v1 = SENT; i1 = NONE;
                }
            }
            n_out = r + 1u;
        } else {
            break;
        }
    }

    if (tid == 0u) {
        out[obase + 0u] = as_type<uint>(gmax);
        out[obase + 1u] = as_type<uint>(sum_t);
        out[obase + 2u] = as_type<uint>(sum_1);
        out[obase + 3u] = g_id;
        out[obase + 4u] = as_type<uint>(g_logit);
        out[obase + 5u] = n_out;
        out[obase + 6u] = as_type<uint>(g_score);
        out[obase + 7u] = 0u;
    }
}
"#;
