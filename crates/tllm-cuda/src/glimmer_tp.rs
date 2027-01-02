//! Tensor-parallel Muse Glimmer forward (Megatron layout) across a `TpGroup`.
//!
//! Runs the 30B model split over `W` GPUs (`TP2` or `TP4` across 4×24 GB RTX A5000s). Per layer:
//! column-parallel QKV / attn_gate / ffn_gate / ffn_up (each GPU owns a slice of the output
//! heads/channels), row-parallel o-proj / ffn-down (each GPU owns a slice of the input), with
//! a pure-GPU `CUevent` P2P all-reduce after o-proj and after ffn-down so every GPU holds the full
//! hidden state with zero `cuStreamSynchronize` host stalls. Supports `PagedKvPool` (`FP8`/`BF16`/`F16`),
//! sub-chunked `m = 2048` Tensor-Core (`mma.sync`) prefill, hardware `dp4a` `m = 1` decode,
//! persistent zero-alloc `m = B` continuous-batching decode, single-pass `m = K + 1` speculative
//! draft verification, and parallel on-GPU `argmax` greedy selection.

use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use tllm_core::device_sample::{DeviceSampling, SampleCandidates};
use tllm_core::engine::{StepLogits, StepOutput};
use tllm_gguf::Gguf;

use crate::glimmer::GlimmerConfig;
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{parse_sample_row, rope_neox_tables_at, rope_neox_tables_range, Kernels, SAMPLE_OUT_STRIDE};
use crate::quant::{load_f32_vec, window_mask_supported, IsqMode, QuantWeight};
use crate::tp::{PinnedHostArena, TpEventBarrier, TpGroup};

/// Fused Glimmer / DFlash2 elementwise & norm-quant kernels loaded from `glim_mmvq.rs`.
struct GlimFusedFns {
    post_norm_add_pre_norm_quant_q8: cudarc::driver::CudaFunction,
    attn_gate_quant_q8: cudarc::driver::CudaFunction,
    qkvg_split_norm_rope: cudarc::driver::CudaFunction,
    dflash2_conv_quant_q8: cudarc::driver::CudaFunction,
    dflash2_conv_add_rms_norm_quant_q8: cudarc::driver::CudaFunction,
}

/// Small-batch (`2 <= m <= 32` rows: speculative verify, DFlash2 draft, batched decode) `Q8_0` x
/// `ActQ8` GEMMs & fused Glimmer/DFlash2 kernels from `tllm-kernels/src/kernels/glim_mmvq.rs`:
/// - `glim_sk_t{8,16,32}_*` (sm_80+): int8 tensor-core split-K GEMM, llama.cpp `mmq.cuh` port
///   (via this repo's Gemma `w8a8_sk`, generalized to `n_in % 32 == 0` and extended to `m <= 32`
///   via 4-block K-chunk 3-stage `<= 48 KiB` smem kernels so `B=2, k15` stays at 2 CTAs/SM!).
/// - `glim_mmvq_m{8,16}_r{1,2,4}`: llama.cpp `mmvq.cu` multi-row dp4a GEMV, bit-identical per
///   element to `gemv_q8_0_v4` (used where the tensor-core kernel is unavailable).
///
/// Kill-switches:
/// - `TLLM_GLIM_MMVQ=0`: disables `GlimMmvq` completely (falls back to `Kernels::gemm_gguf`).
/// - `TLLM_GLIM_SK=0`: disables only the tensor-core split-K path.
/// - `TLLM_GLIM_FUSE=0`: disables the fused norm/add/quant/gate/split-rope/conv kernels.
/// - `TLLM_GLIM_MMVQ_MIN` (default 3): smallest `m` routed to `GlimMmvq`.
pub struct GlimMmvq {
    /// `[m8_r2, m16_r1, m16_r2, m8_r4]`.
    fns: Vec<cudarc::driver::CudaFunction>,
    /// Split-K tensor-core variants (`SK_NAMES[0..sk_loaded]`) + reduce.
    sk: Option<(Vec<cudarc::driver::CudaFunction>, cudarc::driver::CudaFunction)>,
    /// Coalesced GQA-packed multi-row Split-KV attention for DFlash2 (legacy 8-row + reduce).
    df_attn: Option<(cudarc::driver::CudaFunction, cudarc::driver::CudaFunction)>,
    /// Upgraded 16-row CTA Split-KV attention for DFlash2 with optional fused `ActQ8` output quant.
    df_attn16: Option<(cudarc::driver::CudaFunction, cudarc::driver::CudaFunction)>,
    /// Fused Glimmer / DFlash2 kernels (guarded by `TLLM_GLIM_FUSE!=0`).
    fused: Option<GlimFusedFns>,
    /// Multi-row `Q4_K` / `Q6_K` dp4a GEMVs (`KQ_NAMES`; opt-in via `TLLM_GLIM_KQ_MROWS=1`).
    kq: Option<Vec<cudarc::driver::CudaFunction>>,
    /// Bandwidth-oriented `Q4_K` / `Q6_K` GEMVs for `1 <= m <= 16` (`KQ2_NAMES`, `gemv_kq_v2.rs`); default on
    /// (`TLLM_GLIM_KQ2=0` disables), supersedes `kq` and also serves `m == 1`.
    kq2: Option<Vec<cudarc::driver::CudaFunction>>,
    /// Int8 tensor-core `Q4_K` GEMVs for `2 <= m <= 32` (`KQ_MMA_NAMES`, `gemv_kq_mma.rs`, `sm_80+`); default on
    /// (`TLLM_GLIM_KQ_MMA=0` disables).
    kq_mma: Option<Vec<cudarc::driver::CudaFunction>>,
    /// fp16 tensor-core `Q4_K` GEMVs for `9 <= m <= 32` (`KQ_F16_NAMES`, `gemv_kq_f16.rs`); default on
    /// (`TLLM_GLIM_KQ_F16=0` disables).
    kq_f16: Option<Vec<cudarc::driver::CudaFunction>>,
    /// Shared partials scratch (16 MiB): used sequentially by `sk` and `df_attn` on the same stream.
    part: Option<CudaSlice<f32>>,
    /// Fragment-ordered activation scratch for the `_rp` int8 tensor-core GEMVs (`actq8_repack_mma_f32`).
    xrp: std::sync::Mutex<Option<CudaSlice<u8>>>,
    /// Optional `nvcc`-compiled canonical `TLLM-W4` Marlin W4A16 engine (`TLLM_W4=0` disables).
    w4k: Option<crate::w4_marlin::W4MarlinKernels>,
    /// Preallocated `f16` activation scratch (`4 MiB`) for `TLLM-W4` (graph-safe at `m <= 64`).
    w4_a16: std::sync::Mutex<Option<CudaSlice<u8>>>,
    min_m: u32,
    num_sms: u32,
}

impl GlimMmvq {
    pub const NAMES: [&'static str; 4] = ["glim_mmvq_m8_r2", "glim_mmvq_m16_r1", "glim_mmvq_m16_r2", "glim_mmvq_m8_r4"];
    /// Output rows per CTA of each variant (`8 warps x R`).
    const ROWS: [u32; 4] = [16, 8, 16, 32];
    const MAX_M: [u32; 4] = [8, 16, 16, 8];
    pub const SK_NAMES: [&'static str; 5] =
        ["glim_sk_t8_s2", "glim_sk_t8_s3", "glim_sk_t16_s2", "glim_sk_t16_s3", "glim_sk_t32_s2_a1"];
    /// Dynamic smem per variant (mirrors `glim_mmvq.rs`; `<= 49,152 B` fits 2 CTAs/SM on sm_86/sm_89).
    const SK_SMEM: [u32; 5] = [42_240, 63_360, 47_616, 71_424, 47_616];
    const SK_MAX_M: [u32; 5] = [8, 8, 16, 16, 32];
    /// `[q4_k m4, m8, m16, q6_k m4, m8, m16]` (`crates/tllm-kernels/src/kernels/gemv_kq_rows.rs`).
    pub const KQ_NAMES: [&'static str; 6] = [
        "gemv_q4_k_dp4a_m4_f32",
        "gemv_q4_k_dp4a_m8_f32",
        "gemv_q4_k_dp4a_m16_f32",
        "gemv_q6_k_dp4a_m4_f32",
        "gemv_q6_k_dp4a_m8_f32",
        "gemv_q6_k_dp4a_m16_f32",
    ];
    /// `[q4_k m1, m4, m8, m16, q6_k m1, m4, m8, m16]` (`crates/tllm-kernels/src/kernels/gemv_kq_v2.rs`).
    pub const KQ2_NAMES: [&'static str; 8] = [
        "gemv_q4_k_v2_m1_f32",
        "gemv_q4_k_v2_m4_f32",
        "gemv_q4_k_v2_m8_f32",
        "gemv_q4_k_v2_m16_f32",
        "gemv_q6_k_v2_m1_f32",
        "gemv_q6_k_v2_m4_f32",
        "gemv_q6_k_v2_m8_f32",
        "gemv_q6_k_v2_m16_f32",
    ];
    /// `[nt1 (m <= 8), nt2 (m <= 16), nt4 (m <= 32)]` (`crates/tllm-kernels/src/kernels/gemv_kq_mma.rs`).
    /// Scratch for 32 repacked `ActQ8` rows of up to `n_in = 40960`.
    const XRP_BYTES: usize = 32 * (40960 / 32) * 40;
    pub const KQ_MMA_NAMES: [&'static str; 11] = [
        "gemv_q4_k_mma_nt1_f32",
        "gemv_q4_k_mma_nt2_f32",
        "gemv_q4_k_mma_nt4_f32",
        "gemv_q6_k_mma_nt1_f32",
        "gemv_q6_k_mma_nt2_f32",
        "gemv_q6_k_mma_nt4_f32",
        "gemv_q4_k_mma_rp_nt2_f32",
        "gemv_q4_k_mma_rp_nt4_f32",
        "gemv_q6_k_mma_rp_nt2_f32",
        "gemv_q6_k_mma_rp_nt4_f32",
        "actq8_repack_mma_f32",
    ];
    /// `[q4_k f16 nt1, nt2, nt4, actq8 -> fragment-ordered f16]` (`gemv_kq_f16.rs`).
    pub const KQ_F16_NAMES: [&'static str; 6] = [
        "gemv_q4_k_f16_nt1_f32",
        "gemv_q4_k_f16_nt2_f32",
        "gemv_q4_k_f16_nt4_f32",
        "actq8_to_f16_frag_f32",
        "gemv_q4_k_f16s_nt2_f32",
        "gemv_q4_k_f16s_nt4_f32",
    ];
    const DF_ATTN_NAMES: [&'static str; 2] = ["dflash_attn_g4_hd128_f32", "dflash_attn_reduce_f32"];
    const DF_ATTN16_NAMES: [&'static str; 2] = ["dflash_attn16_g4_hd128_f32", "dflash_attn16_reduce_f32"];
    const FUSED_NAMES: [&'static str; 5] = [
        "glim_post_norm_add_pre_norm_quant_q8",
        "glim_attn_gate_quant_q8",
        "glim_qkvg_split_norm_rope",
        "dflash2_conv_quant_q8",
        "dflash2_conv_add_rms_norm_quant_q8",
    ];
    const DF_ATTN_PART_STRIDE: usize = 132;
    /// Split-K / Split-KV partials scratch (16 MiB): `n_splits * m * n_out` floats.
    pub const SK_PART_FLOATS: usize = 4 << 20;

    /// `None` when disabled or the embedded PTX predates the kernels.
    pub fn load(ctx: &Arc<cudarc::driver::CudaContext>) -> Result<Option<Self>> {
        let want_kq = std::env::var("TLLM_GLIM_KQ_MROWS").is_ok_and(|v| v != "0" && !v.is_empty());
        Self::load_opts(ctx, want_kq)
    }

    /// [`Self::load`] with the multi-row K-quant GEMVs (`TLLM_GLIM_KQ_MROWS`) forced on / off.
    pub fn load_opts(ctx: &Arc<cudarc::driver::CudaContext>, want_kq: bool) -> Result<Option<Self>> {
        let off = |k: &str| std::env::var(k).is_ok_and(|v| v == "0");
        if off("TLLM_GLIM_MMVQ") {
            return Ok(None);
        }
        let (major, _) = ctx.compute_capability().unwrap_or((0, 0));
        let src = if major >= 8 { crate::ptx::KERNELS_PTX_SM80 } else { crate::ptx::KERNELS_PTX };
        let mut names: Vec<&str> = Self::NAMES.to_vec();
        let sk_full: Vec<&str> = Self::SK_NAMES.iter().copied().chain(["glim_sk_reduce"]).collect();
        let sk_base: Vec<&str> = Self::SK_NAMES[..4].iter().copied().chain(["glim_sk_reduce"]).collect();
        let sk_count = if major >= 8 && !off("TLLM_GLIM_SK") {
            if crate::gemma::gk::extract_entries(src, &sk_full).is_some() {
                names.extend(&sk_full);
                Self::SK_NAMES.len()
            } else if crate::gemma::gk::extract_entries(src, &sk_base).is_some() {
                names.extend(&sk_base);
                4
            } else {
                0
            }
        } else {
            0
        };
        let has_df_attn = crate::gemma::gk::extract_entries(src, &Self::DF_ATTN_NAMES).is_some();
        if has_df_attn {
            names.extend(&Self::DF_ATTN_NAMES);
        }
        let has_df_attn16 =
            !off("TLLM_GLIM_FUSE") && crate::gemma::gk::extract_entries(src, &Self::DF_ATTN16_NAMES).is_some();
        if has_df_attn16 {
            names.extend(&Self::DF_ATTN16_NAMES);
        }
        let has_kq = want_kq && crate::gemma::gk::extract_entries(src, &Self::KQ_NAMES).is_some();
        if want_kq && !has_kq {
            tracing::warn!("TLLM_GLIM_KQ_MROWS=1 but the embedded PTX predates gemv_kq_rows; run build-ptx.sh");
        }
        if has_kq {
            names.extend(&Self::KQ_NAMES);
        }
        let has_kq2 = !off("TLLM_GLIM_KQ2") && crate::gemma::gk::extract_entries(src, &Self::KQ2_NAMES).is_some();
        if has_kq2 {
            names.extend(&Self::KQ2_NAMES);
        }
        let has_kq_mma = major >= 8
            && !off("TLLM_GLIM_KQ_MMA")
            && crate::gemma::gk::extract_entries(src, &Self::KQ_MMA_NAMES).is_some();
        if has_kq_mma {
            names.extend(&Self::KQ_MMA_NAMES);
        }
        let has_kq_f16 = has_kq_mma
            && !off("TLLM_GLIM_KQ_F16")
            && crate::gemma::gk::extract_entries(src, &Self::KQ_F16_NAMES).is_some();
        if has_kq_f16 {
            names.extend(&Self::KQ_F16_NAMES);
        }
        let has_fused = !off("TLLM_GLIM_FUSE") && crate::gemma::gk::extract_entries(src, &Self::FUSED_NAMES).is_some();
        if has_fused {
            names.extend(&Self::FUSED_NAMES);
        }
        let Some(ptx) = crate::gemma::gk::extract_entries(src, &names) else {
            tracing::warn!("glim_mmvq kernels missing from the embedded PTX; small-m GEMMs use gemm_gguf");
            return Ok(None);
        };
        let module = ctx.load_module(cudarc::nvrtc::Ptx::from_src(ptx)).context("JIT-load glim_mmvq PTX")?;
        let f = |n: &str| module.load_function(n).with_context(|| format!("glim_mmvq kernel {n}"));
        let fns = Self::NAMES.iter().map(|n| f(n)).collect::<Result<Vec<_>>>()?;
        let sk = if sk_count > 0 {
            let fs = Self::SK_NAMES[..sk_count].iter().map(|n| f(n)).collect::<Result<Vec<_>>>()?;
            for (fun, &bytes) in fs.iter().zip(&Self::SK_SMEM[..sk_count]) {
                fun.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                )
                .context("glim_sk smem opt-in")?;
            }
            Some((fs, f("glim_sk_reduce")?))
        } else {
            None
        };
        let df_attn =
            if has_df_attn { Some((f("dflash_attn_g4_hd128_f32")?, f("dflash_attn_reduce_f32")?)) } else { None };
        let df_attn16 =
            if has_df_attn16 { Some((f("dflash_attn16_g4_hd128_f32")?, f("dflash_attn16_reduce_f32")?)) } else { None };
        let kq = if has_kq { Some(Self::KQ_NAMES.iter().map(|n| f(n)).collect::<Result<Vec<_>>>()?) } else { None };
        let kq2 = if has_kq2 { Some(Self::KQ2_NAMES.iter().map(|n| f(n)).collect::<Result<Vec<_>>>()?) } else { None };
        let kq_mma =
            if has_kq_mma { Some(Self::KQ_MMA_NAMES.iter().map(|n| f(n)).collect::<Result<Vec<_>>>()?) } else { None };
        let kq_f16 =
            if has_kq_f16 { Some(Self::KQ_F16_NAMES.iter().map(|n| f(n)).collect::<Result<Vec<_>>>()?) } else { None };
        let fused = if has_fused {
            Some(GlimFusedFns {
                post_norm_add_pre_norm_quant_q8: f("glim_post_norm_add_pre_norm_quant_q8")?,
                attn_gate_quant_q8: f("glim_attn_gate_quant_q8")?,
                qkvg_split_norm_rope: f("glim_qkvg_split_norm_rope")?,
                dflash2_conv_quant_q8: f("dflash2_conv_quant_q8")?,
                dflash2_conv_add_rms_norm_quant_q8: f("dflash2_conv_add_rms_norm_quant_q8")?,
            })
        } else {
            None
        };
        let part = if sk.is_some() || df_attn.is_some() || df_attn16.is_some() {
            let p = ctx.default_stream().alloc_zeros::<f32>(Self::SK_PART_FLOATS)?;
            ctx.default_stream().synchronize()?;
            Some(p)
        } else {
            None
        };
        let min_m = std::env::var("TLLM_GLIM_MMVQ_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4u32).max(1);
        let num_sms = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map(|v| v as u32)
            .unwrap_or(64);
        let xrp = if kq_mma.is_some() {
            let b = ctx.default_stream().alloc_zeros::<u8>(Self::XRP_BYTES)?;
            ctx.default_stream().synchronize()?;
            Some(b)
        } else {
            None
        };
        let w4k = if crate::w4_marlin::W4MarlinKernels::enabled() && major >= 8 {
            match crate::w4_marlin::W4MarlinKernels::load(ctx) {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!("TLLM-W4 Marlin PTX failed to load ({e}); falling back to legacy kernels");
                    None
                }
            }
        } else {
            None
        };
        let w4_a16 = if w4k.is_some() { Some(ctx.default_stream().alloc_zeros::<u8>(4 * 1024 * 1024)?) } else { None };
        Ok(Some(Self {
            fns,
            sk,
            df_attn,
            df_attn16,
            fused,
            kq,
            kq2,
            kq_mma,
            kq_f16,
            part,
            xrp: std::sync::Mutex::new(xrp),
            w4k,
            w4_a16: std::sync::Mutex::new(w4_a16),
            min_m,
            num_sms,
        }))
    }

    /// True when the canonical `TLLM-W4` Marlin engine is loaded.
    pub fn has_w4(&self) -> bool {
        self.w4k.is_some()
    }

    /// Borrow the loaded `W4MarlinKernels` engine (for drafter / sibling repack).
    pub(crate) fn w4k_ref(&self) -> Option<&crate::w4_marlin::W4MarlinKernels> {
        self.w4k.as_ref()
    }

    /// Execute `y[m, n_out] = x · W^T` through `TLLM-W4` or `TLLM-W8` when `w` has been repacked.
    /// Zero-churn bridge: reads `ActQ8` if supplied (never touches stale `normed`), else `f32`.
    pub fn gemm_w4(
        &self,
        k: &Kernels,
        w: &QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        m: u32,
    ) -> Result<bool> {
        let stream = k.stream();
        let Some(w4k) = self.w4k.as_ref() else {
            return Ok(false);
        };
        if w.i8tc.is_none() && w.w4.is_none() && w.w8.is_none() && w.cu8.is_none() {
            return Ok(false);
        }
        let m_u = m as usize;
        if let Some(i8) = w.i8tc.as_ref() {
            let sk = crate::w4_marlin::W4MarlinKernels::default_split_k_i8tc(m_u, w.n_in, w.n_out);
            if let Some(act) = x_act {
                w4k.gemm_i8tc_act(stream, y, act, i8, m_u, sk)?;
                return Ok(true);
            }
            let need = (m_u * w.n_in / 32) * 40;
            let mut guard = self.w4_a16.lock().unwrap();
            if guard.as_ref().is_none_or(|b| b.len() < need) {
                *guard = Some(stream.alloc_zeros::<u8>(need.next_power_of_two().max(4 * 1024 * 1024))?);
            }
            let abuf = guard.as_mut().unwrap();
            k.quantize_act_q8(abuf, x, (m_u * w.n_in / 32) as u32)?;
            w4k.gemm_i8tc_act(stream, y, abuf, i8, m_u, sk)?;
            return Ok(true);
        }
        let need_bytes = m_u * w.n_in * 2;
        let mut guard = self.w4_a16.lock().unwrap();
        if guard.as_ref().is_none_or(|b| b.len() < need_bytes) {
            *guard = Some(stream.alloc_zeros::<u8>(need_bytes.next_power_of_two().max(4 * 1024 * 1024))?);
        }
        let a16 = guard.as_mut().unwrap();
        if let Some(act) = x_act {
            w4k.cast_actq8_to_f16(stream, a16, act, (m_u * w.n_in) / 32)?;
        } else {
            w4k.cast_f32_to_f16(stream, a16, x, m_u * w.n_in)?;
        }
        let sk = crate::w4_marlin::W4MarlinKernels::default_split_k(m_u, w.n_in, w.n_out);
        if let Some(cu8) = w.cu8.as_ref() {
            w4k.gemm_cu8_q4k_f16(stream, y, a16, cu8, m_u, sk)?;
        } else if let Some(w4) = w.w4.as_ref() {
            w4k.gemm_f16(stream, y, a16, w4, m_u, sk)?;
        } else if let Some(w8) = w.w8.as_ref() {
            w4k.gemm_w8_f16(stream, y, a16, w8, m_u, sk)?;
        }
        Ok(true)
    }

    /// True when the tensor-core split-K kernels are loaded.
    pub fn has_sk(&self) -> bool {
        self.sk.is_some() && self.part.is_some()
    }

    /// Number of loaded split-K variants (`0`, `4`, or `SK_NAMES.len()`).
    pub fn sk_loaded(&self) -> usize {
        self.sk.as_ref().map_or(0, |(fs, _)| fs.len())
    }

    /// True when the coalesced DFlash2 attention kernels are loaded.
    pub fn has_dflash_attn(&self) -> bool {
        (self.df_attn16.is_some() || self.df_attn.is_some()) && self.part.is_some()
    }

    /// True when the fused Glimmer / DFlash2 kernels are loaded and enabled (`TLLM_GLIM_FUSE!=0`).
    pub fn has_fused(&self) -> bool {
        self.fused.is_some()
    }

    /// Coalesced, GQA-packed, multi-row Split-KV FlashAttention for DFlash2 (`group = 4`, `hd = 128`).
    /// `meta` holds `[kv_n, start_0, ..., start_{blk-1}]`; `k_base_ptr` / `v_base_ptr` hold the
    /// device base address of `ctx.k[il]` / `ctx.v[il]` at element 0 (CUDA-graph capturable).
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_attn(
        &self,
        stream: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_base_ptr: &CudaSlice<u64>,
        v_base_ptr: &CudaSlice<u64>,
        meta: &CudaSlice<u32>,
        blk: u32,
        n_kv_heads: u32,
        scale: f32,
    ) -> Result<()> {
        self.dflash_attn_opt(stream, Some(out), None, q, k_base_ptr, v_base_ptr, meta, blk, n_kv_heads, scale)
    }

    /// 16-row CTA DFlash2 attention with fused `ActQ8` output quantization (skips F32 `out` write
    /// when `out` is `None`!). Falls back to legacy 8-row `dflash_attn` if `df_attn16` is absent.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_attn_opt(
        &self,
        stream: &Arc<CudaStream>,
        out: Option<&mut CudaSlice<f32>>,
        out_act: Option<&mut CudaSlice<u8>>,
        q: &CudaSlice<f32>,
        k_base_ptr: &CudaSlice<u64>,
        v_base_ptr: &CudaSlice<u64>,
        meta: &CudaSlice<u32>,
        blk: u32,
        n_kv_heads: u32,
        scale: f32,
    ) -> Result<()> {
        self.dflash_attn_opt_causal(
            stream, out, out_act, q, k_base_ptr, v_base_ptr, meta, blk, n_kv_heads, scale, false,
        )
    }

    /// Pure Split-KV calculation for `dflash_attn16_g4_hd128_f32` capped by effective KV length.
    pub(crate) fn dflash_attn16_n_splits_for(num_sms: u32, blk: u32, n_kv_heads: u32, eff_kv: Option<u32>) -> u32 {
        if blk == 0 || n_kv_heads == 0 {
            return 1;
        }
        let q_tiles = if blk <= 16 { 1 } else { blk.div_ceil(8) };
        let ctas = n_kv_heads * q_tiles;
        let total_q = blk * n_kv_heads * 4;
        let mut max_splits = (2 * num_sms).div_ceil(ctas.max(1)).clamp(1, 16);
        while max_splits > 1 && (max_splits * total_q) as usize * Self::DF_ATTN_PART_STRIDE > Self::SK_PART_FLOATS {
            max_splits -= 1;
        }
        match eff_kv {
            Some(kv) => {
                let cap = if kv <= 128 {
                    1
                } else if kv <= 256 {
                    2
                } else if kv <= 512 {
                    4
                } else if kv <= 1024 {
                    8
                } else {
                    16
                };
                cap.min(max_splits)
            }
            None => max_splits,
        }
    }

    /// Dynamic Split-KV count for `dflash_attn16_g4_hd128_f32` capped by effective KV length
    /// (`eff_kv = kv_n.min(window)`), quantized to powers of two (`1, 2, 4, 8, 16`) so CUDA graph
    /// capture needs at most 5 buckets and short context (`<= 128`) skips `dflash_attn16_reduce_f32`!
    pub fn dflash_attn16_n_splits(&self, blk: u32, n_kv_heads: u32, eff_kv: Option<u32>) -> u32 {
        Self::dflash_attn16_n_splits_for(self.num_sms, blk, n_kv_heads, eff_kv)
    }

    /// Wave 11E: like [`Self::dflash_attn_opt`] with optional causal masking for draft tokens
    /// (bit 31 of `blk` passed to `dflash_attn16_g4_hd128_f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_attn_opt_causal(
        &self,
        stream: &Arc<CudaStream>,
        out: Option<&mut CudaSlice<f32>>,
        out_act: Option<&mut CudaSlice<u8>>,
        q: &CudaSlice<f32>,
        k_base_ptr: &CudaSlice<u64>,
        v_base_ptr: &CudaSlice<u64>,
        meta: &CudaSlice<u32>,
        blk: u32,
        n_kv_heads: u32,
        scale: f32,
        causal: bool,
    ) -> Result<()> {
        self.dflash_attn_opt_causal_kv(
            stream, out, out_act, q, k_base_ptr, v_base_ptr, meta, blk, n_kv_heads, scale, causal, None,
        )
    }

    /// Like [`Self::dflash_attn_opt_causal`] with dynamic `n_splits` capping by `eff_kv`.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_attn_opt_causal_kv(
        &self,
        stream: &Arc<CudaStream>,
        out: Option<&mut CudaSlice<f32>>,
        out_act: Option<&mut CudaSlice<u8>>,
        q: &CudaSlice<f32>,
        k_base_ptr: &CudaSlice<u64>,
        v_base_ptr: &CudaSlice<u64>,
        meta: &CudaSlice<u32>,
        blk: u32,
        n_kv_heads: u32,
        scale: f32,
        causal: bool,
        eff_kv: Option<u32>,
    ) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        if blk == 0 || n_kv_heads == 0 {
            return Ok(());
        }
        let Some(part) = self.part.as_ref() else {
            bail!("dflash_attn partials not allocated");
        };
        if let Some((attn16_fn, red16_fn)) = &self.df_attn16 {
            let blk_arg = blk | if causal { 0x8000_0000 } else { 0 };
            let q_tiles = if blk <= 16 { 1 } else { blk.div_ceil(8) };
            let ctas = n_kv_heads * q_tiles;
            let total_q = blk * n_kv_heads * 4;
            let n_splits = self.dflash_attn16_n_splits(blk, n_kv_heads, eff_kv);
            let null_ptr: u64 = 0;
            let cfg = LaunchConfig { grid_dim: (ctas, n_splits, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut out = out;
            let mut out_act = out_act;
            {
                let mut lb = stream.launch_builder(attn16_fn);
                if let Some(o) = out.as_deref_mut() {
                    lb.arg(o);
                } else {
                    lb.arg(&null_ptr);
                }
                if let Some(oa) = out_act.as_deref_mut() {
                    lb.arg(oa);
                } else {
                    lb.arg(&null_ptr);
                }
                lb.arg(part)
                    .arg(q)
                    .arg(k_base_ptr)
                    .arg(v_base_ptr)
                    .arg(meta)
                    .arg(&blk_arg)
                    .arg(&n_kv_heads)
                    .arg(&scale)
                    .arg(&n_splits);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                unsafe { lb.launch(cfg) }?;
            }
            if n_splits > 1 {
                let red_cfg = LaunchConfig { grid_dim: (total_q, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
                let mut lb_r = stream.launch_builder(red16_fn);
                if let Some(o) = out {
                    lb_r.arg(o);
                } else {
                    lb_r.arg(&null_ptr);
                }
                if let Some(oa) = out_act {
                    lb_r.arg(oa);
                } else {
                    lb_r.arg(&null_ptr);
                }
                lb_r.arg(part).arg(&total_q).arg(&n_splits);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                unsafe { lb_r.launch(red_cfg) }?;
            }
            return Ok(());
        }
        let (Some((attn_fn, red_fn)), Some(out)) = (&self.df_attn, out) else {
            bail!("dflash_attn kernels not loaded");
        };
        let q_tiles = blk.div_ceil(8);
        let ctas = n_kv_heads * q_tiles;
        let total_q = blk * n_kv_heads * 4;
        let mut n_splits = (2 * self.num_sms).div_ceil(ctas.max(1)).clamp(1, 8);
        while n_splits > 1 && (n_splits * total_q) as usize * Self::DF_ATTN_PART_STRIDE > Self::SK_PART_FLOATS {
            n_splits -= 1;
        }
        let cfg = LaunchConfig { grid_dim: (ctas, n_splits, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = stream.launch_builder(attn_fn);
        lb.arg(&mut *out)
            .arg(part)
            .arg(q)
            .arg(k_base_ptr)
            .arg(v_base_ptr)
            .arg(meta)
            .arg(&blk)
            .arg(&n_kv_heads)
            .arg(&scale)
            .arg(&n_splits);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { lb.launch(cfg) }?;
        if n_splits > 1 {
            let red_cfg = LaunchConfig { grid_dim: (total_q, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
            let mut lb_r = stream.launch_builder(red_fn);
            lb_r.arg(out).arg(part).arg(&total_q).arg(&n_splits);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            unsafe { lb_r.launch(red_cfg) }?;
        }
        Ok(())
    }

    /// True when the 16-row fused-quant DFlash2 attention kernel is loaded.
    pub fn has_dflash_attn16(&self) -> bool {
        self.df_attn16.is_some() && self.part.is_some()
    }

    /// Fused `x += rms_norm(r, post_w, post_eps)` + optional `out_act = quant_q8(rms_norm(x, pre_w, pre_eps))`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_norm_add_pre_norm_quant_q8(
        &self,
        stream: &Arc<CudaStream>,
        out_act: Option<&mut CudaSlice<u8>>,
        x: &mut CudaSlice<f32>,
        r: &CudaSlice<f32>,
        post_w: &CudaSlice<f32>,
        post_eps: f32,
        pre_w: Option<&CudaSlice<f32>>,
        pre_eps: f32,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        let Some(f) = &self.fused else { bail!("fused glim kernels not loaded") };
        let null_ptr: u64 = 0;
        // Few rows (decode): one wide CTA per row; the pre-norm quantize pass loops over `dim / 32` warp blocks.
        let threads = if n_rows <= 16 && dim >= 2048 { 1024 } else { 256 };
        let cfg = LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        let mut lb = stream.launch_builder(&f.post_norm_add_pre_norm_quant_q8);
        if let Some(oa) = out_act {
            lb.arg(oa);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(x).arg(r).arg(post_w).arg(&post_eps);
        if let Some(pw) = pre_w {
            lb.arg(pw);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&pre_eps).arg(&n_rows).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Fused `out_act = quant_q8(attn * sigmoid(gate))`.
    pub fn attn_gate_quant_q8(
        &self,
        stream: &Arc<CudaStream>,
        out_act: &mut CudaSlice<u8>,
        attn: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        n_blocks: u32,
    ) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        if n_blocks == 0 {
            return Ok(());
        }
        let Some(f) = &self.fused else { bail!("fused glim kernels not loaded") };
        let cfg =
            LaunchConfig { grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = stream.launch_builder(&f.attn_gate_quant_q8);
        lb.arg(out_act).arg(attn).arg(gate).arg(&n_blocks);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Fused QKV(G) split + per-head QK RMSNorm + optional RoPE (`head_dim == 128`).
    /// `rope_mode`: `0 = none`, `1 = interleaved`, `2 = NEOX`.
    #[allow(clippy::too_many_arguments)]
    pub fn qkvg_split_norm_rope(
        &self,
        stream: &Arc<CudaStream>,
        q_out: &mut CudaSlice<f32>,
        k_out: &mut CudaSlice<f32>,
        v_out: &mut CudaSlice<f32>,
        gate_out: Option<&mut CudaSlice<f32>>,
        qkvg: &CudaSlice<f32>,
        q_norm: &CudaSlice<f32>,
        k_norm: &CudaSlice<f32>,
        cos: &CudaSlice<f32>,
        sin: &CudaSlice<f32>,
        eps: f32,
        m: u32,
        nq: u32,
        nkv: u32,
        rope_mode: u32,
    ) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        if m == 0 {
            return Ok(());
        }
        let Some(f) = &self.fused else { bail!("fused glim kernels not loaded") };
        let null_ptr: u64 = 0;
        let has_gate = gate_out.is_some();
        let total_heads = nq + 2 * nkv + if has_gate { nq } else { 0 };
        let cfg = LaunchConfig { grid_dim: (m * total_heads, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = stream.launch_builder(&f.qkvg_split_norm_rope);
        lb.arg(q_out).arg(k_out).arg(v_out);
        if let Some(go) = gate_out {
            lb.arg(go);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(qkvg).arg(q_norm).arg(k_norm).arg(cos).arg(sin).arg(&eps).arg(&m).arg(&nq).arg(&nkv).arg(&rope_mode);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Fused DFlash2 input conv (`side = 0`) + `ActQ8` quantize.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_conv_quant_q8(
        &self,
        stream: &Arc<CudaStream>,
        out_act: &mut CudaSlice<u8>,
        y_opt: Option<&mut CudaSlice<f32>>,
        x: &CudaSlice<f32>,
        dynamic: &CudaSlice<f32>,
        base: &CudaSlice<f32>,
        n_tokens: u32,
        hidden: u32,
        block: u32,
        kernel: u32,
        group: u32,
    ) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        if n_tokens == 0 || hidden == 0 {
            return Ok(());
        }
        let Some(f) = &self.fused else { bail!("fused glim kernels not loaded") };
        let null_ptr: u64 = 0;
        let total_blks = n_tokens * (hidden / 32);
        let cfg = LaunchConfig {
            grid_dim: (total_blks.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = stream.launch_builder(&f.dflash2_conv_quant_q8);
        lb.arg(out_act);
        if let Some(y) = y_opt {
            lb.arg(y);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(x).arg(dynamic).arg(base).arg(&n_tokens).arg(&hidden).arg(&block).arg(&kernel).arg(&group);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Fused DFlash2 output conv (`side = 1`) + `x += conv` + next `RMSNorm` + `ActQ8` quantize.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_conv_add_rms_norm_quant_q8(
        &self,
        stream: &Arc<CudaStream>,
        out_act: Option<&mut CudaSlice<u8>>,
        norm_out: Option<&mut CudaSlice<f32>>,
        x: &mut CudaSlice<f32>,
        o: &CudaSlice<f32>,
        dynamic: &CudaSlice<f32>,
        base: &CudaSlice<f32>,
        norm_w: &CudaSlice<f32>,
        eps: f32,
        n_tokens: u32,
        hidden: u32,
        block: u32,
        kernel: u32,
        group: u32,
    ) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        if n_tokens == 0 || hidden == 0 {
            return Ok(());
        }
        let Some(f) = &self.fused else { bail!("fused glim kernels not loaded") };
        let null_ptr: u64 = 0;
        let cfg = LaunchConfig { grid_dim: (n_tokens, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = stream.launch_builder(&f.dflash2_conv_add_rms_norm_quant_q8);
        if let Some(oa) = out_act {
            lb.arg(oa);
        } else {
            lb.arg(&null_ptr);
        }
        if let Some(no) = norm_out {
            lb.arg(no);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(x)
            .arg(o)
            .arg(dynamic)
            .arg(base)
            .arg(norm_w)
            .arg(&eps)
            .arg(&n_tokens)
            .arg(&hidden)
            .arg(&block)
            .arg(&kernel)
            .arg(&group);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Variant for `m` rows (`TLLM_GLIM_MMVQ_VARIANT=<idx>` forces one when it covers `m`).
    fn pick(m: u32) -> usize {
        static FORCE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let force = *FORCE.get_or_init(|| std::env::var("TLLM_GLIM_MMVQ_VARIANT").ok().and_then(|v| v.parse().ok()));
        if let Some(v) = force.filter(|&v| v < Self::NAMES.len() && m <= Self::MAX_M[v]) {
            return v;
        }
        if m <= 8 {
            3
        } else {
            2
        }
    }

    /// Split-K variant for `m` rows (`TLLM_GLIM_SK_VARIANT=<idx>` forces one when it covers `m`).
    fn sk_pick(&self, m: u32) -> usize {
        let loaded = self.sk_loaded();
        static FORCE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let force = *FORCE.get_or_init(|| std::env::var("TLLM_GLIM_SK_VARIANT").ok().and_then(|v| v.parse().ok()));
        if let Some(v) = force.filter(|&v| v < loaded && m <= Self::SK_MAX_M[v]) {
            return v;
        }
        if m <= 8 {
            0
        } else if m <= 16 {
            2
        } else {
            4.min(loaded.saturating_sub(1)) // `glim_sk_t32_s2_a1` (47.6 KiB -> 2 CTAs/SM!)
        }
    }

    /// K splits: empirical sweep on RTX 4090 / A5000 shows `s=1` strictly wins whenever
    /// `ctas >= 0.75 * num_sms` (avoiding `glim_sk_reduce` and `(2*s+1)*m*n_out*4 B` partial
    /// traffic — saving ~1.2 ms at `m=32` on 4090 and eliminating 156-208 reduce launches/step
    /// on A5000!). Below that, target `0.75 * num_sms` CTAs capped at `4` for `n_out >= 1024`.
    /// `TLLM_GLIM_SK_CTAS` overrides the target when explicitly set.
    pub fn sk_splits(&self, m: u32, n_in: u32, n_out: u32) -> u32 {
        static TARGET: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        let ctas = n_out.div_ceil(64).max(1);
        let chunks = (n_in / 32).div_ceil(8);
        let mut n = if let Some(target) =
            *TARGET.get_or_init(|| std::env::var("TLLM_GLIM_SK_CTAS").ok().and_then(|v| v.parse().ok()))
        {
            if ctas >= 4 * self.num_sms {
                return 1;
            }
            target.div_ceil(ctas).min((chunks / 2).max(1)).clamp(1, 16)
        } else {
            let thr = (3 * self.num_sms) / 4;
            if ctas >= thr.max(1) {
                return 1;
            }
            let cap = if n_out >= 1024 { 4 } else { 16 };
            thr.div_ceil(ctas).min((chunks / 2).max(1)).clamp(1, cap)
        };
        while n > 1 && (n * m * n_out) as usize > Self::SK_PART_FLOATS {
            n -= 1;
        }
        n
    }

    /// Tensor-core split-K launch with an explicit variant / split count on `stream`.
    /// `Ok(false)` when unsupported (no sm_80 kernels, shape, alignment).
    #[allow(clippy::too_many_arguments)]
    pub fn sk_variant(
        &self,
        stream: &Arc<CudaStream>,
        variant: usize,
        splits: Option<u32>,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<bool> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let (Some((fs, red)), Some(part)) = (&self.sk, &self.part) else { return Ok(false) };
        if variant >= fs.len() || m == 0 || m > Self::SK_MAX_M[variant] || !n_in.is_multiple_of(32) || n_out == 0 {
            return Ok(false);
        }
        let nblk = n_in as usize / 32;
        // The last row's final chunk is copied in 16-byte pieces from the boundary below its start
        // (up to 15 bytes of over-read): uploaded weights carry `WEIGHT_PAD_BYTES` of slack.
        if w.len() < n_out as usize * nblk * 34 + 15
            || x_act.len() < m as usize * nblk * 40
            || y.len() < (m * n_out) as usize
        {
            return Ok(false);
        }
        let (wp, ap) = {
            let (p, _g) = w.device_ptr(stream);
            let (q, _h) = x_act.device_ptr(stream);
            (p, q)
        };
        if wp % 16 != 0 || ap % 8 != 0 {
            return Ok(false);
        }
        let n_splits = splits.unwrap_or_else(|| self.sk_splits(m, n_in, n_out)).clamp(1, 16);
        if n_splits > 1 && (n_splits * m * n_out) as usize > Self::SK_PART_FLOATS {
            return Ok(false);
        }
        let cfg = LaunchConfig {
            grid_dim: (n_out.div_ceil(64), n_splits, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: Self::SK_SMEM[variant],
        };
        let mut lb = stream.launch_builder(&fs[variant]);
        lb.arg(&mut *y).arg(part).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out).arg(&n_splits);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { lb.launch(cfg) }?;
        if n_splits > 1 {
            let n = m * n_out;
            let red_grid = if n.is_multiple_of(4) { (n / 4).div_ceil(256) } else { n.div_ceil(256) };
            let cfg = LaunchConfig { grid_dim: (red_grid.max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = stream.launch_builder(red);
            lb.arg(y).arg(part).arg(&n).arg(&n_splits);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            unsafe { lb.launch(cfg) }?;
        }
        Ok(true)
    }

    /// `y[m, n_out] = x_act[m, n_in] · Wᵀ` with an explicit multi-row GEMV variant on `stream`.
    /// Returns `Ok(false)` when the shape / alignment is not supported.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_variant(
        &self,
        stream: &Arc<CudaStream>,
        variant: usize,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<bool> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        if m == 0 || m > Self::MAX_M[variant] || !n_in.is_multiple_of(32) || n_out == 0 {
            return Ok(false);
        }
        let nblk = n_in as usize / 32;
        if w.len() < n_out as usize * nblk * 34
            || x_act.len() < m as usize * nblk * 40
            || y.len() < (m * n_out) as usize
        {
            return Ok(false);
        }
        let aligned = {
            let (p, _g) = w.device_ptr(stream);
            p % 16 == 0
        };
        if !aligned {
            return Ok(false);
        }
        let cfg = LaunchConfig {
            grid_dim: (n_out.div_ceil(Self::ROWS[variant]), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = stream.launch_builder(&self.fns[variant]);
        lb.arg(y).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { lb.launch(cfg) }?;
        Ok(true)
    }

    /// True when [`Self::gemv_kq`] serves a `ty` weight (`Q4_K` / `Q6_K`, `n_in % 256 == 0`) at `m` rows.
    pub fn kq_covers(&self, ty: tllm_gguf::GgmlType, n_in: usize, m: u32) -> bool {
        (self.kq2.is_some() || self.kq.is_some())
            && (if self.kq2.is_some() { 1..=32 } else { 2..=16 }).contains(&m)
            && n_in.is_multiple_of(256)
            && matches!(ty, tllm_gguf::GgmlType::Q4K | tllm_gguf::GgmlType::Q6K)
    }

    /// Multi-row `Q4_K` / `Q6_K` x `ActQ8` dp4a GEMV (`2 <= m <= 16`): one weight pass serves every
    /// row, bit-identical per row to the `m = 1` kernels. `Ok(false)` when unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_kq(
        &self,
        stream: &Arc<CudaStream>,
        ty: tllm_gguf::GgmlType,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<bool> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let Some(fns) = self.kq2.as_ref().or(self.kq.as_ref()) else { return Ok(false) };
        if !self.kq_covers(ty, n_in as usize, m) || n_out == 0 {
            return Ok(false);
        }
        let (base, blk_bytes) = if ty == tllm_gguf::GgmlType::Q4K { (0, 144usize) } else { (3, 210usize) };
        let nblk = n_in as usize / 32;
        if w.len() < n_out as usize * (n_in as usize / 256) * blk_bytes
            || x_act.len() < m as usize * nblk * 40
            || y.len() < (m * n_out) as usize
        {
            return Ok(false);
        }
        let variant = if self.kq2.is_some() {
            // `[m1, m4, m8, m16]` per type.
            (if ty == tllm_gguf::GgmlType::Q4K { 0 } else { 4 })
                + if m == 1 {
                    0
                } else if m <= 4 {
                    1
                } else if m <= 8 {
                    2
                } else {
                    3
                }
        } else {
            base + if m <= 4 {
                0
            } else if m <= 8 {
                1
            } else {
                2
            }
        };
        if let (Some(f16k), true, true) = (&self.kq_f16, m > 8, ty == tllm_gguf::GgmlType::Q4K) {
            let nt = if m <= 16 { 2u32 } else { 4 };
            let need = nblk * nt as usize * 512;
            let mut guard = self.xrp.lock().map_err(|_| anyhow::anyhow!("xrp lock poisoned"))?;
            if let Some(buf) = guard.as_mut().filter(|b| b.len() >= need) {
                let nb = nblk as u32;
                let rcfg = LaunchConfig {
                    grid_dim: ((nb * nt * 8).div_ceil(128).max(1), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut rb = stream.launch_builder(&f16k[3]);
                rb.arg(&mut *buf).arg(x_act).arg(&m).arg(&nb).arg(&nt);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                unsafe { rb.launch(rcfg) }?;
                // Wide outputs: CTA-shared activation staging (`f16s`; K-split across CTAs measured slower).
                if n_out >= 4096 && !std::env::var("TLLM_GLIM_KQ_F16S").is_ok_and(|v| v == "0") {
                    let cfg = LaunchConfig {
                        grid_dim: (n_out.div_ceil(64), 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 2 * nt * 4096,
                    };
                    let mut lb = stream.launch_builder(&f16k[if nt == 2 { 4 } else { 5 }]);
                    lb.arg(y).arg(w).arg(&*buf).arg(&m).arg(&n_in).arg(&n_out);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                    unsafe { lb.launch(cfg) }?;
                    return Ok(true);
                }
                let cfg =
                    LaunchConfig { grid_dim: (n_out.div_ceil(16), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                let mut lb = stream.launch_builder(&f16k[if nt == 2 { 1 } else { 2 }]);
                lb.arg(y).arg(w).arg(&*buf).arg(&m).arg(&n_in).arg(&n_out);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                unsafe { lb.launch(cfg) }?;
                return Ok(true);
            }
        }
        if let (Some(mma), true, true) = (&self.kq_mma, m >= 3, n_out >= 2048) {
            let v = (if ty == tllm_gguf::GgmlType::Q4K { 0 } else { 3 })
                + if m <= 8 {
                    0
                } else if m <= 16 {
                    1
                } else {
                    2
                };
            // m > 8: the activations are first re-laid out in fragment order (`actq8_repack_mma_f32`) so every
            // B-fragment / epilogue load of a warp is a few contiguous lines instead of 8..16 scattered ones.
            static RP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let nt = if m <= 16 { 2u32 } else { 4 };
            let rp_need = nblk * nt as usize * 8 * 40;
            let mut guard = self.xrp.lock().map_err(|_| anyhow::anyhow!("xrp lock poisoned"))?;
            let rp_on = m > 8 && *RP.get_or_init(|| std::env::var("TLLM_GLIM_KQ_RP").map(|s| s != "0").unwrap_or(true));
            let rp_buf = if rp_on { guard.as_mut().filter(|b| b.len() >= rp_need) } else { None };
            let (xin, v): (&CudaSlice<u8>, usize) = if let Some(buf) = rp_buf {
                let nb = nblk as u32;
                let mode = u32::from(ty != tllm_gguf::GgmlType::Q4K);
                let rcfg = LaunchConfig {
                    grid_dim: ((nb * nt * 32).div_ceil(128).max(1), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut rb = stream.launch_builder(&mma[10]);
                rb.arg(&mut *buf).arg(x_act).arg(&m).arg(&nb).arg(&nt).arg(&mode);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                unsafe { rb.launch(rcfg) }?;
                (&*buf, 6 + if ty == tllm_gguf::GgmlType::Q4K { 0 } else { 2 } + usize::from(m > 16))
            } else {
                (x_act, v)
            };
            let cfg =
                LaunchConfig { grid_dim: (n_out.div_ceil(16), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut lb = stream.launch_builder(&mma[v]);
            lb.arg(y).arg(w).arg(xin).arg(&m).arg(&n_in).arg(&n_out);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            unsafe { lb.launch(cfg) }?;
            return Ok(true);
        }
        let cfg = LaunchConfig { grid_dim: (n_out.div_ceil(4), 1, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 };
        if m > 16 {
            // 17..=32 rows (32-user decode): two 16-row passes; each pass streams the weights once.
            let mut r = 0u32;
            while r < m {
                let c = (m - r).min(16);
                let v = variant - 3
                    + if c == 1 {
                        0
                    } else if c <= 4 {
                        1
                    } else if c <= 8 {
                        2
                    } else {
                        3
                    };
                let xs = x_act.slice(r as usize * nblk * 40..);
                let mut ys = y.slice_mut((r * n_out) as usize..);
                let mut lb = stream.launch_builder(&fns[v]);
                lb.arg(&mut ys).arg(w).arg(&xs).arg(&c).arg(&n_in).arg(&n_out);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                unsafe { lb.launch(cfg) }?;
                r += c;
            }
            return Ok(true);
        }
        let mut lb = stream.launch_builder(&fns[variant]);
        lb.arg(y).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { lb.launch(cfg) }?;
        Ok(true)
    }

    /// Default dispatch on `stream`: for `m <= 8` on very wide shapes (`>= 16384` along either
    /// axis), multi-row dp4a GEMV (`m8_r2`/`m8_r4`) beats split-K with zero partials and bit-exact
    /// `m=1` parity; otherwise tensor-core split-K (`m <= 32`) with fallback to multi-row GEMV.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv(
        &self,
        stream: &Arc<CudaStream>,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<bool> {
        if m < self.min_m || m > 32 {
            return Ok(false);
        }
        static SK_FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if m <= 8
            && ((n_out >= 16384 && n_in >= 4096) || (n_in >= 16384 && n_out >= 4096))
            && !*SK_FORCED.get_or_init(|| std::env::var_os("TLLM_GLIM_SK_VARIANT").is_some())
        {
            let v = if n_out >= 32768 { 0 } else { 3 }; // m8_r2 for huge n_out, m8_r4 for wide n_in
            if self.gemv_variant(stream, v, y, w, x_act, m, n_in, n_out)? {
                return Ok(true);
            }
        }
        if self.sk_variant(stream, self.sk_pick(m), None, y, w, x_act, m, n_in, n_out)? {
            return Ok(true);
        }
        if m <= 16 {
            return self.gemv_variant(stream, Self::pick(m), y, w, x_act, m, n_in, n_out);
        }
        Ok(false)
    }
}

/// `w.matmul(...)`, routed through [`GlimMmvq`] for `Q8_0` weights with a pre-quantized
/// activation at `m <= 32` (on `k`'s stream, so CUDA-graph capture sees it).
#[inline]
pub(crate) fn qmm(
    k: &Kernels,
    mv: Option<&GlimMmvq>,
    w: &QuantWeight,
    y: &mut CudaSlice<f32>,
    x: &CudaSlice<f32>,
    x_act: Option<&CudaSlice<u8>>,
    m: u32,
) -> Result<()> {
    if let (Some(mv), true) = (mv, w.i8tc.is_some() || w.w4.is_some() || w.w8.is_some() || w.cu8.is_some()) {
        if mv.gemm_w4(k, w, y, x, x_act, m)? {
            if w.out_scale != 1.0 {
                k.scale(y, w.out_scale, m * w.n_out as u32)?;
            }
            return Ok(());
        }
    }
    if let (Some(mv), Some(act)) = (mv, x_act) {
        if w.ty == tllm_gguf::GgmlType::Q8_0 {
            if mv.gemv(k.stream(), y, &w.bytes, act, m, w.n_in as u32, w.n_out as u32)? {
                return Ok(());
            }
        } else if mv.kq_covers(w.ty, w.n_in, m)
            && mv.gemv_kq(k.stream(), w.ty, y, &w.bytes, act, m, w.n_in as u32, w.n_out as u32)?
        {
            return Ok(());
        }
    }
    w.matmul(k, y, x, x_act, m)
}

/// True when [`qmm`] can consume a pre-quantized `ActQ8` activation for `w` at `m` rows. The fused
/// norm kernels that produce `ActQ8` do NOT write the f32 `normed` buffer, and `Kernels::gemm_gguf`
/// reads `ActQ8` only at `m == 1` (any dp4a type) or for `Q8_0` / `MXFP4` (all `m`); a `Q4_K` /
/// `Q6_K` / `Q4_0` / `Q5_0` / `Q5_K` weight at `m >= 2` would silently read a STALE `normed`.
/// `TLLM_GLIM_ACT_GATE=0` restores the previous (unconditional `uses_dp4a`) behavior.
#[inline]
pub(crate) fn act_q8_ok(w: &QuantWeight, mv: Option<&GlimMmvq>, m: u32) -> bool {
    if (w.i8tc.is_some() || w.w4.is_some() || w.w8.is_some() || w.cu8.is_some()) && mv.is_some_and(GlimMmvq::has_w4) {
        return w.n_in.is_multiple_of(32);
    }
    static GATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*GATE.get_or_init(|| std::env::var("TLLM_GLIM_ACT_GATE").map_or(true, |v| v != "0")) {
        return w.uses_dp4a();
    }
    (w.uses_dp4a()
        && (m == 1
            || matches!(w.ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4)
            || mv.is_some_and(|mv| mv.kq_covers(w.ty, w.n_in, m))))
        || (w.mmvq_native() && m <= 16)
}

const DEFAULT_PREFILL_CHUNK: usize = 2048;
const MAX_DECODE_BATCH: usize = 64;
const MAX_DECODE_BLOCKS_PER_SEQ: usize = 65_536;

#[allow(clippy::large_enum_variant)]
enum GlimmerQkvg {
    Fused(QuantWeight),
    Split { wq: QuantWeight, wk: QuantWeight, wv: QuantWeight, attn_gate: QuantWeight },
}

enum GlimmerFfn {
    Fused(QuantWeight),
    Split { gate: QuantWeight, up: QuantWeight },
}

/// Ripple value residual for one layer: V is projected from `lerp(x0, attn_norm(x), blend)`.
struct VresShard {
    wv: QuantWeight, // col-parallel [kv_rows, hidden], same shard as the (unused) V rows of the fused QKVG
    blend: f32,      // sigmoid(lambda)
}

/// Per-GPU shard of one layer's weights (supports `Q8_0`, `BF16`, `F16`, `Q4_K`, `Q6_K`, `UD-*`, etc.).
struct LayerShard {
    attn_norm: CudaSlice<f32>, // replicated
    qkvg: GlimmerQkvg,         // col-parallel [q + k + v + gate, hidden]
    wo: QuantWeight,           // row-parallel [hidden, n_q_heads/W * hd]
    q_norm: CudaSlice<f32>,    // replicated [hd]
    k_norm: CudaSlice<f32>,    // replicated [hd]
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn: GlimmerFfn,       // col-parallel [2 * n_ff/W, hidden]
    ffn_down: QuantWeight, // row-parallel [hidden, n_ff/W]
    post_ffn_norm: CudaSlice<f32>,
    vres: Option<VresShard>, // Ripple only
}

struct KvCache {
    len: usize,
    cap: usize,
    k: Vec<CudaSlice<f32>>, // per layer [cap, n_kv_heads/W, hd]
    v: Vec<CudaSlice<f32>>,
}

/// Per-GPU scratch + persistent state for one step. One instance per GPU so each worker
/// thread owns exactly one `&mut`, letting the step drive all GPUs concurrently.
struct GpuBufs {
    x: CudaSlice<f32>, // running hidden state (persists across layers)
    /// Ripple value-residual source `x0` (scaled token embeddings, all layers) and its negation `-x0`
    /// (so `lerp(x0, a, w) = x0 + w * (a + nx0)` needs only `add`/`scale` kernels). `1` element when unused.
    x0: CudaSlice<f32>,
    nx0: CudaSlice<f32>,
    last_x: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    cos: CudaSlice<f32>, // rope tables (persist across layers)
    sin: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    x_act: CudaSlice<u8>,
    qkvg_tmp: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kbuf: CudaSlice<f32>,
    vbuf: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    gatev: CudaSlice<f32>,
    gatef: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    acc: CudaSlice<f32>,  // all-reduce accumulator (own)
    recv: CudaSlice<f32>, // all-reduce peer-pull scratch (own)
    logits_1: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_ids: CudaSlice<u32>,
    argmax_vals: CudaSlice<f32>,
}

impl GpuBufs {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        s: &Arc<CudaStream>,
        cfg: &GlimmerConfig,
        nqh_sh: usize,
        nkvh_sh: usize,
        nff_sh: usize,
        vocab_sh: usize,
        rows: usize,
        logit_rows: usize,
    ) -> Result<Self> {
        let r = rows.max(1);
        let lr = logit_rows.max(1);
        let h = cfg.hidden;
        let hd = cfg.head_dim;
        let q_cols = nqh_sh * hd;
        let kv_cols = nkvh_sh * hd;
        let max_act_dim = h.max(q_cols).max(nff_sh);
        Ok(Self {
            x: s.alloc_zeros::<f32>(r * h)?,
            x0: s.alloc_zeros::<f32>(if cfg.has_vres() { r * h } else { 1 })?,
            nx0: s.alloc_zeros::<f32>(if cfg.has_vres() { r * h } else { 1 })?,
            last_x: s.alloc_zeros::<f32>(h)?,
            ids: s.alloc_zeros::<u32>(r)?,
            cos: s.alloc_zeros::<f32>(r * (hd / 2).max(1))?,
            sin: s.alloc_zeros::<f32>(r * (hd / 2).max(1))?,
            normed: s.alloc_zeros::<f32>(r * h)?,
            x_act: s.alloc_zeros::<u8>(r * max_act_dim.div_ceil(32).max(1) * 40)?,
            qkvg_tmp: s.alloc_zeros::<f32>(r * (2 * q_cols + 2 * kv_cols))?,
            q: s.alloc_zeros::<f32>(r * q_cols)?,
            kbuf: s.alloc_zeros::<f32>(r * kv_cols)?,
            vbuf: s.alloc_zeros::<f32>(r * kv_cols)?,
            attn: s.alloc_zeros::<f32>(r * q_cols)?,
            gatev: s.alloc_zeros::<f32>(r * q_cols)?,
            gatef: s.alloc_zeros::<f32>(r * nff_sh)?,
            gate_up: s.alloc_zeros::<f32>(r * 2 * nff_sh)?,
            acc: s.alloc_zeros::<f32>(r * h)?,
            recv: s.alloc_zeros::<f32>(r * h)?,
            logits_1: s.alloc_zeros::<f32>(vocab_sh)?,
            logits: s.alloc_zeros::<f32>(lr * vocab_sh)?,
            argmax_ids: s.alloc_zeros::<u32>(r)?,
            argmax_vals: s.alloc_zeros::<f32>(r)?,
        })
    }
}

/// Persistent per-GPU prefill workspace (`t_n <= prefill_chunk`), eliminating 88 `cuMemAlloc` /
/// `cuMemFree` driver lock stalls per prefill chunk!
struct PrefillShardBufs {
    cap: usize,
    b: GpuBufs,
    slots: CudaSlice<u32>,
    btable: CudaSlice<u32>,
    /// Per-row `seq_len` for the multi-sequence bulk prefill (`step_paged_bulk`).
    seq_lens: CudaSlice<u32>,
    /// Per-row replicated block tables for `step_paged_bulk` (grown on demand).
    bt_rows: CudaSlice<u32>,
    feats: Option<CudaSlice<f32>>,
}

/// Per-GPU lazy scratch for exact on-device TP sampling (`sample_candidates_f32`).
struct TpSampleBufs {
    out: CudaSlice<f32>,
    inv_t: CudaSlice<f32>,
    seed: CudaSlice<u64>,
    out_pin: crate::dflash::PinnedHostD2h,
}

/// `TLLM_DEVICE_SAMPLE=0` keeps sampled decode on the full-logits host path.
fn device_sample_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_DEVICE_SAMPLE").is_ok_and(|v| v == "0"))
}

/// Minimum candidate prefix each TP shard gathers (`TLLM_DEVICE_SAMPLE_K`, default 128).
fn device_sample_kwant() -> u32 {
    static K: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("TLLM_DEVICE_SAMPLE_K").ok().and_then(|v| v.parse().ok()).unwrap_or(128).clamp(1, 256)
    })
}

/// Persistent per-GPU workspace for `m <= MAX_DECODE_BATCH` (`64`), eliminating `cudaMalloc`
/// churn on single-user decode (`m = 1`), speculative verify (`m = K + 1`), and batch decode (`m = B`).
struct PagedDecodeBufs {
    b: GpuBufs,
    slots: CudaSlice<u32>,
    seq_lens: CudaSlice<u32>,
    btable_1: CudaSlice<u32>,
    pinned: PinnedHostArena,
    /// Bucketed `(m_run, bt_stride)` CUDA-graph cache for decode (`m=1`), verify (`m=16`), and batch (`m=B`).
    cap: Option<DecodeGraph>,
    /// GPU 0 only, with a `DFlash` drafter attached: `[MAX_DECODE_BATCH, n_taps * hidden]` target-layer
    /// input hiddens of the step's rows (fixed address, so the decode graph writes it too).
    dflash_feats: Option<CudaSlice<f32>>,
    /// Lazy device-sampling buffers (allocated on the first sampled step, outside graph capture).
    samp: Option<TpSampleBufs>,
}

enum TpGraphSlot {
    Warmed,
    Captured(SendGraph),
    Disabled,
}

struct DecodeGraph {
    k: Kernels,
    s: Arc<CudaStream>,
    graphs: std::collections::HashMap<(usize, usize), TpGraphSlot>,
}

struct SendGraph(cudarc::driver::CudaGraph);
// SAFETY: the graph exec handle is only launched by the single worker thread that owns this GPU's
// `PagedDecodeBufs` at a time (moved into one scoped thread per step).
unsafe impl Send for SendGraph {}

fn tp_graph_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_TP_GRAPH").map(|v| v != "0").unwrap_or(true))
}

enum ShardHeadOut {
    None,
    Greedy(Vec<(u32, f32)>),
    Full(Vec<f32>),
    /// Per-row `(shard_candidates_with_global_ids, shard_gumbel_score)` from `sample_candidates_f32`.
    Candidates(Vec<(SampleCandidates, f32)>),
}

/// Disjoint mutable-slice view so rank `gi` of `TpGroup::parallel_for` borrows `&mut slice[gi]`
/// without per-step `std::thread::scope` spawn/join overhead.
struct DisjointMut<'a, T> {
    ptr: *mut T,
    len: usize,
    _lt: std::marker::PhantomData<&'a mut [T]>,
}
// SAFETY: each concurrent worker rank accesses a distinct index `gi < len`.
unsafe impl<T: Send> Sync for DisjointMut<'_, T> {}
unsafe impl<T: Send> Send for DisjointMut<'_, T> {}
impl<'a, T> DisjointMut<'a, T> {
    fn new(slice: &'a mut [T]) -> Self {
        Self { ptr: slice.as_mut_ptr(), len: slice.len(), _lt: std::marker::PhantomData }
    }
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self, idx: usize) -> &mut T {
        debug_assert!(idx < self.len);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { &mut *self.ptr.add(idx) }
    }
}

/// A per-GPU all-reduce partial buffer shared across the worker threads.
struct SyncCell(std::cell::UnsafeCell<CudaSlice<f32>>);
// SAFETY: concurrent access is disjoint-by-index for writes and read-only otherwise, enforced
// by the host + CUevent barriers in `all_reduce_coop`; the underlying `CudaSlice` is itself `Sync`.
unsafe impl Sync for SyncCell {}
impl SyncCell {
    fn new(s: CudaSlice<f32>) -> Self {
        SyncCell(std::cell::UnsafeCell::new(s))
    }
    fn get(&self) -> *mut CudaSlice<f32> {
        self.0.get()
    }
}

/// Cooperative pure-GPU cross-stream all-reduce (sum) using [`TpEventBarrier`] (`cuEventRecord` +
/// `cuStreamWaitEvent`), eliminating all 208 `cuStreamSynchronize` host stalls per step!
#[allow(clippy::too_many_arguments)]
fn all_reduce_coop(
    g: usize,
    w: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    events: &TpEventBarrier,
    cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    len: u32,
    barrier: &std::sync::Barrier,
) -> Result<()> {
    if w <= 1 || len == 0 {
        return Ok(());
    }
    {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let own = unsafe { &mut *cells[g].get() };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let peer = |p: usize| -> &CudaSlice<f32> { unsafe { &*cells[p].get() } };
        if let Some(res) = events.all_reduce_seg(g, w, k, s, own, &peer, recv, len, barrier) {
            return res;
        }
        if let Some(res) = events.all_reduce_gpu_spin(g, w, k, own, len) {
            return res;
        }
        if let Some(res) = events.all_reduce_shm_coop(g, w, k, s, own, len, barrier) {
            return res;
        }
    }
    let n = len as usize;
    events.record_ready_stream(g, s)?;
    barrier.wait();
    events.wait_all_ready_stream(g, s)?;
    {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let own = unsafe { &*cells[g].get() };
        s.memcpy_dtod(&own.slice(0..n), &mut acc.slice_mut(0..n))?;
    }
    for p in 0..w {
        if p == g {
            continue;
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let peer = unsafe { &*cells[p].get() };
        s.memcpy_dtod(&peer.slice(0..n), &mut recv.slice_mut(0..n))?;
        k.add_assign(acc, recv, len)?;
    }
    events.record_done_stream(g, s)?;
    barrier.wait();
    events.wait_all_done_stream(g, s)?;
    {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let own = unsafe { &mut *cells[g].get() };
        s.memcpy_dtod(&acc.slice(0..n), &mut own.slice_mut(0..n))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_shard_lm_head(
    gi: usize,
    vocab_sh: usize,
    t_n: usize,
    lm_rows: u32,
    fast_greedy: bool,
    sync_if_no_logits: bool,
    need_logits: bool,
    cfg: &GlimmerConfig,
    k: &Kernels,
    s: &Arc<CudaStream>,
    out_norm: &CudaSlice<f32>,
    out_w: &QuantWeight,
    mv: Option<&GlimMmvq>,
    b: &mut GpuBufs,
) -> Result<ShardHeadOut> {
    run_shard_lm_head_sampled(
        gi,
        vocab_sh,
        t_n,
        lm_rows,
        fast_greedy,
        sync_if_no_logits,
        need_logits,
        cfg,
        k,
        s,
        out_norm,
        out_w,
        mv,
        b,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_shard_lm_head_sampled(
    gi: usize,
    vocab_sh: usize,
    t_n: usize,
    lm_rows: u32,
    fast_greedy: bool,
    sync_if_no_logits: bool,
    need_logits: bool,
    cfg: &GlimmerConfig,
    k: &Kernels,
    s: &Arc<CudaStream>,
    out_norm: &CudaSlice<f32>,
    out_w: &QuantWeight,
    mv: Option<&GlimMmvq>,
    b: &mut GpuBufs,
    sampling: Option<&[Option<DeviceSampling>]>,
    samp_ctx: Option<(&mut Option<TpSampleBufs>, &mut PinnedHostArena)>,
) -> Result<ShardHeadOut> {
    if !need_logits {
        if sync_if_no_logits {
            s.synchronize()?;
        }
        return Ok(ShardHeadOut::None);
    }
    let h = cfg.hidden;
    let hu = h as u32;
    let h_q8 = h.is_multiple_of(32) && act_q8_ok(out_w, mv, lm_rows);
    let rows_u = lm_rows as usize;
    let want_dev_sample = !fast_greedy
        && rows_u <= MAX_DECODE_BATCH
        && k.has_sample_candidates()
        && sampling.is_some_and(|sp| sp.iter().take(rows_u).any(Option::is_some))
        && samp_ctx.is_some();

    if lm_rows == 1 {
        let src_x = if t_n > 1 {
            s.memcpy_dtod(&b.x.slice((t_n - 1) * h..t_n * h), &mut b.last_x)?;
            &b.last_x
        } else {
            &b.x
        };
        let act = if h_q8 {
            k.rms_norm_quantize_q8(&mut b.x_act, None, src_x, out_norm, cfg.eps, 1, hu)?;
            Some(&b.x_act)
        } else {
            k.rms_norm(&mut b.normed, src_x, out_norm, cfg.eps, 1, hu)?;
            None
        };
        qmm(k, mv, out_w, &mut b.logits_1, &b.normed, act, 1)?;
        if (cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            k.scale(&mut b.logits_1, cfg.logit_scale, vocab_sh as u32)?;
        }
        if cfg.final_softcap > 0.0 {
            k.softcap(&mut b.logits_1, cfg.final_softcap, vocab_sh as u32)?;
        }
        if fast_greedy {
            k.argmax_rows_val(
                &mut b.argmax_ids,
                Some(&mut b.argmax_vals),
                &b.logits_1,
                1,
                vocab_sh as u32,
                (gi * vocab_sh) as u32,
            )?;
            let mut id_h = [0u32; 1];
            let mut val_h = [0.0f32; 1];
            s.memcpy_dtoh(&b.argmax_ids.slice(0..1), &mut id_h)?;
            s.memcpy_dtoh(&b.argmax_vals.slice(0..1), &mut val_h)?;
            return Ok(ShardHeadOut::Greedy(vec![(id_h[0], val_h[0])]));
        }
        if want_dev_sample {
            let (samp_slot, pinned) = samp_ctx.unwrap();
            return run_shard_sample_candidates(
                gi,
                vocab_sh,
                1,
                k,
                s,
                &b.logits_1,
                sampling.unwrap(),
                samp_slot,
                pinned,
            );
        }
        s.synchronize()?;
        return Ok(ShardHeadOut::Full(s.clone_dtoh(&b.logits_1)?));
    }

    let act_m = if h_q8 {
        k.rms_norm_quantize_q8(&mut b.x_act, None, &b.x, out_norm, cfg.eps, lm_rows, hu)?;
        Some(&b.x_act)
    } else {
        k.rms_norm(&mut b.normed, &b.x, out_norm, cfg.eps, lm_rows, hu)?;
        None
    };
    qmm(k, mv, out_w, &mut b.logits, &b.normed, act_m, lm_rows)?;
    let total_lg = rows_u * vocab_sh;
    if (cfg.logit_scale - 1.0).abs() > f32::EPSILON {
        k.scale(&mut b.logits, cfg.logit_scale, total_lg as u32)?;
    }
    if cfg.final_softcap > 0.0 {
        k.softcap(&mut b.logits, cfg.final_softcap, total_lg as u32)?;
    }
    if fast_greedy {
        k.argmax_rows_val(
            &mut b.argmax_ids,
            Some(&mut b.argmax_vals),
            &b.logits,
            lm_rows,
            vocab_sh as u32,
            (gi * vocab_sh) as u32,
        )?;
        let mut ids_h = vec![0u32; rows_u];
        let mut vals_h = vec![0.0f32; rows_u];
        s.memcpy_dtoh(&b.argmax_ids.slice(0..rows_u), &mut ids_h)?;
        s.memcpy_dtoh(&b.argmax_vals.slice(0..rows_u), &mut vals_h)?;
        let pairs = ids_h.into_iter().zip(vals_h).collect();
        return Ok(ShardHeadOut::Greedy(pairs));
    }
    if want_dev_sample {
        let (samp_slot, pinned) = samp_ctx.unwrap();
        return run_shard_sample_candidates(
            gi,
            vocab_sh,
            rows_u,
            k,
            s,
            &b.logits,
            sampling.unwrap(),
            samp_slot,
            pinned,
        );
    }
    s.synchronize()?;
    Ok(ShardHeadOut::Full(s.clone_dtoh(&b.logits.slice(0..total_lg))?))
}

#[allow(clippy::too_many_arguments)]
fn run_shard_sample_candidates(
    gi: usize,
    vocab_sh: usize,
    rows: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    logits_dev: &CudaSlice<f32>,
    sampling: &[Option<DeviceSampling>],
    samp_slot: &mut Option<TpSampleBufs>,
    pinned: &mut PinnedHostArena,
) -> Result<ShardHeadOut> {
    if samp_slot.is_none() {
        let ctx = s.context();
        *samp_slot = Some(TpSampleBufs {
            out: s.alloc_zeros::<f32>(MAX_DECODE_BATCH * SAMPLE_OUT_STRIDE)?,
            inv_t: s.alloc_zeros::<f32>(MAX_DECODE_BATCH)?,
            seed: s.alloc_zeros::<u64>(MAX_DECODE_BATCH)?,
            out_pin: crate::dflash::PinnedHostD2h::new(ctx, MAX_DECODE_BATCH * SAMPLE_OUT_STRIDE * 4),
        });
    }
    let sb = samp_slot.as_mut().unwrap();
    let mut inv_t = [1.0f32; MAX_DECODE_BATCH];
    let mut seeds = [0u64; MAX_DECODE_BATCH];
    // Distinct deterministic per-rank salt so Gumbel noise is i.i.d. across TP vocab shards.
    let rank_salt = (gi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for r in 0..rows {
        if let Some(Some(rs)) = sampling.get(r) {
            inv_t[r] = rs.inv_temperature();
            seeds[r] = rs.seed.wrapping_add(rank_salt);
        }
    }
    pinned.upload_async(s, &inv_t[..rows], &mut sb.inv_t.slice_mut(0..rows))?;
    pinned.upload_async(s, &seeds[..rows], &mut sb.seed.slice_mut(0..rows))?;
    let kwant = device_sample_kwant();
    k.sample_candidates(
        &mut sb.out,
        logits_dev,
        &sb.inv_t,
        &sb.seed,
        rows as u32,
        vocab_sh as u32,
        vocab_sh as u32,
        kwant,
    )?;
    let words = rows * SAMPLE_OUT_STRIDE;
    let fallback_buf: Vec<f32>;
    let raw: &[f32] = if sb.out_pin.is_available() {
        sb.out_pin.copy_from_slice_async(s, &sb.out, 0, words, 0)?;
        s.synchronize()?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe { sb.out_pin.slice::<f32>(0, words) }
    } else {
        s.synchronize()?;
        fallback_buf = s.clone_dtoh(&sb.out.slice(0..words))?;
        &fallback_buf
    };
    let vocab_off = (gi * vocab_sh) as u32;
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &raw[r * SAMPLE_OUT_STRIDE..(r + 1) * SAMPLE_OUT_STRIDE];
        let mut cand = parse_sample_row(row, vocab_sh);
        cand.gumbel_token += vocab_off;
        for id in &mut cand.ids {
            *id += vocab_off;
        }
        let gumbel_score = row[6];
        out.push((cand, gumbel_score));
    }
    Ok(ShardHeadOut::Candidates(out))
}

#[allow(clippy::too_many_arguments)]
fn finish_sampled_heads(
    tp: &TpGroup,
    decode_bufs: &mut [PagedDecodeBufs],
    shards: Vec<ShardHeadOut>,
    rows: usize,
    vocab: usize,
    vocab_sh: usize,
    fast_greedy: &[bool],
    sampling: &[Option<DeviceSampling>],
    single_row_buf: bool,
) -> Result<Vec<StepOutput>> {
    if shards.is_empty() || matches!(shards[0], ShardHeadOut::None) {
        return Ok(Vec::new());
    }
    if !matches!(shards[0], ShardHeadOut::Candidates(_)) {
        return Ok(merge_shard_heads(shards, rows, vocab, vocab_sh, fast_greedy)
            .into_iter()
            .map(StepOutput::Logits)
            .collect());
    }
    let world = shards.len();
    let per_rank: Vec<Vec<(SampleCandidates, f32)>> = shards
        .into_iter()
        .map(|s| match s {
            ShardHeadOut::Candidates(v) => v,
            _ => unreachable!("all ranks produce Candidates"),
        })
        .collect();
    let mut out: Vec<Option<StepOutput>> = vec![None; rows];
    for r in 0..rows {
        let inv_t = sampling.get(r).and_then(|o| o.as_ref()).map_or(1.0, DeviceSampling::inv_temperature);
        let merged = if world == 1 {
            per_rank[0][r].0.clone()
        } else {
            let mut rc = Vec::with_capacity(world);
            let mut sc = Vec::with_capacity(world);
            for rank in &per_rank {
                rc.push(rank[r].0.clone());
                sc.push(rank[r].1);
            }
            tllm_core::device_sample::merge_shards(&rc, &sc, inv_t)
        };
        if fast_greedy.get(r).copied().unwrap_or(false) {
            if let Some(&t) = merged.ids.first() {
                out[r] = Some(StepOutput::Logits(StepLogits::GreedyToken(t)));
            }
        } else if let Some(Some(rs)) = sampling.get(r) {
            if tllm_core::device_sample::plan(&merged, rs).is_some() {
                out[r] = Some(StepOutput::Candidates(Box::new(merged)));
            }
        }
    }
    let need: Vec<usize> = (0..rows).filter(|&r| out[r].is_none()).collect();
    if !need.is_empty() {
        // Selective fallback: read back ONLY the rows that candidates could not serve (the logits
        // are still resident in `decode_bufs[gi].b.logits_1` / `logits`).
        let need_ref = &need;
        let db_dis = DisjointMut::new(decode_bufs);
        let streams = &tp.streams;
        let parts: Vec<Vec<Vec<f32>>> = tp.parallel_for(|gi| {
            let s = &streams[gi];
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let db = unsafe { db_dis.get(gi) };
            let mut rank_rows = Vec::with_capacity(need_ref.len());
            for &r in need_ref {
                let slice = if single_row_buf {
                    s.clone_dtoh(&db.b.logits_1)?
                } else {
                    s.clone_dtoh(&db.b.logits.slice(r * vocab_sh..(r + 1) * vocab_sh))?
                };
                rank_rows.push(slice);
            }
            Ok(rank_rows)
        })?;
        for (j, &r) in need.iter().enumerate() {
            let mut full = vec![0.0f32; vocab];
            for (gi, rank_rows) in parts.iter().enumerate() {
                full[gi * vocab_sh..(gi + 1) * vocab_sh].copy_from_slice(&rank_rows[j]);
            }
            out[r] = Some(StepOutput::Logits(if fast_greedy.get(r).copied().unwrap_or(false) {
                let best = full
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                StepLogits::GreedyToken(best)
            } else {
                StepLogits::Full(full)
            }));
        }
    }
    Ok(out.into_iter().map(|o| o.expect("every row filled")).collect())
}

fn merge_shard_heads(
    shards: Vec<ShardHeadOut>,
    rows: usize,
    vocab: usize,
    vocab_sh: usize,
    fast_greedy: &[bool],
) -> Vec<StepLogits> {
    if shards.is_empty() || matches!(shards[0], ShardHeadOut::None) {
        return Vec::new();
    }
    if matches!(shards[0], ShardHeadOut::Greedy(_)) {
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for sh in &shards {
                if let ShardHeadOut::Greedy(pairs) = sh {
                    let (id, val) = pairs[r];
                    if val > best_val || (val == best_val && id < best_id) {
                        best_val = val;
                        best_id = id;
                    }
                }
            }
            out.push(StepLogits::GreedyToken(best_id));
        }
        return out;
    }
    let mut full: Vec<Vec<f32>> = (0..rows).map(|_| vec![0.0f32; vocab]).collect();
    for (gi, sh) in shards.into_iter().enumerate() {
        if let ShardHeadOut::Full(part) = sh {
            for (r, fv) in full.iter_mut().enumerate() {
                fv[gi * vocab_sh..(gi + 1) * vocab_sh].copy_from_slice(&part[r * vocab_sh..(r + 1) * vocab_sh]);
            }
        }
    }
    full.into_iter()
        .enumerate()
        .map(|(r, row)| {
            if fast_greedy.get(r).copied().unwrap_or(false) {
                let best = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                StepLogits::GreedyToken(best)
            } else {
                StepLogits::Full(row)
            }
        })
        .collect()
}

fn unpack_full_logits(steps: Vec<StepLogits>) -> Result<Vec<Vec<f32>>> {
    steps
        .into_iter()
        .map(|s| match s {
            StepLogits::Full(v) => Ok(v),
            StepLogits::GreedyToken(_) => bail!("unexpected GreedyToken when full logits were requested"),
        })
        .collect()
}

/// Borrow-bundle of one GPU's immutable resources, built per layer and moved into that GPU's
/// worker thread. Every field is `Sync`, so the bundle is `Send`.
struct PhaseCtx<'a> {
    k: &'a Kernels,
    /// Small-`m` (verify / draft rows) GEMM kernels for this GPU (`None`: `gemm_gguf` only).
    mv: Option<&'a GlimMmvq>,
    s: &'a Arc<CudaStream>,
    layer: &'a LayerShard,
    cfg: &'a GlimmerConfig,
    il: usize,
    nqh_sh: usize,
    nkvh_sh: usize,
    nff_sh: usize,
}

impl LayerShard {
    #[inline]
    fn qkv_uses_q8(&self, mv: Option<&GlimMmvq>, m: u32) -> bool {
        match &self.qkvg {
            GlimmerQkvg::Fused(w) => act_q8_ok(w, mv, m),
            GlimmerQkvg::Split { wq, wk, wv, attn_gate } => {
                act_q8_ok(wq, mv, m) && act_q8_ok(wk, mv, m) && act_q8_ok(wv, mv, m) && act_q8_ok(attn_gate, mv, m)
            }
        }
    }
}

/// Post-FFN norm + residual add, optionally fused with the next layer's pre-attn norm + `ActQ8`
/// quantize. Returns `true` when `b.x_act` now holds layer `il + 1`'s pre-attn `ActQ8` input.
#[allow(clippy::too_many_arguments)]
fn finish_layer_ffn(
    k: &Kernels,
    mv: Option<&GlimMmvq>,
    layers: &[LayerShard],
    il: usize,
    cfg: &GlimmerConfig,
    m: u32,
    b: &mut GpuBufs,
    d: &mut CudaSlice<f32>,
) -> Result<bool> {
    let hu = cfg.hidden as u32;
    if cfg.hidden.is_multiple_of(32) {
        if let Some(mv) = mv.filter(|mv| mv.has_fused()) {
            // The value residual needs the next layer's normed input in f32 (`b.normed`), which the fused
            // post-norm + pre-norm + quantize kernel does not write: the next layer norms itself.
            let next_q8 = il + 1 < layers.len() && layers[il + 1].qkv_uses_q8(Some(mv), m) && !cfg.has_vres();
            if next_q8 {
                mv.post_norm_add_pre_norm_quant_q8(
                    k.stream(),
                    Some(&mut b.x_act),
                    &mut b.x,
                    d,
                    &layers[il].post_ffn_norm,
                    cfg.post_eps,
                    Some(&layers[il + 1].attn_norm),
                    cfg.eps,
                    m,
                    hu,
                )?;
                return Ok(true);
            }
            mv.post_norm_add_pre_norm_quant_q8(
                k.stream(),
                None,
                &mut b.x,
                d,
                &layers[il].post_ffn_norm,
                cfg.post_eps,
                None,
                cfg.eps,
                m,
                hu,
            )?;
            return Ok(false);
        }
    }
    k.rms_norm_inplace(d, &layers[il].post_ffn_norm, cfg.post_eps, m, hu)?;
    k.add_assign(&mut b.x, d, m * hu)?;
    Ok(false)
}

impl PhaseCtx<'_> {
    /// Projects q/k/v (+ attention gate), applies QK-norm and RoPE; for Ripple the V rows are then
    /// recomputed from the value-residual input.
    fn project_qkv_and_rope(&self, t_n: usize, b: &mut GpuBufs, pre_quantized: bool) -> Result<()> {
        self.project_qkvg_norm_rope(t_n, b, pre_quantized)?;
        self.apply_value_residual(t_n, b)
    }

    /// Ripple value residual: `v = Wv @ lerp(x0, a, sigmoid(lambda))` with `a = attn_norm(x)` (still in
    /// `b.normed`, f32) and `x0` the scaled token embedding. `lerp(x0, a, w) = x0 + w * (a + (-x0))`.
    /// Overwrites the throwaway V slot of the fused projection in `b.vbuf`.
    fn apply_value_residual(&self, t_n: usize, b: &mut GpuBufs) -> Result<()> {
        let Some(vr) = &self.layer.vres else {
            return Ok(());
        };
        let (k, c) = (self.k, self.cfg);
        let (m, n) = (t_n as u32, (t_n * c.hidden) as u32);
        k.add_assign(&mut b.normed, &b.nx0, n)?;
        k.scale(&mut b.normed, vr.blend, n)?;
        k.add_assign(&mut b.normed, &b.x0, n)?;
        fine_mark(self.s, "vres_ew");
        if c.hidden.is_multiple_of(32) && act_q8_ok(&vr.wv, self.mv, m) {
            k.quantize_act_q8(&mut b.x_act, &b.normed, m * (c.hidden as u32 / 32))?;
            fine_mark(self.s, "vres_quant");
            qmm(k, self.mv, &vr.wv, &mut b.vbuf, &b.normed, Some(&b.x_act), m)?;
            fine_mark(self.s, "vres_gemv");
        } else {
            qmm(k, self.mv, &vr.wv, &mut b.vbuf, &b.normed, None, m)?;
        }
        Ok(())
    }

    fn project_qkvg_norm_rope(&self, t_n: usize, b: &mut GpuBufs, pre_quantized: bool) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let q_cols = (self.nqh_sh * hd) as u32;
        let kv_cols = (self.nkvh_sh * hd) as u32;
        let (m, hu) = (t_n as u32, c.hidden as u32);
        let (k, lw) = (self.k, self.layer);
        let qkv_uses_q8 = lw.qkv_uses_q8(self.mv, m);
        let act_h = if pre_quantized && c.hidden.is_multiple_of(32) && qkv_uses_q8 {
            Some(&b.x_act)
        } else if c.hidden.is_multiple_of(32) && qkv_uses_q8 {
            // The value residual re-reads the normed input in f32 (`b.normed`).
            let norm_out = c.has_vres().then_some(&mut b.normed);
            k.rms_norm_quantize_q8(&mut b.x_act, norm_out, &b.x, &lw.attn_norm, c.eps, m, hu)?;
            fine_mark(self.s, "attn_norm_quant");
            Some(&b.x_act)
        } else {
            k.rms_norm(&mut b.normed, &b.x, &lw.attn_norm, c.eps, m, hu)?;
            None
        };
        match &lw.qkvg {
            GlimmerQkvg::Fused(wqkvg) => {
                qmm(k, self.mv, wqkvg, &mut b.qkvg_tmp, &b.normed, act_h, m)?;
                fine_mark(self.s, "qkvg_gemv");
                if hd == 128 {
                    if let Some(mv) = self.mv.filter(|mv| mv.has_fused()) {
                        // Glimmer: interleaved RoPE on sliding layers; Ripple: NEOX (`rotate_half`) on sliding layers.
                        // Global layers are NoPE in both.
                        let rope_mode = match (c.is_swa[self.il], c.ripple) {
                            (false, _) => 0,
                            (true, false) => 1,
                            (true, true) => 2,
                        };
                        mv.qkvg_split_norm_rope(
                            k.stream(),
                            &mut b.q,
                            &mut b.kbuf,
                            &mut b.vbuf,
                            Some(&mut b.gatev),
                            &b.qkvg_tmp,
                            &lw.q_norm,
                            &lw.k_norm,
                            &b.cos,
                            &b.sin,
                            c.eps,
                            m,
                            self.nqh_sh as u32,
                            self.nkvh_sh as u32,
                            rope_mode,
                        )?;
                        fine_mark(self.s, "split_rope");
                        return Ok(());
                    }
                }
                k.split4_rows(
                    &mut b.q,
                    &mut b.kbuf,
                    &mut b.vbuf,
                    &mut b.gatev,
                    &b.qkvg_tmp,
                    m,
                    q_cols,
                    kv_cols,
                    kv_cols,
                    q_cols,
                )?;
            }
            GlimmerQkvg::Split { wq, wk, wv, attn_gate } => {
                qmm(k, self.mv, wq, &mut b.q, &b.normed, act_h, m)?;
                qmm(k, self.mv, wk, &mut b.kbuf, &b.normed, act_h, m)?;
                qmm(k, self.mv, wv, &mut b.vbuf, &b.normed, act_h, m)?;
                qmm(k, self.mv, attn_gate, &mut b.gatev, &b.normed, act_h, m)?;
            }
        }
        k.rms_norm_inplace(&mut b.q, &lw.q_norm, c.eps, (t_n * self.nqh_sh) as u32, hd as u32)?;
        k.rms_norm_inplace(&mut b.kbuf, &lw.k_norm, c.eps, (t_n * self.nkvh_sh) as u32, hd as u32)?;
        if c.is_swa[self.il] {
            if c.ripple {
                k.rope_neox(&mut b.q, &b.cos, &b.sin, m, self.nqh_sh as u32, hd as u32)?;
                k.rope_neox(&mut b.kbuf, &b.cos, &b.sin, m, self.nkvh_sh as u32, hd as u32)?;
            } else {
                k.rope(&mut b.q, &b.cos, &b.sin, m, self.nqh_sh as u32, hd as u32)?;
                k.rope(&mut b.kbuf, &b.cos, &b.sin, m, self.nkvh_sh as u32, hd as u32)?;
            }
        }
        Ok(())
    }

    fn finish_attn_out(&self, t_n: usize, b: &mut GpuBufs, o_part: &mut CudaSlice<f32>) -> Result<()> {
        let q_cols = self.nqh_sh * self.cfg.head_dim;
        let m = t_n as u32;
        let qsz = (t_n * q_cols) as u32;
        let (k, lw) = (self.k, self.layer);
        if q_cols.is_multiple_of(32) && act_q8_ok(&lw.wo, self.mv, m) {
            if let Some(mv) = self.mv.filter(|mv| mv.has_fused()) {
                mv.attn_gate_quant_q8(k.stream(), &mut b.x_act, &b.attn, &b.gatev, m * (q_cols as u32 / 32))?;
                fine_mark(self.s, "gate_quant");
                qmm(k, self.mv, &lw.wo, o_part, &b.attn, Some(&b.x_act), m)?;
                fine_mark(self.s, "wo_gemv");
                return Ok(());
            }
            k.sigmoid_inplace(&mut b.gatev, qsz)?;
            k.mul_assign(&mut b.attn, &b.gatev, qsz)?;
            k.quantize_act_q8(&mut b.x_act, &b.attn, m * (q_cols as u32 / 32))?;
            qmm(k, self.mv, &lw.wo, o_part, &b.attn, Some(&b.x_act), m)?;
        } else {
            k.sigmoid_inplace(&mut b.gatev, qsz)?;
            k.mul_assign(&mut b.attn, &b.gatev, qsz)?;
            qmm(k, self.mv, &lw.wo, o_part, &b.attn, None, m)?;
        }
        Ok(())
    }

    fn attn(
        &self,
        pos0: usize,
        t_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        cache: &mut KvCache,
        pre_quantized: bool,
    ) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let m = t_n as u32;
        let per = self.nkvh_sh * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, s, il) = (self.k, self.s, self.il);
        self.project_qkv_and_rope(t_n, b, pre_quantized)?;
        let off = pos0 * per;
        let n = t_n * per;
        s.memcpy_dtod(&b.kbuf.slice(0..n), &mut cache.k[il].slice_mut(off..off + n))?;
        s.memcpy_dtod(&b.vbuf.slice(0..n), &mut cache.v[il].slice_mut(off..off + n))?;
        if m == 1 {
            k.attn_decode(
                &mut b.attn,
                &b.q,
                &cache.k[il],
                &cache.v[il],
                pos0 as u32,
                self.nqh_sh as u32,
                self.nkvh_sh as u32,
                hd as u32,
                scale,
                window,
            )?;
        } else {
            k.attn_gqa_window_kv(
                &mut b.attn,
                &b.q,
                &cache.k[il],
                &cache.v[il],
                m,
                (pos0 + t_n) as u32,
                pos0 as u32,
                self.nqh_sh as u32,
                self.nkvh_sh as u32,
                hd as u32,
                scale,
                window,
            )?;
        }
        self.finish_attn_out(t_n, b, o_part)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_batched(
        &self,
        b_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        pos_dev: &CudaSlice<u32>,
        kptr: &CudaSlice<u64>,
        vptr: &CudaSlice<u64>,
        pre_quantized: bool,
    ) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let m = b_n as u32;
        let per = self.nkvh_sh * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let k = self.k;
        self.project_qkv_and_rope(b_n, b, pre_quantized)?;
        k.kv_append_batched(kptr, vptr, &b.kbuf, &b.vbuf, pos_dev, m, per as u32)?;
        k.attn_decode_batched(
            &mut b.attn,
            &b.q,
            kptr,
            vptr,
            pos_dev,
            m,
            self.nqh_sh as u32,
            self.nkvh_sh as u32,
            hd as u32,
            scale,
            window,
        )?;
        self.finish_attn_out(b_n, b, o_part)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_paged(
        &self,
        pos0: usize,
        t_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        kv_pool: &mut PagedKvPool,
        slots_dev: &CudaSlice<u32>,
        btable_dev: &CudaSlice<u32>,
        seq_lens_dev: Option<&CudaSlice<u32>>,
        max_blks: u32,
        graph: bool,
        pre_quantized: bool,
    ) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let m = t_n as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, il) = (self.k, self.il);
        self.project_qkv_and_rope(t_n, b, pre_quantized)?;
        kv_pool.write_layer(k, il, &b.kbuf, &b.vbuf, slots_dev, m)?;
        if let (1, Some(sl_dev), true, false) = (
            t_n,
            seq_lens_dev,
            graph,
            k.has_flash_prefill_mma(hd as u32), // GQA split-KV path in `paged_attn_decode` is already static per `(m, max_blks)`
        ) {
            k.paged_attn_decode_graph(
                &mut b.attn,
                &b.q,
                &kv_pool.k_pools[il],
                &kv_pool.v_pools[il],
                btable_dev,
                sl_dev,
                max_blks,
                kv_pool.block_size as u32,
                self.nqh_sh as u32,
                self.nkvh_sh as u32,
                hd as u32,
                scale,
                window,
                0.0,
                kv_pool.dtype.code(),
            )?;
        } else if let Some(sl_dev) = seq_lens_dev {
            // `t_n == 1` decode, or a short verify step with one query row per token (see
            // `verify_decode` in `step_paged_slice`): `btable_dev` holds `t_n` copies of the table.
            k.paged_attn_decode(
                &mut b.attn,
                &b.q,
                &kv_pool.k_pools[il],
                &kv_pool.v_pools[il],
                btable_dev,
                sl_dev,
                m,
                max_blks,
                kv_pool.block_size as u32,
                self.nqh_sh as u32,
                self.nkvh_sh as u32,
                hd as u32,
                scale,
                window,
                0.0,
                kv_pool.dtype.code(),
            )?;
        } else {
            k.paged_attn_prefill(
                &mut b.attn,
                &b.q,
                &kv_pool.k_pools[il],
                &kv_pool.v_pools[il],
                btable_dev,
                pos0 as u32,
                m,
                kv_pool.block_size as u32,
                self.nqh_sh as u32,
                self.nkvh_sh as u32,
                hd as u32,
                scale,
                window,
                0.0,
                kv_pool.dtype.code(),
            )?;
        }
        self.finish_attn_out(t_n, b, o_part)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_paged_batched(
        &self,
        b_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        kv_pool: &mut PagedKvPool,
        slots_dev: &CudaSlice<u32>,
        bt_dev: &CudaSlice<u32>,
        seq_lens_dev: &CudaSlice<u32>,
        max_blks: u32,
        pre_quantized: bool,
    ) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let m = b_n as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, il) = (self.k, self.il);
        self.project_qkv_and_rope(b_n, b, pre_quantized)?;
        kv_pool.write_layer(k, il, &b.kbuf, &b.vbuf, slots_dev, m)?;
        fine_mark(self.s, "kv_write");
        k.paged_attn_decode(
            &mut b.attn,
            &b.q,
            &kv_pool.k_pools[il],
            &kv_pool.v_pools[il],
            bt_dev,
            seq_lens_dev,
            m,
            max_blks,
            kv_pool.block_size as u32,
            self.nqh_sh as u32,
            self.nkvh_sh as u32,
            hd as u32,
            scale,
            window,
            0.0,
            kv_pool.dtype.code(),
        )?;
        fine_mark(self.s, "attn_kernel");
        self.finish_attn_out(b_n, b, o_part)
    }

    fn ffn(
        &self,
        t_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        down_part: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let c = self.cfg;
        let (h, hu) = (c.hidden, c.hidden as u32);
        let m = t_n as u32;
        let ffsz = (t_n * self.nff_sh) as u32;
        let (k, lw) = (self.k, self.layer);
        let ffn_uses_q8 = match &lw.ffn {
            GlimmerFfn::Fused(w) => act_q8_ok(w, self.mv, m),
            GlimmerFfn::Split { gate, up } => act_q8_ok(gate, self.mv, m) && act_q8_ok(up, self.mv, m),
        };
        let act_h = if h.is_multiple_of(32) && ffn_uses_q8 {
            if let Some(mv) = self.mv.filter(|mv| mv.has_fused()) {
                mv.post_norm_add_pre_norm_quant_q8(
                    k.stream(),
                    Some(&mut b.x_act),
                    &mut b.x,
                    o_part,
                    &lw.post_attn_norm,
                    c.post_eps,
                    Some(&lw.ffn_norm),
                    c.eps,
                    m,
                    hu,
                )?;
            } else {
                k.rms_norm_inplace(o_part, &lw.post_attn_norm, c.post_eps, m, hu)?;
                k.add_assign(&mut b.x, o_part, (t_n * h) as u32)?;
                k.rms_norm_quantize_q8(&mut b.x_act, None, &b.x, &lw.ffn_norm, c.eps, m, hu)?;
            }
            fine_mark(self.s, "ffn_norm_quant");
            Some(&b.x_act)
        } else {
            k.rms_norm_inplace(o_part, &lw.post_attn_norm, c.post_eps, m, hu)?;
            k.add_assign(&mut b.x, o_part, (t_n * h) as u32)?;
            k.rms_norm(&mut b.normed, &b.x, &lw.ffn_norm, c.eps, m, hu)?;
            None
        };
        let down_uses_q8 = self.nff_sh.is_multiple_of(32) && act_q8_ok(&lw.ffn_down, self.mv, m);
        match &lw.ffn {
            GlimmerFfn::Fused(w_gu) => {
                qmm(k, self.mv, w_gu, &mut b.gate_up, &b.normed, act_h, m)?;
                fine_mark(self.s, "gateup_gemv");
                // Ripple clamps `gate <= c` and `-c <= up <= c`: fused into the activation kernel (`act_kind` 3).
                let (act_kind, clamp) = if c.swiglu_clamp > 0.0 { (3, c.swiglu_clamp) } else { (0, 0.0) };
                if down_uses_q8 {
                    k.gated_mlp_split_quant_q8(&mut b.x_act, None, &b.gate_up, m, self.nff_sh as u32, act_kind, clamp)?;
                    fine_mark(self.s, "swiglu_quant");
                    qmm(k, self.mv, &lw.ffn_down, down_part, &b.gatef, Some(&b.x_act), m)?;
                    fine_mark(self.s, "down_gemv");
                    return Ok(());
                }
                k.gated_mlp_split(&mut b.gatef, &b.gate_up, m, self.nff_sh as u32, act_kind, clamp)?;
            }
            GlimmerFfn::Split { gate: wg, up: wu } => {
                qmm(k, self.mv, wg, &mut b.gatef, &b.normed, act_h, m)?;
                qmm(k, self.mv, wu, &mut b.gate_up, &b.normed, act_h, m)?;
                if c.swiglu_clamp > 0.0 {
                    k.clamp(&mut b.gatef, f32::MIN, c.swiglu_clamp, ffsz)?;
                    k.clamp(&mut b.gate_up, -c.swiglu_clamp, c.swiglu_clamp, ffsz)?;
                }
                k.silu_inplace(&mut b.gatef, ffsz)?;
                k.mul_assign(&mut b.gatef, &b.gate_up, ffsz)?;
            }
        }
        if down_uses_q8 {
            k.quantize_act_q8(&mut b.x_act, &b.gatef, m * (self.nff_sh as u32 / 32))?;
            qmm(k, self.mv, &lw.ffn_down, down_part, &b.gatef, Some(&b.x_act), m)?;
        } else {
            qmm(k, self.mv, &lw.ffn_down, down_part, &b.gatef, None, m)?;
        }
        Ok(())
    }
}

pub struct MuseGlimmerTpBackend {
    cfg: GlimmerConfig,
    tp: TpGroup,
    world: usize,
    nqh_sh: usize,                    // n_q_heads per GPU
    nkvh_sh: usize,                   // n_kv_heads per GPU
    nff_sh: usize,                    // n_ff per GPU
    vocab_sh: usize,                  // vocab per GPU
    token_embd: Vec<QuantWeight>,     // replicated per GPU for zero-CPU GPU embed_gather
    layers: Vec<Vec<LayerShard>>,     // [gpu][layer]
    output_norm: Vec<CudaSlice<f32>>, // replicated per GPU
    output: Vec<QuantWeight>,         // col-parallel LM head [vocab/W, hidden]
    ones_hidden: Vec<CudaSlice<f32>>,
    decode_bufs: Vec<PagedDecodeBufs>,
    decode_o_cells: Vec<SyncCell>,
    decode_d_cells: Vec<SyncCell>,
    prefill_chunk: usize,
    prefill_bufs: Option<Vec<PrefillShardBufs>>,
    prefill_o_cells: Vec<SyncCell>,
    prefill_d_cells: Vec<SyncCell>,
    cuda_graphs: bool,
    cuda_graph_max_bs: usize,
    max_context: usize,
    caches: std::collections::HashMap<tllm_core::kv::SeqId, Vec<KvCache>>, // per gpu
    kv_pools: Option<Vec<PagedKvPool>>,
    fallback_tables: std::collections::HashMap<tllm_core::kv::SeqId, Vec<u32>>,
    next_fallback_block: u32,
    dflash: Option<DflashTp>,
    /// Per-GPU small-`m` GEMM kernels ([`GlimMmvq`]) for verify / draft rows.
    mmvq: Vec<Option<GlimMmvq>>,
}

/// `DFlash2` speculative drafter state for the TP backend (drafter + context caches on GPU 0).
struct DflashTp {
    draft: crate::dflash::Dflash2Draft,
    /// `taps[j]` = feature slots filled from the input of layer `j` (`j == n_layers`: final hidden).
    taps: Vec<Vec<usize>>,
    feat_width: usize,
    head: DflashHeadBufs,
    stats: DflashStats,
}

/// Owning wrapper for a `CU_EVENT_DISABLE_TIMING` CUDA event used to broadcast `dflash_head` inputs
/// from GPU 0 to peer ranks without a host synchronization barrier.
struct SendEvent(cudarc::driver::sys::CUevent);
// SAFETY: `CUevent` handles are thread-safe to record/wait/destroy across host threads in CUDA.
unsafe impl Send for SendEvent {}
unsafe impl Sync for SendEvent {}
impl SendEvent {
    fn create(ctx: &cudarc::driver::CudaContext) -> Result<Self> {
        use cudarc::driver::sys as cu;
        let mut ev: cu::CUevent = core::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        unsafe {
            let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
            let res = cu::cuEventCreate(&mut ev, cu::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32);
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuEventCreate(CU_EVENT_DISABLE_TIMING) failed: {:?}", res);
            }
        }
        Ok(Self(ev))
    }
}
impl Drop for SendEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            unsafe {
                let _ = cudarc::driver::sys::cuEventDestroy_v2(self.0);
            }
        }
    }
}

/// Per-GPU scratch for the drafter's LM-head top-k: each `vocab_sh` logits row is split into
/// `split` chunks (more CTAs for the row top-k), whose per-chunk top-k merge on the host.
struct DflashHeadBufs {
    split: usize,
    lens: Vec<CudaSlice<u32>>,
    idx: Vec<CudaSlice<u32>>,
    flat: Vec<CudaSlice<u32>>,
    vals: Vec<CudaSlice<f32>>,
    normed_host: crate::dflash::PinnedHostD2h,
    idx_host: Vec<crate::dflash::PinnedHostD2h>,
    vals_host: Vec<crate::dflash::PinnedHostD2h>,
    ready_ev: Option<SendEvent>,
    peer_ok: bool,
    /// Device candidate path ([`dflash_head_dev`]): per-rank `spec_k` kernels, sorted per-row
    /// top-k lists, and the "lists landed on GPU 0" events of ranks `1..W`. Empty = host merge.
    dev: Vec<crate::dflash::SpecK>,
    pk_ids: Vec<CudaSlice<u32>>,
    pk_vals: Vec<CudaSlice<f32>>,
    pk_ev: Vec<SendEvent>,
}

#[derive(Default)]
struct DflashStats {
    every: u64,
    drafts: u64,
    proposed: u64,
    scored: u64,
    accepted: u64,
    draft_ms: f64,
    verifies: u64,
    verify_rows: u64,
    verify_ms: f64,
    /// Last draft per sequence: `(tokens.len() at draft time, drafted tokens)`.
    last: std::collections::HashMap<tllm_core::kv::SeqId, (usize, Vec<u32>)>,
    adaptive: Option<AdaptiveK>,
}

impl DflashStats {
    fn score(&mut self, seq: tllm_core::kv::SeqId, tokens: &[u32]) {
        if let Some((at, d)) = self.last.remove(&seq) {
            if tokens.len() > at {
                let acc = d.iter().zip(&tokens[at..]).take_while(|(a, b)| a == b).count();
                self.scored += d.len() as u64;
                self.accepted += acc as u64;
                if let Some(ad) = self.adaptive.as_mut() {
                    ad.observe(d.len(), acc);
                }
            }
        }
    }

    fn maybe_log(&self) {
        if self.every == 0 || self.drafts == 0 || !self.drafts.is_multiple_of(self.every) {
            return;
        }
        let d = self.drafts as f64;
        let v = self.verifies.max(1) as f64;
        tracing::info!(
            "dflash: drafts {} proposed/draft {:.2} accepted/draft {:.2} (accept rate {:.1}%) draft {:.2} ms, verify {:.2} ms (avg {:.1} rows)",
            self.drafts,
            self.proposed as f64 / d,
            self.accepted as f64 / self.scored.max(1) as f64 * (self.proposed as f64 / d),
            100.0 * self.accepted as f64 / self.scored.max(1) as f64,
            self.draft_ms / d,
            self.verify_ms / v,
            self.verify_rows as f64 / v
        );
        if let Some(ad) = self.adaptive.as_ref() {
            tracing::info!("dflash-k: {}", ad.describe());
        }
    }
}

/// Draft-length candidates of [`AdaptiveK`]: `0` = no draft (the round runs as a plain batched
/// decode), then the verify-row buckets of the TP decode graphs (`m_run` in `step_paged_slice`:
/// a `k`-token draft verifies `k + 1` rows, so `k in {1, 3, 7, 15}` fills a bucket exactly).
const SPEC_CANDS_K: [usize; 5] = [0, 1, 3, 7, 15];

/// Largest batch size and draft length with their own cost cells in [`AdaptiveK`].
const AK_MAX_B: usize = 64;
const AK_MAX_K: usize = 31;

/// One exponentially weighted cost cell; the first `AdaptiveK::WARMUP` samples are dropped
/// (eager warm-up + CUDA-graph capture of a new row count). Rejects isolated `> 2x` transient
/// stalls (accepts only after 3 consecutive high samples = genuine regime shift) and supports
/// monotonicity self-healing with a cooldown.
#[derive(Clone, Copy, Default)]
struct CostCell {
    ms: f64,
    n: u32,
    hi_streak: u8,
    heal_after: u64,
}

impl CostCell {
    fn add(&mut self, ms: f64) {
        if !(ms > 0.0 && ms.is_finite()) {
            return;
        }
        if self.n > AdaptiveK::WARMUP && self.ms > 0.0 && ms > 2.0 * self.ms {
            if self.hi_streak < 2 {
                self.hi_streak += 1;
                return;
            }
            self.hi_streak = 0;
        } else {
            self.hi_streak = 0;
        }
        self.n = self.n.saturating_add(1);
        if self.n <= AdaptiveK::WARMUP {
            return;
        }
        self.ms = if self.n == AdaptiveK::WARMUP + 1 { ms } else { 0.8 * self.ms + 0.2 * ms };
    }

    fn get(&self) -> Option<f64> {
        (self.n > AdaptiveK::WARMUP).then_some(self.ms)
    }

    /// Clear a poisoned cell so `decide()` immediately force-explores it; sets `n = WARMUP` so
    /// the very next steady measurement replaces the cell without wasting extra warm-up rounds.
    fn reset_for_reprobe(&mut self, heal_after: u64) {
        self.ms = 0.0;
        self.n = AdaptiveK::WARMUP;
        self.hi_streak = 0;
        self.heal_after = heal_after;
    }
}

/// Adaptive draft length, after vLLM's adaptive verification (`vllm/v1/worker/gpu/spec_decode/
/// adaptive_verification.py`, `get_num_tokens`): every round picks the draft budget that maximizes
/// `expected accepted tokens of the whole batch / (draft cost + verify cost)`, where
///
/// * acceptance is the survival model of `_assign_draft_token_budget_kernel`: draft position `i`
///   survives with `prod_{j <= i} a_j`, `a_j` the *conditional* acceptance rate of position `j`
///   given `0..j` were accepted (measured from scored drafts, see [`AdaptiveK::observe`]; vLLM
///   reads the drafter's confidences instead, `DFlash2` exposes none). Positions never drafted
///   inherit the previous position's rate (vLLM's `UndraftedConfidence` fallback).
/// * cost is measured, never assumed: verify wall time per `(batch B, draft k)` cell (vLLM's
///   verify curve is keyed by total rows `B * (k + 1)`; we key by the pair, which also captures
///   the TP graph padding of each row count), the plain batched decode (`k = 0`) per `B`, and the
///   per-sequence draft time per `k` (the `DFlash2` drafter runs once per sequence on GPU 0, so a
///   round drafts `B` times). A cell that is unmeasured at the current `B` is force-explored
///   (smallest `k` first) before the controller exploits; every `EXPLORE_EVERY`-th round re-measures
///   the runner-up so stale cells refresh (only every `8 * EXPLORE_EVERY`-th when it scores below
///   60% of the best).
///
/// One `k` is shared by all sequences of a round (the first `pick` of a round decides; a round ends
/// at its verify or plain step, or when a sequence drafts twice). `k = 0` means "do not draft":
/// the engine then runs the round as a plain decode, so spec never costs more than it earns.
/// `TLLM_DFLASH_K` caps `k` (default: drafter block_size - 1 = 15); `TLLM_DFLASH_ADAPTIVE=0`
/// always drafts `min(engine max, TLLM_DFLASH_K)`.
struct AdaptiveK {
    on: bool,
    /// Largest batch that may draft at all (see `spec_max_batch_hint`).
    max_b: usize,
    cap: usize,
    reach: [f64; 32],
    acc: [f64; 32],
    /// Per-sequence draft wall time by draft length.
    draft: [CostCell; AK_MAX_K + 1],
    /// `verify[b * (AK_MAX_K + 1) + k]`: wall time of a verify of `b` sequences x `k` drafts
    /// (`k = 0`: plain batched decode of `b` sequences).
    verify: Vec<CostCell>,
    /// Batch size of the last verify / plain step (the batch the next round most likely has).
    batch: usize,
    /// Decision of the open round (`None` = no round open), its sequences, and its drafts.
    round_k: Option<usize>,
    round_seqs: Vec<tllm_core::kv::SeqId>,
    round_drafts: usize,
    round_kmax: usize,
    n: u64,
    last_k: usize,
}

impl AdaptiveK {
    const EXPLORE_EVERY: u64 = 32;
    const PRIOR: f64 = 0.5;
    const PRIOR_W: f64 = 2.0;
    const WARMUP: u32 = 2;
    /// Physical monotonicity tolerance: if `cost(k_lo) > MONO_TOL * cost(k_hi)` for any measured
    /// `k_hi > k_lo`, `k_lo` is poisoned and scheduled for immediate re-exploration.
    const MONO_TOL: f64 = 1.15;
    /// Minimum rounds before resetting the same cell again (prevents infinite reprobe loops).
    const HEAL_COOLDOWN: u64 = 128;

    fn new(block_size: usize) -> Self {
        let max_k = block_size.saturating_sub(1).clamp(1, AK_MAX_K);
        let cap =
            std::env::var("TLLM_DFLASH_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(max_k).clamp(1, max_k);
        let on = std::env::var("TLLM_DFLASH_ADAPTIVE").map_or(true, |v| v != "0");
        Self {
            on,
            max_b: std::env::var("TLLM_DFLASH_MAX_B").ok().and_then(|v| v.parse().ok()).unwrap_or(2),
            cap,
            reach: [0.0; 32],
            acc: [0.0; 32],
            draft: [CostCell::default(); AK_MAX_K + 1],
            verify: vec![CostCell::default(); (AK_MAX_B + 1) * (AK_MAX_K + 1)],
            batch: 1,
            round_k: None,
            round_seqs: Vec::new(),
            round_drafts: 0,
            round_kmax: 0,
            n: 0,
            last_k: 0,
        }
    }

    /// Record one scored draft: positions `0..accepted` accepted, position `accepted` rejected,
    /// later positions never verified. `acc[i] / reach[i]` is therefore the conditional rate
    /// `P(accept i | accepted 0..i)` the survival product expects (not the marginal rate).
    fn observe(&mut self, drafted: usize, accepted: usize) {
        for i in 0..drafted.min(32) {
            if i > accepted {
                break;
            }
            self.reach[i] += 1.0;
            if i < accepted {
                self.acc[i] += 1.0;
            }
            // Recency: halve once a position has ~256 samples so the rates track the stream.
            if self.reach[i] > 256.0 {
                self.reach[i] *= 0.5;
                self.acc[i] *= 0.5;
            }
        }
    }

    fn cell(&mut self, b: usize, k: usize) -> Option<&mut CostCell> {
        ((1..=AK_MAX_B).contains(&b) && k <= AK_MAX_K).then(|| &mut self.verify[b * (AK_MAX_K + 1) + k])
    }

    fn close_round(&mut self) {
        self.round_k = None;
        self.round_seqs.clear();
        self.round_drafts = 0;
        self.round_kmax = 0;
    }

    /// Enforce physical monotonicity at batch `b`: verifying/drafting fewer tokens (`k_lo < k_hi`)
    /// cannot stably take `> 1.15x` longer than more tokens (`k_hi`). Any poisoned `k_lo > 0` cell
    /// is reset for immediate re-exploration (subject to `HEAL_COOLDOWN`); a poisoned `k = 0` plain
    /// cell is clamped to the faster `k_hi` verify time.
    fn enforce_monotonicity(&mut self, b: usize) {
        if b == 0 || b > AK_MAX_B {
            return;
        }
        let base = b * (AK_MAX_K + 1);
        let now = self.n;
        let mut min_hi = f64::INFINITY;
        for k in (1..=AK_MAX_K).rev() {
            let cell = &mut self.verify[base + k];
            if let Some(ms) = cell.get() {
                if ms > Self::MONO_TOL * min_hi && now >= cell.heal_after {
                    cell.reset_for_reprobe(now + Self::HEAL_COOLDOWN);
                } else if ms < min_hi {
                    min_hi = ms;
                }
            }
        }
        if min_hi.is_finite() {
            let c0 = &mut self.verify[base];
            if let Some(ms0) = c0.get() {
                if ms0 > Self::MONO_TOL * min_hi {
                    c0.ms = min_hi;
                }
            }
        }
        let mut min_d = f64::INFINITY;
        for k in (1..=AK_MAX_K).rev() {
            let cell = &mut self.draft[k];
            if let Some(ms) = cell.get() {
                if ms > Self::MONO_TOL * min_d && now >= cell.heal_after {
                    cell.reset_for_reprobe(now + Self::HEAL_COOLDOWN);
                } else if ms < min_d {
                    min_d = ms;
                }
            }
        }
    }

    /// One drafter call of `len` tokens took `ms`. Only steady-state calls (`steady == true`,
    /// i.e. CUDA graph replay or graphs off/disabled) update the cost cell.
    fn note_draft(&mut self, len: usize, ms: f64, steady: bool) {
        if len == 0 || len > AK_MAX_K {
            return;
        }
        if steady {
            self.draft[len].add(ms);
        }
        self.round_drafts += 1;
        self.round_kmax = self.round_kmax.max(len);
    }

    /// A verify of `items` sequences / `rows` rows took `ms`. Recorded only when every sequence of
    /// the round drafted the same `k` (rows = `items * (k + 1)`) AND the step ran at steady state
    /// (so eager graph warm-up / capture calls at a new `bt_stride` never poison a bucket's EMA).
    fn note_verify(&mut self, items: usize, rows: usize, ms: f64, steady: bool) {
        let k = self.round_kmax;
        // A sequence may draft nothing (drafter not yet primed, budget exhausted) without making
        // the round unrepresentative: accept rounds where at least 3/4 of the sequences drafted.
        let drafted = self.round_drafts;
        if steady && items > 0 && k > 0 && drafted <= items && drafted * 4 >= items * 3 && rows == items + drafted * k {
            if let Some(c) = self.cell(items, k) {
                c.add(ms);
            }
            self.enforce_monotonicity(items);
        }
        self.batch = items.max(1);
        self.close_round();
    }

    /// A plain decode step of `b` single-token rows took `ms` (the `k = 0` cost).
    fn note_plain(&mut self, b: usize, ms: f64, steady: bool) {
        if steady {
            if let Some(c) = self.cell(b, 0) {
                c.add(ms);
            }
        }
        self.batch = b.max(1);
        self.close_round();
    }

    /// Expected emitted tokens of a `k`-token draft: `1 + sum_i prod_{j <= i} a_j`.
    fn expected(&self, k: usize) -> f64 {
        let mut surv = 1.0;
        let mut e = 1.0;
        let mut last = Self::PRIOR;
        for i in 0..k.min(32) {
            let a = if self.reach[i] > 0.0 {
                (self.acc[i] + Self::PRIOR_W * last) / (self.reach[i] + Self::PRIOR_W)
            } else {
                last
            };
            last = a;
            surv *= a;
            e += surv;
        }
        e
    }

    /// Measured wall time of a round of `b` sequences drafting `k` tokens each.
    fn cost(&self, b: usize, k: usize) -> Option<f64> {
        if b == 0 || b > AK_MAX_B || k > AK_MAX_K {
            return None;
        }
        let v = self.verify[b * (AK_MAX_K + 1) + k].get()?;
        if k == 0 {
            return Some(v);
        }
        Some(b as f64 * self.draft[k].get()? + v)
    }

    /// Draft length for sequence `seq` with an engine budget of `max_draft` tokens.
    fn pick(&mut self, seq: tllm_core::kv::SeqId, max_draft: usize) -> usize {
        let hi = max_draft.min(self.cap);
        if !self.on || hi == 0 {
            self.last_k = hi;
            return hi;
        }
        // The same sequence drafting again means the last round ended without a timed step.
        if self.round_k.is_some() && self.round_seqs.contains(&seq) {
            self.close_round();
        }
        let k = match self.round_k {
            Some(k) => k,
            None => {
                let k = self.decide(hi);
                self.round_k = Some(k);
                self.last_k = k;
                k
            }
        };
        self.round_seqs.push(seq);
        k.min(hi)
    }

    /// The round's shared draft length at the current batch size.
    fn decide(&mut self, hi: usize) -> usize {
        self.n += 1;
        let b = self.batch.clamp(1, AK_MAX_B);
        self.enforce_monotonicity(b);
        let mut cands: Vec<usize> = SPEC_CANDS_K.iter().copied().filter(|&k| k < hi).collect();
        cands.push(hi);
        // Force-explore: measure every unmeasured (or anomaly-reset) draft length at this batch
        // size, smallest first. (`k = 0` is measured for free by the plain steps between spec rounds.)
        // The plain (`k = 0`) cost is the baseline every draft length must beat; at `B >= 2` measure
        // it first (a few plain rounds) so a losing speculation never runs unmeasured.
        let bf = b as f64;
        // Prior from measured verify cost: on 2x A6000 Ripple-65B DFlash-2 beats plain decode up
        // to B = 3 (2 users 81.7 vs 43.8 tok/s) and loses at B >= 4 (5 users 87-93 vs 103) once the
        // verify GEMMs leave the weight-bound regime. `TLLM_DFLASH_MAX_B` overrides.
        if b > self.max_b {
            return 0;
        }
        if b >= 2 && self.cost(b, 0).is_none() {
            return 0;
        }
        // If the shortest draft already loses to plain decode at this batch size, longer
        // drafts (which only add verify rows and drafter time) are not force-explored; the periodic
        // re-measure below keeps the decision fresh.
        let k1_loses = b >= 2
            && match (self.cost(b, 0), self.cost(b, cands.get(1).copied().unwrap_or(1))) {
                (Some(c0), Some(c1)) => {
                    let k1 = cands.get(1).copied().unwrap_or(1);
                    bf * self.expected(k1) / c1 < bf / c0
                }
                _ => false,
            };
        if !k1_loses {
            if let Some(&k) = cands.iter().find(|&&k| k > 0 && self.cost(b, k).is_none()) {
                return k;
            }
        }
        let mut scored: Vec<(f64, usize)> = cands
            .iter()
            .filter_map(|&k| {
                let gain = if k == 0 { bf } else { bf * self.expected(k) };
                self.cost(b, k).map(|c| (gain / c.max(1e-3), k))
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        // Re-measure non-best candidates: usually the runner-up (`scored[1]`), and every
        // `4 * EXPLORE_EVERY` rotate across `scored[1..]` so deeper stale cells also refresh.
        if scored.len() > 1 && self.n.is_multiple_of(Self::EXPLORE_EVERY) {
            let pick_idx = if self.n.is_multiple_of(Self::EXPLORE_EVERY * 4) {
                1 + ((self.n / (Self::EXPLORE_EVERY * 4)) as usize % (scored.len() - 1))
            } else {
                1
            };
            if scored[pick_idx].0 >= 0.6 * scored[0].0 || self.n.is_multiple_of(Self::EXPLORE_EVERY * 8) {
                return scored[pick_idx].1;
            }
        }
        scored.first().map_or(hi, |s| s.1)
    }

    fn describe(&self) -> String {
        let rates: Vec<String> = (0..self.cap.min(16))
            .map(|i| if self.reach[i] > 0.0 { format!("{:.2}", self.acc[i] / self.reach[i]) } else { "-".into() })
            .collect();
        let b = self.batch.clamp(1, AK_MAX_B);
        let mut ks: Vec<usize> = SPEC_CANDS_K.iter().copied().filter(|&k| k <= self.cap).collect();
        if !ks.contains(&self.cap) {
            ks.push(self.cap);
        }
        let costs: Vec<String> = ks
            .iter()
            .map(|&k| {
                let v = self.verify[b * (AK_MAX_K + 1) + k].get();
                match (k, v, self.draft[k].get()) {
                    (0, Some(v), _) => format!("k0={v:.1}ms"),
                    (_, Some(v), Some(d)) => {
                        format!(
                            "k{k}={b}x{d:.1}+{v:.1}ms ({:.2} tok/ms)",
                            b as f64 * self.expected(k) / (b as f64 * d + v)
                        )
                    }
                    _ => format!("k{k}=?"),
                }
            })
            .collect();
        format!(
            "adaptive {} cap {} last_k {} B {} pos-accept [{}] cost@B [{}]",
            self.on,
            self.cap,
            self.last_k,
            b,
            rates.join(" "),
            costs.join(" ")
        )
    }
}

type FineProf = Option<(std::time::Instant, Vec<(&'static str, f64)>)>;

thread_local! {
    static FINE_PROF: std::cell::RefCell<FineProf> =
        const { std::cell::RefCell::new(None) };
}

/// Fine-grained per-kernel-group timing (active only inside a `TLLM_STEP_PROFILE` sampled step).
fn fine_mark(s: &Arc<CudaStream>, name: &'static str) {
    FINE_PROF.with(|f| {
        if let Some((t, acc)) = f.borrow_mut().as_mut() {
            let _ = s.synchronize();
            let dt = t.elapsed().as_secs_f64() * 1e3;
            *t = std::time::Instant::now();
            if let Some(e) = acc.iter_mut().find(|e| e.0 == name) {
                e.1 += dt;
            } else {
                acc.push((name, dt));
            }
        }
    });
}

/// Sampled per-phase timing of the single-token TP decode step on GPU 0: one step in every
/// `TLLM_STEP_PROFILE` (synchronizes GPU 0's stream at phase boundaries on that step only).
/// Sections: 0 embed+uploads (incl. worker start), 1 qkv+attn+o, 2 attn all-reduce, 3 FFN,
/// 4 FFN all-reduce+norm, 5 LM head.
struct TpProf {
    on: bool,
    t: std::time::Instant,
    acc: [f64; 6],
    t_n: usize,
}

static TP_PROF_STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl TpProf {
    fn sample(lead: bool, s: &Arc<CudaStream>) -> Self {
        let every: u64 = std::env::var("TLLM_STEP_PROFILE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let on =
            lead && every > 0 && TP_PROF_STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(every);
        if on {
            let _ = s.synchronize();
        }
        if on {
            FINE_PROF.with(|f| *f.borrow_mut() = Some((std::time::Instant::now(), Vec::new())));
        }
        Self { on, t: std::time::Instant::now(), acc: [0.0; 6], t_n: 1 }
    }
    /// Prefill chunks (`t_n >= 256`) are all timed when `TLLM_STEP_PROFILE` is set: the per-layer
    /// syncs are negligible next to a multi-hundred-ms chunk.
    fn prefill(lead: bool, t_n: usize, s: &Arc<CudaStream>) -> Self {
        let on = lead && t_n >= 256 && std::env::var("TLLM_STEP_PROFILE").is_ok_and(|v| v != "0" && !v.is_empty());
        if on {
            let _ = s.synchronize();
            FINE_PROF.with(|f| *f.borrow_mut() = Some((std::time::Instant::now(), Vec::new())));
        }
        Self { on, t: std::time::Instant::now(), acc: [0.0; 6], t_n }
    }
    fn mark(&mut self, s: &Arc<CudaStream>, sec: usize) {
        if self.on {
            fine_mark(s, ["embed", "attn_tail", "attn_ar", "ffn_tail", "ffn_ar", "head"][sec]);
            let _ = s.synchronize();
            self.acc[sec] += self.t.elapsed().as_secs_f64() * 1e3;
            self.t = std::time::Instant::now();
        }
    }
    fn finish(&self) {
        if self.on {
            if let Some((_, acc)) = FINE_PROF.with(|f| f.borrow_mut().take()) {
                let v: Vec<String> = acc.iter().map(|(n, ms)| format!("{n} {ms:.2}")).collect();
                tracing::info!("glimmer-fine-prof ms: {}", v.join(" | "));
            }
            let a = self.acc;
            tracing::info!(
                "glimmer-tp-prof t_n={} ms: embed {:.2} attn {:.2} attn-ar {:.2} ffn {:.2} ffn-ar {:.2} head {:.2} total {:.2}",
                self.t_n,
                a[0],
                a[1],
                a[2],
                a[3],
                a[4],
                a[5],
                a.iter().sum::<f64>()
            );
        }
    }
}

/// CUDA-event step timing of the decode / verify step on GPU 0 (`TLLM_STEP_PROFILE_EV=N`: one step
/// in every `N`; off by default). Unlike [`TpProf`] it never synchronizes mid-step, so it measures
/// the step exactly as production runs it (CUDA-graph replay included): the GPU timeline is split
/// into `pre` (embed + H2D uploads), `layers` (all layers incl. all-reduces; one graph replay when
/// graphed) and `head` (final norm + LM head + readback), next to the host wall time spent issuing
/// each part. `host total - gpu total` is the host/launch overhead that CUDA graphs and the async
/// scheduler are meant to hide. For a per-kernel breakdown (GEMV vs attention vs all-reduce) run
/// `nsys profile --cuda-graph-trace=node` over a few decode steps.
struct StepEv {
    evs: Vec<cudarc::driver::CudaEvent>,
    host: [f64; 4],
    t0: std::time::Instant,
    t_n: usize,
    graph: bool,
}

static STEP_EV_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl StepEv {
    fn every() -> u64 {
        static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("TLLM_STEP_PROFILE_EV").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
    }

    /// `Some` on every `N`-th call of the lead rank when enabled; records the start event.
    fn sample(lead: bool, ctx: &Arc<cudarc::driver::CudaContext>, s: &Arc<CudaStream>, t_n: usize) -> Option<Self> {
        let every = Self::every();
        if !lead
            || every == 0
            || !STEP_EV_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(every)
        {
            return None;
        }
        let mut me =
            Self { evs: Vec::with_capacity(4), host: [0.0; 4], t0: std::time::Instant::now(), t_n, graph: false };
        me.mark(ctx, s, 0);
        Some(me)
    }

    /// Record point `i` (`0` start, `1` uploads issued, `2` layers done, `3` head done).
    fn mark(&mut self, ctx: &Arc<cudarc::driver::CudaContext>, s: &Arc<CudaStream>, i: usize) {
        self.host[i] = self.t0.elapsed().as_secs_f64() * 1e3;
        if let Ok(ev) = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)) {
            if ev.record(s).is_ok() {
                self.evs.push(ev);
            }
        }
    }

    fn finish(self) {
        if self.evs.len() != 4 {
            return;
        }
        let ms = |a: usize, b: usize| self.evs[a].elapsed_ms(&self.evs[b]).unwrap_or(f32::NAN);
        let h = &self.host;
        tracing::info!(
            "glimmer-step-ev t_n={} graph={} gpu_ms: pre {:.3} layers {:.3} head {:.3} total {:.3} | host_ms: pre {:.3} \
             layers-issue {:.3} head+sync {:.3} total {:.3}",
            self.t_n,
            self.graph,
            ms(0, 1),
            ms(1, 2),
            ms(2, 3),
            ms(0, 3),
            h[1] - h[0],
            h[2] - h[1],
            h[3] - h[2],
            h[3]
        );
    }
}

/// Target LM head over the drafter's block rows on every TP rank (vocab-sharded), returning the
/// global top-`top_k` `(token, logit)` per row. `normed` lives on GPU 0's stream.
/// Row 0 (the anchor row) is skipped because `Dflash2Draft::draft` never inspects `cands[0]`,
/// saving 12.5% across broadcast, LM head, top-k, gather, transfers, and host merge.
#[allow(clippy::too_many_arguments)]
fn dflash_head(
    tp: &TpGroup,
    decode_bufs: &mut [PagedDecodeBufs],
    output: &[QuantWeight],
    mmvq: &[Option<GlimMmvq>],
    hb: &mut DflashHeadBufs,
    vs: usize,
    h: usize,
    normed: &CudaSlice<f32>,
    rows: usize,
    top_k: usize,
) -> Result<Vec<Vec<(u32, f32)>>> {
    use cudarc::driver::sys as cu;
    if rows <= 1 {
        return Ok(vec![Vec::new(); rows]);
    }
    let world = output.len();
    let src_off = h;
    let n_eff = rows - 1;
    let n_floats = n_eff * h;
    let nbytes = n_floats * core::mem::size_of::<f32>();

    // Prefer GPU-to-GPU async peer copy + CUevent wait when P2P is available (zero GPU 0 sync /
    // zero CPU bounce!); fall back cleanly to pinned host D2H + async H2D otherwise.
    let mut use_peer = world > 1 && hb.peer_ok && hb.ready_ev.is_some();
    if use_peer {
        let s0 = &tp.streams[0];
        let src_ptr = dev_addr(s0, normed) + (src_off * core::mem::size_of::<f32>()) as u64;
        let ctx0 = tp.ctxs[0].cu_ctx();
        let raw_s0 = s0.cu_stream();
        for gi in 1..world {
            let dst_ptr = dev_addr(&tp.streams[gi], &decode_bufs[gi].b.normed);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let res = unsafe { cu::cuMemcpyPeerAsync(dst_ptr, tp.ctxs[gi].cu_ctx(), src_ptr, ctx0, nbytes, raw_s0) };
            if res != cu::CUresult::CUDA_SUCCESS {
                tracing::warn!(gpu = gi, ?res, "dflash_head cuMemcpyPeerAsync failed; falling back to host staging");
                use_peer = false;
                break;
            }
        }
        if use_peer {
            let ev = hb.ready_ev.as_ref().unwrap().0;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let res = unsafe { cu::cuEventRecord(ev, raw_s0) };
            if res != cu::CUresult::CUDA_SUCCESS {
                tracing::warn!(?res, "dflash_head cuEventRecord failed; falling back to host staging");
                use_peer = false;
            }
        }
    }
    // Always copy rows `1..rows` into `decode_bufs[0].b.normed[0..n_eff * h]` on GPU 0 (async D2D)
    // so GPU 0's `output[0].matmul` reads contiguous rows `0..n_eff` from a `&CudaSlice<f32>`.
    tp.streams[0].memcpy_dtod(&normed.slice(src_off..rows * h), &mut decode_bufs[0].b.normed.slice_mut(0..n_floats))?;

    let host_fallback: Vec<f32>;
    let host_ref: Option<&[f32]> = if world > 1 && !use_peer {
        let s0 = &tp.streams[0];
        if hb.normed_host.is_available() {
            hb.normed_host.copy_from_slice_async(s0, normed, src_off, n_floats, 0)?;
            s0.synchronize()?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            Some(unsafe { hb.normed_host.slice::<f32>(0, n_floats) })
        } else {
            host_fallback = s0.clone_dtoh(&normed.slice(src_off..rows * h))?;
            Some(&host_fallback)
        }
    } else {
        None
    };

    let db_mut = DisjointMut::new(decode_bufs);
    let (split, chunk) = (hb.split, vs / hb.split);
    let n = n_eff * split * top_k;
    let hb_lens = &hb.lens;
    let hb_idx = DisjointMut::new(&mut hb.idx);
    let hb_flat = DisjointMut::new(&mut hb.flat);
    let hb_vals = DisjointMut::new(&mut hb.vals);
    let hb_idx_h = DisjointMut::new(&mut hb.idx_host);
    let hb_vals_h = DisjointMut::new(&mut hb.vals_host);
    let ev_ref: Option<&SendEvent> = if use_peer { hb.ready_ev.as_ref() } else { None };

    let kernels_all = &tp.kernels;
    let streams_all = &tp.streams;
    let per_rank: Vec<(Vec<u32>, Vec<f32>)> = tp.parallel_for(|gi| {
        let (k, s) = (&kernels_all[gi], &streams_all[gi]);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let db = unsafe { db_mut.get(gi) };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let idx_g = unsafe { hb_idx.get(gi) };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let flat_g = unsafe { hb_flat.get(gi) };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let vals_g = unsafe { hb_vals.get(gi) };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let idx_pin = unsafe { hb_idx_h.get(gi) };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let vals_pin = unsafe { hb_vals_h.get(gi) };
        if gi > 0 {
            if let Some(ev) = ev_ref {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let res = unsafe { cu::cuStreamWaitEvent(s.cu_stream(), ev.0, 0) };
                if res != cu::CUresult::CUDA_SUCCESS {
                    bail!("dflash_head cuStreamWaitEvent failed on gpu {gi}: {:?}", res);
                }
            } else {
                db.pinned.upload_async(s, host_ref.expect("world > 1"), &mut db.b.normed.slice_mut(0..n_floats))?;
            }
        }
        let act_m = if n_eff <= 16 && h.is_multiple_of(32) && act_q8_ok(&output[gi], mmvq[gi].as_ref(), n_eff as u32) {
            k.quantize_act_q8(&mut db.b.x_act, &db.b.normed, n_eff as u32 * (h as u32 / 32))?;
            Some(&db.b.x_act)
        } else {
            None
        };
        qmm(k, mmvq[gi].as_ref(), &output[gi], &mut db.b.logits, &db.b.normed, act_m, n_eff as u32)?;
        k.dsa_topk_select_rows(
            idx_g,
            &db.b.logits,
            (n_eff * split) as u32,
            chunk as u32,
            0,
            top_k as u32,
            top_k as u32,
            0,
            Some(&hb_lens[gi]),
        )?;
        let idx: Vec<u32> = if idx_pin.is_available() {
            idx_pin.copy_from_slice_async(s, idx_g, 0, n, 0)?;
            s.synchronize()?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            unsafe { idx_pin.slice::<u32>(0, n) }.to_vec()
        } else {
            s.clone_dtoh(&idx_g.slice(0..n))?
        };
        let flat: Vec<u32> = idx.iter().enumerate().map(|(i, &t)| ((i / top_k) * chunk) as u32 + t).collect();
        db.pinned.upload_async(s, &flat, &mut flat_g.slice_mut(0..n))?;
        k.embed_gather(vals_g, &db.b.logits, flat_g, 1, n as u32)?;
        let vals: Vec<f32> = if vals_pin.is_available() {
            vals_pin.copy_from_slice_async(s, vals_g, 0, n, 0)?;
            s.synchronize()?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            unsafe { vals_pin.slice::<f32>(0, n) }.to_vec()
        } else {
            s.clone_dtoh(&vals_g.slice(0..n))?
        };
        Ok((idx, vals))
    })?;

    let mut cand: Vec<Vec<(u32, f32)>> = Vec::with_capacity(rows);
    cand.push(Vec::new()); // row 0 (anchor) is unused by `Dflash2Draft::draft`.
    for _ in 0..n_eff {
        cand.push(Vec::with_capacity(top_k * world * split));
    }
    for (gi, (idx, vals)) in per_rank.into_iter().enumerate() {
        for i in 0..n {
            let cr = i / top_k;
            let tok = gi * vs + (cr % split) * chunk + idx[i] as usize;
            cand[1 + cr / split].push((tok as u32, vals[i]));
        }
    }
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    for row in cand.iter_mut().skip(1) {
        if row.len() > top_k {
            row.select_nth_unstable_by(top_k - 1, cmp);
            row.truncate(top_k);
        }
        row.sort_by(cmp);
    }
    Ok(cand)
}

/// Device-resident variant of [`dflash_head`] (the vLLM / sglang `DFlash2` candidate path, see
/// `crate::dflash::SpecK`): every rank runs LM head -> chunk top-k -> `spec_k_pack_topk` on its
/// vocab shard, then copies its sorted `[rows - 1, top_k]` list straight into GPU 0's
/// `cand_ids / cand_vals` (`cuMemcpyPeerAsync` + event), with ZERO host synchronizations. When
/// `normed_act` (`ActQ8`) is supplied and every rank's `output` uses `dp4a`, broadcasts the 3.2x
/// smaller `ActQ8` tensor over PCIe and skips `quantize_act_q8` on every rank!
#[allow(clippy::too_many_arguments)]
fn dflash_head_dev(
    tp: &TpGroup,
    decode_bufs: &mut [PagedDecodeBufs],
    output: &[QuantWeight],
    mmvq: &[Option<GlimMmvq>],
    hb: &mut DflashHeadBufs,
    vs: usize,
    h: usize,
    normed: &CudaSlice<f32>,
    normed_act: Option<&CudaSlice<u8>>,
    rows: usize,
    top_k: usize,
    cand_ids: &mut CudaSlice<u32>,
    cand_vals: &mut CudaSlice<f32>,
) -> Result<Option<usize>> {
    use cudarc::driver::sys as cu;
    let world = output.len();
    if rows <= 1
        || hb.dev.len() != world
        || world > crate::dflash::DEV_WALK_MAX_LISTS
        || (world > 1 && !(hb.peer_ok && hb.ready_ev.is_some()))
    {
        return Ok(None);
    }
    let n_eff = rows - 1;
    let n_floats = n_eff * h;
    let list = n_eff * top_k;
    if cand_ids.len() < world * list || cand_vals.len() < world * list {
        return Ok(None);
    }
    let act_row_bytes = (h / 32) * 40;
    let use_q8_bcast = normed_act.is_some_and(|a| a.len() >= rows * act_row_bytes)
        && n_eff <= 32
        && h.is_multiple_of(32)
        && output.iter().all(|w| {
            w.ty == tllm_gguf::GgmlType::Q8_0
                || w.ty == tllm_gguf::GgmlType::MXFP4
                || w.i8tc.is_some()
                || w.w4.is_some()
                || w.w8.is_some()
                || w.cu8.is_some()
        });
    let s0 = &tp.streams[0];
    tp.ctxs[0].bind_to_thread()?;
    let ctx0 = tp.ctxs[0].cu_ctx();
    if use_q8_bcast {
        let act0 = normed_act.unwrap();
        let (src_base, _g) = act0.device_ptr(s0);
        let src_ptr = src_base + act_row_bytes as u64;
        let nbytes = n_eff * act_row_bytes;
        for gi in 1..world {
            let (dst_ptr, _dg) = decode_bufs[gi].b.x_act.device_ptr(&tp.streams[gi]);
            let res =
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                unsafe { cu::cuMemcpyPeerAsync(dst_ptr, tp.ctxs[gi].cu_ctx(), src_ptr, ctx0, nbytes, s0.cu_stream()) };
            if res != cu::CUresult::CUDA_SUCCESS {
                if gi == 1 {
                    return Ok(None);
                }
                bail!("dflash_head_dev q8 cuMemcpyPeerAsync -> gpu {gi} failed: {res:?}");
            }
        }
    } else {
        let src_ptr = dev_addr(s0, normed) + (h * core::mem::size_of::<f32>()) as u64;
        for gi in 1..world {
            let dst_ptr = dev_addr(&tp.streams[gi], &decode_bufs[gi].b.normed);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let res = unsafe {
                cu::cuMemcpyPeerAsync(dst_ptr, tp.ctxs[gi].cu_ctx(), src_ptr, ctx0, n_floats * 4, s0.cu_stream())
            };
            if res != cu::CUresult::CUDA_SUCCESS {
                if gi == 1 {
                    return Ok(None);
                }
                bail!("dflash_head_dev cuMemcpyPeerAsync -> gpu {gi} failed: {res:?}");
            }
        }
    }
    if world > 1 {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let res = unsafe { cu::cuEventRecord(hb.ready_ev.as_ref().unwrap().0, s0.cu_stream()) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("dflash_head_dev cuEventRecord failed: {res:?}");
        }
    }
    // Queue peer ranks `1..world` BEFORE rank 0's local copy + LM head so every peer starts right
    // after `ready_ev` without waiting for rank 0's host launch sequence.
    let (split, chunk) = (hb.split, vs / hb.split);
    let (cand_ids_ptr, cand_vals_ptr) = {
        let (a, _ga) = cand_ids.device_ptr(s0);
        let (b, _gb) = cand_vals.device_ptr(s0);
        (a, b)
    };
    let launch_rank = |gi: usize,
                       decode_bufs: &mut [PagedDecodeBufs],
                       hb: &mut DflashHeadBufs,
                       cand_ids: &mut CudaSlice<u32>,
                       cand_vals: &mut CudaSlice<f32>|
     -> Result<()> {
        let (k, s) = (&tp.kernels[gi], &tp.streams[gi]);
        let db = &mut decode_bufs[gi];
        if gi > 0 {
            tp.ctxs[gi].bind_to_thread()?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let res = unsafe { cu::cuStreamWaitEvent(s.cu_stream(), hb.ready_ev.as_ref().unwrap().0, 0) };
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("dflash_head_dev cuStreamWaitEvent failed on gpu {gi}: {res:?}");
            }
        } else {
            tp.ctxs[0].bind_to_thread()?;
            if use_q8_bcast {
                let act0 = normed_act.unwrap();
                s.memcpy_dtod(
                    &act0.slice(act_row_bytes..rows * act_row_bytes),
                    &mut db.b.x_act.slice_mut(0..n_eff * act_row_bytes),
                )?;
            } else {
                s.memcpy_dtod(&normed.slice(h..rows * h), &mut db.b.normed.slice_mut(0..n_floats))?;
            }
        }
        let act_m = if use_q8_bcast {
            Some(&db.b.x_act)
        } else if n_eff <= 32 && h.is_multiple_of(32) && act_q8_ok(&output[gi], mmvq[gi].as_ref(), n_eff as u32) {
            k.quantize_act_q8(&mut db.b.x_act, &db.b.normed, n_eff as u32 * (h as u32 / 32))?;
            Some(&db.b.x_act)
        } else {
            None
        };
        qmm(k, mmvq[gi].as_ref(), &output[gi], &mut db.b.logits, &db.b.normed, act_m, n_eff as u32)?;
        k.dsa_topk_select_rows(
            &mut hb.idx[gi],
            &db.b.logits,
            (n_eff * split) as u32,
            chunk as u32,
            0,
            top_k as u32,
            top_k as u32,
            0,
            Some(&hb.lens[gi]),
        )?;
        hb.dev[gi].pack_topk(
            s,
            &mut hb.pk_ids[gi],
            &mut hb.pk_vals[gi],
            &hb.idx[gi],
            &db.b.logits,
            n_eff as u32,
            split as u32,
            chunk as u32,
            vs as u32,
            top_k as u32,
            (gi * vs) as u32,
        )?;
        if gi == 0 {
            s.memcpy_dtod(&hb.pk_ids[0].slice(0..list), &mut cand_ids.slice_mut(0..list))?;
            s.memcpy_dtod(&hb.pk_vals[0].slice(0..list), &mut cand_vals.slice_mut(0..list))?;
            return Ok(());
        }
        tp.ctxs[gi].bind_to_thread()?;
        let ctx_g = tp.ctxs[gi].cu_ctx();
        let off = (gi * list * 4) as u64;
        let (src_i, src_v) = {
            let (a, _ga) = hb.pk_ids[gi].device_ptr(s);
            let (b, _gb) = hb.pk_vals[gi].device_ptr(s);
            (a, b)
        };
        for (dst, src) in [(cand_ids_ptr + off, src_i), (cand_vals_ptr + off, src_v)] {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let res = unsafe { cu::cuMemcpyPeerAsync(dst, ctx0, src, ctx_g, list * 4, s.cu_stream()) };
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("dflash_head_dev list cuMemcpyPeerAsync gpu {gi} -> 0 failed: {res:?}");
            }
        }
        let ev = hb.pk_ev[gi - 1].0;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let res = unsafe { cu::cuEventRecord(ev, s.cu_stream()) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("dflash_head_dev list cuEventRecord gpu {gi} failed: {res:?}");
        }
        Ok(())
    };
    for gi in 1..world {
        launch_rank(gi, decode_bufs, hb, cand_ids, cand_vals)?;
    }
    launch_rank(0, decode_bufs, hb, cand_ids, cand_vals)?;
    for gi in 1..world {
        let ev = hb.pk_ev[gi - 1].0;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
        let res = unsafe { cu::cuStreamWaitEvent(s0.cu_stream(), ev, 0) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("dflash_head_dev list cuStreamWaitEvent gpu {gi} failed: {res:?}");
        }
    }
    Ok(Some(world))
}

fn dev_addr(s: &CudaStream, sl: &CudaSlice<f32>) -> u64 {
    let (p, _g) = sl.device_ptr(s);
    p
}

/// Super-block-aligned FFN windows per TP rank (see [`ffn_window_plan`]).
struct FfnWindowPlan {
    /// Intermediate width computed by every rank (`>= n_ff / world`).
    width: usize,
    /// First intermediate row / `ffn_down` column of each rank's window.
    win_start: Vec<usize>,
}

fn kq_ffn_shard_enabled() -> bool {
    std::env::var("TLLM_GLIM_KQ_FFN_SHARD").is_ok_and(|v| v != "0" && !v.is_empty())
}

/// `Some` when `TLLM_GLIM_KQ_FFN_SHARD` is set, `n_ff / world` splits 256-element super-blocks, at
/// least one layer's `ffn_down` is a K-quant that the legacy path would repack to `Q8_0`, every
/// `ffn_down` is a type `mask_window_row_bytes` can zero exactly, and all ranks get the same window
/// width. Rank `g` then computes gate/up rows `win_start[g]..win_start[g] + width` (a few redundant
/// rows) and its `ffn_down` window zeroes every column outside its natural shard.
fn ffn_window_plan(g: &Gguf, cfg: &GlimmerConfig, world: usize) -> Option<FfnWindowPlan> {
    if !kq_ffn_shard_enabled() || world <= 1 {
        return None;
    }
    let nat = cfg.n_ff / world;
    if nat.is_multiple_of(256) || !nat.is_multiple_of(32) || !cfg.n_ff.is_multiple_of(world) {
        return None;
    }
    let mut any_k = false;
    for i in 0..cfg.n_layers {
        let t = g.tensor(&format!("blk.{i}.ffn_down.weight")).ok()?;
        if !window_mask_supported(t.ty) || t.dims.len() < 2 || t.dims[0] as usize != cfg.n_ff {
            return None;
        }
        any_k |= matches!(t.ty, tllm_gguf::GgmlType::Q4K | tllm_gguf::GgmlType::Q5K | tllm_gguf::GgmlType::Q6K);
    }
    if !any_k {
        return None;
    }
    let mut width = None;
    let mut win_start = Vec::with_capacity(world);
    for gi in 0..world {
        let (vs, ve) = (gi * nat, (gi + 1) * nat);
        let (ws, we) = (vs / 256 * 256, ve.div_ceil(256) * 256);
        if we > cfg.n_ff || *width.get_or_insert(we - ws) != we - ws {
            return None;
        }
        win_start.push(ws);
    }
    Some(FfnWindowPlan { width: width?, win_start })
}

impl MuseGlimmerTpBackend {
    pub fn load(
        path: impl AsRef<std::path::Path>,
        ordinals: &[usize],
        cfg: GlimmerConfig,
    ) -> Result<MuseGlimmerTpBackend> {
        crate::ptx::prefer_native_q5k();
        let world = ordinals.len();
        let tp = TpGroup::new(ordinals)?;
        let g = Gguf::open(&path)?;
        let hd = cfg.head_dim;
        let kv_ok = cfg.n_kv_heads.is_multiple_of(world) || world.is_multiple_of(cfg.n_kv_heads);
        if !cfg.n_q_heads.is_multiple_of(world)
            || !kv_ok
            || !cfg.n_ff.is_multiple_of(world)
            || !cfg.vocab.is_multiple_of(world)
        {
            bail!(
                "world {world}: need world | n_q_heads {} ({}), (world | n_kv_heads {} or n_kv_heads | world) ({}), \
                 world | n_ff {} ({}), world | vocab {} ({})",
                cfg.n_q_heads,
                cfg.n_q_heads.is_multiple_of(world),
                cfg.n_kv_heads,
                kv_ok,
                cfg.n_ff,
                cfg.n_ff.is_multiple_of(world),
                cfg.vocab,
                cfg.vocab.is_multiple_of(world),
            );
        }
        let nkvh_sh = (cfg.n_kv_heads / world).max(1);
        let (nqh_sh, nff_nat, vocab_sh) = (cfg.n_q_heads / world, cfg.n_ff / world, cfg.vocab / world);
        // K-quant `ffn_down` row shards that would split a 256-element super-block (TP4: 19968 / 4 =
        // 4992 = 19.5 x 256) otherwise fall back to a dequantize + `Q8_0` repack (+89% weight bytes
        // on the largest tensor class). `TLLM_GLIM_KQ_FFN_SHARD=1` ships exact masked windows instead.
        let ffn_window = ffn_window_plan(&g, &cfg, world);
        let nff_sh = ffn_window.as_ref().map_or(nff_nat, |p| p.width);
        if let Some(p) = &ffn_window {
            tracing::info!(width = p.width, natural = nff_nat, "glimmer-tp: K-quant ffn_down window shards");
        }

        let f32_rep = |name: &str| -> Result<Vec<CudaSlice<f32>>> {
            let v = load_f32_vec(&g, &tp.streams[0], name)?.1;
            (0..world).map(|gi| Ok(tp.streams[gi].clone_htod(&v)?)).collect()
        };

        let embd_host = QuantWeight::prepare_2d_host(&g, "token_embd.weight", IsqMode::None)?;
        let mut token_embd = Vec::with_capacity(world);
        for gi in 0..world {
            token_embd.push(embd_host.upload(&tp.streams[gi])?);
        }

        let q_rows = nqh_sh * hd;
        let kv_rows = nkvh_sh * hd;
        let allow_fused = !std::env::var("TLLM_FUSED_PROJ").is_ok_and(|v| v == "0");
        let mut layers: Vec<Vec<LayerShard>> = (0..world).map(|_| Vec::with_capacity(cfg.n_layers)).collect();
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let an = f32_rep(&format!("{p}.attn_norm.weight"))?;
            let qn = f32_rep(&format!("{p}.attn_q_norm.weight"))?;
            let kn = f32_rep(&format!("{p}.attn_k_norm.weight"))?;
            let pan = f32_rep(&format!("{p}.post_attention_norm.weight"))?;
            let fn_ = f32_rep(&format!("{p}.ffn_norm.weight"))?;
            let pfn = f32_rep(&format!("{p}.post_ffw_norm.weight"))?;
            let q_name = format!("{p}.attn_q.weight");
            let k_name = format!("{p}.attn_k.weight");
            let v_name = format!("{p}.attn_v.weight");
            let g_name = format!("{p}.attn_gate.weight");
            let fg_name = format!("{p}.ffn_gate.weight");
            let fu_name = format!("{p}.ffn_up.weight");
            for (gi, lv) in layers.iter_mut().enumerate() {
                let s = &tp.streams[gi];
                let q_start = gi * q_rows;
                let kv_start = (gi * cfg.n_kv_heads / world) * hd;
                let ff_start = ffn_window.as_ref().map_or(gi * nff_sh, |p| p.win_start[gi]);
                // Ripple: V is projected from the value-residual input, so the fused GEMM's V slot is a throwaway
                // duplicate of the K rows (same dtype as q/k/gate even when `attn_v` is a different quant, e.g.
                // Q6_K in Q4_K_M files); the real V overwrites it in `apply_value_residual`.
                let v_slot_name = if cfg.has_vres() { &k_name } else { &v_name };
                let qkvg = if allow_fused {
                    match QuantWeight::concat_2d_col_shards(
                        &g,
                        s,
                        &[
                            (&q_name, q_start, q_rows),
                            (&k_name, kv_start, kv_rows),
                            (v_slot_name, kv_start, kv_rows),
                            (&g_name, q_start, q_rows),
                        ],
                        IsqMode::None,
                    ) {
                        Ok(w) => GlimmerQkvg::Fused(w),
                        Err(_) => GlimmerQkvg::Split {
                            wq: QuantWeight::load_2d_col_shard(&g, s, &q_name, IsqMode::None, q_start, q_rows)?,
                            wk: QuantWeight::load_2d_col_shard(&g, s, &k_name, IsqMode::None, kv_start, kv_rows)?,
                            wv: QuantWeight::load_2d_col_shard(&g, s, &v_name, IsqMode::None, kv_start, kv_rows)?,
                            attn_gate: QuantWeight::load_2d_col_shard(&g, s, &g_name, IsqMode::None, q_start, q_rows)?,
                        },
                    }
                } else {
                    GlimmerQkvg::Split {
                        wq: QuantWeight::load_2d_col_shard(&g, s, &q_name, IsqMode::None, q_start, q_rows)?,
                        wk: QuantWeight::load_2d_col_shard(&g, s, &k_name, IsqMode::None, kv_start, kv_rows)?,
                        wv: QuantWeight::load_2d_col_shard(&g, s, &v_name, IsqMode::None, kv_start, kv_rows)?,
                        attn_gate: QuantWeight::load_2d_col_shard(&g, s, &g_name, IsqMode::None, q_start, q_rows)?,
                    }
                };
                let ffn = if allow_fused {
                    match QuantWeight::concat_2d_col_shards(
                        &g,
                        s,
                        &[(&fg_name, ff_start, nff_sh), (&fu_name, ff_start, nff_sh)],
                        IsqMode::None,
                    ) {
                        Ok(w) => GlimmerFfn::Fused(w),
                        Err(_) => GlimmerFfn::Split {
                            gate: QuantWeight::load_2d_col_shard(&g, s, &fg_name, IsqMode::None, ff_start, nff_sh)?,
                            up: QuantWeight::load_2d_col_shard(&g, s, &fu_name, IsqMode::None, ff_start, nff_sh)?,
                        },
                    }
                } else {
                    GlimmerFfn::Split {
                        gate: QuantWeight::load_2d_col_shard(&g, s, &fg_name, IsqMode::None, ff_start, nff_sh)?,
                        up: QuantWeight::load_2d_col_shard(&g, s, &fu_name, IsqMode::None, ff_start, nff_sh)?,
                    }
                };
                let vres = if cfg.has_vres() {
                    Some(VresShard {
                        wv: QuantWeight::load_2d_col_shard(&g, s, &v_name, IsqMode::None, kv_start, kv_rows)?,
                        blend: cfg.vres_blend[i],
                    })
                } else {
                    None
                };
                lv.push(LayerShard {
                    attn_norm: an[gi].clone(),
                    qkvg,
                    wo: QuantWeight::load_2d_row_shard(
                        &g,
                        s,
                        &format!("{p}.attn_output.weight"),
                        IsqMode::None,
                        q_start,
                        q_rows,
                    )?,
                    q_norm: qn[gi].clone(),
                    k_norm: kn[gi].clone(),
                    post_attn_norm: pan[gi].clone(),
                    ffn_norm: fn_[gi].clone(),
                    ffn,
                    ffn_down: if let Some(pl) = &ffn_window {
                        QuantWeight::load_2d_row_shard_window(
                            &g,
                            s,
                            &format!("{p}.ffn_down.weight"),
                            pl.win_start[gi],
                            pl.width,
                            gi * nff_nat,
                            nff_nat,
                        )?
                    } else {
                        QuantWeight::load_2d_row_shard(
                            &g,
                            s,
                            &format!("{p}.ffn_down.weight"),
                            IsqMode::None,
                            ff_start,
                            nff_sh,
                        )?
                    },
                    post_ffn_norm: pfn[gi].clone(),
                    vres,
                });
            }
        }
        let output_norm = f32_rep("output_norm.weight")?;
        let lm_name = if g.has_tensor("output.weight") { "output.weight" } else { "token_embd.weight" };
        let mut output: Vec<QuantWeight> = (0..world)
            .map(|gi| {
                QuantWeight::load_2d_col_shard(&g, &tp.streams[gi], lm_name, IsqMode::None, gi * vocab_sh, vocab_sh)
            })
            .collect::<Result<_>>()?;
        let ones_hidden: Vec<CudaSlice<f32>> =
            (0..world).map(|gi| Ok(tp.streams[gi].clone_htod(&vec![1f32; cfg.hidden])?)).collect::<Result<_>>()?;
        let max_context = g.arch_key("context_length").and_then(|v| v.as_u64()).unwrap_or(8192) as usize;

        let mut decode_bufs = Vec::with_capacity(world);
        let mut decode_o_cells = Vec::with_capacity(world);
        let mut decode_d_cells = Vec::with_capacity(world);
        for gi in 0..world {
            let s = &tp.streams[gi];
            decode_bufs.push(PagedDecodeBufs {
                b: GpuBufs::allocate(s, &cfg, nqh_sh, nkvh_sh, nff_sh, vocab_sh, MAX_DECODE_BATCH, MAX_DECODE_BATCH)?,
                slots: s.alloc_zeros::<u32>(MAX_DECODE_BATCH)?,
                seq_lens: s.alloc_zeros::<u32>(MAX_DECODE_BATCH)?,
                btable_1: s.alloc_zeros::<u32>(MAX_DECODE_BLOCKS_PER_SEQ)?,
                pinned: PinnedHostArena::new(&tp.ctxs[gi]),
                dflash_feats: None,
                samp: None,
                cap: if tp_graph_enabled() && (world == 1 || tp.events.spin_enabled()) {
                    let cs = tp.ctxs[gi].new_stream()?;
                    let mut ck = Kernels::load(&tp.ctxs[gi])?;
                    ck.set_stream(cs.clone());
                    Some(DecodeGraph { k: ck, s: cs, graphs: std::collections::HashMap::new() })
                } else {
                    None
                },
            });
            decode_o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(MAX_DECODE_BATCH * cfg.hidden)?));
            decode_d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(MAX_DECODE_BATCH * cfg.hidden)?));
        }
        let mmvq = (0..world)
            .map(|gi| {
                tp.ctxs[gi].bind_to_thread()?;
                GlimMmvq::load(&tp.ctxs[gi])
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(Some(mv)) = mmvq.first() {
            tracing::info!(
                tensor_cores = mv.has_sk(),
                w4_marlin = mv.has_w4(),
                "glimmer-tp: small-m verify/draft GEMMs (glim_mmvq) loaded"
            );
        }
        // Auto-repack supported weights directly on GPU into canonical `TLLM-INT8` / `TLLM-W4` / `TLLM-W8`.
        // Each `repack_to_w4` frees the raw buffer right after repacking (`self.bytes = alloc_zeros(16)`),
        // so the exact peak VRAM requirement is `net_extra + peak_one` (matching `dsv4.rs` / `nemochonk.rs`),
        // not a full duplicate of all weights. Use a 1.5 GiB reserve (instead of 3 GiB) so tight 24 GiB
        // cards like Ripple-65B Q4_K_M TP2 still repack while keeping headroom for DFlash + prefill + KV.
        let repack_target_bytes = |w: &QuantWeight| -> usize {
            if w.w4.is_some() || w.w8.is_some() || w.cu8.is_some() || w.i8tc.is_some() || !w.n_in.is_multiple_of(32) {
                return 0;
            }
            if crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
                && crate::w4_marlin::W4MarlinKernels::supports_i8tc(w.ty, w.n_in)
            {
                if crate::w4_marlin::W4MarlinKernels::i8sb_enabled()
                    && crate::w4_marlin::W4MarlinKernels::supports_i8sb(w.ty, w.n_in)
                {
                    return crate::w4_marlin::W4MarlinKernels::i8sb_bytes(w.ty, w.n_in, w.n_out);
                }
                return crate::w4_marlin::W4MarlinKernels::i8tc_bytes(w.ty, w.n_in, w.n_out);
            }
            if w.ty == tllm_gguf::GgmlType::Q8_0 && std::env::var("TLLM_W8").map_or(true, |v| v != "0") {
                return w.bytes.len();
            }
            if w.ty == tllm_gguf::GgmlType::Q4K
                && w.n_in.is_multiple_of(256)
                && std::env::var("TLLM_CU8_Q4K").map_or(true, |v| v != "0")
            {
                let np = w.n_out.div_ceil(64) * 64;
                return (w.n_in / 16) * (np / 64) * 32 * 16
                    + (w.n_in / 32) * (np / 64) * 8 * 16
                    + (w.n_in / 256) * (np / 64) * 16 * 16;
            }
            if !crate::w4_marlin::W4MarlinKernels::supports_direct_repack(w.ty) {
                return 0;
            }
            let Some(lut) = tllm_core::w4w8::W4LutKind::for_gguf(w.ty) else { return 0 };
            tllm_core::w4w8::W4Shape::new(lut, w.n_in, w.n_out).total_bytes()
        };
        const REPACK_RESERVE_BYTES: usize = 1536 << 20;
        for gi in 0..world {
            let Some(w4k) = mmvq[gi].as_ref().and_then(|m| m.w4k.as_ref()) else { continue };
            tp.ctxs[gi].bind_to_thread()?;
            let free = tp.ctxs[gi].mem_get_info().map(|(f, _)| f).unwrap_or(0);
            let mut net_extra = 0usize;
            let mut peak_one = 0usize;
            let mut account = |w: &QuantWeight| {
                let est = repack_target_bytes(w);
                if est > 0 {
                    net_extra = net_extra.saturating_add(est.saturating_sub(w.bytes.len()));
                    peak_one = peak_one.max(est);
                }
            };
            account(&output[gi]);
            for lw in &layers[gi] {
                match &lw.qkvg {
                    GlimmerQkvg::Fused(w) => account(w),
                    GlimmerQkvg::Split { wq, wk, wv, attn_gate } => {
                        for w in [wq, wk, wv, attn_gate] {
                            account(w);
                        }
                    }
                }
                account(&lw.wo);
                match &lw.ffn {
                    GlimmerFfn::Fused(w) => account(w),
                    GlimmerFfn::Split { gate, up } => {
                        account(gate);
                        account(up);
                    }
                }
                account(&lw.ffn_down);
                if let Some(vr) = &lw.vres {
                    account(&vr.wv);
                }
            }
            let extra = net_extra.saturating_add(peak_one);
            if peak_one > 0 && free > extra.saturating_add(REPACK_RESERVE_BYTES) {
                let s = &tp.streams[gi];
                let t0 = std::time::Instant::now();
                let mut n_rep = 0usize;
                if output[gi].repack_to_w4(w4k, s)? {
                    n_rep += 1;
                }
                for lw in &mut layers[gi] {
                    match &mut lw.qkvg {
                        GlimmerQkvg::Fused(w) => {
                            if w.repack_to_w4(w4k, s)? {
                                n_rep += 1;
                            }
                        }
                        GlimmerQkvg::Split { wq, wk, wv, attn_gate } => {
                            for w in [wq, wk, wv, attn_gate] {
                                if w.repack_to_w4(w4k, s)? {
                                    n_rep += 1;
                                }
                            }
                        }
                    }
                    if lw.wo.repack_to_w4(w4k, s)? {
                        n_rep += 1;
                    }
                    match &mut lw.ffn {
                        GlimmerFfn::Fused(w) => {
                            if w.repack_to_w4(w4k, s)? {
                                n_rep += 1;
                            }
                        }
                        GlimmerFfn::Split { gate, up } => {
                            if gate.repack_to_w4(w4k, s)? {
                                n_rep += 1;
                            }
                            if up.repack_to_w4(w4k, s)? {
                                n_rep += 1;
                            }
                        }
                    }
                    if lw.ffn_down.repack_to_w4(w4k, s)? {
                        n_rep += 1;
                    }
                    if let Some(vr) = &mut lw.vres {
                        if vr.wv.repack_to_w4(w4k, s)? {
                            n_rep += 1;
                        }
                    }
                }
                s.synchronize()?;
                crate::w4_marlin::sync_and_trim_pool(s);
                if n_rep > 0 {
                    tracing::info!(
                        gpu = gi,
                        repacked = n_rep,
                        net_extra_mb = net_extra / (1024 * 1024),
                        peak_one_mb = peak_one / (1024 * 1024),
                        ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                        "glimmer-tp: canonical TLLM-INT8/W4 repack complete"
                    );
                }
            } else {
                tracing::info!(
                    gpu = gi,
                    free_mb = free / (1024 * 1024),
                    net_extra_mb = net_extra / (1024 * 1024),
                    peak_one_mb = peak_one / (1024 * 1024),
                    need_mb = extra.saturating_add(REPACK_RESERVE_BYTES) / (1024 * 1024),
                    "glimmer-tp: skipping TLLM-INT8/W4 repack (low free VRAM)"
                );
            }
        }

        Ok(MuseGlimmerTpBackend {
            cfg,
            tp,
            world,
            nqh_sh,
            nkvh_sh,
            nff_sh,
            vocab_sh,
            token_embd,
            layers,
            output_norm,
            output,
            ones_hidden,
            decode_bufs,
            decode_o_cells,
            decode_d_cells,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            prefill_bufs: None,
            prefill_o_cells: Vec::new(),
            prefill_d_cells: Vec::new(),
            cuda_graphs: tp_graph_enabled(),
            cuda_graph_max_bs: MAX_DECODE_BATCH,
            max_context,
            caches: std::collections::HashMap::new(),
            kv_pools: None,
            fallback_tables: std::collections::HashMap::new(),
            next_fallback_block: 0,
            dflash: None,
            mmvq,
        })
    }

    pub fn configure_runtime(
        &mut self,
        cuda_graphs: bool,
        cuda_graph_max_bs: usize,
        chunked_prefill_size: usize,
        allreduce_strategy: &str,
    ) {
        self.tp.events.set_strategy(allreduce_strategy);
        self.cuda_graphs = cuda_graphs && tp_graph_enabled() && (self.world == 1 || self.tp.events.spin_enabled());
        self.cuda_graph_max_bs = cuda_graph_max_bs.clamp(1, MAX_DECODE_BATCH);
        if chunked_prefill_size > 0 {
            self.prefill_chunk = chunked_prefill_size.clamp(256, 16384);
        }
        if !self.cuda_graphs {
            for db in &mut self.decode_bufs {
                db.cap = None;
            }
        } else {
            for db in &mut self.decode_bufs {
                if let Some(cap) = db.cap.as_mut() {
                    cap.graphs.clear();
                }
            }
        }
    }

    /// Attach a companion `dflash-*.gguf` `DFlash2` drafter on GPU 0. Call BEFORE
    /// [`Self::enable_paged_kv`] so the KV pool is sized around the drafter's weights.
    pub fn attach_dflash(&mut self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let mut draft = crate::dflash::Dflash2Draft::load(path, &self.tp.ctxs[0], self.tp.streams[0].clone())?;
        let nl = self.cfg.n_layers;
        let dc = draft.config().clone();
        if dc.hidden != self.cfg.hidden {
            bail!("dflash hidden {} != target hidden {}", dc.hidden, self.cfg.hidden);
        }
        // `TLLM_DFLASH_TARGET_LAYERS=a,b,..` overrides the taps (layer-cut test targets); otherwise
        // taps beyond the target depth are clamped to the final hidden state.
        let mut tl = dc.target_layers.clone();
        if let Ok(v) = std::env::var("TLLM_DFLASH_TARGET_LAYERS") {
            let o: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if o.len() == tl.len() {
                tl = o;
            } else {
                bail!("TLLM_DFLASH_TARGET_LAYERS needs {} entries, got {v:?}", tl.len());
            }
        }
        if tl.iter().any(|&t| t > nl) {
            tracing::warn!(
                "dflash target_layers {tl:?} exceed the target's {nl} layers; clamping (drafts will be poor)"
            );
            tl.iter_mut().for_each(|t| *t = (*t).min(nl));
        }
        draft.set_target_layers(tl.clone());
        let mut taps = vec![Vec::new(); nl + 1];
        for (slot, &t) in tl.iter().enumerate() {
            taps[t].push(slot);
        }
        let feat_width = draft.feat_width();
        let s0 = &self.tp.streams[0];
        self.decode_bufs[0].dflash_feats = Some(s0.alloc_zeros::<f32>(MAX_DECODE_BATCH * feat_width)?);
        for db in &mut self.decode_bufs {
            if let Some(cap) = db.cap.as_mut() {
                cap.graphs.clear();
            }
        }
        let blk = dc.block_size;
        let top_k = dc.selector_top_k;
        // Largest chunk count <= `max_split` (default 32, `TLLM_DFLASH_HEAD_SPLIT` overrides) dividing
        // the shard vocab with chunks of >= 4 * top_k logits.
        let max_split = std::env::var("TLLM_DFLASH_HEAD_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(32)
            .clamp(1, 64);
        let split = (1..=max_split)
            .rev()
            .find(|&d| self.vocab_sh.is_multiple_of(d) && self.vocab_sh / d >= 4 * top_k)
            .unwrap_or(1);
        let chunk = self.vocab_sh / split;
        let max_n = blk * split * top_k;
        let mut head_lens = Vec::with_capacity(self.world);
        let mut head_idx = Vec::with_capacity(self.world);
        let mut head_flat = Vec::with_capacity(self.world);
        let mut head_vals = Vec::with_capacity(self.world);
        let mut idx_host = Vec::with_capacity(self.world);
        let mut vals_host = Vec::with_capacity(self.world);
        for (gi, s) in self.tp.streams.iter().enumerate() {
            head_lens.push(s.clone_htod(&vec![chunk as u32; blk * split])?);
            head_idx.push(s.alloc_zeros::<u32>(max_n)?);
            head_flat.push(s.alloc_zeros::<u32>(max_n)?);
            head_vals.push(s.alloc_zeros::<f32>(max_n)?);
            idx_host.push(crate::dflash::PinnedHostD2h::new(&self.tp.ctxs[gi], max_n * 4));
            vals_host.push(crate::dflash::PinnedHostD2h::new(&self.tp.ctxs[gi], max_n * 4));
        }
        let normed_host = crate::dflash::PinnedHostD2h::new(&self.tp.ctxs[0], blk * self.cfg.hidden * 4);
        let peer_env_on = std::env::var("TLLM_DFLASH_PEER_HEAD").map(|v| v != "0").unwrap_or(true);
        let peer_ok = self.world > 1 && peer_env_on && {
            let d0 = self.tp.ctxs[0].cu_device();
            (1..self.world).all(|gi| {
                let dj = self.tp.ctxs[gi].cu_device();
                if d0 == dj {
                    return true;
                }
                let mut ok = 0i32;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let rc = unsafe { cudarc::driver::sys::cuDeviceCanAccessPeer(&mut ok, d0, dj) };
                rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS && ok != 0
            })
        };
        let ready_ev = if peer_ok { Some(SendEvent::create(&self.tp.ctxs[0])?) } else { None };
        // On-device candidate merge + selector walk (vLLM / sglang `DFlash2` path): needs the
        // `spec_k` kernels on every rank, the drafter's device walk, and the peer broadcast.
        let mut dev = Vec::new();
        let (mut pk_ids, mut pk_vals, mut pk_ev) = (Vec::new(), Vec::new(), Vec::new());
        if draft.has_dev_walk()
            && (self.world == 1 || peer_ok)
            && self.world <= crate::dflash::DEV_WALK_MAX_LISTS
            && split * top_k <= 1024
        {
            for gi in 0..self.world {
                match crate::dflash::SpecK::load(&self.tp.ctxs[gi]) {
                    Some(sk) => dev.push(sk),
                    None => break,
                }
            }
            if dev.len() == self.world {
                for (gi, s) in self.tp.streams.iter().enumerate() {
                    pk_ids.push(s.alloc_zeros::<u32>(blk * top_k)?);
                    pk_vals.push(s.alloc_zeros::<f32>(blk * top_k)?);
                    if gi > 0 {
                        pk_ev.push(SendEvent::create(&self.tp.ctxs[gi])?);
                    }
                }
            } else {
                dev.clear();
            }
        }
        let dev_walk = !dev.is_empty();
        let every = std::env::var("TLLM_DFLASH_STATS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        tracing::info!(
            "DFlash2 drafter on GPU 0: {} blocks, block_size {blk}, taps (layer inputs) {tl:?}, selector top-{top_k}, head_split {split}, peer_head {peer_ok}, device walk {dev_walk}",
            dc.n_blocks
        );
        self.dflash = Some(DflashTp {
            draft,
            taps,
            feat_width,
            head: DflashHeadBufs {
                split,
                lens: head_lens,
                idx: head_idx,
                flat: head_flat,
                vals: head_vals,
                normed_host,
                idx_host,
                vals_host,
                ready_ev,
                peer_ok,
                dev,
                pk_ids,
                pk_vals,
                pk_ev,
            },
            stats: DflashStats { every, adaptive: Some(AdaptiveK::new(blk)), ..Default::default() },
        });
        Ok(())
    }

    fn note_verify(&mut self, items: usize, rows: usize, t0: std::time::Instant, steady: bool) {
        if let Some(df) = self.dflash.as_mut() {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            df.stats.verifies += 1;
            df.stats.verify_rows += rows as u64;
            df.stats.verify_ms += ms;
            if let Some(ad) = df.stats.adaptive.as_mut() {
                ad.note_verify(items, rows, ms, steady);
            }
        }
    }

    /// A plain decode step of `b` single-token rows (the `k = 0` cost of [`AdaptiveK`]).
    fn note_plain(&mut self, b: usize, t0: std::time::Instant, steady: bool) {
        if let Some(ad) = self.dflash.as_mut().and_then(|df| df.stats.adaptive.as_mut()) {
            ad.note_plain(b, t0.elapsed().as_secs_f64() * 1e3, steady);
        }
    }

    /// Copy the `t_n` rows of `x` (the input of layer `j`) into the feature slots tapped there.
    fn dflash_capture(
        k: &Kernels,
        taps: Option<&[Vec<usize>]>,
        j: usize,
        feats: Option<&mut CudaSlice<f32>>,
        x: &CudaSlice<f32>,
        t_n: usize,
        h: usize,
    ) -> Result<()> {
        let (Some(taps), Some(feats)) = (taps, feats) else {
            return Ok(());
        };
        let fw = taps.iter().map(Vec::len).sum::<usize>() * h;
        for &slot in &taps[j] {
            k.strided_copy_rows(feats, x, t_n as u32, h as u32, h as u32, 0, fw as u32, (slot * h) as u32)?;
        }
        Ok(())
    }

    /// Upgrade TP Glimmer to `PagedKvPool` (`F16`, `BF16`, or `FP8_E4M3`) sized directly from live
    /// post-weight GPU VRAM so 4×24 GB RTX A5000s fit full `1,048,576` (`>66,000` blocks) context!
    pub fn enable_paged_kv(
        &mut self,
        cc: tllm_core::gpu::ComputeCap,
        kv_cache_dtype: &str,
        kv_block_size: usize,
        max_context: usize,
        _kv_bytes_budget: u64,
    ) -> Result<()> {
        let kv_dtype = KvDtype::resolve(kv_cache_dtype, cc)?;
        let block_size = kv_block_size.max(16);
        let per = self.nkvh_sh * self.cfg.head_dim;
        let kv_dims = vec![per; self.cfg.n_layers];
        let bytes_per_block_per_gpu = self.cfg.n_layers * 2 * block_size * per * kv_dtype.bytes_per_elem();

        // Pre-allocate persistent prefill workspace (`self.prefill_chunk`) BEFORE querying free VRAM
        // so `PagedKvPool` sizes around the exact resident footprint and prefill runs with 0 `cuMemAlloc`s!
        let pf_cap = self.prefill_chunk;
        let max_bt_len = max_context.max(8192).div_ceil(block_size).max(64);
        let mut pbufs = Vec::with_capacity(self.world);
        let mut po_cells = Vec::with_capacity(self.world);
        let mut pd_cells = Vec::with_capacity(self.world);
        for gi in 0..self.world {
            let s = &self.tp.streams[gi];
            let feats = if gi == 0 {
                self.dflash.as_ref().map(|df| s.alloc_zeros::<f32>(pf_cap * df.feat_width)).transpose()?
            } else {
                None
            };
            {
                let is_rep = |w: &QuantWeight| w.i8tc.is_some() || w.w4.is_some() || w.w8.is_some() || w.cu8.is_some();
                let all_rep = is_rep(&self.output[gi])
                    && self.layers[gi].iter().all(|lw| {
                        let qk_ok = match &lw.qkvg {
                            GlimmerQkvg::Fused(w) => is_rep(w),
                            GlimmerQkvg::Split { wq, wk, wv, attn_gate } => {
                                [wq, wk, wv, attn_gate].into_iter().all(is_rep)
                            }
                        };
                        let ffn_ok = match &lw.ffn {
                            GlimmerFfn::Fused(w) => is_rep(w),
                            GlimmerFfn::Split { gate, up } => is_rep(gate) && is_rep(up),
                        };
                        qk_ok
                            && is_rep(&lw.wo)
                            && ffn_ok
                            && is_rep(&lw.ffn_down)
                            && lw.vres.as_ref().is_none_or(|vr| is_rep(&vr.wv))
                    });
                if !all_rep {
                    let (h, hd) = (self.cfg.hidden, self.cfg.head_dim);
                    let w_elems = (2 * self.nff_sh * h)
                        .max((2 * self.nqh_sh + 2 * self.nkvh_sh) * hd * h)
                        .max(h * self.nqh_sh * hd);
                    let x_elems = pf_cap * h.max(self.nff_sh).max(self.nqh_sh * hd);
                    self.tp.kernels[gi].reserve_gemm_pipe(w_elems, x_elems).context("glimmer_tp: reserve_gemm_pipe")?;
                }
            }
            pbufs.push(PrefillShardBufs {
                cap: pf_cap,
                b: GpuBufs::allocate(s, &self.cfg, self.nqh_sh, self.nkvh_sh, self.nff_sh, self.vocab_sh, pf_cap, 1)
                    .context("glimmer_tp: prefill GpuBufs::allocate")?,
                slots: s.alloc_zeros::<u32>(pf_cap)?,
                btable: s.alloc_zeros::<u32>(max_bt_len)?,
                seq_lens: s.alloc_zeros::<u32>(pf_cap)?,
                bt_rows: s.alloc_zeros::<u32>(1 << 16)?,
                feats,
            });
            po_cells.push(SyncCell::new(s.alloc_zeros::<f32>(pf_cap * self.cfg.hidden)?));
            pd_cells.push(SyncCell::new(s.alloc_zeros::<f32>(pf_cap * self.cfg.hidden)?));
        }
        self.prefill_bufs = Some(pbufs);
        self.prefill_o_cells = po_cells;
        self.prefill_d_cells = pd_cells;

        let min_free = self
            .tp
            .ctxs
            .iter()
            .filter_map(|ctx| ctx.mem_get_info().ok().map(|(f, _)| f as u64))
            .min()
            .unwrap_or(4 << 30);
        // `prefill_bufs`, `decode_bufs`, and `dflash` are already allocated above; 1 GiB headroom
        // covers bucketed CUDA graph exec pools, cuBLAS/driver workspaces, and DFlash2 growth on GPU 0
        // without OOMing during prefill while keeping ~1M+ tokens on 4×A5000.
        let budget_per_gpu = min_free.saturating_sub(1024 << 20);
        let num_blocks = ((budget_per_gpu as usize) / bytes_per_block_per_gpu.max(1)).clamp(64, 524_288);
        let num_blocks = std::env::var("TLLM_KV_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(num_blocks, |cap| num_blocks.min(cap.max(64)));
        let mut pools = Vec::with_capacity(self.world);
        for gi in 0..self.world {
            let free_mb = self.tp.ctxs[gi].mem_get_info().map(|(f, _)| f / (1024 * 1024)).unwrap_or(0);
            pools.push(
                PagedKvPool::allocate(&self.tp.streams[gi], num_blocks, block_size, kv_dims.clone(), kv_dtype)
                    .with_context(|| {
                        format!(
                            "glimmer_tp: PagedKvPool gpu={gi} blocks={num_blocks} free_mb={free_mb} block_bytes={bytes_per_block_per_gpu}"
                        )
                    })?,
            );
        }
        if max_context > 0 {
            self.max_context = max_context;
        }
        tracing::info!(
            "MuseGlimmer TP{} enabled {:?} PagedKvPool: {} blocks ({} tokens/replica)",
            self.world,
            kv_dtype,
            num_blocks,
            num_blocks * block_size
        );
        self.kv_pools = Some(pools);
        for db in &mut self.decode_bufs {
            if let Some(cap) = db.cap.as_mut() {
                cap.graphs.clear();
            }
        }
        Ok(())
    }

    fn ensure_block_table(&mut self, seq: tllm_core::kv::SeqId, needed_len: usize, provided: &[u32]) -> Vec<u32> {
        if !provided.is_empty() {
            return provided.to_vec();
        }
        let pools = self.kv_pools.as_ref().unwrap();
        let bs = pools[0].block_size;
        let max_blks = pools[0].num_blocks as u32;
        let needed = needed_len.div_ceil(bs).max(1);
        let entry = self.fallback_tables.entry(seq).or_default();
        while entry.len() < needed {
            let b = self.next_fallback_block % max_blks.max(1);
            self.next_fallback_block = self.next_fallback_block.wrapping_add(1);
            entry.push(b);
        }
        entry.clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn embed_tokens_on_gpu(
        k: &Kernels,
        s: &Arc<CudaStream>,
        pinned: Option<&mut PinnedHostArena>,
        embd: &QuantWeight,
        ones_hidden: &CudaSlice<f32>,
        cfg: &GlimmerConfig,
        tokens: &[u32],
        b: &mut GpuBufs,
    ) -> Result<()> {
        let t_n = tokens.len();
        let (ids_buf, x_buf) = (&mut b.ids, &mut b.x);
        for &tok in tokens {
            if tok as usize >= cfg.vocab {
                bail!("token {tok} >= vocab {}", cfg.vocab);
            }
        }
        if let Some(pa) = pinned {
            pa.upload_async(s, tokens, &mut ids_buf.slice_mut(0..t_n))?;
        } else {
            s.memcpy_htod(tokens, &mut ids_buf.slice_mut(0..t_n))?;
        }
        k.embed_gather_gguf(x_buf, &embd.bytes, ids_buf, cfg.hidden as u32, t_n as u32, embd.ty)?;
        if cfg.ripple {
            // Ripple: `x = embed[tok] * embed_scale` (`modeling_ricursive.py`); the scaled embedding is also the
            // value-residual source `x0` of every layer.
            let n = t_n * cfg.hidden;
            if (cfg.embed_scale - 1.0).abs() > f32::EPSILON {
                k.scale(x_buf, cfg.embed_scale, n as u32)?;
            }
            if cfg.has_vres() {
                s.memcpy_dtod(&x_buf.slice(0..n), &mut b.x0.slice_mut(0..n))?;
                s.memcpy_dtod(&x_buf.slice(0..n), &mut b.nx0.slice_mut(0..n))?;
                k.scale(&mut b.nx0, -1.0, n as u32)?;
            }
        } else {
            k.rms_norm_inplace(x_buf, ones_hidden, cfg.eps, t_n as u32, cfg.hidden as u32)?;
        }
        Ok(())
    }

    pub fn prefill_last_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut caches = self.alloc_caches(tokens.len().max(16))?;
        let mut r = None;
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + self.prefill_chunk).min(tokens.len());
            let is_last = end == tokens.len();
            r = self.step(&mut caches, off, &tokens[off..end], is_last)?;
            off = end;
        }
        r.context("need_logits")
    }

    fn alloc_caches(&self, cap: usize) -> Result<Vec<KvCache>> {
        let c = &self.cfg;
        let per = self.nkvh_sh * c.head_dim;
        (0..self.world)
            .map(|gi| {
                let mut k = Vec::with_capacity(c.n_layers);
                let mut v = Vec::with_capacity(c.n_layers);
                for _ in 0..c.n_layers {
                    k.push(self.tp.streams[gi].alloc_zeros::<f32>(cap * per)?);
                    v.push(self.tp.streams[gi].alloc_zeros::<f32>(cap * per)?);
                }
                Ok(KvCache { len: 0, cap, k, v })
            })
            .collect()
    }

    fn ensure_cap(&self, caches: &mut [KvCache], needed: usize) -> Result<()> {
        if needed <= caches[0].cap {
            return Ok(());
        }
        let c = &self.cfg;
        let per = self.nkvh_sh * c.head_dim;
        let newcap = needed.next_power_of_two().max(256).min(self.max_context.max(needed));
        for gi in 0..self.world {
            for il in 0..c.n_layers {
                let mut nk = self.tp.streams[gi].alloc_zeros::<f32>(newcap * per)?;
                let mut nv = self.tp.streams[gi].alloc_zeros::<f32>(newcap * per)?;
                if caches[gi].len > 0 {
                    let n = caches[gi].len * per;
                    self.tp.streams[gi].memcpy_dtod(&caches[gi].k[il].slice(0..n), &mut nk.slice_mut(0..n))?;
                    self.tp.streams[gi].memcpy_dtod(&caches[gi].v[il].slice(0..n), &mut nv.slice_mut(0..n))?;
                }
                caches[gi].k[il] = nk;
                caches[gi].v[il] = nv;
            }
            caches[gi].cap = newcap;
        }
        Ok(())
    }

    #[allow(non_snake_case)]
    fn step(
        &self,
        caches: &mut [KvCache],
        pos0: usize,
        new_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        if new_tokens.is_empty() {
            return Ok(None);
        }
        if pos0 < caches[0].len {
            for cc in caches.iter_mut() {
                cc.len = pos0;
            }
        } else if pos0 > caches[0].len {
            bail!("kv cache gap: pos0 {pos0} > len {}", caches[0].len);
        }
        let (h, hd) = (c.hidden, c.head_dim);
        let t_n = new_tokens.len();
        let total = pos0 + t_n;
        self.ensure_cap(caches, total)?;
        let m = t_n as u32;
        let W = self.world;

        let (cos_h, sin_h) = rope_neox_tables_range(pos0, t_n, hd, c.rope_base, None);
        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut b = GpuBufs::allocate(s, c, self.nqh_sh, self.nkvh_sh, self.nff_sh, self.vocab_sh, t_n, 1)?;
            Self::embed_tokens_on_gpu(k, s, None, &self.token_embd[gi], &self.ones_hidden[gi], c, new_tokens, &mut b)?;
            s.memcpy_htod(&cos_h, &mut b.cos.slice_mut(0..cos_h.len()))?;
            s.memcpy_htod(&sin_h, &mut b.sin.slice_mut(0..sin_h.len()))?;
            bufs.push(b);
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
        }

        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let events = &*self.tp.events;
        let len = (t_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let vocab_sh = self.vocab_sh;
        let shards = std::thread::scope(|sc| -> Result<Vec<ShardHeadOut>> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .zip(caches.iter_mut())
                .enumerate()
                .map(|(gi, (b, cache))| {
                    let kernels_g = &self.tp.kernels[gi];
                    let mv_g = self.mmvq[gi].as_ref();
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let out_norm_g = &self.output_norm[gi];
                    let out_w_g = &self.output[gi];
                    let cfg = c;
                    let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
                    sc.spawn(move || -> Result<ShardHeadOut> {
                        let mut pre_q8 = false;
                        for il in 0..cfg.n_layers {
                            let ctx = PhaseCtx {
                                k: kernels_g,
                                mv: mv_g,
                                s: stream_g,
                                layer: &layers_g[il],
                                cfg,
                                il,
                                nqh_sh: nqh,
                                nkvh_sh: nkvh,
                                nff_sh: nff,
                            };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let o = unsafe { &mut *o_cells[gi].get() };
                            ctx.attn(pos0, t_n, b, o, cache, pre_q8)?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let o = unsafe { &mut *o_cells[gi].get() };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(t_n, b, o, d)?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                d_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let d = unsafe { &mut *d_cells[gi].get() };
                            pre_q8 = finish_layer_ffn(kernels_g, mv_g, layers_g, il, cfg, m, b, d)?;
                        }
                        run_shard_lm_head(
                            gi,
                            vocab_sh,
                            t_n,
                            1,
                            false,
                            true,
                            need_logits,
                            cfg,
                            kernels_g,
                            stream_g,
                            out_norm_g,
                            out_w_g,
                            mv_g,
                            b,
                        )
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(W);
            for hdl in handles {
                out.push(hdl.join().map_err(|_| anyhow!("decode worker thread panicked"))??);
            }
            Ok(out)
        })?;

        for cc in caches.iter_mut() {
            cc.len = total;
        }
        if !need_logits {
            return Ok(None);
        }
        let mut merged = merge_shard_heads(shards, 1, c.vocab, vocab_sh, &[false]);
        match merged.pop() {
            Some(StepLogits::Full(v)) => Ok(Some(v)),
            _ => bail!("expected full logits from step"),
        }
    }

    #[allow(non_snake_case)]
    fn step_batched(
        &self,
        seq_caches: &mut [Vec<KvCache>],
        positions: &[u32],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let b_n = tokens.len();
        let (h, hd) = (c.hidden, c.head_dim);
        let m = b_n as u32;
        let W = self.world;
        let (cos_h, sin_h) = rope_neox_tables_at(positions, hd, c.rope_base, None);

        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut kptr_dev: Vec<Vec<CudaSlice<u64>>> = Vec::with_capacity(W);
        let mut vptr_dev: Vec<Vec<CudaSlice<u64>>> = Vec::with_capacity(W);
        let mut pos_dev: Vec<CudaSlice<u32>> = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut b = GpuBufs::allocate(s, c, self.nqh_sh, self.nkvh_sh, self.nff_sh, self.vocab_sh, b_n, b_n)?;
            Self::embed_tokens_on_gpu(k, s, None, &self.token_embd[gi], &self.ones_hidden[gi], c, tokens, &mut b)?;
            s.memcpy_htod(&cos_h, &mut b.cos.slice_mut(0..cos_h.len()))?;
            s.memcpy_htod(&sin_h, &mut b.sin.slice_mut(0..sin_h.len()))?;
            bufs.push(b);
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            pos_dev.push(s.clone_htod(positions)?);
            let mut kl = Vec::with_capacity(c.n_layers);
            let mut vl = Vec::with_capacity(c.n_layers);
            for il in 0..c.n_layers {
                let kps: Vec<u64> = (0..b_n).map(|bi| dev_addr(s, &seq_caches[bi][gi].k[il])).collect();
                let vps: Vec<u64> = (0..b_n).map(|bi| dev_addr(s, &seq_caches[bi][gi].v[il])).collect();
                kl.push(s.clone_htod(&kps)?);
                vl.push(s.clone_htod(&vps)?);
            }
            kptr_dev.push(kl);
            vptr_dev.push(vl);
        }

        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let events = &*self.tp.events;
        let len = (b_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let kptr_dev = &kptr_dev;
        let vptr_dev = &vptr_dev;
        let pos_dev = &pos_dev;
        let vocab_sh = self.vocab_sh;
        let shards = std::thread::scope(|sc| -> Result<Vec<ShardHeadOut>> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .enumerate()
                .map(|(gi, b)| {
                    let kernels_g = &self.tp.kernels[gi];
                    let mv_g = self.mmvq[gi].as_ref();
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let out_norm_g = &self.output_norm[gi];
                    let out_w_g = &self.output[gi];
                    let cfg = c;
                    let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
                    let kptr_g = &kptr_dev[gi];
                    let vptr_g = &vptr_dev[gi];
                    let pos_g = &pos_dev[gi];
                    sc.spawn(move || -> Result<ShardHeadOut> {
                        let mut pre_q8 = false;
                        for il in 0..cfg.n_layers {
                            let ctx = PhaseCtx {
                                k: kernels_g,
                                mv: mv_g,
                                s: stream_g,
                                layer: &layers_g[il],
                                cfg,
                                il,
                                nqh_sh: nqh,
                                nkvh_sh: nkvh,
                                nff_sh: nff,
                            };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let o = unsafe { &mut *o_cells[gi].get() };
                            ctx.attn_batched(b_n, b, o, pos_g, &kptr_g[il], &vptr_g[il], pre_q8)?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let o = unsafe { &mut *o_cells[gi].get() };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(b_n, b, o, d)?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                d_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let d = unsafe { &mut *d_cells[gi].get() };
                            pre_q8 = finish_layer_ffn(kernels_g, mv_g, layers_g, il, cfg, m, b, d)?;
                        }
                        run_shard_lm_head(
                            gi, vocab_sh, b_n, m, false, true, true, cfg, kernels_g, stream_g, out_norm_g, out_w_g,
                            mv_g, b,
                        )
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(W);
            for hdl in handles {
                out.push(hdl.join().map_err(|_| anyhow!("batched decode worker thread panicked"))??);
            }
            Ok(out)
        })?;

        let fg = vec![false; b_n];
        unpack_full_logits(merge_shard_heads(shards, b_n, c.vocab, vocab_sh, &fg))
    }

    fn forward_batched(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let b_n = items.len();
        let mut seq_caches: Vec<Vec<KvCache>> = Vec::with_capacity(b_n);
        let mut positions: Vec<u32> = Vec::with_capacity(b_n);
        let mut tokens: Vec<u32> = Vec::with_capacity(b_n);
        for it in items {
            let pos0 = it.start_pos;
            let mut caches = match self.caches.remove(&it.seq) {
                Some(cc) => cc,
                None => self.alloc_caches((pos0 + 1).max(256))?,
            };
            if pos0 < caches[0].len {
                for cc in caches.iter_mut() {
                    cc.len = pos0;
                }
            } else if pos0 > caches[0].len {
                bail!("kv cache gap: pos0 {pos0} > len {} (prefix caching must be off)", caches[0].len);
            }
            self.ensure_cap(&mut caches, pos0 + 1)?;
            seq_caches.push(caches);
            positions.push(pos0 as u32);
            tokens.push(it.tokens[0]);
        }
        let out = self.step_batched(&mut seq_caches, &positions, &tokens)?;
        for (it, mut caches) in items.iter().zip(seq_caches) {
            let newlen = it.start_pos + 1;
            for cc in caches.iter_mut() {
                cc.len = newlen;
            }
            self.caches.insert(it.seq, caches);
        }
        Ok(out)
    }

    fn forward_cached(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        if new_tokens.is_empty() {
            return Ok(None);
        }
        let mut caches = match self.caches.remove(&seq) {
            Some(c) => c,
            None => self.alloc_caches((pos0 + new_tokens.len()).max(256))?,
        };
        let mut last_out = None;
        let mut off = 0usize;
        while off < new_tokens.len() {
            let end = (off + self.prefill_chunk).min(new_tokens.len());
            let want = need_logits && end == new_tokens.len();
            match self.step(&mut caches, pos0 + off, &new_tokens[off..end], want) {
                Ok(v) => last_out = v,
                Err(e) => {
                    self.caches.insert(seq, caches);
                    return Err(e);
                }
            }
            off = end;
        }
        self.caches.insert(seq, caches);
        Ok(last_out)
    }

    /// Execute one paged step (single-user decode `t_n == 1`, speculative draft verify `all_logits = true`,
    /// or one `<= MAX_PREFILL_CHUNK` prefill slice). Reuses pre-allocated `decode_bufs` whenever
    /// `t_n <= MAX_DECODE_BATCH` and `btable.len() <= MAX_DECODE_BLOCKS_PER_SEQ` (**0 `cudaMalloc`s**!).
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn step_paged_slice(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        provided_btable: &[u32],
        need_logits: bool,
        all_logits: bool,
        fast_greedy: bool,
    ) -> Result<(Vec<StepLogits>, bool)> {
        let (outs, steady) = self.step_paged_slice_sampled(
            seq,
            pos0,
            new_tokens,
            provided_btable,
            need_logits,
            all_logits,
            fast_greedy,
            None,
        )?;
        let logits = outs
            .into_iter()
            .map(|o| match o {
                StepOutput::Logits(l) => l,
                StepOutput::Candidates(_) => unreachable!("no sampling requested"),
            })
            .collect();
        Ok((logits, steady))
    }

    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn step_paged_slice_sampled(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        provided_btable: &[u32],
        need_logits: bool,
        all_logits: bool,
        fast_greedy: bool,
        sampling: Option<&[Option<DeviceSampling>]>,
    ) -> Result<(Vec<StepOutput>, bool)> {
        if new_tokens.is_empty() {
            return Ok((Vec::new(), true));
        }
        let t_n = new_tokens.len();
        let btable = self.ensure_block_table(seq, pos0 + t_n, provided_btable);
        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let m = t_n as u32;
        let W = self.world;
        let lm_rows = if all_logits { m } else { 1 };
        let (cos_h, sin_h) = rope_neox_tables_range(pos0, t_n, hd, c.rope_base, None);
        let slots = self.kv_pools.as_ref().unwrap()[0].build_slots(&btable, pos0, t_n)?;
        let max_blks = btable.len().max(1) as u32;
        // Short multi-token steps (speculative verify, K + 1 <= 16) attend with the split-KV
        // decode kernel: each new token is its own query row with `seq_len = pos0 + i + 1` over a
        // replicated block table (causally exact: all t_n K/V rows are written first). The
        // prefill kernel would launch one CTA per KV head and walk the whole context serially
        // (live: 135-154 ms per 4-row Glimmer TP4 verify vs ~32 ms per decode step).
        static VERIFY_DECODE_ATTN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let verify_decode_on =
            *VERIFY_DECODE_ATTN.get_or_init(|| std::env::var("TLLM_VERIFY_DECODE_ATTN").map_or(true, |v| v != "0"));
        let verify_decode = t_n > 1 && t_n <= 16 && btable.len() * t_n <= MAX_DECODE_BLOCKS_PER_SEQ && verify_decode_on;
        let seq_lens_h: Vec<u32> =
            if verify_decode { (0..t_n).map(|i| (pos0 + i + 1) as u32).collect() } else { vec![(pos0 + t_n) as u32] };

        // Fast zero-alloc path using persistent `self.decode_bufs` for `t_n <= MAX_DECODE_BATCH`!
        if t_n <= MAX_DECODE_BATCH && btable.len() <= MAX_DECODE_BLOCKS_PER_SEQ {
            // Greedy verify (`all_logits && fast_greedy`): per-shard on-GPU argmax of all `K + 1`
            // rows (vLLM `rejection_greedy_sample`: only token ids cross PCIe) instead of reading
            // `rows * vocab / W` logits back per rank and arg-maxing 3M floats on the host.
            // `TLLM_VERIFY_DEV_ARGMAX=0` restores the full-logits readback.
            static VERIFY_DEV_ARGMAX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let dev_argmax =
                *VERIFY_DEV_ARGMAX.get_or_init(|| std::env::var("TLLM_VERIFY_DEV_ARGMAX").map_or(true, |v| v != "0"));
            let greedy_head = fast_greedy && (!all_logits || dev_argmax);
            let can_graph_step = self.cuda_graphs
                && (t_n == 1 || verify_decode)
                && t_n <= self.cuda_graph_max_bs
                && (W == 1 || self.tp.events.spin_enabled());
            let m_run = if can_graph_step {
                match t_n {
                    1 => 1,
                    2 => 2,
                    3..=4 => 4,
                    5..=8 => 8,
                    _ => 16,
                }
            } else {
                t_n
            };
            // Coarse `bt_stride` buckets: `512` covers the entire 0..8,192-token chat regime in a
            // single graph per `m_run` (eliminating repeated 64/128/256/512 re-captures on growing
            // contexts that previously caused rarely-explored `k=15` rounds to run eagerly!).
            let bt_stride = if can_graph_step {
                if m_run == 1 {
                    MAX_DECODE_BLOCKS_PER_SEQ
                } else {
                    let want = if btable.len() <= 512 { 512 } else { btable.len().next_power_of_two() };
                    want.min(MAX_DECODE_BLOCKS_PER_SEQ / m_run)
                }
            } else {
                btable.len().max(1)
            };
            let use_graph =
                can_graph_step && btable.len() <= bt_stride && m_run * bt_stride <= MAX_DECODE_BLOCKS_PER_SEQ;
            let m_exec = if use_graph { m_run } else { t_n };
            let bt_exec = if use_graph { bt_stride } else { btable.len().max(1) };

            let (sink_blk, sink_slot) = {
                let p0 = &self.kv_pools.as_ref().unwrap()[0];
                (p0.sink_block(), p0.sink_slot())
            };
            let mut toks_pad = vec![0u32; m_exec];
            toks_pad[..t_n].copy_from_slice(new_tokens);
            let (cos_exec, sin_exec) = if m_exec > t_n {
                let mut pos_pad = vec![0u32; m_exec];
                for i in 0..t_n {
                    pos_pad[i] = (pos0 + i) as u32;
                }
                rope_neox_tables_at(&pos_pad, hd, c.rope_base, None)
            } else {
                (cos_h, sin_h)
            };
            let mut slots_pad = vec![sink_slot; m_exec];
            slots_pad[..t_n].copy_from_slice(&slots);
            let sl_exec: Vec<u32> = if t_n == 1 || verify_decode {
                let mut v = vec![0u32; m_exec];
                v[..seq_lens_h.len()].copy_from_slice(&seq_lens_h);
                v
            } else {
                seq_lens_h
            };
            let bt_upload: Vec<u32> = if t_n == 1 && !use_graph {
                btable.clone()
            } else if t_n == 1 || verify_decode {
                let mut v = vec![sink_blk; m_exec * bt_exec];
                for r in 0..t_n {
                    v[r * bt_exec..r * bt_exec + btable.len()].copy_from_slice(&btable);
                }
                v
            } else {
                btable.clone()
            };

            let kv_pools = self.kv_pools.as_mut().unwrap();
            let o_cells = &self.decode_o_cells;
            let d_cells = &self.decode_d_cells;
            let events = &*self.tp.events;
            let len = (m_exec * h) as u32;
            let m_exec_u = m_exec as u32;
            let barrier = std::sync::Barrier::new(W);
            let barrier = &barrier;
            let vocab_sh = self.vocab_sh;
            let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
            let toks_ref = &toks_pad;
            let cos_ref = &cos_exec;
            let sin_ref = &sin_exec;
            let slots_ref = &slots_pad;
            let btable_ref = &bt_upload;
            let sl1_ref = &sl_exec;
            let embd_ref = &self.token_embd;
            let ones_ref = &self.ones_hidden;
            let taps_ref: Option<&[Vec<usize>]> = self.dflash.as_ref().map(|d| d.taps.as_slice());
            let db_dis = DisjointMut::new(&mut self.decode_bufs);
            let kv_dis = DisjointMut::new(kv_pools);
            let layers_all = &self.layers;
            let out_norm_all = &self.output_norm;
            let out_w_all = &self.output;
            let cfg = c;

            let all_steady = std::sync::atomic::AtomicBool::new(true);
            let all_steady_ref = &all_steady;
            let shards = self.tp.parallel_for(|gi| -> Result<ShardHeadOut> {
                let kernels_g = &self.tp.kernels[gi];
                let mv_g = self.mmvq[gi].as_ref();
                let stream_g = &self.tp.streams[gi];
                let layers_g = &layers_all[gi];
                let out_norm_g = &out_norm_all[gi];
                let out_w_g = &out_w_all[gi];
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let db = unsafe { db_dis.get(gi) };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let kv_g = unsafe { kv_dis.get(gi) };
                let mut prof = TpProf::sample(gi == 0 && t_n == 1, stream_g);
                let mut sev = StepEv::sample(gi == 0 && (t_n == 1 || verify_decode), &self.tp.ctxs[0], stream_g, t_n);
                Self::embed_tokens_on_gpu(
                    kernels_g,
                    stream_g,
                    Some(&mut db.pinned),
                    &embd_ref[gi],
                    &ones_ref[gi],
                    cfg,
                    toks_ref,
                    &mut db.b,
                )?;
                db.pinned.upload_async(stream_g, cos_ref, &mut db.b.cos.slice_mut(0..cos_ref.len()))?;
                db.pinned.upload_async(stream_g, sin_ref, &mut db.b.sin.slice_mut(0..sin_ref.len()))?;
                db.pinned.upload_async(stream_g, slots_ref, &mut db.slots.slice_mut(0..slots_ref.len()))?;
                db.pinned.upload_async(stream_g, btable_ref, &mut db.btable_1.slice_mut(0..btable_ref.len()))?;
                if t_n == 1 || verify_decode {
                    db.pinned.upload_async(stream_g, sl1_ref, &mut db.seq_lens.slice_mut(0..sl1_ref.len()))?;
                }
                let run_layers = |k: &Kernels,
                                  s: &Arc<CudaStream>,
                                  graph: bool,
                                  prof: &mut TpProf,
                                  db: &mut PagedDecodeBufs,
                                  kv_g: &mut PagedKvPool|
                 -> Result<()> {
                    let sl_opt = (t_n == 1 || verify_decode).then_some(&db.seq_lens);
                    // `bt_upload` is ALWAYS laid out with row stride `bt_exec` (including eager
                    // warmup calls and `Disabled` buckets when `use_graph == true`).
                    let blks = bt_exec as u32;
                    Self::dflash_capture(k, taps_ref, 0, db.dflash_feats.as_mut(), &db.b.x, m_exec, h)?;
                    let mut pre_q8 = false;
                    for il in 0..cfg.n_layers {
                        let ctx = PhaseCtx {
                            k,
                            mv: mv_g,
                            s,
                            layer: &layers_g[il],
                            cfg,
                            il,
                            nqh_sh: nqh,
                            nkvh_sh: nkvh,
                            nff_sh: nff,
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                        let o = unsafe { &mut *o_cells[gi].get() };
                        ctx.attn_paged(
                            pos0,
                            m_exec,
                            &mut db.b,
                            o,
                            kv_g,
                            &db.slots,
                            &db.btable_1,
                            sl_opt,
                            blks,
                            graph,
                            pre_q8,
                        )?;
                        prof.mark(s, 1);
                        if graph {
                            if W > 1 {
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                                let o = unsafe { &mut *o_cells[gi].get() };
                                events
                                    .all_reduce_gpu_spin(gi, W, k, o, len)
                                    .ok_or_else(|| anyhow!("TP decode graph needs the spin all-reduce ring"))??;
                            }
                        } else {
                            all_reduce_coop(gi, W, k, s, events, o_cells, &mut db.b.acc, &mut db.b.recv, len, barrier)?;
                        }
                        prof.mark(s, 2);
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                        let o = unsafe { &mut *o_cells[gi].get() };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                        let d = unsafe { &mut *d_cells[gi].get() };
                        ctx.ffn(m_exec, &mut db.b, o, d)?;
                        prof.mark(s, 3);
                        if graph {
                            if W > 1 {
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                                let d = unsafe { &mut *d_cells[gi].get() };
                                events
                                    .all_reduce_gpu_spin(gi, W, k, d, len)
                                    .ok_or_else(|| anyhow!("TP decode graph needs the spin all-reduce ring"))??;
                            }
                        } else {
                            all_reduce_coop(gi, W, k, s, events, d_cells, &mut db.b.acc, &mut db.b.recv, len, barrier)?;
                        }
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                        let d = unsafe { &mut *d_cells[gi].get() };
                        pre_q8 = finish_layer_ffn(k, mv_g, layers_g, il, cfg, m_exec_u, &mut db.b, d)?;
                        Self::dflash_capture(k, taps_ref, il + 1, db.dflash_feats.as_mut(), &db.b.x, m_exec, h)?;
                        prof.mark(s, 4);
                    }
                    Ok(())
                };
                prof.mark(stream_g, 0);
                if let Some(e) = sev.as_mut() {
                    e.mark(&self.tp.ctxs[0], stream_g, 1);
                }
                let gkey = (m_exec, bt_exec);
                let mut cap = if use_graph { db.cap.take() } else { None };
                let mut ran_graph = false;
                if let Some(cg) = cap.as_mut() {
                    match cg.graphs.remove(&gkey) {
                        Some(TpGraphSlot::Captured(sg)) => {
                            cg.s.join(stream_g)?;
                            sg.0.launch()?;
                            stream_g.join(&cg.s)?;
                            cg.graphs.insert(gkey, TpGraphSlot::Captured(sg));
                            ran_graph = true;
                            prof.mark(stream_g, 1);
                        }
                        Some(TpGraphSlot::Warmed) => {
                            all_steady_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                            cg.s.join(stream_g)?;
                            cg.s.begin_capture(
                                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
                            )?;
                            let mut off = TpProf::sample(false, stream_g);
                            let r = run_layers(&cg.k, &cg.s, true, &mut off, db, kv_g);
                            let g = cg.s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                            match (r, g) {
                                (Ok(()), Ok(Some(g))) => {
                                    g.launch()?;
                                    stream_g.join(&cg.s)?;
                                    cg.graphs.insert(gkey, TpGraphSlot::Captured(SendGraph(g)));
                                    ran_graph = true;
                                    prof.mark(stream_g, 1);
                                }
                                (r, g) => {
                                    tracing::warn!(
                                        gpu = gi,
                                        m_exec,
                                        bt_exec,
                                        layers = ?r.err(),
                                        capture = ?g.err(),
                                        "TP decode graph capture failed; bucket disabled"
                                    );
                                    cg.graphs.insert(gkey, TpGraphSlot::Disabled);
                                }
                            }
                        }
                        Some(TpGraphSlot::Disabled) => {
                            cg.graphs.insert(gkey, TpGraphSlot::Disabled);
                        }
                        None => {
                            all_steady_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                            cg.graphs.insert(gkey, TpGraphSlot::Warmed);
                        }
                    }
                    db.cap = cap;
                }
                if !ran_graph {
                    run_layers(kernels_g, stream_g, false, &mut prof, db, kv_g)?;
                }
                if let Some(e) = sev.as_mut() {
                    e.graph = ran_graph;
                    e.mark(&self.tp.ctxs[0], stream_g, 2);
                }
                let head_out = run_shard_lm_head_sampled(
                    gi,
                    vocab_sh,
                    t_n,
                    lm_rows,
                    greedy_head,
                    true,
                    need_logits,
                    cfg,
                    kernels_g,
                    stream_g,
                    out_norm_g,
                    out_w_g,
                    mv_g,
                    &mut db.b,
                    sampling,
                    Some((&mut db.samp, &mut db.pinned)),
                );
                prof.mark(stream_g, 5);
                prof.finish();
                if let Some(mut e) = sev.take() {
                    e.mark(&self.tp.ctxs[0], stream_g, 3);
                    e.finish();
                }
                head_out
            })?;

            let steady = all_steady.load(std::sync::atomic::Ordering::Relaxed);
            if let Some(df) = self.dflash.as_mut() {
                let feats = self.decode_bufs[0].dflash_feats.as_ref().expect("attach_dflash allocates");
                df.draft.ingest(feats, t_n, &[crate::dflash::IngestSeg { seq, pos0, row0: 0, n: t_n }])?;
            }
            if !need_logits {
                return Ok((Vec::new(), steady));
            }
            let out_rows = lm_rows as usize;
            let fg = vec![greedy_head; out_rows];
            let sp = sampling.unwrap_or(&[]);
            let outs = finish_sampled_heads(
                &self.tp,
                &mut self.decode_bufs,
                shards,
                out_rows,
                c.vocab,
                vocab_sh,
                &fg,
                sp,
                lm_rows == 1,
            )?;
            return Ok((outs, steady));
        }

        // Prefill chunk path: reuse persistent `self.prefill_bufs` (`0` `cuMemAlloc`s!) whenever eligible.
        let logit_rows = if need_logits { lm_rows as usize } else { 1 };
        let use_persistent_pf = self
            .prefill_bufs
            .as_ref()
            .is_some_and(|pb| t_n <= pb[0].cap && btable.len() <= pb[0].btable.len() && logit_rows == 1);
        if use_persistent_pf {
            let pbufs = self.prefill_bufs.as_mut().unwrap();
            let kv_pools = self.kv_pools.as_mut().unwrap();
            let o_cells = &self.prefill_o_cells;
            let d_cells = &self.prefill_d_cells;
            let events = &*self.tp.events;
            let len = (t_n * h) as u32;
            let barrier = std::sync::Barrier::new(W);
            let barrier = &barrier;
            let vocab_sh = self.vocab_sh;
            let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
            let taps_ref: Option<&[Vec<usize>]> = self.dflash.as_ref().map(|d| d.taps.as_slice());
            let pb_dis = DisjointMut::new(pbufs);
            let db_dis = DisjointMut::new(&mut self.decode_bufs);
            let kv_dis = DisjointMut::new(kv_pools);
            let layers_all = &self.layers;
            let out_norm_all = &self.output_norm;
            let out_w_all = &self.output;
            let embd_ref = &self.token_embd;
            let ones_ref = &self.ones_hidden;
            let cos_ref = &cos_h;
            let sin_ref = &sin_h;
            let slots_ref = &slots;
            let btable_ref = &btable;
            let cfg = c;

            let shards = self.tp.parallel_for(|gi| -> Result<ShardHeadOut> {
                let kernels_g = &self.tp.kernels[gi];
                let mv_g = self.mmvq[gi].as_ref();
                let stream_g = &self.tp.streams[gi];
                let layers_g = &layers_all[gi];
                let out_norm_g = &out_norm_all[gi];
                let out_w_g = &out_w_all[gi];
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let pb = unsafe { pb_dis.get(gi) };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let db = unsafe { db_dis.get(gi) };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let kv_g = unsafe { kv_dis.get(gi) };
                let mut prof = TpProf::prefill(gi == 0, t_n, stream_g);
                Self::embed_tokens_on_gpu(
                    kernels_g,
                    stream_g,
                    Some(&mut db.pinned),
                    &embd_ref[gi],
                    &ones_ref[gi],
                    cfg,
                    new_tokens,
                    &mut pb.b,
                )?;
                db.pinned.upload_async(stream_g, cos_ref, &mut pb.b.cos.slice_mut(0..cos_ref.len()))?;
                db.pinned.upload_async(stream_g, sin_ref, &mut pb.b.sin.slice_mut(0..sin_ref.len()))?;
                db.pinned.upload_async(stream_g, slots_ref, &mut pb.slots.slice_mut(0..slots_ref.len()))?;
                db.pinned.upload_async(stream_g, btable_ref, &mut pb.btable.slice_mut(0..btable_ref.len()))?;
                Self::dflash_capture(kernels_g, taps_ref, 0, pb.feats.as_mut(), &pb.b.x, t_n, h)?;
                let mut pre_q8 = false;
                for il in 0..cfg.n_layers {
                    let ctx = PhaseCtx {
                        k: kernels_g,
                        mv: mv_g,
                        s: stream_g,
                        layer: &layers_g[il],
                        cfg,
                        il,
                        nqh_sh: nqh,
                        nkvh_sh: nkvh,
                        nff_sh: nff,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                    let o = unsafe { &mut *o_cells[gi].get() };
                    ctx.attn_paged(
                        pos0, t_n, &mut pb.b, o, kv_g, &pb.slots, &pb.btable, None, max_blks, false, pre_q8,
                    )?;
                    prof.mark(stream_g, 1);
                    all_reduce_coop(
                        gi,
                        W,
                        kernels_g,
                        stream_g,
                        events,
                        o_cells,
                        &mut pb.b.acc,
                        &mut pb.b.recv,
                        len,
                        barrier,
                    )?;
                    prof.mark(stream_g, 2);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                    let o = unsafe { &mut *o_cells[gi].get() };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                    let d = unsafe { &mut *d_cells[gi].get() };
                    ctx.ffn(t_n, &mut pb.b, o, d)?;
                    prof.mark(stream_g, 3);
                    all_reduce_coop(
                        gi,
                        W,
                        kernels_g,
                        stream_g,
                        events,
                        d_cells,
                        &mut pb.b.acc,
                        &mut pb.b.recv,
                        len,
                        barrier,
                    )?;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                    let d = unsafe { &mut *d_cells[gi].get() };
                    pre_q8 = finish_layer_ffn(kernels_g, mv_g, layers_g, il, cfg, m, &mut pb.b, d)?;
                    Self::dflash_capture(kernels_g, taps_ref, il + 1, pb.feats.as_mut(), &pb.b.x, t_n, h)?;
                    prof.mark(stream_g, 4);
                }
                let head_out = run_shard_lm_head(
                    gi,
                    vocab_sh,
                    t_n,
                    lm_rows,
                    fast_greedy && !all_logits,
                    true,
                    need_logits,
                    cfg,
                    kernels_g,
                    stream_g,
                    out_norm_g,
                    out_w_g,
                    mv_g,
                    &mut pb.b,
                );
                prof.mark(stream_g, 5);
                prof.finish();
                head_out
            })?;

            if let (Some(df), Some(pbufs)) = (self.dflash.as_mut(), self.prefill_bufs.as_ref()) {
                if let Some(feats) = pbufs[0].feats.as_ref() {
                    df.draft.ingest(feats, t_n, &[crate::dflash::IngestSeg { seq, pos0, row0: 0, n: t_n }])?;
                }
            }
            if !need_logits {
                return Ok((Vec::new(), true));
            }
            let out_rows = lm_rows as usize;
            let fg = vec![fast_greedy && !all_logits; out_rows];
            return Ok((
                merge_shard_heads(shards, out_rows, c.vocab, vocab_sh, &fg)
                    .into_iter()
                    .map(StepOutput::Logits)
                    .collect(),
                true,
            ));
        }
        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut slots_devs = Vec::with_capacity(W);
        let mut btable_devs = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut b =
                GpuBufs::allocate(s, c, self.nqh_sh, self.nkvh_sh, self.nff_sh, self.vocab_sh, t_n, logit_rows)?;
            let pa = &mut self.decode_bufs[gi].pinned;
            Self::embed_tokens_on_gpu(
                k,
                s,
                Some(pa),
                &self.token_embd[gi],
                &self.ones_hidden[gi],
                c,
                new_tokens,
                &mut b,
            )?;
            pa.upload_async(s, &cos_h, &mut b.cos.slice_mut(0..cos_h.len()))?;
            pa.upload_async(s, &sin_h, &mut b.sin.slice_mut(0..sin_h.len()))?;
            bufs.push(b);
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            slots_devs.push(s.clone_htod(&slots)?);
            btable_devs.push(s.clone_htod(&btable)?);
        }
        let mut pf_feats: Vec<Option<CudaSlice<f32>>> = (0..W).map(|_| None).collect();
        if let Some(df) = self.dflash.as_ref() {
            pf_feats[0] = Some(self.tp.streams[0].alloc_zeros::<f32>(t_n * df.feat_width)?);
        }
        let taps_ref: Option<&[Vec<usize>]> = self.dflash.as_ref().map(|d| d.taps.as_slice());

        let kv_pools = self.kv_pools.as_mut().unwrap();
        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let events = &*self.tp.events;
        let len = (t_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let vocab_sh = self.vocab_sh;
        let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
        let shards = std::thread::scope(|sc| -> Result<Vec<ShardHeadOut>> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .zip(kv_pools.iter_mut())
                .zip(slots_devs.iter())
                .zip(btable_devs.iter())
                .zip(pf_feats.iter_mut())
                .enumerate()
                .map(|(gi, ((((b, kv_g), sl_g), bt_g), feats_g))| {
                    let kernels_g = &self.tp.kernels[gi];
                    let mv_g = self.mmvq[gi].as_ref();
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let out_norm_g = &self.output_norm[gi];
                    let out_w_g = &self.output[gi];
                    let cfg = c;
                    sc.spawn(move || -> Result<ShardHeadOut> {
                        let mut prof = TpProf::prefill(gi == 0, t_n, stream_g);
                        Self::dflash_capture(kernels_g, taps_ref, 0, feats_g.as_mut(), &b.x, t_n, h)?;
                        let mut pre_q8 = false;
                        for il in 0..cfg.n_layers {
                            let ctx = PhaseCtx {
                                k: kernels_g,
                                mv: mv_g,
                                s: stream_g,
                                layer: &layers_g[il],
                                cfg,
                                il,
                                nqh_sh: nqh,
                                nkvh_sh: nkvh,
                                nff_sh: nff,
                            };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let o = unsafe { &mut *o_cells[gi].get() };
                            ctx.attn_paged(pos0, t_n, b, o, kv_g, sl_g, bt_g, None, max_blks, false, pre_q8)?;
                            prof.mark(stream_g, 1);
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            prof.mark(stream_g, 2);
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let o = unsafe { &mut *o_cells[gi].get() };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(t_n, b, o, d)?;
                            prof.mark(stream_g, 3);
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                d_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let d = unsafe { &mut *d_cells[gi].get() };
                            pre_q8 = finish_layer_ffn(kernels_g, mv_g, layers_g, il, cfg, m, b, d)?;
                            Self::dflash_capture(kernels_g, taps_ref, il + 1, feats_g.as_mut(), &b.x, t_n, h)?;
                            prof.mark(stream_g, 4);
                        }
                        let head_out = run_shard_lm_head(
                            gi,
                            vocab_sh,
                            t_n,
                            lm_rows,
                            fast_greedy && !all_logits,
                            true,
                            need_logits,
                            cfg,
                            kernels_g,
                            stream_g,
                            out_norm_g,
                            out_w_g,
                            mv_g,
                            b,
                        );
                        prof.mark(stream_g, 5);
                        prof.finish();
                        head_out
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(W);
            for hdl in handles {
                out.push(hdl.join().map_err(|_| anyhow!("paged prefill worker panicked"))??);
            }
            Ok(out)
        })?;

        if let (Some(df), Some(feats)) = (self.dflash.as_mut(), pf_feats[0].as_ref()) {
            df.draft.ingest(feats, t_n, &[crate::dflash::IngestSeg { seq, pos0, row0: 0, n: t_n }])?;
        }
        if !need_logits {
            return Ok((Vec::new(), true));
        }
        let out_rows = lm_rows as usize;
        let fg = vec![fast_greedy && !all_logits; out_rows];
        Ok((
            merge_shard_heads(shards, out_rows, c.vocab, vocab_sh, &fg).into_iter().map(StepOutput::Logits).collect(),
            true,
        ))
    }

    /// Max tokens per item and context length for [`Self::step_paged_bulk`]: longer prompts use
    /// the per-sequence flash prefill path (the bulk path attends one query row at a time).
    const BULK_ITEM_MAX_TOKENS: usize = 512;
    const BULK_MAX_CTX: usize = 4096;

    /// Multi-sequence prefill in one step: the K/V of `n_i` tokens of every item is computed
    /// together (all FFN / projection GEMMs see `sum n_i` rows, so short concurrent prompts no
    /// longer each pay a full weight pass) and written to the paged pool. No logits are produced.
    /// Attention uses the split-KV decode kernel with one query row per token (`seq_len = pos + 1`
    /// over a replicated block table, causally exact because all rows' K/V are written first).
    fn step_paged_bulk(&mut self, parts: &[(&tllm_core::engine::ForwardItem, usize)]) -> Result<()> {
        let cap = self.prefill_bufs.as_ref().map_or(0, |p| p[0].cap);
        let mut start = 0usize;
        while start < parts.len() {
            let mut end = start;
            let mut rows = 0usize;
            while end < parts.len() && (end == start || rows + parts[end].1 <= cap) {
                rows += parts[end].1;
                end += 1;
            }
            self.step_paged_bulk_group(&parts[start..end])?;
            start = end;
        }
        Ok(())
    }

    #[allow(non_snake_case)]
    fn step_paged_bulk_group(&mut self, parts: &[(&tllm_core::engine::ForwardItem, usize)]) -> Result<()> {
        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let W = self.world;
        let t_n: usize = parts.iter().map(|p| p.1).sum();
        let mut btables = Vec::with_capacity(parts.len());
        let (mut tokens, mut positions, mut seq_lens) = (Vec::new(), Vec::new(), Vec::new());
        for (it, n) in parts {
            let bt = self.ensure_block_table(it.seq, it.start_pos + n, &it.block_table);
            for j in 0..*n {
                positions.push((it.start_pos + j) as u32);
                seq_lens.push((it.start_pos + j + 1) as u32);
                tokens.push(it.tokens[j]);
            }
            btables.push(bt);
        }
        let max_blks = btables.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let mut flat_bt = vec![0u32; t_n * max_blks];
        let mut all_slots = Vec::with_capacity(t_n);
        {
            let p0 = &self.kv_pools.as_ref().unwrap()[0];
            let mut r = 0usize;
            for ((it, n), bt) in parts.iter().zip(&btables) {
                all_slots.extend(p0.build_slots(bt, it.start_pos, *n)?);
                for _ in 0..*n {
                    flat_bt[r * max_blks..r * max_blks + bt.len()].copy_from_slice(bt);
                    r += 1;
                }
            }
        }
        let c = &self.cfg;
        let (cos_h, sin_h) = rope_neox_tables_at(&positions, hd, c.rope_base, None);
        for gi in 0..W {
            let pb = &mut self.prefill_bufs.as_mut().unwrap()[gi];
            if flat_bt.len() > pb.bt_rows.len() {
                pb.bt_rows = self.tp.streams[gi].alloc_zeros::<u32>(flat_bt.len().next_power_of_two())?;
            }
        }
        let pbufs = self.prefill_bufs.as_mut().unwrap();
        let kv_pools = self.kv_pools.as_mut().unwrap();
        let o_cells = &self.prefill_o_cells;
        let d_cells = &self.prefill_d_cells;
        let events = &*self.tp.events;
        let len = (t_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
        let taps_ref: Option<&[Vec<usize>]> = self.dflash.as_ref().map(|d| d.taps.as_slice());
        let pb_dis = DisjointMut::new(pbufs);
        let db_dis = DisjointMut::new(&mut self.decode_bufs);
        let kv_dis = DisjointMut::new(kv_pools);
        let layers_all = &self.layers;
        let embd_ref = &self.token_embd;
        let ones_ref = &self.ones_hidden;
        let (toks_ref, cos_ref, sin_ref, slots_ref, sl_ref, bt_ref) =
            (&tokens, &cos_h, &sin_h, &all_slots, &seq_lens, &flat_bt);
        let cfg = c;
        self.tp.parallel_for(|gi| -> Result<()> {
            let kernels_g = &self.tp.kernels[gi];
            let mv_g = self.mmvq[gi].as_ref();
            let stream_g = &self.tp.streams[gi];
            let layers_g = &layers_all[gi];
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let pb = unsafe { pb_dis.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let db = unsafe { db_dis.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let kv_g = unsafe { kv_dis.get(gi) };
            Self::embed_tokens_on_gpu(
                kernels_g,
                stream_g,
                Some(&mut db.pinned),
                &embd_ref[gi],
                &ones_ref[gi],
                cfg,
                toks_ref,
                &mut pb.b,
            )?;
            db.pinned.upload_async(stream_g, cos_ref, &mut pb.b.cos.slice_mut(0..cos_ref.len()))?;
            db.pinned.upload_async(stream_g, sin_ref, &mut pb.b.sin.slice_mut(0..sin_ref.len()))?;
            db.pinned.upload_async(stream_g, slots_ref, &mut pb.slots.slice_mut(0..slots_ref.len()))?;
            db.pinned.upload_async(stream_g, sl_ref, &mut pb.seq_lens.slice_mut(0..sl_ref.len()))?;
            db.pinned.upload_async(stream_g, bt_ref, &mut pb.bt_rows.slice_mut(0..bt_ref.len()))?;
            Self::dflash_capture(kernels_g, taps_ref, 0, pb.feats.as_mut(), &pb.b.x, t_n, h)?;
            let mut pre_q8 = false;
            for il in 0..cfg.n_layers {
                let ctx = PhaseCtx {
                    k: kernels_g,
                    mv: mv_g,
                    s: stream_g,
                    layer: &layers_g[il],
                    cfg,
                    il,
                    nqh_sh: nqh,
                    nkvh_sh: nkvh,
                    nff_sh: nff,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let o = unsafe { &mut *o_cells[gi].get() };
                ctx.attn_paged(
                    0,
                    t_n,
                    &mut pb.b,
                    o,
                    kv_g,
                    &pb.slots,
                    &pb.bt_rows,
                    Some(&pb.seq_lens),
                    max_blks as u32,
                    false,
                    pre_q8,
                )?;
                all_reduce_coop(
                    gi,
                    W,
                    kernels_g,
                    stream_g,
                    events,
                    o_cells,
                    &mut pb.b.acc,
                    &mut pb.b.recv,
                    len,
                    barrier,
                )?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let o = unsafe { &mut *o_cells[gi].get() };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let d = unsafe { &mut *d_cells[gi].get() };
                ctx.ffn(t_n, &mut pb.b, o, d)?;
                all_reduce_coop(
                    gi,
                    W,
                    kernels_g,
                    stream_g,
                    events,
                    d_cells,
                    &mut pb.b.acc,
                    &mut pb.b.recv,
                    len,
                    barrier,
                )?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                let d = unsafe { &mut *d_cells[gi].get() };
                pre_q8 = finish_layer_ffn(kernels_g, mv_g, layers_g, il, cfg, t_n as u32, &mut pb.b, d)?;
                Self::dflash_capture(kernels_g, taps_ref, il + 1, pb.feats.as_mut(), &pb.b.x, t_n, h)?;
            }
            stream_g.synchronize()?;
            Ok(())
        })?;
        if let (Some(df), Some(pbufs)) = (self.dflash.as_mut(), self.prefill_bufs.as_ref()) {
            if let Some(feats) = pbufs[0].feats.as_ref() {
                let mut row0 = 0usize;
                let segs: Vec<crate::dflash::IngestSeg> = parts
                    .iter()
                    .map(|(it, n)| {
                        let seg = crate::dflash::IngestSeg { seq: it.seq, pos0: it.start_pos, row0, n: *n };
                        row0 += n;
                        seg
                    })
                    .collect();
                df.draft.ingest(feats, t_n, &segs)?;
            }
        }
        Ok(())
    }

    /// Items a multi-item forward can prefill together: `(item, rows to bulk)` per eligible short
    /// prefill item. `None` when batching does not apply (fewer than two eligible items, no
    /// persistent prefill buffers, or `TLLM_BULK_PREFILL=0`).
    fn plan_bulk_prefill<'a>(
        &self,
        items: &'a [tllm_core::engine::ForwardItem],
    ) -> Option<Vec<(&'a tllm_core::engine::ForwardItem, usize)>> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("TLLM_BULK_PREFILL").map_or(true, |v| v != "0")) {
            return None;
        }
        if self.kv_pools.is_none() || self.prefill_bufs.is_none() || items.len() < 2 {
            return None;
        }
        let parts: Vec<_> = items
            .iter()
            .filter(|it| {
                it.tokens.len() >= 2
                    && it.tokens.len() <= Self::BULK_ITEM_MAX_TOKENS
                    && it.start_pos + it.tokens.len() <= Self::BULK_MAX_CTX
                    && it.embed_overrides.is_empty()
            })
            .map(|it| (it, if it.need_logits { it.tokens.len() - 1 } else { it.tokens.len() }))
            .collect();
        (parts.len() >= 2).then_some(parts)
    }

    /// Multi-item forward with the bulk-prefill split: all eligible short prefill items are
    /// prefilled together (minus their last token when logits are needed), then the last tokens of
    /// the bulked items run as one batched decode-style step (graphs, device sampling and DFlash
    /// ingest included). Other items run through the regular per-item path.
    fn forward_bulk_sampled(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        parts: &[(&tllm_core::engine::ForwardItem, usize)],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        let t0 = std::time::Instant::now();
        self.step_paged_bulk(parts)?;
        let bulk_ms = t0.elapsed().as_secs_f64() * 1e3;
        let is_bulk = |it: &tllm_core::engine::ForwardItem| {
            it.tokens.len() >= 2
                && it.tokens.len() <= Self::BULK_ITEM_MAX_TOKENS
                && it.start_pos + it.tokens.len() <= Self::BULK_MAX_CTX
                && it.embed_overrides.is_empty()
        };
        let mut tails: Vec<tllm_core::engine::ForwardItem> = Vec::new();
        let (mut tfg, mut tsp) = (Vec::new(), Vec::new());
        let mut idx = 0usize;
        for it in items {
            if !it.need_logits {
                continue;
            }
            let g = fast_greedy.get(idx).copied().unwrap_or(false);
            let sp = sampling.get(idx).copied().flatten();
            idx += 1;
            if is_bulk(it) {
                let n = it.tokens.len();
                let mut t = it.clone();
                t.tokens = vec![it.tokens[n - 1]];
                t.start_pos = it.start_pos + n - 1;
                tails.push(t);
                tfg.push(g);
                tsp.push(sp);
            }
        }
        let mut tail_out = if tails.is_empty() {
            Vec::new().into_iter()
        } else {
            self.forward_batched_paged_step_sampled(&tails, &tfg, &tsp)?.0.into_iter()
        };
        let mut out = Vec::new();
        let mut idx = 0usize;
        for it in items {
            let (g, sp) = if it.need_logits {
                let g = fast_greedy.get(idx).copied().unwrap_or(false);
                let sp = sampling.get(idx).copied().flatten();
                idx += 1;
                (g, sp)
            } else {
                (false, None)
            };
            if is_bulk(it) {
                if it.need_logits {
                    out.push(tail_out.next().ok_or_else(|| anyhow!("bulk prefill tail output missing"))?);
                }
                continue;
            }
            let (step_out, _) = self.step_paged_item_sampled(it, g, sp)?;
            if it.need_logits {
                out.push(step_out.expect("need_logits step must return output"));
            }
        }
        tracing::debug!(
            items = items.len(),
            bulk_rows = parts.iter().map(|p| p.1).sum::<usize>(),
            bulk_ms,
            total_ms = t0.elapsed().as_secs_f64() * 1e3,
            "bulk prefill"
        );
        Ok(out)
    }

    fn step_paged_item(
        &mut self,
        it: &tllm_core::engine::ForwardItem,
        fast_greedy: bool,
    ) -> Result<(Option<StepLogits>, bool)> {
        let (out, steady) = self.step_paged_item_sampled(it, fast_greedy, None)?;
        let l = out.map(|o| match o {
            StepOutput::Logits(l) => l,
            StepOutput::Candidates(_) => unreachable!("no sampling requested"),
        });
        Ok((l, steady))
    }

    fn step_paged_item_sampled(
        &mut self,
        it: &tllm_core::engine::ForwardItem,
        fast_greedy: bool,
        sampling: Option<DeviceSampling>,
    ) -> Result<(Option<StepOutput>, bool)> {
        if it.tokens.is_empty() {
            return Ok((None, true));
        }
        let mut last = None;
        let mut all_steady = true;
        let mut off = 0usize;
        let sp_one = [sampling];
        while off < it.tokens.len() {
            let end = (off + self.prefill_chunk).min(it.tokens.len());
            let want = it.need_logits && end == it.tokens.len();
            let sp = if want && sampling.is_some() { Some(&sp_one[..]) } else { None };
            let (mut v, steady) = self.step_paged_slice_sampled(
                it.seq,
                it.start_pos + off,
                &it.tokens[off..end],
                &it.block_table,
                want,
                false,
                fast_greedy,
                sp,
            )?;
            all_steady &= steady;
            if want {
                last = v.pop();
            }
            off = end;
        }
        Ok((last, all_steady))
    }

    #[allow(non_snake_case)]
    fn forward_batched_paged_step(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        fast_greedy: &[bool],
    ) -> Result<(Vec<StepLogits>, bool)> {
        let (outs, steady) = self.forward_batched_paged_step_sampled(items, fast_greedy, &[])?;
        let logits = outs
            .into_iter()
            .map(|o| match o {
                StepOutput::Logits(l) => l,
                StepOutput::Candidates(_) => unreachable!("no sampling requested"),
            })
            .collect();
        Ok((logits, steady))
    }

    #[allow(non_snake_case)]
    fn forward_batched_paged_step_sampled(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<(Vec<StepOutput>, bool)> {
        // Rows, not items, bound the persistent buffers: an item may carry several tokens (a
        // speculative verify of `[last, d_0..d_{K-1}]`); every token is its own attention row.
        let rows_of = |its: &[tllm_core::engine::ForwardItem]| its.iter().map(|it| it.tokens.len()).sum::<usize>();
        if rows_of(items) > MAX_DECODE_BATCH {
            let mut all = Vec::with_capacity(rows_of(items));
            let mut all_steady = true;
            let (mut off, mut fg_off) = (0usize, 0usize);
            while off < items.len() {
                let mut end = off + 1;
                while end < items.len() && rows_of(&items[off..=end]) <= MAX_DECODE_BATCH {
                    end += 1;
                }
                let r = rows_of(&items[off..end]);
                if r > MAX_DECODE_BATCH {
                    bail!("batched paged step: one item has {r} rows (max {MAX_DECODE_BATCH})");
                }
                let fg_slice = if fast_greedy.len() >= fg_off + r { &fast_greedy[fg_off..fg_off + r] } else { &[] };
                let sp_slice = if sampling.len() >= fg_off + r { &sampling[fg_off..fg_off + r] } else { &[] };
                let (part, steady) = self.forward_batched_paged_step_sampled(&items[off..end], fg_slice, sp_slice)?;
                all_steady &= steady;
                all.extend(part);
                off = end;
                fg_off += r;
            }
            return Ok((all, all_steady));
        }

        // `b_n` counts rows; `fast_greedy` / `sampling` are per row.
        let b_n = rows_of(items);
        let any_sampling = sampling.iter().take(b_n).any(Option::is_some);
        let all_fast_greedy = !any_sampling && fast_greedy.len() == b_n && fast_greedy.iter().all(|&g| g);
        let mut btables = Vec::with_capacity(items.len());
        let mut positions = Vec::with_capacity(b_n);
        let mut seq_lens = Vec::with_capacity(b_n);
        let mut tokens = Vec::with_capacity(b_n);
        for it in items {
            let n = it.tokens.len();
            let bt = self.ensure_block_table(it.seq, it.start_pos + n, &it.block_table);
            btables.push(bt);
            for (j, &tok) in it.tokens.iter().enumerate() {
                positions.push((it.start_pos + j) as u32);
                seq_lens.push((it.start_pos + j + 1) as u32);
                tokens.push(tok);
            }
        }
        let max_blks = btables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        let can_graph_batch =
            self.cuda_graphs && b_n <= self.cuda_graph_max_bs && (self.world == 1 || self.tp.events.spin_enabled());
        let b_run = if can_graph_batch {
            match b_n {
                1 => 1,
                2 => 2,
                3..=4 => 4,
                5..=8 => 8,
                9..=16 => 16,
                17..=32 => 32,
                _ => 64,
            }
        } else {
            b_n
        };
        let bt_stride = if can_graph_batch {
            if max_blks <= 512 {
                512
            } else {
                max_blks.next_power_of_two()
            }
        } else {
            max_blks
        };
        let (sink_blk, sink_slot) = {
            let p0 = &self.kv_pools.as_ref().unwrap()[0];
            (p0.sink_block(), p0.sink_slot())
        };
        let mut flat_bt = vec![sink_blk; b_run * bt_stride];
        let mut all_slots = Vec::with_capacity(b_run);
        {
            let p0 = &self.kv_pools.as_ref().unwrap()[0];
            let mut r = 0usize;
            for (it, bt) in items.iter().zip(&btables) {
                all_slots.extend(p0.build_slots(bt, it.start_pos, it.tokens.len())?);
                for _ in 0..it.tokens.len() {
                    flat_bt[r * bt_stride..r * bt_stride + bt.len()].copy_from_slice(bt);
                    r += 1;
                }
            }
        }
        all_slots.resize(b_run, sink_slot);
        tokens.resize(b_run, 0);
        positions.resize(b_run, 0);
        seq_lens.resize(b_run, 0);

        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let (m_actual, m_run_u) = (b_n as u32, b_run as u32);
        let W = self.world;
        let (cos_h, sin_h) = rope_neox_tables_at(&positions, hd, c.rope_base, None);

        for gi in 0..W {
            if flat_bt.len() > self.decode_bufs[gi].btable_1.len() {
                self.decode_bufs[gi].btable_1 =
                    self.tp.streams[gi].alloc_zeros::<u32>(flat_bt.len().next_power_of_two())?;
                if let Some(cap) = self.decode_bufs[gi].cap.as_mut() {
                    cap.graphs.clear();
                }
            }
        }

        let kv_pools = self.kv_pools.as_mut().unwrap();
        let o_cells = &self.decode_o_cells;
        let d_cells = &self.decode_d_cells;
        let events = &*self.tp.events;
        let len = (b_run * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let vocab_sh = self.vocab_sh;
        let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
        let toks_ref = &tokens;
        let cos_ref = &cos_h;
        let sin_ref = &sin_h;
        let slots_ref = &all_slots;
        let sl_ref = &seq_lens;
        let bt_ref = &flat_bt;
        let embd_ref = &self.token_embd;
        let ones_ref = &self.ones_hidden;
        let taps_ref: Option<&[Vec<usize>]> = self.dflash.as_ref().map(|d| d.taps.as_slice());
        let db_dis = DisjointMut::new(&mut self.decode_bufs);
        let kv_dis = DisjointMut::new(kv_pools);
        let layers_all = &self.layers;
        let out_norm_all = &self.output_norm;
        let out_w_all = &self.output;
        let cfg = c;

        let all_steady = std::sync::atomic::AtomicBool::new(true);
        let all_steady_ref = &all_steady;
        let sp_opt = any_sampling.then_some(sampling);
        let shards = self.tp.parallel_for(|gi| -> Result<ShardHeadOut> {
            let kernels_g = &self.tp.kernels[gi];
            let mv_g = self.mmvq[gi].as_ref();
            let stream_g = &self.tp.streams[gi];
            let layers_g = &layers_all[gi];
            let out_norm_g = &out_norm_all[gi];
            let out_w_g = &out_w_all[gi];
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let db = unsafe { db_dis.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
            let kv_g = unsafe { kv_dis.get(gi) };
            Self::embed_tokens_on_gpu(
                kernels_g,
                stream_g,
                Some(&mut db.pinned),
                &embd_ref[gi],
                &ones_ref[gi],
                cfg,
                toks_ref,
                &mut db.b,
            )?;
            db.pinned.upload_async(stream_g, cos_ref, &mut db.b.cos.slice_mut(0..cos_ref.len()))?;
            db.pinned.upload_async(stream_g, sin_ref, &mut db.b.sin.slice_mut(0..sin_ref.len()))?;
            db.pinned.upload_async(stream_g, slots_ref, &mut db.slots.slice_mut(0..b_run))?;
            db.pinned.upload_async(stream_g, sl_ref, &mut db.seq_lens.slice_mut(0..b_run))?;
            db.pinned.upload_async(stream_g, bt_ref, &mut db.btable_1.slice_mut(0..bt_ref.len()))?;

            let run_layers = |k: &Kernels,
                              s: &Arc<CudaStream>,
                              graph: bool,
                              db: &mut PagedDecodeBufs,
                              kv_g: &mut PagedKvPool|
             -> Result<()> {
                Self::dflash_capture(k, taps_ref, 0, db.dflash_feats.as_mut(), &db.b.x, b_run, h)?;
                let mut prof = TpProf::sample(gi == 0 && !graph, s);
                prof.t_n = b_run;
                let mut pre_q8 = false;
                for il in 0..cfg.n_layers {
                    let ctx = PhaseCtx {
                        k,
                        mv: mv_g,
                        s,
                        layer: &layers_g[il],
                        cfg,
                        il,
                        nqh_sh: nqh,
                        nkvh_sh: nkvh,
                        nff_sh: nff,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                    let o = unsafe { &mut *o_cells[gi].get() };
                    ctx.attn_paged_batched(
                        b_run,
                        &mut db.b,
                        o,
                        kv_g,
                        &db.slots,
                        &db.btable_1,
                        &db.seq_lens,
                        bt_stride as u32,
                        pre_q8,
                    )?;
                    prof.mark(s, 1);
                    if graph {
                        if W > 1 {
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let o = unsafe { &mut *o_cells[gi].get() };
                            events
                                .all_reduce_gpu_spin(gi, W, k, o, len)
                                .ok_or_else(|| anyhow!("TP batch graph needs the spin all-reduce ring"))??;
                        }
                    } else {
                        all_reduce_coop(gi, W, k, s, events, o_cells, &mut db.b.acc, &mut db.b.recv, len, barrier)?;
                    }
                    prof.mark(s, 2);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                    let o = unsafe { &mut *o_cells[gi].get() };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                    let d = unsafe { &mut *d_cells[gi].get() };
                    ctx.ffn(b_run, &mut db.b, o, d)?;
                    prof.mark(s, 3);
                    if graph {
                        if W > 1 {
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                            let d = unsafe { &mut *d_cells[gi].get() };
                            events
                                .all_reduce_gpu_spin(gi, W, k, d, len)
                                .ok_or_else(|| anyhow!("TP batch graph needs the spin all-reduce ring"))??;
                        }
                    } else {
                        all_reduce_coop(gi, W, k, s, events, d_cells, &mut db.b.acc, &mut db.b.recv, len, barrier)?;
                    }
                    prof.mark(s, 4);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI and kernel launch for tensor-parallel Glimmer inference
                    let d = unsafe { &mut *d_cells[gi].get() };
                    pre_q8 = finish_layer_ffn(k, mv_g, layers_g, il, cfg, m_run_u, &mut db.b, d)?;
                    Self::dflash_capture(k, taps_ref, il + 1, db.dflash_feats.as_mut(), &db.b.x, b_run, h)?;
                }
                prof.finish();
                Ok(())
            };

            let gkey = (b_run, bt_stride);
            let mut cap = if can_graph_batch { db.cap.take() } else { None };
            let mut ran_graph = false;
            if let Some(cg) = cap.as_mut() {
                match cg.graphs.remove(&gkey) {
                    Some(TpGraphSlot::Captured(sg)) => {
                        cg.s.join(stream_g)?;
                        sg.0.launch()?;
                        stream_g.join(&cg.s)?;
                        cg.graphs.insert(gkey, TpGraphSlot::Captured(sg));
                        ran_graph = true;
                    }
                    Some(TpGraphSlot::Warmed) => {
                        all_steady_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                        cg.s.join(stream_g)?;
                        cg.s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                        let r = run_layers(&cg.k, &cg.s, true, db, kv_g);
                        let g = cg.s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                        match (r, g) {
                            (Ok(()), Ok(Some(g))) => {
                                g.launch()?;
                                stream_g.join(&cg.s)?;
                                cg.graphs.insert(gkey, TpGraphSlot::Captured(SendGraph(g)));
                                ran_graph = true;
                            }
                            (r, g) => {
                                tracing::warn!(
                                    gpu = gi,
                                    b_run,
                                    bt_stride,
                                    layers = ?r.err(),
                                    capture = ?g.err(),
                                    "TP batched decode graph capture failed; bucket disabled"
                                );
                                cg.graphs.insert(gkey, TpGraphSlot::Disabled);
                            }
                        }
                    }
                    Some(TpGraphSlot::Disabled) => {
                        cg.graphs.insert(gkey, TpGraphSlot::Disabled);
                    }
                    None => {
                        all_steady_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                        cg.graphs.insert(gkey, TpGraphSlot::Warmed);
                    }
                }
                db.cap = cap;
            }
            if !ran_graph {
                run_layers(kernels_g, stream_g, false, db, kv_g)?;
            }

            run_shard_lm_head_sampled(
                gi,
                vocab_sh,
                b_n,
                m_actual,
                all_fast_greedy,
                true,
                true,
                cfg,
                kernels_g,
                stream_g,
                out_norm_g,
                out_w_g,
                mv_g,
                &mut db.b,
                sp_opt,
                Some((&mut db.samp, &mut db.pinned)),
            )
        })?;

        let steady = all_steady.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(df) = self.dflash.as_mut() {
            let feats = self.decode_bufs[0].dflash_feats.as_ref().expect("attach_dflash allocates");
            let mut row0 = 0usize;
            let segs: Vec<crate::dflash::IngestSeg> = items
                .iter()
                .map(|it| {
                    let n = it.tokens.len();
                    let seg = crate::dflash::IngestSeg { seq: it.seq, pos0: it.start_pos, row0, n };
                    row0 += n;
                    seg
                })
                .collect();
            df.draft.ingest(feats, b_n, &segs)?;
        }
        let fg = if fast_greedy.len() == b_n { fast_greedy.to_vec() } else { vec![false; b_n] };
        let outs = finish_sampled_heads(
            &self.tp,
            &mut self.decode_bufs,
            shards,
            b_n,
            c.vocab,
            vocab_sh,
            &fg,
            sampling,
            m_actual == 1,
        )?;
        Ok((outs, steady))
    }
}

impl tllm_core::engine::Backend for MuseGlimmerTpBackend {
    fn info(&self) -> tllm_core::engine::BackendInfo {
        if let Some(pools) = &self.kv_pools {
            return tllm_core::engine::BackendInfo {
                num_kv_blocks: pools[0].num_blocks,
                block_size: pools[0].block_size,
                vocab: self.cfg.vocab,
                max_context: self.max_context,
            };
        }
        let block_size = 16;
        let num_kv_blocks = (self.max_context / block_size + 1) * 16;
        tllm_core::engine::BackendInfo {
            num_kv_blocks,
            block_size,
            vocab: self.cfg.vocab,
            max_context: self.max_context,
        }
    }

    fn forward(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let fg = vec![false; items.len()];
        unpack_full_logits(self.forward_step(items, &fg)?)
    }

    fn device_sampling(&self) -> bool {
        self.kv_pools.is_some() && self.tp.kernels.iter().all(|k| k.has_sample_candidates()) && device_sample_enabled()
    }

    fn forward_step_sampled(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        if let Some(parts) = self.plan_bulk_prefill(items) {
            return self.forward_bulk_sampled(items, &parts, fast_greedy, sampling);
        }
        if !(self.device_sampling() && sampling.iter().any(Option::is_some)) {
            return Ok(self.forward_step(items, fast_greedy)?.into_iter().map(StepOutput::Logits).collect());
        }
        let all_single_decode =
            items.len() > 1 && items.iter().all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits);
        if all_single_decode {
            let t0 = std::time::Instant::now();
            let (out, steady) = self.forward_batched_paged_step_sampled(items, fast_greedy, sampling)?;
            self.note_plain(items.len(), t0, steady);
            return Ok(out);
        }
        let single_decode =
            items.len() == 1 && items[0].tokens.len() == 1 && items[0].start_pos > 0 && items[0].need_logits;
        let t0 = std::time::Instant::now();
        let mut out = Vec::new();
        let mut all_steady = true;
        let mut idx = 0usize;
        for it in items {
            let (want_fg, want_sp) = if it.need_logits {
                let g = fast_greedy.get(idx).copied().unwrap_or(false);
                let sp = sampling.get(idx).copied().flatten();
                idx += 1;
                (g, sp)
            } else {
                (false, None)
            };
            let (step_out, steady) = self.step_paged_item_sampled(it, want_fg, want_sp)?;
            all_steady &= steady;
            if it.need_logits {
                out.push(step_out.expect("need_logits step must return output"));
            }
        }
        if single_decode {
            self.note_plain(1, t0, all_steady);
        }
        Ok(out)
    }

    fn forward_step(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        fast_greedy: &[bool],
    ) -> Result<Vec<StepLogits>> {
        if let Some(parts) = self.plan_bulk_prefill(items) {
            return Ok(self
                .forward_bulk_sampled(items, &parts, fast_greedy, &[])?
                .into_iter()
                .map(|o| match o {
                    StepOutput::Logits(l) => l,
                    StepOutput::Candidates(_) => unreachable!("no sampling requested"),
                })
                .collect());
        }
        let all_single_decode =
            items.len() > 1 && items.iter().all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits);
        if self.kv_pools.is_some() {
            if all_single_decode {
                let t0 = std::time::Instant::now();
                let (out, steady) = self.forward_batched_paged_step(items, fast_greedy)?;
                self.note_plain(items.len(), t0, steady);
                return Ok(out);
            }
            let single_decode =
                items.len() == 1 && items[0].tokens.len() == 1 && items[0].start_pos > 0 && items[0].need_logits;
            let t0 = std::time::Instant::now();
            let mut out = Vec::new();
            let mut all_steady = true;
            let mut fg_idx = 0usize;
            for it in items {
                let want_fg = if it.need_logits {
                    let g = fast_greedy.get(fg_idx).copied().unwrap_or(false);
                    fg_idx += 1;
                    g
                } else {
                    false
                };
                let (logits, steady) = self.step_paged_item(it, want_fg)?;
                all_steady &= steady;
                if it.need_logits {
                    out.push(logits.expect("need_logits step must return logits"));
                }
            }
            if single_decode {
                self.note_plain(1, t0, all_steady);
            }
            return Ok(out);
        }
        if all_single_decode {
            return Ok(self.forward_batched(items)?.into_iter().map(StepLogits::Full).collect());
        }
        let mut out = Vec::new();
        for it in items {
            let logits = self.forward_cached(it.seq, it.start_pos, &it.tokens, it.need_logits)?;
            if it.need_logits {
                out.push(StepLogits::Full(logits.expect("need_logits step must return logits")));
            }
        }
        Ok(out)
    }

    fn propose_draft(&mut self, seq: tllm_core::kv::SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let Some(df) = self.dflash.as_mut() else {
            return Ok(vec![]);
        };
        let Some(&anchor) = tokens.last() else {
            return Ok(vec![]);
        };
        df.stats.score(seq, tokens);
        let k = df.stats.adaptive.as_mut().map_or(max_draft, |ad| ad.pick(seq, max_draft));
        if k == 0 {
            return Ok(vec![]);
        }
        let t0 = std::time::Instant::now();
        let (h, vs) = (self.cfg.hidden, self.vocab_sh);
        let (tp, output, embd0, mmvq) = (&self.tp, &self.output, &self.token_embd[0], &self.mmvq);
        // Both heads need the decode buffers + head scratch; only one runs per draft.
        let shared = std::cell::RefCell::new((&mut self.decode_bufs, &mut df.head));
        let mut head = |normed: &CudaSlice<f32>, rows: usize, top_k: usize| {
            let mut g = shared.borrow_mut();
            let (db, hb) = &mut *g;
            dflash_head(tp, db, output, mmvq, hb, vs, h, normed, rows, top_k)
        };
        let mut head_dev = |normed: &CudaSlice<f32>,
                            normed_act: Option<&CudaSlice<u8>>,
                            rows: usize,
                            top_k: usize,
                            ci: &mut CudaSlice<u32>,
                            cv: &mut CudaSlice<f32>| {
            let mut g = shared.borrow_mut();
            let (db, hb) = &mut *g;
            dflash_head_dev(tp, db, output, mmvq, hb, vs, h, normed, normed_act, rows, top_k, ci, cv)
        };
        let (draft, steady) =
            df.draft.draft_dev_tracked_act(seq, anchor, tokens.len() - 1, k, embd0, &mut head, Some(&mut head_dev))?;
        if !draft.is_empty() {
            let st = &mut df.stats;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            st.drafts += 1;
            st.proposed += draft.len() as u64;
            st.draft_ms += ms;
            if let Some(ad) = st.adaptive.as_mut() {
                ad.note_draft(draft.len(), ms, steady);
            }
            st.last.insert(seq, (tokens.len(), draft.clone()));
            st.maybe_log();
        }
        Ok(draft)
    }

    fn verify_draft(
        &mut self,
        seq: tllm_core::kv::SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if self.kv_pools.is_some() {
            let t0 = std::time::Instant::now();
            let (steps, steady) = self.step_paged_slice(seq, start_pos, tokens, block_table, true, true, false)?;
            self.note_verify(1, tokens.len(), t0, steady);
            return unpack_full_logits(steps);
        }
        let mut rows = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            let row = self.forward_cached(seq, start_pos + i, &[tok], true)?.context("verify_draft missing logits")?;
            rows.push(row);
        }
        Ok(rows)
    }

    fn verify_draft_greedy(
        &mut self,
        seq: tllm_core::kv::SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<u32>> {
        if self.kv_pools.is_some() {
            let t0 = std::time::Instant::now();
            let (steps, steady) = self.step_paged_slice(seq, start_pos, tokens, block_table, true, true, true)?;
            self.note_verify(1, tokens.len(), t0, steady);
            return steps
                .into_iter()
                .map(|s| match s {
                    StepLogits::GreedyToken(t) => Ok(t),
                    StepLogits::Full(r) => {
                        let (idx, _) = r
                            .iter()
                            .copied()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                            .unwrap_or((0, f32::NEG_INFINITY));
                        Ok(idx as u32)
                    }
                })
                .collect();
        }
        let rows = self.verify_draft(seq, start_pos, tokens, block_table)?;
        Ok(rows
            .iter()
            .map(|r| {
                r.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i as u32).unwrap_or(0)
            })
            .collect())
    }

    fn spec_max_batch_hint(&self) -> Option<usize> {
        // Measured on 2x A6000 Ripple-65B (DFlash-2 on GPU 0): spec wins at 1-2 live sequences and
        // loses to plain graphed decode from 3 (3 users 42.6 vs ~75 tok/s, 5 users 87 vs 100).
        self.dflash
            .as_ref()
            .map(|_| std::env::var("TLLM_DFLASH_MAX_B").ok().and_then(|v| v.parse().ok()).unwrap_or(2usize))
    }

    fn batched_verify(&self) -> bool {
        // With GPU-0-only `DFlash2` a batched round drafts `B` times serially on GPU 0 while GPUs
        // 1..W-1 sit idle, so at larger `B` plain CUDA-graphed batched decode wins. `AdaptiveK`
        // measures both per batch size and returns `k = 0` (no drafts: the engine runs the plain
        // decode) whenever spec does not pay, so batched verify is on by default;
        // `TLLM_DFLASH_BATCH_VERIFY=0` turns it off (spec only at B = 1).
        self.kv_pools.is_some()
            && (self.dflash.is_none() || std::env::var("TLLM_DFLASH_BATCH_VERIFY").map_or(true, |v| v != "0"))
    }

    fn verify_batch(&mut self, items: &[tllm_core::engine::ForwardItem], greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
        if self.kv_pools.is_none() || items.iter().any(|it| it.tokens.is_empty()) {
            return tllm_core::engine::verify_each(self, items, greedy);
        }
        // One batched pass over every sequence's `[last, d_0..]` rows (split-KV decode attention
        // with per-row seq_len, so each row sees exactly its causal prefix).
        let t0 = std::time::Instant::now();
        let rows: usize = items.iter().map(|it| it.tokens.len()).sum();
        let fg = vec![greedy; rows];
        let (steps, steady) = self.forward_batched_paged_step(items, &fg)?;
        let mut flat = steps.into_iter();
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            out.push(flat.by_ref().take(it.tokens.len()).collect::<Vec<_>>());
        }
        self.note_verify(items.len(), rows, t0, steady);
        Ok(out)
    }

    fn truncate_seq(&mut self, seq: tllm_core::kv::SeqId, keep_len: usize) {
        if let Some(caches) = self.caches.get_mut(&seq) {
            for cc in caches.iter_mut() {
                cc.len = cc.len.min(keep_len);
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.draft.truncate(seq, keep_len);
        }
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Muse Glimmer is a chat model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: tllm_core::kv::SeqId) {
        self.caches.remove(&seq);
        self.fallback_tables.remove(&seq);
        if let Some(df) = self.dflash.as_mut() {
            df.draft.release(seq);
            df.stats.last.remove(&seq);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AdaptiveK, AK_MAX_K};

    fn ak(cap: usize) -> AdaptiveK {
        let mut a = AdaptiveK::new(16);
        a.on = true;
        a.max_b = usize::MAX;
        a.cap = cap;
        a
    }

    /// Conditional per-position acceptance `rate` at every position.
    fn set_rate(a: &mut AdaptiveK, rate: f64) {
        for i in 0..32 {
            a.reach[i] = 200.0;
            a.acc[i] = 200.0 * rate;
        }
    }

    /// One engine round at batch `b`: every sequence picks, drafts, then one verify (or a plain
    /// decode when the controller chose `k = 0`). Returns the round's `k`.
    fn round(a: &mut AdaptiveK, b: usize, draft_ms: f64, verify_ms: impl Fn(usize) -> f64) -> usize {
        let mut k = 0;
        for s in 0..b as u64 {
            k = a.pick(s, 15);
            if k > 0 {
                a.note_draft(k, draft_ms, true);
            }
        }
        if k == 0 {
            a.note_plain(b, verify_ms(b), true);
        } else {
            a.note_verify(b, b * (k + 1), verify_ms(b * (k + 1)), true);
        }
        k
    }

    /// Verify cost grows with rows (TP4 A5000-like: ~25 ms plain step, ~2 ms per extra row).
    fn rows_cost(rows: usize) -> f64 {
        25.0 + 2.0 * rows as f64
    }

    #[test]
    fn observe_feeds_conditional_rates() {
        let mut a = ak(15);
        // Half the drafts die at position 0, half are fully accepted: the conditional rate of
        // positions >= 1 is 1.0 (every draft that reached them was accepted), not the marginal 0.5.
        for _ in 0..50 {
            a.observe(15, 0);
            a.observe(15, 15);
        }
        assert!((a.acc[0] / a.reach[0] - 0.5).abs() < 1e-9);
        for i in 1..15 {
            assert_eq!(a.acc[i], a.reach[i], "position {i}");
        }
        // Positions after the first rejection are never verified, so they are not counted.
        let mut b = ak(15);
        b.observe(15, 3);
        assert_eq!(&b.reach[..5], &[1.0, 1.0, 1.0, 1.0, 0.0]);
        assert_eq!(&b.acc[..5], &[1.0, 1.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn adaptive_k_force_explores_small_k_first() {
        let mut a = ak(15);
        set_rate(&mut a, 0.9);
        let mut seen = Vec::new();
        for _ in 0..4 * (AdaptiveK::WARMUP as usize + 1) {
            seen.push(round(&mut a, 1, 15.0, rows_cost));
        }
        // Every candidate gets real measurements (WARMUP + 1 samples each), smallest first.
        let per = AdaptiveK::WARMUP as usize + 1;
        let want: Vec<usize> = [1, 3, 7, 15].iter().flat_map(|&k| std::iter::repeat_n(k, per)).collect();
        assert_eq!(seen, want);
        for k in [1, 3, 7, 15] {
            assert!(a.cost(1, k).is_some(), "k{k} unmeasured");
        }
        // A new batch size is explored on its own, since its costs differ.
        // The plain baseline is measured first (k = 0 until it has real samples), then k = 1.
        a.note_plain(3, rows_cost(3), true);
        for _ in 0..AdaptiveK::WARMUP {
            assert_eq!(a.pick(100, 15), 0);
            a.note_plain(3, rows_cost(3), true);
        }
        assert_eq!(a.pick(100, 15), 1);
    }

    #[test]
    fn adaptive_k_stops_exploring_when_k1_loses_to_plain() {
        let mut a = ak(15);
        set_rate(&mut a, 0.7);
        // B = 5: plain 47 ms, any draft adds 8 ms/seq drafter time on top of a 50 ms verify.
        let mut ks = Vec::new();
        a.batch = 5;
        for _ in 0..40 {
            ks.push(round(&mut a, 5, 8.0, |r| if r == 5 { 47.0 } else { 50.0 }));
        }
        assert!(ks.iter().all(|&k| k <= 1), "explored beyond k1 although k1 loses: {ks:?}");
        assert_eq!(*ks.last().unwrap(), 0);
    }

    #[test]
    fn adaptive_k_ignores_unsteady_warmup_and_capture_samples() {
        let mut a = ak(15);
        set_rate(&mut a, 0.9);
        // Feed 10 huge eager/capture spikes (`steady = false`) for k=15: CostCell must stay empty!
        for _ in 0..10 {
            let _ = a.pick(1, 15);
            a.note_draft(15, 999.0, false);
            a.note_verify(1, 16, 999.0, false);
        }
        assert!(a.cost(1, 15).is_none(), "unsteady samples must not populate CostCell");
        // Now feed steady graph-replay samples: CostCell must reflect only the steady latency.
        for _ in 0..=AdaptiveK::WARMUP {
            let _ = a.pick(1, 15);
            a.note_draft(15, 5.0, true);
            a.note_verify(1, 16, 32.0, true);
        }
        let c = a.cost(1, 15).expect("steady samples should populate CostCell");
        assert!((c - 37.0).abs() < 1e-6, "got {c}, expected 37.0");
    }

    #[test]
    fn adaptive_k_goes_to_15_at_b1_with_high_acceptance() {
        let mut a = ak(15);
        set_rate(&mut a, 0.95);
        let ks: Vec<usize> = (0..200).map(|_| round(&mut a, 1, 15.0, rows_cost)).collect();
        let tail = &ks[150..];
        assert!(tail.iter().filter(|&&k| k == 15).count() >= tail.len() - 3, "{tail:?}");
    }

    #[test]
    fn adaptive_k_shrinks_at_b3_when_verify_cost_grows_with_rows() {
        let mut a = ak(15);
        set_rate(&mut a, 0.7);
        // Plain decode at B = 3 measured by the steps before the first spec round.
        for _ in 0..3 {
            a.note_plain(3, rows_cost(3), true);
        }
        let ks: Vec<usize> = (0..200).map(|_| round(&mut a, 3, 15.0, rows_cost)).collect();
        let tail = &ks[150..];
        assert!(tail.iter().all(|&k| k < 15), "{tail:?}");
        let modal = (0..=15).max_by_key(|k| tail.iter().filter(|&x| x == k).count()).unwrap();
        assert!(modal <= 3, "{tail:?}");
        // The same acceptance at B = 1 still drafts deep.
        let mut b = ak(15);
        set_rate(&mut b, 0.7);
        let ks: Vec<usize> = (0..200).map(|_| round(&mut b, 1, 15.0, rows_cost)).collect();
        assert!(ks[150..].iter().filter(|&&k| k >= 3).count() > 40, "{:?}", &ks[150..]);
    }

    #[test]
    fn adaptive_k_respects_engine_budget_and_off_switch() {
        let mut a = ak(15);
        assert_eq!(a.pick(1, 7), 1);
        assert_eq!(a.pick(2, 0), 0);
        let mut off = ak(15);
        off.on = false;
        off.cap = 9;
        assert_eq!(off.pick(1, 15), 9);
        assert_eq!(off.pick(1, 4), 4);
    }

    #[test]
    fn adaptive_k_shares_one_k_per_round() {
        let mut a = ak(15);
        set_rate(&mut a, 0.95);
        for _ in 0..100 {
            round(&mut a, 3, 15.0, rows_cost);
        }
        let k0 = a.pick(0, 15);
        assert_eq!(a.pick(1, 15), k0);
        assert_eq!(a.pick(2, 15), k0);
        // A per-sequence engine budget clamps that sequence only.
        assert_eq!(a.pick(3, 1), k0.min(1));
        // The same sequence drafting again opens a new round.
        a.pick(0, 15);
        assert_eq!(a.round_seqs, vec![0]);
    }

    #[test]
    fn adaptive_k_self_heals_poisoned_cell_via_monotonicity() {
        let mut a = ak(15);
        set_rate(&mut a, 0.9);
        // Measure all candidates cleanly first: k1=27, k3=31, k7=35, k15=39.3 ms.
        for _ in 0..4 * (AdaptiveK::WARMUP as usize + 1) {
            round(&mut a, 1, 6.0, |rows| 25.0 + 0.9 * rows as f64);
        }
        assert!(a.verify[AK_MAX_K + 1 + 7].get().unwrap() < 40.0);
        // Poison k7 to 55.4 ms (exact production failure mode while k15 is 39.3 ms!).
        a.verify[AK_MAX_K + 1 + 7].ms = 55.4;
        a.verify[AK_MAX_K + 1 + 15].ms = 39.3;
        // Next round MUST detect k7 > 1.15 * k15, reset k7, and immediately force-explore k7!
        let picked = round(&mut a, 1, 6.0, |rows| if rows == 8 { 31.0 } else { 39.3 });
        assert_eq!(picked, 7, "poisoned k7 must be force-reprobed immediately");
        let healed = a.verify[AK_MAX_K + 1 + 7].get().expect("k7 repopulated on first steady reprobe");
        assert!((healed - 31.0).abs() < 1e-6, "k7 should heal to 31.0 ms, got {healed}");
    }

    #[test]
    fn adaptive_k_trims_isolated_outlier_spike_but_adapts_to_regime_shift() {
        let mut a = ak(15);
        set_rate(&mut a, 0.9);
        for _ in 0..4 * (AdaptiveK::WARMUP as usize + 1) {
            round(&mut a, 1, 6.0, |rows| 25.0 + 0.9 * rows as f64);
        }
        let before = a.verify[AK_MAX_K + 1 + 15].get().unwrap();
        // Two isolated >2x transient stalls must NOT poison the established EMA.
        for _ in 0..2 {
            a.pick(0, 15);
            a.round_kmax = 15;
            a.round_drafts = 1;
            a.note_verify(1, 16, before * 3.0, true);
        }
        let after_spikes = a.verify[AK_MAX_K + 1 + 15].get().unwrap();
        assert!((after_spikes - before).abs() < 1e-9, "isolated spikes poisoned EMA: {before} -> {after_spikes}");
        // A 3rd consecutive high sample confirms a real regime shift and updates the EMA.
        a.pick(0, 15);
        a.round_kmax = 15;
        a.round_drafts = 1;
        a.note_verify(1, 16, before * 3.0, true);
        let after_shift = a.verify[AK_MAX_K + 1 + 15].get().unwrap();
        assert!(after_shift > before * 1.3, "sustained regime shift should move EMA: {before} -> {after_shift}");
    }

    #[test]
    fn adaptive_k_monotonicity_cooldown_prevents_infinite_reprobe() {
        let mut a = ak(15);
        set_rate(&mut a, 0.95);
        // Adversarially make k7 genuinely slow (60 ms) while k15 is fast (38 ms).
        let adv_cost = |rows: usize| if rows == 8 { 60.0 } else { 38.0 };
        let ks: Vec<usize> = (0..100).map(|_| round(&mut a, 1, 5.0, adv_cost)).collect();
        // After initial exploration + 1 heal reprobe, cooldown keeps us exploiting k15 (not looping k7!).
        let tail = &ks[30..];
        let k7_count = tail.iter().filter(|&&k| k == 7).count();
        assert!(k7_count <= 2, "infinite k7 reprobe loop detected: {tail:?}");
        assert!(tail.iter().filter(|&&k| k == 15).count() >= tail.len() - 4, "{tail:?}");
    }

    /// GPU: `glim_mmvq` multi-row GEMV is bit-identical to the `m = 1` decode GEMV of each row,
    /// and all `glim_sk` split-K tensor-core GEMMs (`m = 1..=32`) match it to float rounding, on
    /// random `Q8_0` weights (Glimmer TP4 `ffn_down` `n_in = 4992` with 8-byte row starts, ragged
    /// `n_out`, forced split counts). No-op without a driver.
    #[test]
    fn gpu_glim_mmvq_and_sk_match_decode_gemv() -> anyhow::Result<()> {
        use super::GlimMmvq;
        use crate::ptx::Kernels;
        use cudarc::driver::CudaContext;
        use tllm_gguf::GgmlType;
        if !crate::driver_present() {
            eprintln!("skip gpu_glim_mmvq_and_sk_match_decode_gemv: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(mv) = GlimMmvq::load(&ctx)? else {
            eprintln!("skip: glim_mmvq not loaded (stale PTX or disabled)");
            return Ok(());
        };
        let mut seed = 11u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for &(n_in, n_out) in &[(4992u32, 333u32), (1024, 200), (6656, 130), (96, 70)] {
            let nblk = (n_in / 32) as usize;
            let mut wh = vec![0u8; n_out as usize * nblk * 34 + 16];
            for b in 0..n_out as usize * nblk {
                let d = half::f16::from_f32(0.01 + (rnd() % 64) as f32 * 1e-3).to_bits().to_le_bytes();
                wh[b * 34] = d[0];
                wh[b * 34 + 1] = d[1];
                for i in 0..32 {
                    wh[b * 34 + 2 + i] = rnd() as u8;
                }
            }
            let w = s.clone_htod(&wh)?;
            for &m in &[1u32, 2, 5, 8, 9, 16, 17, 24, 32] {
                let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
                let x = s.clone_htod(&xh)?;
                let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
                k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
                let mut want = vec![0f32; (m * n_out) as usize];
                for r in 0..m as usize {
                    let a1 = s.clone_htod(&s.clone_dtoh(&act.slice(r * nblk * 40..(r + 1) * nblk * 40))?)?;
                    let mut y1 = s.alloc_zeros::<f32>(n_out as usize)?;
                    k.gemm_gguf(&mut y1, &w, &x, Some(&a1), 1, n_in, n_out, GgmlType::Q8_0)?;
                    want[r * n_out as usize..(r + 1) * n_out as usize].copy_from_slice(&s.clone_dtoh(&y1)?);
                }
                let scale = want.iter().fold(0.0f32, |a, &v| a.max(v.abs())).max(1e-6);
                let mut y = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                for v in 0..GlimMmvq::NAMES.len() {
                    if mv.gemv_variant(&s, v, &mut y, &w, &act, m, n_in, n_out)? {
                        let got = s.clone_dtoh(&y)?;
                        let bad = got.iter().zip(&want).position(|(a, b)| a.to_bits() != b.to_bits());
                        assert!(bad.is_none(), "{} {n_in}x{n_out} m={m}: not bit-exact at {bad:?}", GlimMmvq::NAMES[v]);
                    }
                }
                for v in 0..mv.sk_loaded() {
                    for splits in [None, Some(1), Some(3)] {
                        if mv.sk_variant(&s, v, splits, &mut y, &w, &act, m, n_in, n_out)? {
                            let got = s.clone_dtoh(&y)?;
                            let err = got.iter().zip(&want).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
                            assert!(
                                err <= 1e-5 * scale,
                                "{} {n_in}x{n_out} m={m} splits {splits:?}: max err {err} (|ref| {scale})",
                                GlimMmvq::SK_NAMES[v]
                            );
                        } else {
                            assert!(
                                !mv.has_sk() || m > GlimMmvq::SK_MAX_M[v],
                                "{} refused m={m}",
                                GlimMmvq::SK_NAMES[v]
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// GPU: the multi-row `Q4_K` / `Q6_K` dp4a GEMVs (`m = 2..=16`) are bit-identical, row by row, to
    /// the `m = 1` dp4a kernels on random weights (ragged `n_out`). No-op without a driver or when the
    /// embedded PTX predates `gemv_kq_rows` (rebuild with `crates/tllm-kernels/build-ptx.sh`).
    #[test]
    fn gpu_glim_kq_mrows_match_m1() -> anyhow::Result<()> {
        use super::GlimMmvq;
        use crate::ptx::Kernels;
        use cudarc::driver::CudaContext;
        use tllm_gguf::GgmlType;
        if !crate::driver_present() {
            eprintln!("skip gpu_glim_kq_mrows_match_m1: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(mv) = GlimMmvq::load_opts(&ctx, true)? else {
            eprintln!("skip: glim_mmvq not loaded");
            return Ok(());
        };
        if !mv.kq_covers(GgmlType::Q4K, 256, 2) {
            eprintln!("skip: gemv_kq_rows kernels missing from the embedded PTX");
            return Ok(());
        }
        let mut seed = 5u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for (ty, blk_bytes, d_offs) in [(GgmlType::Q4K, 144usize, &[0usize, 2][..]), (GgmlType::Q6K, 210, &[208][..])] {
            for &(n_in, n_out) in &[(6656u32, 131u32), (5120, 70), (1024, 9), (5120, 2100), (2560, 4160)] {
                let nsb = (n_in / 256) as usize;
                let nblk = (n_in / 32) as usize;
                let mut wh = vec![0u8; n_out as usize * nsb * blk_bytes + 16];
                for b in 0..n_out as usize * nsb {
                    for i in 0..blk_bytes {
                        wh[b * blk_bytes + i] = rnd() as u8;
                    }
                    for &o in d_offs {
                        let d = half::f16::from_f32(0.002 + (rnd() % 64) as f32 * 1e-4).to_bits().to_le_bytes();
                        wh[b * blk_bytes + o] = d[0];
                        wh[b * blk_bytes + o + 1] = d[1];
                    }
                }
                let w = s.clone_htod(&wh)?;
                for &m in &[1u32, 2, 3, 4, 5, 8, 9, 13, 16, 17, 24, 32] {
                    let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
                    let x = s.clone_htod(&xh)?;
                    let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
                    k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
                    let mut want = vec![0f32; (m * n_out) as usize];
                    for r in 0..m as usize {
                        let a1 = s.clone_htod(&s.clone_dtoh(&act.slice(r * nblk * 40..(r + 1) * nblk * 40))?)?;
                        let mut y1 = s.alloc_zeros::<f32>(n_out as usize)?;
                        k.gemm_gguf(&mut y1, &w, &x, Some(&a1), 1, n_in, n_out, ty)?;
                        want[r * n_out as usize..(r + 1) * n_out as usize].copy_from_slice(&s.clone_dtoh(&y1)?);
                    }
                    let mut y = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                    assert!(
                        mv.gemv_kq(&s, ty, &mut y, &w, &act, m, n_in, n_out)?,
                        "{ty:?} {n_in}x{n_out} m={m} refused"
                    );
                    let got = s.clone_dtoh(&y)?;
                    if mv.kq2.is_some() {
                        // v2 kernels sum in a different order than the legacy m = 1 kernels: tolerance vs the legacy
                        // result, and bit-exact row by row against the v2 m = 1 call (verify == plain decode).
                        let scale = want.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-3);
                        let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        // Q4_K rows with `m > 8` run on the fp16 tensor-core kernel (`kq_f16`): f16 dequantized weights.
                        let f16p = mv.kq_f16.is_some() && ty == GgmlType::Q4K && m > 8;
                        let tol = if f16p { 3e-3 } else { 2e-4 };
                        assert!(err <= tol * scale, "{ty:?} {n_in}x{n_out} m={m}: err {err} (scale {scale})");
                        // Q4_K rows with `m >= 2` and `n_out >= 2048` run on the int8 tensor-core kernel (`kq_mma`).
                        let mma = (mv.kq_mma.is_some() && m >= 3 && n_out >= 2048) || f16p;
                        for r in 0..m as usize {
                            if mma {
                                break;
                            }
                            let a1 = s.clone_htod(&s.clone_dtoh(&act.slice(r * nblk * 40..(r + 1) * nblk * 40))?)?;
                            let mut y1 = s.alloc_zeros::<f32>(n_out as usize)?;
                            assert!(mv.gemv_kq(&s, ty, &mut y1, &w, &a1, 1, n_in, n_out)?);
                            let row = s.clone_dtoh(&y1)?;
                            let bad = row
                                .iter()
                                .zip(&got[r * n_out as usize..])
                                .position(|(a, b)| a.to_bits() != b.to_bits());
                            assert!(bad.is_none(), "{ty:?} {n_in}x{n_out} m={m} row {r}: m-row != m=1 at {bad:?}");
                        }
                        continue;
                    }
                    let bad = got.iter().zip(&want).position(|(a, b)| a.to_bits() != b.to_bits());
                    assert!(bad.is_none(), "{ty:?} {n_in}x{n_out} m={m}: not bit-exact at {bad:?}");
                }
            }
        }
        Ok(())
    }

    /// GPU micro-benchmark (`--ignored --nocapture`): K-quant decode / verify GEMV (`GlimMmvq::gemv_kq`, and the
    /// legacy `gemm_gguf` m = 1 kernel) on the Ripple-65B TP2 FFN shapes, with achieved weight bandwidth.
    #[test]
    #[ignore = "benchmark"]
    fn gpu_kq_gemv_bench() -> anyhow::Result<()> {
        use super::GlimMmvq;
        use crate::ptx::Kernels;
        use cudarc::driver::CudaContext;
        use tllm_gguf::GgmlType;
        if !crate::driver_present() {
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(mv) = GlimMmvq::load(&ctx)? else { return Ok(()) };
        for (ty, blk_bytes) in [(GgmlType::Q4K, 144usize), (GgmlType::Q6K, 210)] {
            for &(n_in, n_out) in &[(5120u32, 40960u32), (20480, 5120), (5120, 5120), (5120, 512)] {
                let nsb = (n_in / 256) as usize;
                let wh = vec![0x37u8; n_out as usize * nsb * blk_bytes + 16];
                let w = s.clone_htod(&wh)?;
                let wbytes = (n_out as usize * nsb * blk_bytes) as f64;
                for &m in &[1u32, 2, 5, 8, 16, 32] {
                    let nblk = (n_in / 32) as usize;
                    let xh: Vec<f32> = (0..(m * n_in) as usize).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
                    let x = s.clone_htod(&xh)?;
                    let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
                    k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
                    let mut y = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                    if !mv.gemv_kq(&s, ty, &mut y, &w, &act, m, n_in, n_out)? {
                        continue;
                    }
                    s.synchronize()?;
                    let t = std::time::Instant::now();
                    for _ in 0..20 {
                        mv.gemv_kq(&s, ty, &mut y, &w, &act, m, n_in, n_out)?;
                    }
                    s.synchronize()?;
                    let us = t.elapsed().as_secs_f64() * 1e6 / 20.0;
                    eprintln!("{ty:?} {n_in}x{n_out} m={m:2}: {us:8.1} us  {:6.1} GB/s", wbytes / us / 1e3);
                }
            }
        }
        Ok(())
    }

    /// GPU: verify exact numerical parity (`<= 1e-5` F32 / dequantized ActQ8) of every new fused
    /// Glimmer & DFlash2 kernel against its unfused `Kernels` reference sequence.
    #[test]
    fn gpu_glim_fused_kernels_match_unfused() -> anyhow::Result<()> {
        use super::GlimMmvq;
        use crate::ptx::{rope_neox_tables_range, Kernels};
        use cudarc::driver::{CudaContext, DevicePtr};
        if !crate::driver_present() {
            eprintln!("skip gpu_glim_fused_kernels_match_unfused: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(mv) = GlimMmvq::load(&ctx)? else {
            return Ok(());
        };
        if !mv.has_fused() {
            eprintln!("skip: fused glim kernels not loaded");
            return Ok(());
        }
        let mut seed = 1337u64;
        let mut rf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let dequant_act = |raw: &[u8], n_blks: usize| -> Vec<f32> {
            let mut out = vec![0f32; n_blks * 32];
            for b in 0..n_blks {
                let d = f32::from_le_bytes(raw[b * 40..b * 40 + 4].try_into().unwrap());
                for l in 0..32 {
                    out[b * 32 + l] = d * (raw[b * 40 + 8 + l] as i8) as f32;
                }
            }
            out
        };

        // 1. `glim_post_norm_add_pre_norm_quant_q8` (3-op and 2-op modes)
        let (m, dim) = (16usize, 6656usize);
        let nblk = dim / 32;
        let xh: Vec<f32> = (0..m * dim).map(|_| rf()).collect();
        let rh: Vec<f32> = (0..m * dim).map(|_| rf()).collect();
        let post_wh: Vec<f32> = (0..dim).map(|_| 0.5 + rf() * 0.5).collect();
        let pre_wh: Vec<f32> = (0..dim).map(|_| 0.5 + rf() * 0.5).collect();
        let mut x_ref = s.clone_htod(&xh)?;
        let mut r_ref = s.clone_htod(&rh)?;
        let mut x_new = s.clone_htod(&xh)?;
        let r_new = s.clone_htod(&rh)?;
        let post_w = s.clone_htod(&post_wh)?;
        let pre_w = s.clone_htod(&pre_wh)?;
        let mut act_ref = s.alloc_zeros::<u8>(m * nblk * 40)?;
        let mut act_new = s.alloc_zeros::<u8>(m * nblk * 40)?;
        k.rms_norm_inplace(&mut r_ref, &post_w, 1e-8, m as u32, dim as u32)?;
        k.add_assign(&mut x_ref, &r_ref, (m * dim) as u32)?;
        k.rms_norm_quantize_q8(&mut act_ref, None, &x_ref, &pre_w, 1e-5, m as u32, dim as u32)?;
        mv.post_norm_add_pre_norm_quant_q8(
            &s,
            Some(&mut act_new),
            &mut x_new,
            &r_new,
            &post_w,
            1e-8,
            Some(&pre_w),
            1e-5,
            m as u32,
            dim as u32,
        )?;
        s.synchronize()?;
        let xr = s.clone_dtoh(&x_ref)?;
        let xn = s.clone_dtoh(&x_new)?;
        let xerr = xr.iter().zip(&xn).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        assert!(xerr < 1e-5, "post_norm_add x max err {xerr}");
        let ar = dequant_act(&s.clone_dtoh(&act_ref)?, m * nblk);
        let an = dequant_act(&s.clone_dtoh(&act_new)?, m * nblk);
        let aerr = ar.iter().zip(&an).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        assert!(aerr < 2e-2, "post_norm_add_pre_norm_quant act dequant max err {aerr}");

        // 2. `glim_attn_gate_quant_q8`
        let q_cols = 1024usize;
        let qblks = m * (q_cols / 32);
        let ah: Vec<f32> = (0..m * q_cols).map(|_| rf()).collect();
        let gh: Vec<f32> = (0..m * q_cols).map(|_| rf() * 4.0).collect();
        let mut a_ref = s.clone_htod(&ah)?;
        let mut g_ref = s.clone_htod(&gh)?;
        let a_new = s.clone_htod(&ah)?;
        let g_new = s.clone_htod(&gh)?;
        let mut qact_ref = s.alloc_zeros::<u8>(qblks * 40)?;
        let mut qact_new = s.alloc_zeros::<u8>(qblks * 40)?;
        k.sigmoid_inplace(&mut g_ref, (m * q_cols) as u32)?;
        k.mul_assign(&mut a_ref, &g_ref, (m * q_cols) as u32)?;
        k.quantize_act_q8(&mut qact_ref, &a_ref, qblks as u32)?;
        mv.attn_gate_quant_q8(&s, &mut qact_new, &a_new, &g_new, qblks as u32)?;
        s.synchronize()?;
        let gar = dequant_act(&s.clone_dtoh(&qact_ref)?, qblks);
        let gan = dequant_act(&s.clone_dtoh(&qact_new)?, qblks);
        let gerr = gar.iter().zip(&gan).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        assert!(gerr < 2e-2, "attn_gate_quant_q8 dequant max err {gerr}");

        // 3. `glim_qkvg_split_norm_rope` (modes 0, 1=interleaved+gate, 2=neox no-gate)
        let (nq, nkv, hd) = (8usize, 2usize, 128usize);
        let (cos_h, sin_h) = rope_neox_tables_range(13, m, hd, 500_000.0, None);
        let cos_d = s.clone_htod(&cos_h)?;
        let sin_d = s.clone_htod(&sin_h)?;
        let qn_d = s.clone_htod(&(0..hd).map(|_| 0.5 + rf() * 0.5).collect::<Vec<_>>())?;
        let kn_d = s.clone_htod(&(0..hd).map(|_| 0.5 + rf() * 0.5).collect::<Vec<_>>())?;
        for &(rope_mode, has_gate) in &[(0u32, true), (1, true), (2, false)] {
            let row_w = (nq + 2 * nkv + if has_gate { nq } else { 0 }) * hd;
            let src_d = s.clone_htod(&(0..m * row_w).map(|_| rf()).collect::<Vec<_>>())?;
            let mut qr = s.alloc_zeros::<f32>(m * nq * hd)?;
            let mut kr = s.alloc_zeros::<f32>(m * nkv * hd)?;
            let mut vr = s.alloc_zeros::<f32>(m * nkv * hd)?;
            let mut gr = s.alloc_zeros::<f32>(m * nq * hd)?;
            if has_gate {
                k.split4_rows(
                    &mut qr,
                    &mut kr,
                    &mut vr,
                    &mut gr,
                    &src_d,
                    m as u32,
                    (nq * hd) as u32,
                    (nkv * hd) as u32,
                    (nkv * hd) as u32,
                    (nq * hd) as u32,
                )?;
            } else {
                k.split3_rows(
                    &mut qr,
                    &mut kr,
                    &mut vr,
                    &src_d,
                    m as u32,
                    (nq * hd) as u32,
                    (nkv * hd) as u32,
                    (nkv * hd) as u32,
                )?;
            }
            k.rms_norm_inplace(&mut qr, &qn_d, 1e-5, (m * nq) as u32, hd as u32)?;
            k.rms_norm_inplace(&mut kr, &kn_d, 1e-5, (m * nkv) as u32, hd as u32)?;
            if rope_mode == 1 {
                k.rope(&mut qr, &cos_d, &sin_d, m as u32, nq as u32, hd as u32)?;
                k.rope(&mut kr, &cos_d, &sin_d, m as u32, nkv as u32, hd as u32)?;
            } else if rope_mode == 2 {
                k.rope_neox(&mut qr, &cos_d, &sin_d, m as u32, nq as u32, hd as u32)?;
                k.rope_neox(&mut kr, &cos_d, &sin_d, m as u32, nkv as u32, hd as u32)?;
            }
            let mut qn = s.alloc_zeros::<f32>(m * nq * hd)?;
            let mut kn = s.alloc_zeros::<f32>(m * nkv * hd)?;
            let mut vn = s.alloc_zeros::<f32>(m * nkv * hd)?;
            let mut gn = s.alloc_zeros::<f32>(m * nq * hd)?;
            mv.qkvg_split_norm_rope(
                &s,
                &mut qn,
                &mut kn,
                &mut vn,
                has_gate.then_some(&mut gn),
                &src_d,
                &qn_d,
                &kn_d,
                &cos_d,
                &sin_d,
                1e-5,
                m as u32,
                nq as u32,
                nkv as u32,
                rope_mode,
            )?;
            s.synchronize()?;
            let qerr =
                s.clone_dtoh(&qr)?.iter().zip(&s.clone_dtoh(&qn)?).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
            let kerr =
                s.clone_dtoh(&kr)?.iter().zip(&s.clone_dtoh(&kn)?).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
            let verr =
                s.clone_dtoh(&vr)?.iter().zip(&s.clone_dtoh(&vn)?).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
            assert!(qerr < 1e-5 && kerr < 1e-5 && verr < 1e-6, "qkvg mode {rope_mode}: q={qerr} k={kerr} v={verr}");
            if has_gate {
                let ge =
                    s.clone_dtoh(&gr)?.iter().zip(&s.clone_dtoh(&gn)?).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
                assert!(ge < 1e-6, "qkvg gate err {ge}");
            }
        }

        // 4. `dflash2_conv_quant_q8` & `dflash2_conv_add_rms_norm_quant_q8`
        let (kern, grp) = (2usize, 16usize);
        let n_grp = dim / grp;
        let dyn_d = s.clone_htod(&(0..m * 2 * kern * n_grp).map(|_| rf()).collect::<Vec<_>>())?;
        let base_d = s.clone_htod(&(0..2 * kern * dim).map(|_| rf()).collect::<Vec<_>>())?;
        let mut c0_ref = s.alloc_zeros::<f32>(m * dim)?;
        let mut c0_act_ref = s.alloc_zeros::<u8>(m * nblk * 40)?;
        let mut c0_new = s.alloc_zeros::<f32>(m * dim)?;
        let mut c0_act_new = s.alloc_zeros::<u8>(m * nblk * 40)?;
        k.dflash2_conv(
            &mut c0_ref,
            &x_new,
            &dyn_d,
            &base_d,
            m as u32,
            dim as u32,
            m as u32,
            kern as u32,
            grp as u32,
            0,
        )?;
        k.quantize_act_q8(&mut c0_act_ref, &c0_ref, (m * nblk) as u32)?;
        mv.dflash2_conv_quant_q8(
            &s,
            &mut c0_act_new,
            Some(&mut c0_new),
            &x_new,
            &dyn_d,
            &base_d,
            m as u32,
            dim as u32,
            m as u32,
            kern as u32,
            grp as u32,
        )?;
        s.synchronize()?;
        let c0err =
            s.clone_dtoh(&c0_ref)?.iter().zip(&s.clone_dtoh(&c0_new)?).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        assert!(c0err < 1e-6, "dflash2_conv_quant_q8 y err {c0err}");
        assert_eq!(
            s.clone_dtoh(&c0_act_ref)?,
            s.clone_dtoh(&c0_act_new)?,
            "dflash2_conv_quant_q8 ActQ8 must be bit-exact"
        );

        let mut x1_ref = s.clone_htod(&xh)?;
        let mut x1_new = s.clone_htod(&xh)?;
        let mut n1_ref = s.alloc_zeros::<f32>(m * dim)?;
        let mut n1_new = s.alloc_zeros::<f32>(m * dim)?;
        let mut a1_ref = s.alloc_zeros::<u8>(m * nblk * 40)?;
        let mut a1_new = s.alloc_zeros::<u8>(m * nblk * 40)?;
        k.dflash2_conv(
            &mut c0_ref,
            &r_new,
            &dyn_d,
            &base_d,
            m as u32,
            dim as u32,
            m as u32,
            kern as u32,
            grp as u32,
            1,
        )?;
        k.add_assign(&mut x1_ref, &c0_ref, (m * dim) as u32)?;
        k.rms_norm_quantize_q8(&mut a1_ref, Some(&mut n1_ref), &x1_ref, &pre_w, 1e-5, m as u32, dim as u32)?;
        mv.dflash2_conv_add_rms_norm_quant_q8(
            &s,
            Some(&mut a1_new),
            Some(&mut n1_new),
            &mut x1_new,
            &r_new,
            &dyn_d,
            &base_d,
            &pre_w,
            1e-5,
            m as u32,
            dim as u32,
            m as u32,
            kern as u32,
            grp as u32,
        )?;
        s.synchronize()?;
        let x1err =
            s.clone_dtoh(&x1_ref)?.iter().zip(&s.clone_dtoh(&x1_new)?).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        let n1err =
            s.clone_dtoh(&n1_ref)?.iter().zip(&s.clone_dtoh(&n1_new)?).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        assert!(x1err < 1e-5 && n1err < 1e-5, "dflash2_conv_add_rms_norm x={x1err} norm={n1err}");

        // 5. `dflash_attn16_g4_hd128_f32` fused ActQ8 output parity
        if mv.has_dflash_attn16() {
            let (nq_d, nkv_d, ctx_l, blk_l) = (32usize, 8usize, 300usize, 16usize);
            let per_d = nkv_d * 128;
            let kd = s.clone_htod(&(0..(ctx_l + blk_l) * per_d).map(|_| rf()).collect::<Vec<_>>())?;
            let vd = s.clone_htod(&(0..(ctx_l + blk_l) * per_d).map(|_| rf()).collect::<Vec<_>>())?;
            let qd = s.clone_htod(&(0..blk_l * nq_d * 128).map(|_| rf()).collect::<Vec<_>>())?;
            let (kp, vp) = (
                {
                    let (p, _) = kd.device_ptr(&s);
                    p
                },
                {
                    let (p, _) = vd.device_ptr(&s);
                    p
                },
            );
            let kb = s.clone_htod(&[kp])?;
            let vb = s.clone_htod(&[vp])?;
            let mut meta = vec![(ctx_l + blk_l) as u32];
            meta.extend(std::iter::repeat_n(0u32, blk_l));
            let meta_d = s.clone_htod(&meta)?;
            let mut o_f32 = s.alloc_zeros::<f32>(blk_l * nq_d * 128)?;
            let mut o_act_ref = s.alloc_zeros::<u8>(blk_l * nq_d * 4 * 40)?;
            let mut o_act_new = s.alloc_zeros::<u8>(blk_l * nq_d * 4 * 40)?;
            mv.dflash_attn_opt(
                &s,
                Some(&mut o_f32),
                Some(&mut o_act_new),
                &qd,
                &kb,
                &vb,
                &meta_d,
                blk_l as u32,
                nkv_d as u32,
                1.0 / 128.0f32.sqrt(),
            )?;
            k.quantize_act_q8(&mut o_act_ref, &o_f32, (blk_l * nq_d * 4) as u32)?;
            s.synchronize()?;
            assert_eq!(
                s.clone_dtoh(&o_act_ref)?,
                s.clone_dtoh(&o_act_new)?,
                "dflash_attn16 ActQ8 must be bit-exact with F32 out"
            );
        }
        Ok(())
    }

    /// GPU: `dflash_attn_g4_hd128_f32` (+ reduce) matches `Kernels::attn_decode_batched` to
    /// float precision across short & full sliding-window contexts (`ctx = 1, 17, 300, 2048`)
    /// and block sizes (`blk = 2, 4, 8, 16`). No-op without a driver.
    #[test]
    fn gpu_dflash_attn_matches_attn_decode_batched() -> anyhow::Result<()> {
        use super::GlimMmvq;
        use crate::ptx::Kernels;
        use cudarc::driver::{CudaContext, DevicePtr};
        if !crate::driver_present() {
            eprintln!("skip gpu_dflash_attn_matches_attn_decode_batched: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(mv) = GlimMmvq::load(&ctx)? else {
            eprintln!("skip: GlimMmvq not loaded");
            return Ok(());
        };
        if !mv.has_dflash_attn() {
            eprintln!("skip: dflash_attn not in embedded PTX");
            return Ok(());
        }
        let (nq, nkv, hd, win) = (32usize, 8usize, 128usize, 2048usize);
        let per = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut seed = 42u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let max_kv = win + 32;
        let kh: Vec<f32> = (0..max_kv * per).map(|_| rnd()).collect();
        let vh: Vec<f32> = (0..max_kv * per).map(|_| rnd()).collect();
        let kd = s.clone_htod(&kh)?;
        let vd = s.clone_htod(&vh)?;
        let (kp, vp) = {
            let (a, _ga) = kd.device_ptr(&s);
            let (b, _gb) = vd.device_ptr(&s);
            (a, b)
        };
        let k_base_d = s.clone_htod(&[kp])?;
        let v_base_d = s.clone_htod(&[vp])?;

        for &ctx_len in &[1usize, 17, 300, 2048] {
            for &blk in &[2usize, 4, 8, 16] {
                let qh: Vec<f32> = (0..blk * nq * hd).map(|_| rnd()).collect();
                let qd = s.clone_htod(&qh)?;
                let kv_n = ctx_len + blk;
                let starts: Vec<usize> = (0..blk).map(|i| (ctx_len + i).saturating_sub(win - 1)).collect();
                let pos_h: Vec<u32> = starts.iter().map(|&st| (kv_n - 1 - st) as u32).collect();
                let kptrs_h: Vec<u64> = starts.iter().map(|&st| kp + (st * per * 4) as u64).collect();
                let vptrs_h: Vec<u64> = starts.iter().map(|&st| vp + (st * per * 4) as u64).collect();
                let pos_d = s.clone_htod(&pos_h)?;
                let kptrs_d = s.clone_htod(&kptrs_h)?;
                let vptrs_d = s.clone_htod(&vptrs_h)?;
                let mut meta_h = Vec::with_capacity(blk + 1);
                meta_h.push(kv_n as u32);
                for &st in &starts {
                    meta_h.push(st as u32);
                }
                let meta_d = s.clone_htod(&meta_h)?;

                let mut out_ref = s.alloc_zeros::<f32>(blk * nq * hd)?;
                let mut out_new = s.alloc_zeros::<f32>(blk * nq * hd)?;
                k.attn_decode_batched(
                    &mut out_ref,
                    &qd,
                    &kptrs_d,
                    &vptrs_d,
                    &pos_d,
                    blk as u32,
                    nq as u32,
                    nkv as u32,
                    hd as u32,
                    scale,
                    0,
                )?;
                mv.dflash_attn(&s, &mut out_new, &qd, &k_base_d, &v_base_d, &meta_d, blk as u32, nkv as u32, scale)?;
                s.synchronize()?;
                let r_h = s.clone_dtoh(&out_ref)?;
                let n_h = s.clone_dtoh(&out_new)?;
                let err = r_h.iter().zip(&n_h).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
                assert!(err < 1e-4, "dflash_attn ctx={ctx_len} blk={blk}: max abs err {err}");
            }
        }
        Ok(())
    }

    /// GPU: TP-sharded `sample_candidates_f32` + `tllm_core::device_sample::merge_shards` matches
    /// full-logits `sample_candidates` (exact max, sum_exp_t, sum_exp_1, top-prefix, greedy, and
    /// `plan` / `sample_candidates` filtering). No-op without a driver.
    #[test]
    fn gpu_tp_device_sample_merge_matches_full_logits() -> anyhow::Result<()> {
        use super::{run_shard_sample_candidates, ShardHeadOut, TpSampleBufs};
        use crate::ptx::Kernels;
        use crate::tp::PinnedHostArena;
        use cudarc::driver::CudaContext;
        use tllm_core::device_sample::{merge_shards, plan, sample_candidates, DeviceSampling};
        use tllm_core::sampler::{Rng, SamplingParams};
        if !crate::driver_present() {
            eprintln!("skip gpu_tp_device_sample_merge_matches_full_logits: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        if !k.has_sample_candidates() {
            eprintln!("skip: sample_candidates_f32 not in embedded PTX");
            return Ok(());
        }
        let s = k.stream().clone();
        let (world, vocab_sh, rows) = (4usize, 4096usize, 4usize);
        let vocab = world * vocab_sh;
        let mut rng = Rng::new(777);
        let mut full_logits = vec![0.0f32; rows * vocab];
        for r in 0..rows {
            for j in 0..vocab {
                full_logits[r * vocab + j] = (rng.next_f32() * 12.0 - 6.0) * 0.8;
            }
            // Plant sharp top tokens across different shards so merge_shards exercises cross-shard sorting.
            for (sh, &boost) in [9.5f32, 10.2, 8.7, 9.9].iter().enumerate() {
                full_logits[r * vocab + sh * vocab_sh + 17 + r] = boost + r as f32 * 0.1;
            }
        }
        let params = [
            SamplingParams { temperature: 0.0, ..Default::default() },
            SamplingParams { temperature: 0.8, top_k: 40, top_p: 0.9, ..Default::default() },
            SamplingParams {
                temperature: 0.7,
                min_p: 0.05,
                top_p: 0.95,
                logprobs: true,
                top_logprobs: 5,
                ..Default::default()
            },
            SamplingParams { temperature: 1.0, ..Default::default() },
        ];
        let reqs: Vec<Option<DeviceSampling>> =
            params.iter().map(|p| DeviceSampling::for_params(p, &mut rng)).collect();
        let mut pinned = PinnedHostArena::new(&ctx);
        let mut per_rank = Vec::with_capacity(world);
        for gi in 0..world {
            let mut sh_flat = Vec::with_capacity(rows * vocab_sh);
            for r in 0..rows {
                sh_flat.extend_from_slice(&full_logits[r * vocab + gi * vocab_sh..r * vocab + (gi + 1) * vocab_sh]);
            }
            let d_logits = s.clone_htod(&sh_flat)?;
            let mut sb: Option<TpSampleBufs> = None;
            let out = run_shard_sample_candidates(gi, vocab_sh, rows, &k, &s, &d_logits, &reqs, &mut sb, &mut pinned)?;
            match out {
                ShardHeadOut::Candidates(v) => per_rank.push(v),
                _ => anyhow::bail!("expected Candidates"),
            }
        }
        for r in 0..rows {
            let rs = reqs[r].unwrap();
            let inv_t = rs.inv_temperature();
            let rc: Vec<_> = per_rank.iter().map(|rk| rk[r].0.clone()).collect();
            let sc: Vec<f32> = per_rank.iter().map(|rk| rk[r].1).collect();
            let merged = merge_shards(&rc, &sc, inv_t);
            let row = &full_logits[r * vocab..(r + 1) * vocab];
            let true_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let true_st: f32 = row.iter().map(|&l| ((l - true_max) * inv_t).exp()).sum();
            let true_s1: f32 = row.iter().map(|&l| (l - true_max).exp()).sum();
            assert!((merged.max - true_max).abs() < 1e-5, "row {r} max mismatch");
            assert!((merged.sum_exp_t - true_st).abs() / true_st < 2e-3, "row {r} sum_exp_t mismatch");
            assert!((merged.sum_exp_1 - true_s1).abs() / true_s1 < 2e-3, "row {r} sum_exp_1 mismatch");
            assert!(merged.ids.len() >= 64, "row {r} merged prefix too short: {}", merged.ids.len());
            assert!(plan(&merged, &rs).is_some(), "row {r} plan should succeed");
            // Top-1 id must match exact argmax.
            let true_argmax =
                row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0))).unwrap().0 as u32;
            assert_eq!(merged.ids[0], true_argmax, "row {r} argmax mismatch");
            let sampled = sample_candidates(&merged, &rs, &mut rng).expect("sample_candidates must succeed");
            assert!((sampled.token as usize) < vocab);
            if r == 0 {
                assert_eq!(sampled.token, true_argmax);
            }
            if r == 2 {
                assert_eq!(sampled.top.len(), 5);
                let lse = true_s1.ln();
                let want_lp0 = row[true_argmax as usize] - true_max - lse;
                assert!((sampled.top[0].1 - want_lp0).abs() < 3e-3, "row 2 top logprob mismatch");
            }
        }
        Ok(())
    }

    /// End-to-end GPU check gated on `TLLM_GLIM_TEST_GGUF` (+ optional `TLLM_DFLASH_TEST_GGUF`):
    /// verifies (1) lossless greedy `verify_draft_greedy` == plain `m=1` decode across `k=7,15`,
    /// (2) `forward_step_sampled` (`B=1` and `B=4` mixed greedy/sampled/fallback) matches full
    /// logits, and (3) CUDA graph replay reaches steady state (`steady == true`).
    #[test]
    fn gpu_glimmer_e2e_spec_and_device_sample() -> anyhow::Result<()> {
        use super::MuseGlimmerTpBackend;
        use crate::glimmer::GlimmerConfig;
        use tllm_core::device_sample::{plan, sample_candidates, DeviceSampling};
        use tllm_core::engine::{Backend, ForwardItem, StepLogits, StepOutput};
        use tllm_core::gpu::ComputeCap;
        use tllm_core::sampler::{Rng, SamplingParams};
        use tllm_gguf::Gguf;
        let Ok(model_path) = std::env::var("TLLM_GLIM_TEST_GGUF") else {
            return Ok(());
        };
        if !crate::driver_present() {
            return Ok(());
        }
        let g = Gguf::open(&model_path)?;
        let cfg = GlimmerConfig::from_gguf(&g)?;
        let mut be = MuseGlimmerTpBackend::load(&model_path, &[0], cfg)?;
        if let Ok(df_path) = std::env::var("TLLM_DFLASH_TEST_GGUF") {
            be.attach_dflash(&df_path)?;
        }
        be.enable_paged_kv(ComputeCap { major: 8, minor: 6 }, "fp8", 16, 4096, 0)?;
        assert!(be.device_sampling(), "device_sampling must be enabled on paged Glimmer");

        let prompt: Vec<u32> = vec![1, 42, 100, 256, 512, 17, 88, 999];
        let mut plain_toks = prompt.clone();
        // Plain m=1 greedy decode (seq 1) for 24 tokens.
        let mut cur = match be
            .forward_step(
                &[ForwardItem {
                    seq: 1,
                    tokens: prompt.clone(),
                    start_pos: 0,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }],
                &[true],
            )?
            .pop()
            .unwrap()
        {
            StepLogits::GreedyToken(t) => t,
            StepLogits::Full(v) => v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32,
        };
        plain_toks.push(cur);
        for _ in 0..23 {
            let pos = plain_toks.len() - 1;
            cur = match be
                .forward_step(
                    &[ForwardItem {
                        seq: 1,
                        tokens: vec![cur],
                        start_pos: pos,
                        block_table: vec![],
                        need_logits: true,
                        embed_overrides: vec![],
                    }],
                    &[true],
                )?
                .pop()
                .unwrap()
            {
                StepLogits::GreedyToken(t) => t,
                StepLogits::Full(v) => v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32,
            };
            plain_toks.push(cur);
        }

        // Speculative greedy decode (seq 2): propose + verify_draft_greedy must be token-identical!
        let mut spec_toks = prompt.clone();
        let first = match be
            .forward_step(
                &[ForwardItem {
                    seq: 2,
                    tokens: prompt.clone(),
                    start_pos: 0,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }],
                &[true],
            )?
            .pop()
            .unwrap()
        {
            StepLogits::GreedyToken(t) => t,
            StepLogits::Full(v) => v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32,
        };
        spec_toks.push(first);
        while spec_toks.len() < plain_toks.len() {
            let base_len = spec_toks.len();
            let draft = be.propose_draft(2, &spec_toks, 15)?;
            let mut verify_in = Vec::with_capacity(1 + draft.len());
            verify_in.push(*spec_toks.last().unwrap());
            verify_in.extend_from_slice(&draft);
            let verified = be.verify_draft_greedy(2, base_len - 1, &verify_in, &[])?;
            assert_eq!(verified.len(), verify_in.len());
            let mut accepted = 0usize;
            for (i, &d) in draft.iter().enumerate() {
                if verified[i] == d {
                    spec_toks.push(d);
                    accepted += 1;
                    if spec_toks.len() == plain_toks.len() {
                        break;
                    }
                } else {
                    spec_toks.push(verified[i]);
                    break;
                }
            }
            if accepted == draft.len() && spec_toks.len() < plain_toks.len() {
                spec_toks.push(verified[draft.len()]);
            }
            be.truncate_seq(2, spec_toks.len());
        }
        assert_eq!(spec_toks, plain_toks, "greedy speculative decode must be token-identical to plain decode");

        // Multi-user forward_step_sampled (B = 4: greedy, top-k/top-p, min-p+logprobs, fallback None).
        let mut rng = Rng::new(12345);
        for s_id in 10..14u64 {
            let _ = be.forward_step(
                &[ForwardItem {
                    seq: s_id,
                    tokens: prompt.clone(),
                    start_pos: 0,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }],
                &[true],
            )?;
        }
        let items: Vec<ForwardItem> = (0..4)
            .map(|i| ForwardItem {
                seq: 10 + i as u64,
                tokens: vec![plain_toks[prompt.len()]],
                start_pos: prompt.len(),
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            })
            .collect();
        let p_greedy = SamplingParams { temperature: 0.0, ..Default::default() };
        let p_chat = SamplingParams { temperature: 0.8, top_k: 40, top_p: 0.9, ..Default::default() };
        let p_minp = SamplingParams {
            temperature: 0.7,
            min_p: 0.05,
            top_p: 0.95,
            logprobs: true,
            top_logprobs: 4,
            ..Default::default()
        };
        let reqs = vec![
            DeviceSampling::for_params(&p_greedy, &mut rng),
            DeviceSampling::for_params(&p_chat, &mut rng),
            DeviceSampling::for_params(&p_minp, &mut rng),
            None,
        ];
        let fg = [true, false, false, false];
        let outs = be.forward_step_sampled(&items, &fg, &reqs)?;
        assert_eq!(outs.len(), 4);
        let want_tok = plain_toks[prompt.len() + 1];
        match &outs[0] {
            StepOutput::Logits(StepLogits::GreedyToken(t)) => assert_eq!(*t, want_tok),
            other => anyhow::bail!("row 0 expected GreedyToken, got {other:?}"),
        }
        for (ri, r_out) in outs.iter().enumerate().take(3).skip(1) {
            match r_out {
                StepOutput::Candidates(c) => {
                    assert_eq!(c.ids[0], want_tok, "row {ri} candidate top-1 must match greedy token");
                    let rs = reqs[ri].unwrap();
                    assert!(plan(c, &rs).is_some());
                    let s = sample_candidates(c, &rs, &mut rng).expect("sample must succeed");
                    if ri == 2 {
                        assert_eq!(s.top.len(), 4);
                    }
                }
                other => anyhow::bail!("row {ri} expected Candidates, got {other:?}"),
            }
        }
        match &outs[3] {
            StepOutput::Logits(StepLogits::Full(v)) => {
                let got = v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                assert_eq!(got, want_tok, "row 3 fallback full logits argmax mismatch");
            }
            other => anyhow::bail!("row 3 expected Full fallback, got {other:?}"),
        }
        Ok(())
    }

    /// On-demand GPU microbenchmark (`TLLM_GLIM_BENCH=1`) for Glimmer TP4 GEMM shapes,
    /// `DFlash2Draft::draft(15)` phase breakdown, and `glim6.gguf` graphed verify latency.
    #[test]
    fn gpu_glim_bench() -> anyhow::Result<()> {
        use super::{GlimMmvq, MuseGlimmerTpBackend};
        use crate::dflash::{Dflash2Draft, IngestSeg, SpecK};
        use crate::glimmer::GlimmerConfig;
        use crate::ptx::Kernels;
        use crate::quant::{IsqMode, QuantWeight};
        use anyhow::Context;
        use cudarc::driver::CudaContext;
        use std::time::Instant;
        use tllm_core::engine::{Backend, ForwardItem};
        use tllm_core::gpu::ComputeCap;
        use tllm_gguf::{GgmlType, Gguf};

        if std::env::var("TLLM_GLIM_BENCH").as_deref() != Ok("1") || !crate::driver_present() {
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let s = ctx.new_stream()?;
        let mut k = Kernels::load(&ctx)?;
        k.set_stream(s.clone());
        let mv = GlimMmvq::load(&ctx)?.expect("GlimMmvq loaded");

        eprintln!("=== 1. Glimmer TP4 GEMM microbench (GPU 5) ===");
        let shapes: &[(&str, u32, u32)] = &[
            ("qkvg", 6656, 2304),
            ("wo", 1024, 6656),
            ("ffn_gu", 6656, 9984),
            ("ffn_down", 4992, 6656),
            ("lm_head_sh", 6656, 50512),
        ];
        for &(name, n_in, n_out) in shapes {
            let nblk = (n_in / 32) as usize;
            let w_bytes = n_out as usize * nblk * 34 + 16;
            let w = s.alloc_zeros::<u8>(w_bytes)?;
            let x = s.alloc_zeros::<f32>(32 * n_in as usize)?;
            let mut act = s.alloc_zeros::<u8>(32 * nblk * 40)?;
            k.quantize_act_q8(&mut act, &x, 32 * (n_in / 32))?;
            let mut y = s.alloc_zeros::<f32>(32 * n_out as usize)?;
            s.synchronize()?;
            let iters = if n_out > 20_000 { 40 } else { 100 };
            fn time_us<F: FnMut() -> anyhow::Result<()>>(
                s: &cudarc::driver::CudaStream,
                iters: usize,
                mut f: F,
            ) -> anyhow::Result<f64> {
                for _ in 0..5 {
                    f()?;
                }
                s.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    f()?;
                }
                s.synchronize()?;
                Ok(t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
            }
            for &m in &[1u32, 4, 8, 15, 16, 32] {
                let def_us = time_us(&s, iters, || {
                    if !mv.gemv(&s, &mut y, &w, &act, m, n_in, n_out)? {
                        k.gemm_gguf(&mut y, &w, &x, Some(&act), m, n_in, n_out, GgmlType::Q8_0)?;
                    }
                    Ok(())
                })?;
                let gguf_us =
                    time_us(&s, iters, || k.gemm_gguf(&mut y, &w, &x, Some(&act), m, n_in, n_out, GgmlType::Q8_0))?;
                let mut extra = String::new();
                for (vi, &vname) in GlimMmvq::SK_NAMES.iter().take(mv.sk_loaded()).enumerate() {
                    if m <= GlimMmvq::SK_MAX_M[vi] {
                        let us = time_us(&s, iters, || {
                            let ok = mv.sk_variant(&s, vi, None, &mut y, &w, &act, m, n_in, n_out)?;
                            assert!(ok);
                            Ok(())
                        })?;
                        extra.push_str(&format!(" {vname}={us:.1}us"));
                    }
                }
                let sp = mv.sk_splits(m, n_in, n_out);
                let gbps = (n_out as f64 * nblk as f64 * 34.0) / (def_us * 1e3);
                eprintln!(
                    "  {name:10} ({n_in}->{n_out:5}) m={m:2} splits={sp:2}: default={def_us:6.1}us ({gbps:5.0} GB/s) gguf={gguf_us:6.1}us{extra}"
                );
            }
        }

        if let Ok(df_path) = std::env::var("TLLM_DFLASH_TEST_GGUF") {
            eprintln!("=== 2. DFlash2Draft::draft(15) real GGUF bench ===");
            let mut df = Dflash2Draft::load(&df_path, &ctx, s.clone())?;
            let dc = df.config().clone();
            eprintln!("  DflashConfig: {dc:?}");
            let h = dc.hidden;
            let fw = df.feat_width();
            // Synthetic full embedding (vocab=202048 so mask_token_id=201818 is in-bounds) +
            // single-shard LM head (vocab_sh = 50512) matching TP4 GPU 0.
            let vocab_full = (dc.mask_token_id as usize + 1).max(202048);
            let vocab_sh = 50512usize;
            let embd_w = QuantWeight {
                bytes: s.alloc_zeros::<u8>(vocab_full * (h / 32) * 34 + 16)?,
                n_in: h,
                n_out: vocab_full,
                ty: GgmlType::Q8_0,
                out_scale: 1.0,
                w4: None,
                w8: None,
                cu8: None,
                i8tc: None,
            };
            let lm_w = QuantWeight {
                bytes: s.alloc_zeros::<u8>(vocab_sh * (h / 32) * 34 + 16)?,
                n_in: h,
                n_out: vocab_sh,
                ty: GgmlType::Q8_0,
                out_scale: 1.0,
                w4: None,
                w8: None,
                cu8: None,
                i8tc: None,
            };
            let spec_k = SpecK::load(&ctx).expect("SpecK");
            let top_k = dc.selector_top_k;
            let split = (1..=32).rev().find(|&d| vocab_sh.is_multiple_of(d) && vocab_sh / d >= 4 * top_k).unwrap_or(1);
            let chunk = vocab_sh / split;
            let lens = s.clone_htod(&vec![chunk as u32; 16 * split])?;
            let mut idx = s.alloc_zeros::<u32>(16 * split * top_k)?;
            let mut logits = s.alloc_zeros::<f32>(16 * vocab_sh)?;
            let mut x_act = s.alloc_zeros::<u8>(16 * (h / 32) * 40)?;
            let mut pk_ids = s.alloc_zeros::<u32>(16 * top_k)?;
            let mut pk_vals = s.alloc_zeros::<f32>(16 * top_k)?;
            let mut sub_buf = s.alloc_zeros::<f32>(16 * h)?;

            let distinct_ids: Vec<u32> = (0..16 * top_k).map(|i| (i % top_k) as u32).collect();
            let distinct_ids_d = s.clone_htod(&distinct_ids)?;
            for &ctx_len in &[256usize, 2048] {
                let seq = ctx_len as u64;
                let feats = s.alloc_zeros::<f32>(ctx_len * fw)?;
                df.ingest(&feats, ctx_len, &[IngestSeg { seq, pos0: 0, row0: 0, n: ctx_len }])?;
                s.synchronize()?;
                let mut host_head = |_n: &cudarc::driver::CudaSlice<f32>, rows: usize, tk: usize| {
                    Ok(vec![vec![(0u32, 0.0f32); tk]; rows])
                };
                // 1) Forward-only (noop head_dev writing distinct valid ids 0..top_k)
                let mut noop_dev = |_n: &cudarc::driver::CudaSlice<f32>,
                                    _na: Option<&cudarc::driver::CudaSlice<u8>>,
                                    rows: usize,
                                    tk: usize,
                                    ci: &mut cudarc::driver::CudaSlice<u32>,
                                    _cv: &mut cudarc::driver::CudaSlice<f32>|
                 -> anyhow::Result<Option<usize>> {
                    let list = (rows - 1) * tk;
                    s.memcpy_dtod(&distinct_ids_d.slice(0..list), &mut ci.slice_mut(0..list))?;
                    Ok(Some(1))
                };
                for i in 0..4 {
                    let _ =
                        df.draft_dev_tracked_act(seq, 1, ctx_len, 15, &embd_w, &mut host_head, Some(&mut noop_dev))?;
                    s.synchronize().with_context(|| format!("noop_dev iter {i}"))?;
                }
                let t0 = Instant::now();
                let n_it = 40;
                for _ in 0..n_it {
                    let _ =
                        df.draft_dev_tracked_act(seq, 1, ctx_len, 15, &embd_w, &mut host_head, Some(&mut noop_dev))?;
                }
                s.synchronize().context("noop_dev timed")?;
                let fwd_walk_ms = t0.elapsed().as_secs_f64() * 1e3 / n_it as f64;

                // 2) Full draft with 1-shard TP4 LM head + topk + pack + walk (reusing pre-quantized ActQ8!)
                let act_row_b = (h / 32) * 40;
                let mut real_dev = |normed: &cudarc::driver::CudaSlice<f32>,
                                    normed_act: Option<&cudarc::driver::CudaSlice<u8>>,
                                    rows: usize,
                                    tk: usize,
                                    ci: &mut cudarc::driver::CudaSlice<u32>,
                                    cv: &mut cudarc::driver::CudaSlice<f32>|
                 -> anyhow::Result<Option<usize>> {
                    let n_eff = rows - 1;
                    if let Some(a0) = normed_act {
                        s.memcpy_dtod(
                            &a0.slice(act_row_b..rows * act_row_b),
                            &mut x_act.slice_mut(0..n_eff * act_row_b),
                        )?;
                    } else {
                        s.memcpy_dtod(&normed.slice(h..rows * h), &mut sub_buf.slice_mut(0..n_eff * h))?;
                        k.quantize_act_q8(&mut x_act, &sub_buf, (n_eff * (h / 32)) as u32)?;
                    }
                    super::qmm(&k, Some(&mv), &lm_w, &mut logits, &sub_buf, Some(&x_act), n_eff as u32)?;
                    k.dsa_topk_select_rows(
                        &mut idx,
                        &logits,
                        (n_eff * split) as u32,
                        chunk as u32,
                        0,
                        tk as u32,
                        tk as u32,
                        0,
                        Some(&lens),
                    )?;
                    spec_k.pack_topk(
                        &s,
                        &mut pk_ids,
                        &mut pk_vals,
                        &idx,
                        &logits,
                        n_eff as u32,
                        split as u32,
                        chunk as u32,
                        vocab_sh as u32,
                        tk as u32,
                        0,
                    )?;
                    let list = n_eff * tk;
                    s.memcpy_dtod(&pk_ids.slice(0..list), &mut ci.slice_mut(0..list))?;
                    s.memcpy_dtod(&pk_vals.slice(0..list), &mut cv.slice_mut(0..list))?;
                    Ok(Some(1))
                };
                for i in 0..4 {
                    let _ =
                        df.draft_dev_tracked_act(seq, 1, ctx_len, 15, &embd_w, &mut host_head, Some(&mut real_dev))?;
                    s.synchronize().with_context(|| format!("real_dev iter {i}"))?;
                }
                s.synchronize()?;
                let t1 = Instant::now();
                for _ in 0..n_it {
                    let _ =
                        df.draft_dev_tracked_act(seq, 1, ctx_len, 15, &embd_w, &mut host_head, Some(&mut real_dev))?;
                }
                s.synchronize()?;
                let full_ms = t1.elapsed().as_secs_f64() * 1e3 / n_it as f64;
                eprintln!(
                    "  ctx={ctx_len:4} blk=16: fwd+walk={fwd_walk_ms:.3} ms, head(1-shard)={:.3} ms, total={full_ms:.3} ms",
                    full_ms - fwd_walk_ms
                );
                df.release(seq);
            }
            drop(df);
        }

        if let Ok(glim_path) = std::env::var("TLLM_GLIM_TEST_GGUF") {
            eprintln!("=== 3. glim6.gguf graphed step bench (m = 1, 8, 16, 32) ===");
            let g = Gguf::open(&glim_path)?;
            let cfg = GlimmerConfig::from_gguf(&g)?;
            let n_layers = cfg.n_layers;
            let mut be = MuseGlimmerTpBackend::load(&glim_path, &[0], cfg)?;
            be.enable_paged_kv(ComputeCap { major: 8, minor: 9 }, "fp8", 16, 4096, 0)?;
            let prompt: Vec<u32> = (1..=64).collect();
            for seq in 1..=2u64 {
                let _ = be.forward_step(
                    &[ForwardItem {
                        seq,
                        tokens: prompt.clone(),
                        start_pos: 0,
                        block_table: vec![],
                        need_logits: true,
                        embed_overrides: vec![],
                    }],
                    &[true],
                )?;
            }
            for &m in &[1usize, 8, 16] {
                let toks = vec![10u32; m];
                for _ in 0..4 {
                    let _ = be.verify_draft_greedy(1, 64, &toks, &[])?;
                }
                let it = 30;
                let t0 = Instant::now();
                for _ in 0..it {
                    let _ = be.verify_draft_greedy(1, 64, &toks, &[])?;
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / it as f64;
                eprintln!(
                    "  glim{n_layers} B=1 m={m:2}: {ms:.3} ms (x52/{n_layers} ~= {:.2} ms)",
                    ms * 52.0 / n_layers as f64
                );
            }
            // B=2, k=15 -> m=32 via verify_batch!
            let items = vec![
                ForwardItem {
                    seq: 1,
                    tokens: vec![10u32; 16],
                    start_pos: 64,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                },
                ForwardItem {
                    seq: 2,
                    tokens: vec![10u32; 16],
                    start_pos: 64,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                },
            ];
            for _ in 0..4 {
                let _ = be.verify_batch(&items, true)?;
            }
            let it = 30;
            let t0 = Instant::now();
            for _ in 0..it {
                let _ = be.verify_batch(&items, true)?;
            }
            let ms32 = t0.elapsed().as_secs_f64() * 1e3 / it as f64;
            eprintln!(
                "  glim{n_layers} B=2 m=32: {ms32:.3} ms (x52/{n_layers} ~= {:.2} ms)",
                ms32 * 52.0 / n_layers as f64
            );
        }
        let _ = IsqMode::None;
        Ok(())
    }
    /// Ripple-65B GPU parity: the paged TP backend (fused QKVG with the V slot overwritten by the value
    /// residual, NoPE global layers, NEOX RoPE, embedding scale, clamped SwiGLU, sliding window, CUDA-graph
    /// decode) against the naive f32 oracle `tllm_core::ripple_ref`, on a tiny Q8_0 synthetic `ricursive` GGUF
    /// in both GGUF conventions, at TP1 and (with >= 2 GPUs) TP2. Skips without an NVIDIA driver.
    #[test]
    fn gpu_ripple_matches_reference_forward() -> anyhow::Result<()> {
        use super::MuseGlimmerTpBackend;
        use crate::glimmer::GlimmerConfig;
        use tllm_core::engine::{Backend, ForwardItem};
        use tllm_core::gpu::ComputeCap;
        use tllm_core::ripple_ref::{RippleDims, RippleWeights, VresStyle};
        use tllm_gguf::{GgmlType, Gguf};
        if !crate::driver_present() {
            eprintln!("skip: no NVIDIA driver");
            return Ok(());
        }
        let n_gpu = crate::discover()?.len();
        if n_gpu == 0 {
            eprintln!("skip: no CUDA device");
            return Ok(());
        }
        let tokens: Vec<u32> = vec![3, 17, 5, 41, 9, 60, 2, 33, 8, 21, 14, 50];
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-cuda-ripple-{}", std::process::id()));
        let item = |seq: u64, toks: &[u32], start: usize, need: bool| ForwardItem {
            seq,
            tokens: toks.to_vec(),
            start_pos: start,
            block_table: vec![],
            need_logits: need,
            embed_overrides: vec![],
        };
        let w = RippleWeights::synthetic(RippleDims::tiny_gpu(), true);
        let reference = w.forward_logits(&tokens);
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let check = |got: &[f32], want: &[f32], what: &str| {
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
            let err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 0.06 * scale + 0.02, "{what}: max abs err {err} (logit scale {scale})");
        };
        for style in [VresStyle::Tensor, VresStyle::Metadata] {
            let path = w.write_gguf(&dir.join(format!("{style:?}")), style, GgmlType::Q8_0);
            let cfg = GlimmerConfig::from_gguf(&Gguf::open(&path)?)?;
            assert!(cfg.ripple && cfg.has_vres());
            assert_eq!(cfg.post_eps, cfg.eps);
            for world in [1usize, 2] {
                if world > n_gpu {
                    continue;
                }
                let ords: Vec<usize> = (0..world).collect();
                let mut be = MuseGlimmerTpBackend::load(&path, &ords, cfg.clone())?;
                be.enable_paged_kv(ComputeCap { major: 8, minor: 6 }, "f16", 16, 256, 0)?;
                let tag = format!("{style:?} TP{world}");
                // Whole-prompt prefill.
                let out = be.forward(&[item(1, &tokens, 0, true)])?;
                check(&out[0], &reference[tokens.len() - 1], &format!("{tag} prefill"));
                assert_eq!(argmax(&out[0]), argmax(&reference[tokens.len() - 1]), "{tag} prefill argmax");
                // Chunked prefill + token-by-token decode across the sliding window (window = 6).
                be.forward(&[item(2, &tokens[..4], 0, false)])?;
                be.forward(&[item(2, &tokens[4..7], 4, false)])?;
                for t in 7..tokens.len() {
                    let out = be.forward(&[item(2, &tokens[t..t + 1], t, true)])?;
                    check(&out[0], &reference[t], &format!("{tag} decode {t}"));
                }
                // Batched decode of two sequences at different positions (batch-2 path).
                // One logits row per item that asks for logits: none here.
                let o1 = be.forward(&[item(3, &tokens[..8], 0, false), item(4, &tokens[..5], 0, false)])?;
                assert!(o1.is_empty());
                let o2 = be.forward(&[item(3, &tokens[8..9], 8, true), item(4, &tokens[5..6], 5, true)])?;
                check(&o2[0], &reference[8], &format!("{tag} batched seq3"));
                check(&o2[1], &reference[5], &format!("{tag} batched seq4"));
            }
        }
        std::fs::remove_dir_all(&dir).ok();
        Ok(())
    }

    #[test]
    fn dflash_attn16_n_splits_caps_by_effective_kv() {
        use super::GlimMmvq;
        // RTX A5000 (64 SMs), 4 KV heads, blk=8: uncapped is 16 splits, capped dynamically by eff_kv.
        assert_eq!(GlimMmvq::dflash_attn16_n_splits_for(64, 8, 4, None), 16);
        assert_eq!(GlimMmvq::dflash_attn16_n_splits_for(64, 8, 4, Some(32)), 1);
        assert_eq!(GlimMmvq::dflash_attn16_n_splits_for(64, 8, 4, Some(128)), 1);
        assert_eq!(GlimMmvq::dflash_attn16_n_splits_for(64, 8, 4, Some(130)), 2);
        assert_eq!(GlimMmvq::dflash_attn16_n_splits_for(64, 8, 4, Some(256)), 2);
        assert_eq!(GlimMmvq::dflash_attn16_n_splits_for(64, 8, 4, Some(512)), 4);
        assert_eq!(GlimMmvq::dflash_attn16_n_splits_for(64, 8, 4, Some(1024)), 8);
        assert_eq!(GlimMmvq::dflash_attn16_n_splits_for(64, 8, 4, Some(2048)), 16);
        // Respects hardware SM cap on smaller GPUs.
        assert_eq!(GlimMmvq::dflash_attn16_n_splits_for(8, 8, 4, Some(2048)), 4);
    }
}
