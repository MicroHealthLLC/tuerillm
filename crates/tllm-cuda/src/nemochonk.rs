//! Frontier Multi-GPU `NemoChonk` Hybrid CUDA Backend (`nemochonk` — Nano 95B-A7B & Flash 422B-A24B).
//!
//! Exact, pure-Rust + PTX implementation of Mistral Large 5 (`NemoChonk`) with full multi-GPU
//! Tensor + Expert Parallelism (`TP1..TP8` / `EP8`), `FP8`/`BF16`/`F16` `PagedKvPool`, and
//! `m = B` multi-user continuous batching:
//! 1. **3-Stream Wide Residual Connections (`hc_count = 3`)**: exact per-sublayer `hc_*_read`,
//!    `3×3` `hc_*_mix`, `hc_*_write`, `hc_moe_read` shortcut readout, and `hc_head_read` final readout.
//! 2. **Gated DeltaProduct (`GDP`, `num_householder = 3`)**: head-parallel across `W` GPUs (`24 / 8 = 3`
//!    heads/GPU on Nano, `40 / 8 = 5` heads/GPU on Flash), fused `wqkv_gate` & `w_alpha_beta` GEMMs,
//!    depthwise causal short convolution (`kernel = 4`, SiLU) over `[q | k(0..3) | v(0..3)]`,
//!    exact `-exp(A_log)` bounded log-decay, 3 sequential Householder delta-rule steps per token,
//!    and grouped `RMSNormGated(group_size = 64, norm_before_gate = false, silu)`.
//! 3. **NoPE DSA Sparse MQA + Lightning Indexer**: head-parallel query projection across `W` GPUs
//!    with 1-KV-head MQA (`scale = 1/sqrt(256)`, NoPE), `MistralLarge5Indexer` (`LayerNorm` +
//!    `FP8_E4M3` self-addressed key pool + multi-head ReLU-weighted scoring), and `dsa.sharing`
//!    top-k reuse across layers without their own `indexer.*`.
//! 4. **Clamped Squared-ReLU (`limit = 16.0`) Dense FFN & Shortcut Latent MoE (512 MXFP4 Experts)**:
//!    sigmoid + bias top-10 routing (`"logit"` or `"score"` bias space, `routed_scale = 3.16`),
//!    expert-parallel sharding (`512 / W = 64` resident MXFP4 experts per GPU on `TP8` with
//!    expert-grouped batching, or `ExpertBank` Strata streaming on `W = 1`), tiny latent-space
//!    all-reduce (`768` or `1536` floats!), `ffn_routed_norm`, row-parallel `ffn_latent_up`, and
//!    tensor-parallel shared expert (`ffn_up_shexp` / `ffn_down_shexp`).
//! 5. **Companion Pixtral Vision (`mmproj-*.gguf`) & MTP Speculative Drafter (`mtp-*.gguf`)**.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{
    sys as cu, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use tllm_core::device_sample::{merge_shards, plan as sample_plan, DeviceSampling, SampleCandidates};
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits, StepOutput};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_gguf::{Gguf, Value};

use crate::dflash::PinnedHostD2h;
use crate::expert_cache::ExpertBank;
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::pixtral_vision::PixtralVisionTower;
use crate::ptx::{parse_sample_row, Kernels, NcHcRead, NcHcWrite, RepackedQ8, SAMPLE_OUT_STRIDE};
use crate::quant::{load_f32_vec, load_opt_f32_vec, IsqMode, PreQuantizedHost, QuantWeight};
use crate::tp::{PinnedHostArena, TpEventBarrier, TpGroup};
use crate::unified_moe::{PinnedPlane, SlotTracker, TieredSlotPolicy, UnifiedI8Matrix, UnifiedMoeLayer};

/// Default prefill sub-chunk size (`TLLM_NC_PREFILL_SUBCHUNK` overrides, clamped `128..=4096`).
/// Prefers `4096` when VRAM headroom permits (halving TP ARs, launch overhead, and dense weight
/// reads vs `2048`), with automatic fallback `4096 -> 2048 -> 1024 -> 512` in `allocate_kv_pools`.
const PREFILL_SUBCHUNK: usize = 4096;

fn prefill_subchunk_override() -> Option<usize> {
    std::env::var("TLLM_NC_PREFILL_SUBCHUNK").ok().and_then(|v| v.parse::<usize>().ok()).map(|n| n.clamp(128, 4096))
}

fn prefill_subchunk() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| prefill_subchunk_override().unwrap_or(PREFILL_SUBCHUNK))
}
/// Total paged ring capacity (`2048` blocks of 16 = `32768` tokens, ~16 MiB/GPU in FP8) for MTP.
const MTP_RING_TOKENS: usize = 32_768;
/// Concurrent sequence partitions inside the MTP paged KV ring (`1024` tokens per slot).
const MTP_SEQ_SLOTS: usize = 32;
/// Number of recent main-model hiddens kept per sequence slot in GPU-resident `MtpHead::h_ring`.
/// Covers every steady-state decode/verify sync (`m_sync = 1..=8`, `< 2 MiB/GPU` at `h = 4096`).
const MTP_GPU_RING_ROWS: usize = 8;
/// Prompt-tail hidden states captured on prefill to warm MTP KV immediately before first draft.
const MTP_TAIL_WARMUP: usize = 64;

#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub vocab: usize,
    pub max_context: usize,
    pub n_q_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f64,
    pub eps: f32,
    pub ln_eps: f32,
    pub kv_heads_per_layer: Vec<usize>,
    pub sliding_window: u32,
    pub is_swa: Vec<bool>,
    pub sparse_topk: usize,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub ssm_heads: usize,
    pub ssm_state_dim: usize,
    pub ssm_inner_dim: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_decay_min: Option<f32>,
    pub hc_count: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_latent_size: usize,
    pub moe_sigmoid: bool,
    pub moe_norm_weights: bool,
    pub expert_weights_scale: f32,
    pub router_bias_on_logits: bool,
    pub sqrelu_clamp: f32,
    pub final_softcap: f32,
    pub logit_scale: f32,
    pub mtp_depth: usize,
}

impl NemoChonkConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let b = |k: &str| g.arch_key(k).and_then(Value::as_bool);

        let n_layers = u("block_count").context("nemochonk: missing block_count")? as usize;
        let hidden = u("embedding_length").context("nemochonk: missing embedding_length")? as usize;
        let n_q_heads = u("attention.head_count").unwrap_or(32) as usize;
        let head_dim = u("attention.key_length").map(|x| x as usize).unwrap_or_else(|| hidden / n_q_heads.max(1));
        // NemoChonk DSA attention is NoPE (`rope.dimension_count` absent -> 0).
        let rope_dim = u("rope.dimension_count").map(|x| x as usize).unwrap_or(0).min(head_dim);
        let rope_base = f("rope.freq_base").unwrap_or(10_000.0);
        let eps = f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let ln_eps = f("attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;

        let kv_heads_per_layer: Vec<usize> = match g.arch_key("attention.head_count_kv") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect(),
            Some(v) => vec![v.as_u64().unwrap_or(1) as usize; n_layers],
            None => vec![1; n_layers],
        };
        let sliding_window = u("attention.sliding_window").unwrap_or(0) as u32;
        let is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => vec![sliding_window > 0; n_layers],
        };

        let sparse_topk = u("attention.indexer.top_k").unwrap_or(0) as usize;
        let indexer_heads = u("attention.indexer.head_count").unwrap_or(0) as usize;
        let indexer_dim = u("attention.indexer.key_length").unwrap_or(0) as usize;

        let ssm_heads = u("ssm.time_step_rank").or_else(|| u("ssm.group_count")).unwrap_or(n_q_heads as u64) as usize;
        let ssm_state_dim = u("ssm.state_size").unwrap_or(128) as usize;
        let ssm_inner_dim = u("ssm.inner_size").unwrap_or(hidden as u64) as usize;
        let ssm_conv_kernel = u("ssm.conv_kernel").unwrap_or(4) as usize;
        let ssm_decay_min = f("ssm.decay_min").map(|x| x as f32);
        let hc_count = u("hyper_connection.count").unwrap_or(1).max(1) as usize;

        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let n_experts_used = u("expert_used_count").unwrap_or(0) as usize;
        let moe_latent_size = u("moe_latent_size").unwrap_or(0) as usize;
        let moe_sigmoid = u("expert_gating_func").unwrap_or(2) == 2;
        let moe_norm_weights = b("expert_weights_norm").unwrap_or(true);
        let expert_weights_scale = f("expert_weights_scale").unwrap_or(1.0) as f32;
        let router_bias_on_logits =
            g.arch_key("router_bias_space").and_then(Value::as_str).unwrap_or("score").eq_ignore_ascii_case("logit");
        // NemoChonk's non-gated squared-ReLU defaults to tanh clamp limit 16.0.
        let sqrelu_clamp = f("squared_relu_tanh_clamp_scale").unwrap_or(16.0) as f32;
        let final_softcap = f("final_logit_softcapping").unwrap_or(0.0) as f32;
        let logit_scale = f("logit_scale").unwrap_or(1.0) as f32;
        let vocab = u("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64))
            .context("nemochonk: missing vocab_size")? as usize;
        let max_context = u("context_length").unwrap_or(32768) as usize;
        let mtp_depth = u("mtp_depth").or_else(|| u("nextn_predict_layers")).unwrap_or(3) as usize;

        Ok(Self {
            hidden,
            n_layers,
            vocab,
            max_context,
            n_q_heads,
            head_dim,
            rope_dim,
            rope_base,
            eps,
            ln_eps,
            kv_heads_per_layer,
            sliding_window,
            is_swa,
            sparse_topk,
            indexer_heads,
            indexer_dim,
            ssm_heads,
            ssm_state_dim,
            ssm_inner_dim,
            ssm_conv_kernel,
            ssm_decay_min,
            hc_count,
            n_experts,
            n_experts_used,
            moe_latent_size,
            moe_sigmoid,
            moe_norm_weights,
            expert_weights_scale,
            router_bias_on_logits,
            sqrelu_clamp,
            final_softcap,
            logit_scale,
            mtp_depth,
        })
    }
}

#[derive(Clone)]
struct WideConn {
    read: Vec<f32>,  // [hc_count]
    mix: Vec<f32>,   // [hc_count * hc_count] (`in_s + out_s * hc_count`)
    write: Vec<f32>, // [hc_count]
}

impl WideConn {
    fn identity(hc_count: usize) -> Self {
        let mut mix = vec![0.0f32; hc_count * hc_count];
        for c in 0..hc_count {
            mix[c * hc_count + c] = 1.0;
        }
        let mut read = vec![0.0f32; hc_count];
        read[0] = 1.0;
        Self { read, mix, write: vec![1.0f32; hc_count] }
    }

    fn load(g: &Gguf, s: &Arc<CudaStream>, prefix: &str, hc_count: usize) -> Result<Self> {
        let r_name = format!("{prefix}_read.weight");
        if !g.has_tensor(&r_name) {
            return Ok(Self::identity(hc_count));
        }
        let read = load_f32_vec(g, s, &r_name)?.1;
        let mix = load_f32_vec(g, s, &format!("{prefix}_mix.weight"))?.1;
        let write = load_f32_vec(g, s, &format!("{prefix}_write.weight"))?.1;
        Ok(Self { read, mix, write })
    }
}

/// `TLLM_NC_REPACK=0` disables load-time in-place repacking of `Q8_0` dense weights into
/// `(qs, scales)` (`RepackedQ8`), reverting to raw GGUF `Q8_0` GEMM/GEMV.
fn nc_repack_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_NC_REPACK").is_ok_and(|v| v == "0" || v == "off"))
}

/// `TLLM_NC_MTP_SYNC_BUCKET=0` disables bucketing `total_sync` rows in `run_mtp_sync_and_chain_batch`.
fn nc_mtp_sync_bucket_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_NC_MTP_SYNC_BUCKET").is_ok_and(|v| v == "0" || v == "off"))
}

/// MTP KV blocks per sequence slot, reserving the final block (`num_blocks - 1`) as a dedicated
/// scratch sink for padded dummy rows in bucketed MTP sync CUDA graphs.
#[inline]
fn mtp_blocks_per_slot(num_blocks: usize) -> usize {
    (num_blocks.saturating_sub(1) / MTP_SEQ_SLOTS).max(4)
}

/// Borrow a contiguous sub-slice `[off .. off + len]` of `base` as a non-owning `&CudaSlice<T>`
/// with zero CUDA driver calls (capture-safe; requires `ctx.disable_event_tracking()`).
#[inline]
fn with_device_subslice<T, R>(
    s: &Arc<CudaStream>,
    base: &CudaSlice<T>,
    off: usize,
    len: usize,
    f: impl FnOnce(&CudaSlice<T>) -> R,
) -> R {
    assert!(off.checked_add(len).is_some_and(|end| end <= base.len()));
    let (ptr, _guard) = base.device_ptr(s);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
    let view = core::mem::ManuallyDrop::new(unsafe {
        s.upgrade_device_ptr::<T>(ptr + (off * core::mem::size_of::<T>()) as u64, len)
    });
    f(&view)
}

/// Mutable counterpart of [`with_device_subslice`].
#[inline]
fn with_device_subslice_mut<T, R>(
    s: &Arc<CudaStream>,
    base: &mut CudaSlice<T>,
    off: usize,
    len: usize,
    f: impl FnOnce(&mut CudaSlice<T>) -> R,
) -> R {
    assert!(off.checked_add(len).is_some_and(|end| end <= base.len()));
    let (ptr, _guard) = base.device_ptr_mut(s);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
    let mut view = core::mem::ManuallyDrop::new(unsafe {
        s.upgrade_device_ptr::<T>(ptr + (off * core::mem::size_of::<T>()) as u64, len)
    });
    f(&mut view)
}

#[inline]
fn is_canon_weight(w: &QuantWeight) -> bool {
    w.i8tc.is_some() || w.w4.is_some() || w.w8.is_some() || w.cu8.is_some()
}

fn canon_repack_bytes(w: &QuantWeight) -> usize {
    if !w.n_in.is_multiple_of(32) {
        return 0;
    }
    if crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
        && crate::w4_marlin::W4MarlinKernels::supports_i8tc(w.ty, w.n_in)
    {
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
    if crate::w4_marlin::W4MarlinKernels::supports_direct_repack(w.ty) {
        let np = w.n_out.div_ceil(64) * 64;
        return (w.n_in / 16) * (np / 64) * 32 * 16
            + (w.n_in / 32) * (np / 64) * 8 * 16
            + w.n_in.div_ceil(256) * (np / 64) * 16 * 16;
    }
    0
}

/// Dense projection weight for NemoChonk: either raw GGUF `QuantWeight` or in-place repacked
/// `Q8_0` (`qs` + `scales`, **zero extra persistent VRAM** vs raw 34-byte `Q8_0`).
enum NcWeight {
    Raw(QuantWeight),
    Repacked(RepackedQ8),
}

impl NcWeight {
    fn from_quant(w: QuantWeight, k: &Kernels) -> Result<Self> {
        Self::from_quant_opt(w, k, nc_repack_enabled())
    }

    fn from_quant_opt(w: QuantWeight, k: &Kernels, enable_repack: bool) -> Result<Self> {
        if enable_repack && w.ty == tllm_gguf::GgmlType::Q8_0 && w.n_in.is_multiple_of(64) && k.has_repack_q8() {
            if let Some(rp) = k.repack_q8_0(&w.bytes, w.n_in, w.n_out)? {
                // Ensure the repack kernel finishes reading `w.bytes` before `cuMemFree` reclaims it,
                // keeping peak temporary VRAM during loading bounded to a single tensor!
                k.stream().synchronize()?;
                drop(w);
                return Ok(Self::Repacked(rp));
            }
        }
        Ok(Self::Raw(w))
    }

    #[inline]
    fn n_out(&self) -> usize {
        match self {
            Self::Raw(w) => w.n_out,
            Self::Repacked(rp) => rp.n_out,
        }
    }

    #[inline]
    fn uses_dp4a(&self) -> bool {
        match self {
            Self::Raw(w) => w.uses_dp4a() || is_canon_weight(w),
            Self::Repacked(_) => true,
        }
    }

    #[cfg(test)]
    #[inline]
    fn is_repacked(&self) -> bool {
        matches!(self, Self::Repacked(_))
    }

    /// True when `matmul` at `t_n` rows will consume a `SplitActQ8` activation buffer
    /// (prefill `t_n > 64`, or `9 <= t_n <= 64` when `n_in % 256 != 0`).
    #[inline]
    fn uses_split_q8(&self, t_n: usize) -> bool {
        match self {
            Self::Raw(_) => false,
            Self::Repacked(rp) => t_n > MAX_WS_TOKENS || (t_n > 8 && !rp.n_in.is_multiple_of(256)),
        }
    }
}

/// Which pre-quantized Split-ActQ8 buffer in [`NcRepackScratch`] holds `x` for `mm_repacked_q8`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitSrc {
    /// Not pre-quantized; quantize `x` into `tmp_{qs,sc}` on the fly.
    None,
    /// Already quantized into `norm_{qs,sc}` (shared across projections of `ws.normed`).
    Norm,
    /// Already quantized into `tmp_{qs,sc}` (shared across projections of `shortcut_in`).
    Tmp,
}

/// Column-parallel projection: either a single fused weight (homogeneous quant)
/// or an ordered list of separate shard weights (mixed-quant GGUFs like UD-IQ2_XXS).
enum NcColProj {
    Fused(NcWeight),
    Split(Vec<NcWeight>),
}

impl NcColProj {
    fn from_gguf_parts(
        g: &Gguf,
        s: &Arc<CudaStream>,
        k: &Kernels,
        parts: &[(&str, usize, usize)],
        isq: IsqMode,
    ) -> Result<Self> {
        if parts.is_empty() {
            bail!("NcColProj::from_gguf_parts: empty parts");
        }
        let first_t = g.tensor(parts[0].0)?;
        let same_ty = first_t.dims.len() >= 2
            && parts.iter().all(|&(name, _, _)| {
                g.tensor(name).is_ok_and(|t| t.ty == first_t.ty && t.dims.len() >= 2 && t.dims[0] == first_t.dims[0])
            });
        if same_ty && !std::env::var("TLLM_FUSED_PROJ").is_ok_and(|v| v == "0") {
            return Ok(Self::Fused(NcWeight::from_quant(QuantWeight::concat_2d_col_shards(g, s, parts, isq)?, k)?));
        }
        let mut ws = Vec::with_capacity(parts.len());
        for &(name, r_start, r_cnt) in parts {
            ws.push(NcWeight::from_quant(QuantWeight::load_2d_col_shard(g, s, name, isq, r_start, r_cnt)?, k)?);
        }
        Ok(Self::Split(ws))
    }

    #[inline]
    fn uses_split_q8(&self, t_n: usize) -> bool {
        match self {
            Self::Fused(w) => w.uses_split_q8(t_n),
            Self::Split(ws) => ws.iter().any(|w| w.uses_split_q8(t_n)),
        }
    }

    #[inline]
    fn for_each_weight(&self, mut f: impl FnMut(&NcWeight)) {
        match self {
            Self::Fused(w) => f(w),
            Self::Split(ws) => ws.iter().for_each(f),
        }
    }

    #[inline]
    fn try_for_each_weight_mut(&mut self, mut f: impl FnMut(&mut NcWeight) -> Result<()>) -> Result<()> {
        match self {
            Self::Fused(w) => f(w),
            Self::Split(ws) => {
                for w in ws {
                    f(w)?;
                }
                Ok(())
            }
        }
    }

    #[inline]
    fn n_out(&self) -> usize {
        match self {
            Self::Fused(w) => w.n_out(),
            Self::Split(ws) => ws.iter().map(NcWeight::n_out).sum(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &self,
        repack: &mut NcRepackScratch,
        k: &Kernels,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        split_src: SplitSrc,
        act_tmp: &mut Option<CudaSlice<u8>>,
        m: u32,
        part_tmp: &mut CudaSlice<f32>,
    ) -> Result<()> {
        match self {
            Self::Fused(w) => repack.matmul(k, w, y, x, x_act, split_src, act_tmp, m),
            Self::Split(ws) => {
                let s = k.stream();
                let mut off = 0usize;
                if m == 1 {
                    for w in ws {
                        let nw = w.n_out();
                        with_device_subslice_mut(s, y, off, nw, |ys| {
                            repack.matmul(k, w, ys, x, x_act, split_src, act_tmp, 1)
                        })?;
                        off += nw;
                    }
                    Ok(())
                } else {
                    let total_out = self.n_out();
                    let max_nw = ws.iter().map(NcWeight::n_out).max().unwrap_or(0);
                    let need = (m as usize) * max_nw;
                    if part_tmp.len() < need {
                        *part_tmp = s.alloc_zeros::<f32>(need.next_power_of_two())?;
                    }
                    for w in ws {
                        let nw = w.n_out();
                        with_device_subslice_mut(s, part_tmp, 0, (m as usize) * nw, |bs| {
                            repack.matmul(k, w, bs, x, x_act, split_src, act_tmp, m)
                        })?;
                        k.strided_copy_rows(y, part_tmp, m, nw as u32, nw as u32, 0, total_out as u32, off as u32)?;
                        off += nw;
                    }
                    Ok(())
                }
            }
        }
    }
}

/// Persistent per-GPU scratch for `RepackedQ8` dense GEMMs (`0` dynamic allocs on hot paths;
/// fixed device addresses tracked in [`nc_graph_fingerprint`] for CUDA-graph safety).
struct NcRepackScratch {
    norm_qs: CudaSlice<u8>,
    norm_sc: CudaSlice<f32>,
    tmp_qs: CudaSlice<u8>,
    tmp_sc: CudaSlice<f32>,
    sk_part: CudaSlice<f32>,
    canon: Option<crate::w4_marlin::CanonicalLinear>,
    i8_moe: Option<crate::w4_marlin::I8MoeKernels>,
    i8_perm: CudaSlice<u32>,
    i8_tiles: CudaSlice<u32>,
    i8_tmeta: CudaSlice<u32>,
    i8_gate_tmp: CudaSlice<f32>,
}

const NC_SK_PART_FLOATS: usize = 4 << 20;

impl NcRepackScratch {
    fn allocate(s: &Arc<CudaStream>, rows: usize, max_dim: usize, prefill_only: bool) -> Result<Self> {
        let on = nc_repack_enabled();
        let cap_al = (rows.max(1) + 3) & !3;
        let dim = max_dim.max(64);
        let qs_len = if on { rows.max(1) * dim } else { 1 };
        let sc_len = if on { (dim / 64).max(1) * cap_al * 2 } else { 1 };
        let sk_len = if on && !prefill_only { NC_SK_PART_FLOATS } else { 1 };
        let canon = crate::w4_marlin::CanonicalLinear::load(s.context()).unwrap_or_else(|e| {
            tracing::warn!("NemoChonk: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
            None
        });
        let i8_moe = if crate::w4_marlin::W4MarlinKernels::i8tc_enabled() {
            crate::w4_marlin::I8MoeKernels::load(s.context()).unwrap_or_else(|e| {
                tracing::warn!("NemoChonk: I8MoeKernels PTX failed to load ({e}); using legacy MoE kernels");
                None
            })
        } else {
            None
        };
        Ok(Self {
            norm_qs: s.alloc_zeros::<u8>(qs_len)?,
            norm_sc: s.alloc_zeros::<f32>(sc_len)?,
            tmp_qs: s.alloc_zeros::<u8>(qs_len)?,
            tmp_sc: s.alloc_zeros::<f32>(sc_len)?,
            sk_part: s.alloc_zeros::<f32>(sk_len)?,
            canon,
            i8_moe,
            i8_perm: s.alloc_zeros::<u32>(1)?,
            i8_tiles: s.alloc_zeros::<u32>(4)?,
            i8_tmeta: s.alloc_zeros::<u32>(1)?,
            i8_gate_tmp: s.alloc_zeros::<f32>(1)?,
        })
    }

    fn ensure_bufs(
        s: &Arc<CudaStream>,
        qs: &mut CudaSlice<u8>,
        sc: &mut CudaSlice<f32>,
        m: usize,
        dim: usize,
    ) -> Result<()> {
        let m_al = (m + 3) & !3;
        let need_q = m * dim;
        let need_s = (dim / 64).max(1) * m_al * 2;
        if qs.len() < need_q {
            *qs = s.alloc_zeros::<u8>(need_q)?;
        }
        if sc.len() < need_s {
            *sc = s.alloc_zeros::<f32>(need_s)?;
        }
        Ok(())
    }

    /// Quantize a shared input (`ws.normed`) ONCE into `(norm_qs, norm_sc)`.
    fn quantize_norm(&mut self, k: &Kernels, x: &CudaSlice<f32>, m: usize, dim: usize) -> Result<bool> {
        if m == 0 || dim == 0 || !dim.is_multiple_of(64) || !k.has_repack_q8() {
            return Ok(false);
        }
        Self::ensure_bufs(k.stream(), &mut self.norm_qs, &mut self.norm_sc, m, dim)?;
        k.quant_split_q8_repacked(&mut self.norm_qs, &mut self.norm_sc, x, m as u32, dim as u32)?;
        Ok(true)
    }

    /// Quantize a shared secondary input (`shortcut_in`) ONCE into `(tmp_qs, tmp_sc)`.
    fn quantize_tmp(&mut self, k: &Kernels, x: &CudaSlice<f32>, m: usize, dim: usize) -> Result<bool> {
        if m == 0 || dim == 0 || !dim.is_multiple_of(64) || !k.has_repack_q8() {
            return Ok(false);
        }
        Self::ensure_bufs(k.stream(), &mut self.tmp_qs, &mut self.tmp_sc, m, dim)?;
        k.quant_split_q8_repacked(&mut self.tmp_qs, &mut self.tmp_sc, x, m as u32, dim as u32)?;
        Ok(true)
    }

    /// Execute `y[m, n_out] = x[m, n_in] · Wᵀ` for either raw or repacked [`NcWeight`]:
    /// - `m <= 8`: `gemv_repacked_q8` (coalesced zero-SMEM `dp4a` GEMV on `ActQ8`)
    /// - `9 <= m <= 64` & `n_in % 256 == 0`: `sk_repacked_q8` (Split-K W8A8 MMA on `ActQ8`)
    /// - `m > 64` (or `9 <= m <= 64` & `n_in % 256 != 0`): `mm_repacked_q8` (`128×64` 2-CTA/SM on `SplitActQ8`)
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &mut self,
        k: &Kernels,
        w: &NcWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        split_src: SplitSrc,
        act_tmp: &mut Option<CudaSlice<u8>>,
        m: u32,
    ) -> Result<()> {
        match w {
            NcWeight::Raw(rw) => {
                if let Some(c) = &self.canon {
                    if c.try_matmul(k, rw, y, x, x_act, m)? {
                        return Ok(());
                    }
                }
                rw.matmul(k, y, x, x_act, m)
            }
            NcWeight::Repacked(rp) => {
                if m == 0 {
                    return Ok(());
                }
                let s = k.stream();
                let m_us = m as usize;
                let need_act = m_us * (rp.n_in / 32) * 40;
                if m <= 8 {
                    let act = match x_act.filter(|a| a.len() >= need_act) {
                        Some(a) => a,
                        None => quantize_act_rows(k, s, act_tmp, x, m_us, rp.n_in)?
                            .context("repacked gemv ActQ8 quantize failed")?,
                    };
                    return k.gemv_repacked_q8(y, rp, act, m);
                }
                if m <= MAX_WS_TOKENS as u32 && rp.n_in.is_multiple_of(256) {
                    if self.sk_part.len() < NC_SK_PART_FLOATS {
                        self.sk_part = s.alloc_zeros::<f32>(NC_SK_PART_FLOATS)?;
                    }
                    let act = match x_act.filter(|a| a.len() >= need_act) {
                        Some(a) => a,
                        None => quantize_act_rows(k, s, act_tmp, x, m_us, rp.n_in)?
                            .context("repacked sk ActQ8 quantize failed")?,
                    };
                    return k.sk_repacked_q8(y, &mut self.sk_part, rp, act, m);
                }
                match split_src {
                    SplitSrc::Norm => k.mm_repacked_q8(y, rp, &self.norm_qs, &self.norm_sc, m),
                    SplitSrc::Tmp => k.mm_repacked_q8(y, rp, &self.tmp_qs, &self.tmp_sc, m),
                    SplitSrc::None => {
                        Self::ensure_bufs(s, &mut self.tmp_qs, &mut self.tmp_sc, m_us, rp.n_in)?;
                        k.quant_split_q8_repacked(&mut self.tmp_qs, &mut self.tmp_sc, x, m, rp.n_in as u32)?;
                        k.mm_repacked_q8(y, rp, &self.tmp_qs, &self.tmp_sc, m)
                    }
                }
            }
        }
    }
}

struct NcIndexer {
    idx_slot: usize,
    q_norm_w: CudaSlice<f32>,
    q_norm_b: Option<CudaSlice<f32>>,
    wq_b: NcWeight,
    wk: NcWeight,
    k_norm_w: CudaSlice<f32>,
    k_norm_b: Option<CudaSlice<f32>>,
    proj: NcWeight,
}

#[allow(clippy::large_enum_variant)]
enum NcMixer {
    /// Exact Mistral Large 5 Gated DeltaProduct (`num_householder >= 1`, sharded over `nh_sh` heads).
    Gdp {
        linear_slot: usize,
        nh_sh: usize,
        num_hh: usize,
        head_k: usize,
        head_v: usize,
        wqkv_gate: NcColProj, // `[nh_sh*hk + num_hh*nh_sh*hk + num_hh*nh_sh*hv + nh_sh*hv, hidden]`
        w_ab: NcColProj,      // `[nh_sh + num_hh*nh_sh, hidden]`
        conv_w: Option<CudaSlice<f32>>,
        conv_b: Option<CudaSlice<f32>>,
        a_neg_exp_dev: CudaSlice<f32>, // `[nh_sh]`, negative `-exp(A_log)` on GPU
        dt_bias_dev: CudaSlice<f32>,   // `[nh_sh]` on GPU
        ssm_norm: Option<CudaSlice<f32>>,
        wo: NcWeight, // row-parallel `[hidden, nh_sh * hv]`
    },
    /// Generic packed `ssm_in` / `attn_qkv` linear-attention fallback (synthetic tests).
    LinearFallback {
        linear_slot: usize,
        nh_sh: usize,
        in_proj: NcWeight,
        conv_w: Option<CudaSlice<f32>>,
        conv_b: Option<CudaSlice<f32>>,
        a_neg_exp: Vec<f32>,
        dt_bias: Vec<f32>,
        norm_w: Option<CudaSlice<f32>>,
        out_proj: NcWeight,
    },
    /// DSA Sparse MQA / GQA Attention (`nqh_sh` query heads, `nkvh_sh` KV heads).
    Attention {
        attn_slot: usize,
        nqh_sh: usize,
        nkvh_sh: usize,
        wq: NcWeight,
        wk: NcWeight,
        wv: NcWeight,
        wo: NcWeight,
        q_norm: Option<CudaSlice<f32>>,
        k_norm: Option<CudaSlice<f32>>,
        indexer: Option<NcIndexer>,
    },
}

#[inline]
fn nc_supports_i8_moe(ty: tllm_gguf::GgmlType, n_in: usize) -> bool {
    crate::w4_marlin::W4MarlinKernels::i8tc_enabled() && crate::w4_marlin::W4MarlinKernels::supports_i8_moe(ty, n_in)
}

fn is_3d_exp_dims(dims: &[u64]) -> bool {
    dims.len() >= 3 && dims[3..].iter().all(|&d| d == 1)
}

/// Repack experts `[lo, hi)` of one 3-D GGUF tensor directly into a single-copy `Resident`
/// [`UnifiedI8Matrix`]. Peak temporary VRAM is bounded to one raw expert (`tmp`).
fn load_resident_i8_matrix(
    g: &Gguf,
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    name: &str,
    lo: usize,
    hi: usize,
    tmp: &mut CudaSlice<u8>,
) -> Result<UnifiedI8Matrix> {
    let t = g.tensor(name)?;
    if !is_3d_exp_dims(&t.dims) {
        bail!("{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    }
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    if lo >= hi || hi > n_exp {
        bail!("{name}: bad expert range {lo}..{hi} of {n_exp}");
    }
    if n_exp > 512 || !nc_supports_i8_moe(t.ty, n_in) {
        bail!("{name}: resident TLLM-INT8 unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})", t.ty);
    }
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    if raw.len() != per * n_exp {
        bail!("{name}: byte size {} != {per} * {n_exp}", raw.len());
    }
    if tmp.len() < per {
        bail!("{name}: temp buffer {} < expert size {per}", tmp.len());
    }

    let mut kind = crate::w4_marlin::I8tcKind::Q8_0;
    let mut weights = Vec::with_capacity(hi - lo);
    let mut global_indices = Vec::with_capacity(hi - lo);
    for e in lo..hi {
        s.memcpy_htod(&raw[e * per..(e + 1) * per], &mut tmp.slice_mut(0..per))?;
        let w = w4k.repack_i8tc(s, tmp, t.ty, n_in, n_out)?;
        kind = w.kind;
        weights.push(w);
        global_indices.push(e);
    }
    s.synchronize()?;
    UnifiedI8Matrix::from_resident(s, kind, n_in, n_out, n_exp, weights, &global_indices)
}

/// Repack experts `[lo, hi)` of one 3-D expert tensor expert-by-expert directly into sharded
/// page-locked host `(p0, p1, p2)` planes (`(hi - lo) * b{0,1,2}` bytes, zero duplicate copy) and
/// wrap them in [`UnifiedI8Matrix::from_tiered_pinned_sharded`]. Peak VRAM is bounded to one expert
/// (`tmp` + one `I8tcWeight`).
#[allow(clippy::too_many_arguments)]
fn load_tiered_i8_matrix(
    g: &Gguf,
    ctx: &Arc<cudarc::driver::CudaContext>,
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    name: &str,
    lo: usize,
    hi: usize,
    n_slots: usize,
    tmp: &mut CudaSlice<u8>,
) -> Result<(UnifiedI8Matrix, tllm_gguf::GgmlType)> {
    let t = g.tensor(name)?;
    if !is_3d_exp_dims(&t.dims) {
        bail!("{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    }
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    if lo >= hi || hi > n_exp {
        bail!("{name}: bad expert range {lo}..{hi} of {n_exp}");
    }
    if n_exp > 512 || !nc_supports_i8_moe(t.ty, n_in) {
        bail!("{name}: tiered TLLM-INT8 fallback unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})", t.ty);
    }
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    if raw.len() != per * n_exp {
        bail!("{name}: byte size {} != {per} * {n_exp}", raw.len());
    }
    if tmp.len() < per {
        bail!("{name}: temp buffer {} < expert size {per}", tmp.len());
    }

    let n_local = hi - lo;
    let mut kind = crate::w4_marlin::I8tcKind::Q8_0;
    let mut b0 = 0usize;
    let mut b1 = 0usize;
    let mut b2 = 0usize;
    let mut p0: Option<PinnedPlane> = None;
    let mut p1: Option<PinnedPlane> = None;
    let mut p2: Option<PinnedPlane> = None;

    for e in lo..hi {
        s.memcpy_htod(&raw[e * per..(e + 1) * per], &mut tmp.slice_mut(0..per))?;
        let w = w4k.repack_i8tc(s, tmp, t.ty, n_in, n_out)?;
        if e == lo {
            kind = w.kind;
            b0 = w.p0.len();
            b1 = w.p1.len();
            b2 = w.p2.as_ref().map_or(0, CudaSlice::len);
            p0 = Some(PinnedPlane::zeros(n_local * b0));
            p1 = Some(PinnedPlane::zeros(n_local * b1));
            p2 = (b2 > 0).then(|| PinnedPlane::zeros(n_local * b2));
        } else if w.p0.len() != b0 || w.p1.len() != b1 || w.p2.as_ref().map_or(0, CudaSlice::len) != b2 {
            bail!("{name}: expert {e} repacked plane size mismatch");
        }
        let local_e = e - lo;
        s.memcpy_dtoh(&w.p0, p0.as_mut().context("missing p0 plane")?.slice_mut(local_e * b0, b0))?;
        s.memcpy_dtoh(&w.p1, p1.as_mut().context("missing p1 plane")?.slice_mut(local_e * b1, b1))?;
        if let (Some(wp2), Some(dst2)) = (w.p2.as_ref(), p2.as_mut()) {
            s.memcpy_dtoh(wp2, dst2.slice_mut(local_e * b2, b2))?;
        }
    }
    s.synchronize()?;
    let mat = UnifiedI8Matrix::from_tiered_pinned_sharded(
        ctx,
        s,
        kind,
        n_in,
        n_out,
        n_exp,
        lo,
        hi,
        n_slots,
        p0.context("missing p0 plane")?,
        p1.context("missing p1 plane")?,
        p2,
        b0,
        b1,
        b2,
    )?;
    Ok((mat, t.ty))
}

/// Per-rank load-time budget and scratch state for direct-from-GGUF [`UnifiedMoeLayer`] loading.
struct NcExpertLoadCtx {
    canon: Option<crate::w4_marlin::CanonicalLinear>,
    has_i8_moe: bool,
    budget: u64,
    tiered_reserve: u64,
    tiered_slots_override: Option<usize>,
    repack_tmp: Option<CudaSlice<u8>>,
    layer_i8_need: Vec<u64>,
    layer_dense_est: Vec<u64>,
    output_est: u64,
    ws_est: u64,
    n_res_unified: usize,
    n_tiered_unified: usize,
    n_raw_sharded: usize,
    n_legacy_bank: usize,
    tiered_logged: bool,
    t0: std::time::Instant,
}

impl NcExpertLoadCtx {
    fn new(
        g: &Gguf,
        ctx: &Arc<cudarc::driver::CudaContext>,
        s: &Arc<CudaStream>,
        cfg: &NemoChonkConfig,
        world: usize,
        vram_expert_budget: Option<u64>,
    ) -> Result<Self> {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for NemoChonk
        unsafe {
            let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
        }
        let i8_on = crate::w4_marlin::W4MarlinKernels::i8tc_enabled();
        let canon = if i8_on {
            crate::w4_marlin::CanonicalLinear::load(ctx).unwrap_or_else(|e| {
                tracing::warn!("NemoChonk: CanonicalLinear PTX failed to load ({e}); keeping legacy MoE path");
                None
            })
        } else {
            None
        };
        let has_i8_moe = if i8_on && canon.is_some() {
            crate::w4_marlin::I8MoeKernels::load(ctx)
                .unwrap_or_else(|e| {
                    tracing::warn!("NemoChonk: I8MoeKernels PTX failed to load ({e}); keeping legacy MoE path");
                    None
                })
                .is_some()
        } else {
            false
        };

        let n_local = cfg.n_experts.checked_div(world).unwrap_or(0);
        let mut layer_i8_need = vec![0u64; cfg.n_layers];
        let mut layer_dense_est = vec![0u64; cfg.n_layers];
        let mut peak_per_raw = 0usize;
        let can_try_layers = canon.is_some() && has_i8_moe && cfg.n_experts > 0 && cfg.n_experts <= 512 && n_local > 0;

        for il in 0..cfg.n_layers {
            let p = format!("blk.{il}");
            let u_name = format!("{p}.ffn_up_exps.weight");
            let d_name = format!("{p}.ffn_down_exps.weight");
            let g_name = format!("{p}.ffn_gate_exps.weight");
            if let (Ok(u_t), Ok(d_t)) = (g.tensor(&u_name), g.tensor(&d_name)) {
                if is_3d_exp_dims(&u_t.dims) && is_3d_exp_dims(&d_t.dims) {
                    let (u_in, u_out) = (u_t.dims[0] as usize, u_t.dims[1] as usize);
                    let (d_in, d_out) = (d_t.dims[0] as usize, d_t.dims[1] as usize);
                    peak_per_raw = peak_per_raw
                        .max(u_t.ty.bytes_for((u_in * u_out) as u64))
                        .max(d_t.ty.bytes_for((d_in * d_out) as u64));
                    let g_t_opt = g.tensor(&g_name).ok();
                    if let Some(g_t) = g_t_opt {
                        if is_3d_exp_dims(&g_t.dims) {
                            peak_per_raw = peak_per_raw
                                .max(g_t.ty.bytes_for((g_t.dims[0] as usize * g_t.dims[1] as usize) as u64));
                        }
                    }
                    let gate_ok = g_t_opt.is_none_or(|g_t| {
                        is_3d_exp_dims(&g_t.dims)
                            && g_t.dims[2] as usize == cfg.n_experts
                            && nc_supports_i8_moe(g_t.ty, g_t.dims[0] as usize)
                    });
                    if can_try_layers
                        && u_t.dims[2] as usize == cfg.n_experts
                        && d_t.dims[2] as usize == cfg.n_experts
                        && nc_supports_i8_moe(u_t.ty, u_in)
                        && nc_supports_i8_moe(d_t.ty, d_in)
                        && gate_ok
                    {
                        let ub =
                            crate::w4_marlin::W4MarlinKernels::i8tc_bytes(u_t.ty, u_in, u_out).saturating_mul(n_local);
                        let db =
                            crate::w4_marlin::W4MarlinKernels::i8tc_bytes(d_t.ty, d_in, d_out).saturating_mul(n_local);
                        let gb = g_t_opt.map_or(0, |g_t| {
                            crate::w4_marlin::W4MarlinKernels::i8tc_bytes(
                                g_t.ty,
                                g_t.dims[0] as usize,
                                g_t.dims[1] as usize,
                            )
                            .saturating_mul(n_local)
                        });
                        let n_mats = if g_t_opt.is_some() { 3 } else { 2 };
                        let ptr_overhead = n_mats * 3 * cfg.n_experts * std::mem::size_of::<u64>();
                        layer_i8_need[il] = (ub + db + gb + ptr_overhead) as u64;
                    }
                }
            }
            let prefix = format!("blk.{il}.");
            for t in &g.tensors {
                let name = t.name.as_str();
                if !name.starts_with(&prefix) || name.ends_with("_exps.weight") {
                    continue;
                }
                let replicated = name.contains(".hc_")
                    || name.contains("_norm")
                    || name.contains(".ssm_a")
                    || name.contains(".ssm_conv1d")
                    || name.contains(".ssm_dt")
                    || name.contains(".ffn_gate_inp")
                    || name.contains(".exp_probs_b")
                    || name.contains(".ffn_latent_down")
                    || name.contains(".indexer.");
                let bytes = t.n_bytes() as u64;
                layer_dense_est[il] =
                    layer_dense_est[il].saturating_add(if replicated { bytes } else { bytes / world.max(1) as u64 });
            }
        }
        let lm_name = if g.has_tensor("output.weight") { "output.weight" } else { "token_embd.weight" };
        let output_est = g.tensor(lm_name).map_or(0, |t| (t.n_bytes() / world.max(1)) as u64);
        let all_dense_est = layer_dense_est.iter().copied().sum::<u64>().saturating_add(output_est);
        let ws_est: u64 = 512 << 20;

        let free = ctx.mem_get_info()?.0 as u64;
        let reserve =
            std::env::var("TLLM_NC_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(3000) << 20;
        let tiered_reserve =
            std::env::var("TLLM_NC_TIERED_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512) << 20;
        let tiered_slots_override = std::env::var("TLLM_NC_TIERED_SLOTS").ok().and_then(|v| v.parse::<usize>().ok());
        let budget = match std::env::var("TLLM_NC_EXPERT_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
            Some(mb) => mb << 20,
            None => match (vram_expert_budget, world) {
                (Some(b), 1) => b,
                _ => free.saturating_sub(reserve).saturating_sub(all_dense_est),
            },
        };
        let repack_tmp = if can_try_layers && peak_per_raw > 0 && layer_i8_need.iter().any(|&b| b > 0) {
            Some(s.alloc_zeros::<u8>(peak_per_raw + 64)?)
        } else {
            None
        };
        Ok(Self {
            canon,
            has_i8_moe,
            budget,
            tiered_reserve,
            tiered_slots_override,
            repack_tmp,
            layer_i8_need,
            layer_dense_est,
            output_est,
            ws_est,
            n_res_unified: 0,
            n_tiered_unified: 0,
            n_raw_sharded: 0,
            n_legacy_bank: 0,
            tiered_logged: false,
            t0: std::time::Instant::now(),
        })
    }

    #[inline]
    fn can_use_unified(&self, il: usize) -> bool {
        self.canon.is_some()
            && self.has_i8_moe
            && self.repack_tmp.is_some()
            && self.layer_i8_need.get(il).copied().unwrap_or(0) > 0
    }

    #[inline]
    fn remaining_dense_est(&self, il: usize) -> u64 {
        self.layer_dense_est.get(il + 1..).unwrap_or(&[]).iter().copied().sum::<u64>().saturating_add(self.output_est)
    }

    fn log_summary(&self, gi: usize) {
        if self.n_res_unified > 0 || self.n_tiered_unified > 0 {
            tracing::info!(
                rank = gi,
                resident_unified = self.n_res_unified,
                tiered_unified = self.n_tiered_unified,
                raw_fallback = self.n_raw_sharded,
                legacy_bank = self.n_legacy_bank,
                ms = format_args!("{:.1}", self.t0.elapsed().as_secs_f64() * 1e3),
                "NemoChonk: UnifiedMoeLayer expert setup complete"
            );
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum NcExperts {
    /// Single-copy GPU-resident [`UnifiedMoeLayer`] (`TLLM-INT8` `(p0, p1, p2)` bytes, zero duplicate
    /// raw buffers). Dispatches zero-sort `launch_m1` at `M=1` and `BM=16` `launch_grouped` at `M>=2`.
    ResidentUnified(UnifiedMoeLayer),
    /// Tiered [`UnifiedMoeLayer`] backed by pinned host RAM + bounded VRAM slot pool with
    /// LocalMaxxer decay/hysteresis, Strata lookahead protection, and slot-sized wave splitting.
    /// Uses `Mutex` (not `RefCell`) so `&NcLayer` stays `Sync` for `TpGroup::parallel_for`.
    TieredUnified { exp_start: usize, exp_end: usize, layer: Box<std::sync::Mutex<UnifiedMoeLayer>> },
    /// Expert-parallel resident raw fallback owning global experts `[exp_start .. exp_start + up.len())`,
    /// used when `I8MoeKernels` is unavailable or a tensor format is unsupported by `supports_i8tc`.
    Sharded {
        exp_start: usize,
        #[allow(dead_code)]
        gate: Option<Vec<QuantWeight>>,
        up: Vec<QuantWeight>,
        #[allow(dead_code)]
        down: Vec<QuantWeight>,
        gate_ptrs_dev: Option<CudaSlice<u64>>,
        up_ptrs_dev: CudaSlice<u64>,
        down_ptrs_dev: CudaSlice<u64>,
        gate_ty: tllm_gguf::GgmlType,
        up_ty: tllm_gguf::GgmlType,
        down_ty: tllm_gguf::GgmlType,
    },
    /// Legacy single-GPU Strata VRAM + Pinned-Host tiered expert bank fallback when
    /// `vram_expert_budget` is set and `I8MoeKernels` is unavailable or format is unsupported.
    Tiered(ExpertBank),
}

impl NcExperts {
    fn expert_ff_dim(&self) -> usize {
        match self {
            Self::ResidentUnified(layer) => layer.up.dims().1,
            Self::TieredUnified { layer, .. } => layer.lock().unwrap_or_else(|e| e.into_inner()).up.dims().1,
            Self::Sharded { up, .. } => up.first().map_or(1, |w| w.n_out),
            Self::Tiered(b) => b.expert_ff_dim(),
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum NcFfn {
    None,
    Dense {
        gate: Option<NcWeight>,
        up: NcWeight,   // col-parallel `[n_ff/W, hidden]`
        down: NcWeight, // row-parallel `[hidden, n_ff/W]`
        act_kind: u32,
    },
    Moe {
        hc_moe_read: Option<Vec<f32>>,
        pre_exp_norm: Option<CudaSlice<f32>>,
        router: NcWeight,
        router_bias: Option<Vec<f32>>,
        router_bias_dev: Option<CudaSlice<f32>>,
        latent_down: Option<NcWeight>, // replicated `[latent_dim, hidden]`
        routed_norm: Option<CudaSlice<f32>>,
        latent_up_sh: Option<NcWeight>, // row-parallel `[hidden, latent_dim/W]`
        /// Replicated full `[hidden, latent_dim]` (decode AR fold, see [`nc_fold_ar_enabled`]).
        latent_up_full: Option<NcWeight>,
        latent_col_start: usize,
        latent_col_count: usize,
        experts: NcExperts,
        shared: Option<(Option<NcWeight>, NcWeight, NcWeight)>, // TP-sharded
        act_kind: u32,
    },
}

struct NcLayer {
    hc_attn: WideConn,
    mixer_norm: CudaSlice<f32>,
    mixer: NcMixer,
    hc_ffn: WideConn,
    ffn_norm: Option<CudaSlice<f32>>,
    ffn: NcFfn,
}

/// Companion sequential MTP block (`blk.{L}` from `mtp-*.gguf`), sharded across `W` GPUs.
struct MtpHead {
    enorm: Vec<Option<CudaSlice<f32>>>,
    hnorm: Vec<Option<CudaSlice<f32>>>,
    eh_proj: Vec<NcWeight>, // replicated `[hidden, 2*hidden]` per GPU
    attn_norm: Vec<CudaSlice<f32>>,
    attn_wq: Vec<NcWeight>,
    attn_wk: Vec<NcWeight>,
    attn_wv: Vec<NcWeight>,
    attn_wo: Vec<NcWeight>,
    ffn_norm: Vec<CudaSlice<f32>>,
    ffn: Vec<NcFfn>,
    shared_head_norm: Vec<CudaSlice<f32>>,
    kv_pools: Vec<PagedKvPool>,
    /// Persistent per-GPU `[MTP_SEQ_SLOTS * hidden]` buffer carrying `prev_h` across sequential
    /// and batched MTP draft steps (eliminates per-draft `alloc_zeros` / `cuMemAlloc` churn).
    prev_h: Vec<CudaSlice<f32>>,
    /// Per-GPU ring buffer `[MTP_SEQ_SLOTS * MTP_GPU_RING_ROWS * hidden]` holding recent
    /// main-model pre-`output_norm` `hc_head_read` hiddens on device (zero D2H/H2D round-trips!).
    h_ring: Vec<CudaSlice<f32>>,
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
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { &mut *self.ptr.add(idx) }
    }
}

/// Zero `len` `f32` elements on `s` via `cuMemsetD32Async` (write-only DRAM traffic, no `zero_buf`
/// read, and capturable as a `MEMSET` node inside CUDA graphs).
#[inline]
fn zero_f32_async(s: &Arc<CudaStream>, dst: &mut CudaSlice<f32>, len: usize) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let mut view = dst.slice_mut(0..len);
    let (ptr, _guard) = view.device_ptr_mut(s);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
    unsafe { cu::cuMemsetD32Async(ptr, 0, len, s.cu_stream()) }.result()?;
    Ok(())
}

pub(crate) struct SyncCell(std::cell::UnsafeCell<CudaSlice<f32>>);
// SAFETY: Disjoint per-GPU writes separated from cross-GPU peer reads by `TpEventBarrier` + `std::sync::Barrier`.
unsafe impl Sync for SyncCell {}
impl SyncCell {
    pub(crate) fn new(s: CudaSlice<f32>) -> Self {
        Self(std::cell::UnsafeCell::new(s))
    }
    pub(crate) fn get(&self) -> *mut CudaSlice<f32> {
        self.0.get()
    }
}

#[inline]
fn dev_addr_f32(s: &CudaStream, sl: &CudaSlice<f32>) -> u64 {
    let (p, _guard) = sl.device_ptr(s);
    p
}

#[inline]
fn dev_addr_u8(s: &CudaStream, sl: &CudaSlice<u8>) -> u64 {
    let (p, _guard) = sl.device_ptr(s);
    p
}

const MAX_WS_TOKENS: usize = 64;
const MAX_MOE_MICRO_BATCH: usize = 64;

/// Per-GPU device-sampling scratch buffers (`sample_candidates_f32`), lazily allocated on first
/// sampled decode step (outside CUDA graph capture).
struct NcSampleBufs {
    out: CudaSlice<f32>,
    inv_t: CudaSlice<f32>,
    seed: CudaSlice<u64>,
    out_pin: PinnedHostD2h,
    rank_seeds_h: Vec<u64>,
}

/// Pre-allocated per-GPU workspace (`MAX_WS_TOKENS = 64` for persistent decode / MTP verify /
/// `m = B` batch decode, or `t_n` for a prefill sub-chunk), eliminating all ~6,400 per-step
/// `cuMemAlloc` / `cuMemFree` global driver locks!
struct NcGpuWorkspace {
    cap_rows: usize,
    /// Post-all-reduce hc write + next readout(s) fusion (`None`: kernel missing / prefill ws).
    fuse: Option<Arc<NcFuseK>>,
    ids: CudaSlice<u32>,
    x0: CudaSlice<f32>,
    streams: Vec<CudaSlice<f32>>,
    next_streams: Vec<CudaSlice<f32>>,
    tmp: CudaSlice<f32>,
    read_buf: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    shortcut_buf: CudaSlice<f32>,
    acc: CudaSlice<f32>,
    recv: CudaSlice<f32>,
    act_norm: Option<CudaSlice<u8>>,
    /// Dedicated `ActQ8` scratch for `ws.shortcut_buf` (fused in post-AR `hc_write_fused`, kept
    /// live across the mixer for `exec_ffn_shard`'s MoE router + latent_down projections).
    act_sc: Option<CudaSlice<u8>>,
    act_a: Option<CudaSlice<u8>>,
    act_b: Option<CudaSlice<u8>>,
    /// Pre-allocated Split-ActQ8 + Split-K scratch for in-place `RepackedQ8` dense GEMMs.
    repack: NcRepackScratch,
    // GDP scratch:
    gdp_qkvg: CudaSlice<f32>,
    gdp_ab: CudaSlice<f32>,
    gdp_vout: CudaSlice<f32>,
    /// Lazily grown `TLLM_GDP_PAR` prologue scratch (`t_n * (conv_dim + ab_dim)` floats).
    gdp_scratch: CudaSlice<f32>,
    // Attention + DSA Indexer scratch:
    attn_q: CudaSlice<f32>,
    attn_k: CudaSlice<f32>,
    attn_v: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    cos_dev: CudaSlice<f32>,
    sin_dev: CudaSlice<f32>,
    slots_dev: CudaSlice<u32>,
    seq_lens_dev: CudaSlice<u32>,
    btable_dev: CudaSlice<u32>,
    idx_k_raw: CudaSlice<f32>,
    idx_k_norm: CudaSlice<f32>,
    idx_q_in: CudaSlice<f32>,
    idx_q_all: CudaSlice<f32>,
    idx_w_dev: CudaSlice<f32>,
    idx_scores: CudaSlice<f32>,
    dsa_sel_bufs: Vec<CudaSlice<u32>>,
    dsa_sel_lens: Vec<Option<u32>>,
    dsa_rows: DsaRowsScratch,
    q_one: CudaSlice<f32>,
    a_one: CudaSlice<f32>,
    // FFN + On-GPU MoE scratch:
    ffn_inter: CudaSlice<f32>,
    ffn_up: CudaSlice<f32>,
    moe_r_logits: CudaSlice<f32>,
    moe_z_lat: CudaSlice<f32>,
    moe_z_lat_act: CudaSlice<u8>,
    moe_top_ids: CudaSlice<u32>,
    moe_top_w: CudaSlice<f32>,
    moe_exp_counts: CudaSlice<u32>,
    moe_exp_pairs: CudaSlice<u32>,
    /// Compacted active local-expert list + its length (`nc_moe_group_active`).
    moe_active: CudaSlice<u32>,
    moe_n_active: CudaSlice<u32>,
    moe_inter: CudaSlice<f32>,
    moe_inter_act: CudaSlice<u8>,
    moe_lat_slice: CudaSlice<f32>,
    moe_routed_part: CudaSlice<f32>,
    pinned: PinnedHostArena,
    /// Page-locked host staging buffer for single-sync batched `AllGreedy` (`best_ids` + `best_vals`) D2H.
    greedy_pin: PinnedHostD2h,
    // LM head + batched GDP pointers:
    logits: CudaSlice<f32>,
    best_ids: CudaSlice<u32>,
    best_vals: CudaSlice<f32>,
    last_x: CudaSlice<f32>,
    last_tmp: CudaSlice<f32>,
    last_n: CudaSlice<f32>,
    mtp_fused: CudaSlice<f32>,
    mtp_x: CudaSlice<f32>,
    /// Flat `MtpHead::h_ring` destination row indices `[cap_rows]` for single-launch scatter.
    mtp_ring_dst_idx: CudaSlice<u32>,
    batch_conv_ptrs: Vec<CudaSlice<u64>>,
    batch_delta_ptrs: Vec<CudaSlice<u64>>,
    /// CSR row offsets `[n_seqs + 1]` for multi-sequence / single-sequence GDP verify snapshots.
    gdp_row_starts: CudaSlice<u32>,
    /// Lazily grown per-row GDP verify snapshots (`verify_snap_cap` rows per linear layer) so
    /// `truncate_seq` restores partial MTP rejections in ~10 us with zero full-model replay.
    verify_snap_cap: usize,
    verify_snap_conv: Vec<CudaSlice<f32>>,
    verify_snap_delta: Vec<CudaSlice<f32>>,
    /// Pointer/length tables for single-launch `nc_copy_multi_f32` snapshot restore.
    restore_dst_ptrs: CudaSlice<u64>,
    restore_src_ptrs: CudaSlice<u64>,
    restore_lens: CudaSlice<u32>,
    /// Lazily allocated on-device sampling buffers (`TLLM_DEVICE_SAMPLE`).
    samp: Option<NcSampleBufs>,
    /// Per-seq GDP state pointers last uploaded into entry 0 of `batch_*_ptrs` by the
    /// single-token path (`[conv0, delta0, conv1, ..]`); cleared when the batched path reuses them.
    single_ptrs: Vec<u64>,
    /// Per-seq GDP state pointers last uploaded into `batch_*_ptrs` by the batched path
    /// (`[b_n, conv0_0..conv0_{B-1}, delta0_0..delta0_{B-1}, ...]`); cleared by the single-token path.
    batch_ptrs: Vec<u64>,
    /// CUDA-graph replay of the single-token and batched decode layer loops (`TLLM_NC_GRAPH=0` disables).
    graph: Option<NcDecodeGraphs>,
}

impl NcGpuWorkspace {
    /// Estimate total per-GPU VRAM bytes for `NcGpuWorkspace` + `pf_{o,d,lat}_cells` at `rows`.
    fn estimate_prefill_bytes(cfg: &NemoChonkConfig, layers: &[NcLayer], world: usize, rows: usize) -> u64 {
        let r = rows.max(1);
        let h = cfg.hidden.max(1);
        let hc_cnt = cfg.hc_count.max(1);
        let lat_dim = cfg.moe_latent_size.max(h);
        let mut max_qkvg = 1usize;
        let mut max_ab = 1usize;
        let mut max_gate = 1usize;
        let mut max_q = (cfg.n_q_heads / world.max(1)).max(1) * cfg.head_dim.max(1);
        let mut max_kv = cfg.head_dim.max(1);
        let mut max_ff = h;
        let mut max_lat_sh = (lat_dim / world.max(1)).max(32);
        for lw in layers {
            match &lw.mixer {
                NcMixer::Gdp { nh_sh, num_hh, head_k, head_v, .. } => {
                    let qd = nh_sh * head_k;
                    let kd = num_hh * qd;
                    let vd = num_hh * nh_sh * head_v;
                    let gd = nh_sh * head_v;
                    max_qkvg = max_qkvg.max(qd + kd + vd + gd);
                    max_ab = max_ab.max(nh_sh + num_hh * nh_sh);
                    max_gate = max_gate.max(gd);
                }
                NcMixer::Attention { nqh_sh, nkvh_sh, .. } => {
                    max_q = max_q.max(nqh_sh * cfg.head_dim);
                    max_kv = max_kv.max(nkvh_sh * cfg.head_dim);
                }
                NcMixer::LinearFallback { in_proj, .. } => {
                    max_qkvg = max_qkvg.max(in_proj.n_out());
                }
            }
            match &lw.ffn {
                NcFfn::Dense { up, .. } => {
                    max_ff = max_ff.max(up.n_out());
                }
                NcFfn::Moe { latent_col_count, shared, .. } => {
                    max_lat_sh = max_lat_sh.max(*latent_col_count);
                    if let Some((_, su, _)) = shared {
                        max_ff = max_ff.max(su.n_out());
                    }
                }
                NcFfn::None => {}
            }
        }
        let n_exp = cfg.n_experts.max(1);
        let top_k = cfg.n_experts_used.clamp(1, n_exp);
        let idx_dim = cfg.indexer_dim.max(1);
        let idx_heads = cfg.indexer_heads.max(1);
        let next_s_mult = if fused_hc_enabled() { 0 } else { hc_cnt };
        let f32_elems = r
            * ((hc_cnt + next_s_mult + 5 + 2) * h // streams, next_streams?, x0/tmp/read/norm/shortcut, pf_o/pf_d
            + 3 * lat_dim // acc, recv, pf_lat
            + max_qkvg + max_ab + max_gate
            + 2 * max_q + 2 * max_kv
            + 2 * idx_dim + h + idx_heads * idx_dim + idx_heads
            + 2 * max_ff
            + n_exp + lat_dim + max_lat_sh + h
            + top_k);
        let repack_bytes = if nc_repack_enabled() {
            let max_split_dim = h.max(max_q).max(max_ff).max(max_gate).max(lat_dim);
            let r_al = (r + 3) & !3;
            2 * ((r * max_split_dim) as u64 + ((max_split_dim / 64).max(1) * r_al * 8) as u64)
        } else {
            0
        };
        // Add ~32 MiB slack for fixed-size scratch (`moe_inter`, `btable_dev`, `idx_scores`, etc.).
        (f32_elems as u64) * 4 + repack_bytes + (32 << 20)
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate(
        s: &Arc<CudaStream>,
        cfg: &NemoChonkConfig,
        layers: &[NcLayer],
        world: usize,
        vocab_sh: usize,
        n_lin: usize,
        rows: usize,
        prefill_only: bool,
    ) -> Result<Self> {
        let r = rows.max(1);
        let h = cfg.hidden.max(1);
        let hc_cnt = cfg.hc_count.max(1);
        let lat_dim = cfg.moe_latent_size.max(h);
        // Decode rows also all-reduce `[latent | shared]` in one message (AR fold).
        let max_red = if prefill_only { r * lat_dim } else { r * (lat_dim + h) };

        let mut max_qkvg = 1usize;
        let mut max_ab = 1usize;
        let mut max_gate = 1usize;
        let mut max_q = (cfg.n_q_heads / world.max(1)).max(1) * cfg.head_dim.max(1);
        let mut max_nqh_sh = (cfg.n_q_heads / world.max(1)).max(1);
        let mut max_kv = cfg.head_dim.max(1);
        let mut max_ff = h;
        let mut max_exp_ff = 256usize;
        let mut max_lat_sh = (lat_dim / world.max(1)).max(32);
        let mut lin_conv_dims = vec![0usize; n_lin];
        let mut lin_state_elems = vec![0usize; n_lin];

        for lw in layers {
            match &lw.mixer {
                NcMixer::Gdp { linear_slot, nh_sh, num_hh, head_k, head_v, .. } => {
                    let qd = nh_sh * head_k;
                    let kd = num_hh * qd;
                    let vd = num_hh * nh_sh * head_v;
                    let gd = nh_sh * head_v;
                    let cd = qd + kd + vd;
                    max_qkvg = max_qkvg.max(cd + gd);
                    max_ab = max_ab.max(nh_sh + num_hh * nh_sh);
                    max_gate = max_gate.max(gd);
                    if *linear_slot < n_lin {
                        lin_conv_dims[*linear_slot] = cd;
                        lin_state_elems[*linear_slot] = nh_sh * head_k * head_v;
                    }
                }
                NcMixer::Attention { nqh_sh, nkvh_sh, .. } => {
                    max_nqh_sh = max_nqh_sh.max(*nqh_sh);
                    max_q = max_q.max(nqh_sh * cfg.head_dim);
                    max_kv = max_kv.max(nkvh_sh * cfg.head_dim);
                }
                NcMixer::LinearFallback { in_proj, .. } => {
                    max_qkvg = max_qkvg.max(in_proj.n_out());
                }
            }
            match &lw.ffn {
                NcFfn::Dense { up, .. } => {
                    max_ff = max_ff.max(up.n_out());
                }
                NcFfn::Moe { latent_col_count, experts, shared, .. } => {
                    max_lat_sh = max_lat_sh.max(*latent_col_count);
                    max_exp_ff = max_exp_ff.max(experts.expert_ff_dim());
                    if let Some((_, su, _)) = shared {
                        max_ff = max_ff.max(su.n_out());
                    }
                }
                NcFfn::None => {}
            }
        }

        let persist_decode = !prefill_only && r <= MAX_WS_TOKENS;
        let n_exp = cfg.n_experts.max(1);
        let top_k = cfg.n_experts_used.clamp(1, n_exp);
        let moe_batch = r.clamp(1, MAX_MOE_MICRO_BATCH);
        let max_act_dim = h.max(max_q).max(max_ff).max(max_exp_ff).max(lat_dim).max(2 * h);
        let max_split_dim =
            if prefill_only { h.max(max_q).max(max_ff).max(max_gate).max(lat_dim) } else { max_act_dim.max(max_gate) };
        let repack = NcRepackScratch::allocate(s, r, max_split_dim, prefill_only)?;
        let act_rows = if persist_decode { r } else { 1 };
        let act_bytes = act_rows * max_act_dim.div_ceil(32).max(1) * 40;
        let act_sc_bytes = act_rows * h.div_ceil(32).max(1) * 40;
        let idx_dim = cfg.indexer_dim.max(1);
        let idx_heads = cfg.indexer_heads.max(1);
        let topk_cap = cfg.sparse_topk.max(1);
        let rope_half = (cfg.rope_dim / 2).max(1);

        let next_stream_rows = if prefill_only && fused_hc_enabled() { 1 } else { r * h };
        let mut streams = Vec::with_capacity(hc_cnt);
        let mut next_streams = Vec::with_capacity(hc_cnt);
        for _ in 0..hc_cnt {
            streams.push(s.alloc_zeros::<f32>(r * h)?);
            next_streams.push(s.alloc_zeros::<f32>(next_stream_rows)?);
        }
        let mut dsa_sel_bufs = Vec::with_capacity(r);
        for _ in 0..r {
            dsa_sel_bufs.push(s.alloc_zeros::<u32>(topk_cap)?);
        }
        let mut batch_conv_ptrs = Vec::with_capacity(n_lin);
        let mut batch_delta_ptrs = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            batch_conv_ptrs.push(s.alloc_zeros::<u64>(r)?);
            batch_delta_ptrs.push(s.alloc_zeros::<u64>(r)?);
        }

        let logit_rows = if prefill_only { 1 } else { r };
        let mtp_rows = if prefill_only { 1 } else { r * h };
        let mtp_fused_rows = if prefill_only { 1 } else { r * 2 * h };

        // `NcFuseK::for_stream` is cached per CUDA context (`nc_fuse_reg`), so prefill/overflow
        // workspaces reuse the already-loaded module with zero JIT overhead and get fused
        // post-AR `hc_write + next_read2 + rms_norm` (saving ~11 GiB HBM traffic per 2k subchunk!).
        let fuse = match NcFuseK::for_stream(s) {
            Ok(f) => Some(f),
            Err(e) => {
                if persist_decode {
                    tracing::warn!("NcFuseK unavailable ({e:#}); unfused post-AR / fallback verify path");
                }
                None
            }
        };
        // Pre-allocate `verify_snap` (`cap = r = 64`), `dsa_rows`, `btable_dev`, `idx_scores`, and
        // `gdp_scratch` once at decode-workspace init so normal traffic (`B = 1..64`, `ctx <= 128k`)
        // never lazily grows buffers or invalidates cached CUDA graphs (`nc_graph_fingerprint`).
        let conv_hist = cfg.ssm_conv_kernel.saturating_sub(1);
        let prealloc_snap = persist_decode && n_lin > 0 && lin_state_elems.iter().all(|&e| e > 0);
        let verify_snap_cap = if prealloc_snap { r } else { 0 };
        let mut verify_snap_conv = Vec::with_capacity(n_lin);
        let mut verify_snap_delta = Vec::with_capacity(n_lin);
        for sl in 0..n_lin {
            if prealloc_snap {
                let c_elems = (conv_hist * lin_conv_dims[sl]).max(1);
                let d_elems = lin_state_elems[sl].max(1);
                verify_snap_conv.push(s.alloc_zeros::<f32>(verify_snap_cap * c_elems)?);
                verify_snap_delta.push(s.alloc_zeros::<f32>(verify_snap_cap * d_elems)?);
            } else {
                verify_snap_conv.push(s.alloc_zeros::<f32>(1)?);
                verify_snap_delta.push(s.alloc_zeros::<f32>(1)?);
            }
        }
        let (dsa_sel_init, dsa_scores_init, dsa_part_init) = if persist_decode && cfg.sparse_topk > 0 {
            let sel_n = (r * cfg.sparse_topk).next_power_of_two();
            let ctx_bucket = cfg.max_context.clamp(64, 131_072).next_power_of_two();
            let scores_n = (r * ctx_bucket).min(8 << 20);
            let part_n = (512 * max_nqh_sh * (cfg.head_dim + 2)).next_power_of_two();
            (sel_n, scores_n, part_n)
        } else {
            (1, 1, 1)
        };
        let btable_init = if persist_decode { 524_288 } else { 65_536 };
        let idx_scores_init = if persist_decode { 131_072 } else { 65_536 };
        let gdp_scratch_init =
            if persist_decode && n_lin > 0 { (r * (max_qkvg + max_ab)).next_power_of_two() } else { 1 };
        let restore_n = (2 * n_lin).max(1);
        Ok(Self {
            cap_rows: r,
            fuse,
            ids: s.alloc_zeros::<u32>(r)?,
            x0: s.alloc_zeros::<f32>(r * h)?,
            streams,
            next_streams,
            tmp: s.alloc_zeros::<f32>(r * h)?,
            read_buf: s.alloc_zeros::<f32>(r * h)?,
            normed: s.alloc_zeros::<f32>(r * h)?,
            shortcut_buf: s.alloc_zeros::<f32>(r * h)?,
            acc: s.alloc_zeros::<f32>(max_red)?,
            recv: s.alloc_zeros::<f32>(max_red)?,
            act_norm: Some(s.alloc_zeros::<u8>(act_bytes)?),
            act_sc: Some(s.alloc_zeros::<u8>(act_sc_bytes)?),
            act_a: Some(s.alloc_zeros::<u8>(act_bytes)?),
            act_b: Some(s.alloc_zeros::<u8>(act_bytes)?),
            repack,
            gdp_qkvg: s.alloc_zeros::<f32>(r * max_qkvg)?,
            gdp_ab: s.alloc_zeros::<f32>(r * max_ab)?,
            gdp_vout: s.alloc_zeros::<f32>(r * max_gate)?,
            gdp_scratch: s.alloc_zeros::<f32>(gdp_scratch_init)?,
            attn_q: s.alloc_zeros::<f32>(r * max_q)?,
            attn_k: s.alloc_zeros::<f32>(r * max_kv)?,
            attn_v: s.alloc_zeros::<f32>(r * max_kv)?,
            attn_out: s.alloc_zeros::<f32>(r * max_q)?,
            cos_dev: s.alloc_zeros::<f32>(r * rope_half)?,
            sin_dev: s.alloc_zeros::<f32>(r * rope_half)?,
            slots_dev: s.alloc_zeros::<u32>(r)?,
            seq_lens_dev: s.alloc_zeros::<u32>(r)?,
            btable_dev: s.alloc_zeros::<u32>(btable_init)?,
            idx_k_raw: s.alloc_zeros::<f32>(r * idx_dim)?,
            idx_k_norm: s.alloc_zeros::<f32>(r * idx_dim)?,
            idx_q_in: s.alloc_zeros::<f32>(r * h)?,
            idx_q_all: s.alloc_zeros::<f32>(r * idx_heads * idx_dim)?,
            idx_w_dev: s.alloc_zeros::<f32>(r * idx_heads)?,
            idx_scores: s.alloc_zeros::<f32>(idx_scores_init)?,
            dsa_sel_bufs,
            dsa_sel_lens: vec![None; r],
            dsa_rows: DsaRowsScratch {
                sel: s.alloc_zeros::<u32>(dsa_sel_init)?,
                scores: s.alloc_zeros::<f32>(dsa_scores_init)?,
                part: s.alloc_zeros::<f32>(dsa_part_init)?,
                ready: false,
            },
            q_one: s.alloc_zeros::<f32>(max_q)?,
            a_one: s.alloc_zeros::<f32>(max_q)?,
            ffn_inter: s.alloc_zeros::<f32>(r * max_ff)?,
            ffn_up: s.alloc_zeros::<f32>(r * max_ff)?,
            moe_r_logits: s.alloc_zeros::<f32>(r * n_exp)?,
            moe_z_lat: s.alloc_zeros::<f32>(r * lat_dim)?,
            moe_z_lat_act: s.alloc_zeros::<u8>(moe_batch * lat_dim.div_ceil(32).max(1) * 40)?,
            moe_top_ids: s.alloc_zeros::<u32>(r * top_k)?,
            moe_top_w: s.alloc_zeros::<f32>(r * top_k)?,
            moe_exp_counts: s.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?,
            moe_exp_pairs: s.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize * 64)?,
            moe_active: s.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?,
            moe_n_active: s.alloc_zeros::<u32>(1)?,
            moe_inter: s.alloc_zeros::<f32>(moe_batch * top_k * max_exp_ff)?,
            moe_inter_act: s.alloc_zeros::<u8>(moe_batch * top_k * max_exp_ff.div_ceil(32).max(1) * 40)?,
            moe_lat_slice: s.alloc_zeros::<f32>(r * max_lat_sh)?,
            moe_routed_part: s.alloc_zeros::<f32>(r * h)?,
            pinned: PinnedHostArena::new(s.context()),
            greedy_pin: PinnedHostD2h::new(s.context(), 2 * r * core::mem::size_of::<u32>()),
            logits: s.alloc_zeros::<f32>(logit_rows * vocab_sh.max(1))?,
            best_ids: s.alloc_zeros::<u32>(r)?,
            best_vals: s.alloc_zeros::<f32>(r)?,
            last_x: s.alloc_zeros::<f32>(r.clamp(1, MTP_TAIL_WARMUP) * h)?,
            last_tmp: s.alloc_zeros::<f32>(r.clamp(1, MTP_TAIL_WARMUP) * h)?,
            last_n: s.alloc_zeros::<f32>(if prefill_only { h } else { r * h })?,
            mtp_fused: s.alloc_zeros::<f32>(mtp_fused_rows)?,
            mtp_x: s.alloc_zeros::<f32>(mtp_rows)?,
            mtp_ring_dst_idx: s.alloc_zeros::<u32>(r)?,
            batch_conv_ptrs,
            batch_delta_ptrs,
            gdp_row_starts: s.alloc_zeros::<u32>(r + 1)?,
            verify_snap_cap,
            verify_snap_conv,
            verify_snap_delta,
            restore_dst_ptrs: s.alloc_zeros::<u64>(restore_n)?,
            restore_src_ptrs: s.alloc_zeros::<u64>(restore_n)?,
            restore_lens: s.alloc_zeros::<u32>(restore_n)?,
            samp: None,
            single_ptrs: Vec::new(),
            batch_ptrs: Vec::new(),
            graph: None,
        })
    }

    /// Ensure per-row GDP verify snapshot buffers hold at least `need_rows` rows (allocated lazily
    /// outside CUDA graph capture; pointers are included in [`nc_graph_fingerprint`]).
    fn ensure_verify_snap(
        &mut self,
        s: &Arc<CudaStream>,
        conv_dims: &[usize],
        state_elems: &[usize],
        conv_hist: usize,
        need_rows: usize,
    ) -> Result<()> {
        if need_rows == 0 || conv_dims.is_empty() || self.verify_snap_cap >= need_rows {
            return Ok(());
        }
        let cap = need_rows.next_power_of_two().clamp(4, self.cap_rows.max(4));
        for sl in 0..conv_dims.len() {
            let c_elems = (conv_hist * conv_dims[sl]).max(1);
            let d_elems = state_elems[sl].max(1);
            self.verify_snap_conv[sl] = s.alloc_zeros::<f32>(cap * c_elems)?;
            self.verify_snap_delta[sl] = s.alloc_zeros::<f32>(cap * d_elems)?;
        }
        self.verify_snap_cap = cap;
        Ok(())
    }
}

/// Per-GPU CUDA-graph state for the single-sequence `t_n == 1` decode layer loop: a second
/// `Kernels` bound to a capturable stream plus one instantiated graph per launch-shape key.
/// Everything the loop touches lives in fixed buffers (workspace, cells, KV/indexer pools, the
/// workspace's GDP pointer tables), the all-reduces are the device-counter spin kernel, and the
/// only sequence-length-dependent launch shapes are keyed: the dense DSA attention's split count
/// and the sparse DSA indexer's key-capacity bucket. Graphs are dropped whenever an address
/// baked into them changes (`fingerprint`), e.g. a lazily grown DSA scratch buffer.
struct NcDecodeGraphs {
    k: Kernels,
    s: Arc<CudaStream>,
    graphs: HashMap<NcGraphKey, SendGraph>,
    /// Keys run eagerly once at the current fingerprint (lazy scratch is sized): capturable.
    warm: std::collections::HashSet<NcGraphKey>,
    batch_graphs: HashMap<NcBatchGraphKey, SendGraph>,
    batch_warm: std::collections::HashSet<NcBatchGraphKey>,
    fingerprint: Vec<u64>,
    /// Graph nodes (kernels + memcpys) of the last capture, for the launch-count report.
    last_nodes: usize,
    /// One graph per MTP draft-chain step (`TLLM_NC_MTP_GRAPH=0` disables the chain).
    mtp_graphs: HashMap<NcMtpGraphKey, SendGraph>,
    mtp_warm: std::collections::HashSet<NcMtpGraphKey>,
    /// One graph per MTP sync-pass shape `(total_sync, b_n, bt_len)` (`TLLM_NC_MTP_SYNC_GRAPH=0` disables).
    mtp_sync_graphs: HashMap<NcMtpSyncGraphKey, SendGraph>,
    mtp_sync_warm: std::collections::HashSet<NcMtpSyncGraphKey>,
    mtp_fingerprint: Vec<u64>,
    /// Device-resident draft-chain buffers + pick kernels (`None` until first use / unavailable).
    chain: Option<NcMtpChain>,
    chain_tried: bool,
}

/// MTP draft-chain step graph key: `(b_n, draft slot, MTP block-table length)`.
type NcMtpGraphKey = (u32, u32, u32);
/// MTP sync-pass graph key: `(total_sync_rows, b_n, MTP block-table length)`.
type NcMtpSyncGraphKey = (u32, u32, u32);

/// Most draft tokens one device-resident MTP chain produces.
const MTP_CHAIN_MAX: usize = 16;

/// Floats per rank in the packed cross-rank argmax buffer (`nc_mtp_pack_best`).
const NC_PACK: usize = 8;

/// `TLLM_NC_GDP_FUSED_NORM=0` reverts the GDP output gate + grouped RMSNorm (+ ActQ8) from the
/// single `gdp_gate_norm_quant_q8` launch to the 2-4 launch chain.
fn gdp_fused_norm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_GDP_FUSED_NORM").map_or(true, |v| v != "0"))
}

/// `TLLM_NC_FUSE_POST_AR=0` disables [`NcFuseK`] (post-all-reduce hc write + next readouts).
fn nc_fuse_post_ar_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_FUSE_POST_AR").map_or(true, |v| v != "0"))
}

/// `TLLM_NC_MTP_NO_REPLAY=0` reverts partial MTP rejection from zero-replay per-token GDP
/// snapshot restore to the legacy full-model replay path.
fn nc_mtp_no_replay_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_MTP_NO_REPLAY").map_or(true, |v| v != "0"))
}

/// `TLLM_NC_GDP_FAST=0` reverts GDP verify/decode from the register-resident delta-rule scan
/// back to `nc_gdp_verify_snap_f32` / `gdp_fused_tokens`.
fn nc_gdp_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_GDP_FAST").map_or(true, |v| v != "0"))
}

/// `TLLM_NC_GDP_CHUNK=0` reverts single-sequence GDP prefill (`t_n >= 16`) from the chunkwise
/// parallel WY representation back to `gdp_prefill_par`.
fn nc_gdp_chunk_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_GDP_CHUNK").map_or(true, |v| v != "0"))
}

/// `TLLM_NC_BATCH_MTP=0` disables batched MTP speculative verification (`batched_verify`) at `B >= 2`.
fn nc_batch_mtp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_BATCH_MTP").map_or(true, |v| v != "0"))
}

/// `TLLM_NC_BATCH_MTP_DRAFT=0` disables batched MTP drafting (`propose_draft_batch`) at `B >= 2`,
/// reverting to sequential per-sequence `propose_draft`.
fn nc_batch_mtp_draft_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_BATCH_MTP_DRAFT").map_or(true, |v| v != "0"))
}

/// `TLLM_NC_MTP_DEV_HIDDENS=0` disables the per-GPU device-resident MTP hidden ring buffer
/// (`MtpHead::h_ring`), reverting to host D2H/H2D round-trips (`mtp_hiddens`).
fn nc_mtp_dev_hiddens_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_MTP_DEV_HIDDENS").map_or(true, |v| v != "0"))
}

/// `TLLM_NC_MTP_SYNC_GRAPH=0` disables CUDA graph capture of the MTP sync pass (`m_sync = 1..=64`).
fn nc_mtp_sync_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_MTP_SYNC_GRAPH").map_or(true, |v| v != "0")) && nc_mtp_graph_enabled()
}

/// `TLLM_DEVICE_SAMPLE=0` keeps sampled decode on the full-logits host path.
fn nc_device_sample_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_DEVICE_SAMPLE").is_ok_and(|v| v == "0"))
}

/// Minimum candidate prefix each TP shard gathers (`TLLM_DEVICE_SAMPLE_K`, default 128).
fn nc_device_sample_kwant() -> u32 {
    static K: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("TLLM_DEVICE_SAMPLE_K").ok().and_then(|v| v.parse().ok()).unwrap_or(128).clamp(1, 256)
    })
}

/// Independent per-TP-rank Gumbel noise seed (`gi == 0` preserves `seed`; other ranks use an
/// orthogonal SplitMix64 multiplier so `(gi, local_tok)` never collides with `math::sample_uniform`).
#[inline]
fn shard_seed(seed: u64, gi: usize) -> u64 {
    seed ^ (gi as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
}

/// `nc_fuse2.rs`: the hyper-connection write of an all-reduced block output fused with the next
/// consumer's readout + RMSNorm (and the MoE shortcut readout), plus the zero-replay GDP verify
/// snapshot & multi-copy restore kernels.
struct NcFuseK {
    _module: Arc<CudaModule>,
    _module_sm80: Option<Arc<CudaModule>>,
    write_read2: CudaFunction,
    /// `nc_hc_write_read2_norm_quant_f32`: post-AR hc write + 1..2 readouts + RMSNorm + ActQ8.
    write_read2_quant: Option<CudaFunction>,
    /// `add_f32` (`out = a + b`) launched on raw pointers (operands at offsets into a cell).
    add: CudaFunction,
    /// `nc_gdp_verify_snap_f32`: multi-/single-seq GDP verify with per-token state snapshots.
    gdp_verify_snap: Option<CudaFunction>,
    /// `nc_gdp_verify_prep_f32`: register-resident GDP prologue (conv + SiLU + L2 norm + alpha/beta).
    gdp_verify_prep: Option<CudaFunction>,
    /// `nc_gdp_scan_tj8_ks16_f32`: coalesced register-resident GDP delta-rule scan (`HK == 128`).
    gdp_scan_tj8_ks16: Option<CudaFunction>,
    /// Existing prefill prologue & conv-state commit (reused with chunked WY scan).
    gdp_prep_tokens: Option<CudaFunction>,
    gdp_prep_chunk: Option<CudaFunction>,
    gdp_conv_commit: Option<CudaFunction>,
    /// Tensor-core (`mma.sync.m16n8k16.f32.f16.f16.f32`, `sm_80+`) chunkwise GDP WY + scan.
    gdp_chunk_wy_f16: Option<CudaFunction>,
    gdp_chunk_scan_mma: Option<CudaFunction>,
    /// `nc_copy_multi_f32`: single-launch restore of all GDP layers' `(conv_state, delta_state)`.
    copy_multi: Option<CudaFunction>,
    /// `nc_mtp_gather_h_f32`: gather rows from `MtpHead::h_ring` or `ws.mtp_x`.
    mtp_gather_h: Option<CudaFunction>,
    /// `nc_mtp_scatter_h_f32`: scatter main-model hiddens into `MtpHead::h_ring`.
    mtp_scatter_h: Option<CudaFunction>,
    /// `nc_mtp_pack_best_batch_f32`: batched device-resident cross-rank argmax pack.
    mtp_pack_batch: Option<CudaFunction>,
    /// `nc_mtp_pick_best_batch_f32`: batched device-resident cross-rank argmax pick.
    mtp_pick_batch: Option<CudaFunction>,
}

type NcFuseReg = std::sync::Mutex<HashMap<usize, Arc<NcFuseK>>>;

fn nc_fuse_reg() -> &'static NcFuseReg {
    static REG: std::sync::OnceLock<NcFuseReg> = std::sync::OnceLock::new();
    REG.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Block size of `nc_hc_write_read2_norm_f32` (power of two, `<= 1024`).
const NC_FUSE_THREADS: u32 = 1024;

/// Readouts that consume the streams right after a write: `a` -> `ws.normed` (+ `ws.read_buf`),
/// optional `b` (MoE shortcut) -> `ws.shortcut_buf`.
#[derive(Clone, Copy)]
struct HcNextReads<'a> {
    a: (&'a [f32], &'a CudaSlice<f32>),
    b: Option<(&'a [f32], &'a CudaSlice<f32>)>,
}

impl NcFuseK {
    /// Load (once per context; never call inside a graph capture) and register for [`Self::cached`].
    fn for_stream(s: &Arc<CudaStream>) -> Result<Arc<Self>> {
        let key = s.context().cu_ctx() as usize;
        if let Some(f) = nc_fuse_reg().lock().unwrap().get(&key) {
            return Ok(f.clone());
        }
        let module = s.context().load_module(cudarc::nvrtc::Ptx::from_src(crate::ptx::KERNELS_PTX))?;
        let write_read2 = module.load_function("nc_hc_write_read2_norm_f32")?;
        let write_read2_quant = module.load_function("nc_hc_write_read2_norm_quant_f32").ok();
        let add = module.load_function("add_f32")?;
        let gdp_verify_snap = module.load_function("nc_gdp_verify_snap_f32").ok();
        let gdp_verify_prep = module.load_function("nc_gdp_verify_prep_f32").ok();
        let gdp_scan_tj8_ks16 = module.load_function("nc_gdp_scan_tj8_ks16_f32").ok();
        let gdp_prep_tokens = module.load_function("gdp_prep_tokens_f32").ok();
        let gdp_prep_chunk = module.load_function("nc_gdp_prep_chunk_f32").ok();
        let gdp_conv_commit = module.load_function("gdp_conv_state_commit_f32").ok();
        let (module_sm80, gdp_chunk_wy_f16, gdp_chunk_scan_mma) = {
            let major = s
                .context()
                .attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .unwrap_or(0);
            if major >= 8 {
                match s.context().load_module(cudarc::nvrtc::Ptx::from_src(crate::ptx::KERNELS_PTX_SM80)) {
                    Ok(m80) => {
                        let wy = m80.load_function("nc_gdp_chunk_wy_f16_f32").ok();
                        let sc = m80.load_function("nc_gdp_chunk_scan_mma_f16").ok();
                        (Some(m80), wy, sc)
                    }
                    Err(e) => {
                        tracing::warn!("NcFuseK sm_80 module load failed ({e:#}); using fallback GDP prefill");
                        (None, None, None)
                    }
                }
            } else {
                (None, None, None)
            }
        };
        let copy_multi = module.load_function("nc_copy_multi_f32").ok();
        let mtp_gather_h = module.load_function("nc_mtp_gather_h_f32").ok();
        let mtp_scatter_h = module.load_function("nc_mtp_scatter_h_f32").ok();
        let mtp_pack_batch = module.load_function("nc_mtp_pack_best_batch_f32").ok();
        let mtp_pick_batch = module.load_function("nc_mtp_pick_best_batch_f32").ok();
        let f = Arc::new(Self {
            _module: module,
            _module_sm80: module_sm80,
            write_read2,
            write_read2_quant,
            add,
            gdp_verify_snap,
            gdp_verify_prep,
            gdp_scan_tj8_ks16,
            gdp_prep_tokens,
            gdp_prep_chunk,
            gdp_conv_commit,
            gdp_chunk_wy_f16,
            gdp_chunk_scan_mma,
            copy_multi,
            mtp_gather_h,
            mtp_scatter_h,
            mtp_pack_batch,
            mtp_pick_batch,
        });
        nc_fuse_reg().lock().unwrap().insert(key, f.clone());
        Ok(f)
    }

    fn has_gdp_verify_snap(&self) -> bool {
        self.gdp_verify_snap.is_some()
    }

    fn has_gdp_fast(&self) -> bool {
        self.gdp_verify_prep.is_some() && self.gdp_scan_tj8_ks16.is_some()
    }

    fn has_gdp_chunk_mma(&self) -> bool {
        (self.gdp_prep_chunk.is_some() || self.gdp_prep_tokens.is_some())
            && self.gdp_conv_commit.is_some()
            && self.gdp_chunk_wy_f16.is_some()
            && self.gdp_chunk_scan_mma.is_some()
    }

    /// Extra f32 elements required after `conv_out + ab_out` for Tensor-Core chunkwise WY (`f16`).
    #[inline]
    fn gdp_chunk_mma_elems(t_n: usize, nh_sh: usize, head_v: usize) -> usize {
        let n_chunks = t_n.div_ceil(16);
        let n_ch = nh_sh * n_chunks;
        // w[48*128] + kt[128*48] + u[48*hv] + q[16*128] + p[16*48] in f16 (half f32) + alpha f32
        let f16_elems = n_ch * (48 * 128 + 128 * 48 + 48 * head_v + 16 * 128 + 16 * 48);
        3 + f16_elems.div_ceil(2) + n_ch
    }

    /// Launch `nc_gdp_prep_chunk_f32` (or `gdp_prep_tokens_f32`) + `gdp_conv_state_commit_f32`.
    #[allow(clippy::too_many_arguments)]
    fn launch_gdp_prep_and_commit(
        &self,
        s: &Arc<CudaStream>,
        scratch: &mut CudaSlice<f32>,
        conv_out_elems: usize,
        qkvg_all: &CudaSlice<f32>,
        ab_all: &CudaSlice<f32>,
        conv_w: Option<&CudaSlice<f32>>,
        conv_b: Option<&CudaSlice<f32>>,
        a_neg_exp: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        conv_state_ptrs: &CudaSlice<u64>,
        t_n: u32,
        nh_sh: u32,
        num_hh: u32,
        head_k: u32,
        head_v: u32,
        kernel_size: u32,
        decay_min: Option<f32>,
    ) -> Result<()> {
        let f_commit = self.gdp_conv_commit.as_ref().context("gdp_conv_state_commit_f32 missing")?;
        let conv_out_ptr: u64 = dev_addr_f32(s, scratch);
        let ab_out_ptr: u64 = conv_out_ptr + (conv_out_elems * 4) as u64;
        let cw_ptr: u64 = conv_w.map_or(0, |b| dev_addr_f32(s, b));
        let cb_ptr: u64 = conv_b.map_or(0, |b| dev_addr_f32(s, b));
        let (has_dmin, dmin): (u32, f32) = match decay_min {
            Some(v) => (1, v),
            None => (0, 0.0),
        };
        let batched: u32 = 0;
        if let (Some(f_chunk), true) =
            (self.gdp_prep_chunk.as_ref(), head_k <= 128 && head_v <= 128 && num_hh <= 4 && kernel_size <= 4)
        {
            let mut lb = s.launch_builder(f_chunk);
            lb.arg(&conv_out_ptr)
                .arg(&ab_out_ptr)
                .arg(qkvg_all)
                .arg(ab_all)
                .arg(&cw_ptr)
                .arg(&cb_ptr)
                .arg(a_neg_exp)
                .arg(dt_bias)
                .arg(conv_state_ptrs)
                .arg(&t_n)
                .arg(&nh_sh)
                .arg(&num_hh)
                .arg(&head_k)
                .arg(&head_v)
                .arg(&kernel_size)
                .arg(&has_dmin)
                .arg(&dmin);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: (nh_sh, t_n.div_ceil(16), 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 8_192,
                })
            }?;
        } else {
            let f_prep = self.gdp_prep_tokens.as_ref().context("gdp_prep_tokens_f32 missing")?;
            let mut lb = s.launch_builder(f_prep);
            lb.arg(&conv_out_ptr)
                .arg(&ab_out_ptr)
                .arg(qkvg_all)
                .arg(ab_all)
                .arg(&cw_ptr)
                .arg(&cb_ptr)
                .arg(a_neg_exp)
                .arg(dt_bias)
                .arg(conv_state_ptrs)
                .arg(&nh_sh)
                .arg(&num_hh)
                .arg(&head_k)
                .arg(&head_v)
                .arg(&kernel_size)
                .arg(&has_dmin)
                .arg(&dmin)
                .arg(&batched);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                lb.launch(LaunchConfig { grid_dim: (nh_sh, t_n, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
            }?;
        }

        if kernel_size > 1 {
            let q_dim = nh_sh * head_k;
            let conv_dim = q_dim + num_hh * q_dim + num_hh * nh_sh * head_v;
            let total_qkvg = conv_dim + nh_sh * head_v;
            let null_u64 = 0u64;
            let mut lbc = s.launch_builder(f_commit);
            lbc.arg(conv_state_ptrs)
                .arg(&null_u64)
                .arg(qkvg_all)
                .arg(&t_n)
                .arg(&conv_dim)
                .arg(&total_qkvg)
                .arg(&kernel_size)
                .arg(&batched);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                lbc.launch(LaunchConfig {
                    grid_dim: (conv_dim.div_ceil(256).max(1), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }?;
        }
        Ok(())
    }

    /// Launch `nc_gdp_chunk_wy_f16_f32` + `nc_gdp_chunk_scan_mma_f16`.
    #[allow(clippy::too_many_arguments)]
    fn launch_gdp_chunk_mma(
        &self,
        s: &Arc<CudaStream>,
        v_out: &mut CudaSlice<f32>,
        scratch: &mut CudaSlice<f32>,
        conv_out_elems: usize,
        ab_out_elems: usize,
        delta_state_ptrs: &CudaSlice<u64>,
        t_n: u32,
        nh_sh: u32,
        head_v: u32,
    ) -> Result<()> {
        let f_wy = self.gdp_chunk_wy_f16.as_ref().context("nc_gdp_chunk_wy_f16_f32 missing")?;
        let f_scan = self.gdp_chunk_scan_mma.as_ref().context("nc_gdp_chunk_scan_mma_f16 missing")?;
        let n_chunks = t_n.div_ceil(16);
        let n_ch = (nh_sh * n_chunks) as usize;
        let base = dev_addr_f32(s, scratch);
        let conv_out_ptr = base;
        let ab_out_ptr = base + (conv_out_elems * 4) as u64;
        let w_ptr = (ab_out_ptr + (ab_out_elems * 4) as u64 + 15) & !15;
        let kt_ptr = w_ptr + (n_ch * 48 * 128 * 2) as u64;
        let u_ptr = kt_ptr + (n_ch * 128 * 48 * 2) as u64;
        let q_ptr = u_ptr + (n_ch * 48 * head_v as usize * 2) as u64;
        let p_ptr = q_ptr + (n_ch * 16 * 128 * 2) as u64;
        let alpha_ptr = p_ptr + (n_ch * 16 * 48 * 2) as u64;

        let mut lb = s.launch_builder(f_wy);
        lb.arg(&w_ptr)
            .arg(&kt_ptr)
            .arg(&u_ptr)
            .arg(&q_ptr)
            .arg(&p_ptr)
            .arg(&alpha_ptr)
            .arg(&conv_out_ptr)
            .arg(&ab_out_ptr)
            .arg(&t_n)
            .arg(&nh_sh)
            .arg(&head_v);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (nh_sh, n_chunks, 1), block_dim: (256, 1, 1), shared_mem_bytes: 44_992 })
        }?;

        let mut lbs = s.launch_builder(f_scan);
        lbs.arg(v_out)
            .arg(&w_ptr)
            .arg(&kt_ptr)
            .arg(&u_ptr)
            .arg(&q_ptr)
            .arg(&p_ptr)
            .arg(&alpha_ptr)
            .arg(delta_state_ptrs)
            .arg(&t_n)
            .arg(&nh_sh)
            .arg(&head_v);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe {
            lbs.launch(LaunchConfig {
                grid_dim: (nh_sh, head_v.div_ceil(8), 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 33_792,
            })
        }?;
        Ok(())
    }

    fn has_copy_multi(&self) -> bool {
        self.copy_multi.is_some()
    }

    fn has_mtp_batch_kernels(&self) -> bool {
        self.mtp_gather_h.is_some()
            && self.mtp_scatter_h.is_some()
            && self.mtp_pack_batch.is_some()
            && self.mtp_pick_batch.is_some()
    }

    fn launch_mtp_gather_h(
        &self,
        s: &Arc<CudaStream>,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        row_idx: &CudaSlice<u32>,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        let f = self.mtp_gather_h.as_ref().context("nc_mtp_gather_h_f32 missing from PTX")?;
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut lb = s.launch_builder(f);
        lb.arg(dst).arg(src).arg(row_idx).arg(&n_rows).arg(&dim);
        let cfg = LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn launch_mtp_scatter_h(
        &self,
        s: &Arc<CudaStream>,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        dst_row_idx: &CudaSlice<u32>,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        let f = self.mtp_scatter_h.as_ref().context("nc_mtp_scatter_h_f32 missing from PTX")?;
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut lb = s.launch_builder(f);
        lb.arg(dst).arg(src).arg(dst_row_idx).arg(&n_rows).arg(&dim);
        let cfg = LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn launch_mtp_pack_batch(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        best_ids: &CudaSlice<u32>,
        best_vals: &CudaSlice<f32>,
        b_n: u32,
        gi: usize,
        world: usize,
    ) -> Result<()> {
        let f = self.mtp_pack_batch.as_ref().context("nc_mtp_pack_best_batch_f32 missing from PTX")?;
        if b_n == 0 {
            return Ok(());
        }
        let (gi_u, w_u) = (gi as u32, world as u32);
        let mut lb = s.launch_builder(f);
        lb.arg(out).arg(best_ids).arg(best_vals).arg(&b_n).arg(&gi_u).arg(&w_u);
        let cfg = LaunchConfig { grid_dim: (b_n, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mtp_pick_batch(
        &self,
        s: &Arc<CudaStream>,
        ids_out: &mut CudaSlice<u32>,
        draft_out: &mut CudaSlice<u32>,
        b_n: u32,
        step_idx: usize,
        draft_stride: usize,
        red: &CudaSlice<f32>,
        world: usize,
    ) -> Result<()> {
        let f = self.mtp_pick_batch.as_ref().context("nc_mtp_pick_best_batch_f32 missing from PTX")?;
        if b_n == 0 {
            return Ok(());
        }
        let (st_u, ds_u, w_u) = (step_idx as u32, draft_stride as u32, world as u32);
        let mut lb = s.launch_builder(f);
        lb.arg(ids_out).arg(draft_out).arg(&b_n).arg(&st_u).arg(&ds_u).arg(red).arg(&w_u);
        let cfg = LaunchConfig { grid_dim: (b_n, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Launch `nc_gdp_verify_snap_f32`: runs `n_seqs` packed sequences (`row_starts[0..=n_seqs]`)
    /// sequentially per sequence in parallel across CTAs while writing pre-step `(conv_state,
    /// delta_state)` snapshots into `snap_conv` / `snap_delta`.
    #[allow(clippy::too_many_arguments)]
    fn launch_gdp_verify_snap(
        &self,
        s: &Arc<CudaStream>,
        v_out: &mut CudaSlice<f32>,
        qkvg_all: &CudaSlice<f32>,
        ab_all: &CudaSlice<f32>,
        conv_w: Option<&CudaSlice<f32>>,
        conv_b: Option<&CudaSlice<f32>>,
        a_neg_exp: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        conv_state_ptrs: &CudaSlice<u64>,
        delta_state_ptrs: &CudaSlice<u64>,
        row_starts: &CudaSlice<u32>,
        snap_conv: Option<&mut CudaSlice<f32>>,
        snap_delta: Option<&mut CudaSlice<f32>>,
        n_seqs: u32,
        nh_sh: u32,
        num_hh: u32,
        head_k: u32,
        head_v: u32,
        kernel_size: u32,
        decay_min: Option<f32>,
    ) -> Result<()> {
        let f = self.gdp_verify_snap.as_ref().context("nc_gdp_verify_snap_f32 missing from PTX")?;
        if n_seqs == 0 || nh_sh == 0 {
            return Ok(());
        }
        let cw_ptr: u64 = conv_w.map_or(0, |b| dev_addr_f32(s, b));
        let cb_ptr: u64 = conv_b.map_or(0, |b| dev_addr_f32(s, b));
        let sc_ptr: u64 = snap_conv.map_or(0, |b| dev_addr_f32(s, b));
        let sd_ptr: u64 = snap_delta.map_or(0, |b| dev_addr_f32(s, b));
        let (has_dmin, dmin): (u32, f32) = match decay_min {
            Some(v) => (1, v),
            None => (0, 0.0),
        };
        let mut lb = s.launch_builder(f);
        lb.arg(v_out)
            .arg(qkvg_all)
            .arg(ab_all)
            .arg(&cw_ptr)
            .arg(&cb_ptr)
            .arg(a_neg_exp)
            .arg(dt_bias)
            .arg(conv_state_ptrs)
            .arg(delta_state_ptrs)
            .arg(row_starts)
            .arg(&sc_ptr)
            .arg(&sd_ptr)
            .arg(&n_seqs)
            .arg(&nh_sh)
            .arg(&num_hh)
            .arg(&head_k)
            .arg(&head_v)
            .arg(&kernel_size)
            .arg(&has_dmin)
            .arg(&dmin);
        let cfg = LaunchConfig { grid_dim: (n_seqs * nh_sh, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Launch `nc_gdp_verify_prep_f32`: register-resident GDP prologue writing normalized
    /// `(conv_out, ab_out)` into `scratch` (packed as `conv_out[0..t*conv_dim]`,
    /// `ab_out[t*conv_dim..t*(conv_dim+ab_dim)]`) and optionally saving `snap_conv`.
    #[allow(clippy::too_many_arguments)]
    fn launch_gdp_verify_prep(
        &self,
        s: &Arc<CudaStream>,
        scratch: &mut CudaSlice<f32>,
        conv_out_elems: usize,
        qkvg_all: &CudaSlice<f32>,
        ab_all: &CudaSlice<f32>,
        conv_w: Option<&CudaSlice<f32>>,
        conv_b: Option<&CudaSlice<f32>>,
        a_neg_exp: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        conv_state_ptrs: &CudaSlice<u64>,
        row_starts: Option<&CudaSlice<u32>>,
        snap_conv: Option<&mut CudaSlice<f32>>,
        n_seqs: u32,
        nh_sh: u32,
        num_hh: u32,
        head_k: u32,
        head_v: u32,
        kernel_size: u32,
        decay_min: Option<f32>,
    ) -> Result<()> {
        let f = self.gdp_verify_prep.as_ref().context("nc_gdp_verify_prep_f32 missing from PTX")?;
        if n_seqs == 0 || nh_sh == 0 {
            return Ok(());
        }
        let conv_out_ptr: u64 = dev_addr_f32(s, scratch);
        let ab_out_ptr: u64 = conv_out_ptr + (conv_out_elems * 4) as u64;
        let cw_ptr: u64 = conv_w.map_or(0, |b| dev_addr_f32(s, b));
        let cb_ptr: u64 = conv_b.map_or(0, |b| dev_addr_f32(s, b));
        let rs_ptr: u64 = row_starts.map_or(0, |b| b.device_ptr(s).0);
        let sc_ptr: u64 = snap_conv.map_or(0, |b| dev_addr_f32(s, b));
        let (has_dmin, dmin): (u32, f32) = match decay_min {
            Some(v) => (1, v),
            None => (0, 0.0),
        };
        let mut lb = s.launch_builder(f);
        lb.arg(&conv_out_ptr)
            .arg(&ab_out_ptr)
            .arg(qkvg_all)
            .arg(ab_all)
            .arg(&cw_ptr)
            .arg(&cb_ptr)
            .arg(a_neg_exp)
            .arg(dt_bias)
            .arg(conv_state_ptrs)
            .arg(&rs_ptr)
            .arg(&sc_ptr)
            .arg(&n_seqs)
            .arg(&nh_sh)
            .arg(&num_hh)
            .arg(&head_k)
            .arg(&head_v)
            .arg(&kernel_size)
            .arg(&has_dmin)
            .arg(&dmin);
        let cfg = LaunchConfig { grid_dim: (n_seqs * nh_sh, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Launch `nc_gdp_scan_tj8_ks16_f32`: coalesced register-resident GDP delta-rule scan (`HK == 128`).
    #[allow(clippy::too_many_arguments)]
    fn launch_gdp_scan_tj8_ks16(
        &self,
        s: &Arc<CudaStream>,
        v_out: &mut CudaSlice<f32>,
        scratch: &CudaSlice<f32>,
        conv_out_elems: usize,
        delta_state_ptrs: &CudaSlice<u64>,
        row_starts: Option<&CudaSlice<u32>>,
        snap_delta: Option<&mut CudaSlice<f32>>,
        n_seqs: u32,
        nh_sh: u32,
        num_hh: u32,
        head_v: u32,
    ) -> Result<()> {
        let f = self.gdp_scan_tj8_ks16.as_ref().context("nc_gdp_scan_tj8_ks16_f32 missing from PTX")?;
        if n_seqs == 0 || nh_sh == 0 {
            return Ok(());
        }
        let conv_out_ptr: u64 = dev_addr_f32(s, scratch);
        let ab_out_ptr: u64 = conv_out_ptr + (conv_out_elems * 4) as u64;
        let rs_ptr: u64 = row_starts.map_or(0, |b| b.device_ptr(s).0);
        let sd_ptr: u64 = snap_delta.map_or(0, |b| dev_addr_f32(s, b));
        let mut lb = s.launch_builder(f);
        lb.arg(v_out)
            .arg(&conv_out_ptr)
            .arg(&ab_out_ptr)
            .arg(delta_state_ptrs)
            .arg(&rs_ptr)
            .arg(&sd_ptr)
            .arg(&n_seqs)
            .arg(&nh_sh)
            .arg(&num_hh)
            .arg(&head_v);
        let cfg = LaunchConfig {
            grid_dim: (n_seqs * nh_sh, head_v.div_ceil(8), 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Launch `nc_copy_multi_f32`: copy `n_copies` f32 buffers in ONE kernel launch.
    fn launch_copy_multi(
        &self,
        s: &Arc<CudaStream>,
        dst_ptrs: &CudaSlice<u64>,
        src_ptrs: &CudaSlice<u64>,
        lens: &CudaSlice<u32>,
        n_copies: u32,
    ) -> Result<()> {
        let f = self.copy_multi.as_ref().context("nc_copy_multi_f32 missing from PTX")?;
        if n_copies == 0 {
            return Ok(());
        }
        let mut lb = s.launch_builder(f);
        lb.arg(dst_ptrs).arg(src_ptrs).arg(lens).arg(&n_copies);
        let cfg = LaunchConfig { grid_dim: (n_copies, 8, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// The already-loaded kernels of `s`'s context (capture-safe lookup; `None` if never loaded).
    fn cached(s: &Arc<CudaStream>) -> Option<Arc<Self>> {
        nc_fuse_reg().lock().unwrap().get(&(s.context().cu_ctx() as usize)).cloned()
    }

    /// `out[0..n] = a[0..n] + b[0..n]` on raw device addresses.
    fn add_raw(&self, s: &Arc<CudaStream>, out: u64, a: u64, b: u64, n: u32) -> Result<()> {
        let mut lb = s.launch_builder(&self.add);
        lb.arg(&out).arg(&a).arg(&b).arg(&n);
        let cfg =
            LaunchConfig { grid_dim: (n.div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

/// The readouts layer `lw` starts with: mixer input (`hc_attn.read` + `mixer_norm`) and, for a
/// MoE layer with a pre-attention shortcut, `hc_moe_read` + `pre_exp_norm`.
fn layer_entry_reads(lw: &NcLayer) -> HcNextReads<'_> {
    let b = match &lw.ffn {
        NcFfn::Moe { hc_moe_read: Some(mr), pre_exp_norm: Some(pn), .. } => Some((mr.as_slice(), pn)),
        _ => None,
    };
    HcNextReads { a: (lw.hc_attn.read.as_slice(), &lw.mixer_norm), b }
}

/// What [`hc_write_fused`] already produced for the next consumer (`read_done`: `ws.normed`
/// and optional `ws.shortcut_buf`; `act_a_done`: `ws.act_norm`; `act_b_done`: `ws.act_sc`).
#[derive(Clone, Copy, Default)]
struct HcFusedOut {
    read_done: bool,
    act_a_done: bool,
    act_b_done: bool,
}

/// Hyper-connection write of the reduced `branch` (`conn`), fused with the `next` readouts
/// (and `ActQ8` quantization when `nc_hc_write_read2_norm_quant_f32` is present).
#[allow(clippy::too_many_arguments)]
fn hc_write_fused(
    k: &Kernels,
    s: &Arc<CudaStream>,
    ws: &mut NcGpuWorkspace,
    branch: &CudaSlice<f32>,
    conn: &WideConn,
    next: Option<HcNextReads<'_>>,
    eps: f32,
    rows: usize,
    dim: usize,
) -> Result<HcFusedOut> {
    let c_cnt = ws.streams.len();
    let (Some(fz), Some(nx)) = (ws.fuse.as_ref().filter(|_| fused_hc_enabled() && nc_fuse_post_ar_enabled()), next)
    else {
        wide_write_gpu(k, s, &mut ws.streams, &mut ws.next_streams, branch, conn, &mut ws.tmp, rows * dim)?;
        return Ok(HcFusedOut::default());
    };
    if c_cnt == 0 || c_cnt > 4 || rows == 0 || dim == 0 {
        wide_write_gpu(k, s, &mut ws.streams, &mut ws.next_streams, branch, conn, &mut ws.tmp, rows * dim)?;
        return Ok(HcFusedOut::default());
    }
    let wc = hc_write_coef(conn, c_cnt);
    let ra = hc_read_coef(nx.a.0, c_cnt);
    let rb = nx.b.map(|(r, _)| hc_read_coef(r, c_cnt));
    let mut p = [0u64; 4];
    for (i, st) in ws.streams.iter().enumerate() {
        p[i] = dev_addr_f32(s, st);
    }
    for i in c_cnt..4 {
        p[i] = p[0];
    }
    let (n_rows, dim_u, n_streams) = (rows as u32, dim as u32, c_cnt as u32);
    let wa = dev_addr_f32(s, nx.a.1);
    let norm_a = dev_addr_f32(s, &ws.normed);
    let read_a = dev_addr_f32(s, &ws.read_buf);
    let (mask_b, cb, wb, norm_b) = match (rb, nx.b) {
        (Some(rb), Some((_, w))) => (rb.mask, rb.c, dev_addr_f32(s, w), dev_addr_f32(s, &ws.shortcut_buf)),
        _ => (0u32, [0.0f32; 4], 0u64, 0u64),
    };
    let need_act = if dim.is_multiple_of(32) && rows <= MAX_WS_TOKENS { rows * (dim / 32) * 40 } else { usize::MAX };
    let act_a_ptr: u64 = ws.act_norm.as_ref().filter(|b| b.len() >= need_act).map_or(0, |b| b.device_ptr(s).0);
    let act_b_ptr: u64 = if nx.b.is_some() {
        ws.act_sc.as_ref().filter(|b| b.len() >= need_act).map_or(0, |b| b.device_ptr(s).0)
    } else {
        0
    };
    let use_quant = fz.write_read2_quant.is_some() && (act_a_ptr != 0 || act_b_ptr != 0);
    let func = if use_quant { fz.write_read2_quant.as_ref().unwrap() } else { &fz.write_read2 };
    let mut lb = s.launch_builder(func);
    lb.arg(&p[0]).arg(&p[1]).arg(&p[2]).arg(&p[3]).arg(branch);
    lb.arg(&n_rows).arg(&dim_u).arg(&n_streams).arg(&wc.mask).arg(&wc.wmask);
    for row in &wc.m {
        for v in row {
            lb.arg(v);
        }
    }
    for v in &wc.w {
        lb.arg(v);
    }
    lb.arg(&ra.mask).arg(&ra.c[0]).arg(&ra.c[1]).arg(&ra.c[2]).arg(&ra.c[3]);
    lb.arg(&wa).arg(&norm_a).arg(&read_a);
    lb.arg(&mask_b).arg(&cb[0]).arg(&cb[1]).arg(&cb[2]).arg(&cb[3]);
    lb.arg(&wb).arg(&norm_b).arg(&eps);
    if use_quant {
        lb.arg(&act_a_ptr).arg(&act_b_ptr);
    }
    // 1024 threads (the 8 KiB static smem holds both 1024-float trees): one CTA per row is all the
    // parallelism a decode row has, and 1024 vs 256 threads cuts the launch from ~7.2 to ~4.5 us
    // (h 2688, 4090D, `nc_fuse_bench`). Streams stay bit-identical to the unfused chain; the norms
    // differ only by the sum-of-squares reduction order (<= a few ulp).
    let cfg = LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (NC_FUSE_THREADS, 1, 1), shared_mem_bytes: 0 };
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
    unsafe { lb.launch(cfg) }?;
    Ok(HcFusedOut { read_done: true, act_a_done: use_quant && act_a_ptr != 0, act_b_done: use_quant && act_b_ptr != 0 })
}

/// `nc_graph.rs` kernels + per-GPU buffers of the device-resident MTP draft chain (supporting both
/// single-sequence `B = 1` and batched `B <= MTP_SEQ_SLOTS` sync + `depth`-step draft chains):
/// each step's KV slots / key counts are staged up front (`slots`, `seq_lens`, `chain_bt`), each
/// step's greedy picks land in `draft[si * MTP_CHAIN_MAX + step]` and in `ws.ids[0..B]` (the next
/// step's embedding inputs), so the entire sync + chain runs without a host round-trip until the
/// single final `draft` readback.
struct NcMtpChain {
    _module: Arc<CudaModule>,
    pack: CudaFunction,
    pick: CudaFunction,
    /// `[MTP_CHAIN_MAX * MTP_SEQ_SLOTS]`: step `j` occupies `[j * MTP_SEQ_SLOTS .. +B]`.
    slots: CudaSlice<u32>,
    /// `[MTP_CHAIN_MAX * MTP_SEQ_SLOTS]`: step `j` occupies `[j * MTP_SEQ_SLOTS .. +B]`.
    seq_lens: CudaSlice<u32>,
    /// `[MTP_SEQ_SLOTS * MTP_CHAIN_MAX]`: seq `si`, step `j` sits at `si * MTP_CHAIN_MAX + j`.
    draft: CudaSlice<u32>,
    /// `[MAX_WS_TOKENS]`: flat `MtpHead::h_ring` source row indices for the sync pass.
    h_ring_idx: CudaSlice<u32>,
    /// `[MTP_SEQ_SLOTS]`: per-sequence last sync row index in `ws.mtp_x` -> `prev_h`.
    last_row_idx: CudaSlice<u32>,
    /// `[MTP_SEQ_SLOTS * bt_len]`: per-sequence MTP block tables for draft steps `1..depth`.
    chain_bt: CudaSlice<u32>,
}

impl NcMtpChain {
    fn load(ctx: &Arc<cudarc::driver::CudaContext>, s: &Arc<CudaStream>) -> Result<Self> {
        let module = ctx.load_module(cudarc::nvrtc::Ptx::from_src(crate::ptx::KERNELS_PTX))?;
        let pack = module.load_function("nc_mtp_pack_best")?;
        let pick = module.load_function("nc_mtp_pick_best")?;
        let slots = s.alloc_zeros::<u32>(MTP_CHAIN_MAX * MTP_SEQ_SLOTS)?;
        let seq_lens = s.alloc_zeros::<u32>(MTP_CHAIN_MAX * MTP_SEQ_SLOTS)?;
        let draft = s.alloc_zeros::<u32>(MTP_SEQ_SLOTS * MTP_CHAIN_MAX)?;
        let h_ring_idx = s.alloc_zeros::<u32>(MAX_WS_TOKENS)?;
        let last_row_idx = s.alloc_zeros::<u32>(MTP_SEQ_SLOTS)?;
        // Default initial capacity covers `32 * 64 = 2048` blocks (32768 MTP KV tokens); grown once
        // outside capture if a model configures a larger MTP ring.
        let chain_bt = s.alloc_zeros::<u32>(MTP_SEQ_SLOTS * 256)?;
        s.synchronize()?;
        Ok(Self { _module: module, pack, pick, slots, seq_lens, draft, h_ring_idx, last_row_idx, chain_bt })
    }

    fn one_thread() -> LaunchConfig {
        LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }
    }

    /// This rank's shard argmax -> its digits in the (zeroed) `NC_PACK * world` AR buffer.
    fn launch_pack(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        best_ids: &CudaSlice<u32>,
        best_vals: &CudaSlice<f32>,
        gi: usize,
        world: usize,
    ) -> Result<()> {
        let (gi, world) = (gi as u32, world as u32);
        let mut lb = s.launch_builder(&self.pack);
        lb.arg(out).arg(best_ids).arg(best_vals).arg(&gi).arg(&world);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(Self::one_thread()) }?;
        Ok(())
    }

    /// Reduced buffer -> global argmax into `ids[0]` and `draft[slot]`.
    fn launch_pick(
        &mut self,
        s: &Arc<CudaStream>,
        ids: &mut CudaSlice<u32>,
        slot: usize,
        red: &CudaSlice<f32>,
        world: usize,
    ) -> Result<()> {
        let (slot, world) = (slot as u32, world as u32);
        let mut lb = s.launch_builder(&self.pick);
        lb.arg(ids).arg(&mut self.draft).arg(&slot).arg(red).arg(&world);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { lb.launch(Self::one_thread()) }?;
        Ok(())
    }
}

/// `TLLM_NC_MTP_GRAPH=0` reverts MTP drafting to per-step host argmax readback + eager passes
/// (instead of the device-resident, CUDA-graphed draft chain).
fn nc_mtp_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_MTP_GRAPH").map_or(true, |v| v != "0")) && nc_graph_enabled()
}

fn env_flag_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v != "0")
}

/// The trunk hidden handed to the MTP head is the POST-`output_norm` readout
/// (`llama.cpp` `src/models/nemochonk.cpp`: `build_trunk` returns
/// `read(hc_head_read, output_norm)` and that is `t_h_nextn`). The captured rows are the
/// pre-norm readout, so the MTP pass applies `output_norm` before `hnorm`.
/// `TLLM_NC_MTP_TRUNK_NORM=0` reverts to feeding the pre-norm readout.
fn nc_mtp_trunk_norm() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_flag_on("TLLM_NC_MTP_TRUNK_NORM"))
}

/// The MTP block's MoE routed input is `ffn_pre_exp_norm(x)` with `x` the `eh_proj` output,
/// i.e. the block INPUT before the attention residual (`build_mtp`: `routed =
/// build_norm(x, l.ffn_pre_exp_norm)`), mirroring the trunk's `hc_moe_read` shortcut, which
/// reads the streams before the attention write. `TLLM_NC_MTP_PRE_ATTN_SHORTCUT=0` reverts to
/// normalising the post-attention residual.
fn nc_mtp_pre_attn_shortcut() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_flag_on("TLLM_NC_MTP_PRE_ATTN_SHORTCUT"))
}

/// Chained draft steps feed the MTP's own POST-`shared_head_norm` output back as the next
/// step's hidden (`build_mtp` returns `build_norm(cur, shared_head_norm)` as `t_h_nextn`;
/// `common/speculative.cpp` `draft()` re-feeds `llama_get_embeddings_nextn_ith(ctx_dft, ..)`).
/// `TLLM_NC_MTP_CHAIN_NORMED_H=0` reverts to carrying the pre-norm residual.
fn nc_mtp_chain_normed_h() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_flag_on("TLLM_NC_MTP_CHAIN_NORMED_H"))
}

/// `TLLM_NC_MTP_ACCEPT_HIST=N` (N >= 1; `1` means every 64 rounds) logs a per-draft-position
/// acceptance histogram every `N` verify rounds. Unset / `0` disables it.
fn nc_mtp_accept_hist_every() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("TLLM_NC_MTP_ACCEPT_HIST").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        None | Some(0) => 0,
        Some(1) => 64,
        Some(n) => n,
    })
}

/// Per-draft-position MTP acceptance counters (positions `1..=k`, index `i` = position `i + 1`).
#[derive(Default, Debug, Clone)]
struct MtpAcceptHist {
    rounds: u64,
    /// `drafted[i]`: rounds that proposed a token at position `i + 1`.
    drafted: Vec<u64>,
    /// `accepted[i]`: rounds whose position-`i + 1` draft token was accepted.
    accepted: Vec<u64>,
    /// `reached[i]`: rounds that proposed position `i + 1` with positions `1..=i` all accepted.
    reached: Vec<u64>,
}

impl MtpAcceptHist {
    /// One verify round with `n_draft` proposed tokens of which the first `n_accepted` matched.
    fn record(&mut self, n_draft: usize, n_accepted: usize) {
        if n_draft == 0 {
            return;
        }
        if self.drafted.len() < n_draft {
            self.drafted.resize(n_draft, 0);
            self.accepted.resize(n_draft, 0);
            self.reached.resize(n_draft, 0);
        }
        self.rounds += 1;
        for i in 0..n_draft {
            self.drafted[i] += 1;
            if i <= n_accepted {
                self.reached[i] += 1;
            }
            if i < n_accepted {
                self.accepted[i] += 1;
            }
        }
    }

    /// `pos:acc/drafted=rate(cond)` per position; `cond` is acceptance given the previous
    /// position was accepted (the per-step quality of the MTP chain).
    fn summary(&self) -> String {
        let mut out = String::new();
        let tot_d: u64 = self.drafted.iter().sum();
        let tot_a: u64 = self.accepted.iter().sum();
        out.push_str(&format!(
            "rounds={} accepted/drafted={}/{} ({:.1}%)",
            self.rounds,
            tot_a,
            tot_d,
            100.0 * tot_a as f64 / tot_d.max(1) as f64
        ));
        for (i, (&d, &a)) in self.drafted.iter().zip(&self.accepted).enumerate() {
            let prev = self.reached[i];
            out.push_str(&format!(
                " | p{}: {}/{}={:.1}% (cond {:.1}%)",
                i + 1,
                a,
                d,
                100.0 * a as f64 / d.max(1) as f64,
                100.0 * a as f64 / prev.max(1) as f64
            ));
        }
        out
    }
}

/// `(sparse DSA regime, indexer key bucket, hash of the dense attention split counts)`.
type NcGraphKey = (bool, u32, u64);
/// Multi-row batched decode/verify graph key: `(b_n, n_seqs, sparse, score_cap, bt_stride, mode)`.
/// `mode`: `0` = plain batched decode (`B` independent 1-token seqs), `1` = legacy same-seq
/// without snapshots, `2` = zero-replay verify with per-token GDP snapshots (`n_seqs >= 1`).
type NcBatchGraphKey = (u32, u32, bool, u32, u32, u8);

struct SendGraph(cudarc::driver::CudaGraph);
// SAFETY: a graph exec is only launched by the one worker thread that owns this GPU's workspace
// for the step (the workspace is moved into exactly one scoped thread).
unsafe impl Send for SendGraph {}

impl NcDecodeGraphs {
    fn new(ctx: &Arc<cudarc::driver::CudaContext>) -> Result<Self> {
        let s = ctx.new_stream()?;
        let mut k = Kernels::load(ctx)?;
        k.set_stream(s.clone());
        Ok(Self {
            k,
            s,
            graphs: HashMap::new(),
            warm: std::collections::HashSet::new(),
            batch_graphs: HashMap::new(),
            batch_warm: std::collections::HashSet::new(),
            fingerprint: Vec::new(),
            last_nodes: 0,
            mtp_graphs: HashMap::new(),
            mtp_warm: std::collections::HashSet::new(),
            mtp_sync_graphs: HashMap::new(),
            mtp_sync_warm: std::collections::HashSet::new(),
            mtp_fingerprint: Vec::new(),
            chain: None,
            chain_tried: false,
        })
    }
}

/// `TLLM_NC_FOLD_AR=0` disables the decode all-reduce fold: the shared-expert partial rides the
/// latent routed-sum AR (`[latent | shared]` in one message) and every rank applies the
/// replicated full `ffn_latent_up` to the reduced latent, so a MoE layer needs 2 all-reduces
/// instead of 3 (the post-FFN AR disappears). Costs one replicated `latent_up` per MoE layer.
fn nc_fold_ar_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_FOLD_AR").map_or(true, |v| v != "0"))
}

/// `TLLM_NC_GRAPH=0` disables CUDA-graph replay of the single-token and batched decode layer loops.
fn nc_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_GRAPH").map_or(true, |v| v != "0"))
        && !NC_GRAPH_BROKEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// `TLLM_NC_VERIFY_GRAPH=0` reverts spec verify / post-reject replay (`t_n` tokens of one
/// sequence) from the CUDA-graphed `m = t_n` row loop to the eager `forward_item_core` path.
fn nc_verify_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_VERIFY_GRAPH").map_or(true, |v| v != "0")) && nc_batch_graph_enabled()
}

/// GDP-snapshot action folded into a legacy same-seq row forward's per-rank worker.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SameSeqCtl {
    None,
    /// Copy the live state into the snapshot before the layers (spec verify).
    Save,
    /// Copy the snapshot back into the live state before the layers (post-reject replay).
    Restore,
}

/// Dispatch mode of [`NemoChonkBackend::forward_rows_raw`].
enum RowsMode {
    /// `B` independent single-token decode sequences (`items[i].tokens.len() == 1`).
    BatchDecode,
    /// Legacy single-sequence consecutive-token forward (`TLLM_NC_MTP_NO_REPLAY=0` fallback).
    SameSeq { ctl: SameSeqCtl, bt: Vec<u32> },
    /// Single- or multi-sequence speculative verification (`n_seqs >= 1`, variable `k_i + 1` tokens
    /// per sequence packed via CSR `row_starts`), writing per-token GDP snapshots into `ws.verify_snap_*`.
    VerifySnap { row_starts: Vec<u32> },
}

/// `TLLM_NC_BATCH_GRAPH=0` disables CUDA-graph replay of the `m = B` batched decode layer loop.
fn nc_batch_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_BATCH_GRAPH").map_or(true, |v| v != "0")) && nc_graph_enabled()
}

/// Set when any rank's capture fails: every rank stops capturing from the next step on, so the
/// per-capture rank barrier stays matched.
static NC_GRAPH_BROKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// All-reduce inside the decode layer loop: the graph-replayable device-counter spin kernel when
/// capturing (`graph`), else [`all_reduce_coop`] (which also picks the spin kernel for decode sizes).
#[allow(clippy::too_many_arguments)]
pub(crate) fn nc_all_reduce(
    graph: bool,
    gi: usize,
    w: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    tp_events: &TpEventBarrier,
    cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    len: u32,
    barrier: &std::sync::Barrier,
) -> Result<()> {
    if !graph {
        return all_reduce_coop(gi, w, k, s, tp_events, cells, acc, recv, len, barrier);
    }
    if w <= 1 || len == 0 {
        return Ok(());
    }
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
    let own = unsafe { &mut *cells[gi].get() };
    tp_events
        .all_reduce_gpu_spin(gi, w, k, own, len)
        .ok_or_else(|| anyhow!("NemoChonk decode graph needs the spin all-reduce ring"))?
}

/// Launch-shape key of the single-token decode graph: `(sparse DSA regime, indexer key bucket,
/// hash of every attention layer's dense split-KV count)` — the only launch arguments of the
/// layer loop that depend on the sequence length (`seq_len` includes the new token).
fn nc_graph_key(
    cfg: &NemoChonkConfig,
    layers: &[NcLayer],
    seq_len: usize,
    btable_len: usize,
    block_size: usize,
) -> NcGraphKey {
    let sparse = cfg.sparse_topk > 0 && seq_len > cfg.sparse_topk;
    let bucket = if sparse { dsa_decode_bucket(seq_len) as u32 } else { 0 };
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (il, lw) in layers.iter().enumerate() {
        if let NcMixer::Attention { nqh_sh, nkvh_sh, .. } = &lw.mixer {
            let swa = cfg.is_swa.get(il).copied().unwrap_or(false);
            let window = if swa { cfg.sliding_window } else { 0 };
            let splits = Kernels::decode_gqa_splits(
                1,
                btable_len.max(1) as u32,
                block_size as u32,
                *nqh_sh as u32,
                *nkvh_sh as u32,
                cfg.head_dim as u32,
                window,
            );
            h = (h ^ u64::from(splits)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    (sparse, bucket, h)
}

/// Device addresses baked into a decode graph that can change behind its back (lazily grown or
/// reallocated buffers); any change invalidates every cached graph of the GPU.
fn nc_graph_fingerprint(ws: &NcGpuWorkspace, kv: &PagedKvPool, idx: &[CudaSlice<u8>]) -> Vec<u64> {
    let s = ws.btable_dev.stream();
    let mut v = vec![
        ws.btable_dev.device_ptr(s).0,
        ws.dsa_rows.scores.device_ptr(s).0,
        ws.dsa_rows.sel.device_ptr(s).0,
        ws.dsa_rows.part.device_ptr(s).0,
        ws.idx_scores.device_ptr(s).0,
        ws.gdp_scratch.device_ptr(s).0,
        ws.gdp_row_starts.device_ptr(s).0,
        ws.verify_snap_cap as u64,
        ws.dsa_rows.scores.len() as u64,
    ];
    v.extend(ws.verify_snap_conv.iter().map(|p| p.device_ptr(s).0));
    v.extend(ws.verify_snap_delta.iter().map(|p| p.device_ptr(s).0));
    for a in [&ws.act_norm, &ws.act_sc, &ws.act_a, &ws.act_b] {
        v.push(a.as_ref().map_or(0, |b| b.device_ptr(s).0));
    }
    v.extend([
        ws.repack.norm_qs.device_ptr(s).0,
        ws.repack.norm_sc.device_ptr(s).0,
        ws.repack.tmp_qs.device_ptr(s).0,
        ws.repack.tmp_sc.device_ptr(s).0,
        ws.repack.sk_part.device_ptr(s).0,
    ]);
    v.extend(kv.k_pools.iter().chain(kv.v_pools.iter()).map(|p| p.device_ptr(s).0));
    v.extend(idx.iter().map(|p| p.device_ptr(s).0));
    v.extend(ws.dsa_sel_bufs.iter().map(|p| p.device_ptr(s).0));
    v
}

/// `TLLM_NC_PROF=1`: per-section GPU time of one forward (synchronizing; diagnosis only), logged
/// by GPU 0's worker thread. Sections are indexed by the `NP_*` constants; [`np_mark`] charges the
/// time since the previous mark to a section, so marks can be dropped anywhere on the worker thread
/// (including inside `exec_ffn_shard`) without threading a profiler through every signature.
struct NcProf {
    on: bool,
    t: std::time::Instant,
    acc: [f64; NP_N],
}

const NP_HC_READ: usize = 0;
const NP_GDP: usize = 1;
const NP_DSA: usize = 2;
const NP_MIX_AR: usize = 3;
const NP_DENSE: usize = 4;
const NP_SHARED: usize = 5;
const NP_ROUTER: usize = 6;
const NP_EXPERTS: usize = 7;
const NP_LAT_AR: usize = 8;
const NP_LAT_UP: usize = 9;
const NP_FFN_AR: usize = 10;
const NP_PRE: usize = 11;
const NP_HEAD: usize = 12;
const NP_N: usize = 13;
const NP_NAMES: [&str; NP_N] = [
    "hc-read",
    "gdp",
    "dsa",
    "mix-ar+write",
    "dense-ffn",
    "moe-shared",
    "moe-router",
    "moe-experts",
    "moe-lat-ar",
    "moe-lat-up",
    "ffn-ar+write",
    "pre",
    "head",
];

thread_local! {
    static NC_PROF: std::cell::RefCell<NcProf> = std::cell::RefCell::new(NcProf {
        on: false,
        t: std::time::Instant::now(),
        acc: [0.0; NP_N],
    });
}

fn nc_prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_PROF").is_ok_and(|v| v == "1"))
}

/// Start a profiled forward on this worker thread (`lead`: only GPU 0 profiles).
fn np_start(lead: bool, s: &Arc<CudaStream>) {
    NC_PROF.with(|p| {
        let mut p = p.borrow_mut();
        p.on = lead && nc_prof_enabled();
        p.acc = [0.0; NP_N];
        if p.on {
            let _ = s.synchronize();
            p.t = std::time::Instant::now();
        }
    });
}

/// Charge the GPU time since the previous mark to section `sec` (no-op unless profiling).
#[inline]
fn np_mark(s: &Arc<CudaStream>, sec: usize) {
    NC_PROF.with(|p| {
        let mut p = p.borrow_mut();
        if p.on {
            let _ = s.synchronize();
            p.acc[sec] += p.t.elapsed().as_secs_f64() * 1e3;
            p.t = std::time::Instant::now();
        }
    });
}

fn np_finish(t_n: usize, tag: &str) {
    NC_PROF.with(|p| {
        let mut p = p.borrow_mut();
        if p.on {
            let tot: f64 = p.acc.iter().sum();
            let parts: Vec<String> = NP_NAMES
                .iter()
                .zip(p.acc.iter())
                .filter(|(_, &v)| v > 0.0)
                .map(|(n, v)| format!("{n} {v:.2}"))
                .collect();
            tracing::info!("nc-prof {tag} t_n={t_n} total {tot:.2} ms: {}", parts.join(" "));
            p.on = false;
        }
    });
}

/// True when `w.matmul(..., x_act, t_n)` consumes a pre-quantized `ActQ8` activation buffer
/// (`1 <= t_n <= MAX_WS_TOKENS`):
/// - `NcWeight::Raw`: `m == 1` supports all `dp4a` GGUF types; `2..=64` uses `ActQ8` for `Q8_0`/`MXFP4`.
/// - `NcWeight::Repacked`: `1..=8` uses `gemv_repacked_q8` (`ActQ8`); `9..=64` uses `sk_repacked_q8`
///   (`ActQ8`) when `n_in % 256 == 0` (else `SplitActQ8` via `mm_repacked_q8`).
#[inline]
fn uses_act_q8(w: &NcWeight, t_n: usize) -> bool {
    match w {
        NcWeight::Raw(rw) => {
            if rw.i8tc.is_some() {
                (1..=MAX_WS_TOKENS).contains(&t_n) && rw.n_in.is_multiple_of(32)
            } else if t_n == 1 {
                rw.uses_dp4a()
            } else if (2..=MAX_WS_TOKENS).contains(&t_n) {
                rw.n_in.is_multiple_of(32) && matches!(rw.ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4)
            } else {
                false
            }
        }
        NcWeight::Repacked(rp) => {
            if (1..=8).contains(&t_n) {
                true
            } else if (9..=MAX_WS_TOKENS).contains(&t_n) {
                rp.n_in.is_multiple_of(256)
            } else {
                false
            }
        }
    }
}

/// Quantize `rows` (`1 <= rows <= MAX_WS_TOKENS`) `f32` activation rows `[rows, dim]` into
/// `ActQ8` (`rows * (dim / 32) * 40` bytes) for hardware INT8 `dp4a` GEMV / W8A8 tensor cores.
#[inline]
fn quantize_act_rows<'a>(
    k: &Kernels,
    s: &Arc<CudaStream>,
    buf: &'a mut Option<CudaSlice<u8>>,
    x: &CudaSlice<f32>,
    rows: usize,
    dim: usize,
) -> Result<Option<&'a CudaSlice<u8>>> {
    if rows == 0 || dim == 0 || !dim.is_multiple_of(32) {
        return Ok(None);
    }
    let n_blocks = rows * (dim / 32);
    let need = n_blocks * 40;
    if buf.as_ref().is_none_or(|b| b.len() < need) {
        *buf = Some(s.alloc_zeros::<u8>(need)?);
    }
    let slice = buf.as_mut().unwrap();
    k.quantize_act_q8(slice, x, n_blocks as u32)?;
    Ok(Some(&*slice))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn all_reduce_coop(
    gi: usize,
    w: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    tp_events: &TpEventBarrier,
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
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        let own = unsafe { &mut *cells[gi].get() };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        let peer = |p: usize| -> &CudaSlice<f32> { unsafe { &*cells[p].get() } };
        if let Some(res) = tp_events.all_reduce_seg(gi, w, k, s, own, &peer, recv, len, barrier) {
            return res;
        }
        if let Some(res) = tp_events.all_reduce_gpu_spin(gi, w, k, own, len) {
            return res;
        }
        if let Some(res) = tp_events.all_reduce_shm_coop(gi, w, k, s, own, len, barrier) {
            return res;
        }
    }
    let n = len as usize;
    tp_events.record_ready_stream(gi, s)?;
    barrier.wait();
    tp_events.wait_all_ready_stream(gi, s)?;
    {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        let own = unsafe { &*cells[gi].get() };
        s.memcpy_dtod(&own.slice(0..n), &mut acc.slice_mut(0..n))?;
    }
    for p in 0..w {
        if p == gi {
            continue;
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        let peer = unsafe { &*cells[p].get() };
        s.memcpy_dtod(&peer.slice(0..n), &mut recv.slice_mut(0..n))?;
        k.add_assign(acc, recv, len)?;
    }
    tp_events.record_done_stream(gi, s)?;
    barrier.wait();
    tp_events.wait_all_done_stream(gi, s)?;
    {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        let own = unsafe { &mut *cells[gi].get() };
        s.memcpy_dtod(&acc.slice(0..n), &mut own.slice_mut(0..n))?;
    }
    Ok(())
}

/// Per-GPU per-sequence recurrent GDP state (`conv_states` + `delta_states`) plus cached device pointers.
struct GpuSeqLinearState {
    pos: usize,
    conv_states: Vec<CudaSlice<f32>>,
    delta_states: Vec<CudaSlice<f32>>,
    conv_addrs: Vec<u64>,
    delta_addrs: Vec<u64>,
    conv_ptr_devs: Vec<CudaSlice<u64>>,
    delta_ptr_devs: Vec<CudaSlice<u64>>,
}

/// GPU-resident snapshot of `GpuSeqLinearState` captured before `verify_draft` (`< 0.02 ms` D2D copy).
struct GpuSavedLinearState {
    pos: usize,
    conv_states: Vec<CudaSlice<f32>>,
    delta_states: Vec<CudaSlice<f32>>,
}

/// Output of [`NemoChonkBackend::verify_core`]:
/// `(step_logits, host_mtp_hiddens, optional_snap_token, gpu_ring_rows)`.
type VerifyCoreOut = (Vec<StepLogits>, Vec<Vec<f32>>, Option<(u64, usize)>, Vec<(usize, usize)>);

/// Metadata recorded by `verify_draft` / `verify_batch` so `truncate_seq` can zero-cost accept or
/// restore the exact per-token GDP snapshot (`snap = Some((verify_epoch, row_off))`) with zero replay.
struct PendingVerify {
    start_pos: usize,
    tokens: Vec<u32>,
    block_table: Vec<u32>,
    hiddens_0: Vec<Vec<f32>>,
    /// `(verify_epoch, row_off)` into `ws.verify_snap_{conv,delta}` when captured via `VerifySnap`.
    snap: Option<(u64, usize)>,
    /// `(token_pos, ring_row)` indices already written into GPU-resident `MtpHead::h_ring`
    /// during `VerifySnap` (empty when using the legacy host `hiddens_0` path).
    ring_rows: Vec<(usize, usize)>,
}

/// Per-sequence ring state inside `MtpHead::kv_pools` and GPU-resident `MtpHead::h_ring`.
struct MtpSeqState {
    slot: usize,
    btable: Vec<u32>,
    kv_len: usize,
    next_pos: usize,
    /// True when this sequence owns `h_ring[slot]` exclusively (`<= MTP_SEQ_SLOTS` active seqs).
    exclusive_ring: bool,
    /// Pending main-model hiddens stored on GPU in `MtpHead::h_ring`: `(token_pos, ring_row)`.
    ring_entries: Vec<(usize, usize)>,
    /// Next write offset `0..MTP_GPU_RING_ROWS` in `h_ring[slot]`.
    ring_cursor: usize,
}

#[derive(Clone)]
pub struct NemoChonkLoadOpts {
    pub ordinals: Vec<usize>,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub vram_expert_budget: Option<u64>,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    pub isq: IsqMode,
    pub gpu_memory_fraction: f32,
}

pub struct NemoChonkBackend {
    cfg: NemoChonkConfig,
    tp: TpGroup,
    world: usize,
    vocab_sh: usize,
    kv_dtype: KvDtype,
    kv_block_size: usize,
    kv_dims: Vec<usize>,
    n_idx_layers: usize,
    pending_kv_opts: Option<NemoChonkLoadOpts>,
    img_break_emb: Option<Vec<f32>>,
    token_embd: Vec<QuantWeight>,           // replicated per device for fast gather
    embd_idx: Vec<usize>,                   // rank -> `token_embd` index
    layers: Vec<Vec<NcLayer>>,              // `[gpu][layer]`
    hc_head_read: Vec<f32>,                 // `[hc_count]`
    output_norm: Vec<CudaSlice<f32>>,       // replicated per GPU
    output: Vec<NcWeight>,                  // col-parallel `[vocab/W, hidden]`
    ones_head_v: Vec<CudaSlice<f32>>,       // `[head_v]` (`64`) ones per GPU for grouped RMSNormGated
    kv_pools: Vec<PagedKvPool>,             // `[gpu]` (sized AFTER vision + MTP load)
    dsa_idx_pools: Vec<Vec<CudaSlice<u8>>>, // `[gpu][idx_slot]`
    ws: Vec<NcGpuWorkspace>,                // persistent zero-alloc workspace `[gpu]` (`<= 64` rows)
    ws_o_cells: Vec<SyncCell>,
    ws_d_cells: Vec<SyncCell>,
    ws_lat_cells: Vec<SyncCell>,
    pf_cap: usize,
    pf_ws: Vec<NcGpuWorkspace>, // persistent prefill workspace `[gpu]` (`<= pf_cap` rows)
    pf_o_cells: Vec<SyncCell>,
    pf_d_cells: Vec<SyncCell>,
    pf_lat_cells: Vec<SyncCell>,
    linear_conv_dims: Vec<usize>,   // per `linear_slot` conv_dim on one GPU
    linear_state_elems: Vec<usize>, // per `linear_slot` delta_state len on one GPU
    seq_states: HashMap<SeqId, Vec<GpuSeqLinearState>>, // `seq -> [gpu]`
    saved_gpu_states: HashMap<SeqId, Vec<GpuSavedLinearState>>,
    pending_verify: HashMap<SeqId, PendingVerify>,
    /// Monotonic counter bumped on every `VerifySnap` pass to validate `PendingVerify::snap`.
    verify_epoch: u64,
    fallback_tables: HashMap<SeqId, Vec<u32>>,
    next_fallback_block: u32,
    mtp_hiddens: HashMap<SeqId, Vec<(usize, Vec<f32>)>>,
    mtp_states: HashMap<SeqId, MtpSeqState>,
    /// `TLLM_NC_MTP_ACCEPT_HIST` per-position acceptance counters.
    mtp_accept_hist: MtpAcceptHist,
    /// Last MTP draft per sequence, so the histogram skips rounds verifying other drafters' tokens.
    mtp_last_draft: HashMap<SeqId, Vec<u32>>,
    vision: Option<PixtralVisionTower>,
    mtp: Option<MtpHead>,
}

impl NemoChonkBackend {
    pub fn load(path: impl AsRef<Path>, mut cfg: NemoChonkConfig, opts: NemoChonkLoadOpts) -> Result<Self> {
        let ordinals = if opts.ordinals.is_empty() { vec![0] } else { opts.ordinals.clone() };
        let g = Gguf::open(&path)?;
        let isq = opts.isq;

        // Pick largest power-of-two world size <= ordinals.len() that cleanly divides heads/experts/vocab/shexp.
        let shexp_tot = (0..cfg.n_layers)
            .find_map(|i| g.tensor(&format!("blk.{i}.ffn_up_shexp.weight")).ok().and_then(|t| t.dims.get(1).copied()))
            .map(|d| d as usize);
        let mut world = ordinals.len();
        while world > 1 {
            let ok_q = cfg.n_q_heads.is_multiple_of(world);
            let ok_ssm = cfg.ssm_heads == 0 || cfg.ssm_heads.is_multiple_of(world);
            let ok_exp = cfg.n_experts == 0 || cfg.n_experts.is_multiple_of(world);
            let ok_lat = cfg.moe_latent_size == 0
                || (cfg.moe_latent_size.is_multiple_of(world) && (cfg.moe_latent_size / world).is_multiple_of(32));
            let ok_shexp =
                shexp_tot.is_none_or(|s_tot| s_tot.is_multiple_of(world) && (s_tot / world).is_multiple_of(32));
            let ok_voc = cfg.vocab.is_multiple_of(world);
            if world.is_power_of_two() && ok_q && ok_ssm && ok_exp && ok_lat && ok_shexp && ok_voc {
                break;
            }
            world -= 1;
        }
        if ordinals.len() > 1 && world < ordinals.len() {
            tracing::warn!(
                requested_tp = ordinals.len(),
                effective_tp = world,
                n_q_heads = cfg.n_q_heads,
                ssm_heads = cfg.ssm_heads,
                n_experts = cfg.n_experts,
                moe_latent_size = cfg.moe_latent_size,
                shexp_ff = ?shexp_tot,
                vocab = cfg.vocab,
                "requested TP={} cannot cleanly divide NemoChonk dimensions; falling back to TP={}",
                ordinals.len(),
                world
            );
        }
        let used_ords = &ordinals[..world];
        let tp = TpGroup::new(used_ords)?;
        let vocab_sh = cfg.vocab / world;

        let n_moe_layers = (0..cfg.n_layers).filter(|&i| g.has_tensor(&format!("blk.{i}.ffn_up_exps.weight"))).count();
        let hot_slots_per_layer = if let (Some(vram_b), true, 1) =
            (opts.vram_expert_budget, n_moe_layers > 0 && cfg.n_experts > 0, world)
        {
            let mut per_exp = 0usize;
            if let Some(first_moe) = (0..cfg.n_layers).find(|&i| g.has_tensor(&format!("blk.{i}.ffn_up_exps.weight"))) {
                for suffix in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                    if let Ok(t) = g.tensor(&format!("blk.{first_moe}.{suffix}")) {
                        per_exp += t.n_bytes() / cfg.n_experts.max(1);
                    }
                }
            }
            let total_slots = (vram_b as usize) / per_exp.max(1);
            Some((total_slots / n_moe_layers).max(cfg.n_experts_used.max(4)))
        } else {
            None
        };

        // Dequantize token 12 (`[IMG_BREAK]`) once on host before ISQ so Pixtral vision fallback is exact.
        let img_break_emb = if cfg.vocab > 12 {
            let t_emb = g.tensor("token_embd.weight")?;
            let row_bytes = t_emb.ty.bytes_for(cfg.hidden as u64);
            let raw = g.tensor_bytes(t_emb)?;
            if raw.len() >= 13 * row_bytes {
                let mut row12 = vec![0.0f32; cfg.hidden];
                tllm_core::ops::dequant_gguf_row(t_emb.ty, &raw[12 * row_bytes..13 * row_bytes], &mut row12)
                    .ok()
                    .map(|_| row12)
            } else {
                None
            }
        } else {
            None
        };

        // Quantize `token_embd.weight` ONCE on host when ISQ is enabled (saves 5.6 GiB across TP8 on Nano!).
        let embd_host = QuantWeight::prepare_2d_host(&g, "token_embd.weight", isq)?;
        // One copy per distinct device: co-located ranks (`TLLM_NC_TP` test setups) share it.
        let mut token_embd = Vec::with_capacity(world);
        let mut embd_idx = Vec::with_capacity(world);
        for gi in 0..world {
            let dev = tp.ctxs[gi].cu_device();
            if let Some(gj) = (0..gi).find(|&gj| tp.ctxs[gj].cu_device() == dev) {
                embd_idx.push(embd_idx[gj]);
            } else {
                embd_idx.push(token_embd.len());
                token_embd.push(embd_host.upload(&tp.streams[gi])?);
            }
        }
        drop(embd_host);

        let mut exp_ctxs: Vec<NcExpertLoadCtx> = (0..world)
            .map(|gi| NcExpertLoadCtx::new(&g, &tp.ctxs[gi], &tp.streams[gi], &cfg, world, opts.vram_expert_budget))
            .collect::<Result<Vec<_>>>()?;

        let mut layers: Vec<Vec<NcLayer>> = (0..world).map(|_| Vec::with_capacity(cfg.n_layers)).collect();
        let mut kv_dims = Vec::new();
        let mut linear_conv_dims = Vec::new();
        let mut linear_state_elems = Vec::new();
        let mut n_attn_layers = 0usize;
        let mut n_idx_layers = 0usize;

        let head_k = cfg.ssm_state_dim.max(1);
        let head_v = (cfg.ssm_inner_dim / cfg.ssm_heads.max(1)).max(1);

        for il in 0..cfg.n_layers {
            let p = format!("blk.{il}");
            let hc_attn_0 = WideConn::load(&g, &tp.streams[0], &format!("{p}.hc_attn"), cfg.hc_count)?;
            let hc_ffn_0 = WideConn::load(&g, &tp.streams[0], &format!("{p}.hc_ffn"), cfg.hc_count)?;
            let lat_down_host = g
                .has_tensor(&format!("{p}.ffn_latent_down.weight"))
                .then(|| QuantWeight::prepare_2d_host(&g, &format!("{p}.ffn_latent_down.weight"), isq))
                .transpose()?;
            let kv_h = cfg.kv_heads_per_layer.get(il).copied().unwrap_or(0);

            if kv_h == 0 {
                let lin_slot = linear_conv_dims.len();
                let is_gdp = g.has_tensor(&format!("{p}.attn_q.weight"))
                    && g.has_tensor(&format!("{p}.attn_k.weight"))
                    && g.has_tensor(&format!("{p}.attn_v.weight"))
                    && g.has_tensor(&format!("{p}.attn_gate.weight"));

                if is_gdp {
                    let nh_sh = (cfg.ssm_heads / world).max(1);
                    let k_total = g.tensor(&format!("{p}.attn_k.weight"))?.dims[1] as usize;
                    let num_hh = (k_total / (cfg.ssm_heads * head_k).max(1)).max(1);
                    let conv_dim_sh = nh_sh * head_k + num_hh * nh_sh * head_k + num_hh * nh_sh * head_v;
                    linear_conv_dims.push(conv_dim_sh);
                    linear_state_elems.push(nh_sh * head_k * head_v);

                    let conv_host = g
                        .has_tensor(&format!("{p}.ssm_conv1d.weight"))
                        .then(|| load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_conv1d.weight")).map(|x| x.1))
                        .transpose()?;
                    let conv_b_host = g
                        .has_tensor(&format!("{p}.ssm_conv1d.bias"))
                        .then(|| load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_conv1d.bias")).map(|x| x.1))
                        .transpose()?;
                    let mut a_full = if g.has_tensor(&format!("{p}.ssm_a.weight")) {
                        load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_a.weight"))?.1
                    } else if g.has_tensor(&format!("{p}.ssm_a")) {
                        load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_a"))?
                            .1
                            .into_iter()
                            .map(|v| if v < 0.0 { v } else { -v.exp() })
                            .collect()
                    } else {
                        vec![-1.0f32; cfg.ssm_heads.max(world * nh_sh)]
                    };
                    if a_full.len() < world * nh_sh {
                        a_full.resize(world * nh_sh, -1.0);
                    }
                    let mut dt_full = if g.has_tensor(&format!("{p}.ssm_dt.bias")) {
                        load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_dt.bias"))?.1
                    } else {
                        vec![0.0f32; cfg.ssm_heads.max(world * nh_sh)]
                    };
                    if dt_full.len() < world * nh_sh {
                        dt_full.resize(world * nh_sh, 0.0);
                    }
                    let norm_full = g
                        .has_tensor(&format!("{p}.ssm_norm.weight"))
                        .then(|| load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_norm.weight")).map(|x| x.1))
                        .transpose()?;

                    let q_name = format!("{p}.attn_q.weight");
                    let k_name = format!("{p}.attn_k.weight");
                    let v_name = format!("{p}.attn_v.weight");
                    let g_name = format!("{p}.attn_gate.weight");
                    let al_name = format!("{p}.ssm_alpha.weight");
                    let be_name = format!("{p}.ssm_beta.weight");
                    let o_name = format!("{p}.attn_output.weight");

                    for gi in 0..world {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        unsafe {
                            let _ = cu::cuCtxSetCurrent(tp.ctxs[gi].cu_ctx());
                        }
                        let s = &tp.streams[gi];
                        let k_g = &tp.kernels[gi];
                        let h0 = gi * nh_sh;
                        let mut qkvg_parts: Vec<(&str, usize, usize)> = Vec::with_capacity(2 + 2 * num_hh);
                        qkvg_parts.push((&q_name, h0 * head_k, nh_sh * head_k));
                        for r in 0..num_hh {
                            qkvg_parts.push((&k_name, (r * cfg.ssm_heads + h0) * head_k, nh_sh * head_k));
                        }
                        for r in 0..num_hh {
                            qkvg_parts.push((&v_name, (r * cfg.ssm_heads + h0) * head_v, nh_sh * head_v));
                        }
                        qkvg_parts.push((&g_name, h0 * head_v, nh_sh * head_v));
                        let wqkv_gate = NcColProj::from_gguf_parts(&g, s, k_g, &qkvg_parts, isq)?;

                        let mut ab_parts: Vec<(&str, usize, usize)> = Vec::with_capacity(1 + num_hh);
                        ab_parts.push((&al_name, h0, nh_sh));
                        for r in 0..num_hh {
                            ab_parts.push((&be_name, r * cfg.ssm_heads + h0, nh_sh));
                        }
                        let w_ab = NcColProj::from_gguf_parts(&g, s, k_g, &ab_parts, IsqMode::None)?;

                        let q_tot = cfg.ssm_heads * head_k;
                        let k_tot = num_hh * q_tot;
                        let conv_w = if let Some(ch) = &conv_host {
                            let ks = cfg.ssm_conv_kernel;
                            let mut c_sh = Vec::with_capacity(conv_dim_sh * ks);
                            c_sh.extend_from_slice(&ch[h0 * head_k * ks..(h0 + nh_sh) * head_k * ks]);
                            for r in 0..num_hh {
                                let c0 = q_tot + (r * cfg.ssm_heads + h0) * head_k;
                                c_sh.extend_from_slice(&ch[c0 * ks..(c0 + nh_sh * head_k) * ks]);
                            }
                            for r in 0..num_hh {
                                let c0 = q_tot + k_tot + (r * cfg.ssm_heads + h0) * head_v;
                                c_sh.extend_from_slice(&ch[c0 * ks..(c0 + nh_sh * head_v) * ks]);
                            }
                            Some(s.clone_htod(&c_sh)?)
                        } else {
                            None
                        };
                        let conv_b = if let Some(cbh) = &conv_b_host {
                            let mut b_sh = Vec::with_capacity(conv_dim_sh);
                            b_sh.extend_from_slice(&cbh[h0 * head_k..(h0 + nh_sh) * head_k]);
                            for r in 0..num_hh {
                                let c0 = q_tot + (r * cfg.ssm_heads + h0) * head_k;
                                b_sh.extend_from_slice(&cbh[c0..c0 + nh_sh * head_k]);
                            }
                            for r in 0..num_hh {
                                let c0 = q_tot + k_tot + (r * cfg.ssm_heads + h0) * head_v;
                                b_sh.extend_from_slice(&cbh[c0..c0 + nh_sh * head_v]);
                            }
                            Some(s.clone_htod(&b_sh)?)
                        } else {
                            None
                        };
                        let ssm_norm = norm_full
                            .as_ref()
                            .map(|nf| {
                                if nf.len() >= (h0 + nh_sh) * head_v {
                                    s.clone_htod(&nf[h0 * head_v..(h0 + nh_sh) * head_v])
                                } else {
                                    s.clone_htod(&nf[..head_v.min(nf.len())])
                                }
                            })
                            .transpose()?;
                        let a_neg_exp_dev = s.clone_htod(&a_full[h0..h0 + nh_sh])?;
                        let dt_bias_dev = s.clone_htod(&dt_full[h0..h0 + nh_sh])?;
                        let wo = NcWeight::from_quant(
                            QuantWeight::load_2d_row_shard(&g, s, &o_name, isq, h0 * head_v, nh_sh * head_v)?,
                            k_g,
                        )?;
                        let mixer_norm = load_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?.0;
                        let (ffn_norm, ffn) = Self::load_ffn_shard(
                            &g,
                            &tp,
                            gi,
                            world,
                            &p,
                            &cfg,
                            isq,
                            hot_slots_per_layer,
                            lat_down_host.as_ref(),
                            il,
                            Some(&mut exp_ctxs[gi]),
                        )?;
                        layers[gi].push(NcLayer {
                            hc_attn: hc_attn_0.clone(),
                            mixer_norm,
                            mixer: NcMixer::Gdp {
                                linear_slot: lin_slot,
                                nh_sh,
                                num_hh,
                                head_k,
                                head_v,
                                wqkv_gate,
                                w_ab,
                                conv_w,
                                conv_b,
                                a_neg_exp_dev,
                                dt_bias_dev,
                                ssm_norm,
                                wo,
                            },
                            hc_ffn: hc_ffn_0.clone(),
                            ffn_norm,
                            ffn,
                        });
                    }
                } else {
                    // Synthetic / generic `ssm_in` fallback (`world == 1` or sharded).
                    let nh_sh = (cfg.ssm_heads / world).max(1);
                    linear_conv_dims.push(nh_sh * head_v + 2 * nh_sh * head_k);
                    linear_state_elems.push(nh_sh * head_k * head_v);
                    let in_name = if g.has_tensor(&format!("{p}.ssm_in.weight")) {
                        format!("{p}.ssm_in.weight")
                    } else {
                        format!("{p}.attn_qkv.weight")
                    };
                    let out_name = if g.has_tensor(&format!("{p}.ssm_out.weight")) {
                        format!("{p}.ssm_out.weight")
                    } else {
                        format!("{p}.attn_output.weight")
                    };
                    let in_proj_host = QuantWeight::prepare_2d_host(&g, &in_name, isq)?;
                    let out_proj_host = QuantWeight::prepare_2d_host(&g, &out_name, isq)?;
                    for gi in 0..world {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        unsafe {
                            let _ = cu::cuCtxSetCurrent(tp.ctxs[gi].cu_ctx());
                        }
                        let s = &tp.streams[gi];
                        let k_g = &tp.kernels[gi];
                        let mixer_norm = load_opt_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?
                            .or(load_opt_f32_vec(&g, s, &format!("{p}.ssm_norm.weight"))?)
                            .with_context(|| format!("nemochonk {p}: missing mixer norm"))?;
                        let in_proj = NcWeight::from_quant(in_proj_host.upload(s)?, k_g)?;
                        let out_proj = NcWeight::from_quant(out_proj_host.upload(s)?, k_g)?;
                        let conv_w = load_opt_f32_vec(&g, s, &format!("{p}.ssm_conv1d.weight"))?;
                        let conv_b = load_opt_f32_vec(&g, s, &format!("{p}.ssm_conv1d.bias"))?;
                        let a_neg_exp = vec![-2.0f32.exp(); nh_sh];
                        let dt_bias = vec![0.0f32; nh_sh];
                        let norm_w = load_opt_f32_vec(&g, s, &format!("{p}.ssm_out_norm.weight"))?;
                        let (ffn_norm, ffn) = Self::load_ffn_shard(
                            &g,
                            &tp,
                            gi,
                            world,
                            &p,
                            &cfg,
                            isq,
                            hot_slots_per_layer,
                            lat_down_host.as_ref(),
                            il,
                            Some(&mut exp_ctxs[gi]),
                        )?;
                        layers[gi].push(NcLayer {
                            hc_attn: hc_attn_0.clone(),
                            mixer_norm,
                            mixer: NcMixer::LinearFallback {
                                linear_slot: lin_slot,
                                nh_sh,
                                in_proj,
                                conv_w,
                                conv_b,
                                a_neg_exp,
                                dt_bias,
                                norm_w,
                                out_proj,
                            },
                            hc_ffn: hc_ffn_0.clone(),
                            ffn_norm,
                            ffn,
                        });
                    }
                }
            } else {
                let attn_slot = n_attn_layers;
                n_attn_layers += 1;
                let nqh_sh = cfg.n_q_heads / world;
                let nkvh_sh = (kv_h / world).max(1);
                kv_dims.push(nkvh_sh * cfg.head_dim);

                let has_indexer = cfg.indexer_dim > 0 && g.has_tensor(&format!("{p}.indexer.attn_k.weight"));
                let cur_idx_slot = if has_indexer {
                    let sl = n_idx_layers;
                    n_idx_layers += 1;
                    Some(sl)
                } else {
                    None
                };
                let idx_hosts = if cur_idx_slot.is_some() {
                    Some((
                        QuantWeight::prepare_2d_host(&g, &format!("{p}.indexer.attn_q_b.weight"), isq)?,
                        QuantWeight::prepare_2d_host(&g, &format!("{p}.indexer.attn_k.weight"), isq)?,
                        QuantWeight::prepare_2d_host(&g, &format!("{p}.indexer.proj.weight"), IsqMode::None)?,
                    ))
                } else {
                    None
                };

                for gi in 0..world {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    unsafe {
                        let _ = cu::cuCtxSetCurrent(tp.ctxs[gi].cu_ctx());
                    }
                    let s = &tp.streams[gi];
                    let k_g = &tp.kernels[gi];
                    let mixer_norm = load_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?.0;
                    let q_start = gi * nqh_sh * cfg.head_dim;
                    let q_cnt = nqh_sh * cfg.head_dim;
                    let kv_head_start = (gi * kv_h / world) * cfg.head_dim;
                    let kv_cnt = nkvh_sh * cfg.head_dim;

                    let wq = NcWeight::from_quant(
                        QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_q.weight"), isq, q_start, q_cnt)?,
                        k_g,
                    )?;
                    let wk = NcWeight::from_quant(
                        QuantWeight::load_2d_col_shard(
                            &g,
                            s,
                            &format!("{p}.attn_k.weight"),
                            isq,
                            kv_head_start,
                            kv_cnt,
                        )?,
                        k_g,
                    )?;
                    let wv = NcWeight::from_quant(
                        QuantWeight::load_2d_col_shard(
                            &g,
                            s,
                            &format!("{p}.attn_v.weight"),
                            isq,
                            kv_head_start,
                            kv_cnt,
                        )?,
                        k_g,
                    )?;
                    let wo = NcWeight::from_quant(
                        QuantWeight::load_2d_row_shard(&g, s, &format!("{p}.attn_output.weight"), isq, q_start, q_cnt)?,
                        k_g,
                    )?;
                    let q_norm = load_opt_f32_vec(&g, s, &format!("{p}.attn_q_norm.weight"))?;
                    let k_norm = load_opt_f32_vec(&g, s, &format!("{p}.attn_k_norm.weight"))?;

                    let indexer = if let (Some(idx_slot), Some((wqb_h, wk_h, proj_h))) = (cur_idx_slot, &idx_hosts) {
                        Some(NcIndexer {
                            idx_slot,
                            q_norm_w: load_f32_vec(&g, s, &format!("{p}.indexer.q_norm.weight"))?.0,
                            q_norm_b: load_opt_f32_vec(&g, s, &format!("{p}.indexer.q_norm.bias"))?,
                            wq_b: NcWeight::from_quant(wqb_h.upload(s)?, k_g)?,
                            wk: NcWeight::from_quant(wk_h.upload(s)?, k_g)?,
                            k_norm_w: load_f32_vec(&g, s, &format!("{p}.indexer.k_norm.weight"))?.0,
                            k_norm_b: load_opt_f32_vec(&g, s, &format!("{p}.indexer.k_norm.bias"))?,
                            proj: NcWeight::from_quant(proj_h.upload(s)?, k_g)?,
                        })
                    } else {
                        None
                    };

                    let (ffn_norm, ffn) = Self::load_ffn_shard(
                        &g,
                        &tp,
                        gi,
                        world,
                        &p,
                        &cfg,
                        isq,
                        hot_slots_per_layer,
                        lat_down_host.as_ref(),
                        il,
                        Some(&mut exp_ctxs[gi]),
                    )?;
                    layers[gi].push(NcLayer {
                        hc_attn: hc_attn_0.clone(),
                        mixer_norm,
                        mixer: NcMixer::Attention {
                            attn_slot,
                            nqh_sh,
                            nkvh_sh,
                            wq,
                            wk,
                            wv,
                            wo,
                            q_norm,
                            k_norm,
                            indexer,
                        },
                        hc_ffn: hc_ffn_0.clone(),
                        ffn_norm,
                        ffn,
                    });
                }
            }
        }

        for (gi, ec) in exp_ctxs.iter().enumerate() {
            ec.log_summary(gi);
        }
        drop(exp_ctxs);

        let hc_head_read = if g.has_tensor("hc_head_read.weight") {
            load_f32_vec(&g, &tp.streams[0], "hc_head_read.weight")?.1
        } else {
            let mut v = vec![0.0f32; cfg.hc_count];
            v[0] = 1.0;
            v
        };

        let mut output_norm = Vec::with_capacity(world);
        let mut output = Vec::with_capacity(world);
        let mut ones_head_v = Vec::with_capacity(world);
        let lm_name = if g.has_tensor("output.weight") { "output.weight" } else { "token_embd.weight" };
        for gi in 0..world {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(tp.ctxs[gi].cu_ctx());
            }
            let s = &tp.streams[gi];
            let k_g = &tp.kernels[gi];
            output_norm.push(load_f32_vec(&g, s, "output_norm.weight")?.0);
            output.push(NcWeight::from_quant(
                QuantWeight::load_2d_col_shard(&g, s, lm_name, isq, gi * vocab_sh, vocab_sh)?,
                k_g,
            )?);
            ones_head_v.push(s.clone_htod(&vec![1.0f32; head_v])?);
        }

        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let kv_block_size = opts.kv_block_size.max(16);
        if opts.max_context > 0 {
            cfg.max_context = opts.max_context.min(cfg.max_context);
        }
        tracing::info!(
            "NemoChonk weights loaded across {} GPU(s): {} layers ({} GDP, {} DSA, {} indexers)",
            world,
            cfg.n_layers,
            linear_conv_dims.len(),
            n_attn_layers,
            n_idx_layers,
        );

        let lat_dim_ws = cfg.moe_latent_size.max(cfg.hidden);
        let mut ws = Vec::with_capacity(world);
        let mut ws_o_cells = Vec::with_capacity(world);
        let mut ws_d_cells = Vec::with_capacity(world);
        let mut ws_lat_cells = Vec::with_capacity(world);
        for gi in 0..world {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(tp.ctxs[gi].cu_ctx());
            }
            let s = &tp.streams[gi];
            ws.push(NcGpuWorkspace::allocate(
                s,
                &cfg,
                &layers[gi],
                world,
                vocab_sh,
                linear_conv_dims.len(),
                MAX_WS_TOKENS,
                false,
            )?);
            if nc_graph_enabled() && (world == 1 || tp.events.spin_enabled()) {
                if let Some(w) = ws.last_mut() {
                    w.graph = Some(NcDecodeGraphs::new(&tp.ctxs[gi])?);
                }
            }
            ws_o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(MAX_WS_TOKENS * cfg.hidden)?));
            ws_d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(MAX_WS_TOKENS * cfg.hidden)?));
            // `+ hidden`: room for the shared-expert partial riding the latent AR (AR fold).
            ws_lat_cells.push(SyncCell::new(s.alloc_zeros::<f32>(MAX_WS_TOKENS * (lat_dim_ws + cfg.hidden))?));
        }

        // CanonicalLinear GPU repack for remaining dense `NcWeight::Raw` projections (per rank).
        for gi in 0..world {
            let Some(c) = ws[gi].repack.canon.as_ref() else { continue };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for NemoChonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(tp.ctxs[gi].cu_ctx());
            }
            let s = &tp.streams[gi];
            let mut net_extra = 0usize;
            let mut peak_one = 0usize;
            let mut account = |nw: &NcWeight| {
                if let NcWeight::Raw(w) = nw {
                    if w.n_out < 64 {
                        return;
                    }
                    let est = canon_repack_bytes(w);
                    if est > 0 {
                        net_extra = net_extra.saturating_add(est.saturating_sub(w.bytes.len()));
                        peak_one = peak_one.max(est);
                    }
                }
            };
            account(&output[gi]);
            for lw in &layers[gi] {
                match &lw.mixer {
                    NcMixer::Gdp { wqkv_gate, w_ab, wo, .. } => {
                        wqkv_gate.for_each_weight(&mut account);
                        w_ab.for_each_weight(&mut account);
                        account(wo);
                    }
                    NcMixer::LinearFallback { in_proj, out_proj, .. } => {
                        account(in_proj);
                        account(out_proj);
                    }
                    NcMixer::Attention { wq, wk, wv, wo, indexer, .. } => {
                        account(wq);
                        account(wk);
                        account(wv);
                        account(wo);
                        if let Some(idx) = indexer.as_ref() {
                            account(&idx.wq_b);
                            account(&idx.wk);
                        }
                    }
                }
                match &lw.ffn {
                    NcFfn::None => {}
                    NcFfn::Dense { gate, up, down, .. } => {
                        if let Some(g) = gate.as_ref() {
                            account(g);
                        }
                        account(up);
                        account(down);
                    }
                    NcFfn::Moe { latent_down, latent_up_sh, latent_up_full, shared, .. } => {
                        if let Some(w) = latent_down.as_ref() {
                            account(w);
                        }
                        if let Some(w) = latent_up_sh.as_ref() {
                            account(w);
                        }
                        if let Some(w) = latent_up_full.as_ref() {
                            account(w);
                        }
                        if let Some((sg, su, sd)) = shared.as_ref() {
                            if let Some(w) = sg.as_ref() {
                                account(w);
                            }
                            account(su);
                            account(sd);
                        }
                    }
                }
            }
            let extra = net_extra.saturating_add(peak_one);
            let free_now = tp.ctxs[gi].mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
            let reserve_dense: u64 = 1u64 << 30; // 1 GiB (each repack frees raw w.bytes immediately)
            let fits = peak_one > 0 && free_now > (extra as u64).saturating_add(reserve_dense);
            if !fits && peak_one > 0 {
                tracing::info!(
                    rank = gi,
                    free_mib = free_now >> 20,
                    need_mib = ((extra as u64).saturating_add(reserve_dense)) >> 20,
                    "NemoChonk: skipping canonical dense repack (insufficient VRAM headroom)"
                );
            }
            if fits {
                let mut n_rep = 0usize;
                let t0 = std::time::Instant::now();
                let mut try_rep = |nw: &mut NcWeight| -> Result<()> {
                    if let NcWeight::Raw(w) = nw {
                        if w.n_out < 64 || !w.n_in.is_multiple_of(32) {
                            return Ok(());
                        }
                        if c.repack(s, w)? {
                            n_rep += 1;
                        }
                    }
                    Ok(())
                };
                try_rep(&mut output[gi])?;
                for lw in &mut layers[gi] {
                    match &mut lw.mixer {
                        NcMixer::Gdp { wqkv_gate, w_ab, wo, .. } => {
                            wqkv_gate.try_for_each_weight_mut(&mut try_rep)?;
                            w_ab.try_for_each_weight_mut(&mut try_rep)?;
                            try_rep(wo)?;
                        }
                        NcMixer::LinearFallback { in_proj, out_proj, .. } => {
                            try_rep(in_proj)?;
                            try_rep(out_proj)?;
                        }
                        NcMixer::Attention { wq, wk, wv, wo, indexer, .. } => {
                            try_rep(wq)?;
                            try_rep(wk)?;
                            try_rep(wv)?;
                            try_rep(wo)?;
                            if let Some(idx) = indexer.as_mut() {
                                try_rep(&mut idx.wq_b)?;
                                try_rep(&mut idx.wk)?;
                            }
                        }
                    }
                    match &mut lw.ffn {
                        NcFfn::None => {}
                        NcFfn::Dense { gate, up, down, .. } => {
                            if let Some(g) = gate.as_mut() {
                                try_rep(g)?;
                            }
                            try_rep(up)?;
                            try_rep(down)?;
                        }
                        NcFfn::Moe { latent_down, latent_up_sh, latent_up_full, shared, .. } => {
                            if let Some(w) = latent_down.as_mut() {
                                try_rep(w)?;
                            }
                            if let Some(w) = latent_up_sh.as_mut() {
                                try_rep(w)?;
                            }
                            if let Some(w) = latent_up_full.as_mut() {
                                try_rep(w)?;
                            }
                            if let Some((sg, su, sd)) = shared.as_mut() {
                                if let Some(w) = sg.as_mut() {
                                    try_rep(w)?;
                                }
                                try_rep(su)?;
                                try_rep(sd)?;
                            }
                        }
                    }
                }
                if n_rep > 0 {
                    s.synchronize()?;
                    tracing::info!(
                        rank = gi,
                        repacked = n_rep,
                        ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                        "NemoChonk: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                    );
                }
            }
        }

        Ok(Self {
            cfg,
            tp,
            world,
            vocab_sh,
            kv_dtype,
            kv_block_size,
            kv_dims,
            n_idx_layers,
            pending_kv_opts: Some(opts),
            img_break_emb,
            token_embd,
            embd_idx,
            layers,
            hc_head_read,
            output_norm,
            output,
            ones_head_v,
            kv_pools: Vec::new(),
            dsa_idx_pools: Vec::new(),
            ws,
            ws_o_cells,
            ws_d_cells,
            ws_lat_cells,
            pf_cap: 0,
            pf_ws: Vec::new(),
            pf_o_cells: Vec::new(),
            pf_d_cells: Vec::new(),
            pf_lat_cells: Vec::new(),
            linear_conv_dims,
            linear_state_elems,
            seq_states: HashMap::new(),
            saved_gpu_states: HashMap::new(),
            pending_verify: HashMap::new(),
            verify_epoch: 0,
            fallback_tables: HashMap::new(),
            next_fallback_block: 0,
            mtp_hiddens: HashMap::new(),
            mtp_states: HashMap::new(),
            mtp_accept_hist: MtpAcceptHist::default(),
            mtp_last_draft: HashMap::new(),
            vision: None,
            mtp: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_ffn_shard(
        g: &Gguf,
        tp: &TpGroup,
        gi: usize,
        world: usize,
        p: &str,
        cfg: &NemoChonkConfig,
        isq: IsqMode,
        hot_slots_per_layer: Option<usize>,
        lat_down_host: Option<&PreQuantizedHost>,
        il: usize,
        exp_ctx: Option<&mut NcExpertLoadCtx>,
    ) -> Result<(Option<CudaSlice<f32>>, NcFfn)> {
        let s = &tp.streams[gi];
        let k_g = &tp.kernels[gi];
        let ffn_norm = load_opt_f32_vec(g, s, &format!("{p}.ffn_norm.weight"))?;
        if g.has_tensor(&format!("{p}.ffn_up_exps.weight")) {
            // Resolve the grouped MoE kernels for this context now, never inside a graph capture.
            if crate::moe::grouped_enabled() {
                crate::moe::GroupedMoe::for_stream(s)?;
            }
            let hc_moe_read = g
                .has_tensor(&format!("{p}.hc_moe_read.weight"))
                .then(|| load_f32_vec(g, s, &format!("{p}.hc_moe_read.weight")).map(|x| x.1))
                .transpose()?;
            let pre_exp_norm = load_opt_f32_vec(g, s, &format!("{p}.ffn_pre_exp_norm.weight"))?;
            let router =
                NcWeight::from_quant(QuantWeight::load_2d_bf16(g, s, &format!("{p}.ffn_gate_inp.weight"))?, k_g)?;
            let (router_bias_dev, router_bias) = if g.has_tensor(&format!("{p}.exp_probs_b.bias")) {
                let (d, v) = load_f32_vec(g, s, &format!("{p}.exp_probs_b.bias"))?;
                (Some(d), Some(v))
            } else {
                (None, None)
            };
            let latent_down = if let Some(ldh) = lat_down_host {
                Some(NcWeight::from_quant(ldh.upload(s)?, k_g)?)
            } else if g.has_tensor(&format!("{p}.ffn_latent_down.weight")) {
                Some(NcWeight::from_quant(
                    QuantWeight::load_2d(g, s, &format!("{p}.ffn_latent_down.weight"), isq)?,
                    k_g,
                )?)
            } else {
                None
            };
            let routed_norm = load_opt_f32_vec(g, s, &format!("{p}.ffn_routed_norm.weight"))?;
            let (latent_up_sh, latent_col_start, latent_col_count) =
                if g.has_tensor(&format!("{p}.ffn_latent_up.weight")) {
                    let lat_in = g.tensor(&format!("{p}.ffn_latent_up.weight"))?.dims[0] as usize;
                    let sh = lat_in / world;
                    let c0 = gi * sh;
                    let lu = NcWeight::from_quant(
                        QuantWeight::load_2d_row_shard(g, s, &format!("{p}.ffn_latent_up.weight"), isq, c0, sh)?,
                        k_g,
                    )?;
                    (Some(lu), c0, sh)
                } else {
                    (None, gi * (cfg.hidden / world), cfg.hidden / world)
                };

            let latent_up_full = if world > 1
                && nc_fold_ar_enabled()
                && routed_norm.is_some()
                && g.has_tensor(&format!("{p}.ffn_latent_up.weight"))
            {
                Some(NcWeight::from_quant(QuantWeight::load_2d(g, s, &format!("{p}.ffn_latent_up.weight"), isq)?, k_g)?)
            } else {
                None
            };

            let gate_exp_name = format!("{p}.ffn_gate_exps.weight");
            let up_exp_name = format!("{p}.ffn_up_exps.weight");
            let down_exp_name = format!("{p}.ffn_down_exps.weight");
            let has_gate_exp = g.has_tensor(&gate_exp_name);
            let act_kind = if has_gate_exp { 0 } else { 2 };
            let exp_per_gpu = cfg.n_experts / world;
            let exp_start = gi * exp_per_gpu;
            let exp_end = exp_start + exp_per_gpu;
            let use_unified = exp_ctx.as_deref().is_some_and(|ec| ec.can_use_unified(il));
            let experts = if use_unified {
                let ec = exp_ctx.expect("use_unified checked Some");
                let need_i8 = ec.layer_i8_need[il];
                let rem_dense = ec.remaining_dense_est(il);
                let can = ec.canon.as_ref().expect("can_use_unified checked canon");
                if need_i8 <= ec.budget {
                    ec.budget -= need_i8;
                    let tmp = ec.repack_tmp.as_mut().expect("can_use_unified checked repack_tmp");
                    let u_gate = has_gate_exp
                        .then(|| load_resident_i8_matrix(g, s, &can.k, &gate_exp_name, exp_start, exp_end, tmp))
                        .transpose()?;
                    let u_up = load_resident_i8_matrix(g, s, &can.k, &up_exp_name, exp_start, exp_end, tmp)?;
                    let u_down = load_resident_i8_matrix(g, s, &can.k, &down_exp_name, exp_start, exp_end, tmp)?;
                    let tracker = SlotTracker::new(cfg.n_experts, 0, TieredSlotPolicy::default());
                    let um = UnifiedMoeLayer::new(u_gate, u_up, u_down, tracker);
                    ec.n_res_unified += 1;
                    NcExperts::ResidentUnified(um)
                } else {
                    ec.budget = 0;
                    let rem_tiered = ec.layer_i8_need[il..].iter().filter(|&&b| b > 0).count();
                    let u_t = g.tensor(&up_exp_name)?;
                    let d_t = g.tensor(&down_exp_name)?;
                    let g_t_opt = has_gate_exp.then(|| g.tensor(&gate_exp_name)).transpose()?;
                    let (u_in, u_out) = (u_t.dims[0] as usize, u_t.dims[1] as usize);
                    let (d_in, d_out) = (d_t.dims[0] as usize, d_t.dims[1] as usize);
                    let slot_bytes = (crate::w4_marlin::W4MarlinKernels::i8tc_bytes(u_t.ty, u_in, u_out)
                        + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(d_t.ty, d_in, d_out)
                        + g_t_opt.map_or(0, |g_t| {
                            crate::w4_marlin::W4MarlinKernels::i8tc_bytes(
                                g_t.ty,
                                g_t.dims[0] as usize,
                                g_t.dims[1] as usize,
                            )
                        })) as u64;
                    let n_mats = if has_gate_exp { 3 } else { 2 };
                    let ptr_table_bytes =
                        (n_mats * cfg.n_experts * std::mem::size_of::<u64>() * rem_tiered.max(1)) as u64;
                    let headroom = ec
                        .tiered_reserve
                        .saturating_add(rem_dense)
                        .saturating_add(ec.ws_est)
                        .saturating_add(ptr_table_bytes)
                        .saturating_add(slot_bytes);
                    let cur_free = tp.ctxs[gi].mem_get_info()?.0 as u64;
                    if cur_free <= headroom.saturating_add(slot_bytes) {
                        bail!(
                            "NemoChonk: rank {gi} layer {il} tiered experts need at least {:.1} MiB for 1 VRAM slot \
                             + {:.1} MiB headroom, but only {:.1} MiB VRAM is free",
                            slot_bytes as f64 / (1u64 << 20) as f64,
                            headroom as f64 / (1u64 << 20) as f64,
                            cur_free as f64 / (1u64 << 20) as f64
                        );
                    }
                    let pool_budget = cur_free.saturating_sub(headroom);
                    let per_layer_budget = pool_budget / (rem_tiered.max(1) as u64);
                    let n_slots = match ec.tiered_slots_override {
                        Some(ov) => ov.clamp(1, exp_per_gpu),
                        None => ((per_layer_budget / slot_bytes.max(1)) as usize).clamp(1, exp_per_gpu),
                    };
                    if !ec.tiered_logged {
                        ec.tiered_logged = true;
                        tracing::info!(
                            rank = gi,
                            first_layer = il,
                            rem_tiered,
                            n_slots,
                            top_k = cfg.n_experts_used,
                            slot_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                            free_mib = format_args!("{:.1}", cur_free as f64 / (1u64 << 20) as f64),
                            headroom_mib = format_args!("{:.1}", headroom as f64 / (1u64 << 20) as f64),
                            "NemoChonk: falling back to UnifiedMoeLayer::Tiered \
                             (pinned host RAM + bounded VRAM slots)"
                        );
                        if n_slots < cfg.n_experts_used {
                            tracing::warn!(
                                rank = gi,
                                n_slots,
                                top_k = cfg.n_experts_used,
                                "NemoChonk: tiered VRAM slots < top_k; single-token decode will split into waves"
                            );
                        }
                    }
                    let tmp = ec.repack_tmp.as_mut().expect("can_use_unified checked repack_tmp");
                    let u_gate = has_gate_exp
                        .then(|| {
                            load_tiered_i8_matrix(
                                g,
                                &tp.ctxs[gi],
                                s,
                                &can.k,
                                &gate_exp_name,
                                exp_start,
                                exp_end,
                                n_slots,
                                tmp,
                            )
                            .map(|(m, _)| m)
                        })
                        .transpose()?;
                    let (u_up, _) = load_tiered_i8_matrix(
                        g,
                        &tp.ctxs[gi],
                        s,
                        &can.k,
                        &up_exp_name,
                        exp_start,
                        exp_end,
                        n_slots,
                        tmp,
                    )?;
                    let (u_down, _) = load_tiered_i8_matrix(
                        g,
                        &tp.ctxs[gi],
                        s,
                        &can.k,
                        &down_exp_name,
                        exp_start,
                        exp_end,
                        n_slots,
                        tmp,
                    )?;
                    let tracker = SlotTracker::new(cfg.n_experts, n_slots, TieredSlotPolicy::default());
                    let um = UnifiedMoeLayer::new(u_gate, u_up, u_down, tracker);
                    ec.n_tiered_unified += 1;
                    NcExperts::TieredUnified { exp_start, exp_end, layer: Box::new(std::sync::Mutex::new(um)) }
                }
            } else if hot_slots_per_layer.is_some() && world == 1 {
                if let Some(ec) = exp_ctx {
                    ec.n_legacy_bank += 1;
                }
                NcExperts::Tiered(ExpertBank::load(
                    &tp.ctxs[gi],
                    s,
                    g,
                    has_gate_exp.then_some(gate_exp_name.as_str()),
                    &up_exp_name,
                    &down_exp_name,
                    isq,
                    hot_slots_per_layer,
                    cfg.n_experts_used,
                )?)
            } else {
                let gate = has_gate_exp
                    .then(|| QuantWeight::load_3d_expert_range(g, s, &gate_exp_name, isq, exp_start, exp_per_gpu))
                    .transpose()?;
                let up = QuantWeight::load_3d_expert_range(g, s, &up_exp_name, isq, exp_start, exp_per_gpu)?;
                let down = QuantWeight::load_3d_expert_range(g, s, &down_exp_name, isq, exp_start, exp_per_gpu)?;
                let up_ty = up.first().map_or(tllm_gguf::GgmlType::F32, |w| w.ty);
                let down_ty = down.first().map_or(tllm_gguf::GgmlType::F32, |w| w.ty);
                let gate_ty = gate.as_ref().and_then(|gv| gv.first()).map_or(up_ty, |w| w.ty);
                let up_ptrs: Vec<u64> = up.iter().map(|w| dev_addr_u8(s, &w.bytes)).collect();
                let down_ptrs: Vec<u64> = down.iter().map(|w| dev_addr_u8(s, &w.bytes)).collect();
                let gate_ptrs_dev = gate
                    .as_ref()
                    .map(|gv| {
                        let gps: Vec<u64> = gv.iter().map(|w| dev_addr_u8(s, &w.bytes)).collect();
                        s.clone_htod(&gps)
                    })
                    .transpose()?;
                let up_ptrs_dev = s.clone_htod(&up_ptrs)?;
                let down_ptrs_dev = s.clone_htod(&down_ptrs)?;
                if let Some(ec) = exp_ctx {
                    let raw_bytes = (up.iter().map(|w| w.bytes.len()).sum::<usize>()
                        + down.iter().map(|w| w.bytes.len()).sum::<usize>()
                        + gate.as_ref().map_or(0, |gv| gv.iter().map(|w| w.bytes.len()).sum::<usize>()))
                        as u64;
                    ec.budget = ec.budget.saturating_sub(raw_bytes);
                    ec.n_raw_sharded += 1;
                }
                NcExperts::Sharded {
                    exp_start,
                    gate,
                    up,
                    down,
                    gate_ptrs_dev,
                    up_ptrs_dev,
                    down_ptrs_dev,
                    gate_ty,
                    up_ty,
                    down_ty,
                }
            };

            let shared = if g.has_tensor(&format!("{p}.ffn_up_shexp.weight")) {
                let s_tot = g.tensor(&format!("{p}.ffn_up_shexp.weight"))?.dims[1] as usize;
                let s_sh = s_tot / world;
                let r0 = gi * s_sh;
                let sg = g
                    .has_tensor(&format!("{p}.ffn_gate_shexp.weight"))
                    .then(|| {
                        QuantWeight::load_2d_col_shard(g, s, &format!("{p}.ffn_gate_shexp.weight"), isq, r0, s_sh)
                            .and_then(|w| NcWeight::from_quant(w, k_g))
                    })
                    .transpose()?;
                let su = NcWeight::from_quant(
                    QuantWeight::load_2d_col_shard(g, s, &format!("{p}.ffn_up_shexp.weight"), isq, r0, s_sh)?,
                    k_g,
                )?;
                let sd = NcWeight::from_quant(
                    QuantWeight::load_2d_row_shard(g, s, &format!("{p}.ffn_down_shexp.weight"), isq, r0, s_sh)?,
                    k_g,
                )?;
                Some((sg, su, sd))
            } else {
                None
            };

            Ok((
                ffn_norm,
                NcFfn::Moe {
                    hc_moe_read,
                    pre_exp_norm,
                    router,
                    router_bias,
                    router_bias_dev,
                    latent_down,
                    routed_norm,
                    latent_up_sh,
                    latent_up_full,
                    latent_col_start,
                    latent_col_count,
                    experts,
                    shared,
                    act_kind,
                },
            ))
        } else if g.has_tensor(&format!("{p}.ffn_up.weight")) {
            let ff_tot = g.tensor(&format!("{p}.ffn_up.weight"))?.dims[1] as usize;
            let ff_sh = ff_tot / world;
            let r0 = gi * ff_sh;
            let gate = g
                .has_tensor(&format!("{p}.ffn_gate.weight"))
                .then(|| {
                    QuantWeight::load_2d_col_shard(g, s, &format!("{p}.ffn_gate.weight"), isq, r0, ff_sh)
                        .and_then(|w| NcWeight::from_quant(w, k_g))
                })
                .transpose()?;
            let up = NcWeight::from_quant(
                QuantWeight::load_2d_col_shard(g, s, &format!("{p}.ffn_up.weight"), isq, r0, ff_sh)?,
                k_g,
            )?;
            let down = NcWeight::from_quant(
                QuantWeight::load_2d_row_shard(g, s, &format!("{p}.ffn_down.weight"), isq, r0, ff_sh)?,
                k_g,
            )?;
            let act_kind = if gate.is_some() { 0 } else { 2 };
            Ok((ffn_norm, NcFfn::Dense { gate, up, down, act_kind }))
        } else {
            Ok((ffn_norm, NcFfn::None))
        }
    }

    /// Attach a companion `mmproj-*.gguf` Pixtral vision tower sharing GPU 0's CUDA context & stream.
    pub fn attach_vision(&mut self, mmproj_path: impl AsRef<Path>, _ordinal: usize) -> Result<()> {
        let mut vt =
            PixtralVisionTower::load_with_context(mmproj_path, self.tp.ctxs[0].clone(), self.tp.streams[0].clone())?;
        if let Some(brk) = &self.img_break_emb {
            vt.set_fallback_img_break(brk.clone());
        }
        self.vision = Some(vt);
        Ok(())
    }

    /// Attach a companion `mtp-*.gguf` (or in-file `nextn`) sequential Multi-Token Prediction head across `self.tp`.
    pub fn attach_mtp(&mut self, mtp_path: impl AsRef<Path>, isq: IsqMode) -> Result<()> {
        let g = Gguf::open(&mtp_path)?;
        let mtp_il = self.cfg.n_layers;
        let p = format!("blk.{mtp_il}");
        if !g.has_tensor(&format!("{p}.nextn.eh_proj.weight")) {
            bail!("MTP GGUF missing {p}.nextn.eh_proj.weight");
        }
        let nqh_sh = self.cfg.n_q_heads / self.world;
        let kv_h = 1usize;
        let nkvh_sh = 1usize;
        let kv_dtype = self.kv_dtype;
        let block_size = self.kv_block_size;
        // `+ 1`: reserve the final block as a dedicated scratch sink for padded MTP sync rows.
        let mtp_blocks = (MTP_RING_TOKENS / block_size).max(16) + 1;

        let eh_proj_host = QuantWeight::prepare_2d_host(&g, &format!("{p}.nextn.eh_proj.weight"), isq)?;
        let mtp_lat_down_host = g
            .has_tensor(&format!("{p}.ffn_latent_down.weight"))
            .then(|| QuantWeight::prepare_2d_host(&g, &format!("{p}.ffn_latent_down.weight"), isq))
            .transpose()?;

        let mut enorm = Vec::with_capacity(self.world);
        let mut hnorm = Vec::with_capacity(self.world);
        let mut eh_proj = Vec::with_capacity(self.world);
        let mut attn_norm = Vec::with_capacity(self.world);
        let mut attn_wq = Vec::with_capacity(self.world);
        let mut attn_wk = Vec::with_capacity(self.world);
        let mut attn_wv = Vec::with_capacity(self.world);
        let mut attn_wo = Vec::with_capacity(self.world);
        let mut ffn_norm = Vec::with_capacity(self.world);
        let mut ffn = Vec::with_capacity(self.world);
        let mut shared_head_norm = Vec::with_capacity(self.world);
        let mut kv_pools = Vec::with_capacity(self.world);
        let mut prev_h = Vec::with_capacity(self.world);
        let mut h_ring = Vec::with_capacity(self.world);

        for gi in 0..self.world {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(self.tp.ctxs[gi].cu_ctx());
            }
            let s = &self.tp.streams[gi];
            let k_g = &self.tp.kernels[gi];
            enorm.push(load_opt_f32_vec(&g, s, &format!("{p}.nextn.enorm.weight"))?);
            hnorm.push(load_opt_f32_vec(&g, s, &format!("{p}.nextn.hnorm.weight"))?);
            eh_proj.push(NcWeight::from_quant(eh_proj_host.upload(s)?, k_g)?);
            attn_norm.push(load_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?.0);
            let q0 = gi * nqh_sh * self.cfg.head_dim;
            let qc = nqh_sh * self.cfg.head_dim;
            let kv0 = (gi * kv_h / self.world) * self.cfg.head_dim;
            let kvc = nkvh_sh * self.cfg.head_dim;
            attn_wq.push(NcWeight::from_quant(
                QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_q.weight"), isq, q0, qc)?,
                k_g,
            )?);
            attn_wk.push(NcWeight::from_quant(
                QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_k.weight"), isq, kv0, kvc)?,
                k_g,
            )?);
            attn_wv.push(NcWeight::from_quant(
                QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_v.weight"), isq, kv0, kvc)?,
                k_g,
            )?);
            attn_wo.push(NcWeight::from_quant(
                QuantWeight::load_2d_row_shard(&g, s, &format!("{p}.attn_output.weight"), isq, q0, qc)?,
                k_g,
            )?);
            let (fn_w, ffn_sh) = Self::load_ffn_shard(
                &g,
                &self.tp,
                gi,
                self.world,
                &p,
                &self.cfg,
                isq,
                None,
                mtp_lat_down_host.as_ref(),
                0,
                None,
            )?;
            ffn_norm.push(fn_w.context("MTP missing ffn_norm")?);
            ffn.push(ffn_sh);
            shared_head_norm.push(load_f32_vec(&g, s, &format!("{p}.nextn.shared_head_norm.weight"))?.0);
            kv_pools.push(PagedKvPool::allocate(s, mtp_blocks, block_size, vec![kvc], kv_dtype)?);
            prev_h.push(s.alloc_zeros::<f32>(MTP_SEQ_SLOTS * self.cfg.hidden)?);
            h_ring.push(s.alloc_zeros::<f32>(MTP_SEQ_SLOTS * MTP_GPU_RING_ROWS * self.cfg.hidden)?);
        }

        self.mtp = Some(MtpHead {
            enorm,
            hnorm,
            eh_proj,
            attn_norm,
            attn_wq,
            attn_wk,
            attn_wv,
            attn_wo,
            ffn_norm,
            ffn,
            shared_head_norm,
            kv_pools,
            prev_h,
            h_ring,
        });
        Ok(())
    }

    /// Apply runtime tuning flags (`--enforce-eager`, `--allreduce-strategy`).
    pub fn configure_runtime(&mut self, cuda_graphs: bool, allreduce_strategy: &str) -> Result<()> {
        self.tp.events.set_strategy(allreduce_strategy);
        let enable_graphs = cuda_graphs && nc_graph_enabled() && (self.world == 1 || self.tp.events.spin_enabled());
        for (gi, w) in self.ws.iter_mut().enumerate() {
            if enable_graphs {
                if w.graph.is_none() {
                    w.graph = Some(NcDecodeGraphs::new(&self.tp.ctxs[gi])?);
                }
            } else {
                w.graph = None;
            }
        }
        Ok(())
    }

    /// Allocate `PagedKvPool` and `FP8_E4M3` DSA Lightning Indexer pools across all GPUs **AFTER**
    /// main weights, Pixtral vision (`mmproj` on GPU 0), and MTP weights are already resident in VRAM!
    pub fn allocate_kv_pools(&mut self, opts: &NemoChonkLoadOpts) -> Result<()> {
        self.pending_kv_opts = None;
        if !self.kv_pools.is_empty() {
            return Ok(());
        }
        for s in &self.tp.streams {
            s.synchronize()?;
        }

        let frac =
            if opts.gpu_memory_fraction > 0.0 { (opts.gpu_memory_fraction as f64).clamp(0.50, 0.98) } else { 0.92 };
        let scratch_reserve: u64 = 1408 << 20; // 1.375 GiB for MoE W8A8 SLICE=2048 scratch + active GDP states
                                               // Co-located ranks (`TLLM_NC_TP` test setups) share one device's free memory.
        let same_dev = self.tp.ctxs.iter().filter(|c| c.cu_device() == self.tp.ctxs[0].cu_device()).count().max(1);

        // Pre-allocate persistent prefill workspace + SyncCells BEFORE sizing the KV pool so the
        // KV pool sizes around it and prefill runs with zero `cuMemAlloc`s!
        // `TLLM_NC_PREFILL_SUBCHUNK` overrides; otherwise default to `PREFILL_SUBCHUNK = 2048`
        // when VRAM headroom safely permits (leaving >= 1.5 GiB for KV pools after `scratch_reserve`).
        if self.pf_cap == 0 {
            let cap = if let Some(ov) = prefill_subchunk_override() {
                ov
            } else {
                let mut min_budget: Option<u64> = None;
                for ctx in &self.tp.ctxs {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    unsafe {
                        let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
                    }
                    if let Ok((free_b, total_b)) = ctx.mem_get_info() {
                        let free = free_b as u64;
                        let total = total_b as u64;
                        let used = total.saturating_sub(free);
                        let max_allowed_used = (total as f64 * frac) as u64;
                        let budget = max_allowed_used.saturating_sub(used).min(free) / (same_dev as u64);
                        min_budget = Some(min_budget.map_or(budget, |cur| cur.min(budget)));
                    }
                }
                let kv_floor_4k: u64 = 2560 << 20; // 2.5 GiB minimum KV pool headroom at 4096
                let kv_floor: u64 = 1536 << 20; // 1.5 GiB minimum KV pool headroom at 2048
                let est = |c: usize| -> u64 {
                    NcGpuWorkspace::estimate_prefill_bytes(&self.cfg, &self.layers[0], self.world, c)
                };
                if let Some(budget) = min_budget {
                    if est(4096) + scratch_reserve + kv_floor_4k <= budget {
                        4096
                    } else if est(2048) + scratch_reserve + kv_floor <= budget {
                        2048
                    } else if est(1024) + scratch_reserve + (512 << 20) <= budget {
                        1024
                    } else {
                        512
                    }
                } else {
                    1024
                }
            };
            let est_mib = NcGpuWorkspace::estimate_prefill_bytes(&self.cfg, &self.layers[0], self.world, cap) >> 20;
            let lat_dim_pf = self.cfg.moe_latent_size.max(self.cfg.hidden);
            let n_lin_pf = self.linear_conv_dims.len();
            let mut pf_ws = Vec::with_capacity(self.world);
            let mut pf_o = Vec::with_capacity(self.world);
            let mut pf_d = Vec::with_capacity(self.world);
            let mut pf_lat = Vec::with_capacity(self.world);
            for gi in 0..self.world {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuCtxSetCurrent(self.tp.ctxs[gi].cu_ctx());
                }
                let s = &self.tp.streams[gi];
                pf_ws.push(NcGpuWorkspace::allocate(
                    s,
                    &self.cfg,
                    &self.layers[gi],
                    self.world,
                    self.vocab_sh,
                    n_lin_pf,
                    cap,
                    true,
                )?);
                pf_o.push(SyncCell::new(s.alloc_zeros::<f32>(cap * self.cfg.hidden)?));
                pf_d.push(SyncCell::new(s.alloc_zeros::<f32>(cap * self.cfg.hidden)?));
                pf_lat.push(SyncCell::new(s.alloc_zeros::<f32>(cap * lat_dim_pf)?));
            }
            tracing::info!(
                "NemoChonk persistent prefill workspace allocated: pf_cap={} (~{} MiB/GPU est)",
                cap,
                est_mib,
            );
            self.pf_cap = cap;
            self.pf_ws = pf_ws;
            self.pf_o_cells = pf_o;
            self.pf_d_cells = pf_d;
            self.pf_lat_cells = pf_lat;
        }

        let mut min_avail: Option<u64> = None;
        for ctx in &self.tp.ctxs {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
            }
            if let Ok((free_b, total_b)) = ctx.mem_get_info() {
                let free = free_b as u64;
                let total = total_b as u64;
                let used = total.saturating_sub(free);
                let max_allowed_used = (total as f64 * frac) as u64;
                let budget_from_util = max_allowed_used.saturating_sub(used).min(free);
                let avail = if budget_from_util > scratch_reserve + (64 << 20) {
                    budget_from_util - scratch_reserve
                } else {
                    free / 2
                };
                min_avail = Some(min_avail.map_or(avail, |cur| cur.min(avail)));
            }
        }
        let available_vram = min_avail.unwrap_or(4 << 30);

        let block_size = self.kv_block_size;
        let kv_dtype = self.kv_dtype;
        let kv_bytes_per_block_per_gpu: usize =
            (self.kv_dims.iter().map(|&d| 2 * block_size * d * kv_dtype.bytes_per_elem()).sum::<usize>()
                + self.n_idx_layers * block_size * self.cfg.indexer_dim)
                .max(256);
        let max_blocks_cap = ((self.cfg.max_context.max(65_536) * 16) / block_size).clamp(4096, 524_288);
        let num_blocks = ((available_vram as usize / same_dev) / kv_bytes_per_block_per_gpu).clamp(64, max_blocks_cap);
        // `TLLM_NC_KV_BLOCKS` (test hook) pins the per-rank block count.
        let num_blocks = std::env::var("TLLM_NC_KV_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(num_blocks, |b| b.clamp(64, max_blocks_cap));

        let mut kv_pools = Vec::with_capacity(self.world);
        let mut dsa_idx_pools = Vec::with_capacity(self.world);
        for gi in 0..self.world {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(self.tp.ctxs[gi].cu_ctx());
            }
            let s = &self.tp.streams[gi];
            kv_pools.push(PagedKvPool::allocate(s, num_blocks, block_size, self.kv_dims.clone(), kv_dtype)?);
            let mut idx_p = Vec::with_capacity(self.n_idx_layers);
            for _ in 0..self.n_idx_layers {
                idx_p.push(s.alloc_zeros::<u8>(num_blocks * block_size * self.cfg.indexer_dim.max(1))?);
            }
            dsa_idx_pools.push(idx_p);
        }
        self.kv_pools = kv_pools;
        self.dsa_idx_pools = dsa_idx_pools;

        tracing::info!(
            "NemoChonk KV pools allocated across {} GPU(s): kv_blocks={} ({} tok capacity, {:?}, vision={}, mtp={})",
            self.world,
            num_blocks,
            num_blocks * block_size,
            kv_dtype,
            self.vision.is_some(),
            self.mtp.is_some(),
        );
        Ok(())
    }

    fn ensure_kv_allocated(&mut self) -> Result<()> {
        if self.kv_pools.is_empty() {
            if let Some(opts) = self.pending_kv_opts.take() {
                self.allocate_kv_pools(&opts)?;
            } else {
                bail!("NemoChonkBackend KV pools have not been allocated");
            }
        }
        Ok(())
    }

    fn ensure_seq_state(&mut self, seq: SeqId) -> Result<()> {
        if self.seq_states.contains_key(&seq) {
            return Ok(());
        }
        let conv_hist = self.cfg.ssm_conv_kernel.saturating_sub(1);
        let n_lin = self.linear_conv_dims.len();
        let mut per_gpu = Vec::with_capacity(self.world);
        for gi in 0..self.world {
            let s = &self.tp.streams[gi];
            let mut conv_states = Vec::with_capacity(n_lin);
            let mut delta_states = Vec::with_capacity(n_lin);
            let mut conv_addrs = Vec::with_capacity(n_lin);
            let mut delta_addrs = Vec::with_capacity(n_lin);
            let mut conv_ptr_devs = Vec::with_capacity(n_lin);
            let mut delta_ptr_devs = Vec::with_capacity(n_lin);
            for sl in 0..n_lin {
                let cs = s.alloc_zeros::<f32>((conv_hist * self.linear_conv_dims[sl]).max(1))?;
                let ds = s.alloc_zeros::<f32>(self.linear_state_elems[sl].max(1))?;
                let c_ptr = dev_addr_f32(s, &cs);
                let d_ptr = dev_addr_f32(s, &ds);
                conv_addrs.push(c_ptr);
                delta_addrs.push(d_ptr);
                conv_ptr_devs.push(s.clone_htod(&[c_ptr])?);
                delta_ptr_devs.push(s.clone_htod(&[d_ptr])?);
                conv_states.push(cs);
                delta_states.push(ds);
            }
            per_gpu.push(GpuSeqLinearState {
                pos: 0,
                conv_states,
                delta_states,
                conv_addrs,
                delta_addrs,
                conv_ptr_devs,
                delta_ptr_devs,
            });
        }
        self.seq_states.insert(seq, per_gpu);
        Ok(())
    }

    fn ensure_block_table(&mut self, seq: SeqId, needed_len: usize, provided: &[u32]) -> Result<Vec<u32>> {
        if !provided.is_empty() {
            return Ok(provided.to_vec());
        }
        let bs = self.kv_pools[0].block_size;
        let max_blks = self.kv_pools[0].num_blocks as u32;
        let needed_blks = needed_len.div_ceil(bs).max(1);
        let entry = self.fallback_tables.entry(seq).or_default();
        while entry.len() < needed_blks {
            let blk = self.next_fallback_block % max_blks.max(1);
            self.next_fallback_block = self.next_fallback_block.wrapping_add(1);
            entry.push(blk);
        }
        Ok(entry.clone())
    }

    fn save_seq_gpu_snapshot(&mut self, seq: SeqId) -> Result<()> {
        let Some(per_gpu) = self.seq_states.get(&seq) else {
            return Ok(());
        };
        let world = self.world;
        let need_alloc = self.saved_gpu_states.get(&seq).is_none_or(|v| v.len() != world);
        if need_alloc {
            let mut snaps = Vec::with_capacity(world);
            for (gi, st) in per_gpu.iter().enumerate() {
                let s = &self.tp.streams[gi];
                let mut c_snap = Vec::with_capacity(st.conv_states.len());
                let mut d_snap = Vec::with_capacity(st.delta_states.len());
                for cs in &st.conv_states {
                    let mut dst = s.alloc_zeros::<f32>(cs.len())?;
                    s.memcpy_dtod(cs, &mut dst)?;
                    c_snap.push(dst);
                }
                for ds in &st.delta_states {
                    let mut dst = s.alloc_zeros::<f32>(ds.len())?;
                    s.memcpy_dtod(ds, &mut dst)?;
                    d_snap.push(dst);
                }
                snaps.push(GpuSavedLinearState { pos: st.pos, conv_states: c_snap, delta_states: d_snap });
            }
            self.saved_gpu_states.insert(seq, snaps);
        } else if let Some(snaps) = self.saved_gpu_states.get_mut(&seq) {
            for (gi, (st, snap)) in per_gpu.iter().zip(snaps.iter_mut()).enumerate() {
                let s = &self.tp.streams[gi];
                snap.pos = st.pos;
                for (src, dst) in st.conv_states.iter().zip(snap.conv_states.iter_mut()) {
                    s.memcpy_dtod(src, dst)?;
                }
                for (src, dst) in st.delta_states.iter().zip(snap.delta_states.iter_mut()) {
                    s.memcpy_dtod(src, dst)?;
                }
            }
        }
        Ok(())
    }

    /// Whether every GPU's persistent decode workspace has the `nc_gdp_verify_snap_f32` kernel.
    fn has_verify_snap_kernel(&self) -> bool {
        !self.ws.is_empty() && self.ws.iter().all(|w| w.fuse.as_ref().is_some_and(|f| f.has_gdp_verify_snap()))
    }

    /// Restore a sequence's GDP `(conv_state, delta_state)` from `ws.verify_snap_*` row `snap_row`
    /// across all GPUs in parallel (ONE `nc_copy_multi_f32` launch per GPU, ~5-10 us, zero sync!).
    fn restore_verify_snap(&mut self, seq: SeqId, snap_row: usize, new_pos: usize) -> Result<()> {
        let Some(mut per_gpu) = self.seq_states.remove(&seq) else {
            return Ok(());
        };
        let n_lin = self.linear_conv_dims.len();
        let conv_hist = self.cfg.ssm_conv_kernel.saturating_sub(1);
        let conv_dims_ref = &self.linear_conv_dims;
        let state_elems_ref = &self.linear_state_elems;
        let ctxs_ref = &self.tp.ctxs;
        let streams_ref = &self.tp.streams;
        let ws_dm = DisjointMut::new(&mut self.ws);
        let st_dm = DisjointMut::new(&mut per_gpu);

        let res = self.tp.parallel_for(|gi| -> Result<()> {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctxs_ref[gi].cu_ctx());
            }
            // SAFETY: each concurrent worker rank `gi` owns its disjoint slot.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let ws = unsafe { ws_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let st = unsafe { st_dm.get(gi) };
            let s_g = &streams_ref[gi];
            st.pos = new_pos;
            if n_lin == 0 {
                return Ok(());
            }
            anyhow::ensure!(
                snap_row < ws.verify_snap_cap,
                "verify snapshot row {snap_row} >= cap {}",
                ws.verify_snap_cap
            );
            if let Some(fz) = ws.fuse.as_ref().filter(|f| f.has_copy_multi()).cloned() {
                let mut dsts = Vec::with_capacity(2 * n_lin);
                let mut srcs = Vec::with_capacity(2 * n_lin);
                let mut lens = Vec::with_capacity(2 * n_lin);
                for sl in 0..n_lin {
                    if conv_hist > 0 {
                        let c_elems = conv_hist * conv_dims_ref[sl];
                        if c_elems > 0 {
                            dsts.push(st.conv_addrs[sl]);
                            srcs.push(dev_addr_f32(s_g, &ws.verify_snap_conv[sl]) + (snap_row * c_elems * 4) as u64);
                            lens.push(c_elems as u32);
                        }
                    }
                    let d_elems = state_elems_ref[sl];
                    if d_elems > 0 {
                        dsts.push(st.delta_addrs[sl]);
                        srcs.push(dev_addr_f32(s_g, &ws.verify_snap_delta[sl]) + (snap_row * d_elems * 4) as u64);
                        lens.push(d_elems as u32);
                    }
                }
                let n_copies = dsts.len();
                if n_copies > 0 {
                    ws.pinned.upload_async(s_g, &dsts, &mut ws.restore_dst_ptrs.slice_mut(0..n_copies))?;
                    ws.pinned.upload_async(s_g, &srcs, &mut ws.restore_src_ptrs.slice_mut(0..n_copies))?;
                    ws.pinned.upload_async(s_g, &lens, &mut ws.restore_lens.slice_mut(0..n_copies))?;
                    fz.launch_copy_multi(
                        s_g,
                        &ws.restore_dst_ptrs,
                        &ws.restore_src_ptrs,
                        &ws.restore_lens,
                        n_copies as u32,
                    )?;
                }
            } else {
                for sl in 0..n_lin {
                    if conv_hist > 0 {
                        let c_elems = conv_hist * conv_dims_ref[sl];
                        if c_elems > 0 {
                            let off = snap_row * c_elems;
                            s_g.memcpy_dtod(
                                &ws.verify_snap_conv[sl].slice(off..off + c_elems),
                                &mut st.conv_states[sl].slice_mut(0..c_elems),
                            )?;
                        }
                    }
                    let d_elems = state_elems_ref[sl];
                    if d_elems > 0 {
                        let off = snap_row * d_elems;
                        s_g.memcpy_dtod(
                            &ws.verify_snap_delta[sl].slice(off..off + d_elems),
                            &mut st.delta_states[sl].slice_mut(0..d_elems),
                        )?;
                    }
                }
            }
            Ok(())
        });
        self.seq_states.insert(seq, per_gpu);
        res.map(|_| ())
    }

    /// Spec verify of `tokens` at `start_pos`: when zero-replay snapshots are available, runs the
    /// rows through the CUDA-graphed `VerifySnap` loop (saving exact per-token GDP states with zero
    /// pre-copy and zero post-reject replay!); otherwise falls back to legacy snapshot + replay.
    fn verify_core(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
        head_mode: HeadMode,
    ) -> Result<VerifyCoreOut> {
        self.ensure_kv_allocated()?;
        self.ensure_seq_state(seq)?;
        let can_snap = start_pos > 0
            && (1..=MAX_WS_TOKENS).contains(&tokens.len())
            && tokens.len() <= moe_gemv_max()
            && nc_mtp_no_replay_enabled()
            && self.batch_rows_model_ok()
            && self.has_verify_snap_kernel();
        if can_snap {
            let it = ForwardItem {
                seq,
                tokens: tokens.to_vec(),
                start_pos,
                block_table: block_table.to_vec(),
                need_logits: true,
                embed_overrides: vec![],
            };
            self.verify_epoch = self.verify_epoch.wrapping_add(1);
            let epoch = self.verify_epoch;
            let row_starts = vec![0u32, tokens.len() as u32];
            let (out, h0, mut ring_rows_all) =
                self.forward_rows_impl(&[it], head_mode, RowsMode::VerifySnap { row_starts })?;
            let ring_rows = ring_rows_all.pop().unwrap_or_default();
            return Ok((out, h0, Some((epoch, 0)), ring_rows));
        }
        if start_pos > 0 && self.verify_graph_ok(tokens.len()) {
            let have_snap = self.saved_gpu_states.get(&seq).is_some_and(|v| v.len() == self.world);
            let ctl = if have_snap {
                SameSeqCtl::Save
            } else {
                self.save_seq_gpu_snapshot(seq)?;
                SameSeqCtl::None
            };
            let (out, h0) = self.forward_same_seq(seq, start_pos, tokens, block_table, head_mode, ctl)?;
            return Ok((out, h0, None, Vec::new()));
        }
        self.save_seq_gpu_snapshot(seq)?;
        let it = ForwardItem {
            seq,
            tokens: tokens.to_vec(),
            start_pos,
            block_table: block_table.to_vec(),
            need_logits: true,
            embed_overrides: vec![],
        };
        let (out, h0) = self.forward_item_core(&it, head_mode)?;
        Ok((out, h0, None, Vec::new()))
    }

    /// Ensure `seq` has an `MtpSeqState` (assigning an exclusive GPU `h_ring` slot when available).
    fn ensure_mtp_seq_state(&mut self, seq: SeqId) -> Option<&mut MtpSeqState> {
        let mtp = self.mtp.as_ref()?;
        if !self.mtp_states.contains_key(&seq) {
            let blocks_per_slot = mtp_blocks_per_slot(mtp.kv_pools[0].num_blocks);
            let mut used = [false; MTP_SEQ_SLOTS];
            for st in self.mtp_states.values() {
                if st.slot < MTP_SEQ_SLOTS && st.exclusive_ring {
                    used[st.slot] = true;
                }
            }
            let (slot, exclusive_ring) = match used.iter().position(|&u| !u) {
                Some(s) => (s, true),
                None => ((seq as usize) % MTP_SEQ_SLOTS, false),
            };
            let b0 = (slot * blocks_per_slot) as u32;
            let btable: Vec<u32> = (b0..b0 + blocks_per_slot as u32).collect();
            self.mtp_states.insert(
                seq,
                MtpSeqState {
                    slot,
                    btable,
                    kv_len: 0,
                    next_pos: 0,
                    exclusive_ring,
                    ring_entries: Vec::new(),
                    ring_cursor: 0,
                },
            );
        }
        self.mtp_states.get_mut(&seq)
    }

    fn record_mtp_ring_rows(&mut self, seq: SeqId, rows: &[(usize, usize)]) {
        if rows.is_empty() {
            return;
        }
        let start_pos = rows[0].0;
        let Some(st) = self.mtp_states.get_mut(&seq) else {
            return;
        };
        st.ring_entries.retain(|(p, _)| *p < start_pos);
        for &(p, rr) in rows {
            st.ring_entries.push((p, rr));
        }
        if st.ring_entries.len() > MTP_GPU_RING_ROWS {
            let drain_n = st.ring_entries.len() - MTP_GPU_RING_ROWS;
            st.ring_entries.drain(0..drain_n);
        }
    }

    fn record_mtp_hiddens(&mut self, seq: SeqId, start_pos: usize, rows: &[Vec<f32>]) {
        if rows.is_empty() {
            return;
        }
        if let Some(st) = self.mtp_states.get_mut(&seq) {
            st.ring_entries.retain(|(p, _)| *p < start_pos);
        }
        let q = self.mtp_hiddens.entry(seq).or_default();
        q.retain(|(p, _)| *p < start_pos);
        for (i, r) in rows.iter().enumerate() {
            q.push((start_pos + i, r.clone()));
        }
        if q.len() > MTP_TAIL_WARMUP {
            let drain_n = q.len() - MTP_TAIL_WARMUP;
            q.drain(0..drain_n);
        }
    }
}

/// `TLLM_NC_FUSED_HC=0` reverts the wide-residual readout / write to the eager
/// `memcpy` + `scale` + `add_assign` chains (the fused kernels are bit-identical to them).
fn fused_hc_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_FUSED_HC").map_or(true, |v| v != "0"))
}

/// Pack a readout's coefficients exactly as [`wide_read_range_gpu`]'s eager chain applies them:
/// stream 0 always (scale skipped -> `1.0` when `|c0 - 1| <= 1e-7`), stream `j >= 1` only when
/// `|read[j]| > 1e-9`.
fn hc_read_coef(read: &[f32], n_streams: usize) -> NcHcRead {
    let mut coef = NcHcRead { mask: 1, c: [0.0; 4] };
    let c0 = read.first().copied().unwrap_or(1.0);
    coef.c[0] = if (c0 - 1.0).abs() > 1e-7 { c0 } else { 1.0 };
    for ci in 1..n_streams.min(4) {
        let w = read.get(ci).copied().unwrap_or(0.0);
        if w.abs() > 1e-9 {
            coef.mask |= 1 << ci;
            coef.c[ci] = w;
        }
    }
    coef
}

/// Pack a write/mix's coefficients exactly as [`wide_write_gpu`]'s eager chain applies them.
fn hc_write_coef(conn: &WideConn, c_cnt: usize) -> NcHcWrite {
    let mut coef = NcHcWrite::default();
    for out_c in 0..c_cnt.min(4) {
        let mut initialized = false;
        for in_c in 0..c_cnt.min(4) {
            let m_val = conn.mix.get(in_c + out_c * c_cnt).copied().unwrap_or(if in_c == out_c { 1.0 } else { 0.0 });
            if m_val.abs() <= 1e-9 {
                continue;
            }
            coef.mask |= 1 << (out_c * 4 + in_c);
            coef.m[out_c][in_c] = if !initialized && (m_val - 1.0).abs() <= 1e-7 { 1.0 } else { m_val };
            initialized = true;
        }
        let w_val = conn.write.get(out_c).copied().unwrap_or(0.0);
        if w_val.abs() > 1e-9 {
            coef.wmask |= 1 << out_c;
            coef.w[out_c] = if (w_val - 1.0).abs() > 1e-7 { w_val } else { 1.0 };
        }
    }
    coef
}

/// Wide-residual readout of all `rows x dim` elements followed by RMSNorm with `norm_w`:
/// `read_out = sum_c read[c] * streams[c]`, `norm_out = rms_norm(read_out) * norm_w`. One fused
/// launch (bit-identical) unless `TLLM_NC_FUSED_HC=0` or more than 4 streams.
#[allow(clippy::too_many_arguments)]
fn wide_read_norm_gpu(
    k: &Kernels,
    s: &Arc<CudaStream>,
    streams: &[CudaSlice<f32>],
    read: &[f32],
    read_out: &mut CudaSlice<f32>,
    tmp: &mut CudaSlice<f32>,
    norm_out: &mut CudaSlice<f32>,
    norm_w: &CudaSlice<f32>,
    eps: f32,
    rows: usize,
    dim: usize,
) -> Result<()> {
    if fused_hc_enabled() && streams.len() <= 4 {
        let coef = hc_read_coef(read, streams.len());
        return k.nc_hc_read_norm(norm_out, read_out, streams, &coef, norm_w, eps, rows as u32, dim as u32);
    }
    wide_read_gpu(k, s, streams, read, read_out, tmp, rows * dim)?;
    k.rms_norm(norm_out, read_out, norm_w, eps, rows as u32, dim as u32)
}

/// GPU-side wide-residual readout over slice `[offset..offset + len]`: `out = sum_{c=0..C} read[c] * streams[c][offset..offset+len]`.
fn wide_read_range_gpu(
    k: &Kernels,
    s: &Arc<CudaStream>,
    streams: &[CudaSlice<f32>],
    read: &[f32],
    out: &mut CudaSlice<f32>,
    tmp: &mut CudaSlice<f32>,
    offset: usize,
    len: usize,
) -> Result<()> {
    let n = len as u32;
    if fused_hc_enabled() && streams.len() <= 4 {
        return k.nc_hc_read(out, streams, &hc_read_coef(read, streams.len()), offset as u32, n);
    }
    let c0 = read.first().copied().unwrap_or(1.0);
    s.memcpy_dtod(&streams[0].slice(offset..offset + len), &mut out.slice_mut(0..len))?;
    if (c0 - 1.0).abs() > 1e-7 {
        k.scale(out, c0, n)?;
    }
    for (ci, st) in streams.iter().enumerate().skip(1) {
        let w = read.get(ci).copied().unwrap_or(0.0);
        if w.abs() <= 1e-9 {
            continue;
        }
        s.memcpy_dtod(&st.slice(offset..offset + len), &mut tmp.slice_mut(0..len))?;
        k.scale(tmp, w, n)?;
        k.add_assign(out, tmp, n)?;
    }
    Ok(())
}

/// GPU-side wide-residual readout: `out = sum_{c=0..C} read[c] * streams[c]`.
fn wide_read_gpu(
    k: &Kernels,
    s: &Arc<CudaStream>,
    streams: &[CudaSlice<f32>],
    read: &[f32],
    out: &mut CudaSlice<f32>,
    tmp: &mut CudaSlice<f32>,
    len: usize,
) -> Result<()> {
    wide_read_range_gpu(k, s, streams, read, out, tmp, 0, len)
}

/// GPU-side wide-residual write + retention mix:
/// `new_streams[out_c] = sum_{in_c} mix[in_c + out_c * C] * streams[in_c] + write[out_c] * branch`.
#[allow(clippy::too_many_arguments)]
fn wide_write_gpu(
    k: &Kernels,
    s: &Arc<CudaStream>,
    streams: &mut [CudaSlice<f32>],
    next_streams: &mut [CudaSlice<f32>],
    branch: &CudaSlice<f32>,
    conn: &WideConn,
    tmp: &mut CudaSlice<f32>,
    len: usize,
) -> Result<()> {
    let c_cnt = streams.len();
    let n = len as u32;
    if fused_hc_enabled() && c_cnt <= 4 {
        // In place: each element reads all input streams before writing any output.
        return k.nc_hc_write(streams, branch, &hc_write_coef(conn, c_cnt), n);
    }
    for out_c in 0..c_cnt {
        let mut initialized = false;
        for in_c in 0..c_cnt {
            let m_val = conn.mix.get(in_c + out_c * c_cnt).copied().unwrap_or(if in_c == out_c { 1.0 } else { 0.0 });
            if m_val.abs() <= 1e-9 {
                continue;
            }
            if !initialized {
                s.memcpy_dtod(&streams[in_c].slice(0..len), &mut next_streams[out_c].slice_mut(0..len))?;
                if (m_val - 1.0).abs() > 1e-7 {
                    k.scale(&mut next_streams[out_c], m_val, n)?;
                }
                initialized = true;
            } else {
                s.memcpy_dtod(&streams[in_c].slice(0..len), &mut tmp.slice_mut(0..len))?;
                k.scale(tmp, m_val, n)?;
                k.add_assign(&mut next_streams[out_c], tmp, n)?;
            }
        }
        if !initialized {
            zero_f32_async(s, &mut next_streams[out_c], len)?;
        }
        let w_val = conn.write.get(out_c).copied().unwrap_or(0.0);
        if w_val.abs() > 1e-9 {
            s.memcpy_dtod(&branch.slice(0..len), &mut tmp.slice_mut(0..len))?;
            if (w_val - 1.0).abs() > 1e-7 {
                k.scale(tmp, w_val, n)?;
            }
            k.add_assign(&mut next_streams[out_c], tmp, n)?;
        }
    }
    for c in 0..c_cnt {
        std::mem::swap(&mut streams[c], &mut next_streams[c]);
    }
    Ok(())
}

/// Compute GDP bounded log-decay `exp(max(a_neg_exp * softplus(alpha + dt_bias), decay_min))`.
#[inline]
pub(crate) fn compute_gdp_decay(a_neg_exp: f32, alpha: f32, dt_bias: f32, decay_min: Option<f32>) -> f32 {
    let x = alpha + dt_bias;
    let sp = if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    };
    let mut log_d = a_neg_exp * sp;
    if let Some(lo) = decay_min {
        if log_d < lo {
            log_d = lo;
        }
    }
    log_d.exp().clamp(0.0, 1.0)
}

/// Exact Mistral Large 5 sigmoid/softmax + load-balancing bias top-k routing (`"logit"` or `"score"` space).
pub(crate) fn route_nc_experts(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    use_sigmoid: bool,
    norm_weights: bool,
    bias_on_logits: bool,
    routed_scale: f32,
) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let b = bias.and_then(|bv| bv.get(i).copied()).unwrap_or(0.0);
            let rank = if use_sigmoid {
                if bias_on_logits {
                    l + b // monotone with sigmoid(l + b), matching `_sigmoid_bias_topk_kernel`!
                } else {
                    1.0 / (1.0 + (-l).exp()) + b
                }
            } else {
                l + b
            };
            (i, rank, l)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    if use_sigmoid {
        let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, l)| (i, 1.0 / (1.0 + (-l).exp()))).collect();
        if norm_weights {
            let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
            for (_, w) in &mut out {
                *w = (*w / sum) * routed_scale;
            }
        } else if (routed_scale - 1.0).abs() > 1e-6 {
            for (_, w) in &mut out {
                *w *= routed_scale;
            }
        }
        out
    } else {
        let mx = scored.iter().map(|x| x.2).fold(f32::NEG_INFINITY, f32::max);
        let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, l)| (i, (l - mx).exp())).collect();
        let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        for (_, w) in &mut out {
            *w = (*w / sum) * routed_scale;
        }
        out
    }
}

/// `TLLM_NC_MOE_ACTIVE=0` reverts the grouped MoE kernels to one grid row per local expert
/// (and the `<= 256` local-expert limit of the grouped path).
fn moe_active_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NC_MOE_ACTIVE").map_or(true, |v| v != "0"))
}

/// Grid rows for the active-list grouped MoE kernels: one per pair (the active count never
/// exceeds it), so every active expert gets its own row. Making rows walk several experts
/// (`TLLM_NC_MOE_ROWS_DIV > 1`) measured 10-30x slower on a 4090 — keep the default of 1.
fn moe_active_rows(n_pairs: u32) -> u32 {
    static DIV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let d = *DIV.get_or_init(|| {
        std::env::var("TLLM_NC_MOE_ROWS_DIV").ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0).unwrap_or(1)
    });
    n_pairs.div_ceil(d).max(1)
}

/// Most local experts routed to the grouped `dp4a` kernels (default 256, the TP8/EP8 shards are
/// 64; a single GPU holding all 512 experts keeps the per-pair sharded kernels, which measured
/// faster there). `TLLM_NC_MOE_GROUPED_MAX` raises it up to 1024 (test hook for the grouped path).
/// Largest token count routed through the per-pair GEMV expert kernels (`TLLM_NC_MOE_GEMV_MAX`,
/// default [`MAX_MOE_MICRO_BATCH`]); larger chunks use the expert-sorted int8 tensor-core tiles.
fn moe_gemv_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TLLM_NC_MOE_GEMV_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(MAX_MOE_MICRO_BATCH)
            .clamp(1, MAX_MOE_MICRO_BATCH)
    })
}

/// Fewest tokens for the grouped (expert-major) GEMV kernels (`TLLM_NC_MOE_GROUPED_MIN`, default
/// 2). A single token has one pair per expert, so grouping buys no weight reuse and the per-pair
/// kernels' wider grid (one 256-thread CTA per output row) streams the few active experts faster
/// (measured: 0.14 vs 0.23 ms per MoE layer on 1 GPU / 512 local experts, 0.12 vs 0.15 at 128).
fn moe_grouped_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_NC_MOE_GROUPED_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

fn moe_grouped_max() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TLLM_NC_MOE_GROUPED_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256)
            .min(Kernels::MOE_ACTIVE_MAX_LOCAL)
    })
}

/// `TLLM_GDP_PAR=0` reverts single-sequence `GDP` prefill to the sequential `gdp_fused_tokens` kernel.
fn gdp_par_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_GDP_PAR").map_or(true, |v| v != "0"))
}

/// Optional per-token GDP snapshot arguments for speculative verification (`nc_gdp_verify_snap_f32`).
struct GdpVerifySnap<'a> {
    fuse: &'a NcFuseK,
    row_starts: &'a CudaSlice<u32>,
    snap_conv: &'a mut CudaSlice<f32>,
    snap_delta: &'a mut CudaSlice<f32>,
    n_seqs: usize,
}

#[allow(clippy::too_many_arguments)]
fn exec_gdp_tokens(
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    ones_hv: &CudaSlice<f32>,
    conv_ptrs_dev: &CudaSlice<u64>,
    delta_ptrs_dev: &CudaSlice<u64>,
    batched_seqs: bool,
    verify_snap: Option<GdpVerifySnap<'_>>,
    fuse: Option<&NcFuseK>,
    nh_sh: usize,
    num_hh: usize,
    head_k: usize,
    head_v: usize,
    wqkv_gate: &NcColProj,
    w_ab: &NcColProj,
    conv_w: Option<&CudaSlice<f32>>,
    conv_b: Option<&CudaSlice<f32>>,
    a_neg_exp_dev: &CudaSlice<f32>,
    dt_bias_dev: &CudaSlice<f32>,
    ssm_norm: Option<&CudaSlice<f32>>,
    wo: &NcWeight,
    normed: &CudaSlice<f32>,
    normed_act: Option<&CudaSlice<u8>>,
    normed_split: bool,
    qkvg_all: &mut CudaSlice<f32>,
    ab_all: &mut CudaSlice<f32>,
    all_v_out: &mut CudaSlice<f32>,
    gdp_scratch: &mut CudaSlice<f32>,
    act_scratch: &mut Option<CudaSlice<u8>>,
    repack: &mut NcRepackScratch,
    o_part: &mut CudaSlice<f32>,
    t_n: usize,
) -> Result<()> {
    let m = t_n as u32;
    let q_dim = nh_sh * head_k;
    let k_dim = num_hh * q_dim;
    let v_dim = num_hh * nh_sh * head_v;
    let gate_dim = nh_sh * head_v;
    let conv_dim = q_dim + k_dim + v_dim;
    let total_qkvg = conv_dim + gate_dim;

    let prof_on = t_n > 1 && dsa_prof_enabled();
    let t_base = std::time::Instant::now();
    let now = || -> Result<f64> {
        if prof_on {
            s.synchronize()?;
        }
        Ok(t_base.elapsed().as_secs_f64() * 1e3)
    };
    let t0 = now()?;
    let norm_src = if normed_split { SplitSrc::Norm } else { SplitSrc::None };
    wqkv_gate.matmul(repack, k, qkvg_all, normed, normed_act, norm_src, act_scratch, m, gdp_scratch)?;
    w_ab.matmul(repack, k, ab_all, normed, normed_act, norm_src, act_scratch, m, gdp_scratch)?;
    let t1 = now()?;

    let fast_geom = nc_gdp_fast_enabled()
        && conv_w.is_some()
        && head_k == 128
        && head_v <= 128
        && (1..=4).contains(&num_hh)
        && cfg.ssm_conv_kernel <= 4;
    if let Some(vs) = verify_snap {
        if fast_geom && vs.fuse.has_gdp_fast() {
            let ab_dim = nh_sh + num_hh * nh_sh;
            let conv_out_elems = t_n * conv_dim;
            let need = conv_out_elems + t_n * ab_dim;
            if gdp_scratch.len() < need {
                *gdp_scratch = s.alloc_zeros::<f32>(need.next_power_of_two())?;
            }
            vs.fuse.launch_gdp_verify_prep(
                s,
                gdp_scratch,
                conv_out_elems,
                qkvg_all,
                ab_all,
                conv_w,
                conv_b,
                a_neg_exp_dev,
                dt_bias_dev,
                conv_ptrs_dev,
                Some(vs.row_starts),
                Some(vs.snap_conv),
                vs.n_seqs as u32,
                nh_sh as u32,
                num_hh as u32,
                head_k as u32,
                head_v as u32,
                cfg.ssm_conv_kernel as u32,
                cfg.ssm_decay_min,
            )?;
            vs.fuse.launch_gdp_scan_tj8_ks16(
                s,
                all_v_out,
                gdp_scratch,
                conv_out_elems,
                delta_ptrs_dev,
                Some(vs.row_starts),
                Some(vs.snap_delta),
                vs.n_seqs as u32,
                nh_sh as u32,
                num_hh as u32,
                head_v as u32,
            )?;
        } else {
            vs.fuse.launch_gdp_verify_snap(
                s,
                all_v_out,
                qkvg_all,
                ab_all,
                conv_w,
                conv_b,
                a_neg_exp_dev,
                dt_bias_dev,
                conv_ptrs_dev,
                delta_ptrs_dev,
                vs.row_starts,
                Some(vs.snap_conv),
                Some(vs.snap_delta),
                vs.n_seqs as u32,
                nh_sh as u32,
                num_hh as u32,
                head_k as u32,
                head_v as u32,
                cfg.ssm_conv_kernel as u32,
                cfg.ssm_decay_min,
            )?;
        }
    } else {
        let chunk_mma_ok = !batched_seqs
            && t_n >= 16
            && nc_gdp_chunk_enabled()
            && head_k == 128
            && head_v == 64
            && num_hh == 3
            && fuse.is_some_and(NcFuseK::has_gdp_chunk_mma);
        let par = !batched_seqs
            && t_n > 1
            && gdp_par_enabled()
            && Kernels::gdp_par_supported(num_hh as u32, head_k as u32, cfg.ssm_conv_kernel as u32);
        if chunk_mma_ok {
            // Slice to <= 2048 tokens per WY+scan pass so Flash's conv_out + f16 WY factors stay
            // 100% resident in RTX 4090's 72 MiB L2 cache and `gdp_scratch` stays half-sized at m=4096!
            const GDP_WY_SLICE: usize = 2048;
            let fz = fuse.unwrap();
            let ab_dim = nh_sh + num_hh * nh_sh;
            let max_sl = t_n.min(GDP_WY_SLICE);
            let need = max_sl * conv_dim + max_sl * ab_dim + NcFuseK::gdp_chunk_mma_elems(max_sl, nh_sh, head_v);
            if gdp_scratch.len() < need {
                *gdp_scratch = s.alloc_zeros::<f32>(need.next_power_of_two())?;
            }
            let mut t0 = 0usize;
            while t0 < t_n {
                let sl = (t_n - t0).min(GDP_WY_SLICE);
                let conv_out_elems = sl * conv_dim;
                let ab_out_elems = sl * ab_dim;
                let sl_u = sl as u32;
                with_device_subslice(s, qkvg_all, t0 * total_qkvg, sl * total_qkvg, |q_sl| {
                    with_device_subslice(s, ab_all, t0 * ab_dim, sl * ab_dim, |ab_sl| {
                        with_device_subslice_mut(s, all_v_out, t0 * gate_dim, sl * gate_dim, |v_sl| {
                            fz.launch_gdp_prep_and_commit(
                                s,
                                gdp_scratch,
                                conv_out_elems,
                                q_sl,
                                ab_sl,
                                conv_w,
                                conv_b,
                                a_neg_exp_dev,
                                dt_bias_dev,
                                conv_ptrs_dev,
                                sl_u,
                                nh_sh as u32,
                                num_hh as u32,
                                head_k as u32,
                                head_v as u32,
                                cfg.ssm_conv_kernel as u32,
                                cfg.ssm_decay_min,
                            )?;
                            fz.launch_gdp_chunk_mma(
                                s,
                                v_sl,
                                gdp_scratch,
                                conv_out_elems,
                                ab_out_elems,
                                delta_ptrs_dev,
                                sl_u,
                                nh_sh as u32,
                                head_v as u32,
                            )
                        })
                    })
                })?;
                t0 += sl;
            }
        } else if par {
            let ab_dim = nh_sh + num_hh * nh_sh;
            let need = t_n * (conv_dim + ab_dim);
            if gdp_scratch.len() < need {
                *gdp_scratch = s.alloc_zeros::<f32>(need.next_power_of_two())?;
            }
            k.gdp_prefill_par(
                all_v_out,
                gdp_scratch,
                qkvg_all,
                ab_all,
                conv_w,
                conv_b,
                a_neg_exp_dev,
                dt_bias_dev,
                conv_ptrs_dev,
                delta_ptrs_dev,
                m,
                nh_sh as u32,
                num_hh as u32,
                head_k as u32,
                head_v as u32,
                cfg.ssm_conv_kernel as u32,
                cfg.ssm_decay_min,
            )?;
        } else if fast_geom && (t_n == 1 || batched_seqs) && fuse.is_some_and(NcFuseK::has_gdp_fast) {
            let fz = fuse.unwrap();
            let ab_dim = nh_sh + num_hh * nh_sh;
            let conv_out_elems = t_n * conv_dim;
            let need = conv_out_elems + t_n * ab_dim;
            if gdp_scratch.len() < need {
                *gdp_scratch = s.alloc_zeros::<f32>(need.next_power_of_two())?;
            }
            fz.launch_gdp_verify_prep(
                s,
                gdp_scratch,
                conv_out_elems,
                qkvg_all,
                ab_all,
                conv_w,
                conv_b,
                a_neg_exp_dev,
                dt_bias_dev,
                conv_ptrs_dev,
                None,
                None,
                m,
                nh_sh as u32,
                num_hh as u32,
                head_k as u32,
                head_v as u32,
                cfg.ssm_conv_kernel as u32,
                cfg.ssm_decay_min,
            )?;
            fz.launch_gdp_scan_tj8_ks16(
                s,
                all_v_out,
                gdp_scratch,
                conv_out_elems,
                delta_ptrs_dev,
                None,
                None,
                m,
                nh_sh as u32,
                num_hh as u32,
                head_v as u32,
            )?;
        } else {
            k.gdp_fused_tokens(
                all_v_out,
                qkvg_all,
                ab_all,
                conv_w,
                conv_b,
                a_neg_exp_dev,
                dt_bias_dev,
                conv_ptrs_dev,
                delta_ptrs_dev,
                m,
                nh_sh as u32,
                num_hh as u32,
                head_k as u32,
                head_v as u32,
                cfg.ssm_conv_kernel as u32,
                cfg.ssm_decay_min,
                batched_seqs,
            )?;
        }
    }

    let t2 = now()?;
    let want_act = uses_act_q8(wo, t_n);
    let v_act = if head_v.is_multiple_of(32) && gdp_fused_norm_enabled() {
        // ONE launch: gate `v *= silu(g)` + grouped RMSNorm(head_v) * ssm_norm (+ ActQ8 for all
        // `1 <= t_n <= MAX_WS_TOKENS` dp4a/W8A8 out-projections) — llama.cpp / FLA `RMSNormGated`.
        let act = if want_act {
            let need = t_n * (gate_dim / 32) * 40;
            if act_scratch.as_ref().is_none_or(|b| b.len() < need) {
                *act_scratch = Some(s.alloc_zeros::<u8>(need)?);
            }
            act_scratch.as_mut()
        } else {
            None
        };
        let got_act = act.is_some();
        k.gdp_gate_norm_quant_q8(
            act,
            all_v_out,
            qkvg_all,
            ssm_norm,
            cfg.eps,
            m,
            nh_sh as u32,
            head_v as u32,
            total_qkvg as u32,
            conv_dim as u32,
        )?;
        if got_act {
            act_scratch.as_ref()
        } else {
            None
        }
    } else {
        // Fused `v_out *= silu(gate)` + grouped `RMSNormGated(group_size = head_v)` with ZERO `alloc_zeros`!
        k.gdp_gate_silu_mul(all_v_out, qkvg_all, m, total_qkvg as u32, conv_dim as u32, gate_dim as u32)?;
        if let Some(nw) = ssm_norm {
            if nw.len() == head_v {
                k.rms_norm_inplace(all_v_out, nw, cfg.eps, (t_n * nh_sh) as u32, head_v as u32)?;
            } else {
                k.rms_norm_inplace(all_v_out, ones_hv, cfg.eps, (t_n * nh_sh) as u32, head_v as u32)?;
                if t_n == 1 {
                    k.mul_assign(all_v_out, nw, gate_dim as u32)?;
                } else {
                    k.mul_rows(all_v_out, nw, m, gate_dim as u32)?;
                }
            }
        } else {
            k.rms_norm_inplace(all_v_out, ones_hv, cfg.eps, (t_n * nh_sh) as u32, head_v as u32)?;
        }
        if want_act {
            quantize_act_rows(k, s, act_scratch, all_v_out, t_n, gate_dim)?
        } else {
            None
        }
    };
    let t3 = now()?;
    let mut wo_act_tmp = None;
    let _ = &mut wo_act_tmp;
    repack.matmul(k, wo, o_part, all_v_out, v_act, SplitSrc::None, &mut wo_act_tmp, m)?;
    if prof_on {
        let t4 = now()?;
        tracing::info!(
            "gdp-prof t_n={t_n} in-proj {:.2} scan {:.2} norm {:.2} out-proj {:.2} ms",
            t1 - t0,
            t2 - t1,
            t3 - t2,
            t4 - t3
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn exec_linear_fallback(
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    seq_state: &mut GpuSeqLinearState,
    linear_slot: usize,
    nh_sh: usize,
    in_proj: &NcWeight,
    conv_w: Option<&CudaSlice<f32>>,
    conv_b: Option<&CudaSlice<f32>>,
    a_neg_exp: &[f32],
    dt_bias: &[f32],
    norm_w: Option<&CudaSlice<f32>>,
    out_proj: &NcWeight,
    x_in: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    repack: &mut NcRepackScratch,
    t_n: usize,
) -> Result<()> {
    let hk = cfg.ssm_state_dim.max(1);
    let hv = (cfg.ssm_inner_dim / cfg.ssm_heads.max(1)).max(1);
    let qk_dim = nh_sh * hk;
    let v_dim = nh_sh * hv;
    let proj_dim = in_proj.n_out();

    let mut proj_all = s.alloc_zeros::<f32>(t_n * proj_dim)?;
    let mut act_tmp = None;
    repack.matmul(k, in_proj, &mut proj_all, x_in, None, SplitSrc::None, &mut act_tmp, t_n as u32)?;
    let proj_host = s.clone_dtoh(&proj_all)?;

    let mut step_out = s.alloc_zeros::<f32>(v_dim)?;
    let mut all_v_out = s.alloc_zeros::<f32>(t_n * v_dim)?;

    for ti in 0..t_n {
        let row = &proj_host[ti * proj_dim..(ti + 1) * proj_dim];
        let mut q_vec = vec![0.0f32; qk_dim];
        let mut k_vec = vec![0.0f32; qk_dim];
        let mut v_vec = vec![0.0f32; v_dim];
        let mut z_vec = vec![1.0f32; v_dim];
        let mut decay_vec = vec![0.95f32; nh_sh];
        let mut beta_vec = vec![0.5f32; nh_sh];

        let mut cursor = 0usize;
        if proj_dim >= 2 * v_dim + 2 * qk_dim {
            z_vec.copy_from_slice(&row[0..v_dim]);
            cursor += v_dim;
        }
        let v_take = v_dim.min(proj_dim.saturating_sub(cursor));
        v_vec[..v_take].copy_from_slice(&row[cursor..cursor + v_take]);
        cursor += v_take;
        let q_take = qk_dim.min(proj_dim.saturating_sub(cursor));
        q_vec[..q_take].copy_from_slice(&row[cursor..cursor + q_take]);
        cursor += q_take;
        let k_take = qk_dim.min(proj_dim.saturating_sub(cursor));
        k_vec[..k_take].copy_from_slice(&row[cursor..cursor + k_take]);
        cursor += k_take;

        for h in 0..nh_sh {
            decay_vec[h] = compute_gdp_decay(
                a_neg_exp.get(h).copied().unwrap_or(-1.0),
                row.get(cursor + h).copied().unwrap_or(0.0),
                dt_bias.get(h).copied().unwrap_or(0.0),
                cfg.ssm_decay_min,
            );
            let raw_b = row.get(cursor + nh_sh + h).copied().unwrap_or(0.0);
            beta_vec[h] = 1.0 / (1.0 + (-raw_b).exp());
        }

        let mut q_dev = s.clone_htod(&q_vec)?;
        let mut k_dev = s.clone_htod(&k_vec)?;
        let mut v_dev = s.clone_htod(&v_vec)?;
        if let Some(cw) = conv_w {
            if cw.len() == v_dim * cfg.ssm_conv_kernel {
                let mut v_conv = s.alloc_zeros::<f32>(v_dim)?;
                k.causal_conv1d_step(
                    &mut v_conv,
                    &mut seq_state.conv_states[linear_slot],
                    &v_dev,
                    cw,
                    conv_b,
                    v_dim as u32,
                    cfg.ssm_conv_kernel as u32,
                    true,
                )?;
                v_dev = v_conv;
            } else {
                k.silu_inplace(&mut q_dev, qk_dim as u32)?;
                k.silu_inplace(&mut k_dev, qk_dim as u32)?;
                k.silu_inplace(&mut v_dev, v_dim as u32)?;
            }
        } else {
            k.silu_inplace(&mut q_dev, qk_dim as u32)?;
            k.silu_inplace(&mut k_dev, qk_dim as u32)?;
            k.silu_inplace(&mut v_dev, v_dim as u32)?;
        }

        let decay_dev = s.clone_htod(&decay_vec)?;
        let beta_dev = s.clone_htod(&beta_vec)?;
        k.gated_delta_step(
            &mut step_out,
            &mut seq_state.delta_states[linear_slot],
            &q_dev,
            &k_dev,
            &v_dev,
            &decay_dev,
            &beta_dev,
            nh_sh as u32,
            hk as u32,
            hv as u32,
        )?;

        if proj_dim >= 2 * v_dim + 2 * qk_dim {
            let mut z_dev = s.clone_htod(&z_vec)?;
            k.silu_inplace(&mut z_dev, v_dim as u32)?;
            k.mul_assign(&mut step_out, &z_dev, v_dim as u32)?;
        }
        if let Some(nw) = norm_w {
            if nw.len() == v_dim {
                k.rms_norm_inplace(&mut step_out, nw, cfg.eps, 1, v_dim as u32)?;
            }
        }
        s.memcpy_dtod(&step_out, &mut all_v_out.slice_mut(ti * v_dim..(ti + 1) * v_dim))?;
    }

    repack.matmul(k, out_proj, out, &all_v_out, None, SplitSrc::None, &mut act_tmp, t_n as u32)
}

/// Max `rows x seq_len` f32 indexer-score scratch per row group of the batched DSA path (64 MiB).
const DSA_SCORE_SCRATCH: usize = 16 << 20;

/// Power-of-two key-capacity bucket of the single-token DSA indexer launch (a CUDA-graph key in
/// the sparse regime: one capture serves every `seq_len` in the bucket).
fn dsa_decode_bucket(seq_len: usize) -> usize {
    seq_len.next_power_of_two().max(64)
}

/// `TLLM_DSA_BATCHED=0` reverts DSA sparse attention to the per-token indexer/top-k/attention loop.
fn dsa_batched_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_DSA_BATCHED").map_or(true, |v| v != "0"))
}

/// `TLLM_DSA_CHECK=1`: compare the batched DSA path against the per-token reference on sample rows.
fn dsa_check_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_DSA_CHECK").is_ok_and(|v| v == "1"))
}

/// `TLLM_DSA_PROF=1`: synchronizing per-stage timings of the batched DSA path (diagnosis only).
fn dsa_prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_DSA_PROF").is_ok_and(|v| v == "1"))
}

/// Row-batched DSA selection state shared across the layers of one forward (`dsa.sharing`).
struct DsaRowsScratch {
    /// `t_n x sparse_topk` selected positions (rows `< n_dense` unused).
    sel: CudaSlice<u32>,
    /// Indexer score scratch for one row group.
    scores: CudaSlice<f32>,
    /// Split-selection partials (`m`, `l`, `acc`) for few-row launches.
    part: CudaSlice<f32>,
    /// `sel` holds this forward's selections.
    ready: bool,
}

#[allow(clippy::too_many_arguments)]
fn exec_dsa_attention_single(
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    kv_pool: &mut PagedKvPool,
    dsa_idx_pools: &mut [CudaSlice<u8>],
    attn_slot: usize,
    nqh_sh: usize,
    nkvh_sh: usize,
    wq: &NcWeight,
    wk: &NcWeight,
    wv: &NcWeight,
    wo: &NcWeight,
    q_norm: Option<&CudaSlice<f32>>,
    k_norm: Option<&CudaSlice<f32>>,
    indexer: Option<&NcIndexer>,
    swa: bool,
    normed: &CudaSlice<f32>,
    normed_act: Option<&CudaSlice<u8>>,
    normed_split: bool,
    q: &mut CudaSlice<f32>,
    kbuf: &mut CudaSlice<f32>,
    vbuf: &mut CudaSlice<f32>,
    attn: &mut CudaSlice<f32>,
    cos_dev: &mut CudaSlice<f32>,
    sin_dev: &mut CudaSlice<f32>,
    slots_dev: &mut CudaSlice<u32>,
    seq_lens_dev: &mut CudaSlice<u32>,
    btable_dev: &mut CudaSlice<u32>,
    idx_k_raw: &mut CudaSlice<f32>,
    idx_k_norm: &mut CudaSlice<f32>,
    idx_q_in: &mut CudaSlice<f32>,
    idx_q_all: &mut CudaSlice<f32>,
    idx_w_dev: &mut CudaSlice<f32>,
    idx_scores: &mut CudaSlice<f32>,
    dsa_sel_bufs: &mut [CudaSlice<u32>],
    dsa_sel_lens: &mut [Option<u32>],
    dsa_rows: &mut DsaRowsScratch,
    q_one: &mut CudaSlice<f32>,
    a_one: &mut CudaSlice<f32>,
    act_scratch: &mut Option<CudaSlice<u8>>,
    repack: &mut NcRepackScratch,
    o_part: &mut CudaSlice<f32>,
    start_pos: usize,
    t_n: usize,
    block_table: &[u32],
) -> Result<()> {
    let m = t_n as u32;
    let hd = cfg.head_dim;
    let q_dim = nqh_sh * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let window = if swa { cfg.sliding_window } else { 0 };
    let norm_src = if normed_split { SplitSrc::Norm } else { SplitSrc::None };

    repack.matmul(k, wq, q, normed, normed_act, norm_src, act_scratch, m)?;
    repack.matmul(k, wk, kbuf, normed, normed_act, norm_src, act_scratch, m)?;
    repack.matmul(k, wv, vbuf, normed, normed_act, norm_src, act_scratch, m)?;

    if let Some(qn) = q_norm {
        k.rms_norm_inplace(q, qn, cfg.eps, (t_n * nqh_sh) as u32, hd as u32)?;
    }
    if let Some(kn) = k_norm {
        k.rms_norm_inplace(kbuf, kn, cfg.eps, (t_n * nkvh_sh) as u32, hd as u32)?;
    }
    if cfg.rope_dim > 0 {
        k.rope_partial(q, &*cos_dev, &*sin_dev, m, nqh_sh as u32, hd as u32, cfg.rope_dim as u32, true)?;
        k.rope_partial(kbuf, &*cos_dev, &*sin_dev, m, nkvh_sh as u32, hd as u32, cfg.rope_dim as u32, true)?;
    }

    kv_pool.write_layer(k, attn_slot, kbuf, vbuf, &*slots_dev, m)?;

    let seq_len = start_pos + t_n;
    let use_sparse = cfg.sparse_topk > 0 && seq_len > cfg.sparse_topk && (t_n <= 16 || start_pos >= cfg.sparse_topk);
    let topk = cfg.sparse_topk;
    // `TLLM_DSA_BATCHED`: all sparse rows of the chunk in O(1) launches (rows `< n_dense` see
    // `<= sparse_topk` keys and take dense causal attention in one `paged_attn_prefill`).
    let rows_path = use_sparse
        && dsa_batched_enabled()
        && Kernels::dsa_rows_supported(
            cfg.indexer_heads.max(1) as u32,
            cfg.indexer_dim as u32,
            nqh_sh as u32,
            nkvh_sh as u32,
            hd as u32,
        );
    let n_dense = topk.saturating_sub(start_pos).min(t_n);

    if let Some(idx) = indexer {
        let idx_dim = cfg.indexer_dim;
        let idx_heads = cfg.indexer_heads.max(1);
        repack.matmul(k, &idx.wk, idx_k_raw, normed, normed_act, norm_src, act_scratch, m)?;
        k.layer_norm(idx_k_norm, idx_k_raw, &idx.k_norm_w, idx.k_norm_b.as_ref(), cfg.ln_eps, m, idx_dim as u32)?;
        k.dsa_index_write_fp8(&mut dsa_idx_pools[idx.idx_slot], idx_k_norm, slots_dev, m, idx_dim as u32)?;

        for slot_l in dsa_sel_lens.iter_mut().take(t_n) {
            *slot_l = None;
        }
        dsa_rows.ready = false;
        if use_sparse {
            k.layer_norm(idx_q_in, normed, &idx.q_norm_w, idx.q_norm_b.as_ref(), cfg.ln_eps, m, cfg.hidden as u32)?;
            let q_in_act = if uses_act_q8(&idx.wq_b, t_n) {
                quantize_act_rows(k, s, act_scratch, idx_q_in, t_n, cfg.hidden)?
            } else {
                None
            };
            let mut q_tmp = None;
            repack.matmul(k, &idx.wq_b, idx_q_all, idx_q_in, q_in_act, SplitSrc::None, &mut q_tmp, m)?;
            repack.matmul(k, &idx.proj, idx_w_dev, normed, normed_act, norm_src, act_scratch, m)?;
            let w_scale = ((idx_dim as f32).sqrt() * (idx_heads as f32).sqrt()).recip();

            if rows_path {
                let prof_on = dsa_prof_enabled();
                let mut t_score = 0.0f64;
                let mut t_topk = 0.0f64;
                let t_base = std::time::Instant::now();
                let now = || -> Result<f64> {
                    if prof_on {
                        s.synchronize()?;
                    }
                    Ok(t_base.elapsed().as_secs_f64() * 1e3)
                };
                let mut last = now()?;
                if dsa_rows.sel.len() < t_n * topk {
                    dsa_rows.sel = s.alloc_zeros::<u32>((t_n * topk).next_power_of_two())?;
                }
                // Single-token decode: the graph-replayable form (key count read from `seq_lens_dev`
                // on device, grid sized for the power-of-two bucket `dsa_decode_bucket`) — same
                // math as the row kernel with `len_base = seq_len`.
                if t_n == 1 && n_dense == 0 {
                    let cap = dsa_decode_bucket(seq_len);
                    if dsa_rows.scores.len() < cap {
                        dsa_rows.scores = s.alloc_zeros::<f32>(cap)?;
                    }
                    k.nc_dsa_score_row_dev_fp8(
                        &mut dsa_rows.scores,
                        idx_q_all,
                        idx_w_dev,
                        &dsa_idx_pools[idx.idx_slot],
                        btable_dev,
                        seq_lens_dev,
                        cap as u32,
                        kv_pool.block_size as u32,
                        idx_heads as u32,
                        idx_dim as u32,
                        w_scale,
                    )?;
                    k.dsa_topk_select_rows(
                        &mut dsa_rows.sel,
                        &dsa_rows.scores,
                        1,
                        cap as u32,
                        0,
                        topk as u32,
                        topk as u32,
                        0,
                        Some(&*seq_lens_dev),
                    )?;
                }
                // Row groups bound the `rows x seq_len` score scratch to `DSA_SCORE_SCRATCH` floats.
                let mut g0 = if t_n == 1 && n_dense == 0 { t_n } else { n_dense };
                while g0 < t_n {
                    let mut g = t_n - g0;
                    while g > 1 && g * (start_pos + g0 + g) > DSA_SCORE_SCRATCH {
                        g = g.div_ceil(2);
                    }
                    let s_stride = start_pos + g0 + g;
                    let s_need = g * s_stride;
                    if dsa_rows.scores.len() < s_need {
                        let grow = s_need.max(dsa_rows.scores.len().saturating_add(dsa_rows.scores.len() / 2));
                        dsa_rows.scores = s.alloc_zeros::<f32>(grow)?;
                    }
                    let len_base = (start_pos + g0 + 1) as u32;
                    k.dsa_index_score_rows_fp8(
                        &mut dsa_rows.scores,
                        idx_q_all,
                        idx_w_dev,
                        &dsa_idx_pools[idx.idx_slot],
                        btable_dev,
                        g as u32,
                        s_stride as u32,
                        len_base,
                        g0 as u32,
                        kv_pool.block_size as u32,
                        idx_heads as u32,
                        idx_dim as u32,
                        w_scale,
                    )?;
                    let t1 = now()?;
                    t_score += t1 - last;
                    last = t1;
                    k.dsa_topk_select_rows(
                        &mut dsa_rows.sel,
                        &dsa_rows.scores,
                        g as u32,
                        s_stride as u32,
                        len_base,
                        topk as u32,
                        topk as u32,
                        g0 as u32,
                        None,
                    )?;
                    let t1 = now()?;
                    t_topk += t1 - last;
                    last = t1;
                    g0 += g;
                }
                if prof_on {
                    tracing::info!(
                        "dsa-prof start_pos={start_pos} t_n={t_n} score {t_score:.2} ms topk {t_topk:.2} ms"
                    );
                }
                dsa_rows.ready = true;
            } else if t_n == 1 {
                if seq_len > idx_scores.len() {
                    *idx_scores = s.alloc_zeros::<f32>(seq_len.next_power_of_two())?;
                }
                let topk = cfg.sparse_topk.min(seq_len);
                k.dsa_index_multihead_score_fp8(
                    idx_scores,
                    idx_q_all,
                    idx_w_dev,
                    &dsa_idx_pools[idx.idx_slot],
                    btable_dev,
                    seq_len as u32,
                    kv_pool.block_size as u32,
                    idx_heads as u32,
                    idx_dim as u32,
                    w_scale,
                    0,
                )?;
                k.dsa_topk_select(&mut dsa_sel_bufs[0], idx_scores, seq_len as u32, topk as u32)?;
                dsa_sel_lens[0] = Some(topk as u32);
            } else {
                if seq_len > idx_scores.len() {
                    *idx_scores = s.alloc_zeros::<f32>(seq_len.next_power_of_two())?;
                }
                for ti in 0..t_n {
                    let q_seq_len = start_pos + ti + 1;
                    if q_seq_len <= cfg.sparse_topk {
                        dsa_sel_lens[ti] = None;
                        continue;
                    }
                    let topk = cfg.sparse_topk.min(q_seq_len);
                    k.dsa_index_multihead_score_fp8_row(
                        idx_scores,
                        idx_q_all,
                        idx_w_dev,
                        &dsa_idx_pools[idx.idx_slot],
                        btable_dev,
                        q_seq_len as u32,
                        kv_pool.block_size as u32,
                        idx_heads as u32,
                        idx_dim as u32,
                        w_scale,
                        0,
                        ti as u32,
                    )?;
                    k.dsa_topk_select(&mut dsa_sel_bufs[ti], idx_scores, q_seq_len as u32, topk as u32)?;
                    dsa_sel_lens[ti] = Some(topk as u32);
                }
            }
        }
    }

    if rows_path && dsa_rows.ready {
        if n_dense > 0 {
            k.paged_attn_prefill(
                attn,
                q,
                &kv_pool.k_pools[attn_slot],
                &kv_pool.v_pools[attn_slot],
                btable_dev,
                start_pos as u32,
                n_dense as u32,
                kv_pool.block_size as u32,
                nqh_sh as u32,
                nkvh_sh as u32,
                hd as u32,
                scale,
                window,
                0.0,
                kv_pool.dtype.code(),
            )?;
        }
        let n_sp = t_n - n_dense;
        if dsa_prof_enabled() {
            s.synchronize()?;
        }
        let attn_t0 = std::time::Instant::now();
        // Few rows (decode / spec-verify): split each row's selection flash-decoding style.
        let n_splits = if n_sp >= 128 { 1 } else { (512 / n_sp).clamp(1, 128) };
        let part_need = if n_splits > 1 { n_sp * n_splits * nqh_sh * (hd + 2) } else { 0 };
        if dsa_rows.part.len() < part_need {
            dsa_rows.part = s.alloc_zeros::<f32>(part_need.next_power_of_two())?;
        }
        k.paged_attn_dsa_sparse_rows(
            attn,
            &mut dsa_rows.part,
            q,
            &kv_pool.k_pools[attn_slot],
            &kv_pool.v_pools[attn_slot],
            btable_dev,
            &dsa_rows.sel,
            topk as u32,
            topk as u32,
            n_sp as u32,
            n_dense as u32,
            n_splits as u32,
            kv_pool.block_size as u32,
            nqh_sh as u32,
            nkvh_sh as u32,
            hd as u32,
            scale,
            0.0,
            kv_pool.dtype.code(),
            0,
            None,
        )?;
        if dsa_prof_enabled() {
            s.synchronize()?;
            tracing::info!(
                "dsa-prof sparse-attn rows={n_sp} splits={n_splits} {:.2} ms",
                attn_t0.elapsed().as_secs_f64() * 1e3
            );
        }
        if let (true, Some(idx)) = (dsa_check_enabled(), indexer) {
            // `TLLM_DSA_CHECK=1` (diagnosis): re-run the per-token reference on sample rows.
            let idx_heads = cfg.indexer_heads.max(1);
            let idx_dim = cfg.indexer_dim;
            let w_scale = ((idx_dim as f32).sqrt() * (idx_heads as f32).sqrt()).recip();
            let sel_host = s.clone_dtoh(&dsa_rows.sel.slice(0..t_n * topk))?;
            let attn_host = s.clone_dtoh(&attn.slice(0..t_n * q_dim))?;
            if seq_len > idx_scores.len() {
                *idx_scores = s.alloc_zeros::<f32>(seq_len.next_power_of_two())?;
            }
            let mut samples = vec![n_dense, (n_dense + t_n) / 2, t_n - 1];
            samples.dedup();
            for ti in samples {
                let q_seq_len = start_pos + ti + 1;
                k.dsa_index_multihead_score_fp8_row(
                    idx_scores,
                    idx_q_all,
                    idx_w_dev,
                    &dsa_idx_pools[idx.idx_slot],
                    btable_dev,
                    q_seq_len as u32,
                    kv_pool.block_size as u32,
                    idx_heads as u32,
                    idx_dim as u32,
                    w_scale,
                    0,
                    ti as u32,
                )?;
                k.dsa_topk_select(&mut dsa_sel_bufs[0], idx_scores, q_seq_len as u32, topk as u32)?;
                s.memcpy_dtod(&q.slice(ti * q_dim..(ti + 1) * q_dim), q_one)?;
                k.paged_attn_dsa_sparse(
                    a_one,
                    q_one,
                    &kv_pool.k_pools[attn_slot],
                    &kv_pool.v_pools[attn_slot],
                    btable_dev,
                    &dsa_sel_bufs[0],
                    topk as u32,
                    kv_pool.block_size as u32,
                    nqh_sh as u32,
                    nkvh_sh as u32,
                    hd as u32,
                    scale,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
                let old_sel = s.clone_dtoh(&dsa_sel_bufs[0].slice(0..topk))?;
                // Host exact top-k of the reference scores (ties -> lowest index), sorted ascending.
                let ref_scores = s.clone_dtoh(&idx_scores.slice(0..q_seq_len))?;
                let mut order: Vec<u32> = (0..q_seq_len as u32).collect();
                order.sort_by(|&a, &b| {
                    ref_scores[b as usize].total_cmp(&ref_scores[a as usize]).then_with(|| a.cmp(&b))
                });
                order.truncate(topk);
                order.sort_unstable();
                let host_mismatch = order.iter().zip(&old_sel).filter(|(a, b)| a != b).count();
                let old_attn = s.clone_dtoh(&a_one.slice(0..q_dim))?;
                let new_sel = &sel_host[ti * topk..(ti + 1) * topk];
                let old_set: std::collections::HashSet<u32> = old_sel.iter().copied().collect();
                let sel_diff = new_sel.iter().filter(|x| !old_set.contains(x)).count();
                let new_attn = &attn_host[ti * q_dim..(ti + 1) * q_dim];
                let max_abs = new_attn.iter().zip(&old_attn).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let max_ref = old_attn.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                tracing::info!(
                    "dsa-check start_pos={start_pos} row={ti} sel_diff={sel_diff}/{topk} topk-vs-host={host_mismatch} attn max_abs={max_abs:.3e} (max |ref| {max_ref:.3e})"
                );
            }
        }
        let attn_act =
            if uses_act_q8(wo, t_n) { quantize_act_rows(k, s, act_scratch, attn, t_n, q_dim)? } else { None };
        let mut wo_tmp = None;
        return repack.matmul(k, wo, o_part, attn, attn_act, SplitSrc::None, &mut wo_tmp, m);
    }

    if use_sparse {
        if t_n == 1 {
            if let Some(n_sel) = dsa_sel_lens[0] {
                k.paged_attn_dsa_sparse(
                    attn,
                    q,
                    &kv_pool.k_pools[attn_slot],
                    &kv_pool.v_pools[attn_slot],
                    btable_dev,
                    &dsa_sel_bufs[0],
                    n_sel,
                    kv_pool.block_size as u32,
                    nqh_sh as u32,
                    nkvh_sh as u32,
                    hd as u32,
                    scale,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
                let attn_act =
                    if wo.uses_dp4a() { quantize_act_rows(k, s, act_scratch, attn, 1, q_dim)? } else { None };
                let mut wo_tmp = None;
                return repack.matmul(k, wo, o_part, attn, attn_act, SplitSrc::None, &mut wo_tmp, 1);
            }
        } else {
            for ti in 0..t_n {
                s.memcpy_dtod(&q.slice(ti * q_dim..(ti + 1) * q_dim), q_one)?;
                if let Some(n_sel) = dsa_sel_lens[ti] {
                    k.paged_attn_dsa_sparse(
                        a_one,
                        q_one,
                        &kv_pool.k_pools[attn_slot],
                        &kv_pool.v_pools[attn_slot],
                        btable_dev,
                        &dsa_sel_bufs[ti],
                        n_sel,
                        kv_pool.block_size as u32,
                        nqh_sh as u32,
                        nkvh_sh as u32,
                        hd as u32,
                        scale,
                        0.0,
                        kv_pool.dtype.code(),
                    )?;
                } else {
                    k.paged_attn_prefill(
                        a_one,
                        q_one,
                        &kv_pool.k_pools[attn_slot],
                        &kv_pool.v_pools[attn_slot],
                        btable_dev,
                        (start_pos + ti) as u32,
                        1,
                        kv_pool.block_size as u32,
                        nqh_sh as u32,
                        nkvh_sh as u32,
                        hd as u32,
                        scale,
                        window,
                        0.0,
                        kv_pool.dtype.code(),
                    )?;
                }
                s.memcpy_dtod(a_one, &mut attn.slice_mut(ti * q_dim..(ti + 1) * q_dim))?;
            }
            let attn_act =
                if uses_act_q8(wo, t_n) { quantize_act_rows(k, s, act_scratch, attn, t_n, q_dim)? } else { None };
            let mut wo_tmp = None;
            return repack.matmul(k, wo, o_part, attn, attn_act, SplitSrc::None, &mut wo_tmp, m);
        }
    }

    if t_n == 1 {
        k.paged_attn_decode(
            attn,
            q,
            &kv_pool.k_pools[attn_slot],
            &kv_pool.v_pools[attn_slot],
            &*btable_dev,
            &*seq_lens_dev,
            1,
            block_table.len().max(1) as u32,
            kv_pool.block_size as u32,
            nqh_sh as u32,
            nkvh_sh as u32,
            hd as u32,
            scale,
            window,
            0.0,
            kv_pool.dtype.code(),
        )?;
    } else {
        k.paged_attn_prefill(
            attn,
            q,
            &kv_pool.k_pools[attn_slot],
            &kv_pool.v_pools[attn_slot],
            btable_dev,
            start_pos as u32,
            m,
            kv_pool.block_size as u32,
            nqh_sh as u32,
            nkvh_sh as u32,
            hd as u32,
            scale,
            window,
            0.0,
            kv_pool.dtype.code(),
        )?;
    }
    let attn_act = if uses_act_q8(wo, t_n) { quantize_act_rows(k, s, act_scratch, attn, t_n, q_dim)? } else { None };
    let mut wo_tmp = None;
    repack.matmul(k, wo, o_part, attn, attn_act, SplitSrc::None, &mut wo_tmp, m)
}

#[allow(clippy::too_many_arguments)]
fn exec_dsa_attention_batched(
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    kv_pool: &mut PagedKvPool,
    dsa_idx_pools: &mut [CudaSlice<u8>],
    attn_slot: usize,
    nqh_sh: usize,
    nkvh_sh: usize,
    wq: &NcWeight,
    wk: &NcWeight,
    wv: &NcWeight,
    wo: &NcWeight,
    q_norm: Option<&CudaSlice<f32>>,
    k_norm: Option<&CudaSlice<f32>>,
    indexer: Option<&NcIndexer>,
    swa: bool,
    normed: &CudaSlice<f32>,
    normed_act: Option<&CudaSlice<u8>>,
    normed_split: bool,
    q: &mut CudaSlice<f32>,
    kbuf: &mut CudaSlice<f32>,
    vbuf: &mut CudaSlice<f32>,
    attn: &mut CudaSlice<f32>,
    cos_dev: &mut CudaSlice<f32>,
    sin_dev: &mut CudaSlice<f32>,
    slots_dev: &mut CudaSlice<u32>,
    seq_lens_dev: &mut CudaSlice<u32>,
    btable_dev: &mut CudaSlice<u32>,
    idx_k_raw: &mut CudaSlice<f32>,
    idx_k_norm: &mut CudaSlice<f32>,
    idx_q_in: &mut CudaSlice<f32>,
    idx_q_all: &mut CudaSlice<f32>,
    idx_w_dev: &mut CudaSlice<f32>,
    idx_scores: &mut CudaSlice<f32>,
    dsa_sel_bufs: &mut [CudaSlice<u32>],
    dsa_sel_lens: &mut [Option<u32>],
    dsa_rows: &mut DsaRowsScratch,
    q_one: &mut CudaSlice<f32>,
    a_one: &mut CudaSlice<f32>,
    act_scratch: &mut Option<CudaSlice<u8>>,
    repack: &mut NcRepackScratch,
    pinned: &mut PinnedHostArena,
    o_part: &mut CudaSlice<f32>,
    positions: &[usize],
    block_tables: &[Vec<u32>],
    flat_bt: &[u32],
    max_blks: usize,
) -> Result<()> {
    let b_n = positions.len();
    let m = b_n as u32;
    let hd = cfg.head_dim;
    let q_dim = nqh_sh * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let window = if swa { cfg.sliding_window } else { 0 };
    let norm_src = if normed_split { SplitSrc::Norm } else { SplitSrc::None };

    // Batched `m = B` Q/K/V GEMMs read weights ONCE across all B users, reusing pre-quantized `normed_act`!
    repack.matmul(k, wq, q, normed, normed_act, norm_src, act_scratch, m)?;
    repack.matmul(k, wk, kbuf, normed, normed_act, norm_src, act_scratch, m)?;
    repack.matmul(k, wv, vbuf, normed, normed_act, norm_src, act_scratch, m)?;

    if let Some(qn) = q_norm {
        k.rms_norm_inplace(q, qn, cfg.eps, (b_n * nqh_sh) as u32, hd as u32)?;
    }
    if let Some(kn) = k_norm {
        k.rms_norm_inplace(kbuf, kn, cfg.eps, (b_n * nkvh_sh) as u32, hd as u32)?;
    }
    if cfg.rope_dim > 0 {
        k.rope_partial(q, &*cos_dev, &*sin_dev, m, nqh_sh as u32, hd as u32, cfg.rope_dim as u32, true)?;
        k.rope_partial(kbuf, &*cos_dev, &*sin_dev, m, nkvh_sh as u32, hd as u32, cfg.rope_dim as u32, true)?;
    }

    kv_pool.write_layer(k, attn_slot, kbuf, vbuf, &*slots_dev, m)?;

    let topk = cfg.sparse_topk;
    // `TLLM_DSA_BATCHED`: all B sequences' indexer / top-k / sparse attention in 3 launches using
    // the flat per-sequence block tables (`btable_dev`, stride `max_blks`) and `seq_lens_dev`;
    // rows with `<= sparse_topk` keys select all of them (= dense attention).
    let rows_ok = topk > 0
        && window == 0
        && dsa_batched_enabled()
        && Kernels::dsa_rows_supported(
            cfg.indexer_heads.max(1) as u32,
            cfg.indexer_dim as u32,
            nqh_sh as u32,
            nkvh_sh as u32,
            hd as u32,
        );

    if let Some(idx) = indexer {
        let idx_dim = cfg.indexer_dim;
        let idx_heads = cfg.indexer_heads.max(1);
        repack.matmul(k, &idx.wk, idx_k_raw, normed, normed_act, norm_src, act_scratch, m)?;
        k.layer_norm(idx_k_norm, idx_k_raw, &idx.k_norm_w, idx.k_norm_b.as_ref(), cfg.ln_eps, m, idx_dim as u32)?;
        k.dsa_index_write_fp8(&mut dsa_idx_pools[idx.idx_slot], idx_k_norm, &*slots_dev, m, idx_dim as u32)?;

        let max_sparse_len = if cfg.sparse_topk > 0 {
            positions.iter().map(|&p| p + 1).filter(|&l| l > cfg.sparse_topk).max().unwrap_or(0)
        } else {
            0
        };
        if max_sparse_len > 0 {
            k.layer_norm(idx_q_in, normed, &idx.q_norm_w, idx.q_norm_b.as_ref(), cfg.ln_eps, m, cfg.hidden as u32)?;
            let q_in_act = if uses_act_q8(&idx.wq_b, b_n) {
                quantize_act_rows(k, s, act_scratch, idx_q_in, b_n, cfg.hidden)?
            } else {
                None
            };
            let mut q_tmp = None;
            repack.matmul(k, &idx.wq_b, idx_q_all, idx_q_in, q_in_act, SplitSrc::None, &mut q_tmp, m)?;
            repack.matmul(k, &idx.proj, idx_w_dev, normed, normed_act, norm_src, act_scratch, m)?;
            let w_scale = ((idx_dim as f32).sqrt() * (idx_heads as f32).sqrt()).recip();
            dsa_rows.ready = false;
            if rows_ok {
                let score_cap = dsa_decode_bucket(max_sparse_len);
                if dsa_rows.scores.len() < b_n * score_cap {
                    dsa_rows.scores = s.alloc_zeros::<f32>(b_n * score_cap)?;
                }
                if dsa_rows.sel.len() < b_n * topk {
                    dsa_rows.sel = s.alloc_zeros::<u32>((b_n * topk).next_power_of_two())?;
                }
                k.dsa_index_score_seqs_fp8(
                    &mut dsa_rows.scores,
                    idx_q_all,
                    idx_w_dev,
                    &dsa_idx_pools[idx.idx_slot],
                    btable_dev,
                    seq_lens_dev,
                    m,
                    score_cap as u32,
                    max_blks as u32,
                    score_cap as u32,
                    topk as u32,
                    kv_pool.block_size as u32,
                    idx_heads as u32,
                    idx_dim as u32,
                    w_scale,
                )?;
                k.dsa_topk_select_rows(
                    &mut dsa_rows.sel,
                    &dsa_rows.scores,
                    m,
                    score_cap as u32,
                    0,
                    topk as u32,
                    topk as u32,
                    0,
                    Some(&*seq_lens_dev),
                )?;
                for sel in dsa_sel_lens.iter_mut().take(b_n) {
                    *sel = None;
                }
                dsa_rows.ready = true;
            }
            if !rows_ok && max_sparse_len > idx_scores.len() {
                *idx_scores = s.alloc_zeros::<f32>(max_sparse_len.next_power_of_two())?;
            }

            // Set when the per-row fallback below overwrites `btable_dev` with one sequence's table.
            let mut bt_clobbered = false;
            for bi in 0..b_n {
                if dsa_rows.ready {
                    break;
                }
                let seq_len = positions[bi] + 1;
                if seq_len <= cfg.sparse_topk {
                    dsa_sel_lens[bi] = None;
                    continue;
                }
                if block_tables[bi].len() > btable_dev.len() {
                    *btable_dev = s.alloc_zeros::<u32>(block_tables[bi].len().next_power_of_two())?;
                }
                pinned.upload_async(s, &block_tables[bi], &mut btable_dev.slice_mut(0..block_tables[bi].len()))?;
                bt_clobbered = true;
                let topk = cfg.sparse_topk.min(seq_len);
                k.dsa_index_multihead_score_fp8_row(
                    idx_scores,
                    idx_q_all,
                    idx_w_dev,
                    &dsa_idx_pools[idx.idx_slot],
                    btable_dev,
                    seq_len as u32,
                    kv_pool.block_size as u32,
                    idx_heads as u32,
                    idx_dim as u32,
                    w_scale,
                    0,
                    bi as u32,
                )?;
                k.dsa_topk_select(&mut dsa_sel_bufs[bi], idx_scores, seq_len as u32, topk as u32)?;
                dsa_sel_lens[bi] = Some(topk as u32);
            }
            // Restore `flat_bt` only if the per-row fallback overwrote `btable_dev`. The batched
            // `rows_ok` path never touches it, and it is the path CUDA graphs capture: an upload
            // here would bake a pinned staging-ring HOST address into the graph, and every replay
            // would copy whatever that ring slot holds by then into the block table (garbage
            // block ids -> CUDA_ERROR_ILLEGAL_ADDRESS in sparse same-seq verify on Nano).
            if bt_clobbered && flat_bt.len() <= btable_dev.len() {
                pinned.upload_async(s, flat_bt, &mut btable_dev.slice_mut(0..flat_bt.len()))?;
            }
        } else {
            for sel in dsa_sel_lens.iter_mut().take(b_n) {
                *sel = None;
            }
            dsa_rows.ready = false;
        }
    }

    if rows_ok && dsa_rows.ready {
        let n_splits = if b_n >= 128 { 1 } else { (512 / b_n).clamp(1, 128) };
        let part_need = if n_splits > 1 { b_n * n_splits * nqh_sh * (hd + 2) } else { 0 };
        if dsa_rows.part.len() < part_need {
            dsa_rows.part = s.alloc_zeros::<f32>(part_need.next_power_of_two())?;
        }
        k.paged_attn_dsa_sparse_rows(
            attn,
            &mut dsa_rows.part,
            q,
            &kv_pool.k_pools[attn_slot],
            &kv_pool.v_pools[attn_slot],
            btable_dev,
            &dsa_rows.sel,
            topk as u32,
            topk as u32,
            m,
            0,
            n_splits as u32,
            kv_pool.block_size as u32,
            nqh_sh as u32,
            nkvh_sh as u32,
            hd as u32,
            scale,
            0.0,
            kv_pool.dtype.code(),
            max_blks as u32,
            Some(&*seq_lens_dev),
        )?;
        let attn_act =
            if uses_act_q8(wo, b_n) { quantize_act_rows(k, s, act_scratch, attn, b_n, q_dim)? } else { None };
        let mut wo_tmp = None;
        return repack.matmul(k, wo, o_part, attn, attn_act, SplitSrc::None, &mut wo_tmp, m);
    }

    let any_using_sparse = dsa_sel_lens.iter().take(b_n).any(|x| x.is_some());
    if !any_using_sparse {
        // Fast batched `paged_attn_decode` across all B sequences in ONE kernel launch (`btable_dev` & `seq_lens_dev` already on GPU)!
        k.paged_attn_decode(
            attn,
            q,
            &kv_pool.k_pools[attn_slot],
            &kv_pool.v_pools[attn_slot],
            &*btable_dev,
            &*seq_lens_dev,
            m,
            max_blks as u32,
            kv_pool.block_size as u32,
            nqh_sh as u32,
            nkvh_sh as u32,
            hd as u32,
            scale,
            window,
            0.0,
            kv_pool.dtype.code(),
        )?;
    } else {
        for bi in 0..b_n {
            s.memcpy_dtod(&q.slice(bi * q_dim..(bi + 1) * q_dim), q_one)?;
            if block_tables[bi].len() > btable_dev.len() {
                *btable_dev = s.alloc_zeros::<u32>(block_tables[bi].len().next_power_of_two())?;
            }
            pinned.upload_async(s, &block_tables[bi], &mut btable_dev.slice_mut(0..block_tables[bi].len()))?;
            if let Some(n_sel) = dsa_sel_lens[bi] {
                k.paged_attn_dsa_sparse(
                    a_one,
                    q_one,
                    &kv_pool.k_pools[attn_slot],
                    &kv_pool.v_pools[attn_slot],
                    btable_dev,
                    &dsa_sel_bufs[bi],
                    n_sel,
                    kv_pool.block_size as u32,
                    nqh_sh as u32,
                    nkvh_sh as u32,
                    hd as u32,
                    scale,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
            } else {
                k.paged_attn_prefill(
                    a_one,
                    q_one,
                    &kv_pool.k_pools[attn_slot],
                    &kv_pool.v_pools[attn_slot],
                    btable_dev,
                    positions[bi] as u32,
                    1,
                    kv_pool.block_size as u32,
                    nqh_sh as u32,
                    nkvh_sh as u32,
                    hd as u32,
                    scale,
                    window,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
            }
            s.memcpy_dtod(a_one, &mut attn.slice_mut(bi * q_dim..(bi + 1) * q_dim))?;
        }
        if any_using_sparse && flat_bt.len() <= btable_dev.len() {
            pinned.upload_async(s, flat_bt, &mut btable_dev.slice_mut(0..flat_bt.len()))?;
        }
    }

    let attn_act = if uses_act_q8(wo, b_n) { quantize_act_rows(k, s, act_scratch, attn, b_n, q_dim)? } else { None };
    let mut wo_tmp = None;
    repack.matmul(k, wo, o_part, attn, attn_act, SplitSrc::None, &mut wo_tmp, m)
}

#[allow(clippy::too_many_arguments)]
fn run_unified_i8_moe_tile(
    k: &Kernels,
    s: &Arc<CudaStream>,
    i8m: &crate::w4_marlin::I8MoeKernels,
    um: &UnifiedMoeLayer,
    n_experts: usize,
    i8_perm: &mut CudaSlice<u32>,
    i8_tiles: &mut CudaSlice<u32>,
    i8_tmeta: &mut CudaSlice<u32>,
    i8_gate_tmp: &mut CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    z_lat: &CudaSlice<f32>,
    z_lat_act: &mut CudaSlice<u8>,
    top_ids: &CudaSlice<u32>,
    top_w: &CudaSlice<f32>,
    inter: &mut CudaSlice<f32>,
    inter_act: &mut CudaSlice<u8>,
    cnt: usize,
    top_k: usize,
    exp_in_dim: usize,
    exp_ff: usize,
    act_kind: u32,
    sqrelu_clamp: f32,
) -> Result<()> {
    let n_pairs = cnt * top_k;
    if cnt > 1 {
        let max_tiles_need = (n_experts + n_pairs.div_ceil(16) + 1) * 4;
        if i8_perm.len() < n_pairs.max(1) {
            *i8_perm = s.alloc_zeros::<u32>(n_pairs.max(1))?;
        }
        if i8_tiles.len() < max_tiles_need {
            *i8_tiles = s.alloc_zeros::<u32>(max_tiles_need)?;
        }
        if i8_tmeta.is_empty() {
            *i8_tmeta = s.alloc_zeros::<u32>(1)?;
        }
    }
    let z_act_need = cnt * (exp_in_dim / 32) * 40;
    if z_lat_act.len() < z_act_need {
        *z_lat_act = s.alloc_zeros::<u8>(z_act_need)?;
    }
    let n_inter = n_pairs * exp_ff;
    if inter.len() < n_inter {
        *inter = s.alloc_zeros::<f32>(n_inter)?;
    }
    let inter_act_need = n_pairs * (exp_ff / 32) * 40;
    if inter_act.len() < inter_act_need {
        *inter_act = s.alloc_zeros::<u8>(inter_act_need)?;
    }
    k.quantize_act_q8(z_lat_act, z_lat, (cnt * (exp_in_dim / 32)) as u32)?;
    let max_tiles =
        if cnt == 1 { 0 } else { i8m.sort_pairs(s, i8_perm, i8_tiles, i8_tmeta, top_ids, n_experts, n_pairs)? };
    um.up.launch(
        i8m, s, cnt, inter, z_lat_act, top_ids, i8_tiles, i8_tmeta, i8_perm, None, top_k, max_tiles, false, false,
    )?;
    if let Some(gate) = um.gate.as_ref() {
        if i8_gate_tmp.len() < n_inter {
            *i8_gate_tmp = s.alloc_zeros::<f32>(n_inter)?;
        }
        gate.launch(
            i8m,
            s,
            cnt,
            i8_gate_tmp,
            z_lat_act,
            top_ids,
            i8_tiles,
            i8_tmeta,
            i8_perm,
            None,
            top_k,
            max_tiles,
            false,
            false,
        )?;
        if act_kind == 2 {
            k.sqrelu_inplace(i8_gate_tmp, sqrelu_clamp, n_inter as u32)?;
        } else {
            k.silu_inplace(i8_gate_tmp, n_inter as u32)?;
        }
        k.mul_assign(inter, i8_gate_tmp, n_inter as u32)?;
    } else if act_kind == 2 {
        k.sqrelu_inplace(inter, sqrelu_clamp, n_inter as u32)?;
    } else {
        k.silu_inplace(inter, n_inter as u32)?;
    }
    k.quantize_act_q8(inter_act, inter, (n_pairs * (exp_ff / 32)) as u32)?;
    // Caller zeroes `out[0 .. cnt * exp_in_dim]` before `accum_out = true`.
    um.down.launch(
        i8m,
        s,
        cnt,
        out,
        inter_act,
        top_ids,
        i8_tiles,
        i8_tmeta,
        i8_perm,
        Some(top_w),
        top_k,
        max_tiles,
        true,
        true,
    )
}

/// Execute a tiered [`UnifiedMoeLayer`] tile (`cnt <= MAX_MOE_MICRO_BATCH`) via
/// [`UnifiedMoeLayer::run_waves`]: filters to experts owned by `[exp_start..exp_end)`, uses
/// zero-sort `launch_m1` at `cnt == 1` and `BM=16` `launch_grouped` at `cnt >= 2`, and splits
/// cleanly into slot-sized waves when `active_unique > n_slots`.
#[allow(clippy::too_many_arguments)]
fn run_unified_tiered_moe_tile(
    k: &Kernels,
    s: &Arc<CudaStream>,
    i8m: &crate::w4_marlin::I8MoeKernels,
    unified: &std::sync::Mutex<UnifiedMoeLayer>,
    exp_start: usize,
    exp_end: usize,
    n_experts: usize,
    i8_perm: &mut CudaSlice<u32>,
    i8_tiles: &mut CudaSlice<u32>,
    i8_tmeta: &mut CudaSlice<u32>,
    i8_gate_tmp: &mut CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    z_lat: &CudaSlice<f32>,
    z_lat_act: &mut CudaSlice<u8>,
    top_ids: &CudaSlice<u32>,
    top_w: &CudaSlice<f32>,
    inter: &mut CudaSlice<f32>,
    inter_act: &mut CudaSlice<u8>,
    cnt: usize,
    top_k: usize,
    exp_in_dim: usize,
    exp_ff: usize,
    act_kind: u32,
    sqrelu_clamp: f32,
) -> Result<()> {
    let n_pairs = cnt * top_k;
    if cnt > 1 {
        let max_tiles_need = (n_experts + n_pairs.div_ceil(16) + 1) * 4;
        if i8_perm.len() < n_pairs.max(1) {
            *i8_perm = s.alloc_zeros::<u32>(n_pairs.max(1))?;
        }
        if i8_tiles.len() < max_tiles_need {
            *i8_tiles = s.alloc_zeros::<u32>(max_tiles_need)?;
        }
        if i8_tmeta.is_empty() {
            *i8_tmeta = s.alloc_zeros::<u32>(1)?;
        }
    }
    let z_act_need = cnt * (exp_in_dim / 32) * 40;
    if z_lat_act.len() < z_act_need {
        *z_lat_act = s.alloc_zeros::<u8>(z_act_need)?;
    }
    let n_inter = n_pairs * exp_ff;
    if inter.len() < n_inter {
        *inter = s.alloc_zeros::<f32>(n_inter)?;
    }
    let inter_act_need = n_pairs * (exp_ff / 32) * 40;
    if inter_act.len() < inter_act_need {
        *inter_act = s.alloc_zeros::<u8>(inter_act_need)?;
    }
    k.quantize_act_q8(z_lat_act, z_lat, (cnt * (exp_in_dim / 32)) as u32)?;
    s.synchronize()?;
    let ids_u32 = s.clone_dtoh(&top_ids.slice(0..n_pairs))?;
    let active_eids: Vec<usize> =
        ids_u32.iter().map(|&e| e as usize).filter(|&e| (exp_start..exp_end).contains(&e)).collect();
    if active_eids.is_empty() {
        return Ok(());
    }

    let mut wts_host: Option<Vec<f32>> = None;
    let mut um = unified.lock().unwrap_or_else(|e| e.into_inner());
    let mut first_wave = true;
    um.run_waves(s, &active_eids, &[], |um_ref, plan| {
        let multi_wave = !first_wave || !plan.deferred_wave.is_empty();
        first_wave = false;
        let has_gate = um_ref.gate.is_some();
        let (eff_pairs, wave_ids_owned, wave_wts_owned, max_tiles) = if cnt == 1 {
            if !multi_wave {
                (top_k, None, None, 0)
            } else {
                if wts_host.is_none() {
                    wts_host = Some(s.clone_dtoh(&top_w.slice(0..n_pairs))?);
                }
                let w_all = wts_host.as_deref().unwrap_or(&[]);
                let mut in_wave = vec![false; n_experts];
                for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                    if e < n_experts {
                        in_wave[e] = true;
                    }
                }
                let mut wave_ids = Vec::with_capacity(n_pairs);
                let mut wave_wts = Vec::with_capacity(n_pairs);
                for (p, &eid) in ids_u32.iter().enumerate() {
                    let e = eid as usize;
                    if (exp_start..exp_end).contains(&e) && in_wave[e] {
                        wave_ids.push(eid);
                        wave_wts.push(w_all[p]);
                    }
                }
                if wave_ids.is_empty() {
                    return Ok(());
                }
                let wk = wave_ids.len();
                (wk, Some(s.clone_htod(&wave_ids)?), Some(s.clone_htod(&wave_wts)?), 0)
            }
        } else {
            let mt = if !multi_wave {
                i8m.sort_pairs(s, i8_perm, i8_tiles, i8_tmeta, top_ids, n_experts, n_pairs)?
            } else {
                let mut in_wave = vec![false; n_experts];
                for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                    if e < n_experts {
                        in_wave[e] = true;
                    }
                }
                let wave_ids: Vec<u32> = ids_u32
                    .iter()
                    .map(|&eid| {
                        let e = eid as usize;
                        if (exp_start..exp_end).contains(&e) && in_wave[e] {
                            eid
                        } else {
                            u32::MAX
                        }
                    })
                    .collect();
                let wave_ids_dev = s.clone_htod(&wave_ids)?;
                i8m.sort_pairs(s, i8_perm, i8_tiles, i8_tmeta, &wave_ids_dev, n_experts, n_pairs)?
            };
            (n_pairs, None, None, mt)
        };
        let ids_dev = wave_ids_owned.as_ref().unwrap_or(top_ids);
        let wts_dev = wave_wts_owned.as_ref().unwrap_or(top_w);
        let launch_k = if cnt == 1 { eff_pairs } else { top_k };
        um_ref.up.launch(
            i8m, s, cnt, inter, z_lat_act, ids_dev, i8_tiles, i8_tmeta, i8_perm, None, launch_k, max_tiles, false,
            false,
        )?;
        if let Some(gate) = um_ref.gate.as_ref() {
            if i8_gate_tmp.len() < n_inter {
                *i8_gate_tmp = s.alloc_zeros::<f32>(n_inter)?;
            }
            gate.launch(
                i8m,
                s,
                cnt,
                i8_gate_tmp,
                z_lat_act,
                ids_dev,
                i8_tiles,
                i8_tmeta,
                i8_perm,
                None,
                launch_k,
                max_tiles,
                false,
                false,
            )?;
        }
        let n_elems = eff_pairs * exp_ff;
        if has_gate {
            if act_kind == 2 {
                k.sqrelu_inplace(i8_gate_tmp, sqrelu_clamp, n_elems as u32)?;
            } else {
                k.silu_inplace(i8_gate_tmp, n_elems as u32)?;
            }
            k.mul_assign(inter, i8_gate_tmp, n_elems as u32)?;
        } else if act_kind == 2 {
            k.sqrelu_inplace(inter, sqrelu_clamp, n_elems as u32)?;
        } else {
            k.silu_inplace(inter, n_elems as u32)?;
        }
        k.quantize_act_q8(inter_act, inter, (eff_pairs * (exp_ff / 32)) as u32)?;
        um_ref.down.launch(
            i8m,
            s,
            cnt,
            out,
            inter_act,
            ids_dev,
            i8_tiles,
            i8_tmeta,
            i8_perm,
            Some(wts_dev),
            launch_k,
            max_tiles,
            true,
            true,
        )?;
        // Wait for this wave's compute kernels before any next wave's async H2D overwrites VRAM slots
        // (and before temporary `wave_ids_owned`/`wave_wts_owned` drop on a multi-wave step).
        if multi_wave {
            s.synchronize()?;
        }
        Ok(())
    })?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn exec_ffn_shard(
    gi: usize,
    world: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    tp_events: &TpEventBarrier,
    cfg: &NemoChonkConfig,
    ffn: &NcFfn,
    normed_ffn: &CudaSlice<f32>,
    normed_ffn_act: Option<&CudaSlice<u8>>,
    shortcut_in: &CudaSlice<f32>,
    shortcut_act: Option<&CudaSlice<u8>>,
    d_part: &mut CudaSlice<f32>,
    lat_cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    ffn_inter: &mut CudaSlice<f32>,
    ffn_up: &mut CudaSlice<f32>,
    moe_r_logits: &mut CudaSlice<f32>,
    moe_z_lat: &mut CudaSlice<f32>,
    moe_z_lat_act: &mut CudaSlice<u8>,
    moe_top_ids: &mut CudaSlice<u32>,
    moe_top_w: &mut CudaSlice<f32>,
    moe_exp_counts: &mut CudaSlice<u32>,
    moe_exp_pairs: &mut CudaSlice<u32>,
    moe_active: &mut CudaSlice<u32>,
    moe_n_active: &mut CudaSlice<u32>,
    moe_inter: &mut CudaSlice<f32>,
    moe_inter_act: &mut CudaSlice<u8>,
    moe_lat_slice: &mut CudaSlice<f32>,
    moe_routed_part: &mut CudaSlice<f32>,
    act_scratch_a: &mut Option<CudaSlice<u8>>,
    act_scratch_b: &mut Option<CudaSlice<u8>>,
    repack: &mut NcRepackScratch,
    barrier: &std::sync::Barrier,
    t_n: usize,
    graph: bool,
) -> Result<bool> {
    let m = t_n as u32;
    let h = cfg.hidden;
    match ffn {
        NcFfn::None => {
            zero_f32_async(s, d_part, t_n * h)?;
            Ok(false)
        }
        NcFfn::Dense { gate, up, down, act_kind } => {
            let n_ff = up.n_out();
            let ffn_act = if normed_ffn_act.is_some() {
                normed_ffn_act
            } else if uses_act_q8(up, t_n) || gate.as_ref().is_some_and(|gw| uses_act_q8(gw, t_n)) {
                quantize_act_rows(k, s, act_scratch_a, normed_ffn, t_n, h)?
            } else {
                None
            };
            let need_norm_split = up.uses_split_q8(t_n) && gate.as_ref().is_some_and(|gw| gw.uses_split_q8(t_n));
            let norm_src = if need_norm_split && repack.quantize_norm(k, normed_ffn, t_n, h)? {
                SplitSrc::Norm
            } else {
                SplitSrc::None
            };
            if let Some(gw) = gate {
                if let (NcWeight::Raw(gwr), NcWeight::Raw(upr)) = (gw, up) {
                    if (1..=8).contains(&t_n)
                        && h.is_multiple_of(32)
                        && !is_canon_weight(gwr)
                        && !is_canon_weight(upr)
                        && (*act_kind != 2 || cfg.sqrelu_clamp <= 0.0)
                        && matches!(gwr.ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4)
                        && matches!(upr.ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4)
                    {
                        k.ffn_gate_up_dp4a_b8(
                            ffn_inter,
                            &gwr.bytes,
                            gwr.ty,
                            &upr.bytes,
                            upr.ty,
                            normed_ffn,
                            ffn_act,
                            m,
                            h as u32,
                            n_ff as u32,
                            *act_kind,
                        )?;
                    } else {
                        let mut tmp = None;
                        repack.matmul(k, gw, ffn_inter, normed_ffn, ffn_act, norm_src, &mut tmp, m)?;
                        repack.matmul(k, up, ffn_up, normed_ffn, ffn_act, norm_src, &mut tmp, m)?;
                        if *act_kind == 2 {
                            k.sqrelu_inplace(ffn_inter, cfg.sqrelu_clamp, (t_n * n_ff) as u32)?;
                        } else {
                            k.silu_inplace(ffn_inter, (t_n * n_ff) as u32)?;
                        }
                        k.mul_assign(ffn_inter, ffn_up, (t_n * n_ff) as u32)?;
                    }
                } else {
                    let mut tmp = None;
                    repack.matmul(k, gw, ffn_inter, normed_ffn, ffn_act, norm_src, &mut tmp, m)?;
                    repack.matmul(k, up, ffn_up, normed_ffn, ffn_act, norm_src, &mut tmp, m)?;
                    if *act_kind == 2 {
                        k.sqrelu_inplace(ffn_inter, cfg.sqrelu_clamp, (t_n * n_ff) as u32)?;
                    } else {
                        k.silu_inplace(ffn_inter, (t_n * n_ff) as u32)?;
                    }
                    k.mul_assign(ffn_inter, ffn_up, (t_n * n_ff) as u32)?;
                }
            } else {
                let mut tmp = None;
                repack.matmul(k, up, ffn_inter, normed_ffn, ffn_act, norm_src, &mut tmp, m)?;
                if *act_kind == 2 {
                    k.sqrelu_inplace(ffn_inter, cfg.sqrelu_clamp, (t_n * n_ff) as u32)?;
                } else {
                    k.silu_inplace(ffn_inter, (t_n * n_ff) as u32)?;
                }
            }
            let down_act = if uses_act_q8(down, t_n) {
                quantize_act_rows(k, s, act_scratch_b, ffn_inter, t_n, n_ff)?
            } else {
                None
            };
            let mut d_tmp = None;
            repack.matmul(k, down, d_part, ffn_inter, down_act, SplitSrc::None, &mut d_tmp, m)?;
            np_mark(s, NP_DENSE);
            Ok(false)
        }
        NcFfn::Moe {
            router,
            router_bias,
            router_bias_dev,
            latent_down,
            routed_norm,
            latent_up_sh,
            latent_up_full,
            latent_col_start,
            latent_col_count,
            experts,
            shared,
            act_kind,
            ..
        } => {
            let n_exp = cfg.n_experts.max(1);
            let top_k = cfg.n_experts_used.clamp(1, n_exp);
            let exp_in_dim = latent_down.as_ref().map_or(h, |ld| ld.n_out());
            // AR fold (`TLLM_NC_FOLD_AR`): reduce `[latent | shared]` in one message, then every
            // rank applies the replicated full `latent_up` -> `d_part` is already reduced.
            let fold_len = t_n * (exp_in_dim + h);
            let fold = world > 1
                && latent_up_full.is_some()
                && routed_norm.is_some()
                && matches!(
                    experts,
                    NcExperts::Sharded { .. } | NcExperts::ResidentUnified(_) | NcExperts::TieredUnified { .. }
                )
                && t_n <= MAX_MOE_MICRO_BATCH.min(moe_gemv_max())
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                && unsafe { &*lat_cells[gi].get() }.len() >= fold_len
                && (graph || acc.len() >= fold_len);

            // 1. Shared expert shard `normed_ffn -> d_part` (or directly into `lat_own`'s tail
            // when `fold == true`, eliminating 1 `memcpy_dtod` graph node per MoE layer!).
            let sc_aliases_norm = dev_addr_f32(s, shortcut_in) == dev_addr_f32(s, normed_ffn);
            let mut norm_split_ready = false;
            if let Some((sg, su, sd)) = shared {
                let s_ff = su.n_out();
                let sh_in_act = if normed_ffn_act.is_some() {
                    normed_ffn_act
                } else if uses_act_q8(su, t_n) || sg.as_ref().is_some_and(|w| uses_act_q8(w, t_n)) {
                    quantize_act_rows(k, s, act_scratch_a, normed_ffn, t_n, h)?
                } else {
                    None
                };
                // Quantize `normed_ffn` ONCE into `repack.norm` when shared across >= 2 split-Q8 consumers.
                let norm_split_consumers = usize::from(su.uses_split_q8(t_n))
                    + usize::from(sg.as_ref().is_some_and(|w| w.uses_split_q8(t_n)))
                    + if sc_aliases_norm {
                        usize::from(router.uses_split_q8(t_n))
                            + usize::from(latent_down.as_ref().is_some_and(|ld| ld.uses_split_q8(t_n)))
                    } else {
                        0
                    };
                let norm_src = if norm_split_consumers >= 2 && repack.quantize_norm(k, normed_ffn, t_n, h)? {
                    norm_split_ready = true;
                    SplitSrc::Norm
                } else {
                    SplitSrc::None
                };
                if let Some(sgw) = sg {
                    if let (NcWeight::Raw(sgwr), NcWeight::Raw(sur)) = (sgw, su) {
                        if (1..=8).contains(&t_n)
                            && h.is_multiple_of(32)
                            && !is_canon_weight(sgwr)
                            && !is_canon_weight(sur)
                            && matches!(sgwr.ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4)
                            && matches!(sur.ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4)
                        {
                            k.ffn_gate_up_dp4a_b8(
                                ffn_inter,
                                &sgwr.bytes,
                                sgwr.ty,
                                &sur.bytes,
                                sur.ty,
                                normed_ffn,
                                sh_in_act,
                                m,
                                h as u32,
                                s_ff as u32,
                                0,
                            )?;
                        } else {
                            let mut tmp = None;
                            repack.matmul(k, sgw, ffn_inter, normed_ffn, sh_in_act, norm_src, &mut tmp, m)?;
                            repack.matmul(k, su, ffn_up, normed_ffn, sh_in_act, norm_src, &mut tmp, m)?;
                            k.silu_inplace(ffn_inter, (t_n * s_ff) as u32)?;
                            k.mul_assign(ffn_inter, ffn_up, (t_n * s_ff) as u32)?;
                        }
                    } else {
                        let mut tmp = None;
                        repack.matmul(k, sgw, ffn_inter, normed_ffn, sh_in_act, norm_src, &mut tmp, m)?;
                        repack.matmul(k, su, ffn_up, normed_ffn, sh_in_act, norm_src, &mut tmp, m)?;
                        k.silu_inplace(ffn_inter, (t_n * s_ff) as u32)?;
                        k.mul_assign(ffn_inter, ffn_up, (t_n * s_ff) as u32)?;
                    }
                } else {
                    let mut tmp = None;
                    repack.matmul(k, su, ffn_inter, normed_ffn, sh_in_act, norm_src, &mut tmp, m)?;
                    k.sqrelu_inplace(ffn_inter, cfg.sqrelu_clamp, (t_n * s_ff) as u32)?;
                }
                let sh_down_act = if uses_act_q8(sd, t_n) {
                    quantize_act_rows(k, s, act_scratch_b, ffn_inter, t_n, s_ff)?
                } else {
                    None
                };
                let mut sd_tmp = None;
                if fold {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let lat_own = unsafe { &mut *lat_cells[gi].get() };
                    with_device_subslice_mut(s, lat_own, t_n * exp_in_dim, t_n * h, |tail| {
                        repack.matmul(k, sd, tail, ffn_inter, sh_down_act, SplitSrc::None, &mut sd_tmp, m)
                    })?;
                } else {
                    repack.matmul(k, sd, d_part, ffn_inter, sh_down_act, SplitSrc::None, &mut sd_tmp, m)?;
                }
            } else if fold {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let lat_own = unsafe { &mut *lat_cells[gi].get() };
                with_device_subslice_mut(s, lat_own, t_n * exp_in_dim, t_n * h, |tail| {
                    zero_f32_async(s, tail, t_n * h)
                })?;
            } else {
                zero_f32_async(s, d_part, t_n * h)?;
            }

            np_mark(s, NP_SHARED);
            // 2. Shortcut router + latent down-projection (reuse fused `shortcut_act` or quantize ONCE!).
            let sc_act = if shortcut_act.is_some() {
                shortcut_act
            } else if uses_act_q8(router, t_n) || latent_down.as_ref().is_some_and(|ld| uses_act_q8(ld, t_n)) {
                quantize_act_rows(k, s, act_scratch_a, shortcut_in, t_n, h)?
            } else {
                None
            };
            let sc_split_src = if sc_aliases_norm && norm_split_ready {
                SplitSrc::Norm
            } else if router.uses_split_q8(t_n)
                && latent_down.as_ref().is_some_and(|ld| ld.uses_split_q8(t_n))
                && repack.quantize_tmp(k, shortcut_in, t_n, h)?
            {
                SplitSrc::Tmp
            } else {
                SplitSrc::None
            };
            let mut sc_tmp = None;
            repack.matmul(k, router, moe_r_logits, shortcut_in, sc_act, sc_split_src, &mut sc_tmp, m)?;

            if let Some(ld) = latent_down {
                repack.matmul(k, ld, moe_z_lat, shortcut_in, sc_act, sc_split_src, &mut sc_tmp, m)?;
            } else {
                s.memcpy_dtod(&shortcut_in.slice(0..t_n * h), &mut moe_z_lat.slice_mut(0..t_n * h))?;
            }

            // Zero this GPU's latent partial cell `[0 .. t_n * exp_in_dim]` via write-only async memset
            // (when `fold == true`, `[t_n * exp_in_dim .. fold_len]` already holds the shared partial!).
            {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let lat_own = unsafe { &mut *lat_cells[gi].get() };
                zero_f32_async(s, lat_own, t_n * exp_in_dim)?;
            }

            np_mark(s, NP_ROUTER);
            let exp_ff = experts.expert_ff_dim();
            match experts {
                NcExperts::ResidentUnified(um) => {
                    let i8m = repack.i8_moe.as_ref().context("ResidentUnified MoE requires I8MoeKernels")?;
                    k.moe_route_topk(
                        moe_top_ids,
                        moe_top_w,
                        moe_r_logits,
                        router_bias_dev.as_ref(),
                        m,
                        n_exp as u32,
                        top_k as u32,
                        cfg.moe_sigmoid,
                        cfg.moe_norm_weights,
                        cfg.router_bias_on_logits,
                        cfg.expert_weights_scale,
                    )?;
                    if t_n <= MAX_MOE_MICRO_BATCH {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let lat_own = unsafe { &mut *lat_cells[gi].get() };
                        run_unified_i8_moe_tile(
                            k,
                            s,
                            i8m,
                            um,
                            n_exp,
                            &mut repack.i8_perm,
                            &mut repack.i8_tiles,
                            &mut repack.i8_tmeta,
                            &mut repack.i8_gate_tmp,
                            lat_own,
                            moe_z_lat,
                            moe_z_lat_act,
                            moe_top_ids,
                            moe_top_w,
                            moe_inter,
                            moe_inter_act,
                            t_n,
                            top_k,
                            exp_in_dim,
                            exp_ff,
                            *act_kind,
                            cfg.sqrelu_clamp,
                        )?;
                    } else {
                        let mut sub_ids = s.alloc_zeros::<u32>(MAX_MOE_MICRO_BATCH * top_k)?;
                        let mut sub_w = s.alloc_zeros::<f32>(MAX_MOE_MICRO_BATCH * top_k)?;
                        let mut sub_z = s.alloc_zeros::<f32>(MAX_MOE_MICRO_BATCH * exp_in_dim)?;
                        let mut sub_out = s.alloc_zeros::<f32>(MAX_MOE_MICRO_BATCH * exp_in_dim)?;
                        let mut off = 0usize;
                        while off < t_n {
                            let cnt = (t_n - off).min(MAX_MOE_MICRO_BATCH);
                            s.memcpy_dtod(
                                &moe_top_ids.slice(off * top_k..(off + cnt) * top_k),
                                &mut sub_ids.slice_mut(0..cnt * top_k),
                            )?;
                            s.memcpy_dtod(
                                &moe_top_w.slice(off * top_k..(off + cnt) * top_k),
                                &mut sub_w.slice_mut(0..cnt * top_k),
                            )?;
                            s.memcpy_dtod(
                                &moe_z_lat.slice(off * exp_in_dim..(off + cnt) * exp_in_dim),
                                &mut sub_z.slice_mut(0..cnt * exp_in_dim),
                            )?;
                            zero_f32_async(s, &mut sub_out, cnt * exp_in_dim)?;
                            run_unified_i8_moe_tile(
                                k,
                                s,
                                i8m,
                                um,
                                n_exp,
                                &mut repack.i8_perm,
                                &mut repack.i8_tiles,
                                &mut repack.i8_tmeta,
                                &mut repack.i8_gate_tmp,
                                &mut sub_out,
                                &sub_z,
                                moe_z_lat_act,
                                &sub_ids,
                                &sub_w,
                                moe_inter,
                                moe_inter_act,
                                cnt,
                                top_k,
                                exp_in_dim,
                                exp_ff,
                                *act_kind,
                                cfg.sqrelu_clamp,
                            )?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            s.memcpy_dtod(
                                &sub_out.slice(0..cnt * exp_in_dim),
                                &mut lat_own.slice_mut(off * exp_in_dim..(off + cnt) * exp_in_dim),
                            )?;
                            off += cnt;
                        }
                    }
                }
                NcExperts::TieredUnified { exp_start, exp_end, layer: unified } => {
                    let i8m = repack.i8_moe.as_ref().context("TieredUnified MoE requires I8MoeKernels")?;
                    k.moe_route_topk(
                        moe_top_ids,
                        moe_top_w,
                        moe_r_logits,
                        router_bias_dev.as_ref(),
                        m,
                        n_exp as u32,
                        top_k as u32,
                        cfg.moe_sigmoid,
                        cfg.moe_norm_weights,
                        cfg.router_bias_on_logits,
                        cfg.expert_weights_scale,
                    )?;
                    if t_n <= MAX_MOE_MICRO_BATCH {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let lat_own = unsafe { &mut *lat_cells[gi].get() };
                        run_unified_tiered_moe_tile(
                            k,
                            s,
                            i8m,
                            unified,
                            *exp_start,
                            *exp_end,
                            n_exp,
                            &mut repack.i8_perm,
                            &mut repack.i8_tiles,
                            &mut repack.i8_tmeta,
                            &mut repack.i8_gate_tmp,
                            lat_own,
                            moe_z_lat,
                            moe_z_lat_act,
                            moe_top_ids,
                            moe_top_w,
                            moe_inter,
                            moe_inter_act,
                            t_n,
                            top_k,
                            exp_in_dim,
                            exp_ff,
                            *act_kind,
                            cfg.sqrelu_clamp,
                        )?;
                    } else {
                        let mut sub_ids = s.alloc_zeros::<u32>(MAX_MOE_MICRO_BATCH * top_k)?;
                        let mut sub_w = s.alloc_zeros::<f32>(MAX_MOE_MICRO_BATCH * top_k)?;
                        let mut sub_z = s.alloc_zeros::<f32>(MAX_MOE_MICRO_BATCH * exp_in_dim)?;
                        let mut sub_out = s.alloc_zeros::<f32>(MAX_MOE_MICRO_BATCH * exp_in_dim)?;
                        let mut off = 0usize;
                        while off < t_n {
                            let cnt = (t_n - off).min(MAX_MOE_MICRO_BATCH);
                            s.memcpy_dtod(
                                &moe_top_ids.slice(off * top_k..(off + cnt) * top_k),
                                &mut sub_ids.slice_mut(0..cnt * top_k),
                            )?;
                            s.memcpy_dtod(
                                &moe_top_w.slice(off * top_k..(off + cnt) * top_k),
                                &mut sub_w.slice_mut(0..cnt * top_k),
                            )?;
                            s.memcpy_dtod(
                                &moe_z_lat.slice(off * exp_in_dim..(off + cnt) * exp_in_dim),
                                &mut sub_z.slice_mut(0..cnt * exp_in_dim),
                            )?;
                            zero_f32_async(s, &mut sub_out, cnt * exp_in_dim)?;
                            run_unified_tiered_moe_tile(
                                k,
                                s,
                                i8m,
                                unified,
                                *exp_start,
                                *exp_end,
                                n_exp,
                                &mut repack.i8_perm,
                                &mut repack.i8_tiles,
                                &mut repack.i8_tmeta,
                                &mut repack.i8_gate_tmp,
                                &mut sub_out,
                                &sub_z,
                                moe_z_lat_act,
                                &sub_ids,
                                &sub_w,
                                moe_inter,
                                moe_inter_act,
                                cnt,
                                top_k,
                                exp_in_dim,
                                exp_ff,
                                *act_kind,
                                cfg.sqrelu_clamp,
                            )?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            s.memcpy_dtod(
                                &sub_out.slice(0..cnt * exp_in_dim),
                                &mut lat_own.slice_mut(off * exp_in_dim..(off + cnt) * exp_in_dim),
                            )?;
                            off += cnt;
                        }
                    }
                }
                NcExperts::Sharded {
                    exp_start,
                    up,
                    gate_ptrs_dev,
                    up_ptrs_dev,
                    down_ptrs_dev,
                    gate_ty,
                    up_ty,
                    down_ty,
                    ..
                } => {
                    // Pure on-GPU top-k routing + `vLLM` `fused_moe` grouped `dp4a` expert execution!
                    let exp_cnt = up.len() as u32;
                    let can_in_dp4a = exp_in_dim.is_multiple_of(32)
                        && matches!(*up_ty, tllm_gguf::GgmlType::MXFP4 | tllm_gguf::GgmlType::Q8_0)
                        && matches!(*gate_ty, tllm_gguf::GgmlType::MXFP4 | tllm_gguf::GgmlType::Q8_0);
                    let can_ff_dp4a = exp_ff.is_multiple_of(32)
                        && matches!(*down_ty, tllm_gguf::GgmlType::MXFP4 | tllm_gguf::GgmlType::Q8_0);
                    // `TLLM_NC_MOE_ACTIVE` (default on): group into a compacted active-expert list so
                    // the grouped kernels launch `min(pairs, local experts)` expert rows instead of one
                    // per local expert (at TP8 decode ~1-2 of 64 are active; the rest exit at once).
                    let active_on = moe_active_enabled();
                    let grouped_cap = if active_on { moe_grouped_max() } else { 256 };
                    let use_grouped = can_in_dp4a && can_ff_dp4a && exp_cnt <= grouped_cap && t_n >= moe_grouped_min();

                    let w8a8_ok =
                        || k.moe_w8a8_supports(&[*up_ty, *gate_ty, *down_ty], exp_in_dim, exp_ff, exp_cnt as usize);
                    let gshape = crate::moe::MoeShape {
                        exp_start: *exp_start as u32,
                        exp_cnt,
                        n_exp_total: n_exp as u32,
                        top_k: top_k as u32,
                        n_in: exp_in_dim as u32,
                        n_ff: exp_ff as u32,
                        up_ty: *up_ty,
                        gate_ty: *gate_ty,
                        down_ty: *down_ty,
                        act_kind: *act_kind,
                        clamp: cfg.sqrelu_clamp,
                        frag: false,
                    };
                    let grouped_ok = crate::moe::grouped_enabled()
                        && crate::moe::GroupedMoe::supports(&gshape, gate_ptrs_dev.is_some(), t_n);
                    if t_n <= MAX_MOE_MICRO_BATCH && (t_n <= moe_gemv_max() || !w8a8_ok()) {
                        k.moe_route_topk(
                            moe_top_ids,
                            moe_top_w,
                            moe_r_logits,
                            router_bias_dev.as_ref(),
                            m,
                            n_exp as u32,
                            top_k as u32,
                            cfg.moe_sigmoid,
                            cfg.moe_norm_weights,
                            cfg.router_bias_on_logits,
                            cfg.expert_weights_scale,
                        )?;
                        // `TLLM_MOE_GROUPED` (default on): prep + up + down for every active expert
                        // (`moe.rs`, llama.cpp `mmvq` ids + vLLM `moe_align`/`moe_sum` port).
                        if grouped_ok {
                            let gm = crate::moe::GroupedMoe::for_stream(s)?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            gm.forward(
                                s,
                                lat_own,
                                moe_z_lat,
                                moe_top_ids,
                                moe_top_w,
                                up_ptrs_dev,
                                gate_ptrs_dev.as_ref(),
                                down_ptrs_dev,
                                &gshape,
                                t_n,
                                crate::moe::MoeBufs {
                                    z_act: moe_z_lat_act,
                                    exp_counts: moe_exp_counts,
                                    exp_pairs: moe_exp_pairs,
                                    active: moe_active,
                                    n_active: moe_n_active,
                                    inter_act: moe_inter_act,
                                },
                            )?;
                        } else if use_grouped {
                            let n_pairs = (t_n * top_k) as u32;
                            k.quantize_act_q8(moe_z_lat_act, moe_z_lat, (t_n * exp_in_dim / 32) as u32)?;
                            if active_on {
                                k.nc_moe_group_active(
                                    moe_exp_counts,
                                    moe_exp_pairs,
                                    moe_active,
                                    moe_n_active,
                                    moe_top_ids,
                                    n_pairs,
                                    *exp_start as u32,
                                    exp_cnt,
                                )?;
                            } else {
                                k.moe_group_local_experts(
                                    moe_exp_counts,
                                    moe_exp_pairs,
                                    moe_top_ids,
                                    0,
                                    n_pairs,
                                    *exp_start as u32,
                                    exp_cnt,
                                )?;
                            }
                            let act_rows =
                                active_on.then_some((&*moe_active, &*moe_n_active, moe_active_rows(n_pairs)));
                            k.moe_grouped_up_act(
                                moe_inter,
                                moe_z_lat_act,
                                up_ptrs_dev,
                                gate_ptrs_dev.as_ref(),
                                moe_exp_counts,
                                moe_exp_pairs,
                                exp_cnt,
                                top_k as u32,
                                exp_in_dim as u32,
                                exp_ff as u32,
                                *up_ty,
                                *gate_ty,
                                *act_kind,
                                cfg.sqrelu_clamp,
                                act_rows,
                            )?;
                            k.moe_quantize_inter_q8(
                                moe_inter_act,
                                moe_inter,
                                moe_top_ids,
                                *exp_start as u32,
                                exp_cnt,
                                n_pairs,
                                exp_ff as u32,
                            )?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            k.moe_grouped_down_accum(
                                lat_own,
                                moe_inter_act,
                                down_ptrs_dev,
                                moe_exp_counts,
                                moe_exp_pairs,
                                moe_top_w,
                                exp_cnt,
                                top_k as u32,
                                exp_ff as u32,
                                exp_in_dim as u32,
                                *down_ty,
                                act_rows,
                            )?;
                        } else {
                            let z_act_opt = if can_in_dp4a {
                                k.quantize_act_q8(moe_z_lat_act, moe_z_lat, (t_n * exp_in_dim / 32) as u32)?;
                                Some(&*moe_z_lat_act)
                            } else {
                                None
                            };
                            k.moe_sharded_up_act(
                                moe_inter,
                                moe_z_lat,
                                z_act_opt,
                                up_ptrs_dev,
                                gate_ptrs_dev.as_ref(),
                                moe_top_ids,
                                *exp_start as u32,
                                exp_cnt,
                                m,
                                top_k as u32,
                                exp_in_dim as u32,
                                exp_ff as u32,
                                *up_ty,
                                *gate_ty,
                                *act_kind,
                                cfg.sqrelu_clamp,
                            )?;
                            let inter_act_opt = if can_ff_dp4a {
                                k.moe_quantize_inter_q8(
                                    moe_inter_act,
                                    moe_inter,
                                    moe_top_ids,
                                    *exp_start as u32,
                                    exp_cnt,
                                    (t_n * top_k) as u32,
                                    exp_ff as u32,
                                )?;
                                Some(&*moe_inter_act)
                            } else {
                                None
                            };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            k.moe_sharded_down_accum(
                                lat_own,
                                moe_inter,
                                inter_act_opt,
                                down_ptrs_dev,
                                moe_top_ids,
                                moe_top_w,
                                *exp_start as u32,
                                exp_cnt,
                                m,
                                top_k as u32,
                                exp_ff as u32,
                                exp_in_dim as u32,
                                *down_ty,
                            )?;
                        }
                    } else if w8a8_ok() {
                        // Prefill: expert-sorted tiles on int8 tensor cores (one weight pass per tile).
                        k.moe_route_topk(
                            moe_top_ids,
                            moe_top_w,
                            moe_r_logits,
                            router_bias_dev.as_ref(),
                            m,
                            n_exp as u32,
                            top_k as u32,
                            cfg.moe_sigmoid,
                            cfg.moe_norm_weights,
                            cfg.router_bias_on_logits,
                            cfg.expert_weights_scale,
                        )?;
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let lat_own = unsafe { &mut *lat_cells[gi].get() };
                        if grouped_ok && crate::moe::prefill_prefers_grouped(&gshape, t_n) {
                            // Few pairs per expert: the grouped GEMV streams each expert once.
                            crate::moe::GroupedMoe::for_stream(s)?.forward_prefill(
                                s,
                                lat_own,
                                moe_z_lat,
                                moe_top_ids,
                                moe_top_w,
                                up_ptrs_dev,
                                gate_ptrs_dev.as_ref(),
                                down_ptrs_dev,
                                &gshape,
                                t_n,
                            )?;
                        } else {
                            k.moe_prefill_w8a8(
                                lat_own,
                                moe_z_lat,
                                moe_top_ids,
                                moe_top_w,
                                up_ptrs_dev,
                                gate_ptrs_dev.as_ref(),
                                down_ptrs_dev,
                                *exp_start as u32,
                                exp_cnt,
                                t_n,
                                top_k,
                                exp_in_dim,
                                exp_ff,
                                (*up_ty, *gate_ty, *down_ty),
                                *act_kind,
                                cfg.sqrelu_clamp,
                            )?;
                        }
                    } else if grouped_ok {
                        // No int8 tensor-core path (pre-Ampere / `TLLM_MOE_W8A8=0`): grouped GEMV.
                        k.moe_route_topk(
                            moe_top_ids,
                            moe_top_w,
                            moe_r_logits,
                            router_bias_dev.as_ref(),
                            m,
                            n_exp as u32,
                            top_k as u32,
                            cfg.moe_sigmoid,
                            cfg.moe_norm_weights,
                            cfg.router_bias_on_logits,
                            cfg.expert_weights_scale,
                        )?;
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let lat_own = unsafe { &mut *lat_cells[gi].get() };
                        crate::moe::GroupedMoe::for_stream(s)?.forward_prefill(
                            s,
                            lat_own,
                            moe_z_lat,
                            moe_top_ids,
                            moe_top_w,
                            up_ptrs_dev,
                            gate_ptrs_dev.as_ref(),
                            down_ptrs_dev,
                            &gshape,
                            t_n,
                        )?;
                    } else {
                        // Prefill (`t_n > 64`): micro-slice into `<= 64`-token tiles so `moe_inter` stays `<= 10 MiB`!
                        k.moe_route_topk(
                            moe_top_ids,
                            moe_top_w,
                            moe_r_logits,
                            router_bias_dev.as_ref(),
                            m,
                            n_exp as u32,
                            top_k as u32,
                            cfg.moe_sigmoid,
                            cfg.moe_norm_weights,
                            cfg.router_bias_on_logits,
                            cfg.expert_weights_scale,
                        )?;
                        let mut sub_ids = s.alloc_zeros::<u32>(MAX_MOE_MICRO_BATCH * top_k)?;
                        let mut sub_w = s.alloc_zeros::<f32>(MAX_MOE_MICRO_BATCH * top_k)?;
                        let mut sub_z = s.alloc_zeros::<f32>(MAX_MOE_MICRO_BATCH * exp_in_dim)?;
                        let mut sub_out = s.alloc_zeros::<f32>(MAX_MOE_MICRO_BATCH * exp_in_dim)?;
                        let mut off = 0usize;
                        while off < t_n {
                            let cnt = (t_n - off).min(MAX_MOE_MICRO_BATCH);
                            let slice_pairs = (cnt * top_k) as u32;
                            s.memcpy_dtod(
                                &moe_top_ids.slice(off * top_k..(off + cnt) * top_k),
                                &mut sub_ids.slice_mut(0..cnt * top_k),
                            )?;
                            s.memcpy_dtod(
                                &moe_top_w.slice(off * top_k..(off + cnt) * top_k),
                                &mut sub_w.slice_mut(0..cnt * top_k),
                            )?;
                            s.memcpy_dtod(
                                &moe_z_lat.slice(off * exp_in_dim..(off + cnt) * exp_in_dim),
                                &mut sub_z.slice_mut(0..cnt * exp_in_dim),
                            )?;
                            zero_f32_async(s, &mut sub_out, cnt * exp_in_dim)?;
                            if use_grouped {
                                k.quantize_act_q8(moe_z_lat_act, &sub_z, (cnt * exp_in_dim / 32) as u32)?;
                                if active_on {
                                    k.nc_moe_group_active(
                                        moe_exp_counts,
                                        moe_exp_pairs,
                                        moe_active,
                                        moe_n_active,
                                        &sub_ids,
                                        slice_pairs,
                                        *exp_start as u32,
                                        exp_cnt,
                                    )?;
                                } else {
                                    k.moe_group_local_experts(
                                        moe_exp_counts,
                                        moe_exp_pairs,
                                        &sub_ids,
                                        0,
                                        slice_pairs,
                                        *exp_start as u32,
                                        exp_cnt,
                                    )?;
                                }
                                let act_rows =
                                    active_on.then_some((&*moe_active, &*moe_n_active, moe_active_rows(slice_pairs)));
                                k.moe_grouped_up_act(
                                    moe_inter,
                                    moe_z_lat_act,
                                    up_ptrs_dev,
                                    gate_ptrs_dev.as_ref(),
                                    moe_exp_counts,
                                    moe_exp_pairs,
                                    exp_cnt,
                                    top_k as u32,
                                    exp_in_dim as u32,
                                    exp_ff as u32,
                                    *up_ty,
                                    *gate_ty,
                                    *act_kind,
                                    cfg.sqrelu_clamp,
                                    act_rows,
                                )?;
                                k.moe_quantize_inter_q8(
                                    moe_inter_act,
                                    moe_inter,
                                    &sub_ids,
                                    *exp_start as u32,
                                    exp_cnt,
                                    slice_pairs,
                                    exp_ff as u32,
                                )?;
                                k.moe_grouped_down_accum(
                                    &mut sub_out,
                                    moe_inter_act,
                                    down_ptrs_dev,
                                    moe_exp_counts,
                                    moe_exp_pairs,
                                    &sub_w,
                                    exp_cnt,
                                    top_k as u32,
                                    exp_ff as u32,
                                    exp_in_dim as u32,
                                    *down_ty,
                                    act_rows,
                                )?;
                            } else {
                                let z_act_opt = if can_in_dp4a {
                                    k.quantize_act_q8(moe_z_lat_act, &sub_z, (cnt * exp_in_dim / 32) as u32)?;
                                    Some(&*moe_z_lat_act)
                                } else {
                                    None
                                };
                                k.moe_sharded_up_act(
                                    moe_inter,
                                    &sub_z,
                                    z_act_opt,
                                    up_ptrs_dev,
                                    gate_ptrs_dev.as_ref(),
                                    &sub_ids,
                                    *exp_start as u32,
                                    exp_cnt,
                                    cnt as u32,
                                    top_k as u32,
                                    exp_in_dim as u32,
                                    exp_ff as u32,
                                    *up_ty,
                                    *gate_ty,
                                    *act_kind,
                                    cfg.sqrelu_clamp,
                                )?;
                                let inter_act_opt = if can_ff_dp4a {
                                    k.moe_quantize_inter_q8(
                                        moe_inter_act,
                                        moe_inter,
                                        &sub_ids,
                                        *exp_start as u32,
                                        exp_cnt,
                                        slice_pairs,
                                        exp_ff as u32,
                                    )?;
                                    Some(&*moe_inter_act)
                                } else {
                                    None
                                };
                                k.moe_sharded_down_accum(
                                    &mut sub_out,
                                    moe_inter,
                                    inter_act_opt,
                                    down_ptrs_dev,
                                    &sub_ids,
                                    &sub_w,
                                    *exp_start as u32,
                                    exp_cnt,
                                    cnt as u32,
                                    top_k as u32,
                                    exp_ff as u32,
                                    exp_in_dim as u32,
                                    *down_ty,
                                )?;
                            }
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            s.memcpy_dtod(
                                &sub_out.slice(0..cnt * exp_in_dim),
                                &mut lat_own.slice_mut(off * exp_in_dim..(off + cnt) * exp_in_dim),
                            )?;
                            off += cnt;
                        }
                    }
                }
                NcExperts::Tiered(bank) => {
                    let r_host = s.clone_dtoh(&moe_r_logits.slice(0..t_n * n_exp))?;
                    let mut exp_assignments: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
                    let mut unique_exps = Vec::new();
                    for ti in 0..t_n {
                        let picks = route_nc_experts(
                            &r_host[ti * n_exp..(ti + 1) * n_exp],
                            router_bias.as_deref(),
                            top_k,
                            cfg.moe_sigmoid,
                            cfg.moe_norm_weights,
                            cfg.router_bias_on_logits,
                            cfg.expert_weights_scale,
                        );
                        for (e, w) in picks {
                            let list = exp_assignments.entry(e).or_default();
                            if list.is_empty() {
                                unique_exps.push(e);
                            }
                            list.push((ti, w));
                        }
                    }
                    unique_exps.sort_unstable();
                    bank.prefetch(&unique_exps)?;
                    let mut one_in = s.alloc_zeros::<f32>(exp_in_dim)?;
                    let mut one_inter = s.alloc_zeros::<f32>(exp_ff)?;
                    let mut one_up = s.alloc_zeros::<f32>(exp_ff)?;
                    let mut one_out = s.alloc_zeros::<f32>(exp_in_dim)?;
                    let mut dst_tok = s.alloc_zeros::<f32>(exp_in_dim)?;
                    for &e in &unique_exps {
                        for &(ti, weight) in &exp_assignments[&e] {
                            s.memcpy_dtod(&moe_z_lat.slice(ti * exp_in_dim..(ti + 1) * exp_in_dim), &mut one_in)?;
                            bank.forward_expert(
                                e,
                                &unique_exps,
                                k,
                                &one_in,
                                &mut one_inter,
                                &mut one_up,
                                &mut one_out,
                                1,
                                *act_kind,
                                cfg.sqrelu_clamp,
                            )?;
                            k.scale(&mut one_out, weight, exp_in_dim as u32)?;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            s.memcpy_dtod(&lat_own.slice(ti * exp_in_dim..(ti + 1) * exp_in_dim), &mut dst_tok)?;
                            k.add_assign(&mut dst_tok, &one_out, exp_in_dim as u32)?;
                            s.memcpy_dtod(&dst_tok, &mut lat_own.slice_mut(ti * exp_in_dim..(ti + 1) * exp_in_dim))?;
                        }
                    }
                }
            }

            np_mark(s, NP_EXPERTS);
            if fold {
                // 4'. One AR of `[latent routed sum | shared partial]`, then `routed_norm` + the
                // replicated full `latent_up` on every rank: `d_part = shared + latent_up(norm(z))`.
                nc_all_reduce(graph, gi, world, k, s, tp_events, lat_cells, acc, recv, fold_len as u32, barrier)?;
                np_mark(s, NP_LAT_AR);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let lat_reduced = unsafe { &mut *lat_cells[gi].get() };
                let lu = latent_up_full.as_ref().expect("fold implies latent_up_full");
                let lu_act = if let (Some(rn), true, true) =
                    (routed_norm, uses_act_q8(lu, t_n), exp_in_dim.is_multiple_of(32))
                {
                    // ONE fused launch: `routed_norm` + `ActQ8` (skips writing `lat_reduced` back!).
                    let need = t_n * (exp_in_dim / 32) * 40;
                    if act_scratch_a.as_ref().is_none_or(|b| b.len() < need) {
                        *act_scratch_a = Some(s.alloc_zeros::<u8>(need)?);
                    }
                    let buf = act_scratch_a.as_mut().unwrap();
                    k.rms_norm_quantize_q8(buf, None, lat_reduced, rn, cfg.eps, m, exp_in_dim as u32)?;
                    Some(&*buf)
                } else {
                    if let Some(rn) = routed_norm {
                        k.rms_norm_inplace(lat_reduced, rn, cfg.eps, m, exp_in_dim as u32)?;
                    }
                    if uses_act_q8(lu, t_n) {
                        quantize_act_rows(k, s, act_scratch_a, lat_reduced, t_n, exp_in_dim)?
                    } else {
                        None
                    }
                };
                let mut lu_tmp = None;
                repack.matmul(k, lu, moe_routed_part, lat_reduced, lu_act, SplitSrc::None, &mut lu_tmp, m)?;
                if let Some(fz) = NcFuseK::cached(s) {
                    // `d = shared_reduced + routed` in one launch (same `a + b` order as below).
                    let tail = dev_addr_f32(s, lat_reduced) + (t_n * exp_in_dim * 4) as u64;
                    let (d_ptr, r_ptr) = (dev_addr_f32(s, d_part), dev_addr_f32(s, moe_routed_part));
                    fz.add_raw(s, d_ptr, tail, r_ptr, (t_n * h) as u32)?;
                } else {
                    s.memcpy_dtod(&lat_reduced.slice(t_n * exp_in_dim..fold_len), &mut d_part.slice_mut(0..t_n * h))?;
                    k.add_assign(d_part, moe_routed_part, (t_n * h) as u32)?;
                }
                np_mark(s, NP_LAT_UP);
                return Ok(true);
            }
            // 4. All-reduce the tiny latent routed sum `[t_n * exp_in_dim]` across GPUs!
            nc_all_reduce(graph, gi, world, k, s, tp_events, lat_cells, acc, recv, (t_n * exp_in_dim) as u32, barrier)?;
            np_mark(s, NP_LAT_AR);

            // 5. `routed_norm` + row-parallel `latent_up_sh`, then add into `d_part` (`shared_part`)!
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let lat_reduced = unsafe { &mut *lat_cells[gi].get() };
            if let Some(lu_sh) = latent_up_sh {
                let sh_len = *latent_col_count;
                let mut lu_tmp = None;
                if world == 1
                    && sh_len == exp_in_dim
                    && routed_norm.is_some()
                    && uses_act_q8(lu_sh, t_n)
                    && exp_in_dim.is_multiple_of(32)
                {
                    let need = t_n * (exp_in_dim / 32) * 40;
                    if act_scratch_a.as_ref().is_none_or(|b| b.len() < need) {
                        *act_scratch_a = Some(s.alloc_zeros::<u8>(need)?);
                    }
                    let buf = act_scratch_a.as_mut().unwrap();
                    k.rms_norm_quantize_q8(
                        buf,
                        None,
                        lat_reduced,
                        routed_norm.as_ref().unwrap(),
                        cfg.eps,
                        m,
                        exp_in_dim as u32,
                    )?;
                    repack.matmul(
                        k,
                        lu_sh,
                        moe_routed_part,
                        lat_reduced,
                        Some(&*buf),
                        SplitSrc::None,
                        &mut lu_tmp,
                        m,
                    )?;
                } else {
                    if let Some(rn) = routed_norm {
                        k.rms_norm_inplace(lat_reduced, rn, cfg.eps, m, exp_in_dim as u32)?;
                    }
                    let lu_in = if world == 1 {
                        &*lat_reduced
                    } else {
                        k.strided_copy_rows(
                            moe_lat_slice,
                            lat_reduced,
                            m,
                            sh_len as u32,
                            exp_in_dim as u32,
                            *latent_col_start as u32,
                            sh_len as u32,
                            0,
                        )?;
                        &*moe_lat_slice
                    };
                    let lu_act = if uses_act_q8(lu_sh, t_n) {
                        quantize_act_rows(k, s, act_scratch_a, lu_in, t_n, sh_len)?
                    } else {
                        None
                    };
                    repack.matmul(k, lu_sh, moe_routed_part, lu_in, lu_act, SplitSrc::None, &mut lu_tmp, m)?;
                }
                k.add_assign(d_part, moe_routed_part, (t_n * h) as u32)?;
            } else {
                if let Some(rn) = routed_norm {
                    k.rms_norm_inplace(lat_reduced, rn, cfg.eps, m, exp_in_dim as u32)?;
                }
                if gi == 0 {
                    s.memcpy_dtod(&lat_reduced.slice(0..t_n * h), &mut moe_routed_part.slice_mut(0..t_n * h))?;
                    k.add_assign(d_part, moe_routed_part, (t_n * h) as u32)?;
                }
            }
            np_mark(s, NP_LAT_UP);
            Ok(false)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadMode {
    None,
    LastFull,
    LastGreedy,
    LastSampled,
    AllFull,
    AllGreedy,
    AllSampled,
}

enum WorkerHeadOut {
    None,
    LogitShard {
        rows: usize,
        data: Vec<f32>,
    },
    GreedyShard(Vec<(u32, f32)>),
    /// Per-row `(candidates_with_global_ids, gumbel_score)` from `sample_candidates_f32` on one TP rank.
    SampledShard(Vec<(SampleCandidates, f32)>),
}

/// Run `sample_candidates_f32` on `ws.logits[0..n_rows * vocab_sh]` for TP rank `gi`, copy back
/// only the `O(K)` candidate rows, and shift local shard token IDs into global vocabulary IDs.
#[allow(clippy::too_many_arguments)]
fn run_device_sample_head(
    k: &Kernels,
    s: &Arc<CudaStream>,
    ws: &mut NcGpuWorkspace,
    gi: usize,
    n_rows: usize,
    vocab_sh: usize,
    inv_t: &[f32],
    seeds: &[u64],
    kwant: u32,
) -> Result<Vec<(SampleCandidates, f32)>> {
    let cap = ws.cap_rows.max(n_rows);
    if ws.samp.as_ref().is_none_or(|b| b.inv_t.len() < n_rows) {
        ws.samp = Some(NcSampleBufs {
            out: s.alloc_zeros::<f32>(cap * SAMPLE_OUT_STRIDE)?,
            inv_t: s.alloc_zeros::<f32>(cap)?,
            seed: s.alloc_zeros::<u64>(cap)?,
            out_pin: PinnedHostD2h::new(s.context(), cap * SAMPLE_OUT_STRIDE * core::mem::size_of::<f32>()),
            rank_seeds_h: Vec::with_capacity(cap),
        });
    }
    let sb = ws.samp.as_mut().unwrap();
    sb.rank_seeds_h.clear();
    for &sd in &seeds[..n_rows] {
        sb.rank_seeds_h.push(shard_seed(sd, gi));
    }
    ws.pinned.upload_async(s, &inv_t[..n_rows], &mut sb.inv_t.slice_mut(0..n_rows))?;
    ws.pinned.upload_async(s, &sb.rank_seeds_h, &mut sb.seed.slice_mut(0..n_rows))?;
    k.sample_candidates(
        &mut sb.out,
        &ws.logits,
        &sb.inv_t,
        &sb.seed,
        n_rows as u32,
        vocab_sh as u32,
        vocab_sh as u32,
        kwant,
    )?;
    let words = n_rows * SAMPLE_OUT_STRIDE;
    let fallback_buf: Vec<f32>;
    let raw: &[f32] = if sb.out_pin.is_available() {
        sb.out_pin.copy_from_slice_async(s, &sb.out, 0, words, 0)?;
        s.synchronize()?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe { sb.out_pin.slice::<f32>(0, words) }
    } else {
        s.synchronize()?;
        fallback_buf = s.clone_dtoh(&sb.out.slice(0..words))?;
        &fallback_buf
    };
    let base = (gi * vocab_sh) as u32;
    let mut out = Vec::with_capacity(n_rows);
    for bi in 0..n_rows {
        let row = &raw[bi * SAMPLE_OUT_STRIDE..(bi + 1) * SAMPLE_OUT_STRIDE];
        let mut cand = parse_sample_row(row, vocab_sh);
        let gumbel_score = row[6];
        if base != 0 {
            cand.gumbel_token = cand.gumbel_token.wrapping_add(base);
            for id in &mut cand.ids {
                *id = id.wrapping_add(base);
            }
        }
        out.push((cand, gumbel_score));
    }
    Ok(out)
}

/// Merge TP-sharded candidate reductions via `tllm_core::device_sample::merge_shards` and decide
/// per row whether the candidates suffice (`StepOutput::Candidates` / `GreedyToken`) or whether
/// the full vocab row must be downloaded (`need_full`).
fn merge_sampled_shards(
    shards: Vec<WorkerHeadOut>,
    fast_greedy: &[bool],
    sampling: &[Option<DeviceSampling>],
    inv_t: &[f32],
) -> (Vec<Option<StepOutput>>, Vec<usize>) {
    let per_gpu: Vec<Vec<(SampleCandidates, f32)>> = shards
        .into_iter()
        .filter_map(|s| match s {
            WorkerHeadOut::SampledShard(v) => Some(v),
            _ => None,
        })
        .collect();
    let n_rows = per_gpu.first().map_or(0, Vec::len);
    let world = per_gpu.len();
    let mut out: Vec<Option<StepOutput>> = vec![None; n_rows];
    let mut need_full = Vec::new();
    for bi in 0..n_rows {
        let merged = if world == 1 {
            per_gpu[0][bi].0.clone()
        } else {
            let row_shards: Vec<SampleCandidates> = per_gpu.iter().map(|g| g[bi].0.clone()).collect();
            let row_scores: Vec<f32> = per_gpu.iter().map(|g| g[bi].1).collect();
            merge_shards(&row_shards, &row_scores, inv_t[bi])
        };
        if fast_greedy.get(bi).copied().unwrap_or(false) {
            if let Some(&tok) = merged.ids.first() {
                out[bi] = Some(StepOutput::Logits(StepLogits::GreedyToken(tok)));
            }
        } else if let Some(Some(rs)) = sampling.get(bi) {
            if sample_plan(&merged, rs).is_some() {
                out[bi] = Some(StepOutput::Candidates(Box::new(merged)));
            }
        }
        if out[bi].is_none() {
            need_full.push(bi);
        }
    }
    (out, need_full)
}

fn assemble_head_outputs(
    head_mode: HeadMode,
    vocab: usize,
    vocab_sh: usize,
    shards: Vec<WorkerHeadOut>,
) -> Vec<StepLogits> {
    match head_mode {
        HeadMode::None | HeadMode::LastSampled | HeadMode::AllSampled => Vec::new(),
        HeadMode::LastFull | HeadMode::AllFull => {
            let rows = shards
                .first()
                .map(|s| match s {
                    WorkerHeadOut::LogitShard { rows, .. } => *rows,
                    _ => 0,
                })
                .unwrap_or(0);
            let mut full: Vec<Vec<f32>> = (0..rows).map(|_| vec![0.0f32; vocab]).collect();
            for (gi, sh) in shards.into_iter().enumerate() {
                if let WorkerHeadOut::LogitShard { data, .. } = sh {
                    for (ri, fv) in full.iter_mut().enumerate() {
                        fv[gi * vocab_sh..(gi + 1) * vocab_sh]
                            .copy_from_slice(&data[ri * vocab_sh..(ri + 1) * vocab_sh]);
                    }
                }
            }
            full.into_iter().map(StepLogits::Full).collect()
        }
        HeadMode::LastGreedy | HeadMode::AllGreedy => {
            let rows = shards
                .first()
                .map(|s| match s {
                    WorkerHeadOut::GreedyShard(v) => v.len(),
                    _ => 0,
                })
                .unwrap_or(0);
            let mut best: Vec<(u32, f32)> = vec![(0u32, f32::NEG_INFINITY); rows];
            for sh in shards {
                if let WorkerHeadOut::GreedyShard(v) = sh {
                    for (ri, (gid, val)) in v.into_iter().enumerate() {
                        if val.total_cmp(&best[ri].1).is_gt() {
                            best[ri] = (gid, val);
                        }
                    }
                }
            }
            best.into_iter().map(|(gid, _)| StepLogits::GreedyToken(gid)).collect()
        }
    }
}

/// Slice `it.embed_overrides` onto sub-chunk `[c_start..c_end)`.
fn slice_overrides_for_subchunk(
    overrides: &[(usize, Arc<Vec<f32>>)],
    c_start: usize,
    c_end: usize,
    hidden: usize,
) -> Vec<(usize, Arc<Vec<f32>>)> {
    if overrides.is_empty() || hidden == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (off, emb) in overrides {
        if emb.len() == hidden {
            if *off >= c_start && *off < c_end {
                out.push((*off - c_start, emb.clone()));
            }
        } else if emb.len() > hidden && emb.len().is_multiple_of(hidden) {
            let n_soft = emb.len() / hidden;
            let s0 = (*off).max(c_start);
            let s1 = (*off + n_soft).min(c_end);
            for pos in s0..s1 {
                let src_idx = pos - *off;
                out.push((pos - c_start, Arc::new(emb[src_idx * hidden..(src_idx + 1) * hidden].to_vec())));
            }
        }
    }
    out
}

impl NemoChonkBackend {
    fn forward_subchunked(&mut self, it: &ForwardItem, want_greedy: bool) -> Result<Vec<StepLogits>> {
        let total = it.tokens.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let terminal_mode = if !it.need_logits {
            HeadMode::None
        } else if want_greedy {
            HeadMode::LastGreedy
        } else {
            HeadMode::LastFull
        };
        let chunk_sz = if self.pf_cap > 0 { self.pf_cap } else { prefill_subchunk() };
        if total <= chunk_sz {
            let (out, h0) = self.forward_item_core(it, terminal_mode)?;
            if !h0.is_empty() {
                let tail_start = it.start_pos + total - h0.len();
                self.record_mtp_hiddens(it.seq, tail_start, &h0);
            }
            return Ok(out);
        }

        let mut out = Vec::new();
        let mut c_start = 0usize;
        while c_start < total {
            let mut c_end = (c_start + chunk_sz).min(total);
            if c_end < total && total - c_end < MTP_TAIL_WARMUP && total > MTP_TAIL_WARMUP {
                let adjusted = total - MTP_TAIL_WARMUP;
                if adjusted > c_start {
                    c_end = adjusted;
                }
            }
            let is_last = c_end == total;
            let sub_mode = if is_last { terminal_mode } else { HeadMode::None };
            let sub_it = ForwardItem {
                seq: it.seq,
                tokens: it.tokens[c_start..c_end].to_vec(),
                start_pos: it.start_pos + c_start,
                block_table: it.block_table.clone(),
                need_logits: is_last && it.need_logits,
                embed_overrides: slice_overrides_for_subchunk(&it.embed_overrides, c_start, c_end, self.cfg.hidden),
            };
            let (mut rows, h0) = self.forward_item_core(&sub_it, sub_mode)?;
            if !h0.is_empty() {
                let sub_len = c_end - c_start;
                let tail_start = sub_it.start_pos + sub_len - h0.len();
                self.record_mtp_hiddens(it.seq, tail_start, &h0);
            }
            out.append(&mut rows);
            c_start = c_end;
        }
        Ok(out)
    }

    fn forward_item_core(&mut self, it: &ForwardItem, head_mode: HeadMode) -> Result<(Vec<StepLogits>, Vec<Vec<f32>>)> {
        let (shards, h0_rows) = self.forward_item_raw(it, head_mode, None)?;
        if head_mode == HeadMode::None {
            return Ok((Vec::new(), Vec::new()));
        }
        Ok((assemble_head_outputs(head_mode, self.cfg.vocab, self.vocab_sh, shards), h0_rows))
    }

    fn forward_item_core_sampled(
        &mut self,
        it: &ForwardItem,
        fast_greedy: bool,
        sampling: Option<DeviceSampling>,
    ) -> Result<StepOutput> {
        let inv_t = [sampling.map_or(1.0, |rs| rs.inv_temperature())];
        let seeds = [sampling.map_or(0, |rs| rs.seed)];
        let (shards, h0_rows) = self.forward_item_raw(it, HeadMode::LastSampled, Some((&inv_t, &seeds)))?;
        if !h0_rows.is_empty() {
            let tail_start = it.start_pos + it.tokens.len() - h0_rows.len();
            self.record_mtp_hiddens(it.seq, tail_start, &h0_rows);
        }
        let mut outs = self.finalize_sampled_outputs(shards, &[fast_greedy], &[sampling], &inv_t)?;
        Ok(outs.pop().expect("single sampled row"))
    }

    /// Merge TP-sharded `SampledShard` reductions and download full vocab logits ONLY for rows
    /// whose sampling filters the candidates could not prove.
    fn finalize_sampled_outputs(
        &mut self,
        shards: Vec<WorkerHeadOut>,
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
        inv_t: &[f32],
    ) -> Result<Vec<StepOutput>> {
        let (mut out, need_full) = merge_sampled_shards(shards, fast_greedy, sampling, inv_t);
        if !need_full.is_empty() {
            let vocab = self.cfg.vocab;
            let vocab_sh = self.vocab_sh;
            let ctxs_ref = &self.tp.ctxs;
            let streams_ref = &self.tp.streams;
            let ws_dm = DisjointMut::new(&mut self.ws);
            let need_ref = &need_full;
            let per_gpu_rows: Vec<Vec<Vec<f32>>> = self.tp.parallel_for(|gi| -> Result<Vec<Vec<f32>>> {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuCtxSetCurrent(ctxs_ref[gi].cu_ctx());
                }
                let s_g = &streams_ref[gi];
                // SAFETY: each concurrent worker rank `gi` owns its disjoint workspace.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let ws = unsafe { ws_dm.get(gi) };
                let mut rows = Vec::with_capacity(need_ref.len());
                for &bi in need_ref {
                    rows.push(s_g.clone_dtoh(&ws.logits.slice(bi * vocab_sh..(bi + 1) * vocab_sh))?);
                }
                Ok(rows)
            })?;
            for (j, &bi) in need_full.iter().enumerate() {
                let mut full = vec![0.0f32; vocab];
                for (gi, gpu_rows) in per_gpu_rows.iter().enumerate() {
                    full[gi * vocab_sh..(gi + 1) * vocab_sh].copy_from_slice(&gpu_rows[j]);
                }
                out[bi] = Some(StepOutput::Logits(if fast_greedy.get(bi).copied().unwrap_or(false) {
                    let best = full
                        .iter()
                        .copied()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0);
                    StepLogits::GreedyToken(best)
                } else {
                    StepLogits::Full(full)
                }));
            }
        }
        Ok(out.into_iter().map(|o| o.expect("every sampled row filled")).collect())
    }

    fn forward_item_raw(
        &mut self,
        it: &ForwardItem,
        head_mode: HeadMode,
        samp_args: Option<(&[f32], &[u64])>,
    ) -> Result<(Vec<WorkerHeadOut>, Vec<Vec<f32>>)> {
        let t_n = it.tokens.len();
        if t_n == 0 {
            return Ok((vec![], vec![]));
        }
        self.ensure_kv_allocated()?;
        for &tok in &it.tokens {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
        }
        if it.start_pos == 0 {
            self.seq_states.remove(&it.seq);
            self.saved_gpu_states.remove(&it.seq);
            self.pending_verify.remove(&it.seq);
            self.mtp_hiddens.remove(&it.seq);
            self.mtp_states.remove(&it.seq);
        }
        self.ensure_seq_state(it.seq)?;
        let btable = self.ensure_block_table(it.seq, it.start_pos + t_n, &it.block_table)?;

        let h = self.cfg.hidden;
        let hu = h as u32;
        let m = t_n as u32;
        let world = self.world;
        let vocab_sh = self.vocab_sh;
        let hc_cnt = self.cfg.hc_count;
        let lat_dim = self.cfg.moe_latent_size.max(h);
        let n_lin = self.linear_conv_dims.len();
        let capture_mtp = self.mtp.is_some() && head_mode != HeadMode::None;
        // Single-token decode: write main-model MTP hidden straight into GPU-resident
        // `MtpHead::h_ring` on every rank (zero D2H!) unless unconsumed prefill host hiddens exist.
        let single_ring_dst: Option<(usize, usize)> = if capture_mtp
            && t_n == 1
            && nc_mtp_dev_hiddens_enabled()
            && !self.mtp_hiddens.get(&it.seq).is_some_and(|q| !q.is_empty())
        {
            self.ensure_mtp_seq_state(it.seq)
                .filter(|st| st.exclusive_ring)
                .map(|st| (st.slot, st.ring_cursor % MTP_GPU_RING_ROWS))
        } else {
            None
        };
        let single_ring_flat: Option<usize> = single_ring_dst.map(|(sl, rr)| sl * MTP_GPU_RING_ROWS + rr);
        let capture_mtp_host = capture_mtp && single_ring_flat.is_none();

        let mut tmp_o_cells = Vec::new();
        let mut tmp_d_cells = Vec::new();
        let mut tmp_lat_cells = Vec::new();
        let use_pf_ws = t_n > MAX_WS_TOKENS
            && t_n <= self.pf_cap
            && self.pf_ws.len() == world
            && !matches!(head_mode, HeadMode::AllFull | HeadMode::AllGreedy);
        let (o_cells_ref, d_cells_ref, lat_cells_ref): (&[SyncCell], &[SyncCell], &[SyncCell]) = if t_n <= MAX_WS_TOKENS
        {
            (&self.ws_o_cells, &self.ws_d_cells, &self.ws_lat_cells)
        } else if use_pf_ws {
            (&self.pf_o_cells, &self.pf_d_cells, &self.pf_lat_cells)
        } else {
            for gi in 0..world {
                let s = &self.tp.streams[gi];
                tmp_o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
                tmp_d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
                tmp_lat_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * lat_dim)?));
            }
            (&tmp_o_cells, &tmp_d_cells, &tmp_lat_cells)
        };

        let slots_step = self.kv_pools[0].build_slots(&btable, it.start_pos, t_n)?;
        let seq_len_step = [(it.start_pos + t_n) as u32];
        let (cos_step, sin_step) = if self.cfg.rope_dim > 0 {
            let half = self.cfg.rope_dim / 2;
            let mut cos = vec![0.0f32; t_n * half];
            let mut sin = vec![0.0f32; t_n * half];
            for ti in 0..t_n {
                let p = (it.start_pos + ti) as f64;
                for pair in 0..half {
                    let freq = 1.0 / self.cfg.rope_base.powf((2 * pair) as f64 / self.cfg.rope_dim as f64);
                    let ang = p * freq;
                    cos[ti * half + pair] = ang.cos() as f32;
                    sin[ti * half + pair] = ang.sin() as f32;
                }
            }
            (cos, sin)
        } else {
            (Vec::new(), Vec::new())
        };

        let mut seq_st_vec = self.seq_states.remove(&it.seq).unwrap();
        let barrier = std::sync::Barrier::new(world);

        type WorkerItemRes = (WorkerHeadOut, Vec<Vec<f32>>);
        let barrier_ref = &barrier;
        let tp_events_ref = &*self.tp.events;
        let ctxs_ref = &self.tp.ctxs;
        let kernels_ref = &self.tp.kernels;
        let streams_ref = &self.tp.streams;
        let embd_ref = &self.token_embd;
        let embd_idx_ref = &self.embd_idx;
        let layers_ref = &self.layers;
        let ones_hv_ref = &self.ones_head_v;
        let out_norm_ref = &self.output_norm;
        let out_w_ref = &self.output;
        let cfg_ref = &self.cfg;
        let hc_head_ref = &self.hc_head_read;
        let btable_ref = &btable;
        let slots_ref = &slots_step;
        let sl1_ref = &seq_len_step;
        let cos_ref = &cos_step;
        let sin_ref = &sin_step;
        let ws_slice: &mut [NcGpuWorkspace] = if use_pf_ws { &mut self.pf_ws } else { &mut self.ws };
        let kv_dm = DisjointMut::new(&mut self.kv_pools);
        let idx_dm = DisjointMut::new(&mut self.dsa_idx_pools);
        let ws_dm = DisjointMut::new(ws_slice);
        let st_dm = DisjointMut::new(&mut seq_st_vec);
        let h_ring_dm = self.mtp.as_mut().map(|m| DisjointMut::new(&mut m.h_ring));
        let ov_prefill_only = !matches!(head_mode, HeadMode::AllFull | HeadMode::AllGreedy);

        let step_res: Result<Vec<WorkerItemRes>> = self.tp.parallel_for(|gi| -> Result<WorkerItemRes> {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctxs_ref[gi].cu_ctx());
            }
            // SAFETY: each concurrent worker rank `gi` owns its disjoint slot.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let kv_g = unsafe { kv_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let idx_g = unsafe { idx_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let ws_persist = unsafe { ws_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let st_g = unsafe { st_dm.get(gi) };
            let k_g = &kernels_ref[gi];
            let s_g = &streams_ref[gi];
            let emb_g = &embd_ref[embd_idx_ref[gi]];
            let layers_g = &layers_ref[gi];
            let ones_hv = &ones_hv_ref[gi];
            np_start(gi == 0, s_g);

            let mut overflow_ws = if t_n > ws_persist.cap_rows {
                Some(NcGpuWorkspace::allocate(s_g, cfg_ref, layers_g, world, vocab_sh, n_lin, t_n, ov_prefill_only)?)
            } else {
                None
            };
            let ws: &mut NcGpuWorkspace = overflow_ws.as_mut().unwrap_or(ws_persist);

            ws.pinned.upload_async(s_g, &it.tokens, &mut ws.ids.slice_mut(0..t_n))?;
            if !cos_ref.is_empty() {
                ws.pinned.upload_async(s_g, cos_ref, &mut ws.cos_dev.slice_mut(0..cos_ref.len()))?;
                ws.pinned.upload_async(s_g, sin_ref, &mut ws.sin_dev.slice_mut(0..sin_ref.len()))?;
            }
            ws.pinned.upload_async(s_g, slots_ref, &mut ws.slots_dev.slice_mut(0..t_n))?;
            if btable_ref.len() > ws.btable_dev.len() {
                ws.btable_dev = s_g.alloc_zeros::<u32>(btable_ref.len().next_power_of_two())?;
            }
            ws.pinned.upload_async(s_g, btable_ref, &mut ws.btable_dev.slice_mut(0..btable_ref.len()))?;
            if t_n == 1 {
                ws.pinned.upload_async(s_g, sl1_ref, &mut ws.seq_lens_dev.slice_mut(0..1))?;
            }

            emb_g.gather(k_g, &mut ws.x0, &ws.ids, m)?;
            for (off, emb_ov) in &it.embed_overrides {
                if *off < t_n && emb_ov.len() == h {
                    ws.pinned.upload_async(s_g, emb_ov.as_slice(), &mut ws.x0.slice_mut(off * h..(off + 1) * h))?;
                }
            }

            // The layer loop, run eagerly on the main stream or captured into this GPU's
            // single-token decode graph (`graph = true`, see `NcDecodeGraphs`).
            let run_layers = |k_g: &Kernels,
                              s_g: &Arc<CudaStream>,
                              graph: bool,
                              ws: &mut NcGpuWorkspace,
                              kv_g: &mut PagedKvPool,
                              idx_g: &mut Vec<CudaSlice<u8>>,
                              st_g: &mut GpuSeqLinearState|
             -> Result<()> {
                for sc_buf in ws.streams.iter_mut().take(hc_cnt) {
                    s_g.memcpy_dtod(&ws.x0.slice(0..t_n * h), &mut sc_buf.slice_mut(0..t_n * h))?;
                }
                for slot_l in ws.dsa_sel_lens.iter_mut().take(t_n) {
                    *slot_l = None;
                }
                ws.dsa_rows.ready = false;

                np_mark(s_g, NP_PRE);
                let mut entry_fused = HcFusedOut::default();
                for (il, lw) in layers_g.iter().enumerate() {
                    let mut sc_act_ready = entry_fused.act_b_done;
                    let has_shortcut = if let NcFfn::Moe { hc_moe_read: Some(mr), pre_exp_norm: Some(pn), .. } = &lw.ffn
                    {
                        if !entry_fused.read_done {
                            let need_act = t_n * (h / 32) * 40;
                            if t_n <= MAX_WS_TOKENS
                                && fused_hc_enabled()
                                && ws.streams.len() <= 4
                                && h.is_multiple_of(32)
                                && ws.act_sc.as_ref().is_some_and(|b| b.len() >= need_act)
                            {
                                let coef = hc_read_coef(mr, ws.streams.len());
                                k_g.nc_hc_read_norm_quant_q8(
                                    ws.act_sc.as_mut().unwrap(),
                                    Some(&mut ws.shortcut_buf),
                                    None,
                                    &ws.streams,
                                    &coef,
                                    pn,
                                    cfg_ref.eps,
                                    m,
                                    hu,
                                )?;
                                sc_act_ready = true;
                            } else {
                                wide_read_norm_gpu(
                                    k_g,
                                    s_g,
                                    &ws.streams,
                                    mr,
                                    &mut ws.read_buf,
                                    &mut ws.tmp,
                                    &mut ws.shortcut_buf,
                                    pn,
                                    cfg_ref.eps,
                                    t_n,
                                    h,
                                )?;
                            }
                        }
                        true
                    } else {
                        false
                    };

                    let mut act_norm_ready = entry_fused.act_a_done;
                    if !entry_fused.read_done {
                        let need_act = t_n * (h / 32) * 40;
                        if t_n <= MAX_WS_TOKENS
                            && fused_hc_enabled()
                            && ws.streams.len() <= 4
                            && h.is_multiple_of(32)
                            && ws.act_norm.as_ref().is_some_and(|b| b.len() >= need_act)
                        {
                            let coef = hc_read_coef(&lw.hc_attn.read, ws.streams.len());
                            k_g.nc_hc_read_norm_quant_q8(
                                ws.act_norm.as_mut().unwrap(),
                                Some(&mut ws.normed),
                                Some(&mut ws.read_buf),
                                &ws.streams,
                                &coef,
                                &lw.mixer_norm,
                                cfg_ref.eps,
                                m,
                                hu,
                            )?;
                            act_norm_ready = true;
                        } else {
                            wide_read_norm_gpu(
                                k_g,
                                s_g,
                                &ws.streams,
                                &lw.hc_attn.read,
                                &mut ws.read_buf,
                                &mut ws.tmp,
                                &mut ws.normed,
                                &lw.mixer_norm,
                                cfg_ref.eps,
                                t_n,
                                h,
                            )?;
                        }
                    }
                    let normed_act = if act_norm_ready {
                        ws.act_norm.as_ref()
                    } else if t_n <= MAX_WS_TOKENS {
                        quantize_act_rows(k_g, s_g, &mut ws.act_norm, &ws.normed, t_n, h)?
                    } else {
                        None
                    };
                    let mixer_needs_split = match &lw.mixer {
                        NcMixer::Gdp { wqkv_gate, w_ab, .. } => wqkv_gate.uses_split_q8(t_n) || w_ab.uses_split_q8(t_n),
                        NcMixer::Attention { wq, wk, wv, indexer, .. } => {
                            wq.uses_split_q8(t_n)
                                || wk.uses_split_q8(t_n)
                                || wv.uses_split_q8(t_n)
                                || indexer
                                    .as_ref()
                                    .is_some_and(|ix| ix.wk.uses_split_q8(t_n) || ix.proj.uses_split_q8(t_n))
                        }
                        NcMixer::LinearFallback { .. } => false,
                    };
                    let normed_split = mixer_needs_split && ws.repack.quantize_norm(k_g, &ws.normed, t_n, h)?;
                    entry_fused = HcFusedOut::default();

                    np_mark(s_g, NP_HC_READ);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let o_part = unsafe { &mut *o_cells_ref[gi].get() };
                    let swa = cfg_ref.is_swa.get(il).copied().unwrap_or(false);
                    let mix_sec = if matches!(lw.mixer, NcMixer::Attention { .. }) { NP_DSA } else { NP_GDP };
                    match &lw.mixer {
                        NcMixer::Gdp {
                            linear_slot,
                            nh_sh,
                            num_hh,
                            head_k,
                            head_v,
                            wqkv_gate,
                            w_ab,
                            conv_w,
                            conv_b,
                            a_neg_exp_dev,
                            dt_bias_dev,
                            ssm_norm,
                            wo,
                        } => {
                            exec_gdp_tokens(
                                k_g,
                                s_g,
                                cfg_ref,
                                ones_hv,
                                if t_n == 1 {
                                    &ws.batch_conv_ptrs[*linear_slot]
                                } else {
                                    &st_g.conv_ptr_devs[*linear_slot]
                                },
                                if t_n == 1 {
                                    &ws.batch_delta_ptrs[*linear_slot]
                                } else {
                                    &st_g.delta_ptr_devs[*linear_slot]
                                },
                                false,
                                None,
                                ws.fuse.as_deref(),
                                *nh_sh,
                                *num_hh,
                                *head_k,
                                *head_v,
                                wqkv_gate,
                                w_ab,
                                conv_w.as_ref(),
                                conv_b.as_ref(),
                                a_neg_exp_dev,
                                dt_bias_dev,
                                ssm_norm.as_ref(),
                                wo,
                                &ws.normed,
                                normed_act,
                                normed_split,
                                &mut ws.gdp_qkvg,
                                &mut ws.gdp_ab,
                                &mut ws.gdp_vout,
                                &mut ws.gdp_scratch,
                                &mut ws.act_a,
                                &mut ws.repack,
                                o_part,
                                t_n,
                            )?;
                        }
                        NcMixer::LinearFallback {
                            linear_slot,
                            nh_sh,
                            in_proj,
                            conv_w,
                            conv_b,
                            a_neg_exp,
                            dt_bias,
                            norm_w,
                            out_proj,
                        } => {
                            exec_linear_fallback(
                                k_g,
                                s_g,
                                cfg_ref,
                                st_g,
                                *linear_slot,
                                *nh_sh,
                                in_proj,
                                conv_w.as_ref(),
                                conv_b.as_ref(),
                                a_neg_exp,
                                dt_bias,
                                norm_w.as_ref(),
                                out_proj,
                                &ws.normed,
                                o_part,
                                &mut ws.repack,
                                t_n,
                            )?;
                        }
                        NcMixer::Attention { attn_slot, nqh_sh, nkvh_sh, wq, wk, wv, wo, q_norm, k_norm, indexer } => {
                            exec_dsa_attention_single(
                                k_g,
                                s_g,
                                cfg_ref,
                                kv_g,
                                idx_g,
                                *attn_slot,
                                *nqh_sh,
                                *nkvh_sh,
                                wq,
                                wk,
                                wv,
                                wo,
                                q_norm.as_ref(),
                                k_norm.as_ref(),
                                indexer.as_ref(),
                                swa,
                                &ws.normed,
                                normed_act,
                                normed_split,
                                &mut ws.attn_q,
                                &mut ws.attn_k,
                                &mut ws.attn_v,
                                &mut ws.attn_out,
                                &mut ws.cos_dev,
                                &mut ws.sin_dev,
                                &mut ws.slots_dev,
                                &mut ws.seq_lens_dev,
                                &mut ws.btable_dev,
                                &mut ws.idx_k_raw,
                                &mut ws.idx_k_norm,
                                &mut ws.idx_q_in,
                                &mut ws.idx_q_all,
                                &mut ws.idx_w_dev,
                                &mut ws.idx_scores,
                                &mut ws.dsa_sel_bufs,
                                &mut ws.dsa_sel_lens,
                                &mut ws.dsa_rows,
                                &mut ws.q_one,
                                &mut ws.a_one,
                                &mut ws.act_a,
                                &mut ws.repack,
                                o_part,
                                it.start_pos,
                                t_n,
                                btable_ref,
                            )?;
                        }
                    }
                    np_mark(s_g, mix_sec);

                    nc_all_reduce(
                        graph,
                        gi,
                        world,
                        k_g,
                        s_g,
                        tp_events_ref,
                        o_cells_ref,
                        &mut ws.acc,
                        &mut ws.recv,
                        (t_n * h) as u32,
                        barrier_ref,
                    )?;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let o_reduced = unsafe { &*o_cells_ref[gi].get() };
                    // Fused: hc write + the readout(s) consuming it (`nc_fuse2.rs`).
                    let mix_next = match (&lw.ffn, &lw.ffn_norm) {
                        (NcFfn::None, _) => layers_g.get(il + 1).map(layer_entry_reads),
                        (_, Some(fnw)) => Some(HcNextReads { a: (lw.hc_ffn.read.as_slice(), fnw), b: None }),
                        _ => None,
                    };
                    let mix_fused =
                        hc_write_fused(k_g, s_g, ws, o_reduced, &lw.hc_attn, mix_next, cfg_ref.eps, t_n, h)?;
                    if matches!(lw.ffn, NcFfn::None) {
                        entry_fused = mix_fused;
                    }
                    np_mark(s_g, NP_MIX_AR);

                    if !matches!(lw.ffn, NcFfn::None) {
                        if let Some(fnw) = &lw.ffn_norm {
                            if !mix_fused.read_done {
                                wide_read_norm_gpu(
                                    k_g,
                                    s_g,
                                    &ws.streams,
                                    &lw.hc_ffn.read,
                                    &mut ws.read_buf,
                                    &mut ws.tmp,
                                    &mut ws.normed,
                                    fnw,
                                    cfg_ref.eps,
                                    t_n,
                                    h,
                                )?;
                            }
                        } else {
                            wide_read_gpu(
                                k_g,
                                s_g,
                                &ws.streams,
                                &lw.hc_ffn.read,
                                &mut ws.read_buf,
                                &mut ws.tmp,
                                t_n * h,
                            )?;
                            s_g.memcpy_dtod(&ws.read_buf.slice(0..t_n * h), &mut ws.normed.slice_mut(0..t_n * h))?;
                        }
                        let ffn_norm_act = mix_fused.act_a_done.then_some(ws.act_norm.as_ref()).flatten();
                        let (sc_ref, sc_act_in) = if has_shortcut {
                            (&ws.shortcut_buf, sc_act_ready.then_some(ws.act_sc.as_ref()).flatten())
                        } else {
                            (&ws.normed, ffn_norm_act)
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let d_part = unsafe { &mut *d_cells_ref[gi].get() };
                        np_mark(s_g, NP_HC_READ);
                        let ffn_reduced = exec_ffn_shard(
                            gi,
                            world,
                            k_g,
                            s_g,
                            tp_events_ref,
                            cfg_ref,
                            &lw.ffn,
                            &ws.normed,
                            ffn_norm_act,
                            sc_ref,
                            sc_act_in,
                            d_part,
                            lat_cells_ref,
                            &mut ws.acc,
                            &mut ws.recv,
                            &mut ws.ffn_inter,
                            &mut ws.ffn_up,
                            &mut ws.moe_r_logits,
                            &mut ws.moe_z_lat,
                            &mut ws.moe_z_lat_act,
                            &mut ws.moe_top_ids,
                            &mut ws.moe_top_w,
                            &mut ws.moe_exp_counts,
                            &mut ws.moe_exp_pairs,
                            &mut ws.moe_active,
                            &mut ws.moe_n_active,
                            &mut ws.moe_inter,
                            &mut ws.moe_inter_act,
                            &mut ws.moe_lat_slice,
                            &mut ws.moe_routed_part,
                            &mut ws.act_a,
                            &mut ws.act_b,
                            &mut ws.repack,
                            barrier_ref,
                            t_n,
                            graph,
                        )?;
                        if !ffn_reduced {
                            nc_all_reduce(
                                graph,
                                gi,
                                world,
                                k_g,
                                s_g,
                                tp_events_ref,
                                d_cells_ref,
                                &mut ws.acc,
                                &mut ws.recv,
                                (t_n * h) as u32,
                                barrier_ref,
                            )?;
                        }
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let d_reduced = unsafe { &*d_cells_ref[gi].get() };
                        entry_fused = hc_write_fused(
                            k_g,
                            s_g,
                            ws,
                            d_reduced,
                            &lw.hc_ffn,
                            layers_g.get(il + 1).map(layer_entry_reads),
                            cfg_ref.eps,
                            t_n,
                            h,
                        )?;
                        np_mark(s_g, NP_FFN_AR);
                    }
                }
                Ok(())
            };

            if t_n == 1 {
                // Single-token GDP reads its state pointers from the workspace's fixed
                // tables (graph-replayable); re-upload only when the sequence changes.
                let mut want = Vec::with_capacity(2 * n_lin);
                for sl in 0..n_lin {
                    want.push(st_g.conv_addrs[sl]);
                    want.push(st_g.delta_addrs[sl]);
                }
                if ws.single_ptrs != want {
                    ws.batch_ptrs.clear();
                    for sl in 0..n_lin {
                        ws.pinned.upload_async(
                            s_g,
                            &want[2 * sl..2 * sl + 1],
                            &mut ws.batch_conv_ptrs[sl].slice_mut(0..1),
                        )?;
                        ws.pinned.upload_async(
                            s_g,
                            &want[2 * sl + 1..2 * sl + 2],
                            &mut ws.batch_delta_ptrs[sl].slice_mut(0..1),
                        )?;
                    }
                    ws.single_ptrs = want;
                }
            }
            let key = (t_n == 1 && nc_graph_enabled() && fused_hc_enabled() && !nc_prof_enabled())
                .then(|| nc_graph_key(cfg_ref, layers_g, it.start_pos + 1, btable_ref.len(), kv_g.block_size));
            let mut cap = if key.is_some() { ws.graph.take() } else { None };
            let mut ran = false;
            if let (Some(cg), Some(key)) = (cap.as_mut(), key) {
                let fp = nc_graph_fingerprint(ws, kv_g, idx_g);
                if fp != cg.fingerprint {
                    cg.graphs.clear();
                    cg.warm.clear();
                    cg.batch_graphs.clear();
                    cg.batch_warm.clear();
                    cg.fingerprint = fp;
                }
                let mut failed = false;
                if !cg.graphs.contains_key(&key) && cg.warm.contains(&key) {
                    cg.s.join(s_g)?;
                    cg.s.begin_capture(cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                    let r = run_layers(&cg.k, &cg.s, true, ws, kv_g, idx_g, st_g);
                    let g = cg.s.end_capture(cu::CUgraphInstantiate_flags(0));
                    let g = match g {
                        Ok(Some(g)) => g.upload().map(|()| Some(g)),
                        other => other,
                    };
                    if world > 1 {
                        // Ranks capture on the same step (identical launch sequence).
                        // Hold every rank until all graphs are instantiated and
                        // uploaded: a peer already spinning in a replayed all-reduce
                        // must not wait on a rank whose upload needs its device idle
                        // (co-located ranks share one device).
                        barrier_ref.wait();
                    }
                    match (r, g) {
                        (Ok(()), Ok(Some(g))) => {
                            let mut n_nodes = 0usize;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            unsafe {
                                let _ = cu::cuGraphGetNodes(g.cu_graph(), std::ptr::null_mut(), &mut n_nodes);
                            }
                            cg.last_nodes = n_nodes;
                            if gi == 0 {
                                tracing::info!(
                                    "NemoChonk decode graph captured: key {key:?}, {n_nodes} nodes \
                                                 (kernels + memcpys per token per GPU), {} cached",
                                    cg.graphs.len() + 1
                                );
                            }
                            cg.graphs.insert(key, SendGraph(g));
                        }
                        (r, g) => {
                            tracing::warn!(
                                gpu = gi,
                                layers = ?r.err(),
                                capture = ?g.err(),
                                "NemoChonk decode graph capture failed; all GPUs fall back to eager launches"
                            );
                            NC_GRAPH_BROKEN.store(true, std::sync::atomic::Ordering::Relaxed);
                            failed = true;
                        }
                    }
                }
                if failed {
                    cap = None;
                } else if let Some(g) = cg.graphs.get(&key) {
                    // Launch straight onto the worker stream (no cross-stream event
                    // hand-off): a blocked event wait on one rank's stream can alias a
                    // hardware queue with a co-located peer's graph and deadlock the
                    // spin all-reduce.
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    unsafe { cu::cuGraphLaunch(g.0.cu_graph_exec(), s_g.cu_stream()) }.result()?;
                    ran = true;
                }
            }
            if !ran {
                run_layers(k_g, s_g, false, ws, kv_g, idx_g, st_g)?;
                if let (Some(cg), Some(key)) = (cap.as_mut(), key) {
                    // Lazily grown scratch is now sized for this key: capture next time.
                    let fp = nc_graph_fingerprint(ws, kv_g, idx_g);
                    if fp != cg.fingerprint {
                        cg.graphs.clear();
                        cg.warm.clear();
                        cg.batch_graphs.clear();
                        cg.batch_warm.clear();
                        cg.fingerprint = fp;
                    }
                    cg.warm.insert(key);
                }
            }
            if key.is_some() {
                ws.graph = cap;
            }

            st_g.pos = it.start_pos + t_n;

            if head_mode == HeadMode::None {
                s_g.synchronize()?;
                np_finish(t_n, "item");
                return Ok((WorkerHeadOut::None, Vec::new()));
            }

            let mut captured_h0 = Vec::new();
            let kwant = nc_device_sample_kwant();
            let head_out = match head_mode {
                HeadMode::None | HeadMode::AllSampled => unreachable!(),
                HeadMode::AllFull | HeadMode::AllGreedy => {
                    let want_lm_act = uses_act_q8(&out_w_ref[gi], t_n);
                    let need_act = t_n * (h / 32) * 40;
                    let lm_act = if want_lm_act
                        && fused_hc_enabled()
                        && ws.streams.len() <= 4
                        && h.is_multiple_of(32)
                        && ws.act_norm.as_ref().is_some_and(|b| b.len() >= need_act)
                    {
                        let coef = hc_read_coef(hc_head_ref, ws.streams.len());
                        k_g.nc_hc_read_norm_quant_q8(
                            ws.act_norm.as_mut().unwrap(),
                            Some(&mut ws.normed),
                            Some(&mut ws.read_buf),
                            &ws.streams,
                            &coef,
                            &out_norm_ref[gi],
                            cfg_ref.eps,
                            m,
                            hu,
                        )?;
                        ws.act_norm.as_ref()
                    } else {
                        wide_read_norm_gpu(
                            k_g,
                            s_g,
                            &ws.streams,
                            hc_head_ref,
                            &mut ws.read_buf,
                            &mut ws.tmp,
                            &mut ws.normed,
                            &out_norm_ref[gi],
                            cfg_ref.eps,
                            t_n,
                            h,
                        )?;
                        if want_lm_act {
                            quantize_act_rows(k_g, s_g, &mut ws.act_norm, &ws.normed, t_n, h)?
                        } else {
                            None
                        }
                    };
                    if let (Some(flat_idx), Some(hr_dm)) = (single_ring_flat, h_ring_dm.as_ref()) {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let hr_g = unsafe { hr_dm.get(gi) };
                        s_g.memcpy_dtod(
                            &ws.read_buf.slice(0..h),
                            &mut hr_g.slice_mut(flat_idx * h..(flat_idx + 1) * h),
                        )?;
                    } else if gi == 0 && capture_mtp_host {
                        let host_all = s_g.clone_dtoh(&ws.read_buf.slice(0..t_n * h))?;
                        captured_h0 = (0..t_n).map(|ti| host_all[ti * h..(ti + 1) * h].to_vec()).collect();
                    }
                    ws.repack.matmul(
                        k_g,
                        &out_w_ref[gi],
                        &mut ws.logits,
                        &ws.normed,
                        lm_act,
                        SplitSrc::None,
                        &mut ws.act_a,
                        m,
                    )?;
                    if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                        k_g.scale(&mut ws.logits, cfg_ref.logit_scale, (t_n * vocab_sh) as u32)?;
                    }
                    if cfg_ref.final_softcap > 0.0 {
                        k_g.softcap(&mut ws.logits, cfg_ref.final_softcap, (t_n * vocab_sh) as u32)?;
                    }
                    if head_mode == HeadMode::AllGreedy {
                        k_g.argmax_rows_val(
                            &mut ws.best_ids,
                            Some(&mut ws.best_vals),
                            &ws.logits,
                            m,
                            vocab_sh as u32,
                            (gi * vocab_sh) as u32,
                        )?;
                        let gids = s_g.clone_dtoh(&ws.best_ids.slice(0..t_n))?;
                        let vals = s_g.clone_dtoh(&ws.best_vals.slice(0..t_n))?;
                        WorkerHeadOut::GreedyShard((0..t_n).map(|ri| (gids[ri], vals[ri])).collect())
                    } else {
                        let part = s_g.clone_dtoh(&ws.logits.slice(0..t_n * vocab_sh))?;
                        WorkerHeadOut::LogitShard { rows: t_n, data: part }
                    }
                }
                HeadMode::LastFull | HeadMode::LastGreedy | HeadMode::LastSampled => {
                    // t_n == 1: the head's own readout of the last row IS the MTP hidden; read it
                    // back after the head is enqueued instead of syncing before it.
                    if gi == 0 && capture_mtp_host && t_n > 1 {
                        let tail_n = t_n.min(MTP_TAIL_WARMUP).min(ws.last_x.len() / h.max(1)).max(1);
                        let tail_off = (t_n - tail_n) * h;
                        wide_read_range_gpu(
                            k_g,
                            s_g,
                            &ws.streams,
                            hc_head_ref,
                            &mut ws.last_x,
                            &mut ws.last_tmp,
                            tail_off,
                            tail_n * h,
                        )?;
                        let host_tail = s_g.clone_dtoh(&ws.last_x.slice(0..tail_n * h))?;
                        captured_h0 = (0..tail_n).map(|ti| host_tail[ti * h..(ti + 1) * h].to_vec()).collect();
                    }
                    wide_read_range_gpu(
                        k_g,
                        s_g,
                        &ws.streams,
                        hc_head_ref,
                        &mut ws.last_x,
                        &mut ws.last_tmp,
                        (t_n - 1) * h,
                        h,
                    )?;
                    if let (Some(flat_idx), Some(hr_dm)) = (single_ring_flat, h_ring_dm.as_ref()) {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let hr_g = unsafe { hr_dm.get(gi) };
                        s_g.memcpy_dtod(&ws.last_x.slice(0..h), &mut hr_g.slice_mut(flat_idx * h..(flat_idx + 1) * h))?;
                    }
                    let lm_act = if out_w_ref[gi].uses_dp4a() && h.is_multiple_of(32) {
                        let need = (h / 32) * 40;
                        if ws.act_norm.as_ref().is_none_or(|b| b.len() < need) {
                            ws.act_norm = Some(s_g.alloc_zeros::<u8>(need)?);
                        }
                        k_g.rms_norm_quantize_q8(
                            ws.act_norm.as_mut().unwrap(),
                            Some(&mut ws.last_n),
                            &ws.last_x,
                            &out_norm_ref[gi],
                            cfg_ref.eps,
                            1,
                            hu,
                        )?;
                        ws.act_norm.as_ref()
                    } else {
                        k_g.rms_norm(&mut ws.last_n, &ws.last_x, &out_norm_ref[gi], cfg_ref.eps, 1, hu)?;
                        if out_w_ref[gi].uses_dp4a() {
                            quantize_act_rows(k_g, s_g, &mut ws.act_norm, &ws.last_n, 1, h)?
                        } else {
                            None
                        }
                    };
                    ws.repack.matmul(
                        k_g,
                        &out_w_ref[gi],
                        &mut ws.logits,
                        &ws.last_n,
                        lm_act,
                        SplitSrc::None,
                        &mut ws.act_a,
                        1,
                    )?;
                    if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                        k_g.scale(&mut ws.logits, cfg_ref.logit_scale, vocab_sh as u32)?;
                    }
                    if cfg_ref.final_softcap > 0.0 {
                        k_g.softcap(&mut ws.logits, cfg_ref.final_softcap, vocab_sh as u32)?;
                    }
                    if head_mode == HeadMode::LastGreedy {
                        k_g.argmax_rows_val(
                            &mut ws.best_ids,
                            Some(&mut ws.best_vals),
                            &ws.logits,
                            1,
                            vocab_sh as u32,
                            (gi * vocab_sh) as u32,
                        )?;
                    }
                    if head_mode == HeadMode::LastSampled {
                        let (inv_t_r, seeds_r) = samp_args.expect("LastSampled needs samp_args");
                        let cands = run_device_sample_head(k_g, s_g, ws, gi, 1, vocab_sh, inv_t_r, seeds_r, kwant)?;
                        if gi == 0 && capture_mtp_host && t_n == 1 {
                            captured_h0 = vec![s_g.clone_dtoh(&ws.last_x.slice(0..h))?];
                        }
                        WorkerHeadOut::SampledShard(cands)
                    } else {
                        if gi == 0 && capture_mtp_host && t_n == 1 {
                            captured_h0 = vec![s_g.clone_dtoh(&ws.last_x.slice(0..h))?];
                        }
                        if head_mode == HeadMode::LastGreedy {
                            let gid = s_g.clone_dtoh(&ws.best_ids.slice(0..1))?[0];
                            let val = s_g.clone_dtoh(&ws.best_vals.slice(0..1))?[0];
                            WorkerHeadOut::GreedyShard(vec![(gid, val)])
                        } else {
                            let part = s_g.clone_dtoh(&ws.logits.slice(0..vocab_sh))?;
                            WorkerHeadOut::LogitShard { rows: 1, data: part }
                        }
                    }
                }
            };
            np_mark(s_g, NP_HEAD);
            np_finish(t_n, "item");
            Ok((head_out, captured_h0))
        });

        self.seq_states.insert(it.seq, seq_st_vec);
        let worker_outs = step_res?;
        if let Some((_, rr)) = single_ring_dst {
            if let Some(st) = self.mtp_states.get_mut(&it.seq) {
                st.ring_cursor = (rr + 1) % MTP_GPU_RING_ROWS;
            }
            self.record_mtp_ring_rows(it.seq, &[(it.start_pos, rr)]);
        }
        if head_mode == HeadMode::None {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut shards = Vec::with_capacity(world);
        let mut h0_rows = Vec::new();
        for (gi, (sh, h_cap)) in worker_outs.into_iter().enumerate() {
            if gi == 0 {
                h0_rows = h_cap;
            }
            shards.push(sh);
        }
        Ok((shards, h0_rows))
    }

    /// Multi-sequence continuous-batching decode (`m = B` single-token decodes across all `W` GPUs):
    /// reads all dense, attention, router, shared-expert, and grouped active routed-expert weights ONCE!
    fn forward_batched_impl(&mut self, items: &[ForwardItem], head_mode: HeadMode) -> Result<Vec<StepLogits>> {
        Ok(self.forward_rows_impl(items, head_mode, RowsMode::BatchDecode)?.0)
    }

    /// Multi-sequence continuous-batching decode with exact TP-sharded on-device sampling.
    fn forward_batched_sampled(
        &mut self,
        items: &[ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        if items.len() > MAX_WS_TOKENS {
            let mut all = Vec::with_capacity(items.len());
            let mut off = 0usize;
            while off < items.len() {
                let end = (off + MAX_WS_TOKENS).min(items.len());
                all.extend(self.forward_batched_sampled(
                    &items[off..end],
                    &fast_greedy[off..end],
                    &sampling[off..end],
                )?);
                off = end;
            }
            return Ok(all);
        }
        let b_n = items.len();
        let inv_t: Vec<f32> =
            (0..b_n).map(|bi| sampling.get(bi).and_then(|s| *s).map_or(1.0, |rs| rs.inv_temperature())).collect();
        let seeds: Vec<u64> = (0..b_n).map(|bi| sampling.get(bi).and_then(|s| *s).map_or(0, |rs| rs.seed)).collect();
        let (shards, _, _) =
            self.forward_rows_raw(items, HeadMode::AllSampled, RowsMode::BatchDecode, Some((&inv_t, &seeds)))?;
        self.finalize_sampled_outputs(shards, fast_greedy, sampling, &inv_t)
    }

    /// Whether this model's layers support the unified batched row loop (`BatchDecode` / `VerifySnap`):
    /// no `LinearFallback`, no `Tiered` experts, and (when sparse DSA is enabled) no SWA + row kernels OK.
    fn batch_rows_model_ok(&self) -> bool {
        let world = self.world;
        !self.layers[0].iter().enumerate().any(|(il, lw)| {
            matches!(lw.mixer, NcMixer::LinearFallback { .. })
                || (self.cfg.sparse_topk > 0
                    && matches!(lw.mixer, NcMixer::Attention { .. })
                    && (self.cfg.is_swa.get(il).copied().unwrap_or(false)
                        || !dsa_batched_enabled()
                        || !Kernels::dsa_rows_supported(
                            self.cfg.indexer_heads.max(1) as u32,
                            self.cfg.indexer_dim as u32,
                            (self.cfg.n_q_heads / world.max(1)) as u32,
                            1,
                            self.cfg.head_dim as u32,
                        )))
                || matches!(lw.ffn, NcFfn::Moe { experts: NcExperts::Tiered(_) | NcExperts::TieredUnified { .. }, .. })
        })
    }

    /// Whether the `m = B` batched layer loop is graph-capturable for this model.
    fn batch_graph_model_ok(&self) -> bool {
        nc_batch_graph_enabled() && fused_hc_enabled() && !nc_prof_enabled() && self.batch_rows_model_ok()
    }

    /// `t_n` consecutive tokens of one sequence (legacy spec verify / post-reject replay) can run
    /// through the CUDA-graphed `m = t_n` row loop (`forward_rows_impl` with `RowsMode::SameSeq`).
    fn verify_graph_ok(&self, t_n: usize) -> bool {
        nc_verify_graph_enabled()
            && (1..=MAX_WS_TOKENS).contains(&t_n)
            && t_n <= moe_gemv_max()
            && self.ws.first().is_some_and(|w| w.graph.is_some())
            && self.batch_graph_model_ok()
    }

    /// Legacy spec verify / replay of `tokens` (one sequence, positions `start_pos..`) through the
    /// graphed row loop (`TLLM_NC_MTP_NO_REPLAY=0` fallback).
    fn forward_same_seq(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
        head_mode: HeadMode,
        ctl: SameSeqCtl,
    ) -> Result<(Vec<StepLogits>, Vec<Vec<f32>>)> {
        let items: Vec<ForwardItem> = tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| ForwardItem {
                seq,
                tokens: vec![t],
                start_pos: start_pos + i,
                block_table: Vec::new(),
                need_logits: head_mode != HeadMode::None,
                embed_overrides: vec![],
            })
            .collect();
        let bt = self.ensure_block_table(seq, start_pos + tokens.len(), block_table)?;
        let (out, hids, _) = self.forward_rows_impl(&items, head_mode, RowsMode::SameSeq { ctl, bt })?;
        Ok((out, hids))
    }

    /// Single-pass batched speculative verify (`B >= 1` sequences, each `1..=K+1` tokens,
    /// `sum <= MAX_WS_TOKENS`) with per-token GDP verify snapshots (zero full-model replay!).
    fn verify_batch_snap(&mut self, items: &[ForwardItem], head_mode: HeadMode) -> Result<Vec<Vec<StepLogits>>> {
        let mut row_starts = Vec::with_capacity(items.len() + 1);
        row_starts.push(0u32);
        let mut bts = Vec::with_capacity(items.len());
        self.ensure_kv_allocated()?;
        for it in items {
            self.ensure_seq_state(it.seq)?;
            let bt = self.ensure_block_table(it.seq, it.start_pos + it.tokens.len(), &it.block_table)?;
            bts.push(bt);
            row_starts.push(*row_starts.last().unwrap() + it.tokens.len() as u32);
        }
        self.verify_epoch = self.verify_epoch.wrapping_add(1);
        let epoch = self.verify_epoch;
        let (all_logits, all_hiddens, all_ring_rows) =
            self.forward_rows_impl(items, head_mode, RowsMode::VerifySnap { row_starts: row_starts.clone() })?;
        let mut out = Vec::with_capacity(items.len());
        let mut logit_iter = all_logits.into_iter();
        let mut hid_iter = all_hiddens.into_iter();
        let mut ring_iter = all_ring_rows.into_iter();
        let has_hids = hid_iter.len() == *row_starts.last().unwrap() as usize;
        for (si, it) in items.iter().enumerate() {
            let r0 = row_starts[si] as usize;
            let len = it.tokens.len();
            let item_logits: Vec<StepLogits> = logit_iter.by_ref().take(len).collect();
            let item_hids: Vec<Vec<f32>> = if has_hids { hid_iter.by_ref().take(len).collect() } else { Vec::new() };
            let item_ring: Vec<(usize, usize)> = ring_iter.next().unwrap_or_default();
            self.pending_verify.insert(
                it.seq,
                PendingVerify {
                    start_pos: it.start_pos,
                    tokens: it.tokens.clone(),
                    block_table: bts[si].clone(),
                    hiddens_0: item_hids,
                    snap: Some((epoch, r0)),
                    ring_rows: item_ring,
                },
            );
            out.push(item_logits);
        }
        Ok(out)
    }

    #[allow(clippy::type_complexity)]
    fn forward_rows_impl(
        &mut self,
        items: &[ForwardItem],
        head_mode: HeadMode,
        mode: RowsMode,
    ) -> Result<(Vec<StepLogits>, Vec<Vec<f32>>, Vec<Vec<(usize, usize)>>)> {
        if matches!(mode, RowsMode::BatchDecode) && items.len() > MAX_WS_TOKENS {
            let mut all = Vec::with_capacity(items.len());
            let mut off = 0usize;
            while off < items.len() {
                let end = (off + MAX_WS_TOKENS).min(items.len());
                all.extend(self.forward_batched_impl(&items[off..end], head_mode)?);
                off = end;
            }
            return Ok((all, Vec::new(), Vec::new()));
        }
        let (shards, hids, ring_rows) = self.forward_rows_raw(items, head_mode, mode, None)?;
        if head_mode == HeadMode::None {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        Ok((assemble_head_outputs(head_mode, self.cfg.vocab, self.vocab_sh, shards), hids, ring_rows))
    }

    /// Unified multi-row forward (`BatchDecode`, legacy `SameSeq`, or `VerifySnap`).
    #[allow(clippy::type_complexity)]
    fn forward_rows_raw(
        &mut self,
        items: &[ForwardItem],
        head_mode: HeadMode,
        mode: RowsMode,
        samp_args: Option<(&[f32], &[u64])>,
    ) -> Result<(Vec<WorkerHeadOut>, Vec<Vec<f32>>, Vec<Vec<(usize, usize)>>)> {
        let (ss_ctl, ss_bt, row_starts_vec, mode_tag) = match mode {
            RowsMode::BatchDecode => (None, None, Vec::new(), 0u8),
            RowsMode::SameSeq { ctl, bt } => (Some(ctl), Some(bt), Vec::new(), 1u8),
            RowsMode::VerifySnap { row_starts } => (None, None, row_starts, 2u8),
        };
        let is_ss = ss_ctl.is_some();
        let is_verify_snap = mode_tag == 2;
        if is_ss && !self.batch_graph_model_ok() {
            bail!("same-seq row forward needs the graph-capturable batched layer loop");
        }
        if is_verify_snap && !self.batch_rows_model_ok() {
            bail!("verify-snap row forward needs the batched layer loop");
        }

        self.ensure_kv_allocated()?;
        let n_seqs = if is_ss { 1 } else { items.len() };
        let b_n = if is_verify_snap { *row_starts_vec.last().unwrap_or(&0) as usize } else { items.len() };
        if b_n == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let h = self.cfg.hidden;
        let m = b_n as u32;
        let world = self.world;
        let vocab_sh = self.vocab_sh;
        let hc_cnt = self.cfg.hc_count;
        let n_lin = self.linear_conv_dims.len();
        let conv_hist = self.cfg.ssm_conv_kernel.saturating_sub(1);
        let capture_mtp = self.mtp.is_some() && head_mode != HeadMode::None;

        // Device-resident MTP hidden ring (`MtpHead::h_ring`): scatter `ws.read_buf` rows directly
        // into `h_ring` on every GPU in ONE `nc_mtp_scatter_h_f32` launch, eliminating host D2H!
        let mut ring_dst_flat: Vec<u32> = Vec::new();
        let mut per_seq_ring_rows: Vec<Vec<(usize, usize)>> = Vec::new();
        let can_gpu_ring = capture_mtp
            && !is_ss
            && nc_mtp_dev_hiddens_enabled()
            && self.ws.iter().all(|w| w.fuse.as_ref().is_some_and(|f| f.mtp_scatter_h.is_some()))
            && items.iter().all(|it| {
                it.tokens.len() <= MTP_GPU_RING_ROWS && !self.mtp_hiddens.get(&it.seq).is_some_and(|q| !q.is_empty())
            });
        if can_gpu_ring {
            let mut all_ok = true;
            for it in items {
                if self.ensure_mtp_seq_state(it.seq).is_none_or(|st| !st.exclusive_ring) {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                ring_dst_flat.reserve(b_n);
                per_seq_ring_rows.reserve(items.len());
                for it in items {
                    let st = self.mtp_states.get(&it.seq).unwrap();
                    let slot = st.slot;
                    let cur = st.ring_cursor;
                    let mut seq_rr = Vec::with_capacity(it.tokens.len());
                    for t in 0..it.tokens.len() {
                        let rr = (cur + t) % MTP_GPU_RING_ROWS;
                        ring_dst_flat.push((slot * MTP_GPU_RING_ROWS + rr) as u32);
                        seq_rr.push((it.start_pos + t, rr));
                    }
                    per_seq_ring_rows.push(seq_rr);
                }
            }
        }
        let use_gpu_ring = ring_dst_flat.len() == b_n && !ring_dst_flat.is_empty();
        let capture_mtp_host = capture_mtp && !use_gpu_ring;

        let mut tokens = Vec::with_capacity(b_n);
        let mut positions = Vec::with_capacity(b_n);
        let mut btables = Vec::with_capacity(b_n);
        if is_ss && items[0].start_pos == 0 {
            bail!("same-seq row forward needs start_pos > 0");
        }
        if is_verify_snap {
            for it in items {
                if it.start_pos == 0 || it.tokens.is_empty() {
                    bail!("verify-snap item needs start_pos > 0 and non-empty tokens");
                }
                self.ensure_seq_state(it.seq)?;
                let bt = self.ensure_block_table(it.seq, it.start_pos + it.tokens.len(), &it.block_table)?;
                for (ti, &tok) in it.tokens.iter().enumerate() {
                    if tok as usize >= self.cfg.vocab {
                        bail!("token {tok} >= vocab {}", self.cfg.vocab);
                    }
                    tokens.push(tok);
                    positions.push(it.start_pos + ti);
                    btables.push(bt.clone());
                }
            }
        } else {
            for it in items {
                let tok = it.tokens[0];
                if tok as usize >= self.cfg.vocab {
                    bail!("token {tok} >= vocab {}", self.cfg.vocab);
                }
                self.ensure_seq_state(it.seq)?;
                let bt = match &ss_bt {
                    Some(bt) => bt.clone(),
                    None => self.ensure_block_table(it.seq, it.start_pos + 1, &it.block_table)?,
                };
                tokens.push(tok);
                positions.push(it.start_pos);
                btables.push(bt);
            }
        }

        let max_blks = btables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        let batch_graph_ok =
            b_n <= moe_gemv_max() && self.batch_graph_model_ok() && (!is_verify_snap || nc_verify_graph_enabled());
        let bt_stride = if batch_graph_ok { max_blks.next_power_of_two().max(64) } else { max_blks };
        let max_sparse_len = if self.cfg.sparse_topk > 0 {
            positions.iter().map(|&p| p + 1).filter(|&l| l > self.cfg.sparse_topk).max().unwrap_or(0)
        } else {
            0
        };
        let batch_key: Option<NcBatchGraphKey> = batch_graph_ok.then(|| {
            let sparse = max_sparse_len > 0;
            let score_cap = if sparse { dsa_decode_bucket(max_sparse_len) as u32 } else { 0 };
            (b_n as u32, n_seqs as u32, sparse, score_cap, bt_stride as u32, mode_tag)
        });
        let mut flat_bt = vec![0u32; b_n * bt_stride];
        let mut seq_lens = Vec::with_capacity(b_n);
        let mut all_slots = Vec::with_capacity(b_n);
        for bi in 0..b_n {
            flat_bt[bi * bt_stride..bi * bt_stride + btables[bi].len()].copy_from_slice(&btables[bi]);
            seq_lens.push((positions[bi] + 1) as u32);
            all_slots.push(self.kv_pools[0].build_slots(&btables[bi], positions[bi], 1)?[0]);
        }
        let (cos_batch, sin_batch) = if self.cfg.rope_dim > 0 {
            let half = self.cfg.rope_dim / 2;
            let mut cos = vec![0.0f32; b_n * half];
            let mut sin = vec![0.0f32; b_n * half];
            for (bi, &pos) in positions.iter().enumerate() {
                let p = pos as f64;
                for pair in 0..half {
                    let freq = 1.0 / self.cfg.rope_base.powf((2 * pair) as f64 / self.cfg.rope_dim as f64);
                    let ang = p * freq;
                    cos[bi * half + pair] = ang.cos() as f32;
                    sin[bi * half + pair] = ang.sin() as f32;
                }
            }
            (cos, sin)
        } else {
            (Vec::new(), Vec::new())
        };

        // Transpose `seq_states` from `[seq][gpu]` to `[gpu][seq]` so each GPU worker owns its slice!
        // (same-seq: the one sequence's state, once.)
        let state_items: &[ForwardItem] = if is_ss { &items[..1] } else { items };
        let mut per_gpu_states: Vec<Vec<GpuSeqLinearState>> = (0..world).map(|_| Vec::with_capacity(b_n)).collect();
        for it in state_items {
            let v = self.seq_states.remove(&it.seq).unwrap();
            for (gi, st) in v.into_iter().enumerate() {
                per_gpu_states[gi].push(st);
            }
        }
        // Same-seq GDP snapshot buffers (allocated once per sequence by the host path).
        let mut snaps_taken: Option<Vec<GpuSavedLinearState>> = None;
        if let Some(ctl) = ss_ctl {
            if ctl != SameSeqCtl::None {
                let seq = items[0].seq;
                snaps_taken = self.saved_gpu_states.remove(&seq).filter(|v| v.len() == world);
                if snaps_taken.is_none() && ctl == SameSeqCtl::Restore {
                    tracing::warn!(seq, "NemoChonk replay without a GDP snapshot");
                }
            }
        }
        let mut snaps_vec: Vec<Option<GpuSavedLinearState>> = match snaps_taken {
            Some(v) => v.into_iter().map(Some).collect(),
            None => (0..world).map(|_| None).collect(),
        };
        let snap_dm = DisjointMut::new(&mut snaps_vec);
        let ss_ctl_v = ss_ctl.unwrap_or(SameSeqCtl::None);

        let o_cells_ref = &self.ws_o_cells;
        let d_cells_ref = &self.ws_d_cells;
        let lat_cells_ref = &self.ws_lat_cells;
        let barrier = std::sync::Barrier::new(world);
        type WorkerBatchRes = (WorkerHeadOut, Option<Vec<f32>>);
        let barrier_ref = &barrier;
        let tp_events_ref = &*self.tp.events;
        let ctxs_ref = &self.tp.ctxs;
        let kernels_ref = &self.tp.kernels;
        let streams_ref = &self.tp.streams;
        let embd_ref = &self.token_embd;
        let embd_idx_ref = &self.embd_idx;
        let layers_ref = &self.layers;
        let ones_hv_ref = &self.ones_head_v;
        let out_norm_ref = &self.output_norm;
        let out_w_ref = &self.output;
        let cfg_ref = &self.cfg;
        let hc_head_ref = &self.hc_head_read;
        let toks_ref = &tokens;
        let pos_ref = &positions;
        let bt_ref = &btables;
        let flat_bt_ref = &flat_bt;
        let sl_ref = &seq_lens;
        let slots_ref = &all_slots;
        let cos_ref = &cos_batch;
        let sin_ref = &sin_batch;
        let row_starts_ref = &row_starts_vec;
        let ring_dst_ref = &ring_dst_flat;
        let conv_dims_ref = &self.linear_conv_dims;
        let state_elems_ref = &self.linear_state_elems;
        let kwant = nc_device_sample_kwant();
        let kv_dm = DisjointMut::new(&mut self.kv_pools);
        let idx_dm = DisjointMut::new(&mut self.dsa_idx_pools);
        let ws_dm = DisjointMut::new(&mut self.ws);
        let sts_dm = DisjointMut::new(&mut per_gpu_states);
        let h_ring_dm = self.mtp.as_mut().map(|m| DisjointMut::new(&mut m.h_ring));

        let step_res: Result<Vec<WorkerBatchRes>> = self.tp.parallel_for(|gi| -> Result<WorkerBatchRes> {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctxs_ref[gi].cu_ctx());
            }
            // SAFETY: each concurrent worker rank `gi` owns its disjoint slot.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let kv_g = unsafe { kv_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let idx_g = unsafe { idx_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let ws = unsafe { ws_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let sts_g = unsafe { sts_dm.get(gi) };
            let k_g = &kernels_ref[gi];
            let s_g = &streams_ref[gi];
            let emb_g = &embd_ref[embd_idx_ref[gi]];
            let layers_g = &layers_ref[gi];
            let ones_hv = &ones_hv_ref[gi];
            np_start(gi == 0, s_g);

            // SAFETY: each concurrent worker rank `gi` owns its disjoint slot.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let snap_g = unsafe { snap_dm.get(gi) };
            if let Some(snap) = snap_g.as_mut() {
                let st = &mut sts_g[0];
                match ss_ctl_v {
                    SameSeqCtl::Save => {
                        snap.pos = st.pos;
                        for (src, dst) in st.conv_states.iter().zip(snap.conv_states.iter_mut()) {
                            s_g.memcpy_dtod(src, dst)?;
                        }
                        for (src, dst) in st.delta_states.iter().zip(snap.delta_states.iter_mut()) {
                            s_g.memcpy_dtod(src, dst)?;
                        }
                    }
                    SameSeqCtl::Restore => {
                        st.pos = snap.pos;
                        for (dst, src) in st.conv_states.iter_mut().zip(snap.conv_states.iter()) {
                            s_g.memcpy_dtod(src, dst)?;
                        }
                        for (dst, src) in st.delta_states.iter_mut().zip(snap.delta_states.iter()) {
                            s_g.memcpy_dtod(src, dst)?;
                        }
                    }
                    SameSeqCtl::None => {}
                }
            }

            let n_st = sts_g.len();
            let mut want_batch = Vec::with_capacity(1 + 2 * n_lin * n_st);
            want_batch.push(n_st as u64);
            for sl in 0..n_lin {
                for st in sts_g.iter() {
                    want_batch.push(st.conv_addrs[sl]);
                }
                for st in sts_g.iter() {
                    want_batch.push(st.delta_addrs[sl]);
                }
            }
            if ws.batch_ptrs != want_batch {
                ws.single_ptrs.clear();
                let mut off = 1usize;
                for sl in 0..n_lin {
                    let cps = &want_batch[off..off + n_st];
                    off += n_st;
                    let dps = &want_batch[off..off + n_st];
                    off += n_st;
                    ws.pinned.upload_async(s_g, cps, &mut ws.batch_conv_ptrs[sl].slice_mut(0..n_st))?;
                    ws.pinned.upload_async(s_g, dps, &mut ws.batch_delta_ptrs[sl].slice_mut(0..n_st))?;
                }
                ws.batch_ptrs = want_batch;
            }

            ws.pinned.upload_async(s_g, toks_ref, &mut ws.ids.slice_mut(0..b_n))?;
            if !cos_ref.is_empty() {
                ws.pinned.upload_async(s_g, cos_ref, &mut ws.cos_dev.slice_mut(0..cos_ref.len()))?;
                ws.pinned.upload_async(s_g, sin_ref, &mut ws.sin_dev.slice_mut(0..sin_ref.len()))?;
            }
            ws.pinned.upload_async(s_g, slots_ref, &mut ws.slots_dev.slice_mut(0..b_n))?;
            ws.pinned.upload_async(s_g, sl_ref, &mut ws.seq_lens_dev.slice_mut(0..b_n))?;
            if flat_bt_ref.len() > ws.btable_dev.len() {
                ws.btable_dev = s_g.alloc_zeros::<u32>(flat_bt_ref.len().next_power_of_two())?;
            }
            ws.pinned.upload_async(s_g, flat_bt_ref, &mut ws.btable_dev.slice_mut(0..flat_bt_ref.len()))?;
            if is_verify_snap {
                ws.ensure_verify_snap(s_g, conv_dims_ref, state_elems_ref, conv_hist, b_n)?;
                ws.pinned.upload_async(s_g, row_starts_ref, &mut ws.gdp_row_starts.slice_mut(0..=n_seqs))?;
            }
            emb_g.gather(k_g, &mut ws.x0, &ws.ids, m)?;

            let run_batch_layers = |k_g: &Kernels,
                                    s_g: &Arc<CudaStream>,
                                    graph: bool,
                                    ws: &mut NcGpuWorkspace,
                                    kv_g: &mut PagedKvPool,
                                    idx_g: &mut Vec<CudaSlice<u8>>,
                                    sts_g: &mut Vec<GpuSeqLinearState>|
             -> Result<()> {
                for sc_buf in ws.streams.iter_mut().take(hc_cnt) {
                    s_g.memcpy_dtod(&ws.x0.slice(0..b_n * h), &mut sc_buf.slice_mut(0..b_n * h))?;
                }
                for slot_l in ws.dsa_sel_lens.iter_mut().take(b_n) {
                    *slot_l = None;
                }
                ws.dsa_rows.ready = false;
                np_mark(s_g, NP_PRE);

                let mut entry_fused = HcFusedOut::default();
                for (il, lw) in layers_g.iter().enumerate() {
                    let mut sc_act_ready = entry_fused.act_b_done;
                    let has_shortcut = if let NcFfn::Moe { hc_moe_read: Some(mr), pre_exp_norm: Some(pn), .. } = &lw.ffn
                    {
                        if !entry_fused.read_done {
                            let need_act = b_n * (h / 32) * 40;
                            if b_n <= MAX_WS_TOKENS
                                && fused_hc_enabled()
                                && ws.streams.len() <= 4
                                && h.is_multiple_of(32)
                                && ws.act_sc.as_ref().is_some_and(|b| b.len() >= need_act)
                            {
                                let coef = hc_read_coef(mr, ws.streams.len());
                                k_g.nc_hc_read_norm_quant_q8(
                                    ws.act_sc.as_mut().unwrap(),
                                    Some(&mut ws.shortcut_buf),
                                    None,
                                    &ws.streams,
                                    &coef,
                                    pn,
                                    cfg_ref.eps,
                                    m,
                                    h as u32,
                                )?;
                                sc_act_ready = true;
                            } else {
                                wide_read_norm_gpu(
                                    k_g,
                                    s_g,
                                    &ws.streams,
                                    mr,
                                    &mut ws.read_buf,
                                    &mut ws.tmp,
                                    &mut ws.shortcut_buf,
                                    pn,
                                    cfg_ref.eps,
                                    b_n,
                                    h,
                                )?;
                            }
                        }
                        true
                    } else {
                        false
                    };

                    let mut act_norm_ready = entry_fused.act_a_done;
                    if !entry_fused.read_done {
                        let need_act = b_n * (h / 32) * 40;
                        if b_n <= MAX_WS_TOKENS
                            && fused_hc_enabled()
                            && ws.streams.len() <= 4
                            && h.is_multiple_of(32)
                            && ws.act_norm.as_ref().is_some_and(|b| b.len() >= need_act)
                        {
                            let coef = hc_read_coef(&lw.hc_attn.read, ws.streams.len());
                            k_g.nc_hc_read_norm_quant_q8(
                                ws.act_norm.as_mut().unwrap(),
                                Some(&mut ws.normed),
                                Some(&mut ws.read_buf),
                                &ws.streams,
                                &coef,
                                &lw.mixer_norm,
                                cfg_ref.eps,
                                m,
                                h as u32,
                            )?;
                            act_norm_ready = true;
                        } else {
                            wide_read_norm_gpu(
                                k_g,
                                s_g,
                                &ws.streams,
                                &lw.hc_attn.read,
                                &mut ws.read_buf,
                                &mut ws.tmp,
                                &mut ws.normed,
                                &lw.mixer_norm,
                                cfg_ref.eps,
                                b_n,
                                h,
                            )?;
                        }
                    }
                    let normed_act = if act_norm_ready {
                        ws.act_norm.as_ref()
                    } else if b_n <= MAX_WS_TOKENS {
                        quantize_act_rows(k_g, s_g, &mut ws.act_norm, &ws.normed, b_n, h)?
                    } else {
                        None
                    };
                    let mixer_needs_split = match &lw.mixer {
                        NcMixer::Gdp { wqkv_gate, w_ab, .. } => wqkv_gate.uses_split_q8(b_n) || w_ab.uses_split_q8(b_n),
                        NcMixer::Attention { wq, wk, wv, indexer, .. } => {
                            wq.uses_split_q8(b_n)
                                || wk.uses_split_q8(b_n)
                                || wv.uses_split_q8(b_n)
                                || indexer
                                    .as_ref()
                                    .is_some_and(|ix| ix.wk.uses_split_q8(b_n) || ix.proj.uses_split_q8(b_n))
                        }
                        NcMixer::LinearFallback { .. } => false,
                    };
                    let normed_split = mixer_needs_split && ws.repack.quantize_norm(k_g, &ws.normed, b_n, h)?;
                    entry_fused = HcFusedOut::default();
                    np_mark(s_g, NP_HC_READ);

                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let o_part = unsafe { &mut *o_cells_ref[gi].get() };
                    let swa = cfg_ref.is_swa.get(il).copied().unwrap_or(false);
                    let mix_sec = if matches!(lw.mixer, NcMixer::Attention { .. }) { NP_DSA } else { NP_GDP };
                    match &lw.mixer {
                        NcMixer::Gdp {
                            linear_slot,
                            nh_sh,
                            num_hh,
                            head_k,
                            head_v,
                            wqkv_gate,
                            w_ab,
                            conv_w,
                            conv_b,
                            a_neg_exp_dev,
                            dt_bias_dev,
                            ssm_norm,
                            wo,
                        } => {
                            let vs = if is_verify_snap {
                                let fz = ws.fuse.as_deref().context("VerifySnap requires NcFuseK")?;
                                Some(GdpVerifySnap {
                                    fuse: fz,
                                    row_starts: &ws.gdp_row_starts,
                                    snap_conv: &mut ws.verify_snap_conv[*linear_slot],
                                    snap_delta: &mut ws.verify_snap_delta[*linear_slot],
                                    n_seqs,
                                })
                            } else {
                                None
                            };
                            exec_gdp_tokens(
                                k_g,
                                s_g,
                                cfg_ref,
                                ones_hv,
                                &ws.batch_conv_ptrs[*linear_slot],
                                &ws.batch_delta_ptrs[*linear_slot],
                                !is_ss,
                                vs,
                                ws.fuse.as_deref(),
                                *nh_sh,
                                *num_hh,
                                *head_k,
                                *head_v,
                                wqkv_gate,
                                w_ab,
                                conv_w.as_ref(),
                                conv_b.as_ref(),
                                a_neg_exp_dev,
                                dt_bias_dev,
                                ssm_norm.as_ref(),
                                wo,
                                &ws.normed,
                                normed_act,
                                normed_split,
                                &mut ws.gdp_qkvg,
                                &mut ws.gdp_ab,
                                &mut ws.gdp_vout,
                                &mut ws.gdp_scratch,
                                &mut ws.act_a,
                                &mut ws.repack,
                                o_part,
                                b_n,
                            )?;
                        }
                        NcMixer::LinearFallback {
                            linear_slot,
                            nh_sh,
                            in_proj,
                            conv_w,
                            conv_b,
                            a_neg_exp,
                            dt_bias,
                            norm_w,
                            out_proj,
                        } => {
                            let mut one_in = s_g.alloc_zeros::<f32>(h)?;
                            let mut one_out = s_g.alloc_zeros::<f32>(h)?;
                            for bi in 0..b_n {
                                s_g.memcpy_dtod(&ws.normed.slice(bi * h..(bi + 1) * h), &mut one_in)?;
                                exec_linear_fallback(
                                    k_g,
                                    s_g,
                                    cfg_ref,
                                    &mut sts_g[bi],
                                    *linear_slot,
                                    *nh_sh,
                                    in_proj,
                                    conv_w.as_ref(),
                                    conv_b.as_ref(),
                                    a_neg_exp,
                                    dt_bias,
                                    norm_w.as_ref(),
                                    out_proj,
                                    &one_in,
                                    &mut one_out,
                                    &mut ws.repack,
                                    1,
                                )?;
                                s_g.memcpy_dtod(&one_out, &mut o_part.slice_mut(bi * h..(bi + 1) * h))?;
                            }
                        }
                        NcMixer::Attention { attn_slot, nqh_sh, nkvh_sh, wq, wk, wv, wo, q_norm, k_norm, indexer } => {
                            exec_dsa_attention_batched(
                                k_g,
                                s_g,
                                cfg_ref,
                                kv_g,
                                idx_g,
                                *attn_slot,
                                *nqh_sh,
                                *nkvh_sh,
                                wq,
                                wk,
                                wv,
                                wo,
                                q_norm.as_ref(),
                                k_norm.as_ref(),
                                indexer.as_ref(),
                                swa,
                                &ws.normed,
                                normed_act,
                                normed_split,
                                &mut ws.attn_q,
                                &mut ws.attn_k,
                                &mut ws.attn_v,
                                &mut ws.attn_out,
                                &mut ws.cos_dev,
                                &mut ws.sin_dev,
                                &mut ws.slots_dev,
                                &mut ws.seq_lens_dev,
                                &mut ws.btable_dev,
                                &mut ws.idx_k_raw,
                                &mut ws.idx_k_norm,
                                &mut ws.idx_q_in,
                                &mut ws.idx_q_all,
                                &mut ws.idx_w_dev,
                                &mut ws.idx_scores,
                                &mut ws.dsa_sel_bufs,
                                &mut ws.dsa_sel_lens,
                                &mut ws.dsa_rows,
                                &mut ws.q_one,
                                &mut ws.a_one,
                                &mut ws.act_a,
                                &mut ws.repack,
                                &mut ws.pinned,
                                o_part,
                                pos_ref,
                                bt_ref,
                                flat_bt_ref,
                                bt_stride,
                            )?;
                        }
                    }
                    np_mark(s_g, mix_sec);

                    nc_all_reduce(
                        graph,
                        gi,
                        world,
                        k_g,
                        s_g,
                        tp_events_ref,
                        o_cells_ref,
                        &mut ws.acc,
                        &mut ws.recv,
                        (b_n * h) as u32,
                        barrier_ref,
                    )?;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let o_reduced = unsafe { &*o_cells_ref[gi].get() };
                    // Fused: hc write + the readout(s) consuming it (`nc_fuse2.rs`).
                    let mix_next = match (&lw.ffn, &lw.ffn_norm) {
                        (NcFfn::None, _) => layers_g.get(il + 1).map(layer_entry_reads),
                        (_, Some(fnw)) => Some(HcNextReads { a: (lw.hc_ffn.read.as_slice(), fnw), b: None }),
                        _ => None,
                    };
                    let mix_fused =
                        hc_write_fused(k_g, s_g, ws, o_reduced, &lw.hc_attn, mix_next, cfg_ref.eps, b_n, h)?;
                    if matches!(lw.ffn, NcFfn::None) {
                        entry_fused = mix_fused;
                    }
                    np_mark(s_g, NP_MIX_AR);

                    if !matches!(lw.ffn, NcFfn::None) {
                        if let Some(fnw) = &lw.ffn_norm {
                            if !mix_fused.read_done {
                                wide_read_norm_gpu(
                                    k_g,
                                    s_g,
                                    &ws.streams,
                                    &lw.hc_ffn.read,
                                    &mut ws.read_buf,
                                    &mut ws.tmp,
                                    &mut ws.normed,
                                    fnw,
                                    cfg_ref.eps,
                                    b_n,
                                    h,
                                )?;
                            }
                        } else {
                            wide_read_gpu(
                                k_g,
                                s_g,
                                &ws.streams,
                                &lw.hc_ffn.read,
                                &mut ws.read_buf,
                                &mut ws.tmp,
                                b_n * h,
                            )?;
                            s_g.memcpy_dtod(&ws.read_buf.slice(0..b_n * h), &mut ws.normed.slice_mut(0..b_n * h))?;
                        }
                        let ffn_norm_act = mix_fused.act_a_done.then_some(ws.act_norm.as_ref()).flatten();
                        let (sc_ref, sc_act_in) = if has_shortcut {
                            (&ws.shortcut_buf, sc_act_ready.then_some(ws.act_sc.as_ref()).flatten())
                        } else {
                            (&ws.normed, ffn_norm_act)
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let d_part = unsafe { &mut *d_cells_ref[gi].get() };
                        np_mark(s_g, NP_HC_READ);
                        let ffn_reduced = exec_ffn_shard(
                            gi,
                            world,
                            k_g,
                            s_g,
                            tp_events_ref,
                            cfg_ref,
                            &lw.ffn,
                            &ws.normed,
                            ffn_norm_act,
                            sc_ref,
                            sc_act_in,
                            d_part,
                            lat_cells_ref,
                            &mut ws.acc,
                            &mut ws.recv,
                            &mut ws.ffn_inter,
                            &mut ws.ffn_up,
                            &mut ws.moe_r_logits,
                            &mut ws.moe_z_lat,
                            &mut ws.moe_z_lat_act,
                            &mut ws.moe_top_ids,
                            &mut ws.moe_top_w,
                            &mut ws.moe_exp_counts,
                            &mut ws.moe_exp_pairs,
                            &mut ws.moe_active,
                            &mut ws.moe_n_active,
                            &mut ws.moe_inter,
                            &mut ws.moe_inter_act,
                            &mut ws.moe_lat_slice,
                            &mut ws.moe_routed_part,
                            &mut ws.act_a,
                            &mut ws.act_b,
                            &mut ws.repack,
                            barrier_ref,
                            b_n,
                            graph,
                        )?;
                        if !ffn_reduced {
                            nc_all_reduce(
                                graph,
                                gi,
                                world,
                                k_g,
                                s_g,
                                tp_events_ref,
                                d_cells_ref,
                                &mut ws.acc,
                                &mut ws.recv,
                                (b_n * h) as u32,
                                barrier_ref,
                            )?;
                        }
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let d_reduced = unsafe { &*d_cells_ref[gi].get() };
                        entry_fused = hc_write_fused(
                            k_g,
                            s_g,
                            ws,
                            d_reduced,
                            &lw.hc_ffn,
                            layers_g.get(il + 1).map(layer_entry_reads),
                            cfg_ref.eps,
                            b_n,
                            h,
                        )?;
                        np_mark(s_g, NP_FFN_AR);
                    }
                }
                Ok(())
            };

            let mut cap = if batch_key.is_some() { ws.graph.take() } else { None };
            let mut ran = false;
            if let (Some(cg), Some(bkey)) = (cap.as_mut(), batch_key) {
                let fp = nc_graph_fingerprint(ws, kv_g, idx_g);
                if fp != cg.fingerprint {
                    cg.graphs.clear();
                    cg.warm.clear();
                    cg.batch_graphs.clear();
                    cg.batch_warm.clear();
                    cg.fingerprint = fp;
                }
                let mut failed = false;
                if !cg.batch_graphs.contains_key(&bkey) && cg.batch_warm.contains(&bkey) {
                    cg.s.join(s_g)?;
                    cg.s.begin_capture(cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                    let r = run_batch_layers(&cg.k, &cg.s, true, ws, kv_g, idx_g, sts_g);
                    let g = cg.s.end_capture(cu::CUgraphInstantiate_flags(0));
                    let g = match g {
                        Ok(Some(g)) => g.upload().map(|()| Some(g)),
                        other => other,
                    };
                    if world > 1 {
                        barrier_ref.wait();
                    }
                    match (r, g) {
                        (Ok(()), Ok(Some(g))) => {
                            let mut n_nodes = 0usize;
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            unsafe {
                                let _ = cu::cuGraphGetNodes(g.cu_graph(), std::ptr::null_mut(), &mut n_nodes);
                            }
                            cg.last_nodes = n_nodes;
                            if gi == 0 {
                                tracing::info!(
                                    "NemoChonk batch decode graph captured: key {bkey:?}, {n_nodes} nodes \
                                                 (kernels + memcpys per step per GPU), {} cached",
                                    cg.batch_graphs.len() + 1
                                );
                            }
                            cg.batch_graphs.insert(bkey, SendGraph(g));
                        }
                        (r, g) => {
                            tracing::warn!(
                                gpu = gi,
                                layers = ?r.err(),
                                capture = ?g.err(),
                                "NemoChonk batch decode graph capture failed; falling back to eager launches"
                            );
                            NC_GRAPH_BROKEN.store(true, std::sync::atomic::Ordering::Relaxed);
                            failed = true;
                        }
                    }
                }
                if failed {
                    cap = None;
                } else if let Some(g) = cg.batch_graphs.get(&bkey) {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    unsafe { cu::cuGraphLaunch(g.0.cu_graph_exec(), s_g.cu_stream()) }.result()?;
                    ran = true;
                }
            }
            if !ran {
                run_batch_layers(k_g, s_g, false, ws, kv_g, idx_g, sts_g)?;
                if let (Some(cg), Some(bkey)) = (cap.as_mut(), batch_key) {
                    let fp = nc_graph_fingerprint(ws, kv_g, idx_g);
                    if fp != cg.fingerprint {
                        cg.graphs.clear();
                        cg.warm.clear();
                        cg.batch_graphs.clear();
                        cg.batch_warm.clear();
                        cg.fingerprint = fp;
                    }
                    cg.batch_warm.insert(bkey);
                }
            }
            if batch_key.is_some() {
                ws.graph = cap;
            }

            if is_ss {
                sts_g[0].pos = pos_ref[b_n - 1] + 1;
            } else if is_verify_snap {
                for (si, st) in sts_g.iter_mut().enumerate() {
                    let end_r = row_starts_ref[si + 1] as usize;
                    st.pos = pos_ref[end_r - 1] + 1;
                }
            } else {
                for (bi, st) in sts_g.iter_mut().enumerate() {
                    st.pos = pos_ref[bi] + 1;
                }
            }
            if head_mode == HeadMode::None {
                // Replay: stream order carries the state into the next step; no host sync.
                np_finish(b_n, "rows");
                return Ok((WorkerHeadOut::None, None));
            }
            let want_lm_act = uses_act_q8(&out_w_ref[gi], b_n);
            let need_act = b_n * (h / 32) * 40;
            let lm_act = if want_lm_act
                && fused_hc_enabled()
                && ws.streams.len() <= 4
                && h.is_multiple_of(32)
                && ws.act_norm.as_ref().is_some_and(|b| b.len() >= need_act)
            {
                let coef = hc_read_coef(hc_head_ref, ws.streams.len());
                k_g.nc_hc_read_norm_quant_q8(
                    ws.act_norm.as_mut().unwrap(),
                    Some(&mut ws.normed),
                    Some(&mut ws.read_buf),
                    &ws.streams,
                    &coef,
                    &out_norm_ref[gi],
                    cfg_ref.eps,
                    m,
                    h as u32,
                )?;
                ws.act_norm.as_ref()
            } else {
                wide_read_norm_gpu(
                    k_g,
                    s_g,
                    &ws.streams,
                    hc_head_ref,
                    &mut ws.read_buf,
                    &mut ws.tmp,
                    &mut ws.normed,
                    &out_norm_ref[gi],
                    cfg_ref.eps,
                    b_n,
                    h,
                )?;
                if want_lm_act {
                    quantize_act_rows(k_g, s_g, &mut ws.act_norm, &ws.normed, b_n, h)?
                } else {
                    None
                }
            };
            if use_gpu_ring {
                if let (Some(fz), Some(hr_dm)) = (ws.fuse.as_ref().cloned(), h_ring_dm.as_ref()) {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let hr_g = unsafe { hr_dm.get(gi) };
                    ws.pinned.upload_async(s_g, ring_dst_ref, &mut ws.mtp_ring_dst_idx.slice_mut(0..b_n))?;
                    fz.launch_mtp_scatter_h(s_g, hr_g, &ws.read_buf, &ws.mtp_ring_dst_idx, m, h as u32)?;
                }
            }
            ws.repack.matmul(
                k_g,
                &out_w_ref[gi],
                &mut ws.logits,
                &ws.normed,
                lm_act,
                SplitSrc::None,
                &mut ws.act_a,
                m,
            )?;
            if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                k_g.scale(&mut ws.logits, cfg_ref.logit_scale, (b_n * vocab_sh) as u32)?;
            }
            if cfg_ref.final_softcap > 0.0 {
                k_g.softcap(&mut ws.logits, cfg_ref.final_softcap, (b_n * vocab_sh) as u32)?;
            }
            if head_mode == HeadMode::AllGreedy {
                k_g.argmax_rows_val(
                    &mut ws.best_ids,
                    Some(&mut ws.best_vals),
                    &ws.logits,
                    m,
                    vocab_sh as u32,
                    (gi * vocab_sh) as u32,
                )?;
            }
            let (head_out, h0_host) = if head_mode == HeadMode::AllSampled {
                let (inv_t_r, seeds_r) = samp_args.expect("AllSampled needs samp_args");
                let cands = run_device_sample_head(k_g, s_g, ws, gi, b_n, vocab_sh, inv_t_r, seeds_r, kwant)?;
                let h0 = if gi == 0 && capture_mtp_host {
                    Some(s_g.clone_dtoh(&ws.read_buf.slice(0..b_n * h))?)
                } else {
                    None
                };
                (WorkerHeadOut::SampledShard(cands), h0)
            } else {
                // Hidden readback AFTER the head is enqueued (the head never writes `read_buf`), so
                // rank 0's sync does not hold back its LM-head launches.
                let h0 = if gi == 0 && capture_mtp_host {
                    Some(s_g.clone_dtoh(&ws.read_buf.slice(0..b_n * h))?)
                } else {
                    None
                };
                let ho = if head_mode == HeadMode::AllGreedy {
                    let pair_bytes = b_n * core::mem::size_of::<u32>();
                    if ws.greedy_pin.is_available() && b_n <= ws.cap_rows {
                        ws.greedy_pin.copy_from_slice_async(s_g, &ws.best_ids, 0, b_n, 0)?;
                        ws.greedy_pin.copy_from_slice_async(s_g, &ws.best_vals, 0, b_n, pair_bytes)?;
                        s_g.synchronize()?;
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let gids = unsafe { ws.greedy_pin.slice::<u32>(0, b_n) };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let vals = unsafe { ws.greedy_pin.slice::<f32>(pair_bytes, b_n) };
                        WorkerHeadOut::GreedyShard((0..b_n).map(|bi| (gids[bi], vals[bi])).collect())
                    } else {
                        let gids = s_g.clone_dtoh(&ws.best_ids.slice(0..b_n))?;
                        let vals = s_g.clone_dtoh(&ws.best_vals.slice(0..b_n))?;
                        WorkerHeadOut::GreedyShard((0..b_n).map(|bi| (gids[bi], vals[bi])).collect())
                    }
                } else {
                    let part = s_g.clone_dtoh(&ws.logits.slice(0..b_n * vocab_sh))?;
                    WorkerHeadOut::LogitShard { rows: b_n, data: part }
                };
                (ho, h0)
            };
            np_mark(s_g, NP_HEAD);
            np_finish(b_n, "batch");
            Ok((head_out, h0_host))
        });

        // Restore `seq_states` `[seq][gpu]` (and the same-seq GDP snapshot).
        if snaps_vec.iter().all(|x| x.is_some()) && is_ss {
            self.saved_gpu_states.insert(items[0].seq, snaps_vec.into_iter().flatten().collect());
        }
        let mut gpu_iters: Vec<_> = per_gpu_states.into_iter().map(|v| v.into_iter()).collect();
        for it in state_items {
            let mut v = Vec::with_capacity(world);
            for g_it in &mut gpu_iters {
                v.push(g_it.next().unwrap());
            }
            self.seq_states.insert(it.seq, v);
        }

        let worker_outs = step_res?;
        if head_mode == HeadMode::None {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        if use_gpu_ring {
            for (si, it) in items.iter().enumerate() {
                if let Some(st) = self.mtp_states.get_mut(&it.seq) {
                    st.ring_cursor = (st.ring_cursor + it.tokens.len()) % MTP_GPU_RING_ROWS;
                }
                if !is_verify_snap {
                    self.record_mtp_ring_rows(it.seq, &per_seq_ring_rows[si]);
                }
            }
        }
        let mut shards = Vec::with_capacity(world);
        let mut ss_hiddens = Vec::new();
        for (gi, (sh, h0_opt)) in worker_outs.into_iter().enumerate() {
            if gi == 0 && (is_ss || is_verify_snap) {
                if let Some(host_x0) = h0_opt {
                    ss_hiddens = (0..b_n).map(|bi| host_x0[bi * h..(bi + 1) * h].to_vec()).collect();
                }
            } else if gi == 0 {
                if let Some(host_x0) = h0_opt {
                    for (bi, it) in items.iter().enumerate() {
                        self.record_mtp_hiddens(
                            it.seq,
                            positions[bi],
                            std::slice::from_ref(&host_x0[bi * h..(bi + 1) * h].to_vec()),
                        );
                    }
                }
            }
            shards.push(sh);
        }
        let out_ring = if use_gpu_ring && is_verify_snap { per_seq_ring_rows } else { Vec::new() };
        Ok((shards, ss_hiddens, out_ring))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mtp_pass(
        &mut self,
        btable: &[u32],
        kv_pos0: usize,
        tok_in: &[u32],
        h_in: Option<&[f32]>,
        h_ring_idx: Option<&[u32]>,
        use_prev_gpu_h: bool,
        chain0: bool,
    ) -> Result<u32> {
        let t_n = tok_in.len();
        let m = t_n as u32;
        let h = self.cfg.hidden;
        let hu = h as u32;
        let world = self.world;
        let vocab_sh = self.vocab_sh;
        let nqh_sh = self.cfg.n_q_heads / world;
        let hd = self.cfg.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let lat_dim = self.cfg.moe_latent_size.max(h);
        let n_lin = self.linear_conv_dims.len();

        let mtp = self.mtp.as_mut().unwrap();
        let mut tmp_o = Vec::new();
        let mut tmp_d = Vec::new();
        let mut tmp_l = Vec::new();
        let (o_ref, d_ref, lat_ref): (&[SyncCell], &[SyncCell], &[SyncCell]) = if t_n <= MAX_WS_TOKENS {
            (&self.ws_o_cells, &self.ws_d_cells, &self.ws_lat_cells)
        } else {
            for gi in 0..world {
                let s = &self.tp.streams[gi];
                tmp_o.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
                tmp_d.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
                tmp_l.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * lat_dim)?));
            }
            (&tmp_o, &tmp_d, &tmp_l)
        };

        let barrier = std::sync::Barrier::new(world);
        type MtpWorkerRes = (u32, f32);
        let bar_ref = &barrier;
        let tp_events_ref = &*self.tp.events;
        let ctxs_ref = &self.tp.ctxs;
        let kernels_ref = &self.tp.kernels;
        let streams_ref = &self.tp.streams;
        let embd_ref = &self.token_embd;
        let embd_idx_ref = &self.embd_idx;
        let layers_ref = &self.layers;
        let out_w_ref = &self.output;
        let cfg_ref = &self.cfg;
        let en_ref = &mtp.enorm;
        let hn_ref = &mtp.hnorm;
        let ehp_ref = &mtp.eh_proj;
        let an_ref = &mtp.attn_norm;
        let wq_ref = &mtp.attn_wq;
        let wk_ref = &mtp.attn_wk;
        let wv_ref = &mtp.attn_wv;
        let wo_ref = &mtp.attn_wo;
        let fn_ref = &mtp.ffn_norm;
        let ffn_ref = &mtp.ffn;
        let shn_ref = &mtp.shared_head_norm;
        let out_norm_ref = &self.output_norm;
        let trunk_norm = nc_mtp_trunk_norm();
        let pre_attn_sc = nc_mtp_pre_attn_shortcut();
        let chain_normed_h = nc_mtp_chain_normed_h();
        let kv_dm = DisjointMut::new(&mut mtp.kv_pools);
        let prev_h_dm = DisjointMut::new(&mut mtp.prev_h);
        let h_ring_dm = DisjointMut::new(&mut mtp.h_ring);
        let ws_dm = DisjointMut::new(&mut self.ws);

        let outs: Vec<MtpWorkerRes> = self.tp.parallel_for(|gi| -> Result<MtpWorkerRes> {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctxs_ref[gi].cu_ctx());
            }
            // SAFETY: each concurrent worker rank `gi` owns its disjoint slot.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let kv_g = unsafe { kv_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let prev_h_g = unsafe { prev_h_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let h_ring_g = unsafe { h_ring_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let ws_persist = unsafe { ws_dm.get(gi) };
            let k_g = &kernels_ref[gi];
            let s_g = &streams_ref[gi];

            let mut overflow_ws = if t_n > ws_persist.cap_rows {
                Some(NcGpuWorkspace::allocate(s_g, cfg_ref, &layers_ref[gi], world, vocab_sh, n_lin, t_n, false)?)
            } else {
                None
            };
            let ws: &mut NcGpuWorkspace = overflow_ws.as_mut().unwrap_or(ws_persist);

            ws.pinned.upload_async(s_g, tok_in, &mut ws.ids.slice_mut(0..t_n))?;
            embd_ref[embd_idx_ref[gi]].gather(k_g, &mut ws.x0, &ws.ids, m)?;
            if let Some(en) = &en_ref[gi] {
                k_g.rms_norm_inplace(&mut ws.x0, en, cfg_ref.eps, m, hu)?;
            }
            if let Some(ring_idx) = h_ring_idx {
                if let Some(fz) = ws.fuse.as_ref().filter(|f| f.mtp_gather_h.is_some()).cloned() {
                    ws.pinned.upload_async(s_g, ring_idx, &mut ws.mtp_ring_dst_idx.slice_mut(0..t_n))?;
                    fz.launch_mtp_gather_h(s_g, &mut ws.read_buf, h_ring_g, &ws.mtp_ring_dst_idx, m, hu)?;
                } else {
                    for (ri, &flat) in ring_idx.iter().enumerate() {
                        let src_off = flat as usize * h;
                        s_g.memcpy_dtod(
                            &h_ring_g.slice(src_off..src_off + h),
                            &mut ws.read_buf.slice_mut(ri * h..(ri + 1) * h),
                        )?;
                    }
                }
                if trunk_norm {
                    k_g.rms_norm_inplace(&mut ws.read_buf, &out_norm_ref[gi], cfg_ref.eps, m, hu)?;
                }
            } else if let Some(host_h) = h_in {
                ws.pinned.upload_async(s_g, host_h, &mut ws.read_buf.slice_mut(0..t_n * h))?;
                if trunk_norm {
                    // Captured trunk rows are the pre-norm `hc_head_read` readout; the MTP head
                    // consumes the post-`output_norm` hidden (llama.cpp nemochonk.cpp `t_h_nextn`).
                    k_g.rms_norm_inplace(&mut ws.read_buf, &out_norm_ref[gi], cfg_ref.eps, m, hu)?;
                }
            } else if use_prev_gpu_h {
                s_g.memcpy_dtod(&prev_h_g.slice(0..h), &mut ws.read_buf.slice_mut(0..h))?;
            } else {
                bail!("MTP pass missing hidden input");
            }
            if let Some(hn) = &hn_ref[gi] {
                k_g.rms_norm_inplace(&mut ws.read_buf, hn, cfg_ref.eps, m, hu)?;
            }
            k_g.strided_copy_rows(&mut ws.mtp_fused, &ws.x0, m, hu, hu, 0, 2 * hu, 0)?;
            k_g.strided_copy_rows(&mut ws.mtp_fused, &ws.read_buf, m, hu, hu, 0, 2 * hu, hu)?;

            let fused_act = if uses_act_q8(&ehp_ref[gi], t_n) {
                quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.mtp_fused, t_n, 2 * h)?
            } else {
                None
            };
            let mut ehp_tmp = None;
            ws.repack.matmul(
                k_g,
                &ehp_ref[gi],
                &mut ws.mtp_x,
                &ws.mtp_fused,
                fused_act,
                SplitSrc::None,
                &mut ehp_tmp,
                m,
            )?;
            let pre_sc = match &ffn_ref[gi] {
                NcFfn::Moe { pre_exp_norm: Some(pn), .. } if pre_attn_sc => {
                    // Routed input = `ffn_pre_exp_norm(eh_proj out)`, BEFORE the attention residual.
                    k_g.rms_norm(&mut ws.shortcut_buf, &ws.mtp_x, pn, cfg_ref.eps, m, hu)?;
                    true
                }
                _ => false,
            };

            k_g.rms_norm(&mut ws.normed, &ws.mtp_x, &an_ref[gi], cfg_ref.eps, m, hu)?;
            let attn_act = if uses_act_q8(&wq_ref[gi], t_n) {
                quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.normed, t_n, h)?
            } else {
                None
            };
            let qkv_split =
                (wq_ref[gi].uses_split_q8(t_n) || wk_ref[gi].uses_split_q8(t_n) || wv_ref[gi].uses_split_q8(t_n))
                    && ws.repack.quantize_norm(k_g, &ws.normed, t_n, h)?;
            let qkv_src = if qkv_split { SplitSrc::Norm } else { SplitSrc::None };
            let mut qkv_tmp = None;
            ws.repack.matmul(k_g, &wq_ref[gi], &mut ws.attn_q, &ws.normed, attn_act, qkv_src, &mut qkv_tmp, m)?;
            ws.repack.matmul(k_g, &wk_ref[gi], &mut ws.attn_k, &ws.normed, attn_act, qkv_src, &mut qkv_tmp, m)?;
            ws.repack.matmul(k_g, &wv_ref[gi], &mut ws.attn_v, &ws.normed, attn_act, qkv_src, &mut qkv_tmp, m)?;

            let slots = kv_g.build_slots(btable, kv_pos0, t_n)?;
            ws.pinned.upload_async(s_g, &slots, &mut ws.slots_dev.slice_mut(0..t_n))?;
            kv_g.write_layer(k_g, 0, &ws.attn_k, &ws.attn_v, &ws.slots_dev, m)?;

            if t_n <= MAX_WS_TOKENS {
                let bt_len = btable.len();
                let mut flat_bt = Vec::with_capacity(t_n * bt_len);
                let mut slens = Vec::with_capacity(t_n);
                for ti in 0..t_n {
                    flat_bt.extend_from_slice(btable);
                    slens.push((kv_pos0 + ti + 1) as u32);
                }
                if flat_bt.len() > ws.btable_dev.len() {
                    ws.btable_dev = s_g.alloc_zeros::<u32>(flat_bt.len().next_power_of_two())?;
                }
                ws.pinned.upload_async(s_g, &flat_bt, &mut ws.btable_dev.slice_mut(0..flat_bt.len()))?;
                ws.pinned.upload_async(s_g, &slens, &mut ws.seq_lens_dev.slice_mut(0..t_n))?;
                k_g.paged_attn_decode(
                    &mut ws.attn_out,
                    &ws.attn_q,
                    &kv_g.k_pools[0],
                    &kv_g.v_pools[0],
                    &ws.btable_dev,
                    &ws.seq_lens_dev,
                    m,
                    bt_len as u32,
                    kv_g.block_size as u32,
                    nqh_sh as u32,
                    1,
                    hd as u32,
                    scale,
                    0,
                    0.0,
                    kv_g.dtype.code(),
                )?;
            } else {
                if btable.len() > ws.btable_dev.len() {
                    ws.btable_dev = s_g.alloc_zeros::<u32>(btable.len().next_power_of_two())?;
                }
                ws.pinned.upload_async(s_g, btable, &mut ws.btable_dev.slice_mut(0..btable.len()))?;
                k_g.paged_attn_prefill(
                    &mut ws.attn_out,
                    &ws.attn_q,
                    &kv_g.k_pools[0],
                    &kv_g.v_pools[0],
                    &ws.btable_dev,
                    kv_pos0 as u32,
                    m,
                    kv_g.block_size as u32,
                    nqh_sh as u32,
                    1,
                    hd as u32,
                    scale,
                    0,
                    0.0,
                    kv_g.dtype.code(),
                )?;
            }
            let wo_act = if uses_act_q8(&wo_ref[gi], t_n) {
                quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.attn_out, t_n, nqh_sh * hd)?
            } else {
                None
            };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let o_part = unsafe { &mut *o_ref[gi].get() };
            let mut wo_tmp = None;
            ws.repack.matmul(k_g, &wo_ref[gi], o_part, &ws.attn_out, wo_act, SplitSrc::None, &mut wo_tmp, m)?;

            all_reduce_coop(
                gi,
                world,
                k_g,
                s_g,
                tp_events_ref,
                o_ref,
                &mut ws.acc,
                &mut ws.recv,
                (t_n * h) as u32,
                bar_ref,
            )?;
            {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let o_red = unsafe { &*o_ref[gi].get() };
                k_g.add_assign(&mut ws.mtp_x, o_red, (t_n * h) as u32)?;
            }

            let has_sc = if pre_sc {
                true
            } else if let NcFfn::Moe { pre_exp_norm: Some(pn), .. } = &ffn_ref[gi] {
                k_g.rms_norm(&mut ws.shortcut_buf, &ws.mtp_x, pn, cfg_ref.eps, m, hu)?;
                true
            } else {
                false
            };
            k_g.rms_norm(&mut ws.normed, &ws.mtp_x, &fn_ref[gi], cfg_ref.eps, m, hu)?;
            let sc_in = if has_sc { &ws.shortcut_buf } else { &ws.normed };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let d_part = unsafe { &mut *d_ref[gi].get() };
            let ffn_reduced = exec_ffn_shard(
                gi,
                world,
                k_g,
                s_g,
                tp_events_ref,
                cfg_ref,
                &ffn_ref[gi],
                &ws.normed,
                None,
                sc_in,
                None,
                d_part,
                lat_ref,
                &mut ws.acc,
                &mut ws.recv,
                &mut ws.ffn_inter,
                &mut ws.ffn_up,
                &mut ws.moe_r_logits,
                &mut ws.moe_z_lat,
                &mut ws.moe_z_lat_act,
                &mut ws.moe_top_ids,
                &mut ws.moe_top_w,
                &mut ws.moe_exp_counts,
                &mut ws.moe_exp_pairs,
                &mut ws.moe_active,
                &mut ws.moe_n_active,
                &mut ws.moe_inter,
                &mut ws.moe_inter_act,
                &mut ws.moe_lat_slice,
                &mut ws.moe_routed_part,
                &mut ws.act_a,
                &mut ws.act_b,
                &mut ws.repack,
                bar_ref,
                t_n,
                false,
            )?;
            if !ffn_reduced {
                all_reduce_coop(
                    gi,
                    world,
                    k_g,
                    s_g,
                    tp_events_ref,
                    d_ref,
                    &mut ws.acc,
                    &mut ws.recv,
                    (t_n * h) as u32,
                    bar_ref,
                )?;
            }
            {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let d_red = unsafe { &*d_ref[gi].get() };
                k_g.add_assign(&mut ws.mtp_x, d_red, (t_n * h) as u32)?;
            }

            s_g.memcpy_dtod(&ws.mtp_x.slice((t_n - 1) * h..t_n * h), &mut prev_h_g.slice_mut(0..h))?;
            k_g.rms_norm(&mut ws.last_n, prev_h_g, &shn_ref[gi], cfg_ref.eps, 1, hu)?;
            if chain_normed_h {
                // The next draft step's hidden is this step's post-`shared_head_norm` output.
                s_g.memcpy_dtod(&ws.last_n.slice(0..h), &mut prev_h_g.slice_mut(0..h))?;
            }
            let lm_act = if out_w_ref[gi].uses_dp4a() {
                quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.last_n, 1, h)?
            } else {
                None
            };
            let mut lm_tmp = None;
            ws.repack.matmul(
                k_g,
                &out_w_ref[gi],
                &mut ws.logits,
                &ws.last_n,
                lm_act,
                SplitSrc::None,
                &mut lm_tmp,
                1,
            )?;
            if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                k_g.scale(&mut ws.logits, cfg_ref.logit_scale, vocab_sh as u32)?;
            }
            if cfg_ref.final_softcap > 0.0 {
                k_g.softcap(&mut ws.logits, cfg_ref.final_softcap, vocab_sh as u32)?;
            }
            k_g.argmax_rows_val(
                &mut ws.best_ids,
                Some(&mut ws.best_vals),
                &ws.logits,
                1,
                vocab_sh as u32,
                (gi * vocab_sh) as u32,
            )?;
            if chain0 {
                // Device-resident chain: the pick stays on the GPU as draft slot 0 and the next
                // step's input id (read back once at the end of `run_mtp_sync_and_chain_batch`).
                let ch =
                    ws.graph.as_mut().and_then(|g| g.chain.as_mut()).ok_or_else(|| anyhow!("MTP chain missing"))?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let red = unsafe { &mut *o_ref[gi].get() };
                ch.launch_pack(s_g, red, &ws.best_ids, &ws.best_vals, gi, world)?;
                all_reduce_coop(
                    gi,
                    world,
                    k_g,
                    s_g,
                    tp_events_ref,
                    o_ref,
                    &mut ws.acc,
                    &mut ws.recv,
                    (NC_PACK * world) as u32,
                    bar_ref,
                )?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let red = unsafe { &*o_ref[gi].get() };
                ch.launch_pick(s_g, &mut ws.ids, 0, red, world)?;
                return Ok((0, 0.0));
            }
            let gid = s_g.clone_dtoh(&ws.best_ids.slice(0..1))?[0];
            let val = s_g.clone_dtoh(&ws.best_vals.slice(0..1))?[0];
            Ok((gid, val))
        })?;

        let mut best_tok = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (gid, val) in outs {
            if val.total_cmp(&best_val).is_gt() {
                best_val = val;
                best_tok = gid;
            }
        }
        Ok(best_tok)
    }

    /// Device-resident MTP draft chain available on every rank: graphs on (spin all-reduce),
    /// `nc_mtp_*` + batched `NcFuseK` kernels present in the PTX, graph-capturable MTP FFN.
    fn mtp_chain_ready(&mut self) -> bool {
        if !nc_mtp_graph_enabled() || self.ws.len() != self.world {
            return false;
        }
        if !self.ws.iter().all(|w| w.fuse.as_ref().is_some_and(|f| f.has_mtp_batch_kernels())) {
            return false;
        }
        let Some(mtp) = self.mtp.as_ref() else {
            return false;
        };
        if mtp
            .ffn
            .iter()
            .any(|f| matches!(f, NcFfn::Moe { experts: NcExperts::Tiered(_) | NcExperts::TieredUnified { .. }, .. }))
        {
            return false;
        }
        for gi in 0..self.world {
            let ctx = &self.tp.ctxs[gi];
            let s = &self.tp.streams[gi];
            let Some(cg) = self.ws[gi].graph.as_mut() else {
                return false;
            };
            if cg.chain.is_none() {
                if cg.chain_tried {
                    return false;
                }
                cg.chain_tried = true;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
                }
                match NcMtpChain::load(ctx, s) {
                    Ok(c) => cg.chain = Some(c),
                    Err(e) => {
                        tracing::warn!(
                            gpu = gi,
                            "NemoChonk MTP draft chain unavailable ({e:#}); host-readback drafting"
                        );
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Unified single-sequence (`B = 1`) and batched (`B <= MTP_SEQ_SLOTS`) device-resident MTP
    /// sync pass + `depth`-step draft chain:
    /// 1. ONE batched (ragged) MTP sync pass across all `B` sequences (`total_sync = sum(m_sync_i)`
    ///    rows), reading main-model hiddens straight from GPU `MtpHead::h_ring` when resident and
    ///    CUDA-graphed by `(total_sync, B, bt_len)`!
    /// 2. ONE batched CUDA-graphed `depth`-step MTP chain across all `B` sequences (`B` rows per
    ///    step, `12` TP all-reduces total instead of `60` at `B = 5`, reading MTP weights ONCE!).
    /// 3. ONE final `clone_dtoh` of `chain.draft[0..B * MTP_CHAIN_MAX]` on rank 0.
    fn run_mtp_sync_and_chain_batch(&mut self, plans: &[MtpSyncSeqPlan]) -> Result<Vec<Vec<u32>>> {
        let b_act = plans.len();
        if b_act == 0 {
            return Ok(Vec::new());
        }
        let total_sync: usize = plans.iter().map(|p| p.sync_toks.len()).sum();
        let bt_len = plans[0].btable.len();
        let any_warm = plans.iter().any(|p| !p.is_cold && p.depth > 0);
        let max_depth =
            if any_warm { plans.iter().map(|p| if p.is_cold { 1 } else { p.depth }).max().unwrap_or(1) } else { 1 };
        let n_chain_steps = max_depth.saturating_sub(1);
        let all_gpu_ring = plans.iter().all(|p| matches!(p.h_src, MtpHiddenSrc::GpuRing(_)));
        let sync_graph_ok = all_gpu_ring && nc_mtp_sync_graph_enabled() && total_sync <= moe_gemv_max();

        let h = self.cfg.hidden;
        let hu = h as u32;
        let world = self.world;
        let vocab_sh = self.vocab_sh;
        let nqh_sh = self.cfg.n_q_heads / world;
        let hd = self.cfg.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();

        let mtp = self.mtp.as_mut().unwrap();
        let block_size = mtp.kv_pools[0].block_size;
        let num_mtp_blocks = mtp.kv_pools[0].num_blocks;
        let blocks_per_slot = mtp_blocks_per_slot(num_mtp_blocks);
        let has_sink = MTP_SEQ_SLOTS * blocks_per_slot < num_mtp_blocks;
        let max_sync_cap = MAX_WS_TOKENS.min(moe_gemv_max());
        // Bucket `total_sync` when CUDA-graphing the sync pass so variable acceptance counts across
        // `B` sequences (`5..=20` at `B = 5, depth = 3`) collapse onto 1 steady-state graph key
        // `(b_act * (depth + 1), b_act, bt_len)` instead of 15+ separate captures!
        // Dummy rows `total_sync..sync_cap` duplicate the last real row (waking 0 extra MoE experts)
        // and write/read a dedicated scratch sink KV block `num_mtp_blocks - 1` (0 KV corruption!).
        let sync_cap = if sync_graph_ok && has_sink && nc_mtp_sync_bucket_enabled() {
            let cap_nom = (b_act * (max_depth + 1)).max(4).min(max_sync_cap);
            if total_sync <= cap_nom {
                cap_nom
            } else {
                total_sync.next_power_of_two().min(max_sync_cap)
            }
        } else {
            total_sync
        };

        // Pre-stage all host metadata once outside capture.
        let mut sync_toks = Vec::with_capacity(sync_cap);
        let mut sync_slots = Vec::with_capacity(sync_cap);
        let mut sync_lens = Vec::with_capacity(sync_cap);
        let mut sync_flat_bt = Vec::with_capacity(sync_cap * bt_len);
        let mut sync_ring_idx = Vec::with_capacity(if all_gpu_ring { sync_cap } else { 0 });
        let mut sync_last_row = Vec::with_capacity(b_act);
        let mut chain_flat_bt = Vec::with_capacity(b_act * bt_len);
        let mut chain_slots = vec![0u32; max_depth * MTP_SEQ_SLOTS];
        let mut chain_lens = vec![0u32; max_depth * MTP_SEQ_SLOTS];

        let mut row_cursor = 0usize;
        for (si, pl) in plans.iter().enumerate() {
            let ms = pl.sync_toks.len();
            let slots = mtp.kv_pools[0].build_slots(&pl.btable, pl.kv_pos0, ms)?;
            sync_toks.extend_from_slice(&pl.sync_toks);
            sync_slots.extend_from_slice(&slots);
            for ti in 0..ms {
                sync_lens.push((pl.kv_pos0 + ti + 1) as u32);
                sync_flat_bt.extend_from_slice(&pl.btable);
            }
            if let MtpHiddenSrc::GpuRing(ref idxs) = pl.h_src {
                if all_gpu_ring {
                    sync_ring_idx.extend_from_slice(idxs);
                }
            }
            row_cursor += ms;
            sync_last_row.push((row_cursor - 1) as u32);

            chain_flat_bt.extend_from_slice(&pl.btable);
            if n_chain_steps > 0 {
                let kv_after = pl.kv_pos0 + ms;
                let c_slots = mtp.kv_pools[0].build_slots(&pl.btable, kv_after, n_chain_steps)?;
                for j in 1..max_depth {
                    chain_slots[j * MTP_SEQ_SLOTS + si] = c_slots[j - 1];
                    chain_lens[j * MTP_SEQ_SLOTS + si] = (kv_after + j) as u32;
                }
            }
        }
        if sync_cap > total_sync {
            let pad_tok = *sync_toks.last().unwrap_or(&0);
            let pad_ring = *sync_ring_idx.last().unwrap_or(&0);
            let sink_block = (num_mtp_blocks - 1) as u32;
            let sink_slot = sink_block * (block_size as u32);
            for _ in total_sync..sync_cap {
                sync_toks.push(pad_tok);
                sync_slots.push(sink_slot);
                sync_lens.push(1);
                sync_flat_bt.resize(sync_flat_bt.len() + bt_len, sink_block);
                if all_gpu_ring {
                    sync_ring_idx.push(pad_ring);
                }
            }
        }

        let barrier = std::sync::Barrier::new(world);
        let bar_ref = &barrier;
        let tp_events_ref = &*self.tp.events;
        let ctxs_ref = &self.tp.ctxs;
        let kernels_ref = &self.tp.kernels;
        let streams_ref = &self.tp.streams;
        let embd_ref = &self.token_embd;
        let embd_idx_ref = &self.embd_idx;
        let out_w_ref = &self.output;
        let out_norm_ref = &self.output_norm;
        let cfg_ref = &self.cfg;
        let o_ref: &[SyncCell] = &self.ws_o_cells;
        let d_ref: &[SyncCell] = &self.ws_d_cells;
        let lat_ref: &[SyncCell] = &self.ws_lat_cells;
        let en_ref = &mtp.enorm;
        let hn_ref = &mtp.hnorm;
        let ehp_ref = &mtp.eh_proj;
        let an_ref = &mtp.attn_norm;
        let wq_ref = &mtp.attn_wq;
        let wk_ref = &mtp.attn_wk;
        let wv_ref = &mtp.attn_wv;
        let wo_ref = &mtp.attn_wo;
        let fn_ref = &mtp.ffn_norm;
        let ffn_ref = &mtp.ffn;
        let shn_ref = &mtp.shared_head_norm;
        let sync_toks_ref = &sync_toks;
        let sync_slots_ref = &sync_slots;
        let sync_lens_ref = &sync_lens;
        let sync_flat_bt_ref = &sync_flat_bt;
        let sync_ring_idx_ref = &sync_ring_idx;
        let sync_last_row_ref = &sync_last_row;
        let chain_flat_bt_ref = &chain_flat_bt;
        let chain_slots_ref = &chain_slots;
        let chain_lens_ref = &chain_lens;
        let trunk_norm = nc_mtp_trunk_norm();
        let pre_attn_sc = nc_mtp_pre_attn_shortcut();
        let chain_normed_h = nc_mtp_chain_normed_h();
        let kv_dm = DisjointMut::new(&mut mtp.kv_pools);
        let prev_h_dm = DisjointMut::new(&mut mtp.prev_h);
        let h_ring_dm = DisjointMut::new(&mut mtp.h_ring);
        let ws_dm = DisjointMut::new(&mut self.ws);

        let outs: Vec<Vec<u32>> = self.tp.parallel_for(|gi| -> Result<Vec<u32>> {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctxs_ref[gi].cu_ctx());
            }
            // SAFETY: each concurrent worker rank `gi` owns its disjoint slot.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let kv_g = unsafe { kv_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let prev_h_g = unsafe { prev_h_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let h_ring_g = unsafe { h_ring_dm.get(gi) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            let ws = unsafe { ws_dm.get(gi) };
            let k_g = &kernels_ref[gi];
            let s_g = &streams_ref[gi];
            let emb_g = &embd_ref[embd_idx_ref[gi]];
            let fz = ws.fuse.as_ref().cloned().ok_or_else(|| anyhow!("NcFuseK missing for MTP batch"))?;

            // Stage B: batched (ragged) MTP sync pass, eager or CUDA-graphed (bucketed to `sync_cap`)!
            let sync_body = |k_g: &Kernels,
                             s_g: &Arc<CudaStream>,
                             graph: bool,
                             ws: &mut NcGpuWorkspace,
                             kv_g: &mut PagedKvPool,
                             prev_h_g: &mut CudaSlice<f32>,
                             h_ring_g: &CudaSlice<f32>,
                             chain: &mut NcMtpChain|
             -> Result<()> {
                let m_s = sync_cap as u32;
                let b_u = b_act as u32;
                let need_h_act = sync_cap * (h / 32) * 40;
                emb_g.gather(k_g, &mut ws.x0, &ws.ids, m_s)?;
                if let Some(en) = &en_ref[gi] {
                    k_g.rms_norm_inplace(&mut ws.x0, en, cfg_ref.eps, m_s, hu)?;
                }
                if all_gpu_ring {
                    fz.launch_mtp_gather_h(s_g, &mut ws.read_buf, h_ring_g, &chain.h_ring_idx, m_s, hu)?;
                }
                if trunk_norm {
                    k_g.rms_norm_inplace(&mut ws.read_buf, &out_norm_ref[gi], cfg_ref.eps, m_s, hu)?;
                }
                if let Some(hn) = &hn_ref[gi] {
                    k_g.rms_norm_inplace(&mut ws.read_buf, hn, cfg_ref.eps, m_s, hu)?;
                }
                k_g.strided_copy_rows(&mut ws.mtp_fused, &ws.x0, m_s, hu, hu, 0, 2 * hu, 0)?;
                k_g.strided_copy_rows(&mut ws.mtp_fused, &ws.read_buf, m_s, hu, hu, 0, 2 * hu, hu)?;
                let fused_act = if uses_act_q8(&ehp_ref[gi], sync_cap) {
                    quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.mtp_fused, sync_cap, 2 * h)?
                } else {
                    None
                };
                let mut ehp_tmp = None;
                ws.repack.matmul(
                    k_g,
                    &ehp_ref[gi],
                    &mut ws.mtp_x,
                    &ws.mtp_fused,
                    fused_act,
                    SplitSrc::None,
                    &mut ehp_tmp,
                    m_s,
                )?;
                let mut sc_act_done = false;
                let pre_sc = match &ffn_ref[gi] {
                    NcFfn::Moe { pre_exp_norm: Some(pn), .. } if pre_attn_sc => {
                        if h.is_multiple_of(32) && ws.act_sc.as_ref().is_some_and(|b| b.len() >= need_h_act) {
                            k_g.rms_norm_quantize_q8(
                                ws.act_sc.as_mut().unwrap(),
                                Some(&mut ws.shortcut_buf),
                                &ws.mtp_x,
                                pn,
                                cfg_ref.eps,
                                m_s,
                                hu,
                            )?;
                            sc_act_done = true;
                        } else {
                            k_g.rms_norm(&mut ws.shortcut_buf, &ws.mtp_x, pn, cfg_ref.eps, m_s, hu)?;
                        }
                        true
                    }
                    _ => false,
                };
                let attn_act = if uses_act_q8(&wq_ref[gi], sync_cap)
                    && h.is_multiple_of(32)
                    && ws.act_a.as_ref().is_some_and(|b| b.len() >= need_h_act)
                {
                    k_g.rms_norm_quantize_q8(
                        ws.act_a.as_mut().unwrap(),
                        Some(&mut ws.normed),
                        &ws.mtp_x,
                        &an_ref[gi],
                        cfg_ref.eps,
                        m_s,
                        hu,
                    )?;
                    ws.act_a.as_ref()
                } else {
                    k_g.rms_norm(&mut ws.normed, &ws.mtp_x, &an_ref[gi], cfg_ref.eps, m_s, hu)?;
                    if uses_act_q8(&wq_ref[gi], sync_cap) {
                        quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.normed, sync_cap, h)?
                    } else {
                        None
                    }
                };
                let qkv_split = (wq_ref[gi].uses_split_q8(sync_cap)
                    || wk_ref[gi].uses_split_q8(sync_cap)
                    || wv_ref[gi].uses_split_q8(sync_cap))
                    && ws.repack.quantize_norm(k_g, &ws.normed, sync_cap, h)?;
                let qkv_src = if qkv_split { SplitSrc::Norm } else { SplitSrc::None };
                let mut qkv_tmp = None;
                ws.repack.matmul(k_g, &wq_ref[gi], &mut ws.attn_q, &ws.normed, attn_act, qkv_src, &mut qkv_tmp, m_s)?;
                ws.repack.matmul(k_g, &wk_ref[gi], &mut ws.attn_k, &ws.normed, attn_act, qkv_src, &mut qkv_tmp, m_s)?;
                ws.repack.matmul(k_g, &wv_ref[gi], &mut ws.attn_v, &ws.normed, attn_act, qkv_src, &mut qkv_tmp, m_s)?;
                kv_g.write_layer(k_g, 0, &ws.attn_k, &ws.attn_v, &ws.slots_dev, m_s)?;
                k_g.paged_attn_decode(
                    &mut ws.attn_out,
                    &ws.attn_q,
                    &kv_g.k_pools[0],
                    &kv_g.v_pools[0],
                    &ws.btable_dev,
                    &ws.seq_lens_dev,
                    m_s,
                    bt_len as u32,
                    block_size as u32,
                    nqh_sh as u32,
                    1,
                    hd as u32,
                    scale,
                    0,
                    0.0,
                    kv_g.dtype.code(),
                )?;
                let wo_act = if uses_act_q8(&wo_ref[gi], sync_cap) {
                    quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.attn_out, sync_cap, nqh_sh * hd)?
                } else {
                    None
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let o_part = unsafe { &mut *o_ref[gi].get() };
                let mut wo_tmp = None;
                ws.repack.matmul(k_g, &wo_ref[gi], o_part, &ws.attn_out, wo_act, SplitSrc::None, &mut wo_tmp, m_s)?;
                nc_all_reduce(
                    graph,
                    gi,
                    world,
                    k_g,
                    s_g,
                    tp_events_ref,
                    o_ref,
                    &mut ws.acc,
                    &mut ws.recv,
                    (sync_cap * h) as u32,
                    bar_ref,
                )?;
                let need_post_attn_sc = !pre_sc && matches!(&ffn_ref[gi], NcFfn::Moe { pre_exp_norm: Some(_), .. });
                let (has_sc, ffn_norm_act) = if !need_post_attn_sc
                    && h.is_multiple_of(32)
                    && ws.act_norm.as_ref().is_some_and(|b| b.len() >= need_h_act)
                {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let o_red = unsafe { &*o_ref[gi].get() };
                    k_g.rms_norm_add_quantize_q8(
                        ws.act_norm.as_mut().unwrap(),
                        Some(&mut ws.normed),
                        &mut ws.mtp_x,
                        o_red,
                        &fn_ref[gi],
                        cfg_ref.eps,
                        m_s,
                        hu,
                    )?;
                    (pre_sc, ws.act_norm.as_ref())
                } else {
                    {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let o_red = unsafe { &*o_ref[gi].get() };
                        k_g.add_assign(&mut ws.mtp_x, o_red, (sync_cap * h) as u32)?;
                    }
                    let hs = if pre_sc {
                        true
                    } else if let NcFfn::Moe { pre_exp_norm: Some(pn), .. } = &ffn_ref[gi] {
                        k_g.rms_norm(&mut ws.shortcut_buf, &ws.mtp_x, pn, cfg_ref.eps, m_s, hu)?;
                        true
                    } else {
                        false
                    };
                    k_g.rms_norm(&mut ws.normed, &ws.mtp_x, &fn_ref[gi], cfg_ref.eps, m_s, hu)?;
                    (hs, None)
                };
                let (sc_in, sc_act_in) = if has_sc {
                    (&ws.shortcut_buf, sc_act_done.then_some(ws.act_sc.as_ref()).flatten())
                } else {
                    (&ws.normed, ffn_norm_act)
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let d_part = unsafe { &mut *d_ref[gi].get() };
                let ffn_reduced = exec_ffn_shard(
                    gi,
                    world,
                    k_g,
                    s_g,
                    tp_events_ref,
                    cfg_ref,
                    &ffn_ref[gi],
                    &ws.normed,
                    ffn_norm_act,
                    sc_in,
                    sc_act_in,
                    d_part,
                    lat_ref,
                    &mut ws.acc,
                    &mut ws.recv,
                    &mut ws.ffn_inter,
                    &mut ws.ffn_up,
                    &mut ws.moe_r_logits,
                    &mut ws.moe_z_lat,
                    &mut ws.moe_z_lat_act,
                    &mut ws.moe_top_ids,
                    &mut ws.moe_top_w,
                    &mut ws.moe_exp_counts,
                    &mut ws.moe_exp_pairs,
                    &mut ws.moe_active,
                    &mut ws.moe_n_active,
                    &mut ws.moe_inter,
                    &mut ws.moe_inter_act,
                    &mut ws.moe_lat_slice,
                    &mut ws.moe_routed_part,
                    &mut ws.act_a,
                    &mut ws.act_b,
                    &mut ws.repack,
                    bar_ref,
                    sync_cap,
                    graph,
                )?;
                if !ffn_reduced {
                    nc_all_reduce(
                        graph,
                        gi,
                        world,
                        k_g,
                        s_g,
                        tp_events_ref,
                        d_ref,
                        &mut ws.acc,
                        &mut ws.recv,
                        (sync_cap * h) as u32,
                        bar_ref,
                    )?;
                }
                {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let d_red = unsafe { &*d_ref[gi].get() };
                    k_g.add_assign(&mut ws.mtp_x, d_red, (sync_cap * h) as u32)?;
                }
                // Extract each sequence's REAL last sync row into `prev_h[0..B*h]`, run LM head on `B` rows!
                fz.launch_mtp_gather_h(s_g, prev_h_g, &ws.mtp_x, &chain.last_row_idx, b_u, hu)?;
                let need_b_act = b_act * (h / 32) * 40;
                let lm_act = if uses_act_q8(&out_w_ref[gi], b_act)
                    && h.is_multiple_of(32)
                    && ws.act_a.as_ref().is_some_and(|b| b.len() >= need_b_act)
                {
                    k_g.rms_norm_quantize_q8(
                        ws.act_a.as_mut().unwrap(),
                        Some(&mut ws.last_n),
                        prev_h_g,
                        &shn_ref[gi],
                        cfg_ref.eps,
                        b_u,
                        hu,
                    )?;
                    if chain_normed_h {
                        s_g.memcpy_dtod(&ws.last_n.slice(0..b_act * h), &mut prev_h_g.slice_mut(0..b_act * h))?;
                    }
                    ws.act_a.as_ref()
                } else {
                    k_g.rms_norm(&mut ws.last_n, prev_h_g, &shn_ref[gi], cfg_ref.eps, b_u, hu)?;
                    if chain_normed_h {
                        s_g.memcpy_dtod(&ws.last_n.slice(0..b_act * h), &mut prev_h_g.slice_mut(0..b_act * h))?;
                    }
                    if uses_act_q8(&out_w_ref[gi], b_act) {
                        quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.last_n, b_act, h)?
                    } else {
                        None
                    }
                };
                let mut lm_tmp = None;
                ws.repack.matmul(
                    k_g,
                    &out_w_ref[gi],
                    &mut ws.logits,
                    &ws.last_n,
                    lm_act,
                    SplitSrc::None,
                    &mut lm_tmp,
                    b_u,
                )?;
                if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                    k_g.scale(&mut ws.logits, cfg_ref.logit_scale, (b_act * vocab_sh) as u32)?;
                }
                if cfg_ref.final_softcap > 0.0 {
                    k_g.softcap(&mut ws.logits, cfg_ref.final_softcap, (b_act * vocab_sh) as u32)?;
                }
                k_g.argmax_rows_val(
                    &mut ws.best_ids,
                    Some(&mut ws.best_vals),
                    &ws.logits,
                    b_u,
                    vocab_sh as u32,
                    (gi * vocab_sh) as u32,
                )?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let red = unsafe { &mut *o_ref[gi].get() };
                fz.launch_mtp_pack_batch(s_g, red, &ws.best_ids, &ws.best_vals, b_u, gi, world)?;
                nc_all_reduce(
                    graph,
                    gi,
                    world,
                    k_g,
                    s_g,
                    tp_events_ref,
                    o_ref,
                    &mut ws.acc,
                    &mut ws.recv,
                    (b_act * NC_PACK * world) as u32,
                    bar_ref,
                )?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let red = unsafe { &*o_ref[gi].get() };
                fz.launch_mtp_pick_batch(s_g, &mut ws.ids, &mut chain.draft, b_u, 0, MTP_CHAIN_MAX, red, world)
            };

            // Stage C: batched draft step `j` (`1 <= j < max_depth`), eager or CUDA-graphed!
            let step_body = |k_g: &Kernels,
                             s_g: &Arc<CudaStream>,
                             graph: bool,
                             ws: &mut NcGpuWorkspace,
                             kv_g: &mut PagedKvPool,
                             prev_h_g: &mut CudaSlice<f32>,
                             chain: &mut NcMtpChain,
                             j: usize|
             -> Result<()> {
                let b_u = b_act as u32;
                let step_off = j * MTP_SEQ_SLOTS;
                let need_b_act = b_act * (h / 32) * 40;
                emb_g.gather(k_g, &mut ws.x0, &ws.ids, b_u)?;
                if let Some(en) = &en_ref[gi] {
                    k_g.rms_norm_inplace(&mut ws.x0, en, cfg_ref.eps, b_u, hu)?;
                }
                let h_src_ref: &CudaSlice<f32> = if let Some(hn) = &hn_ref[gi] {
                    k_g.rms_norm(&mut ws.read_buf, prev_h_g, hn, cfg_ref.eps, b_u, hu)?;
                    &ws.read_buf
                } else {
                    prev_h_g
                };
                k_g.strided_copy_rows(&mut ws.mtp_fused, &ws.x0, b_u, hu, hu, 0, 2 * hu, 0)?;
                k_g.strided_copy_rows(&mut ws.mtp_fused, h_src_ref, b_u, hu, hu, 0, 2 * hu, hu)?;
                let fused_act = if uses_act_q8(&ehp_ref[gi], b_act) {
                    quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.mtp_fused, b_act, 2 * h)?
                } else {
                    None
                };
                let mut ehp_tmp = None;
                ws.repack.matmul(
                    k_g,
                    &ehp_ref[gi],
                    &mut ws.mtp_x,
                    &ws.mtp_fused,
                    fused_act,
                    SplitSrc::None,
                    &mut ehp_tmp,
                    b_u,
                )?;
                let mut sc_act_done = false;
                let pre_sc = match &ffn_ref[gi] {
                    NcFfn::Moe { pre_exp_norm: Some(pn), .. } if pre_attn_sc => {
                        if h.is_multiple_of(32) && ws.act_sc.as_ref().is_some_and(|b| b.len() >= need_b_act) {
                            k_g.rms_norm_quantize_q8(
                                ws.act_sc.as_mut().unwrap(),
                                Some(&mut ws.shortcut_buf),
                                &ws.mtp_x,
                                pn,
                                cfg_ref.eps,
                                b_u,
                                hu,
                            )?;
                            sc_act_done = true;
                        } else {
                            k_g.rms_norm(&mut ws.shortcut_buf, &ws.mtp_x, pn, cfg_ref.eps, b_u, hu)?;
                        }
                        true
                    }
                    _ => false,
                };
                let attn_act = if uses_act_q8(&wq_ref[gi], b_act)
                    && h.is_multiple_of(32)
                    && ws.act_a.as_ref().is_some_and(|b| b.len() >= need_b_act)
                {
                    k_g.rms_norm_quantize_q8(
                        ws.act_a.as_mut().unwrap(),
                        Some(&mut ws.normed),
                        &ws.mtp_x,
                        &an_ref[gi],
                        cfg_ref.eps,
                        b_u,
                        hu,
                    )?;
                    ws.act_a.as_ref()
                } else {
                    k_g.rms_norm(&mut ws.normed, &ws.mtp_x, &an_ref[gi], cfg_ref.eps, b_u, hu)?;
                    if uses_act_q8(&wq_ref[gi], b_act) {
                        quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.normed, b_act, h)?
                    } else {
                        None
                    }
                };
                let qkv_split = (wq_ref[gi].uses_split_q8(b_act)
                    || wk_ref[gi].uses_split_q8(b_act)
                    || wv_ref[gi].uses_split_q8(b_act))
                    && ws.repack.quantize_norm(k_g, &ws.normed, b_act, h)?;
                let qkv_src = if qkv_split { SplitSrc::Norm } else { SplitSrc::None };
                let mut qkv_tmp = None;
                ws.repack.matmul(k_g, &wq_ref[gi], &mut ws.attn_q, &ws.normed, attn_act, qkv_src, &mut qkv_tmp, b_u)?;
                ws.repack.matmul(k_g, &wk_ref[gi], &mut ws.attn_k, &ws.normed, attn_act, qkv_src, &mut qkv_tmp, b_u)?;
                ws.repack.matmul(k_g, &wv_ref[gi], &mut ws.attn_v, &ws.normed, attn_act, qkv_src, &mut qkv_tmp, b_u)?;
                with_device_subslice(s_g, &chain.slots, step_off, b_act, |step_slots| {
                    kv_g.write_layer(k_g, 0, &ws.attn_k, &ws.attn_v, step_slots, b_u)
                })?;
                with_device_subslice(s_g, &chain.seq_lens, step_off, b_act, |step_lens| {
                    k_g.paged_attn_decode(
                        &mut ws.attn_out,
                        &ws.attn_q,
                        &kv_g.k_pools[0],
                        &kv_g.v_pools[0],
                        &chain.chain_bt,
                        step_lens,
                        b_u,
                        bt_len as u32,
                        block_size as u32,
                        nqh_sh as u32,
                        1,
                        hd as u32,
                        scale,
                        0,
                        0.0,
                        kv_g.dtype.code(),
                    )
                })?;
                let wo_act = if uses_act_q8(&wo_ref[gi], b_act) {
                    quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.attn_out, b_act, nqh_sh * hd)?
                } else {
                    None
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let o_part = unsafe { &mut *o_ref[gi].get() };
                let mut wo_tmp = None;
                ws.repack.matmul(k_g, &wo_ref[gi], o_part, &ws.attn_out, wo_act, SplitSrc::None, &mut wo_tmp, b_u)?;
                nc_all_reduce(
                    graph,
                    gi,
                    world,
                    k_g,
                    s_g,
                    tp_events_ref,
                    o_ref,
                    &mut ws.acc,
                    &mut ws.recv,
                    (b_act * h) as u32,
                    bar_ref,
                )?;
                let need_post_attn_sc = !pre_sc && matches!(&ffn_ref[gi], NcFfn::Moe { pre_exp_norm: Some(_), .. });
                let (has_sc, ffn_norm_act) = if !need_post_attn_sc
                    && h.is_multiple_of(32)
                    && ws.act_norm.as_ref().is_some_and(|b| b.len() >= need_b_act)
                {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let o_red = unsafe { &*o_ref[gi].get() };
                    k_g.rms_norm_add_quantize_q8(
                        ws.act_norm.as_mut().unwrap(),
                        Some(&mut ws.normed),
                        &mut ws.mtp_x,
                        o_red,
                        &fn_ref[gi],
                        cfg_ref.eps,
                        b_u,
                        hu,
                    )?;
                    (pre_sc, ws.act_norm.as_ref())
                } else {
                    {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let o_red = unsafe { &*o_ref[gi].get() };
                        k_g.add_assign(&mut ws.mtp_x, o_red, (b_act * h) as u32)?;
                    }
                    let hs = if pre_sc {
                        true
                    } else if let NcFfn::Moe { pre_exp_norm: Some(pn), .. } = &ffn_ref[gi] {
                        k_g.rms_norm(&mut ws.shortcut_buf, &ws.mtp_x, pn, cfg_ref.eps, b_u, hu)?;
                        true
                    } else {
                        false
                    };
                    k_g.rms_norm(&mut ws.normed, &ws.mtp_x, &fn_ref[gi], cfg_ref.eps, b_u, hu)?;
                    (hs, None)
                };
                let (sc_in, sc_act_in) = if has_sc {
                    (&ws.shortcut_buf, sc_act_done.then_some(ws.act_sc.as_ref()).flatten())
                } else {
                    (&ws.normed, ffn_norm_act)
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let d_part = unsafe { &mut *d_ref[gi].get() };
                let ffn_reduced = exec_ffn_shard(
                    gi,
                    world,
                    k_g,
                    s_g,
                    tp_events_ref,
                    cfg_ref,
                    &ffn_ref[gi],
                    &ws.normed,
                    ffn_norm_act,
                    sc_in,
                    sc_act_in,
                    d_part,
                    lat_ref,
                    &mut ws.acc,
                    &mut ws.recv,
                    &mut ws.ffn_inter,
                    &mut ws.ffn_up,
                    &mut ws.moe_r_logits,
                    &mut ws.moe_z_lat,
                    &mut ws.moe_z_lat_act,
                    &mut ws.moe_top_ids,
                    &mut ws.moe_top_w,
                    &mut ws.moe_exp_counts,
                    &mut ws.moe_exp_pairs,
                    &mut ws.moe_active,
                    &mut ws.moe_n_active,
                    &mut ws.moe_inter,
                    &mut ws.moe_inter_act,
                    &mut ws.moe_lat_slice,
                    &mut ws.moe_routed_part,
                    &mut ws.act_a,
                    &mut ws.act_b,
                    &mut ws.repack,
                    bar_ref,
                    b_act,
                    graph,
                )?;
                if !ffn_reduced {
                    nc_all_reduce(
                        graph,
                        gi,
                        world,
                        k_g,
                        s_g,
                        tp_events_ref,
                        d_ref,
                        &mut ws.acc,
                        &mut ws.recv,
                        (b_act * h) as u32,
                        bar_ref,
                    )?;
                }
                let mut lm_tmp = None;
                if uses_act_q8(&out_w_ref[gi], b_act)
                    && h.is_multiple_of(32)
                    && ws.act_a.as_ref().is_some_and(|b| b.len() >= need_b_act)
                {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    let d_red = unsafe { &*d_ref[gi].get() };
                    if chain_normed_h {
                        // Fuses `mtp_x += d_red`, `prev_h = rms_norm(mtp_x, shn)`, AND `act_a = quant(prev_h)`
                        // into ONE kernel launch (5 launches -> 1 launch per draft step!).
                        k_g.rms_norm_add_quantize_q8(
                            ws.act_a.as_mut().unwrap(),
                            Some(prev_h_g),
                            &mut ws.mtp_x,
                            d_red,
                            &shn_ref[gi],
                            cfg_ref.eps,
                            b_u,
                            hu,
                        )?;
                        let lm_act = ws.act_a.as_ref();
                        ws.repack.matmul(
                            k_g,
                            &out_w_ref[gi],
                            &mut ws.logits,
                            prev_h_g,
                            lm_act,
                            SplitSrc::None,
                            &mut lm_tmp,
                            b_u,
                        )?;
                    } else {
                        k_g.rms_norm_add_quantize_q8(
                            ws.act_a.as_mut().unwrap(),
                            Some(&mut ws.last_n),
                            &mut ws.mtp_x,
                            d_red,
                            &shn_ref[gi],
                            cfg_ref.eps,
                            b_u,
                            hu,
                        )?;
                        s_g.memcpy_dtod(&ws.mtp_x.slice(0..b_act * h), &mut prev_h_g.slice_mut(0..b_act * h))?;
                        let lm_act = ws.act_a.as_ref();
                        ws.repack.matmul(
                            k_g,
                            &out_w_ref[gi],
                            &mut ws.logits,
                            &ws.last_n,
                            lm_act,
                            SplitSrc::None,
                            &mut lm_tmp,
                            b_u,
                        )?;
                    }
                } else {
                    {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        let d_red = unsafe { &*d_ref[gi].get() };
                        k_g.add_assign(&mut ws.mtp_x, d_red, (b_act * h) as u32)?;
                    }
                    k_g.rms_norm(&mut ws.last_n, &ws.mtp_x, &shn_ref[gi], cfg_ref.eps, b_u, hu)?;
                    if chain_normed_h {
                        s_g.memcpy_dtod(&ws.last_n.slice(0..b_act * h), &mut prev_h_g.slice_mut(0..b_act * h))?;
                    } else {
                        s_g.memcpy_dtod(&ws.mtp_x.slice(0..b_act * h), &mut prev_h_g.slice_mut(0..b_act * h))?;
                    }
                    let lm_act = if uses_act_q8(&out_w_ref[gi], b_act) {
                        quantize_act_rows(k_g, s_g, &mut ws.act_a, &ws.last_n, b_act, h)?
                    } else {
                        None
                    };
                    ws.repack.matmul(
                        k_g,
                        &out_w_ref[gi],
                        &mut ws.logits,
                        &ws.last_n,
                        lm_act,
                        SplitSrc::None,
                        &mut lm_tmp,
                        b_u,
                    )?;
                }
                if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                    k_g.scale(&mut ws.logits, cfg_ref.logit_scale, (b_act * vocab_sh) as u32)?;
                }
                if cfg_ref.final_softcap > 0.0 {
                    k_g.softcap(&mut ws.logits, cfg_ref.final_softcap, (b_act * vocab_sh) as u32)?;
                }
                k_g.argmax_rows_val(
                    &mut ws.best_ids,
                    Some(&mut ws.best_vals),
                    &ws.logits,
                    b_u,
                    vocab_sh as u32,
                    (gi * vocab_sh) as u32,
                )?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let red = unsafe { &mut *o_ref[gi].get() };
                fz.launch_mtp_pack_batch(s_g, red, &ws.best_ids, &ws.best_vals, b_u, gi, world)?;
                nc_all_reduce(
                    graph,
                    gi,
                    world,
                    k_g,
                    s_g,
                    tp_events_ref,
                    o_ref,
                    &mut ws.acc,
                    &mut ws.recv,
                    (b_act * NC_PACK * world) as u32,
                    bar_ref,
                )?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                let red = unsafe { &*o_ref[gi].get() };
                fz.launch_mtp_pick_batch(s_g, &mut ws.ids, &mut chain.draft, b_u, j, MTP_CHAIN_MAX, red, world)
            };

            let mut cap = ws.graph.take();
            let Some(cg) = cap.as_mut() else {
                bail!("MTP batch chain needs the decode graph state");
            };
            let Some(mut chain) = cg.chain.take() else {
                ws.graph = cap;
                bail!("MTP chain buffers missing");
            };
            let mut run = || -> Result<()> {
                // Stage ALL host inputs BEFORE any CUDA graph capture/launch!
                if sync_flat_bt_ref.len() > ws.btable_dev.len() {
                    ws.btable_dev = s_g.alloc_zeros::<u32>(sync_flat_bt_ref.len().next_power_of_two())?;
                }
                if chain_flat_bt_ref.len() > chain.chain_bt.len() {
                    chain.chain_bt = s_g.alloc_zeros::<u32>(chain_flat_bt_ref.len().next_power_of_two())?;
                }
                ws.pinned.upload_async(s_g, sync_toks_ref, &mut ws.ids.slice_mut(0..sync_cap))?;
                ws.pinned.upload_async(s_g, sync_slots_ref, &mut ws.slots_dev.slice_mut(0..sync_cap))?;
                ws.pinned.upload_async(s_g, sync_lens_ref, &mut ws.seq_lens_dev.slice_mut(0..sync_cap))?;
                ws.pinned.upload_async(
                    s_g,
                    sync_flat_bt_ref,
                    &mut ws.btable_dev.slice_mut(0..sync_flat_bt_ref.len()),
                )?;
                ws.pinned.upload_async(s_g, sync_last_row_ref, &mut chain.last_row_idx.slice_mut(0..b_act))?;
                if all_gpu_ring {
                    ws.pinned.upload_async(s_g, sync_ring_idx_ref, &mut chain.h_ring_idx.slice_mut(0..sync_cap))?;
                } else {
                    let mut off = 0usize;
                    for pl in plans {
                        let ms = pl.sync_toks.len();
                        match &pl.h_src {
                            MtpHiddenSrc::Host(host_h) => {
                                ws.pinned.upload_async(
                                    s_g,
                                    host_h,
                                    &mut ws.read_buf.slice_mut(off * h..(off + ms) * h),
                                )?;
                            }
                            MtpHiddenSrc::GpuRing(idxs) => {
                                for (k_i, &flat) in idxs.iter().enumerate() {
                                    let src_off = flat as usize * h;
                                    s_g.memcpy_dtod(
                                        &h_ring_g.slice(src_off..src_off + h),
                                        &mut ws.read_buf.slice_mut((off + k_i) * h..(off + k_i + 1) * h),
                                    )?;
                                }
                            }
                        }
                        off += ms;
                    }
                }
                if n_chain_steps > 0 {
                    ws.pinned.upload_async(
                        s_g,
                        chain_flat_bt_ref,
                        &mut chain.chain_bt.slice_mut(0..chain_flat_bt_ref.len()),
                    )?;
                    let c_lo = MTP_SEQ_SLOTS;
                    let c_hi = max_depth * MTP_SEQ_SLOTS;
                    ws.pinned.upload_async(
                        s_g,
                        &chain_slots_ref[c_lo..c_hi],
                        &mut chain.slots.slice_mut(c_lo..c_hi),
                    )?;
                    ws.pinned.upload_async(
                        s_g,
                        &chain_lens_ref[c_lo..c_hi],
                        &mut chain.seq_lens.slice_mut(c_lo..c_hi),
                    )?;
                }

                let mtp_fp = |ws: &NcGpuWorkspace,
                              kv_g: &PagedKvPool,
                              prev_h_g: &CudaSlice<f32>,
                              h_ring_g: &CudaSlice<f32>,
                              chain: &NcMtpChain| {
                    let mut fp = nc_graph_fingerprint(ws, kv_g, &[]);
                    fp.extend([
                        dev_addr_f32(s_g, prev_h_g),
                        dev_addr_f32(s_g, h_ring_g),
                        chain.slots.device_ptr(s_g).0,
                        chain.seq_lens.device_ptr(s_g).0,
                        chain.draft.device_ptr(s_g).0,
                        chain.h_ring_idx.device_ptr(s_g).0,
                        chain.last_row_idx.device_ptr(s_g).0,
                        chain.chain_bt.device_ptr(s_g).0,
                    ]);
                    fp
                };

                // Stage B: sync pass (CUDA-graphed on bucketed `sync_cap` when all hiddens are GPU-resident!).
                let sync_key: NcMtpSyncGraphKey = (sync_cap as u32, b_act as u32, bt_len as u32);
                let fp = mtp_fp(ws, kv_g, prev_h_g, h_ring_g, &chain);
                if fp != cg.mtp_fingerprint {
                    cg.mtp_graphs.clear();
                    cg.mtp_warm.clear();
                    cg.mtp_sync_graphs.clear();
                    cg.mtp_sync_warm.clear();
                    cg.mtp_fingerprint = fp;
                }
                let mut sync_ran = false;
                if sync_graph_ok && !cg.mtp_sync_graphs.contains_key(&sync_key) && cg.mtp_sync_warm.contains(&sync_key)
                {
                    cg.s.join(s_g)?;
                    cg.s.begin_capture(cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                    let r = sync_body(&cg.k, &cg.s, true, ws, kv_g, prev_h_g, h_ring_g, &mut chain);
                    let g = cg.s.end_capture(cu::CUgraphInstantiate_flags(0));
                    let g = match g {
                        Ok(Some(g)) => g.upload().map(|()| Some(g)),
                        other => other,
                    };
                    if world > 1 {
                        bar_ref.wait();
                    }
                    match (r, g) {
                        (Ok(()), Ok(Some(g))) => {
                            if gi == 0 {
                                let mut n_nodes = 0usize;
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                                unsafe {
                                    let _ = cu::cuGraphGetNodes(g.cu_graph(), std::ptr::null_mut(), &mut n_nodes);
                                }
                                tracing::info!("NemoChonk MTP sync graph captured: key {sync_key:?}, {n_nodes} nodes");
                            }
                            cg.mtp_sync_graphs.insert(sync_key, SendGraph(g));
                        }
                        (r, g) => {
                            tracing::warn!(
                                gpu = gi,
                                sync = ?r.err(),
                                capture = ?g.err(),
                                "NemoChonk MTP sync graph capture failed; eager sync pass"
                            );
                            NC_GRAPH_BROKEN.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
                if sync_graph_ok {
                    if let Some(g) = cg.mtp_sync_graphs.get(&sync_key) {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                        unsafe { cu::cuGraphLaunch(g.0.cu_graph_exec(), s_g.cu_stream()) }.result()?;
                        sync_ran = true;
                    }
                }
                if !sync_ran {
                    sync_body(k_g, s_g, false, ws, kv_g, prev_h_g, h_ring_g, &mut chain)?;
                    let fp = mtp_fp(ws, kv_g, prev_h_g, h_ring_g, &chain);
                    if fp != cg.mtp_fingerprint {
                        cg.mtp_graphs.clear();
                        cg.mtp_warm.clear();
                        cg.mtp_sync_graphs.clear();
                        cg.mtp_sync_warm.clear();
                        cg.mtp_fingerprint = fp;
                    }
                    if sync_graph_ok {
                        cg.mtp_sync_warm.insert(sync_key);
                    }
                }

                // Stage C: draft steps `1..max_depth` (CUDA-graphed per `(B, j, bt_len)`!).
                if any_warm {
                    for j in 1..max_depth {
                        let key: NcMtpGraphKey = (b_act as u32, j as u32, bt_len as u32);
                        let fp = mtp_fp(ws, kv_g, prev_h_g, h_ring_g, &chain);
                        if fp != cg.mtp_fingerprint {
                            cg.mtp_graphs.clear();
                            cg.mtp_warm.clear();
                            cg.mtp_sync_graphs.clear();
                            cg.mtp_sync_warm.clear();
                            cg.mtp_fingerprint = fp;
                        }
                        let mut ran = false;
                        if !cg.mtp_graphs.contains_key(&key) && cg.mtp_warm.contains(&key) {
                            cg.s.join(s_g)?;
                            cg.s.begin_capture(cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                            let r = step_body(&cg.k, &cg.s, true, ws, kv_g, prev_h_g, &mut chain, j);
                            let g = cg.s.end_capture(cu::CUgraphInstantiate_flags(0));
                            let g = match g {
                                Ok(Some(g)) => g.upload().map(|()| Some(g)),
                                other => other,
                            };
                            if world > 1 {
                                bar_ref.wait();
                            }
                            match (r, g) {
                                (Ok(()), Ok(Some(g))) => {
                                    if gi == 0 {
                                        let mut n_nodes = 0usize;
                                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                                        unsafe {
                                            let _ =
                                                cu::cuGraphGetNodes(g.cu_graph(), std::ptr::null_mut(), &mut n_nodes);
                                        }
                                        tracing::info!(
                                            "NemoChonk MTP draft-step graph captured: key {key:?}, {n_nodes} nodes"
                                        );
                                    }
                                    cg.mtp_graphs.insert(key, SendGraph(g));
                                }
                                (r, g) => {
                                    tracing::warn!(
                                        gpu = gi,
                                        step = ?r.err(),
                                        capture = ?g.err(),
                                        "NemoChonk MTP draft-step graph capture failed; eager draft steps"
                                    );
                                    NC_GRAPH_BROKEN.store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                        if let Some(g) = cg.mtp_graphs.get(&key) {
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                            unsafe { cu::cuGraphLaunch(g.0.cu_graph_exec(), s_g.cu_stream()) }.result()?;
                            ran = true;
                        }
                        if !ran {
                            step_body(k_g, s_g, false, ws, kv_g, prev_h_g, &mut chain, j)?;
                            let fp = mtp_fp(ws, kv_g, prev_h_g, h_ring_g, &chain);
                            if fp != cg.mtp_fingerprint {
                                cg.mtp_graphs.clear();
                                cg.mtp_warm.clear();
                                cg.mtp_sync_graphs.clear();
                                cg.mtp_sync_warm.clear();
                                cg.mtp_fingerprint = fp;
                            }
                            if nc_mtp_graph_enabled() {
                                cg.mtp_warm.insert(key);
                            }
                        }
                    }
                }
                Ok(())
            };
            let r = run();
            let toks: Result<Vec<u32>> = match r {
                Ok(()) if gi == 0 && any_warm => {
                    s_g.clone_dtoh(&chain.draft.slice(0..b_act * MTP_CHAIN_MAX)).map_err(Into::into)
                }
                Ok(()) => Ok(Vec::new()),
                Err(e) => Err(e),
            };
            cg.chain = Some(chain);
            ws.graph = cap;
            toks
        })?;
        let draft_flat = outs.into_iter().next().unwrap_or_default();
        let mut results = Vec::with_capacity(b_act);
        for (si, pl) in plans.iter().enumerate() {
            if pl.is_cold || !any_warm || pl.depth == 0 {
                results.push(Vec::new());
            } else {
                let lo = si * MTP_CHAIN_MAX;
                results.push(draft_flat[lo..lo + pl.depth].to_vec());
            }
        }
        Ok(results)
    }
}

/// Source of main-model hidden states for one sequence's MTP sync pass.
enum MtpHiddenSrc {
    /// Flat indices `(slot * MTP_GPU_RING_ROWS + ring_row)` into GPU-resident `MtpHead::h_ring`.
    GpuRing(Vec<u32>),
    /// Legacy host-copied flat f32 buffer `[m_sync * hidden]` (prefill tail warmup / fallback).
    Host(Vec<f32>),
}

/// Prepared per-sequence sync plan for [`NemoChonkBackend::run_mtp_sync_and_chain_batch`].
struct MtpSyncSeqPlan {
    req_idx: usize,
    depth: usize,
    is_cold: bool,
    btable: Vec<u32>,
    kv_pos0: usize,
    sync_toks: Vec<u32>,
    h_src: MtpHiddenSrc,
}

impl NemoChonkBackend {
    /// Consume pending hiddens (GPU-resident `MtpHead::h_ring` when available, else host
    /// `mtp_hiddens`) and build a sync plan for `seq`, advancing its MTP KV ring state.
    fn prepare_mtp_sync_plan(
        &mut self,
        req_idx: usize,
        seq: SeqId,
        tokens: &[u32],
        max_draft: usize,
        max_chain_depth: usize,
    ) -> Option<MtpSyncSeqPlan> {
        let depth = self.cfg.mtp_depth.min(max_draft);
        if depth == 0 || tokens.len() < 2 || self.mtp.is_none() {
            return None;
        }
        let target_pos = tokens.len() - 1;
        let h = self.cfg.hidden;
        let (mtp_blocks, block_size) = {
            let mtp = self.mtp.as_ref().unwrap();
            (mtp.kv_pools[0].num_blocks, mtp.kv_pools[0].block_size)
        };
        let blocks_per_slot = mtp_blocks_per_slot(mtp_blocks);
        let slot_cap = blocks_per_slot * block_size;
        let chain_pad = max_chain_depth.max(depth);

        self.ensure_mtp_seq_state(seq)?;

        // Prefer GPU-resident `h_ring` entries (zero D2H/H2D round-trips!).
        let use_gpu = nc_mtp_dev_hiddens_enabled()
            && self.mtp_states.get(&seq).is_some_and(|st| {
                st.exclusive_ring && st.ring_entries.last().is_some_and(|(p, _)| *p + 1 == target_pos)
            });
        if use_gpu {
            let st = self.mtp_states.get_mut(&seq).unwrap();
            let start_idx =
                st.ring_entries.iter().position(|(p, _)| *p >= st.next_pos).unwrap_or(st.ring_entries.len() - 1);
            let slice = &st.ring_entries[start_idx..];
            let m_sync = slice.len();
            if st.kv_len + m_sync + chain_pad + 4 > slot_cap && st.kv_len >= (blocks_per_slot / 2) * block_size {
                let half_blks = blocks_per_slot / 2;
                st.btable.rotate_left(half_blks);
                st.kv_len -= half_blks * block_size;
            }
            let mut s_toks = Vec::with_capacity(m_sync);
            let mut ring_idx = Vec::with_capacity(m_sync);
            let slot = st.slot;
            for &(p, rr) in slice {
                if p + 1 >= tokens.len() {
                    return None;
                }
                s_toks.push(tokens[p + 1]);
                ring_idx.push((slot * MTP_GPU_RING_ROWS + rr) as u32);
            }
            let kv0 = st.kv_len;
            let was_empty = st.kv_len == 0;
            st.kv_len += m_sync;
            st.next_pos = target_pos;
            st.ring_entries.clear();
            let btable = st.btable.clone();
            let cold = was_empty && tokens.len() > MTP_TAIL_WARMUP && st.kv_len < 4;
            self.mtp_hiddens.remove(&seq);
            return Some(MtpSyncSeqPlan {
                req_idx,
                depth,
                is_cold: cold,
                btable,
                kv_pos0: kv0,
                sync_toks: s_toks,
                h_src: MtpHiddenSrc::GpuRing(ring_idx),
            });
        }

        // Legacy / prefill-tail host path.
        let q = self.mtp_hiddens.get_mut(&seq)?;
        if q.last().is_none_or(|(p, _)| *p + 1 != target_pos) {
            return None;
        }
        let st = self.mtp_states.get_mut(&seq).unwrap();
        let start_idx = q.iter().position(|(p, _)| *p >= st.next_pos).unwrap_or(q.len() - 1);
        let slice = &q[start_idx..];
        let m_sync = slice.len();
        if st.kv_len + m_sync + chain_pad + 4 > slot_cap && st.kv_len >= (blocks_per_slot / 2) * block_size {
            let half_blks = blocks_per_slot / 2;
            st.btable.rotate_left(half_blks);
            st.kv_len -= half_blks * block_size;
        }
        let mut s_toks = Vec::with_capacity(m_sync);
        let mut s_h = Vec::with_capacity(m_sync * h);
        for (p, hv) in slice {
            if *p + 1 >= tokens.len() || hv.len() != h {
                return None;
            }
            s_toks.push(tokens[*p + 1]);
            s_h.extend_from_slice(hv);
        }
        let kv0 = st.kv_len;
        let was_empty = st.kv_len == 0;
        st.kv_len += m_sync;
        st.next_pos = target_pos;
        st.ring_entries.clear();
        q.clear();
        let cold = was_empty && tokens.len() > MTP_TAIL_WARMUP && st.kv_len < 4;
        Some(MtpSyncSeqPlan {
            req_idx,
            depth,
            is_cold: cold,
            btable: st.btable.clone(),
            kv_pos0: kv0,
            sync_toks: s_toks,
            h_src: MtpHiddenSrc::Host(s_h),
        })
    }

    /// Execute one prepared single-sequence plan eagerly (`TLLM_NC_MTP_GRAPH=0` / overflow fallback).
    fn run_mtp_plan_eager(&mut self, pl: &MtpSyncSeqPlan) -> Result<Vec<u32>> {
        let (h_in, ring_idx) = match &pl.h_src {
            MtpHiddenSrc::Host(v) => (Some(v.as_slice()), None),
            MtpHiddenSrc::GpuRing(v) => (None, Some(v.as_slice())),
        };
        let first_tok = self.run_mtp_pass(&pl.btable, pl.kv_pos0, &pl.sync_toks, h_in, ring_idx, false, false)?;
        if pl.is_cold {
            return Ok(vec![]);
        }
        let mut drafted = Vec::with_capacity(pl.depth);
        drafted.push(first_tok);
        let mut cur_tok = first_tok;
        let base_kv_after_sync = pl.kv_pos0 + pl.sync_toks.len();
        for step_idx in 1..pl.depth {
            let next_tok = self.run_mtp_pass(
                &pl.btable,
                base_kv_after_sync + (step_idx - 1),
                &[cur_tok],
                None,
                None,
                true,
                false,
            )?;
            cur_tok = next_tok;
            drafted.push(cur_tok);
        }
        Ok(drafted)
    }

    /// Sequential MTP drafting (`B = 1`): uses GPU-resident `h_ring` + CUDA-graphed sync pass +
    /// CUDA-graphed draft chain when available, falling back cleanly to eager `run_mtp_pass`.
    fn propose_draft_mtp(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let Some(pl) = self.prepare_mtp_sync_plan(0, seq, tokens, max_draft, max_draft) else {
            return Ok(vec![]);
        };
        if pl.depth <= MTP_CHAIN_MAX && pl.sync_toks.len() <= MAX_WS_TOKENS && self.mtp_chain_ready() {
            let mut out = self.run_mtp_sync_and_chain_batch(std::slice::from_ref(&pl))?;
            return Ok(out.pop().unwrap_or_default());
        }
        self.run_mtp_plan_eager(&pl)
    }

    /// Batched MTP drafting (`B >= 2`, vLLM V1 batched EAGLE/MTP drafter): packs all active
    /// sequences into ONE batched ragged MTP sync pass + ONE batched CUDA-graphed `depth`-step
    /// MTP chain (12 TP all-reduces total instead of `12 * B`, reading MTP weights ONCE!).
    fn propose_draft_mtp_batch(&mut self, reqs: &[(SeqId, &[u32], usize)]) -> Result<Vec<Vec<u32>>> {
        let mut results = vec![Vec::new(); reqs.len()];
        if reqs.is_empty() || self.mtp.is_none() {
            return Ok(results);
        }
        if !nc_batch_mtp_draft_enabled() || reqs.len() == 1 || !self.mtp_chain_ready() {
            for (idx, &(seq, toks, md)) in reqs.iter().enumerate() {
                results[idx] = self.propose_draft_mtp(seq, toks, md)?;
            }
            return Ok(results);
        }
        let max_chain_depth = reqs.iter().map(|&(_, _, md)| self.cfg.mtp_depth.min(md)).max().unwrap_or(0);
        if max_chain_depth == 0 || max_chain_depth > MTP_CHAIN_MAX {
            for (idx, &(seq, toks, md)) in reqs.iter().enumerate() {
                results[idx] = self.propose_draft_mtp(seq, toks, md)?;
            }
            return Ok(results);
        }
        let mut plans = Vec::with_capacity(reqs.len());
        for (idx, &(seq, toks, md)) in reqs.iter().enumerate() {
            if let Some(pl) = self.prepare_mtp_sync_plan(idx, seq, toks, md, max_chain_depth) {
                plans.push(pl);
            }
        }
        if plans.is_empty() {
            return Ok(results);
        }
        // Pack into chunks that fit within `(MTP_SEQ_SLOTS, MAX_WS_TOKENS)`; in steady-state
        // decoding (`B <= 32, m_sync <= 2`), ALL sequences fit into a SINGLE batched chunk!
        let mut batch: Vec<MtpSyncSeqPlan> = Vec::with_capacity(plans.len());
        let mut batch_rows = 0usize;
        for pl in plans {
            let ms = pl.sync_toks.len();
            if ms > MAX_WS_TOKENS {
                results[pl.req_idx] = self.run_mtp_plan_eager(&pl)?;
                continue;
            }
            if !batch.is_empty() && (batch.len() >= MTP_SEQ_SLOTS || batch_rows + ms > MAX_WS_TOKENS) {
                let got = self.run_mtp_sync_and_chain_batch(&batch)?;
                for (p, d) in batch.iter().zip(got) {
                    results[p.req_idx] = d;
                }
                batch.clear();
                batch_rows = 0;
            }
            batch_rows += ms;
            batch.push(pl);
        }
        if !batch.is_empty() {
            let got = self.run_mtp_sync_and_chain_batch(&batch)?;
            for (p, d) in batch.iter().zip(got) {
                results[p.req_idx] = d;
            }
        }
        Ok(results)
    }
}

impl Backend for NemoChonkBackend {
    fn info(&self) -> BackendInfo {
        let (num_kv_blocks, block_size) = if let Some(p0) = self.kv_pools.first() {
            (p0.num_blocks, p0.block_size)
        } else {
            (4096, self.kv_block_size)
        };
        BackendInfo { num_kv_blocks, block_size, vocab: self.cfg.vocab, max_context: self.cfg.max_context }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let all_single_decode = items.len() > 1
            && items
                .iter()
                .all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits && it.embed_overrides.is_empty());
        if all_single_decode {
            return self
                .forward_batched_impl(items, HeadMode::AllFull)?
                .into_iter()
                .map(|s| match s {
                    StepLogits::Full(r) => Ok(r),
                    StepLogits::GreedyToken(_) => bail!("unexpected GreedyToken in forward()"),
                })
                .collect();
        }
        let mut out = Vec::new();
        for it in items {
            for s in self.forward_subchunked(it, false)? {
                if let StepLogits::Full(r) = s {
                    out.push(r);
                }
            }
        }
        Ok(out)
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let all_single_decode = items.len() > 1
            && items
                .iter()
                .all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits && it.embed_overrides.is_empty());
        if all_single_decode {
            let all_greedy = fast_greedy.len() == items.len() && fast_greedy.iter().all(|&g| g);
            let mode = if all_greedy { HeadMode::AllGreedy } else { HeadMode::AllFull };
            return self.forward_batched_impl(items, mode);
        }
        let mut out = Vec::new();
        for (idx, it) in items.iter().enumerate() {
            let want_greedy = fast_greedy.get(idx).copied().unwrap_or(false);
            let mut rows = self.forward_subchunked(it, want_greedy)?;
            out.append(&mut rows);
        }
        Ok(out)
    }

    fn device_sampling(&self) -> bool {
        nc_device_sample_enabled() && self.tp.kernels.iter().all(|k| k.has_sample_candidates())
    }

    fn forward_step_sampled(
        &mut self,
        items: &[ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        let want_dev = self.device_sampling() && sampling.iter().any(Option::is_some);
        if want_dev {
            let single_one = items.len() == 1
                && items[0].tokens.len() == 1
                && items[0].need_logits
                && items[0].embed_overrides.is_empty();
            if single_one {
                let fg = fast_greedy.first().copied().unwrap_or(false);
                let sp = sampling.first().copied().flatten();
                return Ok(vec![self.forward_item_core_sampled(&items[0], fg, sp)?]);
            }
            let all_single_decode = items.len() > 1
                && items.iter().all(|it| {
                    it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits && it.embed_overrides.is_empty()
                });
            if all_single_decode {
                return self.forward_batched_sampled(items, fast_greedy, sampling);
            }
        }
        Ok(self.forward_step(items, fast_greedy)?.into_iter().map(StepOutput::Logits).collect())
    }

    fn encode_image(&mut self, width: usize, height: usize, rgb: &[u8]) -> Result<Option<(usize, Vec<f32>)>> {
        let Some(vt) = &self.vision else {
            return Ok(None);
        };
        Ok(Some(vt.forward(width, height, rgb)?))
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("NemoChonk is a chat/completion model; use /v1/chat/completions")
    }

    fn propose_draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let d = self.propose_draft_mtp(seq, tokens, max_draft)?;
        if nc_mtp_accept_hist_every() > 0 {
            if d.is_empty() {
                self.mtp_last_draft.remove(&seq);
            } else {
                self.mtp_last_draft.insert(seq, d.clone());
            }
        }
        Ok(d)
    }

    fn propose_draft_batch(&mut self, reqs: &[(SeqId, &[u32], usize)]) -> Result<Vec<Vec<u32>>> {
        let ds = self.propose_draft_mtp_batch(reqs)?;
        if nc_mtp_accept_hist_every() > 0 {
            for (&(seq, _, _), d) in reqs.iter().zip(&ds) {
                if d.is_empty() {
                    self.mtp_last_draft.remove(&seq);
                } else {
                    self.mtp_last_draft.insert(seq, d.clone());
                }
            }
        }
        Ok(ds)
    }

    fn batched_verify(&self) -> bool {
        self.mtp.is_some()
            && nc_batch_mtp_enabled()
            && nc_mtp_no_replay_enabled()
            && self.batch_rows_model_ok()
            && self.has_verify_snap_kernel()
    }

    fn verify_batch(&mut self, items: &[ForwardItem], greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        let total_rows: usize = items.iter().map(|it| it.tokens.len()).sum();
        let unique_seqs = (0..items.len()).all(|i| (i + 1..items.len()).all(|j| items[i].seq != items[j].seq));
        let can_batched_snap = (1..=MAX_WS_TOKENS).contains(&total_rows)
            && total_rows <= moe_gemv_max()
            && unique_seqs
            && items.iter().all(|it| !it.tokens.is_empty() && it.start_pos > 0)
            && nc_mtp_no_replay_enabled()
            && self.batch_rows_model_ok()
            && self.has_verify_snap_kernel();
        if can_batched_snap {
            let head_mode = if greedy { HeadMode::AllGreedy } else { HeadMode::AllFull };
            return self.verify_batch_snap(items, head_mode);
        }
        // Fallback: per-sequence verification.
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            if greedy {
                let toks = self.verify_draft_greedy(it.seq, it.start_pos, &it.tokens, &it.block_table)?;
                out.push(toks.into_iter().map(StepLogits::GreedyToken).collect());
            } else {
                let rows = self.verify_draft(it.seq, it.start_pos, &it.tokens, &it.block_table)?;
                out.push(rows.into_iter().map(StepLogits::Full).collect());
            }
        }
        Ok(out)
    }

    fn verify_draft(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        let (step_out, hiddens_0, snap, ring_rows) =
            self.verify_core(seq, start_pos, tokens, block_table, HeadMode::AllFull)?;
        let rows: Vec<Vec<f32>> = step_out
            .into_iter()
            .map(|s| match s {
                StepLogits::Full(r) => Ok(r),
                StepLogits::GreedyToken(_) => bail!("unexpected GreedyToken in verify_draft()"),
            })
            .collect::<Result<_>>()?;
        self.pending_verify.insert(
            seq,
            PendingVerify {
                start_pos,
                tokens: tokens.to_vec(),
                block_table: block_table.to_vec(),
                hiddens_0,
                snap,
                ring_rows,
            },
        );
        Ok(rows)
    }

    fn verify_draft_greedy(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<u32>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        let (step_out, hiddens_0, snap, ring_rows) =
            self.verify_core(seq, start_pos, tokens, block_table, HeadMode::AllGreedy)?;
        let toks: Vec<u32> = step_out
            .into_iter()
            .map(|s| match s {
                StepLogits::GreedyToken(t) => Ok(t),
                StepLogits::Full(r) => Ok(r
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0)),
            })
            .collect::<Result<_>>()?;
        self.pending_verify.insert(
            seq,
            PendingVerify {
                start_pos,
                tokens: tokens.to_vec(),
                block_table: block_table.to_vec(),
                hiddens_0,
                snap,
                ring_rows,
            },
        );
        Ok(toks)
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        let Some(pv) = self.pending_verify.remove(&seq) else {
            return;
        };
        let full_end = pv.start_pos + pv.tokens.len();
        let every = nc_mtp_accept_hist_every();
        let mtp_drafted =
            every > 0 && self.mtp_last_draft.remove(&seq).is_some_and(|d| pv.tokens.get(1..) == Some(&d[..]));
        if mtp_drafted {
            // `pv.tokens = [last committed, d_1..d_k]`; the engine commits `1 + accepted` of them
            // (plus the bonus token on a full match, which lands exactly on `full_end`).
            let n_draft = pv.tokens.len().saturating_sub(1);
            let n_acc = if new_computed_len >= full_end {
                n_draft
            } else {
                new_computed_len.saturating_sub(pv.start_pos + 1).min(n_draft)
            };
            self.mtp_accept_hist.record(n_draft, n_acc);
            if self.mtp_accept_hist.rounds.is_multiple_of(every) {
                tracing::info!("NemoChonk MTP acceptance: {}", self.mtp_accept_hist.summary());
            }
        }
        if new_computed_len == full_end {
            // All K draft tokens matched + bonus token sampled: GDP state is ALREADY at `full_end`!
            if !pv.ring_rows.is_empty() {
                self.record_mtp_ring_rows(seq, &pv.ring_rows);
            } else {
                self.record_mtp_hiddens(seq, pv.start_pos, &pv.hiddens_0);
            }
            return;
        }

        let n_keep = new_computed_len.saturating_sub(pv.start_pos).min(pv.tokens.len());
        // Zero-replay fast path: copy the per-token GDP snapshot `snap[row_off + n_keep]` straight
        // back into `seq_states[seq]` in ONE async GPU kernel launch (~5-10 us vs 15-20 ms replay!).
        if nc_mtp_no_replay_enabled() {
            if let Some((epoch, row_off)) = pv.snap {
                if epoch == self.verify_epoch {
                    if let Err(e) = self.restore_verify_snap(seq, row_off + n_keep, pv.start_pos + n_keep) {
                        tracing::warn!(seq, "NemoChonk verify snapshot restore failed: {e:#}");
                    } else {
                        if n_keep > 0 {
                            if pv.ring_rows.len() >= n_keep {
                                self.record_mtp_ring_rows(seq, &pv.ring_rows[..n_keep]);
                            } else if pv.hiddens_0.len() >= n_keep {
                                self.record_mtp_hiddens(seq, pv.start_pos, &pv.hiddens_0[..n_keep]);
                            }
                        }
                        return;
                    }
                }
            }
        }

        if n_keep > 0 && self.verify_graph_ok(n_keep) {
            // Snapshot restore + replay of the accepted prefix in one graphed row forward.
            let r = self.forward_same_seq(
                seq,
                pv.start_pos,
                &pv.tokens[..n_keep],
                &pv.block_table,
                HeadMode::None,
                SameSeqCtl::Restore,
            );
            if let Err(e) = r {
                tracing::warn!(seq, "NemoChonk graphed replay failed: {e:#}");
            }
            if pv.hiddens_0.len() >= n_keep {
                self.record_mtp_hiddens(seq, pv.start_pos, &pv.hiddens_0[..n_keep]);
            }
            return;
        }

        // Restore GPU-resident pre-verification GDP snapshot at `pv.start_pos` via fast D2D copy.
        if let (Some(per_gpu), Some(snaps)) = (self.seq_states.get_mut(&seq), self.saved_gpu_states.get(&seq)) {
            for (gi, (st, snap)) in per_gpu.iter_mut().zip(snaps.iter()).enumerate() {
                let s = &self.tp.streams[gi];
                st.pos = snap.pos;
                for (dst, src) in st.conv_states.iter_mut().zip(snap.conv_states.iter()) {
                    let _ = s.memcpy_dtod(src, dst);
                }
                for (dst, src) in st.delta_states.iter_mut().zip(snap.delta_states.iter()) {
                    let _ = s.memcpy_dtod(src, dst);
                }
            }
        }

        if new_computed_len > pv.start_pos {
            let n_keep = (new_computed_len - pv.start_pos).min(pv.tokens.len());
            if n_keep > 0 {
                let replay_it = ForwardItem {
                    seq,
                    tokens: pv.tokens[..n_keep].to_vec(),
                    start_pos: pv.start_pos,
                    block_table: pv.block_table,
                    need_logits: false,
                    embed_overrides: vec![],
                };
                let _ = self.forward_item_core(&replay_it, HeadMode::None);
                if pv.hiddens_0.len() >= n_keep {
                    self.record_mtp_hiddens(seq, pv.start_pos, &pv.hiddens_0[..n_keep]);
                }
            }
        }
    }

    fn release(&mut self, seq: SeqId) {
        self.seq_states.remove(&seq);
        self.saved_gpu_states.remove(&seq);
        self.pending_verify.remove(&seq);
        self.fallback_tables.remove(&seq);
        self.mtp_hiddens.remove(&seq);
        self.mtp_states.remove(&seq);
        self.mtp_last_draft.remove(&seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_accept_hist_per_position() {
        let mut hs = MtpAcceptHist::default();
        hs.record(3, 3); // full match
        hs.record(3, 1); // p1 ok, p2 rejected
        hs.record(3, 0); // p1 rejected
        hs.record(2, 2); // shorter block, full match
        hs.record(0, 0); // no draft: ignored
        assert_eq!(hs.rounds, 4);
        assert_eq!(hs.drafted, vec![4, 4, 3]);
        assert_eq!(hs.accepted, vec![3, 2, 1]);
        // reached[i]: proposed position i+1 with 1..=i all accepted.
        assert_eq!(hs.reached, vec![4, 3, 1]);
        let s = hs.summary();
        assert!(s.starts_with("rounds=4 accepted/drafted=6/11"), "{s}");
        assert!(s.contains("p2: 2/4=50.0% (cond 66.7%)"), "{s}");
        assert!(s.contains("p3: 1/3=33.3% (cond 100.0%)"), "{s}");
    }

    #[test]
    fn gdp_bounded_log_decay_matches_reference() {
        // Negative ssm_a = -10.0, alpha + dt_bias = 0.0 -> softplus(0) = ln(2), log_decay = -10*ln(2) = -6.93147
        let d = compute_gdp_decay(-10.0, 1.0, -1.0, Some(-20.0));
        let expected = (-10.0f32 * 2.0f32.ln()).exp();
        assert!((d - expected).abs() < 1e-6);

        // Lower-bound clamp at -20.0 triggers when a_neg_exp * softplus(...) < -20.0
        let d_clamped = compute_gdp_decay(-100.0, 5.0, 0.0, Some(-20.0));
        assert!((d_clamped - (-20.0f32).exp()).abs() < 1e-9);
    }

    #[test]
    fn sigmoid_bias_routing_logit_vs_score_space() {
        let logits = vec![0.0f32, 0.1, -0.2, 0.5];
        let bias = vec![2.0f32, -1.0, 0.0, 0.0];

        // In both "logit" and "score" space, bias[0] = +2.0 pushes expert 0 into top-2 alongside expert 3,
        // while the returned expert weights come from `sigmoid(logits)` (NOT biased logits!) scaled by 3.16!
        let picks_logit = route_nc_experts(&logits, Some(&bias), 2, true, true, true, 3.16);
        let picks_score = route_nc_experts(&logits, Some(&bias), 2, true, true, false, 3.16);
        assert_eq!(picks_logit.len(), 2);
        assert_eq!(picks_logit[0].0, 0);
        assert_eq!(picks_logit[1].0, 3);
        let sum_l: f32 = picks_logit.iter().map(|x| x.1).sum();
        let sum_s: f32 = picks_score.iter().map(|x| x.1).sum();
        assert!((sum_l - 3.16).abs() < 1e-5);
        assert!((sum_s - 3.16).abs() < 1e-5);
    }

    #[test]
    fn subchunk_override_slicing_and_greedy_merge() {
        let ov = vec![
            (10usize, Arc::new(vec![1.0f32; 4])),
            (1023usize, Arc::new(vec![2.0f32; 4])),
            (1024usize, Arc::new(vec![3.0f32; 8])),
        ];
        let c0 = slice_overrides_for_subchunk(&ov, 0, 1024, 4);
        assert_eq!(c0.len(), 2);
        assert_eq!(c0[0].0, 10);
        assert_eq!(c0[1].0, 1023);
        let c1 = slice_overrides_for_subchunk(&ov, 1024, 2048, 4);
        assert_eq!(c1.len(), 2);
        assert_eq!(c1[0].0, 0);
        assert_eq!(c1[1].0, 1);

        let merged = assemble_head_outputs(
            HeadMode::AllGreedy,
            32,
            16,
            vec![
                WorkerHeadOut::GreedyShard(vec![(3, 1.5), (12, 9.0)]),
                WorkerHeadOut::GreedyShard(vec![(21, 4.2), (18, 8.9)]),
            ],
        );
        assert!(matches!(merged[0], StepLogits::GreedyToken(21)));
        assert!(matches!(merged[1], StepLogits::GreedyToken(12)));
    }
}

#[cfg(test)]
mod chain_gpu_tests {
    use super::*;

    /// `nc_mtp_pack_best` -> (simulated BF16-wire sum all-reduce) -> `nc_mtp_pick_best` returns the
    /// exact global argmax, first rank winning ties. Skips without a CUDA driver / GPU.
    #[test]
    fn mtp_pack_pick_matches_host_argmax() {
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            _ => {
                eprintln!("no CUDA device; skipping");
                return;
            }
        };
        let s = ctx.default_stream();
        let mut chain = match NcMtpChain::load(&ctx, &s) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("nc_mtp_* kernels missing from PTX ({e:#}); skipping");
                return;
            }
        };
        let bf16_round = |x: f32| f32::from_bits((x.to_bits() + 0x7fff + ((x.to_bits() >> 16) & 1)) & 0xffff_0000);
        let cases: Vec<Vec<(u32, f32)>> = vec![
            vec![(5, 1.5), (131_071, 2.25), (77, -3.0)],
            vec![(9, 7.0), (10, 7.0), (11, 6.999_999)],
            vec![(0, f32::NEG_INFINITY), (16_000_000, -1e-30), (3, -0.5)],
            vec![(123_456, 3.402_823e38), (1, 1.0), (2, 2.0), (4, 4.0), (8, 8.0), (16, 16.0), (32, 32.0), (64, 64.0)],
        ];
        for (ci, ranks) in cases.iter().enumerate() {
            let world = ranks.len();
            let mut sum = vec![0.0f32; NC_PACK * world];
            for (gi, &(id, val)) in ranks.iter().enumerate() {
                let ids = s.clone_htod(&[id]).unwrap();
                let vals = s.clone_htod(&[val]).unwrap();
                let mut out = s.clone_htod(&vec![1.0f32; NC_PACK * world]).unwrap();
                chain.launch_pack(&s, &mut out, &ids, &vals, gi, world).unwrap();
                let host = s.clone_dtoh(&out).unwrap();
                for (a, b) in sum.iter_mut().zip(&host) {
                    *a = bf16_round(*a + bf16_round(*b));
                }
            }
            let red = s.clone_htod(&sum).unwrap();
            let mut ids_out = s.alloc_zeros::<u32>(4).unwrap();
            chain.launch_pick(&s, &mut ids_out, ci, &red, world).unwrap();
            let got = s.clone_dtoh(&ids_out).unwrap()[0];
            let draft = s.clone_dtoh(&chain.draft).unwrap()[ci];
            let mut best = (ranks[0].0, ranks[0].1);
            for &(id, v) in &ranks[1..] {
                if v > best.1 {
                    best = (id, v);
                }
            }
            assert_eq!(got, best.0, "case {ci}");
            assert_eq!(draft, best.0, "case {ci} draft slot");
        }
    }
}

#[cfg(test)]
mod fold_gpu_tests {
    use super::*;
    use tllm_gguf::GgmlType;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() % 20_001) as f32 / 10_000.0 - 1.0
        }
    }

    /// Random `Q8_0` rows `[n_out, n_in]` (per-block f16 scale + 32 int8).
    fn q8(rng: &mut Lcg, n_in: usize, n_out: usize, scale: f32) -> Vec<u8> {
        let mut v = Vec::with_capacity(n_out * n_in / 32 * 34);
        for _ in 0..n_out * n_in / 32 {
            v.extend_from_slice(&half::f16::from_f32(scale * (0.5 + 0.5 * rng.f().abs())).to_bits().to_le_bytes());
            for _ in 0..32 {
                v.push((rng.next() % 255) as u8 ^ 0x80);
            }
        }
        v
    }

    /// Input columns `[c0, c0 + cnt)` of a `Q8_0` `[n_out, n_in]` matrix (the row-parallel shard).
    fn q8_cols(raw: &[u8], n_in: usize, n_out: usize, c0: usize, cnt: usize) -> Vec<u8> {
        let row = n_in / 32 * 34;
        let mut v = Vec::with_capacity(n_out * cnt / 32 * 34);
        for r in 0..n_out {
            v.extend_from_slice(&raw[r * row + c0 / 32 * 34..r * row + (c0 + cnt) / 32 * 34]);
        }
        v
    }

    fn cfg(h: usize, lat: usize, n_exp: usize, top_k: usize) -> NemoChonkConfig {
        NemoChonkConfig {
            hidden: h,
            n_layers: 1,
            vocab: 256,
            max_context: 4096,
            n_q_heads: 4,
            head_dim: 64,
            rope_dim: 0,
            rope_base: 10_000.0,
            eps: 1e-5,
            ln_eps: 1e-6,
            kv_heads_per_layer: vec![1],
            sliding_window: 0,
            is_swa: vec![false],
            sparse_topk: 0,
            indexer_heads: 1,
            indexer_dim: 64,
            ssm_heads: 1,
            ssm_state_dim: 64,
            ssm_inner_dim: 64,
            ssm_conv_kernel: 4,
            ssm_decay_min: None,
            hc_count: 1,
            n_experts: n_exp,
            n_experts_used: top_k,
            moe_latent_size: lat,
            moe_sigmoid: true,
            moe_norm_weights: true,
            expert_weights_scale: 1.0,
            router_bias_on_logits: false,
            sqrelu_clamp: 0.0,
            final_softcap: 0.0,
            logit_scale: 1.0,
            mtp_depth: 0,
        }
    }

    /// `gdp_gate_norm_quant_q8` (one launch) matches the gate + grouped RMSNorm + `ssm_norm` chain
    /// it replaces in `exec_gdp_tokens` (reduction order differs: 128 vs 256 threads).
    #[test]
    fn gdp_fused_gate_norm_matches_chain() {
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            _ => {
                eprintln!("no CUDA device; skipping");
                return;
            }
        };
        let k = Kernels::load(&ctx).unwrap();
        let s = k.stream().clone();
        let mut rng = Lcg(0xabc);
        let (nh, hv) = (8usize, 128usize);
        let (q_k_v, gate_dim) = (3 * nh * hv, nh * hv);
        let total = q_k_v + gate_dim;
        for (t_n, full) in [(1usize, true), (4, true), (3, false)] {
            let v0: Vec<f32> = (0..t_n * gate_dim).map(|_| rng.f()).collect();
            let qkvg = s.clone_htod(&(0..t_n * total).map(|_| 2.0 * rng.f()).collect::<Vec<f32>>()).unwrap();
            let nw_len = if full { gate_dim } else { hv };
            let nw = s.clone_htod(&(0..nw_len).map(|_| 1.0 + 0.5 * rng.f()).collect::<Vec<f32>>()).unwrap();
            let ones = s.clone_htod(&vec![1.0f32; hv]).unwrap();
            let (m, eps) = (t_n as u32, 1e-5f32);
            let mut a = s.clone_htod(&v0).unwrap();
            k.gdp_gate_silu_mul(&mut a, &qkvg, m, total as u32, q_k_v as u32, gate_dim as u32).unwrap();
            if full {
                k.rms_norm_inplace(&mut a, &ones, eps, (t_n * nh) as u32, hv as u32).unwrap();
                k.mul_rows(&mut a, &nw, m, gate_dim as u32).unwrap();
            } else {
                k.rms_norm_inplace(&mut a, &nw, eps, (t_n * nh) as u32, hv as u32).unwrap();
            }
            let mut b = s.clone_htod(&v0).unwrap();
            k.gdp_gate_norm_quant_q8(
                None,
                &mut b,
                &qkvg,
                Some(&nw),
                eps,
                m,
                nh as u32,
                hv as u32,
                total as u32,
                q_k_v as u32,
            )
            .unwrap();
            let (a, b) = (s.clone_dtoh(&a).unwrap(), s.clone_dtoh(&b).unwrap());
            let amax = a.iter().fold(0.0f32, |x, v| x.max(v.abs()));
            let d = a.iter().zip(&b).fold(0.0f32, |x, (p, q)| x.max((p - q).abs()));
            eprintln!("gdp fused norm t_n {t_n} full {full}: max {amax:.3e} diff {d:.3e}");
            assert!(amax > 0.1 && d <= 1e-5 * amax.max(1.0), "t_n {t_n}: diff {d}");
        }
    }

    /// `nc_hc_write_read2_norm_f32` (post-AR hc write fused with the next readout(s) + RMSNorm)
    /// matches `nc_hc_write` followed by `nc_hc_read_norm` (shortcut, then mixer): streams and
    /// readout bit-identical, norms within reduction-order rounding.
    #[test]
    fn hc_write_read2_norm_bit_identical() {
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            _ => {
                eprintln!("no CUDA device; skipping");
                return;
            }
        };
        let k = Kernels::load(&ctx).unwrap();
        let s = k.stream().clone();
        let mut rng = Lcg(0xfeed);
        for (hc, h, rows, two) in
            [(3usize, 2688usize, 1usize, true), (3, 4096, 4, false), (4, 1000, 3, true), (2, 512, 2, true)]
        {
            let mut c = cfg(h, 128, 16, 4);
            c.hc_count = hc;
            let mut ws = NcGpuWorkspace::allocate(&s, &c, &[], 1, 64, 0, MAX_WS_TOKENS, false).unwrap();
            if ws.fuse.is_none() {
                eprintln!("nc_hc_write_read2_norm_f32 missing from PTX; skipping");
                return;
            }
            let rv = |rng: &mut Lcg, n: usize| -> Vec<f32> { (0..n).map(|_| rng.f()).collect() };
            let conn = WideConn {
                read: (0..hc).map(|j| if j == 1 { 0.0 } else { rng.f() }).collect(),
                mix: (0..hc * hc)
                    .map(|i| {
                        if i % 3 == 1 {
                            0.0
                        } else if i == 0 {
                            1.0
                        } else {
                            rng.f()
                        }
                    })
                    .collect(),
                write: (0..hc).map(|j| if j == 0 { 1.0 } else { rng.f() }).collect(),
            };
            let read_a: Vec<f32> = (0..hc).map(|j| if j == 0 { 1.0 } else { rng.f() }).collect();
            let read_b: Vec<f32> = rv(&mut rng, hc);
            let wa = s.clone_htod(&rv(&mut rng, h)).unwrap();
            let wb = s.clone_htod(&rv(&mut rng, h)).unwrap();
            let branch = s.clone_htod(&rv(&mut rng, rows * h)).unwrap();
            let init: Vec<Vec<f32>> = (0..hc).map(|_| rv(&mut rng, ws.streams[0].len())).collect();
            let mut results = Vec::new();
            for fused in [false, true] {
                for (st, v) in ws.streams.iter_mut().zip(&init) {
                    s.memcpy_htod(v, st).unwrap();
                }
                let saved = if fused { None } else { ws.fuse.take() };
                let next = HcNextReads { a: (read_a.as_slice(), &wa), b: two.then_some((read_b.as_slice(), &wb)) };
                let done = hc_write_fused(&k, &s, &mut ws, &branch, &conn, Some(next), c.eps, rows, h).unwrap();
                assert_eq!(done.read_done, fused);
                if !fused {
                    if two {
                        wide_read_norm_gpu(
                            &k,
                            &s,
                            &ws.streams,
                            &read_b,
                            &mut ws.read_buf,
                            &mut ws.tmp,
                            &mut ws.shortcut_buf,
                            &wb,
                            c.eps,
                            rows,
                            h,
                        )
                        .unwrap();
                    }
                    wide_read_norm_gpu(
                        &k,
                        &s,
                        &ws.streams,
                        &read_a,
                        &mut ws.read_buf,
                        &mut ws.tmp,
                        &mut ws.normed,
                        &wa,
                        c.eps,
                        rows,
                        h,
                    )
                    .unwrap();
                    ws.fuse = saved;
                }
                let n = rows * h;
                let mut out: Vec<Vec<f32>> =
                    ws.streams.iter().map(|st| s.clone_dtoh(&st.slice(0..n)).unwrap()).collect();
                out.push(s.clone_dtoh(&ws.normed.slice(0..n)).unwrap());
                out.push(s.clone_dtoh(&ws.read_buf.slice(0..n)).unwrap());
                if two {
                    out.push(s.clone_dtoh(&ws.shortcut_buf.slice(0..n)).unwrap());
                }
                results.push(out);
            }
            for (bi, (a, b)) in results[0].iter().zip(&results[1]).enumerate() {
                if bi != hc && bi != hc + 2 {
                    // Streams and the readout itself are element-wise: bit-identical.
                    let bad = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    assert_eq!(bad, 0, "hc {hc} h {h} rows {rows}: buffer {bi} differs in {bad} elements");
                } else {
                    // Norm outputs: only the sum-of-squares reduction order differs.
                    let d = a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs() / x.abs().max(1e-3)));
                    assert!(d < 1e-5, "hc {hc} h {h} rows {rows}: buffer {bi} rel diff {d}");
                }
            }
            eprintln!("hc {hc} h {h} rows {rows} two {two}: streams bit-identical, norms within 1e-5");
        }
    }

    /// The decode AR fold (`[latent | shared]` in one all-reduce + replicated `latent_up`) gives
    /// the same reduced FFN output as the 2-AR row-parallel path, identical on every rank.
    /// Two ranks on one device (`NC_TEST_GPU`, default 0); skips without a CUDA device.
    #[test]
    fn moe_ar_fold_matches_two_ar_path() {
        if !matches!(std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)), Ok(Ok(_))) {
            eprintln!("no CUDA device; skipping");
            return;
        }
        let dev: usize = std::env::var("NC_TEST_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let world = 2usize;
        let grp = TpGroup::new(&[dev; 2]).unwrap();
        let (h, lat, n_exp, top_k, exp_ff, sh_ff) = (256usize, 128usize, 16usize, 4usize, 128usize, 256usize);
        let c = cfg(h, lat, n_exp, top_k);
        let mut rng = Lcg(0x5eed);
        let router_raw = q8(&mut rng, h, n_exp, 0.02);
        let ld_raw = q8(&mut rng, h, lat, 0.01);
        let lu_raw = q8(&mut rng, lat, h, 0.01);
        let norm_host: Vec<f32> = (0..lat).map(|_| 1.0 + 0.2 * rng.f()).collect();
        let exp_raw: Vec<(Vec<u8>, Vec<u8>)> =
            (0..n_exp).map(|_| (q8(&mut rng, lat, exp_ff, 0.01), q8(&mut rng, exp_ff, lat, 0.01))).collect();
        let sh_raw: Vec<(Vec<u8>, Vec<u8>)> =
            (0..world).map(|_| (q8(&mut rng, h, sh_ff / world, 0.01), q8(&mut rng, sh_ff / world, h, 0.01))).collect();
        let per = n_exp / world;
        let lsh = lat / world;
        let mk = |gi: usize, s: &Arc<CudaStream>, k_g: &Kernels| -> NcFfn {
            let qw = |raw: &[u8], n_in: usize, n_out: usize| {
                QuantWeight::from_raw_slice(GgmlType::Q8_0, raw, n_in, n_out, s, IsqMode::None).unwrap()
            };
            let ncw = |raw: &[u8], n_in: usize, n_out: usize| NcWeight::from_quant(qw(raw, n_in, n_out), k_g).unwrap();
            let up: Vec<QuantWeight> = (0..per).map(|e| qw(&exp_raw[gi * per + e].0, lat, exp_ff)).collect();
            let down: Vec<QuantWeight> = (0..per).map(|e| qw(&exp_raw[gi * per + e].1, exp_ff, lat)).collect();
            let up_ptrs_dev = s.clone_htod(&up.iter().map(|w| dev_addr_u8(s, &w.bytes)).collect::<Vec<_>>()).unwrap();
            let down_ptrs_dev =
                s.clone_htod(&down.iter().map(|w| dev_addr_u8(s, &w.bytes)).collect::<Vec<_>>()).unwrap();
            crate::moe::GroupedMoe::for_stream(s).unwrap();
            NcFfn::Moe {
                hc_moe_read: None,
                pre_exp_norm: None,
                router: ncw(&router_raw, h, n_exp),
                router_bias: None,
                router_bias_dev: None,
                latent_down: Some(ncw(&ld_raw, h, lat)),
                routed_norm: Some(s.clone_htod(&norm_host).unwrap()),
                latent_up_sh: Some(ncw(&q8_cols(&lu_raw, lat, h, gi * lsh, lsh), lsh, h)),
                latent_up_full: Some(ncw(&lu_raw, lat, h)),
                latent_col_start: gi * lsh,
                latent_col_count: lsh,
                experts: NcExperts::Sharded {
                    exp_start: gi * per,
                    gate: None,
                    up,
                    down,
                    gate_ptrs_dev: None,
                    up_ptrs_dev,
                    down_ptrs_dev,
                    gate_ty: GgmlType::Q8_0,
                    up_ty: GgmlType::Q8_0,
                    down_ty: GgmlType::Q8_0,
                },
                shared: Some((None, ncw(&sh_raw[gi].0, h, sh_ff / world), ncw(&sh_raw[gi].1, sh_ff / world, h))),
                act_kind: 2,
            }
        };
        let mut ffns: Vec<NcFfn> = (0..world).map(|gi| mk(gi, &grp.streams[gi], &grp.kernels[gi])).collect();
        let mut wss: Vec<NcGpuWorkspace> = (0..world)
            .map(|gi| NcGpuWorkspace::allocate(&grp.streams[gi], &c, &[], world, 64, 0, MAX_WS_TOKENS, false).unwrap())
            .collect();
        let d_cells: Vec<SyncCell> = (0..world)
            .map(|gi| SyncCell::new(grp.streams[gi].alloc_zeros::<f32>(MAX_WS_TOKENS * h).unwrap()))
            .collect();
        let lat_cells: Vec<SyncCell> = (0..world)
            .map(|gi| SyncCell::new(grp.streams[gi].alloc_zeros::<f32>(MAX_WS_TOKENS * (lat.max(h) + h)).unwrap()))
            .collect();
        let barrier = std::sync::Barrier::new(world);
        for t_n in [1usize, 3, 8] {
            let x_host: Vec<f32> = (0..t_n * h).map(|_| rng.f()).collect();
            let mut outs: Vec<Vec<Vec<f32>>> = Vec::new();
            for fold in [false, true] {
                let mut saved = Vec::new();
                if !fold {
                    for f in ffns.iter_mut() {
                        if let NcFfn::Moe { latent_up_full, .. } = f {
                            saved.push(latent_up_full.take());
                        }
                    }
                }
                let res: Vec<(bool, Vec<f32>)> = std::thread::scope(|sc| {
                    let hs: Vec<_> = wss
                        .iter_mut()
                        .zip(ffns.iter())
                        .enumerate()
                        .map(|(gi, (ws, ffn))| {
                            let (k, s, events) = (&grp.kernels[gi], &grp.streams[gi], &*grp.events);
                            let (c, d_cells, lat_cells, barrier, x_host) =
                                (&c, &d_cells, &lat_cells, &barrier, &x_host);
                            sc.spawn(move || {
                                s.memcpy_htod(x_host, &mut ws.normed.slice_mut(0..t_n * h)).unwrap();
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                                let d_part = unsafe { &mut *d_cells[gi].get() };
                                let reduced = exec_ffn_shard(
                                    gi,
                                    world,
                                    k,
                                    s,
                                    events,
                                    c,
                                    ffn,
                                    &ws.normed,
                                    None,
                                    &ws.normed,
                                    None,
                                    d_part,
                                    lat_cells,
                                    &mut ws.acc,
                                    &mut ws.recv,
                                    &mut ws.ffn_inter,
                                    &mut ws.ffn_up,
                                    &mut ws.moe_r_logits,
                                    &mut ws.moe_z_lat,
                                    &mut ws.moe_z_lat_act,
                                    &mut ws.moe_top_ids,
                                    &mut ws.moe_top_w,
                                    &mut ws.moe_exp_counts,
                                    &mut ws.moe_exp_pairs,
                                    &mut ws.moe_active,
                                    &mut ws.moe_n_active,
                                    &mut ws.moe_inter,
                                    &mut ws.moe_inter_act,
                                    &mut ws.moe_lat_slice,
                                    &mut ws.moe_routed_part,
                                    &mut ws.act_a,
                                    &mut ws.act_b,
                                    &mut ws.repack,
                                    barrier,
                                    t_n,
                                    false,
                                )
                                .unwrap();
                                if !reduced {
                                    all_reduce_coop(
                                        gi,
                                        world,
                                        k,
                                        s,
                                        events,
                                        d_cells,
                                        &mut ws.acc,
                                        &mut ws.recv,
                                        (t_n * h) as u32,
                                        barrier,
                                    )
                                    .unwrap();
                                }
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                                let d = unsafe { &*d_cells[gi].get() };
                                let out = s.clone_dtoh(&d.slice(0..t_n * h)).unwrap();
                                (reduced, out)
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                assert!(res.iter().all(|r| r.0 == fold), "t_n {t_n}: fold flag {fold} not honored");
                assert!(res[1].1 == res[0].1, "t_n {t_n} fold {fold}: ranks differ");
                outs.push(res.into_iter().map(|r| r.1).collect());
                if !fold {
                    for (f, lu) in ffns.iter_mut().zip(saved) {
                        if let NcFfn::Moe { latent_up_full, .. } = f {
                            *latent_up_full = lu;
                        }
                    }
                }
            }
            let (a, b) = (&outs[0][0], &outs[1][0]);
            let amax = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let dmax = a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
            eprintln!("t_n {t_n}: |d| max {amax:.4e}, fold vs 2-AR max diff {dmax:.3e}");
            assert!(amax > 1e-4 && amax.is_finite(), "degenerate output");
            assert!(dmax <= 2e-2 * amax, "t_n {t_n}: fold diverges ({dmax} vs max {amax})");
        }
    }

    /// `nc_gdp_verify_snap_f32` + `nc_copy_multi_f32`: per-token GDP verify snapshots and restore
    /// produce **bit-exact** `(conv_state, delta_state)` and `v_out` vs running single-token
    /// `gdp_fused_tokens` step-by-step, for both single-seq (`B = 1`, `m = 4`) and mixed-length
    /// multi-seq (`B = 4`, lengths `[4, 1, 3, 2]`) at Nano (`nh = 3`) and Flash (`nh = 5`) shapes.
    #[test]
    fn gdp_verify_snap_restore_bit_exact() {
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            _ => {
                eprintln!("no CUDA device; skipping");
                return;
            }
        };
        let k = Kernels::load(&ctx).unwrap();
        let s = k.stream().clone();
        let fz = NcFuseK::for_stream(&s).unwrap();
        assert!(fz.has_gdp_verify_snap(), "nc_gdp_verify_snap_f32 missing from PTX");
        assert!(fz.has_copy_multi(), "nc_copy_multi_f32 missing from PTX");

        let mut rng = Lcg(0x1234_5678);
        let rv = |rng: &mut Lcg, n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| rng.f() * scale).collect() };

        for (nh, nhh, hk, hv, ks, lens) in
            [(3usize, 3usize, 128usize, 64usize, 4usize, vec![4usize]), (5, 3, 128, 64, 4, vec![4, 1, 3, 2])]
        {
            let n_seqs = lens.len();
            let hist = ks - 1;
            let q_dim = nh * hk;
            let k_dim = nhh * q_dim;
            let v_dim = nhh * nh * hv;
            let gate_dim = nh * hv;
            let conv_dim = q_dim + k_dim + v_dim;
            let total_qkvg = conv_dim + gate_dim;
            let ab_dim = nh + nhh * nh;
            let conv_elems = hist * conv_dim;
            let delta_elems = nh * hk * hv;

            let mut row_starts = vec![0u32; n_seqs + 1];
            for (si, &l) in lens.iter().enumerate() {
                row_starts[si + 1] = row_starts[si] + l as u32;
            }
            let total_rows = *row_starts.last().unwrap() as usize;

            let conv_w = s.clone_htod(&rv(&mut rng, conv_dim * ks, 0.3)).unwrap();
            let conv_b = s.clone_htod(&rv(&mut rng, conv_dim, 0.1)).unwrap();
            let a_neg: Vec<f32> = (0..nh).map(|_| -0.5 - 2.0 * rng.f().abs()).collect();
            let a_neg_dev = s.clone_htod(&a_neg).unwrap();
            let dt_bias_dev = s.clone_htod(&rv(&mut rng, nh, 0.5)).unwrap();
            let qkvg_host = rv(&mut rng, total_rows * total_qkvg, 0.5);
            let ab_host = rv(&mut rng, total_rows * ab_dim, 0.5);
            let qkvg_dev = s.clone_htod(&qkvg_host).unwrap();
            let ab_dev = s.clone_htod(&ab_host).unwrap();

            // Initial non-zero states per sequence.
            let init_conv: Vec<Vec<f32>> = (0..n_seqs).map(|_| rv(&mut rng, conv_elems, 0.4)).collect();
            let init_delta: Vec<Vec<f32>> = (0..n_seqs).map(|_| rv(&mut rng, delta_elems, 0.2)).collect();

            // Reference: run each sequence independently 1 token at a time via `gdp_fused_tokens`.
            let mut ref_vout = vec![0.0f32; total_rows * gate_dim];
            let mut ref_conv: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_seqs);
            let mut ref_delta: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_seqs);
            for si in 0..n_seqs {
                let cs = s.clone_htod(&init_conv[si]).unwrap();
                let ds = s.clone_htod(&init_delta[si]).unwrap();
                let cp = s.clone_htod(&[dev_addr_f32(&s, &cs)]).unwrap();
                let dp = s.clone_htod(&[dev_addr_f32(&s, &ds)]).unwrap();
                let mut c_hist = vec![init_conv[si].clone()];
                let mut d_hist = vec![init_delta[si].clone()];
                let r0 = row_starts[si] as usize;
                let mut v1 = s.alloc_zeros::<f32>(gate_dim).unwrap();
                for t in 0..lens[si] {
                    let r = r0 + t;
                    let q1 = s.clone_htod(&qkvg_host[r * total_qkvg..(r + 1) * total_qkvg]).unwrap();
                    let a1 = s.clone_htod(&ab_host[r * ab_dim..(r + 1) * ab_dim]).unwrap();
                    k.gdp_fused_tokens(
                        &mut v1,
                        &q1,
                        &a1,
                        Some(&conv_w),
                        Some(&conv_b),
                        &a_neg_dev,
                        &dt_bias_dev,
                        &cp,
                        &dp,
                        1,
                        nh as u32,
                        nhh as u32,
                        hk as u32,
                        hv as u32,
                        ks as u32,
                        Some(-20.0),
                        false,
                    )
                    .unwrap();
                    let vh = s.clone_dtoh(&v1).unwrap();
                    ref_vout[r * gate_dim..(r + 1) * gate_dim].copy_from_slice(&vh);
                    c_hist.push(s.clone_dtoh(&cs).unwrap());
                    d_hist.push(s.clone_dtoh(&ds).unwrap());
                }
                ref_conv.push(c_hist);
                ref_delta.push(d_hist);
            }

            // Under test: ONE `nc_gdp_verify_snap_f32` launch for all `n_seqs` packed sequences!
            let live_conv: Vec<CudaSlice<f32>> = (0..n_seqs).map(|si| s.clone_htod(&init_conv[si]).unwrap()).collect();
            let live_delta: Vec<CudaSlice<f32>> =
                (0..n_seqs).map(|si| s.clone_htod(&init_delta[si]).unwrap()).collect();
            let c_ptrs = s.clone_htod(&live_conv.iter().map(|b| dev_addr_f32(&s, b)).collect::<Vec<_>>()).unwrap();
            let d_ptrs = s.clone_htod(&live_delta.iter().map(|b| dev_addr_f32(&s, b)).collect::<Vec<_>>()).unwrap();
            let rs_dev = s.clone_htod(&row_starts).unwrap();
            let mut snap_conv = s.alloc_zeros::<f32>(total_rows * conv_elems).unwrap();
            let mut snap_delta = s.alloc_zeros::<f32>(total_rows * delta_elems).unwrap();
            let mut got_vout = s.alloc_zeros::<f32>(total_rows * gate_dim).unwrap();

            fz.launch_gdp_verify_snap(
                &s,
                &mut got_vout,
                &qkvg_dev,
                &ab_dev,
                Some(&conv_w),
                Some(&conv_b),
                &a_neg_dev,
                &dt_bias_dev,
                &c_ptrs,
                &d_ptrs,
                &rs_dev,
                Some(&mut snap_conv),
                Some(&mut snap_delta),
                n_seqs as u32,
                nh as u32,
                nhh as u32,
                hk as u32,
                hv as u32,
                ks as u32,
                Some(-20.0),
            )
            .unwrap();

            // 1. `v_out` bit-exact across all packed rows.
            let got_vout_h = s.clone_dtoh(&got_vout).unwrap();
            let bad_v = got_vout_h.iter().zip(&ref_vout).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(bad_v, 0, "nh={nh} lens={lens:?}: v_out differs in {bad_v} elements");

            // 2. Final live states bit-exact (`n_keep == len_i`).
            for si in 0..n_seqs {
                let lc = s.clone_dtoh(&live_conv[si]).unwrap();
                let ld = s.clone_dtoh(&live_delta[si]).unwrap();
                assert_eq!(lc, ref_conv[si][lens[si]], "seq {si} final conv_state mismatch");
                assert_eq!(ld, ref_delta[si][lens[si]], "seq {si} final delta_state mismatch");
            }

            // 3. Every intermediate `n_keep in 0..lens[si]` restored via `nc_copy_multi_f32` is bit-exact!
            for si in 0..n_seqs {
                let r0 = row_starts[si] as usize;
                for n_keep in 0..lens[si] {
                    let snap_row = r0 + n_keep;
                    let dsts =
                        s.clone_htod(&[dev_addr_f32(&s, &live_conv[si]), dev_addr_f32(&s, &live_delta[si])]).unwrap();
                    let srcs = s
                        .clone_htod(&[
                            dev_addr_f32(&s, &snap_conv) + (snap_row * conv_elems * 4) as u64,
                            dev_addr_f32(&s, &snap_delta) + (snap_row * delta_elems * 4) as u64,
                        ])
                        .unwrap();
                    let clens = s.clone_htod(&[conv_elems as u32, delta_elems as u32]).unwrap();
                    fz.launch_copy_multi(&s, &dsts, &srcs, &clens, 2).unwrap();
                    let rc = s.clone_dtoh(&live_conv[si]).unwrap();
                    let rd = s.clone_dtoh(&live_delta[si]).unwrap();
                    let bad_c =
                        rc.iter().zip(&ref_conv[si][n_keep]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    let bad_d =
                        rd.iter().zip(&ref_delta[si][n_keep]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(bad_c, 0, "seq {si} n_keep {n_keep}: conv_state differs in {bad_c} floats");
                    assert_eq!(bad_d, 0, "seq {si} n_keep {n_keep}: delta_state differs in {bad_d} floats");
                }
            }
            eprintln!("gdp_verify_snap_restore_bit_exact OK: nh={nh} lens={lens:?} (0 bit diffs)");
        }

        // Measure `nc_copy_multi_f32` restore latency at Flash-422B scale (40 GDP layers, nh_sh=5).
        let (n_lin, c_elems, d_elems) = (40usize, 3 * 3520usize, 5 * 128 * 64usize);
        let mut dsts_b = Vec::with_capacity(2 * n_lin);
        let mut srcs_b = Vec::with_capacity(2 * n_lin);
        let mut lens_b = Vec::with_capacity(2 * n_lin);
        let mut bufs_dst = Vec::with_capacity(2 * n_lin);
        let mut bufs_src = Vec::with_capacity(2 * n_lin);
        for _ in 0..n_lin {
            let dc = s.alloc_zeros::<f32>(c_elems).unwrap();
            let sc = s.alloc_zeros::<f32>(c_elems).unwrap();
            dsts_b.push(dev_addr_f32(&s, &dc));
            srcs_b.push(dev_addr_f32(&s, &sc));
            lens_b.push(c_elems as u32);
            bufs_dst.push(dc);
            bufs_src.push(sc);
            let dd = s.alloc_zeros::<f32>(d_elems).unwrap();
            let sd = s.alloc_zeros::<f32>(d_elems).unwrap();
            dsts_b.push(dev_addr_f32(&s, &dd));
            srcs_b.push(dev_addr_f32(&s, &sd));
            lens_b.push(d_elems as u32);
            bufs_dst.push(dd);
            bufs_src.push(sd);
        }
        let d_dev = s.clone_htod(&dsts_b).unwrap();
        let s_dev = s.clone_htod(&srcs_b).unwrap();
        let l_dev = s.clone_htod(&lens_b).unwrap();
        fz.launch_copy_multi(&s, &d_dev, &s_dev, &l_dev, (2 * n_lin) as u32).unwrap();
        s.synchronize().unwrap();
        let iters = 200usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            fz.launch_copy_multi(&s, &d_dev, &s_dev, &l_dev, (2 * n_lin) as u32).unwrap();
        }
        s.synchronize().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("nc_copy_multi_f32 Flash-422B scale (40 GDP layers, 8.24 MB): {us:.1} us/restore");
        drop((bufs_dst, bufs_src));
    }

    /// Correctness + microbenchmark for `nc_gdp_verify_prep_f32` + `nc_gdp_scan_tj8_ks16_f32`
    /// vs `nc_gdp_verify_snap_f32` (and `gdp_fused_tokens`) on Nano-95B (`nh=3`) and Flash-422B
    /// (`nh=5`) shapes across single/batched decode (`B=1,4,5,8`) and speculative verify (`B=1,4,5`).
    #[test]
    fn gdp_fast_scan_verify_and_bench() {
        use cudarc::driver::sys as cu;
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            _ => {
                eprintln!("no CUDA device; skipping");
                return;
            }
        };
        let k = Kernels::load(&ctx).unwrap();
        let s = k.stream().clone();
        let fz = NcFuseK::for_stream(&s).unwrap();
        assert!(fz.has_gdp_verify_snap(), "nc_gdp_verify_snap_f32 missing from PTX");
        assert!(fz.has_gdp_fast(), "nc_gdp_verify_prep_f32 / nc_gdp_scan_tj8_ks16_f32 missing from PTX");

        let func_stats = |name: &str, f: &CudaFunction| {
            let (mut regs, mut loc, mut shm, mut maxt) = (0i32, 0i32, 0i32, 0i32);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let cf = f.cu_function();
                let _ = cu::cuFuncGetAttribute(&mut regs, cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS, cf);
                let _ =
                    cu::cuFuncGetAttribute(&mut loc, cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, cf);
                let _ =
                    cu::cuFuncGetAttribute(&mut shm, cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, cf);
                let _ = cu::cuFuncGetAttribute(
                    &mut maxt,
                    cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                    cf,
                );
            }
            eprintln!("  attr {name:28} regs={regs:3} local_B={loc:4} smem_B={shm:4} max_thr={maxt}");
        };
        eprintln!("=== JIT kernel attributes ===");
        func_stats("nc_gdp_verify_snap_f32", fz.gdp_verify_snap.as_ref().unwrap());
        func_stats("nc_gdp_verify_prep_f32", fz.gdp_verify_prep.as_ref().unwrap());
        func_stats("nc_gdp_scan_tj8_ks16_f32", fz.gdp_scan_tj8_ks16.as_ref().unwrap());

        let max_abs_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, |m, d| if d.is_nan() || d > m { d } else { m })
        };

        let mut ev0: cu::CUevent = std::ptr::null_mut();
        let mut ev1: cu::CUevent = std::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe {
            assert_eq!(cu::cuEventCreate(&mut ev0, 0), cu::cudaError_enum::CUDA_SUCCESS);
            assert_eq!(cu::cuEventCreate(&mut ev1, 0), cu::cudaError_enum::CUDA_SUCCESS);
        }
        let time_op = |warmup: usize, iters: usize, op: &mut dyn FnMut()| -> (f64, f64) {
            for _ in 0..warmup {
                op();
            }
            s.synchronize().unwrap();
            let trials = 5usize;
            let mut gpus = Vec::with_capacity(trials);
            let mut walls = Vec::with_capacity(trials);
            for _ in 0..trials {
                let t0 = std::time::Instant::now();
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuEventRecord(ev0, s.cu_stream());
                }
                for _ in 0..iters {
                    op();
                }
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuEventRecord(ev1, s.cu_stream());
                }
                s.synchronize().unwrap();
                walls.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
                let mut ms = 0.0f32;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuEventElapsedTime(&mut ms, ev0, ev1);
                }
                gpus.push((ms as f64 * 1e3) / iters as f64);
            }
            gpus.sort_by(|a, b| a.total_cmp(b));
            walls.sort_by(|a, b| a.total_cmp(b));
            (gpus[trials / 2], walls[trials / 2])
        };

        {
            let mut wc = s.alloc_zeros::<f32>(1 << 20).unwrap();
            for _ in 0..200 {
                k.scale(&mut wc, 1.0001, 1 << 20).unwrap();
            }
            s.synchronize().unwrap();
        }

        let mut rng = Lcg(0xCAFE_BABE_1234_5678);
        let rv = |rng: &mut Lcg, n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| rng.f() * scale).collect() };

        type GdpFastCase = (&'static str, usize, usize, usize, usize, usize, Vec<usize>, bool, usize, usize);
        let cases: Vec<GdpFastCase> = vec![
            ("Nano  decode B=1 m=1", 3, 3, 128, 64, 4, vec![1], false, 50, 300),
            ("Nano  verify B=1 m=4", 3, 3, 128, 64, 4, vec![4], true, 40, 200),
            ("Nano  verify B=1 m=5", 3, 3, 128, 64, 4, vec![5], true, 40, 200),
            ("Nano  verify B=4 [4,1,3,2]", 3, 3, 128, 64, 4, vec![4, 1, 3, 2], true, 30, 150),
            ("Nano  verify B=4 [4,4,4,4]", 3, 3, 128, 64, 4, vec![4, 4, 4, 4], true, 30, 150),
            ("Nano  verify B=5 [4,4,4,4,4]", 3, 3, 128, 64, 4, vec![4, 4, 4, 4, 4], true, 30, 120),
            ("Nano  decode B=4 [1,1,1,1]", 3, 3, 128, 64, 4, vec![1, 1, 1, 1], false, 40, 200),
            ("Nano  decode B=5 [1;5]", 3, 3, 128, 64, 4, vec![1; 5], false, 40, 200),
            ("Nano  decode B=8 [1;8]", 3, 3, 128, 64, 4, vec![1; 8], false, 40, 200),
            ("Flash decode B=1 m=1", 5, 3, 128, 64, 4, vec![1], false, 50, 300),
            ("Flash verify B=1 m=4", 5, 3, 128, 64, 4, vec![4], true, 40, 200),
            ("Flash verify B=1 m=5", 5, 3, 128, 64, 4, vec![5], true, 40, 200),
            ("Flash verify B=4 [4,1,3,2]", 5, 3, 128, 64, 4, vec![4, 1, 3, 2], true, 30, 150),
            ("Flash verify B=4 [4,4,4,4]", 5, 3, 128, 64, 4, vec![4, 4, 4, 4], true, 30, 150),
            ("Flash verify B=5 [4,4,4,4,4]", 5, 3, 128, 64, 4, vec![4, 4, 4, 4, 4], true, 30, 120),
            ("Flash decode B=4 [1,1,1,1]", 5, 3, 128, 64, 4, vec![1, 1, 1, 1], false, 40, 200),
            ("Flash decode B=5 [1;5]", 5, 3, 128, 64, 4, vec![1; 5], false, 40, 200),
            ("Flash decode B=8 [1;8]", 5, 3, 128, 64, 4, vec![1; 8], false, 40, 200),
            ("Edge  hv=128 B=2 [3,2]", 2, 2, 128, 128, 3, vec![3, 2], true, 20, 50),
        ];

        let mut worst_err = 0.0f32;
        for (label, nh, nhh, hk, hv, ks, lens, with_snap, warmup, iters) in cases {
            let n_seqs = lens.len();
            let hist = ks - 1;
            let q_dim = nh * hk;
            let k_dim = nhh * q_dim;
            let v_dim = nhh * nh * hv;
            let gate_dim = nh * hv;
            let conv_dim = q_dim + k_dim + v_dim;
            let total_qkvg = conv_dim + gate_dim;
            let ab_dim = nh + nhh * nh;
            let conv_elems = hist * conv_dim;
            let delta_elems = nh * hk * hv;

            let mut row_starts = vec![0u32; n_seqs + 1];
            for (si, &l) in lens.iter().enumerate() {
                row_starts[si + 1] = row_starts[si] + l as u32;
            }
            let total_rows = *row_starts.last().unwrap() as usize;
            let all_len1 = lens.iter().all(|&l| l == 1);

            let conv_w = s.clone_htod(&rv(&mut rng, conv_dim * ks, 0.3)).unwrap();
            let conv_b = s.clone_htod(&rv(&mut rng, conv_dim, 0.1)).unwrap();
            let a_neg: Vec<f32> = (0..nh).map(|_| -0.5 - 2.0 * rng.f().abs()).collect();
            let a_neg_dev = s.clone_htod(&a_neg).unwrap();
            let dt_bias_dev = s.clone_htod(&rv(&mut rng, nh, 0.5)).unwrap();
            let qkvg_dev = s.clone_htod(&rv(&mut rng, total_rows * total_qkvg, 0.5)).unwrap();
            let ab_dev = s.clone_htod(&rv(&mut rng, total_rows * ab_dim, 0.5)).unwrap();
            let rs_dev = s.clone_htod(&row_starts).unwrap();
            let init_conv: Vec<Vec<f32>> = (0..n_seqs).map(|_| rv(&mut rng, conv_elems, 0.4)).collect();
            let init_delta: Vec<Vec<f32>> = (0..n_seqs).map(|_| rv(&mut rng, delta_elems, 0.2)).collect();

            let make_states = || {
                let lc: Vec<CudaSlice<f32>> = (0..n_seqs).map(|si| s.clone_htod(&init_conv[si]).unwrap()).collect();
                let ld: Vec<CudaSlice<f32>> = (0..n_seqs).map(|si| s.clone_htod(&init_delta[si]).unwrap()).collect();
                let cp = s.clone_htod(&lc.iter().map(|b| dev_addr_f32(&s, b)).collect::<Vec<_>>()).unwrap();
                let dp = s.clone_htod(&ld.iter().map(|b| dev_addr_f32(&s, b)).collect::<Vec<_>>()).unwrap();
                (lc, ld, cp, dp)
            };

            let conv_out_elems = total_rows * conv_dim;
            let mut scratch = s.alloc_zeros::<f32>(total_rows * (conv_dim + ab_dim)).unwrap();
            let mut snap_conv = s.alloc_zeros::<f32>(total_rows * conv_elems).unwrap();
            let mut snap_delta = s.alloc_zeros::<f32>(total_rows * delta_elems).unwrap();
            let mut v_out = s.alloc_zeros::<f32>(total_rows * gate_dim).unwrap();

            let (ref_lc, ref_ld, ref_cp, ref_dp) = make_states();
            fz.launch_gdp_verify_snap(
                &s,
                &mut v_out,
                &qkvg_dev,
                &ab_dev,
                Some(&conv_w),
                Some(&conv_b),
                &a_neg_dev,
                &dt_bias_dev,
                &ref_cp,
                &ref_dp,
                &rs_dev,
                if with_snap { Some(&mut snap_conv) } else { None },
                if with_snap { Some(&mut snap_delta) } else { None },
                n_seqs as u32,
                nh as u32,
                nhh as u32,
                hk as u32,
                hv as u32,
                ks as u32,
                Some(-20.0),
            )
            .unwrap();
            let ref_v = s.clone_dtoh(&v_out).unwrap();
            let ref_sc = if with_snap { s.clone_dtoh(&snap_conv).unwrap() } else { vec![] };
            let ref_sd = if with_snap { s.clone_dtoh(&snap_delta).unwrap() } else { vec![] };
            let ref_c_end: Vec<Vec<f32>> = ref_lc.iter().map(|b| s.clone_dtoh(b).unwrap()).collect();
            let ref_d_end: Vec<Vec<f32>> = ref_ld.iter().map(|b| s.clone_dtoh(b).unwrap()).collect();

            let rs_arg = if all_len1 { None } else { Some(&rs_dev) };
            let (lc, ld, cp, dp) = make_states();
            fz.launch_gdp_verify_prep(
                &s,
                &mut scratch,
                conv_out_elems,
                &qkvg_dev,
                &ab_dev,
                Some(&conv_w),
                Some(&conv_b),
                &a_neg_dev,
                &dt_bias_dev,
                &cp,
                rs_arg,
                if with_snap { Some(&mut snap_conv) } else { None },
                n_seqs as u32,
                nh as u32,
                nhh as u32,
                hk as u32,
                hv as u32,
                ks as u32,
                Some(-20.0),
            )
            .unwrap();
            fz.launch_gdp_scan_tj8_ks16(
                &s,
                &mut v_out,
                &scratch,
                conv_out_elems,
                &dp,
                rs_arg,
                if with_snap { Some(&mut snap_delta) } else { None },
                n_seqs as u32,
                nh as u32,
                nhh as u32,
                hv as u32,
            )
            .unwrap();
            let mut em = max_abs_diff(&s.clone_dtoh(&v_out).unwrap(), &ref_v);
            if with_snap {
                let ec = max_abs_diff(&s.clone_dtoh(&snap_conv).unwrap(), &ref_sc);
                let ed = max_abs_diff(&s.clone_dtoh(&snap_delta).unwrap(), &ref_sd);
                assert_eq!(ec, 0.0, "{label} snap_conv not exact: {ec}");
                em = em.max(ec).max(ed);
            }
            for si in 0..n_seqs {
                let ec = max_abs_diff(&s.clone_dtoh(&lc[si]).unwrap(), &ref_c_end[si]);
                let ed = max_abs_diff(&s.clone_dtoh(&ld[si]).unwrap(), &ref_d_end[si]);
                assert_eq!(ec, 0.0, "{label} seq {si} conv_state not exact: {ec}");
                em = em.max(ec).max(ed);
            }
            worst_err = worst_err.max(em);
            assert!(em <= 1e-4, "{label} tj8_ks16 error {em}");

            let (snap_gpu, _) = time_op(warmup, iters, &mut || {
                fz.launch_gdp_verify_snap(
                    &s,
                    &mut v_out,
                    &qkvg_dev,
                    &ab_dev,
                    Some(&conv_w),
                    Some(&conv_b),
                    &a_neg_dev,
                    &dt_bias_dev,
                    &ref_cp,
                    &ref_dp,
                    &rs_dev,
                    if with_snap { Some(&mut snap_conv) } else { None },
                    if with_snap { Some(&mut snap_delta) } else { None },
                    n_seqs as u32,
                    nh as u32,
                    nhh as u32,
                    hk as u32,
                    hv as u32,
                    ks as u32,
                    Some(-20.0),
                )
                .unwrap();
            });
            let (fast_gpu, fast_wall) = time_op(warmup, iters, &mut || {
                fz.launch_gdp_verify_prep(
                    &s,
                    &mut scratch,
                    conv_out_elems,
                    &qkvg_dev,
                    &ab_dev,
                    Some(&conv_w),
                    Some(&conv_b),
                    &a_neg_dev,
                    &dt_bias_dev,
                    &cp,
                    rs_arg,
                    if with_snap { Some(&mut snap_conv) } else { None },
                    n_seqs as u32,
                    nh as u32,
                    nhh as u32,
                    hk as u32,
                    hv as u32,
                    ks as u32,
                    Some(-20.0),
                )
                .unwrap();
                fz.launch_gdp_scan_tj8_ks16(
                    &s,
                    &mut v_out,
                    &scratch,
                    conv_out_elems,
                    &dp,
                    rs_arg,
                    if with_snap { Some(&mut snap_delta) } else { None },
                    n_seqs as u32,
                    nh as u32,
                    nhh as u32,
                    hv as u32,
                )
                .unwrap();
            });
            let fused_str = if all_len1 && !with_snap {
                let (fg, _) = time_op(warmup, iters, &mut || {
                    k.gdp_fused_tokens(
                        &mut v_out,
                        &qkvg_dev,
                        &ab_dev,
                        Some(&conv_w),
                        Some(&conv_b),
                        &a_neg_dev,
                        &dt_bias_dev,
                        &ref_cp,
                        &ref_dp,
                        total_rows as u32,
                        nh as u32,
                        nhh as u32,
                        hk as u32,
                        hv as u32,
                        ks as u32,
                        Some(-20.0),
                        n_seqs > 1,
                    )
                    .unwrap();
                });
                format!(" fused={fg:6.2}")
            } else {
                String::new()
            };
            eprintln!(
                "{label:28} snap={snap_gpu:6.2}{fused_str} fast={fast_gpu:5.2}/{fast_wall:5.2} ({:.2}x) err={em:.2e}",
                snap_gpu / fast_gpu
            );
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe {
            let _ = cu::cuEventDestroy_v2(ev0);
            let _ = cu::cuEventDestroy_v2(ev1);
        }
        eprintln!("ALL gdp_fast_scan_verify_and_bench PASS (worst_err={worst_err:.3e})");
    }

    /// Build a small synthetic GPU `NemoChonkBackend` (1 GDP layer + 1 DSA Attention layer,
    /// `hc_count = 3`, Dense FFN, `PagedKvPool`, `NcFuseK`) with deterministic weights for
    /// end-to-end tests of `verify_batch`, zero-replay `truncate_seq`, CUDA graphs, and `forward_step_sampled`.
    fn build_synthetic_backend(seed: u64, enable_graphs: bool) -> Option<NemoChonkBackend> {
        if !matches!(std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)), Ok(Ok(_))) {
            return None;
        }
        let dev: usize = std::env::var("NC_TEST_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let tp = TpGroup::new(&[dev]).unwrap();
        let s = &tp.streams[0];
        let k_g = &tp.kernels[0];
        let mut rng = Lcg(seed);

        let h = 128usize;
        let vocab = 256usize;
        let nh = 2usize;
        let nhh = 3usize;
        let hk = 32usize;
        let hv = 32usize;
        let ks = 4usize;
        let nqh = 4usize;
        let nkvh = 1usize;
        let hd = 32usize;
        let n_ff = 256usize;
        let hc_count = 3usize;
        let block_size = 16usize;

        let mut c = cfg(h, 0, 0, 0);
        c.n_layers = 2;
        c.vocab = vocab;
        c.max_context = 256;
        c.n_q_heads = nqh;
        c.head_dim = hd;
        c.kv_heads_per_layer = vec![0, nkvh];
        c.is_swa = vec![false, false];
        c.sparse_topk = 0;
        c.ssm_heads = nh;
        c.ssm_state_dim = hk;
        c.ssm_inner_dim = nh * hv;
        c.ssm_conv_kernel = ks;
        c.ssm_decay_min = Some(-20.0);
        c.hc_count = hc_count;
        c.mtp_depth = 3;

        let qw_raw = |rng: &mut Lcg, n_in: usize, n_out: usize, sc: f32| {
            let raw = q8(rng, n_in, n_out, sc);
            QuantWeight::from_raw_slice(GgmlType::Q8_0, &raw, n_in, n_out, s, IsqMode::None).unwrap()
        };
        let qw = |rng: &mut Lcg, n_in: usize, n_out: usize, sc: f32| {
            NcWeight::from_quant(qw_raw(rng, n_in, n_out, sc), k_g).unwrap()
        };
        let rv = |rng: &mut Lcg, n: usize, sc: f32| (0..n).map(|_| rng.f() * sc).collect::<Vec<f32>>();
        let nw =
            |rng: &mut Lcg, n: usize| s.clone_htod(&(0..n).map(|_| 1.0 + 0.1 * rng.f()).collect::<Vec<_>>()).unwrap();

        let mk_hc = |rng: &mut Lcg| WideConn {
            read: vec![0.7, 0.2, 0.1],
            mix: vec![
                0.9,
                0.05 * rng.f(),
                0.05 * rng.f(),
                0.05 * rng.f(),
                0.9,
                0.05 * rng.f(),
                0.05 * rng.f(),
                0.05 * rng.f(),
                0.9,
            ],
            write: vec![0.8, 0.15, 0.05],
        };

        let q_dim = nh * hk;
        let k_dim = nhh * q_dim;
        let v_dim = nhh * nh * hv;
        let gate_dim = nh * hv;
        let conv_dim = q_dim + k_dim + v_dim;
        let total_qkvg = conv_dim + gate_dim;
        let ab_dim = nh + nhh * nh;

        let l0 = NcLayer {
            hc_attn: mk_hc(&mut rng),
            mixer_norm: nw(&mut rng, h),
            mixer: NcMixer::Gdp {
                linear_slot: 0,
                nh_sh: nh,
                num_hh: nhh,
                head_k: hk,
                head_v: hv,
                wqkv_gate: NcColProj::Fused(qw(&mut rng, h, total_qkvg, 0.05)),
                w_ab: NcColProj::Fused(qw(&mut rng, h, ab_dim, 0.05)),
                conv_w: Some(s.clone_htod(&rv(&mut rng, conv_dim * ks, 0.2)).unwrap()),
                conv_b: Some(s.clone_htod(&rv(&mut rng, conv_dim, 0.05)).unwrap()),
                a_neg_exp_dev: s.clone_htod(&[-1.2f32, -0.8]).unwrap(),
                dt_bias_dev: s.clone_htod(&[0.1f32, -0.2]).unwrap(),
                ssm_norm: Some(nw(&mut rng, hv)),
                wo: qw(&mut rng, gate_dim, h, 0.05),
            },
            hc_ffn: mk_hc(&mut rng),
            ffn_norm: Some(nw(&mut rng, h)),
            ffn: NcFfn::Dense {
                gate: None,
                up: qw(&mut rng, h, n_ff, 0.05),
                down: qw(&mut rng, n_ff, h, 0.05),
                act_kind: 2,
            },
        };
        let l1 = NcLayer {
            hc_attn: mk_hc(&mut rng),
            mixer_norm: nw(&mut rng, h),
            mixer: NcMixer::Attention {
                attn_slot: 0,
                nqh_sh: nqh,
                nkvh_sh: nkvh,
                wq: qw(&mut rng, h, nqh * hd, 0.05),
                wk: qw(&mut rng, h, nkvh * hd, 0.05),
                wv: qw(&mut rng, h, nkvh * hd, 0.05),
                wo: qw(&mut rng, nqh * hd, h, 0.05),
                q_norm: Some(nw(&mut rng, hd)),
                k_norm: Some(nw(&mut rng, hd)),
                indexer: None,
            },
            hc_ffn: mk_hc(&mut rng),
            ffn_norm: Some(nw(&mut rng, h)),
            ffn: NcFfn::Dense {
                gate: None,
                up: qw(&mut rng, h, n_ff, 0.05),
                down: qw(&mut rng, n_ff, h, 0.05),
                act_kind: 2,
            },
        };
        let layers_0 = vec![l0, l1];
        let token_embd = vec![qw_raw(&mut rng, h, vocab, 0.1)];
        let output = vec![qw(&mut rng, h, vocab, 0.1)];
        let output_norm = vec![nw(&mut rng, h)];
        let ones_head_v = vec![s.clone_htod(&vec![1.0f32; hv]).unwrap()];
        let kv_dims = vec![nkvh * hd];
        let kv_pools = vec![PagedKvPool::allocate(s, 64, block_size, kv_dims.clone(), KvDtype::F16).unwrap()];
        let ws = vec![NcGpuWorkspace::allocate(s, &c, &layers_0, 1, vocab, 1, MAX_WS_TOKENS, false).unwrap()];
        let ws_o_cells = vec![SyncCell::new(s.alloc_zeros::<f32>(MAX_WS_TOKENS * h).unwrap())];
        let ws_d_cells = vec![SyncCell::new(s.alloc_zeros::<f32>(MAX_WS_TOKENS * h).unwrap())];
        let ws_lat_cells = vec![SyncCell::new(s.alloc_zeros::<f32>(MAX_WS_TOKENS * 2 * h).unwrap())];

        let mut backend = NemoChonkBackend {
            cfg: c,
            tp,
            world: 1,
            vocab_sh: vocab,
            kv_dtype: KvDtype::F16,
            kv_block_size: block_size,
            kv_dims,
            n_idx_layers: 0,
            pending_kv_opts: None,
            img_break_emb: None,
            token_embd,
            embd_idx: vec![0],
            layers: vec![layers_0],
            hc_head_read: vec![0.6, 0.25, 0.15],
            output_norm,
            output,
            ones_head_v,
            kv_pools,
            dsa_idx_pools: vec![vec![]],
            ws,
            ws_o_cells,
            ws_d_cells,
            ws_lat_cells,
            pf_cap: 0,
            pf_ws: Vec::new(),
            pf_o_cells: Vec::new(),
            pf_d_cells: Vec::new(),
            pf_lat_cells: Vec::new(),
            linear_conv_dims: vec![conv_dim],
            linear_state_elems: vec![nh * hk * hv],
            seq_states: HashMap::new(),
            saved_gpu_states: HashMap::new(),
            pending_verify: HashMap::new(),
            verify_epoch: 0,
            fallback_tables: HashMap::new(),
            next_fallback_block: 0,
            mtp_hiddens: HashMap::new(),
            mtp_states: HashMap::new(),
            mtp_accept_hist: MtpAcceptHist::default(),
            mtp_last_draft: HashMap::new(),
            vision: None,
            mtp: None,
        };
        backend.configure_runtime(enable_graphs, "spin").unwrap();
        Some(backend)
    }

    /// End-to-end test: `verify_batch` (`B = 4` mixed draft lengths `[4, 1, 4, 3]` + `B = 2`
    /// with CUDA graph warm -> capture -> replay!) + zero-replay `truncate_seq` matches
    /// per-sequence single-token `forward` on both logits and post-truncate GDP states!
    #[test]
    fn batched_verify_end_to_end_matches_single_token_decode() {
        let Some(mut b_ref) = build_synthetic_backend(0x7777, false) else {
            eprintln!("no CUDA device; skipping");
            return;
        };
        let mut b_test = build_synthetic_backend(0x7777, true).unwrap();

        // Prefill 4 sequences with distinct prompt lengths & block tables.
        let prompts: [(SeqId, Vec<u32>, Vec<u32>); 4] = [
            (10, vec![1, 5, 9], vec![0, 1]),
            (11, vec![2, 6, 10, 14, 18], vec![2, 3]),
            (12, vec![3, 7], vec![4, 5]),
            (13, vec![4, 8, 12, 16], vec![6, 7]),
        ];
        for (seq, toks, bt) in &prompts {
            let it = ForwardItem {
                seq: *seq,
                tokens: toks.clone(),
                start_pos: 0,
                block_table: bt.clone(),
                need_logits: true,
                embed_overrides: vec![],
            };
            let _ = b_ref.forward(std::slice::from_ref(&it)).unwrap();
            let _ = b_test.forward(std::slice::from_ref(&it)).unwrap();
        }

        // Batched verify: mixed draft lengths [4, 1, 4, 3], mixed n_keep [2, 1, 3, 2].
        let v_toks: [Vec<u32>; 4] = [vec![20, 21, 22, 23], vec![30], vec![40, 41, 42, 43], vec![50, 51, 52]];
        let n_keeps = [2usize, 1, 3, 2];
        let v_items: Vec<ForwardItem> = prompts
            .iter()
            .zip(&v_toks)
            .map(|((seq, p, bt), vt)| ForwardItem {
                seq: *seq,
                tokens: vt.clone(),
                start_pos: p.len(),
                block_table: bt.clone(),
                need_logits: true,
                embed_overrides: vec![],
            })
            .collect();

        // Reference: decode each sequence's `n_keep` tokens 1 token at a time.
        let mut ref_logits: Vec<Vec<Vec<f32>>> = Vec::new();
        for (i, ((seq, p, bt), vt)) in prompts.iter().zip(&v_toks).enumerate() {
            let mut seq_rows = Vec::new();
            for (t, &tok) in vt.iter().take(n_keeps[i]).enumerate() {
                let r = b_ref
                    .forward(&[ForwardItem {
                        seq: *seq,
                        tokens: vec![tok],
                        start_pos: p.len() + t,
                        block_table: bt.clone(),
                        need_logits: true,
                        embed_overrides: vec![],
                    }])
                    .unwrap();
                seq_rows.push(r.into_iter().next().unwrap());
            }
            ref_logits.push(seq_rows);
        }

        // Under test: ONE `verify_batch` + zero-replay `truncate_seq` for each sequence!
        let got_batch = b_test.verify_batch(&v_items, false).unwrap();
        assert_eq!(got_batch.len(), 4);
        assert!(b_test.saved_gpu_states.is_empty(), "VerifySnap must not allocate legacy saved_gpu_states");
        for (i, (rows, ref_rows)) in got_batch.iter().zip(&ref_logits).enumerate() {
            assert_eq!(rows.len(), v_toks[i].len());
            for (t, ref_r) in ref_rows.iter().enumerate() {
                let StepLogits::Full(got_r) = &rows[t] else { panic!("expected Full logits") };
                let d = got_r.iter().zip(ref_r).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(d < 5e-3, "seq {i} row {t} verify_batch logit diff {d}");
            }
        }
        for (i, (seq, p, _)) in prompts.iter().enumerate() {
            b_test.truncate_seq(*seq, p.len() + n_keeps[i]);
        }
        assert!(b_test.saved_gpu_states.is_empty(), "zero-replay truncate_seq must not touch saved_gpu_states");

        // Follow-up single-token decode after zero-replay truncate MUST match reference!
        for step in 0..2usize {
            let follow_tok = 80u32 + step as u32;
            for (i, (seq, p, bt)) in prompts.iter().enumerate() {
                let pos = p.len() + n_keeps[i] + step;
                let it = ForwardItem {
                    seq: *seq,
                    tokens: vec![follow_tok + i as u32],
                    start_pos: pos,
                    block_table: bt.clone(),
                    need_logits: true,
                    embed_overrides: vec![],
                };
                let r_ref = b_ref.forward(std::slice::from_ref(&it)).unwrap().pop().unwrap();
                let r_got = b_test.forward(std::slice::from_ref(&it)).unwrap().pop().unwrap();
                let d = r_got.iter().zip(&r_ref).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(d < 5e-3, "post-truncate follow step {step} seq {i} logit diff {d}");
            }
        }

        // Now exercise `B = 2` CUDA-graphed `verify_batch` across 3 rounds (warm -> capture -> replay!).
        for round in 0..3usize {
            let base =
                [prompts[0].1.len() + n_keeps[0] + 2 + round * 2, prompts[2].1.len() + n_keeps[2] + 2 + round * 2];
            let items2 = vec![
                ForwardItem {
                    seq: 10,
                    tokens: vec![100 + round as u32, 110 + round as u32, 120, 130],
                    start_pos: base[0],
                    block_table: prompts[0].2.clone(),
                    need_logits: true,
                    embed_overrides: vec![],
                },
                ForwardItem {
                    seq: 12,
                    tokens: vec![140 + round as u32, 150 + round as u32, 160, 170],
                    start_pos: base[1],
                    block_table: prompts[2].2.clone(),
                    need_logits: true,
                    embed_overrides: vec![],
                },
            ];
            let got2 = b_test.verify_batch(&items2, false).unwrap();
            for (k_i, it) in items2.iter().enumerate() {
                for t in 0..2 {
                    let r_ref = b_ref
                        .forward(&[ForwardItem {
                            seq: it.seq,
                            tokens: vec![it.tokens[t]],
                            start_pos: it.start_pos + t,
                            block_table: it.block_table.clone(),
                            need_logits: true,
                            embed_overrides: vec![],
                        }])
                        .unwrap()
                        .pop()
                        .unwrap();
                    let StepLogits::Full(r_got) = &got2[k_i][t] else { panic!("expected Full") };
                    let d = r_got.iter().zip(&r_ref).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(d < 5e-3, "graphed B=2 round {round} seq_idx {k_i} t {t}: diff {d}");
                }
                b_test.truncate_seq(it.seq, it.start_pos + 2);
            }
        }
        let n_graphs = b_test.ws[0].graph.as_ref().map_or(0, |g| g.batch_graphs.len());
        assert!(n_graphs >= 1, "expected B=2 VerifySnap CUDA graph to be captured");

        // Also test single-seq `B = 1` `verify_draft` & `verify_draft_greedy` across every
        // `n_keep in [0, 1, 2, 3, 4]` (zero replay on every partial/rollback case!).
        let mut cur_pos = prompts[1].1.len() + n_keeps[1] + 2;
        for n_keep in [0usize, 1, 2, 3, 4] {
            let vtoks = [180u32 + n_keep as u32, 185, 190, 195];
            let got_g = b_test.verify_draft_greedy(11, cur_pos, &vtoks, &prompts[1].2).unwrap();
            assert_eq!(got_g.len(), 4);
            for t in 0..n_keep {
                let r_ref = b_ref
                    .forward(&[ForwardItem {
                        seq: 11,
                        tokens: vec![vtoks[t]],
                        start_pos: cur_pos + t,
                        block_table: prompts[1].2.clone(),
                        need_logits: true,
                        embed_overrides: vec![],
                    }])
                    .unwrap()
                    .pop()
                    .unwrap();
                let argmax_ref = r_ref.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 as u32;
                assert_eq!(got_g[t], argmax_ref, "B=1 verify_draft_greedy n_keep={n_keep} t={t}");
            }
            b_test.truncate_seq(11, cur_pos + n_keep);
            cur_pos += n_keep;
            // Verify follow-up token matches reference after `truncate_seq(cur_pos)`.
            let probe = ForwardItem {
                seq: 11,
                tokens: vec![200 + n_keep as u32],
                start_pos: cur_pos,
                block_table: prompts[1].2.clone(),
                need_logits: true,
                embed_overrides: vec![],
            };
            let r_ref = b_ref.forward(std::slice::from_ref(&probe)).unwrap().pop().unwrap();
            let r_got = b_test.forward(std::slice::from_ref(&probe)).unwrap().pop().unwrap();
            let d = r_got.iter().zip(&r_ref).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(d < 5e-3, "B=1 post-truncate n_keep={n_keep} probe diff {d}");
            cur_pos += 1;
        }
        assert!(b_test.saved_gpu_states.is_empty(), "B=1 VerifySnap must never fall back to legacy replay");
        eprintln!("batched_verify_end_to_end OK (captured {n_graphs} batch verify graph(s), B=1/2/4 zero replay)");
    }

    /// TP-sharded GPU sampling (`run_device_sample_head` + `merge_sampled_shards` + `forward_step_sampled`):
    /// matches full-logits CPU `reference_candidates`, exact argmax, exact rank-salted Gumbel-max
    /// distribution across 4 shards, selective fallback for unproven rows, and end-to-end `B=1` / `B=3`.
    #[test]
    fn tp_sharded_device_sample_matches_full_logits() {
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            _ => {
                eprintln!("no CUDA device; skipping");
                return;
            }
        };
        let k = Kernels::load(&ctx).unwrap();
        if !k.has_sample_candidates() {
            eprintln!("sample_candidates_f32 missing from PTX; skipping");
            return;
        }
        let s = k.stream().clone();

        // 1. Multi-shard reduction & merge (world = 4, vocab_sh = 4096 -> vocab = 16384, B = 4 rows).
        let world = 4usize;
        let vocab_sh = 4096usize;
        let vocab = world * vocab_sh;
        let b_n = 4usize;
        let mut rng = Lcg(0x9876_5432);
        let mut full_logits = vec![vec![0.0f32; vocab]; b_n];
        for bi in 0..b_n {
            for j in 0..vocab {
                full_logits[bi][j] = if bi == 3 {
                    // Row 3: flat distribution -> forces `plan` fallback (`need_full`!).
                    -0.001 * (j as f32)
                } else {
                    -6.0 + 3.0 * rng.f()
                };
            }
            if bi < 3 {
                // Plant distinct peaks spread across all 4 shards!
                for p in 0..32usize {
                    let gid = ((p * 7 + bi * 13) % world) * vocab_sh + (p * 97 + bi * 31) % vocab_sh;
                    full_logits[bi][gid] = 8.0 - 0.15 * (p as f32);
                }
            }
        }

        let mut srng = tllm_core::sampler::Rng::new(42);
        let params = [
            tllm_core::sampler::SamplingParams { temperature: 0.0, ..Default::default() }, // row 0: greedy
            tllm_core::sampler::SamplingParams { temperature: 0.8, ..Default::default() }, // row 1: unfiltered Gumbel
            tllm_core::sampler::SamplingParams {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.9,
                min_p: 0.05,
                ..Default::default()
            }, // row 2: filtered prefix
            tllm_core::sampler::SamplingParams { temperature: 1.0, top_p: 0.95, ..Default::default() }, // row 3: flat -> fallback
        ];
        let fast_greedy = [true, false, false, false];
        let sampling: Vec<Option<DeviceSampling>> =
            params.iter().map(|p| DeviceSampling::for_params(p, &mut srng)).collect();
        let inv_t: Vec<f32> = sampling.iter().map(|sp| sp.map_or(1.0, |r| r.inv_temperature())).collect();
        let seeds: Vec<u64> = sampling.iter().map(|sp| sp.map_or(0, |r| r.seed)).collect();

        let c = cfg(128, 0, 0, 0);
        let mut ws = NcGpuWorkspace::allocate(&s, &c, &[], world, vocab_sh, 0, MAX_WS_TOKENS, false).unwrap();
        let mut shards = Vec::with_capacity(world);
        for gi in 0..world {
            let mut sh_buf = Vec::with_capacity(b_n * vocab_sh);
            for row in &full_logits {
                sh_buf.extend_from_slice(&row[gi * vocab_sh..(gi + 1) * vocab_sh]);
            }
            s.memcpy_htod(&sh_buf, &mut ws.logits.slice_mut(0..b_n * vocab_sh)).unwrap();
            let res = run_device_sample_head(&k, &s, &mut ws, gi, b_n, vocab_sh, &inv_t, &seeds, 128).unwrap();
            shards.push(WorkerHeadOut::SampledShard(res));
        }

        let (outs, need_full) = merge_sampled_shards(shards, &fast_greedy, &sampling, &inv_t);
        // Row 0: exact greedy argmax across all 4 shards.
        let ref_argmax0 =
            full_logits[0].iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 as u32;
        assert!(matches!(outs[0], Some(StepOutput::Logits(StepLogits::GreedyToken(t))) if t == ref_argmax0));
        // Row 1 & 2: proven on device (`Candidates`), exact top-20 prefix & normalizers vs CPU reference.
        for bi in [1usize, 2] {
            let Some(StepOutput::Candidates(cand)) = &outs[bi] else {
                panic!("row {bi} should be served by device candidates");
            };
            let ref_c = tllm_core::device_sample::reference_candidates(&full_logits[bi], inv_t[bi], 32, |_| 0.0);
            assert!((cand.max - ref_c.max).abs() < 1e-5, "row {bi} max mismatch");
            assert!((cand.sum_exp_t - ref_c.sum_exp_t).abs() / ref_c.sum_exp_t < 1e-3, "row {bi} sum_exp_t mismatch");
            assert!((cand.sum_exp_1 - ref_c.sum_exp_1).abs() / ref_c.sum_exp_1 < 1e-3, "row {bi} sum_exp_1 mismatch");
            assert!(cand.ids.len() >= 20, "row {bi} prefix too short: {}", cand.ids.len());
            assert_eq!(&cand.ids[..20], &ref_c.ids[..20], "row {bi} top-20 ids mismatch");
            assert_eq!(&cand.logits[..20], &ref_c.logits[..20], "row {bi} top-20 logits mismatch");
        }
        // Row 3: flat distribution must trigger fallback (`need_full == [3]`).
        assert_eq!(need_full, vec![3]);

        // 2. Statistical check: multi-shard Gumbel-max (4 shards x 4 tokens = 16 vocab, 4000 draws)
        // matches exact softmax(l / T), proving rank-salted seeds are i.i.d. across TP shards!
        let sm_vocab_sh = 4usize;
        let sm_vocab = world * sm_vocab_sh;
        let sm_logits: Vec<f32> = (0..sm_vocab).map(|j| 0.4 * ((j as f32) - 7.5).cos() + 0.1 * (j as f32)).collect();
        let temp = 0.9f32;
        let inv_temp = 1.0 / temp;
        let sm_max = sm_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sm_exps: Vec<f64> = sm_logits.iter().map(|&l| (((l - sm_max) * inv_temp) as f64).exp()).collect();
        let sm_tot: f64 = sm_exps.iter().sum();
        let sm_probs: Vec<f64> = sm_exps.iter().map(|e| e / sm_tot).collect();

        let draws = 4000usize;
        let batch = 64usize;
        let mut counts = vec![0u64; sm_vocab];
        let mut ws_sm = NcGpuWorkspace::allocate(&s, &c, &[], world, sm_vocab_sh, 0, MAX_WS_TOKENS, false).unwrap();
        let inv_t_b = vec![inv_temp; batch];
        let mut draw_rng = tllm_core::sampler::Rng::new(0xdead_beef);
        let mut done = 0usize;
        while done < draws {
            let n = (draws - done).min(batch);
            let seeds_b: Vec<u64> = (0..n).map(|_| draw_rng.next_u64()).collect();
            let mut sh_outs = Vec::with_capacity(world);
            for gi in 0..world {
                let mut tiled = Vec::with_capacity(n * sm_vocab_sh);
                for _ in 0..n {
                    tiled.extend_from_slice(&sm_logits[gi * sm_vocab_sh..(gi + 1) * sm_vocab_sh]);
                }
                s.memcpy_htod(&tiled, &mut ws_sm.logits.slice_mut(0..n * sm_vocab_sh)).unwrap();
                sh_outs.push(
                    run_device_sample_head(&k, &s, &mut ws_sm, gi, n, sm_vocab_sh, &inv_t_b[..n], &seeds_b, 4).unwrap(),
                );
            }
            for bi in 0..n {
                let r_sh: Vec<SampleCandidates> = (0..world).map(|gi| sh_outs[gi][bi].0.clone()).collect();
                let r_sc: Vec<f32> = (0..world).map(|gi| sh_outs[gi][bi].1).collect();
                let merged = merge_shards(&r_sh, &r_sc, inv_temp);
                counts[merged.gumbel_token as usize] += 1;
            }
            done += n;
        }
        let chi2: f64 = counts
            .iter()
            .zip(&sm_probs)
            .map(|(&o, &p)| {
                let e = p * draws as f64;
                (o as f64 - e).powi(2) / e
            })
            .sum();
        assert!(chi2 < 45.0, "multi-shard Gumbel chi2 too large: {chi2:.1} (dof=15)");

        // 3. End-to-end `forward_step_sampled` on `NemoChonkBackend` for `B = 1` and `B = 3`.
        let mut be = build_synthetic_backend(0x4321, true).unwrap();
        assert!(be.device_sampling());
        for seq in 0..3u64 {
            let _ = be
                .forward(&[ForwardItem {
                    seq,
                    tokens: vec![1 + seq as u32, 2 + seq as u32],
                    start_pos: 0,
                    block_table: vec![seq as u32],
                    need_logits: true,
                    embed_overrides: vec![],
                }])
                .unwrap();
        }
        let sp_gumbel = DeviceSampling::for_params(
            &tllm_core::sampler::SamplingParams { temperature: 0.7, top_p: 0.9, ..Default::default() },
            &mut srng,
        );
        let out1 = be
            .forward_step_sampled(
                &[ForwardItem {
                    seq: 0,
                    tokens: vec![10],
                    start_pos: 2,
                    block_table: vec![0],
                    need_logits: true,
                    embed_overrides: vec![],
                }],
                &[false],
                &[sp_gumbel],
            )
            .unwrap();
        assert_eq!(out1.len(), 1);
        assert!(matches!(out1[0], StepOutput::Candidates(_)));

        let items3: Vec<ForwardItem> = (0..3u64)
            .map(|seq| ForwardItem {
                seq,
                tokens: vec![20 + seq as u32],
                start_pos: if seq == 0 { 3 } else { 2 },
                block_table: vec![seq as u32],
                need_logits: true,
                embed_overrides: vec![],
            })
            .collect();
        let out3 = be.forward_step_sampled(&items3, &[true, false, false], &[None, sp_gumbel, None]).unwrap();
        assert_eq!(out3.len(), 3);
        assert!(matches!(out3[0], StepOutput::Logits(StepLogits::GreedyToken(_))));
        assert!(matches!(out3[1], StepOutput::Candidates(_)));
        assert!(matches!(out3[2], StepOutput::Logits(StepLogits::Full(ref v)) if v.len() == 256));
        eprintln!("tp_sharded_device_sample_matches_full_logits OK (4-shard chi2={chi2:.1}, B=1 & B=3 E2E passed)");
    }

    /// Attach a deterministic synthetic `MtpHead` (enorm, hnorm, eh_proj, GQA attn, Dense FFN,
    /// shared_head_norm, KV pool, `prev_h`, `h_ring`) onto a synthetic `NemoChonkBackend`.
    fn attach_synthetic_mtp(be: &mut NemoChonkBackend, seed: u64) {
        let s = &be.tp.streams[0];
        let k_g = &be.tp.kernels[0];
        let mut rng = Lcg(seed);
        let h = be.cfg.hidden;
        let nqh = be.cfg.n_q_heads;
        let hd = be.cfg.head_dim;
        let n_ff = 256usize;
        let qw = |rng: &mut Lcg, n_in: usize, n_out: usize, sc: f32| {
            let raw = q8(rng, n_in, n_out, sc);
            let w = QuantWeight::from_raw_slice(GgmlType::Q8_0, &raw, n_in, n_out, s, IsqMode::None).unwrap();
            NcWeight::from_quant(w, k_g).unwrap()
        };
        let nw =
            |rng: &mut Lcg, n: usize| s.clone_htod(&(0..n).map(|_| 1.0 + 0.1 * rng.f()).collect::<Vec<_>>()).unwrap();
        // `+ 1`: reserve the final block as a dedicated scratch sink for bucketed MTP sync graphs.
        let mtp_blocks = MTP_SEQ_SLOTS * 8 + 1;
        be.mtp = Some(MtpHead {
            enorm: vec![Some(nw(&mut rng, h))],
            hnorm: vec![Some(nw(&mut rng, h))],
            eh_proj: vec![qw(&mut rng, 2 * h, h, 0.05)],
            attn_norm: vec![nw(&mut rng, h)],
            attn_wq: vec![qw(&mut rng, h, nqh * hd, 0.05)],
            attn_wk: vec![qw(&mut rng, h, hd, 0.05)],
            attn_wv: vec![qw(&mut rng, h, hd, 0.05)],
            attn_wo: vec![qw(&mut rng, nqh * hd, h, 0.05)],
            ffn_norm: vec![nw(&mut rng, h)],
            ffn: vec![NcFfn::Dense {
                gate: None,
                up: qw(&mut rng, h, n_ff, 0.05),
                down: qw(&mut rng, n_ff, h, 0.05),
                act_kind: 2,
            }],
            shared_head_norm: vec![nw(&mut rng, h)],
            kv_pools: vec![PagedKvPool::allocate(s, mtp_blocks, be.kv_block_size, vec![hd], KvDtype::F16).unwrap()],
            prev_h: vec![s.alloc_zeros::<f32>(MTP_SEQ_SLOTS * h).unwrap()],
            h_ring: vec![s.alloc_zeros::<f32>(MTP_SEQ_SLOTS * MTP_GPU_RING_ROWS * h).unwrap()],
        });
    }

    /// 1. `nc_hc_write_read2_norm_quant_f32` produces bit-identical `ActQ8` bytes for both `act_a`
    ///    and `act_b` compared to `nc_hc_write_read2_norm_f32` + `quantize_act_rows` across
    ///    `rows = 1, 4, 5, 20` and `h = 512, 2688, 4096`.
    /// 2. `nc_mtp_scatter_h_f32`, `nc_mtp_gather_h_f32`, `nc_mtp_pack_best_batch_f32`, and
    ///    `nc_mtp_pick_best_batch_f32` are bit-exact across `B = 5, world = 8`.
    #[test]
    fn hc_write_quant_and_mtp_batch_kernels_bit_exact() {
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            _ => {
                eprintln!("no CUDA device; skipping");
                return;
            }
        };
        let k = Kernels::load(&ctx).unwrap();
        let s = k.stream().clone();
        let fz = match NcFuseK::for_stream(&s) {
            Ok(f) if f.write_read2_quant.is_some() && f.has_mtp_batch_kernels() => f,
            _ => {
                eprintln!("new nc_fuse2 kernels missing from PTX; skipping");
                return;
            }
        };
        let mut rng = Lcg(0x1337_beef);

        // Part A: `nc_hc_write_read2_norm_quant_f32` vs `nc_hc_write_read2_norm_f32` + `quantize_act_rows`.
        for (hc, h, rows, two) in
            [(3usize, 512usize, 1usize, true), (3, 2688, 4, true), (3, 4096, 5, false), (4, 1024, 20, true)]
        {
            let mut c = cfg(h, 128, 16, 4);
            c.hc_count = hc;
            let mut ws = NcGpuWorkspace::allocate(&s, &c, &[], 1, 64, 0, MAX_WS_TOKENS, false).unwrap();
            let rv = |rng: &mut Lcg, n: usize| -> Vec<f32> { (0..n).map(|_| rng.f()).collect() };
            let conn = WideConn {
                read: rv(&mut rng, hc),
                mix: (0..hc * hc).map(|i| if i % 3 == 1 { 0.0 } else { rng.f() }).collect(),
                write: rv(&mut rng, hc),
            };
            let read_a = rv(&mut rng, hc);
            let read_b = rv(&mut rng, hc);
            let wa = s.clone_htod(&rv(&mut rng, h)).unwrap();
            let wb = s.clone_htod(&rv(&mut rng, h)).unwrap();
            let branch = s.clone_htod(&rv(&mut rng, rows * h)).unwrap();
            let init: Vec<Vec<f32>> = (0..hc).map(|_| rv(&mut rng, ws.streams[0].len())).collect();
            for (st, v) in ws.streams.iter_mut().zip(&init) {
                s.memcpy_htod(v, st).unwrap();
            }
            let next = HcNextReads { a: (read_a.as_slice(), &wa), b: two.then_some((read_b.as_slice(), &wb)) };
            let out = hc_write_fused(&k, &s, &mut ws, &branch, &conn, Some(next), c.eps, rows, h).unwrap();
            assert!(out.read_done && out.act_a_done && out.act_b_done == two);

            let act_bytes = rows * (h / 32) * 40;
            let got_act_a = s.clone_dtoh(&ws.act_norm.as_ref().unwrap().slice(0..act_bytes)).unwrap();
            let got_act_b =
                if two { s.clone_dtoh(&ws.act_sc.as_ref().unwrap().slice(0..act_bytes)).unwrap() } else { vec![] };

            let mut ref_a = None;
            quantize_act_rows(&k, &s, &mut ref_a, &ws.normed, rows, h).unwrap();
            let exp_act_a = s.clone_dtoh(&ref_a.unwrap().slice(0..act_bytes)).unwrap();
            assert_eq!(got_act_a, exp_act_a, "hc={hc} h={h} rows={rows}: act_a mismatch");
            if two {
                let mut ref_b = None;
                quantize_act_rows(&k, &s, &mut ref_b, &ws.shortcut_buf, rows, h).unwrap();
                let exp_act_b = s.clone_dtoh(&ref_b.unwrap().slice(0..act_bytes)).unwrap();
                assert_eq!(got_act_b, exp_act_b, "hc={hc} h={h} rows={rows}: act_b mismatch");
            }
        }

        // Part B: `nc_mtp_scatter_h_f32` + `nc_mtp_gather_h_f32` round-trip bit-exactness.
        let (dim, n_rows) = (256usize, 7usize);
        let src_host: Vec<f32> = (0..n_rows * dim).map(|_| rng.f()).collect();
        let src_dev = s.clone_htod(&src_host).unwrap();
        let mut ring_dev = s.alloc_zeros::<f32>(32 * dim).unwrap();
        let dst_idx: Vec<u32> = vec![17, 3, 29, 0, 14, 22, 8];
        let dst_idx_dev = s.clone_htod(&dst_idx).unwrap();
        fz.launch_mtp_scatter_h(&s, &mut ring_dev, &src_dev, &dst_idx_dev, n_rows as u32, dim as u32).unwrap();
        let mut gathered_dev = s.alloc_zeros::<f32>(n_rows * dim).unwrap();
        let rev_idx: Vec<u32> = dst_idx.iter().rev().copied().collect();
        let rev_idx_dev = s.clone_htod(&rev_idx).unwrap();
        fz.launch_mtp_gather_h(&s, &mut gathered_dev, &ring_dev, &rev_idx_dev, n_rows as u32, dim as u32).unwrap();
        let got_g = s.clone_dtoh(&gathered_dev).unwrap();
        for r in 0..n_rows {
            let orig_r = n_rows - 1 - r;
            assert_eq!(&got_g[r * dim..(r + 1) * dim], &src_host[orig_r * dim..(orig_r + 1) * dim]);
        }

        // Part C: `nc_mtp_pack_best_batch_f32` -> BF16-rounded sum AR -> `nc_mtp_pick_best_batch_f32`.
        let (b_n, world) = (5usize, 8usize);
        let bf16_round = |x: f32| f32::from_bits((x.to_bits() + 0x7fff + ((x.to_bits() >> 16) & 1)) & 0xffff_0000);
        let mut rank_pairs: Vec<Vec<(u32, f32)>> = vec![Vec::new(); world];
        for r in 0..world {
            for bi in 0..b_n {
                let id = ((r * 16_384) + bi * 137 + r * 19) as u32;
                // Include an exact tie on row 2 between rank 1 and rank 5 (rank 1 must win!).
                let val = if bi == 2 && (r == 1 || r == 5) { 42.25 } else { rng.f() * 10.0 };
                rank_pairs[r].push((id, val));
            }
        }
        let mut sum = vec![0.0f32; b_n * NC_PACK * world];
        for gi in 0..world {
            let ids_h: Vec<u32> = rank_pairs[gi].iter().map(|x| x.0).collect();
            let vals_h: Vec<f32> = rank_pairs[gi].iter().map(|x| x.1).collect();
            let ids_d = s.clone_htod(&ids_h).unwrap();
            let vals_d = s.clone_htod(&vals_h).unwrap();
            let mut out_d = s.clone_htod(&vec![7.0f32; b_n * NC_PACK * world]).unwrap();
            fz.launch_mtp_pack_batch(&s, &mut out_d, &ids_d, &vals_d, b_n as u32, gi, world).unwrap();
            let host = s.clone_dtoh(&out_d).unwrap();
            for (a, b) in sum.iter_mut().zip(&host) {
                *a = bf16_round(*a + bf16_round(*b));
            }
        }
        let red_d = s.clone_htod(&sum).unwrap();
        let mut ids_out = s.alloc_zeros::<u32>(b_n).unwrap();
        let mut draft_out = s.alloc_zeros::<u32>(b_n * MTP_CHAIN_MAX).unwrap();
        fz.launch_mtp_pick_batch(&s, &mut ids_out, &mut draft_out, b_n as u32, 2, MTP_CHAIN_MAX, &red_d, world)
            .unwrap();
        let got_ids = s.clone_dtoh(&ids_out).unwrap();
        let got_draft = s.clone_dtoh(&draft_out).unwrap();
        for bi in 0..b_n {
            let mut best = rank_pairs[0][bi];
            for r in 1..world {
                if rank_pairs[r][bi].1 > best.1 {
                    best = rank_pairs[r][bi];
                }
            }
            assert_eq!(got_ids[bi], best.0, "batch pick row {bi}");
            assert_eq!(got_draft[bi * MTP_CHAIN_MAX + 2], best.0, "batch draft slot row {bi}");
        }
        eprintln!("hc_write_quant_and_mtp_batch_kernels_bit_exact OK");
    }

    /// End-to-end MTP tests on synthetic GPU `NemoChonkBackend` + `MtpHead`:
    /// 1. `propose_draft_batch` produces **bit-identical** drafted tokens to sequential eager
    ///    `propose_draft` across `B = 1, 2, 5` with varying `m_sync = 1..=4` and varying KV lengths!
    /// 2. Device-resident `MtpHead::h_ring` + CUDA-graphed MTP sync pass match the legacy host
    ///    path bit-for-bit across full-accept and partial-reject `truncate_seq` rounds!
    /// 3. Pre-allocated workspace keeps `nc_graph_fingerprint` invariant (zero graph cache clears)!
    /// 4. Measures decode/verify graph node counts and synthetic microbench timings for `B = 1`
    ///    and `B = 5` sequential vs batched MTP draft+verify!
    #[test]
    fn batched_mtp_draft_and_dev_hiddens_bit_identical_and_bench() {
        let Some(mut b_ref) = build_synthetic_backend(0x5a5a, false) else {
            eprintln!("no CUDA device; skipping");
            return;
        };
        attach_synthetic_mtp(&mut b_ref, 0x9999);
        let mut b_bat = build_synthetic_backend(0x5a5a, true).unwrap();
        attach_synthetic_mtp(&mut b_bat, 0x9999);

        // Verify pre-allocation eliminates lazy workspace growth (`verify_snap_cap == 64`, `btable_dev >= 524_288`).
        assert_eq!(b_bat.ws[0].verify_snap_cap, MAX_WS_TOKENS);
        assert!(b_bat.ws[0].btable_dev.len() >= 524_288);
        let fp_init = nc_graph_fingerprint(&b_bat.ws[0], &b_bat.kv_pools[0], &b_bat.dsa_idx_pools[0]);

        // Prefill 5 sequences with distinct prompt lengths & block tables.
        let mut seq_toks: Vec<(SeqId, Vec<u32>, Vec<u32>)> = vec![
            (1, vec![1, 7, 13, 19], vec![0, 1, 2, 3]),
            (2, vec![2, 8, 14, 20, 26, 32], vec![4, 5, 6, 7]),
            (3, vec![3, 9, 15], vec![8, 9, 10, 11]),
            (4, vec![4, 10, 16, 22, 28], vec![12, 13, 14, 15]),
            (5, vec![5, 11, 17, 23, 29, 35, 41], vec![16, 17, 18, 19]),
        ];
        for (seq, toks, bt) in &mut seq_toks {
            let it = ForwardItem {
                seq: *seq,
                tokens: toks.clone(),
                start_pos: 0,
                block_table: bt.clone(),
                need_logits: true,
                embed_overrides: vec![],
            };
            let r_ref = b_ref.forward_step(std::slice::from_ref(&it), &[true]).unwrap();
            let r_bat = b_bat.forward_step(std::slice::from_ref(&it), &[true]).unwrap();
            let StepLogits::GreedyToken(t_ref) = r_ref[0] else { panic!("expected GreedyToken") };
            let StepLogits::GreedyToken(t_bat) = r_bat[0] else { panic!("expected GreedyToken") };
            assert_eq!(t_bat, t_ref, "prefill greedy token mismatch for seq {seq}");
            toks.push(t_ref);
        }

        // First draft round right after prefill (consumes host prefill tail hiddens) at B = 5.
        {
            let reqs: Vec<(SeqId, &[u32], usize)> =
                seq_toks.iter().map(|(s, t, _)| (*s, t.as_slice(), 3usize)).collect();
            let got_bat = b_bat.propose_draft_batch(&reqs).unwrap();
            let got_ref: Vec<Vec<u32>> =
                reqs.iter().map(|&(s, t, md)| b_ref.propose_draft(s, t, md).unwrap()).collect();
            assert_eq!(got_bat, got_ref, "cold-start B=5 propose_draft_batch != sequential propose_draft");
            for d in &got_bat {
                assert_eq!(d.len(), 3);
            }
        }

        // Steady-state rounds testing B = 1, B = 2, and B = 5 with varying accepted counts
        // (`n_keep` = 1, 2, 3, 4 -> varying `m_sync` = 1, 2, 3, 4!) and warm -> capture -> replay!
        let schedule: [(Vec<usize>, Vec<usize>); 7] = [
            (vec![0], vec![1]),                         // B=1, m_sync=1
            (vec![0], vec![4]),                         // B=1, m_sync=4 (full accept)
            (vec![0], vec![2]),                         // B=1, m_sync=2 (partial reject)
            (vec![1, 3], vec![3, 1]),                   // B=2, ragged m_sync=[3, 1]
            (vec![0, 1, 2, 3, 4], vec![1, 2, 3, 4, 2]), // B=5, ragged m_sync=[1, 2, 3, 4, 2]
            (vec![0, 1, 2, 3, 4], vec![4, 4, 4, 4, 4]), // B=5, uniform m_sync=4 (warm)
            (vec![0, 1, 2, 3, 4], vec![4, 4, 4, 4, 4]), // B=5, uniform m_sync=4 (capture/replay!)
        ];
        for (round_idx, (indices, n_keeps)) in schedule.iter().enumerate() {
            // Run verify on both `b_ref` (eager host path) and `b_bat` (CUDA-graphed + GPU h_ring!).
            let v_items: Vec<ForwardItem> = indices
                .iter()
                .map(|&si| {
                    let (seq, ref toks, ref bt) = seq_toks[si];
                    let last = *toks.last().unwrap();
                    let vtoks = vec![last, (last + 1) % 256, (last + 2) % 256, (last + 3) % 256];
                    ForwardItem {
                        seq,
                        tokens: vtoks,
                        start_pos: toks.len() - 1,
                        block_table: bt.clone(),
                        need_logits: true,
                        embed_overrides: vec![],
                    }
                })
                .collect();
            let v_ref = b_ref.verify_batch(&v_items, true).unwrap();
            let v_bat = b_bat.verify_batch(&v_items, true).unwrap();
            assert_eq!(v_bat.len(), v_ref.len());
            for (k_i, (&si, &nk)) in indices.iter().zip(n_keeps).enumerate() {
                let (seq, ref mut toks, _) = seq_toks[si];
                let base = toks.len() - 1;
                // Commit `nk` verified tokens (1..=4) into `toks`.
                for t in 0..nk {
                    let StepLogits::GreedyToken(gt_ref) = v_ref[k_i][t] else { panic!("expected GreedyToken") };
                    let StepLogits::GreedyToken(gt_bat) = v_bat[k_i][t] else { panic!("expected GreedyToken") };
                    assert_eq!(gt_bat, gt_ref, "round {round_idx} seq {seq} row {t} verify mismatch");
                    if t + 1 < nk {
                        toks.push(v_items[k_i].tokens[t + 1]);
                    } else {
                        toks.push(gt_ref);
                    }
                }
                b_ref.truncate_seq(seq, base + nk);
                b_bat.truncate_seq(seq, base + nk);
            }
            // Steady-state `b_bat` must NOT copy hiddens to host `mtp_hiddens` when `TLLM_NC_MTP_DEV_HIDDENS=1`!
            if nc_mtp_dev_hiddens_enabled() {
                assert!(
                    indices.iter().all(|&si| b_bat.mtp_hiddens.get(&seq_toks[si].0).is_none_or(Vec::is_empty)),
                    "round {round_idx}: GPU h_ring path should keep host mtp_hiddens empty!"
                );
            }

            // Draft: `b_bat` runs ONE `propose_draft_batch` (graphed sync + graphed chain);
            // `b_ref` runs sequential eager `propose_draft`!
            let reqs: Vec<(SeqId, &[u32], usize)> =
                indices.iter().map(|&si| (seq_toks[si].0, seq_toks[si].1.as_slice(), 3usize)).collect();
            let d_bat = b_bat.propose_draft_batch(&reqs).unwrap();
            let d_ref: Vec<Vec<u32>> = reqs.iter().map(|&(s, t, md)| b_ref.propose_draft(s, t, md).unwrap()).collect();
            assert_eq!(
                d_bat,
                d_ref,
                "round {round_idx} (B={}, m_sync={n_keeps:?}): propose_draft_batch != sequential propose_draft",
                indices.len()
            );
        }

        // Verify `nc_graph_fingerprint` NEVER changed across the entire test (zero cache thrashing!).
        let fp_after = nc_graph_fingerprint(&b_bat.ws[0], &b_bat.kv_pools[0], &b_bat.dsa_idx_pools[0]);
        assert_eq!(fp_after, fp_init, "nc_graph_fingerprint changed during steady-state decode/verify!");

        // Run a few more B=1 and B=5 rounds to guarantee warm -> capture -> replay for sync & chain graphs,
        // and measure synthetic microbench timings!
        let run_round = |be: &mut NemoChonkBackend, seqs_sub: &[(SeqId, Vec<u32>, Vec<u32>)], batched: bool| {
            let v_items: Vec<ForwardItem> = seqs_sub
                .iter()
                .map(|(seq, toks, bt)| {
                    let last = *toks.last().unwrap();
                    ForwardItem {
                        seq: *seq,
                        tokens: vec![last, (last + 1) % 256, (last + 2) % 256, (last + 3) % 256],
                        start_pos: toks.len() - 1,
                        block_table: bt.clone(),
                        need_logits: true,
                        embed_overrides: vec![],
                    }
                })
                .collect();
            let _ = be.verify_batch(&v_items, true).unwrap();
            for (seq, toks, _) in seqs_sub {
                be.truncate_seq(*seq, toks.len()); // n_keep = 1 so KV position stays bounded
            }
            // Synthesize one committed token past `toks.len() - 1` for drafting.
            let next_toks: Vec<Vec<u32>> = seqs_sub
                .iter()
                .map(|(_, t, _)| {
                    let mut v = t.clone();
                    v.push((*t.last().unwrap() + 1) % 256);
                    v
                })
                .collect();
            let reqs: Vec<(SeqId, &[u32], usize)> =
                seqs_sub.iter().zip(&next_toks).map(|((s, _, _), nt)| (*s, nt.as_slice(), 3usize)).collect();
            if batched {
                let _ = be.propose_draft_batch(&reqs).unwrap();
            } else {
                for &(s, t, md) in &reqs {
                    let _ = be.propose_draft(s, t, md).unwrap();
                }
            }
        };

        // Warm + capture B=1 and B=5 MTP sync + chain + verify graphs.
        for _ in 0..4 {
            run_round(&mut b_bat, &seq_toks[..1], true);
            run_round(&mut b_bat, &seq_toks, true);
        }
        let cg = b_bat.ws[0].graph.as_ref().unwrap();
        if nc_mtp_dev_hiddens_enabled() && nc_mtp_sync_graph_enabled() {
            assert!(!cg.mtp_sync_graphs.is_empty(), "expected MTP sync CUDA graph to be captured");
            if nc_mtp_sync_bucket_enabled() {
                let b1_keys: Vec<_> = cg.mtp_sync_graphs.keys().filter(|k| k.1 == 1).copied().collect();
                let b5_keys: Vec<_> = cg.mtp_sync_graphs.keys().filter(|k| k.1 == 5).copied().collect();
                assert_eq!(b1_keys.len(), 1, "expected 1 bucketed B=1 sync graph key, got {b1_keys:?}");
                assert_eq!(b1_keys[0].0, 4, "expected B=1 bucket cap=4, got {b1_keys:?}");
                assert_eq!(b5_keys.len(), 1, "expected 1 bucketed B=5 sync graph key, got {b5_keys:?}");
                assert_eq!(b5_keys[0].0, 20, "expected B=5 bucket cap=20, got {b5_keys:?}");
            }
        }
        assert!(!cg.mtp_graphs.is_empty(), "expected MTP draft-step CUDA graph to be captured");
        let n_sync_g = cg.mtp_sync_graphs.len();
        let n_chain_g = cg.mtp_graphs.len();
        let n_batch_g = cg.batch_graphs.len();
        let last_verify_nodes = cg.last_nodes;
        let sync_nodes = cg
            .mtp_sync_graphs
            .values()
            .next()
            .map(|g| {
                let mut n = 0usize;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuGraphGetNodes(g.0.cu_graph(), std::ptr::null_mut(), &mut n);
                }
                n
            })
            .unwrap_or(0);
        let chain_step_nodes = cg
            .mtp_graphs
            .values()
            .next()
            .map(|g| {
                let mut n = 0usize;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuGraphGetNodes(g.0.cu_graph(), std::ptr::null_mut(), &mut n);
                }
                n
            })
            .unwrap_or(0);

        // Also capture B=1 single-token decode graph to inspect its node count!
        for _ in 0..3 {
            let (seq, ref toks, ref bt) = seq_toks[0];
            let it = ForwardItem {
                seq,
                tokens: vec![*toks.last().unwrap()],
                start_pos: toks.len() - 1,
                block_table: bt.clone(),
                need_logits: true,
                embed_overrides: vec![],
            };
            let _ = b_bat.forward_step(std::slice::from_ref(&it), &[true]).unwrap();
        }
        let single_decode_nodes = b_bat.ws[0].graph.as_ref().unwrap().last_nodes;

        let iters = 40usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            run_round(&mut b_ref, &seq_toks[..1], false);
        }
        b_ref.tp.streams[0].synchronize().unwrap();
        let b1_eager_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            run_round(&mut b_bat, &seq_toks[..1], true);
        }
        b_bat.tp.streams[0].synchronize().unwrap();
        let b1_graph_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            run_round(&mut b_bat, &seq_toks, false);
        }
        b_bat.tp.streams[0].synchronize().unwrap();
        let b5_serial_draft_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t3 = std::time::Instant::now();
        for _ in 0..iters {
            run_round(&mut b_bat, &seq_toks, true);
        }
        b_bat.tp.streams[0].synchronize().unwrap();
        let b5_batch_draft_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

        eprintln!(
            "batched_mtp_draft_and_dev_hiddens OK | graphs: sync={n_sync_g} chain={n_chain_g} verify={n_batch_g} \
             | nodes: B=1 decode={single_decode_nodes}, B=5 verify={last_verify_nodes}, \
               mtp_sync={sync_nodes}, mtp_step={chain_step_nodes} \
             | B=1 eager={b1_eager_us:.0} us vs graphed={b1_graph_us:.0} us ({:.2}x) \
             | B=5 serial-draft={b5_serial_draft_us:.0} us vs batched-draft={b5_batch_draft_us:.0} us ({:.2}x)",
            b1_eager_us / b1_graph_us.max(1.0),
            b5_serial_draft_us / b5_batch_draft_us.max(1.0),
        );
    }

    /// 1. Numerical parity: `NcWeight::Repacked` matches `NcWeight::Raw` across every NemoChonk
    ///    Nano-95B & Flash-422B dense projection shape (both `n_in % 256 == 0` and `n_in % 64 == 0`
    ///    like GDP `wo`, plus uneven `n_out = 12, 13`) across `m = 1, 4, 8, 9, 16, 20, 32, 64, 257, 2048`.
    /// 2. Zero extra persistent VRAM after load-time in-place repack + drop.
    /// 3. Exact GPU microbenchmark of Nano-95B `Q8_0` dense projections (`m = 1, 4, 20, 32, 2048`).
    #[test]
    fn repacked_q8_parity_vram_and_nano_bench() {
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            _ => {
                eprintln!("no CUDA device; skipping");
                return;
            }
        };
        let k = Kernels::load(&ctx).unwrap();
        if !k.has_repack_q8() {
            eprintln!("repack_q8 kernels unavailable (pre-Ampere); skipping");
            return;
        }
        let s = k.stream().clone();
        let mut rng = Lcg(0x2026_095b);

        // 1. Parity across Nano/Flash shapes (`n_in % 256 == 0`, `n_in % 64 == 0`, uneven `n_out`).
        let parity_shapes: [(&str, usize, usize); 6] = [
            ("gdp_wqkv_gate", 4096, 3072),
            ("gdp_w_ab_uneven", 4096, 13),
            ("gdp_wo_nano", 384, 4096),
            ("gdp_wo_flash", 640, 4096),
            ("latent_down", 4096, 768),
            ("latent_up_full", 768, 4096),
        ];
        let mut scratch = NcRepackScratch::allocate(&s, 2048, 4096, false).unwrap();
        let mut act_tmp = None;
        for &(name, n_in, n_out) in &parity_shapes {
            let raw = q8(&mut rng, n_in, n_out, 0.04);
            let w_raw = NcWeight::Raw(
                QuantWeight::from_raw_slice(GgmlType::Q8_0, &raw, n_in, n_out, &s, IsqMode::None).unwrap(),
            );
            let w_rp = NcWeight::from_quant_opt(
                QuantWeight::from_raw_slice(GgmlType::Q8_0, &raw, n_in, n_out, &s, IsqMode::None).unwrap(),
                &k,
                true,
            )
            .unwrap();
            assert!(w_rp.is_repacked(), "{name} should be repacked");
            for &m in &[1usize, 4, 8, 9, 16, 20, 32, 64, 257] {
                let x_h: Vec<f32> = (0..m * n_in).map(|_| rng.f() * 0.5).collect();
                let x_d = s.clone_htod(&x_h).unwrap();
                let mut y_ref = s.alloc_zeros::<f32>(m * n_out).unwrap();
                let mut y_got = s.alloc_zeros::<f32>(m * n_out).unwrap();
                let mut act_ref = None;
                let a_ref = if uses_act_q8(&w_raw, m) {
                    quantize_act_rows(&k, &s, &mut act_ref, &x_d, m, n_in).unwrap()
                } else {
                    None
                };
                scratch.matmul(&k, &w_raw, &mut y_ref, &x_d, a_ref, SplitSrc::None, &mut act_tmp, m as u32).unwrap();
                let mut act_rp = None;
                let a_rp = if uses_act_q8(&w_rp, m) {
                    quantize_act_rows(&k, &s, &mut act_rp, &x_d, m, n_in).unwrap()
                } else {
                    None
                };
                let split_src = if w_rp.uses_split_q8(m) && scratch.quantize_norm(&k, &x_d, m, n_in).unwrap() {
                    SplitSrc::Norm
                } else {
                    SplitSrc::None
                };
                scratch.matmul(&k, &w_rp, &mut y_got, &x_d, a_rp, split_src, &mut act_tmp, m as u32).unwrap();
                let r = s.clone_dtoh(&y_ref).unwrap();
                let g = s.clone_dtoh(&y_got).unwrap();
                let amp = r.iter().fold(0.0f32, |acc, v| acc.max(v.abs())).max(1e-3);
                let err = r.iter().zip(&g).fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
                assert!(err <= 2e-3 * amp, "{name} ({n_in}x{n_out}) m={m}: max err {err:.4e} vs amp {amp:.4e}");
            }
        }

        // 2. Zero extra persistent VRAM check: exact byte equality + 16 sequential ~68 MiB tensors
        //    (~1.08 GiB total) verifying raw weights are reclaimed per-tensor (0 cumulative leak;
        //    `cuMemAlloc` commits VRAM in 32 MiB driver chunks, so test 16 tensors sequentially!).
        let (vn_in, vn_out) = (4096usize, 16384usize);
        let vraw = q8(&mut rng, vn_in, vn_out, 0.04);
        let raw_bytes_one = vraw.len();
        s.synchronize().unwrap();
        let (free_base, _) = ctx.mem_get_info().unwrap();
        let mut kept_rp = Vec::with_capacity(16);
        for _ in 0..16 {
            let w_raw = QuantWeight::from_raw_slice(GgmlType::Q8_0, &vraw, vn_in, vn_out, &s, IsqMode::None).unwrap();
            let w_rp = NcWeight::from_quant_opt(w_raw, &k, true).unwrap();
            let NcWeight::Repacked(ref rp) = w_rp else { panic!("expected Repacked") };
            assert_eq!(rp.qs.len() + rp.scales.len() * 2, raw_bytes_one, "exact byte parity vs raw Q8_0");
            kept_rp.push(w_rp);
        }
        s.synchronize().unwrap();
        let (free_after_16, _) = ctx.mem_get_info().unwrap();
        let used_16_mib = (free_base.saturating_sub(free_after_16)) as f64 / (1024.0 * 1024.0);
        let expected_16_mib = (16 * raw_bytes_one) as f64 / (1024.0 * 1024.0);
        let overhead_mib = used_16_mib - expected_16_mib;
        eprintln!(
            "repack 16x(4096x16384) VRAM: used={used_16_mib:.1} MiB vs raw_logical={expected_16_mib:.1} MiB (overhead={overhead_mib:+.1} MiB)"
        );
        assert!(
            overhead_mib <= 128.0,
            "expected ~0 cumulative VRAM overhead across 16 repacked tensors (~1.08 GiB), got {overhead_mib:.1} MiB"
        );
        drop(kept_rp);

        // 3. Nano-95B TP8 Q8_0 dense projection before/after benchmark on GPU!
        let bench_shapes: [(&str, usize, usize, usize); 7] = [
            ("gdp_wqkv_gate", 4096, 3072, 32),
            ("gdp_wo", 384, 4096, 32),
            ("dsa_wq", 4096, 1024, 8),
            ("dsa_wo", 1024, 4096, 8),
            ("shared_up", 4096, 512, 39),
            ("latent_down", 4096, 768, 39),
            ("latent_up_full", 768, 4096, 39),
        ];
        let mut tot_raw = [0.0f64; 5]; // m = 1, 4, 20, 32, 2048
        let mut tot_rp = [0.0f64; 5];
        let ms = [1usize, 4, 20, 32, 2048];
        for &(name, n_in, n_out, count) in &bench_shapes {
            let raw = q8(&mut rng, n_in, n_out, 0.04);
            let w_raw = NcWeight::Raw(
                QuantWeight::from_raw_slice(GgmlType::Q8_0, &raw, n_in, n_out, &s, IsqMode::None).unwrap(),
            );
            let w_rp = NcWeight::from_quant_opt(
                QuantWeight::from_raw_slice(GgmlType::Q8_0, &raw, n_in, n_out, &s, IsqMode::None).unwrap(),
                &k,
                true,
            )
            .unwrap();
            let mut row_str = format!("bench {name:14} ({n_in:4}x{n_out:5} x{count:2}):");
            for (mi, &m) in ms.iter().enumerate() {
                let x_d = s.alloc_zeros::<f32>(m * n_in).unwrap();
                let mut y_d = s.alloc_zeros::<f32>(m * n_out).unwrap();
                let mut act_d = None;
                let a_raw = if uses_act_q8(&w_raw, m) {
                    quantize_act_rows(&k, &s, &mut act_d, &x_d, m, n_in).unwrap()
                } else {
                    None
                };
                let iters = if m == 2048 { 20 } else { 100 };
                // Warm + time Raw (including quantize when m > 64, matching prefill).
                for _ in 0..3 {
                    scratch.matmul(&k, &w_raw, &mut y_d, &x_d, a_raw, SplitSrc::None, &mut act_tmp, m as u32).unwrap();
                }
                s.synchronize().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    scratch.matmul(&k, &w_raw, &mut y_d, &x_d, a_raw, SplitSrc::None, &mut act_tmp, m as u32).unwrap();
                }
                s.synchronize().unwrap();
                let raw_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

                let mut act_rp_d = None;
                let a_rp = if uses_act_q8(&w_rp, m) {
                    quantize_act_rows(&k, &s, &mut act_rp_d, &x_d, m, n_in).unwrap()
                } else {
                    None
                };
                for _ in 0..3 {
                    scratch.matmul(&k, &w_rp, &mut y_d, &x_d, a_rp, SplitSrc::None, &mut act_tmp, m as u32).unwrap();
                }
                s.synchronize().unwrap();
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    scratch.matmul(&k, &w_rp, &mut y_d, &x_d, a_rp, SplitSrc::None, &mut act_tmp, m as u32).unwrap();
                }
                s.synchronize().unwrap();
                let rp_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

                tot_raw[mi] += raw_ms * count as f64;
                tot_rp[mi] += rp_ms * count as f64;
                row_str.push_str(&format!(" m={m}:{raw_ms:.3}->{rp_ms:.3}ms({:.2}x)", raw_ms / rp_ms.max(1e-6)));
            }
            eprintln!("{row_str}");
        }
        for (mi, &m) in ms.iter().enumerate() {
            eprintln!(
                "Nano-95B TP8 Q8_0 dense sum m={m:4}: raw={:.2} ms -> repacked={:.2} ms ({:.2}x, delta={:+.2} ms)",
                tot_raw[mi],
                tot_rp[mi],
                tot_raw[mi] / tot_rp[mi].max(1e-6),
                tot_rp[mi] - tot_raw[mi],
            );
        }

        // 4. Prefill `m = 2048` post-AR HC write + read2 + RMSNorm fusion bench (40 layers × 2 sublayers).
        let (pf_rows, pf_h, pf_hc) = (2048usize, 4096usize, 3usize);
        let mut pf_c = cfg(pf_h, 768, 512, 10);
        pf_c.hc_count = pf_hc;
        let mut pf_ws = NcGpuWorkspace::allocate(&s, &pf_c, &[], 8, 16384, 0, pf_rows, true).unwrap();
        assert!(pf_ws.fuse.is_some(), "pf_ws must attach cached NcFuseK for prefill HC fusion");
        let conn_pf = WideConn {
            read: vec![0.6, 0.25, 0.15],
            mix: vec![0.9, 0.05, 0.05, 0.05, 0.9, 0.05, 0.05, 0.05, 0.9],
            write: vec![0.8, 0.15, 0.05],
        };
        let wa_pf = s.alloc_zeros::<f32>(pf_h).unwrap();
        let wb_pf = s.alloc_zeros::<f32>(pf_h).unwrap();
        let br_pf = s.alloc_zeros::<f32>(pf_rows * pf_h).unwrap();
        let next_pf = HcNextReads { a: (&conn_pf.read, &wa_pf), b: Some((&conn_pf.read, &wb_pf)) };
        let pf_iters = 20usize;
        // Fused (1 launch):
        for _ in 0..3 {
            hc_write_fused(&k, &s, &mut pf_ws, &br_pf, &conn_pf, Some(next_pf), pf_c.eps, pf_rows, pf_h).unwrap();
        }
        s.synchronize().unwrap();
        let tf0 = std::time::Instant::now();
        for _ in 0..pf_iters {
            hc_write_fused(&k, &s, &mut pf_ws, &br_pf, &conn_pf, Some(next_pf), pf_c.eps, pf_rows, pf_h).unwrap();
        }
        s.synchronize().unwrap();
        let hc_fused_ms = tf0.elapsed().as_secs_f64() * 1e3 / pf_iters as f64;
        // Unfused (3 launches: hc_write + 2x hc_read_norm):
        let saved_f = pf_ws.fuse.take();
        for _ in 0..3 {
            hc_write_fused(&k, &s, &mut pf_ws, &br_pf, &conn_pf, Some(next_pf), pf_c.eps, pf_rows, pf_h).unwrap();
            wide_read_norm_gpu(
                &k,
                &s,
                &pf_ws.streams,
                &conn_pf.read,
                &mut pf_ws.read_buf,
                &mut pf_ws.tmp,
                &mut pf_ws.shortcut_buf,
                &wb_pf,
                pf_c.eps,
                pf_rows,
                pf_h,
            )
            .unwrap();
            wide_read_norm_gpu(
                &k,
                &s,
                &pf_ws.streams,
                &conn_pf.read,
                &mut pf_ws.read_buf,
                &mut pf_ws.tmp,
                &mut pf_ws.normed,
                &wa_pf,
                pf_c.eps,
                pf_rows,
                pf_h,
            )
            .unwrap();
        }
        s.synchronize().unwrap();
        let tf1 = std::time::Instant::now();
        for _ in 0..pf_iters {
            hc_write_fused(&k, &s, &mut pf_ws, &br_pf, &conn_pf, Some(next_pf), pf_c.eps, pf_rows, pf_h).unwrap();
            wide_read_norm_gpu(
                &k,
                &s,
                &pf_ws.streams,
                &conn_pf.read,
                &mut pf_ws.read_buf,
                &mut pf_ws.tmp,
                &mut pf_ws.shortcut_buf,
                &wb_pf,
                pf_c.eps,
                pf_rows,
                pf_h,
            )
            .unwrap();
            wide_read_norm_gpu(
                &k,
                &s,
                &pf_ws.streams,
                &conn_pf.read,
                &mut pf_ws.read_buf,
                &mut pf_ws.tmp,
                &mut pf_ws.normed,
                &wa_pf,
                pf_c.eps,
                pf_rows,
                pf_h,
            )
            .unwrap();
        }
        s.synchronize().unwrap();
        let hc_unfused_ms = tf1.elapsed().as_secs_f64() * 1e3 / pf_iters as f64;
        pf_ws.fuse = saved_f;
        eprintln!(
            "Nano-95B prefill m=2048 post-AR HC write+read2+norm: unfused={hc_unfused_ms:.3} ms -> fused={hc_fused_ms:.3} ms ({:.2}x, 40-layer delta={:+.2} ms)",
            hc_unfused_ms / hc_fused_ms.max(1e-6),
            (hc_fused_ms - hc_unfused_ms) * 40.0,
        );
    }

    #[test]
    fn gdp_chunk_prefill_parity_and_bench() {
        use cudarc::driver::sys as cu;
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            _ => {
                eprintln!("no CUDA device; skipping");
                return;
            }
        };
        let k = Kernels::load(&ctx).unwrap();
        let s = k.stream().clone();
        let fz = NcFuseK::for_stream(&s).unwrap();
        assert!(fz.has_gdp_chunk_mma(), "Tensor-Core chunked GDP WY kernels missing from sm_80 PTX");

        let attr = |name: &str, f: &CudaFunction| {
            let (mut regs, mut loc, mut shm, mut maxt) = (0i32, 0i32, 0i32, 0i32);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
            unsafe {
                let cf = f.cu_function();
                let _ = cu::cuFuncGetAttribute(&mut regs, cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS, cf);
                let _ =
                    cu::cuFuncGetAttribute(&mut loc, cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, cf);
                let _ =
                    cu::cuFuncGetAttribute(&mut shm, cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, cf);
                let _ = cu::cuFuncGetAttribute(
                    &mut maxt,
                    cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                    cf,
                );
            }
            eprintln!("  attr {name:32} regs={regs:3} local_B={loc:4} smem_B={shm:5} max_thr={maxt}");
        };
        eprintln!("=== Chunked GDP kernel attributes ===");
        attr("nc_gdp_prep_chunk_f32", fz.gdp_prep_chunk.as_ref().unwrap());
        attr("nc_gdp_chunk_wy_f16_f32", fz.gdp_chunk_wy_f16.as_ref().unwrap());
        attr("nc_gdp_chunk_scan_mma_f16", fz.gdp_chunk_scan_mma.as_ref().unwrap());

        let mut ev0: cu::CUevent = std::ptr::null_mut();
        let mut ev1: cu::CUevent = std::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
        unsafe {
            assert_eq!(cu::cuEventCreate(&mut ev0, 0), cu::cudaError_enum::CUDA_SUCCESS);
            assert_eq!(cu::cuEventCreate(&mut ev1, 0), cu::cudaError_enum::CUDA_SUCCESS);
        }
        let time_us = |warmup: usize, iters: usize, op: &mut dyn FnMut()| -> f64 {
            for _ in 0..warmup {
                op();
            }
            s.synchronize().unwrap();
            let trials = 5usize;
            let mut gpus = Vec::with_capacity(trials);
            for _ in 0..trials {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuEventRecord(ev0, s.cu_stream());
                }
                for _ in 0..iters {
                    op();
                }
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuEventRecord(ev1, s.cu_stream());
                }
                s.synchronize().unwrap();
                let mut ms = 0.0f32;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                unsafe {
                    let _ = cu::cuEventElapsedTime(&mut ms, ev0, ev1);
                }
                gpus.push((ms as f64 * 1e3) / iters as f64);
            }
            gpus.sort_by(|a, b| a.total_cmp(b));
            gpus[trials / 2]
        };

        // Warm GPU clocks.
        {
            let mut wc = s.alloc_zeros::<f32>(1 << 20).unwrap();
            for _ in 0..300 {
                k.scale(&mut wc, 1.0001, 1 << 20).unwrap();
            }
            s.synchronize().unwrap();
        }

        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, |m, d| if d.is_nan() || d > m { d } else { m })
        };

        let mut rng = Lcg(0xDEAD_BEEF_95B0_422B);
        let rv = |rng: &mut Lcg, n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| rng.f() * scale).collect() };

        // 1. Parity checks across shapes, tails, alpha==0 reset, and full m=2048 chunks.
        let parity_cases: [(&str, usize, usize, usize, usize, bool); 8] = [
            ("Nano  t=15", 3, 3, 64, 15, false),
            ("Nano  t=16", 3, 3, 64, 16, false),
            ("Nano  t=17", 3, 3, 64, 17, false),
            ("Nano  t=37", 3, 3, 64, 37, false),
            ("Nano  t=64 alpha0", 3, 3, 64, 64, true),
            ("Flash t=100", 5, 3, 64, 100, false),
            ("Nano  t=2048", 3, 3, 64, 2048, false),
            ("Flash t=2048", 5, 3, 64, 2048, false),
        ];
        for (label, nh, nhh, hv, tn, force_zero_alpha) in parity_cases {
            let hk = 128usize;
            let ks = 4usize;
            let hist = ks - 1;
            let q_dim = nh * hk;
            let k_dim = nhh * q_dim;
            let v_dim = nhh * nh * hv;
            let gate_dim = nh * hv;
            let conv_dim = q_dim + k_dim + v_dim;
            let total_qkvg = conv_dim + gate_dim;
            let ab_dim = nh + nhh * nh;

            let conv_w = s.clone_htod(&rv(&mut rng, conv_dim * ks, 0.3)).unwrap();
            let conv_b = s.clone_htod(&rv(&mut rng, conv_dim, 0.1)).unwrap();
            let a_neg: Vec<f32> = (0..nh)
                .map(|i| if force_zero_alpha && i == 1 { -1000.0 } else { -0.5 - 2.0 * rng.f().abs() })
                .collect();
            let a_neg_dev = s.clone_htod(&a_neg).unwrap();
            let dt_bias_dev = s.clone_htod(&rv(&mut rng, nh, 0.5)).unwrap();
            let qkvg_dev = s.clone_htod(&rv(&mut rng, tn * total_qkvg, 0.5)).unwrap();
            let ab_dev = s.clone_htod(&rv(&mut rng, tn * ab_dim, 0.5)).unwrap();
            let init_c = rv(&mut rng, hist * conv_dim, 0.4);
            let init_d = rv(&mut rng, nh * hk * hv, 0.2);

            let conv_out_elems = tn * conv_dim;
            let ab_out_elems = tn * ab_dim;

            // Reference: gdp_prefill_par.
            let ref_c = s.clone_htod(&init_c).unwrap();
            let mut ref_d = s.clone_htod(&init_d).unwrap();
            let ref_cp = s.clone_htod(&[dev_addr_f32(&s, &ref_c)]).unwrap();
            let ref_dp = s.clone_htod(&[dev_addr_f32(&s, &ref_d)]).unwrap();
            let mut ref_v = s.alloc_zeros::<f32>(tn * gate_dim).unwrap();
            let mut ref_sc = s.alloc_zeros::<f32>(conv_out_elems + ab_out_elems).unwrap();
            k.gdp_prefill_par(
                &mut ref_v,
                &mut ref_sc,
                &qkvg_dev,
                &ab_dev,
                Some(&conv_w),
                Some(&conv_b),
                &a_neg_dev,
                &dt_bias_dev,
                &ref_cp,
                &ref_dp,
                tn as u32,
                nh as u32,
                nhh as u32,
                hk as u32,
                hv as u32,
                ks as u32,
                Some(-20.0),
            )
            .unwrap();
            let rv_h = s.clone_dtoh(&ref_v).unwrap();
            let rc_h = s.clone_dtoh(&ref_c).unwrap();
            let rd_h = s.clone_dtoh(&ref_d).unwrap();
            let _ = &mut ref_d;

            let c_buf = s.clone_htod(&init_c).unwrap();
            let d_buf = s.clone_htod(&init_d).unwrap();
            let cp = s.clone_htod(&[dev_addr_f32(&s, &c_buf)]).unwrap();
            let dp = s.clone_htod(&[dev_addr_f32(&s, &d_buf)]).unwrap();
            let mut v_out = s.alloc_zeros::<f32>(tn * gate_dim).unwrap();
            let mma_elems = NcFuseK::gdp_chunk_mma_elems(tn, nh, hv);
            let mut sc = s.alloc_zeros::<f32>(conv_out_elems + ab_out_elems + mma_elems).unwrap();
            fz.launch_gdp_prep_and_commit(
                &s,
                &mut sc,
                conv_out_elems,
                &qkvg_dev,
                &ab_dev,
                Some(&conv_w),
                Some(&conv_b),
                &a_neg_dev,
                &dt_bias_dev,
                &cp,
                tn as u32,
                nh as u32,
                nhh as u32,
                hk as u32,
                hv as u32,
                ks as u32,
                Some(-20.0),
            )
            .unwrap();
            fz.launch_gdp_chunk_mma(
                &s,
                &mut v_out,
                &mut sc,
                conv_out_elems,
                ab_out_elems,
                &dp,
                tn as u32,
                nh as u32,
                hv as u32,
            )
            .unwrap();
            let ev = max_err(&rv_h, &s.clone_dtoh(&v_out).unwrap());
            let ec = max_err(&rc_h, &s.clone_dtoh(&c_buf).unwrap());
            let ed = max_err(&rd_h, &s.clone_dtoh(&d_buf).unwrap());
            eprintln!("  mma_f16 {label:18}: max_err v={ev:.3e} c={ec:.3e} d={ed:.3e}");
            assert!(ev <= 1e-4 && ec == 0.0 && ed <= 1e-4, "{label} mma_f16: err v={ev:.3e} c={ec:.3e} d={ed:.3e}");
        }

        // 2. Exact microbench breakdown: GDP (par vs chunk MMA_F16), gate+norm+quant_split, MoE W8A8.
        eprintln!("=== GDP prefill microbench (RTX 4090 GPU 5, CUDA events) ===");
        for &(model, nh, nhh, hv, layers) in
            &[("Nano-95B", 3usize, 3usize, 64usize, 32usize), ("Flash-422B", 5, 3, 64, 40)]
        {
            for &tn in &[2048usize, 4096] {
                let hk = 128usize;
                let ks = 4usize;
                let hist = ks - 1;
                let q_dim = nh * hk;
                let k_dim = nhh * q_dim;
                let v_dim = nhh * nh * hv;
                let gate_dim = nh * hv;
                let conv_dim = q_dim + k_dim + v_dim;
                let total_qkvg = conv_dim + gate_dim;
                let ab_dim = nh + nhh * nh;

                let conv_w = s.clone_htod(&rv(&mut rng, conv_dim * ks, 0.3)).unwrap();
                let conv_b = s.clone_htod(&rv(&mut rng, conv_dim, 0.1)).unwrap();
                let a_neg_dev = s.clone_htod(&(0..nh).map(|_| -0.5 - 2.0 * rng.f().abs()).collect::<Vec<_>>()).unwrap();
                let dt_bias_dev = s.clone_htod(&rv(&mut rng, nh, 0.5)).unwrap();
                let qkvg_dev = s.clone_htod(&rv(&mut rng, tn * total_qkvg, 0.5)).unwrap();
                let ab_dev = s.clone_htod(&rv(&mut rng, tn * ab_dim, 0.5)).unwrap();
                let c_buf = s.alloc_zeros::<f32>(hist * conv_dim).unwrap();
                let d_buf = s.alloc_zeros::<f32>(nh * hk * hv).unwrap();
                let cp = s.clone_htod(&[dev_addr_f32(&s, &c_buf)]).unwrap();
                let dp = s.clone_htod(&[dev_addr_f32(&s, &d_buf)]).unwrap();
                let mut v_out = s.alloc_zeros::<f32>(tn * gate_dim).unwrap();
                let conv_out_elems = tn * conv_dim;
                let ab_out_elems = tn * ab_dim;
                let mma_elems = NcFuseK::gdp_chunk_mma_elems(tn, nh, hv);
                let mut sc = s.alloc_zeros::<f32>(conv_out_elems + ab_out_elems + mma_elems).unwrap();

                let par_us = time_us(5, 20, &mut || {
                    k.gdp_prefill_par(
                        &mut v_out,
                        &mut sc,
                        &qkvg_dev,
                        &ab_dev,
                        Some(&conv_w),
                        Some(&conv_b),
                        &a_neg_dev,
                        &dt_bias_dev,
                        &cp,
                        &dp,
                        tn as u32,
                        nh as u32,
                        nhh as u32,
                        hk as u32,
                        hv as u32,
                        ks as u32,
                        Some(-20.0),
                    )
                    .unwrap();
                });
                let prep_us = time_us(10, 50, &mut || {
                    fz.launch_gdp_prep_and_commit(
                        &s,
                        &mut sc,
                        conv_out_elems,
                        &qkvg_dev,
                        &ab_dev,
                        Some(&conv_w),
                        Some(&conv_b),
                        &a_neg_dev,
                        &dt_bias_dev,
                        &cp,
                        tn as u32,
                        nh as u32,
                        nhh as u32,
                        hk as u32,
                        hv as u32,
                        ks as u32,
                        Some(-20.0),
                    )
                    .unwrap();
                });
                let f_wy = fz.gdp_chunk_wy_f16.as_ref().unwrap();
                let f_sc = fz.gdp_chunk_scan_mma.as_ref().unwrap();
                let n_chunks = (tn as u32).div_ceil(16);
                let n_ch = nh * n_chunks as usize;
                let base = dev_addr_f32(&s, &sc);
                let ab_ptr = base + (conv_out_elems * 4) as u64;
                let w_ptr = (ab_ptr + (ab_out_elems * 4) as u64 + 15) & !15;
                let kt_ptr = w_ptr + (n_ch * 48 * 128 * 2) as u64;
                let u_ptr = kt_ptr + (n_ch * 128 * 48 * 2) as u64;
                let q_ptr = u_ptr + (n_ch * 48 * hv * 2) as u64;
                let p_ptr = q_ptr + (n_ch * 16 * 128 * 2) as u64;
                let a_ptr = p_ptr + (n_ch * 16 * 48 * 2) as u64;
                let (t_u, nh_u, hv_u) = (tn as u32, nh as u32, hv as u32);
                let wy_mma_us = time_us(10, 50, &mut || {
                    let mut lb = s.launch_builder(f_wy);
                    lb.arg(&w_ptr)
                        .arg(&kt_ptr)
                        .arg(&u_ptr)
                        .arg(&q_ptr)
                        .arg(&p_ptr)
                        .arg(&a_ptr)
                        .arg(&base)
                        .arg(&ab_ptr)
                        .arg(&t_u)
                        .arg(&nh_u)
                        .arg(&hv_u);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    unsafe {
                        lb.launch(LaunchConfig {
                            grid_dim: (nh_u, n_chunks, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 44_992,
                        })
                    }
                    .unwrap();
                });
                let scan_mma_us = time_us(10, 50, &mut || {
                    let mut lb = s.launch_builder(f_sc);
                    lb.arg(&mut v_out)
                        .arg(&w_ptr)
                        .arg(&kt_ptr)
                        .arg(&u_ptr)
                        .arg(&q_ptr)
                        .arg(&p_ptr)
                        .arg(&a_ptr)
                        .arg(&dp)
                        .arg(&t_u)
                        .arg(&nh_u)
                        .arg(&hv_u);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer view for Nemotron-H/Nemochonk
                    unsafe {
                        lb.launch(LaunchConfig {
                            grid_dim: (nh_u, hv_u.div_ceil(8), 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 33_792,
                        })
                    }
                    .unwrap();
                });
                let tot_mma = prep_us + wy_mma_us + scan_mma_us;
                let saved_mma = (par_us - tot_mma) * layers as f64 / 1e3;
                eprintln!(
                    "  >>> {model:10} m={tn:4} MMA_F16: par={par_us:7.1} us -> prep={prep_us:5.1} + wy_f16={wy_mma_us:5.1} + scan_mma={scan_mma_us:5.1} = {tot_mma:6.1} us ({:.2}x, {layers}L delta={:+.1} ms) <<<",
                    par_us / tot_mma, -saved_mma
                );

                // Also time gate+norm + quant_split_q8_repacked for `wo` input.
                let nw = s.alloc_zeros::<f32>(hv).unwrap();
                let mut qs_wo = s.alloc_zeros::<u8>(tn * gate_dim).unwrap();
                let mut sc_wo = s.alloc_zeros::<f32>((gate_dim / 64).max(1) * tn * 2).unwrap();
                let gn_us = time_us(5, 30, &mut || {
                    k.gdp_gate_norm_quant_q8(
                        None,
                        &mut v_out,
                        &qkvg_dev,
                        Some(&nw),
                        1e-5,
                        tn as u32,
                        nh as u32,
                        hv as u32,
                        total_qkvg as u32,
                        conv_dim as u32,
                    )
                    .unwrap();
                });
                let qwo_us = if k.has_repack_q8() {
                    time_us(5, 30, &mut || {
                        k.quant_split_q8_repacked(&mut qs_wo, &mut sc_wo, &v_out, tn as u32, gate_dim as u32).unwrap();
                    })
                } else {
                    0.0
                };
                eprintln!("    gate+norm={gn_us:5.1} us  quant_split_wo={qwo_us:5.1} us");
            }
        }

        // 3. MoE W8A8 prefill benchmark (Nano-95B & Flash-422B EP8 shapes at m=2048 and m=4096).
        eprintln!("=== MoE W8A8 prefill microbench (RTX 4090 GPU 5, CUDA events) ===");
        for &(model, exp_in, exp_ff, exp_cnt, top_k, n_exp_tot, n_moe_layers) in &[
            ("Nano-95B", 768usize, 512usize, 64usize, 10usize, 512usize, 39usize),
            ("Flash-422B", 1536usize, 1024usize, 64usize, 10usize, 512usize, 48usize),
        ] {
            let row_b = (exp_in / 32) * 17;
            let row_b_dn = (exp_ff / 32) * 17;
            let up_raw = vec![0x33u8; exp_ff * row_b];
            let dn_raw = vec![0x33u8; exp_in * row_b_dn];
            let up_bufs: Vec<CudaSlice<u8>> = (0..exp_cnt).map(|_| s.clone_htod(&up_raw).unwrap()).collect();
            let dn_bufs: Vec<CudaSlice<u8>> = (0..exp_cnt).map(|_| s.clone_htod(&dn_raw).unwrap()).collect();
            let up_ptrs = s.clone_htod(&up_bufs.iter().map(|b| b.device_ptr(&s).0).collect::<Vec<_>>()).unwrap();
            let dn_ptrs = s.clone_htod(&dn_bufs.iter().map(|b| b.device_ptr(&s).0).collect::<Vec<_>>()).unwrap();
            for &tn in &[2048usize, 4096] {
                let z = s.alloc_zeros::<f32>(tn * exp_in).unwrap();
                let mut out = s.alloc_zeros::<f32>(tn * exp_in).unwrap();
                let ids_h: Vec<u32> = (0..tn * top_k).map(|i| ((i * 7) % n_exp_tot) as u32).collect();
                let ws_h: Vec<f32> = vec![1.0 / top_k as f32; tn * top_k];
                let ids = s.clone_htod(&ids_h).unwrap();
                let ws = s.clone_htod(&ws_h).unwrap();
                let us = time_us(3, 15, &mut || {
                    k.moe_prefill_w8a8(
                        &mut out,
                        &z,
                        &ids,
                        &ws,
                        &up_ptrs,
                        None,
                        &dn_ptrs,
                        0,
                        exp_cnt as u32,
                        tn,
                        top_k,
                        exp_in,
                        exp_ff,
                        (GgmlType::MXFP4, GgmlType::MXFP4, GgmlType::MXFP4),
                        2,
                        16.0,
                    )
                    .unwrap();
                });
                eprintln!(
                    "  {model:10} MoE MXFP4 m={tn:4}: {us:7.1} us/layer ({n_moe_layers}L = {:.1} ms/chunk, {:.1} ms per 2048 tok)",
                    us * n_moe_layers as f64 / 1e3,
                    us * n_moe_layers as f64 / 1e3 * (2048.0 / tn as f64),
                );
            }
        }
    }
}
