//! GLM-5.3-Flash (`glm5-next` / `glm5_next`) CUDA backend.
//!
//! Architecture summary (`crates/tllm-core/src/arch.rs`, `docs/UNIFIED_W4_W8_ARCHITECTURE.md`):
//! - 320B total / 18B active, **45 trunk transformer layers** (+ optional `nextn_predict_layers` MTP
//!   block excluded from the main stack):
//!   - 34 **KDA** (Kimi-Delta-Attention) linear-attention layers reusing `ling_kda_*` kernels.
//!   - 11 **DSA** sparse **MLA** layers (every 4th layer: indices 3, 7, ..., 43, derived dynamically
//!     from `attention.recurrent_layers` or `attention.head_count_kv`) reusing [`crate::mla`] over a
//!     paged latent KV pool plus the Lightning Indexer (`indexer.attn_q_b`, `indexer.attn_k`,
//!     `indexer.proj`, `dsv4_idx_score_f32`, `dsv4_topk_f32`).
//!   - 3 leading dense SwiGLU FFN layers + 42 MoE layers (**288 routed experts, top-8 + 1 shared**).
//!   - 4-stream Sinkhorn hyper-connections (`dsv4_rms_nw_f32`, `dsv4_hc_split_f32`, `dsv4_hc_pre_f32`,
//!     `dsv4_hc_post_f32`, `dsv4_embed_expand_f32`).
//! - Weight & compute paths:
//!   - Dense projections: native GGUF (`QuantWeight`), canonical `TLLM-INT8`/`W4`/`Compact-U8`/`W8`
//!     via [`CanonicalLinear`], and block-FP8 (`GgmlType::FP8E4M3`) via [`Fp8Kernels`] when present.
//!   - Routed MoE experts: [`UnifiedMoeLayer`] (`Resident` single-copy direct-from-GGUF repack when
//!     all layers fit in VRAM, else `Tiered` with zero-copy sharded `PinnedPlane::zeros((hi - lo) * b)`
//!     host backing + bounded VRAM slot pool), launching zero-sort `launch_m1` at `M=1` and `BM=16`
//!     `launch_grouped` at `M>=2`, with raw GGUF `Experts` fallback when `I8MoeKernels` or the quant
//!     format is unsupported.
//!   - Single-GPU and multi-GPU EP/TP over [`TpGroup`] with `std::thread::scope` parallel rank
//!     loading and `cuCtxSetCurrent` per worker thread. No env vars are required for automatic
//!     `Resident` ↔ `Tiered` placement.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::sys as cu;
use cudarc::driver::{
    CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::dflash::PinnedHostD2h;
use crate::mla::{rope_rows, BlockAllocator, MlaDims, MlaKernels, MlaPool, MlaProj, MlaProjBf16, MlaStep, MlaWeights};
use crate::moe_cpu_avx2::{act_quant_q8_k, cpu_moe_batch_native, BlockQ8K, CpuActivation, CpuMoeNativeJob, QK_K};
use crate::ptx::{Kernels, KERNELS_PTX, KERNELS_PTX_SM80};
use crate::quant::{load_f32_vec, upload_padded, IsqMode, QuantWeight};
use crate::tp::TpGroup;
use crate::unified_moe::{
    cpu_swiglu_inplace, dynamic_eviction_params, moe_cpu_threads, moe_hybrid_for_residency, moe_native_h2d_enabled,
    order_misses_for_fetch, probe_link_once, BusShareTuner, HybridShareController, MissFetchCandidate, PinnedPlane,
    SlotPlan, SlotTracker, TieredScratchArena, TieredSlotPolicy, UnifiedI8Matrix, UnifiedMoeLayer,
    DEFAULT_PREFETCH_LEAD_TICKS,
};

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------

/// Parsed configuration for GLM-5.x (`glm5-next` / `glm5_next`).
#[derive(Debug, Clone)]
pub struct Glm5Config {
    pub hidden: usize,
    /// Trunk layers (excluding `nextn_predict_layers` MTP blocks).
    pub n_layers: usize,
    pub n_nextn: usize,
    pub vocab: usize,
    pub max_context: usize,
    pub eps: f32,
    /// Hyper-connection stream count (must be 4 for `dsv4_hc_*` kernels).
    pub hc: usize,
    pub sinkhorn: usize,
    pub hc_eps: f32,
    /// KDA linear-attention parameters.
    pub n_heads: usize,
    pub kda_dim: usize,
    pub d_conv: usize,
    pub lower_bound: f32,
    /// Absorbed-MLA parameters.
    pub mla: MlaDims,
    pub q_lora: usize,
    pub rope_theta: f64,
    /// Lightning Indexer parameters (0 disables indexing when absent).
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub idx_kpool: usize,
    pub idx_kpool_select_tail: bool,
    /// Per-layer indexer enable flags (`attention.indexer.types`).
    pub idx_types: Vec<bool>,
    /// FFN / MoE parameters.
    pub n_dense: usize,
    pub n_ff_dense: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_shared: usize,
    pub n_groups: usize,
    pub groups_used: usize,
    /// 2 = sigmoid (GLM-5 default), 4 = sqrt-softplus (`dsv4_route_f32`).
    pub gating_func: u64,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub n_ff_exp: usize,
    pub n_ff_shared: usize,
    /// Per-layer mixer kind: `true` = KDA linear attention, `false` = DSA MLA attention.
    pub recurrent: Vec<bool>,
    pub clamp_exp: Vec<f32>,
    pub clamp_shared: Vec<f32>,
}

impl Glm5Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(
            matches!(arch.to_ascii_lowercase().as_str(), "glm5-next" | "glm5_next"),
            "not a GLM-5 GGUF (architecture {arch:?})"
        );
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let need = |k: &str| u(k).with_context(|| format!("missing {arch}.{k}"));

        let block_count = need("block_count")? as usize;
        let n_nextn = u("nextn_predict_layers").unwrap_or(0) as usize;
        ensure!(
            block_count > n_nextn,
            "{arch}.block_count ({block_count}) must exceed nextn_predict_layers ({n_nextn})"
        );
        let n_layers = block_count - n_nextn;

        let arr_f = |k: &str| -> Vec<f32> {
            match g.arch_key(k) {
                Some(Value::Array(a)) => a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect(),
                Some(v) => vec![v.as_f64().unwrap_or(0.0) as f32; block_count],
                _ => vec![],
            }
        };

        let n_heads = match g.arch_key("attention.head_count") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0).unwrap_or(0),
            Some(v) => v.as_u64().unwrap_or(0),
            None => 0,
        } as usize;
        ensure!(n_heads > 0, "missing {arch}.attention.head_count");

        // Determine KDA vs DSA MLA per layer dynamically:
        // 1) `attention.recurrent_layers` bool array if present (matches `tllm-core::arch`),
        // 2) `attention.head_count_kv` array (`0` = KDA, `> 0` = DSA MLA),
        // 3) fallback 3:1 pattern (every 4th layer: indices 3, 7, ..., 43 is MLA).
        let recurrent: Vec<bool> = match g.arch_key("attention.recurrent_layers") {
            Some(Value::Array(a)) if a.len() >= n_layers => {
                a.iter().take(n_layers).map(|v| v.as_bool().unwrap_or(false)).collect()
            }
            _ => match g.arch_key("attention.head_count_kv") {
                Some(Value::Array(a)) if a.len() >= n_layers => {
                    a.iter().take(n_layers).map(|v| v.as_u64().unwrap_or(0) == 0).collect()
                }
                _ => (0..n_layers).map(|i| (i + 1) % 4 != 0).collect(),
            },
        };

        let hc = u("hyper_connection.count").unwrap_or(4) as usize;
        ensure!(hc == 4, "glm5: only 4 hyper-connection streams are supported (got {hc})");
        let sinkhorn = u("hyper_connection.sinkhorn_iterations").unwrap_or(20) as usize;
        let hc_eps = f("hyper_connection.epsilon").unwrap_or(1e-6) as f32;

        let kv_lora = u("attention.kv_lora_rank").unwrap_or(512) as usize;
        // Real `glm5-next` (`GLM-5.3-Flash`) uses NoPE (`rope.dimension_count = 0`).
        let qk_rope = u("rope.dimension_count").unwrap_or(64) as usize;
        let qk_head = u("attention.key_length_mla").unwrap_or((128 + qk_rope) as u64) as usize;
        ensure!(qk_head > qk_rope, "glm5: key_length_mla ({qk_head}) must exceed rope.dimension_count ({qk_rope})");
        let v_dim = u("attention.value_length_mla").unwrap_or(128) as usize;
        let q_lora = u("attention.q_lora_rank").unwrap_or(0) as usize;

        let kda_dim = u("kda.head_dim").unwrap_or(128) as usize;
        let d_conv = u("ssm.conv_kernel").unwrap_or(4) as usize;
        let lower_bound = f("kda.gate_lower_bound").unwrap_or(-5.0) as f32;
        ensure!(lower_bound < 0.0, "glm5: kda.gate_lower_bound must be negative");

        let idx_dim = u("attention.indexer.key_length").unwrap_or(0) as usize;
        let idx_heads = u("attention.indexer.head_count").unwrap_or(if idx_dim > 0 { 32 } else { 0 }) as usize;
        let idx_top_k = u("attention.indexer.top_k").unwrap_or(0) as usize;
        let idx_kpool = u("attention.indexer.kpool").unwrap_or(1).max(1) as usize;
        let idx_kpool_select_tail =
            g.arch_key("attention.indexer.kpool_select_tail").and_then(Value::as_bool).unwrap_or(false);
        let idx_types: Vec<bool> = match g.arch_key("attention.indexer.types") {
            Some(Value::Array(a)) => {
                let mut v: Vec<bool> = a.iter().take(n_layers).map(|x| x.as_bool().unwrap_or(false)).collect();
                v.resize(n_layers, idx_dim > 0);
                v
            }
            Some(v) => vec![v.as_bool().unwrap_or(idx_dim > 0); n_layers],
            None => vec![idx_dim > 0; n_layers],
        };

        let n_ff_dense = u("feed_forward_length").unwrap_or(12288) as usize;
        let n_ff_exp = need("expert_feed_forward_length")? as usize;
        let n_shared = u("expert_shared_count").unwrap_or(1) as usize;
        let n_ff_shared = u("expert_shared_feed_forward_length").map(|v| v as usize).unwrap_or(n_ff_exp);
        let n_experts = need("expert_count")? as usize;
        let top_k = match g.arch_key("expert_used_count") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0).unwrap_or(0),
            Some(v) => v.as_u64().unwrap_or(0),
            None => 0,
        } as usize;
        ensure!(top_k > 0 && top_k <= n_experts, "glm5: invalid expert_used_count {top_k} for {n_experts} experts");
        let n_groups = u("expert_group_count").unwrap_or(1).max(1) as usize;
        let groups_used = u("expert_group_used_count").unwrap_or(n_groups as u64).max(1).min(n_groups as u64) as usize;
        ensure!(
            n_experts.is_multiple_of(n_groups),
            "glm5: expert_count ({n_experts}) must be divisible by expert_group_count ({n_groups})"
        );

        let mut clamp_exp = arr_f("swiglu_clamp_exp");
        let mut clamp_shared = arr_f("swiglu_clamp_shexp");
        clamp_exp.resize(block_count, 0.0);
        clamp_shared.resize(block_count, 0.0);

        let vocab = u("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .context("glm5: missing vocab_size and token_embd.weight")? as usize;

        let cfg = Self {
            hidden: need("embedding_length")? as usize,
            n_layers,
            n_nextn,
            vocab,
            max_context: u("context_length").unwrap_or(131_072) as usize,
            eps: f("attention.layer_norm_rms_epsilon").or_else(|| f("attention.layer_norm_epsilon")).unwrap_or(1e-6)
                as f32,
            hc,
            sinkhorn,
            hc_eps,
            n_heads,
            kda_dim,
            d_conv,
            lower_bound,
            mla: MlaDims { n_heads, kv_lora, qk_nope: qk_head - qk_rope, qk_rope, v_dim },
            q_lora,
            rope_theta: f("rope.freq_base").unwrap_or(1e6),
            idx_heads,
            idx_dim,
            idx_top_k,
            idx_kpool,
            idx_kpool_select_tail,
            idx_types,
            n_dense: u("leading_dense_block_count").unwrap_or(0) as usize,
            n_ff_dense,
            n_experts,
            top_k,
            n_shared,
            n_groups,
            groups_used,
            gating_func: u("expert_gating_func").unwrap_or(2),
            norm_weights: g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true),
            weights_scale: f("expert_weights_scale").unwrap_or(1.0) as f32,
            n_ff_exp,
            n_ff_shared,
            recurrent,
            clamp_exp,
            clamp_shared,
        };
        if cfg.n_kda_layers() > 0 {
            ensure!(cfg.kda_dim == 128, "glm5: KDA kernels are specialised to head_dim 128 (got {})", cfg.kda_dim);
            ensure!(cfg.d_conv >= 2 && cfg.d_conv <= 8, "glm5: KDA conv kernel {} out of range 2..=8", cfg.d_conv);
        }
        // Note: absorbed-MLA kernel shape compatibility (`cfg.mla.kernel_supported()`) is checked in
        // `Glm5Backend::load` so `Glm5Config::from_gguf` can parse real `GLM-5.3-Flash` metadata
        // (`qk_rope=0` NoPE, `qk_nope=256`, `v_dim=256`).
        ensure!(
            cfg.n_experts <= 512 && cfg.top_k <= 32,
            "glm5: unsupported router shape ({}, {})",
            cfg.n_experts,
            cfg.top_k
        );
        Ok(cfg)
    }

    #[inline]
    pub fn d_inner(&self) -> usize {
        self.n_heads * self.kda_dim
    }

    #[inline]
    pub fn n_kda_layers(&self) -> usize {
        self.recurrent.iter().filter(|&&r| r).count()
    }

    #[inline]
    pub fn n_mla_layers(&self) -> usize {
        self.recurrent.iter().filter(|&&r| !r).count()
    }

    #[inline]
    pub fn n_dense_layers(&self) -> usize {
        self.n_dense.min(self.n_layers)
    }

    #[inline]
    pub fn n_moe_layers(&self) -> usize {
        self.n_layers.saturating_sub(self.n_dense)
    }

    #[inline]
    pub fn kda_index(&self, il: usize) -> Option<usize> {
        self.recurrent.get(il).copied().filter(|&r| r).map(|_| self.recurrent[..il].iter().filter(|&&r| r).count())
    }

    #[inline]
    pub fn mla_index(&self, il: usize) -> Option<usize> {
        self.recurrent.get(il).copied().filter(|&r| !r).map(|_| self.recurrent[..il].iter().filter(|&&r| !r).count())
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

struct Glm5Kernels {
    // Hyper-connections (reused from `dsv4_k.rs`)
    rms_nw: CudaFunction,
    hc_split: CudaFunction,
    hc_pre: CudaFunction,
    hc_post: CudaFunction,
    embed_expand: CudaFunction,
    // Lightning Indexer + RoPE (reused from `dsv4_k.rs`)
    rope: CudaFunction,
    cache_store: CudaFunction,
    idx_score: CudaFunction,
    topk: CudaFunction,
    // sqrt-softplus MoE router (reused from `dsv4_k.rs` when `gating_func == 4`)
    route_sqrt_sp: CudaFunction,
    // Kimi-Delta-Attention (reused from `ling_k.rs`)
    kda_conv: CudaFunction,
    kda_prep: CudaFunction,
    kda_scan: CudaFunction,
    kda_post: CudaFunction,
    // Absorbed MLA (reused from `crate::mla`)
    mla: MlaKernels,
    // Raw MoE fallback + SwiGLU (reused from `ling_k.rs`)
    moe_up: CudaFunction,
    moe_down: CudaFunction,
    moe_up_q8: CudaFunction,
    moe_down_q8: CudaFunction,
    moe_sched: CudaFunction,
    moe_combine: CudaFunction,
    moe_gemm: Option<CudaFunction>,
    swiglu: CudaFunction,
}

impl Glm5Kernels {
    fn load(s: &Arc<CudaStream>, cc: ComputeCap) -> Result<Self> {
        let src = match std::env::var("TLLM_GLM5_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_GLM5_PTX {p}"))?,
            Err(_) if cc.major >= 8 => KERNELS_PTX_SM80.to_string(),
            Err(_) => KERNELS_PTX.to_string(),
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load GLM-5 PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with `crates/tllm-kernels/build-ptx.sh`"
                )
            })
        };
        Ok(Self {
            rms_nw: f("dsv4_rms_nw_f32")?,
            hc_split: f("dsv4_hc_split_f32")?,
            hc_pre: f("dsv4_hc_pre_f32")?,
            hc_post: f("dsv4_hc_post_f32")?,
            embed_expand: f("dsv4_embed_expand_f32")?,
            rope: f("dsv4_rope_f32")?,
            cache_store: f("dsv4_cache_store_f32")?,
            idx_score: f("dsv4_idx_score_f32")?,
            topk: f("dsv4_topk_f32")?,
            route_sqrt_sp: f("dsv4_route_f32")?,
            kda_conv: f("ling_kda_conv_f32")?,
            kda_prep: f("ling_kda_prep_f32")?,
            kda_scan: f("ling_kda_scan_f32")?,
            kda_post: f("ling_kda_post_f32")?,
            mla: MlaKernels::load_with_bf16(&module, s.context())?,
            moe_up: f("ling_moe_up_f32")?,
            moe_down: f("ling_moe_down_f32")?,
            moe_up_q8: f("ling_moe_up_q8_f32")?,
            moe_down_q8: f("ling_moe_down_q8_f32")?,
            moe_sched: f("ling_moe_sched_f32")?,
            moe_combine: f("ling_moe_combine_f32")?,
            moe_gemm: module.load_function("ling_moe_gemm_f32").ok(),
            swiglu: f("ling_swiglu_f32")?,
        })
    }
}

fn cfg1(grid: (u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

const GROUPED_MIN_ROWS: usize = 12;

// ---------------------------------------------------------------------------------------------
// RoPE & Routing Helpers
// ---------------------------------------------------------------------------------------------

fn rope_freqs(n_dims: usize, base: f64) -> Vec<f64> {
    let half = n_dims / 2;
    (0..half).map(|i| base.powf(-(2.0 * i as f64) / n_dims as f64)).collect()
}

fn cs_rows(freqs: &[f64], pos: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let mut c = Vec::with_capacity(pos.len() * freqs.len());
    let mut s = Vec::with_capacity(pos.len() * freqs.len());
    for &p in pos {
        for &f in freqs {
            let a = p as f64 * f;
            c.push(a.cos() as f32);
            s.push(a.sin() as f32);
        }
    }
    (c, s)
}

/// Exact group-limited sigmoid MoE routing for arbitrary `n_experts` (including 288) with bias-corrected
/// selection, optional weight renormalization, scale, and EP `[e_lo, e_hi)` foreign-weight zeroing.
///
/// NOTE: `ling_route_f32` in `ling_k.rs` assumes `n_experts` is a power-of-two multiple of 32
/// (`32 * NJ`) without bounds-checking `e < n_exp`, so it must NOT be called for `n_experts = 288`.
#[allow(clippy::too_many_arguments)]
fn route_sigmoid_host(
    logits: &[f32],
    bias: &[f32],
    rows: usize,
    n_experts: usize,
    top_k: usize,
    n_groups: usize,
    groups_used: usize,
    norm_weights: bool,
    weights_scale: f32,
    e_lo: usize,
    e_hi: usize,
    out_ids: &mut Vec<u32>,
    out_wts: &mut Vec<f32>,
) {
    out_ids.clear();
    out_wts.clear();
    out_ids.reserve(rows * top_k);
    out_wts.reserve(rows * top_k);
    let per_group = (n_experts / n_groups.max(1)).max(1);
    let mut probs = vec![0.0f32; n_experts];
    let mut ranks = vec![0.0f32; n_experts];
    let mut group_ok = vec![true; n_groups.max(1)];
    let mut g_scores = vec![0.0f32; n_groups.max(1)];

    for r in 0..rows {
        let row_lg = &logits[r * n_experts..(r + 1) * n_experts];
        for e in 0..n_experts {
            let x = row_lg[e];
            let p = 1.0 / (1.0 + (-x).exp());
            probs[e] = p;
            ranks[e] = p + bias.get(e).copied().unwrap_or(0.0);
        }

        if n_groups > 1 && groups_used < n_groups {
            for g in 0..n_groups {
                let g0 = g * per_group;
                let g1 = ((g + 1) * per_group).min(n_experts);
                let mut b1 = f32::NEG_INFINITY;
                let mut b2 = f32::NEG_INFINITY;
                for &rv in &ranks[g0..g1] {
                    if rv > b1 {
                        b2 = b1;
                        b1 = rv;
                    } else if rv > b2 {
                        b2 = rv;
                    }
                }
                g_scores[g] = b1 + if b2.is_finite() { b2 } else { 0.0 };
                group_ok[g] = false;
            }
            for _ in 0..groups_used {
                let mut bg = 0usize;
                let mut bs = f32::NEG_INFINITY;
                for g in 0..n_groups {
                    if !group_ok[g] && g_scores[g] > bs {
                        bs = g_scores[g];
                        bg = g;
                    }
                }
                group_ok[bg] = true;
            }
        } else {
            group_ok.fill(true);
        }

        let start_idx = out_wts.len();
        let mut w_sum = 0.0f32;
        for _ in 0..top_k {
            let mut best_e = 0usize;
            let mut best_r = f32::NEG_INFINITY;
            for e in 0..n_experts {
                let g = (e / per_group).min(group_ok.len() - 1);
                if group_ok[g] && ranks[e] > best_r {
                    best_r = ranks[e];
                    best_e = e;
                }
            }
            let w = probs[best_e];
            ranks[best_e] = f32::NEG_INFINITY;
            out_ids.push(best_e as u32);
            out_wts.push(w);
            w_sum += w;
        }
        let inv = if norm_weights { 1.0 / w_sum.max(1e-12) } else { 1.0 };
        for k in 0..top_k {
            let e = out_ids[start_idx + k] as usize;
            let mut w = out_wts[start_idx + k] * inv;
            if weights_scale != 0.0 {
                w *= weights_scale;
            }
            if e < e_lo || e >= e_hi {
                w = 0.0;
            }
            out_wts[start_idx + k] = w;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Weights & Unified MoE Helpers
// ---------------------------------------------------------------------------------------------

struct Experts {
    #[allow(dead_code)]
    dev: CudaSlice<u8>,
    ptrs: CudaSlice<u64>,
    ty: GgmlType,
}

/// True when `TLLM-INT8` MoE kernels (`launch_m1` / `launch_grouped`) support `(ty, n_in)`.
fn supports_i8_moe(ty: GgmlType, n_in: usize) -> bool {
    crate::w4_marlin::W4MarlinKernels::i8tc_enabled() && crate::w4_marlin::W4MarlinKernels::supports_i8_moe(ty, n_in)
}

fn i8_expert_bytes(ty: GgmlType, n_in: usize, n_out: usize, n_local: usize) -> usize {
    if !supports_i8_moe(ty, n_in) {
        return 0;
    }
    crate::w4_marlin::W4MarlinKernels::i8tc_bytes(ty, n_in, n_out).saturating_mul(n_local)
}

fn expert_slice_bytes(g: &Gguf, name: &str, lo: usize, hi: usize) -> Result<usize> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    Ok(t.ty.bytes_for((n_in * n_out) as u64).saturating_mul(hi - lo))
}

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
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    ensure!(
        n_exp <= 512 && supports_i8_moe(t.ty, n_in),
        "{name}: resident TLLM-INT8 unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})",
        t.ty
    );
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(tmp.len() >= per, "{name}: temp buffer {} < expert size {per}", tmp.len());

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

#[allow(clippy::too_many_arguments)]
fn load_tiered_i8_matrix(
    g: &Gguf,
    ctx: &Arc<cudarc::driver::CudaContext>,
    s: &Arc<CudaStream>,
    w4k: &Arc<crate::w4_marlin::W4MarlinKernels>,
    name: &str,
    lo: usize,
    hi: usize,
    n_slots: usize,
    tmp: &mut CudaSlice<u8>,
) -> Result<(UnifiedI8Matrix, GgmlType)> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    ensure!(
        n_exp <= 512 && supports_i8_moe(t.ty, n_in),
        "{name}: tiered TLLM-INT8 unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})",
        t.ty
    );
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(tmp.len() >= per, "{name}: temp buffer {} < expert size {per}", tmp.len());

    let n_local = hi - lo;
    if moe_native_h2d_enabled()
        && matches!(
            t.ty,
            GgmlType::IQ1S
                | GgmlType::IQ1M
                | GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ2S
                | GgmlType::IQ3XXS
                | GgmlType::IQ3S
                | GgmlType::IQ4XS
                | GgmlType::Q2K
                | GgmlType::Q4K
        )
    {
        let (_kind, b0, b1, b2) = crate::w4_marlin::W4MarlinKernels::i8tc_plane_bytes(t.ty, n_in, n_out)?;
        let i8_per = b0 + b1 + b2;
        if per <= i8_per {
            let mut raw_host = PinnedPlane::zeros(n_local * per);
            raw_host.slice_mut(0, n_local * per).copy_from_slice(&raw[lo * per..hi * per]);
            let h2d = ctx.new_stream()?;
            let mat = UnifiedI8Matrix::from_tiered_native_pinned_sharded(
                s,
                h2d,
                Arc::clone(w4k),
                t.ty,
                n_in,
                n_out,
                n_exp,
                lo,
                hi,
                n_slots,
                raw_host,
            )?;
            tracing::debug!(
                tensor = name,
                ty = ?t.ty,
                native_mib = format_args!("{:.1}", (n_local * per) as f64 / (1u64 << 20) as f64),
                i8tc_mib = format_args!("{:.1}", (n_local * i8_per) as f64 / (1u64 << 20) as f64),
                ratio = format_args!("{:.2}x", i8_per as f64 / per as f64),
                "glm5: native-bytes H2D + on-GPU repack enabled"
            );
            return Ok((mat, t.ty));
        }
    }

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
        } else {
            ensure!(
                w.p0.len() == b0 && w.p1.len() == b1 && w.p2.as_ref().map_or(0, CudaSlice::len) == b2,
                "{name}: expert {e} repacked plane size mismatch"
            );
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

fn load_experts(g: &Gguf, s: &Arc<CudaStream>, name: &str, lo: usize, hi: usize) -> Result<Experts> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    let dev = upload_padded(s, &raw[lo * per..hi * per])?;
    let base = dev.device_ptr(s).0;
    let table: Vec<u64> =
        (0..n_exp).map(|e| if (lo..hi).contains(&e) { base + ((e - lo) * per) as u64 } else { base }).collect();
    Ok(Experts { dev, ptrs: s.clone_htod(&table)?, ty: t.ty })
}

fn load_w(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    QuantWeight::load_2d(g, s, name, IsqMode::None).with_context(|| format!("loading {name}"))
}

fn load_vec(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<CudaSlice<f32>> {
    Ok(load_f32_vec(g, s, name)?.0)
}

/// Round-to-nearest-even `f32 -> bf16` raw bit conversion (matches `tp.rs::host_f32_to_bf16_bits`).
#[inline(always)]
fn f32_to_bf16_u16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x0000_7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Any GGUF tensor loaded as host `bf16` (`Vec<u16>`). Zero-conversion copy when already `GgmlType::BF16`;
/// otherwise dequantized row-by-row with a single row scratch buffer to avoid large host `f32` allocations.
fn host_bf16(g: &Gguf, name: &str) -> Result<Vec<u16>> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    let n = t.n_elements() as usize;
    let row = t.dims[0] as usize;
    ensure!(row > 0 && n.is_multiple_of(row), "{name}: invalid dimensions {:?}", t.dims);
    let raw = g.tensor_bytes(t)?;
    if t.ty == GgmlType::BF16 {
        ensure!(raw.len() == n * 2, "{name}: BF16 byte size {} != {}", raw.len(), n * 2);
        return Ok(raw.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect());
    }
    let rb = t.ty.bytes_for(row as u64);
    let mut row_f32 = vec![0.0f32; row];
    let mut out = Vec::with_capacity(n);
    for r in 0..n / row {
        tllm_core::ops::dequant_gguf_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut row_f32)?;
        out.extend(row_f32.iter().copied().map(f32_to_bf16_u16));
    }
    Ok(out)
}

fn host_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    let n: usize = t.dims.iter().product::<u64>() as usize;
    let mut out = vec![0.0f32; n];
    tllm_core::ops::dequant_gguf_row(t.ty, g.tensor_bytes(t)?, &mut out)
        .with_context(|| format!("dequantizing {name} ({:?})", t.ty))?;
    Ok(out)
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
    if w.ty == GgmlType::Q8_0 && std::env::var("TLLM_W8").map_or(true, |v| v != "0") {
        return w.bytes.len();
    }
    if w.ty == GgmlType::Q4K && w.n_in.is_multiple_of(256) && std::env::var("TLLM_CU8_Q4K").map_or(true, |v| v != "0") {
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

struct HcDev {
    fn_w: QuantWeight,
    /// `base[24] | scale[3]`
    hcw: CudaSlice<f32>,
}

struct KdaW {
    q: QuantWeight,
    k: QuantWeight,
    v: QuantWeight,
    f_a: QuantWeight,
    /// Optional low-rank up-projection (`ssm_f_b.weight`, present in real `GLM-5.3-Flash`: `4096 -> 128 -> 8192`).
    f_b: Option<QuantWeight>,
    g_a: QuantWeight,
    /// Optional low-rank up-projection (`ssm_g_b.weight`, present in real `GLM-5.3-Flash`: `4096 -> 128 -> 8192`).
    g_b: Option<QuantWeight>,
    beta: QuantWeight,
    out: QuantWeight,
    conv: CudaSlice<f32>,
    a: CudaSlice<f32>,
    dt_b: CudaSlice<f32>,
    o_norm: CudaSlice<f32>,
}

enum QProj {
    Plain(QuantWeight),
    Lora { a: QuantWeight, norm: CudaSlice<f32>, b: QuantWeight },
}

struct IndexerW {
    q_b: QuantWeight,
    k: QuantWeight,
    k_norm: Option<CudaSlice<f32>>,
    /// Optional LayerNorm bias (`indexer.k_norm.bias`, present in `GLM-5.3-Flash`).
    k_norm_bias: Option<CudaSlice<f32>>,
    proj: QuantWeight,
    /// Optional `kpool` compressor tensors (`indexer_compressor_{ape,gate}.weight`, loaded & validated;
    /// pooled-tail scoring awaits kernel support in `dsv4_idx_score_f32` / `mla_attn_sparse_f32`).
    #[allow(dead_code)]
    comp_ape: Option<CudaSlice<f32>>,
    comp_gate: Option<QuantWeight>,
}

struct MlaW {
    q: QProj,
    kv_a: QuantWeight,
    /// Optional sigmoid head gate (`attn_gate.weight`); when absent a constant +20 gate is used (`sigmoid ≈ 1`).
    gate: Option<QuantWeight>,
    out: QuantWeight,
    proj: MlaWeights,
    indexer: Option<IndexerW>,
}

enum MixerW {
    Kda(KdaW),
    Mla(MlaW),
}

#[allow(clippy::large_enum_variant)]
enum MoeExperts {
    Pending,
    ResidentUnified(UnifiedMoeLayer),
    Tiered {
        layer: Box<std::cell::RefCell<UnifiedMoeLayer>>,
        /// Per-expert repacked `(p0 + p1 + p2)` byte footprint across `(gate, up, down)`.
        expert_blob_bytes: usize,
        #[allow(dead_code)]
        gate_ty: GgmlType,
        #[allow(dead_code)]
        up_ty: GgmlType,
        #[allow(dead_code)]
        down_ty: GgmlType,
    },
    ResidentRaw {
        gate: Experts,
        up: Experts,
        down: Experts,
    },
}

struct SharedW {
    gate: QuantWeight,
    up: QuantWeight,
    down: QuantWeight,
}

#[allow(clippy::large_enum_variant)]
enum FfnW {
    Dense {
        gate: QuantWeight,
        up: QuantWeight,
        down: QuantWeight,
    },
    Moe {
        router: QuantWeight,
        bias: CudaSlice<f32>,
        /// Cached host copy of static `bias` to avoid per-layer PCIe D2H copies on `gating_func != 4`.
        bias_host: Vec<f32>,
        experts: MoeExperts,
        shared: Option<SharedW>,
        n_ff: usize,
        n_ff_shared: usize,
    },
}

struct LayerW {
    attn_norm: CudaSlice<f32>,
    hc_attn: HcDev,
    mixer: MixerW,
    ffn_norm: CudaSlice<f32>,
    hc_ffn: HcDev,
    ffn: FfnW,
}

fn for_each_dense_mut(
    layers: &mut [LayerW],
    lm: Option<&mut QuantWeight>,
    mut f: impl FnMut(&mut QuantWeight) -> Result<()>,
) -> Result<()> {
    if let Some(w) = lm {
        f(w)?;
    }
    for l in layers {
        match &mut l.mixer {
            MixerW::Kda(k) => {
                f(&mut k.q)?;
                f(&mut k.k)?;
                f(&mut k.v)?;
                f(&mut k.f_a)?;
                if let Some(fb) = k.f_b.as_mut() {
                    f(fb)?;
                }
                f(&mut k.g_a)?;
                if let Some(gb) = k.g_b.as_mut() {
                    f(gb)?;
                }
                f(&mut k.beta)?;
                f(&mut k.out)?;
            }
            MixerW::Mla(m) => {
                match &mut m.q {
                    QProj::Plain(w) => f(w)?,
                    QProj::Lora { a, b, .. } => {
                        f(a)?;
                        f(b)?;
                    }
                }
                f(&mut m.kv_a)?;
                if let Some(g) = m.gate.as_mut() {
                    f(g)?;
                }
                f(&mut m.out)?;
                if let Some(ix) = m.indexer.as_mut() {
                    f(&mut ix.q_b)?;
                    f(&mut ix.k)?;
                    f(&mut ix.proj)?;
                    if let Some(cg) = ix.comp_gate.as_mut() {
                        f(cg)?;
                    }
                }
            }
        }
        match &mut l.ffn {
            FfnW::Dense { gate, up, down } => {
                f(gate)?;
                f(up)?;
                f(down)?;
            }
            FfnW::Moe { shared, .. } => {
                if let Some(sh) = shared.as_mut() {
                    f(&mut sh.gate)?;
                    f(&mut sh.up)?;
                    f(&mut sh.down)?;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Device State & Scratch
// ---------------------------------------------------------------------------------------------

/// Return the index of the next tiered layer at or after `from`, if any.
#[inline]
fn next_tiered_layer_idx(is_tiered: &[bool], from: usize) -> Option<usize> {
    is_tiered.iter().enumerate().skip(from).find_map(|(idx, &t)| t.then_some(idx))
}

/// Asynchronous H2D copy from a `PinnedPlane` into a `CudaSlice<T>` (falls back to synchronous
/// `memcpy_htod` when host memory could not be page-locked).
fn h2d_copy_async_slice<T: Copy + cudarc::driver::DeviceRepr>(
    s: &Arc<CudaStream>,
    src: &[T],
    pin: &mut PinnedPlane,
    dst: &mut CudaSlice<T>,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let bytes = std::mem::size_of_val(src);
    if pin.is_pinned() && pin.len() >= bytes {
        let dst_host = pin.slice_mut(0, bytes);
        // SAFETY: `src` is plain `Copy` data and `dst_host` holds `bytes` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst_host.as_mut_ptr(), bytes);
        }
        let _ = s.context().bind_to_thread();
        let (dst_ptr, _g) = dst.device_ptr_mut(s);
        // SAFETY: `dst_host` is page-locked and `dst` holds at least `src.len()` elements.
        let res = unsafe {
            cu::cuMemcpyHtoDAsync_v2(dst_ptr, dst_host.as_ptr() as *const core::ffi::c_void, bytes, s.cu_stream())
        };
        drop(_g);
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("glm5: cuMemcpyHtoDAsync_v2({bytes} B) failed: {res:?}");
        }
        Ok(())
    } else {
        s.memcpy_htod(src, &mut dst.slice_mut(0..src.len()))?;
        Ok(())
    }
}

/// Reusable per-rank state for LocalMaxxer (`hot.rs:1143-1240`) / Strata (`verify.cpp:5485-5640`)
/// route-D2H overlap with shared-expert + ActQ8 compute, plus zero-alloc multi-wave buffers.
struct RouteOverlap {
    d2h_stream: Arc<CudaStream>,
    route_done_ev: Option<CudaEvent>,
    d2h_done_ev: Option<CudaEvent>,
    /// Pinned D2H buffer sized for `max(max_pairs, max_rows * n_experts)` floats/u32s so it serves
    /// both `ids` readback (`gating_func == 4`) and `logits_r` readback (`gating_func != 4`).
    d2h_pin: PinnedHostD2h,
    wts_pin: PinnedHostD2h,
    /// Dedicated pinned H2D staging buffers for `sc.ids`/`sc.wts` uploaded by `gating_func != 4`
    /// so they never alias `wave_ids_pin`/`wave_wts_pin` on the same layer before `self.s()` reads them.
    ids_h2d_pin: PinnedPlane,
    wts_h2d_pin: PinnedPlane,
    wave_ids_pin: [PinnedPlane; 2],
    wave_wts_pin: [PinnedPlane; 2],
    wave_ids_dev: CudaSlice<u32>,
    wave_wts_dev: CudaSlice<f32>,
    wave_seen: Vec<u32>,
    wave_gen: u32,
    wave_counts: Vec<usize>,
    wave_ids_host: Vec<u32>,
    wave_wts_host: Vec<f32>,
    ids_host_tmp: Vec<u32>,
    wts_host_tmp: Vec<f32>,
    logits_host_tmp: Vec<f32>,
    /// Wave 6E CPU cold-expert overlap buffers (allocated only when tiered layers exist).
    cpu_x_pin: PinnedHostD2h,
    cpu_partial_pin: PinnedPlane,
    cpu_ev: Option<CudaEvent>,
    cpu_d2h_done_ev: Option<CudaEvent>,
    cpu_partial_host: Vec<f32>,
    cpu_fallback_eids: Vec<usize>,
    cpu_row_wt_tmp: Vec<(usize, f32)>,
}

impl RouteOverlap {
    fn new(s: &Arc<CudaStream>, max_rows: usize, top_k: usize, n_experts: usize, cpu_x_bytes: usize) -> Result<Self> {
        let ctx = s.context();
        let d2h_stream = ctx.new_stream()?;
        let ev_flags = Some(cu::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let route_done_ev = ctx.new_event(ev_flags).ok();
        let d2h_done_ev = ctx.new_event(ev_flags).ok();
        let max_pairs = (max_rows * top_k).max(1);
        let pair_bytes = max_pairs * 4;
        let d2h_bytes = max_pairs.max(max_rows * n_experts).max(1) * 4;
        let has_cpu_buf = cpu_x_bytes > 0;
        let cpu_ev = has_cpu_buf.then(|| ctx.new_event(ev_flags).ok()).flatten();
        let cpu_d2h_done_ev = has_cpu_buf.then(|| ctx.new_event(ev_flags).ok()).flatten();
        let hidden = if has_cpu_buf { cpu_x_bytes / 4 } else { 0 };
        Ok(Self {
            d2h_stream,
            route_done_ev,
            d2h_done_ev,
            d2h_pin: PinnedHostD2h::new(ctx, d2h_bytes),
            wts_pin: PinnedHostD2h::new(ctx, pair_bytes),
            ids_h2d_pin: PinnedPlane::zeros(pair_bytes),
            wts_h2d_pin: PinnedPlane::zeros(pair_bytes),
            wave_ids_pin: [PinnedPlane::zeros(pair_bytes), PinnedPlane::zeros(pair_bytes)],
            wave_wts_pin: [PinnedPlane::zeros(pair_bytes), PinnedPlane::zeros(pair_bytes)],
            wave_ids_dev: alloc_u(s, max_pairs)?,
            wave_wts_dev: alloc_f(s, max_pairs)?,
            wave_seen: vec![0u32; n_experts.max(1)],
            wave_gen: 0,
            wave_counts: vec![0usize; n_experts.max(1)],
            wave_ids_host: Vec::with_capacity(max_pairs),
            wave_wts_host: Vec::with_capacity(max_pairs),
            ids_host_tmp: Vec::with_capacity(max_pairs),
            wts_host_tmp: Vec::with_capacity(max_pairs),
            logits_host_tmp: Vec::with_capacity(max_rows * n_experts),
            cpu_x_pin: PinnedHostD2h::new(ctx, cpu_x_bytes),
            cpu_partial_pin: PinnedPlane::zeros(cpu_x_bytes),
            cpu_ev,
            cpu_d2h_done_ev,
            cpu_partial_host: Vec::with_capacity(hidden),
            cpu_fallback_eids: Vec::with_capacity(max_pairs),
            cpu_row_wt_tmp: Vec::with_capacity(max_pairs),
        })
    }

    #[inline]
    fn can_overlap(&self) -> bool {
        self.route_done_ev.is_some() && self.d2h_done_ev.is_some() && self.d2h_pin.is_available()
    }

    #[inline]
    fn next_gen(&mut self) -> u32 {
        self.wave_gen = self.wave_gen.wrapping_add(1);
        if self.wave_gen == 0 {
            self.wave_seen.fill(0);
            self.wave_gen = 1;
        }
        self.wave_gen
    }
}

/// Order deduplicated local active experts for fetch before queuing tiered H2D DMAs:
/// resident hits are kept first in first-seen order, and cold misses are ordered via
/// [`order_misses_for_fetch`] by *(token count desc, previous-step promotion earner desc,
/// expert blob bytes asc, eid asc)*.
///
/// Reuses caller-supplied `token_counts` (zero extra allocation) and leaves every touched
/// entry reset to `0` on return.
fn order_active_eids_for_fetch(
    active_eids: &[usize],
    prev_step_eids: &[usize],
    expert_blob_bytes: usize,
    is_resident: impl Fn(usize) -> bool,
    token_counts: &mut [usize],
) -> Vec<usize> {
    if active_eids.is_empty() {
        return Vec::new();
    }
    const PREV_FLAG: usize = 1 << (usize::BITS - 1);
    for &eid in prev_step_eids {
        if let Some(slot) = token_counts.get_mut(eid) {
            *slot |= PREV_FLAG;
        }
    }
    let mut unique = Vec::with_capacity(active_eids.len());
    for &eid in active_eids {
        let Some(entry) = token_counts.get_mut(eid) else {
            continue;
        };
        if (*entry & !PREV_FLAG) == 0 {
            unique.push(eid);
        }
        *entry += 1;
    }
    let mut ordered = Vec::with_capacity(unique.len());
    let mut cold_misses = Vec::with_capacity(unique.len());
    for &eid in &unique {
        let entry = token_counts[eid];
        let token_count = entry & !PREV_FLAG;
        let promotes_permanent = (entry & PREV_FLAG) != 0;
        token_counts[eid] = 0;
        if is_resident(eid) {
            ordered.push(eid);
        } else {
            cold_misses.push(MissFetchCandidate {
                eid,
                token_count,
                promotes_permanent,
                blob_bytes: expert_blob_bytes,
            });
        }
    }
    for &eid in prev_step_eids {
        if let Some(slot) = token_counts.get_mut(eid) {
            *slot = 0;
        }
    }
    order_misses_for_fetch(&mut cold_misses);
    ordered.extend(cold_misses.into_iter().map(|m| m.eid));
    ordered
}

/// CPU SwiGLU matching `ling_swiglu_f32` bit-for-bit across all `limit` modes:
/// - `limit > 1e-6`: `min(silu(gate), limit) * clamp(up, -limit, limit)` (post-SiLU clamp)
/// - `limit <= 1e-6`: delegates to [`cpu_swiglu_inplace`] (unclamped or DeepSeek pre-SiLU mode)
#[inline]
fn glm5_cpu_swiglu_inplace(gate: &mut [f32], up: &[f32], limit: f32) {
    debug_assert_eq!(gate.len(), up.len());
    if limit > 1e-6 {
        let lo = -limit;
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let a = (*g / (1.0 + (-*g).exp())).min(limit);
            let uv = u.clamp(lo, limit);
            *g = a * uv;
        }
    } else {
        cpu_swiglu_inplace(gate, up, limit);
    }
}

/// Filter, deduplicate (preserving first-seen order), and cap predicted expert IDs
/// to `[e_lo, e_hi)` and at most `n_slots` entries so lookahead prefetch never thrashes slots.
fn cap_local_prefetch_eids(eids: &[usize], e_lo: usize, e_hi: usize, n_slots: usize) -> Vec<usize> {
    if n_slots == 0 || e_lo >= e_hi {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(eids.len().min(n_slots));
    for &e in eids {
        if (e_lo..e_hi).contains(&e) && !out.contains(&e) {
            out.push(e);
            if out.len() >= n_slots {
                break;
            }
        }
    }
    out
}

struct DevW {
    s: Arc<CudaStream>,
    gk: Glm5Kernels,
    canon: Option<crate::w4_marlin::CanonicalLinear>,
    i8moe: Option<crate::w4_marlin::I8MoeKernels>,
    fp8: Option<crate::w4_marlin::Fp8Kernels>,
    fp8_weights: HashMap<u64, CudaSlice<u8>>,
    fp8_scratch: std::cell::RefCell<Option<(CudaSlice<u8>, CudaSlice<f32>)>>,
    token_embd: QuantWeight,
    lm: Option<QuantWeight>,
    output_norm: CudaSlice<f32>,
    /// Constant `+20.0` gate buffer used when an MLA layer omits `attn_gate.weight` (`sigmoid(20) ≈ 1`).
    ones_gate: CudaSlice<f32>,
    /// Constant `[max_rows, 24]` mix table (`pre = [w, w, w, w]`) for `HcHeadMode::{Mean, Sum}`.
    hc_head_mix: CudaSlice<f32>,
    layers: Vec<LayerW>,
    tiered_layers: Vec<bool>,
    e_lo: usize,
    e_hi: usize,
}

struct Scratch {
    ids_in: CudaSlice<u32>,
    x: CudaSlice<f32>,
    res: [CudaSlice<f32>; 2],
    flat: CudaSlice<f32>,
    mixraw: CudaSlice<f32>,
    mix_a: CudaSlice<f32>,
    mix_f: [CudaSlice<f32>; 2],
    cur: CudaSlice<f32>,
    curn: CudaSlice<f32>,
    // KDA
    kq: CudaSlice<f32>,
    kk: CudaSlice<f32>,
    kv: CudaSlice<f32>,
    kda_lora: CudaSlice<f32>,
    kf: CudaSlice<f32>,
    kg: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    kdec: CudaSlice<f32>,
    scan_out: CudaSlice<f32>,
    seg_row0: CudaSlice<u32>,
    seg_len: CudaSlice<u32>,
    st_conv: CudaSlice<u64>,
    st_s: CudaSlice<u64>,
    // MLA
    qa: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kva: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    qv: CudaSlice<f32>,
    ctx: CudaSlice<f32>,
    vbo: CudaSlice<f32>,
    rope: CudaSlice<f32>,
    row_seg: CudaSlice<u32>,
    row_pos: CudaSlice<u32>,
    tables: CudaSlice<u32>,
    // Lightning Indexer
    idx_q: CudaSlice<f32>,
    idx_k: CudaSlice<f32>,
    idx_k_ln: CudaSlice<f32>,
    idx_w: CudaSlice<f32>,
    idx_cos: CudaSlice<f32>,
    idx_sin: CudaSlice<f32>,
    idx_scores: CudaSlice<f32>,
    idx_sel: CudaSlice<u32>,
    idx_cnt: CudaSlice<u32>,
    // Dense FFN / Shared / MoE
    mix_out: CudaSlice<f32>,
    dense_g: CudaSlice<f32>,
    dense_u: CudaSlice<f32>,
    dense_m: CudaSlice<f32>,
    logits_r: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    pair_out: CudaSlice<f32>,
    order: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    ntiles: CudaSlice<u32>,
    i8_tiles: Option<CudaSlice<u32>>,
    i8_up: Option<CudaSlice<f32>>,
    route_ov: RouteOverlap,
    // Pre-quantized ActQ8 scratch
    a_xn: CudaSlice<u8>,
    a_di: CudaSlice<u8>,
    a_kda_lora: CudaSlice<u8>,
    a_qa: CudaSlice<u8>,
    a_mid: CudaSlice<u8>,
    a_dense: CudaSlice<u8>,
    // Output head
    head: CudaSlice<f32>,
    headn: CudaSlice<f32>,
    logits: CudaSlice<f32>,
}

struct KdaSeqState {
    /// `[3 * (d_conv - 1) * d_inner]` f32 causal conv history.
    conv: CudaSlice<f32>,
    /// `[n_heads * 128 * 128]` f32 delta-rule state.
    s: CudaSlice<f32>,
}

struct SeqState {
    /// Per device, per KDA layer.
    kda: Vec<Vec<KdaSeqState>>,
    /// Per device, per MLA layer: `[cap * idx_dim]` f32 indexer K cache (only when `idx_dim > 0`).
    idx_k: Vec<Vec<CudaSlice<f32>>>,
    /// Shared paged MLA block table across all MLA layers.
    block_table: Vec<u32>,
    idx_cap: usize,
    len: usize,
}

/// Options for loading [`Glm5Backend`].
pub struct Glm5LoadOpts {
    pub ordinals: Vec<usize>,
    pub cc: ComputeCap,
    pub max_context: usize,
    pub max_rows: usize,
    pub block_size: usize,
}

/// Controls whether hyper-connection `H_pre` feeds the current sublayer (`Immediate`, matching
/// `GLM-5.3-Flash`) or lags by one sublayer (`Staggered`, matching `dsv4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HcMode {
    Immediate,
    Staggered,
}

impl HcMode {
    fn from_env() -> Self {
        match std::env::var("TLLM_GLM5_HC_MODE").ok().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("staggered") | Some("lagged") | Some("dsv4") => Self::Staggered,
            _ => Self::Immediate,
        }
    }
}

/// Controls how the 4 hyper-connection streams collapse into `output_norm` when no `output_hc_*`
/// tensor exists. Note: `dsv4_hc_pre_f32` with `mix = null` reads stream 0 only, NOT mean/sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HcHeadMode {
    Mean,
    Sum,
    Stream0,
    LastMix,
}

impl HcHeadMode {
    fn from_env(hc_mode: HcMode) -> Self {
        match std::env::var("TLLM_GLM5_HC_HEAD").ok().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("mean") | Some("avg") => Self::Mean,
            Some("sum") => Self::Sum,
            Some("stream0") | Some("s0") | Some("none") => Self::Stream0,
            Some("last") | Some("last_mix") | Some("lastmix") => Self::LastMix,
            _ => match hc_mode {
                HcMode::Immediate => Self::Mean,
                HcMode::Staggered => Self::LastMix,
            },
        }
    }
}

/// CUDA backend for GLM-5.3-Flash (`glm5-next` / `glm5_next`).
pub struct Glm5Backend {
    cfg: Glm5Config,
    tp: TpGroup,
    devs: Vec<DevW>,
    mla_pools: Vec<Vec<MlaPool>>,
    scs: Vec<Scratch>,
    ar_ffn: Vec<CudaSlice<f32>>,
    /// Per-rank, per-layer deduplicated local active experts from the previous step for async H2D prefetch.
    last_active_eids: Vec<Vec<Vec<usize>>>,
    /// Per-rank, per-layer flag: true when the previous step overflowed `n_slots` (suppresses
    /// speculative `il+1` prefetch to avoid PCIe ping-pong thrashing).
    last_overflow: Vec<Vec<bool>>,
    #[allow(dead_code)]
    hybrid: HybridShareController,
    bus_tuner: BusShareTuner,
    scratch_arenas: Vec<TieredScratchArena>,
    alloc: BlockAllocator,
    seqs: HashMap<SeqId, SeqState>,
    idx_freqs: Vec<f64>,
    max_rows: usize,
    max_context: usize,
    block_size: usize,
    table_stride: usize,
    score_cap: usize,
    hc_mode: HcMode,
    hc_head: HcHeadMode,
    prof: bool,
}

fn alloc_f(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<f32>> {
    Ok(s.alloc_zeros::<f32>(n.max(1))?)
}
fn alloc_u(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<u32>> {
    Ok(s.alloc_zeros::<u32>(n.max(1))?)
}
fn alloc_u64(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<u64>> {
    Ok(s.alloc_zeros::<u64>(n.max(1))?)
}
fn alloc_b(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<u8>> {
    Ok(s.alloc_zeros::<u8>(n.max(1))?)
}

/// Exact byte upper bound for [`Glm5Backend::scratch`] + `ar_ffn` + allocation slack so zero-env-var
/// automatic `Resident` ↔ `Tiered` placement never OOMs right after layer load.
#[allow(clippy::too_many_arguments)]
fn estimate_glm5_scratch_bytes(
    c: &Glm5Config,
    max_qa: usize,
    max_kda_rank: usize,
    max_n_ff: usize,
    max_n_dense_or_sh: usize,
    r: usize,
    score_cap: usize,
    table_stride: usize,
) -> u64 {
    let n = c.hidden;
    let hc = c.hc;
    let di = c.d_inner();
    let mla = &c.mla;
    let tk = c.top_k;
    let max_tiles = r * tk / 64 + c.n_experts + 1;
    let idx_h = c.idx_heads.max(1);
    let idx_d = c.idx_dim.max(1);
    let idx_tk = c.idx_top_k.max(1);
    let half = mla.qk_rope / 2;
    let act = |elems: usize| -> u64 { (elems.div_ceil(32) * 40 + 64) as u64 };
    let f = |elems: usize| -> u64 { (elems.max(1) * 4) as u64 };
    let u = |elems: usize| -> u64 { (elems.max(1) * 4) as u64 };
    let u64b = |elems: usize| -> u64 { (elems.max(1) * 8) as u64 };

    let mut total = 0u64;
    total += u(r); // ids_in
    total += f(r * n); // x
    total += f(r * hc * n) * 2; // res[2]
    total += f(r * hc * n); // flat
    total += f(r * 24) * 4; // mixraw, mix_a, mix_f[2]
    total += f(r * n) * 2; // cur, curn
                           // KDA
    total += f(r * di) * 7; // kq, kk, kv, kf, kg, kdec, scan_out
    total += f(r * max_kda_rank.max(1)); // kda_lora
    total += f(r * c.n_heads); // beta
    total += f(r * 3 * di); // conv_out
    total += u(r) * 2; // seg_row0, seg_len
    total += u64b((c.n_kda_layers() * r).max(1)) * 2; // st_conv, st_s
                                                      // MLA
    total += f(r * max_qa.max(1)); // qa
    total += f(r * mla.n_heads * mla.q_head()); // q
    total += f(r * mla.row()); // kva
    total += f(r * mla.n_heads); // gate
    total += f(r * mla.n_heads * mla.row()); // qv
    total += f(r * mla.n_heads * mla.kv_lora); // ctx
    total += f(r * mla.n_heads * mla.v_dim); // vbo
    total += f(r * mla.qk_rope); // rope
    total += u(r) * 2; // row_seg, row_pos
    total += u((r * table_stride.max(1)).max(1)); // tables
                                                  // Lightning Indexer
    total += f(r * idx_h * idx_d); // idx_q
    total += f(r * idx_d) * 2; // idx_k, idx_k_ln
    total += f(r * idx_h); // idx_w
    total += f(r * half.max(1)) * 2; // idx_cos, idx_sin
    total += f(r * score_cap.max(1)); // idx_scores
    total += u(r * idx_tk); // idx_sel
    total += u(r); // idx_cnt
                   // FFN / MoE
    total += f(r * n); // mix_out
    total += f(r * max_n_dense_or_sh.max(1)) * 3; // dense_g, dense_u, dense_m
    total += f(r * c.n_experts); // logits_r
    total += u(r * tk) * 3; // ids, wts, order
    total += f(r * tk * max_n_ff.max(1)); // mid
    total += f(r * tk * n); // pair_out
    total += u(3 * max_tiles); // tiles
    total += u(1); // ntiles
    total += u((c.n_experts + (r * tk).div_ceil(16) + 1) * 4); // i8_tiles
    total += f(r * tk * max_n_ff.max(1)); // i8_up
                                          // ActQ8 scratch
    total += act(r * n); // a_xn
    total += act(r * di.max(mla.n_heads * mla.v_dim)); // a_di
    total += act(r * max_kda_rank.max(1)); // a_kda_lora
    total += act(r * max_qa.max(1)); // a_qa
    total += act(r * tk * max_n_ff.max(1)); // a_mid
    total += act(r * max_n_dense_or_sh.max(1)); // a_dense
                                                // Output head + AR
    total += f(r * n) * 2; // head, headn
    total += f(r * c.vocab); // logits
    total += f(r * n); // ar_ffn
                       // CUDA allocation rounding slack across device slices.
    total += 128u64 << 20;
    total
}

// ---------------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------------

impl Glm5Backend {
    pub fn config(&self) -> &Glm5Config {
        &self.cfg
    }

    pub fn load(path: impl AsRef<std::path::Path>, opts: Glm5LoadOpts) -> Result<Self> {
        let g = Arc::new(Gguf::open(path.as_ref())?);
        let cfg = Glm5Config::from_gguf(&g)?;
        if cfg.n_mla_layers() > 0 {
            ensure!(
                cfg.mla.kernel_supported(),
                "glm5: absorbed-MLA kernels require kv_lora=512, qk_rope in {{0,64}}, 4-aligned qk_nope>0, v_dim>0 \
                 (got kv_lora={}, qk_rope={}, qk_nope={}, v_dim={})",
                cfg.mla.kv_lora,
                cfg.mla.qk_rope,
                cfg.mla.qk_nope,
                cfg.mla.v_dim
            );
        }
        let w = opts.ordinals.len();
        ensure!(w >= 1, "glm5 needs at least one GPU");
        ensure!(w <= cfg.n_experts, "glm5: {w} GPUs exceeds {} experts", cfg.n_experts);

        let block_size = opts.block_size.max(16);
        let max_context = opts.max_context.min(cfg.max_context).max(block_size);
        let table_stride = max_context.div_ceil(block_size);
        let score_cap = if cfg.idx_dim > 0 { max_context + 2 } else { 1 };
        let max_rows = if cfg.idx_dim > 0 {
            opts.max_rows.clamp(1, ((256usize << 20) / 4 / score_cap).max(1))
        } else {
            opts.max_rows.max(1)
        };
        let n_kv_blocks = std::env::var("TLLM_GLM5_KV_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| table_stride.max(64));
        let hc_mode = HcMode::from_env();
        let hc_head = HcHeadMode::from_env(hc_mode);

        let tp = TpGroup::new(&opts.ordinals)?;
        let min_total_vram =
            tp.ctxs.iter().filter_map(|c| c.mem_get_info().ok().map(|(_, t)| t as u64)).min().unwrap_or(u64::MAX);
        let max_rows = if min_total_vram <= (28u64 << 30) {
            max_rows.min(128)
        } else if min_total_vram <= (64u64 << 30) {
            max_rows.min(256)
        } else {
            max_rows
        };
        let t0 = std::time::Instant::now();
        let n = cfg.hidden;
        let per_e = cfg.n_experts.div_ceil(w);
        let (ctxs, streams) = (&tp.ctxs, &tp.streams);

        let load_rank = |gi: usize| -> Result<(DevW, Vec<MlaPool>, usize, usize, usize)> {
            // SAFETY: bind this worker thread to its own GPU context before any CUDA or pinned-RAM calls.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, thread context binding
            let rc = unsafe { cu::cuCtxSetCurrent(ctxs[gi].cu_ctx()) };
            ensure!(rc == cu::CUresult::CUDA_SUCCESS, "glm5: cuCtxSetCurrent failed for rank {gi}: {rc:?}");
            let s = streams[gi].clone();
            let gk = Glm5Kernels::load(&s, opts.cc)?;
            let canon = crate::w4_marlin::CanonicalLinear::load(s.context()).unwrap_or_else(|e| {
                tracing::warn!("glm5: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
                None
            });
            let i8moe = if crate::w4_marlin::W4MarlinKernels::i8tc_enabled() && cfg.n_experts <= 512 {
                crate::w4_marlin::I8MoeKernels::load(s.context()).unwrap_or_else(|e| {
                    tracing::warn!("glm5: I8MoeKernels PTX failed to load ({e}); using legacy MoE kernels");
                    None
                })
            } else {
                None
            };
            let (e_lo, e_hi) = ((gi * per_e).min(cfg.n_experts - 1), ((gi + 1) * per_e).min(cfg.n_experts));
            ensure!(e_lo < e_hi, "glm5: GPU {gi} would hold no experts");

            let token_embd = load_w(&g, &s, "token_embd.weight")?;
            let mut lm = if g.has_tensor("output.weight") { Some(load_w(&g, &s, "output.weight")?) } else { None };
            let output_norm = load_vec(&g, &s, "output_norm.weight")?;
            let ones_gate_host = vec![20.0f32; max_rows * cfg.mla.n_heads];
            let ones_gate = s.clone_htod(&ones_gate_host)?;
            let mut hc_head_mix_host = vec![0.0f32; max_rows * 24];
            let head_w = if hc_head == HcHeadMode::Sum { 1.0f32 } else { 0.25f32 };
            for r in 0..max_rows {
                for s_idx in 0..cfg.hc {
                    hc_head_mix_host[r * 24 + s_idx] = head_w;
                }
            }
            let hc_head_mix = s.clone_htod(&hc_head_mix_host)?;

            let mut layers = Vec::with_capacity(cfg.n_layers);
            let mut max_qa = 0usize;
            let mut max_kda_rank = 0usize;
            let mut max_n_ff = 0usize;
            let mut max_n_dense_or_sh = 0usize;

            for il in 0..cfg.n_layers {
                let p = format!("blk.{il}");
                let hc_of = |kind: &str| -> Result<HcDev> {
                    let fn_w = load_w(&g, &s, &format!("{p}.hc_{kind}_fn.weight"))?;
                    ensure!(
                        fn_w.n_in == cfg.hc * n && fn_w.n_out == (2 + cfg.hc) * cfg.hc,
                        "glm5: layer {il} bad hc_{kind}_fn shape ([{}, {}])",
                        fn_w.n_in,
                        fn_w.n_out
                    );
                    let (_, base) = load_f32_vec(&g, &s, &format!("{p}.hc_{kind}_base.weight"))?;
                    let (_, scale) = load_f32_vec(&g, &s, &format!("{p}.hc_{kind}_scale.weight"))?;
                    ensure!(base.len() == 24 && scale.len() == 3, "glm5: layer {il} bad hc_{kind} base/scale");
                    let all: Vec<f32> = base.iter().chain(scale.iter()).copied().collect();
                    Ok(HcDev { fn_w, hcw: s.clone_htod(&all)? })
                };

                let mixer = if cfg.recurrent[il] {
                    let di = cfg.d_inner();
                    let mut conv = host_f32(&g, &format!("{p}.ssm_conv1d_q.weight"))?;
                    conv.extend(host_f32(&g, &format!("{p}.ssm_conv1d_k.weight"))?);
                    conv.extend(host_f32(&g, &format!("{p}.ssm_conv1d_v.weight"))?);
                    ensure!(conv.len() == 3 * di * cfg.d_conv, "glm5: layer {il} bad KDA conv shape");
                    let q = load_w(&g, &s, &format!("{p}.attn_q.weight"))?;
                    let k = load_w(&g, &s, &format!("{p}.attn_k.weight"))?;
                    let v = load_w(&g, &s, &format!("{p}.attn_v.weight"))?;
                    let out = load_w(&g, &s, &format!("{p}.attn_output.weight"))?;
                    ensure!(
                        q.n_in == n && q.n_out == di && k.n_in == n && k.n_out == di && v.n_in == n && v.n_out == di,
                        "glm5: layer {il} bad KDA q/k/v shapes"
                    );
                    ensure!(
                        out.n_in == di && out.n_out == n,
                        "glm5: layer {il} bad KDA attn_output shape ([{}, {}] != [{di}, {n}])",
                        out.n_in,
                        out.n_out
                    );
                    let f_a = load_w(&g, &s, &format!("{p}.ssm_f_a.weight"))?;
                    let fb_name = format!("{p}.ssm_f_b.weight");
                    let f_b = if g.has_tensor(&fb_name) {
                        let fb = load_w(&g, &s, &fb_name)?;
                        ensure!(
                            f_a.n_in == n && f_a.n_out == fb.n_in && fb.n_out == di,
                            "glm5: layer {il} bad ssm_f_a/ssm_f_b shapes ([{}, {}] -> [{}, {}], expected {n} -> r -> {di})",
                            f_a.n_in,
                            f_a.n_out,
                            fb.n_in,
                            fb.n_out
                        );
                        max_kda_rank = max_kda_rank.max(f_a.n_out);
                        Some(fb)
                    } else {
                        ensure!(
                            f_a.n_in == n && f_a.n_out == di,
                            "glm5: layer {il} bad ssm_f_a shape ([{}, {}] != [{n}, {di}])",
                            f_a.n_in,
                            f_a.n_out
                        );
                        None
                    };
                    let g_a = load_w(&g, &s, &format!("{p}.ssm_g_a.weight"))?;
                    let gb_name = format!("{p}.ssm_g_b.weight");
                    let g_b = if g.has_tensor(&gb_name) {
                        let gb = load_w(&g, &s, &gb_name)?;
                        ensure!(
                            g_a.n_in == n && g_a.n_out == gb.n_in && gb.n_out == di,
                            "glm5: layer {il} bad ssm_g_a/ssm_g_b shapes ([{}, {}] -> [{}, {}], expected {n} -> r -> {di})",
                            g_a.n_in,
                            g_a.n_out,
                            gb.n_in,
                            gb.n_out
                        );
                        max_kda_rank = max_kda_rank.max(g_a.n_out);
                        Some(gb)
                    } else {
                        ensure!(
                            g_a.n_in == n && g_a.n_out == di,
                            "glm5: layer {il} bad ssm_g_a shape ([{}, {}] != [{n}, {di}])",
                            g_a.n_in,
                            g_a.n_out
                        );
                        None
                    };
                    let beta = load_w(&g, &s, &format!("{p}.ssm_beta.weight"))?;
                    ensure!(
                        beta.n_in == n && beta.n_out == cfg.n_heads,
                        "glm5: layer {il} bad ssm_beta shape ([{}, {}] != [{n}, {}])",
                        beta.n_in,
                        beta.n_out,
                        cfg.n_heads
                    );
                    let (a_raw, a_host) = load_f32_vec(&g, &s, &format!("{p}.ssm_a"))?;
                    // `glm5-next` GGUFs store `ssm_a = -exp(A_log)` (all negative, e.g. `[-11.6, -1.04]`),
                    // while `bailingmoe3` stores `+exp(A_log)` (all positive). `ling_kda_prep_f32` expects
                    // `+exp(A_log)` in `exp(lower_bound * sigmoid((f + dt) * a[h]))`, so negate when negative.
                    let a = if a_host.iter().copied().fold(f32::NEG_INFINITY, f32::max) < 0.0 {
                        if il == 0 && gi == 0 {
                            tracing::info!(
                                "glm5: negating negative ssm_a (-exp(A_log)) to +exp(A_log) for ling_kda_prep_f32"
                            );
                        }
                        let pos: Vec<f32> = a_host.iter().map(|v| -*v).collect();
                        s.clone_htod(&pos)?
                    } else {
                        a_raw
                    };
                    let (dt_b, dt_host) = load_f32_vec(&g, &s, &format!("{p}.ssm_dt.bias"))?;
                    let (o_norm, on_host) = load_f32_vec(&g, &s, &format!("{p}.ssm_norm.weight"))?;
                    ensure!(
                        a_host.len() == cfg.n_heads && dt_host.len() == di && on_host.len() == cfg.kda_dim,
                        "glm5: layer {il} bad KDA vector shapes (a={}, dt_b={}, ssm_norm={})",
                        a_host.len(),
                        dt_host.len(),
                        on_host.len()
                    );
                    MixerW::Kda(KdaW {
                        q,
                        k,
                        v,
                        f_a,
                        f_b,
                        g_a,
                        g_b,
                        beta,
                        out,
                        conv: s.clone_htod(&conv)?,
                        a,
                        dt_b,
                        o_norm,
                    })
                } else {
                    let m = &cfg.mla;
                    let kb_name = format!("{p}.attn_k_b.weight");
                    let vb_name = format!("{p}.attn_v_b.weight");
                    let q = if cfg.q_lora > 0 {
                        let a = load_w(&g, &s, &format!("{p}.attn_q_a.weight"))?;
                        let (norm, norm_host) = load_f32_vec(&g, &s, &format!("{p}.attn_q_a_norm.weight"))?;
                        let b = load_w(&g, &s, &format!("{p}.attn_q_b.weight"))?;
                        ensure!(
                            a.n_in == n
                                && a.n_out == cfg.q_lora
                                && norm_host.len() == cfg.q_lora
                                && b.n_in == cfg.q_lora
                                && b.n_out == m.n_heads * m.q_head(),
                            "glm5: layer {il} bad MLA q_a/q_a_norm/q_b shapes"
                        );
                        max_qa = max_qa.max(a.n_out);
                        QProj::Lora { a, norm, b }
                    } else {
                        let wq = load_w(&g, &s, &format!("{p}.attn_q.weight"))?;
                        ensure!(
                            wq.n_in == n && wq.n_out == m.n_heads * m.q_head(),
                            "glm5: layer {il} bad MLA attn_q shape"
                        );
                        QProj::Plain(wq)
                    };
                    let kv_a = load_w(&g, &s, &format!("{p}.attn_kv_a_mqa.weight"))?;
                    ensure!(
                        kv_a.n_in == n && kv_a.n_out == m.row(),
                        "glm5: layer {il} bad attn_kv_a_mqa shape ([{}, {}] != [{n}, {}])",
                        kv_a.n_in,
                        kv_a.n_out,
                        m.row()
                    );
                    let (kv_norm, kv_norm_host) = load_f32_vec(&g, &s, &format!("{p}.attn_kv_a_norm.weight"))?;
                    ensure!(kv_norm_host.len() == m.kv_lora, "glm5: layer {il} bad attn_kv_a_norm len");
                    let proj = if m.bf16_supported() {
                        let kb = host_bf16(&g, &kb_name)?;
                        let vb = host_bf16(&g, &vb_name)?;
                        ensure!(kb.len() == m.n_heads * m.kv_lora * m.qk_nope, "glm5: layer {il} bad attn_k_b shape");
                        ensure!(vb.len() == m.n_heads * m.kv_lora * m.v_dim, "glm5: layer {il} bad attn_v_b shape");
                        MlaWeights::Bf16(MlaProjBf16 { k_b: s.clone_htod(&kb)?, v_b: s.clone_htod(&vb)?, kv_norm })
                    } else {
                        let kb = host_f32(&g, &kb_name)?;
                        let vb = host_f32(&g, &vb_name)?;
                        ensure!(kb.len() == m.n_heads * m.kv_lora * m.qk_nope, "glm5: layer {il} bad attn_k_b shape");
                        ensure!(vb.len() == m.n_heads * m.kv_lora * m.v_dim, "glm5: layer {il} bad attn_v_b shape");
                        MlaWeights::F32(MlaProj { k_b: s.clone_htod(&kb)?, v_b: s.clone_htod(&vb)?, kv_norm })
                    };
                    let gate_name = format!("{p}.attn_gate.weight");
                    let gate = if g.has_tensor(&gate_name) {
                        let gw = load_w(&g, &s, &gate_name)?;
                        ensure!(
                            gw.n_in == n && gw.n_out == m.n_heads,
                            "glm5: layer {il} bad attn_gate shape ([{}, {}] != [{n}, {}])",
                            gw.n_in,
                            gw.n_out,
                            m.n_heads
                        );
                        Some(gw)
                    } else {
                        None
                    };
                    let out = load_w(&g, &s, &format!("{p}.attn_output.weight"))?;
                    ensure!(
                        out.n_in == m.n_heads * m.v_dim && out.n_out == n,
                        "glm5: layer {il} bad MLA attn_output shape ([{}, {}] != [{}, {n}])",
                        out.n_in,
                        out.n_out,
                        m.n_heads * m.v_dim
                    );
                    let idx_qb = format!("{p}.indexer.attn_q_b.weight");
                    let idx_k = format!("{p}.indexer.attn_k.weight");
                    let idx_proj = format!("{p}.indexer.proj.weight");
                    let indexer = if cfg.idx_dim > 0
                        && cfg.idx_types.get(il).copied().unwrap_or(true)
                        && g.has_tensor(&idx_qb)
                        && g.has_tensor(&idx_k)
                        && g.has_tensor(&idx_proj)
                    {
                        let kn_name = format!("{p}.indexer.k_norm.weight");
                        let k_norm = if g.has_tensor(&kn_name) {
                            let (kn, kn_host) = load_f32_vec(&g, &s, &kn_name)?;
                            ensure!(kn_host.len() == cfg.idx_dim, "glm5: layer {il} bad indexer.k_norm.weight len");
                            Some(kn)
                        } else {
                            None
                        };
                        let knb_name = format!("{p}.indexer.k_norm.bias");
                        let k_norm_bias = if g.has_tensor(&knb_name) {
                            let (kb, kb_host) = load_f32_vec(&g, &s, &knb_name)?;
                            ensure!(kb_host.len() == cfg.idx_dim, "glm5: layer {il} bad indexer.k_norm.bias len");
                            Some(kb)
                        } else {
                            None
                        };
                        let ape_name = format!("{p}.indexer_compressor_ape.weight");
                        let comp_ape = if g.has_tensor(&ape_name) {
                            let ape = host_f32(&g, &ape_name)?;
                            ensure!(
                                ape.len() == cfg.idx_dim * cfg.idx_kpool,
                                "glm5: layer {il} bad indexer_compressor_ape len ({} != {} * {})",
                                ape.len(),
                                cfg.idx_dim,
                                cfg.idx_kpool
                            );
                            Some(s.clone_htod(&ape)?)
                        } else {
                            None
                        };
                        let cg_name = format!("{p}.indexer_compressor_gate.weight");
                        let comp_gate = if g.has_tensor(&cg_name) {
                            let cg = load_w(&g, &s, &cg_name)?;
                            ensure!(
                                cg.n_in == n && cg.n_out == cfg.idx_dim,
                                "glm5: layer {il} bad indexer_compressor_gate shape ([{}, {}] != [{n}, {}])",
                                cg.n_in,
                                cg.n_out,
                                cfg.idx_dim
                            );
                            Some(cg)
                        } else {
                            None
                        };
                        Some(IndexerW {
                            q_b: load_w(&g, &s, &idx_qb)?,
                            k: load_w(&g, &s, &idx_k)?,
                            k_norm,
                            k_norm_bias,
                            proj: load_w(&g, &s, &idx_proj)?,
                            comp_ape,
                            comp_gate,
                        })
                    } else {
                        None
                    };
                    MixerW::Mla(MlaW { q, kv_a, gate, out, proj, indexer })
                };

                let ffn = if il < cfg.n_dense {
                    let gate = load_w(&g, &s, &format!("{p}.ffn_gate.weight"))?;
                    max_n_dense_or_sh = max_n_dense_or_sh.max(gate.n_out);
                    FfnW::Dense {
                        gate,
                        up: load_w(&g, &s, &format!("{p}.ffn_up.weight"))?,
                        down: load_w(&g, &s, &format!("{p}.ffn_down.weight"))?,
                    }
                } else {
                    let n_ff = g.tensor(&format!("{p}.ffn_down_exps.weight"))?.dims[0] as usize;
                    max_n_ff = max_n_ff.max(n_ff);
                    let sh_g_name = format!("{p}.ffn_gate_shexp.weight");
                    let (shared, n_ff_shared) = if cfg.n_shared > 0 && g.has_tensor(&sh_g_name) {
                        let sg = load_w(&g, &s, &sh_g_name)?;
                        let ns = sg.n_out;
                        max_n_dense_or_sh = max_n_dense_or_sh.max(ns);
                        (
                            Some(SharedW {
                                gate: sg,
                                up: load_w(&g, &s, &format!("{p}.ffn_up_shexp.weight"))?,
                                down: load_w(&g, &s, &format!("{p}.ffn_down_shexp.weight"))?,
                            }),
                            ns,
                        )
                    } else {
                        (None, 0)
                    };
                    let bias_name = format!("{p}.exp_probs_b.bias");
                    let (bias, bias_host) = if g.has_tensor(&bias_name) {
                        load_f32_vec(&g, &s, &bias_name)?
                    } else {
                        (alloc_f(&s, cfg.n_experts)?, vec![0.0f32; cfg.n_experts])
                    };
                    FfnW::Moe {
                        router: load_w(&g, &s, &format!("{p}.ffn_gate_inp.weight"))?,
                        bias,
                        bias_host,
                        experts: MoeExperts::Pending,
                        shared,
                        n_ff,
                        n_ff_shared,
                    }
                };

                layers.push(LayerW {
                    attn_norm: load_vec(&g, &s, &format!("{p}.attn_norm.weight"))?,
                    hc_attn: hc_of("attn")?,
                    mixer,
                    ffn_norm: load_vec(&g, &s, &format!("{p}.ffn_norm.weight"))?,
                    hc_ffn: hc_of("ffn")?,
                    ffn,
                });
            }

            // Allocate paged MLA latent KV pools (1 per MLA layer).
            let mut mla_pools = Vec::with_capacity(cfg.n_mla_layers());
            for _ in 0..cfg.n_mla_layers() {
                mla_pools.push(MlaPool::new(&s, n_kv_blocks, block_size, cfg.mla.row())?);
            }

            // ---- Canonical dense repack (TLLM-INT8 / W4 / Compact-U8 / W8) ----
            if let Some(c) = &canon {
                let mut net_extra = 0usize;
                let mut peak_one = 0usize;
                let _ = for_each_dense_mut(&mut layers, lm.as_mut(), |qw| {
                    if qw.n_out >= 64 && qw.ty != GgmlType::FP8E4M3 {
                        let est = canon_repack_bytes(qw);
                        if est > 0 {
                            net_extra = net_extra.saturating_add(est.saturating_sub(qw.bytes.len()));
                            peak_one = peak_one.max(est);
                        }
                    }
                    Ok(())
                });
                let extra = net_extra.saturating_add(peak_one);
                let fits = peak_one > 0
                    && s.context()
                        .mem_get_info()
                        .is_ok_and(|(free, _)| (free as u64) > (extra as u64).saturating_add(2u64 << 30));
                if fits {
                    let mut n_rep = 0usize;
                    let tr = std::time::Instant::now();
                    for_each_dense_mut(&mut layers, lm.as_mut(), |qw| {
                        if qw.n_out >= 64
                            && qw.n_in.is_multiple_of(32)
                            && qw.ty != GgmlType::FP8E4M3
                            && c.repack(&s, qw)?
                        {
                            n_rep += 1;
                        }
                        Ok(())
                    })?;
                    if n_rep > 0 {
                        s.synchronize()?;
                        tracing::info!(
                            rank = gi,
                            repacked = n_rep,
                            ms = format_args!("{:.1}", tr.elapsed().as_secs_f64() * 1e3),
                            "glm5: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                        );
                    }
                }
            }

            // ---- Block-FP8 (`TLLM-FP8`) dense repack (only when FP8E4M3 tensors exist) ----
            let mut fp8_n = 0usize;
            let mut fp8_extra = 0u64;
            let mut fp8_peak = 0u64;
            let mut fp8_max_in = 0usize;
            for_each_dense_mut(&mut layers, lm.as_mut(), |qw| {
                if qw.ty == GgmlType::FP8E4M3 && crate::w4_marlin::Fp8Kernels::can_dispatch(qw.n_in, qw.n_out) {
                    let packed = crate::w4_marlin::Fp8Kernels::packed_bytes(qw.n_in, qw.n_out) as u64;
                    fp8_extra = fp8_extra.saturating_add(packed.saturating_sub(qw.bytes.len() as u64));
                    fp8_peak = fp8_peak.max(packed);
                    fp8_max_in = fp8_max_in.max(qw.n_in);
                    fp8_n += 1;
                }
                Ok(())
            })?;
            let fp8 = if fp8_n > 0 {
                match crate::w4_marlin::Fp8Kernels::load(s.context()) {
                    Ok(Some(k)) => Some(k),
                    Ok(None) => None,
                    Err(e) => {
                        tracing::warn!("glm5: Fp8Kernels PTX failed to load ({e}); using fallback FP8 kernels");
                        None
                    }
                }
            } else {
                None
            };
            let mut fp8_weights: HashMap<u64, CudaSlice<u8>> = HashMap::new();
            let mut fp8_scratch = None;
            if let Some(fp8k) = &fp8 {
                let sc_bytes =
                    (max_rows.saturating_mul(fp8_max_in) + max_rows.saturating_mul(std::mem::size_of::<f32>())) as u64;
                let free = s.context().mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
                let need = fp8_peak.saturating_add(fp8_extra).saturating_add(sc_bytes).saturating_add(256u64 << 20);
                if free > need {
                    let tr = std::time::Instant::now();
                    let mut n_rep = 0usize;
                    for_each_dense_mut(&mut layers, lm.as_mut(), |qw| {
                        if qw.ty == GgmlType::FP8E4M3 && crate::w4_marlin::Fp8Kernels::can_dispatch(qw.n_in, qw.n_out) {
                            let packed = crate::w4_marlin::Fp8Kernels::packed_bytes(qw.n_in, qw.n_out);
                            let mut q = s.alloc_zeros::<u8>(packed)?;
                            fp8k.repack_e4m3(&s, &mut q, &qw.bytes, qw.n_in, qw.n_out)?;
                            s.synchronize()?;
                            let stub = s.alloc_zeros::<u8>(16)?;
                            let key = stub.device_ptr(&s).0;
                            qw.bytes = stub;
                            fp8_weights.insert(key, q);
                            n_rep += 1;
                        }
                        Ok(())
                    })?;
                    if n_rep > 0 {
                        fp8_scratch =
                            Some((s.alloc_zeros::<u8>(max_rows * fp8_max_in)?, s.alloc_zeros::<f32>(max_rows)?));
                        tracing::info!(
                            rank = gi,
                            repacked = n_rep,
                            native_fp8_mma = fp8k.is_native_fp8_mma(),
                            ms = format_args!("{:.1}", tr.elapsed().as_secs_f64() * 1e3),
                            "glm5: TLLM-FP8 dense repack complete"
                        );
                    }
                }
            }

            // ---- Routed MoE experts: automatic Resident ↔ Tiered (zero env vars required) ----
            let n_local = e_hi - e_lo;
            let free = s.context().mem_get_info()?.0 as u64;
            let reserve =
                std::env::var("TLLM_GLM5_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(2048) << 20;
            let tiered_reserve =
                std::env::var("TLLM_GLM5_TIERED_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512)
                    << 20;
            let tiered_slots_override =
                std::env::var("TLLM_GLM5_TIERED_SLOTS").ok().and_then(|v| v.parse::<usize>().ok());
            let scratch_est_bytes = estimate_glm5_scratch_bytes(
                &cfg,
                max_qa,
                max_kda_rank,
                max_n_ff,
                max_n_dense_or_sh,
                max_rows,
                score_cap,
                table_stride,
            );
            let kda_seq_bytes = (cfg.n_kda_layers() as u64).saturating_mul(
                (cfg.n_heads * cfg.kda_dim * cfg.kda_dim + 3 * cfg.d_conv.saturating_sub(1) * cfg.d_inner()) as u64 * 4,
            );
            // Reserve enough KDA recurrent state (+ initial indexer K cache) for concurrent server
            // batches (`B=32`) so automatic `Tiered` fallback never OOMs mid-batch on 24 GB GPUs.
            let kda_state_reserve = kda_seq_bytes.saturating_mul(32);
            let idx_state_reserve = if cfg.idx_dim > 0 {
                (cfg.n_mla_layers() as u64).saturating_mul(256 * cfg.idx_dim as u64 * 4).saturating_mul(32)
            } else {
                0
            };
            let state_reserve = kda_state_reserve.saturating_add(idx_state_reserve);
            let effective_reserve =
                reserve.max(state_reserve.saturating_add(scratch_est_bytes).saturating_add(1024u64 << 20));
            let mut budget = match std::env::var("TLLM_GLM5_EXPERT_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
                Some(mb) => mb << 20,
                None => free.saturating_sub(effective_reserve),
            };

            let mut peak_per_raw = 0usize;
            let mut layer_i8_need = vec![0u64; cfg.n_layers];
            let mut layer_i8_slot_bytes = vec![0u64; cfg.n_layers];
            for il in 0..cfg.n_layers {
                if !matches!(layers[il].ffn, FfnW::Moe { .. }) {
                    continue;
                }
                let p = format!("blk.{il}");
                let g_t = g.tensor(&format!("{p}.ffn_gate_exps.weight"))?;
                let u_t = g.tensor(&format!("{p}.ffn_up_exps.weight"))?;
                let d_t = g.tensor(&format!("{p}.ffn_down_exps.weight"))?;
                let n_ff = d_t.dims[0] as usize;
                peak_per_raw = peak_per_raw
                    .max(g_t.ty.bytes_for((n * n_ff) as u64))
                    .max(u_t.ty.bytes_for((n * n_ff) as u64))
                    .max(d_t.ty.bytes_for((n_ff * n) as u64));
                let can_i8 = canon.is_some()
                    && i8moe.is_some()
                    && cfg.n_experts <= 512
                    && supports_i8_moe(g_t.ty, n)
                    && supports_i8_moe(u_t.ty, n)
                    && supports_i8_moe(d_t.ty, n_ff);
                if can_i8 {
                    let bg = i8_expert_bytes(g_t.ty, n, n_ff, n_local);
                    let bu = i8_expert_bytes(u_t.ty, n, n_ff, n_local);
                    let bd = i8_expert_bytes(d_t.ty, n_ff, n, n_local);
                    layer_i8_need[il] = (bg + bu + bd + 3 * 3 * cfg.n_experts * std::mem::size_of::<u64>()) as u64;
                    layer_i8_slot_bytes[il] = (crate::w4_marlin::W4MarlinKernels::i8tc_bytes(g_t.ty, n, n_ff)
                        + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(u_t.ty, n, n_ff)
                        + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(d_t.ty, n_ff, n))
                        as u64;
                }
            }
            let total_i8_need: u64 = layer_i8_need.iter().sum();
            let min_tiered_slots = cfg.top_k.clamp(1, n_local) as u64;
            // Default ON when not 100% resident: equal per-layer slots cache Zipfian hot experts
            // in every MoE layer (GLM-5.3-Flash Q2_K_S 4xA5000: n_slots=24, B=5 13.3 -> 16.4 +23%,
            // B=32 19.0 -> 36.7 +93%).
            let even_slots = std::env::var("TLLM_GLM5_EVEN_SLOTS").map_or(true, |v| v != "0");
            if even_slots && total_i8_need > budget {
                budget = 0;
            }
            let mut repack_tmp =
                if canon.is_some() && i8moe.is_some() && peak_per_raw > 0 && layer_i8_need.iter().any(|&b| b > 0) {
                    Some(s.alloc_zeros::<u8>(peak_per_raw + 64)?)
                } else {
                    None
                };

            let t0_exp = std::time::Instant::now();
            let mut n_res_unified = 0usize;
            let mut n_tiered = 0usize;
            let mut n_res_raw = 0usize;
            let mut tiered_logged = false;
            let mut native_logged = false;
            let w4k_arc = canon.as_ref().map(|c| Arc::new(c.k.clone()));

            for il in 0..cfg.n_layers {
                if !matches!(layers[il].ffn, FfnW::Moe { .. }) {
                    continue;
                }
                let p = format!("blk.{il}");
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                let need_i8 = layer_i8_need[il];
                let experts = if need_i8 > 0 {
                    let can = canon.as_ref().context("missing CanonicalLinear for TLLM-INT8 MoE")?;
                    let tmp = repack_tmp.as_mut().context("missing repack temp buffer for TLLM-INT8 MoE")?;
                    let rem_min_tiered = if total_i8_need > budget {
                        layer_i8_slot_bytes[il + 1..].iter().sum::<u64>().saturating_mul(min_tiered_slots)
                    } else {
                        0
                    };
                    if need_i8 <= budget && budget.saturating_sub(need_i8) >= rem_min_tiered {
                        budget -= need_i8;
                        let u_gate = load_resident_i8_matrix(&g, &s, &can.k, &g_name, e_lo, e_hi, tmp)?;
                        let u_up = load_resident_i8_matrix(&g, &s, &can.k, &u_name, e_lo, e_hi, tmp)?;
                        let u_down = load_resident_i8_matrix(&g, &s, &can.k, &d_name, e_lo, e_hi, tmp)?;
                        let tracker = SlotTracker::new(cfg.n_experts, 0, TieredSlotPolicy::default());
                        let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                        n_res_unified += 1;
                        MoeExperts::ResidentUnified(um)
                    } else {
                        // Once a layer enters Tiered, set budget = 0 so smaller tail layers cannot
                        // steal from the tiered slot pool, and count ALL remaining `b > 0` layers.
                        budget = 0;
                        let rem_tiered = layer_i8_need[il..].iter().filter(|&&b| b > 0).count();
                        let g_t = g.tensor(&g_name)?;
                        let u_t = g.tensor(&u_name)?;
                        let d_t = g.tensor(&d_name)?;
                        let n_ff = d_t.dims[0] as usize;
                        let slot_bytes = (crate::w4_marlin::W4MarlinKernels::i8tc_bytes(g_t.ty, n, n_ff)
                            + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(u_t.ty, n, n_ff)
                            + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(d_t.ty, n_ff, n))
                            as u64;
                        let ptr_table_bytes =
                            (3 * cfg.n_experts * std::mem::size_of::<u64>() * rem_tiered.max(1)) as u64;
                        let scratch_arena_reserve = (2 * cfg.top_k.min(16)) as u64 * slot_bytes;
                        let headroom = tiered_reserve
                            .saturating_add(state_reserve)
                            .saturating_add(scratch_est_bytes)
                            .saturating_add(ptr_table_bytes)
                            .saturating_add(scratch_arena_reserve)
                            .saturating_add(slot_bytes);
                        let cur_free = s.context().mem_get_info()?.0 as u64;
                        ensure!(
                            cur_free > headroom.saturating_add(slot_bytes),
                            "glm5: rank {gi} layer {il} tiered experts need >= {:.1} MiB for 1 VRAM slot + \
                             {:.1} MiB headroom, only {:.1} MiB free",
                            slot_bytes as f64 / (1u64 << 20) as f64,
                            headroom as f64 / (1u64 << 20) as f64,
                            cur_free as f64 / (1u64 << 20) as f64
                        );
                        let pool_budget = cur_free.saturating_sub(headroom);
                        let rem_slot_sum: u64 = layer_i8_slot_bytes[il..].iter().sum();
                        let n_slots = match tiered_slots_override {
                            Some(ov) => ov.clamp(1, n_local),
                            None => (pool_budget / rem_slot_sum.max(1)).clamp(1, n_local as u64) as usize,
                        };
                        if n_slots >= n_local && tiered_slots_override.is_none() {
                            let u_gate = load_resident_i8_matrix(&g, &s, &can.k, &g_name, e_lo, e_hi, tmp)?;
                            let u_up = load_resident_i8_matrix(&g, &s, &can.k, &u_name, e_lo, e_hi, tmp)?;
                            let u_down = load_resident_i8_matrix(&g, &s, &can.k, &d_name, e_lo, e_hi, tmp)?;
                            let tracker = SlotTracker::new(cfg.n_experts, 0, TieredSlotPolicy::default());
                            let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                            n_res_unified += 1;
                            MoeExperts::ResidentUnified(um)
                        } else {
                            if !tiered_logged {
                                tiered_logged = true;
                                tracing::info!(
                                    rank = gi,
                                    first_layer = il,
                                    rem_tiered,
                                    n_slots,
                                    top_k = cfg.top_k,
                                    slot_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                                    free_mib = format_args!("{:.1}", cur_free as f64 / (1u64 << 20) as f64),
                                    headroom_mib = format_args!("{:.1}", headroom as f64 / (1u64 << 20) as f64),
                                    kda_reserve_mib = format_args!("{:.1}", kda_state_reserve as f64 / (1u64 << 20) as f64),
                                    "glm5: automatic Tiered fallback (zero-copy sharded PinnedPlane + bounded VRAM slots)"
                                );
                            }
                            let w4k_shared = w4k_arc.as_ref().context("missing W4MarlinKernels for tiered MoE")?;
                            let (u_gate, gate_ty) = load_tiered_i8_matrix(
                                &g,
                                s.context(),
                                &s,
                                w4k_shared,
                                &g_name,
                                e_lo,
                                e_hi,
                                n_slots,
                                tmp,
                            )?;
                            let (u_up, up_ty) = load_tiered_i8_matrix(
                                &g,
                                s.context(),
                                &s,
                                w4k_shared,
                                &u_name,
                                e_lo,
                                e_hi,
                                n_slots,
                                tmp,
                            )?;
                            let (u_down, down_ty) = load_tiered_i8_matrix(
                                &g,
                                s.context(),
                                &s,
                                w4k_shared,
                                &d_name,
                                e_lo,
                                e_hi,
                                n_slots,
                                tmp,
                            )?;
                            let transfer_bytes = u_gate.host_transfer_bytes()
                                + u_up.host_transfer_bytes()
                                + u_down.host_transfer_bytes();
                            if !native_logged && transfer_bytes < slot_bytes as usize {
                                native_logged = true;
                                tracing::info!(
                                    rank = gi,
                                    first_layer = il,
                                    native_mib = format_args!("{:.2}", transfer_bytes as f64 / (1u64 << 20) as f64),
                                    i8tc_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                                    ratio = format_args!("{:.2}x", slot_bytes as f64 / transfer_bytes.max(1) as f64),
                                    "glm5: Wave 7F native-bytes PCIe H2D + on-GPU repack enabled"
                                );
                            }
                            let tracker = SlotTracker::new(cfg.n_experts, n_slots, TieredSlotPolicy::default());
                            let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                            n_tiered += 1;
                            MoeExperts::Tiered {
                                layer: Box::new(std::cell::RefCell::new(um)),
                                expert_blob_bytes: transfer_bytes,
                                gate_ty,
                                up_ty,
                                down_ty,
                            }
                        }
                    }
                } else {
                    let need_raw = (expert_slice_bytes(&g, &g_name, e_lo, e_hi)?
                        + expert_slice_bytes(&g, &u_name, e_lo, e_hi)?
                        + expert_slice_bytes(&g, &d_name, e_lo, e_hi)?
                        + 3 * cfg.n_experts * std::mem::size_of::<u64>()) as u64;
                    budget = budget.saturating_sub(need_raw);
                    n_res_raw += 1;
                    MoeExperts::ResidentRaw {
                        gate: load_experts(&g, &s, &g_name, e_lo, e_hi)?,
                        up: load_experts(&g, &s, &u_name, e_lo, e_hi)?,
                        down: load_experts(&g, &s, &d_name, e_lo, e_hi)?,
                    }
                };
                if let FfnW::Moe { experts: dst, .. } = &mut layers[il].ffn {
                    *dst = experts;
                }
            }
            drop(repack_tmp);
            if n_res_unified > 0 || n_tiered > 0 {
                tracing::info!(
                    rank = gi,
                    resident_unified = n_res_unified,
                    tiered = n_tiered,
                    raw_fallback = n_res_raw,
                    ms = format_args!("{:.1}", t0_exp.elapsed().as_secs_f64() * 1e3),
                    "glm5: UnifiedMoeLayer expert setup complete"
                );
            }
            let tiered_layers: Vec<bool> =
                layers.iter().map(|l| matches!(&l.ffn, FfnW::Moe { experts: MoeExperts::Tiered { .. }, .. })).collect();
            Ok((
                DevW {
                    s,
                    gk,
                    canon,
                    i8moe,
                    fp8,
                    fp8_weights,
                    fp8_scratch: std::cell::RefCell::new(fp8_scratch),
                    token_embd,
                    lm,
                    output_norm,
                    ones_gate,
                    hc_head_mix,
                    layers,
                    tiered_layers,
                    e_lo,
                    e_hi,
                },
                mla_pools,
                n_res_unified,
                n_tiered,
                n_res_raw,
            ))
        };

        type RankLoadOut = (DevW, Vec<MlaPool>, usize, usize, usize);
        let load_rank_ref = &load_rank;
        let rank_results: Vec<Result<RankLoadOut>> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..w).map(|gi| sc.spawn(move || load_rank_ref(gi))).collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(gi, h)| match h.join() {
                    Ok(res) => res,
                    Err(_) => bail!("glm5: rank {gi} load thread panicked"),
                })
                .collect()
        });

        let mut devs = Vec::with_capacity(w);
        let mut mla_pools = Vec::with_capacity(w);
        let mut total_res_unified = 0usize;
        let mut total_tiered = 0usize;
        let mut total_res_raw = 0usize;
        for res in rank_results {
            let (dev, pools, ru, ti, rr) = res?;
            total_res_unified += ru;
            total_tiered += ti;
            total_res_raw += rr;
            devs.push(dev);
            mla_pools.push(pools);
        }

        let (hybrid_enabled, hybrid, bus_tuner) = if total_tiered > 0 {
            let mut sum_res = 0.0f64;
            let mut cnt_res = 0usize;
            for d in &devs {
                let n_local = (d.e_hi - d.e_lo).max(1) as f64;
                for l in &d.layers {
                    if let FfnW::Moe { experts: MoeExperts::Tiered { layer, .. }, .. } = &l.ffn {
                        sum_res += layer.borrow().tracker.n_slots() as f64 / n_local;
                        cnt_res += 1;
                    }
                }
            }
            let avg_residency = if cnt_res > 0 { sum_res / cnt_res as f64 } else { 1.0 };
            let link_gbs = probe_link_once(devs[0].s.context(), &devs[0].s);
            let all_tiered_pinned = moe_hybrid_for_residency(avg_residency)
                && devs.iter().all(|d| {
                    d.layers.iter().all(|l| match &l.ffn {
                        FfnW::Moe { experts: MoeExperts::Tiered { layer, .. }, .. } => !layer.borrow().is_nvme(),
                        _ => true,
                    })
                });
            let gpu_only = !all_tiered_pinned;
            let (fr_mg, decay) = dynamic_eviction_params(0.0, link_gbs);
            tracing::info!(
                link_gbs = format_args!("{link_gbs:.2}"),
                avg_residency = format_args!("{avg_residency:.2}"),
                dyn_margin = fr_mg,
                dyn_decay = decay,
                hybrid_enabled = all_tiered_pinned,
                cpu_threads = if gpu_only { 0 } else { moe_cpu_threads() },
                "glm5: probed PCIe H2D link for tiered MoE BusShareTuner"
            );
            (
                all_tiered_pinned,
                HybridShareController::new(link_gbs, 1.0, gpu_only),
                BusShareTuner::new(all_tiered_pinned),
            )
        } else {
            (false, HybridShareController::default(), BusShareTuner::new(false))
        };

        let mut scs = Vec::with_capacity(w);
        let mut ar_ffn = Vec::with_capacity(w);
        for d in &devs {
            scs.push(Self::scratch(&d.s, &cfg, &d.layers, max_rows, score_cap, table_stride, hybrid_enabled)?);
            ar_ffn.push(alloc_f(&d.s, max_rows * n)?);
        }
        for d in &devs {
            d.s.synchronize()?;
        }
        let scratch_cap = cfg.top_k.min(16);
        let scratch_arenas: Vec<TieredScratchArena> =
            devs.iter().map(|d| TieredScratchArena::new(d.s.context(), scratch_cap)).collect();

        tracing::info!(
            "glm5: loaded on {w} GPU(s) in {:.1}s ({}L [{} KDA + {} DSA MLA], {} dense + {} MoE, {} experts top-{}+{}; \
             HC: mode={hc_mode:?} head={hc_head:?}; \
             MoE: {total_res_unified} resident-unified, {total_tiered} tiered, {total_res_raw} raw-fallback)",
            t0.elapsed().as_secs_f32(),
            cfg.n_layers,
            cfg.n_kda_layers(),
            cfg.n_mla_layers(),
            cfg.n_dense_layers(),
            cfg.n_moe_layers(),
            cfg.n_experts,
            cfg.top_k,
            cfg.n_shared,
        );

        let idx_freqs = if cfg.idx_dim > 0 && cfg.mla.qk_rope > 0 {
            rope_freqs(cfg.mla.qk_rope.min(cfg.idx_dim), cfg.rope_theta)
        } else {
            Vec::new()
        };
        let last_active_eids = vec![vec![Vec::new(); cfg.n_layers]; devs.len()];
        let last_overflow = vec![vec![false; cfg.n_layers]; devs.len()];
        Ok(Self {
            cfg,
            tp,
            devs,
            mla_pools,
            scs,
            ar_ffn,
            last_active_eids,
            last_overflow,
            hybrid,
            bus_tuner,
            scratch_arenas,
            alloc: BlockAllocator::new(n_kv_blocks),
            seqs: HashMap::new(),
            idx_freqs,
            max_rows,
            max_context,
            block_size,
            table_stride,
            score_cap,
            hc_mode,
            hc_head,
            prof: std::env::var_os("TLLM_GLM5_PROF").is_some(),
        })
    }

    fn scratch(
        s: &Arc<CudaStream>,
        c: &Glm5Config,
        layers: &[LayerW],
        r: usize,
        score_cap: usize,
        table_stride: usize,
        hybrid_enabled: bool,
    ) -> Result<Scratch> {
        let n = c.hidden;
        let hc = c.hc;
        let di = c.d_inner();
        let mla = &c.mla;
        let tk = c.top_k;
        let max_qa = layers
            .iter()
            .filter_map(|l| match &l.mixer {
                MixerW::Mla(m) => match &m.q {
                    QProj::Lora { a, .. } => Some(a.n_out),
                    QProj::Plain(_) => None,
                },
                _ => None,
            })
            .max()
            .unwrap_or(1);
        let max_kda_rank = layers
            .iter()
            .filter_map(|l| match &l.mixer {
                MixerW::Kda(k) => {
                    let rf = k.f_b.as_ref().map(|_| k.f_a.n_out).unwrap_or(0);
                    let rg = k.g_b.as_ref().map(|_| k.g_a.n_out).unwrap_or(0);
                    Some(rf.max(rg))
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
            .max(1);
        let max_n_ff = layers
            .iter()
            .filter_map(|l| match &l.ffn {
                FfnW::Moe { n_ff, .. } => Some(*n_ff),
                _ => None,
            })
            .max()
            .unwrap_or(1);
        let max_n_dense_or_sh = layers
            .iter()
            .map(|l| match &l.ffn {
                FfnW::Dense { gate, .. } => gate.n_out,
                FfnW::Moe { n_ff_shared, .. } => *n_ff_shared,
            })
            .max()
            .unwrap_or(1);
        let has_i8_moe = layers.iter().any(|l| {
            matches!(l.ffn, FfnW::Moe { experts: MoeExperts::ResidentUnified(_) | MoeExperts::Tiered { .. }, .. })
        });
        let has_tiered = layers.iter().any(|l| matches!(l.ffn, FfnW::Moe { experts: MoeExperts::Tiered { .. }, .. }));
        let cpu_x_bytes = if has_tiered && hybrid_enabled { r * n * 4 } else { 0 };
        let idx_h = c.idx_heads.max(1);
        let idx_d = c.idx_dim.max(1);
        let idx_tk = c.idx_top_k.max(1);
        let half = mla.qk_rope / 2;
        let max_tiles = r * tk / 64 + c.n_experts + 1;

        let act = |elems: usize| alloc_b(s, elems.div_ceil(32) * 40 + 64);
        let f = |elems: usize| alloc_f(s, elems);
        let u = |elems: usize| alloc_u(s, elems);

        Ok(Scratch {
            ids_in: u(r)?,
            x: f(r * n)?,
            res: [f(r * hc * n)?, f(r * hc * n)?],
            flat: f(r * hc * n)?,
            mixraw: f(r * 24)?,
            mix_a: f(r * 24)?,
            mix_f: [f(r * 24)?, f(r * 24)?],
            cur: f(r * n)?,
            curn: f(r * n)?,
            kq: f(r * di)?,
            kk: f(r * di)?,
            kv: f(r * di)?,
            kda_lora: f(r * max_kda_rank)?,
            kf: f(r * di)?,
            kg: f(r * di)?,
            beta: f(r * c.n_heads)?,
            conv_out: f(r * 3 * di)?,
            kdec: f(r * di)?,
            scan_out: f(r * di)?,
            seg_row0: u(r)?,
            seg_len: u(r)?,
            st_conv: alloc_u64(s, (c.n_kda_layers() * r).max(1))?,
            st_s: alloc_u64(s, (c.n_kda_layers() * r).max(1))?,
            qa: f(r * max_qa)?,
            q: f(r * mla.n_heads * mla.q_head())?,
            kva: f(r * mla.row())?,
            gate: f(r * mla.n_heads)?,
            qv: f(r * mla.n_heads * mla.row())?,
            ctx: f(r * mla.n_heads * mla.kv_lora)?,
            vbo: f(r * mla.n_heads * mla.v_dim)?,
            rope: f(r * mla.qk_rope)?,
            row_seg: u(r)?,
            row_pos: u(r)?,
            tables: u((r * table_stride.max(1)).max(1))?,
            idx_q: f(r * idx_h * idx_d)?,
            idx_k: f(r * idx_d)?,
            idx_k_ln: f(r * idx_d)?,
            idx_w: f(r * idx_h)?,
            idx_cos: f(r * half.max(1))?,
            idx_sin: f(r * half.max(1))?,
            idx_scores: f(r * score_cap.max(1))?,
            idx_sel: u(r * idx_tk)?,
            idx_cnt: u(r)?,
            mix_out: f(r * n)?,
            dense_g: f(r * max_n_dense_or_sh)?,
            dense_u: f(r * max_n_dense_or_sh)?,
            dense_m: f(r * max_n_dense_or_sh)?,
            logits_r: f(r * c.n_experts)?,
            ids: u(r * tk)?,
            wts: f(r * tk)?,
            mid: f(r * tk * max_n_ff)?,
            pair_out: f(r * tk * n)?,
            order: u(r * tk)?,
            tiles: u(3 * max_tiles)?,
            ntiles: u(1)?,
            i8_tiles: if has_i8_moe { Some(u((c.n_experts + (r * tk).div_ceil(16) + 1) * 4)?) } else { None },
            i8_up: if has_i8_moe { Some(f(r * tk * max_n_ff)?) } else { None },
            route_ov: RouteOverlap::new(s, r, tk, c.n_experts, cpu_x_bytes)?,
            a_xn: act(r * n)?,
            a_di: act(r * di.max(mla.n_heads * mla.v_dim))?,
            a_kda_lora: act(r * max_kda_rank)?,
            a_qa: act(r * max_qa)?,
            a_mid: act(r * tk * max_n_ff)?,
            a_dense: act(r * max_n_dense_or_sh)?,
            head: f(r * n)?,
            headn: f(r * n)?,
            logits: f(r * c.vocab)?,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Execution Context
// ---------------------------------------------------------------------------------------------

struct Ctx<'a> {
    c: &'a Glm5Config,
    d: &'a DevW,
    k: &'a Kernels,
    start: usize,
    rows: usize,
    table_stride: usize,
    score_cap: usize,
}

impl Ctx<'_> {
    #[inline]
    fn s(&self) -> &Arc<CudaStream> {
        &self.d.s
    }

    #[inline]
    fn pre(&self, a: &mut CudaSlice<u8>, x: &CudaSlice<f32>, n: usize, rows: usize) -> Result<bool> {
        if rows == 1 && n.is_multiple_of(32) {
            self.k.quantize_act_q8(a, x, (n / 32) as u32)?;
            return Ok(true);
        }
        Ok(false)
    }

    #[inline]
    fn mm(
        &self,
        w: &QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        act: &CudaSlice<u8>,
        ok: bool,
        rows: usize,
    ) -> Result<()> {
        if w.ty == GgmlType::FP8E4M3 {
            if let Some(fp8k) = &self.d.fp8 {
                let key = w.bytes.device_ptr(self.s()).0;
                if let Some(q) = self.d.fp8_weights.get(&key) {
                    let mut sc_guard = self.d.fp8_scratch.borrow_mut();
                    if let Some((act_fp8, act_scale)) = sc_guard.as_mut() {
                        if fp8k.try_matmul_f32(self.s(), y, x, q, None, act_fp8, act_scale, rows, w.n_in, w.n_out)? {
                            if w.out_scale != 1.0 {
                                self.k.scale(y, w.out_scale, (rows * w.n_out) as u32)?;
                            }
                            return Ok(());
                        }
                    }
                }
            }
        }
        let a = if ok && w.n_in.is_multiple_of(32) { Some(act) } else { None };
        if let Some(c) = &self.d.canon {
            if c.try_matmul(self.k, w, y, x, a, rows as u32)? {
                return Ok(());
            }
        }
        w.matmul(self.k, y, x, a, rows as u32)
    }

    fn rms_nw(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, dim: usize, rows: usize) -> Result<()> {
        let (dim32, eps) = (dim as u32, self.c.eps);
        let mut lb = self.s().launch_builder(&self.d.gk.rms_nw);
        lb.arg(out).arg(x).arg(&dim32).arg(&eps);
        // SAFETY: `rows` rows of `dim` floats in both buffers; one block per row.
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    fn hc_pre(
        &self,
        out: &mut CudaSlice<f32>,
        res: &CudaSlice<f32>,
        mix: Option<&CudaSlice<f32>>,
        rows: usize,
        row0: usize,
    ) -> Result<()> {
        let n = self.c.hidden as u32;
        let row0 = row0 as u32;
        let null = 0u64;
        let mut lb = self.s().launch_builder(&self.d.gk.hc_pre);
        lb.arg(out).arg(res);
        match mix {
            Some(m) => lb.arg(m),
            None => lb.arg(&null),
        };
        lb.arg(&n).arg(&row0);
        // SAFETY: `res` / `mix` hold rows `row0 .. row0 + rows`.
        unsafe { lb.launch(cfg1((n.div_ceil(256), rows as u32), 256)) }?;
        Ok(())
    }

    fn hc_mix(
        &self,
        flat: &mut CudaSlice<f32>,
        mixraw: &mut CudaSlice<f32>,
        mix: &mut CudaSlice<f32>,
        hc: &HcDev,
        res: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        let hc_dim = self.c.hc * self.c.hidden;
        self.rms_nw(flat, res, hc_dim, rows)?;
        hc.fn_w.matmul(self.k, mixraw, flat, None, rows as u32)?;
        let (r, it, eps) = (rows as u32, self.c.sinkhorn as u32, self.c.hc_eps);
        let mut lb = self.s().launch_builder(&self.d.gk.hc_split);
        lb.arg(mix).arg(&*mixraw).arg(&hc.hcw).arg(&r).arg(&it).arg(&eps);
        // SAFETY: one thread per row; buffers hold `rows * 24` floats.
        unsafe { lb.launch(cfg1((r.div_ceil(64), 1), 64)) }?;
        Ok(())
    }

    fn hc_post(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        mix: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        let n = self.c.hidden as u32;
        let mut lb = self.s().launch_builder(&self.d.gk.hc_post);
        lb.arg(out).arg(x).arg(residual).arg(mix).arg(&n);
        // SAFETY: `out` / `residual` hold `rows * 4 * n`, `x` `rows * n`, `mix` `rows * 24` floats.
        unsafe { lb.launch(cfg1((n.div_ceil(256), rows as u32), 256)) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        x: &mut CudaSlice<f32>,
        cos: &CudaSlice<f32>,
        sin: &CudaSlice<f32>,
        stride: usize,
        off: usize,
        nvec: usize,
        rope_dim: usize,
        rows: usize,
    ) -> Result<()> {
        let half = (rope_dim / 2) as u32;
        let total = (rows * nvec) as u32 * half;
        if total == 0 {
            return Ok(());
        }
        let (stride, off, nvec) = (stride as u32, off as u32, nvec as u32);
        let mut lb = self.s().launch_builder(&self.d.gk.rope);
        lb.arg(x).arg(cos).arg(sin).arg(&stride).arg(&off).arg(&nvec).arg(&half).arg(&total);
        // SAFETY: one thread per rotated pair; `x` holds `rows * nvec` strided vectors, tables `rows * half`.
        unsafe { lb.launch(cfg1((total.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    fn swiglu(
        &self,
        out: &mut CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        n: usize,
        limit: f32,
    ) -> Result<()> {
        let n32 = n as u32;
        let mut lb = self.s().launch_builder(&self.d.gk.swiglu);
        lb.arg(out).arg(gate).arg(up).arg(&n32).arg(&limit);
        // SAFETY: buffers hold `n` floats.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    fn swiglu_inplace(&self, out_gate: &mut CudaSlice<f32>, up: &CudaSlice<f32>, n: usize, limit: f32) -> Result<()> {
        let g_ptr = out_gate.device_ptr(self.s()).0;
        let n32 = n as u32;
        let mut lb = self.s().launch_builder(&self.d.gk.swiglu);
        lb.arg(out_gate).arg(&g_ptr).arg(up).arg(&n32).arg(&limit);
        // SAFETY: `ling_swiglu_f32` is strictly elementwise, so aliasing `out` and `gate` is race-free.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    fn run_kda(
        &self,
        sc: &mut Scratch,
        w: &KdaW,
        ki: usize,
        nseg: usize,
        nseg_stride: usize,
        ok_xn: bool,
    ) -> Result<()> {
        let c = self.c;
        let rows = self.rows;
        let di = c.d_inner();
        self.mm(&w.q, &mut sc.kq, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        self.mm(&w.k, &mut sc.kk, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        self.mm(&w.v, &mut sc.kv, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        if let Some(fb) = &w.f_b {
            self.mm(&w.f_a, &mut sc.kda_lora, &sc.curn, &sc.a_xn, ok_xn, rows)?;
            let ok_f = self.pre(&mut sc.a_kda_lora, &sc.kda_lora, w.f_a.n_out, rows)?;
            self.mm(fb, &mut sc.kf, &sc.kda_lora, &sc.a_kda_lora, ok_f, rows)?;
        } else {
            self.mm(&w.f_a, &mut sc.kf, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        }
        if let Some(gb) = &w.g_b {
            self.mm(&w.g_a, &mut sc.kda_lora, &sc.curn, &sc.a_xn, ok_xn, rows)?;
            let ok_g = self.pre(&mut sc.a_kda_lora, &sc.kda_lora, w.g_a.n_out, rows)?;
            self.mm(gb, &mut sc.kg, &sc.kda_lora, &sc.a_kda_lora, ok_g, rows)?;
        } else {
            self.mm(&w.g_a, &mut sc.kg, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        }
        self.mm(&w.beta, &mut sc.beta, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        let (div, dc, nh) = (di as u32, c.d_conv as u32, c.n_heads as u32);
        let st_conv = sc.st_conv.slice(ki * nseg_stride..ki * nseg_stride + nseg);
        let st_s = sc.st_s.slice(ki * nseg_stride..ki * nseg_stride + nseg);
        {
            let mut lb = self.s().launch_builder(&self.d.gk.kda_conv);
            lb.arg(&mut sc.conv_out).arg(&sc.kq).arg(&sc.kk).arg(&sc.kv).arg(&div).arg(&w.conv).arg(&st_conv);
            lb.arg(&sc.seg_row0).arg(&sc.seg_len).arg(&div).arg(&dc);
            // SAFETY: buffers sized for `rows`; one state pointer per segment.
            unsafe { lb.launch(cfg1(((3 * div).div_ceil(128), nseg as u32), 128)) }?;
        }
        {
            let mut lb = self.s().launch_builder(&self.d.gk.kda_prep);
            lb.arg(&mut sc.conv_out).arg(&mut sc.kdec).arg(&sc.kf).arg(&w.a).arg(&w.dt_b).arg(&div).arg(&div);
            lb.arg(&c.lower_bound).arg(&c.eps);
            // SAFETY: one block per (head, row).
            unsafe { lb.launch(cfg1((nh, rows as u32), 128)) }?;
        }
        {
            let mut lb = self.s().launch_builder(&self.d.gk.kda_scan);
            lb.arg(&mut sc.scan_out).arg(&sc.conv_out).arg(&sc.kdec).arg(&sc.beta).arg(&st_s);
            lb.arg(&sc.seg_row0).arg(&sc.seg_len).arg(&nh);
            // SAFETY: 4 warps x 8 value rows per block.
            unsafe { lb.launch(cfg1((nh * 4, nseg as u32), 128)) }?;
        }
        {
            let mut lb = self.s().launch_builder(&self.d.gk.kda_post);
            lb.arg(&mut sc.scan_out).arg(&sc.kg).arg(&w.o_norm).arg(&div).arg(&div).arg(&c.eps);
            // SAFETY: one block per (head, row).
            unsafe { lb.launch(cfg1((nh, rows as u32), 128)) }?;
        }
        let ok_di = self.pre(&mut sc.a_di, &sc.scan_out, di, rows)?;
        self.mm(&w.out, &mut sc.mix_out, &sc.scan_out, &sc.a_di, ok_di, rows)
    }

    fn run_mla(
        &self,
        sc: &mut Scratch,
        w: &MlaW,
        pool: &mut MlaPool,
        idx_cache: &mut CudaSlice<f32>,
        ok_xn: bool,
    ) -> Result<()> {
        let c = self.c;
        let rows = self.rows;
        let m = &c.mla;
        let ok_qa = match &w.q {
            QProj::Plain(wq) => {
                self.mm(wq, &mut sc.q, &sc.curn, &sc.a_xn, ok_xn, rows)?;
                false
            }
            QProj::Lora { a, norm, b } => {
                self.mm(a, &mut sc.qa, &sc.curn, &sc.a_xn, ok_xn, rows)?;
                self.k.rms_norm_inplace(&mut sc.qa, norm, c.eps, rows as u32, c.q_lora as u32)?;
                let ok_qa = self.pre(&mut sc.a_qa, &sc.qa, c.q_lora, rows)?;
                self.mm(b, &mut sc.q, &sc.qa, &sc.a_qa, ok_qa, rows)?;
                ok_qa
            }
        };
        self.mm(&w.kv_a, &mut sc.kva, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        let gate_ref = if let Some(gw) = &w.gate {
            self.mm(gw, &mut sc.gate, &sc.curn, &sc.a_xn, ok_xn, rows)?;
            &sc.gate
        } else {
            &self.d.ones_gate
        };

        // Lightning Indexer (`indexer.attn_q_b`, `indexer.attn_k`, `indexer.proj`) using `dsv4_idx_score_f32`
        // + `dsv4_topk_f32` when weights are present.
        if let Some(ix) = &w.indexer {
            let id = c.idx_dim;
            let ih = c.idx_heads;
            let rd = m.qk_rope.min(id);
            let (q_in, q_act, q_ok) = match &w.q {
                QProj::Lora { .. } => (&sc.qa, &sc.a_qa, ok_qa),
                QProj::Plain(_) => (&sc.curn, &sc.a_xn, ok_xn),
            };
            self.mm(&ix.q_b, &mut sc.idx_q, q_in, q_act, q_ok, rows)?;
            self.mm(&ix.k, &mut sc.idx_k, &sc.curn, &sc.a_xn, ok_xn, rows)?;
            self.mm(&ix.proj, &mut sc.idx_w, &sc.curn, &sc.a_xn, ok_xn, rows)?;
            if let Some(kn) = &ix.k_norm {
                if ix.k_norm_bias.is_some() {
                    self.k.layer_norm(
                        &mut sc.idx_k_ln,
                        &sc.idx_k,
                        kn,
                        ix.k_norm_bias.as_ref(),
                        c.eps,
                        rows as u32,
                        id as u32,
                    )?;
                    std::mem::swap(&mut sc.idx_k, &mut sc.idx_k_ln);
                } else {
                    self.k.rms_norm_inplace(&mut sc.idx_k, kn, c.eps, rows as u32, id as u32)?;
                }
            }
            if rd > 0 {
                self.rope(&mut sc.idx_q, &sc.idx_cos, &sc.idx_sin, id, id - rd, ih, rd, rows)?;
                self.rope(&mut sc.idx_k, &sc.idx_cos, &sc.idx_sin, id, id - rd, 1, rd, rows)?;
            }
            {
                let (kvw, off, width, start) = (id as u32, 0u32, id as u32, self.start as u32);
                let mut lb = self.s().launch_builder(&self.d.gk.cache_store);
                lb.arg(&mut *idx_cache).arg(&sc.idx_k).arg(&kvw).arg(&off).arg(&width).arg(&start);
                // SAFETY: `idx_cache` holds `>= start + rows` rows of `idx_dim` floats.
                unsafe { lb.launch(cfg1((width.div_ceil(256), rows as u32), 256)) }?;
            }
            if c.idx_top_k > 0 {
                let max_vis = self.start + rows;
                let wscale = 1.0 / ((id * ih) as f32).sqrt();
                // NOTE: `c.idx_kpool` / `c.idx_kpool_select_tail` pooled-tail indexing requires kernel support;
                // `dsv4_idx_score_f32` currently scores unpooled slots (`ratio32 = 1`).
                let (scs, kvw, oik, ratio32) = (self.score_cap as u32, id as u32, 0u32, 1u32);
                let (ih32, id32, start) = (ih as u32, id as u32, self.start as u32);
                {
                    let mut lb = self.s().launch_builder(&self.d.gk.idx_score);
                    lb.arg(&mut sc.idx_scores).arg(&sc.idx_q).arg(&sc.idx_w).arg(&*idx_cache);
                    lb.arg(&scs).arg(&kvw).arg(&oik).arg(&ratio32).arg(&ih32).arg(&id32).arg(&start).arg(&wscale);
                    let block = 32 * ih32.div_ceil(32);
                    // SAFETY: `idx_scores` holds `rows * score_cap`; `max_vis <= score_cap`.
                    unsafe {
                        lb.launch(LaunchConfig {
                            grid_dim: ((max_vis as u32).div_ceil(8).max(1), rows as u32, 1),
                            block_dim: (block, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }?;
                }
                let tk32 = c.idx_top_k as u32;
                let mut lb = self.s().launch_builder(&self.d.gk.topk);
                lb.arg(&mut sc.idx_sel).arg(&mut sc.idx_cnt).arg(&sc.idx_scores).arg(&scs).arg(&tk32);
                lb.arg(&start).arg(&ratio32).arg(&tk32);
                // SAFETY: one block per row; `idx_sel` holds `rows * idx_top_k` indices.
                unsafe { lb.launch(cfg1((rows as u32, 1), 1024)) }?;
            }
        }

        // NOTE: Shared `mla_attn_f32` / `mla_attn2_f32` attends over the paged latent KV pool densely;
        // sparse gather using `idx_sel`/`idx_cnt` requires a dedicated `mla_attn_sparse_f32` kernel.
        let step = MlaStep {
            rows,
            rope: &sc.rope,
            row_seg: &sc.row_seg,
            row_pos: &sc.row_pos,
            tables: &sc.tables,
            table_stride: self.table_stride,
        };
        self.d.gk.mla.store(self.s(), m, pool, &step, &sc.kva, m.row(), w.proj.kv_norm(), c.eps)?;
        let scale = 1.0 / (m.q_head() as f32).sqrt();
        match &w.proj {
            MlaWeights::Bf16(proj) => {
                self.d.gk.mla.attend_bf16(self.s(), m, pool, &step, proj, &sc.q, &mut sc.qv, &mut sc.ctx, scale)?;
                self.d.gk.mla.expand_v_bf16(self.s(), m, rows, proj, &sc.ctx, gate_ref, &mut sc.vbo)?;
            }
            MlaWeights::F32(proj) => {
                self.d.gk.mla.attend(self.s(), m, pool, &step, proj, &sc.q, &mut sc.qv, &mut sc.ctx, scale)?;
                self.d.gk.mla.expand_v(self.s(), m, rows, proj, &sc.ctx, gate_ref, &mut sc.vbo)?;
            }
        }
        let di = m.n_heads * m.v_dim;
        let ok_di = self.pre(&mut sc.a_di, &sc.vbo, di, rows)?;
        self.mm(&w.out, &mut sc.mix_out, &sc.vbo, &sc.a_di, ok_di, rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mla_batch(
        &self,
        sc: &mut Scratch,
        w: &MlaW,
        pool: &mut MlaPool,
        sts: &mut [(SeqId, SeqState)],
        gi: usize,
        mla_i: usize,
        starts: &[usize],
        ok_xn: bool,
    ) -> Result<()> {
        let c = self.c;
        let rows = self.rows;
        let m = &c.mla;
        match &w.q {
            QProj::Plain(wq) => {
                self.mm(wq, &mut sc.q, &sc.curn, &sc.a_xn, ok_xn, rows)?;
            }
            QProj::Lora { a, norm, b } => {
                self.mm(a, &mut sc.qa, &sc.curn, &sc.a_xn, ok_xn, rows)?;
                self.k.rms_norm_inplace(&mut sc.qa, norm, c.eps, rows as u32, c.q_lora as u32)?;
                let ok_qa = self.pre(&mut sc.a_qa, &sc.qa, c.q_lora, rows)?;
                self.mm(b, &mut sc.q, &sc.qa, &sc.a_qa, ok_qa, rows)?;
            }
        }
        self.mm(&w.kv_a, &mut sc.kva, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        let gate_ref = if let Some(gw) = &w.gate {
            self.mm(gw, &mut sc.gate, &sc.curn, &sc.a_xn, ok_xn, rows)?;
            &sc.gate
        } else {
            &self.d.ones_gate
        };

        // Keep each sequence's indexer K cache coherent across batched decode steps; dense
        // `mla_attn_nope_f32` / `mla_attn2_nope_f32` does not consume `idx_sel`/`idx_cnt`.
        if let Some(ix) = &w.indexer {
            let id = c.idx_dim;
            let rd = m.qk_rope.min(id);
            self.mm(&ix.k, &mut sc.idx_k, &sc.curn, &sc.a_xn, ok_xn, rows)?;
            if let Some(kn) = &ix.k_norm {
                if ix.k_norm_bias.is_some() {
                    self.k.layer_norm(
                        &mut sc.idx_k_ln,
                        &sc.idx_k,
                        kn,
                        ix.k_norm_bias.as_ref(),
                        c.eps,
                        rows as u32,
                        id as u32,
                    )?;
                    std::mem::swap(&mut sc.idx_k, &mut sc.idx_k_ln);
                } else {
                    self.k.rms_norm_inplace(&mut sc.idx_k, kn, c.eps, rows as u32, id as u32)?;
                }
            }
            if rd > 0 {
                self.rope(&mut sc.idx_k, &sc.idx_cos, &sc.idx_sin, id, id - rd, 1, rd, rows)?;
            }
            let (kvw, off, width) = (id as u32, 0u32, id as u32);
            let idx_k_base = sc.idx_k.device_ptr(self.s()).0;
            for (r, &start_r) in starts.iter().enumerate() {
                let src_ptr = idx_k_base + (r * id * std::mem::size_of::<f32>()) as u64;
                let start32 = start_r as u32;
                let mut lb = self.s().launch_builder(&self.d.gk.cache_store);
                lb.arg(&mut sts[r].1.idx_k[gi][mla_i]).arg(&src_ptr).arg(&kvw).arg(&off).arg(&width).arg(&start32);
                // SAFETY: each sequence's `idx_k` holds `>= start_r + 1` rows of `idx_dim` floats.
                unsafe { lb.launch(cfg1((width.div_ceil(256), 1), 256)) }?;
            }
        }

        let step = MlaStep {
            rows,
            rope: &sc.rope,
            row_seg: &sc.row_seg,
            row_pos: &sc.row_pos,
            tables: &sc.tables,
            table_stride: self.table_stride,
        };
        self.d.gk.mla.store(self.s(), m, pool, &step, &sc.kva, m.row(), w.proj.kv_norm(), c.eps)?;
        let scale = 1.0 / (m.q_head() as f32).sqrt();
        match &w.proj {
            MlaWeights::Bf16(proj) => {
                self.d.gk.mla.attend_bf16(self.s(), m, pool, &step, proj, &sc.q, &mut sc.qv, &mut sc.ctx, scale)?;
                self.d.gk.mla.expand_v_bf16(self.s(), m, rows, proj, &sc.ctx, gate_ref, &mut sc.vbo)?;
            }
            MlaWeights::F32(proj) => {
                self.d.gk.mla.attend(self.s(), m, pool, &step, proj, &sc.q, &mut sc.qv, &mut sc.ctx, scale)?;
                self.d.gk.mla.expand_v(self.s(), m, rows, proj, &sc.ctx, gate_ref, &mut sc.vbo)?;
            }
        }
        let di = m.n_heads * m.v_dim;
        let ok_di = self.pre(&mut sc.a_di, &sc.vbo, di, rows)?;
        self.mm(&w.out, &mut sc.mix_out, &sc.vbo, &sc.a_di, ok_di, rows)
    }

    fn q8_experts(&self, n_ff: usize, gate: &Experts, up: &Experts, down: &Experts) -> bool {
        self.c.hidden.is_multiple_of(256)
            && n_ff.is_multiple_of(256)
            && [gate.ty, up.ty, down.ty]
                .iter()
                .all(|t| matches!(t, GgmlType::IQ2XXS | GgmlType::IQ3XXS | GgmlType::IQ2S | GgmlType::IQ3S))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_unified_resident_moe(
        &self,
        sc: &mut Scratch,
        n_ff: usize,
        um: &UnifiedMoeLayer,
        out: &mut CudaSlice<f32>,
        limit: f32,
        a_xn_ready: bool,
        out_seeded: bool,
    ) -> Result<()> {
        let c = self.c;
        let rows = self.rows;
        let i8m = self.d.i8moe.as_ref().context("glm5 resident unified MoE requires I8MoeKernels")?;
        let i8_tiles = sc.i8_tiles.as_mut().context("glm5 resident unified MoE missing i8_tiles scratch")?;
        let i8_up = sc.i8_up.as_mut().context("glm5 resident unified MoE missing i8_up scratch")?;
        let gate = um.gate.as_ref().context("glm5 unified MoE missing gate matrix")?;
        let n_pairs = rows * c.top_k;
        if !a_xn_ready {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
        }
        let max_tiles = if rows == 1 {
            0
        } else {
            i8m.sort_pairs(self.s(), &mut sc.order, i8_tiles, &mut sc.ntiles, &sc.ids, c.n_experts, n_pairs)?
        };
        let ep_world = c.n_experts.div_ceil((self.d.e_hi - self.d.e_lo).max(1)).max(1);
        gate.launch_with_world(
            i8m,
            self.s(),
            rows,
            &mut sc.mid,
            &sc.a_xn,
            &sc.ids,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            None,
            c.top_k,
            max_tiles,
            false,
            false,
            ep_world,
        )?;
        um.up.launch_with_world(
            i8m,
            self.s(),
            rows,
            i8_up,
            &sc.a_xn,
            &sc.ids,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            None,
            c.top_k,
            max_tiles,
            false,
            false,
            ep_world,
        )?;
        self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * n_ff, limit)?;
        self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * n_ff / 32) as u32)?;
        if !out_seeded {
            self.s().memset_zeros(&mut out.slice_mut(0..rows * c.hidden))?;
        }
        um.down.launch_with_world(
            i8m,
            self.s(),
            rows,
            out,
            &sc.a_mid,
            &sc.ids,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            Some(&sc.wts),
            c.top_k,
            max_tiles,
            true,
            true,
            ep_world,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_shared_into(
        &self,
        sc: &mut Scratch,
        sh: &SharedW,
        out: &mut CudaSlice<f32>,
        n_ff_shared: usize,
        sh_lim: f32,
        ok_xn: bool,
    ) -> Result<()> {
        let rows = self.rows;
        self.mm(&sh.gate, &mut sc.dense_g, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        self.mm(&sh.up, &mut sc.dense_u, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        self.swiglu(&mut sc.dense_m, &sc.dense_g, &sc.dense_u, rows * n_ff_shared, sh_lim)?;
        let ok_sm = self.pre(&mut sc.a_dense, &sc.dense_m, n_ff_shared, rows)?;
        self.mm(&sh.down, out, &sc.dense_m, &sc.a_dense, ok_sm, rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_tiered_wave_subset(
        &self,
        sc: &mut Scratch,
        n_ff: usize,
        um_ref: &UnifiedMoeLayer,
        out: &mut CudaSlice<f32>,
        limit: f32,
        wave_eids: &[usize],
        pin_slot: usize,
        fast_unfiltered: bool,
        wts_loaded: &mut bool,
    ) -> Result<()> {
        let c = self.c;
        let rows = self.rows;
        let i8m = self.d.i8moe.as_ref().context("glm5 tiered MoE requires I8MoeKernels")?;
        let n_pairs = rows * c.top_k;
        let (e_lo, e_hi) = (self.d.e_lo, self.d.e_hi);
        let i8_tiles = sc.i8_tiles.as_mut().context("glm5 tiered MoE missing i8_tiles scratch")?;
        let i8_up = sc.i8_up.as_mut().context("glm5 tiered MoE missing i8_up scratch")?;
        let gate = um_ref.gate.as_ref().context("glm5 tiered MoE missing gate matrix")?;
        if rows == 1 {
            if fast_unfiltered {
                let ep_world = c.n_experts.div_ceil((e_hi - e_lo).max(1)).max(1);
                gate.launch_with_world(
                    i8m,
                    self.s(),
                    1,
                    &mut sc.mid,
                    &sc.a_xn,
                    &sc.ids,
                    i8_tiles,
                    &sc.ntiles,
                    &sc.order,
                    None,
                    c.top_k,
                    0,
                    false,
                    false,
                    ep_world,
                )?;
                um_ref.up.launch_with_world(
                    i8m,
                    self.s(),
                    1,
                    i8_up,
                    &sc.a_xn,
                    &sc.ids,
                    i8_tiles,
                    &sc.ntiles,
                    &sc.order,
                    None,
                    c.top_k,
                    0,
                    false,
                    false,
                    ep_world,
                )?;
                self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * n_ff, limit)?;
                self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * n_ff / 32) as u32)?;
                um_ref.down.launch_with_world(
                    i8m,
                    self.s(),
                    1,
                    out,
                    &sc.a_mid,
                    &sc.ids,
                    i8_tiles,
                    &sc.ntiles,
                    &sc.order,
                    Some(&sc.wts),
                    c.top_k,
                    0,
                    true,
                    true,
                    ep_world,
                )?;
                return Ok(());
            }
            if !*wts_loaded {
                sc.route_ov.wts_host_tmp = self.s().clone_dtoh(&sc.wts.slice(0..n_pairs))?;
                *wts_loaded = true;
            }
            let gen = sc.route_ov.next_gen();
            for &e in wave_eids {
                if e < sc.route_ov.wave_seen.len() {
                    sc.route_ov.wave_seen[e] = gen;
                }
            }
            sc.route_ov.wave_ids_host.clear();
            sc.route_ov.wave_wts_host.clear();
            for (p, &eid) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                let e = eid as usize;
                if (e_lo..e_hi).contains(&e) && e < sc.route_ov.wave_seen.len() && sc.route_ov.wave_seen[e] == gen {
                    sc.route_ov.wave_ids_host.push(eid);
                    sc.route_ov.wave_wts_host.push(sc.route_ov.wts_host_tmp[p]);
                }
            }
            if sc.route_ov.wave_ids_host.is_empty() {
                return Ok(());
            }
            let wave_k = sc.route_ov.wave_ids_host.len();
            h2d_copy_async_slice(
                self.s(),
                &sc.route_ov.wave_ids_host,
                &mut sc.route_ov.wave_ids_pin[pin_slot],
                &mut sc.route_ov.wave_ids_dev,
            )?;
            h2d_copy_async_slice(
                self.s(),
                &sc.route_ov.wave_wts_host,
                &mut sc.route_ov.wave_wts_pin[pin_slot],
                &mut sc.route_ov.wave_wts_dev,
            )?;
            gate.launch(
                i8m,
                self.s(),
                1,
                &mut sc.mid,
                &sc.a_xn,
                &sc.route_ov.wave_ids_dev,
                i8_tiles,
                &sc.ntiles,
                &sc.order,
                None,
                wave_k,
                0,
                false,
                false,
            )?;
            um_ref.up.launch(
                i8m,
                self.s(),
                1,
                i8_up,
                &sc.a_xn,
                &sc.route_ov.wave_ids_dev,
                i8_tiles,
                &sc.ntiles,
                &sc.order,
                None,
                wave_k,
                0,
                false,
                false,
            )?;
            self.swiglu_inplace(&mut sc.mid, i8_up, wave_k * n_ff, limit)?;
            self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (wave_k * n_ff / 32) as u32)?;
            um_ref.down.launch(
                i8m,
                self.s(),
                1,
                out,
                &sc.a_mid,
                &sc.route_ov.wave_ids_dev,
                i8_tiles,
                &sc.ntiles,
                &sc.order,
                Some(&sc.route_ov.wave_wts_dev),
                wave_k,
                0,
                true,
                true,
            )?;
            return Ok(());
        }

        let gen = sc.route_ov.next_gen();
        for &e in wave_eids {
            if e < sc.route_ov.wave_seen.len() {
                sc.route_ov.wave_seen[e] = gen;
                sc.route_ov.wave_counts[e] = 0;
            }
        }
        sc.route_ov.wave_ids_host.clear();
        let mut max_pair = 0usize;
        let mut any_pair = false;
        for (p, &eid) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
            let e = eid as usize;
            if (e_lo..e_hi).contains(&e) && e < sc.route_ov.wave_seen.len() && sc.route_ov.wave_seen[e] == gen {
                sc.route_ov.wave_ids_host.push(eid);
                sc.route_ov.wave_counts[e] += 1;
                max_pair = p;
                any_pair = true;
            } else {
                sc.route_ov.wave_ids_host.push(u32::MAX);
            }
        }
        let mut exact_tiles = 0usize;
        for &e in wave_eids {
            if e < sc.route_ov.wave_counts.len() {
                let cnt = sc.route_ov.wave_counts[e];
                if cnt > 0 {
                    exact_tiles += cnt.div_ceil(16);
                    sc.route_ov.wave_counts[e] = 0;
                }
            }
        }
        if !any_pair || exact_tiles == 0 {
            return Ok(());
        }
        let active_span = (max_pair + 1) * n_ff;
        h2d_copy_async_slice(
            self.s(),
            &sc.route_ov.wave_ids_host,
            &mut sc.route_ov.wave_ids_pin[pin_slot],
            &mut sc.route_ov.wave_ids_dev,
        )?;
        let _ = i8m.sort_pairs(
            self.s(),
            &mut sc.order,
            i8_tiles,
            &mut sc.ntiles,
            &sc.route_ov.wave_ids_dev,
            c.n_experts,
            n_pairs,
        )?;
        gate.launch(
            i8m,
            self.s(),
            rows,
            &mut sc.mid,
            &sc.a_xn,
            &sc.route_ov.wave_ids_dev,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            None,
            c.top_k,
            exact_tiles,
            false,
            false,
        )?;
        um_ref.up.launch(
            i8m,
            self.s(),
            rows,
            i8_up,
            &sc.a_xn,
            &sc.route_ov.wave_ids_dev,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            None,
            c.top_k,
            exact_tiles,
            false,
            false,
        )?;
        self.swiglu_inplace(&mut sc.mid, i8_up, active_span, limit)?;
        self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (active_span / 32) as u32)?;
        um_ref.down.launch(
            i8m,
            self.s(),
            rows,
            out,
            &sc.a_mid,
            &sc.route_ov.wave_ids_dev,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            Some(&sc.wts),
            c.top_k,
            exact_tiles,
            true,
            true,
        )?;
        Ok(())
    }

    /// Phase A of tiered MoE for GLM-5 (per rank, NO host sync): router + async D2H of `ids/wts`
    /// (for `gating_func == 4`) or `logits_r` (for `gating_func != 4`) + quantize `a_xn` + shared expert.
    #[allow(clippy::too_many_arguments)]
    fn launch_tiered_moe_phase_a(
        &self,
        sc: &mut Scratch,
        ffn: &FfnW,
        il: usize,
        out: &mut CudaSlice<f32>,
        rank0: bool,
        ok_xn: bool,
    ) -> Result<(bool, bool, bool)> {
        let c = self.c;
        let rows = self.rows;
        let FfnW::Moe { router, bias, shared, n_ff_shared, .. } = ffn else {
            bail!("glm5: launch_tiered_moe_phase_a called on dense layer {il}");
        };
        let (tk, ne) = (c.top_k as u32, c.n_experts as u32);
        let sh_opt = if rank0 { shared.as_ref() } else { None };
        let sh_lim = c.clamp_shared.get(il).copied().unwrap_or(0.0);
        let n_pairs = rows * c.top_k;
        router.matmul(self.k, &mut sc.logits_r, &sc.curn, None, rows as u32)?;

        let mut a_xn_ready = ok_xn;
        let (overlapped, want_wts_async) = if c.gating_func == 4 {
            let (norm, e_lo, e_hi) = (c.norm_weights as u32, self.d.e_lo as u32, self.d.e_hi as u32);
            let mut lb = self.s().launch_builder(&self.d.gk.route_sqrt_sp);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(bias).arg(&ne).arg(&tk).arg(&norm);
            lb.arg(&c.weights_scale).arg(&e_lo).arg(&e_hi);
            // SAFETY: one warp per row; `ids` / `wts` hold `rows * top_k`.
            unsafe { lb.launch(cfg1((rows as u32, 1), 32)) }?;
            let want_wts = sc.route_ov.wts_pin.is_available();
            let ov = if sc.route_ov.can_overlap() {
                let route_ev = sc.route_ov.route_done_ev.as_ref().unwrap();
                let d2h_ev = sc.route_ov.d2h_done_ev.as_ref().unwrap();
                route_ev.record(self.s())?;
                sc.route_ov.d2h_stream.wait(route_ev)?;
                sc.route_ov.d2h_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.ids, 0, n_pairs, 0)?;
                if want_wts {
                    sc.route_ov.wts_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.wts, 0, n_pairs, 0)?;
                }
                d2h_ev.record(&sc.route_ov.d2h_stream)?;
                true
            } else {
                false
            };
            (ov, want_wts && ov)
        } else {
            let n_lg = rows * c.n_experts;
            let ov = if sc.route_ov.can_overlap() {
                let route_ev = sc.route_ov.route_done_ev.as_ref().unwrap();
                let d2h_ev = sc.route_ov.d2h_done_ev.as_ref().unwrap();
                route_ev.record(self.s())?;
                sc.route_ov.d2h_stream.wait(route_ev)?;
                sc.route_ov.d2h_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.logits_r, 0, n_lg, 0)?;
                d2h_ev.record(&sc.route_ov.d2h_stream)?;
                true
            } else {
                false
            };
            (ov, false)
        };

        if !a_xn_ready && c.hidden.is_multiple_of(32) {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
            a_xn_ready = true;
        }
        if let Some(sh) = sh_opt {
            self.run_shared_into(sc, sh, out, *n_ff_shared, sh_lim, ok_xn)?;
        } else {
            self.s().memset_zeros(&mut out.slice_mut(0..rows * c.hidden))?;
        }
        Ok((overlapped, want_wts_async, a_xn_ready))
    }

    /// Single-rank fallback tiered MoE execution.
    #[allow(clippy::too_many_arguments)]
    fn run_unified_tiered_moe(
        &self,
        sc: &mut Scratch,
        n_ff: usize,
        unified: &std::cell::RefCell<UnifiedMoeLayer>,
        expert_blob_bytes: usize,
        _hybrid: &mut HybridShareController,
        out: &mut CudaSlice<f32>,
        limit: f32,
        a_xn_ready: bool,
        wts_loaded_init: bool,
        last_eids: &mut Vec<usize>,
        last_overflow: &mut bool,
    ) -> Result<()> {
        let c = self.c;
        let rows = self.rows;
        let n_pairs = rows * c.top_k;
        let (e_lo, e_hi) = (self.d.e_lo, self.d.e_hi);
        let mut active_eids = Vec::with_capacity(n_pairs);
        for &eid in &sc.route_ov.ids_host_tmp[..n_pairs] {
            let e = eid as usize;
            if (e_lo..e_hi).contains(&e) {
                active_eids.push(e);
            }
        }
        if active_eids.is_empty() {
            last_eids.clear();
            *last_overflow = false;
            return Ok(());
        }
        if !a_xn_ready {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
        }
        let mut wts_loaded = wts_loaded_init;
        let mut um = unified.borrow_mut();
        um.tracker.policy.gpu_only = true;
        let n_slots = um.tracker.n_slots();
        let ordered_unique = order_active_eids_for_fetch(
            &active_eids,
            last_eids,
            expert_blob_bytes,
            |e| um.tracker.resident_slot(e).is_some(),
            &mut sc.route_ov.wave_counts,
        );
        *last_overflow = ordered_unique.len() > n_slots;
        *last_eids =
            if *last_overflow { Vec::new() } else { cap_local_prefetch_eids(&ordered_unique, e_lo, e_hi, n_slots) };
        um.tracker.decay_step();
        let mut plan = um.tracker.plan_step(&ordered_unique);
        // Fence any prior lookahead prefetch before resident wave reads those slots.
        um.wait_loads(self.s())?;
        if !plan.load.is_empty() {
            let _ = um.stage_step_async(&plan.load, &[], None)?;
        }
        if !plan.active_resident.is_empty() {
            let res_eids: Vec<usize> = plan.active_resident.iter().map(|&(e, _)| e).collect();
            let fast = plan.load.is_empty() && plan.deferred_wave.is_empty();
            self.launch_tiered_wave_subset(sc, n_ff, &um, out, limit, &res_eids, 0, fast, &mut wts_loaded)?;
        }
        if !plan.load.is_empty() {
            um.wait_loads(self.s())?;
            um.set_staged_ptrs_active(true);
            let miss_eids: Vec<usize> = plan.load.iter().map(|&(e, _)| e).collect();
            self.launch_tiered_wave_subset(sc, n_ff, &um, out, limit, &miss_eids, 1, false, &mut wts_loaded)?;
            um.finish_miss_wave(self.s(), None, 0, false)?;
        }
        while !plan.deferred_wave.is_empty() {
            self.s().synchronize()?;
            let next = std::mem::take(&mut plan.deferred_wave);
            plan = um.stage_deferred_wave(self.s(), &next)?;
            let eids: Vec<usize> = plan.active_resident.iter().chain(&plan.load).map(|&(e, _)| e).collect();
            if eids.is_empty() {
                break;
            }
            self.launch_tiered_wave_subset(sc, n_ff, &um, out, limit, &eids, 0, false, &mut wts_loaded)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ffn(
        &self,
        sc: &mut Scratch,
        ffn: &FfnW,
        il: usize,
        out: &mut CudaSlice<f32>,
        rank0: bool,
        ok_xn: bool,
        hybrid: &mut HybridShareController,
        last_eids: &mut Vec<usize>,
        last_overflow: &mut bool,
    ) -> Result<()> {
        let c = self.c;
        let rows = self.rows;
        match ffn {
            FfnW::Dense { gate, up, down } => {
                if rank0 {
                    let n_ff = gate.n_out;
                    let limit = c.clamp_exp.get(il).copied().unwrap_or(0.0);
                    self.mm(gate, &mut sc.dense_g, &sc.curn, &sc.a_xn, ok_xn, rows)?;
                    self.mm(up, &mut sc.dense_u, &sc.curn, &sc.a_xn, ok_xn, rows)?;
                    self.swiglu(&mut sc.dense_m, &sc.dense_g, &sc.dense_u, rows * n_ff, limit)?;
                    let ok_m = self.pre(&mut sc.a_dense, &sc.dense_m, n_ff, rows)?;
                    self.mm(down, out, &sc.dense_m, &sc.a_dense, ok_m, rows)?;
                } else {
                    self.s().memset_zeros(&mut out.slice_mut(0..rows * c.hidden))?;
                }
                Ok(())
            }
            FfnW::Moe { router, bias, bias_host, experts, shared, n_ff, n_ff_shared } => {
                let (d, nff32, tk, ne) = (c.hidden as u32, *n_ff as u32, c.top_k as u32, c.n_experts as u32);
                let limit = c.clamp_exp.get(il).copied().unwrap_or(0.0);
                let sh_opt = if rank0 { shared.as_ref() } else { None };
                let sh_lim = c.clamp_shared.get(il).copied().unwrap_or(0.0);
                let is_unified = matches!(experts, MoeExperts::Tiered { .. } | MoeExperts::ResidentUnified(_));
                let n_pairs = rows * c.top_k;
                router.matmul(self.k, &mut sc.logits_r, &sc.curn, None, rows as u32)?;

                let mut wts_loaded = false;
                let mut a_xn_ready = ok_xn;
                let mut out_seeded = false;

                if c.gating_func == 4 {
                    let (norm, e_lo, e_hi) = (c.norm_weights as u32, self.d.e_lo as u32, self.d.e_hi as u32);
                    let mut lb = self.s().launch_builder(&self.d.gk.route_sqrt_sp);
                    lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(bias).arg(&ne).arg(&tk).arg(&norm);
                    lb.arg(&c.weights_scale).arg(&e_lo).arg(&e_hi);
                    // SAFETY: one warp per row; `ids` / `wts` hold `rows * top_k`.
                    unsafe { lb.launch(cfg1((rows as u32, 1), 32)) }?;

                    if matches!(experts, MoeExperts::Tiered { .. }) {
                        // LocalMaxxer (`hot.rs:1143-1240`) / Strata (`verify.cpp:5485-5640`) overlap:
                        // start async D2H of `ids` (+ `wts` at M=1) before running `quantize_act_q8` +
                        // shared expert directly into `out`.
                        let want_wts_async = rows == 1 && sc.route_ov.wts_pin.is_available();
                        let overlapped = if sc.route_ov.can_overlap() {
                            let route_ev = sc.route_ov.route_done_ev.as_ref().unwrap();
                            let d2h_ev = sc.route_ov.d2h_done_ev.as_ref().unwrap();
                            route_ev.record(self.s())?;
                            sc.route_ov.d2h_stream.wait(route_ev)?;
                            sc.route_ov.d2h_pin.copy_from_slice_async(
                                &sc.route_ov.d2h_stream,
                                &sc.ids,
                                0,
                                n_pairs,
                                0,
                            )?;
                            if want_wts_async {
                                sc.route_ov.wts_pin.copy_from_slice_async(
                                    &sc.route_ov.d2h_stream,
                                    &sc.wts,
                                    0,
                                    n_pairs,
                                    0,
                                )?;
                            }
                            d2h_ev.record(&sc.route_ov.d2h_stream)?;
                            true
                        } else {
                            false
                        };
                        if !a_xn_ready && c.hidden.is_multiple_of(32) {
                            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
                            a_xn_ready = true;
                        }
                        if let Some(sh) = sh_opt {
                            self.run_shared_into(sc, sh, out, *n_ff_shared, sh_lim, ok_xn)?;
                            out_seeded = true;
                        } else {
                            self.s().memset_zeros(&mut out.slice_mut(0..rows * c.hidden))?;
                            out_seeded = true;
                        }
                        if overlapped {
                            sc.route_ov.d2h_done_ev.as_ref().unwrap().synchronize()?;
                            sc.route_ov.ids_host_tmp.clear();
                            // SAFETY: `d2h_done_ev` completed after `copy_from_slice_async` into `d2h_pin`.
                            let src = unsafe { sc.route_ov.d2h_pin.slice::<u32>(0, n_pairs) };
                            sc.route_ov.ids_host_tmp.extend_from_slice(src);
                            if want_wts_async {
                                sc.route_ov.wts_host_tmp.clear();
                                // SAFETY: `d2h_done_ev` completed after `copy_from_slice_async` into `wts_pin`.
                                let wsrc = unsafe { sc.route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                                sc.route_ov.wts_host_tmp.extend_from_slice(wsrc);
                                wts_loaded = true;
                            }
                        } else {
                            sc.route_ov.ids_host_tmp = self.s().clone_dtoh(&sc.ids.slice(0..n_pairs))?;
                        }
                    }
                } else {
                    // Bounds-safe group-limited sigmoid routing (avoids `ling_route_f32` OOB at `n_exp=288`).
                    // LocalMaxxer (`hot.rs:1143-1240`) / Strata (`verify.cpp:5485-5640`) overlap:
                    // initiate async D2H of `logits_r`, run `quantize_act_q8` + shared expert directly
                    // into `out` BEFORE waiting on `d2h_done_ev`, and reuse cached `bias_host` (zero
                    // per-layer `bias` PCIe D2H copies!).
                    let n_lg = rows * c.n_experts;
                    let overlapped = if sc.route_ov.can_overlap() {
                        let route_ev = sc.route_ov.route_done_ev.as_ref().unwrap();
                        let d2h_ev = sc.route_ov.d2h_done_ev.as_ref().unwrap();
                        route_ev.record(self.s())?;
                        sc.route_ov.d2h_stream.wait(route_ev)?;
                        sc.route_ov.d2h_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.logits_r, 0, n_lg, 0)?;
                        d2h_ev.record(&sc.route_ov.d2h_stream)?;
                        true
                    } else {
                        false
                    };
                    if is_unified {
                        if !a_xn_ready && c.hidden.is_multiple_of(32) {
                            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
                            a_xn_ready = true;
                        }
                        if let Some(sh) = sh_opt {
                            self.run_shared_into(sc, sh, out, *n_ff_shared, sh_lim, ok_xn)?;
                            out_seeded = true;
                        } else {
                            self.s().memset_zeros(&mut out.slice_mut(0..rows * c.hidden))?;
                            out_seeded = true;
                        }
                    }
                    if overlapped {
                        sc.route_ov.d2h_done_ev.as_ref().unwrap().synchronize()?;
                        sc.route_ov.logits_host_tmp.clear();
                        // SAFETY: `d2h_done_ev` completed after `copy_from_slice_async` into `d2h_pin`.
                        let lg_src = unsafe { sc.route_ov.d2h_pin.slice::<f32>(0, n_lg) };
                        sc.route_ov.logits_host_tmp.extend_from_slice(lg_src);
                    } else {
                        sc.route_ov.logits_host_tmp = self.s().clone_dtoh(&sc.logits_r.slice(0..n_lg))?;
                    }
                    route_sigmoid_host(
                        &sc.route_ov.logits_host_tmp,
                        bias_host,
                        rows,
                        c.n_experts,
                        c.top_k,
                        c.n_groups,
                        c.groups_used,
                        c.norm_weights,
                        c.weights_scale,
                        self.d.e_lo,
                        self.d.e_hi,
                        &mut sc.route_ov.ids_host_tmp,
                        &mut sc.route_ov.wts_host_tmp,
                    );
                    wts_loaded = true;
                    h2d_copy_async_slice(
                        self.s(),
                        &sc.route_ov.ids_host_tmp,
                        &mut sc.route_ov.ids_h2d_pin,
                        &mut sc.ids,
                    )?;
                    h2d_copy_async_slice(
                        self.s(),
                        &sc.route_ov.wts_host_tmp,
                        &mut sc.route_ov.wts_h2d_pin,
                        &mut sc.wts,
                    )?;
                }

                match experts {
                    MoeExperts::Pending => bail!("glm5: MoE layer {il} experts not initialized"),
                    MoeExperts::ResidentUnified(um) => {
                        if !a_xn_ready && c.hidden.is_multiple_of(32) {
                            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
                            a_xn_ready = true;
                        }
                        if !out_seeded {
                            if let Some(sh) = sh_opt {
                                self.run_shared_into(sc, sh, out, *n_ff_shared, sh_lim, ok_xn)?;
                                out_seeded = true;
                            }
                        }
                        self.run_unified_resident_moe(sc, *n_ff, um, out, limit, a_xn_ready, out_seeded)?;
                        return Ok(());
                    }
                    MoeExperts::Tiered { layer: unified, expert_blob_bytes, .. } => {
                        self.run_unified_tiered_moe(
                            sc,
                            *n_ff,
                            unified,
                            *expert_blob_bytes,
                            hybrid,
                            out,
                            limit,
                            a_xn_ready,
                            wts_loaded,
                            last_eids,
                            last_overflow,
                        )?;
                        return Ok(());
                    }
                    MoeExperts::ResidentRaw { gate, up, down } => {
                        let grouped = self.d.gk.moe_gemm.as_ref().filter(|_| {
                            rows >= GROUPED_MIN_ROWS && c.hidden.is_multiple_of(64) && n_ff.is_multiple_of(64)
                        });
                        if let Some(gemm) = grouped {
                            let npairs = (rows * c.top_k) as u32;
                            let max_tiles = npairs / 64 + ne + 1;
                            {
                                let mut lb = self.s().launch_builder(&self.d.gk.moe_sched);
                                lb.arg(&mut sc.order).arg(&mut sc.tiles).arg(&mut sc.ntiles).arg(&sc.ids);
                                lb.arg(&npairs).arg(&ne);
                                // SAFETY: one block; `order` holds `npairs`, `tiles` `3 * max_tiles` words.
                                unsafe { lb.launch(cfg1((1, 1), 512)) }?;
                            }
                            {
                                let (tyg, tyu, mode) = (gate.ty as u32, up.ty as u32, 0u32);
                                let mut lb = self.s().launch_builder(gemm);
                                lb.arg(&mut sc.mid).arg(&sc.curn).arg(&sc.order).arg(&sc.tiles).arg(&sc.ntiles);
                                lb.arg(&gate.ptrs).arg(&up.ptrs).arg(&d).arg(&nff32).arg(&tk).arg(&tyg).arg(&tyu);
                                lb.arg(&mode).arg(&limit);
                                // SAFETY: tile table built above; `mid` holds `npairs * n_ff`.
                                unsafe { lb.launch(cfg1((nff32.div_ceil(64), max_tiles), 128)) }?;
                            }
                            {
                                let (ty, mode, lim) = (down.ty as u32, 1u32, 0.0f32);
                                let mut lb = self.s().launch_builder(gemm);
                                lb.arg(&mut sc.pair_out).arg(&sc.mid).arg(&sc.order).arg(&sc.tiles).arg(&sc.ntiles);
                                lb.arg(&down.ptrs).arg(&down.ptrs).arg(&nff32).arg(&d).arg(&tk).arg(&ty).arg(&ty);
                                lb.arg(&mode).arg(&lim);
                                // SAFETY: as above; `pair_out` holds `npairs * hidden`.
                                unsafe { lb.launch(cfg1((d.div_ceil(64), max_tiles), 128)) }?;
                            }
                        } else if self.q8_experts(*n_ff, gate, up, down) {
                            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
                            {
                                let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                                let mut lb = self.s().launch_builder(&self.d.gk.moe_up_q8);
                                lb.arg(&mut sc.mid).arg(&sc.a_xn).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                                lb.arg(&d).arg(&nff32).arg(&tk).arg(&tyg).arg(&tyu).arg(&limit);
                                // SAFETY: expert pointer tables hold `n_experts` valid device pointers.
                                unsafe { lb.launch(cfg1((nff32.div_ceil(8), rows as u32 * tk), 256)) }?;
                            }
                            self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (rows * c.top_k * *n_ff / 32) as u32)?;
                            let ty = down.ty as u32;
                            let mut lb = self.s().launch_builder(&self.d.gk.moe_down_q8);
                            lb.arg(&mut sc.pair_out).arg(&sc.a_mid).arg(&sc.ids).arg(&down.ptrs);
                            lb.arg(&nff32).arg(&d).arg(&ty);
                            // SAFETY: as above; `pair_out` holds `rows * top_k * hidden`.
                            unsafe { lb.launch(cfg1((d.div_ceil(8), rows as u32 * tk), 256)) }?;
                        } else {
                            {
                                let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                                let mut lb = self.s().launch_builder(&self.d.gk.moe_up);
                                lb.arg(&mut sc.mid).arg(&sc.curn).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                                lb.arg(&d).arg(&nff32).arg(&tk).arg(&tyg).arg(&tyu).arg(&limit);
                                // SAFETY: expert pointer tables hold `n_experts` valid device pointers.
                                unsafe { lb.launch(cfg1((nff32.div_ceil(8), rows as u32 * tk), 256)) }?;
                            }
                            let ty = down.ty as u32;
                            let mut lb = self.s().launch_builder(&self.d.gk.moe_down);
                            lb.arg(&mut sc.pair_out).arg(&sc.mid).arg(&sc.ids).arg(&down.ptrs);
                            lb.arg(&nff32).arg(&d).arg(&ty);
                            // SAFETY: as above; `pair_out` holds `rows * top_k * hidden`.
                            unsafe { lb.launch(cfg1((d.div_ceil(8), rows as u32 * tk), 256)) }?;
                        }
                        {
                            let mut lb = self.s().launch_builder(&self.d.gk.moe_combine);
                            lb.arg(&mut *out).arg(&sc.pair_out).arg(&sc.wts).arg(&d).arg(&tk);
                            // SAFETY: one thread per (row, channel).
                            unsafe { lb.launch(cfg1((d.div_ceil(256), rows as u32), 256)) }?;
                        }
                    }
                }

                if rank0 {
                    if let Some(sh) = shared {
                        let sh_lim = c.clamp_shared.get(il).copied().unwrap_or(0.0);
                        self.mm(&sh.gate, &mut sc.dense_g, &sc.curn, &sc.a_xn, ok_xn, rows)?;
                        self.mm(&sh.up, &mut sc.dense_u, &sc.curn, &sc.a_xn, ok_xn, rows)?;
                        self.swiglu(&mut sc.dense_m, &sc.dense_g, &sc.dense_u, rows * *n_ff_shared, sh_lim)?;
                        let ok_sm = self.pre(&mut sc.a_dense, &sc.dense_m, *n_ff_shared, rows)?;
                        self.mm(&sh.down, &mut sc.mix_out, &sc.dense_m, &sc.a_dense, ok_sm, rows)?;
                        self.k.add_assign(out, &sc.mix_out, (rows * c.hidden) as u32)?;
                    }
                }
                Ok(())
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Forward & Backend Trait
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rows {
    None,
    Last,
    All,
}

impl Glm5Backend {
    fn ensure_seq(&mut self, seq: SeqId, target: usize) -> Result<()> {
        let w = self.devs.len();
        let n_kda = self.cfg.n_kda_layers();
        let n_mla = self.cfg.n_mla_layers();
        let hist = self.cfg.d_conv.saturating_sub(1);
        let di = self.cfg.d_inner();
        let s_elems = self.cfg.n_heads * self.cfg.kda_dim * self.cfg.kda_dim;
        let idx_d = self.cfg.idx_dim;
        let bs = self.block_size;

        if !self.seqs.contains_key(&seq) {
            let mut kda = Vec::with_capacity(w);
            let mut idx_k = Vec::with_capacity(w);
            let cap = target.max(64).next_power_of_two().min(self.max_context);
            for gi in 0..w {
                let s = &self.devs[gi].s;
                let mut lk = Vec::with_capacity(n_kda);
                for _ in 0..n_kda {
                    lk.push(KdaSeqState { conv: alloc_f(s, 3 * hist * di)?, s: alloc_f(s, s_elems)? });
                }
                kda.push(lk);
                let mut li = Vec::with_capacity(n_mla);
                for _ in 0..n_mla {
                    li.push(alloc_f(s, if idx_d > 0 { cap * idx_d } else { 1 })?);
                }
                idx_k.push(li);
            }
            let mut block_table = Vec::new();
            if n_mla > 0 {
                self.alloc.ensure(&mut block_table, target, bs)?;
            }
            self.seqs.insert(seq, SeqState { kda, idx_k, block_table, idx_cap: cap, len: 0 });
            return Ok(());
        }

        let st = self.seqs.get_mut(&seq).context("glm5 sequence state")?;
        if n_mla > 0 {
            self.alloc.ensure(&mut st.block_table, target, bs)?;
        }
        if idx_d > 0 && target > st.idx_cap {
            let new_cap = target.next_power_of_two().min(self.max_context).max(target);
            for gi in 0..w {
                let s = &self.devs[gi].s;
                for mi in 0..n_mla {
                    let mut grown = alloc_f(s, new_cap * idx_d)?;
                    let old_n = st.idx_cap * idx_d;
                    if old_n > 0 {
                        s.memcpy_dtod(&st.idx_k[gi][mi].slice(0..old_n), &mut grown.slice_mut(0..old_n))?;
                    }
                    st.idx_k[gi][mi] = grown;
                }
            }
            st.idx_cap = new_cap;
        }
        Ok(())
    }

    fn run_chunk(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        start: usize,
        chunk_off: usize,
        overrides: &[(usize, Arc<Vec<f32>>)],
        want: Rows,
    ) -> Result<Vec<Vec<f32>>> {
        let rows = tokens.len();
        ensure!(rows >= 1 && rows <= self.max_rows, "glm5: chunk of {rows} rows (max {})", self.max_rows);
        for &t in tokens {
            ensure!((t as usize) < self.cfg.vocab, "glm5: token {t} >= vocab {}", self.cfg.vocab);
        }
        ensure!(
            start + rows <= self.max_context,
            "glm5: context {} exceeds configured maximum {}",
            start + rows,
            self.max_context
        );
        self.ensure_seq(seq, start + rows)?;
        let mut st = self.seqs.remove(&seq).context("glm5 sequence state")?;
        let res = self.run_inner(&mut st, tokens, start, chunk_off, overrides, want);
        self.seqs.insert(seq, st);
        res
    }

    /// Enqueue non-blocking async H2D prefetch for `il` (if it is `Tiered`) using the previous
    /// step's deduplicated local active experts capped to `n_slots`. Default ON (`TLLM_GLM5_PREFETCH=0` disables).
    fn prefetch_tiered_layer(d: &DevW, il: usize, last_eids: &[usize], last_overflow: bool) -> Result<()> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| std::env::var("TLLM_GLM5_PREFETCH").map_or(true, |v| v != "0"));
        if !enabled || last_overflow || last_eids.is_empty() || !d.tiered_layers.get(il).copied().unwrap_or(false) {
            return Ok(());
        }
        let FfnW::Moe { experts: MoeExperts::Tiered { layer: unified, .. }, .. } = &d.layers[il].ffn else {
            return Ok(());
        };
        let mut um = unified.borrow_mut();
        let predicted = cap_local_prefetch_eids(last_eids, d.e_lo, d.e_hi, um.tracker.n_slots());
        if !predicted.is_empty() {
            let _ = um.prefetch_experts(&d.s, &predicted, DEFAULT_PREFETCH_LEAD_TICKS, &[])?;
        }
        Ok(())
    }

    /// Phase B of multi-GPU tiered MoE across ALL `w` ranks for GLM-5 (handles both `gating_func == 4`
    /// and host group-limited sigmoid routing, with `BusShareTuner`, `TieredScratchArena`, resident-GPU ||
    /// H2D overlap, and ONE merged 32-core AVX2 CPU batch using `CpuActivation::LingSilu`).
    fn run_tiered_moe_phase_b_all_ranks(
        &mut self,
        il: usize,
        start: usize,
        rows: usize,
        phase_a: &[(bool, bool, bool)],
    ) -> Result<()> {
        struct RankPlanState {
            plan: SlotPlan,
            wts_loaded: bool,
            h2d_queued: bool,
            scratch_bank: usize,
            cpu_x_async: bool,
            has_cpu_fb: bool,
            should_observe: bool,
        }

        let c = &self.cfg;
        let w = self.devs.len();
        let hidden = c.hidden;
        let n_pairs = rows * c.top_k;
        let x_elems = rows * hidden;
        let limit = c.clamp_exp.get(il).copied().unwrap_or(0.0);
        let act_kind = CpuActivation::LingSilu { limit };

        let mut states: Vec<RankPlanState> = Vec::with_capacity(w);
        let mut any_cpu_fb = false;
        let mut any_observe = false;

        for gi in 0..w {
            let _ = self.devs[gi].s.context().bind_to_thread();
            let (overlapped, mut wts_loaded, a_xn_ready) = phase_a[gi];
            let d = &self.devs[gi];
            let k = &self.tp.kernels[gi];
            let sc = &mut self.scs[gi];
            let (e_lo, e_hi) = (d.e_lo, d.e_hi);
            let ctx = Ctx { c, d, k, start, rows, table_stride: self.table_stride, score_cap: self.score_cap };
            let FfnW::Moe { bias_host, experts, n_ff, .. } = &d.layers[il].ffn else {
                bail!("glm5: run_tiered_moe_phase_b_all_ranks called on dense layer {il}");
            };

            if c.gating_func == 4 {
                if overlapped {
                    sc.route_ov.d2h_done_ev.as_ref().unwrap().synchronize()?;
                    sc.route_ov.ids_host_tmp.clear();
                    let src = unsafe { sc.route_ov.d2h_pin.slice::<u32>(0, n_pairs) };
                    sc.route_ov.ids_host_tmp.extend_from_slice(src);
                    if wts_loaded {
                        sc.route_ov.wts_host_tmp.clear();
                        let wsrc = unsafe { sc.route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                        sc.route_ov.wts_host_tmp.extend_from_slice(wsrc);
                    }
                } else {
                    sc.route_ov.ids_host_tmp = d.s.clone_dtoh(&sc.ids.slice(0..n_pairs))?;
                }
            } else {
                let n_lg = rows * c.n_experts;
                if overlapped {
                    sc.route_ov.d2h_done_ev.as_ref().unwrap().synchronize()?;
                    sc.route_ov.logits_host_tmp.clear();
                    let lg_src = unsafe { sc.route_ov.d2h_pin.slice::<f32>(0, n_lg) };
                    sc.route_ov.logits_host_tmp.extend_from_slice(lg_src);
                } else {
                    sc.route_ov.logits_host_tmp = d.s.clone_dtoh(&sc.logits_r.slice(0..n_lg))?;
                }
                route_sigmoid_host(
                    &sc.route_ov.logits_host_tmp,
                    bias_host,
                    rows,
                    c.n_experts,
                    c.top_k,
                    c.n_groups,
                    c.groups_used,
                    c.norm_weights,
                    c.weights_scale,
                    e_lo,
                    e_hi,
                    &mut sc.route_ov.ids_host_tmp,
                    &mut sc.route_ov.wts_host_tmp,
                );
                wts_loaded = true;
                h2d_copy_async_slice(&d.s, &sc.route_ov.ids_host_tmp, &mut sc.route_ov.ids_h2d_pin, &mut sc.ids)?;
                h2d_copy_async_slice(&d.s, &sc.route_ov.wts_host_tmp, &mut sc.route_ov.wts_h2d_pin, &mut sc.wts)?;
            }

            let mut active_eids = Vec::with_capacity(n_pairs);
            for &eid in &sc.route_ov.ids_host_tmp[..n_pairs] {
                let e = eid as usize;
                if (e_lo..e_hi).contains(&e) {
                    active_eids.push(e);
                }
            }
            sc.route_ov.cpu_fallback_eids.clear();
            if active_eids.is_empty() {
                self.last_active_eids[gi][il].clear();
                self.last_overflow[gi][il] = false;
                states.push(RankPlanState {
                    plan: SlotPlan::empty(),
                    wts_loaded,
                    h2d_queued: false,
                    scratch_bank: 0,
                    cpu_x_async: false,
                    has_cpu_fb: false,
                    should_observe: false,
                });
                continue;
            }
            if !a_xn_ready {
                k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * hidden / 32) as u32)?;
            }

            let MoeExperts::Tiered { layer: unified, expert_blob_bytes, .. } = experts else {
                bail!("glm5: run_tiered_moe_phase_b_all_ranks called on non-tiered layer {il}");
            };
            let mut um = unified.borrow_mut();
            let n_slots = um.tracker.n_slots();
            let scratch_cap = self.scratch_arenas[gi].cap();
            let ordered_unique = order_active_eids_for_fetch(
                &active_eids,
                &self.last_active_eids[gi][il],
                *expert_blob_bytes,
                |e| um.tracker.resident_slot(e).is_some(),
                &mut sc.route_ov.wave_counts,
            );
            self.last_overflow[gi][il] = ordered_unique.len() > n_slots + scratch_cap;
            self.last_active_eids[gi][il] = if self.last_overflow[gi][il] {
                Vec::new()
            } else {
                cap_local_prefetch_eids(&ordered_unique, e_lo, e_hi, n_slots)
            };

            let mut total_misses = 0usize;
            let mut cpu_cap_misses = 0usize;
            for &e in &ordered_unique {
                if um.tracker.resident_slot(e).is_none() {
                    total_misses += 1;
                    if !um.is_nvme() && um.can_cpu_execute(e) {
                        cpu_cap_misses += 1;
                    }
                }
            }
            let (gpu_budget, should_obs) = self.bus_tuner.split(rows, total_misses, cpu_cap_misses);
            um.tracker.policy.gpu_only = gpu_budget >= total_misses;
            um.tracker.decay_step();
            if let Some(hints) = um.prefetch_experts.take() {
                if !hints.is_empty() {
                    let lead = um.prefetch_lead_ticks;
                    um.tracker.protect_experts(&hints, lead);
                }
                um.prefetch_experts = Some(hints);
            }
            let mut plan = um.tracker.plan_step_with_budget(&ordered_unique, Some(gpu_budget), scratch_cap);
            for eid in plan.cpu_fallback.drain(..) {
                if !um.is_nvme() && um.can_cpu_execute(eid) {
                    sc.route_ov.cpu_fallback_eids.push(eid);
                } else {
                    plan.deferred_wave.push(eid);
                }
            }
            let has_cpu_fb = !sc.route_ov.cpu_fallback_eids.is_empty();
            any_cpu_fb |= has_cpu_fb;
            any_observe |= should_obs && has_cpu_fb && plan.has_gpu_misses();

            // Fence any prior lookahead prefetch on `h2d` BEFORE overwriting `last_h2d_ev_idx`
            // and BEFORE launching the resident wave on `d.s` (which reads prefetched slots!).
            um.wait_loads(&d.s)?;
            let (h2d_queued, scratch_bank) = if plan.has_gpu_misses() {
                um.stage_step_async(&plan.load, &plan.scratch_load, Some(&mut self.scratch_arenas[gi]))?
            } else {
                (false, 0)
            };

            let cpu_x_async = if has_cpu_fb && sc.route_ov.cpu_x_pin.is_available() {
                if let (Some(cpu_ev), Some(done_ev)) =
                    (sc.route_ov.cpu_ev.as_ref(), sc.route_ov.cpu_d2h_done_ev.as_ref())
                {
                    cpu_ev.record(&d.s)?;
                    sc.route_ov.d2h_stream.wait(cpu_ev)?;
                    sc.route_ov.cpu_x_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.curn, 0, x_elems, 0)?;
                    if !wts_loaded && sc.route_ov.wts_pin.is_available() {
                        sc.route_ov.wts_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.wts, 0, n_pairs, 0)?;
                    }
                    done_ev.record(&sc.route_ov.d2h_stream)?;
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if !plan.active_resident.is_empty() {
                let res_eids: Vec<usize> = plan.active_resident.iter().map(|&(e, _)| e).collect();
                let fast_unfiltered = !h2d_queued && !has_cpu_fb && plan.deferred_wave.is_empty();
                ctx.launch_tiered_wave_subset(
                    sc,
                    *n_ff,
                    &um,
                    &mut self.ar_ffn[gi],
                    limit,
                    &res_eids,
                    0,
                    fast_unfiltered,
                    &mut wts_loaded,
                )?;
            }

            states.push(RankPlanState {
                plan,
                wts_loaded,
                h2d_queued,
                scratch_bank,
                cpu_x_async,
                has_cpu_fb,
                should_observe: should_obs,
            });
        }

        // Phase B2: ONE merged 32-core AVX2 CPU batch across all ranks.
        if any_cpu_fb {
            let n_sb_x = hidden / QK_K;
            let mut rank_q8_acts: Vec<Vec<BlockQ8K>> = vec![Vec::new(); w];
            let mut rank_x_f32_fallback: Vec<Vec<f32>> = vec![Vec::new(); w];

            for gi in 0..w {
                if !states[gi].has_cpu_fb {
                    continue;
                }
                let _ = self.devs[gi].s.context().bind_to_thread();
                let sc = &mut self.scs[gi];
                if states[gi].cpu_x_async {
                    sc.route_ov.cpu_d2h_done_ev.as_ref().unwrap().synchronize()?;
                    if !states[gi].wts_loaded && sc.route_ov.wts_pin.is_available() {
                        sc.route_ov.wts_host_tmp.clear();
                        let wsrc = unsafe { sc.route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                        sc.route_ov.wts_host_tmp.extend_from_slice(wsrc);
                        states[gi].wts_loaded = true;
                    }
                    let x_slice = unsafe { sc.route_ov.cpu_x_pin.slice::<f32>(0, x_elems) };
                    if hidden.is_multiple_of(QK_K) {
                        rank_q8_acts[gi].resize(rows * n_sb_x, BlockQ8K::default());
                        for r in 0..rows {
                            act_quant_q8_k(
                                &x_slice[r * hidden..(r + 1) * hidden],
                                &mut rank_q8_acts[gi][r * n_sb_x..(r + 1) * n_sb_x],
                            );
                        }
                    } else {
                        rank_x_f32_fallback[gi].extend_from_slice(x_slice);
                    }
                } else {
                    let x_vec = self.devs[gi].s.clone_dtoh(&sc.curn.slice(0..x_elems))?;
                    if hidden.is_multiple_of(QK_K) {
                        rank_q8_acts[gi].resize(rows * n_sb_x, BlockQ8K::default());
                        for r in 0..rows {
                            act_quant_q8_k(
                                &x_vec[r * hidden..(r + 1) * hidden],
                                &mut rank_q8_acts[gi][r * n_sb_x..(r + 1) * n_sb_x],
                            );
                        }
                    } else {
                        rank_x_f32_fallback[gi] = x_vec;
                    }
                }
                if !states[gi].wts_loaded {
                    sc.route_ov.wts_host_tmp = self.devs[gi].s.clone_dtoh(&sc.wts.slice(0..n_pairs))?;
                    states[gi].wts_loaded = true;
                }
                sc.route_ov.cpu_partial_host.clear();
                sc.route_ov.cpu_partial_host.resize(x_elems, 0.0);
            }

            let um_refs: Vec<Option<(usize, std::cell::Ref<'_, UnifiedMoeLayer>)>> = (0..w)
                .map(|gi| {
                    if !states[gi].has_cpu_fb {
                        return None;
                    }
                    match &self.devs[gi].layers[il].ffn {
                        FfnW::Moe { experts: MoeExperts::Tiered { layer, .. }, n_ff, .. } => {
                            Some((*n_ff, layer.borrow()))
                        }
                        _ => None,
                    }
                })
                .collect();

            let mut native_jobs: Vec<CpuMoeNativeJob<'_>> = Vec::new();
            let mut legacy_jobs: Vec<(usize, usize)> = Vec::new();
            for gi in 0..w {
                if !states[gi].has_cpu_fb {
                    continue;
                }
                let (n_ff, ref um) = *um_refs[gi].as_ref().expect("tiered layer");
                let sc = &self.scs[gi];
                let can_native_dims = hidden.is_multiple_of(QK_K) && n_ff.is_multiple_of(QK_K);
                for &eid in &sc.route_ov.cpu_fallback_eids {
                    if can_native_dims {
                        if let Some((g_raw, u_raw, d_raw)) = um.native_expert_views(eid) {
                            let mut tokens = Vec::new();
                            for (p, &id_u32) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                                if id_u32 as usize == eid {
                                    let row = p / c.top_k;
                                    let wt = sc.route_ov.wts_host_tmp[p];
                                    tokens.push((row, wt, &rank_q8_acts[gi][row * n_sb_x..(row + 1) * n_sb_x]));
                                }
                            }
                            if !tokens.is_empty() {
                                native_jobs.push(CpuMoeNativeJob {
                                    rank: gi,
                                    gate_raw: g_raw,
                                    up_raw: u_raw,
                                    down_raw: d_raw,
                                    hidden,
                                    n_ff,
                                    act_kind,
                                    tokens,
                                });
                            }
                            continue;
                        }
                    }
                    legacy_jobs.push((gi, eid));
                }
            }

            if !native_jobs.is_empty() {
                let mut partial_slices: Vec<&mut [f32]> =
                    self.scs.iter_mut().map(|sc| sc.route_ov.cpu_partial_host.as_mut_slice()).collect();
                cpu_moe_batch_native(&native_jobs, &mut partial_slices)?;
            }

            for (gi, eid) in legacy_jobs {
                let (n_ff, ref um) = *um_refs[gi].as_ref().expect("tiered layer");
                let sc = &mut self.scs[gi];
                let (
                    Some(UnifiedI8Matrix::Tiered(g_mat)),
                    UnifiedI8Matrix::Tiered(u_mat),
                    UnifiedI8Matrix::Tiered(d_mat),
                ) = (um.gate.as_ref(), &um.up, &um.down)
                else {
                    continue;
                };
                let x_slice: &[f32] = if !rank_x_f32_fallback[gi].is_empty() {
                    &rank_x_f32_fallback[gi]
                } else {
                    unsafe { sc.route_ov.cpu_x_pin.slice::<f32>(0, x_elems) }
                };
                sc.route_ov.cpu_row_wt_tmp.clear();
                for (p, &id_u32) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                    if id_u32 as usize == eid {
                        sc.route_ov.cpu_row_wt_tmp.push((p / c.top_k, sc.route_ov.wts_host_tmp[p]));
                    }
                }
                if sc.route_ov.cpu_row_wt_tmp.is_empty() {
                    continue;
                }
                let r_cnt = sc.route_ov.cpu_row_wt_tmp.len();
                let xs: Vec<&[f32]> =
                    sc.route_ov.cpu_row_wt_tmp.iter().map(|&(r, _)| &x_slice[r * hidden..(r + 1) * hidden]).collect();
                let mut g_bufs = vec![0.0f32; r_cnt * n_ff];
                let mut u_bufs = vec![0.0f32; r_cnt * n_ff];
                {
                    let mut gs: Vec<&mut [f32]> = g_bufs.chunks_exact_mut(n_ff).collect();
                    g_mat.cpu_matvec_expert_batch(eid, &xs, &mut gs)?;
                }
                {
                    let mut us: Vec<&mut [f32]> = u_bufs.chunks_exact_mut(n_ff).collect();
                    u_mat.cpu_matvec_expert_batch(eid, &xs, &mut us)?;
                }
                glm5_cpu_swiglu_inplace(&mut g_bufs, &u_bufs, limit);
                let g_refs: Vec<&[f32]> = g_bufs.chunks_exact(n_ff).collect();
                let mut d_bufs = vec![0.0f32; r_cnt * hidden];
                {
                    let mut ds: Vec<&mut [f32]> = d_bufs.chunks_exact_mut(hidden).collect();
                    d_mat.cpu_matvec_expert_batch(eid, &g_refs, &mut ds)?;
                }
                for (ri, &(row, wt)) in sc.route_ov.cpu_row_wt_tmp.iter().enumerate() {
                    let dst = &mut sc.route_ov.cpu_partial_host[row * hidden..(row + 1) * hidden];
                    let src = &d_bufs[ri * hidden..(ri + 1) * hidden];
                    for (o, &dv) in dst.iter_mut().zip(src.iter()) {
                        *o += wt * dv;
                    }
                }
            }

            if any_observe {
                let any_bus_busy = (0..w).any(|gi| {
                    states[gi].should_observe
                        && states[gi].h2d_queued
                        && um_refs[gi].as_ref().is_some_and(|(_, u)| u.h2d_is_busy())
                });
                self.bus_tuner.observe(rows, any_bus_busy);
            }
            drop(um_refs);
        }

        // Phase B3: fence H2D, launch 4x parallel miss GPU waves, add CPU partials, prefetch il+1.
        for gi in 0..w {
            let _ = self.devs[gi].s.context().bind_to_thread();
            let d = &self.devs[gi];
            let k = &self.tp.kernels[gi];
            let sc = &mut self.scs[gi];
            let ctx = Ctx { c, d, k, start, rows, table_stride: self.table_stride, score_cap: self.score_cap };
            let st_r = &mut states[gi];

            if let FfnW::Moe { experts: MoeExperts::Tiered { layer: unified, .. }, n_ff, .. } = &d.layers[il].ffn {
                let mut um = unified.borrow_mut();
                if st_r.h2d_queued {
                    um.wait_loads(&d.s)?;
                    um.set_staged_ptrs_active(true);
                    let miss_eids: Vec<usize> =
                        st_r.plan.load.iter().chain(&st_r.plan.scratch_load).map(|&(e, _)| e).collect();
                    ctx.launch_tiered_wave_subset(
                        sc,
                        *n_ff,
                        &um,
                        &mut self.ar_ffn[gi],
                        limit,
                        &miss_eids,
                        1,
                        false,
                        &mut st_r.wts_loaded,
                    )?;
                    um.finish_miss_wave(
                        &d.s,
                        Some(&mut self.scratch_arenas[gi]),
                        st_r.scratch_bank,
                        !st_r.plan.scratch_load.is_empty(),
                    )?;
                }
                while !st_r.plan.deferred_wave.is_empty() {
                    ensure!(um.tracker.n_slots() > 0, "glm5: deferred tiered experts remain with n_slots == 0");
                    d.s.synchronize()?;
                    let next = std::mem::take(&mut st_r.plan.deferred_wave);
                    st_r.plan = um.stage_deferred_wave(&d.s, &next)?;
                    let eids: Vec<usize> =
                        st_r.plan.active_resident.iter().chain(&st_r.plan.load).map(|&(e, _)| e).collect();
                    if eids.is_empty() {
                        break;
                    }
                    ctx.launch_tiered_wave_subset(
                        sc,
                        *n_ff,
                        &um,
                        &mut self.ar_ffn[gi],
                        limit,
                        &eids,
                        0,
                        false,
                        &mut st_r.wts_loaded,
                    )?;
                }
            }

            if st_r.has_cpu_fb {
                h2d_copy_async_slice(
                    &d.s,
                    &sc.route_ov.cpu_partial_host[..x_elems],
                    &mut sc.route_ov.cpu_partial_pin,
                    &mut sc.mix_out,
                )?;
                k.add_assign(&mut self.ar_ffn[gi], &sc.mix_out, x_elems as u32)?;
            }

            if next_tiered_layer_idx(&self.devs[gi].tiered_layers, il + 1) == Some(il + 1) {
                Self::prefetch_tiered_layer(
                    &self.devs[gi],
                    il + 1,
                    &self.last_active_eids[gi][il + 1],
                    self.last_overflow[gi][il + 1],
                )?;
            }
        }
        Ok(())
    }

    fn run_inner(
        &mut self,
        st: &mut SeqState,
        tokens: &[u32],
        start: usize,
        chunk_off: usize,
        overrides: &[(usize, Arc<Vec<f32>>)],
        want: Rows,
    ) -> Result<Vec<Vec<f32>>> {
        let w = self.devs.len();
        let rows = tokens.len();
        let n = self.cfg.hidden;
        let n_layers = self.cfg.n_layers;
        let prof = self.prof;
        let t0 = std::time::Instant::now();

        let positions: Vec<usize> = (start..start + rows).collect();
        let row_pos_u32: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
        let row_seg_u32 = vec![0u32; rows];
        let mla_rope = if self.cfg.mla.qk_rope > 0 {
            rope_rows(&positions, self.cfg.mla.qk_rope, self.cfg.rope_theta)
        } else {
            Vec::new()
        };
        let (idx_cos, idx_sin) = if self.cfg.idx_dim > 0 && self.cfg.mla.qk_rope > 0 {
            cs_rows(&self.idx_freqs, &positions)
        } else {
            (Vec::new(), Vec::new())
        };
        let mut table_pad = vec![0u32; self.table_stride.max(1)];
        for (i, &b) in st.block_table.iter().enumerate() {
            if i < table_pad.len() {
                table_pad[i] = b;
            }
        }
        let n_kda = self.cfg.n_kda_layers();
        let n_mla = self.cfg.n_mla_layers();
        let qk_rope = self.cfg.mla.qk_rope;

        // ---- Upload step inputs & expand token embeddings across 4 HC streams ----
        for gi in 0..w {
            let (d, k, sc) = (&self.devs[gi], &self.tp.kernels[gi], &mut self.scs[gi]);
            let s = &d.s;
            s.memcpy_htod(tokens, &mut sc.ids_in.slice_mut(0..rows))?;
            s.memcpy_htod(&[0u32], &mut sc.seg_row0.slice_mut(0..1))?;
            s.memcpy_htod(&[rows as u32], &mut sc.seg_len.slice_mut(0..1))?;
            if n_kda > 0 {
                let mut conv_ptrs = vec![0u64; n_kda * self.max_rows];
                let mut s_ptrs = vec![0u64; n_kda * self.max_rows];
                for (ki, ks) in st.kda[gi].iter().enumerate() {
                    conv_ptrs[ki * self.max_rows] = ks.conv.device_ptr(s).0;
                    s_ptrs[ki * self.max_rows] = ks.s.device_ptr(s).0;
                }
                s.memcpy_htod(&conv_ptrs, &mut sc.st_conv.slice_mut(0..conv_ptrs.len()))?;
                s.memcpy_htod(&s_ptrs, &mut sc.st_s.slice_mut(0..s_ptrs.len()))?;
            }
            if n_mla > 0 {
                if qk_rope > 0 {
                    s.memcpy_htod(&mla_rope, &mut sc.rope.slice_mut(0..rows * qk_rope))?;
                }
                s.memcpy_htod(&row_seg_u32, &mut sc.row_seg.slice_mut(0..rows))?;
                s.memcpy_htod(&row_pos_u32, &mut sc.row_pos.slice_mut(0..rows))?;
                s.memcpy_htod(&table_pad, &mut sc.tables.slice_mut(0..table_pad.len()))?;
                if !idx_cos.is_empty() {
                    s.memcpy_htod(&idx_cos, &mut sc.idx_cos.slice_mut(0..idx_cos.len()))?;
                    s.memcpy_htod(&idx_sin, &mut sc.idx_sin.slice_mut(0..idx_sin.len()))?;
                }
            }
            d.token_embd.gather(k, &mut sc.x, &sc.ids_in, rows as u32)?;
            for (off, flat) in overrides {
                for si in 0..flat.len() / n.max(1) {
                    let r = off + si;
                    if r >= chunk_off && r < chunk_off + rows {
                        let lr = r - chunk_off;
                        s.memcpy_htod(&flat[si * n..(si + 1) * n], &mut sc.x.slice_mut(lr * n..(lr + 1) * n))?;
                    }
                }
            }
            let n32 = n as u32;
            let mut lb = s.launch_builder(&d.gk.embed_expand);
            lb.arg(&mut sc.res[0]).arg(&sc.x).arg(&n32);
            // SAFETY: `res[0]` holds `rows * 4 * n`, `x` `rows * n` floats.
            unsafe { lb.launch(cfg1((n32.div_ceil(256), rows as u32), 256)) }?;
        }

        // ---- Transformer layers ----
        let mut ph = [0f64; 4];
        let mut tl = std::time::Instant::now();
        let mut lap = |d: &DevW, slot: usize, on: bool| -> Result<()> {
            if on {
                d.s.synchronize()?;
                ph[slot] += tl.elapsed().as_secs_f64() * 1e3;
                tl = std::time::Instant::now();
            }
            Ok(())
        };

        let mut kda_i = 0usize;
        let mut mla_i = 0usize;
        for il in 0..n_layers {
            let is_kda = self.cfg.recurrent[il];
            let layer_is_tiered = self.devs.iter().all(|d| d.tiered_layers.get(il).copied().unwrap_or(false));
            let mut phase_a: Vec<(bool, bool, bool)> = if layer_is_tiered { Vec::with_capacity(w) } else { Vec::new() };
            for gi in 0..w {
                let c = &self.cfg;
                let _ = self.devs[gi].s.context().bind_to_thread();
                let d = &self.devs[gi];
                let k = &self.tp.kernels[gi];
                let sc = &mut self.scs[gi];
                let l = &d.layers[il];
                let eps = c.eps;
                let ctx = Ctx { c, d, k, start, rows, table_stride: self.table_stride, score_cap: self.score_cap };
                if il == 0 && ctx.d.tiered_layers.first().copied().unwrap_or(false) {
                    Self::prefetch_tiered_layer(ctx.d, 0, &self.last_active_eids[gi][0], self.last_overflow[gi][0])?;
                }

                // Hyper-connection mix + collapse -> RMSNorm -> KDA / DSA MLA mixer
                {
                    let (ra, _) = sc.res.split_at_mut(1);
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_a, &l.hc_attn, &ra[0], rows)?;
                    match self.hc_mode {
                        HcMode::Immediate => ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_a), rows, 0)?,
                        HcMode::Staggered if il == 0 => ctx.hc_pre(&mut sc.cur, &ra[0], None, rows, 0)?,
                        HcMode::Staggered => {
                            ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_f[(il + 1) % 2]), rows, 0)?;
                        }
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.attn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;

                let ok_xn = ctx.pre(&mut sc.a_xn, &sc.curn, n, rows)?;
                match &l.mixer {
                    MixerW::Kda(kw) => ctx.run_kda(sc, kw, kda_i, 1, self.max_rows, ok_xn)?,
                    MixerW::Mla(mw) => {
                        ctx.run_mla(sc, mw, &mut self.mla_pools[gi][mla_i], &mut st.idx_k[gi][mla_i], ok_xn)?;
                    }
                }
                lap(ctx.d, 1, prof && gi == 0)?;

                // HC post-write -> FFN HC mix + collapse -> RMSNorm -> Dense / MoE
                {
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut rb[0], &sc.mix_out, &ra[0], &sc.mix_a, rows)?;
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_f[il % 2], &l.hc_ffn, &rb[0], rows)?;
                    match self.hc_mode {
                        HcMode::Immediate => ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_f[il % 2]), rows, 0)?,
                        HcMode::Staggered => ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_a), rows, 0)?,
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.ffn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                let ok_xn = ctx.pre(&mut sc.a_xn, &sc.curn, n, rows)?;
                if layer_is_tiered {
                    phase_a.push(ctx.launch_tiered_moe_phase_a(
                        sc,
                        &l.ffn,
                        il,
                        &mut self.ar_ffn[gi],
                        gi == 0,
                        ok_xn,
                    )?);
                } else {
                    ctx.run_ffn(
                        sc,
                        &l.ffn,
                        il,
                        &mut self.ar_ffn[gi],
                        gi == 0,
                        ok_xn,
                        &mut self.hybrid,
                        &mut self.last_active_eids[gi][il],
                        &mut self.last_overflow[gi][il],
                    )?;
                    if next_tiered_layer_idx(&self.devs[gi].tiered_layers, il + 1) == Some(il + 1) {
                        Self::prefetch_tiered_layer(
                            &self.devs[gi],
                            il + 1,
                            &self.last_active_eids[gi][il + 1],
                            self.last_overflow[gi][il + 1],
                        )?;
                    }
                    lap(ctx.d, 2, prof && gi == 0)?;
                }
            }
            if layer_is_tiered {
                self.run_tiered_moe_phase_b_all_ranks(il, start, rows, &phase_a)?;
                lap(&self.devs[0], 2, prof)?;
            }

            self.tp.all_reduce_sum(&mut self.ar_ffn, (rows * n) as u32)?;
            {
                let c = &self.cfg;
                for gi in 0..w {
                    let ctx = Ctx {
                        c,
                        d: &self.devs[gi],
                        k: &self.tp.kernels[gi],
                        start,
                        rows,
                        table_stride: self.table_stride,
                        score_cap: self.score_cap,
                    };
                    let sc = &mut self.scs[gi];
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut ra[0], &self.ar_ffn[gi], &rb[0], &sc.mix_f[il % 2], rows)?;
                }
            }
            lap(&self.devs[0], 3, prof)?;
            if is_kda {
                kda_i += 1;
            } else {
                mla_i += 1;
            }
        }

        st.len = start + rows;
        if want == Rows::None {
            for d in &self.devs {
                d.s.synchronize()?;
            }
            return Ok(Vec::new());
        }

        // ---- Output head (rank 0) ----
        let c = &self.cfg;
        let (rows_sel, row0) = if want == Rows::All { (rows, 0) } else { (1, rows - 1) };
        let ctx = Ctx {
            c,
            d: &self.devs[0],
            k: &self.tp.kernels[0],
            start,
            rows: rows_sel,
            table_stride: self.table_stride,
            score_cap: self.score_cap,
        };
        let sc = &mut self.scs[0];
        match self.hc_head {
            HcHeadMode::Mean | HcHeadMode::Sum => {
                ctx.hc_pre(&mut sc.head, &sc.res[0], Some(&ctx.d.hc_head_mix), rows_sel, row0)?;
            }
            HcHeadMode::Stream0 => ctx.hc_pre(&mut sc.head, &sc.res[0], None, rows_sel, row0)?,
            HcHeadMode::LastMix => {
                ctx.hc_pre(&mut sc.head, &sc.res[0], Some(&sc.mix_f[(c.n_layers - 1) % 2]), rows_sel, row0)?;
            }
        }
        ctx.k.rms_norm(&mut sc.headn, &sc.head, &ctx.d.output_norm, c.eps, rows_sel as u32, n as u32)?;
        let ok_h = ctx.pre(&mut sc.a_xn, &sc.headn, n, rows_sel)?;
        let lm = ctx.d.lm.as_ref().unwrap_or(&ctx.d.token_embd);
        ctx.mm(lm, &mut sc.logits, &sc.headn, &sc.a_xn, ok_h, rows_sel)?;
        let out = ctx.s().clone_dtoh(&sc.logits.slice(0..rows_sel * c.vocab))?;
        ctx.s().synchronize()?;
        if prof {
            eprintln!(
                "[glm5] step of {rows} rows: {:.2} ms (hc+norm {:.2}, mixer {:.2}, ffn {:.2}, ar+post {:.2})",
                t0.elapsed().as_secs_f64() * 1e3,
                ph[0],
                ph[1],
                ph[2],
                ph[3]
            );
        }
        Ok(out.chunks_exact(c.vocab).map(<[f32]>::to_vec).collect())
    }

    /// True batched single-token decode across `items.len() > 1` distinct sequences (`<= max_rows`).
    /// Shares dense projections, HC mixers, router, shared expert, `UnifiedMoeLayer` (single PCIe H2D
    /// pass per tiered layer + `BM=16` `launch_grouped`), all-reduce, and LM head across all `B` rows.
    fn run_decode_batch(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let rows = items.len();
        ensure!(rows >= 1 && rows <= self.max_rows, "glm5: decode batch of {rows} rows (max {})", self.max_rows);
        for it in items {
            ensure!(it.tokens.len() == 1, "glm5: decode batch expects 1 token per item, got {}", it.tokens.len());
            let t = it.tokens[0];
            ensure!((t as usize) < self.cfg.vocab, "glm5: token {t} >= vocab {}", self.cfg.vocab);
            ensure!(
                it.start_pos < self.max_context,
                "glm5: context {} exceeds configured maximum {}",
                it.start_pos + 1,
                self.max_context
            );
            if let Some(st) = self.seqs.get_mut(&it.seq) {
                if it.start_pos > st.len {
                    bail!(
                        "glm5: sequence {} has {} cached positions, asked to continue at {}",
                        it.seq,
                        st.len,
                        it.start_pos
                    );
                }
                st.len = st.len.min(it.start_pos);
            } else if it.start_pos != 0 {
                bail!("glm5: sequence {} starts at {} without cached positions", it.seq, it.start_pos);
            }
        }
        for it in items {
            self.ensure_seq(it.seq, it.start_pos + 1)?;
        }
        let mut sts: Vec<(SeqId, SeqState)> = Vec::with_capacity(rows);
        for it in items {
            sts.push((it.seq, self.seqs.remove(&it.seq).context("glm5 sequence state")?));
        }
        let res = self.run_decode_batch_inner(&mut sts, items);
        for (seq, st) in sts {
            self.seqs.insert(seq, st);
        }
        res
    }

    fn run_decode_batch_inner(
        &mut self,
        sts: &mut [(SeqId, SeqState)],
        items: &[ForwardItem],
    ) -> Result<Vec<Vec<f32>>> {
        let w = self.devs.len();
        let rows = items.len();
        let n = self.cfg.hidden;
        let n_layers = self.cfg.n_layers;
        let prof = self.prof;
        let t0 = std::time::Instant::now();

        let tokens: Vec<u32> = items.iter().map(|it| it.tokens[0]).collect();
        let starts: Vec<usize> = items.iter().map(|it| it.start_pos).collect();
        let row_pos_u32: Vec<u32> = starts.iter().map(|&p| p as u32).collect();
        let row_seg_u32: Vec<u32> = (0..rows as u32).collect();
        let seg_len_u32 = vec![1u32; rows];
        let mla_rope = if self.cfg.mla.qk_rope > 0 {
            rope_rows(&starts, self.cfg.mla.qk_rope, self.cfg.rope_theta)
        } else {
            Vec::new()
        };
        let (idx_cos, idx_sin) = if self.cfg.idx_dim > 0 && self.cfg.mla.qk_rope > 0 {
            cs_rows(&self.idx_freqs, &starts)
        } else {
            (Vec::new(), Vec::new())
        };
        let tstride = self.table_stride.max(1);
        let mut table_pad = vec![0u32; rows * tstride];
        for (r, (_, st)) in sts.iter().enumerate() {
            let dst = &mut table_pad[r * tstride..(r + 1) * tstride];
            let copy = st.block_table.len().min(dst.len());
            dst[..copy].copy_from_slice(&st.block_table[..copy]);
        }
        let n_kda = self.cfg.n_kda_layers();
        let n_mla = self.cfg.n_mla_layers();
        let qk_rope = self.cfg.mla.qk_rope;

        for gi in 0..w {
            let (d, k, sc) = (&self.devs[gi], &self.tp.kernels[gi], &mut self.scs[gi]);
            let s = &d.s;
            s.memcpy_htod(&tokens, &mut sc.ids_in.slice_mut(0..rows))?;
            s.memcpy_htod(&row_seg_u32, &mut sc.seg_row0.slice_mut(0..rows))?;
            s.memcpy_htod(&seg_len_u32, &mut sc.seg_len.slice_mut(0..rows))?;
            if n_kda > 0 {
                let mut conv_ptrs = vec![0u64; n_kda * self.max_rows];
                let mut s_ptrs = vec![0u64; n_kda * self.max_rows];
                for (r, (_, st)) in sts.iter().enumerate() {
                    for (ki, ks) in st.kda[gi].iter().enumerate() {
                        conv_ptrs[ki * self.max_rows + r] = ks.conv.device_ptr(s).0;
                        s_ptrs[ki * self.max_rows + r] = ks.s.device_ptr(s).0;
                    }
                }
                s.memcpy_htod(&conv_ptrs, &mut sc.st_conv.slice_mut(0..conv_ptrs.len()))?;
                s.memcpy_htod(&s_ptrs, &mut sc.st_s.slice_mut(0..s_ptrs.len()))?;
            }
            if n_mla > 0 {
                if qk_rope > 0 {
                    s.memcpy_htod(&mla_rope, &mut sc.rope.slice_mut(0..rows * qk_rope))?;
                }
                s.memcpy_htod(&row_seg_u32, &mut sc.row_seg.slice_mut(0..rows))?;
                s.memcpy_htod(&row_pos_u32, &mut sc.row_pos.slice_mut(0..rows))?;
                s.memcpy_htod(&table_pad, &mut sc.tables.slice_mut(0..table_pad.len()))?;
                if !idx_cos.is_empty() {
                    s.memcpy_htod(&idx_cos, &mut sc.idx_cos.slice_mut(0..idx_cos.len()))?;
                    s.memcpy_htod(&idx_sin, &mut sc.idx_sin.slice_mut(0..idx_sin.len()))?;
                }
            }
            d.token_embd.gather(k, &mut sc.x, &sc.ids_in, rows as u32)?;
            for (r, it) in items.iter().enumerate() {
                for (off, flat) in &it.embed_overrides {
                    if *off == 0 && flat.len() >= n {
                        s.memcpy_htod(&flat[0..n], &mut sc.x.slice_mut(r * n..(r + 1) * n))?;
                    }
                }
            }
            let n32 = n as u32;
            let mut lb = s.launch_builder(&d.gk.embed_expand);
            lb.arg(&mut sc.res[0]).arg(&sc.x).arg(&n32);
            // SAFETY: `res[0]` holds `rows * 4 * n`, `x` `rows * n` floats.
            unsafe { lb.launch(cfg1((n32.div_ceil(256), rows as u32), 256)) }?;
        }

        let mut ph = [0f64; 4];
        let mut tl = std::time::Instant::now();
        let mut lap = |d: &DevW, slot: usize, on: bool| -> Result<()> {
            if on {
                d.s.synchronize()?;
                ph[slot] += tl.elapsed().as_secs_f64() * 1e3;
                tl = std::time::Instant::now();
            }
            Ok(())
        };

        let mut kda_i = 0usize;
        let mut mla_i = 0usize;
        for il in 0..n_layers {
            let is_kda = self.cfg.recurrent[il];
            let layer_is_tiered = self.devs.iter().all(|d| d.tiered_layers.get(il).copied().unwrap_or(false));
            let mut phase_a: Vec<(bool, bool, bool)> = if layer_is_tiered { Vec::with_capacity(w) } else { Vec::new() };
            for gi in 0..w {
                let c = &self.cfg;
                let _ = self.devs[gi].s.context().bind_to_thread();
                let d = &self.devs[gi];
                let k = &self.tp.kernels[gi];
                let sc = &mut self.scs[gi];
                let l = &d.layers[il];
                let eps = c.eps;
                let ctx = Ctx { c, d, k, start: 0, rows, table_stride: self.table_stride, score_cap: self.score_cap };
                if il == 0 && ctx.d.tiered_layers.first().copied().unwrap_or(false) {
                    Self::prefetch_tiered_layer(ctx.d, 0, &self.last_active_eids[gi][0], self.last_overflow[gi][0])?;
                }

                {
                    let (ra, _) = sc.res.split_at_mut(1);
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_a, &l.hc_attn, &ra[0], rows)?;
                    match self.hc_mode {
                        HcMode::Immediate => ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_a), rows, 0)?,
                        HcMode::Staggered if il == 0 => ctx.hc_pre(&mut sc.cur, &ra[0], None, rows, 0)?,
                        HcMode::Staggered => {
                            ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_f[(il + 1) % 2]), rows, 0)?;
                        }
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.attn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;

                let ok_xn = ctx.pre(&mut sc.a_xn, &sc.curn, n, rows)?;
                match &l.mixer {
                    MixerW::Kda(kw) => ctx.run_kda(sc, kw, kda_i, rows, self.max_rows, ok_xn)?,
                    MixerW::Mla(mw) => {
                        ctx.run_mla_batch(sc, mw, &mut self.mla_pools[gi][mla_i], sts, gi, mla_i, &starts, ok_xn)?;
                    }
                }
                lap(ctx.d, 1, prof && gi == 0)?;

                {
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut rb[0], &sc.mix_out, &ra[0], &sc.mix_a, rows)?;
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_f[il % 2], &l.hc_ffn, &rb[0], rows)?;
                    match self.hc_mode {
                        HcMode::Immediate => ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_f[il % 2]), rows, 0)?,
                        HcMode::Staggered => ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_a), rows, 0)?,
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.ffn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                let ok_xn = ctx.pre(&mut sc.a_xn, &sc.curn, n, rows)?;
                if layer_is_tiered {
                    phase_a.push(ctx.launch_tiered_moe_phase_a(
                        sc,
                        &l.ffn,
                        il,
                        &mut self.ar_ffn[gi],
                        gi == 0,
                        ok_xn,
                    )?);
                } else {
                    ctx.run_ffn(
                        sc,
                        &l.ffn,
                        il,
                        &mut self.ar_ffn[gi],
                        gi == 0,
                        ok_xn,
                        &mut self.hybrid,
                        &mut self.last_active_eids[gi][il],
                        &mut self.last_overflow[gi][il],
                    )?;
                    if next_tiered_layer_idx(&self.devs[gi].tiered_layers, il + 1) == Some(il + 1) {
                        Self::prefetch_tiered_layer(
                            &self.devs[gi],
                            il + 1,
                            &self.last_active_eids[gi][il + 1],
                            self.last_overflow[gi][il + 1],
                        )?;
                    }
                    lap(ctx.d, 2, prof && gi == 0)?;
                }
            }
            if layer_is_tiered {
                self.run_tiered_moe_phase_b_all_ranks(il, 0, rows, &phase_a)?;
                lap(&self.devs[0], 2, prof)?;
            }

            self.tp.all_reduce_sum(&mut self.ar_ffn, (rows * n) as u32)?;
            {
                let c = &self.cfg;
                for gi in 0..w {
                    let ctx = Ctx {
                        c,
                        d: &self.devs[gi],
                        k: &self.tp.kernels[gi],
                        start: 0,
                        rows,
                        table_stride: self.table_stride,
                        score_cap: self.score_cap,
                    };
                    let sc = &mut self.scs[gi];
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut ra[0], &self.ar_ffn[gi], &rb[0], &sc.mix_f[il % 2], rows)?;
                }
            }
            lap(&self.devs[0], 3, prof)?;
            if is_kda {
                kda_i += 1;
            } else {
                mla_i += 1;
            }
        }

        for (r, &start_r) in starts.iter().enumerate() {
            sts[r].1.len = start_r + 1;
        }
        if !items.iter().any(|it| it.need_logits) {
            for d in &self.devs {
                d.s.synchronize()?;
            }
            return Ok(Vec::new());
        }

        let c = &self.cfg;
        let ctx = Ctx {
            c,
            d: &self.devs[0],
            k: &self.tp.kernels[0],
            start: 0,
            rows,
            table_stride: self.table_stride,
            score_cap: self.score_cap,
        };
        let sc = &mut self.scs[0];
        match self.hc_head {
            HcHeadMode::Mean | HcHeadMode::Sum => {
                ctx.hc_pre(&mut sc.head, &sc.res[0], Some(&ctx.d.hc_head_mix), rows, 0)?;
            }
            HcHeadMode::Stream0 => ctx.hc_pre(&mut sc.head, &sc.res[0], None, rows, 0)?,
            HcHeadMode::LastMix => {
                ctx.hc_pre(&mut sc.head, &sc.res[0], Some(&sc.mix_f[(c.n_layers - 1) % 2]), rows, 0)?;
            }
        }
        ctx.k.rms_norm(&mut sc.headn, &sc.head, &ctx.d.output_norm, c.eps, rows as u32, n as u32)?;
        let ok_h = ctx.pre(&mut sc.a_xn, &sc.headn, n, rows)?;
        let lm = ctx.d.lm.as_ref().unwrap_or(&ctx.d.token_embd);
        ctx.mm(lm, &mut sc.logits, &sc.headn, &sc.a_xn, ok_h, rows)?;
        let out = ctx.s().clone_dtoh(&sc.logits.slice(0..rows * c.vocab))?;
        ctx.s().synchronize()?;
        if prof {
            eprintln!(
                "[glm5] decode batch of {rows} rows: {:.2} ms (hc+norm {:.2}, mixer {:.2}, ffn {:.2}, ar+post {:.2})",
                t0.elapsed().as_secs_f64() * 1e3,
                ph[0],
                ph[1],
                ph[2],
                ph[3]
            );
        }
        Ok(out
            .chunks_exact(c.vocab)
            .zip(items.iter())
            .filter(|(_, it)| it.need_logits)
            .map(|(row, _)| row.to_vec())
            .collect())
    }

    fn run_item(&mut self, it: &ForwardItem, tokens: &[u32], start: usize, want: Rows) -> Result<Vec<Vec<f32>>> {
        if let Some(st) = self.seqs.get_mut(&it.seq) {
            if start > st.len {
                bail!("glm5: sequence {} has {} cached positions, asked to continue at {start}", it.seq, st.len);
            }
            st.len = st.len.min(start);
        } else if start != 0 {
            bail!("glm5: sequence {} starts at {start} without cached positions", it.seq);
        }
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + self.max_rows).min(tokens.len());
            let last = end == tokens.len();
            let w = match want {
                Rows::All => Rows::All,
                Rows::Last if last => Rows::Last,
                _ => Rows::None,
            };
            let rows = self.run_chunk(it.seq, &tokens[off..end], start + off, off, &it.embed_overrides, w)?;
            out.extend(rows);
            off = end;
        }
        Ok(out)
    }
}

impl Backend for Glm5Backend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            num_kv_blocks: self.alloc.total,
            block_size: self.block_size,
            vocab: self.cfg.vocab,
            max_context: self.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let distinct = !items.iter().enumerate().any(|(i, a)| items[..i].iter().any(|b| b.seq == a.seq));
        if items.len() > 1 && items.len() <= self.max_rows && distinct && items.iter().all(|it| it.tokens.len() == 1) {
            return self.run_decode_batch(items);
        }
        let mut res = Vec::new();
        for it in items {
            ensure!(!it.tokens.is_empty(), "glm5: empty chunk");
            let want = if it.need_logits { Rows::Last } else { Rows::None };
            let mut rows = self.run_item(it, &it.tokens, it.start_pos, want)?;
            if it.need_logits {
                res.push(rows.pop().context("glm5: no logits row")?);
            }
        }
        Ok(res)
    }

    fn verify_draft(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let it = ForwardItem {
            seq,
            tokens: tokens.to_vec(),
            start_pos,
            block_table: block_table.to_vec(),
            need_logits: true,
            embed_overrides: vec![],
        };
        self.run_item(&it, tokens, start_pos, Rows::All)
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("GLM-5.3-Flash is a chat/completion model; use /v1/chat/completions")
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        if let Some(st) = self.seqs.get_mut(&seq) {
            st.len = st.len.min(new_computed_len);
        }
    }

    fn release(&mut self, seq: SeqId) {
        if let Some(mut st) = self.seqs.remove(&seq) {
            if self.cfg.n_mla_layers() > 0 {
                self.alloc.release(&mut st.block_table);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn glm5_meta(n_layers: usize, n_nextn: usize, kv_pattern: impl Fn(usize) -> u32) -> HashMap<String, Value> {
        let a = "glm5-next";
        let n_blocks = n_layers + n_nextn;
        let mut m = HashMap::new();
        m.insert("general.architecture".into(), Value::String(a.into()));
        m.insert(format!("{a}.block_count"), Value::U32(n_blocks as u32));
        if n_nextn > 0 {
            m.insert(format!("{a}.nextn_predict_layers"), Value::U32(n_nextn as u32));
        }
        m.insert(format!("{a}.context_length"), Value::U32(1_048_576));
        m.insert(format!("{a}.embedding_length"), Value::U32(4096));
        m.insert(format!("{a}.feed_forward_length"), Value::U32(12288));
        m.insert(format!("{a}.attention.head_count"), Value::U32(64));
        m.insert(
            format!("{a}.attention.head_count_kv"),
            Value::Array((0..n_blocks).map(|i| Value::U32(kv_pattern(i))).collect()),
        );
        m.insert(format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(1e-5));
        m.insert(format!("{a}.attention.layer_norm_epsilon"), Value::F32(1e-6));
        m.insert(format!("{a}.expert_count"), Value::U32(288));
        m.insert(format!("{a}.expert_used_count"), Value::U32(8));
        m.insert(format!("{a}.expert_group_count"), Value::U32(1));
        m.insert(format!("{a}.expert_group_used_count"), Value::U32(1));
        m.insert(format!("{a}.expert_gating_func"), Value::U32(2));
        m.insert(format!("{a}.vocab_size"), Value::U32(154_880));
        m.insert(format!("{a}.ssm.conv_kernel"), Value::U32(4));
        m.insert(format!("{a}.kda.head_dim"), Value::U32(128));
        m.insert(format!("{a}.kda.gate_lower_bound"), Value::F32(-5.0));
        m.insert(format!("{a}.attention.q_lora_rank"), Value::U32(1536));
        m.insert(format!("{a}.attention.kv_lora_rank"), Value::U32(512));
        m.insert(format!("{a}.rope.dimension_count"), Value::U32(0));
        m.insert(format!("{a}.attention.key_length"), Value::U32(512));
        m.insert(format!("{a}.attention.value_length"), Value::U32(512));
        m.insert(format!("{a}.attention.key_length_mla"), Value::U32(256));
        m.insert(format!("{a}.attention.value_length_mla"), Value::U32(256));
        m.insert(format!("{a}.attention.indexer.head_count"), Value::U32(32));
        m.insert(format!("{a}.attention.indexer.key_length"), Value::U32(128));
        m.insert(format!("{a}.attention.indexer.top_k"), Value::U32(2048));
        m.insert(format!("{a}.attention.indexer.kpool"), Value::U32(4));
        m.insert(format!("{a}.attention.indexer.kpool_select_tail"), Value::Bool(true));
        m.insert(
            format!("{a}.attention.indexer.types"),
            Value::Array((0..n_blocks).map(|_| Value::Bool(true)).collect()),
        );
        m.insert(format!("{a}.hyper_connection.count"), Value::U32(4));
        m.insert(format!("{a}.hyper_connection.sinkhorn_iterations"), Value::U32(20));
        m.insert(format!("{a}.hyper_connection.epsilon"), Value::F32(1e-6));
        m.insert(format!("{a}.leading_dense_block_count"), Value::U32(3));
        m.insert(format!("{a}.expert_feed_forward_length"), Value::U32(2048));
        m.insert(format!("{a}.expert_shared_count"), Value::U32(1));
        m.insert(format!("{a}.expert_weights_scale"), Value::F32(2.5));
        m.insert(format!("{a}.expert_weights_norm"), Value::Bool(true));
        m.insert(format!("{a}.swiglu_clamp_exp"), Value::Array((0..n_blocks).map(|_| Value::F32(10.0)).collect()));
        m.insert(format!("{a}.swiglu_clamp_shexp"), Value::Array((0..n_blocks).map(|_| Value::F32(10.0)).collect()));
        m
    }

    #[test]
    fn glm5_config_matches_real_gguf_header() {
        let g = Gguf::new_in_memory(glm5_meta(45, 0, |i| if (i + 1) % 4 == 0 { 1 } else { 0 }));
        let c = Glm5Config::from_gguf(&g).unwrap();
        assert_eq!(c.n_layers, 45);
        assert_eq!(c.n_nextn, 0);
        assert_eq!(c.max_context, 1_048_576);
        assert_eq!(c.hidden, 4096);
        assert_eq!(c.n_ff_dense, 12288);
        assert_eq!(c.n_heads, 64);
        assert_eq!(c.d_inner(), 64 * 128);
        assert!((c.eps - 1e-5).abs() < 1e-9);
        assert_eq!(c.vocab, 154_880);
        assert_eq!(c.d_conv, 4);
        assert_eq!(c.kda_dim, 128);
        assert!((c.lower_bound - (-5.0)).abs() < 1e-6);
        assert_eq!(c.q_lora, 1536);
        assert_eq!(c.mla.kv_lora, 512);
        assert_eq!(c.mla.qk_rope, 0, "NoPE when rope.dimension_count=0");
        assert_eq!(c.mla.qk_nope, 256);
        assert_eq!(c.mla.q_head(), 256);
        assert_eq!(c.mla.row(), 512);
        assert_eq!(c.mla.v_dim, 256);
        assert!(c.mla.kernel_supported(), "shared MLA kernels support NoPE kv_lora=512 / qk_rope=0 / 4-aligned nope");
        assert!(rope_freqs(c.mla.qk_rope, c.rope_theta).is_empty());
        assert!(rope_rows(&[0, 1], c.mla.qk_rope, c.rope_theta).is_empty());
        assert_eq!(c.idx_heads, 32);
        assert_eq!(c.idx_dim, 128);
        assert_eq!(c.idx_top_k, 2048);
        assert_eq!(c.idx_kpool, 4);
        assert!(c.idx_kpool_select_tail);
        assert_eq!(c.idx_types.len(), 45);
        assert!(c.idx_types.iter().all(|&b| b));
        assert_eq!(c.hc, 4);
        assert_eq!(c.sinkhorn, 20);
        assert!((c.hc_eps - 1e-6).abs() < 1e-9);
        assert_eq!(c.n_dense_layers(), 3);
        assert_eq!(c.n_moe_layers(), 42);
        assert_eq!(c.n_ff_exp, 2048);
        assert_eq!(c.n_ff_shared, 2048);
        assert_eq!(c.n_experts, 288);
        assert_eq!(c.top_k, 8);
        assert_eq!(c.n_shared, 1);
        assert_eq!(c.n_groups, 1);
        assert_eq!(c.groups_used, 1);
        assert_eq!(c.gating_func, 2);
        assert!((c.weights_scale - 2.5).abs() < 1e-6);
        assert!(c.norm_weights);
        assert_eq!(c.clamp_exp.len(), 45);
        assert_eq!(c.clamp_shared.len(), 45);
        assert!(c.clamp_exp.iter().all(|&v| (v - 10.0).abs() < 1e-6));
        assert!(c.clamp_shared.iter().all(|&v| (v - 10.0).abs() < 1e-6));
        assert_eq!(c.n_kda_layers(), 34);
        assert_eq!(c.n_mla_layers(), 11);
    }

    #[test]
    fn glm5_config_from_gguf_45l_plus_mtp() {
        let g = Gguf::new_in_memory(glm5_meta(45, 1, |i| if i < 45 && (i + 1) % 4 == 0 { 1 } else { 0 }));
        let c = Glm5Config::from_gguf(&g).unwrap();
        assert_eq!(c.n_layers, 45, "MTP/nextn block excluded from main stack");
        assert_eq!(c.n_nextn, 1);
        assert_eq!(c.n_kda_layers(), 34);
        assert_eq!(c.n_mla_layers(), 11);
        assert_eq!(c.n_dense_layers(), 3);
        assert_eq!(c.n_moe_layers(), 42);
        assert_eq!(c.n_experts, 288);
        assert_eq!(c.top_k, 8);
        assert_eq!(c.n_shared, 1);
        assert_eq!(c.hc, 4);
        assert_eq!(c.d_inner(), 64 * 128);
        for i in 0..45 {
            assert_eq!(!c.recurrent[i], (i + 1) % 4 == 0, "layer {i}");
        }
        assert_eq!(c.mla_index(3), Some(0));
        assert_eq!(c.mla_index(43), Some(10));
        assert_eq!(c.kda_index(0), Some(0));
        assert_eq!(c.kda_index(4), Some(3));
    }

    #[test]
    fn glm5_config_scalar_swiglu_clamp_and_legacy_mla() {
        let mut meta = glm5_meta(8, 0, |i| if (i + 1) % 4 == 0 { 1 } else { 0 });
        meta.insert("glm5-next.swiglu_clamp_exp".into(), Value::F32(7.5));
        meta.insert("glm5-next.swiglu_clamp_shexp".into(), Value::F32(5.0));
        meta.insert("glm5-next.rope.dimension_count".into(), Value::U32(64));
        meta.insert("glm5-next.attention.key_length_mla".into(), Value::U32(192));
        meta.insert("glm5-next.attention.value_length_mla".into(), Value::U32(128));
        let c = Glm5Config::from_gguf(&Gguf::new_in_memory(meta)).unwrap();
        assert_eq!(c.clamp_exp, vec![7.5; 8]);
        assert_eq!(c.clamp_shared, vec![5.0; 8]);
        assert!(c.mla.kernel_supported());
    }

    #[test]
    fn glm5_config_recurrent_layers_override() {
        let mut meta = glm5_meta(8, 0, |_| 1);
        meta.insert(
            "glm5-next.attention.recurrent_layers".into(),
            Value::Array((0..8).map(|i| Value::Bool(i % 2 == 0)).collect()),
        );
        let c = Glm5Config::from_gguf(&Gguf::new_in_memory(meta)).unwrap();
        assert_eq!(c.n_kda_layers(), 4);
        assert_eq!(c.n_mla_layers(), 4);
        assert!(c.recurrent[0] && !c.recurrent[1]);
    }

    #[test]
    fn glm5_supports_i8_moe_gating() {
        if crate::w4_marlin::W4MarlinKernels::i8tc_enabled() {
            assert!(supports_i8_moe(GgmlType::Q2K, 4096));
            assert!(supports_i8_moe(GgmlType::Q2K, 2048));
            assert!(supports_i8_moe(GgmlType::Q4K, 4096));
            assert!(supports_i8_moe(GgmlType::Q8_0, 2048));
            assert!(!supports_i8_moe(GgmlType::F32, 4096));
            assert!(!supports_i8_moe(GgmlType::Q4K, 300));
            assert!(i8_expert_bytes(GgmlType::Q2K, 4096, 2048, 72) > 0);
            assert!(i8_expert_bytes(GgmlType::Q4K, 4096, 2048, 72) > 0);
        }
        assert_eq!(i8_expert_bytes(GgmlType::F32, 4096, 2048, 72), 0);
    }

    #[test]
    fn glm5_scratch_estimate_covers_dominant_buffers() {
        let g = Gguf::new_in_memory(glm5_meta(45, 0, |i| if (i + 1) % 4 == 0 { 1 } else { 0 }));
        let c = Glm5Config::from_gguf(&g).unwrap();
        let r = 64usize;
        let est = estimate_glm5_scratch_bytes(&c, 1536, 128, 2048, 12288, r, 4098, 256);
        let dominant = (r * c.vocab * 4 + r * c.hc * c.hidden * 12 + r * c.top_k * 2048 * 8 + r * 12288 * 12) as u64
            + (128u64 << 20);
        assert!(est > dominant, "est={est} dominant={dominant}");
        assert!(est > (128u64 << 20) && est < (4u64 << 30), "unexpected est={} MiB", est >> 20);
    }

    #[test]
    fn glm5_route_sigmoid_host_groups_and_ep_mask() {
        let n_exp = 288usize;
        let mut logits = vec![-4.0f32; n_exp];
        let bias = vec![0.0f32; n_exp];
        for &e in &[5usize, 10, 72, 100, 144, 200, 250, 287] {
            logits[e] = 2.0 + (e as f32) * 1e-3;
        }
        let mut ids = Vec::new();
        let mut wts = Vec::new();
        route_sigmoid_host(&logits, &bias, 1, n_exp, 8, 8, 4, true, 2.5, 0, 144, &mut ids, &mut wts);
        assert_eq!(ids.len(), 8);
        let kept: usize = ids.iter().zip(&wts).filter(|(_, &w)| w > 0.0).count();
        let zeroed: usize = ids.iter().zip(&wts).filter(|(&e, &w)| e as usize >= 144 && w == 0.0).count();
        assert!(kept > 0 && zeroed > 0, "expected EP split: kept={kept} zeroed={zeroed}");
        let total: f32 = wts.iter().sum();
        assert!(total > 0.0 && total <= 2.5 + 1e-4, "total={total}");
    }

    #[test]
    fn order_active_eids_orders_misses_and_clears_counts() {
        let mut counts = vec![0usize; 16];
        // Resident hits: 2 (x1), 7 (x2).
        // Cold misses: 9 (x1, prev), 4 (x3), 5 (x1, not prev), 1 (x1, prev).
        let active = [9, 4, 2, 4, 7, 5, 4, 7, 1, 99];
        let prev = [1, 9];
        let ordered = order_active_eids_for_fetch(&active, &prev, 1024, |e| e == 2 || e == 7, &mut counts);
        // Hits stay first in first-seen order (2, 7); misses ordered by (count desc, prev desc, eid asc).
        assert_eq!(ordered, vec![2, 7, 4, 1, 9, 5]);
        assert!(counts.iter().all(|&c| c == 0));

        // While gpu_only=true, HybridShareController preserves LocalMaxxer default policy values.
        let hybrid = HybridShareController::new(24.0, 1.0, true);
        let mut policy = TieredSlotPolicy::default();
        hybrid.apply_to_policy(&mut policy);
        assert!(policy.gpu_only);
        assert_eq!(policy.decay, TieredSlotPolicy::default().decay);
        assert_eq!(policy.margin, TieredSlotPolicy::default().margin);
        assert_eq!(dynamic_eviction_params(0.0, 24.0), (0.0, 0.70));
    }

    #[test]
    fn glm5_cpu_swiglu_matches_ling_clamp_modes() {
        let mut g_pos = vec![10.0f32, -2.0];
        let u_pos = vec![12.0f32, -12.0];
        glm5_cpu_swiglu_inplace(&mut g_pos, &u_pos, 5.0);
        // Positive limit matches ling_swiglu_f32: min(silu(g), limit) * clamp(u, -limit, limit).
        let s1 = -2.0f32 / (1.0 + 2.0f32.exp());
        assert!((g_pos[0] - 5.0 * 5.0).abs() < 1e-5);
        assert!((g_pos[1] - s1 * (-5.0)).abs() < 1e-5);

        let mut g_zero = vec![3.0f32];
        glm5_cpu_swiglu_inplace(&mut g_zero, &[2.0], 0.0);
        let ref_val = (3.0f32 / (1.0 + (-3.0f32).exp())) * 2.0;
        assert!((g_zero[0] - ref_val).abs() < 1e-5);
    }
}
