//! Tencent Hy4.1-Flash (`hy_v4_flash` / `hy-v4-flash`) CUDA backend.
//!
//! Architecture summary (220B total = 155.5B backbone + 63.5B Engram table, 12B active):
//! - **42 transformer layers** (any trailing `nextn_predict_layers` MTP blocks are skipped cleanly on load):
//!   - **12 global sparse IndexPool MLA layers** + **30 SWA-512 sliding-window MLA layers** (parsed dynamically
//!     from `attention.sliding_window_pattern` / `attention.indexer.types` / `attention.sliding_window`).
//!   - **1 leading dense FFN layer** + **41 LatentMoE layers** (512 routed experts, top-16 + 1 shared expert),
//!     supporting optional `ffn_routed_down` / `ffn_routed_up` (/ `ffn_routed_norm`) latent projections and
//!     falling back cleanly to direct expert input/output when absent.
//!   - **Identity Hyper-Connections (iHC)**: `hc_attn_*`, `hc_ffn_*`, and optional `hc_head_*` (`hc_head_read.weight`
//!     or `hc_head_fn`/`base`/`scale`).
//!   - **Zero-VRAM host-mmap Engram table** (`per_layer_token_embd.weight` via `Arc<Gguf>`, mirroring `dsv4.rs`
//!     `EngramShard::Host` + `engram_use_host`).
//!
//! Execution reuses the unified infrastructure directly:
//! - [`UnifiedMoeLayer`] (`from_resident` single-copy direct-from-GGUF, and `from_tiered_pinned_sharded` with
//!   [`PinnedPlane::zeros`] zero-copy sharding).
//! - [`crate::w4_marlin::W4MarlinKernels::supports_i8_moe`] + [`crate::w4_marlin::I8MoeKernels`]
//!   (`launch_m1` at `M=1`, `launch_grouped` at `M>=2`; `n_experts == 512` is within the `<= 512` bound).
//! - Multi-GPU expert parallelism (EP) via [`TpGroup`] with `std::thread::scope` parallel rank load and
//!   `cuCtxSetCurrent`. Zero env vars are required for automatic `Resident` ↔ `Tiered` placement.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::sys as cu;
use cudarc::driver::{CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::mla::{BlockAllocator, MlaDims, MlaKernels, MlaPool, MlaProj, MlaProjBf16, MlaStep, MlaWeights};
use crate::ptx::{Kernels, KERNELS_PTX, KERNELS_PTX_SM80};
use crate::quant::{load_f32_vec, load_opt_f32_vec, upload_padded, IsqMode, QuantWeight};
use crate::tp::{TpEventBarrier, TpGroup};
use crate::unified_moe::{PinnedPlane, SlotTracker, TieredSlotPolicy, UnifiedI8Matrix, UnifiedMoeLayer};
use crate::w4_marlin::{
    is_native_iq2xxs_moe, native_iq2xxs_enabled, CanonicalLinear, I8MoeKernels, I8tcKind, Iq2XxsNativeKernels,
    W4MarlinKernels,
};

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------

/// Engram (n-gram hash table) metadata parsed from `ple.*` / `engram.*` GGUF keys.
#[derive(Debug, Clone)]
pub struct EngramCfg {
    pub layers: Vec<usize>,
    pub ngram: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub mult: Vec<u64>,
    pub offsets: Vec<u64>,
    pub primes: Vec<u64>,
    pub pad_id: usize,
    pub token_map: Vec<i64>,
    /// Optional external Engram table filename from `ple.file` (e.g. `Hy4.1-flash-Engram-BF16.gguf`).
    pub file: Option<String>,
}

const DEAD: i64 = -1;

impl EngramCfg {
    pub fn n_cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }

    pub fn index_of(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|&l| l == layer)
    }

    fn cid(&self, t: u32) -> i64 {
        self.token_map.get(t as usize).copied().unwrap_or(DEAD)
    }

    pub fn is_valid(&self, tok: u32) -> bool {
        self.cid(tok) != DEAD
    }

    /// Table rows `[n_cols]` of the token at position `p` of history `h` for Engram module `e`.
    /// Matches llama.cpp PR #32517 `engram_hash`: each history slot falls back to `pad` independently
    /// (a dead/missing history token does NOT latch later positions to `pad`).
    pub fn rows(&self, e: usize, h: &[u32], p: usize) -> Vec<usize> {
        let n_cols = self.n_cols();
        let mult = &self.mult[e * self.ngram..];
        let primes = &self.primes[e * n_cols..];
        let offs = &self.offsets[e * n_cols..];
        let pad = self.token_map[self.pad_id] as u64;
        let mut toks = vec![0u64; self.ngram];
        let c0 = self.cid(h[p]);
        toks[0] = if c0 == DEAD { pad } else { c0 as u64 };
        for s in 1..self.ngram {
            let c = if p < s { DEAD } else { self.cid(h[p - s]) };
            toks[s] = if c == DEAD { pad } else { c as u64 };
        }
        let mut rolling = toks[0].wrapping_mul(mult[0]);
        let mut out = vec![0usize; n_cols];
        for o in 1..self.ngram {
            rolling ^= toks[o].wrapping_mul(mult[o]);
            for hh in 0..self.heads {
                let col = (o - 1) * self.heads + hh;
                out[col] = (rolling % primes[col] + offs[col]) as usize;
            }
        }
        out
    }
}

/// Parsed configuration for Tencent Hy4.1-Flash (`hy_v4_flash` / `hy-v4-flash`).
#[derive(Debug, Clone)]
pub struct Hy4Config {
    pub hidden: usize,
    /// Backbone transformer layers (`block_count - nextn_predict_layers`).
    pub n_layers: usize,
    /// Optional NextN / MTP blocks skipped when loading the main stack.
    pub n_nextn: usize,
    pub vocab: usize,
    pub max_context: usize,
    pub eps: f32,
    pub hc: usize,
    pub sinkhorn: usize,
    pub hc_eps: f32,
    pub n_head: usize,
    /// Per-layer query head counts (`attention.head_count` array; e.g. 32 on global layers, 64 on SWA layers).
    pub n_heads: Vec<usize>,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub key_dim_mla: usize,
    pub value_dim_mla: usize,
    pub rope_dim: usize,
    pub rope_sections: Vec<usize>,
    pub kv_lora: usize,
    pub q_lora: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub hc_magnitude: f32,
    pub window: usize,
    /// `true` = SWA sliding-window MLA layer, `false` = global sparse IndexPool MLA layer.
    pub swa_pattern: Vec<bool>,
    /// Compression ratio per layer (`0` for SWA-only layers, `>= 1` for IndexPool layers).
    pub ratios: Vec<usize>,
    /// KV / compressor source layer per layer (`-1` for SWA-only layers).
    pub kv_src: Vec<i32>,
    /// Indexer top-k source layer per layer (`-1` for SWA-only layers).
    pub topk_src: Vec<i32>,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub idx_kpool: usize,
    pub idx_kpool_select_tail: bool,
    pub base: f64,
    pub swa_base: f64,
    pub comp_base: f64,
    pub yarn_factor: f64,
    pub orig_ctx: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub leading_dense: usize,
    /// `true` = dense SwiGLU FFN layer, `false` = (Latent)MoE layer.
    pub is_dense: Vec<bool>,
    pub n_ff_dense: Vec<usize>,
    pub n_experts: usize,
    pub n_used: usize,
    pub n_shared: usize,
    pub n_groups: usize,
    pub groups_used: usize,
    /// `4` = sqrt-softplus (`dsv4_route_f32`), `2` = sigmoid (`ling_route_f32`).
    pub gating_func: u64,
    /// Optional LatentMoE inner dimension (`0` when experts operate directly on `hidden`).
    pub latent_dim: usize,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub swiglu_clamp: f32,
    /// Per-layer SwiGLU clamp (`swiglu_clamp_exp` array when provided).
    pub swiglu_clamp_per_layer: Vec<f32>,
    pub engram: Option<EngramCfg>,
}

fn val_as_i64(v: &Value) -> Option<i64> {
    match *v {
        Value::I8(x) => Some(x as i64),
        Value::I16(x) => Some(x as i64),
        Value::I32(x) => Some(x as i64),
        Value::I64(x) => Some(x),
        Value::U8(x) => Some(x as i64),
        Value::U16(x) => Some(x as i64),
        Value::U32(x) => Some(x as i64),
        Value::U64(x) => i64::try_from(x).ok(),
        _ => None,
    }
}

fn arr_u64(g: &Gguf, k: &str) -> Vec<u64> {
    match g.arch_key(k) {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).collect(),
        _ => Vec::new(),
    }
}

fn arr_bool(g: &Gguf, k: &str) -> Vec<bool> {
    match g.arch_key(k) {
        Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
        _ => Vec::new(),
    }
}

fn per_layer_u64(g: &Gguf, k: &str, n: usize) -> Vec<usize> {
    match g.arch_key(k) {
        Some(Value::Array(a)) => a.iter().take(n).map(|v| v.as_u64().unwrap_or(0) as usize).collect(),
        Some(v) => vec![v.as_u64().unwrap_or(0) as usize; n],
        None => vec![0; n],
    }
}

fn per_layer_f32(g: &Gguf, k: &str, n: usize) -> Option<Vec<f32>> {
    match g.arch_key(k) {
        Some(Value::Array(a)) if !a.is_empty() => {
            let mut out: Vec<f32> = a.iter().take(n).map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
            let last = *out.last().unwrap_or(&0.0);
            out.resize(n, last);
            Some(out)
        }
        Some(v) => v.as_f64().map(|x| vec![x as f32; n]),
        _ => None,
    }
}

fn is_hy4_arch(arch: &str) -> bool {
    matches!(arch.to_ascii_lowercase().as_str(), "hy_v4_flash" | "hy-v4-flash")
}

impl Hy4Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(is_hy4_arch(arch), "not a hy_v4_flash GGUF (architecture {arch:?})");
        let gu = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let gf = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let first_nonzero = |k: &str| match g.arch_key(k) {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0),
            Some(v) => v.as_u64(),
            None => None,
        };

        let hidden = gu("embedding_length").context("hy_v4_flash: embedding_length")? as usize;
        let block_count = gu("block_count").context("hy_v4_flash: block_count")? as usize;
        let n_nextn = gu("nextn_predict_layers").unwrap_or(0) as usize;
        ensure!(
            block_count > n_nextn,
            "hy_v4_flash: block_count ({block_count}) must exceed nextn_predict_layers ({n_nextn})"
        );
        let n_layers = block_count - n_nextn;

        let n_heads = per_layer_u64(g, "attention.head_count", n_layers);
        ensure!(
            n_heads.len() == n_layers && n_heads.iter().all(|&h| h > 0),
            "hy_v4_flash: attention.head_count must supply positive counts for all {n_layers} layers (got {n_heads:?})"
        );
        let n_head = n_heads.iter().copied().max().context("hy_v4_flash: attention.head_count")?;
        let n_head_kv = gu("attention.head_count_kv").unwrap_or(1) as usize;
        let kv_lora = gu("attention.kv_lora_rank").unwrap_or(0) as usize;
        let q_lora = gu("attention.q_lora_rank").unwrap_or(0) as usize;
        let rope_dim = gu("rope.dimension_count").unwrap_or(64) as usize;
        let rope_sections: Vec<usize> = arr_u64(g, "rope.dimension_sections").into_iter().map(|v| v as usize).collect();
        let head_dim = gu("attention.key_length")
            .or_else(|| (kv_lora > 0).then_some((kv_lora + rope_dim) as u64))
            .unwrap_or((hidden / n_head.max(1)) as u64) as usize;
        let value_dim = gu("attention.value_length").unwrap_or(head_dim as u64) as usize;
        let key_dim_mla = gu("attention.key_length_mla").unwrap_or(0) as usize;
        let value_dim_mla = gu("attention.value_length_mla").unwrap_or(0) as usize;
        ensure!(head_dim > 0 && rope_dim <= head_dim, "hy_v4_flash: invalid head_dim={head_dim} / rope_dim={rope_dim}");

        let hc = gu("hyper_connection.count").unwrap_or(4) as usize;
        ensure!(hc == 4, "hy_v4_flash: only 4 hyper-connection streams are supported (got {hc})");
        let hc_magnitude = gf("hyper_connection.magnitude").unwrap_or(2.0) as f32;

        let window = gu("attention.sliding_window").unwrap_or(512) as usize;
        let swa_meta = arr_bool(g, "attention.sliding_window_pattern");
        let idx_types = arr_bool(g, "attention.indexer.types");
        let idx_kpool = gu("attention.indexer.kpool").unwrap_or(0) as usize;
        let idx_kpool_select_tail =
            g.arch_key("attention.indexer.kpool_select_tail").and_then(Value::as_bool).unwrap_or(false);
        let mut ratios: Vec<usize> =
            arr_u64(g, "attention.compress_ratios").into_iter().take(n_layers).map(|v| v as usize).collect();

        let swa_pattern: Vec<bool> = (0..n_layers)
            .map(|i| {
                if swa_meta.len() >= n_layers {
                    swa_meta[i] && window > 0
                } else if idx_types.len() >= n_layers {
                    window > 0 && !idx_types[i]
                } else if ratios.len() >= n_layers {
                    window > 0 && ratios[i] == 0
                } else {
                    window > 0
                }
            })
            .collect();

        if ratios.len() < n_layers {
            let default_ratio = ratios.iter().copied().find(|&r| r > 0).unwrap_or_else(|| idx_kpool.max(1));
            ratios = (0..n_layers).map(|i| if swa_pattern[i] { 0 } else { default_ratio }).collect();
        } else {
            let fallback_ratio = idx_kpool.max(1);
            for i in 0..n_layers {
                if swa_pattern[i] {
                    ratios[i] = 0;
                } else if ratios[i] == 0 {
                    ratios[i] = fallback_ratio;
                }
            }
        }

        let kv_list: Vec<usize> = arr_u64(g, "attention.kv_source_layers").into_iter().map(|v| v as usize).collect();
        let idx_list: Vec<usize> =
            arr_u64(g, "attention.indexer.source_layers").into_iter().map(|v| v as usize).collect();
        let mut kv_src = vec![-1i32; n_layers];
        let mut topk_src = vec![-1i32; n_layers];
        if !kv_list.is_empty() && !idx_list.is_empty() {
            let (mut last_kv, mut last_idx) = (-1i32, -1i32);
            for il in 0..n_layers {
                let ratio = ratios[il];
                let is_kv = kv_list.contains(&il);
                let is_idx = idx_list.contains(&il);
                ensure!(!((is_kv || is_idx) && ratio == 0), "hy_v4_flash: source layer {il} has compress ratio 0");
                if is_kv {
                    last_kv = il as i32;
                }
                if is_idx {
                    last_idx = il as i32;
                }
                if ratio == 0 {
                    continue;
                }
                ensure!(
                    last_kv >= 0
                        && last_idx >= last_kv
                        && ratios[last_kv as usize] == ratio
                        && ratios[last_idx as usize] == ratio,
                    "hy_v4_flash: layer {il}: ratio {ratio} without matching kv/index source"
                );
                kv_src[il] = last_kv;
                topk_src[il] = last_idx;
            }
        } else {
            for il in 0..n_layers {
                if !swa_pattern[il] {
                    kv_src[il] = il as i32;
                    topk_src[il] = il as i32;
                }
            }
        }

        let has_index_pool = swa_pattern.iter().any(|&s| !s);
        let idx_heads = gu("attention.indexer.head_count").unwrap_or(if has_index_pool { 1 } else { 0 }) as usize;
        let idx_dim = gu("attention.indexer.key_length").unwrap_or(if has_index_pool { 128 } else { 0 }) as usize;
        let idx_top_k = gu("attention.indexer.top_k").unwrap_or(if has_index_pool { 2048 } else { 0 }) as usize;
        if has_index_pool {
            ensure!(rope_dim <= idx_dim, "hy_v4_flash: rope_dim ({rope_dim}) > idx_dim ({idx_dim})");
        }

        let o_groups = gu("attention.output_group_count").unwrap_or(1).max(1) as usize;
        let o_lora = gu("attention.output_lora_rank").unwrap_or(0) as usize;
        for (il, &nh) in n_heads.iter().enumerate() {
            ensure!(
                nh.is_multiple_of(o_groups),
                "hy_v4_flash: layer {il} n_head ({nh}) not divisible by o_groups ({o_groups})"
            );
        }

        let leading_dense = gu("leading_dense_block_count").unwrap_or(0) as usize;
        let n_ff_dense = per_layer_u64(g, "feed_forward_length", n_layers);
        let expert_ff = per_layer_u64(g, "expert_feed_forward_length", n_layers);
        let n_experts = gu("expert_count").unwrap_or(0) as usize;
        let n_used = first_nonzero("expert_used_count").unwrap_or(0) as usize;
        let n_shared = gu("expert_shared_count").unwrap_or(0) as usize;
        let n_groups = gu("expert_group_count").unwrap_or(1).max(1) as usize;
        let groups_used = gu("expert_group_used_count").unwrap_or(1).max(1) as usize;
        let gating_func = gu("expert_gating_func").unwrap_or(4);
        ensure!(
            gating_func == 4 || gating_func == 2,
            "hy_v4_flash: unsupported expert_gating_func={gating_func} (expected 4=sqrt-softplus or 2=sigmoid)"
        );

        let is_dense: Vec<bool> = (0..n_layers)
            .map(|i| {
                if i < leading_dense {
                    true
                } else if expert_ff[i] > 0 && n_experts > 0 {
                    false
                } else {
                    n_ff_dense[i] > 0 || n_experts == 0
                }
            })
            .collect();

        let latent_dim = gu("expert_latent_length")
            .or_else(|| gu("expert_latent_size"))
            .or_else(|| gu("moe_latent_size"))
            .or_else(|| {
                (0..n_layers).find_map(|il| {
                    g.tensor(&format!("blk.{il}.ffn_routed_down.weight")).ok().and_then(|t| t.dims.get(1).copied())
                })
            })
            .unwrap_or(0) as usize;

        let rope_base = gf("rope.freq_base").unwrap_or(10000.0);
        let swa_base = gf("rope.freq_base_swa").unwrap_or(rope_base);
        let swiglu_clamp_per_layer = per_layer_f32(g, "swiglu_clamp", n_layers)
            .or_else(|| per_layer_f32(g, "swiglu_clamp_exp", n_layers))
            .or_else(|| per_layer_f32(g, "ffn_clamp_threshold", n_layers))
            .unwrap_or_else(|| vec![0.0; n_layers]);
        let swiglu_clamp = swiglu_clamp_per_layer.iter().copied().find(|&x| x != 0.0).unwrap_or(0.0);

        let vocab = gu("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64))
            .context("hy_v4_flash: vocab_size")? as usize;

        let ple_layers: Vec<usize> = arr_u64(g, "ple.layers").into_iter().map(|v| v as usize).collect();
        let engram = if ple_layers.is_empty() {
            None
        } else {
            let ngram = gu("ple.ngram_size").context("hy_v4_flash: ple.ngram_size")? as usize;
            let heads = gu("ple.heads_per_ngram").context("hy_v4_flash: ple.heads_per_ngram")? as usize;
            let token_map: Vec<i64> = match g.arch_key("engram.token_map") {
                Some(Value::Array(a)) => a.iter().filter_map(val_as_i64).collect(),
                _ => Vec::new(),
            };
            let file = g.arch_key("ple.file").and_then(Value::as_str).map(str::to_string);
            let e = EngramCfg {
                layers: ple_layers,
                ngram,
                heads,
                head_dim: gu("embedding_length_per_layer_input")
                    .context("hy_v4_flash: embedding_length_per_layer_input")? as usize,
                mult: arr_u64(g, "ple.layer_multipliers"),
                offsets: arr_u64(g, "ple.head_offsets"),
                primes: arr_u64(g, "ple.head_vocab_sizes"),
                pad_id: gu("engram.pad_token_id").context("hy_v4_flash: engram.pad_token_id")? as usize,
                token_map,
                file,
            };
            let ne = e.layers.len();
            ensure!(
                ngram >= 2
                    && e.mult.len() == ne * ngram
                    && e.primes.len() == ne * e.n_cols()
                    && e.offsets.len() == ne * e.n_cols()
                    && e.primes.iter().all(|&p| p >= 2)
                    && e.pad_id < e.token_map.len(),
                "hy_v4_flash: engram metadata is inconsistent"
            );
            ensure!(
                g.has_tensor("per_layer_token_embd.weight") || e.file.is_some(),
                "hy_v4_flash: Engram table `per_layer_token_embd.weight` is missing and `ple.file` is not set"
            );
            Some(e)
        };

        let cfg = Self {
            hidden,
            n_layers,
            n_nextn,
            vocab,
            max_context: gu("context_length").unwrap_or(8192) as usize,
            eps: gf("attention.layer_norm_rms_epsilon").or_else(|| gf("attention.layer_norm_epsilon")).unwrap_or(1e-5)
                as f32,
            hc,
            sinkhorn: gu("hyper_connection.sinkhorn_iterations").unwrap_or(20) as usize,
            hc_eps: gf("hyper_connection.epsilon").unwrap_or(1e-6) as f32,
            n_head,
            n_heads,
            n_head_kv,
            head_dim,
            value_dim,
            key_dim_mla,
            value_dim_mla,
            rope_dim,
            rope_sections,
            kv_lora,
            q_lora,
            o_groups,
            o_lora,
            hc_magnitude,
            window,
            swa_pattern,
            ratios,
            kv_src,
            topk_src,
            idx_heads,
            idx_dim,
            idx_top_k,
            idx_kpool,
            idx_kpool_select_tail,
            base: rope_base,
            swa_base,
            comp_base: gf("attention.compress_rope_freq_base").unwrap_or(rope_base),
            yarn_factor: gf("rope.scaling.factor").unwrap_or(1.0),
            orig_ctx: gf("rope.scaling.original_context_length").unwrap_or(4096.0),
            beta_fast: gf("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            beta_slow: gf("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            leading_dense,
            is_dense,
            n_ff_dense,
            n_experts,
            n_used,
            n_shared,
            n_groups,
            groups_used,
            gating_func,
            latent_dim,
            norm_weights: g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true),
            weights_scale: gf("expert_weights_scale").unwrap_or(0.0) as f32,
            swiglu_clamp,
            swiglu_clamp_per_layer,
            engram,
        };
        ensure!(cfg.n_layers >= 1, "hy_v4_flash: must have at least 1 backbone layer");
        Ok(cfg)
    }

    pub fn n_head_at(&self, il: usize) -> usize {
        self.n_heads[il]
    }

    pub fn swiglu_clamp_at(&self, il: usize) -> f32 {
        self.swiglu_clamp_per_layer.get(il).copied().unwrap_or(self.swiglu_clamp)
    }

    pub fn n_index_pool_layers(&self) -> usize {
        self.swa_pattern.iter().filter(|&&s| !s).count()
    }

    pub fn n_swa_layers(&self) -> usize {
        self.swa_pattern.iter().filter(|&&s| s).count()
    }

    pub fn n_dense_layers(&self) -> usize {
        self.is_dense.iter().filter(|&&d| d).count()
    }

    pub fn n_moe_layers(&self) -> usize {
        self.is_dense.iter().filter(|&&d| !d).count()
    }

    pub fn kv_width(&self, il: usize) -> usize {
        self.head_dim + if self.kv_src[il] == il as i32 { 3 * self.head_dim + self.idx_dim } else { 0 }
    }

    fn off_ckv(&self) -> usize {
        self.head_dim
    }

    fn off_csc(&self) -> usize {
        2 * self.head_dim
    }

    fn off_comp(&self) -> usize {
        3 * self.head_dim
    }

    fn off_ik(&self) -> usize {
        4 * self.head_dim
    }
}

/// YaRN-corrected RoPE pair frequencies (`ggml_rope_ext`, NORM layout, `mscale == 1`).
fn rope_freqs(n_dims: usize, base: f64, yarn: Option<(f64, f64, f64, f64)>) -> Vec<f64> {
    let half = n_dims / 2;
    let mut freqs: Vec<f64> = (0..half).map(|i| base.powf(-(2.0 * i as f64) / n_dims as f64)).collect();
    if let Some((factor, orig, bf, bs)) = yarn {
        let corr = |n_rot: f64| n_dims as f64 * (orig / (n_rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
        let low = corr(bf).floor().max(0.0);
        let high = corr(bs).ceil().min(n_dims as f64 - 1.0);
        let fs = 1.0 / factor;
        for (i, f) in freqs.iter_mut().enumerate() {
            let y = (i as f64 - low) / (high - low).max(0.001);
            let ramp_mix = 1.0 - y.clamp(0.0, 1.0);
            *f = *f * fs * (1.0 - ramp_mix) + *f * ramp_mix;
        }
    }
    freqs
}

/// `[n][half]` cos and sin rows of positions `pos`.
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

/// Compression blocks (by first position) completed by the tokens `start .. start + rows`.
fn completed_blocks(ratio: usize, start: usize, rows: usize) -> Vec<u32> {
    (start..start + rows).filter(|p| p % ratio == ratio - 1).map(|p| (p + 1 - ratio) as u32).collect()
}

/// `[rows, rot]` rows of `cos[rot/2] | sin[rot/2]` (NEOX half-split pairs) matching `crate::mla::rope_rows`.
fn mla_rope_rows_from_freqs(freqs: &[f64], positions: &[usize]) -> Vec<f32> {
    let half = freqs.len();
    let rot = half * 2;
    let mut out = vec![0.0f32; positions.len() * rot];
    for (r, &pos) in positions.iter().enumerate() {
        for (i, &f) in freqs.iter().enumerate() {
            let a = pos as f64 * f;
            out[r * rot + i] = a.cos() as f32;
            out[r * rot + half + i] = a.sin() as f32;
        }
    }
    out
}

#[cfg(test)]
#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Reference Hy4.1 Engram RMS-norm epsilon (`FLT_EPSILON`, not `attention.layer_norm_rms_epsilon`).
const HY_V4_FLASH_ENGRAM_EPS: f32 = 1.1920929e-7;

/// Evaluate `Hy4.1` identity-mix HC (`fn_out = 2*hc = 8`, `base[8]`, `scale[2]`) into packed `[rows, 24]` rows
/// consumed by `dsv4_hc_pre_f32` / `dsv4_hc_post_f32` with `H_res = I_4`.
#[cfg(test)]
fn hc_eval_identity(
    raw: &[f32],
    base: &[f32],
    scale: &[f32],
    rows: usize,
    hc_eps: f32,
    hc_magnitude: f32,
    out: &mut [f32],
) {
    out.fill(0.0);
    for r in 0..rows {
        let rb = &raw[r * 8..(r + 1) * 8];
        let ob = &mut out[r * 24..(r + 1) * 24];
        for i in 0..4 {
            ob[i] = sigmoid_f32(rb[i] * scale[0] + base[i]) + hc_eps;
            ob[4 + i] = hc_magnitude * sigmoid_f32(rb[4 + i] * scale[1] + base[4 + i]) + hc_eps;
            ob[8 + i + 4 * i] = 1.0;
        }
    }
}

/// Evaluate `Hy4.1` output read-only HC (`fn_out = hc = 4`, `base[4]`, `scale[1]`) into packed `[rows, 24]` rows
/// consumed by `dsv4_hc_pre_f32`.
#[cfg(test)]
fn hc_eval_read(raw: &[f32], base: &[f32], scale: &[f32], rows: usize, hc_eps: f32, out: &mut [f32]) {
    out.fill(0.0);
    for r in 0..rows {
        let rb = &raw[r * 4..(r + 1) * 4];
        let ob = &mut out[r * 24..(r + 1) * 24];
        for i in 0..4 {
            ob[i] = sigmoid_f32(rb[i] * scale[0] + base[i]) + hc_eps;
        }
    }
}

/// Inline zero-sync PTX kernels for Hy4.1 identity/read-only HC mixers and multi-GPU EP weight masking.
/// Eliminates all per-layer D2H/H2D roundtrips (`84` HC + `1` head HC + `41` sigmoid EP masks per token).
const HY4_INLINE_PTX: &str = r#"
.version 7.0
.target sm_75
.address_size 64

.visible .entry hy4_hc_id_f32(
	.param .u64 p_mix,
	.param .u64 p_raw,
	.param .u64 p_hcw,
	.param .u32 p_rows,
	.param .f32 p_eps,
	.param .f32 p_mag
)
{
	.reg .pred %p0;
	.reg .b32 %r<8>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<16>;

	mov.u32 %r0, %ctaid.x;
	mov.u32 %r1, %ntid.x;
	mov.u32 %r2, %tid.x;
	mad.lo.u32 %r3, %r0, %r1, %r2;
	ld.param.u32 %r4, [p_rows];
	setp.ge.u32 %p0, %r3, %r4;
	@%p0 bra DONE_ID;

	ld.param.u64 %rd0, [p_mix];
	ld.param.u64 %rd1, [p_raw];
	ld.param.u64 %rd2, [p_hcw];
	cvta.to.global.u64 %rd3, %rd0;
	cvta.to.global.u64 %rd4, %rd1;
	cvta.to.global.u64 %rd5, %rd2;
	ld.param.f32 %f0, [p_eps];
	ld.param.f32 %f1, [p_mag];

	mul.wide.u32 %rd6, %r3, 32;
	add.u64 %rd4, %rd4, %rd6;
	mul.wide.u32 %rd7, %r3, 96;
	add.u64 %rd3, %rd3, %rd7;

	ld.global.f32 %f2, [%rd5+32];
	ld.global.f32 %f3, [%rd5+36];

	mov.f32 %f4, 0f00000000;
	mov.f32 %f5, 0f3F800000;
	mov.f32 %f12, 0fC2B00000;
	mov.f32 %f13, 0f42B00000;
	mov.f32 %f14, 0fBFB8AA3B;

	st.global.f32 [%rd3+32], %f5;
	st.global.f32 [%rd3+36], %f4;
	st.global.f32 [%rd3+40], %f4;
	st.global.f32 [%rd3+44], %f4;
	st.global.f32 [%rd3+48], %f4;
	st.global.f32 [%rd3+52], %f5;
	st.global.f32 [%rd3+56], %f4;
	st.global.f32 [%rd3+60], %f4;
	st.global.f32 [%rd3+64], %f4;
	st.global.f32 [%rd3+68], %f4;
	st.global.f32 [%rd3+72], %f5;
	st.global.f32 [%rd3+76], %f4;
	st.global.f32 [%rd3+80], %f4;
	st.global.f32 [%rd3+84], %f4;
	st.global.f32 [%rd3+88], %f4;
	st.global.f32 [%rd3+92], %f5;

	mov.u32 %r5, 0;
LOOP_ID:
	mul.wide.u32 %rd8, %r5, 4;
	add.u64 %rd9, %rd4, %rd8;
	add.u64 %rd10, %rd5, %rd8;
	add.u64 %rd11, %rd3, %rd8;

	ld.global.f32 %f6, [%rd9];
	ld.global.f32 %f7, [%rd10];
	fma.rn.f32 %f8, %f6, %f2, %f7;
	max.f32 %f8, %f8, %f12;
	min.f32 %f8, %f8, %f13;
	mul.f32 %f8, %f8, %f14;
	ex2.approx.f32 %f8, %f8;
	add.f32 %f8, %f8, %f5;
	rcp.approx.f32 %f8, %f8;
	add.f32 %f8, %f8, %f0;
	st.global.f32 [%rd11], %f8;

	ld.global.f32 %f9, [%rd9+16];
	ld.global.f32 %f10, [%rd10+16];
	fma.rn.f32 %f11, %f9, %f3, %f10;
	max.f32 %f11, %f11, %f12;
	min.f32 %f11, %f11, %f13;
	mul.f32 %f11, %f11, %f14;
	ex2.approx.f32 %f11, %f11;
	add.f32 %f11, %f11, %f5;
	rcp.approx.f32 %f11, %f11;
	mul.f32 %f11, %f11, %f1;
	add.f32 %f11, %f11, %f0;
	st.global.f32 [%rd11+16], %f11;

	add.u32 %r5, %r5, 1;
	setp.lt.u32 %p0, %r5, 4;
	@%p0 bra LOOP_ID;
DONE_ID:
	ret;
}

.visible .entry hy4_hc_read_f32(
	.param .u64 p_mix,
	.param .u64 p_raw,
	.param .u64 p_hcw,
	.param .u32 p_rows,
	.param .f32 p_eps
)
{
	.reg .pred %p0;
	.reg .b32 %r<8>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<14>;

	mov.u32 %r0, %ctaid.x;
	mov.u32 %r1, %ntid.x;
	mov.u32 %r2, %tid.x;
	mad.lo.u32 %r3, %r0, %r1, %r2;
	ld.param.u32 %r4, [p_rows];
	setp.ge.u32 %p0, %r3, %r4;
	@%p0 bra DONE_RD;

	ld.param.u64 %rd0, [p_mix];
	ld.param.u64 %rd1, [p_raw];
	ld.param.u64 %rd2, [p_hcw];
	cvta.to.global.u64 %rd3, %rd0;
	cvta.to.global.u64 %rd4, %rd1;
	cvta.to.global.u64 %rd5, %rd2;
	ld.param.f32 %f0, [p_eps];

	mul.wide.u32 %rd6, %r3, 16;
	add.u64 %rd4, %rd4, %rd6;
	mul.wide.u32 %rd7, %r3, 96;
	add.u64 %rd3, %rd3, %rd7;

	ld.global.f32 %f2, [%rd5+16];

	mov.f32 %f4, 0f00000000;
	mov.f32 %f5, 0f3F800000;
	mov.f32 %f10, 0fC2B00000;
	mov.f32 %f11, 0f42B00000;
	mov.f32 %f12, 0fBFB8AA3B;

	st.global.f32 [%rd3+16], %f4;
	st.global.f32 [%rd3+20], %f4;
	st.global.f32 [%rd3+24], %f4;
	st.global.f32 [%rd3+28], %f4;
	st.global.f32 [%rd3+32], %f4;
	st.global.f32 [%rd3+36], %f4;
	st.global.f32 [%rd3+40], %f4;
	st.global.f32 [%rd3+44], %f4;
	st.global.f32 [%rd3+48], %f4;
	st.global.f32 [%rd3+52], %f4;
	st.global.f32 [%rd3+56], %f4;
	st.global.f32 [%rd3+60], %f4;
	st.global.f32 [%rd3+64], %f4;
	st.global.f32 [%rd3+68], %f4;
	st.global.f32 [%rd3+72], %f4;
	st.global.f32 [%rd3+76], %f4;
	st.global.f32 [%rd3+80], %f4;
	st.global.f32 [%rd3+84], %f4;
	st.global.f32 [%rd3+88], %f4;
	st.global.f32 [%rd3+92], %f4;

	mov.u32 %r5, 0;
LOOP_RD:
	mul.wide.u32 %rd8, %r5, 4;
	add.u64 %rd9, %rd4, %rd8;
	add.u64 %rd10, %rd5, %rd8;
	add.u64 %rd11, %rd3, %rd8;

	ld.global.f32 %f6, [%rd9];
	ld.global.f32 %f7, [%rd10];
	fma.rn.f32 %f8, %f6, %f2, %f7;
	max.f32 %f8, %f8, %f10;
	min.f32 %f8, %f8, %f11;
	mul.f32 %f8, %f8, %f12;
	ex2.approx.f32 %f8, %f8;
	add.f32 %f8, %f8, %f5;
	rcp.approx.f32 %f8, %f8;
	add.f32 %f8, %f8, %f0;
	st.global.f32 [%rd11], %f8;

	add.u32 %r5, %r5, 1;
	setp.lt.u32 %p0, %r5, 4;
	@%p0 bra LOOP_RD;
DONE_RD:
	ret;
}

.visible .entry hy4_mask_ep_wts_f32(
	.param .u64 p_wts,
	.param .u64 p_ids,
	.param .u32 p_n,
	.param .u32 p_lo,
	.param .u32 p_hi
)
{
	.reg .pred %p<4>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<6>;
	.reg .f32 %f0;

	mov.u32 %r0, %ctaid.x;
	mov.u32 %r1, %ntid.x;
	mov.u32 %r2, %tid.x;
	mad.lo.u32 %r3, %r0, %r1, %r2;
	ld.param.u32 %r4, [p_n];
	setp.ge.u32 %p0, %r3, %r4;
	@%p0 bra DONE_MK;

	ld.param.u64 %rd0, [p_wts];
	ld.param.u64 %rd1, [p_ids];
	cvta.to.global.u64 %rd2, %rd0;
	cvta.to.global.u64 %rd3, %rd1;
	ld.param.u32 %r6, [p_lo];
	ld.param.u32 %r7, [p_hi];

	mul.wide.u32 %rd4, %r3, 4;
	add.u64 %rd2, %rd2, %rd4;
	add.u64 %rd3, %rd3, %rd4;

	ld.global.u32 %r5, [%rd3];
	setp.lt.u32 %p1, %r5, %r6;
	setp.ge.u32 %p2, %r5, %r7;
	or.pred %p3, %p1, %p2;
	mov.f32 %f0, 0f00000000;
	@%p3 st.global.f32 [%rd2], %f0;
DONE_MK:
	ret;
}

// Per-(row, col) RMS-norm in-place * engram_lookup_norm[col, d] * valid[row]
// Grid: (rows * nc, 1, 1), Block: (128, 1, 1)
.visible .entry hy4_engram_norm_rows_f32(
	.param .u64 p_emb,
	.param .u64 p_lnorm,
	.param .u64 p_valid,
	.param .u32 p_hd,
	.param .u32 p_nc,
	.param .f32 p_eps
)
{
	.shared .align 16 .b8 enr_smem[16];
	.reg .pred %p<4>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<16>;
	.reg .f32 %f<12>;

	mov.u32 %r0, %ctaid.x;
	mov.u32 %r1, %tid.x;
	ld.param.u32 %r2, [p_hd];
	ld.param.u32 %r3, [p_nc];
	ld.param.f32 %f0, [p_eps];

	div.u32 %r4, %r0, %r3;
	rem.u32 %r5, %r0, %r3;

	ld.param.u64 %rd0, [p_emb];
	ld.param.u64 %rd1, [p_lnorm];
	ld.param.u64 %rd2, [p_valid];
	cvta.to.global.u64 %rd0, %rd0;
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;

	mul.wide.u32 %rd3, %r0, %r2;
	shl.b64 %rd3, %rd3, 2;
	add.u64 %rd4, %rd0, %rd3;

	mul.wide.u32 %rd5, %r5, %r2;
	shl.b64 %rd5, %rd5, 2;
	add.u64 %rd6, %rd1, %rd5;

	mul.wide.u32 %rd7, %r4, 4;
	add.u64 %rd7, %rd2, %rd7;
	ld.global.nc.u32 %r6, [%rd7];
	setp.eq.u32 %p0, %r6, 0;
	@!%p0 bra ENR_NORM;

	mov.f32 %f1, 0f00000000;
	mov.u32 %r7, %r1;
ENR_ZLOOP:
	setp.lt.u32 %p1, %r7, %r2;
	@!%p1 bra ENR_DONE;
	mul.wide.u32 %rd8, %r7, 4;
	add.u64 %rd9, %rd4, %rd8;
	st.global.f32 [%rd9], %f1;
	add.u32 %r7, %r7, 128;
	bra ENR_ZLOOP;

ENR_NORM:
	mov.f32 %f2, 0f00000000;
	mov.u32 %r7, %r1;
ENR_SLOOP:
	setp.lt.u32 %p1, %r7, %r2;
	@!%p1 bra ENR_RED;
	mul.wide.u32 %rd8, %r7, 4;
	add.u64 %rd9, %rd4, %rd8;
	ld.global.f32 %f3, [%rd9];
	fma.rn.f32 %f2, %f3, %f3, %f2;
	add.u32 %r7, %r7, 128;
	bra ENR_SLOOP;

ENR_RED:
	shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff;
	add.f32 %f2, %f2, %f4;
	shfl.sync.bfly.b32 %f4, %f2, 8, 31, 0xffffffff;
	add.f32 %f2, %f2, %f4;
	shfl.sync.bfly.b32 %f4, %f2, 4, 31, 0xffffffff;
	add.f32 %f2, %f2, %f4;
	shfl.sync.bfly.b32 %f4, %f2, 2, 31, 0xffffffff;
	add.f32 %f2, %f2, %f4;
	shfl.sync.bfly.b32 %f4, %f2, 1, 31, 0xffffffff;
	add.f32 %f2, %f2, %f4;

	cvta.shared.u64 %rd10, enr_smem;
	and.b32 %r8, %r1, 31;
	shr.u32 %r9, %r1, 5;
	setp.eq.u32 %p2, %r8, 0;
	mul.wide.u32 %rd11, %r9, 4;
	add.u64 %rd11, %rd10, %rd11;
	@%p2 st.f32 [%rd11], %f2;
	bar.sync 0;

	ld.f32 %f5, [%rd10];
	ld.f32 %f6, [%rd10+4];
	ld.f32 %f7, [%rd10+8];
	ld.f32 %f8, [%rd10+12];
	add.f32 %f5, %f5, %f6;
	add.f32 %f7, %f7, %f8;
	add.f32 %f5, %f5, %f7;

	cvt.rn.f32.u32 %f9, %r2;
	div.rn.f32 %f5, %f5, %f9;
	add.f32 %f5, %f5, %f0;
	sqrt.rn.f32 %f5, %f5;
	div.rn.f32 %f5, 0f3F800000, %f5;

	mov.u32 %r7, %r1;
ENR_WLOOP:
	setp.lt.u32 %p1, %r7, %r2;
	@!%p1 bra ENR_DONE;
	mul.wide.u32 %rd8, %r7, 4;
	add.u64 %rd9, %rd4, %rd8;
	add.u64 %rd12, %rd6, %rd8;
	ld.global.f32 %f10, [%rd9];
	ld.global.nc.f32 %f11, [%rd12];
	mul.f32 %f10, %f10, %f5;
	mul.f32 %f10, %f10, %f11;
	st.global.f32 [%rd9], %f10;
	add.u32 %r7, %r7, 128;
	bra ENR_WLOOP;
ENR_DONE:
	ret;
}

// Hy4.1 Engram apply (PR #32517 build_engram):
// kv = e_kv + kv_b; key = kv[s], value = kv[4]
// dot = sum(rms(x[s], eps) * rms(key, eps) * gate[s]) / sqrt(n)
// g = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
// signal = rms(value, eps) * pre_gamma
// res[s] += signal * (g + hc_scale[s])   (skipped when valid[row] == 0)
// Grid: (rows, 4, 1), Block: (256, 1, 1)
.visible .entry hy4_engram_apply_f32(
	.param .u64 p_res,
	.param .u64 p_kv,
	.param .u64 p_kv_b,
	.param .u64 p_gate,
	.param .u64 p_hc_scale,
	.param .u64 p_pre_gamma,
	.param .u64 p_valid,
	.param .u32 p_n,
	.param .f32 p_eps
)
{
	.shared .align 16 .b8 ea_smem[96];
	.reg .pred %p<5>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<24>;
	.reg .f32 %f<28>;

	mov.u32 %r0, %ctaid.x;
	mov.u32 %r1, %ctaid.y;
	mov.u32 %r2, %tid.x;
	ld.param.u32 %r3, [p_n];
	ld.param.f32 %f0, [p_eps];

	ld.param.u64 %rd0, [p_valid];
	cvta.to.global.u64 %rd0, %rd0;
	mul.wide.u32 %rd1, %r0, 4;
	add.u64 %rd1, %rd0, %rd1;
	ld.global.nc.u32 %r4, [%rd1];
	setp.eq.u32 %p0, %r4, 0;
	@%p0 bra EA_DONE;

	ld.param.u64 %rd2, [p_res];
	ld.param.u64 %rd3, [p_kv];
	ld.param.u64 %rd4, [p_kv_b];
	ld.param.u64 %rd5, [p_gate];
	ld.param.u64 %rd6, [p_hc_scale];
	ld.param.u64 %rd7, [p_pre_gamma];
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	cvta.to.global.u64 %rd5, %rd5;
	cvta.to.global.u64 %rd6, %rd6;
	cvta.to.global.u64 %rd7, %rd7;

	mad.lo.u32 %r5, %r0, 4, %r1;
	mul.wide.u32 %rd8, %r5, %r3;
	shl.b64 %rd8, %rd8, 2;
	add.u64 %rd2, %rd2, %rd8;

	mad.lo.u32 %r6, %r0, 5, %r1;
	mul.wide.u32 %rd9, %r6, %r3;
	shl.b64 %rd9, %rd9, 2;
	add.u64 %rd10, %rd3, %rd9;

	mad.lo.u32 %r7, %r0, 5, 4;
	mul.wide.u32 %rd11, %r7, %r3;
	shl.b64 %rd11, %rd11, 2;
	add.u64 %rd12, %rd3, %rd11;

	mul.wide.u32 %rd13, %r1, %r3;
	shl.b64 %rd13, %rd13, 2;
	add.u64 %rd14, %rd4, %rd13;
	add.u64 %rd5, %rd5, %rd13;
	add.u64 %rd6, %rd6, %rd13;

	mul.wide.u32 %rd15, %r3, 16;
	add.u64 %rd16, %rd4, %rd15;

	// Pass 1: sum of squares for x, key, value
	mov.f32 %f1, 0f00000000;
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;
	mov.u32 %r8, %r2;
EA_L1:
	setp.lt.u32 %p1, %r8, %r3;
	@!%p1 bra EA_R1;
	mul.wide.u32 %rd17, %r8, 4;
	add.u64 %rd18, %rd2, %rd17;
	ld.global.f32 %f4, [%rd18];
	add.u64 %rd18, %rd10, %rd17;
	ld.global.nc.f32 %f5, [%rd18];
	add.u64 %rd18, %rd14, %rd17;
	ld.global.nc.f32 %f6, [%rd18];
	add.f32 %f5, %f5, %f6;
	add.u64 %rd18, %rd12, %rd17;
	ld.global.nc.f32 %f7, [%rd18];
	add.u64 %rd18, %rd16, %rd17;
	ld.global.nc.f32 %f8, [%rd18];
	add.f32 %f7, %f7, %f8;
	fma.rn.f32 %f1, %f4, %f4, %f1;
	fma.rn.f32 %f2, %f5, %f5, %f2;
	fma.rn.f32 %f3, %f7, %f7, %f3;
	add.u32 %r8, %r8, 256;
	bra EA_L1;

EA_R1:
	shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
	shfl.sync.bfly.b32 %f9, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;
	shfl.sync.bfly.b32 %f9, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;
	shfl.sync.bfly.b32 %f9, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;
	shfl.sync.bfly.b32 %f9, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;

	shfl.sync.bfly.b32 %f9, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
	shfl.sync.bfly.b32 %f9, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;
	shfl.sync.bfly.b32 %f9, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;
	shfl.sync.bfly.b32 %f9, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;
	shfl.sync.bfly.b32 %f9, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;

	shfl.sync.bfly.b32 %f9, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f9;
	shfl.sync.bfly.b32 %f9, %f3, 8, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;
	shfl.sync.bfly.b32 %f9, %f3, 4, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;
	shfl.sync.bfly.b32 %f9, %f3, 2, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;
	shfl.sync.bfly.b32 %f9, %f3, 1, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;

	cvta.shared.u64 %rd19, ea_smem;
	and.b32 %r9, %r2, 31;
	shr.u32 %r10, %r2, 5;
	setp.eq.u32 %p2, %r9, 0;
	mul.wide.u32 %rd20, %r10, 4;
	add.u64 %rd20, %rd19, %rd20;
	@%p2 st.f32 [%rd20], %f1;
	@%p2 st.f32 [%rd20+32], %f2;
	@%p2 st.f32 [%rd20+64], %f3;
	bar.sync 0;

	mov.f32 %f10, 0f00000000;
	mov.f32 %f11, 0f00000000;
	mov.f32 %f12, 0f00000000;
	mov.u32 %r11, 0;
EA_S1:
	mul.wide.u32 %rd21, %r11, 4;
	add.u64 %rd21, %rd19, %rd21;
	ld.f32 %f13, [%rd21];
	ld.f32 %f14, [%rd21+32];
	ld.f32 %f15, [%rd21+64];
	add.f32 %f10, %f10, %f13;
	add.f32 %f11, %f11, %f14;
	add.f32 %f12, %f12, %f15;
	add.u32 %r11, %r11, 1;
	setp.lt.u32 %p3, %r11, 8;
	@%p3 bra EA_S1;

	cvt.rn.f32.u32 %f16, %r3;
	div.rn.f32 %f10, %f10, %f16; add.f32 %f10, %f10, %f0; sqrt.rn.f32 %f10, %f10; div.rn.f32 %f10, 0f3F800000, %f10;
	div.rn.f32 %f11, %f11, %f16; add.f32 %f11, %f11, %f0; sqrt.rn.f32 %f11, %f11; div.rn.f32 %f11, 0f3F800000, %f11;
	div.rn.f32 %f12, %f12, %f16; add.f32 %f12, %f12, %f0; sqrt.rn.f32 %f12, %f12; div.rn.f32 %f12, 0f3F800000, %f12;

	// Pass 2: gated dot product
	mov.f32 %f17, 0f00000000;
	mov.u32 %r8, %r2;
EA_L2:
	setp.lt.u32 %p1, %r8, %r3;
	@!%p1 bra EA_R2;
	mul.wide.u32 %rd17, %r8, 4;
	add.u64 %rd18, %rd2, %rd17;
	ld.global.f32 %f4, [%rd18];
	add.u64 %rd18, %rd10, %rd17;
	ld.global.nc.f32 %f5, [%rd18];
	add.u64 %rd18, %rd14, %rd17;
	ld.global.nc.f32 %f6, [%rd18];
	add.f32 %f5, %f5, %f6;
	add.u64 %rd18, %rd5, %rd17;
	ld.global.nc.f32 %f18, [%rd18];
	mul.f32 %f4, %f4, %f10;
	mul.f32 %f5, %f5, %f11;
	mul.f32 %f4, %f4, %f5;
	fma.rn.f32 %f17, %f4, %f18, %f17;
	add.u32 %r8, %r8, 256;
	bra EA_L2;

EA_R2:
	shfl.sync.bfly.b32 %f9, %f17, 16, 31, 0xffffffff; add.f32 %f17, %f17, %f9;
	shfl.sync.bfly.b32 %f9, %f17, 8, 31, 0xffffffff;  add.f32 %f17, %f17, %f9;
	shfl.sync.bfly.b32 %f9, %f17, 4, 31, 0xffffffff;  add.f32 %f17, %f17, %f9;
	shfl.sync.bfly.b32 %f9, %f17, 2, 31, 0xffffffff;  add.f32 %f17, %f17, %f9;
	shfl.sync.bfly.b32 %f9, %f17, 1, 31, 0xffffffff;  add.f32 %f17, %f17, %f9;

	bar.sync 0;
	@%p2 st.f32 [%rd20], %f17;
	bar.sync 0;

	mov.f32 %f19, 0f00000000;
	mov.u32 %r11, 0;
EA_S2:
	mul.wide.u32 %rd21, %r11, 4;
	add.u64 %rd21, %rd19, %rd21;
	ld.f32 %f20, [%rd21];
	add.f32 %f19, %f19, %f20;
	add.u32 %r11, %r11, 1;
	setp.lt.u32 %p3, %r11, 8;
	@%p3 bra EA_S2;

	sqrt.rn.f32 %f21, %f16;
	div.rn.f32 %f19, %f19, %f21;
	abs.f32 %f22, %f19;
	max.f32 %f22, %f22, 0f358637BD;
	sqrt.rn.f32 %f22, %f22;
	setp.lt.f32 %p4, %f19, 0f00000000;
	neg.f32 %f23, %f22;
	selp.f32 %f22, %f23, %f22, %p4;
	max.f32 %f22, %f22, 0fC2B00000;
	min.f32 %f22, %f22, 0f42B00000;
	mul.f32 %f22, %f22, 0fBFB8AA3B;
	ex2.approx.f32 %f22, %f22;
	add.f32 %f22, %f22, 0f3F800000;
	rcp.approx.f32 %f22, %f22;

	// Pass 3: res[s] += (value * iv * pre_gamma) * (gate + hc_scale[s])
	mov.u32 %r8, %r2;
EA_L3:
	setp.lt.u32 %p1, %r8, %r3;
	@!%p1 bra EA_DONE;
	mul.wide.u32 %rd17, %r8, 4;
	add.u64 %rd18, %rd12, %rd17;
	ld.global.nc.f32 %f7, [%rd18];
	add.u64 %rd18, %rd16, %rd17;
	ld.global.nc.f32 %f8, [%rd18];
	add.f32 %f7, %f7, %f8;
	add.u64 %rd18, %rd7, %rd17;
	ld.global.nc.f32 %f24, [%rd18];
	add.u64 %rd18, %rd6, %rd17;
	ld.global.nc.f32 %f25, [%rd18];
	mul.f32 %f7, %f7, %f12;
	mul.f32 %f7, %f7, %f24;
	add.f32 %f25, %f22, %f25;
	add.u64 %rd18, %rd2, %rd17;
	ld.global.f32 %f26, [%rd18];
	fma.rn.f32 %f26, %f7, %f25, %f26;
	st.global.f32 [%rd18], %f26;
	add.u32 %r8, %r8, 256;
	bra EA_L3;
EA_DONE:
	ret;
}

// Reorder trailing rot elements of each vector from interleaved pairs (2i, 2i+1) to NeoX halves (i, i+half).
// Supports rot <= 128. Grid: (rows * nvec, 1, 1), Block: (64, 1, 1)
.visible .entry hy4_interleaved_to_neox_f32(
	.param .u64 p_x,
	.param .u32 p_stride,
	.param .u32 p_off,
	.param .u32 p_rot
)
{
	.shared .align 16 .b8 i2n_smem[512];
	.reg .pred %p0;
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<2>;

	mov.u32 %r0, %ctaid.x;
	mov.u32 %r1, %tid.x;
	ld.param.u32 %r2, [p_stride];
	ld.param.u32 %r3, [p_off];
	ld.param.u32 %r4, [p_rot];
	shr.u32 %r5, %r4, 1;

	ld.param.u64 %rd0, [p_x];
	cvta.to.global.u64 %rd0, %rd0;
	mad.lo.u32 %r6, %r0, %r2, %r3;
	mul.wide.u32 %rd1, %r6, 4;
	add.u64 %rd1, %rd0, %rd1;

	cvta.shared.u64 %rd2, i2n_smem;

	setp.lt.u32 %p0, %r1, %r5;
	@!%p0 bra I2N_SYNC;
	shl.b32 %r7, %r1, 1;
	mul.wide.u32 %rd3, %r7, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f0, [%rd4];
	ld.global.f32 %f1, [%rd4+4];
	mul.wide.u32 %rd5, %r1, 4;
	add.u64 %rd6, %rd2, %rd5;
	st.f32 [%rd6], %f0;
	mul.wide.u32 %rd7, %r5, 4;
	add.u64 %rd6, %rd6, %rd7;
	st.f32 [%rd6], %f1;

I2N_SYNC:
	bar.sync 0;
	@!%p0 bra I2N_DONE;
	mul.wide.u32 %rd5, %r1, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.f32 %f0, [%rd6];
	mul.wide.u32 %rd7, %r5, 4;
	add.u64 %rd6, %rd6, %rd7;
	ld.f32 %f1, [%rd6];
	add.u64 %rd4, %rd1, %rd5;
	st.global.f32 [%rd4], %f0;
	add.u64 %rd4, %rd4, %rd7;
	st.global.f32 [%rd4], %f1;
I2N_DONE:
	ret;
}

// Absorbed MLA attention (lat=512, rot=64, row=576) with attn_sinks[h] and optional SWA window (0 = full causal).
// Exact port of mla_attn_f32 + sink logit in softmax max/denominator + window lower bound.
// Grid: (rows, nh, 1), Block: (256, 1, 1)
.visible .entry hy4_mla_attn_sinks_f32(
	.param .u64 p_ctx,
	.param .u64 p_qv,
	.param .u64 p_pool,
	.param .u64 p_tables,
	.param .u64 p_row_seg,
	.param .u64 p_row_pos,
	.param .u64 p_sinks,
	.param .u32 p_nh,
	.param .u32 p_tstride,
	.param .u32 p_bs,
	.param .f32 p_scale,
	.param .u32 p_window
)
{
	.shared .align 16 .b8 mas_smem[16448];
	.reg .pred %p<6>;
	.reg .b16 %rs<2>;
	.reg .b32 %r<32>;
	.reg .b64 %rd<16>;
	.reg .f32 %f<52>;

	mov.u32 %r0, %ctaid.x;
	mov.u32 %r1, %ctaid.y;
	mov.u32 %r2, %tid.x;
	and.b32 %r3, %r2, 31;
	shr.u32 %r4, %r2, 5;

	ld.param.u32 %r5, [p_nh];
	ld.param.u32 %r6, [p_tstride];
	ld.param.u32 %r7, [p_bs];
	ld.param.u32 %r8, [p_window];
	ld.param.f32 %f0, [p_scale];

	ld.param.u64 %rd0, [p_ctx];
	ld.param.u64 %rd1, [p_qv];
	ld.param.u64 %rd2, [p_pool];
	ld.param.u64 %rd3, [p_tables];
	ld.param.u64 %rd4, [p_row_seg];
	ld.param.u64 %rd5, [p_row_pos];
	ld.param.u64 %rd6, [p_sinks];
	cvta.to.global.u64 %rd0, %rd0;
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	cvta.to.global.u64 %rd5, %rd5;
	cvta.to.global.u64 %rd6, %rd6;

	mul.wide.u32 %rd7, %r0, 4;
	add.u64 %rd8, %rd4, %rd7;
	ld.global.nc.u32 %r9, [%rd8];
	add.u64 %rd8, %rd5, %rd7;
	ld.global.nc.u32 %r10, [%rd8];

	mov.u32 %r11, 0;
	setp.gt.u32 %p0, %r8, 0;
	add.u32 %r12, %r10, 1;
	setp.gt.u32 %p1, %r12, %r8;
	and.pred %p0, %p0, %p1;
	sub.u32 %r13, %r12, %r8;
	selp.u32 %r11, %r13, %r11, %p0;

	mad.lo.u32 %r14, %r0, %r5, %r1;
	mul.wide.u32 %rd8, %r14, 2304;
	add.u64 %rd8, %rd1, %rd8;
	mul.wide.u32 %rd9, %r3, 8;
	add.u64 %rd8, %rd8, %rd9;

	ld.global.nc.v2.f32 {%f1, %f2},   [%rd8];
	ld.global.nc.v2.f32 {%f3, %f4},   [%rd8+256];
	ld.global.nc.v2.f32 {%f5, %f6},   [%rd8+512];
	ld.global.nc.v2.f32 {%f7, %f8},   [%rd8+768];
	ld.global.nc.v2.f32 {%f9, %f10},  [%rd8+1024];
	ld.global.nc.v2.f32 {%f11, %f12}, [%rd8+1280];
	ld.global.nc.v2.f32 {%f13, %f14}, [%rd8+1536];
	ld.global.nc.v2.f32 {%f15, %f16}, [%rd8+1792];
	ld.global.nc.v2.f32 {%f17, %f18}, [%rd8+2048];

	mov.f32 %f19, 0fFF800000;
	mov.f32 %f20, 0f00000000;
	mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000;
	mov.f32 %f23, 0f00000000; mov.f32 %f24, 0f00000000;
	mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000;
	mov.f32 %f27, 0f00000000; mov.f32 %f28, 0f00000000;
	mov.f32 %f29, 0f00000000; mov.f32 %f30, 0f00000000;
	mov.f32 %f31, 0f00000000; mov.f32 %f32, 0f00000000;
	mov.f32 %f33, 0f00000000; mov.f32 %f34, 0f00000000;
	mov.f32 %f35, 0f00000000; mov.f32 %f36, 0f00000000;

	mul.lo.u32 %r15, %r9, %r6;
	mul.wide.u32 %rd10, %r15, 4;
	add.u64 %rd10, %rd3, %rd10;

	add.u32 %r16, %r11, %r4;
MAS_KEY:
	setp.le.u32 %p2, %r16, %r10;
	@!%p2 bra MAS_MERGE;

	div.u32 %r17, %r16, %r7;
	rem.u32 %r18, %r16, %r7;
	mul.wide.u32 %rd11, %r17, 4;
	add.u64 %rd11, %rd10, %rd11;
	ld.global.nc.u32 %r19, [%rd11];
	mad.lo.u32 %r19, %r19, %r7, %r18;
	mul.wide.u32 %rd11, %r19, 1152;
	add.u64 %rd11, %rd2, %rd11;
	mul.wide.u32 %rd12, %r3, 4;
	add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.u32 %r20, [%rd11];
	ld.global.nc.u32 %r21, [%rd11+128];
	ld.global.nc.u32 %r22, [%rd11+256];
	ld.global.nc.u32 %r23, [%rd11+384];
	ld.global.nc.u32 %r24, [%rd11+512];
	ld.global.nc.u32 %r25, [%rd11+640];
	ld.global.nc.u32 %r26, [%rd11+768];
	ld.global.nc.u32 %r27, [%rd11+896];
	ld.global.nc.u32 %r28, [%rd11+1024];

	mov.f32 %f37, 0f00000000;
	mov.b32 {%rs0, %rs1}, %r20; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; fma.rn.f32 %f37, %f1, %f38, %f37;  fma.rn.f32 %f37, %f2, %f39, %f37;
	mov.b32 {%rs0, %rs1}, %r21; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; fma.rn.f32 %f37, %f3, %f38, %f37;  fma.rn.f32 %f37, %f4, %f39, %f37;
	mov.b32 {%rs0, %rs1}, %r22; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; fma.rn.f32 %f37, %f5, %f38, %f37;  fma.rn.f32 %f37, %f6, %f39, %f37;
	mov.b32 {%rs0, %rs1}, %r23; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; fma.rn.f32 %f37, %f7, %f38, %f37;  fma.rn.f32 %f37, %f8, %f39, %f37;
	mov.b32 {%rs0, %rs1}, %r24; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; fma.rn.f32 %f37, %f9, %f38, %f37;  fma.rn.f32 %f37, %f10, %f39, %f37;
	mov.b32 {%rs0, %rs1}, %r25; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; fma.rn.f32 %f37, %f11, %f38, %f37; fma.rn.f32 %f37, %f12, %f39, %f37;
	mov.b32 {%rs0, %rs1}, %r26; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; fma.rn.f32 %f37, %f13, %f38, %f37; fma.rn.f32 %f37, %f14, %f39, %f37;
	mov.b32 {%rs0, %rs1}, %r27; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; fma.rn.f32 %f37, %f15, %f38, %f37; fma.rn.f32 %f37, %f16, %f39, %f37;
	mov.b32 {%rs0, %rs1}, %r28; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; fma.rn.f32 %f37, %f17, %f38, %f37; fma.rn.f32 %f37, %f18, %f39, %f37;

	shfl.sync.bfly.b32 %f40, %f37, 16, 31, 0xffffffff; add.f32 %f37, %f37, %f40;
	shfl.sync.bfly.b32 %f40, %f37, 8, 31, 0xffffffff;  add.f32 %f37, %f37, %f40;
	shfl.sync.bfly.b32 %f40, %f37, 4, 31, 0xffffffff;  add.f32 %f37, %f37, %f40;
	shfl.sync.bfly.b32 %f40, %f37, 2, 31, 0xffffffff;  add.f32 %f37, %f37, %f40;
	shfl.sync.bfly.b32 %f40, %f37, 1, 31, 0xffffffff;  add.f32 %f37, %f37, %f40;
	mul.f32 %f37, %f37, %f0;

	setp.eq.f32 %p3, %f20, 0f00000000;
	@%p3 mov.f32 %f41, %f37;
	@%p3 mov.f32 %f42, 0f00000000;
	@%p3 mov.f32 %f43, 0f3F800000;
	@!%p3 max.f32 %f41, %f37, %f19;
	@!%p3 sub.f32 %f42, %f19, %f41;
	@!%p3 mul.f32 %f42, %f42, 0f3FB8AA3B;
	@!%p3 ex2.approx.f32 %f42, %f42;
	@!%p3 sub.f32 %f43, %f37, %f41;
	@!%p3 mul.f32 %f43, %f43, 0f3FB8AA3B;
	@!%p3 ex2.approx.f32 %f43, %f43;

	fma.rn.f32 %f20, %f20, %f42, %f43;
	mov.f32 %f19, %f41;

	mov.b32 {%rs0, %rs1}, %r20; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; mul.f32 %f21, %f21, %f42; fma.rn.f32 %f21, %f43, %f38, %f21; mul.f32 %f22, %f22, %f42; fma.rn.f32 %f22, %f43, %f39, %f22;
	mov.b32 {%rs0, %rs1}, %r21; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; mul.f32 %f23, %f23, %f42; fma.rn.f32 %f23, %f43, %f38, %f23; mul.f32 %f24, %f24, %f42; fma.rn.f32 %f24, %f43, %f39, %f24;
	mov.b32 {%rs0, %rs1}, %r22; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; mul.f32 %f25, %f25, %f42; fma.rn.f32 %f25, %f43, %f38, %f25; mul.f32 %f26, %f26, %f42; fma.rn.f32 %f26, %f43, %f39, %f26;
	mov.b32 {%rs0, %rs1}, %r23; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; mul.f32 %f27, %f27, %f42; fma.rn.f32 %f27, %f43, %f38, %f27; mul.f32 %f28, %f28, %f42; fma.rn.f32 %f28, %f43, %f39, %f28;
	mov.b32 {%rs0, %rs1}, %r24; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; mul.f32 %f29, %f29, %f42; fma.rn.f32 %f29, %f43, %f38, %f29; mul.f32 %f30, %f30, %f42; fma.rn.f32 %f30, %f43, %f39, %f30;
	mov.b32 {%rs0, %rs1}, %r25; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; mul.f32 %f31, %f31, %f42; fma.rn.f32 %f31, %f43, %f38, %f31; mul.f32 %f32, %f32, %f42; fma.rn.f32 %f32, %f43, %f39, %f32;
	mov.b32 {%rs0, %rs1}, %r26; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; mul.f32 %f33, %f33, %f42; fma.rn.f32 %f33, %f43, %f38, %f33; mul.f32 %f34, %f34, %f42; fma.rn.f32 %f34, %f43, %f39, %f34;
	mov.b32 {%rs0, %rs1}, %r27; cvt.f32.f16 %f38, %rs0; cvt.f32.f16 %f39, %rs1; mul.f32 %f35, %f35, %f42; fma.rn.f32 %f35, %f43, %f38, %f35; mul.f32 %f36, %f36, %f42; fma.rn.f32 %f36, %f43, %f39, %f36;

	add.u32 %r16, %r16, 8;
	bra MAS_KEY;

MAS_MERGE:
	cvta.shared.u64 %rd13, mas_smem;
	setp.eq.u32 %p4, %r3, 0;
	mul.wide.u32 %rd14, %r4, 4;
	add.u64 %rd14, %rd13, %rd14;
	@%p4 st.f32 [%rd14], %f19;
	@%p4 st.f32 [%rd14+32], %f20;

	mul.wide.u32 %rd14, %r4, 2048;
	add.u64 %rd14, %rd13, %rd14;
	add.u64 %rd14, %rd14, 64;
	mul.wide.u32 %rd15, %r3, 8;
	add.u64 %rd14, %rd14, %rd15;
	st.f32 [%rd14],      %f21; st.f32 [%rd14+4],    %f22;
	st.f32 [%rd14+256],  %f23; st.f32 [%rd14+260],  %f24;
	st.f32 [%rd14+512],  %f25; st.f32 [%rd14+516],  %f26;
	st.f32 [%rd14+768],  %f27; st.f32 [%rd14+772],  %f28;
	st.f32 [%rd14+1024], %f29; st.f32 [%rd14+1028], %f30;
	st.f32 [%rd14+1280], %f31; st.f32 [%rd14+1284], %f32;
	st.f32 [%rd14+1536], %f33; st.f32 [%rd14+1540], %f34;
	st.f32 [%rd14+1792], %f35; st.f32 [%rd14+1796], %f36;
	bar.sync 0;

	mul.wide.u32 %rd14, %r1, 4;
	add.u64 %rd14, %rd6, %rd14;
	ld.global.nc.f32 %f44, [%rd14];

	mov.f32 %f45, %f44;
	mov.u32 %r29, 0;
MAS_MX:
	mul.wide.u32 %rd14, %r29, 4;
	add.u64 %rd14, %rd13, %rd14;
	ld.f32 %f46, [%rd14];
	max.f32 %f45, %f45, %f46;
	add.u32 %r29, %r29, 1;
	setp.lt.u32 %p5, %r29, 8;
	@%p5 bra MAS_MX;

	mov.f32 %f47, 0f00000000;
	setp.gt.f32 %p5, %f44, 0fFF800000;
	@%p5 sub.f32 %f48, %f44, %f45;
	@%p5 mul.f32 %f48, %f48, 0f3FB8AA3B;
	@%p5 ex2.approx.f32 %f47, %f48;

	mov.u32 %r29, 0;
MAS_DEN:
	mul.wide.u32 %rd14, %r29, 4;
	add.u64 %rd14, %rd13, %rd14;
	ld.f32 %f46, [%rd14];
	setp.gt.f32 %p5, %f46, 0fFF800000;
	@%p5 ld.f32 %f48, [%rd14+32];
	@%p5 sub.f32 %f49, %f46, %f45;
	@%p5 mul.f32 %f49, %f49, 0f3FB8AA3B;
	@%p5 ex2.approx.f32 %f49, %f49;
	@%p5 fma.rn.f32 %f47, %f48, %f49, %f47;
	add.u32 %r29, %r29, 1;
	setp.lt.u32 %p5, %r29, 8;
	@%p5 bra MAS_DEN;

	setp.gt.f32 %p5, %f47, 0f00000000;
	mov.f32 %f48, 0f00000000;
	@%p5 div.rn.f32 %f48, 0f3F800000, %f47;

	mul.wide.u32 %rd15, %r14, 2048;
	add.u64 %rd15, %rd0, %rd15;
	mov.u32 %r30, %r2;
MAS_OUT:
	setp.lt.u32 %p5, %r30, 512;
	@!%p5 bra MAS_DONE;
	mov.f32 %f49, 0f00000000;
	mov.u32 %r29, 0;
MAS_OW:
	mul.wide.u32 %rd14, %r29, 4;
	add.u64 %rd14, %rd13, %rd14;
	ld.f32 %f46, [%rd14];
	setp.gt.f32 %p4, %f46, 0fFF800000;
	@!%p4 bra MAS_ONEXT;
	sub.f32 %f50, %f46, %f45;
	mul.f32 %f50, %f50, 0f3FB8AA3B;
	ex2.approx.f32 %f50, %f50;
	mad.lo.u32 %r31, %r29, 512, %r30;
	mul.wide.u32 %rd14, %r31, 4;
	add.u64 %rd14, %rd13, %rd14;
	ld.f32 %f51, [%rd14+64];
	fma.rn.f32 %f49, %f51, %f50, %f49;
MAS_ONEXT:
	add.u32 %r29, %r29, 1;
	setp.lt.u32 %p4, %r29, 8;
	@%p4 bra MAS_OW;
	mul.f32 %f49, %f49, %f48;
	mul.wide.u32 %rd14, %r30, 4;
	add.u64 %rd14, %rd15, %rd14;
	st.global.f32 [%rd14], %f49;
	add.u32 %r30, %r30, 256;
	bra MAS_OUT;
MAS_DONE:
	ret;
}
"#;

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

/// Any GGUF tensor dequantized as host `Vec<f32>` (fallback for unaligned MLA `attn_k_b` / `attn_v_b`).
fn host_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    let n = t.n_elements() as usize;
    let row = t.dims[0] as usize;
    ensure!(row > 0 && n.is_multiple_of(row), "{name}: invalid dimensions {:?}", t.dims);
    let rb = t.ty.bytes_for(row as u64);
    let raw = g.tensor_bytes(t)?;
    let mut out = vec![0.0f32; n];
    for r in 0..n / row {
        tllm_core::ops::dequant_gguf_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut out[r * row..(r + 1) * row])?;
    }
    Ok(out)
}

/// Paged latent KV block size shared across all absorbed MLA layers.
const MLA_BLOCK_SIZE: usize = 64;

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

struct Hy4Kernels {
    rms_nw: CudaFunction,
    hc_split: CudaFunction,
    hc_id: CudaFunction,
    hc_read: CudaFunction,
    hc_pre: CudaFunction,
    hc_post: CudaFunction,
    mask_ep_wts: CudaFunction,
    embed_expand: CudaFunction,
    engram_apply: CudaFunction,
    engram_norm_rows: CudaFunction,
    hy4_engram_apply: CudaFunction,
    interleaved_to_neox: CudaFunction,
    mla_attn_sinks: CudaFunction,
    mla_qabs_f32: CudaFunction,
    mla_qabs_bf16: CudaFunction,
    rope: CudaFunction,
    cache_store: CudaFunction,
    comp_pool: CudaFunction,
    comp_write: CudaFunction,
    idx_score: CudaFunction,
    topk: CudaFunction,
    attn: CudaFunction,
    group_scatter: CudaFunction,
    route_ds: CudaFunction,
    route_sig: CudaFunction,
    mask_rows: CudaFunction,
    moe_up: CudaFunction,
    moe_down: CudaFunction,
    moe_up_q8: CudaFunction,
    moe_down_q8: CudaFunction,
    moe_sched: CudaFunction,
    moe_combine: CudaFunction,
    moe_gemm: Option<CudaFunction>,
    swiglu: CudaFunction,
    sigmoid_mul_inplace: CudaFunction,
    mla: MlaKernels,
}

impl Hy4Kernels {
    fn load(s: &Arc<CudaStream>, cc: ComputeCap) -> Result<Self> {
        let src = match std::env::var("TLLM_HY4_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_HY4_PTX {p}"))?,
            Err(_) if cc.major >= 8 => KERNELS_PTX_SM80.to_string(),
            Err(_) => KERNELS_PTX.to_string(),
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load Hy4.1-Flash PTX")?;
        let hy4_mod =
            s.context().load_module(Ptx::from_src(HY4_INLINE_PTX)).context("JIT-load Hy4.1 inline zero-sync PTX")?;
        let bf16_mla_mod =
            s.context().load_module(Ptx::from_src(crate::mla::MLA_BF16_PTX)).context("JIT-load MLA bf16 inline PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with `crates/tllm-kernels/build-ptx.sh`"
                )
            })
        };
        let fi = |n: &str| {
            hy4_mod.load_function(n).with_context(|| format!("inline Hy4.1 kernel `{n}` missing from HY4_INLINE_PTX"))
        };
        let fm = |n: &str| {
            bf16_mla_mod.load_function(n).with_context(|| format!("inline MLA kernel `{n}` missing from MLA_BF16_PTX"))
        };
        Ok(Self {
            rms_nw: f("dsv4_rms_nw_f32")?,
            hc_split: f("dsv4_hc_split_f32")?,
            hc_id: fi("hy4_hc_id_f32")?,
            hc_read: fi("hy4_hc_read_f32")?,
            hc_pre: f("dsv4_hc_pre_f32")?,
            hc_post: f("dsv4_hc_post_f32")?,
            mask_ep_wts: fi("hy4_mask_ep_wts_f32")?,
            embed_expand: f("dsv4_embed_expand_f32")?,
            engram_apply: f("dsv4_engram_apply_f32")?,
            engram_norm_rows: fi("hy4_engram_norm_rows_f32")?,
            hy4_engram_apply: fi("hy4_engram_apply_f32")?,
            interleaved_to_neox: fi("hy4_interleaved_to_neox_f32")?,
            mla_attn_sinks: fi("hy4_mla_attn_sinks_f32")?,
            mla_qabs_f32: f("mla_qabs_f32")?,
            mla_qabs_bf16: fm("mla_qabs_bf16")?,
            rope: f("dsv4_rope_f32")?,
            cache_store: f("dsv4_cache_store_f32")?,
            comp_pool: f("dsv4_comp_pool_f32")?,
            comp_write: f("dsv4_comp_write_f32")?,
            idx_score: f("dsv4_idx_score_f32")?,
            topk: f("dsv4_topk_f32")?,
            attn: f("dsv4_attn_f32")?,
            group_scatter: f("dsv4_group_scatter_f32")?,
            route_ds: f("dsv4_route_f32")?,
            route_sig: f("ling_route_f32")?,
            mask_rows: f("dsv4_mask_rows_f32")?,
            moe_up: f("ling_moe_up_f32")?,
            moe_down: f("ling_moe_down_f32")?,
            moe_up_q8: f("ling_moe_up_q8_f32")?,
            moe_down_q8: f("ling_moe_down_q8_f32")?,
            moe_sched: f("ling_moe_sched_f32")?,
            moe_combine: f("ling_moe_combine_f32")?,
            moe_gemm: module.load_function("ling_moe_gemm_f32").ok(),
            swiglu: f("ling_swiglu_f32")?,
            sigmoid_mul_inplace: f("ink_sigmoid_mul_inplace_f32")?,
            mla: MlaKernels::load_with_bf16(&module, s.context())?,
        })
    }
}

fn cfg1(grid: (u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

/// Rows from which the raw MoE fallback uses the grouped tensor-core GEMM instead of per-pair GEMVs.
const GROUPED_MIN_ROWS: usize = 12;

// ---------------------------------------------------------------------------------------------
// Weights & Engram host-mmap helpers
// ---------------------------------------------------------------------------------------------

struct Experts {
    #[allow(dead_code)]
    dev: CudaSlice<u8>,
    ptrs: CudaSlice<u64>,
    ty: GgmlType,
}

/// True when `TLLM-INT8` MoE kernels (`launch_m1` / `launch_grouped`) support `(ty, n_in)`.
fn supports_i8_moe(ty: GgmlType, n_in: usize) -> bool {
    W4MarlinKernels::i8tc_enabled() && W4MarlinKernels::supports_i8_moe(ty, n_in)
}

fn i8_expert_bytes(ty: GgmlType, n_in: usize, n_out: usize, n_local: usize) -> usize {
    if !supports_i8_moe(ty, n_in) {
        return 0;
    }
    W4MarlinKernels::i8tc_bytes(ty, n_in, n_out).saturating_mul(n_local)
}

fn expert_slice_bytes(g: &Gguf, name: &str, lo: usize, hi: usize) -> Result<usize> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    Ok(t.ty.bytes_for((n_in * n_out) as u64).saturating_mul(hi - lo))
}

/// Repack experts `[lo, hi)` of one 3-D GGUF tensor directly into a single-copy `Resident` [`UnifiedI8Matrix`].
/// Peak temporary VRAM is bounded to one raw expert (`tmp`).
fn load_resident_i8_matrix(
    g: &Gguf,
    s: &Arc<CudaStream>,
    w4k: &W4MarlinKernels,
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

    let mut kind = I8tcKind::Q8_0;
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
/// wrap them in [`UnifiedI8Matrix::from_tiered_pinned_sharded`].
#[allow(clippy::too_many_arguments)]
fn load_tiered_i8_matrix(
    g: &Gguf,
    ctx: &Arc<cudarc::driver::CudaContext>,
    s: &Arc<CudaStream>,
    w4k: &W4MarlinKernels,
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
        "{name}: tiered TLLM-INT8 fallback unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})",
        t.ty
    );
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(tmp.len() >= per, "{name}: temp buffer {} < expert size {per}", tmp.len());

    let n_local = hi - lo;
    let mut kind = I8tcKind::Q8_0;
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

#[allow(clippy::large_enum_variant)]
enum MoeExperts {
    Pending,
    ResidentUnified(UnifiedMoeLayer),
    Tiered {
        layer: Box<RefCell<UnifiedMoeLayer>>,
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

fn load_experts(
    g: &Gguf,
    s: &Arc<CudaStream>,
    name: &str,
    lo: usize,
    hi: usize,
    foreign_zero: bool,
) -> Result<Experts> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    let dev = upload_padded(s, &raw[lo * per..hi * per])?;
    let base = dev.device_ptr(s).0;
    let foreign_ptr = if foreign_zero { 0u64 } else { base };
    let table: Vec<u64> =
        (0..n_exp).map(|e| if (lo..hi).contains(&e) { base + ((e - lo) * per) as u64 } else { foreign_ptr }).collect();
    Ok(Experts { dev, ptrs: s.clone_htod(&table)?, ty: t.ty })
}

fn load_w(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    QuantWeight::load_2d(g, s, name, IsqMode::None).with_context(|| format!("loading {name}"))
}

fn load_vec(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<CudaSlice<f32>> {
    Ok(load_f32_vec(g, s, name)?.0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HcKind {
    /// Legacy 4-stream Sinkhorn manifold HC (`fn_out = 24`, `base[24]`, `scale[3]`).
    Sinkhorn24,
    /// Real Hy4.1 identity-mix HC (`fn_out = 2*hc = 8`, `base[8]`, `scale[2]`, `H_res = I_4`).
    IdentityPrePost,
    /// Real Hy4.1 output read-only HC (`fn_out = hc = 4`, `base[4]`, `scale[1]`).
    ReadOnly,
}

struct HcDev {
    fn_w: QuantWeight,
    kind: HcKind,
    /// Device buffer holding packed `base | scale`:
    /// - `Sinkhorn24`: `base[24] | scale[3]`
    /// - `IdentityPrePost`: `base[8] | scale[2]`
    /// - `ReadOnly`: `base[4] | scale[1]`
    hcw: CudaSlice<f32>,
}

enum HcHeadDev {
    /// No separate head mixer tensor: reuses the final layer's `mix_f` pre-weights.
    LastLayerMix,
    /// Pre-expanded `[max_rows, 24]` mix table built from `hc_head_read.weight` (`[hc]`).
    ReadMix(CudaSlice<f32>),
    /// Full iHC head mixer (`hc_head_fn.weight`, `hc_head_base.weight`, `hc_head_scale.weight`).
    Mixer(HcDev),
}

struct CompDev {
    wkv: QuantWeight,
    wgate: Option<QuantWeight>,
    norm: CudaSlice<f32>,
    #[allow(dead_code)]
    ape: Option<CudaSlice<f32>>,
    idx_k: QuantWeight,
    idx_k_norm: CudaSlice<f32>,
}

struct EngramLayerW {
    kv: QuantWeight,
    kv_b: Option<CudaSlice<f32>>,
    gate: CudaSlice<f32>,
    hc_scale: Option<CudaSlice<f32>>,
    lookup_norm: Option<CudaSlice<f32>>,
    pre_gamma: Option<CudaSlice<f32>>,
}

impl EngramLayerW {
    /// True iff this layer matches DeepSeek-V4.1's `dsv4_engram_apply_f32` kernel contract exactly:
    /// `kv` outputs `(hc + 1) * hidden`, `gate` has `hc * hidden`, and no Hy4.1-specific extra tensors exist.
    fn is_dsv4_layout(&self, hc: usize, hidden: usize) -> bool {
        self.kv_b.is_none()
            && self.kv.n_out == (hc + 1) * hidden
            && self.gate.len() == hc * hidden
            && self.hc_scale.is_none()
            && self.lookup_norm.is_none()
            && self.pre_gamma.is_none()
    }

    /// True iff this layer matches llama.cpp PR #32517 `hy_v4_flash` Engram (`build_engram`).
    fn is_hy4_layout(&self, hc: usize, hidden: usize, n_cols: usize, head_dim: usize) -> bool {
        self.kv.n_in == n_cols * head_dim
            && self.kv.n_out == (hc + 1) * hidden
            && self.kv_b.as_ref().is_some_and(|b| b.len() == (hc + 1) * hidden)
            && self.gate.len() == hc * hidden
            && self.hc_scale.as_ref().is_some_and(|s| s.len() == hc * hidden)
            && self.lookup_norm.as_ref().is_some_and(|l| l.len() == n_cols * head_dim)
            && self.pre_gamma.as_ref().is_some_and(|g| g.len() == hidden)
    }
}

struct MlaLayerDev {
    dims: MlaDims,
    proj: MlaWeights,
}

enum AttnOutDev {
    Grouped { wo_a: Vec<QuantWeight>, wo_b: QuantWeight, o_groups: usize, o_lora: usize },
    Direct { wo: QuantWeight },
}

struct DenseFfnDev {
    gate: QuantWeight,
    up: QuantWeight,
    down: QuantWeight,
    n_ff: usize,
}

struct MoeFfnDev {
    router: QuantWeight,
    bias: CudaSlice<f32>,
    /// Optional LatentMoE projections (`hidden -> lat` and `lat -> hidden`).
    routed_down: Option<QuantWeight>,
    routed_norm: Option<CudaSlice<f32>>,
    routed_up: Option<QuantWeight>,
    experts: MoeExperts,
    sh_gate: Option<QuantWeight>,
    sh_up: Option<QuantWeight>,
    sh_down: Option<QuantWeight>,
    exp_in: usize,
    exp_out: usize,
    n_ff: usize,
    n_ff_shared: usize,
}

#[allow(clippy::large_enum_variant)]
enum FfnDev {
    Dense(DenseFfnDev),
    Moe(MoeFfnDev),
}

struct LayerW {
    attn_norm: CudaSlice<f32>,
    post_attn_norm: Option<CudaSlice<f32>>,
    sinks: CudaSlice<f32>,
    wq_a: QuantWeight,
    q_a_norm: CudaSlice<f32>,
    wq_b: QuantWeight,
    wkv: QuantWeight,
    kv_norm: CudaSlice<f32>,
    attn_gate: Option<QuantWeight>,
    mla_absorb: Option<MlaLayerDev>,
    attn_out: AttnOutDev,
    hc_attn: HcDev,
    hc_ffn: HcDev,
    comp: Option<CompDev>,
    idx: Option<(QuantWeight, QuantWeight)>,
    engram: Option<EngramLayerW>,
    ffn_norm: CudaSlice<f32>,
    post_ffn_norm: Option<CudaSlice<f32>>,
    ffn: FfnDev,
}

enum EngramShard {
    Gpu { bytes: CudaSlice<u8>, ty: GgmlType, lo: usize, hi: usize },
    Host { gguf: Arc<Gguf>, tensor_name: String, ty: GgmlType, cols: usize, row_bytes: usize, lo: usize, hi: usize },
}

/// Decide whether an Engram shard should stay in host mmap instead of VRAM.
///
/// `TLLM_HY4_ENGRAM_HOST=1/0` overrides the automatic heuristic. By default,
/// the shard stays on host unless it leaves at least 8 GiB of free VRAM and
/// uses strictly less than one third of currently free VRAM so it never crowds
/// out routed experts or KV cache.
fn engram_use_host(shard_bytes: u64, free_vram: u64, override_env: Option<&str>) -> bool {
    match override_env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1") | Some("true") | Some("yes") => true,
        Some("0") | Some("false") | Some("no") => false,
        _ => {
            const HEADROOM: u64 = 8u64 << 30;
            shard_bytes >= free_vram / 3 || free_vram <= shard_bytes.saturating_add(HEADROOM)
        }
    }
}

/// Gather and dequantize `row_ids` rows in `[lo, hi)` from mmap `raw`, leaving foreign rows zeroed.
fn gather_engram_host_rows(
    ty: GgmlType,
    raw: &[u8],
    row_ids: &[u32],
    cols: usize,
    row_bytes: usize,
    lo: usize,
    hi: usize,
    out: &mut [f32],
) -> Result<()> {
    ensure!(out.len() == row_ids.len() * cols, "hy_v4_flash: Engram host buffer size mismatch");
    out.fill(0.0);
    if hi <= lo {
        return Ok(());
    }
    let chunk_rows = row_ids.len();
    if chunk_rows >= 32 {
        let n_thr = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8)).min(chunk_rows / 8);
        let per = chunk_rows.div_ceil(n_thr);
        std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_thr);
            for (ids_c, out_c) in row_ids.chunks(per).zip(out.chunks_mut(per * cols)) {
                handles.push(sc.spawn(move || -> Result<()> {
                    for (i, &r) in ids_c.iter().enumerate() {
                        let r = r as usize;
                        if r >= lo && r < hi {
                            let src = raw
                                .get(r * row_bytes..(r + 1) * row_bytes)
                                .with_context(|| format!("hy_v4_flash: Engram row {r} out of range"))?;
                            tllm_core::ops::dequant_gguf_row(ty, src, &mut out_c[i * cols..(i + 1) * cols])?;
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| anyhow::anyhow!("hy_v4_flash: Engram gather worker panicked"))??;
            }
            Ok::<(), anyhow::Error>(())
        })?;
        return Ok(());
    }
    for (i, &r) in row_ids.iter().enumerate() {
        let r = r as usize;
        if r >= lo && r < hi {
            let src = raw
                .get(r * row_bytes..(r + 1) * row_bytes)
                .with_context(|| format!("hy_v4_flash: Engram row {r} out of range"))?;
            tllm_core::ops::dequant_gguf_row(ty, src, &mut out[i * cols..(i + 1) * cols])?;
        }
    }
    Ok(())
}

fn canon_repack_bytes(w: &QuantWeight) -> usize {
    if !w.n_in.is_multiple_of(32) {
        return 0;
    }
    if W4MarlinKernels::i8tc_enabled() && W4MarlinKernels::supports_i8tc(w.ty, w.n_in) {
        return W4MarlinKernels::i8tc_bytes(w.ty, w.n_in, w.n_out);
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
    if W4MarlinKernels::supports_direct_repack(w.ty) {
        let np = w.n_out.div_ceil(64) * 64;
        return (w.n_in / 16) * (np / 64) * 32 * 16
            + (w.n_in / 32) * (np / 64) * 8 * 16
            + w.n_in.div_ceil(256) * (np / 64) * 16 * 16;
    }
    0
}

/// `TLLM_HY4_NO_GRAPH=1` disables per-rank CUDA Graph capture for `M = 1` decode (default ON).
fn hy4_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_HY4_NO_GRAPH").map_or(true, |v| v != "1"))
}

struct SendGraph(CudaGraph);
// SAFETY: each rank's CUDA graph exec is only launched from the single host thread owning `Hy4Backend`.
unsafe impl Send for SendGraph {}

struct DevW {
    s: Arc<CudaStream>,
    lk: Hy4Kernels,
    canon: Option<CanonicalLinear>,
    i8moe: Option<I8MoeKernels>,
    iq2xxs: Option<Iq2XxsNativeKernels>,
    token_embd: QuantWeight,
    lm: Option<QuantWeight>,
    output_norm: CudaSlice<f32>,
    hc_head: HcHeadDev,
    layers: Vec<LayerW>,
    engram: Option<EngramShard>,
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
    mix_head: CudaSlice<f32>,
    cur: CudaSlice<f32>,
    curn: CudaSlice<f32>,
    qr: CudaSlice<f32>,
    qrn: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kv: CudaSlice<f32>,
    kvn: CudaSlice<f32>,
    ckv: CudaSlice<f32>,
    csc: CudaSlice<f32>,
    compbuf: CudaSlice<f32>,
    ik: CudaSlice<f32>,
    ikn: CudaSlice<f32>,
    iq: CudaSlice<f32>,
    iw: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    sel: CudaSlice<u32>,
    cnt: CudaSlice<u32>,
    ap: CudaSlice<f32>,
    mla_qv: CudaSlice<f32>,
    mla_ctx: CudaSlice<f32>,
    mla_gate: CudaSlice<f32>,
    /// Constant `20.0f32` per-head dummy gate so `mla_vb_f32` applies `sigmoid(20.0) ~= 1.0`.
    mla_gate_ones: CudaSlice<f32>,
    mla_rope_plain: CudaSlice<f32>,
    mla_rope_swa: CudaSlice<f32>,
    mla_rope_yarn: CudaSlice<f32>,
    mla_row_seg: CudaSlice<u32>,
    mla_row_pos: CudaSlice<u32>,
    mla_tables: CudaSlice<u32>,
    xg: CudaSlice<f32>,
    yg: CudaSlice<f32>,
    oa: CudaSlice<f32>,
    att: CudaSlice<f32>,
    // rope rows
    pcos: CudaSlice<f32>,
    psin: CudaSlice<f32>,
    scos: CudaSlice<f32>,
    ssin: CudaSlice<f32>,
    ycos: CudaSlice<f32>,
    ysin: CudaSlice<f32>,
    b0: Vec<CudaSlice<u32>>,
    bcos: Vec<CudaSlice<f32>>,
    bsin: Vec<CudaSlice<f32>>,
    // engram
    e_ids: CudaSlice<u32>,
    e_keep: CudaSlice<u32>,
    e_kv: CudaSlice<f32>,
    /// Pre-gathered host-Engram rows for `M = 1` decode (one buffer per Engram layer, uploaded before the graph).
    eng_bufs: Vec<CudaSlice<f32>>,
    /// Pre-uploaded `eng_valid` flag for `M = 1` decode (avoids per-layer H2D copy inside `engram_apply_hy4`).
    eng_valid_dev: CudaSlice<u32>,
    // moe / latent moe / dense ffn
    logits_r: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    moe_in: CudaSlice<f32>,
    moe_out: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    pair_out: CudaSlice<f32>,
    a_xn: CudaSlice<u8>,
    a_moe_in: CudaSlice<u8>,
    a_moe_out: CudaSlice<u8>,
    a_mid: CudaSlice<u8>,
    a_qrn: CudaSlice<u8>,
    a_ap: CudaSlice<u8>,
    a_xg: CudaSlice<u8>,
    a_oa: CudaSlice<u8>,
    a_shm: CudaSlice<u8>,
    order: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    ntiles: CudaSlice<u32>,
    i8_tiles: Option<CudaSlice<u32>>,
    i8_up: Option<CudaSlice<f32>>,
    sh_g: CudaSlice<f32>,
    sh_u: CudaSlice<f32>,
    sh_m: CudaSlice<f32>,
    mix_out: CudaSlice<f32>,
    // head
    head: CudaSlice<f32>,
    headn: CudaSlice<f32>,
    logits: CudaSlice<f32>,
}

struct SeqState {
    /// per device, per layer: `[cap * kv_width]` f32 (1-float stub for absorbed-MLA layers)
    kv: Vec<Vec<CudaSlice<f32>>>,
    /// shared paged block table across all devices & absorbed-MLA layers
    mla_table: Vec<u32>,
    cap: usize,
    len: usize,
}

/// Load options for [`Hy4Backend::load`].
pub struct Hy4LoadOpts {
    pub ordinals: Vec<usize>,
    pub cc: ComputeCap,
    pub max_context: usize,
    pub max_rows: usize,
}

/// CUDA backend for Tencent Hy4.1-Flash (`Arch::Hy4`).
pub struct Hy4Backend {
    cfg: Hy4Config,
    /// Per-rank CUDA graphs for `M = 1` decode (`embed + all layers + rank-0 LM head`).
    /// Declared before `tp` so graph handles are destroyed before the CUDA contexts/streams.
    decode_graphs: Option<Vec<SendGraph>>,
    graph_broken: bool,
    /// Last `eng_valid[0]` value uploaded into `sc.eng_valid_dev` across all ranks for `M = 1` decode.
    last_eng_valid_m1: Option<u32>,
    tp: TpGroup,
    devs: Vec<DevW>,
    scs: Vec<Scratch>,
    /// per device, per layer: paged latent KV pool for absorbed-MLA layers
    mla_pools: Vec<Vec<Option<MlaPool>>>,
    mla_alloc: Option<BlockAllocator>,
    mla_tstride: usize,
    /// per-GPU all-reduce buffers: FFN/MoE output and Engram gather
    ar_ffn: Vec<CudaSlice<f32>>,
    ar_emb: Vec<CudaSlice<f32>>,
    seqs: HashMap<SeqId, SeqState>,
    hist: HashMap<SeqId, Vec<u32>>,
    plain_freqs: Vec<f64>,
    swa_freqs: Vec<f64>,
    yarn_freqs: Vec<f64>,
    /// Distinct non-zero compression ratios used across IndexPool layers.
    ratio_list: Vec<usize>,
    max_rows: usize,
    max_context: usize,
    score_cap: usize,
    prof: bool,
}

fn alloc_f(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<f32>> {
    Ok(s.alloc_zeros::<f32>(n.max(1))?)
}
fn alloc_u(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<u32>> {
    Ok(s.alloc_zeros::<u32>(n.max(1))?)
}
fn alloc_b(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<u8>> {
    Ok(s.alloc_zeros::<u8>(n.max(1))?)
}

fn distinct_nonzero_ratios(c: &Hy4Config) -> Vec<usize> {
    let mut out = Vec::new();
    for &r in &c.ratios {
        if r > 0 && !out.contains(&r) {
            out.push(r);
        }
    }
    out.sort_unstable();
    out
}

/// Exact byte estimate for [`Hy4Backend::scratch`] plus `ar_ffn` and `ar_emb` (with alignment slack),
/// so zero-env-var `Resident` ↔ `Tiered` sizing never OOMs post-load.
#[allow(clippy::too_many_arguments)]
pub fn estimate_hy4_scratch_bytes(
    c: &Hy4Config,
    max_qa: usize,
    max_exp_in: usize,
    max_exp_out: usize,
    max_n_ff: usize,
    max_n_sh: usize,
    r: usize,
    score_cap: usize,
    has_latent: bool,
    has_i8_moe: bool,
) -> u64 {
    let n = c.hidden;
    let hc = c.hc;
    let hd = c.head_dim;
    let half = c.rope_dim / 2;
    let o_groups = c.o_groups.max(1);
    let in_g = (c.n_head / o_groups) * hd;
    let o_lora = c.o_lora.max(1);
    let nc = c.engram.as_ref().map_or(1, |e| e.n_cols());
    let eng_hd = c.engram.as_ref().map_or(1, |e| e.head_dim);
    let tk = c.n_used.max(1);
    let sel_n = c.idx_top_k.max(1);
    let max_tiles = r * tk / 64 + c.n_experts.max(1) + 1;
    let n_ratios = distinct_nonzero_ratios(c).len();
    let act = |elems: usize| -> u64 { (elems.max(1).div_ceil(32) * 40 + 64) as u64 };
    let f = |elems: usize| -> u64 { (elems.max(1) * 4) as u64 };
    let u = |elems: usize| -> u64 { (elems.max(1) * 4) as u64 };
    let lat_in = if has_latent { max_exp_in.max(1) } else { 1 };
    let lat_out = if has_latent { max_exp_out.max(1) } else { 1 };

    let mut total = 0u64;
    total += u(r); // ids_in
    total += f(r * n); // x
    total += f(r * hc * n) * 2; // res[2]
    total += f(r * hc * n); // flat
    total += f(r * 24) * 5; // mixraw, mix_a, mix_f[2], mix_head
    total += f(r * n) * 2; // cur, curn
    total += f(r * max_qa.max(1)) * 2; // qr, qrn
    total += f(r * c.n_head * hd); // q
    total += f(r * hd) * 5; // kv, kvn, ckv, csc, compbuf
    total += f(r * c.idx_dim.max(1)) * 2; // ik, ikn
    total += f(r * c.idx_heads.max(1) * c.idx_dim.max(1)); // iq
    total += f(r * c.idx_heads.max(1)); // iw
    total += f(r * score_cap.max(1)); // scores
    total += u(r * sel_n); // sel
    total += u(r); // cnt
    total += f(r * c.n_head * hd); // ap
    total += f(r * in_g); // xg
    total += f(r * o_lora); // yg
    total += f(r * o_groups * o_lora); // oa
    total += f(r * n); // att
    total += f(r * half.max(1)) * 6; // pcos, psin, scos, ssin, ycos, ysin
    total += (u(r) + f(r * half.max(1)) * 2) * n_ratios as u64; // b0, bcos, bsin
    total += u(r * nc) * 2; // e_ids, e_keep
    total += f(r * (hc + 1) * n); // e_kv
    let n_eng = c.engram.as_ref().map_or(0, |e| e.layers.len());
    total += f(nc * eng_hd) * n_eng as u64; // eng_bufs
    total += u(1); // eng_valid_dev
    total += f(r * c.n_experts.max(1)); // logits_r
    total += u(r * tk) * 3; // ids, wts, order
    total += f(r * lat_in); // moe_in
    total += f(r * lat_out); // moe_out
    total += f(r * tk * max_n_ff.max(1)); // mid
    total += f(r * tk * max_exp_out.max(1)); // pair_out
    total += act(r * n); // a_xn
    total += act(r * lat_in); // a_moe_in
    total += act(r * lat_out); // a_moe_out
    total += act(r * tk * max_n_ff.max(1)); // a_mid
    total += act(r * max_qa.max(1)); // a_qrn
    total += act(r * c.n_head * hd); // a_ap
    total += act(r * in_g); // a_xg
    total += act(r * o_groups * o_lora); // a_oa
    total += act(r * max_n_sh.max(1)); // a_shm
    total += u(3 * max_tiles); // tiles
    total += u(1); // ntiles
    if has_i8_moe {
        total += u((c.n_experts.max(1) + (r * tk).div_ceil(16) + 1) * 4); // i8_tiles
        total += f(r * tk * max_n_ff.max(1)); // i8_up
    }
    total += f(r * max_n_sh.max(1)) * 3; // sh_g, sh_u, sh_m
    total += f(r * n) * 3; // mix_out, head, headn
    total += f(r * c.vocab); // logits
    total += f(r * n); // ar_ffn
    total += f(r * nc * eng_hd); // ar_emb
                                 // CUDA allocation rounding slack across device slices.
    total += 128u64 << 20;
    total
}

impl Hy4Backend {
    pub fn load(path: impl AsRef<std::path::Path>, opts: Hy4LoadOpts) -> Result<Self> {
        let model_path = path.as_ref();
        let g = Arc::new(Gguf::open(model_path)?);
        let mut cfg = Hy4Config::from_gguf(&g)?;
        if let Some(nl) = std::env::var("TLLM_HY4_LAYERS").ok().and_then(|v| v.parse::<usize>().ok()) {
            let nl = nl.max(1).min(cfg.n_layers);
            cfg.n_layers = nl;
            cfg.n_heads.truncate(nl);
            cfg.n_head = cfg.n_heads.iter().copied().max().unwrap_or(cfg.n_head);
            cfg.swa_pattern.truncate(nl);
            cfg.ratios.truncate(nl);
            cfg.kv_src.truncate(nl);
            cfg.topk_src.truncate(nl);
            cfg.is_dense.truncate(nl);
            cfg.n_ff_dense.truncate(nl);
            cfg.swiglu_clamp_per_layer.truncate(nl);
        }
        let engram_cap = std::env::var("TLLM_HY4_ENGRAM_ROWS_CAP").ok().and_then(|v| v.parse::<usize>().ok());
        let w = opts.ordinals.len();
        ensure!(w >= 1, "hy_v4_flash needs at least one GPU");
        let has_moe = cfg.is_dense.iter().any(|&d| !d);
        if has_moe {
            ensure!(w <= cfg.n_experts, "{} GPUs but only {} experts", w, cfg.n_experts);
        }
        let max_context = opts.max_context.min(cfg.max_context).max(256);
        let min_ratio = cfg.ratios.iter().copied().filter(|&r| r > 0).min().unwrap_or(1);
        let score_cap = max_context / min_ratio + 2;
        let max_rows = opts.max_rows.clamp(1, ((256usize << 20) / 4 / score_cap).max(1));
        let ratio_list = distinct_nonzero_ratios(&cfg);
        let tp = TpGroup::new(&opts.ordinals)?;
        let min_total_vram =
            tp.ctxs.iter().filter_map(|c| c.mem_get_info().ok().map(|(_, t)| t as u64)).min().unwrap_or(u64::MAX);
        let max_rows = if min_total_vram <= (28u64 << 30) { max_rows.min(128) } else { max_rows };
        let t0 = std::time::Instant::now();
        let n = cfg.hidden;
        let per_e = if has_moe { cfg.n_experts.div_ceil(w) } else { 0 };
        // If `tllm-gguf` did not auto-attach `ple.file` (e.g. case-sensitive `*En*` on Linux), open it directly.
        let engram_gguf: Option<Arc<Gguf>> = if cfg.engram.is_some() {
            if g.has_tensor("per_layer_token_embd.weight") {
                Some(Arc::clone(&g))
            } else if let Some(ref fname) = cfg.engram.as_ref().and_then(|e| e.file.clone()) {
                let extra = model_path.parent().map_or_else(|| std::path::PathBuf::from(fname), |d| d.join(fname));
                let eg = Arc::new(
                    Gguf::open(&extra).with_context(|| format!("hy_v4_flash: opening ple.file {}", extra.display()))?,
                );
                ensure!(
                    eg.has_tensor("per_layer_token_embd.weight"),
                    "hy_v4_flash: ple.file {} is missing `per_layer_token_embd.weight`",
                    extra.display()
                );
                Some(eg)
            } else {
                bail!("hy_v4_flash: Engram table `per_layer_token_embd.weight` is missing");
            }
        } else {
            None
        };
        let e_rows_total = match &engram_gguf {
            Some(eg) => eg.tensor("per_layer_token_embd.weight")?.dims[1] as usize,
            None => 0,
        };
        let per_r = e_rows_total.div_ceil(w).max(1);
        let (ctxs, streams) = (&tp.ctxs, &tp.streams);

        let load_rank = |gi: usize| -> Result<(DevW, usize, usize, usize)> {
            // SAFETY: bind this worker thread to its own GPU context before any CUDA or pinned-RAM calls.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, thread context binding
            let rc = unsafe { cu::cuCtxSetCurrent(ctxs[gi].cu_ctx()) };
            ensure!(rc == cu::CUresult::CUDA_SUCCESS, "hy_v4_flash: cuCtxSetCurrent failed for rank {gi}: {rc:?}");
            let s = streams[gi].clone();
            let lk = Hy4Kernels::load(&s, opts.cc)?;
            let canon = CanonicalLinear::load(s.context()).unwrap_or_else(|e| {
                tracing::warn!("hy_v4_flash: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
                None
            });
            let i8moe = if has_moe && W4MarlinKernels::i8tc_enabled() && cfg.n_experts <= 512 {
                I8MoeKernels::load(s.context()).unwrap_or_else(|e| {
                    tracing::warn!("hy_v4_flash: I8MoeKernels PTX failed to load ({e}); using legacy MoE kernels");
                    None
                })
            } else {
                None
            };
            let has_iq2_exps = has_moe
                && (0..cfg.n_layers).any(|il| {
                    if cfg.is_dense[il] {
                        return false;
                    }
                    let p = format!("blk.{il}");
                    let (Ok(gt), Ok(ut), Ok(dt)) = (
                        g.tensor(&format!("{p}.ffn_gate_exps.weight")),
                        g.tensor(&format!("{p}.ffn_up_exps.weight")),
                        g.tensor(&format!("{p}.ffn_down_exps.weight")),
                    ) else {
                        return false;
                    };
                    is_native_iq2xxs_moe(gt.ty, ut.ty, dt.ty, gt.dims[0] as usize, dt.dims[0] as usize, cfg.n_experts)
                });
            let iq2xxs = if has_iq2_exps && i8moe.is_some() && native_iq2xxs_enabled() {
                Iq2XxsNativeKernels::load(s.context()).unwrap_or_else(|e| {
                    tracing::warn!("hy_v4_flash: Iq2XxsNativeKernels PTX failed to load ({e}); using Iq2XxsQ4");
                    None
                })
            } else {
                None
            };
            let (e_lo, e_hi) = if has_moe {
                let lo = (gi * per_e).min(cfg.n_experts - 1);
                let hi = ((gi + 1) * per_e).min(cfg.n_experts);
                ensure!(lo < hi, "GPU {gi} would hold no experts");
                (lo, hi)
            } else {
                (0, 0)
            };

            let token_embd = load_w(&g, &s, "token_embd.weight")?;
            let mut lm = if g.has_tensor("output.weight") { Some(load_w(&g, &s, "output.weight")?) } else { None };
            let output_norm = load_vec(&g, &s, "output_norm.weight")?;
            let load_hc_mixer = |prefix: &str, allow_read_only: bool| -> Result<HcDev> {
                let fn_w = load_w(&g, &s, &format!("{prefix}_fn.weight"))?;
                ensure!(fn_w.n_in == cfg.hc * n, "hy_v4_flash: bad {prefix}_fn n_in ({} != {})", fn_w.n_in, cfg.hc * n);
                let (_, base) = load_f32_vec(&g, &s, &format!("{prefix}_base.weight"))?;
                let (_, scale) = load_f32_vec(&g, &s, &format!("{prefix}_scale.weight"))?;
                let sinkhorn_out = (2 + cfg.hc) * cfg.hc;
                let id_out = 2 * cfg.hc;
                match (fn_w.n_out, base.len(), scale.len()) {
                    (o, 24, 3) if o == sinkhorn_out => {
                        let all: Vec<f32> = base.iter().chain(scale.iter()).copied().collect();
                        Ok(HcDev { fn_w, kind: HcKind::Sinkhorn24, hcw: s.clone_htod(&all)? })
                    }
                    (o, b, 2) if o == id_out && b == id_out => {
                        let all: Vec<f32> = base.iter().chain(scale.iter()).copied().collect();
                        Ok(HcDev { fn_w, kind: HcKind::IdentityPrePost, hcw: s.clone_htod(&all)? })
                    }
                    (o, b, 1) if allow_read_only && o == cfg.hc && b == cfg.hc => {
                        let all: Vec<f32> = base.iter().chain(scale.iter()).copied().collect();
                        Ok(HcDev { fn_w, kind: HcKind::ReadOnly, hcw: s.clone_htod(&all)? })
                    }
                    _ => bail!(
                        "hy_v4_flash: unsupported {prefix} HC shapes: fn=({}, {}), base={}, scale={}",
                        fn_w.n_in,
                        fn_w.n_out,
                        base.len(),
                        scale.len()
                    ),
                }
            };
            let hc_head = if g.has_tensor("output_hc_fn.weight") {
                HcHeadDev::Mixer(load_hc_mixer("output_hc", true)?)
            } else if g.has_tensor("hc_head_fn.weight") {
                HcHeadDev::Mixer(load_hc_mixer("hc_head", true)?)
            } else if g.has_tensor("hc_head_read.weight") {
                let (_, wv) = load_f32_vec(&g, &s, "hc_head_read.weight")?;
                ensure!(wv.len() == cfg.hc, "hy_v4_flash: bad hc_head_read shape ({} != {})", wv.len(), cfg.hc);
                let mut rows_buf = vec![0.0f32; max_rows * 24];
                for r in 0..max_rows {
                    rows_buf[r * 24..r * 24 + cfg.hc].copy_from_slice(&wv);
                }
                HcHeadDev::ReadMix(s.clone_htod(&rows_buf)?)
            } else {
                HcHeadDev::LastLayerMix
            };

            let mut saw_mla_absorb = false;
            let mut saw_mla_swa = false;
            let mut saw_mla_global = false;
            let mut saw_unwired_attn_gate = false;
            let mut saw_comp_ape = false;
            let mut saw_engram_extras = false;

            let mut layers = Vec::with_capacity(cfg.n_layers);
            for il in 0..cfg.n_layers {
                let p = format!("blk.{il}");
                let nh_l = cfg.n_head_at(il);
                let hc_of = |kind: &str| -> Result<HcDev> { load_hc_mixer(&format!("{p}.hc_{kind}"), false) };

                let sinks = if g.has_tensor(&format!("{p}.attn_sinks.weight")) {
                    let (sv, host_s) = load_f32_vec(&g, &s, &format!("{p}.attn_sinks.weight"))?;
                    ensure!(
                        host_s.len() == nh_l,
                        "hy_v4_flash: {p}.attn_sinks length {} != layer n_head {nh_l}",
                        host_s.len()
                    );
                    sv
                } else {
                    // Absent sinks act as a true no-op (`exp(-inf - max) == 0`).
                    s.clone_htod(&vec![f32::NEG_INFINITY; nh_l])?
                };
                let wkv_name = if g.has_tensor(&format!("{p}.attn_kv.weight")) {
                    format!("{p}.attn_kv.weight")
                } else {
                    format!("{p}.attn_kv_a_mqa.weight")
                };
                let wq_a = load_w(&g, &s, &format!("{p}.attn_q_a.weight"))?;
                let q_a_norm = load_vec(&g, &s, &format!("{p}.attn_q_a_norm.weight"))?;
                let wq_b = load_w(&g, &s, &format!("{p}.attn_q_b.weight"))?;
                let wkv = load_w(&g, &s, &wkv_name)?;
                let attn_gate = if g.has_tensor(&format!("{p}.attn_gate.weight")) {
                    let ag = load_w(&g, &s, &format!("{p}.attn_gate.weight"))?;
                    ensure!(ag.n_in == n, "hy_v4_flash: {p}.attn_gate n_in={} != hidden={n}", ag.n_in);
                    if cfg.value_dim_mla > 0 {
                        ensure!(
                            ag.n_out == nh_l * cfg.value_dim_mla,
                            "hy_v4_flash: {p}.attn_gate n_out={} != {nh_l} * value_dim_mla ({})",
                            ag.n_out,
                            cfg.value_dim_mla
                        );
                    }
                    Some(ag)
                } else {
                    None
                };
                let kb_name = format!("{p}.attn_k_b.weight");
                let vb_name = format!("{p}.attn_v_b.weight");
                let kv_norm_name = format!("{p}.attn_kv_a_norm.weight");
                let (kv_norm, mla_absorb) = if g.has_tensor(&kb_name) && g.has_tensor(&vb_name) {
                    let kb_t = g.tensor(&kb_name)?;
                    let vb_t = g.tensor(&vb_name)?;
                    let dims = MlaDims {
                        n_heads: nh_l,
                        kv_lora: cfg.kv_lora,
                        qk_nope: cfg.key_dim_mla.saturating_sub(cfg.rope_dim),
                        qk_rope: cfg.rope_dim,
                        v_dim: cfg.value_dim_mla,
                    };
                    ensure!(
                        dims.kernel_supported(),
                        "hy_v4_flash: {p} absorbed MLA dims {:?} unsupported by MlaKernels",
                        dims
                    );
                    ensure!(
                        kb_t.dims == [dims.qk_nope as u64, dims.kv_lora as u64, nh_l as u64],
                        "hy_v4_flash: {kb_name} dims {:?} != [{}, {}, {nh_l}]",
                        kb_t.dims,
                        dims.qk_nope,
                        dims.kv_lora
                    );
                    ensure!(
                        vb_t.dims == [dims.kv_lora as u64, dims.v_dim as u64, nh_l as u64],
                        "hy_v4_flash: {vb_name} dims {:?} != [{}, {}, {nh_l}]",
                        vb_t.dims,
                        dims.kv_lora,
                        dims.v_dim
                    );
                    ensure!(
                        wkv.n_out == dims.row(),
                        "hy_v4_flash: {p} wkv n_out={} != mla row={}",
                        wkv.n_out,
                        dims.row()
                    );
                    ensure!(
                        wq_b.n_out == dims.n_heads * dims.q_head(),
                        "hy_v4_flash: {p} wq_b n_out={} != {} * {}",
                        wq_b.n_out,
                        dims.n_heads,
                        dims.q_head()
                    );
                    let (kv_norm_dev, kv_norm_host) = load_f32_vec(&g, &s, &kv_norm_name)?;
                    ensure!(
                        kv_norm_host.len() == dims.kv_lora,
                        "hy_v4_flash: {kv_norm_name} len {} != kv_lora {}",
                        kv_norm_host.len(),
                        dims.kv_lora
                    );
                    let proj = if dims.bf16_supported() {
                        let kb = host_bf16(&g, &kb_name)?;
                        let vb = host_bf16(&g, &vb_name)?;
                        ensure!(
                            kb.len() == dims.n_heads * dims.kv_lora * dims.qk_nope,
                            "hy_v4_flash: {kb_name} len {} mismatch",
                            kb.len()
                        );
                        ensure!(
                            vb.len() == dims.n_heads * dims.kv_lora * dims.v_dim,
                            "hy_v4_flash: {vb_name} len {} mismatch",
                            vb.len()
                        );
                        MlaWeights::Bf16(MlaProjBf16 {
                            k_b: s.clone_htod(&kb)?,
                            v_b: s.clone_htod(&vb)?,
                            kv_norm: kv_norm_dev,
                        })
                    } else {
                        let kb = host_f32(&g, &kb_name)?;
                        let vb = host_f32(&g, &vb_name)?;
                        ensure!(
                            kb.len() == dims.n_heads * dims.kv_lora * dims.qk_nope,
                            "hy_v4_flash: {kb_name} len {} mismatch",
                            kb.len()
                        );
                        ensure!(
                            vb.len() == dims.n_heads * dims.kv_lora * dims.v_dim,
                            "hy_v4_flash: {vb_name} len {} mismatch",
                            vb.len()
                        );
                        MlaWeights::F32(MlaProj {
                            k_b: s.clone_htod(&kb)?,
                            v_b: s.clone_htod(&vb)?,
                            kv_norm: kv_norm_dev,
                        })
                    };
                    saw_mla_absorb = true;
                    if cfg.swa_pattern[il] {
                        saw_mla_swa = true;
                    } else {
                        saw_mla_global = true;
                    }
                    // Keep `proj.kv_norm()` as the sole device copy when absorbed MLA is active.
                    (alloc_f(&s, 1)?, Some(MlaLayerDev { dims, proj }))
                } else {
                    if attn_gate.is_some() {
                        saw_unwired_attn_gate = true;
                    }
                    (load_vec(&g, &s, &kv_norm_name)?, None)
                };
                let attn_out = if g.has_tensor(&format!("{p}.attn_output_a.weight")) {
                    let name = format!("{p}.attn_output_a.weight");
                    let t = g.tensor(&name)?;
                    let in_g = t.dims[0] as usize;
                    let o_lora = t.dims[1] as usize;
                    let groups = t.dims.iter().skip(2).map(|&d| d as usize).product::<usize>().max(1);
                    let per = t.ty.bytes_for((in_g * o_lora) as u64);
                    let raw = g.tensor_bytes(t)?;
                    ensure!(raw.len() == per * groups, "{name}: bad byte size");
                    let wo_a = (0..groups)
                        .map(|grp| {
                            QuantWeight::from_raw_slice(
                                t.ty,
                                &raw[grp * per..(grp + 1) * per],
                                in_g,
                                o_lora,
                                &s,
                                IsqMode::None,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    AttnOutDev::Grouped {
                        wo_a,
                        wo_b: load_w(&g, &s, &format!("{p}.attn_output_b.weight"))?,
                        o_groups: groups,
                        o_lora,
                    }
                } else {
                    AttnOutDev::Direct { wo: load_w(&g, &s, &format!("{p}.attn_output.weight"))? }
                };

                let comp = if cfg.kv_src[il] == il as i32 {
                    let comp_kv_name = if g.has_tensor(&format!("{p}.indexer_compressor_value.weight")) {
                        format!("{p}.indexer_compressor_value.weight")
                    } else {
                        format!("{p}.attn_compressor_kv.weight")
                    };
                    let comp_gate_name = if g.has_tensor(&format!("{p}.indexer_compressor_gate.weight")) {
                        Some(format!("{p}.indexer_compressor_gate.weight"))
                    } else if g.has_tensor(&format!("{p}.attn_compressor_gate.weight")) {
                        Some(format!("{p}.attn_compressor_gate.weight"))
                    } else {
                        None
                    };
                    let comp_norm_name = if g.has_tensor(&format!("{p}.indexer_compressor_norm.weight")) {
                        format!("{p}.indexer_compressor_norm.weight")
                    } else {
                        format!("{p}.attn_compressor_norm.weight")
                    };
                    let ape = load_opt_f32_vec(&g, &s, &format!("{p}.indexer_compressor_ape.weight"))?;
                    if ape.is_some() {
                        saw_comp_ape = true;
                    }
                    Some(CompDev {
                        wkv: load_w(&g, &s, &comp_kv_name)?,
                        wgate: match comp_gate_name {
                            Some(gn) if cfg.ratios[il] > 1 => Some(load_w(&g, &s, &gn)?),
                            _ => None,
                        },
                        norm: load_vec(&g, &s, &comp_norm_name)?,
                        ape,
                        idx_k: load_w(&g, &s, &format!("{p}.indexer.attn_k.weight"))?,
                        idx_k_norm: load_vec(&g, &s, &format!("{p}.indexer.k_norm.weight"))?,
                    })
                } else {
                    None
                };
                let idx = if cfg.topk_src[il] == il as i32 {
                    Some((
                        load_w(&g, &s, &format!("{p}.indexer.attn_q_b.weight"))?,
                        load_w(&g, &s, &format!("{p}.indexer.proj.weight"))?,
                    ))
                } else {
                    None
                };
                let engram = if let Some(ec) = cfg.engram.as_ref().filter(|e| e.index_of(il).is_some()) {
                    let (gate, gh) = load_f32_vec(&g, &s, &format!("{p}.engram_gate.weight"))?;
                    let kv_b = load_opt_f32_vec(&g, &s, &format!("{p}.engram_kv_b.weight"))?;
                    let hc_scale = load_opt_f32_vec(&g, &s, &format!("{p}.engram_hc_scale.weight"))?;
                    let lookup_norm = load_opt_f32_vec(&g, &s, &format!("{p}.engram_lookup_norm.weight"))?;
                    let pre_gamma = load_opt_f32_vec(&g, &s, &format!("{p}.engram_pre_gamma.weight"))?;
                    let kv = load_w(&g, &s, &format!("{p}.engram_kv.weight"))?;
                    ensure!(
                        gh.len() == cfg.hc * n || kv_b.is_some(),
                        "hy_v4_flash: bad {p}.engram_gate shape ({} != {})",
                        gh.len(),
                        cfg.hc * n
                    );
                    let ew = EngramLayerW { kv, kv_b, gate, hc_scale, lookup_norm, pre_gamma };
                    if !ew.is_dsv4_layout(cfg.hc, n) && !ew.is_hy4_layout(cfg.hc, n, ec.n_cols(), ec.head_dim) {
                        saw_engram_extras = true;
                        if gi == 0 {
                            tracing::warn!(
                                layer = il,
                                kv_in = ew.kv.n_in,
                                kv_out = ew.kv.n_out,
                                kv_b_len = ?ew.kv_b.as_ref().map(CudaSlice::len),
                                gate_len = ew.gate.len(),
                                hc_scale_len = ?ew.hc_scale.as_ref().map(CudaSlice::len),
                                lookup_norm_len = ?ew.lookup_norm.as_ref().map(CudaSlice::len),
                                pre_gamma_len = ?ew.pre_gamma.as_ref().map(CudaSlice::len),
                                expected_cols_x_hd = ec.n_cols() * ec.head_dim,
                                expected_kv_out = (cfg.hc + 1) * n,
                                expected_hc_x_n = cfg.hc * n,
                                "hy_v4_flash: Engram layer shape matches neither DeepSeek-V4.1 nor Hy4.1 layout; skipping Engram apply"
                            );
                        }
                    }
                    Some(ew)
                } else {
                    None
                };
                let post_attn_norm = load_opt_f32_vec(&g, &s, &format!("{p}.post_attention_norm.weight"))?;
                let post_ffn_norm = load_opt_f32_vec(&g, &s, &format!("{p}.post_ffw_norm.weight"))?;

                let ffn = if cfg.is_dense[il] {
                    let gate = load_w(&g, &s, &format!("{p}.ffn_gate.weight"))?;
                    let n_ff = gate.n_out;
                    FfnDev::Dense(DenseFfnDev {
                        gate,
                        up: load_w(&g, &s, &format!("{p}.ffn_up.weight"))?,
                        down: load_w(&g, &s, &format!("{p}.ffn_down.weight"))?,
                        n_ff,
                    })
                } else {
                    let routed_down = if g.has_tensor(&format!("{p}.ffn_routed_down.weight")) {
                        Some(load_w(&g, &s, &format!("{p}.ffn_routed_down.weight"))?)
                    } else {
                        None
                    };
                    let routed_norm = if g.has_tensor(&format!("{p}.ffn_routed_norm.weight")) {
                        Some(load_vec(&g, &s, &format!("{p}.ffn_routed_norm.weight"))?)
                    } else {
                        None
                    };
                    let routed_up = if g.has_tensor(&format!("{p}.ffn_routed_up.weight")) {
                        Some(load_w(&g, &s, &format!("{p}.ffn_routed_up.weight"))?)
                    } else {
                        None
                    };
                    let g_t = g.tensor(&format!("{p}.ffn_gate_exps.weight"))?;
                    let d_t = g.tensor(&format!("{p}.ffn_down_exps.weight"))?;
                    let exp_in = g_t.dims[0] as usize;
                    let n_ff = d_t.dims[0] as usize;
                    let exp_out = d_t.dims[1] as usize;
                    if let Some(rd) = &routed_down {
                        ensure!(
                            rd.n_in == n && rd.n_out == exp_in,
                            "hy_v4_flash: {p}.ffn_routed_down [{}, {}] != [{n}, {exp_in}]",
                            rd.n_in,
                            rd.n_out
                        );
                    } else {
                        ensure!(exp_in == n, "hy_v4_flash: {p}.ffn_gate_exps n_in={exp_in} != hidden={n}");
                    }
                    if let Some(ru) = &routed_up {
                        ensure!(
                            ru.n_in == exp_out && ru.n_out == n,
                            "hy_v4_flash: {p}.ffn_routed_up [{}, {}] != [{exp_out}, {n}]",
                            ru.n_in,
                            ru.n_out
                        );
                    } else {
                        ensure!(exp_out == n, "hy_v4_flash: {p}.ffn_down_exps n_out={exp_out} != hidden={n}");
                    }
                    let bias = if g.has_tensor(&format!("{p}.exp_probs_b.bias")) {
                        load_vec(&g, &s, &format!("{p}.exp_probs_b.bias"))?
                    } else {
                        alloc_f(&s, cfg.n_experts)?
                    };
                    let (sh_gate, sh_up, sh_down, n_ff_shared) = if g.has_tensor(&format!("{p}.ffn_gate_shexp.weight"))
                    {
                        let sg = load_w(&g, &s, &format!("{p}.ffn_gate_shexp.weight"))?;
                        let ns = sg.n_out;
                        (
                            Some(sg),
                            Some(load_w(&g, &s, &format!("{p}.ffn_up_shexp.weight"))?),
                            Some(load_w(&g, &s, &format!("{p}.ffn_down_shexp.weight"))?),
                            ns,
                        )
                    } else {
                        (None, None, None, 0)
                    };
                    FfnDev::Moe(MoeFfnDev {
                        router: load_w(&g, &s, &format!("{p}.ffn_gate_inp.weight"))?,
                        bias,
                        routed_down,
                        routed_norm,
                        routed_up,
                        experts: MoeExperts::Pending,
                        sh_gate,
                        sh_up,
                        sh_down,
                        exp_in,
                        exp_out,
                        n_ff,
                        n_ff_shared,
                    })
                };

                layers.push(LayerW {
                    attn_norm: load_vec(&g, &s, &format!("{p}.attn_norm.weight"))?,
                    post_attn_norm,
                    sinks,
                    wq_a,
                    q_a_norm,
                    wq_b,
                    wkv,
                    kv_norm,
                    attn_gate,
                    mla_absorb,
                    attn_out,
                    hc_attn: hc_of("attn")?,
                    hc_ffn: hc_of("ffn")?,
                    comp,
                    idx,
                    engram,
                    ffn_norm: load_vec(&g, &s, &format!("{p}.ffn_norm.weight"))?,
                    post_ffn_norm,
                    ffn,
                });
            }

            if gi == 0 && saw_mla_absorb && saw_mla_global {
                tracing::warn!(
                    swa_layers = saw_mla_swa,
                    global_layers = saw_mla_global,
                    window = cfg.window,
                    top_k = cfg.idx_top_k,
                    "hy_v4_flash: absorbed MLA uses hy4_mla_attn_sinks_f32 (exact attn_sinks, interleaved NORM RoPE, \
                     and SWA window; IndexPool kpool/top-k selection on sparse layers is not yet wired for long context)"
                );
            }
            if gi == 0 && (saw_unwired_attn_gate || saw_comp_ape || saw_engram_extras) {
                tracing::warn!(
                    attn_gate = saw_unwired_attn_gate,
                    comp_ape = saw_comp_ape,
                    engram_extras = saw_engram_extras,
                    kpool_select_tail = cfg.idx_kpool_select_tail,
                    "hy_v4_flash: loaded real Hy4.1-flash tensors/metadata that still need dedicated kernel wiring before exact forward parity"
                );
            }

            let engram = if let Some(ec) = &cfg.engram {
                let eg = engram_gguf.as_ref().context("missing Engram GGUF")?;
                let tensor_name = "per_layer_token_embd.weight";
                let t = eg.tensor(tensor_name)?;
                ensure!(t.dims.len() >= 2, "{tensor_name}: expected at least 2 dims, got {:?}", t.dims);
                let cols = t.dims[0] as usize;
                ensure!(
                    cols == ec.head_dim,
                    "hy_v4_flash: {tensor_name} width {cols} != engram head_dim {}",
                    ec.head_dim
                );
                let rb = t.ty.bytes_for(t.dims[0]);
                let (lo, mut hi) = ((gi * per_r).min(e_rows_total), ((gi + 1) * per_r).min(e_rows_total));
                if let Some(cap) = engram_cap {
                    hi = hi.min(lo + cap);
                }
                let raw = eg.tensor_bytes(t)?;
                ensure!(raw.len() >= hi.saturating_mul(rb), "{tensor_name}: byte size {} < {}", raw.len(), hi * rb);
                let shard_bytes = (hi.saturating_sub(lo)).saturating_mul(rb) as u64;
                let free_vram = s.context().mem_get_info().map(|(f, _)| f as u64).unwrap_or(0);
                let override_env = std::env::var("TLLM_HY4_ENGRAM_HOST").ok();
                if engram_use_host(shard_bytes, free_vram, override_env.as_deref()) {
                    tracing::info!(
                        rank = gi,
                        rows = hi.saturating_sub(lo),
                        lo,
                        hi,
                        shard_mib = format_args!("{:.1}", shard_bytes as f64 / (1u64 << 20) as f64),
                        free_mib = format_args!("{:.1}", free_vram as f64 / (1u64 << 20) as f64),
                        ty = ?t.ty,
                        "hy_v4_flash: keeping Engram shard on host mmap (zero-VRAM gather)"
                    );
                    Some(EngramShard::Host {
                        gguf: Arc::clone(eg),
                        tensor_name: tensor_name.to_string(),
                        ty: t.ty,
                        cols,
                        row_bytes: rb,
                        lo,
                        hi,
                    })
                } else {
                    Some(EngramShard::Gpu { bytes: upload_padded(&s, &raw[lo * rb..hi * rb])?, ty: t.ty, lo, hi })
                }
            } else {
                None
            };

            if let Some(c) = &canon {
                let mut net_extra = 0usize;
                let mut peak_one = 0usize;
                let mut account = |w: &QuantWeight| {
                    if w.n_out < 64 {
                        return;
                    }
                    let est = canon_repack_bytes(w);
                    if est > 0 {
                        net_extra = net_extra.saturating_add(est.saturating_sub(w.bytes.len()));
                        peak_one = peak_one.max(est);
                    }
                };
                if let Some(w) = lm.as_ref() {
                    account(w);
                }
                for lw in &layers {
                    account(&lw.wq_a);
                    account(&lw.wq_b);
                    account(&lw.wkv);
                    match &lw.attn_out {
                        AttnOutDev::Grouped { wo_a, wo_b, .. } => {
                            for w in wo_a {
                                account(w);
                            }
                            account(wo_b);
                        }
                        AttnOutDev::Direct { wo } => account(wo),
                    }
                    if let Some(cw) = lw.comp.as_ref() {
                        account(&cw.wkv);
                        if let Some(w) = cw.wgate.as_ref() {
                            account(w);
                        }
                        account(&cw.idx_k);
                    }
                    if let Some((q, p)) = lw.idx.as_ref() {
                        account(q);
                        account(p);
                    }
                    match &lw.ffn {
                        FfnDev::Dense(df) => {
                            account(&df.gate);
                            account(&df.up);
                            account(&df.down);
                        }
                        FfnDev::Moe(mf) => {
                            if let Some(w) = mf.routed_down.as_ref() {
                                account(w);
                            }
                            if let Some(w) = mf.routed_up.as_ref() {
                                account(w);
                            }
                            if let Some(w) = mf.sh_gate.as_ref() {
                                account(w);
                            }
                            if let Some(w) = mf.sh_up.as_ref() {
                                account(w);
                            }
                            if let Some(w) = mf.sh_down.as_ref() {
                                account(w);
                            }
                        }
                    }
                }
                let extra = net_extra.saturating_add(peak_one);
                let fits = peak_one > 0
                    && s.context()
                        .mem_get_info()
                        .is_ok_and(|(free, _)| (free as u64) > (extra as u64).saturating_add(3u64 << 30));
                if fits {
                    let mut n_rep = 0usize;
                    let t0_r = std::time::Instant::now();
                    let mut try_rep = |w: &mut QuantWeight| -> Result<()> {
                        if w.n_out < 64 || !w.n_in.is_multiple_of(32) {
                            return Ok(());
                        }
                        if c.repack(&s, w)? {
                            n_rep += 1;
                        }
                        Ok(())
                    };
                    if let Some(w) = lm.as_mut() {
                        try_rep(w)?;
                    }
                    for lw in &mut layers {
                        try_rep(&mut lw.wq_a)?;
                        try_rep(&mut lw.wq_b)?;
                        try_rep(&mut lw.wkv)?;
                        match &mut lw.attn_out {
                            AttnOutDev::Grouped { wo_a, wo_b, .. } => {
                                for w in wo_a {
                                    try_rep(w)?;
                                }
                                try_rep(wo_b)?;
                            }
                            AttnOutDev::Direct { wo } => try_rep(wo)?,
                        }
                        if let Some(cw) = lw.comp.as_mut() {
                            try_rep(&mut cw.wkv)?;
                            if let Some(w) = cw.wgate.as_mut() {
                                try_rep(w)?;
                            }
                            try_rep(&mut cw.idx_k)?;
                        }
                        if let Some((q, p)) = lw.idx.as_mut() {
                            try_rep(q)?;
                            try_rep(p)?;
                        }
                        match &mut lw.ffn {
                            FfnDev::Dense(df) => {
                                try_rep(&mut df.gate)?;
                                try_rep(&mut df.up)?;
                                try_rep(&mut df.down)?;
                            }
                            FfnDev::Moe(mf) => {
                                if let Some(w) = mf.routed_down.as_mut() {
                                    try_rep(w)?;
                                }
                                if let Some(w) = mf.routed_up.as_mut() {
                                    try_rep(w)?;
                                }
                                if let Some(w) = mf.sh_gate.as_mut() {
                                    try_rep(w)?;
                                }
                                if let Some(w) = mf.sh_up.as_mut() {
                                    try_rep(w)?;
                                }
                                if let Some(w) = mf.sh_down.as_mut() {
                                    try_rep(w)?;
                                }
                            }
                        }
                    }
                    if n_rep > 0 {
                        s.synchronize()?;
                        tracing::info!(
                            rank = gi,
                            repacked = n_rep,
                            ms = format_args!("{:.1}", t0_r.elapsed().as_secs_f64() * 1e3),
                            "hy_v4_flash: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                        );
                    }
                }
            }

            // ---- routed experts: native IQ2_XXS (66 B/256) or UnifiedMoeLayer::Resident, else Tiered ----
            let mut n_res_unified = 0usize;
            let mut n_res_native_iq2 = 0usize;
            let mut n_tiered = 0usize;
            let mut n_res_raw = 0usize;
            if has_moe {
                let n_local = e_hi - e_lo;
                let free = s.context().mem_get_info()?.0 as u64;
                let reserve =
                    std::env::var("TLLM_HY4_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(3000) << 20;
                let tiered_reserve =
                    std::env::var("TLLM_HY4_TIERED_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512)
                        << 20;
                let tiered_slots_override =
                    std::env::var("TLLM_HY4_TIERED_SLOTS").ok().and_then(|v| v.parse::<usize>().ok());

                let max_qa = layers.iter().map(|lw| lw.wq_a.n_out).max().unwrap_or(1);
                let (max_exp_in, max_exp_out, max_n_ff, max_n_sh, has_latent) = layer_scratch_dims(&layers, cfg.hidden);
                let mut scratch_est_bytes = estimate_hy4_scratch_bytes(
                    &cfg,
                    max_qa,
                    max_exp_in,
                    max_exp_out,
                    max_n_ff,
                    max_n_sh,
                    max_rows,
                    score_cap,
                    has_latent,
                    canon.is_some() && i8moe.is_some(),
                );
                if saw_mla_absorb {
                    let mla_row = cfg.kv_lora + cfg.rope_dim;
                    let mla_pool_blocks = max_context.min(8192).div_ceil(MLA_BLOCK_SIZE).max(1);
                    let mla_extra_elems = max_rows * cfg.n_head * (mla_row + cfg.kv_lora + cfg.value_dim_mla + 1)
                        + max_rows * cfg.rope_dim * 3
                        + max_rows * 2
                        + max_rows * mla_pool_blocks;
                    let n_mla_layers = layers.iter().filter(|lw| lw.mla_absorb.is_some()).count();
                    let mla_pool_est =
                        (n_mla_layers * mla_pool_blocks * MlaPool::bytes_per_block(MLA_BLOCK_SIZE, mla_row)) as u64;
                    scratch_est_bytes =
                        scratch_est_bytes.saturating_add((mla_extra_elems * 4) as u64).saturating_add(mla_pool_est);
                }
                let effective_reserve =
                    reserve.max(tiered_reserve.saturating_add(scratch_est_bytes).saturating_add(512u64 << 20));
                let mut budget = match std::env::var("TLLM_HY4_EXPERT_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok())
                {
                    Some(mb) => mb << 20,
                    None => free.saturating_sub(effective_reserve),
                };

                let mut peak_per_raw = 0usize;
                let mut layer_i8_need = vec![0u64; cfg.n_layers];
                let mut layer_i8_slot_bytes = vec![0u64; cfg.n_layers];
                let mut layer_native_iq2_need = vec![0u64; cfg.n_layers];
                for il in 0..cfg.n_layers {
                    if cfg.is_dense[il] {
                        continue;
                    }
                    let p = format!("blk.{il}");
                    let g_t = g.tensor(&format!("{p}.ffn_gate_exps.weight"))?;
                    let u_t = g.tensor(&format!("{p}.ffn_up_exps.weight"))?;
                    let d_t = g.tensor(&format!("{p}.ffn_down_exps.weight"))?;
                    let exp_in = g_t.dims[0] as usize;
                    let n_ff = d_t.dims[0] as usize;
                    let exp_out = d_t.dims[1] as usize;
                    if let FfnDev::Moe(mf) = &layers[il].ffn {
                        if let Some(rd) = &mf.routed_down {
                            ensure!(
                                rd.n_in == n && rd.n_out == exp_in,
                                "hy_v4_flash: {p}.ffn_routed_down [{}, {}] != [{n}, {exp_in}]",
                                rd.n_in,
                                rd.n_out
                            );
                        } else {
                            ensure!(exp_in == n, "hy_v4_flash: {p}.ffn_gate_exps n_in={exp_in} != hidden={n}");
                        }
                        if let Some(ru) = &mf.routed_up {
                            ensure!(
                                ru.n_in == exp_out && ru.n_out == n,
                                "hy_v4_flash: {p}.ffn_routed_up [{}, {}] != [{exp_out}, {n}]",
                                ru.n_in,
                                ru.n_out
                            );
                        } else {
                            ensure!(exp_out == n, "hy_v4_flash: {p}.ffn_down_exps n_out={exp_out} != hidden={n}");
                        }
                    }
                    peak_per_raw = peak_per_raw
                        .max(g_t.ty.bytes_for((exp_in * n_ff) as u64))
                        .max(u_t.ty.bytes_for((exp_in * n_ff) as u64))
                        .max(d_t.ty.bytes_for((n_ff * exp_out) as u64));
                    if iq2xxs.is_some()
                        && i8moe.is_some()
                        && is_native_iq2xxs_moe(g_t.ty, u_t.ty, d_t.ty, exp_in, n_ff, cfg.n_experts)
                    {
                        let bg = expert_slice_bytes(&g, &format!("{p}.ffn_gate_exps.weight"), e_lo, e_hi)?;
                        let bu = expert_slice_bytes(&g, &format!("{p}.ffn_up_exps.weight"), e_lo, e_hi)?;
                        let bd = expert_slice_bytes(&g, &format!("{p}.ffn_down_exps.weight"), e_lo, e_hi)?;
                        layer_native_iq2_need[il] =
                            (bg + bu
                                + bd
                                + 3 * cfg.n_experts * std::mem::size_of::<u64>()
                                + 3 * crate::quant::WEIGHT_PAD_BYTES) as u64;
                    }
                    let can_i8 = canon.is_some()
                        && i8moe.is_some()
                        && cfg.n_experts <= 512
                        && supports_i8_moe(g_t.ty, exp_in)
                        && supports_i8_moe(u_t.ty, exp_in)
                        && supports_i8_moe(d_t.ty, n_ff);
                    if can_i8 {
                        let bg = i8_expert_bytes(g_t.ty, exp_in, n_ff, n_local);
                        let bu = i8_expert_bytes(u_t.ty, exp_in, n_ff, n_local);
                        let bd = i8_expert_bytes(d_t.ty, n_ff, exp_out, n_local);
                        layer_i8_need[il] = (bg + bu + bd + 3 * 3 * cfg.n_experts * std::mem::size_of::<u64>()) as u64;
                        layer_i8_slot_bytes[il] = (W4MarlinKernels::i8tc_bytes(g_t.ty, exp_in, n_ff)
                            + W4MarlinKernels::i8tc_bytes(u_t.ty, exp_in, n_ff)
                            + W4MarlinKernels::i8tc_bytes(d_t.ty, n_ff, exp_out))
                            as u64;
                    }
                }
                let total_eff_need: u64 = (0..cfg.n_layers)
                    .map(|il| if layer_native_iq2_need[il] > 0 { layer_native_iq2_need[il] } else { layer_i8_need[il] })
                    .sum();
                let fits_all = total_eff_need <= budget;
                let need_any_repack =
                    (0..cfg.n_layers).any(|il| layer_i8_need[il] > 0 && (layer_native_iq2_need[il] == 0 || !fits_all));
                let min_tiered_slots = cfg.n_used.clamp(1, n_local) as u64;
                let mut repack_tmp = if canon.is_some() && i8moe.is_some() && peak_per_raw > 0 && need_any_repack {
                    Some(s.alloc_zeros::<u8>(peak_per_raw + 64)?)
                } else {
                    None
                };
                let t0_exp = std::time::Instant::now();
                let mut tiered_logged = false;
                for il in 0..cfg.n_layers {
                    if cfg.is_dense[il] {
                        continue;
                    }
                    let p = format!("blk.{il}");
                    let g_name = format!("{p}.ffn_gate_exps.weight");
                    let u_name = format!("{p}.ffn_up_exps.weight");
                    let d_name = format!("{p}.ffn_down_exps.weight");
                    let need_iq2 = layer_native_iq2_need[il];
                    let need_i8 = layer_i8_need[il];
                    let rem_min_tiered = if !fits_all {
                        layer_i8_slot_bytes[il + 1..].iter().sum::<u64>().saturating_mul(min_tiered_slots)
                    } else {
                        0
                    };
                    let experts = if need_iq2 > 0
                        && need_iq2 <= budget
                        && budget.saturating_sub(need_iq2) >= rem_min_tiered
                    {
                        budget -= need_iq2;
                        n_res_raw += 1;
                        n_res_native_iq2 += 1;
                        MoeExperts::ResidentRaw {
                            gate: load_experts(&g, &s, &g_name, e_lo, e_hi, true)?,
                            up: load_experts(&g, &s, &u_name, e_lo, e_hi, true)?,
                            down: load_experts(&g, &s, &d_name, e_lo, e_hi, true)?,
                        }
                    } else if need_i8 > 0 {
                        let can = canon.as_ref().context("missing CanonicalLinear for TLLM-INT8 MoE")?;
                        let tmp = repack_tmp.as_mut().context("missing repack temp buffer for TLLM-INT8 MoE")?;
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
                            // Once a layer enters Tiered, reserve all remaining VRAM for the tiered slot
                            // pool so smaller tail layers never steal from the pool budget.
                            budget = 0;
                            let rem_tiered = layer_i8_need[il..].iter().filter(|&&b| b > 0).count();
                            let slot_bytes = layer_i8_slot_bytes[il];
                            let ptr_table_bytes =
                                (3 * cfg.n_experts * std::mem::size_of::<u64>() * rem_tiered.max(1)) as u64;
                            let headroom = tiered_reserve
                                .saturating_add(scratch_est_bytes)
                                .saturating_add(ptr_table_bytes)
                                .saturating_add(slot_bytes);
                            let cur_free = s.context().mem_get_info()?.0 as u64;
                            ensure!(
                                cur_free > headroom.saturating_add(slot_bytes),
                                "hy_v4_flash: rank {gi} layer {il} tiered experts need at least {:.1} MiB for 1 VRAM \
                                 slot + {:.1} MiB headroom, but only {:.1} MiB VRAM is free",
                                slot_bytes as f64 / (1u64 << 20) as f64,
                                headroom as f64 / (1u64 << 20) as f64,
                                cur_free as f64 / (1u64 << 20) as f64
                            );
                            let pool_budget = cur_free.saturating_sub(headroom).saturating_sub(slot_bytes);
                            let per_layer_budget = pool_budget / (rem_tiered.max(1) as u64);
                            let n_slots = match tiered_slots_override {
                                Some(ov) => ov.clamp(1, n_local),
                                None => ((per_layer_budget / slot_bytes.max(1)).saturating_sub(1) as usize)
                                    .clamp(1, n_local),
                            };
                            if !tiered_logged {
                                tiered_logged = true;
                                tracing::info!(
                                    rank = gi,
                                    first_layer = il,
                                    rem_tiered,
                                    n_slots,
                                    top_k = cfg.n_used,
                                    slot_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                                    free_mib = format_args!("{:.1}", cur_free as f64 / (1u64 << 20) as f64),
                                    headroom_mib = format_args!("{:.1}", headroom as f64 / (1u64 << 20) as f64),
                                    "hy_v4_flash: falling back to UnifiedMoeLayer::Tiered \
                                     (pinned host RAM + bounded VRAM slots)"
                                );
                                if n_slots < cfg.n_used {
                                    tracing::warn!(
                                        rank = gi,
                                        n_slots,
                                        top_k = cfg.n_used,
                                        "hy_v4_flash: tiered VRAM slots < top_k; single-token decode will split into waves"
                                    );
                                }
                            }
                            let (u_gate, gate_ty) =
                                load_tiered_i8_matrix(&g, s.context(), &s, &can.k, &g_name, e_lo, e_hi, n_slots, tmp)?;
                            let (u_up, up_ty) =
                                load_tiered_i8_matrix(&g, s.context(), &s, &can.k, &u_name, e_lo, e_hi, n_slots, tmp)?;
                            let (u_down, down_ty) =
                                load_tiered_i8_matrix(&g, s.context(), &s, &can.k, &d_name, e_lo, e_hi, n_slots, tmp)?;
                            let tracker = SlotTracker::new(cfg.n_experts, n_slots, TieredSlotPolicy::default());
                            let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                            n_tiered += 1;
                            MoeExperts::Tiered { layer: Box::new(RefCell::new(um)), gate_ty, up_ty, down_ty }
                        }
                    } else {
                        let need_raw = (expert_slice_bytes(&g, &g_name, e_lo, e_hi)?
                            + expert_slice_bytes(&g, &u_name, e_lo, e_hi)?
                            + expert_slice_bytes(&g, &d_name, e_lo, e_hi)?
                            + 3 * cfg.n_experts * std::mem::size_of::<u64>())
                            as u64;
                        budget = budget.saturating_sub(need_raw);
                        n_res_raw += 1;
                        MoeExperts::ResidentRaw {
                            gate: load_experts(&g, &s, &g_name, e_lo, e_hi, false)?,
                            up: load_experts(&g, &s, &u_name, e_lo, e_hi, false)?,
                            down: load_experts(&g, &s, &d_name, e_lo, e_hi, false)?,
                        }
                    };
                    if let FfnDev::Moe(mf) = &mut layers[il].ffn {
                        mf.experts = experts;
                    }
                }
                drop(repack_tmp);
                if n_res_unified > 0 || n_tiered > 0 || n_res_native_iq2 > 0 {
                    tracing::info!(
                        rank = gi,
                        resident_unified = n_res_unified,
                        resident_native_iq2 = n_res_native_iq2,
                        tiered = n_tiered,
                        raw_fallback = n_res_raw.saturating_sub(n_res_native_iq2),
                        ms = format_args!("{:.1}", t0_exp.elapsed().as_secs_f64() * 1e3),
                        "hy_v4_flash: MoE expert setup complete"
                    );
                }
            }

            Ok((
                DevW { s, lk, canon, i8moe, iq2xxs, token_embd, lm, output_norm, hc_head, layers, engram, e_lo, e_hi },
                n_res_unified,
                n_tiered,
                n_res_raw,
            ))
        };

        let load_rank_ref = &load_rank;
        let rank_results: Vec<Result<(DevW, usize, usize, usize)>> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..w).map(|gi| sc.spawn(move || load_rank_ref(gi))).collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(gi, h)| match h.join() {
                    Ok(res) => res,
                    Err(_) => bail!("hy_v4_flash: rank {gi} load thread panicked"),
                })
                .collect()
        });

        let mut devs = Vec::with_capacity(w);
        let (mut total_res_unified, mut total_tiered, mut total_res_raw) = (0usize, 0usize, 0usize);
        for res in rank_results {
            let (dev, ru, ti, rr) = res?;
            total_res_unified += ru;
            total_tiered += ti;
            total_res_raw += rr;
            devs.push(dev);
        }

        let has_mla = devs[0].layers.iter().any(|l| l.mla_absorb.is_some());
        let has_mla_gate = devs[0].layers.iter().any(|l| l.mla_absorb.is_some() && l.attn_gate.is_some());
        let mla_row = cfg.kv_lora + cfg.rope_dim;
        let (mla_pools, mla_alloc, mla_tstride) = if has_mla {
            let n_mla_layers = devs[0].layers.iter().filter(|l| l.mla_absorb.is_some()).count();
            let per_block = n_mla_layers * MlaPool::bytes_per_block(MLA_BLOCK_SIZE, mla_row);
            let want_blocks = match std::env::var("TLLM_HY4_KV_BLOCKS").ok().and_then(|v| v.parse::<usize>().ok()) {
                Some(b) => b.max(1),
                None => {
                    let min_free = devs
                        .iter()
                        .filter_map(|d| d.s.context().mem_get_info().ok().map(|(f, _)| f as u64))
                        .min()
                        .unwrap_or(0);
                    let cap_blocks = max_context.min(8192).div_ceil(MLA_BLOCK_SIZE).max(1);
                    let budget_blocks = (min_free / 2) as usize / per_block.max(1);
                    budget_blocks.min(cap_blocks).max(1)
                }
            };
            let mut pools = Vec::with_capacity(w);
            for d in &devs {
                let mut lp = Vec::with_capacity(cfg.n_layers);
                for l in &d.layers {
                    if let Some(ml) = &l.mla_absorb {
                        lp.push(Some(MlaPool::new(&d.s, want_blocks, MLA_BLOCK_SIZE, ml.dims.row())?));
                    } else {
                        lp.push(None);
                    }
                }
                pools.push(lp);
            }
            tracing::info!(
                blocks = want_blocks,
                block_size = MLA_BLOCK_SIZE,
                tokens = want_blocks * MLA_BLOCK_SIZE,
                layers = n_mla_layers,
                mib_per_gpu = format_args!("{:.1}", (want_blocks * per_block) as f64 / (1u64 << 20) as f64),
                "hy_v4_flash: allocated paged MLA latent KV pool"
            );
            (pools, Some(BlockAllocator::new(want_blocks)), want_blocks)
        } else {
            ((0..w).map(|_| Vec::new()).collect(), None, 1)
        };

        let mut scs = Vec::with_capacity(w);
        let mut ar_ffn = Vec::with_capacity(w);
        let mut ar_emb = Vec::with_capacity(w);
        for d in &devs {
            let s = &d.s;
            scs.push(Self::scratch(
                s,
                &cfg,
                &d.layers,
                &ratio_list,
                max_rows,
                score_cap,
                has_mla,
                has_mla_gate,
                mla_tstride,
                d.iq2xxs.is_some() && d.i8moe.is_some(),
            )?);
            ar_ffn.push(alloc_f(s, max_rows * n)?);
            ar_emb.push(alloc_f(s, max_rows * cfg.engram.as_ref().map_or(1, |e| e.n_cols() * e.head_dim))?);
        }
        for d in &devs {
            d.s.synchronize()?;
        }
        tracing::info!(
            "hy_v4_flash: loaded on {w} GPU(s) in {:.1}s ({}L: {} IndexPool + {} SWA-{}, {} dense + {} MoE, \
             {} experts top-{} + {} shared, EP slices of {per_e}; \
             MoE: {total_res_unified} resident-unified, {total_tiered} tiered, {total_res_raw} raw-fallback)",
            t0.elapsed().as_secs_f32(),
            cfg.n_layers,
            cfg.n_index_pool_layers(),
            cfg.n_swa_layers(),
            cfg.window,
            cfg.n_dense_layers(),
            cfg.n_moe_layers(),
            cfg.n_experts,
            cfg.n_used,
            cfg.n_shared,
        );
        let plain_freqs = rope_freqs(cfg.rope_dim, cfg.base, None);
        let swa_freqs = rope_freqs(cfg.rope_dim, cfg.swa_base, None);
        let yarn_freqs = rope_freqs(
            cfg.rope_dim,
            cfg.comp_base,
            Some((cfg.yarn_factor, cfg.orig_ctx, cfg.beta_fast, cfg.beta_slow)),
        );
        Ok(Self {
            cfg,
            decode_graphs: None,
            graph_broken: false,
            last_eng_valid_m1: None,
            tp,
            devs,
            scs,
            mla_pools,
            mla_alloc,
            mla_tstride,
            ar_ffn,
            ar_emb,
            seqs: HashMap::new(),
            hist: HashMap::new(),
            plain_freqs,
            swa_freqs,
            yarn_freqs,
            ratio_list,
            max_rows,
            max_context,
            score_cap,
            prof: std::env::var_os("TLLM_HY4_PROF").is_some(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn scratch(
        s: &Arc<CudaStream>,
        c: &Hy4Config,
        layers: &[LayerW],
        ratio_list: &[usize],
        r: usize,
        score_cap: usize,
        has_mla: bool,
        has_mla_gate: bool,
        mla_tstride: usize,
        native_iq2xxs_ok: bool,
    ) -> Result<Scratch> {
        let n = c.hidden;
        let hc = c.hc;
        let hd = c.head_dim;
        let max_qa = layers.iter().map(|l| l.wq_a.n_out).max().unwrap_or(1);
        let half = (c.rope_dim / 2).max(1);
        let o_groups = c.o_groups.max(1);
        let in_g = (c.n_head / o_groups) * hd;
        let o_lora = c.o_lora.max(1);
        let (max_exp_in, max_exp_out, max_n_ff, max_n_sh, has_latent) = layer_scratch_dims(layers, n);
        let nc = c.engram.as_ref().map_or(1, |e| e.n_cols());
        let tk = c.n_used.max(1);
        let sel_n = c.idx_top_k.max(1);
        let act = |elems: usize| alloc_b(s, elems.max(1).div_ceil(32) * 40 + 64);
        let f = |elems: usize| alloc_f(s, elems);
        let u = |elems: usize| alloc_u(s, elems);
        let max_tiles = r * tk / 64 + c.n_experts.max(1) + 1;
        let has_i8_moe = layers.iter().any(|l| {
            matches!(&l.ffn, FfnDev::Moe(m) if match &m.experts {
                MoeExperts::ResidentUnified(_) | MoeExperts::Tiered { .. } => true,
                MoeExperts::ResidentRaw { gate, up, down } => {
                    native_iq2xxs_ok
                        && is_native_iq2xxs_moe(gate.ty, up.ty, down.ty, m.exp_in, m.n_ff, c.n_experts)
                }
                MoeExperts::Pending => false,
            })
        });
        let i8_tiles = if has_i8_moe { Some(u((c.n_experts.max(1) + (r * tk).div_ceil(16) + 1) * 4)?) } else { None };
        let i8_up = if has_i8_moe { Some(f(r * tk * max_n_ff)?) } else { None };
        let mut b0 = Vec::with_capacity(ratio_list.len());
        let mut bcos = Vec::with_capacity(ratio_list.len());
        let mut bsin = Vec::with_capacity(ratio_list.len());
        for _ in ratio_list {
            b0.push(u(r)?);
            bcos.push(f(r * half)?);
            bsin.push(f(r * half)?);
        }
        let lat_in = if has_latent { max_exp_in } else { 1 };
        let lat_out = if has_latent { max_exp_out } else { 1 };
        Ok(Scratch {
            ids_in: u(r)?,
            x: f(r * n)?,
            res: [f(r * hc * n)?, f(r * hc * n)?],
            flat: f(r * hc * n)?,
            mixraw: f(r * 24)?,
            mix_a: f(r * 24)?,
            mix_f: [f(r * 24)?, f(r * 24)?],
            mix_head: f(r * 24)?,
            cur: f(r * n)?,
            curn: f(r * n)?,
            qr: f(r * max_qa)?,
            qrn: f(r * max_qa)?,
            q: f(r * c.n_head * hd)?,
            kv: f(r * hd)?,
            kvn: f(r * hd)?,
            ckv: f(r * hd)?,
            csc: f(r * hd)?,
            compbuf: f(r * hd)?,
            ik: f(r * c.idx_dim.max(1))?,
            ikn: f(r * c.idx_dim.max(1))?,
            iq: f(r * c.idx_heads.max(1) * c.idx_dim.max(1))?,
            iw: f(r * c.idx_heads.max(1))?,
            scores: f(r * score_cap)?,
            sel: u(r * sel_n)?,
            cnt: u(r)?,
            ap: f(r * c.n_head * hd)?,
            mla_qv: f(if has_mla { r * c.n_head * (c.kv_lora + c.rope_dim) } else { 1 })?,
            mla_ctx: f(if has_mla { r * c.n_head * c.kv_lora } else { 1 })?,
            mla_gate: f(if has_mla_gate { r * c.n_head * c.value_dim_mla } else { 1 })?,
            mla_gate_ones: if has_mla { s.clone_htod(&vec![20.0f32; (r * c.n_head).max(1)])? } else { alloc_f(s, 1)? },
            mla_rope_plain: f(if has_mla { r * c.rope_dim } else { 1 })?,
            mla_rope_swa: f(if has_mla { r * c.rope_dim } else { 1 })?,
            mla_rope_yarn: f(if has_mla { r * c.rope_dim } else { 1 })?,
            mla_row_seg: u(if has_mla { r } else { 1 })?,
            mla_row_pos: u(if has_mla { r } else { 1 })?,
            mla_tables: u(if has_mla { r * mla_tstride } else { 1 })?,
            xg: f(r * in_g)?,
            yg: f(r * o_lora)?,
            oa: f(r * o_groups * o_lora)?,
            att: f(r * n)?,
            pcos: f(r * half)?,
            psin: f(r * half)?,
            scos: f(r * half)?,
            ssin: f(r * half)?,
            ycos: f(r * half)?,
            ysin: f(r * half)?,
            b0,
            bcos,
            bsin,
            e_ids: u(r * nc)?,
            e_keep: u(r * nc)?,
            e_kv: f(r * (hc + 1) * n)?,
            eng_bufs: match &c.engram {
                Some(ec) => (0..ec.layers.len()).map(|_| f(ec.n_cols() * ec.head_dim)).collect::<Result<Vec<_>>>()?,
                None => Vec::new(),
            },
            eng_valid_dev: u(1)?,
            logits_r: f(r * c.n_experts.max(1))?,
            ids: u(r * tk)?,
            wts: f(r * tk)?,
            moe_in: f(r * lat_in)?,
            moe_out: f(r * lat_out)?,
            mid: f(r * tk * max_n_ff)?,
            pair_out: f(r * tk * max_exp_out)?,
            a_xn: act(r * n)?,
            a_moe_in: act(r * lat_in)?,
            a_moe_out: act(r * lat_out)?,
            a_mid: act(r * tk * max_n_ff)?,
            a_qrn: act(r * max_qa)?,
            a_ap: act(r * c.n_head * hd)?,
            a_xg: act(r * in_g)?,
            a_oa: act(r * o_groups * o_lora)?,
            a_shm: act(r * max_n_sh)?,
            order: u(r * tk)?,
            tiles: u(3 * max_tiles)?,
            ntiles: u(1)?,
            i8_tiles,
            i8_up,
            sh_g: f(r * max_n_sh)?,
            sh_u: f(r * max_n_sh)?,
            sh_m: f(r * max_n_sh)?,
            mix_out: f(r * n)?,
            head: f(r * n)?,
            headn: f(r * n)?,
            logits: f(r * c.vocab)?,
        })
    }
}

fn layer_scratch_dims(layers: &[LayerW], hidden: usize) -> (usize, usize, usize, usize, bool) {
    let mut max_exp_in = 1usize;
    let mut max_exp_out = 1usize;
    let mut max_n_ff = 1usize;
    let mut max_n_sh = 1usize;
    let mut has_latent = false;
    for l in layers {
        match &l.ffn {
            FfnDev::Dense(df) => {
                max_n_sh = max_n_sh.max(df.n_ff);
            }
            FfnDev::Moe(mf) => {
                max_exp_in = max_exp_in.max(mf.exp_in);
                max_exp_out = max_exp_out.max(mf.exp_out);
                max_n_ff = max_n_ff.max(mf.n_ff);
                max_n_sh = max_n_sh.max(mf.n_ff_shared);
                if mf.routed_down.is_some() || mf.routed_up.is_some() || mf.exp_in != hidden || mf.exp_out != hidden {
                    has_latent = true;
                }
            }
        }
    }
    (max_exp_in, max_exp_out, max_n_ff, max_n_sh, has_latent)
}

// ---------------------------------------------------------------------------------------------
// Per-step host data
// ---------------------------------------------------------------------------------------------

struct StepHost {
    rows: usize,
    start: usize,
    starts: Vec<usize>,
    tokens: Vec<u32>,
    pcos: Vec<f32>,
    psin: Vec<f32>,
    scos: Vec<f32>,
    ssin: Vec<f32>,
    ycos: Vec<f32>,
    ysin: Vec<f32>,
    mla_rope_plain: Vec<f32>,
    mla_rope_swa: Vec<f32>,
    mla_rope_yarn: Vec<f32>,
    mla_row_pos: Vec<u32>,
    b0: Vec<Vec<u32>>,
    bcos: Vec<Vec<f32>>,
    bsin: Vec<Vec<f32>>,
    eng_rows: Vec<Vec<u32>>,
    eng_valid: Vec<u32>,
}

impl Hy4Backend {
    fn host_step(&mut self, seq: SeqId, tokens: &[u32], start: usize) -> Result<StepHost> {
        let c = &self.cfg;
        let rows = tokens.len();
        let pos: Vec<usize> = (start..start + rows).collect();
        let (pcos, psin) = cs_rows(&self.plain_freqs, &pos);
        let (scos, ssin) = cs_rows(&self.swa_freqs, &pos);
        let (ycos, ysin) = cs_rows(&self.yarn_freqs, &pos);
        let (mla_rope_plain, mla_rope_swa, mla_rope_yarn, mla_row_pos) = if self.mla_alloc.is_some() {
            (
                mla_rope_rows_from_freqs(&self.plain_freqs, &pos),
                mla_rope_rows_from_freqs(&self.swa_freqs, &pos),
                mla_rope_rows_from_freqs(&self.yarn_freqs, &pos),
                pos.iter().map(|&p| p as u32).collect(),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        let mut b0 = Vec::with_capacity(self.ratio_list.len());
        let mut bcos = Vec::with_capacity(self.ratio_list.len());
        let mut bsin = Vec::with_capacity(self.ratio_list.len());
        for &ratio in &self.ratio_list {
            let blks = completed_blocks(ratio, start, rows);
            let bp: Vec<usize> = blks.iter().map(|&b| b as usize).collect();
            let (bc, bs) = cs_rows(&self.yarn_freqs, &bp);
            b0.push(blks);
            bcos.push(bc);
            bsin.push(bs);
        }
        let mut eng_rows = Vec::new();
        let mut eng_valid = Vec::new();
        if let Some(ec) = &c.engram {
            let h = self.hist.entry(seq).or_default();
            h.truncate(start);
            h.resize(start, 0);
            h.extend_from_slice(tokens);
            eng_valid.extend(tokens.iter().map(|&t| if ec.is_valid(t) { 1u32 } else { 0u32 }));
            for e in 0..ec.layers.len() {
                let mut v = Vec::with_capacity(rows * ec.n_cols());
                for ti in 0..rows {
                    for r in ec.rows(e, h, start + ti) {
                        ensure!(r <= u32::MAX as usize, "Engram row {r} exceeds 32 bits");
                        v.push(r as u32);
                    }
                }
                eng_rows.push(v);
            }
        }
        Ok(StepHost {
            rows,
            start,
            starts: pos,
            tokens: tokens.to_vec(),
            pcos,
            psin,
            scos,
            ssin,
            ycos,
            ysin,
            mla_rope_plain,
            mla_rope_swa,
            mla_rope_yarn,
            mla_row_pos,
            b0,
            bcos,
            bsin,
            eng_rows,
            eng_valid,
        })
    }

    fn host_decode_batch(&mut self, items: &[ForwardItem]) -> Result<StepHost> {
        let c = &self.cfg;
        let rows = items.len();
        let tokens: Vec<u32> = items.iter().map(|it| it.tokens[0]).collect();
        let starts: Vec<usize> = items.iter().map(|it| it.start_pos).collect();
        let (pcos, psin) = cs_rows(&self.plain_freqs, &starts);
        let (scos, ssin) = cs_rows(&self.swa_freqs, &starts);
        let (ycos, ysin) = cs_rows(&self.yarn_freqs, &starts);
        let (mla_rope_plain, mla_rope_swa, mla_rope_yarn, mla_row_pos) = if self.mla_alloc.is_some() {
            (
                mla_rope_rows_from_freqs(&self.plain_freqs, &starts),
                mla_rope_rows_from_freqs(&self.swa_freqs, &starts),
                mla_rope_rows_from_freqs(&self.yarn_freqs, &starts),
                starts.iter().map(|&p| p as u32).collect(),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        let mut eng_rows = Vec::new();
        let mut eng_valid = Vec::new();
        if let Some(ec) = &c.engram {
            let n_cols = ec.n_cols();
            for it in items {
                let h = self.hist.entry(it.seq).or_default();
                h.truncate(it.start_pos);
                h.resize(it.start_pos, 0);
                h.push(it.tokens[0]);
            }
            eng_valid.extend(tokens.iter().map(|&t| if ec.is_valid(t) { 1u32 } else { 0u32 }));
            for e in 0..ec.layers.len() {
                let mut v = Vec::with_capacity(rows * n_cols);
                for it in items {
                    let h = &self.hist[&it.seq];
                    for r in ec.rows(e, h, it.start_pos) {
                        ensure!(r <= u32::MAX as usize, "Engram row {r} exceeds 32 bits");
                        v.push(r as u32);
                    }
                }
                eng_rows.push(v);
            }
        }
        Ok(StepHost {
            rows,
            start: 0,
            starts,
            tokens,
            pcos,
            psin,
            scos,
            ssin,
            ycos,
            ysin,
            mla_rope_plain,
            mla_rope_swa,
            mla_rope_yarn,
            mla_row_pos,
            b0: Vec::new(),
            bcos: Vec::new(),
            bsin: Vec::new(),
            eng_rows,
            eng_valid,
        })
    }

    fn ensure_seq(&mut self, seq: SeqId, target: usize) -> Result<()> {
        let c = &self.cfg;
        let w = self.devs.len();
        let st = self.seqs.entry(seq).or_insert_with(|| SeqState {
            kv: vec![Vec::new(); w],
            mla_table: Vec::new(),
            cap: 0,
            len: 0,
        });
        if let Some(alloc) = self.mla_alloc.as_mut() {
            alloc.ensure(&mut st.mla_table, target, MLA_BLOCK_SIZE)?;
        }
        if st.cap >= target {
            return Ok(());
        }
        let new_cap = target.next_multiple_of(256).max(st.cap * 2).min(self.max_context.max(target));
        for (gi, d) in self.devs.iter().enumerate() {
            let mut bufs = Vec::with_capacity(c.n_layers);
            for il in 0..c.n_layers {
                if d.layers[il].mla_absorb.is_some() {
                    // Latent KV lives in `self.mla_pools[gi][il]` (paged f16).
                    bufs.push(d.s.alloc_zeros::<f32>(1)?);
                    continue;
                }
                let kvw = c.kv_width(il);
                let mut nb = d.s.alloc_zeros::<f32>(new_cap * kvw)?;
                if let Some(old) = st.kv[gi].get(il) {
                    d.s.memcpy_dtod(&old.slice(0..old.len()), &mut nb.slice_mut(0..old.len()))?;
                }
                bufs.push(nb);
            }
            st.kv[gi] = bufs;
        }
        st.cap = new_cap;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Device passes (one rank at a time)
// ---------------------------------------------------------------------------------------------

struct Ctx<'a> {
    c: &'a Hy4Config,
    d: &'a DevW,
    k: &'a Kernels,
    h: &'a StepHost,
    ratio_list: &'a [usize],
    score_cap: usize,
    mla_tstride: usize,
}

impl Ctx<'_> {
    fn s(&self) -> &Arc<CudaStream> {
        &self.d.s
    }

    fn ratio_slot(&self, ratio: usize) -> Option<usize> {
        self.ratio_list.iter().position(|&r| r == ratio)
    }

    fn rms_nw(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, dim: usize, rows: usize) -> Result<()> {
        let (dim32, eps) = (dim as u32, self.c.eps);
        let mut lb = self.s().launch_builder(&self.d.lk.rms_nw);
        lb.arg(out).arg(x).arg(&dim32).arg(&eps);
        // SAFETY: `rows` rows of `dim` floats in both buffers; one block per row.
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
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
        rows: usize,
    ) -> Result<()> {
        let half = (self.c.rope_dim / 2) as u32;
        let total = (rows * nvec) as u32 * half;
        if total == 0 {
            return Ok(());
        }
        let (stride, off, nvec) = (stride as u32, off as u32, nvec as u32);
        let mut lb = self.s().launch_builder(&self.d.lk.rope);
        lb.arg(x).arg(cos).arg(sin).arg(&stride).arg(&off).arg(&nvec).arg(&half).arg(&total);
        // SAFETY: one thread per rotated pair; `x` holds `rows * nvec` strided vectors, tables `rows * half`.
        unsafe { lb.launch(cfg1((total.div_ceil(256), 1), 256)) }?;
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
        let mut lb = self.s().launch_builder(&self.d.lk.hc_pre);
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
        match hc.kind {
            HcKind::Sinkhorn24 => {
                let (r, it, eps) = (rows as u32, self.c.sinkhorn as u32, self.c.hc_eps);
                let mut lb = self.s().launch_builder(&self.d.lk.hc_split);
                lb.arg(mix).arg(&*mixraw).arg(&hc.hcw).arg(&r).arg(&it).arg(&eps);
                // SAFETY: one thread per row; buffers hold `rows * 24` floats.
                unsafe { lb.launch(cfg1((r.div_ceil(64), 1), 64)) }?;
            }
            HcKind::IdentityPrePost => {
                let (r, eps, mag) = (rows as u32, self.c.hc_eps, self.c.hc_magnitude);
                let mut lb = self.s().launch_builder(&self.d.lk.hc_id);
                lb.arg(mix).arg(&*mixraw).arg(&hc.hcw).arg(&r).arg(&eps).arg(&mag);
                // SAFETY: one thread per row; `mixraw` holds `rows * 8`, `hcw` `8 + 2`, `mix` `rows * 24` floats.
                unsafe { lb.launch(cfg1((r.div_ceil(64), 1), 64)) }?;
            }
            HcKind::ReadOnly => {
                let (r, eps) = (rows as u32, self.c.hc_eps);
                let mut lb = self.s().launch_builder(&self.d.lk.hc_read);
                lb.arg(mix).arg(&*mixraw).arg(&hc.hcw).arg(&r).arg(&eps);
                // SAFETY: one thread per row; `mixraw` holds `rows * 4`, `hcw` `4 + 1`, `mix` `rows * 24` floats.
                unsafe { lb.launch(cfg1((r.div_ceil(64), 1), 64)) }?;
            }
        }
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
        let mut lb = self.s().launch_builder(&self.d.lk.hc_post);
        lb.arg(out).arg(x).arg(residual).arg(mix).arg(&n);
        // SAFETY: `out` / `residual` hold `rows * 4 * n`, `x` `rows * n`, `mix` `rows * 24` floats.
        unsafe { lb.launch(cfg1((n.div_ceil(256), rows as u32), 256)) }?;
        Ok(())
    }

    fn cache_store(
        &self,
        cache: &mut CudaSlice<f32>,
        a: Option<&CudaSlice<f32>>,
        kvw: usize,
        off: usize,
        width: usize,
        rows: usize,
    ) -> Result<()> {
        let (kvw, off, width, start) = (kvw as u32, off as u32, width as u32, self.h.start as u32);
        let null = 0u64;
        let mut lb = self.s().launch_builder(&self.d.lk.cache_store);
        lb.arg(cache);
        match a {
            Some(a) => lb.arg(a),
            None => lb.arg(&null),
        };
        lb.arg(&kvw).arg(&off).arg(&width).arg(&start);
        // SAFETY: the cache holds `>= start + rows` rows of `kvw` floats (ensured by `ensure_seq`).
        unsafe { lb.launch(cfg1((width.div_ceil(256), rows as u32), 256)) }?;
        Ok(())
    }

    fn engram_gather(&self, sc: &mut Scratch, emb: &mut CudaSlice<f32>, e: usize) -> Result<()> {
        let ec = self.c.engram.as_ref().context("no Engram")?;
        let sh = self.d.engram.as_ref().context("no Engram shard")?;
        let rows = self.h.rows;
        let nc = ec.n_cols();
        match sh {
            EngramShard::Gpu { bytes, ty, lo, hi } => {
                let (ids_host, keep): (Vec<u32>, Vec<u32>) = self.h.eng_rows[e]
                    .iter()
                    .map(|&r| {
                        let r = r as usize;
                        if r >= *lo && r < *hi {
                            ((r - *lo) as u32, 1u32)
                        } else {
                            (0, 0)
                        }
                    })
                    .unzip();
                self.s().memcpy_htod(&ids_host, &mut sc.e_ids.slice_mut(0..rows * nc))?;
                self.s().memcpy_htod(&keep, &mut sc.e_keep.slice_mut(0..rows * nc))?;
                if *hi <= *lo {
                    self.s().memset_zeros(emb)?;
                    return Ok(());
                }
                self.k.embed_gather_gguf(emb, bytes, &sc.e_ids, ec.head_dim as u32, (rows * nc) as u32, *ty)?;
                let dim = ec.head_dim as u32;
                let mut lb = self.s().launch_builder(&self.d.lk.mask_rows);
                lb.arg(emb).arg(&sc.e_keep).arg(&dim);
                // SAFETY: `emb` holds `rows * n_cols` rows of `head_dim`; `keep` one flag per row.
                unsafe { lb.launch(cfg1((dim.div_ceil(256), (rows * nc) as u32), 256)) }?;
            }
            EngramShard::Host { gguf, tensor_name, ty, cols, row_bytes, lo, hi } => {
                ensure!(*cols == ec.head_dim, "hy_v4_flash: Engram head_dim mismatch ({cols} != {})", ec.head_dim);
                if *hi <= *lo {
                    self.s().memset_zeros(emb)?;
                    return Ok(());
                }
                let t = gguf.tensor(tensor_name)?;
                let raw = gguf.tensor_bytes(t)?;
                let mut host_emb = vec![0.0f32; rows * nc * *cols];
                gather_engram_host_rows(*ty, raw, &self.h.eng_rows[e], *cols, *row_bytes, *lo, *hi, &mut host_emb)?;
                self.s().memcpy_htod(&host_emb, &mut emb.slice_mut(0..host_emb.len()))?;
            }
        }
        Ok(())
    }

    fn engram_apply(&self, sc: &mut Scratch, w: &EngramLayerW, emb: &CudaSlice<f32>, cur: usize) -> Result<()> {
        debug_assert!(w.is_dsv4_layout(self.c.hc, self.c.hidden));
        let rows = self.h.rows;
        w.kv.matmul(self.k, &mut sc.e_kv, emb, None, rows as u32)?;
        let (n, eps) = (self.c.hidden as u32, self.c.eps);
        let mut lb = self.s().launch_builder(&self.d.lk.engram_apply);
        lb.arg(&mut sc.res[cur]).arg(&sc.e_kv).arg(&w.gate).arg(&n).arg(&eps);
        // SAFETY: `res` holds `rows * 4 * n`, `e_kv` `rows * 5 * n`, `gate` `4 * n` floats (verified by `is_dsv4_layout`).
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (rows as u32, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    fn engram_apply_preloaded(&self, sc: &mut Scratch, w: &EngramLayerW, eng_slot: usize, cur: usize) -> Result<()> {
        debug_assert!(w.is_dsv4_layout(self.c.hc, self.c.hidden));
        let rows = self.h.rows;
        w.kv.matmul(self.k, &mut sc.e_kv, &sc.eng_bufs[eng_slot], None, rows as u32)?;
        let (n, eps) = (self.c.hidden as u32, self.c.eps);
        let mut lb = self.s().launch_builder(&self.d.lk.engram_apply);
        lb.arg(&mut sc.res[cur]).arg(&sc.e_kv).arg(&w.gate).arg(&n).arg(&eps);
        // SAFETY: `res` holds `rows * 4 * n`, `e_kv` `rows * 5 * n`, `gate` `4 * n` floats (verified by `is_dsv4_layout`).
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (rows as u32, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn engram_apply_hy4_inner(
        &self,
        res_cur: &mut CudaSlice<f32>,
        e_kv: &mut CudaSlice<f32>,
        valid: &CudaSlice<u32>,
        w: &EngramLayerW,
        emb: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let ec = self.c.engram.as_ref().context("no Engram config")?;
        let (nc, hd) = (ec.n_cols(), ec.head_dim);
        debug_assert!(w.is_hy4_layout(self.c.hc, self.c.hidden, nc, hd));
        let kv_b = w.kv_b.as_ref().context("missing engram_kv_b")?;
        let hc_scale = w.hc_scale.as_ref().context("missing engram_hc_scale")?;
        let lookup_norm = w.lookup_norm.as_ref().context("missing engram_lookup_norm")?;
        let pre_gamma = w.pre_gamma.as_ref().context("missing engram_pre_gamma")?;
        let rows = self.h.rows;
        let eps = HY_V4_FLASH_ENGRAM_EPS;
        {
            let (hd32, nc32) = (hd as u32, nc as u32);
            let mut lb = self.s().launch_builder(&self.d.lk.engram_norm_rows);
            lb.arg(&mut *emb).arg(lookup_norm).arg(valid).arg(&hd32).arg(&nc32).arg(&eps);
            // SAFETY: `emb` holds `rows * nc * hd`, `lookup_norm` `nc * hd`, `valid` `rows` elements.
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: ((rows * nc) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }?;
        }
        w.kv.matmul(self.k, e_kv, emb, None, rows as u32)?;
        {
            let n32 = self.c.hidden as u32;
            let mut lb = self.s().launch_builder(&self.d.lk.hy4_engram_apply);
            lb.arg(res_cur)
                .arg(&*e_kv)
                .arg(kv_b)
                .arg(&w.gate)
                .arg(hc_scale)
                .arg(pre_gamma)
                .arg(valid)
                .arg(&n32)
                .arg(&eps);
            // SAFETY: dimensions validated by `EngramLayerW::is_hy4_layout`.
            unsafe {
                lb.launch(LaunchConfig { grid_dim: (rows as u32, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
            }?;
        }
        Ok(())
    }

    /// Exact llama.cpp PR #32517 `hy_v4_flash` Engram injection (`build_engram`).
    fn engram_apply_hy4(&self, sc: &mut Scratch, w: &EngramLayerW, emb: &mut CudaSlice<f32>, cur: usize) -> Result<()> {
        let rows = self.h.rows;
        self.s().memcpy_htod(&self.h.eng_valid, &mut sc.e_keep.slice_mut(0..rows))?;
        self.engram_apply_hy4_inner(&mut sc.res[cur], &mut sc.e_kv, &sc.e_keep, w, emb)
    }

    /// Zero-H2D graph-capturable `hy_v4_flash` Engram injection using pre-uploaded `sc.eng_bufs[eng_slot]`
    /// and `sc.eng_valid_dev`.
    fn engram_apply_hy4_preloaded(
        &self,
        sc: &mut Scratch,
        w: &EngramLayerW,
        eng_slot: usize,
        cur: usize,
    ) -> Result<()> {
        self.engram_apply_hy4_inner(&mut sc.res[cur], &mut sc.e_kv, &sc.eng_valid_dev, w, &mut sc.eng_bufs[eng_slot])
    }

    fn pre(&self, a: &mut CudaSlice<u8>, x: &CudaSlice<f32>, n: usize, rows: usize) -> Result<bool> {
        if rows == 1 && n.is_multiple_of(32) {
            self.k.quantize_act_q8(a, x, (n / 32) as u32)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn mm(
        &self,
        w: &QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        act: &CudaSlice<u8>,
        ok: bool,
        rows: usize,
    ) -> Result<()> {
        let a = if ok && w.n_in.is_multiple_of(32) { Some(act) } else { None };
        if let Some(c) = &self.d.canon {
            if c.try_matmul(self.k, w, y, x, a, rows as u32)? {
                return Ok(());
            }
        }
        w.matmul(self.k, y, x, a, rows as u32)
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
        let mut lb = self.s().launch_builder(&self.d.lk.swiglu);
        lb.arg(out).arg(gate).arg(up).arg(&n32).arg(&limit);
        // SAFETY: buffers hold `n` floats.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    fn swiglu_inplace(&self, out_gate: &mut CudaSlice<f32>, up: &CudaSlice<f32>, n: usize, limit: f32) -> Result<()> {
        let g_ptr = out_gate.device_ptr(self.s()).0;
        let n32 = n as u32;
        let mut lb = self.s().launch_builder(&self.d.lk.swiglu);
        lb.arg(out_gate).arg(&g_ptr).arg(up).arg(&n32).arg(&limit);
        // SAFETY: `ling_swiglu_f32` is strictly elementwise, so aliasing `out` and `gate` is race-free.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    /// Attention sublayer (absorbed MLA over paged `MlaPool` when `l.mla_absorb` is present, else legacy
    /// IndexPool / SWA-512 `dsv4_attn_f32`): `sc.curn` -> `sc.att`.
    fn attention(
        &self,
        sc: &mut Scratch,
        kv: &mut [CudaSlice<f32>],
        mla_pool: Option<&mut MlaPool>,
        il: usize,
    ) -> Result<()> {
        let c = self.c;
        let l = &self.d.layers[il];
        let rows = self.h.rows;
        let (hd, nh, rd) = (c.head_dim, c.n_head_at(il), c.rope_dim);
        let nope = hd - rd;
        let ratio = c.ratios[il];
        let yarn = ratio != 0;
        let kvw = c.kv_width(il);
        let eps = c.eps;
        let (cs, sn) = if yarn {
            (&sc.ycos, &sc.ysin)
        } else if c.swa_pattern[il] {
            (&sc.scos, &sc.ssin)
        } else {
            (&sc.pcos, &sc.psin)
        };

        let ok_cur = self.pre(&mut sc.a_xn, &sc.curn, c.hidden, rows)?;
        self.mm(&l.wq_a, &mut sc.qr, &sc.curn, &sc.a_xn, ok_cur, rows)?;
        let qa = l.wq_a.n_out as u32;
        self.k.rms_norm(&mut sc.qrn, &sc.qr, &l.q_a_norm, eps, rows as u32, qa)?;
        let ok_qrn = self.pre(&mut sc.a_qrn, &sc.qrn, l.wq_a.n_out, rows)?;
        self.mm(&l.wq_b, &mut sc.q, &sc.qrn, &sc.a_qrn, ok_qrn, rows)?;
        self.mm(&l.wkv, &mut sc.kv, &sc.curn, &sc.a_xn, ok_cur, rows)?;

        if let Some(ml) = &l.mla_absorb {
            let pool = mla_pool.context("hy_v4_flash: missing MlaPool for absorbed-MLA layer")?;
            let rope = if yarn {
                &sc.mla_rope_yarn
            } else if c.swa_pattern[il] {
                &sc.mla_rope_swa
            } else {
                &sc.mla_rope_plain
            };
            let step = MlaStep {
                rows,
                rope,
                row_seg: &sc.mla_row_seg,
                row_pos: &sc.mla_row_pos,
                tables: &sc.mla_tables,
                table_stride: self.mla_tstride,
            };
            // PR #32517: Hy4.1 weights keep interleaved RoPE pairs `(2i, 2i+1)`, while MLA kernels use NeoX halves
            // `(i, i + half)`. Reordering both `q_pe` and `k_pe` identically preserves their dot product exactly.
            if ml.dims.qk_rope > 0 {
                let (q_stride, q_off, rot) = (ml.dims.q_head() as u32, ml.dims.qk_nope as u32, ml.dims.qk_rope as u32);
                let mut lb = self.s().launch_builder(&self.d.lk.interleaved_to_neox);
                lb.arg(&mut sc.q).arg(&q_stride).arg(&q_off).arg(&rot);
                // SAFETY: `q` holds `rows * n_heads` vectors of `q_head` floats; `rot == 64 <= 128`.
                unsafe {
                    lb.launch(LaunchConfig {
                        grid_dim: ((rows * ml.dims.n_heads) as u32, 1, 1),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }?;
                let (k_stride, k_off) = (ml.dims.row() as u32, ml.dims.kv_lora as u32);
                let mut lb = self.s().launch_builder(&self.d.lk.interleaved_to_neox);
                lb.arg(&mut sc.kv).arg(&k_stride).arg(&k_off).arg(&rot);
                // SAFETY: `kv` holds `rows` vectors of `row` floats; `rot == 64 <= 128`.
                unsafe {
                    lb.launch(LaunchConfig {
                        grid_dim: (rows as u32, 1, 1),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }?;
            }
            // `mla_store_f32` normalizes only `kv_lora` (512) with `proj.kv_norm()` and rotates `qk_rope` (64).
            self.d.lk.mla.store(self.s(), &ml.dims, pool, &step, &sc.kv, ml.dims.row(), ml.proj.kv_norm(), eps)?;
            let scale = 1.0 / (ml.dims.q_head() as f32).sqrt();
            let window = if c.swa_pattern[il] { c.window as u32 } else { 0u32 };
            let use_sinks_kernel = ml.dims.kv_lora == 512 && ml.dims.qk_rope == 64;
            // `mla_qabs_*` rotates `q_pe`; `hy4_mla_attn_sinks_f32` attends with exact `attn_sinks[h]` and SWA window.
            // Pass constant `20.0` per-head dummy gate so `sigmoid ~= 1.0`, then apply Hy4.1's per-element `attn_gate`.
            match &ml.proj {
                MlaWeights::Bf16(proj) => {
                    if use_sinks_kernel {
                        let (nh32, lat32, nope32, rot32) = (
                            ml.dims.n_heads as u32,
                            ml.dims.kv_lora as u32,
                            ml.dims.qk_nope as u32,
                            ml.dims.qk_rope as u32,
                        );
                        let gz = if rows <= 4 {
                            if lat32 >= 64 {
                                4
                            } else if lat32 >= 32 {
                                2
                            } else {
                                1
                            }
                        } else {
                            1
                        };
                        let mut lb = self.s().launch_builder(&self.d.lk.mla_qabs_bf16);
                        lb.arg(&mut sc.mla_qv)
                            .arg(&sc.q)
                            .arg(&proj.k_b)
                            .arg(step.rope)
                            .arg(&nh32)
                            .arg(&lat32)
                            .arg(&nope32)
                            .arg(&rot32);
                        // SAFETY: `d.bf16_supported()` guarantees 8-aligned rows for `v4.u32`.
                        unsafe {
                            lb.launch(LaunchConfig {
                                grid_dim: (rows as u32, nh32, gz),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }?;
                        let (tstride32, bs32) = (step.table_stride as u32, pool.block_size as u32);
                        let mut lb = self.s().launch_builder(&self.d.lk.mla_attn_sinks);
                        lb.arg(&mut sc.mla_ctx)
                            .arg(&sc.mla_qv)
                            .arg(&pool.data)
                            .arg(step.tables)
                            .arg(step.row_seg)
                            .arg(step.row_pos)
                            .arg(&l.sinks)
                            .arg(&nh32)
                            .arg(&tstride32)
                            .arg(&bs32)
                            .arg(&scale)
                            .arg(&window);
                        // SAFETY: `lat == 512, rot == 64, row == 576`; `l.sinks` holds `nh` floats.
                        unsafe {
                            lb.launch(LaunchConfig {
                                grid_dim: (rows as u32, nh32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }?;
                    } else {
                        self.d.lk.mla.attend_bf16(
                            self.s(),
                            &ml.dims,
                            pool,
                            &step,
                            proj,
                            &sc.q,
                            &mut sc.mla_qv,
                            &mut sc.mla_ctx,
                            scale,
                        )?;
                    }
                    self.d.lk.mla.expand_v_bf16(
                        self.s(),
                        &ml.dims,
                        rows,
                        proj,
                        &sc.mla_ctx,
                        &sc.mla_gate_ones,
                        &mut sc.ap,
                    )?;
                }
                MlaWeights::F32(proj) => {
                    if use_sinks_kernel {
                        let (nh32, lat32, nope32, rot32) = (
                            ml.dims.n_heads as u32,
                            ml.dims.kv_lora as u32,
                            ml.dims.qk_nope as u32,
                            ml.dims.qk_rope as u32,
                        );
                        let mut lb = self.s().launch_builder(&self.d.lk.mla_qabs_f32);
                        lb.arg(&mut sc.mla_qv)
                            .arg(&sc.q)
                            .arg(&proj.k_b)
                            .arg(step.rope)
                            .arg(&nh32)
                            .arg(&lat32)
                            .arg(&nope32)
                            .arg(&rot32);
                        // SAFETY: `q`, `qv`, `k_b`, `rope` sized for `rows * nh`.
                        unsafe {
                            lb.launch(LaunchConfig {
                                grid_dim: (rows as u32, nh32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }?;
                        let (tstride32, bs32) = (step.table_stride as u32, pool.block_size as u32);
                        let mut lb = self.s().launch_builder(&self.d.lk.mla_attn_sinks);
                        lb.arg(&mut sc.mla_ctx)
                            .arg(&sc.mla_qv)
                            .arg(&pool.data)
                            .arg(step.tables)
                            .arg(step.row_seg)
                            .arg(step.row_pos)
                            .arg(&l.sinks)
                            .arg(&nh32)
                            .arg(&tstride32)
                            .arg(&bs32)
                            .arg(&scale)
                            .arg(&window);
                        // SAFETY: `lat == 512, rot == 64, row == 576`; `l.sinks` holds `nh` floats.
                        unsafe {
                            lb.launch(LaunchConfig {
                                grid_dim: (rows as u32, nh32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }?;
                    } else {
                        self.d.lk.mla.attend(
                            self.s(),
                            &ml.dims,
                            pool,
                            &step,
                            proj,
                            &sc.q,
                            &mut sc.mla_qv,
                            &mut sc.mla_ctx,
                            scale,
                        )?;
                    }
                    self.d.lk.mla.expand_v(
                        self.s(),
                        &ml.dims,
                        rows,
                        proj,
                        &sc.mla_ctx,
                        &sc.mla_gate_ones,
                        &mut sc.ap,
                    )?;
                }
            }
            if let Some(ag) = &l.attn_gate {
                self.mm(ag, &mut sc.mla_gate, &sc.curn, &sc.a_xn, ok_cur, rows)?;
                let n_g = (rows * ml.dims.n_heads * ml.dims.v_dim) as u32;
                let mut lb = self.s().launch_builder(&self.d.lk.sigmoid_mul_inplace);
                lb.arg(&mut sc.ap).arg(&sc.mla_gate).arg(&n_g);
                // SAFETY: `ap` and `mla_gate` both hold at least `rows * n_heads * v_dim` floats.
                unsafe { lb.launch(cfg1((n_g.div_ceil(256), 1), 256)) }?;
            }
            return match &l.attn_out {
                AttnOutDev::Grouped { wo_a, wo_b, o_groups, o_lora } => {
                    let g = *o_groups;
                    let in_g = (nh / g) * ml.dims.v_dim;
                    for gi in 0..g {
                        self.s().memcpy_dtod(
                            &sc.ap.slice(gi * rows * in_g..(gi + 1) * rows * in_g),
                            &mut sc.xg.slice_mut(0..rows * in_g),
                        )?;
                        let ok_xg = self.pre(&mut sc.a_xg, &sc.xg, in_g, rows)?;
                        self.mm(&wo_a[gi], &mut sc.yg, &sc.xg, &sc.a_xg, ok_xg, rows)?;
                        let (gi32, g32, ol) = (gi as u32, g as u32, *o_lora as u32);
                        let mut lb = self.s().launch_builder(&self.d.lk.group_scatter);
                        lb.arg(&mut sc.oa).arg(&sc.yg).arg(&gi32).arg(&g32).arg(&ol);
                        // SAFETY: `oa` holds `rows * g * o_lora`, `yg` `rows * o_lora`.
                        unsafe { lb.launch(cfg1((ol.div_ceil(256), rows as u32), 256)) }?;
                    }
                    let ok_oa = self.pre(&mut sc.a_oa, &sc.oa, g * *o_lora, rows)?;
                    self.mm(wo_b, &mut sc.att, &sc.oa, &sc.a_oa, ok_oa, rows)
                }
                AttnOutDev::Direct { wo } => {
                    let out_in = ml.dims.n_heads * ml.dims.v_dim;
                    let ok_ap = self.pre(&mut sc.a_ap, &sc.ap, out_in, rows)?;
                    self.mm(wo, &mut sc.att, &sc.ap, &sc.a_ap, ok_ap, rows)
                }
            };
        }

        self.rope(&mut sc.q, cs, sn, hd, nope, nh, rows)?;
        if l.kv_norm.len() < hd {
            // Normalize only the `kv_lora` prefix so a shorter `attn_kv_a_norm` never reads OOB.
            let lat = l.kv_norm.len();
            for r in 0..rows {
                self.s().memcpy_dtod(&sc.kv.slice(r * hd..r * hd + lat), &mut sc.compbuf.slice_mut(0..lat))?;
                self.k.rms_norm_inplace(&mut sc.compbuf, &l.kv_norm, eps, 1, lat as u32)?;
                self.s().memcpy_dtod(&sc.compbuf.slice(0..lat), &mut sc.kvn.slice_mut(r * hd..r * hd + lat))?;
                self.s().memcpy_dtod(
                    &sc.kv.slice(r * hd + lat..(r + 1) * hd),
                    &mut sc.kvn.slice_mut(r * hd + lat..(r + 1) * hd),
                )?;
            }
        } else {
            self.k.rms_norm(&mut sc.kvn, &sc.kv, &l.kv_norm, eps, rows as u32, hd as u32)?;
        }
        self.rope(&mut sc.kvn, cs, sn, hd, nope, 1, rows)?;
        self.cache_store(&mut kv[il], Some(&sc.kvn), kvw, 0, hd, rows)?;

        if let Some(cw) = &l.comp {
            self.mm(&cw.wkv, &mut sc.ckv, &sc.curn, &sc.a_xn, ok_cur, rows)?;
            self.cache_store(&mut kv[il], Some(&sc.ckv), kvw, c.off_ckv(), hd, rows)?;
            match &cw.wgate {
                Some(wg) => {
                    self.mm(wg, &mut sc.csc, &sc.curn, &sc.a_xn, ok_cur, rows)?;
                    self.cache_store(&mut kv[il], Some(&sc.csc), kvw, c.off_csc(), hd, rows)?;
                }
                None => self.cache_store(&mut kv[il], None, kvw, c.off_csc(), hd, rows)?,
            }
            let slot = self.ratio_slot(ratio).context("missing ratio slot")?;
            let nb = self.h.b0[slot].len();
            if nb > 0 {
                let (hd32, id32) = (hd as u32, c.idx_dim as u32);
                let (kvw32, okv, osc, ratio32) = (kvw as u32, c.off_ckv() as u32, c.off_csc() as u32, ratio as u32);
                {
                    let mut lb = self.s().launch_builder(&self.d.lk.comp_pool);
                    lb.arg(&mut sc.compbuf).arg(&kv[il]).arg(&sc.b0[slot]).arg(&kvw32).arg(&hd32).arg(&okv).arg(&osc);
                    lb.arg(&ratio32).arg(&cw.norm).arg(&eps);
                    // SAFETY: one block per completed block; the cache holds the staged rows of every block.
                    unsafe {
                        lb.launch(LaunchConfig {
                            grid_dim: (nb as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }?;
                }
                let mut ik_done = false;
                if let Some(can) = &self.d.canon {
                    ik_done = can.try_matmul(self.k, &cw.idx_k, &mut sc.ik, &sc.compbuf, None, nb as u32)?;
                }
                if !ik_done {
                    cw.idx_k.matmul(self.k, &mut sc.ik, &sc.compbuf, None, nb as u32)?;
                }
                self.k.rms_norm(&mut sc.ikn, &sc.ik, &cw.idx_k_norm, eps, nb as u32, id32)?;
                self.rope(&mut sc.ikn, &sc.bcos[slot], &sc.bsin[slot], c.idx_dim, c.idx_dim - rd, 1, nb)?;
                self.rope(&mut sc.compbuf, &sc.bcos[slot], &sc.bsin[slot], hd, nope, 1, nb)?;
                let (ocmp, oik) = (c.off_comp() as u32, c.off_ik() as u32);
                let mut lb = self.s().launch_builder(&self.d.lk.comp_write);
                lb.arg(&mut kv[il]).arg(&sc.compbuf).arg(&sc.ikn).arg(&sc.b0[slot]).arg(&kvw32).arg(&hd32).arg(&id32);
                lb.arg(&ocmp).arg(&oik);
                // SAFETY: block starts are valid rows of the cache.
                unsafe {
                    lb.launch(LaunchConfig { grid_dim: (nb as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                }?;
            }
        }

        if let Some((q_b, proj)) = &l.idx {
            let src = c.kv_src[il] as usize;
            self.mm(q_b, &mut sc.iq, &sc.qrn, &sc.a_qrn, ok_qrn, rows)?;
            self.mm(proj, &mut sc.iw, &sc.curn, &sc.a_xn, ok_cur, rows)?;
            self.rope(&mut sc.iq, &sc.ycos, &sc.ysin, c.idx_dim, c.idx_dim - rd, c.idx_heads, rows)?;
            let max_vis = (self.h.start + rows).div_ceil(ratio);
            let wscale = 1.0 / ((c.idx_dim * c.idx_heads) as f32).sqrt();
            let (scs, kvws, oik, ratio32) =
                (self.score_cap as u32, c.kv_width(src) as u32, c.off_ik() as u32, ratio as u32);
            let (ih, idim, start) = (c.idx_heads as u32, c.idx_dim as u32, self.h.start as u32);
            {
                let mut lb = self.s().launch_builder(&self.d.lk.idx_score);
                lb.arg(&mut sc.scores).arg(&sc.iq).arg(&sc.iw).arg(&kv[src]).arg(&scs).arg(&kvws).arg(&oik);
                lb.arg(&ratio32).arg(&ih).arg(&idim).arg(&start).arg(&wscale);
                let block = 32 * ih.div_ceil(32);
                // SAFETY: scores hold `rows * score_cap`; `max_vis <= score_cap`.
                unsafe {
                    lb.launch(LaunchConfig {
                        grid_dim: ((max_vis as u32).div_ceil(8).max(1), rows as u32, 1),
                        block_dim: (block, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }?;
            }
            let (sel_stride, tk) = (c.idx_top_k as u32, c.idx_top_k as u32);
            let mut lb = self.s().launch_builder(&self.d.lk.topk);
            lb.arg(&mut sc.sel).arg(&mut sc.cnt).arg(&sc.scores).arg(&scs).arg(&sel_stride).arg(&start);
            lb.arg(&ratio32).arg(&tk);
            // SAFETY: one block per row; `sel` holds `rows * top_k` indices.
            unsafe { lb.launch(cfg1((rows as u32, 1), 1024)) }?;
        }

        let (hpg_u, sel_stride_u) = match &l.attn_out {
            AttnOutDev::Grouped { o_groups, .. } => (nh / (*o_groups).max(1), if ratio != 0 { c.idx_top_k } else { 0 }),
            AttnOutDev::Direct { .. } => (nh, if ratio != 0 { c.idx_top_k } else { 0 }),
        };
        {
            let src = if ratio != 0 { c.kv_src[il] as usize } else { il };
            let (hd32, nh32, hpg, rows32) = (hd as u32, nh as u32, hpg_u as u32, rows as u32);
            let (kvo, kvs, ocmp, ratio32) = (kvw as u32, c.kv_width(src) as u32, c.off_comp() as u32, ratio as u32);
            let (window, start, sel_stride, rdim) =
                (c.window as u32, self.h.start as u32, sel_stride_u as u32, rd as u32);
            let scale = 1.0 / (hd as f32).sqrt();
            let (cs, sn) = if yarn {
                (&sc.ycos, &sc.ysin)
            } else if c.swa_pattern[il] {
                (&sc.scos, &sc.ssin)
            } else {
                (&sc.pcos, &sc.psin)
            };
            let mut lb = self.s().launch_builder(&self.d.lk.attn);
            lb.arg(&mut sc.ap).arg(&sc.q).arg(&kv[il]).arg(&kv[src]).arg(&sc.sel).arg(&sc.cnt).arg(&l.sinks);
            lb.arg(cs).arg(sn).arg(&hd32).arg(&nh32).arg(&hpg).arg(&rows32).arg(&kvo).arg(&kvs).arg(&ocmp);
            lb.arg(&ratio32).arg(&window).arg(&start).arg(&sel_stride).arg(&rdim).arg(&scale);
            let smem = ((hd + c.window + sel_stride_u + 32) * 4) as u32;
            ensure!(smem <= 32768, "hy_v4_flash: attention scratch {smem} B exceeds kernel shared memory");
            // SAFETY: grid (heads, rows); `ap` holds `rows * nh * hd` floats.
            unsafe {
                lb.launch(LaunchConfig { grid_dim: (nh32, rows32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
            }?;
        }

        match &l.attn_out {
            AttnOutDev::Grouped { wo_a, wo_b, o_groups, o_lora } => {
                let g = *o_groups;
                let in_g = nh / g * hd;
                for gi in 0..g {
                    self.s().memcpy_dtod(
                        &sc.ap.slice(gi * rows * in_g..(gi + 1) * rows * in_g),
                        &mut sc.xg.slice_mut(0..rows * in_g),
                    )?;
                    let ok_xg = self.pre(&mut sc.a_xg, &sc.xg, in_g, rows)?;
                    self.mm(&wo_a[gi], &mut sc.yg, &sc.xg, &sc.a_xg, ok_xg, rows)?;
                    let (gi32, g32, ol) = (gi as u32, g as u32, *o_lora as u32);
                    let mut lb = self.s().launch_builder(&self.d.lk.group_scatter);
                    lb.arg(&mut sc.oa).arg(&sc.yg).arg(&gi32).arg(&g32).arg(&ol);
                    // SAFETY: `oa` holds `rows * g * o_lora`, `yg` `rows * o_lora`.
                    unsafe { lb.launch(cfg1((ol.div_ceil(256), rows as u32), 256)) }?;
                }
                let ok_oa = self.pre(&mut sc.a_oa, &sc.oa, g * *o_lora, rows)?;
                self.mm(wo_b, &mut sc.att, &sc.oa, &sc.a_oa, ok_oa, rows)
            }
            AttnOutDev::Direct { wo } => {
                let ok_ap = self.pre(&mut sc.a_ap, &sc.ap, nh * hd, rows)?;
                self.mm(wo, &mut sc.att, &sc.ap, &sc.a_ap, ok_ap, rows)
            }
        }
    }

    fn q8_experts(&self, m: &MoeFfnDev, gate: &Experts, up: &Experts, down: &Experts) -> bool {
        m.exp_in.is_multiple_of(256)
            && m.n_ff.is_multiple_of(256)
            && m.exp_out.is_multiple_of(256)
            && [gate.ty, up.ty, down.ty]
                .iter()
                .all(|t| matches!(t, GgmlType::IQ2XXS | GgmlType::IQ3XXS | GgmlType::IQ2S | GgmlType::IQ3S))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_unified_resident_moe(
        &self,
        sc: &mut Scratch,
        m: &MoeFfnDev,
        um: &UnifiedMoeLayer,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        use_latent: bool,
        has_routed_up: bool,
        world: usize,
    ) -> Result<()> {
        let c = self.c;
        let i8m = self.d.i8moe.as_ref().context("resident unified MoE requires I8MoeKernels")?;
        let i8_tiles = sc.i8_tiles.as_mut().context("resident unified MoE missing i8_tiles scratch")?;
        let i8_up = sc.i8_up.as_mut().context("resident unified MoE missing i8_up scratch")?;
        let gate = um.gate.as_ref().context("hy_v4_flash unified MoE missing gate matrix")?;
        let n_pairs = rows * c.n_used;
        if use_latent {
            self.k.quantize_act_q8(&mut sc.a_moe_in, &sc.moe_in, (rows * m.exp_in / 32) as u32)?;
        } else {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * m.exp_in / 32) as u32)?;
        }
        let a_in = if use_latent { &sc.a_moe_in } else { &sc.a_xn };
        let max_tiles = if rows == 1 {
            0
        } else {
            i8m.sort_pairs(self.s(), &mut sc.order, i8_tiles, &mut sc.ntiles, &sc.ids, c.n_experts, n_pairs)?
        };
        gate.launch_with_world(
            i8m,
            self.s(),
            rows,
            &mut sc.mid,
            a_in,
            &sc.ids,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            None,
            c.n_used,
            max_tiles,
            false,
            false,
            world,
        )?;
        um.up.launch_with_world(
            i8m,
            self.s(),
            rows,
            i8_up,
            a_in,
            &sc.ids,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            None,
            c.n_used,
            max_tiles,
            false,
            false,
            world,
        )?;
        self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * m.n_ff, limit)?;
        self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * m.n_ff / 32) as u32)?;
        let moe_dst = if has_routed_up { &mut sc.moe_out } else { out };
        self.s().memset_zeros(&mut moe_dst.slice_mut(0..rows * m.exp_out))?;
        um.down.launch_with_world(
            i8m,
            self.s(),
            rows,
            moe_dst,
            &sc.a_mid,
            &sc.ids,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            Some(&sc.wts),
            c.n_used,
            max_tiles,
            true,
            true,
            world,
        )?;
        Ok(())
    }

    fn run_unified_tiered_moe(
        &self,
        sc: &mut Scratch,
        m: &MoeFfnDev,
        unified: &RefCell<UnifiedMoeLayer>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        use_latent: bool,
        has_routed_up: bool,
    ) -> Result<()> {
        let c = self.c;
        let i8m = self.d.i8moe.as_ref().context("tiered MoE requires I8MoeKernels")?;
        let n_pairs = rows * c.n_used;
        let (e_lo, e_hi) = (self.d.e_lo, self.d.e_hi);
        if use_latent {
            self.k.quantize_act_q8(&mut sc.a_moe_in, &sc.moe_in, (rows * m.exp_in / 32) as u32)?;
        } else {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * m.exp_in / 32) as u32)?;
        }
        self.s().synchronize()?;
        let ids_u32 = self.s().clone_dtoh(&sc.ids.slice(0..n_pairs))?;
        let active_eids: Vec<usize> =
            ids_u32.iter().map(|&e| e as usize).filter(|&e| (e_lo..e_hi).contains(&e)).collect();
        let mut wts_host: Option<Vec<f32>> = None;
        {
            let moe_dst = if has_routed_up { &mut sc.moe_out } else { &mut *out };
            self.s().memset_zeros(&mut moe_dst.slice_mut(0..rows * m.exp_out))?;
        }
        if active_eids.is_empty() {
            return Ok(());
        }

        let mut um = unified.borrow_mut();
        let mut first_wave = true;
        um.run_waves(self.s(), &active_eids, &[], |um_ref, plan| {
            let multi_wave = !first_wave || !plan.deferred_wave.is_empty();
            first_wave = false;
            let a_in = if use_latent { &sc.a_moe_in } else { &sc.a_xn };
            let i8_tiles = sc.i8_tiles.as_mut().context("tiered MoE missing i8_tiles scratch")?;
            let i8_up = sc.i8_up.as_mut().context("tiered MoE missing i8_up scratch")?;
            let moe_dst = if has_routed_up { &mut sc.moe_out } else { &mut *out };
            let gate = um_ref.gate.as_ref().context("hy_v4_flash tiered MoE missing gate matrix")?;
            if rows == 1 {
                if !multi_wave {
                    gate.launch(
                        i8m,
                        self.s(),
                        1,
                        &mut sc.mid,
                        a_in,
                        &sc.ids,
                        i8_tiles,
                        &sc.ntiles,
                        &sc.order,
                        None,
                        c.n_used,
                        0,
                        false,
                        false,
                    )?;
                    um_ref.up.launch(
                        i8m,
                        self.s(),
                        1,
                        i8_up,
                        a_in,
                        &sc.ids,
                        i8_tiles,
                        &sc.ntiles,
                        &sc.order,
                        None,
                        c.n_used,
                        0,
                        false,
                        false,
                    )?;
                    self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * m.n_ff, limit)?;
                    self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * m.n_ff / 32) as u32)?;
                    um_ref.down.launch(
                        i8m,
                        self.s(),
                        1,
                        moe_dst,
                        &sc.a_mid,
                        &sc.ids,
                        i8_tiles,
                        &sc.ntiles,
                        &sc.order,
                        Some(&sc.wts),
                        c.n_used,
                        0,
                        true,
                        true,
                    )?;
                } else {
                    if wts_host.is_none() {
                        wts_host = Some(self.s().clone_dtoh(&sc.wts.slice(0..n_pairs))?);
                    }
                    let w_all = wts_host.as_deref().unwrap_or(&[]);
                    let mut in_wave = vec![false; c.n_experts];
                    for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                        if e < c.n_experts {
                            in_wave[e] = true;
                        }
                    }
                    let mut wave_ids = Vec::with_capacity(n_pairs);
                    let mut wave_wts = Vec::with_capacity(n_pairs);
                    for (p, &eid) in ids_u32.iter().enumerate() {
                        let e = eid as usize;
                        if (e_lo..e_hi).contains(&e) && in_wave[e] {
                            wave_ids.push(eid);
                            wave_wts.push(w_all[p]);
                        }
                    }
                    if !wave_ids.is_empty() {
                        let wave_k = wave_ids.len();
                        let wave_ids_dev = self.s().clone_htod(&wave_ids)?;
                        let wave_wts_dev = self.s().clone_htod(&wave_wts)?;
                        gate.launch(
                            i8m,
                            self.s(),
                            1,
                            &mut sc.mid,
                            a_in,
                            &wave_ids_dev,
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
                            a_in,
                            &wave_ids_dev,
                            i8_tiles,
                            &sc.ntiles,
                            &sc.order,
                            None,
                            wave_k,
                            0,
                            false,
                            false,
                        )?;
                        self.swiglu_inplace(&mut sc.mid, i8_up, wave_k * m.n_ff, limit)?;
                        self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (wave_k * m.n_ff / 32) as u32)?;
                        um_ref.down.launch(
                            i8m,
                            self.s(),
                            1,
                            moe_dst,
                            &sc.a_mid,
                            &wave_ids_dev,
                            i8_tiles,
                            &sc.ntiles,
                            &sc.order,
                            Some(&wave_wts_dev),
                            wave_k,
                            0,
                            true,
                            true,
                        )?;
                    }
                }
            } else {
                let max_tiles = if !multi_wave {
                    i8m.sort_pairs(self.s(), &mut sc.order, i8_tiles, &mut sc.ntiles, &sc.ids, c.n_experts, n_pairs)?
                } else {
                    let mut in_wave = vec![false; c.n_experts];
                    for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                        if e < c.n_experts {
                            in_wave[e] = true;
                        }
                    }
                    let wave_ids: Vec<u32> = ids_u32
                        .iter()
                        .map(|&eid| {
                            let e = eid as usize;
                            if (e_lo..e_hi).contains(&e) && in_wave[e] {
                                eid
                            } else {
                                u32::MAX
                            }
                        })
                        .collect();
                    let wave_ids_dev = self.s().clone_htod(&wave_ids)?;
                    i8m.sort_pairs(
                        self.s(),
                        &mut sc.order,
                        i8_tiles,
                        &mut sc.ntiles,
                        &wave_ids_dev,
                        c.n_experts,
                        n_pairs,
                    )?
                };
                gate.launch(
                    i8m,
                    self.s(),
                    rows,
                    &mut sc.mid,
                    a_in,
                    &sc.ids,
                    i8_tiles,
                    &sc.ntiles,
                    &sc.order,
                    None,
                    c.n_used,
                    max_tiles,
                    false,
                    false,
                )?;
                um_ref.up.launch(
                    i8m,
                    self.s(),
                    rows,
                    i8_up,
                    a_in,
                    &sc.ids,
                    i8_tiles,
                    &sc.ntiles,
                    &sc.order,
                    None,
                    c.n_used,
                    max_tiles,
                    false,
                    false,
                )?;
                self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * m.n_ff, limit)?;
                self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * m.n_ff / 32) as u32)?;
                um_ref.down.launch(
                    i8m,
                    self.s(),
                    rows,
                    moe_dst,
                    &sc.a_mid,
                    &sc.ids,
                    i8_tiles,
                    &sc.ntiles,
                    &sc.order,
                    Some(&sc.wts),
                    c.n_used,
                    max_tiles,
                    true,
                    true,
                )?;
            }
            if multi_wave {
                self.s().synchronize()?;
            }
            Ok(())
        })?;
        Ok(())
    }

    fn dense_ffn(
        &self,
        sc: &mut Scratch,
        df: &DenseFfnDev,
        out: &mut CudaSlice<f32>,
        _il: usize,
        rank0: bool,
    ) -> Result<()> {
        let rows = self.h.rows;
        if !rank0 {
            self.s().memset_zeros(&mut out.slice_mut(0..rows * self.c.hidden))?;
            return Ok(());
        }
        // PR #32517: `swiglu_clamp_exp` applies to routed experts only; dense and shared FFNs are unclamped.
        let ok = self.pre(&mut sc.a_xn, &sc.curn, self.c.hidden, rows)?;
        self.mm(&df.gate, &mut sc.sh_g, &sc.curn, &sc.a_xn, ok, rows)?;
        self.mm(&df.up, &mut sc.sh_u, &sc.curn, &sc.a_xn, ok, rows)?;
        self.swiglu(&mut sc.sh_m, &sc.sh_g, &sc.sh_u, rows * df.n_ff, 0.0)?;
        let ok2 = self.pre(&mut sc.a_shm, &sc.sh_m, df.n_ff, rows)?;
        self.mm(&df.down, out, &sc.sh_m, &sc.a_shm, ok2, rows)
    }

    fn moe(
        &self,
        sc: &mut Scratch,
        m: &MoeFfnDev,
        out: &mut CudaSlice<f32>,
        il: usize,
        rank0: bool,
        world: usize,
    ) -> Result<()> {
        let c = self.c;
        let rows = self.h.rows;
        let (ein, eout, nff, tk, ne) =
            (m.exp_in as u32, m.exp_out as u32, m.n_ff as u32, c.n_used as u32, c.n_experts as u32);
        let clamp = c.swiglu_clamp_at(il);
        let limit = if clamp > 0.0 { -clamp } else { 0.0 };
        let use_latent = m.routed_down.is_some();
        let has_routed_up = m.routed_up.is_some();

        // Router always runs on `hidden` (`sc.curn`).
        m.router.matmul(self.k, &mut sc.logits_r, &sc.curn, None, rows as u32)?;
        if c.gating_func == 4 {
            ensure!(c.n_experts * 2 <= 8192, "hy_v4_flash: too many experts for dsv4_route_f32");
            let (norm, e_lo, e_hi) = (c.norm_weights as u32, self.d.e_lo as u32, self.d.e_hi as u32);
            let mut lb = self.s().launch_builder(&self.d.lk.route_ds);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(&m.bias).arg(&ne).arg(&tk).arg(&norm);
            lb.arg(&c.weights_scale).arg(&e_lo).arg(&e_hi);
            // SAFETY: one warp per row; `ids`/`wts` hold `rows * top_k`.
            unsafe { lb.launch(cfg1((rows as u32, 1), 32)) }?;
        } else {
            ensure!(
                c.n_experts.is_multiple_of(32) && c.n_experts <= 512 && c.n_used <= 32,
                "hy_v4_flash: sigmoid routing requires n_experts multiple of 32 (<=512) and top_k <= 32"
            );
            let (groups, groups_used, norm) = (c.n_groups as u32, c.groups_used as u32, c.norm_weights as u32);
            let scale = if c.weights_scale == 0.0 { 1.0 } else { c.weights_scale };
            let mut lb = self.s().launch_builder(&self.d.lk.route_sig);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(&m.bias).arg(&ne).arg(&tk);
            lb.arg(&groups).arg(&groups_used).arg(&norm).arg(&scale);
            // SAFETY: one warp per row; `ids`/`wts` hold `rows * top_k`.
            unsafe { lb.launch(cfg1((rows as u32, 1), 32)) }?;
            if world > 1 {
                let (n_pairs, e_lo, e_hi) = ((rows * c.n_used) as u32, self.d.e_lo as u32, self.d.e_hi as u32);
                let mut lb = self.s().launch_builder(&self.d.lk.mask_ep_wts);
                lb.arg(&mut sc.wts).arg(&sc.ids).arg(&n_pairs).arg(&e_lo).arg(&e_hi);
                // SAFETY: `wts` and `ids` both hold at least `n_pairs` elements; zero-sync GPU EP mask.
                unsafe { lb.launch(cfg1((n_pairs.div_ceil(256), 1), 256)) }?;
            }
        }

        // Optional LatentMoE down-projection + RMS norm (`hidden -> exp_in`).
        if let Some(down_proj) = &m.routed_down {
            let ok_xn = self.pre(&mut sc.a_xn, &sc.curn, c.hidden, rows)?;
            self.mm(down_proj, &mut sc.moe_in, &sc.curn, &sc.a_xn, ok_xn, rows)?;
            if let Some(rn) = &m.routed_norm {
                self.k.rms_norm_inplace(&mut sc.moe_in, rn, c.eps, rows as u32, ein)?;
            }
        }

        match &m.experts {
            MoeExperts::Pending => bail!("hy_v4_flash: MoE layer experts not initialized"),
            MoeExperts::ResidentUnified(um) => {
                self.run_unified_resident_moe(sc, m, um, out, rows, limit, use_latent, has_routed_up, world)?;
            }
            MoeExperts::Tiered { layer: unified, .. } => {
                self.run_unified_tiered_moe(sc, m, unified, out, rows, limit, use_latent, has_routed_up)?;
            }
            MoeExperts::ResidentRaw { gate, up, down } => {
                let moe_dst = if has_routed_up { &mut sc.moe_out } else { &mut *out };
                let x_src = if use_latent { &sc.moe_in } else { &sc.curn };
                if let Some((iq2, i8m)) = self
                    .d
                    .iq2xxs
                    .as_ref()
                    .zip(self.d.i8moe.as_ref())
                    .filter(|_| is_native_iq2xxs_moe(gate.ty, up.ty, down.ty, m.exp_in, m.n_ff, c.n_experts))
                {
                    let i8_tiles = sc.i8_tiles.as_mut().context("native IQ2_XXS MoE missing i8_tiles scratch")?;
                    let i8_up = sc.i8_up.as_mut().context("native IQ2_XXS MoE missing i8_up scratch")?;
                    let n_pairs = rows * c.n_used;
                    if use_latent {
                        self.k.quantize_act_q8(&mut sc.a_moe_in, &sc.moe_in, (rows * m.exp_in / 32) as u32)?;
                    } else {
                        self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * m.exp_in / 32) as u32)?;
                    }
                    let a_in = if use_latent { &sc.a_moe_in } else { &sc.a_xn };
                    if rows == 1 {
                        iq2.launch_iq2xxs_m1_with_world(
                            self.s(),
                            &mut sc.mid,
                            a_in,
                            &sc.ids,
                            &gate.ptrs,
                            None,
                            m.exp_in,
                            m.n_ff,
                            c.n_used,
                            false,
                            false,
                            world,
                        )?;
                        iq2.launch_iq2xxs_m1_with_world(
                            self.s(),
                            i8_up,
                            a_in,
                            &sc.ids,
                            &up.ptrs,
                            None,
                            m.exp_in,
                            m.n_ff,
                            c.n_used,
                            false,
                            false,
                            world,
                        )?;
                    } else {
                        let max_tiles = i8m.sort_pairs(
                            self.s(),
                            &mut sc.order,
                            i8_tiles,
                            &mut sc.ntiles,
                            &sc.ids,
                            c.n_experts,
                            n_pairs,
                        )?;
                        iq2.launch_iq2xxs_grp(
                            self.s(),
                            &mut sc.mid,
                            a_in,
                            i8_tiles,
                            &sc.ntiles,
                            &sc.order,
                            &gate.ptrs,
                            None,
                            m.exp_in,
                            m.n_ff,
                            c.n_used,
                            max_tiles,
                            false,
                            false,
                        )?;
                        iq2.launch_iq2xxs_grp(
                            self.s(),
                            i8_up,
                            a_in,
                            i8_tiles,
                            &sc.ntiles,
                            &sc.order,
                            &up.ptrs,
                            None,
                            m.exp_in,
                            m.n_ff,
                            c.n_used,
                            max_tiles,
                            false,
                            false,
                        )?;
                    }
                    self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * m.n_ff, limit)?;
                    self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * m.n_ff / 32) as u32)?;
                    self.s().memset_zeros(&mut moe_dst.slice_mut(0..rows * m.exp_out))?;
                    if rows == 1 {
                        iq2.launch_iq2xxs_m1_with_world(
                            self.s(),
                            moe_dst,
                            &sc.a_mid,
                            &sc.ids,
                            &down.ptrs,
                            Some(&sc.wts),
                            m.n_ff,
                            m.exp_out,
                            c.n_used,
                            true,
                            true,
                            world,
                        )?;
                    } else {
                        let max_tiles = c.n_experts.min(n_pairs) + n_pairs / 16;
                        iq2.launch_iq2xxs_grp(
                            self.s(),
                            moe_dst,
                            &sc.a_mid,
                            i8_tiles,
                            &sc.ntiles,
                            &sc.order,
                            &down.ptrs,
                            Some(&sc.wts),
                            m.n_ff,
                            m.exp_out,
                            c.n_used,
                            max_tiles,
                            true,
                            true,
                        )?;
                    }
                } else {
                    let grouped = self.d.lk.moe_gemm.as_ref().filter(|_| {
                        rows >= GROUPED_MIN_ROWS
                            && m.exp_in.is_multiple_of(64)
                            && m.n_ff.is_multiple_of(64)
                            && m.exp_out.is_multiple_of(64)
                    });
                    if let Some(gemm) = grouped {
                        let npairs = (rows * c.n_used) as u32;
                        let max_tiles = npairs / 64 + ne + 1;
                        {
                            let mut lb = self.s().launch_builder(&self.d.lk.moe_sched);
                            lb.arg(&mut sc.order)
                                .arg(&mut sc.tiles)
                                .arg(&mut sc.ntiles)
                                .arg(&sc.ids)
                                .arg(&npairs)
                                .arg(&ne);
                            // SAFETY: one block; `order` holds `npairs`, `tiles` `3 * max_tiles` words.
                            unsafe { lb.launch(cfg1((1, 1), 512)) }?;
                        }
                        {
                            let (tyg, tyu, mode) = (gate.ty as u32, up.ty as u32, 0u32);
                            let mut lb = self.s().launch_builder(gemm);
                            lb.arg(&mut sc.mid)
                                .arg(x_src)
                                .arg(&sc.order)
                                .arg(&sc.tiles)
                                .arg(&sc.ntiles)
                                .arg(&gate.ptrs);
                            lb.arg(&up.ptrs).arg(&ein).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&mode).arg(&limit);
                            // SAFETY: tile table built above; `mid` holds `npairs * n_ff`.
                            unsafe { lb.launch(cfg1((nff.div_ceil(64), max_tiles), 128)) }?;
                        }
                        {
                            let (ty, mode, lim) = (down.ty as u32, 1u32, 0.0f32);
                            let mut lb = self.s().launch_builder(gemm);
                            lb.arg(&mut sc.pair_out)
                                .arg(&sc.mid)
                                .arg(&sc.order)
                                .arg(&sc.tiles)
                                .arg(&sc.ntiles)
                                .arg(&down.ptrs);
                            lb.arg(&down.ptrs).arg(&nff).arg(&eout).arg(&tk).arg(&ty).arg(&ty).arg(&mode).arg(&lim);
                            // SAFETY: as above; `pair_out` holds `npairs * exp_out`.
                            unsafe { lb.launch(cfg1((eout.div_ceil(64), max_tiles), 128)) }?;
                        }
                    } else if self.q8_experts(m, gate, up, down) {
                        let a_in = if use_latent { &mut sc.a_moe_in } else { &mut sc.a_xn };
                        self.k.quantize_act_q8(a_in, x_src, (rows * m.exp_in / 32) as u32)?;
                        {
                            let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                            let mut lb = self.s().launch_builder(&self.d.lk.moe_up_q8);
                            lb.arg(&mut sc.mid).arg(&*a_in).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                            lb.arg(&ein).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&limit);
                            // SAFETY: `a_in` holds quantized rows; expert tables hold `n_experts` device pointers.
                            unsafe { lb.launch(cfg1((nff.div_ceil(8), rows as u32 * tk), 256)) }?;
                        }
                        self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (rows * c.n_used * m.n_ff / 32) as u32)?;
                        let ty = down.ty as u32;
                        let mut lb = self.s().launch_builder(&self.d.lk.moe_down_q8);
                        lb.arg(&mut sc.pair_out)
                            .arg(&sc.a_mid)
                            .arg(&sc.ids)
                            .arg(&down.ptrs)
                            .arg(&nff)
                            .arg(&eout)
                            .arg(&ty);
                        // SAFETY: as above; `pair_out` holds `rows * top_k * exp_out`.
                        unsafe { lb.launch(cfg1((eout.div_ceil(8), rows as u32 * tk), 256)) }?;
                    } else {
                        {
                            let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                            let mut lb = self.s().launch_builder(&self.d.lk.moe_up);
                            lb.arg(&mut sc.mid).arg(x_src).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                            lb.arg(&ein).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&limit);
                            // SAFETY: expert pointer tables hold `n_experts` valid device pointers.
                            unsafe { lb.launch(cfg1((nff.div_ceil(8), rows as u32 * tk), 256)) }?;
                        }
                        let ty = down.ty as u32;
                        let mut lb = self.s().launch_builder(&self.d.lk.moe_down);
                        lb.arg(&mut sc.pair_out)
                            .arg(&sc.mid)
                            .arg(&sc.ids)
                            .arg(&down.ptrs)
                            .arg(&nff)
                            .arg(&eout)
                            .arg(&ty);
                        // SAFETY: as above; `pair_out` holds `rows * top_k * exp_out`.
                        unsafe { lb.launch(cfg1((eout.div_ceil(8), rows as u32 * tk), 256)) }?;
                    }
                    {
                        let mut lb = self.s().launch_builder(&self.d.lk.moe_combine);
                        lb.arg(&mut *moe_dst).arg(&sc.pair_out).arg(&sc.wts).arg(&eout).arg(&tk);
                        // SAFETY: one thread per (row, channel).
                        unsafe { lb.launch(cfg1((eout.div_ceil(256), rows as u32), 256)) }?;
                    }
                }
            }
        }

        // Optional LatentMoE up-projection (`exp_out -> hidden`), linear so exact before EP all-reduce.
        if let Some(up_proj) = &m.routed_up {
            let ok_out = self.pre(&mut sc.a_moe_out, &sc.moe_out, m.exp_out, rows)?;
            self.mm(up_proj, out, &sc.moe_out, &sc.a_moe_out, ok_out, rows)?;
        }

        if rank0 {
            if let (Some(sg), Some(su), Some(sd)) = (&m.sh_gate, &m.sh_up, &m.sh_down) {
                let nsh = m.n_ff_shared;
                let ok = self.pre(&mut sc.a_xn, &sc.curn, c.hidden, rows)?;
                self.mm(sg, &mut sc.sh_g, &sc.curn, &sc.a_xn, ok, rows)?;
                self.mm(su, &mut sc.sh_u, &sc.curn, &sc.a_xn, ok, rows)?;
                // PR #32517: `swiglu_clamp_exp` applies to routed experts only; shared expert is unclamped.
                self.swiglu(&mut sc.sh_m, &sc.sh_g, &sc.sh_u, rows * nsh, 0.0)?;
                let ok2 = self.pre(&mut sc.a_shm, &sc.sh_m, nsh, rows)?;
                self.mm(sd, &mut sc.mix_out, &sc.sh_m, &sc.a_shm, ok2, rows)?;
                self.k.add_assign(out, &sc.mix_out, (rows * c.hidden) as u32)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Forward & Backend impl
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rows {
    None,
    Last,
    All,
}

/// Graph-capturable `M = 1` decode body for a single rank (`embed + all layers + rank-0 LM head`).
///
/// Preconditions (enforced by `Hy4Backend::can_graph_decode_m1`):
/// - Every layer uses absorbed MLA over paged `MlaPool` (position-independent GPU table lookup).
/// - All MoE layers are resident (zero host routing readbacks).
/// - All Engram layers (if any) are pre-gathered on host and uploaded into `sc.eng_bufs[e]` and
///   `sc.eng_valid_dev` before the graph launches (zero H2D copies inside the graph).
/// - Multi-GPU EP uses `TpEventBarrier::all_reduce_gpu_spin` unconditionally on every layer `0..c.n_layers`,
///   so all ranks record the exact same number of spin collectives with identical message length `hidden`.
#[allow(clippy::too_many_arguments)]
fn run_rank_m1_body(
    gi: usize,
    w: usize,
    c: &Hy4Config,
    d: &DevW,
    k: &Kernels,
    tp_events: &TpEventBarrier,
    sc: &mut Scratch,
    mla_pools: &mut [Option<MlaPool>],
    ar_ffn: &mut CudaSlice<f32>,
    st_kv: &mut [CudaSlice<f32>],
    h: &StepHost,
    ratio_list: &[usize],
    score_cap: usize,
    mla_tstride: usize,
) -> Result<()> {
    let n = c.hidden;
    let eps = c.eps;
    let n32 = n as u32;
    let ctx = Ctx { c, d, k, h, ratio_list, score_cap, mla_tstride };

    d.token_embd.gather(k, &mut sc.x, &sc.ids_in, 1)?;
    {
        let mut lb = d.s.launch_builder(&d.lk.embed_expand);
        lb.arg(&mut sc.res[0]).arg(&sc.x).arg(&n32);
        // SAFETY: `res[0]` holds `4 * n`, `x` holds `n` floats.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
    }

    for il in 0..c.n_layers {
        if let Some(ec) = c.engram.as_ref() {
            if let Some(e) = ec.index_of(il) {
                if let Some(lw) = d.layers[il].engram.as_ref() {
                    if lw.is_hy4_layout(c.hc, n, ec.n_cols(), ec.head_dim) {
                        ctx.engram_apply_hy4_preloaded(sc, lw, e, 0)?;
                    } else if lw.is_dsv4_layout(c.hc, n) {
                        ctx.engram_apply_preloaded(sc, lw, e, 0)?;
                    }
                }
            }
        }

        let l = &d.layers[il];
        let id_hc_attn = l.hc_attn.kind == HcKind::IdentityPrePost;
        let id_hc_ffn = l.hc_ffn.kind == HcKind::IdentityPrePost;
        {
            let (ra, _) = sc.res.split_at_mut(1);
            ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_a, &l.hc_attn, &ra[0], 1)?;
            if id_hc_attn {
                ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_a), 1, 0)?;
            } else if il == 0 {
                ctx.hc_pre(&mut sc.cur, &ra[0], None, 1, 0)?;
            } else {
                ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_f[(il + 1) % 2]), 1, 0)?;
            }
        }
        k.rms_norm(&mut sc.curn, &sc.cur, &l.attn_norm, eps, 1, n32)?;
        let mla_pool = mla_pools.get_mut(il).and_then(Option::as_mut);
        ctx.attention(sc, st_kv, mla_pool, il)?;
        if let Some(pan) = &l.post_attn_norm {
            k.rms_norm_inplace(&mut sc.att, pan, eps, 1, n32)?;
        }
        {
            let (ra, rb) = sc.res.split_at_mut(1);
            ctx.hc_post(&mut rb[0], &sc.att, &ra[0], &sc.mix_a, 1)?;
            ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_f[il % 2], &l.hc_ffn, &rb[0], 1)?;
            if id_hc_ffn {
                ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_f[il % 2]), 1, 0)?;
            } else {
                ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_a), 1, 0)?;
            }
        }
        k.rms_norm(&mut sc.curn, &sc.cur, &l.ffn_norm, eps, 1, n32)?;
        match &l.ffn {
            FfnDev::Dense(df) => ctx.dense_ffn(sc, df, ar_ffn, il, gi == 0)?,
            FfnDev::Moe(mf) => ctx.moe(sc, mf, ar_ffn, il, gi == 0, w)?,
        }
        if w > 1 {
            tp_events
                .all_reduce_gpu_spin(gi, w, k, ar_ffn, n32)
                .context("hy_v4_flash decode graph requires spin all-reduce")??;
        }
        if let Some(pfn) = &l.post_ffn_norm {
            k.rms_norm_inplace(ar_ffn, pfn, eps, 1, n32)?;
        }
        {
            let (ra, rb) = sc.res.split_at_mut(1);
            ctx.hc_post(&mut ra[0], ar_ffn, &rb[0], &sc.mix_f[il % 2], 1)?;
        }
    }

    if gi == 0 {
        match &d.hc_head {
            HcHeadDev::LastLayerMix => {
                ctx.hc_pre(&mut sc.head, &sc.res[0], Some(&sc.mix_f[(c.n_layers - 1) % 2]), 1, 0)?;
            }
            HcHeadDev::ReadMix(mix_tbl) => {
                ctx.hc_pre(&mut sc.head, &sc.res[0], Some(mix_tbl), 1, 0)?;
            }
            HcHeadDev::Mixer(hc_h) => {
                ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_head, hc_h, &sc.res[0], 1)?;
                ctx.hc_pre(&mut sc.head, &sc.res[0], Some(&sc.mix_head), 1, 0)?;
            }
        }
        k.rms_norm(&mut sc.headn, &sc.head, &d.output_norm, eps, 1, n32)?;
        let lm = d.lm.as_ref().unwrap_or(&d.token_embd);
        let mut lm_done = false;
        if let Some(can) = &d.canon {
            lm_done = can.try_matmul(k, lm, &mut sc.logits, &sc.headn, None, 1)?;
        }
        if !lm_done {
            lm.matmul(k, &mut sc.logits, &sc.headn, None, 1)?;
        }
    }
    Ok(())
}

impl Hy4Backend {
    fn can_graph_decode_m1(&self, h: &StepHost, overrides: &[(usize, Arc<Vec<f32>>)], want: Rows) -> bool {
        if h.rows != 1 || want != Rows::Last || !overrides.is_empty() {
            return false;
        }
        if !hy4_graph_enabled() || self.graph_broken || self.prof || self.mla_alloc.is_none() {
            return false;
        }
        let w = self.devs.len();
        if w > 1
            && (!self.tp.events.spin_enabled()
                || self.cfg.hidden > 524_288
                || std::env::var("TLLM_TP_SPIN_AR").is_ok_and(|v| v == "0"))
        {
            return false;
        }
        if self.cfg.engram.is_some() && !self.devs.iter().all(|d| matches!(d.engram, Some(EngramShard::Host { .. }))) {
            return false;
        }
        for d in &self.devs {
            for l in &d.layers {
                if l.mla_absorb.is_none() {
                    return false;
                }
                if let FfnDev::Moe(mf) = &l.ffn {
                    if matches!(mf.experts, MoeExperts::Tiered { .. } | MoeExperts::Pending) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Single parallel host Engram gather across all Engram layers for `M = 1` decode, uploaded into
    /// each GPU's dedicated `sc.eng_bufs[e]` and `sc.eng_valid_dev` before the layer loop / graph launch.
    fn preload_host_engram_m1(&mut self, h: &StepHost) -> Result<()> {
        let Some(ec) = &self.cfg.engram else {
            return Ok(());
        };
        let ne = ec.layers.len();
        let nc = ec.n_cols();
        let hd = ec.head_dim;
        let stride = nc * hd;
        let valid = h.eng_valid.first().copied().unwrap_or(0);
        let upload_valid = self.last_eng_valid_m1 != Some(valid);
        let all_hy4 = ec.layers.iter().all(|&il| {
            self.devs[0]
                .layers
                .get(il)
                .and_then(|lw| lw.engram.as_ref())
                .is_some_and(|ew| ew.is_hy4_layout(self.cfg.hc, self.cfg.hidden, nc, hd))
        });
        // For Hy4.1 Engram layout, `valid == 0` zeroes `emb` inside `engram_norm_rows` and exits
        // `hy4_engram_apply_f32` immediately without touching `res`, so host gather + `eng_bufs` H2D
        // can be skipped entirely on pad/invalid tokens.
        if valid == 0 && all_hy4 {
            if upload_valid {
                for gi in 0..self.devs.len() {
                    self.devs[gi].s.memcpy_htod(&h.eng_valid, &mut self.scs[gi].eng_valid_dev.slice_mut(0..1))?;
                }
                self.last_eng_valid_m1 = Some(valid);
            }
            return Ok(());
        }
        let EngramShard::Host { gguf, tensor_name, ty, cols, row_bytes, .. } =
            self.devs[0].engram.as_ref().context("missing host Engram shard")?
        else {
            bail!("preload_host_engram_m1 requires EngramShard::Host");
        };
        ensure!(*cols == hd, "hy_v4_flash: Engram head_dim mismatch ({cols} != {hd})");
        let t = gguf.tensor(tensor_name)?;
        let raw = gguf.tensor_bytes(t)?;
        let total_rows = raw.len() / (*row_bytes).max(1);
        let mut all_rows = Vec::with_capacity(ne * nc);
        for e in 0..ne {
            all_rows.extend_from_slice(&h.eng_rows[e]);
        }
        let mut host_all = vec![0.0f32; ne * stride];
        gather_engram_host_rows(*ty, raw, &all_rows, *cols, *row_bytes, 0, total_rows, &mut host_all)?;
        for gi in 0..self.devs.len() {
            let s = &self.devs[gi].s;
            let sc = &mut self.scs[gi];
            if upload_valid {
                s.memcpy_htod(&h.eng_valid, &mut sc.eng_valid_dev.slice_mut(0..1))?;
            }
            for e in 0..ne {
                s.memcpy_htod(&host_all[e * stride..(e + 1) * stride], &mut sc.eng_bufs[e].slice_mut(0..stride))?;
            }
        }
        if upload_valid {
            self.last_eng_valid_m1 = Some(valid);
        }
        Ok(())
    }

    /// Capture (once, across all ranks before launching any rank) and launch the per-rank `M = 1`
    /// decode CUDA graphs. Returns `Ok(false)` if capture failed on any rank (all ranks fall back to eager).
    fn run_m1_graph(&mut self, st: &mut SeqState, h: &StepHost) -> Result<bool> {
        let w = self.devs.len();
        if self.decode_graphs.is_none() {
            let mut captured = Vec::with_capacity(w);
            let mut first_nodes = 0usize;
            for gi in 0..w {
                // SAFETY: bind live context owned by `self.tp.ctxs[gi]` before stream capture.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for CUDA graph capture
                let _ = unsafe { cu::cuCtxSetCurrent(self.tp.ctxs[gi].cu_ctx()) };
                if let Err(e) = self.devs[gi].s.synchronize() {
                    tracing::warn!(rank = gi, err = %e, "hy_v4_flash: sync before graph capture failed; running eagerly");
                    self.graph_broken = true;
                    return Ok(false);
                }
                // `tp.streams[gi]` is `ctx.default_stream()` (legacy stream 0), which CUDA forbids capturing
                // directly (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`). Capture on a dedicated non-default stream
                // by temporarily rebinding `self.devs[gi].s` and `self.tp.kernels[gi]` (reusing its scratch
                // buffers with no dangling pointers), then launch the instantiated graph on `self.devs[gi].s`.
                let cap_s = match self.tp.ctxs[gi].new_stream() {
                    Ok(cs) => cs,
                    Err(e) => {
                        tracing::warn!(rank = gi, err = %e, "hy_v4_flash: new_stream for graph capture failed; running eagerly");
                        self.graph_broken = true;
                        return Ok(false);
                    }
                };
                let prev_s = std::mem::replace(&mut self.devs[gi].s, cap_s.clone());
                self.tp.kernels[gi].set_stream(cap_s.clone());
                let begin = cap_s.begin_capture(cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
                let (rec, cap) = match begin {
                    Ok(()) => {
                        let rec = run_rank_m1_body(
                            gi,
                            w,
                            &self.cfg,
                            &self.devs[gi],
                            &self.tp.kernels[gi],
                            &self.tp.events,
                            &mut self.scs[gi],
                            &mut self.mla_pools[gi],
                            &mut self.ar_ffn[gi],
                            &mut st.kv[gi],
                            h,
                            &self.ratio_list,
                            self.score_cap,
                            self.mla_tstride,
                        );
                        (rec, cap_s.end_capture(cu::CUgraphInstantiate_flags(0)))
                    }
                    Err(e) => (Err(e.into()), Ok(None)),
                };
                self.tp.kernels[gi].set_stream(prev_s.clone());
                self.devs[gi].s = prev_s;
                drop(cap_s);
                match (rec, cap) {
                    (Ok(()), Ok(Some(g))) => {
                        if let Err(e) = g.upload() {
                            tracing::warn!(rank = gi, err = %e, "hy_v4_flash: graph upload failed; running eagerly");
                            self.graph_broken = true;
                            return Ok(false);
                        }
                        if gi == 0 {
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI query
                            unsafe {
                                let _ = cu::cuGraphGetNodes(g.cu_graph(), std::ptr::null_mut(), &mut first_nodes);
                            }
                        }
                        captured.push(SendGraph(g));
                    }
                    (rec, cap) => {
                        tracing::warn!(
                            rank = gi,
                            body = ?rec.err(),
                            capture = ?cap.err(),
                            "hy_v4_flash: M=1 decode graph capture failed; all ranks fall back to eager"
                        );
                        self.graph_broken = true;
                        return Ok(false);
                    }
                }
            }
            tracing::info!(
                world = w,
                layers = self.cfg.n_layers,
                nodes = first_nodes,
                "hy_v4_flash: captured per-rank M=1 decode CUDA graph"
            );
            self.decode_graphs = Some(captured);
        }

        let graphs = self.decode_graphs.as_ref().context("decode_graphs missing")?;
        for gi in 0..w {
            // SAFETY: bind live context owned by `self.tp.ctxs[gi]` before launching rank `gi`'s graph on its stream.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for CUDA graph launch
            let _ = unsafe { cu::cuCtxSetCurrent(self.tp.ctxs[gi].cu_ctx()) };
            // SAFETY: all input buffers (`ids_in`, `mla_*`, `eng_bufs`, `eng_valid_dev`) were updated on `self.devs[gi].s`
            // before this async launch, and every rank executes the exact same 42 spin all-reduces in lockstep.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for CUDA graph launch
            unsafe { cu::cuGraphLaunch(graphs[gi].0.cu_graph_exec(), self.devs[gi].s.cu_stream()) }.result()?;
        }
        Ok(true)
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
        ensure!(rows >= 1 && rows <= self.max_rows, "chunk of {rows} rows (max {})", self.max_rows);
        for &t in tokens {
            ensure!((t as usize) < self.cfg.vocab, "token {t} >= vocab {}", self.cfg.vocab);
        }
        ensure!(
            start + rows <= self.max_context,
            "context {} exceeds the configured maximum {}",
            start + rows,
            self.max_context
        );
        let host = self.host_step(seq, tokens, start)?;
        self.ensure_seq(seq, start + rows)?;
        let mut st = self.seqs.remove(&seq).context("sequence state")?;
        let r = self.run_inner(&mut st, &host, chunk_off, overrides, want);
        self.seqs.insert(seq, st);
        r
    }

    fn run_inner(
        &mut self,
        st: &mut SeqState,
        h: &StepHost,
        chunk_off: usize,
        overrides: &[(usize, Arc<Vec<f32>>)],
        want: Rows,
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let w = self.devs.len();
        let rows = h.rows;
        let n = c.hidden;
        let prof = self.prof;
        let t0 = std::time::Instant::now();

        let use_m1_graph = self.can_graph_decode_m1(h, overrides, want);

        for gi in 0..w {
            let (d, k, sc) = (&self.devs[gi], &self.tp.kernels[gi], &mut self.scs[gi]);
            let s = &d.s;
            s.memcpy_htod(&h.tokens, &mut sc.ids_in.slice_mut(0..rows))?;
            if !use_m1_graph {
                let half = c.rope_dim / 2;
                if half > 0 {
                    for (dst, src) in [
                        (&mut sc.pcos, &h.pcos),
                        (&mut sc.psin, &h.psin),
                        (&mut sc.scos, &h.scos),
                        (&mut sc.ssin, &h.ssin),
                        (&mut sc.ycos, &h.ycos),
                        (&mut sc.ysin, &h.ysin),
                    ] {
                        s.memcpy_htod(src, &mut dst.slice_mut(0..rows * half))?;
                    }
                    for slot in 0..self.ratio_list.len() {
                        let nb = h.b0[slot].len();
                        if nb > 0 {
                            s.memcpy_htod(&h.b0[slot], &mut sc.b0[slot].slice_mut(0..nb))?;
                            s.memcpy_htod(&h.bcos[slot], &mut sc.bcos[slot].slice_mut(0..nb * half))?;
                            s.memcpy_htod(&h.bsin[slot], &mut sc.bsin[slot].slice_mut(0..nb * half))?;
                        }
                    }
                }
            }
            if self.mla_alloc.is_some() {
                if c.rope_dim > 0 {
                    s.memcpy_htod(&h.mla_rope_plain, &mut sc.mla_rope_plain.slice_mut(0..rows * c.rope_dim))?;
                    s.memcpy_htod(&h.mla_rope_swa, &mut sc.mla_rope_swa.slice_mut(0..rows * c.rope_dim))?;
                    s.memcpy_htod(&h.mla_rope_yarn, &mut sc.mla_rope_yarn.slice_mut(0..rows * c.rope_dim))?;
                }
                s.memset_zeros(&mut sc.mla_row_seg.slice_mut(0..rows))?;
                s.memcpy_htod(&h.mla_row_pos, &mut sc.mla_row_pos.slice_mut(0..rows))?;
                let n_tab = st.mla_table.len();
                if n_tab > 0 {
                    s.memcpy_htod(&st.mla_table, &mut sc.mla_tables.slice_mut(0..n_tab))?;
                }
            }
            if use_m1_graph {
                continue;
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
            let mut lb = s.launch_builder(&d.lk.embed_expand);
            lb.arg(&mut sc.res[0]).arg(&sc.x).arg(&n32);
            // SAFETY: `res` holds `rows * 4 * n`, `x` `rows * n` floats.
            unsafe { lb.launch(cfg1((n32.div_ceil(256), rows as u32), 256)) }?;
        }

        if use_m1_graph {
            self.preload_host_engram_m1(h)?;
            if self.run_m1_graph(st, h)? {
                st.len = h.start + 1;
                let vocab = self.cfg.vocab;
                let out = self.devs[0].s.clone_dtoh(&self.scs[0].logits.slice(0..vocab))?;
                self.devs[0].s.synchronize()?;
                return Ok(vec![out]);
            }
            // Capture failed on at least one rank (`self.graph_broken = true`); finish this step eagerly.
            for gi in 0..w {
                let (d, k, sc) = (&self.devs[gi], &self.tp.kernels[gi], &mut self.scs[gi]);
                d.token_embd.gather(k, &mut sc.x, &sc.ids_in, 1)?;
                let n32 = n as u32;
                let mut lb = d.s.launch_builder(&d.lk.embed_expand);
                lb.arg(&mut sc.res[0]).arg(&sc.x).arg(&n32);
                // SAFETY: `res` holds `4 * n`, `x` `n` floats.
                unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
            }
        }
        let c = &self.cfg;

        let cur = 0usize;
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

        for il in 0..c.n_layers {
            if let Some(ec) = c.engram.as_ref() {
                if let Some(e) = ec.index_of(il) {
                    let use_hy4_engram = self.devs[0].layers[il]
                        .engram
                        .as_ref()
                        .is_some_and(|ew| ew.is_hy4_layout(c.hc, n, ec.n_cols(), ec.head_dim));
                    let use_dsv4_engram = !use_hy4_engram
                        && self.devs[0].layers[il].engram.as_ref().is_some_and(|ew| ew.is_dsv4_layout(c.hc, n));
                    if use_hy4_engram || use_dsv4_engram {
                        let len = (rows * ec.n_cols() * ec.head_dim) as u32;
                        let all_host = self.devs.iter().all(|d| matches!(d.engram, Some(EngramShard::Host { .. })));
                        if all_host {
                            if let Some(EngramShard::Host { gguf, tensor_name, ty, cols, row_bytes, .. }) =
                                &self.devs[0].engram
                            {
                                ensure!(
                                    *cols == ec.head_dim,
                                    "hy_v4_flash: Engram head_dim mismatch ({cols} != {})",
                                    ec.head_dim
                                );
                                let t = gguf.tensor(tensor_name)?;
                                let raw = gguf.tensor_bytes(t)?;
                                let total_rows = raw.len() / (*row_bytes).max(1);
                                let mut host_emb = vec![0.0f32; len as usize];
                                gather_engram_host_rows(
                                    *ty,
                                    raw,
                                    &h.eng_rows[e],
                                    *cols,
                                    *row_bytes,
                                    0,
                                    total_rows,
                                    &mut host_emb,
                                )?;
                                for gi in 0..w {
                                    self.devs[gi]
                                        .s
                                        .memcpy_htod(&host_emb, &mut self.ar_emb[gi].slice_mut(0..host_emb.len()))?;
                                }
                            }
                        } else {
                            for gi in 0..w {
                                let ctx = Ctx {
                                    c,
                                    d: &self.devs[gi],
                                    k: &self.tp.kernels[gi],
                                    h,
                                    ratio_list: &self.ratio_list,
                                    score_cap: self.score_cap,
                                    mla_tstride: self.mla_tstride,
                                };
                                ctx.engram_gather(&mut self.scs[gi], &mut self.ar_emb[gi], e)?;
                            }
                            self.tp.all_reduce_sum(&mut self.ar_emb, len)?;
                        }
                        for gi in 0..w {
                            let ctx = Ctx {
                                c,
                                d: &self.devs[gi],
                                k: &self.tp.kernels[gi],
                                h,
                                ratio_list: &self.ratio_list,
                                score_cap: self.score_cap,
                                mla_tstride: self.mla_tstride,
                            };
                            let lw = ctx.d.layers[il].engram.as_ref().context("engram weights")?;
                            if use_hy4_engram {
                                ctx.engram_apply_hy4(&mut self.scs[gi], lw, &mut self.ar_emb[gi], cur)?;
                            } else {
                                ctx.engram_apply(&mut self.scs[gi], lw, &self.ar_emb[gi], cur)?;
                            }
                        }
                    }
                }
            }

            for gi in 0..w {
                let ctx = Ctx {
                    c,
                    d: &self.devs[gi],
                    k: &self.tp.kernels[gi],
                    h,
                    ratio_list: &self.ratio_list,
                    score_cap: self.score_cap,
                    mla_tstride: self.mla_tstride,
                };
                let l = &ctx.d.layers[il];
                let sc = &mut self.scs[gi];
                let eps = c.eps;
                let id_hc_attn = l.hc_attn.kind == HcKind::IdentityPrePost;
                let id_hc_ffn = l.hc_ffn.kind == HcKind::IdentityPrePost;
                {
                    let (ra, _) = sc.res.split_at_mut(1);
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_a, &l.hc_attn, &ra[0], rows)?;
                    if id_hc_attn {
                        ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_a), rows, 0)?;
                    } else if il == 0 {
                        ctx.hc_pre(&mut sc.cur, &ra[0], None, rows, 0)?;
                    } else {
                        ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_f[(il + 1) % 2]), rows, 0)?;
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.attn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                let mla_pool = self.mla_pools[gi].get_mut(il).and_then(Option::as_mut);
                ctx.attention(sc, &mut st.kv[gi], mla_pool, il)?;
                if let Some(pan) = &l.post_attn_norm {
                    ctx.k.rms_norm_inplace(&mut sc.att, pan, eps, rows as u32, n as u32)?;
                }
                lap(ctx.d, 1, prof && gi == 0)?;
                {
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut rb[0], &sc.att, &ra[0], &sc.mix_a, rows)?;
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_f[il % 2], &l.hc_ffn, &rb[0], rows)?;
                    if id_hc_ffn {
                        ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_f[il % 2]), rows, 0)?;
                    } else {
                        ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_a), rows, 0)?;
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.ffn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                match &l.ffn {
                    FfnDev::Dense(df) => ctx.dense_ffn(sc, df, &mut self.ar_ffn[gi], il, gi == 0)?,
                    FfnDev::Moe(mf) => ctx.moe(sc, mf, &mut self.ar_ffn[gi], il, gi == 0, w)?,
                }
                lap(ctx.d, 2, prof && gi == 0)?;
            }
            self.tp.all_reduce_sum(&mut self.ar_ffn, (rows * n) as u32)?;
            for gi in 0..w {
                let ctx = Ctx {
                    c,
                    d: &self.devs[gi],
                    k: &self.tp.kernels[gi],
                    h,
                    ratio_list: &self.ratio_list,
                    score_cap: self.score_cap,
                    mla_tstride: self.mla_tstride,
                };
                if let Some(pfn) = &ctx.d.layers[il].post_ffn_norm {
                    ctx.k.rms_norm_inplace(&mut self.ar_ffn[gi], pfn, c.eps, rows as u32, n as u32)?;
                }
                let sc = &mut self.scs[gi];
                let (ra, rb) = sc.res.split_at_mut(1);
                ctx.hc_post(&mut ra[0], &self.ar_ffn[gi], &rb[0], &sc.mix_f[il % 2], rows)?;
            }
            lap(&self.devs[0], 3, prof)?;
        }

        st.len = h.start + rows;
        if want == Rows::None {
            for d in &self.devs {
                d.s.synchronize()?;
            }
            return Ok(Vec::new());
        }

        let (rows_sel, row0) = if want == Rows::All { (rows, 0) } else { (1, rows - 1) };
        let ctx = Ctx {
            c,
            d: &self.devs[0],
            k: &self.tp.kernels[0],
            h,
            ratio_list: &self.ratio_list,
            score_cap: self.score_cap,
            mla_tstride: self.mla_tstride,
        };
        let sc = &mut self.scs[0];
        match &ctx.d.hc_head {
            HcHeadDev::LastLayerMix => {
                ctx.hc_pre(&mut sc.head, &sc.res[cur], Some(&sc.mix_f[(c.n_layers - 1) % 2]), rows_sel, row0)?;
            }
            HcHeadDev::ReadMix(mix_tbl) => {
                ctx.hc_pre(&mut sc.head, &sc.res[cur], Some(mix_tbl), rows_sel, row0)?;
            }
            HcHeadDev::Mixer(hc_h) => {
                ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_head, hc_h, &sc.res[cur], rows)?;
                ctx.hc_pre(&mut sc.head, &sc.res[cur], Some(&sc.mix_head), rows_sel, row0)?;
            }
        }
        ctx.k.rms_norm(&mut sc.headn, &sc.head, &ctx.d.output_norm, c.eps, rows_sel as u32, n as u32)?;
        let lm = ctx.d.lm.as_ref().unwrap_or(&ctx.d.token_embd);
        let mut lm_done = false;
        if let Some(can) = &ctx.d.canon {
            lm_done = can.try_matmul(ctx.k, lm, &mut sc.logits, &sc.headn, None, rows_sel as u32)?;
        }
        if !lm_done {
            lm.matmul(ctx.k, &mut sc.logits, &sc.headn, None, rows_sel as u32)?;
        }
        let out = ctx.s().clone_dtoh(&sc.logits.slice(0..rows_sel * c.vocab))?;
        ctx.s().synchronize()?;
        if prof {
            eprintln!(
                "[hy4] step of {rows} rows: {:.2} ms (hc+norm {:.2}, attn {:.2}, ffn/moe {:.2}, ar+post {:.2})",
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
    /// Requires all layers to use absorbed `MlaKernels` (which take per-row `row_seg` / `row_pos` / `tables`).
    /// Shares dense projections, zero-sync iHC mixers, `post_attention_norm`/`post_ffw_norm`, router, shared expert,
    /// `UnifiedMoeLayer` (`sort_pairs` + `launch_grouped`, reading resident MoE weights once per step), all-reduce,
    /// and LM head across all `B` rows.
    fn run_decode_batch(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let rows = items.len();
        ensure!(rows >= 1 && rows <= self.max_rows, "hy_v4_flash: decode batch of {rows} rows (max {})", self.max_rows);
        for it in items {
            ensure!(
                it.tokens.len() == 1,
                "hy_v4_flash: decode batch expects 1 token per item, got {}",
                it.tokens.len()
            );
            let t = it.tokens[0];
            ensure!((t as usize) < self.cfg.vocab, "hy_v4_flash: token {t} >= vocab {}", self.cfg.vocab);
            ensure!(
                it.start_pos < self.max_context,
                "hy_v4_flash: context {} exceeds the configured maximum {}",
                it.start_pos + 1,
                self.max_context
            );
            let st = self.seqs.get_mut(&it.seq).with_context(|| {
                format!("hy_v4_flash: sequence {} starts at {} without cached positions", it.seq, it.start_pos)
            })?;
            if it.start_pos > st.len {
                bail!(
                    "hy_v4_flash: sequence {} has {} cached positions, asked to continue at {}",
                    it.seq,
                    st.len,
                    it.start_pos
                );
            }
            st.len = st.len.min(it.start_pos);
        }
        let host = self.host_decode_batch(items)?;
        for it in items {
            self.ensure_seq(it.seq, it.start_pos + 1)?;
        }
        let mut sts: Vec<(SeqId, SeqState)> = Vec::with_capacity(rows);
        for it in items {
            sts.push((it.seq, self.seqs.remove(&it.seq).context("sequence state")?));
        }
        let r = self.run_decode_batch_inner(&mut sts, items, &host);
        for (seq, st) in sts {
            self.seqs.insert(seq, st);
        }
        r
    }

    fn run_decode_batch_inner(
        &mut self,
        sts: &mut [(SeqId, SeqState)],
        items: &[ForwardItem],
        h: &StepHost,
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let w = self.devs.len();
        let rows = h.rows;
        let n = c.hidden;
        let prof = self.prof;
        let t0 = std::time::Instant::now();

        let row_seg_u32: Vec<u32> = (0..rows as u32).collect();
        let tstride = self.mla_tstride.max(1);
        let mut table_pad = vec![0u32; rows * tstride];
        for (r, (_, st)) in sts.iter().enumerate() {
            let dst = &mut table_pad[r * tstride..(r + 1) * tstride];
            let copy = st.mla_table.len().min(dst.len());
            dst[..copy].copy_from_slice(&st.mla_table[..copy]);
        }

        for gi in 0..w {
            let (d, k, sc) = (&self.devs[gi], &self.tp.kernels[gi], &mut self.scs[gi]);
            let s = &d.s;
            s.memcpy_htod(&h.tokens, &mut sc.ids_in.slice_mut(0..rows))?;
            if c.rope_dim > 0 {
                s.memcpy_htod(&h.mla_rope_plain, &mut sc.mla_rope_plain.slice_mut(0..rows * c.rope_dim))?;
                s.memcpy_htod(&h.mla_rope_swa, &mut sc.mla_rope_swa.slice_mut(0..rows * c.rope_dim))?;
                s.memcpy_htod(&h.mla_rope_yarn, &mut sc.mla_rope_yarn.slice_mut(0..rows * c.rope_dim))?;
            }
            s.memcpy_htod(&row_seg_u32, &mut sc.mla_row_seg.slice_mut(0..rows))?;
            s.memcpy_htod(&h.mla_row_pos, &mut sc.mla_row_pos.slice_mut(0..rows))?;
            s.memcpy_htod(&table_pad, &mut sc.mla_tables.slice_mut(0..table_pad.len()))?;
            d.token_embd.gather(k, &mut sc.x, &sc.ids_in, rows as u32)?;
            for (r, it) in items.iter().enumerate() {
                for (off, flat) in &it.embed_overrides {
                    if *off == 0 && flat.len() >= n {
                        s.memcpy_htod(&flat[0..n], &mut sc.x.slice_mut(r * n..(r + 1) * n))?;
                    }
                }
            }
            let n32 = n as u32;
            let mut lb = s.launch_builder(&d.lk.embed_expand);
            lb.arg(&mut sc.res[0]).arg(&sc.x).arg(&n32);
            // SAFETY: `res[0]` holds `rows * 4 * n`, `x` `rows * n` floats.
            unsafe { lb.launch(cfg1((n32.div_ceil(256), rows as u32), 256)) }?;
        }

        let cur = 0usize;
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

        for il in 0..c.n_layers {
            if let Some(ec) = c.engram.as_ref() {
                if let Some(e) = ec.index_of(il) {
                    let use_hy4_engram = self.devs[0].layers[il]
                        .engram
                        .as_ref()
                        .is_some_and(|ew| ew.is_hy4_layout(c.hc, n, ec.n_cols(), ec.head_dim));
                    let use_dsv4_engram = !use_hy4_engram
                        && self.devs[0].layers[il].engram.as_ref().is_some_and(|ew| ew.is_dsv4_layout(c.hc, n));
                    if use_hy4_engram || use_dsv4_engram {
                        let len = (rows * ec.n_cols() * ec.head_dim) as u32;
                        let all_host = self.devs.iter().all(|d| matches!(d.engram, Some(EngramShard::Host { .. })));
                        if all_host {
                            if let Some(EngramShard::Host { gguf, tensor_name, ty, cols, row_bytes, .. }) =
                                &self.devs[0].engram
                            {
                                ensure!(
                                    *cols == ec.head_dim,
                                    "hy_v4_flash: Engram head_dim mismatch ({cols} != {})",
                                    ec.head_dim
                                );
                                let t = gguf.tensor(tensor_name)?;
                                let raw = gguf.tensor_bytes(t)?;
                                let total_rows = raw.len() / (*row_bytes).max(1);
                                let mut host_emb = vec![0.0f32; len as usize];
                                gather_engram_host_rows(
                                    *ty,
                                    raw,
                                    &h.eng_rows[e],
                                    *cols,
                                    *row_bytes,
                                    0,
                                    total_rows,
                                    &mut host_emb,
                                )?;
                                for gi in 0..w {
                                    self.devs[gi]
                                        .s
                                        .memcpy_htod(&host_emb, &mut self.ar_emb[gi].slice_mut(0..host_emb.len()))?;
                                }
                            }
                        } else {
                            for gi in 0..w {
                                let ctx = Ctx {
                                    c,
                                    d: &self.devs[gi],
                                    k: &self.tp.kernels[gi],
                                    h,
                                    ratio_list: &self.ratio_list,
                                    score_cap: self.score_cap,
                                    mla_tstride: self.mla_tstride,
                                };
                                ctx.engram_gather(&mut self.scs[gi], &mut self.ar_emb[gi], e)?;
                            }
                            self.tp.all_reduce_sum(&mut self.ar_emb, len)?;
                        }
                        for gi in 0..w {
                            let ctx = Ctx {
                                c,
                                d: &self.devs[gi],
                                k: &self.tp.kernels[gi],
                                h,
                                ratio_list: &self.ratio_list,
                                score_cap: self.score_cap,
                                mla_tstride: self.mla_tstride,
                            };
                            let lw = ctx.d.layers[il].engram.as_ref().context("engram weights")?;
                            if use_hy4_engram {
                                ctx.engram_apply_hy4(&mut self.scs[gi], lw, &mut self.ar_emb[gi], cur)?;
                            } else {
                                ctx.engram_apply(&mut self.scs[gi], lw, &self.ar_emb[gi], cur)?;
                            }
                        }
                    }
                }
            }

            for gi in 0..w {
                let ctx = Ctx {
                    c,
                    d: &self.devs[gi],
                    k: &self.tp.kernels[gi],
                    h,
                    ratio_list: &self.ratio_list,
                    score_cap: self.score_cap,
                    mla_tstride: self.mla_tstride,
                };
                let l = &ctx.d.layers[il];
                let sc = &mut self.scs[gi];
                let eps = c.eps;
                let id_hc_attn = l.hc_attn.kind == HcKind::IdentityPrePost;
                let id_hc_ffn = l.hc_ffn.kind == HcKind::IdentityPrePost;
                {
                    let (ra, _) = sc.res.split_at_mut(1);
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_a, &l.hc_attn, &ra[0], rows)?;
                    if id_hc_attn {
                        ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_a), rows, 0)?;
                    } else if il == 0 {
                        ctx.hc_pre(&mut sc.cur, &ra[0], None, rows, 0)?;
                    } else {
                        ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_f[(il + 1) % 2]), rows, 0)?;
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.attn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                let mla_pool = self.mla_pools[gi].get_mut(il).and_then(Option::as_mut);
                ctx.attention(sc, &mut sts[0].1.kv[gi], mla_pool, il)?;
                if let Some(pan) = &l.post_attn_norm {
                    ctx.k.rms_norm_inplace(&mut sc.att, pan, eps, rows as u32, n as u32)?;
                }
                lap(ctx.d, 1, prof && gi == 0)?;
                {
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut rb[0], &sc.att, &ra[0], &sc.mix_a, rows)?;
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_f[il % 2], &l.hc_ffn, &rb[0], rows)?;
                    if id_hc_ffn {
                        ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_f[il % 2]), rows, 0)?;
                    } else {
                        ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_a), rows, 0)?;
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.ffn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                match &l.ffn {
                    FfnDev::Dense(df) => ctx.dense_ffn(sc, df, &mut self.ar_ffn[gi], il, gi == 0)?,
                    FfnDev::Moe(mf) => ctx.moe(sc, mf, &mut self.ar_ffn[gi], il, gi == 0, w)?,
                }
                lap(ctx.d, 2, prof && gi == 0)?;
            }
            self.tp.all_reduce_sum(&mut self.ar_ffn, (rows * n) as u32)?;
            for gi in 0..w {
                let ctx = Ctx {
                    c,
                    d: &self.devs[gi],
                    k: &self.tp.kernels[gi],
                    h,
                    ratio_list: &self.ratio_list,
                    score_cap: self.score_cap,
                    mla_tstride: self.mla_tstride,
                };
                if let Some(pfn) = &ctx.d.layers[il].post_ffn_norm {
                    ctx.k.rms_norm_inplace(&mut self.ar_ffn[gi], pfn, c.eps, rows as u32, n as u32)?;
                }
                let sc = &mut self.scs[gi];
                let (ra, rb) = sc.res.split_at_mut(1);
                ctx.hc_post(&mut ra[0], &self.ar_ffn[gi], &rb[0], &sc.mix_f[il % 2], rows)?;
            }
            lap(&self.devs[0], 3, prof)?;
        }

        for (r, &start_r) in h.starts.iter().enumerate() {
            sts[r].1.len = start_r + 1;
        }
        if !items.iter().any(|it| it.need_logits) {
            for d in &self.devs {
                d.s.synchronize()?;
            }
            return Ok(Vec::new());
        }

        let ctx = Ctx {
            c,
            d: &self.devs[0],
            k: &self.tp.kernels[0],
            h,
            ratio_list: &self.ratio_list,
            score_cap: self.score_cap,
            mla_tstride: self.mla_tstride,
        };
        let sc = &mut self.scs[0];
        match &ctx.d.hc_head {
            HcHeadDev::LastLayerMix => {
                ctx.hc_pre(&mut sc.head, &sc.res[cur], Some(&sc.mix_f[(c.n_layers - 1) % 2]), rows, 0)?;
            }
            HcHeadDev::ReadMix(mix_tbl) => {
                ctx.hc_pre(&mut sc.head, &sc.res[cur], Some(mix_tbl), rows, 0)?;
            }
            HcHeadDev::Mixer(hc_h) => {
                ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_head, hc_h, &sc.res[cur], rows)?;
                ctx.hc_pre(&mut sc.head, &sc.res[cur], Some(&sc.mix_head), rows, 0)?;
            }
        }
        ctx.k.rms_norm(&mut sc.headn, &sc.head, &ctx.d.output_norm, c.eps, rows as u32, n as u32)?;
        let lm = ctx.d.lm.as_ref().unwrap_or(&ctx.d.token_embd);
        let mut lm_done = false;
        if let Some(can) = &ctx.d.canon {
            lm_done = can.try_matmul(ctx.k, lm, &mut sc.logits, &sc.headn, None, rows as u32)?;
        }
        if !lm_done {
            lm.matmul(ctx.k, &mut sc.logits, &sc.headn, None, rows as u32)?;
        }
        let out = ctx.s().clone_dtoh(&sc.logits.slice(0..rows * c.vocab))?;
        ctx.s().synchronize()?;
        if prof {
            eprintln!(
                "[hy4] decode batch of {rows} rows: {:.2} ms (hc+norm {:.2}, attn {:.2}, ffn/moe {:.2}, ar+post {:.2})",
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
                bail!("hy_v4_flash: sequence {} has {} cached positions, asked to continue at {start}", it.seq, st.len);
            }
            st.len = st.len.min(start);
        } else if start != 0 {
            bail!("hy_v4_flash: sequence {} starts at {start} without cached positions", it.seq);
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

impl Backend for Hy4Backend {
    fn info(&self) -> BackendInfo {
        BackendInfo { num_kv_blocks: 1 << 20, block_size: 16, vocab: self.cfg.vocab, max_context: self.max_context }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let all_mla = self.mla_alloc.is_some() && self.devs[0].layers.iter().all(|l| l.mla_absorb.is_some());
        let all_single_decode = all_mla && items.len() > 1 && {
            let mut seen = std::collections::HashSet::with_capacity(items.len());
            items.iter().all(|it| {
                it.tokens.len() == 1
                    && seen.insert(it.seq)
                    && self.seqs.get(&it.seq).is_some_and(|st| it.start_pos <= st.len)
            })
        };
        if all_single_decode {
            let mut res = Vec::with_capacity(items.len());
            for chunk in items.chunks(self.max_rows) {
                if chunk.len() == 1 {
                    let it = &chunk[0];
                    let want = if it.need_logits { Rows::Last } else { Rows::None };
                    let mut rows = self.run_item(it, &it.tokens, it.start_pos, want)?;
                    if it.need_logits {
                        res.push(rows.pop().context("no logits row")?);
                    }
                } else {
                    res.extend(self.run_decode_batch(chunk)?);
                }
            }
            return Ok(res);
        }
        let mut res = Vec::new();
        for it in items {
            ensure!(!it.tokens.is_empty(), "empty chunk");
            let want = if it.need_logits { Rows::Last } else { Rows::None };
            let mut rows = self.run_item(it, &it.tokens, it.start_pos, want)?;
            if it.need_logits {
                res.push(rows.pop().context("no logits row")?);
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
        bail!("Hy4.1-Flash is a chat/completion model; use /v1/chat/completions")
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        if let Some(st) = self.seqs.get_mut(&seq) {
            st.len = st.len.min(new_computed_len);
        }
        if let Some(h) = self.hist.get_mut(&seq) {
            h.truncate(new_computed_len);
        }
    }

    fn release(&mut self, seq: SeqId) {
        if let Some(mut st) = self.seqs.remove(&seq) {
            if let Some(alloc) = self.mla_alloc.as_mut() {
                alloc.release(&mut st.mla_table);
            }
        }
        self.hist.remove(&seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tllm_gguf::write::Builder;

    fn write_temp_gguf(tag: &str, bytes: Vec<u8>) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tllm_hy4_{tag}_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("model.gguf");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn build_hy4_meta_gguf(arch: &str, use_swa_pattern: bool) -> Vec<u8> {
        let n_backbone = 42usize;
        let n_nextn = 1usize;
        let block_count = n_backbone + n_nextn;
        let hidden = 4096u64;
        let vocab = 128_000u64;
        let kv_lora = 512u64;
        let rope_dim = 64u64;
        let idx_dim = 128u64;
        let lat_dim = 512u64;

        // 12 global sparse IndexPool layers (first 12) + 30 SWA-512 layers (remaining 30).
        let is_swa: Vec<bool> = (0..n_backbone).map(|i| i >= 12).collect();
        let is_idx: Vec<bool> = is_swa.iter().map(|&s| !s).collect();
        let expert_ff: Vec<Value> = (0..block_count).map(|i| Value::U32(if i == 0 { 0 } else { 1536 })).collect();
        let dense_ff: Vec<Value> = (0..block_count).map(|i| Value::U32(if i == 0 { 16384 } else { 0 })).collect();

        let p = arch;
        let mut b = Builder::new()
            .kv("general.architecture", Value::String(p.into()))
            .kv(&format!("{p}.embedding_length"), Value::U32(hidden as u32))
            .kv(&format!("{p}.block_count"), Value::U32(block_count as u32))
            .kv(&format!("{p}.nextn_predict_layers"), Value::U32(n_nextn as u32))
            .kv(&format!("{p}.leading_dense_block_count"), Value::U32(1))
            .kv(&format!("{p}.vocab_size"), Value::U32(vocab as u32))
            .kv(&format!("{p}.context_length"), Value::U32(131_072))
            .kv(&format!("{p}.hyper_connection.count"), Value::U32(4))
            .kv(&format!("{p}.hyper_connection.sinkhorn_iterations"), Value::U32(20))
            .kv(&format!("{p}.attention.head_count"), Value::U32(64))
            .kv(&format!("{p}.attention.kv_lora_rank"), Value::U32(kv_lora as u32))
            .kv(&format!("{p}.attention.q_lora_rank"), Value::U32(1536))
            .kv(&format!("{p}.rope.dimension_count"), Value::U32(rope_dim as u32))
            .kv(&format!("{p}.attention.sliding_window"), Value::U32(512))
            .kv(&format!("{p}.attention.indexer.head_count"), Value::U32(32))
            .kv(&format!("{p}.attention.indexer.key_length"), Value::U32(idx_dim as u32))
            .kv(&format!("{p}.attention.indexer.top_k"), Value::U32(2048))
            .kv(&format!("{p}.expert_count"), Value::U32(512))
            .kv(&format!("{p}.expert_used_count"), Value::U32(16))
            .kv(&format!("{p}.expert_shared_count"), Value::U32(1))
            .kv(&format!("{p}.expert_gating_func"), Value::U32(4))
            .kv(&format!("{p}.feed_forward_length"), Value::Array(dense_ff))
            .kv(&format!("{p}.expert_feed_forward_length"), Value::Array(expert_ff))
            .kv(&format!("{p}.swiglu_clamp"), Value::F32(7.0))
            // Engram metadata (2 modules at layers 2 and 14, ngram=3, heads=2 => 4 cols/token)
            .kv(&format!("{p}.ple.layers"), Value::Array(vec![Value::U32(2), Value::U32(14)]))
            .kv(&format!("{p}.ple.ngram_size"), Value::U32(3))
            .kv(&format!("{p}.ple.heads_per_ngram"), Value::U32(2))
            .kv(&format!("{p}.embedding_length_per_layer_input"), Value::U32(128))
            .kv(&format!("{p}.ple.layer_multipliers"), Value::Array((0..6).map(|i| Value::U64(1000003 + i)).collect()))
            .kv(&format!("{p}.ple.head_offsets"), Value::Array((0..8).map(|i| Value::U64(i * 16)).collect()))
            .kv(&format!("{p}.ple.head_vocab_sizes"), Value::Array(vec![Value::U64(17); 8]))
            .kv(&format!("{p}.engram.pad_token_id"), Value::U32(1))
            .kv(&format!("{p}.engram.token_map"), Value::Array((0..16).map(Value::U64).collect()));

        if use_swa_pattern {
            b = b.kv(
                &format!("{p}.attention.sliding_window_pattern"),
                Value::Array(is_swa.iter().copied().map(Value::Bool).collect()),
            );
        } else {
            b = b.kv(
                &format!("{p}.attention.indexer.types"),
                Value::Array(is_idx.iter().copied().map(Value::Bool).collect()),
            );
        }

        // Tiny placeholder tensors for LatentMoE projection detection + Engram table presence check.
        b = b
            .tensor("blk.1.ffn_routed_down.weight", &[hidden, lat_dim], GgmlType::F32, vec![0u8; 4])
            .tensor("blk.1.ffn_routed_up.weight", &[lat_dim, hidden], GgmlType::F32, vec![0u8; 4])
            .tensor("per_layer_token_embd.weight", &[128, 256], GgmlType::F32, vec![0u8; 4]);
        b.build()
    }

    #[test]
    fn hy4_config_parses_42l_spec() {
        let path = write_temp_gguf("cfg-42l", build_hy4_meta_gguf("hy_v4_flash", true));
        let g = Gguf::open(&path).unwrap();
        let c = Hy4Config::from_gguf(&g).unwrap();
        let _ = std::fs::remove_dir_all(path.parent().unwrap());

        assert_eq!(c.n_layers, 42);
        assert_eq!(c.n_nextn, 1);
        assert_eq!(c.hc, 4);
        assert_eq!(c.hidden, 4096);
        assert_eq!(c.vocab, 128_000);
        assert_eq!(c.n_head, 64);
        assert_eq!(c.head_dim, 576);
        assert_eq!(c.rope_dim, 64);
        assert_eq!(c.window, 512);
        assert_eq!(c.n_index_pool_layers(), 12);
        assert_eq!(c.n_swa_layers(), 30);
        assert_eq!(c.n_dense_layers(), 1);
        assert_eq!(c.n_moe_layers(), 41);
        assert!(c.is_dense[0]);
        assert!(c.is_dense[1..].iter().all(|&d| !d));
        assert_eq!((c.n_experts, c.n_used, c.n_shared), (512, 16, 1));
        assert!(c.n_experts <= 512);
        assert_eq!(c.latent_dim, 512);
        assert_eq!(c.kv_width(0), 4 * 576 + 128);
        assert_eq!(c.kv_width(12), 576);
        assert_eq!(c.ratios[0], 1);
        assert_eq!(c.ratios[12], 0);
        let ec = c.engram.as_ref().expect("engram cfg");
        assert_eq!(ec.layers, vec![2, 14]);
        assert_eq!(ec.n_cols(), 4);
        assert_eq!(ec.head_dim, 128);
        assert!((c.swiglu_clamp - 7.0).abs() < 1e-6);

        // Scratch estimate sanity + monotonicity across batch rows & latent dim.
        let s_m1 = estimate_hy4_scratch_bytes(&c, 1536, 512, 512, 1536, 16384, 1, 4096, true, true);
        let s_m64 = estimate_hy4_scratch_bytes(&c, 1536, 512, 512, 1536, 16384, 64, 4096, true, true);
        let s_nolat = estimate_hy4_scratch_bytes(&c, 1536, 4096, 4096, 1536, 16384, 64, 4096, false, true);
        let s_noi8 = estimate_hy4_scratch_bytes(&c, 1536, 512, 512, 1536, 16384, 64, 4096, true, false);
        assert!(s_m1 > (128u64 << 20), "must include slack + buffers");
        assert!(s_m64 > s_m1);
        assert!(s_m64 > s_noi8, "i8_tiles + i8_up must be accounted for");
        assert!(s_nolat > s_m64, "direct 4096-wide pair_out exceeds latent 512-wide pair_out");
    }

    #[test]
    fn hy4_config_accepts_hyphenated_arch_and_indexer_types_fallback() {
        let path = write_temp_gguf("cfg-alias", build_hy4_meta_gguf("hy-v4-flash", false));
        let g = Gguf::open(&path).unwrap();
        let c = Hy4Config::from_gguf(&g).unwrap();
        let _ = std::fs::remove_dir_all(path.parent().unwrap());

        assert_eq!(c.n_layers, 42);
        assert_eq!(c.n_index_pool_layers(), 12);
        assert_eq!(c.n_swa_layers(), 30);
        assert_eq!(c.n_dense_layers(), 1);
        assert_eq!(c.n_moe_layers(), 41);
    }

    #[test]
    fn hy4_engram_host_policy_and_gather() {
        let gib = 1u64 << 30;
        // 63.5 GiB Engram stays on host on 24 GiB and 30 GiB GPUs.
        assert!(engram_use_host(64 * gib, 24 * gib, None));
        assert!(engram_use_host(16 * gib, 48 * gib, None));
        assert!(!engram_use_host(1024, 24 * gib, None));
        assert!(engram_use_host(1024, 8 * gib, None));
        assert!(engram_use_host(1024, 24 * gib, Some("1")));
        assert!(!engram_use_host(64 * gib, 24 * gib, Some("0")));

        // 4 rows x 2 cols BF16 row-sharded gather + exact sum == unsharded gather.
        let (rows, cols) = (4usize, 2usize);
        let rb = GgmlType::BF16.bytes_for(cols as u64);
        let mut raw = Vec::with_capacity(rows * rb);
        for r in 0..rows {
            raw.extend_from_slice(&half::bf16::from_f32(r as f32 + 0.25).to_le_bytes());
            raw.extend_from_slice(&half::bf16::from_f32(r as f32 + 0.75).to_le_bytes());
        }
        let ids = [0u32, 2, 1, 3, 2];
        let mut out0 = vec![0.0f32; ids.len() * cols];
        let mut out1 = vec![0.0f32; ids.len() * cols];
        let mut full = vec![0.0f32; ids.len() * cols];
        gather_engram_host_rows(GgmlType::BF16, &raw, &ids, cols, rb, 0, 2, &mut out0).unwrap();
        gather_engram_host_rows(GgmlType::BF16, &raw, &ids, cols, rb, 2, 4, &mut out1).unwrap();
        gather_engram_host_rows(GgmlType::BF16, &raw, &ids, cols, rb, 0, 4, &mut full).unwrap();
        let summed: Vec<f32> = out0.iter().zip(&out1).map(|(a, b)| a + b).collect();
        assert_eq!(summed, full);
    }

    #[test]
    fn hy4_config_parses_real_header_spec() {
        let n_layers = 42usize;
        let global_layers = [0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
        let is_global = |i: usize| global_layers.contains(&i);
        let head_counts: Vec<Value> = (0..n_layers).map(|i| Value::U32(if is_global(i) { 32 } else { 64 })).collect();
        let swa_pattern: Vec<Value> = (0..n_layers).map(|i| Value::Bool(!is_global(i))).collect();
        let idx_types: Vec<Value> = (0..n_layers).map(|i| Value::Bool(is_global(i))).collect();
        let clamps: Vec<Value> = vec![Value::F32(10.0); n_layers];
        let ple_layers = vec![Value::U32(1), Value::U32(11), Value::U32(21), Value::U32(31)];
        let ne = ple_layers.len();
        let ngram = 3usize;
        let heads = 8usize;
        let n_cols = (ngram - 1) * heads;
        let mut token_map: Vec<Value> = (0..120_832i32).map(Value::I32).collect();
        token_map[0] = Value::I32(-1); // verify DEAD = -1 entries are preserved, not dropped

        let p = "hy_v4_flash";
        let bytes = Builder::new()
            .kv("general.architecture", Value::String(p.into()))
            .kv(&format!("{p}.block_count"), Value::U32(42))
            .kv(&format!("{p}.context_length"), Value::U32(1_048_576))
            .kv(&format!("{p}.embedding_length"), Value::U32(3072))
            .kv(&format!("{p}.feed_forward_length"), Value::U32(13824))
            .kv(&format!("{p}.leading_dense_block_count"), Value::U32(1))
            .kv(&format!("{p}.vocab_size"), Value::U32(120_832))
            .kv(&format!("{p}.attention.head_count"), Value::Array(head_counts))
            .kv(&format!("{p}.attention.head_count_kv"), Value::U32(1))
            .kv(&format!("{p}.attention.sliding_window"), Value::U32(512))
            .kv(&format!("{p}.attention.sliding_window_pattern"), Value::Array(swa_pattern))
            .kv(&format!("{p}.attention.indexer.head_count"), Value::U32(16))
            .kv(&format!("{p}.attention.indexer.key_length"), Value::U32(128))
            .kv(&format!("{p}.attention.indexer.top_k"), Value::U32(2048))
            .kv(&format!("{p}.attention.indexer.kpool"), Value::U32(4))
            .kv(&format!("{p}.attention.indexer.kpool_select_tail"), Value::Bool(true))
            .kv(&format!("{p}.attention.indexer.types"), Value::Array(idx_types))
            .kv(&format!("{p}.attention.key_length"), Value::U32(576))
            .kv(&format!("{p}.attention.value_length"), Value::U32(512))
            .kv(&format!("{p}.attention.q_lora_rank"), Value::U32(1024))
            .kv(&format!("{p}.attention.kv_lora_rank"), Value::U32(512))
            .kv(&format!("{p}.attention.key_length_mla"), Value::U32(256))
            .kv(&format!("{p}.attention.value_length_mla"), Value::U32(256))
            .kv(&format!("{p}.rope.dimension_count"), Value::U32(64))
            .kv(&format!("{p}.rope.freq_base"), Value::F32(10_000_000.0))
            .kv(&format!("{p}.rope.freq_base_swa"), Value::F32(10_000.0))
            .kv(
                &format!("{p}.rope.dimension_sections"),
                Value::Array(vec![Value::U32(12), Value::U32(10), Value::U32(10), Value::U32(0)]),
            )
            .kv(&format!("{p}.expert_count"), Value::U32(512))
            .kv(&format!("{p}.expert_used_count"), Value::U32(16))
            .kv(&format!("{p}.expert_shared_count"), Value::U32(1))
            .kv(&format!("{p}.expert_feed_forward_length"), Value::U32(1536))
            .kv(&format!("{p}.expert_latent_length"), Value::U32(1536))
            .kv(&format!("{p}.expert_gating_func"), Value::U32(2))
            .kv(&format!("{p}.expert_weights_scale"), Value::F32(3.998))
            .kv(&format!("{p}.expert_weights_norm"), Value::Bool(true))
            .kv(&format!("{p}.swiglu_clamp_exp"), Value::Array(clamps))
            .kv(&format!("{p}.hyper_connection.count"), Value::U32(4))
            .kv(&format!("{p}.hyper_connection.epsilon"), Value::F32(1e-6))
            .kv(&format!("{p}.hyper_connection.magnitude"), Value::F32(2.0))
            .kv(&format!("{p}.ple.layers"), Value::Array(ple_layers))
            .kv(&format!("{p}.ple.ngram_size"), Value::U32(ngram as u32))
            .kv(&format!("{p}.ple.heads_per_ngram"), Value::U32(heads as u32))
            .kv(&format!("{p}.ple.file"), Value::String("Hy4.1-flash-Engram-BF16.gguf".into()))
            .kv(
                &format!("{p}.ple.layer_multipliers"),
                Value::Array((0..ne * ngram).map(|i| Value::U64(1000003 + i as u64)).collect()),
            )
            .kv(
                &format!("{p}.ple.head_offsets"),
                Value::Array((0..ne * n_cols).map(|i| Value::U64(i as u64 * 16)).collect()),
            )
            .kv(&format!("{p}.ple.head_vocab_sizes"), Value::Array(vec![Value::U64(17); ne * n_cols]))
            .kv(&format!("{p}.embedding_length_per_layer_input"), Value::U32(96))
            .kv(&format!("{p}.engram.pad_token_id"), Value::U32(120_002))
            .kv(&format!("{p}.engram.token_map"), Value::Array(token_map))
            .build();

        let path = write_temp_gguf("cfg-real-header", bytes);
        let g = Gguf::open(&path).unwrap();
        let c = Hy4Config::from_gguf(&g).unwrap();
        let _ = std::fs::remove_dir_all(path.parent().unwrap());

        assert_eq!(c.n_layers, 42);
        assert_eq!(c.max_context, 1_048_576);
        assert_eq!(c.hidden, 3072);
        assert_eq!(c.vocab, 120_832);
        assert_eq!(c.n_head, 64);
        assert_eq!(c.n_head_kv, 1);
        for il in 0..42 {
            assert_eq!(c.n_head_at(il), if is_global(il) { 32 } else { 64 });
            assert_eq!(c.swa_pattern[il], !is_global(il));
            assert_eq!(c.ratios[il], if is_global(il) { 4 } else { 0 });
            assert_eq!(c.is_dense[il], il == 0);
            assert!((c.swiglu_clamp_at(il) - 10.0).abs() < 1e-6);
        }
        assert_eq!(c.n_index_pool_layers(), 12);
        assert_eq!(c.n_swa_layers(), 30);
        assert_eq!(c.n_dense_layers(), 1);
        assert_eq!(c.n_moe_layers(), 41);
        assert_eq!(c.n_ff_dense[0], 13824);
        assert_eq!((c.head_dim, c.value_dim, c.q_lora, c.kv_lora), (576, 512, 1024, 512));
        assert_eq!((c.key_dim_mla, c.value_dim_mla), (256, 256));
        assert_eq!(c.rope_dim, 64);
        assert_eq!(c.rope_sections, vec![12, 10, 10, 0]);
        assert!((c.base - 10_000_000.0).abs() < 1.0);
        assert!((c.swa_base - 10_000.0).abs() < 1.0);
        assert_eq!((c.idx_heads, c.idx_dim, c.idx_top_k, c.idx_kpool), (16, 128, 2048, 4));
        assert!(c.idx_kpool_select_tail);
        assert_eq!((c.n_experts, c.n_used, c.n_shared, c.latent_dim), (512, 16, 1, 1536));
        assert_eq!(c.gating_func, 2);
        assert!(c.norm_weights);
        assert!((c.weights_scale - 3.998).abs() < 1e-3);
        assert_eq!(c.hc, 4);
        assert!((c.hc_eps - 1e-6).abs() < 1e-9);
        assert!((c.hc_magnitude - 2.0).abs() < 1e-6);
        let ec = c.engram.as_ref().expect("engram cfg");
        assert_eq!(ec.layers, vec![1, 11, 21, 31]);
        assert_eq!((ec.ngram, ec.heads, ec.head_dim, ec.n_cols()), (3, 8, 96, 16));
        assert_eq!(ec.file.as_deref(), Some("Hy4.1-flash-Engram-BF16.gguf"));
        assert_eq!(ec.pad_id, 120_002);
        assert_eq!(ec.token_map.len(), 120_832);
        assert_eq!(ec.token_map[0], -1);
        assert_eq!(ec.token_map[1], 1);
        assert!(W4MarlinKernels::supports_i8_moe(GgmlType::Q1_0, 1536));
    }

    #[test]
    fn hy4_engram_hash_matches_reference() {
        let ec = EngramCfg {
            layers: vec![2, 14],
            ngram: 3,
            heads: 2,
            head_dim: 8,
            mult: vec![23703573157769, 20109073645365, 8052911324071, 9150201938251, 3317310761111, 7719377301733],
            offsets: vec![0, 13, 30, 49, 72, 101, 132, 169],
            primes: vec![13, 17, 19, 23, 29, 31, 37, 41],
            pad_id: 2,
            token_map: (0..24).collect(),
            file: None,
        };
        let rows = ec.rows(0, &[5, 7, 9, 30], 2);
        let m2 = 9u64.wrapping_mul(ec.mult[0]) ^ 7u64.wrapping_mul(ec.mult[1]);
        let m3 = m2 ^ 5u64.wrapping_mul(ec.mult[2]);
        assert_eq!(
            rows,
            vec![(m2 % 13) as usize, (m2 % 17 + 13) as usize, (m3 % 19 + 30) as usize, (m3 % 23 + 49) as usize]
        );
        // Dead history slot at p-1 must NOT latch p-2 to pad (PR #32517 engram_hash semantics).
        let mut ec_dead = ec;
        ec_dead.token_map[7] = DEAD;
        let rows_d = ec_dead.rows(0, &[5, 7, 9], 2);
        let md2 = 9u64.wrapping_mul(ec_dead.mult[0]) ^ 2u64.wrapping_mul(ec_dead.mult[1]);
        let md3 = md2 ^ 5u64.wrapping_mul(ec_dead.mult[2]);
        assert_eq!(
            rows_d,
            vec![(md2 % 13) as usize, (md2 % 17 + 13) as usize, (md3 % 19 + 30) as usize, (md3 % 23 + 49) as usize]
        );
        assert!(!ec_dead.is_valid(7));
        assert!(ec_dead.is_valid(9));
    }

    #[test]
    fn hy4_hc_identity_and_mla_rope_match_reference() {
        let raw = [0.0f32, 1.0, -1.0, 2.0, 0.0, -0.5, 0.5, 1.5];
        let base = [0.1f32, -0.2, 0.3, -0.4, 0.0, 0.0, 0.0, 0.0];
        let scale = [0.5f32, 1.0];
        let mut out = [0.0f32; 24];
        hc_eval_identity(&raw, &base, &scale, 1, 1e-6, 2.0, &mut out);
        for i in 0..4 {
            assert!((out[i] - (sigmoid_f32(raw[i] * scale[0] + base[i]) + 1e-6)).abs() < 1e-7);
            assert!((out[4 + i] - (2.0 * sigmoid_f32(raw[4 + i] * scale[1] + base[4 + i]) + 1e-6)).abs() < 1e-7);
            for j in 0..4 {
                assert_eq!(out[8 + j + 4 * i], if i == j { 1.0 } else { 0.0 });
            }
        }

        let mut ro = [0.0f32; 24];
        hc_eval_read(&raw[..4], &base[..4], &scale[..1], 1, 1e-6, &mut ro);
        for i in 0..4 {
            assert!((ro[i] - (sigmoid_f32(raw[i] * scale[0] + base[i]) + 1e-6)).abs() < 1e-7);
        }
        assert!(ro[4..].iter().all(|&v| v == 0.0));

        let freqs = rope_freqs(64, 10_000.0, None);
        let pos = [0usize, 1, 17];
        let got = mla_rope_rows_from_freqs(&freqs, &pos);
        let want = crate::mla::rope_rows(&pos, 64, 10_000.0);
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }
    }
}
