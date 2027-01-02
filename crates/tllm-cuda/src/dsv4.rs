//! DeepSeek-V4.1-Flash (`deepseek41`) server backend.
//!
//! Server rules: quantized MoE experts reuse [`UnifiedMoeLayer`] (`Resident` single-copy `TLLM-INT8` when all layers
//! fit in VRAM with headroom, zero-overhead `launch_m1` at `M=1` and `launch_grouped` at `M>=2`; `Tiered` VRAM slot pool
//! with pinned host RAM / `NvmePlane`-ready fallback, LocalMaxxer decay/hysteresis, Strata lookahead protection, and wave
//! splitting when a layer doesn't fit in VRAM). Unsupported formats or missing `I8MoeKernels` fall back to raw
//! `Experts` in VRAM. Models that do not fit one GPU
//! are split with **expert parallelism** over a [`TpGroup`] (the machinery MiMo-V2 / NemoChonk use): every rank holds
//! the (small) dense part replicated (attention, hyper-connection mixers, router, shared expert, embeddings, LM head,
//! KV caches) and a contiguous slice of every layer's routed experts; the Engram table is row-sharded. A rank computes
//! only its experts' share of each MoE layer (routing weights of foreign experts are zeroed by the router kernel) and
//! one `all_reduce_sum` per MoE layer / Engram layer joins the partial results. With one GPU every collective is a
//! no-op.
//!
//! Semantics follow the CPU reference `tllm-wgpu/src/cpu/deepseek41.rs` (llama.cpp `deepseek41.cpp`): see the module
//! documentation of `tllm-kernels/src/kernels/dsv4_k.rs` for the kernel-level description.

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

/// Engram (n-gram hash table) metadata.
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
}

const DEAD: i64 = -1;

impl EngramCfg {
    pub fn n_cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }
    fn index_of(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|&l| l == layer)
    }
    fn cid(&self, t: u32) -> i64 {
        self.token_map.get(t as usize).copied().unwrap_or(DEAD)
    }
    /// Table rows `[n_cols]` of the token at `p` of history `h` for Engram module `e` (llama.cpp `engram_hash`).
    pub fn rows(&self, e: usize, h: &[u32], p: usize) -> Vec<usize> {
        let n_cols = self.n_cols();
        let mult = &self.mult[e * self.ngram..];
        let primes = &self.primes[e * n_cols..];
        let offs = &self.offsets[e * n_cols..];
        let pad = self.token_map[self.pad_id] as u64;
        let mut toks = vec![0u64; self.ngram];
        let mut c = self.cid(h[p]);
        let mut blocked = c == DEAD;
        toks[0] = if blocked { pad } else { c as u64 };
        for s in 1..self.ngram {
            c = if p < s { DEAD } else { self.cid(h[p - s]) };
            blocked = blocked || c == DEAD;
            toks[s] = if blocked { pad } else { c as u64 };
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

#[derive(Debug, Clone)]
pub struct DsConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub vocab: usize,
    pub max_context: usize,
    pub eps: f32,
    pub hc: usize,
    pub sinkhorn: usize,
    pub hc_eps: f32,
    pub n_head: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub window: usize,
    pub ratios: Vec<usize>,
    pub kv_src: Vec<i32>,
    pub topk_src: Vec<i32>,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub base: f64,
    pub comp_base: f64,
    pub yarn_factor: f64,
    pub orig_ctx: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub cand: Option<(usize, usize)>,
    pub cand_src: usize,
    pub n_experts: usize,
    pub n_used: usize,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub swiglu_clamp: f32,
    pub engram: Option<EngramCfg>,
}

fn arr_u64(g: &Gguf, k: &str) -> Vec<u64> {
    match g.arch_key(k) {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).collect(),
        _ => Vec::new(),
    }
}

impl DsConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        ensure!(g.architecture() == Some("deepseek41"), "not a deepseek41 GGUF");
        let gu = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let gf = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let hidden = gu("embedding_length").context("deepseek41: embedding_length")? as usize;
        let n_layers = gu("block_count").context("deepseek41: block_count")? as usize;
        let n_head = gu("attention.head_count").context("deepseek41: head_count")? as usize;
        let head_dim = gu("attention.key_length").context("deepseek41: key_length")? as usize;
        let v_dim = gu("attention.value_length").unwrap_or(head_dim as u64) as usize;
        ensure!(head_dim == v_dim, "deepseek41: K and V head dims differ");
        let hc = gu("hyper_connection.count").context("deepseek41: hyper_connection.count")? as usize;
        ensure!(hc == 4, "deepseek41: only 4 hyper-connection streams are supported");
        let ratios: Vec<usize> = arr_u64(g, "attention.compress_ratios").into_iter().map(|v| v as usize).collect();
        ensure!(ratios.len() >= n_layers, "deepseek41: compress_ratios shorter than block_count");
        let kv_list: Vec<usize> = arr_u64(g, "attention.kv_source_layers").into_iter().map(|v| v as usize).collect();
        let idx_list: Vec<usize> =
            arr_u64(g, "attention.indexer.source_layers").into_iter().map(|v| v as usize).collect();
        let mut kv_src = vec![-1i32; n_layers];
        let mut topk_src = vec![-1i32; n_layers];
        let (mut last_kv, mut last_idx) = (-1i32, -1i32);
        for il in 0..n_layers {
            let ratio = ratios[il];
            let is_kv = kv_list.contains(&il);
            let is_idx = idx_list.contains(&il);
            ensure!(!((is_kv || is_idx) && ratio == 0), "deepseek41: source layer {il} has compress ratio 0");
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
                (ratio == 1 || ratio == 2)
                    && last_kv >= 0
                    && last_idx >= last_kv
                    && ratios[last_kv as usize] == ratio
                    && ratios[last_idx as usize] == ratio,
                "deepseek41: layer {il}: ratio {ratio} without a matching kv/index source"
            );
            kv_src[il] = last_kv;
            topk_src[il] = last_idx;
        }
        let cand = match gu("attention.indexer.candidate_source_layer") {
            Some(_) => Some((
                gu("attention.indexer.candidate_block_size").context("deepseek41: candidate_block_size")? as usize,
                gu("attention.indexer.candidate_top_k_blocks").context("deepseek41: candidate_top_k_blocks")? as usize,
            )),
            None => None,
        };
        let rope_base = gf("rope.freq_base").unwrap_or(10000.0);
        let first_nonzero = |k: &str| match g.arch_key(k) {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0),
            Some(v) => v.as_u64(),
            None => None,
        };
        let clamp_of = |k: &str| match g.arch_key(k) {
            Some(Value::Array(a)) => Some(a.first().and_then(Value::as_f64).unwrap_or(0.0)),
            Some(v) => v.as_f64(),
            None => None,
        };
        // same key precedence as the desktop config (`swiglu_clamp`, `swiglu_clamp_exp`, `ffn_clamp_threshold`)
        let swiglu_clamp = clamp_of("swiglu_clamp")
            .or_else(|| clamp_of("swiglu_clamp_exp"))
            .or_else(|| gf("ffn_clamp_threshold"))
            .unwrap_or(0.0) as f32;
        let vocab = gu("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .context("deepseek41: vocab_size")? as usize;
        let ple_layers: Vec<usize> = arr_u64(g, "ple.layers").into_iter().map(|v| v as usize).collect();
        let engram = if ple_layers.is_empty() {
            None
        } else {
            let ngram = gu("ple.ngram_size").context("deepseek41: ple.ngram_size")? as usize;
            let heads = gu("ple.heads_per_ngram").context("deepseek41: ple.heads_per_ngram")? as usize;
            let token_map: Vec<i64> = match g.arch_key("engram.token_map") {
                Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_u64().map(|x| x as i64)).collect(),
                _ => Vec::new(),
            };
            let e = EngramCfg {
                layers: ple_layers,
                ngram,
                heads,
                head_dim: gu("embedding_length_per_layer_input")
                    .context("deepseek41: embedding_length_per_layer_input")? as usize,
                mult: arr_u64(g, "ple.layer_multipliers"),
                offsets: arr_u64(g, "ple.head_offsets"),
                primes: arr_u64(g, "ple.head_vocab_sizes"),
                pad_id: gu("engram.pad_token_id").context("deepseek41: engram.pad_token_id")? as usize,
                token_map,
            };
            let ne = e.layers.len();
            ensure!(
                ngram >= 2
                    && e.mult.len() == ne * ngram
                    && e.primes.len() == ne * e.n_cols()
                    && e.offsets.len() == ne * e.n_cols()
                    && e.primes.iter().all(|&p| p >= 2)
                    && e.pad_id < e.token_map.len(),
                "deepseek41: engram metadata is inconsistent"
            );
            ensure!(
                g.has_tensor("per_layer_token_embd.weight"),
                "deepseek41: the Engram table `per_layer_token_embd.weight` is missing (link the Engram GGUF next to the model)"
            );
            Some(e)
        };
        let cfg = Self {
            hidden,
            n_layers,
            vocab,
            max_context: gu("context_length").unwrap_or(8192) as usize,
            eps: gf("attention.layer_norm_rms_epsilon").or_else(|| gf("attention.layer_norm_epsilon")).unwrap_or(1e-5)
                as f32,
            hc,
            sinkhorn: gu("hyper_connection.sinkhorn_iterations").unwrap_or(20) as usize,
            hc_eps: gf("hyper_connection.epsilon").unwrap_or(1e-6) as f32,
            n_head,
            head_dim,
            rope_dim: gu("rope.dimension_count").context("deepseek41: rope.dimension_count")? as usize,
            o_groups: gu("attention.output_group_count").context("deepseek41: output_group_count")? as usize,
            o_lora: gu("attention.output_lora_rank").context("deepseek41: output_lora_rank")? as usize,
            window: gu("attention.sliding_window").context("deepseek41: sliding_window")? as usize,
            ratios,
            kv_src,
            topk_src,
            idx_heads: gu("attention.indexer.head_count").context("deepseek41: indexer.head_count")? as usize,
            idx_dim: gu("attention.indexer.key_length").context("deepseek41: indexer.key_length")? as usize,
            idx_top_k: gu("attention.indexer.top_k").context("deepseek41: indexer.top_k")? as usize,
            base: rope_base,
            comp_base: gf("attention.compress_rope_freq_base").unwrap_or(rope_base),
            yarn_factor: gf("rope.scaling.factor").unwrap_or(1.0),
            orig_ctx: gf("rope.scaling.original_context_length").unwrap_or(4096.0),
            beta_fast: gf("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            beta_slow: gf("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            cand,
            cand_src: gu("attention.indexer.candidate_source_layer").unwrap_or(0) as usize,
            n_experts: gu("expert_count").context("deepseek41: expert_count")? as usize,
            n_used: first_nonzero("expert_used_count").context("deepseek41: expert_used_count")? as usize,
            norm_weights: g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true),
            weights_scale: gf("expert_weights_scale").unwrap_or(0.0) as f32,
            swiglu_clamp,
            engram,
        };
        ensure!(
            cfg.n_head.is_multiple_of(cfg.o_groups) && cfg.rope_dim <= cfg.head_dim && cfg.rope_dim <= cfg.idx_dim,
            "deepseek41: bad head dims"
        );
        ensure!(gu("expert_gating_func").unwrap_or(4) == 4, "deepseek41: only sqrt-softplus gating is supported");
        Ok(cfg)
    }

    fn kv_width(&self, il: usize) -> usize {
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

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

struct DsKernels {
    rms_nw: CudaFunction,
    hc_split: CudaFunction,
    hc_pre: CudaFunction,
    hc_post: CudaFunction,
    embed_expand: CudaFunction,
    engram_apply: CudaFunction,
    rope: CudaFunction,
    cache_store: CudaFunction,
    comp_pool: CudaFunction,
    comp_write: CudaFunction,
    idx_score: CudaFunction,
    topk: CudaFunction,
    attn: CudaFunction,
    group_scatter: CudaFunction,
    route: CudaFunction,
    mask_rows: CudaFunction,
    // shared with Ling: expert GEMVs / grouped GEMM / SwiGLU (negative limit = DeepSeek clamp mode)
    moe_up: CudaFunction,
    moe_down: CudaFunction,
    moe_up_q8: CudaFunction,
    moe_down_q8: CudaFunction,
    moe_sched: CudaFunction,
    moe_combine: CudaFunction,
    moe_gemm: Option<CudaFunction>,
    swiglu: CudaFunction,
}

impl DsKernels {
    fn load(s: &Arc<CudaStream>, cc: ComputeCap) -> Result<Self> {
        let src = match std::env::var("TLLM_DSV4_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_DSV4_PTX {p}"))?,
            Err(_) if cc.major >= 8 => KERNELS_PTX_SM80.to_string(),
            Err(_) => KERNELS_PTX.to_string(),
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load DeepSeek-V4.1 PTX")?;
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
            engram_apply: f("dsv4_engram_apply_f32")?,
            rope: f("dsv4_rope_f32")?,
            cache_store: f("dsv4_cache_store_f32")?,
            comp_pool: f("dsv4_comp_pool_f32")?,
            comp_write: f("dsv4_comp_write_f32")?,
            idx_score: f("dsv4_idx_score_f32")?,
            topk: f("dsv4_topk_f32")?,
            attn: f("dsv4_attn_f32")?,
            group_scatter: f("dsv4_group_scatter_f32")?,
            route: f("dsv4_route_f32")?,
            mask_rows: f("dsv4_mask_rows_f32")?,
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

/// Rows from which the MoE uses the grouped tensor-core GEMM instead of the per-pair GEMVs.
const GROUPED_MIN_ROWS: usize = 12;

// ---------------------------------------------------------------------------------------------
// Weights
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

/// Repack experts `[lo, hi)` of one 3-D GGUF tensor directly into a single-copy `Resident` [`UnifiedI8Matrix`].
/// Peak temporary VRAM is bounded to one raw expert (`tmp`).
#[allow(clippy::too_many_arguments)]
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

/// Repack experts `[lo, hi)` of one 3-D expert tensor expert-by-expert directly into sharded
/// page-locked host `(p0, p1, p2)` planes (`(hi - lo) * b{0,1,2}` bytes, zero duplicate copy) and
/// wrap them in [`UnifiedI8Matrix::from_tiered_pinned_sharded`]. Peak VRAM is bounded to one expert
/// (`tmp` + one `I8tcWeight`).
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
        "{name}: tiered TLLM-INT8 fallback unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})",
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
                "deepseek41: native-bytes H2D + on-GPU repack enabled"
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
            bail!("deepseek41: cuMemcpyHtoDAsync_v2({bytes} B) failed: {res:?}");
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
    ids_pin: PinnedHostD2h,
    wts_pin: PinnedHostD2h,
    /// Double-buffered pinned mirrors so Resident wave (slot 0) and Miss wave (slot 1)
    /// can upload filtered ids/wts back-to-back on `compute` without host sync or races.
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
    /// Wave 6E/11B CPU cold-expert overlap buffers (allocated whenever tiered layers + hybrid enabled).
    cpu_x_pin: PinnedHostD2h,
    cpu_partial_pin: PinnedPlane,
    cpu_ev: Option<CudaEvent>,
    cpu_d2h_done_ev: Option<CudaEvent>,
    cpu_partial_host: Vec<f32>,
    cpu_fallback_eids: Vec<usize>,
    cpu_row_wt_tmp: Vec<(usize, f32)>,
}

impl RouteOverlap {
    fn new(s: &Arc<CudaStream>, max_pairs: usize, n_experts: usize, cpu_x_bytes: usize) -> Result<Self> {
        let ctx = s.context();
        let d2h_stream = ctx.new_stream()?;
        let ev_flags = Some(cu::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let route_done_ev = ctx.new_event(ev_flags).ok();
        let d2h_done_ev = ctx.new_event(ev_flags).ok();
        let pair_bytes = max_pairs.max(1) * 4;
        let has_cpu_buf = cpu_x_bytes > 0;
        let cpu_ev = has_cpu_buf.then(|| ctx.new_event(ev_flags).ok()).flatten();
        let cpu_d2h_done_ev = has_cpu_buf.then(|| ctx.new_event(ev_flags).ok()).flatten();
        let hidden = if has_cpu_buf { cpu_x_bytes / 4 } else { 0 };
        Ok(Self {
            d2h_stream,
            route_done_ev,
            d2h_done_ev,
            ids_pin: PinnedHostD2h::new(ctx, pair_bytes),
            wts_pin: PinnedHostD2h::new(ctx, pair_bytes),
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
        self.route_done_ev.is_some() && self.d2h_done_ev.is_some() && self.ids_pin.is_available()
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

#[allow(clippy::large_enum_variant)]
enum MoeExperts {
    /// Placeholder until expert weights are attached after dense weights and canonical repack.
    Pending,
    /// Single-copy GPU-resident `TLLM-INT8` experts (`launch_m1` at `M=1`, `launch_grouped` at `M>=2`).
    ResidentUnified(UnifiedMoeLayer),
    /// Tiered `TLLM-INT8` experts backed by pinned host RAM + bounded VRAM slot pool.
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
    /// Raw GGUF expert fallback when `I8MoeKernels` / `CanonicalLinear` is absent or format is unsupported.
    ResidentRaw { gate: Experts, up: Experts, down: Experts },
}

/// Upload experts `[lo, hi)` of the GGUF `[n_exp, n_out, n_in]` tensor `name`; a pointer table over ALL experts is
/// built (foreign experts alias the first local one: their routing weights are zero, the data is never used).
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

struct HcDev {
    fn_w: QuantWeight,
    /// `base[24] | scale[3]`
    hcw: CudaSlice<f32>,
}

struct CompDev {
    wkv: QuantWeight,
    wgate: Option<QuantWeight>,
    norm: CudaSlice<f32>,
    idx_k: QuantWeight,
    idx_k_norm: CudaSlice<f32>,
}

struct LayerW {
    attn_norm: CudaSlice<f32>,
    sinks: CudaSlice<f32>,
    wq_a: QuantWeight,
    q_a_norm: CudaSlice<f32>,
    wq_b: QuantWeight,
    wkv: QuantWeight,
    kv_norm: CudaSlice<f32>,
    /// one `[in_g, o_lora]` weight per output group
    wo_a: Vec<QuantWeight>,
    wo_b: QuantWeight,
    hc_attn: HcDev,
    hc_ffn: HcDev,
    comp: Option<CompDev>,
    idx: Option<(QuantWeight, QuantWeight)>,
    engram: Option<(QuantWeight, CudaSlice<f32>)>,
    ffn_norm: CudaSlice<f32>,
    router: QuantWeight,
    bias: CudaSlice<f32>,
    experts: MoeExperts,
    sh_gate: QuantWeight,
    sh_up: QuantWeight,
    sh_down: QuantWeight,
    n_ff: usize,
    n_ff_shared: usize,
}

enum EngramShard {
    Gpu { bytes: CudaSlice<u8>, ty: GgmlType, lo: usize, hi: usize },
    Host { gguf: Arc<Gguf>, tensor_name: String, ty: GgmlType, cols: usize, row_bytes: usize, lo: usize, hi: usize },
}

/// Decide whether an Engram shard should stay in host mmap instead of VRAM.
///
/// `TLLM_DSV4_ENGRAM_HOST=1/0` overrides the automatic heuristic. By default,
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
    ensure!(out.len() == row_ids.len() * cols, "deepseek41: Engram host buffer size mismatch");
    out.fill(0.0);
    if hi <= lo {
        return Ok(());
    }
    for (i, &r) in row_ids.iter().enumerate() {
        let r = r as usize;
        if r >= lo && r < hi {
            let src = raw
                .get(r * row_bytes..(r + 1) * row_bytes)
                .with_context(|| format!("deepseek41: Engram row {r} out of range"))?;
            tllm_core::ops::dequant_gguf_row(ty, src, &mut out[i * cols..(i + 1) * cols])?;
        }
    }
    Ok(())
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

/// Static per-GPU data.
struct DevW {
    s: Arc<CudaStream>,
    lk: DsKernels,
    canon: Option<crate::w4_marlin::CanonicalLinear>,
    i8moe: Option<crate::w4_marlin::I8MoeKernels>,
    token_embd: QuantWeight,
    lm: Option<QuantWeight>,
    output_norm: CudaSlice<f32>,
    layers: Vec<LayerW>,
    /// Precomputed mask: `tiered_layers[il]` is true iff `layers[il].experts` is `MoeExperts::Tiered`.
    tiered_layers: Vec<bool>,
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
    xg: CudaSlice<f32>,
    yg: CudaSlice<f32>,
    oa: CudaSlice<f32>,
    att: CudaSlice<f32>,
    // rope rows
    pcos: CudaSlice<f32>,
    psin: CudaSlice<f32>,
    ycos: CudaSlice<f32>,
    ysin: CudaSlice<f32>,
    b0: [CudaSlice<u32>; 2],
    bcos: [CudaSlice<f32>; 2],
    bsin: [CudaSlice<f32>; 2],
    // engram
    e_ids: CudaSlice<u32>,
    e_keep: CudaSlice<u32>,
    e_kv: CudaSlice<f32>,
    // moe
    logits_r: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    pair_out: CudaSlice<f32>,
    a_xn: CudaSlice<u8>,
    a_mid: CudaSlice<u8>,
    a_qrn: CudaSlice<u8>,
    a_xg: CudaSlice<u8>,
    a_oa: CudaSlice<u8>,
    a_shm: CudaSlice<u8>,
    order: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    ntiles: CudaSlice<u32>,
    i8_tiles: Option<CudaSlice<u32>>,
    i8_up: Option<CudaSlice<f32>>,
    route_ov: RouteOverlap,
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
    /// per device, per layer: `[cap * kv_width]` f32
    kv: Vec<Vec<CudaSlice<f32>>>,
    cap: usize,
    len: usize,
}

pub struct DsLoadOpts {
    pub ordinals: Vec<usize>,
    pub cc: ComputeCap,
    pub max_context: usize,
    pub max_rows: usize,
}

pub struct Dsv4Backend {
    cfg: DsConfig,
    tp: TpGroup,
    devs: Vec<DevW>,
    scs: Vec<Scratch>,
    /// per-GPU all-reduce buffers: MoE output and Engram gather
    ar_ffn: Vec<CudaSlice<f32>>,
    ar_emb: Vec<CudaSlice<f32>>,
    /// Per-GPU, per-layer deduplicated local active expert IDs from the previous step
    /// (populated only for `Tiered` layers; capped to `n_slots`) for Strata-style async H2D prefetch.
    last_active_eids: Vec<Vec<Vec<usize>>>,
    /// Per-GPU, per-layer flag: true when the previous step overflowed `n_slots` (suppresses
    /// speculative `il+1` prefetch to avoid PCIe ping-pong thrashing).
    last_overflow: Vec<Vec<bool>>,
    /// Calibrated PCIe link / dynamic eviction / stochastic admission controller.
    #[allow(dead_code)]
    hybrid: HybridShareController,
    /// Closed-loop `cuEventQuery` CPU/PCIe miss split tuner (`TLLM_MOE_HYBRID != "0"`).
    bus_tuner: BusShareTuner,
    /// Shared per-GPU 2-bank × `top_k.min(16)` non-evicting VRAM scratch arenas.
    scratch_arenas: Vec<TieredScratchArena>,
    seqs: HashMap<SeqId, SeqState>,
    hist: HashMap<SeqId, Vec<u32>>,
    plain_freqs: Vec<f64>,
    yarn_freqs: Vec<f64>,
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

/// Exact byte estimate for [`Dsv4Backend::scratch`] plus `ar_ffn` and `ar_emb` (with alignment slack),
/// so zero-env-var `Resident` ↔ `Tiered` sizing never OOMs right after layer load.
fn estimate_dsv4_scratch_bytes(
    c: &DsConfig,
    max_qa: usize,
    max_n_ff: usize,
    max_n_sh: usize,
    r: usize,
    score_cap: usize,
) -> u64 {
    let n = c.hidden;
    let hc = c.hc;
    let hd = c.head_dim;
    let half = c.rope_dim / 2;
    let in_g = (c.n_head / c.o_groups.max(1)) * hd;
    let nc = c.engram.as_ref().map_or(1, |e| e.n_cols());
    let eng_hd = c.engram.as_ref().map_or(1, |e| e.head_dim);
    let tk = c.n_used;
    let sel_n = c.idx_top_k.max(1);
    let max_tiles = r * tk / 64 + c.n_experts + 1;
    let act = |elems: usize| -> u64 { (elems.div_ceil(32) * 40 + 64) as u64 };
    let f = |elems: usize| -> u64 { (elems.max(1) * 4) as u64 };
    let u = |elems: usize| -> u64 { (elems.max(1) * 4) as u64 };

    let mut total = 0u64;
    total += u(r); // ids_in
    total += f(r * n); // x
    total += f(r * hc * n) * 2; // res[2]
    total += f(r * hc * n); // flat
    total += f(r * 24) * 4; // mixraw, mix_a, mix_f[2]
    total += f(r * n) * 2; // cur, curn
    total += f(r * max_qa) * 2; // qr, qrn
    total += f(r * c.n_head * hd); // q
    total += f(r * hd) * 5; // kv, kvn, ckv, csc, compbuf
    total += f(r * c.idx_dim) * 2; // ik, ikn
    total += f(r * c.idx_heads * c.idx_dim); // iq
    total += f(r * c.idx_heads); // iw
    total += f(r * score_cap); // scores
    total += u(r * sel_n); // sel
    total += u(r); // cnt
    total += f(r * c.n_head * hd); // ap
    total += f(r * in_g); // xg
    total += f(r * c.o_lora); // yg
    total += f(r * c.o_groups * c.o_lora); // oa
    total += f(r * n); // att
    total += f(r * half) * 8; // pcos/psin/ycos/ysin/bcos[2]/bsin[2]
    total += u(r) * 2; // b0[2]
    total += u(r * nc) * 2; // e_ids, e_keep
    total += f(r * (hc + 1) * n); // e_kv
    total += f(r * c.n_experts); // logits_r
    total += u(r * tk) * 3; // ids, wts, order
    total += f(r * tk * max_n_ff); // mid
    total += f(r * tk * n); // pair_out
    total += act(r * n); // a_xn
    total += act(r * tk * max_n_ff); // a_mid
    total += act(r * max_qa); // a_qrn
    total += act(r * in_g); // a_xg
    total += act(r * c.o_groups * c.o_lora); // a_oa
    total += act(r * max_n_sh); // a_shm
    total += u(3 * max_tiles); // tiles
    total += u(1); // ntiles
    total += u((c.n_experts + (r * tk).div_ceil(16) + 1) * 4); // i8_tiles
    total += f(r * tk * max_n_ff); // i8_up
    total += f(r * max_n_sh) * 3; // sh_g, sh_u, sh_m
    total += f(r * n) * 3; // mix_out, head, headn
    total += f(r * c.vocab); // logits
    total += f(r * n); // ar_ffn
    total += f(r * nc * eng_hd); // ar_emb
                                 // CUDA allocation rounding slack across ~60 device slices.
    total += 128u64 << 20;
    total
}

impl Dsv4Backend {
    pub fn load(path: impl AsRef<std::path::Path>, opts: DsLoadOpts) -> Result<Self> {
        let g = Arc::new(Gguf::open(path.as_ref())?);
        let mut cfg = DsConfig::from_gguf(&g)?;
        // Benchmark-only knobs: run the first N layers of a model that does not fit the test GPUs, and cap the Engram
        // rows uploaded per GPU (rows outside the cap read as zeros). Never set in production.
        if let Some(nl) = std::env::var("TLLM_DSV4_LAYERS").ok().and_then(|v| v.parse::<usize>().ok()) {
            cfg.n_layers = cfg.n_layers.min(nl.max(1));
        }
        let engram_cap = std::env::var("TLLM_DSV4_ENGRAM_ROWS_CAP").ok().and_then(|v| v.parse::<usize>().ok());
        let w = opts.ordinals.len();
        ensure!(w >= 1, "deepseek41 needs at least one GPU");
        ensure!(w <= cfg.n_experts, "{} GPUs but only {} experts", w, cfg.n_experts);
        let mut max_context = opts.max_context.min(cfg.max_context).max(256);
        // the two-level candidate-block selection is not ported (same limit as the CPU reference): layers at or after
        // `candidate_source_layer` may see at most `block_size * top_k_blocks` compressed rows
        if let Some((bs, kb)) = cfg.cand {
            let r = (cfg.cand_src..cfg.n_layers).filter_map(|i| Some(cfg.ratios[i]).filter(|&r| r > 0)).min();
            if let Some(r) = r {
                max_context = max_context.min(bs * kb * r);
            }
        }
        let min_ratio = cfg.ratios.iter().copied().filter(|&r| r > 0).min().unwrap_or(1);
        let score_cap = max_context / min_ratio + 2;
        // keep the score matrix (`rows x score_cap` f32) within 256 MiB
        let max_rows = opts.max_rows.clamp(1, ((256usize << 20) / 4 / score_cap).max(1));
        let tp = TpGroup::new(&opts.ordinals)?;
        // Cap prefill chunk rows by GPU VRAM tier so `Self::scratch` stays compact (~0.3-0.7 GiB
        // instead of ~6.8 GiB), freeing 5-6 GiB/GPU for 100% resident MoE on 48 GB GPUs and deeper
        // tiered slot pools + B=32 KV caches on 24 GB GPUs.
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
        let mut devs = Vec::with_capacity(w);
        let mut total_res_unified = 0usize;
        let mut total_tiered = 0usize;
        let mut total_res_raw = 0usize;
        // the Engram table is row-sharded over the ranks as well
        let e_rows_total =
            if cfg.engram.is_some() { g.tensor("per_layer_token_embd.weight")?.dims[1] as usize } else { 0 };
        let per_r = e_rows_total.div_ceil(w).max(1);
        let (ctxs, streams) = (&tp.ctxs, &tp.streams);
        let load_rank = |gi: usize| -> Result<(DevW, usize, usize, usize)> {
            // SAFETY: bind this worker thread to its own GPU context before any CUDA or pinned-RAM calls.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, thread context binding
            let rc = unsafe { cu::cuCtxSetCurrent(ctxs[gi].cu_ctx()) };
            ensure!(rc == cu::CUresult::CUDA_SUCCESS, "deepseek41: cuCtxSetCurrent failed for rank {gi}: {rc:?}");
            let s = streams[gi].clone();
            let lk = DsKernels::load(&s, opts.cc)?;
            let canon = crate::w4_marlin::CanonicalLinear::load(s.context()).unwrap_or_else(|e| {
                tracing::warn!("deepseek41: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
                None
            });
            let i8moe = if crate::w4_marlin::W4MarlinKernels::i8tc_enabled() && cfg.n_experts <= 512 {
                crate::w4_marlin::I8MoeKernels::load(s.context()).unwrap_or_else(|e| {
                    tracing::warn!("deepseek41: I8MoeKernels PTX failed to load ({e}); using legacy MoE kernels");
                    None
                })
            } else {
                None
            };
            let (e_lo, e_hi) = ((gi * per_e).min(cfg.n_experts - 1), ((gi + 1) * per_e).min(cfg.n_experts));
            ensure!(e_lo < e_hi, "GPU {gi} would hold no experts");
            let token_embd = load_w(&g, &s, "token_embd.weight")?;
            let mut lm = if g.has_tensor("output.weight") { Some(load_w(&g, &s, "output.weight")?) } else { None };
            let output_norm = load_vec(&g, &s, "output_norm.weight")?;
            let mut layers = Vec::with_capacity(cfg.n_layers);
            for il in 0..cfg.n_layers {
                let p = format!("blk.{il}");
                let hc_of = |kind: &str| -> Result<HcDev> {
                    let fn_w = load_w(&g, &s, &format!("{p}.hc_{kind}_fn.weight"))?;
                    ensure!(
                        fn_w.n_in == cfg.hc * n && fn_w.n_out == (2 + cfg.hc) * cfg.hc,
                        "deepseek41: bad hc_{kind}_fn shape"
                    );
                    let (_, base) = load_f32_vec(&g, &s, &format!("{p}.hc_{kind}_base.weight"))?;
                    let (_, scale) = load_f32_vec(&g, &s, &format!("{p}.hc_{kind}_scale.weight"))?;
                    ensure!(base.len() == 24 && scale.len() == 3, "deepseek41: bad hc_{kind} base/scale");
                    let all: Vec<f32> = base.iter().chain(scale.iter()).copied().collect();
                    Ok(HcDev { fn_w, hcw: s.clone_htod(&all)? })
                };
                // wo_a: GGUF dims [in_g, o_lora, groups]; group `gi` is the contiguous row range `gi * o_lora ..`
                let wo_a = {
                    let name = format!("{p}.attn_output_a.weight");
                    let t = g.tensor(&name)?;
                    let in_g = t.dims[0] as usize;
                    let groups = t.dims.iter().skip(2).map(|&d| d as usize).product::<usize>().max(1);
                    let o_lora = t.dims[1] as usize;
                    ensure!(groups == cfg.o_groups && o_lora == cfg.o_lora, "{name}: bad grouped output shape");
                    let per = t.ty.bytes_for((in_g * o_lora) as u64);
                    let raw = g.tensor_bytes(t)?;
                    ensure!(raw.len() == per * groups, "{name}: bad byte size");
                    (0..groups)
                        .map(|gi| {
                            QuantWeight::from_raw_slice(
                                t.ty,
                                &raw[gi * per..(gi + 1) * per],
                                in_g,
                                o_lora,
                                &s,
                                IsqMode::None,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?
                };
                let comp = if cfg.kv_src[il] == il as i32 {
                    Some(CompDev {
                        wkv: load_w(&g, &s, &format!("{p}.attn_compressor_kv.weight"))?,
                        wgate: if cfg.ratios[il] > 1 {
                            Some(load_w(&g, &s, &format!("{p}.attn_compressor_gate.weight"))?)
                        } else {
                            None
                        },
                        norm: load_vec(&g, &s, &format!("{p}.attn_compressor_norm.weight"))?,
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
                let engram = if cfg.engram.as_ref().is_some_and(|e| e.index_of(il).is_some()) {
                    let (gate, gh) = load_f32_vec(&g, &s, &format!("{p}.engram_gate.weight"))?;
                    ensure!(gh.len() == cfg.hc * n, "deepseek41: bad engram_gate shape");
                    Some((load_w(&g, &s, &format!("{p}.engram_kv.weight"))?, gate))
                } else {
                    None
                };
                let n_ff = g.tensor(&format!("{p}.ffn_down_exps.weight"))?.dims[0] as usize;
                let sh_gate = load_w(&g, &s, &format!("{p}.ffn_gate_shexp.weight"))?;
                let n_ff_shared = sh_gate.n_out;
                layers.push(LayerW {
                    attn_norm: load_vec(&g, &s, &format!("{p}.attn_norm.weight"))?,
                    sinks: load_vec(&g, &s, &format!("{p}.attn_sinks.weight"))?,
                    wq_a: load_w(&g, &s, &format!("{p}.attn_q_a.weight"))?,
                    q_a_norm: load_vec(&g, &s, &format!("{p}.attn_q_a_norm.weight"))?,
                    wq_b: load_w(&g, &s, &format!("{p}.attn_q_b.weight"))?,
                    wkv: load_w(&g, &s, &format!("{p}.attn_kv.weight"))?,
                    kv_norm: load_vec(&g, &s, &format!("{p}.attn_kv_a_norm.weight"))?,
                    wo_a,
                    wo_b: load_w(&g, &s, &format!("{p}.attn_output_b.weight"))?,
                    hc_attn: hc_of("attn")?,
                    hc_ffn: hc_of("ffn")?,
                    comp,
                    idx,
                    engram,
                    ffn_norm: load_vec(&g, &s, &format!("{p}.ffn_norm.weight"))?,
                    router: load_w(&g, &s, &format!("{p}.ffn_gate_inp.weight"))?,
                    bias: load_vec(&g, &s, &format!("{p}.exp_probs_b.bias"))?,
                    experts: MoeExperts::Pending,
                    sh_gate,
                    sh_up: load_w(&g, &s, &format!("{p}.ffn_up_shexp.weight"))?,
                    sh_down: load_w(&g, &s, &format!("{p}.ffn_down_shexp.weight"))?,
                    n_ff,
                    n_ff_shared,
                });
            }
            let engram = if let Some(ec) = &cfg.engram {
                let tensor_name = "per_layer_token_embd.weight";
                let t = g.tensor(tensor_name)?;
                ensure!(t.dims.len() >= 2, "{tensor_name}: expected at least 2 dims, got {:?}", t.dims);
                let cols = t.dims[0] as usize;
                ensure!(
                    cols == ec.head_dim,
                    "deepseek41: {tensor_name} width {cols} != engram head_dim {}",
                    ec.head_dim
                );
                let rb = t.ty.bytes_for(t.dims[0]);
                let (lo, mut hi) = ((gi * per_r).min(e_rows_total), ((gi + 1) * per_r).min(e_rows_total));
                if let Some(cap) = engram_cap {
                    hi = hi.min(lo + cap);
                }
                let raw = g.tensor_bytes(t)?;
                ensure!(raw.len() >= hi.saturating_mul(rb), "{tensor_name}: byte size {} < {}", raw.len(), hi * rb);
                let shard_bytes = (hi.saturating_sub(lo)).saturating_mul(rb) as u64;
                let free_vram = s.context().mem_get_info().map(|(f, _)| f as u64).unwrap_or(0);
                let override_env = std::env::var("TLLM_DSV4_ENGRAM_HOST").ok();
                if engram_use_host(shard_bytes, free_vram, override_env.as_deref()) {
                    tracing::info!(
                        rank = gi,
                        rows = hi.saturating_sub(lo),
                        lo,
                        hi,
                        shard_mib = format_args!("{:.1}", shard_bytes as f64 / (1u64 << 20) as f64),
                        free_mib = format_args!("{:.1}", free_vram as f64 / (1u64 << 20) as f64),
                        ty = ?t.ty,
                        "deepseek41: keeping Engram shard on host mmap (zero-VRAM gather)"
                    );
                    Some(EngramShard::Host {
                        gguf: Arc::clone(&g),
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
                    for w in &lw.wo_a {
                        account(w);
                    }
                    account(&lw.wo_b);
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
                    account(&lw.sh_gate);
                    account(&lw.sh_up);
                    account(&lw.sh_down);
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
                        for w in &mut lw.wo_a {
                            try_rep(w)?;
                        }
                        try_rep(&mut lw.wo_b)?;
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
                        try_rep(&mut lw.sh_gate)?;
                        try_rep(&mut lw.sh_up)?;
                        try_rep(&mut lw.sh_down)?;
                    }
                    if n_rep > 0 {
                        s.synchronize()?;
                        tracing::info!(
                            rank = gi,
                            repacked = n_rep,
                            ms = format_args!("{:.1}", t0_r.elapsed().as_secs_f64() * 1e3),
                            "deepseek41: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                        );
                    }
                }
            }
            // ---- routed experts: UnifiedMoeLayer::Resident (single copy) when they fit, else Tiered ----
            let n_local = e_hi - e_lo;
            let free = s.context().mem_get_info()?.0 as u64;
            let reserve_override =
                std::env::var("TLLM_DSV4_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).map(|mb| mb << 20);
            let reserve = reserve_override.unwrap_or(2048u64 << 20);
            let tiered_reserve =
                std::env::var("TLLM_DSV4_TIERED_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1536)
                    << 20;
            let tiered_slots_override =
                std::env::var("TLLM_DSV4_TIERED_SLOTS").ok().and_then(|v| v.parse::<usize>().ok());
            let max_n_ff = layers.iter().map(|lw| lw.n_ff).max().unwrap_or(1);
            let max_n_sh = layers.iter().map(|lw| lw.n_ff_shared).max().unwrap_or(1);
            let max_qa = layers.iter().map(|lw| lw.wq_a.n_out).max().unwrap_or(1);
            // Exact upper bound for `Self::scratch` + `ar_ffn` + `ar_emb` allocated right after device load.
            let scratch_est_bytes = estimate_dsv4_scratch_bytes(&cfg, max_qa, max_n_ff, max_n_sh, max_rows, score_cap);
            let effective_reserve = reserve.max(scratch_est_bytes.saturating_add(1536u64 << 20));
            let mut budget = match std::env::var("TLLM_DSV4_EXPERT_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
                Some(mb) => mb << 20,
                None => free.saturating_sub(effective_reserve),
            };
            let mut peak_per_raw = 0usize;
            let mut layer_i8_need = vec![0u64; cfg.n_layers];
            let mut layer_i8_slot_bytes = vec![0u64; cfg.n_layers];
            for il in 0..cfg.n_layers {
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
            let min_tiered_slots = cfg.n_used.clamp(1, n_local) as u64;
            // Default ON when not 100% resident: equal per-layer slots cache Zipfian hot experts
            // in every MoE layer (DSV4.1-Flash IQ1_S 4xA5000: n_slots=83, B=5 11.6 -> 13.0 +12%,
            // B=32 16.1 -> 24.6 +53%).
            let even_slots = std::env::var("TLLM_DSV4_EVEN_SLOTS").map_or(true, |v| v != "0");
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
                let p = format!("blk.{il}");
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                let need_i8 = layer_i8_need[il];
                let experts = if need_i8 > 0 {
                    let can = canon.as_ref().context("missing CanonicalLinear for TLLM-INT8 MoE")?;
                    let tmp = repack_tmp.as_mut().context("missing repack temp buffer for TLLM-INT8 MoE")?;
                    // When not all layers fit resident, keep enough budget for `top_k` slots per remaining
                    // tiered layer when feasible so Resident -> Tiered transitions don't starve slots.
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
                        // Once a layer enters Tiered, reserve all remaining VRAM for the tiered slot
                        // pool so smaller tail layers (e.g. Q1_0) don't steal from the pool budget.
                        budget = 0;
                        let rem_tiered = layer_i8_need[il..].iter().filter(|&&b| b > 0).count();
                        let max_rem_slot = layer_i8_slot_bytes[il..].iter().copied().max().unwrap_or(0);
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
                        let scratch_arena_reserve = (2 * cfg.n_used.min(16)) as u64 * max_rem_slot.max(slot_bytes);
                        let headroom = tiered_reserve
                            .saturating_add(scratch_est_bytes)
                            .saturating_add(ptr_table_bytes)
                            .saturating_add(scratch_arena_reserve)
                            .saturating_add(slot_bytes);
                        let cur_free = s.context().mem_get_info()?.0 as u64;
                        ensure!(
                            cur_free > headroom.saturating_add(slot_bytes),
                            "deepseek41: rank {gi} layer {il} tiered experts need at least {:.1} MiB for 1 VRAM slot \
                             + {:.1} MiB headroom, but only {:.1} MiB VRAM is free",
                            slot_bytes as f64 / (1u64 << 20) as f64,
                            headroom as f64 / (1u64 << 20) as f64,
                            cur_free as f64 / (1u64 << 20) as f64
                        );
                        let pool_budget = cur_free.saturating_sub(headroom);
                        let per_layer_budget = pool_budget / (rem_tiered.max(1) as u64);
                        let n_slots = match tiered_slots_override {
                            Some(ov) => ov.clamp(1, n_local),
                            None => (per_layer_budget / slot_bytes.max(1)).clamp(1, n_local as u64) as usize,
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
                                    top_k = cfg.n_used,
                                    slot_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                                    free_mib = format_args!("{:.1}", cur_free as f64 / (1u64 << 20) as f64),
                                    headroom_mib = format_args!("{:.1}", headroom as f64 / (1u64 << 20) as f64),
                                    "deepseek41: falling back to UnifiedMoeLayer::Tiered \
                                     (pinned host RAM + bounded VRAM slots)"
                                );
                                if n_slots < cfg.n_used {
                                    tracing::warn!(
                                        rank = gi,
                                        n_slots,
                                        top_k = cfg.n_used,
                                        "deepseek41: tiered VRAM slots < top_k; single-token decode will split into waves"
                                    );
                                }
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
                                    "deepseek41: Wave 7F native-bytes PCIe H2D + on-GPU repack enabled"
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
                layers[il].experts = experts;
            }
            drop(repack_tmp);
            if n_res_unified > 0 || n_tiered > 0 {
                tracing::info!(
                    rank = gi,
                    resident_unified = n_res_unified,
                    tiered = n_tiered,
                    raw_fallback = n_res_raw,
                    ms = format_args!("{:.1}", t0_exp.elapsed().as_secs_f64() * 1e3),
                    "deepseek41: UnifiedMoeLayer expert setup complete"
                );
            }
            let tiered_layers: Vec<bool> =
                layers.iter().map(|l| matches!(l.experts, MoeExperts::Tiered { .. })).collect();
            Ok((
                DevW { s, lk, canon, i8moe, token_embd, lm, output_norm, layers, tiered_layers, engram, e_lo, e_hi },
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
                    Err(_) => bail!("deepseek41: rank {gi} load thread panicked"),
                })
                .collect()
        });
        for res in rank_results {
            let (dev, ru, ti, rr) = res?;
            total_res_unified += ru;
            total_tiered += ti;
            total_res_raw += rr;
            devs.push(dev);
        }
        let (hybrid, bus_tuner, hybrid_on) = if total_tiered > 0 {
            let link_gbs = probe_link_once(devs[0].s.context(), &devs[0].s);
            let mut slots_sum = 0usize;
            let mut local_sum = 0usize;
            let mut all_pinned = true;
            for d in &devs {
                let n_local_d = d.e_hi - d.e_lo;
                for l in &d.layers {
                    if let MoeExperts::Tiered { layer, .. } = &l.experts {
                        let um = layer.borrow();
                        all_pinned &= !um.is_nvme();
                        slots_sum += um.tracker.n_slots();
                        local_sum += n_local_d;
                    }
                }
            }
            let avg_residency = if local_sum > 0 { slots_sum as f64 / local_sum as f64 } else { 1.0 };
            let all_tiered_pinned = all_pinned && moe_hybrid_for_residency(avg_residency);
            let gpu_only = !all_tiered_pinned;
            let (fr_mg, decay) = dynamic_eviction_params(0.0, link_gbs);
            tracing::info!(
                link_gbs = format_args!("{link_gbs:.2}"),
                residency = format_args!("{:.2}", avg_residency),
                dyn_margin = fr_mg,
                dyn_decay = decay,
                hybrid_enabled = all_tiered_pinned,
                cpu_threads = if gpu_only { 0 } else { moe_cpu_threads() },
                "deepseek41: probed PCIe H2D link for tiered MoE BusShareTuner"
            );
            (
                HybridShareController::new(link_gbs, 1.0, gpu_only),
                BusShareTuner::new(all_tiered_pinned),
                all_tiered_pinned,
            )
        } else {
            (HybridShareController::default(), BusShareTuner::new(false), false)
        };
        let mut scs = Vec::with_capacity(w);
        let mut ar_ffn = Vec::with_capacity(w);
        let mut ar_emb = Vec::with_capacity(w);
        for d in &devs {
            let s = &d.s;
            scs.push(Self::scratch(s, &cfg, &d.layers, max_rows, score_cap, hybrid_on)?);
            ar_ffn.push(alloc_f(s, max_rows * n)?);
            ar_emb.push(alloc_f(s, max_rows * cfg.engram.as_ref().map_or(1, |e| e.n_cols() * e.head_dim))?);
        }
        for d in &devs {
            d.s.synchronize()?;
        }
        let scratch_cap = cfg.n_used.min(16);
        let scratch_arenas: Vec<TieredScratchArena> =
            devs.iter().map(|d| TieredScratchArena::new(d.s.context(), scratch_cap)).collect();
        tracing::info!(
            "deepseek41: loaded on {w} GPU(s) in {:.1}s ({} layers, {} experts, EP slices of {per_e}; \
             MoE: {total_res_unified} resident-unified, {total_tiered} tiered, {total_res_raw} raw-fallback)",
            t0.elapsed().as_secs_f32(),
            cfg.n_layers,
            cfg.n_experts
        );
        let plain_freqs = rope_freqs(cfg.rope_dim, cfg.base, None);
        let yarn_freqs = rope_freqs(
            cfg.rope_dim,
            cfg.comp_base,
            Some((cfg.yarn_factor, cfg.orig_ctx, cfg.beta_fast, cfg.beta_slow)),
        );
        let last_active_eids = vec![vec![Vec::new(); cfg.n_layers]; w];
        let last_overflow = vec![vec![false; cfg.n_layers]; w];
        Ok(Self {
            cfg,
            tp,
            devs,
            scs,
            ar_ffn,
            ar_emb,
            last_active_eids,
            last_overflow,
            hybrid,
            bus_tuner,
            scratch_arenas,
            seqs: HashMap::new(),
            hist: HashMap::new(),
            plain_freqs,
            yarn_freqs,
            max_rows,
            max_context,
            score_cap,
            prof: std::env::var_os("TLLM_DSV4_PROF").is_some(),
        })
    }

    fn scratch(
        s: &Arc<CudaStream>,
        c: &DsConfig,
        layers: &[LayerW],
        r: usize,
        score_cap: usize,
        hybrid_on: bool,
    ) -> Result<Scratch> {
        let n = c.hidden;
        let hc = c.hc;
        let hd = c.head_dim;
        let l0 = &layers[0];
        let qa = l0.wq_a.n_out;
        let half = c.rope_dim / 2;
        let in_g = c.n_head / c.o_groups * hd;
        let n_ff = layers.iter().map(|l| l.n_ff).max().unwrap_or(1);
        let nsh = layers.iter().map(|l| l.n_ff_shared).max().unwrap_or(1);
        let nc = c.engram.as_ref().map_or(1, |e| e.n_cols());
        let tk = c.n_used;
        let sel_n = c.idx_top_k.max(1);
        let act = |elems: usize| alloc_b(s, elems.div_ceil(32) * 40 + 64);
        let f = |n: usize| alloc_f(s, n);
        let u = |n: usize| alloc_u(s, n);
        let max_tiles = r * tk / 64 + c.n_experts + 1;
        let has_i8_moe =
            layers.iter().any(|l| matches!(l.experts, MoeExperts::ResidentUnified(_) | MoeExperts::Tiered { .. }));
        let i8_tiles = if has_i8_moe { Some(u((c.n_experts + (r * tk).div_ceil(16) + 1) * 4)?) } else { None };
        let i8_up = if has_i8_moe { Some(f(r * tk * n_ff)?) } else { None };
        let has_tiered = layers.iter().any(|l| matches!(l.experts, MoeExperts::Tiered { .. }));
        let cpu_x_bytes = if has_tiered && hybrid_on { r * n * 4 } else { 0 };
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
            qr: f(r * qa)?,
            qrn: f(r * qa)?,
            q: f(r * c.n_head * hd)?,
            kv: f(r * hd)?,
            kvn: f(r * hd)?,
            ckv: f(r * hd)?,
            csc: f(r * hd)?,
            compbuf: f(r * hd)?,
            ik: f(r * c.idx_dim)?,
            ikn: f(r * c.idx_dim)?,
            iq: f(r * c.idx_heads * c.idx_dim)?,
            iw: f(r * c.idx_heads)?,
            scores: f(r * score_cap)?,
            sel: u(r * sel_n)?,
            cnt: u(r)?,
            ap: f(r * c.n_head * hd)?,
            xg: f(r * in_g)?,
            yg: f(r * c.o_lora)?,
            oa: f(r * c.o_groups * c.o_lora)?,
            att: f(r * n)?,
            pcos: f(r * half)?,
            psin: f(r * half)?,
            ycos: f(r * half)?,
            ysin: f(r * half)?,
            b0: [u(r)?, u(r)?],
            bcos: [f(r * half)?, f(r * half)?],
            bsin: [f(r * half)?, f(r * half)?],
            e_ids: u(r * nc)?,
            e_keep: u(r * nc)?,
            e_kv: f(r * (hc + 1) * n)?,
            logits_r: f(r * c.n_experts)?,
            ids: u(r * tk)?,
            wts: f(r * tk)?,
            mid: f(r * tk * n_ff)?,
            pair_out: f(r * tk * n)?,
            a_xn: act(r * n)?,
            a_mid: act(r * tk * n_ff)?,
            a_qrn: act(r * qa)?,
            a_xg: act(r * in_g)?,
            a_oa: act(r * c.o_groups * c.o_lora)?,
            a_shm: act(r * nsh)?,
            order: u(r * tk)?,
            tiles: u(3 * max_tiles)?,
            ntiles: u(1)?,
            i8_tiles,
            i8_up,
            route_ov: RouteOverlap::new(s, r * tk, c.n_experts, cpu_x_bytes)?,
            sh_g: f(r * nsh)?,
            sh_u: f(r * nsh)?,
            sh_m: f(r * nsh)?,
            mix_out: f(r * n)?,
            head: f(r * n)?,
            headn: f(r * n)?,
            logits: f(r * c.vocab)?,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Per-step host data
// ---------------------------------------------------------------------------------------------

struct StepHost {
    rows: usize,
    start: usize,
    /// Per-row sequence positions for multi-sequence decode batches (`len == rows`; empty for single-sequence steps).
    starts: Vec<usize>,
    tokens: Vec<u32>,
    /// rope rows at the token positions (plain / YaRN)
    pcos: Vec<f32>,
    psin: Vec<f32>,
    ycos: Vec<f32>,
    ysin: Vec<f32>,
    /// first positions of the compression blocks completed in this step, for ratio 2 (`[0]`) and ratio 1 (`[1]`)
    b0: [Vec<u32>; 2],
    /// Owning batch row index for each entry in `b0[slot]` (populated for multi-sequence decode batches).
    b_row: [Vec<usize>; 2],
    bcos: [Vec<f32>; 2],
    bsin: [Vec<f32>; 2],
    /// Engram table rows `[module][row * n_cols + col]`
    eng_rows: Vec<Vec<u32>>,
}

/// Compression blocks (by first position) completed by the tokens `start .. start + rows`.
fn completed_blocks(ratio: usize, start: usize, rows: usize) -> Vec<u32> {
    (start..start + rows).filter(|p| p % ratio == ratio - 1).map(|p| (p + 1 - ratio) as u32).collect()
}

impl Dsv4Backend {
    fn host_step(&mut self, seq: SeqId, tokens: &[u32], start: usize) -> Result<StepHost> {
        let c = &self.cfg;
        let rows = tokens.len();
        let pos: Vec<usize> = (start..start + rows).collect();
        let (pcos, psin) = cs_rows(&self.plain_freqs, &pos);
        let (ycos, ysin) = cs_rows(&self.yarn_freqs, &pos);
        let mut b0: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut bcos: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut bsin: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for (slot, ratio) in [(0usize, 2usize), (1, 1)] {
            if c.ratios.contains(&ratio) {
                b0[slot] = completed_blocks(ratio, start, rows);
                let p: Vec<usize> = b0[slot].iter().map(|&b| b as usize).collect();
                (bcos[slot], bsin[slot]) = cs_rows(&self.yarn_freqs, &p);
            }
        }
        let mut eng_rows = Vec::new();
        if let Some(ec) = &c.engram {
            let h = self.hist.entry(seq).or_default();
            h.truncate(start);
            h.resize(start, 0);
            h.extend_from_slice(tokens);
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
            starts: Vec::new(),
            tokens: tokens.to_vec(),
            pcos,
            psin,
            ycos,
            ysin,
            b0,
            b_row: [Vec::new(), Vec::new()],
            bcos,
            bsin,
            eng_rows,
        })
    }

    fn host_decode_batch(&mut self, items: &[ForwardItem]) -> Result<StepHost> {
        let c = &self.cfg;
        let rows = items.len();
        let starts: Vec<usize> = items.iter().map(|it| it.start_pos).collect();
        let tokens: Vec<u32> = items.iter().map(|it| it.tokens[0]).collect();
        let (pcos, psin) = cs_rows(&self.plain_freqs, &starts);
        let (ycos, ysin) = cs_rows(&self.yarn_freqs, &starts);
        let mut b0: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut b_row: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut bcos: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut bsin: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for (slot, ratio) in [(0usize, 2usize), (1, 1)] {
            if c.ratios.contains(&ratio) {
                let mut pos = Vec::new();
                for (r, &p) in starts.iter().enumerate() {
                    if p % ratio == ratio - 1 {
                        let start_blk = p + 1 - ratio;
                        b0[slot].push(start_blk as u32);
                        b_row[slot].push(r);
                        pos.push(start_blk);
                    }
                }
                if !pos.is_empty() {
                    (bcos[slot], bsin[slot]) = cs_rows(&self.yarn_freqs, &pos);
                }
            }
        }
        let mut eng_rows = Vec::new();
        if let Some(ec) = &c.engram {
            let n_cols = ec.n_cols();
            eng_rows = vec![Vec::with_capacity(rows * n_cols); ec.layers.len()];
            for it in items {
                let start = it.start_pos;
                let tok = it.tokens[0];
                let h = self.hist.entry(it.seq).or_default();
                h.truncate(start);
                h.resize(start, 0);
                h.push(tok);
                for (e, dst) in eng_rows.iter_mut().enumerate() {
                    for row_id in ec.rows(e, h, start) {
                        ensure!(row_id <= u32::MAX as usize, "Engram row {row_id} exceeds 32 bits");
                        dst.push(row_id as u32);
                    }
                }
            }
        }
        Ok(StepHost { rows, start: 0, starts, tokens, pcos, psin, ycos, ysin, b0, b_row, bcos, bsin, eng_rows })
    }

    fn ensure_seq(&mut self, seq: SeqId, target: usize) -> Result<()> {
        let c = &self.cfg;
        let w = self.devs.len();
        let st = self.seqs.entry(seq).or_insert_with(|| SeqState { kv: vec![Vec::new(); w], cap: 0, len: 0 });
        if st.cap >= target {
            return Ok(());
        }
        let new_cap = (target.next_multiple_of(256)).max(st.cap * 2).min(self.max_context.max(target));
        for (gi, d) in self.devs.iter().enumerate() {
            let mut bufs = Vec::with_capacity(c.n_layers);
            for il in 0..c.n_layers {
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
// Device passes (free functions: one rank at a time)
// ---------------------------------------------------------------------------------------------

struct Ctx<'a> {
    c: &'a DsConfig,
    d: &'a DevW,
    k: &'a Kernels,
    h: &'a StepHost,
    score_cap: usize,
}

impl Ctx<'_> {
    fn s(&self) -> &Arc<CudaStream> {
        &self.d.s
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

    /// `(mix of the stream collapse) -> out [rows][n]`: `mix = None` takes stream 0.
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

    /// Hyper-connection mixes of `res` for the sublayer weights `hc`: `mixraw` scratch, result in `mix`.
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
        let mut lb = self.s().launch_builder(&self.d.lk.hc_split);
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

    /// Engram gather of module `e`: this rank's share of the rows (foreign rows zeroed) into `emb`.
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
                ensure!(*cols == ec.head_dim, "deepseek41: Engram head_dim mismatch ({cols} != {})", ec.head_dim);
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

    fn engram_apply(
        &self,
        sc: &mut Scratch,
        w: &(QuantWeight, CudaSlice<f32>),
        emb: &CudaSlice<f32>,
        cur: usize,
    ) -> Result<()> {
        let rows = self.h.rows;
        w.0.matmul(self.k, &mut sc.e_kv, emb, None, rows as u32)?;
        let (n, eps) = (self.c.hidden as u32, self.c.eps);
        let mut lb = self.s().launch_builder(&self.d.lk.engram_apply);
        lb.arg(&mut sc.res[cur]).arg(&sc.e_kv).arg(&w.1).arg(&n).arg(&eps);
        // SAFETY: `res` holds `rows * 4 * n`, `e_kv` `rows * 5 * n` floats.
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (rows as u32, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    /// Attention sublayer: `cur` (normed) -> `sc.att`.
    fn attention(&self, sc: &mut Scratch, kv: &mut [CudaSlice<f32>], il: usize) -> Result<()> {
        let c = self.c;
        let l = &self.d.layers[il];
        let rows = self.h.rows;
        let (hd, nh, rd) = (c.head_dim, c.n_head, c.rope_dim);
        let nope = hd - rd;
        let ratio = c.ratios[il];
        let yarn = ratio != 0;
        let kvw = c.kv_width(il);
        let eps = c.eps;
        // queries
        let ok_cur = self.pre(&mut sc.a_xn, &sc.curn, c.hidden, rows)?;
        self.mm(&l.wq_a, &mut sc.qr, &sc.curn, &sc.a_xn, ok_cur, rows)?;
        let qa = l.wq_a.n_out as u32;
        self.k.rms_norm(&mut sc.qrn, &sc.qr, &l.q_a_norm, eps, rows as u32, qa)?;
        let ok_qrn = self.pre(&mut sc.a_qrn, &sc.qrn, l.wq_a.n_out, rows)?;
        self.mm(&l.wq_b, &mut sc.q, &sc.qrn, &sc.a_qrn, ok_qrn, rows)?;
        {
            let (cs, sn) = if yarn { (&sc.ycos, &sc.ysin) } else { (&sc.pcos, &sc.psin) };
            self.rope(&mut sc.q, cs, sn, hd, nope, nh, rows)?;
        }
        // raw kv (K = V), stored RoPE'd
        self.mm(&l.wkv, &mut sc.kv, &sc.curn, &sc.a_xn, ok_cur, rows)?;
        self.k.rms_norm(&mut sc.kvn, &sc.kv, &l.kv_norm, eps, rows as u32, hd as u32)?;
        {
            let (cs, sn) = if yarn { (&sc.ycos, &sc.ysin) } else { (&sc.pcos, &sc.psin) };
            self.rope(&mut sc.kvn, cs, sn, hd, nope, 1, rows)?;
        }
        self.cache_store(&mut kv[il], Some(&sc.kvn), kvw, 0, hd, rows)?;
        // compressor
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
            let slot = if ratio == 2 { 0 } else { 1 };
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
        // indexer top-k of this layer's source group
        if let Some((q_b, proj)) = &l.idx {
            let src = c.kv_src[il] as usize;
            if let Some((bs, kb)) = c.cand.filter(|_| il >= c.cand_src) {
                let n_vis = (self.h.start + rows).checked_div(ratio).unwrap_or(0);
                ensure!(n_vis <= bs * kb, "deepseek41: context exceeds the candidate-block limit ({} rows)", bs * kb);
            }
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
        // attention
        {
            let src = if ratio != 0 { c.kv_src[il] as usize } else { il };
            let (hd32, nh32, hpg, rows32) = (hd as u32, nh as u32, (nh / c.o_groups) as u32, rows as u32);
            let (kvo, kvs, ocmp, ratio32) = (kvw as u32, c.kv_width(src) as u32, c.off_comp() as u32, ratio as u32);
            let (window, start, sel_stride, rdim) =
                (c.window as u32, self.h.start as u32, c.idx_top_k as u32, rd as u32);
            let scale = 1.0 / (hd as f32).sqrt();
            let (cs, sn) = if yarn { (&sc.ycos, &sc.ysin) } else { (&sc.pcos, &sc.psin) };
            let mut lb = self.s().launch_builder(&self.d.lk.attn);
            lb.arg(&mut sc.ap).arg(&sc.q).arg(&kv[il]).arg(&kv[src]).arg(&sc.sel).arg(&sc.cnt).arg(&l.sinks);
            lb.arg(cs).arg(sn).arg(&hd32).arg(&nh32).arg(&hpg).arg(&rows32).arg(&kvo).arg(&kvs).arg(&ocmp);
            lb.arg(&ratio32).arg(&window).arg(&start).arg(&sel_stride).arg(&rdim).arg(&scale);
            let smem = ((hd + c.window + c.idx_top_k + 32) * 4) as u32;
            ensure!(smem <= 32768, "deepseek41: attention scratch {smem} B exceeds the kernel's shared memory");
            // SAFETY: grid (heads, rows); `ap` holds `rows * nh * hd` floats in group-major layout.
            unsafe {
                lb.launch(LaunchConfig { grid_dim: (nh32, rows32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
            }?;
        }
        // grouped low-rank output projection
        let g = c.o_groups;
        let in_g = nh / g * hd;
        for gi in 0..g {
            self.s().memcpy_dtod(
                &sc.ap.slice(gi * rows * in_g..(gi + 1) * rows * in_g),
                &mut sc.xg.slice_mut(0..rows * in_g),
            )?;
            let ok_xg = self.pre(&mut sc.a_xg, &sc.xg, in_g, rows)?;
            self.mm(&l.wo_a[gi], &mut sc.yg, &sc.xg, &sc.a_xg, ok_xg, rows)?;
            let (gi32, g32, ol) = (gi as u32, g as u32, c.o_lora as u32);
            let mut lb = self.s().launch_builder(&self.d.lk.group_scatter);
            lb.arg(&mut sc.oa).arg(&sc.yg).arg(&gi32).arg(&g32).arg(&ol);
            // SAFETY: `oa` holds `rows * g * o_lora`, `yg` `rows * o_lora`.
            unsafe { lb.launch(cfg1((ol.div_ceil(256), rows as u32), 256)) }?;
        }
        let ok_oa = self.pre(&mut sc.a_oa, &sc.oa, g * c.o_lora, rows)?;
        self.mm(&l.wo_b, &mut sc.att, &sc.oa, &sc.a_oa, ok_oa, rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn cache_store_row(
        &self,
        cache: &mut CudaSlice<f32>,
        a: Option<&CudaSlice<f32>>,
        a_off: usize,
        kvw: usize,
        off: usize,
        width: usize,
        start: usize,
    ) -> Result<()> {
        let (kvw, off, width, start) = (kvw as u32, off as u32, width as u32, start as u32);
        let _ga;
        let a_ptr: u64 = match a {
            Some(a) => {
                let (p, g) = a.device_ptr(self.s());
                _ga = Some(g);
                p + (a_off * std::mem::size_of::<f32>()) as u64
            }
            None => {
                _ga = None;
                0
            }
        };
        let mut lb = self.s().launch_builder(&self.d.lk.cache_store);
        lb.arg(cache).arg(&a_ptr).arg(&kvw).arg(&off).arg(&width).arg(&start);
        // SAFETY: `cache` holds `>= start + 1` rows of `kvw` floats; `a` holds `>= a_off + width` floats.
        unsafe { lb.launch(cfg1((width.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    /// Batched single-token decode attention across `B` independent sequences: all dense projections
    /// (`wq_a`, `wq_b`, `wkv`, `comp.wkv/wgate/idx_k`, `idx.q_b/proj`, `wo_a`, `wo_b`) and RoPE/RMSNorm run once at
    /// `M = B`; only the small per-sequence KV cache store, compression pool/write, indexer score/top-k, and
    /// MLA attention step loop `r in 0..B`, writing directly into group-major `sc.ap` with zero D2D copies.
    fn attention_decode_batch(
        &self,
        sc: &mut Scratch,
        sts: &mut [(SeqId, SeqState)],
        gi: usize,
        il: usize,
    ) -> Result<()> {
        let c = self.c;
        let l = &self.d.layers[il];
        let rows = self.h.rows;
        let starts = &self.h.starts;
        debug_assert_eq!(starts.len(), rows);
        let (hd, nh, rd) = (c.head_dim, c.n_head, c.rope_dim);
        let nope = hd - rd;
        let ratio = c.ratios[il];
        let yarn = ratio != 0;
        let kvw = c.kv_width(il);
        let eps = c.eps;
        // queries (batched M = B)
        let ok_cur = self.pre(&mut sc.a_xn, &sc.curn, c.hidden, rows)?;
        self.mm(&l.wq_a, &mut sc.qr, &sc.curn, &sc.a_xn, ok_cur, rows)?;
        let qa = l.wq_a.n_out as u32;
        self.k.rms_norm(&mut sc.qrn, &sc.qr, &l.q_a_norm, eps, rows as u32, qa)?;
        let ok_qrn = self.pre(&mut sc.a_qrn, &sc.qrn, l.wq_a.n_out, rows)?;
        self.mm(&l.wq_b, &mut sc.q, &sc.qrn, &sc.a_qrn, ok_qrn, rows)?;
        {
            let (cs, sn) = if yarn { (&sc.ycos, &sc.ysin) } else { (&sc.pcos, &sc.psin) };
            self.rope(&mut sc.q, cs, sn, hd, nope, nh, rows)?;
        }
        // raw kv (K = V), batched projection + norm + RoPE, per-sequence cache store
        self.mm(&l.wkv, &mut sc.kv, &sc.curn, &sc.a_xn, ok_cur, rows)?;
        self.k.rms_norm(&mut sc.kvn, &sc.kv, &l.kv_norm, eps, rows as u32, hd as u32)?;
        {
            let (cs, sn) = if yarn { (&sc.ycos, &sc.ysin) } else { (&sc.pcos, &sc.psin) };
            self.rope(&mut sc.kvn, cs, sn, hd, nope, 1, rows)?;
        }
        for (r, &start_r) in starts.iter().enumerate() {
            self.cache_store_row(&mut sts[r].1.kv[gi][il], Some(&sc.kvn), r * hd, kvw, 0, hd, start_r)?;
        }
        // compressor (batched wkv/wgate/idx_k, per-sequence pool/write only for sequences completing a block)
        if let Some(cw) = &l.comp {
            self.mm(&cw.wkv, &mut sc.ckv, &sc.curn, &sc.a_xn, ok_cur, rows)?;
            for (r, &start_r) in starts.iter().enumerate() {
                self.cache_store_row(&mut sts[r].1.kv[gi][il], Some(&sc.ckv), r * hd, kvw, c.off_ckv(), hd, start_r)?;
            }
            match &cw.wgate {
                Some(wg) => {
                    self.mm(wg, &mut sc.csc, &sc.curn, &sc.a_xn, ok_cur, rows)?;
                    for (r, &start_r) in starts.iter().enumerate() {
                        self.cache_store_row(
                            &mut sts[r].1.kv[gi][il],
                            Some(&sc.csc),
                            r * hd,
                            kvw,
                            c.off_csc(),
                            hd,
                            start_r,
                        )?;
                    }
                }
                None => {
                    for (r, &start_r) in starts.iter().enumerate() {
                        self.cache_store_row(&mut sts[r].1.kv[gi][il], None, 0, kvw, c.off_csc(), hd, start_r)?;
                    }
                }
            }
            let slot = if ratio == 2 { 0 } else { 1 };
            let nb = self.h.b0[slot].len();
            if nb > 0 {
                let (hd32, id32) = (hd as u32, c.idx_dim as u32);
                let (kvw32, okv, osc, ratio32) = (kvw as u32, c.off_ckv() as u32, c.off_csc() as u32, ratio as u32);
                for (ci, &r) in self.h.b_row[slot].iter().enumerate() {
                    let (cb_base, _gcb) = sc.compbuf.device_ptr(self.s());
                    let cb_ptr = cb_base + (ci * hd * std::mem::size_of::<f32>()) as u64;
                    let (b0_base, _gb0) = sc.b0[slot].device_ptr(self.s());
                    let b0_ptr = b0_base + (ci * std::mem::size_of::<u32>()) as u64;
                    let mut lb = self.s().launch_builder(&self.d.lk.comp_pool);
                    lb.arg(&cb_ptr).arg(&sts[r].1.kv[gi][il]).arg(&b0_ptr).arg(&kvw32).arg(&hd32).arg(&okv).arg(&osc);
                    lb.arg(&ratio32).arg(&cw.norm).arg(&eps);
                    // SAFETY: one block for completed block `ci` of row `r`; cache holds the staged block rows.
                    unsafe {
                        lb.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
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
                for (ci, &r) in self.h.b_row[slot].iter().enumerate() {
                    let (cb_base, _gcb) = sc.compbuf.device_ptr(self.s());
                    let cb_ptr = cb_base + (ci * hd * std::mem::size_of::<f32>()) as u64;
                    let (ik_base, _gik) = sc.ikn.device_ptr(self.s());
                    let ik_ptr = ik_base + (ci * c.idx_dim * std::mem::size_of::<f32>()) as u64;
                    let (b0_base, _gb0) = sc.b0[slot].device_ptr(self.s());
                    let b0_ptr = b0_base + (ci * std::mem::size_of::<u32>()) as u64;
                    let mut lb = self.s().launch_builder(&self.d.lk.comp_write);
                    lb.arg(&mut sts[r].1.kv[gi][il])
                        .arg(&cb_ptr)
                        .arg(&ik_ptr)
                        .arg(&b0_ptr)
                        .arg(&kvw32)
                        .arg(&hd32)
                        .arg(&id32);
                    lb.arg(&ocmp).arg(&oik);
                    // SAFETY: block start is a valid row of sequence `r`'s cache; pointers address block `ci`.
                    unsafe {
                        lb.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                    }?;
                }
            }
        }
        // indexer top-k (batched q_b/proj/rope, per-sequence score/topk stored into row `r` of `sc.sel`/`sc.cnt`)
        if let Some((q_b, proj)) = &l.idx {
            let src = c.kv_src[il] as usize;
            if let Some((bs, kb)) = c.cand.filter(|_| il >= c.cand_src) {
                for &start_r in starts {
                    let n_vis = (start_r + 1).checked_div(ratio).unwrap_or(0);
                    ensure!(
                        n_vis <= bs * kb,
                        "deepseek41: context exceeds the candidate-block limit ({} rows)",
                        bs * kb
                    );
                }
            }
            self.mm(q_b, &mut sc.iq, &sc.qrn, &sc.a_qrn, ok_qrn, rows)?;
            self.mm(proj, &mut sc.iw, &sc.curn, &sc.a_xn, ok_cur, rows)?;
            self.rope(&mut sc.iq, &sc.ycos, &sc.ysin, c.idx_dim, c.idx_dim - rd, c.idx_heads, rows)?;
            let wscale = 1.0 / ((c.idx_dim * c.idx_heads) as f32).sqrt();
            let (scs, kvws, oik, ratio32) =
                (self.score_cap as u32, c.kv_width(src) as u32, c.off_ik() as u32, ratio as u32);
            let (ih, idim) = (c.idx_heads as u32, c.idx_dim as u32);
            let (sel_stride, tk) = (c.idx_top_k as u32, c.idx_top_k as u32);
            for (r, &start_r) in starts.iter().enumerate() {
                let max_vis = (start_r + 1).div_ceil(ratio);
                let start = start_r as u32;
                let (sc_base, _gsc) = sc.scores.device_ptr(self.s());
                let sc_ptr = sc_base + (r * self.score_cap * std::mem::size_of::<f32>()) as u64;
                let (iq_base, _giq) = sc.iq.device_ptr(self.s());
                let iq_ptr = iq_base + (r * c.idx_heads * c.idx_dim * std::mem::size_of::<f32>()) as u64;
                let (iw_base, _giw) = sc.iw.device_ptr(self.s());
                let iw_ptr = iw_base + (r * c.idx_heads * std::mem::size_of::<f32>()) as u64;
                {
                    let mut lb = self.s().launch_builder(&self.d.lk.idx_score);
                    lb.arg(&sc_ptr).arg(&iq_ptr).arg(&iw_ptr).arg(&sts[r].1.kv[gi][src]).arg(&scs).arg(&kvws).arg(&oik);
                    lb.arg(&ratio32).arg(&ih).arg(&idim).arg(&start).arg(&wscale);
                    let block = 32 * ih.div_ceil(32);
                    // SAFETY: row `r` scores fit in `score_cap`; `max_vis <= score_cap`.
                    unsafe {
                        lb.launch(LaunchConfig {
                            grid_dim: ((max_vis as u32).div_ceil(8).max(1), 1, 1),
                            block_dim: (block, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }?;
                }
                let (sel_base, _gsel) = sc.sel.device_ptr(self.s());
                let sel_ptr = sel_base + (r * c.idx_top_k * std::mem::size_of::<u32>()) as u64;
                let (cnt_base, _gcnt) = sc.cnt.device_ptr(self.s());
                let cnt_ptr = cnt_base + (r * std::mem::size_of::<u32>()) as u64;
                let mut lb = self.s().launch_builder(&self.d.lk.topk);
                lb.arg(&sel_ptr).arg(&cnt_ptr).arg(&sc_ptr).arg(&scs).arg(&sel_stride).arg(&start);
                lb.arg(&ratio32).arg(&tk);
                // SAFETY: one block for row `r`; `sel` row holds `top_k` indices, `cnt` slot holds 1 count.
                unsafe { lb.launch(cfg1((1, 1), 1024)) }?;
            }
        }
        // per-sequence attention writing directly into group-major `sc.ap[g, r, hh * hd + d]`
        {
            let src = if ratio != 0 { c.kv_src[il] as usize } else { il };
            let (hd32, nh32, hpg, rows32) = (hd as u32, nh as u32, (nh / c.o_groups) as u32, rows as u32);
            let in_g = (nh / c.o_groups) * hd;
            let half = c.rope_dim / 2;
            let (kvo, kvs, ocmp, ratio32) = (kvw as u32, c.kv_width(src) as u32, c.off_comp() as u32, ratio as u32);
            let (window, sel_stride, rdim) = (c.window as u32, c.idx_top_k as u32, rd as u32);
            let scale = 1.0 / (hd as f32).sqrt();
            let smem = ((hd + c.window + c.idx_top_k + 32) * 4) as u32;
            ensure!(smem <= 32768, "deepseek41: attention scratch {smem} B exceeds the kernel's shared memory");
            let (cs_buf, sn_buf) = if yarn { (&sc.ycos, &sc.ysin) } else { (&sc.pcos, &sc.psin) };
            for (r, &start_r) in starts.iter().enumerate() {
                let start = start_r as u32;
                // Offset `out` by `r * in_g` while passing stride `rows = B` and launching `grid_dim.y = 1`
                // (`t = 0`): `dsv4_attn_f32` writes to `((g * B + 0) * hpg + hh) * hd + r * in_g`, i.e. slot `(g, r)`.
                let (ap_base, _gap) = sc.ap.device_ptr(self.s());
                let ap_ptr = ap_base + (r * in_g * std::mem::size_of::<f32>()) as u64;
                let (q_base, _gq) = sc.q.device_ptr(self.s());
                let q_ptr = q_base + (r * nh * hd * std::mem::size_of::<f32>()) as u64;
                let (sel_base, _gsel) = sc.sel.device_ptr(self.s());
                let sel_ptr = sel_base + (r * c.idx_top_k * std::mem::size_of::<u32>()) as u64;
                let (cnt_base, _gcnt) = sc.cnt.device_ptr(self.s());
                let cnt_ptr = cnt_base + (r * std::mem::size_of::<u32>()) as u64;
                let (cs_base, _gcs) = cs_buf.device_ptr(self.s());
                let cs_ptr = cs_base + (r * half * std::mem::size_of::<f32>()) as u64;
                let (sn_base, _gsn) = sn_buf.device_ptr(self.s());
                let sn_ptr = sn_base + (r * half * std::mem::size_of::<f32>()) as u64;
                let mut lb = self.s().launch_builder(&self.d.lk.attn);
                lb.arg(&ap_ptr).arg(&q_ptr).arg(&sts[r].1.kv[gi][il]).arg(&sts[r].1.kv[gi][src]);
                lb.arg(&sel_ptr).arg(&cnt_ptr).arg(&l.sinks).arg(&cs_ptr).arg(&sn_ptr);
                lb.arg(&hd32).arg(&nh32).arg(&hpg).arg(&rows32).arg(&kvo).arg(&kvs).arg(&ocmp);
                lb.arg(&ratio32).arg(&window).arg(&start).arg(&sel_stride).arg(&rdim).arg(&scale);
                // SAFETY: grid (heads, 1) with `t = 0`; writes disjoint slot `(g, r)` within `sc.ap`.
                unsafe {
                    lb.launch(LaunchConfig { grid_dim: (nh32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
                }?;
            }
        }
        // grouped low-rank output projection (batched M = B)
        let g = c.o_groups;
        let in_g = nh / g * hd;
        for go in 0..g {
            self.s().memcpy_dtod(
                &sc.ap.slice(go * rows * in_g..(go + 1) * rows * in_g),
                &mut sc.xg.slice_mut(0..rows * in_g),
            )?;
            let ok_xg = self.pre(&mut sc.a_xg, &sc.xg, in_g, rows)?;
            self.mm(&l.wo_a[go], &mut sc.yg, &sc.xg, &sc.a_xg, ok_xg, rows)?;
            let (gi32, g32, ol) = (go as u32, g as u32, c.o_lora as u32);
            let mut lb = self.s().launch_builder(&self.d.lk.group_scatter);
            lb.arg(&mut sc.oa).arg(&sc.yg).arg(&gi32).arg(&g32).arg(&ol);
            // SAFETY: `oa` holds `rows * g * o_lora`, `yg` `rows * o_lora`.
            unsafe { lb.launch(cfg1((ol.div_ceil(256), rows as u32), 256)) }?;
        }
        let ok_oa = self.pre(&mut sc.a_oa, &sc.oa, g * c.o_lora, rows)?;
        self.mm(&l.wo_b, &mut sc.att, &sc.oa, &sc.a_oa, ok_oa, rows)
    }
}

impl Ctx<'_> {
    /// Pre-quantize `x` (`n` wide) for the `m == 1` dp4a GEMV paths; `false`: not applicable (use the f32 path).
    fn pre(&self, a: &mut CudaSlice<u8>, x: &CudaSlice<f32>, n: usize, rows: usize) -> Result<bool> {
        if rows == 1 && n.is_multiple_of(32) {
            self.k.quantize_act_q8(a, x, (n / 32) as u32)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `y = W x`, with the pre-quantized activation `act` when `ok` (see [`Self::pre`]).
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
        // SAFETY: `ling_swiglu_f32` is strictly elementwise, so aliasing `out` and `gate` is race-free;
        // buffers hold >= `n` floats.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    /// True when the integer-dot decode kernels apply to this layer's raw experts (IQ types, 256-aligned widths).
    fn q8_experts(&self, l: &LayerW, gate: &Experts, up: &Experts, down: &Experts) -> bool {
        self.c.hidden.is_multiple_of(256)
            && l.n_ff.is_multiple_of(256)
            && [gate.ty, up.ty, down.ty]
                .iter()
                .all(|t| matches!(t, GgmlType::IQ2XXS | GgmlType::IQ3XXS | GgmlType::IQ2S | GgmlType::IQ3S))
    }

    /// Execute a single-copy GPU-resident [`UnifiedMoeLayer`]: `M=1` uses zero-sort `launch_m1`,
    /// `M>=2` uses `BM=16` `launch_grouped`.
    #[allow(clippy::too_many_arguments)]
    fn run_unified_resident_moe(
        &self,
        sc: &mut Scratch,
        l: &LayerW,
        um: &UnifiedMoeLayer,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        a_xn_ready: bool,
        out_seeded: bool,
    ) -> Result<()> {
        let c = self.c;
        let i8m = self.d.i8moe.as_ref().context("resident unified MoE requires I8MoeKernels")?;
        let i8_tiles = sc.i8_tiles.as_mut().context("resident unified MoE missing i8_tiles scratch")?;
        let i8_up = sc.i8_up.as_mut().context("resident unified MoE missing i8_up scratch")?;
        let gate = um.gate.as_ref().context("deepseek41 unified MoE missing gate matrix")?;
        let n_pairs = rows * c.n_used;
        if !a_xn_ready {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
        }
        let max_tiles = if rows == 1 {
            0
        } else {
            i8m.sort_pairs(self.s(), &mut sc.order, i8_tiles, &mut sc.ntiles, &sc.ids, c.n_experts, n_pairs)?
        };
        let ep_world = c.n_experts.div_ceil((self.d.e_hi - self.d.e_lo).max(1));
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
            c.n_used,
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
            c.n_used,
            max_tiles,
            false,
            false,
            ep_world,
        )?;
        self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * l.n_ff, limit)?;
        self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * l.n_ff / 32) as u32)?;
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
            c.n_used,
            max_tiles,
            true,
            true,
            ep_world,
        )?;
        Ok(())
    }

    fn run_shared_into(
        &self,
        sc: &mut Scratch,
        l: &LayerW,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        ok_xn: bool,
    ) -> Result<()> {
        let nsh = l.n_ff_shared;
        self.mm(&l.sh_gate, &mut sc.sh_g, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        self.mm(&l.sh_up, &mut sc.sh_u, &sc.curn, &sc.a_xn, ok_xn, rows)?;
        self.swiglu(&mut sc.sh_m, &sc.sh_g, &sc.sh_u, rows * nsh, limit)?;
        let ok2 = self.pre(&mut sc.a_shm, &sc.sh_m, nsh, rows)?;
        self.mm(&l.sh_down, out, &sc.sh_m, &sc.a_shm, ok2, rows)
    }

    /// Launch one GPU MoE wave over `wave_eids` (using pinned upload slot `pin_slot` in `0..2`),
    /// accumulating into `out` (`accum_out = true`). When `fast_unfiltered` is `true` at `rows == 1`,
    /// skips host filtering and launches directly over `&sc.ids` and `&sc.wts`.
    #[allow(clippy::too_many_arguments)]
    fn launch_tiered_wave_subset(
        &self,
        sc: &mut Scratch,
        l: &LayerW,
        um_ref: &UnifiedMoeLayer,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        wave_eids: &[usize],
        pin_slot: usize,
        fast_unfiltered: bool,
        wts_loaded: &mut bool,
    ) -> Result<()> {
        let c = self.c;
        let i8m = self.d.i8moe.as_ref().context("tiered MoE requires I8MoeKernels")?;
        let n_pairs = rows * c.n_used;
        let (e_lo, e_hi) = (self.d.e_lo, self.d.e_hi);
        let i8_tiles = sc.i8_tiles.as_mut().context("tiered MoE missing i8_tiles scratch")?;
        let i8_up = sc.i8_up.as_mut().context("tiered MoE missing i8_up scratch")?;
        let gate = um_ref.gate.as_ref().context("deepseek41 tiered MoE missing gate matrix")?;
        if rows == 1 {
            if fast_unfiltered {
                let ep_world = c.n_experts.div_ceil((e_hi - e_lo).max(1));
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
                    c.n_used,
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
                    c.n_used,
                    0,
                    false,
                    false,
                    ep_world,
                )?;
                self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * l.n_ff, limit)?;
                self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * l.n_ff / 32) as u32)?;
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
                    c.n_used,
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
            self.swiglu_inplace(&mut sc.mid, i8_up, wave_k * l.n_ff, limit)?;
            self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (wave_k * l.n_ff / 32) as u32)?;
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

        // Batched M > 1 (`launch_grouped` with exact BM=16 tile count).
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
        let active_span = (max_pair + 1) * l.n_ff;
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
            c.n_used,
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
            c.n_used,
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
            c.n_used,
            exact_tiles,
            true,
            true,
        )?;
        Ok(())
    }

    /// Phase A of tiered MoE (per rank, NO host sync): launch router, enqueue async D2H of
    /// `ids` + `wts`, quantize `a_xn`, and run shared expert (rank 0) or zero `out` (rank > 0).
    fn launch_tiered_moe_phase_a(
        &self,
        sc: &mut Scratch,
        l: &LayerW,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        rank0: bool,
    ) -> Result<(bool, bool)> {
        let c = self.c;
        let (tk, ne) = (c.n_used as u32, c.n_experts as u32);
        l.router.matmul(self.k, &mut sc.logits_r, &sc.curn, None, rows as u32)?;
        {
            ensure!(c.n_experts * 2 <= 8192, "deepseek41: too many experts for the router kernel");
            let (norm, e_lo, e_hi) = (c.norm_weights as u32, self.d.e_lo as u32, self.d.e_hi as u32);
            let mut lb = self.s().launch_builder(&self.d.lk.route);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(&l.bias).arg(&ne).arg(&tk).arg(&norm);
            lb.arg(&c.weights_scale).arg(&e_lo).arg(&e_hi);
            // SAFETY: one warp per row; ids / wts hold `rows * top_k`.
            unsafe { lb.launch(cfg1((rows as u32, 1), 32)) }?;
        }
        let n_pairs = rows * c.n_used;
        let want_wts_async = sc.route_ov.wts_pin.is_available();
        let overlapped = if sc.route_ov.can_overlap() {
            let route_ev = sc.route_ov.route_done_ev.as_ref().unwrap();
            let d2h_ev = sc.route_ov.d2h_done_ev.as_ref().unwrap();
            route_ev.record(self.s())?;
            sc.route_ov.d2h_stream.wait(route_ev)?;
            sc.route_ov.ids_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.ids, 0, n_pairs, 0)?;
            if want_wts_async {
                sc.route_ov.wts_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.wts, 0, n_pairs, 0)?;
            }
            d2h_ev.record(&sc.route_ov.d2h_stream)?;
            true
        } else {
            false
        };
        let xn_q8_ok = c.hidden.is_multiple_of(32);
        if xn_q8_ok {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
        }
        if rank0 {
            self.run_shared_into(sc, l, out, rows, limit, rows == 1 && xn_q8_ok)?;
        } else {
            self.s().memset_zeros(&mut out.slice_mut(0..rows * c.hidden))?;
        }
        Ok((overlapped, want_wts_async && overlapped))
    }

    /// Execute a tiered [`UnifiedMoeLayer`] (single-rank fallback entry point).
    #[allow(clippy::too_many_arguments)]
    fn run_unified_tiered_moe(
        &self,
        sc: &mut Scratch,
        l: &LayerW,
        unified: &std::cell::RefCell<UnifiedMoeLayer>,
        expert_blob_bytes: usize,
        _hybrid: &mut HybridShareController,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        rank0: bool,
        last_eids: &mut Vec<usize>,
        last_overflow: &mut bool,
    ) -> Result<()> {
        let c = self.c;
        let n_pairs = rows * c.n_used;
        let (e_lo, e_hi) = (self.d.e_lo, self.d.e_hi);
        let (overlapped, mut wts_loaded) = self.launch_tiered_moe_phase_a(sc, l, out, rows, limit, rank0)?;
        if overlapped {
            sc.route_ov.d2h_done_ev.as_ref().unwrap().synchronize()?;
            sc.route_ov.ids_host_tmp.clear();
            // SAFETY: `d2h_done_ev` completed after `copy_from_slice_async` into `ids_pin`.
            let src = unsafe { sc.route_ov.ids_pin.slice::<u32>(0, n_pairs) };
            sc.route_ov.ids_host_tmp.extend_from_slice(src);
            if wts_loaded {
                sc.route_ov.wts_host_tmp.clear();
                // SAFETY: `d2h_done_ev` completed after `copy_from_slice_async` into `wts_pin`.
                let wsrc = unsafe { sc.route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                sc.route_ov.wts_host_tmp.extend_from_slice(wsrc);
            }
        } else {
            sc.route_ov.ids_host_tmp = self.s().clone_dtoh(&sc.ids.slice(0..n_pairs))?;
        }
        let mut active_eids = Vec::with_capacity(n_pairs);
        for &eid in &sc.route_ov.ids_host_tmp {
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
            self.launch_tiered_wave_subset(sc, l, &um, out, rows, limit, &res_eids, 0, fast, &mut wts_loaded)?;
        }
        if !plan.load.is_empty() {
            um.wait_loads(self.s())?;
            um.set_staged_ptrs_active(true);
            let miss_eids: Vec<usize> = plan.load.iter().map(|&(e, _)| e).collect();
            self.launch_tiered_wave_subset(sc, l, &um, out, rows, limit, &miss_eids, 1, false, &mut wts_loaded)?;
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
            self.launch_tiered_wave_subset(sc, l, &um, out, rows, limit, &eids, 0, false, &mut wts_loaded)?;
        }
        Ok(())
    }

    /// Routed experts of this rank (+ the shared expert on rank 0) for the normed rows in `sc.curn`, into `out`.
    #[allow(clippy::too_many_arguments)]
    fn moe(
        &self,
        sc: &mut Scratch,
        l: &LayerW,
        out: &mut CudaSlice<f32>,
        rank0: bool,
        hybrid: &mut HybridShareController,
        last_eids: &mut Vec<usize>,
        last_overflow: &mut bool,
    ) -> Result<()> {
        let c = self.c;
        let rows = self.h.rows;
        let (d, nff, tk, ne) = (c.hidden as u32, l.n_ff as u32, c.n_used as u32, c.n_experts as u32);
        let limit = if c.swiglu_clamp > 0.0 { -c.swiglu_clamp } else { 0.0 };
        l.router.matmul(self.k, &mut sc.logits_r, &sc.curn, None, rows as u32)?;
        {
            ensure!(c.n_experts * 2 <= 8192, "deepseek41: too many experts for the router kernel");
            let (norm, e_lo, e_hi) = (c.norm_weights as u32, self.d.e_lo as u32, self.d.e_hi as u32);
            let mut lb = self.s().launch_builder(&self.d.lk.route);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(&l.bias).arg(&ne).arg(&tk).arg(&norm);
            lb.arg(&c.weights_scale).arg(&e_lo).arg(&e_hi);
            // SAFETY: one warp per row; ids / wts hold `rows * top_k`.
            unsafe { lb.launch(cfg1((rows as u32, 1), 32)) }?;
        }
        match &l.experts {
            MoeExperts::Pending => bail!("deepseek41: MoE layer experts not initialized"),
            MoeExperts::ResidentUnified(um) => {
                let a_xn_ready = c.hidden.is_multiple_of(32);
                if a_xn_ready {
                    self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
                }
                let out_seeded = if rank0 {
                    self.run_shared_into(sc, l, out, rows, limit, rows == 1 && a_xn_ready)?;
                    true
                } else {
                    false
                };
                self.run_unified_resident_moe(sc, l, um, out, rows, limit, a_xn_ready, out_seeded)?;
                return Ok(());
            }
            MoeExperts::Tiered { layer: unified, expert_blob_bytes, .. } => {
                self.run_unified_tiered_moe(
                    sc,
                    l,
                    unified,
                    *expert_blob_bytes,
                    hybrid,
                    out,
                    rows,
                    limit,
                    rank0,
                    last_eids,
                    last_overflow,
                )?;
                return Ok(());
            }
            MoeExperts::ResidentRaw { gate, up, down } => {
                let grouped =
                    self.d.lk.moe_gemm.as_ref().filter(|_| {
                        rows >= GROUPED_MIN_ROWS && c.hidden.is_multiple_of(64) && l.n_ff.is_multiple_of(64)
                    });
                if let Some(gemm) = grouped {
                    let npairs = (rows * c.n_used) as u32;
                    let max_tiles = npairs / 64 + ne + 1;
                    {
                        let mut lb = self.s().launch_builder(&self.d.lk.moe_sched);
                        lb.arg(&mut sc.order).arg(&mut sc.tiles).arg(&mut sc.ntiles).arg(&sc.ids).arg(&npairs).arg(&ne);
                        // SAFETY: one block; `order` holds `npairs`, `tiles` `3 * max_tiles` words.
                        unsafe { lb.launch(cfg1((1, 1), 512)) }?;
                    }
                    {
                        let (tyg, tyu, mode) = (gate.ty as u32, up.ty as u32, 0u32);
                        let mut lb = self.s().launch_builder(gemm);
                        lb.arg(&mut sc.mid).arg(&sc.curn).arg(&sc.order).arg(&sc.tiles).arg(&sc.ntiles).arg(&gate.ptrs);
                        lb.arg(&up.ptrs).arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&mode).arg(&limit);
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
                        lb.arg(&down.ptrs).arg(&nff).arg(&d).arg(&tk).arg(&ty).arg(&ty).arg(&mode).arg(&lim);
                        // SAFETY: as above; `pair_out` holds `npairs * hidden`.
                        unsafe { lb.launch(cfg1((d.div_ceil(64), max_tiles), 128)) }?;
                    }
                } else if self.q8_experts(l, gate, up, down) {
                    self.k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * c.hidden / 32) as u32)?;
                    {
                        let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                        let mut lb = self.s().launch_builder(&self.d.lk.moe_up_q8);
                        lb.arg(&mut sc.mid).arg(&sc.a_xn).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                        lb.arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&limit);
                        // SAFETY: `a_xn` holds the quantised rows; expert tables hold `n_experts` device pointers.
                        unsafe { lb.launch(cfg1((nff.div_ceil(8), rows as u32 * tk), 256)) }?;
                    }
                    self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (rows * c.n_used * l.n_ff / 32) as u32)?;
                    let ty = down.ty as u32;
                    let mut lb = self.s().launch_builder(&self.d.lk.moe_down_q8);
                    lb.arg(&mut sc.pair_out).arg(&sc.a_mid).arg(&sc.ids).arg(&down.ptrs).arg(&nff).arg(&d).arg(&ty);
                    // SAFETY: as above; `pair_out` holds `rows * top_k * hidden`.
                    unsafe { lb.launch(cfg1((d.div_ceil(8), rows as u32 * tk), 256)) }?;
                } else {
                    {
                        let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                        let mut lb = self.s().launch_builder(&self.d.lk.moe_up);
                        lb.arg(&mut sc.mid).arg(&sc.curn).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                        lb.arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&limit);
                        // SAFETY: expert pointer tables hold `n_experts` valid device pointers.
                        unsafe { lb.launch(cfg1((nff.div_ceil(8), rows as u32 * tk), 256)) }?;
                    }
                    let ty = down.ty as u32;
                    let mut lb = self.s().launch_builder(&self.d.lk.moe_down);
                    lb.arg(&mut sc.pair_out).arg(&sc.mid).arg(&sc.ids).arg(&down.ptrs).arg(&nff).arg(&d).arg(&ty);
                    // SAFETY: as above; `pair_out` holds `rows * top_k * hidden`.
                    unsafe { lb.launch(cfg1((d.div_ceil(8), rows as u32 * tk), 256)) }?;
                }
                {
                    let mut lb = self.s().launch_builder(&self.d.lk.moe_combine);
                    lb.arg(&mut *out).arg(&sc.pair_out).arg(&sc.wts).arg(&d).arg(&tk);
                    // SAFETY: one thread per (row, channel).
                    unsafe { lb.launch(cfg1((d.div_ceil(256), rows as u32), 256)) }?;
                }
            }
        }
        if rank0 {
            let nsh = l.n_ff_shared;
            let ok = self.pre(&mut sc.a_xn, &sc.curn, c.hidden, rows)?;
            self.mm(&l.sh_gate, &mut sc.sh_g, &sc.curn, &sc.a_xn, ok, rows)?;
            self.mm(&l.sh_up, &mut sc.sh_u, &sc.curn, &sc.a_xn, ok, rows)?;
            self.swiglu(&mut sc.sh_m, &sc.sh_g, &sc.sh_u, rows * nsh, limit)?;
            let ok2 = self.pre(&mut sc.a_shm, &sc.sh_m, nsh, rows)?;
            self.mm(&l.sh_down, &mut sc.mix_out, &sc.sh_m, &sc.a_shm, ok2, rows)?;
            self.k.add_assign(out, &sc.mix_out, (rows * c.hidden) as u32)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------------------------

/// Which rows of a chunk to return logits for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rows {
    None,
    Last,
    All,
}

impl Dsv4Backend {
    /// Enqueue non-blocking async H2D prefetch for `il` (if it is `Tiered`) using the previous
    /// step's deduplicated local active experts capped to `n_slots`. Zero-op for `Resident` layers
    /// or when no previous local expert IDs have been recorded yet.
    fn prefetch_tiered_layer(d: &DevW, il: usize, last_eids: &[usize], last_overflow: bool) -> Result<()> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| std::env::var("TLLM_DSV4_PREFETCH").map_or(true, |v| v != "0"));
        if !enabled || last_overflow || last_eids.is_empty() || !d.tiered_layers.get(il).copied().unwrap_or(false) {
            return Ok(());
        }
        let MoeExperts::Tiered { layer: unified, .. } = &d.layers[il].experts else {
            return Ok(());
        };
        let mut um = unified.borrow_mut();
        let predicted = cap_local_prefetch_eids(last_eids, d.e_lo, d.e_hi, um.tracker.n_slots());
        if !predicted.is_empty() {
            let _ = um.prefetch_experts(&d.s, &predicted, DEFAULT_PREFETCH_LEAD_TICKS, &[])?;
        }
        Ok(())
    }

    /// Phase B of multi-GPU tiered MoE across ALL ranks `gi in 0..w` simultaneously:
    /// 1. Waits per-rank async route D2H, plans with [`BusShareTuner`] + non-evicting [`TieredScratchArena`],
    ///    submits async H2D across all `w` PCIe links in parallel, and IMMEDIATELY launches resident GPU
    ///    waves across all `w` GPUs before calling `wait_loads`.
    /// 2. Executes ONE merged 32-core AVX2 CPU batch (`cpu_moe_batch_native`) for all ranks' `cpu_fallback`
    ///    experts, then polls `cuEventQuery` (`h2d_is_busy`) to update `self.bus_tuner`.
    /// 3. Fences `wait_loads`, launches miss GPU waves (`accum_out = true`), adds CPU partials, and queues
    ///    `il + 1` lookahead prefetch.
    fn run_tiered_moe_phase_b_all_ranks(&mut self, il: usize, h: &StepHost, phase_a: &[(bool, bool)]) -> Result<()> {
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
        let rows = h.rows;
        let hidden = c.hidden;
        let n_pairs = rows * c.n_used;
        let x_elems = rows * hidden;
        let limit = if c.swiglu_clamp > 0.0 { -c.swiglu_clamp } else { 0.0 };
        let act_kind = CpuActivation::Silu { limit };

        // Step B1: Wait route D2H, plan, submit 4x parallel async H2D, launch 4x parallel resident GPU waves.
        let mut states: Vec<RankPlanState> = Vec::with_capacity(w);
        let mut any_cpu_fb = false;
        let mut any_observe = false;

        for gi in 0..w {
            let _ = self.devs[gi].s.context().bind_to_thread();
            let (overlapped, mut wts_loaded) = phase_a[gi];
            let d = &self.devs[gi];
            let k = &self.tp.kernels[gi];
            let sc = &mut self.scs[gi];
            let l = &d.layers[il];
            let (e_lo, e_hi) = (d.e_lo, d.e_hi);
            let ctx = Ctx { c, d, k, h, score_cap: self.score_cap };

            if overlapped {
                sc.route_ov.d2h_done_ev.as_ref().unwrap().synchronize()?;
                sc.route_ov.ids_host_tmp.clear();
                // SAFETY: `d2h_done_ev` completed after `copy_from_slice_async` into `ids_pin`.
                let src = unsafe { sc.route_ov.ids_pin.slice::<u32>(0, n_pairs) };
                sc.route_ov.ids_host_tmp.extend_from_slice(src);
                if wts_loaded {
                    sc.route_ov.wts_host_tmp.clear();
                    // SAFETY: `d2h_done_ev` completed after `copy_from_slice_async` into `wts_pin`.
                    let wsrc = unsafe { sc.route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                    sc.route_ov.wts_host_tmp.extend_from_slice(wsrc);
                }
            } else {
                sc.route_ov.ids_host_tmp = d.s.clone_dtoh(&sc.ids.slice(0..n_pairs))?;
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
            if !hidden.is_multiple_of(32) {
                k.quantize_act_q8(&mut sc.a_xn, &sc.curn, (rows * hidden / 32) as u32)?;
            }

            let MoeExperts::Tiered { layer: unified, expert_blob_bytes, .. } = &l.experts else {
                bail!("deepseek41: run_tiered_moe_phase_b_all_ranks called on non-tiered layer {il}");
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
            {
                let UnifiedMoeLayer { ref mut tracker, ref prefetch_experts, prefetch_lead_ticks, .. } = *um;
                if let Some(hints) = prefetch_experts.as_deref() {
                    if !hints.is_empty() {
                        tracker.protect_experts(hints, prefetch_lead_ticks);
                    }
                }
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
            // FIRST: submit async H2D (permanent + non-evicting scratch) on `h2d` stream.
            let (h2d_queued, scratch_bank) = if plan.has_gpu_misses() {
                um.stage_step_async(&plan.load, &plan.scratch_load, Some(&mut self.scratch_arenas[gi]))?
            } else {
                (false, 0)
            };

            // Queue async D2H of `sc.curn` (+ `sc.wts` if needed) on `d2h_stream` for CPU fallback.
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

            // IMMEDIATELY launch resident GPU wave BEFORE calling `wait_loads` (overlaps compute with H2D!).
            if !plan.active_resident.is_empty() {
                let res_eids: Vec<usize> = plan.active_resident.iter().map(|&(e, _)| e).collect();
                let fast_unfiltered = !h2d_queued && !has_cpu_fb && plan.deferred_wave.is_empty();
                ctx.launch_tiered_wave_subset(
                    sc,
                    l,
                    &um,
                    &mut self.ar_ffn[gi],
                    rows,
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

        // Step B2: ONE merged 32-core AVX2 CPU batch across all ranks with `cpu_fallback` experts.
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
                        // SAFETY: `cpu_d2h_done_ev` completed after `copy_from_slice_async` into `wts_pin`.
                        let wsrc = unsafe { sc.route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                        sc.route_ov.wts_host_tmp.extend_from_slice(wsrc);
                        states[gi].wts_loaded = true;
                    }
                    // SAFETY: `cpu_d2h_done_ev` completed after `copy_from_slice_async` into `cpu_x_pin`.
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

            // Borrow all ranks' tiered layers read-only simultaneously for zero-copy merged dispatch.
            let um_refs: Vec<Option<std::cell::Ref<'_, UnifiedMoeLayer>>> = (0..w)
                .map(|gi| {
                    if !states[gi].has_cpu_fb {
                        return None;
                    }
                    match &self.devs[gi].layers[il].experts {
                        MoeExperts::Tiered { layer, .. } => Some(layer.borrow()),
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
                let um = um_refs[gi].as_ref().expect("tiered layer");
                let n_ff = self.devs[gi].layers[il].n_ff;
                let sc = &self.scs[gi];
                let can_native_dims = hidden.is_multiple_of(QK_K) && n_ff.is_multiple_of(QK_K);
                for &eid in &sc.route_ov.cpu_fallback_eids {
                    if can_native_dims {
                        if let Some((g_raw, u_raw, d_raw)) = um.native_expert_views(eid) {
                            let mut tokens = Vec::new();
                            for (p, &id_u32) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                                if id_u32 as usize == eid {
                                    let row = p / c.n_used;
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

            // Legacy non-native pinned I8tc fallback (if any format is not native-raw).
            for (gi, eid) in legacy_jobs {
                let um = um_refs[gi].as_ref().expect("tiered layer");
                let n_ff = self.devs[gi].layers[il].n_ff;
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
                    // SAFETY: `cpu_d2h_done_ev` already synchronized above.
                    unsafe { sc.route_ov.cpu_x_pin.slice::<f32>(0, x_elems) }
                };
                sc.route_ov.cpu_row_wt_tmp.clear();
                for (p, &id_u32) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                    if id_u32 as usize == eid {
                        sc.route_ov.cpu_row_wt_tmp.push((p / c.n_used, sc.route_ov.wts_host_tmp[p]));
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
                cpu_swiglu_inplace(&mut g_bufs, &u_bufs, limit);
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

            // Closed-loop non-blocking `cuEventQuery` probe right as CPU finishes!
            if any_observe {
                let any_bus_busy = (0..w).any(|gi| {
                    states[gi].should_observe
                        && states[gi].h2d_queued
                        && um_refs[gi].as_ref().is_some_and(|u| u.h2d_is_busy())
                });
                self.bus_tuner.observe(rows, any_bus_busy);
            }
            drop(um_refs);
        }

        // Step B3: Fence H2D, launch 4x parallel miss GPU waves, add CPU partials, prefetch il+1.
        for gi in 0..w {
            let _ = self.devs[gi].s.context().bind_to_thread();
            let d = &self.devs[gi];
            let k = &self.tp.kernels[gi];
            let sc = &mut self.scs[gi];
            let l = &d.layers[il];
            let ctx = Ctx { c, d, k, h, score_cap: self.score_cap };
            let st_r = &mut states[gi];

            if let MoeExperts::Tiered { layer: unified, .. } = &l.experts {
                let mut um = unified.borrow_mut();
                if st_r.h2d_queued {
                    um.wait_loads(&d.s)?;
                    um.set_staged_ptrs_active(true);
                    let miss_eids: Vec<usize> =
                        st_r.plan.load.iter().chain(&st_r.plan.scratch_load).map(|&(e, _)| e).collect();
                    ctx.launch_tiered_wave_subset(
                        sc,
                        l,
                        &um,
                        &mut self.ar_ffn[gi],
                        rows,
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
                    ensure!(um.tracker.n_slots() > 0, "deepseek41: deferred tiered experts remain with n_slots == 0");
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
                        l,
                        &um,
                        &mut self.ar_ffn[gi],
                        rows,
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
        let w = self.devs.len();
        let rows = h.rows;
        let n = self.cfg.hidden;
        let n_layers = self.cfg.n_layers;
        let rope_half = self.cfg.rope_dim / 2;
        let prof = self.prof;
        let t0 = std::time::Instant::now();
        // ---- uploads + embedding ------------------------------------------------------------
        for gi in 0..w {
            let (d, k, sc) = (&self.devs[gi], &self.tp.kernels[gi], &mut self.scs[gi]);
            let s = &d.s;
            s.memcpy_htod(&h.tokens, &mut sc.ids_in.slice_mut(0..rows))?;
            let half = rope_half;
            for (dst, src) in
                [(&mut sc.pcos, &h.pcos), (&mut sc.psin, &h.psin), (&mut sc.ycos, &h.ycos), (&mut sc.ysin, &h.ysin)]
            {
                s.memcpy_htod(src, &mut dst.slice_mut(0..rows * half))?;
            }
            for slot in 0..2 {
                let nb = h.b0[slot].len();
                if nb > 0 {
                    s.memcpy_htod(&h.b0[slot], &mut sc.b0[slot].slice_mut(0..nb))?;
                    s.memcpy_htod(&h.bcos[slot], &mut sc.bcos[slot].slice_mut(0..nb * half))?;
                    s.memcpy_htod(&h.bsin[slot], &mut sc.bsin[slot].slice_mut(0..nb * half))?;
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
            let mut lb = s.launch_builder(&d.lk.embed_expand);
            lb.arg(&mut sc.res[0]).arg(&sc.x).arg(&n32);
            // SAFETY: `res` holds `rows * 4 * n`, `x` `rows * n` floats.
            unsafe { lb.launch(cfg1((n32.div_ceil(256), rows as u32), 256)) }?;
        }
        // ---- layers (the residual streams return to `res[0]` after every layer) --------------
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
        for il in 0..n_layers {
            {
                let c = &self.cfg;
                if let Some(ec) = c.engram.as_ref() {
                    if let Some(e) = ec.index_of(il) {
                        let len = (rows * ec.n_cols() * ec.head_dim) as u32;
                        for gi in 0..w {
                            let ctx =
                                Ctx { c, d: &self.devs[gi], k: &self.tp.kernels[gi], h, score_cap: self.score_cap };
                            ctx.engram_gather(&mut self.scs[gi], &mut self.ar_emb[gi], e)?;
                        }
                        self.tp.all_reduce_sum(&mut self.ar_emb, len)?;
                        for gi in 0..w {
                            let ctx =
                                Ctx { c, d: &self.devs[gi], k: &self.tp.kernels[gi], h, score_cap: self.score_cap };
                            let lw = ctx.d.layers[il].engram.as_ref().context("engram weights")?;
                            ctx.engram_apply(&mut self.scs[gi], lw, &self.ar_emb[gi], cur)?;
                        }
                    }
                }
            }
            let layer_is_tiered = self.devs.iter().all(|d| d.tiered_layers.get(il).copied().unwrap_or(false));
            let mut phase_a_flags: Vec<(bool, bool)> = if layer_is_tiered { Vec::with_capacity(w) } else { Vec::new() };
            for gi in 0..w {
                let c = &self.cfg;
                let _ = self.devs[gi].s.context().bind_to_thread();
                let ctx = Ctx { c, d: &self.devs[gi], k: &self.tp.kernels[gi], h, score_cap: self.score_cap };
                let l = &ctx.d.layers[il];
                let sc = &mut self.scs[gi];
                let eps = c.eps;
                if il == 0 && ctx.d.tiered_layers.first().copied().unwrap_or(false) {
                    Self::prefetch_tiered_layer(ctx.d, 0, &self.last_active_eids[gi][0], self.last_overflow[gi][0])?;
                }
                // attention sublayer
                {
                    let (ra, _) = sc.res.split_at_mut(1);
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_a, &l.hc_attn, &ra[0], rows)?;
                    if il == 0 {
                        ctx.hc_pre(&mut sc.cur, &ra[0], None, rows, 0)?;
                    } else {
                        ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_f[(il + 1) % 2]), rows, 0)?;
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.attn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                ctx.attention(sc, &mut st.kv[gi], il)?;
                lap(ctx.d, 1, prof && gi == 0)?;
                {
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut rb[0], &sc.att, &ra[0], &sc.mix_a, rows)?;
                    // ffn sublayer
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_f[il % 2], &l.hc_ffn, &rb[0], rows)?;
                    ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_a), rows, 0)?;
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.ffn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                if layer_is_tiered {
                    let limit = if c.swiglu_clamp > 0.0 { -c.swiglu_clamp } else { 0.0 };
                    let fl = ctx.launch_tiered_moe_phase_a(sc, l, &mut self.ar_ffn[gi], rows, limit, gi == 0)?;
                    phase_a_flags.push(fl);
                } else {
                    ctx.moe(
                        sc,
                        l,
                        &mut self.ar_ffn[gi],
                        gi == 0,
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
                self.run_tiered_moe_phase_b_all_ranks(il, h, &phase_a_flags)?;
                lap(&self.devs[0], 2, prof)?;
            }
            self.tp.all_reduce_sum(&mut self.ar_ffn, (rows * n) as u32)?;
            {
                let c = &self.cfg;
                for gi in 0..w {
                    let ctx = Ctx { c, d: &self.devs[gi], k: &self.tp.kernels[gi], h, score_cap: self.score_cap };
                    let sc = &mut self.scs[gi];
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut ra[0], &self.ar_ffn[gi], &rb[0], &sc.mix_f[il % 2], rows)?;
                }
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
        // ---- head (rank 0) ------------------------------------------------------------------
        let c = &self.cfg;
        let (rows_sel, row0) = if want == Rows::All { (rows, 0) } else { (1, rows - 1) };
        let ctx = Ctx { c, d: &self.devs[0], k: &self.tp.kernels[0], h, score_cap: self.score_cap };
        let sc = &mut self.scs[0];
        ctx.hc_pre(&mut sc.head, &sc.res[cur], Some(&sc.mix_f[(c.n_layers - 1) % 2]), rows_sel, row0)?;
        ctx.k.rms_norm(&mut sc.headn, &sc.head, &ctx.d.output_norm, c.eps, rows_sel as u32, n as u32)?;
        let lm = ctx.d.lm.as_ref().unwrap_or(&ctx.d.token_embd);
        let mut lm_done = false;
        if let Some(c) = &ctx.d.canon {
            lm_done = c.try_matmul(ctx.k, lm, &mut sc.logits, &sc.headn, None, rows_sel as u32)?;
        }
        if !lm_done {
            lm.matmul(ctx.k, &mut sc.logits, &sc.headn, None, rows_sel as u32)?;
        }
        let out = ctx.s().clone_dtoh(&sc.logits.slice(0..rows_sel * c.vocab))?;
        ctx.s().synchronize()?;
        if prof {
            eprintln!(
                "[dsv4] step of {rows} rows: {:.2} ms (hc+norm {:.2}, attention {:.2}, moe {:.2}, allreduce+post {:.2})",
                t0.elapsed().as_secs_f64() * 1e3,
                ph[0],
                ph[1],
                ph[2],
                ph[3]
            );
        }
        Ok(out.chunks_exact(c.vocab).map(<[f32]>::to_vec).collect())
    }

    /// True batched single-token decode across `items.len() > 1` distinct sequences (with `items.len() <= max_rows`).
    /// Shares dense projections, hyper-connections, Engram apply, router, shared expert, `UnifiedMoeLayer`
    /// (single PCIe H2D pass per tiered layer + `BM=16` `launch_grouped`), all-reduce, and LM head across all `B` rows.
    fn run_decode_batch(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let rows = items.len();
        ensure!(rows >= 1 && rows <= self.max_rows, "decode batch of {rows} rows (max {})", self.max_rows);
        for it in items {
            ensure!(it.tokens.len() == 1, "decode batch expects 1 token per item, got {}", it.tokens.len());
            let t = it.tokens[0];
            ensure!((t as usize) < self.cfg.vocab, "token {t} >= vocab {}", self.cfg.vocab);
            ensure!(
                it.start_pos < self.max_context,
                "context {} exceeds the configured maximum {}",
                it.start_pos + 1,
                self.max_context
            );
            let st = self.seqs.get_mut(&it.seq).with_context(|| {
                format!("deepseek41: sequence {} starts at {} without cached positions", it.seq, it.start_pos)
            })?;
            if it.start_pos > st.len {
                bail!(
                    "deepseek41: sequence {} has {} cached positions, asked to continue at {}",
                    it.seq,
                    st.len,
                    it.start_pos
                );
            }
            // rollback (speculative rejection / prefix reuse): later positions are simply overwritten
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
        let w = self.devs.len();
        let rows = h.rows;
        let n = self.cfg.hidden;
        let n_layers = self.cfg.n_layers;
        let rope_half = self.cfg.rope_dim / 2;
        let prof = self.prof;
        let t0 = std::time::Instant::now();
        // ---- uploads + embedding (batched M = B) --------------------------------------------
        for gi in 0..w {
            let (d, k, sc) = (&self.devs[gi], &self.tp.kernels[gi], &mut self.scs[gi]);
            let s = &d.s;
            s.memcpy_htod(&h.tokens, &mut sc.ids_in.slice_mut(0..rows))?;
            let half = rope_half;
            for (dst, src) in
                [(&mut sc.pcos, &h.pcos), (&mut sc.psin, &h.psin), (&mut sc.ycos, &h.ycos), (&mut sc.ysin, &h.ysin)]
            {
                s.memcpy_htod(src, &mut dst.slice_mut(0..rows * half))?;
            }
            for slot in 0..2 {
                let nb = h.b0[slot].len();
                if nb > 0 {
                    s.memcpy_htod(&h.b0[slot], &mut sc.b0[slot].slice_mut(0..nb))?;
                    s.memcpy_htod(&h.bcos[slot], &mut sc.bcos[slot].slice_mut(0..nb * half))?;
                    s.memcpy_htod(&h.bsin[slot], &mut sc.bsin[slot].slice_mut(0..nb * half))?;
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
            let mut lb = s.launch_builder(&d.lk.embed_expand);
            lb.arg(&mut sc.res[0]).arg(&sc.x).arg(&n32);
            // SAFETY: `res` holds `rows * 4 * n`, `x` `rows * n` floats.
            unsafe { lb.launch(cfg1((n32.div_ceil(256), rows as u32), 256)) }?;
        }
        // ---- layers (residual streams return to `res[0]` after every layer) -----------------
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
        for il in 0..n_layers {
            {
                let c = &self.cfg;
                if let Some(ec) = c.engram.as_ref() {
                    if let Some(e) = ec.index_of(il) {
                        let len = (rows * ec.n_cols() * ec.head_dim) as u32;
                        for gi in 0..w {
                            let ctx =
                                Ctx { c, d: &self.devs[gi], k: &self.tp.kernels[gi], h, score_cap: self.score_cap };
                            ctx.engram_gather(&mut self.scs[gi], &mut self.ar_emb[gi], e)?;
                        }
                        self.tp.all_reduce_sum(&mut self.ar_emb, len)?;
                        for gi in 0..w {
                            let ctx =
                                Ctx { c, d: &self.devs[gi], k: &self.tp.kernels[gi], h, score_cap: self.score_cap };
                            let lw = ctx.d.layers[il].engram.as_ref().context("engram weights")?;
                            ctx.engram_apply(&mut self.scs[gi], lw, &self.ar_emb[gi], cur)?;
                        }
                    }
                }
            }
            let layer_is_tiered = self.devs.iter().all(|d| d.tiered_layers.get(il).copied().unwrap_or(false));
            let mut phase_a_flags: Vec<(bool, bool)> = if layer_is_tiered { Vec::with_capacity(w) } else { Vec::new() };
            for gi in 0..w {
                let c = &self.cfg;
                let _ = self.devs[gi].s.context().bind_to_thread();
                let ctx = Ctx { c, d: &self.devs[gi], k: &self.tp.kernels[gi], h, score_cap: self.score_cap };
                let l = &ctx.d.layers[il];
                let sc = &mut self.scs[gi];
                let eps = c.eps;
                if il == 0 && ctx.d.tiered_layers.first().copied().unwrap_or(false) {
                    Self::prefetch_tiered_layer(ctx.d, 0, &self.last_active_eids[gi][0], self.last_overflow[gi][0])?;
                }
                // attention sublayer
                {
                    let (ra, _) = sc.res.split_at_mut(1);
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_a, &l.hc_attn, &ra[0], rows)?;
                    if il == 0 {
                        ctx.hc_pre(&mut sc.cur, &ra[0], None, rows, 0)?;
                    } else {
                        ctx.hc_pre(&mut sc.cur, &ra[0], Some(&sc.mix_f[(il + 1) % 2]), rows, 0)?;
                    }
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.attn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                ctx.attention_decode_batch(sc, sts, gi, il)?;
                lap(ctx.d, 1, prof && gi == 0)?;
                {
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut rb[0], &sc.att, &ra[0], &sc.mix_a, rows)?;
                    // ffn sublayer
                    ctx.hc_mix(&mut sc.flat, &mut sc.mixraw, &mut sc.mix_f[il % 2], &l.hc_ffn, &rb[0], rows)?;
                    ctx.hc_pre(&mut sc.cur, &rb[0], Some(&sc.mix_a), rows, 0)?;
                }
                ctx.k.rms_norm(&mut sc.curn, &sc.cur, &l.ffn_norm, eps, rows as u32, n as u32)?;
                lap(ctx.d, 0, prof && gi == 0)?;
                if layer_is_tiered {
                    let limit = if c.swiglu_clamp > 0.0 { -c.swiglu_clamp } else { 0.0 };
                    let fl = ctx.launch_tiered_moe_phase_a(sc, l, &mut self.ar_ffn[gi], rows, limit, gi == 0)?;
                    phase_a_flags.push(fl);
                } else {
                    ctx.moe(
                        sc,
                        l,
                        &mut self.ar_ffn[gi],
                        gi == 0,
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
                self.run_tiered_moe_phase_b_all_ranks(il, h, &phase_a_flags)?;
                lap(&self.devs[0], 2, prof)?;
            }
            self.tp.all_reduce_sum(&mut self.ar_ffn, (rows * n) as u32)?;
            {
                let c = &self.cfg;
                for gi in 0..w {
                    let ctx = Ctx { c, d: &self.devs[gi], k: &self.tp.kernels[gi], h, score_cap: self.score_cap };
                    let sc = &mut self.scs[gi];
                    let (ra, rb) = sc.res.split_at_mut(1);
                    ctx.hc_post(&mut ra[0], &self.ar_ffn[gi], &rb[0], &sc.mix_f[il % 2], rows)?;
                }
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
        // ---- head (rank 0, batched M = B) ---------------------------------------------------
        let c = &self.cfg;
        let ctx = Ctx { c, d: &self.devs[0], k: &self.tp.kernels[0], h, score_cap: self.score_cap };
        let sc = &mut self.scs[0];
        ctx.hc_pre(&mut sc.head, &sc.res[cur], Some(&sc.mix_f[(c.n_layers - 1) % 2]), rows, 0)?;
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
                "[dsv4] decode batch of {rows} rows: {:.2} ms (hc+norm {:.2}, attention {:.2}, moe {:.2}, allreduce+post {:.2})",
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

    /// Run `tokens` at `start` in chunks of at most `max_rows`; `want` selects the rows of the LAST chunk (all rows of
    /// every chunk for [`Rows::All`]).
    fn run_item(&mut self, it: &ForwardItem, tokens: &[u32], start: usize, want: Rows) -> Result<Vec<Vec<f32>>> {
        if let Some(st) = self.seqs.get_mut(&it.seq) {
            if start > st.len {
                bail!("deepseek41: sequence {} has {} cached positions, asked to continue at {start}", it.seq, st.len);
            }
            // rollback (speculative rejection / prefix reuse): later positions are simply overwritten
            st.len = st.len.min(start);
        } else if start != 0 {
            bail!("deepseek41: sequence {} starts at {start} without cached positions", it.seq);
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

impl Backend for Dsv4Backend {
    fn info(&self) -> BackendInfo {
        BackendInfo { num_kv_blocks: 1 << 20, block_size: 16, vocab: self.cfg.vocab, max_context: self.max_context }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let all_single_decode = items.len() > 1 && {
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
        bail!("DeepSeek-V4.1 is a chat/completion model; use /v1/chat/completions")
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
        self.seqs.remove(&seq);
        self.hist.remove(&seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tllm_wgpu::{CpuGgufBackend, TieredBudget};

    fn item(seq: u64, tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
        ForwardItem { seq, tokens, start_pos, block_table: vec![0], need_logits: true, embed_overrides: vec![] }
    }

    fn agree(c: &[f32], g: &[f32], what: &str) {
        assert_eq!(c.len(), g.len(), "{what}: logits length");
        assert!(g.iter().all(|v| v.is_finite()), "{what}: non-finite logits");
        let max = c.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let scale = c.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1.0);
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        assert!(max <= 2e-2 * scale, "{what}: max |cpu - gpu| = {max} (scale {scale})");
        assert_eq!(am(c), am(g), "{what}: argmax");
    }

    fn parity(tag: &str, bf16: bool, n_gpus: usize) {
        if !crate::driver_present() {
            eprintln!("skip deepseek41 parity ({tag}): no NVIDIA driver on this host");
            return;
        }
        let gpus = crate::discover().unwrap_or_default();
        if gpus.len() < n_gpus {
            eprintln!("skip deepseek41 parity ({tag}): needs {n_gpus} GPU(s), found {}", gpus.len());
            return;
        }
        let path = tllm_wgpu::build_synthetic_deepseek41_gguf(tag, bf16);
        let budget = TieredBudget { vram_bytes: 0, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        let ordinals: Vec<usize> = gpus.iter().take(n_gpus).map(|g| g.ordinal as usize).collect();
        // max_rows 8: the 20-token prompt is split into three chunks (compression blocks straddle chunk edges)
        let mut gpu =
            Dsv4Backend::load(&path, DsLoadOpts { ordinals, cc: gpus[0].cc, max_context: 256, max_rows: 8 }).unwrap();
        let seq = 1u64;
        // 20 tokens: past the 4-token window, 10 compressed rows > top_k (3): the sparse path runs
        let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 11, 6, 2, 11, 13, 1, 5, 19, 3, 8, 12, 21, 7];
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let o = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &o[0], "prefill");
        let mut pos = prompt.len();
        for tok in [6u32, 8, 10, 9, 11, 3] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("decode pos {pos}"));
            pos += 1;
        }
        let c_ver = cpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
        let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
        assert_eq!(g_ver.len(), 3);
        for i in 0..3 {
            agree(&c_ver[i], &g_ver[i], &format!("verify row {i}"));
        }
        // roll back to an odd length (mid compression block) and replay
        pos += 1;
        cpu.truncate_seq(seq, pos);
        gpu.truncate_seq(seq, pos);
        for tok in [4u32, 12, 13] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("decode after truncate pos {pos}"));
            pos += 1;
        }
        // a second sequence
        let c = cpu.forward(&[item(2, vec![1, 2, 3, 4], 0)]).unwrap();
        let o = gpu.forward(&[item(2, vec![1, 2, 3, 4], 0)]).unwrap();
        agree(&c[0], &o[0], "second sequence");
        gpu.release(1);
        gpu.release(2);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn deepseek41_config_parses() {
        let path = tllm_wgpu::build_synthetic_deepseek41_gguf("cuda-cfg", false);
        let g = Gguf::open(&path).unwrap();
        let c = DsConfig::from_gguf(&g).unwrap();
        assert_eq!((c.n_layers, c.hc, c.n_head, c.head_dim, c.rope_dim), (8, 4, 4, 16, 8));
        assert_eq!(c.kv_src, vec![-1, -1, 2, 2, 2, 5, 5, 5]);
        assert_eq!(c.topk_src, vec![-1, -1, 2, 2, 4, 5, 5, 7]);
        assert_eq!(c.kv_width(2), 4 * 16 + 16);
        assert_eq!(c.kv_width(3), 16);
        assert!((c.swiglu_clamp - 1.0).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn engram_host_policy_and_overrides() {
        let gib = 1u64 << 30;
        // 103 GiB Engram sharded across 4x 24 GiB -> ~25.75 GiB per rank stays on host.
        assert!(engram_use_host(26 * gib, 24 * gib, None));
        // Even when it fits with > 8 GiB headroom, >= free/3 stays on host so experts/KV keep VRAM.
        assert!(engram_use_host(10 * gib, 30 * gib, None));
        // Small table with ample headroom stays on GPU.
        assert!(!engram_use_host(1024, 24 * gib, None));
        // Below 8 GiB free headroom stays on host even for a small table.
        assert!(engram_use_host(1024, 8 * gib, None));
        // Explicit env overrides win over the heuristic.
        assert!(engram_use_host(1024, 24 * gib, Some("1")));
        assert!(engram_use_host(1024, 24 * gib, Some(" true ")));
        assert!(!engram_use_host(26 * gib, 24 * gib, Some("0")));
        assert!(!engram_use_host(26 * gib, 24 * gib, Some("false")));
    }

    #[test]
    fn engram_host_gather_masks_foreign_rows_and_dequants() {
        // 4 rows x 2 cols of F32 values: row r holds [r + 0.25, r + 0.75]
        let (rows, cols) = (4usize, 2usize);
        let rb = GgmlType::F32.bytes_for(cols as u64);
        let mut raw = Vec::with_capacity(rows * rb);
        for r in 0..rows {
            raw.extend_from_slice(&(r as f32 + 0.25).to_le_bytes());
            raw.extend_from_slice(&(r as f32 + 0.75).to_le_bytes());
        }
        let ids = [0u32, 2, 1, 3, 2];
        let mut out_r0 = vec![-1.0f32; ids.len() * cols];
        let mut out_r1 = vec![-1.0f32; ids.len() * cols];
        gather_engram_host_rows(GgmlType::F32, &raw, &ids, cols, rb, 0, 2, &mut out_r0).unwrap();
        gather_engram_host_rows(GgmlType::F32, &raw, &ids, cols, rb, 2, 4, &mut out_r1).unwrap();
        assert_eq!(out_r0, vec![0.25, 0.75, 0.0, 0.0, 1.25, 1.75, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(out_r1, vec![0.0, 0.0, 2.25, 2.75, 0.0, 0.0, 3.25, 3.75, 2.25, 2.75]);
        // Summing the two sharded ranks equals the unsharded gather bit-for-bit.
        let mut full = vec![0.0f32; ids.len() * cols];
        gather_engram_host_rows(GgmlType::F32, &raw, &ids, cols, rb, 0, 4, &mut full).unwrap();
        let summed: Vec<f32> = out_r0.iter().zip(&out_r1).map(|(a, b)| a + b).collect();
        assert_eq!(summed, full);
        // Empty shard returns all zeros.
        let mut empty = vec![1.0f32; ids.len() * cols];
        gather_engram_host_rows(GgmlType::F32, &raw, &ids, cols, rb, 2, 2, &mut empty).unwrap();
        assert!(empty.iter().all(|&v| v == 0.0));
        // BF16 dequant path.
        let bf16_rb = GgmlType::BF16.bytes_for(cols as u64);
        let mut bf16_raw = Vec::with_capacity(2 * bf16_rb);
        for v in [1.0f32, -2.5, 3.0, 4.5] {
            bf16_raw.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        let mut bf16_out = vec![0.0f32; 2 * cols];
        gather_engram_host_rows(GgmlType::BF16, &bf16_raw, &[1, 0], cols, bf16_rb, 0, 2, &mut bf16_out).unwrap();
        assert_eq!(bf16_out, vec![3.0, 4.5, 1.0, -2.5]);
    }

    #[test]
    fn deepseek41_engram_hash_matches_reference_rows() {
        let ec = EngramCfg {
            layers: vec![1, 3],
            ngram: 3,
            heads: 2,
            head_dim: 8,
            mult: vec![23703573157769, 20109073645365, 8052911324071, 9150201938251, 3317310761111, 7719377301733],
            offsets: vec![0, 13, 30, 49, 72, 101, 132, 169],
            primes: vec![13, 17, 19, 23, 29, 31, 37, 41],
            pad_id: 2,
            token_map: (0..24).collect(),
        };
        let rows = ec.rows(0, &[5, 7, 9, 30], 2);
        let m2 = 9u64.wrapping_mul(ec.mult[0]) ^ 7u64.wrapping_mul(ec.mult[1]);
        let m3 = m2 ^ 5u64.wrapping_mul(ec.mult[2]);
        assert_eq!(
            rows,
            vec![(m2 % 13) as usize, (m2 % 17 + 13) as usize, (m3 % 19 + 30) as usize, (m3 % 23 + 49) as usize]
        );
    }

    #[test]
    fn estimate_dsv4_scratch_bytes_covers_logits_and_moe() {
        let cfg = DsConfig {
            hidden: 7168,
            n_layers: 40,
            vocab: 129280,
            max_context: 131072,
            eps: 1e-6,
            hc: 4,
            sinkhorn: 20,
            hc_eps: 1e-6,
            n_head: 128,
            head_dim: 128,
            rope_dim: 64,
            o_groups: 8,
            o_lora: 512,
            window: 0,
            ratios: vec![2; 40],
            kv_src: vec![0; 40],
            topk_src: vec![0; 40],
            idx_heads: 64,
            idx_dim: 128,
            idx_top_k: 2048,
            base: 10000.0,
            comp_base: 10000.0,
            yarn_factor: 1.0,
            orig_ctx: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            cand: None,
            cand_src: 0,
            n_experts: 384,
            n_used: 6,
            norm_weights: true,
            weights_scale: 1.0,
            swiglu_clamp: 0.0,
            engram: Some(EngramCfg {
                layers: vec![1, 14],
                ngram: 3,
                heads: 8,
                head_dim: 1280,
                mult: vec![1; 6],
                offsets: vec![0; 32],
                primes: vec![13; 32],
                pad_id: 0,
                token_map: vec![0],
            }),
        };
        let est = estimate_dsv4_scratch_bytes(&cfg, 1536, 2048, 2048, 512, 4098);
        // Must strictly exceed the dominant buffers (logits + res[2] + flat + mid + i8_up + e_kv) + 128 MiB slack.
        let r = 512u64;
        let dominant = r * cfg.vocab as u64 * 4
            + r * (cfg.hc * cfg.hidden) as u64 * 12
            + r * (cfg.n_used * 2048) as u64 * 8
            + r * ((cfg.hc + 1) * cfg.hidden) as u64 * 4
            + (128u64 << 20);
        assert!(est > dominant, "est={est} dominant={dominant}");
        // Also sanity-check scale: for DSV4.1-Flash r=512 this should be a few hundred MiB to a few GiB, never 0 or > 16 GiB.
        assert!(est > (512u64 << 20) && est < (8u64 << 30), "unexpected est={}", est >> 20);
    }

    /// Server backend vs the CPU reference on the synthetic deepseek41 model (F32 weights): prefill in chunks, decode,
    /// verify, rollback, second sequence. Skips without a GPU.
    #[test]
    fn cuda_matches_cpu_reference_f32() {
        parity("cuda-f32", false, 1);
    }

    #[test]
    fn cuda_matches_cpu_reference_bf16() {
        parity("cuda-bf16", true, 1);
    }

    /// Expert-parallel (2 ranks, row-sharded Engram table) vs the CPU reference. Skips with fewer than 2 GPUs.
    #[test]
    fn cuda_ep2_matches_cpu_reference() {
        parity("cuda-ep2", false, 2);
    }

    #[test]
    fn cuda_batched_decode_matches_cpu_reference() {
        if !crate::driver_present() {
            eprintln!("skip deepseek41 batched decode parity: no NVIDIA driver on this host");
            return;
        }
        let gpus = crate::discover().unwrap_or_default();
        if gpus.is_empty() {
            eprintln!("skip deepseek41 batched decode parity: no GPU found");
            return;
        }
        let path = tllm_wgpu::build_synthetic_deepseek41_gguf("cuda-batched-decode", false);
        let budget = TieredBudget { vram_bytes: 0, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        // max_rows = 2 exercises chunking of a 3-sequence batch (2 + 1) as well.
        let mut gpu = Dsv4Backend::load(
            &path,
            DsLoadOpts { ordinals: vec![gpus[0].ordinal as usize], cc: gpus[0].cc, max_context: 256, max_rows: 2 },
        )
        .unwrap();
        let prompts: Vec<(u64, Vec<u32>)> = vec![
            (1, vec![0, 3, 5, 7, 9, 4, 8, 11, 6, 2, 11, 13, 1, 5, 19, 3, 8, 12, 21, 7]), // len 20 (even, sparse)
            (2, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]),                                        // len 9 (odd, mid-block)
            (3, vec![2, 4, 6, 8]),                                                       // len 4 (even, short)
        ];
        let mut pos = vec![0usize; prompts.len()];
        for (i, (seq, p)) in prompts.iter().enumerate() {
            let c = cpu.forward(&[item(*seq, p.clone(), 0)]).unwrap();
            let o = gpu.forward(&[item(*seq, p.clone(), 0)]).unwrap();
            agree(&c[0], &o[0], &format!("prefill seq {seq}"));
            pos[i] = p.len();
        }
        // Step all 3 sequences together across even/odd compression boundaries.
        for step in 0..3u32 {
            let batch: Vec<ForwardItem> = prompts
                .iter()
                .enumerate()
                .map(|(i, (seq, _))| {
                    let mut it = item(*seq, vec![3 + step + i as u32], pos[i]);
                    if step == 1 && i == 1 {
                        it.need_logits = false;
                    }
                    it
                })
                .collect();
            let c: Vec<Vec<f32>> = batch
                .iter()
                .filter_map(|it| {
                    let mut r = cpu.forward(std::slice::from_ref(it)).unwrap();
                    it.need_logits.then(|| r.pop().unwrap())
                })
                .collect();
            let o = gpu.forward(&batch).unwrap();
            assert_eq!(o.len(), c.len(), "step {step}: logits count");
            for (k, (cv, gv)) in c.iter().zip(&o).enumerate() {
                agree(cv, gv, &format!("batched decode step {step} out {k}"));
            }
            for p in &mut pos {
                *p += 1;
            }
        }
        // Also test a single unchunked batch of 2 sequences with rollback on seq 1.
        let rb_batch = vec![item(1, vec![10], pos[0] - 1), item(2, vec![11], pos[1])];
        let c0 = cpu.forward(&[rb_batch[0].clone()]).unwrap();
        let c1 = cpu.forward(&[rb_batch[1].clone()]).unwrap();
        let o = gpu.forward(&rb_batch).unwrap();
        assert_eq!(o.len(), 2);
        agree(&c0[0], &o[0], "batched rollback seq 1");
        agree(&c1[0], &o[1], "batched rollback seq 2");
        for (seq, _) in prompts {
            gpu.release(seq);
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn prefetch_target_helpers_skip_resident_and_cap_local_slots() {
        let all_res = [false, false, false];
        assert_eq!(next_tiered_layer_idx(&all_res, 0), None);

        let mixed = [false, false, true, false, true, true];
        assert_eq!(next_tiered_layer_idx(&mixed, 0), Some(2));
        assert_eq!(next_tiered_layer_idx(&mixed, 2), Some(2));
        assert_eq!(next_tiered_layer_idx(&mixed, 3), Some(4));
        assert_eq!(next_tiered_layer_idx(&mixed, 4), Some(4));
        assert_eq!(next_tiered_layer_idx(&mixed, 5), Some(5));
        assert_eq!(next_tiered_layer_idx(&mixed, 6), None);

        // Filters to [e_lo, e_hi), deduplicates preserving first-seen order, caps to n_slots.
        let raw = [5, 10, 12, 10, 15, 12, 13, 14, 16, 17];
        assert_eq!(cap_local_prefetch_eids(&raw, 10, 16, 3), vec![10, 12, 15]);
        assert_eq!(cap_local_prefetch_eids(&raw, 10, 16, 8), vec![10, 12, 15, 13, 14]);
        assert!(cap_local_prefetch_eids(&raw, 10, 16, 0).is_empty());
        assert!(cap_local_prefetch_eids(&raw, 16, 16, 4).is_empty());
        assert!(cap_local_prefetch_eids(&[], 0, 96, 8).is_empty());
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

    /// Real-model benchmark (ignored): `TLLM_DSV4_MODEL=<first shard> TLLM_DSV4_LAYERS=<n>
    /// TLLM_DSV4_ENGRAM_ROWS_CAP=<rows> cargo test -p tllm-cuda --release dsv4_real_bench -- --ignored --nocapture`.
    /// Prints prefill and per-token decode latency of the first `n` layers on the visible GPU(s).
    #[test]
    #[ignore]
    fn dsv4_real_bench() {
        let Ok(model) = std::env::var("TLLM_DSV4_MODEL") else {
            eprintln!("skip: TLLM_DSV4_MODEL not set");
            return;
        };
        let gpus = crate::discover().unwrap();
        let n_gpus: usize = std::env::var("TLLM_DSV4_GPUS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let ordinals: Vec<usize> = gpus.iter().take(n_gpus).map(|g| g.ordinal as usize).collect();
        let t0 = std::time::Instant::now();
        let mut be =
            Dsv4Backend::load(&model, DsLoadOpts { ordinals, cc: gpus[0].cc, max_context: 4096, max_rows: 512 })
                .unwrap();
        eprintln!("load: {:.1}s", t0.elapsed().as_secs_f64());
        let vocab = be.cfg.vocab as u32;
        let prompt: Vec<u32> = (0..256u32).map(|i| (i * 7919 + 13) % vocab.min(50000)).collect();
        let t = std::time::Instant::now();
        let r = be.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        eprintln!(
            "prefill {} tokens: {:.1} ms ({:.0} tok/s)",
            prompt.len(),
            t.elapsed().as_secs_f64() * 1e3,
            prompt.len() as f64 / t.elapsed().as_secs_f64()
        );
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
        let mut tok = am(&r[0]);
        let mut pos = prompt.len();
        let n = 32;
        let t = std::time::Instant::now();
        for _ in 0..n {
            let o = be.forward(&[item(1, vec![tok], pos)]).unwrap();
            tok = am(&o[0]);
            pos += 1;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        eprintln!(
            "decode: {ms:.2} ms/token ({:.1} tok/s) over {n} tokens, {} layers, {n_gpus} GPU(s)",
            1e3 / ms,
            be.cfg.n_layers
        );
    }
}
