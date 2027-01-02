//! Gemma 4 E2B — prefill forward pass on the GPU, from a Q8_0 GGUF.
//!
//! TueriLLM's first GGUF chat model. Unlike the embed tower this is NOT a vanilla
//! transformer: it has Per-Layer Embeddings (PLE), qk/v-norm, 4:1 sliding/global attention
//! with distinct head dims (256/512), NEOX RoPE (proportional on global layers), KV sharing
//! on the deep layers, Gemma "sandwich" double-norms, and a final logit softcap. The exact
//! forward (with sources) is docs/GEMMA4.md; this file implements it correctness-first,
//! reusing the committed kernels (Q8_0 GEMM, rms_norm, softcap) plus the new additive ones
//! (rope_neox, gelu_tanh, attn_gqa_window, scale).
//!
//! Correctness-first: one sequence at a time, full (unpruned) attention, logits for the last
//! token. Validated against a llama.cpp logit oracle (scripts/gemma_reference.sh).

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{sys, CudaContext, CudaGraph, CudaSlice, CudaStream, DevicePtr};
use tllm_gguf::{GgmlType, Gguf};

use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{
    parse_sample_row, rope_neox_tables, rope_neox_tables_at, rope_neox_tables_range, Kernels, SAMPLE_OUT_STRIDE,
};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};
use crate::tp::PinnedHostArena;
use tllm_core::device_sample::DeviceSampling;
use tllm_core::engine::{StepLogits, StepOutput};

const DEFAULT_PREFILL_CHUNK: usize = 4096;
const MAX_DECODE_BATCH: usize = 64;
const GRAPH_MAX_BT_STRIDE: usize = 8192; // 8192 * 16 = 131,072 tokens per sequence in batched CUDA graphs

#[derive(Debug, Clone)]
pub struct GemmaConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_ple: usize, // per-layer-input embedding dim (256 for E2B/E4B, 0 for 12B/27B/31B/26B-A4B)
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim_global: usize,
    pub head_dim_swa: usize,
    pub intermediate: Vec<usize>, // per layer (MatFormer: E2B is 6144 for layers 0..15, 12288 after)
    pub vocab: usize,
    pub sliding_window: u32,
    pub rope_base_global: f64,
    pub rope_base_swa: f64,
    pub eps: f32,
    pub final_softcap: f32,
    pub own_kv_layers: usize, // layers [0, own_kv_layers) keep their own KV
    pub is_swa: Vec<bool>,    // per-layer: true = sliding, false = global
    /// Routed MoE expert count (`0` for dense models; e.g. `128` for Gemma 4 26B-A4B).
    pub n_experts: usize,
    /// Top-k routed experts per token (`0` for dense models; e.g. `8` for Gemma 4 26B-A4B).
    pub n_experts_used: usize,
    /// Per-expert FFN intermediate dim (`0` for dense models).
    pub expert_intermediate: usize,
}

impl GemmaConfig {
    /// Read the Gemma 4 shape from GGUF metadata (supports E2B/E4B PLE, 12B/27B/31B dense, and 26B-A4B MoE).
    pub fn from_gguf(g: &Gguf) -> Result<GemmaConfig> {
        let u = |k: &str| g.arch_key(k).and_then(|v| v.as_u64());
        let f = |k: &str| g.arch_key(k).and_then(|v| v.as_f64());
        let n_layers = u("block_count").context("block_count")? as usize;
        let is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(tllm_gguf::Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => bail!("gemma4: missing sliding_window_pattern"),
        };
        let shared = u("attention.shared_kv_layers").unwrap_or(0) as usize;
        let head_dim_global = u("attention.key_length").context("key_length")? as usize;
        let head_dim_swa = u("attention.key_length_swa").map(|v| v as usize).unwrap_or(head_dim_global);
        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let n_experts_used = u("expert_used_count").unwrap_or(0) as usize;
        let expert_intermediate = g
            .arch_key("expert_feed_forward_length")
            .and_then(|v| match v {
                tllm_gguf::Value::Array(a) => a.first().and_then(|x| x.as_u64()),
                v => v.as_u64(),
            })
            .map(|v| v as usize)
            .or_else(|| {
                (n_experts > 0)
                    .then(|| g.tensor("blk.0.ffn_down_exps.weight").ok().and_then(|t| t.dims.first().copied()))
                    .flatten()
                    .map(|v| v as usize)
            })
            .unwrap_or(0);
        Ok(GemmaConfig {
            hidden: u("embedding_length").context("embedding_length")? as usize,
            n_layers,
            n_ple: u("embedding_length_per_layer_input").unwrap_or(0) as usize,
            n_q_heads: u("attention.head_count").context("head_count")? as usize,
            n_kv_heads: g
                .arch_key("attention.head_count_kv")
                .and_then(|v| match v {
                    tllm_gguf::Value::Array(a) => a.first().and_then(|x| x.as_u64()),
                    v => v.as_u64(),
                })
                .unwrap_or(1) as usize,
            head_dim_global,
            head_dim_swa,
            // Per-layer, from each ffn_up tensor (ne1 = n_out). E2B is MatFormer: 6144 for the
            // first 15 layers, 12288 after. The tensor shape is authoritative.
            intermediate: (0..n_layers)
                .map(|i| {
                    g.tensor(&format!("blk.{i}.ffn_up.weight"))
                        .ok()
                        .and_then(|t| t.dims.get(1).copied())
                        .map(|x| x as usize)
                        .context("ffn_up dims")
                })
                .collect::<Result<Vec<_>>>()?,
            vocab: u("vocab_size")
                .or_else(|| g.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len() as u64))
                .context("vocab_size")? as usize,
            sliding_window: u("attention.sliding_window").unwrap_or(512) as u32,
            rope_base_global: f("rope.freq_base").unwrap_or(1_000_000.0),
            rope_base_swa: f("rope.freq_base_swa").unwrap_or(10_000.0),
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            final_softcap: f("final_logit_softcapping").unwrap_or(0.0) as f32,
            own_kv_layers: n_layers.saturating_sub(shared),
            is_swa,
            n_experts,
            n_experts_used,
            expert_intermediate,
        })
    }

    fn head_dim(&self, il: usize) -> usize {
        if self.is_swa[il] {
            self.head_dim_swa
        } else {
            self.head_dim_global
        }
    }

    /// Exact reverse search matching `llama.cpp` `gemma4.cpp`: locate the deepest KV-owning
    /// SWA layer and deepest KV-owning global layer in `0..own_kv_layers`.
    fn shared_kv_sources(&self) -> (usize, usize) {
        let src_swa = (0..self.own_kv_layers).rev().find(|&j| self.is_swa[j]).unwrap_or(0);
        let src_global =
            (0..self.own_kv_layers).rev().find(|&j| !self.is_swa[j]).unwrap_or(self.own_kv_layers.saturating_sub(1));
        (src_swa, src_global)
    }
}

/// Persistent per-sequence KV cache. Only the `own_kv_layers` keep storage; KV-shared
/// layers read an earlier layer's entry at attention time. Each `k[il]`/`v[il]` is a
/// device buffer `[cap, n_kv_heads, head_dim(il)]`; `len` tokens are valid.
struct KvCache {
    len: usize,
    cap: usize,
    k: Vec<CudaSlice<f32>>,
    v: Vec<CudaSlice<f32>>,
    /// Cached device base address (u64) of each layer's k/v buffer, for the batched-decode
    /// attention's per-sequence pointer array. Refreshed whenever k/v are (re)allocated.
    k_ptr: Vec<u64>,
    v_ptr: Vec<u64>,
}

/// Borrow a typed contiguous sub-slice `[off .. off + len]` of `base` as a non-owning
/// `&CudaSlice<T>` without any CUDA allocation or driver call (requires `ctx.disable_event_tracking()`).
/// `ManuallyDrop` guarantees `cuMemFree` is never called on the alias while `base` remains alive.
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
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
    let view = core::mem::ManuallyDrop::new(unsafe {
        s.upgrade_device_ptr::<T>(ptr + (off * core::mem::size_of::<T>()) as u64, len)
    });
    f(&view)
}

/// Precompute NEOX RoPE inverse frequencies once at model load (eliminates per-step `f64::powf()`).
fn build_inv_freqs(head_dim: usize, base: f64, freq_factors: Option<&[f32]>) -> Vec<f64> {
    let half = head_dim / 2;
    (0..half)
        .map(|k| {
            let mut inv = 1.0 / base.powf((2 * k) as f64 / head_dim as f64);
            if let Some(ff) = freq_factors {
                inv /= ff[k] as f64;
            }
            inv
        })
        .collect()
}

/// Fill NEOX RoPE cos/sin staging buffers for arbitrary positions `positions[0..n_actual]`,
/// writing `(1.0, 0.0)` for padded trailing rows `n_actual..positions.len()` (zero `powf()` calls).
fn fill_rope_at(inv_freqs: &[f64], positions: &[u32], n_actual: usize, cos: &mut [f32], sin: &mut [f32]) {
    let half = inv_freqs.len();
    for (i, &t) in positions.iter().enumerate() {
        let base = i * half;
        if i >= n_actual || t == 0 {
            cos[base..base + half].fill(1.0);
            sin[base..base + half].fill(0.0);
            continue;
        }
        let tf = t as f64;
        for (k, &inv) in inv_freqs.iter().enumerate() {
            let (sn, cs) = (tf * inv).sin_cos();
            cos[base + k] = cs as f32;
            sin[base + k] = sn as f32;
        }
    }
}

/// Fill NEOX RoPE cos/sin staging buffers for contiguous positions `pos0 .. pos0 + n_tokens`
/// using `f64` unit-circle recurrence resynced every 256 tokens (worst-case drift `< 1e-13`,
/// ~60x faster than calling `powf() + cos() + sin()` per element).
fn fill_rope_range(
    inv_freqs: &[f64],
    step_cos: &mut [f64],
    step_sin: &mut [f64],
    cur_cos: &mut [f64],
    cur_sin: &mut [f64],
    pos0: usize,
    n_tokens: usize,
    cos: &mut [f32],
    sin: &mut [f32],
) {
    let half = inv_freqs.len();
    if n_tokens == 0 || half == 0 {
        return;
    }
    if n_tokens > 1 {
        for k in 0..half {
            let (ds, dc) = inv_freqs[k].sin_cos();
            step_cos[k] = dc;
            step_sin[k] = ds;
        }
    }
    for i in 0..n_tokens {
        let base = i * half;
        if i % 256 == 0 {
            let tf = (pos0 + i) as f64;
            for k in 0..half {
                let (sn, cs) = (tf * inv_freqs[k]).sin_cos();
                cur_cos[k] = cs;
                cur_sin[k] = sn;
                cos[base + k] = cs as f32;
                sin[base + k] = sn as f32;
            }
        } else {
            for k in 0..half {
                let c = cur_cos[k];
                let s = cur_sin[k];
                let dc = step_cos[k];
                let ds = step_sin[k];
                let nc = c * dc - s * ds;
                let ns = s * dc + c * ds;
                cur_cos[k] = nc;
                cur_sin[k] = ns;
                cos[base + k] = nc as f32;
                sin[base + k] = ns as f32;
            }
        }
    }
}

/// Which buffer holds per-layer PLE vectors after [`compute_ple_fast_into`].
#[derive(Clone, Copy)]
enum PleSource {
    /// `[1, n_layers, n_ple]` directly inside `proj_buf` (zero transpose launches when `m == 1`).
    Proj,
    /// `[n_layers, m, n_ple]` inside `tok_buf` (single `ple_transpose` launch when `m > 1`).
    Tok,
    /// Fallback separate `[m, n_ple]` buffers in `ple_layers` when `per_layer_token_embd` is on host.
    Layers,
}

/// Device base address of a slice (for building per-sequence pointer arrays).
fn dev_addr<T>(s: &CudaStream, sl: &CudaSlice<T>) -> u64 {
    let (p, _g) = sl.device_ptr(s);
    p
}

/// True when a `QuantWeight` has been repacked into canonical `TLLM-INT8`/`W4`/`W8`/`Compact-U8`
/// layout (so `w.bytes` holds only a 16-byte stub and raw-byte fused kernels must be skipped).
#[inline]
fn is_canon_repacked(w: &QuantWeight) -> bool {
    w.i8tc.is_some() || w.w4.is_some() || w.w8.is_some() || w.cu8.is_some()
}

/// True when `w` actually consumes a pre-quantized `ActQ8` activation buffer at batch size `m`
/// (so callers may safely pass `out = None` to `rms_norm_quantize_q8` / `gated_mlp_split_quant_q8`
/// and skip writing the f32 `normed` / `gate` buffer).
///
/// Raw legacy `Q4_K`/`Q5_K`/`Q6_K` weights only consume `ActQ8` at `m == 1` unless repacked into
/// canonical `TLLM-INT8`/`W4`/`Compact-U8`: at `m >= 2`, `Kernels::gemm_gguf` falls through to
/// `gemm_pipe`/`gemm_gguf_mma*` which ignore `x_act` and read `x` (`normed`/`gate`) directly!
#[inline]
fn quant_uses_act_q8_m(w: &QuantWeight, m: u32) -> bool {
    use GgmlType::*;
    if is_canon_repacked(w) {
        return true;
    }
    if m <= 1 {
        return w.uses_dp4a();
    }
    let n_in = w.n_in;
    if matches!(w.ty, Q8_0 | MXFP4) && n_in.is_multiple_of(32) {
        return true;
    }
    if m <= 16
        && n_in <= 65536
        && ((matches!(w.ty, Q4_0 | Q4_1) && n_in.is_multiple_of(32)) || (w.ty == NVFP4 && n_in.is_multiple_of(64)))
    {
        return true;
    }
    m <= 64 && n_in.is_multiple_of(256) && matches!(w.ty, IQ1S | IQ1M | IQ2XXS | IQ2XS | IQ2S | IQ3XXS | IQ3S | IQ4XS)
}

fn gemma_weight_extra(gw: &GemmaWeight) -> u64 {
    match gw {
        GemmaWeight::Raw(w) => w.w4_extra_bytes() as u64,
        GemmaWeight::Repacked(_) => 0,
    }
}

fn gemma_weight_repack(
    c: &crate::w4_marlin::CanonicalLinear,
    s: &Arc<CudaStream>,
    gw: &mut GemmaWeight,
) -> Result<bool> {
    match gw {
        GemmaWeight::Raw(w) => c.repack(s, w),
        GemmaWeight::Repacked(_) => Ok(false),
    }
}

/// Linear weight for Gemma layers: either raw GGUF `QuantWeight` or in-place repacked `Q8_0`
/// (`qs` + `scales`, **zero extra VRAM** vs raw 34-byte `Q8_0`, enabling all-consumer `cp.async`
/// prefill GEMM and zero-SMEM coalesced decode GEMV/Split-K).
enum GemmaWeight {
    Raw(QuantWeight),
    Repacked(gk::RepackedQ8),
}

impl GemmaWeight {
    fn from_quant(w: QuantWeight, gk: Option<&gk::GemmaK>) -> Result<Self> {
        if let Some(g) = gk {
            if w.ty == GgmlType::Q8_0 && w.n_in.is_multiple_of(256) && g.has_repack() {
                if let Some(rp) = g.repack_q8_0(&w.bytes, w.n_in, w.n_out)? {
                    drop(w);
                    return Ok(Self::Repacked(rp));
                }
            }
        }
        Ok(Self::Raw(w))
    }

    #[inline]
    fn uses_dp4a(&self) -> bool {
        match self {
            Self::Raw(w) => w.uses_dp4a(),
            Self::Repacked(_) => true,
        }
    }

    #[inline]
    fn uses_act_q8_m(&self, m: u32) -> bool {
        match self {
            Self::Raw(w) => quant_uses_act_q8_m(w, m),
            Self::Repacked(_) => m <= 64,
        }
    }

    #[inline]
    fn as_repacked(&self) -> Option<&gk::RepackedQ8> {
        match self {
            Self::Repacked(rp) => Some(rp),
            Self::Raw(_) => None,
        }
    }

    fn matmul(
        &self,
        k: &Kernels,
        gk: Option<&gk::GemmaK>,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
        m: u32,
    ) -> Result<()> {
        match self {
            Self::Raw(w) => qmm(k, gk, w, y, x, act, m),
            Self::Repacked(rp) => {
                let g = gk.context("repacked GemmaWeight requires GemmaK")?;
                let n_in = rp.n_in as u32;
                if m <= 8 {
                    if let Some(a) = act {
                        return g.gemv_repacked(y, rp, a, m);
                    }
                    let mut tmp = k.stream().alloc_zeros::<u8>(m as usize * (rp.n_in / 32) * 40)?;
                    k.quantize_act_q8(&mut tmp, x, m * (n_in / 32))?;
                    return g.gemv_repacked(y, rp, &tmp, m);
                }
                if m <= 64 {
                    if let Some(a) = act {
                        return g.sk_repacked(y, rp, a, m);
                    }
                    let mut tmp = k.stream().alloc_zeros::<u8>(m as usize * (rp.n_in / 32) * 40)?;
                    k.quantize_act_q8(&mut tmp, x, m * (n_in / 32))?;
                    return g.sk_repacked(y, rp, &tmp, m);
                }
                let m_al = ((m + 3) & !3) as usize;
                let mut a_qs = k.stream().alloc_zeros::<u8>(m as usize * rp.n_in)?;
                let mut a_sc = k.stream().alloc_zeros::<f32>((rp.n_in / 64) * m_al * 2)?;
                g.quant_split_q8(&mut a_qs, &mut a_sc, x, m, n_in)?;
                g.mm_repacked(y, rp, &a_qs, &a_sc, m)
            }
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum GemmaQkv {
    Fused(GemmaWeight),
    /// Fused `[q | k]` rows with optional separate `v` projection (`wv = None` means V shares K's
    /// un-normed/un-RoPEd projection, as in Gemma 4 26B-A4B / 31B `use_alternative_attention`,
    /// while `wv = Some(...)` fuses Q+K on mixed-quant `Q4_K_M` layers where V is `Q6_K`).
    FusedQk {
        wqk: GemmaWeight,
        wv: Option<GemmaWeight>,
    },
    /// Separate projections (`wv = None` when `own_kv` means V shares K's projection).
    Split {
        wq: GemmaWeight,
        wk: Option<GemmaWeight>,
        wv: Option<GemmaWeight>,
    },
}

#[allow(clippy::large_enum_variant)]
enum GemmaFfn {
    Fused(GemmaWeight),
    Split { gate: GemmaWeight, up: GemmaWeight },
}

/// Routed MoE branch for Gemma 4 MoE (`26B-A4B`), running in parallel with the dense shared FFN
/// (`pre_ffw_norm_2` -> `UnifiedMoeLayer` -> `post_ffw_norm_2`, summed with `post_ffw_norm_1(dense)`).
struct GemmaMoeLayer {
    router: GemmaWeight,
    /// `blk.{i}.ffn_gate_inp.scale` pre-scaled by `1 / sqrt(hidden)`.
    router_scale_eff: CudaSlice<f32>,
    pre_ffw_norm_2: CudaSlice<f32>,
    post_ffw_norm_1: CudaSlice<f32>,
    post_ffw_norm_2: CudaSlice<f32>,
    /// Optional per-expert `blk.{i}.ffn_down_exps.scale` (`[n_experts]`).
    down_exps_scale: Option<CudaSlice<f32>>,
    down_exps_scale_host: Option<Vec<f32>>,
    unified: std::cell::RefCell<crate::unified_moe::UnifiedMoeLayer>,
    merged_gate_up: bool,
    n_ff_exp: usize,
}

/// Persistent GPU scratch buffers for Gemma 4 MoE routing + `UnifiedMoeLayer` execution.
struct GemmaMoeScratch {
    max_rows: usize,
    router_norm: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    top_ids: CudaSlice<u32>,
    top_weights: CudaSlice<f32>,
    order: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    ntiles: CudaSlice<u32>,
    moe_act_in: CudaSlice<u8>,
    moe_mid: CudaSlice<f32>,
    moe_up: CudaSlice<f32>,
    moe_act_mid: CudaSlice<u8>,
    moe_out: CudaSlice<f32>,
}

impl GemmaMoeScratch {
    fn allocate(
        s: &Arc<CudaStream>,
        max_rows: usize,
        hidden: usize,
        n_experts: usize,
        top_k: usize,
        n_ff_exp: usize,
        has_split_gate_up: bool,
    ) -> Result<Self> {
        let mr = max_rows.max(1);
        let n_pairs = (mr * top_k).max(1);
        let max_tiles_cap = (n_pairs + n_experts).max(16);
        Ok(Self {
            max_rows: mr,
            router_norm: s.alloc_zeros::<f32>(mr * hidden)?,
            router_logits: s.alloc_zeros::<f32>(mr * n_experts.max(1))?,
            top_ids: s.alloc_zeros::<u32>(n_pairs)?,
            top_weights: s.alloc_zeros::<f32>(n_pairs)?,
            order: s.alloc_zeros::<u32>(n_pairs)?,
            tiles: s.alloc_zeros::<u32>(max_tiles_cap * 3)?,
            ntiles: s.alloc_zeros::<u32>(1)?,
            moe_act_in: s.alloc_zeros::<u8>(mr * hidden.div_ceil(32).max(1) * 40)?,
            moe_mid: s.alloc_zeros::<f32>(n_pairs * (2 * n_ff_exp).max(1))?,
            moe_up: s.alloc_zeros::<f32>(if has_split_gate_up { n_pairs * n_ff_exp.max(1) } else { 1 })?,
            moe_act_mid: s.alloc_zeros::<u8>(n_pairs * n_ff_exp.div_ceil(32).max(1) * 40)?,
            moe_out: s.alloc_zeros::<f32>(mr * hidden)?,
        })
    }
}

struct LayerWeights {
    attn_norm: CudaSlice<f32>,
    qkv: GemmaQkv,
    n_q_heads: usize,
    n_kv_heads: usize,
    wo: GemmaWeight,
    q_norm: CudaSlice<f32>,
    k_norm: Option<CudaSlice<f32>>,
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn: GemmaFfn,
    ffn_down: GemmaWeight,
    post_ffw_norm: CudaSlice<f32>,
    moe: Option<GemmaMoeLayer>,
    ple_inp_gate: Option<GemmaWeight>,
    ple_proj: Option<GemmaWeight>,
    ple_inp_gate_f32: Option<CudaSlice<f32>>,
    ple_proj_f32: Option<CudaSlice<f32>>,
    ple_post_norm: Option<CudaSlice<f32>>,
    out_scale: f32,
}

impl LayerWeights {
    #[inline]
    fn qkv_uses_act_q8_m(&self, own_kv: bool, m: u32) -> bool {
        match &self.qkv {
            GemmaQkv::Fused(wqkv) => wqkv.uses_act_q8_m(m),
            GemmaQkv::FusedQk { wqk, wv } => {
                wqk.uses_act_q8_m(m) && (!own_kv || wv.as_ref().is_none_or(|w| w.uses_act_q8_m(m)))
            }
            GemmaQkv::Split { wq, wk, wv } => {
                wq.uses_act_q8_m(m)
                    && (!own_kv
                        || (wk.as_ref().is_some_and(|w| w.uses_act_q8_m(m))
                            && wv.as_ref().is_none_or(|w| w.uses_act_q8_m(m))))
            }
        }
    }

    #[inline]
    fn qkv_uses_act_q8(&self, own_kv: bool) -> bool {
        self.qkv_uses_act_q8_m(own_kv, 1)
    }

    #[inline]
    fn qkv_repacked(&self, own_kv: bool) -> bool {
        match &self.qkv {
            GemmaQkv::Fused(wqkv) => wqkv.as_repacked().is_some(),
            GemmaQkv::FusedQk { wqk, wv } => {
                wqk.as_repacked().is_some() && (!own_kv || wv.as_ref().is_none_or(|w| w.as_repacked().is_some()))
            }
            GemmaQkv::Split { wq, wk, wv } => {
                wq.as_repacked().is_some()
                    && (!own_kv
                        || (wk.as_ref().is_some_and(|w| w.as_repacked().is_some())
                            && wv.as_ref().is_none_or(|w| w.as_repacked().is_some())))
            }
        }
    }

    #[inline]
    fn ffn_uses_act_q8_m(&self, m: u32) -> bool {
        match &self.ffn {
            GemmaFfn::Fused(w_gu) => w_gu.uses_act_q8_m(m),
            GemmaFfn::Split { gate, up } => gate.uses_act_q8_m(m) && up.uses_act_q8_m(m),
        }
    }

    #[inline]
    fn ffn_uses_act_q8(&self) -> bool {
        self.ffn_uses_act_q8_m(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn project_qkv(
        &self,
        k: &Kernels,
        gk: Option<&gk::GemmaK>,
        normed: &CudaSlice<f32>,
        act_h: Option<&CudaSlice<u8>>,
        m: u32,
        hd: usize,
        own_kv: bool,
        q: &mut CudaSlice<f32>,
        kbuf: &mut CudaSlice<f32>,
        vbuf: &mut CudaSlice<f32>,
        qkv_tmp: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let q_dim = (self.n_q_heads * hd) as u32;
        let kv_dim = (self.n_kv_heads * hd) as u32;
        let kv_len = (m as usize) * (kv_dim as usize);
        match &self.qkv {
            GemmaQkv::Fused(wqkv) => {
                wqkv.matmul(k, gk, qkv_tmp, normed, act_h, m)?;
                k.split3_rows(q, kbuf, vbuf, qkv_tmp, m, q_dim, kv_dim, kv_dim)?;
            }
            GemmaQkv::FusedQk { wqk, wv } => {
                wqk.matmul(k, gk, qkv_tmp, normed, act_h, m)?;
                k.split2_rows(q, kbuf, qkv_tmp, m, q_dim, kv_dim)?;
                if own_kv {
                    if let Some(wv) = wv {
                        wv.matmul(k, gk, vbuf, normed, act_h, m)?;
                    } else if kv_len > 0 {
                        k.stream().memcpy_dtod(&kbuf.slice(0..kv_len), &mut vbuf.slice_mut(0..kv_len))?;
                    }
                }
            }
            GemmaQkv::Split { wq, wk, wv } => {
                wq.matmul(k, gk, q, normed, act_h, m)?;
                if own_kv {
                    wk.as_ref().unwrap().matmul(k, gk, kbuf, normed, act_h, m)?;
                    if let Some(wv) = wv {
                        wv.matmul(k, gk, vbuf, normed, act_h, m)?;
                    } else if kv_len > 0 {
                        k.stream().memcpy_dtod(&kbuf.slice(0..kv_len), &mut vbuf.slice_mut(0..kv_len))?;
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_ffn_gate_up_and_down(
        &self,
        k: &Kernels,
        gk: Option<&gk::GemmaK>,
        normed: &CudaSlice<f32>,
        x_act: &mut CudaSlice<u8>,
        has_norm_act: bool,
        m: u32,
        h: usize,
        inter: usize,
        gate: &mut CudaSlice<f32>,
        gate_up_tmp: &mut CudaSlice<f32>,
        down: &mut CudaSlice<f32>,
        mut gated_out: Option<&mut CudaSlice<u8>>,
    ) -> Result<()> {
        let iu = inter as u32;
        let i_n = m * iu;
        let act_in = has_norm_act.then_some(&*x_act);
        match &self.ffn {
            GemmaFfn::Fused(w_gu) => {
                // Wave 12A m=1 decode (RepackedQ8 path): fused gate_up GEMV + GeGLU + ActQ8 in one launch!
                if let (GemmaWeight::Repacked(rp), Some(g), Some(a_in), Some(out)) =
                    (w_gu, gk, act_in, gated_out.as_deref_mut())
                {
                    if m == 1
                        && inter.is_multiple_of(32)
                        && self.ffn_down.uses_act_q8_m(1)
                        && g.has_gemv_gated_m1()
                        && g.gemv_repacked_gated_m1(out, rp, a_in)?
                    {
                        return self.ffn_down.matmul(k, gk, down, gate, Some(&*out), 1);
                    }
                }
                // Prefill (raw Q8_0 path): GEMM + GeGLU + ActQ8 in one launch.
                if let (GemmaWeight::Raw(w_raw), Some(g), Some(a_in), Some(out)) = (w_gu, gk, act_in, gated_out) {
                    if !is_canon_repacked(w_raw)
                        && w_raw.ty == GgmlType::Q8_0
                        && self.ffn_down.uses_dp4a()
                        && g.ffn_gated(out, &w_raw.bytes, a_in, m, h as u32, iu)?
                    {
                        return self.ffn_down.matmul(k, gk, down, gate, Some(&*out), m);
                    }
                }
                w_gu.matmul(k, gk, gate_up_tmp, normed, act_in, m)?;
                if self.ffn_down.uses_act_q8_m(m) && inter.is_multiple_of(32) {
                    k.gated_mlp_split_quant_q8(x_act, None, gate_up_tmp, m, iu, 1, 0.0)?;
                    return self.ffn_down.matmul(k, gk, down, gate, Some(&*x_act), m);
                }
                k.gated_mlp_split(gate, gate_up_tmp, m, iu, 1, 0.0)?;
            }
            GemmaFfn::Split { gate: wg, up: wu } => {
                if let (GemmaWeight::Raw(wgr), GemmaWeight::Raw(wur)) = (wg, wu) {
                    if m == 1 && act_in.is_none() && !is_canon_repacked(wgr) && !is_canon_repacked(wur) {
                        k.ffn_gate_up_gguf(gate, &wgr.bytes, wgr.ty, &wur.bytes, wur.ty, normed, h as u32, iu, 1)?;
                    } else {
                        wg.matmul(k, gk, gate, normed, act_in, m)?;
                        wu.matmul(k, gk, gate_up_tmp, normed, act_in, m)?;
                        k.gelu_tanh_inplace(gate, i_n)?;
                        k.mul_assign(gate, gate_up_tmp, i_n)?;
                    }
                } else {
                    wg.matmul(k, gk, gate, normed, act_in, m)?;
                    wu.matmul(k, gk, gate_up_tmp, normed, act_in, m)?;
                    k.gelu_tanh_inplace(gate, i_n)?;
                    k.mul_assign(gate, gate_up_tmp, i_n)?;
                }
            }
        }
        if self.ffn_down.uses_act_q8_m(m) && inter.is_multiple_of(32) {
            k.quantize_act_q8(x_act, gate, m * (iu / 32))?;
            self.ffn_down.matmul(k, gk, down, gate, Some(&*x_act), m)
        } else {
            self.ffn_down.matmul(k, gk, down, gate, None, m)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_ffn_gate_up(
        &self,
        k: &Kernels,
        gk: Option<&gk::GemmaK>,
        normed: &CudaSlice<f32>,
        act_h: Option<&CudaSlice<u8>>,
        m: u32,
        h: usize,
        inter: usize,
        gate: &mut CudaSlice<f32>,
        gate_up_tmp: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let iu = inter as u32;
        let i_n = m * iu;
        match &self.ffn {
            GemmaFfn::Fused(w_gu) => {
                w_gu.matmul(k, gk, gate_up_tmp, normed, act_h, m)?;
                k.gated_mlp_split(gate, gate_up_tmp, m, iu, 1, 0.0)?;
            }
            GemmaFfn::Split { gate: wg, up: wu } => {
                if let (GemmaWeight::Raw(wgr), GemmaWeight::Raw(wur)) = (wg, wu) {
                    if m == 1 && act_h.is_none() && !is_canon_repacked(wgr) && !is_canon_repacked(wur) {
                        k.ffn_gate_up_gguf(gate, &wgr.bytes, wgr.ty, &wur.bytes, wur.ty, normed, h as u32, iu, 1)?;
                        return Ok(());
                    }
                }
                wg.matmul(k, gk, gate, normed, act_h, m)?;
                wu.matmul(k, gk, gate_up_tmp, normed, act_h, m)?;
                k.gelu_tanh_inplace(gate, i_n)?;
                k.mul_assign(gate, gate_up_tmp, i_n)?;
            }
        }
        Ok(())
    }
}

struct SendCudaGraph(CudaGraph);
// SAFETY: `CUgraph` / `CUgraphExec` handles are owned by `GemmaBackend`'s `CudaContext` and
// launched exclusively via `&mut GemmaBackend` after binding `CudaStream`'s context to the thread.
unsafe impl Send for SendCudaGraph {}

enum GraphSlot {
    Warmed,
    Captured(SendCudaGraph),
    Disabled,
}

/// Persistent prefill scratch workspace (`t_n <= chunk_cap`), eliminating ~60 `cuMemAlloc`/`cuMemFree`
/// driver calls on every prefill sub-chunk!
struct GemmaPrefillWorkspace {
    cap: usize,
    ids: CudaSlice<u32>,
    cos_g: CudaSlice<f32>,
    sin_g: CudaSlice<f32>,
    cos_s: CudaSlice<f32>,
    sin_s: CudaSlice<f32>,
    slots: CudaSlice<u32>,
    btable: CudaSlice<u32>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    x_act: CudaSlice<u8>,
    qkv_tmp: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kbuf: CudaSlice<f32>,
    vbuf: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    o: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    /// ActQ8 output of the fused GeGLU `gate_up` GEMM (`[cap, imax/32]` blocks, raw path).
    ffn_act: CudaSlice<u8>,
    /// Split-ActQ8 activation scratch (`[cap, max_act_dim]` i8 + `[max_act_dim/64, cap_al, 2]` f32).
    a_qs: CudaSlice<u8>,
    a_scales: CudaSlice<f32>,
    /// Split-ActQ8 output of fused repacked GeGLU (`[cap, imax]` i8 + `[imax/64, cap_al, 2]` f32).
    ffn_qs: CudaSlice<u8>,
    ffn_scales: CudaSlice<f32>,
    pe: CudaSlice<f32>,
    ple_proj_full: CudaSlice<f32>,
    ple_tok_full: CudaSlice<f32>,
    ple_layers: Vec<CudaSlice<f32>>,
    // Reusable host staging buffers (zero multi-MiB alloc/free per prefill chunk).
    cos_g_h: Vec<f32>,
    sin_g_h: Vec<f32>,
    cos_s_h: Vec<f32>,
    sin_s_h: Vec<f32>,
    step_cos: Vec<f64>,
    step_sin: Vec<f64>,
    cur_cos: Vec<f64>,
    cur_sin: Vec<f64>,
}

impl GemmaPrefillWorkspace {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        s: &Arc<CudaStream>,
        cfg: &GemmaConfig,
        cap: usize,
        max_q_dim: usize,
        max_kv_dim: usize,
        imax: usize,
        max_act_dim: usize,
        no_ple: bool,
        has_ple_embd_gpu: bool,
        use_repack: bool,
    ) -> Result<Self> {
        let h = cfg.hidden;
        let np = cfg.n_ple;
        let nl = cfg.n_layers;
        let ple_n = if no_ple { 1 } else { cap * nl * np };
        let half_g = (cfg.head_dim_global / 2).max(1);
        let half_s = (cfg.head_dim_swa / 2).max(1);
        let max_half = half_g.max(half_s);
        let alloc_ple_layers = !no_ple && !has_ple_embd_gpu;
        let cap_al = (cap + 3) & !3;
        let raw_act_dim = if use_repack { 1 } else { cap * max_act_dim.div_ceil(32).max(1) * 40 };
        let raw_ffn_act = if use_repack { 1 } else { cap * imax.div_ceil(32).max(1) * 40 };
        let rp_a_dim = if use_repack { cap * max_act_dim } else { 1 };
        let rp_a_sc = if use_repack { (max_act_dim / 64).max(1) * cap_al * 2 } else { 1 };
        let rp_f_dim = if use_repack { cap * imax } else { 1 };
        let rp_f_sc = if use_repack { (imax / 64).max(1) * cap_al * 2 } else { 1 };
        Ok(Self {
            cap,
            ids: s.alloc_zeros::<u32>(cap)?,
            cos_g: s.alloc_zeros::<f32>(cap * half_g)?,
            sin_g: s.alloc_zeros::<f32>(cap * half_g)?,
            cos_s: s.alloc_zeros::<f32>(cap * half_s)?,
            sin_s: s.alloc_zeros::<f32>(cap * half_s)?,
            slots: s.alloc_zeros::<u32>(cap)?,
            btable: s.alloc_zeros::<u32>(16_384)?,
            x: s.alloc_zeros::<f32>(cap * h)?,
            normed: s.alloc_zeros::<f32>(cap * h)?,
            x_act: s.alloc_zeros::<u8>(raw_act_dim)?,
            qkv_tmp: s.alloc_zeros::<f32>(cap * (max_q_dim + 2 * max_kv_dim))?,
            q: s.alloc_zeros::<f32>(cap * max_q_dim)?,
            kbuf: s.alloc_zeros::<f32>(cap * max_kv_dim)?,
            vbuf: s.alloc_zeros::<f32>(cap * max_kv_dim)?,
            attn: s.alloc_zeros::<f32>(cap * max_q_dim)?,
            o: s.alloc_zeros::<f32>(cap * h)?,
            gate: s.alloc_zeros::<f32>(if use_repack { 1 } else { cap * imax })?,
            gate_up: s.alloc_zeros::<f32>(if use_repack { 1 } else { cap * 2 * imax })?,
            ffn_act: s.alloc_zeros::<u8>(raw_ffn_act)?,
            a_qs: s.alloc_zeros::<u8>(rp_a_dim)?,
            a_scales: s.alloc_zeros::<f32>(rp_a_sc)?,
            ffn_qs: s.alloc_zeros::<u8>(rp_f_dim)?,
            ffn_scales: s.alloc_zeros::<f32>(rp_f_sc)?,
            pe: s.alloc_zeros::<f32>(if no_ple { 1 } else { cap * np })?,
            ple_proj_full: s.alloc_zeros::<f32>(ple_n)?,
            ple_tok_full: s.alloc_zeros::<f32>(ple_n)?,
            ple_layers: if alloc_ple_layers {
                (0..nl).map(|_| Ok(s.alloc_zeros::<f32>(cap * np)?)).collect::<Result<Vec<_>>>()?
            } else {
                Vec::new()
            },
            cos_g_h: vec![0.0f32; cap * half_g],
            sin_g_h: vec![0.0f32; cap * half_g],
            cos_s_h: vec![0.0f32; cap * half_s],
            sin_s_h: vec![0.0f32; cap * half_s],
            step_cos: vec![0.0f64; max_half],
            step_sin: vec![0.0f64; max_half],
            cur_cos: vec![0.0f64; max_half],
            cur_sin: vec![0.0f64; max_half],
        })
    }
}

/// Persistent GPU scratch workspace sized for `m <= MAX_DECODE_BATCH` (`64`), eliminating
/// `60+` `cudaMalloc`/`cuMemFree` calls per decode step (`m = 1`, `m = K + 1`, and `m = B`).
struct GemmaDecodeWorkspace {
    ids: CudaSlice<u32>,
    cos_g: CudaSlice<f32>,
    sin_g: CudaSlice<f32>,
    cos_s: CudaSlice<f32>,
    sin_s: CudaSlice<f32>,
    slots: CudaSlice<u32>,
    seq_lens: CudaSlice<u32>,
    btable: CudaSlice<u32>,
    x: CudaSlice<f32>,
    last_x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    x_act: CudaSlice<u8>,
    qkv_tmp: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kbuf: CudaSlice<f32>,
    vbuf: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    o: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    /// Separate `m = 1` ActQ8 output buffer for fused `gemma_gemv_repacked_gated_m1` (avoids aliasing `x_act`).
    ffn_act: CudaSlice<u8>,
    down: CudaSlice<f32>,
    pe: CudaSlice<f32>,
    pe_proj: CudaSlice<f32>,
    ple_proj_full: CudaSlice<f32>,
    ple_tok_full: CudaSlice<f32>,
    ple_layers: Vec<CudaSlice<f32>>,
    moe_scratch: Option<GemmaMoeScratch>,
    logits_1: CudaSlice<f32>,
    logits_batch: CudaSlice<f32>,
    argmax_ids: CudaSlice<u32>,
    pinned: PinnedHostArena,
    // Key: `(b_run, bt_stride, all_fast_greedy)`.
    decode_graphs: std::collections::HashMap<(usize, usize, bool), GraphSlot>,
    // Reusable host staging buffers (zero per-step heap allocations in decode).
    tokens_pad_h: Vec<u32>,
    slots_pad_h: Vec<u32>,
    lens_pad_h: Vec<u32>,
    pos_pad_h: Vec<u32>,
    flat_bt_h: Vec<u32>,
    cos_g_h: Vec<f32>,
    sin_g_h: Vec<f32>,
    cos_s_h: Vec<f32>,
    sin_s_h: Vec<f32>,
    step_cos: Vec<f64>,
    step_sin: Vec<f64>,
    cur_cos: Vec<f64>,
    cur_sin: Vec<f64>,
    argmax_ids_h: Vec<u32>,
    /// Page-locked (not write-combined) landing buffer for full-logit rows (sampled decode):
    /// one DMA at full PCIe rate instead of a pageable `clone_dtoh` + a second host copy.
    logits_h: Option<cudarc::driver::PinnedHostSlice<f32>>,
    /// Device sampling buffers (lazily allocated on the first sampled decode step).
    samp: Option<SampleBufs>,
}

/// Per-step buffers of the exact device sampler (`sample_candidates_f32`).
struct SampleBufs {
    out: CudaSlice<f32>,
    inv_t: CudaSlice<f32>,
    seed: CudaSlice<u64>,
    out_h: Vec<f32>,
}

/// `TLLM_DEVICE_SAMPLE=0` keeps sampled decode on the full-logits host path.
fn device_sample_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_DEVICE_SAMPLE").is_ok_and(|v| v == "0"))
}

/// Minimum candidate prefix the device sampler gathers (`TLLM_DEVICE_SAMPLE_K`, default 128).
fn device_sample_kwant() -> u32 {
    static K: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("TLLM_DEVICE_SAMPLE_K").ok().and_then(|v| v.parse().ok()).unwrap_or(128).clamp(1, 256)
    })
}

impl GemmaDecodeWorkspace {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        cfg: &GemmaConfig,
        max_q_dim: usize,
        max_kv_dim: usize,
        imax: usize,
        max_act_dim: usize,
        has_ple_embd_gpu: bool,
        has_split_moe_gu: bool,
    ) -> Result<Self> {
        let b = MAX_DECODE_BATCH;
        let h = cfg.hidden;
        let np = cfg.n_ple;
        let nl = cfg.n_layers;
        let ple_dim = if np == 0 { 1 } else { b * np };
        let ple_full = if np == 0 { 1 } else { b * nl * np };
        let half_g = (cfg.head_dim_global / 2).max(1);
        let half_s = (cfg.head_dim_swa / 2).max(1);
        let max_half = half_g.max(half_s);
        let moe_scratch = if cfg.n_experts > 0 && cfg.n_experts_used > 0 && cfg.expert_intermediate > 0 {
            Some(GemmaMoeScratch::allocate(
                s,
                b,
                h,
                cfg.n_experts,
                cfg.n_experts_used,
                cfg.expert_intermediate,
                has_split_moe_gu,
            )?)
        } else {
            None
        };
        Ok(Self {
            ids: s.alloc_zeros::<u32>(b)?,
            cos_g: s.alloc_zeros::<f32>(b * half_g)?,
            sin_g: s.alloc_zeros::<f32>(b * half_g)?,
            cos_s: s.alloc_zeros::<f32>(b * half_s)?,
            sin_s: s.alloc_zeros::<f32>(b * half_s)?,
            slots: s.alloc_zeros::<u32>(b)?,
            seq_lens: s.alloc_zeros::<u32>(b)?,
            // Pre-sized for 64 sequences × 8192 blocks (`524,288 u32` = `2 MiB`, up to 131K ctx) so it never reallocates!
            btable: s.alloc_zeros::<u32>(b * GRAPH_MAX_BT_STRIDE)?,
            x: s.alloc_zeros::<f32>(b * h)?,
            last_x: s.alloc_zeros::<f32>(h)?,
            normed: s.alloc_zeros::<f32>(b * h)?,
            x_act: s.alloc_zeros::<u8>(b * max_act_dim.div_ceil(32).max(1) * 40)?,
            qkv_tmp: s.alloc_zeros::<f32>(b * (max_q_dim + 2 * max_kv_dim))?,
            q: s.alloc_zeros::<f32>(b * max_q_dim)?,
            kbuf: s.alloc_zeros::<f32>(b * max_kv_dim)?,
            vbuf: s.alloc_zeros::<f32>(b * max_kv_dim)?,
            attn: s.alloc_zeros::<f32>(b * max_q_dim)?,
            o: s.alloc_zeros::<f32>(b * h)?,
            gate: s.alloc_zeros::<f32>(b * imax)?,
            gate_up: s.alloc_zeros::<f32>(b * 2 * imax)?,
            ffn_act: s.alloc_zeros::<u8>(imax.div_ceil(32).max(1) * 40)?,
            down: s.alloc_zeros::<f32>(b * h)?,
            pe: s.alloc_zeros::<f32>(ple_dim)?,
            pe_proj: s.alloc_zeros::<f32>(b * h)?,
            ple_proj_full: s.alloc_zeros::<f32>(ple_full)?,
            ple_tok_full: s.alloc_zeros::<f32>(ple_full)?,
            ple_layers: if np == 0 || has_ple_embd_gpu {
                Vec::new()
            } else {
                (0..nl).map(|_| Ok(s.alloc_zeros::<f32>(b * np)?)).collect::<Result<Vec<_>>>()?
            },
            moe_scratch,
            logits_1: s.alloc_zeros::<f32>(cfg.vocab)?,
            logits_batch: s.alloc_zeros::<f32>(b * cfg.vocab)?,
            argmax_ids: s.alloc_zeros::<u32>(b)?,
            // Room for ~2.5 un-synced 8192-token prefill chunks of RoPE tables + ids / slots
            // before the ring has to wait for the GPU to drain a previous lap.
            pinned: PinnedHostArena::with_capacity(ctx, 64 << 20),
            decode_graphs: std::collections::HashMap::new(),
            tokens_pad_h: vec![0u32; b],
            slots_pad_h: vec![0u32; b],
            lens_pad_h: vec![0u32; b],
            pos_pad_h: vec![0u32; b],
            flat_bt_h: Vec::with_capacity(b * 256),
            cos_g_h: vec![0.0f32; b * half_g],
            sin_g_h: vec![0.0f32; b * half_g],
            cos_s_h: vec![0.0f32; b * half_s],
            sin_s_h: vec![0.0f32; b * half_s],
            step_cos: vec![0.0f64; max_half],
            step_sin: vec![0.0f64; max_half],
            cur_cos: vec![0.0f64; max_half],
            cur_sin: vec![0.0f64; max_half],
            argmax_ids_h: vec![0u32; b],
            logits_h: None,
            samp: None,
        })
    }
}

/// Loaded Gemma 4 model, bound to one GPU (supports all GGUF quantizations + mixed UD-*).
pub struct GemmaBackend {
    cfg: GemmaConfig,
    ctx: Arc<CudaContext>,
    k: Kernels,
    s: Arc<CudaStream>,
    is_capturable: bool,
    cuda_graphs: bool,
    cuda_graph_max_bs: usize,
    prefill_chunk: usize,
    layers: Vec<LayerWeights>,
    output_norm: CudaSlice<f32>,
    token_embd_gpu: QuantWeight, // [vocab, hidden] for GPU gather & tied/untied LM head
    output_gpu: Option<QuantWeight>,
    ple_proj_w_gpu: Option<GemmaWeight>, // per_layer_model_proj, uploaded once when n_ple > 0
    ple_token_embd_gpu: Option<QuantWeight>, // per_layer_token_embd on GPU for zero-stall gather
    pn_gpu: Option<CudaSlice<f32>>,      // per_layer_proj_norm / √2 on GPU when n_ple > 0
    ones_hd: CudaSlice<f32>,             // [1.0; hd_max] on GPU
    rope_freqs: Option<Vec<f32>>,        // cached global proportional-RoPE factors
    inv_freqs_global: Vec<f64>,          // precomputed global NEOX RoPE inverse frequencies
    inv_freqs_swa: Vec<f64>,             // precomputed SWA NEOX RoPE inverse frequencies
    skip_greedy_softcap: bool,           // skip monotonic softcap before greedy argmax
    no_ple: bool,
    has_moe: bool,
    has_tiered_moe: bool,
    i8moe: Option<Arc<crate::w4_marlin::I8MoeKernels>>,
    max_q_dim: usize,
    max_kv_dim: usize,
    max_act_dim: usize,
    ws: GemmaDecodeWorkspace,
    prefill_ws: Option<GemmaPrefillWorkspace>,
    // host-side tables (mmap kept alive) for fallback / multimodal prefill:
    g: Gguf,
    per_layer_proj_norm: Vec<f32>, // [n_ple]
    max_context: usize,
    // Persistent KV cache per sequence for incremental decode (standalone examples / bench).
    caches: std::collections::HashMap<tllm_core::kv::SeqId, KvCache>,
    // Optional GPU PagedKvPool (`F16` / `BF16` / `FP8_E4M3`) for multi-user serving + prefix caching!
    paged_kv: Option<PagedKvPool>,
    fallback_tables: std::collections::HashMap<tllm_core::kv::SeqId, Vec<u32>>,
    next_fallback_block: u32,
    vision: Option<crate::gemma_vision::VisionTower>,
    /// Gemma-only kernels (FlashInfer-style decode attention); `None` = shared kernels.
    gk: Option<gk::GemmaK>,
    canon: Option<Arc<crate::w4_marlin::CanonicalLinear>>,
}

/// Dequantize `n` values of any GGUF row from raw bytes (host helper for PLE table).
fn dequant_any_row(ty: GgmlType, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let mut out = vec![0f32; n];
    tllm_core::ops::dequant_gguf_row(ty, bytes, &mut out)?;
    Ok(out)
}

/// `y = x · Wᵀ`, routed to the split-K small-batch W8A8 GEMM ([`gk::GemmaK::w8a8_sk`]) for `Q8_0`
/// weights at `TLLM_GEMMA_SK_MIN (default 12) <= m <= 64` with a pre-quantized activation,
/// else the shared dispatcher ([`QuantWeight::matmul`]).
fn qmm(
    k: &Kernels,
    gk: Option<&gk::GemmaK>,
    w: &QuantWeight,
    y: &mut CudaSlice<f32>,
    x: &CudaSlice<f32>,
    act: Option<&CudaSlice<u8>>,
    m: u32,
) -> Result<()> {
    if let Some(c) = gk.and_then(|g| g.canon()) {
        if c.try_matmul(k, w, y, x, act, m)? {
            return Ok(());
        }
    }
    static SK_MIN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let sk_min =
        *SK_MIN.get_or_init(|| std::env::var("TLLM_GEMMA_SK_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(12));
    if let (Some(g), Some(a)) = (gk, act) {
        if !is_canon_repacked(w)
            && w.ty == GgmlType::Q8_0
            && m >= sk_min.max(2)
            && m <= 64
            && g.w8a8_sk(y, &w.bytes, a, m, w.n_in as u32, w.n_out as u32)?
        {
            return Ok(());
        }
    }
    w.matmul(k, y, x, act, m)
}

/// Decode QKV through the fused epilogue ([`gk::GemmaK::qkv_post`]): projection (fused `[q|k|v]`
/// rows read in place, no `split3_rows`), then one launch for q/k/v RMSNorm + RoPE + KV write.
#[allow(clippy::too_many_arguments)]
fn qkv_fused_decode(
    k: &Kernels,
    gk: Option<&gk::GemmaK>,
    g: &gk::GemmaK,
    s: &CudaStream,
    lw: &LayerWeights,
    il: usize,
    kv_pool: &PagedKvPool,
    normed: &CudaSlice<f32>,
    act_h: Option<&CudaSlice<u8>>,
    qkv_tmp: &mut CudaSlice<f32>,
    q: &mut CudaSlice<f32>,
    kbuf: &mut CudaSlice<f32>,
    vbuf: &mut CudaSlice<f32>,
    slots: &CudaSlice<u32>,
    cos: &CudaSlice<f32>,
    sin: &CudaSlice<f32>,
    m: u32,
    hd: usize,
    own_kv: bool,
    eps: f32,
) -> Result<()> {
    let q_dim = lw.n_q_heads * hd;
    let kv_dim = lw.n_kv_heads * hd;
    let (sq, sk, sv, st_q, st_kv) = match &lw.qkv {
        GemmaQkv::Fused(w) => {
            w.matmul(k, gk, qkv_tmp, normed, act_h, m)?;
            let base = dev_addr(s, qkv_tmp);
            let st = q_dim + 2 * kv_dim;
            (base, base + (q_dim * 4) as u64, base + ((q_dim + kv_dim) * 4) as u64, st, st)
        }
        GemmaQkv::FusedQk { wqk, wv } => {
            wqk.matmul(k, gk, qkv_tmp, normed, act_h, m)?;
            match wv {
                None => {
                    // Shared K/V projection (`use_alternative_attention`): V reads un-normed K directly!
                    let base = dev_addr(s, qkv_tmp);
                    let st = q_dim + kv_dim;
                    (base, base + (q_dim * 4) as u64, base + (q_dim * 4) as u64, st, st)
                }
                Some(wv_w) if m == 1 => {
                    // At m == 1, token offset t == 0 so `stride_kv` is multiplied by 0: zero split copy!
                    if own_kv {
                        wv_w.matmul(k, gk, vbuf, normed, act_h, 1)?;
                    }
                    let base = dev_addr(s, qkv_tmp);
                    (base, base + (q_dim * 4) as u64, dev_addr(s, vbuf), q_dim + kv_dim, kv_dim)
                }
                Some(wv_w) => {
                    k.split2_rows(q, kbuf, qkv_tmp, m, q_dim as u32, kv_dim as u32)?;
                    if own_kv {
                        wv_w.matmul(k, gk, vbuf, normed, act_h, m)?;
                    }
                    (dev_addr(s, q), dev_addr(s, kbuf), dev_addr(s, vbuf), q_dim, kv_dim)
                }
            }
        }
        GemmaQkv::Split { wq, wk, wv } => {
            wq.matmul(k, gk, q, normed, act_h, m)?;
            if own_kv {
                wk.as_ref().unwrap().matmul(k, gk, kbuf, normed, act_h, m)?;
                if let Some(wv_w) = wv {
                    wv_w.matmul(k, gk, vbuf, normed, act_h, m)?;
                    (dev_addr(s, q), dev_addr(s, kbuf), dev_addr(s, vbuf), q_dim, kv_dim)
                } else {
                    (dev_addr(s, q), dev_addr(s, kbuf), dev_addr(s, kbuf), q_dim, kv_dim)
                }
            } else {
                (dev_addr(s, q), dev_addr(s, kbuf), dev_addr(s, vbuf), q_dim, kv_dim)
            }
        }
    };
    let (kp, vp) = if own_kv { (dev_addr(s, &kv_pool.k_pools[il]), dev_addr(s, &kv_pool.v_pools[il])) } else { (0, 0) };
    g.qkv_post(
        q,
        kp,
        vp,
        sq,
        sk,
        sv,
        st_q as u32,
        st_kv as u32,
        &lw.q_norm,
        lw.k_norm.as_ref(),
        cos,
        sin,
        slots,
        m,
        lw.n_q_heads as u32,
        lw.n_kv_heads as u32,
        own_kv,
        hd,
        eps,
        kv_pool.dtype.code(),
    )
}

/// Paged decode attention: the Gemma FlashInfer-style kernel when loaded and the geometry fits
/// (`TLLM_GEMMA_ATTN=0` disables), else the shared [`Kernels::paged_attn_decode`].
/// Like `decode_attn`, but when `out_act` is `Some` and the fused split-KV `ActQ8` reduce
/// kernel is active (`n_splits > 1`), writes 40-byte `ActQ8` blocks directly to `out_act` and
/// returns `Ok(true)` (skipping `out` write/read and the separate quantize launch).
#[allow(clippy::too_many_arguments)]
fn paged_decode_maybe_act(
    k: &Kernels,
    gk: Option<&gk::GemmaK>,
    out: &mut CudaSlice<f32>,
    out_act: Option<&mut CudaSlice<u8>>,
    q: &CudaSlice<f32>,
    k_pool: &CudaSlice<u8>,
    v_pool: &CudaSlice<u8>,
    block_tables: &CudaSlice<u32>,
    seq_lens: &CudaSlice<u32>,
    batch: u32,
    max_blocks_per_seq: u32,
    block_size: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    window: u32,
    softcap: f32,
    kv_dtype: u32,
) -> Result<bool> {
    if let Some(g) = gk.filter(|g| g.decode_attn_ok(n_q_heads, n_kv_heads, head_dim)) {
        return g.decode_attn_maybe_act(
            out,
            out_act,
            q,
            k_pool,
            v_pool,
            block_tables,
            seq_lens,
            batch,
            max_blocks_per_seq,
            block_size,
            n_q_heads,
            n_kv_heads,
            head_dim,
            scale,
            window,
            softcap,
            kv_dtype,
        );
    }
    k.paged_attn_decode(
        out,
        q,
        k_pool,
        v_pool,
        block_tables,
        seq_lens,
        batch,
        max_blocks_per_seq,
        block_size,
        n_q_heads,
        n_kv_heads,
        head_dim,
        scale,
        window,
        softcap,
        kv_dtype,
    )?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
/// `TLLM_GEMMA_PROF=1|2|3`: per-section GPU time (synchronizing, so only for diagnosis).
/// Standard (`1`/`2`): 0 embed+PLE, 1 qkv+rope+kv-write, 2 attention, 3 o-proj, 4 FFN, 5 PLE, 6 head.
/// Detailed prefill (`3`): also splits `attn` into `attn_swa` (2) + `attn_glob` (7), `ffn` into
/// `ffn_gu` (4) + `ffn_dn` (8) + `ffn_norm` (9), `o` into `wo_gemm` (3) + `wo_norm` (10), and `qkv` into `qkv_gemm` (1) + `qkv_post` (11).
struct SecProf {
    on: bool,
    detail: bool,
    t: std::time::Instant,
    acc: [f64; 12],
    steps: u64,
    b_sum: u64,
    label: &'static str,
    every: u64,
}

impl SecProf {
    fn new() -> Self {
        Self::labeled("gemma-prof avgB", 50)
    }
    fn labeled(label: &'static str, every: u64) -> Self {
        let mode = std::env::var("TLLM_GEMMA_PROF").ok();
        let on = mode.as_deref().is_some_and(|v| v == "1" || v == "2" || v == "3");
        let detail = mode.as_deref() == Some("3");
        Self {
            on,
            detail,
            t: std::time::Instant::now(),
            acc: [0.0; 12],
            steps: 0,
            b_sum: 0,
            label,
            every: std::env::var("TLLM_GEMMA_PROF_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(every),
        }
    }
    fn mark(&mut self, s: &Arc<CudaStream>, sec: usize) {
        if self.on {
            let _ = s.synchronize();
            self.acc[sec] += self.t.elapsed().as_secs_f64() * 1e3;
            self.t = std::time::Instant::now();
        }
    }
    fn start(&mut self, s: &Arc<CudaStream>) {
        if self.on {
            let _ = s.synchronize();
            self.t = std::time::Instant::now();
        }
    }
    fn end_step(&mut self, b: usize) {
        if !self.on {
            return;
        }
        self.steps += 1;
        self.b_sum += b as u64;
        if self.steps.is_multiple_of(self.every) {
            let n = self.steps as f64;
            let a = self.acc;
            let line = if self.detail {
                format!(
                    "{}={:.1} ms: embed+ple {:.2} qkv_mm {:.2} qkv_post {:.2} attn_swa {:.2} attn_glob {:.2} wo_mm {:.2} wo_norm {:.2} ffn_gu {:.2} ffn_dn {:.2} ffn_norm {:.2} ple {:.2} head {:.2}",
                    self.label,
                    self.b_sum as f64 / n,
                    a[0] / n,
                    a[1] / n,
                    a[11] / n,
                    a[2] / n,
                    a[7] / n,
                    a[3] / n,
                    a[10] / n,
                    a[4] / n,
                    a[8] / n,
                    a[9] / n,
                    a[5] / n,
                    a[6] / n
                )
            } else {
                format!(
                    "{}={:.1} ms/step: embed+ple {:.2} qkv {:.2} attn {:.2} o {:.2} ffn {:.2} ple {:.2} head {:.2}",
                    self.label,
                    self.b_sum as f64 / n,
                    a[0] / n,
                    a[1] / n,
                    a[2] / n,
                    a[3] / n,
                    a[4] / n,
                    a[5] / n,
                    a[6] / n
                )
            };
            // `TLLM_GEMMA_PROF=2|3` also prints to stderr (benches without a tracing subscriber).
            if std::env::var("TLLM_GEMMA_PROF").is_ok_and(|v| v == "2" || v == "3") {
                eprintln!("{line}");
            }
            tracing::info!("{line}");
            *self = Self::labeled(self.label, self.every);
        }
    }
}

thread_local! {
    static GEMMA_PROF: std::cell::RefCell<SecProf> = std::cell::RefCell::new(SecProf::new());
    static GEMMA_PREFILL_PROF: std::cell::RefCell<SecProf> =
        std::cell::RefCell::new(SecProf::labeled("gemma-prefill-prof tokens", 8));
}

/// Load one 3-D expert weight tensor `[n_in, n_out, n_experts]` into a GPU-resident
/// [`crate::unified_moe::UnifiedI8Matrix`], repacking expert-by-expert via `tmp`.
fn load_gemma_resident_i8_matrix(
    g: &Gguf,
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    name: &str,
    tmp: &mut CudaSlice<u8>,
) -> Result<crate::unified_moe::UnifiedI8Matrix> {
    let t = g.tensor(name)?;
    anyhow::ensure!(t.dims.len() == 3, "{name}: expected 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    anyhow::ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    let mut kind = crate::w4_marlin::I8tcKind::Q8_0;
    let mut weights = Vec::with_capacity(n_exp);
    let mut global_indices = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        s.memcpy_htod(&raw[e * per..(e + 1) * per], &mut tmp.slice_mut(0..per))?;
        let w = w4k.repack_i8tc(s, tmp, t.ty, n_in, n_out)?;
        kind = w.kind;
        weights.push(w);
        global_indices.push(e);
    }
    s.synchronize()?;
    crate::unified_moe::UnifiedI8Matrix::from_resident(s, kind, n_in, n_out, n_exp, weights, &global_indices)
}

/// Load one 3-D expert weight tensor `[n_in, n_out, n_experts]` into a tiered
/// [`crate::unified_moe::UnifiedI8Matrix`] backed by pinned host RAM + `n_slots` VRAM slots.
fn load_gemma_tiered_i8_matrix(
    g: &Gguf,
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    w4k: &Arc<crate::w4_marlin::W4MarlinKernels>,
    name: &str,
    n_slots: usize,
    tmp: &mut CudaSlice<u8>,
) -> Result<crate::unified_moe::UnifiedI8Matrix> {
    let t = g.tensor(name)?;
    anyhow::ensure!(t.dims.len() == 3, "{name}: expected 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    anyhow::ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    let (kind, b0, b1, b2) = crate::w4_marlin::W4MarlinKernels::i8tc_plane_bytes(t.ty, n_in, n_out)?;
    if matches!(
        t.ty,
        GgmlType::IQ1S
            | GgmlType::IQ1M
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::Q2K
            | GgmlType::Q4K
    ) && per <= b0 + b1 + b2
    {
        let mut raw_host = crate::unified_moe::PinnedPlane::zeros(n_exp * per);
        raw_host.slice_mut(0, n_exp * per).copy_from_slice(&raw[..n_exp * per]);
        let h2d = ctx.new_stream()?;
        return crate::unified_moe::UnifiedI8Matrix::from_tiered_native_pinned_sharded(
            s,
            h2d,
            Arc::clone(w4k),
            t.ty,
            n_in,
            n_out,
            n_exp,
            0,
            n_exp,
            n_slots,
            raw_host,
        );
    }
    let mut hp0 = crate::unified_moe::PinnedPlane::zeros(n_exp * b0);
    let mut hp1 = crate::unified_moe::PinnedPlane::zeros(n_exp * b1);
    let mut hp2 = (b2 > 0).then(|| crate::unified_moe::PinnedPlane::zeros(n_exp * b2));
    for e in 0..n_exp {
        s.memcpy_htod(&raw[e * per..(e + 1) * per], &mut tmp.slice_mut(0..per))?;
        let w = w4k.repack_i8tc(s, tmp, t.ty, n_in, n_out)?;
        if b0 > 0 {
            s.memcpy_dtoh(&w.p0.slice(0..b0), hp0.slice_mut(e * b0, b0))?;
        }
        if b1 > 0 {
            s.memcpy_dtoh(&w.p1.slice(0..b1), hp1.slice_mut(e * b1, b1))?;
        }
        if let (Some(p2_dev), Some(p2_host)) = (w.p2.as_ref(), hp2.as_mut()) {
            if b2 > 0 {
                s.memcpy_dtoh(&p2_dev.slice(0..b2), p2_host.slice_mut(e * b2, b2))?;
            }
        }
    }
    s.synchronize()?;
    crate::unified_moe::UnifiedI8Matrix::from_tiered_pinned_sharded(
        ctx, s, kind, n_in, n_out, n_exp, 0, n_exp, n_slots, hp0, hp1, hp2, b0, b1, b2,
    )
}

/// Execute the Gemma 4 MoE parallel branch (`gemma4.cpp` lines 318-378) and combine it into
/// `dense_out` (which already holds the un-normed dense FFN output):
///   `dense_out = rms_norm(dense_out, post_ffw_norm_1) + rms_norm(routed_moe(attn_out), post_ffw_norm_2)`
/// Caller then applies the outer `post_ffw_norm` + residual add `x += ...` identically to dense layers.
#[allow(clippy::too_many_arguments)]
fn run_gemma_moe_ffn(
    s: &Arc<CudaStream>,
    k: &Kernels,
    gk: Option<&gk::GemmaK>,
    i8moe: Option<&crate::w4_marlin::I8MoeKernels>,
    moe: &GemmaMoeLayer,
    msc: &mut GemmaMoeScratch,
    attn_out: &CudaSlice<f32>,
    dense_out: &mut CudaSlice<f32>,
    m: u32,
    h: usize,
    n_experts: usize,
    top_k: usize,
    eps: f32,
) -> Result<()> {
    let i8m = i8moe.context("Gemma 4 MoE requires I8MoeKernels (sm_80+)")?;
    let rows = m as usize;
    let hu = h as u32;
    let n_pairs = rows * top_k;
    if rows > msc.max_rows {
        *msc = GemmaMoeScratch::allocate(s, rows, h, n_experts, top_k, moe.n_ff_exp, !moe.merged_gate_up)?;
    }

    // 1. Dense (shared) FFN branch post-norm (`post_ffw_norm_1`).
    k.rms_norm_inplace(dense_out, &moe.post_ffw_norm_1, eps, m, hu)?;

    // 2. Router operates on `attn_out`: `logits = ffn_gate_inp @ (rms_norm(attn_out) / sqrt(H) * ffn_gate_inp.scale)`.
    if moe.router.uses_act_q8_m(m) && h.is_multiple_of(32) {
        k.rms_norm_quantize_q8(&mut msc.moe_act_in, None, attn_out, &moe.router_scale_eff, eps, m, hu)?;
        moe.router.matmul(k, gk, &mut msc.router_logits, &msc.router_norm, Some(&msc.moe_act_in), m)?;
    } else {
        k.rms_norm(&mut msc.router_norm, attn_out, &moe.router_scale_eff, eps, m, hu)?;
        moe.router.matmul(k, gk, &mut msc.router_logits, &msc.router_norm, None, m)?;
    }
    k.moe_route_topk(
        &mut msc.top_ids,
        &mut msc.top_weights,
        &msc.router_logits,
        None,
        m,
        n_experts as u32,
        top_k as u32,
        false, // Gemma 4 uses SOFTMAX gating
        true,  // normalized top-k weights
        false,
        1.0,
    )?;

    // Fold per-expert `ffn_down_exps.scale` into `top_weights` (linearly equivalent to scaling down output!).
    if let Some(ds) = moe.down_exps_scale.as_ref() {
        if let Some(g) = gk.filter(|g| g.has_moe_scale_weights()) {
            g.moe_scale_weights(&mut msc.top_weights, &msc.top_ids, ds, n_pairs as u32, n_experts as u32)?;
        } else if let Some(ds_h) = moe.down_exps_scale_host.as_deref() {
            let ids_h = s.clone_dtoh(&msc.top_ids.slice(0..n_pairs))?;
            let mut wts_h = s.clone_dtoh(&msc.top_weights.slice(0..n_pairs))?;
            for (w, &eid) in wts_h.iter_mut().zip(ids_h.iter()) {
                if let Some(&sc) = ds_h.get(eid as usize) {
                    *w *= sc;
                }
            }
            s.memcpy_htod(&wts_h, &mut msc.top_weights.slice_mut(0..n_pairs))?;
        }
    }

    // 3. Routed expert FFN input: `pre_ffw_norm_2(attn_out)` quantized to ActQ8.
    k.rms_norm_quantize_q8(&mut msc.moe_act_in, None, attn_out, &moe.pre_ffw_norm_2, eps, m, hu)?;
    s.memset_zeros(&mut msc.moe_out.slice_mut(0..rows * h))?;

    let mut um = moe.unified.borrow_mut();
    let active_eids: Vec<usize> = if um.is_resident() {
        Vec::new()
    } else {
        s.clone_dtoh(&msc.top_ids.slice(0..n_pairs))?.into_iter().map(|e| e as usize).collect()
    };
    let n_ff = moe.n_ff_exp;
    let merged = moe.merged_gate_up;
    um.run_waves(s, &active_eids, &[], |um_ref, _plan| {
        let max_tiles = if rows == 1 {
            0
        } else {
            i8m.sort_pairs(s, &mut msc.order, &mut msc.tiles, &mut msc.ntiles, &msc.top_ids, n_experts, n_pairs)?
        };
        if merged {
            um_ref.up.launch(
                i8m,
                s,
                rows,
                &mut msc.moe_mid,
                &msc.moe_act_in,
                &msc.top_ids,
                &msc.tiles,
                &msc.ntiles,
                &msc.order,
                None,
                top_k,
                max_tiles,
                false,
                false,
            )?;
            k.gated_mlp_split_quant_q8(&mut msc.moe_act_mid, None, &msc.moe_mid, n_pairs as u32, n_ff as u32, 1, 0.0)?;
        } else {
            let gate = um_ref.gate.as_ref().context("Gemma 4 split MoE missing gate matrix")?;
            gate.launch(
                i8m,
                s,
                rows,
                &mut msc.moe_mid,
                &msc.moe_act_in,
                &msc.top_ids,
                &msc.tiles,
                &msc.ntiles,
                &msc.order,
                None,
                top_k,
                max_tiles,
                false,
                false,
            )?;
            um_ref.up.launch(
                i8m,
                s,
                rows,
                &mut msc.moe_up,
                &msc.moe_act_in,
                &msc.top_ids,
                &msc.tiles,
                &msc.ntiles,
                &msc.order,
                None,
                top_k,
                max_tiles,
                false,
                false,
            )?;
            let tot = (n_pairs * n_ff) as u32;
            k.gelu_tanh_inplace(&mut msc.moe_mid, tot)?;
            k.mul_assign(&mut msc.moe_mid, &msc.moe_up, tot)?;
            k.quantize_act_q8(&mut msc.moe_act_mid, &msc.moe_mid, (n_pairs * (n_ff / 32)) as u32)?;
        }
        um_ref.down.launch(
            i8m,
            s,
            rows,
            &mut msc.moe_out,
            &msc.moe_act_mid,
            &msc.top_ids,
            &msc.tiles,
            &msc.ntiles,
            &msc.order,
            Some(&msc.top_weights),
            top_k,
            max_tiles,
            true,
            true,
        )?;
        Ok(())
    })?;

    // 4. Routed MoE branch post-norm (`post_ffw_norm_2`) + sum with dense branch.
    k.rms_norm_inplace(&mut msc.moe_out, &moe.post_ffw_norm_2, eps, m, hu)?;
    k.add_assign(dense_out, &msc.moe_out, m * hu)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_ple_layer_impl(
    k: &Kernels,
    gk: Option<&gk::GemmaK>,
    lw: &LayerWeights,
    x: &mut CudaSlice<f32>,
    ple_tok: &CudaSlice<f32>,
    pe: &mut CudaSlice<f32>,
    pe_proj: &mut CudaSlice<f32>,
    mut x_act: Option<&mut CudaSlice<u8>>,
    m: u32,
    h: usize,
    n_ple: usize,
    eps: f32,
    x_pre_quant: bool,
    defer_add: bool,
    skip_post_norm: bool,
) -> Result<()> {
    let (Some(ple_inp_gate), Some(ple_proj), Some(ple_post_norm)) =
        (lw.ple_inp_gate.as_ref(), lw.ple_proj.as_ref(), lw.ple_post_norm.as_ref())
    else {
        return Ok(());
    };
    let hu = h as u32;
    let npu = n_ple as u32;
    if m == 1 {
        if let (Some(ig_f), Some(pr_f)) = (&lw.ple_inp_gate_f32, &lw.ple_proj_f32) {
            k.ple_gate(pe, ig_f, x, ple_tok, hu, npu)?;
            k.gemv_f32(pe_proj, pr_f, pe, npu, hu)?;
            if !defer_add {
                k.rms_norm_add(x, pe_proj, ple_post_norm, eps, hu)?;
            }
            return Ok(());
        }
        // Wave 12A fast path: 128-CTA fused `ple_gate_mul_m1` + SMEM-quantizing 2-row/warp `ple_proj_m1`!
        if let (Some(ig_rp), Some(pr_rp), Some(g), Some(act)) =
            (ple_inp_gate.as_repacked(), ple_proj.as_repacked(), gk, x_act.as_deref_mut())
        {
            if h.is_multiple_of(32) && n_ple.is_multiple_of(32) && n_ple <= 1024 && g.has_ple_m1() {
                if !x_pre_quant {
                    k.quantize_act_q8(act, x, (h / 32) as u32)?;
                }
                g.ple_gate_mul_m1(pe, ig_rp, act, ple_tok)?;
                g.ple_proj_m1(pe_proj, pr_rp, pe)?;
                if !defer_add {
                    k.rms_norm_add(x, pe_proj, ple_post_norm, eps, hu)?;
                }
                return Ok(());
            }
        }
        if let Some(act) = x_act.as_deref_mut() {
            if ple_inp_gate.uses_dp4a() && h.is_multiple_of(32) {
                if !x_pre_quant {
                    k.quantize_act_q8(act, x, (h / 32) as u32)?;
                }
                ple_inp_gate.matmul(k, gk, pe, x, Some(act), 1)?;
            } else {
                ple_inp_gate.matmul(k, gk, pe, x, None, 1)?;
            }
        } else {
            ple_inp_gate.matmul(k, gk, pe, x, None, 1)?;
        }
        if let Some(act) = x_act {
            if ple_proj.uses_dp4a() && n_ple.is_multiple_of(32) {
                if let Some(g) = gk.filter(|g| g.gelu_mul_quant_q8_ok()) {
                    g.gelu_mul_quant_q8(act, pe, ple_tok, (n_ple / 32) as u32)?;
                } else {
                    k.gelu_tanh_inplace(pe, npu)?;
                    k.mul_assign(pe, ple_tok, npu)?;
                    k.quantize_act_q8(act, pe, (n_ple / 32) as u32)?;
                }
                ple_proj.matmul(k, gk, pe_proj, pe, Some(act), 1)?;
            } else {
                k.gelu_tanh_inplace(pe, npu)?;
                k.mul_assign(pe, ple_tok, npu)?;
                ple_proj.matmul(k, gk, pe_proj, pe, None, 1)?;
            }
        } else {
            k.gelu_tanh_inplace(pe, npu)?;
            k.mul_assign(pe, ple_tok, npu)?;
            ple_proj.matmul(k, gk, pe_proj, pe, None, 1)?;
        }
        if !defer_add {
            k.rms_norm_add(x, pe_proj, ple_post_norm, eps, hu)?;
        }
        return Ok(());
    }
    let t_n = m as usize;
    if let Some(act) = x_act.as_deref_mut() {
        if ple_inp_gate.uses_dp4a() && h.is_multiple_of(32) {
            if !x_pre_quant {
                k.quantize_act_q8(act, x, m * (hu / 32))?;
            }
            ple_inp_gate.matmul(k, gk, pe, x, Some(&*act), m)?;
        } else {
            ple_inp_gate.matmul(k, gk, pe, x, None, m)?;
        }
    } else {
        ple_inp_gate.matmul(k, gk, pe, x, None, m)?;
    }
    if let Some(act) = x_act {
        if ple_proj.uses_dp4a() && n_ple.is_multiple_of(32) {
            if let Some(g) = gk.filter(|g| g.gelu_mul_quant_q8_ok()) {
                g.gelu_mul_quant_q8(act, pe, ple_tok, m * (npu / 32))?;
            } else {
                k.gelu_tanh_inplace(pe, (t_n * n_ple) as u32)?;
                k.mul_assign(pe, ple_tok, (t_n * n_ple) as u32)?;
                k.quantize_act_q8(act, pe, m * (npu / 32))?;
            }
            ple_proj.matmul(k, gk, pe_proj, pe, Some(&*act), m)?;
        } else {
            k.gelu_tanh_inplace(pe, (t_n * n_ple) as u32)?;
            k.mul_assign(pe, ple_tok, (t_n * n_ple) as u32)?;
            ple_proj.matmul(k, gk, pe_proj, pe, None, m)?;
        }
    } else {
        k.gelu_tanh_inplace(pe, (t_n * n_ple) as u32)?;
        k.mul_assign(pe, ple_tok, (t_n * n_ple) as u32)?;
        ple_proj.matmul(k, gk, pe_proj, pe, None, m)?;
    }
    if !skip_post_norm {
        k.rms_norm_inplace(pe_proj, ple_post_norm, eps, m, hu)?;
    }
    if !defer_add {
        k.add_assign(x, pe_proj, (t_n * h) as u32)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_ple_layer(
    k: &Kernels,
    gk: Option<&gk::GemmaK>,
    lw: &LayerWeights,
    x: &mut CudaSlice<f32>,
    ple_tok: &CudaSlice<f32>,
    pe: &mut CudaSlice<f32>,
    pe_proj: &mut CudaSlice<f32>,
    x_act: Option<&mut CudaSlice<u8>>,
    m: u32,
    h: usize,
    n_ple: usize,
    eps: f32,
) -> Result<()> {
    run_ple_layer_impl(k, gk, lw, x, ple_tok, pe, pe_proj, x_act, m, h, n_ple, eps, false, false, false)
}

#[allow(clippy::too_many_arguments)]
fn run_ple_layer_from_src(
    s: &Arc<CudaStream>,
    k: &Kernels,
    gk: Option<&gk::GemmaK>,
    lw: &LayerWeights,
    il: usize,
    ple_src: PleSource,
    ple_proj_full: &CudaSlice<f32>,
    ple_tok_full: &CudaSlice<f32>,
    ple_layers: &[CudaSlice<f32>],
    x: &mut CudaSlice<f32>,
    pe: &mut CudaSlice<f32>,
    pe_proj: &mut CudaSlice<f32>,
    x_act: Option<&mut CudaSlice<u8>>,
    m: u32,
    h: usize,
    n_ple: usize,
    eps: f32,
    x_pre_quant: bool,
    defer_add: bool,
    skip_post_norm: bool,
) -> Result<()> {
    let len = (m as usize) * n_ple;
    match ple_src {
        PleSource::Proj => with_device_subslice(s, ple_proj_full, il * n_ple, n_ple, |ple_tok| {
            run_ple_layer_impl(
                k,
                gk,
                lw,
                x,
                ple_tok,
                pe,
                pe_proj,
                x_act,
                m,
                h,
                n_ple,
                eps,
                x_pre_quant,
                defer_add,
                skip_post_norm,
            )
        }),
        PleSource::Tok => with_device_subslice(s, ple_tok_full, il * len, len, |ple_tok| {
            run_ple_layer_impl(
                k,
                gk,
                lw,
                x,
                ple_tok,
                pe,
                pe_proj,
                x_act,
                m,
                h,
                n_ple,
                eps,
                x_pre_quant,
                defer_add,
                skip_post_norm,
            )
        }),
        PleSource::Layers => run_ple_layer_impl(
            k,
            gk,
            lw,
            x,
            &ple_layers[il],
            pe,
            pe_proj,
            x_act,
            m,
            h,
            n_ple,
            eps,
            x_pre_quant,
            defer_add,
            skip_post_norm,
        ),
    }
}

/// Fast repacked PLE layer for prefill (`m > 64`): expects caller to have already quantized `x`
/// into `(a_qs, a_scales)` (fused with `post_ffw_norm + add`!), fuses `gelu_tanh(pe) * ple_tok`
/// directly into Split-ActQ8, and when `skip_post_norm` is true, lets caller fuse
/// `ple_post_norm(pe_proj) + add(x) + next_attn_norm`!
#[allow(clippy::too_many_arguments)]
fn run_ple_layer_repacked_from_src(
    s: &Arc<CudaStream>,
    k: &Kernels,
    g: &gk::GemmaK,
    lw: &LayerWeights,
    il: usize,
    ple_src: PleSource,
    ple_proj_full: &CudaSlice<f32>,
    ple_tok_full: &CudaSlice<f32>,
    ple_layers: &[CudaSlice<f32>],
    x: &mut CudaSlice<f32>,
    pe: &mut CudaSlice<f32>,
    pe_proj: &mut CudaSlice<f32>,
    a_qs: &mut CudaSlice<u8>,
    a_scales: &mut CudaSlice<f32>,
    m: u32,
    h: usize,
    n_ple: usize,
    eps: f32,
    skip_post_norm: bool,
) -> Result<()> {
    let len = (m as usize) * n_ple;
    let hu = h as u32;
    let npu = n_ple as u32;
    let ig_rp = lw.ple_inp_gate.as_ref().and_then(GemmaWeight::as_repacked).context("ple_inp_gate not repacked")?;
    let pr_rp = lw.ple_proj.as_ref().and_then(GemmaWeight::as_repacked).context("ple_proj not repacked")?;
    g.mm_repacked(pe, ig_rp, a_qs, a_scales, m)?;
    match ple_src {
        PleSource::Proj => with_device_subslice(s, ple_proj_full, il * n_ple, n_ple, |ple_tok| {
            g.gelu_mul_quant_split_q8(a_qs, a_scales, pe, ple_tok, m, npu)
        })?,
        PleSource::Tok => with_device_subslice(s, ple_tok_full, il * len, len, |ple_tok| {
            g.gelu_mul_quant_split_q8(a_qs, a_scales, pe, ple_tok, m, npu)
        })?,
        PleSource::Layers => g.gelu_mul_quant_split_q8(a_qs, a_scales, pe, &ple_layers[il], m, npu)?,
    }
    g.mm_repacked(pe_proj, pr_rp, a_qs, a_scales, m)?;
    if !skip_post_norm {
        k.rms_norm_inplace(pe_proj, lw.ple_post_norm.as_ref().context("ple_post_norm missing")?, eps, m, hu)?;
        k.add_assign(x, pe_proj, (m as usize * h) as u32)?;
    }
    Ok(())
}

/// Fast PLE precomputation returning which buffer owns `[m, n_ple]` per layer:
/// - `m == 1` with resident `per_layer_token_embd`: `PleSource::Proj` (0 extra launches!)
/// - `m > 1` with resident `per_layer_token_embd`: `PleSource::Tok` (1 `ple_transpose` instead of 42!)
/// - Host `per_layer_token_embd` fallback: `PleSource::Layers`.
#[allow(clippy::too_many_arguments)]
fn compute_ple_fast_into(
    cfg: &GemmaConfig,
    k: &Kernels,
    gk: Option<&gk::GemmaK>,
    s: &Arc<CudaStream>,
    ple_proj_w_gpu: &GemmaWeight,
    ple_token_embd_gpu: Option<&QuantWeight>,
    pn_gpu: &CudaSlice<f32>,
    g: &Gguf,
    tokens: &[u32],
    ids_dev: &CudaSlice<u32>,
    x: &CudaSlice<f32>,
    x_act: Option<&mut CudaSlice<u8>>,
    split_act: Option<(&mut CudaSlice<u8>, &mut CudaSlice<f32>)>,
    proj_buf: &mut CudaSlice<f32>,
    tok_buf: &mut CudaSlice<f32>,
    out_layers: &mut [CudaSlice<f32>],
) -> Result<PleSource> {
    let (h, np, nl) = (cfg.hidden, cfg.n_ple, cfg.n_layers);
    let t_n = tokens.len();
    let m = t_n as u32;
    let total_ple = t_n * nl * np;

    if let (Some(rp), Some(g_k), Some((a_qs, a_sc))) = (ple_proj_w_gpu.as_repacked(), gk, split_act) {
        g_k.quant_split_q8(a_qs, a_sc, x, m, h as u32)?;
        g_k.mm_repacked(proj_buf, rp, a_qs, a_sc, m)?;
    } else if ple_proj_w_gpu.uses_dp4a() && h.is_multiple_of(32) {
        if let Some(act) = x_act {
            k.quantize_act_q8(act, x, m * (h as u32 / 32))?;
            ple_proj_w_gpu.matmul(k, gk, proj_buf, x, Some(&*act), m)?;
        } else {
            ple_proj_w_gpu.matmul(k, gk, proj_buf, x, None, m)?;
        }
    } else {
        ple_proj_w_gpu.matmul(k, gk, proj_buf, x, None, m)?;
    }
    k.rms_norm_inplace(proj_buf, pn_gpu, cfg.eps * (h as f32), (t_n * nl) as u32, np as u32)?;

    let tok_scale = (np as f32).sqrt() / 2f32.sqrt();
    if let Some(ple_embd) = ple_token_embd_gpu {
        ple_embd.gather(k, tok_buf, ids_dev, m)?;
        k.scale(tok_buf, tok_scale, total_ple as u32)?;
        k.add_assign(proj_buf, tok_buf, total_ple as u32)?;
        if m == 1 {
            return Ok(PleSource::Proj);
        }
        k.ple_transpose(tok_buf, proj_buf, m, nl as u32, np as u32)?;
        return Ok(PleSource::Tok);
    }

    let proj_host = s.clone_dtoh(proj_buf)?;
    let tok_ple_w = g.tensor("per_layer_token_embd.weight")?;
    let tok_bytes = g.tensor_bytes(tok_ple_w)?;
    let row_bytes = tok_ple_w.ty.bytes_for((np * nl) as u64);
    let mut per_layer: Vec<Vec<f32>> = (0..nl).map(|_| vec![0.0f32; t_n * np]).collect();
    for (ti, &tok) in tokens.iter().enumerate() {
        let row = &tok_bytes[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
        let tok_ple = dequant_any_row(tok_ple_w.ty, row, np * nl)?;
        for il in 0..nl {
            for d in 0..np {
                per_layer[il][ti * np + d] = proj_host[(ti * nl + il) * np + d] + tok_ple[il * np + d] * tok_scale;
            }
        }
    }
    for il in 0..nl {
        s.memcpy_htod(&per_layer[il], &mut out_layers[il].slice_mut(0..t_n * np))?;
    }
    Ok(PleSource::Layers)
}

#[allow(clippy::too_many_arguments)]
fn compute_ple_into(
    cfg: &GemmaConfig,
    k: &Kernels,
    gk: Option<&gk::GemmaK>,
    s: &Arc<CudaStream>,
    ple_proj_w_gpu: &GemmaWeight,
    ple_token_embd_gpu: Option<&QuantWeight>,
    pn_gpu: &CudaSlice<f32>,
    g: &Gguf,
    tokens: &[u32],
    ids_dev: &CudaSlice<u32>,
    x: &CudaSlice<f32>,
    x_act: Option<&mut CudaSlice<u8>>,
    proj_buf: &mut CudaSlice<f32>,
    tok_buf: &mut CudaSlice<f32>,
    out_layers: &mut [CudaSlice<f32>],
) -> Result<()> {
    let (h, np, nl) = (cfg.hidden, cfg.n_ple, cfg.n_layers);
    let t_n = tokens.len();
    let m = t_n as u32;
    let total_ple = t_n * nl * np;

    if ple_proj_w_gpu.uses_dp4a() && h.is_multiple_of(32) {
        if let Some(act) = x_act {
            k.quantize_act_q8(act, x, m * (h as u32 / 32))?;
            ple_proj_w_gpu.matmul(k, gk, proj_buf, x, Some(&*act), m)?;
        } else {
            ple_proj_w_gpu.matmul(k, gk, proj_buf, x, None, m)?;
        }
    } else {
        ple_proj_w_gpu.matmul(k, gk, proj_buf, x, None, m)?;
    }
    k.rms_norm_inplace(proj_buf, pn_gpu, cfg.eps * (h as f32), (t_n * nl) as u32, np as u32)?;

    let tok_scale = (np as f32).sqrt() / 2f32.sqrt();
    if let Some(ple_embd) = ple_token_embd_gpu {
        ple_embd.gather(k, tok_buf, ids_dev, m)?;
        k.scale(tok_buf, tok_scale, total_ple as u32)?;
        k.add_assign(proj_buf, tok_buf, total_ple as u32)?;
        for (il, out_l) in out_layers.iter_mut().enumerate().take(nl) {
            k.ple_extract_layer(out_l, proj_buf, m, nl as u32, np as u32, il as u32)?;
        }
        return Ok(());
    }

    let proj_host = s.clone_dtoh(proj_buf)?;
    let tok_ple_w = g.tensor("per_layer_token_embd.weight")?;
    let tok_bytes = g.tensor_bytes(tok_ple_w)?;
    let row_bytes = tok_ple_w.ty.bytes_for((np * nl) as u64);
    let mut per_layer: Vec<Vec<f32>> = (0..nl).map(|_| vec![0.0f32; t_n * np]).collect();
    for (ti, &tok) in tokens.iter().enumerate() {
        let row = &tok_bytes[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
        let tok_ple = dequant_any_row(tok_ple_w.ty, row, np * nl)?;
        for il in 0..nl {
            for d in 0..np {
                per_layer[il][ti * np + d] = proj_host[(ti * nl + il) * np + d] + tok_ple[il * np + d] * tok_scale;
            }
        }
    }
    for il in 0..nl {
        s.memcpy_htod(&per_layer[il], &mut out_layers[il].slice_mut(0..t_n * np))?;
    }
    Ok(())
}

impl GemmaBackend {
    pub fn load(path: impl AsRef<std::path::Path>, ordinal: usize, cfg: GemmaConfig) -> Result<GemmaBackend> {
        Self::load_with_isq(path, ordinal, cfg, IsqMode::None)
    }

    pub fn load_with_isq(
        path: impl AsRef<std::path::Path>,
        ordinal: usize,
        cfg: GemmaConfig,
        isq: IsqMode,
    ) -> Result<GemmaBackend> {
        let ctx = CudaContext::new(ordinal).context("create CUDA context")?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
        unsafe { ctx.disable_event_tracking() };
        let (s, is_capturable) = match ctx.new_stream() {
            Ok(ns) => (ns, true),
            Err(_) => (ctx.default_stream(), false),
        };
        let mut k = Kernels::load(&ctx)?;
        k.set_stream(s.clone());
        let mut gk = gk::GemmaK::load(&ctx, &s).unwrap_or_else(|e| {
            tracing::warn!("gemma_k kernels unavailable ({e:#}); using the shared decode attention");
            None
        });
        let canon = crate::w4_marlin::CanonicalLinear::load(&ctx)
            .unwrap_or_else(|e| {
                tracing::warn!("Gemma 4: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
                None
            })
            .map(Arc::new);
        if let Some(g_k) = gk.as_mut() {
            g_k.set_canon(canon.clone());
        }
        let g = Gguf::open(&path)?;

        let ple_isq = if isq == IsqMode::None && !std::env::var("TLLM_GEMMA_PLE_F32").is_ok_and(|v| v == "1") {
            IsqMode::Q8_0
        } else {
            isq
        };
        let qw = |name: &str| -> Result<QuantWeight> { QuantWeight::load_2d(&g, &s, name, isq) };
        let gw = |name: &str| -> Result<GemmaWeight> { GemmaWeight::from_quant(qw(name)?, gk.as_ref()) };
        let gw_ple = |name: &str| -> Result<GemmaWeight> {
            GemmaWeight::from_quant(QuantWeight::load_2d(&g, &s, name, ple_isq)?, gk.as_ref())
        };
        let f32t = |name: &str| -> Result<(CudaSlice<f32>, Vec<f32>)> { load_f32_vec(&g, &s, name) };

        let has_ple_model = cfg.n_ple > 0 && g.has_tensor("per_layer_model_proj.weight");
        let i8moe = if cfg.n_experts > 0 { crate::w4_marlin::I8MoeKernels::load(&ctx)?.map(Arc::new) } else { None };
        let w4k_arc = canon.as_ref().map(|c| Arc::new(c.k.clone()));
        // Pre-allocate a single-expert staging buffer if any MoE layer exists.
        let mut moe_repack_tmp: Option<CudaSlice<u8>> = None;
        if cfg.n_experts > 0 {
            let mut max_exp_bytes = 0usize;
            for i in 0..cfg.n_layers {
                for suffix in
                    ["ffn_gate_up_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
                {
                    if let Ok(t) = g.tensor(&format!("blk.{i}.{suffix}")) {
                        if t.dims.len() == 3 {
                            let per = t.ty.bytes_for(t.dims[0] * t.dims[1]);
                            max_exp_bytes = max_exp_bytes.max(per);
                        }
                    }
                }
            }
            if max_exp_bytes > 0 {
                moe_repack_tmp = Some(s.alloc_zeros::<u8>(max_exp_bytes)?);
            }
        }

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut n_fused_qkv = 0usize;
        let mut n_fused_qk = 0usize;
        let mut n_fused_ffn = 0usize;
        let mut n_repacked = 0usize;
        let mut n_moe_res = 0usize;
        let mut n_moe_tiered = 0usize;
        let mut has_split_moe_gu = false;
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let hd = cfg.head_dim(i);
            let out_scale = f32t(&format!("{p}.layer_output_scale.weight"))
                .map(|(_, v)| v.first().copied().unwrap_or(1.0))
                .unwrap_or(1.0);
            let q_name = format!("{p}.attn_q.weight");
            let q_t = g.tensor(&q_name)?;
            let n_q_heads = ((q_t.dims[1] as usize) / hd.max(1)).max(1);
            let (qkv, k_norm, n_kv_heads) = if i < cfg.own_kv_layers {
                let k_name = format!("{p}.attn_k.weight");
                let v_name = format!("{p}.attn_v.weight");
                let has_v = g.has_tensor(&v_name);
                let k_t = g.tensor(&k_name)?;
                let nkv = ((k_t.dims[1] as usize) / hd.max(1)).max(1);
                let kn = f32t(&format!("{p}.attn_k_norm.weight"))?.0;
                if has_v {
                    if let Some(wqkv) = QuantWeight::try_concat_2d(&g, &s, &[&q_name, &k_name, &v_name], isq)? {
                        n_fused_qkv += 1;
                        let w = GemmaWeight::from_quant(wqkv, gk.as_ref())?;
                        if w.as_repacked().is_some() {
                            n_repacked += 1;
                        }
                        (GemmaQkv::Fused(w), Some(kn), nkv)
                    } else if let Some(wqk) = QuantWeight::try_concat_2d(&g, &s, &[&q_name, &k_name], isq)? {
                        n_fused_qk += 1;
                        let w = GemmaWeight::from_quant(wqk, gk.as_ref())?;
                        if w.as_repacked().is_some() {
                            n_repacked += 1;
                        }
                        (GemmaQkv::FusedQk { wqk: w, wv: Some(gw(&v_name)?) }, Some(kn), nkv)
                    } else {
                        (
                            GemmaQkv::Split { wq: gw(&q_name)?, wk: Some(gw(&k_name)?), wv: Some(gw(&v_name)?) },
                            Some(kn),
                            nkv,
                        )
                    }
                } else if let Some(wqk) = QuantWeight::try_concat_2d(&g, &s, &[&q_name, &k_name], isq)? {
                    n_fused_qk += 1;
                    let w = GemmaWeight::from_quant(wqk, gk.as_ref())?;
                    if w.as_repacked().is_some() {
                        n_repacked += 1;
                    }
                    (GemmaQkv::FusedQk { wqk: w, wv: None }, Some(kn), nkv)
                } else {
                    (GemmaQkv::Split { wq: gw(&q_name)?, wk: Some(gw(&k_name)?), wv: None }, Some(kn), nkv)
                }
            } else {
                (GemmaQkv::Split { wq: gw(&q_name)?, wk: None, wv: None }, None, 0)
            };
            let gate_name = format!("{p}.ffn_gate.weight");
            let up_name = format!("{p}.ffn_up.weight");
            let ffn = if let Some(w_gu) = QuantWeight::try_concat_2d(&g, &s, &[&gate_name, &up_name], isq)? {
                n_fused_ffn += 1;
                let w = GemmaWeight::from_quant(w_gu, gk.as_ref())?;
                if w.as_repacked().is_some() {
                    n_repacked += 1;
                }
                GemmaFfn::Fused(w)
            } else {
                GemmaFfn::Split { gate: gw(&gate_name)?, up: gw(&up_name)? }
            };
            let (ple_inp_gate, ple_proj, ple_inp_gate_f32, ple_proj_f32, ple_post_norm) = if has_ple_model {
                let ig_name = format!("{p}.inp_gate.weight");
                let pr_name = format!("{p}.proj.weight");
                let ig = gw_ple(&ig_name)?;
                let pr = gw_ple(&pr_name)?;
                let keep_ple_f32 = ple_isq == IsqMode::None;
                let ig_f32 = (keep_ple_f32 && g.tensor(&ig_name)?.ty == GgmlType::F32)
                    .then(|| f32t(&ig_name).map(|x| x.0))
                    .transpose()?;
                let pr_f32 = (keep_ple_f32 && g.tensor(&pr_name)?.ty == GgmlType::F32)
                    .then(|| f32t(&pr_name).map(|x| x.0))
                    .transpose()?;
                let pn = f32t(&format!("{p}.per_layer_post_norm.weight"))
                    .or_else(|_| f32t(&format!("{p}.post_norm.weight")))?
                    .0;
                (Some(ig), Some(pr), ig_f32, pr_f32, Some(pn))
            } else {
                (None, None, None, None, None)
            };

            // Optional Gemma 4 MoE branch (`26B-A4B`): parallel routed experts via `UnifiedMoeLayer`.
            let router_name = format!("{p}.ffn_gate_inp.weight");
            let moe = if g.has_tensor(&router_name) {
                let w4k = w4k_arc.as_ref().context("Gemma 4 MoE requires CanonicalLinear (sm_80+)")?;
                let tmp = moe_repack_tmp.as_mut().context("Gemma 4 MoE missing staging buffer")?;
                let router = gw(&router_name)?;
                let (_, mut rs_vec) = f32t(&format!("{p}.ffn_gate_inp.scale"))?;
                let inv_sqrt_h = 1.0f32 / (cfg.hidden as f32).sqrt();
                for v in &mut rs_vec {
                    *v *= inv_sqrt_h;
                }
                let router_scale_eff = s.clone_htod(&rs_vec)?;
                let pre_ffw_norm_2 = f32t(&format!("{p}.pre_ffw_norm_2.weight"))?.0;
                let post_ffw_norm_1 = f32t(&format!("{p}.post_ffw_norm_1.weight"))?.0;
                let post_ffw_norm_2 = f32t(&format!("{p}.post_ffw_norm_2.weight"))?.0;
                let down_s_name = format!("{p}.ffn_down_exps.scale");
                let (down_exps_scale, down_exps_scale_host) = if g.has_tensor(&down_s_name) {
                    let (dev, host) = f32t(&down_s_name)?;
                    (Some(dev), Some(host))
                } else {
                    (None, None)
                };
                let gu_name = format!("{p}.ffn_gate_up_exps.weight");
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                let merged_gate_up = g.has_tensor(&gu_name);
                if !merged_gate_up {
                    has_split_moe_gu = true;
                }
                let d_t = g.tensor(&d_name)?;
                let n_ff_exp = d_t.dims[0] as usize;
                let n_exp = d_t.dims[2] as usize;
                let need_bytes = {
                    let mut tot = 0u64;
                    let names: &[&str] =
                        if merged_gate_up { &[&gu_name, &d_name] } else { &[&g_name, &u_name, &d_name] };
                    for &nm in names {
                        let t = g.tensor(nm)?;
                        let (_, b0, b1, b2) = crate::w4_marlin::W4MarlinKernels::i8tc_plane_bytes(
                            t.ty,
                            t.dims[0] as usize,
                            t.dims[1] as usize,
                        )?;
                        tot = tot.saturating_add(((b0 + b1 + b2) * n_exp) as u64);
                    }
                    tot
                };
                let free_vram = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
                let resident = free_vram > need_bytes.saturating_add(2560u64 << 20);
                let um = if resident {
                    let (u_gate, u_up) = if merged_gate_up {
                        (None, load_gemma_resident_i8_matrix(&g, &s, w4k, &gu_name, tmp)?)
                    } else {
                        (
                            Some(load_gemma_resident_i8_matrix(&g, &s, w4k, &g_name, tmp)?),
                            load_gemma_resident_i8_matrix(&g, &s, w4k, &u_name, tmp)?,
                        )
                    };
                    let u_down = load_gemma_resident_i8_matrix(&g, &s, w4k, &d_name, tmp)?;
                    let tracker =
                        crate::unified_moe::SlotTracker::new(n_exp, 0, crate::unified_moe::TieredSlotPolicy::default());
                    n_moe_res += 1;
                    crate::unified_moe::UnifiedMoeLayer::new(u_gate, u_up, u_down, tracker)
                } else {
                    let n_slots = cfg.n_experts_used.saturating_mul(2).clamp(8, n_exp);
                    let (u_gate, u_up) = if merged_gate_up {
                        (None, load_gemma_tiered_i8_matrix(&g, &ctx, &s, w4k, &gu_name, n_slots, tmp)?)
                    } else {
                        (
                            Some(load_gemma_tiered_i8_matrix(&g, &ctx, &s, w4k, &g_name, n_slots, tmp)?),
                            load_gemma_tiered_i8_matrix(&g, &ctx, &s, w4k, &u_name, n_slots, tmp)?,
                        )
                    };
                    let u_down = load_gemma_tiered_i8_matrix(&g, &ctx, &s, w4k, &d_name, n_slots, tmp)?;
                    let tracker = crate::unified_moe::SlotTracker::new(
                        n_exp,
                        n_slots,
                        crate::unified_moe::TieredSlotPolicy { gpu_only: true, ..Default::default() },
                    );
                    n_moe_tiered += 1;
                    crate::unified_moe::UnifiedMoeLayer::new(u_gate, u_up, u_down, tracker)
                };
                Some(GemmaMoeLayer {
                    router,
                    router_scale_eff,
                    pre_ffw_norm_2,
                    post_ffw_norm_1,
                    post_ffw_norm_2,
                    down_exps_scale,
                    down_exps_scale_host,
                    unified: std::cell::RefCell::new(um),
                    merged_gate_up,
                    n_ff_exp,
                })
            } else {
                None
            };

            let wo = gw(&format!("{p}.attn_output.weight"))?;
            let ffn_down = gw(&format!("{p}.ffn_down.weight"))?;
            layers.push(LayerWeights {
                attn_norm: f32t(&format!("{p}.attn_norm.weight"))?.0,
                qkv,
                n_q_heads,
                n_kv_heads,
                wo,
                q_norm: f32t(&format!("{p}.attn_q_norm.weight"))?.0,
                k_norm,
                post_attn_norm: f32t(&format!("{p}.post_attention_norm.weight"))?.0,
                ffn_norm: f32t(&format!("{p}.ffn_norm.weight"))?.0,
                ffn,
                ffn_down,
                post_ffw_norm: f32t(&format!("{p}.post_ffw_norm.weight"))?.0,
                moe,
                ple_inp_gate,
                ple_proj,
                ple_inp_gate_f32,
                ple_proj_f32,
                ple_post_norm,
                out_scale,
            });
        }
        drop(moe_repack_tmp);
        let has_moe = n_moe_res + n_moe_tiered > 0;
        let has_tiered_moe = n_moe_tiered > 0;
        tracing::info!(
            "Gemma 4 fused projections: {n_fused_qkv}/{} QKV, {n_fused_qk}/{} QK, {n_fused_ffn}/{} Gate+Up, repacked={n_repacked}, moe_res={n_moe_res}, moe_tiered={n_moe_tiered}, ple={}",
            cfg.own_kv_layers,
            cfg.own_kv_layers,
            cfg.n_layers,
            has_ple_model
        );
        if n_repacked > 0 {
            // Drain stream-ordered frees of raw Q8_0 weights and trim the default mempool so
            // KV pool sizing sees 100% of freed VRAM (zero extra VRAM for repacked weights!).
            s.synchronize()?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe {
                let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
                if sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()) == sys::CUresult::CUDA_SUCCESS
                    && !pool.is_null()
                {
                    let _ = sys::cuMemPoolTrimTo(pool, 0);
                }
            }
        }

        let (src_swa, src_global) = cfg.shared_kv_sources();
        for il in cfg.own_kv_layers..cfg.n_layers {
            let src = if cfg.is_swa[il] { src_swa } else { src_global };
            layers[il].n_kv_heads = layers[src].n_kv_heads;
        }

        let output_norm = f32t("output_norm.weight")?.0;
        let mut token_embd_gpu = QuantWeight::load_2d(&g, &s, "token_embd.weight", IsqMode::None)?;
        let mut output_gpu = g.has_tensor("output.weight").then(|| qw("output.weight")).transpose()?;
        let (per_layer_proj_norm, pn_gpu, mut ple_proj_w_gpu, ple_token_embd_gpu) = if has_ple_model {
            let pn_vec = f32t("per_layer_proj_norm.weight")?.1;
            let pn_scaled: Vec<f32> = pn_vec.iter().map(|w| w / 2f32.sqrt()).collect();
            let pn_dev = s.clone_htod(&pn_scaled)?;
            let proj_w = gw_ple("per_layer_model_proj.weight")?;
            let ple_tok_t = g.tensor("per_layer_token_embd.weight")?;
            let tok_embd =
                if ctx.mem_get_info().map(|(free, _)| free > ple_tok_t.n_bytes() + (1536 << 20)).unwrap_or(false) {
                    Some(QuantWeight::load_2d(&g, &s, "per_layer_token_embd.weight", IsqMode::None)?)
                } else {
                    None
                };
            (pn_vec, Some(pn_dev), Some(proj_w), tok_embd)
        } else {
            (Vec::new(), None, None, None)
        };
        let hd_max = cfg.head_dim_global.max(cfg.head_dim_swa);
        let ones_hd = s.clone_htod(&vec![1.0f32; hd_max])?;

        // Repack dense `GemmaWeight::Raw` weights and untied `output_gpu` into canonical
        // `TLLM-INT8`/`W4`/`Compact-U8`/`W8` (keeping `GemmaWeight::Repacked` Q8_0 layers untouched
        // so fused GeGLU + Split-ActQ8 + zero-SMEM GEMV stay active, and skipping embeddings).
        if let (Some(c), Some(_)) = (&canon, &gk) {
            let mut extra = output_gpu.as_ref().map_or(0u64, |w| w.w4_extra_bytes() as u64);
            if let Some(w) = ple_proj_w_gpu.as_ref() {
                extra = extra.saturating_add(gemma_weight_extra(w));
            }
            for lw in &layers {
                match &lw.qkv {
                    GemmaQkv::Fused(w) => extra = extra.saturating_add(gemma_weight_extra(w)),
                    GemmaQkv::FusedQk { wqk, wv } => {
                        extra = extra.saturating_add(gemma_weight_extra(wqk));
                        if let Some(w) = wv {
                            extra = extra.saturating_add(gemma_weight_extra(w));
                        }
                    }
                    GemmaQkv::Split { wq, wk, wv } => {
                        extra = extra.saturating_add(gemma_weight_extra(wq));
                        if let Some(w) = wk {
                            extra = extra.saturating_add(gemma_weight_extra(w));
                        }
                        if let Some(w) = wv {
                            extra = extra.saturating_add(gemma_weight_extra(w));
                        }
                    }
                }
                match &lw.ffn {
                    GemmaFfn::Fused(w) => extra = extra.saturating_add(gemma_weight_extra(w)),
                    GemmaFfn::Split { gate, up } => {
                        extra = extra.saturating_add(gemma_weight_extra(gate)).saturating_add(gemma_weight_extra(up));
                    }
                }
                for w in [&lw.wo, &lw.ffn_down] {
                    extra = extra.saturating_add(gemma_weight_extra(w));
                }
                if let Some(w) = lw.ple_inp_gate.as_ref() {
                    extra = extra.saturating_add(gemma_weight_extra(w));
                }
                if let Some(w) = lw.ple_proj.as_ref() {
                    extra = extra.saturating_add(gemma_weight_extra(w));
                }
                if let Some(m) = lw.moe.as_ref() {
                    extra = extra.saturating_add(gemma_weight_extra(&m.router));
                }
            }
            let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
            if free > extra.saturating_add(2u64 << 30) {
                let mut n_rep = 0usize;
                let t0 = std::time::Instant::now();
                if let Some(w) = output_gpu.as_mut() {
                    if c.repack(&s, w)? {
                        n_rep += 1;
                    }
                }
                if let Some(w) = ple_proj_w_gpu.as_mut() {
                    if gemma_weight_repack(c, &s, w)? {
                        n_rep += 1;
                    }
                }
                for lw in &mut layers {
                    match &mut lw.qkv {
                        GemmaQkv::Fused(w) => {
                            if gemma_weight_repack(c, &s, w)? {
                                n_rep += 1;
                            }
                        }
                        GemmaQkv::FusedQk { wqk, wv } => {
                            if gemma_weight_repack(c, &s, wqk)? {
                                n_rep += 1;
                            }
                            if let Some(w) = wv {
                                if gemma_weight_repack(c, &s, w)? {
                                    n_rep += 1;
                                }
                            }
                        }
                        GemmaQkv::Split { wq, wk, wv } => {
                            if gemma_weight_repack(c, &s, wq)? {
                                n_rep += 1;
                            }
                            if let Some(w) = wk {
                                if gemma_weight_repack(c, &s, w)? {
                                    n_rep += 1;
                                }
                            }
                            if let Some(w) = wv {
                                if gemma_weight_repack(c, &s, w)? {
                                    n_rep += 1;
                                }
                            }
                        }
                    }
                    match &mut lw.ffn {
                        GemmaFfn::Fused(w) => {
                            if gemma_weight_repack(c, &s, w)? {
                                n_rep += 1;
                            }
                        }
                        GemmaFfn::Split { gate, up } => {
                            if gemma_weight_repack(c, &s, gate)? {
                                n_rep += 1;
                            }
                            if gemma_weight_repack(c, &s, up)? {
                                n_rep += 1;
                            }
                        }
                    }
                    for w in [&mut lw.wo, &mut lw.ffn_down] {
                        if gemma_weight_repack(c, &s, w)? {
                            n_rep += 1;
                        }
                    }
                    if let Some(w) = lw.ple_inp_gate.as_mut() {
                        if gemma_weight_repack(c, &s, w)? {
                            n_rep += 1;
                        }
                    }
                    if let Some(w) = lw.ple_proj.as_mut() {
                        if gemma_weight_repack(c, &s, w)? {
                            n_rep += 1;
                        }
                    }
                    if let Some(m) = lw.moe.as_mut() {
                        if gemma_weight_repack(c, &s, &mut m.router)? {
                            n_rep += 1;
                        }
                    }
                }
                if n_rep > 0 {
                    s.synchronize()?;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA mempool trim after repack
                    unsafe {
                        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
                        if sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()) == sys::CUresult::CUDA_SUCCESS
                            && !pool.is_null()
                        {
                            let _ = sys::cuMemPoolTrimTo(pool, 0);
                        }
                    }
                    tracing::info!(
                        repacked = n_rep,
                        extra_mib = format_args!("{:.1}", extra as f64 / (1u64 << 20) as f64),
                        ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                        "Gemma 4: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                    );
                }
            } else {
                tracing::info!(
                    free_mib = free >> 20,
                    need_mib = extra.saturating_add(2u64 << 30) >> 20,
                    "Gemma 4: skipping canonical repack (insufficient VRAM headroom)"
                );
            }

            // Build an `I8sb` Tensor-Core LM head copy when the active `lm_head` (`output.weight` or
            // tied `token_embd.weight`) is an un-repacked `Q4_K`/`Q5_K`/`Q6_K` matrix and VRAM has
            // >= 6 GiB headroom (matching `quant.rs`). Raw `bytes` stay intact so `gather` is untouched.
            let lm_w = output_gpu.as_mut().unwrap_or(&mut token_embd_gpu);
            if !is_canon_repacked(lm_w)
                && crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
                && crate::w4_marlin::W4MarlinKernels::i8sb_enabled()
                && crate::w4_marlin::W4MarlinKernels::supports_i8sb(lm_w.ty, lm_w.n_in)
            {
                let sb_bytes = crate::w4_marlin::W4MarlinKernels::i8sb_bytes(lm_w.ty, lm_w.n_in, lm_w.n_out) as u64;
                let sb_forced = std::env::var("TLLM_I8TC_SB").is_ok_and(|v| v == "force");
                let free_lm = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
                if sb_forced || free_lm >= sb_bytes.saturating_add(6u64 << 30) {
                    let rep = c.k.repack_i8sb_dense(&s, lm_w.ty, &lm_w.bytes, lm_w.n_in, lm_w.n_out)?;
                    lm_w.i8tc = Some(Box::new(rep));
                    tracing::info!(
                        ty = ?lm_w.ty,
                        n_in = lm_w.n_in,
                        n_out = lm_w.n_out,
                        sb_mib = format_args!("{:.1}", sb_bytes as f64 / (1u64 << 20) as f64),
                        "Gemma 4: attached I8sb lm_head (raw bytes retained for gather)"
                    );
                } else {
                    tracing::info!(
                        free_mib = free_lm >> 20,
                        need_mib = sb_bytes.saturating_add(6u64 << 30) >> 20,
                        "Gemma 4: skipping I8sb lm_head repack (insufficient VRAM headroom)"
                    );
                }
            } else if !is_canon_repacked(lm_w)
                && lm_w.ty == GgmlType::Q8_0
                && crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
                && crate::w4_marlin::W4MarlinKernels::supports_i8tc(lm_w.ty, lm_w.n_in)
            {
                // Wave 11C: attach coalesced `TLLM-INT8` Q8_0 lm_head shadow (raw bytes retained
                // for gather), replacing uncoalesced `gemv_q8_0_v4_m1` on tied Q8_0 embeddings.
                if let Ok((_, b0, b1, b2)) =
                    crate::w4_marlin::W4MarlinKernels::i8tc_plane_bytes(lm_w.ty, lm_w.n_in, lm_w.n_out)
                {
                    let rep_bytes = (b0 + b1 + b2) as u64;
                    let free_lm = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
                    if free_lm >= rep_bytes.saturating_add(6u64 << 30) {
                        let rep = c.k.repack_i8tc(&s, &lm_w.bytes, lm_w.ty, lm_w.n_in, lm_w.n_out)?;
                        lm_w.i8tc = Some(Box::new(rep));
                        tracing::info!(
                            ty = ?lm_w.ty,
                            n_in = lm_w.n_in,
                            n_out = lm_w.n_out,
                            i8tc_mib = format_args!("{:.1}", rep_bytes as f64 / (1u64 << 20) as f64),
                            "Gemma 4: attached I8tc Q8_0 lm_head (raw bytes retained for gather)"
                        );
                    }
                }
            }
        }
        let lm_w_ref = output_gpu.as_ref().unwrap_or(&token_embd_gpu);
        if !is_canon_repacked(lm_w_ref) && matches!(lm_w_ref.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) {
            // Route un-repacked K-quant LM head (e.g. tied Q4_K token_embd when I8sb headroom guard
            // skipped repacking) through native dp4a mmvq instead of gemv_q4_k_dp4a_f32; Q8_0
            // gemma_gemv_repacked_m1 stays untouched.
            crate::ptx::prefer_native_mmvq();
        }

        let mut rope_freqs = None;
        if g.has_tensor("rope_freqs.weight") {
            rope_freqs = Some(f32t("rope_freqs.weight")?.1);
        } else {
            for il in 0..cfg.n_layers {
                let name = format!("blk.{il}.rope_freqs.weight");
                if g.has_tensor(&name) {
                    rope_freqs = Some(f32t(&name)?.1);
                    break;
                }
            }
        }

        let inv_freqs_global = build_inv_freqs(cfg.head_dim_global, cfg.rope_base_global, rope_freqs.as_deref());
        let inv_freqs_swa = build_inv_freqs(cfg.head_dim_swa, cfg.rope_base_swa, None);
        let skip_greedy_softcap = !std::env::var("TLLM_GEMMA_GREEDY_SKIP_SOFTCAP").is_ok_and(|v| v == "0");

        let max_q_dim = layers
            .iter()
            .enumerate()
            .map(|(il, lw)| lw.n_q_heads * cfg.head_dim(il))
            .max()
            .unwrap_or(cfg.n_q_heads * hd_max);
        let max_kv_dim = (0..cfg.own_kv_layers)
            .map(|il| layers[il].n_kv_heads * cfg.head_dim(il))
            .max()
            .unwrap_or(cfg.n_kv_heads * hd_max);
        let imax = cfg.intermediate.iter().copied().max().unwrap_or(cfg.hidden * 4);
        let max_act_dim = cfg.hidden.max(max_q_dim).max(imax).max(cfg.n_ple);
        let ws = GemmaDecodeWorkspace::allocate(
            &ctx,
            &s,
            &cfg,
            max_q_dim,
            max_kv_dim,
            imax,
            max_act_dim,
            ple_token_embd_gpu.is_some(),
            has_split_moe_gu,
        )?;

        let max_context = g.arch_key("context_length").and_then(|v| v.as_u64()).unwrap_or(8192) as usize;
        let no_ple = !has_ple_model || std::env::var_os("TLLM_NO_PLE").is_some();
        let graphs_env = !std::env::var("TLLM_GEMMA_GRAPH").is_ok_and(|v| v == "0");

        Ok(GemmaBackend {
            cfg,
            ctx,
            k,
            s,
            is_capturable,
            cuda_graphs: graphs_env,
            cuda_graph_max_bs: MAX_DECODE_BATCH,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            layers,
            output_norm,
            token_embd_gpu,
            output_gpu,
            ple_proj_w_gpu,
            ple_token_embd_gpu,
            pn_gpu,
            ones_hd,
            rope_freqs,
            inv_freqs_global,
            inv_freqs_swa,
            skip_greedy_softcap,
            no_ple,
            has_moe,
            has_tiered_moe,
            i8moe,
            max_q_dim,
            max_kv_dim,
            max_act_dim,
            ws,
            prefill_ws: None,
            g,
            per_layer_proj_norm,
            max_context,
            caches: std::collections::HashMap::new(),
            paged_kv: None,
            fallback_tables: std::collections::HashMap::new(),
            next_fallback_block: 0,
            vision: None,
            gk,
            canon,
        })
    }

    pub fn configure_runtime(
        &mut self,
        cuda_graphs: bool,
        cuda_graph_max_bs: usize,
        chunked_prefill_size: usize,
    ) -> Result<()> {
        let graphs_env = !std::env::var("TLLM_GEMMA_GRAPH").is_ok_and(|v| v == "0");
        self.cuda_graphs = cuda_graphs && graphs_env;
        self.cuda_graph_max_bs =
            if cuda_graph_max_bs == 0 { MAX_DECODE_BATCH } else { cuda_graph_max_bs.clamp(1, MAX_DECODE_BATCH) };
        if chunked_prefill_size > 0 {
            self.prefill_chunk = chunked_prefill_size.clamp(512, 8192);
        }
        Ok(())
    }

    /// Upgrade Gemma 4 to a compact GPU `PagedKvPool` (`FP8_E4M3` / `BF16` / `F16`) over the
    /// `own_kv_layers` (with KV-shared deep layers reading the pooled `src_swa`/`src_global` pages),
    /// shrinking KV memory ~5.2× (`FP8`) and enabling 131K context + 64-seq `m=B` batching + prefix cache!
    pub fn enable_paged_kv(
        &mut self,
        cc: tllm_core::gpu::ComputeCap,
        kv_cache_dtype: &str,
        kv_block_size: usize,
        max_context: usize,
        kv_bytes_budget: u64,
    ) -> Result<()> {
        let kv_dtype = KvDtype::resolve(kv_cache_dtype, cc)?;
        let block_size = kv_block_size.max(16);
        let kv_dims: Vec<usize> =
            (0..self.cfg.own_kv_layers).map(|il| self.layers[il].n_kv_heads * self.cfg.head_dim(il)).collect();
        let bytes_per_block: usize =
            kv_dims.iter().map(|&d| 2 * block_size * d * kv_dtype.bytes_per_elem()).sum::<usize>().max(256);

        // Pre-allocate persistent prefill workspace BEFORE sizing the KV pool so zero runtime
        // `cuMemAlloc` / `cuMemFree` calls ever happen during chunked prefill!
        let use_repack = !self.has_moe
            && self.gk.as_ref().is_some_and(|g| g.has_repack())
            && self.layers.iter().enumerate().all(|(il, lw)| {
                lw.qkv_repacked(il < self.cfg.own_kv_layers)
                    && lw.wo.as_repacked().is_some()
                    && matches!(&lw.ffn, GemmaFfn::Fused(w) if w.as_repacked().is_some())
                    && lw.ffn_down.as_repacked().is_some()
                    && (self.no_ple
                        || (lw.ple_inp_gate.as_ref().and_then(GemmaWeight::as_repacked).is_some()
                            && lw.ple_proj.as_ref().and_then(GemmaWeight::as_repacked).is_some()
                            && self.ple_proj_w_gpu.as_ref().and_then(GemmaWeight::as_repacked).is_some()))
            });
        let free_before = self.ctx.mem_get_info().map(|(f, _)| f as u64).unwrap_or(4 << 30);
        if self.prefill_ws.is_none() && free_before > (3 << 30) {
            let imax = self.cfg.intermediate.iter().copied().max().unwrap_or(self.cfg.hidden * 4);
            let cap = if free_before < (6 << 30) { self.prefill_chunk.min(2048) } else { self.prefill_chunk };
            self.prefill_chunk = cap;
            match GemmaPrefillWorkspace::allocate(
                &self.s,
                &self.cfg,
                cap,
                self.max_q_dim,
                self.max_kv_dim,
                imax,
                self.max_act_dim,
                self.no_ple,
                self.ple_token_embd_gpu.is_some(),
                use_repack,
            ) {
                Ok(pws) => self.prefill_ws = Some(pws),
                Err(e) => tracing::warn!("Gemma prefill workspace prealloc fallback ({e:#})"),
            }
        }

        let free_vram = self.ctx.mem_get_info().map(|(f, _)| f as u64).unwrap_or(4 << 30);
        let reserve = if self.prefill_ws.is_some() { 512 << 20 } else { 1280 << 20 };
        let safe_free = free_vram.saturating_sub(reserve);
        let budget =
            if kv_bytes_budget > 0 && kv_bytes_budget < (1 << 30) { kv_bytes_budget.min(safe_free) } else { safe_free };
        let num_blocks = ((budget as usize) / bytes_per_block).clamp(64, 524_288);

        let pool = PagedKvPool::allocate(&self.s, num_blocks, block_size, kv_dims, kv_dtype)?;
        if max_context > 0 {
            self.max_context = max_context;
        }
        tracing::info!(
            "Gemma 4 enabled {:?} PagedKvPool: {} blocks ({} tokens capacity, prefill_chunk={})",
            kv_dtype,
            num_blocks,
            num_blocks * block_size,
            self.prefill_chunk
        );
        self.ws.decode_graphs.clear();
        self.paged_kv = Some(pool);
        Ok(())
    }

    fn ensure_block_table(&mut self, seq: tllm_core::kv::SeqId, needed_len: usize, provided: &[u32]) -> Vec<u32> {
        if !provided.is_empty() {
            return provided.to_vec();
        }
        let pool = self.paged_kv.as_ref().unwrap();
        let bs = pool.block_size;
        let max_blks = pool.num_blocks as u32;
        let needed = needed_len.div_ceil(bs).max(1);
        let entry = self.fallback_tables.entry(seq).or_default();
        while entry.len() < needed {
            let b = self.next_fallback_block % max_blks.max(1);
            self.next_fallback_block = self.next_fallback_block.wrapping_add(1);
            entry.push(b);
        }
        entry.clone()
    }

    /// Attach a companion `mmproj-*.gguf` Gemma 4 vision projector tower.
    pub fn attach_vision(&mut self, mmproj: impl AsRef<std::path::Path>, ordinal: usize) -> Result<()> {
        let vt = crate::gemma_vision::VisionTower::load(mmproj, ordinal)?;
        self.vision = Some(vt);
        Ok(())
    }

    /// Logits for the final token of `tokens` (prefill). Shape `[vocab]`.
    pub fn prefill_last_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let all = self.prefill_logits(tokens)?;
        let t = tokens.len() - 1;
        Ok(all[t * self.cfg.vocab..(t + 1) * self.cfg.vocab].to_vec())
    }

    /// Logits for every token (`[n_tokens, vocab]`, row-major).
    pub fn prefill_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_logits_impl(tokens, &[])
    }

    /// **Multimodal prefill**: like [`Self::prefill_logits`], but the input embeddings at the
    /// image-placeholder positions are **overwritten** with projected image soft tokens
    /// (dim = `hidden`, already in text hidden space — NOT scaled by √hidden), per
    /// `docs/GEMMA4_VISION.md`. `overrides` is `(position, &[hidden])`. Text-only callers use
    /// the plain `prefill_logits` fast path (no overrides).
    pub fn prefill_logits_multimodal(&self, tokens: &[u32], overrides: &[(usize, &[f32])]) -> Result<Vec<f32>> {
        self.prefill_logits_impl(tokens, overrides)
    }

    /// Last token's logits for a text+image prompt. `[vocab]`.
    pub fn prefill_last_logits_multimodal(&self, tokens: &[u32], overrides: &[(usize, &[f32])]) -> Result<Vec<f32>> {
        let all = self.prefill_logits_impl(tokens, overrides)?;
        let t = tokens.len() - 1;
        Ok(all[t * self.cfg.vocab..(t + 1) * self.cfg.vocab].to_vec())
    }

    fn prefill_logits_impl(&self, tokens: &[u32], overrides: &[(usize, &[f32])]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        if tokens.is_empty() {
            bail!("empty input");
        }
        let h = c.hidden;
        let t_n = tokens.len();
        let s = &self.s;
        let k = &self.k;
        let (m, hu) = (t_n as u32, h as u32);

        // --- 1. input embedding: host-gather token_embd (any GGUF quant), * sqrt(hidden) ---
        let embd = self.g.tensor("token_embd.weight")?;
        let embd_bytes = self.g.tensor_bytes(embd)?;
        let row_bytes = embd.ty.bytes_for(h as u64);
        let embd_scale = (h as f32).sqrt();
        let mut x_host = vec![0f32; t_n * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
            let row = &embd_bytes[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
            let d = dequant_any_row(embd.ty, row, h)?;
            for j in 0..h {
                x_host[ti * h + j] = d[j] * embd_scale;
            }
        }
        // Multimodal: overwrite image-placeholder positions with projected soft tokens
        // (already in text hidden space; no √hidden scaling — see docs/GEMMA4_VISION.md).
        for &(pos, emb) in overrides {
            if pos >= t_n {
                bail!("image soft-token position {pos} >= prompt length {t_n}");
            }
            if emb.len() != h {
                bail!("image soft-token dim {} != hidden {h}", emb.len());
            }
            x_host[pos * h..pos * h + h].copy_from_slice(emb);
        }
        let mut x = s.clone_htod(&x_host)?;
        let ids_dev = s.clone_htod(tokens)?;

        // --- 0. Per-Layer Embeddings precompute → one [t_n, n_ple] buffer per layer ---
        let ple_layers = if !self.no_ple { self.build_ple(tokens, &ids_dev, &x)? } else { Vec::new() };

        // --- RoPE tables per layer type ---
        let (cos_g, sin_g) = rope_neox_tables(t_n, c.head_dim_global, c.rope_base_global, self.rope_freqs.as_deref());
        let (cos_s, sin_s) = rope_neox_tables(t_n, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (s.clone_htod(&cos_g)?, s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (s.clone_htod(&cos_s)?, s.clone_htod(&sin_s)?);

        // scratch (sized to the max Q/KV dim & intermediate)
        let mut normed = s.alloc_zeros::<f32>(t_n * h)?;
        let mut qkv_tmp = s.alloc_zeros::<f32>(t_n * (self.max_q_dim + 2 * self.max_kv_dim))?;
        let mut q = s.alloc_zeros::<f32>(t_n * self.max_q_dim)?;
        let mut kbuf = s.alloc_zeros::<f32>(t_n * self.max_kv_dim)?;
        let mut vbuf = s.alloc_zeros::<f32>(t_n * self.max_kv_dim)?;
        let mut attn = s.alloc_zeros::<f32>(t_n * self.max_q_dim)?;
        let mut o = s.alloc_zeros::<f32>(t_n * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = s.alloc_zeros::<f32>(t_n * imax)?;
        let mut gate_up = s.alloc_zeros::<f32>(t_n * 2 * imax)?;
        let mut down = s.alloc_zeros::<f32>(t_n * h)?;
        let mut pe = s.alloc_zeros::<f32>((t_n * c.n_ple).max(1))?;
        let mut pe_proj = s.alloc_zeros::<f32>(t_n * h)?;
        let mut moe_sc = if self.has_moe {
            Some(GemmaMoeScratch::allocate(
                s,
                t_n,
                h,
                c.n_experts,
                c.n_experts_used,
                c.expert_intermediate,
                self.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| !m.merged_gate_up)),
            )?)
        } else {
            None
        };

        let (src_swa, src_global) = c.shared_kv_sources();
        let mut saved_kv: Vec<Option<(CudaSlice<f32>, CudaSlice<f32>)>> = (0..c.n_layers).map(|_| None).collect();

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];
            let nql = lw.n_q_heads;
            let nkv = lw.n_kv_heads;
            let own_kv = il < c.own_kv_layers;

            // --- attention ---
            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            lw.project_qkv(
                k,
                self.gk.as_ref(),
                &normed,
                None,
                m,
                hd,
                own_kv,
                &mut q,
                &mut kbuf,
                &mut vbuf,
                &mut qkv_tmp,
            )?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if own_kv {
                k.rms_norm_inplace(&mut kbuf, lw.k_norm.as_ref().unwrap(), c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &self.ones_hd, c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                if il == src_swa || il == src_global {
                    let n = t_n * nkv * hd;
                    let mut ks = s.alloc_zeros::<f32>(n)?;
                    let mut vs = s.alloc_zeros::<f32>(n)?;
                    s.memcpy_dtod(&kbuf.slice(0..n), &mut ks)?;
                    s.memcpy_dtod(&vbuf.slice(0..n), &mut vs)?;
                    saved_kv[il] = Some((ks, vs));
                }
                k.attn_gqa_window(&mut attn, &q, &kbuf, &vbuf, m, nql as u32, nkv as u32, hd as u32, 1.0, window)?;
            } else {
                let src = if swa { src_swa } else { src_global };
                let (ks, vs) = saved_kv[src].as_ref().context("missing shared KV source")?;
                k.attn_gqa_window(&mut attn, &q, ks, vs, m, nql as u32, nkv as u32, hd as u32, 1.0, window)?;
            }
            lw.wo.matmul(k, self.gk.as_ref(), &mut o, &attn, None, m)?;
            k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &o, (t_n * h) as u32)?;

            // --- FFN (GeGLU, tanh gelu) — per-layer intermediate (MatFormer) + optional parallel MoE ---
            let inter = c.intermediate[il];
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            lw.project_ffn_gate_up(k, self.gk.as_ref(), &normed, None, m, h, inter, &mut gate, &mut gate_up)?;
            lw.ffn_down.matmul(k, self.gk.as_ref(), &mut down, &gate, None, m)?;
            if let (Some(moe), Some(msc)) = (lw.moe.as_ref(), moe_sc.as_mut()) {
                run_gemma_moe_ffn(
                    s,
                    k,
                    self.gk.as_ref(),
                    self.i8moe.as_deref(),
                    moe,
                    msc,
                    &x,
                    &mut down,
                    m,
                    h,
                    c.n_experts,
                    c.n_experts_used,
                    c.eps,
                )?;
            }
            k.rms_norm_inplace(&mut down, &lw.post_ffw_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &down, (t_n * h) as u32)?;

            if !self.no_ple {
                run_ple_layer(
                    k,
                    self.gk.as_ref(),
                    lw,
                    &mut x,
                    &ple_layers[il],
                    &mut pe,
                    &mut pe_proj,
                    None,
                    m,
                    h,
                    c.n_ple,
                    c.eps,
                )?;
            }

            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (t_n * h) as u32)?;
            }
        }

        // --- head: output_norm, tied/untied LM head, final softcap ---
        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        let mut logits = s.alloc_zeros::<f32>(t_n * c.vocab)?;
        qmm(
            k,
            self.gk.as_ref(),
            self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu),
            &mut logits,
            &normed,
            None,
            m,
        )?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
        }
        s.synchronize()?;
        Ok(s.clone_dtoh(&logits)?)
    }

    /// Build the per-layer-input embeddings, one `[t_n, n_ple]` device buffer per layer,
    /// gathering `per_layer_token_embd` directly on the GPU when resident.
    fn build_ple(&self, tokens: &[u32], ids_dev: &CudaSlice<u32>, x: &CudaSlice<f32>) -> Result<Vec<CudaSlice<f32>>> {
        if self.no_ple {
            return Ok(Vec::new());
        }
        let (Some(ple_proj_w), Some(pn_gpu)) = (self.ple_proj_w_gpu.as_ref(), self.pn_gpu.as_ref()) else {
            return Ok(Vec::new());
        };
        let c = &self.cfg;
        let (np, nl) = (c.n_ple, c.n_layers);
        let t_n = tokens.len();
        let s = &self.s;
        let mut proj = s.alloc_zeros::<f32>(t_n * np * nl)?;
        let mut tok_buf = s.alloc_zeros::<f32>(t_n * np * nl)?;
        let mut out_layers: Vec<CudaSlice<f32>> =
            (0..nl).map(|_| Ok(s.alloc_zeros::<f32>(t_n * np)?)).collect::<Result<Vec<_>>>()?;
        compute_ple_into(
            c,
            &self.k,
            self.gk.as_ref(),
            s,
            ple_proj_w,
            self.ple_token_embd_gpu.as_ref(),
            pn_gpu,
            &self.g,
            tokens,
            ids_dev,
            x,
            None,
            &mut proj,
            &mut tok_buf,
            &mut out_layers,
        )?;
        Ok(out_layers)
    }

    /// Allocate an empty KV cache with room for `cap` tokens (own-kv layers only).
    fn alloc_cache(&self, cap: usize) -> Result<KvCache> {
        let c = &self.cfg;
        let mut k = Vec::with_capacity(c.own_kv_layers);
        let mut v = Vec::with_capacity(c.own_kv_layers);
        for il in 0..c.own_kv_layers {
            let per = self.layers[il].n_kv_heads * c.head_dim(il);
            k.push(self.s.alloc_zeros::<f32>(cap * per)?);
            v.push(self.s.alloc_zeros::<f32>(cap * per)?);
        }
        let k_ptr = k.iter().map(|b| dev_addr(&self.s, b)).collect();
        let v_ptr = v.iter().map(|b| dev_addr(&self.s, b)).collect();
        Ok(KvCache { len: 0, cap, k, v, k_ptr, v_ptr })
    }

    /// Grow a cache to hold at least `needed` tokens, preserving the first `len` tokens.
    fn ensure_cap(&self, cache: &mut KvCache, needed: usize) -> Result<()> {
        if needed <= cache.cap {
            return Ok(());
        }
        let c = &self.cfg;
        let newcap = needed.next_power_of_two().max(256).min(self.max_context.max(needed));
        for il in 0..c.own_kv_layers {
            let per = self.layers[il].n_kv_heads * c.head_dim(il);
            let mut nk = self.s.alloc_zeros::<f32>(newcap * per)?;
            let mut nv = self.s.alloc_zeros::<f32>(newcap * per)?;
            if cache.len > 0 {
                let n = cache.len * per;
                self.s.memcpy_dtod(&cache.k[il].slice(0..n), &mut nk.slice_mut(0..n))?;
                self.s.memcpy_dtod(&cache.v[il].slice(0..n), &mut nv.slice_mut(0..n))?;
            }
            cache.k_ptr[il] = dev_addr(&self.s, &nk);
            cache.v_ptr[il] = dev_addr(&self.s, &nv);
            cache.k[il] = nk;
            cache.v[il] = nv;
        }
        cache.cap = newcap;
        Ok(())
    }

    /// Incremental forward: run only the `new_tokens` (at absolute positions `pos0..`),
    /// append their K/V to `cache`, and attend over the whole cache. Returns the last
    /// token's logits when `need_logits`.
    fn step(
        &self,
        cache: &mut KvCache,
        pos0: usize,
        new_tokens: &[u32],
        embed_overrides: &[(usize, Arc<Vec<f32>>)],
        need_logits: bool,
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        if new_tokens.is_empty() {
            return Ok(vec![]);
        }
        if pos0 < cache.len {
            cache.len = pos0;
        } else if pos0 > cache.len {
            bail!("kv cache gap: pos0 {pos0} > cached len {} (prefix caching must be off)", cache.len);
        }
        let h = c.hidden;
        let t_n = new_tokens.len();
        let total = pos0 + t_n;
        self.ensure_cap(cache, total)?;
        let s = &self.s;
        let k = &self.k;
        let (m, hu) = (t_n as u32, h as u32);

        for &tok in new_tokens {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
        }
        let prof = std::env::var_os("TLLM_PROFILE").is_some();
        let tp = std::time::Instant::now();
        let ids_dev = s.clone_htod(new_tokens)?;
        let mut x = s.alloc_zeros::<f32>(t_n * h)?;
        self.token_embd_gpu.gather(k, &mut x, &ids_dev, m)?;
        k.scale(&mut x, (h as f32).sqrt(), (t_n * h) as u32)?;
        for (off, emb) in embed_overrides {
            if *off < t_n && emb.len() == h {
                s.memcpy_htod(emb.as_slice(), &mut x.slice_mut(off * h..(off + 1) * h))?;
            }
        }
        let ple_layers = self.build_ple(new_tokens, &ids_dev, &x)?;
        if prof {
            s.synchronize().ok();
            eprintln!("[step] embed+ple {:.2}ms", tp.elapsed().as_secs_f64() * 1e3);
        }
        let tl = std::time::Instant::now();

        let (cos_g, sin_g) =
            rope_neox_tables_range(pos0, t_n, c.head_dim_global, c.rope_base_global, self.rope_freqs.as_deref());
        let (cos_s, sin_s) = rope_neox_tables_range(pos0, t_n, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (s.clone_htod(&cos_g)?, s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (s.clone_htod(&cos_s)?, s.clone_htod(&sin_s)?);

        let mut normed = s.alloc_zeros::<f32>(t_n * h)?;
        let mut x_act = (m == 1).then(|| s.alloc_zeros::<u8>(self.max_act_dim.div_ceil(32).max(1) * 40)).transpose()?;
        let mut qkv_tmp = s.alloc_zeros::<f32>(t_n * (self.max_q_dim + 2 * self.max_kv_dim))?;
        let mut q = s.alloc_zeros::<f32>(t_n * self.max_q_dim)?;
        let mut kbuf = s.alloc_zeros::<f32>(t_n * self.max_kv_dim)?;
        let mut vbuf = s.alloc_zeros::<f32>(t_n * self.max_kv_dim)?;
        let mut attn = s.alloc_zeros::<f32>(t_n * self.max_q_dim)?;
        let mut o = s.alloc_zeros::<f32>(t_n * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = s.alloc_zeros::<f32>(t_n * imax)?;
        let mut gate_up = s.alloc_zeros::<f32>(t_n * 2 * imax)?;
        let mut down = s.alloc_zeros::<f32>(t_n * h)?;
        let mut pe = s.alloc_zeros::<f32>((t_n * c.n_ple).max(1))?;
        let mut pe_proj = s.alloc_zeros::<f32>(t_n * h)?;
        let mut moe_sc = if self.has_moe {
            Some(GemmaMoeScratch::allocate(
                s,
                t_n,
                h,
                c.n_experts,
                c.n_experts_used,
                c.expert_intermediate,
                self.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| !m.merged_gate_up)),
            )?)
        } else {
            None
        };

        let (src_swa, src_global) = c.shared_kv_sources();
        let n_kv_tokens = total as u32;

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];
            let nql = lw.n_q_heads;
            let nkv = lw.n_kv_heads;
            let per = nkv * hd;
            let q_dim = nql * hd;
            let own_kv = il < c.own_kv_layers;

            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            if m == 1 && h.is_multiple_of(32) {
                if let Some(act) = &mut x_act {
                    k.quantize_act_q8(act, &normed, (h / 32) as u32)?;
                }
            }
            let act_h = if m == 1 && h.is_multiple_of(32) { x_act.as_ref() } else { None };
            lw.project_qkv(
                k,
                self.gk.as_ref(),
                &normed,
                act_h,
                m,
                hd,
                own_kv,
                &mut q,
                &mut kbuf,
                &mut vbuf,
                &mut qkv_tmp,
            )?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if own_kv {
                k.rms_norm_inplace(&mut kbuf, lw.k_norm.as_ref().unwrap(), c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &self.ones_hd, c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                let off = pos0 * per;
                let n = t_n * per;
                s.memcpy_dtod(&kbuf.slice(0..n), &mut cache.k[il].slice_mut(off..off + n))?;
                s.memcpy_dtod(&vbuf.slice(0..n), &mut cache.v[il].slice_mut(off..off + n))?;
                if m == 1 {
                    k.attn_decode(
                        &mut attn,
                        &q,
                        &cache.k[il],
                        &cache.v[il],
                        pos0 as u32,
                        nql as u32,
                        nkv as u32,
                        hd as u32,
                        1.0,
                        window,
                    )?;
                } else {
                    k.attn_gqa_window_kv(
                        &mut attn,
                        &q,
                        &cache.k[il],
                        &cache.v[il],
                        m,
                        n_kv_tokens,
                        pos0 as u32,
                        nql as u32,
                        nkv as u32,
                        hd as u32,
                        1.0,
                        window,
                    )?;
                }
            } else {
                let src = if swa { src_swa } else { src_global };
                if m == 1 {
                    k.attn_decode(
                        &mut attn,
                        &q,
                        &cache.k[src],
                        &cache.v[src],
                        pos0 as u32,
                        nql as u32,
                        nkv as u32,
                        hd as u32,
                        1.0,
                        window,
                    )?;
                } else {
                    k.attn_gqa_window_kv(
                        &mut attn,
                        &q,
                        &cache.k[src],
                        &cache.v[src],
                        m,
                        n_kv_tokens,
                        pos0 as u32,
                        nql as u32,
                        nkv as u32,
                        hd as u32,
                        1.0,
                        window,
                    )?;
                }
            }
            if m == 1 && q_dim.is_multiple_of(32) {
                if let Some(act) = &mut x_act {
                    k.quantize_act_q8(act, &attn, (q_dim / 32) as u32)?;
                }
                lw.wo.matmul(k, self.gk.as_ref(), &mut o, &attn, x_act.as_ref(), 1)?;
            } else {
                lw.wo.matmul(k, self.gk.as_ref(), &mut o, &attn, None, m)?;
            }
            if m == 1 {
                k.rms_norm_add(&mut x, &o, &lw.post_attn_norm, c.eps, hu)?;
            } else {
                k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?;
                k.add_assign(&mut x, &o, (t_n * h) as u32)?;
            }

            let inter = c.intermediate[il];
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            if m == 1 && h.is_multiple_of(32) {
                if let Some(act) = &mut x_act {
                    k.quantize_act_q8(act, &normed, (h / 32) as u32)?;
                }
                lw.project_ffn_gate_up(
                    k,
                    self.gk.as_ref(),
                    &normed,
                    x_act.as_ref(),
                    1,
                    h,
                    inter,
                    &mut gate,
                    &mut gate_up,
                )?;
                if inter.is_multiple_of(32) {
                    if let Some(act) = &mut x_act {
                        k.quantize_act_q8(act, &gate, (inter / 32) as u32)?;
                    }
                    lw.ffn_down.matmul(k, self.gk.as_ref(), &mut down, &gate, x_act.as_ref(), 1)?;
                } else {
                    lw.ffn_down.matmul(k, self.gk.as_ref(), &mut down, &gate, None, 1)?;
                }
            } else {
                lw.project_ffn_gate_up(k, self.gk.as_ref(), &normed, None, m, h, inter, &mut gate, &mut gate_up)?;
                lw.ffn_down.matmul(k, self.gk.as_ref(), &mut down, &gate, None, m)?;
            }
            if let (Some(moe), Some(msc)) = (lw.moe.as_ref(), moe_sc.as_mut()) {
                run_gemma_moe_ffn(
                    s,
                    k,
                    self.gk.as_ref(),
                    self.i8moe.as_deref(),
                    moe,
                    msc,
                    &x,
                    &mut down,
                    m,
                    h,
                    c.n_experts,
                    c.n_experts_used,
                    c.eps,
                )?;
            }
            if m == 1 {
                k.rms_norm_add(&mut x, &down, &lw.post_ffw_norm, c.eps, hu)?;
            } else {
                k.rms_norm_inplace(&mut down, &lw.post_ffw_norm, c.eps, m, hu)?;
                k.add_assign(&mut x, &down, (t_n * h) as u32)?;
            }

            if !self.no_ple {
                run_ple_layer(
                    k,
                    self.gk.as_ref(),
                    lw,
                    &mut x,
                    &ple_layers[il],
                    &mut pe,
                    &mut pe_proj,
                    x_act.as_mut(),
                    m,
                    h,
                    c.n_ple,
                    c.eps,
                )?;
            }

            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (t_n * h) as u32)?;
            }
        }

        cache.len = total;
        if prof {
            s.synchronize().ok();
            eprintln!("[step] {} layers {:.2}ms", c.n_layers, tl.elapsed().as_secs_f64() * 1e3);
        }
        let th = std::time::Instant::now();
        if !need_logits && !all_logits {
            return Ok(vec![]);
        }
        if all_logits {
            k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
            let mut logits = s.alloc_zeros::<f32>(t_n * c.vocab)?;
            qmm(
                k,
                self.gk.as_ref(),
                self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu),
                &mut logits,
                &normed,
                None,
                m,
            )?;
            if c.final_softcap > 0.0 {
                k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
            }
            s.synchronize()?;
            let all = s.clone_dtoh(&logits)?;
            if prof {
                eprintln!("[step] head(lm) {:.2}ms", th.elapsed().as_secs_f64() * 1e3);
            }
            return Ok((0..t_n).map(|i| all[i * c.vocab..(i + 1) * c.vocab].to_vec()).collect());
        }

        // Only compute logits for the final row (`m = 1`), saving `(t_n - 1) * vocab` GEMM & VRAM!
        let mut last_x = s.alloc_zeros::<f32>(h)?;
        s.memcpy_dtod(&x.slice((t_n - 1) * h..t_n * h), &mut last_x)?;
        let mut last_normed = s.alloc_zeros::<f32>(h)?;
        k.rms_norm(&mut last_normed, &last_x, &self.output_norm, c.eps, 1, hu)?;
        let lm_act = if h.is_multiple_of(32) {
            if x_act.is_none() {
                x_act = Some(s.alloc_zeros::<u8>((h / 32) * 40)?);
            }
            if let Some(act) = &mut x_act {
                k.quantize_act_q8(act, &last_normed, (h / 32) as u32)?;
            }
            x_act.as_ref()
        } else {
            None
        };
        let mut logits = s.alloc_zeros::<f32>(c.vocab)?;
        qmm(
            k,
            self.gk.as_ref(),
            self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu),
            &mut logits,
            &last_normed,
            lm_act,
            1,
        )?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, c.vocab as u32)?;
        }
        s.synchronize()?;
        let row = s.clone_dtoh(&logits)?;
        if prof {
            eprintln!("[step] head(lm) {:.2}ms", th.elapsed().as_secs_f64() * 1e3);
        }
        Ok(vec![row])
    }

    /// Incremental forward for one sequence, managing its persistent KV cache.
    fn forward_cached(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        embed_overrides: &[(usize, Arc<Vec<f32>>)],
        need_logits: bool,
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let mut cache = match self.caches.remove(&seq) {
            Some(c) => c,
            None => self.alloc_cache((pos0 + new_tokens.len()).max(256))?,
        };
        let r = self.step(&mut cache, pos0, new_tokens, embed_overrides, need_logits, all_logits);
        self.caches.insert(seq, cache);
        r
    }

    /// **Continuous-batching decode**: `B` sequences each decode one token this step.
    fn forward_batched(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let b = items.len();
        let h = c.hidden;
        let m = b as u32;
        let hu = h as u32;

        let mut caches: Vec<KvCache> = Vec::with_capacity(b);
        let mut positions: Vec<u32> = Vec::with_capacity(b);
        let mut tokens: Vec<u32> = Vec::with_capacity(b);
        for it in items {
            let pos0 = it.start_pos;
            let mut cache = match self.caches.remove(&it.seq) {
                Some(c) => c,
                None => self.alloc_cache((pos0 + 1).max(256))?,
            };
            if pos0 < cache.len {
                cache.len = pos0;
            } else if pos0 > cache.len {
                bail!("kv cache gap: pos0 {pos0} > cached len {} (prefix caching must be off)", cache.len);
            }
            self.ensure_cap(&mut cache, pos0 + 1)?;
            caches.push(cache);
            positions.push(pos0 as u32);
            tokens.push(it.tokens[0]);
        }

        let s = &self.s;
        let k = &self.k;

        for &tok in &tokens {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
        }
        let prof = std::env::var_os("TLLM_PROFILE").is_some();
        let tp = std::time::Instant::now();
        let ids_dev = s.clone_htod(&tokens)?;
        let mut x = s.alloc_zeros::<f32>(b * h)?;
        self.token_embd_gpu.gather(k, &mut x, &ids_dev, m)?;
        k.scale(&mut x, (h as f32).sqrt(), (b * h) as u32)?;
        let ple_layers = self.build_ple(&tokens, &ids_dev, &x)?;
        if prof {
            s.synchronize().ok();
            eprintln!("[batch] embed+ple {:.2}ms", tp.elapsed().as_secs_f64() * 1e3);
        }
        let tl = std::time::Instant::now();

        let (cos_g, sin_g) =
            rope_neox_tables_at(&positions, c.head_dim_global, c.rope_base_global, self.rope_freqs.as_deref());
        let (cos_s, sin_s) = rope_neox_tables_at(&positions, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (s.clone_htod(&cos_g)?, s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (s.clone_htod(&cos_s)?, s.clone_htod(&sin_s)?);
        let pos_dev = s.clone_htod(&positions)?;

        let mut normed = s.alloc_zeros::<f32>(b * h)?;
        let mut qkv_tmp = s.alloc_zeros::<f32>(b * (self.max_q_dim + 2 * self.max_kv_dim))?;
        let mut q = s.alloc_zeros::<f32>(b * self.max_q_dim)?;
        let mut kbuf = s.alloc_zeros::<f32>(b * self.max_kv_dim)?;
        let mut vbuf = s.alloc_zeros::<f32>(b * self.max_kv_dim)?;
        let mut attn = s.alloc_zeros::<f32>(b * self.max_q_dim)?;
        let mut o = s.alloc_zeros::<f32>(b * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = s.alloc_zeros::<f32>(b * imax)?;
        let mut gate_up = s.alloc_zeros::<f32>(b * 2 * imax)?;
        let mut down = s.alloc_zeros::<f32>(b * h)?;
        let mut pe = s.alloc_zeros::<f32>((b * c.n_ple).max(1))?;
        let mut pe_proj = s.alloc_zeros::<f32>(b * h)?;
        let mut moe_sc = if self.has_moe {
            Some(GemmaMoeScratch::allocate(
                s,
                b,
                h,
                c.n_experts,
                c.n_experts_used,
                c.expert_intermediate,
                self.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| !m.merged_gate_up)),
            )?)
        } else {
            None
        };

        let mut kptr_dev: Vec<CudaSlice<u64>> = Vec::with_capacity(c.own_kv_layers);
        let mut vptr_dev: Vec<CudaSlice<u64>> = Vec::with_capacity(c.own_kv_layers);
        for il in 0..c.own_kv_layers {
            let kps: Vec<u64> = (0..b).map(|bi| caches[bi].k_ptr[il]).collect();
            let vps: Vec<u64> = (0..b).map(|bi| caches[bi].v_ptr[il]).collect();
            kptr_dev.push(s.clone_htod(&kps)?);
            vptr_dev.push(s.clone_htod(&vps)?);
        }

        let (src_swa, src_global) = c.shared_kv_sources();

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];
            let nql = lw.n_q_heads;
            let nkv = lw.n_kv_heads;
            let per = nkv * hd;
            let own_kv = il < c.own_kv_layers;

            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            lw.project_qkv(
                k,
                self.gk.as_ref(),
                &normed,
                None,
                m,
                hd,
                own_kv,
                &mut q,
                &mut kbuf,
                &mut vbuf,
                &mut qkv_tmp,
            )?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (b * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if own_kv {
                k.rms_norm_inplace(&mut kbuf, lw.k_norm.as_ref().unwrap(), c.eps, (b * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &self.ones_hd, c.eps, (b * nkv) as u32, hd as u32)?;
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                k.kv_append_batched(&kptr_dev[il], &vptr_dev[il], &kbuf, &vbuf, &pos_dev, m, per as u32)?;
                k.attn_decode_batched(
                    &mut attn,
                    &q,
                    &kptr_dev[il],
                    &vptr_dev[il],
                    &pos_dev,
                    m,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                )?;
            } else {
                let src = if swa { src_swa } else { src_global };
                k.attn_decode_batched(
                    &mut attn,
                    &q,
                    &kptr_dev[src],
                    &vptr_dev[src],
                    &pos_dev,
                    m,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                )?;
            }
            lw.wo.matmul(k, self.gk.as_ref(), &mut o, &attn, None, m)?;
            k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &o, (b * h) as u32)?;

            let inter = c.intermediate[il];
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            lw.project_ffn_gate_up(k, self.gk.as_ref(), &normed, None, m, h, inter, &mut gate, &mut gate_up)?;
            lw.ffn_down.matmul(k, self.gk.as_ref(), &mut down, &gate, None, m)?;
            if let (Some(moe), Some(msc)) = (lw.moe.as_ref(), moe_sc.as_mut()) {
                run_gemma_moe_ffn(
                    s,
                    k,
                    self.gk.as_ref(),
                    self.i8moe.as_deref(),
                    moe,
                    msc,
                    &x,
                    &mut down,
                    m,
                    h,
                    c.n_experts,
                    c.n_experts_used,
                    c.eps,
                )?;
            }
            k.rms_norm_inplace(&mut down, &lw.post_ffw_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &down, (b * h) as u32)?;

            if !self.no_ple {
                run_ple_layer(
                    k,
                    self.gk.as_ref(),
                    lw,
                    &mut x,
                    &ple_layers[il],
                    &mut pe,
                    &mut pe_proj,
                    None,
                    m,
                    h,
                    c.n_ple,
                    c.eps,
                )?;
            }

            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (b * h) as u32)?;
            }
        }

        if prof {
            s.synchronize().ok();
            eprintln!("[batch] {} layers {:.2}ms", c.n_layers, tl.elapsed().as_secs_f64() * 1e3);
        }
        let th = std::time::Instant::now();
        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        let mut logits = s.alloc_zeros::<f32>(b * c.vocab)?;
        qmm(
            k,
            self.gk.as_ref(),
            self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu),
            &mut logits,
            &normed,
            None,
            m,
        )?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (b * c.vocab) as u32)?;
        }
        s.synchronize()?;
        if prof {
            eprintln!("[batch] head {:.2}ms", th.elapsed().as_secs_f64() * 1e3);
        }
        let all = s.clone_dtoh(&logits)?;

        for (it, mut cache) in items.iter().zip(caches) {
            cache.len = it.start_pos + 1;
            self.caches.insert(it.seq, cache);
        }
        Ok((0..b).map(|bi| all[bi * c.vocab..(bi + 1) * c.vocab].to_vec()).collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn step_paged(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        embed_overrides: &[(usize, Arc<Vec<f32>>)],
        block_table: &[u32],
        need_logits: bool,
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let out =
            self.step_paged_step(seq, pos0, new_tokens, embed_overrides, block_table, need_logits, all_logits, false)?;
        Ok(out
            .into_iter()
            .map(|sl| match sl {
                StepLogits::Full(r) => r,
                StepLogits::GreedyToken(_) => unreachable!("fast_greedy=false"),
            })
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decode_batch_step(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        seq_lens: &[u32],
        all_slots: &[u32],
        btables: &[&[u32]],
        fast_greedy: &[bool],
    ) -> Result<Vec<StepLogits>> {
        let out = self.run_decode_batch_step_s(tokens, positions, seq_lens, all_slots, btables, fast_greedy, &[])?;
        Ok(out
            .into_iter()
            .map(|o| match o {
                StepOutput::Logits(l) => l,
                StepOutput::Candidates(_) => unreachable!("no device sampling requested"),
            })
            .collect())
    }

    /// The batched decode step, plus exact device sampling for rows with `sampling[bi]` set
    /// (`sample_candidates_f32` after the graph; only `O(K)` floats per row come back, and full
    /// rows are downloaded only for rows whose filters the candidates cannot prove).
    #[allow(clippy::too_many_arguments)]
    fn run_decode_batch_step_s(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        seq_lens: &[u32],
        all_slots: &[u32],
        btables: &[&[u32]],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        let b_actual = tokens.len();
        let all_fast_greedy = fast_greedy.len() == b_actual && fast_greedy.iter().all(|&fg| fg);
        let max_blks = btables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        // Finer graph buckets than powers of two (padded rows cost real GEMV / attention work):
        // `TLLM_GEMMA_FINE_BUCKETS=0` restores 1/2/4/8/16/32/64.
        static FINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fine = *FINE.get_or_init(|| !std::env::var("TLLM_GEMMA_FINE_BUCKETS").is_ok_and(|v| v == "0"));
        let b_cap_cand = if fine {
            match b_actual {
                0..=4 => b_actual.max(1),
                5..=6 => 6,
                7..=8 => 8,
                9..=12 => 12,
                13..=16 => 16,
                17..=24 => 24,
                25..=32 => 32,
                33..=48 => 48,
                _ => MAX_DECODE_BATCH,
            }
        } else {
            match b_actual {
                0 | 1 => 1,
                2 => 2,
                3..=4 => 4,
                5..=8 => 8,
                9..=16 => 16,
                17..=32 => 32,
                _ => MAX_DECODE_BATCH,
            }
        };
        let bt_cap_cand = max_blks.next_power_of_two().max(8);
        let prof_on = std::env::var("TLLM_GEMMA_PROF").is_ok_and(|v| v == "1" || v == "2");
        let can_graph = !prof_on
            && !self.has_tiered_moe
            && self.cuda_graphs
            && self.is_capturable
            && b_cap_cand <= self.cuda_graph_max_bs
            && (self.no_ple || self.ple_token_embd_gpu.is_some())
            && b_cap_cand * bt_cap_cand <= self.ws.btable.len();
        let (b_run, bt_stride) = if can_graph { (b_cap_cand, bt_cap_cand) } else { (b_actual, max_blks) };

        let Self {
            cfg: c,
            k,
            s,
            layers,
            output_norm,
            token_embd_gpu,
            output_gpu,
            ple_proj_w_gpu,
            ple_token_embd_gpu,
            pn_gpu,
            ones_hd,
            inv_freqs_global,
            inv_freqs_swa,
            skip_greedy_softcap,
            no_ple,
            i8moe,
            ws,
            g,
            paged_kv,
            gk,
            ..
        } = self;
        let skip_softcap = all_fast_greedy && *skip_greedy_softcap;
        let kv_pool = paged_kv.as_mut().unwrap();
        let sink_blk = kv_pool.sink_block();
        let sink_slot = kv_pool.sink_slot();

        if b_run * bt_stride > ws.btable.len() {
            ws.decode_graphs.clear();
            ws.btable = s.alloc_zeros::<u32>((b_run * bt_stride).next_power_of_two())?;
        }

        ws.tokens_pad_h[..b_actual].copy_from_slice(tokens);
        ws.tokens_pad_h[b_actual..b_run].fill(0);
        ws.slots_pad_h[..b_actual].copy_from_slice(all_slots);
        ws.slots_pad_h[b_actual..b_run].fill(sink_slot);
        ws.lens_pad_h[..b_actual].copy_from_slice(seq_lens);
        ws.lens_pad_h[b_actual..b_run].fill(0);
        ws.pos_pad_h[..b_actual].copy_from_slice(positions);
        ws.pos_pad_h[b_actual..b_run].fill(0);

        let flat_len = b_run * bt_stride;
        if ws.flat_bt_h.len() < flat_len {
            ws.flat_bt_h.resize(flat_len, sink_blk);
        }
        for (bi, bt) in btables.iter().enumerate() {
            let row_off = bi * bt_stride;
            let len = bt.len();
            ws.flat_bt_h[row_off..row_off + len].copy_from_slice(bt);
            if len < bt_stride {
                ws.flat_bt_h[row_off + len..row_off + bt_stride].fill(sink_blk);
            }
        }
        if b_actual < b_run {
            ws.flat_bt_h[b_actual * bt_stride..flat_len].fill(sink_blk);
        }

        let half_g = inv_freqs_global.len();
        let half_s = inv_freqs_swa.len();
        fill_rope_at(
            inv_freqs_global,
            &ws.pos_pad_h[..b_run],
            b_actual,
            &mut ws.cos_g_h[..b_run * half_g],
            &mut ws.sin_g_h[..b_run * half_g],
        );
        fill_rope_at(
            inv_freqs_swa,
            &ws.pos_pad_h[..b_run],
            b_actual,
            &mut ws.cos_s_h[..b_run * half_s],
            &mut ws.sin_s_h[..b_run * half_s],
        );

        ws.pinned.upload_async(s, &ws.tokens_pad_h[..b_run], &mut ws.ids.slice_mut(0..b_run))?;
        ws.pinned.upload_async(s, &ws.slots_pad_h[..b_run], &mut ws.slots.slice_mut(0..b_run))?;
        ws.pinned.upload_async(s, &ws.lens_pad_h[..b_run], &mut ws.seq_lens.slice_mut(0..b_run))?;
        ws.pinned.upload_async(s, &ws.flat_bt_h[..flat_len], &mut ws.btable.slice_mut(0..flat_len))?;
        ws.pinned.upload_async(s, &ws.cos_g_h[..b_run * half_g], &mut ws.cos_g.slice_mut(0..b_run * half_g))?;
        ws.pinned.upload_async(s, &ws.sin_g_h[..b_run * half_g], &mut ws.sin_g.slice_mut(0..b_run * half_g))?;
        ws.pinned.upload_async(s, &ws.cos_s_h[..b_run * half_s], &mut ws.cos_s.slice_mut(0..b_run * half_s))?;
        ws.pinned.upload_async(s, &ws.sin_s_h[..b_run * half_s], &mut ws.sin_s.slice_mut(0..b_run * half_s))?;

        let emit_body = |ws: &mut GemmaDecodeWorkspace, kv_pool: &mut PagedKvPool| -> Result<()> {
            let h = c.hidden;
            let m = b_run as u32;
            let hu = h as u32;
            let mut prof = GEMMA_PROF
                .with(|p| std::mem::replace(&mut *p.borrow_mut(), SecProf { on: false, ..SecProf::labeled("", 1) }));
            prof.start(s);
            token_embd_gpu.gather(k, &mut ws.x, &ws.ids, m)?;
            k.scale(&mut ws.x, (h as f32).sqrt(), (b_run * h) as u32)?;
            let ple_src = if !*no_ple {
                compute_ple_fast_into(
                    c,
                    k,
                    gk.as_ref(),
                    s,
                    ple_proj_w_gpu.as_ref().context("missing ple_proj_w_gpu")?,
                    ple_token_embd_gpu.as_ref(),
                    pn_gpu.as_ref().context("missing pn_gpu")?,
                    g,
                    &ws.tokens_pad_h[..b_run],
                    &ws.ids,
                    &ws.x,
                    Some(&mut ws.x_act),
                    None,
                    &mut ws.ple_proj_full,
                    &mut ws.ple_tok_full,
                    &mut ws.ple_layers,
                )?
            } else {
                PleSource::Layers
            };
            let (src_swa, src_global) = c.shared_kv_sources();
            prof.mark(s, 0);

            let lm_w = output_gpu.as_ref().unwrap_or(token_embd_gpu);
            let lm_uses_q8 = quant_uses_act_q8_m(lm_w, m) && h.is_multiple_of(32);
            // Tracks whether the previous layer's residual add was deferred to fuse into the next RMSNorm+Q8.
            let mut fused_next_act = false;

            for (il, lw) in layers.iter().enumerate().take(c.n_layers) {
                let hd = c.head_dim(il);
                let swa = c.is_swa[il];
                let (cos, sin) = if swa { (&ws.cos_s, &ws.sin_s) } else { (&ws.cos_g, &ws.sin_g) };
                let window = if swa { c.sliding_window } else { 0 };
                let nql = lw.n_q_heads;
                let nkv = lw.n_kv_heads;
                let q_dim = nql * hd;
                let own_kv = il < c.own_kv_layers;

                let act_h = if fused_next_act {
                    fused_next_act = false;
                    Some(&ws.x_act)
                } else if lw.qkv_uses_act_q8_m(own_kv, m) && h.is_multiple_of(32) {
                    k.rms_norm_quantize_q8(&mut ws.x_act, None, &ws.x, &lw.attn_norm, c.eps, m, hu)?;
                    Some(&ws.x_act)
                } else {
                    k.rms_norm(&mut ws.normed, &ws.x, &lw.attn_norm, c.eps, m, hu)?;
                    None
                };
                let fused_qkv = match gk.as_ref().filter(|g| g.has_qkv_post(hd)) {
                    Some(g) => {
                        qkv_fused_decode(
                            k,
                            gk.as_ref(),
                            g,
                            s,
                            lw,
                            il,
                            kv_pool,
                            &ws.normed,
                            act_h,
                            &mut ws.qkv_tmp,
                            &mut ws.q,
                            &mut ws.kbuf,
                            &mut ws.vbuf,
                            &ws.slots,
                            cos,
                            sin,
                            m,
                            hd,
                            own_kv,
                            c.eps,
                        )?;
                        true
                    }
                    None => false,
                };
                if !fused_qkv {
                    lw.project_qkv(
                        k,
                        gk.as_ref(),
                        &ws.normed,
                        act_h,
                        m,
                        hd,
                        own_kv,
                        &mut ws.q,
                        &mut ws.kbuf,
                        &mut ws.vbuf,
                        &mut ws.qkv_tmp,
                    )?;
                    k.rms_norm_inplace(&mut ws.q, &lw.q_norm, c.eps, (b_run * nql) as u32, hd as u32)?;
                    k.rope_neox(&mut ws.q, cos, sin, m, nql as u32, hd as u32)?;
                    if own_kv {
                        k.rms_norm_inplace(
                            &mut ws.kbuf,
                            lw.k_norm.as_ref().unwrap(),
                            c.eps,
                            (b_run * nkv) as u32,
                            hd as u32,
                        )?;
                        k.rms_norm_inplace(&mut ws.vbuf, ones_hd, c.eps, (b_run * nkv) as u32, hd as u32)?;
                        k.rope_neox(&mut ws.kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                        kv_pool.write_layer(k, il, &ws.kbuf, &ws.vbuf, &ws.slots, m)?;
                    }
                }
                let kv_il = if own_kv {
                    il
                } else if swa {
                    src_swa
                } else {
                    src_global
                };
                prof.mark(s, 1);
                let want_wo_act = lw.wo.uses_dp4a() && q_dim.is_multiple_of(32);
                let wrote_act = paged_decode_maybe_act(
                    k,
                    gk.as_ref(),
                    &mut ws.attn,
                    if want_wo_act { Some(&mut ws.x_act) } else { None },
                    &ws.q,
                    &kv_pool.k_pools[kv_il],
                    &kv_pool.v_pools[kv_il],
                    &ws.btable,
                    &ws.seq_lens,
                    m,
                    bt_stride as u32,
                    kv_pool.block_size as u32,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
                prof.mark(s, 2);

                if want_wo_act {
                    if !wrote_act {
                        k.quantize_act_q8(&mut ws.x_act, &ws.attn, m * (q_dim as u32 / 32))?;
                    }
                    lw.wo.matmul(k, gk.as_ref(), &mut ws.o, &ws.attn, Some(&ws.x_act), m)?;
                } else {
                    lw.wo.matmul(k, gk.as_ref(), &mut ws.o, &ws.attn, None, m)?;
                }
                let inter = c.intermediate[il];
                let ffn_q8 = lw.ffn_uses_act_q8_m(m) && h.is_multiple_of(32);
                let g_pan = gk.as_ref().filter(|g| g.post_add_norm_quant_q8_ok());
                let g_paq = gk.as_ref().filter(|g| g.post_add_quant_q8_ok());
                if ffn_q8 {
                    if let Some(g) = g_pan {
                        g.post_add_norm_quant_q8(
                            &mut ws.x_act,
                            None,
                            &mut ws.x,
                            &ws.o,
                            &lw.post_attn_norm,
                            &lw.ffn_norm,
                            c.eps,
                            1.0,
                            m,
                            hu,
                        )?;
                        prof.mark(s, 3);
                    } else if m == 1 {
                        k.rms_norm_add(&mut ws.x, &ws.o, &lw.post_attn_norm, c.eps, hu)?;
                        prof.mark(s, 3);
                        k.rms_norm_quantize_q8(&mut ws.x_act, None, &ws.x, &lw.ffn_norm, c.eps, 1, hu)?;
                    } else {
                        k.rms_norm_inplace(&mut ws.o, &lw.post_attn_norm, c.eps, m, hu)?;
                        k.rms_norm_add_quantize_q8(&mut ws.x_act, None, &mut ws.x, &ws.o, &lw.ffn_norm, c.eps, m, hu)?;
                        prof.mark(s, 3);
                    }
                } else if m == 1 {
                    k.rms_norm_add(&mut ws.x, &ws.o, &lw.post_attn_norm, c.eps, hu)?;
                    prof.mark(s, 3);
                    k.rms_norm(&mut ws.normed, &ws.x, &lw.ffn_norm, c.eps, 1, hu)?;
                } else {
                    k.rms_norm_inplace(&mut ws.o, &lw.post_attn_norm, c.eps, m, hu)?;
                    k.add_assign(&mut ws.x, &ws.o, (b_run * h) as u32)?;
                    prof.mark(s, 3);
                    k.rms_norm(&mut ws.normed, &ws.x, &lw.ffn_norm, c.eps, m, hu)?;
                }
                lw.project_ffn_gate_up_and_down(
                    k,
                    gk.as_ref(),
                    &ws.normed,
                    &mut ws.x_act,
                    ffn_q8,
                    m,
                    h,
                    inter,
                    &mut ws.gate,
                    &mut ws.gate_up,
                    &mut ws.down,
                    (m == 1).then_some(&mut ws.ffn_act),
                )?;
                if let (Some(moe), Some(msc)) = (lw.moe.as_ref(), ws.moe_scratch.as_mut()) {
                    run_gemma_moe_ffn(
                        s,
                        k,
                        gk.as_ref(),
                        i8moe.as_deref(),
                        moe,
                        msc,
                        &ws.x,
                        &mut ws.down,
                        m,
                        h,
                        c.n_experts,
                        c.n_experts_used,
                        c.eps,
                    )?;
                }
                let unit_scale = (lw.out_scale - 1.0).abs() <= f32::EPSILON;
                // Wave 11C: `gemma_post_add_norm_quant_q8` fuses `lw.out_scale`, unlocking
                // inter-layer fusion on all 42 layers of Gemma 4 E4B (previously gated out by `unit_scale`).
                let next_norm_q8 = if h.is_multiple_of(32) && (g_pan.is_some() || (unit_scale && m > 1)) {
                    if il + 1 < c.n_layers {
                        layers[il + 1]
                            .qkv_uses_act_q8_m(il + 1 < c.own_kv_layers, m)
                            .then_some(&layers[il + 1].attn_norm)
                    } else {
                        lm_uses_q8.then_some(&*output_norm)
                    }
                } else {
                    None
                };
                if !*no_ple {
                    let ple_f32_m1 = m == 1 && lw.ple_inp_gate_f32.is_some() && lw.ple_proj_f32.is_some();
                    let ple_in_q8 = !ple_f32_m1
                        && lw.ple_inp_gate.as_ref().is_some_and(GemmaWeight::uses_dp4a)
                        && h.is_multiple_of(32);
                    let x_pre_quant = if ple_in_q8 {
                        if let Some(g) = g_paq {
                            g.post_add_quant_q8(&mut ws.x_act, &mut ws.x, &ws.down, &lw.post_ffw_norm, c.eps, m, hu)?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !x_pre_quant {
                        if m == 1 {
                            k.rms_norm_add(&mut ws.x, &ws.down, &lw.post_ffw_norm, c.eps, hu)?;
                        } else {
                            k.rms_norm_inplace(&mut ws.down, &lw.post_ffw_norm, c.eps, m, hu)?;
                            k.add_assign(&mut ws.x, &ws.down, (b_run * h) as u32)?;
                        }
                    }
                    prof.mark(s, 4);
                    let defer = next_norm_q8.is_some();
                    let skip_post = defer && g_pan.is_some();
                    run_ple_layer_from_src(
                        s,
                        k,
                        gk.as_ref(),
                        lw,
                        il,
                        ple_src,
                        &ws.ple_proj_full,
                        &ws.ple_tok_full,
                        &ws.ple_layers,
                        &mut ws.x,
                        &mut ws.pe,
                        &mut ws.pe_proj,
                        Some(&mut ws.x_act),
                        m,
                        h,
                        c.n_ple,
                        c.eps,
                        x_pre_quant,
                        defer,
                        skip_post,
                    )?;
                    if let Some(nw) = next_norm_q8 {
                        if let Some(g) = g_pan {
                            g.post_add_norm_quant_q8(
                                &mut ws.x_act,
                                None,
                                &mut ws.x,
                                &ws.pe_proj,
                                lw.ple_post_norm.as_ref().context("missing ple_post_norm")?,
                                nw,
                                c.eps,
                                lw.out_scale,
                                m,
                                hu,
                            )?;
                        } else {
                            k.rms_norm_add_quantize_q8(&mut ws.x_act, None, &mut ws.x, &ws.pe_proj, nw, c.eps, m, hu)?;
                        }
                        fused_next_act = true;
                    } else if !unit_scale {
                        k.scale(&mut ws.x, lw.out_scale, (b_run * h) as u32)?;
                    }
                } else {
                    if let Some(nw) = next_norm_q8 {
                        if let Some(g) = g_pan {
                            g.post_add_norm_quant_q8(
                                &mut ws.x_act,
                                None,
                                &mut ws.x,
                                &ws.down,
                                &lw.post_ffw_norm,
                                nw,
                                c.eps,
                                lw.out_scale,
                                m,
                                hu,
                            )?;
                        } else {
                            k.rms_norm_inplace(&mut ws.down, &lw.post_ffw_norm, c.eps, m, hu)?;
                            k.rms_norm_add_quantize_q8(&mut ws.x_act, None, &mut ws.x, &ws.down, nw, c.eps, m, hu)?;
                        }
                        fused_next_act = true;
                    } else {
                        if m == 1 {
                            k.rms_norm_add(&mut ws.x, &ws.down, &lw.post_ffw_norm, c.eps, hu)?;
                        } else {
                            k.rms_norm_inplace(&mut ws.down, &lw.post_ffw_norm, c.eps, m, hu)?;
                            k.add_assign(&mut ws.x, &ws.down, (b_run * h) as u32)?;
                        }
                        if !unit_scale {
                            k.scale(&mut ws.x, lw.out_scale, (b_run * h) as u32)?;
                        }
                    }
                    prof.mark(s, 4);
                }
                prof.mark(s, 5);
            }

            let lm_act = if fused_next_act {
                Some(&ws.x_act)
            } else if lm_uses_q8 {
                k.rms_norm_quantize_q8(&mut ws.x_act, None, &ws.x, output_norm, c.eps, m, hu)?;
                Some(&ws.x_act)
            } else {
                k.rms_norm(&mut ws.normed, &ws.x, output_norm, c.eps, m, hu)?;
                None
            };
            let logits_dst = if b_run == 1 { &mut ws.logits_1 } else { &mut ws.logits_batch };
            qmm(k, gk.as_ref(), lm_w, logits_dst, &ws.normed, lm_act, m)?;
            if c.final_softcap > 0.0 && !skip_softcap {
                k.softcap(logits_dst, c.final_softcap, (b_run * c.vocab) as u32)?;
            }
            if all_fast_greedy {
                k.argmax_rows(&mut ws.argmax_ids, logits_dst, m, c.vocab as u32)?;
            }
            prof.mark(s, 6);
            prof.end_step(b_actual);
            GEMMA_PROF.with(|p| *p.borrow_mut() = prof);
            Ok(())
        };

        if can_graph {
            let key = (b_run, bt_stride, all_fast_greedy);
            match ws.decode_graphs.remove(&key) {
                None => {
                    emit_body(ws, kv_pool)?;
                    ws.decode_graphs.insert(key, GraphSlot::Warmed);
                }
                Some(GraphSlot::Warmed) => {
                    s.synchronize()?;
                    s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                    let rec = emit_body(ws, kv_pool);
                    let cap = s.end_capture(sys::CUgraphInstantiate_flags(0));
                    match (rec, cap) {
                        (Ok(()), Ok(Some(gr))) => {
                            s.context().bind_to_thread()?;
                            gr.launch()?;
                            ws.decode_graphs.insert(key, GraphSlot::Captured(SendCudaGraph(gr)));
                        }
                        (r, c_res) => {
                            let c_err = c_res.err();
                            tracing::warn!(
                                "Gemma CUDA graph capture ({b_run}, {bt_stride}, {all_fast_greedy}) disabled: {:?} / {:?}",
                                r.err(),
                                c_err
                            );
                            ws.decode_graphs.insert(key, GraphSlot::Disabled);
                            emit_body(ws, kv_pool)?;
                        }
                    }
                }
                Some(GraphSlot::Captured(gr)) => {
                    s.context().bind_to_thread()?;
                    gr.0.launch()?;
                    ws.decode_graphs.insert(key, GraphSlot::Captured(gr));
                }
                Some(GraphSlot::Disabled) => {
                    ws.decode_graphs.insert(key, GraphSlot::Disabled);
                    emit_body(ws, kv_pool)?;
                }
            }
        } else {
            emit_body(ws, kv_pool)?;
        }

        if all_fast_greedy {
            s.memcpy_dtoh(&ws.argmax_ids.slice(0..b_actual), &mut ws.argmax_ids_h[..b_actual])?;
            return Ok(ws.argmax_ids_h[..b_actual]
                .iter()
                .map(|&t| StepOutput::Logits(StepLogits::GreedyToken(t)))
                .collect());
        }
        let v = c.vocab;
        let logits_dev = if b_run == 1 { &ws.logits_1 } else { &ws.logits_batch };
        let mut out: Vec<Option<StepOutput>> = vec![None; b_actual];
        let use_dev = sampling.iter().take(b_actual).any(Option::is_some) && k.has_sample_candidates();
        if use_dev {
            if ws.samp.is_none() {
                ws.samp = Some(SampleBufs {
                    out: s.alloc_zeros::<f32>(MAX_DECODE_BATCH * SAMPLE_OUT_STRIDE)?,
                    inv_t: s.alloc_zeros::<f32>(MAX_DECODE_BATCH)?,
                    seed: s.alloc_zeros::<u64>(MAX_DECODE_BATCH)?,
                    out_h: vec![0.0; MAX_DECODE_BATCH * SAMPLE_OUT_STRIDE],
                });
            }
            let sb = ws.samp.as_mut().unwrap();
            let mut inv_t = [1.0f32; MAX_DECODE_BATCH];
            let mut seeds = [0u64; MAX_DECODE_BATCH];
            for bi in 0..b_actual {
                if let Some(Some(rs)) = sampling.get(bi) {
                    inv_t[bi] = rs.inv_temperature();
                    seeds[bi] = rs.seed;
                }
            }
            ws.pinned.upload_async(s, &inv_t[..b_actual], &mut sb.inv_t.slice_mut(0..b_actual))?;
            ws.pinned.upload_async(s, &seeds[..b_actual], &mut sb.seed.slice_mut(0..b_actual))?;
            let kwant = device_sample_kwant();
            k.sample_candidates(
                &mut sb.out,
                logits_dev,
                &sb.inv_t,
                &sb.seed,
                b_actual as u32,
                v as u32,
                v as u32,
                kwant,
            )?;
            let words = b_actual * SAMPLE_OUT_STRIDE;
            s.memcpy_dtoh(&sb.out.slice(0..words), &mut sb.out_h[..words])?;
            s.synchronize()?;
            for (bi, slot) in out.iter_mut().enumerate() {
                let cand = parse_sample_row(&sb.out_h[bi * SAMPLE_OUT_STRIDE..(bi + 1) * SAMPLE_OUT_STRIDE], v);
                if fast_greedy.get(bi).copied().unwrap_or(false) {
                    if let Some(&t) = cand.ids.first() {
                        *slot = Some(StepOutput::Logits(StepLogits::GreedyToken(t)));
                    }
                } else if let Some(Some(rs)) = sampling.get(bi) {
                    if tllm_core::device_sample::plan(&cand, rs).is_some() {
                        *slot = Some(StepOutput::Candidates(Box::new(cand)));
                    }
                }
            }
        }
        let need: Vec<usize> = (0..b_actual).filter(|&bi| out[bi].is_none()).collect();
        if !need.is_empty() {
            let n = need.len() * v;
            if ws.logits_h.as_ref().is_none_or(|p| p.len() < b_actual * v) {
                ws.logits_h = None;
                // SAFETY: plain page-locked allocation; every element read below is first written
                // by the DMA that precedes the read (`as_slice` waits on its event).
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
                ws.logits_h = Some(unsafe { s.context().alloc_pinned_with_flags::<f32>(b_actual * v, 0)? });
            }
            let pinned = ws.logits_h.as_mut().unwrap();
            if need.len() == b_actual {
                s.memcpy_dtoh(&logits_dev.slice(0..n), pinned)?;
            } else {
                // Only the rows the candidates could not serve (one DMA per row).
                let dst = pinned.as_mut_slice()?;
                for (j, &bi) in need.iter().enumerate() {
                    s.memcpy_dtoh(&logits_dev.slice(bi * v..(bi + 1) * v), &mut dst[j * v..(j + 1) * v])?;
                }
            }
            s.synchronize()?;
            s.context().check_err()?;
            let all = &pinned.as_slice()?[..n];
            for (j, &bi) in need.iter().enumerate() {
                let row = &all[j * v..(j + 1) * v];
                out[bi] = Some(StepOutput::Logits(if fast_greedy.get(bi).copied().unwrap_or(false) {
                    StepLogits::GreedyToken(argmax_u32(row))
                } else {
                    StepLogits::Full(row.to_vec())
                }));
            }
        }
        Ok(out.into_iter().map(|o| o.expect("every row filled")).collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn step_paged_step(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        embed_overrides: &[(usize, Arc<Vec<f32>>)],
        block_table: &[u32],
        need_logits: bool,
        all_logits: bool,
        fast_greedy: bool,
    ) -> Result<Vec<StepLogits>> {
        if new_tokens.is_empty() {
            return Ok(vec![]);
        }
        let t_n = new_tokens.len();
        for &tok in new_tokens {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
        }
        // Zero-allocation single-token decode fast path (`m == 1`): borrows `block_table` directly
        // and computes the physical KV slot inline (uses `(1, bt_cap, fast_greedy)` CUDA graphs!).
        if t_n == 1 && embed_overrides.is_empty() && !all_logits && need_logits {
            if !block_table.is_empty() {
                let bs = self.paged_kv.as_ref().unwrap().block_size;
                let b_idx = pos0 / bs;
                if b_idx >= block_table.len() {
                    bail!("paged kv slot out of bounds: pos {pos0} >= {} blocks * {bs}", block_table.len());
                }
                let slot = block_table[b_idx] * (bs as u32) + ((pos0 % bs) as u32);
                return self.run_decode_batch_step(
                    new_tokens,
                    &[pos0 as u32],
                    &[(pos0 + 1) as u32],
                    &[slot],
                    &[block_table],
                    &[fast_greedy],
                );
            }
            let btable = self.ensure_block_table(seq, pos0 + 1, block_table);
            let bs = self.paged_kv.as_ref().unwrap().block_size;
            let slot = btable[pos0 / bs] * (bs as u32) + ((pos0 % bs) as u32);
            return self.run_decode_batch_step(
                new_tokens,
                &[pos0 as u32],
                &[(pos0 + 1) as u32],
                &[slot],
                &[btable.as_slice()],
                &[fast_greedy],
            );
        }
        let btable = self.ensure_block_table(seq, pos0 + t_n, block_table);
        let slots = self.paged_kv.as_ref().unwrap().build_slots(&btable, pos0, t_n)?;

        // Fast zero-allocation path for `t_n <= MAX_DECODE_BATCH` (`m = K + 1` verify_draft, short prefills).
        if t_n <= MAX_DECODE_BATCH {
            let Self {
                cfg: c,
                k,
                s,
                layers,
                output_norm,
                token_embd_gpu,
                output_gpu,
                ple_proj_w_gpu,
                ple_token_embd_gpu,
                pn_gpu,
                ones_hd,
                inv_freqs_global,
                inv_freqs_swa,
                skip_greedy_softcap,
                no_ple,
                i8moe,
                ws,
                g,
                paged_kv,
                gk,
                ..
            } = self;
            let kv_pool = paged_kv.as_mut().unwrap();
            let h = c.hidden;
            let (m, hu) = (t_n as u32, h as u32);

            if btable.len() > ws.btable.len() {
                ws.decode_graphs.clear();
                ws.btable = s.alloc_zeros::<u32>(btable.len().next_power_of_two())?;
            }
            ws.pinned.upload_async(s, new_tokens, &mut ws.ids.slice_mut(0..t_n))?;
            ws.pinned.upload_async(s, &slots, &mut ws.slots.slice_mut(0..t_n))?;
            ws.pinned.upload_async(s, &btable, &mut ws.btable.slice_mut(0..btable.len()))?;
            if t_n == 1 {
                let sl = [(pos0 + 1) as u32];
                ws.pinned.upload_async(s, &sl, &mut ws.seq_lens.slice_mut(0..1))?;
            }

            token_embd_gpu.gather(k, &mut ws.x, &ws.ids, m)?;
            k.scale(&mut ws.x, (h as f32).sqrt(), (t_n * h) as u32)?;
            for (off, emb) in embed_overrides {
                if *off < t_n && emb.len() == h {
                    ws.pinned.upload_async(s, emb.as_slice(), &mut ws.x.slice_mut(off * h..(off + 1) * h))?;
                }
            }
            let ple_src = if !*no_ple {
                compute_ple_fast_into(
                    c,
                    k,
                    gk.as_ref(),
                    s,
                    ple_proj_w_gpu.as_ref().context("missing ple_proj_w_gpu")?,
                    ple_token_embd_gpu.as_ref(),
                    pn_gpu.as_ref().context("missing pn_gpu")?,
                    g,
                    new_tokens,
                    &ws.ids,
                    &ws.x,
                    Some(&mut ws.x_act),
                    None,
                    &mut ws.ple_proj_full,
                    &mut ws.ple_tok_full,
                    &mut ws.ple_layers,
                )?
            } else {
                PleSource::Layers
            };

            let half_g = inv_freqs_global.len();
            let half_s = inv_freqs_swa.len();
            fill_rope_range(
                inv_freqs_global,
                &mut ws.step_cos[..half_g],
                &mut ws.step_sin[..half_g],
                &mut ws.cur_cos[..half_g],
                &mut ws.cur_sin[..half_g],
                pos0,
                t_n,
                &mut ws.cos_g_h[..t_n * half_g],
                &mut ws.sin_g_h[..t_n * half_g],
            );
            fill_rope_range(
                inv_freqs_swa,
                &mut ws.step_cos[..half_s],
                &mut ws.step_sin[..half_s],
                &mut ws.cur_cos[..half_s],
                &mut ws.cur_sin[..half_s],
                pos0,
                t_n,
                &mut ws.cos_s_h[..t_n * half_s],
                &mut ws.sin_s_h[..t_n * half_s],
            );
            ws.pinned.upload_async(s, &ws.cos_g_h[..t_n * half_g], &mut ws.cos_g.slice_mut(0..t_n * half_g))?;
            ws.pinned.upload_async(s, &ws.sin_g_h[..t_n * half_g], &mut ws.sin_g.slice_mut(0..t_n * half_g))?;
            ws.pinned.upload_async(s, &ws.cos_s_h[..t_n * half_s], &mut ws.cos_s.slice_mut(0..t_n * half_s))?;
            ws.pinned.upload_async(s, &ws.sin_s_h[..t_n * half_s], &mut ws.sin_s.slice_mut(0..t_n * half_s))?;

            let (src_swa, src_global) = c.shared_kv_sources();
            let max_blks = btable.len() as u32;
            let lm_w = output_gpu.as_ref().unwrap_or(token_embd_gpu);
            let lm_uses_q8 = quant_uses_act_q8_m(lm_w, m) && h.is_multiple_of(32);
            let mut fused_next_act = false;

            for il in 0..c.n_layers {
                let hd = c.head_dim(il);
                let swa = c.is_swa[il];
                let (cos, sin) = if swa { (&ws.cos_s, &ws.sin_s) } else { (&ws.cos_g, &ws.sin_g) };
                let window = if swa { c.sliding_window } else { 0 };
                let lw = &layers[il];
                let nql = lw.n_q_heads;
                let nkv = lw.n_kv_heads;
                let q_dim = nql * hd;
                let own_kv = il < c.own_kv_layers;

                let act_h = if fused_next_act {
                    fused_next_act = false;
                    Some(&ws.x_act)
                } else if lw.qkv_uses_act_q8_m(own_kv, m) && h.is_multiple_of(32) {
                    k.rms_norm_quantize_q8(&mut ws.x_act, None, &ws.x, &lw.attn_norm, c.eps, m, hu)?;
                    Some(&ws.x_act)
                } else {
                    k.rms_norm(&mut ws.normed, &ws.x, &lw.attn_norm, c.eps, m, hu)?;
                    None
                };
                let fused_qkv = match gk.as_ref().filter(|g| g.has_qkv_post(hd)) {
                    Some(g) => {
                        qkv_fused_decode(
                            k,
                            gk.as_ref(),
                            g,
                            s,
                            lw,
                            il,
                            kv_pool,
                            &ws.normed,
                            act_h,
                            &mut ws.qkv_tmp,
                            &mut ws.q,
                            &mut ws.kbuf,
                            &mut ws.vbuf,
                            &ws.slots,
                            cos,
                            sin,
                            m,
                            hd,
                            own_kv,
                            c.eps,
                        )?;
                        true
                    }
                    None => false,
                };
                if !fused_qkv {
                    lw.project_qkv(
                        k,
                        gk.as_ref(),
                        &ws.normed,
                        act_h,
                        m,
                        hd,
                        own_kv,
                        &mut ws.q,
                        &mut ws.kbuf,
                        &mut ws.vbuf,
                        &mut ws.qkv_tmp,
                    )?;
                    k.rms_norm_inplace(&mut ws.q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
                    k.rope_neox(&mut ws.q, cos, sin, m, nql as u32, hd as u32)?;
                    if own_kv {
                        k.rms_norm_inplace(
                            &mut ws.kbuf,
                            lw.k_norm.as_ref().unwrap(),
                            c.eps,
                            (t_n * nkv) as u32,
                            hd as u32,
                        )?;
                        k.rms_norm_inplace(&mut ws.vbuf, ones_hd, c.eps, (t_n * nkv) as u32, hd as u32)?;
                        k.rope_neox(&mut ws.kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                        kv_pool.write_layer(k, il, &ws.kbuf, &ws.vbuf, &ws.slots, m)?;
                    }
                }
                let kv_il = if own_kv {
                    il
                } else if swa {
                    src_swa
                } else {
                    src_global
                };
                let want_wo_act = lw.wo.uses_dp4a() && q_dim.is_multiple_of(32);
                let wrote_act = if m == 1 {
                    paged_decode_maybe_act(
                        k,
                        gk.as_ref(),
                        &mut ws.attn,
                        if want_wo_act { Some(&mut ws.x_act) } else { None },
                        &ws.q,
                        &kv_pool.k_pools[kv_il],
                        &kv_pool.v_pools[kv_il],
                        &ws.btable,
                        &ws.seq_lens,
                        1,
                        max_blks,
                        kv_pool.block_size as u32,
                        nql as u32,
                        nkv as u32,
                        hd as u32,
                        1.0,
                        window,
                        0.0,
                        kv_pool.dtype.code(),
                    )?
                } else {
                    k.paged_attn_prefill(
                        &mut ws.attn,
                        &ws.q,
                        &kv_pool.k_pools[kv_il],
                        &kv_pool.v_pools[kv_il],
                        &ws.btable,
                        pos0 as u32,
                        m,
                        kv_pool.block_size as u32,
                        nql as u32,
                        nkv as u32,
                        hd as u32,
                        1.0,
                        window,
                        0.0,
                        kv_pool.dtype.code(),
                    )?;
                    false
                };

                if want_wo_act {
                    if !wrote_act {
                        k.quantize_act_q8(&mut ws.x_act, &ws.attn, m * (q_dim as u32 / 32))?;
                    }
                    lw.wo.matmul(k, gk.as_ref(), &mut ws.o, &ws.attn, Some(&ws.x_act), m)?;
                } else {
                    lw.wo.matmul(k, gk.as_ref(), &mut ws.o, &ws.attn, None, m)?;
                }
                let inter = c.intermediate[il];
                let ffn_q8 = lw.ffn_uses_act_q8_m(m) && h.is_multiple_of(32);
                let g_pan = gk.as_ref().filter(|g| g.post_add_norm_quant_q8_ok());
                let g_paq = gk.as_ref().filter(|g| g.post_add_quant_q8_ok());
                if ffn_q8 {
                    if let Some(g) = g_pan {
                        g.post_add_norm_quant_q8(
                            &mut ws.x_act,
                            None,
                            &mut ws.x,
                            &ws.o,
                            &lw.post_attn_norm,
                            &lw.ffn_norm,
                            c.eps,
                            1.0,
                            m,
                            hu,
                        )?;
                    } else if m == 1 {
                        k.rms_norm_add(&mut ws.x, &ws.o, &lw.post_attn_norm, c.eps, hu)?;
                        k.rms_norm_quantize_q8(&mut ws.x_act, None, &ws.x, &lw.ffn_norm, c.eps, 1, hu)?;
                    } else {
                        k.rms_norm_inplace(&mut ws.o, &lw.post_attn_norm, c.eps, m, hu)?;
                        k.rms_norm_add_quantize_q8(&mut ws.x_act, None, &mut ws.x, &ws.o, &lw.ffn_norm, c.eps, m, hu)?;
                    }
                } else if m == 1 {
                    k.rms_norm_add(&mut ws.x, &ws.o, &lw.post_attn_norm, c.eps, hu)?;
                    k.rms_norm(&mut ws.normed, &ws.x, &lw.ffn_norm, c.eps, 1, hu)?;
                } else {
                    k.rms_norm_inplace(&mut ws.o, &lw.post_attn_norm, c.eps, m, hu)?;
                    k.add_assign(&mut ws.x, &ws.o, (t_n * h) as u32)?;
                    k.rms_norm(&mut ws.normed, &ws.x, &lw.ffn_norm, c.eps, m, hu)?;
                }
                lw.project_ffn_gate_up_and_down(
                    k,
                    gk.as_ref(),
                    &ws.normed,
                    &mut ws.x_act,
                    ffn_q8,
                    m,
                    h,
                    inter,
                    &mut ws.gate,
                    &mut ws.gate_up,
                    &mut ws.down,
                    (m == 1).then_some(&mut ws.ffn_act),
                )?;
                if let (Some(moe), Some(msc)) = (lw.moe.as_ref(), ws.moe_scratch.as_mut()) {
                    run_gemma_moe_ffn(
                        s,
                        k,
                        gk.as_ref(),
                        i8moe.as_deref(),
                        moe,
                        msc,
                        &ws.x,
                        &mut ws.down,
                        m,
                        h,
                        c.n_experts,
                        c.n_experts_used,
                        c.eps,
                    )?;
                }
                let unit_scale = (lw.out_scale - 1.0).abs() <= f32::EPSILON;
                let next_norm_q8 = if h.is_multiple_of(32)
                    && il + 1 < c.n_layers
                    && (g_pan.is_some() || (unit_scale && m > 1))
                {
                    layers[il + 1].qkv_uses_act_q8_m(il + 1 < c.own_kv_layers, m).then_some(&layers[il + 1].attn_norm)
                } else {
                    None
                };
                if !*no_ple {
                    let ple_f32_m1 = m == 1 && lw.ple_inp_gate_f32.is_some() && lw.ple_proj_f32.is_some();
                    let ple_in_q8 = !ple_f32_m1
                        && lw.ple_inp_gate.as_ref().is_some_and(GemmaWeight::uses_dp4a)
                        && h.is_multiple_of(32);
                    let x_pre_quant = if ple_in_q8 {
                        if let Some(g) = g_paq {
                            g.post_add_quant_q8(&mut ws.x_act, &mut ws.x, &ws.down, &lw.post_ffw_norm, c.eps, m, hu)?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !x_pre_quant {
                        if m == 1 {
                            k.rms_norm_add(&mut ws.x, &ws.down, &lw.post_ffw_norm, c.eps, hu)?;
                        } else {
                            k.rms_norm_inplace(&mut ws.down, &lw.post_ffw_norm, c.eps, m, hu)?;
                            k.add_assign(&mut ws.x, &ws.down, (t_n * h) as u32)?;
                        }
                    }
                    let defer = next_norm_q8.is_some();
                    let skip_post = defer && g_pan.is_some();
                    run_ple_layer_from_src(
                        s,
                        k,
                        gk.as_ref(),
                        lw,
                        il,
                        ple_src,
                        &ws.ple_proj_full,
                        &ws.ple_tok_full,
                        &ws.ple_layers,
                        &mut ws.x,
                        &mut ws.pe,
                        &mut ws.pe_proj,
                        Some(&mut ws.x_act),
                        m,
                        h,
                        c.n_ple,
                        c.eps,
                        x_pre_quant,
                        defer,
                        skip_post,
                    )?;
                    if let Some(nw) = next_norm_q8 {
                        if let Some(g) = g_pan {
                            g.post_add_norm_quant_q8(
                                &mut ws.x_act,
                                None,
                                &mut ws.x,
                                &ws.pe_proj,
                                lw.ple_post_norm.as_ref().context("missing ple_post_norm")?,
                                nw,
                                c.eps,
                                lw.out_scale,
                                m,
                                hu,
                            )?;
                        } else {
                            k.rms_norm_add_quantize_q8(&mut ws.x_act, None, &mut ws.x, &ws.pe_proj, nw, c.eps, m, hu)?;
                        }
                        fused_next_act = true;
                    } else if !unit_scale {
                        k.scale(&mut ws.x, lw.out_scale, (t_n * h) as u32)?;
                    }
                } else if let Some(nw) = next_norm_q8 {
                    if let Some(g) = g_pan {
                        g.post_add_norm_quant_q8(
                            &mut ws.x_act,
                            None,
                            &mut ws.x,
                            &ws.down,
                            &lw.post_ffw_norm,
                            nw,
                            c.eps,
                            lw.out_scale,
                            m,
                            hu,
                        )?;
                    } else {
                        k.rms_norm_inplace(&mut ws.down, &lw.post_ffw_norm, c.eps, m, hu)?;
                        k.rms_norm_add_quantize_q8(&mut ws.x_act, None, &mut ws.x, &ws.down, nw, c.eps, m, hu)?;
                    }
                    fused_next_act = true;
                } else {
                    if m == 1 {
                        k.rms_norm_add(&mut ws.x, &ws.down, &lw.post_ffw_norm, c.eps, hu)?;
                    } else {
                        k.rms_norm_inplace(&mut ws.down, &lw.post_ffw_norm, c.eps, m, hu)?;
                        k.add_assign(&mut ws.x, &ws.down, (t_n * h) as u32)?;
                    }
                    if !unit_scale {
                        k.scale(&mut ws.x, lw.out_scale, (t_n * h) as u32)?;
                    }
                }
            }

            if !need_logits && !all_logits {
                return Ok(vec![]);
            }
            if all_logits {
                let lm_act = if lm_uses_q8 {
                    k.rms_norm_quantize_q8(&mut ws.x_act, None, &ws.x, output_norm, c.eps, m, hu)?;
                    Some(&ws.x_act)
                } else {
                    k.rms_norm(&mut ws.normed, &ws.x, output_norm, c.eps, m, hu)?;
                    None
                };
                let mut logits = s.alloc_zeros::<f32>(t_n * c.vocab)?;
                qmm(k, gk.as_ref(), lm_w, &mut logits, &ws.normed, lm_act, m)?;
                if c.final_softcap > 0.0 {
                    k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
                }
                s.synchronize()?;
                let all = s.clone_dtoh(&logits)?;
                return Ok((0..t_n).map(|i| StepLogits::Full(all[i * c.vocab..(i + 1) * c.vocab].to_vec())).collect());
            }

            let src_last = if t_n == 1 {
                &ws.x
            } else {
                s.memcpy_dtod(&ws.x.slice((t_n - 1) * h..t_n * h), &mut ws.last_x)?;
                &ws.last_x
            };
            let lm_act = if lm_uses_q8 {
                k.rms_norm_quantize_q8(&mut ws.x_act, None, src_last, output_norm, c.eps, 1, hu)?;
                Some(&ws.x_act)
            } else {
                k.rms_norm(&mut ws.normed, src_last, output_norm, c.eps, 1, hu)?;
                None
            };
            qmm(k, gk.as_ref(), lm_w, &mut ws.logits_1, &ws.normed, lm_act, 1)?;
            if c.final_softcap > 0.0 && !(fast_greedy && *skip_greedy_softcap) {
                k.softcap(&mut ws.logits_1, c.final_softcap, c.vocab as u32)?;
            }
            if fast_greedy {
                k.argmax_rows(&mut ws.argmax_ids, &ws.logits_1, 1, c.vocab as u32)?;
                let mut out_id = [0u32; 1];
                s.memcpy_dtoh(&ws.argmax_ids.slice(0..1), &mut out_id)?;
                return Ok(vec![StepLogits::GreedyToken(out_id[0])]);
            }
            s.synchronize()?;
            return Ok(vec![StepLogits::Full(s.clone_dtoh(&ws.logits_1)?)]);
        }

        // Fast ZERO-ALLOCATION persistent prefill workspace path (`64 < t_n <= prefill_ws.cap`, default 4096)!
        if self.prefill_ws.as_ref().is_some_and(|pws| t_n <= pws.cap) {
            let Self {
                cfg: c,
                k,
                s,
                layers,
                output_norm,
                token_embd_gpu,
                output_gpu,
                ple_proj_w_gpu,
                ple_token_embd_gpu,
                pn_gpu,
                ones_hd,
                inv_freqs_global,
                inv_freqs_swa,
                skip_greedy_softcap,
                no_ple,
                i8moe,
                ws,
                prefill_ws,
                g,
                paged_kv,
                gk,
                ..
            } = self;
            let pws = prefill_ws.as_mut().unwrap();
            let kv_pool = paged_kv.as_mut().unwrap();
            let h = c.hidden;
            let (m, hu) = (t_n as u32, h as u32);
            let mut prof = GEMMA_PREFILL_PROF
                .with(|p| std::mem::replace(&mut *p.borrow_mut(), SecProf { on: false, ..SecProf::labeled("", 1) }));
            prof.start(s);

            if btable.len() > pws.btable.len() {
                pws.btable = s.alloc_zeros::<u32>(btable.len().next_power_of_two())?;
            }
            let half_g = inv_freqs_global.len();
            let half_s = inv_freqs_swa.len();
            fill_rope_range(
                inv_freqs_global,
                &mut pws.step_cos[..half_g],
                &mut pws.step_sin[..half_g],
                &mut pws.cur_cos[..half_g],
                &mut pws.cur_sin[..half_g],
                pos0,
                t_n,
                &mut pws.cos_g_h[..t_n * half_g],
                &mut pws.sin_g_h[..t_n * half_g],
            );
            fill_rope_range(
                inv_freqs_swa,
                &mut pws.step_cos[..half_s],
                &mut pws.step_sin[..half_s],
                &mut pws.cur_cos[..half_s],
                &mut pws.cur_sin[..half_s],
                pos0,
                t_n,
                &mut pws.cos_s_h[..t_n * half_s],
                &mut pws.sin_s_h[..t_n * half_s],
            );
            ws.pinned.upload_async(s, new_tokens, &mut pws.ids.slice_mut(0..t_n))?;
            ws.pinned.upload_async(s, &slots, &mut pws.slots.slice_mut(0..t_n))?;
            ws.pinned.upload_async(s, &btable, &mut pws.btable.slice_mut(0..btable.len()))?;
            ws.pinned.upload_async(s, &pws.cos_g_h[..t_n * half_g], &mut pws.cos_g.slice_mut(0..t_n * half_g))?;
            ws.pinned.upload_async(s, &pws.sin_g_h[..t_n * half_g], &mut pws.sin_g.slice_mut(0..t_n * half_g))?;
            ws.pinned.upload_async(s, &pws.cos_s_h[..t_n * half_s], &mut pws.cos_s.slice_mut(0..t_n * half_s))?;
            ws.pinned.upload_async(s, &pws.sin_s_h[..t_n * half_s], &mut pws.sin_s.slice_mut(0..t_n * half_s))?;

            token_embd_gpu.gather(k, &mut pws.x, &pws.ids, m)?;
            k.scale(&mut pws.x, (h as f32).sqrt(), (t_n * h) as u32)?;
            for (off, emb) in embed_overrides {
                if *off < t_n && emb.len() == h {
                    ws.pinned.upload_async(s, emb.as_slice(), &mut pws.x.slice_mut(off * h..(off + 1) * h))?;
                }
            }
            let use_rp = gk.as_ref().is_some_and(|g| g.has_repack()) && pws.a_qs.len() > 1;
            let ple_src = if !*no_ple {
                compute_ple_fast_into(
                    c,
                    k,
                    gk.as_ref(),
                    s,
                    ple_proj_w_gpu.as_ref().context("missing ple_proj_w_gpu")?,
                    ple_token_embd_gpu.as_ref(),
                    pn_gpu.as_ref().context("missing pn_gpu")?,
                    g,
                    new_tokens,
                    &pws.ids,
                    &pws.x,
                    if use_rp { None } else { Some(&mut pws.x_act) },
                    if use_rp { Some((&mut pws.a_qs, &mut pws.a_scales)) } else { None },
                    &mut pws.ple_proj_full,
                    &mut pws.ple_tok_full,
                    &mut pws.ple_layers,
                )?
            } else {
                PleSource::Layers
            };
            let (src_swa, src_global) = c.shared_kv_sources();
            prof.mark(s, 0);

            let lm_w = output_gpu.as_ref().unwrap_or(token_embd_gpu);
            let lm_uses_q8 = quant_uses_act_q8_m(lm_w, m) && h.is_multiple_of(32);
            let mut fused_next_act = false;

            for (il, lw) in layers.iter().enumerate().take(c.n_layers) {
                let hd = c.head_dim(il);
                let swa = c.is_swa[il];
                let (cos, sin) = if swa { (&pws.cos_s, &pws.sin_s) } else { (&pws.cos_g, &pws.sin_g) };
                let window = if swa { c.sliding_window } else { 0 };
                let nql = lw.n_q_heads;
                let nkv = lw.n_kv_heads;
                let q_dim = nql * hd;
                let own_kv = il < c.own_kv_layers;
                let kv_il = if own_kv {
                    il
                } else if swa {
                    src_swa
                } else {
                    src_global
                };

                if use_rp {
                    let g_k = gk.as_ref().unwrap();
                    if fused_next_act {
                        fused_next_act = false;
                    } else {
                        g_k.rms_norm_quant_split_q8(
                            &mut pws.a_qs,
                            &mut pws.a_scales,
                            &pws.x,
                            &lw.attn_norm,
                            c.eps,
                            m,
                            hu,
                        )?;
                    }
                    let q_dim_l = nql * hd;
                    let kv_dim_l = nkv * hd;
                    let (sq, sk, sv, st_q, st_kv) = match &lw.qkv {
                        GemmaQkv::Fused(w) => {
                            g_k.mm_repacked(&mut pws.qkv_tmp, w.as_repacked().unwrap(), &pws.a_qs, &pws.a_scales, m)?;
                            let base = dev_addr(s, &pws.qkv_tmp);
                            let st = q_dim_l + 2 * kv_dim_l;
                            (base, base + (q_dim_l * 4) as u64, base + ((q_dim_l + kv_dim_l) * 4) as u64, st, st)
                        }
                        GemmaQkv::FusedQk { wqk, wv } => {
                            g_k.mm_repacked(&mut pws.qkv_tmp, wqk.as_repacked().unwrap(), &pws.a_qs, &pws.a_scales, m)?;
                            if let Some(wv_w) = wv {
                                k.split2_rows(
                                    &mut pws.q,
                                    &mut pws.kbuf,
                                    &pws.qkv_tmp,
                                    m,
                                    q_dim_l as u32,
                                    kv_dim_l as u32,
                                )?;
                                if own_kv {
                                    g_k.mm_repacked(
                                        &mut pws.vbuf,
                                        wv_w.as_repacked().unwrap(),
                                        &pws.a_qs,
                                        &pws.a_scales,
                                        m,
                                    )?;
                                }
                                (dev_addr(s, &pws.q), dev_addr(s, &pws.kbuf), dev_addr(s, &pws.vbuf), q_dim_l, kv_dim_l)
                            } else {
                                let base = dev_addr(s, &pws.qkv_tmp);
                                let st = q_dim_l + kv_dim_l;
                                (base, base + (q_dim_l * 4) as u64, base + (q_dim_l * 4) as u64, st, st)
                            }
                        }
                        GemmaQkv::Split { wq, wk, wv } => {
                            g_k.mm_repacked(&mut pws.q, wq.as_repacked().unwrap(), &pws.a_qs, &pws.a_scales, m)?;
                            if own_kv {
                                g_k.mm_repacked(
                                    &mut pws.kbuf,
                                    wk.as_ref().unwrap().as_repacked().unwrap(),
                                    &pws.a_qs,
                                    &pws.a_scales,
                                    m,
                                )?;
                                if let Some(wv_w) = wv {
                                    g_k.mm_repacked(
                                        &mut pws.vbuf,
                                        wv_w.as_repacked().unwrap(),
                                        &pws.a_qs,
                                        &pws.a_scales,
                                        m,
                                    )?;
                                    (
                                        dev_addr(s, &pws.q),
                                        dev_addr(s, &pws.kbuf),
                                        dev_addr(s, &pws.vbuf),
                                        q_dim_l,
                                        kv_dim_l,
                                    )
                                } else {
                                    (
                                        dev_addr(s, &pws.q),
                                        dev_addr(s, &pws.kbuf),
                                        dev_addr(s, &pws.kbuf),
                                        q_dim_l,
                                        kv_dim_l,
                                    )
                                }
                            } else {
                                (dev_addr(s, &pws.q), dev_addr(s, &pws.kbuf), dev_addr(s, &pws.vbuf), q_dim_l, kv_dim_l)
                            }
                        }
                    };
                    if prof.detail {
                        prof.mark(s, 1);
                    }
                    if g_k.has_qkv_post(hd) {
                        let (kp, vp) = if own_kv {
                            (dev_addr(s, &kv_pool.k_pools[il]), dev_addr(s, &kv_pool.v_pools[il]))
                        } else {
                            (0, 0)
                        };
                        g_k.qkv_post(
                            &mut pws.q,
                            kp,
                            vp,
                            sq,
                            sk,
                            sv,
                            st_q as u32,
                            st_kv as u32,
                            &lw.q_norm,
                            lw.k_norm.as_ref(),
                            cos,
                            sin,
                            &pws.slots,
                            m,
                            nql as u32,
                            nkv as u32,
                            own_kv,
                            hd,
                            c.eps,
                            kv_pool.dtype.code(),
                        )?;
                    } else {
                        if matches!(&lw.qkv, GemmaQkv::Fused(_)) {
                            k.split3_rows(
                                &mut pws.q,
                                &mut pws.kbuf,
                                &mut pws.vbuf,
                                &pws.qkv_tmp,
                                m,
                                q_dim_l as u32,
                                kv_dim_l as u32,
                                kv_dim_l as u32,
                            )?;
                        }
                        k.rms_norm_inplace(&mut pws.q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
                        k.rope_neox(&mut pws.q, cos, sin, m, nql as u32, hd as u32)?;
                        if own_kv {
                            k.rms_norm_inplace(
                                &mut pws.kbuf,
                                lw.k_norm.as_ref().unwrap(),
                                c.eps,
                                (t_n * nkv) as u32,
                                hd as u32,
                            )?;
                            k.rms_norm_inplace(&mut pws.vbuf, ones_hd, c.eps, (t_n * nkv) as u32, hd as u32)?;
                            k.rope_neox(&mut pws.kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                            kv_pool.write_layer(k, il, &pws.kbuf, &pws.vbuf, &pws.slots, m)?;
                        }
                    }
                    prof.mark(s, if prof.detail { 11 } else { 1 });

                    if !swa && hd == 512 && window == 0 && g_k.has_fa512() {
                        g_k.fa_prefill_hd512(
                            &mut pws.attn,
                            &pws.q,
                            &kv_pool.k_pools[kv_il],
                            &kv_pool.v_pools[kv_il],
                            &pws.btable,
                            pos0 as u32,
                            m,
                            kv_pool.block_size as u32,
                            nql as u32,
                            nkv as u32,
                            1.0,
                            kv_pool.dtype.code(),
                            None,
                        )?;
                    } else {
                        k.paged_attn_prefill(
                            &mut pws.attn,
                            &pws.q,
                            &kv_pool.k_pools[kv_il],
                            &kv_pool.v_pools[kv_il],
                            &pws.btable,
                            pos0 as u32,
                            m,
                            kv_pool.block_size as u32,
                            nql as u32,
                            nkv as u32,
                            hd as u32,
                            1.0,
                            window,
                            0.0,
                            kv_pool.dtype.code(),
                        )?;
                    }
                    prof.mark(s, if prof.detail && !swa { 7 } else { 2 });

                    g_k.quant_split_q8(&mut pws.a_qs, &mut pws.a_scales, &pws.attn, m, q_dim as u32)?;
                    if prof.detail {
                        prof.mark(s, 10);
                    }
                    g_k.mm_repacked(&mut pws.o, lw.wo.as_repacked().unwrap(), &pws.a_qs, &pws.a_scales, m)?;
                    if prof.detail {
                        prof.mark(s, 3);
                    }
                    g_k.post_add_norm_quant_split_q8(
                        &mut pws.a_qs,
                        &mut pws.a_scales,
                        &mut pws.x,
                        &pws.o,
                        &lw.post_attn_norm,
                        &lw.ffn_norm,
                        c.eps,
                        m,
                        hu,
                    )?;
                    prof.mark(s, if prof.detail { 10 } else { 3 });

                    let GemmaFfn::Fused(w_gu) = &lw.ffn else { unreachable!("use_rp requires fused FFN") };
                    g_k.mm_repacked_gated(
                        &mut pws.ffn_qs,
                        &mut pws.ffn_scales,
                        w_gu.as_repacked().unwrap(),
                        &pws.a_qs,
                        &pws.a_scales,
                        m,
                    )?;
                    if prof.detail {
                        prof.mark(s, 4);
                    }
                    g_k.mm_repacked(&mut pws.o, lw.ffn_down.as_repacked().unwrap(), &pws.ffn_qs, &pws.ffn_scales, m)?;
                    if prof.detail {
                        prof.mark(s, 8);
                    }

                    let unit_scale = (lw.out_scale - 1.0).abs() <= f32::EPSILON;
                    let next_attn_norm =
                        if unit_scale && il + 1 < c.n_layers { Some(&layers[il + 1].attn_norm) } else { None };
                    if !*no_ple {
                        g_k.post_add_quant_split_q8(
                            &mut pws.a_qs,
                            &mut pws.a_scales,
                            &mut pws.x,
                            &pws.o,
                            &lw.post_ffw_norm,
                            c.eps,
                            m,
                            hu,
                        )?;
                        prof.mark(s, if prof.detail { 9 } else { 4 });
                        let skip_post = next_attn_norm.is_some();
                        run_ple_layer_repacked_from_src(
                            s,
                            k,
                            g_k,
                            lw,
                            il,
                            ple_src,
                            &pws.ple_proj_full,
                            &pws.ple_tok_full,
                            &pws.ple_layers,
                            &mut pws.x,
                            &mut pws.pe,
                            &mut pws.o,
                            &mut pws.a_qs,
                            &mut pws.a_scales,
                            m,
                            h,
                            c.n_ple,
                            c.eps,
                            skip_post,
                        )?;
                        if let Some(nw) = next_attn_norm {
                            g_k.post_add_norm_quant_split_q8(
                                &mut pws.a_qs,
                                &mut pws.a_scales,
                                &mut pws.x,
                                &pws.o,
                                lw.ple_post_norm.as_ref().context("missing ple_post_norm")?,
                                nw,
                                c.eps,
                                m,
                                hu,
                            )?;
                            fused_next_act = true;
                        } else if !unit_scale {
                            k.scale(&mut pws.x, lw.out_scale, (t_n * h) as u32)?;
                        }
                    } else if let Some(nw) = next_attn_norm {
                        g_k.post_add_norm_quant_split_q8(
                            &mut pws.a_qs,
                            &mut pws.a_scales,
                            &mut pws.x,
                            &pws.o,
                            &lw.post_ffw_norm,
                            nw,
                            c.eps,
                            m,
                            hu,
                        )?;
                        fused_next_act = true;
                        prof.mark(s, if prof.detail { 9 } else { 4 });
                    } else {
                        k.rms_norm_inplace(&mut pws.o, &lw.post_ffw_norm, c.eps, m, hu)?;
                        k.add_assign(&mut pws.x, &pws.o, (t_n * h) as u32)?;
                        if !unit_scale {
                            k.scale(&mut pws.x, lw.out_scale, (t_n * h) as u32)?;
                        }
                        prof.mark(s, if prof.detail { 9 } else { 4 });
                    }
                    prof.mark(s, 5);
                    continue;
                }

                let act_h = if fused_next_act {
                    fused_next_act = false;
                    Some(&pws.x_act)
                } else if lw.qkv_uses_act_q8_m(own_kv, m) && h.is_multiple_of(32) {
                    k.rms_norm_quantize_q8(&mut pws.x_act, None, &pws.x, &lw.attn_norm, c.eps, m, hu)?;
                    Some(&pws.x_act)
                } else {
                    k.rms_norm(&mut pws.normed, &pws.x, &lw.attn_norm, c.eps, m, hu)?;
                    None
                };
                if let Some(g) = gk.as_ref().filter(|g| g.has_qkv_post(hd)) {
                    if prof.detail {
                        let q_dim_l = lw.n_q_heads * hd;
                        let kv_dim_l = lw.n_kv_heads * hd;
                        let (sq, sk, sv, st_q, st_kv) = match &lw.qkv {
                            GemmaQkv::Fused(w) => {
                                w.matmul(k, gk.as_ref(), &mut pws.qkv_tmp, &pws.normed, act_h, m)?;
                                let base = dev_addr(s, &pws.qkv_tmp);
                                let st = q_dim_l + 2 * kv_dim_l;
                                (base, base + (q_dim_l * 4) as u64, base + ((q_dim_l + kv_dim_l) * 4) as u64, st, st)
                            }
                            GemmaQkv::FusedQk { .. } | GemmaQkv::Split { .. } => {
                                lw.project_qkv(
                                    k,
                                    gk.as_ref(),
                                    &pws.normed,
                                    act_h,
                                    m,
                                    hd,
                                    own_kv,
                                    &mut pws.q,
                                    &mut pws.kbuf,
                                    &mut pws.vbuf,
                                    &mut pws.qkv_tmp,
                                )?;
                                (dev_addr(s, &pws.q), dev_addr(s, &pws.kbuf), dev_addr(s, &pws.vbuf), q_dim_l, kv_dim_l)
                            }
                        };
                        prof.mark(s, 1);
                        let (kp, vp) = if own_kv {
                            (dev_addr(s, &kv_pool.k_pools[il]), dev_addr(s, &kv_pool.v_pools[il]))
                        } else {
                            (0, 0)
                        };
                        g.qkv_post(
                            &mut pws.q,
                            kp,
                            vp,
                            sq,
                            sk,
                            sv,
                            st_q as u32,
                            st_kv as u32,
                            &lw.q_norm,
                            lw.k_norm.as_ref(),
                            cos,
                            sin,
                            &pws.slots,
                            m,
                            lw.n_q_heads as u32,
                            lw.n_kv_heads as u32,
                            own_kv,
                            hd,
                            c.eps,
                            kv_pool.dtype.code(),
                        )?;
                        prof.mark(s, 11);
                    } else {
                        qkv_fused_decode(
                            k,
                            gk.as_ref(),
                            g,
                            s,
                            lw,
                            il,
                            kv_pool,
                            &pws.normed,
                            act_h,
                            &mut pws.qkv_tmp,
                            &mut pws.q,
                            &mut pws.kbuf,
                            &mut pws.vbuf,
                            &pws.slots,
                            cos,
                            sin,
                            m,
                            hd,
                            own_kv,
                            c.eps,
                        )?;
                        prof.mark(s, 1);
                    }
                } else {
                    lw.project_qkv(
                        k,
                        gk.as_ref(),
                        &pws.normed,
                        act_h,
                        m,
                        hd,
                        own_kv,
                        &mut pws.q,
                        &mut pws.kbuf,
                        &mut pws.vbuf,
                        &mut pws.qkv_tmp,
                    )?;
                    if prof.detail {
                        prof.mark(s, 1);
                    }
                    k.rms_norm_inplace(&mut pws.q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
                    k.rope_neox(&mut pws.q, cos, sin, m, nql as u32, hd as u32)?;
                    if own_kv {
                        k.rms_norm_inplace(
                            &mut pws.kbuf,
                            lw.k_norm.as_ref().unwrap(),
                            c.eps,
                            (t_n * nkv) as u32,
                            hd as u32,
                        )?;
                        k.rms_norm_inplace(&mut pws.vbuf, ones_hd, c.eps, (t_n * nkv) as u32, hd as u32)?;
                        k.rope_neox(&mut pws.kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                        kv_pool.write_layer(k, il, &pws.kbuf, &pws.vbuf, &pws.slots, m)?;
                    }
                    prof.mark(s, if prof.detail { 11 } else { 1 });
                }
                if let Some(g) = gk.as_ref().filter(|g| !swa && hd == 512 && window == 0 && g.has_fa512()) {
                    g.fa_prefill_hd512(
                        &mut pws.attn,
                        &pws.q,
                        &kv_pool.k_pools[kv_il],
                        &kv_pool.v_pools[kv_il],
                        &pws.btable,
                        pos0 as u32,
                        m,
                        kv_pool.block_size as u32,
                        nql as u32,
                        nkv as u32,
                        1.0,
                        kv_pool.dtype.code(),
                        None,
                    )?;
                } else {
                    k.paged_attn_prefill(
                        &mut pws.attn,
                        &pws.q,
                        &kv_pool.k_pools[kv_il],
                        &kv_pool.v_pools[kv_il],
                        &pws.btable,
                        pos0 as u32,
                        m,
                        kv_pool.block_size as u32,
                        nql as u32,
                        nkv as u32,
                        hd as u32,
                        1.0,
                        window,
                        0.0,
                        kv_pool.dtype.code(),
                    )?;
                }
                prof.mark(s, if prof.detail && !swa { 7 } else { 2 });
                if lw.wo.uses_dp4a() && q_dim.is_multiple_of(32) {
                    k.quantize_act_q8(&mut pws.x_act, &pws.attn, m * (q_dim as u32 / 32))?;
                    if prof.detail {
                        prof.mark(s, 10);
                    }
                    lw.wo.matmul(k, gk.as_ref(), &mut pws.o, &pws.attn, Some(&pws.x_act), m)?;
                } else {
                    lw.wo.matmul(k, gk.as_ref(), &mut pws.o, &pws.attn, None, m)?;
                }
                if prof.detail {
                    prof.mark(s, 3);
                }
                k.rms_norm_inplace(&mut pws.o, &lw.post_attn_norm, c.eps, m, hu)?;
                let inter = c.intermediate[il];
                let ffn_q8 = lw.ffn_uses_act_q8_m(m) && h.is_multiple_of(32);
                if ffn_q8 {
                    k.rms_norm_add_quantize_q8(&mut pws.x_act, None, &mut pws.x, &pws.o, &lw.ffn_norm, c.eps, m, hu)?;
                    prof.mark(s, if prof.detail { 10 } else { 3 });
                } else {
                    k.add_assign(&mut pws.x, &pws.o, (t_n * h) as u32)?;
                    prof.mark(s, if prof.detail { 10 } else { 3 });
                    k.rms_norm(&mut pws.normed, &pws.x, &lw.ffn_norm, c.eps, m, hu)?;
                }
                if prof.detail {
                    let mut ran_gated = false;
                    if let (GemmaFfn::Fused(GemmaWeight::Raw(w_gu)), Some(g)) = (&lw.ffn, gk.as_ref()) {
                        if ffn_q8 && !is_canon_repacked(w_gu) && w_gu.ty == GgmlType::Q8_0 && lw.ffn_down.uses_dp4a() {
                            ran_gated =
                                g.ffn_gated(&mut pws.ffn_act, &w_gu.bytes, &pws.x_act, m, h as u32, inter as u32)?;
                        }
                    }
                    if ran_gated {
                        prof.mark(s, 4);
                        lw.ffn_down.matmul(k, gk.as_ref(), &mut pws.o, &pws.gate, Some(&pws.ffn_act), m)?;
                        prof.mark(s, 8);
                    } else {
                        lw.project_ffn_gate_up_and_down(
                            k,
                            gk.as_ref(),
                            &pws.normed,
                            &mut pws.x_act,
                            ffn_q8,
                            m,
                            h,
                            inter,
                            &mut pws.gate,
                            &mut pws.gate_up,
                            &mut pws.o,
                            Some(&mut pws.ffn_act),
                        )?;
                        prof.mark(s, 4);
                    }
                } else {
                    lw.project_ffn_gate_up_and_down(
                        k,
                        gk.as_ref(),
                        &pws.normed,
                        &mut pws.x_act,
                        ffn_q8,
                        m,
                        h,
                        inter,
                        &mut pws.gate,
                        &mut pws.gate_up,
                        &mut pws.o,
                        Some(&mut pws.ffn_act),
                    )?;
                }
                if let (Some(moe), Some(msc)) = (lw.moe.as_ref(), ws.moe_scratch.as_mut()) {
                    run_gemma_moe_ffn(
                        s,
                        k,
                        gk.as_ref(),
                        i8moe.as_deref(),
                        moe,
                        msc,
                        &pws.x,
                        &mut pws.o,
                        m,
                        h,
                        c.n_experts,
                        c.n_experts_used,
                        c.eps,
                    )?;
                }
                let unit_scale = (lw.out_scale - 1.0).abs() <= f32::EPSILON;
                let next_norm_q8 = if unit_scale && h.is_multiple_of(32) {
                    if il + 1 < c.n_layers {
                        layers[il + 1]
                            .qkv_uses_act_q8_m(il + 1 < c.own_kv_layers, m)
                            .then_some(&layers[il + 1].attn_norm)
                    } else if all_logits {
                        lm_uses_q8.then_some(&*output_norm)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if !*no_ple {
                    k.rms_norm_inplace(&mut pws.o, &lw.post_ffw_norm, c.eps, m, hu)?;
                    k.add_assign(&mut pws.x, &pws.o, (t_n * h) as u32)?;
                    prof.mark(s, if prof.detail { 9 } else { 4 });
                    let defer = next_norm_q8.is_some();
                    run_ple_layer_from_src(
                        s,
                        k,
                        gk.as_ref(),
                        lw,
                        il,
                        ple_src,
                        &pws.ple_proj_full,
                        &pws.ple_tok_full,
                        &pws.ple_layers,
                        &mut pws.x,
                        &mut pws.pe,
                        &mut pws.o,
                        Some(&mut pws.x_act),
                        m,
                        h,
                        c.n_ple,
                        c.eps,
                        false,
                        defer,
                        false,
                    )?;
                    if let Some(nw) = next_norm_q8 {
                        k.rms_norm_add_quantize_q8(&mut pws.x_act, None, &mut pws.x, &pws.o, nw, c.eps, m, hu)?;
                        fused_next_act = true;
                    } else if !unit_scale {
                        k.scale(&mut pws.x, lw.out_scale, (t_n * h) as u32)?;
                    }
                } else {
                    k.rms_norm_inplace(&mut pws.o, &lw.post_ffw_norm, c.eps, m, hu)?;
                    if let Some(nw) = next_norm_q8 {
                        k.rms_norm_add_quantize_q8(&mut pws.x_act, None, &mut pws.x, &pws.o, nw, c.eps, m, hu)?;
                        fused_next_act = true;
                    } else {
                        k.add_assign(&mut pws.x, &pws.o, (t_n * h) as u32)?;
                        if !unit_scale {
                            k.scale(&mut pws.x, lw.out_scale, (t_n * h) as u32)?;
                        }
                    }
                    prof.mark(s, 4);
                }
                prof.mark(s, 5);
            }

            prof.end_step(t_n);
            GEMMA_PREFILL_PROF.with(|p| *p.borrow_mut() = prof);
            if !need_logits && !all_logits {
                return Ok(vec![]);
            }
            if all_logits {
                let tmp_act;
                let lm_act = if fused_next_act && !use_rp {
                    Some(&pws.x_act)
                } else if lm_uses_q8 {
                    if !use_rp {
                        k.rms_norm_quantize_q8(&mut pws.x_act, None, &pws.x, output_norm, c.eps, m, hu)?;
                        Some(&pws.x_act)
                    } else {
                        let mut act = s.alloc_zeros::<u8>(t_n * (h / 32) * 40)?;
                        k.rms_norm_quantize_q8(&mut act, None, &pws.x, output_norm, c.eps, m, hu)?;
                        tmp_act = act;
                        Some(&tmp_act)
                    }
                } else {
                    k.rms_norm(&mut pws.normed, &pws.x, output_norm, c.eps, m, hu)?;
                    None
                };
                let mut logits = s.alloc_zeros::<f32>(t_n * c.vocab)?;
                qmm(k, gk.as_ref(), lm_w, &mut logits, &pws.normed, lm_act, m)?;
                if c.final_softcap > 0.0 {
                    k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
                }
                s.synchronize()?;
                let all = s.clone_dtoh(&logits)?;
                return Ok((0..t_n).map(|i| StepLogits::Full(all[i * c.vocab..(i + 1) * c.vocab].to_vec())).collect());
            }

            s.memcpy_dtod(&pws.x.slice((t_n - 1) * h..t_n * h), &mut ws.last_x)?;
            let lm_act = if lm_uses_q8 {
                k.rms_norm_quantize_q8(&mut ws.x_act, None, &ws.last_x, output_norm, c.eps, 1, hu)?;
                Some(&ws.x_act)
            } else {
                k.rms_norm(&mut ws.normed, &ws.last_x, output_norm, c.eps, 1, hu)?;
                None
            };
            qmm(k, gk.as_ref(), lm_w, &mut ws.logits_1, &ws.normed, lm_act, 1)?;
            if c.final_softcap > 0.0 && !(fast_greedy && *skip_greedy_softcap) {
                k.softcap(&mut ws.logits_1, c.final_softcap, c.vocab as u32)?;
            }
            if fast_greedy {
                k.argmax_rows(&mut ws.argmax_ids, &ws.logits_1, 1, c.vocab as u32)?;
                let mut out_id = [0u32; 1];
                s.memcpy_dtoh(&ws.argmax_ids.slice(0..1), &mut out_id)?;
                return Ok(vec![StepLogits::GreedyToken(out_id[0])]);
            }
            s.synchronize()?;
            return Ok(vec![StepLogits::Full(s.clone_dtoh(&ws.logits_1)?)]);
        }

        // Fallback chunked prefill path when `prefill_ws` is absent (`< 3 GiB` free VRAM).
        let h = self.cfg.hidden;
        let (m, hu) = (t_n as u32, h as u32);
        let ids_dev = self.s.clone_htod(new_tokens)?;
        let mut x = self.s.alloc_zeros::<f32>(t_n * h)?;
        self.token_embd_gpu.gather(&self.k, &mut x, &ids_dev, m)?;
        self.k.scale(&mut x, (h as f32).sqrt(), (t_n * h) as u32)?;
        for (off, emb) in embed_overrides {
            if *off < t_n && emb.len() == h {
                self.s.memcpy_htod(emb.as_slice(), &mut x.slice_mut(off * h..(off + 1) * h))?;
            }
        }
        let ple_layers = if !self.no_ple { self.build_ple(new_tokens, &ids_dev, &x)? } else { Vec::new() };

        let c = &self.cfg;
        let (cos_g, sin_g) =
            rope_neox_tables_range(pos0, t_n, c.head_dim_global, c.rope_base_global, self.rope_freqs.as_deref());
        let (cos_s, sin_s) = rope_neox_tables_range(pos0, t_n, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (self.s.clone_htod(&cos_g)?, self.s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (self.s.clone_htod(&cos_s)?, self.s.clone_htod(&sin_s)?);
        let slots_dev = self.s.clone_htod(&slots)?;
        let btable_dev = self.s.clone_htod(&btable)?;

        let mut normed = self.s.alloc_zeros::<f32>(t_n * h)?;
        let mut qkv_tmp = self.s.alloc_zeros::<f32>(t_n * (self.max_q_dim + 2 * self.max_kv_dim))?;
        let mut q = self.s.alloc_zeros::<f32>(t_n * self.max_q_dim)?;
        let mut kbuf = self.s.alloc_zeros::<f32>(t_n * self.max_kv_dim)?;
        let mut vbuf = self.s.alloc_zeros::<f32>(t_n * self.max_kv_dim)?;
        let mut attn = self.s.alloc_zeros::<f32>(t_n * self.max_q_dim)?;
        let mut o = self.s.alloc_zeros::<f32>(t_n * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = self.s.alloc_zeros::<f32>(t_n * imax)?;
        let mut gate_up = self.s.alloc_zeros::<f32>(t_n * 2 * imax)?;
        let mut pe = self.s.alloc_zeros::<f32>((t_n * c.n_ple).max(1))?;
        let mut moe_sc = if self.has_moe {
            Some(GemmaMoeScratch::allocate(
                &self.s,
                t_n,
                h,
                c.n_experts,
                c.n_experts_used,
                c.expert_intermediate,
                self.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| !m.merged_gate_up)),
            )?)
        } else {
            None
        };

        let (src_swa, src_global) = c.shared_kv_sources();
        let kv_pool = self.paged_kv.as_mut().unwrap();
        let k = &self.k;

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];
            let nql = lw.n_q_heads;
            let nkv = lw.n_kv_heads;
            let own_kv = il < c.own_kv_layers;

            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            lw.project_qkv(
                k,
                self.gk.as_ref(),
                &normed,
                None,
                m,
                hd,
                own_kv,
                &mut q,
                &mut kbuf,
                &mut vbuf,
                &mut qkv_tmp,
            )?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if own_kv {
                k.rms_norm_inplace(&mut kbuf, lw.k_norm.as_ref().unwrap(), c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &self.ones_hd, c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                kv_pool.write_layer(k, il, &kbuf, &vbuf, &slots_dev, m)?;
            }
            let kv_il = if own_kv {
                il
            } else if swa {
                src_swa
            } else {
                src_global
            };
            k.paged_attn_prefill(
                &mut attn,
                &q,
                &kv_pool.k_pools[kv_il],
                &kv_pool.v_pools[kv_il],
                &btable_dev,
                pos0 as u32,
                m,
                kv_pool.block_size as u32,
                nql as u32,
                nkv as u32,
                hd as u32,
                1.0,
                window,
                0.0,
                kv_pool.dtype.code(),
            )?;
            lw.wo.matmul(k, self.gk.as_ref(), &mut o, &attn, None, m)?;
            k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &o, (t_n * h) as u32)?;

            let inter = c.intermediate[il];
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            lw.project_ffn_gate_up(k, self.gk.as_ref(), &normed, None, m, h, inter, &mut gate, &mut gate_up)?;
            lw.ffn_down.matmul(k, self.gk.as_ref(), &mut o, &gate, None, m)?;
            if let (Some(moe), Some(msc)) = (lw.moe.as_ref(), moe_sc.as_mut()) {
                run_gemma_moe_ffn(
                    &self.s,
                    k,
                    self.gk.as_ref(),
                    self.i8moe.as_deref(),
                    moe,
                    msc,
                    &x,
                    &mut o,
                    m,
                    h,
                    c.n_experts,
                    c.n_experts_used,
                    c.eps,
                )?;
            }
            k.rms_norm_inplace(&mut o, &lw.post_ffw_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &o, (t_n * h) as u32)?;

            if !self.no_ple {
                run_ple_layer(
                    k,
                    self.gk.as_ref(),
                    lw,
                    &mut x,
                    &ple_layers[il],
                    &mut pe,
                    &mut o,
                    None,
                    m,
                    h,
                    c.n_ple,
                    c.eps,
                )?;
            }
            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (t_n * h) as u32)?;
            }
        }

        if !need_logits && !all_logits {
            return Ok(vec![]);
        }

        let lm_w = self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu);
        if all_logits {
            k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
            let mut logits = self.s.alloc_zeros::<f32>(t_n * c.vocab)?;
            qmm(k, self.gk.as_ref(), lm_w, &mut logits, &normed, None, m)?;
            if c.final_softcap > 0.0 {
                k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
            }
            self.s.synchronize()?;
            let all = self.s.clone_dtoh(&logits)?;
            return Ok((0..t_n).map(|i| StepLogits::Full(all[i * c.vocab..(i + 1) * c.vocab].to_vec())).collect());
        }

        self.s.memcpy_dtod(&x.slice((t_n - 1) * h..t_n * h), &mut self.ws.last_x)?;
        let lm_act = if lm_w.uses_dp4a() && h.is_multiple_of(32) {
            k.rms_norm_quantize_q8(&mut self.ws.x_act, None, &self.ws.last_x, &self.output_norm, c.eps, 1, hu)?;
            Some(&self.ws.x_act)
        } else {
            k.rms_norm(&mut self.ws.normed, &self.ws.last_x, &self.output_norm, c.eps, 1, hu)?;
            None
        };
        qmm(k, self.gk.as_ref(), lm_w, &mut self.ws.logits_1, &self.ws.normed, lm_act, 1)?;
        if c.final_softcap > 0.0 && !(fast_greedy && self.skip_greedy_softcap) {
            k.softcap(&mut self.ws.logits_1, c.final_softcap, c.vocab as u32)?;
        }
        if fast_greedy {
            k.argmax_rows(&mut self.ws.argmax_ids, &self.ws.logits_1, 1, c.vocab as u32)?;
            self.s.synchronize()?;
            let id = self.s.clone_dtoh(&self.ws.argmax_ids)?[0];
            return Ok(vec![StepLogits::GreedyToken(id)]);
        }
        self.s.synchronize()?;
        Ok(vec![StepLogits::Full(self.s.clone_dtoh(&self.ws.logits_1)?)])
    }

    fn forward_batched_paged(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let out = self.forward_batched_paged_step(items, &[])?;
        Ok(out
            .into_iter()
            .map(|sl| match sl {
                StepLogits::Full(r) => r,
                StepLogits::GreedyToken(_) => unreachable!("fast_greedy=[]"),
            })
            .collect())
    }

    fn forward_batched_paged_step(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        fast_greedy: &[bool],
    ) -> Result<Vec<StepLogits>> {
        let b = items.len();
        if b == 0 {
            return Ok(vec![]);
        }
        let all_fast_greedy = fast_greedy.len() == b && fast_greedy.iter().all(|&fg| fg);

        // Zero-clone fast path for `b <= MAX_DECODE_BATCH` when all block tables are supplied
        // (eliminates `B` block-table Vec clones and `B` `build_slots` Vec allocations per step!).
        if b <= MAX_DECODE_BATCH && items.iter().all(|it| !it.block_table.is_empty()) {
            let bs = self.paged_kv.as_ref().unwrap().block_size;
            let mut tokens = [0u32; MAX_DECODE_BATCH];
            let mut positions = [0u32; MAX_DECODE_BATCH];
            let mut seq_lens = [0u32; MAX_DECODE_BATCH];
            let mut all_slots = [0u32; MAX_DECODE_BATCH];
            let mut btables: [&[u32]; MAX_DECODE_BATCH] = [&[]; MAX_DECODE_BATCH];
            for (bi, it) in items.iter().enumerate() {
                let tok = it.tokens[0];
                if tok as usize >= self.cfg.vocab {
                    bail!("token {tok} >= vocab {}", self.cfg.vocab);
                }
                let pos = it.start_pos;
                let b_idx = pos / bs;
                if b_idx >= it.block_table.len() {
                    bail!("paged kv slot out of bounds: pos {pos} >= {} blocks * {bs}", it.block_table.len());
                }
                tokens[bi] = tok;
                positions[bi] = pos as u32;
                seq_lens[bi] = (pos + 1) as u32;
                all_slots[bi] = it.block_table[b_idx] * (bs as u32) + ((pos % bs) as u32);
                btables[bi] = &it.block_table;
            }
            return self.run_decode_batch_step(
                &tokens[..b],
                &positions[..b],
                &seq_lens[..b],
                &all_slots[..b],
                &btables[..b],
                fast_greedy,
            );
        }

        let mut btables = Vec::with_capacity(b);
        let mut positions = Vec::with_capacity(b);
        let mut seq_lens = Vec::with_capacity(b);
        let mut tokens = Vec::with_capacity(b);
        for it in items {
            let tok = it.tokens[0];
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            let bt = self.ensure_block_table(it.seq, it.start_pos + 1, &it.block_table);
            btables.push(bt);
            positions.push(it.start_pos as u32);
            seq_lens.push((it.start_pos + 1) as u32);
            tokens.push(tok);
        }
        let mut all_slots = Vec::with_capacity(b);
        {
            let pool = self.paged_kv.as_ref().unwrap();
            let bs = pool.block_size;
            for bi in 0..b {
                let pos = items[bi].start_pos;
                let b_idx = pos / bs;
                if b_idx >= btables[bi].len() {
                    bail!("paged kv slot out of bounds: pos {pos} >= {} blocks * {bs}", btables[bi].len());
                }
                all_slots.push(btables[bi][b_idx] * (bs as u32) + ((pos % bs) as u32));
            }
        }

        // Fast persistent-workspace + bucketed `(b_cap, bt_cap, all_fast_greedy)` CUDA-graph path!
        if b <= MAX_DECODE_BATCH {
            let bt_refs: Vec<&[u32]> = btables.iter().map(|v| v.as_slice()).collect();
            return self.run_decode_batch_step(&tokens, &positions, &seq_lens, &all_slots, &bt_refs, fast_greedy);
        }

        let max_blks = btables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        let mut flat_bt = vec![0u32; b * max_blks];
        for bi in 0..b {
            flat_bt[bi * max_blks..bi * max_blks + btables[bi].len()].copy_from_slice(&btables[bi]);
        }

        // Fallback for `b > MAX_DECODE_BATCH` (`b > 64`).
        let h = self.cfg.hidden;
        let m = b as u32;
        let hu = h as u32;
        let ids_dev = self.s.clone_htod(&tokens)?;
        let mut x = self.s.alloc_zeros::<f32>(b * h)?;
        self.token_embd_gpu.gather(&self.k, &mut x, &ids_dev, m)?;
        self.k.scale(&mut x, (h as f32).sqrt(), (b * h) as u32)?;
        let ple_layers = if !self.no_ple { self.build_ple(&tokens, &ids_dev, &x)? } else { Vec::new() };

        let c = &self.cfg;
        let (cos_g, sin_g) =
            rope_neox_tables_at(&positions, c.head_dim_global, c.rope_base_global, self.rope_freqs.as_deref());
        let (cos_s, sin_s) = rope_neox_tables_at(&positions, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (self.s.clone_htod(&cos_g)?, self.s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (self.s.clone_htod(&cos_s)?, self.s.clone_htod(&sin_s)?);
        let slots_dev = self.s.clone_htod(&all_slots)?;
        let bt_dev = self.s.clone_htod(&flat_bt)?;
        let sl_dev = self.s.clone_htod(&seq_lens)?;

        let mut normed = self.s.alloc_zeros::<f32>(b * h)?;
        let mut qkv_tmp = self.s.alloc_zeros::<f32>(b * (self.max_q_dim + 2 * self.max_kv_dim))?;
        let mut q = self.s.alloc_zeros::<f32>(b * self.max_q_dim)?;
        let mut kbuf = self.s.alloc_zeros::<f32>(b * self.max_kv_dim)?;
        let mut vbuf = self.s.alloc_zeros::<f32>(b * self.max_kv_dim)?;
        let mut attn = self.s.alloc_zeros::<f32>(b * self.max_q_dim)?;
        let mut o = self.s.alloc_zeros::<f32>(b * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = self.s.alloc_zeros::<f32>(b * imax)?;
        let mut gate_up = self.s.alloc_zeros::<f32>(b * 2 * imax)?;
        let mut down = self.s.alloc_zeros::<f32>(b * h)?;
        let mut pe = self.s.alloc_zeros::<f32>((b * c.n_ple).max(1))?;
        let mut pe_proj = self.s.alloc_zeros::<f32>(b * h)?;
        let mut moe_sc = if self.has_moe {
            Some(GemmaMoeScratch::allocate(
                &self.s,
                b,
                h,
                c.n_experts,
                c.n_experts_used,
                c.expert_intermediate,
                self.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| !m.merged_gate_up)),
            )?)
        } else {
            None
        };

        let (src_swa, src_global) = c.shared_kv_sources();
        let kv_pool = self.paged_kv.as_mut().unwrap();
        let k = &self.k;

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];
            let nql = lw.n_q_heads;
            let nkv = lw.n_kv_heads;
            let own_kv = il < c.own_kv_layers;

            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            lw.project_qkv(
                k,
                self.gk.as_ref(),
                &normed,
                None,
                m,
                hd,
                own_kv,
                &mut q,
                &mut kbuf,
                &mut vbuf,
                &mut qkv_tmp,
            )?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (b * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if own_kv {
                k.rms_norm_inplace(&mut kbuf, lw.k_norm.as_ref().unwrap(), c.eps, (b * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &self.ones_hd, c.eps, (b * nkv) as u32, hd as u32)?;
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                kv_pool.write_layer(k, il, &kbuf, &vbuf, &slots_dev, m)?;
            }
            let kv_il = if own_kv {
                il
            } else if swa {
                src_swa
            } else {
                src_global
            };
            k.paged_attn_decode(
                &mut attn,
                &q,
                &kv_pool.k_pools[kv_il],
                &kv_pool.v_pools[kv_il],
                &bt_dev,
                &sl_dev,
                m,
                max_blks as u32,
                kv_pool.block_size as u32,
                nql as u32,
                nkv as u32,
                hd as u32,
                1.0,
                window,
                0.0,
                kv_pool.dtype.code(),
            )?;
            lw.wo.matmul(k, self.gk.as_ref(), &mut o, &attn, None, m)?;
            k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &o, (b * h) as u32)?;

            let inter = c.intermediate[il];
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            lw.project_ffn_gate_up(k, self.gk.as_ref(), &normed, None, m, h, inter, &mut gate, &mut gate_up)?;
            lw.ffn_down.matmul(k, self.gk.as_ref(), &mut down, &gate, None, m)?;
            if let (Some(moe), Some(msc)) = (lw.moe.as_ref(), moe_sc.as_mut()) {
                run_gemma_moe_ffn(
                    &self.s,
                    k,
                    self.gk.as_ref(),
                    self.i8moe.as_deref(),
                    moe,
                    msc,
                    &x,
                    &mut down,
                    m,
                    h,
                    c.n_experts,
                    c.n_experts_used,
                    c.eps,
                )?;
            }
            k.rms_norm_inplace(&mut down, &lw.post_ffw_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &down, (b * h) as u32)?;

            if !self.no_ple {
                run_ple_layer(
                    k,
                    self.gk.as_ref(),
                    lw,
                    &mut x,
                    &ple_layers[il],
                    &mut pe,
                    &mut pe_proj,
                    None,
                    m,
                    h,
                    c.n_ple,
                    c.eps,
                )?;
            }
            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (b * h) as u32)?;
            }
        }

        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        let mut logits = self.s.alloc_zeros::<f32>(b * c.vocab)?;
        qmm(
            k,
            self.gk.as_ref(),
            self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu),
            &mut logits,
            &normed,
            None,
            m,
        )?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (b * c.vocab) as u32)?;
        }
        if all_fast_greedy {
            let mut argmax_ids = self.s.alloc_zeros::<u32>(b)?;
            k.argmax_rows(&mut argmax_ids, &logits, m, c.vocab as u32)?;
            self.s.synchronize()?;
            let ids_h = self.s.clone_dtoh(&argmax_ids)?;
            return Ok((0..b).map(|bi| StepLogits::GreedyToken(ids_h[bi])).collect());
        }
        self.s.synchronize()?;
        let all = self.s.clone_dtoh(&logits)?;
        Ok((0..b)
            .map(|bi| {
                let row = &all[bi * c.vocab..(bi + 1) * c.vocab];
                if fast_greedy.get(bi).copied().unwrap_or(false) {
                    StepLogits::GreedyToken(argmax_u32(row))
                } else {
                    StepLogits::Full(row.to_vec())
                }
            })
            .collect())
    }
}

/// Persistent state for CUDA-graph decode: all buffers are allocated once, the per-step values
/// (token embedding, PLE, RoPE tables, KV length/position) are written into them each step, and
/// the captured graph — the whole layer loop + LM head — is replayed with one launch.
#[allow(dead_code)]
struct GemmaGraphDecode {
    stream: Arc<CudaStream>,
    gk: Kernels,
    gemma_k: Option<gk::GemmaK>,
    tok_id: CudaSlice<u32>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    x_act: CudaSlice<u8>,
    qkv_tmp: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kbuf: CudaSlice<f32>,
    vbuf: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    o: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    down: CudaSlice<f32>,
    pe: CudaSlice<f32>,
    pe_proj: CudaSlice<f32>,
    proj_tmp: CudaSlice<f32>,
    tok_ple_tmp: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    cos_g: CudaSlice<f32>,
    sin_g: CudaSlice<f32>,
    cos_s: CudaSlice<f32>,
    sin_s: CudaSlice<f32>,
    ones: CudaSlice<f32>,
    ple_layers: Vec<CudaSlice<f32>>,
    pn: CudaSlice<f32>, // per_layer_proj_norm / √2 (precomputed)
    meta: CudaSlice<u32>,
    kcache: Vec<CudaSlice<f32>>,
    vcache: Vec<CudaSlice<f32>>,
    kv_cap: usize,
    graph: Option<CudaGraph>,
}

impl GemmaBackend {
    /// Benchmark/validate the CUDA-graph decode path: prefill `prompt`, then greedily decode
    /// `n_decode` tokens via graph replay. Returns (generated tokens, decode tok/s).
    pub fn graph_decode_bench(&mut self, prompt: &[u32], n_decode: usize) -> Result<(Vec<u32>, f64)> {
        let c = &self.cfg;
        let (h, np, nl) = (c.hidden, c.n_ple, c.n_layers);
        let hd_max = c.head_dim_global;
        let imax = *c.intermediate.iter().max().unwrap();
        let kv_cap = (prompt.len() + n_decode + 8).next_power_of_two();

        let mut cache = self.alloc_cache(kv_cap)?;
        let pre = self.step(&mut cache, 0, prompt, &[], true, false)?.pop().context("prefill logits")?;
        let mut next = argmax_u32(&pre);
        self.s.synchronize()?;

        let stream = self.ctx.new_stream()?;
        let mut gk = Kernels::load(&self.ctx)?;
        gk.set_stream(stream.clone());
        let mut gemma_k = gk::GemmaK::load(&self.ctx, &stream)?;
        if let Some(g_k) = gemma_k.as_mut() {
            g_k.set_canon(self.canon.clone());
        }
        let z = |n: usize| stream.alloc_zeros::<f32>(n);
        let pn_host: Vec<f32> = if self.per_layer_proj_norm.is_empty() {
            vec![1.0f32]
        } else {
            self.per_layer_proj_norm.iter().map(|w| w / 2f32.sqrt()).collect()
        };
        let np_alloc = np.max(1);
        let mut gd = GemmaGraphDecode {
            gemma_k,
            tok_id: stream.alloc_zeros::<u32>(1)?,
            x: z(h)?,
            normed: z(h)?,
            x_act: stream.alloc_zeros::<u8>(self.max_act_dim.div_ceil(32).max(1) * 40)?,
            qkv_tmp: z(self.max_q_dim + 2 * self.max_kv_dim)?,
            q: z(self.max_q_dim)?,
            kbuf: z(self.max_kv_dim)?,
            vbuf: z(self.max_kv_dim)?,
            attn: z(self.max_q_dim)?,
            o: z(h)?,
            gate: z(imax)?,
            gate_up: z(2 * imax)?,
            down: z(h)?,
            pe: z(np_alloc)?,
            pe_proj: z(h)?,
            proj_tmp: z(np_alloc * nl)?,
            tok_ple_tmp: z(np_alloc * nl)?,
            logits: z(c.vocab)?,
            cos_g: z(hd_max)?,
            sin_g: z(hd_max)?,
            cos_s: z(c.head_dim_swa)?,
            sin_s: z(c.head_dim_swa)?,
            ones: stream.clone_htod(&vec![1f32; hd_max])?,
            ple_layers: (0..nl).map(|_| z(np_alloc)).collect::<Result<_, _>>()?,
            pn: stream.clone_htod(&pn_host)?,
            meta: stream.clone_htod(&[0u32, 0u32])?,
            kcache: cache.k,
            vcache: cache.v,
            kv_cap,
            graph: None,
            gk,
            stream: stream.clone(),
        };

        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
        unsafe { self.ctx.disable_event_tracking() };
        stream.synchronize()?;
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        self.record_decode_layers(&mut gd)?;
        gd.graph = Some(stream.end_capture(sys::CUgraphInstantiate_flags(0))?.context("capture produced no graph")?);

        let mut generated = Vec::with_capacity(n_decode);
        let prof = std::env::var_os("TLLM_PROFILE").is_some();
        let (mut t_fill, mut t_launch) = (0.0f64, 0.0f64);
        let t0 = std::time::Instant::now();
        for s in 0..n_decode {
            let pos = prompt.len() + s;
            generated.push(next);
            let a = std::time::Instant::now();
            self.gd_fill_inputs(&mut gd, next, pos)?;
            if prof {
                gd.stream.synchronize()?;
                t_fill += a.elapsed().as_secs_f64();
            }
            let b = std::time::Instant::now();
            gd.graph.as_ref().unwrap().launch()?;
            gd.stream.synchronize()?;
            if prof {
                t_launch += b.elapsed().as_secs_f64();
            }
            let logits = gd.stream.clone_dtoh(&gd.logits)?;
            next = argmax_u32(&logits);
        }
        let dt = t0.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "[graph] fill {:.2}ms/step  launch+sync {:.2}ms/step",
                t_fill / n_decode as f64 * 1e3,
                t_launch / n_decode as f64 * 1e3
            );
        }
        Ok((generated, n_decode as f64 / dt))
    }

    /// Fill the graph's per-step input buffers for decoding `token` at absolute `pos`.
    fn gd_fill_inputs(&self, gd: &mut GemmaGraphDecode, token: u32, pos: usize) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        gd.stream.memcpy_htod(&[token], &mut gd.tok_id)?;
        self.token_embd_gpu.gather(&gd.gk, &mut gd.x, &gd.tok_id, 1)?;
        gd.gk.scale(&mut gd.x, (h as f32).sqrt(), h as u32)?;

        let (cg, sg) =
            rope_neox_tables_range(pos, 1, c.head_dim_global, c.rope_base_global, self.rope_freqs.as_deref());
        let (cs, ss) = rope_neox_tables_range(pos, 1, c.head_dim_swa, c.rope_base_swa, None);
        gd.stream.memcpy_htod(&cg, &mut gd.cos_g.slice_mut(0..cg.len()))?;
        gd.stream.memcpy_htod(&sg, &mut gd.sin_g.slice_mut(0..sg.len()))?;
        gd.stream.memcpy_htod(&cs, &mut gd.cos_s.slice_mut(0..cs.len()))?;
        gd.stream.memcpy_htod(&ss, &mut gd.sin_s.slice_mut(0..ss.len()))?;

        gd.stream.memcpy_htod(&[(pos + 1) as u32, pos as u32], &mut gd.meta)?;
        self.gk_build_ple(gd, token)?;
        Ok(())
    }

    /// Compute the per-layer PLE embeddings for `token` into `gd.ple_layers`.
    fn gk_build_ple(&self, gd: &mut GemmaGraphDecode, token: u32) -> Result<()> {
        if self.no_ple {
            return Ok(());
        }
        let Some(ple_proj_w) = self.ple_proj_w_gpu.as_ref() else {
            return Ok(());
        };
        compute_ple_into(
            &self.cfg,
            &gd.gk,
            gd.gemma_k.as_ref(),
            &gd.stream,
            ple_proj_w,
            self.ple_token_embd_gpu.as_ref(),
            &gd.pn,
            &self.g,
            &[token],
            &gd.tok_id,
            &gd.x,
            Some(&mut gd.x_act),
            &mut gd.proj_tmp,
            &mut gd.tok_ple_tmp,
            &mut gd.ple_layers,
        )
    }

    /// Enqueue the full decode forward (all layers + LM head) on the capture stream.
    fn record_decode_layers(&self, gd: &mut GemmaGraphDecode) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        let (hu, m) = (h as u32, 1u32);
        let k = &gd.gk;
        let gemma_k = gd.gemma_k.as_ref();
        let (src_swa, src_global) = c.shared_kv_sources();
        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let window = if swa { c.sliding_window } else { 0 };
            let (cos, sin) = if swa { (&gd.cos_s, &gd.sin_s) } else { (&gd.cos_g, &gd.sin_g) };
            let lw = &self.layers[il];
            let nql = lw.n_q_heads;
            let nkv = lw.n_kv_heads;
            let q_dim = nql * hd;
            let per = (nkv * hd) as u32;

            let own_kv = il < c.own_kv_layers;
            let qkv_act = if lw.qkv_uses_act_q8(own_kv) && h.is_multiple_of(32) {
                k.rms_norm_quantize_q8(&mut gd.x_act, None, &gd.x, &lw.attn_norm, c.eps, m, hu)?;
                Some(&gd.x_act)
            } else {
                k.rms_norm(&mut gd.normed, &gd.x, &lw.attn_norm, c.eps, m, hu)?;
                None
            };
            lw.project_qkv(
                k,
                gemma_k,
                &gd.normed,
                qkv_act,
                m,
                hd,
                own_kv,
                &mut gd.q,
                &mut gd.kbuf,
                &mut gd.vbuf,
                &mut gd.qkv_tmp,
            )?;
            k.rms_norm_inplace(&mut gd.q, &lw.q_norm, c.eps, nql as u32, hd as u32)?;
            k.rope_neox(&mut gd.q, cos, sin, m, nql as u32, hd as u32)?;
            if own_kv {
                k.rms_norm_inplace(&mut gd.kbuf, lw.k_norm.as_ref().unwrap(), c.eps, nkv as u32, hd as u32)?;
                k.rms_norm_inplace(&mut gd.vbuf, &gd.ones, c.eps, nkv as u32, hd as u32)?;
                k.rope_neox(&mut gd.kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                k.kv_append_dyn(&mut gd.kcache[il], &gd.kbuf, &gd.meta, per)?;
                k.kv_append_dyn(&mut gd.vcache[il], &gd.vbuf, &gd.meta, per)?;
                k.attn_decode_dyn(
                    &mut gd.attn,
                    &gd.q,
                    &gd.kcache[il],
                    &gd.vcache[il],
                    &gd.meta,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                )?;
            } else {
                let src = if swa { src_swa } else { src_global };
                k.attn_decode_dyn(
                    &mut gd.attn,
                    &gd.q,
                    &gd.kcache[src],
                    &gd.vcache[src],
                    &gd.meta,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                )?;
            }
            if lw.wo.uses_dp4a() && q_dim.is_multiple_of(32) {
                k.quantize_act_q8(&mut gd.x_act, &gd.attn, (q_dim / 32) as u32)?;
                lw.wo.matmul(k, gemma_k, &mut gd.o, &gd.attn, Some(&gd.x_act), m)?;
            } else {
                lw.wo.matmul(k, gemma_k, &mut gd.o, &gd.attn, None, m)?;
            }
            k.rms_norm_add(&mut gd.x, &gd.o, &lw.post_attn_norm, c.eps, hu)?;

            let inter = c.intermediate[il];
            let ffn_q8 = lw.ffn_uses_act_q8() && h.is_multiple_of(32);
            if ffn_q8 {
                k.rms_norm_quantize_q8(&mut gd.x_act, None, &gd.x, &lw.ffn_norm, c.eps, m, hu)?;
            } else {
                k.rms_norm(&mut gd.normed, &gd.x, &lw.ffn_norm, c.eps, m, hu)?;
            }
            lw.project_ffn_gate_up_and_down(
                k,
                gemma_k,
                &gd.normed,
                &mut gd.x_act,
                ffn_q8,
                m,
                h,
                inter,
                &mut gd.gate,
                &mut gd.gate_up,
                &mut gd.down,
                None,
            )?;
            k.rms_norm_add(&mut gd.x, &gd.down, &lw.post_ffw_norm, c.eps, hu)?;

            if !self.no_ple {
                run_ple_layer(
                    k,
                    gemma_k,
                    lw,
                    &mut gd.x,
                    &gd.ple_layers[il],
                    &mut gd.pe,
                    &mut gd.pe_proj,
                    Some(&mut gd.x_act),
                    m,
                    h,
                    c.n_ple,
                    c.eps,
                )?;
            }

            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut gd.x, lw.out_scale, hu)?;
            }
        }
        k.rms_norm(&mut gd.normed, &gd.x, &self.output_norm, c.eps, m, hu)?;
        qmm(k, gemma_k, self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu), &mut gd.logits, &gd.normed, None, m)?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut gd.logits, c.final_softcap, c.vocab as u32)?;
        }
        Ok(())
    }
}

fn argmax_u32(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as u32).unwrap()
}

fn slice_chunk_overrides(overrides: &[(usize, Arc<Vec<f32>>)], off: usize, end: usize) -> Vec<(usize, Arc<Vec<f32>>)> {
    overrides.iter().filter(|&&(pos, _)| pos >= off && pos < end).map(|(pos, emb)| (pos - off, emb.clone())).collect()
}

impl tllm_core::engine::Backend for GemmaBackend {
    fn info(&self) -> tllm_core::engine::BackendInfo {
        if let Some(pool) = &self.paged_kv {
            return tllm_core::engine::BackendInfo {
                num_kv_blocks: pool.num_blocks,
                block_size: pool.block_size,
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
        if items.is_empty() {
            return Ok(vec![]);
        }
        let all_single_decode = items.len() > 1
            && items
                .iter()
                .all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits && it.embed_overrides.is_empty());
        if self.paged_kv.is_some() {
            if all_single_decode {
                return self.forward_batched_paged(items);
            }
            let chunk_sz = self.prefill_chunk;
            let mut out = Vec::new();
            for it in items {
                let t_n = it.tokens.len();
                if t_n == 0 {
                    continue;
                }
                let mut off = 0usize;
                while off < t_n {
                    let end = (off + chunk_sz).min(t_n);
                    let is_last = end == t_n;
                    let sub_ov = slice_chunk_overrides(&it.embed_overrides, off, end);
                    let mut rows = self.step_paged(
                        it.seq,
                        it.start_pos + off,
                        &it.tokens[off..end],
                        &sub_ov,
                        &it.block_table,
                        is_last && it.need_logits,
                        false,
                    )?;
                    out.append(&mut rows);
                    off = end;
                }
            }
            return Ok(out);
        }
        if all_single_decode {
            return self.forward_batched(items);
        }
        let chunk_sz = self.prefill_chunk;
        let mut out = Vec::new();
        for it in items {
            let t_n = it.tokens.len();
            if t_n == 0 {
                continue;
            }
            let mut off = 0usize;
            while off < t_n {
                let end = (off + chunk_sz).min(t_n);
                let is_last = end == t_n;
                let sub_ov = slice_chunk_overrides(&it.embed_overrides, off, end);
                let mut rows = self.forward_cached(
                    it.seq,
                    it.start_pos + off,
                    &it.tokens[off..end],
                    &sub_ov,
                    is_last && it.need_logits,
                    false,
                )?;
                out.append(&mut rows);
                off = end;
            }
        }
        Ok(out)
    }

    fn device_sampling(&self) -> bool {
        self.paged_kv.is_some() && self.k.has_sample_candidates() && device_sample_enabled()
    }

    fn forward_step_sampled(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        let decode_only = !items.is_empty()
            && items.len() <= MAX_DECODE_BATCH
            && items.iter().all(|it| {
                it.tokens.len() == 1
                    && it.start_pos > 0
                    && it.need_logits
                    && it.embed_overrides.is_empty()
                    && !it.block_table.is_empty()
            });
        if !(decode_only && sampling.iter().any(Option::is_some) && self.device_sampling()) {
            return Ok(self.forward_step(items, fast_greedy)?.into_iter().map(StepOutput::Logits).collect());
        }
        let b = items.len();
        let bs = self.paged_kv.as_ref().unwrap().block_size;
        let mut tokens = [0u32; MAX_DECODE_BATCH];
        let mut positions = [0u32; MAX_DECODE_BATCH];
        let mut seq_lens = [0u32; MAX_DECODE_BATCH];
        let mut all_slots = [0u32; MAX_DECODE_BATCH];
        let mut btables: [&[u32]; MAX_DECODE_BATCH] = [&[]; MAX_DECODE_BATCH];
        for (bi, it) in items.iter().enumerate() {
            let tok = it.tokens[0];
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            let pos = it.start_pos;
            let b_idx = pos / bs;
            if b_idx >= it.block_table.len() {
                bail!("paged kv slot out of bounds: pos {pos} >= {} blocks * {bs}", it.block_table.len());
            }
            tokens[bi] = tok;
            positions[bi] = pos as u32;
            seq_lens[bi] = (pos + 1) as u32;
            all_slots[bi] = it.block_table[b_idx] * (bs as u32) + ((pos % bs) as u32);
            btables[bi] = &it.block_table;
        }
        self.run_decode_batch_step_s(
            &tokens[..b],
            &positions[..b],
            &seq_lens[..b],
            &all_slots[..b],
            &btables[..b],
            fast_greedy,
            sampling,
        )
    }

    fn forward_step(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        fast_greedy: &[bool],
    ) -> Result<Vec<StepLogits>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        let all_single_decode = items.len() > 1
            && items
                .iter()
                .all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits && it.embed_overrides.is_empty());
        if self.paged_kv.is_some() {
            if all_single_decode {
                return self.forward_batched_paged_step(items, fast_greedy);
            }
            let chunk_sz = self.prefill_chunk;
            let mut out = Vec::new();
            for (idx, it) in items.iter().enumerate() {
                let t_n = it.tokens.len();
                if t_n == 0 {
                    continue;
                }
                let fg = fast_greedy.get(idx).copied().unwrap_or(false);
                let mut off = 0usize;
                while off < t_n {
                    let end = (off + chunk_sz).min(t_n);
                    let is_last = end == t_n;
                    let sub_need = is_last && it.need_logits;
                    let sub_ov = slice_chunk_overrides(&it.embed_overrides, off, end);
                    let mut rows = self.step_paged_step(
                        it.seq,
                        it.start_pos + off,
                        &it.tokens[off..end],
                        &sub_ov,
                        &it.block_table,
                        sub_need,
                        false,
                        sub_need && fg,
                    )?;
                    out.append(&mut rows);
                    off = end;
                }
            }
            return Ok(out);
        }
        let rows = self.forward(items)?;
        let mut out = Vec::with_capacity(rows.len());
        let mut r_iter = rows.into_iter();
        for (idx, it) in items.iter().enumerate() {
            if !it.need_logits {
                continue;
            }
            if let Some(row) = r_iter.next() {
                if fast_greedy.get(idx).copied().unwrap_or(false) {
                    out.push(StepLogits::GreedyToken(argmax_u32(&row)));
                } else {
                    out.push(StepLogits::Full(row));
                }
            }
        }
        Ok(out)
    }

    fn verify_draft(
        &mut self,
        seq: tllm_core::kv::SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if self.paged_kv.is_some() {
            return self.step_paged(seq, start_pos, tokens, &[], block_table, true, true);
        }
        self.forward_cached(seq, start_pos, tokens, &[], true, true)
    }

    fn verify_draft_greedy(
        &mut self,
        seq: tllm_core::kv::SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<u32>> {
        if self.paged_kv.is_some() {
            let steps = self.step_paged_step(seq, start_pos, tokens, &[], block_table, true, true, true)?;
            return steps
                .into_iter()
                .map(|s| match s {
                    StepLogits::GreedyToken(t) => Ok(t),
                    StepLogits::Full(r) => Ok(argmax_u32(&r)),
                })
                .collect();
        }
        let rows = self.forward_cached(seq, start_pos, tokens, &[], true, true)?;
        Ok(rows.iter().map(|r| argmax_u32(r)).collect())
    }

    fn truncate_seq(&mut self, seq: tllm_core::kv::SeqId, new_computed_len: usize) {
        if let Some(c) = self.caches.get_mut(&seq) {
            c.len = c.len.min(new_computed_len);
        }
    }

    fn encode_image(&mut self, width: usize, height: usize, rgb: &[u8]) -> Result<Option<(usize, Vec<f32>)>> {
        let Some(vt) = &self.vision else {
            return Ok(None);
        };
        let img = crate::gemma_vision::Image { width, height, rgb: rgb.to_vec() };
        let embeds = vt.forward(&img)?;
        Ok(Some((embeds.n_soft, embeds.data)))
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Gemma is a chat model; use /v1/chat/completions, not /v1/embeddings")
    }

    fn release(&mut self, seq: tllm_core::kv::SeqId) {
        self.caches.remove(&seq);
        self.fallback_tables.remove(&seq);
    }
}

/// Gemma-only kernels (`tllm-kernels/src/kernels/gemma_k.rs`), JIT-loaded as a small stand-alone
/// module cut out of the embedded PTX (the entries are self-contained: no calls, no globals), so
/// they cost no extra JIT time and never collide with the shared [`Kernels`] registry.
pub mod gk {
    use std::sync::Arc;

    use anyhow::{Context, Result};
    use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
    use cudarc::nvrtc::Ptx;

    /// Floats in the split-KV partials scratch (16 MiB): `B * n_q * n_splits * (2 + hd)`.
    pub const PARTIALS_FLOATS: usize = 4 << 20;
    /// Query heads one decode-attention CTA serves (`GH` in the kernel).
    const GH: u32 = 4;

    /// Floats in the split-K partials scratch (16 MiB): `n_splits * m * n_out`.
    pub const SK_PART_FLOATS: usize = 4 << 20;
    /// Dynamic smem of the split-K GEMM tiles `[t16, t32, t64]` (mirrors `gemma_k.rs`).
    const SK_SMEM: [u32; 3] = [91_136, 84_480, 77_824];
    const SK_NAMES: [&str; 3] = ["gemma_k_w8a8_sk_t16", "gemma_k_w8a8_sk_t32", "gemma_k_w8a8_sk_t64"];
    /// Split-K small-batch W4A8 GEMMs `[q40 t16, t32, t64, q41 t16, t32, t64]` (Q4_0 / Q4_1 weights, `ActQ8` activations).
    const W4SK_NAMES: [&str; 6] = [
        "gemma_k_w4_sk_q40_t16",
        "gemma_k_w4_sk_q40_t32",
        "gemma_k_w4_sk_q40_t64",
        "gemma_k_w4_sk_q41_t16",
        "gemma_k_w4_sk_q41_t32",
        "gemma_k_w4_sk_q41_t64",
    ];
    const W4SK_SMEM: [u32; 6] = [58_368, 79_872, 92_160, 66_560, 88_064, 98_304];
    /// Fused GeGLU `gate_up` prefill GEMM (`kernels/gemma_mm.rs`): 4 stages × 256 rows × 88 B.
    const GATED_NAME: &str = "gemma_mm_gated_128x128";
    const GATED_SMEM: u32 = 4 * 256 * 88;
    /// Smallest token count routed to the fused GeGLU GEMM (its only tile is 128 × 128).
    pub const GATED_MIN_M: u32 = 256;

    /// Repacked `Q8_0` (`qs` + `scales`) all-consumer prefill + zero-VRAM decode kernel suite.
    const REPACK64_STAGE_BYTES: u32 = 13_312;
    const REPACK64_SMEM: u32 = 3 * REPACK64_STAGE_BYTES; // 39,936 B (2 CTAs/SM!)
    const RSK_SMEM: [u32; 3] = [71_424, 87_552, 79_872];
    const RSK_NAMES: [&str; 3] = ["gemma_sk_repacked_t16", "gemma_sk_repacked_t32", "gemma_sk_repacked_t64"];
    const RGEMV_NAMES: [&str; 4] =
        ["gemma_gemv_repacked_m1", "gemma_gemv_repacked_m2", "gemma_gemv_repacked_m4", "gemma_gemv_repacked_m8"];
    const REPACK_NAMES: [&str; 16] = [
        "gemma_repack_q8_0",
        "gemma_quant_split_q8",
        "gemma_rms_norm_quant_split_q8",
        "gemma_rms_norm_add_quant_split_q8",
        "gemma_post_add_norm_quant_split_q8",
        "gemma_post_add_quant_split_q8",
        "gemma_gelu_mul_quant_split_q8",
        "gemma_mm_repacked_128x64",
        "gemma_mm_repacked_gated_128x64",
        RGEMV_NAMES[0],
        RGEMV_NAMES[1],
        RGEMV_NAMES[2],
        RGEMV_NAMES[3],
        RSK_NAMES[0],
        RSK_NAMES[1],
        RSK_NAMES[2],
    ];
    /// Dedicated `head_dim = 512` global prefill attention (`BM = 64, BN = 32`, 96 KB smem).
    const FA512_SMEM: u32 = 98_304;
    const FA512_NAMES: [&str; 2] = ["gemma_fa_prefill_hd512_f32", "gemma_fa_prefill_hd512_f16t"];

    /// Wave 10B optional `ActQ8` (40 B block) fused kernels (`TLLM_G4_NO_FUSE=1` off).
    const DEC_RED_Q8_NAME: &str = "gemma_k_decode_reduce_act_q8";
    const PAN_Q8_NAME: &str = "gemma_post_add_norm_quant_q8";
    const PAQ_Q8_NAME: &str = "gemma_post_add_quant_q8";
    const GMQ_Q8_NAME: &str = "gemma_gelu_mul_quant_q8";
    /// Wave 12A optional fused decode & MoE kernels (`TLLM_G4_NO_FUSE=1` disables the decode fusions).
    const GEMV_M1_R2_NAME: &str = "gemma_gemv_repacked_m1_r2";
    const GEMV_GATED_M1_NAME: &str = "gemma_gemv_repacked_gated_m1";
    const PLE_GATE_MUL_M1_NAME: &str = "gemma_ple_gate_mul_m1";
    const PLE_PROJ_M1_NAME: &str = "gemma_ple_proj_m1";
    const MOE_SCALE_W_NAME: &str = "gemma_moe_scale_weights";
    const ATTN_PIPE_Q8_NAMES: [&str; 2] = ["gemma_decode_attn_pipe_q8_d256", "gemma_decode_attn_pipe_q8_d512"];

    /// Repacked `Q8_0` weight (`[n_out, n_in] i8` + `[n_in/64, n_out_al, 2] f16`).
    pub struct RepackedQ8 {
        pub qs: CudaSlice<u8>,
        pub scales: CudaSlice<u16>,
        pub n_in: usize,
        pub n_out: usize,
        pub n_out_al: usize,
    }

    struct RepackK {
        repack: CudaFunction,
        quant_split: CudaFunction,
        norm_quant_split: CudaFunction,
        norm_add_quant_split: CudaFunction,
        post_add_norm_quant_split: CudaFunction,
        post_add_quant_split: CudaFunction,
        gelu_mul_quant_split: CudaFunction,
        mm_64: CudaFunction,
        mm_gated_64: CudaFunction,
        gemv: [CudaFunction; 4],
        sk_rp: [CudaFunction; 3],
        sk_red: CudaFunction,
    }

    struct Fa512K {
        f32_acc: CudaFunction,
        f16_tile: CudaFunction,
        use_f16_tile: bool,
    }

    fn patch_launch_bounds(ptx: &mut String, entry: &str, maxntid: u32, minctas: u32) {
        let key = format!(".visible .entry {entry}(");
        if let Some(p) = ptx.find(&key) {
            let close = ptx[p..].find("\n)").map(|q| p + q + 2);
            if let Some(eol) = close.and_then(|c| ptx[c..].find('\n').map(|e| c + e + 1)) {
                ptx.insert_str(eol, &format!(".maxntid {maxntid}, 1, 1\n.minnctapersm {minctas}\n"));
            }
        }
    }

    /// Cut `names` (`.visible .entry` blocks) plus the module header and module-scope
    /// `.extern .shared` declarations out of a PTX listing. `None` if an entry is missing or not
    /// self-contained.
    pub fn extract_entries(ptx: &str, names: &[&str]) -> Option<String> {
        let mut out = String::new();
        for line in ptx.lines() {
            let l = line.trim_start();
            if l.starts_with(".version")
                || l.starts_with(".target")
                || l.starts_with(".address_size")
                || l.starts_with(".extern .shared")
            {
                out.push_str(line);
                out.push('\n');
            }
        }
        for name in names {
            let key = format!(".visible .entry {name}(");
            let start = ptx.find(&key)?;
            let rest = &ptx[start..];
            let end = rest.find("\n}\n")? + 3;
            let body = &rest[..end];
            if body.contains("call.uni") || body.contains("call ") {
                return None; // not self-contained (e.g. a panic path); use the fallback
            }
            out.push('\n');
            out.push_str(body);
        }
        Some(out)
    }

    pub struct GemmaK {
        stream: Arc<CudaStream>,
        /// Decode attention `[head_dim 256, head_dim 512]` + split reduce (`TLLM_GEMMA_ATTN=0` off).
        decode_attn: Option<([CudaFunction; 2], CudaFunction)>,
        /// `head_dim = 128` variant of the plain decode attention (Llama / Qwen / Mistral; shares the reduce).
        attn_d128: Option<CudaFunction>,
        partials: CudaSlice<f32>,
        /// Split-K small-batch W8A8 GEMM `[t16, t32, t64]` + reduce (sm_80+, `TLLM_GEMMA_SK=0` off).
        sk: Option<([CudaFunction; 3], CudaFunction)>,
        sk_part: Option<CudaSlice<f32>>,
        /// Split-K W4A8 GEMMs (Q4_0 / Q4_1); share `sk_part` and the split-K reduce (`TLLM_UNIVERSAL_W4SK=0` off).
        w4sk: Option<[CudaFunction; 6]>,
        /// Fused decode QKV epilogue `[hd 256, hd 512]` (`TLLM_GEMMA_QKV_FUSE=0` off).
        qkv_post: Option<[CudaFunction; 2]>,
        /// Prefill FFN `gate_up` GEMM with fused GeGLU + `ActQ8` epilogue (`TLLM_GEMMA_FFN_FUSE=0` off).
        gated: Option<CudaFunction>,
        /// Repacked `Q8_0` all-consumer prefill + decode GEMM suite (`TLLM_GEMMA_REPACK=0` off).
        repack: Option<RepackK>,
        /// Dedicated `head_dim = 512` global prefill attention (`TLLM_GEMMA_FA512=0` off).
        fa512: Option<Fa512K>,
        /// Optional Wave 10B `ActQ8` fused kernels (`TLLM_G4_NO_FUSE=1` off, independent of `repack`).
        decode_reduce_act_q8: Option<CudaFunction>,
        post_add_norm_quant_q8: Option<CudaFunction>,
        post_add_quant_q8: Option<CudaFunction>,
        gelu_mul_quant_q8: Option<CudaFunction>,
        /// Optional Wave 12A fused decode + MoE kernels.
        gemv_m1_r2: Option<CudaFunction>,
        gemv_gated_m1: Option<CudaFunction>,
        ple_gate_mul_m1: Option<CudaFunction>,
        ple_proj_m1: Option<CudaFunction>,
        decode_attn_pipe_q8: Option<[CudaFunction; 2]>,
        moe_scale_weights: Option<CudaFunction>,
        num_sms: u32,
        /// `cp.async` multi-stage attention variant loaded (sm_80+).
        pub pipelined: bool,
        canon: Option<Arc<crate::w4_marlin::CanonicalLinear>>,
    }

    impl GemmaK {
        /// `None` when the embedded PTX predates these kernels or every path is switched off.
        pub fn load(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>) -> Result<Option<Self>> {
            Self::load_with(ctx, stream, false)
        }

        /// `generic_only = true` loads just what `UniversalBackend` uses (the `head_dim` 128 / 256 / 512 decode
        /// attention and the split-K W8A8 GEMM) and skips the Gemma-only prefill / fused-epilogue modules.
        pub fn load_with(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, generic_only: bool) -> Result<Option<Self>> {
            let env_is = |k: &str, v: &str| std::env::var(k).is_ok_and(|x| x == v);
            let (major, _) = ctx.compute_capability().unwrap_or((0, 0));
            let src = if major >= 8 { crate::ptx::KERNELS_PTX_SM80 } else { crate::ptx::KERNELS_PTX };
            let mut names: Vec<&str> = Vec::new();
            // Attention: sm_80+ gets the `cp.async`-pipelined variant (`TLLM_GEMMA_ATTN=v1` forces the plain one).
            let mut pipelined = false;
            if !env_is("TLLM_GEMMA_ATTN", "0") {
                let pipe = ["gemma_k_decode_attn_pipe_d256", "gemma_k_decode_attn_pipe_d512", "gemma_k_decode_reduce"];
                let v1 = ["gemma_k_decode_attn_d256", "gemma_k_decode_attn_d512", "gemma_k_decode_reduce"];
                if major >= 8 && !env_is("TLLM_GEMMA_ATTN", "v1") && extract_entries(src, &pipe).is_some() {
                    names.extend(pipe);
                    pipelined = true;
                } else if extract_entries(src, &v1).is_some() {
                    names.extend(v1);
                }
            }
            let has_attn = !names.is_empty();
            let d128_name = "gemma_k_decode_attn_d128";
            let has_d128 = has_attn && extract_entries(src, &[d128_name]).is_some();
            if has_d128 {
                names.push(d128_name);
            }
            let sk_all = [SK_NAMES[0], SK_NAMES[1], SK_NAMES[2], "gemma_k_splitk_reduce"];
            let has_sk = major >= 8 && !env_is("TLLM_GEMMA_SK", "0") && extract_entries(src, &sk_all).is_some();
            if has_sk {
                names.extend(sk_all);
            }
            let has_w4sk = has_sk
                && !env_is("TLLM_UNIVERSAL_W4SK", "0")
                && extract_entries(src, &W4SK_NAMES).is_some()
                && generic_only;
            if has_w4sk {
                names.extend(W4SK_NAMES);
            }
            let qp_names = ["gemma_k_qkv_post_d256", "gemma_k_qkv_post_d512"];
            let has_qp =
                !generic_only && !env_is("TLLM_GEMMA_QKV_FUSE", "0") && extract_entries(src, &qp_names).is_some();
            if has_qp {
                names.extend(qp_names);
            }
            let has_gated = major >= 8
                && !generic_only
                && !env_is("TLLM_GEMMA_FFN_FUSE", "0")
                && extract_entries(src, &[GATED_NAME]).is_some();
            if has_gated {
                names.push(GATED_NAME);
            }
            let has_repack = major >= 8
                && !generic_only
                && !env_is("TLLM_GEMMA_REPACK", "0")
                && extract_entries(src, &REPACK_NAMES).is_some()
                && extract_entries(src, &["gemma_k_splitk_reduce"]).is_some();
            if has_repack {
                names.extend(REPACK_NAMES);
                if !has_sk {
                    names.push("gemma_k_splitk_reduce");
                }
            }
            let has_fa512 = major >= 8
                && !generic_only
                && !env_is("TLLM_GEMMA_FA512", "0")
                && extract_entries(src, &FA512_NAMES).is_some();
            if has_fa512 {
                names.extend(FA512_NAMES);
            }
            let no_g4_fuse = env_is("TLLM_G4_NO_FUSE", "1");
            let has_dec_red_q8 =
                has_attn && !generic_only && !no_g4_fuse && extract_entries(src, &[DEC_RED_Q8_NAME]).is_some();
            if has_dec_red_q8 {
                names.push(DEC_RED_Q8_NAME);
            }
            let has_pan_q8 = !generic_only && !no_g4_fuse && extract_entries(src, &[PAN_Q8_NAME]).is_some();
            if has_pan_q8 {
                names.push(PAN_Q8_NAME);
            }
            let has_paq_q8 = !generic_only && !no_g4_fuse && extract_entries(src, &[PAQ_Q8_NAME]).is_some();
            if has_paq_q8 {
                names.push(PAQ_Q8_NAME);
            }
            let has_gmq_q8 = !generic_only && !no_g4_fuse && extract_entries(src, &[GMQ_Q8_NAME]).is_some();
            if has_gmq_q8 {
                names.push(GMQ_Q8_NAME);
            }
            let has_m1_r2 = major >= 8
                && has_repack
                && !no_g4_fuse
                && env_is("TLLM_GEMMA_R2", "1")
                && extract_entries(src, &[GEMV_M1_R2_NAME]).is_some();
            if has_m1_r2 {
                names.push(GEMV_M1_R2_NAME);
            }
            let has_gated_m1 = major >= 8
                && has_repack
                && !no_g4_fuse
                && !env_is("TLLM_GEMMA_GATED_M1", "0")
                && extract_entries(src, &[GEMV_GATED_M1_NAME]).is_some();
            if has_gated_m1 {
                names.push(GEMV_GATED_M1_NAME);
            }
            let has_ple_m1 = major >= 8
                && has_repack
                && !no_g4_fuse
                && !env_is("TLLM_GEMMA_PLE_M1", "0")
                && extract_entries(src, &[PLE_GATE_MUL_M1_NAME, PLE_PROJ_M1_NAME]).is_some();
            if has_ple_m1 {
                names.push(PLE_GATE_MUL_M1_NAME);
                names.push(PLE_PROJ_M1_NAME);
            }
            let has_attn_pipe_q8 = major >= 8
                && has_attn
                && !generic_only
                && !no_g4_fuse
                && env_is("TLLM_GEMMA_ATTN_Q8", "1")
                && extract_entries(src, &ATTN_PIPE_Q8_NAMES).is_some();
            if has_attn_pipe_q8 {
                names.extend(ATTN_PIPE_Q8_NAMES);
            }
            let has_moe_scale_w = major >= 8 && !generic_only && extract_entries(src, &[MOE_SCALE_W_NAME]).is_some();
            if has_moe_scale_w {
                names.push(MOE_SCALE_W_NAME);
            }
            if names.is_empty() {
                tracing::warn!("gemma_k kernels missing from the embedded PTX (or disabled); using shared kernels");
                return Ok(None);
            }
            let mut ptx = extract_entries(src, &names).context("gemma_k PTX extraction")?;
            if has_gated {
                patch_launch_bounds(&mut ptx, GATED_NAME, 512, 1);
            }
            if has_repack {
                patch_launch_bounds(&mut ptx, "gemma_mm_repacked_128x64", 256, 2);
                patch_launch_bounds(&mut ptx, "gemma_mm_repacked_gated_128x64", 256, 2);
            }
            if has_fa512 {
                patch_launch_bounds(&mut ptx, FA512_NAMES[0], 256, 1);
                patch_launch_bounds(&mut ptx, FA512_NAMES[1], 256, 1);
            }
            let m = ctx.load_module(Ptx::from_src(ptx)).context("JIT-load gemma_k PTX")?;
            let f = |n: &str| m.load_function(n).with_context(|| format!("gemma_k kernel {n}"));
            let num_sms = ctx
                .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .map(|v| v as u32)
                .unwrap_or(128);
            let decode_attn = if has_attn { Some(([f(names[0])?, f(names[1])?], f(names[2])?)) } else { None };
            let attn_d128 = if has_d128 { Some(f(d128_name)?) } else { None };
            let sk = if has_sk {
                let fs = [f(SK_NAMES[0])?, f(SK_NAMES[1])?, f(SK_NAMES[2])?];
                for (fun, &bytes) in fs.iter().zip(&SK_SMEM) {
                    fun.set_attribute(
                        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        bytes as i32,
                    )
                    .context("gemma_k split-K smem opt-in")?;
                }
                Some((fs, f("gemma_k_splitk_reduce")?))
            } else {
                None
            };
            let w4sk = if has_w4sk {
                let fs = [
                    f(W4SK_NAMES[0])?,
                    f(W4SK_NAMES[1])?,
                    f(W4SK_NAMES[2])?,
                    f(W4SK_NAMES[3])?,
                    f(W4SK_NAMES[4])?,
                    f(W4SK_NAMES[5])?,
                ];
                for (fun, &bytes) in fs.iter().zip(&W4SK_SMEM) {
                    fun.set_attribute(
                        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        bytes as i32,
                    )
                    .context("w4 split-K smem opt-in")?;
                }
                Some(fs)
            } else {
                None
            };
            let qkv_post = if has_qp { Some([f(qp_names[0])?, f(qp_names[1])?]) } else { None };
            let gated = if has_gated {
                let fun = f(GATED_NAME)?;
                fun.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    GATED_SMEM as i32,
                )
                .context("gemma_mm gated smem opt-in")?;
                Some(fun)
            } else {
                None
            };
            let repack = if has_repack {
                let mm_64 = f("gemma_mm_repacked_128x64")?;
                let mm_gated_64 = f("gemma_mm_repacked_gated_128x64")?;
                let sk_rp = [f(RSK_NAMES[0])?, f(RSK_NAMES[1])?, f(RSK_NAMES[2])?];
                for (fun, smem) in [
                    (&mm_64, REPACK64_SMEM),
                    (&mm_gated_64, REPACK64_SMEM),
                    (&sk_rp[0], RSK_SMEM[0]),
                    (&sk_rp[1], RSK_SMEM[1]),
                    (&sk_rp[2], RSK_SMEM[2]),
                ] {
                    fun.set_attribute(
                        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        smem as i32,
                    )
                    .context("gemma_mm repacked smem opt-in")?;
                }
                Some(RepackK {
                    repack: f("gemma_repack_q8_0")?,
                    quant_split: f("gemma_quant_split_q8")?,
                    norm_quant_split: f("gemma_rms_norm_quant_split_q8")?,
                    norm_add_quant_split: f("gemma_rms_norm_add_quant_split_q8")?,
                    post_add_norm_quant_split: f("gemma_post_add_norm_quant_split_q8")?,
                    post_add_quant_split: f("gemma_post_add_quant_split_q8")?,
                    gelu_mul_quant_split: f("gemma_gelu_mul_quant_split_q8")?,
                    mm_64,
                    mm_gated_64,
                    gemv: [f(RGEMV_NAMES[0])?, f(RGEMV_NAMES[1])?, f(RGEMV_NAMES[2])?, f(RGEMV_NAMES[3])?],
                    sk_rp,
                    sk_red: f("gemma_k_splitk_reduce")?,
                })
            } else {
                None
            };
            let fa512 = if has_fa512 {
                let f32_acc = f(FA512_NAMES[0])?;
                let f16_tile = f(FA512_NAMES[1])?;
                for fun in [&f32_acc, &f16_tile] {
                    fun.set_attribute(
                        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        FA512_SMEM as i32,
                    )
                    .context("gemma_mm fa512 smem opt-in")?;
                }
                // Default to exact FP32 accum (160 TFLOPS, 2.00x over shared kernel, 1.3e-4 rel err);
                // `TLLM_GEMMA_FA512=f16t` opts into per-tile FP16 accum.
                let use_f16_tile = env_is("TLLM_GEMMA_FA512", "f16t");
                Some(Fa512K { f32_acc, f16_tile, use_f16_tile })
            } else {
                None
            };
            let decode_reduce_act_q8 = if has_dec_red_q8 { m.load_function(DEC_RED_Q8_NAME).ok() } else { None };
            let post_add_norm_quant_q8 = if has_pan_q8 { m.load_function(PAN_Q8_NAME).ok() } else { None };
            let post_add_quant_q8 = if has_paq_q8 { m.load_function(PAQ_Q8_NAME).ok() } else { None };
            let gelu_mul_quant_q8 = if has_gmq_q8 { m.load_function(GMQ_Q8_NAME).ok() } else { None };
            let gemv_m1_r2 = if has_m1_r2 { m.load_function(GEMV_M1_R2_NAME).ok() } else { None };
            let gemv_gated_m1 = if has_gated_m1 { m.load_function(GEMV_GATED_M1_NAME).ok() } else { None };
            let ple_gate_mul_m1 = if has_ple_m1 { m.load_function(PLE_GATE_MUL_M1_NAME).ok() } else { None };
            let ple_proj_m1 = if has_ple_m1 { m.load_function(PLE_PROJ_M1_NAME).ok() } else { None };
            let decode_attn_pipe_q8 =
                if has_attn_pipe_q8 { Some([f(ATTN_PIPE_Q8_NAMES[0])?, f(ATTN_PIPE_Q8_NAMES[1])?]) } else { None };
            let moe_scale_weights = if has_moe_scale_w { m.load_function(MOE_SCALE_W_NAME).ok() } else { None };
            Ok(Some(Self {
                stream: stream.clone(),
                qkv_post,
                gated,
                repack,
                fa512,
                decode_reduce_act_q8,
                post_add_norm_quant_q8,
                post_add_quant_q8,
                gelu_mul_quant_q8,
                gemv_m1_r2,
                gemv_gated_m1,
                ple_gate_mul_m1,
                ple_proj_m1,
                decode_attn_pipe_q8,
                moe_scale_weights,
                decode_attn,
                attn_d128,
                partials: stream.alloc_zeros::<f32>(if has_attn { PARTIALS_FLOATS } else { 1 })?,
                w4sk,
                sk_part: if has_sk || has_repack { Some(stream.alloc_zeros::<f32>(SK_PART_FLOATS)?) } else { None },
                sk,
                num_sms,
                pipelined,
                canon: None,
            }))
        }

        pub fn set_canon(&mut self, canon: Option<Arc<crate::w4_marlin::CanonicalLinear>>) {
            self.canon = canon;
        }

        #[inline]
        pub fn canon(&self) -> Option<&crate::w4_marlin::CanonicalLinear> {
            self.canon.as_deref()
        }

        /// True when the repacked `Q8_0` all-consumer prefill + decode GEMM suite is loaded.
        pub fn has_repack(&self) -> bool {
            self.repack.is_some()
        }

        /// True when the dedicated `head_dim = 512` prefill attention kernel is loaded.
        pub fn has_fa512(&self) -> bool {
            self.fa512.is_some()
        }

        /// `y[m, n_out] = x_act[m, n_in] · W_repackedᵀ` for `1 <= m <= 8` (decode GEMV).
        pub fn gemv_repacked(
            &self,
            y: &mut CudaSlice<f32>,
            w: &RepackedQ8,
            x_act: &CudaSlice<u8>,
            m: u32,
        ) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let n_in = w.n_in as u32;
            let n_out = w.n_out as u32;
            let n_out_al = w.n_out_al as u32;
            if m <= 1 && n_out >= 1024 {
                if let Some(f_r2) = self.gemv_m1_r2.as_ref() {
                    let cfg = LaunchConfig {
                        grid_dim: (n_out.div_ceil(16), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut lb = self.stream.launch_builder(f_r2);
                    lb.arg(y).arg(&w.qs).arg(&w.scales).arg(x_act).arg(&n_in).arg(&n_out).arg(&n_out_al);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
                    unsafe { lb.launch(cfg) }?;
                    return Ok(());
                }
            }
            let vi = if m <= 1 {
                0
            } else if m <= 2 {
                1
            } else if m <= 4 {
                2
            } else {
                3
            };
            let cfg = LaunchConfig { grid_dim: (n_out.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&rk.gemv[vi]);
            lb.arg(y).arg(&w.qs).arg(&w.scales).arg(x_act).arg(&m).arg(&n_in).arg(&n_out).arg(&n_out_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        #[inline]
        pub fn has_gemv_gated_m1(&self) -> bool {
            self.gemv_gated_m1.is_some()
        }

        /// Fused `m = 1` GeGLU + 40-byte `ActQ8` `gate_up` GEMV on `RepackedQ8`.
        pub fn gemv_repacked_gated_m1(
            &self,
            out_act: &mut CudaSlice<u8>,
            w: &RepackedQ8,
            x_act: &CudaSlice<u8>,
        ) -> Result<bool> {
            let Some(fun) = self.gemv_gated_m1.as_ref() else { return Ok(false) };
            let inter = w.n_out / 2;
            if !inter.is_multiple_of(32) || !w.n_in.is_multiple_of(32) {
                return Ok(false);
            }
            let n_in = w.n_in as u32;
            let inter_u = inter as u32;
            let n_out_al = w.n_out_al as u32;
            let cfg = LaunchConfig { grid_dim: (inter_u / 32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(fun);
            lb.arg(out_act).arg(&w.qs).arg(&w.scales).arg(x_act).arg(&n_in).arg(&inter_u).arg(&n_out_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(true)
        }

        #[inline]
        pub fn has_ple_m1(&self) -> bool {
            self.ple_gate_mul_m1.is_some() && self.ple_proj_m1.is_some()
        }

        /// Fused `m = 1` PLE `inp_gate` GEMV + `gelu_tanh` + `* ple_tok` (`block = 64`, 2 rows/CTA).
        pub fn ple_gate_mul_m1(
            &self,
            pe: &mut CudaSlice<f32>,
            w: &RepackedQ8,
            x_act: &CudaSlice<u8>,
            ple_tok: &CudaSlice<f32>,
        ) -> Result<()> {
            let fun = self.ple_gate_mul_m1.as_ref().context("gemma_ple_gate_mul_m1 not loaded")?;
            let n_in = w.n_in as u32;
            let n_out = w.n_out as u32;
            let n_out_al = w.n_out_al as u32;
            let cfg = LaunchConfig { grid_dim: (n_out.div_ceil(2), 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(fun);
            lb.arg(pe).arg(&w.qs).arg(&w.scales).arg(x_act).arg(ple_tok).arg(&n_in).arg(&n_out).arg(&n_out_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        /// Fused `m = 1` PLE SMEM quantization of `pe` + 1-row/warp `ple_proj` GEMV.
        pub fn ple_proj_m1(&self, y: &mut CudaSlice<f32>, w: &RepackedQ8, pe: &CudaSlice<f32>) -> Result<()> {
            let fun = self.ple_proj_m1.as_ref().context("gemma_ple_proj_m1 not loaded")?;
            let n_in = w.n_in as u32;
            let n_out = w.n_out as u32;
            let n_out_al = w.n_out_al as u32;
            let cfg = LaunchConfig { grid_dim: (n_out.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(fun);
            lb.arg(y).arg(&w.qs).arg(&w.scales).arg(pe).arg(&n_in).arg(&n_out).arg(&n_out_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        #[inline]
        pub fn has_moe_scale_weights(&self) -> bool {
            self.moe_scale_weights.is_some()
        }

        /// In-place `top_weights[i] *= down_scales[top_ids[i]]` for Gemma 4 MoE `ffn_down_exps.scale`.
        pub fn moe_scale_weights(
            &self,
            top_weights: &mut CudaSlice<f32>,
            top_ids: &CudaSlice<u32>,
            down_scales: &CudaSlice<f32>,
            n_pairs: u32,
            n_experts: u32,
        ) -> Result<()> {
            let fun = self.moe_scale_weights.as_ref().context("gemma_moe_scale_weights not loaded")?;
            let cfg =
                LaunchConfig { grid_dim: (n_pairs.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(fun);
            lb.arg(top_weights).arg(top_ids).arg(down_scales).arg(&n_pairs).arg(&n_experts);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        /// `y[m, n_out] = x_act[m, n_in] · W_repackedᵀ` for `9 <= m <= 64` (split-K decode GEMM).
        pub fn sk_repacked(&self, y: &mut CudaSlice<f32>, w: &RepackedQ8, x_act: &CudaSlice<u8>, m: u32) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let part = self.sk_part.as_ref().context("sk_part not allocated")?;
            let vi = if m <= 16 {
                0
            } else if m <= 32 {
                1
            } else {
                2
            };
            let n_in = w.n_in as u32;
            let n_out = w.n_out as u32;
            let n_out_al = w.n_out_al as u32;
            let n_splits = self.sk_splits(m, n_in, n_out);
            let cfg = LaunchConfig {
                grid_dim: (n_out.div_ceil(64), n_splits, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: RSK_SMEM[vi],
            };
            let mut lb = self.stream.launch_builder(&rk.sk_rp[vi]);
            lb.arg(&mut *y)
                .arg(part)
                .arg(&w.qs)
                .arg(&w.scales)
                .arg(x_act)
                .arg(&m)
                .arg(&n_in)
                .arg(&n_out)
                .arg(&n_out_al)
                .arg(&n_splits);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            if n_splits > 1 {
                let n = m * n_out;
                let cfg =
                    LaunchConfig { grid_dim: (n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut lb = self.stream.launch_builder(&rk.sk_red);
                lb.arg(y).arg(part).arg(&n).arg(&n_splits);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
                unsafe { lb.launch(cfg) }?;
            }
            Ok(())
        }

        /// Dedicated `head_dim = 512` global (`window = 0`, `softcap = 0`) FlashAttention-2 prefill.
        #[allow(clippy::too_many_arguments)]
        pub fn fa_prefill_hd512(
            &self,
            out: &mut CudaSlice<f32>,
            q: &CudaSlice<f32>,
            k_pool: &CudaSlice<u8>,
            v_pool: &CudaSlice<u8>,
            block_table: &CudaSlice<u32>,
            start_pos: u32,
            chunk_len: u32,
            block_size: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            scale: f32,
            kv_dtype: u32,
            force_f16_tile: Option<bool>,
        ) -> Result<()> {
            let fa = self.fa512.as_ref().context("fa512 not loaded")?;
            let fun = if force_f16_tile.unwrap_or(fa.use_f16_tile) { &fa.f16_tile } else { &fa.f32_acc };
            let gqa = n_q_heads / n_kv_heads.max(1);
            let total_rows = chunk_len * gqa;
            let cfg = LaunchConfig {
                grid_dim: (total_rows.div_ceil(64), n_kv_heads, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: FA512_SMEM,
            };
            let mut lb = self.stream.launch_builder(fun);
            lb.arg(out)
                .arg(q)
                .arg(k_pool)
                .arg(v_pool)
                .arg(block_table)
                .arg(&start_pos)
                .arg(&chunk_len)
                .arg(&block_size)
                .arg(&n_q_heads)
                .arg(&n_kv_heads)
                .arg(&scale)
                .arg(&kv_dtype);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        /// Repack a raw `Q8_0` weight `[n_out, n_in]` into `(qs, scales)` on GPU.
        pub fn repack_q8_0(&self, w_raw: &CudaSlice<u8>, n_in: usize, n_out: usize) -> Result<Option<RepackedQ8>> {
            let Some(rk) = &self.repack else { return Ok(None) };
            if !n_in.is_multiple_of(64) || n_in == 0 || n_out == 0 {
                return Ok(None);
            }
            let nblk = n_in / 32;
            let n_out_al = (n_out + 3) & !3;
            let mut qs = self.stream.alloc_zeros::<u8>(n_out * n_in)?;
            let mut scales = self.stream.alloc_zeros::<u16>((nblk / 2) * n_out_al * 2)?;
            let total_blks = (n_out * nblk) as u32;
            let cfg =
                LaunchConfig { grid_dim: (total_blks.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let n_in_u = n_in as u32;
            let n_out_u = n_out as u32;
            let n_out_al_u = n_out_al as u32;
            let mut lb = self.stream.launch_builder(&rk.repack);
            lb.arg(&mut qs).arg(&mut scales).arg(w_raw).arg(&n_in_u).arg(&n_out_u).arg(&n_out_al_u);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(Some(RepackedQ8 { qs, scales, n_in, n_out, n_out_al }))
        }

        pub fn quant_split_q8(
            &self,
            a_qs: &mut CudaSlice<u8>,
            a_scales: &mut CudaSlice<f32>,
            x: &CudaSlice<f32>,
            m: u32,
            n_in: u32,
        ) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let m_al = (m + 3) & !3;
            let total_blks = m * (n_in / 32);
            let cfg =
                LaunchConfig { grid_dim: (total_blks.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&rk.quant_split);
            lb.arg(a_qs).arg(a_scales).arg(x).arg(&m).arg(&n_in).arg(&m_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn rms_norm_quant_split_q8(
            &self,
            a_qs: &mut CudaSlice<u8>,
            a_scales: &mut CudaSlice<f32>,
            x: &CudaSlice<f32>,
            weight: &CudaSlice<f32>,
            eps: f32,
            m: u32,
            n_in: u32,
        ) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let m_al = (m + 3) & !3;
            let cfg = LaunchConfig { grid_dim: (m, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&rk.norm_quant_split);
            lb.arg(a_qs).arg(a_scales).arg(x).arg(weight).arg(&eps).arg(&m).arg(&n_in).arg(&m_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn rms_norm_add_quant_split_q8(
            &self,
            a_qs: &mut CudaSlice<u8>,
            a_scales: &mut CudaSlice<f32>,
            x_io: &mut CudaSlice<f32>,
            add_in: &CudaSlice<f32>,
            weight: &CudaSlice<f32>,
            eps: f32,
            m: u32,
            n_in: u32,
        ) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let m_al = (m + 3) & !3;
            let cfg = LaunchConfig { grid_dim: (m, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&rk.norm_add_quant_split);
            lb.arg(a_qs).arg(a_scales).arg(x_io).arg(add_in).arg(weight).arg(&eps).arg(&m).arg(&n_in).arg(&m_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn post_add_norm_quant_split_q8(
            &self,
            a_qs: &mut CudaSlice<u8>,
            a_scales: &mut CudaSlice<f32>,
            x_io: &mut CudaSlice<f32>,
            o_in: &CudaSlice<f32>,
            post_w: &CudaSlice<f32>,
            next_w: &CudaSlice<f32>,
            eps: f32,
            m: u32,
            n_in: u32,
        ) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let m_al = (m + 3) & !3;
            let cfg = LaunchConfig { grid_dim: (m, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&rk.post_add_norm_quant_split);
            lb.arg(a_qs)
                .arg(a_scales)
                .arg(x_io)
                .arg(o_in)
                .arg(post_w)
                .arg(next_w)
                .arg(&eps)
                .arg(&m)
                .arg(&n_in)
                .arg(&m_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn post_add_quant_split_q8(
            &self,
            a_qs: &mut CudaSlice<u8>,
            a_scales: &mut CudaSlice<f32>,
            x_io: &mut CudaSlice<f32>,
            o_in: &CudaSlice<f32>,
            post_w: &CudaSlice<f32>,
            eps: f32,
            m: u32,
            n_in: u32,
        ) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let m_al = (m + 3) & !3;
            let cfg = LaunchConfig { grid_dim: (m, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&rk.post_add_quant_split);
            lb.arg(a_qs).arg(a_scales).arg(x_io).arg(o_in).arg(post_w).arg(&eps).arg(&m).arg(&n_in).arg(&m_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn gelu_mul_quant_split_q8(
            &self,
            a_qs: &mut CudaSlice<u8>,
            a_scales: &mut CudaSlice<f32>,
            pe: &CudaSlice<f32>,
            ple_tok: &CudaSlice<f32>,
            m: u32,
            n_in: u32,
        ) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let m_al = (m + 3) & !3;
            let total_blks = m * (n_in / 32);
            let cfg =
                LaunchConfig { grid_dim: (total_blks.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&rk.gelu_mul_quant_split);
            lb.arg(a_qs).arg(a_scales).arg(pe).arg(ple_tok).arg(&m).arg(&n_in).arg(&m_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        #[inline]
        pub fn decode_reduce_act_q8_ok(&self) -> bool {
            self.decode_reduce_act_q8.is_some()
        }

        #[inline]
        pub fn post_add_norm_quant_q8_ok(&self) -> bool {
            self.post_add_norm_quant_q8.is_some()
        }

        #[inline]
        pub fn post_add_quant_q8_ok(&self) -> bool {
            self.post_add_quant_q8.is_some()
        }

        #[inline]
        pub fn gelu_mul_quant_q8_ok(&self) -> bool {
            self.gelu_mul_quant_q8.is_some()
        }

        /// Fused `post_norm(o_in)` + `x_io = (x_io + o_in) * out_scale` + optional `out_norm = next_norm(x_io)` + 40-byte `ActQ8`.
        #[allow(clippy::too_many_arguments)]
        pub fn post_add_norm_quant_q8(
            &self,
            out_act: &mut CudaSlice<u8>,
            out_norm: Option<&mut CudaSlice<f32>>,
            x_io: &mut CudaSlice<f32>,
            o_in: &CudaSlice<f32>,
            post_w: &CudaSlice<f32>,
            next_w: &CudaSlice<f32>,
            eps: f32,
            out_scale: f32,
            m: u32,
            n_in: u32,
        ) -> Result<()> {
            let fun = self.post_add_norm_quant_q8.as_ref().context("gemma_post_add_norm_quant_q8 not loaded")?;
            let null_ptr: u64 = 0;
            let cfg = LaunchConfig { grid_dim: (m, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(fun);
            lb.arg(out_act);
            if let Some(no) = out_norm {
                lb.arg(no);
            } else {
                lb.arg(&null_ptr);
            }
            lb.arg(x_io).arg(o_in).arg(post_w).arg(next_w).arg(&eps).arg(&out_scale).arg(&m).arg(&n_in);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        /// Fused `post_norm(o_in)` + `x_io += o_in` + 40-byte `ActQ8` of updated `x_io`.
        #[allow(clippy::too_many_arguments)]
        pub fn post_add_quant_q8(
            &self,
            out_act: &mut CudaSlice<u8>,
            x_io: &mut CudaSlice<f32>,
            o_in: &CudaSlice<f32>,
            post_w: &CudaSlice<f32>,
            eps: f32,
            m: u32,
            n_in: u32,
        ) -> Result<()> {
            let fun = self.post_add_quant_q8.as_ref().context("gemma_post_add_quant_q8 not loaded")?;
            let cfg = LaunchConfig { grid_dim: (m, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(fun);
            lb.arg(out_act).arg(x_io).arg(o_in).arg(post_w).arg(&eps).arg(&m).arg(&n_in);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        /// Fused `gelu_tanh(pe) * ple_tok` -> 40-byte `ActQ8` blocks (`block=256`, 8 warps/CTA).
        pub fn gelu_mul_quant_q8(
            &self,
            out_act: &mut CudaSlice<u8>,
            pe: &CudaSlice<f32>,
            ple_tok: &CudaSlice<f32>,
            n_blocks: u32,
        ) -> Result<()> {
            if n_blocks == 0 {
                return Ok(());
            }
            let fun = self.gelu_mul_quant_q8.as_ref().context("gemma_gelu_mul_quant_q8 not loaded")?;
            let cfg =
                LaunchConfig { grid_dim: (n_blocks.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(fun);
            lb.arg(out_act).arg(pe).arg(ple_tok).arg(&n_blocks);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        /// `y[m, n_out] = a_split[m, n_in] · W_repackedᵀ` (`128 x 64`, 2 CTAs/SM, I2F).
        pub fn mm_repacked(
            &self,
            y: &mut CudaSlice<f32>,
            w: &RepackedQ8,
            a_qs: &CudaSlice<u8>,
            a_scales: &CudaSlice<f32>,
            m: u32,
        ) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let n_in = w.n_in as u32;
            let n_out = w.n_out as u32;
            let n_out_al = w.n_out_al as u32;
            let m_al = (m + 3) & !3;
            let cfg = LaunchConfig {
                grid_dim: (m.div_ceil(64), n_out.div_ceil(128), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: REPACK64_SMEM,
            };
            let mut lb = self.stream.launch_builder(&rk.mm_64);
            lb.arg(y)
                .arg(&w.qs)
                .arg(&w.scales)
                .arg(a_qs)
                .arg(a_scales)
                .arg(&m)
                .arg(&n_in)
                .arg(&n_out)
                .arg(&n_out_al)
                .arg(&m_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        /// Fused GeGLU + Split-ActQ8 `gate_up` GEMM on repacked `Q8_0` weights (`128 x 64`, 2 CTAs/SM).
        #[allow(clippy::too_many_arguments)]
        pub fn mm_repacked_gated(
            &self,
            out_qs: &mut CudaSlice<u8>,
            out_scales: &mut CudaSlice<f32>,
            w: &RepackedQ8,
            a_qs: &CudaSlice<u8>,
            a_scales: &CudaSlice<f32>,
            m: u32,
        ) -> Result<()> {
            let rk = self.repack.as_ref().context("repack not loaded")?;
            let n_in = w.n_in as u32;
            let inter = (w.n_out / 2) as u32;
            let n_out_al = w.n_out_al as u32;
            let m_al = (m + 3) & !3;
            let cfg = LaunchConfig {
                grid_dim: (m.div_ceil(64), inter.div_ceil(64), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: REPACK64_SMEM,
            };
            let mut lb = self.stream.launch_builder(&rk.mm_gated_64);
            lb.arg(out_qs)
                .arg(out_scales)
                .arg(&w.qs)
                .arg(&w.scales)
                .arg(a_qs)
                .arg(a_scales)
                .arg(&m)
                .arg(&n_in)
                .arg(&inter)
                .arg(&n_out_al)
                .arg(&m_al);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        /// True when the fused QKV epilogue handles `head_dim`.
        pub fn has_qkv_post(&self, head_dim: usize) -> bool {
            self.qkv_post.is_some() && (head_dim == 256 || head_dim == 512)
        }

        /// Drop the fused QKV epilogue (callers fall back to the unfused chain), for A/B tests.
        #[cfg(test)]
        pub fn disable_qkv_post(&mut self) {
            self.qkv_post = None;
        }

        /// Fused per-head q/k/v RMSNorm + NEOX RoPE + paged KV write (see `gemma_k.rs`).
        /// `src_*` / pools are raw device addresses (`src_q` may alias `q_out`); `own_kv == false`
        /// touches only the q heads (pools / k / v sources ignored).
        #[allow(clippy::too_many_arguments)]
        pub fn qkv_post(
            &self,
            q_out: &mut CudaSlice<f32>,
            k_pool: u64,
            v_pool: u64,
            src_q: u64,
            src_k: u64,
            src_v: u64,
            stride_q: u32,
            stride_kv: u32,
            q_norm: &CudaSlice<f32>,
            k_norm: Option<&CudaSlice<f32>>,
            cos: &CudaSlice<f32>,
            sin: &CudaSlice<f32>,
            slots: &CudaSlice<u32>,
            m: u32,
            nq: u32,
            nkv: u32,
            own_kv: bool,
            head_dim: usize,
            eps: f32,
            kv_dtype: u32,
        ) -> Result<()> {
            let fs = self.qkv_post.as_ref().context("gemma_k qkv_post not loaded")?;
            let f = &fs[usize::from(head_dim == 512)];
            let n_slots = nq + if own_kv { 2 * nkv } else { 0 };
            let cfg = LaunchConfig {
                grid_dim: ((m * n_slots).div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let own = u32::from(own_kv);
            let k_norm = k_norm.unwrap_or(q_norm);
            let mut lb = self.stream.launch_builder(f);
            lb.arg(q_out)
                .arg(&k_pool)
                .arg(&v_pool)
                .arg(&src_q)
                .arg(&src_k)
                .arg(&src_v)
                .arg(&stride_q)
                .arg(&stride_kv)
                .arg(q_norm)
                .arg(k_norm)
                .arg(cos)
                .arg(sin)
                .arg(slots)
                .arg(&m)
                .arg(&nq)
                .arg(&nkv)
                .arg(&own)
                .arg(&eps)
                .arg(&kv_dtype);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(())
        }

        /// `out_act[m, inter/32]` (ActQ8) = `quant(gelu_tanh(x·Wgᵀ) · (x·Wuᵀ))` for a fused
        /// `[gate; up]` `Q8_0` weight `w` (`2·inter` rows of `n_in`) and ActQ8 `x_act`, in one
        /// launch. `Ok(false)` = not applicable (caller runs GEMM + `gated_mlp_split_quant_q8`).
        #[allow(clippy::too_many_arguments)]
        pub fn ffn_gated(
            &self,
            out_act: &mut CudaSlice<u8>,
            w: &CudaSlice<u8>,
            x_act: &CudaSlice<u8>,
            m: u32,
            n_in: u32,
            inter: u32,
        ) -> Result<bool> {
            let Some(fun) = &self.gated else { return Ok(false) };
            if m < GATED_MIN_M || !n_in.is_multiple_of(64) || !inter.is_multiple_of(64) {
                return Ok(false);
            }
            let need_w = 2 * inter as usize * (n_in as usize / 32) * 34;
            let need_a = m as usize * (n_in as usize / 32) * 40;
            let need_o = m as usize * (inter as usize / 32) * 40;
            if w.len() < need_w || x_act.len() < need_a || out_act.len() < need_o {
                return Ok(false);
            }
            let cfg = LaunchConfig {
                grid_dim: (m.div_ceil(128), inter / 64, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: GATED_SMEM,
            };
            let mut lb = self.stream.launch_builder(fun);
            lb.arg(out_act).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&inter);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            Ok(true)
        }

        /// True when the split-K GEMM is loaded.
        pub fn has_sk(&self) -> bool {
            self.sk.is_some()
        }

        /// Split-K count for an `m x n_out x n_in` split-K GEMM: fill ~2 CTAs per SM (one is
        /// resident at a time; the second wave hides the tail) with >= 2 K-chunks per split.
        pub fn sk_splits(&self, m: u32, n_in: u32, n_out: u32) -> u32 {
            let ctas = n_out.div_ceil(64).max(1);
            let chunks = n_in / 256;
            let mut n = (2 * self.num_sms).div_ceil(ctas).min((chunks / 2).max(1)).clamp(1, 16);
            while n > 1 && (n * m * n_out) as usize > SK_PART_FLOATS {
                n -= 1;
            }
            n
        }

        /// `y[m, n_out] = x_act[m, n_in] · Wᵀ` (`Q8_0` weights, `ActQ8` activations) through the
        /// split-K tensor-core GEMM. `Ok(false)` = not applicable (caller falls back).
        pub fn w8a8_sk(
            &self,
            y: &mut CudaSlice<f32>,
            w: &CudaSlice<u8>,
            x_act: &CudaSlice<u8>,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) -> Result<bool> {
            let (Some((fs, red)), Some(part)) = (&self.sk, &self.sk_part) else { return Ok(false) };
            if m == 0 || m > 64 || !n_in.is_multiple_of(256) {
                return Ok(false);
            }
            let need_w = n_out as usize * (n_in as usize / 32) * 34;
            let need_a = m as usize * (n_in as usize / 32) * 40;
            if w.len() < need_w || x_act.len() < need_a || y.len() < (m * n_out) as usize {
                return Ok(false);
            }
            let vi = if m <= 16 {
                0
            } else if m <= 32 {
                1
            } else {
                2
            };
            let n_splits = self.sk_splits(m, n_in, n_out);
            let cfg = LaunchConfig {
                grid_dim: (n_out.div_ceil(64), n_splits, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: SK_SMEM[vi],
            };
            let mut lb = self.stream.launch_builder(&fs[vi]);
            lb.arg(&mut *y).arg(part).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out).arg(&n_splits);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            if n_splits > 1 {
                let n = m * n_out;
                let cfg =
                    LaunchConfig { grid_dim: (n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut lb = self.stream.launch_builder(red);
                lb.arg(y).arg(part).arg(&n).arg(&n_splits);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
                unsafe { lb.launch(cfg) }?;
            }
            Ok(true)
        }

        /// `y[m, n_out] = x_act[m, n_in] . W^T` for `Q4_0` / `Q4_1` weights (`ActQ8` activations) through the split-K
        /// W4A8 tensor-core GEMM. `Ok(false)` = not applicable (caller falls back).
        pub fn w4_sk(
            &self,
            y: &mut CudaSlice<f32>,
            w: &CudaSlice<u8>,
            x_act: &CudaSlice<u8>,
            m: u32,
            n_in: u32,
            n_out: u32,
            q1: bool,
        ) -> Result<bool> {
            let (Some(fs), Some((_, red)), Some(part)) = (&self.w4sk, &self.sk, &self.sk_part) else {
                return Ok(false);
            };
            if m == 0 || m > 64 || !n_in.is_multiple_of(256) {
                return Ok(false);
            }
            let blk = if q1 { 20 } else { 18 };
            let need_w = n_out as usize * (n_in as usize / 32) * blk;
            let need_a = m as usize * (n_in as usize / 32) * 40;
            let aligned = {
                let (p, _g) = cudarc::driver::DevicePtr::device_ptr(w, &self.stream);
                p % 16 == 0
            };
            if !aligned || w.len() < need_w || x_act.len() < need_a || y.len() < (m * n_out) as usize {
                return Ok(false);
            }
            let vi = if m <= 16 {
                0
            } else if m <= 32 {
                1
            } else {
                2
            };
            let vi = vi + if q1 { 3 } else { 0 };
            let n_splits = self.sk_splits(m, n_in, n_out);
            let cfg = LaunchConfig {
                grid_dim: (n_out.div_ceil(64), n_splits, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: W4SK_SMEM[vi],
            };
            let mut lb = self.stream.launch_builder(&fs[vi]);
            lb.arg(&mut *y).arg(part).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out).arg(&n_splits);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            if n_splits > 1 {
                let n = m * n_out;
                let cfg =
                    LaunchConfig { grid_dim: (n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut lb = self.stream.launch_builder(red);
                lb.arg(y).arg(part).arg(&n).arg(&n_splits);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
                unsafe { lb.launch(cfg) }?;
            }
            Ok(true)
        }

        /// `(kernel, registers/thread, local bytes/thread, resident CTAs/SM)` (bench diagnostics).
        pub fn jit_info(&self) -> Vec<(&'static str, i32, i32, u32)> {
            let mut v: Vec<(&'static str, &CudaFunction, u32, u32)> = Vec::new();
            if let Some((fs, red)) = &self.decode_attn {
                let p = self.pipelined;
                v.push((if p { "decode_attn_pipe_d256" } else { "decode_attn_d256" }, &fs[0], 128, 0));
                v.push((if p { "decode_attn_pipe_d512" } else { "decode_attn_d512" }, &fs[1], 128, 0));
                v.push(("decode_reduce", red, 128, 0));
            }
            if let Some((fs, _)) = &self.sk {
                for i in 0..3 {
                    v.push((SK_NAMES[i], &fs[i], 128, SK_SMEM[i]));
                }
            }
            if let Some(fun) = &self.gated {
                v.push((GATED_NAME, fun, 512, GATED_SMEM));
            }
            if let Some(rk) = &self.repack {
                v.push(("mm_repacked_128x64", &rk.mm_64, 256, REPACK64_SMEM));
                v.push(("mm_repacked_gated_64", &rk.mm_gated_64, 256, REPACK64_SMEM));
                v.push(("gemv_repacked_m1", &rk.gemv[0], 256, 0));
                v.push(("sk_repacked_t32", &rk.sk_rp[1], 128, RSK_SMEM[1]));
            }
            if let Some(fa) = &self.fa512 {
                v.push(("fa_prefill_hd512_f32", &fa.f32_acc, 256, FA512_SMEM));
                v.push(("fa_prefill_hd512_f16t", &fa.f16_tile, 256, FA512_SMEM));
            }
            v.into_iter()
                .map(|(n, f, bsz, smem)| {
                    let occ = f.occupancy_max_active_blocks_per_multiprocessor(bsz, smem as usize, None).unwrap_or(0);
                    (n, f.num_regs().unwrap_or(-1), f.local_size_bytes().unwrap_or(-1), occ)
                })
                .collect()
        }

        /// True when [`Self::decode_attn`] handles this head geometry.
        pub fn decode_attn_ok(&self, n_q_heads: u32, n_kv_heads: u32, head_dim: u32) -> bool {
            self.decode_attn.is_some()
                && n_kv_heads > 0
                && n_q_heads.is_multiple_of(n_kv_heads)
                && (head_dim == 256 || head_dim == 512 || (head_dim == 128 && self.attn_d128.is_some()))
        }

        /// Split-KV count for a launch: ~3 CTAs per SM (the resident limit), a floor of keys per
        /// CTA, at most 64 splits, within the partials scratch. Depends only on static shapes and the
        /// block-table stride, so it is fixed inside a captured CUDA graph.
        pub fn decode_splits(
            &self,
            batch: u32,
            max_seq_len: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            window: u32,
        ) -> u32 {
            let n_sub = (n_q_heads / n_kv_heads).div_ceil(GH).max(1);
            let ctas = (batch * n_kv_heads * n_sub).max(1);
            let eff = if window > 0 { max_seq_len.min(window) } else { max_seq_len };
            // Keys per CTA floor: tunable via `TLLM_GEMMA_ATTN_MIN_KEYS`.
            // Wave 12A: `32` (hd=256) / `16` (hd=512) doubles SM occupancy on short/medium B=1
            // contexts (where fused `decode_reduce_act_q8` outputs ActQ8 directly) while keeping
            // large-batch `n_splits` naturally bounded by `(3 * num_sms) / ctas`.
            static MIN_KEYS_ENV: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
            let env_mk = *MIN_KEYS_ENV
                .get_or_init(|| std::env::var("TLLM_GEMMA_ATTN_MIN_KEYS").ok().and_then(|v| v.parse().ok()));
            let min_keys = if let Some(mk) = env_mk {
                if head_dim == 512 {
                    (mk / 2).max(8)
                } else {
                    mk.max(8)
                }
            } else {
                match (self.pipelined && head_dim != 128, head_dim == 512) {
                    (true, false) => 32,
                    (true, true) => 16,
                    (false, false) => 32,
                    (false, true) => 16,
                }
            };
            let mut n = (3 * self.num_sms).div_ceil(ctas).min(eff.div_ceil(min_keys)).clamp(1, 64);
            let per_split = (batch * n_q_heads) as usize * (2 + head_dim as usize);
            while n > 1 && per_split * n as usize > PARTIALS_FLOATS {
                n -= 1;
            }
            n
        }

        /// FlashInfer-style split-KV GQA decode attention over the paged KV pool; same contract as
        /// [`crate::ptx::Kernels::paged_attn_decode`] (`out = [batch, n_q, hd]`).
        #[allow(clippy::too_many_arguments)]
        pub fn decode_attn(
            &self,
            out: &mut CudaSlice<f32>,
            q: &CudaSlice<f32>,
            k_pool: &CudaSlice<u8>,
            v_pool: &CudaSlice<u8>,
            block_tables: &CudaSlice<u32>,
            seq_lens: &CudaSlice<u32>,
            batch: u32,
            max_blocks_per_seq: u32,
            block_size: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            scale: f32,
            window: u32,
            softcap: f32,
            kv_dtype: u32,
        ) -> Result<()> {
            self.decode_attn_maybe_act(
                out,
                None,
                q,
                k_pool,
                v_pool,
                block_tables,
                seq_lens,
                batch,
                max_blocks_per_seq,
                block_size,
                n_q_heads,
                n_kv_heads,
                head_dim,
                scale,
                window,
                softcap,
                kv_dtype,
            )?;
            Ok(())
        }

        /// Like [`Self::decode_attn`], but when `out_act` is `Some`, `n_splits > 1`, and
        /// `gemma_k_decode_reduce_act_q8` is loaded, reduces directly into 40-byte `ActQ8` blocks
        /// and returns `Ok(true)` (skipping `out` write/read).
        #[allow(clippy::too_many_arguments)]
        pub fn decode_attn_maybe_act(
            &self,
            out: &mut CudaSlice<f32>,
            mut out_act: Option<&mut CudaSlice<u8>>,
            q: &CudaSlice<f32>,
            k_pool: &CudaSlice<u8>,
            v_pool: &CudaSlice<u8>,
            block_tables: &CudaSlice<u32>,
            seq_lens: &CudaSlice<u32>,
            batch: u32,
            max_blocks_per_seq: u32,
            block_size: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            scale: f32,
            window: u32,
            softcap: f32,
            kv_dtype: u32,
        ) -> Result<bool> {
            let Some((attn_fs, attn_red)) = &self.decode_attn else {
                anyhow::bail!("gemma_k decode attention not loaded");
            };
            if batch == 0 {
                return Ok(false);
            }
            let n_splits = self.decode_splits(
                batch,
                max_blocks_per_seq.saturating_mul(block_size),
                n_q_heads,
                n_kv_heads,
                head_dim,
                window,
            );
            let n_sub = (n_q_heads / n_kv_heads).div_ceil(GH).max(1);
            // Wave 12A: when `n_splits == 1` and `out_act` is requested, run fused `ActQ8`-output
            // pipelined decode attention (eliminates FP32 `attn` write/read + `quantize_act_q8` launch!).
            if n_splits == 1 && (head_dim == 256 || head_dim == 512) {
                if let (Some(act), Some(q8_fs)) = (out_act.as_deref_mut(), self.decode_attn_pipe_q8.as_ref()) {
                    let fun = if head_dim == 512 { &q8_fs[1] } else { &q8_fs[0] };
                    let cfg = LaunchConfig {
                        grid_dim: (batch * n_kv_heads * n_sub, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut lb = self.stream.launch_builder(fun);
                    lb.arg(act)
                        .arg(q)
                        .arg(k_pool)
                        .arg(v_pool)
                        .arg(block_tables)
                        .arg(seq_lens)
                        .arg(&max_blocks_per_seq)
                        .arg(&block_size)
                        .arg(&n_q_heads)
                        .arg(&n_kv_heads)
                        .arg(&scale)
                        .arg(&window)
                        .arg(&softcap)
                        .arg(&kv_dtype);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
                    unsafe { lb.launch(cfg) }?;
                    return Ok(true);
                }
            }
            let f = match (head_dim, &self.attn_d128) {
                (128, Some(f128)) => f128,
                (512, _) => &attn_fs[1],
                _ => &attn_fs[0],
            };
            let cfg = LaunchConfig {
                grid_dim: (batch * n_kv_heads * n_sub, n_splits, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = self.stream.launch_builder(f);
            lb.arg(&mut *out)
                .arg(&self.partials)
                .arg(q)
                .arg(k_pool)
                .arg(v_pool)
                .arg(block_tables)
                .arg(seq_lens)
                .arg(&max_blocks_per_seq)
                .arg(&block_size)
                .arg(&n_q_heads)
                .arg(&n_kv_heads)
                .arg(&scale)
                .arg(&window)
                .arg(&softcap)
                .arg(&kv_dtype)
                .arg(&n_splits);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
            unsafe { lb.launch(cfg) }?;
            if n_splits > 1 {
                let total_q = batch * n_q_heads;
                let cfg = LaunchConfig { grid_dim: (total_q, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                if let (Some(act), Some(red_q8)) =
                    (out_act.filter(|_| head_dim.is_multiple_of(32)), self.decode_reduce_act_q8.as_ref())
                {
                    let mut lb = self.stream.launch_builder(red_q8);
                    lb.arg(act).arg(&self.partials).arg(&total_q).arg(&n_splits).arg(&head_dim);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
                    unsafe { lb.launch(cfg) }?;
                    return Ok(true);
                }
                let mut lb = self.stream.launch_builder(attn_red);
                lb.arg(out).arg(&self.partials).arg(&total_q).arg(&n_splits).arg(&head_dim);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Gemma inference
                unsafe { lb.launch(cfg) }?;
            }
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }
    }

    /// GPU + real model (`TLLM_GEMMA_GGUF=<gemma-4 gguf>`; skipped when unset): the live crash
    /// shape. FP8 paged KV, `prefill_chunk = 4096`, an 8385-token prompt submitted the way the
    /// engine does (one 8192-token step = two un-synced 4096 chunks, then 193 tokens at
    /// `pos0 = 8192`) on offset block ids, then greedy decode. The prompt repeats a random
    /// 5000-token pattern, so the continuation is known and needs recall across chunk boundaries
    /// through FP8 pages (incl. the KV-shared layers, whose q-only epilogue reads pages the own-KV
    /// layers wrote in earlier chunks). Fused and unfused QKV epilogues must both reproduce the
    /// pattern and agree on the logits; the fused path rerun must be bit-identical.
    #[test]
    fn gpu_gemma_fused_prefill_fp8_chunks_match_unfused() -> Result<()> {
        use tllm_core::engine::{Backend, ForwardItem};
        let Ok(path) = std::env::var("TLLM_GEMMA_GGUF") else {
            eprintln!("skip gpu_gemma_fused_prefill_fp8_chunks_match_unfused: set TLLM_GEMMA_GGUF");
            return Ok(());
        };
        if !crate::driver_present() {
            eprintln!("skip gpu_gemma_fused_prefill_fp8_chunks_match_unfused: no NVIDIA driver");
            return Ok(());
        }
        let cfg = GemmaConfig::from_gguf(&Gguf::open(&path)?)?;
        assert!(cfg.own_kv_layers < cfg.n_layers, "test wants a model with KV-shared layers");
        let vocab = cfg.vocab as u32;
        let mut be = GemmaBackend::load(&path, 0, cfg)?;
        be.configure_runtime(true, 0, 4096)?;
        // A sub-GiB budget is honoured as-is (keeps the test small on a shared card).
        be.enable_paged_kv(tllm_core::gpu::ComputeCap::new(8, 9), "fp8", 16, 16384, 768 << 20)?;
        assert_eq!(be.paged_kv.as_ref().unwrap().dtype, KvDtype::FP8E4M3);
        if !be.gk.as_ref().is_some_and(|g| g.has_qkv_post(256)) || be.prefill_ws.as_ref().is_none_or(|w| w.cap < 4096) {
            eprintln!("skip: qkv_post kernels or the 4096-token prefill workspace unavailable");
            return Ok(());
        }
        let mut rng = Lcg(77);
        let n = 8385usize;
        let period = 5000usize;
        let pat: Vec<u32> = (0..period).map(|_| 100 + rng.next() % (vocab - 1000)).collect();
        let prompt: Vec<u32> = (0..n).map(|i| pat[i % period]).collect();
        let expect: Vec<u32> = (n..n + 5).map(|i| pat[i % period]).collect();
        let bt: Vec<u32> = (0..(n + 16).div_ceil(16) as u32).map(|b| 37 + b).collect();
        let item = |start: usize, toks: Vec<u32>, need_logits: bool| ForwardItem {
            seq: 1,
            tokens: toks,
            start_pos: start,
            block_table: bt.clone(),
            need_logits,
            embed_overrides: vec![],
        };
        let run = |be: &mut GemmaBackend| -> Result<(Vec<f32>, Vec<u32>)> {
            assert!(be.forward_step(&[item(0, prompt[..8192].to_vec(), false)], &[false])?.is_empty());
            let r = be.forward_step(&[item(8192, prompt[8192..].to_vec(), true)], &[false])?;
            let Some(StepLogits::Full(logits)) = r.into_iter().next() else { bail!("expected full logits") };
            let mut toks = vec![argmax_u32(&logits)];
            for i in 0..4 {
                let r = be.forward_step(&[item(n + i, vec![*toks.last().unwrap()], true)], &[true])?;
                toks.push(match &r[0] {
                    StepLogits::GreedyToken(t) => *t,
                    StepLogits::Full(v) => argmax_u32(v),
                });
            }
            be.release(1);
            Ok((logits, toks))
        };
        let (l_fused, t_fused) = run(&mut be)?;
        // Same path twice must be bit-identical (catches host/GPU staging races).
        let (l_again, t_again) = run(&mut be)?;
        assert!(l_fused == l_again && t_fused == t_again, "fused prefill is not deterministic");
        be.gk.as_mut().unwrap().disable_qkv_post();
        be.ws.decode_graphs.clear();
        let (l_ref, t_ref) = run(&mut be)?;
        let err = l_fused.iter().zip(&l_ref).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
        let amp = l_ref.iter().fold(0.0f32, |a, x| a.max(x.abs()));
        eprintln!("fused vs unfused prefill logits: max |diff| {err:.4} (max |logit| {amp:.2}); tokens {t_fused:?} / {t_ref:?}");
        assert!(l_fused.iter().all(|x| x.is_finite()), "non-finite fused logits");
        assert_eq!(t_ref, expect, "unfused path lost the repeated pattern");
        assert_eq!(t_fused, expect, "fused path lost the repeated pattern");
        // Measured ~0.04: tail-logit noise from the W8A8 activation rounding + FP8 KV.
        assert!(err <= 0.1 * amp, "fused prefill logits diverge: max |diff| {err} vs max |logit| {amp}");
        Ok(())
    }

    /// GPU: split-K small-batch W8A8 GEMM matches the shared dispatcher on random `Q8_0` weights
    /// (all three token tiles, split and unsplit, ragged `n_out`). No-op without a driver.
    #[test]
    fn gpu_gemma_w8a8_sk_matches_shared() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_gemma_w8a8_sk_matches_shared: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(g) = gk::GemmaK::load(&ctx, &s)?.filter(|g| g.has_sk()) else {
            eprintln!("skip: split-K GEMM not loaded (pre-sm_80 or stale PTX)");
            return Ok(());
        };
        let mut rng = Lcg(11);
        for &(n_in, n_out) in &[(2560u32, 2600u32), (10240, 2560), (256, 333)] {
            let nblk = (n_in / 32) as usize;
            let mut wh = vec![0u8; n_out as usize * nblk * 34 + 16];
            for b in 0..n_out as usize * nblk {
                let d = half::f16::from_f32(0.01 + (rng.next() % 64) as f32 * 1e-3).to_bits().to_le_bytes();
                wh[b * 34] = d[0];
                wh[b * 34 + 1] = d[1];
                for i in 0..32 {
                    wh[b * 34 + 2 + i] = rng.next() as u8;
                }
            }
            let w = s.clone_htod(&wh)?;
            for &m in &[2u32, 13, 32, 47, 64] {
                let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| rng.f()).collect();
                let x = s.clone_htod(&xh)?;
                let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
                k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
                let mut y0 = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                let mut y1 = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                k.gemm_gguf(&mut y0, &w, &x, Some(&act), m, n_in, n_out, GgmlType::Q8_0)?;
                assert!(g.w8a8_sk(&mut y1, &w, &act, m, n_in, n_out)?);
                s.synchronize()?;
                let (a, b) = (s.clone_dtoh(&y0)?, s.clone_dtoh(&y1)?);
                let scale = a.iter().fold(0.0f32, |acc, &v| acc.max(v.abs())).max(1e-6);
                let err = a.iter().zip(&b).fold(0.0f32, |acc, (p, q)| acc.max((p - q).abs()));
                assert!(err <= 1e-4 * scale, "w8a8_sk {n_in}x{n_out} m={m}: max err {err} (|ref| {scale})");
            }
        }
        Ok(())
    }

    /// GPU: fused GeGLU `gate_up` GEMM (`gemma_mm_gated_128x128`) is byte-identical to the
    /// smem-tiled W8A8 GEMM + `gated_mlp_split_quant_q8` (gelu) it replaces (ragged `m`).
    #[test]
    fn gpu_gemma_ffn_gated_matches_unfused() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_gemma_ffn_gated_matches_unfused: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(g) = gk::GemmaK::load(&ctx, &s)? else {
            eprintln!("skip: gemma_k not loaded");
            return Ok(());
        };
        if !k.has_w8a8_tiled() {
            eprintln!("skip: tiled W8A8 GEMM not loaded (pre-sm_80)");
            return Ok(());
        }
        let mut rng = Lcg(23);
        let (n_in, inter) = (2560u32, 640u32);
        let n_out = 2 * inter;
        let nblk = (n_in / 32) as usize;
        let mut wh = vec![0u8; n_out as usize * nblk * 34 + 16];
        for b in 0..n_out as usize * nblk {
            let d = half::f16::from_f32(0.002 + (rng.next() % 64) as f32 * 1e-4).to_bits().to_le_bytes();
            wh[b * 34] = d[0];
            wh[b * 34 + 1] = d[1];
            for i in 0..32 {
                wh[b * 34 + 2 + i] = rng.next() as u8;
            }
        }
        let w = s.clone_htod(&wh)?;
        for &m in &[256u32, 300, 1000] {
            let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| rng.f()).collect();
            let x = s.clone_htod(&xh)?;
            let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
            k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
            let out_len = m as usize * (inter as usize / 32) * 40;
            let mut y = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            let mut ref_act = s.alloc_zeros::<u8>(out_len)?;
            k.gemm_w8a8_tiled_act(&mut y, &w, &act, m, n_in, n_out, GgmlType::Q8_0, 0)?;
            k.gated_mlp_split_quant_q8(&mut ref_act, None, &y, m, inter, 1, 0.0)?;
            let mut got = s.alloc_zeros::<u8>(out_len)?;
            if !g.ffn_gated(&mut got, &w, &act, m, n_in, inter)? {
                eprintln!("skip: fused GeGLU GEMM not loaded (stale PTX)");
                return Ok(());
            }
            s.synchronize()?;
            let (a, b) = (s.clone_dtoh(&ref_act)?, s.clone_dtoh(&got)?);
            let bad = a.iter().zip(&b).filter(|(p, q)| p != q).count();
            assert_eq!(bad, 0, "ffn_gated m={m}: {bad}/{} bytes differ", a.len());
        }
        Ok(())
    }

    /// GPU: fused QKV epilogue == split3 + rms_norm + rope_neox + paged_kv_write (bf16 + f16
    /// pools, hd 256 / 512, own and shared KV). No-op without a driver.
    #[test]
    fn gpu_gemma_qkv_post_matches_shared() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_gemma_qkv_post_matches_shared: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(g) = gk::GemmaK::load(&ctx, &s)?.filter(|g| g.has_qkv_post(256)) else {
            eprintln!("skip: qkv_post not loaded");
            return Ok(());
        };
        let mut rng = Lcg(5);
        let (nq, nkv, m) = (8u32, 2u32, 5u32);
        for &hd in &[256u32, 512] {
            for &kv_dtype in &[0u32, 1] {
                for &own in &[true, false] {
                    let (qd, kvd) = (nq * hd, nkv * hd);
                    let row = qd + 2 * kvd;
                    let src: Vec<f32> = (0..(m * row) as usize).map(|_| rng.f() * 3.0).collect();
                    let qn: Vec<f32> = (0..hd).map(|_| 1.0 + rng.f() * 0.5).collect();
                    let kn: Vec<f32> = (0..hd).map(|_| 1.0 + rng.f() * 0.5).collect();
                    let cs: Vec<f32> = (0..(m * hd / 2) as usize).map(|_| rng.f()).collect();
                    let sn: Vec<f32> = cs.iter().map(|c| (1.0 - c * c).sqrt()).collect();
                    let slots: Vec<u32> = (0..m).map(|i| 3 + i * 7).collect();
                    let n_slots = 64usize;
                    let src_d = s.clone_htod(&src)?;
                    let (qn_d, kn_d) = (s.clone_htod(&qn)?, s.clone_htod(&kn)?);
                    let ones = s.clone_htod(&vec![1.0f32; hd as usize])?;
                    let (cs_d, sn_d) = (s.clone_htod(&cs)?, s.clone_htod(&sn)?);
                    let sl_d = s.clone_htod(&slots)?;
                    // Reference.
                    let mut q0 = s.alloc_zeros::<f32>((m * qd) as usize)?;
                    let mut k0 = s.alloc_zeros::<f32>((m * kvd) as usize)?;
                    let mut v0 = s.alloc_zeros::<f32>((m * kvd) as usize)?;
                    let pool_b = n_slots * kvd as usize * 2;
                    let mut kp0 = s.alloc_zeros::<u8>(pool_b)?;
                    let mut vp0 = s.alloc_zeros::<u8>(pool_b)?;
                    k.split3_rows(&mut q0, &mut k0, &mut v0, &src_d, m, qd, kvd, kvd)?;
                    k.rms_norm_inplace(&mut q0, &qn_d, 1e-6, m * nq, hd)?;
                    k.rope_neox(&mut q0, &cs_d, &sn_d, m, nq, hd)?;
                    if own {
                        k.rms_norm_inplace(&mut k0, &kn_d, 1e-6, m * nkv, hd)?;
                        k.rms_norm_inplace(&mut v0, &ones, 1e-6, m * nkv, hd)?;
                        k.rope_neox(&mut k0, &cs_d, &sn_d, m, nkv, hd)?;
                        k.paged_kv_write(&mut kp0, &mut vp0, &k0, &v0, &sl_d, m, kvd, kv_dtype)?;
                    }
                    // Fused.
                    let mut q1 = s.alloc_zeros::<f32>((m * qd) as usize)?;
                    let kp1 = s.alloc_zeros::<u8>(pool_b)?;
                    let vp1 = s.alloc_zeros::<u8>(pool_b)?;
                    let base = dev_addr(&s, &src_d);
                    g.qkv_post(
                        &mut q1,
                        dev_addr(&s, &kp1),
                        dev_addr(&s, &vp1),
                        base,
                        base + (qd * 4) as u64,
                        base + ((qd + kvd) * 4) as u64,
                        row,
                        row,
                        &qn_d,
                        Some(&kn_d),
                        &cs_d,
                        &sn_d,
                        &sl_d,
                        m,
                        nq,
                        nkv,
                        own,
                        hd as usize,
                        1e-6,
                        kv_dtype,
                    )?;
                    s.synchronize()?;
                    let (a, b) = (s.clone_dtoh(&q0)?, s.clone_dtoh(&q1)?);
                    let err = a.iter().zip(&b).fold(0.0f32, |acc, (x, y)| acc.max((x - y).abs()));
                    assert!(err < 1e-4, "qkv_post q hd{hd} kv{kv_dtype} own{own}: max err {err}");
                    let (ka, kb) = (s.clone_dtoh(&kp0)?, s.clone_dtoh(&kp1)?);
                    let (va, vb) = (s.clone_dtoh(&vp0)?, s.clone_dtoh(&vp1)?);
                    let half_err = |x: &[u8], y: &[u8]| -> u32 {
                        x.chunks(2)
                            .zip(y.chunks(2))
                            .map(|(p, q)| {
                                (u16::from_le_bytes([p[0], p[1]]) as i32 - u16::from_le_bytes([q[0], q[1]]) as i32)
                                    .unsigned_abs()
                            })
                            .max()
                            .unwrap_or(0)
                    };
                    // At most 1 ulp of the 16-bit KV format (sum-of-squares order differs).
                    assert!(
                        half_err(&ka, &kb) <= 1 && half_err(&va, &vb) <= 1,
                        "qkv_post kv hd{hd} kv{kv_dtype} own{own}"
                    );
                }
            }
        }
        Ok(())
    }

    /// GPU: `gk::GemmaK::decode_attn` matches the shared GQA decode kernel on random paged KV
    /// (BF16 + FP8, sliding + global, ragged lengths, B = 1 / 3 / 32). No-op without a driver.
    #[test]
    fn gpu_gemma_decode_attn_matches_shared() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_gemma_decode_attn_matches_shared: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(g) = gk::GemmaK::load(&ctx, &s)? else {
            eprintln!("skip: gemma_k kernels not in the embedded PTX");
            return Ok(());
        };
        let mut rng = Lcg(7);
        let bs = 16u32;
        for &(kv_dtype, bpe) in &[(1u32, 2usize), (2, 1)] {
            for &(nq, nkv, hd, window) in
                &[(8u32, 2u32, 256u32, 512u32), (8, 2, 512, 0), (8, 1, 256, 512), (8, 1, 512, 0)]
            {
                for &b in &[1u32, 3, 32] {
                    let lens: Vec<u32> = (0..b).map(|i| [1u32, 37, 700, 2100][(i % 4) as usize] + i).collect();
                    let max_len = *lens.iter().max().unwrap();
                    let bps = max_len.div_ceil(bs) + 1;
                    let n_blocks = (b * bps) as usize;
                    // Physical blocks in a scrambled order.
                    let mut perm: Vec<u32> = (0..n_blocks as u32).collect();
                    for i in (1..perm.len()).rev() {
                        perm.swap(i, rng.next() as usize % (i + 1));
                    }
                    let kv_dim = (nkv * hd) as usize;
                    let pool = n_blocks * bs as usize * kv_dim * bpe;
                    let gen = |rng: &mut Lcg| -> Vec<u8> {
                        (0..pool)
                            .map(|i| {
                                if bpe == 1 {
                                    let v = (rng.next() & 0x77) as u8; // finite E4M3, |x| < 2^0
                                    v | if rng.next() & 1 == 1 { 0x80 } else { 0 }
                                } else if i % 2 == 1 {
                                    // bf16 high byte: sign + exponent near 1.0
                                    0x3e + (rng.next() % 2) as u8 + if rng.next() & 1 == 1 { 0x80 } else { 0 }
                                } else {
                                    rng.next() as u8
                                }
                            })
                            .collect()
                    };
                    let kp = s.clone_htod(&gen(&mut rng))?;
                    let vp = s.clone_htod(&gen(&mut rng))?;
                    let qh: Vec<f32> = (0..(b * nq * hd) as usize).map(|_| rng.f() * 0.2).collect();
                    let q = s.clone_htod(&qh)?;
                    let bt = s.clone_htod(&perm)?;
                    let sl = s.clone_htod(&lens)?;
                    let n_out = (b * nq * hd) as usize;
                    let mut o_ref = s.alloc_zeros::<f32>(n_out)?;
                    let mut o_new = s.alloc_zeros::<f32>(n_out)?;
                    k.paged_attn_decode(
                        &mut o_ref, &q, &kp, &vp, &bt, &sl, b, bps, bs, nq, nkv, hd, 1.0, window, 0.0, kv_dtype,
                    )?;
                    g.decode_attn(
                        &mut o_new, &q, &kp, &vp, &bt, &sl, b, bps, bs, nq, nkv, hd, 1.0, window, 0.0, kv_dtype,
                    )?;
                    s.synchronize()?;
                    let (r, n) = (s.clone_dtoh(&o_ref)?, s.clone_dtoh(&o_new)?);
                    let scale = r.iter().fold(0.0f32, |a, &x| a.max(x.abs())).max(1e-3);
                    let err = r.iter().zip(&n).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
                    assert!(
                        err <= 2e-3 * scale,
                        "decode attn kv{kv_dtype} nq{nq} nkv{nkv} hd{hd} w{window} b{b}: max err {err} (|ref| {scale})"
                    );
                }
            }
        }
        Ok(())
    }

    /// GPU: repacked `Q8_0` all-consumer `cp.async` prefill GEMMs (4-stage & 2-stage, plain &
    /// fused GeGLU) match `w8a8_tiled` + `gemma_mm_gated_128x128` to <= 1e-4 and print TOPS + JIT info.
    #[test]
    fn gpu_gemma_repacked_matches_and_bench() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_gemma_repacked_matches_and_bench: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let Some(g) = gk::GemmaK::load(&ctx, &s)?.filter(|g| g.has_repack()) else {
            eprintln!("skip: repacked GEMM not loaded");
            return Ok(());
        };
        for (name, regs, loc, occ) in g.jit_info() {
            eprintln!("[jit] {name:24}: regs={regs:3} local={loc:4}B occ={occ} CTAs/SM");
        }
        let mut rng = Lcg(31);
        // 1. Decode GEMV & Split-K accuracy on repacked Q8_0 weights
        let (n_in, inter) = (2560u32, 640u32);
        let n_out = 2 * inter;
        let nblk = (n_in / 32) as usize;
        let mut wh = vec![0u8; n_out as usize * nblk * 34 + 16];
        for b in 0..n_out as usize * nblk {
            let d = half::f16::from_f32(0.002 + (rng.next() % 64) as f32 * 1e-4).to_bits().to_le_bytes();
            wh[b * 34] = d[0];
            wh[b * 34 + 1] = d[1];
            for i in 0..32 {
                wh[b * 34 + 2 + i] = rng.next() as u8;
            }
        }
        let w = s.clone_htod(&wh)?;
        let w_rp = g.repack_q8_0(&w, n_in as usize, n_out as usize)?.context("repack failed")?;
        for &m in &[1u32, 2, 5, 8] {
            let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| rng.f()).collect();
            let x = s.clone_htod(&xh)?;
            let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
            k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
            let mut y_ref = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            k.gemm_w8a8_tiled_act(&mut y_ref, &w, &act, m, n_in, n_out, GgmlType::Q8_0, 0)?;
            let mut y_got = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            g.gemv_repacked(&mut y_got, &w_rp, &act, m)?;
            s.synchronize()?;
            let ref_h = s.clone_dtoh(&y_ref)?;
            let got_h = s.clone_dtoh(&y_got)?;
            let amp = ref_h.iter().fold(0.0f32, |a, &v| a.max(v.abs())).max(1e-6);
            let err = ref_h.iter().zip(&got_h).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
            assert!(err <= 1e-4 * amp, "gemv_repacked m={m}: max err {err} vs amp {amp}");
        }
        for &m in &[13u32, 32, 47, 64] {
            let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| rng.f()).collect();
            let x = s.clone_htod(&xh)?;
            let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
            k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
            let mut y_ref = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            k.gemm_w8a8_tiled_act(&mut y_ref, &w, &act, m, n_in, n_out, GgmlType::Q8_0, 0)?;
            let mut y_got = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            g.sk_repacked(&mut y_got, &w_rp, &act, m)?;
            s.synchronize()?;
            let ref_h = s.clone_dtoh(&y_ref)?;
            let got_h = s.clone_dtoh(&y_got)?;
            let amp = ref_h.iter().fold(0.0f32, |a, &v| a.max(v.abs())).max(1e-6);
            let err = ref_h.iter().zip(&got_h).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
            assert!(err <= 1e-4 * amp, "sk_repacked m={m}: max err {err} vs amp {amp}");
        }
        // Regression test: uneven split-K (`n_in=4096, n_out=2560, m=32` -> 16 chunks / 7 splits!)
        // with dirty `sk_part` from the calls above!
        {
            let (m_u, ni_u, no_u) = (32u32, 4096u32, 2560u32);
            let nb_u = (ni_u / 32) as usize;
            let mut wh_u = vec![0u8; no_u as usize * nb_u * 34 + 16];
            for b in 0..no_u as usize * nb_u {
                let d = half::f16::from_f32(0.002 + (rng.next() % 64) as f32 * 1e-4).to_bits().to_le_bytes();
                wh_u[b * 34] = d[0];
                wh_u[b * 34 + 1] = d[1];
                for i in 0..32 {
                    wh_u[b * 34 + 2 + i] = rng.next() as u8;
                }
            }
            let w_u = s.clone_htod(&wh_u)?;
            let w_u_rp = g.repack_q8_0(&w_u, ni_u as usize, no_u as usize)?.context("repack uneven")?;
            let xh_u: Vec<f32> = (0..(m_u * ni_u) as usize).map(|_| rng.f()).collect();
            let x_u = s.clone_htod(&xh_u)?;
            let mut act_u = s.alloc_zeros::<u8>(m_u as usize * nb_u * 40)?;
            k.quantize_act_q8(&mut act_u, &x_u, m_u * (ni_u / 32))?;
            let mut y_ref = s.alloc_zeros::<f32>((m_u * no_u) as usize)?;
            k.gemm_w8a8_tiled_act(&mut y_ref, &w_u, &act_u, m_u, ni_u, no_u, GgmlType::Q8_0, 0)?;
            let mut y_got = s.alloc_zeros::<f32>((m_u * no_u) as usize)?;
            g.sk_repacked(&mut y_got, &w_u_rp, &act_u, m_u)?;
            s.synchronize()?;
            let ref_h = s.clone_dtoh(&y_ref)?;
            let got_h = s.clone_dtoh(&y_got)?;
            let amp = ref_h.iter().fold(0.0f32, |a, &v| a.max(v.abs())).max(1e-6);
            let err = ref_h.iter().zip(&got_h).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
            assert!(err <= 1e-4 * amp, "sk_repacked uneven 4096x2560 m=32: max err {err} vs amp {amp}");
        }

        // 2. Prefill plain GEMM, fused GeGLU GEMM, and fused post_add_norm_quant_split_q8 accuracy
        for &m in &[256u32, 300, 1000] {
            let m_al = ((m + 3) & !3) as usize;
            let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| rng.f()).collect();
            let x = s.clone_htod(&xh)?;
            let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
            k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
            let mut a_qs = s.alloc_zeros::<u8>(m as usize * n_in as usize)?;
            let mut a_sc = s.alloc_zeros::<f32>((nblk / 2) * m_al * 2)?;
            g.quant_split_q8(&mut a_qs, &mut a_sc, &x, m, n_in)?;

            let mut y_ref = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            k.gemm_w8a8_tiled_act(&mut y_ref, &w, &act, m, n_in, n_out, GgmlType::Q8_0, 0)?;
            let mut y_got = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            g.mm_repacked(&mut y_got, &w_rp, &a_qs, &a_sc, m)?;
            s.synchronize()?;
            let y_ref_h = s.clone_dtoh(&y_ref)?;
            let got_h = s.clone_dtoh(&y_got)?;
            let amp = y_ref_h.iter().fold(0.0f32, |a, &v| a.max(v.abs())).max(1e-6);
            let err = y_ref_h.iter().zip(&got_h).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
            assert!(err <= 1e-4 * amp, "mm_repacked m={m}: max err {err} vs amp {amp}");

            let out_len = m as usize * (inter as usize / 32) * 40;
            let mut ref_act = s.alloc_zeros::<u8>(out_len)?;
            assert!(g.ffn_gated(&mut ref_act, &w, &act, m, n_in, inter)?);
            let nblk_o = (inter / 32) as usize;
            let mut o_qs = s.alloc_zeros::<u8>(m as usize * inter as usize)?;
            let mut o_sc = s.alloc_zeros::<f32>((nblk_o / 2) * m_al * 2)?;
            g.mm_repacked_gated(&mut o_qs, &mut o_sc, &w_rp, &a_qs, &a_sc, m)?;
            s.synchronize()?;
            let ref_act_h = s.clone_dtoh(&ref_act)?;
            let o_qs_h = s.clone_dtoh(&o_qs)?;
            let o_sc_h = s.clone_dtoh(&o_sc)?;
            let mut bad_q = 0usize;
            let mut max_ds = 0.0f32;
            for t in 0..m as usize {
                for kb in 0..nblk_o {
                    let ref_off = (t * nblk_o + kb) * 40;
                    let ref_d = f32::from_le_bytes(ref_act_h[ref_off..ref_off + 4].try_into().unwrap());
                    let got_d = o_sc_h[((kb >> 1) * m_al + t) * 2 + (kb & 1)];
                    max_ds = max_ds.max((ref_d - got_d).abs());
                    for j in 0..32 {
                        if ref_act_h[ref_off + 8 + j] != o_qs_h[t * inter as usize + kb * 32 + j] {
                            bad_q += 1;
                        }
                    }
                }
            }
            assert_eq!(bad_q, 0, "mm_repacked_gated m={m}: {bad_q} q bytes differ (max_ds={max_ds})");
            assert!(max_ds < 1e-6, "mm_repacked_gated m={m}: max scale diff {max_ds}");
        }

        // 3. Dedicated global head_dim = 512 FlashAttention-2 prefill accuracy & 32k benchmark
        if g.has_fa512() {
            let (nq, nkv, hd, bs) = (8u32, 2u32, 512u32, 16u32);
            for &kv_dt in &[KvDtype::F16, KvDtype::FP8E4M3] {
                let kv_dtype = kv_dt.code();
                let (start_pos, chunk_len) = (192u32, 97u32);
                let total_len = (start_pos + chunk_len) as usize;
                let n_blocks = total_len.div_ceil(bs as usize);
                let btable: Vec<u32> = (0..n_blocks as u32).rev().collect();
                let qh: Vec<f32> = (0..(chunk_len * nq * hd) as usize).map(|_| rng.f() * 0.25).collect();
                let kh: Vec<f32> = (0..(total_len * nkv as usize * hd as usize)).map(|_| rng.f() * 0.25).collect();
                let vh: Vec<f32> = (0..(total_len * nkv as usize * hd as usize)).map(|_| rng.f() * 0.25).collect();
                let slots: Vec<u32> =
                    (0..total_len).map(|p| btable[p / bs as usize] * bs + (p % bs as usize) as u32).collect();
                let q_d = s.clone_htod(&qh)?;
                let k_d = s.clone_htod(&kh)?;
                let v_d = s.clone_htod(&vh)?;
                let slots_d = s.clone_htod(&slots)?;
                let bt_d = s.clone_htod(&btable)?;
                let mut pool = PagedKvPool::allocate(&s, n_blocks, bs as usize, vec![(nkv * hd) as usize], kv_dt)?;
                pool.write_layer(&k, 0, &k_d, &v_d, &slots_d, total_len as u32)?;
                let k_pool = &pool.k_pools[0];
                let v_pool = &pool.v_pools[0];
                let mut o_ref = s.alloc_zeros::<f32>((chunk_len * nq * hd) as usize)?;
                k.paged_attn_prefill(
                    &mut o_ref, &q_d, k_pool, v_pool, &bt_d, start_pos, chunk_len, bs, nq, nkv, hd, 1.0, 0, 0.0,
                    kv_dtype,
                )?;
                let mut o_f32 = s.alloc_zeros::<f32>((chunk_len * nq * hd) as usize)?;
                g.fa_prefill_hd512(
                    &mut o_f32,
                    &q_d,
                    k_pool,
                    v_pool,
                    &bt_d,
                    start_pos,
                    chunk_len,
                    bs,
                    nq,
                    nkv,
                    1.0,
                    kv_dtype,
                    Some(false),
                )?;
                let mut o_f16 = s.alloc_zeros::<f32>((chunk_len * nq * hd) as usize)?;
                g.fa_prefill_hd512(
                    &mut o_f16,
                    &q_d,
                    k_pool,
                    v_pool,
                    &bt_d,
                    start_pos,
                    chunk_len,
                    bs,
                    nq,
                    nkv,
                    1.0,
                    kv_dtype,
                    Some(true),
                )?;
                s.synchronize()?;
                let ref_h = s.clone_dtoh(&o_ref)?;
                let f32_h = s.clone_dtoh(&o_f32)?;
                let f16_h = s.clone_dtoh(&o_f16)?;
                let amp = ref_h.iter().fold(0.0f32, |a, &v| a.max(v.abs())).max(1e-6);
                let err_f32 = ref_h.iter().zip(&f32_h).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
                let err_f16 = ref_h.iter().zip(&f16_h).fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
                eprintln!(
                    "[fa512] dtype={kv_dtype} amp={amp:.4} err_f32={err_f32:.3e} ({:.2e} rel) err_f16t={err_f16:.3e} ({:.2e} rel)",
                    err_f32 / amp,
                    err_f16 / amp
                );
                assert!(err_f32 <= 5e-4 * amp, "fa512_f32 dtype={kv_dtype}: err {err_f32} vs amp {amp}");
                assert!(err_f16 <= 2e-2 * amp, "fa512_f16t dtype={kv_dtype}: err {err_f16} vs amp {amp}");
            }

            // Benchmark 32k tail chunk (start_pos=28672, chunk_len=4096, FP8 KV)
            let (sp, cl) = (28672u32, 4096u32);
            let n_blocks = ((sp + cl) / bs) as usize;
            let bt_b: Vec<u32> = (0..n_blocks as u32).collect();
            let bt_d = s.clone_htod(&bt_b)?;
            let q_b = s.alloc_zeros::<f32>((cl * nq * hd) as usize)?;
            let k_b = s.alloc_zeros::<u8>(n_blocks * bs as usize * nkv as usize * hd as usize)?;
            let v_b = s.alloc_zeros::<u8>(n_blocks * bs as usize * nkv as usize * hd as usize)?;
            let mut o_b = s.alloc_zeros::<f32>((cl * nq * hd) as usize)?;
            let flops = 4.0 * nq as f64 * cl as f64 * (sp as f64 + 0.5 * cl as f64) * hd as f64;
            let iters = 5usize;
            s.synchronize()?;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                k.paged_attn_prefill(&mut o_b, &q_b, &k_b, &v_b, &bt_d, sp, cl, bs, nq, nkv, hd, 1.0, 0, 0.0, 2)?;
            }
            s.synchronize()?;
            let dt_old = t0.elapsed().as_secs_f64() / iters as f64;
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                g.fa_prefill_hd512(&mut o_b, &q_b, &k_b, &v_b, &bt_d, sp, cl, bs, nq, nkv, 1.0, 2, Some(false))?;
            }
            s.synchronize()?;
            let dt_f32 = t1.elapsed().as_secs_f64() / iters as f64;
            let t2 = std::time::Instant::now();
            for _ in 0..iters {
                g.fa_prefill_hd512(&mut o_b, &q_b, &k_b, &v_b, &bt_d, sp, cl, bs, nq, nkv, 1.0, 2, Some(true))?;
            }
            s.synchronize()?;
            let dt_f16 = t2.elapsed().as_secs_f64() / iters as f64;
            eprintln!(
                "[bench] fa512 sp={sp} cl={cl} fp8: old={:.2}ms({:.0}T) | f32={:.2}ms({:.0}T,{:.2}x) | f16t={:.2}ms({:.0}T,{:.2}x)",
                dt_old * 1e3,
                flops / dt_old / 1e12,
                dt_f32 * 1e3,
                flops / dt_f32 / 1e12,
                dt_old / dt_f32,
                dt_f16 * 1e3,
                flops / dt_f16 / 1e12,
                dt_old / dt_f16,
            );
        }

        // 4. Micro-benchmark on exact Gemma-4-E4B FFN shapes (m=4096 and m=8192)
        for &(m, n_in_b, n_out_b, gated) in &[
            (4096u32, 2560u32, 20480u32, true),
            (8192u32, 2560u32, 20480u32, true),
            (4096u32, 10240u32, 2560u32, false),
            (8192u32, 10240u32, 2560u32, false),
        ] {
            let nblk_b = (n_in_b / 32) as usize;
            let m_al = ((m + 3) & !3) as usize;
            let w_b = s.alloc_zeros::<u8>(n_out_b as usize * nblk_b * 34 + 16)?;
            let w_rp_b = g.repack_q8_0(&w_b, n_in_b as usize, n_out_b as usize)?.unwrap();
            let act_b = s.alloc_zeros::<u8>(m as usize * nblk_b * 40)?;
            let a_qs_b = s.alloc_zeros::<u8>(m as usize * n_in_b as usize)?;
            let a_sc_b = s.alloc_zeros::<f32>((nblk_b / 2) * m_al * 2)?;
            let mut y_b = s.alloc_zeros::<f32>(if gated { 1 } else { (m * n_out_b) as usize })?;
            let inter_b = n_out_b / 2;
            let mut o_act_b = s.alloc_zeros::<u8>(if gated { m as usize * (inter_b as usize / 32) * 40 } else { 1 })?;
            let mut o_qs_b = s.alloc_zeros::<u8>(if gated { m as usize * inter_b as usize } else { 1 })?;
            let mut o_sc_b = s.alloc_zeros::<f32>(if gated { (inter_b as usize / 64) * m_al * 2 } else { 1 })?;
            let flops = 2.0 * m as f64 * n_in_b as f64 * n_out_b as f64;
            let iters = 10usize;
            s.synchronize()?;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                if gated {
                    g.ffn_gated(&mut o_act_b, &w_b, &act_b, m, n_in_b, inter_b)?;
                } else {
                    k.gemm_w8a8_tiled_act(&mut y_b, &w_b, &act_b, m, n_in_b, n_out_b, GgmlType::Q8_0, 0)?;
                }
            }
            s.synchronize()?;
            let dt_old = t0.elapsed().as_secs_f64() / iters as f64;
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                if gated {
                    g.mm_repacked_gated(&mut o_qs_b, &mut o_sc_b, &w_rp_b, &a_qs_b, &a_sc_b, m)?;
                } else {
                    g.mm_repacked(&mut y_b, &w_rp_b, &a_qs_b, &a_sc_b, m)?;
                }
            }
            s.synchronize()?;
            let dt_new = t1.elapsed().as_secs_f64() / iters as f64;
            let tag = if gated { "gated" } else { "plain" };
            eprintln!(
                "[bench] {tag:5} {m}x{n_in_b}x{n_out_b}: old={:.2}ms({:.0}T) | rp64={:.2}ms({:.0}T,{:.2}x)",
                dt_old * 1e3,
                flops / dt_old / 1e12,
                dt_new * 1e3,
                flops / dt_new / 1e12,
                dt_old / dt_new,
            );
        }
        Ok(())
    }

    #[test]
    fn fast_rope_tables_match_reference() {
        let head_dim = 512;
        let base = 1_000_000.0;
        let ff: Vec<f32> = (0..head_dim / 2).map(|k| 1.0 + (k as f32) * 0.01).collect();
        let inv = build_inv_freqs(head_dim, base, Some(&ff));
        let half = head_dim / 2;

        let pos0 = 1234;
        let n = 600; // crosses multiple 256-token resync boundaries
        let (ref_c, ref_s) = rope_neox_tables_range(pos0, n, head_dim, base, Some(&ff));
        let (mut c, mut s) = (vec![0.0f32; n * half], vec![0.0f32; n * half]);
        let (mut sc, mut ss) = (vec![0.0f64; half], vec![0.0f64; half]);
        let (mut cc, mut cs) = (vec![0.0f64; half], vec![0.0f64; half]);
        fill_rope_range(&inv, &mut sc, &mut ss, &mut cc, &mut cs, pos0, n, &mut c, &mut s);
        for i in 0..n * half {
            assert!((c[i] - ref_c[i]).abs() < 1e-6, "range cos mismatch at {i}: {} vs {}", c[i], ref_c[i]);
            assert!((s[i] - ref_s[i]).abs() < 1e-6, "range sin mismatch at {i}: {} vs {}", s[i], ref_s[i]);
        }

        let positions = [0u32, 1, 17, 4096, 32767, 0, 0];
        let n_actual = 5;
        let (ref_c2, ref_s2) = rope_neox_tables_at(&positions, head_dim, base, Some(&ff));
        let (mut c2, mut s2) = (vec![0.0f32; positions.len() * half], vec![0.0f32; positions.len() * half]);
        fill_rope_at(&inv, &positions, n_actual, &mut c2, &mut s2);
        for i in 0..positions.len() * half {
            assert!((c2[i] - ref_c2[i]).abs() < 1e-6, "at cos mismatch at {i}: {} vs {}", c2[i], ref_c2[i]);
            assert!((s2[i] - ref_s2[i]).abs() < 1e-6, "at sin mismatch at {i}: {} vs {}", s2[i], ref_s2[i]);
        }
    }

    /// Build a minimal synthetic Gemma 4 GGUF in memory to verify `GemmaConfig::from_gguf` for
    /// non-PLE dense (`12B`/`27B`/`31B`) and MoE (`26B-A4B`) metadata shapes.
    fn write_synthetic_gemma4_gguf(
        n_layers: u32,
        hidden: u32,
        n_ff: u32,
        n_ple: Option<u32>,
        n_experts: Option<(u32, u32, u32)>,
        shared_kv: u32,
    ) -> std::path::PathBuf {
        use std::io::Write;
        fn put_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn put_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
            put_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
            put_str(buf, v);
        }
        fn put_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
            put_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fn put_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
            put_str(buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fn put_kv_bool_arr(buf: &mut Vec<u8>, k: &str, vals: &[bool]) {
            put_str(buf, k);
            buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
            buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &b in vals {
                buf.push(u8::from(b));
            }
        }
        let mut kvs: Vec<u8> = Vec::new();
        let mut n_kv = 0u64;
        put_kv_str(&mut kvs, "general.architecture", "gemma4");
        n_kv += 1;
        put_kv_u32(&mut kvs, "gemma4.block_count", n_layers);
        n_kv += 1;
        put_kv_u32(&mut kvs, "gemma4.embedding_length", hidden);
        n_kv += 1;
        put_kv_u32(&mut kvs, "gemma4.attention.head_count", 16);
        n_kv += 1;
        put_kv_u32(&mut kvs, "gemma4.attention.head_count_kv", 4);
        n_kv += 1;
        put_kv_u32(&mut kvs, "gemma4.attention.key_length", 512);
        n_kv += 1;
        put_kv_u32(&mut kvs, "gemma4.attention.key_length_swa", 256);
        n_kv += 1;
        put_kv_u32(&mut kvs, "gemma4.vocab_size", 262144);
        n_kv += 1;
        put_kv_u32(&mut kvs, "gemma4.attention.sliding_window", 1024);
        n_kv += 1;
        put_kv_f32(&mut kvs, "gemma4.attention.layer_norm_rms_epsilon", 1e-6);
        n_kv += 1;
        put_kv_f32(&mut kvs, "gemma4.final_logit_softcapping", 30.0);
        n_kv += 1;
        if shared_kv > 0 {
            put_kv_u32(&mut kvs, "gemma4.attention.shared_kv_layers", shared_kv);
            n_kv += 1;
        }
        if let Some(np) = n_ple {
            put_kv_u32(&mut kvs, "gemma4.embedding_length_per_layer_input", np);
            n_kv += 1;
        }
        if let Some((ne, neu, nffe)) = n_experts {
            put_kv_u32(&mut kvs, "gemma4.expert_count", ne);
            put_kv_u32(&mut kvs, "gemma4.expert_used_count", neu);
            put_kv_u32(&mut kvs, "gemma4.expert_feed_forward_length", nffe);
            n_kv += 3;
        }
        let swa: Vec<bool> = (0..n_layers).map(|i| (i + 1) % 6 != 0).collect();
        put_kv_bool_arr(&mut kvs, "gemma4.attention.sliding_window_pattern", &swa);
        n_kv += 1;

        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&(n_layers as u64).to_le_bytes()); // n_tensors
        buf.extend_from_slice(&n_kv.to_le_bytes());
        buf.extend_from_slice(&kvs);
        for i in 0..n_layers {
            put_str(&mut buf, &format!("blk.{i}.ffn_up.weight"));
            buf.extend_from_slice(&2u32.to_le_bytes()); // 2-D
            buf.extend_from_slice(&(hidden as u64).to_le_bytes());
            buf.extend_from_slice(&(n_ff as u64).to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.resize(buf.len() + 64, 0);
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("tllm_gemma4_cfg_{}_{id}.gguf", std::process::id()));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        path
    }

    #[test]
    fn gemma4_non_ple_dense_and_moe_config_parsing() {
        // 1. Non-PLE dense (Gemma 4 31B shape: 60 layers, hidden=5376, no PLE key -> n_ple == 0!).
        let p_dense = write_synthetic_gemma4_gguf(60, 5376, 21504, None, None, 0);
        let g_dense = Gguf::open(&p_dense).unwrap();
        let cfg_dense = GemmaConfig::from_gguf(&g_dense).unwrap();
        let _ = std::fs::remove_file(&p_dense);
        assert_eq!(cfg_dense.n_layers, 60);
        assert_eq!(cfg_dense.hidden, 5376);
        assert_eq!(cfg_dense.n_ple, 0, "missing embedding_length_per_layer_input must default to 0");
        assert_eq!(cfg_dense.n_experts, 0);
        assert_eq!(cfg_dense.n_experts_used, 0);
        assert_eq!(cfg_dense.expert_intermediate, 0);
        assert_eq!(cfg_dense.own_kv_layers, 60);
        assert_eq!(cfg_dense.intermediate[0], 21504);

        // 2. Gemma 4 MoE (26B-A4B shape: 30 layers, hidden=2816, 128 experts, top_k=8, exp_ff=704, no PLE).
        let p_moe = write_synthetic_gemma4_gguf(30, 2816, 2112, None, Some((128, 8, 704)), 0);
        let g_moe = Gguf::open(&p_moe).unwrap();
        let cfg_moe = GemmaConfig::from_gguf(&g_moe).unwrap();
        let _ = std::fs::remove_file(&p_moe);
        assert_eq!(cfg_moe.n_layers, 30);
        assert_eq!(cfg_moe.hidden, 2816);
        assert_eq!(cfg_moe.n_ple, 0);
        assert_eq!(cfg_moe.n_experts, 128);
        assert_eq!(cfg_moe.n_experts_used, 8);
        assert_eq!(cfg_moe.expert_intermediate, 704);
        assert_eq!(cfg_moe.intermediate.len(), 30);
        assert_eq!(cfg_moe.intermediate[29], 2112);

        // 3. Explicit PLE model (E4B shape: 42 layers, n_ple=256, 18 shared KV layers).
        let p_ple = write_synthetic_gemma4_gguf(42, 2560, 10240, Some(256), None, 18);
        let g_ple = Gguf::open(&p_ple).unwrap();
        let cfg_ple = GemmaConfig::from_gguf(&g_ple).unwrap();
        let _ = std::fs::remove_file(&p_ple);
        assert_eq!(cfg_ple.n_ple, 256);
        assert_eq!(cfg_ple.own_kv_layers, 24);
        let (src_swa, src_glob) = cfg_ple.shared_kv_sources();
        assert!(cfg_ple.is_swa[src_swa]);
        assert!(!cfg_ple.is_swa[src_glob]);
    }

    #[test]
    fn gemma4_moe_parallel_dense_and_routed_math_parity() {
        // Golden parity check for Gemma 4 26B-A4B parallel dense + routed MoE math (`gemma4.cpp`):
        // Verifies that:
        //   (a) folding `1 / sqrt(hidden)` into `ffn_gate_inp.scale` matches unweighted `rms_norm * (1/sqrt(H)) * scale`,
        //   (b) folding per-expert `ffn_down_exps.scale[e]` into normalized softmax top-k weights matches
        //       scaling each expert's down projection output before weighted accumulation, and
        //   (c) `x_out = (x + rms_norm(rms_norm(dense, post_1) + rms_norm(moe, post_2), post_ffw)) * out_scale`.
        fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
            let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = 1.0 / (ss + eps).sqrt();
            (0..x.len()).map(|i| x[i] * inv * w.map_or(1.0, |ww| ww[i])).collect()
        }
        fn gelu_tanh(v: f32) -> f32 {
            let k = (2.0f32 / std::f32::consts::PI).sqrt();
            0.5 * v * (1.0 + (k * (v + 0.044715 * v * v * v)).tanh())
        }
        fn matvec(w: &[f32], x: &[f32], n_out: usize) -> Vec<f32> {
            let n_in = x.len();
            (0..n_out).map(|r| (0..n_in).map(|c| w[r * n_in + c] * x[c]).sum()).collect()
        }

        let mut rng = Lcg(0x6E44_A4B0);
        let (h, inter_d, n_exp, top_k, inter_e) = (16usize, 8usize, 6usize, 2usize, 6usize);
        let eps = 1e-6f32;
        let out_scale = 0.87f32;
        let x: Vec<f32> = (0..h).map(|_| rng.f()).collect();
        let ffn_norm: Vec<f32> = (0..h).map(|_| 0.5 + 0.5 * rng.f()).collect();
        let pre_norm_2: Vec<f32> = (0..h).map(|_| 0.5 + 0.5 * rng.f()).collect();
        let post_norm_1: Vec<f32> = (0..h).map(|_| 0.5 + 0.5 * rng.f()).collect();
        let post_norm_2: Vec<f32> = (0..h).map(|_| 0.5 + 0.5 * rng.f()).collect();
        let post_ffw_norm: Vec<f32> = (0..h).map(|_| 0.5 + 0.5 * rng.f()).collect();
        let gate_inp_s: Vec<f32> = (0..h).map(|_| 0.5 + 0.5 * rng.f()).collect();
        let gate_inp_w: Vec<f32> = (0..n_exp * h).map(|_| rng.f()).collect();
        let down_exps_s: Vec<f32> = (0..n_exp).map(|_| 0.25 + 1.5 * rng.f().abs()).collect();

        let w_dg: Vec<f32> = (0..inter_d * h).map(|_| rng.f()).collect();
        let w_du: Vec<f32> = (0..inter_d * h).map(|_| rng.f()).collect();
        let w_dd: Vec<f32> = (0..h * inter_d).map(|_| rng.f()).collect();
        let w_eg: Vec<Vec<f32>> = (0..n_exp).map(|_| (0..inter_e * h).map(|_| rng.f()).collect()).collect();
        let w_eu: Vec<Vec<f32>> = (0..n_exp).map(|_| (0..inter_e * h).map(|_| rng.f()).collect()).collect();
        let w_ed: Vec<Vec<f32>> = (0..n_exp).map(|_| (0..h * inter_e).map(|_| rng.f()).collect()).collect();

        // --- Reference (`gemma4.cpp` literal op-by-op) ---
        let h_d = rms_norm(&x, Some(&ffn_norm), eps);
        let dg = matvec(&w_dg, &h_d, inter_d);
        let du = matvec(&w_du, &h_d, inter_d);
        let d_act: Vec<f32> = dg.iter().zip(&du).map(|(&g, &u)| gelu_tanh(g) * u).collect();
        let cur_mlp_ref = rms_norm(&matvec(&w_dd, &d_act, h), Some(&post_norm_1), eps);

        let r_unw = rms_norm(&x, None, eps);
        let r_in_ref: Vec<f32> = r_unw.iter().zip(&gate_inp_s).map(|(&v, &s)| v / (h as f32).sqrt() * s).collect();
        let logits_ref = matvec(&gate_inp_w, &r_in_ref, n_exp);
        let mx = logits_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits_ref.iter().map(|&v| (v - mx).exp()).collect();
        let esum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&v| v / esum).collect();
        let mut order: Vec<usize> = (0..n_exp).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let top_ids = &order[..top_k];
        let wsum: f32 = top_ids.iter().map(|&e| probs[e]).sum();
        let top_w_ref: Vec<f32> = top_ids.iter().map(|&e| probs[e] / wsum).collect();

        let h_m = rms_norm(&x, Some(&pre_norm_2), eps);
        let mut moe_acc_ref = vec![0.0f32; h];
        for (slot, &e) in top_ids.iter().enumerate() {
            let eg = matvec(&w_eg[e], &h_m, inter_e);
            let eu = matvec(&w_eu[e], &h_m, inter_e);
            let ea: Vec<f32> = eg.iter().zip(&eu).map(|(&g, &u)| gelu_tanh(g) * u).collect();
            let ed = matvec(&w_ed[e], &ea, h);
            // Reference applies `ffn_down_exps.scale[e]` to `ed`, then multiplies by router weight.
            for j in 0..h {
                moe_acc_ref[j] += (ed[j] * down_exps_s[e]) * top_w_ref[slot];
            }
        }
        let cur_moe_ref = rms_norm(&moe_acc_ref, Some(&post_norm_2), eps);
        let comb_ref: Vec<f32> = cur_mlp_ref.iter().zip(&cur_moe_ref).map(|(&a, &b)| a + b).collect();
        let post_ref = rms_norm(&comb_ref, Some(&post_ffw_norm), eps);
        let out_ref: Vec<f32> = x.iter().zip(&post_ref).map(|(&a, &b)| (a + b) * out_scale).collect();

        // --- Implementation path (pre-folded router_scale_eff + folded top_weights * down_exps_s) ---
        let router_scale_eff: Vec<f32> = gate_inp_s.iter().map(|&s| s / (h as f32).sqrt()).collect();
        let r_in_imp = rms_norm(&x, Some(&router_scale_eff), eps);
        let logits_imp = matvec(&gate_inp_w, &r_in_imp, n_exp);
        let top_w_imp: Vec<f32> = top_ids.iter().zip(&top_w_ref).map(|(&e, &w)| w * down_exps_s[e]).collect();
        for (a, b) in logits_ref.iter().zip(&logits_imp) {
            assert!((a - b).abs() < 1e-6, "router logit mismatch: {a} vs {b}");
        }
        let mut moe_acc_imp = vec![0.0f32; h];
        for (slot, &e) in top_ids.iter().enumerate() {
            let eg = matvec(&w_eg[e], &h_m, inter_e);
            let eu = matvec(&w_eu[e], &h_m, inter_e);
            let ea: Vec<f32> = eg.iter().zip(&eu).map(|(&g, &u)| gelu_tanh(g) * u).collect();
            let ed = matvec(&w_ed[e], &ea, h);
            for j in 0..h {
                moe_acc_imp[j] += ed[j] * top_w_imp[slot];
            }
        }
        let cur_moe_imp = rms_norm(&moe_acc_imp, Some(&post_norm_2), eps);
        let comb_imp: Vec<f32> = cur_mlp_ref.iter().zip(&cur_moe_imp).map(|(&a, &b)| a + b).collect();
        let post_imp = rms_norm(&comb_imp, Some(&post_ffw_norm), eps);
        let out_imp: Vec<f32> = x.iter().zip(&post_imp).map(|(&a, &b)| (a + b) * out_scale).collect();
        for (i, (&a, &b)) in out_ref.iter().zip(&out_imp).enumerate() {
            assert!((a - b).abs() < 1e-5, "parallel dense+MoE output mismatch at {i}: {a} vs {b}");
        }
    }
}
