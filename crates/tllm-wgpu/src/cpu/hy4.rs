//! Tencent Hy4.1-Flash (`Arch::Hy4`, `hy_v4_flash` / `hy-v4-flash`) reference forward pass and GPU descriptor.
//!
//! Matches `crates/tllm-cuda/src/hy4.rs` (including all PR #32517 fixes):
//! - Excludes `nextn_predict_layers` from `block_count` (`42` trunk layers on `Hy4.1-Flash`).
//! - Identity Hyper-Connections (iHC): `fn_out = 2*hc = 8`, `base[8] | scale[2]`, `H_res = I_4`,
//!   `post = mag * sigmoid(...) + hc_eps`, and read-only head (`fn_out = 4`, `base[4] | scale[1]`)
//!   or `hc_head_read.weight` or `LastLayerMix`. Also supports `Sinkhorn24` HC mixers when present.
//! - Engram: `HY_V4_FLASH_ENGRAM_EPS = 1.1920929e-7`; supports both embedded
//!   `per_layer_token_embd.weight` and external `ple.file` GGUF mmap; single host-side gather per
//!   token batch (`gather_engram_host_rows`) with `valid[row]` mask, `kv_b`, `gate`, `hc_scale`,
//!   `lookup_norm`, `pre_gamma`.
//! - Attention: per-layer `head_count` (e.g. 32 global / 64 SWA), `sliding_window` (512 on SWA,
//!   0 on global), `attn_sinks.weight`, `attn_kv` / `attn_kv_a_mqa`, optional `attn_k_b` / `attn_v_b`
//!   / per-element `attn_gate`, grouped low-rank `attn_output_a + attn_output_b` or direct
//!   `attn_output`, and interleaved-pair RoPE `(2i, 2i+1)` (dot-product identical to
//!   `interleaved_to_neox` + NeoX half-split `(i, i + half)`).
//! - LatentMoE: optional `ffn_routed_down` -> RMS norm (`ffn_routed_norm`) -> routed experts
//!   (routed-only `swiglu_clamp_exp`!) -> weighted combine -> optional `ffn_routed_up` -> optional
//!   unclamped shared expert; `expert_gating_func` `4` (sqrt-softplus) or `2` (sigmoid).
//! - Optional sandwich norms: `post_attention_norm.weight` and `post_ffw_norm.weight`.

use std::collections::HashMap;
use std::sync::Arc;

use super::glm5::{hc_split_sinkhorn, route_experts_glm5};
use super::*;
use tllm_gguf::Value;

/// Reference Hy4.1 Engram RMS-norm epsilon (`FLT_EPSILON`, not `attention.layer_norm_rms_epsilon`).
pub(crate) const HY_V4_FLASH_ENGRAM_EPS: f32 = 1.1920929e-7;

const DEAD: i64 = -1;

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

/// Engram (n-gram hash table) metadata parsed from `ple.*` / `engram.*` GGUF keys.
#[derive(Debug, Clone)]
pub(crate) struct Hy4EngramCfg {
    pub layers: Vec<usize>,
    pub ngram: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub mult: Vec<u64>,
    pub offsets: Vec<u64>,
    pub primes: Vec<u64>,
    pub pad_id: usize,
    pub token_map: Vec<i64>,
    pub file: Option<String>,
}

impl Hy4EngramCfg {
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

    /// Table rows `[n_cols]` of token at position `p` of history `h` for Engram module `e`.
    /// Matches llama.cpp PR #32517 `engram_hash` (`crates/tllm-cuda/src/hy4.rs:85`):
    /// each history slot falls back to `pad` independently.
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

/// Gather and dequantize `row_ids` rows from mmap `raw` (mirrors `crates/tllm-cuda/src/hy4.rs:2124`).
pub(crate) fn gather_engram_host_rows(
    ty: GgmlType,
    raw: &[u8],
    row_ids: &[u32],
    cols: usize,
    row_bytes: usize,
    out: &mut [f32],
) -> Result<()> {
    anyhow::ensure!(out.len() == row_ids.len() * cols, "hy_v4_flash: Engram host buffer size mismatch");
    let total_rows = raw.len() / row_bytes.max(1);
    for (i, &r) in row_ids.iter().enumerate() {
        let r = r as usize;
        if r < total_rows {
            let src = raw
                .get(r * row_bytes..(r + 1) * row_bytes)
                .with_context(|| format!("hy_v4_flash: Engram row {r} out of range"))?;
            dequant_gguf_row(ty, src, &mut out[i * cols..(i + 1) * cols])?;
        } else {
            out[i * cols..(i + 1) * cols].fill(0.0);
        }
    }
    Ok(())
}

/// YaRN-corrected RoPE pair frequencies (`ggml_rope_ext`, NORM layout, `mscale == 1`).
/// Matches `crates/tllm-cuda/src/hy4.rs:571`.
pub(crate) fn hy4_rope_freqs(n_dims: usize, base: f64, yarn: Option<(f64, f64, f64, f64)>) -> Vec<f64> {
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

/// Apply consecutive-pair (interleaved) RoPE `(2i, 2i+1)` using precomputed `freqs`.
fn rope_norm_with_freqs(v: &mut [f32], pos: usize, freqs: &[f64]) {
    for (i, &f) in freqs.iter().enumerate() {
        let ang = pos as f64 * f;
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        let (x0, x1) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
    }
}

/// Reorder trailing `rot` elements from interleaved pairs `(2i, 2i+1)` to NeoX halves `(i, i + half)`.
#[cfg(test)]
fn interleaved_to_neox(v: &mut [f32]) {
    let half = v.len() / 2;
    let mut tmp = vec![0.0f32; v.len()];
    for i in 0..half {
        tmp[i] = v[2 * i];
        tmp[i + half] = v[2 * i + 1];
    }
    v.copy_from_slice(&tmp);
}

/// Evaluate `Hy4.1` identity-mix HC (`fn_out = 2*hc = 8`, `base[8]`, `scale[2]`) into `[rows, 24]`.
/// Matches `hy4_hc_id_f32` (`crates/tllm-cuda/src/hy4.rs:634,676`), including `post + hc_eps`.
pub(crate) fn hc_eval_identity(raw: &[f32], hcw: &[f32], rows: usize, hc_eps: f32, hc_magnitude: f32, out: &mut [f32]) {
    let base = &hcw[..8];
    let scale = &hcw[8..10];
    out.fill(0.0);
    for r in 0..rows {
        let rb = &raw[r * 8..(r + 1) * 8];
        let ob = &mut out[r * 24..(r + 1) * 24];
        for i in 0..4 {
            ob[i] = sigmoid_f32((rb[i] * scale[0] + base[i]).clamp(-88.0, 88.0)) + hc_eps;
            ob[4 + i] = hc_magnitude * sigmoid_f32((rb[4 + i] * scale[1] + base[4 + i]).clamp(-88.0, 88.0)) + hc_eps;
            ob[8 + i + 4 * i] = 1.0;
        }
    }
}

/// Evaluate `Hy4.1` output read-only HC (`fn_out = hc = 4`, `base[4]`, `scale[1]`) into `[rows, 24]`.
/// Matches `hy4_hc_read_f32` (`crates/tllm-cuda/src/hy4.rs:658,777`).
pub(crate) fn hc_eval_read(raw: &[f32], hcw: &[f32], rows: usize, hc_eps: f32, out: &mut [f32]) {
    let base = &hcw[..4];
    let scale = hcw[4];
    out.fill(0.0);
    for r in 0..rows {
        let rb = &raw[r * 4..(r + 1) * 4];
        let ob = &mut out[r * 24..(r + 1) * 24];
        for i in 0..4 {
            ob[i] = sigmoid_f32((rb[i] * scale + base[i]).clamp(-88.0, 88.0)) + hc_eps;
        }
    }
}

#[inline]
fn swiglu_clamped_vec(gate: &[f32], up: &[f32], clamp: f32) -> Vec<f32> {
    if clamp > 0.0 {
        gate.iter().zip(up).map(|(&g, &u)| silu(g.min(clamp)) * u.clamp(-clamp, clamp)).collect()
    } else {
        gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Hy4HcKind {
    Sinkhorn24,
    IdentityPrePost,
    ReadOnly,
}

struct HcW {
    fn_w: HostWeight,
    kind: Hy4HcKind,
    hcw: Vec<f32>,
}

enum HcHeadW {
    Mixer(HcW),
    ReadMix(Vec<f32>),
    LastLayerMix,
}

/// 3D grouped output projection `attn_output_a.weight` `[in_g, o_lora, o_groups]`.
struct GroupedOutA {
    name: String,
    ty: GgmlType,
    in_g: usize,
    o_lora: usize,
    groups: usize,
    row_bytes: usize,
    ram: Option<Vec<u8>>,
}

impl GroupedOutA {
    fn load(g: &Gguf, name: &str, plan: &TieredPlan) -> Result<Self> {
        let t = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
        let in_g = *t.dims.first().context("0-d attn_output_a")? as usize;
        let o_lora = t.dims.get(1).copied().unwrap_or(1) as usize;
        let groups = t.dims.iter().skip(2).map(|&d| d as usize).product::<usize>().max(1);
        let row_bytes = t.ty.bytes_for(in_g as u64);
        let ram = match plan.tier_of(name) {
            Tier::HostRam => Some(g.tensor_bytes(t)?.to_vec()),
            Tier::GpuVram | Tier::MmapStream => None,
        };
        Ok(Self { name: name.to_string(), ty: t.ty, in_g, o_lora, groups, row_bytes, ram })
    }

    fn bytes<'a>(&'a self, g: &'a Gguf) -> Result<&'a [u8]> {
        if let Some(buf) = &self.ram {
            Ok(buf.as_slice())
        } else {
            let t = g.tensor(&self.name)?;
            Ok(g.tensor_bytes(t)?)
        }
    }

    fn matmul_group(&self, g: &Gguf, gi: usize, x: &[f32], n_rows: usize, n_threads: usize) -> Result<Vec<f32>> {
        let data = self.bytes(g)?;
        let per = self.o_lora * self.row_bytes;
        let slice =
            data.get(gi * per..(gi + 1) * per).with_context(|| format!("{} group {gi} out of bounds", self.name))?;
        matmul_cpu_mt(self.ty, slice, self.in_g, self.o_lora, self.row_bytes, x, n_rows, n_threads)
    }
}

enum AttnOutW {
    Grouped { a: GroupedOutA, b: HostWeight },
    Direct(HostWeight),
}

struct MlaAbsorbW {
    /// `[nh][kv_lora][qk_nope]`.
    k_b: Vec<f32>,
    /// `[nh][v_dim][kv_lora]`.
    v_b: Vec<f32>,
    kv_norm: Vec<f32>,
}

struct EngramLayerW {
    kv: HostWeight,
    kv_b: Option<Vec<f32>>,
    gate: Vec<f32>,
    hc_scale: Option<Vec<f32>>,
    lookup_norm: Option<Vec<f32>>,
    pre_gamma: Option<Vec<f32>>,
}

impl EngramLayerW {
    fn is_hy4_layout(&self, hc: usize, hidden: usize, n_cols: usize, head_dim: usize) -> bool {
        self.kv.n_in == n_cols * head_dim
            && self.kv.n_out == (hc + 1) * hidden
            && self.kv_b.as_ref().is_some_and(|b| b.len() == (hc + 1) * hidden)
            && self.gate.len() == hc * hidden
            && self.hc_scale.as_ref().is_some_and(|s| s.len() == hc * hidden)
            && self.lookup_norm.as_ref().is_some_and(|l| l.len() == n_cols * head_dim)
            && self.pre_gamma.as_ref().is_some_and(|g| g.len() == hidden)
    }

    fn is_dsv4_layout(&self, hc: usize, hidden: usize) -> bool {
        self.kv_b.is_none()
            && self.kv.n_out == (hc + 1) * hidden
            && self.gate.len() == hc * hidden
            && self.hc_scale.is_none()
            && self.lookup_norm.is_none()
            && self.pre_gamma.is_none()
    }
}

pub(crate) type EngramRowsAndValid = (Vec<Vec<Vec<usize>>>, Vec<u32>);
pub(crate) type Hy4PreparedBatch = (Vec<f32>, Vec<Vec<f32>>, Vec<u32>);

#[allow(clippy::large_enum_variant)]
enum Hy4Ffn {
    Dense {
        gate: HostWeight,
        up: HostWeight,
        down: HostWeight,
    },
    Moe {
        router: HostWeight,
        bias: Vec<f32>,
        has_bias: bool,
        routed_down: Option<HostWeight>,
        routed_norm: Option<Vec<f32>>,
        routed_up: Option<HostWeight>,
        gate_exps: HostExpertBank,
        up_exps: HostExpertBank,
        down_exps: HostExpertBank,
        shared: Option<(HostWeight, HostWeight, HostWeight)>,
        exp_in: usize,
        exp_out: usize,
        n_ff: usize,
        n_ff_shared: usize,
    },
}

struct Hy4Layer {
    attn_norm: Vec<f32>,
    post_attn_norm: Option<Vec<f32>>,
    hc_attn: HcW,
    hc_ffn: HcW,
    n_head: usize,
    window: usize,
    sinks: Vec<f32>,
    wq_a: HostWeight,
    q_a_norm: Vec<f32>,
    wq_b: HostWeight,
    wkv: HostWeight,
    kv_norm: Vec<f32>,
    attn_gate: Option<HostWeight>,
    mla: Option<MlaAbsorbW>,
    attn_out: AttnOutW,
    engram: Option<EngramLayerW>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Option<Vec<f32>>,
    ffn: Hy4Ffn,
    clamp_exp: f32,
}

pub(crate) struct Hy4Model {
    layers: Vec<Hy4Layer>,
    hc_head: HcHeadW,
    pub(crate) hc: usize,
    pub(crate) sinkhorn: usize,
    pub(crate) hc_eps: f32,
    pub(crate) hc_magnitude: f32,
    pub(crate) max_n_head: usize,
    pub(crate) kv_lora: usize,
    pub(crate) qk_nope: usize,
    pub(crate) qk_rope: usize,
    pub(crate) v_dim: usize,
    pub(crate) swa_pattern: Vec<bool>,
    pub(crate) ratios: Vec<usize>,
    pub(crate) rope_base: f64,
    pub(crate) swa_base: f64,
    pub(crate) yarn_factor: f64,
    pub(crate) orig_ctx: f64,
    pub(crate) beta_fast: f64,
    pub(crate) beta_slow: f64,
    pub(crate) n_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) n_groups: usize,
    pub(crate) groups_used: usize,
    pub(crate) gating_func: u64,
    pub(crate) norm_weights: bool,
    pub(crate) weights_scale: f32,
    pub(crate) engram: Option<Hy4EngramCfg>,
    engram_gguf: Option<Arc<Gguf>>,
    pub(crate) hist: HashMap<SeqId, Vec<u32>>,
    pub(crate) kv_dims: Vec<usize>,
}

impl Hy4Model {
    pub(crate) fn load(
        gguf: &Arc<Gguf>,
        cfg: &DesktopModelConfig,
        plan: &TieredPlan,
        next_bank_id: &mut usize,
        defer_ram: bool,
    ) -> Result<Self> {
        let g = gguf.as_ref();
        let gu = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let gf = |k: &str| g.arch_key(k).and_then(Value::as_f64);

        let block_count = gu("block_count").context("hy_v4_flash: missing block_count")? as usize;
        let n_nextn = gu("nextn_predict_layers").unwrap_or(0) as usize;
        anyhow::ensure!(
            block_count > n_nextn,
            "hy_v4_flash: block_count ({block_count}) must exceed nextn_predict_layers ({n_nextn})"
        );
        let n_layers = cfg.n_layers;
        let n = cfg.hidden;

        let n_heads = per_layer_u64(g, "attention.head_count", n_layers);
        anyhow::ensure!(
            n_heads.len() == n_layers && n_heads.iter().all(|&h| h > 0),
            "hy_v4_flash: attention.head_count must supply positive counts for all {n_layers} layers"
        );
        let max_n_head = n_heads.iter().copied().max().unwrap_or(1);
        let kv_lora = gu("attention.kv_lora_rank").unwrap_or(512) as usize;
        let qk_rope = gu("rope.dimension_count").unwrap_or(64) as usize;
        let key_dim_mla = gu("attention.key_length_mla").unwrap_or((128 + qk_rope) as u64) as usize;
        let qk_nope = key_dim_mla.saturating_sub(qk_rope);
        let v_dim = gu("attention.value_length_mla").or_else(|| gu("attention.value_length")).unwrap_or(128) as usize;

        let hc = gu("hyper_connection.count").unwrap_or(4) as usize;
        anyhow::ensure!(hc == 4, "hy_v4_flash: only 4 hyper-connection streams are supported (got {hc})");
        let sinkhorn = gu("hyper_connection.sinkhorn_iterations").unwrap_or(20) as usize;
        let hc_eps = gf("hyper_connection.epsilon").unwrap_or(1e-6) as f32;
        let hc_magnitude = gf("hyper_connection.magnitude").unwrap_or(2.0) as f32;

        let window = gu("attention.sliding_window").unwrap_or(512) as usize;
        let swa_meta = arr_bool(g, "attention.sliding_window_pattern");
        let idx_types = arr_bool(g, "attention.indexer.types");
        let idx_kpool = gu("attention.indexer.kpool").unwrap_or(0) as usize;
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
            let def = ratios.iter().copied().find(|&r| r > 0).unwrap_or_else(|| idx_kpool.max(1));
            ratios = (0..n_layers).map(|i| if swa_pattern[i] { 0 } else { def }).collect();
        } else {
            let fb = idx_kpool.max(1);
            for i in 0..n_layers {
                if swa_pattern[i] {
                    ratios[i] = 0;
                } else if ratios[i] == 0 {
                    ratios[i] = fb;
                }
            }
        }

        let leading_dense = gu("leading_dense_block_count").unwrap_or(0) as usize;
        let n_ff_dense = per_layer_u64(g, "feed_forward_length", n_layers);
        let expert_ff = per_layer_u64(g, "expert_feed_forward_length", n_layers);
        let n_experts = cfg.n_experts;
        let top_k = cfg.n_experts_used;
        let n_groups = gu("expert_group_count").unwrap_or(1).max(1) as usize;
        let groups_used = gu("expert_group_used_count").unwrap_or(1).max(1) as usize;
        let gating_func = gu("expert_gating_func").unwrap_or(4);
        anyhow::ensure!(
            gating_func == 4 || gating_func == 2,
            "hy_v4_flash: unsupported expert_gating_func={gating_func} (expected 4=sqrt-softplus or 2=sigmoid)"
        );
        let norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true);
        let weights_scale = gf("expert_weights_scale").unwrap_or(0.0) as f32;

        let is_dense: Vec<bool> = (0..n_layers)
            .map(|i| {
                if i < leading_dense {
                    true
                } else if expert_ff.get(i).copied().unwrap_or(0) > 0 && n_experts > 0 {
                    false
                } else {
                    n_ff_dense.get(i).copied().unwrap_or(0) > 0 || n_experts == 0
                }
            })
            .collect();

        let swiglu_clamp_per_layer = per_layer_f32(g, "swiglu_clamp", n_layers)
            .or_else(|| per_layer_f32(g, "swiglu_clamp_exp", n_layers))
            .or_else(|| per_layer_f32(g, "ffn_clamp_threshold", n_layers))
            .unwrap_or_else(|| vec![0.0; n_layers]);

        // Engram config + optional external `ple.file` GGUF mmap (mirrors `hy4.rs:2498`).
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
            let e = Hy4EngramCfg {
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
            anyhow::ensure!(
                ngram >= 2
                    && e.mult.len() == ne * ngram
                    && e.primes.len() == ne * e.n_cols()
                    && e.offsets.len() == ne * e.n_cols()
                    && e.primes.iter().all(|&p| p >= 2)
                    && e.pad_id < e.token_map.len(),
                "hy_v4_flash: engram metadata is inconsistent"
            );
            Some(e)
        };
        let engram_gguf: Option<Arc<Gguf>> = if let Some(ref ec) = engram {
            if g.has_tensor("per_layer_token_embd.weight") {
                Some(Arc::clone(gguf))
            } else if let Some(ref fname) = ec.file {
                let dir = gguf
                    .shard_paths()
                    .first()
                    .and_then(|p| p.parent())
                    .context("hy_v4_flash: cannot resolve directory for ple.file")?;
                let extra = dir.join(fname);
                let eg = Arc::new(
                    Gguf::open(&extra).with_context(|| format!("hy_v4_flash: opening ple.file {}", extra.display()))?,
                );
                anyhow::ensure!(
                    eg.has_tensor("per_layer_token_embd.weight"),
                    "hy_v4_flash: ple.file {} is missing `per_layer_token_embd.weight`",
                    extra.display()
                );
                Some(eg)
            } else {
                anyhow::bail!(
                    "hy_v4_flash: Engram table `per_layer_token_embd.weight` is missing and `ple.file` is not set"
                );
            }
        } else {
            None
        };

        let load_hc = |prefix: &str, allow_read_only: bool| -> Result<HcW> {
            let fn_w = HostWeight::load(g, &format!("{prefix}_fn.weight"), plan)?;
            anyhow::ensure!(fn_w.n_in == hc * n, "hy_v4_flash: bad {prefix}_fn n_in ({} != {})", fn_w.n_in, hc * n);
            let base = load_f32_vec(g, &format!("{prefix}_base.weight"))?;
            let scale = load_f32_vec(g, &format!("{prefix}_scale.weight"))?;
            let (kind, expected_out, expected_b, expected_s) = match (fn_w.n_out, base.len(), scale.len()) {
                (24, 24, 3) => (Hy4HcKind::Sinkhorn24, 24, 24, 3),
                (8, 8, 2) => (Hy4HcKind::IdentityPrePost, 8, 8, 2),
                (4, 4, 1) if allow_read_only => (Hy4HcKind::ReadOnly, 4, 4, 1),
                _ => anyhow::bail!(
                    "hy_v4_flash: unsupported {prefix} HC shapes: fn=({}, {}), base={}, scale={}",
                    fn_w.n_in,
                    fn_w.n_out,
                    base.len(),
                    scale.len()
                ),
            };
            let _ = (expected_out, expected_b, expected_s);
            let hcw: Vec<f32> = base.into_iter().chain(scale).collect();
            Ok(HcW { fn_w, kind, hcw })
        };

        let hc_head = if g.has_tensor("output_hc_fn.weight") {
            HcHeadW::Mixer(load_hc("output_hc", true)?)
        } else if g.has_tensor("hc_head_fn.weight") {
            HcHeadW::Mixer(load_hc("hc_head", true)?)
        } else if g.has_tensor("hc_head_read.weight") {
            let wv = load_f32_vec(g, "hc_head_read.weight")?;
            anyhow::ensure!(wv.len() == hc, "hy_v4_flash: bad hc_head_read shape ({} != {hc})", wv.len());
            let mut mix = vec![0.0f32; 24];
            mix[..hc].copy_from_slice(&wv);
            HcHeadW::ReadMix(mix)
        } else {
            HcHeadW::LastLayerMix
        };

        let mut layers = Vec::with_capacity(n_layers);
        let mut kv_dims = Vec::with_capacity(n_layers);

        for il in 0..n_layers {
            let p = format!("blk.{il}");
            let nh_l = n_heads[il];
            let sinks = if g.has_tensor(&format!("{p}.attn_sinks.weight")) {
                let sv = load_f32_vec(g, &format!("{p}.attn_sinks.weight"))?;
                anyhow::ensure!(sv.len() == nh_l, "hy_v4_flash: {p}.attn_sinks len {} != {nh_l}", sv.len());
                sv
            } else {
                vec![f32::NEG_INFINITY; nh_l]
            };
            let wkv_name = if g.has_tensor(&format!("{p}.attn_kv.weight")) {
                format!("{p}.attn_kv.weight")
            } else {
                format!("{p}.attn_kv_a_mqa.weight")
            };
            let wq_a = HostWeight::load(g, &format!("{p}.attn_q_a.weight"), plan)?;
            let q_a_norm = load_f32_vec(g, &format!("{p}.attn_q_a_norm.weight"))?;
            let wq_b = HostWeight::load(g, &format!("{p}.attn_q_b.weight"), plan)?;
            let wkv = HostWeight::load(g, &wkv_name, plan)?;
            let attn_gate = if g.has_tensor(&format!("{p}.attn_gate.weight")) {
                Some(HostWeight::load(g, &format!("{p}.attn_gate.weight"), plan)?)
            } else {
                None
            };
            let kb_name = format!("{p}.attn_k_b.weight");
            let vb_name = format!("{p}.attn_v_b.weight");
            let kv_norm_name = format!("{p}.attn_kv_a_norm.weight");
            let kv_norm = load_f32_vec(g, &kv_norm_name)?;
            let mla = if g.has_tensor(&kb_name) && g.has_tensor(&vb_name) {
                let k_b = load_f32_vec(g, &kb_name)?;
                let v_b = load_f32_vec(g, &vb_name)?;
                anyhow::ensure!(
                    kv_norm.len() == kv_lora
                        && k_b.len() == nh_l * kv_lora * qk_nope
                        && v_b.len() == nh_l * kv_lora * v_dim,
                    "hy_v4_flash: layer {il} bad MLA k_b/v_b/kv_norm shapes"
                );
                Some(MlaAbsorbW { k_b, v_b, kv_norm: kv_norm.clone() })
            } else {
                None
            };
            let attn_out = if g.has_tensor(&format!("{p}.attn_output_a.weight")) {
                let a = GroupedOutA::load(g, &format!("{p}.attn_output_a.weight"), plan)?;
                let b = HostWeight::load(g, &format!("{p}.attn_output_b.weight"), plan)?;
                anyhow::ensure!(
                    nh_l.is_multiple_of(a.groups) && b.n_in == a.groups * a.o_lora && b.n_out == n,
                    "hy_v4_flash: layer {il} bad grouped attn_output_a/b shapes"
                );
                AttnOutW::Grouped { a, b }
            } else {
                AttnOutW::Direct(HostWeight::load(g, &format!("{p}.attn_output.weight"), plan)?)
            };

            let engram_w = if engram.as_ref().is_some_and(|e| e.index_of(il).is_some()) {
                let gate = load_f32_vec(g, &format!("{p}.engram_gate.weight"))?;
                let kv_b = load_opt_f32_vec(g, &format!("{p}.engram_kv_b.weight"))?;
                let hc_scale = load_opt_f32_vec(g, &format!("{p}.engram_hc_scale.weight"))?;
                let lookup_norm = load_opt_f32_vec(g, &format!("{p}.engram_lookup_norm.weight"))?;
                let pre_gamma = load_opt_f32_vec(g, &format!("{p}.engram_pre_gamma.weight"))?;
                let kv = HostWeight::load(g, &format!("{p}.engram_kv.weight"), plan)?;
                Some(EngramLayerW { kv, kv_b, gate, hc_scale, lookup_norm, pre_gamma })
            } else {
                None
            };

            let post_attn_norm = load_opt_f32_vec(g, &format!("{p}.post_attention_norm.weight"))?;
            let post_ffn_norm = load_opt_f32_vec(g, &format!("{p}.post_ffw_norm.weight"))?;

            let ffn = if is_dense[il] {
                Hy4Ffn::Dense {
                    gate: HostWeight::load(g, &format!("{p}.ffn_gate.weight"), plan)?,
                    up: HostWeight::load(g, &format!("{p}.ffn_up.weight"), plan)?,
                    down: HostWeight::load(g, &format!("{p}.ffn_down.weight"), plan)?,
                }
            } else {
                let router = HostWeight::load(g, &format!("{p}.ffn_gate_inp.weight"), plan)?;
                let bias_name = format!("{p}.exp_probs_b.bias");
                let (bias, has_bias) = if g.has_tensor(&bias_name) {
                    (load_f32_vec(g, &bias_name)?, true)
                } else {
                    (vec![0.0; n_experts], false)
                };
                let routed_down = g
                    .has_tensor(&format!("{p}.ffn_routed_down.weight"))
                    .then(|| HostWeight::load(g, &format!("{p}.ffn_routed_down.weight"), plan))
                    .transpose()?;
                let routed_norm = load_opt_f32_vec(g, &format!("{p}.ffn_routed_norm.weight"))?;
                let routed_up = g
                    .has_tensor(&format!("{p}.ffn_routed_up.weight"))
                    .then(|| HostWeight::load(g, &format!("{p}.ffn_routed_up.weight"), plan))
                    .transpose()?;
                let mut bank = |name: &str| -> Result<HostExpertBank> {
                    let bid = *next_bank_id;
                    *next_bank_id += 1;
                    HostExpertBank::load_opt(
                        g,
                        name,
                        bid,
                        plan.vram_experts_for(name, il),
                        plan.ram_experts_for(name, il),
                        defer_ram,
                    )
                };
                let gate_exps = bank(&format!("{p}.ffn_gate_exps.weight"))?;
                let up_exps = bank(&format!("{p}.ffn_up_exps.weight"))?;
                let down_exps = bank(&format!("{p}.ffn_down_exps.weight"))?;
                let exp_in = gate_exps.n_in;
                let n_ff = down_exps.n_in;
                let exp_out = down_exps.n_out;
                if let Some(rd) = &routed_down {
                    anyhow::ensure!(
                        rd.n_in == n && rd.n_out == exp_in,
                        "hy_v4_flash: {p}.ffn_routed_down [{}, {}] != [{n}, {exp_in}]",
                        rd.n_in,
                        rd.n_out
                    );
                } else {
                    anyhow::ensure!(exp_in == n, "hy_v4_flash: {p}.ffn_gate_exps n_in={exp_in} != {n}");
                }
                if let Some(ru) = &routed_up {
                    anyhow::ensure!(
                        ru.n_in == exp_out && ru.n_out == n,
                        "hy_v4_flash: {p}.ffn_routed_up [{}, {}] != [{exp_out}, {n}]",
                        ru.n_in,
                        ru.n_out
                    );
                } else {
                    anyhow::ensure!(exp_out == n, "hy_v4_flash: {p}.ffn_down_exps n_out={exp_out} != {n}");
                }
                let sh_g_name = format!("{p}.ffn_gate_shexp.weight");
                let (shared, n_ff_shared) = if g.has_tensor(&sh_g_name) {
                    let sg = HostWeight::load(g, &sh_g_name, plan)?;
                    let ns = sg.n_out;
                    (
                        Some((
                            sg,
                            HostWeight::load(g, &format!("{p}.ffn_up_shexp.weight"), plan)?,
                            HostWeight::load(g, &format!("{p}.ffn_down_shexp.weight"), plan)?,
                        )),
                        ns,
                    )
                } else {
                    (None, 0)
                };
                Hy4Ffn::Moe {
                    router,
                    bias,
                    has_bias,
                    routed_down,
                    routed_norm,
                    routed_up,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                    exp_in,
                    exp_out,
                    n_ff,
                    n_ff_shared,
                }
            };

            kv_dims.push(if mla.is_some() { kv_lora + qk_rope } else { wkv.n_out });
            layers.push(Hy4Layer {
                attn_norm: load_f32_vec(g, &format!("{p}.attn_norm.weight"))?,
                post_attn_norm,
                hc_attn: load_hc(&format!("{p}.hc_attn"), false)?,
                hc_ffn: load_hc(&format!("{p}.hc_ffn"), false)?,
                n_head: nh_l,
                window: if swa_pattern[il] { window } else { 0 },
                sinks,
                wq_a,
                q_a_norm,
                wq_b,
                wkv,
                kv_norm,
                attn_gate,
                mla,
                attn_out,
                engram: engram_w,
                ffn_norm: load_f32_vec(g, &format!("{p}.ffn_norm.weight"))?,
                post_ffn_norm,
                ffn,
                clamp_exp: swiglu_clamp_per_layer.get(il).copied().unwrap_or(0.0),
            });
        }

        let rope_base = gf("rope.freq_base").unwrap_or(10_000.0);
        let swa_base = gf("rope.freq_base_swa").unwrap_or(rope_base);
        Ok(Self {
            layers,
            hc_head,
            hc,
            sinkhorn,
            hc_eps,
            hc_magnitude,
            max_n_head,
            kv_lora,
            qk_nope,
            qk_rope,
            v_dim,
            swa_pattern,
            ratios,
            rope_base,
            swa_base,
            yarn_factor: gf("rope.scaling.factor").unwrap_or(1.0),
            orig_ctx: gf("rope.scaling.original_context_length").unwrap_or(4096.0),
            beta_fast: gf("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            beta_slow: gf("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            n_experts,
            top_k,
            n_groups,
            groups_used,
            gating_func,
            norm_weights,
            weights_scale,
            engram,
            engram_gguf,
            hist: HashMap::new(),
            kv_dims,
        })
    }

    fn freqs_for_layer(&self, il: usize) -> Vec<f64> {
        if self.ratios[il] != 0 && self.yarn_factor != 1.0 {
            hy4_rope_freqs(
                self.qk_rope,
                self.rope_base,
                Some((self.yarn_factor, self.orig_ctx, self.beta_fast, self.beta_slow)),
            )
        } else if self.swa_pattern[il] {
            hy4_rope_freqs(self.qk_rope, self.swa_base, None)
        } else {
            hy4_rope_freqs(self.qk_rope, self.rope_base, None)
        }
    }

    fn gather_engram(&self, rows: &[Vec<usize>]) -> Result<Vec<f32>> {
        let ec = self.engram.as_ref().context("hy_v4_flash: no Engram cfg")?;
        let eg = self.engram_gguf.as_ref().context("hy_v4_flash: no Engram GGUF")?;
        let t = eg.tensor("per_layer_token_embd.weight")?;
        let raw = eg.tensor_bytes(t)?;
        let row_bytes = t.ty.bytes_for(ec.head_dim as u64);
        let flat_ids: Vec<u32> = rows.iter().flat_map(|rs| rs.iter().map(|&r| r as u32)).collect();
        let mut out = vec![0.0f32; flat_ids.len() * ec.head_dim];
        gather_engram_host_rows(t.ty, raw, &flat_ids, ec.head_dim, row_bytes, &mut out)?;
        Ok(out)
    }

    pub(crate) fn engram_rows_and_valid(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        start: usize,
    ) -> Option<EngramRowsAndValid> {
        let ec = self.engram.clone()?;
        let h = self.hist.entry(seq).or_default();
        h.truncate(start);
        h.resize(start, 0);
        h.extend_from_slice(tokens);
        let rows =
            (0..ec.layers.len()).map(|e| (0..tokens.len()).map(|ti| ec.rows(e, h, start + ti)).collect()).collect();
        let valid: Vec<u32> = tokens.iter().map(|&tok| u32::from(ec.is_valid(tok))).collect();
        Some((rows, valid))
    }

    pub(crate) fn truncate_hist(&mut self, seq: SeqId, new_len: usize) {
        if let Some(h) = self.hist.get_mut(&seq) {
            h.truncate(new_len);
        }
    }

    pub(crate) fn free_hist(&mut self, seq: SeqId) {
        self.hist.remove(&seq);
    }
}

impl CpuGgufBackend {
    fn hy4_hc_mix(
        &self,
        m: &Hy4Model,
        hc: &HcW,
        res: &[f32],
        t_n: usize,
        accel: &dyn ComputeAccel,
    ) -> Result<Vec<f32>> {
        let n = self.cfg.hidden;
        let hcn = m.hc * n;
        let mut flat = res.to_vec();
        for t in 0..t_n {
            let row = &mut flat[t * hcn..(t + 1) * hcn];
            let ss = row.iter().map(|v| v * v).sum::<f32>();
            let inv = 1.0 / (ss / hcn as f32 + self.cfg.eps).sqrt();
            for v in row {
                *v *= inv;
            }
        }
        let mm = hc.fn_w.matmul(&self.gguf, accel, &flat, t_n, self.n_threads)?;
        let mut out = vec![0.0f32; t_n * 24];
        match hc.kind {
            Hy4HcKind::Sinkhorn24 => {
                for t in 0..t_n {
                    let mix = hc_split_sinkhorn(&mm[t * 24..(t + 1) * 24], &hc.hcw, m.sinkhorn, m.hc_eps);
                    out[t * 24..(t + 1) * 24].copy_from_slice(&mix);
                }
            }
            Hy4HcKind::IdentityPrePost => {
                hc_eval_identity(&mm, &hc.hcw, t_n, m.hc_eps, m.hc_magnitude, &mut out);
            }
            Hy4HcKind::ReadOnly => {
                hc_eval_read(&mm, &hc.hcw, t_n, m.hc_eps, &mut out);
            }
        }
        Ok(out)
    }

    fn hy4_pre_norm(&self, res: &[f32], mix: &[f32], w: &[f32], t_n: usize) -> Vec<f32> {
        let n = self.cfg.hidden;
        let mut out = vec![0.0f32; t_n * n];
        for t in 0..t_n {
            let dst = &mut out[t * n..(t + 1) * n];
            for d in 0..n {
                let mut acc = 0.0f32;
                for s in 0..4 {
                    acc += res[(t * 4 + s) * n + d] * mix[t * 24 + s];
                }
                dst[d] = acc;
            }
            rms_norm(dst, w, self.cfg.eps);
        }
        out
    }

    fn hy4_hc_post(&self, res: &mut [f32], x: &[f32], mix: &[f32], t_n: usize) {
        let n = self.cfg.hidden;
        for t in 0..t_n {
            for d in 0..n {
                let r = [
                    res[(t * 4) * n + d],
                    res[(t * 4 + 1) * n + d],
                    res[(t * 4 + 2) * n + d],
                    res[(t * 4 + 3) * n + d],
                ];
                let xv = x[t * n + d];
                for dst in 0..4 {
                    let mut acc = xv * mix[t * 24 + 4 + dst];
                    for (s, &rs) in r.iter().enumerate() {
                        acc += rs * mix[t * 24 + 8 + dst + 4 * s];
                    }
                    res[(t * 4 + dst) * n + d] = acc;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_engram_apply(
        &self,
        m: &Hy4Model,
        ew: &EngramLayerW,
        emb_raw: &[f32],
        valid: &[u32],
        res: &mut [f32],
        t_n: usize,
        accel: &dyn ComputeAccel,
    ) -> Result<()> {
        let ec = m.engram.as_ref().context("no Engram cfg")?;
        let (nc, hd, n) = (ec.n_cols(), ec.head_dim, self.cfg.hidden);
        if ew.is_hy4_layout(m.hc, n, nc, hd) {
            let eps = HY_V4_FLASH_ENGRAM_EPS;
            let lnorm = ew.lookup_norm.as_ref().unwrap();
            let kv_b = ew.kv_b.as_ref().unwrap();
            let hc_scale = ew.hc_scale.as_ref().unwrap();
            let pre_gamma = ew.pre_gamma.as_ref().unwrap();
            let mut emb = emb_raw.to_vec();
            for t in 0..t_n {
                for c in 0..nc {
                    let dst = &mut emb[(t * nc + c) * hd..(t * nc + c + 1) * hd];
                    if valid[t] == 0 {
                        dst.fill(0.0);
                    } else {
                        rms_norm(dst, &lnorm[c * hd..(c + 1) * hd], eps);
                    }
                }
            }
            let kv = ew.kv.matmul(&self.gguf, accel, &emb, t_n, self.n_threads)?;
            for t in 0..t_n {
                if valid[t] == 0 {
                    continue;
                }
                let kvt = &kv[t * 5 * n..(t + 1) * 5 * n];
                let val: Vec<f32> = (0..n).map(|d| kvt[4 * n + d] + kv_b[4 * n + d]).collect();
                let v_ss: f32 = val.iter().map(|v| v * v).sum();
                let iv = 1.0 / (v_ss / n as f32 + eps).sqrt();
                for s in 0..4 {
                    let key: Vec<f32> = (0..n).map(|d| kvt[s * n + d] + kv_b[s * n + d]).collect();
                    let k_ss: f32 = key.iter().map(|v| v * v).sum();
                    let ik = 1.0 / (k_ss / n as f32 + eps).sqrt();
                    let xr = &mut res[(t * 4 + s) * n..(t * 4 + s + 1) * n];
                    let x_ss: f32 = xr.iter().map(|v| v * v).sum();
                    let ix = 1.0 / (x_ss / n as f32 + eps).sqrt();
                    let mut dot = 0.0f32;
                    for d in 0..n {
                        dot += (xr[d] * ix) * (key[d] * ik) * ew.gate[s * n + d];
                    }
                    dot /= (n as f32).sqrt();
                    let mag = dot.abs().max(1e-6).sqrt();
                    let g = sigmoid_f32((if dot < 0.0 { -mag } else { mag }).clamp(-88.0, 88.0));
                    for d in 0..n {
                        xr[d] += (val[d] * iv * pre_gamma[d]) * (g + hc_scale[s * n + d]);
                    }
                }
            }
        } else if ew.is_dsv4_layout(m.hc, n) {
            let eps = self.cfg.eps;
            let kv = ew.kv.matmul(&self.gguf, accel, emb_raw, t_n, self.n_threads)?;
            for t in 0..t_n {
                let kvt = &kv[t * 5 * n..(t + 1) * 5 * n];
                let val = &kvt[4 * n..5 * n];
                for s in 0..4 {
                    let key = &kvt[s * n..(s + 1) * n];
                    let k_ss: f32 = key.iter().map(|v| v * v).sum();
                    let ik = 1.0 / (k_ss / n as f32 + eps).sqrt();
                    let xr = &mut res[(t * 4 + s) * n..(t * 4 + s + 1) * n];
                    let x_ss: f32 = xr.iter().map(|v| v * v).sum();
                    let ix = 1.0 / (x_ss / n as f32 + eps).sqrt();
                    let mut dot = 0.0f32;
                    for d in 0..n {
                        dot += (xr[d] * ix) * (key[d] * ik) * ew.gate[s * n + d];
                    }
                    dot /= (n as f32).sqrt();
                    let mag = dot.abs().max(1e-6).sqrt();
                    let g = sigmoid_f32(if dot < 0.0 { -mag } else { mag });
                    for d in 0..n {
                        xr[d] += val[d] * g;
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_run_attn(
        &self,
        m: &Hy4Model,
        layer: &Hy4Layer,
        cache: &mut SeqState,
        il: usize,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
        start: usize,
    ) -> Result<Vec<f32>> {
        let eps = self.cfg.eps;
        let nh = layer.n_head;
        let qa = layer.wq_a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let qla = layer.wq_a.n_out;
        let mut qan = qa;
        for t in 0..t_n {
            rms_norm(&mut qan[t * qla..(t + 1) * qla], &layer.q_a_norm, eps);
        }
        let q_all = layer.wq_b.matmul(&self.gguf, accel, &qan, t_n, self.n_threads)?;
        let kv_all = layer.wkv.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let freqs = m.freqs_for_layer(il);

        let mut ap = if let Some(mla) = &layer.mla {
            let (nope, rope, lat, vh) = (m.qk_nope, m.qk_rope, m.kv_lora, m.v_dim);
            let qh = nope + rope;
            let row = lat + rope;
            let scale = 1.0 / (qh as f32).sqrt();
            for t in 0..t_n {
                let pos = start + t;
                let dst = &mut cache.k[il][pos * row..(pos + 1) * row];
                dst.copy_from_slice(&kv_all[t * row..(t + 1) * row]);
                rms_norm(&mut dst[..lat], &mla.kv_norm, eps);
                if rope > 0 {
                    rope_norm_with_freqs(&mut dst[lat..], pos, &freqs);
                }
            }
            let mut ctx = vec![0.0f32; t_n * nh * vh];
            let mut qv = vec![0.0f32; row];
            let mut lat_o = vec![0.0f32; lat];
            for t in 0..t_n {
                let pos = start + t;
                let lo = if layer.window > 0 && pos + 1 > layer.window { pos + 1 - layer.window } else { 0 };
                for h in 0..nh {
                    let qrow = &q_all[(t * nh + h) * qh..(t * nh + h + 1) * qh];
                    for r in 0..lat {
                        let kb = &mla.k_b[(h * lat + r) * nope..(h * lat + r + 1) * nope];
                        qv[r] = kb.iter().zip(&qrow[..nope]).map(|(a, b)| a * b).sum();
                    }
                    if rope > 0 {
                        qv[lat..].copy_from_slice(&qrow[nope..]);
                        rope_norm_with_freqs(&mut qv[lat..], pos, &freqs);
                    }
                    let sink = layer.sinks[h];
                    let mut mx = if sink > -1e30 { sink } else { f32::NEG_INFINITY };
                    let mut scores: Vec<f32> = (lo..=pos)
                        .map(|j| {
                            let k = &cache.k[il][j * row..(j + 1) * row];
                            let sc = qv.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                            mx = mx.max(sc);
                            sc
                        })
                        .collect();
                    let mut sum = if sink > -1e30 { (sink - mx).exp() } else { 0.0f32 };
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    lat_o.fill(0.0);
                    for (idx, &s) in scores.iter().enumerate() {
                        let kvr = &cache.k[il][(lo + idx) * row..(lo + idx) * row + lat];
                        for r in 0..lat {
                            lat_o[r] += s * inv * kvr[r];
                        }
                    }
                    let dst = &mut ctx[(t * nh + h) * vh..(t * nh + h + 1) * vh];
                    for d in 0..vh {
                        let vb = &mla.v_b[(h * vh + d) * lat..(h * vh + d + 1) * lat];
                        dst[d] = vb.iter().zip(&lat_o).map(|(a, b)| a * b).sum();
                    }
                }
            }
            ctx
        } else {
            let hd = layer.wkv.n_out;
            let rd = m.qk_rope.min(hd);
            let nope = hd - rd;
            let scale = 1.0 / (hd as f32).sqrt();
            for t in 0..t_n {
                let pos = start + t;
                let dst = &mut cache.k[il][pos * hd..(pos + 1) * hd];
                dst.copy_from_slice(&kv_all[t * hd..(t + 1) * hd]);
                let nl = layer.kv_norm.len().min(hd);
                rms_norm(&mut dst[..nl], &layer.kv_norm[..nl], eps);
                if rd > 0 {
                    rope_norm_with_freqs(&mut dst[nope..], pos, &freqs);
                }
            }
            let mut ctx = vec![0.0f32; t_n * nh * hd];
            let mut qr = vec![0.0f32; hd];
            for t in 0..t_n {
                let pos = start + t;
                let lo = if layer.window > 0 && pos + 1 > layer.window { pos + 1 - layer.window } else { 0 };
                for h in 0..nh {
                    qr.copy_from_slice(&q_all[(t * nh + h) * hd..(t * nh + h + 1) * hd]);
                    if rd > 0 {
                        rope_norm_with_freqs(&mut qr[nope..], pos, &freqs);
                    }
                    let sink = layer.sinks[h];
                    let mut mx = if sink > -1e30 { sink } else { f32::NEG_INFINITY };
                    let mut scores: Vec<f32> = (lo..=pos)
                        .map(|j| {
                            let k = &cache.k[il][j * hd..(j + 1) * hd];
                            let sc = qr.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                            mx = mx.max(sc);
                            sc
                        })
                        .collect();
                    let mut sum = if sink > -1e30 { (sink - mx).exp() } else { 0.0f32 };
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    let dst = &mut ctx[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                    for (idx, &s) in scores.iter().enumerate() {
                        let kvr = &cache.k[il][(lo + idx) * hd..(lo + idx + 1) * hd];
                        for d in 0..hd {
                            dst[d] += s * inv * kvr[d];
                        }
                    }
                }
            }
            ctx
        };

        if let Some(ag) = &layer.attn_gate {
            let g = ag.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
            for (v, &gv) in ap.iter_mut().zip(&g) {
                *v *= sigmoid_f32(gv);
            }
        }

        match &layer.attn_out {
            AttnOutW::Grouped { a, b } => {
                let g = a.groups;
                let in_g = a.in_g;
                let o_lora = a.o_lora;
                let mut oa = vec![0.0f32; t_n * g * o_lora];
                let mut xg = vec![0.0f32; t_n * in_g];
                for gi in 0..g {
                    for t in 0..t_n {
                        xg[t * in_g..(t + 1) * in_g].copy_from_slice(&ap[(t * g + gi) * in_g..(t * g + gi + 1) * in_g]);
                    }
                    let yg = a.matmul_group(&self.gguf, gi, &xg, t_n, self.n_threads)?;
                    for t in 0..t_n {
                        oa[(t * g + gi) * o_lora..(t * g + gi + 1) * o_lora]
                            .copy_from_slice(&yg[t * o_lora..(t + 1) * o_lora]);
                    }
                }
                b.matmul(&self.gguf, accel, &oa, t_n, self.n_threads)
            }
            AttnOutW::Direct(wo) => wo.matmul(&self.gguf, accel, &ap, t_n, self.n_threads),
        }
    }

    pub(crate) fn forward_hy4(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let mut m = self.hy4.take().context("missing Hy4Model")?;
        let n_layers = m.layers.len();
        let mut cache = self.kv_caches.remove(&it.seq).unwrap_or_else(|| SeqState::new(n_layers, &[]));
        let r = self.hy4_forward_inner(&mut m, &mut cache, it, accel, all_logits);
        self.kv_caches.insert(it.seq, cache);
        self.hy4 = Some(m);
        r
    }

    fn hy4_forward_inner(
        &self,
        m: &mut Hy4Model,
        cache: &mut SeqState,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let t_n = it.tokens.len();
        let n = self.cfg.hidden;
        let start = it.start_pos;
        let eps = self.cfg.eps;
        if cache.len > start {
            cache.truncate(start, &self.kv_dims, false, &[]);
        }
        let target = start + t_n;
        for (l, &kvd) in self.kv_dims.iter().enumerate() {
            if kvd > 0 && cache.k[l].len() < target * kvd {
                cache.k[l].resize(target * kvd, 0.0);
            }
        }
        let mut x = vec![0.0f32; t_n * n];
        for (ti, &tok) in it.tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * n..(ti + 1) * n])?;
        }
        for (off, flat) in &it.embed_overrides {
            for s in 0..flat.len() / n.max(1) {
                if off + s < t_n {
                    x[(off + s) * n..(off + s + 1) * n].copy_from_slice(&flat[s * n..(s + 1) * n]);
                }
            }
        }
        let mut res = vec![0.0f32; t_n * 4 * n];
        for t in 0..t_n {
            for s in 0..4 {
                res[(t * 4 + s) * n..(t * 4 + s + 1) * n].copy_from_slice(&x[t * n..(t + 1) * n]);
            }
        }

        let engram_data = m.engram_rows_and_valid(it.seq, &it.tokens, start);
        let mut last_mix_f = vec![0.0f32; t_n * 24];

        for (il, layer) in m.layers.iter().enumerate() {
            if let (Some(ew), Some(ec), Some((rows_all, valid))) = (&layer.engram, &m.engram, &engram_data) {
                if let Some(e) = ec.index_of(il) {
                    let emb = m.gather_engram(&rows_all[e])?;
                    self.hy4_engram_apply(m, ew, &emb, valid, &mut res, t_n, accel)?;
                }
            }

            let mix_a = self.hy4_hc_mix(m, &layer.hc_attn, &res, t_n, accel)?;
            let xn = self.hy4_pre_norm(&res, &mix_a, &layer.attn_norm, t_n);
            let mut attn_out = self.hy4_run_attn(m, layer, cache, il, accel, &xn, t_n, start)?;
            if let Some(pan) = &layer.post_attn_norm {
                for t in 0..t_n {
                    rms_norm(&mut attn_out[t * n..(t + 1) * n], pan, eps);
                }
            }
            self.hy4_hc_post(&mut res, &attn_out, &mix_a, t_n);

            let mix_f = self.hy4_hc_mix(m, &layer.hc_ffn, &res, t_n, accel)?;
            let xn = self.hy4_pre_norm(&res, &mix_f, &layer.ffn_norm, t_n);
            let mut ffn_out = match &layer.ffn {
                Hy4Ffn::Dense { gate, up, down } => {
                    // PR #32517: dense and shared FFNs are unclamped.
                    let g = gate.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                    let u = up.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                    let mid = swiglu_clamped_vec(&g, &u, 0.0);
                    down.matmul(&self.gguf, accel, &mid, t_n, self.n_threads)?
                }
                Hy4Ffn::Moe {
                    router,
                    bias,
                    routed_down,
                    routed_norm,
                    routed_up,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                    exp_in,
                    exp_out,
                    ..
                } => {
                    let logits = router.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                    let moe_in = if let Some(rd) = routed_down {
                        let mut mi = rd.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                        if let Some(rn) = routed_norm {
                            for t in 0..t_n {
                                rms_norm(&mut mi[t * *exp_in..(t + 1) * *exp_in], rn, eps);
                            }
                        }
                        mi
                    } else {
                        xn.clone()
                    };
                    let mut routed_acc = vec![0.0f32; t_n * *exp_out];
                    for t in 0..t_n {
                        let row_in = &moe_in[t * *exp_in..(t + 1) * *exp_in];
                        let sel = route_experts_glm5(
                            &logits[t * m.n_experts..(t + 1) * m.n_experts],
                            bias,
                            m.top_k,
                            m.gating_func,
                            m.n_groups,
                            m.groups_used,
                            m.norm_weights,
                            m.weights_scale,
                        );
                        for (e, w) in sel {
                            let g = gate_exps.matmul_expert(
                                &self.gguf,
                                accel,
                                &self.expert_lru,
                                e,
                                row_in,
                                1,
                                self.n_threads,
                            )?;
                            let u = up_exps.matmul_expert(
                                &self.gguf,
                                accel,
                                &self.expert_lru,
                                e,
                                row_in,
                                1,
                                self.n_threads,
                            )?;
                            // PR #32517: `swiglu_clamp_exp` applies to routed experts only.
                            let mid = swiglu_clamped_vec(&g, &u, layer.clamp_exp);
                            let d = down_exps.matmul_expert(
                                &self.gguf,
                                accel,
                                &self.expert_lru,
                                e,
                                &mid,
                                1,
                                self.n_threads,
                            )?;
                            for i in 0..*exp_out {
                                routed_acc[t * *exp_out + i] += w * d[i];
                            }
                        }
                    }
                    let mut out = if let Some(ru) = routed_up {
                        ru.matmul(&self.gguf, accel, &routed_acc, t_n, self.n_threads)?
                    } else {
                        routed_acc
                    };
                    if let Some((sg, su, sd)) = shared {
                        // PR #32517: shared expert is unclamped.
                        let g = sg.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                        let u = su.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                        let mid = swiglu_clamped_vec(&g, &u, 0.0);
                        let sh = sd.matmul(&self.gguf, accel, &mid, t_n, self.n_threads)?;
                        add_assign(&mut out, &sh);
                    }
                    out
                }
            };
            if let Some(pfn) = &layer.post_ffn_norm {
                for t in 0..t_n {
                    rms_norm(&mut ffn_out[t * n..(t + 1) * n], pfn, eps);
                }
            }
            self.hy4_hc_post(&mut res, &ffn_out, &mix_f, t_n);
            last_mix_f = mix_f;
        }
        cache.len = target;
        if !it.need_logits {
            return Ok((vec![], None));
        }

        let head_mix = match &m.hc_head {
            HcHeadW::LastLayerMix => last_mix_f,
            HcHeadW::ReadMix(row) => {
                let mut v = vec![0.0f32; t_n * 24];
                for t in 0..t_n {
                    v[t * 24..(t + 1) * 24].copy_from_slice(row);
                }
                v
            }
            HcHeadW::Mixer(hc_h) => self.hy4_hc_mix(m, hc_h, &res, t_n, accel)?,
        };
        let rows: Vec<usize> = if all_logits { (0..t_n).collect() } else { vec![t_n - 1] };
        let output_norm = self.output_norm_w.as_deref().context("missing output_norm")?;
        let mut head = vec![0.0f32; rows.len() * n];
        for (ri, &r) in rows.iter().enumerate() {
            let dst = &mut head[ri * n..(ri + 1) * n];
            for d in 0..n {
                let mut acc = 0.0f32;
                for s in 0..4 {
                    acc += res[(r * 4 + s) * n + d] * head_mix[r * 24 + s];
                }
                dst[d] = acc;
            }
            rms_norm(dst, output_norm, eps);
        }
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        let flat = lm.matmul(&self.gguf, accel, &head, rows.len(), self.n_threads)?;
        let vocab = self.cfg.vocab;
        Ok((flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect(), None))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GPU graph description (consumed by `gpu_hy4.rs`).
// ---------------------------------------------------------------------------------------------------------------

fn wref(w: &HostWeight) -> InkWRef {
    InkWRef { name: w.name.clone(), n_in: w.n_in, n_out: w.n_out }
}

pub(crate) struct Hy4HcDesc {
    pub fn_w: InkWRef,
    pub kind: Hy4HcKind,
    pub hcw: Vec<f32>,
}

pub(crate) enum Hy4HcHeadDesc {
    Mixer(Hy4HcDesc),
    ReadMix(Vec<f32>),
    LastLayerMix,
}

pub(crate) struct Hy4GroupedOutADesc {
    pub name: String,
    pub in_g: usize,
    pub o_lora: usize,
    pub groups: usize,
    pub group_bytes: usize,
}

pub(crate) enum Hy4AttnOutDesc {
    Grouped { a: Hy4GroupedOutADesc, b: InkWRef },
    Direct(InkWRef),
}

pub(crate) struct Hy4EngramLayerDesc {
    pub module_idx: usize,
    pub kv: InkWRef,
    pub kv_b: Option<Vec<f32>>,
    pub gate: Vec<f32>,
    pub hc_scale: Option<Vec<f32>>,
    pub lookup_norm: Option<Vec<f32>>,
    pub pre_gamma: Option<Vec<f32>>,
    pub is_hy4_layout: bool,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum Hy4FfnDesc {
    Dense {
        gate: InkWRef,
        up: InkWRef,
        down: InkWRef,
    },
    Moe {
        router: InkWRef,
        bias: Vec<f32>,
        has_bias: bool,
        routed_down: Option<InkWRef>,
        routed_norm: Option<Vec<f32>>,
        routed_up: Option<InkWRef>,
        gate: String,
        up: String,
        down: String,
        exp_in: usize,
        exp_out: usize,
        n_ff: usize,
        shared: Option<(InkWRef, InkWRef, InkWRef)>,
        #[allow(dead_code)]
        n_ff_shared: usize,
    },
}

pub(crate) struct Hy4LayerDesc {
    pub attn_norm: Vec<f32>,
    pub post_attn_norm: Option<Vec<f32>>,
    pub hc_attn: Hy4HcDesc,
    pub hc_ffn: Hy4HcDesc,
    pub n_head: usize,
    pub window: usize,
    pub is_swa: bool,
    pub is_yarn: bool,
    pub sinks: Vec<f32>,
    pub wq_a: InkWRef,
    pub q_a_norm: Vec<f32>,
    pub wq_b: InkWRef,
    pub wkv: InkWRef,
    pub kv_norm: Vec<f32>,
    pub k_b: Vec<f32>,
    pub v_b: Vec<f32>,
    pub attn_gate: Option<InkWRef>,
    pub attn_out: Hy4AttnOutDesc,
    pub engram: Option<Hy4EngramLayerDesc>,
    pub ffn_norm: Vec<f32>,
    pub post_ffn_norm: Option<Vec<f32>>,
    pub ffn: Hy4FfnDesc,
    pub clamp_exp: f32,
}

pub(crate) struct Hy4Desc {
    pub layers: Vec<Hy4LayerDesc>,
    pub hc_head: Hy4HcHeadDesc,
    pub output_norm: Vec<f32>,
    pub lm_head: InkWRef,
    pub hidden: usize,
    pub eps: f32,
    pub hc: usize,
    pub sinkhorn: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub max_n_head: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_dim: usize,
    pub rope_base: f64,
    pub swa_base: f64,
    pub yarn_factor: f64,
    pub orig_ctx: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub n_experts: usize,
    pub n_used: usize,
    pub groups: usize,
    pub groups_used: usize,
    pub gating_func: u64,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub engram_n_modules: usize,
    pub engram_n_cols: usize,
    pub engram_head_dim: usize,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub max_context: usize,
}

impl CpuGgufBackend {
    pub(crate) fn hy4_desc(&self) -> Option<Hy4Desc> {
        let m = self.hy4.as_ref()?;
        let cfg = &self.cfg;
        let output_norm = self.output_norm_w.clone()?;
        // GPU resident graph requires absorbed MLA (`attn_k_b` + `attn_v_b`) on every layer.
        if m.layers.iter().any(|l| l.mla.is_none()) {
            return None;
        }
        let mut layers = Vec::with_capacity(m.layers.len());
        for (il, l) in m.layers.iter().enumerate() {
            let mla = l.mla.as_ref()?;
            let engram = match (&l.engram, &m.engram) {
                (Some(ew), Some(ec)) => ec.index_of(il).map(|module_idx| Hy4EngramLayerDesc {
                    module_idx,
                    kv: wref(&ew.kv),
                    kv_b: ew.kv_b.clone(),
                    gate: ew.gate.clone(),
                    hc_scale: ew.hc_scale.clone(),
                    lookup_norm: ew.lookup_norm.clone(),
                    pre_gamma: ew.pre_gamma.clone(),
                    is_hy4_layout: ew.is_hy4_layout(m.hc, cfg.hidden, ec.n_cols(), ec.head_dim),
                }),
                _ => None,
            };
            let attn_out = match &l.attn_out {
                AttnOutW::Grouped { a, b } => Hy4AttnOutDesc::Grouped {
                    a: Hy4GroupedOutADesc {
                        name: a.name.clone(),
                        in_g: a.in_g,
                        o_lora: a.o_lora,
                        groups: a.groups,
                        group_bytes: a.o_lora * a.row_bytes,
                    },
                    b: wref(b),
                },
                AttnOutW::Direct(wo) => Hy4AttnOutDesc::Direct(wref(wo)),
            };
            let ffn = match &l.ffn {
                Hy4Ffn::Dense { gate, up, down } => {
                    Hy4FfnDesc::Dense { gate: wref(gate), up: wref(up), down: wref(down) }
                }
                Hy4Ffn::Moe {
                    router,
                    bias,
                    has_bias,
                    routed_down,
                    routed_norm,
                    routed_up,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                    exp_in,
                    exp_out,
                    n_ff,
                    n_ff_shared,
                } => Hy4FfnDesc::Moe {
                    router: wref(router),
                    bias: bias.clone(),
                    has_bias: *has_bias,
                    routed_down: routed_down.as_ref().map(wref),
                    routed_norm: routed_norm.clone(),
                    routed_up: routed_up.as_ref().map(wref),
                    gate: gate_exps.name.clone(),
                    up: up_exps.name.clone(),
                    down: down_exps.name.clone(),
                    exp_in: *exp_in,
                    exp_out: *exp_out,
                    n_ff: *n_ff,
                    shared: shared.as_ref().map(|(g, u, d)| (wref(g), wref(u), wref(d))),
                    n_ff_shared: *n_ff_shared,
                },
            };
            layers.push(Hy4LayerDesc {
                attn_norm: l.attn_norm.clone(),
                post_attn_norm: l.post_attn_norm.clone(),
                hc_attn: Hy4HcDesc { fn_w: wref(&l.hc_attn.fn_w), kind: l.hc_attn.kind, hcw: l.hc_attn.hcw.clone() },
                hc_ffn: Hy4HcDesc { fn_w: wref(&l.hc_ffn.fn_w), kind: l.hc_ffn.kind, hcw: l.hc_ffn.hcw.clone() },
                n_head: l.n_head,
                window: l.window,
                is_swa: m.swa_pattern[il],
                is_yarn: m.ratios[il] != 0 && m.yarn_factor != 1.0,
                sinks: l.sinks.clone(),
                wq_a: wref(&l.wq_a),
                q_a_norm: l.q_a_norm.clone(),
                wq_b: wref(&l.wq_b),
                wkv: wref(&l.wkv),
                kv_norm: mla.kv_norm.clone(),
                k_b: mla.k_b.clone(),
                v_b: mla.v_b.clone(),
                attn_gate: l.attn_gate.as_ref().map(wref),
                attn_out,
                engram,
                ffn_norm: l.ffn_norm.clone(),
                post_ffn_norm: l.post_ffn_norm.clone(),
                ffn,
                clamp_exp: l.clamp_exp,
            });
        }
        let hc_head = match &m.hc_head {
            HcHeadW::Mixer(h) => {
                Hy4HcHeadDesc::Mixer(Hy4HcDesc { fn_w: wref(&h.fn_w), kind: h.kind, hcw: h.hcw.clone() })
            }
            HcHeadW::ReadMix(v) => Hy4HcHeadDesc::ReadMix(v.clone()),
            HcHeadW::LastLayerMix => Hy4HcHeadDesc::LastLayerMix,
        };
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        let (engram_n_modules, engram_n_cols, engram_head_dim) = match &m.engram {
            Some(ec) => (ec.layers.len(), ec.n_cols(), ec.head_dim),
            None => (0, 0, 0),
        };
        Some(Hy4Desc {
            layers,
            hc_head,
            output_norm,
            lm_head: wref(lm),
            hidden: cfg.hidden,
            eps: cfg.eps,
            hc: m.hc,
            sinkhorn: m.sinkhorn,
            hc_eps: m.hc_eps,
            hc_magnitude: m.hc_magnitude,
            max_n_head: m.max_n_head,
            kv_lora: m.kv_lora,
            qk_nope: m.qk_nope,
            qk_rope: m.qk_rope,
            v_dim: m.v_dim,
            rope_base: m.rope_base,
            swa_base: m.swa_base,
            yarn_factor: m.yarn_factor,
            orig_ctx: m.orig_ctx,
            beta_fast: m.beta_fast,
            beta_slow: m.beta_slow,
            n_experts: m.n_experts.max(1),
            n_used: m.top_k,
            groups: m.n_groups,
            groups_used: m.groups_used,
            gating_func: m.gating_func,
            norm_weights: m.norm_weights,
            weights_scale: m.weights_scale,
            engram_n_modules,
            engram_n_cols,
            engram_head_dim,
            vocab: cfg.vocab,
            vocab_unpadded: cfg.vocab_unpadded,
            max_context: cfg.max_context,
        })
    }

    /// Gather token embeddings and optional per-module Engram rows + valid mask for one GPU batch.
    pub(crate) fn hy4_prepare(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        overrides: &[(usize, Arc<Vec<f32>>)],
    ) -> Result<Hy4PreparedBatch> {
        let n = self.cfg.hidden;
        let mut x = vec![0.0f32; tokens.len() * n];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * n..(ti + 1) * n])?;
        }
        for (off, flat) in overrides {
            for s in 0..flat.len() / n.max(1) {
                if off + s < tokens.len() {
                    x[(off + s) * n..(off + s + 1) * n].copy_from_slice(&flat[s * n..(s + 1) * n]);
                }
            }
        }
        let mut m = self.hy4.take().context("missing Hy4Model")?;
        let eng = (|| -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
            match m.engram_rows_and_valid(seq, tokens, start_pos) {
                Some((rows, valid)) => {
                    let embs = rows.iter().map(|mod_rows| m.gather_engram(mod_rows)).collect::<Result<Vec<_>>>()?;
                    Ok((embs, valid))
                }
                None => Ok((Vec::new(), Vec::new())),
            }
        })();
        self.hy4 = Some(m);
        let (eng_emb, eng_valid) = eng?;
        Ok((x, eng_emb, eng_valid))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tllm_gguf::write::Builder;

    pub(crate) const HIDDEN: usize = 32;
    pub(crate) const VOCAB: usize = 24;
    pub(crate) const KV_LORA: usize = 16;
    pub(crate) const QK_NOPE: usize = 8;
    pub(crate) const QK_ROPE: usize = 8;
    pub(crate) const V_DIM: usize = 8;
    pub(crate) const Q_LORA: usize = 16;
    pub(crate) const O_GROUPS: usize = 2;
    pub(crate) const O_LORA: usize = 8;
    pub(crate) const N_LAYERS: usize = 2; // [SWA nh=4 dense, Global nh=2 LatentMoE + Engram]
    pub(crate) const N_NEXTN: usize = 1;
    pub(crate) const DENSE_FF: usize = 24;
    pub(crate) const LAT_DIM: usize = 16;
    pub(crate) const EXP_FF: usize = 16;
    pub(crate) const N_EXP: usize = 8;
    pub(crate) const TOP_K: usize = 2;
    pub(crate) const ENG_HD: usize = 8;
    pub(crate) const ENG_NGRAM: usize = 3;
    pub(crate) const ENG_HEADS: usize = 2;
    pub(crate) const ENG_ROWS: usize = 64;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    pub(crate) fn build_synthetic_hy4_gguf(
        tag: &str,
        external_ple: bool,
        with_latent_moe: bool,
        with_attn_gate: bool,
        with_grouped_out: bool,
        with_post_norms: bool,
        gating_func: u32,
    ) -> std::path::PathBuf {
        let pat = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.29).cos()) * 0.14 + 0.02 * ((i as f32 * seed).sin())).collect()
        };
        let a = "hy_v4_flash";
        let q_head = QK_NOPE + QK_ROPE;
        let kv_row = KV_LORA + QK_ROPE;
        let n_cols = (ENG_NGRAM - 1) * ENG_HEADS;
        let mut token_map: Vec<Value> = (0..VOCAB as i32).map(Value::I32).collect();
        token_map[3] = Value::I32(DEAD as i32); // exercise dead-token mask!
        let ple_file_name = "engram-table.gguf";

        let dir = std::env::temp_dir().join(format!("tllm-hy4-{tag}-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();

        let eng_table_data = f32_bytes(&pat(ENG_ROWS * ENG_HD, 77.0));
        if external_ple {
            let eb = Builder::new().tensor(
                "per_layer_token_embd.weight",
                &[ENG_HD as u64, ENG_ROWS as u64],
                GgmlType::F32,
                eng_table_data.clone(),
            );
            std::fs::write(dir.join(ple_file_name), eb.build()).unwrap();
        }

        let mut b = Builder::new()
            .kv("general.architecture", Value::String(a.into()))
            .kv(&format!("{a}.block_count"), Value::U32((N_LAYERS + N_NEXTN) as u32))
            .kv(&format!("{a}.nextn_predict_layers"), Value::U32(N_NEXTN as u32))
            .kv(&format!("{a}.embedding_length"), Value::U32(HIDDEN as u32))
            .kv(&format!("{a}.context_length"), Value::U32(128))
            .kv(&format!("{a}.vocab_size"), Value::U32(VOCAB as u32))
            .kv(&format!("{a}.hyper_connection.count"), Value::U32(4))
            .kv(&format!("{a}.hyper_connection.magnitude"), Value::F32(2.0))
            .kv(&format!("{a}.hyper_connection.epsilon"), Value::F32(1e-6))
            .kv(&format!("{a}.attention.head_count"), Value::Array(vec![Value::U32(4), Value::U32(2), Value::U32(2)]))
            .kv(&format!("{a}.attention.sliding_window"), Value::U32(2))
            .kv(
                &format!("{a}.attention.sliding_window_pattern"),
                Value::Array(vec![Value::Bool(true), Value::Bool(false), Value::Bool(true)]),
            )
            .kv(&format!("{a}.attention.kv_lora_rank"), Value::U32(KV_LORA as u32))
            .kv(&format!("{a}.attention.q_lora_rank"), Value::U32(Q_LORA as u32))
            .kv(&format!("{a}.attention.key_length_mla"), Value::U32(q_head as u32))
            .kv(&format!("{a}.attention.value_length_mla"), Value::U32(V_DIM as u32))
            .kv(&format!("{a}.rope.dimension_count"), Value::U32(QK_ROPE as u32))
            .kv(&format!("{a}.rope.freq_base"), Value::F32(10_000.0))
            .kv(&format!("{a}.rope.freq_base_swa"), Value::F32(10_000.0))
            .kv(&format!("{a}.leading_dense_block_count"), Value::U32(1))
            .kv(&format!("{a}.feed_forward_length"), Value::U32(DENSE_FF as u32))
            .kv(&format!("{a}.expert_count"), Value::U32(N_EXP as u32))
            .kv(&format!("{a}.expert_used_count"), Value::U32(TOP_K as u32))
            .kv(&format!("{a}.expert_shared_count"), Value::U32(1))
            .kv(&format!("{a}.expert_group_count"), Value::U32(2))
            .kv(&format!("{a}.expert_group_used_count"), Value::U32(1))
            .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(EXP_FF as u32))
            .kv(&format!("{a}.expert_gating_func"), Value::U32(gating_func))
            .kv(&format!("{a}.expert_weights_norm"), Value::Bool(true))
            .kv(&format!("{a}.expert_weights_scale"), Value::F32(0.0))
            .kv(&format!("{a}.swiglu_clamp_exp"), Value::F32(5.0))
            .kv(&format!("{a}.ple.layers"), Value::Array(vec![Value::U32(1)]))
            .kv(&format!("{a}.ple.ngram_size"), Value::U32(ENG_NGRAM as u32))
            .kv(&format!("{a}.ple.heads_per_ngram"), Value::U32(ENG_HEADS as u32))
            .kv(&format!("{a}.embedding_length_per_layer_input"), Value::U32(ENG_HD as u32))
            .kv(
                &format!("{a}.ple.layer_multipliers"),
                Value::Array(vec![Value::U64(131), Value::U64(257), Value::U64(521)]),
            )
            .kv(
                &format!("{a}.ple.head_vocab_sizes"),
                Value::Array(vec![Value::U64(11), Value::U64(13), Value::U64(11), Value::U64(13)]),
            )
            .kv(
                &format!("{a}.ple.head_offsets"),
                Value::Array(vec![Value::U64(0), Value::U64(11), Value::U64(24), Value::U64(35)]),
            )
            .kv(&format!("{a}.engram.pad_token_id"), Value::U32(0))
            .kv(&format!("{a}.engram.token_map"), Value::Array(token_map));
        if external_ple {
            b = b.kv(&format!("{a}.ple.file"), Value::String(ple_file_name.into()));
        } else {
            b = b.tensor(
                "per_layer_token_embd.weight",
                &[ENG_HD as u64, ENG_ROWS as u64],
                GgmlType::F32,
                eng_table_data,
            );
        }

        let mut seed = 1.0f32;
        let mut w = |b: Builder, name: &str, dims: &[u64]| -> Builder {
            seed += 1.0;
            let n: usize = dims.iter().map(|&d| d as usize).product();
            b.tensor(name, dims, GgmlType::F32, f32_bytes(&pat(n, seed)))
        };
        let ones = |n: usize| f32_bytes(&vec![1.0f32; n]);
        b = w(b, "token_embd.weight", &[HIDDEN as u64, VOCAB as u64]);
        b = w(b, "output.weight", &[HIDDEN as u64, VOCAB as u64]);
        b = b.tensor("output_norm.weight", &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
        b = w(b, "hc_head_fn.weight", &[(4 * HIDDEN) as u64, 4]);
        b = w(b, "hc_head_base.weight", &[4]);
        b = b.tensor("hc_head_scale.weight", &[1], GgmlType::F32, f32_bytes(&[0.1]));

        let n_heads = [4usize, 2usize];
        for (il, &nh) in n_heads.iter().enumerate() {
            let p = format!("blk.{il}");
            b = b.tensor(&format!("{p}.attn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            b = b.tensor(&format!("{p}.ffn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            if with_post_norms {
                b = b.tensor(&format!("{p}.post_attention_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
                b = b.tensor(&format!("{p}.post_ffw_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            }
            for kind in ["attn", "ffn"] {
                b = w(b, &format!("{p}.hc_{kind}_fn.weight"), &[(4 * HIDDEN) as u64, 8]);
                b = w(b, &format!("{p}.hc_{kind}_base.weight"), &[8]);
                b = b.tensor(&format!("{p}.hc_{kind}_scale.weight"), &[2], GgmlType::F32, f32_bytes(&[0.05, 0.08]));
            }
            b = w(b, &format!("{p}.attn_sinks.weight"), &[nh as u64]);
            b = w(b, &format!("{p}.attn_q_a.weight"), &[HIDDEN as u64, Q_LORA as u64]);
            b = b.tensor(&format!("{p}.attn_q_a_norm.weight"), &[Q_LORA as u64], GgmlType::F32, ones(Q_LORA));
            b = w(b, &format!("{p}.attn_q_b.weight"), &[Q_LORA as u64, (nh * q_head) as u64]);
            b = w(b, &format!("{p}.attn_kv.weight"), &[HIDDEN as u64, kv_row as u64]);
            b = b.tensor(&format!("{p}.attn_kv_a_norm.weight"), &[KV_LORA as u64], GgmlType::F32, ones(KV_LORA));
            b = w(b, &format!("{p}.attn_k_b.weight"), &[QK_NOPE as u64, KV_LORA as u64, nh as u64]);
            b = w(b, &format!("{p}.attn_v_b.weight"), &[KV_LORA as u64, V_DIM as u64, nh as u64]);
            if with_attn_gate {
                b = w(b, &format!("{p}.attn_gate.weight"), &[HIDDEN as u64, (nh * V_DIM) as u64]);
            }
            if with_grouped_out {
                let in_g = (nh / O_GROUPS) * V_DIM;
                b = w(b, &format!("{p}.attn_output_a.weight"), &[in_g as u64, O_LORA as u64, O_GROUPS as u64]);
                b = w(b, &format!("{p}.attn_output_b.weight"), &[(O_GROUPS * O_LORA) as u64, HIDDEN as u64]);
            } else {
                b = w(b, &format!("{p}.attn_output.weight"), &[(nh * V_DIM) as u64, HIDDEN as u64]);
            }
            if il == 1 {
                b = w(b, &format!("{p}.engram_kv.weight"), &[(n_cols * ENG_HD) as u64, (5 * HIDDEN) as u64]);
                b = w(b, &format!("{p}.engram_kv_b.weight"), &[(5 * HIDDEN) as u64]);
                b = w(b, &format!("{p}.engram_gate.weight"), &[(4 * HIDDEN) as u64]);
                b = w(b, &format!("{p}.engram_hc_scale.weight"), &[(4 * HIDDEN) as u64]);
                b = b.tensor(
                    &format!("{p}.engram_lookup_norm.weight"),
                    &[(n_cols * ENG_HD) as u64],
                    GgmlType::F32,
                    ones(n_cols * ENG_HD),
                );
                b = b.tensor(&format!("{p}.engram_pre_gamma.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            }
            if il == 0 {
                b = w(b, &format!("{p}.ffn_gate.weight"), &[HIDDEN as u64, DENSE_FF as u64]);
                b = w(b, &format!("{p}.ffn_up.weight"), &[HIDDEN as u64, DENSE_FF as u64]);
                b = w(b, &format!("{p}.ffn_down.weight"), &[DENSE_FF as u64, HIDDEN as u64]);
            } else {
                let exp_dim = if with_latent_moe { LAT_DIM } else { HIDDEN };
                b = w(b, &format!("{p}.ffn_gate_inp.weight"), &[HIDDEN as u64, N_EXP as u64]);
                b = w(b, &format!("{p}.exp_probs_b.bias"), &[N_EXP as u64]);
                if with_latent_moe {
                    b = w(b, &format!("{p}.ffn_routed_down.weight"), &[HIDDEN as u64, LAT_DIM as u64]);
                    b = b.tensor(
                        &format!("{p}.ffn_routed_norm.weight"),
                        &[LAT_DIM as u64],
                        GgmlType::F32,
                        ones(LAT_DIM),
                    );
                    b = w(b, &format!("{p}.ffn_routed_up.weight"), &[LAT_DIM as u64, HIDDEN as u64]);
                }
                b = w(b, &format!("{p}.ffn_gate_exps.weight"), &[exp_dim as u64, EXP_FF as u64, N_EXP as u64]);
                b = w(b, &format!("{p}.ffn_up_exps.weight"), &[exp_dim as u64, EXP_FF as u64, N_EXP as u64]);
                b = w(b, &format!("{p}.ffn_down_exps.weight"), &[EXP_FF as u64, exp_dim as u64, N_EXP as u64]);
                b = w(b, &format!("{p}.ffn_gate_shexp.weight"), &[HIDDEN as u64, EXP_FF as u64]);
                b = w(b, &format!("{p}.ffn_up_shexp.weight"), &[HIDDEN as u64, EXP_FF as u64]);
                b = w(b, &format!("{p}.ffn_down_shexp.weight"), &[EXP_FF as u64, HIDDEN as u64]);
            }
        }
        let path = dir.join("model.gguf");
        std::fs::write(&path, b.build()).unwrap();
        path
    }

    #[test]
    fn hy4_engram_hash_matches_reference() {
        let e = Hy4EngramCfg {
            layers: vec![1],
            ngram: 3,
            heads: 2,
            head_dim: 4,
            mult: vec![11, 17, 23],
            offsets: vec![0, 10, 20, 30],
            primes: vec![7, 9, 5, 8],
            pad_id: 0,
            token_map: vec![3, 10, DEAD, 20],
            file: None,
        };
        // History `[1, 2 (DEAD), 3]`, position 2: slot 0=20, slot 1=pad(3), slot 2=10 (NOT latched to pad!).
        let got = e.rows(0, &[1, 2, 3], 2);
        let r1 = (20u64.wrapping_mul(11)) ^ (3u64.wrapping_mul(17));
        let r2 = r1 ^ (10u64.wrapping_mul(23));
        assert_eq!(
            got,
            vec![(r1 % 7) as usize, (r1 % 9 + 10) as usize, (r2 % 5 + 20) as usize, (r2 % 8 + 30) as usize]
        );
        assert!(e.is_valid(1));
        assert!(!e.is_valid(2));
    }

    #[test]
    fn hy4_hc_identity_and_read_match_reference() {
        let raw = [0.2f32, -0.5, 1.0, 0.0, 0.3, -0.2, 0.7, -1.1];
        let hcw = [0.1f32, -0.1, 0.2, 0.0, 0.05, -0.05, 0.1, -0.2, 0.5, 0.25];
        let eps = 1e-6f32;
        let mag = 2.0f32;
        let mut out = [0.0f32; 24];
        hc_eval_identity(&raw, &hcw, 1, eps, mag, &mut out);
        for i in 0..4 {
            let exp_pre = sigmoid_f32(raw[i] * 0.5 + hcw[i]) + eps;
            let exp_post = mag * sigmoid_f32(raw[4 + i] * 0.25 + hcw[4 + i]) + eps;
            assert!((out[i] - exp_pre).abs() < 1e-7);
            assert!((out[4 + i] - exp_post).abs() < 1e-7);
            for j in 0..4 {
                assert_eq!(out[8 + i + 4 * j], if i == j { 1.0 } else { 0.0 });
            }
        }
        let mut rout = [0.0f32; 24];
        let rraw = [0.4f32, -0.3, 0.0, 0.9];
        let rhcw = [0.1f32, 0.2, -0.1, 0.0, 0.7];
        hc_eval_read(&rraw, &rhcw, 1, eps, &mut rout);
        for i in 0..4 {
            assert!((rout[i] - (sigmoid_f32(rraw[i] * 0.7 + rhcw[i]) + eps)).abs() < 1e-7);
        }
        assert!(rout[4..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn hy4_interleaved_vs_neox_rope_dot_product() {
        let freqs = hy4_rope_freqs(16, 10_000.0, None);
        let q0: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37).sin()).collect();
        let k0: Vec<f32> = (0..16).map(|i| (i as f32 * 0.53).cos()).collect();
        let mut qi = q0.clone();
        let mut ki = k0.clone();
        rope_norm_with_freqs(&mut qi, 17, &freqs);
        rope_norm_with_freqs(&mut ki, 5, &freqs);
        let dot_interleaved: f32 = qi.iter().zip(&ki).map(|(a, b)| a * b).sum();

        let mut qn = q0;
        let mut kn = k0;
        interleaved_to_neox(&mut qn);
        interleaved_to_neox(&mut kn);
        for (i, &f) in freqs.iter().enumerate() {
            let (sq, cq) = ((17.0 * f).sin() as f32, (17.0 * f).cos() as f32);
            let (a, b) = (qn[i], qn[i + 8]);
            qn[i] = a * cq - b * sq;
            qn[i + 8] = a * sq + b * cq;
            let (sk, ck) = ((5.0 * f).sin() as f32, (5.0 * f).cos() as f32);
            let (a, b) = (kn[i], kn[i + 8]);
            kn[i] = a * ck - b * sk;
            kn[i + 8] = a * sk + b * ck;
        }
        let dot_neox: f32 = qn.iter().zip(&kn).map(|(a, b)| a * b).sum();
        assert!((dot_interleaved - dot_neox).abs() < 1e-6, "{dot_interleaved} vs {dot_neox}");
    }

    #[test]
    fn hy4_cpu_forward_with_external_ple_and_latent_moe() {
        let p_emb = build_synthetic_hy4_gguf("cpu-emb", false, true, true, true, true, 4);
        let p_ext = build_synthetic_hy4_gguf("cpu-ext", true, true, true, true, true, 4);
        let mut c_emb = CpuGgufBackend::load(&p_emb, TieredBudget::default()).unwrap();
        let mut c_ext = CpuGgufBackend::load(&p_ext, TieredBudget::default()).unwrap();

        // Include dead token 3 to verify valid[row] mask handling.
        let item = ForwardItem {
            seq: 1,
            tokens: vec![1, 3, 5, 7],
            start_pos: 0,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let o_emb = c_emb.forward(std::slice::from_ref(&item)).unwrap();
        let o_ext = c_ext.forward(&[item]).unwrap();
        assert_eq!(o_emb[0].len(), VOCAB);
        for (a, b) in o_emb[0].iter().zip(&o_ext[0]) {
            assert!(a.is_finite() && (a - b).abs() < 1e-6, "embedded vs ple.file mismatch: {a} vs {b}");
        }
        std::fs::remove_dir_all(p_emb.parent().unwrap()).ok();
        std::fs::remove_dir_all(p_ext.parent().unwrap()).ok();
    }
}
