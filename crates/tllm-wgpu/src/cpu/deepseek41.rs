#![allow(clippy::large_enum_variant)]
//! DeepSeek-V4.1-Flash (`deepseek41`) reference forward pass for Desktop Mode.
//!
//! Ported from llama.cpp `src/models/deepseek41.cpp` / `deepseek4.cpp`:
//!
//! * **Hyper-connections** (4 streams): per sublayer `mixes = hc_fn * rms(flat streams)` gives `pre` (sigmoid + eps),
//!   `post` (2 * sigmoid) and a 4x4 `comb` matrix normalised by 20 Sinkhorn iterations. The sublayer input collapses the
//!   streams with a `pre` that LAGS one sublayer (single-pass mHC): the first attention reads stream 0, every later
//!   attention uses the previous FFN's `pre`, every FFN uses the same layer's attention `pre`, the head uses the last
//!   FFN `pre`. After the sublayer `out[d] = post[d] * y + sum_s comb[d,s] * res[s]`.
//! * **Attention** (MQA, 64 heads x 512, K = V): low-rank Q, un-normalised per-head RoPE on the last 64 dims (NORM pair
//!   layout; compressed layers use the compress base with YaRN), sliding window of 128 raw rows, plus (ratio-2 layers)
//!   compressed rows picked by a lightning indexer. Attention sinks add one logit to the softmax. The head outputs are
//!   de-rotated, then a grouped low-rank projection (`wo_a` per group, `wo_b`) maps back to the hidden size.
//! * **Compressor** (kv-source layers): a block of 2 tokens becomes `rms(sum_t kv_t * softmax_t(score_t))`, RoPE'd at the
//!   block's first position; the indexer key is `rms(attn_k * comp)` RoPE'd likewise. Later layers re-use the latest
//!   source's rows; top-k source layers score `sum_h relu(iq_h . ik_j) * w_h`.
//! * **MoE**: `sqrt(softplus)` gating, bias-shifted selection, normalised weights, clamped SwiGLU, one shared expert.
//! * **Engram** (2 layers): hashed n-gram rows of a huge table gate a value added to every stream.
//!
//! KV layout per layer and position: `[raw kv 512]`; kv-source layers append `[comp kv 512 | comp score 512 | comp row
//! 512 | index key 128]` where the last two are only valid on the first slot of a completed block, so `truncate_seq`
//! needs no extra state.
//!
//! Limitation: the two-level candidate-block selection (`indexer.candidate_*`) only matters beyond
//! `candidate_top_k_blocks * candidate_block_size` compressed rows; longer contexts are refused.

use super::*;

#[derive(Debug, Clone)]
pub(crate) struct DsCfg {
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
    /// `(block_size, top_k_blocks)` of the two-level candidate selection.
    pub cand: Option<(usize, usize)>,
    /// Layer that picks the candidate blocks; only layers at or after it are limited by them.
    pub cand_src: usize,
}

/// Engram (n-gram hash table) metadata.
#[derive(Debug, Clone)]
pub(crate) struct EngramCfg {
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
    pub(crate) fn n_cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }
    pub(crate) fn index_of(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|&l| l == layer)
    }
    fn cid(&self, t: u32) -> i64 {
        self.token_map.get(t as usize).copied().unwrap_or(DEAD)
    }
    /// Table rows `[n_cols]` of the token at `p` of history `h` for Engram module `e` (llama.cpp `engram_hash`).
    pub(crate) fn rows(&self, e: usize, h: &[u32], p: usize) -> Vec<usize> {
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

pub(crate) struct HcW {
    pub fn_w: HostWeight,
    pub base: Vec<f32>,
    pub scale: Vec<f32>,
}

pub(crate) struct CompW {
    pub wkv: HostWeight,
    /// `None` for ratio-1 layers (a group of one row: softmax weight 1).
    pub wgate: Option<HostWeight>,
    pub norm: Vec<f32>,
    pub idx_k: HostWeight,
    pub idx_k_norm: Vec<f32>,
}

pub(crate) struct IdxW {
    pub q_b: HostWeight,
    pub proj: HostWeight,
}

pub(crate) struct EngramW {
    pub kv: HostWeight,
    pub gate: Vec<f32>,
}

pub(crate) struct Layer {
    pub attn_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    pub wq_a: HostWeight,
    pub q_a_norm: Vec<f32>,
    pub wq_b: HostWeight,
    pub wkv: HostWeight,
    pub kv_norm: Vec<f32>,
    /// `[n_head/groups * head_dim, o_lora, groups]` read as `[in, groups * o_lora]`.
    pub wo_a: HostWeight,
    pub wo_b: HostWeight,
    pub hc_attn: HcW,
    pub hc_ffn: HcW,
    pub comp: Option<CompW>,
    pub idx: Option<IdxW>,
    pub engram: Option<EngramW>,
    pub ffn_norm: Vec<f32>,
    pub(super) ffn: DesktopLayer,
}

pub(crate) struct Dsv41Model {
    pub layers: Vec<Layer>,
    pub cfg: DsCfg,
    pub engram: Option<EngramCfg>,
    pub output_norm: Vec<f32>,
    pub kv_dims: Vec<usize>,
    hist: HashMap<SeqId, Vec<u32>>,
}

fn arr_u64(g: &Gguf, k: &str) -> Vec<u64> {
    match g.arch_key(k) {
        Some(tllm_gguf::Value::Array(a)) => a.iter().filter_map(tllm_gguf::Value::as_u64).collect(),
        _ => Vec::new(),
    }
}

fn arr_i64(g: &Gguf, k: &str) -> Vec<i64> {
    match g.arch_key(k) {
        Some(tllm_gguf::Value::Array(a)) => a.iter().filter_map(|v| v.as_u64().map(|x| x as i64)).collect(),
        _ => Vec::new(),
    }
}

/// Floats per cached position of a layer (see the module doc).
pub(crate) fn kv_width(cfg: &DsCfg, il: usize) -> usize {
    cfg.head_dim + if cfg.kv_src[il] == il as i32 { 2 * cfg.head_dim + cfg.head_dim + cfg.idx_dim } else { 0 }
}
pub(crate) fn off_ckv(cfg: &DsCfg) -> usize {
    cfg.head_dim
}
pub(crate) fn off_csc(cfg: &DsCfg) -> usize {
    2 * cfg.head_dim
}
pub(crate) fn off_comp(cfg: &DsCfg) -> usize {
    3 * cfg.head_dim
}
pub(crate) fn off_ik(cfg: &DsCfg) -> usize {
    4 * cfg.head_dim
}

fn load_hc(g: &Gguf, plan: &TieredPlan, p: &str, kind: &str, hc: usize, n: usize) -> Result<HcW> {
    let fn_w = HostWeight::load(g, &format!("{p}.hc_{kind}_fn.weight"), plan)?;
    anyhow::ensure!(fn_w.n_in == hc * n && fn_w.n_out == (2 + hc) * hc, "deepseek41: bad hc_{kind}_fn shape");
    let base = load_f32_vec(g, &format!("{p}.hc_{kind}_base.weight"))?;
    let scale = load_f32_vec(g, &format!("{p}.hc_{kind}_scale.weight"))?;
    anyhow::ensure!(base.len() == (2 + hc) * hc && scale.len() == 3, "deepseek41: bad hc_{kind} base/scale");
    Ok(HcW { fn_w, base, scale })
}

impl Dsv41Model {
    pub(crate) fn load(
        g: &Gguf,
        cfg: &DesktopModelConfig,
        plan: &TieredPlan,
        next_bank_id: &mut usize,
    ) -> Result<Self> {
        let gu = |k: &str| g.arch_key(k).and_then(tllm_gguf::Value::as_u64);
        let gf = |k: &str| g.arch_key(k).and_then(tllm_gguf::Value::as_f64);
        let n = cfg.hidden;
        let n_layers = cfg.n_layers;
        let hc = gu("hyper_connection.count").context("deepseek41: hyper_connection.count")? as usize;
        anyhow::ensure!(hc == 4, "deepseek41: only 4 hyper-connection streams are supported");
        let ratios: Vec<usize> = arr_u64(g, "attention.compress_ratios").into_iter().map(|v| v as usize).collect();
        anyhow::ensure!(ratios.len() >= n_layers, "deepseek41: compress_ratios shorter than block_count");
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
            anyhow::ensure!(!((is_kv || is_idx) && ratio == 0), "deepseek41: source layer {il} has compress ratio 0");
            if is_kv {
                last_kv = il as i32;
            }
            if is_idx {
                last_idx = il as i32;
            }
            if ratio == 0 {
                continue;
            }
            anyhow::ensure!(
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
        let dcfg = DsCfg {
            hc,
            sinkhorn: gu("hyper_connection.sinkhorn_iterations").unwrap_or(20) as usize,
            hc_eps: gf("hyper_connection.epsilon").unwrap_or(1e-6) as f32,
            n_head: cfg.n_q_heads,
            head_dim: cfg.head_dim,
            rope_dim: cfg.rope_dim,
            o_groups: gu("attention.output_group_count").context("deepseek41: output_group_count")? as usize,
            o_lora: gu("attention.output_lora_rank").context("deepseek41: output_lora_rank")? as usize,
            window: gu("attention.sliding_window").context("deepseek41: sliding_window")? as usize,
            ratios,
            kv_src,
            topk_src,
            idx_heads: gu("attention.indexer.head_count").context("deepseek41: indexer.head_count")? as usize,
            idx_dim: gu("attention.indexer.key_length").context("deepseek41: indexer.key_length")? as usize,
            idx_top_k: gu("attention.indexer.top_k").context("deepseek41: indexer.top_k")? as usize,
            base: cfg.rope_base,
            comp_base: gf("attention.compress_rope_freq_base").unwrap_or(cfg.rope_base),
            yarn_factor: gf("rope.scaling.factor").unwrap_or(1.0),
            orig_ctx: gf("rope.scaling.original_context_length").unwrap_or(4096.0),
            beta_fast: gf("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            beta_slow: gf("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            cand,
            cand_src: gu("attention.indexer.candidate_source_layer").unwrap_or(0) as usize,
        };
        anyhow::ensure!(
            dcfg.head_dim == cfg.v_head_dim && dcfg.n_head.is_multiple_of(dcfg.o_groups),
            "deepseek41: bad head dims"
        );

        let ple_layers: Vec<usize> = arr_u64(g, "ple.layers").into_iter().map(|v| v as usize).collect();
        let engram = if ple_layers.is_empty() {
            None
        } else {
            let ngram = gu("ple.ngram_size").context("deepseek41: ple.ngram_size")? as usize;
            let heads = gu("ple.heads_per_ngram").context("deepseek41: ple.heads_per_ngram")? as usize;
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
                token_map: arr_i64(g, "engram.token_map"),
            };
            let ne = e.layers.len();
            anyhow::ensure!(
                ngram >= 2
                    && e.mult.len() == ne * ngram
                    && e.primes.len() == ne * e.n_cols()
                    && e.offsets.len() == ne * e.n_cols()
                    && e.primes.iter().all(|&p| p >= 2)
                    && e.pad_id < e.token_map.len(),
                "deepseek41: engram metadata is inconsistent"
            );
            anyhow::ensure!(
                g.has_tensor("per_layer_token_embd.weight"),
                "deepseek41: the Engram table `per_layer_token_embd.weight` is missing (link the Engram GGUF next to the model)"
            );
            Some(e)
        };

        let mut layers = Vec::with_capacity(n_layers);
        let mut kv_dims = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let p = format!("blk.{il}");
            let wo_a = {
                let t = g.tensor(&format!("{p}.attn_output_a.weight"))?;
                let mut w = HostWeight::load(g, &format!("{p}.attn_output_a.weight"), plan)?;
                w.n_out = t.dims.iter().skip(1).map(|&d| d as usize).product();
                w
            };
            let comp = if dcfg.kv_src[il] == il as i32 {
                Some(CompW {
                    wkv: HostWeight::load(g, &format!("{p}.attn_compressor_kv.weight"), plan)?,
                    wgate: if dcfg.ratios[il] > 1 {
                        Some(HostWeight::load(g, &format!("{p}.attn_compressor_gate.weight"), plan)?)
                    } else {
                        None
                    },
                    norm: load_f32_vec(g, &format!("{p}.attn_compressor_norm.weight"))?,
                    idx_k: HostWeight::load(g, &format!("{p}.indexer.attn_k.weight"), plan)?,
                    idx_k_norm: load_f32_vec(g, &format!("{p}.indexer.k_norm.weight"))?,
                })
            } else {
                None
            };
            let idx = if dcfg.topk_src[il] == il as i32 {
                Some(IdxW {
                    q_b: HostWeight::load(g, &format!("{p}.indexer.attn_q_b.weight"), plan)?,
                    proj: HostWeight::load(g, &format!("{p}.indexer.proj.weight"), plan)?,
                })
            } else {
                None
            };
            let engram_w = if engram.as_ref().is_some_and(|e| e.index_of(il).is_some()) {
                let gate = load_f32_vec(g, &format!("{p}.engram_gate.weight"))?;
                anyhow::ensure!(gate.len() == hc * n, "deepseek41: bad engram_gate shape");
                Some(EngramW { kv: HostWeight::load(g, &format!("{p}.engram_kv.weight"), plan)?, gate })
            } else {
                None
            };
            let ffn = load_moe(g, plan, &p, il, next_bank_id)?;
            layers.push(Layer {
                attn_norm: load_f32_vec(g, &format!("{p}.attn_norm.weight"))?,
                sinks: load_f32_vec(g, &format!("{p}.attn_sinks.weight"))?,
                wq_a: HostWeight::load(g, &format!("{p}.attn_q_a.weight"), plan)?,
                q_a_norm: load_f32_vec(g, &format!("{p}.attn_q_a_norm.weight"))?,
                wq_b: HostWeight::load(g, &format!("{p}.attn_q_b.weight"), plan)?,
                wkv: HostWeight::load(g, &format!("{p}.attn_kv.weight"), plan)?,
                kv_norm: load_f32_vec(g, &format!("{p}.attn_kv_a_norm.weight"))?,
                wo_a,
                wo_b: HostWeight::load(g, &format!("{p}.attn_output_b.weight"), plan)?,
                hc_attn: load_hc(g, plan, &p, "attn", hc, n)?,
                hc_ffn: load_hc(g, plan, &p, "ffn", hc, n)?,
                comp,
                idx,
                engram: engram_w,
                ffn_norm: load_f32_vec(g, &format!("{p}.ffn_norm.weight"))?,
                ffn,
            });
            kv_dims.push(kv_width(&dcfg, il));
        }
        let output_norm = load_f32_vec(g, "output_norm.weight")?;
        Ok(Self { layers, cfg: dcfg, engram, output_norm, kv_dims, hist: HashMap::new() })
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.hist.remove(&seq);
    }
}

fn load_moe(g: &Gguf, plan: &TieredPlan, p: &str, i: usize, next_bank_id: &mut usize) -> Result<DesktopLayer> {
    let router = HostWeight::load(g, &format!("{p}.ffn_gate_inp.weight"), plan)?;
    let router_bias = load_f32_vec(g, &format!("{p}.exp_probs_b.bias"))?;
    let mut bank = |name: &str| -> Result<HostExpertBank> {
        let bid = *next_bank_id;
        *next_bank_id += 1;
        HostExpertBank::load(g, name, bid, plan.vram_experts_for(name, i), plan.ram_experts_for(name, i))
    };
    let gate_exps = Some(bank(&format!("{p}.ffn_gate_exps.weight"))?);
    let up_exps = bank(&format!("{p}.ffn_up_exps.weight"))?;
    let down_exps = bank(&format!("{p}.ffn_down_exps.weight"))?;
    let n_experts = up_exps.n_experts;
    let shared = Some((
        Some(HostWeight::load(g, &format!("{p}.ffn_gate_shexp.weight"), plan)?),
        HostWeight::load(g, &format!("{p}.ffn_up_shexp.weight"), plan)?,
        HostWeight::load(g, &format!("{p}.ffn_down_shexp.weight"), plan)?,
        None,
    ));
    Ok(DesktopLayer {
        has_pre_attn_norm: false,
        attn_norm_w: Vec::new(),
        attn_norm_b: None,
        mixer: MixerProj::None,
        post_attn_norm_w: None,
        post_attn_norm_b: None,
        ffn_norm_w: None,
        ffn_norm_b: None,
        ffn: FfnProj::Moe { router, router_bias: Some(router_bias), n_experts, gate_exps, up_exps, down_exps, shared },
        post_ffn_norm_w: None,
        post_ffn_norm_b: None,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------------------------------------------

/// `x * rsqrt(mean(x^2) + eps) * w` (`w = None`: unit weight).
pub(crate) fn rms(v: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ms = v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => v.iter_mut().zip(w).for_each(|(x, &w)| *x *= inv * w),
        None => v.iter_mut().for_each(|x| *x *= inv),
    }
}

/// YaRN-corrected RoPE pair angles of one frequency regime (`ggml_rope_ext`, NORM layout, `mscale == 1`).
#[derive(Debug, Clone)]
pub(crate) struct RopeTab {
    pub freqs: Vec<f64>,
}

impl RopeTab {
    /// `yarn = Some((factor, orig_ctx, beta_fast, beta_slow))` for the compressed layers.
    pub(crate) fn new(n_dims: usize, base: f64, yarn: Option<(f64, f64, f64, f64)>) -> Self {
        let half = n_dims / 2;
        let mut freqs: Vec<f64> = (0..half).map(|i| base.powf(-(2.0 * i as f64) / n_dims as f64)).collect();
        if let Some((factor, orig, bf, bs)) = yarn {
            let corr =
                |n_rot: f64| n_dims as f64 * (orig / (n_rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
            let low = corr(bf).floor().max(0.0);
            let high = corr(bs).ceil().min(n_dims as f64 - 1.0);
            let fs = 1.0 / factor;
            for (i, f) in freqs.iter_mut().enumerate() {
                let y = (i as f64 - low) / (high - low).max(0.001);
                let ramp_mix = 1.0 - y.clamp(0.0, 1.0);
                // theta = interp * (1 - mix) + extrap * mix, with interp = freq_scale * extrap.
                *f = *f * fs * (1.0 - ramp_mix) + *f * ramp_mix;
            }
        }
        Self { freqs }
    }

    /// Rotates `v[off..off + n_dims]` in NORM pair layout at `pos` (`inverse`: by the negative angle).
    pub(crate) fn apply(&self, v: &mut [f32], off: usize, pos: usize, inverse: bool) {
        for (i, &f) in self.freqs.iter().enumerate() {
            let ang = pos as f64 * f;
            let (mut s, c) = (ang.sin() as f32, ang.cos() as f32);
            if inverse {
                s = -s;
            }
            let (x0, x1) = (v[off + 2 * i], v[off + 2 * i + 1]);
            v[off + 2 * i] = x0 * c - x1 * s;
            v[off + 2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

pub(crate) fn rope_tabs(c: &DsCfg) -> (RopeTab, RopeTab) {
    (
        RopeTab::new(c.rope_dim, c.base, None),
        RopeTab::new(c.rope_dim, c.comp_base, Some((c.yarn_factor, c.orig_ctx, c.beta_fast, c.beta_slow))),
    )
}

/// Sinkhorn-normalised `comb[dst + hc * src]` from the raw mixes (`hc*hc` values).
pub(crate) fn sinkhorn(raw: &[f32], hc: usize, iters: usize, eps: f32) -> Vec<f32> {
    let mut c = raw.to_vec();
    // softmax over dst (ne0) for every src.
    for src in 0..hc {
        let col = &mut c[src * hc..(src + 1) * hc];
        let mx = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in col.iter_mut() {
            *v = (*v - mx).exp();
            sum += *v;
        }
        for v in col.iter_mut() {
            *v = *v / sum + eps;
        }
    }
    let norm_dst_sums = |c: &mut [f32]| {
        // divide c[dst, src] by (sum over src) + eps, per dst.
        for dst in 0..hc {
            let s: f32 = (0..hc).map(|src| c[dst + hc * src]).sum::<f32>() + eps;
            for src in 0..hc {
                c[dst + hc * src] /= s;
            }
        }
    };
    let norm_src_sums = |c: &mut [f32]| {
        for src in 0..hc {
            let s: f32 = (0..hc).map(|dst| c[dst + hc * src]).sum::<f32>() + eps;
            for dst in 0..hc {
                c[dst + hc * src] /= s;
            }
        }
    };
    norm_dst_sums(&mut c);
    for _ in 1..iters {
        norm_src_sums(&mut c);
        norm_dst_sums(&mut c);
    }
    c
}

/// `(pre, post, comb)` of one token from its 24 raw mixes.
pub(crate) fn hc_split(mixes: &[f32], w: &HcW, hc: usize, iters: usize, eps: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let pre: Vec<f32> = (0..hc).map(|i| sigmoid_f32(mixes[i] * w.scale[0] + w.base[i]) + eps).collect();
    let post: Vec<f32> = (0..hc).map(|i| 2.0 * sigmoid_f32(mixes[hc + i] * w.scale[1] + w.base[hc + i])).collect();
    let raw: Vec<f32> = (0..hc * hc).map(|i| mixes[2 * hc + i] * w.scale[2] + w.base[2 * hc + i]).collect();
    (pre, post, sinkhorn(&raw, hc, iters, eps))
}

pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------------------------------------------

struct Mix {
    pre: Vec<f32>,
    post: Vec<f32>,
    comb: Vec<f32>,
}

impl CpuGgufBackend {
    /// Mixes of every token of `res [t_n][hc * n]`.
    fn ds_mixes(&self, accel: &dyn ComputeAccel, d: &DsCfg, w: &HcW, res: &[f32], t_n: usize) -> Result<Vec<Mix>> {
        let n = self.cfg.hidden;
        let hc_dim = d.hc * n;
        let eps = self.cfg.eps;
        let mut flat = res.to_vec();
        for t in 0..t_n {
            rms(&mut flat[t * hc_dim..(t + 1) * hc_dim], None, eps);
        }
        let mm = w.fn_w.matmul(&self.gguf, accel, &flat, t_n, self.n_threads)?;
        let mixw = (2 + d.hc) * d.hc;
        Ok((0..t_n)
            .map(|t| {
                let (pre, post, comb) = hc_split(&mm[t * mixw..(t + 1) * mixw], w, d.hc, d.sinkhorn, d.hc_eps);
                Mix { pre, post, comb }
            })
            .collect())
    }

    fn ds_hc_pre(res: &[f32], pre: &[Vec<f32>], hc: usize, n: usize, t_n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t_n * n];
        for t in 0..t_n {
            for s in 0..hc {
                let w = pre[t][s];
                for dd in 0..n {
                    out[t * n + dd] += res[t * hc * n + s * n + dd] * w;
                }
            }
        }
        out
    }

    fn ds_hc_post(x: &[f32], residual: &[f32], mix: &[Mix], hc: usize, n: usize, t_n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t_n * hc * n];
        for t in 0..t_n {
            for dst in 0..hc {
                for dd in 0..n {
                    let mut acc = x[t * n + dd] * mix[t].post[dst];
                    for src in 0..hc {
                        acc += residual[t * hc * n + src * n + dd] * mix[t].comb[dst + hc * src];
                    }
                    out[t * hc * n + dst * n + dd] = acc;
                }
            }
        }
        out
    }

    fn ds_engram_embed(&self, m: &Dsv41Model, rows: &[Vec<usize>]) -> Result<Vec<f32>> {
        let ec = m.engram.as_ref().context("deepseek41: no Engram")?;
        let t = self.gguf.tensor("per_layer_token_embd.weight")?;
        let data = self.gguf.tensor_bytes(t)?;
        let row_bytes = t.ty.bytes_for(ec.head_dim as u64);
        let mut out = vec![0.0f32; rows.len() * ec.n_cols() * ec.head_dim];
        for (ti, rs) in rows.iter().enumerate() {
            for (h, &r) in rs.iter().enumerate() {
                let o = (ti * ec.n_cols() + h) * ec.head_dim;
                let src = data
                    .get(r * row_bytes..(r + 1) * row_bytes)
                    .with_context(|| format!("Engram row {r} out of range"))?;
                dequant_gguf_row(t.ty, src, &mut out[o..o + ec.head_dim])?;
            }
        }
        Ok(out)
    }

    /// Engram rows `[module][t_n][n_cols]`; keeps the per-sequence history in step with `start`.
    pub(crate) fn ds_engram_rows(
        m: &mut Dsv41Model,
        seq: SeqId,
        tokens: &[u32],
        start: usize,
    ) -> Option<Vec<Vec<Vec<usize>>>> {
        let ec = m.engram.clone()?;
        let h = m.hist.entry(seq).or_default();
        h.truncate(start);
        h.resize(start, 0);
        h.extend_from_slice(tokens);
        Some((0..ec.layers.len()).map(|e| (0..tokens.len()).map(|ti| ec.rows(e, h, start + ti)).collect()).collect())
    }

    fn ds_engram_apply(
        &self,
        accel: &dyn ComputeAccel,
        d: &DsCfg,
        w: &EngramW,
        rows_emb: &[f32],
        res: &mut [f32],
        t_n: usize,
    ) -> Result<()> {
        let (hc, n) = (d.hc, self.cfg.hidden);
        let eps = self.cfg.eps;
        let kv = w.kv.matmul(&self.gguf, accel, rows_emb, t_n, self.n_threads)?;
        let stride = (hc + 1) * n;
        for t in 0..t_n {
            let kvt = &kv[t * stride..(t + 1) * stride];
            let value = &kvt[hc * n..(hc + 1) * n];
            for s in 0..hc {
                let mut key = kvt[s * n..(s + 1) * n].to_vec();
                rms(&mut key, None, eps);
                let mut xs = res[t * hc * n + s * n..t * hc * n + (s + 1) * n].to_vec();
                rms(&mut xs, None, eps);
                let dot = (0..n).map(|i| xs[i] * key[i] * w.gate[s * n + i]).sum::<f32>() / (n as f32).sqrt();
                let mag = dot.abs().max(1e-6).sqrt();
                let sign = if dot >= 0.0 { 1.0 } else { -1.0 };
                let gate = sigmoid_f32(mag * sign);
                for i in 0..n {
                    res[t * hc * n + s * n + i] += value[i] * gate;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ds_attention(
        &self,
        m: &Dsv41Model,
        il: usize,
        cache: &mut SeqState,
        accel: &dyn ComputeAccel,
        cur: &[f32],
        t_n: usize,
        start: usize,
        topk: &mut HashMap<usize, Vec<Vec<usize>>>,
    ) -> Result<Vec<f32>> {
        let d = &m.cfg;
        let layer = &m.layers[il];
        let eps = self.cfg.eps;
        let (hd, nh, rd) = (d.head_dim, d.n_head, d.rope_dim);
        let nope = hd - rd;
        let ratio = d.ratios[il];
        let (rope0, rope1) = rope_tabs(d);
        let rope = if ratio != 0 { &rope1 } else { &rope0 };
        let kvw = kv_width(d, il);

        // Queries.
        let mut qr = layer.wq_a.matmul(&self.gguf, accel, cur, t_n, self.n_threads)?;
        let qa_dim = layer.wq_a.n_out;
        for t in 0..t_n {
            rms(&mut qr[t * qa_dim..(t + 1) * qa_dim], Some(&layer.q_a_norm), eps);
        }
        let mut q = layer.wq_b.matmul(&self.gguf, accel, &qr, t_n, self.n_threads)?;
        for t in 0..t_n {
            for h in 0..nh {
                rope.apply(&mut q[(t * nh + h) * hd..(t * nh + h + 1) * hd], nope, start + t, false);
            }
        }
        // Raw KV (K = V), stored RoPE'd.
        let mut kv = layer.wkv.matmul(&self.gguf, accel, cur, t_n, self.n_threads)?;
        for t in 0..t_n {
            let row = &mut kv[t * hd..(t + 1) * hd];
            rms(row, Some(&layer.kv_norm), eps);
            rope.apply(row, nope, start + t, false);
            let pos = start + t;
            cache.k[il][pos * kvw..pos * kvw + hd].copy_from_slice(row);
        }

        // Compressor: per-token state, block rows on odd positions.
        if let Some(c) = &layer.comp {
            let ckv = c.wkv.matmul(&self.gguf, accel, cur, t_n, self.n_threads)?;
            let csc = match &c.wgate {
                Some(w) => w.matmul(&self.gguf, accel, cur, t_n, self.n_threads)?,
                None => vec![0.0f32; t_n * hd],
            };
            for t in 0..t_n {
                let pos = start + t;
                let row = &mut cache.k[il][pos * kvw..(pos + 1) * kvw];
                row[off_ckv(d)..off_ckv(d) + hd].copy_from_slice(&ckv[t * hd..(t + 1) * hd]);
                row[off_csc(d)..off_csc(d) + hd].copy_from_slice(&csc[t * hd..(t + 1) * hd]);
                if pos % ratio == ratio - 1 {
                    let b0 = pos + 1 - ratio;
                    let mut comp = vec![0.0f32; hd];
                    for dd in 0..hd {
                        let sc: Vec<f32> = (0..ratio).map(|j| cache.k[il][(b0 + j) * kvw + off_csc(d) + dd]).collect();
                        let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let es: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                        let den: f32 = es.iter().sum();
                        comp[dd] = (0..ratio)
                            .map(|j| cache.k[il][(b0 + j) * kvw + off_ckv(d) + dd] * es[j] / den)
                            .sum::<f32>();
                    }
                    rms(&mut comp, Some(&c.norm), eps);
                    let mut ik = c.idx_k.matmul(&self.gguf, accel, &comp, 1, self.n_threads)?;
                    rms(&mut ik, Some(&c.idx_k_norm), eps);
                    rope.apply(&mut ik, d.idx_dim - rd, b0, false);
                    rope.apply(&mut comp, nope, b0, false);
                    let slot = &mut cache.k[il][b0 * kvw..(b0 + 1) * kvw];
                    slot[off_comp(d)..off_comp(d) + hd].copy_from_slice(&comp);
                    slot[off_ik(d)..off_ik(d) + d.idx_dim].copy_from_slice(&ik);
                }
            }
        }

        // Indexer top-k for this layer's source group.
        if ratio != 0 {
            let src = d.kv_src[il] as usize;
            let kvw_src = kv_width(d, src);
            if let Some(ix) = &layer.idx {
                let iq_dim = d.idx_heads * d.idx_dim;
                let mut iq = ix.q_b.matmul(&self.gguf, accel, &qr, t_n, self.n_threads)?;
                let iw = ix.proj.matmul(&self.gguf, accel, cur, t_n, self.n_threads)?;
                let wscale = 1.0 / ((d.idx_dim * d.idx_heads) as f32).sqrt();
                let mut per_tok = Vec::with_capacity(t_n);
                for t in 0..t_n {
                    let p = start + t;
                    let n_vis = (p + 1).checked_div(ratio).unwrap_or(0);
                    if let Some((bs, kb)) = d.cand.filter(|_| il >= d.cand_src) {
                        anyhow::ensure!(
                            n_vis <= bs * kb,
                            "deepseek41: context exceeds the candidate-block limit ({} rows)",
                            bs * kb
                        );
                    }
                    if n_vis <= d.idx_top_k {
                        per_tok.push((0..n_vis).collect::<Vec<_>>());
                        continue;
                    }
                    for h in 0..d.idx_heads {
                        rope.apply(
                            &mut iq[t * iq_dim + h * d.idx_dim..t * iq_dim + (h + 1) * d.idx_dim],
                            d.idx_dim - rd,
                            p,
                            false,
                        );
                    }
                    let mut scored: Vec<(f32, usize)> = (0..n_vis)
                        .map(|j| {
                            let ik = &cache.k[src][j * ratio * kvw_src + off_ik(d)..][..d.idx_dim];
                            let mut sc = 0.0f32;
                            for h in 0..d.idx_heads {
                                let dot: f32 = iq[t * iq_dim + h * d.idx_dim..t * iq_dim + (h + 1) * d.idx_dim]
                                    .iter()
                                    .zip(ik)
                                    .map(|(a, b)| a * b)
                                    .sum();
                                sc += dot.max(0.0) * iw[t * d.idx_heads + h] * wscale;
                            }
                            (sc, j)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    let mut sel: Vec<usize> = scored.iter().take(d.idx_top_k).map(|x| x.1).collect();
                    sel.sort_unstable();
                    per_tok.push(sel);
                }
                topk.insert(il, per_tok);
            }
        }

        // Attention.
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; t_n * nh * hd];
        let src = if ratio != 0 { d.kv_src[il] as usize } else { il };
        let kvw_src = kv_width(d, src);
        let sel_all = if ratio != 0 {
            Some(topk.get(&(d.topk_src[il] as usize)).context("deepseek41: missing top-k")?)
        } else {
            None
        };
        for t in 0..t_n {
            let p = start + t;
            let lo = (p + 1).saturating_sub(d.window);
            let comp_rows: &[usize] = match sel_all {
                Some(s) => &s[t],
                None => &[],
            };
            let n_keys = (p + 1 - lo) + comp_rows.len();
            for h in 0..nh {
                let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let key_at = |i: usize| -> &[f32] {
                    if i < p + 1 - lo {
                        &cache.k[il][(lo + i) * kvw..][..hd]
                    } else {
                        &cache.k[src][comp_rows[i - (p + 1 - lo)] * ratio * kvw_src + off_comp(d)..][..hd]
                    }
                };
                let mut sc: Vec<f32> =
                    (0..n_keys).map(|i| qh.iter().zip(key_at(i)).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let sink = layer.sinks[h];
                let mx = sc.iter().copied().fold(sink, f32::max);
                let mut den = (sink - mx).exp();
                for s in &mut sc {
                    *s = (*s - mx).exp();
                    den += *s;
                }
                let dst = &mut out[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                for (i, &s) in sc.iter().enumerate() {
                    let w = s / den;
                    for (o, &v) in dst.iter_mut().zip(key_at(i)) {
                        *o += w * v;
                    }
                }
                rope.apply(dst, nope, p, true);
            }
        }

        // Grouped low-rank output projection.
        let g = d.o_groups;
        let hpg = nh / g;
        let in_g = hpg * hd;
        let mut oa = vec![0.0f32; t_n * g * d.o_lora];
        for gi in 0..g {
            let mut xg = vec![0.0f32; t_n * in_g];
            for t in 0..t_n {
                xg[t * in_g..(t + 1) * in_g]
                    .copy_from_slice(&out[(t * nh + gi * hpg) * hd..(t * nh + gi * hpg) * hd + in_g]);
            }
            // The whole `[in, groups * o_lora]` matrix is applied and group `gi`'s slice kept (reference path only).
            let y = layer.wo_a.matmul(&self.gguf, accel, &xg, t_n, self.n_threads)?;
            for t in 0..t_n {
                oa[t * g * d.o_lora + gi * d.o_lora..t * g * d.o_lora + (gi + 1) * d.o_lora]
                    .copy_from_slice(&y[t * g * d.o_lora + gi * d.o_lora..t * g * d.o_lora + (gi + 1) * d.o_lora]);
            }
        }
        layer.wo_b.matmul(&self.gguf, accel, &oa, t_n, self.n_threads)
    }

    pub(crate) fn forward_deepseek41(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let mut m = self.dsv41.take().context("missing Dsv41Model")?;
        let n_layers = m.layers.len();
        let mut cache =
            self.kv_caches.remove(&it.seq).unwrap_or_else(|| SeqState::new(n_layers, &self.initial_recurrent));
        let r = self.ds_forward_inner(&mut m, &mut cache, it, accel, all_logits);
        self.kv_caches.insert(it.seq, cache);
        self.dsv41 = Some(m);
        r
    }

    fn ds_forward_inner(
        &self,
        m: &mut Dsv41Model,
        cache: &mut SeqState,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let t_n = it.tokens.len();
        let n = self.cfg.hidden;
        let hc = m.cfg.hc;
        let start = it.start_pos;
        let eps = self.cfg.eps;
        if cache.len > start {
            cache.truncate(start, &self.kv_dims, false, &self.initial_recurrent);
        }
        let target = start + t_n;
        for (l, &kvd) in self.kv_dims.iter().enumerate() {
            if cache.k[l].len() < target * kvd {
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
        let mut res = vec![0.0f32; t_n * hc * n];
        for t in 0..t_n {
            for s in 0..hc {
                res[t * hc * n + s * n..t * hc * n + (s + 1) * n].copy_from_slice(&x[t * n..(t + 1) * n]);
            }
        }
        let engram_rows = Self::ds_engram_rows(m, it.seq, &it.tokens, start);
        let mut topk: HashMap<usize, Vec<Vec<usize>>> = HashMap::new();
        let mut pre_prev: Option<Vec<Vec<f32>>> = None;
        let d = m.cfg.clone();
        let trace = std::env::var_os("TLLM_DS_TRACE").is_some();
        for il in 0..m.layers.len() {
            let layer = &m.layers[il];
            if let (Some(ew), Some(ec), Some(rows)) = (&layer.engram, &m.engram, &engram_rows) {
                let e = ec.index_of(il).unwrap();
                let emb = self.ds_engram_embed(m, &rows[e])?;
                self.ds_engram_apply(accel, &d, ew, &emb, &mut res, t_n)?;
            }
            let residual = res.clone();
            let attn_mix = self.ds_mixes(accel, &d, &layer.hc_attn, &res, t_n)?;
            let mut cur = match &pre_prev {
                Some(pp) => Self::ds_hc_pre(&res, pp, hc, n, t_n),
                None => {
                    let mut c = vec![0.0f32; t_n * n];
                    for t in 0..t_n {
                        c[t * n..(t + 1) * n].copy_from_slice(&res[t * hc * n..t * hc * n + n]);
                    }
                    c
                }
            };
            for t in 0..t_n {
                rms(&mut cur[t * n..(t + 1) * n], Some(&layer.attn_norm), eps);
            }
            let att = self.ds_attention(m, il, cache, accel, &cur, t_n, start, &mut topk)?;
            res = Self::ds_hc_post(&att, &residual, &attn_mix, hc, n, t_n);
            let residual = res.clone();
            let ffn_mix = self.ds_mixes(accel, &d, &layer.hc_ffn, &res, t_n)?;
            let attn_pre: Vec<Vec<f32>> = attn_mix.iter().map(|x| x.pre.clone()).collect();
            let mut cur = Self::ds_hc_pre(&res, &attn_pre, hc, n, t_n);
            for t in 0..t_n {
                rms(&mut cur[t * n..(t + 1) * n], Some(&layer.ffn_norm), eps);
            }
            let y = self.run_ffn(&layer.ffn, accel, &cur, t_n)?;
            pre_prev = Some(ffn_mix.iter().map(|x| x.pre.clone()).collect());
            res = Self::ds_hc_post(&y, &residual, &ffn_mix, hc, n, t_n);
            if trace {
                let sum = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>();
                eprintln!("[ds] l_out-{il} sum={:.4} attn_sum={:.4}", sum(&res), sum(&att));
            }
        }
        cache.len = target;
        if !it.need_logits {
            return Ok((vec![], None));
        }
        let rows: Vec<usize> = if all_logits { (0..t_n).collect() } else { vec![t_n - 1] };
        let pp = pre_prev.context("deepseek41: no layers")?;
        let mut sel = Vec::with_capacity(rows.len() * hc * n);
        let mut sel_pre = Vec::with_capacity(rows.len());
        for &r in &rows {
            sel.extend_from_slice(&res[r * hc * n..(r + 1) * hc * n]);
            sel_pre.push(pp[r].clone());
        }
        let mut head = Self::ds_hc_pre(&sel, &sel_pre, hc, n, rows.len());
        for r in 0..rows.len() {
            rms(&mut head[r * n..(r + 1) * n], Some(&m.output_norm), eps);
        }
        let flat = self.score_lm_head(accel, &head, rows.len())?;
        let vocab = self.cfg.vocab;
        Ok((flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect(), None))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GPU graph description
// ---------------------------------------------------------------------------------------------------------------

fn wref(w: &HostWeight) -> InkWRef {
    InkWRef { name: w.name.clone(), n_in: w.n_in, n_out: w.n_out }
}

pub(crate) struct DsHcD {
    pub fn_w: InkWRef,
    /// `base[24] | scale[3]`.
    pub hcw: Vec<f32>,
}

pub(crate) struct DsCompD {
    pub wkv: InkWRef,
    pub wgate: Option<InkWRef>,
    pub norm: Vec<f32>,
    pub idx_k: InkWRef,
    pub idx_k_norm: Vec<f32>,
}

pub(crate) struct DsMoeD {
    pub router: InkWRef,
    pub bias: Vec<f32>,
    pub gate: String,
    pub up: String,
    pub down: String,
    pub n_ff: usize,
    pub n_experts: usize,
    pub shared: Option<(InkWRef, InkWRef, InkWRef)>,
}

pub(crate) struct DsLayerD {
    pub attn_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    pub wq_a: InkWRef,
    pub q_a_norm: Vec<f32>,
    pub wq_b: InkWRef,
    pub wkv: InkWRef,
    pub kv_norm: Vec<f32>,
    pub wo_a: InkWRef,
    pub wo_b: InkWRef,
    pub hc_attn: DsHcD,
    pub hc_ffn: DsHcD,
    pub comp: Option<DsCompD>,
    pub idx: Option<(InkWRef, InkWRef)>,
    pub engram: Option<(InkWRef, Vec<f32>)>,
    pub ffn_norm: Vec<f32>,
    pub moe: DsMoeD,
}

pub(crate) struct DsDesc {
    pub layers: Vec<DsLayerD>,
    pub cfg: DsCfg,
    pub engram: Option<EngramCfg>,
    pub output_norm: Vec<f32>,
    pub lm_head: InkWRef,
    pub hidden: usize,
    pub eps: f32,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub max_context: usize,
    pub n_used: usize,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub swiglu_clamp: f32,
}

impl CpuGgufBackend {
    pub(crate) fn ds_desc(&self) -> Option<DsDesc> {
        let m = self.dsv41.as_ref()?;
        let cfg = &self.cfg;
        let mut layers = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            let FfnProj::Moe { router, router_bias, n_experts, gate_exps, up_exps, down_exps, shared } = &l.ffn.ffn
            else {
                return None;
            };
            let shared = match shared {
                Some((Some(g), u, d, None)) => Some((wref(g), wref(u), wref(d))),
                None => None,
                _ => return None,
            };
            let hc_of =
                |h: &HcW| DsHcD { fn_w: wref(&h.fn_w), hcw: h.base.iter().chain(h.scale.iter()).copied().collect() };
            layers.push(DsLayerD {
                attn_norm: l.attn_norm.clone(),
                sinks: l.sinks.clone(),
                wq_a: wref(&l.wq_a),
                q_a_norm: l.q_a_norm.clone(),
                wq_b: wref(&l.wq_b),
                wkv: wref(&l.wkv),
                kv_norm: l.kv_norm.clone(),
                wo_a: wref(&l.wo_a),
                wo_b: wref(&l.wo_b),
                hc_attn: hc_of(&l.hc_attn),
                hc_ffn: hc_of(&l.hc_ffn),
                comp: l.comp.as_ref().map(|c| DsCompD {
                    wkv: wref(&c.wkv),
                    wgate: c.wgate.as_ref().map(wref),
                    norm: c.norm.clone(),
                    idx_k: wref(&c.idx_k),
                    idx_k_norm: c.idx_k_norm.clone(),
                }),
                idx: l.idx.as_ref().map(|i| (wref(&i.q_b), wref(&i.proj))),
                engram: l.engram.as_ref().map(|e| (wref(&e.kv), e.gate.clone())),
                ffn_norm: l.ffn_norm.clone(),
                moe: DsMoeD {
                    router: wref(router),
                    bias: router_bias.clone()?,
                    gate: gate_exps.as_ref()?.name.clone(),
                    up: up_exps.name.clone(),
                    down: down_exps.name.clone(),
                    n_ff: down_exps.n_in,
                    n_experts: *n_experts,
                    shared,
                },
            });
        }
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        Some(DsDesc {
            layers,
            cfg: m.cfg.clone(),
            engram: m.engram.clone(),
            output_norm: m.output_norm.clone(),
            lm_head: wref(lm),
            hidden: cfg.hidden,
            eps: cfg.eps,
            vocab: cfg.vocab,
            vocab_unpadded: cfg.vocab_unpadded,
            max_context: cfg.max_context,
            n_used: cfg.n_experts_used,
            norm_weights: cfg.moe_norm_weights,
            weights_scale: cfg.expert_weights_scale,
            swiglu_clamp: cfg.swiglu_clamp,
        })
    }

    /// Host side of one GPU batch: raw token embeddings (overrides applied) and, per Engram module, the dequantised
    /// table rows `[t][n_cols * head_dim]`. Keeps the per-sequence n-gram history in step with `start_pos`.
    pub(crate) fn ds_prepare(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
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
        let mut m = self.dsv41.take().context("missing Dsv41Model")?;
        let rows = Self::ds_engram_rows(&mut m, seq, tokens, start_pos);
        let emb: Result<Vec<Vec<f32>>> = match rows {
            Some(r) => r.iter().map(|module| self.ds_engram_embed(&m, module)).collect(),
            None => Ok(Vec::new()),
        };
        self.dsv41 = Some(m);
        Ok((x, emb?))
    }
}

/// RoPE frequencies of the plain (window-only layers) and YaRN (compressed layers) tables.
pub(crate) fn ds_rope_freqs(c: &DsCfg) -> (Vec<f64>, Vec<f64>) {
    let (a, b) = rope_tabs(c);
    (a.freqs, b.freqs)
}
