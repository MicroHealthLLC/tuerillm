#![allow(clippy::large_enum_variant)]
//! Qwen4-35B-A3B (`qwen4exp`) reference forward pass for Desktop Mode.
//!
//! Ported from llama.cpp PR #33626 (`src/models/qwen4exp.cpp`) and the transformers `qwen4_moe` reference:
//!
//! * **Hyper-connections**: the residual is `hc` (4) parallel streams `[hc, n_embd]`. Before every token mixer and
//!   before every MoE a low-rank mixer (`hc_*_norm` grouped RMSNorm, `hc_*_down_inject`, `hc_*_up`) collapses the
//!   streams into one `[n_embd]` input (mean over streams of `norm(x_s) * sigmoid(gate_s)`) and emits `hc` scatter
//!   weights; after the block every stream adds `block_out * 2 * sigmoid(inject_s)`. The final mixer
//!   (`output_hc_*`) replaces the output norm.
//! * **Gated DeltaNet** (30 of 40 layers): the Qwen3.5 recurrence with merged `attn_qkv_gate` / `ssm_beta_alpha`
//!   weights, *tiled* V-head order (`k_head = v_head % n_k_heads`) and a **sigmoid** (not SiLU) output gate.
//! * **QSA attention** (10 layers): gated GQA attention (`attn_q` packs `[q | gate]` per head) whose key set is picked
//!   by an indexer: keys are mean-pooled in blocks of `compress_ratio`, normalised and RoPE'd at the block start; a
//!   token scores the complete blocks with `sum_h relu(q_h . k_blk) / sqrt(d)`, keeps the top `top_k / ratio` blocks and
//!   always keeps the tokens of its own unfinished block.
//! * **PLE** (one layer): a hashed n-gram embedding (16 rows of 128 from a 160M-row table read per token, never
//!   matmul'd) gates a value and adds a dilated depthwise conv into the residual streams.
//!
//! KV layout: an attention layer stores per token the K row `[k (n_kv*hd) | raw indexer key (idx_dim)]` and the V row
//! `[v | 0]`, so `truncate_seq` needs no extra state. The PLE conv history lives at the tail of that layer's
//! `delta_s` (so it is snapshotted with the recurrent state).

use super::*;

/// n-gram PLE hyper-parameters (`qwen4exp.ple.*`).
#[derive(Debug, Clone)]
pub(crate) struct PleCfg {
    pub layer: usize,
    pub ngram: usize,
    pub per_gram: usize,
    pub conv_k: usize,
    pub eos: u32,
    pub img: u32,
    pub head_dim: usize,
    pub mult: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocab: Vec<u64>,
}

impl PleCfg {
    pub(crate) fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.per_gram
    }
    /// Rows of the n-gram table the token at the end of `ctx` (`ctx[0]` = the token, then predecessors) reads.
    pub(crate) fn rows(&self, ctx: &[u64]) -> Vec<usize> {
        let mut out = vec![0usize; self.n_heads()];
        for n in 2..=self.ngram {
            let mut mixed = ctx[0].wrapping_mul(self.mult[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.mult[j]);
            }
            let base = (n - 2) * self.per_gram;
            for g in 0..self.per_gram {
                let h = base + g;
                out[h] = (mixed % self.vocab[h] + self.offsets[h]) as usize;
            }
        }
        out
    }
}

pub(crate) struct Hc {
    norm: Vec<f32>,
    /// `[hc*n_embd -> lr (+ hc)]`.
    down: HostWeight,
    up: HostWeight,
    lr: usize,
    n_inject: usize,
}

struct LinW {
    qkv_z: HostWeight,
    ba: HostWeight,
    conv_w: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    out: HostWeight,
}

struct IdxW {
    q_proj: HostWeight,
    k_proj: HostWeight,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct AttW {
    wq: HostWeight,
    wk: HostWeight,
    wv: HostWeight,
    wo: HostWeight,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx: Option<IdxW>,
}

struct PleW {
    key: HostWeight,
    value: HostWeight,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[hc*n_embd][conv_k]` row-major.
    conv_w: Vec<f32>,
}

enum Mix {
    Lin(LinW),
    Att(AttW),
}

struct Layer {
    attn_hc: Hc,
    ffn_hc: Hc,
    mix: Mix,
    ple: Option<PleW>,
    /// Carries only `ffn` (the routed + shared MoE); reused through `run_ffn`.
    ffn: DesktopLayer,
}

/// The in-file MTP (NextN) head `blk.{n_layers}.nextn.*`: one full QSA attention + MoE layer fed by
/// `eh_proj([enorm(embed(x_p)) ; hnorm(h_{p-1})_s])` per hyper-connection stream, plus its own output mixer.
pub(crate) struct MtpW {
    layer: Layer,
    eh_proj: HostWeight,
    enorm: Vec<f32>,
    /// One RMS over the whole `hc * n_embd` trunk residual (not per stream).
    hnorm: Vec<f32>,
    head: Hc,
    #[allow(dead_code)]
    kv_dim: usize,
}

/// Host KV cache of the MTP layer of one sequence (the CPU oracle only).
#[derive(Default)]
#[allow(dead_code)]
pub(crate) struct MtpKv {
    k: Vec<f32>,
    v: Vec<f32>,
    /// Positions whose KV was computed from the target's real hidden state.
    pub(crate) fed: usize,
}

pub(crate) struct Qwen4Model {
    layers: Vec<Layer>,
    pub(crate) mtp: Option<MtpW>,
    pub(crate) mtp_kv: HashMap<SeqId, MtpKv>,
    /// Keep every target hidden row (the hc-wide residual before the output mixer) per sequence: the CPU MTP
    /// oracle reads them. Off by default.
    pub(crate) keep_h: bool,
    pub(crate) h_hist: HashMap<SeqId, Vec<f32>>,
    head: Hc,
    pub(crate) hc: usize,
    n_nk: usize,
    n_nv: usize,
    d_head: usize,
    d_conv: usize,
    idx_heads: usize,
    idx_dim: usize,
    top_k: usize,
    kpool: usize,
    pub(crate) ple_cfg: Option<PleCfg>,
    ple_tensor: Option<String>,
    n_rot: usize,
    rope_base: f64,
    /// Per-sequence token history (n-gram PLE predecessors).
    hist: HashMap<SeqId, Vec<u32>>,
    pub(crate) kv_dims: Vec<usize>,
    pub(crate) initial: Vec<Option<LayerRecurrentState>>,
    pub(crate) snapshot_bytes: usize,
}

fn arr_u64(g: &Gguf, k: &str) -> Vec<u64> {
    match g.arch_key(k) {
        Some(tllm_gguf::Value::Array(a)) => a.iter().filter_map(tllm_gguf::Value::as_u64).collect(),
        _ => Vec::new(),
    }
}

fn load_hc(g: &Gguf, plan: &TieredPlan, norm: &str, down: &str, up: &str, n_embd: usize, hc: usize) -> Result<Hc> {
    let norm = load_f32_vec(g, norm)?;
    let down = HostWeight::load(g, down, plan)?;
    let up = HostWeight::load(g, up, plan)?;
    anyhow::ensure!(
        down.n_in == hc * n_embd && up.n_out == hc * n_embd && norm.len() == hc * n_embd,
        "qwen4: bad hc shapes"
    );
    let lr = up.n_in;
    anyhow::ensure!(down.n_out >= lr, "qwen4: bad hc down shape");
    let n_inject = down.n_out - lr;
    Ok(Hc { norm, down, up, lr, n_inject })
}

impl Qwen4Model {
    pub(crate) fn load(
        gguf: &Gguf,
        cfg: &DesktopModelConfig,
        plan: &TieredPlan,
        next_bank_id: &mut usize,
    ) -> Result<Self> {
        let hc = gguf
            .arch_key("hyper_connection.count")
            .and_then(tllm_gguf::Value::as_u64)
            .context("qwen4: hyper_connection.count")? as usize;
        let idx_heads =
            gguf.arch_key("attention.indexer.head_count").and_then(tllm_gguf::Value::as_u64).unwrap_or(0) as usize;
        let idx_dim =
            gguf.arch_key("attention.indexer.key_length").and_then(tllm_gguf::Value::as_u64).unwrap_or(0) as usize;
        let top_k = gguf.arch_key("attention.indexer.top_k").and_then(tllm_gguf::Value::as_u64).unwrap_or(0) as usize;
        let ratios = arr_u64(gguf, "attention.compress_ratios");
        let kpool = ratios.iter().copied().max().unwrap_or(0) as usize;
        let n_embd = cfg.hidden;

        let ple_layers = arr_u64(gguf, "ple.layers");
        let ple_cfg = if let Some(&l) = ple_layers.first() {
            let gu = |k: &str| gguf.arch_key(k).and_then(tllm_gguf::Value::as_u64);
            let ngram = gu("ple.ngram_size").context("qwen4: ple.ngram_size")? as usize;
            let per_gram = gu("ple.heads_per_ngram").context("qwen4: ple.heads_per_ngram")? as usize;
            let eos = gu("ple.eos_token_id").context("qwen4: ple.eos_token_id")? as u32;
            let img = gu("ple.image_token_id").filter(|&v| v != 0).map(|v| v as u32).unwrap_or(eos);
            let c = PleCfg {
                layer: l as usize,
                ngram,
                per_gram,
                conv_k: gu("ple.conv_kernel").context("qwen4: ple.conv_kernel")? as usize,
                eos,
                img,
                head_dim: gu("embedding_length_per_layer_input").context("qwen4: embedding_length_per_layer_input")?
                    as usize,
                mult: arr_u64(gguf, "ple.layer_multipliers"),
                offsets: arr_u64(gguf, "ple.head_offsets"),
                vocab: arr_u64(gguf, "ple.head_vocab_sizes"),
            };
            anyhow::ensure!(
                ngram >= 2
                    && c.mult.len() >= ngram
                    && c.offsets.len() >= c.n_heads()
                    && c.vocab.len() >= c.n_heads()
                    && c.vocab.iter().all(|&v| v > 0),
                "qwen4: bad PLE metadata"
            );
            Some(c)
        } else {
            None
        };
        let ple_tensor = ple_cfg.as_ref().map(|_| "per_layer_token_embd.weight".to_string());
        if let Some(n) = &ple_tensor {
            anyhow::ensure!(
                gguf.has_tensor(n),
                "qwen4: the n-gram table `{n}` is missing (link -00002-of-00002.gguf next to the model)"
            );
        }

        let nk = cfg.ssm_n_group;
        let nv = cfg.ssm_dt_rank;
        let d_head = cfg.ssm_d_state;
        let d_conv = cfg.ssm_d_conv;
        let qkv_dim = 2 * nk * d_head + nv * d_head;
        let hd = cfg.head_dim;
        let n_kv = cfg.n_kv_heads;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut kv_dims = Vec::new();
        let mut initial = Vec::new();
        let mut snapshot_bytes = 0usize;
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let attn_hc = load_hc(
                gguf,
                plan,
                &format!("{p}.hc_attn_norm.weight"),
                &format!("{p}.hc_attn_down_inject.weight"),
                &format!("{p}.hc_attn_up.weight"),
                n_embd,
                hc,
            )?;
            let ffn_hc = load_hc(
                gguf,
                plan,
                &format!("{p}.hc_ffn_norm.weight"),
                &format!("{p}.hc_ffn_down_inject.weight"),
                &format!("{p}.hc_ffn_up.weight"),
                n_embd,
                hc,
            )?;
            let is_rec = cfg.is_recurrent.get(i).copied().unwrap_or(false);
            let is_ple = ple_cfg.as_ref().is_some_and(|c| c.layer == i);
            let ple_extra = if is_ple {
                (ple_cfg.as_ref().unwrap().conv_k - 1) * ple_cfg.as_ref().unwrap().ngram * hc * n_embd
            } else {
                0
            };
            let (mix, kvd, rec) = if is_rec {
                let w = LinW {
                    qkv_z: HostWeight::load(gguf, &format!("{p}.attn_qkv_gate.weight"), plan)?,
                    ba: HostWeight::load(gguf, &format!("{p}.ssm_beta_alpha.weight"), plan)?,
                    conv_w: load_f32_vec(gguf, &format!("{p}.ssm_conv1d.weight"))?,
                    dt_bias: load_f32_vec(gguf, &format!("{p}.ssm_dt.bias"))?,
                    a: load_f32_vec(gguf, &format!("{p}.ssm_a"))?,
                    norm: load_f32_vec(gguf, &format!("{p}.ssm_norm.weight"))?,
                    out: HostWeight::load(gguf, &format!("{p}.ssm_out.weight"), plan)?,
                };
                let conv_len = (d_conv - 1) * qkv_dim;
                let delta_len = nv * d_head * d_head + ple_extra;
                snapshot_bytes += (conv_len + delta_len) * 4;
                (
                    Mix::Lin(w),
                    0usize,
                    Some(LayerRecurrentState { conv: vec![0.0; conv_len], delta_s: vec![0.0; delta_len] }),
                )
            } else {
                let (w, kvd) = load_att(gguf, plan, &p, n_kv, hd, idx_dim)?;
                (Mix::Att(w), kvd, None)
            };
            kv_dims.push(kvd);
            initial.push(rec);
            let ple = if is_ple {
                Some(PleW {
                    key: HostWeight::load(gguf, &format!("{p}.ple_key.weight"), plan)?,
                    value: HostWeight::load(gguf, &format!("{p}.ple_value.weight"), plan)?,
                    norm_key: load_f32_vec(gguf, &format!("{p}.ple_norm_key.weight"))?,
                    norm_query: load_f32_vec(gguf, &format!("{p}.ple_norm_query.weight"))?,
                    norm_conv: load_f32_vec(gguf, &format!("{p}.ple_norm_conv.weight"))?,
                    conv_w: load_f32_vec(gguf, &format!("{p}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            let ffn = load_moe(gguf, plan, &p, i, next_bank_id)?;
            layers.push(Layer { attn_hc, ffn_hc, mix, ple, ffn });
        }
        let head =
            load_hc(gguf, plan, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", n_embd, hc)?;
        // The in-file MTP head: an extra attention + MoE block `blk.{n_layers}` with `nextn.*` tensors.
        let n_nextn = gguf.arch_key("nextn_predict_layers").and_then(tllm_gguf::Value::as_u64).unwrap_or(0);
        let mp = format!("blk.{}", cfg.n_layers);
        let mtp = if n_nextn >= 1 && gguf.has_tensor(&format!("{mp}.nextn.eh_proj.weight")) {
            let attn_hc = load_hc(
                gguf,
                plan,
                &format!("{mp}.hc_attn_norm.weight"),
                &format!("{mp}.hc_attn_down_inject.weight"),
                &format!("{mp}.hc_attn_up.weight"),
                n_embd,
                hc,
            )?;
            let ffn_hc = load_hc(
                gguf,
                plan,
                &format!("{mp}.hc_ffn_norm.weight"),
                &format!("{mp}.hc_ffn_down_inject.weight"),
                &format!("{mp}.hc_ffn_up.weight"),
                n_embd,
                hc,
            )?;
            let (w, kv_dim) = load_att(gguf, plan, &mp, n_kv, hd, idx_dim)?;
            let ffn = load_moe(gguf, plan, &mp, cfg.n_layers, next_bank_id)?;
            let eh_proj = HostWeight::load(gguf, &format!("{mp}.nextn.eh_proj.weight"), plan)?;
            anyhow::ensure!(eh_proj.n_in == 2 * n_embd && eh_proj.n_out == n_embd, "qwen4: bad nextn.eh_proj shape");
            let enorm = load_f32_vec(gguf, &format!("{mp}.nextn.enorm.weight"))?;
            let hnorm = load_f32_vec(gguf, &format!("{mp}.nextn.hnorm.weight"))?;
            anyhow::ensure!(enorm.len() == n_embd && hnorm.len() == hc * n_embd, "qwen4: bad nextn norm shapes");
            let head = load_hc(
                gguf,
                plan,
                &format!("{mp}.nextn.hc_head_norm.weight"),
                &format!("{mp}.nextn.hc_head_down.weight"),
                &format!("{mp}.nextn.hc_head_up.weight"),
                n_embd,
                hc,
            )?;
            Some(MtpW {
                layer: Layer { attn_hc, ffn_hc, mix: Mix::Att(w), ple: None, ffn },
                eh_proj,
                enorm,
                hnorm,
                head,
                kv_dim,
            })
        } else {
            None
        };
        Ok(Self {
            layers,
            mtp,
            mtp_kv: HashMap::new(),
            keep_h: false,
            h_hist: HashMap::new(),
            head,
            hc,
            n_nk: nk,
            n_nv: nv,
            d_head,
            d_conv,
            idx_heads,
            idx_dim,
            top_k,
            kpool,
            ple_cfg,
            ple_tensor,
            n_rot: cfg.rope_dim,
            rope_base: cfg.rope_base,
            hist: HashMap::new(),
            kv_dims,
            initial,
            snapshot_bytes,
        })
    }
}

/// Attention tensors of block `p` (with the optional sparse-attention indexer) and the KV row width.
fn load_att(g: &Gguf, plan: &TieredPlan, p: &str, n_kv: usize, hd: usize, idx_dim: usize) -> Result<(AttW, usize)> {
    let idx = if g.has_tensor(&format!("{p}.indexer.q_proj.weight")) {
        Some(IdxW {
            q_proj: HostWeight::load(g, &format!("{p}.indexer.q_proj.weight"), plan)?,
            k_proj: HostWeight::load(g, &format!("{p}.indexer.k_proj.weight"), plan)?,
            q_norm: load_f32_vec(g, &format!("{p}.indexer.q_norm.weight"))?,
            k_norm: load_f32_vec(g, &format!("{p}.indexer.k_norm.weight"))?,
        })
    } else {
        None
    };
    let w = AttW {
        wq: HostWeight::load(g, &format!("{p}.attn_q.weight"), plan)?,
        wk: HostWeight::load(g, &format!("{p}.attn_k.weight"), plan)?,
        wv: HostWeight::load(g, &format!("{p}.attn_v.weight"), plan)?,
        wo: HostWeight::load(g, &format!("{p}.attn_output.weight"), plan)?,
        q_norm: load_f32_vec(g, &format!("{p}.attn_q_norm.weight"))?,
        k_norm: load_f32_vec(g, &format!("{p}.attn_k_norm.weight"))?,
        idx,
    };
    let kvd = n_kv * hd + if w.idx.is_some() { idx_dim } else { 0 };
    Ok((w, kvd))
}

fn load_moe(g: &Gguf, plan: &TieredPlan, p: &str, i: usize, next_bank_id: &mut usize) -> Result<DesktopLayer> {
    let router = HostWeight::load(g, &format!("{p}.ffn_gate_inp.weight"), plan)?;
    let mut bank = |name: &str| -> Result<HostExpertBank> {
        let bid = *next_bank_id;
        *next_bank_id += 1;
        HostExpertBank::load(g, name, bid, plan.vram_experts_for(name, i), plan.ram_experts_for(name, i))
    };
    let gate_exps = Some(bank(&format!("{p}.ffn_gate_exps.weight"))?);
    let up_exps = bank(&format!("{p}.ffn_up_exps.weight"))?;
    let down_exps = bank(&format!("{p}.ffn_down_exps.weight"))?;
    let n_experts = up_exps.n_experts;
    let shared = if g.has_tensor(&format!("{p}.ffn_up_shexp.weight")) {
        Some((
            Some(HostWeight::load(g, &format!("{p}.ffn_gate_shexp.weight"), plan)?),
            HostWeight::load(g, &format!("{p}.ffn_up_shexp.weight"), plan)?,
            HostWeight::load(g, &format!("{p}.ffn_down_shexp.weight"), plan)?,
            Some(HostWeight::load(g, &format!("{p}.ffn_gate_inp_shexp.weight"), plan)?),
        ))
    } else {
        None
    };
    Ok(DesktopLayer {
        has_pre_attn_norm: false,
        attn_norm_w: Vec::new(),
        attn_norm_b: None,
        mixer: MixerProj::None,
        post_attn_norm_w: None,
        post_attn_norm_b: None,
        ffn_norm_w: None,
        ffn_norm_b: None,
        ffn: FfnProj::Moe { router, router_bias: None, n_experts, gate_exps, up_exps, down_exps, shared },
        post_ffn_norm_w: None,
        post_ffn_norm_b: None,
    })
}

/// `x * rsqrt(mean(x^2) + eps)` per stream of `[hc][n]`, scaled by the `[hc][n]` weight.
fn grouped_rms(x: &[f32], w: &[f32], hc: usize, n: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; hc * n];
    for s in 0..hc {
        let xs = &x[s * n..(s + 1) * n];
        let ms = xs.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for d in 0..n {
            out[s * n + d] = xs[d] * inv * w[s * n + d];
        }
    }
    out
}

fn rope_neox(v: &mut [f32], pos: usize, n_rot: usize, base: f64) {
    let half = n_rot / 2;
    for i in 0..half {
        let inv = 1.0 / base.powf((2 * i) as f64 / n_rot as f64);
        let ang = pos as f64 * inv;
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        let (x0, x1) = (v[i], v[i + half]);
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

fn rms_unit(v: &mut [f32], w: &[f32], eps: f32) {
    rms_norm(v, w, eps);
}

impl CpuGgufBackend {
    /// `(mixed [t_n * n_embd], inject [t_n * hc])` of one hyper-connection mixer over `x [t_n][hc * n_embd]`.
    fn q4_hc_mix(
        &self,
        accel: &dyn ComputeAccel,
        w: &Hc,
        hc: usize,
        x: &[f32],
        t_n: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = self.cfg.hidden;
        let eps = self.cfg.eps;
        let mut xn = vec![0.0f32; t_n * hc * n];
        for t in 0..t_n {
            let r = grouped_rms(&x[t * hc * n..(t + 1) * hc * n], &w.norm, hc, n, eps);
            xn[t * hc * n..(t + 1) * hc * n].copy_from_slice(&r);
        }
        let inv_hc = 1.0 / hc as f32;
        let li = w.down.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
        let stride = w.lr + w.n_inject;
        let mut lo = vec![0.0f32; t_n * w.lr];
        let mut inject = vec![0.0f32; t_n * w.n_inject];
        for t in 0..t_n {
            for j in 0..w.lr {
                lo[t * w.lr + j] = silu(li[t * stride + j] * inv_hc);
            }
            for j in 0..w.n_inject {
                inject[t * w.n_inject + j] = li[t * stride + w.lr + j] * inv_hc;
            }
        }
        let gate = w.up.matmul(&self.gguf, accel, &lo, t_n, self.n_threads)?;
        let mut mixed = vec![0.0f32; t_n * n];
        for t in 0..t_n {
            for s in 0..hc {
                for d in 0..n {
                    let k = t * hc * n + s * n + d;
                    mixed[t * n + d] += xn[k] * sigmoid_f32(gate[k]);
                }
            }
            for d in 0..n {
                mixed[t * n + d] *= inv_hc;
            }
        }
        Ok((mixed, inject))
    }

    /// `res[s] += block_out * 2 * sigmoid(inject[s])`.
    fn q4_hc_combine(res: &mut [f32], block: &[f32], inject: &[f32], hc: usize, n: usize, t_n: usize) {
        for t in 0..t_n {
            for s in 0..hc {
                let w = 2.0 * sigmoid_f32(inject[t * hc + s]);
                for d in 0..n {
                    res[t * hc * n + s * n + d] += block[t * n + d] * w;
                }
            }
        }
    }

    fn q4_run_linear(
        &self,
        q: &Qwen4Model,
        w: &LinW,
        st: &mut LayerRecurrentState,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
    ) -> Result<Vec<f32>> {
        let (nk, nv, hk, hv, d_conv) = (q.n_nk, q.n_nv, q.d_head, q.d_head, q.d_conv);
        let hist_len = d_conv - 1;
        let key_dim = nk * hk;
        let v_dim = nv * hv;
        let qkv_dim = 2 * key_dim + v_dim;
        let q_scale = 1.0 / (hk as f32).sqrt();
        let qz = w.qkv_z.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let ba = w.ba.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let zstride = qkv_dim + v_dim;

        let mut y_all = vec![0.0f32; t_n * v_dim];
        let mut conv_out = vec![0.0f32; qkv_dim];
        let mut qn = vec![0.0f32; key_dim];
        let mut kn = vec![0.0f32; key_dim];
        let mut kv_mem = vec![0.0f32; hv];
        let mut y_head = vec![0.0f32; hv];
        for ti in 0..t_n {
            let x_raw = &qz[ti * zstride..ti * zstride + qkv_dim];
            let z_row = &qz[ti * zstride + qkv_dim..(ti + 1) * zstride];
            for c in 0..qkv_dim {
                let w_row = &w.conv_w[c * d_conv..(c + 1) * d_conv];
                let mut acc = 0.0f32;
                for j in 0..hist_len {
                    acc += w_row[j] * st.conv[j * qkv_dim + c];
                }
                acc += w_row[hist_len] * x_raw[c];
                conv_out[c] = silu(acc);
                if hist_len > 0 {
                    for j in 0..hist_len - 1 {
                        st.conv[j * qkv_dim + c] = st.conv[(j + 1) * qkv_dim + c];
                    }
                    st.conv[(hist_len - 1) * qkv_dim + c] = x_raw[c];
                }
            }
            let q_raw = &conv_out[..key_dim];
            let k_raw = &conv_out[key_dim..2 * key_dim];
            let v_raw = &conv_out[2 * key_dim..];
            for kh in 0..nk {
                let off = kh * hk;
                let qnorm = q_raw[off..off + hk].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let knorm = k_raw[off..off + hk].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                for d in 0..hk {
                    qn[off + d] = q_raw[off + d] * q_scale / qnorm;
                    kn[off + d] = k_raw[off + d] / knorm;
                }
            }
            let beta_row = &ba[ti * 2 * nv..ti * 2 * nv + nv];
            let alpha_row = &ba[ti * 2 * nv + nv..(ti + 1) * 2 * nv];
            for vh in 0..nv {
                let kh = vh % nk;
                let q_h = &qn[kh * hk..(kh + 1) * hk];
                let k_h = &kn[kh * hk..(kh + 1) * hk];
                let v_h = &v_raw[vh * hv..(vh + 1) * hv];
                let g = w.a[vh] * softplus_f32(alpha_row[vh] + w.dt_bias[vh]);
                let decay = g.exp();
                let beta = sigmoid_f32(beta_row[vh]);
                let s_mat = &mut st.delta_s[vh * hk * hv..(vh + 1) * hk * hv];
                for val in s_mat.iter_mut() {
                    *val *= decay;
                }
                kv_mem.fill(0.0);
                for ik in 0..hk {
                    let kv = k_h[ik];
                    let row = &s_mat[ik * hv..(ik + 1) * hv];
                    for iv in 0..hv {
                        kv_mem[iv] += row[iv] * kv;
                    }
                }
                for ik in 0..hk {
                    let kv = k_h[ik];
                    let row = &mut s_mat[ik * hv..(ik + 1) * hv];
                    for iv in 0..hv {
                        row[iv] += kv * beta * (v_h[iv] - kv_mem[iv]);
                    }
                }
                y_head.fill(0.0);
                for ik in 0..hk {
                    let qv = q_h[ik];
                    let row = &s_mat[ik * hv..(ik + 1) * hv];
                    for iv in 0..hv {
                        y_head[iv] += row[iv] * qv;
                    }
                }
                rms_unit(&mut y_head, &w.norm, self.cfg.eps);
                let z_h = &z_row[vh * hv..(vh + 1) * hv];
                let dst = &mut y_all[ti * v_dim + vh * hv..ti * v_dim + (vh + 1) * hv];
                for iv in 0..hv {
                    dst[iv] = y_head[iv] * sigmoid_f32(z_h[iv]);
                }
            }
        }
        w.out.matmul(&self.gguf, accel, &y_all, t_n, self.n_threads)
    }

    #[allow(clippy::too_many_arguments)]
    fn q4_run_attn(
        &self,
        q: &Qwen4Model,
        w: &AttW,
        cache: &mut SeqState,
        il: usize,
        kv_w: usize,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
        start: usize,
    ) -> Result<Vec<f32>> {
        let hd = self.cfg.head_dim;
        let (nq, nkv) = (self.cfg.n_q_heads, self.cfg.n_kv_heads);
        let group = nq / nkv;
        let kvw = kv_w;
        let kv_part = nkv * hd;
        let eps = self.cfg.eps;
        let scale = self.cfg.attn_scale;
        let qfull = w.wq.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let kall = w.wk.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let vall = w.wv.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let (kraw_all, iq_all) = match &w.idx {
            Some(ix) => (
                Some(ix.k_proj.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?),
                Some(ix.q_proj.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?),
            ),
            None => (None, None),
        };

        // Append this batch's K / V (and raw indexer keys) to the cache.
        for ti in 0..t_n {
            let pos = start + ti;
            let krow = &mut cache.k[il][pos * kvw..(pos + 1) * kvw];
            for h in 0..nkv {
                let dst = &mut krow[h * hd..(h + 1) * hd];
                dst.copy_from_slice(&kall[ti * kv_part + h * hd..ti * kv_part + (h + 1) * hd]);
                rms_unit(dst, &w.k_norm, eps);
                rope_neox(dst, pos, q.n_rot, q.rope_base);
            }
            if let Some(kr) = &kraw_all {
                krow[kv_part..kv_part + q.idx_dim].copy_from_slice(&kr[ti * q.idx_dim..(ti + 1) * q.idx_dim]);
            }
            let vrow = &mut cache.v[il][pos * kvw..(pos + 1) * kvw];
            vrow[..kv_part].copy_from_slice(&vall[ti * kv_part..(ti + 1) * kv_part]);
            vrow[kv_part..].fill(0.0);
        }
        let total = start + t_n;

        // Pooled indexer keys of every complete block.
        let kp = q.kpool;
        let n_blocks = if w.idx.is_some() && kp > 0 { total / kp } else { 0 };
        let mut pooled: Vec<Vec<f32>> = Vec::with_capacity(n_blocks);
        if let Some(ix) = &w.idx {
            for b in 0..n_blocks {
                let mut m = vec![0.0f32; q.idx_dim];
                for j in 0..kp {
                    let pos = b * kp + j;
                    let row = &cache.k[il][pos * kvw + kv_part..pos * kvw + kv_part + q.idx_dim];
                    for d in 0..q.idx_dim {
                        m[d] += row[d];
                    }
                }
                for v in &mut m {
                    *v /= kp as f32;
                }
                rms_unit(&mut m, &ix.k_norm, eps);
                rope_neox(&mut m, b * kp, q.n_rot, q.rope_base);
                pooled.push(m);
            }
        }

        let mut attn_out = vec![0.0f32; t_n * nq * hd];
        for ti in 0..t_n {
            let p = start + ti;
            // Selected cache positions.
            let sel: Option<Vec<usize>> = match (&w.idx, &iq_all) {
                (Some(ix), Some(iq)) if kp > 0 => {
                    let nb = (p + 1) / kp; // complete blocks visible to this token
                    let n_top = (q.top_k / kp).min(nb);
                    if nb <= n_top {
                        None
                    } else {
                        let mut qh = vec![0.0f32; q.idx_heads * q.idx_dim];
                        qh.copy_from_slice(&iq[ti * q.idx_heads * q.idx_dim..(ti + 1) * q.idx_heads * q.idx_dim]);
                        for h in 0..q.idx_heads {
                            let s = &mut qh[h * q.idx_dim..(h + 1) * q.idx_dim];
                            rms_unit(s, &ix.q_norm, eps);
                            rope_neox(s, p, q.n_rot, q.rope_base);
                        }
                        let inv = 1.0 / (q.idx_dim as f32).sqrt();
                        let mut scored: Vec<(f32, usize)> = (0..nb)
                            .map(|b| {
                                let mut sc = 0.0f32;
                                for h in 0..q.idx_heads {
                                    let d = qh[h * q.idx_dim..(h + 1) * q.idx_dim]
                                        .iter()
                                        .zip(&pooled[b])
                                        .map(|(a, c)| a * c)
                                        .sum::<f32>();
                                    sc += d.max(0.0);
                                }
                                (sc * inv, b)
                            })
                            .collect();
                        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                        let mut v: Vec<usize> = Vec::with_capacity(n_top * kp + kp);
                        for &(_, b) in scored.iter().take(n_top) {
                            v.extend(b * kp..(b + 1) * kp);
                        }
                        v.extend(nb * kp..=p);
                        Some(v)
                    }
                }
                _ => None,
            };
            for h in 0..nq {
                let qrow = &qfull[ti * nq * hd * 2 + h * hd * 2..ti * nq * hd * 2 + h * hd * 2 + hd * 2];
                let mut qv = qrow[..hd].to_vec();
                rms_unit(&mut qv, &w.q_norm, eps);
                rope_neox(&mut qv, p, q.n_rot, q.rope_base);
                let kvh = h / group;
                let positions: Box<dyn Iterator<Item = usize>> = match &sel {
                    Some(v) => Box::new(v.iter().copied()),
                    None => Box::new(0..=p),
                };
                let pos_list: Vec<usize> = positions.collect();
                let mut scores: Vec<f32> = pos_list
                    .iter()
                    .map(|&kp_| {
                        let k = &cache.k[il][kp_ * kvw + kvh * hd..kp_ * kvw + (kvh + 1) * hd];
                        qv.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum.max(1e-30);
                let dst = &mut attn_out[(ti * nq + h) * hd..(ti * nq + h + 1) * hd];
                for (&s, &kp_) in scores.iter().zip(&pos_list) {
                    let v = &cache.v[il][kp_ * kvw + kvh * hd..kp_ * kvw + (kvh + 1) * hd];
                    for d in 0..hd {
                        dst[d] += s * inv * v[d];
                    }
                }
                let gate = &qrow[hd..2 * hd];
                for d in 0..hd {
                    dst[d] *= sigmoid_f32(gate[d]);
                }
            }
        }
        w.wo.matmul(&self.gguf, accel, &attn_out, t_n, self.n_threads)
    }

    /// PLE module: returns nothing, updates `res` (`[t_n][hc * n]`) and the conv history in `st.delta_s`.
    #[allow(clippy::too_many_arguments)]
    fn q4_run_ple(
        &self,
        q: &Qwen4Model,
        pc: &PleCfg,
        w: &PleW,
        st: &mut LayerRecurrentState,
        accel: &dyn ComputeAccel,
        emb: &[f32],
        res: &mut [f32],
        t_n: usize,
    ) -> Result<()> {
        let (hc, n) = (q.hc, self.cfg.hidden);
        let hc_dim = hc * n;
        let eps = self.cfg.eps;
        let key = w.key.matmul(&self.gguf, accel, emb, t_n, self.n_threads)?;
        let value = w.value.matmul(&self.gguf, accel, emb, t_n, self.n_threads)?;
        let dil = pc.ngram;
        let hist = (pc.conv_k - 1) * dil;
        let hist_off = q.n_nv * q.d_head * q.d_head;
        // Padded normalized rows: `hist` rows of history, then this batch.
        let mut padded = vec![0.0f32; (hist + t_n) * hc_dim];
        padded[..hist * hc_dim].copy_from_slice(&st.delta_s[hist_off..hist_off + hist * hc_dim]);
        let mut gated_all = vec![0.0f32; t_n * hc_dim];
        for t in 0..t_n {
            let kn = grouped_rms(&key[t * hc_dim..(t + 1) * hc_dim], &w.norm_key, hc, n, eps);
            let qn = grouped_rms(&res[t * hc_dim..(t + 1) * hc_dim], &w.norm_query, hc, n, eps);
            let mut gated = vec![0.0f32; hc_dim];
            for s in 0..hc {
                let dot: f32 = (0..n).map(|d| kn[s * n + d] * qn[s * n + d]).sum::<f32>() / (n as f32).sqrt();
                let mag = dot.abs().max(1e-6).sqrt();
                let sgn = if dot > 0.0 {
                    1.0
                } else if dot < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = sigmoid_f32(sgn * mag);
                for d in 0..n {
                    gated[s * n + d] = value[t * n + d] * gate;
                }
            }
            let norm = grouped_rms(&gated, &w.norm_conv, hc, n, eps);
            padded[(hist + t) * hc_dim..(hist + t + 1) * hc_dim].copy_from_slice(&norm);
            gated_all[t * hc_dim..(t + 1) * hc_dim].copy_from_slice(&gated);
        }
        for t in 0..t_n {
            for c in 0..hc_dim {
                let mut acc = 0.0f32;
                for k in 0..pc.conv_k {
                    let src = hist + t - (pc.conv_k - 1 - k) * dil;
                    acc += w.conv_w[c * pc.conv_k + k] * padded[src * hc_dim + c];
                }
                res[t * hc_dim + c] += gated_all[t * hc_dim + c] + silu(acc);
            }
        }
        st.delta_s[hist_off..hist_off + hist * hc_dim].copy_from_slice(&padded[t_n * hc_dim..(t_n + hist) * hc_dim]);
        Ok(())
    }

    /// Reads the PLE rows `[t_n][n_heads * head_dim]` from the (mmap'd) n-gram table.
    fn q4_ple_embed(&self, q: &Qwen4Model, pc: &PleCfg, rows: &[Vec<usize>]) -> Result<Vec<f32>> {
        let name = q.ple_tensor.as_ref().context("qwen4: no PLE table")?;
        let t = self.gguf.tensor(name)?;
        let data = self.gguf.tensor_bytes(t)?;
        let row_bytes = t.ty.bytes_for(pc.head_dim as u64);
        let mut out = vec![0.0f32; rows.len() * pc.n_heads() * pc.head_dim];
        for (ti, rs) in rows.iter().enumerate() {
            for (h, &r) in rs.iter().enumerate() {
                let o = (ti * pc.n_heads() + h) * pc.head_dim;
                let src = data
                    .get(r * row_bytes..(r + 1) * row_bytes)
                    .with_context(|| format!("PLE row {r} out of range"))?;
                dequant_gguf_row(t.ty, src, &mut out[o..o + pc.head_dim])?;
            }
        }
        Ok(out)
    }

    /// Updates the per-sequence token history and returns the n-gram table rows `[t_n][n_heads]` of every token
    /// (`None` without a PLE layer).
    fn q4_ple_rows(
        q: &mut Qwen4Model,
        seq: SeqId,
        tokens: &[u32],
        start: usize,
        overridden: &[bool],
    ) -> Option<(PleCfg, Vec<Vec<usize>>)> {
        let pc = q.ple_cfg.clone()?;
        let h = q.hist.entry(seq).or_default();
        h.truncate(start);
        h.resize(start, pc.eos);
        for (ti, &tok) in tokens.iter().enumerate() {
            h.push(if overridden[ti] { pc.img } else { tok });
        }
        let mut rows = Vec::with_capacity(tokens.len());
        for ti in 0..tokens.len() {
            let p = start + ti;
            let mut ctx = vec![0u64; pc.ngram];
            ctx[0] = h[p] as u64;
            let mut cut = false;
            for s in 1..pc.ngram {
                let t = if cut || p < s { None } else { Some(h[p - s]) };
                cut = cut || t.is_none_or(|v| v == pc.eos);
                ctx[s] = if cut { pc.eos as u64 } else { t.unwrap() as u64 };
            }
            rows.push(pc.rows(&ctx));
        }
        Some((pc, rows))
    }

    pub(crate) fn forward_qwen4(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let mut q = self.qwen4.take().context("missing Qwen4Model")?;
        let n_layers = q.layers.len();
        let mut cache =
            self.kv_caches.remove(&it.seq).unwrap_or_else(|| SeqState::new(n_layers, &self.initial_recurrent));
        let r = self.qwen4_forward_inner(&mut q, &mut cache, it, accel, all_logits);
        self.kv_caches.insert(it.seq, cache);
        self.qwen4 = Some(q);
        r
    }

    fn qwen4_forward_inner(
        &self,
        q: &mut Qwen4Model,
        cache: &mut SeqState,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let t_n = it.tokens.len();
        let (hc, n) = (q.hc, self.cfg.hidden);
        let start = it.start_pos;
        if cache.len > start {
            cache.truncate(start, &self.kv_dims, true, &self.initial_recurrent);
        }
        let target = start + t_n;
        for (l, &kvd) in self.kv_dims.iter().enumerate() {
            if kvd > 0 && cache.k[l].len() < target * kvd {
                cache.k[l].resize(target * kvd, 0.0);
                cache.v[l].resize(target * kvd, 0.0);
            }
        }

        // Embeddings, replicated over the hc streams.
        let mut x = vec![0.0f32; t_n * n];
        for (ti, &tok) in it.tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * n..(ti + 1) * n])?;
        }
        let mut overridden = vec![false; t_n];
        for (off, flat) in &it.embed_overrides {
            for s in 0..flat.len() / n.max(1) {
                if off + s < t_n {
                    x[(off + s) * n..(off + s + 1) * n].copy_from_slice(&flat[s * n..(s + 1) * n]);
                    overridden[off + s] = true;
                }
            }
        }
        let mut res = vec![0.0f32; t_n * hc * n];
        for t in 0..t_n {
            for s in 0..hc {
                res[t * hc * n + s * n..t * hc * n + (s + 1) * n].copy_from_slice(&x[t * n..(t + 1) * n]);
            }
        }

        // n-gram PLE rows of every token (history is per sequence and truncates with the KV cache).
        let ple_emb = match Self::q4_ple_rows(q, it.seq, &it.tokens, start, &overridden) {
            Some((pc, rows)) => Some(self.q4_ple_embed(q, &pc, &rows)?),
            None => None,
        };

        for il in 0..q.layers.len() {
            let layer = &q.layers[il];
            if let (Some(pw), Some(pc), Some(emb)) = (&layer.ple, &q.ple_cfg, &ple_emb) {
                let st = cache.recurrent[il].as_mut().context("PLE layer has no recurrent state")?;
                self.q4_run_ple(q, pc, pw, st, accel, emb, &mut res, t_n)?;
            }
            let (mixed, inject) = self.q4_hc_mix(accel, &layer.attn_hc, hc, &res, t_n)?;
            let out = match &layer.mix {
                Mix::Lin(w) => {
                    let st = cache.recurrent[il].as_mut().context("missing DeltaNet state")?;
                    self.q4_run_linear(q, w, st, accel, &mixed, t_n)?
                }
                Mix::Att(w) => self.q4_run_attn(q, w, cache, il, q.kv_dims[il], accel, &mixed, t_n, start)?,
            };
            Self::q4_hc_combine(&mut res, &out, &inject, hc, n, t_n);
            let (mixed, inject) = self.q4_hc_mix(accel, &layer.ffn_hc, hc, &res, t_n)?;
            let out = self.run_ffn(&layer.ffn, accel, &mixed, t_n)?;
            Self::q4_hc_combine(&mut res, &out, &inject, hc, n, t_n);
        }

        if q.keep_h {
            let h = q.h_hist.entry(it.seq).or_default();
            h.resize(start * hc * n, 0.0);
            h.extend_from_slice(&res);
        }
        cache.len = target;
        cache.save_snapshot(target, self.max_recurrent_snapshots);
        if !it.need_logits {
            return Ok((vec![], None));
        }
        let rows: Vec<usize> = if all_logits { (0..t_n).collect() } else { vec![t_n - 1] };
        let mut sel = Vec::with_capacity(rows.len() * hc * n);
        for &r in &rows {
            sel.extend_from_slice(&res[r * hc * n..(r + 1) * hc * n]);
        }
        let (head_in, _) = self.q4_hc_mix(accel, &q.head, hc, &sel, rows.len())?;
        let flat = self.score_lm_head(accel, &head_in, rows.len())?;
        let vocab = self.cfg.vocab;
        Ok((flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect(), None))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GPU graph description (consumed by `gpu_qwen4.rs`).
// ---------------------------------------------------------------------------------------------------------------

fn wref(w: &HostWeight) -> InkWRef {
    InkWRef { name: w.name.clone(), n_in: w.n_in, n_out: w.n_out }
}

pub(crate) struct Q4Hc {
    pub norm: Vec<f32>,
    pub down: InkWRef,
    pub up: InkWRef,
    pub lr: usize,
    pub n_inject: usize,
}

pub(crate) enum Q4Mix {
    Lin {
        qkv_z: InkWRef,
        ba: InkWRef,
        conv_w: Vec<f32>,
        /// `[a (nv) | dt_bias (nv)]`.
        adt: Vec<f32>,
        norm: Vec<f32>,
        out: InkWRef,
    },
    Att {
        wq: InkWRef,
        wk: InkWRef,
        wv: InkWRef,
        wo: InkWRef,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        /// `(q_proj, k_proj, q_norm, k_norm)`.
        idx: Option<(InkWRef, InkWRef, Vec<f32>, Vec<f32>)>,
    },
}

pub(crate) struct Q4Ple {
    pub key: InkWRef,
    pub value: InkWRef,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv_w: Vec<f32>,
}

pub(crate) struct Q4Moe {
    pub router: InkWRef,
    pub gate: String,
    pub up: String,
    pub down: String,
    pub n_ff: usize,
    /// `(gate, up, down)` of the shared expert and its `[hidden]` sigmoid gate.
    pub shared: Option<(InkWRef, InkWRef, InkWRef, Vec<f32>)>,
}

pub(crate) struct Q4Layer {
    pub attn_hc: Q4Hc,
    pub ffn_hc: Q4Hc,
    pub mix: Q4Mix,
    pub ple: Option<Q4Ple>,
    pub moe: Q4Moe,
}

pub(crate) struct Q4Desc {
    pub layers: Vec<Q4Layer>,
    pub mtp: Option<Q4Mtp>,
    pub head: Q4Hc,
    pub lm_head: InkWRef,
    pub hidden: usize,
    pub hc: usize,
    pub eps: f32,
    pub nk: usize,
    pub nv: usize,
    pub d_head: usize,
    pub d_conv: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub top_k: usize,
    pub kpool: usize,
    pub n_rot: usize,
    pub rope_base: f64,
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub attn_scale: f32,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub max_context: usize,
    pub n_experts: usize,
    pub n_used: usize,
    pub use_sigmoid: bool,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub logit_scale: f32,
    pub final_softcap: f32,
    pub ple: Option<PleCfg>,
}

impl Qwen4Model {
    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.hist.remove(&seq);
        self.h_hist.remove(&seq);
        self.mtp_kv.remove(&seq);
    }
}

fn hc_of(h: &Hc) -> Q4Hc {
    Q4Hc { norm: h.norm.clone(), down: wref(&h.down), up: wref(&h.up), lr: h.lr, n_inject: h.n_inject }
}

/// The in-file MTP head as the GPU graph sees it.
pub(crate) struct Q4Mtp {
    pub layer: Q4Layer,
    pub eh_proj: InkWRef,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub head: Q4Hc,
}

impl CpuGgufBackend {
    fn q4_layer_desc(&self, l: &Layer) -> Option<Q4Layer> {
        {
            let mix = match &l.mix {
                Mix::Lin(w) => Q4Mix::Lin {
                    qkv_z: wref(&w.qkv_z),
                    ba: wref(&w.ba),
                    conv_w: w.conv_w.clone(),
                    adt: w.a.iter().chain(w.dt_bias.iter()).copied().collect(),
                    norm: w.norm.clone(),
                    out: wref(&w.out),
                },
                Mix::Att(w) => Q4Mix::Att {
                    wq: wref(&w.wq),
                    wk: wref(&w.wk),
                    wv: wref(&w.wv),
                    wo: wref(&w.wo),
                    q_norm: w.q_norm.clone(),
                    k_norm: w.k_norm.clone(),
                    idx: w.idx.as_ref().map(|i| (wref(&i.q_proj), wref(&i.k_proj), i.q_norm.clone(), i.k_norm.clone())),
                },
            };
            let ple = l.ple.as_ref().map(|p| Q4Ple {
                key: wref(&p.key),
                value: wref(&p.value),
                norm_key: p.norm_key.clone(),
                norm_query: p.norm_query.clone(),
                norm_conv: p.norm_conv.clone(),
                conv_w: p.conv_w.clone(),
            });
            let FfnProj::Moe { router, router_bias, gate_exps, up_exps, down_exps, shared, .. } = &l.ffn.ffn else {
                return None;
            };
            if router_bias.is_some() {
                return None;
            }
            let shared = match shared {
                Some((Some(g), u, d, Some(sg))) => {
                    let gate = load_f32_vec(&self.gguf, &sg.name).ok()?;
                    Some((wref(g), wref(u), wref(d), gate))
                }
                None => None,
                _ => return None,
            };
            Some(Q4Layer {
                attn_hc: hc_of(&l.attn_hc),
                ffn_hc: hc_of(&l.ffn_hc),
                mix,
                ple,
                moe: Q4Moe {
                    router: wref(router),
                    gate: gate_exps.as_ref()?.name.clone(),
                    up: up_exps.name.clone(),
                    down: down_exps.name.clone(),
                    n_ff: down_exps.n_in,
                    shared,
                },
            })
        }
    }

    pub(crate) fn q4_desc(&self) -> Option<Q4Desc> {
        let q = self.qwen4.as_ref()?;
        let cfg = &self.cfg;
        self.output_norm_w.is_none().then_some(())?;
        let mut layers = Vec::with_capacity(q.layers.len());
        for l in &q.layers {
            layers.push(self.q4_layer_desc(l)?);
        }
        let mtp = q.mtp.as_ref().and_then(|m| {
            Some(Q4Mtp {
                layer: self.q4_layer_desc(&m.layer)?,
                eh_proj: wref(&m.eh_proj),
                enorm: m.enorm.clone(),
                hnorm: m.hnorm.clone(),
                head: hc_of(&m.head),
            })
        });
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        Some(Q4Desc {
            layers,
            mtp,
            head: hc_of(&q.head),
            lm_head: wref(lm),
            hidden: cfg.hidden,
            hc: q.hc,
            eps: cfg.eps,
            nk: q.n_nk,
            nv: q.n_nv,
            d_head: q.d_head,
            d_conv: q.d_conv,
            idx_heads: q.idx_heads,
            idx_dim: q.idx_dim,
            top_k: q.top_k,
            kpool: q.kpool,
            n_rot: q.n_rot,
            rope_base: q.rope_base,
            n_q: cfg.n_q_heads,
            n_kv: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            attn_scale: cfg.attn_scale,
            vocab: cfg.vocab,
            vocab_unpadded: cfg.vocab_unpadded,
            max_context: cfg.max_context,
            n_experts: cfg.n_experts.max(1),
            n_used: cfg.n_experts_used,
            use_sigmoid: cfg.moe_gating == MoeGating::Sigmoid,
            norm_weights: cfg.moe_norm_weights,
            weights_scale: cfg.expert_weights_scale,
            logit_scale: cfg.logit_scale,
            final_softcap: cfg.final_softcap,
            ple: q.ple_cfg.clone(),
        })
    }

    /// Host side of one GPU batch: raw token embeddings `[tokens.len() * hidden]` (with `embed_overrides` applied) and
    /// the gathered n-gram PLE rows `[tokens.len() * n_heads * head_dim]` (`None` without a PLE layer). Keeps the
    /// per-sequence token history in step with `start_pos`.
    pub(crate) fn q4_prepare(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let n = self.cfg.hidden;
        let mut x = vec![0.0f32; tokens.len() * n];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * n..(ti + 1) * n])?;
        }
        let mut overridden = vec![false; tokens.len()];
        for (off, flat) in overrides {
            for s in 0..flat.len() / n.max(1) {
                if off + s < tokens.len() {
                    x[(off + s) * n..(off + s + 1) * n].copy_from_slice(&flat[s * n..(s + 1) * n]);
                    overridden[off + s] = true;
                }
            }
        }
        let mut q = self.qwen4.take().context("missing Qwen4Model")?;
        let r = match Self::q4_ple_rows(&mut q, seq, tokens, start_pos, &overridden) {
            Some((pc, rows)) => self.q4_ple_embed(&q, &pc, &rows).map(Some),
            None => Ok(None),
        };
        self.qwen4 = Some(q);
        Ok((x, r?))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MTP (NextN) head: CPU reference (test oracle only; desktop drafting runs on the GPU graph).
// ---------------------------------------------------------------------------------------------------------------

#[allow(dead_code)]
impl CpuGgufBackend {
    /// Whether the GGUF carries the in-file MTP head.
    pub(crate) fn q4_has_mtp(&self) -> bool {
        self.qwen4.as_ref().is_some_and(|q| q.mtp.is_some())
    }

    /// Keep the target's hidden rows (`h_nextn`) of every forward so [`Self::q4_mtp_propose`] can read them.
    pub(crate) fn q4_capture_hidden(&mut self) {
        if let Some(q) = self.qwen4.as_mut() {
            q.keep_h = true;
        }
    }

    /// Test hook: forget the oracle's MTP KV of `seq` (after the target restarted from position 0).
    #[cfg(test)]
    pub(crate) fn q4_drop_mtp_kv(&mut self, seq: SeqId) {
        if let Some(q) = self.qwen4.as_mut() {
            q.mtp_kv.remove(&seq);
        }
    }

    /// Raw `token_embd` rows `[tokens.len() * hidden]` (the MTP head embeds its input token itself).
    pub(crate) fn q4_embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n = self.cfg.hidden;
        let mut x = vec![0.0f32; tokens.len() * n];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * n..(ti + 1) * n])?;
        }
        Ok(x)
    }

    /// One pass of the MTP layer over `tokens` at positions `start..` whose previous-position target hidden rows are
    /// `h_prev` (`[t][hc * n]`; llama.cpp `graph_mtp`). Returns the last row's `(h_out, logits)` when `want_out`.
    #[allow(clippy::too_many_arguments)]
    fn q4_mtp_forward(
        &self,
        q: &Qwen4Model,
        kv: &mut MtpKv,
        accel: &dyn ComputeAccel,
        tokens: &[u32],
        h_prev: &[f32],
        start: usize,
        want_out: bool,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        let mw = q.mtp.as_ref().context("qwen4: the GGUF has no MTP head")?;
        let (hc, n) = (q.hc, self.cfg.hidden);
        let hcn = hc * n;
        let eps = self.cfg.eps;
        let t_n = tokens.len();
        let emb = self.q4_embed_rows(tokens)?;
        // `eh_proj` input rows `[t][s]`: `[rms(embed) * enorm | h_prev * rsqrt(mean_over_hc*n(h^2) + eps) * hnorm_s]`.
        let mut eh = vec![0.0f32; t_n * hc * 2 * n];
        for t in 0..t_n {
            let mut e = emb[t * n..(t + 1) * n].to_vec();
            rms_norm(&mut e, &mw.enorm, eps);
            let h = &h_prev[t * hcn..(t + 1) * hcn];
            let inv = 1.0 / (h.iter().map(|v| v * v).sum::<f32>() / hcn as f32 + eps).sqrt();
            for s in 0..hc {
                let o = (t * hc + s) * 2 * n;
                eh[o..o + n].copy_from_slice(&e);
                for d in 0..n {
                    eh[o + n + d] = h[s * n + d] * inv * mw.hnorm[s * n + d];
                }
            }
        }
        let mut res = mw.eh_proj.matmul(&self.gguf, accel, &eh, t_n * hc, self.n_threads)?;
        let layer = &mw.layer;
        let Mix::Att(w) = &layer.mix else { bail!("qwen4: the MTP layer must be an attention layer") };
        let kvd = mw.kv_dim;
        kv.k.truncate(start * kvd);
        kv.k.resize((start + t_n) * kvd, 0.0);
        kv.v.truncate(start * kvd);
        kv.v.resize((start + t_n) * kvd, 0.0);
        let mut st = SeqState::new(1, &[None]);
        st.k[0] = std::mem::take(&mut kv.k);
        st.v[0] = std::mem::take(&mut kv.v);
        let (mixed, inject) = self.q4_hc_mix(accel, &layer.attn_hc, hc, &res, t_n)?;
        let out = self.q4_run_attn(q, w, &mut st, 0, kvd, accel, &mixed, t_n, start);
        kv.k = std::mem::take(&mut st.k[0]);
        kv.v = std::mem::take(&mut st.v[0]);
        let out = out?;
        Self::q4_hc_combine(&mut res, &out, &inject, hc, n, t_n);
        let (mixed, inject) = self.q4_hc_mix(accel, &layer.ffn_hc, hc, &res, t_n)?;
        let out = self.run_ffn(&layer.ffn, accel, &mixed, t_n)?;
        Self::q4_hc_combine(&mut res, &out, &inject, hc, n, t_n);
        if !want_out {
            return Ok(None);
        }
        let last = res[(t_n - 1) * hcn..t_n * hcn].to_vec();
        let (head_in, _) = self.q4_hc_mix(accel, &mw.head, hc, &last, 1)?;
        let flat = self.score_lm_head(accel, &head_in, 1)?;
        Ok(Some((last, flat[..self.cfg.vocab_unpadded].to_vec())))
    }

    /// Oracle of the MTP draft chain (llama.cpp `common_speculative_impl_draft_mtp`): `tokens` is the whole history
    /// (the last token is not yet in the target), the target has run `tokens.len() - 1` positions with
    /// [`Self::q4_capture_hidden`] on. Catches the MTP KV up with the real hidden rows, then drafts `k` tokens
    /// greedily, each step feeding the MTP layer its own previous output. Returns the drafts and the logits rows.
    pub(crate) fn q4_mtp_propose(&mut self, seq: SeqId, tokens: &[u32], k: usize) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let mut q = self.qwen4.take().context("missing Qwen4Model")?;
        let r = self.q4_mtp_propose_inner(&mut q, seq, tokens, k);
        self.qwen4 = Some(q);
        r
    }

    fn q4_mtp_propose_inner(
        &self,
        q: &mut Qwen4Model,
        seq: SeqId,
        tokens: &[u32],
        k: usize,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let len = tokens.len();
        anyhow::ensure!(len >= 1 && k >= 1, "qwen4 mtp: empty request");
        let hcn = q.hc * self.cfg.hidden;
        let mut kv = q.mtp_kv.remove(&seq).unwrap_or_default();
        let hist = q.h_hist.get(&seq).map(Vec::as_slice).unwrap_or(&[]);
        anyhow::ensure!(hist.len() >= (len - 1) * hcn, "qwen4 mtp: target hidden rows missing");
        let fed = kv.fed.min(len - 1);
        let m = len - fed;
        let mut h_prev = vec![0.0f32; m * hcn];
        for t in 0..m {
            let p = fed + t;
            if p > 0 {
                h_prev[t * hcn..(t + 1) * hcn].copy_from_slice(&hist[(p - 1) * hcn..p * hcn]);
            }
        }
        let acc = CpuOnlyAccel;
        let first = self.q4_mtp_forward(q, &mut kv, &acc, &tokens[fed..], &h_prev, fed, true);
        let (mut h_out, mut logits) = match first {
            Ok(v) => v.context("qwen4 mtp: no output")?,
            Err(e) => {
                q.mtp_kv.insert(seq, kv);
                return Err(e);
            }
        };
        kv.fed = len;
        let argmax =
            |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0);
        let mut drafts = Vec::with_capacity(k);
        let mut rows = Vec::with_capacity(k);
        loop {
            let tok = argmax(&logits);
            drafts.push(tok);
            rows.push(logits.clone());
            if drafts.len() >= k {
                break;
            }
            let pos = len - 1 + drafts.len();
            match self.q4_mtp_forward(q, &mut kv, &acc, &[tok], &h_out, pos, true) {
                Ok(Some(v)) => (h_out, logits) = v,
                Ok(None) => break,
                Err(e) => {
                    q.mtp_kv.insert(seq, kv);
                    return Err(e);
                }
            }
        }
        q.mtp_kv.insert(seq, kv);
        Ok((drafts, rows))
    }
}
