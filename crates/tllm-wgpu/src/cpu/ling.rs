//! Ling-3.2-Air (`bailingmoe3`) reference forward pass for Desktop Mode.
//!
//! Ported from llama.cpp `src/models/bailingmoe3.cpp` (+ `delta-net-base.cpp`, ggml `gated_delta_net`):
//!
//! * **KDA layers** (`attention.head_count_kv == 0`, 35 of 42): Kimi-Delta-Attention. `q/k/v` projections are each
//!   followed by a short causal depthwise conv (+SiLU, kernel 4, one history per tensor); `q`/`k` are l2-normalised
//!   per head; the per-*channel* decay is `g = lower_bound * sigmoid((f_a(x) + dt_b) * a[head])` and the delta rule
//!   `S[j][i] *= exp(g[i]); d[j] = beta * (v[j] - S[j] . k); S[j][i] += k[i] d[j]; o[j] = S[j] . q / sqrt(128)`
//!   runs per head. The head output is RMS-normalised (`ssm_norm`) and gated by `sigmoid(g_a(x))` before `wo`.
//! * **MLA layers** (7): absorbed multi-head latent attention. `q = [nope(128) | pe(64)]` per head; the nope part is
//!   mapped into the 512-wide latent space by `attn_k_b`, scores are taken against the single shared latent cache row
//!   `[rms_norm(kv) (512) | rope(k_pe) (64)]` with scale `1/sqrt(192)`, the latent context is expanded by `attn_v_b`
//!   and multiplied by a per-head `sigmoid(attn_gate(x))` before `wo`. RoPE is the consecutive-pair ("norm") form.
//! * **FFN**: the first `leading_dense_block_count` layers are SwiGLU; the rest are sigmoid-gated, group-limited
//!   (DeepSeek-V3 style) top-k MoE with bias-corrected selection plus one always-on shared expert.
//!
//! KV layout: an MLA layer stores per token one `[latent | k_pe]` row (`kv_dim = 576`) in `SeqState::k` (the V cache
//! is the latent prefix of the same row and is not stored). KDA state (`3 * (d_conv - 1) * d_inner` conv history and
//! `n_head * 128 * 128` delta matrices) lives in `LayerRecurrentState`.

use super::*;

enum QProj {
    Plain(HostWeight),
    Lora { a: HostWeight, norm: Vec<f32>, b: HostWeight },
}

struct KdaW {
    q: HostWeight,
    k: HostWeight,
    v: HostWeight,
    /// `[d_inner][d_conv]` each.
    conv_q: Vec<f32>,
    conv_k: Vec<f32>,
    conv_v: Vec<f32>,
    f_a: HostWeight,
    beta: HostWeight,
    a: Vec<f32>,
    dt_b: Vec<f32>,
    g_a: HostWeight,
    o_norm: Vec<f32>,
    out: HostWeight,
}

struct MlaW {
    q: QProj,
    kv_a: HostWeight,
    kv_norm: Vec<f32>,
    /// `[head][latent][nope]` (dequantised; `attn_k_b`).
    k_b: Vec<f32>,
    /// `[head][v][latent]` (dequantised; `attn_v_b`).
    v_b: Vec<f32>,
    gate: HostWeight,
    out: HostWeight,
}

enum Mix {
    Kda(KdaW),
    Mla(MlaW),
}

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    mix: Mix,
    /// Carries only `ffn` (dense SwiGLU, or routed + shared MoE); reused through `run_ffn`.
    ffn: DesktopLayer,
}

pub(crate) struct LingModel {
    layers: Vec<Layer>,
    pub(crate) n_head: usize,
    pub(crate) kda_dim: usize,
    pub(crate) d_conv: usize,
    pub(crate) lower_bound: f32,
    pub(crate) qk_nope: usize,
    pub(crate) qk_rope: usize,
    pub(crate) v_head: usize,
    pub(crate) kv_lora: usize,
    pub(crate) rope_base: f64,
    /// M-RoPE files (`rope.dimension_sections` present) rotate half-split (NEOX) pairs; text-only files consecutive pairs.
    pub(crate) rope_neox: bool,
    pub(crate) kv_dims: Vec<usize>,
    pub(crate) initial: Vec<Option<LayerRecurrentState>>,
    pub(crate) snapshot_bytes: usize,
}

impl LingModel {
    fn d_inner(&self) -> usize {
        self.n_head * self.kda_dim
    }
    fn kv_row(&self) -> usize {
        self.kv_lora + self.qk_rope
    }
}

fn load_dense(g: &Gguf, plan: &TieredPlan, p: &str) -> Result<DesktopLayer> {
    let gate = HostWeight::load(g, &format!("{p}.ffn_gate.weight"), plan)?;
    let up = HostWeight::load(g, &format!("{p}.ffn_up.weight"), plan)?;
    let down = HostWeight::load(g, &format!("{p}.ffn_down.weight"), plan)?;
    Ok(desktop_ffn_only(FfnProj::Dense { gate: Some(gate), up, down, b_up: None, b_down: None, fused_gate_up: false }))
}

fn desktop_ffn_only(ffn: FfnProj) -> DesktopLayer {
    DesktopLayer {
        has_pre_attn_norm: false,
        attn_norm_w: Vec::new(),
        attn_norm_b: None,
        mixer: MixerProj::None,
        post_attn_norm_w: None,
        post_attn_norm_b: None,
        ffn_norm_w: None,
        ffn_norm_b: None,
        ffn,
        post_ffn_norm_w: None,
        post_ffn_norm_b: None,
    }
}

fn load_moe(g: &Gguf, plan: &TieredPlan, p: &str, i: usize, next_bank_id: &mut usize) -> Result<DesktopLayer> {
    let router = HostWeight::load(g, &format!("{p}.ffn_gate_inp.weight"), plan)?;
    let router_bias = load_opt_f32_vec(g, &format!("{p}.exp_probs_b.bias"))?;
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
            None,
        ))
    } else {
        None
    };
    Ok(desktop_ffn_only(FfnProj::Moe { router, router_bias, n_experts, gate_exps, up_exps, down_exps, shared }))
}

impl LingModel {
    pub(crate) fn load(
        gguf: &Gguf,
        cfg: &DesktopModelConfig,
        plan: &TieredPlan,
        next_bank_id: &mut usize,
    ) -> Result<Self> {
        let gu = |k: &str| gguf.arch_key(k).and_then(tllm_gguf::Value::as_u64);
        let n_head = cfg.n_q_heads;
        let kda_dim = gu("kda.head_dim").context("ling: kda.head_dim")? as usize;
        let d_conv = cfg.ssm_d_conv;
        let lower_bound =
            gguf.arch_key("kda.gate_lower_bound").and_then(tllm_gguf::Value::as_f64).unwrap_or(-5.0) as f32;
        anyhow::ensure!(lower_bound < 0.0, "ling: kda.gate_lower_bound must be negative");
        let qk_head = gu("attention.key_length_mla").context("ling: attention.key_length_mla")? as usize;
        let v_head = gu("attention.value_length_mla").context("ling: attention.value_length_mla")? as usize;
        let qk_rope = cfg.rope_dim;
        let qk_nope = qk_head - qk_rope;
        let kv_lora = gu("attention.kv_lora_rank").context("ling: attention.kv_lora_rank")? as usize;
        let q_lora = gu("attention.q_lora_rank").unwrap_or(0) as usize;
        let n_dense = gu("leading_dense_block_count").unwrap_or(0) as usize;
        let d_inner = n_head * kda_dim;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut kv_dims = Vec::new();
        let mut initial = Vec::new();
        let mut snapshot_bytes = 0usize;
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let is_rec = cfg.is_recurrent.get(i).copied().unwrap_or(false);
            let (mix, kvd, rec) = if is_rec {
                let w = KdaW {
                    q: HostWeight::load(gguf, &format!("{p}.attn_q.weight"), plan)?,
                    k: HostWeight::load(gguf, &format!("{p}.attn_k.weight"), plan)?,
                    v: HostWeight::load(gguf, &format!("{p}.attn_v.weight"), plan)?,
                    conv_q: load_f32_vec(gguf, &format!("{p}.ssm_conv1d_q.weight"))?,
                    conv_k: load_f32_vec(gguf, &format!("{p}.ssm_conv1d_k.weight"))?,
                    conv_v: load_f32_vec(gguf, &format!("{p}.ssm_conv1d_v.weight"))?,
                    f_a: HostWeight::load(gguf, &format!("{p}.ssm_f_a.weight"), plan)?,
                    beta: HostWeight::load(gguf, &format!("{p}.ssm_beta.weight"), plan)?,
                    a: load_f32_vec(gguf, &format!("{p}.ssm_a"))?,
                    dt_b: load_f32_vec(gguf, &format!("{p}.ssm_dt.bias"))?,
                    g_a: HostWeight::load(gguf, &format!("{p}.ssm_g_a.weight"), plan)?,
                    o_norm: load_f32_vec(gguf, &format!("{p}.ssm_norm.weight"))?,
                    out: HostWeight::load(gguf, &format!("{p}.attn_output.weight"), plan)?,
                };
                anyhow::ensure!(
                    w.a.len() == n_head && w.dt_b.len() == d_inner && w.conv_q.len() == d_inner * d_conv,
                    "ling: bad KDA tensor shapes in layer {i}"
                );
                let conv_len = 3 * (d_conv - 1) * d_inner;
                let delta_len = n_head * kda_dim * kda_dim;
                snapshot_bytes += (conv_len + delta_len) * 4;
                (
                    Mix::Kda(w),
                    0usize,
                    Some(LayerRecurrentState { conv: vec![0.0; conv_len], delta_s: vec![0.0; delta_len] }),
                )
            } else {
                let q = if q_lora > 0 {
                    QProj::Lora {
                        a: HostWeight::load(gguf, &format!("{p}.attn_q_a.weight"), plan)?,
                        norm: load_f32_vec(gguf, &format!("{p}.attn_q_a_norm.weight"))?,
                        b: HostWeight::load(gguf, &format!("{p}.attn_q_b.weight"), plan)?,
                    }
                } else {
                    QProj::Plain(HostWeight::load(gguf, &format!("{p}.attn_q.weight"), plan)?)
                };
                let w = MlaW {
                    q,
                    kv_a: HostWeight::load(gguf, &format!("{p}.attn_kv_a_mqa.weight"), plan)?,
                    kv_norm: load_f32_vec(gguf, &format!("{p}.attn_kv_a_norm.weight"))?,
                    k_b: load_f32_vec(gguf, &format!("{p}.attn_k_b.weight"))?,
                    v_b: load_f32_vec(gguf, &format!("{p}.attn_v_b.weight"))?,
                    gate: HostWeight::load(gguf, &format!("{p}.attn_gate.weight"), plan)?,
                    out: HostWeight::load(gguf, &format!("{p}.attn_output.weight"), plan)?,
                };
                anyhow::ensure!(
                    w.k_b.len() == n_head * kv_lora * qk_nope && w.v_b.len() == n_head * kv_lora * v_head,
                    "ling: bad MLA tensor shapes in layer {i}"
                );
                (Mix::Mla(w), kv_lora + qk_rope, None)
            };
            kv_dims.push(kvd);
            initial.push(rec);
            let ffn =
                if i < n_dense { load_dense(gguf, plan, &p)? } else { load_moe(gguf, plan, &p, i, next_bank_id)? };
            layers.push(Layer {
                attn_norm: load_f32_vec(gguf, &format!("{p}.attn_norm.weight"))?,
                ffn_norm: load_f32_vec(gguf, &format!("{p}.ffn_norm.weight"))?,
                mix,
                ffn,
            });
        }
        Ok(Self {
            layers,
            n_head,
            kda_dim,
            d_conv,
            lower_bound,
            qk_nope,
            qk_rope,
            v_head,
            kv_lora,
            rope_base: cfg.rope_base,
            rope_neox: gguf.arch_key("rope.dimension_sections").is_some(),
            kv_dims,
            initial,
            snapshot_bytes,
        })
    }
}

/// RoPE over the first `n_rot` entries: consecutive pairs ("norm") or half-split pairs (NEOX).
fn rope_pairs(v: &mut [f32], pos: usize, n_rot: usize, base: f64, neox: bool) {
    let half = n_rot / 2;
    for i in 0..half {
        let inv = 1.0 / base.powf((2 * i) as f64 / n_rot as f64);
        let ang = pos as f64 * inv;
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        let (a, b) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
        let (x0, x1) = (v[a], v[b]);
        v[a] = x0 * c - x1 * s;
        v[b] = x0 * s + x1 * c;
    }
}

fn l2_unit(v: &mut [f32], eps: f32) {
    let ss = v.iter().map(|x| x * x).sum::<f32>();
    let inv = 1.0 / (ss + eps).sqrt();
    for x in v {
        *x *= inv;
    }
}

/// DeepSeek-V3 group-limited routing: the best `groups_used` of `groups` expert groups (group score = sum of its two
/// best bias-corrected scores) are kept, then the top `top_k` experts among them; weights are the unbiased sigmoid
/// probabilities (optionally normalised, then scaled).
pub(crate) fn route_experts_grouped(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    groups: usize,
    groups_used: usize,
    norm_weights: bool,
    weights_scale: f32,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid_f32(l)).collect();
    let rank: Vec<f32> =
        probs.iter().enumerate().map(|(i, &p)| p + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0)).collect();
    let per = n / groups.max(1);
    let mut keep = vec![true; n];
    if groups > 1 && per >= 2 {
        let mut gs: Vec<(usize, f32)> = (0..groups)
            .map(|g| {
                let mut top = [f32::NEG_INFINITY; 2];
                for &r in &rank[g * per..(g + 1) * per] {
                    if r > top[0] {
                        top[1] = top[0];
                        top[0] = r;
                    } else if r > top[1] {
                        top[1] = r;
                    }
                }
                (g, top[0] + top[1])
            })
            .collect();
        gs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        keep.fill(false);
        for &(g, _) in gs.iter().take(groups_used.max(1)) {
            keep[g * per..(g + 1) * per].fill(true);
        }
    }
    let mut scored: Vec<(usize, f32, f32)> = (0..n).filter(|&i| keep[i]).map(|i| (i, rank[i], probs[i])).collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.truncate(top_k);
    let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, p)| (i, p)).collect();
    if norm_weights {
        let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        for (_, w) in &mut out {
            *w /= sum;
        }
    }
    if weights_scale != 0.0 {
        for (_, w) in &mut out {
            *w *= weights_scale;
        }
    }
    out
}

impl CpuGgufBackend {
    fn ling_run_kda(
        &self,
        m: &LingModel,
        w: &KdaW,
        st: &mut LayerRecurrentState,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
    ) -> Result<Vec<f32>> {
        let (nh, hd, d_conv) = (m.n_head, m.kda_dim, m.d_conv);
        let di = m.d_inner();
        let hist = d_conv - 1;
        let eps = self.cfg.eps;
        let q_all = w.q.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let k_all = w.k.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let v_all = w.v.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let f_all = w.f_a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let b_all = w.beta.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let g_all = w.g_a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut out = vec![0.0f32; t_n * di];
        let mut qc = vec![0.0f32; di];
        let mut kc = vec![0.0f32; di];
        let mut vc = vec![0.0f32; di];
        let mut decay = vec![0.0f32; hd];
        let mut delta = vec![0.0f32; hd];
        let mut o = vec![0.0f32; hd];
        for t in 0..t_n {
            for (part, (x, cw, dst)) in
                [(&q_all, &w.conv_q, &mut qc), (&k_all, &w.conv_k, &mut kc), (&v_all, &w.conv_v, &mut vc)]
                    .into_iter()
                    .enumerate()
            {
                let base = part * hist * di;
                let xr = &x[t * di..(t + 1) * di];
                for c in 0..di {
                    let wr = &cw[c * d_conv..(c + 1) * d_conv];
                    let mut acc = 0.0f32;
                    for j in 0..hist {
                        acc += wr[j] * st.conv[base + j * di + c];
                    }
                    acc += wr[hist] * xr[c];
                    dst[c] = silu(acc);
                    for j in 0..hist - 1 {
                        st.conv[base + j * di + c] = st.conv[base + (j + 1) * di + c];
                    }
                    st.conv[base + (hist - 1) * di + c] = xr[c];
                }
            }
            for h in 0..nh {
                let q_h = &mut qc[h * hd..(h + 1) * hd];
                l2_unit(q_h, eps);
                let k_h = &mut kc[h * hd..(h + 1) * hd];
                l2_unit(k_h, eps);
            }
            for h in 0..nh {
                let q_h = &qc[h * hd..(h + 1) * hd];
                let k_h = &kc[h * hd..(h + 1) * hd];
                let v_h = &vc[h * hd..(h + 1) * hd];
                let beta = sigmoid_f32(b_all[t * nh + h]);
                for i in 0..hd {
                    let gpre = f_all[t * di + h * hd + i] + w.dt_b[h * hd + i];
                    decay[i] = (m.lower_bound * sigmoid_f32(gpre * w.a[h])).exp();
                }
                let s = &mut st.delta_s[h * hd * hd..(h + 1) * hd * hd];
                for j in 0..hd {
                    let row = &mut s[j * hd..(j + 1) * hd];
                    let mut kv = 0.0f32;
                    for i in 0..hd {
                        row[i] *= decay[i];
                        kv += row[i] * k_h[i];
                    }
                    delta[j] = (v_h[j] - kv) * beta;
                }
                for j in 0..hd {
                    let row = &mut s[j * hd..(j + 1) * hd];
                    let mut acc = 0.0f32;
                    for i in 0..hd {
                        row[i] += k_h[i] * delta[j];
                        acc += row[i] * q_h[i];
                    }
                    o[j] = acc * scale;
                }
                rms_norm(&mut o, &w.o_norm, eps);
                let dst = &mut out[t * di + h * hd..t * di + (h + 1) * hd];
                for j in 0..hd {
                    dst[j] = o[j] * sigmoid_f32(g_all[t * di + h * hd + j]);
                }
            }
        }
        w.out.matmul(&self.gguf, accel, &out, t_n, self.n_threads)
    }

    #[allow(clippy::too_many_arguments)]
    fn ling_run_mla(
        &self,
        m: &LingModel,
        w: &MlaW,
        cache: &mut SeqState,
        il: usize,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
        start: usize,
    ) -> Result<Vec<f32>> {
        let nh = m.n_head;
        let (nope, rope, lat, vh) = (m.qk_nope, m.qk_rope, m.kv_lora, m.v_head);
        let qh = nope + rope;
        let row = m.kv_row();
        let eps = self.cfg.eps;
        let scale = 1.0 / (qh as f32).sqrt();
        let q_all = match &w.q {
            QProj::Plain(wq) => wq.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?,
            QProj::Lora { a, norm, b } => {
                let mut qa = a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
                let ql = a.n_out;
                for t in 0..t_n {
                    rms_norm(&mut qa[t * ql..(t + 1) * ql], norm, eps);
                }
                b.matmul(&self.gguf, accel, &qa, t_n, self.n_threads)?
            }
        };
        let kv_all = w.kv_a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let gate = w.gate.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        for t in 0..t_n {
            let pos = start + t;
            let dst = &mut cache.k[il][pos * row..(pos + 1) * row];
            dst.copy_from_slice(&kv_all[t * row..(t + 1) * row]);
            rms_norm(&mut dst[..lat], &w.kv_norm, eps);
            rope_pairs(&mut dst[lat..], pos, rope, m.rope_base, m.rope_neox);
        }
        let mut ctx = vec![0.0f32; t_n * nh * vh];
        let mut qv = vec![0.0f32; lat + rope];
        let mut lat_o = vec![0.0f32; lat];
        for t in 0..t_n {
            let p = start + t;
            for h in 0..nh {
                let qrow = &q_all[(t * nh + h) * qh..(t * nh + h + 1) * qh];
                for r in 0..lat {
                    let kb = &w.k_b[(h * lat + r) * nope..(h * lat + r + 1) * nope];
                    qv[r] = kb.iter().zip(&qrow[..nope]).map(|(a, b)| a * b).sum();
                }
                qv[lat..].copy_from_slice(&qrow[nope..]);
                rope_pairs(&mut qv[lat..], p, rope, m.rope_base, m.rope_neox);
                let mut scores: Vec<f32> = (0..=p)
                    .map(|j| {
                        let k = &cache.k[il][j * row..(j + 1) * row];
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
                lat_o.fill(0.0);
                for (j, &s) in scores.iter().enumerate() {
                    let kvr = &cache.k[il][j * row..j * row + lat];
                    for r in 0..lat {
                        lat_o[r] += s * inv * kvr[r];
                    }
                }
                let g = sigmoid_f32(gate[t * nh + h]);
                let dst = &mut ctx[(t * nh + h) * vh..(t * nh + h + 1) * vh];
                for d in 0..vh {
                    let vb = &w.v_b[(h * vh + d) * lat..(h * vh + d + 1) * lat];
                    dst[d] = vb.iter().zip(&lat_o).map(|(a, b)| a * b).sum::<f32>() * g;
                }
            }
        }
        w.out.matmul(&self.gguf, accel, &ctx, t_n, self.n_threads)
    }

    pub(crate) fn forward_ling(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let mut m = self.ling.take().context("missing LingModel")?;
        let n_layers = m.layers.len();
        let mut cache =
            self.kv_caches.remove(&it.seq).unwrap_or_else(|| SeqState::new(n_layers, &self.initial_recurrent));
        let r = self.ling_forward_inner(&mut m, &mut cache, it, accel, all_logits);
        self.kv_caches.insert(it.seq, cache);
        self.ling = Some(m);
        r
    }

    fn ling_forward_inner(
        &self,
        m: &mut LingModel,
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
            cache.truncate(start, &self.kv_dims, true, &self.initial_recurrent);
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
        for il in 0..m.layers.len() {
            let layer = &m.layers[il];
            let mut xn = x.clone();
            for t in 0..t_n {
                rms_norm(&mut xn[t * n..(t + 1) * n], &layer.attn_norm, eps);
            }
            let out = match &layer.mix {
                Mix::Kda(w) => {
                    let st = cache.recurrent[il].as_mut().context("missing KDA state")?;
                    self.ling_run_kda(m, w, st, accel, &xn, t_n)?
                }
                Mix::Mla(w) => self.ling_run_mla(m, w, cache, il, accel, &xn, t_n, start)?,
            };
            add_assign(&mut x, &out);
            let mut xn = x.clone();
            for t in 0..t_n {
                rms_norm(&mut xn[t * n..(t + 1) * n], &layer.ffn_norm, eps);
            }
            let f = self.run_ffn(&layer.ffn, accel, &xn, t_n)?;
            add_assign(&mut x, &f);
        }
        cache.len = target;
        cache.save_snapshot(target, self.max_recurrent_snapshots);
        if !it.need_logits {
            return Ok((vec![], None));
        }
        let rows: Vec<usize> = if all_logits { (0..t_n).collect() } else { vec![t_n - 1] };
        let mut sel = Vec::with_capacity(rows.len() * n);
        for &r in &rows {
            sel.extend_from_slice(&x[r * n..(r + 1) * n]);
        }
        if let Some(onw) = &self.output_norm_w {
            for t in 0..rows.len() {
                rms_norm(&mut sel[t * n..(t + 1) * n], onw, eps);
            }
        }
        let flat = self.score_lm_head(accel, &sel, rows.len())?;
        let vocab = self.cfg.vocab;
        Ok((flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect(), None))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GPU graph description (consumed by `gpu_ling.rs`).
// ---------------------------------------------------------------------------------------------------------------

fn wref(w: &HostWeight) -> InkWRef {
    InkWRef { name: w.name.clone(), n_in: w.n_in, n_out: w.n_out }
}

pub(crate) enum LingQDesc {
    Plain(InkWRef),
    Lora { a: InkWRef, norm: Vec<f32>, b: InkWRef },
}

pub(crate) enum LingMixDesc {
    Kda {
        q: InkWRef,
        k: InkWRef,
        v: InkWRef,
        f_a: InkWRef,
        beta: InkWRef,
        g_a: InkWRef,
        out: InkWRef,
        /// `[conv_q | conv_k | conv_v]`, each `[d_inner][d_conv]`.
        conv: Vec<f32>,
        /// `[a (n_head) | dt_b (d_inner)]`.
        adt: Vec<f32>,
        o_norm: Vec<f32>,
    },
    Mla {
        q: LingQDesc,
        kv_a: InkWRef,
        kv_norm: Vec<f32>,
        k_b: Vec<f32>,
        v_b: Vec<f32>,
        gate: InkWRef,
        out: InkWRef,
    },
}

pub(crate) enum LingFfnDesc {
    Dense {
        gate: InkWRef,
        up: InkWRef,
        down: InkWRef,
    },
    Moe {
        router: InkWRef,
        bias: Vec<f32>,
        gate: String,
        up: String,
        down: String,
        n_ff: usize,
        shared: Option<(InkWRef, InkWRef, InkWRef)>,
    },
}

pub(crate) struct LingLayerDesc {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub mix: LingMixDesc,
    pub ffn: LingFfnDesc,
}

pub(crate) struct LingDesc {
    pub layers: Vec<LingLayerDesc>,
    pub output_norm: Vec<f32>,
    pub lm_head: InkWRef,
    pub hidden: usize,
    pub eps: f32,
    pub n_head: usize,
    pub kda_dim: usize,
    pub d_conv: usize,
    pub lower_bound: f32,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    pub kv_lora: usize,
    pub rope_base: f64,
    pub rope_neox: bool,
    pub n_experts: usize,
    pub n_used: usize,
    pub groups: usize,
    pub groups_used: usize,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub max_context: usize,
    pub logit_scale: f32,
    pub final_softcap: f32,
}

impl CpuGgufBackend {
    pub(crate) fn ling_desc(&self) -> Option<LingDesc> {
        let m = self.ling.as_ref()?;
        let cfg = &self.cfg;
        let output_norm = self.output_norm_w.clone()?;
        let mut layers = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            let mix = match &l.mix {
                Mix::Kda(w) => LingMixDesc::Kda {
                    q: wref(&w.q),
                    k: wref(&w.k),
                    v: wref(&w.v),
                    f_a: wref(&w.f_a),
                    beta: wref(&w.beta),
                    g_a: wref(&w.g_a),
                    out: wref(&w.out),
                    conv: w.conv_q.iter().chain(&w.conv_k).chain(&w.conv_v).copied().collect(),
                    adt: w.a.iter().chain(&w.dt_b).copied().collect(),
                    o_norm: w.o_norm.clone(),
                },
                Mix::Mla(w) => LingMixDesc::Mla {
                    q: match &w.q {
                        QProj::Plain(q) => LingQDesc::Plain(wref(q)),
                        QProj::Lora { a, norm, b } => LingQDesc::Lora { a: wref(a), norm: norm.clone(), b: wref(b) },
                    },
                    kv_a: wref(&w.kv_a),
                    kv_norm: w.kv_norm.clone(),
                    k_b: w.k_b.clone(),
                    v_b: w.v_b.clone(),
                    gate: wref(&w.gate),
                    out: wref(&w.out),
                },
            };
            let ffn = match &l.ffn.ffn {
                FfnProj::Dense { gate: Some(g), up, down, b_up: None, b_down: None, fused_gate_up: false } => {
                    LingFfnDesc::Dense { gate: wref(g), up: wref(up), down: wref(down) }
                }
                FfnProj::Moe { router, router_bias, gate_exps, up_exps, down_exps, shared, .. } => {
                    let shared = match shared {
                        Some((Some(g), u, d, None)) => Some((wref(g), wref(u), wref(d))),
                        None => None,
                        _ => return None,
                    };
                    LingFfnDesc::Moe {
                        router: wref(router),
                        bias: router_bias.clone().unwrap_or_else(|| vec![0.0; router.n_out]),
                        gate: gate_exps.as_ref()?.name.clone(),
                        up: up_exps.name.clone(),
                        down: down_exps.name.clone(),
                        n_ff: down_exps.n_in,
                        shared,
                    }
                }
                _ => return None,
            };
            layers.push(LingLayerDesc { attn_norm: l.attn_norm.clone(), ffn_norm: l.ffn_norm.clone(), mix, ffn });
        }
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        Some(LingDesc {
            layers,
            output_norm,
            lm_head: wref(lm),
            hidden: cfg.hidden,
            eps: cfg.eps,
            n_head: m.n_head,
            kda_dim: m.kda_dim,
            d_conv: m.d_conv,
            lower_bound: m.lower_bound,
            qk_nope: m.qk_nope,
            qk_rope: m.qk_rope,
            v_head: m.v_head,
            kv_lora: m.kv_lora,
            rope_base: m.rope_base,
            rope_neox: m.rope_neox,
            n_experts: cfg.n_experts.max(1),
            n_used: cfg.n_experts_used,
            groups: cfg.expert_groups,
            groups_used: cfg.expert_groups_used,
            norm_weights: cfg.moe_norm_weights,
            weights_scale: cfg.expert_weights_scale,
            vocab: cfg.vocab,
            vocab_unpadded: cfg.vocab_unpadded,
            max_context: cfg.max_context,
            logit_scale: cfg.logit_scale,
            final_softcap: cfg.final_softcap,
        })
    }

    /// Raw token embeddings `[tokens.len() * hidden]` of one GPU batch (with `embed_overrides` applied).
    pub(crate) fn ling_prepare(
        &mut self,
        tokens: &[u32],
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<Vec<f32>> {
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
        Ok(x)
    }
}
