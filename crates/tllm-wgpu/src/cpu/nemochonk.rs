//! Mistral 5 NemoChonk (`nemochonk`) CPU reference. Ported from llama.cpp `src/models/nemochonk.cpp`
//! (`llama_model_nemochonk::graph`), cross-checked against `tllm-cuda/src/nemochonk.rs`.
//!
//! Three residual *streams* (`hyper_connection.count`) replace the single residual: every block reads
//! `rms_norm(sum_i w_read[i] * stream_i) * norm_w`, runs its mixer / FFN, and writes
//! `stream_j <- sum_i mix[j][i] * stream_i + w_write[j] * update` (the `hc_*` tensors, `[3]` / `[3, 3]`). The streams start as
//! three copies of the token embedding and the head reads them with `hc_head_read` + `output_norm`.
//!
//! Per layer: `attn_norm` block = Gated DeltaProduct (3 Householder steps; the same recurrence as Dory2.0, with the
//! conv channels stored `[q | k_0..k_2 | v_0..v_2]`) or NoPE MQA attention (16 query heads, 1 KV head, QSA indexer); then
//! the FFN block: dense squared-ReLU MLP, or the latent MoE: the router and the latent projection read
//! `ffn_pre_exp_norm(hc_moe_read(streams))` taken *before* the attention write, the 512 ungated squared-ReLU experts
//! run on the 768-wide latent (sigmoid scores + score-space bias, normalized, scaled), the routed output is
//! RMS-normed and projected back up, and a shared squared-ReLU expert reads the ordinary FFN-block input.
//! Squared ReLU is `relu(clamp * tanh(x / clamp))^2` with `relu_clamp = 16`.
//!
//! The QSA indexer only matters once the context exceeds `indexer.top_k` (llama.cpp skips it while `n_kv <= top_k`);
//! this port refuses longer contexts instead of attending densely.

use super::dory2::DeltaProductMixer;
use super::*;

pub(crate) const N_STREAM: usize = 3;
pub(crate) const HOUSEHOLDER: usize = 3;
pub(crate) const RELU_CLAMP: f32 = 16.0;

/// `hc_{attn,ffn}_{read,write,mix}` of one block.
pub(crate) struct Hc {
    pub read: Vec<f32>,
    pub write: Vec<f32>,
    /// `[j * 3 + i]`: stream `j` receives `mix[j][i] * stream_i`.
    pub mix: Vec<f32>,
}

impl Hc {
    fn load(g: &Gguf, base: &str, which: &str) -> Result<Self> {
        let hc = Self {
            read: load_f32_vec(g, &format!("{base}.hc_{which}_read.weight"))?,
            write: load_f32_vec(g, &format!("{base}.hc_{which}_write.weight"))?,
            mix: load_f32_vec(g, &format!("{base}.hc_{which}_mix.weight"))?,
        };
        anyhow::ensure!(
            hc.read.len() == N_STREAM && hc.write.len() == N_STREAM && hc.mix.len() == N_STREAM * N_STREAM,
            "{base}: hyper-connection {which} tensors have the wrong size"
        );
        Ok(hc)
    }
}

pub(crate) struct NemoMoe {
    pub hc_moe_read: Vec<f32>,
    pub pre_exp_norm: Vec<f32>,
    pub router: HostWeight,
    pub router_bias: Vec<f32>,
    pub latent_down: HostWeight,
    pub latent_up: HostWeight,
    pub routed_norm: Vec<f32>,
    pub up_exps: HostExpertBank,
    pub down_exps: HostExpertBank,
    pub sh_up: HostWeight,
    pub sh_down: HostWeight,
    pub top_k: usize,
}

/// Lightning indexer (QSA) of one attention layer: `scores[t][j] = sum_h w[t][h] * relu(q[t][h] . key[j])`.
pub(crate) struct NemoIdx {
    pub q_b: HostWeight,
    pub attn_k: HostWeight,
    pub proj: HostWeight,
    pub q_norm_w: Vec<f32>,
    pub q_norm_b: Vec<f32>,
    pub k_norm_w: Vec<f32>,
    pub k_norm_b: Vec<f32>,
}

pub(crate) struct NemoLayer {
    pub idx: Option<NemoIdx>,
    pub hc_attn: Hc,
    /// `None` for the layers without an FFN block.
    pub hc_ffn: Option<Hc>,
    pub moe: Option<NemoMoe>,
}

pub(crate) struct NemoModel {
    pub hc_head_read: Vec<f32>,
    pub layers: Vec<NemoLayer>,
    /// `attention.indexer.top_k`: contexts up to this length attend densely, exactly like llama.cpp.
    pub idx_top_k: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    /// `attention.layer_norm_epsilon` (the indexer's LayerNorms).
    pub idx_eps: f32,
    /// Per sequence, per attention layer: the indexer keys `[pos][idx_dim]` of every cached position.
    pub idx_keys: std::sync::Mutex<std::collections::HashMap<SeqId, Vec<Vec<f32>>>>,
}

/// Physical layers, the model extras, KV widths, initial recurrent states and snapshot bytes.
type NemoLoaded = (Vec<DesktopLayer>, NemoModel, Vec<usize>, Vec<Option<LayerRecurrentState>>, usize);

pub(super) fn load(
    gguf: &Gguf,
    cfg: &DesktopModelConfig,
    plan: &TieredPlan,
    next_bank_id: &mut usize,
) -> Result<NemoLoaded> {
    anyhow::ensure!(
        cfg.ssm_n_group == cfg.ssm_dt_rank
            && cfg.ssm_d_inner.is_multiple_of(cfg.ssm_dt_rank.max(1))
            && cfg.ssm_d_conv >= 2,
        "nemochonk: inconsistent Gated DeltaProduct geometry"
    );
    let (nk, nv) = (cfg.ssm_n_group, cfg.ssm_dt_rank);
    let (dk, dv) = (cfg.ssm_d_state, cfg.ssm_d_inner / nv);
    let (r, hidden) = (HOUSEHOLDER, cfg.hidden);
    let mut layers = Vec::with_capacity(cfg.n_layers);
    let mut extra = Vec::with_capacity(cfg.n_layers);
    let mut kv_dims = Vec::with_capacity(cfg.n_layers);
    let mut initial = Vec::with_capacity(cfg.n_layers);
    let mut snap = 0usize;
    for i in 0..cfg.n_layers {
        let b = format!("blk.{i}");
        let mut layer = DesktopLayer {
            has_pre_attn_norm: true,
            attn_norm_w: load_f32_vec(gguf, &format!("{b}.attn_norm.weight"))?,
            attn_norm_b: None,
            mixer: MixerProj::None,
            post_attn_norm_w: None,
            post_attn_norm_b: None,
            ffn_norm_w: load_opt_f32_vec(gguf, &format!("{b}.ffn_norm.weight"))?,
            ffn_norm_b: None,
            ffn: FfnProj::None,
            post_ffn_norm_w: None,
            post_ffn_norm_b: None,
        };
        if cfg.is_recurrent[i] {
            let mut mx = DeltaProductMixer {
                wq: HostWeight::load(gguf, &format!("{b}.attn_q.weight"), plan)?,
                wk: HostWeight::load(gguf, &format!("{b}.attn_k.weight"), plan)?,
                wv: HostWeight::load(gguf, &format!("{b}.attn_v.weight"), plan)?,
                wz: HostWeight::load(gguf, &format!("{b}.attn_gate.weight"), plan)?,
                w_alpha: HostWeight::load(gguf, &format!("{b}.ssm_alpha.weight"), plan)?,
                w_beta: HostWeight::load(gguf, &format!("{b}.ssm_beta.weight"), plan)?,
                w_out: HostWeight::load(gguf, &format!("{b}.attn_output.weight"), plan)?,
                a_neg: load_f32_vec(gguf, &format!("{b}.ssm_a.weight"))?,
                dt_bias: load_f32_vec(gguf, &format!("{b}.ssm_dt.bias"))?,
                conv_w: load_f32_vec(gguf, &format!("{b}.ssm_conv1d.weight"))?,
                norm_w: load_f32_vec(gguf, &format!("{b}.ssm_norm.weight"))?,
                d_conv: cfg.ssm_d_conv,
                n_k_heads: nk,
                n_v_heads: nv,
                head_k_dim: dk,
                head_v_dim: dv,
                householder: r,
            };
            let (vd, kd, cd) = (mx.value_dim(), mx.key_dim(), mx.conv_dim());
            anyhow::ensure!(
                mx.wq.n_out == kd
                    && mx.wk.n_out == r * kd
                    && mx.wv.n_out == r * vd
                    && mx.wz.n_out == vd
                    && mx.w_alpha.n_out == nv
                    && mx.w_beta.n_out == r * nv
                    && mx.w_out.n_in == vd
                    && mx.w_out.n_out == hidden
                    && mx.a_neg.len() == nv
                    && mx.dt_bias.len() == nv
                    && mx.conv_w.len() == cd * mx.d_conv
                    && mx.norm_w.len() == vd,
                "layer {i}: Gated DeltaProduct tensor shapes do not match the metadata"
            );
            // The file stores the conv channels `[q | k_0..k_{r-1} | v_0..v_{r-1}]`; the shared DeltaProduct kernels
            // (Dory2.0) use `[v_0.. | k_0.. | q]`, so permute the kernel rows once.
            let kc = mx.d_conv;
            let mut perm = vec![0.0f32; mx.conv_w.len()];
            let (q_ch, k_ch, v_ch) = (0, kd, kd + r * kd);
            for c in 0..r * vd {
                perm[c * kc..(c + 1) * kc].copy_from_slice(&mx.conv_w[(v_ch + c) * kc..(v_ch + c + 1) * kc]);
            }
            for c in 0..r * kd {
                let dst = r * vd + c;
                perm[dst * kc..(dst + 1) * kc].copy_from_slice(&mx.conv_w[(k_ch + c) * kc..(k_ch + c + 1) * kc]);
            }
            for c in 0..kd {
                let dst = r * vd + r * kd + c;
                perm[dst * kc..(dst + 1) * kc].copy_from_slice(&mx.conv_w[(q_ch + c) * kc..(q_ch + c + 1) * kc]);
            }
            mx.conv_w = perm;
            kv_dims.push(0);
            snap += (mx.conv_state_len() + mx.state_len()) * std::mem::size_of::<f32>();
            initial.push(Some(LayerRecurrentState {
                conv: vec![0.0; mx.conv_state_len()],
                delta_s: vec![0.0; mx.state_len()],
            }));
            layer.mixer = MixerProj::DeltaProduct(mx);
        } else {
            let n_kv = cfg.n_kv_heads_per_layer.get(i).copied().unwrap_or(cfg.n_kv_heads).max(1);
            layer.mixer = MixerProj::Attention(AttentionMixer {
                n_kv_heads: n_kv,
                qkv: QkvProj::Separate {
                    wq: HostWeight::load(gguf, &format!("{b}.attn_q.weight"), plan)?,
                    wk: HostWeight::load(gguf, &format!("{b}.attn_k.weight"), plan)?,
                    wv: HostWeight::load(gguf, &format!("{b}.attn_v.weight"), plan)?,
                    bq: None,
                    bk: None,
                    bv: None,
                },
                q_norm: None,
                k_norm: None,
                attn_gate: None,
                wo: HostWeight::load(gguf, &format!("{b}.attn_output.weight"), plan)?,
                bo: None,
                vres_blend: None,
                mimo: None,
            });
            kv_dims.push(n_kv * cfg.head_dim);
            initial.push(None);
        }
        let hc_attn = Hc::load(gguf, &b, "attn")?;
        let (mut hc_ffn, mut moe) = (None, None);
        if layer.ffn_norm_w.is_some() {
            hc_ffn = Some(Hc::load(gguf, &b, "ffn")?);
            if gguf.has_tensor(&format!("{b}.ffn_gate_inp.weight")) {
                let mut bank = |name: &str| -> Result<HostExpertBank> {
                    let id = *next_bank_id;
                    *next_bank_id += 1;
                    HostExpertBank::load(gguf, name, id, plan.vram_experts_for(name, i), plan.ram_experts_for(name, i))
                };
                let up_exps = bank(&format!("{b}.ffn_up_exps.weight"))?;
                let down_exps = bank(&format!("{b}.ffn_down_exps.weight"))?;
                let m = NemoMoe {
                    hc_moe_read: load_f32_vec(gguf, &format!("{b}.hc_moe_read.weight"))?,
                    pre_exp_norm: load_f32_vec(gguf, &format!("{b}.ffn_pre_exp_norm.weight"))?,
                    router: HostWeight::load(gguf, &format!("{b}.ffn_gate_inp.weight"), plan)?,
                    router_bias: load_f32_vec(gguf, &format!("{b}.exp_probs_b.bias"))?,
                    latent_down: HostWeight::load(gguf, &format!("{b}.ffn_latent_down.weight"), plan)?,
                    latent_up: HostWeight::load(gguf, &format!("{b}.ffn_latent_up.weight"), plan)?,
                    routed_norm: load_f32_vec(gguf, &format!("{b}.ffn_routed_norm.weight"))?,
                    up_exps,
                    down_exps,
                    sh_up: HostWeight::load(gguf, &format!("{b}.ffn_up_shexp.weight"), plan)?,
                    sh_down: HostWeight::load(gguf, &format!("{b}.ffn_down_shexp.weight"), plan)?,
                    top_k: cfg.n_experts_used_per_layer.get(i).copied().unwrap_or(cfg.n_experts_used),
                };
                anyhow::ensure!(
                    m.hc_moe_read.len() == N_STREAM
                        && m.router.n_out == cfg.n_experts
                        && m.router_bias.len() == cfg.n_experts
                        && m.latent_down.n_out == m.up_exps.n_in
                        && m.latent_up.n_in == m.down_exps.n_out
                        && m.routed_norm.len() == m.latent_down.n_out,
                    "layer {i}: latent MoE tensor shapes do not match the metadata"
                );
                moe = Some(m);
            } else {
                layer.ffn = FfnProj::Dense {
                    gate: None,
                    up: HostWeight::load(gguf, &format!("{b}.ffn_up.weight"), plan)?,
                    down: HostWeight::load(gguf, &format!("{b}.ffn_down.weight"), plan)?,
                    b_up: None,
                    b_down: None,
                    fused_gate_up: false,
                };
            }
        }
        let idx = if !cfg.is_recurrent[i] && gguf.has_tensor(&format!("{b}.indexer.attn_k.weight")) {
            Some(NemoIdx {
                q_b: HostWeight::load(gguf, &format!("{b}.indexer.attn_q_b.weight"), plan)?,
                attn_k: HostWeight::load(gguf, &format!("{b}.indexer.attn_k.weight"), plan)?,
                proj: HostWeight::load(gguf, &format!("{b}.indexer.proj.weight"), plan)?,
                q_norm_w: load_f32_vec(gguf, &format!("{b}.indexer.q_norm.weight"))?,
                q_norm_b: load_f32_vec(gguf, &format!("{b}.indexer.q_norm.bias"))?,
                k_norm_w: load_f32_vec(gguf, &format!("{b}.indexer.k_norm.weight"))?,
                k_norm_b: load_f32_vec(gguf, &format!("{b}.indexer.k_norm.bias"))?,
            })
        } else {
            None
        };
        extra.push(NemoLayer { idx, hc_attn, hc_ffn, moe });
        layers.push(layer);
    }
    let idx_top_k = gguf.arch_key("attention.indexer.top_k").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let au = |k: &str| gguf.arch_key(k).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let model = NemoModel {
        hc_head_read: load_f32_vec(gguf, "hc_head_read.weight")?,
        layers: extra,
        idx_top_k,
        idx_heads: au("attention.indexer.head_count"),
        idx_dim: au("attention.indexer.key_length"),
        idx_eps: gguf.arch_key("attention.layer_norm_epsilon").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
        idx_keys: Default::default(),
    };
    anyhow::ensure!(model.hc_head_read.len() == N_STREAM, "hc_head_read must hold {N_STREAM} weights");
    Ok((layers, model, kv_dims, initial, snap))
}

impl CpuGgufBackend {
    /// `sum_i w[i] * stream_i` per token (`streams` is `[t][stream][hidden]`), pre-norm.
    pub(super) fn nemo_read(streams: &[f32], w: &[f32], t_n: usize, h: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t_n * h];
        for t in 0..t_n {
            let dst = &mut out[t * h..(t + 1) * h];
            for (s, &ws) in w.iter().enumerate() {
                let src = &streams[(t * N_STREAM + s) * h..(t * N_STREAM + s + 1) * h];
                dst.iter_mut().zip(src).for_each(|(d, &v)| *d += ws * v);
            }
        }
        out
    }

    /// `stream_j <- sum_i mix[j][i] * stream_i + write[j] * update`.
    pub(super) fn nemo_write(streams: &mut [f32], hc: &Hc, update: &[f32], t_n: usize, h: usize) {
        let mut old = vec![0.0f32; N_STREAM * h];
        for t in 0..t_n {
            old.copy_from_slice(&streams[t * N_STREAM * h..(t + 1) * N_STREAM * h]);
            for j in 0..N_STREAM {
                let dst = &mut streams[(t * N_STREAM + j) * h..(t * N_STREAM + j + 1) * h];
                for (d, (u, o)) in dst.iter_mut().zip(update[t * h..(t + 1) * h].iter().zip(0..h)) {
                    let mut acc = hc.write[j] * u;
                    for i in 0..N_STREAM {
                        acc += hc.mix[j * N_STREAM + i] * old[i * h + o];
                    }
                    *d = acc;
                }
            }
        }
    }

    /// Indexer keys of the new tokens are stored; returns, per token, the cache positions it attends to when the
    /// context exceeds the indexer's `top_k` (`None`: dense attention, like llama.cpp while `n_kv <= top_k`).
    #[allow(clippy::too_many_arguments)]
    fn nemo_indexer_select(
        &self,
        m: &NemoModel,
        nl: &NemoLayer,
        accel: &dyn ComputeAccel,
        seq: SeqId,
        il: usize,
        xn: &[f32],
        t_n: usize,
        sp: usize,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let long = m.idx_top_k > 0 && sp + t_n > m.idx_top_k;
        let Some(ix) = &nl.idx else {
            anyhow::ensure!(!long, "nemochonk: layer {il} has no indexer tensors but the context exceeds top-k");
            return Ok(None);
        };
        let (dim, heads, h) = (m.idx_dim, m.idx_heads, self.cfg.hidden);
        let mut k = ix.attn_k.matmul(&self.gguf, accel, xn, t_n, self.n_threads)?;
        for row in k.chunks_exact_mut(dim) {
            layer_norm_row(row, &ix.k_norm_w, &ix.k_norm_b, m.idx_eps);
        }
        let keys = {
            let mut g = m.idx_keys.lock().unwrap_or_else(|e| e.into_inner());
            let per_layer = g.entry(seq).or_insert_with(|| vec![Vec::new(); self.layers.len()]);
            let kv = &mut per_layer[il];
            kv.truncate(sp * dim);
            anyhow::ensure!(kv.len() == sp * dim, "nemochonk: indexer keys of seq {seq} are behind position {sp}");
            kv.extend_from_slice(&k);
            if !long {
                return Ok(None);
            }
            kv.clone()
        };
        let mut q_in = xn.to_vec();
        for row in q_in.chunks_exact_mut(h) {
            layer_norm_row(row, &ix.q_norm_w, &ix.q_norm_b, m.idx_eps);
        }
        let q = ix.q_b.matmul(&self.gguf, accel, &q_in, t_n, self.n_threads)?;
        let mut w = ix.proj.matmul(&self.gguf, accel, xn, t_n, self.n_threads)?;
        let wscale = 1.0 / ((dim * heads) as f32).sqrt();
        w.iter_mut().for_each(|v| *v *= wscale);
        let mut out = Vec::with_capacity(t_n);
        for t in 0..t_n {
            let len = sp + t + 1;
            if len <= m.idx_top_k {
                out.push((0..len).collect());
                continue;
            }
            let mut scored: Vec<(f32, usize)> = (0..len)
                .map(|j| {
                    let kj = &keys[j * dim..(j + 1) * dim];
                    let mut sc = 0.0f32;
                    for hh in 0..heads {
                        let qh = &q[(t * heads + hh) * dim..(t * heads + hh + 1) * dim];
                        let dot: f32 = qh.iter().zip(kj).map(|(a, b)| a * b).sum();
                        sc += dot.max(0.0) * w[t * heads + hh];
                    }
                    (sc, j)
                })
                .collect();
            scored.select_nth_unstable_by(m.idx_top_k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut sel: Vec<usize> = scored[..m.idx_top_k].iter().map(|x| x.1).collect();
            sel.sort_unstable();
            out.push(sel);
        }
        Ok(Some(out))
    }

    /// MQA (one KV head) attention of every token over its selected cache positions.
    fn nemo_sparse_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        sel: &[Vec<usize>],
        n_qh: usize,
        hd: usize,
        scale: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; sel.len() * n_qh * hd];
        for (t, pos) in sel.iter().enumerate() {
            for h in 0..n_qh {
                let qh = &q[(t * n_qh + h) * hd..(t * n_qh + h + 1) * hd];
                let mut sc: Vec<f32> = pos
                    .iter()
                    .map(|&j| qh.iter().zip(&k[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for x in sc.iter_mut() {
                    *x = (*x - mx).exp();
                    sum += *x;
                }
                let dst = &mut out[(t * n_qh + h) * hd..(t * n_qh + h + 1) * hd];
                for (&j, &p) in pos.iter().zip(&sc) {
                    let vj = &v[j * hd..(j + 1) * hd];
                    dst.iter_mut().zip(vj).for_each(|(o, &x)| *o += p / sum * x);
                }
            }
        }
        out
    }

    /// The latent MoE of one layer: `cur` is the FFN-block input, `routed` the router / latent input.
    fn nemo_moe(
        &self,
        mx: &NemoMoe,
        accel: &dyn ComputeAccel,
        cur: &[f32],
        routed: &[f32],
        t_n: usize,
    ) -> Result<Vec<f32>> {
        let (h, nexp) = (self.cfg.hidden, self.cfg.n_experts);
        let lat = mx.latent_down.n_out;
        let logits = mx.router.matmul(&self.gguf, accel, routed, t_n, self.n_threads)?;
        let latent = mx.latent_down.matmul(&self.gguf, accel, routed, t_n, self.n_threads)?;
        let mut by_exp: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = std::collections::BTreeMap::new();
        for r in 0..t_n {
            let sel = route_experts(
                &logits[r * nexp..(r + 1) * nexp],
                Some(&mx.router_bias),
                mx.top_k,
                true,
                self.cfg.moe_norm_weights,
                self.cfg.expert_weights_scale,
            );
            for (e, w) in sel {
                by_exp.entry(e).or_default().push((r, w));
            }
        }
        let mut lat_out = vec![0.0f32; t_n * lat];
        for (e, rows) in by_exp {
            let mut gx = Vec::with_capacity(rows.len() * lat);
            for &(r, _) in &rows {
                gx.extend_from_slice(&latent[r * lat..(r + 1) * lat]);
            }
            let mut u =
                mx.up_exps.matmul_expert(&self.gguf, accel, &self.expert_lru, e, &gx, rows.len(), self.n_threads)?;
            squared_relu_clamped(&mut u, RELU_CLAMP);
            let d =
                mx.down_exps.matmul_expert(&self.gguf, accel, &self.expert_lru, e, &u, rows.len(), self.n_threads)?;
            for (gi, &(r, w)) in rows.iter().enumerate() {
                let dst = &mut lat_out[r * lat..(r + 1) * lat];
                dst.iter_mut().zip(&d[gi * lat..(gi + 1) * lat]).for_each(|(o, &v)| *o += w * v);
            }
        }
        for row in lat_out.chunks_exact_mut(lat) {
            rms_norm(row, &mx.routed_norm, self.cfg.eps);
        }
        let mut sh = mx.sh_up.matmul(&self.gguf, accel, cur, t_n, self.n_threads)?;
        squared_relu_clamped(&mut sh, RELU_CLAMP);
        let sh = mx.sh_down.matmul(&self.gguf, accel, &sh, t_n, self.n_threads)?;
        let mut out = mx.latent_up.matmul(&self.gguf, accel, &lat_out, t_n, self.n_threads)?;
        anyhow::ensure!(out.len() == t_n * h && sh.len() == out.len(), "latent MoE output size");
        out.iter_mut().zip(&sh).for_each(|(o, &s)| *o += s);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn nemo_layers(
        &self,
        cache: &mut SeqState,
        accel: &dyn ComputeAccel,
        it: &ForwardItem,
        mut x: Vec<f32>,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let m = self.nemochonk.as_ref().context("not a NemoChonk model")?;
        let (t_n, h) = (it.tokens.len(), self.cfg.hidden);
        let sp = it.start_pos;
        let mut streams = vec![0.0f32; t_n * N_STREAM * h];
        for t in 0..t_n {
            for s in 0..N_STREAM {
                streams[(t * N_STREAM + s) * h..(t * N_STREAM + s + 1) * h].copy_from_slice(&x[t * h..(t + 1) * h]);
            }
        }
        for (il, (lw, nl)) in self.layers.iter().zip(&m.layers).enumerate() {
            let xn = Self::nemo_read(&streams, &nl.hc_attn.read, t_n, h);
            let xn = self.apply_norm(accel, &xn, &lw.attn_norm_w, None, t_n, h, self.cfg.eps)?;
            let shortcut = match &nl.moe {
                Some(mx) => {
                    let s = Self::nemo_read(&streams, &mx.hc_moe_read, t_n, h);
                    Some(self.apply_norm(accel, &s, &mx.pre_exp_norm, None, t_n, h, self.cfg.eps)?)
                }
                None => None,
            };
            let o = match &lw.mixer {
                MixerProj::Attention(attn) => {
                    let (n_qh, hd) = (self.cfg.n_q_heads, self.cfg.head_dim);
                    let n_kvh = attn.n_kv_heads;
                    let kv_dim = n_kvh * hd;
                    let (q, _, k, vv) = self.project_qkv(attn, accel, &xn, t_n, None)?;
                    let need = (sp + t_n) * kv_dim;
                    if cache.k[il].len() < need {
                        cache.k[il].resize(need, 0.0);
                        cache.v[il].resize(need, 0.0);
                    }
                    cache.k[il][sp * kv_dim..need].copy_from_slice(&k);
                    cache.v[il][sp * kv_dim..need].copy_from_slice(&vv);
                    let sel = self.nemo_indexer_select(m, nl, accel, it.seq, il, &xn, t_n, sp)?;
                    let ao = match sel {
                        Some(sel) => Self::nemo_sparse_attention(
                            &q,
                            &cache.k[il],
                            &cache.v[il],
                            &sel,
                            n_qh,
                            hd,
                            self.cfg.attn_scale,
                        ),
                        None => Self::causal_attention(
                            &self.cfg,
                            accel,
                            &q,
                            &cache.k[il],
                            &cache.v[il],
                            t_n,
                            sp,
                            n_qh,
                            n_kvh,
                            None,
                        )?,
                    };
                    attn.wo.matmul(&self.gguf, accel, &ao, t_n, self.n_threads)?
                }
                MixerProj::DeltaProduct(dp) => {
                    let mut rec = cache.recurrent[il].take().context("missing DeltaProduct state")?;
                    let res = self.run_delta_product(dp, &mut rec, accel, &xn, t_n);
                    cache.recurrent[il] = Some(rec);
                    res?
                }
                _ => bail!("unexpected NemoChonk mixer"),
            };
            Self::nemo_write(&mut streams, &nl.hc_attn, &o, t_n, h);
            if let Some(hc) = &nl.hc_ffn {
                let fnorm = lw.ffn_norm_w.as_deref().context("ffn norm")?;
                let cur = Self::nemo_read(&streams, &hc.read, t_n, h);
                let cur = self.apply_norm(accel, &cur, fnorm, None, t_n, h, self.cfg.eps)?;
                let o = match (&nl.moe, &shortcut) {
                    (Some(mx), Some(sc)) => self.nemo_moe(mx, accel, &cur, sc, t_n)?,
                    _ => match &lw.ffn {
                        FfnProj::Dense { up, down, .. } => {
                            let mut u = up.matmul(&self.gguf, accel, &cur, t_n, self.n_threads)?;
                            squared_relu_clamped(&mut u, RELU_CLAMP);
                            down.matmul(&self.gguf, accel, &u, t_n, self.n_threads)?
                        }
                        _ => bail!("NemoChonk layer {il} has an FFN norm but no FFN"),
                    },
                };
                Self::nemo_write(&mut streams, hc, &o, t_n, h);
            }
        }
        if !it.need_logits {
            return Ok((vec![], None));
        }
        let fin = Self::nemo_read(&streams, &m.hc_head_read, t_n, h);
        let vocab = self.cfg.vocab;
        x.clear();
        let rows_in = if all_logits { &fin[..] } else { &fin[(t_n - 1) * h..t_n * h] };
        let flat = self.score_lm_head(accel, rows_in, if all_logits { t_n } else { 1 })?;
        Ok((flat.chunks_exact(vocab).map(|c| c.to_vec()).collect(), None))
    }

    /// NemoChonk forward of one chunk: prefill, decode, or (with `all_logits`) verify.
    pub(crate) fn forward_nemochonk(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let (t_n, h) = (it.tokens.len(), self.cfg.hidden);
        let mut x = vec![0.0f32; t_n * h];
        for (ti, &tok) in it.tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        for (off, flat) in &it.embed_overrides {
            for s in 0..flat.len() / h.max(1) {
                if off + s < t_n {
                    x[(off + s) * h..(off + s + 1) * h].copy_from_slice(&flat[s * h..(s + 1) * h]);
                }
            }
        }
        let n_layers = self.kv_dims.len();
        let mut cache =
            self.kv_caches.remove(&it.seq).unwrap_or_else(|| SeqState::new(n_layers, &self.initial_recurrent));
        if cache.len > it.start_pos {
            cache.truncate(it.start_pos, &self.kv_dims, self.has_recurrent, &self.initial_recurrent);
        }
        let res = self.nemo_layers(&mut cache, accel, it, x, all_logits);
        if res.is_ok() {
            cache.len = it.start_pos + t_n;
            cache.save_snapshot(cache.len, self.max_recurrent_snapshots);
        }
        self.kv_caches.insert(it.seq, cache);
        res
    }
}

/// In-place LayerNorm of one row with weight and bias.
pub(crate) fn layer_norm_row(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = (*v - mean) * inv * w[i] + b[i];
    }
}
