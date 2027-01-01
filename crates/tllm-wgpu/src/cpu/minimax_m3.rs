//! MiniMax-M3.1-Flash (`Arch::MiniMaxM3`, `minimax-m3`) reference forward pass and GPU descriptor.
//!
//! Matches `crates/tllm-cuda/src/minimax_m3.rs`:
//! - Dense GQA (`attention.head_count` / per-layer `attention.head_count_kv`, `attention.key_length`)
//!   with optional per-head QK-norm (`attn_q_norm.weight`, `attn_k_norm.weight`) and partial RoPE
//!   (NEOX by default).
//! - Phase 1: dense causal GQA (exact for `seq_len <= idx_top_k`, typically 2048).
//!   Phase 2 TODO: sparse indexer scoring & top-k selection for `seq_len > idx_top_k`.
//! - Leading dense FFN layers (`leading_dense_block_count`) + MoE layers with softmax or sigmoid
//!   gating (`expert_gating_func`), optional score-space router bias (`exp_probs_b.bias` /
//!   `ffn_gate_inp.bias`), `expert_weights_norm`, `expert_weights_scale`, and optional shared expert.
//! - SwiGLU-OAI activation (`minimax_swiglu_oai_f32` in `crates/tllm-cuda/src/minimax_m3.rs:349-415`):
//!   `g = min(gate, limit); u = clamp(up, -limit, limit); out = (g * sigmoid(alpha * g)) * (u + 1.0)`.

use super::*;
use tllm_gguf::Value;

fn arr_u64(g: &Gguf, k: &str, n: usize) -> Vec<u64> {
    match g.arch_key(k) {
        Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
        Some(v) => vec![v.as_u64().unwrap_or(0); n],
        None => vec![0; n],
    }
}

fn first_f64(g: &Gguf, k: &str) -> Option<f64> {
    match g.arch_key(k) {
        Some(Value::Array(a)) => a.first().and_then(Value::as_f64),
        Some(v) => v.as_f64(),
        None => None,
    }
}

fn first_tensor_name<'a>(g: &Gguf, candidates: &[&'a str]) -> Option<&'a str> {
    candidates.iter().copied().find(|n| g.has_tensor(n))
}

#[inline]
pub(crate) fn swiglu_oai_scalar(gate: f32, up: f32, alpha: f32, limit: f32) -> f32 {
    let g = if limit > 0.0 { gate.min(limit) } else { gate };
    let u = if limit > 0.0 { up.clamp(-limit, limit) } else { up };
    (g * sigmoid_f32(alpha * g)) * (u + 1.0)
}

pub(crate) fn swiglu_oai(gate: &[f32], up: &[f32], alpha: f32, limit: f32) -> Vec<f32> {
    gate.iter().zip(up).map(|(&g, &u)| swiglu_oai_scalar(g, u, alpha, limit)).collect()
}

/// Score-space biased top-k router matching `minimax_m3.rs` (`bias_on_logits = false`) and
/// `crate::moe_shaders::MOE_ROUTE_WGSL`.
pub(crate) fn route_experts_mm(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    use_sigmoid: bool,
    norm_weights: bool,
    weights_scale: f32,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    let probs: Vec<f32> = if use_sigmoid {
        logits.iter().map(|&l| sigmoid_f32(l)).collect()
    } else {
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
        let sum = exps.iter().sum::<f32>().max(1e-12);
        for e in &mut exps {
            *e /= sum;
        }
        exps
    };
    let mut scored: Vec<(usize, f32, f32)> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, p + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0), p))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.truncate(top_k.min(n));
    let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, p)| (i, p)).collect();
    if norm_weights {
        let sum = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        for (_, w) in &mut out {
            *w /= sum;
        }
    }
    let scale = if weights_scale != 0.0 { weights_scale } else { 1.0 };
    if scale != 1.0 {
        for (_, w) in &mut out {
            *w *= scale;
        }
    }
    out
}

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

#[allow(clippy::large_enum_variant)]
enum MmFfn {
    Dense {
        gate: HostWeight,
        up: HostWeight,
        down: HostWeight,
    },
    Moe {
        router: HostWeight,
        bias: Option<Vec<f32>>,
        gate_exps: HostExpertBank,
        up_exps: HostExpertBank,
        down_exps: HostExpertBank,
        shared: Option<(HostWeight, HostWeight, HostWeight)>,
    },
}

struct MmLayer {
    attn_norm: Vec<f32>,
    wq: HostWeight,
    wk: HostWeight,
    wv: HostWeight,
    wo: HostWeight,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    kv_heads: usize,
    ffn_norm: Vec<f32>,
    ffn: MmFfn,
}

pub(crate) struct MiniMaxM3Model {
    layers: Vec<MmLayer>,
    pub(crate) n_heads: usize,
    pub(crate) kv_heads: Vec<usize>,
    pub(crate) head_dim: usize,
    pub(crate) rope_dim: usize,
    pub(crate) rope_base: f64,
    pub(crate) rope_neox: bool,
    pub(crate) eps: f32,
    pub(crate) n_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) use_sigmoid: bool,
    pub(crate) norm_weights: bool,
    pub(crate) weights_scale: f32,
    pub(crate) swiglu_alpha: f32,
    pub(crate) swiglu_clamp: f32,
    pub(crate) idx_top_k: usize,
    pub(crate) idx_block_size: usize,
    pub(crate) kv_dims: Vec<usize>,
}

impl MiniMaxM3Model {
    pub(crate) fn load(
        gguf: &Gguf,
        cfg: &DesktopModelConfig,
        plan: &TieredPlan,
        next_bank_id: &mut usize,
        defer_ram: bool,
    ) -> Result<Self> {
        let gu = |k: &str| gguf.arch_key(k).and_then(Value::as_u64);
        let gf = |k: &str| gguf.arch_key(k).and_then(Value::as_f64);

        let n_layers = cfg.n_layers;
        let n_heads = cfg.n_q_heads;
        let head_dim = cfg.head_dim;
        if let Some(vd) = gu("attention.value_length") {
            anyhow::ensure!(vd as usize == head_dim, "minimax-m3: K/V head_dim mismatch ({head_dim} != {vd})");
        }
        let kv_heads: Vec<usize> = (0..n_layers)
            .map(|i| {
                let k = cfg.n_kv_heads_per_layer.get(i).copied().unwrap_or(n_heads);
                if k == 0 {
                    n_heads
                } else {
                    k
                }
            })
            .collect();
        for (il, &kvh) in kv_heads.iter().enumerate() {
            anyhow::ensure!(
                kvh > 0 && n_heads.is_multiple_of(kvh),
                "minimax-m3: layer {il} head_count {n_heads} not divisible by head_count_kv {kvh}"
            );
        }

        let rope_dim = cfg.rope_dim;
        anyhow::ensure!(
            rope_dim > 0 && rope_dim <= head_dim && rope_dim.is_multiple_of(2),
            "minimax-m3: invalid rope_dim {rope_dim} for head_dim {head_dim}"
        );
        let rope_neox = gguf.arch_key("rope.neox").and_then(Value::as_bool).unwrap_or(true);
        let raw_idx_top_k = gu("attention.indexer.top_k").unwrap_or(0) as usize;
        let idx_block_size = gu("attention.indexer.block_size").unwrap_or(1).max(1) as usize;
        let raw_ctx = gu("context_length").unwrap_or(1_048_576) as usize;
        let idx_top_k = if idx_block_size > 1 {
            let eff = raw_idx_top_k.saturating_mul(idx_block_size);
            if raw_ctx > 0 {
                eff.min(raw_ctx)
            } else {
                eff
            }
        } else {
            raw_idx_top_k
        };

        let n_leading_dense = gu("leading_dense_block_count").unwrap_or(0) as usize;
        let n_experts = cfg.n_experts;
        let top_k = cfg.n_experts_used;
        let mut expert_ff_len: Vec<usize> = arr_u64(gguf, "expert_feed_forward_length", n_layers)
            .into_iter()
            .take(n_layers)
            .map(|v| v as usize)
            .collect();
        expert_ff_len.resize(n_layers, 0);
        let is_moe_layer: Vec<bool> =
            (0..n_layers).map(|i| i >= n_leading_dense && n_experts > 0 && expert_ff_len[i] > 0).collect();
        let has_any_moe = is_moe_layer.iter().any(|&m| m);
        if has_any_moe {
            anyhow::ensure!(
                top_k > 0 && top_k <= n_experts && top_k <= 32,
                "minimax-m3: invalid MoE config (experts={n_experts}, top_k={top_k})"
            );
        }
        let has_any_bias = (0..n_layers).any(|i| {
            gguf.has_tensor(&format!("blk.{i}.exp_probs_b.bias"))
                || gguf.has_tensor(&format!("blk.{i}.ffn_gate_inp.bias"))
        });
        let use_sigmoid = match gu("expert_gating_func") {
            Some(1) => false,
            Some(2) => true,
            _ => has_any_bias || has_any_moe,
        };
        let norm_weights = gguf.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true);
        let weights_scale = gf("expert_weights_scale").unwrap_or(1.0) as f32;
        let swiglu_alpha = first_f64(gguf, "swiglu_alpha").or_else(|| gf("ffn_swiglu_alpha")).unwrap_or(1.702) as f32;
        let swiglu_clamp = first_f64(gguf, "swiglu_clamp")
            .or_else(|| first_f64(gguf, "swiglu_limit"))
            .or_else(|| first_f64(gguf, "swiglu_clamp_exp"))
            .or_else(|| gf("ffn_clamp_threshold"))
            .unwrap_or(7.0) as f32;

        let mut layers = Vec::with_capacity(n_layers);
        let mut kv_dims = Vec::with_capacity(n_layers);
        for (il, &kvh) in kv_heads.iter().enumerate() {
            let p = format!("blk.{il}");
            let attn_norm = load_f32_vec(gguf, &format!("{p}.attn_norm.weight"))?;
            let ffn_norm = load_f32_vec(gguf, &format!("{p}.ffn_norm.weight"))?;
            let wq = HostWeight::load(gguf, &format!("{p}.attn_q.weight"), plan)?;
            let wk = HostWeight::load(gguf, &format!("{p}.attn_k.weight"), plan)?;
            let wv = HostWeight::load(gguf, &format!("{p}.attn_v.weight"), plan)?;
            let wo = HostWeight::load(gguf, &format!("{p}.attn_output.weight"), plan)?;
            let q_norm = load_opt_f32_vec(gguf, &format!("{p}.attn_q_norm.weight"))?;
            if let Some(qn) = &q_norm {
                anyhow::ensure!(
                    qn.len() == head_dim,
                    "minimax-m3: layer {il} attn_q_norm.weight len {} != head_dim {head_dim}",
                    qn.len()
                );
            }
            let k_norm = load_opt_f32_vec(gguf, &format!("{p}.attn_k_norm.weight"))?;
            if let Some(kn) = &k_norm {
                anyhow::ensure!(
                    kn.len() == head_dim,
                    "minimax-m3: layer {il} attn_k_norm.weight len {} != head_dim {head_dim}",
                    kn.len()
                );
            }
            let ffn = if is_moe_layer[il] {
                let router = HostWeight::load(gguf, &format!("{p}.ffn_gate_inp.weight"), plan)?;
                let b0 = format!("{p}.exp_probs_b.bias");
                let b1 = format!("{p}.ffn_gate_inp.bias");
                let bias = first_tensor_name(gguf, &[&b0, &b1]).map(|n| load_f32_vec(gguf, n)).transpose()?;
                let mut bank = |name: &str| -> Result<HostExpertBank> {
                    let bid = *next_bank_id;
                    *next_bank_id += 1;
                    HostExpertBank::load_opt(
                        gguf,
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
                let sh_g_name = format!("{p}.ffn_gate_shexp.weight");
                let shared = if gguf.has_tensor(&sh_g_name) {
                    Some((
                        HostWeight::load(gguf, &sh_g_name, plan)?,
                        HostWeight::load(gguf, &format!("{p}.ffn_up_shexp.weight"), plan)?,
                        HostWeight::load(gguf, &format!("{p}.ffn_down_shexp.weight"), plan)?,
                    ))
                } else {
                    None
                };
                MmFfn::Moe { router, bias, gate_exps, up_exps, down_exps, shared }
            } else {
                MmFfn::Dense {
                    gate: HostWeight::load(gguf, &format!("{p}.ffn_gate.weight"), plan)?,
                    up: HostWeight::load(gguf, &format!("{p}.ffn_up.weight"), plan)?,
                    down: HostWeight::load(gguf, &format!("{p}.ffn_down.weight"), plan)?,
                }
            };
            kv_dims.push(kvh * head_dim);
            layers.push(MmLayer { attn_norm, wq, wk, wv, wo, q_norm, k_norm, kv_heads: kvh, ffn_norm, ffn });
        }

        Ok(Self {
            layers,
            n_heads,
            kv_heads,
            head_dim,
            rope_dim,
            rope_base: cfg.rope_base,
            rope_neox,
            eps: cfg.eps,
            n_experts,
            top_k,
            use_sigmoid,
            norm_weights,
            weights_scale,
            swiglu_alpha,
            swiglu_clamp,
            idx_top_k,
            idx_block_size,
            kv_dims,
        })
    }
}

impl CpuGgufBackend {
    pub(crate) fn forward_minimax_m3(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let m = self.minimax_m3.take().context("missing MiniMaxM3Model")?;
        let n_layers = m.layers.len();
        let mut cache =
            self.kv_caches.remove(&it.seq).unwrap_or_else(|| SeqState::new(n_layers, &self.initial_recurrent));
        let r = self.minimax_m3_forward_inner(&m, &mut cache, it, accel, all_logits);
        self.kv_caches.insert(it.seq, cache);
        self.minimax_m3 = Some(m);
        r
    }

    fn minimax_m3_forward_inner(
        &self,
        m: &MiniMaxM3Model,
        cache: &mut SeqState,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let t_n = it.tokens.len();
        let n = self.cfg.hidden;
        let start = it.start_pos;
        let eps = m.eps;
        let (nh, hd) = (m.n_heads, m.head_dim);
        let q_dim = nh * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let limit = m.swiglu_clamp.max(0.0);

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

        for (il, layer) in m.layers.iter().enumerate() {
            let kvh = layer.kv_heads;
            let kvd = kvh * hd;
            let group = (nh / kvh).max(1);

            let mut xn = x.clone();
            for t in 0..t_n {
                rms_norm(&mut xn[t * n..(t + 1) * n], &layer.attn_norm, eps);
            }
            let mut q = layer.wq.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
            let mut k = layer.wk.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
            let v = layer.wv.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;

            if let Some(qn) = &layer.q_norm {
                for r in 0..t_n * nh {
                    rms_norm(&mut q[r * hd..(r + 1) * hd], qn, eps);
                }
            }
            if let Some(kn) = &layer.k_norm {
                for r in 0..t_n * kvh {
                    rms_norm(&mut k[r * hd..(r + 1) * hd], kn, eps);
                }
            }
            for t in 0..t_n {
                let pos = start + t;
                for h in 0..nh {
                    rope_pairs(
                        &mut q[(t * nh + h) * hd..(t * nh + h + 1) * hd],
                        pos,
                        m.rope_dim,
                        m.rope_base,
                        m.rope_neox,
                    );
                }
                for h in 0..kvh {
                    rope_pairs(
                        &mut k[(t * kvh + h) * hd..(t * kvh + h + 1) * hd],
                        pos,
                        m.rope_dim,
                        m.rope_base,
                        m.rope_neox,
                    );
                }
            }
            for t in 0..t_n {
                let pos = start + t;
                cache.k[il][pos * kvd..(pos + 1) * kvd].copy_from_slice(&k[t * kvd..(t + 1) * kvd]);
                cache.v[il][pos * kvd..(pos + 1) * kvd].copy_from_slice(&v[t * kvd..(t + 1) * kvd]);
            }

            let mut attn_out = vec![0.0f32; t_n * q_dim];
            for t in 0..t_n {
                let p = start + t;
                for h in 0..nh {
                    let kh = (h / group).min(kvh - 1);
                    let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                    let mut scores: Vec<f32> = (0..=p)
                        .map(|j| {
                            let kr = &cache.k[il][j * kvd + kh * hd..j * kvd + (kh + 1) * hd];
                            qh.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum.max(1e-30);
                    let dst = &mut attn_out[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                    for (j, &s) in scores.iter().enumerate() {
                        let w = s * inv;
                        let vr = &cache.v[il][j * kvd + kh * hd..j * kvd + (kh + 1) * hd];
                        for d in 0..hd {
                            dst[d] += w * vr[d];
                        }
                    }
                }
            }
            let attn_proj = layer.wo.matmul(&self.gguf, accel, &attn_out, t_n, self.n_threads)?;
            add_assign(&mut x, &attn_proj);

            let mut xn = x.clone();
            for t in 0..t_n {
                rms_norm(&mut xn[t * n..(t + 1) * n], &layer.ffn_norm, eps);
            }
            let ffn_out = match &layer.ffn {
                MmFfn::Dense { gate, up, down } => {
                    let g = gate.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                    let u = up.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                    let mid = swiglu_oai(&g, &u, m.swiglu_alpha, limit);
                    down.matmul(&self.gguf, accel, &mid, t_n, self.n_threads)?
                }
                MmFfn::Moe { router, bias, gate_exps, up_exps, down_exps, shared } => {
                    let logits = router.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                    let mut out = vec![0.0f32; t_n * n];
                    for t in 0..t_n {
                        let row_in = &xn[t * n..(t + 1) * n];
                        let sel = route_experts_mm(
                            &logits[t * m.n_experts..(t + 1) * m.n_experts],
                            bias.as_deref(),
                            m.top_k,
                            m.use_sigmoid,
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
                            let mid = swiglu_oai(&g, &u, m.swiglu_alpha, limit);
                            let d = down_exps.matmul_expert(
                                &self.gguf,
                                accel,
                                &self.expert_lru,
                                e,
                                &mid,
                                1,
                                self.n_threads,
                            )?;
                            for i in 0..n {
                                out[t * n + i] += w * d[i];
                            }
                        }
                    }
                    if let Some((sg, su, sd)) = shared {
                        let g = sg.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                        let u = su.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                        let mid = swiglu_oai(&g, &u, m.swiglu_alpha, limit);
                        let sh = sd.matmul(&self.gguf, accel, &mid, t_n, self.n_threads)?;
                        add_assign(&mut out, &sh);
                    }
                    out
                }
            };
            add_assign(&mut x, &ffn_out);
        }

        cache.len = target;
        if !it.need_logits {
            return Ok((vec![], None));
        }
        let rows: Vec<usize> = if all_logits { (0..t_n).collect() } else { vec![t_n - 1] };
        let mut sel = Vec::with_capacity(rows.len() * n);
        for &r in &rows {
            sel.extend_from_slice(&x[r * n..(r + 1) * n]);
        }
        let flat = self.score_lm_head(accel, &sel, rows.len())?;
        let vocab = self.cfg.vocab;
        Ok((flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect(), None))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GPU graph description (consumed by `gpu_minimax_m3.rs`).
// ---------------------------------------------------------------------------------------------------------------

fn wref(w: &HostWeight) -> InkWRef {
    InkWRef { name: w.name.clone(), n_in: w.n_in, n_out: w.n_out }
}

pub(crate) enum MmFfnDesc {
    Dense {
        gate: InkWRef,
        up: InkWRef,
        down: InkWRef,
    },
    Moe {
        router: InkWRef,
        bias: Vec<f32>,
        has_bias: bool,
        gate: String,
        up: String,
        down: String,
        n_ff: usize,
        shared: Option<(InkWRef, InkWRef, InkWRef)>,
    },
}

pub(crate) struct MmLayerDesc {
    pub attn_norm: Vec<f32>,
    pub wq: InkWRef,
    pub wk: InkWRef,
    pub wv: InkWRef,
    pub wo: InkWRef,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub kv_heads: usize,
    pub ffn_norm: Vec<f32>,
    pub ffn: MmFfnDesc,
}

pub(crate) struct MmDesc {
    pub layers: Vec<MmLayerDesc>,
    pub output_norm: Vec<f32>,
    pub lm_head: InkWRef,
    pub hidden: usize,
    pub eps: f32,
    pub n_heads: usize,
    pub max_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f64,
    pub rope_neox: bool,
    pub n_experts: usize,
    pub top_k: usize,
    pub use_sigmoid: bool,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub swiglu_alpha: f32,
    pub swiglu_clamp: f32,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub max_context: usize,
    // Retained for phase 2 sparse indexer scoring & top-k selection (`seq_len > idx_top_k`).
    #[allow(dead_code)]
    pub idx_top_k: usize,
    #[allow(dead_code)]
    pub idx_block_size: usize,
}

impl CpuGgufBackend {
    pub(crate) fn minimax_m3_desc(&self) -> Option<MmDesc> {
        let m = self.minimax_m3.as_ref()?;
        let cfg = &self.cfg;
        let output_norm = self.output_norm_w.clone()?;
        let mut layers = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            let ffn = match &l.ffn {
                MmFfn::Dense { gate, up, down } => {
                    MmFfnDesc::Dense { gate: wref(gate), up: wref(up), down: wref(down) }
                }
                MmFfn::Moe { router, bias, gate_exps, up_exps, down_exps, shared } => MmFfnDesc::Moe {
                    router: wref(router),
                    bias: bias.clone().unwrap_or_else(|| vec![0.0; router.n_out]),
                    has_bias: bias.is_some(),
                    gate: gate_exps.name.clone(),
                    up: up_exps.name.clone(),
                    down: down_exps.name.clone(),
                    n_ff: down_exps.n_in,
                    shared: shared.as_ref().map(|(g, u, d)| (wref(g), wref(u), wref(d))),
                },
            };
            layers.push(MmLayerDesc {
                attn_norm: l.attn_norm.clone(),
                wq: wref(&l.wq),
                wk: wref(&l.wk),
                wv: wref(&l.wv),
                wo: wref(&l.wo),
                q_norm: l.q_norm.clone(),
                k_norm: l.k_norm.clone(),
                kv_heads: l.kv_heads,
                ffn_norm: l.ffn_norm.clone(),
                ffn,
            });
        }
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        Some(MmDesc {
            layers,
            output_norm,
            lm_head: wref(lm),
            hidden: cfg.hidden,
            eps: m.eps,
            n_heads: m.n_heads,
            max_kv_heads: m.kv_heads.iter().copied().max().unwrap_or(1).max(1),
            head_dim: m.head_dim,
            rope_dim: m.rope_dim,
            rope_base: m.rope_base,
            rope_neox: m.rope_neox,
            n_experts: m.n_experts.max(1),
            top_k: m.top_k,
            use_sigmoid: m.use_sigmoid,
            norm_weights: m.norm_weights,
            weights_scale: m.weights_scale,
            swiglu_alpha: m.swiglu_alpha,
            swiglu_clamp: m.swiglu_clamp,
            vocab: cfg.vocab,
            vocab_unpadded: cfg.vocab_unpadded,
            max_context: cfg.max_context,
            idx_top_k: m.idx_top_k,
            idx_block_size: m.idx_block_size,
        })
    }

    /// Raw token embeddings `[tokens.len() * hidden]` for one GPU batch (with `embed_overrides` applied).
    pub(crate) fn minimax_m3_prepare(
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tllm_gguf::write::Builder;

    pub(crate) const HIDDEN: usize = 32;
    pub(crate) const VOCAB: usize = 24;
    pub(crate) const NH: usize = 4;
    pub(crate) const HD: usize = 8;
    pub(crate) const ROPE: usize = 4;
    pub(crate) const N_LAYERS: usize = 3;
    pub(crate) const N_NEXTN: usize = 1;
    pub(crate) const N_DENSE: usize = 1;
    pub(crate) const DENSE_FF: usize = 24;
    pub(crate) const EXP_FF: usize = 16;
    pub(crate) const N_EXP: usize = 6;
    pub(crate) const TOP_K: usize = 2;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    pub(crate) fn build_synthetic_minimax_m3_gguf(
        tag: &str,
        use_sigmoid: bool,
        with_shared: bool,
    ) -> std::path::PathBuf {
        let pat = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.37).cos()) * 0.18 + 0.03 * ((i as f32 * seed).sin())).collect()
        };
        let mut b = Builder::new()
            .kv("general.architecture", Value::String("minimax-m3".into()))
            .kv("minimax-m3.block_count", Value::U32((N_LAYERS + N_NEXTN) as u32))
            .kv("minimax-m3.nextn_predict_layers", Value::U32(N_NEXTN as u32))
            .kv("minimax-m3.embedding_length", Value::U32(HIDDEN as u32))
            .kv("minimax-m3.context_length", Value::U32(4096))
            .kv("minimax-m3.vocab_size", Value::U32(VOCAB as u32))
            .kv("minimax-m3.attention.head_count", Value::U32(NH as u32))
            .kv(
                "minimax-m3.attention.head_count_kv",
                Value::Array(vec![Value::U32(2), Value::U32(1), Value::U32(2), Value::U32(2)]),
            )
            .kv("minimax-m3.attention.key_length", Value::U32(HD as u32))
            .kv("minimax-m3.attention.value_length", Value::U32(HD as u32))
            .kv("minimax-m3.attention.layer_norm_rms_epsilon", Value::F32(1e-6))
            .kv("minimax-m3.attention.indexer.top_k", Value::U32(16))
            .kv("minimax-m3.attention.indexer.block_size", Value::U32(128))
            .kv("minimax-m3.rope.dimension_count", Value::U32(ROPE as u32))
            .kv("minimax-m3.rope.freq_base", Value::F32(1_000_000.0))
            .kv("minimax-m3.rope.neox", Value::Bool(true))
            .kv("minimax-m3.leading_dense_block_count", Value::U32(N_DENSE as u32))
            .kv("minimax-m3.feed_forward_length", Value::U32(DENSE_FF as u32))
            .kv("minimax-m3.expert_count", Value::U32(N_EXP as u32))
            .kv("minimax-m3.expert_used_count", Value::U32(TOP_K as u32))
            .kv("minimax-m3.expert_shared_count", Value::U32(u32::from(with_shared)))
            .kv("minimax-m3.expert_feed_forward_length", Value::U32(EXP_FF as u32))
            .kv("minimax-m3.expert_gating_func", Value::U32(if use_sigmoid { 2 } else { 1 }))
            .kv("minimax-m3.expert_weights_norm", Value::Bool(true))
            .kv("minimax-m3.expert_weights_scale", Value::F32(1.5))
            .kv("minimax-m3.swiglu_alpha", Value::F32(1.702))
            .kv("minimax-m3.swiglu_limit", Value::F32(7.0));

        let mut seed = 1.0f32;
        let mut w = |b: Builder, name: &str, dims: &[u64]| -> Builder {
            seed += 1.0;
            let n: usize = dims.iter().map(|&d| d as usize).product();
            b.tensor(name, dims, GgmlType::F32, f32_bytes(&pat(n, seed)))
        };
        let ones = |n: usize| f32_bytes(&vec![1.0f32; n]);
        b = w(b, "token_embd.weight", &[HIDDEN as u64, VOCAB as u64]);
        b = w(b, "output.weight", &[HIDDEN as u64, VOCAB as u64]);
        b = b.tensor(
            "output_norm.weight",
            &[HIDDEN as u64],
            GgmlType::F32,
            f32_bytes(&pat(HIDDEN, 5.0).iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
        );
        let kvh_per = [2usize, 1, 2];
        for (l, &kvh) in kvh_per.iter().enumerate() {
            let p = format!("blk.{l}");
            b = b.tensor(&format!("{p}.attn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            b = b.tensor(&format!("{p}.ffn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            b = w(b, &format!("{p}.attn_q.weight"), &[HIDDEN as u64, (NH * HD) as u64]);
            b = w(b, &format!("{p}.attn_k.weight"), &[HIDDEN as u64, (kvh * HD) as u64]);
            b = w(b, &format!("{p}.attn_v.weight"), &[HIDDEN as u64, (kvh * HD) as u64]);
            b = w(b, &format!("{p}.attn_output.weight"), &[(NH * HD) as u64, HIDDEN as u64]);
            if l % 2 == 0 {
                b = b.tensor(
                    &format!("{p}.attn_q_norm.weight"),
                    &[HD as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(HD, 11.0).iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
                );
                b = b.tensor(
                    &format!("{p}.attn_k_norm.weight"),
                    &[HD as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(HD, 13.0).iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
                );
            }
            if l < N_DENSE {
                b = w(b, &format!("{p}.ffn_gate.weight"), &[HIDDEN as u64, DENSE_FF as u64]);
                b = w(b, &format!("{p}.ffn_up.weight"), &[HIDDEN as u64, DENSE_FF as u64]);
                b = w(b, &format!("{p}.ffn_down.weight"), &[DENSE_FF as u64, HIDDEN as u64]);
            } else {
                b = w(b, &format!("{p}.ffn_gate_inp.weight"), &[HIDDEN as u64, N_EXP as u64]);
                let bias_name = if l == 1 { format!("{p}.exp_probs_b.bias") } else { format!("{p}.ffn_gate_inp.bias") };
                b = b.tensor(&bias_name, &[N_EXP as u64], GgmlType::F32, f32_bytes(&pat(N_EXP, 3.0)));
                b = w(b, &format!("{p}.ffn_gate_exps.weight"), &[HIDDEN as u64, EXP_FF as u64, N_EXP as u64]);
                b = w(b, &format!("{p}.ffn_up_exps.weight"), &[HIDDEN as u64, EXP_FF as u64, N_EXP as u64]);
                b = w(b, &format!("{p}.ffn_down_exps.weight"), &[EXP_FF as u64, HIDDEN as u64, N_EXP as u64]);
                if with_shared {
                    b = w(b, &format!("{p}.ffn_gate_shexp.weight"), &[HIDDEN as u64, EXP_FF as u64]);
                    b = w(b, &format!("{p}.ffn_up_shexp.weight"), &[HIDDEN as u64, EXP_FF as u64]);
                    b = w(b, &format!("{p}.ffn_down_shexp.weight"), &[EXP_FF as u64, HIDDEN as u64]);
                }
            }
        }
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — synthetic unit test fixture
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-mm3-{tag}-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minimax-m3.gguf");
        std::fs::write(&path, b.build()).unwrap();
        path
    }

    pub(crate) fn item(seq: u64, tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
        ForwardItem { seq, tokens, start_pos, block_table: vec![0], need_logits: true, embed_overrides: vec![] }
    }

    #[test]
    fn minimax_m3_config_and_swiglu_oai_parity() {
        let path = build_synthetic_minimax_m3_gguf("cfg", true, true);
        let be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        assert_eq!(be.cfg.family, Family::MiniMaxM3);
        assert_eq!(be.cfg.n_layers, N_LAYERS);
        assert_eq!(be.cfg.max_context, 2048); // 16 * 128
        assert_eq!(be.cfg.n_kv_heads_per_layer, vec![2, 1, 2]);
        assert_eq!(be.kv_dims, vec![2 * HD, HD, 2 * HD]);
        assert_eq!(be.cfg.moe_gating, MoeGating::Sigmoid);
        assert!(be.cfg.moe_norm_weights);
        assert_eq!(be.cfg.expert_weights_scale, 1.5);
        assert_eq!(be.cfg.swiglu_clamp, 7.0);
        assert_eq!(be.minimax_m3.as_ref().unwrap().swiglu_alpha, 1.702);
        assert_eq!(be.minimax_m3.as_ref().unwrap().idx_top_k, 2048);

        // Exact SwiGLU-OAI parity checks vs minimax_swiglu_oai_f32 formula.
        let alpha = 1.702f32;
        let limit = 7.0f32;
        for &(g, u) in &[(0.0f32, 0.0f32), (10.0, 12.0), (-2.0, -12.0), (3.5, -1.5)] {
            let gc = g.min(limit);
            let uc = u.clamp(-limit, limit);
            let want = (gc * (1.0 / (1.0 + (-alpha * gc).exp()))) * (uc + 1.0);
            let got = swiglu_oai_scalar(g, u, alpha, limit);
            assert!((got - want).abs() < 1e-6, "g={g} u={u}: got={got} want={want}");
        }
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn minimax_m3_routing_matches_sigmoid_and_softmax() {
        let logits = [0.2f32, 1.5, -0.5, 0.8, 1.1, -1.2];
        let bias = [2.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
        let sig = route_experts_mm(&logits, Some(&bias), 2, true, true, 1.5);
        assert_eq!(sig.len(), 2);
        assert_eq!(sig[0].0, 0, "score-space bias should pick expert 0 first");
        let wsum: f32 = sig.iter().map(|x| x.1).sum();
        assert!((wsum - 1.5).abs() < 1e-5, "normalized+scaled sum={wsum}");

        let sm = route_experts_mm(&logits, None, 2, false, false, 1.0);
        assert_eq!(sm.len(), 2);
        assert_eq!(sm[0].0, 1);
        assert_eq!(sm[1].0, 4);
    }
}
