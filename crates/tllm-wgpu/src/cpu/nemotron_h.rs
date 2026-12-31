//! NVIDIA Nemotron-H (`nemotron_h`, `nemotron_h_moe`) CPU reference: Mamba-2 selective-scan mixer
//! and the per-layer loader. Ported from llama.cpp (`src/models/nemotron-h.cpp`,
//! `src/models/mamba-base.cpp::build_mamba2_layer`, `ggml_compute_forward_ssm_scan_f32`).
//!
//! Every Nemotron-H layer is a single pre-norm residual block, `x += mixer(rms_norm(x))`, where the
//! mixer is a Mamba-2 SSM, a NoPE GQA attention, or a sigmoid-routed squared-ReLU MoE (+ ungated shared expert):
//!
//! ```text
//! zxbcdt = ssm_in(x)                         [z (d_inner) | xBC (d_inner + 2*G*N) | dt (H)]
//! xBC    = silu(causal_conv1d(xBC) + bias)   (kernel d_conv, state = last d_conv-1 raw inputs)
//! x, B, C = split(xBC)                       (x: H heads of P = d_inner / H; B, C: G groups of N)
//! dt     = softplus(dt + dt_bias);  dA = exp(dt * A_h)          (A_h = -exp(A_log) < 0, per head)
//! s     <- s * dA + B_g * (x * dt);  y = s . C_g + D_h * x      (per head h, row p, group g = h / (H / G))
//! y      = rms_norm_group(y * silu(z)) * ssm_norm               (G groups of d_inner / G)
//! out    = ssm_out(y)
//! ```
//!
//! State layout (shared with the GPU kernels): conv `[(d_conv - 1), conv_dim]` oldest row first;
//! SSM `[H, P, N]` with `N` fastest (`delta_s`).

use super::*;
use crate::config::NemotronLayer;

pub(super) struct Mamba2Mixer {
    pub in_proj: HostWeight,
    /// Depthwise causal conv1d kernel `[conv_dim, d_conv]` row-major.
    pub conv_w: Vec<f32>,
    pub conv_b: Option<Vec<f32>>,
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)` per head.
    pub a: Vec<f32>,
    pub d: Vec<f32>,
    /// Grouped RMS-norm weight `[n_group, d_inner / n_group]`.
    pub norm_w: Vec<f32>,
    pub out_proj: HostWeight,
    pub d_conv: usize,
    pub d_inner: usize,
    pub d_state: usize,
    pub n_group: usize,
    pub n_head: usize,
    pub head_dim: usize,
}

impl Mamba2Mixer {
    pub(super) fn conv_dim(&self) -> usize {
        self.d_inner + 2 * self.n_group * self.d_state
    }
    pub(super) fn conv_state_len(&self) -> usize {
        self.d_conv.saturating_sub(1) * self.conv_dim()
    }
    pub(super) fn ssm_state_len(&self) -> usize {
        self.n_head * self.head_dim * self.d_state
    }
}

/// Load one Nemotron-H layer: `(layer, kv_dim, recurrent state, snapshot bytes)`.
pub(super) fn load_layer(
    gguf: &Gguf,
    cfg: &DesktopModelConfig,
    plan: &TieredPlan,
    i: usize,
    next_bank_id: &mut usize,
) -> Result<(DesktopLayer, usize, Option<LayerRecurrentState>, usize)> {
    let p = format!("blk.{i}");
    let attn_norm_w = load_f32_vec(gguf, &format!("{p}.attn_norm.weight"))
        .with_context(|| format!("missing attn norm weight on Nemotron-H layer {i}"))?;
    let kind = cfg.nemotron_layers.get(i).copied().context("Nemotron-H layer kind table is short")?;
    let mut layer = DesktopLayer {
        has_pre_attn_norm: true,
        attn_norm_w: attn_norm_w.clone(),
        attn_norm_b: None,
        mixer: MixerProj::None,
        post_attn_norm_w: None,
        post_attn_norm_b: None,
        ffn_norm_w: None,
        ffn_norm_b: None,
        ffn: FfnProj::None,
        post_ffn_norm_w: None,
        post_ffn_norm_b: None,
    };
    match kind {
        NemotronLayer::Mamba => {
            let in_proj = HostWeight::load(gguf, &format!("{p}.ssm_in.weight"), plan)?;
            let out_proj = HostWeight::load(gguf, &format!("{p}.ssm_out.weight"), plan)?;
            let n_head = cfg.ssm_dt_rank.max(1);
            let d_inner = cfg.ssm_d_inner;
            let n_group = cfg.ssm_n_group.max(1);
            let d_state = cfg.ssm_d_state.max(1);
            let d_conv = cfg.ssm_d_conv.max(1);
            if !d_inner.is_multiple_of(n_head) || !d_inner.is_multiple_of(n_group) || !n_head.is_multiple_of(n_group) {
                bail!("layer {i}: Mamba-2 geometry d_inner={d_inner} heads={n_head} groups={n_group} is inconsistent");
            }
            let conv_dim = d_inner + 2 * n_group * d_state;
            let d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;
            if in_proj.n_out != d_in_proj {
                bail!("layer {i} ssm_in n_out={} != expected {d_in_proj}", in_proj.n_out);
            }
            if out_proj.n_in != d_inner || out_proj.n_out != cfg.hidden {
                bail!("layer {i} ssm_out is {}x{}, expected {d_inner}x{}", out_proj.n_in, out_proj.n_out, cfg.hidden);
            }
            let conv_w = load_f32_vec(gguf, &format!("{p}.ssm_conv1d.weight"))?;
            if conv_w.len() != conv_dim * d_conv {
                bail!("layer {i} ssm_conv1d.weight len={} != {}", conv_w.len(), conv_dim * d_conv);
            }
            let conv_b = load_opt_f32_vec(gguf, &format!("{p}.ssm_conv1d.bias"))?;
            let dt_bias = load_f32_vec(gguf, &format!("{p}.ssm_dt.bias"))?;
            let a = load_f32_vec(gguf, &format!("{p}.ssm_a"))?;
            let d = load_f32_vec(gguf, &format!("{p}.ssm_d"))?;
            let norm_w = load_f32_vec(gguf, &format!("{p}.ssm_norm.weight"))?;
            if dt_bias.len() != n_head || a.len() != n_head || d.len() != n_head || norm_w.len() != d_inner {
                bail!("layer {i}: Mamba-2 per-head tensors have the wrong length (heads={n_head})");
            }
            let mx = Mamba2Mixer {
                in_proj,
                conv_w,
                conv_b,
                dt_bias,
                a,
                d,
                norm_w,
                out_proj,
                d_conv,
                d_inner,
                d_state,
                n_group,
                n_head,
                head_dim: d_inner / n_head,
            };
            let rec =
                LayerRecurrentState { conv: vec![0.0; mx.conv_state_len()], delta_s: vec![0.0; mx.ssm_state_len()] };
            let snap = (mx.conv_state_len() + mx.ssm_state_len()) * std::mem::size_of::<f32>();
            layer.mixer = MixerProj::Mamba2(mx);
            Ok((layer, 0, Some(rec), snap))
        }
        NemotronLayer::Attention => {
            let n_kv = cfg.n_kv_heads_per_layer.get(i).copied().unwrap_or(cfg.n_kv_heads).max(1);
            layer.mixer = MixerProj::Attention(AttentionMixer {
                n_kv_heads: n_kv,
                qkv: QkvProj::Separate {
                    wq: HostWeight::load(gguf, &format!("{p}.attn_q.weight"), plan)?,
                    wk: HostWeight::load(gguf, &format!("{p}.attn_k.weight"), plan)?,
                    wv: HostWeight::load(gguf, &format!("{p}.attn_v.weight"), plan)?,
                    bq: load_opt_f32_vec(gguf, &format!("{p}.attn_q.bias"))?,
                    bk: load_opt_f32_vec(gguf, &format!("{p}.attn_k.bias"))?,
                    bv: load_opt_f32_vec(gguf, &format!("{p}.attn_v.bias"))?,
                },
                q_norm: None,
                k_norm: None,
                attn_gate: None,
                wo: HostWeight::load(gguf, &format!("{p}.attn_output.weight"), plan)?,
                bo: load_opt_f32_vec(gguf, &format!("{p}.attn_output.bias"))?,
                vres_blend: None,
                mimo: None,
            });
            Ok((layer, n_kv * cfg.head_dim, None, 0))
        }
        NemotronLayer::Ffn => {
            // The block's single pre-norm is the FFN norm; there is no mixer in this layer.
            layer.has_pre_attn_norm = false;
            layer.ffn_norm_w = Some(attn_norm_w);
            let router_name = format!("{p}.ffn_gate_inp.weight");
            layer.ffn = if gguf.has_tensor(&router_name) {
                let bank = |name: String, next: &mut usize| -> Result<HostExpertBank> {
                    let bid = *next;
                    *next += 1;
                    HostExpertBank::load(
                        gguf,
                        &name,
                        bid,
                        plan.vram_experts_for(&name, i),
                        plan.ram_experts_for(&name, i),
                    )
                };
                let up_exps = bank(format!("{p}.ffn_up_exps.weight"), next_bank_id)?;
                let down_exps = bank(format!("{p}.ffn_down_exps.weight"), next_bank_id)?;
                let n_experts = up_exps.n_experts;
                let shared = if gguf.has_tensor(&format!("{p}.ffn_up_shexp.weight")) {
                    Some((
                        None,
                        HostWeight::load(gguf, &format!("{p}.ffn_up_shexp.weight"), plan)?,
                        HostWeight::load(gguf, &format!("{p}.ffn_down_shexp.weight"), plan)?,
                        None,
                    ))
                } else {
                    None
                };
                if gguf.has_tensor(&format!("{p}.ffn_latent_down.weight")) {
                    bail!("layer {i}: latent-MoE (ffn_latent_down/up) Nemotron-H variants are not supported yet");
                }
                FfnProj::Moe {
                    router: HostWeight::load(gguf, &router_name, plan)?,
                    router_bias: load_opt_f32_vec(gguf, &format!("{p}.exp_probs_b.bias"))?,
                    n_experts,
                    gate_exps: None,
                    up_exps,
                    down_exps,
                    shared,
                }
            } else {
                FfnProj::Dense {
                    gate: None,
                    up: HostWeight::load(gguf, &format!("{p}.ffn_up.weight"), plan)?,
                    down: HostWeight::load(gguf, &format!("{p}.ffn_down.weight"), plan)?,
                    b_up: load_opt_f32_vec(gguf, &format!("{p}.ffn_up.bias"))?,
                    b_down: load_opt_f32_vec(gguf, &format!("{p}.ffn_down.bias"))?,
                    fused_gate_up: false,
                }
            };
            Ok((layer, 0, None, 0))
        }
    }
}

impl CpuGgufBackend {
    /// Mamba-2 mixer over `t_n` tokens (`inp` = pre-normed rows `[t_n, hidden]`); returns `[t_n, hidden]`.
    pub(super) fn run_mamba2(
        &self,
        mx: &Mamba2Mixer,
        state: &mut LayerRecurrentState,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
    ) -> Result<Vec<f32>> {
        let (d_inner, ds, ng, nh, hd) = (mx.d_inner, mx.d_state, mx.n_group, mx.n_head, mx.head_dim);
        let conv_dim = mx.conv_dim();
        let d_in_proj = 2 * d_inner + 2 * ng * ds + nh;
        let hist = mx.d_conv.saturating_sub(1);

        let zxbcdt = mx.in_proj.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;

        // 1. Causal depthwise conv1d + SiLU over xBC, token by token (the state holds raw inputs).
        let mut conv_all = vec![0.0f32; t_n * conv_dim];
        for ti in 0..t_n {
            let raw = &zxbcdt[ti * d_in_proj + d_inner..ti * d_in_proj + d_inner + conv_dim];
            let dst = &mut conv_all[ti * conv_dim..(ti + 1) * conv_dim];
            for c in 0..conv_dim {
                let w_row = &mx.conv_w[c * mx.d_conv..(c + 1) * mx.d_conv];
                let mut acc = mx.conv_b.as_ref().map_or(0.0, |b| b[c]);
                for j in 0..hist {
                    acc += w_row[j] * state.conv[j * conv_dim + c];
                }
                acc += w_row[hist] * raw[c];
                dst[c] = silu(acc);
                if hist > 0 {
                    for j in 0..hist - 1 {
                        state.conv[j * conv_dim + c] = state.conv[(j + 1) * conv_dim + c];
                    }
                    state.conv[(hist - 1) * conv_dim + c] = raw[c];
                }
            }
        }

        // 2. Selective scan, one pool task per head (heads are independent; tokens are sequential).
        let mut y_all = vec![0.0f32; t_n * d_inner];
        let heads_per_group = (nh / ng).max(1);
        {
            let y_ptr = crate::pool::SyncMutPtr(y_all.as_mut_ptr());
            let s_ptr = crate::pool::SyncMutPtr(state.delta_s.as_mut_ptr());
            let (zx, conv_ref) = (&zxbcdt, &conv_all);
            let task = |h: usize| {
                let g = h / heads_per_group;
                // SAFETY: each task touches only head `h`'s `hd * ds` state rows and `hd` output columns per token.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — disjoint per-head mutable slice in parallel CPU SSM forward pass
                let st = unsafe { std::slice::from_raw_parts_mut(s_ptr.ptr().add(h * hd * ds), hd * ds) };
                for ti in 0..t_n {
                    let dt_raw = zx[ti * d_in_proj + 2 * d_inner + 2 * ng * ds + h] + mx.dt_bias[h];
                    let dt = softplus_f32(dt_raw);
                    let da = (dt * mx.a[h]).exp();
                    let row = &conv_ref[ti * conv_dim..(ti + 1) * conv_dim];
                    let x = &row[h * hd..(h + 1) * hd];
                    let b = &row[d_inner + g * ds..d_inner + (g + 1) * ds];
                    let c = &row[d_inner + ng * ds + g * ds..d_inner + ng * ds + (g + 1) * ds];
                    // SAFETY: disjoint per-head output slice (see above).
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — disjoint per-head mutable slice in parallel CPU SSM forward pass
                    let y = unsafe { std::slice::from_raw_parts_mut(y_ptr.ptr().add(ti * d_inner + h * hd), hd) };
                    for i in 0..hd {
                        let x_dt = x[i] * dt;
                        let s_row = &mut st[i * ds..(i + 1) * ds];
                        let mut sum = 0.0f32;
                        for n in 0..ds {
                            let s = s_row[n] * da + b[n] * x_dt;
                            s_row[n] = s;
                            sum += s * c[n];
                        }
                        y[i] = sum + x[i] * mx.d[h];
                    }
                }
            };
            if t_n * nh * hd * ds < 200_000 {
                (0..nh).for_each(task);
            } else {
                crate::pool::global_pool().run(nh, task);
            }
        }

        // 3. Gate (`silu(z) * y`) then grouped RMS-norm over `d_inner / n_group` channels.
        let gsz = d_inner / ng;
        for ti in 0..t_n {
            let z = &zxbcdt[ti * d_in_proj..ti * d_in_proj + d_inner];
            let y = &mut y_all[ti * d_inner..(ti + 1) * d_inner];
            for (yv, &zv) in y.iter_mut().zip(z) {
                *yv *= silu(zv);
            }
            for g in 0..ng {
                let ys = &mut y[g * gsz..(g + 1) * gsz];
                let ss = ys.iter().map(|v| v * v).sum::<f32>() / gsz as f32;
                let inv = 1.0 / (ss + self.cfg.eps).sqrt();
                for (v, &w) in ys.iter_mut().zip(&mx.norm_w[g * gsz..(g + 1) * gsz]) {
                    *v *= inv * w;
                }
            }
        }
        mx.out_proj.matmul(&self.gguf, accel, &y_all, t_n, self.n_threads)
    }
}
