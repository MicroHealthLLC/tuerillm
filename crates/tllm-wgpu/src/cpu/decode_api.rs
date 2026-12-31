//! Narrow, data-only view of a dense-attention or MoE-attention model for the GPU-resident
//! decode/prefill/verify pipeline ([`crate::gpu_decode`]). Lives in a child module of `cpu` so it
//! can read the private layer structures without widening their visibility.

use super::*;

/// Per-layer FFN descriptor for the GPU-resident graph.
pub(crate) enum DecodeFfn {
    Dense {
        gate: String,
        up: String,
        down: String,
        inter: usize,
    },
    /// Nemotron-H attention / SSM blocks: no FFN in this layer.
    None,
    Moe {
        router: String,
        router_bias: Option<Vec<f32>>,
        n_experts: usize,
        top_k: usize,
        /// Empty for ungated (squared-ReLU, Nemotron-H) experts.
        gate_exps: String,
        up_exps: String,
        down_exps: String,
        expert_inter: usize,
        /// `(gate, up, down, inter)`; `gate` is empty for the ungated Nemotron-H shared expert.
        shared: Option<(String, String, String, usize)>,
        /// Qwen3.5/Qwen3-Next shared expert scalar gate `ffn_gate_inp_shexp` (`[hidden]`):
        /// the shared expert output is scaled by `sigmoid(dot(x, w))` per token.
        shared_gate: Option<Vec<f32>>,
    },
}

/// MiMo-V2 attention extras of the resident graph.
pub(crate) struct MimoDesc {
    pub sinks: Option<Vec<f32>>,
    pub v_dim: usize,
    /// Folded into the attention output before `attn_output` (the projection is linear and bias-free).
    pub value_scale: f32,
}

impl MimoDesc {
    /// Names of the `[q | k | v]` row ranges of the fused tensor `fused`, which the GPU loader registers as weights.
    pub(crate) fn split_names(fused: &str) -> [String; 3] {
        ["q", "k", "v"].map(|c| format!("{fused}#{c}"))
    }
}

/// Separate key / query projection names of a Gated DeltaProduct layer.
pub(crate) struct DpWeights {
    pub wk: String,
    pub wq: String,
}

/// Dory2.0 loop machinery for the resident graph (tensor names and the small host vectors).
pub(crate) struct DoryDesc {
    pub cfg: crate::config::DoryCfg,
    pub entry_norm: Vec<f32>,
    /// `softplus(state_alpha)`.
    pub alpha_sp: Vec<f32>,
    pub state_update: String,
    pub state_update_bias: Vec<f32>,
    /// Per physical layer: `(adapter_down, adapter_up)` weight names of the conditioned layers.
    pub adapters: Vec<Option<(String, String)>>,
}

/// Per-layer sequence mixer descriptor for the GPU-resident graph.
pub(crate) enum DecodeMixer {
    Attention {
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        wq: String,
        wk: String,
        wv: String,
        wo: String,
        w_attn_gate: Option<String>,
        /// Qwen3.5 gated attention: `wq` emits `[n_q_heads][q | gate]` interleaved per head.
        gate_packed: bool,
        n_kv_heads: usize,
        use_rope: bool,
        /// `true` selects the sliding-window RoPE table.
        swa: bool,
        window: Option<usize>,
        /// Ripple value residual: V is projected from `lerp(x0, attn_norm(x), blend)` (`x0` = scaled embeddings).
        vres_blend: Option<f32>,
        /// MiMo-V2: attention sinks, `v_dim != head_dim` (V zero-padded in the cache), output scale. `wq`/`wk`/`wv`
        /// then name row ranges of the fused `attn_qkv` tensor (`<name>#q`, `#k`, `#v`; see [`MimoDesc::split_names`]).
        mimo: Option<MimoDesc>,
    },
    ShortConv {
        in_proj: String,
        out_proj: String,
        conv_w: Vec<f32>,
        conv_b: Option<Vec<f32>>,
        l_cache: usize,
    },
    /// Qwen3.5 / Qwen3.6 Gated DeltaNet linear-attention mixer.
    DeltaNet {
        qkv: String,
        z: String,
        alpha: String,
        beta: String,
        out: String,
        /// `-exp(A_log)` per value head.
        a_neg: Vec<f32>,
        dt_bias: Option<Vec<f32>>,
        /// Depthwise causal conv1d kernel `[qkv_dim, d_conv]`.
        conv_w: Vec<f32>,
        conv_b: Option<Vec<f32>>,
        norm_w: Vec<f32>,
        d_conv: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        /// Delta-rule steps per token: `1` for Qwen3.5, `linear_num_householder` for Dory2.0 Gated DeltaProduct.
        householder: usize,
        /// Dory2.0 only: `qkv` is the value projection and the key / query projections are separate weights
        /// (`wk`, `wq`); the gated norm runs over key-head groups of `o * silu(z)`.
        dp: Option<DpWeights>,
    },
    /// Nemotron-H Mamba-2 selective state-space mixer (see `cpu/nemotron_h.rs`).
    Mamba2 {
        in_proj: String,
        out_proj: String,
        /// Depthwise causal conv kernel `[conv_dim, d_conv]`.
        conv_w: Vec<f32>,
        conv_b: Option<Vec<f32>>,
        dt_bias: Vec<f32>,
        /// `-exp(A_log)` per head.
        a: Vec<f32>,
        d: Vec<f32>,
        /// Grouped RMS-norm weight `[d_inner]`.
        norm_w: Vec<f32>,
        d_conv: usize,
        d_inner: usize,
        d_state: usize,
        n_group: usize,
        n_head: usize,
    },
    /// Nemotron-H FFN/MoE blocks: no sequence mixer in this layer.
    None,
}

/// Per-layer tensor names and small host-side vectors for the resident GPU graph.
pub(crate) struct DecodeLayer {
    pub attn_norm: Vec<f32>,
    pub post_attn_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub post_ffn_norm: Option<Vec<f32>>,
    pub mixer: DecodeMixer,
    pub ffn: DecodeFfn,
}

pub(crate) struct DecodeDesc {
    /// Physical layers (Dory2.0 virtual layers reuse them through [`DoryDesc::cfg`]).
    pub layers: Vec<DecodeLayer>,
    pub dory: Option<DoryDesc>,
    pub output_norm: Vec<f32>,
    pub lm_head: String,
    pub hidden: usize,
    pub n_q_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_neox: bool,
    pub eps: f32,
    pub post_norm_eps: f32,
    pub attn_scale: f32,
    pub attn_softcap: f32,
    pub logit_scale: f32,
    pub final_softcap: f32,
    pub gelu: bool,
    pub vocab: usize,
    /// Largest dense/shared FFN intermediate dimension across all layers.
    pub max_dense_inter: usize,
    /// Largest routed-expert FFN intermediate dimension across all MoE layers (`0` if dense).
    pub max_expert_inter: usize,
    /// Largest `n_experts` across MoE layers (`0` if dense).
    pub max_experts: usize,
    /// Largest `top_k` across MoE layers (`0` if dense).
    pub max_top_k: usize,
    pub moe_use_sigmoid: bool,
    pub moe_norm_weights: bool,
    pub expert_weights_scale: f32,
    /// Ripple clamped SwiGLU bound (`silu(min(g, c)) * clamp(u, -c, c)`); `0.0` = none.
    pub swiglu_clamp: f32,
    /// Gated DeltaNet value head `v` pairs with key head `v % nk` (qwen35/qwen35moe GGUF) instead of `v / (nv / nk)`
    /// (qwen3next, whose graph repeat-interleaves the key heads).
    pub dn_tiled: bool,
}

/// Host-side inputs of one GPU-resident batch (1 token for decode, `m` tokens for prefill/verify).
pub(crate) struct DecodeBegin {
    pub x: Vec<f32>,
    pub start_pos: usize,
    pub n_tokens: usize,
    pub cos_g: Vec<f32>,
    pub sin_g: Vec<f32>,
    pub cos_s: Vec<f32>,
    pub sin_s: Vec<f32>,
}

impl CpuGgufBackend {
    /// `Some` when every layer is plain RMS-normed GQA attention or LFM2 ShortConv + dense gated
    /// FFN or MoE gated FFN without biases (llama / qwen2-no-bias / qwen3 / qwen3-moe / mixtral /
    /// mistral / muse-glimmer / lfm2 / lfm2moe style), i.e. when the whole forward pass can run
    /// as one GPU command buffer.
    pub(crate) fn decode_desc(&self) -> Option<DecodeDesc> {
        let cfg = &self.cfg;
        let nemotron = matches!(cfg.family, Family::NemotronH | Family::Dory2);
        if !matches!(
            cfg.family,
            Family::Generic
                | Family::MuseGlimmer
                | Family::Ripple
                | Family::Lfm2
                | Family::Qwen35
                | Family::NemotronH
                | Family::Dory2
                | Family::Mimo2
        ) || cfg.norm_kind != NormKind::RmsNorm
            || (cfg.act_kind == ActKind::SqRelu && !nemotron)
            || cfg.n_experts > 1024
            || cfg.head_dim > 256
            || !cfg.head_dim.is_multiple_of(2)
            || self.pos_embd.is_some()
            || self.output_norm_b.is_some()
            || cfg.kind.is_bert_family()
        {
            return None;
        }
        let output_norm = self.output_norm_w.clone()?;
        let lm_head = self.output.as_ref().unwrap_or(&self.token_embd).name.clone();
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut max_dense_inter = 0usize;
        let mut max_expert_inter = 0usize;
        let mut max_experts = 0usize;
        let mut max_top_k = 0usize;
        for (il, lw) in self.layers.iter().enumerate() {
            if (!lw.has_pre_attn_norm && !nemotron) || lw.attn_norm_b.is_some() || lw.post_attn_norm_b.is_some() {
                return None;
            }
            let swa = cfg.is_swa.get(il).copied().unwrap_or(false);
            let mixer = match &lw.mixer {
                MixerProj::Attention(attn) => {
                    let (wq_n, wk_n, wv_n) = match &attn.qkv {
                        QkvProj::Separate { wq, wk, wv, bq: None, bk: None, bv: None } => {
                            (wq.name.clone(), wk.name.clone(), wv.name.clone())
                        }
                        QkvProj::Fused { wqkv, bqkv: None } if attn.mimo.is_some() => {
                            let [q, k, v] = MimoDesc::split_names(&wqkv.name);
                            (q, k, v)
                        }
                        _ => return None,
                    };
                    if attn.bo.is_some() {
                        return None;
                    }
                    let mimo = attn.mimo.as_ref().map(|m| MimoDesc {
                        sinks: m.sinks.clone(),
                        v_dim: m.v_dim,
                        value_scale: m.value_scale,
                    });
                    let (w_attn_gate, gate_packed) = match &attn.attn_gate {
                        None => (None, false),
                        Some(AttnGateProj::Separate(w)) => (Some(w.name.clone()), false),
                        Some(AttnGateProj::PackedInQ) => (None, true),
                    };
                    DecodeMixer::Attention {
                        q_norm: attn.q_norm.clone(),
                        k_norm: attn.k_norm.clone(),
                        wq: wq_n,
                        wk: wk_n,
                        wv: wv_n,
                        wo: attn.wo.name.clone(),
                        w_attn_gate,
                        gate_packed,
                        n_kv_heads: attn.n_kv_heads,
                        use_rope: cfg.has_rope.get(il).copied().unwrap_or(cfg.rope_dim > 0) && cfg.rope_dim > 0,
                        swa,
                        window: (swa && cfg.sliding_window > 0).then_some(cfg.sliding_window),
                        vres_blend: attn.vres_blend,
                        mimo,
                    }
                }
                MixerProj::ShortConv(sc) => DecodeMixer::ShortConv {
                    in_proj: sc.in_proj.name.clone(),
                    out_proj: sc.out_proj.name.clone(),
                    conv_w: sc.conv_w.clone(),
                    conv_b: sc.conv_b.clone(),
                    l_cache: sc.l_cache,
                },
                MixerProj::None => DecodeMixer::None,
                MixerProj::Mamba2(mx) => {
                    // The scan kernel keeps `d_state / 32` state elements per lane (<= 8) and 4 rows per workgroup.
                    if mx.d_state % 32 != 0 || mx.d_state > 256 || mx.head_dim % 4 != 0 || mx.d_conv < 2 {
                        return None;
                    }
                    DecodeMixer::Mamba2 {
                        in_proj: mx.in_proj.name.clone(),
                        out_proj: mx.out_proj.name.clone(),
                        conv_w: mx.conv_w.clone(),
                        conv_b: mx.conv_b.clone(),
                        dt_bias: mx.dt_bias.clone(),
                        a: mx.a.clone(),
                        d: mx.d.clone(),
                        norm_w: mx.norm_w.clone(),
                        d_conv: mx.d_conv,
                        d_inner: mx.d_inner,
                        d_state: mx.d_state,
                        n_group: mx.n_group,
                        n_head: mx.n_head,
                    }
                }
                MixerProj::DeltaNet(dn) => {
                    // The GPU recurrence keeps a `head_k_dim x head_v_dim` state tile in registers
                    // (LocalMaxxer `gdn_step`): square heads, multiple of 32, at most 256.
                    if dn.head_k_dim != dn.head_v_dim
                        || !dn.head_v_dim.is_multiple_of(32)
                        || dn.head_v_dim > 256
                        || dn.d_conv < 2
                        || dn.n_k_heads == 0
                    {
                        return None;
                    }
                    DecodeMixer::DeltaNet {
                        qkv: dn.attn_qkv.name.clone(),
                        z: dn.attn_gate.name.clone(),
                        alpha: dn.ssm_alpha.name.clone(),
                        beta: dn.ssm_beta.name.clone(),
                        out: dn.ssm_out.name.clone(),
                        a_neg: dn.ssm_a.clone(),
                        dt_bias: dn.ssm_dt_bias.clone(),
                        conv_w: dn.ssm_conv1d_w.clone(),
                        conv_b: dn.ssm_conv1d_b.clone(),
                        norm_w: dn.ssm_norm_w.clone(),
                        d_conv: dn.d_conv,
                        n_k_heads: dn.n_k_heads,
                        n_v_heads: dn.n_v_heads,
                        head_k_dim: dn.head_k_dim,
                        head_v_dim: dn.head_v_dim,
                        householder: 1,
                        dp: None,
                    }
                }
                MixerProj::DeltaProduct(dp) => {
                    // 4 row groups of `dk / 4` state rows per lane group, `dv` columns in 32-wide tiles.
                    if !dp.head_k_dim.is_multiple_of(4)
                        || dp.head_k_dim > 256
                        || !dp.head_v_dim.is_multiple_of(32)
                        || dp.d_conv < 2
                        || dp.householder > 16
                        || !dp.value_dim().is_multiple_of(dp.n_k_heads)
                    {
                        return None;
                    }
                    DecodeMixer::DeltaNet {
                        qkv: dp.wv.name.clone(),
                        z: dp.wz.name.clone(),
                        alpha: dp.w_alpha.name.clone(),
                        beta: dp.w_beta.name.clone(),
                        out: dp.w_out.name.clone(),
                        a_neg: dp.a_neg.clone(),
                        dt_bias: Some(dp.dt_bias.clone()),
                        conv_w: dp.conv_w.clone(),
                        conv_b: None,
                        norm_w: dp.norm_w.clone(),
                        d_conv: dp.d_conv,
                        n_k_heads: dp.n_k_heads,
                        n_v_heads: dp.n_v_heads,
                        head_k_dim: dp.head_k_dim,
                        head_v_dim: dp.head_v_dim,
                        householder: dp.householder,
                        dp: Some(DpWeights { wk: dp.wk.name.clone(), wq: dp.wq.name.clone() }),
                    }
                }
            };
            let ffn_norm = match (&lw.ffn_norm_w, &lw.ffn) {
                (Some(w), _) => w.clone(),
                (None, FfnProj::None) => vec![0.0; 4],
                (None, _) => return None,
            };
            if lw.ffn_norm_b.is_some() || lw.post_ffn_norm_b.is_some() {
                return None;
            }
            let ffn = match &lw.ffn {
                FfnProj::None => DecodeFfn::None,
                FfnProj::Dense { gate, up, down, b_up: None, b_down: None, fused_gate_up: false }
                    if gate.is_some() || nemotron =>
                {
                    max_dense_inter = max_dense_inter.max(down.n_in);
                    DecodeFfn::Dense {
                        // Ungated squared-ReLU MLP (Dory2.0): an empty gate name.
                        gate: gate.as_ref().map_or_else(String::new, |g| g.name.clone()),
                        up: up.name.clone(),
                        down: down.name.clone(),
                        inter: down.n_in,
                    }
                }
                FfnProj::Moe { router, router_bias, n_experts, gate_exps, up_exps, down_exps, shared } => {
                    if gate_exps.is_none() && !nemotron {
                        return None;
                    }
                    let n_exp = (*n_experts).max(1);
                    if n_exp > 1024 {
                        return None;
                    }
                    let top_k = cfg.n_experts_used.clamp(1, n_exp);
                    let (shared_desc, shared_gate) = match shared {
                        None => (None, None),
                        Some((sg, su, sd, gate)) => {
                            max_dense_inter = max_dense_inter.max(sd.n_in);
                            let gate_vec = match gate {
                                None => None,
                                Some(gw) if gw.n_out == 1 && gw.n_in == cfg.hidden => {
                                    let mut v = vec![0.0f32; gw.n_in];
                                    gw.gather_row(&self.gguf, 0, &mut v).ok()?;
                                    Some(v)
                                }
                                Some(_) => return None,
                            };
                            let sg_name = sg.as_ref().map_or_else(String::new, |w| w.name.clone());
                            (Some((sg_name, su.name.clone(), sd.name.clone(), sd.n_in)), gate_vec)
                        }
                    };
                    max_expert_inter = max_expert_inter.max(down_exps.n_in);
                    max_experts = max_experts.max(n_exp);
                    max_top_k = max_top_k.max(top_k);
                    DecodeFfn::Moe {
                        router: router.name.clone(),
                        router_bias: router_bias.clone(),
                        n_experts: n_exp,
                        top_k,
                        gate_exps: gate_exps.as_ref().map_or_else(String::new, |g| g.name.clone()),
                        up_exps: up_exps.name.clone(),
                        down_exps: down_exps.name.clone(),
                        expert_inter: down_exps.n_in,
                        shared: shared_desc,
                        shared_gate,
                    }
                }
                _ => return None,
            };
            layers.push(DecodeLayer {
                attn_norm: lw.attn_norm_w.clone(),
                post_attn_norm: lw.post_attn_norm_w.clone(),
                ffn_norm,
                post_ffn_norm: lw.post_ffn_norm_w.clone(),
                mixer,
                ffn,
            });
        }
        let dory = match (&self.dory2, cfg.dory.as_ref()) {
            (Some(m), Some(d)) => Some(DoryDesc {
                cfg: d.clone(),
                entry_norm: m.entry_norm.clone(),
                alpha_sp: m.alpha_sp.clone(),
                state_update: m.state_update.w.name.clone(),
                state_update_bias: m.state_update.b.clone(),
                adapters: m
                    .layer_cond
                    .iter()
                    .map(|c| {
                        c.as_ref()
                            .and_then(|c| c.adapter.as_ref())
                            .map(|(_, up, down)| (down.name.clone(), up.name.clone()))
                    })
                    .collect(),
            }),
            _ => None,
        };
        Some(DecodeDesc {
            layers,
            dory,
            output_norm,
            lm_head,
            hidden: cfg.hidden,
            n_q_heads: cfg.n_q_heads,
            head_dim: cfg.head_dim,
            rope_dim: cfg.rope_dim,
            rope_neox: cfg.rope_neox,
            eps: cfg.eps,
            post_norm_eps: cfg.post_norm_eps,
            attn_scale: cfg.attn_scale,
            attn_softcap: cfg.attn_softcap,
            logit_scale: cfg.logit_scale,
            final_softcap: cfg.final_softcap,
            gelu: cfg.act_kind == ActKind::GeluTanh,
            vocab: cfg.vocab,
            max_dense_inter,
            max_expert_inter,
            max_experts,
            max_top_k,
            moe_use_sigmoid: cfg.moe_gating == MoeGating::Sigmoid,
            moe_norm_weights: cfg.moe_norm_weights,
            expert_weights_scale: cfg.expert_weights_scale,
            swiglu_clamp: if cfg.act_kind == ActKind::Silu { cfg.swiglu_clamp } else { 0.0 },
            dn_tiled: cfg.arch_raw != "qwen3next",
        })
    }

    /// Prepare a GPU-resident batch of `m >= 1` tokens on the host: embedding rows (+ scale /
    /// embedding norm), RoPE tables, and a KV cache consistent with `start_pos` (rolled back if needed).
    pub(crate) fn decode_begin_batch(&mut self, seq: SeqId, tokens: &[u32], start_pos: usize) -> Result<DecodeBegin> {
        let m = tokens.len();
        if m == 0 {
            bail!("decode_begin_batch: empty tokens");
        }
        let h = self.cfg.hidden;
        let mut x = vec![0.0f32; m * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        if self.cfg.scale_embd_sqrt {
            let sc = (h as f32).sqrt();
            x.iter_mut().for_each(|v| *v *= sc);
        }
        if self.cfg.embd_scale != 1.0 {
            let sc = self.cfg.embd_scale;
            x.iter_mut().for_each(|v| *v *= sc);
        }
        if let Some(enw) = &self.embd_norm_w {
            x = self.apply_norm(&CpuOnlyAccel, &x, enw, self.embd_norm_b.as_deref(), m, h, self.cfg.eps)?;
        }
        let positions: Vec<usize> = (0..m).map(|i| start_pos + i).collect();
        let (cos_g, sin_g) = self.build_rope_tables(&positions, false);
        let (cos_s, sin_s) = if (self.cfg.rope_base_swa - self.cfg.rope_base).abs() > 1e-6 {
            self.build_rope_tables(&positions, true)
        } else {
            (cos_g.clone(), sin_g.clone())
        };
        let n_layers = self.kv_dims.len();
        let cache = self.kv_caches.entry(seq).or_insert_with(|| SeqState::new(n_layers, &self.initial_recurrent));
        if cache.len > start_pos {
            cache.truncate(start_pos, &self.kv_dims, self.has_recurrent, &self.initial_recurrent);
        }
        if cache.len != start_pos {
            bail!("decode_begin_batch: KV length {} != start_pos {}", cache.len, start_pos);
        }
        let target_len = start_pos + m;
        for (il, &kv_dim) in self.kv_dims.iter().enumerate() {
            if kv_dim > 0 && cache.k[il].len() < target_len * kv_dim {
                cache.k[il].resize(target_len * kv_dim, 0.0);
                cache.v[il].resize(target_len * kv_dim, 0.0);
            }
        }
        Ok(DecodeBegin { x, start_pos, n_tokens: m, cos_g, sin_g, cos_s, sin_s })
    }

    /// Host KV rows `[from, to)` of layer `il` for `seq` (used to mirror prefill KV onto the GPU).
    pub(crate) fn decode_kv_range(&self, seq: SeqId, il: usize, from: usize, to: usize) -> Option<(&[f32], &[f32])> {
        let c = self.kv_caches.get(&seq)?;
        let d = self.kv_dims[il];
        Some((&c.k[il][from * d..to * d], &c.v[il][from * d..to * d]))
    }

    /// Per-layer KV width in floats (`n_kv_heads * head_dim`, or `0` for ShortConv layers).
    pub(crate) fn decode_kv_dims(&self) -> &[usize] {
        &self.kv_dims
    }

    /// Per-layer ShortConv rolling state length in floats (`(l_cache - 1) * hidden`, or `0`).
    pub(crate) fn decode_conv_dims(&self) -> Vec<usize> {
        self.initial_recurrent.iter().map(|r| r.as_ref().map_or(0, |s| s.conv.len())).collect()
    }

    /// Host ShortConv rolling state for `(seq, il)` (used to mirror/rollback onto the GPU).
    pub(crate) fn decode_conv_state(&self, seq: SeqId, il: usize) -> Option<&[f32]> {
        self.kv_caches.get(&seq)?.recurrent.get(il)?.as_ref().map(|r| r.conv.as_slice())
    }

    /// The GPU graph keeps the recurrent state; stop snapshotting the (stale) host copy every token.
    pub(crate) fn set_gpu_recurrent_state(&self, on: bool) {
        self.gpu_recurrent_state.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Append the GPU-computed K/V rows (and updated ShortConv rolling states, if any) of
    /// `n_tokens` tokens starting at `start_pos` to the host cache. `kv_rows` is layer-major
    /// `[k_il (n_tokens * kv_dim), v_il (n_tokens * kv_dim)]`; `conv_rows` is concatenated final
    /// `conv` buffers across all layers with `conv_dims[il] > 0`.
    pub(crate) fn decode_finish_batch(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        n_tokens: usize,
        kv_rows: &[f32],
        conv_rows: &[f32],
    ) {
        let Some(cache) = self.kv_caches.get_mut(&seq) else { return };
        let mut off = 0usize;
        for (il, &d) in self.kv_dims.iter().enumerate() {
            if d == 0 {
                continue;
            }
            let span = n_tokens * d;
            cache.k[il][start_pos * d..(start_pos + n_tokens) * d].copy_from_slice(&kv_rows[off..off + span]);
            cache.v[il][start_pos * d..(start_pos + n_tokens) * d]
                .copy_from_slice(&kv_rows[off + span..off + 2 * span]);
            off += 2 * span;
        }
        if !conv_rows.is_empty() {
            let mut coff = 0usize;
            for rec in cache.recurrent.iter_mut().flatten() {
                let n = rec.conv.len();
                if n > 0 && coff + n <= conv_rows.len() {
                    rec.conv.copy_from_slice(&conv_rows[coff..coff + n]);
                    coff += n;
                }
            }
        }
        cache.len = start_pos + n_tokens;
        // Dory2.0's recurrent state lives only on the GPU (the host copy is never advanced), so there is nothing to snapshot.
        if self.has_recurrent
            && self.dory2.is_none()
            && !self.gpu_recurrent_state.load(std::sync::atomic::Ordering::Relaxed)
        {
            cache.save_snapshot(cache.len, self.max_recurrent_snapshots);
        }
    }

    /// Routed experts of MoE layer `il` that are not resident in VRAM, computed on the CPU for
    /// the resident GPU graph's split MoE segment (Strata stream mode / LocalMaxxer relay):
    /// `inp` is the layer's normed FFN input `[m, hidden]`, `assigns` are `(row, expert, weight)`.
    /// Each expert is loaded once for all rows routed to it. Returns the weighted sum `[m, hidden]`.
    pub(crate) fn decode_moe_cold_experts(
        &self,
        il: usize,
        inp: &[f32],
        m: usize,
        assigns: &[(usize, usize, f32)],
    ) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let mut out = vec![0.0f32; m * h];
        let FfnProj::Moe { gate_exps, up_exps, down_exps, .. } = &self.layers[il].ffn else {
            bail!("layer {il} is not a MoE layer");
        };
        let accel = &CpuOnlyAccel;
        let mut by_exp: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = std::collections::BTreeMap::new();
        for &(r, e, w) in assigns {
            by_exp.entry(e).or_default().push((r, w));
        }
        for (exp_id, rows) in by_exp {
            let g_m = rows.len();
            let mut gx = Vec::with_capacity(g_m * h);
            for &(r, _) in &rows {
                gx.extend_from_slice(&inp[r * h..(r + 1) * h]);
            }
            let u = up_exps.matmul_expert(&self.gguf, accel, &self.expert_lru, exp_id, &gx, g_m, self.n_threads)?;
            let mid = if let Some(ge) = gate_exps {
                let g = ge.matmul_expert(&self.gguf, accel, &self.expert_lru, exp_id, &gx, g_m, self.n_threads)?;
                self.apply_gated_act(accel, &g, &u)?
            } else {
                let mut v = u;
                self.apply_act_inplace(&mut v);
                v
            };
            let d = down_exps.matmul_expert(&self.gguf, accel, &self.expert_lru, exp_id, &mid, g_m, self.n_threads)?;
            for (gi, &(r, w)) in rows.iter().enumerate() {
                for (o, &dv) in out[r * h..(r + 1) * h].iter_mut().zip(&d[gi * h..(gi + 1) * h]) {
                    *o += w * dv;
                }
            }
        }
        Ok(out)
    }

    /// Gather raw (un-normalized) target token embeddings for `tokens` (used by DFlash-2 draft).
    pub(crate) fn gather_raw_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let mut out = vec![0.0f32; tokens.len() * h];
        for (i, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut out[i * h..(i + 1) * h])?;
        }
        Ok(out)
    }

    /// Plain LM-head matmul of already-normalized hidden rows `[m, hidden]` (no output norm, logit scale or
    /// softcap): a DFlash drafter applies its own output norm and llama.cpp feeds its raw logits to the selector.
    pub(crate) fn lm_head_raw(&self, accel: &dyn ComputeAccel, hidden_rows: &[f32], m: usize) -> Result<Vec<f32>> {
        let lm_head = self.output.as_ref().unwrap_or(&self.token_embd);
        lm_head.matmul(&self.gguf, accel, hidden_rows, m, self.n_threads)
    }

    /// Score hidden rows `[m, hidden]` through the target model's output norm + LM head + scale/softcap.
    pub(crate) fn score_lm_head(&self, accel: &dyn ComputeAccel, hidden_rows: &[f32], m: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let normed = if let Some(onw) = &self.output_norm_w {
            self.apply_norm(accel, hidden_rows, onw, self.output_norm_b.as_deref(), m, h, self.cfg.eps)?
        } else {
            hidden_rows.to_vec()
        };
        let lm_head = self.output.as_ref().unwrap_or(&self.token_embd);
        let mut logits = lm_head.matmul(&self.gguf, accel, &normed, m, self.n_threads)?;
        if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            for v in &mut logits {
                *v *= self.cfg.logit_scale;
            }
        }
        if self.cfg.final_softcap > 0.0 {
            softcap(&mut logits, self.cfg.final_softcap);
        }
        Ok(logits)
    }
}
