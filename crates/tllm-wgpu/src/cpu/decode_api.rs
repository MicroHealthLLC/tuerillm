//! Narrow, data-only view of a dense-attention model for the GPU-resident decode pipeline
//! ([`crate::gpu_decode`]). Lives in a child module of `cpu` so it can read the private layer
//! structures without widening their visibility.

use super::*;

/// Per-layer tensor names and small host-side vectors for the resident decode graph.
pub(crate) struct DecodeLayer {
    pub attn_norm: Vec<f32>,
    pub post_attn_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub post_ffn_norm: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub wq: String,
    pub wk: String,
    pub wv: String,
    pub wo: String,
    pub w_attn_gate: Option<String>,
    pub ffn_gate: String,
    pub ffn_up: String,
    pub ffn_down: String,
    pub n_kv_heads: usize,
    pub use_rope: bool,
    /// `true` selects the sliding-window RoPE table.
    pub swa: bool,
    pub window: Option<usize>,
}

pub(crate) struct DecodeDesc {
    pub layers: Vec<DecodeLayer>,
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
    pub inter: usize,
}

/// Host-side inputs of one decode step (token embedding already normalized/scaled, RoPE tables).
pub(crate) struct DecodeBegin {
    pub x: Vec<f32>,
    pub pos: usize,
    pub cos_g: Vec<f32>,
    pub sin_g: Vec<f32>,
    pub cos_s: Vec<f32>,
    pub sin_s: Vec<f32>,
}

impl CpuGgufBackend {
    /// `Some` when every layer is plain RMS-normed GQA attention + dense gated FFN without biases
    /// (llama / qwen2-no-bias / qwen3 / mistral / muse-glimmer style), i.e. when the whole token
    /// can run as one GPU command buffer.
    pub(crate) fn decode_desc(&self) -> Option<DecodeDesc> {
        let cfg = &self.cfg;
        if !matches!(cfg.family, Family::Generic | Family::MuseGlimmer)
            || cfg.norm_kind != NormKind::RmsNorm
            || cfg.act_kind == ActKind::SqRelu
            || cfg.n_experts > 0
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
        let mut inter = 0usize;
        for (il, lw) in self.layers.iter().enumerate() {
            let MixerProj::Attention(attn) = &lw.mixer else { return None };
            let QkvProj::Separate { wq, wk, wv, bq: None, bk: None, bv: None } = &attn.qkv else { return None };
            if attn.bo.is_some() || !lw.has_pre_attn_norm || lw.attn_norm_b.is_some() || lw.post_attn_norm_b.is_some() {
                return None;
            }
            let w_attn_gate = match &attn.attn_gate {
                None => None,
                Some(AttnGateProj::Separate(w)) => Some(w.name.clone()),
                Some(AttnGateProj::PackedInQ) => return None,
            };
            let FfnProj::Dense { gate: Some(g), up, down, b_up: None, b_down: None, fused_gate_up: false } = &lw.ffn
            else {
                return None;
            };
            let ffn_norm = lw.ffn_norm_w.clone()?;
            if lw.ffn_norm_b.is_some() || lw.post_ffn_norm_b.is_some() {
                return None;
            }
            inter = down.n_in;
            let swa = cfg.is_swa.get(il).copied().unwrap_or(false);
            layers.push(DecodeLayer {
                attn_norm: lw.attn_norm_w.clone(),
                post_attn_norm: lw.post_attn_norm_w.clone(),
                ffn_norm,
                post_ffn_norm: lw.post_ffn_norm_w.clone(),
                q_norm: attn.q_norm.clone(),
                k_norm: attn.k_norm.clone(),
                wq: wq.name.clone(),
                wk: wk.name.clone(),
                wv: wv.name.clone(),
                wo: attn.wo.name.clone(),
                w_attn_gate,
                ffn_gate: g.name.clone(),
                ffn_up: up.name.clone(),
                ffn_down: down.name.clone(),
                n_kv_heads: attn.n_kv_heads,
                use_rope: cfg.has_rope.get(il).copied().unwrap_or(cfg.rope_dim > 0) && cfg.rope_dim > 0,
                swa,
                window: (swa && cfg.sliding_window > 0).then_some(cfg.sliding_window),
            });
        }
        Some(DecodeDesc {
            layers,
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
            inter,
        })
    }

    /// Prepare one single-token decode step on the host: embedding row (+ scale / embedding norm),
    /// RoPE tables, and a KV cache consistent with `it.start_pos` (rolled back if needed).
    pub(crate) fn decode_begin(&mut self, it: &ForwardItem) -> Result<DecodeBegin> {
        let h = self.cfg.hidden;
        let tok = it.tokens[0];
        if tok as usize >= self.cfg.vocab {
            bail!("token {tok} >= vocab {}", self.cfg.vocab);
        }
        let mut x = vec![0.0f32; h];
        self.token_embd.gather_row(&self.gguf, tok as usize, &mut x)?;
        if self.cfg.scale_embd_sqrt {
            let sc = (h as f32).sqrt();
            x.iter_mut().for_each(|v| *v *= sc);
        }
        if let Some(enw) = &self.embd_norm_w {
            x = self.apply_norm(&CpuOnlyAccel, &x, enw, self.embd_norm_b.as_deref(), 1, h, self.cfg.eps)?;
        }
        let positions = [it.start_pos];
        let (cos_g, sin_g) = self.build_rope_tables(&positions, false);
        let (cos_s, sin_s) = if (self.cfg.rope_base_swa - self.cfg.rope_base).abs() > 1e-6 {
            self.build_rope_tables(&positions, true)
        } else {
            (cos_g.clone(), sin_g.clone())
        };
        let n_layers = self.cfg.n_layers;
        let cache = self.kv_caches.entry(it.seq).or_insert_with(|| SeqState::new(n_layers, &self.initial_recurrent));
        if cache.len > it.start_pos {
            cache.truncate(it.start_pos, &self.kv_dims, self.has_recurrent, &self.initial_recurrent);
        }
        if cache.len != it.start_pos {
            bail!("decode_begin: KV length {} != start_pos {}", cache.len, it.start_pos);
        }
        let target_len = it.start_pos + 1;
        for (il, &kv_dim) in self.kv_dims.iter().enumerate() {
            if kv_dim > 0 && cache.k[il].len() < target_len * kv_dim {
                cache.k[il].resize(target_len * kv_dim, 0.0);
                cache.v[il].resize(target_len * kv_dim, 0.0);
            }
        }
        Ok(DecodeBegin { x, pos: it.start_pos, cos_g, sin_g, cos_s, sin_s })
    }

    /// Host KV rows `[from, to)` of layer `il` for `seq` (used to mirror prefill KV onto the GPU).
    pub(crate) fn decode_kv_range(&self, seq: SeqId, il: usize, from: usize, to: usize) -> Option<(&[f32], &[f32])> {
        let c = self.kv_caches.get(&seq)?;
        let d = self.kv_dims[il];
        Some((&c.k[il][from * d..to * d], &c.v[il][from * d..to * d]))
    }

    /// Per-layer KV width in floats (`n_kv_heads * head_dim`).
    pub(crate) fn decode_kv_dims(&self) -> &[usize] {
        &self.kv_dims
    }

    /// Append the GPU-computed K/V rows of the token at `pos` to the host cache (the host copy stays
    /// authoritative so prefill, `truncate_seq` and CPU fallback keep working). `rows` is the
    /// layer-major concatenation `[k_il (kv_dim), v_il (kv_dim)]`.
    pub(crate) fn decode_finish(&mut self, seq: SeqId, pos: usize, rows: &[f32]) {
        let Some(cache) = self.kv_caches.get_mut(&seq) else { return };
        let mut off = 0usize;
        for (il, &d) in self.kv_dims.iter().enumerate() {
            if d == 0 {
                continue;
            }
            cache.k[il][pos * d..(pos + 1) * d].copy_from_slice(&rows[off..off + d]);
            cache.v[il][pos * d..(pos + 1) * d].copy_from_slice(&rows[off + d..off + 2 * d]);
            off += 2 * d;
        }
        cache.len = pos + 1;
    }
}
