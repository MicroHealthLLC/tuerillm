//! Muse Glimmer 1.5 30B (`muse-glimmer`) — GPU forward from a Q8_0 GGUF.
//!
//! A *dense* GQA transformer (NOT MoE). Reverse-engineered from llama.cpp's
//! `src/models/muse-glimmer.cpp`; the exact forward (with sources) is docs/GLIMMER.md.
//! It reuses the Gemma/embed kernels — simpler than Gemma (no PLE, no MatFormer, no
//! KV-sharing, uniform head_dim) — plus one new mechanism: a sigmoid attention-output gate
//! `attn *= sigmoid(attn_gate @ pre_attn_hidden)` before the o-projection.
//!
//! Distinctive points vs Gemma: input embeddings are RMS-normed with no learnable weight
//! (and no sqrt(d) scale); QK-norm but no V-norm; post-attn/post-ffn norms use eps 1e-8
//! (pre-norms use 1e-5); untied LM head (`output.weight` separate from `token_embd`);
//! logits are scaled by `logit_scale` then tanh-softcapped. Incremental KV-cache decode,
//! validated bit-exact against the llama.cpp oracle (see examples/glimmer_cache_check).

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use tllm_gguf::Gguf;

use crate::ptx::{rope_neox_tables_range, Kernels};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};

#[derive(Debug, Clone)]
pub struct GlimmerConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub vocab: usize,
    pub sliding_window: u32,
    pub rope_base: f64,
    pub eps: f32,      // pre-norms (1e-5)
    pub post_eps: f32, // post-attn / post-ffn norms (1e-8, fixed by llama.cpp)
    pub final_softcap: f32,
    pub logit_scale: f32,
    pub is_swa: Vec<bool>, // per-layer: true = sliding window, false = global
}

impl GlimmerConfig {
    pub fn from_gguf(g: &Gguf) -> Result<GlimmerConfig> {
        let u = |k: &str| g.arch_key(k).and_then(|v| v.as_u64());
        let f = |k: &str| g.arch_key(k).and_then(|v| v.as_f64());
        let n_layers = u("block_count").context("block_count")? as usize;
        let is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(tllm_gguf::Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => bail!("muse-glimmer: missing attention.sliding_window_pattern"),
        };
        if is_swa.len() != n_layers {
            bail!("sliding_window_pattern len {} != block_count {n_layers}", is_swa.len());
        }
        let n_kv_heads = g
            .arch_key("attention.head_count_kv")
            .and_then(|v| match v {
                tllm_gguf::Value::Array(a) => a.first().and_then(|x| x.as_u64()),
                v => v.as_u64(),
            })
            .context("head_count_kv")? as usize;
        Ok(GlimmerConfig {
            hidden: u("embedding_length").context("embedding_length")? as usize,
            n_layers,
            n_q_heads: u("attention.head_count").context("head_count")? as usize,
            n_kv_heads,
            head_dim: u("attention.key_length").context("key_length")? as usize,
            n_ff: u("feed_forward_length").context("feed_forward_length")? as usize,
            vocab: g
                .tensor("output.weight")
                .ok()
                .and_then(|t| t.dims.get(1).copied())
                .map(|x| x as usize)
                .or_else(|| g.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len()))
                .context("vocab size")?,
            sliding_window: u("attention.sliding_window").unwrap_or(2048) as u32,
            rope_base: f("rope.freq_base").unwrap_or(500000.0),
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            post_eps: 1e-8,
            final_softcap: f("final_logit_softcapping").unwrap_or(0.0) as f32,
            logit_scale: f("logit_scale").unwrap_or(1.0) as f32,
            is_swa,
        })
    }
}

struct KvCache {
    len: usize,
    cap: usize,
    k: Vec<CudaSlice<f32>>,
    v: Vec<CudaSlice<f32>>,
}

struct LayerWeights {
    attn_norm: CudaSlice<f32>,
    wq: QuantWeight,
    wk: QuantWeight,
    wv: QuantWeight,
    wo: QuantWeight,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    attn_gate: QuantWeight,
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: QuantWeight,
    ffn_up: QuantWeight,
    ffn_down: QuantWeight,
    post_ffn_norm: CudaSlice<f32>,
}

pub struct MuseGlimmerBackend {
    cfg: GlimmerConfig,
    k: Kernels,
    s: Arc<CudaStream>,
    layers: Vec<LayerWeights>,
    token_embd: QuantWeight,
    output_norm: CudaSlice<f32>,
    output: QuantWeight, // LM head (untied or tied, any GGUF quant)
    ones_hidden: CudaSlice<f32>,
    #[allow(dead_code)]
    g: Gguf,
    max_context: usize,
    caches: std::collections::HashMap<tllm_core::kv::SeqId, KvCache>,
    dflash: Option<crate::dflash::DflashDraft>,
    fused_hiddens: std::collections::HashMap<tllm_core::kv::SeqId, CudaSlice<f32>>,
}

impl MuseGlimmerBackend {
    pub fn load(path: impl AsRef<std::path::Path>, ordinal: usize, cfg: GlimmerConfig) -> Result<MuseGlimmerBackend> {
        Self::load_with_isq(path, ordinal, cfg, IsqMode::None)
    }

    pub fn load_with_isq(
        path: impl AsRef<std::path::Path>,
        ordinal: usize,
        cfg: GlimmerConfig,
        isq: IsqMode,
    ) -> Result<MuseGlimmerBackend> {
        let ctx = CudaContext::new(ordinal).context("create CUDA context")?;
        let k = Kernels::load(&ctx)?;
        let s = ctx.default_stream();
        let g = Gguf::open(&path)?;

        let qw = |name: &str| -> Result<QuantWeight> { QuantWeight::load_2d(&g, &s, name, isq) };
        let f32t = |name: &str| -> Result<CudaSlice<f32>> { Ok(load_f32_vec(&g, &s, name)?.0) };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            layers.push(LayerWeights {
                attn_norm: f32t(&format!("{p}.attn_norm.weight"))?,
                wq: qw(&format!("{p}.attn_q.weight"))?,
                wk: qw(&format!("{p}.attn_k.weight"))?,
                wv: qw(&format!("{p}.attn_v.weight"))?,
                wo: qw(&format!("{p}.attn_output.weight"))?,
                q_norm: f32t(&format!("{p}.attn_q_norm.weight"))?,
                k_norm: f32t(&format!("{p}.attn_k_norm.weight"))?,
                attn_gate: qw(&format!("{p}.attn_gate.weight"))?,
                post_attn_norm: f32t(&format!("{p}.post_attention_norm.weight"))?,
                ffn_norm: f32t(&format!("{p}.ffn_norm.weight"))?,
                ffn_gate: qw(&format!("{p}.ffn_gate.weight"))?,
                ffn_up: qw(&format!("{p}.ffn_up.weight"))?,
                ffn_down: qw(&format!("{p}.ffn_down.weight"))?,
                post_ffn_norm: f32t(&format!("{p}.post_ffw_norm.weight"))?,
            });
        }

        let token_embd = qw("token_embd.weight")?;
        let output_norm = f32t("output_norm.weight")?;
        let output = if g.has_tensor("output.weight") { qw("output.weight")? } else { qw("token_embd.weight")? };
        let ones_hidden = s.clone_htod(&vec![1f32; cfg.hidden])?;
        let max_context = g.arch_key("context_length").and_then(|v| v.as_u64()).unwrap_or(8192) as usize;

        Ok(MuseGlimmerBackend {
            cfg,
            k,
            s,
            layers,
            token_embd,
            output_norm,
            output,
            ones_hidden,
            g,
            max_context,
            caches: std::collections::HashMap::new(),
            dflash: None,
            fused_hiddens: std::collections::HashMap::new(),
        })
    }

    /// Attach a companion `dflash-*.gguf` EAGLE-3 speculative draft model.
    pub fn attach_dflash(&mut self, path: impl AsRef<std::path::Path>, ordinal: usize) -> Result<()> {
        let df = crate::dflash::DflashDraft::load(path, ordinal)?;
        self.dflash = Some(df);
        Ok(())
    }

    /// Logits for the final token of `tokens` (full recompute oracle; the KV path is `step`).
    pub fn prefill_last_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut cache = self.alloc_cache(tokens.len().max(16))?;
        let mut rows = self.step(&mut cache, None, 0, tokens, true, false)?;
        rows.pop().context("need_logits")
    }

    fn alloc_cache(&self, cap: usize) -> Result<KvCache> {
        let c = &self.cfg;
        let per = c.n_kv_heads * c.head_dim;
        let mut k = Vec::with_capacity(c.n_layers);
        let mut v = Vec::with_capacity(c.n_layers);
        for _ in 0..c.n_layers {
            k.push(self.s.alloc_zeros::<f32>(cap * per)?);
            v.push(self.s.alloc_zeros::<f32>(cap * per)?);
        }
        Ok(KvCache { len: 0, cap, k, v })
    }

    fn ensure_cap(&self, cache: &mut KvCache, needed: usize) -> Result<()> {
        if needed <= cache.cap {
            return Ok(());
        }
        let c = &self.cfg;
        let per = c.n_kv_heads * c.head_dim;
        let newcap = needed.next_power_of_two().max(256).min(self.max_context.max(needed));
        for il in 0..c.n_layers {
            let mut nk = self.s.alloc_zeros::<f32>(newcap * per)?;
            let mut nv = self.s.alloc_zeros::<f32>(newcap * per)?;
            if cache.len > 0 {
                let n = cache.len * per;
                self.s.memcpy_dtod(&cache.k[il].slice(0..n), &mut nk.slice_mut(0..n))?;
                self.s.memcpy_dtod(&cache.v[il].slice(0..n), &mut nv.slice_mut(0..n))?;
            }
            cache.k[il] = nk;
            cache.v[il] = nv;
        }
        cache.cap = newcap;
        Ok(())
    }

    /// Incremental forward: run only `new_tokens` at absolute positions `pos0..`, append
    /// their K/V to `cache`, attend over the whole cache, and optionally capture `target_layers`
    /// hiddens for `DFlash` EAGLE-3 speculative drafting.
    fn step(
        &self,
        cache: &mut KvCache,
        mut fused_capture: Option<&mut CudaSlice<f32>>,
        pos0: usize,
        new_tokens: &[u32],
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
        let (h, nql, nkv, hd) = (c.hidden, c.n_q_heads, c.n_kv_heads, c.head_dim);
        let t_n = new_tokens.len();
        let total = pos0 + t_n;
        self.ensure_cap(cache, total)?;
        let s = &self.s;
        let k = &self.k;
        let (m, hu) = (t_n as u32, h as u32);
        let per = nkv * hd;
        let n_kv_tokens = total as u32;

        // --- input embedding: GPU GGUF gather (any quant type!), then RMS-norm with no weight ---
        for &tok in new_tokens {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
        }
        let ids_dev = s.clone_htod(new_tokens)?;
        let mut x = s.alloc_zeros::<f32>(t_n * h)?;
        self.token_embd.gather(k, &mut x, &ids_dev, m)?;
        k.rms_norm_inplace(&mut x, &self.ones_hidden, c.eps, m, hu)?; // embd_norm (no weight)

        // RoPE tables for the new tokens' absolute positions (same base for swa & global).
        let (cos, sin) = rope_neox_tables_range(pos0, t_n, hd, c.rope_base, None);
        let (cos, sin) = (s.clone_htod(&cos)?, s.clone_htod(&sin)?);

        // scratch
        let mut normed = s.alloc_zeros::<f32>(t_n * h)?;
        let mut q = s.alloc_zeros::<f32>(t_n * nql * hd)?;
        let mut kbuf = s.alloc_zeros::<f32>(t_n * nkv * hd)?;
        let mut vbuf = s.alloc_zeros::<f32>(t_n * nkv * hd)?;
        let mut attn = s.alloc_zeros::<f32>(t_n * nql * hd)?;
        let mut gatev = s.alloc_zeros::<f32>(t_n * nql * hd)?;
        let mut o = s.alloc_zeros::<f32>(t_n * h)?;
        let mut gatef = s.alloc_zeros::<f32>(t_n * c.n_ff)?;
        let mut up = s.alloc_zeros::<f32>(t_n * c.n_ff)?;
        let mut down = s.alloc_zeros::<f32>(t_n * h)?;
        let mut x_act = (m == 1 && h % 32 == 0).then(|| s.alloc_zeros::<u8>((h / 32) * 40)).transpose()?;

        for il in 0..c.n_layers {
            let swa = c.is_swa[il];
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];
            let scale = 1.0 / (hd as f32).sqrt();

            // --- attention ---
            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?; // pre-attn norm (also gate input)
            if let Some(act) = &mut x_act {
                k.quantize_act_q8(act, &normed, (h / 32) as u32)?;
            }
            lw.wq.matmul(k, &mut q, &normed, x_act.as_ref(), m)?;
            lw.wk.matmul(k, &mut kbuf, &normed, x_act.as_ref(), m)?;
            lw.wv.matmul(k, &mut vbuf, &normed, x_act.as_ref(), m)?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
            k.rms_norm_inplace(&mut kbuf, &lw.k_norm, c.eps, (t_n * nkv) as u32, hd as u32)?;
            // Muse-Glimmer uses iRoPE (`layer_rope_theta = 0` / NoPE on global `!swa` layers,
            // NORM interleaved RoPE on sliding-window `swa` layers).
            if swa {
                k.rope(&mut q, &cos, &sin, m, nql as u32, hd as u32)?;
                k.rope(&mut kbuf, &cos, &sin, m, nkv as u32, hd as u32)?;
            }

            // append K/V into the cache at [pos0, total), then attend over the whole cache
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
                    scale,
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
                    scale,
                    window,
                )?;
            }

            // attention output gate: attn *= sigmoid(attn_gate @ pre_attn_hidden)
            lw.attn_gate.matmul(k, &mut gatev, &normed, x_act.as_ref(), m)?;
            k.sigmoid_inplace(&mut gatev, (t_n * nql * hd) as u32)?;
            k.mul_assign(&mut attn, &gatev, (t_n * nql * hd) as u32)?;

            lw.wo.matmul(k, &mut o, &attn, None, m)?;
            k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.post_eps, m, hu)?; // post-attn norm (eps 1e-8)
            k.add_assign(&mut x, &o, (t_n * h) as u32)?; // ffn_inp = attn_out + inpSA

            // --- FFN (SwiGLU, dense) ---
            let iu = c.n_ff as u32;
            let i_n = (t_n * c.n_ff) as u32;
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            if m == 1 {
                k.ffn_gate_up_gguf(
                    &mut gatef,
                    &lw.ffn_gate.bytes,
                    lw.ffn_gate.ty,
                    &lw.ffn_up.bytes,
                    lw.ffn_up.ty,
                    &normed,
                    hu,
                    iu,
                    0,
                )?;
            } else {
                lw.ffn_gate.matmul(k, &mut gatef, &normed, None, m)?;
                lw.ffn_up.matmul(k, &mut up, &normed, None, m)?;
                k.silu_inplace(&mut gatef, i_n)?;
                k.mul_assign(&mut gatef, &up, i_n)?;
            }
            lw.ffn_down.matmul(k, &mut down, &gatef, None, m)?;
            k.rms_norm_inplace(&mut down, &lw.post_ffn_norm, c.post_eps, m, hu)?; // post-ffn norm (eps 1e-8)
            k.add_assign(&mut x, &down, (t_n * h) as u32)?;

            if let (Some(df), Some(cap_buf)) = (&self.dflash, fused_capture.as_deref_mut()) {
                if let Some(slot_idx) = df.config().target_layers.iter().position(|&tl| tl == il) {
                    s.memcpy_dtod(
                        &x.slice((t_n - 1) * h..t_n * h),
                        &mut cap_buf.slice_mut(slot_idx * h..(slot_idx + 1) * h),
                    )?;
                }
            }
        }

        cache.len = total;
        if !need_logits && !all_logits {
            s.synchronize()?;
            return Ok(vec![]);
        }

        // --- head: output_norm, untied LM head, logit_scale, final softcap ---
        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        if let Some(act) = &mut x_act {
            k.quantize_act_q8(act, &normed, (h / 32) as u32)?;
        }
        let mut logits = s.alloc_zeros::<f32>(t_n * c.vocab)?;
        self.output.matmul(k, &mut logits, &normed, x_act.as_ref(), m)?;
        if (c.logit_scale - 1.0).abs() > f32::EPSILON {
            k.scale(&mut logits, c.logit_scale, (t_n * c.vocab) as u32)?;
        }
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
        }
        s.synchronize()?;
        let all = s.clone_dtoh(&logits)?;
        if all_logits {
            return Ok((0..t_n).map(|i| all[i * c.vocab..(i + 1) * c.vocab].to_vec()).collect());
        }
        let last = t_n - 1;
        Ok(vec![all[last * c.vocab..(last + 1) * c.vocab].to_vec()])
    }

    fn forward_cached(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        need_logits: bool,
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let mut cache = match self.caches.remove(&seq) {
            Some(c) => c,
            None => self.alloc_cache((pos0 + new_tokens.len()).max(256))?,
        };
        let mut cap = if let Some(df) = &self.dflash {
            let need_f = df.config().target_layers.len() * self.cfg.hidden;
            Some(match self.fused_hiddens.remove(&seq) {
                Some(b) if b.len() >= need_f => b,
                _ => self.s.alloc_zeros::<f32>(need_f)?,
            })
        } else {
            None
        };
        let r = self.step(&mut cache, cap.as_mut(), pos0, new_tokens, need_logits, all_logits);
        self.caches.insert(seq, cache);
        if let Some(cb) = cap {
            self.fused_hiddens.insert(seq, cb);
        }
        r
    }
}

impl tllm_core::engine::Backend for MuseGlimmerBackend {
    fn info(&self) -> tllm_core::engine::BackendInfo {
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
        let mut out = Vec::new();
        for it in items {
            let mut rows = self.forward_cached(it.seq, it.start_pos, &it.tokens, it.need_logits, false)?;
            out.append(&mut rows);
        }
        Ok(out)
    }

    fn propose_draft(&mut self, seq: tllm_core::kv::SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let (Some(df), Some(fh)) = (&self.dflash, self.fused_hiddens.get(&seq)) else {
            return Ok(vec![]);
        };
        let Some(&prev_tok) = tokens.last() else {
            return Ok(vec![]);
        };
        df.draft_with_main(
            fh,
            prev_tok,
            max_draft,
            &self.token_embd,
            &self.ones_hidden,
            &self.output_norm,
            &self.output,
            self.cfg.vocab,
            self.cfg.logit_scale,
            self.cfg.final_softcap,
            tokens.len().saturating_sub(1),
        )
    }

    fn verify_draft(
        &mut self,
        seq: tllm_core::kv::SeqId,
        start_pos: usize,
        tokens: &[u32],
        _block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_cached(seq, start_pos, tokens, true, true)
    }

    fn truncate_seq(&mut self, seq: tllm_core::kv::SeqId, new_computed_len: usize) {
        if let Some(c) = self.caches.get_mut(&seq) {
            c.len = c.len.min(new_computed_len);
        }
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Muse Glimmer is a chat model; use /v1/chat/completions, not /v1/embeddings")
    }

    fn release(&mut self, seq: tllm_core::kv::SeqId) {
        self.caches.remove(&seq);
        self.fused_hiddens.remove(&seq);
    }
}
