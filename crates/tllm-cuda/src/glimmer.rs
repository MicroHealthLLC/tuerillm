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
use half::f16;
use tllm_gguf::{GgmlType, Gguf};

use crate::ptx::{rope_neox_tables_range, Kernels};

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
    wq: CudaSlice<u8>,
    wk: CudaSlice<u8>,
    wv: CudaSlice<u8>,
    wo: CudaSlice<u8>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    attn_gate: CudaSlice<u8>,
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: CudaSlice<u8>,
    ffn_up: CudaSlice<u8>,
    ffn_down: CudaSlice<u8>,
    post_ffn_norm: CudaSlice<f32>,
}

pub struct MuseGlimmerBackend {
    cfg: GlimmerConfig,
    k: Kernels,
    s: Arc<CudaStream>,
    layers: Vec<LayerWeights>,
    output_norm: CudaSlice<f32>,
    output: CudaSlice<u8>, // untied LM head, Q8_0 [vocab, hidden]
    ones_hidden: CudaSlice<f32>,
    g: Gguf,
    max_context: usize,
    caches: std::collections::HashMap<tllm_core::kv::SeqId, KvCache>,
}

fn dequant_q8_0_row(bytes: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    let nb = n / 32;
    for b in 0..nb {
        let blk = &bytes[b * 34..b * 34 + 34];
        let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for i in 0..32 {
            out[b * 32 + i] = scale * (blk[2 + i] as i8 as f32);
        }
    }
    out
}

impl MuseGlimmerBackend {
    pub fn load(path: impl AsRef<std::path::Path>, ordinal: usize, cfg: GlimmerConfig) -> Result<MuseGlimmerBackend> {
        let ctx = CudaContext::new(ordinal).context("create CUDA context")?;
        let k = Kernels::load(&ctx)?;
        let s = ctx.default_stream();
        let g = Gguf::open(&path)?;

        let q8 = |name: &str| -> Result<CudaSlice<u8>> {
            let t = g.tensor(name)?;
            if t.ty != GgmlType::Q8_0 {
                bail!("{name}: expected Q8_0, got {:?}", t.ty);
            }
            Ok(s.clone_htod(g.tensor_bytes(t)?)?)
        };
        let f32t = |name: &str| -> Result<CudaSlice<f32>> {
            let t = g.tensor(name)?;
            if t.ty != GgmlType::F32 {
                bail!("{name}: expected F32, got {:?}", t.ty);
            }
            let v: Vec<f32> = g
                .tensor_bytes(t)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(s.clone_htod(&v)?)
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            layers.push(LayerWeights {
                attn_norm: f32t(&format!("{p}.attn_norm.weight"))?,
                wq: q8(&format!("{p}.attn_q.weight"))?,
                wk: q8(&format!("{p}.attn_k.weight"))?,
                wv: q8(&format!("{p}.attn_v.weight"))?,
                wo: q8(&format!("{p}.attn_output.weight"))?,
                q_norm: f32t(&format!("{p}.attn_q_norm.weight"))?,
                k_norm: f32t(&format!("{p}.attn_k_norm.weight"))?,
                attn_gate: q8(&format!("{p}.attn_gate.weight"))?,
                post_attn_norm: f32t(&format!("{p}.post_attention_norm.weight"))?,
                ffn_norm: f32t(&format!("{p}.ffn_norm.weight"))?,
                ffn_gate: q8(&format!("{p}.ffn_gate.weight"))?,
                ffn_up: q8(&format!("{p}.ffn_up.weight"))?,
                ffn_down: q8(&format!("{p}.ffn_down.weight"))?,
                post_ffn_norm: f32t(&format!("{p}.post_ffw_norm.weight"))?,
            });
        }

        let output_norm = f32t("output_norm.weight")?;
        let output = q8("output.weight")?;
        let ones_hidden = s.clone_htod(&vec![1f32; cfg.hidden])?;
        let max_context = g.arch_key("context_length").and_then(|v| v.as_u64()).unwrap_or(8192) as usize;

        Ok(MuseGlimmerBackend {
            cfg,
            k,
            s,
            layers,
            output_norm,
            output,
            ones_hidden,
            g,
            max_context,
            caches: std::collections::HashMap::new(),
        })
    }

    /// Logits for the final token of `tokens` (full recompute oracle; the KV path is `step`).
    pub fn prefill_last_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut cache = self.alloc_cache(tokens.len().max(16))?;
        self.step(&mut cache, 0, tokens, true)?.context("need_logits")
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
    /// their K/V to `cache`, attend over the whole cache. Returns the last token's logits
    /// when `need_logits`.
    fn step(
        &self,
        cache: &mut KvCache,
        pos0: usize,
        new_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        if new_tokens.is_empty() {
            return Ok(None);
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
        let q_cols = (nql * hd) as u32;
        let kv_cols = (nkv * hd) as u32;
        let per = nkv * hd;
        let n_kv_tokens = total as u32;

        // --- input embedding: host Q8 gather, then RMS-norm with no weight (ones) ---
        let embd = self.g.tensor("token_embd.weight")?;
        let embd_bytes = self.g.tensor_bytes(embd)?;
        let row_q8 = (h / 32) * 34;
        let mut x_host = vec![0f32; t_n * h];
        for (ti, &tok) in new_tokens.iter().enumerate() {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
            let row = &embd_bytes[tok as usize * row_q8..(tok as usize + 1) * row_q8];
            let d = dequant_q8_0_row(row, h);
            x_host[ti * h..(ti + 1) * h].copy_from_slice(&d);
        }
        let mut x = s.clone_htod(&x_host)?;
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

        for il in 0..c.n_layers {
            let swa = c.is_swa[il];
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];
            let scale = 1.0 / (hd as f32).sqrt();

            // --- attention ---
            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?; // pre-attn norm (also gate input)
            k.gemm_q8_0(&mut q, &lw.wq, &normed, m, hu, q_cols)?;
            k.gemm_q8_0(&mut kbuf, &lw.wk, &normed, m, hu, kv_cols)?;
            k.gemm_q8_0(&mut vbuf, &lw.wv, &normed, m, hu, kv_cols)?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
            k.rms_norm_inplace(&mut kbuf, &lw.k_norm, c.eps, (t_n * nkv) as u32, hd as u32)?;
            // Muse-Glimmer uses NORM (interleaved 2i,2i+1) RoPE, not split-half NEOX.
            k.rope(&mut q, &cos, &sin, m, nql as u32, hd as u32)?;
            k.rope(&mut kbuf, &cos, &sin, m, nkv as u32, hd as u32)?;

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
            k.gemm_q8_0(&mut gatev, &lw.attn_gate, &normed, m, hu, q_cols)?;
            k.sigmoid_inplace(&mut gatev, (t_n * nql * hd) as u32)?;
            k.mul_assign(&mut attn, &gatev, (t_n * nql * hd) as u32)?;

            k.gemm_q8_0(&mut o, &lw.wo, &attn, m, q_cols, hu)?;
            k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.post_eps, m, hu)?; // post-attn norm (eps 1e-8)
            k.add_assign(&mut x, &o, (t_n * h) as u32)?; // ffn_inp = attn_out + inpSA

            // --- FFN (SwiGLU, dense) ---
            let iu = c.n_ff as u32;
            let i_n = (t_n * c.n_ff) as u32;
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            if m == 1 {
                k.ffn_gate_up_silu_q8(&mut gatef, &lw.ffn_gate, &lw.ffn_up, &normed, hu, iu)?;
            } else {
                k.gemm_q8_0(&mut gatef, &lw.ffn_gate, &normed, m, hu, iu)?;
                k.gemm_q8_0(&mut up, &lw.ffn_up, &normed, m, hu, iu)?;
                k.silu_inplace(&mut gatef, i_n)?;
                k.mul_assign(&mut gatef, &up, i_n)?;
            }
            k.gemm_q8_0(&mut down, &lw.ffn_down, &gatef, m, iu, hu)?;
            k.rms_norm_inplace(&mut down, &lw.post_ffn_norm, c.post_eps, m, hu)?; // post-ffn norm (eps 1e-8)
            k.add_assign(&mut x, &down, (t_n * h) as u32)?;
        }

        cache.len = total;
        if !need_logits {
            s.synchronize()?;
            return Ok(None);
        }

        // --- head: output_norm, untied LM head, logit_scale, final softcap ---
        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        let mut logits = s.alloc_zeros::<f32>(t_n * c.vocab)?;
        k.gemm_q8_0(&mut logits, &self.output, &normed, m, hu, c.vocab as u32)?;
        if (c.logit_scale - 1.0).abs() > f32::EPSILON {
            k.scale(&mut logits, c.logit_scale, (t_n * c.vocab) as u32)?;
        }
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
        }
        s.synchronize()?;
        let all = s.clone_dtoh(&logits)?;
        let last = t_n - 1;
        Ok(Some(all[last * c.vocab..(last + 1) * c.vocab].to_vec()))
    }

    fn forward_cached(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut cache = match self.caches.remove(&seq) {
            Some(c) => c,
            None => self.alloc_cache((pos0 + new_tokens.len()).max(256))?,
        };
        let r = self.step(&mut cache, pos0, new_tokens, need_logits);
        self.caches.insert(seq, cache);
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
            let logits = self.forward_cached(it.seq, it.start_pos, &it.tokens, it.need_logits)?;
            if it.need_logits {
                out.push(logits.expect("need_logits step must return logits"));
            }
        }
        Ok(out)
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Muse Glimmer is a chat model; use /v1/chat/completions, not /v1/embeddings")
    }

    fn release(&mut self, seq: tllm_core::kv::SeqId) {
        self.caches.remove(&seq);
    }
}
