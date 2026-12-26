//! Gemma 4 E2B — prefill forward pass on the GPU, from a Q8_0 GGUF.
//!
//! TueriLLM's first GGUF chat model. Unlike the embed tower this is NOT a vanilla
//! transformer: it has Per-Layer Embeddings (PLE), qk/v-norm, 4:1 sliding/global attention
//! with distinct head dims (256/512), NEOX RoPE (proportional on global layers), KV sharing
//! on the deep layers, Gemma "sandwich" double-norms, and a final logit softcap. The exact
//! forward (with sources) is docs/GEMMA4.md; this file implements it correctness-first,
//! reusing the committed kernels (Q8_0 GEMM, rms_norm, softcap) plus the new additive ones
//! (rope_neox, gelu_tanh, attn_gqa_window, scale).
//!
//! Correctness-first: one sequence at a time, full (unpruned) attention, logits for the last
//! token. Validated against a llama.cpp logit oracle (scripts/gemma_reference.sh).

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{sys, CudaContext, CudaGraph, CudaSlice, CudaStream, DevicePtr};
use tllm_gguf::{GgmlType, Gguf};

use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{rope_neox_tables, rope_neox_tables_at, rope_neox_tables_range, Kernels};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};

#[derive(Debug, Clone)]
pub struct GemmaConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_ple: usize, // per-layer-input embedding dim (256)
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim_global: usize,
    pub head_dim_swa: usize,
    pub intermediate: Vec<usize>, // per layer (MatFormer: E2B is 6144 for layers 0..15, 12288 after)
    pub vocab: usize,
    pub sliding_window: u32,
    pub rope_base_global: f64,
    pub rope_base_swa: f64,
    pub eps: f32,
    pub final_softcap: f32,
    pub own_kv_layers: usize, // layers [0, own_kv_layers) keep their own KV
    pub is_swa: Vec<bool>,    // per-layer: true = sliding, false = global
}

impl GemmaConfig {
    /// Read the E2B shape from the GGUF metadata (keys documented in docs/GEMMA4.md).
    pub fn from_gguf(g: &Gguf) -> Result<GemmaConfig> {
        let u = |k: &str| g.arch_key(k).and_then(|v| v.as_u64());
        let f = |k: &str| g.arch_key(k).and_then(|v| v.as_f64());
        let n_layers = u("block_count").context("block_count")? as usize;
        let is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(tllm_gguf::Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => bail!("gemma4: missing sliding_window_pattern"),
        };
        let shared = u("attention.shared_kv_layers").unwrap_or(0) as usize;
        Ok(GemmaConfig {
            hidden: u("embedding_length").context("embedding_length")? as usize,
            n_layers,
            n_ple: u("embedding_length_per_layer_input").unwrap_or(256) as usize,
            n_q_heads: u("attention.head_count").context("head_count")? as usize,
            n_kv_heads: g
                .arch_key("attention.head_count_kv")
                .and_then(|v| match v {
                    tllm_gguf::Value::Array(a) => a.first().and_then(|x| x.as_u64()),
                    v => v.as_u64(),
                })
                .unwrap_or(1) as usize,
            head_dim_global: u("attention.key_length").context("key_length")? as usize,
            head_dim_swa: u("attention.key_length_swa").context("key_length_swa")? as usize,
            // Per-layer, from each ffn_up tensor (ne1 = n_out). E2B is MatFormer: 6144 for the
            // first 15 layers, 12288 after. The tensor shape is authoritative.
            intermediate: (0..n_layers)
                .map(|i| {
                    g.tensor(&format!("blk.{i}.ffn_up.weight"))
                        .ok()
                        .and_then(|t| t.dims.get(1).copied())
                        .map(|x| x as usize)
                        .context("ffn_up dims")
                })
                .collect::<Result<Vec<_>>>()?,
            vocab: u("vocab_size")
                .or_else(|| g.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len() as u64))
                .context("vocab_size")? as usize,
            sliding_window: u("attention.sliding_window").unwrap_or(512) as u32,
            rope_base_global: f("rope.freq_base").unwrap_or(1_000_000.0),
            rope_base_swa: f("rope.freq_base_swa").unwrap_or(10_000.0),
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            final_softcap: f("final_logit_softcapping").unwrap_or(0.0) as f32,
            own_kv_layers: n_layers.saturating_sub(shared),
            is_swa,
        })
    }

    fn head_dim(&self, il: usize) -> usize {
        if self.is_swa[il] {
            self.head_dim_swa
        } else {
            self.head_dim_global
        }
    }
}

/// Persistent per-sequence KV cache. Only the `own_kv_layers` keep storage; KV-shared
/// layers read an earlier layer's entry at attention time. Each `k[il]`/`v[il]` is a
/// device buffer `[cap, n_kv_heads, head_dim(il)]`; `len` tokens are valid.
struct KvCache {
    len: usize,
    cap: usize,
    k: Vec<CudaSlice<f32>>,
    v: Vec<CudaSlice<f32>>,
    /// Cached device base address (u64) of each layer's k/v buffer, for the batched-decode
    /// attention's per-sequence pointer array. Refreshed whenever k/v are (re)allocated.
    k_ptr: Vec<u64>,
    v_ptr: Vec<u64>,
}

/// Device base address of a slice (for building per-sequence pointer arrays).
fn dev_addr(s: &CudaStream, sl: &CudaSlice<f32>) -> u64 {
    let (p, _g) = sl.device_ptr(s);
    p
}

struct LayerWeights {
    attn_norm: CudaSlice<f32>,
    wq: QuantWeight,
    wk: QuantWeight,
    wv: QuantWeight,
    wo: QuantWeight,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: QuantWeight,
    ffn_up: QuantWeight,
    ffn_down: QuantWeight,
    post_ffw_norm: CudaSlice<f32>,
    ple_inp_gate: CudaSlice<f32>, // F32 in the GGUF
    ple_proj: CudaSlice<f32>,     // F32 in the GGUF
    ple_post_norm: CudaSlice<f32>,
    out_scale: f32,
}

/// Loaded Gemma 4 model, bound to one GPU (supports all GGUF quantizations + mixed UD-*).
pub struct GemmaBackend {
    cfg: GemmaConfig,
    ctx: Arc<CudaContext>,
    k: Kernels,
    s: Arc<CudaStream>,
    layers: Vec<LayerWeights>,
    output_norm: CudaSlice<f32>,
    token_embd_gpu: QuantWeight, // [vocab, hidden] for GPU gather & tied/untied LM head
    output_gpu: Option<QuantWeight>,
    ple_proj_w_gpu: QuantWeight, // per_layer_model_proj, uploaded once
    // host-side tables (mmap kept alive) for PLE:
    g: Gguf,
    per_layer_proj_norm: Vec<f32>, // [n_ple]
    max_context: usize,
    // Persistent KV cache per sequence for incremental decode (standalone examples / bench).
    caches: std::collections::HashMap<tllm_core::kv::SeqId, KvCache>,
    // Optional GPU PagedKvPool (`F16` / `BF16` / `FP8_E4M3`) for multi-user serving + prefix caching!
    paged_kv: Option<PagedKvPool>,
    fallback_tables: std::collections::HashMap<tllm_core::kv::SeqId, Vec<u32>>,
    next_fallback_block: u32,
    vision: Option<crate::gemma_vision::VisionTower>,
}

/// Dequantize `n` values of any GGUF row from raw bytes (host helper for PLE table).
fn dequant_any_row(ty: GgmlType, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let mut out = vec![0f32; n];
    tllm_core::ops::dequant_gguf_row(ty, bytes, &mut out)?;
    Ok(out)
}

impl GemmaBackend {
    pub fn load(path: impl AsRef<std::path::Path>, ordinal: usize, cfg: GemmaConfig) -> Result<GemmaBackend> {
        Self::load_with_isq(path, ordinal, cfg, IsqMode::None)
    }

    pub fn load_with_isq(
        path: impl AsRef<std::path::Path>,
        ordinal: usize,
        cfg: GemmaConfig,
        isq: IsqMode,
    ) -> Result<GemmaBackend> {
        let ctx = CudaContext::new(ordinal).context("create CUDA context")?;
        let k = Kernels::load(&ctx)?;
        let s = ctx.default_stream();
        let g = Gguf::open(&path)?;

        let qw = |name: &str| -> Result<QuantWeight> { QuantWeight::load_2d(&g, &s, name, isq) };
        let f32t = |name: &str| -> Result<(CudaSlice<f32>, Vec<f32>)> { load_f32_vec(&g, &s, name) };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let out_scale = f32t(&format!("{p}.layer_output_scale.weight"))
                .map(|(_, v)| v.first().copied().unwrap_or(1.0))
                .unwrap_or(1.0);
            layers.push(LayerWeights {
                attn_norm: f32t(&format!("{p}.attn_norm.weight"))?.0,
                wq: qw(&format!("{p}.attn_q.weight"))?,
                wk: qw(&format!("{p}.attn_k.weight"))?,
                wv: qw(&format!("{p}.attn_v.weight"))?,
                wo: qw(&format!("{p}.attn_output.weight"))?,
                q_norm: f32t(&format!("{p}.attn_q_norm.weight"))?.0,
                k_norm: f32t(&format!("{p}.attn_k_norm.weight"))?.0,
                post_attn_norm: f32t(&format!("{p}.post_attention_norm.weight"))?.0,
                ffn_norm: f32t(&format!("{p}.ffn_norm.weight"))?.0,
                ffn_gate: qw(&format!("{p}.ffn_gate.weight"))?,
                ffn_up: qw(&format!("{p}.ffn_up.weight"))?,
                ffn_down: qw(&format!("{p}.ffn_down.weight"))?,
                post_ffw_norm: f32t(&format!("{p}.post_ffw_norm.weight"))?.0,
                ple_inp_gate: f32t(&format!("{p}.inp_gate.weight"))?.0,
                ple_proj: f32t(&format!("{p}.proj.weight"))?.0,
                ple_post_norm: f32t(&format!("{p}.per_layer_post_norm.weight"))
                    .or_else(|_| f32t(&format!("{p}.post_norm.weight")))?
                    .0,
                out_scale,
            });
        }

        let output_norm = f32t("output_norm.weight")?.0;
        let token_embd_gpu = qw("token_embd.weight")?;
        let output_gpu = g.has_tensor("output.weight").then(|| qw("output.weight")).transpose()?;
        let per_layer_proj_norm = f32t("per_layer_proj_norm.weight")?.1;
        let ple_proj_w_gpu = qw("per_layer_model_proj.weight")?;
        let max_context = g.arch_key("context_length").and_then(|v| v.as_u64()).unwrap_or(8192) as usize;

        Ok(GemmaBackend {
            cfg,
            ctx,
            k,
            s,
            layers,
            output_norm,
            token_embd_gpu,
            output_gpu,
            ple_proj_w_gpu,
            g,
            per_layer_proj_norm,
            max_context,
            caches: std::collections::HashMap::new(),
            paged_kv: None,
            fallback_tables: std::collections::HashMap::new(),
            next_fallback_block: 0,
            vision: None,
        })
    }

    /// Upgrade Gemma 4 to a compact GPU `PagedKvPool` (`FP8_E4M3` / `BF16` / `F16`) over the
    /// `own_kv_layers` (with KV-shared deep layers reading the pooled `src_swa`/`src_global` pages),
    /// shrinking KV memory ~5.2× (`FP8`) and enabling 131K context + 64-seq `m=B` batching + prefix cache!
    pub fn enable_paged_kv(
        &mut self,
        cc: tllm_core::gpu::ComputeCap,
        kv_cache_dtype: &str,
        kv_block_size: usize,
        max_context: usize,
        kv_bytes_budget: u64,
    ) -> Result<()> {
        let kv_dtype = KvDtype::resolve(kv_cache_dtype, cc)?;
        let block_size = kv_block_size.max(16);
        let kv_dims: Vec<usize> =
            (0..self.cfg.own_kv_layers).map(|il| self.cfg.n_kv_heads * self.cfg.head_dim(il)).collect();
        let bytes_per_block: usize =
            kv_dims.iter().map(|&d| 2 * block_size * d * kv_dtype.bytes_per_elem()).sum::<usize>().max(256);

        let free_vram = self.ctx.mem_get_info().map(|(f, _)| f as u64).unwrap_or(4 << 30);
        // Leave room for optional vision tower (~1.1 GiB) and step activations (~1.4 GiB).
        let vision_reserve = if self.vision.is_some() { 0 } else { 1200 << 20 };
        let safe_free = free_vram.saturating_sub(vision_reserve + (free_vram * 12 / 100).max(1400 << 20));
        let budget = if kv_bytes_budget > 0 { kv_bytes_budget.min(safe_free) } else { safe_free };
        let num_blocks = ((budget as usize) / bytes_per_block).clamp(64, 524_288);

        let pool = PagedKvPool::allocate(&self.s, num_blocks, block_size, kv_dims, kv_dtype)?;
        if max_context > 0 {
            self.max_context = max_context;
        }
        tracing::info!(
            "Gemma 4 enabled {:?} PagedKvPool: {} blocks ({} tokens capacity)",
            kv_dtype,
            num_blocks,
            num_blocks * block_size
        );
        self.paged_kv = Some(pool);
        Ok(())
    }

    fn ensure_block_table(&mut self, seq: tllm_core::kv::SeqId, needed_len: usize, provided: &[u32]) -> Vec<u32> {
        if !provided.is_empty() {
            return provided.to_vec();
        }
        let pool = self.paged_kv.as_ref().unwrap();
        let bs = pool.block_size;
        let max_blks = pool.num_blocks as u32;
        let needed = needed_len.div_ceil(bs).max(1);
        let entry = self.fallback_tables.entry(seq).or_default();
        while entry.len() < needed {
            let b = self.next_fallback_block % max_blks.max(1);
            self.next_fallback_block = self.next_fallback_block.wrapping_add(1);
            entry.push(b);
        }
        entry.clone()
    }

    /// Attach a companion `mmproj-*.gguf` Gemma 4 vision projector tower.
    pub fn attach_vision(&mut self, mmproj: impl AsRef<std::path::Path>, ordinal: usize) -> Result<()> {
        let vt = crate::gemma_vision::VisionTower::load(mmproj, ordinal)?;
        self.vision = Some(vt);
        Ok(())
    }

    /// Logits for the final token of `tokens` (prefill). Shape `[vocab]`.
    pub fn prefill_last_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let all = self.prefill_logits(tokens)?;
        let t = tokens.len() - 1;
        Ok(all[t * self.cfg.vocab..(t + 1) * self.cfg.vocab].to_vec())
    }

    /// Logits for every token (`[n_tokens, vocab]`, row-major).
    pub fn prefill_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_logits_impl(tokens, &[])
    }

    /// **Multimodal prefill**: like [`Self::prefill_logits`], but the input embeddings at the
    /// image-placeholder positions are **overwritten** with projected image soft tokens
    /// (dim = `hidden`, already in text hidden space — NOT scaled by √hidden), per
    /// `docs/GEMMA4_VISION.md`. `overrides` is `(position, &[hidden])`. Text-only callers use
    /// the plain `prefill_logits` fast path (no overrides).
    pub fn prefill_logits_multimodal(&self, tokens: &[u32], overrides: &[(usize, &[f32])]) -> Result<Vec<f32>> {
        self.prefill_logits_impl(tokens, overrides)
    }

    /// Last token's logits for a text+image prompt. `[vocab]`.
    pub fn prefill_last_logits_multimodal(&self, tokens: &[u32], overrides: &[(usize, &[f32])]) -> Result<Vec<f32>> {
        let all = self.prefill_logits_impl(tokens, overrides)?;
        let t = tokens.len() - 1;
        Ok(all[t * self.cfg.vocab..(t + 1) * self.cfg.vocab].to_vec())
    }

    fn prefill_logits_impl(&self, tokens: &[u32], overrides: &[(usize, &[f32])]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        if tokens.is_empty() {
            bail!("empty input");
        }
        let (h, nql, nkv) = (c.hidden, c.n_q_heads, c.n_kv_heads);
        let t_n = tokens.len();
        let s = &self.s;
        let k = &self.k;
        let (m, hu) = (t_n as u32, h as u32);

        // --- 1. input embedding: host-gather token_embd (any GGUF quant), * sqrt(hidden) ---
        let embd = self.g.tensor("token_embd.weight")?;
        let embd_bytes = self.g.tensor_bytes(embd)?;
        let row_bytes = embd.ty.bytes_for(h as u64);
        let embd_scale = (h as f32).sqrt();
        let mut x_host = vec![0f32; t_n * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
            let row = &embd_bytes[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
            let d = dequant_any_row(embd.ty, row, h)?;
            for j in 0..h {
                x_host[ti * h + j] = d[j] * embd_scale;
            }
        }
        // Multimodal: overwrite image-placeholder positions with projected soft tokens
        // (already in text hidden space; no √hidden scaling — see docs/GEMMA4_VISION.md).
        for &(pos, emb) in overrides {
            if pos >= t_n {
                bail!("image soft-token position {pos} >= prompt length {t_n}");
            }
            if emb.len() != h {
                bail!("image soft-token dim {} != hidden {h}", emb.len());
            }
            x_host[pos * h..pos * h + h].copy_from_slice(emb);
        }
        let mut x = s.clone_htod(&x_host)?;

        // --- 0. Per-Layer Embeddings precompute → one [t_n, n_ple] buffer per layer ---
        let ple_layers = self.build_ple(tokens, &x)?;

        // --- RoPE tables per layer type ---
        let rope_freqs = self.rope_freqs_global()?;
        let (cos_g, sin_g) = rope_neox_tables(t_n, c.head_dim_global, c.rope_base_global, Some(&rope_freqs));
        let (cos_s, sin_s) = rope_neox_tables(t_n, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (s.clone_htod(&cos_g)?, s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (s.clone_htod(&cos_s)?, s.clone_htod(&sin_s)?);

        let ones = s.clone_htod(&vec![1f32; c.head_dim_global.max(c.head_dim_swa)])?;

        // scratch (sized to the max head dim / intermediate)
        let hd_max = c.head_dim_global;
        let mut normed = s.alloc_zeros::<f32>(t_n * h)?;
        let mut q = s.alloc_zeros::<f32>(t_n * nql * hd_max)?;
        let mut kbuf = s.alloc_zeros::<f32>(t_n * nkv * hd_max)?;
        let mut vbuf = s.alloc_zeros::<f32>(t_n * nkv * hd_max)?;
        let mut attn = s.alloc_zeros::<f32>(t_n * nql * hd_max)?;
        let mut o = s.alloc_zeros::<f32>(t_n * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = s.alloc_zeros::<f32>(t_n * imax)?;
        let mut up = s.alloc_zeros::<f32>(t_n * imax)?;
        let mut down = s.alloc_zeros::<f32>(t_n * h)?;
        let mut pe = s.alloc_zeros::<f32>(t_n * c.n_ple)?;
        let mut pe_proj = s.alloc_zeros::<f32>(t_n * h)?;

        // KV of layers that shared layers read (source is always own_kv_layers-2 (swa) or -1 (global)).
        let src_swa = c.own_kv_layers - 2;
        let src_global = c.own_kv_layers - 1;
        let mut saved_kv: Vec<Option<(CudaSlice<f32>, CudaSlice<f32>)>> = (0..c.n_layers).map(|_| None).collect();

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];

            // --- attention ---
            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            lw.wq.matmul(k, &mut q, &normed, None, m)?;
            // qk-norm over head_dim: treat Q as [t_n*nql, hd] rows.
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if il < c.own_kv_layers {
                lw.wk.matmul(k, &mut kbuf, &normed, None, m)?;
                lw.wv.matmul(k, &mut vbuf, &normed, None, m)?;
                k.rms_norm_inplace(&mut kbuf, &lw.k_norm, c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &ones, c.eps, (t_n * nkv) as u32, hd as u32)?; // v-norm, no weight
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                if il == src_swa || il == src_global {
                    // Persist exactly this layer's valid KV range (kbuf/vbuf are max-head-dim sized).
                    let n = t_n * nkv * hd;
                    let kh = s.clone_dtoh(&kbuf)?;
                    let vh = s.clone_dtoh(&vbuf)?;
                    saved_kv[il] = Some((s.clone_htod(&kh[..n])?, s.clone_htod(&vh[..n])?));
                }
                k.attn_gqa_window(&mut attn, &q, &kbuf, &vbuf, m, nql as u32, nkv as u32, hd as u32, 1.0, window)?;
            } else {
                let src = if swa { src_swa } else { src_global };
                let (ks, vs) = saved_kv[src].as_ref().context("missing shared KV source")?;
                k.attn_gqa_window(&mut attn, &q, ks, vs, m, nql as u32, nkv as u32, hd as u32, 1.0, window)?;
            }
            lw.wo.matmul(k, &mut o, &attn, None, m)?; // wo: n_in = nql*hd
            k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?; // post-attn norm before residual
            k.add_assign(&mut x, &o, (t_n * h) as u32)?; // attn_out = o + x; x now holds attn_out

            // --- FFN (GeGLU, tanh gelu) — per-layer intermediate (MatFormer) ---
            let iu = c.intermediate[il] as u32;
            let i_n = (t_n * c.intermediate[il]) as u32;
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            if m == 1 {
                k.ffn_gate_up_gguf(
                    &mut gate,
                    &lw.ffn_gate.bytes,
                    lw.ffn_gate.ty,
                    &lw.ffn_up.bytes,
                    lw.ffn_up.ty,
                    &normed,
                    hu,
                    iu,
                    1,
                )?;
            } else {
                lw.ffn_gate.matmul(k, &mut gate, &normed, None, m)?;
                lw.ffn_up.matmul(k, &mut up, &normed, None, m)?;
                k.gelu_tanh_inplace(&mut gate, i_n)?;
                k.mul_assign(&mut gate, &up, i_n)?;
            }
            lw.ffn_down.matmul(k, &mut down, &gate, None, m)?;
            k.rms_norm_inplace(&mut down, &lw.post_ffw_norm, c.eps, m, hu)?; // post-ffn norm before residual
            k.add_assign(&mut x, &down, (t_n * h) as u32)?; // cur = down + attn_out

            // --- per-layer embedding injection ---
            // pe = gelu(inp_gate @ cur) * ple_layers[il]; cur += proj_norm(ple_proj @ pe)
            if std::env::var_os("TLLM_NO_PLE").is_none() {
                if m == 1 {
                    // Fused PLE: gate(gemv+gelu+mul) -> proj(fast f32 gemv) -> norm+add.
                    k.ple_gate(&mut pe, &lw.ple_inp_gate, &x, &ple_layers[il], hu, c.n_ple as u32)?;
                    k.gemv_f32(&mut pe_proj, &lw.ple_proj, &pe, c.n_ple as u32, hu)?;
                    k.rms_norm_add(&mut x, &pe_proj, &lw.ple_post_norm, c.eps, hu)?;
                } else {
                    k.gemm_f32(&mut pe, &lw.ple_inp_gate, &x, m, hu, c.n_ple as u32)?;
                    k.gelu_tanh_inplace(&mut pe, (t_n * c.n_ple) as u32)?;
                    k.mul_assign(&mut pe, &ple_layers[il], (t_n * c.n_ple) as u32)?;
                    k.gemm_f32(&mut pe_proj, &lw.ple_proj, &pe, m, c.n_ple as u32, hu)?;
                    k.rms_norm_inplace(&mut pe_proj, &lw.ple_post_norm, c.eps, m, hu)?;
                    k.add_assign(&mut x, &pe_proj, (t_n * h) as u32)?;
                }
            } // cur = pe_in + proj

            // --- per-layer output scale ---
            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (t_n * h) as u32)?;
            }
        }

        // --- head: output_norm, tied/untied LM head, final softcap ---
        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        let mut logits = s.alloc_zeros::<f32>(t_n * c.vocab)?;
        self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu).matmul(k, &mut logits, &normed, None, m)?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
        }
        s.synchronize()?;
        Ok(s.clone_dtoh(&logits)?)
    }

    /// Load `rope_freqs.weight` (proportional-rope per-dim factors for global layers). The
    /// tensor is duplicated across global layers; take the first one present.
    fn rope_freqs_global(&self) -> Result<Vec<f32>> {
        for il in 0..self.cfg.n_layers {
            let name = format!("blk.{il}.rope_freqs.weight");
            if self.g.has_tensor(&name) {
                let t = self.g.tensor(&name)?;
                return Ok(self
                    .g
                    .tensor_bytes(t)?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect());
            }
        }
        // no proportional rope → neutral factors
        Ok(vec![1.0; self.cfg.head_dim_global / 2])
    }

    /// Build the per-layer-input embeddings, one `[t_n, n_ple]` device buffer per layer.
    /// ple[t, il, :] = rms_norm(model_proj @ x)[t,il] * (proj_norm/√2) + sqrt(n_ple)/√2 * tok_ple[t,il].
    fn build_ple(&self, tokens: &[u32], x: &CudaSlice<f32>) -> Result<Vec<CudaSlice<f32>>> {
        let c = &self.cfg;
        let (h, np, nl) = (c.hidden, c.n_ple, c.n_layers);
        let t_n = tokens.len();
        let s = &self.s;

        // proj = per_layer_model_proj @ x  → [t_n, np*nl]  (preloaded at load time).
        let mut proj = s.alloc_zeros::<f32>(t_n * np * nl)?;
        self.ple_proj_w_gpu.matmul(&self.k, &mut proj, x, None, t_n as u32)?;
        // RMS-norm over the np dim with eps*hidden, weight = proj_norm/√2 (folded scales; see GEMMA4.md).
        let proj_norm_scaled: Vec<f32> = self.per_layer_proj_norm.iter().map(|w| w / 2f32.sqrt()).collect();
        let pn = s.clone_htod(&proj_norm_scaled)?;
        self.k.rms_norm_inplace(&mut proj, &pn, c.eps * h as f32, (t_n * nl) as u32, np as u32)?;
        let proj_host = s.clone_dtoh(&proj)?;

        // tok_ple = per_layer_token_embd[tokens] (host GGUF dequant), * sqrt(np)/√2
        let tok_ple_w = self.g.tensor("per_layer_token_embd.weight")?;
        let tok_bytes = self.g.tensor_bytes(tok_ple_w)?;
        let row_bytes = tok_ple_w.ty.bytes_for((np * nl) as u64);
        let tok_scale = (np as f32).sqrt() / 2f32.sqrt();

        // Combine and split into per-layer [t_n, np] buffers.
        // proj_host layout: [t_n, nl, np] (row = token, then nl*np). tok row: [nl, np] contiguous.
        let mut per_layer: Vec<Vec<f32>> = (0..nl).map(|_| vec![0f32; t_n * np]).collect();
        for (ti, &tok) in tokens.iter().enumerate() {
            let row = &tok_bytes[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
            let tok_ple = dequant_any_row(tok_ple_w.ty, row, np * nl)?;
            for il in 0..nl {
                for d in 0..np {
                    let projv = proj_host[ti * nl * np + il * np + d];
                    let tokv = tok_ple[il * np + d] * tok_scale;
                    per_layer[il][ti * np + d] = projv + tokv;
                }
            }
        }
        per_layer.iter().map(|v| Ok(s.clone_htod(v)?)).collect()
    }

    /// Allocate an empty KV cache with room for `cap` tokens (own-kv layers only).
    fn alloc_cache(&self, cap: usize) -> Result<KvCache> {
        let c = &self.cfg;
        let mut k = Vec::with_capacity(c.own_kv_layers);
        let mut v = Vec::with_capacity(c.own_kv_layers);
        for il in 0..c.own_kv_layers {
            let per = c.n_kv_heads * c.head_dim(il);
            k.push(self.s.alloc_zeros::<f32>(cap * per)?);
            v.push(self.s.alloc_zeros::<f32>(cap * per)?);
        }
        let k_ptr = k.iter().map(|b| dev_addr(&self.s, b)).collect();
        let v_ptr = v.iter().map(|b| dev_addr(&self.s, b)).collect();
        Ok(KvCache { len: 0, cap, k, v, k_ptr, v_ptr })
    }

    /// Grow a cache to hold at least `needed` tokens, preserving the first `len` tokens.
    fn ensure_cap(&self, cache: &mut KvCache, needed: usize) -> Result<()> {
        if needed <= cache.cap {
            return Ok(());
        }
        let c = &self.cfg;
        let newcap = needed.next_power_of_two().max(256).min(self.max_context.max(needed));
        for il in 0..c.own_kv_layers {
            let per = c.n_kv_heads * c.head_dim(il);
            let mut nk = self.s.alloc_zeros::<f32>(newcap * per)?;
            let mut nv = self.s.alloc_zeros::<f32>(newcap * per)?;
            if cache.len > 0 {
                let n = cache.len * per;
                self.s.memcpy_dtod(&cache.k[il].slice(0..n), &mut nk.slice_mut(0..n))?;
                self.s.memcpy_dtod(&cache.v[il].slice(0..n), &mut nv.slice_mut(0..n))?;
            }
            cache.k_ptr[il] = dev_addr(&self.s, &nk);
            cache.v_ptr[il] = dev_addr(&self.s, &nv);
            cache.k[il] = nk;
            cache.v[il] = nv;
        }
        cache.cap = newcap;
        Ok(())
    }

    /// Incremental forward: run only the `new_tokens` (at absolute positions `pos0..`),
    /// append their K/V to `cache`, and attend over the whole cache. Returns the last
    /// token's logits when `need_logits`. This is the fast decode/prefill path — the
    /// per-step cost is O(context) (attention), not O(context²) like the recompute path.
    fn step(
        &self,
        cache: &mut KvCache,
        pos0: usize,
        new_tokens: &[u32],
        embed_overrides: &[(usize, Arc<Vec<f32>>)],
        need_logits: bool,
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        if new_tokens.is_empty() {
            return Ok(vec![]);
        }
        if pos0 < cache.len {
            cache.len = pos0; // replay: drop tokens from pos0 on
        } else if pos0 > cache.len {
            bail!("kv cache gap: pos0 {pos0} > cached len {} (prefix caching must be off)", cache.len);
        }
        let (h, nql, nkv) = (c.hidden, c.n_q_heads, c.n_kv_heads);
        let t_n = new_tokens.len();
        let total = pos0 + t_n;
        self.ensure_cap(cache, total)?;
        let s = &self.s;
        let k = &self.k;
        let (m, hu) = (t_n as u32, h as u32);
        let hd_max = c.head_dim_global;

        // --- input embedding (GPU gather, * sqrt(hidden)) ---
        for &tok in new_tokens {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
        }
        let prof = std::env::var_os("TLLM_PROFILE").is_some();
        let tp = std::time::Instant::now();
        let ids_dev = s.clone_htod(new_tokens)?;
        let mut x = s.alloc_zeros::<f32>(t_n * h)?;
        self.token_embd_gpu.gather(k, &mut x, &ids_dev, m)?;
        k.scale(&mut x, (h as f32).sqrt(), (t_n * h) as u32)?;
        // Multimodal vision soft-token splice (must run BEFORE `build_ple`; see docs/GEMMA4_VISION.md).
        for (off, emb) in embed_overrides {
            if *off < t_n && emb.len() == h {
                s.memcpy_htod(emb.as_slice(), &mut x.slice_mut(off * h..(off + 1) * h))?;
            }
        }
        let ple_layers = self.build_ple(new_tokens, &x)?;
        if prof {
            s.synchronize().ok();
            eprintln!("[step] embed+ple {:.2}ms", tp.elapsed().as_secs_f64() * 1e3);
        }
        let tl = std::time::Instant::now();

        // RoPE tables for the new tokens' absolute positions.
        let rope_freqs = self.rope_freqs_global()?;
        let (cos_g, sin_g) =
            rope_neox_tables_range(pos0, t_n, c.head_dim_global, c.rope_base_global, Some(&rope_freqs));
        let (cos_s, sin_s) = rope_neox_tables_range(pos0, t_n, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (s.clone_htod(&cos_g)?, s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (s.clone_htod(&cos_s)?, s.clone_htod(&sin_s)?);
        let ones = s.clone_htod(&vec![1f32; hd_max])?;

        // scratch
        let mut normed = s.alloc_zeros::<f32>(t_n * h)?;
        let mut q = s.alloc_zeros::<f32>(t_n * nql * hd_max)?;
        let mut kbuf = s.alloc_zeros::<f32>(t_n * nkv * hd_max)?;
        let mut vbuf = s.alloc_zeros::<f32>(t_n * nkv * hd_max)?;
        let mut attn = s.alloc_zeros::<f32>(t_n * nql * hd_max)?;
        let mut o = s.alloc_zeros::<f32>(t_n * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = s.alloc_zeros::<f32>(t_n * imax)?;
        let mut up = s.alloc_zeros::<f32>(t_n * imax)?;
        let mut down = s.alloc_zeros::<f32>(t_n * h)?;
        let mut pe = s.alloc_zeros::<f32>(t_n * c.n_ple)?;
        let mut pe_proj = s.alloc_zeros::<f32>(t_n * h)?;

        let src_swa = c.own_kv_layers - 2;
        let src_global = c.own_kv_layers - 1;
        let n_kv_tokens = total as u32;

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];
            let per = nkv * hd;

            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            lw.wq.matmul(k, &mut q, &normed, None, m)?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if il < c.own_kv_layers {
                lw.wk.matmul(k, &mut kbuf, &normed, None, m)?;
                lw.wv.matmul(k, &mut vbuf, &normed, None, m)?;
                k.rms_norm_inplace(&mut kbuf, &lw.k_norm, c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &ones, c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                // Append this step's K/V into the cache at [pos0, total).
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
                        1.0,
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
                        1.0,
                        window,
                    )?;
                }
            } else {
                let src = if swa { src_swa } else { src_global };
                if m == 1 {
                    k.attn_decode(
                        &mut attn,
                        &q,
                        &cache.k[src],
                        &cache.v[src],
                        pos0 as u32,
                        nql as u32,
                        nkv as u32,
                        hd as u32,
                        1.0,
                        window,
                    )?;
                } else {
                    k.attn_gqa_window_kv(
                        &mut attn,
                        &q,
                        &cache.k[src],
                        &cache.v[src],
                        m,
                        n_kv_tokens,
                        pos0 as u32,
                        nql as u32,
                        nkv as u32,
                        hd as u32,
                        1.0,
                        window,
                    )?;
                }
            }
            lw.wo.matmul(k, &mut o, &attn, None, m)?;
            if m == 1 {
                k.rms_norm_add(&mut x, &o, &lw.post_attn_norm, c.eps, hu)?;
            } else {
                k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?;
                k.add_assign(&mut x, &o, (t_n * h) as u32)?;
            }

            let iu = c.intermediate[il] as u32;
            let i_n = (t_n * c.intermediate[il]) as u32;
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            if m == 1 {
                k.ffn_gate_up_gguf(
                    &mut gate,
                    &lw.ffn_gate.bytes,
                    lw.ffn_gate.ty,
                    &lw.ffn_up.bytes,
                    lw.ffn_up.ty,
                    &normed,
                    hu,
                    iu,
                    1,
                )?;
            } else {
                lw.ffn_gate.matmul(k, &mut gate, &normed, None, m)?;
                lw.ffn_up.matmul(k, &mut up, &normed, None, m)?;
                k.gelu_tanh_inplace(&mut gate, i_n)?;
                k.mul_assign(&mut gate, &up, i_n)?;
            }
            lw.ffn_down.matmul(k, &mut down, &gate, None, m)?;
            if m == 1 {
                k.rms_norm_add(&mut x, &down, &lw.post_ffw_norm, c.eps, hu)?;
            } else {
                k.rms_norm_inplace(&mut down, &lw.post_ffw_norm, c.eps, m, hu)?;
                k.add_assign(&mut x, &down, (t_n * h) as u32)?;
            }

            if std::env::var_os("TLLM_NO_PLE").is_none() {
                if m == 1 {
                    // Fused PLE: gate(gemv+gelu+mul) -> proj(fast f32 gemv) -> norm+add.
                    k.ple_gate(&mut pe, &lw.ple_inp_gate, &x, &ple_layers[il], hu, c.n_ple as u32)?;
                    k.gemv_f32(&mut pe_proj, &lw.ple_proj, &pe, c.n_ple as u32, hu)?;
                    k.rms_norm_add(&mut x, &pe_proj, &lw.ple_post_norm, c.eps, hu)?;
                } else {
                    k.gemm_f32(&mut pe, &lw.ple_inp_gate, &x, m, hu, c.n_ple as u32)?;
                    k.gelu_tanh_inplace(&mut pe, (t_n * c.n_ple) as u32)?;
                    k.mul_assign(&mut pe, &ple_layers[il], (t_n * c.n_ple) as u32)?;
                    k.gemm_f32(&mut pe_proj, &lw.ple_proj, &pe, m, c.n_ple as u32, hu)?;
                    k.rms_norm_inplace(&mut pe_proj, &lw.ple_post_norm, c.eps, m, hu)?;
                    k.add_assign(&mut x, &pe_proj, (t_n * h) as u32)?;
                }
            }

            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (t_n * h) as u32)?;
            }
        }

        cache.len = total;
        if prof {
            s.synchronize().ok();
            eprintln!("[step] {} layers {:.2}ms", c.n_layers, tl.elapsed().as_secs_f64() * 1e3);
        }
        let th = std::time::Instant::now();
        if !need_logits && !all_logits {
            s.synchronize()?;
            return Ok(vec![]);
        }
        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        let mut logits = s.alloc_zeros::<f32>(t_n * c.vocab)?;
        self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu).matmul(k, &mut logits, &normed, None, m)?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
        }
        s.synchronize()?;
        let all = s.clone_dtoh(&logits)?;
        if prof {
            eprintln!("[step] head(lm) {:.2}ms", th.elapsed().as_secs_f64() * 1e3);
        }
        if all_logits {
            return Ok((0..t_n).map(|i| all[i * c.vocab..(i + 1) * c.vocab].to_vec()).collect());
        }
        let last = t_n - 1;
        Ok(vec![all[last * c.vocab..(last + 1) * c.vocab].to_vec()])
    }

    /// Incremental forward for one sequence, managing its persistent KV cache.
    fn forward_cached(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        embed_overrides: &[(usize, Arc<Vec<f32>>)],
        need_logits: bool,
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let mut cache = match self.caches.remove(&seq) {
            Some(c) => c,
            None => self.alloc_cache((pos0 + new_tokens.len()).max(256))?,
        };
        let r = self.step(&mut cache, pos0, new_tokens, embed_overrides, need_logits, all_logits);
        self.caches.insert(seq, cache);
        r
    }

    /// **Continuous-batching decode**: `B` sequences each decode one token this step. The GEMMs run
    /// at m=B so every weight matrix is read ONCE and amortized across all B users' tokens
    /// (memory-bound single-stream decode is why this is the multi-user throughput lever); the new
    /// `attn_decode_batched` kernel keeps each user's attention over its own KV cache. Returns one
    /// logit vector per input item, in order. All items must be single-token decodes.
    fn forward_batched(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let b = items.len();
        let (h, nql, nkv) = (c.hidden, c.n_q_heads, c.n_kv_heads);
        let hd_max = c.head_dim_global;
        let m = b as u32;
        let hu = h as u32;

        // Take each sequence's cache, ensure capacity for its new token's position.
        let mut caches: Vec<KvCache> = Vec::with_capacity(b);
        let mut positions: Vec<u32> = Vec::with_capacity(b);
        let mut tokens: Vec<u32> = Vec::with_capacity(b);
        for it in items {
            let pos0 = it.start_pos;
            let mut cache = match self.caches.remove(&it.seq) {
                Some(c) => c,
                None => self.alloc_cache((pos0 + 1).max(256))?,
            };
            if pos0 < cache.len {
                cache.len = pos0;
            } else if pos0 > cache.len {
                bail!("kv cache gap: pos0 {pos0} > cached len {} (prefix caching must be off)", cache.len);
            }
            self.ensure_cap(&mut cache, pos0 + 1)?;
            caches.push(cache);
            positions.push(pos0 as u32);
            tokens.push(it.tokens[0]);
        }

        let s = &self.s;
        let k = &self.k;

        // --- embed gather (GPU gather, * sqrt(hidden)) ---
        for &tok in &tokens {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
        }
        let prof = std::env::var_os("TLLM_PROFILE").is_some();
        let tp = std::time::Instant::now();
        let ids_dev = s.clone_htod(&tokens)?;
        let mut x = s.alloc_zeros::<f32>(b * h)?;
        self.token_embd_gpu.gather(k, &mut x, &ids_dev, m)?;
        k.scale(&mut x, (h as f32).sqrt(), (b * h) as u32)?;
        let ple_layers = self.build_ple(&tokens, &x)?;
        if prof {
            s.synchronize().ok();
            eprintln!("[batch] embed+ple {:.2}ms", tp.elapsed().as_secs_f64() * 1e3);
        }
        let tl = std::time::Instant::now();

        // Per-token RoPE tables (each sequence's token is at its own absolute position).
        let rope_freqs = self.rope_freqs_global()?;
        let (cos_g, sin_g) = rope_neox_tables_at(&positions, c.head_dim_global, c.rope_base_global, Some(&rope_freqs));
        let (cos_s, sin_s) = rope_neox_tables_at(&positions, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (s.clone_htod(&cos_g)?, s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (s.clone_htod(&cos_s)?, s.clone_htod(&sin_s)?);
        let ones = s.clone_htod(&vec![1f32; hd_max])?;
        let pos_dev = s.clone_htod(&positions)?;

        // scratch (m=B rows)
        let mut normed = s.alloc_zeros::<f32>(b * h)?;
        let mut q = s.alloc_zeros::<f32>(b * nql * hd_max)?;
        let mut kbuf = s.alloc_zeros::<f32>(b * nkv * hd_max)?;
        let mut vbuf = s.alloc_zeros::<f32>(b * nkv * hd_max)?;
        let mut attn = s.alloc_zeros::<f32>(b * nql * hd_max)?;
        let mut o = s.alloc_zeros::<f32>(b * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = s.alloc_zeros::<f32>(b * imax)?;
        let mut up = s.alloc_zeros::<f32>(b * imax)?;
        let mut down = s.alloc_zeros::<f32>(b * h)?;
        let mut pe = s.alloc_zeros::<f32>(b * c.n_ple)?;
        let mut pe_proj = s.alloc_zeros::<f32>(b * h)?;

        // Per-layer per-sequence cache pointer arrays, uploaded ONCE (base addresses are stable
        // between reallocs, which don't happen in steady-state decode). One CudaSlice<u64> per
        // own-KV layer, reused across the hot loop instead of rebuilt per layer.
        let mut kptr_dev: Vec<CudaSlice<u64>> = Vec::with_capacity(c.own_kv_layers);
        let mut vptr_dev: Vec<CudaSlice<u64>> = Vec::with_capacity(c.own_kv_layers);
        for il in 0..c.own_kv_layers {
            let kps: Vec<u64> = (0..b).map(|bi| caches[bi].k_ptr[il]).collect();
            let vps: Vec<u64> = (0..b).map(|bi| caches[bi].v_ptr[il]).collect();
            kptr_dev.push(s.clone_htod(&kps)?);
            vptr_dev.push(s.clone_htod(&vps)?);
        }

        let src_swa = c.own_kv_layers - 2;
        let src_global = c.own_kv_layers - 1;

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];
            let per = nkv * hd;

            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            lw.wq.matmul(k, &mut q, &normed, None, m)?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (b * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if il < c.own_kv_layers {
                lw.wk.matmul(k, &mut kbuf, &normed, None, m)?;
                lw.wv.matmul(k, &mut vbuf, &normed, None, m)?;
                k.rms_norm_inplace(&mut kbuf, &lw.k_norm, c.eps, (b * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &ones, c.eps, (b * nkv) as u32, hd as u32)?;
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                // Append all B sequences' new K/V rows into their own caches in one launch.
                k.kv_append_batched(&kptr_dev[il], &vptr_dev[il], &kbuf, &vbuf, &pos_dev, m, per as u32)?;
                k.attn_decode_batched(
                    &mut attn,
                    &q,
                    &kptr_dev[il],
                    &vptr_dev[il],
                    &pos_dev,
                    m,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                )?;
            } else {
                let src = if swa { src_swa } else { src_global };
                k.attn_decode_batched(
                    &mut attn,
                    &q,
                    &kptr_dev[src],
                    &vptr_dev[src],
                    &pos_dev,
                    m,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                )?;
            }
            lw.wo.matmul(k, &mut o, &attn, None, m)?;
            k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &o, (b * h) as u32)?;

            let i_n = (b * c.intermediate[il]) as u32;
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            lw.ffn_gate.matmul(k, &mut gate, &normed, None, m)?;
            lw.ffn_up.matmul(k, &mut up, &normed, None, m)?;
            k.gelu_tanh_inplace(&mut gate, i_n)?;
            k.mul_assign(&mut gate, &up, i_n)?;
            lw.ffn_down.matmul(k, &mut down, &gate, None, m)?;
            k.rms_norm_inplace(&mut down, &lw.post_ffw_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &down, (b * h) as u32)?;

            k.gemm_f32(&mut pe, &lw.ple_inp_gate, &x, m, hu, c.n_ple as u32)?;
            k.gelu_tanh_inplace(&mut pe, (b * c.n_ple) as u32)?;
            k.mul_assign(&mut pe, &ple_layers[il], (b * c.n_ple) as u32)?;
            k.gemm_f32(&mut pe_proj, &lw.ple_proj, &pe, m, c.n_ple as u32, hu)?;
            k.rms_norm_inplace(&mut pe_proj, &lw.ple_post_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &pe_proj, (b * h) as u32)?;

            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (b * h) as u32)?;
            }
        }

        if prof {
            s.synchronize().ok();
            eprintln!("[batch] {} layers {:.2}ms", c.n_layers, tl.elapsed().as_secs_f64() * 1e3);
        }
        let th = std::time::Instant::now();
        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        let mut logits = s.alloc_zeros::<f32>(b * c.vocab)?;
        self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu).matmul(k, &mut logits, &normed, None, m)?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (b * c.vocab) as u32)?;
        }
        s.synchronize()?;
        if prof {
            eprintln!("[batch] head {:.2}ms", th.elapsed().as_secs_f64() * 1e3);
        }
        let all = s.clone_dtoh(&logits)?;

        // Reinsert caches (now one token longer) and split out per-sequence logits.
        for (it, mut cache) in items.iter().zip(caches) {
            cache.len = it.start_pos + 1;
            self.caches.insert(it.seq, cache);
        }
        Ok((0..b).map(|bi| all[bi * c.vocab..(bi + 1) * c.vocab].to_vec()).collect())
    }

    fn step_paged(&mut self, it: &tllm_core::engine::ForwardItem, all_logits: bool) -> Result<Vec<Vec<f32>>> {
        let new_tokens = &it.tokens;
        if new_tokens.is_empty() {
            return Ok(vec![]);
        }
        let pos0 = it.start_pos;
        let t_n = new_tokens.len();
        let btable = self.ensure_block_table(it.seq, pos0 + t_n, &it.block_table);
        let rope_freqs = self.rope_freqs_global()?;

        let c = &self.cfg;
        let (h, nql, nkv) = (c.hidden, c.n_q_heads, c.n_kv_heads);
        let (m, hu) = (t_n as u32, h as u32);
        let hd_max = c.head_dim_global;

        for &tok in new_tokens {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
        }
        let ids_dev = self.s.clone_htod(new_tokens)?;
        let mut x = self.s.alloc_zeros::<f32>(t_n * h)?;
        self.token_embd_gpu.gather(&self.k, &mut x, &ids_dev, m)?;
        self.k.scale(&mut x, (h as f32).sqrt(), (t_n * h) as u32)?;
        for (off, emb) in &it.embed_overrides {
            if *off < t_n && emb.len() == h {
                self.s.memcpy_htod(emb.as_slice(), &mut x.slice_mut(off * h..(off + 1) * h))?;
            }
        }
        let ple_layers = self.build_ple(new_tokens, &x)?;

        let (cos_g, sin_g) =
            rope_neox_tables_range(pos0, t_n, c.head_dim_global, c.rope_base_global, Some(&rope_freqs));
        let (cos_s, sin_s) = rope_neox_tables_range(pos0, t_n, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (self.s.clone_htod(&cos_g)?, self.s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (self.s.clone_htod(&cos_s)?, self.s.clone_htod(&sin_s)?);
        let ones = self.s.clone_htod(&vec![1f32; hd_max])?;

        let slots = self.paged_kv.as_ref().unwrap().build_slots(&btable, pos0, t_n)?;
        let slots_dev = self.s.clone_htod(&slots)?;
        let btable_dev = self.s.clone_htod(&btable)?;

        let mut normed = self.s.alloc_zeros::<f32>(t_n * h)?;
        let mut q = self.s.alloc_zeros::<f32>(t_n * nql * hd_max)?;
        let mut kbuf = self.s.alloc_zeros::<f32>(t_n * nkv * hd_max)?;
        let mut vbuf = self.s.alloc_zeros::<f32>(t_n * nkv * hd_max)?;
        let mut attn = self.s.alloc_zeros::<f32>(t_n * nql * hd_max)?;
        let mut o = self.s.alloc_zeros::<f32>(t_n * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = self.s.alloc_zeros::<f32>(t_n * imax)?;
        let mut up = self.s.alloc_zeros::<f32>(t_n * imax)?;
        let mut down = self.s.alloc_zeros::<f32>(t_n * h)?;
        let mut pe = self.s.alloc_zeros::<f32>(t_n * c.n_ple)?;
        let mut pe_proj = self.s.alloc_zeros::<f32>(t_n * h)?;

        let src_swa = c.own_kv_layers - 2;
        let src_global = c.own_kv_layers - 1;
        let kv_pool = self.paged_kv.as_mut().unwrap();
        let k = &self.k;

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];

            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            lw.wq.matmul(k, &mut q, &normed, None, m)?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (t_n * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if il < c.own_kv_layers {
                lw.wk.matmul(k, &mut kbuf, &normed, None, m)?;
                lw.wv.matmul(k, &mut vbuf, &normed, None, m)?;
                k.rms_norm_inplace(&mut kbuf, &lw.k_norm, c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &ones, c.eps, (t_n * nkv) as u32, hd as u32)?;
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                kv_pool.write_layer(k, il, &kbuf, &vbuf, &slots_dev, m)?;
                k.paged_attn_prefill(
                    &mut attn,
                    &q,
                    &kv_pool.k_pools[il],
                    &kv_pool.v_pools[il],
                    &btable_dev,
                    pos0 as u32,
                    m,
                    kv_pool.block_size as u32,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
            } else {
                let src = if swa { src_swa } else { src_global };
                k.paged_attn_prefill(
                    &mut attn,
                    &q,
                    &kv_pool.k_pools[src],
                    &kv_pool.v_pools[src],
                    &btable_dev,
                    pos0 as u32,
                    m,
                    kv_pool.block_size as u32,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
            }
            lw.wo.matmul(k, &mut o, &attn, None, m)?;
            if m == 1 {
                k.rms_norm_add(&mut x, &o, &lw.post_attn_norm, c.eps, hu)?;
            } else {
                k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?;
                k.add_assign(&mut x, &o, (t_n * h) as u32)?;
            }

            let iu = c.intermediate[il] as u32;
            let i_n = (t_n * c.intermediate[il]) as u32;
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            if m == 1 {
                k.ffn_gate_up_gguf(
                    &mut gate,
                    &lw.ffn_gate.bytes,
                    lw.ffn_gate.ty,
                    &lw.ffn_up.bytes,
                    lw.ffn_up.ty,
                    &normed,
                    hu,
                    iu,
                    1,
                )?;
            } else {
                lw.ffn_gate.matmul(k, &mut gate, &normed, None, m)?;
                lw.ffn_up.matmul(k, &mut up, &normed, None, m)?;
                k.gelu_tanh_inplace(&mut gate, i_n)?;
                k.mul_assign(&mut gate, &up, i_n)?;
            }
            lw.ffn_down.matmul(k, &mut down, &gate, None, m)?;
            if m == 1 {
                k.rms_norm_add(&mut x, &down, &lw.post_ffw_norm, c.eps, hu)?;
            } else {
                k.rms_norm_inplace(&mut down, &lw.post_ffw_norm, c.eps, m, hu)?;
                k.add_assign(&mut x, &down, (t_n * h) as u32)?;
            }

            if std::env::var_os("TLLM_NO_PLE").is_none() {
                if m == 1 {
                    k.ple_gate(&mut pe, &lw.ple_inp_gate, &x, &ple_layers[il], hu, c.n_ple as u32)?;
                    k.gemv_f32(&mut pe_proj, &lw.ple_proj, &pe, c.n_ple as u32, hu)?;
                    k.rms_norm_add(&mut x, &pe_proj, &lw.ple_post_norm, c.eps, hu)?;
                } else {
                    k.gemm_f32(&mut pe, &lw.ple_inp_gate, &x, m, hu, c.n_ple as u32)?;
                    k.gelu_tanh_inplace(&mut pe, (t_n * c.n_ple) as u32)?;
                    k.mul_assign(&mut pe, &ple_layers[il], (t_n * c.n_ple) as u32)?;
                    k.gemm_f32(&mut pe_proj, &lw.ple_proj, &pe, m, c.n_ple as u32, hu)?;
                    k.rms_norm_inplace(&mut pe_proj, &lw.ple_post_norm, c.eps, m, hu)?;
                    k.add_assign(&mut x, &pe_proj, (t_n * h) as u32)?;
                }
            }
            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (t_n * h) as u32)?;
            }
        }

        if !it.need_logits && !all_logits {
            self.s.synchronize()?;
            return Ok(vec![]);
        }
        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        let mut logits = self.s.alloc_zeros::<f32>(t_n * c.vocab)?;
        self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu).matmul(k, &mut logits, &normed, None, m)?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (t_n * c.vocab) as u32)?;
        }
        self.s.synchronize()?;
        let all = self.s.clone_dtoh(&logits)?;
        if all_logits {
            return Ok((0..t_n).map(|i| all[i * c.vocab..(i + 1) * c.vocab].to_vec()).collect());
        }
        let last = t_n - 1;
        Ok(vec![all[last * c.vocab..(last + 1) * c.vocab].to_vec()])
    }

    fn forward_batched_paged(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let b = items.len();
        let mut btables = Vec::with_capacity(b);
        let mut positions = Vec::with_capacity(b);
        let mut seq_lens = Vec::with_capacity(b);
        let mut tokens = Vec::with_capacity(b);
        for it in items {
            let bt = self.ensure_block_table(it.seq, it.start_pos + 1, &it.block_table);
            btables.push(bt);
            positions.push(it.start_pos as u32);
            seq_lens.push((it.start_pos + 1) as u32);
            tokens.push(it.tokens[0]);
        }
        let max_blks = btables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        let mut flat_bt = vec![0u32; b * max_blks];
        let mut all_slots = Vec::with_capacity(b);
        {
            let pool = self.paged_kv.as_ref().unwrap();
            for bi in 0..b {
                flat_bt[bi * max_blks..bi * max_blks + btables[bi].len()].copy_from_slice(&btables[bi]);
                all_slots.push(pool.build_slots(&btables[bi], items[bi].start_pos, 1)?[0]);
            }
        }
        let rope_freqs = self.rope_freqs_global()?;

        let c = &self.cfg;
        let (h, nql, nkv) = (c.hidden, c.n_q_heads, c.n_kv_heads);
        let hd_max = c.head_dim_global;
        let m = b as u32;
        let hu = h as u32;

        for &tok in &tokens {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
        }
        let ids_dev = self.s.clone_htod(&tokens)?;
        let mut x = self.s.alloc_zeros::<f32>(b * h)?;
        self.token_embd_gpu.gather(&self.k, &mut x, &ids_dev, m)?;
        self.k.scale(&mut x, (h as f32).sqrt(), (b * h) as u32)?;
        let ple_layers = self.build_ple(&tokens, &x)?;

        let (cos_g, sin_g) = rope_neox_tables_at(&positions, c.head_dim_global, c.rope_base_global, Some(&rope_freqs));
        let (cos_s, sin_s) = rope_neox_tables_at(&positions, c.head_dim_swa, c.rope_base_swa, None);
        let (cos_g, sin_g) = (self.s.clone_htod(&cos_g)?, self.s.clone_htod(&sin_g)?);
        let (cos_s, sin_s) = (self.s.clone_htod(&cos_s)?, self.s.clone_htod(&sin_s)?);
        let ones = self.s.clone_htod(&vec![1f32; hd_max])?;
        let slots_dev = self.s.clone_htod(&all_slots)?;
        let bt_dev = self.s.clone_htod(&flat_bt)?;
        let sl_dev = self.s.clone_htod(&seq_lens)?;

        let mut normed = self.s.alloc_zeros::<f32>(b * h)?;
        let mut q = self.s.alloc_zeros::<f32>(b * nql * hd_max)?;
        let mut kbuf = self.s.alloc_zeros::<f32>(b * nkv * hd_max)?;
        let mut vbuf = self.s.alloc_zeros::<f32>(b * nkv * hd_max)?;
        let mut attn = self.s.alloc_zeros::<f32>(b * nql * hd_max)?;
        let mut o = self.s.alloc_zeros::<f32>(b * h)?;
        let imax = *c.intermediate.iter().max().unwrap();
        let mut gate = self.s.alloc_zeros::<f32>(b * imax)?;
        let mut up = self.s.alloc_zeros::<f32>(b * imax)?;
        let mut down = self.s.alloc_zeros::<f32>(b * h)?;
        let mut pe = self.s.alloc_zeros::<f32>(b * c.n_ple)?;
        let mut pe_proj = self.s.alloc_zeros::<f32>(b * h)?;

        let src_swa = c.own_kv_layers - 2;
        let src_global = c.own_kv_layers - 1;
        let kv_pool = self.paged_kv.as_mut().unwrap();
        let k = &self.k;

        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let window = if swa { c.sliding_window } else { 0 };
            let lw = &self.layers[il];

            k.rms_norm(&mut normed, &x, &lw.attn_norm, c.eps, m, hu)?;
            lw.wq.matmul(k, &mut q, &normed, None, m)?;
            k.rms_norm_inplace(&mut q, &lw.q_norm, c.eps, (b * nql) as u32, hd as u32)?;
            k.rope_neox(&mut q, cos, sin, m, nql as u32, hd as u32)?;

            if il < c.own_kv_layers {
                lw.wk.matmul(k, &mut kbuf, &normed, None, m)?;
                lw.wv.matmul(k, &mut vbuf, &normed, None, m)?;
                k.rms_norm_inplace(&mut kbuf, &lw.k_norm, c.eps, (b * nkv) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut vbuf, &ones, c.eps, (b * nkv) as u32, hd as u32)?;
                k.rope_neox(&mut kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                kv_pool.write_layer(k, il, &kbuf, &vbuf, &slots_dev, m)?;
                k.paged_attn_decode(
                    &mut attn,
                    &q,
                    &kv_pool.k_pools[il],
                    &kv_pool.v_pools[il],
                    &bt_dev,
                    &sl_dev,
                    m,
                    max_blks as u32,
                    kv_pool.block_size as u32,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
            } else {
                let src = if swa { src_swa } else { src_global };
                k.paged_attn_decode(
                    &mut attn,
                    &q,
                    &kv_pool.k_pools[src],
                    &kv_pool.v_pools[src],
                    &bt_dev,
                    &sl_dev,
                    m,
                    max_blks as u32,
                    kv_pool.block_size as u32,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
            }
            lw.wo.matmul(k, &mut o, &attn, None, m)?;
            k.rms_norm_inplace(&mut o, &lw.post_attn_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &o, (b * h) as u32)?;

            let i_n = (b * c.intermediate[il]) as u32;
            k.rms_norm(&mut normed, &x, &lw.ffn_norm, c.eps, m, hu)?;
            lw.ffn_gate.matmul(k, &mut gate, &normed, None, m)?;
            lw.ffn_up.matmul(k, &mut up, &normed, None, m)?;
            k.gelu_tanh_inplace(&mut gate, i_n)?;
            k.mul_assign(&mut gate, &up, i_n)?;
            lw.ffn_down.matmul(k, &mut down, &gate, None, m)?;
            k.rms_norm_inplace(&mut down, &lw.post_ffw_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &down, (b * h) as u32)?;

            k.gemm_f32(&mut pe, &lw.ple_inp_gate, &x, m, hu, c.n_ple as u32)?;
            k.gelu_tanh_inplace(&mut pe, (b * c.n_ple) as u32)?;
            k.mul_assign(&mut pe, &ple_layers[il], (b * c.n_ple) as u32)?;
            k.gemm_f32(&mut pe_proj, &lw.ple_proj, &pe, m, c.n_ple as u32, hu)?;
            k.rms_norm_inplace(&mut pe_proj, &lw.ple_post_norm, c.eps, m, hu)?;
            k.add_assign(&mut x, &pe_proj, (b * h) as u32)?;

            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut x, lw.out_scale, (b * h) as u32)?;
            }
        }

        k.rms_norm(&mut normed, &x, &self.output_norm, c.eps, m, hu)?;
        let mut logits = self.s.alloc_zeros::<f32>(b * c.vocab)?;
        self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu).matmul(k, &mut logits, &normed, None, m)?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut logits, c.final_softcap, (b * c.vocab) as u32)?;
        }
        self.s.synchronize()?;
        let all = self.s.clone_dtoh(&logits)?;
        Ok((0..b).map(|bi| all[bi * c.vocab..(bi + 1) * c.vocab].to_vec()).collect())
    }
}

/// Persistent state for CUDA-graph decode: all buffers are allocated once, the per-step values
/// (token embedding, PLE, RoPE tables, KV length/position) are written into them each step, and
/// the captured graph — the whole 35-layer loop + LM head — is replayed with one launch instead
/// of ~800 kernel launches. See the module docs; this is the Gemma-specific fast decode path.
// Some scratch buffers (`up`, `kv_cap`) are retained for layout symmetry / future use.
#[allow(dead_code)]
struct GemmaGraphDecode {
    stream: Arc<CudaStream>,
    gk: Kernels,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kbuf: CudaSlice<f32>,
    vbuf: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    o: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    down: CudaSlice<f32>,
    pe: CudaSlice<f32>,
    pe_proj: CudaSlice<f32>,
    proj_tmp: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    cos_g: CudaSlice<f32>,
    sin_g: CudaSlice<f32>,
    cos_s: CudaSlice<f32>,
    sin_s: CudaSlice<f32>,
    ones: CudaSlice<f32>,
    ple_layers: Vec<CudaSlice<f32>>,
    pn: CudaSlice<f32>, // per_layer_proj_norm / √2 (precomputed)
    meta: CudaSlice<u32>,
    kcache: Vec<CudaSlice<f32>>,
    vcache: Vec<CudaSlice<f32>>,
    kv_cap: usize,
    graph: Option<CudaGraph>,
}

impl GemmaBackend {
    /// Benchmark/validate the CUDA-graph decode path: prefill `prompt`, then greedily decode
    /// `n_decode` tokens via graph replay. Returns (generated tokens, decode tok/s).
    pub fn graph_decode_bench(&mut self, prompt: &[u32], n_decode: usize) -> Result<(Vec<u32>, f64)> {
        let c = &self.cfg;
        let (h, nql, nkv, np, nl) = (c.hidden, c.n_q_heads, c.n_kv_heads, c.n_ple, c.n_layers);
        let hd_max = c.head_dim_global;
        let imax = *c.intermediate.iter().max().unwrap();
        let kv_cap = (prompt.len() + n_decode + 8).next_power_of_two();

        // Prefill the prompt on the normal path into a cache sized for the whole run.
        let mut cache = self.alloc_cache(kv_cap)?;
        let pre = self.step(&mut cache, 0, prompt, &[], true, false)?.pop().context("prefill logits")?;
        let mut next = argmax_u32(&pre);
        self.s.synchronize()?;

        // Dedicated capturable stream + kernels bound to it.
        let stream = self.ctx.new_stream()?;
        let mut gk = Kernels::load(&self.ctx)?;
        gk.set_stream(stream.clone());
        let z = |n: usize| stream.alloc_zeros::<f32>(n);
        let pn_host: Vec<f32> = self.per_layer_proj_norm.iter().map(|w| w / 2f32.sqrt()).collect();
        let mut gd = GemmaGraphDecode {
            x: z(h)?,
            normed: z(h)?,
            q: z(nql * hd_max)?,
            kbuf: z(nkv * hd_max)?,
            vbuf: z(nkv * hd_max)?,
            attn: z(nql * hd_max)?,
            o: z(h)?,
            gate: z(imax)?,
            up: z(imax)?,
            down: z(h)?,
            pe: z(np)?,
            pe_proj: z(h)?,
            proj_tmp: z(np * nl)?,
            logits: z(c.vocab)?,
            cos_g: z(hd_max)?,
            sin_g: z(hd_max)?,
            cos_s: z(c.head_dim_swa)?,
            sin_s: z(c.head_dim_swa)?,
            ones: stream.clone_htod(&vec![1f32; hd_max])?,
            ple_layers: (0..nl).map(|_| z(np)).collect::<Result<_, _>>()?,
            pn: stream.clone_htod(&pn_host)?,
            meta: stream.clone_htod(&[0u32, 0u32])?,
            kcache: cache.k,
            vcache: cache.v,
            kv_cap,
            graph: None,
            gk,
            stream: stream.clone(),
        };

        // Capture the decode graph once (records ops + buffer pointers; data filled per step).
        unsafe { self.ctx.disable_event_tracking() };
        stream.synchronize()?;
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        self.record_decode_layers(&mut gd)?;
        gd.graph = Some(stream.end_capture(sys::CUgraphInstantiate_flags(0))?.context("capture produced no graph")?);

        // Greedy decode loop: fill per-step inputs, replay, read argmax.
        let mut generated = Vec::with_capacity(n_decode);
        let prof = std::env::var_os("TLLM_PROFILE").is_some();
        let (mut t_fill, mut t_launch) = (0.0f64, 0.0f64);
        let t0 = std::time::Instant::now();
        for s in 0..n_decode {
            let pos = prompt.len() + s;
            generated.push(next);
            let a = std::time::Instant::now();
            self.gd_fill_inputs(&mut gd, next, pos)?;
            if prof {
                gd.stream.synchronize()?;
                t_fill += a.elapsed().as_secs_f64();
            }
            let b = std::time::Instant::now();
            gd.graph.as_ref().unwrap().launch()?;
            gd.stream.synchronize()?;
            if prof {
                t_launch += b.elapsed().as_secs_f64();
            }
            let logits = gd.stream.clone_dtoh(&gd.logits)?;
            next = argmax_u32(&logits);
        }
        let dt = t0.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "[graph] fill {:.2}ms/step  launch+sync {:.2}ms/step",
                t_fill / n_decode as f64 * 1e3,
                t_launch / n_decode as f64 * 1e3
            );
        }
        Ok((generated, n_decode as f64 / dt))
    }

    /// Fill the graph's per-step input buffers for decoding `token` at absolute `pos`.
    fn gd_fill_inputs(&self, gd: &mut GemmaGraphDecode, token: u32, pos: usize) -> Result<()> {
        let c = &self.cfg;
        let (h, np, nl) = (c.hidden, c.n_ple, c.n_layers);
        // input embedding (host gather * √hidden) -> gd.x
        let embd = self.g.tensor("token_embd.weight")?;
        let embd_bytes = self.g.tensor_bytes(embd)?;
        let row_bytes = embd.ty.bytes_for(h as u64);
        let scale = (h as f32).sqrt();
        let mut xh =
            dequant_any_row(embd.ty, &embd_bytes[token as usize * row_bytes..(token as usize + 1) * row_bytes], h)?;
        for v in xh.iter_mut() {
            *v *= scale;
        }
        gd.stream.memcpy_htod(&xh, &mut gd.x)?;

        // RoPE tables for this position -> gd.cos_*/sin_*
        let rope_freqs = self.rope_freqs_global()?;
        let (cg, sg) = rope_neox_tables_range(pos, 1, c.head_dim_global, c.rope_base_global, Some(&rope_freqs));
        let (cs, ss) = rope_neox_tables_range(pos, 1, c.head_dim_swa, c.rope_base_swa, None);
        gd.stream.memcpy_htod(&cg, &mut gd.cos_g)?;
        gd.stream.memcpy_htod(&sg, &mut gd.sin_g)?;
        gd.stream.memcpy_htod(&cs, &mut gd.cos_s)?;
        gd.stream.memcpy_htod(&ss, &mut gd.sin_s)?;

        // KV length/position -> gd.meta
        gd.stream.memcpy_htod(&[(pos + 1) as u32, pos as u32], &mut gd.meta)?;

        // PLE per-layer embeddings -> gd.ple_layers (GPU proj from gd.x, outside the graph).
        self.gk_build_ple(gd, token)?;
        let _ = (np, nl);
        Ok(())
    }

    /// Compute the per-layer PLE embeddings for `token` into gd.ple_layers (uses the capture
    /// stream's kernels but runs OUTSIDE the captured graph, before replay).
    fn gk_build_ple(&self, gd: &mut GemmaGraphDecode, token: u32) -> Result<()> {
        let c = &self.cfg;
        let (h, np, nl) = (c.hidden, c.n_ple, c.n_layers);
        // proj = per_layer_model_proj @ x -> [np*nl], then rms-norm over np with eps*h.
        self.ple_proj_w_gpu.matmul(&gd.gk, &mut gd.proj_tmp, &gd.x, None, 1)?;
        gd.gk.rms_norm_inplace(&mut gd.proj_tmp, &gd.pn, c.eps * h as f32, nl as u32, np as u32)?;
        let proj_host = gd.stream.clone_dtoh(&gd.proj_tmp)?;
        // tok_ple = per_layer_token_embd[token], * √np/√2; combine + upload per layer.
        let tok_w = self.g.tensor("per_layer_token_embd.weight")?;
        let tok_bytes = self.g.tensor_bytes(tok_w)?;
        let row_bytes = tok_w.ty.bytes_for((np * nl) as u64);
        let tok_scale = (np as f32).sqrt() / 2f32.sqrt();
        let tok_ple = dequant_any_row(
            tok_w.ty,
            &tok_bytes[token as usize * row_bytes..(token as usize + 1) * row_bytes],
            np * nl,
        )?;
        let mut buf = vec![0f32; np];
        for il in 0..nl {
            for d in 0..np {
                buf[d] = proj_host[il * np + d] + tok_ple[il * np + d] * tok_scale;
            }
            gd.stream.memcpy_htod(&buf, &mut gd.ple_layers[il])?;
        }
        Ok(())
    }

    /// Enqueue the full decode forward (35 layers + LM head) on the capture stream — this runs
    /// inside begin/end_capture to build the replayable graph. Device-meta attention/append so
    /// the same graph is valid as the sequence grows.
    fn record_decode_layers(&self, gd: &mut GemmaGraphDecode) -> Result<()> {
        let c = &self.cfg;
        let (h, nql, nkv) = (c.hidden, c.n_q_heads, c.n_kv_heads);
        let (hu, m) = (h as u32, 1u32);
        let k = &gd.gk;
        let src_swa = c.own_kv_layers - 2;
        let src_global = c.own_kv_layers - 1;
        for il in 0..c.n_layers {
            let hd = c.head_dim(il);
            let swa = c.is_swa[il];
            let window = if swa { c.sliding_window } else { 0 };
            let (cos, sin) = if swa { (&gd.cos_s, &gd.sin_s) } else { (&gd.cos_g, &gd.sin_g) };
            let lw = &self.layers[il];
            let per = (nkv * hd) as u32;

            k.rms_norm(&mut gd.normed, &gd.x, &lw.attn_norm, c.eps, m, hu)?;
            lw.wq.matmul(k, &mut gd.q, &gd.normed, None, m)?;
            k.rms_norm_inplace(&mut gd.q, &lw.q_norm, c.eps, nql as u32, hd as u32)?;
            k.rope_neox(&mut gd.q, cos, sin, m, nql as u32, hd as u32)?;
            if il < c.own_kv_layers {
                lw.wk.matmul(k, &mut gd.kbuf, &gd.normed, None, m)?;
                lw.wv.matmul(k, &mut gd.vbuf, &gd.normed, None, m)?;
                k.rms_norm_inplace(&mut gd.kbuf, &lw.k_norm, c.eps, nkv as u32, hd as u32)?;
                k.rms_norm_inplace(&mut gd.vbuf, &gd.ones, c.eps, nkv as u32, hd as u32)?;
                k.rope_neox(&mut gd.kbuf, cos, sin, m, nkv as u32, hd as u32)?;
                k.kv_append_dyn(&mut gd.kcache[il], &gd.kbuf, &gd.meta, per)?;
                k.kv_append_dyn(&mut gd.vcache[il], &gd.vbuf, &gd.meta, per)?;
                k.attn_decode_dyn(
                    &mut gd.attn,
                    &gd.q,
                    &gd.kcache[il],
                    &gd.vcache[il],
                    &gd.meta,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                )?;
            } else {
                let src = if swa { src_swa } else { src_global };
                k.attn_decode_dyn(
                    &mut gd.attn,
                    &gd.q,
                    &gd.kcache[src],
                    &gd.vcache[src],
                    &gd.meta,
                    nql as u32,
                    nkv as u32,
                    hd as u32,
                    1.0,
                    window,
                )?;
            }
            lw.wo.matmul(k, &mut gd.o, &gd.attn, None, m)?;
            k.rms_norm_add(&mut gd.x, &gd.o, &lw.post_attn_norm, c.eps, hu)?;

            let iu = c.intermediate[il] as u32;
            k.rms_norm(&mut gd.normed, &gd.x, &lw.ffn_norm, c.eps, m, hu)?;
            k.ffn_gate_up_gguf(
                &mut gd.gate,
                &lw.ffn_gate.bytes,
                lw.ffn_gate.ty,
                &lw.ffn_up.bytes,
                lw.ffn_up.ty,
                &gd.normed,
                hu,
                iu,
                1,
            )?;
            lw.ffn_down.matmul(k, &mut gd.down, &gd.gate, None, m)?;
            k.rms_norm_add(&mut gd.x, &gd.down, &lw.post_ffw_norm, c.eps, hu)?;

            // Fused PLE (graph is m=1).
            k.ple_gate(&mut gd.pe, &lw.ple_inp_gate, &gd.x, &gd.ple_layers[il], hu, c.n_ple as u32)?;
            k.gemv_f32(&mut gd.pe_proj, &lw.ple_proj, &gd.pe, c.n_ple as u32, hu)?;
            k.rms_norm_add(&mut gd.x, &gd.pe_proj, &lw.ple_post_norm, c.eps, hu)?;

            if (lw.out_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut gd.x, lw.out_scale, hu)?;
            }
        }
        k.rms_norm(&mut gd.normed, &gd.x, &self.output_norm, c.eps, m, hu)?;
        self.output_gpu.as_ref().unwrap_or(&self.token_embd_gpu).matmul(k, &mut gd.logits, &gd.normed, None, m)?;
        if c.final_softcap > 0.0 {
            k.softcap(&mut gd.logits, c.final_softcap, c.vocab as u32)?;
        }
        Ok(())
    }
}

fn argmax_u32(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as u32).unwrap()
}

impl tllm_core::engine::Backend for GemmaBackend {
    fn info(&self) -> tllm_core::engine::BackendInfo {
        if let Some(pool) = &self.paged_kv {
            return tllm_core::engine::BackendInfo {
                num_kv_blocks: pool.num_blocks,
                block_size: pool.block_size,
                vocab: self.cfg.vocab,
                max_context: self.max_context,
            };
        }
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
        let all_single_decode = items.len() > 1
            && items
                .iter()
                .all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits && it.embed_overrides.is_empty());
        if self.paged_kv.is_some() {
            if all_single_decode {
                return self.forward_batched_paged(items);
            }
            let mut out = Vec::new();
            for it in items {
                let mut rows = self.step_paged(it, false)?;
                out.append(&mut rows);
            }
            return Ok(out);
        }
        if all_single_decode {
            return self.forward_batched(items);
        }
        let mut out = Vec::new();
        for it in items {
            let mut rows =
                self.forward_cached(it.seq, it.start_pos, &it.tokens, &it.embed_overrides, it.need_logits, false)?;
            out.append(&mut rows);
        }
        Ok(out)
    }

    fn verify_draft(
        &mut self,
        seq: tllm_core::kv::SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if self.paged_kv.is_some() {
            let it = tllm_core::engine::ForwardItem {
                seq,
                tokens: tokens.to_vec(),
                start_pos,
                block_table: block_table.to_vec(),
                need_logits: true,
                embed_overrides: vec![],
            };
            return self.step_paged(&it, true);
        }
        self.forward_cached(seq, start_pos, tokens, &[], true, true)
    }

    fn truncate_seq(&mut self, seq: tllm_core::kv::SeqId, new_computed_len: usize) {
        if let Some(c) = self.caches.get_mut(&seq) {
            c.len = c.len.min(new_computed_len);
        }
    }

    fn encode_image(&mut self, width: usize, height: usize, rgb: &[u8]) -> Result<Option<(usize, Vec<f32>)>> {
        let Some(vt) = &self.vision else {
            return Ok(None);
        };
        let img = crate::gemma_vision::Image { width, height, rgb: rgb.to_vec() };
        let embeds = vt.forward(&img)?;
        Ok(Some((embeds.n_soft, embeds.data)))
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Gemma is a chat model; use /v1/chat/completions, not /v1/embeddings")
    }

    fn release(&mut self, seq: tllm_core::kv::SeqId) {
        self.caches.remove(&seq);
        self.fallback_tables.remove(&seq);
    }
}
