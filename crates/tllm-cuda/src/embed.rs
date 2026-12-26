//! Mistral Multimodal Embed 1B — text tower forward pass on the GPU.
//!
//! The first real model TueriLLM serves. It is deliberately the simplest: a dense,
//! prefill-only encoder (no KV cache, no sampling, no MoE), so it exercises the whole
//! kernel stack end to end — embedding lookup, RMSNorm, BF16 GEMM, interleaved RoPE,
//! causal attention, SwiGLU, EOS pooling, projection, L2-norm — on real weights.
//!
//! Architecture (pinned to the model's own `modeling_mistral_contrastive.py`):
//! 14 layers, hidden 1792, 14 heads × 128, FFN 4864, RoPE θ=1e6, RMSNorm eps 1e-5,
//! causal attention, EOS-token pooling, 1792→1024 projection, fp32 L2-norm. Weights are
//! BF16 safetensors (`text_model.*`). The embedding table stays on the host (mmap) and we
//! gather only the sequence's rows, so the 470 MB table never touches VRAM.

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{CudaContext, CudaSlice};
use half::bf16;
use tllm_core::safetensors::{Dtype, SafeTensors, TensorView};

use crate::ptx::{rope_tables, Kernels};

/// Text-tower hyperparameters (from the model's config.json; dims re-checked against the
/// safetensors shapes at load).
#[derive(Debug, Clone, Copy)]
pub struct EmbedConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub proj_dim: usize,
    pub vocab: usize,
    pub rope_theta: f64,
    pub eps: f32,
    pub eos_id: u32,
}

impl Default for EmbedConfig {
    fn default() -> Self {
        // Mistral-Multimodal-Embed-1B text tower.
        EmbedConfig {
            hidden: 1792,
            n_layers: 14,
            n_heads: 14,
            head_dim: 128,
            intermediate: 4864,
            proj_dim: 1024,
            vocab: 131072,
            rope_theta: 1_000_000.0,
            eps: 1e-5,
            eos_id: 2,
        }
    }
}

struct LayerWeights {
    input_ln: CudaSlice<f32>,
    wq: CudaSlice<u8>,
    wk: CudaSlice<u8>,
    wv: CudaSlice<u8>,
    wo: CudaSlice<u8>,
    post_ln: CudaSlice<f32>,
    gate: CudaSlice<u8>,
    up: CudaSlice<u8>,
    down: CudaSlice<u8>,
}

/// Loaded embed model, bound to one GPU.
pub struct EmbedBackend {
    cfg: EmbedConfig,
    kernels: Kernels,
    stream: Arc<cudarc::driver::CudaStream>,
    st: SafeTensors, // kept mapped for the host-side embedding gather
    layers: Vec<LayerWeights>,
    final_norm: CudaSlice<f32>,
    projection: CudaSlice<u8>, // [proj_dim, hidden] BF16
}

fn bf16_bytes_to_f32(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<2>().0.iter().map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

impl EmbedBackend {
    /// Load the text tower from a `model.safetensors` onto GPU `ordinal`.
    pub fn load(path: impl AsRef<std::path::Path>, ordinal: usize, cfg: EmbedConfig) -> Result<EmbedBackend> {
        let ctx = CudaContext::new(ordinal).context("create CUDA context")?;
        let kernels = Kernels::load(&ctx)?;
        let stream = ctx.default_stream();
        let st = SafeTensors::open(path)?;

        // Require BF16 and the exact 2-D shape we expect, then upload the raw bytes.
        let up_bf16 = |name: &str, rows: usize, cols: usize| -> Result<CudaSlice<u8>> {
            let t: TensorView = st.tensor(name)?;
            if t.dtype != Dtype::BF16 {
                bail!("{name}: expected BF16, got {:?}", t.dtype);
            }
            if t.shape != [rows, cols] {
                bail!("{name}: expected shape [{rows},{cols}], got {:?}", t.shape);
            }
            Ok(stream.clone_htod(t.data)?)
        };
        // Norm weights are small; convert to f32 (the rms_norm kernel takes f32 weights).
        let up_norm = |name: &str, n: usize| -> Result<CudaSlice<f32>> {
            let t = st.tensor(name)?;
            if t.shape != [n] {
                bail!("{name}: expected shape [{n}], got {:?}", t.shape);
            }
            Ok(stream.clone_htod(&bf16_bytes_to_f32(t.data))?)
        };

        let (h, inter, proj) = (cfg.hidden, cfg.intermediate, cfg.proj_dim);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("text_model.layers.{i}");
            layers.push(LayerWeights {
                input_ln: up_norm(&format!("{p}.input_layernorm.weight"), h)?,
                wq: up_bf16(&format!("{p}.self_attn.q_proj.weight"), h, h)?,
                wk: up_bf16(&format!("{p}.self_attn.k_proj.weight"), h, h)?,
                wv: up_bf16(&format!("{p}.self_attn.v_proj.weight"), h, h)?,
                wo: up_bf16(&format!("{p}.self_attn.o_proj.weight"), h, h)?,
                post_ln: up_norm(&format!("{p}.post_attention_layernorm.weight"), h)?,
                gate: up_bf16(&format!("{p}.mlp.gate_proj.weight"), inter, h)?,
                up: up_bf16(&format!("{p}.mlp.up_proj.weight"), inter, h)?,
                down: up_bf16(&format!("{p}.mlp.down_proj.weight"), h, inter)?,
            });
        }
        let final_norm = up_norm("text_model.norm.weight", h)?;
        let projection = up_bf16("text_model.text_projection.weight", proj, h)?;

        Ok(EmbedBackend { cfg, kernels, stream, st, layers, final_norm, projection })
    }

    /// Embed each tokenized sequence → one L2-normalized `proj_dim` vector.
    pub fn embed_token_ids(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        seqs.iter().map(|s| self.embed_one(s)).collect()
    }

    fn embed_one(&self, input_tokens: &[u32]) -> Result<Vec<f32>> {
        let cfg = self.cfg;
        let (h, nh, hd) = (cfg.hidden, cfg.n_heads, cfg.head_dim);
        if input_tokens.is_empty() {
            bail!("empty input sequence");
        }
        // The model pools the hidden state at the EOS token (its post-processor wraps every
        // text as `<s> … </s>`). The server prepends `<s>` via add_bos; ensure the trailing
        // `</s>` is present so pooling matches the reference.
        let tokens: Vec<u32> = if input_tokens.last() == Some(&cfg.eos_id) {
            input_tokens.to_vec()
        } else {
            input_tokens.iter().copied().chain(std::iter::once(cfg.eos_id)).collect()
        };
        let tokens = tokens.as_slice();
        let seq = tokens.len();
        let k = &self.kernels;
        let s = &self.stream;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let prof = std::env::var_os("TLLM_PROFILE").is_some();
        let t0 = std::time::Instant::now();

        // Host-side embedding gather (table stays mmap'd on the host), convert to f32.
        let table = self.st.tensor("text_model.embed_tokens.weight")?;
        let mut x_host = vec![0f32; seq * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            if tok >= cfg.vocab {
                bail!("token id {tok} >= vocab {}", cfg.vocab);
            }
            let row = &table.data[tok * h * 2..(tok + 1) * h * 2];
            for (j, c) in row.as_chunks::<2>().0.iter().enumerate() {
                x_host[t * h + j] = bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }

        // Device buffers.
        let mut x = s.clone_htod(&x_host)?;
        let (cos_h, sin_h) = rope_tables(seq, hd, cfg.rope_theta);
        let cos = s.clone_htod(&cos_h)?;
        let sin = s.clone_htod(&sin_h)?;
        let mut normed = s.alloc_zeros::<f32>(seq * h)?;
        let mut q = s.alloc_zeros::<f32>(seq * h)?;
        let mut kk = s.alloc_zeros::<f32>(seq * h)?;
        let mut v = s.alloc_zeros::<f32>(seq * h)?;
        let mut attn = s.alloc_zeros::<f32>(seq * h)?;
        let mut o = s.alloc_zeros::<f32>(seq * h)?;
        let mut gate = s.alloc_zeros::<f32>(seq * cfg.intermediate)?;
        let mut up = s.alloc_zeros::<f32>(seq * cfg.intermediate)?;
        let mut act = s.alloc_zeros::<f32>(seq * cfg.intermediate)?;
        let mut down = s.alloc_zeros::<f32>(seq * h)?;

        if prof {
            s.synchronize()?;
            eprintln!("[prof] host prep + uploads + allocs: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        let t_k = std::time::Instant::now();

        let (m, hu, iu) = (seq as u32, h as u32, cfg.intermediate as u32);
        for layer in &self.layers {
            // --- attention block ---
            k.rms_norm(&mut normed, &x, &layer.input_ln, cfg.eps, m, hu)?;
            k.gemm_bf16(&mut q, &layer.wq, &normed, m, hu, hu)?;
            k.gemm_bf16(&mut kk, &layer.wk, &normed, m, hu, hu)?;
            k.gemm_bf16(&mut v, &layer.wv, &normed, m, hu, hu)?;
            k.rope(&mut q, &cos, &sin, m, nh as u32, hd as u32)?;
            k.rope(&mut kk, &cos, &sin, m, nh as u32, hd as u32)?;
            k.attn_causal(&mut attn, &q, &kk, &v, m, nh as u32, hd as u32, scale)?;
            k.gemm_bf16(&mut o, &layer.wo, &attn, m, hu, hu)?;
            k.add_assign(&mut x, &o, (seq * h) as u32)?; // residual

            // --- SwiGLU MLP block ---
            k.rms_norm(&mut normed, &x, &layer.post_ln, cfg.eps, m, hu)?;
            k.gemm_bf16(&mut gate, &layer.gate, &normed, m, hu, iu)?;
            k.gemm_bf16(&mut up, &layer.up, &normed, m, hu, iu)?;
            k.silu(&mut act, &gate, (seq * cfg.intermediate) as u32)?;
            k.mul_assign(&mut act, &up, (seq * cfg.intermediate) as u32)?; // act = silu(gate)*up
            k.gemm_bf16(&mut down, &layer.down, &act, m, iu, hu)?;
            k.add_assign(&mut x, &down, (seq * h) as u32)?; // residual
        }

        if prof {
            s.synchronize()?;
            eprintln!("[prof] layer kernels (x{}): {:.2} ms", self.layers.len(), t_k.elapsed().as_secs_f64() * 1e3);
        }
        let t_tail = std::time::Instant::now();

        k.rms_norm(&mut normed, &x, &self.final_norm, cfg.eps, m, hu)?;

        // EOS pooling: hidden state at the first eos token (fall back to the last token).
        let eos_pos = tokens.iter().position(|&t| t == cfg.eos_id).unwrap_or(seq - 1);
        let normed_host = s.clone_dtoh(&normed)?;
        let pooled = s.clone_htod(&normed_host[eos_pos * h..(eos_pos + 1) * h])?;

        // Projection 1792→proj_dim, then L2-normalize.
        let mut emb = s.alloc_zeros::<f32>(cfg.proj_dim)?;
        k.gemm_bf16(&mut emb, &self.projection, &pooled, 1, hu, cfg.proj_dim as u32)?;
        k.l2norm_rows(&mut emb, 1, cfg.proj_dim as u32)?;
        s.synchronize()?;
        if prof {
            eprintln!(
                "[prof] tail (final norm + pool dtoh/htod + proj): {:.2} ms",
                t_tail.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(s.clone_dtoh(&emb)?)
    }
}

impl tllm_core::engine::Backend for EmbedBackend {
    fn info(&self) -> tllm_core::engine::BackendInfo {
        // Embedding-only: no KV cache or generation. The engine routes embed requests
        // straight to `embed`; these fields exist only to satisfy the trait.
        tllm_core::engine::BackendInfo { num_kv_blocks: 1, block_size: 1, vocab: self.cfg.vocab, max_context: 8192 }
    }

    fn forward(&mut self, _items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        bail!("{} is an embedding model; it has no token generation (use /v1/embeddings)", "mistral-contrastive")
    }

    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        self.embed_token_ids(inputs)
    }
}
