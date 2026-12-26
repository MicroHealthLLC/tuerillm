//! DFlash — Muse Glimmer's EAGLE-3-style **speculative-decoding draft** (arch `dflash`).
//!
//! Speculative decoding is LOSSLESS: the draft cheaply proposes future tokens, the MAIN
//! model verifies them in one batched forward, and the emitted tokens are exactly what plain
//! decoding would have produced. This module is the **chain-first foundation**: load the draft
//! GGUF and run the 5 draft blocks autoregressively to propose a straight chain of N tokens
//! (greedy, off the main model's LM head). The top-k token-TREE selector and the hidden-state
//! capture hooks in the main Glimmer forward are the parent's GPU-validated integration step —
//! see docs/DFLASH.md.
//!
//! Draft block ≈ a Glimmer layer: pre-norm, GQA (32Q/8KV, head_dim 128) with per-head QK-norm,
//! NEOX RoPE (base 500k), sliding-window 2048, SwiGLU FFN — PLUS a depthwise causal short conv
//! (kernel 2) on the attn and ffn paths (`depthwise_conv2`). It has NO attention-output gate
//! (unlike the main model) and reuses the main model's token embedding + LM head.
//!
//! REFERENCE-PENDING (needs llama.cpp's `dflash` forward to pin down; marked inline below):
//!   * exact `*_conv_base [hidden,2,2]` layout + how `*_conv_proj [hidden→1664]` re-enters the
//!     residual stream (here the conv is applied as an additive per-channel short-conv residual
//!     using the first [hidden,2] taps; conv_proj is loaded but not yet wired);
//!   * the EAGLE fusion of the previous token's embedding with the carried hidden each step;
//!   * draft attention is `causal=False` in the GGUF (tree mode) — the chain path uses causal.

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use half::f16;
use tllm_gguf::{GgmlType, Gguf};

use crate::ptx::{rope_neox_tables_range, Kernels};

#[derive(Debug, Clone)]
pub struct DflashConfig {
    pub hidden: usize,
    pub n_blocks: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub rope_base: f64,
    pub eps: f32,
    pub sliding_window: u32,
    /// Main-model layer indices whose hidden states the draft fuses (EAGLE-3). The fused input
    /// is the concatenation of these `target_layers.len()` hiddens, projected by `fc`.
    pub target_layers: Vec<usize>,
}

impl DflashConfig {
    pub fn from_gguf(g: &Gguf) -> Result<DflashConfig> {
        if g.architecture() != Some("dflash") {
            bail!("not a dflash draft GGUF (general.architecture = {:?})", g.architecture());
        }
        let u = |k: &str| g.arch_key(k).and_then(|v| v.as_u64());
        let f = |k: &str| g.arch_key(k).and_then(|v| v.as_f64());
        let target_layers = match g.arch_key("target_layers") {
            Some(tllm_gguf::Value::Array(a)) => a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect(),
            _ => vec![2, 14, 26, 38, 50],
        };
        Ok(DflashConfig {
            hidden: u("embedding_length").context("embedding_length")? as usize,
            n_blocks: u("block_count").context("block_count")? as usize,
            n_q_heads: u("attention.head_count").context("head_count")? as usize,
            n_kv_heads: u("attention.head_count_kv").context("head_count_kv")? as usize,
            head_dim: u("attention.key_length").context("key_length")? as usize,
            n_ff: u("feed_forward_length").context("feed_forward_length")? as usize,
            rope_base: f("rope.freq_base").unwrap_or(500000.0),
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            sliding_window: u("attention.sliding_window").unwrap_or(2048) as u32,
            target_layers,
        })
    }
}

struct BlockWeights {
    attn_norm: CudaSlice<f32>,
    wq: CudaSlice<u8>,
    wk: CudaSlice<u8>,
    wv: CudaSlice<u8>,
    wo: CudaSlice<u8>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    /// Per-channel [hidden,2] short-conv taps on the attention path. REFERENCE-PENDING layout.
    attn_conv: CudaSlice<f32>,
    #[allow(dead_code)]
    attn_conv_proj: CudaSlice<u8>,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: CudaSlice<u8>,
    ffn_up: CudaSlice<u8>,
    ffn_down: CudaSlice<u8>,
    ffn_conv: CudaSlice<f32>,
    #[allow(dead_code)]
    ffn_conv_proj: CudaSlice<u8>,
}

/// One draft block's small KV cache (chain draft attends over the proposed-so-far tokens).
struct DraftKv {
    k: Vec<CudaSlice<f32>>,
    v: Vec<CudaSlice<f32>>,
    conv_prev: Vec<CudaSlice<f32>>, // carried short-conv state per block (attn path)
    ffn_prev: Vec<CudaSlice<f32>>,
}

pub struct DflashDraft {
    cfg: DflashConfig,
    k: Kernels,
    s: Arc<CudaStream>,
    blocks: Vec<BlockWeights>,
    fc: CudaSlice<u8>, // [5*hidden -> hidden] Q8, fuses the concatenated target hiddens
    enc_output_norm: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    #[allow(dead_code)]
    g: Gguf,
}

fn f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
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

impl DflashDraft {
    pub fn load(path: impl AsRef<std::path::Path>, ordinal: usize) -> Result<DflashDraft> {
        let ctx = CudaContext::new(ordinal).context("create CUDA context")?;
        let k = Kernels::load(&ctx)?;
        let s = ctx.default_stream();
        let g = Gguf::open(&path)?;
        let cfg = DflashConfig::from_gguf(&g)?;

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
            Ok(s.clone_htod(&f32_le(g.tensor_bytes(t)?))?)
        };
        // conv_base is F32 [hidden,2,2]; take the first [hidden,2] taps (REFERENCE-PENDING).
        let conv_taps = |name: &str, hidden: usize| -> Result<CudaSlice<f32>> {
            let t = g.tensor(name)?;
            if t.ty != GgmlType::F32 {
                bail!("{name}: expected F32, got {:?}", t.ty);
            }
            let all = f32_le(g.tensor_bytes(t)?);
            let want = hidden * 2;
            if all.len() < want {
                bail!("{name}: {} floats < hidden*2 {want}", all.len());
            }
            Ok(s.clone_htod(&all[..want])?)
        };

        let mut blocks = Vec::with_capacity(cfg.n_blocks);
        for i in 0..cfg.n_blocks {
            let p = format!("blk.{i}");
            blocks.push(BlockWeights {
                attn_norm: f32t(&format!("{p}.attn_norm.weight"))?,
                wq: q8(&format!("{p}.attn_q.weight"))?,
                wk: q8(&format!("{p}.attn_k.weight"))?,
                wv: q8(&format!("{p}.attn_v.weight"))?,
                wo: q8(&format!("{p}.attn_output.weight"))?,
                q_norm: f32t(&format!("{p}.attn_q_norm.weight"))?,
                k_norm: f32t(&format!("{p}.attn_k_norm.weight"))?,
                attn_conv: conv_taps(&format!("{p}.attn_conv_base"), cfg.hidden)?,
                attn_conv_proj: q8(&format!("{p}.attn_conv_proj.weight"))?,
                ffn_norm: f32t(&format!("{p}.ffn_norm.weight"))?,
                ffn_gate: q8(&format!("{p}.ffn_gate.weight"))?,
                ffn_up: q8(&format!("{p}.ffn_up.weight"))?,
                ffn_down: q8(&format!("{p}.ffn_down.weight"))?,
                ffn_conv: conv_taps(&format!("{p}.ffn_conv_base"), cfg.hidden)?,
                ffn_conv_proj: q8(&format!("{p}.ffn_conv_proj.weight"))?,
            });
        }

        let fc = q8("fc.weight")?;
        let enc_output_norm = f32t("enc.output_norm.weight")?;
        let output_norm = f32t("output_norm.weight")?;

        Ok(DflashDraft { cfg, k, s, blocks, fc, enc_output_norm, output_norm, g })
    }

    pub fn config(&self) -> &DflashConfig {
        &self.cfg
    }

    fn alloc_kv(&self, cap: usize) -> Result<DraftKv> {
        let c = &self.cfg;
        let per = c.n_kv_heads * c.head_dim;
        let mut k = Vec::with_capacity(c.n_blocks);
        let mut v = Vec::with_capacity(c.n_blocks);
        let mut conv_prev = Vec::with_capacity(c.n_blocks);
        let mut ffn_prev = Vec::with_capacity(c.n_blocks);
        for _ in 0..c.n_blocks {
            k.push(self.s.alloc_zeros::<f32>(cap * per)?);
            v.push(self.s.alloc_zeros::<f32>(cap * per)?);
            conv_prev.push(self.s.alloc_zeros::<f32>(c.hidden)?);
            ffn_prev.push(self.s.alloc_zeros::<f32>(c.hidden)?);
        }
        Ok(DraftKv { k, v, conv_prev, ffn_prev })
    }

    /// Run the 5 draft blocks on a single token's hidden `x[hidden]` at absolute position `pos`,
    /// updating the draft KV cache. Returns the post-`output_norm` hidden ready for the LM head.
    #[allow(clippy::too_many_arguments)]
    fn block_step(&self, x: &mut CudaSlice<f32>, kv: &mut DraftKv, pos: usize) -> Result<()> {
        let c = &self.cfg;
        let (h, nql, nkv, hd) = (c.hidden, c.n_q_heads, c.n_kv_heads, c.head_dim);
        let s = &self.s;
        let k = &self.k;
        let (m, hu) = (1u32, h as u32);
        let q_cols = (nql * hd) as u32;
        let kv_cols = (nkv * hd) as u32;
        let per = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = c.sliding_window;
        let n_kv_tokens = (pos + 1) as u32;

        let (cos, sin) = rope_neox_tables_range(pos, 1, hd, c.rope_base, None);
        let (cos, sin) = (s.clone_htod(&cos)?, s.clone_htod(&sin)?);

        let mut normed = s.alloc_zeros::<f32>(h)?;
        let mut conv = s.alloc_zeros::<f32>(h)?;
        let mut q = s.alloc_zeros::<f32>(nql * hd)?;
        let mut kbuf = s.alloc_zeros::<f32>(nkv * hd)?;
        let mut vbuf = s.alloc_zeros::<f32>(nkv * hd)?;
        let mut attn = s.alloc_zeros::<f32>(nql * hd)?;
        let mut o = s.alloc_zeros::<f32>(h)?;
        let mut gatef = s.alloc_zeros::<f32>(c.n_ff)?;

        for il in 0..c.n_blocks {
            let bw = &self.blocks[il];

            // --- attention (Glimmer-style GQA + QK-norm + RoPE + SWA) ---
            k.rms_norm(&mut normed, x, &bw.attn_norm, c.eps, m, hu)?;
            // Short-conv residual on the attn path (REFERENCE-PENDING wiring): x += conv(normed).
            k.depthwise_conv2(&mut conv, &normed, &bw.attn_conv, &kv.conv_prev[il], 1, hu)?;
            s.memcpy_dtod(&normed.slice(0..h), &mut kv.conv_prev[il].slice_mut(0..h))?;
            k.add_assign(&mut normed, &conv, hu)?;

            k.gemm_q8_0(&mut q, &bw.wq, &normed, m, hu, q_cols)?;
            k.gemm_q8_0(&mut kbuf, &bw.wk, &normed, m, hu, kv_cols)?;
            k.gemm_q8_0(&mut vbuf, &bw.wv, &normed, m, hu, kv_cols)?;
            k.rms_norm_inplace(&mut q, &bw.q_norm, c.eps, nql as u32, hd as u32)?;
            k.rms_norm_inplace(&mut kbuf, &bw.k_norm, c.eps, nkv as u32, hd as u32)?;
            k.rope_neox(&mut q, &cos, &sin, m, nql as u32, hd as u32)?;
            k.rope_neox(&mut kbuf, &cos, &sin, m, nkv as u32, hd as u32)?;

            let off = pos * per;
            let n = per;
            s.memcpy_dtod(&kbuf.slice(0..n), &mut kv.k[il].slice_mut(off..off + n))?;
            s.memcpy_dtod(&vbuf.slice(0..n), &mut kv.v[il].slice_mut(off..off + n))?;
            let _ = n_kv_tokens;
            k.attn_decode(
                &mut attn, &q, &kv.k[il], &kv.v[il], pos as u32, nql as u32, nkv as u32, hd as u32, scale, window,
            )?;

            k.gemm_q8_0(&mut o, &bw.wo, &attn, m, q_cols, hu)?;
            k.add_assign(x, &o, hu)?;

            // --- FFN (SwiGLU) + short-conv residual on the ffn path ---
            k.rms_norm(&mut normed, x, &bw.ffn_norm, c.eps, m, hu)?;
            k.depthwise_conv2(&mut conv, &normed, &bw.ffn_conv, &kv.ffn_prev[il], 1, hu)?;
            s.memcpy_dtod(&normed.slice(0..h), &mut kv.ffn_prev[il].slice_mut(0..h))?;
            k.add_assign(&mut normed, &conv, hu)?;

            k.ffn_gate_up_silu_q8(&mut gatef, &bw.ffn_gate, &bw.ffn_up, &normed, hu, c.n_ff as u32)?;
            k.gemm_q8_0(&mut o, &bw.ffn_down, &gatef, m, c.n_ff as u32, hu)?;
            k.add_assign(x, &o, hu)?;
        }

        k.rms_norm_inplace(x, &self.output_norm, c.eps, m, hu)?;
        Ok(())
    }

    /// **Chain draft**: propose `n` tokens greedily. `fused_hidden` is the concatenation of the
    /// main model's hidden states at `target_layers` (length `target_layers.len() * hidden`); it
    /// is projected by `fc` to the 6656 draft feature, then the 5 blocks run autoregressively,
    /// re-embedding each proposed token through the MAIN model's embedding (`embd_bytes`, Q8) and
    /// argmaxing over the MAIN model's LM head (`lm_head` Q8 `[vocab,hidden]`, pre-normed by
    /// `main_output_norm`, scaled by `logit_scale`, softcapped). Returns the `n` proposed tokens;
    /// the main model then verifies them (one m=n forward) and accepts the matching prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_chain(
        &self,
        fused_hidden: &CudaSlice<f32>,
        n: usize,
        embd_bytes: &[u8],
        main_output_norm: &CudaSlice<f32>,
        lm_head: &CudaSlice<u8>,
        vocab: usize,
        logit_scale: f32,
        final_softcap: f32,
        start_pos: usize,
    ) -> Result<Vec<u32>> {
        let c = &self.cfg;
        let h = c.hidden;
        let fused_in = (c.target_layers.len() * h) as u32;
        if fused_hidden.len() < fused_in as usize {
            bail!("fused_hidden {} < target_layers*hidden {}", fused_hidden.len(), fused_in);
        }
        let s = &self.s;
        let k = &self.k;

        // fc: project the concatenated target hiddens -> one draft feature [hidden].
        let mut x = s.alloc_zeros::<f32>(h)?;
        k.gemm_q8_0(&mut x, &self.fc, fused_hidden, 1, fused_in, h as u32)?;
        k.rms_norm_inplace(&mut x, &self.enc_output_norm, c.eps, 1, h as u32)?;

        let mut kv = self.alloc_kv(start_pos + n + 1)?;
        let row_q8 = (h / 32) * 34;
        let mut normed = s.alloc_zeros::<f32>(h)?;
        let mut out = Vec::with_capacity(n);

        for step in 0..n {
            let pos = start_pos + step;
            self.block_step(&mut x, &mut kv, pos)?;

            // LM head (main model): logits = softcap(scale * (output_norm(x) @ lm_head)).
            k.rms_norm(&mut normed, &x, main_output_norm, c.eps, 1, h as u32)?;
            let mut logits = s.alloc_zeros::<f32>(vocab)?;
            k.gemm_q8_0(&mut logits, lm_head, &normed, 1, h as u32, vocab as u32)?;
            if (logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, logit_scale, vocab as u32)?;
            }
            if final_softcap > 0.0 {
                k.softcap(&mut logits, final_softcap, vocab as u32)?;
            }
            s.synchronize()?;
            let lg = s.clone_dtoh(&logits)?;
            let tok = lg
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .context("empty logits")?;
            out.push(tok);
            if step + 1 == n {
                break;
            }

            // Re-embed the proposed token through the MAIN model's embedding for the next step.
            if tok as usize >= vocab {
                bail!("drafted token {tok} >= vocab {vocab}");
            }
            let row = &embd_bytes[tok as usize * row_q8..(tok as usize + 1) * row_q8];
            let emb = dequant_q8_0_row(row, h);
            x = s.clone_htod(&emb)?;
            // Glimmer embeds are RMS-normed with no weight before the blocks.
            // (The exact EAGLE fusion of this embedding with the carried hidden is REFERENCE-PENDING.)
        }
        Ok(out)
    }
}
