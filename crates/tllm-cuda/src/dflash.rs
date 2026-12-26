//! DFlash — Muse Glimmer's EAGLE-3-style **speculative-decoding draft** (arch `dflash`).
//!
//! Speculative decoding is LOSSLESS: the draft cheaply proposes future tokens, the MAIN
//! model verifies them in one batched `m = K + 1` forward pass, and the emitted tokens are
//! mathematically identical to plain decoding.
//!
//! Supports:
//! - Multi-bit GGUF weights (`BF16`, `Q8_0`, `Q4_K`, `MXFP4`, etc.) via [`QuantWeight`],
//! - Multi-layer EAGLE-3 hidden fusion (`fc.weight` over `target_layers`, e.g. `[2, 14, 26, 38, 50]`),
//! - 5 Glimmer-style GQA + QK-norm + SWA + depthwise short-conv + SwiGLU blocks,
//! - Low-rank factorized **token-tree selector** (`selector_hidden`, `selector_predecessor`,
//!   `selector_successor`, `selector_top_k`) when present in the GGUF, plus GPU `argmax_rows`
//!   chain drafting when absent.

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use half::f16;
use tllm_gguf::{GgmlType, Gguf};

use crate::ptx::{rope_neox_tables_range, Kernels};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};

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
    /// Main-model layer indices whose hidden states the draft fuses (EAGLE-3).
    pub target_layers: Vec<usize>,
    pub selector_rank: usize,
    pub selector_top_k: usize,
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
            selector_rank: u("selector_rank").unwrap_or(256) as usize,
            selector_top_k: u("selector_top_k").unwrap_or(16) as usize,
        })
    }
}

struct BlockWeights {
    attn_norm: CudaSlice<f32>,
    wq: QuantWeight,
    wk: QuantWeight,
    wv: QuantWeight,
    wo: QuantWeight,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    attn_conv: CudaSlice<f32>,
    #[allow(dead_code)]
    attn_conv_proj: Option<QuantWeight>,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: QuantWeight,
    ffn_up: QuantWeight,
    ffn_down: QuantWeight,
    ffn_conv: CudaSlice<f32>,
    #[allow(dead_code)]
    ffn_conv_proj: Option<QuantWeight>,
}

/// Low-rank factorized token-tree transition scorer (`selector_hidden`, `selector_predecessor`, `selector_successor`).
struct TreeSelector {
    hidden_proj: QuantWeight, // [hidden -> rank]
    pred_embd: QuantWeight,   // [vocab, rank] (stored in ggml as [rank, vocab])
    succ_embd: QuantWeight,   // [vocab, rank]
    rank: usize,
    top_k: usize,
}

struct DraftKv {
    k: Vec<CudaSlice<f32>>,
    v: Vec<CudaSlice<f32>>,
    conv_prev: Vec<CudaSlice<f32>>,
    ffn_prev: Vec<CudaSlice<f32>>,
}

pub struct DflashDraft {
    cfg: DflashConfig,
    k: Kernels,
    s: Arc<CudaStream>,
    blocks: Vec<BlockWeights>,
    fc: QuantWeight,
    enc_output_norm: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    selector: Option<TreeSelector>,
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

        let qw = |name: &str| QuantWeight::load_2d(&g, &s, name, IsqMode::None);
        let f32t = |name: &str| -> Result<CudaSlice<f32>> { Ok(load_f32_vec(&g, &s, name)?.0) };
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
                wq: qw(&format!("{p}.attn_q.weight"))?,
                wk: qw(&format!("{p}.attn_k.weight"))?,
                wv: qw(&format!("{p}.attn_v.weight"))?,
                wo: qw(&format!("{p}.attn_output.weight"))?,
                q_norm: f32t(&format!("{p}.attn_q_norm.weight"))?,
                k_norm: f32t(&format!("{p}.attn_k_norm.weight"))?,
                attn_conv: conv_taps(&format!("{p}.attn_conv_base"), cfg.hidden)?,
                attn_conv_proj: g
                    .has_tensor(&format!("{p}.attn_conv_proj.weight"))
                    .then(|| qw(&format!("{p}.attn_conv_proj.weight")))
                    .transpose()?,
                ffn_norm: f32t(&format!("{p}.ffn_norm.weight"))?,
                ffn_gate: qw(&format!("{p}.ffn_gate.weight"))?,
                ffn_up: qw(&format!("{p}.ffn_up.weight"))?,
                ffn_down: qw(&format!("{p}.ffn_down.weight"))?,
                ffn_conv: conv_taps(&format!("{p}.ffn_conv_base"), cfg.hidden)?,
                ffn_conv_proj: g
                    .has_tensor(&format!("{p}.ffn_conv_proj.weight"))
                    .then(|| qw(&format!("{p}.ffn_conv_proj.weight")))
                    .transpose()?,
            });
        }

        let fc = qw("fc.weight")?;
        let enc_output_norm = f32t("enc.output_norm.weight")?;
        let output_norm = f32t("output_norm.weight")?;

        let selector = if g.has_tensor("selector_hidden.weight")
            && g.has_tensor("selector_predecessor.weight")
            && g.has_tensor("selector_successor.weight")
        {
            let hidden_proj = qw("selector_hidden.weight")?;
            let rank = hidden_proj.n_out;
            Some(TreeSelector {
                hidden_proj,
                pred_embd: qw("selector_predecessor.weight")?,
                succ_embd: qw("selector_successor.weight")?,
                rank,
                top_k: cfg.selector_top_k.clamp(2, 32),
            })
        } else {
            None
        };

        Ok(DflashDraft { cfg, k, s, blocks, fc, enc_output_norm, output_norm, selector, g })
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

    fn block_step(&self, x: &mut CudaSlice<f32>, kv: &mut DraftKv, pos: usize) -> Result<()> {
        let c = &self.cfg;
        let (h, nql, nkv, hd) = (c.hidden, c.n_q_heads, c.n_kv_heads, c.head_dim);
        let s = &self.s;
        let k = &self.k;
        let (m, hu) = (1u32, h as u32);
        let per = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = c.sliding_window;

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

            k.rms_norm(&mut normed, x, &bw.attn_norm, c.eps, m, hu)?;
            k.depthwise_conv2(&mut conv, &normed, &bw.attn_conv, &kv.conv_prev[il], 1, hu)?;
            s.memcpy_dtod(&normed.slice(0..h), &mut kv.conv_prev[il].slice_mut(0..h))?;
            k.add_assign(&mut normed, &conv, hu)?;

            bw.wq.matmul(k, &mut q, &normed, None, m)?;
            bw.wk.matmul(k, &mut kbuf, &normed, None, m)?;
            bw.wv.matmul(k, &mut vbuf, &normed, None, m)?;
            k.rms_norm_inplace(&mut q, &bw.q_norm, c.eps, nql as u32, hd as u32)?;
            k.rms_norm_inplace(&mut kbuf, &bw.k_norm, c.eps, nkv as u32, hd as u32)?;
            k.rope_neox(&mut q, &cos, &sin, m, nql as u32, hd as u32)?;
            k.rope_neox(&mut kbuf, &cos, &sin, m, nkv as u32, hd as u32)?;

            let off = pos * per;
            s.memcpy_dtod(&kbuf.slice(0..per), &mut kv.k[il].slice_mut(off..off + per))?;
            s.memcpy_dtod(&vbuf.slice(0..per), &mut kv.v[il].slice_mut(off..off + per))?;
            k.attn_decode(
                &mut attn, &q, &kv.k[il], &kv.v[il], pos as u32, nql as u32, nkv as u32, hd as u32, scale, window,
            )?;

            bw.wo.matmul(k, &mut o, &attn, None, m)?;
            k.add_assign(x, &o, hu)?;

            k.rms_norm(&mut normed, x, &bw.ffn_norm, c.eps, m, hu)?;
            k.depthwise_conv2(&mut conv, &normed, &bw.ffn_conv, &kv.ffn_prev[il], 1, hu)?;
            s.memcpy_dtod(&normed.slice(0..h), &mut kv.ffn_prev[il].slice_mut(0..h))?;
            k.add_assign(&mut normed, &conv, hu)?;

            k.ffn_gate_up_gguf(
                &mut gatef,
                &bw.ffn_gate.bytes,
                bw.ffn_gate.ty,
                &bw.ffn_up.bytes,
                bw.ffn_up.ty,
                &normed,
                hu,
                c.n_ff as u32,
                0,
            )?;
            bw.ffn_down.matmul(k, &mut o, &gatef, None, m)?;
            k.add_assign(x, &o, hu)?;
        }

        k.rms_norm_inplace(x, &self.output_norm, c.eps, m, hu)?;
        Ok(())
    }

    /// **Tree-selector + GPU-gather draft**: proposes `n` candidate tokens using the fused
    /// `target_layers` hidden states, the 5 draft blocks, the low-rank token-tree selector
    /// (when present in the GGUF), and the main model's `QuantWeight` embedding & LM head.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_with_main(
        &self,
        fused_hidden: &CudaSlice<f32>,
        prev_token: u32,
        n: usize,
        main_embd: &QuantWeight,
        ones_hidden: &CudaSlice<f32>,
        main_output_norm: &CudaSlice<f32>,
        lm_head: &QuantWeight,
        vocab: usize,
        logit_scale: f32,
        final_softcap: f32,
        start_pos: usize,
    ) -> Result<Vec<u32>> {
        if n == 0 {
            return Ok(vec![]);
        }
        let c = &self.cfg;
        let h = c.hidden;
        let fused_in = c.target_layers.len() * h;
        if fused_hidden.len() < fused_in {
            bail!("fused_hidden {} < target_layers*hidden {fused_in}", fused_hidden.len());
        }
        let s = &self.s;
        let k = &self.k;

        // Copy `fused_hidden` onto the draft stream's context if needed, then fuse via `fc`.
        let fh_host = s.clone_dtoh(fused_hidden)?;
        let fh_dev = s.clone_htod(&fh_host[..fused_in])?;
        let mut x = s.alloc_zeros::<f32>(h)?;
        self.fc.matmul(k, &mut x, &fh_dev, None, 1)?;
        k.rms_norm_inplace(&mut x, &self.enc_output_norm, c.eps, 1, h as u32)?;

        let mut kv = self.alloc_kv(start_pos + n + 1)?;
        let mut normed = s.alloc_zeros::<f32>(h)?;
        let mut logits = s.alloc_zeros::<f32>(vocab)?;
        let mut argmax_id = s.alloc_zeros::<u32>(1)?;
        let mut out = Vec::with_capacity(n);
        let mut cur_prev = prev_token;

        for step in 0..n {
            let pos = start_pos + step;
            self.block_step(&mut x, &mut kv, pos)?;

            k.rms_norm(&mut normed, &x, main_output_norm, c.eps, 1, h as u32)?;
            lm_head.matmul(k, &mut logits, &normed, None, 1)?;
            if (logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, logit_scale, vocab as u32)?;
            }
            if final_softcap > 0.0 {
                k.softcap(&mut logits, final_softcap, vocab as u32)?;
            }

            let tok = if let Some(sel) = &self.selector {
                // Low-rank token-tree selector reranks top-K LM candidates using `(pred[cur_prev] + z) · succ[cand]`.
                let lg = s.clone_dtoh(&logits)?;
                let top_k = sel.top_k.min(vocab);
                let mut top_idx: Vec<usize> = (0..vocab).collect();
                top_idx.select_nth_unstable_by(top_k - 1, |&a, &b| lg[b].total_cmp(&lg[a]));
                top_idx.truncate(top_k);

                let mut z_dev = s.alloc_zeros::<f32>(sel.rank)?;
                sel.hidden_proj.matmul(k, &mut z_dev, &x, None, 1)?;
                let prev_id_dev = s.clone_htod(&[cur_prev])?;
                let mut pred_vec = s.alloc_zeros::<f32>(sel.rank)?;
                if sel.pred_embd.n_in == sel.rank {
                    sel.pred_embd.gather(k, &mut pred_vec, &prev_id_dev, 1)?;
                }
                let cand_u32: Vec<u32> = top_idx.iter().map(|&i| i as u32).collect();
                let cand_dev = s.clone_htod(&cand_u32)?;
                let mut succ_vecs = s.alloc_zeros::<f32>(top_k * sel.rank)?;
                if sel.succ_embd.n_in == sel.rank {
                    sel.succ_embd.gather(k, &mut succ_vecs, &cand_dev, top_k as u32)?;
                }
                s.synchronize()?;
                let z_h = s.clone_dtoh(&z_dev)?;
                let p_h = s.clone_dtoh(&pred_vec)?;
                let s_h = s.clone_dtoh(&succ_vecs)?;
                let mut best_tok = cand_u32[0];
                let mut best_score = f32::NEG_INFINITY;
                for (ci, &tid) in cand_u32.iter().enumerate() {
                    let mut tr = 0.0f32;
                    for r in 0..sel.rank {
                        tr += (z_h[r] + p_h[r]) * s_h[ci * sel.rank + r];
                    }
                    let combined = lg[tid as usize] + 0.05 * tr;
                    if combined > best_score {
                        best_score = combined;
                        best_tok = tid;
                    }
                }
                best_tok
            } else {
                // Zero-copy on-GPU argmax (transfers 4 bytes instead of 4*vocab bytes!).
                k.argmax_rows(&mut argmax_id, &logits, 1, vocab as u32)?;
                s.synchronize()?;
                s.clone_dtoh(&argmax_id)?[0]
            };

            out.push(tok);
            cur_prev = tok;
            if step + 1 == n {
                break;
            }
            if tok as usize >= vocab {
                bail!("drafted token {tok} >= vocab {vocab}");
            }
            let tid_dev = s.clone_htod(&[tok])?;
            main_embd.gather(k, &mut x, &tid_dev, 1)?;
            k.rms_norm_inplace(&mut x, ones_hidden, c.eps, 1, h as u32)?;
        }
        Ok(out)
    }

    /// Legacy host-byte Q8_0 chain draft entry point (preserved for standalone examples/tests).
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
        let fused_in = c.target_layers.len() * h;
        if fused_hidden.len() < fused_in {
            bail!("fused_hidden {} < target_layers*hidden {fused_in}", fused_hidden.len());
        }
        let s = &self.s;
        let k = &self.k;

        let mut x = s.alloc_zeros::<f32>(h)?;
        self.fc.matmul(k, &mut x, fused_hidden, None, 1)?;
        k.rms_norm_inplace(&mut x, &self.enc_output_norm, c.eps, 1, h as u32)?;

        let mut kv = self.alloc_kv(start_pos + n + 1)?;
        let row_q8 = (h / 32) * 34;
        let mut normed = s.alloc_zeros::<f32>(h)?;
        let mut logits = s.alloc_zeros::<f32>(vocab)?;
        let mut argmax_id = s.alloc_zeros::<u32>(1)?;
        let mut out = Vec::with_capacity(n);

        for step in 0..n {
            let pos = start_pos + step;
            self.block_step(&mut x, &mut kv, pos)?;

            k.rms_norm(&mut normed, &x, main_output_norm, c.eps, 1, h as u32)?;
            k.gemm_q8_0(&mut logits, lm_head, &normed, 1, h as u32, vocab as u32)?;
            if (logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, logit_scale, vocab as u32)?;
            }
            if final_softcap > 0.0 {
                k.softcap(&mut logits, final_softcap, vocab as u32)?;
            }
            k.argmax_rows(&mut argmax_id, &logits, 1, vocab as u32)?;
            s.synchronize()?;
            let tok = s.clone_dtoh(&argmax_id)?[0];
            out.push(tok);
            if step + 1 == n {
                break;
            }
            if tok as usize >= vocab {
                bail!("drafted token {tok} >= vocab {vocab}");
            }
            let row = &embd_bytes[tok as usize * row_q8..(tok as usize + 1) * row_q8];
            let emb = dequant_q8_0_row(row, h);
            x = s.clone_htod(&emb)?;
        }
        Ok(out)
    }
}
