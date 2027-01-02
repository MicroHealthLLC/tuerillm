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
use cudarc::driver::{sys as cu, CudaContext, CudaSlice, CudaStream, DevicePtr};
use half::f16;
use tllm_gguf::{GgmlType, Gguf};

use crate::glimmer_tp::qmm;
use crate::ptx::{rope_neox_tables_at, rope_neox_tables_range, Kernels};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};
use crate::tp::PinnedHostArena;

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
    /// Trained diffusion block (`[anchor, mask * (block_size - 1)]`): at most `block_size - 1` drafts.
    pub block_size: usize,
    /// Token id of the `<mask>` noise token (`tokenizer.ggml.mask_token_id`).
    pub mask_token_id: u32,
    /// DFlash2 dynamic grouped conv kernel size / channel group size (`0` = no conv).
    pub conv_kernel: usize,
    pub conv_group: usize,
    /// Per draft layer: apply RoPE to q/k (`<arch>.attention.rope_pattern`). The Ripple-65B DFlash2 drafter's last
    /// layer is global NoPE; Glimmer's drafter rotates every layer (the default when the key is absent).
    pub rope_layers: Vec<bool>,
    /// True when the drafter uses causal attention (`<arch>.attention.causal`), e.g. Qwen4-35B DFlash2.
    pub causal: bool,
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
        let n_blocks = u("block_count").context("block_count")? as usize;
        let rope_layers: Vec<bool> = match g.arch_key("attention.rope_pattern") {
            Some(tllm_gguf::Value::Array(a)) if a.len() == n_blocks => {
                a.iter().map(|v| v.as_bool().unwrap_or(true)).collect()
            }
            _ => vec![true; n_blocks],
        };
        let causal = g
            .arch_key("attention.causal")
            .and_then(|v| v.as_bool().or_else(|| v.as_u64().map(|n| n != 0)))
            .unwrap_or(false);
        Ok(DflashConfig {
            hidden: u("embedding_length").context("embedding_length")? as usize,
            n_blocks,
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
            block_size: u("block_size").unwrap_or(16) as usize,
            mask_token_id: g.get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u64()).unwrap_or(201_818) as u32,
            conv_kernel: u("conv_kernel_size").unwrap_or(0) as usize,
            conv_group: u("conv_group_size").unwrap_or(0) as usize,
            rope_layers,
            causal,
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

// ---------------------------------------------------------------------------------------------
// DFlash2 block-diffusion drafter (llama.cpp `llama_model_dflash` VARIANT_DFLASH2 + the
// `common_speculative_impl_draft_dflash2` driver; transformers `MuseGlimmerAssistantModel`).
//
// * Context: the target's hidden states at the INPUT of layers `target_layers` (GGUF stores
//   transformers' `target_layer_ids + 1`, i.e. the output of layer `tl - 1`; `tl == 0` is the
//   embedding output) are concatenated per token, fused by `fc` + `enc.output_norm`, and projected
//   by every draft layer's `wk`/`wv` (+ `k_norm`, NEOX RoPE at the token's position) into a
//   per-sequence draft K/V cache. All draft layers are sliding-window, so only the last
//   `sliding_window` positions are kept.
// * Draft: one non-causal forward over the noise block `[anchor, <mask> * n]` at positions
//   `anchor_pos ..` (raw target embeddings, no embed norm), attending over the context cache plus
//   the block itself, with the DFlash2 dynamic grouped convs around attention and FFN. The target
//   LM head scores every block row; the low-rank selector walks the top-k lattice greedily.
// ---------------------------------------------------------------------------------------------

const DFLASH2_INGEST_CAP: usize = 2048;

struct Dflash2Block {
    attn_norm: CudaSlice<f32>,
    wqkv: Option<QuantWeight>,
    wkv: Option<QuantWeight>,
    /// Split `wq` / `ffn_gate` / `ffn_up` are dropped after a successful fused concat (they are
    /// only read when the fused weight is `None`), saving ~1.45 GiB of GPU 0 on Glimmer's drafter.
    wq: Option<QuantWeight>,
    wk: QuantWeight,
    wv: QuantWeight,
    wo: QuantWeight,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    attn_conv_base: CudaSlice<f32>,
    attn_conv_proj: QuantWeight,
    ffn_norm: CudaSlice<f32>,
    w_gate_up: Option<QuantWeight>,
    ffn_gate: Option<QuantWeight>,
    ffn_up: Option<QuantWeight>,
    ffn_down: QuantWeight,
    ffn_conv_base: CudaSlice<f32>,
    ffn_conv_proj: QuantWeight,
}

/// Page-locked host buffer (`cuMemHostAlloc`) for zero-sync batched `cuMemcpyDtoHAsync_v2`
/// readbacks (bypassing `cudarc`'s blocking pageable `memcpy_dtoh` staging).
pub(crate) struct PinnedHostD2h {
    ptr: *mut u8,
    cap: usize,
}

// SAFETY: Owned page-locked host allocation accessed exclusively through `&mut self`/`&self` after
// stream synchronization, freed once on `Drop`.
unsafe impl Send for PinnedHostD2h {}
unsafe impl Sync for PinnedHostD2h {}

impl PinnedHostD2h {
    pub(crate) fn new(ctx: &CudaContext, bytes: usize) -> Self {
        let cap = bytes.max(256);
        let mut ptr: *mut core::ffi::c_void = core::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer slice for DFlash
        unsafe {
            let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
            if cu::cuMemHostAlloc(&mut ptr, cap, cu::CU_MEMHOSTALLOC_PORTABLE) != cu::CUresult::CUDA_SUCCESS {
                ptr = core::ptr::null_mut();
            }
        }
        Self { ptr: ptr as *mut u8, cap: if ptr.is_null() { 0 } else { cap } }
    }

    pub(crate) fn is_available(&self) -> bool {
        !self.ptr.is_null()
    }

    /// Queue an asynchronous DtoH copy of `len` elements from `src` starting at element `src_off`
    /// into byte offset `dst_byte_off` of this pinned buffer. Caller must synchronize `stream`
    /// before reading the slice back on the host.
    pub(crate) fn copy_from_slice_async<T: Copy>(
        &mut self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<T>,
        src_off: usize,
        len: usize,
        dst_byte_off: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let elem_sz = core::mem::size_of::<T>();
        let nbytes = len * elem_sz;
        assert!(!self.ptr.is_null() && dst_byte_off + nbytes <= self.cap);
        assert!(src_off + len <= src.len());
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer slice for DFlash
        unsafe {
            let _ = stream.context().bind_to_thread();
            let (src_ptr, _g) = src.device_ptr(stream);
            let res = cu::cuMemcpyDtoHAsync_v2(
                self.ptr.add(dst_byte_off) as *mut core::ffi::c_void,
                src_ptr + (src_off * elem_sz) as u64,
                nbytes,
                stream.cu_stream(),
            );
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuMemcpyDtoHAsync_v2({nbytes} B) failed: {:?}", res);
            }
        }
        Ok(())
    }

    /// # Safety
    /// Caller must have synchronized the stream that wrote `[byte_off .. byte_off + len * size_of::<T>()]`.
    pub(crate) unsafe fn slice<T: Copy>(&self, byte_off: usize, len: usize) -> &[T] {
        if len == 0 {
            return &[];
        }
        assert!(byte_off + len * core::mem::size_of::<T>() <= self.cap);
        assert!((self.ptr as usize + byte_off).is_multiple_of(core::mem::align_of::<T>()));
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer slice for DFlash
        unsafe { core::slice::from_raw_parts(self.ptr.add(byte_off) as *const T, len) }
    }
}

impl Drop for PinnedHostD2h {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer slice for DFlash
            unsafe {
                let _ = cu::cuMemFreeHost(self.ptr as *mut core::ffi::c_void);
            }
        }
    }
}

struct SendDflashGraph(cudarc::driver::CudaGraph);
// SAFETY: `Dflash2Draft` is only driven via `&mut self` on a single host thread.
unsafe impl Send for SendDflashGraph {}

enum DflashGraphSlot {
    Warmed,
    Captured(SendDflashGraph),
    Disabled,
}

struct DflashEvent(cu::CUevent);
// SAFETY: `CUevent` handles are safe to move to the single thread driving `Dflash2Draft` and
// destroy while the owning `CudaContext` is still alive.
unsafe impl Send for DflashEvent {}

impl DflashEvent {
    fn new_disable_timing(ctx: &Arc<CudaContext>) -> Result<Self> {
        ctx.bind_to_thread()?;
        let mut ev: cu::CUevent = core::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for reusable DFlash graph sync event
        let res = unsafe { cu::cuEventCreate(&mut ev, cu::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("dflash: cuEventCreate(CU_EVENT_DISABLE_TIMING) failed: {res:?}");
        }
        Ok(Self(ev))
    }

    #[inline]
    fn record(&self, stream: &CudaStream) -> Result<()> {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for reusable DFlash graph sync event
        let res = unsafe { cu::cuEventRecord(self.0, stream.cu_stream()) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("dflash: cuEventRecord failed: {res:?}");
        }
        Ok(())
    }

    #[inline]
    fn wait_on(&self, stream: &CudaStream) -> Result<()> {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for reusable DFlash graph sync event
        let res = unsafe { cu::cuStreamWaitEvent(stream.cu_stream(), self.0, 0) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("dflash: cuStreamWaitEvent failed: {res:?}");
        }
        Ok(())
    }
}

impl Drop for DflashEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for reusable DFlash graph sync event
            unsafe {
                let _ = cu::cuEventDestroy_v2(self.0);
            }
            self.0 = core::ptr::null_mut();
        }
    }
}

struct Dflash2Graph {
    k: Kernels,
    // Drop graphs and events before `s` (which keeps the owning `CudaContext` alive).
    graphs: std::collections::HashMap<(usize, u64, u32), DflashGraphSlot>,
    ev_in: DflashEvent,
    ev_out: DflashEvent,
    s: Arc<CudaStream>,
}

fn dflash_graph_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_DFLASH_GRAPH").map(|v| v != "0").unwrap_or(true))
}

/// Build a tiny PTX module holding only `names` (cut out of the embedded common-ops PTX), so a
/// second per-context load JITs two small kernels instead of the whole ~5 MB module. `None` if an
/// entry is missing (PTX artifact older than `tllm-kernels/src/kernels/spec_k.rs`) or calls out.
fn extract_ptx_entries(ptx: &str, names: &[&str]) -> Option<String> {
    let mut out = String::new();
    for line in ptx.lines() {
        let l = line.trim_start();
        if l.starts_with(".version") || l.starts_with(".target") || l.starts_with(".address_size") {
            out.push_str(line);
            out.push('\n');
        }
    }
    for name in names {
        let head = format!(".visible .entry {name}(");
        let start = ptx.find(&head)?;
        let body = &ptx[start..];
        let end = body.find("\n}\n").map(|e| e + 3).or_else(|| body.find("\n}").map(|e| e + 2))?;
        let entry = &body[..end];
        if entry.contains("call.uni") || entry.contains("call ") {
            return None;
        }
        out.push_str(entry);
        out.push('\n');
    }
    Some(out)
}

/// On-device `DFlash2` draft-head kernels (`spec_k_pack_topk`, `spec_k_merge_walk_q8`) for one
/// CUDA context. Ported from vLLM's `CandidateSampler` / `_selector_walk_kernel`
/// (`vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py`) and sglang's `select_walk_kernel`
/// (`python/sglang/kernels/jit/csrc/speculative/dflash_select_walk.cuh`): candidates and the
/// lattice walk never leave the GPU, so a draft costs one readback instead of three host syncs.
/// `TLLM_DFLASH_DEV_WALK=0` disables it (host merge + walk).
pub struct SpecK {
    _module: Arc<cudarc::driver::CudaModule>,
    pack: cudarc::driver::CudaFunction,
    walk: cudarc::driver::CudaFunction,
}

pub fn dev_walk_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_DFLASH_DEV_WALK").map(|v| v != "0").unwrap_or(true))
}

impl SpecK {
    pub fn load(ctx: &Arc<CudaContext>) -> Option<Self> {
        if !dev_walk_enabled() {
            return None;
        }
        let src = extract_ptx_entries(crate::ptx::KERNELS_PTX, &["spec_k_pack_topk", "spec_k_merge_walk_q8"])?;
        let module = ctx
            .load_module(cudarc::nvrtc::Ptx::from_src(src))
            .map_err(|e| tracing::warn!("spec_k PTX failed to load ({e}); DFlash2 head merges on the host"))
            .ok()?;
        let pack = module.load_function("spec_k_pack_topk").ok()?;
        let walk = module.load_function("spec_k_merge_walk_q8").ok()?;
        Some(Self { _module: module, pack, walk })
    }

    /// Sorted per-row top-`top_k` (`out_ids / out_vals[r * top_k ..]`, global ids) from `split`
    /// chunk-local index lists of a `[n_rows, vocab_sh]` logits shard.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_topk(
        &self,
        s: &Arc<CudaStream>,
        out_ids: &mut CudaSlice<u32>,
        out_vals: &mut CudaSlice<f32>,
        idx: &CudaSlice<u32>,
        logits: &CudaSlice<f32>,
        n_rows: u32,
        split: u32,
        chunk: u32,
        vocab_sh: u32,
        top_k: u32,
        vocab_offset: u32,
    ) -> Result<()> {
        use cudarc::driver::PushKernelArg;
        if n_rows == 0 || split * top_k > 1024 {
            bail!("spec_k_pack_topk: bad shape rows {n_rows} split {split} top_k {top_k}");
        }
        let cfg =
            cudarc::driver::LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = s.launch_builder(&self.pack);
        lb.arg(out_ids)
            .arg(out_vals)
            .arg(idx)
            .arg(logits)
            .arg(&n_rows)
            .arg(&split)
            .arg(&chunk)
            .arg(&vocab_sh)
            .arg(&top_k)
            .arg(&vocab_offset);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer slice for DFlash
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Greedy selector walk over `n_lists` candidate lists `[n_lists, n_rows, top_k]` into
    /// `out[0..n_rows]` (see `spec_k_merge_walk_q8`).
    #[allow(clippy::too_many_arguments)]
    pub fn merge_walk(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<u32>,
        cand_ids: &CudaSlice<u32>,
        cand_vals: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        sel_prev: &CudaSlice<u8>,
        sel_next: &CudaSlice<u8>,
        anchor: u32,
        n_rows: u32,
        n_lists: u32,
        top_k: u32,
        rank: u32,
    ) -> Result<()> {
        use cudarc::driver::PushKernelArg;
        if !Self::walk_supported(n_lists as usize, top_k as usize, rank as usize) {
            bail!("spec_k_merge_walk_q8: unsupported lists {n_lists} top_k {top_k} rank {rank}");
        }
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = s.launch_builder(&self.walk);
        lb.arg(out)
            .arg(cand_ids)
            .arg(cand_vals)
            .arg(gate)
            .arg(sel_prev)
            .arg(sel_next)
            .arg(&anchor)
            .arg(&n_rows)
            .arg(&n_lists)
            .arg(&top_k)
            .arg(&rank);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer slice for DFlash
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    pub fn walk_supported(n_lists: usize, top_k: usize, rank: usize) -> bool {
        (1..=32).contains(&top_k) && n_lists >= 1 && n_lists * top_k <= 256 && rank <= 1024 && rank.is_multiple_of(32)
    }
}

/// Maximum TP ranks whose candidate lists [`Dflash2Draft`] can merge on device.
pub const DEV_WALK_MAX_LISTS: usize = 8;

/// Cached `k_write_ptrs`/`v_write_ptrs` (and, on the non-`dflash_attn` path, `kptrs`/`vptrs`)
/// identity so repeat drafts skip redundant `cuMemcpyHtoDAsync` uploads.
struct CachedKvPtrs {
    seq: tllm_core::kv::SeqId,
    blk: usize,
    ptrs: Vec<(u64, u64)>,
    read_starts: Option<Vec<usize>>,
}

/// Persistent GPU scratch + pinned host arena for [`Dflash2Draft`], eliminating all ~29
/// `cuMemAlloc` / `cuMemFree` and stream-synchronizing pageable `clone_htod` calls per draft!
struct Dflash2Workspace {
    pinned: PinnedHostArena,
    pinned_d2h: PinnedHostD2h,
    ingest_cos: CudaSlice<f32>,
    ingest_sin: CudaSlice<f32>,
    ingest_x: CudaSlice<f32>,
    ingest_fc_act: CudaSlice<u8>,
    ingest_kv_tmp: CudaSlice<f32>,
    ingest_kb: CudaSlice<f32>,
    ingest_vb: CudaSlice<f32>,
    reserve_tmp: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
    pos: CudaSlice<u32>,
    attn_meta: CudaSlice<u32>,
    write_pos: CudaSlice<u32>,
    kptrs: Vec<CudaSlice<u64>>,
    vptrs: Vec<CudaSlice<u64>>,
    k_write_ptrs: Vec<CudaSlice<u64>>,
    v_write_ptrs: Vec<CudaSlice<u64>>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    x_act: CudaSlice<u8>,
    conv: CudaSlice<f32>,
    dynb: CudaSlice<f32>,
    qkv_tmp: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kb: CudaSlice<f32>,
    vb: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    o: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    gate_dev: CudaSlice<f32>,
    prev_dev: CudaSlice<u32>,
    next_dev: CudaSlice<u32>,
    prev_vec: CudaSlice<f32>,
    next_vec: CudaSlice<f32>,
    /// Per-rank candidate lists `[DEV_WALK_MAX_LISTS, blk, top_k]` for the device walk.
    cand_ids: CudaSlice<u32>,
    cand_vals: CudaSlice<f32>,
    draft_dev: CudaSlice<u32>,
    /// Cached `k_write_ptrs`/`v_write_ptrs` identity so repeat drafts skip 10 `cuMemcpyHtoDAsync`
    /// uploads + 10 `vec!` allocs per draft.
    cached_kv_ptrs: Option<CachedKvPtrs>,
}

impl Dflash2Workspace {
    fn allocate(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        cfg: &DflashConfig,
        cap: usize,
        rank: usize,
    ) -> Result<Self> {
        let blk = cfg.block_size.max(2);
        let h = cfg.hidden;
        let hd = cfg.head_dim;
        let nq = cfg.n_q_heads;
        let nkv = cfg.n_kv_heads;
        let per = nkv * hd;
        let q_dim = nq * hd;
        let n_groups = h / cfg.conv_group.max(1);
        let dyn_w = 2 * cfg.conv_kernel * n_groups;
        let top_k = cfg.selector_top_k.max(1);
        let max_cands = blk * top_k + 4;
        let icap = DFLASH2_INGEST_CAP;
        let max_act_dim = h.max(q_dim).max(cfg.n_ff);
        let feat_w = cfg.target_layers.len() * h;
        let d2h_bytes = ((blk + 2 * max_cands) * rank.max(1) * 4).div_ceil(16) * 16 + 64;
        Ok(Self {
            pinned: PinnedHostArena::with_capacity(ctx, 4 << 20),
            pinned_d2h: PinnedHostD2h::new(ctx, d2h_bytes),
            ingest_cos: s.alloc_zeros::<f32>(icap * (hd / 2).max(1))?,
            ingest_sin: s.alloc_zeros::<f32>(icap * (hd / 2).max(1))?,
            ingest_x: s.alloc_zeros::<f32>(icap * h)?,
            ingest_fc_act: s.alloc_zeros::<u8>(blk * feat_w.div_ceil(32).max(1) * 40)?,
            ingest_kv_tmp: s.alloc_zeros::<f32>(icap * 2 * per)?,
            ingest_kb: s.alloc_zeros::<f32>(icap * per)?,
            ingest_vb: s.alloc_zeros::<f32>(icap * per)?,
            reserve_tmp: s.alloc_zeros::<f32>(cap * per)?,
            ids: s.alloc_zeros::<u32>(blk)?,
            cos: s.alloc_zeros::<f32>(blk * (hd / 2).max(1))?,
            sin: s.alloc_zeros::<f32>(blk * (hd / 2).max(1))?,
            pos: s.alloc_zeros::<u32>(blk)?,
            attn_meta: s.alloc_zeros::<u32>(blk + 1)?,
            write_pos: s.alloc_zeros::<u32>(blk)?,
            kptrs: (0..cfg.n_blocks).map(|_| Ok(s.alloc_zeros::<u64>(blk)?)).collect::<Result<Vec<_>>>()?,
            vptrs: (0..cfg.n_blocks).map(|_| Ok(s.alloc_zeros::<u64>(blk)?)).collect::<Result<Vec<_>>>()?,
            k_write_ptrs: (0..cfg.n_blocks).map(|_| Ok(s.alloc_zeros::<u64>(blk)?)).collect::<Result<Vec<_>>>()?,
            v_write_ptrs: (0..cfg.n_blocks).map(|_| Ok(s.alloc_zeros::<u64>(blk)?)).collect::<Result<Vec<_>>>()?,
            x: s.alloc_zeros::<f32>(blk * h)?,
            normed: s.alloc_zeros::<f32>(blk * h)?,
            x_act: s.alloc_zeros::<u8>(blk * max_act_dim.div_ceil(32).max(1) * 40)?,
            conv: s.alloc_zeros::<f32>(blk * h)?,
            dynb: s.alloc_zeros::<f32>(blk * dyn_w.max(1))?,
            qkv_tmp: s.alloc_zeros::<f32>(blk * (q_dim + 2 * per))?,
            q: s.alloc_zeros::<f32>(blk * q_dim)?,
            kb: s.alloc_zeros::<f32>(blk * per)?,
            vb: s.alloc_zeros::<f32>(blk * per)?,
            attn: s.alloc_zeros::<f32>(blk * q_dim)?,
            o: s.alloc_zeros::<f32>(blk * h)?,
            gate: s.alloc_zeros::<f32>(blk * cfg.n_ff)?,
            gate_up: s.alloc_zeros::<f32>(blk * 2 * cfg.n_ff)?,
            gate_dev: s.alloc_zeros::<f32>(blk * rank.max(1))?,
            prev_dev: s.alloc_zeros::<u32>(max_cands)?,
            next_dev: s.alloc_zeros::<u32>(max_cands)?,
            prev_vec: s.alloc_zeros::<f32>(max_cands * rank.max(1))?,
            next_vec: s.alloc_zeros::<f32>(max_cands * rank.max(1))?,
            cand_ids: s.alloc_zeros::<u32>(DEV_WALK_MAX_LISTS * blk * top_k)?,
            cand_vals: s.alloc_zeros::<f32>(DEV_WALK_MAX_LISTS * blk * top_k)?,
            draft_dev: s.alloc_zeros::<u32>(blk)?,
            cached_kv_ptrs: None,
        })
    }
}

/// Per-sequence draft context: K/V rows for absolute positions `base .. base + len` (per layer
/// `[cap, n_kv_heads * head_dim]`), plus room above `len` for the transient noise block.
struct DraftCtx {
    base: usize,
    len: usize,
    k: Vec<CudaSlice<f32>>,
    v: Vec<CudaSlice<f32>>,
}

/// One context's per-layer `(K, V)` buffers.
type CtxBufs = (Vec<CudaSlice<f32>>, Vec<CudaSlice<f32>>);

/// Rows of one sequence inside a fused-feature batch handed to [`Dflash2Draft::ingest`].
#[derive(Debug, Clone, Copy)]
pub struct IngestSeg {
    pub seq: tllm_core::kv::SeqId,
    /// Absolute position of the segment's first row.
    pub pos0: usize,
    /// First row of the segment in the feature batch.
    pub row0: usize,
    pub n: usize,
}

/// Top-k `(token, logit)` candidates of one block row, from the target LM head.
pub type RowCandidates = Vec<(u32, f32)>;

/// Target-LM-head callback: `(normed block rows [rows, hidden], rows, top_k)` -> per-row candidates.
pub type DraftHead<'a> = dyn FnMut(&CudaSlice<f32>, usize, usize) -> Result<Vec<RowCandidates>> + 'a;

/// Device target-LM-head callback: `(normed block rows [rows, hidden] on the draft stream, rows,
/// top_k, cand_ids, cand_vals)`. Writes each rank's top-`top_k` of block rows `1..rows` into
/// `cand_*[(rank * (rows - 1) + row) * top_k ..]` (on, or ordered before, the draft stream) and
/// returns `Some(n_ranks)`, or `None` to fall back to the host [`DraftHead`].
pub type DraftHeadDev<'a> =
    dyn FnMut(&CudaSlice<f32>, usize, usize, &mut CudaSlice<u32>, &mut CudaSlice<f32>) -> Result<Option<usize>> + 'a;

/// Internal device target-LM-head callback that also receives the drafter's pre-quantized `ActQ8`
/// rows (`Option<&CudaSlice<u8>>`) so TP ranks can broadcast 3.2x smaller `ActQ8` over PCIe and
/// skip re-quantizing on every rank.
pub(crate) type DraftHeadDevAct<'a> = dyn FnMut(
        &CudaSlice<f32>,
        Option<&CudaSlice<u8>>,
        usize,
        usize,
        &mut CudaSlice<u32>,
        &mut CudaSlice<f32>,
    ) -> Result<Option<usize>>
    + 'a;

pub struct Dflash2Draft {
    cfg: DflashConfig,
    k: Kernels,
    s: Arc<CudaStream>,
    blocks: Vec<Dflash2Block>,
    fc: QuantWeight,
    enc_output_norm: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    sel_hidden: QuantWeight,
    sel_prev: QuantWeight,
    sel_next: QuantWeight,
    ws: Dflash2Workspace,
    cap_graph: Option<Dflash2Graph>,
    spec_k: Option<SpecK>,
    ctxs: std::collections::HashMap<tllm_core::kv::SeqId, DraftCtx>,
    /// Preallocated context K/V buffer sets (`TLLM_DFLASH_SEQS`, default 8), allocated at load so
    /// the target's KV pool is sized around them.
    free: Vec<CtxBufs>,
    cap: usize,
    /// Small-`m` GEMMs for the block rows (`glim_mmvq`: split-K tensor cores / multi-row GEMV).
    mmvq: Option<crate::glimmer_tp::GlimMmvq>,
    #[allow(dead_code)]
    g: Gguf,
}

impl Dflash2Draft {
    /// Load a DFlash2 draft GGUF onto `stream` (which must belong to `ctx`). The draft's kernels run
    /// on that stream, so sharing the target's GPU-0 stream orders draft and target work for free.
    pub fn load(path: impl AsRef<std::path::Path>, ctx: &Arc<CudaContext>, stream: Arc<CudaStream>) -> Result<Self> {
        Self::load_with_opts(path, ctx, stream, true)
    }

    /// Load a DFlash2 draft GGUF onto `stream` with explicit graph-capture opt-in.
    /// Safe on contexts with `disable_event_tracking()` enabled: [`Dflash2Graph`] synchronizes
    /// across streams with explicit reusable `CU_EVENT_DISABLE_TIMING` `CUevent`s instead of
    /// `cudarc`'s `stream.join(...)`. Respects `TLLM_DFLASH_GRAPH=0`.
    pub fn load_with_opts(
        path: impl AsRef<std::path::Path>,
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        allow_graph: bool,
    ) -> Result<Self> {
        let mut k = Kernels::load(ctx)?;
        k.set_stream(stream.clone());
        let s = stream;
        let g = Gguf::open(&path)?;
        let cfg = DflashConfig::from_gguf(&g)?;
        if !g.has_tensor("selector_hidden.weight") || cfg.conv_kernel == 0 || cfg.conv_group == 0 {
            bail!("only DFlash2 drafts (conv + selector) are supported by the paged drafter");
        }
        if cfg.hidden % cfg.conv_group != 0 || cfg.block_size < 2 {
            bail!("dflash: bad conv_group {} / block_size {}", cfg.conv_group, cfg.block_size);
        }
        let qw = |name: &str| QuantWeight::load_2d(&g, &s, name, IsqMode::None);
        let f32t = |name: &str| -> Result<CudaSlice<f32>> { Ok(load_f32_vec(&g, &s, name)?.0) };
        let conv_base = |name: &str| -> Result<CudaSlice<f32>> {
            let (d, host) = load_f32_vec(&g, &s, name)?;
            let want = 2 * cfg.conv_kernel * cfg.hidden;
            if host.len() != want {
                bail!("{name}: {} floats, want 2*kernel*hidden = {want}", host.len());
            }
            Ok(d)
        };
        let mut blocks = Vec::with_capacity(cfg.n_blocks);
        for i in 0..cfg.n_blocks {
            let p = format!("blk.{i}");
            let qn = format!("{p}.attn_q.weight");
            let kn = format!("{p}.attn_k.weight");
            let vn = format!("{p}.attn_v.weight");
            let gn = format!("{p}.ffn_gate.weight");
            let un = format!("{p}.ffn_up.weight");
            let wq = qw(&qn)?;
            let wk = qw(&kn)?;
            let wv = qw(&vn)?;
            let ffn_gate = qw(&gn)?;
            let ffn_up = qw(&un)?;
            let wqkv = QuantWeight::concat_device(&s, &[&wq, &wk, &wv])?;
            let wkv = QuantWeight::concat_device(&s, &[&wk, &wv])?;
            let w_gate_up = QuantWeight::concat_device(&s, &[&ffn_gate, &ffn_up])?;
            // `TLLM_DFLASH_KEEP_SPLIT=1` keeps the split copies resident (debug / A-B only).
            let keep_split = std::env::var("TLLM_DFLASH_KEEP_SPLIT").is_ok_and(|v| v == "1");
            let wq = if wqkv.is_some() && !keep_split { None } else { Some(wq) };
            let (ffn_gate, ffn_up) =
                if w_gate_up.is_some() && !keep_split { (None, None) } else { (Some(ffn_gate), Some(ffn_up)) };
            if wq.is_none() || ffn_gate.is_none() {
                // The concat copies are queued on `s`: finish them before the split sources free.
                s.synchronize()?;
            }
            blocks.push(Dflash2Block {
                attn_norm: f32t(&format!("{p}.attn_norm.weight"))?,
                wqkv,
                wkv,
                wq,
                wk,
                wv,
                wo: qw(&format!("{p}.attn_output.weight"))?,
                q_norm: f32t(&format!("{p}.attn_q_norm.weight"))?,
                k_norm: f32t(&format!("{p}.attn_k_norm.weight"))?,
                attn_conv_base: conv_base(&format!("{p}.attn_conv_base"))?,
                attn_conv_proj: qw(&format!("{p}.attn_conv_proj.weight"))?,
                ffn_norm: f32t(&format!("{p}.ffn_norm.weight"))?,
                w_gate_up,
                ffn_gate,
                ffn_up,
                ffn_down: qw(&format!("{p}.ffn_down.weight"))?,
                ffn_conv_base: conv_base(&format!("{p}.ffn_conv_base"))?,
                ffn_conv_proj: qw(&format!("{p}.ffn_conv_proj.weight"))?,
            });
        }
        let mut fc = qw("fc.weight")?;
        if fc.n_in != cfg.target_layers.len() * cfg.hidden {
            bail!("dflash fc n_in {} != target_layers {} * hidden {}", fc.n_in, cfg.target_layers.len(), cfg.hidden);
        }
        let enc_output_norm = f32t("enc.output_norm.weight")?;
        let output_norm = f32t("output_norm.weight")?;
        let mut sel_hidden = qw("selector_hidden.weight")?;
        let sel_prev = qw("selector_predecessor.weight")?;
        let sel_next = qw("selector_successor.weight")?;
        if sel_prev.n_in != sel_hidden.n_out || sel_next.n_in != sel_hidden.n_out {
            bail!("dflash selector rank mismatch");
        }
        let cap = cfg.sliding_window as usize + 256 + cfg.block_size;
        let ws = Dflash2Workspace::allocate(ctx, &s, &cfg, cap, sel_hidden.n_out)?;
        let free_vram = ctx.mem_get_info().map(|(f, _)| f as u64).unwrap_or(16 << 30);
        let default_seqs = if free_vram >= (20 << 30) { 4usize } else { 2usize };
        let max_seqs =
            std::env::var("TLLM_DFLASH_SEQS").ok().and_then(|v| v.parse().ok()).unwrap_or(default_seqs).max(1);
        let per = cfg.n_kv_heads * cfg.head_dim;
        let mut free = Vec::with_capacity(max_seqs);
        for _ in 0..max_seqs {
            let mut kk = Vec::with_capacity(cfg.n_blocks);
            let mut vv = Vec::with_capacity(cfg.n_blocks);
            for _ in 0..cfg.n_blocks {
                kk.push(s.alloc_zeros::<f32>(cap * per)?);
                vv.push(s.alloc_zeros::<f32>(cap * per)?);
            }
            free.push((kk, vv));
        }
        let cap_graph = if allow_graph && dflash_graph_enabled() {
            let cs = ctx.new_stream()?;
            let mut ck = Kernels::load(ctx)?;
            ck.set_stream(cs.clone());
            let ev_in = DflashEvent::new_disable_timing(ctx)?;
            let ev_out = DflashEvent::new_disable_timing(ctx)?;
            Some(Dflash2Graph { k: ck, graphs: std::collections::HashMap::new(), ev_in, ev_out, s: cs })
        } else {
            None
        };
        let sel_q8 = [&sel_prev, &sel_next].iter().all(|w| w.ty == GgmlType::Q8_0);
        let spec_k = if sel_q8 && SpecK::walk_supported(1, cfg.selector_top_k, sel_hidden.n_out) {
            SpecK::load(ctx)
        } else {
            None
        };
        s.synchronize()?;
        let mmvq = crate::glimmer_tp::GlimMmvq::load(ctx)?;
        if let Some(w4k) = mmvq.as_ref().and_then(|m| m.w4k_ref()) {
            let t0 = std::time::Instant::now();
            let mut n_rep = 0usize;
            if std::env::var("TLLM_DFLASH_W4").map_or(true, |v| v != "0") {
                if fc.repack_to_w4(w4k, &s)? {
                    n_rep += 1;
                }
                for bw in &mut blocks {
                    if let Some(w) = &mut bw.wqkv {
                        if w.repack_to_w4(w4k, &s)? {
                            n_rep += 1;
                        }
                    } else if let Some(w) = &mut bw.wq {
                        if w.repack_to_w4(w4k, &s)? {
                            n_rep += 1;
                        }
                    }
                    if let Some(w) = &mut bw.wkv {
                        if w.repack_to_w4(w4k, &s)? {
                            n_rep += 1;
                        }
                    } else {
                        if bw.wk.repack_to_w4(w4k, &s)? {
                            n_rep += 1;
                        }
                        if bw.wv.repack_to_w4(w4k, &s)? {
                            n_rep += 1;
                        }
                    }
                    if bw.wo.repack_to_w4(w4k, &s)? {
                        n_rep += 1;
                    }
                    if bw.attn_conv_proj.repack_to_w4(w4k, &s)? {
                        n_rep += 1;
                    }
                    if let Some(w) = &mut bw.w_gate_up {
                        if w.repack_to_w4(w4k, &s)? {
                            n_rep += 1;
                        }
                    } else {
                        if let Some(w) = &mut bw.ffn_gate {
                            if w.repack_to_w4(w4k, &s)? {
                                n_rep += 1;
                            }
                        }
                        if let Some(w) = &mut bw.ffn_up {
                            if w.repack_to_w4(w4k, &s)? {
                                n_rep += 1;
                            }
                        }
                    }
                    if bw.ffn_down.repack_to_w4(w4k, &s)? {
                        n_rep += 1;
                    }
                    if bw.ffn_conv_proj.repack_to_w4(w4k, &s)? {
                        n_rep += 1;
                    }
                }
                if sel_hidden.repack_to_w4(w4k, &s)? {
                    n_rep += 1;
                }
                s.synchronize()?;
                if n_rep > 0 {
                    tracing::info!(
                        repacked = n_rep,
                        ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                        "DFlash2: canonical TLLM-W4/Compact-U8/W8 repack complete"
                    );
                }
            }
        }
        Ok(Self {
            mmvq,
            cfg,
            k,
            s,
            blocks,
            fc,
            enc_output_norm,
            output_norm,
            sel_hidden,
            sel_prev,
            sel_next,
            ws,
            cap_graph,
            spec_k,
            ctxs: std::collections::HashMap::new(),
            free,
            cap,
            g,
        })
    }

    pub fn config(&self) -> &DflashConfig {
        &self.cfg
    }

    /// True when the on-device candidate merge + selector walk ([`SpecK`]) is available.
    pub fn has_dev_walk(&self) -> bool {
        self.spec_k.is_some()
    }

    /// Replace the target-layer taps (test hook for layer-cut targets).
    pub fn set_target_layers(&mut self, tl: Vec<usize>) {
        assert_eq!(tl.len(), self.cfg.target_layers.len());
        self.cfg.target_layers = tl;
    }

    /// Width of one fused feature row (`target_layers.len() * hidden`).
    pub fn feat_width(&self) -> usize {
        self.cfg.target_layers.len() * self.cfg.hidden
    }

    fn per(&self) -> usize {
        self.cfg.n_kv_heads * self.cfg.head_dim
    }

    /// Forget `seq`'s context.
    pub fn release(&mut self, seq: tllm_core::kv::SeqId) {
        if let Some(c) = self.ctxs.remove(&seq) {
            self.free.push((c.k, c.v));
        }
    }

    /// Drop context rows at positions `>= keep_len` (draft rejection rollback).
    pub fn truncate(&mut self, seq: tllm_core::kv::SeqId, keep_len: usize) {
        if let Some(c) = self.ctxs.get_mut(&seq) {
            if keep_len < c.base {
                c.len = 0;
                c.base = keep_len;
            } else {
                c.len = c.len.min(keep_len - c.base);
            }
        }
    }

    /// Context length `seq` currently holds (`base + len` = first position not ingested).
    pub fn ctx_end(&self, seq: tllm_core::kv::SeqId) -> Option<usize> {
        self.ctxs.get(&seq).map(|c| c.base + c.len)
    }

    /// Make room for `extra` more rows above `len`, keeping the newest `sliding_window - 1` rows.
    fn reserve(
        s: &Arc<CudaStream>,
        reserve_tmp: &mut CudaSlice<f32>,
        c: &mut DraftCtx,
        cap: usize,
        per: usize,
        win: usize,
        extra: usize,
    ) -> Result<()> {
        if c.len + extra <= cap {
            return Ok(());
        }
        let keep = c.len.min(win.saturating_sub(1)).min(cap.saturating_sub(extra));
        let drop = c.len - keep;
        if keep > 0 {
            let n = keep * per;
            for buf in c.k.iter_mut().chain(c.v.iter_mut()) {
                s.memcpy_dtod(&buf.slice(drop * per..c.len * per), &mut reserve_tmp.slice_mut(0..n))?;
                s.memcpy_dtod(&reserve_tmp.slice(0..n), &mut buf.slice_mut(0..n))?;
            }
        }
        c.base += drop;
        c.len = keep;
        Ok(())
    }

    /// Project fused target features `feats[m, feat_width]` (rows of possibly several sequences,
    /// see [`IngestSeg`]) into the draft context caches. Runs asynchronously on the draft stream
    /// with ZERO `cuMemAlloc` / `cuStreamSynchronize`!
    pub fn ingest(&mut self, feats: &CudaSlice<f32>, m: usize, segs: &[IngestSeg]) -> Result<()> {
        if m == 0 || segs.is_empty() {
            return Ok(());
        }
        let c = self.cfg.clone();
        let (h, hd, nkv) = (c.hidden, c.head_dim, c.n_kv_heads);
        let per = self.per();
        let win = c.sliding_window as usize;
        let mut dst: Vec<(tllm_core::kv::SeqId, usize, usize, usize)> = Vec::with_capacity(segs.len());
        let cap = self.cap;
        let s = self.s.clone();
        for sg in segs {
            let skip = sg.n.saturating_sub(win);
            let (pos0, row0, n) = (sg.pos0 + skip, sg.row0 + skip, sg.n - skip);
            if n == 0 {
                continue;
            }
            if !self.ctxs.contains_key(&sg.seq) {
                let Some((kk, vv)) = self.free.pop() else { continue };
                self.ctxs.insert(sg.seq, DraftCtx { base: 0, len: 0, k: kk, v: vv });
            }
            let ctx = self.ctxs.get_mut(&sg.seq).unwrap();
            if pos0 < ctx.base || pos0 > ctx.base + ctx.len {
                ctx.base = pos0;
                ctx.len = 0;
            } else {
                ctx.len = pos0 - ctx.base;
            }
            Self::reserve(&s, &mut self.ws.reserve_tmp, ctx, cap, per, win, n + c.block_size)?;
            let at = ctx.len;
            ctx.len += n;
            dst.push((sg.seq, row0, at, n));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let k = &self.k;
        let mu = m as u32;
        let mut positions = vec![0u32; m];
        for sg in segs {
            for r in 0..sg.n {
                positions[sg.row0 + r] = (sg.pos0 + r) as u32;
            }
        }
        let (cos, sin) = rope_neox_tables_at(&positions, hd, c.rope_base, None);
        let mv = self.mmvq.as_ref();
        if m <= DFLASH2_INGEST_CAP {
            let ws = &mut self.ws;
            ws.pinned.upload_async(&s, &cos, &mut ws.ingest_cos.slice_mut(0..cos.len()))?;
            ws.pinned.upload_async(&s, &sin, &mut ws.ingest_sin.slice_mut(0..sin.len()))?;
            let blk_cap = c.block_size.max(2);
            let fw = self.fc.n_in;
            let fc_act = if m <= blk_cap && fw.is_multiple_of(32) && self.fc.uses_dp4a() {
                k.quantize_act_q8(&mut ws.ingest_fc_act, feats, mu * (fw as u32 / 32))?;
                Some(&ws.ingest_fc_act)
            } else {
                None
            };
            qmm(k, mv, &self.fc, &mut ws.ingest_x, feats, fc_act, mu)?;
            let any_kv_dp4a = self.blocks.iter().any(|bw| match &bw.wkv {
                Some(wkv) => wkv.uses_dp4a(),
                None => bw.wk.uses_dp4a() || bw.wv.uses_dp4a(),
            });
            let all_kv_v4 = self.blocks.iter().all(|bw| match &bw.wkv {
                Some(wkv) => matches!(wkv.ty, GgmlType::Q8_0 | GgmlType::MXFP4),
                None => {
                    matches!(bw.wk.ty, GgmlType::Q8_0 | GgmlType::MXFP4)
                        && matches!(bw.wv.ty, GgmlType::Q8_0 | GgmlType::MXFP4)
                }
            });
            let act_in = if m <= blk_cap && h.is_multiple_of(32) && any_kv_dp4a {
                if all_kv_v4 {
                    // Safe to skip writing normalized f32 back to `ingest_x` only when every KV
                    // projection consumes `x_act` directly for `m = 1..=16` (`Q8_0`/`MXFP4`).
                    k.rms_norm_quantize_q8(
                        &mut ws.x_act,
                        None,
                        &ws.ingest_x,
                        &self.enc_output_norm,
                        c.eps,
                        mu,
                        h as u32,
                    )?;
                } else {
                    k.rms_norm_inplace(&mut ws.ingest_x, &self.enc_output_norm, c.eps, mu, h as u32)?;
                    k.quantize_act_q8(&mut ws.x_act, &ws.ingest_x, mu * (h as u32 / 32))?;
                }
                Some(&ws.x_act)
            } else {
                k.rms_norm_inplace(&mut ws.ingest_x, &self.enc_output_norm, c.eps, mu, h as u32)?;
                None
            };
            for (il, bw) in self.blocks.iter().enumerate() {
                if let Some(wkv) = &bw.wkv {
                    qmm(k, mv, wkv, &mut ws.ingest_kv_tmp, &ws.ingest_x, act_in, mu)?;
                    k.split2_rows(&mut ws.ingest_kb, &mut ws.ingest_vb, &ws.ingest_kv_tmp, mu, per as u32, per as u32)?;
                } else {
                    qmm(k, mv, &bw.wk, &mut ws.ingest_kb, &ws.ingest_x, act_in, mu)?;
                    qmm(k, mv, &bw.wv, &mut ws.ingest_vb, &ws.ingest_x, act_in, mu)?;
                }
                k.rms_norm_inplace(&mut ws.ingest_kb, &bw.k_norm, c.eps, mu * nkv as u32, hd as u32)?;
                if c.rope_layers[il] {
                    k.rope_neox(&mut ws.ingest_kb, &ws.ingest_cos, &ws.ingest_sin, mu, nkv as u32, hd as u32)?;
                }
                for &(seq, src, at, n) in &dst {
                    let Some(ctx) = self.ctxs.get_mut(&seq) else {
                        continue;
                    };
                    s.memcpy_dtod(
                        &ws.ingest_kb.slice(src * per..(src + n) * per),
                        &mut ctx.k[il].slice_mut(at * per..(at + n) * per),
                    )?;
                    s.memcpy_dtod(
                        &ws.ingest_vb.slice(src * per..(src + n) * per),
                        &mut ctx.v[il].slice_mut(at * per..(at + n) * per),
                    )?;
                }
            }
            return Ok(());
        }
        let (cos, sin) = (s.clone_htod(&cos)?, s.clone_htod(&sin)?);
        let mut x = s.alloc_zeros::<f32>(m * h)?;
        qmm(k, self.mmvq.as_ref(), &self.fc, &mut x, feats, None, mu)?;
        k.rms_norm_inplace(&mut x, &self.enc_output_norm, c.eps, mu, h as u32)?;
        let mut kb = s.alloc_zeros::<f32>(m * per)?;
        let mut vb = s.alloc_zeros::<f32>(m * per)?;
        for (il, bw) in self.blocks.iter().enumerate() {
            qmm(k, self.mmvq.as_ref(), &bw.wk, &mut kb, &x, None, mu)?;
            qmm(k, self.mmvq.as_ref(), &bw.wv, &mut vb, &x, None, mu)?;
            k.rms_norm_inplace(&mut kb, &bw.k_norm, c.eps, mu * nkv as u32, hd as u32)?;
            if c.rope_layers[il] {
                k.rope_neox(&mut kb, &cos, &sin, mu, nkv as u32, hd as u32)?;
            }
            for &(seq, src, at, n) in &dst {
                let Some(ctx) = self.ctxs.get_mut(&seq) else {
                    continue;
                };
                s.memcpy_dtod(
                    &kb.slice(src * per..(src + n) * per),
                    &mut ctx.k[il].slice_mut(at * per..(at + n) * per),
                )?;
                s.memcpy_dtod(
                    &vb.slice(src * per..(src + n) * per),
                    &mut ctx.v[il].slice_mut(at * per..(at + n) * per),
                )?;
            }
        }
        Ok(())
    }

    /// Denoise `[anchor, <mask> * n_draft]` at positions `anchor_pos ..` over `seq`'s context and
    /// walk the selector lattice with ZERO `cuMemAlloc` and ZERO pageable host stalls!
    pub fn draft(
        &mut self,
        seq: tllm_core::kv::SeqId,
        anchor: u32,
        anchor_pos: usize,
        n_draft: usize,
        embd: &QuantWeight,
        head: &mut DraftHead<'_>,
    ) -> Result<Vec<u32>> {
        self.draft_dev(seq, anchor, anchor_pos, n_draft, embd, head, None)
    }

    /// [`Self::draft`] with an optional device head: when it takes the rows, the candidate merge
    /// and the selector walk run on the GPU (`spec_k_merge_walk_q8`) and the draft costs a single
    /// `n_draft`-token readback.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_dev(
        &mut self,
        seq: tllm_core::kv::SeqId,
        anchor: u32,
        anchor_pos: usize,
        n_draft: usize,
        embd: &QuantWeight,
        head: &mut DraftHead<'_>,
        head_dev: Option<&mut DraftHeadDev<'_>>,
    ) -> Result<Vec<u32>> {
        Ok(self.draft_dev_tracked(seq, anchor, anchor_pos, n_draft, embd, head, head_dev)?.0)
    }

    /// [`Self::draft_dev`] returning `(tokens, steady)`, where `steady` is `true` when the forward
    /// ran at steady state (replayed a captured CUDA graph, or graphs are off / bucket disabled)
    /// and `false` on a one-time eager warm-up or graph-capture step.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_dev_tracked(
        &mut self,
        seq: tllm_core::kv::SeqId,
        anchor: u32,
        anchor_pos: usize,
        n_draft: usize,
        embd: &QuantWeight,
        head: &mut DraftHead<'_>,
        head_dev: Option<&mut DraftHeadDev<'_>>,
    ) -> Result<(Vec<u32>, bool)> {
        if let Some(hd) = head_dev {
            let mut wrap = |normed: &CudaSlice<f32>,
                            _act: Option<&CudaSlice<u8>>,
                            rows: usize,
                            top_k: usize,
                            ci: &mut CudaSlice<u32>,
                            cv: &mut CudaSlice<f32>| hd(normed, rows, top_k, ci, cv);
            self.draft_dev_tracked_act(seq, anchor, anchor_pos, n_draft, embd, head, Some(&mut wrap))
        } else {
            self.draft_dev_tracked_act(seq, anchor, anchor_pos, n_draft, embd, head, None)
        }
    }

    /// [`Self::draft_dev_tracked`] with pre-quantized `ActQ8` passed to the device LM head.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_dev_tracked_act(
        &mut self,
        seq: tllm_core::kv::SeqId,
        anchor: u32,
        anchor_pos: usize,
        n_draft: usize,
        embd: &QuantWeight,
        head: &mut DraftHead<'_>,
        head_dev: Option<&mut DraftHeadDevAct<'_>>,
    ) -> Result<(Vec<u32>, bool)> {
        let prof = dflash_prof();
        let t_start = std::time::Instant::now();
        let c = self.cfg.clone();
        let n_draft = n_draft.min(c.block_size - 1);
        if n_draft == 0 {
            return Ok((vec![], true));
        }
        let per = self.per();
        let win = c.sliding_window as usize;
        let cap = self.cap;
        let s = self.s.clone();
        let blk = n_draft + 1;
        {
            let Some(ctx) = self.ctxs.get_mut(&seq) else {
                return Ok((vec![], true));
            };
            if anchor_pos < ctx.base {
                return Ok((vec![], true));
            }
            ctx.len = ctx.len.min(anchor_pos - ctx.base);
            if ctx.len == 0 {
                return Ok((vec![], true));
            }
            Self::reserve(&s, &mut self.ws.reserve_tmp, ctx, cap, per, win, blk)?;
        }
        let ctx_len = self.ctxs[&seq].len;
        let (h, hd, nq, nkv) = (c.hidden, c.head_dim, c.n_q_heads, c.n_kv_heads);
        let q_dim = nq * hd;
        let (m, hu) = (blk as u32, h as u32);
        let causal_attn16 = std::env::var("TLLM_DFLASH_CAUSAL_ATTN16").is_ok_and(|v| v == "1");
        let use_dflash_attn = (!c.causal
            || (causal_attn16 && self.mmvq.as_ref().is_some_and(|mv| mv.has_dflash_attn16())))
            && self.mmvq.as_ref().is_some_and(|mv| mv.has_dflash_attn())
            && nq == nkv * 4
            && hd == 128
            && blk <= 16
            && dflash_attn_enabled();

        let mut ids = vec![c.mask_token_id; blk];
        ids[0] = anchor;
        let positions: Vec<u32> = (0..blk).map(|i| (anchor_pos + i) as u32).collect();
        let (cos, sin) = rope_neox_tables_at(&positions, hd, c.rope_base, None);
        let kv_n = ctx_len + blk;
        let starts: Vec<usize> = (0..blk).map(|i| (ctx_len + i).saturating_sub(win.saturating_sub(1))).collect();
        let write_pos_h: Vec<u32> = (0..blk).map(|i| (ctx_len + i) as u32).collect();

        let ws = &mut self.ws;
        ws.pinned.upload_async(&s, &ids, &mut ws.ids.slice_mut(0..blk))?;
        ws.pinned.upload_async(&s, &cos, &mut ws.cos.slice_mut(0..cos.len()))?;
        ws.pinned.upload_async(&s, &sin, &mut ws.sin.slice_mut(0..sin.len()))?;
        ws.pinned.upload_async(&s, &write_pos_h, &mut ws.write_pos.slice_mut(0..blk))?;
        if use_dflash_attn {
            let mut meta_h = [0u32; 17];
            meta_h[0] = kv_n as u32;
            for (i, &st) in starts.iter().enumerate() {
                meta_h[1 + i] = st as u32;
            }
            ws.pinned.upload_async(&s, &meta_h[..blk + 1], &mut ws.attn_meta.slice_mut(0..blk + 1))?;
            let ctx = self.ctxs.get(&seq).expect("checked");
            let nb = self.blocks.len();
            let mut same =
                ws.cached_kv_ptrs.as_ref().is_some_and(|c| c.seq == seq && c.blk == blk && c.ptrs.len() == nb);
            if same {
                let cp = &ws.cached_kv_ptrs.as_ref().unwrap().ptrs;
                for il in 0..nb {
                    let (kp, _gk) = ctx.k[il].device_ptr(&s);
                    let (vp, _gv) = ctx.v[il].device_ptr(&s);
                    if cp[il] != (kp, vp) {
                        same = false;
                        break;
                    }
                }
            }
            if !same {
                let mut ptrs = Vec::with_capacity(nb);
                let mut kw = [0u64; 16];
                let mut vw = [0u64; 16];
                for il in 0..nb {
                    let (kp, _gk) = ctx.k[il].device_ptr(&s);
                    let (vp, _gv) = ctx.v[il].device_ptr(&s);
                    ptrs.push((kp, vp));
                    kw[..blk].fill(kp);
                    vw[..blk].fill(vp);
                    ws.pinned.upload_async(&s, &kw[..blk], &mut ws.k_write_ptrs[il].slice_mut(0..blk))?;
                    ws.pinned.upload_async(&s, &vw[..blk], &mut ws.v_write_ptrs[il].slice_mut(0..blk))?;
                }
                ws.cached_kv_ptrs = Some(CachedKvPtrs { seq, blk, ptrs, read_starts: None });
            }
        } else {
            let pos_h: Vec<u32> = starts
                .iter()
                .enumerate()
                .map(|(i, &st)| {
                    let end = if c.causal { ctx_len + i } else { kv_n - 1 };
                    (end - st) as u32
                })
                .collect();
            ws.pinned.upload_async(&s, &pos_h, &mut ws.pos.slice_mut(0..blk))?;
            let ctx = self.ctxs.get(&seq).expect("checked");
            let nb = self.blocks.len();
            let mut write_same =
                ws.cached_kv_ptrs.as_ref().is_some_and(|c| c.seq == seq && c.blk == blk && c.ptrs.len() == nb);
            if write_same {
                let cp = &ws.cached_kv_ptrs.as_ref().unwrap().ptrs;
                for il in 0..nb {
                    let (kp, _gk) = ctx.k[il].device_ptr(&s);
                    let (vp, _gv) = ctx.v[il].device_ptr(&s);
                    if cp[il] != (kp, vp) {
                        write_same = false;
                        break;
                    }
                }
            }
            let read_same = write_same
                && ws.cached_kv_ptrs.as_ref().is_some_and(|c| c.read_starts.as_deref() == Some(starts.as_slice()));
            if !write_same || !read_same {
                let mut ptrs = if !write_same { Vec::with_capacity(nb) } else { Vec::new() };
                for il in 0..nb {
                    let (kp, _gk) = ctx.k[il].device_ptr(&s);
                    let (vp, _gv) = ctx.v[il].device_ptr(&s);
                    if !write_same {
                        ptrs.push((kp, vp));
                        let kw = vec![kp; blk];
                        let vw = vec![vp; blk];
                        ws.pinned.upload_async(&s, &kw, &mut ws.k_write_ptrs[il].slice_mut(0..blk))?;
                        ws.pinned.upload_async(&s, &vw, &mut ws.v_write_ptrs[il].slice_mut(0..blk))?;
                    }
                    if !read_same {
                        let kv: Vec<u64> = starts.iter().map(|&st| kp + (st * per * 4) as u64).collect();
                        let vv: Vec<u64> = starts.iter().map(|&st| vp + (st * per * 4) as u64).collect();
                        ws.pinned.upload_async(&s, &kv, &mut ws.kptrs[il].slice_mut(0..blk))?;
                        ws.pinned.upload_async(&s, &vv, &mut ws.vptrs[il].slice_mut(0..blk))?;
                    }
                }
                if !write_same {
                    ws.cached_kv_ptrs = Some(CachedKvPtrs { seq, blk, ptrs, read_starts: Some(starts) });
                } else if let Some(c) = ws.cached_kv_ptrs.as_mut() {
                    c.read_starts = Some(starts);
                }
            }
        }

        let scale = 1.0 / (hd as f32).sqrt();
        let (kern, grp, bu) = (c.conv_kernel as u32, c.conv_group as u32, blk as u32);
        let h_q8 = h.is_multiple_of(32);
        let q_q8 = q_dim.is_multiple_of(32);
        let ff_q8 = c.n_ff.is_multiple_of(32);
        let blocks = &self.blocks;
        let output_norm = &self.output_norm;
        let sel_hidden = &self.sel_hidden;
        let mv = self.mmvq.as_ref();

        let eff_kv = kv_n.min(win) as u32;
        let split_bucket = if use_dflash_attn {
            mv.map_or(0, |m| m.dflash_attn16_n_splits(blk as u32, nkv as u32, Some(eff_kv)))
        } else {
            0
        };
        let mv_fused = mv.filter(|m| m.has_fused());
        let use_attn16_q8 = use_dflash_attn
            && q_q8
            && mv.is_some_and(|m| m.has_dflash_attn16())
            && blocks.iter().all(|bw| matches!(bw.wo.ty, GgmlType::Q8_0 | GgmlType::MXFP4));

        let run_forward = |kk: &Kernels, ws: &mut Dflash2Workspace| -> Result<()> {
            embd.gather(kk, &mut ws.x, &ws.ids, m)?;
            let mut pre_normed_act = false;
            for (il, bw) in blocks.iter().enumerate() {
                let act_norm = if pre_normed_act {
                    Some(&ws.x_act)
                } else if h_q8 && bw.attn_conv_proj.uses_dp4a() {
                    kk.rms_norm_quantize_q8(&mut ws.x_act, Some(&mut ws.normed), &ws.x, &bw.attn_norm, c.eps, m, hu)?;
                    Some(&ws.x_act)
                } else {
                    kk.rms_norm(&mut ws.normed, &ws.x, &bw.attn_norm, c.eps, m, hu)?;
                    None
                };
                qmm(kk, mv, &bw.attn_conv_proj, &mut ws.dynb, &ws.normed, act_norm, m)?;
                let qkv_dp4a = match &bw.wqkv {
                    Some(w) => w.uses_dp4a(),
                    None => bw.wq.as_ref().is_some_and(|w| w.uses_dp4a()) || bw.wk.uses_dp4a() || bw.wv.uses_dp4a(),
                };
                let qkv_v4_only = match &bw.wqkv {
                    Some(w) => matches!(w.ty, GgmlType::Q8_0 | GgmlType::MXFP4),
                    None => {
                        bw.wq.as_ref().is_some_and(|w| matches!(w.ty, GgmlType::Q8_0 | GgmlType::MXFP4))
                            && matches!(bw.wk.ty, GgmlType::Q8_0 | GgmlType::MXFP4)
                            && matches!(bw.wv.ty, GgmlType::Q8_0 | GgmlType::MXFP4)
                    }
                };
                let act_conv = if h_q8 && qkv_dp4a {
                    if let Some(mf) = mv_fused {
                        let y_opt = if qkv_v4_only { None } else { Some(&mut ws.conv) };
                        mf.dflash2_conv_quant_q8(
                            kk.stream(),
                            &mut ws.x_act,
                            y_opt,
                            &ws.normed,
                            &ws.dynb,
                            &bw.attn_conv_base,
                            m,
                            hu,
                            bu,
                            kern,
                            grp,
                        )?;
                    } else {
                        kk.dflash2_conv(
                            &mut ws.conv,
                            &ws.normed,
                            &ws.dynb,
                            &bw.attn_conv_base,
                            m,
                            hu,
                            bu,
                            kern,
                            grp,
                            0,
                        )?;
                        kk.quantize_act_q8(&mut ws.x_act, &ws.conv, m * (hu / 32))?;
                    }
                    Some(&ws.x_act)
                } else {
                    kk.dflash2_conv(&mut ws.conv, &ws.normed, &ws.dynb, &bw.attn_conv_base, m, hu, bu, kern, grp, 0)?;
                    None
                };
                if let Some(wqkv) = &bw.wqkv {
                    qmm(kk, mv, wqkv, &mut ws.qkv_tmp, &ws.conv, act_conv, m)?;
                    if hd == 128 {
                        if let Some(mf) = mv_fused {
                            mf.qkvg_split_norm_rope(
                                kk.stream(),
                                &mut ws.q,
                                &mut ws.kb,
                                &mut ws.vb,
                                None,
                                &ws.qkv_tmp,
                                &bw.q_norm,
                                &bw.k_norm,
                                &ws.cos,
                                &ws.sin,
                                c.eps,
                                m,
                                nq as u32,
                                nkv as u32,
                                if c.rope_layers[il] { 2 } else { 0 }, // NEOX RoPE (0 = NoPE layer)
                            )?;
                        } else {
                            kk.split3_rows(
                                &mut ws.q,
                                &mut ws.kb,
                                &mut ws.vb,
                                &ws.qkv_tmp,
                                m,
                                q_dim as u32,
                                per as u32,
                                per as u32,
                            )?;
                            kk.rms_norm_inplace(&mut ws.q, &bw.q_norm, c.eps, m * nq as u32, hd as u32)?;
                            kk.rms_norm_inplace(&mut ws.kb, &bw.k_norm, c.eps, m * nkv as u32, hd as u32)?;
                            if c.rope_layers[il] {
                                kk.rope_neox(&mut ws.q, &ws.cos, &ws.sin, m, nq as u32, hd as u32)?;
                                kk.rope_neox(&mut ws.kb, &ws.cos, &ws.sin, m, nkv as u32, hd as u32)?;
                            }
                        }
                    } else {
                        kk.split3_rows(
                            &mut ws.q,
                            &mut ws.kb,
                            &mut ws.vb,
                            &ws.qkv_tmp,
                            m,
                            q_dim as u32,
                            per as u32,
                            per as u32,
                        )?;
                        kk.rms_norm_inplace(&mut ws.q, &bw.q_norm, c.eps, m * nq as u32, hd as u32)?;
                        kk.rms_norm_inplace(&mut ws.kb, &bw.k_norm, c.eps, m * nkv as u32, hd as u32)?;
                        if c.rope_layers[il] {
                            kk.rope_neox(&mut ws.q, &ws.cos, &ws.sin, m, nq as u32, hd as u32)?;
                            kk.rope_neox(&mut ws.kb, &ws.cos, &ws.sin, m, nkv as u32, hd as u32)?;
                        }
                    }
                } else {
                    qmm(kk, mv, bw.wq.as_ref().context("dflash: split wq dropped")?, &mut ws.q, &ws.conv, act_conv, m)?;
                    qmm(kk, mv, &bw.wk, &mut ws.kb, &ws.conv, act_conv, m)?;
                    qmm(kk, mv, &bw.wv, &mut ws.vb, &ws.conv, act_conv, m)?;
                    kk.rms_norm_inplace(&mut ws.q, &bw.q_norm, c.eps, m * nq as u32, hd as u32)?;
                    kk.rms_norm_inplace(&mut ws.kb, &bw.k_norm, c.eps, m * nkv as u32, hd as u32)?;
                    if c.rope_layers[il] {
                        kk.rope_neox(&mut ws.q, &ws.cos, &ws.sin, m, nq as u32, hd as u32)?;
                        kk.rope_neox(&mut ws.kb, &ws.cos, &ws.sin, m, nkv as u32, hd as u32)?;
                    }
                }
                kk.kv_append_batched(
                    &ws.k_write_ptrs[il],
                    &ws.v_write_ptrs[il],
                    &ws.kb,
                    &ws.vb,
                    &ws.write_pos,
                    m,
                    per as u32,
                )?;
                let act_attn = if use_attn16_q8 {
                    mv.expect("checked").dflash_attn_opt_causal_kv(
                        kk.stream(),
                        None,
                        Some(&mut ws.x_act),
                        &ws.q,
                        &ws.k_write_ptrs[il],
                        &ws.v_write_ptrs[il],
                        &ws.attn_meta,
                        m,
                        nkv as u32,
                        scale,
                        c.causal,
                        Some(eff_kv),
                    )?;
                    Some(&ws.x_act)
                } else {
                    if use_dflash_attn {
                        mv.expect("checked").dflash_attn_opt_causal_kv(
                            kk.stream(),
                            Some(&mut ws.attn),
                            None,
                            &ws.q,
                            &ws.k_write_ptrs[il],
                            &ws.v_write_ptrs[il],
                            &ws.attn_meta,
                            m,
                            nkv as u32,
                            scale,
                            c.causal,
                            Some(eff_kv),
                        )?;
                    } else {
                        kk.attn_decode_batched(
                            &mut ws.attn,
                            &ws.q,
                            &ws.kptrs[il],
                            &ws.vptrs[il],
                            &ws.pos,
                            m,
                            nq as u32,
                            nkv as u32,
                            hd as u32,
                            scale,
                            0,
                        )?;
                    }
                    if q_q8 && bw.wo.uses_dp4a() {
                        kk.quantize_act_q8(&mut ws.x_act, &ws.attn, m * (q_dim as u32 / 32))?;
                        Some(&ws.x_act)
                    } else {
                        None
                    }
                };
                qmm(kk, mv, &bw.wo, &mut ws.o, &ws.attn, act_attn, m)?;

                let act_fnorm = if let Some(mf) = mv_fused.filter(|_| h_q8 && bw.ffn_conv_proj.uses_dp4a()) {
                    mf.dflash2_conv_add_rms_norm_quant_q8(
                        kk.stream(),
                        Some(&mut ws.x_act),
                        Some(&mut ws.normed),
                        &mut ws.x,
                        &ws.o,
                        &ws.dynb,
                        &bw.attn_conv_base,
                        &bw.ffn_norm,
                        c.eps,
                        m,
                        hu,
                        bu,
                        kern,
                        grp,
                    )?;
                    Some(&ws.x_act)
                } else {
                    kk.dflash2_conv(&mut ws.conv, &ws.o, &ws.dynb, &bw.attn_conv_base, m, hu, bu, kern, grp, 1)?;
                    kk.add_assign(&mut ws.x, &ws.conv, m * hu)?;
                    if h_q8 && bw.ffn_conv_proj.uses_dp4a() {
                        kk.rms_norm_quantize_q8(
                            &mut ws.x_act,
                            Some(&mut ws.normed),
                            &ws.x,
                            &bw.ffn_norm,
                            c.eps,
                            m,
                            hu,
                        )?;
                        Some(&ws.x_act)
                    } else {
                        kk.rms_norm(&mut ws.normed, &ws.x, &bw.ffn_norm, c.eps, m, hu)?;
                        None
                    }
                };
                qmm(kk, mv, &bw.ffn_conv_proj, &mut ws.dynb, &ws.normed, act_fnorm, m)?;
                let wgu_dp4a = match &bw.w_gate_up {
                    Some(w) => w.uses_dp4a(),
                    None => {
                        bw.ffn_gate.as_ref().is_some_and(|w| w.uses_dp4a())
                            || bw.ffn_up.as_ref().is_some_and(|w| w.uses_dp4a())
                    }
                };
                let wgu_v4_only = match &bw.w_gate_up {
                    Some(w) => matches!(w.ty, GgmlType::Q8_0 | GgmlType::MXFP4),
                    None => {
                        bw.ffn_gate.as_ref().is_some_and(|w| matches!(w.ty, GgmlType::Q8_0 | GgmlType::MXFP4))
                            && bw.ffn_up.as_ref().is_some_and(|w| matches!(w.ty, GgmlType::Q8_0 | GgmlType::MXFP4))
                    }
                };
                let act_fconv = if h_q8 && wgu_dp4a {
                    if let Some(mf) = mv_fused {
                        let y_opt = if wgu_v4_only { None } else { Some(&mut ws.conv) };
                        mf.dflash2_conv_quant_q8(
                            kk.stream(),
                            &mut ws.x_act,
                            y_opt,
                            &ws.normed,
                            &ws.dynb,
                            &bw.ffn_conv_base,
                            m,
                            hu,
                            bu,
                            kern,
                            grp,
                        )?;
                    } else {
                        kk.dflash2_conv(
                            &mut ws.conv,
                            &ws.normed,
                            &ws.dynb,
                            &bw.ffn_conv_base,
                            m,
                            hu,
                            bu,
                            kern,
                            grp,
                            0,
                        )?;
                        kk.quantize_act_q8(&mut ws.x_act, &ws.conv, m * (hu / 32))?;
                    }
                    Some(&ws.x_act)
                } else {
                    kk.dflash2_conv(&mut ws.conv, &ws.normed, &ws.dynb, &bw.ffn_conv_base, m, hu, bu, kern, grp, 0)?;
                    None
                };
                let down_dp4a = ff_q8 && bw.ffn_down.uses_dp4a();
                if let Some(w_gu) = &bw.w_gate_up {
                    qmm(kk, mv, w_gu, &mut ws.gate_up, &ws.conv, act_fconv, m)?;
                    if down_dp4a {
                        let out_f32 = if matches!(bw.ffn_down.ty, GgmlType::Q8_0 | GgmlType::MXFP4) {
                            None
                        } else {
                            Some(&mut ws.gate)
                        };
                        kk.gated_mlp_split_quant_q8(&mut ws.x_act, out_f32, &ws.gate_up, m, c.n_ff as u32, 0, 0.0)?;
                        qmm(kk, mv, &bw.ffn_down, &mut ws.o, &ws.gate, Some(&ws.x_act), m)?;
                    } else {
                        kk.gated_mlp_split(&mut ws.gate, &ws.gate_up, m, c.n_ff as u32, 0, 0.0)?;
                        qmm(kk, mv, &bw.ffn_down, &mut ws.o, &ws.gate, None, m)?;
                    }
                } else {
                    let (fg, fu) = (
                        bw.ffn_gate.as_ref().context("dflash: split ffn_gate dropped")?,
                        bw.ffn_up.as_ref().context("dflash: split ffn_up dropped")?,
                    );
                    qmm(kk, mv, fg, &mut ws.gate, &ws.conv, act_fconv, m)?;
                    qmm(kk, mv, fu, &mut ws.gate_up, &ws.conv, act_fconv, m)?;
                    let ni = m * c.n_ff as u32;
                    kk.silu_inplace(&mut ws.gate, ni)?;
                    kk.mul_assign(&mut ws.gate, &ws.gate_up, ni)?;
                    let act_dn = if down_dp4a {
                        kk.quantize_act_q8(&mut ws.x_act, &ws.gate, m * (c.n_ff as u32 / 32))?;
                        Some(&ws.x_act)
                    } else {
                        None
                    };
                    qmm(kk, mv, &bw.ffn_down, &mut ws.o, &ws.gate, act_dn, m)?;
                }
                let next_norm = if il + 1 < blocks.len() {
                    if blocks[il + 1].attn_conv_proj.uses_dp4a() {
                        Some(&blocks[il + 1].attn_norm)
                    } else {
                        None
                    }
                } else if sel_hidden.uses_dp4a() {
                    Some(output_norm)
                } else {
                    None
                };
                if let (Some(mf), Some(nw)) = (mv_fused.filter(|_| h_q8), next_norm) {
                    mf.dflash2_conv_add_rms_norm_quant_q8(
                        kk.stream(),
                        Some(&mut ws.x_act),
                        Some(&mut ws.normed),
                        &mut ws.x,
                        &ws.o,
                        &ws.dynb,
                        &bw.ffn_conv_base,
                        nw,
                        c.eps,
                        m,
                        hu,
                        bu,
                        kern,
                        grp,
                    )?;
                    pre_normed_act = true;
                } else {
                    kk.dflash2_conv(&mut ws.conv, &ws.o, &ws.dynb, &bw.ffn_conv_base, m, hu, bu, kern, grp, 1)?;
                    kk.add_assign(&mut ws.x, &ws.conv, m * hu)?;
                    pre_normed_act = false;
                }
            }
            let act_out = if pre_normed_act {
                Some(&ws.x_act)
            } else if h_q8 && sel_hidden.uses_dp4a() {
                kk.rms_norm_quantize_q8(&mut ws.x_act, Some(&mut ws.normed), &ws.x, output_norm, c.eps, m, hu)?;
                Some(&ws.x_act)
            } else {
                kk.rms_norm(&mut ws.normed, &ws.x, output_norm, c.eps, m, hu)?;
                None
            };
            qmm(kk, mv, sel_hidden, &mut ws.gate_dev, &ws.normed, act_out, m)?;
            Ok(())
        };

        let embd_ptr = {
            let (p, _g) = embd.bytes.device_ptr(&s);
            p
        };
        let gkey = (blk, embd_ptr, split_bucket);
        let mut ran_graph = false;
        let mut steady = true;
        let mut graph_err: Option<anyhow::Error> = None;
        let mut cap_opt = self.cap_graph.take();
        if let Some(cg) = cap_opt.as_mut() {
            let slot = cg.graphs.remove(&gkey);
            match slot {
                Some(DflashGraphSlot::Captured(sg)) => {
                    let res = (|| -> Result<()> {
                        cg.ev_in.record(&s)?;
                        cg.ev_in.wait_on(&cg.s)?;
                        sg.0.launch()?;
                        cg.ev_out.record(&cg.s)?;
                        cg.ev_out.wait_on(&s)?;
                        Ok(())
                    })();
                    cg.graphs.insert(gkey, DflashGraphSlot::Captured(sg));
                    if let Err(e) = res {
                        graph_err = Some(e);
                    } else {
                        ran_graph = true;
                    }
                }
                Some(DflashGraphSlot::Warmed) => {
                    steady = false;
                    let sync_in = cg.ev_in.record(&s).and_then(|()| cg.ev_in.wait_on(&cg.s));
                    if let Err(e) = sync_in {
                        tracing::warn!(
                            blk,
                            err = ?e,
                            "DFlash2 draft graph ev_in sync failed; bucket disabled"
                        );
                        cg.graphs.insert(gkey, DflashGraphSlot::Disabled);
                    } else if cg.s.begin_capture(cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).is_ok() {
                        let r = run_forward(&cg.k, ws);
                        let g = cg.s.end_capture(cu::CUgraphInstantiate_flags(0));
                        match (r, g) {
                            (Ok(()), Ok(Some(g))) => {
                                let launch_res = (|| -> Result<()> {
                                    g.launch()?;
                                    cg.ev_out.record(&cg.s)?;
                                    cg.ev_out.wait_on(&s)?;
                                    Ok(())
                                })();
                                cg.graphs.insert(gkey, DflashGraphSlot::Captured(SendDflashGraph(g)));
                                if let Err(e) = launch_res {
                                    graph_err = Some(e);
                                } else {
                                    ran_graph = true;
                                }
                            }
                            (r, g) => {
                                tracing::warn!(
                                    blk,
                                    forward = ?r.err(),
                                    capture = ?g.err(),
                                    "DFlash2 draft graph capture failed; bucket disabled"
                                );
                                cg.graphs.insert(gkey, DflashGraphSlot::Disabled);
                            }
                        }
                    } else {
                        cg.graphs.insert(gkey, DflashGraphSlot::Disabled);
                    }
                }
                Some(DflashGraphSlot::Disabled) => {
                    cg.graphs.insert(gkey, DflashGraphSlot::Disabled);
                }
                None => {
                    steady = false;
                    cg.graphs.insert(gkey, DflashGraphSlot::Warmed);
                }
            }
        }
        self.cap_graph = cap_opt;
        if let Some(e) = graph_err {
            return Err(e);
        }
        if !ran_graph {
            run_forward(&self.k, ws)?;
        }

        let t_fwd = if prof {
            s.synchronize()?;
            t_start.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        let rank = self.sel_hidden.n_out;
        let use_pinned_d2h = ws.pinned_d2h.is_available();
        let out_act_opt = (h_q8 && sel_hidden.uses_dp4a()).then_some(&ws.x_act);
        if let (Some(sk), Some(hd)) = (self.spec_k.as_ref(), head_dev) {
            let top_k = c.selector_top_k;
            if let Some(n_lists) = hd(&ws.normed, out_act_opt, blk, top_k, &mut ws.cand_ids, &mut ws.cand_vals)? {
                sk.merge_walk(
                    &s,
                    &mut ws.draft_dev,
                    &ws.cand_ids,
                    &ws.cand_vals,
                    &ws.gate_dev,
                    &self.sel_prev.bytes,
                    &self.sel_next.bytes,
                    anchor,
                    n_draft as u32,
                    n_lists as u32,
                    top_k as u32,
                    rank as u32,
                )?;
                let mut out = vec![0u32; n_draft];
                if use_pinned_d2h {
                    ws.pinned_d2h.copy_from_slice_async(&s, &ws.draft_dev, 0, n_draft, 0)?;
                    s.synchronize()?;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer slice for DFlash
                    out.copy_from_slice(unsafe { ws.pinned_d2h.slice::<u32>(0, n_draft) });
                } else {
                    s.memcpy_dtoh(&ws.draft_dev.slice(0..n_draft), &mut out)?;
                }
                if prof {
                    let t_all = t_start.elapsed().as_secs_f64() * 1e3;
                    tracing::info!(
                        "dflash-prof ctx {ctx_len} blk {blk}: forward {t_fwd:.2} ms, head+walk (device) {:.2} ms, total {t_all:.2} ms",
                        t_all - t_fwd
                    );
                }
                return Ok((out, steady));
            }
        }
        let gate_len = (blk - 1) * rank;
        let gate_byte_off = 0usize;
        // Start async D2H of `gate_dev[1..blk]` BEFORE `head()` so it overlaps with the TP LM head!
        if use_pinned_d2h {
            ws.pinned_d2h.copy_from_slice_async(&s, &ws.gate_dev, rank, gate_len, gate_byte_off)?;
        }

        let cands = head(&ws.normed, blk, c.selector_top_k)?;
        let t_head = t_start.elapsed().as_secs_f64() * 1e3;
        if cands.len() != blk {
            bail!("dflash head returned {} rows, want {blk}", cands.len());
        }
        let top_k = c.selector_top_k;
        let mut prev_ids = vec![anchor];
        let mut next_ids = Vec::with_capacity((blk - 1) * top_k);
        for row in cands.iter().skip(1) {
            if row.len() != top_k {
                bail!("dflash head returned {} candidates, want {top_k}", row.len());
            }
            for &(t, _) in row {
                next_ids.push(t);
            }
        }
        prev_ids.extend_from_slice(&next_ids[..(blk - 2) * top_k]);
        let np = prev_ids.len();
        let nn = next_ids.len();
        ws.pinned.upload_async(&s, &prev_ids, &mut ws.prev_dev.slice_mut(0..np))?;
        ws.pinned.upload_async(&s, &next_ids, &mut ws.next_dev.slice_mut(0..nn))?;
        self.sel_prev.gather(&self.k, &mut ws.prev_vec, &ws.prev_dev, np as u32)?;
        self.sel_next.gather(&self.k, &mut ws.next_vec, &ws.next_dev, nn as u32)?;

        let mut gate_fallback = Vec::new();
        let mut prev_fallback = Vec::new();
        let mut next_fallback = Vec::new();
        let (gate_h, prev_h, next_h): (&[f32], &[f32], &[f32]) = if use_pinned_d2h {
            let prev_byte_off = gate_byte_off + gate_len * 4;
            let next_byte_off = prev_byte_off + np * rank * 4;
            ws.pinned_d2h.copy_from_slice_async(&s, &ws.prev_vec, 0, np * rank, prev_byte_off)?;
            ws.pinned_d2h.copy_from_slice_async(&s, &ws.next_vec, 0, nn * rank, next_byte_off)?;
            s.synchronize()?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, kernel launch, or device buffer slice for DFlash
            unsafe {
                (
                    ws.pinned_d2h.slice::<f32>(gate_byte_off, gate_len),
                    ws.pinned_d2h.slice::<f32>(prev_byte_off, np * rank),
                    ws.pinned_d2h.slice::<f32>(next_byte_off, nn * rank),
                )
            }
        } else {
            gate_fallback.resize(gate_len, 0.0f32);
            prev_fallback.resize(np * rank, 0.0f32);
            next_fallback.resize(nn * rank, 0.0f32);
            s.memcpy_dtoh(&ws.gate_dev.slice(rank..blk * rank), &mut gate_fallback)?;
            s.memcpy_dtoh(&ws.prev_vec.slice(0..np * rank), &mut prev_fallback)?;
            s.memcpy_dtoh(&ws.next_vec.slice(0..nn * rank), &mut next_fallback)?;
            (&gate_fallback, &prev_fallback, &next_fallback)
        };

        // Greedy lattice walk (llama.cpp DFlash2 driver): row i scores candidate k against the
        // chosen predecessor p: unary_i[k] + succ(cand_i[k]) . (pred(p) * gate_i).
        let mut out = Vec::with_capacity(n_draft);
        let mut pred_off = 0usize; // row offset into prev_h of the chosen predecessor
        for i in 1..blk {
            let g_row = &gate_h[(i - 1) * rank..i * rank];
            let p_row = &prev_h[pred_off * rank..(pred_off + 1) * rank];
            let mut best = (0usize, f32::NEG_INFINITY);
            for (kk, &(_, unary)) in cands[i].iter().enumerate() {
                let nrow = (i - 1) * top_k + kk;
                let n_row = &next_h[nrow * rank..(nrow + 1) * rank];
                let mut sc = 0.0f32;
                for r in 0..rank {
                    sc += n_row[r] * p_row[r] * g_row[r];
                }
                let sc = sc + unary;
                if sc > best.1 {
                    best = (kk, sc);
                }
            }
            out.push(cands[i][best.0].0);
            // The chosen candidate of row i is prev row 1 + (i - 1) * top_k + best.
            pred_off = 1 + (i - 1) * top_k + best.0;
        }
        if prof {
            let t_all = t_start.elapsed().as_secs_f64() * 1e3;
            tracing::info!(
                "dflash-prof ctx {ctx_len} blk {blk}: forward {t_fwd:.2} ms, head {:.2} ms, selector {:.2} ms, total {t_all:.2} ms",
                t_head - t_fwd,
                t_all - t_head
            );
        }
        Ok((out, steady))
    }
}

/// `TLLM_DFLASH_ATTN=0`: fall back to legacy `attn_decode_batched` instead of coalesced `dflash_attn`.
fn dflash_attn_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_DFLASH_ATTN").map(|v| v != "0").unwrap_or(true))
}

/// `TLLM_DFLASH_PROF=1`: synchronize and log per-phase draft timings on every draft.
fn dflash_prof() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_DFLASH_PROF").is_ok_and(|v| v == "1"))
}

#[cfg(test)]
mod tests {
    use super::extract_ptx_entries;

    #[test]
    fn extracts_standalone_entries_and_rejects_calls() {
        let ptx = ".version 7.0\n.target sm_75\n.address_size 64\n\n.func helper()\n{\n\tret;\n}\n\
                   .visible .entry a(\n\t.param .u32 a_param_0\n)\n{\n\tret;\n}\n\
                   .visible .entry b(\n)\n{\n\tcall.uni helper, ();\n\tret;\n}\n";
        let out = extract_ptx_entries(ptx, &["a"]).expect("a is standalone");
        assert!(out.starts_with(".version 7.0\n.target sm_75\n.address_size 64\n"));
        assert!(out.contains(".visible .entry a(") && !out.contains("helper") && !out.contains("entry b"));
        assert!(extract_ptx_entries(ptx, &["b"]).is_none());
        assert!(extract_ptx_entries(ptx, &["missing"]).is_none());
    }

    #[test]
    fn embedded_ptx_has_standalone_spec_k_entries() {
        // Holds once the PTX artifact is regenerated with `tllm-kernels/src/kernels/spec_k.rs`.
        if crate::ptx::KERNELS_PTX.contains(".entry spec_k_merge_walk_q8(") {
            assert!(
                extract_ptx_entries(crate::ptx::KERNELS_PTX, &["spec_k_pack_topk", "spec_k_merge_walk_q8"]).is_some()
            );
        }
    }
}
