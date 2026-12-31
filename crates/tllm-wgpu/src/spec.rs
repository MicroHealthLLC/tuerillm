//! Desktop Mode speculative decoding drafters (`DFlash-2` block-diffusion, `DFlash-1` EAGLE-3
//! chain, and standalone small draft GGUF models) for [`crate::WgpuBackend`] and
//! [`crate::CpuGgufBackend`].
//!
//! Speculative decoding is 100% lossless: the drafter proposes `K` candidate tokens cheaply, the
//! main model verifies `[anchor, cand_0, ..., cand_{K-1}]` in ONE batched `K + 1` forward pass
//! (`Backend::verify_draft`, streaming weights once for all `K + 1` tokens), and rejected suffixes
//! are rolled back via `truncate_seq`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use tllm_core::engine::{Backend, ForwardItem};
use tllm_core::kv::SeqId;
use tllm_core::ops::{dequant_gguf_row, rms_norm, silu};
use tllm_gguf::{GgmlType, Gguf};

use crate::backend::WgpuAccel;
use crate::cpu::{matmul_cpu_mt, ComputeAccel, CpuGgufBackend, CpuOnlyAccel, DesktopModelConfig, TieredBudget};
use crate::shaders::{has_wgsl_matvec, upload_packed_weight};

/// Configuration parsed from a `general.architecture == "dflash"` GGUF drafter.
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
    pub sliding_window: usize,
    pub target_layers: Vec<usize>,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub conv_kernel: usize,
    pub conv_group: usize,
}

impl DflashConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        if g.architecture() != Some("dflash") {
            bail!("not a dflash GGUF (general.architecture = {:?})", g.architecture());
        }
        let u = |k: &str| g.arch_key(k).and_then(|v| v.as_u64());
        let f = |k: &str| g.arch_key(k).and_then(|v| v.as_f64());
        let target_layers = match g.arch_key("target_layers") {
            Some(tllm_gguf::Value::Array(a)) => a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect(),
            _ => vec![2, 14, 26, 38, 50],
        };
        Ok(Self {
            hidden: u("embedding_length").context("dflash embedding_length")? as usize,
            n_blocks: u("block_count").context("dflash block_count")? as usize,
            n_q_heads: u("attention.head_count").context("dflash head_count")? as usize,
            n_kv_heads: u("attention.head_count_kv").context("dflash head_count_kv")? as usize,
            head_dim: u("attention.key_length").context("dflash key_length")? as usize,
            n_ff: u("feed_forward_length").context("dflash feed_forward_length")? as usize,
            rope_base: f("rope.freq_base").unwrap_or(500_000.0),
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            sliding_window: u("attention.sliding_window").unwrap_or(2048) as usize,
            target_layers,
            selector_rank: u("selector_rank").unwrap_or(256) as usize,
            selector_top_k: u("selector_top_k").unwrap_or(16) as usize,
            block_size: u("block_size").unwrap_or(16) as usize,
            mask_token_id: g.get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u64()).unwrap_or(201_818) as u32,
            conv_kernel: u("conv_kernel_size").unwrap_or(0) as usize,
            conv_group: u("conv_group_size").unwrap_or(0) as usize,
        })
    }
}

struct DraftWeight {
    ty: GgmlType,
    n_in: usize,
    n_out: usize,
    row_bytes: usize,
    host: Vec<u8>,
    gpu: Option<wgpu::Buffer>,
}

impl DraftWeight {
    fn load(g: &Gguf, name: &str, accel: Option<&WgpuAccel>) -> Result<Self> {
        let t = g.tensor(name).with_context(|| format!("dflash missing tensor {name}"))?;
        let n_in = *t.dims.first().context("0-d dflash weight")? as usize;
        let n_out = t.dims.get(1).copied().unwrap_or(1) as usize;
        let row_bytes = t.ty.bytes_for(n_in as u64);
        let bytes = g.tensor_bytes(t)?;
        let gpu = accel.and_then(|a| {
            if a.enabled && has_wgsl_matvec(t.ty) && (bytes.len() as u64) <= a.max_single_buf {
                Some(upload_packed_weight(&a.device, name, bytes))
            } else {
                None
            }
        });
        Ok(Self { ty: t.ty, n_in, n_out, row_bytes, host: bytes.to_vec(), gpu })
    }

    fn matmul(&self, accel: Option<&WgpuAccel>, x: &[f32], n_rows: usize, n_threads: usize) -> Result<Vec<f32>> {
        if let (Some(a), Some(buf)) = (accel, self.gpu.as_ref()) {
            if a.enabled {
                let x_b = (n_rows * self.n_in * 4) as u64;
                let o_b = (n_rows * self.n_out * 4) as u64;
                if x_b <= a.max_single_buf && o_b <= a.max_single_buf {
                    return a
                        .pipelines
                        .matmul_packed(&a.device, &a.queue, self.ty, buf, x, self.n_in, self.n_out, n_rows);
                }
            }
        }
        matmul_cpu_mt(self.ty, &self.host, self.n_in, self.n_out, self.row_bytes, x, n_rows, n_threads)
    }

    fn gather_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        let s = row * self.row_bytes;
        let e = s + self.row_bytes;
        if e > self.host.len() {
            bail!("dflash gather_row {row} out of bounds");
        }
        dequant_gguf_row(self.ty, &self.host[s..e], out)
    }
}

fn load_f32_tensor(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("dflash missing {name}"))?;
    let n = t.n_elements() as usize;
    let mut out = vec![0.0f32; n];
    dequant_gguf_row(t.ty, g.tensor_bytes(t)?, &mut out)?;
    Ok(out)
}

struct DflashBlock {
    attn_norm: Vec<f32>,
    wq: DraftWeight,
    wk: DraftWeight,
    wv: DraftWeight,
    wo: DraftWeight,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    attn_conv_base: Vec<f32>,
    attn_conv_proj: Option<DraftWeight>,
    ffn_norm: Vec<f32>,
    ffn_gate: DraftWeight,
    ffn_up: DraftWeight,
    ffn_down: DraftWeight,
    ffn_conv_base: Vec<f32>,
    ffn_conv_proj: Option<DraftWeight>,
}

struct DflashSelector {
    hidden_proj: DraftWeight,
    pred_embd: DraftWeight,
    succ_embd: DraftWeight,
    rank: usize,
    top_k: usize,
}

struct DflashSeqCtx {
    base: usize,
    len: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Most recent fused hidden state row (for DFlash1 chain fallback).
    last_fused: Vec<f32>,
    last_pos: usize,
}

/// Pure-Rust DFlash / DFlash-2 speculative drafter (Muse-Glimmer EAGLE-3 / block-diffusion).
pub struct DflashDrafter {
    cfg: DflashConfig,
    is_dflash2: bool,
    blocks: Vec<DflashBlock>,
    fc: DraftWeight,
    enc_output_norm: Vec<f32>,
    output_norm: Vec<f32>,
    selector: Option<DflashSelector>,
    seqs: HashMap<SeqId, DflashSeqCtx>,
    n_threads: usize,
}

impl DflashDrafter {
    pub(crate) fn load(path: &Path, target_cfg: &DesktopModelConfig, accel: Option<&WgpuAccel>) -> Result<Self> {
        let g = Gguf::open(path).with_context(|| format!("open dflash GGUF {}", path.display()))?;
        let cfg = DflashConfig::from_gguf(&g)?;
        if cfg.hidden != target_cfg.hidden {
            bail!("dflash hidden {} != target hidden {}", cfg.hidden, target_cfg.hidden);
        }
        let mut blocks = Vec::with_capacity(cfg.n_blocks);
        for i in 0..cfg.n_blocks {
            let p = format!("blk.{i}");
            let attn_conv_proj = g
                .has_tensor(&format!("{p}.attn_conv_proj.weight"))
                .then(|| DraftWeight::load(&g, &format!("{p}.attn_conv_proj.weight"), accel))
                .transpose()?;
            let ffn_conv_proj = g
                .has_tensor(&format!("{p}.ffn_conv_proj.weight"))
                .then(|| DraftWeight::load(&g, &format!("{p}.ffn_conv_proj.weight"), accel))
                .transpose()?;
            blocks.push(DflashBlock {
                attn_norm: load_f32_tensor(&g, &format!("{p}.attn_norm.weight"))?,
                wq: DraftWeight::load(&g, &format!("{p}.attn_q.weight"), accel)?,
                wk: DraftWeight::load(&g, &format!("{p}.attn_k.weight"), accel)?,
                wv: DraftWeight::load(&g, &format!("{p}.attn_v.weight"), accel)?,
                wo: DraftWeight::load(&g, &format!("{p}.attn_output.weight"), accel)?,
                q_norm: load_f32_tensor(&g, &format!("{p}.attn_q_norm.weight"))?,
                k_norm: load_f32_tensor(&g, &format!("{p}.attn_k_norm.weight"))?,
                attn_conv_base: load_f32_tensor(&g, &format!("{p}.attn_conv_base"))?,
                attn_conv_proj,
                ffn_norm: load_f32_tensor(&g, &format!("{p}.ffn_norm.weight"))?,
                ffn_gate: DraftWeight::load(&g, &format!("{p}.ffn_gate.weight"), accel)?,
                ffn_up: DraftWeight::load(&g, &format!("{p}.ffn_up.weight"), accel)?,
                ffn_down: DraftWeight::load(&g, &format!("{p}.ffn_down.weight"), accel)?,
                ffn_conv_base: load_f32_tensor(&g, &format!("{p}.ffn_conv_base"))?,
                ffn_conv_proj,
            });
        }
        let fc = DraftWeight::load(&g, "fc.weight", accel)?;
        if fc.n_in != cfg.target_layers.len() * cfg.hidden {
            bail!(
                "dflash fc.weight n_in {} != target_layers({}) * hidden({})",
                fc.n_in,
                cfg.target_layers.len(),
                cfg.hidden
            );
        }
        let enc_output_norm = load_f32_tensor(&g, "enc.output_norm.weight")?;
        let output_norm = load_f32_tensor(&g, "output_norm.weight")?;
        let selector = if g.has_tensor("selector_hidden.weight")
            && g.has_tensor("selector_predecessor.weight")
            && g.has_tensor("selector_successor.weight")
        {
            let hidden_proj = DraftWeight::load(&g, "selector_hidden.weight", accel)?;
            let rank = hidden_proj.n_out;
            Some(DflashSelector {
                hidden_proj,
                pred_embd: DraftWeight::load(&g, "selector_predecessor.weight", None)?,
                succ_embd: DraftWeight::load(&g, "selector_successor.weight", None)?,
                rank,
                top_k: cfg.selector_top_k.clamp(2, 32),
            })
        } else {
            None
        };
        let is_dflash2 = cfg.conv_kernel > 0
            && cfg.conv_group > 0
            && blocks.iter().all(|b| b.attn_conv_proj.is_some() && b.ffn_conv_proj.is_some());
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        Ok(Self {
            cfg,
            is_dflash2,
            blocks,
            fc,
            enc_output_norm,
            output_norm,
            selector,
            seqs: HashMap::new(),
            n_threads,
        })
    }

    pub fn target_layers(&self) -> &[usize] {
        &self.cfg.target_layers
    }

    fn rope_tables(&self, positions: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let half = self.cfg.head_dim / 2;
        let mut cos = vec![0.0f32; positions.len() * half];
        let mut sin = vec![0.0f32; positions.len() * half];
        for (ti, &pos) in positions.iter().enumerate() {
            for k in 0..half {
                let freq = 1.0 / self.cfg.rope_base.powf((2 * k) as f64 / self.cfg.head_dim as f64);
                let ang = (pos as f64) * freq;
                cos[ti * half + k] = ang.cos() as f32;
                sin[ti * half + k] = ang.sin() as f32;
            }
        }
        (cos, sin)
    }

    fn apply_rope_neox(head_dim: usize, data: &mut [f32], cos: &[f32], sin: &[f32], n_tokens: usize, n_heads: usize) {
        let hd = head_dim;
        let half = hd / 2;
        for t in 0..n_tokens {
            let c_row = &cos[t * half..(t + 1) * half];
            let s_row = &sin[t * half..(t + 1) * half];
            for h in 0..n_heads {
                let base = (t * n_heads + h) * hd;
                for k in 0..half {
                    let x0 = data[base + k];
                    let x1 = data[base + k + half];
                    let c = c_row[k];
                    let s = s_row[k];
                    data[base + k] = x0 * c - x1 * s;
                    data[base + k + half] = x0 * s + x1 * c;
                }
            }
        }
    }

    /// Ingest target hidden taps `[m, target_layers.len() * hidden]` for positions `start_pos..start_pos + m`.
    pub(crate) fn ingest_hidden(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        m: usize,
        taps: &[f32],
        accel: Option<&WgpuAccel>,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let c = &self.cfg;
        let fw = c.target_layers.len() * c.hidden;
        if taps.len() < m * fw {
            bail!("dflash ingest taps {} < {}", taps.len(), m * fw);
        }
        let win = c.sliding_window.max(1);
        let skip = m.saturating_sub(win);
        let (pos0, row0, n) = (start_pos + skip, skip, m - skip);
        let h = c.hidden;
        let per = c.n_kv_heads * c.head_dim;

        // Fuse via `fc` + `enc_output_norm`.
        let mut fused = self.fc.matmul(accel, &taps[row0 * fw..(row0 + n) * fw], n, self.n_threads)?;
        for r in 0..n {
            rms_norm(&mut fused[r * h..(r + 1) * h], &self.enc_output_norm, c.eps);
        }

        let positions: Vec<usize> = (0..n).map(|i| pos0 + i).collect();
        let (cos, sin) = self.rope_tables(&positions);

        let ctx = self.seqs.entry(seq).or_insert_with(|| DflashSeqCtx {
            base: pos0,
            len: 0,
            k: vec![Vec::new(); c.n_blocks],
            v: vec![Vec::new(); c.n_blocks],
            last_fused: Vec::new(),
            last_pos: 0,
        });
        ctx.last_fused = taps[(m - 1) * fw..m * fw].to_vec();
        ctx.last_pos = start_pos + m - 1;

        if !self.is_dflash2 {
            return Ok(());
        }

        if pos0 < ctx.base || pos0 > ctx.base + ctx.len {
            ctx.base = pos0;
            ctx.len = 0;
            for b in 0..c.n_blocks {
                ctx.k[b].clear();
                ctx.v[b].clear();
            }
        } else {
            ctx.len = pos0 - ctx.base;
            for b in 0..c.n_blocks {
                ctx.k[b].truncate(ctx.len * per);
                ctx.v[b].truncate(ctx.len * per);
            }
        }

        // Project context K/V into every draft block's sliding-window cache.
        for (il, bw) in self.blocks.iter().enumerate() {
            let mut kb = bw.wk.matmul(accel, &fused, n, self.n_threads)?;
            let vb = bw.wv.matmul(accel, &fused, n, self.n_threads)?;
            for r in 0..(n * c.n_kv_heads) {
                rms_norm(&mut kb[r * c.head_dim..(r + 1) * c.head_dim], &bw.k_norm, c.eps);
            }
            Self::apply_rope_neox(c.head_dim, &mut kb, &cos, &sin, n, c.n_kv_heads);
            ctx.k[il].extend_from_slice(&kb);
            ctx.v[il].extend_from_slice(&vb);
        }
        ctx.len += n;

        // Trim to the last `win` positions.
        if ctx.len > win {
            let drop_n = ctx.len - win;
            for b in 0..c.n_blocks {
                ctx.k[b].drain(0..drop_n * per);
                ctx.v[b].drain(0..drop_n * per);
            }
            ctx.base += drop_n;
            ctx.len -= drop_n;
        }
        Ok(())
    }

    pub fn truncate(&mut self, seq: SeqId, keep_len: usize) {
        if let Some(ctx) = self.seqs.get_mut(&seq) {
            let per = self.cfg.n_kv_heads * self.cfg.head_dim;
            if keep_len < ctx.base {
                ctx.len = 0;
                ctx.base = keep_len;
            } else {
                ctx.len = ctx.len.min(keep_len - ctx.base);
            }
            for b in 0..self.cfg.n_blocks {
                ctx.k[b].truncate(ctx.len * per);
                ctx.v[b].truncate(ctx.len * per);
            }
        }
    }

    pub fn release(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    fn dflash2_conv(&self, x: &[f32], dynamic: &[f32], base: &[f32], m: usize, side: usize) -> Vec<f32> {
        let h = self.cfg.hidden;
        let kern = self.cfg.conv_kernel;
        let grp = self.cfg.conv_group;
        let n_groups = h / grp;
        let mut y = vec![0.0f32; m * h];
        for t in 0..m {
            let dyn_row = &dynamic[t * 2 * kern * n_groups + side * kern * n_groups..];
            let base_side = &base[side * kern * h..];
            for c in 0..h {
                let g = c / grp;
                let mut acc = 0.0f32;
                let max_tap = kern.min(t + 1);
                for tap in 0..max_tap {
                    let w = dyn_row[tap * n_groups + g] + base_side[tap * h + c];
                    acc += w * x[(t - tap) * h + c];
                }
                y[t * h + c] = acc;
            }
        }
        y
    }

    /// Propose up to `max_draft` candidate tokens using the ingested target hidden context and
    /// target embeddings / LM head.
    pub(crate) fn propose(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        max_draft: usize,
        target: &CpuGgufBackend,
        accel: &dyn ComputeAccel,
        wgpu_accel: Option<&WgpuAccel>,
    ) -> Result<Vec<u32>> {
        if tokens.is_empty() || max_draft == 0 {
            return Ok(vec![]);
        }
        let n_draft = max_draft.min(self.cfg.block_size.saturating_sub(1));
        if n_draft == 0 {
            return Ok(vec![]);
        }
        let anchor = *tokens.last().unwrap();
        let anchor_pos = tokens.len() - 1;
        if !self.is_dflash2 {
            return self.propose_chain(seq, anchor, anchor_pos, n_draft, target, accel, wgpu_accel);
        }
        let Some(ctx) = self.seqs.get(&seq) else {
            return Ok(vec![]);
        };
        if anchor_pos < ctx.base {
            return Ok(vec![]);
        }
        let ctx_len = ctx.len.min(anchor_pos - ctx.base);
        if ctx_len == 0 {
            return Ok(vec![]);
        }

        let c = &self.cfg;
        let blk = n_draft + 1;
        let (h, hd, nq, nkv) = (c.hidden, c.head_dim, c.n_q_heads, c.n_kv_heads);
        let q_dim = nq * hd;
        let per = nkv * hd;
        let gqa_group = (nq / nkv.max(1)).max(1);
        let scale = 1.0 / (hd as f32).sqrt();
        let win = c.sliding_window.max(1);

        let mut ids = vec![c.mask_token_id; blk];
        ids[0] = anchor;
        let mut x = target.gather_raw_embeddings(&ids)?;
        let positions: Vec<usize> = (0..blk).map(|i| anchor_pos + i).collect();
        let (cos, sin) = self.rope_tables(&positions);

        let kv_n = ctx_len + blk;
        for (il, bw) in self.blocks.iter().enumerate() {
            // Attention sub-block with DFlash2 dynamic grouped conv (side 0 = pre, side 1 = post).
            let mut normed = x.clone();
            for r in 0..blk {
                rms_norm(&mut normed[r * h..(r + 1) * h], &bw.attn_norm, c.eps);
            }
            let dyn_a = bw.attn_conv_proj.as_ref().unwrap().matmul(wgpu_accel, &normed, blk, self.n_threads)?;
            let conv_in = self.dflash2_conv(&normed, &dyn_a, &bw.attn_conv_base, blk, 0);

            let mut q = bw.wq.matmul(wgpu_accel, &conv_in, blk, self.n_threads)?;
            let mut kb = bw.wk.matmul(wgpu_accel, &conv_in, blk, self.n_threads)?;
            let vb = bw.wv.matmul(wgpu_accel, &conv_in, blk, self.n_threads)?;
            for r in 0..(blk * nq) {
                rms_norm(&mut q[r * hd..(r + 1) * hd], &bw.q_norm, c.eps);
            }
            for r in 0..(blk * nkv) {
                rms_norm(&mut kb[r * hd..(r + 1) * hd], &bw.k_norm, c.eps);
            }
            Self::apply_rope_neox(hd, &mut q, &cos, &sin, blk, nq);
            Self::apply_rope_neox(hd, &mut kb, &cos, &sin, blk, nkv);

            // Non-causal attention over [context (0..ctx_len), block (ctx_len..kv_n)] within sliding window.
            let ctx = &self.seqs[&seq];
            let mut k_all = Vec::with_capacity(kv_n * per);
            let mut v_all = Vec::with_capacity(kv_n * per);
            k_all.extend_from_slice(&ctx.k[il][..ctx_len * per]);
            k_all.extend_from_slice(&kb);
            v_all.extend_from_slice(&ctx.v[il][..ctx_len * per]);
            v_all.extend_from_slice(&vb);

            let mut attn_out = vec![0.0f32; blk * q_dim];
            for ti in 0..blk {
                let k_start = (ctx_len + ti).saturating_sub(win.saturating_sub(1));
                let span = kv_n - k_start;
                let mut scores = vec![0.0f32; span];
                for qh in 0..nq {
                    let kvh = (qh / gqa_group).min(nkv - 1);
                    let qv = &q[(ti * nq + qh) * hd..(ti * nq + qh + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for (si, kp) in (k_start..kv_n).enumerate() {
                        let kv = &k_all[(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
                        let dot: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum();
                        let sc = dot * scale;
                        scores[si] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum_e += *s;
                    }
                    let inv = 1.0 / sum_e.max(1e-12);
                    let dst = &mut attn_out[(ti * nq + qh) * hd..(ti * nq + qh + 1) * hd];
                    for (si, kp) in (k_start..kv_n).enumerate() {
                        let p = scores[si] * inv;
                        let vv = &v_all[(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
                        for d in 0..hd {
                            dst[d] += p * vv[d];
                        }
                    }
                }
            }
            let o = bw.wo.matmul(wgpu_accel, &attn_out, blk, self.n_threads)?;
            let o_conv = self.dflash2_conv(&o, &dyn_a, &bw.attn_conv_base, blk, 1);
            for (xv, &ov) in x.iter_mut().zip(&o_conv) {
                *xv += ov;
            }

            // FFN sub-block with DFlash2 dynamic grouped conv.
            let mut fnorm = x.clone();
            for r in 0..blk {
                rms_norm(&mut fnorm[r * h..(r + 1) * h], &bw.ffn_norm, c.eps);
            }
            let dyn_f = bw.ffn_conv_proj.as_ref().unwrap().matmul(wgpu_accel, &fnorm, blk, self.n_threads)?;
            let f_in = self.dflash2_conv(&fnorm, &dyn_f, &bw.ffn_conv_base, blk, 0);
            let fg = bw.ffn_gate.matmul(wgpu_accel, &f_in, blk, self.n_threads)?;
            let fu = bw.ffn_up.matmul(wgpu_accel, &f_in, blk, self.n_threads)?;
            let fm: Vec<f32> = fg.iter().zip(&fu).map(|(&g, &u)| silu(g) * u).collect();
            let fo = bw.ffn_down.matmul(wgpu_accel, &fm, blk, self.n_threads)?;
            let fo_conv = self.dflash2_conv(&fo, &dyn_f, &bw.ffn_conv_base, blk, 1);
            for (xv, &ov) in x.iter_mut().zip(&fo_conv) {
                *xv += ov;
            }
        }

        // Draft rows are positions `1..blk` (skipping the anchor at row 0).
        let mut draft_h = x[h..blk * h].to_vec();
        for r in 0..n_draft {
            rms_norm(&mut draft_h[r * h..(r + 1) * h], &self.output_norm, c.eps);
        }
        let vocab = target.config().vocab;
        let flat_logits = target.lm_head_raw(accel, &draft_h, n_draft)?;

        // Greedy selection (with the DFlash-2 selector lattice walk, as llama.cpp `build_dflash2_selector` + the
        // `draft_dflash2` walk): position `r` has `top_k` candidates (the top-k of its logits); the score of
        // candidate `j` after predecessor `p` is `logit[j] + sum_k z[k] * pred[p][k] * succ[j][k]` with
        // `z = selector_hidden(h)`, where the predecessor of the first position is the anchor token and of later
        // positions the candidates of the previous position. The walk takes the argmax candidate given the
        // predecessor chosen one position earlier.
        let mut out = Vec::with_capacity(n_draft);
        if let Some(sel) = &self.selector {
            let z_all = sel.hidden_proj.matmul(wgpu_accel, &draft_h, n_draft, self.n_threads)?;
            let top_k = sel.top_k.min(vocab);
            let mut pred_vec = vec![0.0f32; sel.rank];
            let mut succ_vec = vec![0.0f32; sel.rank];
            let mut prev_cands: Vec<usize> = vec![anchor as usize];
            let mut predecessor = 0usize;
            for r in 0..n_draft {
                let lg = &flat_logits[r * vocab..(r + 1) * vocab];
                let mut idx: Vec<usize> = (0..vocab).collect();
                idx.select_nth_unstable_by(top_k - 1, |&a, &b| lg[b].total_cmp(&lg[a]));
                idx.truncate(top_k);
                idx.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]));
                let z = &z_all[r * sel.rank..(r + 1) * sel.rank];
                let pred_tok = prev_cands[predecessor.min(prev_cands.len() - 1)];
                if pred_tok < sel.pred_embd.n_out && sel.pred_embd.n_in == sel.rank {
                    sel.pred_embd.gather_row(pred_tok, &mut pred_vec)?;
                } else {
                    pred_vec.fill(0.0);
                }
                let mut best = 0usize;
                let mut best_sc = f32::NEG_INFINITY;
                for (j, &cand) in idx.iter().enumerate() {
                    let tr = if cand < sel.succ_embd.n_out && sel.succ_embd.n_in == sel.rank {
                        sel.succ_embd.gather_row(cand, &mut succ_vec)?;
                        z.iter().zip(&pred_vec).zip(&succ_vec).map(|((&zv, &pv), &sv)| zv * pv * sv).sum::<f32>()
                    } else {
                        0.0
                    };
                    let sc = lg[cand] + tr;
                    if sc > best_sc {
                        best_sc = sc;
                        best = j;
                    }
                }
                out.push(idx[best] as u32);
                predecessor = best;
                prev_cands = idx;
            }
        } else {
            for r in 0..n_draft {
                let lg = &flat_logits[r * vocab..(r + 1) * vocab];
                let tok = lg
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                out.push(tok);
            }
        }
        Ok(out)
    }

    /// DFlash-1 autoregressive chain fallback (for draft GGUFs without dynamic conv projections).
    #[allow(clippy::too_many_arguments)]
    fn propose_chain(
        &self,
        seq: SeqId,
        anchor: u32,
        start_pos: usize,
        n_draft: usize,
        target: &CpuGgufBackend,
        accel: &dyn ComputeAccel,
        wgpu_accel: Option<&WgpuAccel>,
    ) -> Result<Vec<u32>> {
        let Some(ctx) = self.seqs.get(&seq) else {
            return Ok(vec![]);
        };
        if ctx.last_fused.is_empty() {
            return Ok(vec![]);
        }
        let c = &self.cfg;
        let (h, hd, nq, nkv) = (c.hidden, c.head_dim, c.n_q_heads, c.n_kv_heads);
        let q_dim = nq * hd;
        let per = nkv * hd;
        let gqa_group = (nq / nkv.max(1)).max(1);
        let scale = 1.0 / (hd as f32).sqrt();
        let vocab = target.config().vocab;

        let mut x = self.fc.matmul(wgpu_accel, &ctx.last_fused, 1, self.n_threads)?;
        rms_norm(&mut x, &self.enc_output_norm, c.eps);

        let mut kv_k = vec![Vec::<f32>::new(); c.n_blocks];
        let mut kv_v = vec![Vec::<f32>::new(); c.n_blocks];
        let mut conv_prev = vec![vec![0.0f32; h]; c.n_blocks];
        let mut ffn_prev = vec![vec![0.0f32; h]; c.n_blocks];
        let mut out = Vec::with_capacity(n_draft);
        let _ = anchor;

        for step in 0..n_draft {
            let pos = start_pos + step;
            let (cos, sin) = self.rope_tables(&[pos]);
            for (il, bw) in self.blocks.iter().enumerate() {
                let mut normed = x.clone();
                rms_norm(&mut normed, &bw.attn_norm, c.eps);
                if bw.attn_conv_base.len() >= 2 * h {
                    let prev = &conv_prev[il];
                    let mut conv = vec![0.0f32; h];
                    for i in 0..h {
                        conv[i] = bw.attn_conv_base[i] * prev[i] + bw.attn_conv_base[h + i] * normed[i];
                    }
                    conv_prev[il].copy_from_slice(&normed);
                    for (nv, &cv) in normed.iter_mut().zip(&conv) {
                        *nv += cv;
                    }
                }
                let mut q = bw.wq.matmul(wgpu_accel, &normed, 1, self.n_threads)?;
                let mut kb = bw.wk.matmul(wgpu_accel, &normed, 1, self.n_threads)?;
                let vb = bw.wv.matmul(wgpu_accel, &normed, 1, self.n_threads)?;
                for r in 0..nq {
                    rms_norm(&mut q[r * hd..(r + 1) * hd], &bw.q_norm, c.eps);
                }
                for r in 0..nkv {
                    rms_norm(&mut kb[r * hd..(r + 1) * hd], &bw.k_norm, c.eps);
                }
                Self::apply_rope_neox(hd, &mut q, &cos, &sin, 1, nq);
                Self::apply_rope_neox(hd, &mut kb, &cos, &sin, 1, nkv);
                kv_k[il].extend_from_slice(&kb);
                kv_v[il].extend_from_slice(&vb);
                let len = kv_k[il].len() / per;
                let mut attn_out = vec![0.0f32; q_dim];
                for qh in 0..nq {
                    let kvh = (qh / gqa_group).min(nkv - 1);
                    let qv = &q[qh * hd..(qh + 1) * hd];
                    let mut scores = vec![0.0f32; len];
                    let mut mx = f32::NEG_INFINITY;
                    for kp in 0..len {
                        let kv = &kv_k[il][(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
                        let sc = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                        scores[kp] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum_e += *s;
                    }
                    let inv = 1.0 / sum_e.max(1e-12);
                    let dst = &mut attn_out[qh * hd..(qh + 1) * hd];
                    for kp in 0..len {
                        let p = scores[kp] * inv;
                        let vv = &kv_v[il][(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
                        for d in 0..hd {
                            dst[d] += p * vv[d];
                        }
                    }
                }
                let o = bw.wo.matmul(wgpu_accel, &attn_out, 1, self.n_threads)?;
                for (xv, &ov) in x.iter_mut().zip(&o) {
                    *xv += ov;
                }

                let mut fnm = x.clone();
                rms_norm(&mut fnm, &bw.ffn_norm, c.eps);
                if bw.ffn_conv_base.len() >= 2 * h {
                    let prev = &ffn_prev[il];
                    let mut conv = vec![0.0f32; h];
                    for i in 0..h {
                        conv[i] = bw.ffn_conv_base[i] * prev[i] + bw.ffn_conv_base[h + i] * fnm[i];
                    }
                    ffn_prev[il].copy_from_slice(&fnm);
                    for (nv, &cv) in fnm.iter_mut().zip(&conv) {
                        *nv += cv;
                    }
                }
                let fg = bw.ffn_gate.matmul(wgpu_accel, &fnm, 1, self.n_threads)?;
                let fu = bw.ffn_up.matmul(wgpu_accel, &fnm, 1, self.n_threads)?;
                let fm: Vec<f32> = fg.iter().zip(&fu).map(|(&g, &u)| silu(g) * u).collect();
                let fo = bw.ffn_down.matmul(wgpu_accel, &fm, 1, self.n_threads)?;
                for (xv, &ov) in x.iter_mut().zip(&fo) {
                    *xv += ov;
                }
            }
            rms_norm(&mut x, &self.output_norm, c.eps);
            let lg = target.lm_head_raw(accel, &x, 1)?;
            let tok =
                lg.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i as u32).unwrap_or(0);
            out.push(tok);
            if step + 1 < n_draft && (tok as usize) < vocab {
                x = target.gather_raw_embeddings(&[tok])?;
                let ones = vec![1.0f32; h];
                rms_norm(&mut x, &ones, c.eps);
            }
        }
        Ok(out)
    }
}

/// Standalone small GGUF draft model (e.g. Qwen3-0.6B drafting Qwen3-32B, Llama-3.2-1B drafting
/// Llama-3.3-70B) with per-sequence KV cache kept in sync with the target model.
pub struct DraftModelDrafter {
    backend: Box<dyn Backend>,
    synced_len: HashMap<SeqId, usize>,
}

impl DraftModelDrafter {
    pub fn load(path: &Path, target_vocab: usize, budget: TieredBudget) -> Result<Self> {
        let be = crate::load_desktop_backend(path, budget, None)
            .with_context(|| format!("load standalone draft GGUF {}", path.display()))?;
        let dv = be.info().vocab;
        if dv != target_vocab {
            tracing::warn!(
                draft_vocab = dv,
                target_vocab,
                "draft GGUF vocab differs from target; tokens >= target_vocab will stop drafting"
            );
        }
        Ok(Self { backend: be, synced_len: HashMap::new() })
    }

    pub fn propose(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize, target_vocab: usize) -> Result<Vec<u32>> {
        if tokens.is_empty() || max_draft == 0 {
            return Ok(vec![]);
        }
        let synced = self.synced_len.get(&seq).copied().unwrap_or(0);
        let synced = if synced > tokens.len() {
            self.backend.truncate_seq(seq, tokens.len());
            tokens.len()
        } else {
            synced
        };

        // Catch up the draft model's KV cache on all newly accepted tokens `[synced..tokens.len()]`.
        let mut last_logits = if synced < tokens.len() {
            let chunk = &tokens[synced..];
            let rows = self.backend.forward(&[ForwardItem {
                seq,
                tokens: chunk.to_vec(),
                start_pos: synced,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])?;
            self.synced_len.insert(seq, tokens.len());
            rows.into_iter().next()
        } else {
            // Re-score the last token to obtain logits for the next position.
            let last_pos = tokens.len() - 1;
            self.backend.truncate_seq(seq, last_pos);
            let rows = self.backend.forward(&[ForwardItem {
                seq,
                tokens: vec![tokens[last_pos]],
                start_pos: last_pos,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])?;
            self.synced_len.insert(seq, tokens.len());
            rows.into_iter().next()
        };

        let mut out = Vec::with_capacity(max_draft);
        let base_pos = tokens.len();
        for step in 0..max_draft {
            let Some(lg) = last_logits.take() else { break };
            let tok =
                lg.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i as u32).unwrap_or(0);
            if tok as usize >= target_vocab {
                break;
            }
            out.push(tok);
            if step + 1 == max_draft {
                break;
            }
            let rows = self.backend.forward(&[ForwardItem {
                seq,
                tokens: vec![tok],
                start_pos: base_pos + step,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])?;
            last_logits = rows.into_iter().next();
        }
        // Roll back the draft KV cache to the confirmed prefix `tokens.len()` so rejected tokens
        // never pollute future steps (accepted tokens will be caught up on the next `propose`).
        self.backend.truncate_seq(seq, base_pos);
        self.synced_len.insert(seq, base_pos);
        Ok(out)
    }

    pub fn truncate(&mut self, seq: SeqId, keep_len: usize) {
        if let Some(s) = self.synced_len.get_mut(&seq) {
            if *s > keep_len {
                *s = keep_len;
                self.backend.truncate_seq(seq, keep_len);
            }
        }
    }

    pub fn release(&mut self, seq: SeqId) {
        self.synced_len.remove(&seq);
        self.backend.release(seq);
    }
}

/// Unified desktop speculative drafter (auto-dispatches `dflash` GGUFs vs standalone draft GGUFs).
pub enum DesktopDrafter {
    Dflash(Box<DflashDrafter>),
    DraftModel(Box<DraftModelDrafter>),
}

impl DesktopDrafter {
    /// Load a desktop speculative drafter GGUF (auto-detecting `general.architecture == "dflash"`
    /// vs a standalone smaller draft model).
    pub(crate) fn load(
        path: &Path,
        target_cfg: &DesktopModelConfig,
        budget: TieredBudget,
        accel: Option<&WgpuAccel>,
    ) -> Result<Self> {
        let g = Gguf::open(path).with_context(|| format!("open draft GGUF {}", path.display()))?;
        if g.architecture() == Some("dflash") {
            drop(g);
            Ok(Self::Dflash(Box::new(DflashDrafter::load(path, target_cfg, accel)?)))
        } else {
            drop(g);
            Ok(Self::DraftModel(Box::new(DraftModelDrafter::load(path, target_cfg.vocab, budget)?)))
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Dflash(d) if d.is_dflash2 => "dflash2",
            Self::Dflash(_) => "dflash1",
            Self::DraftModel(_) => "draft_gguf",
        }
    }

    pub fn target_layers(&self) -> &[usize] {
        match self {
            Self::Dflash(d) => d.target_layers(),
            Self::DraftModel(_) => &[],
        }
    }

    pub(crate) fn ingest_hidden(&mut self, seq: SeqId, start_pos: usize, m: usize, taps: &[f32]) -> Result<()> {
        match self {
            Self::Dflash(d) => d.ingest_hidden(seq, start_pos, m, taps, None),
            Self::DraftModel(_) => Ok(()),
        }
    }

    pub(crate) fn propose(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        max_draft: usize,
        target: &CpuGgufBackend,
        accel: &WgpuAccel,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Dflash(d) => d.propose(seq, tokens, max_draft, target, accel, Some(accel)),
            Self::DraftModel(dm) => dm.propose(seq, tokens, max_draft, target.config().vocab),
        }
    }

    pub(crate) fn propose_cpu(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        max_draft: usize,
        target: &CpuGgufBackend,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Dflash(d) => d.propose(seq, tokens, max_draft, target, &CpuOnlyAccel, None),
            Self::DraftModel(dm) => dm.propose(seq, tokens, max_draft, target.config().vocab),
        }
    }

    pub fn truncate(&mut self, seq: SeqId, keep_len: usize) {
        match self {
            Self::Dflash(d) => d.truncate(seq, keep_len),
            Self::DraftModel(dm) => dm.truncate(seq, keep_len),
        }
    }

    pub fn release(&mut self, seq: SeqId) {
        match self {
            Self::Dflash(d) => d.release(seq),
            Self::DraftModel(dm) => dm.release(seq),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::build_synthetic_llama_gguf;
    use tllm_core::spec::greedy_verify;

    /// Batched `verify_draft` must produce identical logits to sequential 1-token `forward` calls,
    /// and a standalone draft model + `verify_draft` + `truncate_seq` must generate the exact same
    /// greedy token sequence as plain decoding (100% lossless speculation).
    #[test]
    fn desktop_speculative_decoding_is_lossless_and_matches_plain_decode() {
        let target_path = build_synthetic_llama_gguf("spec-target");
        // Use a second synthetic GGUF (same vocab, different weights) as the standalone draft model
        // so some draft tokens match and others are rejected, exercising both accept & rollback paths.
        let draft_path = build_synthetic_llama_gguf("spec-draft");
        let budget = TieredBudget::default();

        let mut plain = CpuGgufBackend::load(&target_path, budget).unwrap();
        let mut spec = CpuGgufBackend::load(&target_path, budget).unwrap();
        spec.attach_drafter(&draft_path, budget).unwrap();
        assert!(spec.has_drafter());

        let prompt = vec![1u32, 3, 5, 7];
        let argmax = |v: &[f32]| {
            v.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i as u32).unwrap_or(0)
        };

        // 1. Plain greedy decode of 12 tokens.
        let mut plain_toks = prompt.clone();
        let first = argmax(
            &plain
                .forward(&[ForwardItem {
                    seq: 1,
                    tokens: prompt.clone(),
                    start_pos: 0,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }])
                .unwrap()[0],
        );
        plain_toks.push(first);
        for _ in 0..11 {
            let pos = plain_toks.len() - 1;
            let last = *plain_toks.last().unwrap();
            let next = argmax(
                &plain
                    .forward(&[ForwardItem {
                        seq: 1,
                        tokens: vec![last],
                        start_pos: pos,
                        block_table: vec![],
                        need_logits: true,
                        embed_overrides: vec![],
                    }])
                    .unwrap()[0],
            );
            plain_toks.push(next);
        }

        // 2. Speculative decode using `propose_draft` + single-pass batched `verify_draft` + `truncate_seq`.
        let mut spec_toks = prompt.clone();
        let first_s = argmax(
            &spec
                .forward(&[ForwardItem {
                    seq: 1,
                    tokens: prompt.clone(),
                    start_pos: 0,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }])
                .unwrap()[0],
        );
        spec_toks.push(first_s);
        while spec_toks.len() < plain_toks.len() {
            let rem = plain_toks.len() - spec_toks.len();
            let k = 4usize.min(rem);
            let draft = spec.propose_draft(1, &spec_toks, k).unwrap();
            assert!(!draft.is_empty(), "draft model must propose tokens");
            let anchor_pos = spec_toks.len() - 1;
            let mut verify_in = Vec::with_capacity(draft.len() + 1);
            verify_in.push(*spec_toks.last().unwrap());
            verify_in.extend_from_slice(&draft);
            let target_ids = spec.verify_draft_greedy(1, anchor_pos, &verify_in, &[]).unwrap();
            assert_eq!(target_ids.len(), verify_in.len());
            let (accepted, emitted) = greedy_verify(&draft, &target_ids);
            // Roll back KV & drafter past the accepted tokens (`anchor_pos + 1 + accepted`).
            spec.truncate_seq(1, anchor_pos + 1 + accepted);
            for t in emitted {
                if spec_toks.len() < plain_toks.len() {
                    spec_toks.push(t);
                }
            }
        }
        assert_eq!(spec_toks, plain_toks, "speculative decoding must be 100% lossless");

        std::fs::remove_dir_all(target_path.parent().unwrap()).ok();
        std::fs::remove_dir_all(draft_path.parent().unwrap()).ok();
    }

    /// Build a synthetic `general.architecture = "dflash"` DFlash-2 GGUF matching
    /// `build_synthetic_glimmer_gguf` (hidden=16, vocab=12, target_layers=[0, 2]).
    fn build_synthetic_dflash2_gguf(tag: &str) -> std::path::PathBuf {
        use tllm_gguf::write::Builder;
        use tllm_gguf::Value;
        let hidden = 16usize;
        let n_ff = 24usize;
        let vocab = 12usize;
        let n_q_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 8usize;
        let q_dim = n_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let conv_kernel = 2usize;
        let conv_group = 4usize;
        let n_groups = hidden / conv_group;
        let dyn_out = 2 * conv_kernel * n_groups;
        let rank = 8usize;
        let target_layers = [0u32, 2u32];
        let pat = |len: usize, seed: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..len).map(|i| (((i as f32 + seed) * 0.19).cos()) * 0.25).collect();
            bytemuck::cast_slice(&v).to_vec()
        };
        let ones = |len: usize| -> Vec<u8> { bytemuck::cast_slice(&vec![1.0f32; len]).to_vec() };

        let b = Builder::new()
            .kv("general.architecture", Value::String("dflash".into()))
            .kv("dflash.block_count", Value::U32(1))
            .kv("dflash.embedding_length", Value::U32(hidden as u32))
            .kv("dflash.attention.head_count", Value::U32(n_q_heads as u32))
            .kv("dflash.attention.head_count_kv", Value::U32(n_kv_heads as u32))
            .kv("dflash.attention.key_length", Value::U32(head_dim as u32))
            .kv("dflash.feed_forward_length", Value::U32(n_ff as u32))
            .kv("dflash.rope.freq_base", Value::F32(10_000.0))
            .kv("dflash.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
            .kv("dflash.attention.sliding_window", Value::U32(16))
            .kv("dflash.block_size", Value::U32(5))
            .kv("dflash.conv_kernel_size", Value::U32(conv_kernel as u32))
            .kv("dflash.conv_group_size", Value::U32(conv_group as u32))
            .kv("dflash.selector_rank", Value::U32(rank as u32))
            .kv("dflash.selector_top_k", Value::U32(4))
            .kv("tokenizer.ggml.mask_token_id", Value::U32(0))
            .kv("dflash.target_layers", Value::Array(target_layers.iter().map(|&x| Value::U32(x)).collect()))
            .tensor(
                "fc.weight",
                &[(target_layers.len() * hidden) as u64, hidden as u64],
                GgmlType::F32,
                pat(target_layers.len() * hidden * hidden, 1.0),
            )
            .tensor("enc.output_norm.weight", &[hidden as u64], GgmlType::F32, ones(hidden))
            .tensor("output_norm.weight", &[hidden as u64], GgmlType::F32, ones(hidden))
            .tensor("blk.0.attn_norm.weight", &[hidden as u64], GgmlType::F32, ones(hidden))
            .tensor("blk.0.attn_q.weight", &[hidden as u64, q_dim as u64], GgmlType::F32, pat(hidden * q_dim, 2.0))
            .tensor("blk.0.attn_k.weight", &[hidden as u64, kv_dim as u64], GgmlType::F32, pat(hidden * kv_dim, 3.0))
            .tensor("blk.0.attn_v.weight", &[hidden as u64, kv_dim as u64], GgmlType::F32, pat(hidden * kv_dim, 4.0))
            .tensor("blk.0.attn_output.weight", &[q_dim as u64, hidden as u64], GgmlType::F32, pat(q_dim * hidden, 5.0))
            .tensor("blk.0.attn_q_norm.weight", &[head_dim as u64], GgmlType::F32, ones(head_dim))
            .tensor("blk.0.attn_k_norm.weight", &[head_dim as u64], GgmlType::F32, ones(head_dim))
            .tensor(
                "blk.0.attn_conv_base",
                &[(2 * conv_kernel * hidden) as u64],
                GgmlType::F32,
                pat(2 * conv_kernel * hidden, 6.0),
            )
            .tensor(
                "blk.0.attn_conv_proj.weight",
                &[hidden as u64, dyn_out as u64],
                GgmlType::F32,
                pat(hidden * dyn_out, 7.0),
            )
            .tensor("blk.0.ffn_norm.weight", &[hidden as u64], GgmlType::F32, ones(hidden))
            .tensor("blk.0.ffn_gate.weight", &[hidden as u64, n_ff as u64], GgmlType::F32, pat(hidden * n_ff, 8.0))
            .tensor("blk.0.ffn_up.weight", &[hidden as u64, n_ff as u64], GgmlType::F32, pat(hidden * n_ff, 9.0))
            .tensor("blk.0.ffn_down.weight", &[n_ff as u64, hidden as u64], GgmlType::F32, pat(n_ff * hidden, 10.0))
            .tensor(
                "blk.0.ffn_conv_base",
                &[(2 * conv_kernel * hidden) as u64],
                GgmlType::F32,
                pat(2 * conv_kernel * hidden, 11.0),
            )
            .tensor(
                "blk.0.ffn_conv_proj.weight",
                &[hidden as u64, dyn_out as u64],
                GgmlType::F32,
                pat(hidden * dyn_out, 12.0),
            )
            .tensor("selector_hidden.weight", &[hidden as u64, rank as u64], GgmlType::F32, pat(hidden * rank, 13.0))
            .tensor("selector_predecessor.weight", &[rank as u64, vocab as u64], GgmlType::F32, pat(rank * vocab, 14.0))
            .tensor("selector_successor.weight", &[rank as u64, vocab as u64], GgmlType::F32, pat(rank * vocab, 15.0));

        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-dflash2-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dflash2.gguf");
        std::fs::write(&path, b.build()).unwrap();
        path
    }

    #[test]
    fn dflash2_block_diffusion_speculative_decoding_is_lossless() {
        let target_path = crate::cpu::tests::build_synthetic_glimmer_gguf(vec![true, true, false], 10_000.0, 1.0);
        let dflash_path = build_synthetic_dflash2_gguf("glimmer");
        let budget = TieredBudget::default();

        let mut plain = CpuGgufBackend::load(&target_path, budget).unwrap();
        let mut spec = CpuGgufBackend::load(&target_path, budget).unwrap();
        spec.attach_drafter(&dflash_path, budget).unwrap();
        assert!(spec.has_drafter());

        let prompt = vec![1u32, 3, 5, 7];
        let argmax = |v: &[f32]| {
            v.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i as u32).unwrap_or(0)
        };

        let mut plain_toks = prompt.clone();
        let first = argmax(
            &plain
                .forward(&[ForwardItem {
                    seq: 1,
                    tokens: prompt.clone(),
                    start_pos: 0,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }])
                .unwrap()[0],
        );
        plain_toks.push(first);
        for _ in 0..9 {
            let pos = plain_toks.len() - 1;
            let last = *plain_toks.last().unwrap();
            let next = argmax(
                &plain
                    .forward(&[ForwardItem {
                        seq: 1,
                        tokens: vec![last],
                        start_pos: pos,
                        block_table: vec![],
                        need_logits: true,
                        embed_overrides: vec![],
                    }])
                    .unwrap()[0],
            );
            plain_toks.push(next);
        }

        let mut spec_toks = prompt.clone();
        let first_s = argmax(
            &spec
                .forward(&[ForwardItem {
                    seq: 1,
                    tokens: prompt.clone(),
                    start_pos: 0,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }])
                .unwrap()[0],
        );
        spec_toks.push(first_s);
        let mut total_drafted = 0usize;
        while spec_toks.len() < plain_toks.len() {
            let rem = plain_toks.len() - spec_toks.len();
            let draft = spec.propose_draft(1, &spec_toks, 4.min(rem)).unwrap();
            assert!(!draft.is_empty(), "DFlash-2 drafter must propose block-diffusion tokens");
            total_drafted += draft.len();
            let anchor_pos = spec_toks.len() - 1;
            let mut verify_in = Vec::with_capacity(draft.len() + 1);
            verify_in.push(*spec_toks.last().unwrap());
            verify_in.extend_from_slice(&draft);
            let target_ids = spec.verify_draft_greedy(1, anchor_pos, &verify_in, &[]).unwrap();
            let (accepted, emitted) = greedy_verify(&draft, &target_ids);
            spec.truncate_seq(1, anchor_pos + 1 + accepted);
            for t in emitted {
                if spec_toks.len() < plain_toks.len() {
                    spec_toks.push(t);
                }
            }
        }
        assert!(total_drafted > 0);
        assert_eq!(spec_toks, plain_toks, "DFlash-2 speculative decoding must be 100% lossless");

        std::fs::remove_dir_all(target_path.parent().unwrap()).ok();
        std::fs::remove_dir_all(dflash_path.parent().unwrap()).ok();
    }
}
