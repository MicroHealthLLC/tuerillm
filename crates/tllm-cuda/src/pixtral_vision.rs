//! Pixtral Vision Projector Tower (`mmproj-*.gguf` with `clip.projector_type == "pixtral"`).
//!
//! Powers multimodal image understanding (`[IMG]` soft-tokens) for Mistral Large 5 / `NemoChonk`
//! (`NemoChonk-Nano-95B` and `NemoChonk-Flash-422B`) in pure Rust + PTX with zero Python/OpenCV.

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use tllm_gguf::Gguf;

use crate::ptx::Kernels;
use crate::quant::{load_f32_vec, load_opt_f32_vec, IsqMode, QuantWeight};

struct PixtralBlock {
    ln1: CudaSlice<f32>,
    wq: QuantWeight,
    wk: QuantWeight,
    wv: QuantWeight,
    wo: QuantWeight,
    ln2: CudaSlice<f32>,
    ffn_gate: QuantWeight,
    ffn_up: QuantWeight,
    ffn_down: QuantWeight,
}

pub struct PixtralVisionTower {
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    k: Kernels,
    s: Arc<CudaStream>,
    n_embd: usize,
    n_heads: usize,
    head_dim: usize,
    ffn_dim: usize,
    proj_dim: usize,
    patch: usize,
    merge: usize,
    max_image_size: usize,
    eps: f32,
    rope_theta: f64,
    mean: [f32; 3],
    std: [f32; 3],
    patch_embd: QuantWeight, // [n_embd, patch * patch * 3]
    pre_ln: Option<CudaSlice<f32>>,
    blocks: Vec<PixtralBlock>,
    input_norm: Option<CudaSlice<f32>>,
    patch_merger: Option<QuantWeight>, // [n_embd, n_embd * merge * merge]
    mm1: QuantWeight,
    mm1_bias: Option<CudaSlice<f32>>,
    mm2: QuantWeight,
    mm2_bias: Option<CudaSlice<f32>>,
    use_silu_mm: bool,
    img_break: Option<Vec<f32>>,
}

impl PixtralVisionTower {
    pub fn load(path: impl AsRef<Path>, ordinal: usize) -> Result<Self> {
        let ctx = CudaContext::new(ordinal).context("create CUDA context (pixtral vision)")?;
        let s = ctx.default_stream();
        Self::load_with_context(path, ctx, s)
    }

    pub fn load_with_context(path: impl AsRef<Path>, ctx: Arc<CudaContext>, s: Arc<CudaStream>) -> Result<Self> {
        let g = Gguf::open(&path)?;
        let proj_ty =
            g.get_str("clip.projector_type").or_else(|| g.get_str("clip.vision.projector_type")).unwrap_or("pixtral");
        if proj_ty != "pixtral" {
            bail!("expected pixtral mmproj, got {proj_ty:?}");
        }
        let mut k = Kernels::load(&ctx)?;
        k.set_stream(s.clone());

        let u = |key: &str| g.get_u64(key);
        let f = |key: &str| g.get_f64(key);
        let n_layers = u("clip.vision.block_count").context("clip.vision.block_count")? as usize;
        let n_embd = u("clip.vision.embedding_length").context("clip.vision.embedding_length")? as usize;
        let n_heads = u("clip.vision.attention.head_count").context("clip.vision.attention.head_count")? as usize;
        let head_dim = n_embd / n_heads.max(1);
        let ffn_dim = u("clip.vision.feed_forward_length").unwrap_or((n_embd * 3) as u64) as usize;
        let proj_dim = u("clip.vision.projection_dim").context("clip.vision.projection_dim")? as usize;
        let patch = u("clip.vision.patch_size").unwrap_or(14) as usize;
        let merge = u("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        let max_image_size = u("clip.vision.image_size").unwrap_or(1024) as usize;
        let eps = f("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5) as f32;
        let rope_theta = f("clip.rope.freq_base").unwrap_or(10_000.0);
        let use_silu_mm = g.get("clip.use_silu").and_then(|v| v.as_bool()).unwrap_or(false);

        let arr3 = |key: &str, def: [f32; 3]| -> [f32; 3] {
            if let Some(a) = g.get(key).and_then(|v| v.as_array()) {
                if a.len() >= 3 {
                    return [
                        a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                        a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                        a[2].as_f64().unwrap_or(def[2] as f64) as f32,
                    ];
                }
            }
            def
        };
        let mean = arr3("clip.vision.image_mean", [0.481_454_66, 0.457_827_5, 0.408_210_73]);
        let std = arr3("clip.vision.image_std", [0.268_629_54, 0.261_302_6, 0.275_777_1]);

        // `v.patch_embd.weight` is `[patch, patch, 3, n_embd]` in ggml order -> `[n_embd, patch*patch*3]` 2D!
        let pe_t = g.tensor("v.patch_embd.weight")?;
        let pe_in = patch * patch * 3;
        let patch_embd = QuantWeight::from_raw_slice(pe_t.ty, g.tensor_bytes(pe_t)?, pe_in, n_embd, &s, IsqMode::None)?;
        let pre_ln = load_opt_f32_vec(&g, &s, "v.pre_ln.weight")?;

        let mut blocks = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let p = format!("v.blk.{il}");
            let wo_name = if g.has_tensor(&format!("{p}.attn_out.weight")) {
                format!("{p}.attn_out.weight")
            } else {
                format!("{p}.attn_output.weight")
            };
            blocks.push(PixtralBlock {
                ln1: load_f32_vec(&g, &s, &format!("{p}.ln1.weight"))?.0,
                wq: QuantWeight::load_2d(&g, &s, &format!("{p}.attn_q.weight"), IsqMode::None)?,
                wk: QuantWeight::load_2d(&g, &s, &format!("{p}.attn_k.weight"), IsqMode::None)?,
                wv: QuantWeight::load_2d(&g, &s, &format!("{p}.attn_v.weight"), IsqMode::None)?,
                wo: QuantWeight::load_2d(&g, &s, &wo_name, IsqMode::None)?,
                ln2: load_f32_vec(&g, &s, &format!("{p}.ln2.weight"))?.0,
                ffn_gate: QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_gate.weight"), IsqMode::None)?,
                ffn_up: QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_up.weight"), IsqMode::None)?,
                ffn_down: QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_down.weight"), IsqMode::None)?,
            });
        }

        let input_norm = load_opt_f32_vec(&g, &s, "mm.input_norm.weight")?;
        let patch_merger = g
            .has_tensor("mm.patch_merger.weight")
            .then(|| QuantWeight::load_2d(&g, &s, "mm.patch_merger.weight", IsqMode::None))
            .transpose()?;
        let mm1_name = if g.has_tensor("mm.1.weight") { "mm.1" } else { "mm.0" };
        let mm1 = QuantWeight::load_2d(&g, &s, &format!("{mm1_name}.weight"), IsqMode::None)?;
        let mm1_bias = load_opt_f32_vec(&g, &s, &format!("{mm1_name}.bias"))?;
        let mm2 = QuantWeight::load_2d(&g, &s, "mm.2.weight", IsqMode::None)?;
        let mm2_bias = load_opt_f32_vec(&g, &s, "mm.2.bias")?;
        let img_break = g
            .has_tensor("v.token_embd.img_break")
            .then(|| load_f32_vec(&g, &s, "v.token_embd.img_break").map(|x| x.1))
            .transpose()?;

        Ok(Self {
            ctx,
            k,
            s,
            n_embd,
            n_heads,
            head_dim,
            ffn_dim,
            proj_dim,
            patch,
            merge: merge.max(1),
            max_image_size,
            eps,
            rope_theta,
            mean,
            std,
            patch_embd,
            pre_ln,
            blocks,
            input_norm,
            patch_merger,
            mm1,
            mm1_bias,
            mm2,
            mm2_bias,
            use_silu_mm,
            img_break,
        })
    }

    /// Supply a fallback `[IMG_BREAK]` embedding (e.g. token 12 from the LLM embedding table)
    /// when `v.token_embd.img_break` is omitted from the companion `mmproj-*.gguf`.
    pub fn set_fallback_img_break(&mut self, emb: Vec<f32>) {
        if self.img_break.is_none() {
            self.img_break = Some(emb);
        }
    }

    /// Encode an RGB image (`width × height × 3`) into `(n_soft_tokens, flattened_embeddings)`.
    pub fn forward(&self, width: usize, height: usize, rgb: &[u8]) -> Result<(usize, Vec<f32>)> {
        if width == 0 || height == 0 || rgb.len() < width * height * 3 {
            bail!("invalid RGB buffer for {width}x{height}");
        }
        let unit = (self.patch * self.merge).max(self.patch);
        let cap = self.max_image_size.max(unit);
        let scale = (cap as f64 / width.max(height) as f64).min(1.0);
        let tw = (((width as f64 * scale).round() as usize).max(unit) / unit * unit).clamp(unit, cap);
        let th = (((height as f64 * scale).round() as usize).max(unit) / unit * unit).clamp(unit, cap);

        // Bilinear resize + channel-first `[3, th, tw]` normalization.
        let mut chw = vec![0.0f32; 3 * th * tw];
        for oy in 0..th {
            let sy = ((oy as f64 + 0.5) * (height as f64 / th as f64) - 0.5).clamp(0.0, (height - 1) as f64);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(height - 1);
            let wy = (sy - y0 as f64) as f32;
            for ox in 0..tw {
                let sx = ((ox as f64 + 0.5) * (width as f64 / tw as f64) - 0.5).clamp(0.0, (width - 1) as f64);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(width - 1);
                let wx = (sx - x0 as f64) as f32;
                for c in 0..3 {
                    let p00 = rgb[(y0 * width + x0) * 3 + c] as f32;
                    let p01 = rgb[(y0 * width + x1) * 3 + c] as f32;
                    let p10 = rgb[(y1 * width + x0) * 3 + c] as f32;
                    let p11 = rgb[(y1 * width + x1) * 3 + c] as f32;
                    let v = ((1.0 - wy) * ((1.0 - wx) * p00 + wx * p01) + wy * ((1.0 - wx) * p10 + wx * p11)) / 255.0;
                    chw[c * th * tw + oy * tw + ox] = (v - self.mean[c]) / self.std[c];
                }
            }
        }

        let n_px = tw / self.patch;
        let n_py = th / self.patch;
        let n_tok = n_px * n_py;
        let m = n_tok as u32;
        let d = self.n_embd;
        let du = d as u32;

        let inp_dev = self.s.clone_htod(&chw)?;
        let mut cols = self.s.alloc_zeros::<f32>(n_tok * self.patch * self.patch * 3)?;
        self.k.im2col_patch(
            &mut cols,
            &inp_dev,
            3,
            th as u32,
            tw as u32,
            self.patch as u32,
            n_px as u32,
            n_py as u32,
        )?;
        let mut x = self.s.alloc_zeros::<f32>(n_tok * d)?;
        self.patch_embd.matmul(&self.k, &mut x, &cols, None, m)?;
        if let Some(pln) = &self.pre_ln {
            self.k.rms_norm_inplace(&mut x, pln, self.eps, m, du)?;
        }

        let (cos_h, sin_h) = pixtral_rope_2d_tables(n_px, n_py, self.head_dim, self.rope_theta);
        let cos_d = self.s.clone_htod(&cos_h)?;
        let sin_d = self.s.clone_htod(&sin_h)?;
        let scale_attn = 1.0 / (self.head_dim as f32).sqrt();

        let mut normed = self.s.alloc_zeros::<f32>(n_tok * d)?;
        let mut q = self.s.alloc_zeros::<f32>(n_tok * d)?;
        let mut kbuf = self.s.alloc_zeros::<f32>(n_tok * d)?;
        let mut vbuf = self.s.alloc_zeros::<f32>(n_tok * d)?;
        let mut attn = self.s.alloc_zeros::<f32>(n_tok * d)?;
        let mut out = self.s.alloc_zeros::<f32>(n_tok * d)?;
        let mut gate = self.s.alloc_zeros::<f32>(n_tok * self.ffn_dim)?;
        let mut up = self.s.alloc_zeros::<f32>(n_tok * self.ffn_dim)?;

        for blk in &self.blocks {
            self.k.rms_norm(&mut normed, &x, &blk.ln1, self.eps, m, du)?;
            blk.wq.matmul(&self.k, &mut q, &normed, None, m)?;
            blk.wk.matmul(&self.k, &mut kbuf, &normed, None, m)?;
            blk.wv.matmul(&self.k, &mut vbuf, &normed, None, m)?;
            self.k.rope_partial(
                &mut q,
                &cos_d,
                &sin_d,
                m,
                self.n_heads as u32,
                self.head_dim as u32,
                self.head_dim as u32,
                false,
            )?;
            self.k.rope_partial(
                &mut kbuf,
                &cos_d,
                &sin_d,
                m,
                self.n_heads as u32,
                self.head_dim as u32,
                self.head_dim as u32,
                false,
            )?;
            self.k.attn_full(&mut attn, &q, &kbuf, &vbuf, m, self.n_heads as u32, self.head_dim as u32, scale_attn)?;
            blk.wo.matmul(&self.k, &mut out, &attn, None, m)?;
            self.k.add_assign(&mut x, &out, (n_tok * d) as u32)?;

            self.k.rms_norm(&mut normed, &x, &blk.ln2, self.eps, m, du)?;
            blk.ffn_gate.matmul(&self.k, &mut gate, &normed, None, m)?;
            blk.ffn_up.matmul(&self.k, &mut up, &normed, None, m)?;
            self.k.silu_inplace(&mut gate, (n_tok * self.ffn_dim) as u32)?;
            self.k.mul_assign(&mut gate, &up, (n_tok * self.ffn_dim) as u32)?;
            blk.ffn_down.matmul(&self.k, &mut out, &gate, None, m)?;
            self.k.add_assign(&mut x, &out, (n_tok * d) as u32)?;
        }

        if let Some(in_norm) = &self.input_norm {
            self.k.rms_norm_inplace(&mut x, in_norm, self.eps, m, du)?;
        }

        let mg = self.merge;
        let out_px = n_px / mg;
        let out_py = n_py / mg;
        let n_merged = out_px * out_py;
        let merged_dev = if let Some(pm) = &self.patch_merger {
            // Match `Mistral3PatchMerger` (`torch.nn.functional.unfold` on `[1, d, n_py, n_px]`):
            // channel `c` (`0..d`) is the outer axis and spatial `(dy, dx)` (`0..mg*mg`) is inner!
            let x_host = self.s.clone_dtoh(&x)?;
            let mg2 = mg * mg;
            let row_len = d * mg2;
            let mut cat = vec![0.0f32; n_merged * row_len];
            for oy in 0..out_py {
                for ox in 0..out_px {
                    let cell_base = (oy * out_px + ox) * row_len;
                    let mut sub = 0usize;
                    for dy in 0..mg {
                        for dx in 0..mg {
                            let src_row = &x_host[((oy * mg + dy) * n_px + (ox * mg + dx)) * d..][..d];
                            for (c, &val) in src_row.iter().enumerate() {
                                cat[cell_base + c * mg2 + sub] = val;
                            }
                            sub += 1;
                        }
                    }
                }
            }
            let cat_dev = self.s.clone_htod(&cat)?;
            let mut m_out = self.s.alloc_zeros::<f32>(n_merged * pm.n_out)?;
            pm.matmul(&self.k, &mut m_out, &cat_dev, None, n_merged as u32)?;
            m_out
        } else if mg > 1 {
            let mut m_out = self.s.alloc_zeros::<f32>(n_merged * d)?;
            self.k.avg_pool_2d(&mut m_out, &x, n_px as u32, n_py as u32, du, mg as u32)?;
            m_out
        } else {
            x
        };

        let mut h1 = self.s.alloc_zeros::<f32>(n_merged * self.mm1.n_out)?;
        self.mm1.matmul(&self.k, &mut h1, &merged_dev, None, n_merged as u32)?;
        if let Some(b1) = &self.mm1_bias {
            self.k.bias_add_rows(&mut h1, b1, n_merged as u32, self.mm1.n_out as u32)?;
        }
        // Note: `clip.use_silu` in GGUF controls the ViT `v.blk.*` SwiGLU FFN above, whereas
        // Pixtral/Mistral3's 2-layer `mm.1 -> mm.2` adapter uses GELU (`projector_gelu_tanh_approximate`)
        // when `mm.patch_merger.weight` is present!
        if self.use_silu_mm && self.patch_merger.is_none() {
            self.k.silu_inplace(&mut h1, (n_merged * self.mm1.n_out) as u32)?;
        } else {
            self.k.gelu_tanh_inplace(&mut h1, (n_merged * self.mm1.n_out) as u32)?;
        }
        let mut proj = self.s.alloc_zeros::<f32>(n_merged * self.proj_dim)?;
        self.mm2.matmul(&self.k, &mut proj, &h1, None, n_merged as u32)?;
        if let Some(b2) = &self.mm2_bias {
            self.k.bias_add_rows(&mut proj, b2, n_merged as u32, self.proj_dim as u32)?;
        }
        self.s.synchronize()?;
        let grid_host = self.s.clone_dtoh(&proj)?;

        // Insert `img_break` separator after each row `0..out_py - 1` when `v.token_embd.img_break` is present.
        if let Some(brk) = &self.img_break {
            if brk.len() == self.proj_dim && out_py > 1 {
                let total_soft = n_merged + (out_py - 1);
                let mut with_breaks = Vec::with_capacity(total_soft * self.proj_dim);
                for oy in 0..out_py {
                    let row_start = oy * out_px * self.proj_dim;
                    let row_end = (oy + 1) * out_px * self.proj_dim;
                    with_breaks.extend_from_slice(&grid_host[row_start..row_end]);
                    if oy + 1 < out_py {
                        with_breaks.extend_from_slice(brk);
                    }
                }
                return Ok((total_soft, with_breaks));
            }
        }
        Ok((n_merged, grid_host))
    }
}

/// Build Pixtral's 2D axial `NORM` (`neox = false`) RoPE `cos`/`sin` tables of shape `[n_px * n_py, head_dim / 2]`:
/// - Pairs `0..quarter` use height (`py`) with even inverse frequencies `theta^(-4k / head_dim)`.
/// - Pairs `quarter..2*quarter` use width (`px`) with odd inverse frequencies `theta^(-(4k + 2) / head_dim)`.
pub fn pixtral_rope_2d_tables(n_px: usize, n_py: usize, head_dim: usize, rope_theta: f64) -> (Vec<f32>, Vec<f32>) {
    let n_tok = n_px * n_py;
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let mut cos_h = vec![1.0f32; n_tok * half];
    let mut sin_h = vec![0.0f32; n_tok * half];
    let mut tok = 0usize;
    for py in 0..n_py {
        for px in 0..n_px {
            let row = tok * half;
            for k in 0..quarter {
                let freq_h = 1.0 / rope_theta.powf((4 * k) as f64 / head_dim as f64);
                let ang_h = (py as f64) * freq_h;
                cos_h[row + k] = ang_h.cos() as f32;
                sin_h[row + k] = ang_h.sin() as f32;

                let freq_w = 1.0 / rope_theta.powf((4 * k + 2) as f64 / head_dim as f64);
                let ang_w = (px as f64) * freq_w;
                cos_h[row + quarter + k] = ang_w.cos() as f32;
                sin_h[row + quarter + k] = ang_w.sin() as f32;
            }
            tok += 1;
        }
    }
    (cos_h, sin_h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixtral_rope_2d_axial_even_height_odd_width() {
        let (cos, sin) = pixtral_rope_2d_tables(3, 2, 8, 10_000.0);
        // n_tok = 6, half = 4, quarter = 2.
        // Token at (px = 2, py = 1) is index 1 * 3 + 2 = 5 -> row offset 5 * 4 = 20.
        let r = 5 * 4;
        // k = 0 height: py = 1, exp = 0/8 -> ang = 1.0
        assert!((cos[r] - 1.0f64.cos() as f32).abs() < 1e-6);
        assert!((sin[r] - 1.0f64.sin() as f32).abs() < 1e-6);
        // k = 1 height: py = 1, exp = 4/8 = 0.5 -> ang = 1.0 / 100.0 = 0.01
        assert!((cos[r + 1] - 0.01f64.cos() as f32).abs() < 1e-6);
        // k = 0 width (pair index 2): px = 2, exp = 2/8 = 0.25 -> ang = 2.0 / 10.0 = 0.2
        assert!((cos[r + 2] - 0.2f64.cos() as f32).abs() < 1e-6);
        assert!((sin[r + 2] - 0.2f64.sin() as f32).abs() < 1e-6);
        // k = 1 width (pair index 3): px = 2, exp = 6/8 = 0.75 -> ang = 2.0 / 1000.0 = 0.002
        assert!((sin[r + 3] - 0.002f64.sin() as f32).abs() < 1e-6);
    }
}
