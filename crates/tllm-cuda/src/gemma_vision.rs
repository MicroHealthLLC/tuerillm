//! Gemma 4 vision tower (gemma4v mmproj) — the SigLIP-style ViT that turns an image into
//! "soft tokens" spliced into the text stream. Spec: `docs/GEMMA4_VISION.md`.
//!
//! Correctness-first, single image at a time, on the GPU, from the `mmproj-BF16.gguf`
//! (`general.architecture = clip`, `clip.vision.projector_type = gemma4v`). The forward is:
//! dynamic-resolution bicubic preprocess → patch-embed conv (im2col + GEMM) + absolute 2-D
//! position → 16 Gemma "sandwich" ViT blocks (per-head qk-norm, V-norm, 2-D NEOX RoPE
//! theta=100, non-causal attention scale 1.0, GeGLU) → 3×3 avg-pool merger → RMS
//! pre-projection norm → projector `mm.input_projection` (768→2560). Output: `[n_soft, 2560]`
//! vectors in the text hidden dim, to overwrite the image-placeholder embeddings in
//! `GemmaBackend` (see `prefill_logits_with_embeds`).
//!
//! The new kernels this needs (2-D RoPE, im2col patch embed, avg_pool_2d, clamp, non-causal
//! attention) are CPU-golden-tested in `tllm-kernels`; everything else reuses the text
//! tower's kernels. No GPU was available while writing this, so the forward is compile- and
//! golden-verified only — the GPU4 validator checks it end to end against llama.cpp.

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use tllm_gguf::{GgmlType, Gguf};

use crate::ptx::{rope_2d_tables, Kernels};

/// A decoded RGB image (row-major HWC, 8-bit). The server decodes the data-URI/URL to this;
/// the tower does the (bicubic) resize + normalization itself.
pub struct Image {
    pub width: usize,
    pub height: usize,
    /// `height * width * 3` bytes, RGB.
    pub rgb: Vec<u8>,
}

/// Shapes + hparams read from the mmproj GGUF (plus the gemma4v constants not stored there).
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub n_layers: usize,
    pub n_embd: usize,   // 768
    pub n_head: usize,   // 12
    pub head_dim: usize, // 64
    pub ffn: usize,      // 3072 (GeGLU)
    pub patch: usize,    // 16
    pub proj_dim: usize, // 2560 (text hidden)
    pub eps: f32,        // 1e-6
    pub n_merge: usize,  // 3 (avg-pool kernel)
    pub rope_theta: f64, // 100.0
    pub image_size: usize,
    pub min_tokens: usize, // patch-token budget lower bound (70)
    pub max_tokens: usize, // patch-token budget upper bound (1120)
    pub max_soft: usize,   // ≤ 280 soft tokens
}

impl VisionConfig {
    pub fn from_gguf(g: &Gguf) -> Result<VisionConfig> {
        // mmproj arch is `clip`; vision keys are `clip.vision.*`.
        let u = |k: &str| g.arch_key(k).and_then(|v| v.as_u64());
        let f = |k: &str| g.arch_key(k).and_then(|v| v.as_f64());
        let proj = g.get_str("clip.vision.projector_type").unwrap_or("");
        if !proj.is_empty() && proj != "gemma4v" {
            bail!("mmproj projector_type = {proj:?}, expected gemma4v");
        }
        let n_embd = u("vision.embedding_length").context("vision.embedding_length")? as usize;
        let n_head = u("vision.attention.head_count").context("vision.attention.head_count")? as usize;
        // n_merge may be overridden by the projector scale-factor key (default 3).
        let n_merge = u("vision.projector.scale_factor").unwrap_or(3) as usize;
        Ok(VisionConfig {
            n_layers: u("vision.block_count").context("vision.block_count")? as usize,
            n_embd,
            n_head,
            head_dim: n_embd / n_head,
            ffn: u("vision.feed_forward_length").unwrap_or(3072) as usize,
            patch: u("vision.patch_size").unwrap_or(16) as usize,
            proj_dim: u("vision.projection_dim").unwrap_or(2560) as usize,
            eps: f("vision.attention.layer_norm_epsilon").unwrap_or(1e-6) as f32,
            n_merge,
            rope_theta: 100.0, // gemma4v hparam, not in GGUF
            image_size: u("vision.image_size").unwrap_or(224) as usize,
            min_tokens: 70,
            max_tokens: 1120,
            max_soft: 280,
        })
    }
}

/// Clamp scalars of one "Gemma4ClippableLinear" (input/output min/max). Optional — absent in
/// this mmproj for most linears; applied when present (see `docs/GEMMA4_VISION.md` §Clamp).
#[derive(Clone, Copy, Default)]
struct Clamp {
    in_lo: f32,
    in_hi: f32,
    out_lo: f32,
    out_hi: f32,
    active: bool,
}

struct VBlock {
    ln1: CudaSlice<f32>,
    ln2: CudaSlice<f32>,
    wq: CudaSlice<u8>,
    wk: CudaSlice<u8>,
    wv: CudaSlice<u8>,
    wo: CudaSlice<u8>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    attn_post_norm: CudaSlice<f32>,
    ffn_gate: CudaSlice<u8>,
    ffn_up: CudaSlice<u8>,
    ffn_down: CudaSlice<u8>,
    ffn_post_norm: CudaSlice<f32>,
    q_clamp: Clamp,
    k_clamp: Clamp,
    v_clamp: Clamp,
    o_clamp: Clamp,
    gate_clamp: Clamp,
    up_clamp: Clamp,
    down_clamp: Clamp,
}

/// Loaded gemma4v vision tower, bound to one GPU.
pub struct VisionTower {
    cfg: VisionConfig,
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    k: Kernels,
    s: Arc<CudaStream>,
    blocks: Vec<VBlock>,
    patch_embd: CudaSlice<f32>, // [n_embd, patch*patch*3], F32 conv weight as [out, in]
    proj_w: CudaSlice<u8>,      // mm.input_projection, BF16 [proj_dim, n_embd]
    proj_clamp: Clamp,
    /// Absolute 2-D position tables, host-resident: `tbl[xy][pos*n_embd + dim]`.
    pos_tbl_x: Vec<f32>,
    pos_tbl_y: Vec<f32>,
    max_pos: usize,
}

/// Image soft tokens: `n_soft` vectors of dim `proj_dim` (text hidden), row-major.
pub struct ImageEmbeds {
    pub n_soft: usize,
    pub dim: usize,
    pub data: Vec<f32>,
}

fn f32_tensor(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    if t.ty != GgmlType::F32 {
        bail!("{name}: expected F32, got {:?}", t.ty);
    }
    Ok(g.tensor_bytes(t)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

impl VisionTower {
    pub fn load(path: impl AsRef<std::path::Path>, ordinal: usize) -> Result<VisionTower> {
        let ctx = CudaContext::new(ordinal).context("create CUDA context (vision)")?;
        let k = Kernels::load(&ctx)?;
        let s = ctx.default_stream();
        let g = Gguf::open(&path)?;
        let cfg = VisionConfig::from_gguf(&g)?;

        let bf16 = |name: &str| -> Result<CudaSlice<u8>> {
            let t = g.tensor(name)?;
            if t.ty != GgmlType::BF16 {
                bail!("{name}: expected BF16, got {:?}", t.ty);
            }
            Ok(s.clone_htod(g.tensor_bytes(t)?)?)
        };
        let f32d = |name: &str| -> Result<CudaSlice<f32>> { Ok(s.clone_htod(&f32_tensor(&g, name)?)?) };
        // Clamp scalars are stored per-linear as `<linear>.input_min` etc. (names per spec).
        // Best-effort: absent → inactive (the first-correctness-pass path omits clamps).
        let clamp = |base: &str| -> Clamp {
            let sc = |suffix: &str| f32_tensor(&g, &format!("{base}.{suffix}")).ok().and_then(|v| v.first().copied());
            match (sc("input_min"), sc("input_max"), sc("output_min"), sc("output_max")) {
                (Some(a), Some(b), Some(c), Some(d)) => {
                    Clamp { in_lo: a, in_hi: b, out_lo: c, out_hi: d, active: true }
                }
                _ => Clamp::default(),
            }
        };

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let p = format!("v.blk.{il}");
            blocks.push(VBlock {
                ln1: f32d(&format!("{p}.ln1.weight"))?,
                ln2: f32d(&format!("{p}.ln2.weight"))?,
                wq: bf16(&format!("{p}.attn_q.weight"))?,
                wk: bf16(&format!("{p}.attn_k.weight"))?,
                wv: bf16(&format!("{p}.attn_v.weight"))?,
                wo: bf16(&format!("{p}.attn_out.weight"))?,
                q_norm: f32d(&format!("{p}.attn_q_norm.weight"))?,
                k_norm: f32d(&format!("{p}.attn_k_norm.weight"))?,
                attn_post_norm: f32d(&format!("{p}.attn_post_norm.weight"))?,
                ffn_gate: bf16(&format!("{p}.ffn_gate.weight"))?,
                ffn_up: bf16(&format!("{p}.ffn_up.weight"))?,
                ffn_down: bf16(&format!("{p}.ffn_down.weight"))?,
                ffn_post_norm: f32d(&format!("{p}.ffn_post_norm.weight"))?,
                q_clamp: clamp(&format!("{p}.attn_q")),
                k_clamp: clamp(&format!("{p}.attn_k")),
                v_clamp: clamp(&format!("{p}.attn_v")),
                o_clamp: clamp(&format!("{p}.attn_out")),
                gate_clamp: clamp(&format!("{p}.ffn_gate")),
                up_clamp: clamp(&format!("{p}.ffn_up")),
                down_clamp: clamp(&format!("{p}.ffn_down")),
            });
        }

        let patch_embd = f32d("v.patch_embd.weight")?;
        let proj_w = bf16("mm.input_projection.weight")?;
        let proj_clamp = clamp("mm.input_projection");

        // Absolute 2-D position tables: v.position_embd.weight [n_embd, max_pos, 2] F32,
        // packed x then y on the last dim. Keep host-resident and gather columns per image.
        let pos = f32_tensor(&g, "v.position_embd.weight")?;
        let max_pos = pos.len() / (cfg.n_embd * 2);
        let plane = max_pos * cfg.n_embd;
        let pos_tbl_x = pos[..plane].to_vec();
        let pos_tbl_y = pos[plane..plane * 2].to_vec();

        Ok(VisionTower { cfg, ctx, k, s, blocks, patch_embd, proj_w, proj_clamp, pos_tbl_x, pos_tbl_y, max_pos })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    /// Apply a clippable linear's clamp around a GEMM is split: clamp the input before, clamp
    /// the output after. Here we clamp `buf` in place (output clamp); the input clamp is
    /// applied to the activation feeding the GEMM by the caller when `c.active`.
    fn clamp_out(&self, buf: &mut CudaSlice<f32>, c: &Clamp, n: u32) -> Result<()> {
        if c.active {
            self.k.clamp(buf, c.out_lo, c.out_hi, n)?;
        }
        Ok(())
    }
    fn clamp_in(&self, buf: &mut CudaSlice<f32>, c: &Clamp, n: u32) -> Result<()> {
        if c.active {
            self.k.clamp(buf, c.in_lo, c.in_hi, n)?;
        }
        Ok(())
    }

    /// Run the full vision forward on one image → image soft tokens `[n_soft, proj_dim]`.
    pub fn forward(&self, img: &Image) -> Result<ImageEmbeds> {
        let c = &self.cfg;
        let (n_px, n_py) = self.target_grid(img.width, img.height);
        let pixels = self.preprocess(img, n_px * c.patch, n_py * c.patch); // [3, H, W] f32 in [-1,1]
        let n_patches = n_px * n_py;
        let (h, nh, hd, eps) = (c.n_embd, c.n_head, c.head_dim, c.eps);
        let s = &self.s;
        let k = &self.k;
        let m = n_patches as u32;
        let hu = h as u32;

        // --- 0. patch embed (im2col + conv GEMM) + absolute 2-D position ---
        let inp = s.clone_htod(&pixels)?;
        let inner = c.patch * c.patch * 3;
        let mut cols = s.alloc_zeros::<f32>(n_patches * inner)?;
        k.im2col_patch(
            &mut cols,
            &inp,
            3,
            (n_py * c.patch) as u32,
            (n_px * c.patch) as u32,
            c.patch as u32,
            n_px as u32,
            n_py as u32,
        )?;
        let mut x = s.alloc_zeros::<f32>(n_patches * h)?;
        k.gemm_f32(&mut x, &self.patch_embd, &cols, m, inner as u32, hu)?; // [n_patches, n_embd]

        // absolute position: x[i,:] += tbl_x[:, px] + tbl_y[:, py] (host gather → add)
        let pos_add = self.position_add(n_px, n_py)?;
        let d_pos = s.clone_htod(&pos_add)?;
        k.add_assign(&mut x, &d_pos, (n_patches * h) as u32)?;

        // 2-D NEOX RoPE tables for this patch grid (shared by Q and K every block).
        let (pos_x, pos_y): (Vec<u32>, Vec<u32>) =
            (0..n_patches).map(|i| ((i % n_px) as u32, (i / n_px) as u32)).unzip();
        let (cos, sin) = rope_2d_tables(&pos_x, &pos_y, hd, c.rope_theta);
        let (cos, sin) = (s.clone_htod(&cos)?, s.clone_htod(&sin)?);
        let ones_hd = s.clone_htod(&vec![1f32; hd])?;

        // scratch
        let mut normed = s.alloc_zeros::<f32>(n_patches * h)?;
        let mut q = s.alloc_zeros::<f32>(n_patches * nh * hd)?;
        let mut kb = s.alloc_zeros::<f32>(n_patches * nh * hd)?;
        let mut vb = s.alloc_zeros::<f32>(n_patches * nh * hd)?;
        let mut attn = s.alloc_zeros::<f32>(n_patches * nh * hd)?;
        let mut o = s.alloc_zeros::<f32>(n_patches * h)?;
        let mut gate = s.alloc_zeros::<f32>(n_patches * c.ffn)?;
        let mut up = s.alloc_zeros::<f32>(n_patches * c.ffn)?;
        let mut down = s.alloc_zeros::<f32>(n_patches * h)?;
        let qk_rows = (n_patches * nh) as u32;
        let hc = (n_patches * h) as u32;
        let fc = (n_patches * c.ffn) as u32;
        let cols768 = (nh * hd) as u32; // = n_embd

        // --- 1. 16 ViT "sandwich" blocks ---
        for b in &self.blocks {
            // pre-attn norm → Q/K/V
            k.rms_norm(&mut normed, &x, &b.ln1, eps, m, hu)?;
            self.clamp_in(&mut normed, &b.q_clamp, hc)?; // (input clamp shared by q/k/v in practice)
            k.gemm_bf16(&mut q, &b.wq, &normed, m, hu, cols768)?;
            self.clamp_out(&mut q, &b.q_clamp, hc)?;
            k.gemm_bf16(&mut kb, &b.wk, &normed, m, hu, cols768)?;
            self.clamp_out(&mut kb, &b.k_clamp, hc)?;
            k.gemm_bf16(&mut vb, &b.wv, &normed, m, hu, cols768)?;
            self.clamp_out(&mut vb, &b.v_clamp, hc)?;

            // per-head qk-norm (weight dim head_dim), then V-norm (no weight)
            k.rms_norm_inplace(&mut q, &b.q_norm, eps, qk_rows, hd as u32)?;
            k.rms_norm_inplace(&mut kb, &b.k_norm, eps, qk_rows, hd as u32)?;
            k.rms_norm_inplace(&mut vb, &ones_hd, eps, qk_rows, hd as u32)?;

            // 2-D NEOX RoPE on Q, K
            k.rope_2d_neox(&mut q, &cos, &sin, m, nh as u32, hd as u32)?;
            k.rope_2d_neox(&mut kb, &cos, &sin, m, nh as u32, hd as u32)?;

            // full (non-causal) attention, scale 1.0
            k.attn_full(&mut attn, &q, &kb, &vb, m, nh as u32, hd as u32, 1.0)?;

            // attn_out projection, post-attn norm, residual
            k.gemm_bf16(&mut o, &b.wo, &attn, m, cols768, hu)?;
            self.clamp_out(&mut o, &b.o_clamp, hc)?;
            k.rms_norm_inplace(&mut o, &b.attn_post_norm, eps, m, hu)?;
            k.add_assign(&mut x, &o, hc)?;

            // pre-ffn norm → GeGLU → post-ffn norm → residual
            k.rms_norm(&mut normed, &x, &b.ln2, eps, m, hu)?;
            k.gemm_bf16(&mut gate, &b.ffn_gate, &normed, m, hu, c.ffn as u32)?;
            self.clamp_out(&mut gate, &b.gate_clamp, fc)?;
            k.gemm_bf16(&mut up, &b.ffn_up, &normed, m, hu, c.ffn as u32)?;
            self.clamp_out(&mut up, &b.up_clamp, fc)?;
            k.gelu_tanh_inplace(&mut gate, fc)?;
            k.mul_assign(&mut gate, &up, fc)?;
            k.gemm_bf16(&mut down, &b.ffn_down, &gate, m, c.ffn as u32, hu)?;
            self.clamp_out(&mut down, &b.down_clamp, hc)?;
            k.rms_norm_inplace(&mut down, &b.ffn_post_norm, eps, m, hu)?;
            k.add_assign(&mut x, &down, hc)?;
        }

        // --- 2. pooler: 3×3 avg-pool merger → scale sqrt(n_embd) ---
        let out_px = n_px / c.n_merge;
        let out_py = n_py / c.n_merge;
        let n_soft = out_px * out_py;
        let mut pooled = s.alloc_zeros::<f32>(n_soft * h)?;
        k.avg_pool_2d(&mut pooled, &x, n_px as u32, n_py as u32, hu, c.n_merge as u32)?;
        k.scale(&mut pooled, (h as f32).sqrt(), (n_soft * h) as u32)?;

        // --- 3. projector: RMS pre-projection norm (no weight) → mm.input_projection ---
        k.rms_norm_inplace(&mut pooled, &ones_hd_full(s, h)?, eps, n_soft as u32, hu)?;
        self.clamp_in(&mut pooled, &self.proj_clamp, (n_soft * h) as u32)?;
        let mut tokens = s.alloc_zeros::<f32>(n_soft * c.proj_dim)?;
        k.gemm_bf16(&mut tokens, &self.proj_w, &pooled, n_soft as u32, hu, c.proj_dim as u32)?;
        self.clamp_out(&mut tokens, &self.proj_clamp, (n_soft * c.proj_dim) as u32)?;

        s.synchronize()?;
        let data = s.clone_dtoh(&tokens)?;
        Ok(ImageEmbeds { n_soft, dim: c.proj_dim, data })
    }

    /// Build the per-patch additive position tensor `[n_patches, n_embd]` by gathering the
    /// x/y position columns from the host-resident tables.
    fn position_add(&self, n_px: usize, n_py: usize) -> Result<Vec<f32>> {
        let h = self.cfg.n_embd;
        let n_patches = n_px * n_py;
        if n_px > self.max_pos || n_py > self.max_pos {
            bail!("patch grid {n_px}×{n_py} exceeds position table ({})", self.max_pos);
        }
        let mut out = vec![0f32; n_patches * h];
        for i in 0..n_patches {
            let px = i % n_px;
            let py = i / n_px;
            let (xb, yb) = (px * h, py * h);
            for d in 0..h {
                out[i * h + d] = self.pos_tbl_x[xb + d] + self.pos_tbl_y[yb + d];
            }
        }
        Ok(out)
    }

    /// Choose the patch grid `(n_px, n_py)` for an image: keep aspect ratio, sides a multiple
    /// of `n_merge` (so pooling is exact), patch-token count within `[min_tokens, max_tokens]`
    /// and soft tokens ≤ `max_soft`. This is a simplified stand-in for llama.cpp's UHD sizing
    /// (`set_limit_image_tokens`); the GPU validator should confirm grid choice against a
    /// `llama-mtmd-cli` dump for the test image.
    fn target_grid(&self, w: usize, h: usize) -> (usize, usize) {
        let c = &self.cfg;
        let merge = c.n_merge.max(1);
        let aspect = w as f64 / h.max(1) as f64;
        // Start from the default square grid and scale by aspect, then clamp to budgets.
        let base = (c.image_size / c.patch).max(merge); // e.g. 224/16 = 14
        let mut n_px = ((base as f64 * aspect.sqrt()).round() as usize).max(merge);
        let mut n_py = ((base as f64 / aspect.sqrt()).round() as usize).max(merge);
        // round each side up to a multiple of n_merge
        let roundup = |v: usize| v.div_ceil(merge) * merge;
        n_px = roundup(n_px);
        n_py = roundup(n_py);
        // enforce soft-token budget: (n_px/merge)*(n_py/merge) ≤ max_soft, and patch budget.
        while (n_px / merge) * (n_py / merge) > c.max_soft || n_px * n_py > c.max_tokens {
            if n_px >= n_py {
                n_px = (n_px - merge).max(merge);
            } else {
                n_py = (n_py - merge).max(merge);
            }
        }
        while n_px * n_py < c.min_tokens {
            if n_px <= n_py {
                n_px += merge;
            } else {
                n_py += merge;
            }
        }
        (n_px, n_py)
    }

    /// Bicubic-resize `img` to `out_w × out_h`, to RGB float `[3, out_h, out_w]`, scaled to
    /// `[-1, 1]` (`pixel/255`, then `2x-1`; image_mean=0/std=1). Cubic convolution, a = -0.5.
    fn preprocess(&self, img: &Image, out_w: usize, out_h: usize) -> Vec<f32> {
        let mut out = vec![0f32; 3 * out_h * out_w];
        let (iw, ih) = (img.width, img.height);
        let sx = iw as f64 / out_w as f64;
        let sy = ih as f64 / out_h as f64;
        let at = |cx: i64, cy: i64, ch: usize| -> f64 {
            let x = cx.clamp(0, iw as i64 - 1) as usize;
            let y = cy.clamp(0, ih as i64 - 1) as usize;
            img.rgb[(y * iw + x) * 3 + ch] as f64
        };
        for oy in 0..out_h {
            let fy = (oy as f64 + 0.5) * sy - 0.5;
            let y0 = fy.floor() as i64;
            let ty = fy - y0 as f64;
            let wy = cubic_weights(ty);
            for ox in 0..out_w {
                let fx = (ox as f64 + 0.5) * sx - 0.5;
                let x0 = fx.floor() as i64;
                let tx = fx - x0 as f64;
                let wx = cubic_weights(tx);
                for ch in 0..3 {
                    let mut acc = 0.0f64;
                    for (j, wyj) in wy.iter().enumerate() {
                        let mut row = 0.0f64;
                        for (i, wxi) in wx.iter().enumerate() {
                            row += wxi * at(x0 - 1 + i as i64, y0 - 1 + j as i64, ch);
                        }
                        acc += wyj * row;
                    }
                    let v = (acc / 255.0).clamp(0.0, 1.0);
                    // [C, H, W] layout, scaled to [-1, 1]
                    out[ch * out_h * out_w + oy * out_w + ox] = (2.0 * v - 1.0) as f32;
                }
            }
        }
        out
    }
}

/// One-vector of ones of length `n` for weightless RMS norms, allocated fresh (small).
fn ones_hd_full(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<f32>> {
    Ok(s.clone_htod(&vec![1f32; n])?)
}

/// Cubic convolution weights for the 4 taps around a sample, offset `t` in [0,1), a = -0.5.
fn cubic_weights(t: f64) -> [f64; 4] {
    let a = -0.5;
    let w = |x: f64| -> f64 {
        let x = x.abs();
        if x <= 1.0 {
            (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0
        } else if x < 2.0 {
            a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
        } else {
            0.0
        }
    };
    [w(1.0 + t), w(t), w(1.0 - t), w(2.0 - t)]
}
