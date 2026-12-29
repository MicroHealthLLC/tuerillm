//! Test kit for the Ricursive Ripple-65B (`ricursive`) architecture: a tiny synthetic GGUF writer
//! and an independent, deliberately naive f32 reference forward.
//!
//! The forward is a direct transcription of `modeling_ricursive.py` (Ricursive's HF reference):
//!
//! ```text
//! x = embed[tok] * embed_scale ; x0 = x                       (value-residual source, all layers)
//! per layer:
//!   a  = rms(x, attn_norm)
//!   vi = x0 + sigmoid(lambda) * (a - x0)                      (torch.lerp(x0, a, w); a when no valres)
//!   q = Wq a, k = Wk a, v = Wv vi, g = Wg a
//!   q, k = per-head rms(q, q_norm), rms(k, k_norm)
//!   NEOX RoPE on q, k only on sliding-window layers (global layers are NoPE)
//!   o  = softmax(q k^T / sqrt(hd), causal, window 1024 on SWA layers) v
//!   x += rms(Wo (o * sigmoid(g)), post_attention_norm)
//!   f  = rms(x, ffn_norm) ; h = silu(min(Wg f, c)) * clamp(Wu f, -c, c) ; x += rms(Wd h, post_ffw_norm)
//! logits = Wout rms(x, output_norm)
//! ```
//!
//! Used by the `tllm-wgpu` CPU backend tests and the `tllm-cuda` GPU parity tests (which skip
//! without an NVIDIA driver) so both are checked against the same oracle.

use std::path::{Path, PathBuf};

use tllm_gguf::write::Builder;
use tllm_gguf::{GgmlType, Value};

/// How the per-layer value-residual blend is stored in the GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VresStyle {
    /// Raw `lambda` in `blk.N.attn_vres_lambda.weight` (`[1]`, f32); the runtime applies `sigmoid` and the
    /// clamp is `<arch>.swiglu_clamp` (llama.cpp mainline / AtomicChat GGUFs).
    Tensor,
    /// Pre-computed `sigmoid(lambda)` in `<arch>.attention.value_residual_blend` and the clamp in
    /// `<arch>.ffn_clamp_threshold` (the first community GGUFs, `ricursive.patch`).
    Metadata,
}

#[derive(Debug, Clone)]
pub struct RippleDims {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub vocab: usize,
    pub window: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub embed_scale: f32,
    /// SwiGLU clamp threshold (`0` = none).
    pub clamp: f32,
    pub value_residual: bool,
    /// Per layer: sliding-window (RoPE) layer; `false` = global NoPE layer.
    pub is_swa: Vec<bool>,
}

impl RippleDims {
    /// Production-shaped tiny model (head_dim 128 so the fused CUDA kernels run), 5 layers with
    /// global NoPE layers at 2 and 4, GQA 2 KV heads, small window so the sliding mask is exercised.
    pub fn tiny_gpu() -> Self {
        Self {
            hidden: 256,
            n_layers: 5,
            n_q: 4,
            n_kv: 2,
            head_dim: 128,
            n_ff: 256,
            vocab: 64,
            window: 6,
            rope_base: 10_000.0,
            eps: 1e-6,
            embed_scale: 16.0,
            clamp: 1.5,
            value_residual: true,
            is_swa: vec![true, true, false, true, false],
        }
    }

    /// Minimal CPU-test model (head_dim 8).
    pub fn tiny_cpu() -> Self {
        Self {
            hidden: 32,
            n_layers: 5,
            n_q: 4,
            n_kv: 2,
            head_dim: 8,
            n_ff: 64,
            vocab: 24,
            window: 3,
            rope_base: 10_000.0,
            eps: 1e-6,
            embed_scale: 32f32.sqrt(),
            clamp: 0.4,
            value_residual: true,
            is_swa: vec![true, true, false, true, false],
        }
    }
}

#[derive(Debug, Clone)]
pub struct RippleLayer {
    pub attn_norm: Vec<f32>,
    pub wq: Vec<f32>, // [n_q*hd rows][hidden]
    pub wk: Vec<f32>, // [n_kv*hd][hidden]
    pub wv: Vec<f32>,
    pub wg: Vec<f32>, // gate [n_q*hd][hidden]
    pub wo: Vec<f32>, // [hidden][n_q*hd]
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Vec<f32>, // [n_ff][hidden]
    pub ffn_up: Vec<f32>,
    pub ffn_down: Vec<f32>, // [hidden][n_ff]
    pub post_ffn_norm: Vec<f32>,
    /// Raw `value_res_lambda`.
    pub lambda: f32,
}

#[derive(Debug, Clone)]
pub struct RippleWeights {
    pub d: RippleDims,
    pub embd: Vec<f32>, // [vocab][hidden]
    pub layers: Vec<RippleLayer>,
    pub out_norm: Vec<f32>,
    pub output: Vec<f32>, // [vocab][hidden]
}

fn pattern(len: usize, seed: f32, amp: f32) -> Vec<f32> {
    (0..len).map(|i| ((i as f32 * 0.137 + seed * 1.731).sin() + 0.3 * (i as f32 * 0.071 + seed).cos()) * amp).collect()
}

fn norm_w(len: usize, seed: f32) -> Vec<f32> {
    (0..len).map(|i| 1.0 + 0.2 * ((i as f32 * 0.31 + seed).sin())).collect()
}

/// Round-trip through Q8_0 so the f32 reference sees exactly the weights the GGUF stores.
fn q8_roundtrip(v: &mut [f32]) {
    let mut bytes = Vec::new();
    crate::ops::quantize_q8_0(v, &mut bytes);
    crate::ops::dequant_gguf_row(GgmlType::Q8_0, &bytes, v).expect("q8 dequant");
}

impl RippleWeights {
    /// Deterministic weights. With `q8 = true` every 2-D matrix is Q8_0-representable.
    pub fn synthetic(d: RippleDims, q8: bool) -> Self {
        let (h, hd) = (d.hidden, d.head_dim);
        let (q_dim, kv_dim) = (d.n_q * hd, d.n_kv * hd);
        let mat = |len: usize, seed: f32, amp: f32| {
            let mut v = pattern(len, seed, amp);
            if q8 {
                q8_roundtrip(&mut v);
            }
            v
        };
        let embd = mat(d.vocab * h, 1.0, 0.5);
        let output = mat(d.vocab * h, 2.0, 0.3);
        let mut layers = Vec::new();
        for il in 0..d.n_layers {
            let s = 10.0 * (il as f32 + 1.0);
            layers.push(RippleLayer {
                attn_norm: norm_w(h, s),
                wq: mat(q_dim * h, s + 1.0, 0.12),
                wk: mat(kv_dim * h, s + 2.0, 0.12),
                wv: mat(kv_dim * h, s + 3.0, 0.12),
                wg: mat(q_dim * h, s + 4.0, 0.12),
                wo: mat(h * q_dim, s + 5.0, 0.08),
                q_norm: norm_w(hd, s + 6.0),
                k_norm: norm_w(hd, s + 7.0),
                post_attn_norm: norm_w(h, s + 8.0),
                ffn_norm: norm_w(h, s + 9.0),
                ffn_gate: mat(d.n_ff * h, s + 10.0, 0.25),
                ffn_up: mat(d.n_ff * h, s + 11.0, 0.25),
                ffn_down: mat(h * d.n_ff, s + 12.0, 0.1),
                post_ffn_norm: norm_w(h, s + 13.0),
                lambda: ((il as f32) * 0.9 - 1.2).sin() * 1.5,
            });
        }
        Self { out_norm: norm_w(h, 77.0), d, embd, layers, output }
    }

    /// `sigmoid(lambda)` of layer `il` (`None` without value residual).
    pub fn blend(&self, il: usize) -> Option<f32> {
        self.d.value_residual.then(|| 1.0 / (1.0 + (-self.layers[il].lambda).exp()))
    }

    /// Write the model as a `ricursive` GGUF. `quant`: `F32` or `Q8_0` storage of the 2-D matrices
    /// (`Q8_0` requires every row length to be a multiple of 32 and weights built with `q8 = true`).
    pub fn write_gguf(&self, dir: &Path, style: VresStyle, quant: GgmlType) -> PathBuf {
        let d = &self.d;
        let (h, hd) = (d.hidden as u64, d.head_dim);
        let (q_dim, kv_dim) = ((d.n_q * hd) as u64, (d.n_kv * hd) as u64);
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let qb = |v: &[f32]| -> Vec<u8> {
            if quant == GgmlType::Q8_0 {
                let mut o = Vec::new();
                crate::ops::quantize_q8_0(v, &mut o);
                o
            } else {
                f32b(v)
            }
        };
        let a = "ricursive";
        let mut b = Builder::new()
            .kv("general.architecture", Value::String(a.into()))
            .kv(&format!("{a}.block_count"), Value::U32(d.n_layers as u32))
            .kv(&format!("{a}.context_length"), Value::U32(4096))
            .kv(&format!("{a}.embedding_length"), Value::U32(d.hidden as u32))
            .kv(&format!("{a}.feed_forward_length"), Value::U32(d.n_ff as u32))
            .kv(&format!("{a}.attention.head_count"), Value::U32(d.n_q as u32))
            .kv(&format!("{a}.attention.head_count_kv"), Value::U32(d.n_kv as u32))
            .kv(&format!("{a}.attention.key_length"), Value::U32(hd as u32))
            .kv(&format!("{a}.attention.value_length"), Value::U32(hd as u32))
            .kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(d.eps))
            .kv(&format!("{a}.attention.sliding_window"), Value::U32(d.window as u32))
            .kv(
                &format!("{a}.attention.sliding_window_pattern"),
                Value::Array(d.is_swa.iter().map(|&v| Value::Bool(v)).collect()),
            )
            .kv(&format!("{a}.rope.freq_base"), Value::F32(d.rope_base))
            .kv(&format!("{a}.rope.dimension_count"), Value::U32(hd as u32))
            .kv(&format!("{a}.vocab_size"), Value::U32(d.vocab as u32))
            .kv(&format!("{a}.embedding_scale"), Value::F32(d.embed_scale));
        match style {
            VresStyle::Tensor => {
                if d.clamp > 0.0 {
                    b = b.kv(&format!("{a}.swiglu_clamp"), Value::F32(d.clamp));
                }
            }
            VresStyle::Metadata => {
                if d.clamp > 0.0 {
                    b = b.kv(&format!("{a}.ffn_clamp_threshold"), Value::F32(d.clamp));
                }
                if d.value_residual {
                    let blends: Vec<Value> = (0..d.n_layers).map(|il| Value::F32(self.blend(il).unwrap())).collect();
                    b = b.kv(&format!("{a}.attention.value_residual_blend"), Value::Array(blends));
                }
            }
        }
        b = b.tensor("token_embd.weight", &[h, d.vocab as u64], quant, qb(&self.embd));
        for (il, l) in self.layers.iter().enumerate() {
            let p = format!("blk.{il}");
            b = b
                .tensor(&format!("{p}.attn_norm.weight"), &[h], GgmlType::F32, f32b(&l.attn_norm))
                .tensor(&format!("{p}.attn_q.weight"), &[h, q_dim], quant, qb(&l.wq))
                .tensor(&format!("{p}.attn_k.weight"), &[h, kv_dim], quant, qb(&l.wk))
                .tensor(&format!("{p}.attn_v.weight"), &[h, kv_dim], quant, qb(&l.wv))
                .tensor(&format!("{p}.attn_gate.weight"), &[h, q_dim], quant, qb(&l.wg))
                .tensor(&format!("{p}.attn_output.weight"), &[q_dim, h], quant, qb(&l.wo))
                .tensor(&format!("{p}.attn_q_norm.weight"), &[hd as u64], GgmlType::F32, f32b(&l.q_norm))
                .tensor(&format!("{p}.attn_k_norm.weight"), &[hd as u64], GgmlType::F32, f32b(&l.k_norm))
                .tensor(&format!("{p}.post_attention_norm.weight"), &[h], GgmlType::F32, f32b(&l.post_attn_norm))
                .tensor(&format!("{p}.ffn_norm.weight"), &[h], GgmlType::F32, f32b(&l.ffn_norm))
                .tensor(&format!("{p}.ffn_gate.weight"), &[h, d.n_ff as u64], quant, qb(&l.ffn_gate))
                .tensor(&format!("{p}.ffn_up.weight"), &[h, d.n_ff as u64], quant, qb(&l.ffn_up))
                .tensor(&format!("{p}.ffn_down.weight"), &[d.n_ff as u64, h], quant, qb(&l.ffn_down))
                .tensor(&format!("{p}.post_ffw_norm.weight"), &[h], GgmlType::F32, f32b(&l.post_ffn_norm));
            if style == VresStyle::Tensor && d.value_residual {
                b = b.tensor(&format!("{p}.attn_vres_lambda.weight"), &[1], GgmlType::F32, f32b(&[l.lambda]));
            }
        }
        let bytes = b
            .tensor("output_norm.weight", &[h], GgmlType::F32, f32b(&self.out_norm))
            .tensor("output.weight", &[h, d.vocab as u64], quant, qb(&self.output))
            .build();
        std::fs::create_dir_all(dir).expect("create synthetic dir");
        let path = dir.join(format!("ripple-{:?}-{:?}.gguf", style, quant));
        std::fs::write(&path, bytes).expect("write synthetic gguf");
        path
    }

    /// Full-recompute logits for every position of `tokens` (`[tokens.len()][vocab]`).
    pub fn forward_logits(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let d = &self.d;
        let (h, hd) = (d.hidden, d.head_dim);
        let (nq, nkv) = (d.n_q, d.n_kv);
        let (q_dim, kv_dim) = (nq * hd, nkv * hd);
        let t_n = tokens.len();
        let mut x: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| self.embd[t as usize * h..(t as usize + 1) * h].iter().map(|v| v * d.embed_scale).collect())
            .collect();
        let x0 = x.clone();
        let half = hd / 2;
        for (il, l) in self.layers.iter().enumerate() {
            let swa = d.is_swa[il];
            let blend = self.blend(il);
            let mut qs = vec![vec![0f32; q_dim]; t_n];
            let mut ks = vec![vec![0f32; kv_dim]; t_n];
            let mut vs = vec![vec![0f32; kv_dim]; t_n];
            let mut gs = vec![vec![0f32; q_dim]; t_n];
            for t in 0..t_n {
                let a = rms(&x[t], &l.attn_norm, d.eps);
                let vi: Vec<f32> = match blend {
                    Some(w) => a.iter().zip(&x0[t]).map(|(&a, &z)| z + w * (a - z)).collect(),
                    None => a.clone(),
                };
                qs[t] = matvec(&l.wq, &a, q_dim, h);
                ks[t] = matvec(&l.wk, &a, kv_dim, h);
                vs[t] = matvec(&l.wv, &vi, kv_dim, h);
                gs[t] = matvec(&l.wg, &a, q_dim, h);
                for hh in 0..nq {
                    let r = rms(&qs[t][hh * hd..(hh + 1) * hd], &l.q_norm, d.eps);
                    qs[t][hh * hd..(hh + 1) * hd].copy_from_slice(&r);
                }
                for hh in 0..nkv {
                    let r = rms(&ks[t][hh * hd..(hh + 1) * hd], &l.k_norm, d.eps);
                    ks[t][hh * hd..(hh + 1) * hd].copy_from_slice(&r);
                }
                if swa {
                    for (vec, heads) in [(&mut qs[t], nq), (&mut ks[t], nkv)] {
                        for hh in 0..heads {
                            let base = hh * hd;
                            for k in 0..half {
                                let inv = 1.0 / (d.rope_base as f64).powf((2 * k) as f64 / hd as f64);
                                let ang = t as f64 * inv;
                                let (c, s) = (ang.cos() as f32, ang.sin() as f32);
                                let (x0, x1) = (vec[base + k], vec[base + half + k]);
                                vec[base + k] = x0 * c - x1 * s;
                                vec[base + half + k] = x0 * s + x1 * c;
                            }
                        }
                    }
                }
            }
            let group = nq / nkv;
            for t in 0..t_n {
                let mut attn = vec![0f32; q_dim];
                let lo = if swa { (t + 1).saturating_sub(d.window) } else { 0 };
                for hh in 0..nq {
                    let kvh = hh / group;
                    let q = &qs[t][hh * hd..(hh + 1) * hd];
                    let mut sc: Vec<f32> = (lo..=t)
                        .map(|kp| {
                            let k = &ks[kp][kvh * hd..(kvh + 1) * hd];
                            q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()
                        })
                        .collect();
                    let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut z = 0f32;
                    for s in &mut sc {
                        *s = (*s - m).exp();
                        z += *s;
                    }
                    for (i, kp) in (lo..=t).enumerate() {
                        let w = sc[i] / z;
                        let v = &vs[kp][kvh * hd..(kvh + 1) * hd];
                        for (o, vv) in attn[hh * hd..(hh + 1) * hd].iter_mut().zip(v) {
                            *o += w * vv;
                        }
                    }
                }
                for (o, g) in attn.iter_mut().zip(&gs[t]) {
                    *o *= 1.0 / (1.0 + (-g).exp());
                }
                let proj = matvec(&l.wo, &attn, h, q_dim);
                let pn = rms(&proj, &l.post_attn_norm, d.eps);
                for (xv, p) in x[t].iter_mut().zip(&pn) {
                    *xv += p;
                }
                // FFN
                let f = rms(&x[t], &l.ffn_norm, d.eps);
                let mut g = matvec(&l.ffn_gate, &f, d.n_ff, h);
                let mut u = matvec(&l.ffn_up, &f, d.n_ff, h);
                if d.clamp > 0.0 {
                    for v in &mut g {
                        *v = v.min(d.clamp);
                    }
                    for v in &mut u {
                        *v = v.clamp(-d.clamp, d.clamp);
                    }
                }
                let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
                let down = matvec(&l.ffn_down, &act, h, d.n_ff);
                let fnorm = rms(&down, &l.post_ffn_norm, d.eps);
                for (xv, p) in x[t].iter_mut().zip(&fnorm) {
                    *xv += p;
                }
            }
        }
        x.iter()
            .map(|row| {
                let n = rms(row, &self.out_norm, d.eps);
                matvec(&self.output, &n, d.vocab, h)
            })
            .collect()
    }
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * s * g).collect()
}

/// `w: [n_out][n_in]` row-major.
fn matvec(w: &[f32], x: &[f32], n_out: usize, n_in: usize) -> Vec<f32> {
    (0..n_out).map(|o| w[o * n_in..(o + 1) * n_in].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}
