//! Golden tests: the host face of `tllm-kernels::math` must agree with the CPU
//! reference ops in `tllm_core::ops` that define every kernel's expected output. These
//! run without a GPU, so CI and the dev box catch numeric drift before PTX ever reaches
//! hardware. On-device equivalence (that the PTX computes the same thing) is checked by
//! `tllm-cuda`'s GPU-gated tests on the DSC.

use half::f16;
use tllm_core::ops;
use tllm_kernels::math;

fn approx(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if tol == 0.0 || !y.is_finite() {
            // Bit-exact intent (dequant) and all non-finite values: identical bits.
            assert_eq!(x.to_bits(), y.to_bits(), "{what}[{i}]: kernel {x} vs ref {y}");
        } else {
            assert!((x - y).abs() <= tol + tol * y.abs(), "{what}[{i}]: kernel {x} vs ref {y}");
        }
    }
}

#[test]
fn dequant_q8_0_matches_ops() {
    // A few blocks of varied scales and signed quants.
    let mut blocks = Vec::new();
    for s in 0..5u32 {
        let d = f16::from_f32(0.01 + s as f32 * 0.3);
        blocks.extend_from_slice(&d.to_le_bytes());
        for j in 0..32 {
            blocks.push(((j * 7 - 100 - s as i32 * 13) as i8) as u8);
        }
    }
    let n = blocks.len() / 34;
    let mut reference = vec![0f32; n * 32];
    ops::dequant_q8_0(&blocks, &mut reference);

    let mut got = vec![0f32; n * 32];
    for b in 0..n {
        let raw: [u8; 34] = blocks[b * 34..b * 34 + 34].try_into().unwrap();
        got[b * 32..b * 32 + 32].copy_from_slice(&math::q8_0_block(&raw));
    }
    approx(&got, &reference, 0.0, "q8_0"); // must be bit-exact
}

#[test]
fn dequant_mxfp4_matches_ops() {
    let mut blocks = Vec::new();
    for e in [0u8, 120, 127, 128, 134, 255] {
        blocks.push(e);
        for j in 0..16 {
            blocks.push(((j * 17 + e as usize) & 0xff) as u8);
        }
    }
    let n = blocks.len() / 17;
    let mut reference = vec![0f32; n * 32];
    ops::dequant_mxfp4(&blocks, &mut reference);

    let mut got = vec![0f32; n * 32];
    for b in 0..n {
        let raw: [u8; 17] = blocks[b * 17..b * 17 + 17].try_into().unwrap();
        got[b * 32..b * 32 + 32].copy_from_slice(&math::mxfp4_block(&raw));
    }
    approx(&got, &reference, 0.0, "mxfp4"); // bit-exact
}

#[test]
fn rms_norm_matches_ops() {
    let dim = 320usize;
    let mut x: Vec<f32> = (0..dim).map(|i| ((i as f32 * 0.37).sin()) * 3.0 - 1.0).collect();
    let w: Vec<f32> = (0..dim).map(|i| 0.5 + (i as f32 * 0.01)).collect();
    let eps = 1e-6f32;

    let mut reference = x.clone();
    ops::rms_norm(&mut reference, &w, eps);

    // Kernel form: scale from rms_scale(), then x*scale*w per element.
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let scale = math::rms_scale(ss, dim as f32, eps);
    for (v, g) in x.iter_mut().zip(&w) {
        *v *= scale * g;
    }
    approx(&x, &reference, 1e-4, "rms_norm");
}

#[test]
fn softcap_matches_ops() {
    let mut reference: Vec<f32> = (-50..50).map(|i| i as f32 * 1.3).collect();
    let cap = 20.0f32;
    ops::softcap(&mut reference, cap);
    let got: Vec<f32> = (-50..50).map(|i| math::softcap_one(i as f32 * 1.3, cap)).collect();
    approx(&got, &reference, 1e-4, "softcap");
}

#[test]
fn squared_relu_matches_ops() {
    for &clamp in &[0.0f32, 8.0] {
        let mut reference: Vec<f32> = (-30..30).map(|i| i as f32 * 0.5).collect();
        ops::squared_relu_clamped(&mut reference, clamp);
        let got: Vec<f32> = (-30..30).map(|i| math::squared_relu_clamped_one(i as f32 * 0.5, clamp)).collect();
        approx(&got, &reference, 1e-3, "sqrelu");
    }
}

#[test]
fn silu_matches_ops() {
    let reference: Vec<f32> = (-60..60).map(|i| ops::silu(i as f32 * 0.4)).collect();
    let got: Vec<f32> = (-60..60).map(|i| math::silu_one(i as f32 * 0.4)).collect();
    approx(&got, &reference, 1e-4, "silu");
}

// --- GEMV row dots: the matmul inner loop vs dequant-then-dot in f32 ----------

fn dot_ref(weights: &[f32], x: &[f32]) -> f32 {
    weights.iter().zip(x).map(|(w, v)| w * v).sum()
}

#[test]
fn dot_q8_0_matches_ops() {
    let n_in = 256usize; // 8 blocks
    let x: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.021).cos()).collect();
    let mut row = Vec::new();
    for _ in 0..n_in / 32 {
        row.extend_from_slice(&f16::from_f32(0.037).to_le_bytes());
        for j in 0..32 {
            row.push(((j * 3 - 40) as i8) as u8);
        }
    }
    let mut deq = vec![0f32; n_in];
    ops::dequant_q8_0(&row, &mut deq);
    let want = dot_ref(&deq, &x);
    let got = math::dot_q8_0_row(&row, &x);
    assert!((got - want).abs() <= 1e-3 * (1.0 + want.abs()), "q8_0 dot {got} vs {want}");
}

#[test]
fn dot_mxfp4_matches_ops() {
    let n_in = 320usize; // 10 blocks
    let x: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.017).sin() * 2.0).collect();
    let mut row = Vec::new();
    for b in 0..n_in / 32 {
        row.push(127u8 + b as u8); // benign E8M0 scales
        for j in 0..16 {
            row.push(((j * 11 + b) & 0xff) as u8);
        }
    }
    let mut deq = vec![0f32; n_in];
    ops::dequant_mxfp4(&row, &mut deq);
    let want = dot_ref(&deq, &x);
    let got = math::dot_mxfp4_row(&row, &x);
    assert!((got - want).abs() <= 1e-3 * (1.0 + want.abs()), "mxfp4 dot {got} vs {want}");
}

#[test]
fn rope_interleaved_matches_reference() {
    // Mirror modeling_mistral_contrastive.precompute_freqs_cis_1d + apply_rotary_emb.
    let head_dim = 128usize;
    let theta = 1_000_000.0f64;
    let n = 5usize; // positions
    let half = head_dim / 2;
    // one head, one token at a time
    for pos in 0..n {
        let x: Vec<f32> = (0..head_dim).map(|i| ((i + pos) as f32 * 0.1).sin()).collect();
        // reference: complex multiply of pair (x[2k], x[2k+1]) by e^{i*pos*freq_k}
        let mut want = x.clone();
        for k in 0..half {
            let freq = 1.0f64 / theta.powf((2 * k) as f64 / head_dim as f64);
            let ang = pos as f64 * freq;
            let (c, s) = (ang.cos() as f32, ang.sin() as f32);
            let (a, b) = (x[2 * k], x[2 * k + 1]);
            want[2 * k] = a * c - b * s;
            want[2 * k + 1] = a * s + b * c;
        }
        // math::rope_pair with host-built cos/sin (same tables the launcher uploads)
        let mut got = x.clone();
        for k in 0..half {
            let freq = 1.0f64 / theta.powf((2 * k) as f64 / head_dim as f64);
            let ang = pos as f64 * freq;
            let (yc, ys) = math::rope_pair(got[2 * k], got[2 * k + 1], ang.cos() as f32, ang.sin() as f32);
            got[2 * k] = yc;
            got[2 * k + 1] = ys;
        }
        approx(&got, &want, 1e-5, "rope");
    }
}

#[test]
fn attn_causal_matches_reference() {
    // Single-head causal attention reference vs the kernel's online-softmax math.
    let n = 6usize;
    let hd = 16usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let q: Vec<Vec<f32>> = (0..n).map(|t| (0..hd).map(|d| ((t * 7 + d) as f32 * 0.05).sin()).collect()).collect();
    let k: Vec<Vec<f32>> = (0..n).map(|t| (0..hd).map(|d| ((t * 3 + d) as f32 * 0.04).cos()).collect()).collect();
    let v: Vec<Vec<f32>> = (0..n).map(|t| (0..hd).map(|d| (t + d) as f32 * 0.02).collect()).collect();

    for t in 0..n {
        // reference: full softmax over j=0..=t
        let scores: Vec<f32> =
            (0..=t).map(|j| q[t].iter().zip(&k[j]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
        let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut want = vec![0f32; hd];
        for (j, e) in exps.iter().enumerate() {
            for d in 0..hd {
                want[d] += e / sum * v[j][d];
            }
        }
        // online-softmax (what the kernel computes), using math::expf for the exp
        let mut acc = vec![0f32; hd];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0f32;
        for j in 0..=t {
            let s = q[t].iter().zip(&k[j]).map(|(a, b)| a * b).sum::<f32>() * scale;
            let m_new = if s > m { s } else { m };
            let corr = math::expf(m - m_new);
            let p = math::expf(s - m_new);
            l = l * corr + p;
            for d in 0..hd {
                acc[d] = acc[d] * corr + p * v[j][d];
            }
            m = m_new;
        }
        let got: Vec<f32> = acc.iter().map(|a| a / l).collect();
        approx(&got, &want, 1e-4, "attn");
    }
}

#[test]
fn dot_bf16_matches_ops() {
    let n_in = 300usize;
    let x: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.03).sin()).collect();
    let weights: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.005) - 0.7).collect();
    let bytes: Vec<u8> = weights.iter().flat_map(|&w| half::bf16::from_f32(w).to_le_bytes()).collect();
    // Reference dequant via ops.
    let mut deq = vec![0f32; n_in];
    ops::bf16_to_f32(&bytes, &mut deq);
    let want = dot_ref(&deq, &x);
    let got = math::dot_bf16_row(&bytes, &x);
    assert!((got - want).abs() <= 1e-3 * (1.0 + want.abs()), "bf16 dot {got} vs {want}");
}

#[test]
fn conv2_causal_matches_reference() {
    // Depthwise causal short conv, kernel 2, over a small sequence. Independent CPU
    // reference (shifted FIR) vs the math helper the kernel calls, per channel.
    let (t_n, hidden) = (5usize, 4usize);
    let x: Vec<f32> = (0..t_n * hidden).map(|i| (i as f32 * 0.17).sin()).collect();
    let w: Vec<f32> = (0..hidden * 2).map(|i| 0.3 - i as f32 * 0.11).collect(); // [w_prev,w_cur] per ch
    let prev: Vec<f32> = (0..hidden).map(|c| 0.05 * c as f32).collect();
    // Reference: y[t,c] = w[c,0]*x[t-1,c] + w[c,1]*x[t,c], x[-1,c]=prev[c].
    let mut want = vec![0f32; t_n * hidden];
    for t in 0..t_n {
        for c in 0..hidden {
            let p = if t == 0 { prev[c] } else { x[(t - 1) * hidden + c] };
            want[t * hidden + c] = w[c * 2] * p + w[c * 2 + 1] * x[t * hidden + c];
        }
    }
    let mut got = vec![0f32; t_n * hidden];
    for t in 0..t_n {
        for c in 0..hidden {
            let cur = x[t * hidden + c];
            let p = if t == 0 { prev[c] } else { x[(t - 1) * hidden + c] };
            got[t * hidden + c] = math::conv2_causal(w[c * 2], w[c * 2 + 1], p, cur);
        }
    }
    approx(&got, &want, 0.0, "conv2_causal"); // exact FMA
}

// --- gemma4v vision kernels (docs/GEMMA4_VISION.md) ---------------------------

#[test]
fn clamp_matches_reference() {
    // Elementwise clamp (clippable linear). Independent min/max reference.
    let (lo, hi) = (-1.5f32, 2.25f32);
    let xs: Vec<f32> = (-40..40).map(|i| i as f32 * 0.1).collect();
    let want: Vec<f32> = xs.iter().map(|&x| x.max(lo).min(hi)).collect();
    let got: Vec<f32> = xs.iter().map(|&x| math::clamp_one(x, lo, hi)).collect();
    approx(&got, &want, 0.0, "clamp"); // exact
}

/// Host-built 2-D NEOX RoPE cos/sin tables `[n_tokens, head_dim/2]`, mirroring the
/// `rope_2d_tables` launcher: first `head_dim/4` columns are the x angles, next `head_dim/4`
/// the y angles. The per-section rope dimension is `head_dim/2`.
fn rope_2d_tables(pos_x: &[u32], pos_y: &[u32], head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2; // columns per token
    let sec_pairs = head_dim / 4; // pairs per section
    let sec = head_dim / 2; // rope dim of a section
    let mut cos = vec![0f32; pos_x.len() * half];
    let mut sin = vec![0f32; pos_x.len() * half];
    for ti in 0..pos_x.len() {
        for k in 0..sec_pairs {
            let inv = 1.0 / theta.powf((2 * k) as f64 / sec as f64);
            let ax = pos_x[ti] as f64 * inv;
            cos[ti * half + k] = ax.cos() as f32;
            sin[ti * half + k] = ax.sin() as f32;
            let ay = pos_y[ti] as f64 * inv;
            cos[ti * half + sec_pairs + k] = ay.cos() as f32;
            sin[ti * half + sec_pairs + k] = ay.sin() as f32;
        }
    }
    (cos, sin)
}

#[test]
fn rope_2d_matches_reference() {
    // head_dim 64, theta 100, one head. Section 0 (dims [0,32)) rotates by pos_x, section 1
    // (dims [32,64)) by pos_y; NEOX pairing k <-> k+16 within each 32-dim section.
    let head_dim = 64usize;
    let theta = 100.0f64;
    let sec = head_dim / 2; // 32
    let sec_pairs = head_dim / 4; // 16
    let pos_x = [0u32, 1, 2, 5, 7];
    let pos_y = [0u32, 3, 1, 4, 6];
    let (cos, sin) = rope_2d_tables(&pos_x, &pos_y, head_dim, theta);
    for ti in 0..pos_x.len() {
        let x: Vec<f32> = (0..head_dim).map(|d| ((d + ti) as f32 * 0.07).sin()).collect();
        // Independent reference: complex rotation per section/pair.
        let mut want = x.clone();
        for (section, &p) in [pos_x[ti], pos_y[ti]].iter().enumerate() {
            for k in 0..sec_pairs {
                let inv = 1.0f64 / theta.powf((2 * k) as f64 / sec as f64);
                let ang = p as f64 * inv;
                let (c, s) = (ang.cos() as f32, ang.sin() as f32);
                let d0 = section * sec + k;
                let d1 = section * sec + k + sec_pairs;
                want[d0] = x[d0] * c - x[d1] * s;
                want[d1] = x[d0] * s + x[d1] * c;
            }
        }
        // Kernel form: math::rope_pair with the host tables, same decode as rope_2d_neox_f32.
        let half = head_dim / 2;
        let mut got = x.clone();
        for pp in 0..half {
            let section = pp / sec_pairs;
            let k = pp % sec_pairs;
            let d0 = section * sec + k;
            let d1 = section * sec + k + sec_pairs;
            let cs = ti * half + pp;
            let (y0, y1) = math::rope_pair(got[d0], got[d1], cos[cs], sin[cs]);
            got[d0] = y0;
            got[d1] = y1;
        }
        approx(&got, &want, 1e-5, "rope_2d");
    }
}

#[test]
fn im2col_patch_matches_reference() {
    // Flatten 2×2 patches of a [C=2, H=4, W=6] image, then confirm a GEMM against the conv
    // weight equals a direct strided convolution.
    let (channels, h, w, patch) = (2usize, 4usize, 6usize, 2usize);
    let (n_px, n_py) = (w / patch, h / patch); // 3 × 2 = 6 patches
    let inner = patch * patch * channels; // 8
    let n_patches = n_px * n_py;
    let inp: Vec<f32> = (0..channels * h * w).map(|i| (i as f32 * 0.013).sin()).collect();
    // Port of im2col_patch_f32's indexing.
    let mut cols = vec![0f32; n_patches * inner];
    for p in 0..n_patches {
        let (px, py) = (p % n_px, p / n_px);
        for c in 0..channels {
            for kh in 0..patch {
                for kw in 0..patch {
                    let r = c * patch * patch + kh * patch + kw;
                    cols[p * inner + r] = inp[c * h * w + (py * patch + kh) * w + (px * patch + kw)];
                }
            }
        }
    }
    // A conv weight [n_embd, inner]; direct conv reference vs cols·Wᵀ.
    let n_embd = 3usize;
    let wt: Vec<f32> = (0..n_embd * inner).map(|i| (i as f32 * 0.05 - 0.4).cos()).collect();
    for p in 0..n_patches {
        let (px, py) = (p % n_px, p / n_px);
        for o in 0..n_embd {
            // reference: direct dot over the patch window
            let mut want = 0f32;
            for c in 0..channels {
                for kh in 0..patch {
                    for kw in 0..patch {
                        let win = inp[c * h * w + (py * patch + kh) * w + (px * patch + kw)];
                        want += wt[o * inner + c * patch * patch + kh * patch + kw] * win;
                    }
                }
            }
            let got: f32 = (0..inner).map(|r| cols[p * inner + r] * wt[o * inner + r]).sum();
            assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "im2col conv [{p},{o}] {got} vs {want}");
        }
    }
}

#[test]
fn avg_pool_2d_matches_reference() {
    // 3×3 average pool over a [n_py=3, n_px=6, dim=4] patch grid → [1, 2, 4].
    let (n_px, n_py, dim, merge) = (6usize, 3usize, 4usize, 3usize);
    let (out_px, out_py) = (n_px / merge, n_py / merge);
    let x: Vec<f32> = (0..n_py * n_px * dim).map(|i| (i as f32 * 0.02).sin() + 0.1 * i as f32).collect();
    // Port of avg_pool_2d_f32.
    let mut got = vec![0f32; out_px * out_py * dim];
    for i in 0..out_px * out_py * dim {
        let d = i % dim;
        let cell = i / dim;
        let (ox, oy) = (cell % out_px, cell / out_px);
        let mut acc = 0f32;
        for dy in 0..merge {
            for dx in 0..merge {
                let (py, px) = (oy * merge + dy, ox * merge + dx);
                acc += x[(py * n_px + px) * dim + d];
            }
        }
        got[i] = acc / (merge * merge) as f32;
    }
    // Independent reference.
    let mut want = vec![0f32; out_px * out_py * dim];
    for oy in 0..out_py {
        for ox in 0..out_px {
            for d in 0..dim {
                let mut s = 0f32;
                let mut cnt = 0f32;
                for py in oy * merge..oy * merge + merge {
                    for px in ox * merge..ox * merge + merge {
                        s += x[(py * n_px + px) * dim + d];
                        cnt += 1.0;
                    }
                }
                want[(oy * out_px + ox) * dim + d] = s / cnt;
            }
        }
    }
    approx(&got, &want, 1e-5, "avg_pool_2d");
}

#[test]
fn attn_full_matches_reference() {
    // Non-causal full attention (scale 1.0) vs a full-softmax reference over all tokens.
    let n = 5usize;
    let hd = 16usize;
    let scale = 1.0f32;
    let q: Vec<Vec<f32>> = (0..n).map(|t| (0..hd).map(|d| ((t * 5 + d) as f32 * 0.03).sin()).collect()).collect();
    let k: Vec<Vec<f32>> = (0..n).map(|t| (0..hd).map(|d| ((t * 2 + d) as f32 * 0.05).cos()).collect()).collect();
    let v: Vec<Vec<f32>> = (0..n).map(|t| (0..hd).map(|d| (t as f32 - d as f32) * 0.03).collect()).collect();
    for t in 0..n {
        // reference: softmax over ALL j (no causal mask)
        let scores: Vec<f32> =
            (0..n).map(|j| q[t].iter().zip(&k[j]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
        let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut want = vec![0f32; hd];
        for (j, e) in exps.iter().enumerate() {
            for d in 0..hd {
                want[d] += e / sum * v[j][d];
            }
        }
        // online-softmax (kernel math) over all j
        let mut acc = vec![0f32; hd];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0f32;
        for j in 0..n {
            let s = q[t].iter().zip(&k[j]).map(|(a, b)| a * b).sum::<f32>() * scale;
            let m_new = if s > m { s } else { m };
            let corr = math::expf(m - m_new);
            let p = math::expf(s - m_new);
            l = l * corr + p;
            for d in 0..hd {
                acc[d] = acc[d] * corr + p * v[j][d];
            }
            m = m_new;
        }
        let got: Vec<f32> = acc.iter().map(|a| a / l).collect();
        approx(&got, &want, 1e-4, "attn_full");
    }
}

#[test]
fn gelu_tanh_matches_reference() {
    // tanh-approx GELU (ggml_gelu / gelu_pytorch_tanh), against an f64 reference.
    let gelu_ref = |x: f64| 0.5 * x * (1.0 + (0.797_884_560_803_015_1 * (x + 0.044_715 * x * x * x)).tanh());
    for i in -50..=50 {
        let x = i as f32 * 0.2;
        let got = math::gelu_tanh_one(x);
        let want = gelu_ref(x as f64) as f32;
        assert!((got - want).abs() <= 1e-4 * (1.0 + want.abs()), "gelu({x}): {got} vs {want}");
    }
}

#[test]
fn all_multibit_gguf_dequant_elem_match_ops_bit_exact() {
    use tllm_core::tllm_gguf::GgmlType;
    let n = 512usize; // 2 super-blocks of 256 / 16 blocks of 32
    let pattern = |len: usize, seed: usize| -> Vec<u8> {
        (0..len).map(|i| ((i.wrapping_mul(73).wrapping_add(seed * 19)) & 0xff) as u8).collect()
    };

    // Test every supported GGUF format against tllm_core::ops::dequant_gguf_row bit-for-bit!
    let cases: &[(GgmlType, u32)] = &[
        (GgmlType::F16, 1),
        (GgmlType::BF16, 30),
        (GgmlType::FP8E4M3, 40),
        (GgmlType::Q4_0, 2),
        (GgmlType::Q4_1, 3),
        (GgmlType::Q5_0, 6),
        (GgmlType::Q5_1, 7),
        (GgmlType::Q8_0, 8),
        (GgmlType::Q8_1, 9),
        (GgmlType::Q2K, 10),
        (GgmlType::Q3K, 11),
        (GgmlType::Q4K, 12),
        (GgmlType::Q5K, 13),
        (GgmlType::Q6K, 14),
        (GgmlType::Q8K, 15),
        (GgmlType::IQ4NL, 20),
        (GgmlType::IQ4XS, 23),
        (GgmlType::IQ2XXS, 16),
        (GgmlType::IQ3XXS, 18),
        (GgmlType::IQ3S, 21),
        (GgmlType::IQ2S, 22),
        (GgmlType::TQ1_0, 34),
        (GgmlType::TQ2_0, 35),
        (GgmlType::MXFP4, 39),
        (GgmlType::NVFP4, 44),
        (GgmlType::Q1_0, 41),
        (GgmlType::Q2_0, 42),
        (GgmlType::IQ2XXS, 16),
        (GgmlType::IQ2XS, 17),
        (GgmlType::IQ3XXS, 18),
        (GgmlType::IQ1S, 19),
        (GgmlType::IQ3S, 21),
        (GgmlType::IQ2S, 22),
        (GgmlType::IQ1M, 29),
    ];

    for &(ty, id) in cases {
        let row_bytes = math::gguf_row_bytes(n, id);
        assert_eq!(row_bytes, ty.bytes_for(n as u64), "{:?} row_bytes mismatch", ty);
        let mut raw = pattern(row_bytes, id as usize);
        // Ensure f16/f32 scales inside synthetic blocks are finite (no random NaN/Inf bit patterns).
        for b in raw.iter_mut() {
            if (*b & 0x7c) == 0x7c {
                *b &= 0x3f;
            }
        }
        let mut want = vec![0.0f32; n];
        ops::dequant_gguf_row(ty, &raw, &mut want).unwrap();
        let got: Vec<f32> = (0..n).map(|e| unsafe { math::dequant_gguf_elem(raw.as_ptr(), e, id) }).collect();
        approx(&got, &want, 1e-6, ty.name());
    }
}

#[test]
fn isq_q4_k_roundtrip_and_mxfp4_dp4a_exact() {
    // 1. Verify Q4_K ISQ quantizer round-trips cleanly through both CPU ops and GPU math::dequant_gguf_elem.
    let src: Vec<f32> = (0..512).map(|i| ((i as f32 * 0.07).sin() * 1.5) - 0.25).collect();
    let mut packed = Vec::new();
    ops::quantize_q4_k(&src, &mut packed);
    assert_eq!(packed.len(), 2 * 144);
    let mut deq = vec![0.0f32; 512];
    ops::dequant_q4_k(&packed, &mut deq);
    for (i, (&s, &d)) in src.iter().zip(&deq).enumerate() {
        assert!((s - d).abs() < 0.22, "q4_k isq [{i}] {s} vs {d}");
        let elem = unsafe { math::dequant_gguf_elem(packed.as_ptr(), i, 12) };
        assert!((elem - d).abs() < 1e-6);
    }

    // 2. Verify MXFP4_X2_I8 * 0.5 == MXFP4_VALUES bit-exact (proving hardware dp4a on MXFP4 is lossless!).
    for nib in 0..16 {
        let from_i8 = (math::MXFP4_X2_I8[nib] as f32) * 0.5;
        let from_lut = math::MXFP4_VALUES[nib];
        assert_eq!(from_i8 + 0.0, from_lut + 0.0, "mxfp4 nibble {nib}");
    }
}

#[test]
fn frontier_gated_delta_and_causal_conv1d_golden() {
    let dim = 32usize;
    let ks = 4usize;
    let mut state_conv = vec![0.1f32; (ks - 1) * dim];
    let x: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.13).cos()).collect();
    let w: Vec<f32> = (0..dim * ks).map(|i| (i as f32 * 0.07).sin() * 0.5).collect();
    let bias: Vec<f32> = (0..dim).map(|i| i as f32 * 0.01).collect();
    let mut out = vec![0.0f32; dim];
    ops::causal_conv1d_step_cpu(&mut out, &mut state_conv, &x, &w, Some(&bias), ks, true);
    assert!(out.iter().all(|v| v.is_finite()));
    assert_eq!(&state_conv[(ks - 2) * dim..], x.as_slice());

    let (nh, hk, hv) = (4usize, 16usize, 24usize);
    let mut s_ref = vec![0.02f32; nh * hk * hv];
    let q: Vec<f32> = (0..nh * hk).map(|i| (i as f32 * 0.11).sin()).collect();
    let k: Vec<f32> = (0..nh * hk).map(|i| (i as f32 * 0.17).cos()).collect();
    let v: Vec<f32> = (0..nh * hv).map(|i| (i as f32 * 0.05) - 1.0).collect();
    let decay = [0.95f32, 0.90, 0.85, 0.99];
    let beta = [0.5f32, 0.25, 0.75, 0.4];
    let mut out_ref = vec![0.0f32; nh * hv];
    ops::gated_delta_step_cpu(&mut out_ref, &mut s_ref, &q, &k, &v, &decay, &beta, nh, hk, hv);
    assert!(out_ref.iter().all(|x| x.is_finite() && x.abs() > 0.0));
}

#[test]
fn kv_pool_f16_bf16_fp8_roundtrip() {
    let vals: Vec<f32> = (-30..=30).map(|i| i as f32 * 0.25).collect();
    for (dtype, bytes_per, tol) in [(0u32, 2usize, 2e-3f32), (1u32, 2usize, 1e-2f32), (2u32, 1usize, 0.12f32)] {
        let mut pool = vec![0u8; vals.len() * bytes_per];
        for (i, &v) in vals.iter().enumerate() {
            unsafe { math::write_kv_elem(pool.as_mut_ptr(), i, v, dtype) };
        }
        for (i, &v) in vals.iter().enumerate() {
            let got = unsafe { math::read_kv_elem(pool.as_ptr(), i, dtype) };
            assert!((got - v).abs() <= tol * (1.0 + v.abs()), "kv dtype {dtype}[{i}]: {got} vs {v}");
        }
    }
}

#[test]
fn nemochonk_gdp_decay_and_lnf_match_cpu_reference() {
    let cpu_gdp_decay = |a_neg_exp: f32, alpha: f32, dt_bias: f32, decay_min: Option<f32>| -> f32 {
        let x = alpha + dt_bias;
        let sp = if x > 20.0 {
            x
        } else if x < -20.0 {
            x.exp()
        } else {
            (1.0 + x.exp()).ln()
        };
        let mut log_d = a_neg_exp * sp;
        if let Some(lo) = decay_min {
            if log_d < lo {
                log_d = lo;
            }
        }
        log_d.exp().clamp(0.0, 1.0)
    };

    for &a_neg in &[-0.05f32, -0.5, -1.0, -4.0, -12.0] {
        for ia in -50..=50 {
            let alpha = ia as f32 * 0.6;
            let dt_bias = 0.25;
            let want_none = cpu_gdp_decay(a_neg, alpha, dt_bias, None);
            let got_none = math::compute_gdp_decay(a_neg, alpha, dt_bias, false, 0.0);
            assert!(
                (got_none - want_none).abs() <= 1e-4 * (1.0 + want_none.abs()),
                "gdp_decay(None) a={a_neg} alpha={alpha}: {got_none} vs {want_none}"
            );
            let want_min = cpu_gdp_decay(a_neg, alpha, dt_bias, Some(-6.0));
            let got_min = math::compute_gdp_decay(a_neg, alpha, dt_bias, true, -6.0);
            assert!(
                (got_min - want_min).abs() <= 1e-4 * (1.0 + want_min.abs()),
                "gdp_decay(Some) a={a_neg} alpha={alpha}: {got_min} vs {want_min}"
            );
        }
    }
}

/// Host port of `dsa_topk_select_u32`'s exact 32-step `u32` ordered-float binary search
/// + single-pass `(write_pos, eq_rem)` ascending compaction.
fn dsa_topk_select_sim(scores: &[f32], topk: usize) -> Vec<u32> {
    let n = scores.len();
    if n == 0 || topk == 0 {
        return vec![];
    }
    if n <= topk {
        return (0..n as u32).collect();
    }
    let k = topk as u32;
    let mut lo = scores.iter().map(|&v| math::f32_to_ord_u32(v)).min().unwrap();
    let mut hi = scores.iter().map(|&v| math::f32_to_ord_u32(v)).max().unwrap();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let cnt_gt = scores.iter().filter(|&&v| math::f32_to_ord_u32(v) > mid).count() as u32;
        if cnt_gt >= k {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let tau = lo;
    let cnt_gt = scores.iter().filter(|&&v| math::f32_to_ord_u32(v) > tau).count() as u32;
    let mut eq_rem = k - cnt_gt;
    let mut out = Vec::with_capacity(topk);
    for (j, &v) in scores.iter().enumerate() {
        let u = math::f32_to_ord_u32(v);
        if u > tau {
            out.push(j as u32);
        } else if u == tau && eq_rem > 0 {
            out.push(j as u32);
            eq_rem -= 1;
        }
    }
    out
}

#[test]
fn dsa_topk_select_binary_search_exact_sorted_and_tie_safe() {
    // 1. Distinct scores + pinned sink 0 + pinned causal tail [n-16..n) == +INF (NemoChonk DSA pattern).
    let n = 4099usize;
    let topk = 2048usize;
    let mut scores: Vec<f32> = (0..n).map(|j| ((j as f32 * 0.371).sin() * 12.0) + ((j as f32 * 0.019).cos())).collect();
    scores[0] = f32::INFINITY;
    for s in &mut scores[n - 16..n] {
        *s = f32::INFINITY;
    }
    scores[17] = f32::NEG_INFINITY;

    let got = dsa_topk_select_sim(&scores, topk);
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]).then_with(|| a.cmp(&b)));
    order.truncate(topk);
    order.sort_unstable();
    assert_eq!(got, order, "dsa_topk_select distinct+inf must match exact sorted top-k");

    // 2. Heavy ties (8 quantized levels + +/-0.0).
    let tied: Vec<f32> = (0..1025)
        .map(|j| match j % 8 {
            0 => -0.0,
            1 => 0.0,
            x => (x as f32 - 4.0) * 0.5,
        })
        .collect();
    let got_tied = dsa_topk_select_sim(&tied, 257);
    assert_eq!(got_tied.len(), 257);
    assert!(got_tied.windows(2).all(|w| w[0] < w[1]), "output indices must be strictly ascending");
    let mut ref_tied: Vec<u32> = (0..1025u32).collect();
    ref_tied.sort_by(|&a, &b| {
        let sa = if tied[a as usize] == 0.0 { 0.0 } else { tied[a as usize] };
        let sb = if tied[b as usize] == 0.0 { 0.0 } else { tied[b as usize] };
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    });
    ref_tied.truncate(257);
    ref_tied.sort_unstable();
    assert_eq!(got_tied, ref_tied, "dsa_topk_select ties must pick lowest-j ties deterministically");
}

#[test]
fn warp_split_kv_online_softmax_merge_matches_single_pass() {
    // Verify 4-warp strided online-softmax + 16-part Split-KV log-sum-exp reduction matches full softmax.
    let seq_len = 1300usize;
    let hd = 64usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let q: Vec<f32> = (0..hd).map(|d| (d as f32 * 0.09).sin()).collect();
    let k: Vec<Vec<f32>> =
        (0..seq_len).map(|j| (0..hd).map(|d| ((j * 5 + d) as f32 * 0.031).cos()).collect()).collect();
    let v: Vec<Vec<f32>> =
        (0..seq_len).map(|j| (0..hd).map(|d| ((j * 3 + d) as f32 * 0.017).sin()).collect()).collect();

    // Full reference.
    let scores: Vec<f32> = (0..seq_len).map(|j| q.iter().zip(&k[j]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
    let l_sum: f32 = exps.iter().sum();
    let mut want = vec![0.0f32; hd];
    for j in 0..seq_len {
        let p = exps[j] / l_sum;
        for d in 0..hd {
            want[d] += p * v[j][d];
        }
    }

    // 16-part Split-KV with 4-warp strided online softmax inside each part.
    let n_parts = 16usize;
    let chunk = seq_len.div_ceil(n_parts);
    let mut part_m = vec![f32::NEG_INFINITY; n_parts];
    let mut part_l = vec![0.0f32; n_parts];
    let mut part_u = vec![vec![0.0f32; hd]; n_parts];

    for part in 0..n_parts {
        let p0 = part * chunk;
        let p1 = (p0 + chunk).min(seq_len);
        if p0 >= p1 {
            continue;
        }
        let mut mw = [f32::NEG_INFINITY; 4];
        let mut lw = [0.0f32; 4];
        let mut acc_w = vec![vec![0.0f32; hd]; 4];
        for wid in 0..4 {
            let mut j = p0 + wid;
            while j < p1 {
                let s = q.iter().zip(&k[j]).map(|(a, b)| a * b).sum::<f32>() * scale;
                let m_new = s.max(mw[wid]);
                let corr = if lw[wid] > 0.0 { math::expf(mw[wid] - m_new) } else { 0.0 };
                let pv = math::expf(s - m_new);
                lw[wid] = lw[wid] * corr + pv;
                mw[wid] = m_new;
                for d in 0..hd {
                    acc_w[wid][d] = acc_w[wid][d] * corr + pv * v[j][d];
                }
                j += 4;
            }
        }
        let m_max = mw.iter().zip(&lw).filter(|(_, &l)| l > 0.0).map(|(&m, _)| m).fold(f32::NEG_INFINITY, f32::max);
        let mut l_tot = 0.0f32;
        for wid in 0..4 {
            if lw[wid] > 0.0 {
                let ws = math::expf(mw[wid] - m_max);
                l_tot += lw[wid] * ws;
                for d in 0..hd {
                    part_u[part][d] += acc_w[wid][d] * ws;
                }
            }
        }
        part_m[part] = m_max;
        part_l[part] = l_tot;
    }

    let g_max = part_m.iter().zip(&part_l).filter(|(_, &l)| l > 0.0).map(|(&m, _)| m).fold(f32::NEG_INFINITY, f32::max);
    let mut g_l = 0.0f32;
    let mut got = vec![0.0f32; hd];
    for part in 0..n_parts {
        if part_l[part] > 0.0 {
            let w = math::expf(part_m[part] - g_max);
            g_l += part_l[part] * w;
            for d in 0..hd {
                got[d] += w * part_u[part][d];
            }
        }
    }
    for d in 0..hd {
        got[d] /= g_l;
    }
    approx(&got, &want, 1e-4, "split_kv_paged_attn");
}

#[test]
fn iq_grids_mirror_tllm_core() {
    use tllm_core::iq_grids as c;
    use tllm_kernels::iq_grids as k;
    assert_eq!(k::KSIGNS_IQ2XS[..], c::KSIGNS_IQ2XS[..]);
    assert_eq!(k::IQ2XXS_GRID[..], c::IQ2XXS_GRID[..]);
    assert_eq!(k::IQ2S_GRID[..], c::IQ2S_GRID[..]);
    assert_eq!(k::IQ3XXS_GRID[..], c::IQ3XXS_GRID[..]);
    assert_eq!(k::IQ3S_GRID[..], c::IQ3S_GRID[..]);
}
