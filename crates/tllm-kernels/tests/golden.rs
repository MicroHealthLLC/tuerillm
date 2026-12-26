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
            blocks.push(((j as i32 * 7 - 100 - s as i32 * 13) as i8) as u8);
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
        let got: Vec<f32> =
            (-30..30).map(|i| math::squared_relu_clamped_one(i as f32 * 0.5, clamp)).collect();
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
            row.push(((j as i32 * 3 - 40) as i8) as u8);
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
    let v: Vec<Vec<f32>> = (0..n).map(|t| (0..hd).map(|d| ((t + d) as f32 * 0.02)).collect()).collect();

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
