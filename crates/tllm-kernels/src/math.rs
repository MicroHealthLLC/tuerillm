//! Pure, `no_std` per-element math shared by the PTX kernels and their host golden
//! tests. Every function here is the *definition* the GPU kernel must match: the kernel
//! wrappers in `lib.rs` add only thread indexing and memory traffic, calling straight
//! into this module, while `tests/golden.rs` checks these same functions against
//! `tllm_core::ops` on the CPU. If a number is wrong here, it is wrong on the GPU too,
//! and the host test catches it without a GPU in the loop.
//!
//! Keep this module free of `std`, of `core::arch` intrinsics, and of panics on the hot
//! path: it is compiled unchanged for `nvptx64` (no OS, no unwinding).

#![allow(clippy::needless_range_loop)]

use half::{bf16, f16};

/// MXFP4 (OCP microscaling, ggml layout) code points. Mirrors `tllm_core::ops`.
pub const MXFP4_VALUES: [f32; 16] =
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// E8M0 shared-exponent scale → f32. `0` is the subnormal 2^-127.
#[inline]
pub fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits((e as u32) << 23)
}

/// One MXFP4 block: 1-byte E8M0 scale + 16 packed E2M1 bytes → 32 f32 values.
/// Low nibbles are lanes 0..16, high nibbles lanes 16..32.
#[inline]
pub fn mxfp4_block(b: &[u8; 17]) -> [f32; 32] {
    let d = e8m0_to_f32(b[0]);
    let mut o = [0.0f32; 32];
    for j in 0..16 {
        o[j] = MXFP4_VALUES[(b[1 + j] & 0x0f) as usize] * d;
        o[j + 16] = MXFP4_VALUES[(b[1 + j] >> 4) as usize] * d;
    }
    o
}

/// One Q8_0 block: f16 scale + 32 × i8 → 32 f32 values.
#[inline]
pub fn q8_0_block(b: &[u8; 34]) -> [f32; 32] {
    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let mut o = [0.0f32; 32];
    for j in 0..32 {
        o[j] = d * (b[2 + j] as i8) as f32;
    }
    o
}

/// One BF16 element from 2 little-endian bytes.
#[inline]
pub fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
    bf16::from_le_bytes([lo, hi]).to_f32()
}

/// BF16 (as a raw 16-bit pattern) -> f32, exactly: bf16 is just the top 16 bits of an
/// f32, so widen by 16 low zero bits. Faster than the `half` path and the same value
/// (bf16 has no subnormals/NaN cases that differ here), which the golden test checks.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// One F16 element from 2 little-endian bytes (used for Q8_0/Q*_K block scales).
#[inline]
pub fn f16_to_f32(lo: u8, hi: u8) -> f32 {
    f16::from_le_bytes([lo, hi]).to_f32()
}

/// Round an f32 to a BF16 bit pattern, round-to-nearest-even — the exact conversion the
/// tensor-core GEMM feeds its `mma.sync` A operand (activations arrive as f32 and must be
/// narrowed to bf16 for the tensor cores). Shared with the host reference so the on-GPU
/// equivalence test rounds its inputs the same way the kernel does. NaN maps to a quiet
/// NaN; everything else uses the standard `+ 0x7fff + odd-bit` RNE bias.
#[inline]
pub fn f32_to_bf16_bits(f: f32) -> u16 {
    let x = f.to_bits();
    if (x & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0; // NaN
    }
    let bias = 0x7fff + ((x >> 16) & 1);
    ((x.wrapping_add(bias)) >> 16) as u16
}

// --- GEMV row dot products (in-register dequant) -----------------------------
//
// A Linear `y = W x` computes, per output row `o`, the dot of the input vector `x`
// (length `n_in`) with weight row `o`. These functions are that inner dot for one row,
// dequantizing the weights on the fly — exactly what the GEMM kernels do per output
// element, and what the host golden tests check against `tllm_core::ops`. `x.len()` is
// `n_in`; for block formats it must be a multiple of 32.

/// Dot of a Q8_0-quantized weight row (`w`, 34 B per 32 weights) with `x`.
#[inline]
pub fn dot_q8_0_row(w: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / 32;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let base = b * 34;
        let d = f16::from_le_bytes([w[base], w[base + 1]]).to_f32();
        let xo = b * 32;
        for j in 0..32 {
            acc += d * (w[base + 2 + j] as i8) as f32 * x[xo + j];
        }
    }
    acc
}

/// Dot of an MXFP4-quantized weight row (`w`, 17 B per 32 weights) with `x`.
#[inline]
pub fn dot_mxfp4_row(w: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / 32;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let base = b * 17;
        let d = e8m0_to_f32(w[base]);
        let xo = b * 32;
        for j in 0..16 {
            let byte = w[base + 1 + j];
            acc += MXFP4_VALUES[(byte & 0x0f) as usize] * d * x[xo + j];
            acc += MXFP4_VALUES[(byte >> 4) as usize] * d * x[xo + j + 16];
        }
    }
    acc
}

/// Dot of a BF16 weight row (`w`, 2 B per weight) with `x`.
#[inline]
pub fn dot_bf16_row(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (k, &xk) in x.iter().enumerate() {
        acc += bf16_to_f32(w[2 * k], w[2 * k + 1]) * xk;
    }
    acc
}

/// Apply one interleaved-RoPE rotation to a complex pair `(x0, x1)` given precomputed
/// `cos`/`sin` for that (position, frequency). This is the `view_as_complex` convention
/// used by Mistral/Llama GGUF models and the Mistral Embed text tower: consecutive pairs
/// `(x[2k], x[2k+1])` rotate by angle `pos * theta^(-2k/head_dim)`. cos/sin tables are
/// built on the host (f64 trig) and uploaded, so the kernel needs no GPU sin/cos.
#[inline]
pub fn rope_pair(x0: f32, x1: f32, cos: f32, sin: f32) -> (f32, f32) {
    (x0 * cos - x1 * sin, x0 * sin + x1 * cos)
}

/// Final-logit / attention soft-cap: `cap * tanh(x / cap)` (Gemma/Glimmer).
#[inline]
pub fn softcap_one(x: f32, cap: f32) -> f32 {
    cap * libm_tanhf(x / cap)
}

/// Elementwise clamp to `[lo, hi]` — the "Gemma4ClippableLinear" clip applied to a linear's
/// input and output (gemma4v vision tower; see `docs/GEMMA4_VISION.md` §Clamp). `NaN`
/// propagates (both comparisons are false, so the value is returned unchanged), matching a
/// branch-free `min(max(x,lo),hi)` on finite inputs.
#[inline]
pub fn clamp_one(x: f32, lo: f32, hi: f32) -> f32 {
    let x = if x < lo { lo } else { x };
    if x > hi {
        hi
    } else {
        x
    }
}

/// SiLU / swish.
#[inline]
pub fn silu_one(x: f32) -> f32 {
    x / (1.0 + expf(-x))
}

/// One output of a depthwise **causal** short convolution with kernel size 2 (DFlash /
/// Inkling-style short conv). For channel `c` at time `t`, with per-channel taps
/// `w = [w_prev, w_cur]`: `y = w_prev * prev + w_cur * cur`, where `cur = x[t,c]` and
/// `prev = x[t-1,c]` (or the carried conv state at `t==0`; zero if none). This is the
/// numeric definition the `depthwise_conv2_f32` kernel must match.
#[inline]
pub fn conv2_causal(w_prev: f32, w_cur: f32, prev: f32, cur: f32) -> f32 {
    w_prev * prev + w_cur * cur
}

/// Logistic sigmoid (Muse Glimmer's attention-output gate).
#[inline]
pub fn sigmoid_one(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

/// Tanh-approximation GELU (`gelu_pytorch_tanh`), matching ggml's `ggml_gelu`. Used by
/// Gemma's GeGLU FFN and its per-layer-embedding gate.
#[inline]
pub fn gelu_tanh_one(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEF: f32 = 0.044_715;
    0.5 * x * (1.0 + libm_tanhf(SQRT_2_OVER_PI * (x + COEF * x * x * x)))
}

/// NemoChonk FFN activation: `relu(x)^2`, with an optional tanh clamp.
#[inline]
pub fn squared_relu_clamped_one(x: f32, clamp: f32) -> f32 {
    let r = if x > 0.0 { x } else { 0.0 };
    let r = if clamp > 0.0 { clamp * libm_tanhf(r / clamp) } else { r };
    r * r
}

/// RMSNorm scale factor for a row: `1 / sqrt(mean(x^2) + eps)`. The kernel multiplies
/// each element by `scale * weight[i]`.
#[inline]
pub fn rms_scale(sum_sq: f32, n: f32, eps: f32) -> f32 {
    1.0 / sqrtf(sum_sq / n + eps)
}

// --- Minimal libm-style f32 transcendentals ---------------------------------
//
// The nvptx backend has no libm and `f32::tanh`/`exp` are not available in `no_std`.
// We use small, well-conditioned polynomial/exponential approximations that the GPU
// can also run. These are accurate to well under 1e-5 over the ranges that occur in
// inference (activations, softcap). Host golden tests pin the accuracy.

#[inline]
pub fn expf(x: f32) -> f32 {
    // exp(x) = 2^(x/ln2); split into integer and fractional parts, fractional via a
    // degree-5 minimax poly on [-0.5, 0.5]*ln2, integer via bit-shift into the exponent.
    const LN2: f32 = core::f32::consts::LN_2;
    const INV_LN2: f32 = core::f32::consts::LOG2_E;
    if x.is_nan() {
        return x;
    }
    // Clamp to avoid overflow/underflow of the exponent assembly.
    let x = if x > 88.0 {
        return f32::INFINITY;
    } else if x < -88.0 {
        return 0.0;
    } else {
        x
    };
    let k = floorf(x * INV_LN2 + 0.5);
    let r = x - k * LN2;
    // e^r, r in [-ln2/2, ln2/2]
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_67 + r * 0.008_333_33))));
    ldexpf(p, k as i32)
}

#[inline]
pub fn libm_tanhf(x: f32) -> f32 {
    // tanh(x) = 1 - 2/(e^{2x}+1); odd, saturating. Stable via sign reduction.
    if x.is_nan() {
        return x;
    }
    let ax = if x < 0.0 { -x } else { x };
    let t = if ax > 9.0 {
        1.0
    } else {
        let e = expf(2.0 * ax);
        (e - 1.0) / (e + 1.0)
    };
    if x < 0.0 {
        -t
    } else {
        t
    }
}

/// `sqrt(x)` without libm, identical on host and GPU: a bit-hack rsqrt seed refined by
/// three Newton steps, then `x * rsqrt`. LLVM keeps this as plain f32 ops on nvptx. A
/// later pass can swap in `sqrt.rn.f32` once we need the last ULP; the golden tolerance
/// does not require it yet.
#[inline]
pub fn sqrtf(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = f32::from_bits(0x5f37_59df - (x.to_bits() >> 1)); // rsqrt seed
    y = y * (1.5 - 0.5 * x * y * y);
    y = y * (1.5 - 0.5 * x * y * y);
    y = y * (1.5 - 0.5 * x * y * y);
    x * y
}

#[inline]
fn floorf(x: f32) -> f32 {
    let i = x as i64 as f32;
    if i > x {
        i - 1.0
    } else {
        i
    }
}

#[inline]
fn ldexpf(x: f32, n: i32) -> f32 {
    // x * 2^n by adding to the exponent field, with a split for large |n|.
    let n = n.clamp(-120, 120);
    let scale = f32::from_bits(((127 + n) as u32) << 23);
    x * scale
}

#[cfg(test)]
mod selftest {
    use super::*;

    #[test]
    fn exp_tanh_sqrt_accurate() {
        for i in -400..=400 {
            let x = i as f32 * 0.1;
            let a = expf(x);
            let b = (x as f64).exp() as f32;
            if b.is_finite() && b > 1e-20 {
                assert!(((a - b) / b).abs() < 1e-4, "exp({x}) = {a} vs {b}");
            }
            let t = libm_tanhf(x);
            let tb = (x as f64).tanh() as f32;
            assert!((t - tb).abs() < 1e-5, "tanh({x}) = {t} vs {tb}");
        }
        for &x in &[0.0f32, 1e-6, 0.5, 1.0, 2.0, 100.0, 12345.6] {
            let s = sqrtf(x);
            let sb = (x as f64).sqrt() as f32;
            assert!((s - sb).abs() <= 1e-3 * (1.0 + sb), "sqrt({x}) = {s} vs {sb}");
        }
    }
}
