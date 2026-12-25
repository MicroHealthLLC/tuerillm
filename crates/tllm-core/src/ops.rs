//! CPU reference implementations of the numeric building blocks. They define the
//! expected output of every GPU kernel (kernel tests compare against these bit-for-bit
//! or within fp tolerance) and serve tiny models / tests without a GPU.

use half::{bf16, f16};

/// MXFP4 (OCP microscaling, ggml layout): 1 byte E8M0 scale + 16 bytes of packed E2M1
/// for 32 values. Low nibbles hold values 0..16, high nibbles 16..32.
pub const MXFP4_VALUES: [f32; 16] =
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

pub fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        // 2^-127 is subnormal in f32: build it from bits.
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits((e as u32) << 23)
}

pub fn dequant_mxfp4(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 17 * 32, out.len());
    for (b, o) in blocks.as_chunks::<17>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
        let d = e8m0_to_f32(b[0]);
        for j in 0..16 {
            o[j] = MXFP4_VALUES[(b[1 + j] & 0x0f) as usize] * d;
            o[j + 16] = MXFP4_VALUES[(b[1 + j] >> 4) as usize] * d;
        }
    }
}

/// Q8_0: f16 scale + 32 x i8.
pub fn dequant_q8_0(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 34 * 32, out.len());
    for (b, o) in blocks.as_chunks::<34>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        for j in 0..32 {
            o[j] = d * (b[2 + j] as i8) as f32;
        }
    }
}

/// Q6_K: 256 values per 210-byte block (ql[128], qh[64], scales[16] i8, d f16).
pub fn dequant_q6_k(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 210 * 256, out.len());
    for (b, o) in blocks.as_chunks::<210>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let (ql_all, rest) = b.split_at(128);
        let (qh_all, rest) = rest.split_at(64);
        let (sc_all, dbytes) = rest.split_at(16);
        let d = f16::from_le_bytes([dbytes[0], dbytes[1]]).to_f32();
        for half in 0..2 {
            let ql = &ql_all[half * 64..];
            let qh = &qh_all[half * 32..];
            let sc = &sc_all[half * 8..];
            let y = &mut o[half * 128..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                y[l] = d * sc[is] as i8 as f32 * q1 as f32;
                y[l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                y[l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                y[l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
            }
        }
    }
}

pub fn bf16_to_f32(src: &[u8], out: &mut [f32]) {
    for (c, o) in src.as_chunks::<2>().0.iter().zip(out) {
        *o = bf16::from_le_bytes([c[0], c[1]]).to_f32();
    }
}

/// BF16 → FP16 for Turing. BF16 has 8 exponent bits, FP16 has 5, so values above 65504
/// would overflow. Weights essentially never get there; we clamp and report how many
/// were clamped so the loader can refuse a model where it matters.
pub fn bf16_to_f16_checked(src: &[u8], out: &mut [f16]) -> usize {
    let mut clamped = 0;
    for (c, o) in src.as_chunks::<2>().0.iter().zip(out) {
        let v = bf16::from_le_bytes([c[0], c[1]]).to_f32();
        let h = f16::from_f32(v);
        *o = if h.is_infinite() && v.is_finite() {
            clamped += 1;
            if v > 0.0 {
                f16::MAX
            } else {
                f16::MIN
            }
        } else {
            h
        };
    }
    clamped
}

pub fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    for (v, g) in x.iter_mut().zip(w) {
        *v *= s * g;
    }
}

/// Gemma/Glimmer-style final logit soft-capping: cap * tanh(x / cap).
pub fn softcap(x: &mut [f32], cap: f32) {
    for v in x {
        *v = cap * (*v / cap).tanh();
    }
}

/// NemoChonk FFN activation: relu(x)^2, with tanh clamp (`squared_relu_tanh_clamp_scale`).
pub fn squared_relu_clamped(x: &mut [f32], clamp: f32) {
    for v in x {
        let r = v.max(0.0);
        let r = if clamp > 0.0 { clamp * (r / clamp).tanh() } else { r };
        *v = r * r;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_block() {
        let mut b = [0u8; 17];
        b[0] = 128; // scale 2^1
        b[1] = 0x71; // low=1 (0.5), high=7 (6.0)
        b[2] = 0x0f; // low=15 (-6.0)
        let mut o = [0f32; 32];
        dequant_mxfp4(&b, &mut o);
        assert_eq!(o[0], 1.0);
        assert_eq!(o[16], 12.0);
        assert_eq!(o[1], -12.0);
        assert_eq!(e8m0_to_f32(127), 1.0);
    }

    #[test]
    fn q8_0_block() {
        let mut b = vec![0u8; 34];
        b[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        b[2] = 4;
        b[3] = (-6i8) as u8;
        let mut o = [0f32; 32];
        dequant_q8_0(&b, &mut o);
        assert_eq!(&o[..3], &[2.0, -3.0, 0.0]);
    }

    #[test]
    fn q6_k_extremes() {
        let mut b = vec![0u8; 210];
        b[192..208].fill(1);
        b[208..].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        let mut o = vec![0f32; 256];
        dequant_q6_k(&b, &mut o);
        assert!(o.iter().all(|&v| v == -32.0));
        b[..192].fill(0xff);
        dequant_q6_k(&b, &mut o);
        assert!(o.iter().all(|&v| v == 31.0));
    }

    #[test]
    fn turing_bf16_conversion_clamps() {
        let src: Vec<u8> = [1.5f32, 1.0e6, -2.0].iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
        let mut out = vec![f16::ZERO; 3];
        assert_eq!(bf16_to_f16_checked(&src, &mut out), 1);
        assert_eq!(out[0].to_f32(), 1.5);
        assert_eq!(out[1], f16::MAX);
    }

    #[test]
    fn activations() {
        let mut x = vec![-1.0, 2.0];
        squared_relu_clamped(&mut x, 0.0);
        assert_eq!(x, vec![0.0, 4.0]);
        let mut l = vec![100.0];
        softcap(&mut l, 20.0);
        assert!(l[0] < 20.0 && l[0] > 19.9);
    }
}
