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

pub fn f16_to_f32(src: &[u8], out: &mut [f32]) {
    for (c, o) in src.as_chunks::<2>().0.iter().zip(out) {
        *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
    }
}

/// OCP FP8 E4M3FN byte -> f32.
pub fn e4m3_to_f32_one(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    let mag = if exp == 0 {
        (mant as f32) * (1.0 / 512.0) // 2^-6 * (mant / 8)
    } else {
        let scale = f32::from_bits(((exp as i32 - 7 + 127) as u32) << 23);
        scale * (1.0 + (mant as f32) * 0.125)
    };
    if sign != 0 {
        -mag
    } else {
        mag
    }
}

/// f32 -> OCP FP8 E4M3FN byte (saturating to max finite 448.0).
pub fn f32_to_e4m3_one(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let av = v.abs().min(448.0);
    if av < 1.0 / 1024.0 {
        return sign;
    }
    if av < 1.0 / 64.0 {
        let m = (av * 512.0).round().clamp(0.0, 7.0) as u8;
        return sign | m;
    }
    let bits = av.to_bits();
    let f_exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mut e = (f_exp + 7).clamp(1, 15);
    let base = f32::from_bits(((e - 7 + 127) as u32) << 23);
    let mut m = ((av / base - 1.0) * 8.0).round() as i32;
    if m >= 8 {
        m = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && m >= 7) {
        return sign | 0x7e; // 448.0 max finite
    }
    sign | ((e as u8) << 3) | (m as u8 & 0x07)
}

pub fn dequant_fp8_e4m3(src: &[u8], out: &mut [f32]) {
    assert_eq!(src.len(), out.len());
    for (&b, o) in src.iter().zip(out) {
        *o = e4m3_to_f32_one(b);
    }
}

/// Q4_0: f16 scale + 16 packed nibble bytes (low nibbles -> 0..16, high -> 16..32, -8 offset).
pub fn dequant_q4_0(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 18 * 32, out.len());
    for (b, o) in blocks.as_chunks::<18>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        for j in 0..16 {
            let x0 = (b[2 + j] & 0x0f) as i32 - 8;
            let x1 = (b[2 + j] >> 4) as i32 - 8;
            o[j] = d * x0 as f32;
            o[j + 16] = d * x1 as f32;
        }
    }
}

/// Q4_1: f16 d + f16 m + 16 packed nibble bytes.
pub fn dequant_q4_1(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 20 * 32, out.len());
    for (b, o) in blocks.as_chunks::<20>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
        for j in 0..16 {
            o[j] = d * (b[4 + j] & 0x0f) as f32 + m;
            o[j + 16] = d * (b[4 + j] >> 4) as f32 + m;
        }
    }
}

/// Q5_0: f16 d + u32 qh + 16 nibble bytes (-16 offset).
pub fn dequant_q5_0(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 22 * 32, out.len());
    for (b, o) in blocks.as_chunks::<22>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            let q0 = ((b[6 + j] & 0x0f) | xh0) as i32 - 16;
            let q1 = ((b[6 + j] >> 4) | xh1) as i32 - 16;
            o[j] = d * q0 as f32;
            o[j + 16] = d * q1 as f32;
        }
    }
}

/// Q5_1: f16 d + f16 m + u32 qh + 16 nibble bytes.
pub fn dequant_q5_1(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 24 * 32, out.len());
    for (b, o) in blocks.as_chunks::<24>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            let q0 = (b[8 + j] & 0x0f) | xh0;
            let q1 = (b[8 + j] >> 4) | xh1;
            o[j] = d * q0 as f32 + m;
            o[j + 16] = d * q1 as f32 + m;
        }
    }
}

/// Q8_1: f16 d + f16 s + 32 x i8.
pub fn dequant_q8_1(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 36 * 32, out.len());
    for (b, o) in blocks.as_chunks::<36>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        for j in 0..32 {
            o[j] = d * (b[4 + j] as i8) as f32;
        }
    }
}

/// Q8_K: f32 d + 256 x i8 + 16 x i16 bsums (292 bytes).
pub fn dequant_q8_k(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 292 * 256, out.len());
    for (b, o) in blocks.as_chunks::<292>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        for j in 0..256 {
            o[j] = d * (b[4 + j] as i8) as f32;
        }
    }
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Q4_K: 256 values per 144-byte super-block (f16 d, f16 dmin, scales[12], qs[128]).
pub fn dequant_q4_k(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 144 * 256, out.len());
    for (b, o) in blocks.as_chunks::<144>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let min = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qs = &b[16..144];
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * chunk, scales);
            let (sc2, m2) = get_scale_min_k4(2 * chunk + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = min * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = min * m2 as f32;
            let q = &qs[chunk * 32..chunk * 32 + 32];
            for l in 0..32 {
                o[chunk * 64 + l] = d1 * (q[l] & 0x0f) as f32 - min1;
                o[chunk * 64 + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
            }
        }
    }
}

/// Q5_K: 256 values per 176-byte super-block (f16 d, f16 dmin, scales[12], qh[32], qs[128]).
pub fn dequant_q5_k(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 176 * 256, out.len());
    for (b, o) in blocks.as_chunks::<176>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let min = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * chunk, scales);
            let (sc2, m2) = get_scale_min_k4(2 * chunk + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = min * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = min * m2 as f32;
            let u1 = 1u8 << (2 * chunk);
            let u2 = 2u8 << (2 * chunk);
            let q = &qs[chunk * 32..chunk * 32 + 32];
            for l in 0..32 {
                let b1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let b2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                o[chunk * 64 + l] = d1 * ((q[l] & 0x0f) + b1) as f32 - min1;
                o[chunk * 64 + 32 + l] = d2 * ((q[l] >> 4) + b2) as f32 - min2;
            }
        }
    }
}

/// Q3_K: 256 values per 110-byte super-block (hmask[32], qs[64], scales[12], f16 d).
pub fn dequant_q3_k(blocks: &[u8], out: &mut [f32]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    assert_eq!(blocks.len() / 110 * 256, out.len());
    for (b, o) in blocks.as_chunks::<110>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let hmask = &b[0..32];
        let qs = &b[32..96];
        let sc_raw = &b[96..108];
        let d_all = f16::from_le_bytes([b[108], b[109]]).to_f32();
        let a0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
        let a1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
        let tmp = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);
        let u0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
        let u1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let u2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        let u3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        let mut scales = [0u8; 16];
        scales[0..4].copy_from_slice(&u0.to_le_bytes());
        scales[4..8].copy_from_slice(&u1.to_le_bytes());
        scales[8..12].copy_from_slice(&u2.to_le_bytes());
        scales[12..16].copy_from_slice(&u3.to_le_bytes());

        let mut is = 0usize;
        let mut m = 1u8;
        for half_idx in 0..2 {
            let q = &qs[half_idx * 32..half_idx * 32 + 32];
            for j in 0..4 {
                let shift = 2 * j;
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let v = ((q[l] >> shift) & 3) as i32 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    o[half_idx * 128 + j * 32 + l] = dl * v as f32;
                }
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 16..32 {
                    let v = ((q[l] >> shift) & 3) as i32 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    o[half_idx * 128 + j * 32 + l] = dl * v as f32;
                }
                m = m.wrapping_shl(1);
            }
        }
    }
}

/// Q2_K: 256 values per 84-byte super-block (scales[16], qs[64], f16 d, f16 dmin).
pub fn dequant_q2_k(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 84 * 256, out.len());
    for (b, o) in blocks.as_chunks::<84>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let scales = &b[0..16];
        let qs = &b[16..80];
        let d = f16::from_le_bytes([b[80], b[81]]).to_f32();
        let min = f16::from_le_bytes([b[82], b[83]]).to_f32();
        let mut is = 0usize;
        for half_idx in 0..2 {
            let q = &qs[half_idx * 32..half_idx * 32 + 32];
            for j in 0..4 {
                let shift = 2 * j;
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0x0f) as f32;
                let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    o[half_idx * 128 + j * 32 + l] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                }
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0x0f) as f32;
                let ml = min * (sc >> 4) as f32;
                for l in 16..32 {
                    o[half_idx * 128 + j * 32 + l] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                }
            }
        }
    }
}

/// Non-linear 4-bit lookup table shared by IQ4_NL and IQ4_XS (`kvalues_iq4nl` in ggml).
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// IQ4_NL: 32 values per 18-byte block (f16 d + 16 nibble bytes).
pub fn dequant_iq4_nl(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 18 * 32, out.len());
    for (b, o) in blocks.as_chunks::<18>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        for j in 0..16 {
            o[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0x0f) as usize] as f32;
            o[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
        }
    }
}

/// IQ4_XS: 256 values per 136-byte super-block (f16 d, u16 scales_h, scales_l[4], qs[128]).
pub fn dequant_iq4_xs(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 136 * 256, out.len());
    for (b, o) in blocks.as_chunks::<136>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let scales_h = u16::from_le_bytes([b[2], b[3]]);
        let scales_l = &b[4..8];
        let qs = &b[8..136];
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            let q = &qs[ib * 16..ib * 16 + 16];
            for j in 0..16 {
                o[ib * 32 + j] = dl * KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32;
                o[ib * 32 + 16 + j] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
            }
        }
    }
}

/// TQ1_0: 256 ternary values per 54-byte block (qs[48], qh[4], f16 d).
pub fn dequant_tq1_0(blocks: &[u8], out: &mut [f32]) {
    const POW3: [u16; 5] = [1, 3, 9, 27, 81];
    assert_eq!(blocks.len() / 54 * 256, out.len());
    for (b, o) in blocks.as_chunks::<54>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[52], b[53]]).to_f32();
        for (idx, dst) in o.iter_mut().enumerate() {
            let q = if idx < 160 {
                let m = idx / 32;
                let l = idx & 31;
                let xi = ((((b[l] as u16) * POW3[m]) & 0xff) * 3) >> 8;
                xi as i32 - 1
            } else if idx < 240 {
                let idx2 = idx - 160;
                let m = idx2 / 16;
                let l = idx2 & 15;
                let xi = ((((b[32 + l] as u16) * POW3[m]) & 0xff) * 3) >> 8;
                xi as i32 - 1
            } else {
                let idx3 = idx - 240;
                let m = idx3 >> 2;
                let l = idx3 & 3;
                let xi = ((((b[48 + l] as u16) * POW3[m]) & 0xff) * 3) >> 8;
                xi as i32 - 1
            };
            *dst = d * (q as f32);
        }
    }
}

/// TQ2_0: 256 2-bit ternary values per 66-byte block (qs[64], f16 d).
pub fn dequant_tq2_0(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 66 * 256, out.len());
    for (b, o) in blocks.as_chunks::<66>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[64], b[65]]).to_f32();
        for half_idx in 0..2 {
            for m in 0..4 {
                for l in 0..32 {
                    let q = ((b[half_idx * 32 + l] >> (2 * m)) & 3) as i32 - 1;
                    o[half_idx * 128 + m * 32 + l] = d * (q as f32);
                }
            }
        }
    }
}

/// UE4M3 (unsigned E4M3, bias 7) NVFP4 sub-block scale, halved to match the doubled E2M1 code points.
#[inline]
pub fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let (exp, man) = ((x >> 3) & 0xf, (x & 7) as f32);
    let raw = if exp == 0 { man * (1.0 / 512.0) } else { (1.0 + man / 8.0) * f32::from_bits((exp as u32 + 120) << 23) };
    raw * 0.5
}

/// NVFP4: 64 weights per 36-byte block (`d[4]` UE4M3 scales per 16 weights, `qs[32]`; within a 16-weight
/// sub-block byte `j` holds weight `j` in the low nibble and `j + 8` in the high nibble).
pub fn dequant_nvfp4(blocks: &[u8], out: &mut [f32]) {
    const KV: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    assert_eq!(blocks.len() / 36 * 64, out.len());
    for (b, o) in blocks.as_chunks::<36>().0.iter().zip(out.as_chunks_mut::<64>().0.iter_mut()) {
        for s in 0..4 {
            let d = ue4m3_half(b[s]);
            for j in 0..8 {
                let q = b[4 + s * 8 + j];
                o[s * 16 + j] = KV[(q & 0xf) as usize] as f32 * d;
                o[s * 16 + j + 8] = KV[(q >> 4) as usize] as f32 * d;
            }
        }
    }
}

/// Q1_0: 128 1-bit weights per 18-byte block (`f16 d`, `qs[16]`; `bit ? d : -d`).
pub fn dequant_q1_0(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 18 * 128, out.len());
    for (b, o) in blocks.as_chunks::<18>().0.iter().zip(out.as_chunks_mut::<128>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let neg_d = -d;
        for (j, dst) in o.iter_mut().enumerate() {
            let bit = (b[2 + (j >> 3)] >> (j & 7)) & 1;
            *dst = if bit != 0 { d } else { neg_d };
        }
    }
}

/// Q2_0: 64 2-bit weights per 18-byte block (`f16 d`, `qs[16]`; `(q - 1) * d` for `q in 0..4`).
pub fn dequant_q2_0(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 18 * 64, out.len());
    for (b, o) in blocks.as_chunks::<18>().0.iter().zip(out.as_chunks_mut::<64>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        for (j, dst) in o.iter_mut().enumerate() {
            let q = ((b[2 + (j >> 2)] >> ((j & 3) * 2)) & 0x03) as i32;
            *dst = ((q - 1) as f32) * d;
        }
    }
}

#[inline]
fn ksign_iq2xs(idx: usize) -> u8 {
    let w = crate::iq_grids::KSIGNS_IQ2XS[idx >> 2];
    ((w >> ((idx & 3) * 8)) & 0xff) as u8
}

#[inline]
fn iq1_grid_val(idx: usize, j: usize) -> f32 {
    let bit_pos = idx * 8 + j;
    let gw = crate::iq_grids::IQ1_GRID[bit_pos >> 4];
    let g = (gw >> ((bit_pos & 15) * 2)) & 3;
    (((g << 30) as i32) >> 30) as f32
}

/// IQ2_XXS: 256 weights per 66-byte block (`f16 d`, `qs[64]`).
pub fn dequant_iq2_xxs(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 66 * 256, out.len());
    for (b, o) in blocks.as_chunks::<66>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let mut y = 0usize;
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let aux1 = u32::from_le_bytes([b[off + 4], b[off + 5], b[off + 6], b[off + 7]]);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid_idx = b[off + l] as usize;
                let signs = ksign_iq2xs(((aux1 >> (7 * l)) & 127) as usize);
                let g0 = crate::iq_grids::IQ2XXS_GRID[grid_idx * 2];
                let g1 = crate::iq_grids::IQ2XXS_GRID[grid_idx * 2 + 1];
                for j in 0..4 {
                    let gv = ((g0 >> (j * 8)) & 0xff) as f32;
                    o[y + j] = db * gv * if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                }
                for j in 0..4 {
                    let gv = ((g1 >> (j * 8)) & 0xff) as f32;
                    o[y + 4 + j] = db * gv * if (signs & (1 << (4 + j))) != 0 { -1.0 } else { 1.0 };
                }
                y += 8;
            }
        }
    }
}

/// IQ2_XS: 256 weights per 74-byte block (`f16 d`, `u16 qs[32]`, `scales[8]`).
pub fn dequant_iq2_xs(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 74 * 256, out.len());
    for (b, o) in blocks.as_chunks::<74>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let mut y = 0usize;
        for ib32 in 0..8 {
            let sc = b[66 + ib32];
            let db = [d * (0.5 + (sc & 0x0f) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
            for l in 0..4 {
                let q_off = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([b[q_off], b[q_off + 1]]);
                let grid_idx = (q & 511) as usize;
                let signs = ksign_iq2xs((q >> 9) as usize);
                let g0 = crate::iq_grids::IQ2XS_GRID[grid_idx * 2];
                let g1 = crate::iq_grids::IQ2XS_GRID[grid_idx * 2 + 1];
                let dl = db[l / 2];
                for j in 0..4 {
                    let gv = ((g0 >> (j * 8)) & 0xff) as f32;
                    o[y + j] = dl * gv * if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                }
                for j in 0..4 {
                    let gv = ((g1 >> (j * 8)) & 0xff) as f32;
                    o[y + 4 + j] = dl * gv * if (signs & (1 << (4 + j))) != 0 { -1.0 } else { 1.0 };
                }
                y += 8;
            }
        }
    }
}

/// IQ2_S: 256 weights per 82-byte block (`f16 d`, `qs[32]`, `signs[32]`, `qh[8]`, `scales[8]`).
pub fn dequant_iq2_s(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 82 * 256, out.len());
    for (b, o) in blocks.as_chunks::<82>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let mut y = 0usize;
        for ib32 in 0..8 {
            let sc = b[74 + ib32];
            let db = [d * (0.5 + (sc & 0x0f) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
            let qh = b[66 + ib32] as usize;
            for l in 0..4 {
                let qs = b[2 + ib32 * 4 + l] as usize;
                let signs = b[34 + ib32 * 4 + l];
                let grid_idx = qs | ((qh << (8 - 2 * l)) & 0x300);
                let g0 = crate::iq_grids::IQ2S_GRID[grid_idx * 2];
                let g1 = crate::iq_grids::IQ2S_GRID[grid_idx * 2 + 1];
                let dl = db[l / 2];
                for j in 0..4 {
                    let gv = ((g0 >> (j * 8)) & 0xff) as f32;
                    o[y + j] = dl * gv * if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                }
                for j in 0..4 {
                    let gv = ((g1 >> (j * 8)) & 0xff) as f32;
                    o[y + 4 + j] = dl * gv * if (signs & (1 << (4 + j))) != 0 { -1.0 } else { 1.0 };
                }
                y += 8;
            }
        }
    }
}

/// IQ3_XXS: 256 weights per 98-byte block (`f16 d`, `qs[64]`, `scales_and_signs[32]`).
pub fn dequant_iq3_xxs(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 98 * 256, out.len());
    for (b, o) in blocks.as_chunks::<98>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let mut y = 0usize;
        for ib32 in 0..8 {
            let ss_off = 66 + 4 * ib32;
            let aux32 = u32::from_le_bytes([b[ss_off], b[ss_off + 1], b[ss_off + 2], b[ss_off + 3]]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = ksign_iq2xs(((aux32 >> (7 * l)) & 127) as usize);
                let g1 = crate::iq_grids::IQ3XXS_GRID[b[2 + ib32 * 8 + 2 * l] as usize];
                let g2 = crate::iq_grids::IQ3XXS_GRID[b[2 + ib32 * 8 + 2 * l + 1] as usize];
                for j in 0..4 {
                    let v1 = ((g1 >> (j * 8)) & 0xff) as f32;
                    let v2 = ((g2 >> (j * 8)) & 0xff) as f32;
                    o[y + j] = db * v1 * if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    o[y + 4 + j] = db * v2 * if (signs & (1 << (4 + j))) != 0 { -1.0 } else { 1.0 };
                }
                y += 8;
            }
        }
    }
}

/// IQ3_S: 256 weights per 110-byte block (`f16 d`, `qs[64]`, `qh[8]`, `signs[32]`, `scales[4]`).
pub fn dequant_iq3_s(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(blocks.len() / 110 * 256, out.len());
    for (b, o) in blocks.as_chunks::<110>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let mut y = 0usize;
        for ib in 0..4 {
            let sc = b[106 + ib];
            let dbs = [d * (1 + 2 * (sc & 0x0f)) as f32, d * (1 + 2 * (sc >> 4)) as f32];
            for (sub, &db) in dbs.iter().enumerate() {
                let ib32 = ib * 2 + sub;
                let qh = b[66 + ib32] as usize;
                for l in 0..4 {
                    let qs0 = b[2 + ib32 * 8 + 2 * l] as usize;
                    let qs1 = b[2 + ib32 * 8 + 2 * l + 1] as usize;
                    let signs = b[74 + ib32 * 4 + l];
                    let g1 = crate::iq_grids::IQ3S_GRID[qs0 | ((qh << (8 - 2 * l)) & 256)];
                    let g2 = crate::iq_grids::IQ3S_GRID[qs1 | ((qh << (7 - 2 * l)) & 256)];
                    for j in 0..4 {
                        let v1 = ((g1 >> (j * 8)) & 0xff) as f32;
                        let v2 = ((g2 >> (j * 8)) & 0xff) as f32;
                        o[y + j] = db * v1 * if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                        o[y + 4 + j] = db * v2 * if (signs & (1 << (4 + j))) != 0 { -1.0 } else { 1.0 };
                    }
                    y += 8;
                }
            }
        }
    }
}

/// IQ1_S: 256 weights per 50-byte block (`f16 d`, `qs[32]`, `u16 qh[8]`).
pub fn dequant_iq1_s(blocks: &[u8], out: &mut [f32]) {
    const DELTA: f32 = 0.125;
    assert_eq!(blocks.len() / 50 * 256, out.len());
    for (b, o) in blocks.as_chunks::<50>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let mut y = 0usize;
        for ib in 0..8 {
            let qh = u16::from_le_bytes([b[34 + ib * 2], b[35 + ib * 2]]);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if (qh & 0x8000) != 0 { -DELTA } else { DELTA };
            for l in 0..4 {
                let idx = (b[2 + ib * 4 + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                for j in 0..8 {
                    o[y + j] = dl * (iq1_grid_val(idx, j) + delta);
                }
                y += 8;
            }
        }
    }
}

/// IQ1_M: 256 weights per 56-byte block (`qs[32]`, `qh[16]`, `u16 scales[4]`).
pub fn dequant_iq1_m(blocks: &[u8], out: &mut [f32]) {
    const DELTA: f32 = 0.125;
    assert_eq!(blocks.len() / 56 * 256, out.len());
    for (b, o) in blocks.as_chunks::<56>().0.iter().zip(out.as_chunks_mut::<256>().0.iter_mut()) {
        let sc = [
            u16::from_le_bytes([b[48], b[49]]),
            u16::from_le_bytes([b[50], b[51]]),
            u16::from_le_bytes([b[52], b[53]]),
            u16::from_le_bytes([b[54], b[55]]),
        ];
        let scale_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = f16::from_bits(scale_bits).to_f32();
        let mut y = 0usize;
        for ib in 0..8 {
            let dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1) as f32;
            let dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
            let qh0 = b[32 + ib * 2] as usize;
            let qh1 = b[33 + ib * 2] as usize;
            let idx = [
                (b[ib * 4] as usize) | ((qh0 << 8) & 0x700),
                (b[ib * 4 + 1] as usize) | ((qh0 << 4) & 0x700),
                (b[ib * 4 + 2] as usize) | ((qh1 << 8) & 0x700),
                (b[ib * 4 + 3] as usize) | ((qh1 << 4) & 0x700),
            ];
            let delta = [
                if (qh0 & 0x08) != 0 { -DELTA } else { DELTA },
                if (qh0 & 0x80) != 0 { -DELTA } else { DELTA },
                if (qh1 & 0x08) != 0 { -DELTA } else { DELTA },
                if (qh1 & 0x80) != 0 { -DELTA } else { DELTA },
            ];
            for l in 0..2 {
                for j in 0..8 {
                    o[y + j] = dl1 * (iq1_grid_val(idx[l], j) + delta[l]);
                }
                y += 8;
            }
            for l in 2..4 {
                for j in 0..8 {
                    o[y + j] = dl2 * (iq1_grid_val(idx[l], j) + delta[l]);
                }
                y += 8;
            }
        }
    }
}

/// Dequantize any supported `GgmlType` row (`n` elements) into `out` (CPU reference & fallback).
pub fn dequant_gguf_row(ty: tllm_gguf::GgmlType, bytes: &[u8], out: &mut [f32]) -> anyhow::Result<()> {
    use tllm_gguf::GgmlType::*;
    match ty {
        F32 => {
            for (c, o) in bytes.as_chunks::<4>().0.iter().zip(out) {
                *o = f32::from_le_bytes(*c);
            }
        }
        F16 => f16_to_f32(bytes, out),
        BF16 => bf16_to_f32(bytes, out),
        FP8E4M3 => dequant_fp8_e4m3(bytes, out),
        Q1_0 => dequant_q1_0(bytes, out),
        Q2_0 => dequant_q2_0(bytes, out),
        Q4_0 => dequant_q4_0(bytes, out),
        Q4_1 => dequant_q4_1(bytes, out),
        Q5_0 => dequant_q5_0(bytes, out),
        Q5_1 => dequant_q5_1(bytes, out),
        Q8_0 => dequant_q8_0(bytes, out),
        Q8_1 => dequant_q8_1(bytes, out),
        Q8K => dequant_q8_k(bytes, out),
        Q6K => dequant_q6_k(bytes, out),
        Q5K => dequant_q5_k(bytes, out),
        Q4K => dequant_q4_k(bytes, out),
        Q3K => dequant_q3_k(bytes, out),
        Q2K => dequant_q2_k(bytes, out),
        IQ2XXS => dequant_iq2_xxs(bytes, out),
        IQ2XS => dequant_iq2_xs(bytes, out),
        IQ2S => dequant_iq2_s(bytes, out),
        IQ3XXS => dequant_iq3_xxs(bytes, out),
        IQ3S => dequant_iq3_s(bytes, out),
        IQ1S => dequant_iq1_s(bytes, out),
        IQ1M => dequant_iq1_m(bytes, out),
        IQ4NL => dequant_iq4_nl(bytes, out),
        IQ4XS => dequant_iq4_xs(bytes, out),
        TQ1_0 => dequant_tq1_0(bytes, out),
        TQ2_0 => dequant_tq2_0(bytes, out),
        MXFP4 => dequant_mxfp4(bytes, out),
        NVFP4 => dequant_nvfp4(bytes, out),
        other => anyhow::bail!("unsupported GGUF weight type {:?}", other),
    }
    Ok(())
}

/// Quantize an f32 slice (multiple of 32) into Q8_0 blocks (for In-Situ Quantization `--isq q8_0`).
pub fn quantize_q8_0(src: &[f32], out: &mut Vec<u8>) {
    assert_eq!(src.len() % 32, 0);
    out.reserve(src.len() / 32 * 34);
    for blk in src.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for &v in blk {
            out.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
}

/// Quantize an f32 slice (multiple of 32) into Q4_0 blocks (for In-Situ Quantization `--isq q4_0`).
pub fn quantize_q4_0(src: &[f32], out: &mut Vec<u8>) {
    assert_eq!(src.len() % 32, 0);
    out.reserve(src.len() / 32 * 18);
    for blk in src.as_chunks::<32>().0 {
        let mut max_val = 0.0f32;
        let mut amax = 0.0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                max_val = v;
            }
        }
        let d = max_val / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            let l0 = ((blk[j] * id + 8.5) as i32).clamp(0, 15) as u8;
            let l1 = ((blk[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
            out.push(l0 | (l1 << 4));
        }
    }
}

/// Quantize an f32 slice (multiple of 256) into `Q4_K` super-blocks (144 B per 256 weights,
/// for In-Situ Quantization `--isq q4_k`).
pub fn quantize_q4_k(src: &[f32], out: &mut Vec<u8>) {
    assert_eq!(src.len() % 256, 0);
    out.reserve(src.len() / 256 * 144);
    for sb in src.as_chunks::<256>().0 {
        let mut scales_f = [0.0f32; 8];
        let mut mins_f = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..8 {
            let sub = &sb[j * 32..(j + 1) * 32];
            let mut vmin = 0.0f32;
            let mut vmax = 0.0f32;
            for &v in sub {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
            let m = -vmin;
            let sc = (vmax - vmin) / 15.0;
            scales_f[j] = sc;
            mins_f[j] = m;
            max_scale = max_scale.max(sc);
            max_min = max_min.max(m);
        }
        let d_f = max_scale / 63.0;
        let dmin_f = max_min / 63.0;
        let d_h = f16::from_f32(d_f);
        let dmin_h = f16::from_f32(dmin_f);
        let d = d_h.to_f32();
        let dmin = dmin_h.to_f32();

        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for j in 0..8 {
            ls[j] = if d > 0.0 { (scales_f[j] / d).round().clamp(0.0, 63.0) as u8 } else { 0 };
            lm[j] = if dmin > 0.0 { (mins_f[j] / dmin).round().clamp(0.0, 63.0) as u8 } else { 0 };
        }
        let mut packed_sc = [0u8; 12];
        for j in 0..4 {
            packed_sc[j] = (ls[j] & 63) | ((ls[j + 4] >> 4) << 6);
            packed_sc[j + 4] = (lm[j] & 63) | ((lm[j + 4] >> 4) << 6);
            packed_sc[j + 8] = (ls[j + 4] & 0x0f) | ((lm[j + 4] & 0x0f) << 4);
        }

        out.extend_from_slice(&d_h.to_le_bytes());
        out.extend_from_slice(&dmin_h.to_le_bytes());
        out.extend_from_slice(&packed_sc);
        for chunk in 0..4 {
            let is0 = 2 * chunk;
            let is1 = 2 * chunk + 1;
            let dl0 = d * (ls[is0] as f32);
            let ml0 = dmin * (lm[is0] as f32);
            let dl1 = d * (ls[is1] as f32);
            let ml1 = dmin * (lm[is1] as f32);
            for l in 0..32 {
                let q0 = if dl0 > 0.0 { ((sb[chunk * 64 + l] + ml0) / dl0).round().clamp(0.0, 15.0) as u8 } else { 0 };
                let q1 =
                    if dl1 > 0.0 { ((sb[chunk * 64 + 32 + l] + ml1) / dl1).round().clamp(0.0, 15.0) as u8 } else { 0 };
                out.push(q0 | (q1 << 4));
            }
        }
    }
}

/// CPU reference for per-channel causal short convolution (`kernel_size >= 2`):
/// `conv_state` holds `(kernel_size - 1) * dim` values (oldest tap first), `w` is `[dim, kernel_size]`.
pub fn causal_conv1d_step_cpu(
    out: &mut [f32],
    conv_state: &mut [f32],
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    kernel_size: usize,
    apply_silu: bool,
) {
    let dim = x.len();
    let hist = kernel_size - 1;
    for c in 0..dim {
        let mut acc = bias.map_or(0.0, |b| b[c]);
        for t in 0..hist {
            acc += conv_state[t * dim + c] * w[c * kernel_size + t];
        }
        acc += x[c] * w[c * kernel_size + hist];
        for t in 0..hist.saturating_sub(1) {
            conv_state[t * dim + c] = conv_state[(t + 1) * dim + c];
        }
        if hist > 0 {
            conv_state[(hist - 1) * dim + c] = x[c];
        }
        out[c] = if apply_silu { silu(acc) } else { acc };
    }
}

/// CPU reference for Gated-DeltaNet / Mamba-2 recurrent linear-attention step (`NemoChonk`).
/// `state` is `[n_heads, head_k, head_v]`, `q`/`k` are `[n_heads, head_k]`, `v`/`out` are `[n_heads, head_v]`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_step_cpu(
    out: &mut [f32],
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
    n_heads: usize,
    head_k: usize,
    head_v: usize,
) {
    let scale = 1.0 / (head_k as f32).sqrt();
    for h in 0..n_heads {
        let qh = &q[h * head_k..(h + 1) * head_k];
        let kh = &k[h * head_k..(h + 1) * head_k];
        let vh = &v[h * head_v..(h + 1) * head_v];
        let q_norm = qh.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        let k_norm = kh.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        let q_inv = scale / q_norm;
        let k_inv = 1.0 / k_norm;
        let alpha = decay[h];
        let b = beta[h];
        let s_base = h * head_k * head_v;
        for (j, vj) in vh.iter().copied().enumerate() {
            let mut pred = 0.0f32;
            for (i, &ki) in kh.iter().enumerate() {
                let idx = s_base + i * head_v + j;
                state[idx] *= alpha;
                pred += state[idx] * (ki * k_inv);
            }
            let delta = b * (vj - pred);
            let mut o = 0.0f32;
            for (i, (&ki, &qi)) in kh.iter().zip(qh.iter()).enumerate() {
                let idx = s_base + i * head_v + j;
                state[idx] += (ki * k_inv) * delta;
                o += state[idx] * (qi * q_inv);
            }
            out[h * head_v + j] = o;
        }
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

    /// ggml `GGML_TYPE_NVFP4` (id 40): `dequantize_row_nvfp4` golden block, hand-evaluated from llama.cpp
    /// (`kvalues_mxfp4` = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}, `ggml_ue4m3_to_fp32` = UE4M3 * 0.5).
    #[test]
    fn nvfp4_block_matches_llama_cpp_golden() {
        use tllm_gguf::GgmlType;
        assert_eq!(GgmlType::from_u32(40), Some(GgmlType::NVFP4));
        assert_eq!(GgmlType::NVFP4.wire_id(), 40);
        assert_eq!(GgmlType::FP8E4M3.wire_id(), 43);
        assert_eq!(GgmlType::NVFP4.block(), (64, 36));
        // UE4M3: 0x38 = 1.0 (-> 0.5), 0x30 = 0.5 (-> 0.25), 0x40 = 2.0 (-> 1.0), 0x01 = 2^-9 (-> 2^-10).
        let mut blk = [0u8; 36];
        blk[..4].copy_from_slice(&[0x38, 0x30, 0x40, 0x01]);
        // Sub-block 0: byte j = (high nibble j + 8 -> low nibble j); nibble code = (j + s) % 16.
        for s in 0..4usize {
            for j in 0..8usize {
                let lo = (j + s) % 16;
                let hi = (j + 8 + s) % 16;
                blk[4 + s * 8 + j] = (lo | (hi << 4)) as u8;
            }
        }
        let mut out = [0f32; 64];
        dequant_gguf_row(GgmlType::NVFP4, &blk, &mut out).unwrap();
        const KV: [f32; 16] = [0., 1., 2., 3., 4., 6., 8., 12., 0., -1., -2., -3., -4., -6., -8., -12.];
        let d = [0.5f32, 0.25, 1.0, 2f32.powi(-10)];
        for s in 0..4usize {
            for j in 0..8usize {
                assert_eq!(out[s * 16 + j], KV[(j + s) % 16] * d[s], "sub {s} lo {j}");
                assert_eq!(out[s * 16 + j + 8], KV[(j + 8 + s) % 16] * d[s], "sub {s} hi {j}");
            }
        }
        // Spot values from the layout: sub-block 0 low nibbles 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6.
        assert_eq!(&out[..8], &[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
        // UE4M3 NaN (0x7f) and zero decode to a zero scale like ggml.
        assert_eq!(ue4m3_half(0x7f), 0.0);
        assert_eq!(ue4m3_half(0x00), 0.0);
        assert_eq!(ue4m3_half(0x7e), 448.0 * 0.5);
    }

    #[test]
    fn q1_0_and_q2_0_blocks() {
        use tllm_gguf::GgmlType;
        assert_eq!(GgmlType::from_u32(41), Some(GgmlType::Q1_0));
        assert_eq!(GgmlType::from_u32(42), Some(GgmlType::Q2_0));
        assert_eq!(GgmlType::from_u32(43), Some(GgmlType::FP8E4M3));

        // Q1_0: 128 elems / 18 bytes, bit ? d : -d
        let mut b1 = [0u8; 18];
        b1[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        b1[2] = 0b0000_0101; // elems 0,2 = +0.5; elems 1,3..7 = -0.5
        let mut o1 = vec![0f32; 128];
        dequant_gguf_row(GgmlType::Q1_0, &b1, &mut o1).unwrap();
        assert_eq!(&o1[..4], &[0.5, -0.5, 0.5, -0.5]);
        assert!(o1[8..].iter().all(|&v| v == -0.5));

        // Q2_0: 64 elems / 18 bytes, (q - 1) * d for q in 0..4 => -d, 0, +d, +2d
        let mut b2 = [0u8; 18];
        b2[..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        b2[2] = 0b11_10_01_00; // q = 0, 1, 2, 3
        let mut o2 = vec![0f32; 64];
        dequant_gguf_row(GgmlType::Q2_0, &b2, &mut o2).unwrap();
        assert_eq!(&o2[..4], &[-0.25, 0.0, 0.25, 0.5]);
    }

    #[test]
    fn iq1_iq2_iq3_dequant_rows() {
        use tllm_gguf::GgmlType;
        let cases = [
            (GgmlType::IQ2XXS, 66usize),
            (GgmlType::IQ2XS, 74),
            (GgmlType::IQ2S, 82),
            (GgmlType::IQ3XXS, 98),
            (GgmlType::IQ3S, 110),
            (GgmlType::IQ1S, 50),
            (GgmlType::IQ1M, 56),
        ];
        for (ty, bbytes) in cases {
            let mut b = vec![0u8; bbytes];
            if ty != GgmlType::IQ1M {
                b[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
            } else {
                // IQ1_M stores f16 super-scale across the top 4 bits of each u16 in scales[32..40].
                let d_bits = f16::from_f32(0.5).to_bits();
                for i in 0..4 {
                    let nib = ((d_bits >> (4 * i)) & 0x0f) << 12;
                    let w = 0x0111u16 | nib;
                    b[32 + i * 2..34 + i * 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            for (idx, byte) in b.iter_mut().enumerate().skip(2) {
                if ty == GgmlType::IQ1M && (32..40).contains(&idx) {
                    continue;
                }
                *byte = ((idx * 37 + 13) & 0xff) as u8;
            }
            let mut out = vec![0f32; 256];
            dequant_gguf_row(ty, &b, &mut out).unwrap();
            assert!(out.iter().all(|v| v.is_finite()), "{ty:?} produced non-finite value");
            assert!(out.iter().any(|&v| v != 0.0), "{ty:?} produced all zeros");
        }

        // Exact IQ3_S check: d = 0.5, scale nibble = 1 => db = 0.5 * (1 + 2*1) = 1.5;
        // qs0 = 0 => IQ3S_GRID[0], signs = 0b0000_0101 => negate j=0 and j=2.
        let mut bs = [0u8; 110];
        bs[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        bs[106] = 0x01; // ib=0, sub=0 scale nibble = 1
        bs[74] = 0b0000_0101;
        let mut os = vec![0f32; 256];
        dequant_iq3_s(&bs, &mut os);
        let g0 = crate::iq_grids::IQ3S_GRID[0];
        let exp0 = [
            -1.5 * ((g0 & 0xff) as f32),
            1.5 * (((g0 >> 8) & 0xff) as f32),
            -1.5 * (((g0 >> 16) & 0xff) as f32),
            1.5 * (((g0 >> 24) & 0xff) as f32),
        ];
        assert_eq!(&os[..4], &exp0);
    }
}
