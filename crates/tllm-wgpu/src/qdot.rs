//! Fused quantized dot products for the CPU tier (ported from llama.cpp's reference
//! `ggml_vec_dot_{q4_K,q5_K,q6_K,q8_0}_q8_{K,0}` in `ggml/src/ggml-cpu/quants.c`, MIT licensed).
//!
//! Instead of dequantizing every weight row to `f32` and doing an `f32` dot (the old path, which
//! also redid the dequantization for every prompt row), the activation row is quantized *once*
//! to `Q8_K` (`Q8_0` for `Q8_0` weights) and the dot product runs on integers directly against
//! the packed weight blocks. This is both ~4x less memory traffic and numerically identical to
//! llama.cpp's CPU backend.

use half::f16;
use tllm_gguf::GgmlType;

pub const QK_K: usize = 256;

/// `Q8_K`-quantized activation rows (`rows x n_blocks` blocks of 256 values).
pub struct Q8KRows {
    pub nb: usize,
    pub d: Vec<f32>,
    pub qs: Vec<i8>,
    pub bsums: Vec<i16>,
}

impl Q8KRows {
    /// `quantize_row_q8_K_ref` for `rows` consecutive rows of length `n_in` (multiple of 256).
    pub fn quantize(x: &[f32], n_in: usize, rows: usize) -> Self {
        debug_assert_eq!(n_in % QK_K, 0);
        let nb = n_in / QK_K;
        let mut d = vec![0.0f32; rows * nb];
        let mut qs = vec![0i8; rows * n_in];
        let mut bsums = vec![0i16; rows * nb * 16];
        for (bi, xb) in x[..rows * n_in].as_chunks::<QK_K>().0.iter().enumerate() {
            let mut amax = 0.0f32;
            let mut max = 0.0f32;
            for &v in xb {
                let ax = v.abs();
                if ax > amax {
                    amax = ax;
                    max = v;
                }
            }
            if amax == 0.0 {
                continue;
            }
            let iscale = -127.0 / max;
            let q = &mut qs[bi * QK_K..(bi + 1) * QK_K];
            for (dst, &v) in q.iter_mut().zip(xb) {
                *dst = ((iscale * v).round_ties_even() as i32).min(127) as i8;
            }
            for j in 0..16 {
                bsums[bi * 16 + j] = q[j * 16..j * 16 + 16].iter().map(|&v| v as i16).sum();
            }
            d[bi] = 1.0 / iscale;
        }
        Self { nb, d, qs, bsums }
    }

    #[inline]
    pub fn row(&self, r: usize) -> Q8KRow<'_> {
        let nb = self.nb;
        Q8KRow {
            d: &self.d[r * nb..(r + 1) * nb],
            qs: &self.qs[r * nb * QK_K..(r + 1) * nb * QK_K],
            bsums: &self.bsums[r * nb * 16..(r + 1) * nb * 16],
        }
    }
}

#[derive(Clone, Copy)]
pub struct Q8KRow<'a> {
    pub d: &'a [f32],
    pub qs: &'a [i8],
    pub bsums: &'a [i16],
}

/// `Q8_0`-quantized activation rows (blocks of 32).
pub struct Q80Rows {
    pub nb: usize,
    pub d: Vec<f32>,
    pub qs: Vec<i8>,
}

impl Q80Rows {
    pub fn quantize(x: &[f32], n_in: usize, rows: usize) -> Self {
        debug_assert_eq!(n_in % 32, 0);
        let nb = n_in / 32;
        let mut d = vec![0.0f32; rows * nb];
        let mut qs = vec![0i8; rows * n_in];
        for (bi, xb) in x[..rows * n_in].as_chunks::<32>().0.iter().enumerate() {
            let amax = xb.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let dd = amax / 127.0;
            d[bi] = dd;
            let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
            for (dst, &v) in qs[bi * 32..(bi + 1) * 32].iter_mut().zip(xb) {
                *dst = (v * id).round() as i8;
            }
        }
        Self { nb, d, qs }
    }

    #[inline]
    pub fn row(&self, r: usize) -> (&[f32], &[i8]) {
        (&self.d[r * self.nb..(r + 1) * self.nb], &self.qs[r * self.nb * 32..(r + 1) * self.nb * 32])
    }
}

pub enum QuantActs {
    K(Q8KRows),
    Z(Q80Rows),
}

/// Weight types with a fused integer kernel, given the row length.
pub fn has_fused_kernel(ty: GgmlType, n_in: usize) -> bool {
    match ty {
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => n_in.is_multiple_of(QK_K),
        GgmlType::Q8_0 => n_in.is_multiple_of(32),
        _ => false,
    }
}

impl QuantActs {
    pub fn new(ty: GgmlType, x: &[f32], n_in: usize, rows: usize) -> Self {
        match ty {
            GgmlType::Q8_0 => Self::Z(Q80Rows::quantize(x, n_in, rows)),
            _ => Self::K(Q8KRows::quantize(x, n_in, rows)),
        }
    }

    /// Dot of one packed weight row with activation row `r`.
    #[inline]
    pub fn dot(&self, ty: GgmlType, w_row: &[u8], r: usize) -> f32 {
        match (ty, self) {
            (GgmlType::Q4K, Self::K(a)) => dot_q4k(w_row, a.row(r)),
            (GgmlType::Q5K, Self::K(a)) => dot_q5k(w_row, a.row(r)),
            (GgmlType::Q6K, Self::K(a)) => dot_q6k(w_row, a.row(r)),
            (GgmlType::Q8_0, Self::Z(a)) => {
                let (d, q) = a.row(r);
                dot_q8_0(w_row, d, q)
            }
            _ => unreachable!("dot() called for a type without a fused kernel"),
        }
    }
}

#[inline(always)]
fn dot_u8_i8(a: &[u8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

#[inline(always)]
fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// `get_scale_min_k4`: 6-bit scale and min for sub-block `j` (0..8) from the 12 packed bytes.
#[inline(always)]
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

macro_rules! multiversion {
    ($(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident : $ty:ty),*) -> $ret:ty = $body:ident) => {
        $(#[$m])*
        $vis fn $name($($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma,bmi2")]
                unsafe fn avx2($($arg: $ty),*) -> $ret {
                    $body($($arg),*)
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    // SAFETY: feature presence checked above.
                    return unsafe { avx2($($arg),*) };
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                #[target_feature(enable = "dotprod")]
                unsafe fn dotprod($($arg: $ty),*) -> $ret {
                    $body($($arg),*)
                }
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: feature presence checked above.
                    return unsafe { dotprod($($arg),*) };
                }
            }
            $body($($arg),*)
        }
    };
}

#[inline(always)]
fn dot_q4k_body(w: &[u8], y: Q8KRow<'_>) -> f32 {
    let mut sumf = 0.0f32;
    for (bi, b) in w.as_chunks::<144>().0.iter().enumerate() {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let sc = &b[4..16];
        let qs = &b[16..144];
        let q8 = &y.qs[bi * QK_K..(bi + 1) * QK_K];
        let bs = &y.bsums[bi * 16..(bi + 1) * 16];
        let mut sumi = 0i32;
        let mut summ = 0i32;
        for c in 0..4 {
            let (s0, m0) = scale_min_k4(2 * c, sc);
            let (s1, m1) = scale_min_k4(2 * c + 1, sc);
            let q = &qs[c * 32..c * 32 + 32];
            let mut lo = [0u8; 32];
            let mut hi = [0u8; 32];
            for l in 0..32 {
                lo[l] = q[l] & 0x0f;
                hi[l] = q[l] >> 4;
            }
            sumi += s0 as i32 * dot_u8_i8(&lo, &q8[c * 64..c * 64 + 32]);
            sumi += s1 as i32 * dot_u8_i8(&hi, &q8[c * 64 + 32..c * 64 + 64]);
            summ += m0 as i32 * (bs[4 * c] as i32 + bs[4 * c + 1] as i32);
            summ += m1 as i32 * (bs[4 * c + 2] as i32 + bs[4 * c + 3] as i32);
        }
        sumf += d * y.d[bi] * sumi as f32 - dmin * y.d[bi] * summ as f32;
    }
    sumf
}

#[inline(always)]
fn dot_q5k_body(w: &[u8], y: Q8KRow<'_>) -> f32 {
    let mut sumf = 0.0f32;
    for (bi, b) in w.as_chunks::<176>().0.iter().enumerate() {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let sc = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        let q8 = &y.qs[bi * QK_K..(bi + 1) * QK_K];
        let bs = &y.bsums[bi * 16..(bi + 1) * 16];
        let mut sumi = 0i32;
        let mut summ = 0i32;
        for c in 0..4 {
            let (s0, m0) = scale_min_k4(2 * c, sc);
            let (s1, m1) = scale_min_k4(2 * c + 1, sc);
            let q = &qs[c * 32..c * 32 + 32];
            let (b0, b1) = (1u8 << (2 * c), 1u8 << (2 * c + 1));
            let mut lo = [0u8; 32];
            let mut hi = [0u8; 32];
            for l in 0..32 {
                lo[l] = (q[l] & 0x0f) + if qh[l] & b0 != 0 { 16 } else { 0 };
                hi[l] = (q[l] >> 4) + if qh[l] & b1 != 0 { 16 } else { 0 };
            }
            sumi += s0 as i32 * dot_u8_i8(&lo, &q8[c * 64..c * 64 + 32]);
            sumi += s1 as i32 * dot_u8_i8(&hi, &q8[c * 64 + 32..c * 64 + 64]);
            summ += m0 as i32 * (bs[4 * c] as i32 + bs[4 * c + 1] as i32);
            summ += m1 as i32 * (bs[4 * c + 2] as i32 + bs[4 * c + 3] as i32);
        }
        sumf += d * y.d[bi] * sumi as f32 - dmin * y.d[bi] * summ as f32;
    }
    sumf
}

#[inline(always)]
fn dot_q6k_body(w: &[u8], y: Q8KRow<'_>) -> f32 {
    let mut sumf = 0.0f32;
    for (bi, b) in w.as_chunks::<210>().0.iter().enumerate() {
        let ql = &b[0..128];
        let qh = &b[128..192];
        let sc = &b[192..208];
        let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
        let q8 = &y.qs[bi * QK_K..(bi + 1) * QK_K];
        let mut a = [0i8; QK_K];
        for h in 0..2 {
            let ql = &ql[h * 64..h * 64 + 64];
            let qh = &qh[h * 32..h * 32 + 32];
            let a = &mut a[h * 128..h * 128 + 128];
            for l in 0..32 {
                a[l] = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8 - 32;
                a[l + 32] = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                a[l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                a[l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            }
        }
        let mut sumi = 0i32;
        for g in 0..16 {
            sumi += sc[g] as i8 as i32 * dot_i8_i8(&a[g * 16..g * 16 + 16], &q8[g * 16..g * 16 + 16]);
        }
        sumf += d * y.d[bi] * sumi as f32;
    }
    sumf
}

#[inline(always)]
fn dot_q8_0_body(w: &[u8], ad: &[f32], aq: &[i8]) -> f32 {
    let mut sumf = 0.0f32;
    for (bi, b) in w.as_chunks::<34>().0.iter().enumerate() {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let mut s = 0i32;
        for l in 0..32 {
            s += (b[2 + l] as i8 as i32) * aq[bi * 32 + l] as i32;
        }
        sumf += d * ad[bi] * s as f32;
    }
    sumf
}

multiversion!(pub fn dot_q4k(w: &[u8], y: Q8KRow<'_>) -> f32 = dot_q4k_body);
multiversion!(pub fn dot_q5k(w: &[u8], y: Q8KRow<'_>) -> f32 = dot_q5k_body);
multiversion!(pub fn dot_q6k(w: &[u8], y: Q8KRow<'_>) -> f32 = dot_q6k_body);
multiversion!(pub fn dot_q8_0(w: &[u8], ad: &[f32], aq: &[i8]) -> f32 = dot_q8_0_body);

#[cfg(test)]
pub(crate) mod test_util {
    use super::*;

    pub(crate) fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    pub(crate) fn random_blocks(ty: GgmlType, n_in: usize, seed: &mut u64) -> Vec<u8> {
        // Random bytes with sane f16 scales so dequantized magnitudes stay O(1).
        let (bn, bb) = {
            let (e, b) = ty.block();
            (e as usize, b as usize)
        };
        let mut out = Vec::new();
        for _ in 0..n_in / bn {
            let mut blk: Vec<u8> = (0..bb).map(|_| (rnd(seed) * 127.0 + 128.0) as u8).collect();
            let set16 = |blk: &mut Vec<u8>, off: usize, v: f32| {
                blk[off..off + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
            };
            match ty {
                GgmlType::Q4K | GgmlType::Q5K => {
                    set16(&mut blk, 0, 0.01 * (1.0 + rnd(seed).abs()));
                    set16(&mut blk, 2, 0.01 * (1.0 + rnd(seed).abs()));
                }
                GgmlType::Q6K => set16(&mut blk, 208, 0.005 * (1.0 + rnd(seed).abs())),
                GgmlType::Q8_0 => set16(&mut blk, 0, 0.01 * (1.0 + rnd(seed).abs())),
                _ => unreachable!(),
            }
            out.extend_from_slice(&blk);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::{random_blocks, rnd};
    use super::*;
    use tllm_core::ops::dequant_gguf_row;

    /// Fused integer dot vs `dequant -> f32 dot`: the only difference is the Q8 activation
    /// quantization error (<~1% of the dot-product scale), exactly as in llama.cpp.
    #[test]
    fn fused_dots_match_dequantized_f32_reference() {
        let mut seed = 42u64;
        let n_in = 1024;
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
            let x: Vec<f32> = (0..n_in * 3).map(|_| rnd(&mut seed) * 3.0).collect();
            let acts = QuantActs::new(ty, &x, n_in, 3);
            for _ in 0..8 {
                let w = random_blocks(ty, n_in, &mut seed);
                let mut deq = vec![0.0f32; n_in];
                dequant_gguf_row(ty, &w, &mut deq).unwrap();
                for r in 0..3 {
                    let xr = &x[r * n_in..(r + 1) * n_in];
                    let reference: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                    let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                    let got = acts.dot(ty, &w, r);
                    assert!(
                        (got - reference).abs() <= 0.02 * scale.max(1e-3),
                        "{ty:?} row {r}: fused={got} ref={reference} (|terms|={scale})"
                    );
                }
            }
        }
    }

    #[test]
    fn q8k_quantization_matches_ggml_rounding_and_bsums() {
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin() * (1.0 + (i % 5) as f32)).collect();
        let q = Q8KRows::quantize(&x, 256, 1);
        let r = q.row(0);
        let (mut amax, mut max) = (0.0f32, 0.0f32);
        for &v in &x {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        assert!((r.d[0] - max / -127.0).abs() < 1e-6);
        // The signed max element quantizes to exactly -127 (iscale = -127 / max).
        let imax = x.iter().position(|&v| v == max).unwrap();
        assert_eq!(r.qs[imax], -127);
        for j in 0..16 {
            let s: i16 = r.qs[j * 16..j * 16 + 16].iter().map(|&v| v as i16).sum();
            assert_eq!(r.bsums[j], s);
        }
        for (i, &v) in x.iter().enumerate() {
            assert!((r.qs[i] as f32 * r.d[0] - v).abs() <= r.d[0].abs() * 0.51 + 1e-6, "idx {i}");
        }
    }
}
