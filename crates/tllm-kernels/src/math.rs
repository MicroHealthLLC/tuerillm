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

/// Counter-based uniform for device sampling (`sample_k`): a splitmix64 finalizer of
/// `(seed, token)` mapped to `v` in `(0, 1]` with ~2^-64 resolution near 0, so the exponential
/// variate `E = -ln(1 - v)` (and the Gumbel noise `-ln E`) has no visible truncation even over a
/// 262k vocabulary. Deterministic for a given request seed and token id.
#[inline(always)]
pub fn sample_uniform(seed: u64, token: u32) -> f32 {
    let mut z = seed ^ (token as u64).wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let (h1, h2) = ((z >> 32) as u32, z as u32);
    const INV32: f32 = 1.0 / 4_294_967_296.0;
    (h1 as f32 + (h2 as f32 + 0.5) * INV32) * INV32
}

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

/// One F16 element from 2 little-endian bytes (used for Q8_0/Q*_K block scales and F16 weights/KV).
#[inline]
pub fn f16_to_f32(lo: u8, hi: u8) -> f32 {
    f16::from_le_bytes([lo, hi]).to_f32()
}

/// Convert f32 to IEEE binary16 bit pattern (for F16 paged KV writes).
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    f16::from_f32(v).to_bits()
}

/// OCP FP8 E4M3FN byte -> f32 (for FP8 weights & FP8 paged KV cache).
#[inline]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    let mag = if exp == 0 {
        (mant as f32) * (1.0 / 512.0)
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

/// f32 -> OCP FP8 E4M3FN byte (saturating to max finite 448.0, RNE-ish mantissa).
#[inline]
#[allow(clippy::manual_clamp)]
pub fn f32_to_e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    let sign = if v.to_bits() >> 31 != 0 { 0x80u8 } else { 0u8 };
    let av = if v < 0.0 { -v } else { v };
    let av = if av > 448.0 { 448.0 } else { av };
    if av < 1.0 / 1024.0 {
        return sign;
    }
    if av < 1.0 / 64.0 {
        let m = (av * 512.0 + 0.5) as i32;
        let m = if m > 7 {
            7
        } else if m < 0 {
            0
        } else {
            m
        };
        return sign | (m as u8);
    }
    let bits = av.to_bits();
    let f_exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mut e = f_exp + 7;
    if e < 1 {
        e = 1;
    } else if e > 15 {
        e = 15;
    }
    let base = f32::from_bits(((e - 7 + 127) as u32) << 23);
    let mut m = ((av / base - 1.0) * 8.0 + 0.5) as i32;
    if m >= 8 {
        m = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && m >= 7) {
        return sign | 0x7e;
    }
    sign | ((e as u8) << 3) | ((m as u8) & 0x07)
}

/// MXFP4 code points doubled into exact signed `i8` integers (`2 * MXFP4_VALUES[i]`).
/// Enables 100% lossless hardware `dp4a.s32.s32` dot products on MXFP4 weights (`0.5 * e8m0` post-scale).
pub const MXFP4_X2_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Powers of 3 for base-3 ternary `TQ1_0` unpacking.
pub const TQ1_POW3: [u16; 5] = [1, 3, 9, 27, 81];
/// Non-linear 4-bit lookup table shared by IQ4_NL and IQ4_XS (`kvalues_iq4nl` in ggml).
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Unpack 6-bit scale & min pair `j` (0..8) from a 12-byte K-quant scale array (`Q4_K`/`Q5_K`).
///
/// # Safety
/// `scales` must point to at least 12 readable bytes and `j < 8`.
#[inline]
pub unsafe fn scale_min_k4_ptr(scales: *const u8, j: usize) -> (u8, u8) {
    if j < 4 {
        (*scales.add(j) & 63, *scales.add(j + 4) & 63)
    } else {
        (
            (*scales.add(j + 4) & 0x0f) | ((*scales.add(j - 4) >> 6) << 4),
            (*scales.add(j + 4) >> 4) | ((*scales.add(j) >> 6) << 4),
        )
    }
}

/// Unpack signed 6-bit scale `is` (0..16, already shifted by -32) from a 12-byte `Q3_K` scale array.
///
/// # Safety
/// `sc` must point to at least 12 readable bytes and `is < 16`.
#[inline]
pub unsafe fn q3_k_scale_ptr(sc: *const u8, is: usize) -> i32 {
    let low4 = if is < 8 { *sc.add(is) & 0x0f } else { *sc.add(is - 8) >> 4 };
    let hi_shift = 2 * (is / 4);
    let hi2 = (*sc.add(8 + (is & 3)) >> hi_shift) & 0x03;
    ((low4 | (hi2 << 4)) as i32) - 32
}

/// Row byte stride for `n_in` elements of `ggml_type` (ids match `tllm_gguf::GgmlType`).
#[inline]
pub fn gguf_row_bytes(n_in: usize, ggml_type: u32) -> usize {
    match ggml_type {
        0 => n_in * 4,            // F32
        1 | 30 => n_in * 2,       // F16 | BF16
        40 => n_in,               // FP8_E4M3
        2 | 20 => n_in / 32 * 18, // Q4_0 | IQ4_NL
        3 => n_in / 32 * 20,      // Q4_1
        6 => n_in / 32 * 22,      // Q5_0
        7 => n_in / 32 * 24,      // Q5_1
        8 => n_in / 32 * 34,      // Q8_0
        9 => n_in / 32 * 36,      // Q8_1
        10 => n_in / 256 * 84,    // Q2_K
        11 => n_in / 256 * 110,   // Q3_K
        12 => n_in / 256 * 144,   // Q4_K
        13 => n_in / 256 * 176,   // Q5_K
        14 => n_in / 256 * 210,   // Q6_K
        15 => n_in / 256 * 292,   // Q8_K
        23 => n_in / 256 * 136,   // IQ4_XS
        16 => n_in / 256 * 66,    // IQ2_XXS
        17 => n_in / 256 * 74,    // IQ2_XS
        18 => n_in / 256 * 98,    // IQ3_XXS
        19 => n_in / 256 * 50,    // IQ1_S
        21 => n_in / 256 * 110,   // IQ3_S
        22 => n_in / 256 * 82,    // IQ2_S
        29 => n_in / 256 * 56,    // IQ1_M
        34 => n_in / 256 * 54,    // TQ1_0
        35 => n_in / 256 * 66,    // TQ2_0
        39 => n_in / 32 * 17,     // MXFP4
        42 => n_in / 64 * 18,     // Q2_0
        41 => n_in / 128 * 18,    // Q1_0
        16 => n_in / 256 * 66,    // IQ2_XXS
        17 => n_in / 256 * 74,    // IQ2_XS
        18 => n_in / 256 * 98,    // IQ3_XXS
        19 => n_in / 256 * 50,    // IQ1_S
        21 => n_in / 256 * 110,   // IQ3_S
        22 => n_in / 256 * 82,    // IQ2_S
        29 => n_in / 256 * 56,    // IQ1_M
        44 => n_in / 64 * 36,     // NVFP4
        _ => 0,
    }
}

// ---- IQ-type grouped decode (shared by `gemm_pipe` bf16 dequant and the per-element reference) ----
#[path = "../../tllm-core/src/iq_grids.rs"]
mod iq_grids;

static IQ2XXS_GRID: [u32; 512] = iq_grids::IQ2XXS_GRID;
static IQ2XS_GRID: [u32; 1024] = iq_grids::IQ2XS_GRID;
static IQ2S_GRID: [u32; 2048] = iq_grids::IQ2S_GRID;
static IQ3XXS_GRID: [u32; 256] = iq_grids::IQ3XXS_GRID;
static IQ3S_GRID: [u32; 512] = iq_grids::IQ3S_GRID;
static IQ1_GRID: [u32; 1024] = iq_grids::IQ1_GRID;
static KSIGNS: [u32; 32] = iq_grids::KSIGNS_IQ2XS;

#[inline(always)]
pub(crate) unsafe fn b(p: *const u8, o: usize) -> u32 {
    *p.add(o) as u32
}
#[inline(always)]
unsafe fn ld16(p: *const u8, o: usize) -> u32 {
    b(p, o) | (b(p, o + 1) << 8)
}
#[inline(always)]
unsafe fn ld32(p: *const u8, o: usize) -> u32 {
    ld16(p, o) | (ld16(p, o + 2) << 16)
}
#[inline(always)]
unsafe fn f16at(p: *const u8, o: usize) -> f32 {
    f16_to_f32(*p.add(o), *p.add(o + 1))
}
#[inline(always)]
unsafe fn ksign(i: u32) -> u32 {
    (KSIGNS[(i >> 2) as usize] >> ((i & 3) * 8)) & 0xff
}
#[inline(always)]
unsafe fn tbl(t: &'static [u32], i: u32) -> u32 {
    *t.as_ptr().add(i as usize)
}

/// 8 grid bytes (`g_lo` elements 0..4, `g_hi` elements 4..8) scaled by `db`, negated where `signs` has the bit set.
#[inline(always)]
fn emit(g_lo: u32, g_hi: u32, signs: u32, db: f32) -> [f32; 8] {
    let mut o = [0f32; 8];
    for j in 0..4 {
        let v1 = ((g_lo >> (8 * j)) & 0xff) as f32 * db;
        let v2 = ((g_hi >> (8 * j)) & 0xff) as f32 * db;
        o[j] = if (signs >> j) & 1 != 0 { -v1 } else { v1 };
        o[4 + j] = if (signs >> (4 + j)) & 1 != 0 { -v2 } else { v2 };
    }
    o
}

#[inline(always)]
unsafe fn iq1_val(idx: u32, j: u32) -> f32 {
    let bit_pos = idx * 8 + j;
    let gw = tbl(&IQ1_GRID, bit_pos >> 4);
    let c = (gw >> ((bit_pos & 15) * 2)) & 3;
    (((c << 30) as i32) >> 30) as f32
}

#[inline(always)]
unsafe fn iq1_emit(idx: u32, dl: f32, delta: f32) -> [f32; 8] {
    let mut o = [0f32; 8];
    for j in 0..8 {
        o[j as usize] = dl * (iq1_val(idx, j) + delta);
    }
    o
}

/// Decode 8 elements starting at element `e` (a multiple of 8) of an IQ-type row (`ty` in 16..=22, 29).
#[inline(always)]
pub unsafe fn dequant_iq8(row: *const u8, e: u32, ty: u32) -> [f32; 8] {
    let r = e & 255;
    let l = (r >> 3) & 3;
    match ty {
        16 => {
            let p = row.add((e >> 8) as usize * 66);
            let ib32 = r >> 5;
            let off = 2 + ib32 as usize * 8;
            let aux1 = ld32(p, off + 4);
            let db = f16at(p, 0) * (0.5 + (aux1 >> 28) as f32) * 0.25;
            let gi = b(p, off + l as usize);
            emit(
                tbl(&IQ2XXS_GRID, gi * 2),
                tbl(&IQ2XXS_GRID, gi * 2 + 1),
                ksign((aux1 >> (7 * l)) & 127),
                db,
            )
        }
        17 => {
            let p = row.add((e >> 8) as usize * 74);
            let ib32 = r >> 5;
            let q = ld16(p, 2 + (4 * ib32 + l) as usize * 2);
            let sc = b(p, 66 + ib32 as usize);
            let nib = if l < 2 { sc & 15 } else { sc >> 4 };
            let db = f16at(p, 0) * (0.5 + nib as f32) * 0.25;
            let gi = q & 511;
            emit(tbl(&IQ2XS_GRID, gi * 2), tbl(&IQ2XS_GRID, gi * 2 + 1), ksign(q >> 9), db)
        }
        22 => {
            let p = row.add((e >> 8) as usize * 82);
            let ib32 = (r >> 5) as usize;
            let sc = b(p, 74 + ib32);
            let nib = if l < 2 { sc & 15 } else { sc >> 4 };
            let db = f16at(p, 0) * (0.5 + nib as f32) * 0.25;
            let qh = b(p, 66 + ib32);
            let qs = b(p, 2 + ib32 * 4 + l as usize);
            let signs = b(p, 34 + ib32 * 4 + l as usize);
            let gi = qs | ((qh << (8 - 2 * l)) & 0x300);
            emit(tbl(&IQ2S_GRID, gi * 2), tbl(&IQ2S_GRID, gi * 2 + 1), signs, db)
        }
        18 => {
            let p = row.add((e >> 8) as usize * 98);
            let ib32 = (r >> 5) as usize;
            let aux = ld32(p, 66 + 4 * ib32);
            let db = f16at(p, 0) * (0.5 + (aux >> 28) as f32) * 0.5;
            let g1 = tbl(&IQ3XXS_GRID, b(p, 2 + ib32 * 8 + 2 * l as usize));
            let g2 = tbl(&IQ3XXS_GRID, b(p, 2 + ib32 * 8 + 2 * l as usize + 1));
            emit(g1, g2, ksign((aux >> (7 * l)) & 127), db)
        }
        21 => {
            let p = row.add((e >> 8) as usize * 110);
            let ib = (r >> 6) as usize;
            let sub = (r >> 5) & 1;
            let ib32 = ib * 2 + sub as usize;
            let sc = b(p, 106 + ib);
            let db = f16at(p, 0) * (1 + 2 * if sub == 0 { sc & 15 } else { sc >> 4 }) as f32;
            let qh = b(p, 66 + ib32);
            let qs0 = b(p, 2 + ib32 * 8 + 2 * l as usize);
            let qs1 = b(p, 2 + ib32 * 8 + 2 * l as usize + 1);
            let signs = b(p, 74 + ib32 * 4 + l as usize);
            let g1 = tbl(&IQ3S_GRID, qs0 | ((qh << (8 - 2 * l)) & 256));
            let g2 = tbl(&IQ3S_GRID, qs1 | ((qh << (7 - 2 * l)) & 256));
            emit(g1, g2, signs, db)
        }
        19 => {
            let p = row.add((e >> 8) as usize * 50);
            let ib = (r >> 5) as usize;
            let qh = ld16(p, 34 + ib * 2);
            let dl = f16at(p, 0) * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
            let idx = b(p, 2 + ib * 4 + l as usize) | (((qh >> (3 * l)) & 7) << 8);
            iq1_emit(idx, dl, delta)
        }
        29 => {
            let p = row.add((e >> 8) as usize * 56);
            let ib = (r >> 5) as usize;
            let s0 = ld16(p, 48);
            let s1 = ld16(p, 50);
            let s2 = ld16(p, 52);
            let s3 = ld16(p, 54);
            let sb = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
            let d = f16_to_f32((sb & 0xff) as u8, (sb >> 8) as u8);
            let sc = match ib >> 1 {
                0 => s0,
                1 => s1,
                2 => s2,
                _ => s3,
            };
            let sh = 6 * (ib as u32 & 1) + if l >= 2 { 3 } else { 0 };
            let dl = d * (2 * ((sc >> sh) & 7) + 1) as f32;
            let qh = b(p, 32 + ib * 2 + (l as usize >> 1));
            let (idx, neg) = if l & 1 == 0 {
                (b(p, ib * 4 + l as usize) | ((qh << 8) & 0x700), qh & 0x08)
            } else {
                (b(p, ib * 4 + l as usize) | ((qh << 4) & 0x700), qh & 0x80)
            };
            iq1_emit(idx, dl, if neg != 0 { -0.125 } else { 0.125 })
        }
        _ => [0f32; 8],
    }
}

/// O(1) in-register dequantization of element `e` (`0..n_in`) from a compressed GGUF row `w`.
/// Shared between GPU PTX kernels (`gemv_gguf`, `gemm_gguf_b8`, `gemm_gguf_reg`, `embed_gather_gguf`)
/// and host golden tests so every single format is verified bit-for-bit against `tllm_core::ops`.
///
/// # Safety
/// `w` must point to a valid GGUF row of type `ggml_type` containing at least `e + 1` elements.
#[inline]
pub unsafe fn dequant_gguf_elem(w: *const u8, e: usize, ggml_type: u32) -> f32 {
    match ggml_type {
        0 => {
            let off = e * 4;
            f32::from_le_bytes([*w.add(off), *w.add(off + 1), *w.add(off + 2), *w.add(off + 3)])
        }
        1 => {
            let off = e * 2;
            f16_to_f32(*w.add(off), *w.add(off + 1))
        }
        30 => {
            let off = e * 2;
            bf16_bits_to_f32((*w.add(off) as u16) | ((*w.add(off + 1) as u16) << 8))
        }
        40 => e4m3_to_f32(*w.add(e)),
        2 => {
            // Q4_0: 32 elems / 18 B
            let base = (e / 32) * 18;
            let j = e & 31;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            let qb = *w.add(base + 2 + (j & 15));
            let q = if j < 16 { qb & 0x0f } else { qb >> 4 };
            d * ((q as i32 - 8) as f32)
        }
        3 => {
            // Q4_1: 32 elems / 20 B
            let base = (e / 32) * 20;
            let j = e & 31;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            let m = f16_to_f32(*w.add(base + 2), *w.add(base + 3));
            let qb = *w.add(base + 4 + (j & 15));
            let q = if j < 16 { qb & 0x0f } else { qb >> 4 };
            d * (q as f32) + m
        }
        6 => {
            // Q5_0: 32 elems / 22 B
            let base = (e / 32) * 22;
            let j = e & 31;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            let qh = u32::from_le_bytes([*w.add(base + 2), *w.add(base + 3), *w.add(base + 4), *w.add(base + 5)]);
            let qb = *w.add(base + 6 + (j & 15));
            let ql = if j < 16 { qb & 0x0f } else { qb >> 4 };
            let hb = (((qh >> j) & 1) as u8) << 4;
            d * (((ql | hb) as i32 - 16) as f32)
        }
        7 => {
            // Q5_1: 32 elems / 24 B
            let base = (e / 32) * 24;
            let j = e & 31;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            let m = f16_to_f32(*w.add(base + 2), *w.add(base + 3));
            let qh = u32::from_le_bytes([*w.add(base + 4), *w.add(base + 5), *w.add(base + 6), *w.add(base + 7)]);
            let qb = *w.add(base + 8 + (j & 15));
            let ql = if j < 16 { qb & 0x0f } else { qb >> 4 };
            let hb = (((qh >> j) & 1) as u8) << 4;
            d * ((ql | hb) as f32) + m
        }
        16 | 17 | 18 | 19 | 21 | 22 | 29 => {
            dequant_iq8(w, (e as u32) & !7, ggml_type)[e & 7]
        }
        8 => {
            // Q8_0: 32 elems / 34 B
            let base = (e / 32) * 34;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            d * (*w.add(base + 2 + (e & 31)) as i8 as f32)
        }
        9 => {
            // Q8_1: 32 elems / 36 B
            let base = (e / 32) * 36;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            d * (*w.add(base + 4 + (e & 31)) as i8 as f32)
        }
        10 => {
            // Q2_K: 256 elems / 84 B
            let base = (e / 256) * 84;
            let idx = e & 255;
            let half_idx = idx >> 7;
            let rem = idx & 127;
            let j = rem >> 5;
            let l = rem & 31;
            let sc = *w.add(base + (idx >> 4));
            let q = (*w.add(base + 16 + half_idx * 32 + l) >> (2 * j)) & 3;
            let d = f16_to_f32(*w.add(base + 80), *w.add(base + 81));
            let min = f16_to_f32(*w.add(base + 82), *w.add(base + 83));
            d * ((sc & 0x0f) as f32) * (q as f32) - min * ((sc >> 4) as f32)
        }
        11 => {
            // Q3_K: 256 elems / 110 B
            let base = (e / 256) * 110;
            let idx = e & 255;
            let half_idx = idx >> 7;
            let rem = idx & 127;
            let j = rem >> 5;
            let l = rem & 31;
            let q2 = (*w.add(base + 32 + half_idx * 32 + l) >> (2 * j)) & 3;
            let m_bit = 1u8 << (4 * half_idx + j);
            let hm = if (*w.add(base + l) & m_bit) != 0 { 0i32 } else { 4i32 };
            let sc = q3_k_scale_ptr(w.add(base + 96), idx >> 4);
            let d = f16_to_f32(*w.add(base + 108), *w.add(base + 109));
            d * (sc as f32) * ((q2 as i32 - hm) as f32)
        }
        12 => {
            // Q4_K: 256 elems / 144 B
            let base = (e / 256) * 144;
            let idx = e & 255;
            let chunk = idx >> 6;
            let rem = idx & 63;
            let high = rem >= 32;
            let l = rem & 31;
            let is = 2 * chunk + (high as usize);
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            let dmin = f16_to_f32(*w.add(base + 2), *w.add(base + 3));
            let (sc, m) = scale_min_k4_ptr(w.add(base + 4), is);
            let qb = *w.add(base + 16 + chunk * 32 + l);
            let q = if high { qb >> 4 } else { qb & 0x0f };
            d * (sc as f32) * (q as f32) - dmin * (m as f32)
        }
        13 => {
            // Q5_K: 256 elems / 176 B
            let base = (e / 256) * 176;
            let idx = e & 255;
            let chunk = idx >> 6;
            let rem = idx & 63;
            let high = rem >= 32;
            let l = rem & 31;
            let is = 2 * chunk + (high as usize);
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            let dmin = f16_to_f32(*w.add(base + 2), *w.add(base + 3));
            let (sc, m) = scale_min_k4_ptr(w.add(base + 4), is);
            let hb = ((*w.add(base + 16 + l) >> is) & 1) << 4;
            let qb = *w.add(base + 48 + chunk * 32 + l);
            let ql = if high { qb >> 4 } else { qb & 0x0f };
            d * (sc as f32) * ((ql | hb) as f32) - dmin * (m as f32)
        }
        14 => {
            // Q6_K: 256 elems / 210 B
            let base = (e / 256) * 210;
            let idx = e & 255;
            let half_idx = idx >> 7;
            let rem = idx & 127;
            let q_grp = rem >> 5;
            let l = rem & 31;
            let ql_b = *w.add(base + half_idx * 64 + l + (q_grp & 1) * 32);
            let low4 = if q_grp < 2 { ql_b & 0x0f } else { ql_b >> 4 };
            let high2 = ((*w.add(base + 128 + half_idx * 32 + l) >> (2 * q_grp)) & 3) << 4;
            let q = ((low4 | high2) as i32) - 32;
            let sc = *w.add(base + 192 + (idx >> 4)) as i8;
            let d = f16_to_f32(*w.add(base + 208), *w.add(base + 209));
            d * (sc as f32) * (q as f32)
        }
        15 => {
            // Q8_K: 256 elems / 292 B
            let base = (e / 256) * 292;
            let idx = e & 255;
            let d = f32::from_le_bytes([*w.add(base), *w.add(base + 1), *w.add(base + 2), *w.add(base + 3)]);
            d * (*w.add(base + 4 + idx) as i8 as f32)
        }
        20 => {
            // IQ4_NL: 32 elems / 18 B
            let base = (e / 32) * 18;
            let j = e & 31;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            let qb = *w.add(base + 2 + (j & 15));
            let nib = if j < 16 { qb & 0x0f } else { qb >> 4 };
            d * (KVALUES_IQ4NL[nib as usize] as f32)
        }
        23 => {
            // IQ4_XS: 256 elems / 136 B
            let base = (e / 256) * 136;
            let idx = e & 255;
            let ib = idx >> 5;
            let j = idx & 31;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            let scales_h = u16::from_le_bytes([*w.add(base + 2), *w.add(base + 3)]);
            let ls =
                ((*w.add(base + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0f) | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
            let dl = d * ((ls as i32 - 32) as f32);
            let qb = *w.add(base + 8 + ib * 16 + (j & 15));
            let nib = if j < 16 { qb & 0x0f } else { qb >> 4 };
            dl * (KVALUES_IQ4NL[nib as usize] as f32)
        }
        34 => {
            // TQ1_0: 256 elems / 54 B
            let base = (e / 256) * 54;
            let idx = e & 255;
            let d = f16_to_f32(*w.add(base + 52), *w.add(base + 53));
            let q = if idx < 160 {
                let m = idx / 32;
                let l = idx & 31;
                let xi = ((((*w.add(base + l) as u16) * TQ1_POW3[m]) & 0xff) * 3) >> 8;
                xi as i32 - 1
            } else if idx < 240 {
                let idx2 = idx - 160;
                let m = idx2 / 16;
                let l = idx2 & 15;
                let xi = ((((*w.add(base + 32 + l) as u16) * TQ1_POW3[m]) & 0xff) * 3) >> 8;
                xi as i32 - 1
            } else {
                let idx3 = idx - 240;
                let m = idx3 >> 2;
                let l = idx3 & 3;
                let xi = ((((*w.add(base + 48 + l) as u16) * TQ1_POW3[m]) & 0xff) * 3) >> 8;
                xi as i32 - 1
            };
            d * (q as f32)
        }
        35 => {
            // TQ2_0: 256 elems / 66 B
            let base = (e / 256) * 66;
            let idx = e & 255;
            let half_idx = idx >> 7;
            let rem = idx & 127;
            let m = rem >> 5;
            let l = rem & 31;
            let d = f16_to_f32(*w.add(base + 64), *w.add(base + 65));
            let q = ((*w.add(base + half_idx * 32 + l) >> (2 * m)) & 3) as i32 - 1;
            d * (q as f32)
        }
        39 => {
            // MXFP4: 32 elems / 17 B
            let base = (e / 32) * 17;
            let j = e & 31;
            let d = e8m0_to_f32(*w.add(base));
            let qb = *w.add(base + 1 + (j & 15));
            let nib = if j < 16 { qb & 0x0f } else { qb >> 4 };
            MXFP4_VALUES[nib as usize] * d
        }
        44 => {
            // NVFP4: 64 elems / 36 B (4 UE4M3 sub-block scales + 32 B nibbles)
            let base = (e / 64) * 36;
            let j = e & 63;
            let (s, r) = (j >> 4, j & 15);
            let d = ue4m3_half(*w.add(base + s));
            let qb = *w.add(base + 4 + s * 8 + (r & 7));
            let nib = if r < 8 { qb & 0x0f } else { qb >> 4 };
            MXFP4_VALUES[nib as usize] * 2.0 * d
        }
        42 => {
            // Q2_0: 64 elems / 18 B (`f16 d`, `qs[16]`); `(q - 1) * d`, q = 2-bit field j % 4 of byte j / 4.
            let base = (e / 64) * 18;
            let j = e & 63;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            let q = ((*w.add(base + 2 + (j >> 2)) >> ((j & 3) * 2)) & 3) as i32;
            d * ((q - 1) as f32)
        }
        41 => {
            // Q1_0: 128 elems / 18 B
            let base = (e / 128) * 18;
            let j = e & 127;
            let d = f16_to_f32(*w.add(base), *w.add(base + 1));
            if (*w.add(base + 2 + (j >> 3)) >> (j & 7)) & 1 != 0 {
                d
            } else {
                -d
            }
        }
        16 | 17 | 22 | 18 | 21 | 19 | 29 => dequant_iq_elem(w, e, ggml_type),
        _ => 0.0,
    }
}

static G_IQ2XXS: [u32; 512] = crate::iq_grids::IQ2XXS_GRID;
static G_IQ2XS: [u32; 1024] = crate::iq_grids::IQ2XS_GRID;
static G_IQ2S: [u32; 2048] = crate::iq_grids::IQ2S_GRID;
static G_IQ3XXS: [u32; 256] = crate::iq_grids::IQ3XXS_GRID;
static G_IQ3S: [u32; 512] = crate::iq_grids::IQ3S_GRID;
static G_IQ1: [u32; 1024] = crate::iq_grids::IQ1_GRID;

#[inline]
unsafe fn ld_u16_le(w: *const u8) -> u32 {
    (*w as u32) | ((*w.add(1) as u32) << 8)
}

#[inline]
unsafe fn ld_u32_le(w: *const u8) -> u32 {
    ld_u16_le(w) | (ld_u16_le(w.add(2)) << 16)
}

/// `ksigns_iq2xs[v]`: 7-bit sign field plus its parity bit.
#[inline]
fn ksign7(v: u32) -> u32 {
    let v = v & 127;
    v | ((v.count_ones() & 1) << 7)
}

#[inline]
fn iq1_trit(idx: usize, j: usize) -> f32 {
    let bit_pos = idx * 8 + j;
    let g = (G_IQ1[bit_pos >> 4] >> ((bit_pos & 15) * 2)) & 3;
    (((g << 30) as i32) >> 30) as f32
}

#[inline]
fn grid_byte(word: u32, j: usize) -> f32 {
    ((word >> ((j & 3) * 8)) & 0xff) as f32
}

/// Element dequant for the IQ1/IQ2/IQ3 families (same math as `tllm_core::ops::dequant_iq*`).
#[inline]
unsafe fn dequant_iq_elem(w: *const u8, e: usize, ty: u32) -> f32 {
    let idx = e & 255;
    let ib32 = idx >> 5;
    let l = (idx >> 3) & 3;
    let j = idx & 7;
    let sgn = |signs: u32| if (signs >> j) & 1 != 0 { -1.0f32 } else { 1.0f32 };
    match ty {
        16 => {
            let b = w.add((e / 256) * 66);
            let d = f16_to_f32(*b, *b.add(1));
            let off = 2 + ib32 * 8;
            let aux1 = ld_u32_le(b.add(off + 4));
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            let gi = *b.add(off + l) as usize;
            db * grid_byte(G_IQ2XXS[gi * 2 + (j >> 2)], j) * sgn(ksign7(aux1 >> (7 * l)))
        }
        17 => {
            let b = w.add((e / 256) * 74);
            let d = f16_to_f32(*b, *b.add(1));
            let sc = *b.add(66 + ib32) as u32;
            let dl = d * (0.5 + ((sc >> (4 * (l >> 1))) & 0xf) as f32) * 0.25;
            let q = ld_u16_le(b.add(2 + (4 * ib32 + l) * 2));
            let gi = (q & 511) as usize;
            dl * grid_byte(G_IQ2XS[gi * 2 + (j >> 2)], j) * sgn(ksign7(q >> 9))
        }
        22 => {
            let b = w.add((e / 256) * 82);
            let d = f16_to_f32(*b, *b.add(1));
            let sc = *b.add(74 + ib32) as u32;
            let dl = d * (0.5 + ((sc >> (4 * (l >> 1))) & 0xf) as f32) * 0.25;
            let qh = *b.add(66 + ib32) as usize;
            let qs = *b.add(2 + ib32 * 4 + l) as usize;
            let signs = *b.add(34 + ib32 * 4 + l) as u32;
            let gi = qs | ((qh << (8 - 2 * l)) & 0x300);
            dl * grid_byte(G_IQ2S[gi * 2 + (j >> 2)], j) * sgn(signs)
        }
        18 => {
            let b = w.add((e / 256) * 98);
            let d = f16_to_f32(*b, *b.add(1));
            let aux32 = ld_u32_le(b.add(66 + 4 * ib32));
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            let gi = *b.add(2 + ib32 * 8 + 2 * l + (j >> 2)) as usize;
            db * grid_byte(G_IQ3XXS[gi], j) * sgn(ksign7(aux32 >> (7 * l)))
        }
        21 => {
            let b = w.add((e / 256) * 110);
            let d = f16_to_f32(*b, *b.add(1));
            let sc = *b.add(106 + (ib32 >> 1)) as u32;
            let db = d * (1 + 2 * ((sc >> (4 * (ib32 & 1))) & 0xf)) as f32;
            let qh = *b.add(66 + ib32) as usize;
            let qs = *b.add(2 + ib32 * 8 + 2 * l + (j >> 2)) as usize;
            let signs = *b.add(74 + ib32 * 4 + l) as u32;
            let hb = if j < 4 { (qh << (8 - 2 * l)) & 256 } else { (qh << (7 - 2 * l)) & 256 };
            db * grid_byte(G_IQ3S[qs | hb], j) * sgn(signs)
        }
        19 => {
            let b = w.add((e / 256) * 50);
            let d = f16_to_f32(*b, *b.add(1));
            let qh = ld_u16_le(b.add(34 + ib32 * 2));
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
            let gi = (*b.add(2 + ib32 * 4 + l) as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
            dl * (iq1_trit(gi, j) + delta)
        }
        _ => {
            // IQ1_M (29)
            let b = w.add((e / 256) * 56);
            let sc0 = ld_u16_le(b.add(48));
            let sc1 = ld_u16_le(b.add(50));
            let sc2 = ld_u16_le(b.add(52));
            let sc3 = ld_u16_le(b.add(54));
            let scale_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
            let d = f16::from_bits(scale_bits as u16).to_f32();
            let scw = ld_u16_le(b.add(48 + 2 * (ib32 >> 1)));
            let sh = 6 * (ib32 & 1) + if l >= 2 { 3 } else { 0 };
            let dl = d * (2 * ((scw >> sh) & 7) + 1) as f32;
            let qh = *b.add(32 + ib32 * 2 + (l >> 1)) as usize;
            let (hi, dbit) = if l & 1 == 0 { ((qh << 8) & 0x700, 0x08) } else { ((qh << 4) & 0x700, 0x80) };
            let gi = (*b.add(ib32 * 4 + l) as usize) | hi;
            let delta = if qh & dbit != 0 { -0.125 } else { 0.125 };
            dl * (iq1_trit(gi, j) + delta)
        }
    }
}

/// `ksigns_iq2xs[idx]` (7-bit sign pattern + parity bit), idx < 128.
#[inline]
pub fn iq_ksign(idx: usize) -> u8 {
    ksign7(idx as u32) as u8
}

/// UE4M3 NVFP4 sub-block scale, halved (matches the doubled E2M1 code points; `0` / `0x7f` -> 0).
#[inline]
pub fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xf) as u32;
    let man = (x & 7) as f32;
    let raw = if exp == 0 { man * (1.0 / 512.0) } else { (1.0 + man * 0.125) * f32::from_bits((exp + 120) << 23) };
    raw * 0.5
}

/// Read one KV element from a physical paged KV pool (`kv_dtype`: 0 = F16, 1 = BF16, 2 = FP8_E4M3).
///
/// # Safety
/// `pool` must point to at least `(idx + 1) * bytes_per_elem(kv_dtype)` readable bytes.
#[inline]
pub unsafe fn read_kv_elem(pool: *const u8, idx: usize, kv_dtype: u32) -> f32 {
    match kv_dtype {
        0 => {
            let off = idx * 2;
            f16_to_f32(*pool.add(off), *pool.add(off + 1))
        }
        1 => {
            let off = idx * 2;
            bf16_bits_to_f32((*pool.add(off) as u16) | ((*pool.add(off + 1) as u16) << 8))
        }
        _ => e4m3_to_f32(*pool.add(idx)),
    }
}

/// Write one KV element into a physical paged KV pool (`kv_dtype`: 0 = F16, 1 = BF16, 2 = FP8_E4M3).
///
/// # Safety
/// `pool` must point to at least `(idx + 1) * bytes_per_elem(kv_dtype)` writable bytes.
#[inline]
pub unsafe fn write_kv_elem(pool: *mut u8, idx: usize, val: f32, kv_dtype: u32) {
    match kv_dtype {
        0 => {
            let bits = f32_to_f16_bits(val).to_le_bytes();
            let off = idx * 2;
            *pool.add(off) = bits[0];
            *pool.add(off + 1) = bits[1];
        }
        1 => {
            let bits = f32_to_bf16_bits(val).to_le_bytes();
            let off = idx * 2;
            *pool.add(off) = bits[0];
            *pool.add(off + 1) = bits[1];
        }
        _ => {
            *pool.add(idx) = f32_to_e4m3(val);
        }
    }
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

/// Natural logarithm `ln(x)` without libm, identical on host and `nvptx64` (`< 1 ULP` across
/// all positive finite `f32`, including subnormals). Reduces `m` into `[1/sqrt(2), sqrt(2)]`
/// and evaluates `2 * atanh((m - 1) / (m + 1))`.
#[inline]
pub fn lnf(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if !x.is_finite() {
        return f32::INFINITY;
    }
    let mut bits = x.to_bits();
    let mut e_adj = 0i32;
    if bits < 0x0080_0000 {
        // Normalize subnormal by multiplying by 2^23.
        bits = (x * f32::from_bits(0x4b00_0000)).to_bits();
        e_adj = -23;
    }
    let mut e = ((bits >> 23) & 0xff) as i32 - 127 + e_adj;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if m > core::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let poly = 1.0 + u2 * (0.333_333_34 + u2 * (0.2 + u2 * (0.142_857_15 + u2 * 0.111_111_11)));
    (e as f32) * core::f32::consts::LN_2 + 2.0 * u * poly
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))` matching `NemoChonk` GDP decay.
#[inline]
pub fn softplus_one(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        expf(x)
    } else {
        lnf(1.0 + expf(x))
    }
}

/// Exact `NemoChonk` Gated-DeltaProduct bounded log-decay:
/// `clamp(exp(max(a_neg_exp * softplus(alpha + dt_bias), decay_min)), 0.0, 1.0)`.
#[inline]
pub fn compute_gdp_decay(a_neg_exp: f32, alpha: f32, dt_bias: f32, has_decay_min: bool, decay_min: f32) -> f32 {
    let mut log_d = a_neg_exp * softplus_one(alpha + dt_bias);
    if has_decay_min && log_d < decay_min {
        log_d = decay_min;
    }
    clamp_one(expf(log_d), 0.0, 1.0)
}

/// Order-preserving map from `f32` to `u32` (canonicalizing `-0.0` to `+0.0` and mapping `NaN`
/// to `0` below `-inf`), enabling exact 32-step integer binary search over GPU score buffers.
#[inline]
pub fn f32_to_ord_u32(v: f32) -> u32 {
    if v.is_nan() {
        return 0;
    }
    let v = if v == 0.0 { 0.0 } else { v };
    let b = v.to_bits();
    if (b & 0x8000_0000) != 0 {
        !b
    } else {
        b ^ 0x8000_0000
    }
}

/// Inverse of [`f32_to_ord_u32`] for non-NaN ordered `u32` keys.
#[inline]
pub fn ord_u32_to_f32(u: u32) -> f32 {
    let b = if (u & 0x8000_0000) != 0 { u ^ 0x8000_0000 } else { !u };
    f32::from_bits(b)
}

#[cfg(test)]
mod selftest {
    use super::*;

    #[test]
    fn exp_tanh_sqrt_ln_accurate() {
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
        for &x in &[1e-37f32, 1e-12, 0.01, 0.5, 0.75, 1.0, 1.5, 2.0, core::f32::consts::E, 10.0, 1e12, 1e37] {
            let got = lnf(x);
            let want = (x as f64).ln() as f32;
            assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "ln({x}) = {got} vs {want}");
        }
        let ordered = [f32::NAN, f32::NEG_INFINITY, -1e30, -1.0, -1e-30, -0.0, 0.0, 1e-30, 1.0, 1e30, f32::INFINITY];
        for w in ordered.windows(2) {
            let u0 = f32_to_ord_u32(w[0]);
            let u1 = f32_to_ord_u32(w[1]);
            if w[0] == 0.0 && w[1] == 0.0 {
                assert_eq!(u0, u1);
            } else {
                assert!(u0 < u1, "ord({:?})={u0} not < ord({:?})={u1}", w[0], w[1]);
            }
        }
    }
}
