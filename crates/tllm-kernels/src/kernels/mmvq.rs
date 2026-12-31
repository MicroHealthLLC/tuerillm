//! Native `dp4a` decode GEMV (`mmvq`) for the GGUF types that used to run through the generic
//! one-thread-per-element `gemv_gguf` or had no kernel at all: `Q4_1`, `Q5_1`, `IQ4_NL`, `IQ4_XS`,
//! `Q2_K`, `Q3_K`, `TQ1_0`, `TQ2_0`, `NVFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`,
//! `IQ1_S`, `IQ1_M`, `Q1_0`, `Q2_0` (entry points `mmvq_<type>_m{1,2,4,8}` and the MoE
//! `mmvq_ids_<type>`) plus the f32-activation `gemv_fp8_e4m3_f32`.
//!
//! Port of llama.cpp `ggml/src/ggml-cuda/{mmvq.cu,vecdotq.cuh}`: a CTA is `(32, 4)` threads and owns
//! ONE output row; thread `t` handles `VDR` consecutive 32-bit words of quant block
//! `t / (QI / VDR)` and then strides by `VDR * 128 / QI` blocks, so every lane issues independent
//! loads and the 4 warps split K. Each weight block is converted to int8 in registers (nibble /
//! crumb / grid lookup + sign flip) and multiplied against the `ActQ8` activation block
//! (`{f32 d, i32 sum_q, i8 qs[32]}`, 40 B) with `dp4a`; the f32 epilogue applies the block scales.
//! One weight pass serves `M` activation columns (`M` in 1, 2, 4, 8), exactly like `mmvq`'s
//! `ncols_dst`, so batched decode and speculative verify cost ~1 weight read.
//!
//! Launch: `block = (32, 4, 1)`, `grid = (n_out, 1, 1)` (MoE `ids` kernels: `(n_out, n_pairs, 1)`).
//! `act` is `[m][n_in / 32]` `ActQ8` blocks, `y` is `[m][n_out]`. Preconditions (host): `n_in % QK == 0`.

#![allow(unconditional_panic)]
#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

use crate::iq_grids;

pub(super) static IQ2XXS_GRID: [u32; 512] = iq_grids::IQ2XXS_GRID;
pub(super) static IQ2XS_GRID: [u32; 1024] = iq_grids::IQ2XS_GRID;
pub(super) static IQ2S_GRID: [u32; 2048] = iq_grids::IQ2S_GRID;
pub(super) static IQ3XXS_GRID: [u32; 256] = iq_grids::IQ3XXS_GRID;
pub(super) static IQ3S_GRID: [u32; 512] = iq_grids::IQ3S_GRID;
/// llama.cpp `iq1s_grid_gpu`: byte `k` holds `(v[k] + 1) | (v[k + 4] + 1) << 4` of the 8 ternary values.
pub(super) static IQ1S_GRID_GPU: [u32; 2048] = build_iq1s_gpu();

const fn build_iq1s_gpu() -> [u32; 2048] {
    let mut out = [0u32; 2048];
    let mut idx = 0usize;
    while idx < 2048 {
        let mut g = 0u32;
        let mut j = 0usize;
        while j < 8 {
            let bit_pos = idx * 8 + j;
            let gw = iq_grids::IQ1_GRID[bit_pos >> 4];
            let c = (gw >> ((bit_pos & 15) * 2)) & 3;
            let v = ((((c << 30) as i32) >> 30) + 1) as u32;
            g |= v << (8 * (j & 3) + 4 * (j >> 2));
            j += 1;
        }
        out[idx] = g;
        idx += 1;
    }
    out
}

const fn pack4(a: [i8; 4]) -> u32 {
    (a[0] as u8 as u32) | ((a[1] as u8 as u32) << 8) | ((a[2] as u8 as u32) << 16) | ((a[3] as u8 as u32) << 24)
}
pub(super) const KV_IQ4NL: [u32; 4] =
    [pack4([-127, -104, -83, -65]), pack4([-49, -35, -22, -10]), pack4([1, 13, 25, 38]), pack4([53, 69, 89, 113])];
const KV_FP4: [u32; 4] = [pack4([0, 1, 2, 3]), pack4([4, 6, 8, 12]), pack4([0, -1, -2, -3]), pack4([-4, -6, -8, -12])];

// ---------------------------------------------------------------------------------------------
// Primitive loads / ALU helpers.
// ---------------------------------------------------------------------------------------------

#[inline(always)]
pub(super) unsafe fn ld4(p: *const u8) -> u32 {
    let o: u32;
    core::arch::asm!("ld.global.nc.b32 {o}, [{p}];", o = out(reg32) o, p = in(reg64) p, options(pure, readonly, nostack));
    o
}

/// 4 bytes at a 2-byte-aligned address (`get_int_b2`).
#[inline(always)]
pub(super) unsafe fn ld2(p: *const u8) -> u32 {
    let o: u32;
    core::arch::asm!(
        "{{ .reg .b32 %lo, %hi; ld.global.nc.u16 %lo, [{p}]; ld.global.nc.u16 %hi, [{p}+2]; bfi.b32 {o}, %hi, %lo, 16, 16; }}",
        o = out(reg32) o, p = in(reg64) p, options(pure, readonly, nostack),
    );
    o
}

#[inline(always)]
pub(super) unsafe fn ldu16(p: *const u8) -> u32 {
    let o: u32;
    core::arch::asm!("{{ .reg .b16 %h; ld.global.nc.u16 %h, [{p}]; cvt.u32.u16 {o}, %h; }}", o = out(reg32) o, p = in(reg64) p, options(pure, readonly, nostack));
    o
}

#[inline(always)]
pub(super) unsafe fn ldu8(p: *const u8) -> u32 {
    let o: u32;
    core::arch::asm!("{{ .reg .b16 %h; ld.global.nc.u8 %h, [{p}]; cvt.u32.u8 {o}, %h; }}", o = out(reg32) o, p = in(reg64) p, options(pure, readonly, nostack));
    o
}

#[inline(always)]
pub(super) unsafe fn ldf16(p: *const u8) -> f32 {
    let o: u32;
    core::arch::asm!(
        "{{ .reg .b16 %h; .reg .f32 %f; ld.global.nc.b16 %h, [{p}]; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
        o = out(reg32) o, p = in(reg64) p, options(pure, readonly, nostack),
    );
    f32::from_bits(o)
}

#[inline(always)]
pub(super) fn f16bits(h: u32) -> f32 {
    let o: u32;
    unsafe {
        core::arch::asm!("{{ .reg .b16 %h; .reg .f32 %f; cvt.u16.u32 %h, {i}; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}", i = in(reg32) h, o = out(reg32) o);
    }
    f32::from_bits(o)
}

#[inline(always)]
pub(super) fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let o: i32;
    unsafe {
        core::arch::asm!("dp4a.s32.s32 {d}, {a}, {b}, {c};", d = out(reg32) o, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c, options(pure, nomem, nostack));
    }
    o
}

#[inline(always)]
fn prmt(a: u32, b: u32, s: u32) -> u32 {
    let o: u32;
    unsafe {
        core::arch::asm!("prmt.b32 {o}, {a}, {b}, {s};", o = out(reg32) o, a = in(reg32) a, b = in(reg32) b, s = in(reg32) s, options(pure, nomem, nostack));
    }
    o
}

#[inline(always)]
pub(super) unsafe fn tbl(t: &'static [u32], i: u32) -> u32 {
    *t.as_ptr().add(i as usize)
}

/// Activation block accessors (`ActQ8`: f32 d, i32 sum_q, 32 x i8 at +8).
#[inline(always)]
pub(super) unsafe fn aq(a: *const u8, i: u32) -> u32 {
    ld4(a.add(8 + 4 * i as usize))
}
#[inline(always)]
pub(super) unsafe fn ad(a: *const u8) -> f32 {
    f32::from_bits(ld4(a))
}
#[inline(always)]
pub(super) unsafe fn asum(a: *const u8) -> i32 {
    ld4(a.add(4)) as i32
}

/// 16-entry int8 table lookup of every nibble of `q4`: `.0` = low nibbles of the 4 bytes, `.1` = high.
#[inline(always)]
pub(super) fn lut16(q4: u32, t: &[u32; 4]) -> (u32, u32) {
    let half = |q: u32| {
        let s = q & 0xffff;
        let a = prmt(t[0], t[1], s & 0x7777);
        let b = prmt(t[2], t[3], s & 0x7777);
        prmt(a, b, 0x3210 | ((s & 0x8888) >> 1))
    };
    let r0 = half(q4);
    let r1 = half(q4 >> 16);
    (prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531))
}

/// `unpack_ksigns`: 7-bit sign field + parity bit, broadcast over the 4 bytes.
#[inline(always)]
pub(super) fn ksigns(v: u32) -> u32 {
    let v = v & 0x7f;
    let p = v.count_ones() & 1;
    (v | (p << 7)).wrapping_mul(0x0101_0101)
}

/// 7-bit sign field + parity bit in the low byte (no broadcast).
#[inline(always)]
pub(super) fn ksigns_byte(v: u32) -> u32 {
    let v = v & 0x7f;
    v | ((v.count_ones() & 1) << 7)
}

/// Conditional per-byte negate of a grid word whose bytes are in `1..=127` using 4 sign bits.
#[inline(always)]
pub(super) fn iq_neg_nib(g: u32, nib: u32) -> u32 {
    let m01 = (nib & 0xf).wrapping_mul(0x0020_4081) & 0x0101_0101;
    (g ^ m01.wrapping_mul(0xff)).wrapping_add(m01)
}

/// Apply 8-bit sign mask `sb` directly to a pair of grid words (no `vcmpne4`).
#[inline(always)]
pub(super) fn iq_sign_pair(g_lo: u32, g_hi: u32, sb: u32) -> (u32, u32) {
    (iq_neg_nib(g_lo, sb), iq_neg_nib(g_hi, sb >> 4))
}

core::arch::global_asm!(".extern .shared .align 16 .b8 mmvq_iq_dyn[];");

#[inline(always)]
unsafe fn sld(tb: u32, idx: u32) -> u32 {
    let o: u32;
    core::arch::asm!("ld.shared.b32 {o}, [{p}];", o = out(reg32) o, p = in(reg32) tb + 4 * idx, options(readonly, nostack));
    o
}

#[inline(always)]
unsafe fn sld_v2(tb: u32, idx: u32) -> (u32, u32) {
    let (a, b): (u32, u32);
    core::arch::asm!(
        "ld.shared.v2.b32 {{{a},{b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, p = in(reg32) tb + 8 * idx,
        options(readonly, nostack),
    );
    (a, b)
}

#[inline(always)]
unsafe fn sts_u32(a: u32, v: u32) {
    core::arch::asm!("st.shared.b32 [{a}], {v};", a = in(reg32) a, v = in(reg32) v, options(nostack));
}

/// Per-byte `!= 0` as `0xff` / `0x00` (`__vcmpne4(x, 0)`).
#[inline(always)]
fn vcmpne4(x: u32) -> u32 {
    let t = (((x & 0x7f7f_7f7f).wrapping_add(0x7f7f_7f7f)) | x) & 0x8080_8080;
    (t >> 7).wrapping_mul(0xff)
}

/// Per-byte conditional negate of a grid word whose bytes are all in `1..=127`.
#[inline(always)]
fn negsel(g: u32, mask_ff: u32) -> u32 {
    (g ^ mask_ff).wrapping_add(mask_ff & 0x0101_0101)
}

// ---------------------------------------------------------------------------------------------
// Per-type vec_dot.
// ---------------------------------------------------------------------------------------------

pub trait Q {
    const QK: u32;
    const QI: u32;
    const VDR: u32;
    const BYTES: usize;
    /// `w`: weight block, `a`: first `ActQ8` block covering it, `iqs`: first 32-bit word of this thread.
    unsafe fn dot(w: *const u8, a: *const u8, iqs: u32) -> f32;
}

macro_rules! qtype {
    ($name:ident, $qk:expr, $qi:expr, $vdr:expr, $bytes:expr, |$w:ident, $a:ident, $iqs:ident| $body:block) => {
        pub struct $name;
        impl Q for $name {
            const QK: u32 = $qk;
            const QI: u32 = $qi;
            const VDR: u32 = $vdr;
            const BYTES: usize = $bytes;
            #[inline(always)]
            unsafe fn dot($w: *const u8, $a: *const u8, $iqs: u32) -> f32 $body
        }
    };
}

qtype!(TQ41, 32, 4, 2, 20, |w, a, iqs| {
    let mut s = 0i32;
    let mut i = 0;
    while i < 2 {
        let v = ld4(w.add(4 + 4 * (iqs + i) as usize));
        s = dp4a(v & 0x0f0f_0f0f, aq(a, iqs + i), s);
        s = dp4a((v >> 4) & 0x0f0f_0f0f, aq(a, iqs + i + 4), s);
        i += 1;
    }
    let dx = ad(a);
    (s as f32) * ldf16(w) * dx + ldf16(w.add(2)) * dx * (asum(a) as f32) * 0.5
});

#[inline(always)]
unsafe fn q5_hi(vl: u32, vh: u32) -> (u32, u32) {
    let mut v0 = vl & 0x0f0f_0f0f;
    v0 |= (vh << 4) & 0x0000_0010;
    v0 |= (vh << 11) & 0x0000_1000;
    v0 |= (vh << 18) & 0x0010_0000;
    v0 |= (vh << 25) & 0x1000_0000;
    let mut v1 = (vl >> 4) & 0x0f0f_0f0f;
    v1 |= (vh >> 12) & 0x0000_0010;
    v1 |= (vh >> 5) & 0x0000_1000;
    v1 |= (vh << 2) & 0x0010_0000;
    v1 |= (vh << 9) & 0x1000_0000;
    (v0, v1)
}

qtype!(TQ51, 32, 4, 2, 24, |w, a, iqs| {
    let qh = ld4(w.add(4));
    let mut s = 0i32;
    let mut i = 0;
    while i < 2 {
        let vl = ld4(w.add(8 + 4 * (iqs + i) as usize));
        let (v0, v1) = q5_hi(vl, qh >> (4 * (iqs + i)));
        s = dp4a(v0, aq(a, iqs + i), s);
        s = dp4a(v1, aq(a, iqs + i + 4), s);
        i += 1;
    }
    let dx = ad(a);
    (s as f32) * ldf16(w) * dx + ldf16(w.add(2)) * dx * (asum(a) as f32) * 0.5
});

qtype!(TIQ4NL, 32, 4, 2, 18, |w, a, iqs| {
    let mut s = 0i32;
    let mut l = 0;
    while l < 2 {
        let (vx, vy) = lut16(ld2(w.add(2 + 4 * (iqs + l) as usize)), &KV_IQ4NL);
        s = dp4a(vx, aq(a, iqs + l), s);
        s = dp4a(vy, aq(a, iqs + l + 4), s);
        l += 1;
    }
    ldf16(w) * ad(a) * (s as f32)
});

qtype!(TIQ4XS, 256, 32, 4, 136, |w, a, iqs| {
    let ab = a.add(40 * (iqs >> 2) as usize);
    let mut s = 0i32;
    let mut j = 0;
    while j < 4 {
        let (vx, vy) = lut16(ld4(w.add(8 + 4 * (iqs + j) as usize)), &KV_IQ4NL);
        s = dp4a(vx, aq(ab, j), s);
        s = dp4a(vy, aq(ab, j + 4), s);
        j += 1;
    }
    let sl = ldu8(w.add(4 + (iqs >> 3) as usize));
    let sh = ldu16(w.add(2));
    let ls = ((sl >> (iqs & 4)) & 0xf) | (((sh >> (iqs >> 1)) & 3) << 4);
    ldf16(w) * ad(ab) * ((s * (ls as i32 - 32)) as f32)
});

qtype!(TQ2K, 256, 16, 2, 84, |w, a, iqs| {
    let boff = 4 * (iqs >> 3);
    let iqs8 = iqs & 7;
    let v0 = ld4(w.add(16 + 4 * iqs as usize));
    let v1 = ld4(w.add(16 + 4 * (iqs + 1) as usize));
    let sh = 8 * (iqs8 >> 2);
    let sc0 = ld4(w.add(4 * (2 * (iqs >> 3)) as usize)) >> sh;
    let sc1 = ld4(w.add(4 * (2 * (iqs >> 3) + 1) as usize)) >> sh;
    let mut sd = 0.0f32;
    let mut sm = 0.0f32;
    let mut i = 0u32;
    while i < 4 {
        let ab = a.add(40 * (boff + i) as usize);
        let u0 = aq(ab, iqs8);
        let u1 = aq(ab, iqs8 + 1);
        let sc = (if i < 2 { sc0 } else { sc1 }) >> (16 * (i & 1));
        let a0 = dp4a((v0 >> (2 * i)) & 0x0303_0303, u0, 0);
        let sd_i = dp4a((v1 >> (2 * i)) & 0x0303_0303, u1, a0);
        let sm_i = dp4a(0x0101_0101, u1, dp4a(0x0101_0101, u0, 0));
        let d8 = ad(ab);
        sd += d8 * ((sd_i * (sc & 0xf) as i32) as f32);
        sm += d8 * ((sm_i * ((sc >> 4) & 0xf) as i32) as f32);
        i += 1;
    }
    ldf16(w.add(80)) * sd - ldf16(w.add(82)) * sm
});

qtype!(TQ3K, 256, 16, 2, 110, |w, a, iqs| {
    let boff = 4 * (iqs >> 3);
    let iqs8 = iqs & 7;
    let d = ldf16(w.add(108));
    let vl0 = ld2(w.add(32 + 4 * iqs as usize));
    let vl1 = ld2(w.add(32 + 4 * (iqs + 1) as usize));
    let vh0 = ld2(w.add(4 * iqs8 as usize)) >> boff;
    let vh1 = ld2(w.add(4 * (iqs8 + 1) as usize)) >> boff;
    let sh = 8 * (iqs8 >> 2) + 4 * (iqs >> 3);
    let s0 = ld2(w.add(96)) >> sh;
    let s1 = ld2(w.add(100)) >> sh;
    let s2 = ld2(w.add(104)) >> sh;
    let mut sumf = 0.0f32;
    let mut i = 0u32;
    while i < 4 {
        let sw = if i < 2 { s0 } else { s1 };
        let sc_low = (sw >> (16 * (i & 1))) & 0xf;
        let sc_high = (s2 >> (16 * (i & 1) + 2 * (i >> 1))) & 3;
        let sc = (sc_low | (sc_high << 4)) as i32 - 32;
        let ab = a.add(40 * (boff + i) as usize);
        let u0 = aq(ab, iqs8);
        let u1 = aq(ab, iqs8 + 1);
        let q0 = ((vl0 >> (2 * i)) & 0x0303_0303) | (((vh0 >> i) << 2) & 0x0404_0404);
        let q1 = ((vl1 >> (2 * i)) & 0x0303_0303) | (((vh1 >> i) << 2) & 0x0404_0404);
        let mut s = dp4a(q0, u0, 0);
        s = dp4a(0xFCFC_FCFC, u0, s);
        s = dp4a(q1, u1, s);
        s = dp4a(0xFCFC_FCFC, u1, s);
        sumf += ad(ab) * ((s * sc) as f32);
        i += 1;
    }
    d * sumf
});

/// NVFP4: 64 weights / 36 B (4 UE4M3 sub-block scales + 32 nibble bytes).
qtype!(TNVFP4, 64, 8, 4, 36, |w, a, iqs| {
    let mut sum = 0.0f32;
    let mut i = 0u32;
    while i < 2 {
        let i0 = iqs + 2 * i;
        let is = i0 >> 1;
        let (v0x, v0y) = lut16(ld4(w.add(4 + 4 * i0 as usize)), &KV_FP4);
        let (v1x, v1y) = lut16(ld4(w.add(4 + 4 * (i0 + 1) as usize)), &KV_FP4);
        let ab = a.add(40 * (is >> 1) as usize);
        let i8 = (is & 1) << 2;
        let mut s = dp4a(v0x, aq(ab, i8), 0);
        s = dp4a(v0y, aq(ab, i8 + 2), s);
        s = dp4a(v1x, aq(ab, i8 + 1), s);
        s = dp4a(v1y, aq(ab, i8 + 3), s);
        sum += math::ue4m3_half(ldu8(w.add(is as usize)) as u8) * ad(ab) * (s as f32);
        i += 1;
    }
    sum
});

/// Apply the IQ sign bytes of `signs` (already `ksigns`-expanded: byte k holds sign bits) to grid word pair.
#[inline(always)]
pub(super) fn iq_sign_apply(g_lo: u32, g_hi: u32, signs: u32) -> (u32, u32) {
    iq_sign_pair(g_lo, g_hi, signs)
}

/// Shared-memory grid-table `dot` for persistent `m = 1` IQ kernels.
trait QS: Q {
    const TBL: usize;
    unsafe fn tbl_src() -> *const u32;
    unsafe fn dot_smem(w: *const u8, a: *const u8, iqs: u32, tb: u32) -> f32;
}

impl QS for TIQ2XXS {
    const TBL: usize = 512;
    unsafe fn tbl_src() -> *const u32 {
        IQ2XXS_GRID.as_ptr()
    }
    #[inline(always)]
    unsafe fn dot_smem(w: *const u8, a: *const u8, iqs: u32, tb: u32) -> f32 {
        let q2 = ld2(w.add(2 + 4 * iqs as usize));
        let aux32 = ld2(w.add(2 + 4 * (iqs + 1) as usize));
        let ab = a.add(40 * (iqs >> 1) as usize);
        let mut s = 0i32;
        let mut k0 = 0u32;
        while k0 < 8 {
            let gi = (q2 >> (4 * k0)) & 0xff;
            let (g0, g1) = sld_v2(tb, gi);
            let (gl, gh) = iq_sign_pair(g0, g1, ksigns_byte(aux32 >> (7 * k0 / 2)));
            s = dp4a(gl, aq(ab, k0), s);
            s = dp4a(gh, aq(ab, k0 + 1), s);
            k0 += 2;
        }
        let ls = ((aux32 >> 27) | 1) as i32;
        s = s * ls / 8;
        ldf16(w) * ad(ab) * (s as f32)
    }
}

impl QS for TIQ2XS {
    const TBL: usize = 1024;
    unsafe fn tbl_src() -> *const u32 {
        IQ2XS_GRID.as_ptr()
    }
    #[inline(always)]
    unsafe fn dot_smem(w: *const u8, a: *const u8, iqs: u32, tb: u32) -> f32 {
        let qa = ld2(w.add(2 + 4 * iqs as usize));
        let qb = ld2(w.add(2 + 4 * (iqs + 1) as usize));
        let sc = ldu8(w.add(66 + (iqs >> 1) as usize));
        let (ls0, ls1) = ((sc & 0xf) as i32, (sc >> 4) as i32);
        let ab = a.add(40 * (iqs >> 1) as usize);
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut l0 = 0u32;
        while l0 < 8 {
            let qq = if l0 < 4 { qa } else { qb };
            let g = (qq >> (16 * ((l0 >> 1) & 1))) & 0xffff;
            let (g0, g1) = sld_v2(tb, g & 0x1ff);
            let (gl, gh) = iq_sign_pair(g0, g1, ksigns_byte(g >> 9));
            let (u0, u1) = (aq(ab, l0), aq(ab, l0 + 1));
            if l0 < 4 {
                s0 = dp4a(gh, u1, dp4a(gl, u0, s0));
            } else {
                s1 = dp4a(gh, u1, dp4a(gl, u0, s1));
            }
            l0 += 2;
        }
        let s = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
        ldf16(w) * ad(ab) * (s as f32)
    }
}

impl QS for TIQ2S {
    const TBL: usize = 2048;
    unsafe fn tbl_src() -> *const u32 {
        IQ2S_GRID.as_ptr()
    }
    #[inline(always)]
    unsafe fn dot_smem(w: *const u8, a: *const u8, iqs: u32, tb: u32) -> f32 {
        let qs = ld2(w.add(2 + 4 * (iqs >> 1) as usize));
        let qh = ldu8(w.add(66 + (iqs >> 1) as usize));
        let sp32 = ld2(w.add(2 + 4 * (8 + (iqs >> 1)) as usize));
        let sc = ldu8(w.add(74 + (iqs >> 1) as usize));
        let (ls0, ls1) = ((sc & 0xf) as i32, (sc >> 4) as i32);
        let ab = a.add(40 * (iqs >> 1) as usize);
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut l0 = 0u32;
        while l0 < 8 {
            let gi = ((qs >> (8 * (l0 >> 1))) & 0xff) | ((qh << (8 - l0)) & 0x300);
            let sp = (sp32 >> (8 * (l0 >> 1))) & 0xff;
            let (g0, g1) = sld_v2(tb, gi);
            let (gl, gh) = iq_sign_pair(g0, g1, sp);
            let (u0, u1) = (aq(ab, l0), aq(ab, l0 + 1));
            if l0 < 4 {
                s0 = dp4a(gh, u1, dp4a(gl, u0, s0));
            } else {
                s1 = dp4a(gh, u1, dp4a(gl, u0, s1));
            }
            l0 += 2;
        }
        let s = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
        ldf16(w) * ad(ab) * (s as f32)
    }
}

impl QS for TIQ3XXS {
    const TBL: usize = 256;
    unsafe fn tbl_src() -> *const u32 {
        IQ3XXS_GRID.as_ptr()
    }
    #[inline(always)]
    unsafe fn dot_smem(w: *const u8, a: *const u8, iqs: u32, tb: u32) -> f32 {
        let qa = ld2(w.add(2 + 4 * iqs as usize));
        let qb = ld2(w.add(2 + 4 * (iqs + 1) as usize));
        let aux32 = ld2(w.add(2 + 4 * (16 + (iqs >> 1)) as usize));
        let ab = a.add(40 * (iqs >> 1) as usize);
        let mut s = 0i32;
        let mut l0 = 0u32;
        while l0 < 8 {
            let q = if l0 < 4 { qa } else { qb };
            let i0 = (q >> (8 * (l0 & 3))) & 0xff;
            let i1 = (q >> (8 * ((l0 + 1) & 3))) & 0xff;
            let (gl, gh) = iq_sign_pair(sld(tb, i0), sld(tb, i1), ksigns_byte(aux32 >> (7 * l0 / 2)));
            s = dp4a(gl, aq(ab, l0), s);
            s = dp4a(gh, aq(ab, l0 + 1), s);
            l0 += 2;
        }
        let ls = (aux32 >> 28) as i32;
        s = (ls * s + s / 2) / 2;
        ldf16(w) * ad(ab) * (s as f32)
    }
}

impl QS for TIQ3S {
    const TBL: usize = 512;
    unsafe fn tbl_src() -> *const u32 {
        IQ3S_GRID.as_ptr()
    }
    #[inline(always)]
    unsafe fn dot_smem(w: *const u8, a: *const u8, iqs: u32, tb: u32) -> f32 {
        let qa = ld2(w.add(2 + 4 * iqs as usize));
        let qb = ld2(w.add(2 + 4 * (iqs + 1) as usize));
        let qh = ldu8(w.add(66 + (iqs >> 1) as usize));
        let sp32 = ld2(w.add(74 + 4 * (iqs >> 1) as usize));
        let ab = a.add(40 * (iqs >> 1) as usize);
        let mut s = 0i32;
        let mut l0 = 0u32;
        while l0 < 8 {
            let q = if l0 < 4 { qa } else { qb };
            let i0 = ((q >> (8 * (l0 & 3))) & 0xff) | ((qh << (8 - l0)) & 0x100);
            let i1 = ((q >> (8 * ((l0 + 1) & 3))) & 0xff) | ((qh << (7 - l0)) & 0x100);
            let sp = (sp32 >> (8 * (l0 >> 1))) & 0xff;
            let (gl, gh) = iq_sign_pair(sld(tb, i0), sld(tb, i1), sp);
            s = dp4a(gl, aq(ab, l0), s);
            s = dp4a(gh, aq(ab, l0 + 1), s);
            l0 += 2;
        }
        let sc = ldu8(w.add(106 + (iqs >> 2) as usize));
        s *= 1 + 2 * ((sc >> ((iqs << 1) & 4)) & 0xf) as i32;
        ldf16(w) * ad(ab) * (s as f32)
    }
}

impl QS for TIQ1S {
    const TBL: usize = 2048;
    unsafe fn tbl_src() -> *const u32 {
        IQ1S_GRID_GPU.as_ptr()
    }
    #[inline(always)]
    unsafe fn dot_smem(w: *const u8, a: *const u8, iqs: u32, tb: u32) -> f32 {
        let qs = ld2(w.add(2 + 4 * iqs as usize));
        let qh = ldu16(w.add(34 + 2 * iqs as usize));
        let ab = a.add(40 * iqs as usize);
        let mut s = 0i32;
        let mut l0 = 0u32;
        while l0 < 8 {
            let gi = ((qs >> (8 * (l0 >> 1))) & 0xff) | (((qh >> (3 * (l0 >> 1))) & 7) << 8);
            let g = sld(tb, gi);
            s = dp4a(g & 0x0f0f_0f0f, aq(ab, l0), s);
            s = dp4a((g >> 4) & 0x0f0f_0f0f, aq(ab, l0 + 1), s);
            l0 += 2;
        }
        let d1q = ldf16(w) * (((qh >> 11) & 0x0e) + 1) as f32;
        let delta = -0.875 - if qh & 0x8000 != 0 { 0.25 } else { 0.0 };
        let dx = ad(ab);
        d1q * (dx * (s as f32) + dx * (asum(ab) as f32) * delta)
    }
}

impl QS for TIQ1M {
    const TBL: usize = 2048;
    unsafe fn tbl_src() -> *const u32 {
        IQ1S_GRID_GPU.as_ptr()
    }
    #[inline(always)]
    unsafe fn dot_smem(w: *const u8, a: *const u8, iqs: u32, tb: u32) -> f32 {
        let qs = ld4(w.add(4 * iqs as usize));
        let ab = a.add(40 * iqs as usize);
        let mut si = [0i32; 2];
        let mut sf = [0.0f32; 2];
        let mut l0 = 0u32;
        while l0 < 8 {
            let qhl = ldu8(w.add(32 + (2 * iqs + (l0 >> 2)) as usize)) >> (4 * ((l0 >> 1) & 1));
            let gi = ((qs >> (8 * (l0 >> 1))) & 0xff) | ((qhl & 7) << 8);
            let g = sld(tb, gi);
            let (u0, u1) = (aq(ab, l0), aq(ab, l0 + 1));
            let k = (l0 >> 2) as usize;
            si[k] = dp4a((g >> 4) & 0x0f0f_0f0f, u1, dp4a(g & 0x0f0f_0f0f, u0, si[k]));
            let delta = -0.875 - if qhl & 8 != 0 { 0.25 } else { 0.0 };
            let sy = dp4a(u1, 0x0101_0101, dp4a(u0, 0x0101_0101, 0));
            sf[k] += delta * (sy as f32);
            l0 += 2;
        }
        let sc0 = ldu16(w.add(48));
        let sc1 = ldu16(w.add(50));
        let sc2 = ldu16(w.add(52));
        let sc3 = ldu16(w.add(54));
        let scale = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        let d = f16bits(scale) * ad(ab);
        let scw = ldu16(w.add(48 + 2 * (iqs >> 1) as usize));
        let tmp = scw >> (6 * (iqs & 1));
        let c0 = (2 * (tmp & 7) + 1) as f32;
        let c1 = (2 * ((tmp >> 3) & 7) + 1) as f32;
        d * ((si[0] as f32 + sf[0]) * c0 + (si[1] as f32 + sf[1]) * c1)
    }
}

qtype!(TIQ2XXS, 256, 16, 2, 66, |w, a, iqs| {
    let q2 = ld2(w.add(2 + 4 * iqs as usize));
    let aux32 = ld2(w.add(2 + 4 * (iqs + 1) as usize));
    let ab = a.add(40 * (iqs >> 1) as usize);
    let mut s = 0i32;
    let mut k0 = 0u32;
    while k0 < 8 {
        let gi = (q2 >> (4 * k0)) & 0xff;
        let (gl, gh) =
            iq_sign_apply(tbl(&IQ2XXS_GRID, gi * 2), tbl(&IQ2XXS_GRID, gi * 2 + 1), ksigns(aux32 >> (7 * k0 / 2)));
        s = dp4a(gl, aq(ab, k0), s);
        s = dp4a(gh, aq(ab, k0 + 1), s);
        k0 += 2;
    }
    let ls = ((aux32 >> 27) | 1) as i32;
    s = s * ls / 8;
    ldf16(w) * ad(ab) * (s as f32)
});

qtype!(TIQ2XS, 256, 16, 2, 74, |w, a, iqs| {
    let qa = ld2(w.add(2 + 4 * iqs as usize));
    let qb = ld2(w.add(2 + 4 * (iqs + 1) as usize));
    let sc = ldu8(w.add(66 + (iqs >> 1) as usize));
    let (ls0, ls1) = ((sc & 0xf) as i32, (sc >> 4) as i32);
    let ab = a.add(40 * (iqs >> 1) as usize);
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut l0 = 0u32;
    while l0 < 8 {
        let qq = if l0 < 4 { qa } else { qb };
        let g = (qq >> (16 * ((l0 >> 1) & 1))) & 0xffff;
        let gi = g & 0x1ff;
        let (gl, gh) = iq_sign_apply(tbl(&IQ2XS_GRID, gi * 2), tbl(&IQ2XS_GRID, gi * 2 + 1), ksigns(g >> 9));
        let (u0, u1) = (aq(ab, l0), aq(ab, l0 + 1));
        if l0 < 4 {
            s0 = dp4a(gh, u1, dp4a(gl, u0, s0));
        } else {
            s1 = dp4a(gh, u1, dp4a(gl, u0, s1));
        }
        l0 += 2;
    }
    let s = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
    ldf16(w) * ad(ab) * (s as f32)
});

#[inline(always)]
pub(super) fn iq_sign_apply_s(g_lo: u32, g_hi: u32, sp: u32) -> (u32, u32) {
    iq_sign_pair(g_lo, g_hi, sp)
}

qtype!(TIQ2S, 256, 16, 2, 82, |w, a, iqs| {
    let qs = ld2(w.add(2 + 4 * (iqs >> 1) as usize));
    let qh = ldu8(w.add(66 + (iqs >> 1) as usize));
    let sp32 = ld2(w.add(2 + 4 * (8 + (iqs >> 1)) as usize));
    let sc = ldu8(w.add(74 + (iqs >> 1) as usize));
    let (ls0, ls1) = ((sc & 0xf) as i32, (sc >> 4) as i32);
    let ab = a.add(40 * (iqs >> 1) as usize);
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut l0 = 0u32;
    while l0 < 8 {
        let gi = ((qs >> (8 * (l0 >> 1))) & 0xff) | ((qh << (8 - l0)) & 0x300);
        let sp = (sp32 >> (8 * (l0 >> 1))) & 0xff;
        let (gl, gh) = iq_sign_apply_s(tbl(&IQ2S_GRID, gi * 2), tbl(&IQ2S_GRID, gi * 2 + 1), sp);
        let (u0, u1) = (aq(ab, l0), aq(ab, l0 + 1));
        if l0 < 4 {
            s0 = dp4a(gh, u1, dp4a(gl, u0, s0));
        } else {
            s1 = dp4a(gh, u1, dp4a(gl, u0, s1));
        }
        l0 += 2;
    }
    let s = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
    ldf16(w) * ad(ab) * (s as f32)
});

qtype!(TIQ3XXS, 256, 16, 2, 98, |w, a, iqs| {
    let qa = ld2(w.add(2 + 4 * iqs as usize));
    let qb = ld2(w.add(2 + 4 * (iqs + 1) as usize));
    let aux32 = ld2(w.add(2 + 4 * (16 + (iqs >> 1)) as usize));
    let ab = a.add(40 * (iqs >> 1) as usize);
    let mut s = 0i32;
    let mut l0 = 0u32;
    while l0 < 8 {
        let q = if l0 < 4 { qa } else { qb };
        let i0 = (q >> (8 * (l0 & 3))) & 0xff;
        let i1 = (q >> (8 * ((l0 + 1) & 3))) & 0xff;
        let (gl, gh) = iq_sign_apply(tbl(&IQ3XXS_GRID, i0), tbl(&IQ3XXS_GRID, i1), ksigns(aux32 >> (7 * l0 / 2)));
        s = dp4a(gl, aq(ab, l0), s);
        s = dp4a(gh, aq(ab, l0 + 1), s);
        l0 += 2;
    }
    let ls = (aux32 >> 28) as i32;
    s = (ls * s + s / 2) / 2;
    ldf16(w) * ad(ab) * (s as f32)
});

qtype!(TIQ3S, 256, 16, 2, 110, |w, a, iqs| {
    let qa = ld2(w.add(2 + 4 * iqs as usize));
    let qb = ld2(w.add(2 + 4 * (iqs + 1) as usize));
    let qh = ldu8(w.add(66 + (iqs >> 1) as usize));
    let sp32 = ld2(w.add(74 + 4 * (iqs >> 1) as usize));
    let ab = a.add(40 * (iqs >> 1) as usize);
    let mut s = 0i32;
    let mut l0 = 0u32;
    while l0 < 8 {
        let q = if l0 < 4 { qa } else { qb };
        let i0 = ((q >> (8 * (l0 & 3))) & 0xff) | ((qh << (8 - l0)) & 0x100);
        let i1 = ((q >> (8 * ((l0 + 1) & 3))) & 0xff) | ((qh << (7 - l0)) & 0x100);
        let sp = (sp32 >> (8 * (l0 >> 1))) & 0xff;
        let (gl, gh) = iq_sign_apply_s(tbl(&IQ3S_GRID, i0), tbl(&IQ3S_GRID, i1), sp);
        s = dp4a(gl, aq(ab, l0), s);
        s = dp4a(gh, aq(ab, l0 + 1), s);
        l0 += 2;
    }
    let sc = ldu8(w.add(106 + (iqs >> 2) as usize));
    s *= 1 + 2 * ((sc >> ((iqs << 1) & 4)) & 0xf) as i32;
    ldf16(w) * ad(ab) * (s as f32)
});

qtype!(TIQ1S, 256, 8, 1, 50, |w, a, iqs| {
    let qs = ld2(w.add(2 + 4 * iqs as usize));
    let qh = ldu16(w.add(34 + 2 * iqs as usize));
    let ab = a.add(40 * iqs as usize);
    let mut s = 0i32;
    let mut l0 = 0u32;
    while l0 < 8 {
        let gi = ((qs >> (8 * (l0 >> 1))) & 0xff) | (((qh >> (3 * (l0 >> 1))) & 7) << 8);
        let g = tbl(&IQ1S_GRID_GPU, gi);
        s = dp4a(g & 0x0f0f_0f0f, aq(ab, l0), s);
        s = dp4a((g >> 4) & 0x0f0f_0f0f, aq(ab, l0 + 1), s);
        l0 += 2;
    }
    let d1q = ldf16(w) * (((qh >> 11) & 0x0e) + 1) as f32;
    let delta = -0.875 - if qh & 0x8000 != 0 { 0.25 } else { 0.0 };
    let dx = ad(ab);
    d1q * (dx * (s as f32) + dx * (asum(ab) as f32) * delta)
});

qtype!(TIQ1M, 256, 8, 1, 56, |w, a, iqs| {
    let qs = ld4(w.add(4 * iqs as usize));
    let ab = a.add(40 * iqs as usize);
    let mut si = [0i32; 2];
    let mut sf = [0.0f32; 2];
    let mut l0 = 0u32;
    while l0 < 8 {
        let qhl = ldu8(w.add(32 + (2 * iqs + (l0 >> 2)) as usize)) >> (4 * ((l0 >> 1) & 1));
        let gi = ((qs >> (8 * (l0 >> 1))) & 0xff) | ((qhl & 7) << 8);
        let g = tbl(&IQ1S_GRID_GPU, gi);
        let (u0, u1) = (aq(ab, l0), aq(ab, l0 + 1));
        let k = (l0 >> 2) as usize;
        si[k] = dp4a((g >> 4) & 0x0f0f_0f0f, u1, dp4a(g & 0x0f0f_0f0f, u0, si[k]));
        let delta = -0.875 - if qhl & 8 != 0 { 0.25 } else { 0.0 };
        let sy = dp4a(u1, 0x0101_0101, dp4a(u0, 0x0101_0101, 0));
        sf[k] += delta * (sy as f32);
        l0 += 2;
    }
    let sc0 = ldu16(w.add(48));
    let sc1 = ldu16(w.add(50));
    let sc2 = ldu16(w.add(52));
    let sc3 = ldu16(w.add(54));
    let scale = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
    let d = f16bits(scale) * ad(ab);
    let scw = ldu16(w.add(48 + 2 * (iqs >> 1) as usize));
    let tmp = scw >> (6 * (iqs & 1));
    let c0 = (2 * (tmp & 7) + 1) as f32;
    let c1 = (2 * ((tmp >> 3) & 7) + 1) as f32;
    d * ((si[0] as f32 + sf[0]) * c0 + (si[1] as f32 + sf[1]) * c1)
});

/// Spread the 4 bits of a nibble into the low bit of 4 bytes.
#[inline(always)]
fn spread_bits(nib: u32) -> u32 {
    (nib & 0xf).wrapping_mul(0x0020_4081) & 0x0101_0101
}

qtype!(TQ10, 128, 4, 1, 18, |w, a, iqs| {
    let ab = a.add(40 * iqs as usize);
    let w32 = ld2(w.add(2 + 4 * iqs as usize));
    let mut s = 0i32;
    let mut t = 0u32;
    while t < 8 {
        s = dp4a(spread_bits(w32 >> (4 * t)), aq(ab, t), s);
        t += 1;
    }
    ldf16(w) * ad(ab) * ((2 * s - asum(ab)) as f32)
});

/// 4x4 byte transpose of `u0..u3`: `T_k` = byte `k` of each of the four words.
#[inline(always)]
fn transpose4(u0: u32, u1: u32, u2: u32, u3: u32) -> [u32; 4] {
    let t0 = prmt(u0, u1, 0x5140);
    let t1 = prmt(u0, u1, 0x7362);
    let t2 = prmt(u2, u3, 0x5140);
    let t3 = prmt(u2, u3, 0x7362);
    [prmt(t0, t2, 0x5410), prmt(t0, t2, 0x7632), prmt(t1, t3, 0x5410), prmt(t1, t3, 0x7632)]
}

qtype!(TQ20, 64, 2, 1, 18, |w, a, iqs| {
    let ab = a.add(40 * iqs as usize);
    let mut s = 0i32;
    let mut g = 0u32;
    while g < 2 {
        // 4 weight bytes = 16 elements = act words 4g..4g+3; crumb k of byte b = element 4b + k.
        let wq = ld2(w.add(2 + 8 * iqs as usize + 4 * g as usize));
        let t = transpose4(aq(ab, 4 * g), aq(ab, 4 * g + 1), aq(ab, 4 * g + 2), aq(ab, 4 * g + 3));
        s = dp4a(wq & 0x0303_0303, t[0], s);
        s = dp4a((wq >> 2) & 0x0303_0303, t[1], s);
        s = dp4a((wq >> 4) & 0x0303_0303, t[2], s);
        s = dp4a((wq >> 6) & 0x0303_0303, t[3], s);
        g += 1;
    }
    ldf16(w) * ad(ab) * ((s - asum(ab)) as f32)
});

/// TQ2_0: thread `iqs` (0..16) owns qs word `iqs` (chunk `iqs >> 3`), 4 digit planes -> act blocks `4c + m`.
qtype!(TTQ20, 256, 16, 1, 66, |w, a, iqs| {
    let wq = ld2(w.add(4 * iqs as usize));
    let c = iqs >> 3;
    let i = iqs & 7;
    let mut sum = 0.0f32;
    let mut m = 0u32;
    while m < 4 {
        let ab = a.add(40 * (4 * c + m) as usize);
        let u = aq(ab, i);
        let s = dp4a((wq >> (2 * m)) & 0x0303_0303, u, 0) - dp4a(0x0101_0101, u, 0);
        sum += ad(ab) * (s as f32);
        m += 1;
    }
    ldf16(w.add(64)) * sum
});

/// `digit_m(w) = ((byte * 3^m) mod 256) * 3 >> 8` for the 4 bytes of `w` (value 0..2 per byte).
#[inline(always)]
fn tq1_digits(w: u32, m: u32) -> u32 {
    let mut lo = w & 0x00ff_00ff;
    let mut hi = (w >> 8) & 0x00ff_00ff;
    let mut k = 0;
    while k < m {
        lo = lo.wrapping_mul(3) & 0x00ff_00ff;
        hi = hi.wrapping_mul(3) & 0x00ff_00ff;
        k += 1;
    }
    let dl = (lo.wrapping_mul(3) >> 8) & 0x00ff_00ff;
    let dh = (hi.wrapping_mul(3) >> 8) & 0x00ff_00ff;
    dl | (dh << 8)
}

#[inline(always)]
unsafe fn tq1_acc(sum: &mut f32, w: u32, m: u32, ab: *const u8, i: u32) {
    let u = aq(ab, i);
    let s = dp4a(tq1_digits(w, m), u, 0) - dp4a(0x0101_0101, u, 0);
    *sum += ad(ab) * (s as f32);
}

qtype!(TTQ10, 256, 8, 1, 54, |w, a, iqs| {
    let mut sum = 0.0f32;
    // part A: qs[0..32], digit planes m = 0..5 -> act block m, word iqs.
    let wa = ld2(w.add(4 * iqs as usize));
    let mut m = 0u32;
    while m < 5 {
        tq1_acc(&mut sum, wa, m, a.add(40 * m as usize), iqs);
        m += 1;
    }
    // part B: qs[32..48], digit planes m = 0..5 -> elements 160 + 16 m + 4 wi.
    let wi = iqs & 3;
    let wb = ld2(w.add(32 + 4 * wi as usize));
    let (m_lo, m_hi) = if iqs < 4 { (0u32, 3u32) } else { (3u32, 5u32) };
    let mut m = m_lo;
    while m < m_hi {
        let blk = 5 + (m >> 1);
        tq1_acc(&mut sum, wb, m, a.add(40 * blk as usize), (m & 1) * 4 + wi);
        m += 1;
    }
    // part C: qh[0..4] at +48, digit plane m = 0..4 -> elements 240 + 4 m (act block 7, word 4 + m).
    if iqs >= 4 {
        let wc = ld2(w.add(48));
        let m = iqs - 4;
        tq1_acc(&mut sum, wc, m, a.add(40 * 7), 4 + m);
    }
    ldf16(w.add(52)) * sum
});

// ---------------------------------------------------------------------------------------------
// Legacy types (previously one-off kernels): ported so the MoE `ids` path covers every K-quant and
// so the same warp/CTA structure serves them at `m = 1..8`.
// ---------------------------------------------------------------------------------------------

qtype!(TQ40, 32, 4, 2, 18, |w, a, iqs| {
    let mut s = 0i32;
    let mut i = 0;
    while i < 2 {
        let v = ld2(w.add(2 + 4 * (iqs + i) as usize));
        s = dp4a(v & 0x0f0f_0f0f, aq(a, iqs + i), s);
        s = dp4a((v >> 4) & 0x0f0f_0f0f, aq(a, iqs + i + 4), s);
        i += 1;
    }
    let dx = ad(a);
    ldf16(w) * (dx * (s as f32) - 4.0 * dx * (asum(a) as f32))
});

qtype!(TQ50, 32, 4, 2, 22, |w, a, iqs| {
    let qh = ld2(w.add(2));
    let mut s = 0i32;
    let mut i = 0;
    while i < 2 {
        let vl = ld2(w.add(6 + 4 * (iqs + i) as usize));
        let (v0, v1) = q5_hi(vl, qh >> (4 * (iqs + i)));
        s = dp4a(v0, aq(a, iqs + i), s);
        s = dp4a(v1, aq(a, iqs + i + 4), s);
        i += 1;
    }
    let dx = ad(a);
    ldf16(w) * (dx * (s as f32) - 8.0 * dx * (asum(a) as f32))
});

qtype!(TQ80, 32, 8, 2, 34, |w, a, iqs| {
    let mut s = 0i32;
    let mut i = 0;
    while i < 2 {
        s = dp4a(ld2(w.add(2 + 4 * (iqs + i) as usize)), aq(a, iqs + i), s);
        i += 1;
    }
    ldf16(w) * ad(a) * (s as f32)
});

/// Unpack the Q4_K / Q5_K 6-bit `(scale, min)` pairs for sub-blocks `2j, 2j + 1` (as llama.cpp does).
#[inline(always)]
unsafe fn k4_scales(sc: *const u8, j: u32) -> (u32, u32) {
    let jm = j & 1;
    let s0 = ldu16(sc.add(2 * jm as usize));
    let s2 = ldu16(sc.add(2 * (jm + 2) as usize));
    let s4 = ldu16(sc.add(2 * (jm + 4) as usize));
    let hi = if j >= 2 { 0xffff_ffffu32 } else { 0 };
    let a0 = ((s0 & 0x3f3f) & !hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi);
    let a1 = ((s2 & 0x3f3f) & !hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
    (a0 & 0xffff, a1 & 0xffff)
}

qtype!(TQ4K, 256, 32, 2, 144, |w, a, iqs| {
    let boff = 2 * (iqs >> 3);
    let k = (iqs >> 1) & 3;
    let q4 = w.add(16 + 16 * boff as usize + 4 * k as usize);
    let (v0, v1) = (ld4(q4), ld4(q4.add(16)));
    let (sc, mm) = k4_scales(w.add(4), boff >> 1);
    let mut sd = 0.0f32;
    let mut sm = 0.0f32;
    let mut i = 0u32;
    while i < 2 {
        let ab = a.add(40 * (boff + i) as usize);
        let (u0, u1) = (aq(ab, k), aq(ab, k + 4));
        let v0i = (v0 >> (4 * i)) & 0x0f0f_0f0f;
        let v1i = (v1 >> (4 * i)) & 0x0f0f_0f0f;
        let dot1 = dp4a(v1i, u1, dp4a(v0i, u0, 0));
        let dot2 = dp4a(0x0101_0101, u1, dp4a(0x0101_0101, u0, 0));
        let d8 = ad(ab);
        sd += d8 * ((dot1 * ((sc >> (8 * i)) & 0xff) as i32) as f32);
        sm += d8 * ((dot2 * ((mm >> (8 * i)) & 0xff) as i32) as f32);
        i += 1;
    }
    ldf16(w) * sd - ldf16(w.add(2)) * sm
});

qtype!(TQ5K, 256, 32, 2, 176, |w, a, iqs| {
    let boff = 2 * (iqs >> 3);
    let k = (iqs >> 1) & 3;
    let ql = w.add(48 + 16 * boff as usize + 4 * k as usize);
    let qh = w.add(16 + 4 * k as usize);
    let (vl0, vl1) = (ld4(ql), ld4(ql.add(16)));
    let (vh0, vh1) = (ld4(qh) >> boff, ld4(qh.add(16)) >> boff);
    let (sc, mm) = k4_scales(w.add(4), boff >> 1);
    let mut sd = 0.0f32;
    let mut sm = 0.0f32;
    let mut i = 0u32;
    while i < 2 {
        let ab = a.add(40 * (boff + i) as usize);
        let (u0, u1) = (aq(ab, k), aq(ab, k + 4));
        let v0i = ((vl0 >> (4 * i)) & 0x0f0f_0f0f) | (((vh0 >> i) << 4) & 0x1010_1010);
        let v1i = ((vl1 >> (4 * i)) & 0x0f0f_0f0f) | (((vh1 >> i) << 4) & 0x1010_1010);
        let dot1 = dp4a(v0i, u0, dp4a(v1i, u1, 0));
        let dot2 = dp4a(0x0101_0101, u0, dp4a(0x0101_0101, u1, 0));
        let d8 = ad(ab);
        sd += d8 * ((dot1 * ((sc >> (8 * i)) & 0xff) as i32) as f32);
        sm += d8 * ((dot2 * ((mm >> (8 * i)) & 0xff) as i32) as f32);
        i += 1;
    }
    ldf16(w) * sd - ldf16(w.add(2)) * sm
});

qtype!(TQ6K, 256, 32, 2, 210, |w, a, iqs| {
    let boff = 4 * (iqs >> 4) + ((iqs & 15) >> 3);
    let soff = 8 * (iqs >> 4) + ((iqs & 15) >> 2);
    let vsh = 2 * ((iqs & 15) >> 3);
    let vl0 = ld2(w.add(4 * iqs as usize));
    let vl1 = ld2(w.add(4 * (iqs + 1) as usize));
    let hq = 8 * (iqs >> 4) + (iqs & 7);
    let vh0 = ld2(w.add(128 + 4 * hq as usize)) >> vsh;
    let vh1 = ld2(w.add(128 + 4 * (hq + 1) as usize)) >> vsh;
    let mut sumf = 0.0f32;
    let mut i = 0u32;
    while i < 2 {
        let sc = ldu8(w.add(192 + soff as usize + 4 * i as usize)) as u8 as i8 as i32;
        let ab = a.add(40 * (boff + 2 * i) as usize);
        let iq8 = iqs & 7;
        let q0 = ((vl0 >> (4 * i)) & 0x0f0f_0f0f) | (((vh0 >> (4 * i)) << 4) & 0x3030_3030);
        let q1 = ((vl1 >> (4 * i)) & 0x0f0f_0f0f) | (((vh1 >> (4 * i)) << 4) & 0x3030_3030);
        let (u0, u1) = (aq(ab, iq8), aq(ab, iq8 + 1));
        let mut s = dp4a(q0, u0, 0);
        s = dp4a(0xE0E0_E0E0, u0, s);
        s = dp4a(q1, u1, s);
        s = dp4a(0xE0E0_E0E0, u1, s);
        sumf += ad(ab) * ((s * sc) as f32);
        i += 1;
    }
    ldf16(w.add(208)) * sumf
});

// ---------------------------------------------------------------------------------------------
// Kernel bodies.
// ---------------------------------------------------------------------------------------------

#[inline(always)]
pub(super) unsafe fn warp_sum(v: f32) -> f32 {
    let mut acc = v;
    let mut off = 16u32;
    while off > 0 {
        let o: u32;
        core::arch::asm!("shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;", o = out(reg32) o, a = in(reg32) acc.to_bits(), d = in(reg32) off);
        acc += f32::from_bits(o);
        off >>= 1;
    }
    acc
}

/// One warp (all 32 lanes, converged) dots one weight row with one `ActQ8` row: lane `l` handles
/// word group `l % (QI / VDR)` of block `l / (QI / VDR)` and strides by `32 * VDR / QI` blocks.
/// Every lane returns the full row total. Used by the per-backend MoE expert kernels.
#[inline(always)]
unsafe fn warp_row<T: Q>(row: *const u8, act: *const u8, n_in: u32, lane: u32) -> f32 {
    let nb = n_in / T::QK;
    let tpb = T::QI / T::VDR;
    let per_iter = 32 * T::VDR / T::QI;
    let kqs = T::VDR * (lane % tpb);
    let mut kbx = lane / tpb;
    let mut acc = 0.0f32;
    while kbx < nb {
        acc += T::dot(row.add(kbx as usize * T::BYTES), act.add(kbx as usize * (T::QK as usize / 32) * 40), kqs);
        kbx += per_iter;
    }
    warp_sum(acc)
}

/// `true` when [`dot_row_warp`] has a native `dp4a` kernel for GGUF type id `ty` at width `n_in`.
#[inline(always)]
pub fn dot_row_native(ty: u32, n_in: u32) -> bool {
    match ty {
        2 | 3 | 6 | 7 | 8 | 20 => n_in % 32 == 0,
        42 | 44 => n_in % 64 == 0,
        41 => n_in % 128 == 0,
        10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 21 | 22 | 23 | 29 | 34 | 35 => n_in % 256 == 0,
        _ => false,
    }
}

/// Warp-wide dot of one native-format weight row with an `ActQ8` row (see [`dot_row_native`]).
/// Returns the total on every lane (0 for types without a native kernel).
#[inline(always)]
pub unsafe fn dot_row_warp(ty: u32, row: *const u8, act: *const u8, n_in: u32, lane: u32) -> f32 {
    match ty {
        3 => warp_row::<TQ41>(row, act, n_in, lane),
        7 => warp_row::<TQ51>(row, act, n_in, lane),
        20 => warp_row::<TIQ4NL>(row, act, n_in, lane),
        23 => warp_row::<TIQ4XS>(row, act, n_in, lane),
        10 => warp_row::<TQ2K>(row, act, n_in, lane),
        11 => warp_row::<TQ3K>(row, act, n_in, lane),
        34 => warp_row::<TTQ10>(row, act, n_in, lane),
        35 => warp_row::<TTQ20>(row, act, n_in, lane),
        44 => warp_row::<TNVFP4>(row, act, n_in, lane),
        16 => warp_row::<TIQ2XXS>(row, act, n_in, lane),
        17 => warp_row::<TIQ2XS>(row, act, n_in, lane),
        22 => warp_row::<TIQ2S>(row, act, n_in, lane),
        18 => warp_row::<TIQ3XXS>(row, act, n_in, lane),
        21 => warp_row::<TIQ3S>(row, act, n_in, lane),
        19 => warp_row::<TIQ1S>(row, act, n_in, lane),
        29 => warp_row::<TIQ1M>(row, act, n_in, lane),
        41 => warp_row::<TQ10>(row, act, n_in, lane),
        42 => warp_row::<TQ20>(row, act, n_in, lane),
        2 => warp_row::<TQ40>(row, act, n_in, lane),
        6 => warp_row::<TQ50>(row, act, n_in, lane),
        8 => warp_row::<TQ80>(row, act, n_in, lane),
        12 => warp_row::<TQ4K>(row, act, n_in, lane),
        13 => warp_row::<TQ5K>(row, act, n_in, lane),
        14 => warp_row::<TQ6K>(row, act, n_in, lane),
        _ => 0.0,
    }
}

#[inline(always)]
pub(super) unsafe fn smem() -> *mut f32 {
    let p: u64;
    core::arch::asm!(".shared .align 4 .b8 mmvq_smem[128];", "cvta.shared.u64 {0}, mmvq_smem;", out(reg64) p);
    p as *mut f32
}

/// One output row `row` of `M` columns. `wrow`: row start, `act`: column 0 activation base,
/// `y`: `[m][n_out]` output. All threads of the `(32, 4)` CTA must call this together.
#[inline(always)]
unsafe fn mmvq_row<T: Q, const M: usize>(
    y: *mut f32,
    wrow: *const u8,
    act: *const u8,
    n_in: u32,
    n_out: u32,
    m: u32,
    row: u32,
) {
    let ty = _thread_idx_y() as u32;
    let tx = _thread_idx_x() as u32;
    let tid = ty * 32 + tx;
    let nb = n_in / T::QK;
    let nb32 = (n_in / 32) as usize;
    let tpb = T::QI / T::VDR;
    let per_iter = T::VDR * 128 / T::QI;
    let kqs = T::VDR * (tid % tpb);
    let mut tmp = [0.0f32; M];
    let mut kbx = tid / tpb;
    while kbx < nb {
        let wb = wrow.add(kbx as usize * T::BYTES);
        let kby = kbx as usize * (T::QK as usize / 32);
        // Column 0 is unconditional (`m >= 1`) so its weight decode dominates, and is CSE'd by, the
        // identical decode of the guarded columns (one weight decode serves all `M` columns).
        tmp[0] += T::dot(wb, act.add(kby * 40), kqs);
        let mut j = 1usize;
        while j < M {
            if (j as u32) < m {
                tmp[j] += T::dot(wb, act.add((j * nb32 + kby) * 40), kqs);
            }
            j += 1;
        }
        kbx += per_iter;
    }
    let sm = smem();
    let mut j = 0usize;
    while j < M {
        let s = warp_sum(tmp[j]);
        if tx == 0 {
            *sm.add(ty as usize * M + j) = s;
        }
        j += 1;
    }
    _syncthreads();
    if ty == 0 && (tx as usize) < M && tx < m {
        let j = tx as usize;
        let t = *sm.add(j) + *sm.add(M + j) + *sm.add(2 * M + j) + *sm.add(3 * M + j);
        *y.add(j * n_out as usize + row as usize) = t;
    }
}

#[inline(always)]
unsafe fn mmvq<T: Q, const M: usize>(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
    let row = _block_idx_x() as u32;
    let rb = (n_in / T::QK) as usize * T::BYTES;
    mmvq_row::<T, M>(y, w.add(row as usize * rb), act, n_in, n_out, m, row);
}

/// Persistent-CTA `m = 1` IQ kernel: loads the grid table into dynamic shared memory (`mmvq_iq_dyn`)
/// once per CTA, then loops over rows `row = blockIdx.x; row < n_out; row += gridDim.x`.
/// Uses alternating 4-float reduction slots in `mmvq_smem` so each row needs only one `_syncthreads()`.
#[inline(always)]
unsafe fn mmvq_m1_smem<T: QS>(y: *mut f32, w: *const u8, act: *const u8, n_in: u32, n_out: u32) {
    let ty = _thread_idx_y() as u32;
    let tx = _thread_idx_x() as u32;
    let tid = ty * 32 + tx;
    let tb: u32;
    core::arch::asm!("mov.u32 {0}, mmvq_iq_dyn;", out(reg32) tb);
    let src = T::tbl_src();
    let mut i = tid;
    while i < T::TBL as u32 {
        sts_u32(tb + 4 * i, *src.add(i as usize));
        i += 128;
    }
    _syncthreads();

    let nb = n_in / T::QK;
    let rb = nb as usize * T::BYTES;
    let tpb = T::QI / T::VDR;
    let per_iter = T::VDR * 128 / T::QI;
    let kqs = T::VDR * (tid % tpb);
    let kbx0 = tid / tpb;
    let sm = smem();
    let mut row = _block_idx_x() as u32;
    let gstride = _grid_dim_x() as u32;
    let mut iter = 0usize;
    while row < n_out {
        let wrow = w.add(row as usize * rb);
        let mut acc = 0.0f32;
        let mut kbx = kbx0;
        while kbx < nb {
            let wb = wrow.add(kbx as usize * T::BYTES);
            let kby = kbx as usize * (T::QK as usize / 32);
            acc += T::dot_smem(wb, act.add(kby * 40), kqs, tb);
            kbx += per_iter;
        }
        let s = warp_sum(acc);
        let slot = (iter & 1) * 4;
        if tx == 0 {
            *sm.add(slot + ty as usize) = s;
        }
        _syncthreads();
        if ty == 0 && tx == 0 {
            *y.add(row as usize) = *sm.add(slot) + *sm.add(slot + 1) + *sm.add(slot + 2) + *sm.add(slot + 3);
        }
        row += gstride;
        iter += 1;
    }
}

/// MoE `ids` variant: grid `(n_out, n_pairs)`; pair `p` uses expert `ids[p]` (weights
/// `w + ids[p] * expert_stride`), activation row `act_row[p]` (`ActQ8` row index) and writes
/// `y[p * n_out + row]`.
#[inline(always)]
unsafe fn mmvq_ids<T: Q>(
    y: *mut f32,
    w: *const u8,
    act: *const u8,
    ids: *const u32,
    act_rows: *const u32,
    expert_stride: u64,
    n_in: u32,
    n_out: u32,
) {
    let row = _block_idx_x() as u32;
    let p = _block_idx_y() as usize;
    let e = *ids.add(p) as u64;
    let ar = *act_rows.add(p) as usize;
    let rb = (n_in / T::QK) as usize * T::BYTES;
    let wrow = w.add((e * expert_stride) as usize + row as usize * rb);
    let a = act.add(ar * (n_in as usize / 32) * 40);
    mmvq_row::<T, 1>(y.add(p * n_out as usize), wrow, a, n_in, n_out, 1, row);
}

macro_rules! mmvq_entries_smem {
    ($( $t:ident => [$n1:ident, $n2:ident, $n4:ident, $n8:ident, $nid:ident] ),* $(,)?) => {
        $(
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n1(y: *mut f32, w: *const u8, act: *const u8, _m: u32, n_in: u32, n_out: u32) {
                mmvq_m1_smem::<$t>(y, w, act, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n2(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvq::<$t, 2>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n4(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvq::<$t, 4>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n8(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvq::<$t, 8>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $nid(
                y: *mut f32, w: *const u8, act: *const u8, ids: *const u32, act_rows: *const u32,
                expert_stride: u64, n_in: u32, n_out: u32,
            ) {
                mmvq_ids::<$t>(y, w, act, ids, act_rows, expert_stride, n_in, n_out)
            }
        )*
    };
}

macro_rules! mmvq_entries {
    ($( $t:ident => [$n1:ident, $n2:ident, $n4:ident, $n8:ident, $nid:ident] ),* $(,)?) => {
        $(
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n1(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvq::<$t, 1>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n2(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvq::<$t, 2>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n4(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvq::<$t, 4>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n8(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvq::<$t, 8>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $nid(
                y: *mut f32, w: *const u8, act: *const u8, ids: *const u32, act_rows: *const u32,
                expert_stride: u64, n_in: u32, n_out: u32,
            ) {
                mmvq_ids::<$t>(y, w, act, ids, act_rows, expert_stride, n_in, n_out)
            }
        )*
    };
}

mmvq_entries! {
    TQ41 => [mmvq_q4_1_m1, mmvq_q4_1_m2, mmvq_q4_1_m4, mmvq_q4_1_m8, mmvq_ids_q4_1],
    TQ51 => [mmvq_q5_1_m1, mmvq_q5_1_m2, mmvq_q5_1_m4, mmvq_q5_1_m8, mmvq_ids_q5_1],
    TIQ4NL => [mmvq_iq4_nl_m1, mmvq_iq4_nl_m2, mmvq_iq4_nl_m4, mmvq_iq4_nl_m8, mmvq_ids_iq4_nl],
    TIQ4XS => [mmvq_iq4_xs_m1, mmvq_iq4_xs_m2, mmvq_iq4_xs_m4, mmvq_iq4_xs_m8, mmvq_ids_iq4_xs],
    TQ2K => [mmvq_q2_k_m1, mmvq_q2_k_m2, mmvq_q2_k_m4, mmvq_q2_k_m8, mmvq_ids_q2_k],
    TQ3K => [mmvq_q3_k_m1, mmvq_q3_k_m2, mmvq_q3_k_m4, mmvq_q3_k_m8, mmvq_ids_q3_k],
    TTQ10 => [mmvq_tq1_0_m1, mmvq_tq1_0_m2, mmvq_tq1_0_m4, mmvq_tq1_0_m8, mmvq_ids_tq1_0],
    TTQ20 => [mmvq_tq2_0_m1, mmvq_tq2_0_m2, mmvq_tq2_0_m4, mmvq_tq2_0_m8, mmvq_ids_tq2_0],
    TNVFP4 => [mmvq_nvfp4_m1, mmvq_nvfp4_m2, mmvq_nvfp4_m4, mmvq_nvfp4_m8, mmvq_ids_nvfp4],
    TQ10 => [mmvq_q1_0_m1, mmvq_q1_0_m2, mmvq_q1_0_m4, mmvq_q1_0_m8, mmvq_ids_q1_0],
    TQ20 => [mmvq_q2_0_m1, mmvq_q2_0_m2, mmvq_q2_0_m4, mmvq_q2_0_m8, mmvq_ids_q2_0],
    TQ40 => [mmvq_q4_0_m1, mmvq_q4_0_m2, mmvq_q4_0_m4, mmvq_q4_0_m8, mmvq_ids_q4_0],
    TQ50 => [mmvq_q5_0_m1, mmvq_q5_0_m2, mmvq_q5_0_m4, mmvq_q5_0_m8, mmvq_ids_q5_0],
    TQ80 => [mmvq_q8_0_m1, mmvq_q8_0_m2, mmvq_q8_0_m4, mmvq_q8_0_m8, mmvq_ids_q8_0],
    TQ4K => [mmvq_q4_k_m1, mmvq_q4_k_m2, mmvq_q4_k_m4, mmvq_q4_k_m8, mmvq_ids_q4_k],
    TQ5K => [mmvq_q5_k_m1, mmvq_q5_k_m2, mmvq_q5_k_m4, mmvq_q5_k_m8, mmvq_ids_q5_k],
    TQ6K => [mmvq_q6_k_m1, mmvq_q6_k_m2, mmvq_q6_k_m4, mmvq_q6_k_m8, mmvq_ids_q6_k],
}

mmvq_entries_smem! {
    TIQ2XXS => [mmvq_iq2_xxs_m1, mmvq_iq2_xxs_m2, mmvq_iq2_xxs_m4, mmvq_iq2_xxs_m8, mmvq_ids_iq2_xxs],
    TIQ2XS => [mmvq_iq2_xs_m1, mmvq_iq2_xs_m2, mmvq_iq2_xs_m4, mmvq_iq2_xs_m8, mmvq_ids_iq2_xs],
    TIQ2S => [mmvq_iq2_s_m1, mmvq_iq2_s_m2, mmvq_iq2_s_m4, mmvq_iq2_s_m8, mmvq_ids_iq2_s],
    TIQ3XXS => [mmvq_iq3_xxs_m1, mmvq_iq3_xxs_m2, mmvq_iq3_xxs_m4, mmvq_iq3_xxs_m8, mmvq_ids_iq3_xxs],
    TIQ3S => [mmvq_iq3_s_m1, mmvq_iq3_s_m2, mmvq_iq3_s_m4, mmvq_iq3_s_m8, mmvq_ids_iq3_s],
    TIQ1S => [mmvq_iq1_s_m1, mmvq_iq1_s_m2, mmvq_iq1_s_m4, mmvq_iq1_s_m8, mmvq_ids_iq1_s],
    TIQ1M => [mmvq_iq1_m_m1, mmvq_iq1_m_m2, mmvq_iq1_m_m4, mmvq_iq1_m_m8, mmvq_ids_iq1_m],
}

/// FP8 E4M3 GEMV with f32 activations (`m` columns of `x`, one weight pass): 128-bit weight loads
/// (16 weights / thread / step), `e4m3 -> f16` by shifting into the f16 exponent field and
/// rescaling by `2^8`. Launch `block = (128, 1, 1)`, `grid = (n_out, 1, 1)`; `n_in % 16 == 0`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemv_fp8_e4m3_f32(
    y: *mut f32,
    w: *const u8,
    x: *const f32,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as u32;
    let wrow = w.add(row * n_in as usize);
    let mut acc = [0.0f32; 4];
    let mut k = t * 16;
    while k < n_in {
        let (r0, r1, r2, r3): (u32, u32, u32, u32);
        core::arch::asm!(
            "ld.global.nc.v4.b32 {{{r0},{r1},{r2},{r3}}}, [{p}];",
            r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
            p = in(reg64) wrow.add(k as usize), options(pure, readonly, nostack),
        );
        let words = [r0, r1, r2, r3];
        let mut c = 0usize;
        while c < 4 {
            if (c as u32) < m {
                let xr = x.add(c * n_in as usize + k as usize);
                let mut s = 0.0f32;
                let mut wi = 0usize;
                while wi < 4 {
                    let word = words[wi];
                    let mut b = 0usize;
                    while b < 4 {
                        let byte = (word >> (8 * b)) & 0xff;
                        let hb = (((byte & 0x7f) << 7) | ((byte & 0x80) << 8)) as u16;
                        let hv = f16bits(hb as u32) * 256.0;
                        s += hv * *xr.add(wi * 4 + b);
                        b += 1;
                    }
                    wi += 1;
                }
                acc[c] += s;
            }
            c += 1;
        }
        k += 128 * 16;
    }
    let sm = smem();
    let lane = t & 31;
    let wid = (t >> 5) as usize;
    let mut c = 0usize;
    while c < 4 {
        let s = warp_sum(acc[c]);
        if lane == 0 {
            *sm.add(wid * 4 + c) = s;
        }
        c += 1;
    }
    _syncthreads();
    if t < m && t < 4 {
        let c = t as usize;
        *y.add(c * n_out as usize + row) = *sm.add(c) + *sm.add(4 + c) + *sm.add(8 + c) + *sm.add(12 + c);
    }
}
