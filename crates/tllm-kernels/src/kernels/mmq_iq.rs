//! Int8 tensor-core GEMM straight from IQ1/IQ2/IQ3/IQ4_XS/Q5_K weights for `m = 2..64` activation rows
//! (speculative verify, continuous-batching decode, short prefill chunks): llama.cpp's `mmq` idea with this repo's
//! `ActQ8` activations.
//!
//! One CTA = 4 warps owns 64 weight rows and up to `8 * NT` tokens and walks K in super-blocks of 256 weights with a
//! two-stage `cp.async` pipeline: the raw weight blocks of the 64 rows (whole 16-byte chunks covering each row's block,
//! so the copy needs no alignment of the 110-byte IQ3_S / 66-byte IQ2_XXS / ... blocks) and the `ActQ8` blocks of the
//! tokens of super-block `kb + 1` are in flight while `kb` is multiplied. Each warp owns 16 rows; per 32-weight
//! sub-block a lane decodes ITS `A` fragments (weights are the `A` operand: lane `(g = lane / 4, t = lane % 4)` holds
//! word `t` / `t + 4` of rows `g` and `g + 8`, decoded from the grid / nibble tables straight out of shared memory into
//! int8x4 registers) and feeds `NT` `m16n8k16` `s8` MMAs (8 tokens each) per 16-weight half, so the decode cost is
//! amortized over up to `8 * NT` tokens and the global access pattern is a few wide asynchronous copies, keeping
//! the kernel weight-bandwidth bound instead of load-latency bound. Per-16-weight scales (IQ2_XS / IQ2_S / IQ1_M)
//! and the Q5_K min term are applied in f32.
//!
//! Entry points `mmq_<type>_nt{1,2,4,8}(y, w, act, m, n_in, n_out)` (`m <= 8 * NT`); `act` is `[m][n_in / 32]` `ActQ8`
//! (`f32 d`, `i32 sum_q`, `i8 qs[32]`) blocks, `y` is `[m][n_out]` f32. Launch: `block = (128, 1, 1)`,
//! `grid = (ceil(n_out / 64), 1, 1)`, dynamic shared memory `2 * 64 * (16 * nch + 16) + 2 * 336 * 8 * NT + 4 * TBL` with
//! `nch = (block_bytes + 29) / 16` and `TBL` the grid-table words (0 for IQ4_XS / Q5_K) that the CTA stages in shared memory; `n_in % 256 == 0`; `w` 4-byte aligned and followed by 16 bytes of slack (the last
//! chunk copy of the last row reads up to 15 bytes past it). Rows past `n_out` are clamped on load and not written.

#![allow(unconditional_panic)]
#![allow(clippy::too_many_arguments)]

use super::mmvq::*;
use core::arch::nvptx::*;

#[derive(Clone, Copy)]
struct Frag {
    /// Int8x4 words for the first / second 16 weights of the sub-block (`k = 4t..4t+3` of each half).
    a: [u32; 2],
    /// Per-half scale (`d * sub-block scale`, activation scale excluded).
    s: [f32; 2],
    /// Min term (`dmin * min`) subtracted as `mn * sum(act)` (Q5_K); `0` otherwise.
    mn: f32,
}

#[inline(always)]
unsafe fn s8(a: u32) -> u32 {
    let o: u32;
    core::arch::asm!("{{ .reg .b16 %h; ld.shared.u8 %h, [{a}]; cvt.u32.u8 {o}, %h; }}", o = out(reg32) o, a = in(reg32) a, options(readonly, nostack));
    o
}

#[inline(always)]
unsafe fn s16(a: u32) -> u32 {
    let o: u32;
    core::arch::asm!("{{ .reg .b16 %h; ld.shared.u16 %h, [{a}]; cvt.u32.u16 {o}, %h; }}", o = out(reg32) o, a = in(reg32) a, options(readonly, nostack));
    o
}

/// 4 bytes at a 2-byte-aligned shared address.
#[inline(always)]
unsafe fn s2(a: u32) -> u32 {
    let o: u32;
    core::arch::asm!(
        "{{ .reg .b32 %lo, %hi; ld.shared.u16 %lo, [{a}]; ld.shared.u16 %hi, [{a}+2]; bfi.b32 {o}, %hi, %lo, 16, 16; }}",
        o = out(reg32) o, a = in(reg32) a, options(readonly, nostack),
    );
    o
}

#[inline(always)]
unsafe fn s4(a: u32) -> u32 {
    let o: u32;
    core::arch::asm!("ld.shared.b32 {o}, [{a}];", o = out(reg32) o, a = in(reg32) a, options(readonly, nostack));
    o
}

#[inline(always)]
unsafe fn sf16(a: u32) -> f32 {
    let o: u32;
    core::arch::asm!(
        "{{ .reg .b16 %h; .reg .f32 %f; ld.shared.b16 %h, [{a}]; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
        o = out(reg32) o, a = in(reg32) a, options(readonly, nostack),
    );
    f32::from_bits(o)
}

trait MQ {
    const BYTES: usize;
    const HAS_MIN: bool = false;
    /// Two scales per 32-weight sub-block (one per 16 weights).
    const SPLIT: bool = false;
    /// Decode sub-block `ib` (`0..8`) of the super-block at shared address `p` for lane column `t`.
    /// Words of the shared-memory grid table copied by the CTA before the loop (`frag` reads it at `tb`).
    const TBL: usize = 0;
    unsafe fn table() -> *const u32 {
        core::ptr::null()
    }
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag;
}

/// Per-byte `0xff` where bit `j` of `nibble` is set (sign mask for 4 consecutive weights).
#[inline(always)]
fn smask(sb: u32, half: u32) -> u32 {
    let nib = (sb >> (4 * half)) & 0xf;
    (nib.wrapping_mul(0x0020_4081) & 0x0101_0101).wrapping_mul(0xff)
}

#[inline(always)]
fn neg(g: u32, mask: u32) -> u32 {
    (g ^ mask).wrapping_add(mask & 0x0101_0101)
}

/// `8 * nib - c` per byte (nib bytes in 0..=2, `c` in {7, 9}) without cross-byte borrows.
#[inline(always)]
fn iq1_bytes(x: u32, c: u32) -> u32 {
    (((x << 3) | 0x8080_8080).wrapping_sub(c.wrapping_mul(0x0101_0101))) ^ 0x8080_8080
}

struct MIQ2XXS;
impl MQ for MIQ2XXS {
    const TBL: usize = 512;
    unsafe fn table() -> *const u32 {
        IQ2XXS_GRID.as_ptr()
    }
    const BYTES: usize = 66;
    #[inline(always)]
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag {
        let qs = p + 2 + 8 * ib;
        let aux = s2(qs + 4);
        let ix = s2(qs);
        let (gs, h) = (t >> 1, t & 1);
        let s = sf16(p) * ((aux >> 28) * 2 + 1) as f32 * 0.125;
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let grp = gs + 2 * j;
            let gi = (ix >> (8 * grp)) & 0xff;
            let sb = ksigns(aux >> (7 * grp)) & 0xff;
            a[j as usize] = neg(lds(tb + 4 * (gi * 2 + h)), smask(sb, h));
            j += 1;
        }
        Frag { a, s: [s, s], mn: 0.0 }
    }
}

struct MIQ2XS;
impl MQ for MIQ2XS {
    const TBL: usize = 1024;
    unsafe fn table() -> *const u32 {
        IQ2XS_GRID.as_ptr()
    }
    const SPLIT: bool = true;
    const BYTES: usize = 74;
    #[inline(always)]
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag {
        let (gs, h) = (t >> 1, t & 1);
        let scb = s8(p + 66 + ib);
        let d = sf16(p);
        let s = [d * (2 * (scb & 15) + 1) as f32 * 0.125, d * (2 * (scb >> 4) + 1) as f32 * 0.125];
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let grp = gs + 2 * j;
            let v = s16(p + 2 + (4 * ib + grp) * 2);
            let sb = ksigns(v >> 9) & 0xff;
            a[j as usize] = neg(lds(tb + 4 * ((v & 511) * 2 + h)), smask(sb, h));
            j += 1;
        }
        Frag { a, s, mn: 0.0 }
    }
}

struct MIQ2S;
impl MQ for MIQ2S {
    const TBL: usize = 2048;
    unsafe fn table() -> *const u32 {
        IQ2S_GRID.as_ptr()
    }
    const SPLIT: bool = true;
    const BYTES: usize = 82;
    #[inline(always)]
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag {
        let (gs, h) = (t >> 1, t & 1);
        let scb = s8(p + 74 + ib);
        let qh = s8(p + 66 + ib);
        let d = sf16(p);
        let s = [d * (2 * (scb & 15) + 1) as f32 * 0.125, d * (2 * (scb >> 4) + 1) as f32 * 0.125];
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let grp = gs + 2 * j;
            let qs = s8(p + 2 + 4 * ib + grp);
            let sb = s8(p + 34 + 4 * ib + grp);
            let gi = qs | ((qh << (8 - 2 * grp)) & 0x300);
            a[j as usize] = neg(lds(tb + 4 * (gi * 2 + h)), smask(sb, h));
            j += 1;
        }
        Frag { a, s, mn: 0.0 }
    }
}

struct MIQ3XXS;
impl MQ for MIQ3XXS {
    const TBL: usize = 256;
    unsafe fn table() -> *const u32 {
        IQ3XXS_GRID.as_ptr()
    }
    const BYTES: usize = 98;
    #[inline(always)]
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag {
        let aux = s2(p + 66 + 4 * ib);
        let s = sf16(p) * ((aux >> 28) * 2 + 1) as f32 * 0.25;
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let w = t + 4 * j;
            let idx = s8(p + 2 + 8 * ib + w);
            let sb = ksigns(aux >> (7 * (w >> 1))) & 0xff;
            a[j as usize] = neg(lds(tb + 4 * (idx)), smask(sb, w & 1));
            j += 1;
        }
        Frag { a, s: [s, s], mn: 0.0 }
    }
}

struct MIQ3S;
impl MQ for MIQ3S {
    const TBL: usize = 512;
    unsafe fn table() -> *const u32 {
        IQ3S_GRID.as_ptr()
    }
    const BYTES: usize = 110;
    #[inline(always)]
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag {
        let qh = s8(p + 66 + ib);
        let scb = s8(p + 106 + (ib >> 1));
        let s = sf16(p) * (1 + 2 * ((scb >> (4 * (ib & 1))) & 0xf)) as f32;
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let w = t + 4 * j;
            let idx = s8(p + 2 + 8 * ib + w) | ((qh << (8 - w)) & 0x100);
            let sb = s8(p + 74 + 4 * ib + (w >> 1));
            a[j as usize] = neg(lds(tb + 4 * (idx)), smask(sb, w & 1));
            j += 1;
        }
        Frag { a, s: [s, s], mn: 0.0 }
    }
}

struct MIQ1S;
impl MQ for MIQ1S {
    const TBL: usize = 2048;
    unsafe fn table() -> *const u32 {
        IQ1S_GRID_GPU.as_ptr()
    }
    const BYTES: usize = 50;
    #[inline(always)]
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag {
        let qh = s16(p + 34 + 2 * ib);
        let s = sf16(p) * (2 * ((qh >> 12) & 7) + 1) as f32 * 0.125;
        let c = if qh & 0x8000 != 0 { 9 } else { 7 };
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let w = t + 4 * j;
            let l = w >> 1;
            let gi = s8(p + 2 + 4 * ib + l) | (((qh >> (3 * l)) & 7) << 8);
            let x = (lds(tb + 4 * (gi)) >> (4 * (w & 1))) & 0x0f0f_0f0f;
            a[j as usize] = iq1_bytes(x, c);
            j += 1;
        }
        Frag { a, s: [s, s], mn: 0.0 }
    }
}

struct MIQ1M;
impl MQ for MIQ1M {
    const TBL: usize = 2048;
    unsafe fn table() -> *const u32 {
        IQ1S_GRID_GPU.as_ptr()
    }
    const SPLIT: bool = true;
    const BYTES: usize = 56;
    #[inline(always)]
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag {
        let sc0 = s16(p + 48);
        let sc1 = s16(p + 50);
        let sc2 = s16(p + 52);
        let sc3 = s16(p + 54);
        let sb = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        let d = f16bits(sb);
        let tmp = s16(p + 48 + 2 * (ib >> 1)) >> (6 * (ib & 1));
        let s = [d * (2 * (tmp & 7) + 1) as f32 * 0.125, d * (2 * ((tmp >> 3) & 7) + 1) as f32 * 0.125];
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let w = t + 4 * j;
            let l = w >> 1;
            let qhl = s8(p + 32 + 2 * ib + (l >> 1)) >> (4 * (l & 1));
            let gi = s8(p + 4 * ib + l) | ((qhl & 7) << 8);
            let x = (lds(tb + 4 * (gi)) >> (4 * (w & 1))) & 0x0f0f_0f0f;
            a[j as usize] = iq1_bytes(x, if qhl & 8 != 0 { 9 } else { 7 });
            j += 1;
        }
        Frag { a, s, mn: 0.0 }
    }
}

struct MIQ4XS;
impl MQ for MIQ4XS {
    const BYTES: usize = 136;
    #[inline(always)]
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag {
        let (lo, hi) = lut16(s4(p + 8 + 16 * ib + 4 * t), &KV_IQ4NL);
        let sl = s8(p + 4 + (ib >> 1));
        let sh = s16(p + 2);
        let ls = ((sl >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        let s = sf16(p) * (ls as i32 - 32) as f32;
        Frag { a: [lo, hi], s: [s, s], mn: 0.0 }
    }
}

struct MQ5K;
impl MQ for MQ5K {
    const BYTES: usize = 176;
    const HAS_MIN: bool = true;
    #[inline(always)]
    unsafe fn frag(p: u32, ib: u32, t: u32, tb: u32) -> Frag {
        let c = ib >> 1;
        let hi = 4 * (ib & 1);
        let qsp = p + 48 + 32 * c + 4 * t;
        let qhp = p + 16 + 4 * t;
        let mk = |q: u32, h: u32| ((q >> hi) & 0x0f0f_0f0f) | (((h >> ib) & 0x0101_0101) << 4);
        let a = [mk(s4(qsp), s4(qhp)), mk(s4(qsp + 16), s4(qhp + 16))];
        let sc8 = |i: u32| s8(p + 4 + i);
        let (sc, mn) = if ib < 4 {
            (sc8(ib) & 63, sc8(ib + 4) & 63)
        } else {
            ((sc8(ib + 4) & 0xf) | ((sc8(ib - 4) >> 6) << 4), (sc8(ib + 4) >> 4) | ((sc8(ib) >> 6) << 4))
        };
        let s = sf16(p) * sc as f32;
        Frag { a, s: [s, s], mn: sf16(p + 2) * mn as f32 }
    }
}

#[inline(always)]
unsafe fn mma_k32(a: [u32; 4], b: [u32; 2], c: [i32; 4]) -> [i32; 4] {
    let (d0, d1, d2, d3): (i32, i32, i32, i32);
    core::arch::asm!(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{c0},{c1},{c2},{c3}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b[0], b1 = in(reg32) b[1],
        c0 = in(reg32) c[0], c1 = in(reg32) c[1], c2 = in(reg32) c[2], c3 = in(reg32) c[3],
        options(pure, nomem, nostack),
    );
    [d0, d1, d2, d3]
}

#[inline(always)]
unsafe fn mma_k16(a0: u32, a1: u32, b: u32, c: [i32; 4]) -> [i32; 4] {
    let (d0, d1, d2, d3): (i32, i32, i32, i32);
    core::arch::asm!(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1}}}, {{{b0}}}, {{{c0},{c1},{c2},{c3}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        a0 = in(reg32) a0, a1 = in(reg32) a1, b0 = in(reg32) b,
        c0 = in(reg32) c[0], c1 = in(reg32) c[1], c2 = in(reg32) c[2], c3 = in(reg32) c[3],
        options(pure, nomem, nostack),
    );
    [d0, d1, d2, d3]
}

core::arch::global_asm!(".extern .shared .align 16 .b8 mmq_tc_dyn[];");

#[inline(always)]
unsafe fn lds(a: u32) -> u32 {
    s4(a)
}

#[inline(always)]
unsafe fn ldsf(a: u32) -> f32 {
    f32::from_bits(s4(a))
}

#[inline(always)]
unsafe fn sts(a: u32, v: u32) {
    core::arch::asm!("st.shared.b32 [{a}], {v};", a = in(reg32) a, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn cp16(dst: u32, src: *const u8) {
    core::arch::asm!("cp.async.cg.shared.global [{d}], [{s}], 16;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

#[inline(always)]
unsafe fn cp_commit() {
    core::arch::asm!("cp.async.commit_group;", options(nostack));
}

#[inline(always)]
unsafe fn cp_wait1() {
    core::arch::asm!("cp.async.wait_group 1;", options(nostack));
}

/// `1.5 * 2^23` as f32 bits: an int32 `x` with `|x| < 2^22` added to it reads back as the float `1.5 * 2^23 + x`, so
/// seeding the MMA accumulator with it makes the integer result a float after one `FADD` (`I2F` is a quarter-rate
/// instruction on GA10x and was the bottleneck of the per-sub-block epilogue).
const MAGIC: i32 = 0x4B40_0000;
const MAGIC4: [i32; 4] = [MAGIC; 4];

#[inline(always)]
fn unmagic(x: i32) -> f32 {
    f32::from_bits(x as u32) - 12582912.0
}

/// Weight rows per CTA (4 warps x 16).
const ROWS: u32 = 64;
/// Activation smem row stride in bytes: 8 `ActQ8` blocks (320 B) + 16 B so token rows `g` map to distinct banks.
const ARS: u32 = 336;

macro_rules! rep {
    ($lim:expr, $f:ident) => {
        rep!(@ $lim, $f, 0 1 2 3 4 5 6 7)
    };
    (@ $lim:expr, $f:ident, $($j:literal)*) => { $( if $j < $lim { $f!($j); } )* };
}

#[inline(always)]
unsafe fn mmq<T: MQ, const NT: usize>(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
    let nch: u32 = (T::BYTES as u32 + 29) / 16;
    let rs: u32 = 16 * nch + 16;
    let tok = NT as u32 * 8;
    let tid = _thread_idx_x() as u32;
    let (warp, lane) = (tid >> 5, tid & 31);
    let (g, t) = (lane >> 2, lane & 3);
    let row0 = _block_idx_x() as u32 * ROWS;
    let nb = n_in / 256;
    let astride = (n_in / 32) as usize * 40;
    let rb = nb as usize * T::BYTES;
    let base: u32;
    core::arch::asm!("mov.u32 {0}, mmq_tc_dyn;", out(reg32) base);
    let raw_bytes = ROWS * rs;
    let act0 = base + 2 * raw_bytes;
    let act_bytes = tok * ARS;
    let tb = act0 + 2 * act_bytes;
    {
        let src = T::table();
        let mut i = tid;
        while i < T::TBL as u32 {
            sts(tb + 4 * i, *src.add(i as usize));
            i += 128;
        }
    }
    let wlow = w as usize as u32;

    // `cp.async` the raw weight chunks and activation blocks of super-block `kb` into `stage`.
    macro_rules! issue {
        ($kb:expr, $stage:expr) => {{
            let kb: u32 = $kb;
            let stage: u32 = $stage;
            let rawp = base + stage * raw_bytes;
            let mut idx = tid;
            while idx < ROWS * nch {
                let r = idx / nch;
                let c = idx - r * nch;
                let rr = row0 + r;
                let row = if rr < n_out { rr } else { n_out - 1 };
                let src = (w.add(row as usize * rb + kb as usize * T::BYTES) as usize & !15usize) + 16 * c as usize;
                cp16(rawp + r * rs + 16 * c, src as *const u8);
                idx += 128;
            }
            let ap = act0 + stage * act_bytes;
            let mut idx = tid;
            while idx < tok * 20 {
                let tk = idx / 20;
                let c = idx - tk * 20;
                if tk < m {
                    cp16(ap + tk * ARS + 16 * c, act.add(tk as usize * astride + kb as usize * 320 + 16 * c as usize));
                }
                idx += 128;
            }
            cp_commit();
        }};
    }

    let mut acc = [[0.0f32; 4]; NT];
    let ra = warp * 16 + g;
    let rbw = ra + 8;
    let rowa = if row0 + ra < n_out { row0 + ra } else { n_out - 1 };
    let rowb = if row0 + rbw < n_out { row0 + rbw } else { n_out - 1 };
    let rb32 = rb as u32;
    issue!(0, 0);
    let mut kb = 0u32;
    while kb < nb {
        if kb + 1 < nb {
            issue!(kb + 1, (kb + 1) & 1);
        } else {
            cp_commit();
        }
        cp_wait1();
        _syncthreads();
        let stage = kb & 1;
        let ma = wlow.wrapping_add(rowa.wrapping_mul(rb32)).wrapping_add(kb * T::BYTES as u32) & 15;
        let mb = wlow.wrapping_add(rowb.wrapping_mul(rb32)).wrapping_add(kb * T::BYTES as u32) & 15;
        let pa = base + stage * raw_bytes + ra * rs + ma;
        let pb = base + stage * raw_bytes + rbw * rs + mb;
        let ap = act0 + stage * act_bytes;
        macro_rules! sbody {
            ($sb:expr) => {{
                let sb: u32 = $sb;
            let fa = T::frag(pa, sb, t, tb);
                let fb = T::frag(pb, sb, t, tb);
                // Issue the MMAs of all `NT` token tiles first, then run the epilogues, so the tensor-core latency of
                // one tile overlaps the loads / MMAs of the next instead of serializing tile after tile.
                let mut xl = [[0i32; 4]; NT];
                let mut xh = [[0i32; 4]; NT];
                macro_rules! mma_tile {
                    ($i:literal) => {{
                        let bp = ap + ($i * 8 + g) * ARS + sb * 40 + 8 + 4 * t;
                        let (b0, b1) = (lds(bp), lds(bp + 16));
                        if T::SPLIT {
                            xl[$i] = mma_k16(fa.a[0], fb.a[0], b0, MAGIC4);
                            xh[$i] = mma_k16(fa.a[1], fb.a[1], b1, MAGIC4);
                        } else {
                            xl[$i] = mma_k32([fa.a[0], fb.a[0], fa.a[1], fb.a[1]], [b0, b1], MAGIC4);
                        }
                    }};
                }
                macro_rules! epi_tile {
                    ($i:literal) => {{
                        let pd = ap + ($i * 8 + 2 * t) * ARS + sb * 40;
                        let (da0, da1) = (ldsf(pd), ldsf(pd + ARS));
                        let r = &mut acc[$i];
                        if T::SPLIT {
                            let (lo_a, hi_a) = (xl[$i], xh[$i]);
                            r[0] += da0 * (unmagic(lo_a[0]) * fa.s[0] + unmagic(hi_a[0]) * fa.s[1]);
                            r[1] += da1 * (unmagic(lo_a[1]) * fa.s[0] + unmagic(hi_a[1]) * fa.s[1]);
                            r[2] += da0 * (unmagic(lo_a[2]) * fb.s[0] + unmagic(hi_a[2]) * fb.s[1]);
                            r[3] += da1 * (unmagic(lo_a[3]) * fb.s[0] + unmagic(hi_a[3]) * fb.s[1]);
                        } else {
                            let x = xl[$i];
                            r[0] += (da0 * fa.s[0]) * unmagic(x[0]);
                            r[1] += (da1 * fa.s[0]) * unmagic(x[1]);
                            r[2] += (da0 * fb.s[0]) * unmagic(x[2]);
                            r[3] += (da1 * fb.s[0]) * unmagic(x[3]);
                        }
                        if T::HAS_MIN {
                            let (s0, s1) = (unmagic(lds(pd + 4) as i32 + MAGIC) * da0, unmagic(lds(pd + ARS + 4) as i32 + MAGIC) * da1);
                            r[0] -= s0 * fa.mn;
                            r[1] -= s1 * fa.mn;
                            r[2] -= s0 * fb.mn;
                            r[3] -= s1 * fb.mn;
                        }
                    }};
                }
                rep!(NT, mma_tile);
                rep!(NT, epi_tile);
            }};
        }
        let mut sb0 = 0u32;
        while sb0 < 8 {
            sbody!(sb0);
            sbody!(sb0 + 1);
            sb0 += 2;
        }
        _syncthreads();
        kb += 1;
    }
    macro_rules! out {
        ($i:literal) => {{
            let c0 = $i * 8 + 2 * t;
            let (ya, yb) = (row0 + ra, row0 + rbw);
            if c0 < m {
                if ya < n_out {
                    *y.add(c0 as usize * n_out as usize + ya as usize) = acc[$i][0];
                }
                if yb < n_out {
                    *y.add(c0 as usize * n_out as usize + yb as usize) = acc[$i][2];
                }
            }
            if c0 + 1 < m {
                if ya < n_out {
                    *y.add((c0 + 1) as usize * n_out as usize + ya as usize) = acc[$i][1];
                }
                if yb < n_out {
                    *y.add((c0 + 1) as usize * n_out as usize + yb as usize) = acc[$i][3];
                }
            }
        }};
    }
    rep!(NT, out);
}

macro_rules! mmq_entries {
    ($( $t:ident => [$n1:ident, $n2:ident, $n4:ident, $n8:ident] ),* $(,)?) => {
        $(
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n1(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmq::<$t, 1>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n2(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmq::<$t, 2>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n4(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmq::<$t, 4>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n8(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmq::<$t, 8>(y, w, act, m, n_in, n_out)
            }
        )*
    };
}

mmq_entries! {
    MIQ2XXS => [mmq_iq2_xxs_nt1, mmq_iq2_xxs_nt2, mmq_iq2_xxs_nt4, mmq_iq2_xxs_nt8],
    MIQ2XS => [mmq_iq2_xs_nt1, mmq_iq2_xs_nt2, mmq_iq2_xs_nt4, mmq_iq2_xs_nt8],
    MIQ2S => [mmq_iq2_s_nt1, mmq_iq2_s_nt2, mmq_iq2_s_nt4, mmq_iq2_s_nt8],
    MIQ3XXS => [mmq_iq3_xxs_nt1, mmq_iq3_xxs_nt2, mmq_iq3_xxs_nt4, mmq_iq3_xxs_nt8],
    MIQ3S => [mmq_iq3_s_nt1, mmq_iq3_s_nt2, mmq_iq3_s_nt4, mmq_iq3_s_nt8],
    MIQ1S => [mmq_iq1_s_nt1, mmq_iq1_s_nt2, mmq_iq1_s_nt4, mmq_iq1_s_nt8],
    MIQ1M => [mmq_iq1_m_nt1, mmq_iq1_m_nt2, mmq_iq1_m_nt4, mmq_iq1_m_nt8],
    MIQ4XS => [mmq_iq4_xs_nt1, mmq_iq4_xs_nt2, mmq_iq4_xs_nt4, mmq_iq4_xs_nt8],
    MQ5K => [mmq_q5_k_nt1, mmq_q5_k_nt2, mmq_q5_k_nt4, mmq_q5_k_nt8],
}
