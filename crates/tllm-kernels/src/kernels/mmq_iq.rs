//! Int8 tensor-core GEMM straight from IQ1/IQ2/IQ3/IQ4_XS/Q5_K weights for `m = 2..64` activation rows
//! (speculative verify, continuous-batching decode, short prefill chunks): llama.cpp's `mmq` idea with this repo's
//! `ActQ8` activations.
//!
//! One CTA = `(32, 4)` threads owns 16 weight rows; its 4 warps split K (super-block `kb`, `kb + 4`, ...) and are
//! reduced through shared memory. Per 32-weight sub-block a warp decodes ITS `A` fragments (weights are the `A`
//! operand: lane `(g = lane / 4, t = lane % 4)` holds word `t` / `t + 4` of rows `g` and `g + 8`, decoded once from the
//! grid / nibble tables into int8x4 registers) and feeds `NT` `m16n8k16` `s8` MMAs (8 activation tokens each) per
//! 16-weight half, so the decode cost is amortized over up to `8 * NT` tokens and the kernel stays weight-bandwidth
//! bound. Per-16-weight scales (IQ2_XS / IQ2_S / IQ1_M) and the Q5_K min term are applied in f32 after each MMA.
//!
//! Entry points `mmq_<type>_nt{1,2,4,8}(y, w, act, m, n_in, n_out)` (`m <= 8 * NT`); `act` is `[m][n_in / 32]` `ActQ8`
//! (`f32 d`, `i32 sum_q`, `i8 qs[32]`) blocks, `y` is `[m][n_out]` f32. Launch: `block = (32, 4, 1)`,
//! `grid = (ceil(n_out / 16), 1, 1)`; `n_in % 256 == 0`. Rows past `n_out` are clamped on load and not written.

#![allow(unconditional_panic)]
#![allow(clippy::too_many_arguments)]

use super::mmvq::*;
use core::arch::nvptx::*;

struct Frag {
    /// Int8x4 words for the first / second 16 weights of the sub-block (`k = 4t..4t+3` of each half).
    a: [u32; 2],
    /// Per-half scale (`d * sub-block scale`, activation scale excluded).
    s: [f32; 2],
    /// Min term (`dmin * min`) subtracted as `mn * sum(act)` (Q5_K); `0` otherwise.
    mn: f32,
}

trait MQ {
    const BYTES: usize;
    const HAS_MIN: bool = false;
    /// Decode sub-block `ib` (`0..8`) of super-block `p` for lane column `t`.
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag;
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
    const BYTES: usize = 66;
    #[inline(always)]
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag {
        let qs = p.add(2 + 8 * ib as usize);
        let aux = ld2(qs.add(4));
        let ix = ld2(qs);
        let (gs, h) = (t >> 1, t & 1);
        let s = ldf16(p) * ((aux >> 28) * 2 + 1) as f32 * 0.125;
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let grp = gs + 2 * j;
            let gi = (ix >> (8 * grp)) & 0xff;
            let sb = ksigns(aux >> (7 * grp)) & 0xff;
            a[j as usize] = neg(tbl(&IQ2XXS_GRID, gi * 2 + h), smask(sb, h));
            j += 1;
        }
        Frag { a, s: [s, s], mn: 0.0 }
    }
}

struct MIQ2XS;
impl MQ for MIQ2XS {
    const BYTES: usize = 74;
    #[inline(always)]
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag {
        let (gs, h) = (t >> 1, t & 1);
        let scb = ldu8(p.add(66 + ib as usize));
        let d = ldf16(p);
        let s = [d * (2 * (scb & 15) + 1) as f32 * 0.125, d * (2 * (scb >> 4) + 1) as f32 * 0.125];
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let grp = gs + 2 * j;
            let v = ldu16(p.add(2 + (4 * ib + grp) as usize * 2));
            let sb = ksigns(v >> 9) & 0xff;
            a[j as usize] = neg(tbl(&IQ2XS_GRID, (v & 511) * 2 + h), smask(sb, h));
            j += 1;
        }
        Frag { a, s, mn: 0.0 }
    }
}

struct MIQ2S;
impl MQ for MIQ2S {
    const BYTES: usize = 82;
    #[inline(always)]
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag {
        let (gs, h) = (t >> 1, t & 1);
        let scb = ldu8(p.add(74 + ib as usize));
        let qh = ldu8(p.add(66 + ib as usize));
        let d = ldf16(p);
        let s = [d * (2 * (scb & 15) + 1) as f32 * 0.125, d * (2 * (scb >> 4) + 1) as f32 * 0.125];
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let grp = gs + 2 * j;
            let qs = ldu8(p.add(2 + (4 * ib + grp) as usize));
            let sb = ldu8(p.add(34 + (4 * ib + grp) as usize));
            let gi = qs | ((qh << (8 - 2 * grp)) & 0x300);
            a[j as usize] = neg(tbl(&IQ2S_GRID, gi * 2 + h), smask(sb, h));
            j += 1;
        }
        Frag { a, s, mn: 0.0 }
    }
}

struct MIQ3XXS;
impl MQ for MIQ3XXS {
    const BYTES: usize = 98;
    #[inline(always)]
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag {
        let aux = ld2(p.add(66 + 4 * ib as usize));
        let s = ldf16(p) * ((aux >> 28) * 2 + 1) as f32 * 0.25;
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let w = t + 4 * j;
            let idx = ldu8(p.add(2 + 8 * ib as usize + w as usize));
            let sb = ksigns(aux >> (7 * (w >> 1))) & 0xff;
            a[j as usize] = neg(tbl(&IQ3XXS_GRID, idx), smask(sb, w & 1));
            j += 1;
        }
        Frag { a, s: [s, s], mn: 0.0 }
    }
}

struct MIQ3S;
impl MQ for MIQ3S {
    const BYTES: usize = 110;
    #[inline(always)]
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag {
        let qh = ldu8(p.add(66 + ib as usize));
        let scb = ldu8(p.add(106 + (ib >> 1) as usize));
        let s = ldf16(p) * (1 + 2 * ((scb >> (4 * (ib & 1))) & 0xf)) as f32;
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let w = t + 4 * j;
            let idx = ldu8(p.add(2 + 8 * ib as usize + w as usize)) | ((qh << (8 - w)) & 0x100);
            let sb = ldu8(p.add(74 + 4 * ib as usize + (w >> 1) as usize));
            a[j as usize] = neg(tbl(&IQ3S_GRID, idx), smask(sb, w & 1));
            j += 1;
        }
        Frag { a, s: [s, s], mn: 0.0 }
    }
}

struct MIQ1S;
impl MQ for MIQ1S {
    const BYTES: usize = 50;
    #[inline(always)]
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag {
        let qh = ldu16(p.add(34 + 2 * ib as usize));
        let s = ldf16(p) * (2 * ((qh >> 12) & 7) + 1) as f32 * 0.125;
        let c = if qh & 0x8000 != 0 { 9 } else { 7 };
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let w = t + 4 * j;
            let l = w >> 1;
            let gi = ldu8(p.add(2 + 4 * ib as usize + l as usize)) | (((qh >> (3 * l)) & 7) << 8);
            let x = (tbl(&IQ1S_GRID_GPU, gi) >> (4 * (w & 1))) & 0x0f0f_0f0f;
            a[j as usize] = iq1_bytes(x, c);
            j += 1;
        }
        Frag { a, s: [s, s], mn: 0.0 }
    }
}

struct MIQ1M;
impl MQ for MIQ1M {
    const BYTES: usize = 56;
    #[inline(always)]
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag {
        let sc0 = ldu16(p.add(48));
        let sc1 = ldu16(p.add(50));
        let sc2 = ldu16(p.add(52));
        let sc3 = ldu16(p.add(54));
        let sb = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        let d = f16bits(sb);
        let tmp = ldu16(p.add(48 + 2 * (ib >> 1) as usize)) >> (6 * (ib & 1));
        let s = [d * (2 * (tmp & 7) + 1) as f32 * 0.125, d * (2 * ((tmp >> 3) & 7) + 1) as f32 * 0.125];
        let mut a = [0u32; 2];
        let mut j = 0u32;
        while j < 2 {
            let w = t + 4 * j;
            let l = w >> 1;
            let qhl = ldu8(p.add(32 + 2 * ib as usize + (l >> 1) as usize)) >> (4 * (l & 1));
            let gi = ldu8(p.add(4 * ib as usize + l as usize)) | ((qhl & 7) << 8);
            let x = (tbl(&IQ1S_GRID_GPU, gi) >> (4 * (w & 1))) & 0x0f0f_0f0f;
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
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag {
        let (lo, hi) = lut16(ld4(p.add(8 + 16 * ib as usize + 4 * t as usize)), &KV_IQ4NL);
        let sl = ldu8(p.add(4 + (ib >> 1) as usize));
        let sh = ldu16(p.add(2));
        let ls = ((sl >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        let s = ldf16(p) * (ls as i32 - 32) as f32;
        Frag { a: [lo, hi], s: [s, s], mn: 0.0 }
    }
}

struct MQ5K;
impl MQ for MQ5K {
    const BYTES: usize = 176;
    const HAS_MIN: bool = true;
    #[inline(always)]
    unsafe fn frag(p: *const u8, ib: u32, t: u32) -> Frag {
        let c = (ib >> 1) as usize;
        let hi = 4 * (ib & 1);
        let qsp = p.add(48 + 32 * c + 4 * t as usize);
        let qhp = p.add(16 + 4 * t as usize);
        let mk = |q: u32, h: u32| ((q >> hi) & 0x0f0f_0f0f) | (((h >> ib) & 0x0101_0101) << 4);
        let a = [mk(ld4(qsp), ld4(qhp)), mk(ld4(qsp.add(16)), ld4(qhp.add(16)))];
        let sc8 = |i: u32| ldu8(p.add(4 + i as usize));
        let (sc, mn) = if ib < 4 {
            (sc8(ib) & 63, sc8(ib + 4) & 63)
        } else {
            ((sc8(ib + 4) & 0xf) | ((sc8(ib - 4) >> 6) << 4), (sc8(ib + 4) >> 4) | ((sc8(ib) >> 6) << 4))
        };
        let s = ldf16(p) * sc as f32;
        Frag { a, s: [s, s], mn: ldf16(p.add(2)) * mn as f32 }
    }
}

#[inline(always)]
unsafe fn mma_k16(a0: u32, a1: u32, b: u32) -> [i32; 4] {
    let (d0, d1, d2, d3): (i32, i32, i32, i32);
    let z = 0i32;
    core::arch::asm!(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1}}}, {{{b0}}}, {{{z},{z},{z},{z}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        a0 = in(reg32) a0, a1 = in(reg32) a1, b0 = in(reg32) b, z = in(reg32) z,
        options(pure, nomem, nostack),
    );
    [d0, d1, d2, d3]
}

#[inline(always)]
unsafe fn smem_red() -> *mut f32 {
    let p: u64;
    core::arch::asm!(".shared .align 16 .b8 mmq_iq_smem[16384];", "cvta.shared.u64 {0}, mmq_iq_smem;", out(reg64) p);
    p as *mut f32
}

#[inline(always)]
unsafe fn mmq<T: MQ, const NT: usize>(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
    let lane = _thread_idx_x() as u32;
    let wy = _thread_idx_y() as u32;
    let (g, t) = (lane >> 2, lane & 3);
    let row0 = _block_idx_x() as u32 * 16;
    let nb = n_in / 256;
    let astride = (n_in / 32) as usize * 40;
    let rb = nb as usize * T::BYTES;
    let ra = if row0 + g < n_out { row0 + g } else { n_out - 1 };
    let rbn = if row0 + g + 8 < n_out { row0 + g + 8 } else { n_out - 1 };
    let pa = w.add(ra as usize * rb);
    let pb = w.add(rbn as usize * rb);
    let mut acc = [[0.0f32; 4]; NT];
    let mut kb = wy;
    while kb < nb {
        let sa = pa.add(kb as usize * T::BYTES);
        let sbp = pb.add(kb as usize * T::BYTES);
        let mut ib = 0u32;
        while ib < 8 {
            let fa = T::frag(sa, ib, t);
            let fb = T::frag(sbp, ib, t);
            let blk = (kb * 8 + ib) as usize;
            let mut tile = 0usize;
            while tile < NT {
                let tb = tile as u32 * 8 + g;
                let (mut b0, mut b1) = (0u32, 0u32);
                if tb < m {
                    let ab = act.add(tb as usize * astride + blk * 40);
                    b0 = aq(ab, t);
                    b1 = aq(ab, t + 4);
                }
                let c0t = tile as u32 * 8 + 2 * t;
                let (mut da0, mut da1) = (0.0f32, 0.0f32);
                let (mut as0, mut as1) = (0.0f32, 0.0f32);
                if c0t < m {
                    let ab = act.add(c0t as usize * astride + blk * 40);
                    da0 = ad(ab);
                    if T::HAS_MIN {
                        as0 = asum(ab) as f32;
                    }
                }
                if c0t + 1 < m {
                    let ab = act.add((c0t + 1) as usize * astride + blk * 40);
                    da1 = ad(ab);
                    if T::HAS_MIN {
                        as1 = asum(ab) as f32;
                    }
                }
                let lo = mma_k16(fa.a[0], fb.a[0], b0);
                let hi = mma_k16(fa.a[1], fb.a[1], b1);
                let r = &mut acc[tile];
                r[0] += da0 * (lo[0] as f32 * fa.s[0] + hi[0] as f32 * fa.s[1]);
                r[1] += da1 * (lo[1] as f32 * fa.s[0] + hi[1] as f32 * fa.s[1]);
                r[2] += da0 * (lo[2] as f32 * fb.s[0] + hi[2] as f32 * fb.s[1]);
                r[3] += da1 * (lo[3] as f32 * fb.s[0] + hi[3] as f32 * fb.s[1]);
                if T::HAS_MIN {
                    r[0] -= da0 * as0 * fa.mn;
                    r[1] -= da1 * as1 * fa.mn;
                    r[2] -= da0 * as0 * fb.mn;
                    r[3] -= da1 * as1 * fb.mn;
                }
                tile += 1;
            }
            ib += 1;
        }
        kb += 4;
    }
    // Reduce the 4 K-split warps: partials [wy][lane][NT * 4].
    let sm = smem_red();
    let base = ((wy * 32 + lane) as usize) * (NT * 4);
    let mut i = 0usize;
    while i < NT {
        let mut k = 0usize;
        while k < 4 {
            *sm.add(base + i * 4 + k) = acc[i][k];
            k += 1;
        }
        i += 1;
    }
    _syncthreads();
    let tid = wy * 32 + lane;
    let mut idx = tid;
    while idx < 16 * 8 * NT as u32 {
        let r = idx & 15;
        let tk = idx >> 4;
        let (tile, col) = (tk >> 3, tk & 7);
        let (gg, tt) = (r & 7, col >> 1);
        let slot = tile as usize * 4 + if r >= 8 { 2 } else { 0 } + (col & 1) as usize;
        let src = (gg * 4 + tt) as usize * (NT * 4) + slot;
        let v =
            *sm.add(src) + *sm.add(32 * NT * 4 + src) + *sm.add(2 * 32 * NT * 4 + src) + *sm.add(3 * 32 * NT * 4 + src);
        if tk < m && row0 + r < n_out {
            *y.add(tk as usize * n_out as usize + (row0 + r) as usize) = v;
        }
        idx += 128;
    }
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
