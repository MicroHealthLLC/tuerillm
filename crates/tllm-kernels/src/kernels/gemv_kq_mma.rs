//! Int8 tensor-core `Q4_K` / `Q6_K` x `ActQ8` GEMV for `2 <= m <= 32` rows (`gemv_{q4_k,q6_k}_mma_nt{1,2,4}_f32`, `sm_80+`).
//! `Q6_K` uses `m16n8k16` (one scale per 16 elements): two `mma`s per 32-element block, combined in int32.
//!
//! Why: the multi-row `dp4a` GEMVs (`gemv_kq_rows`, `gemv_kq_v2`) pay ~25 instructions per activation row per
//! 16 weight bytes (uncoalesced `ActQ8` loads, 8 `dp4a`, scalar scaling), so an `m`-row decode / verify step is
//! instruction-bound and costs ~`m * 6 ms` on top of the weight stream (RTX A6000, Ripple-65B FFN). With
//! `mma.m16n8k32.s8` one instruction dots a 16-row x 32-element weight slab with 8 tokens.
//!
//! Layout: a warp owns 16 consecutive weight rows (`row = 16 * warp + g` and `+ 8`, `g = lane >> 2`) and
//! streams their super-blocks; `NT` token tiles of 8 rows each (`NT * 8 >= m`). Lane `t = lane & 3` loads bytes
//! `[8t, 8t + 8)` of each 32-byte `qs` chunk of both of its rows (one 8-byte load). The `k` axis of the `k32`
//! `mma` is permuted so that those 8 bytes are `A[k = 4t..4t+3]` (word 0) and `A[k = 16+4t..16+4t+3]` (word 1):
//! the activation fragment is the matching `ActQ8` bytes `[8 + 8t, 8 + 8t + 8)` of the same 32-element block
//! (the permutation is applied to both operands, so the dot product is unchanged). Low nibbles of the chunk are
//! sub-block `2c`, high nibbles sub-block `2c + 1`; each sub-block is one `mma` per token tile. The int32 result
//! is folded into f32 accumulators per sub-block: `acc += dx * (d * sc * dot - dmin * mn * sum_x)`.
//!
//! No cross-lane reduction is needed: every output element is complete in the lane that holds it.
//! Row `r` of an `m`-row call is bit-identical to the same row in any other `m`-row call (token tiles are
//! independent and the K order is fixed).
//!
//! `x_act` is `[m][n_in / 32]` `ActQ8` blocks (40 B: f32 scale, i32 sum, 32 int8); `y` is `[m][n_out]`;
//! `n_in % 256 == 0`; `grid = (ceil(n_out / 16), 1, 1)`, `block = (128, 1, 1)`: the CTA's 4 warps split the K axis
//! (super-blocks `w, w + 4, ...`) of the same 16 rows and reduce through shared memory.

#![allow(unconditional_panic)]

use super::{ld_nc_f16_as_f32, ld_nc_f32, ld_nc_u32, ld_nc_v4_u32, ld_u32_b2_nc, smem_f32};
use core::arch::nvptx::*;

macro_rules! unr {
    ($i:ident < $lim:expr => $body:block) => {
        unr!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

#[inline(always)]
unsafe fn ld_v2(p: *const u8) -> [u32; 2] {
    let (a, b): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.u32 {{{a}, {b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, p = in(reg64) p,
        options(readonly, nostack),
    );
    [a, b]
}

/// `D = A · B` (`m16n8k32`, s8 x s8 -> s32, zero accumulator).
#[inline(always)]
unsafe fn mma_s8(a: [u32; 4], b: [u32; 2]) -> [i32; 4] {
    let (d0, d1, d2, d3): (i32, i32, i32, i32);
    let z = 0i32;
    core::arch::asm!(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{z},{z},{z},{z}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b[0], b1 = in(reg32) b[1],
        z = in(reg32) z,
        options(pure, nomem, nostack),
    );
    [d0, d1, d2, d3]
}

#[inline(always)]
unsafe fn f16x2(pair: u32) -> (f32, f32) {
    super::f16x2_to_f32x2(pair)
}

/// Byte `i` (0..12) of the 12-byte packed `Q4_K` scale field.
#[inline(always)]
fn sc_byte(sc: &[u32; 3], i: usize) -> u32 {
    (sc[i >> 2] >> ((i & 3) * 8)) & 0xff
}

/// `(scale, min)` of sub-block `j` (0..8): `get_scale_min_k4`.
#[inline(always)]
fn scale_min(sc: &[u32; 3], j: usize) -> (u32, u32) {
    if j < 4 {
        (sc_byte(sc, j) & 63, sc_byte(sc, j + 4) & 63)
    } else {
        (
            (sc_byte(sc, j + 4) & 0x0f) | ((sc_byte(sc, j - 4) >> 6) << 4),
            (sc_byte(sc, j + 4) >> 4) | ((sc_byte(sc, j) >> 6) << 4),
        )
    }
}

/// One super-block of the two rows a lane serves.
#[derive(Clone, Copy)]
pub(super) struct Sb {
    pub(super) hdr0: [u32; 4], // d|dmin, scales[0..12] of row g
    pub(super) hdr1: [u32; 4], // ... of row g + 8
    pub(super) q0: [[u32; 2]; 4],
    pub(super) q1: [[u32; 2]; 4],
}

#[inline(always)]
pub(super) unsafe fn load_sb(w0: *const u8, w1: *const u8, sb: usize, t: usize) -> Sb {
    let p0 = w0.add(sb * 144);
    let p1 = w1.add(sb * 144);
    let hdr0 = ld_nc_v4_u32(p0);
    let hdr1 = ld_nc_v4_u32(p1);
    let q0 = [
        ld_v2(p0.add(16 + 8 * t)),
        ld_v2(p0.add(16 + 32 + 8 * t)),
        ld_v2(p0.add(16 + 64 + 8 * t)),
        ld_v2(p0.add(16 + 96 + 8 * t)),
    ];
    let q1 = [
        ld_v2(p1.add(16 + 8 * t)),
        ld_v2(p1.add(16 + 32 + 8 * t)),
        ld_v2(p1.add(16 + 64 + 8 * t)),
        ld_v2(p1.add(16 + 96 + 8 * t)),
    ];
    Sb { hdr0, hdr1, q0, q1 }
}

#[inline(always)]
unsafe fn q4_k_mma<const NT: usize, const RP: bool>(
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    let tid = _thread_idx_x() as u32;
    let lane = tid & 31;
    let g = (lane >> 2) as usize;
    let t = (lane & 3) as usize;
    let wp = (tid >> 5) as usize;
    let row_base = _block_idx_x() as u32 * 16;
    let (sb0, stp) = (wp, 4usize);
    if row_base >= n_out {
        return;
    }
    let last = n_out - 1;
    let r0 = (row_base + g as u32).min(last);
    let r1 = (row_base + g as u32 + 8).min(last);
    let nsb = (n_in >> 8) as usize;
    let rb = nsb * 144;
    let w0 = w.add(r0 as usize * rb);
    let w1 = w.add(r1 as usize * rb);
    let xstride = (n_in as usize >> 5) * 40;
    let mlast = m - 1;
    let sbase = (n_in as usize >> 5) * NT * 256;
    // Per token tile: B-fragment row (`8j + g`) and the two epilogue tokens (`8j + 2t`, `8j + 2t + 1`).
    let mut xb = [x_act; NT];
    let mut xe0 = [x_act; NT];
    let mut xe1 = [x_act; NT];
    unr!(j < NT => {
        xb[j] = x_act.add((((8 * j + g) as u32).min(mlast)) as usize * xstride);
        xe0[j] = x_act.add((((8 * j + 2 * t) as u32).min(mlast)) as usize * xstride);
        xe1[j] = x_act.add((((8 * j + 2 * t + 1) as u32).min(mlast)) as usize * xstride);
    });
    let mut acc = [[0.0f32; 4]; NT];
    let mut cur = load_sb(w0, w1, sb0.min(nsb - 1), t);
    let mut sb = sb0;
    // The activation fragments of sub-block `s + 1` are loaded while sub-block `s` is consumed (the loads are
    // volatile asm, so program order is issue order): without this every sub-block pays one full L2 round trip.
    let ldx = |sb: usize, sub: usize| -> ([[u32; 2]; NT], [[u32; 2]; NT], [[u32; 2]; NT]) {
        let blk = (sb * 8 + sub) * 40;
        let mut bq = [[0u32; 2]; NT];
        let mut eq0 = [[0u32; 2]; NT];
        let mut eq1 = [[0u32; 2]; NT];
        if RP {
            let bi = sb * 8 + sub;
            unr!(j < NT => {
                bq[j] = ld_v2(x_act.add((bi * NT + j) * 256 + lane as usize * 8));
                let e = ld_nc_v4_u32(x_act.add(sbase + (bi * NT + j) * 64 + 16 * t));
                eq0[j] = [e[0], e[1]];
                eq1[j] = [e[2], e[3]];
            });
        } else {
            unr!(j < NT => {
                bq[j] = ld_v2(xb[j].add(blk + 8 + 8 * t));
                eq0[j] = ld_v2(xe0[j].add(blk));
                eq1[j] = ld_v2(xe1[j].add(blk));
            });
        }
        (bq, eq0, eq1)
    };
    let mut xc = ldx(sb0.min(nsb - 1), 0);
    while sb < nsb {
        let nxt = if sb + stp < nsb { load_sb(w0, w1, sb + stp, t) } else { cur };
        let (d0, dmin0) = f16x2(cur.hdr0[0]);
        let (d1, dmin1) = f16x2(cur.hdr1[0]);
        let s0 = [cur.hdr0[1], cur.hdr0[2], cur.hdr0[3]];
        let s1 = [cur.hdr1[1], cur.hdr1[2], cur.hdr1[3]];
        unr!(c < 4 => {
            unr!(hi < 2 => {
                let sub = 2 * c + hi;
                let sh = 4 * hi as u32;
                let a = [
                    (cur.q0[c][0] >> sh) & 0x0f0f_0f0f,
                    (cur.q1[c][0] >> sh) & 0x0f0f_0f0f,
                    (cur.q0[c][1] >> sh) & 0x0f0f_0f0f,
                    (cur.q1[c][1] >> sh) & 0x0f0f_0f0f,
                ];
                let (sc0, mn0) = scale_min(&s0, sub);
                let (sc1, mn1) = scale_min(&s1, sub);
                let (dsc0, dmn0) = (d0 * sc0 as f32, dmin0 * mn0 as f32);
                let (dsc1, dmn1) = (d1 * sc1 as f32, dmin1 * mn1 as f32);
                let (bq, eq0, eq1) = xc;
                xc = if sub < 7 {
                    ldx(sb, sub + 1)
                } else if sb + stp < nsb {
                    ldx(sb + stp, 0)
                } else {
                    xc
                };
                unr!(j < NT => {
                    let (b, ea, eb) = (bq[j], eq0[j], eq1[j]);
                    let ci = mma_s8(a, b);
                    let (dxa, sqa) = (f32::from_bits(ea[0]), ea[1] as i32 as f32);
                    let (dxb, sqb) = (f32::from_bits(eb[0]), eb[1] as i32 as f32);
                    acc[j][0] += dxa * (dsc0 * ci[0] as f32 - dmn0 * sqa);
                    acc[j][1] += dxb * (dsc0 * ci[1] as f32 - dmn0 * sqb);
                    acc[j][2] += dxa * (dsc1 * ci[2] as f32 - dmn1 * sqa);
                    acc[j][3] += dxb * (dsc1 * ci[3] as f32 - dmn1 * sqb);
                });
            });
        });
        cur = nxt;
        sb += stp;
    }
    // Split-K across the CTA's 4 warps: warps 1..3 park their partials in shared memory, warp 0 sums and stores.
    let red = smem_f32();
    if wp > 0 {
        unr!(j < NT => {
            unr!(e < 4 => {
                *red.add((((wp - 1) * NT + j) * 4 + e) * 32 + lane as usize) = acc[j][e];
            });
        });
    }
    _syncthreads();
    if wp > 0 {
        return;
    }
    unr!(j < NT => {
        unr!(e < 4 => {
            let mut v = acc[j][e];
            let mut q = 0usize;
            while q < 3 {
                v += *red.add(((q * NT + j) * 4 + e) * 32 + lane as usize);
                q += 1;
            }
            acc[j][e] = v;
        });
    });
    let row_a = row_base + g as u32;
    let row_b = row_a + 8;
    unr!(j < NT => {
        let ta = (8 * j + 2 * t) as u32;
        let tb = ta + 1;
        if ta < m {
            if row_a < n_out {
                *y.add(ta as usize * n_out as usize + row_a as usize) = acc[j][0];
            }
            if row_b < n_out {
                *y.add(ta as usize * n_out as usize + row_b as usize) = acc[j][2];
            }
        }
        if tb < m {
            if row_a < n_out {
                *y.add(tb as usize * n_out as usize + row_a as usize) = acc[j][1];
            }
            if row_b < n_out {
                *y.add(tb as usize * n_out as usize + row_b as usize) = acc[j][3];
            }
        }
    });
}

/// `D = A · B` (`m16n8k16`, s8 x s8 -> s32, zero accumulator).
#[inline(always)]
unsafe fn mma_s8_k16(a: [u32; 2], b: u32) -> [i32; 4] {
    let (d0, d1, d2, d3): (i32, i32, i32, i32);
    let z = 0i32;
    core::arch::asm!(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1}}}, {{{b0}}}, {{{z},{z},{z},{z}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1],
        b0 = in(reg32) b,
        z = in(reg32) z,
        options(pure, nomem, nostack),
    );
    [d0, d1, d2, d3]
}

/// Four signed 6-bit weights `(ql_nibble | 2-bit << 4) - 32` (one per byte) for element group `g` (0..4).
#[inline(always)]
fn q6_w4(ql: u32, qh: u32, g: usize) -> u32 {
    let nib = if g < 2 { ql & 0x0f0f_0f0f } else { (ql >> 4) & 0x0f0f_0f0f };
    let hi = ((qh >> (2 * g)) & 0x0303_0303) << 4;
    let v = nib | hi;
    ((v | 0x8080_8080).wrapping_sub(0x2020_2020)) ^ 0x8080_8080
}

/// Signed scale byte `i` (0..16) of the packed `Q6_K` scale array.
#[inline(always)]
fn q6_sc(sc: &[u32; 4], i: usize) -> i32 {
    ((sc[i >> 2] >> ((i & 3) * 8)) & 0xff) as u8 as i8 as i32
}

/// One super-block (210 B, 2-byte aligned) slice of one row for lane `t`.
#[derive(Clone, Copy)]
struct Sb6 {
    ql: [[u32; 4]; 2], // [half n][j]: bytes n*64 + 16j + 4t
    qh: [[u32; 2]; 2], // [half n][h]: bytes 128 + n*32 + 16h + 4t
    sc: [u32; 4],
    d: f32,
}

#[inline(always)]
unsafe fn load_sb6(w: *const u8, sb: usize, t: usize) -> Sb6 {
    let p = w.add(sb * 210);
    let ql = [
        [
            ld_u32_b2_nc(p.add(4 * t)),
            ld_u32_b2_nc(p.add(16 + 4 * t)),
            ld_u32_b2_nc(p.add(32 + 4 * t)),
            ld_u32_b2_nc(p.add(48 + 4 * t)),
        ],
        [
            ld_u32_b2_nc(p.add(64 + 4 * t)),
            ld_u32_b2_nc(p.add(80 + 4 * t)),
            ld_u32_b2_nc(p.add(96 + 4 * t)),
            ld_u32_b2_nc(p.add(112 + 4 * t)),
        ],
    ];
    let qh = [
        [ld_u32_b2_nc(p.add(128 + 4 * t)), ld_u32_b2_nc(p.add(144 + 4 * t))],
        [ld_u32_b2_nc(p.add(160 + 4 * t)), ld_u32_b2_nc(p.add(176 + 4 * t))],
    ];
    let sc = [ld_u32_b2_nc(p.add(192)), ld_u32_b2_nc(p.add(196)), ld_u32_b2_nc(p.add(200)), ld_u32_b2_nc(p.add(204))];
    Sb6 { ql, qh, sc, d: ld_nc_f16_as_f32(p.add(208)) }
}

#[inline(always)]
unsafe fn q6_k_mma<const NT: usize, const RP: bool>(
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    let tid = _thread_idx_x() as u32;
    let lane = tid & 31;
    let g = (lane >> 2) as usize;
    let t = (lane & 3) as usize;
    let wp = (tid >> 5) as usize;
    let row_base = _block_idx_x() as u32 * 16;
    let (sb0, stp) = (wp, 4usize);
    if row_base >= n_out {
        return;
    }
    let last = n_out - 1;
    let r0 = (row_base + g as u32).min(last);
    let r1 = (row_base + g as u32 + 8).min(last);
    let nsb = (n_in >> 8) as usize;
    let rb = nsb * 210;
    let w0 = w.add(r0 as usize * rb);
    let w1 = w.add(r1 as usize * rb);
    let xstride = (n_in as usize >> 5) * 40;
    let mlast = m - 1;
    let sbase = (n_in as usize >> 5) * NT * 256;
    let mut xb = [x_act; NT];
    let mut xe0 = [x_act; NT];
    let mut xe1 = [x_act; NT];
    unr!(j < NT => {
        xb[j] = x_act.add((((8 * j + g) as u32).min(mlast)) as usize * xstride);
        xe0[j] = x_act.add((((8 * j + 2 * t) as u32).min(mlast)) as usize * xstride);
        xe1[j] = x_act.add((((8 * j + 2 * t + 1) as u32).min(mlast)) as usize * xstride);
    });
    let mut acc = [[0.0f32; 4]; NT];
    let c0 = sb0.min(nsb - 1);
    let mut cur = (load_sb6(w0, c0, t), load_sb6(w1, c0, t));
    let mut sb = sb0;
    // Activation fragments of step `s + 1` are loaded while step `s` is consumed (see `q4_k_mma`).
    let ldx = |sb: usize, st: usize| -> ([[u32; 2]; NT], [[f32; 2]; NT]) {
        let blk = (sb * 8 + st) * 40;
        let mut bq = [[0u32; 2]; NT];
        let mut dq = [[0.0f32; 2]; NT];
        if RP {
            let bi = sb * 8 + st;
            unr!(j < NT => {
                bq[j] = ld_v2(x_act.add((bi * NT + j) * 256 + lane as usize * 8));
                let e = ld_nc_v4_u32(x_act.add(sbase + (bi * NT + j) * 64 + 16 * t));
                dq[j] = [f32::from_bits(e[0]), f32::from_bits(e[2])];
            });
        } else {
            unr!(j < NT => {
                bq[j] = [ld_nc_u32(xb[j].add(blk + 8 + 4 * t)), ld_nc_u32(xb[j].add(blk + 24 + 4 * t))];
                dq[j] = [ld_nc_f32(xe0[j].add(blk)), ld_nc_f32(xe1[j].add(blk))];
            });
        }
        (bq, dq)
    };
    let mut xc = ldx(c0, 0);
    while sb < nsb {
        let nxt = if sb + stp < nsb { (load_sb6(w0, sb + stp, t), load_sb6(w1, sb + stp, t)) } else { cur };
        let (s0, s1) = cur;
        unr!(n < 2 => {
            unr!(gg < 4 => {
                let st = 4 * n + gg;
                let jq = 2 * (gg & 1);
                // A fragments of both k16 halves (h = 0 / 1) for both rows.
                let a00 = q6_w4(s0.ql[n][jq], s0.qh[n][0], gg);
                let a01 = q6_w4(s1.ql[n][jq], s1.qh[n][0], gg);
                let a10 = q6_w4(s0.ql[n][jq + 1], s0.qh[n][1], gg);
                let a11 = q6_w4(s1.ql[n][jq + 1], s1.qh[n][1], gg);
                let sc00 = q6_sc(&s0.sc, 8 * n + 2 * gg);
                let sc01 = q6_sc(&s0.sc, 8 * n + 2 * gg + 1);
                let sc10 = q6_sc(&s1.sc, 8 * n + 2 * gg);
                let sc11 = q6_sc(&s1.sc, 8 * n + 2 * gg + 1);
                let (bq, dq) = xc;
                xc = if st < 7 {
                    ldx(sb, st + 1)
                } else if sb + stp < nsb {
                    ldx(sb + stp, 0)
                } else {
                    xc
                };
                unr!(j < NT => {
                    let (b0, b1) = (bq[j][0], bq[j][1]);
                    let (dxa, dxb) = (dq[j][0], dq[j][1]);
                    let c0 = mma_s8_k16([a00, a01], b0);
                    let c1 = mma_s8_k16([a10, a11], b1);
                    let i0 = sc00 * c0[0] + sc01 * c1[0];
                    let i1 = sc00 * c0[1] + sc01 * c1[1];
                    let i2 = sc10 * c0[2] + sc11 * c1[2];
                    let i3 = sc10 * c0[3] + sc11 * c1[3];
                    acc[j][0] += s0.d * dxa * i0 as f32;
                    acc[j][1] += s0.d * dxb * i1 as f32;
                    acc[j][2] += s1.d * dxa * i2 as f32;
                    acc[j][3] += s1.d * dxb * i3 as f32;
                });
            });
        });
        cur = nxt;
        sb += stp;
    }
    // Split-K across the CTA's 4 warps: warps 1..3 park their partials in shared memory, warp 0 sums and stores.
    let red = smem_f32();
    if wp > 0 {
        unr!(j < NT => {
            unr!(e < 4 => {
                *red.add((((wp - 1) * NT + j) * 4 + e) * 32 + lane as usize) = acc[j][e];
            });
        });
    }
    _syncthreads();
    if wp > 0 {
        return;
    }
    unr!(j < NT => {
        unr!(e < 4 => {
            let mut v = acc[j][e];
            let mut q = 0usize;
            while q < 3 {
                v += *red.add(((q * NT + j) * 4 + e) * 32 + lane as usize);
                q += 1;
            }
            acc[j][e] = v;
        });
    });
    let row_a = row_base + g as u32;
    let row_b = row_a + 8;
    unr!(j < NT => {
        let ta = (8 * j + 2 * t) as u32;
        let tb = ta + 1;
        if ta < m {
            if row_a < n_out {
                *y.add(ta as usize * n_out as usize + row_a as usize) = acc[j][0];
            }
            if row_b < n_out {
                *y.add(ta as usize * n_out as usize + row_b as usize) = acc[j][2];
            }
        }
        if tb < m {
            if row_a < n_out {
                *y.add(tb as usize * n_out as usize + row_a as usize) = acc[j][1];
            }
            if row_b < n_out {
                *y.add(tb as usize * n_out as usize + row_b as usize) = acc[j][3];
            }
        }
    });
}

macro_rules! mma_entry {
    ($name:ident, $imp:ident, $nt:literal, $rt:literal) => {
        /// `Q4_K x ActQ8` int8 tensor-core GEMV for up to
        #[doc = concat!(stringify!($nt), " token tiles of 8 rows (see module docs).")]
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            $imp::<$nt, $rt>(y, w, x_act, m, n_in, n_out)
        }
    };
}

mma_entry!(gemv_q4_k_mma_nt1_f32, q4_k_mma, 1, false);
mma_entry!(gemv_q4_k_mma_nt2_f32, q4_k_mma, 2, false);
mma_entry!(gemv_q4_k_mma_nt4_f32, q4_k_mma, 4, false);
mma_entry!(gemv_q6_k_mma_nt1_f32, q6_k_mma, 1, false);
mma_entry!(gemv_q6_k_mma_nt2_f32, q6_k_mma, 2, false);
mma_entry!(gemv_q6_k_mma_nt4_f32, q6_k_mma, 4, false);
// `_rp`: `x_act` is the fragment-ordered copy made by `actq8_repack_mma_f32` (see its docs).
mma_entry!(gemv_q4_k_mma_rp_nt2_f32, q4_k_mma, 2, true);
mma_entry!(gemv_q4_k_mma_rp_nt4_f32, q4_k_mma, 4, true);
mma_entry!(gemv_q6_k_mma_rp_nt2_f32, q6_k_mma, 2, true);
mma_entry!(gemv_q6_k_mma_rp_nt4_f32, q6_k_mma, 4, true);

/// Re-lays out `m` `ActQ8` rows (`[m][nblk]` x 40 B) as the fragment-ordered buffer the `_rp` GEMVs read, for
/// `nt` token tiles of 8 (tokens `>= m` become zero blocks). Per `(block, tile)`: a 256 B `qs` slab (token `g`
/// at `32 g`, lane chunk `t` at `+ 8 t`; `mode 0` = `Q4_K` chunk `qs[8t..8t+8)`, `mode 1` = `Q6_K` chunk
/// `qs[4t..4t+4) ++ qs[16+4t..16+4t+4)`) so one warp load covers 256 contiguous bytes, followed (after all
/// `qs` slabs, at byte `nblk * nt * 256`) by a 64 B `{dx, sumq}` x 8 tokens slab.
/// Launch `grid = ceil(nblk * nt * 32 / 128)`, `block = 128`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn actq8_repack_mma_f32(
    dst: *mut u8,
    src: *const u8,
    m: u32,
    nblk: u32,
    nt: u32,
    mode: u32,
) {
    let i = super::gid();
    let total = nblk * nt * 32;
    if i >= total {
        return;
    }
    let t = (i & 3) as usize;
    let g = ((i >> 2) & 7) as usize;
    let bt = i >> 5;
    // `nt` is a power of two (2 or 4): no division, which would drag in a panic call.
    let tile = (bt & (nt - 1)) as usize;
    let blk = (bt >> nt.trailing_zeros()) as usize;
    let tok = tile * 8 + g;
    let qd = dst.add((bt as usize) * 256 + g * 32 + t * 8) as *mut u32;
    let (mut w0, mut w1, mut dx, mut sq) = (0u32, 0u32, 0u32, 0u32);
    if (tok as u32) < m {
        let b = src.add((tok * nblk as usize + blk) * 40);
        let q = b.add(8) as *const u32;
        if mode == 0 {
            w0 = *q.add(2 * t);
            w1 = *q.add(2 * t + 1);
        } else {
            w0 = *q.add(t);
            w1 = *q.add(4 + t);
        }
        dx = *(b as *const u32);
        sq = *(b as *const u32).add(1);
    }
    *qd = w0;
    *qd.add(1) = w1;
    if t == 0 {
        let sd = dst.add(nblk as usize * nt as usize * 256 + bt as usize * 64 + g * 8) as *mut u32;
        *sd = dx;
        *sd.add(1) = sq;
    }
}
