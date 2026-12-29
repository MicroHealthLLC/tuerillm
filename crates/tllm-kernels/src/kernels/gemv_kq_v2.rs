//! Bandwidth-oriented `Q4_K` / `Q6_K` x `ActQ8` `dp4a` GEMV for `1 <= m <= 16` (`gemv_{q4_k,q6_k}_v2_m{1,4,8,16}_f32`).
//!
//! Why: `gemv_q4_k_dp4a_f32` and `gemv_kq_rows` dot one 32-element sub-block per 8 lanes with a 4-byte weight
//! load per lane and an 8-lane shuffle reduction per sub-block. Every `asm!` load is `volatile`, so the compiler
//! cannot hoist the next iteration's loads above that shuffle chain: each warp keeps exactly one 128 B request in
//! flight and the decode GEMV streams weights at ~330 GB/s on an RTX A6000 (768 GB/s peak).
//!
//! This version follows the llama.cpp `mul_mat_vec_q` structure (one warp per output row, `block = (32, 4, 1)`,
//! no shared memory) but issues the loads for two super-blocks before any arithmetic, uses 16-byte weight loads
//! for `Q4_K` (the 144 B super-block keeps every `qs` quarter 16-byte aligned), accumulates per lane with NO
//! cross-lane traffic inside the K loop, and reduces once at the end (5 shuffles per output row).
//!
//! Lane mapping for `Q4_K`: 8 lanes per super-block (4 super-blocks per warp pass). Lane piece `p = lane & 7`
//! owns bytes `[16 * (p & 1), +16)` of qs chunk `c = p >> 1`: the low nibbles are elements `16h..16h+16` of
//! sub-block `2c`, the high nibbles the same elements of sub-block `2c + 1`.
//!
//! Row `r` of an `m`-row call uses exactly the arithmetic of the `m = 1` call (same per-lane order, same final
//! reduction), so the result is bit-identical row by row for any `M` (DFlash2 verify == plain decode).
//!
//! `x_act` is `[m][n_in / 32]` `ActQ8` blocks (40 B: f32 scale, i32 sum, 32 int8); `y` is `[m][n_out]`;
//! `n_in % 256 == 0`; `grid = (ceil(n_out / 4), 1, 1)`, `block = (32, 4, 1)`.

#![allow(unconditional_panic)]

use super::{
    dp4a_s32, f16x2_to_f32x2, ld_nc_f16_as_f32, ld_nc_f32, ld_nc_i32, ld_nc_u32, ld_nc_v4_u32, ld_u32_b2_nc,
    warp_sum_f32,
};
use core::arch::nvptx::*;

macro_rules! v2_unroll {
    ($i:ident < $lim:expr => $body:block) => {
        v2_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

/// One lane's slice of a `Q4_K` super-block, loaded ahead of its arithmetic.
#[derive(Clone, Copy)]
struct Q4kPiece {
    q: [u32; 4],
    dm: u32,
    sc: [u32; 3],
}

#[inline(always)]
unsafe fn q4k_load(wsb: *const u8, c: usize, h: usize) -> Q4kPiece {
    let dm = ld_nc_u32(wsb);
    let sc = [ld_nc_u32(wsb.add(4)), ld_nc_u32(wsb.add(8)), ld_nc_u32(wsb.add(12))];
    let q = ld_nc_v4_u32(wsb.add(16 + c * 32 + h * 16));
    Q4kPiece { q, dm, sc }
}

/// Byte `i` (0..12) of the 12-byte packed `Q4_K` scale field held in three registers.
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

#[inline(always)]
unsafe fn q4k_accum<const M: usize>(
    acc: &mut [f32; M],
    p: &Q4kPiece,
    x_act: *const u8,
    m: u32,
    row_stride: usize,
    sb: usize,
    c: usize,
    h: usize,
) {
    let (d, dmin) = f16x2_to_f32x2(p.dm);
    let (sc_lo, mn_lo) = scale_min(&p.sc, 2 * c);
    let (sc_hi, mn_hi) = scale_min(&p.sc, 2 * c + 1);
    let ds_lo = d * sc_lo as f32;
    let ds_hi = d * sc_hi as f32;
    // The per-sub-block minimum term is shared by both lanes of a pair (h = 0 / 1): only h == 0 adds it.
    let dm_lo = if h == 0 { dmin * mn_lo as f32 } else { 0.0 };
    let dm_hi = if h == 0 { dmin * mn_hi as f32 } else { 0.0 };
    let blk_lo = sb * 8 + 2 * c;
    let q = p.q;
    let lo = [q[0] & 0x0f0f_0f0f, q[1] & 0x0f0f_0f0f, q[2] & 0x0f0f_0f0f, q[3] & 0x0f0f_0f0f];
    let hi =
        [(q[0] >> 4) & 0x0f0f_0f0f, (q[1] >> 4) & 0x0f0f_0f0f, (q[2] >> 4) & 0x0f0f_0f0f, (q[3] >> 4) & 0x0f0f_0f0f];
    v2_unroll!(r < M => {
        if (r as u32) < m {
            let xl = x_act.add(r * row_stride + blk_lo * 40);
            let xh = xl.add(40);
            let xo = 8 + h * 16;
            let xl0 = ld_nc_u32(xl.add(xo));
            let xl1 = ld_nc_u32(xl.add(xo + 4));
            let xl2 = ld_nc_u32(xl.add(xo + 8));
            let xl3 = ld_nc_u32(xl.add(xo + 12));
            let xh0 = ld_nc_u32(xh.add(xo));
            let xh1 = ld_nc_u32(xh.add(xo + 4));
            let xh2 = ld_nc_u32(xh.add(xo + 8));
            let xh3 = ld_nc_u32(xh.add(xo + 12));
            let dxl = ld_nc_f32(xl);
            let dxh = ld_nc_f32(xh);
            let sql = ld_nc_i32(xl.add(4));
            let sqh = ld_nc_i32(xh.add(4));
            let dpl = dp4a_s32(lo[3], xl3, dp4a_s32(lo[2], xl2, dp4a_s32(lo[1], xl1, dp4a_s32(lo[0], xl0, 0))));
            let dph = dp4a_s32(hi[3], xh3, dp4a_s32(hi[2], xh2, dp4a_s32(hi[1], xh1, dp4a_s32(hi[0], xh0, 0))));
            acc[r] += dxl * (ds_lo * dpl as f32 - dm_lo * sql as f32) + dxh * (ds_hi * dph as f32 - dm_hi * sqh as f32);
        }
    });
}

#[inline(always)]
unsafe fn q4_k_v2<const M: usize>(y: *mut f32, w: *const u8, x_act: *const u8, m: u32, n_in: u32, n_out: u32) {
    let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
    if o >= n_out {
        return;
    }
    let lane = _thread_idx_x() as u32;
    let slot = (lane >> 3) as usize;
    let pc = (lane & 7) as usize;
    let c = pc >> 1;
    let h = pc & 1;
    let nsb = (n_in >> 8) as usize;
    let row_stride = (n_in as usize >> 5) * 40;
    let wrow = w.add(o as usize * nsb * 144);
    let mut acc = [0.0f32; M];
    let mut sb = slot;
    while sb + 4 < nsb {
        // Both loads are issued before either block's arithmetic.
        let a = q4k_load(wrow.add(sb * 144), c, h);
        let b = q4k_load(wrow.add((sb + 4) * 144), c, h);
        q4k_accum::<M>(&mut acc, &a, x_act, m, row_stride, sb, c, h);
        q4k_accum::<M>(&mut acc, &b, x_act, m, row_stride, sb + 4, c, h);
        sb += 8;
    }
    while sb < nsb {
        let a = q4k_load(wrow.add(sb * 144), c, h);
        q4k_accum::<M>(&mut acc, &a, x_act, m, row_stride, sb, c, h);
        sb += 4;
    }
    v2_unroll!(r < M => {
        if (r as u32) < m {
            let tot = warp_sum_f32(acc[r]);
            if lane == 0 {
                *y.add(r * n_out as usize + o as usize) = tot;
            }
        }
    });
}

/// One lane's slice of a `Q6_K` super-block (`l0 = 4 * (lane & 7)` within each 32-element group).
#[derive(Clone, Copy)]
struct Q6kPiece {
    ql: [u32; 4],
    qh: [u32; 2],
    sc: [u32; 4],
    d: f32,
}

#[inline(always)]
unsafe fn q6k_load(wsb: *const u8, l0: usize) -> Q6kPiece {
    // ql[128] @ 0, qh[64] @ 128, scales[16] @ 192 (i8), d @ 208; the 210 B block is only 2-byte aligned.
    let ql = [
        ld_u32_b2_nc(wsb.add(l0)),
        ld_u32_b2_nc(wsb.add(32 + l0)),
        ld_u32_b2_nc(wsb.add(64 + l0)),
        ld_u32_b2_nc(wsb.add(96 + l0)),
    ];
    let qh = [ld_u32_b2_nc(wsb.add(128 + l0)), ld_u32_b2_nc(wsb.add(160 + l0))];
    let sc = [
        ld_u32_b2_nc(wsb.add(192)),
        ld_u32_b2_nc(wsb.add(196)),
        ld_u32_b2_nc(wsb.add(200)),
        ld_u32_b2_nc(wsb.add(204)),
    ];
    let d = ld_nc_f16_as_f32(wsb.add(208));
    Q6kPiece { ql, qh, sc, d }
}

/// Signed scale byte `i` (0..16) of the packed `Q6_K` scale array.
#[inline(always)]
fn q6_sc(sc: &[u32; 4], i: usize) -> i32 {
    ((sc[i >> 2] >> ((i & 3) * 8)) & 0xff) as u8 as i8 as i32
}

/// Four signed 6-bit weights `(ql_nibble | 2-bit << 4) - 32` for element group `g` (0..4) of one half.
#[inline(always)]
fn q6_w4(ql: u32, qh: u32, g: usize) -> u32 {
    let nib = if g < 2 { ql & 0x0f0f_0f0f } else { (ql >> 4) & 0x0f0f_0f0f };
    let hi = ((qh >> (2 * g)) & 0x0303_0303) << 4;
    // Per-byte `v - 32` (v in 0..64) without cross-byte borrows: `((v | 0x80) - 0x20) ^ 0x80`.
    let v = nib | hi;
    ((v | 0x8080_8080).wrapping_sub(0x2020_2020)) ^ 0x8080_8080
}

#[inline(always)]
unsafe fn q6k_accum<const M: usize>(
    acc: &mut [f32; M],
    p: &Q6kPiece,
    x_act: *const u8,
    m: u32,
    row_stride: usize,
    sb: usize,
    lh: usize,
    l0: usize,
) {
    let d = p.d;
    // Sub-block (n, g) = 32-block `sb * 8 + 4n + g`; its scale index is `8n + 2g + lh` (`lh` = l0 >= 16).
    let mut w4 = [0u32; 8];
    let mut sc = [0i32; 8];
    let mut n = 0usize;
    while n < 2 {
        let mut g = 0usize;
        while g < 4 {
            let ql = p.ql[2 * n + (g & 1)];
            w4[4 * n + g] = q6_w4(ql, p.qh[n], g);
            sc[4 * n + g] = q6_sc(&p.sc, 8 * n + 2 * g + lh);
            g += 1;
        }
        n += 1;
    }
    v2_unroll!(r < M => {
        if (r as u32) < m {
            let xb = x_act.add(r * row_stride + sb * 8 * 40);
            let mut t = 0.0f32;
            let mut k = 0usize;
            while k < 8 {
                let xk = xb.add(k * 40);
                let dp = dp4a_s32(w4[k], ld_nc_u32(xk.add(8 + l0)), 0);
                t += ld_nc_f32(xk) * (dp * sc[k]) as f32;
                k += 1;
            }
            acc[r] += d * t;
        }
    });
}

#[inline(always)]
unsafe fn q6_k_v2<const M: usize>(y: *mut f32, w: *const u8, x_act: *const u8, m: u32, n_in: u32, n_out: u32) {
    let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
    if o >= n_out {
        return;
    }
    let lane = _thread_idx_x() as u32;
    let slot = (lane >> 3) as usize;
    let pc = (lane & 7) as usize;
    let l0 = pc * 4;
    let lh = pc >> 2;
    let nsb = (n_in >> 8) as usize;
    let row_stride = (n_in as usize >> 5) * 40;
    let wrow = w.add(o as usize * nsb * 210);
    let mut acc = [0.0f32; M];
    let mut sb = slot;
    while sb + 4 < nsb {
        let a = q6k_load(wrow.add(sb * 210), l0);
        let b = q6k_load(wrow.add((sb + 4) * 210), l0);
        q6k_accum::<M>(&mut acc, &a, x_act, m, row_stride, sb, lh, l0);
        q6k_accum::<M>(&mut acc, &b, x_act, m, row_stride, sb + 4, lh, l0);
        sb += 8;
    }
    while sb < nsb {
        let a = q6k_load(wrow.add(sb * 210), l0);
        q6k_accum::<M>(&mut acc, &a, x_act, m, row_stride, sb, lh, l0);
        sb += 4;
    }
    v2_unroll!(r < M => {
        if (r as u32) < m {
            let tot = warp_sum_f32(acc[r]);
            if lane == 0 {
                *y.add(r * n_out as usize + o as usize) = tot;
            }
        }
    });
}

macro_rules! v2_entry {
    ($name:ident, $imp:ident, $m:literal) => {
        /// Bandwidth-oriented `K-quant x ActQ8` `dp4a` GEMV for up to
        #[doc = concat!(stringify!($m), " activation rows (see module docs).")]
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            $imp::<$m>(y, w, x_act, m, n_in, n_out)
        }
    };
}

v2_entry!(gemv_q4_k_v2_m1_f32, q4_k_v2, 1);
v2_entry!(gemv_q4_k_v2_m4_f32, q4_k_v2, 4);
v2_entry!(gemv_q4_k_v2_m8_f32, q4_k_v2, 8);
v2_entry!(gemv_q4_k_v2_m16_f32, q4_k_v2, 16);
v2_entry!(gemv_q6_k_v2_m1_f32, q6_k_v2, 1);
v2_entry!(gemv_q6_k_v2_m4_f32, q6_k_v2, 4);
v2_entry!(gemv_q6_k_v2_m8_f32, q6_k_v2, 8);
v2_entry!(gemv_q6_k_v2_m16_f32, q6_k_v2, 16);
