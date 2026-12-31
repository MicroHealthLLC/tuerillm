//! Multi-row 4-bit weight x `ActQ8` `dp4a` GEMV (`1 <= m <= 8`) for the block formats HF int4 / FP4 checkpoints
//! are repacked into: `Q4_0` (symmetric GPTQ / AWQ / compressed-tensors), `Q4_1` (asymmetric zero points) and
//! `NVFP4` (modelopt / compressed-tensors, 16-weight UE4M3 sub-block scales).
//!
//! `gemv_w4_b8_f32(y, w, x_act, m, n_in, n_out, ty)`: `y[r][o] = sum_k x[r][k] * W[o][k]`, `x_act` is
//! `[m][n_in / 32]` `ActQ8` blocks (40 B: f32 scale, i32 sum of quants, 32 int8), `y` is `[m][n_out]`.
//! One warp per output row (4 rows per CTA), each 8-lane sub-warp walks one 32-weight block (4 weights per
//! lane = one `dp4a`), four blocks per iteration. The weight word is decoded once and reused for all `m` rows,
//! so `m = 2..8` costs about the same weight traffic as `m = 1`.
//!
//! `ty` is the repo's internal [`GgmlType`] id: `2` Q4_0, `3` Q4_1, `44` NVFP4.
//! Launch: `block = (32, 4, 1)`, `grid = (ceil(n_out / 4), 1, 1)`. `n_in % 32 == 0` (`NVFP4`: `% 64`).

#![allow(unconditional_panic)]

use super::{dp4a_s32, ld_nc_f16_as_f32, ld_nc_f32, ld_nc_i32, ld_nc_u32, ld_u32_b2_nc};
use crate::math;
use core::arch::nvptx::*;

macro_rules! unr8 {
    ($i:ident < $lim:expr => $body:block) => {
        unr8!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if ($i as u32) < $lim $body } )*
    };
}

#[inline(always)]
fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX intrinsic
    unsafe {
        core::arch::asm!(
            "prmt.b32 {r}, {a}, {b}, {s};",
            r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, s = in(reg32) sel,
            options(pure, nomem, nostack),
        );
    }
    r
}

/// 4 E2M1 nibbles (at bits 0, 4, 8, 12) -> 4 int8 (doubled code points: 0 1 2 3 4 6 8 12, signed).
#[inline(always)]
fn fp4_lut4(q: u32) -> u32 {
    const POS0: u32 = 0x0302_0100;
    const POS1: u32 = 0x0c08_0604;
    const NEG0: u32 = 0xfdfe_ff00;
    const NEG1: u32 = 0xf4f8_fafc;
    let sel = q & 0x7777;
    let pos = prmt(POS0, POS1, sel);
    let neg = prmt(NEG0, NEG1, sel);
    let mask = prmt(0x0000_ff00, 0, (q >> 3) & 0x1111);
    (pos & !mask) | (neg & mask)
}

#[inline(always)]
unsafe fn subwarp8_sum_f32(v: f32) -> f32 {
    let mut acc = v;
    let mut off = 4u32;
    while off > 0 {
        let o: u32;
        core::arch::asm!(
            "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
            o = out(reg32) o, a = in(reg32) acc.to_bits(), d = in(reg32) off,
        );
        acc += f32::from_bits(o);
        off >>= 1;
    }
    acc
}

#[inline(always)]
unsafe fn xor_sum_f32(v: f32, off: u32) -> f32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) o, a = in(reg32) v.to_bits(), d = in(reg32) off,
    );
    v + f32::from_bits(o)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemv_w4_b8_f32(
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    ty: u32,
) {
    let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
    if o >= n_out {
        return;
    }
    let lane = _thread_idx_x() as u32;
    let sub = lane >> 3;
    let sl = (lane & 7) as usize;
    let nblk = n_in >> 5;
    let row_bytes = match ty {
        2 => nblk as usize * 18,
        3 => nblk as usize * 20,
        _ => (n_in as usize >> 6) * 36,
    };
    let wrow = w.add(o as usize * row_bytes);
    let act_row_stride = nblk as usize * 40;
    let mut acc = [0.0f32; 8];
    let mut base = 0u32;
    while base < nblk {
        let blk = base + sub;
        let valid = blk < nblk;
        // Decode this lane's 4 weights into int8 + per-lane scale + per-block min term.
        let mut w4 = 0u32;
        let mut lane_scale = 0.0f32;
        let mut zero_term = 0.0f32; // multiplies dx * sum_q (once per block, sl == 0)
        if valid {
            if ty == 2 {
                let wb = wrow.add(blk as usize * 18);
                let raw4 = ld_u32_b2_nc(wb.add(2 + (sl & 3) * 4));
                w4 = if sl < 4 { raw4 & 0x0f0f_0f0f } else { (raw4 >> 4) & 0x0f0f_0f0f };
                lane_scale = ld_nc_f16_as_f32(wb);
                zero_term = -8.0 * lane_scale;
            } else if ty == 3 {
                let wb = wrow.add(blk as usize * 20);
                let raw4 = ld_nc_u32(wb.add(4 + (sl & 3) * 4));
                w4 = if sl < 4 { raw4 & 0x0f0f_0f0f } else { (raw4 >> 4) & 0x0f0f_0f0f };
                lane_scale = ld_nc_f16_as_f32(wb);
                zero_term = ld_nc_f16_as_f32(wb.add(2));
            } else {
                let e0 = blk as usize * 32 + sl * 4;
                let nb = e0 >> 6;
                let r = e0 & 63;
                let ssb = r >> 4;
                let p = r & 15;
                let wb = wrow.add(nb * 36);
                let sc = *wb.add(ssb);
                let raw = ld_nc_u32(wb.add(4 + ssb * 8 + (p & 7)));
                let a = fp4_lut4(raw);
                let b = fp4_lut4(raw >> 16);
                w4 = if p >= 8 { prmt(a, b, 0x7531) } else { prmt(a, b, 0x6420) };
                lane_scale = math::ue4m3_half(sc);
            }
        }
        unr8!(r < m => {
            let xr = x_act.add(r * act_row_stride + blk as usize * 40);
            let dp = if valid { dp4a_s32(w4, ld_nc_u32(xr.add(8 + sl * 4)), 0) } else { 0 };
            let s_blk = subwarp8_sum_f32(lane_scale * dp as f32);
            if sl == 0 && valid {
                let dx = ld_nc_f32(xr);
                let mut t = s_blk;
                if ty != 44 {
                    t += zero_term * ld_nc_i32(xr.add(4)) as f32;
                }
                acc[r] += dx * t;
            }
        });
        base += 4;
    }
    unr8!(r < m => {
        let tot = xor_sum_f32(xor_sum_f32(acc[r], 16), 8);
        if lane == 0 {
            *y.add(r * n_out as usize + o as usize) = tot;
        }
    });
}
