//! Multi-row `dp4a` GEMV for `Q4_K` / `Q6_K` weights x `ActQ8` activations (`2 <= m <= 16`).
//!
//! Why: before this kernel a K-quant weight at `m >= 2` (continuous-batching decode, DFlash2
//! verify `K + 1` rows, `all_logits` heads) fell through `Kernels::gemm_gguf` to the per-element
//! `gemm_gguf_b8` (scalar dequant + block-wide shared-memory tree reduction per output row) or the
//! 64x64 tensor-core tile (`n_out / 64` CTAs), neither of which streams weights at bandwidth, and
//! neither can consume the pre-quantized `ActQ8` the fused Glimmer kernels produce.
//!
//! This is `gemv_q4_k_dp4a_f32` / `gemv_q6_k_dp4a_f32` (llama.cpp `mmvq`-style 4-warp zero-smem
//! kernels, `block = (32, 4, 1)`, one warp per output row) with the activation side fanned out
//! over `M` rows: every weight word is loaded ONCE and dotted with all `m` activation rows (the
//! llama.cpp `mul_mat_vec_q` `ncols_dst` template parameter). The per-row arithmetic and
//! accumulation order are identical to the `m = 1` kernels, so row `r` of the output is
//! bit-identical to running the `m = 1` kernel on activation row `r`.
//!
//! `x_act` is `[m][n_in / 32]` `ActQ8` blocks (40 B: f32 scale, i32 sum, 32 int8); `y` is
//! `[m][n_out]`; `n_in % 256 == 0`; `grid = (ceil(n_out / 4), 1, 1)`, `block = (32, 4, 1)`.
//! Entry points: `gemv_{q4_k,q6_k}_dp4a_m{4,8,16}_f32` (`m <= 4 / 8 / 16`).

// `kq_unroll!` emits constant-index arms that are dead for small `M` (guarded by `if r < M`).
#![allow(unconditional_panic)]

use super::{
    dp4a_s32, finish_dp4a_warp_val, ld_nc_f16_as_f32, ld_nc_f32, ld_nc_i32, ld_nc_u32, ld_u32_b2_nc, pack4_i8,
    subwarp8_sum_i32,
};
use crate::math;
use core::arch::nvptx::*;

/// Expand `$body` for the constant row indices `0..16` that are `< $lim`.
macro_rules! kq_unroll {
    ($i:ident < $lim:expr => $body:block) => {
        kq_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

#[inline(always)]
unsafe fn q4_k_rows<const M: usize>(y: *mut f32, w: *const u8, x_act: *const u8, m: u32, n_in: u32, n_out: u32) {
    let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
    if o >= n_out {
        return;
    }
    let lane = _thread_idx_x() as u32;
    let sub = lane >> 3;
    let sub_lane = (lane & 7) as usize;
    let nblk = n_in >> 5;
    let row_stride = nblk as usize * 40;
    let wrow = w.add(o as usize * (n_in as usize >> 8) * 144);
    let mut acc = [0.0f32; M];
    let mut base_blk = 0u32;
    while base_blk < nblk {
        let blk = base_blk + sub;
        let ok = blk < nblk;
        let sb = (blk >> 3) as usize;
        let is = (blk & 7) as usize;
        let w4 = if ok {
            let chunk = is >> 1;
            let raw4 = ld_u32_b2_nc(wrow.add(sb * 144 + 16 + chunk * 32 + sub_lane * 4));
            if (is & 1) != 0 {
                (raw4 >> 4) & 0x0f0f_0f0f
            } else {
                raw4 & 0x0f0f_0f0f
            }
        } else {
            0
        };
        let (d, dmin, sc, mn) = if ok && sub_lane == 0 {
            let wsb = wrow.add(sb * 144);
            let (sc, mn) = math::scale_min_k4_ptr(wsb.add(4), is);
            (ld_nc_f16_as_f32(wsb), ld_nc_f16_as_f32(wsb.add(2)), sc, mn)
        } else {
            (0.0, 0.0, 0, 0)
        };
        kq_unroll!(r < M => {
            if (r as u32) < m {
                let xb = x_act.add(r * row_stride + blk as usize * 40);
                let dp = if ok { dp4a_s32(w4, ld_nc_u32(xb.add(8 + sub_lane * 4)), 0) } else { 0 };
                let dp_blk = subwarp8_sum_i32(dp);
                if sub_lane == 0 && ok {
                    let dx = ld_nc_f32(xb);
                    let sum_q = ld_nc_i32(xb.add(4));
                    acc[r] += dx * (d * (sc as f32) * (dp_blk as f32) - dmin * (mn as f32) * (sum_q as f32));
                }
            }
        });
        base_blk += 4;
    }
    kq_unroll!(r < M => {
        if (r as u32) < m {
            let tot = finish_dp4a_warp_val(acc[r]);
            if lane == 0 {
                *y.add(r * n_out as usize + o as usize) = tot;
            }
        }
    });
}

#[inline(always)]
unsafe fn q6_k_rows<const M: usize>(y: *mut f32, w: *const u8, x_act: *const u8, m: u32, n_in: u32, n_out: u32) {
    let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
    if o >= n_out {
        return;
    }
    let lane = _thread_idx_x() as u32;
    let sub = lane >> 3;
    let sub_lane = (lane & 7) as usize;
    let nblk = n_in >> 5;
    let row_stride = nblk as usize * 40;
    let wrow = w.add(o as usize * (n_in as usize >> 8) * 210);
    let mut acc = [0.0f32; M];
    let mut base_blk = 0u32;
    while base_blk < nblk {
        let blk = base_blk + sub;
        let ok = blk < nblk;
        let sb = (blk >> 3) as usize;
        let is = (blk & 7) as usize;
        let mut w4 = 0u32;
        let mut sc = 0i32;
        if ok {
            let half_idx = is >> 2;
            let q_grp = is & 3;
            let wsb = wrow.add(sb * 210);
            let l0 = sub_lane * 4;
            let ql4 = ld_u32_b2_nc(wsb.add(half_idx * 64 + (q_grp & 1) * 32 + l0));
            let qh4 = ld_u32_b2_nc(wsb.add(128 + half_idx * 32 + l0));
            let nibs = if q_grp < 2 { ql4 & 0x0f0f_0f0f } else { (ql4 >> 4) & 0x0f0f_0f0f };
            let mut q = [0i8; 4];
            let mut k = 0usize;
            while k < 4 {
                let low4 = ((nibs >> (k * 8)) & 0x0f) as u8;
                let high2 = (((qh4 >> (k * 8 + 2 * q_grp)) & 3) as u8) << 4;
                q[k] = ((low4 | high2) as i32 - 32) as i8;
                k += 1;
            }
            w4 = pack4_i8(q[0], q[1], q[2], q[3]);
            let sc_idx = 2 * is + if sub_lane < 4 { 0 } else { 1 };
            sc = *wsb.add(192 + sc_idx) as i8 as i32;
        }
        let d = if ok && sub_lane == 0 { ld_nc_f16_as_f32(wrow.add(sb * 210 + 208)) } else { 0.0 };
        kq_unroll!(r < M => {
            if (r as u32) < m {
                let xb = x_act.add(r * row_stride + blk as usize * 40);
                let dp = if ok { dp4a_s32(w4, ld_nc_u32(xb.add(8 + sub_lane * 4)), 0) * sc } else { 0 };
                let dp_blk = subwarp8_sum_i32(dp);
                if sub_lane == 0 && ok {
                    acc[r] += d * ld_nc_f32(xb) * (dp_blk as f32);
                }
            }
        });
        base_blk += 4;
    }
    kq_unroll!(r < M => {
        if (r as u32) < m {
            let tot = finish_dp4a_warp_val(acc[r]);
            if lane == 0 {
                *y.add(r * n_out as usize + o as usize) = tot;
            }
        }
    });
}

macro_rules! kq_entry {
    ($name:ident, $imp:ident, $m:literal) => {
        /// Multi-row `K-quant x ActQ8` `dp4a` GEMV for up to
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

kq_entry!(gemv_q4_k_dp4a_m4_f32, q4_k_rows, 4);
kq_entry!(gemv_q4_k_dp4a_m8_f32, q4_k_rows, 8);
kq_entry!(gemv_q4_k_dp4a_m16_f32, q4_k_rows, 16);
kq_entry!(gemv_q6_k_dp4a_m4_f32, q6_k_rows, 4);
kq_entry!(gemv_q6_k_dp4a_m8_f32, q6_k_rows, 8);
kq_entry!(gemv_q6_k_dp4a_m16_f32, q6_k_rows, 16);
