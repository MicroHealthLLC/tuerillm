//! Whole-matrix GGUF -> bf16 dequantization for the large-`m` prefill path (`gemm_pipe`) of every type that
//! has no dedicated `dequant_*_bf16` kernel: `IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S` (grouped 8-element
//! decode with the llama.cpp grids) and, via the per-element reference decode, `Q2_K/Q3_K/IQ4_XS/IQ4_NL/Q4_1/Q5_1/...`.
//!
//! `dequant_iq_bf16_f32(dst, w, n_in, n_out, ty)`: one thread per 8 consecutive elements, 16-byte store,
//! `dst[n_out][n_in]` row-major bf16. `n_in % 256 == 0` (IQ types), `% 32` for the 32-blocks.

#![allow(unconditional_panic)]

use crate::math;
use core::arch::nvptx::*;

use math::dequant_iq8;

#[inline(always)]
fn pack_bf16(lo: f32, hi: f32) -> u32 {
    (math::f32_to_bf16_bits(lo) as u32) | ((math::f32_to_bf16_bits(hi) as u32) << 16)
}

/// bytes per row of `n_in` elements of GGUF type `ty`.
#[inline(always)]
fn row_bytes(n_in: u32, ty: u32) -> usize {
    let (blk, bytes) = match ty {
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        21 => (256, 110),
        22 => (256, 82),
        29 => (256, 56),
        10 => (256, 84),
        11 => (256, 110),
        23 => (256, 136),
        13 => (256, 176),
        20 => (32, 18),
        3 => (32, 20),
        7 => (32, 24),
        _ => (256, 144),
    };
    (n_in / blk) as usize * bytes
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn dequant_iq_bf16_f32(dst: *mut u16, w: *const u8, n_in: u32, n_out: u32, ty: u32) {
    let g = _block_idx_x() as u64 * _block_dim_x() as u64 + _thread_idx_x() as u64;
    let per_row = (n_in >> 3) as u64;
    if g >= per_row * n_out as u64 {
        return;
    }
    let row = g / per_row;
    let e = ((g % per_row) as u32) << 3;
    let rp = w.add(row as usize * row_bytes(n_in, ty));
    let v = match ty {
        16 | 17 | 18 | 19 | 21 | 22 | 29 => dequant_iq8(rp, e, ty),
        _ => {
            let mut o = [0f32; 8];
            for k in 0..8 {
                o[k as usize] = math::dequant_gguf_elem(rp, (e + k) as usize, ty);
            }
            o
        }
    };
    let out = dst.add(g as usize * 8) as *mut u32;
    *out = pack_bf16(v[0], v[1]);
    *out.add(1) = pack_bf16(v[2], v[3]);
    *out.add(2) = pack_bf16(v[4], v[5]);
    *out.add(3) = pack_bf16(v[6], v[7]);
}

/// IQ1/IQ2/IQ3/IQ4_XS weights -> plain `Q8_0` (34 B blocks, row-major `[n_out][n_in / 32]`), one thread per 32-block:
/// decode 32 values, `d = amax / 127`, round-to-nearest int8. The quantization step (<= 0.4% of the block max) is far
/// below the 1-3 bit weight noise; the result feeds the tuned W8A8 int8 tensor-core GEMM (`gemm_w8a8_*`) for prefill
/// (llama.cpp reaches the same math through `mmq`). `n_in % 256 == 0`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dequant_iq_q8_0_f32(dst: *mut u8, w: *const u8, n_in: u32, n_out: u32, ty: u32) {
    let g = _block_idx_x() as u64 * _block_dim_x() as u64 + _thread_idx_x() as u64;
    let bpr = (n_in >> 5) as u64;
    if g >= bpr * n_out as u64 {
        return;
    }
    let row = g / bpr;
    let b = (g % bpr) as u32;
    let rp = w.add(row as usize * row_bytes(n_in, ty));
    let e0 = b * 32;
    // Constant-indexed arrays only (no `.local` spills).
    let o = [dec8(rp, e0, ty), dec8(rp, e0 + 8, ty), dec8(rp, e0 + 16, ty), dec8(rp, e0 + 24, ty)];
    let mut amax = 0f32;
    let mut k = 0usize;
    while k < 4 {
        let mut j = 0usize;
        while j < 8 {
            let x = o[k][j];
            let a = if x < 0.0 { -x } else { x };
            if a > amax {
                amax = a;
            }
            j += 1;
        }
        k += 1;
    }
    let dbits = math::f32_to_f16_bits(amax / 127.0);
    let d = math::f16_to_f32(dbits as u8, (dbits >> 8) as u8);
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    let out = dst.add(g as usize * 34) as *mut u16;
    *out = dbits;
    let q = |x: f32| -> u16 {
        let r = x * id;
        let ri = if r >= 0.0 { (r + 0.5) as i32 } else { (r - 0.5) as i32 };
        (ri.clamp(-127, 127) as i8 as u8) as u16
    };
    let mut k = 0usize;
    while k < 4 {
        let mut j = 0usize;
        while j < 4 {
            *out.add(1 + k * 4 + j) = q(o[k][2 * j]) | (q(o[k][2 * j + 1]) << 8);
            j += 1;
        }
        k += 1;
    }
}

#[inline(always)]
unsafe fn dec8(rp: *const u8, e: u32, ty: u32) -> [f32; 8] {
    match ty {
        16 | 17 | 18 | 19 | 21 | 22 | 29 => dequant_iq8(rp, e, ty),
        _ => {
            let mut o = [0f32; 8];
            let mut j = 0u32;
            while j < 8 {
                o[j as usize] = math::dequant_gguf_elem(rp, (e + j) as usize, ty);
                j += 1;
            }
            o
        }
    }
}
