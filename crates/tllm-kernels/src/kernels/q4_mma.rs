//! Qwen4 expert-grouped prefill MoE on int8 tensor cores (`mma.sync.m16n8k16`, sm_80+).
//!
//! One warp computes 16 weight rows x `8 * NN` tokens of one expert tile: the K-quant weights are decoded once into
//! the A fragment ([`super::q4_k::wdec`], 4 bytes per lane per 32-block), the `ActQ8` activations of the tokens are the
//! B fragment, and the per-(row, 16-group) scale / min are applied to the int32 results in the epilogue
//! (`dx * (fs * dot - fm * sum(x))`, the sum coming from a second mma against an all-ones A).

#![allow(clippy::too_many_arguments)]

use super::q4_k::{quant_warp, smem_f32, wdec, ONES4};
use crate::math;
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn mma_k16(a0: u32, a1: u32, b0: u32) -> [i32; 4] {
    let (d0, d1, d2, d3): (i32, i32, i32, i32);
    core::arch::asm!(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1}}}, {{{b0}}}, {{{z},{z},{z},{z}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        a0 = in(reg32) a0, a1 = in(reg32) a1, b0 = in(reg32) b0, z = in(reg32) 0u32,
        options(pure, nomem, nostack),
    );
    [d0, d1, d2, d3]
}

/// Super-block size in bytes of the dp4a-capable types.
#[inline(always)]
fn sb_bytes(ty: u32) -> usize {
    match ty {
        10 => 84,
        11 => 110,
        12 => 144,
        13 => 176,
        14 => 210,
        8 => 272,
        _ => 72,
    }
}

/// Dot products of 16 weight rows (`ra` = row `g`, `rb` = row `g + 8` of this lane's group, `g = lane / 4`) against `8 * NN`
/// tokens. `xb[nn]` is the byte offset of token `nn * 8 + g`'s `ActQ8` row (B operand), `xc[nn][i]` that of token
/// `nn * 8 + 2 * (lane % 4) + i` (epilogue scales). Returns `[nn][c]`: `c = 0, 1` row `g` tokens `2t, 2t + 1`;
/// `c = 2, 3` row `g + 8`.
#[inline(always)]
unsafe fn mma_rows<const NN: usize>(
    ra: *const u8,
    rb: *const u8,
    ty: u32,
    xa: *const u8,
    xb: [usize; NN],
    xc: [[usize; 2]; NN],
    n_in: u32,
    lane: u32,
) -> [[f32; 4]; NN] {
    let t = lane & 3;
    let nsb = (n_in >> 8) as usize;
    let sbb = sb_bytes(ty);
    let mut acc = [[0.0f32; 4]; NN];
    let mut sb = 0usize;
    while sb < nsb {
        let pa = ra.add(sb * sbb);
        let pb = rb.add(sb * sbb);
        let mut h = 0u32;
        while h < 2 {
            let (wa0, fsa0, fma0) = wdec(ty, pa, h, t);
            let (wa1, fsa1, fma1) = wdec(ty, pa, h, t + 4);
            let (wb0, fsb0, fmb0) = wdec(ty, pb, h, t);
            let (wb1, fsb1, fmb1) = wdec(ty, pb, h, t + 4);
            un!(k < 4 => {
                let kb = (h as usize) * 4 + k;
                let off = sb * 320 + kb * 40;
                un!(nn < NN => {
                    let bp = xa.add(xb[nn] + off + 8 + 4 * t as usize);
                    let b0 = *(bp as *const u32);
                    let b1 = *(bp.add(16) as *const u32);
                    let dx0 = *(xa.add(xc[nn][0] + off) as *const f32);
                    let dx1 = *(xa.add(xc[nn][1] + off) as *const f32);
                    // group 0 (k 0..15 of the block)
                    let c = mma_k16(wa0[k], wb0[k], b0);
                    let s = mma_k16(ONES4, ONES4, b0);
                    let s0 = s[0] as f32;
                    let s1 = s[1] as f32;
                    acc[nn][0] += dx0 * (fsa0[k] * c[0] as f32 - fma0[k] * s0);
                    acc[nn][1] += dx1 * (fsa0[k] * c[1] as f32 - fma0[k] * s1);
                    acc[nn][2] += dx0 * (fsb0[k] * c[2] as f32 - fmb0[k] * s0);
                    acc[nn][3] += dx1 * (fsb0[k] * c[3] as f32 - fmb0[k] * s1);
                    // group 1 (k 16..31)
                    let c = mma_k16(wa1[k], wb1[k], b1);
                    let s = mma_k16(ONES4, ONES4, b1);
                    let s0 = s[0] as f32;
                    let s1 = s[1] as f32;
                    acc[nn][0] += dx0 * (fsa1[k] * c[0] as f32 - fma1[k] * s0);
                    acc[nn][1] += dx1 * (fsa1[k] * c[1] as f32 - fma1[k] * s1);
                    acc[nn][2] += dx0 * (fsb1[k] * c[2] as f32 - fmb1[k] * s0);
                    acc[nn][3] += dx1 * (fsb1[k] * c[3] as f32 - fmb1[k] * s1);
                });
            });
            h += 1;
        }
        sb += 1;
    }
    acc
}

/// Offsets of the B (token `nn * 8 + g`) and epilogue (tokens `nn * 8 + 2t + i`) operands of a tile; tokens past `cnt`
/// alias token 0 (their results are never stored). `row(j)` is the act-row byte offset of tile token `j`.
#[inline(always)]
unsafe fn tile_offsets<const NN: usize>(
    cnt: usize,
    lane: u32,
    mut row: impl FnMut(usize) -> usize,
) -> ([usize; NN], [[usize; 2]; NN]) {
    let g = (lane >> 2) as usize;
    let t = (lane & 3) as usize;
    let mut xb = [0usize; NN];
    let mut xc = [[0usize; 2]; NN];
    un!(nn < NN => {
        let jb = nn * 8 + g;
        xb[nn] = row(if jb < cnt { jb } else { 0 });
        let j0 = nn * 8 + 2 * t;
        xc[nn][0] = row(if j0 < cnt { j0 } else { 0 });
        xc[nn][1] = row(if j0 + 1 < cnt { j0 + 1 } else { 0 });
    });
    (xb, xc)
}

#[inline(always)]
unsafe fn upq_mma<const NN: usize>(
    ma: *mut u8,
    xa: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    let tile = _block_idx_y() as u32;
    if tile >= *meta {
        return;
    }
    let sm = smem_f32();
    let e = *tiles.add(tile as usize * 3) as usize;
    let start = *tiles.add(tile as usize * 3 + 1) as usize;
    let cnt = *tiles.add(tile as usize * 3 + 2) as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = (t >> 5) as usize;
    let g = (lane >> 2) as usize;
    let tq = (lane & 3) as usize;
    let arow = (n_in as usize / 32) * 40;
    let (xb, xc) = tile_offsets::<NN>(cnt, lane, |j| (*perm.add(start + j) as usize / top_k as usize) * arow);
    let gb = *gptrs.add(e) as *const u8;
    let ub = *uptrs.add(e) as *const u8;
    let rbg = math::gguf_row_bytes(n_in as usize, tyg);
    let rbu = math::gguf_row_bytes(n_in as usize, tyu);
    let r0 = _block_idx_x() as usize * 32 + warp * 16 + g;
    let gate = mma_rows::<NN>(gb.add(r0 * rbg), gb.add((r0 + 8) * rbg), tyg, xa, xb, xc, n_in, lane);
    let up = mma_rows::<NN>(ub.add(r0 * rbu), ub.add((r0 + 8) * rbu), tyu, xa, xb, xc, n_in, lane);
    un!(nn < NN => {
        un!(c < 4 => {
            let tok = nn * 8 + 2 * tq + (c & 1);
            let row = warp * 16 + g + (c >> 1) * 8;
            *sm.add(tok * 32 + row) = math::silu_one(gate[nn][c]) * up[nn][c];
        });
    });
    _syncthreads();
    // quantize token `j`'s 32 results (one act block) per warp, warps take tokens round-robin
    let mut j = warp;
    while j < cnt {
        let v = *sm.add(j * 32 + lane as usize);
        let pr = *perm.add(start + j) as usize;
        quant_warp(ma.add((pr * (n_ff as usize / 32) + _block_idx_x() as usize) * 40), v, lane);
        j += 2;
    }
}

#[inline(always)]
unsafe fn down_mma<const NN: usize>(
    po: *mut f32,
    ma: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    let tile = _block_idx_y() as u32;
    if tile >= *meta {
        return;
    }
    let e = *tiles.add(tile as usize * 3) as usize;
    let start = *tiles.add(tile as usize * 3 + 1) as usize;
    let cnt = *tiles.add(tile as usize * 3 + 2) as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = (t >> 5) as usize;
    let g = (lane >> 2) as usize;
    let tq = (lane & 3) as usize;
    let arow = (n_in as usize / 32) * 40;
    let (xb, xc) = tile_offsets::<NN>(cnt, lane, |j| *perm.add(start + j) as usize * arow);
    let db = *dptrs.add(e) as *const u8;
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let r0 = _block_idx_x() as usize * 64 + warp * 16 + g;
    let r = mma_rows::<NN>(db.add(r0 * rb), db.add((r0 + 8) * rb), ty, ma, xb, xc, n_in, lane);
    un!(nn < NN => {
        un!(c < 4 => {
            let j = nn * 8 + 2 * tq + (c & 1);
            if j < cnt {
                let pr = *perm.add(start + j) as usize;
                *po.add(pr * h as usize + r0 + (c >> 1) * 8) = r[nn][c];
            }
        });
    });
}

/// Grouped gate + up on tensor cores (8 tokens per tile). Launch: grid `(n_ff / 32, tile_bound)`, block 64.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_upq_mma8_f32(
    ma: *mut u8,
    xa: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    upq_mma::<1>(ma, xa, perm, tiles, meta, gptrs, uptrs, n_in, n_ff, top_k, tyg, tyu)
}

/// 16 tokens per tile (`tiles` cut with `nt = 16`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_upq_mma16_f32(
    ma: *mut u8,
    xa: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    upq_mma::<2>(ma, xa, perm, tiles, meta, gptrs, uptrs, n_in, n_ff, top_k, tyg, tyu)
}

/// Grouped down projection on tensor cores (8 tokens per tile). Launch: grid `(h / 64, tile_bound)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_down_mma8_f32(
    po: *mut f32,
    ma: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    down_mma::<1>(po, ma, perm, tiles, meta, dptrs, n_in, h, ty)
}

/// 16 tokens per tile.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_down_mma16_f32(
    po: *mut f32,
    ma: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    down_mma::<2>(po, ma, perm, tiles, meta, dptrs, n_in, h, ty)
}

/// 32 tokens per tile (`tiles` cut with `nt = 32`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_upq_mma32_f32(
    ma: *mut u8,
    xa: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    upq_mma::<4>(ma, xa, perm, tiles, meta, gptrs, uptrs, n_in, n_ff, top_k, tyg, tyu)
}

/// 64 tokens per tile (`tiles` cut with `nt = 64`; the epilogue stages 64 x 32 results in the 8 KiB shared buffer).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_upq_mma64_f32(
    ma: *mut u8,
    xa: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    upq_mma::<8>(ma, xa, perm, tiles, meta, gptrs, uptrs, n_in, n_ff, top_k, tyg, tyu)
}

/// 32 tokens per tile.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_down_mma32_f32(
    po: *mut f32,
    ma: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    down_mma::<4>(po, ma, perm, tiles, meta, dptrs, n_in, h, ty)
}

/// 64 tokens per tile.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_down_mma64_f32(
    po: *mut f32,
    ma: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    down_mma::<8>(po, ma, perm, tiles, meta, dptrs, n_in, h, ty)
}
