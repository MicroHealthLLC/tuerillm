//! Large-`m` (prefill / big-batch) path for block-quantized weights: dequantize the weight matrix to a bf16
//! scratch once per GEMM, then run a `cp.async`-pipelined bf16 tensor-core GEMM (`sm_80+`).
//!
//! This is the `llama.cpp` large-batch strategy (`ggml_cuda_op_mul_mat_cublas`: dequantize the weights to f16
//! and call a dense tensor-core GEMM) with TueriLLM's own GEMM instead of cuBLAS. Why: the in-register
//! dequant `gemm_gguf_mma_tiled_f32` re-dequantizes every weight element for each 64-row token tile and stages
//! through a non-pipelined 64x64x32 tile; on an RTX A6000 that reaches ~12 TFLOP/s on a 65B Q4_K_M model.
//! Dequantizing once costs `~2.6 B/param` of traffic (~1 ms per 630 MB layer-GPU shard) and amortizes over
//! every token of the chunk.
//!
//! * `cvt_f32_bf16_f32(dst, src, n)`: activation f32 -> bf16 (round-to-nearest-even).
//! * `dequant_{q4_k,q6_k,q8_0}_bf16(dst, w, n_in, n_out)`: one thread per 8 consecutive elements, 16-byte
//!   store, `dst[n_out][n_in]` row-major bf16. `n_in % 256 == 0` (`Q8_0`: `% 32`).
//! * `gemm_bf16_pipe_f32(y, a, w, m, k, n_out)`: `y[m][n_out] = a[m][k] · w[n_out][k]ᵀ` (both operands
//!   K-contiguous), CTA tile 128x128x32, 8 warps (2x4, warp tile 64x32), 3-stage `cp.async` ring in dynamic
//!   shared memory (`3 * 20480` bytes), `ldmatrix.x4` fragments from 80-byte padded rows (conflict-free),
//!   `mma.m16n8k16` bf16 -> f32. `k % 32 == 0`, `n_out % 2 == 0`; any `m`, `n_out` (tails zero-filled/masked).
//!   Launch: `block = 256`, `grid = (ceil(m / 128), ceil(n_out / 128))` (token tiles fastest so co-resident CTAs
//!   share the weight tile in L2).

#![allow(unconditional_panic)]

use super::{ld_nc_f16_as_f32, ld_nc_u32, ld_u32_b2_nc};
use crate::math;
use core::arch::nvptx::*;

core::arch::global_asm!(".extern .shared .align 128 .b8 tllm_pipe_smem[];");

/// Expand `$body` for the constant indices `0..$lim` (forces full unrolling so the accumulator / fragment arrays
/// stay in registers instead of spilling to `.local`).
macro_rules! unr {
    ($i:ident < 2 => $body:block) => { unr!(@go $i, $body; 0 1) };
    ($i:ident < 4 => $body:block) => { unr!(@go $i, $body; 0 1 2 3) };
    ($i:ident < 8 => $body:block) => { unr!(@go $i, $body; 0 1 2 3 4 5 6 7) };
    (@go $i:ident, $body:block; $($n:literal)*) => { $( { let $i: usize = $n; $body } )* };
}

const BM: usize = 128;
const BN: usize = 128;
const BK: usize = 32;
const ROW_B: usize = 80; // 32 bf16 + 8 pad = 80 bytes
const STAGE_B: usize = (BM + BN) * ROW_B; // 20480
const STAGES: usize = 3;

#[inline(always)]
unsafe fn cp_async16(dst: u32, src: *const u8, valid: bool) {
    let sz: u32 = if valid { 16 } else { 0 };
    core::arch::asm!(
        "cp.async.cg.shared.global [{d}], [{s}], 16, {z};",
        d = in(reg32) dst, s = in(reg64) src, z = in(reg32) sz,
        options(nostack),
    );
}

#[inline(always)]
unsafe fn cp_async_commit() {
    core::arch::asm!("cp.async.commit_group;", options(nostack));
}

#[inline(always)]
unsafe fn cp_async_wait<const N: u32>() {
    core::arch::asm!("cp.async.wait_group {n};", n = const N, options(nostack));
}

#[inline(always)]
unsafe fn ldsm_x4(addr: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r0},{r1},{r2},{r3}}}, [{a}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    [r0, r1, r2, r3]
}

/// `c += a · b` (`mma.m16n8k16` bf16 -> f32), accumulator passed by value so SROA keeps it in registers.
#[inline(always)]
unsafe fn mma_bf16(c: [u32; 4], a: [u32; 4], b: [u32; 2]) -> [u32; 4] {
    let (mut c0, mut c1, mut c2, mut c3) = (c[0], c[1], c[2], c[3]);
    core::arch::asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{c0},{c1},{c2},{c3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{c0},{c1},{c2},{c3}}};",
        c0 = inout(reg32) c0, c1 = inout(reg32) c1, c2 = inout(reg32) c2, c3 = inout(reg32) c3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b[0], b1 = in(reg32) b[1],
        options(pure, nomem, nostack),
    );
    [c0, c1, c2, c3]
}

/// `c += a · b` (`mma.m16n8k16` f16 -> f32): same fragments as [`mma_bf16`], for FP16 weights / activations.
#[inline(always)]
unsafe fn mma_f16(c: [u32; 4], a: [u32; 4], b: [u32; 2]) -> [u32; 4] {
    let (mut c0, mut c1, mut c2, mut c3) = (c[0], c[1], c[2], c[3]);
    core::arch::asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{c0},{c1},{c2},{c3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{c0},{c1},{c2},{c3}}};",
        c0 = inout(reg32) c0, c1 = inout(reg32) c1, c2 = inout(reg32) c2, c3 = inout(reg32) c3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b[0], b1 = in(reg32) b[1],
        options(pure, nomem, nostack),
    );
    [c0, c1, c2, c3]
}

#[inline(always)]
unsafe fn st_v2_f32(p: *mut f32, a: u32, b: u32) {
    core::arch::asm!(
        "st.global.v2.b32 [{p}], {{{a}, {b}}};",
        p = in(reg64) p, a = in(reg32) a, b = in(reg32) b,
        options(nostack),
    );
}

#[inline(always)]
unsafe fn st_v4_b32(p: *mut u8, v: [u32; 4]) {
    core::arch::asm!(
        "st.global.v4.b32 [{p}], {{{a}, {b}, {c}, {d}}};",
        p = in(reg64) p, a = in(reg32) v[0], b = in(reg32) v[1], c = in(reg32) v[2], d = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
fn pack_bf16(lo: f32, hi: f32) -> u32 {
    (math::f32_to_bf16_bits(lo) as u32) | ((math::f32_to_bf16_bits(hi) as u32) << 16)
}

#[inline(always)]
unsafe fn smem_base() -> u32 {
    let b: u32;
    core::arch::asm!("mov.u32 {b}, tllm_pipe_smem;", b = out(reg32) b, options(pure, nomem, nostack));
    b
}

/// `dst[i] = bf16(src[i])`, one thread per element.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cvt_f32_bf16_f32(dst: *mut u16, src: *const f32, n: u32) {
    let i = _block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32;
    if i < n {
        *dst.add(i as usize) = math::f32_to_bf16_bits(*src.add(i as usize));
    }
}

#[inline(always)]
unsafe fn gid8() -> u32 {
    _block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32
}

/// `Q4_K` -> bf16 (`n_in % 256 == 0`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dequant_q4_k_bf16_f32(dst: *mut u16, w: *const u8, n_in: u32, n_out: u32) {
    let g = gid8() as u64;
    let per_row = (n_in >> 3) as u64;
    if g >= per_row * n_out as u64 {
        return;
    }
    let row = g / per_row;
    let e = ((g % per_row) as u32) << 3;
    let sb = (e >> 8) as usize;
    let r = e & 255;
    let is = (r >> 5) as usize;
    let c = is >> 1;
    let off = (r & 31) as usize;
    let wsb = w.add(row as usize * (n_in as usize >> 8) * 144 + sb * 144);
    let dm = ld_nc_u32(wsb);
    let d = f16_lo(dm);
    let dmin = f16_hi(dm);
    let (sc, mn) = math::scale_min_k4_ptr(wsb.add(4), is);
    let ds = d * sc as f32;
    let dmn = dmin * mn as f32;
    let q0 = ld_nc_u32(wsb.add(16 + c * 32 + off));
    let q1 = ld_nc_u32(wsb.add(16 + c * 32 + off + 4));
    let (q0, q1) = if (is & 1) != 0 { (q0 >> 4, q1 >> 4) } else { (q0, q1) };
    let v = |q: u32, i: u32| -> f32 { ds * ((q >> (8 * i)) & 0x0f) as f32 - dmn };
    let out = [
        pack_bf16(v(q0, 0), v(q0, 1)),
        pack_bf16(v(q0, 2), v(q0, 3)),
        pack_bf16(v(q1, 0), v(q1, 1)),
        pack_bf16(v(q1, 2), v(q1, 3)),
    ];
    st_v4_b32((dst as *mut u8).add(g as usize * 16), out);
}

/// `Q6_K` -> bf16 (`n_in % 256 == 0`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dequant_q6_k_bf16_f32(dst: *mut u16, w: *const u8, n_in: u32, n_out: u32) {
    let g = gid8() as u64;
    let per_row = (n_in >> 3) as u64;
    if g >= per_row * n_out as u64 {
        return;
    }
    let row = g / per_row;
    let e = ((g % per_row) as u32) << 3;
    let sb = (e >> 8) as usize;
    let r = e & 255;
    let n = (r >> 7) as usize;
    let rem = (r & 127) as usize;
    let grp = rem >> 5;
    let l = rem & 31;
    let wsb = w.add(row as usize * (n_in as usize >> 8) * 210 + sb * 210);
    let ql_p = wsb.add(n * 64 + (grp & 1) * 32 + l);
    let qh_p = wsb.add(128 + n * 32 + l);
    let ql = [ld_u32_b2_nc(ql_p), ld_u32_b2_nc(ql_p.add(4))];
    let qh = [ld_u32_b2_nc(qh_p), ld_u32_b2_nc(qh_p.add(4))];
    let d = ld_nc_f16_as_f32(wsb.add(208));
    let sc = *wsb.add(192 + 8 * n + 2 * grp + (l >> 4)) as i8 as f32;
    let ds = d * sc;
    let sh = if grp < 2 { 0 } else { 4 };
    let val = |wi: usize, i: u32| -> f32 {
        let nib = (ql[wi] >> (sh + 8 * i)) & 0x0f;
        let hi = (qh[wi] >> (8 * i + 2 * grp as u32)) & 3;
        ds * ((nib | (hi << 4)) as i32 - 32) as f32
    };
    let out = [
        pack_bf16(val(0, 0), val(0, 1)),
        pack_bf16(val(0, 2), val(0, 3)),
        pack_bf16(val(1, 0), val(1, 1)),
        pack_bf16(val(1, 2), val(1, 3)),
    ];
    st_v4_b32((dst as *mut u8).add(g as usize * 16), out);
}

/// `Q8_0` -> bf16 (`n_in % 32 == 0`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dequant_q8_0_bf16_f32(dst: *mut u16, w: *const u8, n_in: u32, n_out: u32) {
    let g = gid8() as u64;
    let per_row = (n_in >> 3) as u64;
    if g >= per_row * n_out as u64 {
        return;
    }
    let row = g / per_row;
    let e = ((g % per_row) as u32) << 3;
    let blk = (e >> 5) as usize;
    let off = (e & 31) as usize;
    let wblk = w.add(row as usize * (n_in as usize >> 5) * 34 + blk * 34);
    let d = ld_nc_f16_as_f32(wblk);
    let q0 = ld_u32_b2_nc(wblk.add(2 + off));
    let q1 = ld_u32_b2_nc(wblk.add(6 + off));
    let v = |q: u32, i: u32| -> f32 { d * (((q >> (8 * i)) & 0xff) as u8 as i8 as f32) };
    let out = [
        pack_bf16(v(q0, 0), v(q0, 1)),
        pack_bf16(v(q0, 2), v(q0, 3)),
        pack_bf16(v(q1, 0), v(q1, 1)),
        pack_bf16(v(q1, 2), v(q1, 3)),
    ];
    st_v4_b32((dst as *mut u8).add(g as usize * 16), out);
}

/// Doubled E2M1 magnitude of a 4-bit code, signed (`0 1 2 3 4 6 8 12`).
#[inline(always)]
fn fp4_doubled(n: u32) -> f32 {
    let mag = (0xC864_3210u32 >> ((n & 7) * 4)) & 0xF;
    let v = mag as f32;
    if n & 8 != 0 {
        -v
    } else {
        v
    }
}

#[inline(always)]
unsafe fn ld_u32_bytes(p: *const u8) -> u32 {
    (*p as u32) | ((*p.add(1) as u32) << 8) | ((*p.add(2) as u32) << 16) | ((*p.add(3) as u32) << 24)
}

#[inline(always)]
unsafe fn store8(dst: *mut u16, g: u64, v: [f32; 8]) {
    let out = [pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]), pack_bf16(v[4], v[5]), pack_bf16(v[6], v[7])];
    st_v4_b32((dst as *mut u8).add(g as usize * 16), out);
}

/// `Q4_0` -> bf16 (`n_in % 32 == 0`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dequant_q4_0_bf16_f32(dst: *mut u16, w: *const u8, n_in: u32, n_out: u32) {
    let g = gid8() as u64;
    let per_row = (n_in >> 3) as u64;
    if g >= per_row * n_out as u64 {
        return;
    }
    let row = g / per_row;
    let e = ((g % per_row) as u32) << 3;
    let blk = (e >> 5) as usize;
    let off = (e & 31) as usize;
    let wblk = w.add(row as usize * (n_in as usize >> 5) * 18 + blk * 18);
    let d = ld_nc_f16_as_f32(wblk);
    let (b0, sh) = if off < 16 { (off, 0u32) } else { (off - 16, 4u32) };
    let q0 = ld_u32_b2_nc(wblk.add(2 + b0)) >> sh;
    let q1 = ld_u32_b2_nc(wblk.add(6 + b0)) >> sh;
    let v = |q: u32, i: u32| -> f32 { d * ((((q >> (8 * i)) & 0x0f) as i32 - 8) as f32) };
    store8(dst, g, [v(q0, 0), v(q0, 1), v(q0, 2), v(q0, 3), v(q1, 0), v(q1, 1), v(q1, 2), v(q1, 3)]);
}

/// `Q4_1` -> bf16 (`n_in % 32 == 0`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dequant_q4_1_bf16_f32(dst: *mut u16, w: *const u8, n_in: u32, n_out: u32) {
    let g = gid8() as u64;
    let per_row = (n_in >> 3) as u64;
    if g >= per_row * n_out as u64 {
        return;
    }
    let row = g / per_row;
    let e = ((g % per_row) as u32) << 3;
    let blk = (e >> 5) as usize;
    let off = (e & 31) as usize;
    let wblk = w.add(row as usize * (n_in as usize >> 5) * 20 + blk * 20);
    let d = ld_nc_f16_as_f32(wblk);
    let mn = ld_nc_f16_as_f32(wblk.add(2));
    let (b0, sh) = if off < 16 { (off, 0u32) } else { (off - 16, 4u32) };
    let q0 = ld_nc_u32(wblk.add(4 + b0)) >> sh;
    let q1 = ld_nc_u32(wblk.add(8 + b0)) >> sh;
    let v = |q: u32, i: u32| -> f32 { d * (((q >> (8 * i)) & 0x0f) as f32) + mn };
    store8(dst, g, [v(q0, 0), v(q0, 1), v(q0, 2), v(q0, 3), v(q1, 0), v(q1, 1), v(q1, 2), v(q1, 3)]);
}

/// `MXFP4` -> bf16 (`n_in % 32 == 0`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dequant_mxfp4_bf16_f32(dst: *mut u16, w: *const u8, n_in: u32, n_out: u32) {
    let g = gid8() as u64;
    let per_row = (n_in >> 3) as u64;
    if g >= per_row * n_out as u64 {
        return;
    }
    let row = g / per_row;
    let e = ((g % per_row) as u32) << 3;
    let blk = (e >> 5) as usize;
    let off = (e & 31) as usize;
    let wblk = w.add(row as usize * (n_in as usize >> 5) * 17 + blk * 17);
    let d = math::e8m0_to_f32(*wblk) * 0.5;
    let (b0, sh) = if off < 16 { (off, 0u32) } else { (off - 16, 4u32) };
    let q0 = ld_u32_bytes(wblk.add(1 + b0)) >> sh;
    let q1 = ld_u32_bytes(wblk.add(5 + b0)) >> sh;
    let v = |q: u32, i: u32| -> f32 { d * fp4_doubled((q >> (8 * i)) & 0x0f) };
    store8(dst, g, [v(q0, 0), v(q0, 1), v(q0, 2), v(q0, 3), v(q1, 0), v(q1, 1), v(q1, 2), v(q1, 3)]);
}

/// `NVFP4` -> bf16 (`n_in % 64 == 0`; the tensor-level scale is applied by the caller on the GEMM output).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dequant_nvfp4_bf16_f32(dst: *mut u16, w: *const u8, n_in: u32, n_out: u32) {
    let g = gid8() as u64;
    let per_row = (n_in >> 3) as u64;
    if g >= per_row * n_out as u64 {
        return;
    }
    let row = g / per_row;
    let e = ((g % per_row) as u32) << 3;
    let nb = (e >> 6) as usize;
    let r = (e & 63) as usize;
    let ssb = r >> 4;
    let p = r & 15;
    let wb = w.add(row as usize * (n_in as usize >> 6) * 36 + nb * 36);
    let d = math::ue4m3_half(*wb.add(ssb));
    let sh = if p >= 8 { 4u32 } else { 0u32 };
    let q0 = ld_nc_u32(wb.add(4 + ssb * 8)) >> sh;
    let q1 = ld_nc_u32(wb.add(8 + ssb * 8)) >> sh;
    let v = |q: u32, i: u32| -> f32 { d * fp4_doubled((q >> (8 * i)) & 0x0f) };
    store8(dst, g, [v(q0, 0), v(q0, 1), v(q0, 2), v(q0, 3), v(q1, 0), v(q1, 1), v(q1, 2), v(q1, 3)]);
}

#[inline(always)]
unsafe fn f16_lo(pair: u32) -> f32 {
    super::f16x2_to_f32x2(pair).0
}

#[inline(always)]
unsafe fn f16_hi(pair: u32) -> f32 {
    super::f16x2_to_f32x2(pair).1
}

/// Issue the `cp.async` copies of k-tile `kt` into ring slot `slot`.
#[inline(always)]
unsafe fn load_stage(
    sbase: u32,
    slot: usize,
    a: *const u8,
    w: *const u8,
    m: u32,
    k: u32,
    n_out: u32,
    bm: u32,
    bn: u32,
    kt: u32,
    tid: u32,
) {
    let st = sbase + (slot * STAGE_B) as u32;
    let k0 = kt * BK as u32;
    let mut i = 0u32;
    while i < 4 {
        let id = tid + i * 256; // 0..1024: 0..512 -> A, 512..1024 -> B
        let is_b = id >= 512;
        let cid = id & 511;
        let row = cid >> 2;
        let ch = cid & 3;
        let (base, rows_ok, grow, rstride) =
            if is_b { (w, bn + row < n_out, bn + row, k) } else { (a, bm + row < m, bm + row, k) };
        let src = if rows_ok {
            base.add((grow as usize * rstride as usize + k0 as usize + ch as usize * 8) * 2)
        } else {
            base
        };
        let dst = st + if is_b { (BM * ROW_B) as u32 } else { 0 } + row * ROW_B as u32 + ch * 16;
        cp_async16(dst, src, rows_ok);
        i += 1;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemm_bf16_pipe_f32(
    y: *mut f32,
    a: *const u16,
    w: *const u16,
    m: u32,
    k: u32,
    n_out: u32,
) {
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = tid & 31;
    let warp_m = wid >> 2; // 0..2 -> 64 token rows
    let warp_n = wid & 3; // 0..4 -> 32 weight rows
    let bm = _block_idx_x() as u32 * BM as u32;
    let bn = _block_idx_y() as u32 * BN as u32;
    let sbase = smem_base();
    let nk = k / BK as u32;
    let a8 = a as *const u8;
    let w8 = w as *const u8;

    let mut acc = [[[0u32; 4]; 4]; 4];

    let mut s = 0usize;
    while s < STAGES - 1 {
        if (s as u32) < nk {
            load_stage(sbase, s, a8, w8, m, k, n_out, bm, bn, s as u32, tid);
        }
        cp_async_commit();
        s += 1;
    }

    // ldmatrix lane addressing (see module docs).
    let mi = lane >> 3;
    let lr = lane & 7;
    let a_off = ((warp_m * 64 + (mi & 1) * 8 + lr) as usize * ROW_B + (mi >> 1) as usize * 16) as u32;
    let b_off = (BM * ROW_B + (warp_n * 32 + (mi >> 1) * 8 + lr) as usize * ROW_B + (mi & 1) as usize * 16) as u32;

    let mut kt = 0u32;
    while kt < nk {
        cp_async_wait::<{ STAGES as u32 - 2 }>();
        _syncthreads();
        let nxt = kt + STAGES as u32 - 1;
        if nxt < nk {
            load_stage(sbase, (nxt as usize) % STAGES, a8, w8, m, k, n_out, bm, bn, nxt, tid);
        }
        cp_async_commit();

        let st = sbase + ((kt as usize % STAGES) * STAGE_B) as u32;
        unr!(ks < 2 => {
            let koff = ks as u32 * 32; // 16 bf16 = 32 bytes
            let mut af = [[0u32; 4]; 4];
            unr!(im < 4 => {
                af[im] = ldsm_x4(st + a_off + im as u32 * 16 * ROW_B as u32 + koff);
            });
            let mut bf = [[0u32; 2]; 4];
            unr!(jp < 2 => {
                let r = ldsm_x4(st + b_off + jp as u32 * 16 * ROW_B as u32 + koff);
                bf[2 * jp] = [r[0], r[1]];
                bf[2 * jp + 1] = [r[2], r[3]];
            });
            unr!(im < 4 => {
                unr!(jn < 4 => {
                    acc[im][jn] = mma_bf16(acc[im][jn], af[im], bf[jn]);
                });
            });
        });
        kt += 1;
    }
    cp_async_wait::<0>();

    let g = lane >> 2;
    let t = lane & 3;
    unr!(im < 4 => {
        let r0 = bm + warp_m * 64 + im as u32 * 16 + g;
        unr!(jn < 4 => {
            let col = bn + warp_n * 32 + jn as u32 * 8 + 2 * t;
            if col < n_out {
                if r0 < m {
                    st_v2_f32(y.add(r0 as usize * n_out as usize + col as usize), acc[im][jn][0], acc[im][jn][1]);
                }
                if r0 + 8 < m {
                    st_v2_f32(y.add((r0 + 8) as usize * n_out as usize + col as usize), acc[im][jn][2], acc[im][jn][3]);
                }
            }
        });
    });
}

// ---- 128 x 256 x 32 variant: warp tile 64 x 64 (halves the shared-memory traffic per `mma` and the barriers per
// `mma` vs the 64 x 32 warp tile above) ----

const BN2: usize = 256;
const STAGE2_B: usize = (BM + BN2) * ROW_B; // 30720

#[inline(always)]
unsafe fn load_stage2(
    sbase: u32,
    slot: usize,
    a: *const u8,
    w: *const u8,
    m: u32,
    k: u32,
    n_out: u32,
    bm: u32,
    bn: u32,
    kt: u32,
    tid: u32,
) {
    let st = sbase + (slot * STAGE2_B) as u32;
    let k0 = kt * BK as u32;
    let mut i = 0u32;
    while i < 6 {
        let id = tid + i * 256; // 0..1536: 0..512 -> A (128 rows), 512..1536 -> B (256 rows)
        let is_b = id >= 512;
        let cid = if is_b { id - 512 } else { id };
        let row = cid >> 2;
        let ch = cid & 3;
        let (base, rows_ok, grow) = if is_b { (w, bn + row < n_out, bn + row) } else { (a, bm + row < m, bm + row) };
        let src =
            if rows_ok { base.add((grow as usize * k as usize + k0 as usize + ch as usize * 8) * 2) } else { base };
        let dst = st + if is_b { (BM * ROW_B) as u32 } else { 0 } + row * ROW_B as u32 + ch * 16;
        cp_async16(dst, src, rows_ok);
        i += 1;
    }
}

/// Same contract as `gemm_bf16_pipe_f32` with CTA tile 128 x 256: `grid = (ceil(m / 128), ceil(n_out / 256))`,
/// `block = 256` (8 warps 2 x 4, warp tile 64 x 64), dynamic shared memory `3 * 30720` bytes.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemm_bf16_pipe256_f32(
    y: *mut f32,
    a: *const u16,
    w: *const u16,
    m: u32,
    k: u32,
    n_out: u32,
) {
    gemm_pipe256_core::<false>(y, a, w, m, k, n_out);
}

/// FP16 twin of `gemm_bf16_pipe256_f32` (`a` = f16 activations from `cvt_f32_f16_f32`, `w` = raw f16 weights).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemm_f16_pipe256_f32(
    y: *mut f32,
    a: *const u16,
    w: *const u16,
    m: u32,
    k: u32,
    n_out: u32,
) {
    gemm_pipe256_core::<true>(y, a, w, m, k, n_out);
}

/// `dst[i] = f16(src[i])`, one thread per element (round-to-nearest-even, saturating to +-65504 is NOT applied).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cvt_f32_f16_f32(dst: *mut u16, src: *const f32, n: u32) {
    let i = _block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32;
    if i < n {
        let bits: u32;
        core::arch::asm!(
            "{{ .reg .b16 %h; cvt.rn.f16.f32 %h, {x}; cvt.u32.u16 {o}, %h; }}",
            x = in(reg32) (*src.add(i as usize)).to_bits(),
            o = out(reg32) bits,
            options(pure, nomem, nostack),
        );
        *dst.add(i as usize) = bits as u16;
    }
}

#[inline(always)]
unsafe fn gemm_pipe256_core<const F16: bool>(y: *mut f32, a: *const u16, w: *const u16, m: u32, k: u32, n_out: u32) {
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = tid & 31;
    let warp_m = wid >> 2;
    let warp_n = wid & 3; // 64 weight rows each
    let bm = _block_idx_x() as u32 * BM as u32;
    let bn = _block_idx_y() as u32 * BN2 as u32;
    let sbase = smem_base();
    let nk = k / BK as u32;
    let a8 = a as *const u8;
    let w8 = w as *const u8;

    let mut acc = [[[0u32; 4]; 8]; 4];

    let mut s = 0usize;
    while s < STAGES - 1 {
        if (s as u32) < nk {
            load_stage2(sbase, s, a8, w8, m, k, n_out, bm, bn, s as u32, tid);
        }
        cp_async_commit();
        s += 1;
    }

    let mi = lane >> 3;
    let lr = lane & 7;
    let a_off = ((warp_m * 64 + (mi & 1) * 8 + lr) as usize * ROW_B + (mi >> 1) as usize * 16) as u32;
    let b_off = (BM * ROW_B + (warp_n * 64 + (mi >> 1) * 8 + lr) as usize * ROW_B + (mi & 1) as usize * 16) as u32;

    let mut kt = 0u32;
    while kt < nk {
        cp_async_wait::<{ STAGES as u32 - 2 }>();
        _syncthreads();
        let nxt = kt + STAGES as u32 - 1;
        if nxt < nk {
            load_stage2(sbase, (nxt as usize) % STAGES, a8, w8, m, k, n_out, bm, bn, nxt, tid);
        }
        cp_async_commit();

        let st = sbase + ((kt as usize % STAGES) * STAGE2_B) as u32;
        unr!(ks < 2 => {
            let koff = ks as u32 * 32;
            let mut bf = [[0u32; 2]; 8];
            unr!(jp < 4 => {
                let r = ldsm_x4(st + b_off + jp as u32 * 16 * ROW_B as u32 + koff);
                bf[2 * jp] = [r[0], r[1]];
                bf[2 * jp + 1] = [r[2], r[3]];
            });
            unr!(im < 4 => {
                let af = ldsm_x4(st + a_off + im as u32 * 16 * ROW_B as u32 + koff);
                unr!(jn < 8 => {
                    acc[im][jn] =
                        if F16 { mma_f16(acc[im][jn], af, bf[jn]) } else { mma_bf16(acc[im][jn], af, bf[jn]) };
                });
            });
        });
        kt += 1;
    }
    cp_async_wait::<0>();

    let g = lane >> 2;
    let t = lane & 3;
    unr!(im < 4 => {
        let r0 = bm + warp_m * 64 + im as u32 * 16 + g;
        unr!(jn < 8 => {
            let col = bn + warp_n * 64 + jn as u32 * 8 + 2 * t;
            if col < n_out {
                if r0 < m {
                    st_v2_f32(y.add(r0 as usize * n_out as usize + col as usize), acc[im][jn][0], acc[im][jn][1]);
                }
                if r0 + 8 < m {
                    st_v2_f32(y.add((r0 + 8) as usize * n_out as usize + col as usize), acc[im][jn][2], acc[im][jn][3]);
                }
            }
        });
    });
}
