//! `extern "ptx-kernel"` entry points of the MiMo-V2 kernels (bodies: `crate::mimo`, host-emulated by
//! `tests/mimo_emul.rs`).

#![allow(clippy::too_many_arguments)]

use crate::mimo;
use core::arch::nvptx::*;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_prep_f32(
    q_out: *mut f32,
    k_pool: *mut u8,
    v_pool: *mut u8,
    qkv: *const f32,
    cos: *const f32,
    sin: *const f32,
    slots: *const u32,
    n_q: u32,
    n_kv: u32,
    hd_k: u32,
    hd_v: u32,
    rope: u32,
    kv_dtype: u32,
) {
    mimo::k_prep(q_out, k_pool, v_pool, qkv, cos, sin, slots, n_q, n_kv, hd_k, hd_v, rope, kv_dtype)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_attn_f32(
    out: *mut f32,
    q: *const f32,
    sinks: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_tables: *const u32,
    tok_item: *const u32,
    tok_pos: *const u32,
    max_blocks: u32,
    block_size: u32,
    n_q: u32,
    n_kv: u32,
    hd_k: u32,
    hd_v: u32,
    window: u32,
    scale: f32,
    kv_dtype: u32,
) {
    mimo::k_attn(
        out,
        q,
        sinks,
        k_pool,
        v_pool,
        block_tables,
        tok_item,
        tok_pos,
        max_blocks,
        block_size,
        n_q,
        n_kv,
        hd_k,
        hd_v,
        window,
        scale,
        kv_dtype,
    )
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_route_f32(
    ids: *mut u32,
    wts: *mut f32,
    logits: *const f32,
    bias: *const f32,
    n_exp: u32,
    top_k: u32,
    sigmoid: u32,
    norm: u32,
    scale: f32,
) {
    mimo::k_route(ids, wts, logits, bias, n_exp, top_k, sigmoid, norm, scale)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_gather_rows_f32(dst: *mut f32, src: *const f32, idx: *const u32, dim: u32) {
    mimo::k_gather_rows(dst, src, idx, dim)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_scatter_add_f32(
    dst: *mut f32,
    src: *const f32,
    idx: *const u32,
    w: *const f32,
    dim: u32,
) {
    mimo::k_scatter_add(dst, src, idx, w, dim)
}

/// `out[i] = a[i] + s * b[i]` (residual add with the attention value scale folded in).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_scale_add_f32(out: *mut f32, a: *const f32, b: *const f32, s: f32, n: u32) {
    let i = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if i < n as usize {
        *out.add(i) = *a.add(i) + s * *b.add(i);
    }
}
