//! `extern "ptx-kernel"` entry points of the Inkling-2 kernels. The bodies are the portable
//! functions in `crate::ink` (also run on the host emulator by `tests/ink_emul.rs`); this file only
//! adds the elementwise global-thread-id guard and the C ABI.

#![allow(clippy::too_many_arguments)]

use crate::ink;
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn gid() -> usize {
    (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_mix_f32(
    ptrs: *const u64,
    n_q: u32,
    n_blocks: u32,
    cur: *const f32,
    query: *const f32,
    m: u32,
    h: u32,
    eps: f32,
) {
    ink::k_mix(ptrs, n_q, n_blocks, cur, query, m, h, eps)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_cat_norm2_f32(
    out: *mut f32,
    a: *const f32,
    b: *const f32,
    m: u32,
    h: u32,
    eps: f32,
) {
    ink::k_cat_norm2(out, a, b, m, h, eps)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_ctrl_apply_f32(
    out: *mut f32,
    cur: *const f32,
    msg: *const f32,
    gain: *const f32,
    forget: *const f32,
    n: u32,
) {
    let i = gid();
    if i < n as usize {
        ink::e_ctrl_apply(i, out, cur, msg, gain, forget);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_situ_f32(
    mid: *mut f32,
    gu: *const f32,
    n: u32,
    n_ff: u32,
    beta: f32,
    lin_beta: f32,
) {
    let i = gid();
    if i < n as usize {
        ink::e_situ(i, mid, gu, n_ff, beta, lin_beta);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_gather_rows_f32(out: *mut f32, x: *const f32, idx: *const u32, n: u32, h: u32) {
    let i = gid();
    if i < n as usize {
        ink::e_gather_rows(i, out, x, idx, h);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_scatter_add_w_f32(
    out: *mut f32,
    y: *const f32,
    idx: *const u32,
    w: *const f32,
    n: u32,
    h: u32,
) {
    let i = gid();
    if i < n as usize {
        ink::e_scatter_add_w(i, out, y, idx, w, h);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_convolve_f32(
    out: *mut f32,
    cur: *const f32,
    weight: *const f32,
    dyn_taps: *const f32,
    state_ptrs: *const u64,
    hist_off: u32,
    item_start: *const u32,
    item_len: *const u32,
    n_ch: u32,
    n_conv: u32,
    n_heads_dyn: u32,
    t_chunk: u32,
    n_slices: u32,
) {
    ink::k_convolve(
        out,
        cur,
        weight,
        dyn_taps,
        state_ptrs,
        hist_off,
        item_start,
        item_len,
        n_ch,
        n_conv,
        n_heads_dyn,
        t_chunk,
        n_slices,
    )
}

/// Two [`ink_convolve_f32`] jobs of identical shape in one launch (`blockIdx.z` selects the job): the
/// K and V short convolutions of a layer. Decode / short chunks only (`t_chunk = 0`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_convolve2_f32(
    out0: *mut f32,
    cur0: *const f32,
    weight0: *const f32,
    dyn0: *const f32,
    hist_off0: u32,
    out1: *mut f32,
    cur1: *const f32,
    weight1: *const f32,
    dyn1: *const f32,
    hist_off1: u32,
    state_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    n_ch: u32,
    n_conv: u32,
    n_heads_dyn: u32,
) {
    if _block_idx_z() == 0 {
        ink::k_convolve(
            out0,
            cur0,
            weight0,
            dyn0,
            state_ptrs,
            hist_off0,
            item_start,
            item_len,
            n_ch,
            n_conv,
            n_heads_dyn,
            0,
            1,
        )
    } else {
        ink::k_convolve(
            out1,
            cur1,
            weight1,
            dyn1,
            state_ptrs,
            hist_off1,
            item_start,
            item_len,
            n_ch,
            n_conv,
            n_heads_dyn,
            0,
            1,
        )
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_conv_hist_f32(
    cur: *const f32,
    state_ptrs: *const u64,
    hist_off: u32,
    item_start: *const u32,
    item_len: *const u32,
    n_ch: u32,
    n_conv: u32,
) {
    ink::k_conv_hist(cur, state_ptrs, hist_off, item_start, item_len, n_ch, n_conv)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_l2_clip_f32(
    data: *mut f32,
    scale: *const f32,
    tau: *const f32,
    n_heads: u32,
    vec_dim: u32,
    thr: f32,
) {
    ink::k_l2_clip(data, scale, tau, n_heads, vec_dim, thr)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_attn_f32(
    out: *mut f32,
    q: *const f32,
    r_cur: *const f32,
    sinks: *const f32,
    rel_bias: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_tables: *const u32,
    tok_item: *const u32,
    tok_pos: *const u32,
    max_blocks: u32,
    block_size: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    n_extent: u32,
    window: u32,
    scale: f32,
    kv_dtype: u32,
) {
    ink::k_attn(
        out,
        q,
        r_cur,
        sinks,
        rel_bias,
        k_pool,
        v_pool,
        block_tables,
        tok_item,
        tok_pos,
        max_blocks,
        block_size,
        n_q_heads,
        n_kv_heads,
        head_dim,
        n_rel,
        n_extent,
        window,
        scale,
        kv_dtype,
    )
}
