//! `NemoChonk` post-all-reduce fusion: the residual (hyper-connection) write of a block's
//! reduced output fused with the next consumer's readout + RMSNorm — the decode-time
//! "all-reduce -> residual add -> RMSNorm" chain that FlashInfer `trtllm_allreduce_fusion`,
//! SGLang's fused `add_rmsnorm` and vLLM's `AllReduceFusionPass` collapse into one kernel
//! (here the all-reduce itself stays in `tp.rs`; this fuses everything after it).
//!
//! `nc_hc_write_read2_norm_f32` = `nc_hc_write_f32` + one or two `nc_hc_read_norm_f32`
//! over the freshly written streams: the same per-element write mix and readout arithmetic
//! (non-contractible `mul.rn` / `add.rn`), so streams and readout are bit-identical; launched
//! with the same 256 threads the sum-of-squares tree (and so the norms) is bit-identical too
//! (the host launches 1024 threads for latency: norms then differ by reduction order only).
//! Readout `b` (optional, `norm_b` non-null) is the `NemoChonk` MoE shortcut readout
//! (`hc_moe_read` + `pre_exp_norm`); readout `a` is the mixer / FFN input readout.

use crate::math;
use core::arch::nvptx::*;

macro_rules! u4 {
    ($v:ident, $lim:expr, $body:block) => {{
        { let $v: usize = 0; if $v < $lim $body }
        { let $v: usize = 1; if $v < $lim $body }
        { let $v: usize = 2; if $v < $lim $body }
        { let $v: usize = 3; if $v < $lim $body }
    }};
}

#[inline(always)]
unsafe fn pick(s0: *mut f32, s1: *mut f32, s2: *mut f32, s3: *mut f32, j: usize) -> *mut f32 {
    match j {
        0 => s0,
        1 => s1,
        2 => s2,
        _ => s3,
    }
}

/// Readout of in-register stream values, exactly `nc_fused::hc_read_one`'s order.
#[inline(always)]
fn read4(y: &[f32; 4], nc: usize, mask: u32, c: &[f32; 4]) -> f32 {
    let mut v = y[0] * c[0];
    u4!(j, nc, {
        if j >= 1 && mask & (1 << j) != 0 {
            v += y[j] * c[j];
        }
    });
    v
}

/// Per row (`grid = (n_rows, 1, 1)`, `block = (bd, 1, 1)`, `bd` a power of two `<= 1024`):
/// 1. in-place write mix `s_o = sum_j m[o][j] * s_j + w[o] * branch` (as `nc_hc_write_f32`);
/// 2. readout `a` of the new streams -> `read_a` (nullable) and `norm_a = a * rms(a) * wa`;
/// 3. if `norm_b` is non-null, readout `b` -> `norm_b = b * rms(b) * wb`.
#[no_mangle]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub unsafe extern "ptx-kernel" fn nc_hc_write_read2_norm_f32(
    s0: *mut f32,
    s1: *mut f32,
    s2: *mut f32,
    s3: *mut f32,
    branch: *const f32,
    n_rows: u32,
    dim: u32,
    n_streams: u32,
    mask: u32,
    wmask: u32,
    m00: f32,
    m01: f32,
    m02: f32,
    m03: f32,
    m10: f32,
    m11: f32,
    m12: f32,
    m13: f32,
    m20: f32,
    m21: f32,
    m22: f32,
    m23: f32,
    m30: f32,
    m31: f32,
    m32: f32,
    m33: f32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    mask_a: u32,
    ca0: f32,
    ca1: f32,
    ca2: f32,
    ca3: f32,
    wa: *const f32,
    norm_a: *mut f32,
    read_a: *mut f32,
    mask_b: u32,
    cb0: f32,
    cb1: f32,
    cb2: f32,
    cb3: f32,
    wb: *const f32,
    norm_b: *mut f32,
    eps: f32,
) {
    let row = _block_idx_x() as u32;
    if row >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let base = (row * dim) as usize;
    let nc = n_streams as usize;
    let m = [[m00, m01, m02, m03], [m10, m11, m12, m13], [m20, m21, m22, m23], [m30, m31, m32, m33]];
    let wv = [w0, w1, w2, w3];
    let ca = [ca0, ca1, ca2, ca3];
    let cb = [cb0, cb1, cb2, cb3];
    let two = !norm_b.is_null();
    let mut ssa = 0.0f32;
    let mut ssb = 0.0f32;
    let mut j = t;
    while j < dim {
        let i = base + j as usize;
        let mut x = [0.0f32; 4];
        u4!(q, nc, {
            x[q] = *pick(s0, s1, s2, s3, q).add(i);
        });
        let br = *branch.add(i);
        let mut y = [0.0f32; 4];
        u4!(o, nc, {
            let mut v = 0.0f32;
            let mut init = false;
            u4!(q, nc, {
                if mask & (1 << (o * 4 + q)) != 0 {
                    if init {
                        v += x[q] * m[o][q];
                    } else {
                        v = x[q] * m[o][q];
                        init = true;
                    }
                }
            });
            if wmask & (1 << o) != 0 {
                v += br * wv[o];
            }
            y[o] = v;
        });
        u4!(o, nc, {
            *pick(s0, s1, s2, s3, o).add(i) = y[o];
        });
        let a = read4(&y, nc, mask_a, &ca);
        if !read_a.is_null() {
            *read_a.add(i) = a;
        }
        ssa += a * a;
        if two {
            let b = read4(&y, nc, mask_b, &cb);
            ssb += b * b;
        }
        j += bd;
    }
    let red = super::smem_f32();
    *red.add(t as usize) = ssa;
    *red.add((bd + t) as usize) = ssb;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            *red.add(t as usize) += *red.add((t + step) as usize);
            *red.add((bd + t) as usize) += *red.add((bd + t + step) as usize);
        }
        _syncthreads();
        step >>= 1;
    }
    let scale_a = math::rms_scale(*red.add(0), dim as f32, eps);
    let scale_b = math::rms_scale(*red.add(bd as usize), dim as f32, eps);
    // Each thread re-reads only the stream elements it wrote itself (same `j` stride).
    let mut j = t;
    while j < dim {
        let i = base + j as usize;
        let mut y = [0.0f32; 4];
        u4!(q, nc, {
            y[q] = *pick(s0, s1, s2, s3, q).add(i);
        });
        *norm_a.add(i) = read4(&y, nc, mask_a, &ca) * scale_a * *wa.add(j as usize);
        if two {
            *norm_b.add(i) = read4(&y, nc, mask_b, &cb) * scale_b * *wb.add(j as usize);
        }
        j += bd;
    }
}

/// Multi-sequence / single-sequence speculative-verify `GDP` kernel with per-token state snapshots.
///
/// Identical arithmetic to `gdp_fused_tokens_f32` (so outputs and states are bit-identical to
/// running single-token decode step-by-step), generalized to `n_seqs >= 1` packed sequences with
/// variable token counts via CSR offsets `row_starts[0..=n_seqs]`:
/// - CTA `g` handles `(seq = g / nh_sh, h = g % nh_sh)` and loops `ti = row_starts[seq]..row_starts[seq + 1]`.
/// - Right BEFORE updating the live `(conv_state, delta_state)` for token `ti`, when `snap_conv` /
///   `snap_delta` are non-null, CTA `(seq, h)` writes head `h`'s slice of the current live state
///   into row `ti` of the snapshot buffer (`snap_conv[ti]`, `snap_delta[ti]`).
/// - Consequently, for any sequence `seq` spanning rows `[r0 .. r0 + m)`:
///   * `snap[r0 + n_keep]` holds the bit-exact `(conv_state, delta_state)` after `n_keep` tokens
///     for every `0 <= n_keep < m` (including `n_keep == 0` = pre-verify state);
///   * the live `(conv_state, delta_state)` after the launch holds `n_keep == m` (full accept).
///   On partial MTP rejection (`truncate_seq`), restoring `snap[r0 + n_keep]` eliminates full-model
///   replay completely.
///
/// Launch: `grid = (n_seqs * nh_sh, 1, 1)`, `block = (128, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn nc_gdp_verify_snap_f32(
    v_out: *mut f32,
    qkvg_all: *const f32,
    ab_all: *const f32,
    conv_w: *const f32,
    conv_b: *const f32,
    a_neg_exp: *const f32,
    dt_bias: *const f32,
    conv_state_ptrs: *const u64,
    delta_state_ptrs: *const u64,
    row_starts: *const u32,
    snap_conv: *mut f32,
    snap_delta: *mut f32,
    n_seqs: u32,
    nh_sh: u32,
    num_hh: u32,
    head_k: u32,
    head_v: u32,
    kernel_size: u32,
    has_decay_min: u32,
    decay_min: f32,
) {
    let nh = nh_sh as usize;
    let ns = n_seqs as usize;
    let nhh = num_hh as usize;
    if nh == 0 || ns == 0 || nhh == 0 {
        return;
    }
    let g = _block_idx_x() as usize;
    if g >= ns * nh {
        return;
    }
    let seq = g / nh;
    let h = g % nh;
    let ti_start = *row_starts.add(seq) as usize;
    let ti_end = *row_starts.add(seq + 1) as usize;
    if ti_start >= ti_end {
        return;
    }

    let t = _thread_idx_x() as usize;
    let bd = _block_dim_x() as usize;
    let wid = t >> 5;
    let lane = t & 31;
    let hk = head_k as usize;
    let hv = head_v as usize;

    let q_dim = nh * hk;
    let k_dim = nhh * q_dim;
    let v_dim = nhh * nh * hv;
    let gate_dim = nh * hv;
    let conv_dim = q_dim + k_dim + v_dim;
    let total_qkvg = conv_dim + gate_dim;
    let ab_dim = nh + nhh * nh;

    let ks = kernel_size as usize;
    let hist = ks.saturating_sub(1);
    let has_cw = !conv_w.is_null();
    let has_cb = !conv_b.is_null();
    let has_dmin = has_decay_min != 0;
    let save_conv = !snap_conv.is_null() && hist > 0;
    let save_delta = !snap_delta.is_null();

    let conv_state = (*conv_state_ptrs.add(seq)) as *mut f32;
    let delta_state = (*delta_state_ptrs.add(seq)) as *mut f32;
    let a_val = *a_neg_exp.add(h);
    let dt_b = *dt_bias.add(h);
    let state_h = hk * hv;
    let state_all = nh * state_h;
    let conv_elems = hist * conv_dim;
    let s_base = h * state_h;
    let q_scale = 1.0 / math::sqrtf(hk as f32);

    let sm = super::smem_f32();
    let q_sm = sm.add(16);
    let k_sm = q_sm.add(hk);
    let v_sm = k_sm.add(hk);

    let conv_chan = |c: usize, qkvg_row: *const f32| -> f32 {
        let xv = *qkvg_row.add(c);
        if has_cw {
            let mut acc = if has_cb { *conv_b.add(c) } else { 0.0 };
            let mut tap = 0usize;
            while tap < hist {
                acc += *conv_state.add(tap * conv_dim + c) * *conv_w.add(c * ks + tap);
                tap += 1;
            }
            acc += xv * *conv_w.add(c * ks + hist);
            let mut s = 0usize;
            while s + 1 < hist {
                *conv_state.add(s * conv_dim + c) = *conv_state.add((s + 1) * conv_dim + c);
                s += 1;
            }
            if hist > 0 {
                *conv_state.add((hist - 1) * conv_dim + c) = xv;
            }
            math::silu_one(acc)
        } else {
            math::silu_one(xv)
        }
    };

    let mut ti = ti_start;
    while ti < ti_end {
        // 0. Snapshot live (conv_state, delta_state) for head `h` BEFORE processing token `ti`.
        if save_conv {
            let sc = snap_conv.add(ti * conv_elems);
            let mut tap = 0usize;
            while tap < hist {
                let row_off = tap * conv_dim;
                let mut i = t;
                while i < hk {
                    let c = row_off + h * hk + i;
                    *sc.add(c) = *conv_state.add(c);
                    i += bd;
                }
                let mut r = 0usize;
                while r < nhh {
                    let k_off = row_off + q_dim + (r * nh + h) * hk;
                    let mut i = t;
                    while i < hk {
                        *sc.add(k_off + i) = *conv_state.add(k_off + i);
                        i += bd;
                    }
                    let v_off = row_off + q_dim + k_dim + (r * nh + h) * hv;
                    let mut j = t;
                    while j < hv {
                        *sc.add(v_off + j) = *conv_state.add(v_off + j);
                        j += bd;
                    }
                    r += 1;
                }
                tap += 1;
            }
        }
        if save_delta {
            let sd = snap_delta.add(ti * state_all + s_base);
            let mut idx = t;
            while idx < state_h {
                *sd.add(idx) = *delta_state.add(s_base + idx);
                idx += bd;
            }
        }
        if save_conv || save_delta {
            _syncthreads();
        }

        let qkvg_row = qkvg_all.add(ti * total_qkvg);
        let ab_row = ab_all.add(ti * ab_dim);

        // 1. Convolve & L2-normalize head `h`'s `q` channels.
        let mut qs = 0.0f32;
        let mut i = t;
        while i < hk {
            let qv = conv_chan(h * hk + i, qkvg_row);
            *q_sm.add(i) = qv;
            qs += qv * qv;
            i += bd;
        }
        let q_wsum = super::warp_sum_f32(qs);
        if lane == 0 {
            *sm.add(wid) = q_wsum;
        }
        _syncthreads();
        if t == 0 {
            let qt = *sm.add(0) + *sm.add(1) + *sm.add(2) + *sm.add(3);
            let qn = math::sqrtf(qt);
            *sm.add(8) = q_scale / (if qn > 1e-6 { qn } else { 1e-6 });
            *sm.add(10) = math::compute_gdp_decay(a_val, *ab_row.add(h), dt_b, has_dmin, decay_min);
        }
        _syncthreads();
        let q_inv = *sm.add(8);
        let alpha_0 = *sm.add(10);
        let mut i = t;
        while i < hk {
            *q_sm.add(i) *= q_inv;
            i += bd;
        }
        _syncthreads();

        // 2. Execute all `num_hh` Householder delta-rule steps on `delta_state[h, :, :]`.
        let mut r = 0usize;
        while r < nhh {
            let k_chan0 = q_dim + (r * nh + h) * hk;
            let mut ks_sum = 0.0f32;
            let mut i = t;
            while i < hk {
                let kv = conv_chan(k_chan0 + i, qkvg_row);
                *k_sm.add(i) = kv;
                ks_sum += kv * kv;
                i += bd;
            }
            let v_chan0 = q_dim + k_dim + (r * nh + h) * hv;
            let mut j = t;
            while j < hv {
                *v_sm.add(j) = conv_chan(v_chan0 + j, qkvg_row);
                j += bd;
            }
            let k_wsum = super::warp_sum_f32(ks_sum);
            if lane == 0 {
                *sm.add(4 + wid) = k_wsum;
            }
            _syncthreads();
            if t == 0 {
                let kt = *sm.add(4) + *sm.add(5) + *sm.add(6) + *sm.add(7);
                let kn = math::sqrtf(kt);
                *sm.add(9) = 1.0 / (if kn > 1e-6 { kn } else { 1e-6 });
                *sm.add(11) = math::sigmoid_one(*ab_row.add(nh + r * nh + h));
            }
            _syncthreads();
            let k_inv = *sm.add(9);
            let beta_r = *sm.add(11);
            let mut i = t;
            while i < hk {
                *k_sm.add(i) *= k_inv;
                i += bd;
            }
            _syncthreads();

            let is_last = r + 1 == nhh;
            let mut j = t;
            while j < hv {
                let mut pred = 0.0f32;
                let mut ii = 0usize;
                while ii < hk {
                    let idx = s_base + ii * hv + j;
                    let sv = if r == 0 { *delta_state.add(idx) * alpha_0 } else { *delta_state.add(idx) };
                    pred += sv * *k_sm.add(ii);
                    ii += 1;
                }
                let delta = beta_r * (*v_sm.add(j) - pred);
                let mut o = 0.0f32;
                let mut ii2 = 0usize;
                while ii2 < hk {
                    let idx = s_base + ii2 * hv + j;
                    let base_sv = if r == 0 { *delta_state.add(idx) * alpha_0 } else { *delta_state.add(idx) };
                    let sv = base_sv + *k_sm.add(ii2) * delta;
                    *delta_state.add(idx) = sv;
                    if is_last {
                        o += sv * *q_sm.add(ii2);
                    }
                    ii2 += 1;
                }
                if is_last {
                    *v_out.add(ti * gate_dim + h * hv + j) = o;
                }
                j += bd;
            }
            _syncthreads();
            r += 1;
        }

        ti += 1;
    }
}

/// Batched D2D copy of `n_copies` contiguous f32 buffers in ONE kernel launch:
/// `dst[c][0..lens[c]] = src[c][0..lens[c]]` for `c in 0..n_copies`.
/// Used by `NemoChonkBackend::truncate_seq` to restore all GDP layers' `(conv_state, delta_state)`
/// from a verify snapshot slot in ~5–10 us instead of 60–80 separate `cuMemcpyDtoDAsync` calls.
///
/// Launch: `grid = (n_copies, blocks_per_copy, 1)`, `block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nc_copy_multi_f32(
    dst_ptrs: *const u64,
    src_ptrs: *const u64,
    lens: *const u32,
    n_copies: u32,
) {
    let c = _block_idx_x() as u32;
    if c >= n_copies {
        return;
    }
    let n = *lens.add(c as usize) as usize;
    let dst = (*dst_ptrs.add(c as usize)) as *mut f32;
    let src = (*src_ptrs.add(c as usize)) as *const f32;
    let stride = (_grid_dim_y() as usize) * (_block_dim_x() as usize);
    let mut i = (_block_idx_y() as usize) * (_block_dim_x() as usize) + (_thread_idx_x() as usize);
    while i < n {
        *dst.add(i) = *src.add(i);
        i += stride;
    }
}

/// Fused hyper-connection write + 1 or 2 readouts + RMSNorm + optional `ActQ8` quantization
/// (`act_a`, `act_b` nullable, requires `dim % 32 == 0` and `block_dim % 32 == 0`).
///
/// Identical write-mix and RMSNorm arithmetic to `nc_hc_write_read2_norm_f32`; during the second
/// pass, each warp already holds a contiguous 32-element block `(blk = j >> 5)` of `norm_a`
/// (and `norm_b`), so it quantizes directly in registers via `warp_quantize_q8_store` — collapsing
/// `hc_write + next_hc_read + rms_norm + quantize_act_q8` (for both mixer and MoE shortcut inputs)
/// into ONE kernel launch for all `1 <= n_rows <= 64`.
#[no_mangle]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub unsafe extern "ptx-kernel" fn nc_hc_write_read2_norm_quant_f32(
    s0: *mut f32,
    s1: *mut f32,
    s2: *mut f32,
    s3: *mut f32,
    branch: *const f32,
    n_rows: u32,
    dim: u32,
    n_streams: u32,
    mask: u32,
    wmask: u32,
    m00: f32,
    m01: f32,
    m02: f32,
    m03: f32,
    m10: f32,
    m11: f32,
    m12: f32,
    m13: f32,
    m20: f32,
    m21: f32,
    m22: f32,
    m23: f32,
    m30: f32,
    m31: f32,
    m32: f32,
    m33: f32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    mask_a: u32,
    ca0: f32,
    ca1: f32,
    ca2: f32,
    ca3: f32,
    wa: *const f32,
    norm_a: *mut f32,
    read_a: *mut f32,
    mask_b: u32,
    cb0: f32,
    cb1: f32,
    cb2: f32,
    cb3: f32,
    wb: *const f32,
    norm_b: *mut f32,
    eps: f32,
    act_a: *mut u8,
    act_b: *mut u8,
) {
    let row = _block_idx_x() as u32;
    if row >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let lane = t & 31;
    let base = (row * dim) as usize;
    let nc = n_streams as usize;
    let m = [[m00, m01, m02, m03], [m10, m11, m12, m13], [m20, m21, m22, m23], [m30, m31, m32, m33]];
    let wv = [w0, w1, w2, w3];
    let ca = [ca0, ca1, ca2, ca3];
    let cb = [cb0, cb1, cb2, cb3];
    let two = !norm_b.is_null();
    let mut ssa = 0.0f32;
    let mut ssb = 0.0f32;
    let mut j = t;
    while j < dim {
        let i = base + j as usize;
        let mut x = [0.0f32; 4];
        u4!(q, nc, {
            x[q] = *pick(s0, s1, s2, s3, q).add(i);
        });
        let br = *branch.add(i);
        let mut y = [0.0f32; 4];
        u4!(o, nc, {
            let mut v = 0.0f32;
            let mut init = false;
            u4!(q, nc, {
                if mask & (1 << (o * 4 + q)) != 0 {
                    if init {
                        v += x[q] * m[o][q];
                    } else {
                        v = x[q] * m[o][q];
                        init = true;
                    }
                }
            });
            if wmask & (1 << o) != 0 {
                v += br * wv[o];
            }
            y[o] = v;
        });
        u4!(o, nc, {
            *pick(s0, s1, s2, s3, o).add(i) = y[o];
        });
        let a = read4(&y, nc, mask_a, &ca);
        if !read_a.is_null() {
            *read_a.add(i) = a;
        }
        ssa += a * a;
        if two {
            let b = read4(&y, nc, mask_b, &cb);
            ssb += b * b;
        }
        j += bd;
    }
    let red = super::smem_f32();
    *red.add(t as usize) = ssa;
    *red.add((bd + t) as usize) = ssb;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            *red.add(t as usize) += *red.add((t + step) as usize);
            *red.add((bd + t) as usize) += *red.add((bd + t + step) as usize);
        }
        _syncthreads();
        step >>= 1;
    }
    let scale_a = math::rms_scale(*red.add(0), dim as f32, eps);
    let scale_b = math::rms_scale(*red.add(bd as usize), dim as f32, eps);
    let q_ok = (dim & 31) == 0 && (bd & 31) == 0;
    let do_act_a = q_ok && !act_a.is_null();
    let do_act_b = two && q_ok && !act_b.is_null();
    let row_blk_base = (row as usize) * ((dim >> 5) as usize);
    let mut j = t;
    while j < dim {
        let i = base + j as usize;
        let mut y = [0.0f32; 4];
        u4!(q, nc, {
            y[q] = *pick(s0, s1, s2, s3, q).add(i);
        });
        let na = read4(&y, nc, mask_a, &ca) * scale_a * *wa.add(j as usize);
        *norm_a.add(i) = na;
        if do_act_a {
            let blk = row_blk_base + (j >> 5) as usize;
            super::fused_ops::warp_quantize_q8_store(act_a.add(blk * 40), lane, na);
        }
        if two {
            let nb = read4(&y, nc, mask_b, &cb) * scale_b * *wb.add(j as usize);
            *norm_b.add(i) = nb;
            if do_act_b {
                let blk = row_blk_base + (j >> 5) as usize;
                super::fused_ops::warp_quantize_q8_store(act_b.add(blk * 40), lane, nb);
            }
        }
        j += bd;
    }
}

/// Gather `n_rows` f32 rows of width `dim`: `dst[r, :] = src[row_idx[r], :]`.
/// Used both to pull GPU-resident main-model hiddens out of `MtpHead::h_ring` into the MTP
/// sync pass and to extract per-sequence last-row hiddens from `ws.mtp_x` into `MtpHead::prev_h`.
///
/// Launch: `grid = (n_rows, 1, 1)`, `block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nc_mtp_gather_h_f32(
    dst: *mut f32,
    src: *const f32,
    row_idx: *const u32,
    n_rows: u32,
    dim: u32,
) {
    let r = _block_idx_x() as u32;
    if r >= n_rows {
        return;
    }
    let d = dim as usize;
    let src_r = *row_idx.add(r as usize) as usize;
    let dst_row = dst.add(r as usize * d);
    let src_row = src.add(src_r * d);
    let bd = _block_dim_x() as usize;
    let mut i = _thread_idx_x() as usize;
    while i < d {
        *dst_row.add(i) = *src_row.add(i);
        i += bd;
    }
}

/// Scatter `n_rows` f32 rows of width `dim`: `dst[dst_row_idx[r], :] = src[r, :]`.
/// Used to record main-model `read_buf` / `last_x` rows directly into `MtpHead::h_ring` on GPU
/// with zero host D2H/H2D round-trips.
///
/// Launch: `grid = (n_rows, 1, 1)`, `block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nc_mtp_scatter_h_f32(
    dst: *mut f32,
    src: *const f32,
    dst_row_idx: *const u32,
    n_rows: u32,
    dim: u32,
) {
    let r = _block_idx_x() as u32;
    if r >= n_rows {
        return;
    }
    let d = dim as usize;
    let dst_r = *dst_row_idx.add(r as usize) as usize;
    let dst_row = dst.add(dst_r * d);
    let src_row = src.add(r as usize * d);
    let bd = _block_dim_x() as usize;
    let mut i = _thread_idx_x() as usize;
    while i < d {
        *dst_row.add(i) = *src_row.add(i);
        i += bd;
    }
}

/// Floats per rank in the packed cross-rank MTP argmax buffer (matches `nc_graph.rs::NC_PACK`).
const NC_PACK_BATCH: usize = 8;

/// Batched version of `nc_mtp_pack_best`: packs `b_n` sequences' shard argmax `(val, id)` into
/// `out[0 .. b_n * NC_PACK_BATCH * world]` using exact BF16-safe base-256 digits.
///
/// Launch: `grid = (b_n, 1, 1)`, `block = (32, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nc_mtp_pack_best_batch_f32(
    out: *mut f32,
    best_ids: *const u32,
    best_vals: *const f32,
    b_n: u32,
    gi: u32,
    world: u32,
) {
    let row = _block_idx_x() as u32;
    if row >= b_n {
        return;
    }
    let t = _thread_idx_x() as usize;
    let row_stride = NC_PACK_BATCH * world as usize;
    let row_out = out.add(row as usize * row_stride);
    let mut i = t;
    while i < row_stride {
        *row_out.add(i) = 0.0;
        i += 32;
    }
    _syncthreads();
    if t == 0 {
        let base = row_out.add(NC_PACK_BATCH * gi as usize);
        let vb = (*best_vals.add(row as usize)).to_bits();
        let id = *best_ids.add(row as usize);
        let mut d = 0usize;
        while d < 4 {
            *base.add(d) = ((vb >> (8 * d)) & 0xff) as f32;
            d += 1;
        }
        let mut d = 0usize;
        while d < 3 {
            *base.add(4 + d) = ((id >> (8 * d)) & 0xff) as f32;
            d += 1;
        }
    }
}

/// Batched version of `nc_mtp_pick_best`: decodes all `world` ranks' `(val, id)` for each of
/// `b_n` sequences, picks the global argmax (first rank wins ties, bit-identical to host), and
/// writes `ids_out[row] = best_id` and `draft_out[row * draft_stride + step_idx] = best_id`.
///
/// Launch: `grid = (b_n, 1, 1)`, `block = (32, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nc_mtp_pick_best_batch_f32(
    ids_out: *mut u32,
    draft_out: *mut u32,
    b_n: u32,
    step_idx: u32,
    draft_stride: u32,
    red: *const f32,
    world: u32,
) {
    let row = _block_idx_x() as u32;
    if row >= b_n || _thread_idx_x() != 0 {
        return;
    }
    let row_red = red.add(row as usize * NC_PACK_BATCH * world as usize);
    let mut best_v = f32::NEG_INFINITY;
    let mut best_id = 0u32;
    let mut have = false;
    let mut r = 0usize;
    while r < world as usize {
        let base = row_red.add(NC_PACK_BATCH * r);
        let mut vb = 0u32;
        let mut d = 0usize;
        while d < 4 {
            vb |= ((*base.add(d) + 0.5) as u32 & 0xff) << (8 * d);
            d += 1;
        }
        let mut id = 0u32;
        let mut d = 0usize;
        while d < 3 {
            id |= ((*base.add(4 + d) + 0.5) as u32 & 0xff) << (8 * d);
            d += 1;
        }
        let v = f32::from_bits(vb);
        if !have || v > best_v {
            best_v = v;
            best_id = id;
            have = true;
        }
        r += 1;
    }
    *ids_out.add(row as usize) = best_id;
    *draft_out.add(row as usize * draft_stride as usize + step_idx as usize) = best_id;
}

// ----------------------------------------------------------------------------
// Fast GDP verify/decode: register-resident prep + coalesced sector-aligned scan
// ----------------------------------------------------------------------------

#[inline(always)]
unsafe fn shfl_xor_f32(v: f32, mask: u32) -> f32 {
    let other_bits: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) other_bits,
        a = in(reg32) v.to_bits(),
        d = in(reg32) mask,
    );
    f32::from_bits(other_bits)
}

#[inline(always)]
unsafe fn conv_step_reg_ptr(
    st: &mut [f32; 3],
    conv_w: *const f32,
    conv_b: *const f32,
    c: usize,
    xv: f32,
    hist: usize,
    ks: usize,
    has_cw: bool,
    has_cb: bool,
) -> f32 {
    if has_cw {
        let wp = conv_w.add(c * ks);
        let mut acc = if has_cb { *conv_b.add(c) } else { 0.0 };
        if hist >= 1 {
            acc += st[0] * *wp.add(0);
        }
        if hist >= 2 {
            acc += st[1] * *wp.add(1);
        }
        if hist >= 3 {
            acc += st[2] * *wp.add(2);
        }
        acc += xv * *wp.add(hist);
        if hist == 3 {
            st[0] = st[1];
            st[1] = st[2];
            st[2] = xv;
        } else if hist == 2 {
            st[0] = st[1];
            st[1] = xv;
        } else if hist == 1 {
            st[0] = xv;
        }
        math::silu_one(acc)
    } else {
        math::silu_one(xv)
    }
}

/// Register-resident `GDP` prologue (`conv + SiLU + L2 norm + alpha/beta + optional snap_conv`).
/// Supports `n_seqs >= 1` packed sequences via nullable CSR `row_starts[0..=n_seqs]` (when null,
/// each sequence has length 1: `ti_start = seq, ti_end = seq + 1`, zero host upload needed!).
/// Keeps only conv history taps in registers and streams read-only `conv_w`/`conv_b` from L1 so
/// register count stays spill-free (`local_B = 0`).
/// Requires `num_hh <= 4`, `head_k <= 128`, `head_v <= 128`, `kernel_size <= 4`.
/// Launch: `grid = (n_seqs * nh_sh, 1, 1)`, `block = (128, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub unsafe extern "ptx-kernel" fn nc_gdp_verify_prep_f32(
    conv_out: *mut f32,
    ab_out: *mut f32,
    qkvg_all: *const f32,
    ab_all: *const f32,
    conv_w: *const f32,
    conv_b: *const f32,
    a_neg_exp: *const f32,
    dt_bias: *const f32,
    conv_state_ptrs: *const u64,
    row_starts: *const u32,
    snap_conv: *mut f32,
    n_seqs: u32,
    nh_sh: u32,
    num_hh: u32,
    head_k: u32,
    head_v: u32,
    kernel_size: u32,
    has_decay_min: u32,
    decay_min: f32,
) {
    let nh = nh_sh as usize;
    let ns = n_seqs as usize;
    let nhh = num_hh as usize;
    if nh == 0 || ns == 0 || nhh == 0 || nhh > 4 {
        return;
    }
    let g = _block_idx_x() as usize;
    if g >= ns * nh {
        return;
    }
    let seq = g / nh;
    let h = g % nh;
    let (ti_start, ti_end) = if row_starts.is_null() {
        (seq, seq + 1)
    } else {
        (*row_starts.add(seq) as usize, *row_starts.add(seq + 1) as usize)
    };
    if ti_start >= ti_end {
        return;
    }

    let t = _thread_idx_x() as usize;
    let wid = t >> 5;
    let lane = t & 31;
    let hk = head_k as usize;
    let hv = head_v as usize;
    let ks = kernel_size as usize;
    let hist = ks.saturating_sub(1);
    if hk > 128 || hv > 128 || ks > 4 {
        return;
    }

    let q_dim = nh * hk;
    let k_dim = nhh * q_dim;
    let v_dim = nhh * nh * hv;
    let gate_dim = nh * hv;
    let conv_dim = q_dim + k_dim + v_dim;
    let total_qkvg = conv_dim + gate_dim;
    let ab_dim = nh + nhh * nh;
    let conv_elems = hist * conv_dim;

    let has_cw = !conv_w.is_null();
    let has_cb = !conv_b.is_null();
    let has_dmin = has_decay_min != 0;
    let save_conv = !snap_conv.is_null() && hist > 0 && has_cw;

    let conv_state = (*conv_state_ptrs.add(seq)) as *mut f32;
    let a_val = *a_neg_exp.add(h);
    let dt_b = *dt_bias.add(h);
    let q_scale = 1.0 / math::sqrtf(hk as f32);

    // Load initial conv_state taps ONCE into registers (conv_w/conv_b hit L1 cache).
    let q_c = h * hk + t;
    let q_ok = t < hk;
    let v_ok = t < hv;

    let mut qh = [0.0f32; 3];
    if q_ok && has_cw {
        if hist >= 1 {
            qh[0] = *conv_state.add(q_c);
        }
        if hist >= 2 {
            qh[1] = *conv_state.add(conv_dim + q_c);
        }
        if hist >= 3 {
            qh[2] = *conv_state.add(2 * conv_dim + q_c);
        }
    }

    let mut kh = [[0.0f32; 3]; 4];
    let mut vh = [[0.0f32; 3]; 4];
    u4!(r, nhh, {
        if has_cw {
            if q_ok {
                let kc = q_dim + (r * nh + h) * hk + t;
                if hist >= 1 {
                    kh[r][0] = *conv_state.add(kc);
                }
                if hist >= 2 {
                    kh[r][1] = *conv_state.add(conv_dim + kc);
                }
                if hist >= 3 {
                    kh[r][2] = *conv_state.add(2 * conv_dim + kc);
                }
            }
            if v_ok {
                let vc = q_dim + k_dim + (r * nh + h) * hv + t;
                if hist >= 1 {
                    vh[r][0] = *conv_state.add(vc);
                }
                if hist >= 2 {
                    vh[r][1] = *conv_state.add(conv_dim + vc);
                }
                if hist >= 3 {
                    vh[r][2] = *conv_state.add(2 * conv_dim + vc);
                }
            }
        }
    });

    // 4-slot ring buffer (4 * 20 floats = 320 B): 1 barrier per token for `len <= 4`.
    let sm = super::smem_f32();

    let mut ti = ti_start;
    while ti < ti_end {
        let local_t = ti - ti_start;
        let slot = local_t & 3;
        if local_t >= 4 && slot == 0 {
            _syncthreads();
        }
        let sb = sm.add(slot * 20);

        // Snapshot pre-step conv_state directly from registers.
        if save_conv {
            let sc = snap_conv.add(ti * conv_elems);
            if q_ok {
                if hist >= 1 {
                    *sc.add(q_c) = qh[0];
                }
                if hist >= 2 {
                    *sc.add(conv_dim + q_c) = qh[1];
                }
                if hist >= 3 {
                    *sc.add(2 * conv_dim + q_c) = qh[2];
                }
            }
            u4!(r, nhh, {
                if q_ok {
                    let kc = q_dim + (r * nh + h) * hk + t;
                    if hist >= 1 {
                        *sc.add(kc) = kh[r][0];
                    }
                    if hist >= 2 {
                        *sc.add(conv_dim + kc) = kh[r][1];
                    }
                    if hist >= 3 {
                        *sc.add(2 * conv_dim + kc) = kh[r][2];
                    }
                }
                if v_ok {
                    let vc = q_dim + k_dim + (r * nh + h) * hv + t;
                    if hist >= 1 {
                        *sc.add(vc) = vh[r][0];
                    }
                    if hist >= 2 {
                        *sc.add(conv_dim + vc) = vh[r][1];
                    }
                    if hist >= 3 {
                        *sc.add(2 * conv_dim + vc) = vh[r][2];
                    }
                }
            });
        }

        let qkvg_row = qkvg_all.add(ti * total_qkvg);
        let ab_row = ab_all.add(ti * ab_dim);
        let out_row = conv_out.add(ti * conv_dim);
        let ab_o = ab_out.add(ti * ab_dim);

        let qv = if q_ok {
            conv_step_reg_ptr(&mut qh, conv_w, conv_b, q_c, *qkvg_row.add(q_c), hist, ks, has_cw, has_cb)
        } else {
            0.0
        };
        let q_wsum = super::warp_sum_f32(qv * qv);
        if lane == 0 {
            *sb.add(wid) = q_wsum;
        }

        let mut kv = [0.0f32; 4];
        u4!(r, nhh, {
            if q_ok {
                let kc = q_dim + (r * nh + h) * hk + t;
                kv[r] = conv_step_reg_ptr(&mut kh[r], conv_w, conv_b, kc, *qkvg_row.add(kc), hist, ks, has_cw, has_cb);
            }
            let kwsum = super::warp_sum_f32(kv[r] * kv[r]);
            if lane == 0 {
                *sb.add((r + 1) * 4 + wid) = kwsum;
            }
            if v_ok {
                let vc = q_dim + k_dim + (r * nh + h) * hv + t;
                *out_row.add(vc) =
                    conv_step_reg_ptr(&mut vh[r], conv_w, conv_b, vc, *qkvg_row.add(vc), hist, ks, has_cw, has_cb);
            }
        });

        _syncthreads();

        if q_ok {
            let qt = *sb.add(0) + *sb.add(1) + *sb.add(2) + *sb.add(3);
            let qn = math::sqrtf(qt);
            let q_inv = q_scale / (if qn > 1e-6 { qn } else { 1e-6 });
            *out_row.add(q_c) = qv * q_inv;
            u4!(r, nhh, {
                let base = (r + 1) * 4;
                let kt = *sb.add(base) + *sb.add(base + 1) + *sb.add(base + 2) + *sb.add(base + 3);
                let kn = math::sqrtf(kt);
                let k_inv = 1.0 / (if kn > 1e-6 { kn } else { 1e-6 });
                let kc = q_dim + (r * nh + h) * hk + t;
                *out_row.add(kc) = kv[r] * k_inv;
            });
        }
        if t == 0 {
            *ab_o.add(h) = math::compute_gdp_decay(a_val, *ab_row.add(h), dt_b, has_dmin, decay_min);
            u4!(r, nhh, {
                *ab_o.add(nh + r * nh + h) = math::sigmoid_one(*ab_row.add(nh + r * nh + h));
            });
        }

        ti += 1;
    }

    // Write final conv_state ONCE from registers.
    if has_cw && hist > 0 {
        if q_ok {
            if hist >= 1 {
                *conv_state.add(q_c) = qh[0];
            }
            if hist >= 2 {
                *conv_state.add(conv_dim + q_c) = qh[1];
            }
            if hist >= 3 {
                *conv_state.add(2 * conv_dim + q_c) = qh[2];
            }
        }
        u4!(r, nhh, {
            if q_ok {
                let kc = q_dim + (r * nh + h) * hk + t;
                if hist >= 1 {
                    *conv_state.add(kc) = kh[r][0];
                }
                if hist >= 2 {
                    *conv_state.add(conv_dim + kc) = kh[r][1];
                }
                if hist >= 3 {
                    *conv_state.add(2 * conv_dim + kc) = kh[r][2];
                }
            }
            if v_ok {
                let vc = q_dim + k_dim + (r * nh + h) * hv + t;
                if hist >= 1 {
                    *conv_state.add(vc) = vh[r][0];
                }
                if hist >= 2 {
                    *conv_state.add(conv_dim + vc) = vh[r][1];
                }
                if hist >= 3 {
                    *conv_state.add(2 * conv_dim + vc) = vh[r][2];
                }
            }
        });
    }
}

/// Multi-warp register-resident `GDP` delta-rule scan (`TJ = 8` coalesced 32B sectors, `HK = 128`).
/// `NWARPS = KSPLIT / 4`, `block = (NWARPS * 32, 1, 1)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdp_scan_mw_tj8_hk128<const NWARPS: usize, const NK: usize>(
    v_out: *mut f32,
    conv_out: *const f32,
    ab_out: *const f32,
    delta_state_ptrs: *const u64,
    row_starts: *const u32,
    snap_delta: *mut f32,
    n_seqs: u32,
    nh_sh: u32,
    num_hh: u32,
    head_v: u32,
) {
    let nh = nh_sh as usize;
    let ns = n_seqs as usize;
    let nhh = num_hh as usize;
    let g = _block_idx_x() as usize;
    if nh == 0 || ns == 0 || nhh == 0 || nhh > 4 || g >= ns * nh {
        return;
    }
    let seq = g / nh;
    let h = g % nh;
    let (ti_start, ti_end) = if row_starts.is_null() {
        (seq, seq + 1)
    } else {
        (*row_starts.add(seq) as usize, *row_starts.add(seq + 1) as usize)
    };
    if ti_start >= ti_end {
        return;
    }
    let hv = head_v as usize;
    let t = _thread_idx_x() as usize;
    let wid = t >> 5;
    let lane = t & 31;
    let cj = lane & 7;
    let ks_id = t >> 3;
    let j = _block_idx_y() as usize * 8 + cj;
    let j_ok = j < hv;
    let ii0 = ks_id * NK;

    const HK: usize = 128;
    let q_dim = nh * HK;
    let k_dim = nhh * q_dim;
    let conv_dim = q_dim + k_dim + nhh * nh * hv;
    let gate_dim = nh * hv;
    let ab_dim = nh + nhh * nh;
    let state_h = HK * hv;
    let state_all = nh * state_h;
    let s_base = h * state_h;
    let save_delta = !snap_delta.is_null();

    let sm = super::smem_f32();
    let delta_state = (*delta_state_ptrs.add(seq)) as *mut f32;
    let col_base = delta_state.add(s_base + ii0 * hv + j);

    let mut s = [0.0f32; NK];
    if j_ok {
        let mut m = 0usize;
        while m < NK {
            s[m] = *col_base.add(m * hv);
            m += 1;
        }
    }

    let mut red_step = 0usize;
    let mut ti = ti_start;
    while ti < ti_end {
        if save_delta && j_ok {
            let sd_base = snap_delta.add(ti * state_all + s_base + ii0 * hv + j);
            let mut m = 0usize;
            while m < NK {
                *sd_base.add(m * hv) = s[m];
                m += 1;
            }
        }
        let row = conv_out.add(ti * conv_dim);
        let ab = ab_out.add(ti * ab_dim);
        let alpha = *ab.add(h);

        u4!(r, nhh, {
            if r == 0 {
                let mut m = 0usize;
                while m < NK {
                    s[m] *= alpha;
                    m += 1;
                }
            }
            let k_ptr = row.add(q_dim + (r * nh + h) * HK + ii0);
            let mut p = 0.0f32;
            let mut m = 0usize;
            while m < NK {
                p += s[m] * *k_ptr.add(m);
                m += 1;
            }
            p += shfl_xor_f32(p, 16);
            p += shfl_xor_f32(p, 8);
            let sb = sm.add((red_step & 3) * (NWARPS * 8));
            if lane < 8 {
                *sb.add(wid * 8 + cj) = p;
            }
            _syncthreads();
            let mut pred = 0.0f32;
            let mut w = 0usize;
            while w < NWARPS {
                pred += *sb.add(w * 8 + cj);
                w += 1;
            }
            red_step += 1;
            if (red_step & 3) == 0 && red_step >= 4 {
                _syncthreads();
            }
            let beta = *ab.add(nh + r * nh + h);
            let vv = if j_ok { *row.add(q_dim + k_dim + (r * nh + h) * hv + j) } else { 0.0 };
            let delta = beta * (vv - pred);
            let mut m = 0usize;
            while m < NK {
                s[m] += *k_ptr.add(m) * delta;
                m += 1;
            }
        });

        let q_ptr = row.add(h * HK + ii0);
        let mut o = 0.0f32;
        let mut m = 0usize;
        while m < NK {
            o += s[m] * *q_ptr.add(m);
            m += 1;
        }
        o += shfl_xor_f32(o, 16);
        o += shfl_xor_f32(o, 8);
        let sb = sm.add((red_step & 3) * (NWARPS * 8));
        if lane < 8 {
            *sb.add(wid * 8 + cj) = o;
        }
        _syncthreads();
        if ks_id == 0 && j_ok {
            let mut osum = 0.0f32;
            let mut w = 0usize;
            while w < NWARPS {
                osum += *sb.add(w * 8 + cj);
                w += 1;
            }
            *v_out.add(ti * gate_dim + h * hv + j) = osum;
        }
        red_step += 1;
        if (red_step & 3) == 0 && red_step >= 4 {
            _syncthreads();
        }
        ti += 1;
    }

    if j_ok {
        let mut m = 0usize;
        while m < NK {
            *col_base.add(m * hv) = s[m];
            m += 1;
        }
    }
}

/// Register-resident `GDP` delta-rule scan (`TJ = 8` coalesced 32B sectors, `KSPLIT = 16`,
/// `NK = 8`, `HK = 128`, `num_hh <= 4`). Selected by benchmark across Nano-95B and Flash-422B
/// decode (`B=1,4,5,8`) and speculative verify (`B=1,4,5` packed `row_starts` with snapshots).
/// Launch: `grid = (n_seqs * nh_sh, ceil(head_v / 8), 1)`, `block = (128, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn nc_gdp_scan_tj8_ks16_f32(
    v_out: *mut f32,
    conv_out: *const f32,
    ab_out: *const f32,
    delta_state_ptrs: *const u64,
    row_starts: *const u32,
    snap_delta: *mut f32,
    n_seqs: u32,
    nh_sh: u32,
    num_hh: u32,
    head_v: u32,
) {
    gdp_scan_mw_tj8_hk128::<4, 8>(
        v_out,
        conv_out,
        ab_out,
        delta_state_ptrs,
        row_starts,
        snap_delta,
        n_seqs,
        nh_sh,
        num_hh,
        head_v,
    );
}

// ----------------------------------------------------------------------------
// Chunkwise Parallel Gated DeltaProduct v2 (zero-spill, coalesced float4, BT = 16, HK = 128)
// ----------------------------------------------------------------------------

core::arch::global_asm!(".extern .shared .align 16 .b8 gdp_ck_smem[];");

/// Dynamic shared memory helper (generic address space, 16-byte aligned).
#[inline(always)]
unsafe fn gdp_dyn_smem_f32() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        "cvta.shared.u64 {0}, gdp_ck_smem;",
        out(reg64) p,
    );
    p as *mut f32
}

#[inline(always)]
unsafe fn gdp_lds_v4(p: *const f32) -> [f32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.v4.b32 {{{a},{b},{c},{d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [f32::from_bits(a), f32::from_bits(b), f32::from_bits(c), f32::from_bits(d)]
}

#[inline(always)]
unsafe fn gdp_sts_v4(p: *mut f32, v: [f32; 4]) {
    core::arch::asm!(
        "st.v4.b32 [{p}], {{{a},{b},{c},{d}}};",
        p = in(reg64) p,
        a = in(reg32) v[0].to_bits(), b = in(reg32) v[1].to_bits(),
        c = in(reg32) v[2].to_bits(), d = in(reg32) v[3].to_bits(),
        options(nostack),
    );
}

#[inline(always)]
unsafe fn gdp_ldg_v4(p: *const f32) -> [f32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.b32 {{{a},{b},{c},{d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [f32::from_bits(a), f32::from_bits(b), f32::from_bits(c), f32::from_bits(d)]
}

/// Chunk-parallel `GDP` prologue (`BT = 16`, `HK = 128`, `head_v <= 128`, `ks <= 4`, `nhh <= 4`):
/// loads `conv_w`/`conv_b` and initial `hist` taps ONCE per 16 tokens, slides history in registers,
/// buffers all 16 convolved tokens in registers to collapse 16 L2-norm barriers into 1!
/// Also commits `conv_state` when processing the final chunk (`c == n_chunks - 1`).
///
/// Launch: `grid = (nh_sh, ceil(t_n / 16), 1)`, `block = (128, 1, 1)`, `shared_mem_bytes = 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub unsafe extern "ptx-kernel" fn nc_gdp_prep_chunk_f32(
    conv_out: *mut f32,
    ab_out: *mut f32,
    qkvg_all: *const f32,
    ab_all: *const f32,
    conv_w: *const f32,
    conv_b: *const f32,
    a_neg_exp: *const f32,
    dt_bias: *const f32,
    conv_state_ptrs: *const u64,
    t_n: u32,
    nh_sh: u32,
    num_hh: u32,
    head_k: u32,
    head_v: u32,
    kernel_size: u32,
    has_decay_min: u32,
    decay_min: f32,
) {
    const BT: usize = 16;
    let h = _block_idx_x() as usize;
    let c = _block_idx_y() as usize;
    let nh = nh_sh as usize;
    let nhh = num_hh as usize;
    let tn = t_n as usize;
    let hk = head_k as usize;
    let hv = head_v as usize;
    if h >= nh || nhh == 0 || nhh > 4 || hk > 128 || hv > 128 {
        return;
    }
    let t0 = c * BT;
    if t0 >= tn {
        return;
    }
    let n_tok = (tn - t0).min(BT);
    let ks = kernel_size as usize;
    let hist = ks.saturating_sub(1);
    if ks > 4 {
        return;
    }
    let has_cw = !conv_w.is_null();
    let has_cb = !conv_b.is_null();
    let has_dmin = has_decay_min != 0;

    let q_dim = nh * hk;
    let k_dim = nhh * q_dim;
    let v_dim = nhh * nh * hv;
    let gate_dim = nh * hv;
    let conv_dim = q_dim + k_dim + v_dim;
    let total_qkvg = conv_dim + gate_dim;
    let ab_dim = nh + nhh * nh;

    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let conv_state = (*conv_state_ptrs) as *const f32;
    let q_scale = 1.0 / math::sqrtf(hk as f32);

    // Static smem: [BT * 4] warp sums + [BT] inv_norm = 80 f32 (320 B << 8 KiB).
    let sm = super::smem_f32();
    let wsum_sm = sm;
    let inv_sm = sm.add(BT * 4);
    // Remaining static smem: 8192 - 320 = 7872 B; use dyn smem (8512 B) for ys_sm [16 * 128] -> local_B = 0!
    let ys_sm = gdp_dyn_smem_f32();

    // Helper: convolve 1 channel for all `n_tok` tokens in registers, write to `conv_out`.
    let run_normed_group = |chan0: usize, scale: f32| {
        let ch = chan0 + tid;
        let ok = tid < hk;
        let mut h0 = 0.0f32;
        let mut h1 = 0.0f32;
        let mut h2 = 0.0f32;
        let mut w0 = 0.0f32;
        let mut w1 = 0.0f32;
        let mut w2 = 0.0f32;
        let mut w3 = 0.0f32;
        let mut b = 0.0f32;
        if ok && has_cw {
            let wp = conv_w.add(ch * ks);
            if hist >= 1 {
                w0 = *wp.add(0);
                let p = t0;
                h0 = if p < hist {
                    *conv_state.add(p * conv_dim + ch)
                } else {
                    *qkvg_all.add((p - hist) * total_qkvg + ch)
                };
            }
            if hist >= 2 {
                w1 = *wp.add(1);
                let p = t0 + 1;
                h1 = if p < hist {
                    *conv_state.add(p * conv_dim + ch)
                } else {
                    *qkvg_all.add((p - hist) * total_qkvg + ch)
                };
            }
            if hist >= 3 {
                w2 = *wp.add(2);
                let p = t0 + 2;
                h2 = if p < hist {
                    *conv_state.add(p * conv_dim + ch)
                } else {
                    *qkvg_all.add((p - hist) * total_qkvg + ch)
                };
            }
            w3 = *wp.add(hist);
            if has_cb {
                b = *conv_b.add(ch);
            }
        }
        let mut tau = 0usize;
        while tau < n_tok {
            let y = if ok {
                let xv = *qkvg_all.add((t0 + tau) * total_qkvg + ch);
                if has_cw {
                    let mut acc = b;
                    if hist >= 1 {
                        acc += h0 * w0;
                    }
                    if hist >= 2 {
                        acc += h1 * w1;
                    }
                    if hist >= 3 {
                        acc += h2 * w2;
                    }
                    acc += xv * w3;
                    if hist == 3 {
                        h0 = h1;
                        h1 = h2;
                        h2 = xv;
                    } else if hist == 2 {
                        h0 = h1;
                        h1 = xv;
                    } else if hist == 1 {
                        h0 = xv;
                    }
                    math::silu_one(acc)
                } else {
                    math::silu_one(xv)
                }
            } else {
                0.0
            };
            *ys_sm.add(tau * 128 + tid) = y;
            let ws = super::warp_sum_f32(y * y);
            if lane == 0 {
                *wsum_sm.add(tau * 4 + wid) = ws;
            }
            tau += 1;
        }
        _syncthreads();
        if tid < n_tok {
            let st = *wsum_sm.add(tid * 4)
                + *wsum_sm.add(tid * 4 + 1)
                + *wsum_sm.add(tid * 4 + 2)
                + *wsum_sm.add(tid * 4 + 3);
            let sn = math::sqrtf(st);
            *inv_sm.add(tid) = scale / (if sn > 1e-6 { sn } else { 1e-6 });
        }
        _syncthreads();
        if ok {
            let mut tau = 0usize;
            while tau < n_tok {
                *conv_out.add((t0 + tau) * conv_dim + ch) = *ys_sm.add(tau * 128 + tid) * *inv_sm.add(tau);
                tau += 1;
            }
        }
    };

    // q
    run_normed_group(h * hk, q_scale);

    // k[0..nhh] and v[0..nhh]
    u4!(r, nhh, {
        run_normed_group(q_dim + (r * nh + h) * hk, 1.0);
        if tid < hv {
            let ch = q_dim + k_dim + (r * nh + h) * hv + tid;
            let mut h0 = 0.0f32;
            let mut h1 = 0.0f32;
            let mut h2 = 0.0f32;
            let mut w0 = 0.0f32;
            let mut w1 = 0.0f32;
            let mut w2 = 0.0f32;
            let mut w3 = 0.0f32;
            let mut b = 0.0f32;
            if has_cw {
                let wp = conv_w.add(ch * ks);
                if hist >= 1 {
                    w0 = *wp.add(0);
                    let p = t0;
                    h0 = if p < hist {
                        *conv_state.add(p * conv_dim + ch)
                    } else {
                        *qkvg_all.add((p - hist) * total_qkvg + ch)
                    };
                }
                if hist >= 2 {
                    w1 = *wp.add(1);
                    let p = t0 + 1;
                    h1 = if p < hist {
                        *conv_state.add(p * conv_dim + ch)
                    } else {
                        *qkvg_all.add((p - hist) * total_qkvg + ch)
                    };
                }
                if hist >= 3 {
                    w2 = *wp.add(2);
                    let p = t0 + 2;
                    h2 = if p < hist {
                        *conv_state.add(p * conv_dim + ch)
                    } else {
                        *qkvg_all.add((p - hist) * total_qkvg + ch)
                    };
                }
                w3 = *wp.add(hist);
                if has_cb {
                    b = *conv_b.add(ch);
                }
            }
            let mut tau = 0usize;
            while tau < n_tok {
                let xv = *qkvg_all.add((t0 + tau) * total_qkvg + ch);
                let y = if has_cw {
                    let mut acc = b;
                    if hist >= 1 {
                        acc += h0 * w0;
                    }
                    if hist >= 2 {
                        acc += h1 * w1;
                    }
                    if hist >= 3 {
                        acc += h2 * w2;
                    }
                    acc += xv * w3;
                    if hist == 3 {
                        h0 = h1;
                        h1 = h2;
                        h2 = xv;
                    } else if hist == 2 {
                        h0 = h1;
                        h1 = xv;
                    } else if hist == 1 {
                        h0 = xv;
                    }
                    math::silu_one(acc)
                } else {
                    math::silu_one(xv)
                };
                *conv_out.add((t0 + tau) * conv_dim + ch) = y;
                tau += 1;
            }
        }
    });

    // alpha & beta for all `n_tok` tokens in parallel!
    if tid < n_tok {
        let a_val = *a_neg_exp.add(h);
        let dt_b = *dt_bias.add(h);
        let ab_r = ab_all.add((t0 + tid) * ab_dim);
        let ab_o = ab_out.add((t0 + tid) * ab_dim);
        *ab_o.add(h) = math::compute_gdp_decay(a_val, *ab_r.add(h), dt_b, has_dmin, decay_min);
        u4!(r, nhh, {
            *ab_o.add(nh + r * nh + h) = math::sigmoid_one(*ab_r.add(nh + r * nh + h));
        });
    }
}

// ----------------------------------------------------------------------------
// Tensor-Core Chunkwise Gated DeltaProduct (sm_80+, mma.sync.m16n8k16.f32.f16.f16.f32)
// Exact FP32 WY factor solve (stored as compact f16) + 100% MMA state recurrence & output!
// Zero shfl.sync, zero warp_sum, zero integer div, FP32 state S kept in registers!
// ----------------------------------------------------------------------------

#[cfg(feature = "mma")]
#[inline(always)]
fn gdp_pack_f16x2(a: f32, b: f32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        // PTX `cvt.rn.f16x2.f32 d, a, b`: high16 = cvt(a), low16 = cvt(b).
        core::arch::asm!(
            "cvt.rn.f16x2.f32 {r}, {b}, {a};",
            r = out(reg32) r,
            a = in(reg32) a,
            b = in(reg32) b,
            options(pure, nomem, nostack),
        );
    }
    r
}

#[cfg(feature = "mma")]
#[inline(always)]
fn gdp_unpack_f16x2(v: u32) -> (f32, f32) {
    let (a, b): (u32, u32);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "{{ .reg .b16 %h0, %h1; .reg .f32 %f0, %f1; mov.b32 {{%h0, %h1}}, {v}; cvt.f32.f16 %f0, %h0; cvt.f32.f16 %f1, %h1; mov.b32 {a}, %f0; mov.b32 {b}, %f1; }}",
            v = in(reg32) v,
            a = out(reg32) a,
            b = out(reg32) b,
            options(pure, nomem, nostack),
        );
    }
    (f32::from_bits(a), f32::from_bits(b))
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn gdp_mma_f16(c: &mut [f32; 4], a: [u32; 4], b0: u32, b1: u32) {
    let (mut c0, mut c1, mut c2, mut c3) = (c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), c[3].to_bits());
    core::arch::asm!(
        "{{",
        ".reg .f32 %cf0, %cf1, %cf2, %cf3;",
        "mov.b32 %cf0, {c0};",
        "mov.b32 %cf1, {c1};",
        "mov.b32 %cf2, {c2};",
        "mov.b32 %cf3, {c3};",
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%cf0,%cf1,%cf2,%cf3}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{%cf0,%cf1,%cf2,%cf3}};",
        "mov.b32 {c0}, %cf0;",
        "mov.b32 {c1}, %cf1;",
        "mov.b32 {c2}, %cf2;",
        "mov.b32 {c3}, %cf3;",
        "}}",
        c0 = inout(reg32) c0, c1 = inout(reg32) c1, c2 = inout(reg32) c2, c3 = inout(reg32) c3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b0, b1 = in(reg32) b1,
        options(pure, nomem, nostack),
    );
    *c = [f32::from_bits(c0), f32::from_bits(c1), f32::from_bits(c2), f32::from_bits(c3)];
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn gdp_ldg_u32x4(p: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.b32 {{{a},{b},{c},{d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [a, b, c, d]
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn gdp_stg_u32(p: *mut u32, v: u32) {
    core::arch::asm!("st.global.b32 [{p}], {v};", p = in(reg64) p, v = in(reg32) v, options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn gdp_sts_u32x4(p: *mut u32, v: [u32; 4]) {
    core::arch::asm!(
        "st.v4.b32 [{p}], {{{a},{b},{c},{d}}};",
        p = in(reg64) p,
        a = in(reg32) v[0], b = in(reg32) v[1], c = in(reg32) v[2], d = in(reg32) v[3],
        options(nostack),
    );
}

/// Tensor-core-ready chunkwise WY factor builder (`BT = 16`, `HK = 128`, `num_hh == 3`, `L = 48`):
/// Solves `A`, `T = (I+A)^{-1}`, `W`, `U`, `P` in **exact FP32** and packs compact `f16` matrices
/// (half the L2/HBM footprint!) directly into the exact layouts consumed by
/// `nc_gdp_chunk_scan_mma_f16`:
/// - `w_f16`:  `[n_ch, 48, 128]` f16 (row-major `[i, k]`)
/// - `kt_f16`: `[n_ch, 128, 48]` f16 (pre-transposed & pre-scaled by `tail[tau]`, `[k, i]`)
/// - `u_f16`:  `[n_ch, 48, hv]`  f16 (row-major `[i, v]`)
/// - `q_f16`:  `[n_ch, 16, 128]` f16 (pre-scaled by `pref[tau]`, `[tau, k]`)
/// - `p_f16`:  `[n_ch, 16, 48]`  f16 (row-major `[tau, i]`)
/// - `alpha_f32`: `[n_ch]` f32 (`pref[n_tok - 1]`)
///
/// Launch: `grid = (nh_sh, ceil(t_n / 16), 1)`, `block = (256, 1, 1)`, `shared_mem_bytes = 44_992`.
#[cfg(feature = "mma")]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn nc_gdp_chunk_wy_f16_f32(
    w_f16: *mut u16,
    kt_f16: *mut u16,
    u_f16: *mut u16,
    q_f16: *mut u16,
    p_f16: *mut u16,
    alpha_f32: *mut f32,
    conv_out: *const f32,
    ab_out: *const f32,
    t_n: u32,
    nh_sh: u32,
    head_v: u32,
) {
    const BT: usize = 16;
    const R: usize = 3;
    const L: usize = 48;
    const L_STRIDE: usize = 49;
    const HK: usize = 128;

    let h = _block_idx_x() as usize;
    let c = _block_idx_y() as usize;
    let nh = nh_sh as usize;
    let tn = t_n as usize;
    let hv = head_v as usize;
    if h >= nh {
        return;
    }
    let t0 = c * BT;
    if t0 >= tn {
        return;
    }
    let n_chunks = tn.div_ceil(BT);
    let n_tok = (tn - t0).min(BT);
    let l_act = n_tok * R;
    let ch = h * n_chunks + c;

    let q_dim = nh * HK;
    let k_dim = R * q_dim;
    let conv_dim = q_dim + k_dim + R * nh * hv;
    let ab_dim = nh + R * nh;

    let sm = gdp_dyn_smem_f32();
    let k_sm = sm; // [48 * 128] = 24,576 B (reused for v_sm [48 * 64])
    let a_sm = sm.add(L * HK); // [48 * 49] = 9,408 B (reused for q_sm [16 * 128])
    let t_sm = a_sm.add(L * L_STRIDE); // [48 * 49] = 9,408 B
    let d_mat = t_sm.add(L * L_STRIDE); // [16 * 16] = 1,024 B
    let alpha_sm = d_mat.add(BT * BT);
    let pref_sm = alpha_sm.add(BT);
    let tail_sm = pref_sm.add(BT);
    let beta_sm = tail_sm.add(BT);
    let bp_sm = beta_sm.add(L);

    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;

    // 1. Load alpha, beta, K_c (ZERO div: R = 3 constant!).
    if tid < BT {
        *alpha_sm.add(tid) = if tid < n_tok { *ab_out.add((t0 + tid) * ab_dim + h) } else { 1.0 };
    }
    if tid < L {
        let tau = tid / R;
        let r = tid - tau * R;
        *beta_sm.add(tid) = if tid < l_act { *ab_out.add((t0 + tau) * ab_dim + nh + r * nh + h) } else { 0.0 };
    }
    let mut i = wid;
    while i < L {
        if i < l_act {
            let tau = i / R;
            let r = i - tau * R;
            let kv = gdp_ldg_v4(conv_out.add((t0 + tau) * conv_dim + q_dim + (r * nh + h) * HK + lane * 4));
            gdp_sts_v4(k_sm.add(i * HK + lane * 4), kv);
        } else {
            gdp_sts_v4(k_sm.add(i * HK + lane * 4), [0.0, 0.0, 0.0, 0.0]);
        }
        i += 8;
    }
    _syncthreads();

    // 2. Build exact decay matrix d_mat, pref, tail, bp.
    if tid < BT {
        let tj = tid;
        let mut prod = 1.0f32;
        let mut ti = 0usize;
        while ti < BT {
            let v = if ti < tj {
                0.0
            } else if ti == tj {
                1.0
            } else {
                prod *= *alpha_sm.add(ti);
                prod
            };
            *d_mat.add(ti * BT + tj) = v;
            ti += 1;
        }
        if tj == 0 {
            let mut p = 1.0f32;
            let mut ti2 = 0usize;
            while ti2 < BT {
                p *= *alpha_sm.add(ti2);
                *pref_sm.add(ti2) = p;
                ti2 += 1;
            }
        }
    }
    _syncthreads();
    if tid < BT {
        let last_tok = n_tok - 1;
        *tail_sm.add(tid) = if tid < n_tok { *d_mat.add(last_tok * BT + tid) } else { 0.0 };
        if tid == 0 {
            *alpha_f32.add(ch) = *pref_sm.add(last_tok);
        }
    }
    if tid < L {
        let tau = tid / R;
        *bp_sm.add(tid) = *beta_sm.add(tid) * *pref_sm.add(tau);
    }
    let mut ri = wid;
    while ri < L {
        let row_t = t_sm.add(ri * L_STRIDE);
        let mut cj = lane;
        while cj < L {
            *row_t.add(cj) = if ri == cj { 1.0 } else { 0.0 };
            cj += 32;
        }
        ri += 8;
    }

    // 3. A[i, j] = beta[i] * d_mat[i/3, j/3] * dot(k_i, k_j) (warp-cooperative float4).
    let mut i = wid;
    while i < l_act {
        if i > 0 {
            let ki = gdp_lds_v4(k_sm.add(i * HK + lane * 4));
            let d_row = d_mat.add((i / R) * BT);
            let bi = *beta_sm.add(i);
            let mut j = 0usize;
            let mut tau_j = 0usize;
            let mut r_j = 0usize;
            while j < i {
                let kj = gdp_lds_v4(k_sm.add(j * HK + lane * 4));
                let dot = super::warp_sum_f32(ki[0] * kj[0] + ki[1] * kj[1] + ki[2] * kj[2] + ki[3] * kj[3]);
                if lane == 0 {
                    *a_sm.add(i * L_STRIDE + j) = bi * *d_row.add(tau_j) * dot;
                }
                j += 1;
                r_j += 1;
                if r_j == R {
                    r_j = 0;
                    tau_j += 1;
                }
            }
        }
        i += 8;
    }
    _syncthreads();

    // 4. Solve unit lower-triangular (I + A) * T = I row-by-row (exact FP32).
    let mut i = 1usize;
    while i < l_act {
        if tid < i {
            let j = tid;
            let a_row = a_sm.add(i * L_STRIDE);
            let mut s = -*a_row.add(j);
            let mut m = j + 1;
            while m < i {
                s -= *a_row.add(m) * *t_sm.add(m * L_STRIDE + j);
                m += 1;
            }
            *t_sm.add(i * L_STRIDE + j) = s;
        }
        _syncthreads();
        i += 1;
    }

    // 5a. Write W_f16 [48, 128] (padded with 0 for i >= l_act!).
    let w_out = w_f16.add(ch * L * HK) as *mut u32;
    let mut i = wid;
    while i < L {
        if i < l_act {
            let t_row = t_sm.add(i * L_STRIDE);
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut j = 0usize;
            while j <= i {
                let sc = *t_row.add(j) * *bp_sm.add(j);
                let kv = gdp_lds_v4(k_sm.add(j * HK + lane * 4));
                a0 += sc * kv[0];
                a1 += sc * kv[1];
                a2 += sc * kv[2];
                a3 += sc * kv[3];
                j += 1;
            }
            gdp_stg_u32(w_out.add(i * 64 + lane * 2), gdp_pack_f16x2(a0, a1));
            gdp_stg_u32(w_out.add(i * 64 + lane * 2 + 1), gdp_pack_f16x2(a2, a3));
        } else {
            gdp_stg_u32(w_out.add(i * 64 + lane * 2), 0);
            gdp_stg_u32(w_out.add(i * 64 + lane * 2 + 1), 0);
        }
        i += 8;
    }

    // 5b. Write pre-transposed, pre-scaled KT_f16 [128, 48] (padded with 0 for i >= l_act!).
    //     128 rows * 24 u32 pairs = 3072 u32 -> 12 u32 per thread (256 threads).
    let kt_out = kt_f16.add(ch * HK * L) as *mut u32;
    let mut idx = tid;
    while idx < HK * (L / 2) {
        let kk = idx / (L / 2);
        let j2 = (idx % (L / 2)) * 2;
        let v0 = if j2 < l_act { *k_sm.add(j2 * HK + kk) * *tail_sm.add(j2 / R) } else { 0.0 };
        let v1 = if j2 + 1 < l_act { *k_sm.add((j2 + 1) * HK + kk) * *tail_sm.add((j2 + 1) / R) } else { 0.0 };
        gdp_stg_u32(kt_out.add(idx), gdp_pack_f16x2(v0, v1));
        idx += 256;
    }

    // 6. Reuse a_sm for Q_c, write Q_f16 [16, 128] (pre-scaled by pref[tau]!) and P_f16 [16, 48]!
    let q_sm = a_sm;
    let q_out = q_f16.add(ch * BT * HK) as *mut u32;
    let mut tau = wid;
    while tau < BT {
        if tau < n_tok {
            let qv = gdp_ldg_v4(conv_out.add((t0 + tau) * conv_dim + h * HK + lane * 4));
            gdp_sts_v4(q_sm.add(tau * HK + lane * 4), qv);
            let pf = *pref_sm.add(tau);
            gdp_stg_u32(q_out.add(tau * 64 + lane * 2), gdp_pack_f16x2(qv[0] * pf, qv[1] * pf));
            gdp_stg_u32(q_out.add(tau * 64 + lane * 2 + 1), gdp_pack_f16x2(qv[2] * pf, qv[3] * pf));
        } else {
            gdp_sts_v4(q_sm.add(tau * HK + lane * 4), [0.0, 0.0, 0.0, 0.0]);
            gdp_stg_u32(q_out.add(tau * 64 + lane * 2), 0);
            gdp_stg_u32(q_out.add(tau * 64 + lane * 2 + 1), 0);
        }
        tau += 8;
    }
    _syncthreads();
    let p_out = p_f16.add(ch * BT * L);
    let mut tau_q = wid;
    while tau_q < BT {
        if tau_q < n_tok {
            let qv = gdp_lds_v4(q_sm.add(tau_q * HK + lane * 4));
            let d_row = d_mat.add(tau_q * BT);
            let lim = (tau_q + 1) * R;
            let mut j = 0usize;
            let mut tau_j = 0usize;
            let mut r_j = 0usize;
            while j < lim {
                let kj = gdp_lds_v4(k_sm.add(j * HK + lane * 4));
                let dot = super::warp_sum_f32(qv[0] * kj[0] + qv[1] * kj[1] + qv[2] * kj[2] + qv[3] * kj[3]);
                if lane == 0 {
                    let pv = *d_row.add(tau_j) * dot;
                    let bits = gdp_pack_f16x2(pv, 0.0) as u16;
                    *p_out.add(tau_q * L + j) = bits;
                }
                j += 1;
                r_j += 1;
                if r_j == R {
                    r_j = 0;
                    tau_j += 1;
                }
            }
            if lane < L && lane >= lim {
                *p_out.add(tau_q * L + lane) = 0;
            }
            if lane + 32 < L && lane + 32 >= lim {
                *p_out.add(tau_q * L + lane + 32) = 0;
            }
        } else {
            if lane < L {
                *p_out.add(tau_q * L + lane) = 0;
            }
            if lane + 32 < L {
                *p_out.add(tau_q * L + lane + 32) = 0;
            }
        }
        tau_q += 8;
    }
    _syncthreads();

    // 7. Reuse k_sm for V_c tiles of width 64 and write U_f16 [48, hv] (padded with 0 for i >= l_act!).
    let v_sm = k_sm;
    let u_out = u_f16.add(ch * L * hv) as *mut u32;
    let hw = tid >> 4;
    let l16 = tid & 15;
    let mut v0 = 0usize;
    while v0 < hv {
        let vw = (hv - v0).min(64);
        if vw == 64 {
            let mut i = hw;
            while i < L {
                if i < l_act {
                    let tau = i / R;
                    let r = i - tau * R;
                    let vv = gdp_ldg_v4(
                        conv_out.add((t0 + tau) * conv_dim + q_dim + k_dim + (r * nh + h) * hv + v0 + l16 * 4),
                    );
                    gdp_sts_v4(v_sm.add(i * 64 + l16 * 4), vv);
                } else {
                    gdp_sts_v4(v_sm.add(i * 64 + l16 * 4), [0.0, 0.0, 0.0, 0.0]);
                }
                i += 16;
            }
            _syncthreads();
            let mut i = hw;
            while i < L {
                if i < l_act {
                    let t_row = t_sm.add(i * L_STRIDE);
                    let mut a0 = 0.0f32;
                    let mut a1 = 0.0f32;
                    let mut a2 = 0.0f32;
                    let mut a3 = 0.0f32;
                    let mut j = 0usize;
                    while j <= i {
                        let sc = *t_row.add(j) * *beta_sm.add(j);
                        let vv = gdp_lds_v4(v_sm.add(j * 64 + l16 * 4));
                        a0 += sc * vv[0];
                        a1 += sc * vv[1];
                        a2 += sc * vv[2];
                        a3 += sc * vv[3];
                        j += 1;
                    }
                    gdp_stg_u32(u_out.add(i * (hv / 2) + v0 / 2 + l16 * 2), gdp_pack_f16x2(a0, a1));
                    gdp_stg_u32(u_out.add(i * (hv / 2) + v0 / 2 + l16 * 2 + 1), gdp_pack_f16x2(a2, a3));
                } else {
                    gdp_stg_u32(u_out.add(i * (hv / 2) + v0 / 2 + l16 * 2), 0);
                    gdp_stg_u32(u_out.add(i * (hv / 2) + v0 / 2 + l16 * 2 + 1), 0);
                }
                i += 16;
            }
        }
        _syncthreads();
        v0 += 64;
    }
}

/// 100% Tensor-Core chunkwise Gated DeltaProduct state recurrence + fused output `o_c`
/// (`BT = 16`, `R = 3`, `L = 48`, `HK = 128`, `TJ = 8`, `mma.sync.m16n8k16.f32.f16.f16.f32`).
///
/// - **Zero `shfl.sync`**, **zero `warp_sum`**, **zero `div`**, **zero local spills**!
/// - Recurrent state `S[128, 8]` lives 100% in **FP32 `mma` C-fragment registers** across ALL chunks!
/// - Critical path per 16 tokens: **14 `mma.sync.m16n8k16` instructions + 2 `_syncthreads()`**!
///
/// Launch: `grid = (nh_sh, ceil(head_v / 8), 1)`, `block = (128, 1, 1)`, `shared_mem_bytes = 33_792`.
#[cfg(feature = "mma")]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn nc_gdp_chunk_scan_mma_f16(
    v_out: *mut f32,
    w_f16: *const u16,
    kt_f16: *const u16,
    u_f16: *const u16,
    q_f16: *const u16,
    p_f16: *const u16,
    alpha_f32: *const f32,
    delta_state_ptrs: *const u64,
    t_n: u32,
    nh_sh: u32,
    head_v: u32,
) {
    const BT: usize = 16;
    const L: usize = 48;
    const HK: usize = 128;

    let h = _block_idx_x() as usize;
    let j0 = _block_idx_y() as usize * 8;
    let nh = nh_sh as usize;
    let tn = t_n as usize;
    let hv = head_v as usize;
    if h >= nh || j0 >= hv || tn == 0 {
        return;
    }
    let tid = _thread_idx_x() as usize; // 0..128 (4 warps)
    let wid = tid >> 5; // 0..4
    let lane = tid & 31;
    let mg = lane >> 2; // 0..8
    let mt = lane & 3; // 0..4 (col pair offset = mt * 2)

    let n_chunks = tn.div_ceil(BT);
    let gate_dim = nh * hv;
    let delta_state = (*delta_state_ptrs) as *mut f32;

    // Dynamic smem (33,792 B = 33 KiB << 48 KiB default!):
    //   w_sm   [48 * 128] f16 = 12,288 B (u32 [48 * 64])
    //   k_sm   [128 * 48] f16 = 12,288 B (u32 [128 * 24])
    //   q_sm   [16 * 128] f16 =  4,096 B (u32 [16 * 64])
    //   p_sm   [16 * 48]  f16 =  1,536 B (u32 [16 * 24])
    //   s_sm   [8 * 128]  f16 =  2,048 B (u32 [8 * 64], transposed [j, k]!)
    //   vtt_sm [8 * 48]   f16 =    768 B (u32 [8 * 24], transposed [j, i]!)
    //   (total = 33,024 B!)
    let base_u32 = gdp_dyn_smem_f32() as *mut u32;
    let w_sm = base_u32;
    let k_sm = w_sm.add(L * 64);
    let q_sm = k_sm.add(HK * 24);
    let p_sm = q_sm.add(BT * 64);
    let s_sm = p_sm.add(BT * 24);
    let vtt_sm = s_sm.add(8 * 64);

    // Each warp owns 2 tiles of S[128, 8]: k = wid*32 + {0..16, 16..32}, j = 0..8!
    let k_w0 = wid * 32;
    let k_w1 = k_w0 + 16;
    let s_head = delta_state.add(h * HK * hv + j0);
    let mut s0 = [
        *s_head.add((k_w0 + mg) * hv + mt * 2),
        *s_head.add((k_w0 + mg) * hv + mt * 2 + 1),
        *s_head.add((k_w0 + mg + 8) * hv + mt * 2),
        *s_head.add((k_w0 + mg + 8) * hv + mt * 2 + 1),
    ];
    let mut s1 = [
        *s_head.add((k_w1 + mg) * hv + mt * 2),
        *s_head.add((k_w1 + mg) * hv + mt * 2 + 1),
        *s_head.add((k_w1 + mg + 8) * hv + mt * 2),
        *s_head.add((k_w1 + mg + 8) * hv + mt * 2 + 1),
    ];

    let mut c = 0usize;
    while c < n_chunks {
        let ch = h * n_chunks + c;
        let t0 = c * BT;
        let n_tok = (tn - t0).min(BT);

        // Cooperatively load W_c (12 KB), KT_c (12 KB), Q_c (4 KB), P_c (1.5 KB) using v4 (16 B)!
        let wg = w_f16.add(ch * L * HK) as *const u32;
        let kg = kt_f16.add(ch * HK * L) as *const u32;
        let qg = q_f16.add(ch * BT * HK) as *const u32;
        let pg = p_f16.add(ch * BT * L) as *const u32;

        // 12,288 B / 16 B = 768 v4 -> 6 v4/thread (128 threads)
        let mut idx = tid;
        while idx < 768 {
            gdp_sts_u32x4(w_sm.add(idx * 4), gdp_ldg_u32x4(wg.add(idx * 4)));
            gdp_sts_u32x4(k_sm.add(idx * 4), gdp_ldg_u32x4(kg.add(idx * 4)));
            idx += 128;
        }
        // Q_c: 4,096 B / 16 B = 256 v4 -> 2 v4/thread
        gdp_sts_u32x4(q_sm.add(tid * 4), gdp_ldg_u32x4(qg.add(tid * 4)));
        gdp_sts_u32x4(q_sm.add((tid + 128) * 4), gdp_ldg_u32x4(qg.add((tid + 128) * 4)));
        // P_c: 1,536 B / 16 B = 96 v4
        if tid < 96 {
            gdp_sts_u32x4(p_sm.add(tid * 4), gdp_ldg_u32x4(pg.add(tid * 4)));
        }

        // Write transposed S_sm[j, k] (f16) from s0, s1 registers!
        let sm_j0 = s_sm as *mut u16;
        let jb0 = (mt * 2) * HK;
        let jb1 = (mt * 2 + 1) * HK;
        *sm_j0.add(jb0 + k_w0 + mg) = gdp_pack_f16x2(s0[0], 0.0) as u16;
        *sm_j0.add(jb1 + k_w0 + mg) = gdp_pack_f16x2(s0[1], 0.0) as u16;
        *sm_j0.add(jb0 + k_w0 + mg + 8) = gdp_pack_f16x2(s0[2], 0.0) as u16;
        *sm_j0.add(jb1 + k_w0 + mg + 8) = gdp_pack_f16x2(s0[3], 0.0) as u16;
        *sm_j0.add(jb0 + k_w1 + mg) = gdp_pack_f16x2(s1[0], 0.0) as u16;
        *sm_j0.add(jb1 + k_w1 + mg) = gdp_pack_f16x2(s1[1], 0.0) as u16;
        *sm_j0.add(jb0 + k_w1 + mg + 8) = gdp_pack_f16x2(s1[2], 0.0) as u16;
        *sm_j0.add(jb1 + k_w1 + mg + 8) = gdp_pack_f16x2(s1[3], 0.0) as u16;

        // Barrier #1: W_sm, K_sm, Q_sm, P_sm, S_sm all ready!
        _syncthreads();

        // Step 2 (IN PARALLEL across all 4 warps!):
        //   warps 0..2: acc = W_c[wid*16..+16, 128] @ S[128, 8]
        //   warp  3:    acc = Q_c[0..16, 128]       @ S[128, 8]  (pref-scaled Q!)
        let a_src = if wid < 3 { w_sm.add(wid * 16 * 64) } else { q_sm };
        let mut acc = [0.0f32; 4];
        let mut kk = 0usize; // in u32 (pairs of f16): 0, 8, 16, ..., 56 (8 steps of k=16)
        while kk < 64 {
            let a0 = *a_src.add(mg * 64 + kk + mt);
            let a1 = *a_src.add((mg + 8) * 64 + kk + mt);
            let a2 = *a_src.add(mg * 64 + kk + mt + 4);
            let a3 = *a_src.add((mg + 8) * 64 + kk + mt + 4);
            let b0 = *s_sm.add(mg * 64 + kk + mt);
            let b1 = *s_sm.add(mg * 64 + kk + mt + 4);
            gdp_mma_f16(&mut acc, [a0, a1, a2, a3], b0, b1);
            kk += 8;
        }

        // Warps 0..2 compute VT = U - acc and write transposed VTT_sm[j, i] (f16)!
        if wid < 3 {
            let ug = u_f16.add(ch * L * hv + (wid * 16) * hv + j0) as *const u32;
            let hv2 = hv / 2;
            let (u0, u1) = gdp_unpack_f16x2(*ug.add(mg * hv2 + mt));
            let (u2, u3) = gdp_unpack_f16x2(*ug.add((mg + 8) * hv2 + mt));
            let vt_ptr = vtt_sm as *mut u16;
            let i0 = wid * 16 + mg;
            let i1 = i0 + 8;
            *vt_ptr.add((mt * 2) * L + i0) = gdp_pack_f16x2(u0 - acc[0], 0.0) as u16;
            *vt_ptr.add((mt * 2 + 1) * L + i0) = gdp_pack_f16x2(u1 - acc[1], 0.0) as u16;
            *vt_ptr.add((mt * 2) * L + i1) = gdp_pack_f16x2(u2 - acc[2], 0.0) as u16;
            *vt_ptr.add((mt * 2 + 1) * L + i1) = gdp_pack_f16x2(u3 - acc[3], 0.0) as u16;
        }

        // Barrier #2: VTT_sm ready for warp 3 (P @ VT) AND warps 0..3 (KT @ VT)!
        _syncthreads();

        // Step 3 (warp 3 IN PARALLEL with Step 4!): o_c = acc + P_c[16, 48] @ VT[48, 8]!
        if wid == 3 {
            let mut l = 0usize; // in u32: 0, 8, 16 (3 steps of k=16)
            while l < 24 {
                let a0 = *p_sm.add(mg * 24 + l + mt);
                let a1 = *p_sm.add((mg + 8) * 24 + l + mt);
                let a2 = *p_sm.add(mg * 24 + l + mt + 4);
                let a3 = *p_sm.add((mg + 8) * 24 + l + mt + 4);
                let b0 = *vtt_sm.add(mg * 24 + l + mt);
                let b1 = *vtt_sm.add(mg * 24 + l + mt + 4);
                gdp_mma_f16(&mut acc, [a0, a1, a2, a3], b0, b1);
                l += 8;
            }
            if mg < n_tok {
                *v_out.add((t0 + mg) * gate_dim + h * hv + j0 + mt * 2) = acc[0];
                *v_out.add((t0 + mg) * gate_dim + h * hv + j0 + mt * 2 + 1) = acc[1];
            }
            if mg + 8 < n_tok {
                *v_out.add((t0 + mg + 8) * gate_dim + h * hv + j0 + mt * 2) = acc[2];
                *v_out.add((t0 + mg + 8) * gate_dim + h * hv + j0 + mt * 2 + 1) = acc[3];
            }
        }

        // Step 4 (ALL 4 warps!): S_reg = chunk_alpha * S_reg + KT_c[128, 48] @ VT[48, 8]!
        let ca = *alpha_f32.add(ch);
        s0[0] *= ca;
        s0[1] *= ca;
        s0[2] *= ca;
        s0[3] *= ca;
        s1[0] *= ca;
        s1[1] *= ca;
        s1[2] *= ca;
        s1[3] *= ca;
        let k_p0 = k_sm.add(k_w0 * 24);
        let k_p1 = k_sm.add(k_w1 * 24);
        let mut l = 0usize;
        while l < 24 {
            let b0 = *vtt_sm.add(mg * 24 + l + mt);
            let b1 = *vtt_sm.add(mg * 24 + l + mt + 4);
            let a0 = [
                *k_p0.add(mg * 24 + l + mt),
                *k_p0.add((mg + 8) * 24 + l + mt),
                *k_p0.add(mg * 24 + l + mt + 4),
                *k_p0.add((mg + 8) * 24 + l + mt + 4),
            ];
            let a1 = [
                *k_p1.add(mg * 24 + l + mt),
                *k_p1.add((mg + 8) * 24 + l + mt),
                *k_p1.add(mg * 24 + l + mt + 4),
                *k_p1.add((mg + 8) * 24 + l + mt + 4),
            ];
            gdp_mma_f16(&mut s0, a0, b0, b1);
            gdp_mma_f16(&mut s1, a1, b0, b1);
            l += 8;
        }

        c += 1;
        if c < n_chunks {
            // Ensure all warps finished reading smem before next chunk overwrites it.
            _syncthreads();
        }
    }

    // Write final FP32 state S[128, 8] back to global memory!
    *s_head.add((k_w0 + mg) * hv + mt * 2) = s0[0];
    *s_head.add((k_w0 + mg) * hv + mt * 2 + 1) = s0[1];
    *s_head.add((k_w0 + mg + 8) * hv + mt * 2) = s0[2];
    *s_head.add((k_w0 + mg + 8) * hv + mt * 2 + 1) = s0[3];
    *s_head.add((k_w1 + mg) * hv + mt * 2) = s1[0];
    *s_head.add((k_w1 + mg) * hv + mt * 2 + 1) = s1[1];
    *s_head.add((k_w1 + mg + 8) * hv + mt * 2) = s1[2];
    *s_head.add((k_w1 + mg + 8) * hv + mt * 2 + 1) = s1[3];
}
