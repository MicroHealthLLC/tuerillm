//! NVIDIA Dory2.0 kernels (`dory_*`): the grouped-value-head Gated DeltaProduct recurrence (per-item
//! recurrent state, optional per-token state snapshots for self-speculative rollback) and the small
//! loop-conditioning elementwise ops (FiLM-modulated RMSNorm, loop re-entry, gated residual add, loop
//! state update). The causal conv and the gated group RMSNorm of the GDP layer reuse the Mamba-2
//! kernels `nemh_conv_silu_f32` / `nemh_conv_state_f32` / `nemh_gate_norm_f32` unchanged.
//!
//! Semantics follow the vLLM `fused_recurrent_gated_delta_product` reference (Dory2 PR #69214): state
//! `[HV][V][K]`, decay `exp(a_neg * softplus(a + dt_bias))` on the first of `M` Householder sub-steps,
//! each sub-step `S += beta_s * (v_s - S k_s) k_s^T` with L2-normalized `k_s` (`1/sqrt(sum + 1e-6)`),
//! output `S q'` with `q' = l2norm(q) * K^-0.5` read after the last sub-step; value head `hv` reads key
//! group `hv / (HV / H)`.

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn shfl_xor(v: f32, lane_mask: u32) -> f32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) o,
        a = in(reg32) v.to_bits(),
        d = in(reg32) lane_mask,
    );
    f32::from_bits(o)
}

#[inline(always)]
unsafe fn warp_sum(mut v: f32) -> f32 {
    v += shfl_xor(v, 16);
    v += shfl_xor(v, 8);
    v += shfl_xor(v, 4);
    v += shfl_xor(v, 2);
    v += shfl_xor(v, 1);
    v
}

#[inline(always)]
unsafe fn smem_f32() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        ".shared .align 8 .b8 tllm_smem[8192];",
        "cvta.shared.u64 {0}, tllm_smem;",
        out(reg64) p,
    );
    p as *mut f32
}

/// Largest Householder count kept in shared memory.
const MMAX: usize = 4;

/// Gated DeltaProduct recurrence of every (item, value head): one warp, lane `j < V` owns state row
/// `S[hv][j][0..K]` in registers. `conv` rows hold `[v_0..v_{M-1} | k_0..k_{M-1} | q]` after conv + SiLU
/// (`conv_stride` floats); `proj` rows (`p_stride`) hold `b` (`M * HV`, step-major, at `b_off`) and `a`
/// (`HV`, at `a_off`). `state_ptrs[item]` addresses the item's `[HV][V][K]` state (read and updated);
/// when `snap_ptrs[item] != 0` the state after token `t` (for `t < len - 1`) is also written to
/// `snap + t * snap_stride + snap_off` (floats). Output `y` rows are `HV * V` floats.
/// Launch: `grid = (HV, n_items, 1), block = (32, 1, 1)`; requires `V <= 32` and `K` in {8, 16, 32, 64}.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dory_gdp_scan_f32(
    y: *mut f32,
    conv: *const f32,
    proj: *const f32,
    a_neg: *const f32,
    dt_bias: *const f32,
    state_ptrs: *const u64,
    snap_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    hv_n: u32,
    groups: u32,
    v_dim: u32,
    k_dim: u32,
    m_hh: u32,
    conv_stride: u32,
    p_stride: u32,
    b_off: u32,
    a_off: u32,
    snap_stride: u32,
    snap_off: u32,
) {
    let ks = smem_f32();
    macro_rules! go {
        ($k:literal) => {
            scan_body::<$k>(
                ks,
                y,
                conv,
                proj,
                a_neg,
                dt_bias,
                state_ptrs,
                snap_ptrs,
                item_start,
                item_len,
                hv_n,
                groups,
                v_dim,
                m_hh,
                conv_stride,
                p_stride,
                b_off,
                a_off,
                snap_stride,
                snap_off,
            )
        };
    }
    match k_dim {
        64 => go!(64),
        32 => go!(32),
        16 => go!(16),
        _ => go!(8),
    }
}

#[inline(always)]
unsafe fn scan_body<const KD: usize>(
    ks: *mut f32,
    y: *mut f32,
    conv: *const f32,
    proj: *const f32,
    a_neg: *const f32,
    dt_bias: *const f32,
    state_ptrs: *const u64,
    snap_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    hv_n: u32,
    groups: u32,
    v_dim: u32,
    m_hh: u32,
    conv_stride: u32,
    p_stride: u32,
    b_off: u32,
    a_off: u32,
    snap_stride: u32,
    snap_off: u32,
) {
    let hv = _block_idx_x() as usize;
    let item = _block_idx_y() as usize;
    let lane = _thread_idx_x() as usize;
    let hvn = hv_n as usize;
    let vd = v_dim as usize;
    let mm = (m_hh as usize).min(MMAX);
    let grp = hv / (hvn / groups as usize);
    let start = *item_start.add(item) as usize;
    let len = *item_len.add(item) as usize;
    let st = (*state_ptrs.add(item) as *mut f32).add(hv * vd * KD);
    let snap = *snap_ptrs.add(item) as *mut f32;
    let active = lane < vd;
    // `ks` (shared memory): [M][K] normalized keys, then q' at [M * K ..]
    let vdim_all = hvn * vd;
    let kdim_all = groups as usize * KD;

    let mut s = [0.0f32; KD];
    if active {
        let row = st.add(lane * KD);
        let mut i = 0usize;
        while i < KD {
            s[i] = *row.add(i);
            i += 1;
        }
    }
    let neg_a = *a_neg.add(hv);
    let dtb = *dt_bias.add(hv);
    let q_scale = 1.0 / math::sqrtf(KD as f32);

    let mut t = 0usize;
    while t < len {
        let r = start + t;
        let crow = conv.add(r * conv_stride as usize);
        let prow = proj.add(r * p_stride as usize);
        // Normalized keys / query into shared memory (lane handles elements lane, lane + 32, ...).
        let mut vi = 0usize;
        while vi <= mm {
            let src = if vi < mm {
                crow.add(mm * vdim_all + vi * kdim_all + grp * KD)
            } else {
                crow.add(mm * vdim_all + mm * kdim_all + grp * KD)
            };
            let mut ss = 0.0f32;
            let mut i = lane;
            while i < KD {
                let v = *src.add(i);
                ss += v * v;
                i += 32;
            }
            ss = warp_sum(ss);
            let mut inv = 1.0 / math::sqrtf(ss + 1e-6);
            if vi == mm {
                inv *= q_scale;
            }
            i = lane;
            while i < KD {
                *ks.add(vi * KD + i) = *src.add(i) * inv;
                i += 32;
            }
            vi += 1;
        }
        _syncthreads();
        if active {
            let g = neg_a * math::softplus_one(*prow.add(a_off as usize + hv) + dtb);
            let decay = math::expf(g);
            let mut i = 0usize;
            while i < KD {
                s[i] *= decay;
                i += 1;
            }
            let mut st_i = 0usize;
            while st_i < mm {
                let kk = ks.add(st_i * KD);
                let mut kv = 0.0f32;
                i = 0;
                while i < KD {
                    kv += s[i] * *kk.add(i);
                    i += 1;
                }
                let vj = *crow.add(st_i * vdim_all + hv * vd + lane);
                let beta = math::sigmoid_one(*prow.add(b_off as usize + st_i * hvn + hv));
                let d = (vj - kv) * beta;
                i = 0;
                while i < KD {
                    s[i] += d * *kk.add(i);
                    i += 1;
                }
                st_i += 1;
            }
            let qq = ks.add(mm * KD);
            let mut o = 0.0f32;
            i = 0;
            while i < KD {
                o += s[i] * *qq.add(i);
                i += 1;
            }
            *y.add(r * vdim_all + hv * vd + lane) = o;
            if (snap as usize) != 0 && t + 1 < len {
                let dst = snap.add(t * snap_stride as usize + snap_off as usize + (hv * vd + lane) * KD);
                i = 0;
                while i < KD {
                    *dst.add(i) = s[i];
                    i += 1;
                }
            }
        }
        _syncthreads();
        t += 1;
    }
    if active {
        let row = st.add(lane * KD);
        let mut i = 0usize;
        while i < KD {
            *row.add(i) = s[i];
            i += 1;
        }
    }
}

/// Conv-state snapshots for self-speculative rollback: for every item and `t < len - 1`, the conv state
/// (`[conv_dim][k - 1]`, oldest first) after token `t` goes to `snap + t * snap_stride`. Must run before
/// `nemh_conv_state_f32` updates the live state. `proj` rows are `p_stride` floats, the conv input starts
/// at column `x_off`.
/// Launch: `grid = (ceil(conv_dim / 128), n_items, 1), block = (128, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dory_conv_snap_f32(
    proj: *const f32,
    state_ptrs: *const u64,
    snap_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    conv_dim: u32,
    k: u32,
    p_stride: u32,
    x_off: u32,
    snap_stride: u32,
) {
    let c = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if c >= conv_dim as usize {
        return;
    }
    let item = _block_idx_y() as usize;
    let snap = *snap_ptrs.add(item) as *mut f32;
    if (snap as usize) == 0 {
        return;
    }
    let st = *state_ptrs.add(item) as *const f32;
    let start = *item_start.add(item) as usize;
    let len = *item_len.add(item) as usize;
    let hist = k as usize - 1;
    let mut t = 0usize;
    while t + 1 < len {
        let mut j = 0usize;
        while j < hist {
            // Window slot j after token t: input index (t + 1) - hist + j.
            let pos = (t + 1) as isize - hist as isize + j as isize;
            let v = if pos >= 0 {
                *proj.add((start + pos as usize) * p_stride as usize + x_off as usize + c)
            } else {
                *st.add(c * hist + (hist as isize + pos) as usize)
            };
            *snap.add(t * snap_stride as usize + c * hist + j) = v;
            j += 1;
        }
        t += 1;
    }
}

/// `out = scale * (rmsnorm(x) * w) + shift` per row (loop-conditioned pre-norm: FiLM).
/// Launch: `grid = (m, 1, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dory_norm_film_f32(
    out: *mut f32,
    x: *const f32,
    w: *const f32,
    scale: *const f32,
    shift: *const f32,
    dim: u32,
    eps: f32,
) {
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let bd = _block_dim_x() as usize;
    let d = dim as usize;
    let xr = x.add(row * d);
    let mut ss = 0.0f32;
    let mut i = t;
    while i < d {
        let v = *xr.add(i);
        ss += v * v;
        i += bd;
    }
    let red = smem_f32();
    *red.add(t) = ss;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            *red.add(t) += *red.add(t + step);
        }
        _syncthreads();
        step >>= 1;
    }
    let rs = math::rms_scale(*red, d as f32, eps);
    i = t;
    while i < d {
        *out.add(row * d + i) = *scale.add(i) * (*xr.add(i) * rs * *w.add(i)) + *shift.add(i);
        i += bd;
    }
}

/// Loop re-entry: `out = scale * (rmsnorm(loop_in) * w) + shift + mix * input_h` per row.
/// Launch: `grid = (m, 1, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dory_entry_f32(
    out: *mut f32,
    loop_in: *const f32,
    input_h: *const f32,
    w: *const f32,
    scale: *const f32,
    shift: *const f32,
    mix: *const f32,
    dim: u32,
    eps: f32,
) {
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let bd = _block_dim_x() as usize;
    let d = dim as usize;
    let xr = loop_in.add(row * d);
    let mut ss = 0.0f32;
    let mut i = t;
    while i < d {
        let v = *xr.add(i);
        ss += v * v;
        i += bd;
    }
    let red = smem_f32();
    *red.add(t) = ss;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            *red.add(t) += *red.add(t + step);
        }
        _syncthreads();
        step >>= 1;
    }
    let rs = math::rms_scale(*red, d as f32, eps);
    i = t;
    while i < d {
        let mut o = *scale.add(i) * (*xr.add(i) * rs * *w.add(i)) + *shift.add(i);
        if (mix as usize) != 0 {
            o += *mix.add(i) * *input_h.add(row * d + i);
        }
        *out.add(row * d + i) = o;
        i += bd;
    }
}

/// `x += y * gate` per row (conditioned branch gate + residual add). `n = rows * dim`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dory_scale_add_f32(x: *mut f32, y: *const f32, gate: *const f32, dim: u32, n: u32) {
    let i = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if i >= n as usize {
        return;
    }
    *x.add(i) += *y.add(i) * *gate.add(i % dim as usize);
}

/// Loop state update: `beta = sigmoid(proj + bias) * softplus(alpha)`, `new = state + beta * (x - state)`,
/// `state = state + exit_gate * (new - state)`. `proj` is `W_su * loop_input` (bias added here).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dory_state_update_f32(
    state: *mut f32,
    x: *const f32,
    proj: *const f32,
    bias: *const f32,
    alpha: *const f32,
    exit_gate: *const f32,
    dim: u32,
    n: u32,
) {
    let i = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if i >= n as usize {
        return;
    }
    let c = i % dim as usize;
    let beta = math::sigmoid_one(*proj.add(i) + *bias.add(c)) * math::softplus_one(*alpha.add(c));
    let s = *state.add(i);
    let new = s + beta * (*x.add(i) - s);
    *state.add(i) = s + *exit_gate.add(c) * (new - s);
}

/// `x[i] *= w[i % dim]` (per-row broadcast multiply by a vector; `n = rows * dim`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dory_mul_rows_f32(x: *mut f32, w: *const f32, dim: u32, n: u32) {
    let i = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if i >= n as usize {
        return;
    }
    *x.add(i) *= *w.add(i % dim as usize);
}
