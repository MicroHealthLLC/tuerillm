//! Nemotron-H (`nemotron_h` / `nemotron_h_moe`, e.g. Nemotron-Cascade-3-30B-A3B) Mamba-2 kernels
//! (`nemh_*`): causal depthwise conv + SiLU with per-sequence state, the sequential SSD recurrence
//! (state = state * exp(dt * A) + dt * x * B ; y = C . state + D * x), and the gated group RMSNorm.
//!
//! All three take a flat token batch (items concatenated) described by `item_start` / `item_len`
//! and one device pointer per item to that sequence's recurrent state for the layer, so decode rows,
//! prefill chunks and speculative-verify rows share one launch. Semantics follow HF
//! `modeling_nemotron_h.py` (`NemotronHMamba2Mixer.torch_forward`) and llama.cpp `build_mamba2_layer`.

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

/// Largest conv kernel kept in registers (`conv_kernel - 1` history values).
const MAX_K: usize = 8;
/// Per-thread SSM state registers (each of the 2 threads of a channel owns `n_state / 2`).
const MAX_HALF: usize = 64;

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
unsafe fn smem_f32() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        ".shared .align 8 .b8 tllm_smem[8192];",
        "cvta.shared.u64 {0}, tllm_smem;",
        out(reg64) p,
    );
    p as *mut f32
}

/// Causal depthwise conv1d (kernel `k`) + bias + SiLU over `xBC` of every item, updating each item's
/// conv state `[conv_dim, k - 1]` (channel-major, oldest first). `proj` rows are `p_stride` floats;
/// `xBC` starts at column `x_off`. `w` is `[conv_dim, k]`.
/// Launch: `grid = (ceil(conv_dim / 128), n_items, 1), block = (128, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_conv_silu_f32(
    out: *mut f32,
    proj: *const f32,
    w: *const f32,
    bias: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    conv_dim: u32,
    k: u32,
    p_stride: u32,
    x_off: u32,
) {
    let c = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if c >= conv_dim as usize {
        return;
    }
    let item = _block_idx_y() as usize;
    let start = *item_start.add(item) as usize;
    let len = *item_len.add(item) as usize;
    let st = *state_ptrs.add(item) as *mut f32;
    let kk = (k as usize).min(MAX_K);
    let hist = kk - 1;
    let mut taps = [0.0f32; MAX_K];
    let mut win = [0.0f32; MAX_K];
    let mut j = 0usize;
    while j < kk {
        taps[j] = *w.add(c * kk + j);
        j += 1;
    }
    j = 0;
    while j < hist {
        win[j] = *st.add(c * hist + j);
        j += 1;
    }
    let b = if (bias as usize) != 0 { *bias.add(c) } else { 0.0 };
    let mut t = 0usize;
    while t < len {
        let x = *proj.add((start + t) * p_stride as usize + x_off as usize + c);
        win[hist] = x;
        let mut acc = b;
        j = 0;
        while j < kk {
            acc += taps[j] * win[j];
            j += 1;
        }
        *out.add((start + t) * conv_dim as usize + c) = math::silu_one(acc);
        j = 0;
        while j < hist {
            win[j] = win[j + 1];
            j += 1;
        }
        t += 1;
    }
    j = 0;
    while j < hist {
        *st.add(c * hist + j) = win[j];
        j += 1;
    }
}

/// Sequential SSD recurrence per (item, head). Two threads own one `(head, p)` channel, each holding
/// `n_state / 2` state registers; the pair reduces `C . state` with one XOR shuffle.
/// `xbc` rows are `conv_dim` floats `[x(d_inner) | B(groups * n_state) | C(groups * n_state)]`;
/// `dt` comes from `proj[row * p_stride + dt_off + head]`. State layout `[heads, head_dim, n_state]` f32.
/// Launch: `grid = (heads, n_items, 1), block = (head_dim * 2, 1, 1)` (`head_dim <= 128`, `n_state <= 128`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_f32(
    y: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    d: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    heads: u32,
    head_dim: u32,
    n_state: u32,
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    let h = _block_idx_x() as usize;
    let item = _block_idx_y() as usize;
    let tid = _thread_idx_x() as usize;
    let p = tid >> 1;
    let half = tid & 1;
    let hd = head_dim as usize;
    let ns = n_state as usize;
    let hn = (ns / 2).min(MAX_HALF);
    let g = h / (heads as usize / groups as usize);
    let start = *item_start.add(item) as usize;
    let len = *item_len.add(item) as usize;
    let st = (*state_ptrs.add(item) as *mut f32).add((h * hd + p) * ns + half * hn);
    let mut s = [0.0f32; MAX_HALF];
    let mut i = 0usize;
    while i < hn {
        s[i] = *st.add(i);
        i += 1;
    }
    let a_h = *a.add(h);
    let d_h = *d.add(h);
    let dtb = *dt_bias.add(h);
    let b_off = d_inner as usize + g * ns + half * hn;
    let c_off = d_inner as usize + groups as usize * ns + g * ns + half * hn;
    let mut t = 0usize;
    while t < len {
        let row = start + t;
        let dt = math::softplus_one(*proj.add(row * p_stride as usize + dt_off as usize + h) + dtb);
        let da = math::expf(dt * a_h);
        let x = *xbc.add(row * conv_dim as usize + h * hd + p);
        let dtx = dt * x;
        let bp = xbc.add(row * conv_dim as usize + b_off);
        let cp = xbc.add(row * conv_dim as usize + c_off);
        let mut acc = 0.0f32;
        i = 0;
        while i < hn {
            let sv = s[i] * da + dtx * *bp.add(i);
            s[i] = sv;
            acc += sv * *cp.add(i);
            i += 1;
        }
        acc += shfl_xor(acc, 1);
        if half == 0 {
            *y.add(row * d_inner as usize + h * hd + p) = acc + d_h * x;
        }
        t += 1;
    }
    i = 0;
    while i < hn {
        *st.add(i) = s[i];
        i += 1;
    }
}

/// `out = group_rmsnorm(y * silu(z)) * w` (gate first, then RMSNorm per group of `group_size`;
/// `norm_before_gate = False`). `z` is `proj[row * p_stride + z_off ..]`.
/// Launch: `grid = (m, groups, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_gate_norm_f32(
    out: *mut f32,
    y: *const f32,
    proj: *const f32,
    w: *const f32,
    d_inner: u32,
    group_size: u32,
    p_stride: u32,
    z_off: u32,
    eps: f32,
) {
    let row = _block_idx_x() as usize;
    let g = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let bd = _block_dim_x() as usize;
    let gs = group_size as usize;
    let base = g * gs;
    let mut ss = 0.0f32;
    let mut j = t;
    while j < gs {
        let zv = *proj.add(row * p_stride as usize + z_off as usize + base + j);
        let v = *y.add(row * d_inner as usize + base + j) * math::silu_one(zv);
        ss += v * v;
        j += bd;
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
    let scale = math::rms_scale(*red, gs as f32, eps);
    j = t;
    while j < gs {
        let zv = *proj.add(row * p_stride as usize + z_off as usize + base + j);
        let v = *y.add(row * d_inner as usize + base + j) * math::silu_one(zv);
        *out.add(row * d_inner as usize + base + j) = v * scale * *w.add(base + j);
        j += bd;
    }
}
