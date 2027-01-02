//! Nemotron-H (`nemotron_h` / `nemotron_h_moe`, e.g. Nemotron-Cascade-3-30B-A3B) Mamba-2 kernels
//! (`nemh_*`): causal depthwise conv + SiLU with per-sequence state, the SSD recurrence
//! (state = state * exp(dt * A) + dt * x * B ; y = C . state + D * x) as a sequential kernel for
//! decode / short rows and a chunked three-phase scan for long prefill rows, and the gated group
//! RMSNorm.
//!
//! All kernels take a flat token batch (items concatenated) and one device pointer per item to that
//! sequence's recurrent state for the layer, so decode rows, prefill chunks and speculative-verify
//! rows share one launch. Long rows are split into chunks (`chunk_*` tables) the way Mamba-2's SSD
//! algorithm does (`mamba_chunk_scan_combined`, vLLM `mamba_ssm`): (1) every chunk computes its final
//! state from a zero initial state, (2) a tiny sequential pass over the chunks of each item carries the
//! state across chunk boundaries, (3) every chunk re-runs the recurrence from its true initial state
//! and emits the outputs. Semantics follow HF `modeling_nemotron_h.py`
//! (`NemotronHMamba2Mixer.torch_forward`) and llama.cpp `build_mamba2_layer`.

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

/// Largest conv kernel kept in registers (`conv_kernel - 1` history values).
const MAX_K: usize = 8;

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
unsafe fn shfl_xor_i32(v: i32, lane_mask: u32) -> i32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) o,
        a = in(reg32) v as u32,
        d = in(reg32) lane_mask,
    );
    o as i32
}

#[inline(always)]
unsafe fn warp_sum_f32(mut v: f32) -> f32 {
    v += shfl_xor(v, 16);
    v += shfl_xor(v, 8);
    v += shfl_xor(v, 4);
    v += shfl_xor(v, 2);
    v += shfl_xor(v, 1);
    v
}

#[inline(always)]
unsafe fn warp_amax_f32(mut v: f32) -> f32 {
    let a = shfl_xor(v, 16);
    if a > v {
        v = a;
    }
    let a = shfl_xor(v, 8);
    if a > v {
        v = a;
    }
    let a = shfl_xor(v, 4);
    if a > v {
        v = a;
    }
    let a = shfl_xor(v, 2);
    if a > v {
        v = a;
    }
    let a = shfl_xor(v, 1);
    if a > v {
        v = a;
    }
    v
}

#[inline(always)]
unsafe fn warp_sum_i32(mut v: i32) -> i32 {
    v = v.wrapping_add(shfl_xor_i32(v, 16));
    v = v.wrapping_add(shfl_xor_i32(v, 8));
    v = v.wrapping_add(shfl_xor_i32(v, 4));
    v = v.wrapping_add(shfl_xor_i32(v, 2));
    v = v.wrapping_add(shfl_xor_i32(v, 1));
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

/// Causal depthwise conv1d (kernel `k`) + bias + SiLU over `xBC`, parallel over token chunks (the conv
/// reads only the raw inputs, so a chunk needs no result of its predecessor). Chunk `c` covers tokens
/// `[t0[c], t0[c] + len[c])` of item `item[c]`, whose first row is `item_start[item]`; positions before
/// the item start come from the conv state `[conv_dim, k - 1]` (channel-major, oldest first). The state is
/// NOT updated here (see [`nemh_conv_state_f32`]). `proj` rows are `p_stride` floats; `xBC` starts at
/// column `x_off`. `w` is `[conv_dim, k]`.
/// Launch: `grid = (ceil(conv_dim / 128), n_chunks, 1), block = (128, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_conv_silu_f32(
    out: *mut f32,
    proj: *const f32,
    w: *const f32,
    bias: *const f32,
    state_ptrs: *const u64,
    chunk_item: *const u32,
    chunk_t0: *const u32,
    chunk_len: *const u32,
    item_start: *const u32,
    conv_dim: u32,
    k: u32,
    p_stride: u32,
    x_off: u32,
) {
    let c = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if c >= conv_dim as usize {
        return;
    }
    let ch = _block_idx_y() as usize;
    let item = *chunk_item.add(ch) as usize;
    let t0 = *chunk_t0.add(ch) as usize;
    let len = *chunk_len.add(ch) as usize;
    let start = *item_start.add(item) as usize;
    let st = *state_ptrs.add(item) as *const f32;
    let kk = (k as usize).min(MAX_K);
    let hist = kk - 1;
    let mut taps = [0.0f32; MAX_K];
    let mut win = [0.0f32; MAX_K];
    let mut j = 0usize;
    while j < kk {
        taps[j] = *w.add(c * kk + j);
        j += 1;
    }
    // Window entries for tokens t0 - hist .. t0 - 1 (history), then the current one.
    j = 0;
    while j < hist {
        // position within the item of window slot j (before the current token)
        let pos = t0 as isize - hist as isize + j as isize;
        win[j] = if pos >= 0 {
            *proj.add((start + pos as usize) * p_stride as usize + x_off as usize + c)
        } else {
            // pos in [-hist, -1]: index hist + pos into the stored history
            *st.add(c * hist + (hist as isize + pos) as usize)
        };
        j += 1;
    }
    let b = if (bias as usize) != 0 { *bias.add(c) } else { 0.0 };
    let mut t = 0usize;
    while t < len {
        let x = *proj.add((start + t0 + t) * p_stride as usize + x_off as usize + c);
        win[hist] = x;
        let mut acc = b;
        j = 0;
        while j < kk {
            acc += taps[j] * win[j];
            j += 1;
        }
        *out.add((start + t0 + t) * conv_dim as usize + c) = math::silu_one(acc);
        j = 0;
        while j < hist {
            win[j] = win[j + 1];
            j += 1;
        }
        t += 1;
    }
}

/// New conv state of every item: the last `k - 1` raw inputs (older ones from the previous state when
/// the item is shorter than `k - 1`). Run after [`nemh_conv_silu_f32`].
/// Launch: `grid = (ceil(conv_dim / 128), n_items, 1), block = (128, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_conv_state_f32(
    proj: *const f32,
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
    let hist = (k as usize).min(MAX_K) - 1;
    let mut nw = [0.0f32; MAX_K];
    let mut j = 0usize;
    while j < hist {
        let pos = len as isize - hist as isize + j as isize;
        nw[j] = if pos >= 0 {
            *proj.add((start + pos as usize) * p_stride as usize + x_off as usize + c)
        } else {
            *st.add(c * hist + (hist as isize + pos) as usize)
        };
        j += 1;
    }
    j = 0;
    while j < hist {
        *st.add(c * hist + j) = nw[j];
        j += 1;
    }
}

/// Like [`nemh_conv_state_f32`] for a single sequence (`n_items == 1`), additionally saving the
/// post-token conv state for every token `t` in `0..len` into
/// `ring[t * ring_stride_floats + c * hist ..]`. Eliminates full-layer rollback replay during
/// speculative verify (`truncate` copies `ring[n_keep - 1]` straight back into the live slab).
/// Launch: `grid = (ceil(conv_dim / 128), 1, 1), block = (128, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_conv_state_ring_f32(
    proj: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    ring: *mut f32,
    ring_stride_floats: u32,
    conv_dim: u32,
    k: u32,
    p_stride: u32,
    x_off: u32,
) {
    let c = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if c >= conv_dim as usize {
        return;
    }
    let start = *item_start as usize;
    let len = *item_len as usize;
    let st = *state_ptrs as *mut f32;
    let hist = (k as usize).min(MAX_K) - 1;
    let mut win = [0.0f32; MAX_K];
    let mut j = 0usize;
    while j < hist {
        win[j] = *st.add(c * hist + j);
        j += 1;
    }
    let stride = ring_stride_floats as usize;
    let mut t = 0usize;
    while t < len {
        let x = *proj.add((start + t) * p_stride as usize + x_off as usize + c);
        if hist > 0 {
            j = 0;
            while j + 1 < hist {
                win[j] = win[j + 1];
                j += 1;
            }
            win[hist - 1] = x;
            let dst = ring.add(t * stride + c * hist);
            j = 0;
            while j < hist {
                *dst.add(j) = win[j];
                j += 1;
            }
        }
        t += 1;
    }
    j = 0;
    while j < hist {
        *st.add(c * hist + j) = win[j];
        j += 1;
    }
}

/// 16-byte vector access (state / B / C rows are 16-byte aligned): one `ld.v4` / `st.v4` per 4 floats.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct F4(f32, f32, f32, f32);

/// Two f16 values packed in a `u32` (low half first) to f32.
#[inline(always)]
fn f16x2_to_f32x2(pair: u32) -> (f32, f32) {
    let (lo, hi): (u32, u32);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "{{ .reg .b16 %a, %b; .reg .f32 %fa, %fb; mov.b32 {{%a, %b}}, {p}; cvt.f32.f16 %fa, %a; cvt.f32.f16 %fb, %b; mov.b32 {lo}, %fa; mov.b32 {hi}, %fb; }}",
            lo = out(reg32) lo, hi = out(reg32) hi, p = in(reg32) pair,
            options(pure, nomem, nostack),
        );
    }
    (f32::from_bits(lo), f32::from_bits(hi))
}

/// Round-to-nearest-even pack of two f32 into f16x2 (scalar `cvt`, valid from sm_53).
#[inline(always)]
fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "{{ .reg .b16 %a, %b; .reg .f32 %fa, %fb; mov.b32 %fa, {lo}; mov.b32 %fb, {hi}; cvt.rn.f16.f32 %a, %fa; cvt.rn.f16.f32 %b, %fb; mov.b32 {r}, {{%a, %b}}; }}",
            r = out(reg32) r, lo = in(reg32) lo.to_bits(), hi = in(reg32) hi.to_bits(),
            options(pure, nomem, nostack),
        );
    }
    r
}

#[inline(always)]
fn f16_to_f32(v: u16) -> f32 {
    f16x2_to_f32x2(v as u32).0
}

#[inline(always)]
fn f32_to_f16(v: f32) -> u16 {
    pack_f16x2(v, 0.0) as u16
}

/// Load four state values (f32, or f16 when `H16`) at element offset `i` of `st`.
#[inline(always)]
unsafe fn ld_state4<const H16: bool>(st: *const u8, i: usize) -> F4 {
    if H16 {
        let v = *(st.add(i * 2) as *const [u32; 2]);
        let (a, b) = f16x2_to_f32x2(v[0]);
        let (c, d) = f16x2_to_f32x2(v[1]);
        F4(a, b, c, d)
    } else {
        *(st.add(i * 4) as *const F4)
    }
}

#[inline(always)]
unsafe fn st_state4<const H16: bool>(st: *mut u8, i: usize, v: F4) {
    if H16 {
        *(st.add(i * 2) as *mut [u32; 2]) = [pack_f16x2(v.0, v.1), pack_f16x2(v.2, v.3)];
    } else {
        *(st.add(i * 4) as *mut F4) = v;
    }
}

macro_rules! at_j {
    ($c:expr, $hn:expr, $j:ident, $body:block) => {
        if 4 * $c < $hn {
            let $j: usize = 4 * $c;
            $body
        }
    };
}

/// Fully unrolled `for j in (0..HN).step_by(4)` (`$j` is the first of four consecutive indices).
macro_rules! unroll_hn4 {
    ($hn:expr, $j:ident, $body:block) => {
        at_j!(0, $hn, $j, $body);
        at_j!(1, $hn, $j, $body);
        at_j!(2, $hn, $j, $body);
        at_j!(3, $hn, $j, $body);
        at_j!(4, $hn, $j, $body);
        at_j!(5, $hn, $j, $body);
        at_j!(6, $hn, $j, $body);
        at_j!(7, $hn, $j, $body);
        at_j!(8, $hn, $j, $body);
        at_j!(9, $hn, $j, $body);
        at_j!(10, $hn, $j, $body);
        at_j!(11, $hn, $j, $body);
        at_j!(12, $hn, $j, $body);
        at_j!(13, $hn, $j, $body);
        at_j!(14, $hn, $j, $body);
        at_j!(15, $hn, $j, $body);
    };
}

/// Dispatch a const-generic body on the per-thread state width (`n_state / 2`): fixed trip counts let the
/// compiler keep the state in registers (a runtime-bounded loop spills the array to local memory).
macro_rules! by_half_h {
    ($hn:expr, $f:ident, $h16:tt, ($($arg:expr),*)) => {
        match $hn {
            64 => $f::<64, $h16, false>($($arg),*),
            32 => $f::<32, $h16, false>($($arg),*),
            16 => $f::<16, $h16, false>($($arg),*),
            _ => $f::<8, $h16, false>($($arg),*),
        }
    };
}

macro_rules! by_half_h_ring {
    ($hn:expr, $f:ident, $h16:tt, ($($arg:expr),*)) => {
        match $hn {
            64 => $f::<64, $h16, true>($($arg),*),
            32 => $f::<32, $h16, true>($($arg),*),
            16 => $f::<16, $h16, true>($($arg),*),
            _ => $f::<8, $h16, true>($($arg),*),
        }
    };
}

macro_rules! by_half {
    ($hn:expr, $f:ident, ($($arg:expr),*)) => {
        match $hn {
            64 => $f::<64>($($arg),*),
            32 => $f::<32>($($arg),*),
            16 => $f::<16>($($arg),*),
            _ => $f::<8>($($arg),*),
        }
    };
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
    by_half_h!(
        n_state / 2,
        ssm_seq,
        false,
        (
            y,
            xbc,
            proj,
            dt_bias,
            a,
            d,
            state_ptrs,
            item_start,
            item_len,
            core::ptr::null_mut(),
            0,
            heads,
            head_dim,
            n_state,
            groups,
            conv_dim,
            p_stride,
            dt_off,
            d_inner
        )
    )
}

/// [`nemh_ssm_f32`] with the stored state in f16 (`[heads, head_dim, n_state]` halves; math stays f32).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_f16(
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
    by_half_h!(
        n_state / 2,
        ssm_seq,
        true,
        (
            y,
            xbc,
            proj,
            dt_bias,
            a,
            d,
            state_ptrs,
            item_start,
            item_len,
            core::ptr::null_mut(),
            0,
            heads,
            head_dim,
            n_state,
            groups,
            conv_dim,
            p_stride,
            dt_off,
            d_inner
        )
    )
}

/// [`nemh_ssm_f32`] for a single sequence (`n_items == 1`), additionally saving the post-token
/// SSM state for every token `t` in `0..len` into `ring[t * ring_stride_words * 4 + ...]`
/// (aligned to 16 bytes) for O(1) speculative verify rollback.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_ring_f32(
    y: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    d: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    ring: *mut u8,
    ring_stride_words: u32,
    heads: u32,
    head_dim: u32,
    n_state: u32,
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    by_half_h_ring!(
        n_state / 2,
        ssm_seq,
        false,
        (
            y,
            xbc,
            proj,
            dt_bias,
            a,
            d,
            state_ptrs,
            item_start,
            item_len,
            ring,
            ring_stride_words,
            heads,
            head_dim,
            n_state,
            groups,
            conv_dim,
            p_stride,
            dt_off,
            d_inner
        )
    )
}

/// [`nemh_ssm_ring_f32`] with f16 stored state (math stays f32).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_ring_f16(
    y: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    d: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    ring: *mut u8,
    ring_stride_words: u32,
    heads: u32,
    head_dim: u32,
    n_state: u32,
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    by_half_h_ring!(
        n_state / 2,
        ssm_seq,
        true,
        (
            y,
            xbc,
            proj,
            dt_bias,
            a,
            d,
            state_ptrs,
            item_start,
            item_len,
            ring,
            ring_stride_words,
            heads,
            head_dim,
            n_state,
            groups,
            conv_dim,
            p_stride,
            dt_off,
            d_inner
        )
    )
}

#[inline(always)]
unsafe fn ssm_seq<const HN: usize, const H16: bool, const RING: bool>(
    y: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    d: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    ring: *mut u8,
    ring_stride_words: u32,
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
    let hn = HN;
    let g = h / (heads as usize / groups as usize);
    let start = *item_start.add(item) as usize;
    let len = *item_len.add(item) as usize;
    let st_el = (h * hd + p) * ns + half * hn;
    let st = (*state_ptrs.add(item) as *mut u8).add(st_el * if H16 { 2 } else { 4 });
    let mut s = [0.0f32; HN];
    unroll_hn4!(HN, i, {
        let v = ld_state4::<H16>(st, i);
        s[i] = v.0;
        s[i + 1] = v.1;
        s[i + 2] = v.2;
        s[i + 3] = v.3;
    });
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
        unroll_hn4!(HN, i, {
            let bv = *(bp.add(i) as *const F4);
            let cv = *(cp.add(i) as *const F4);
            let s0 = s[i] * da + dtx * bv.0;
            let s1 = s[i + 1] * da + dtx * bv.1;
            let s2 = s[i + 2] * da + dtx * bv.2;
            let s3 = s[i + 3] * da + dtx * bv.3;
            s[i] = s0;
            s[i + 1] = s1;
            s[i + 2] = s2;
            s[i + 3] = s3;
            acc += s0 * cv.0 + s1 * cv.1 + s2 * cv.2 + s3 * cv.3;
        });
        acc += shfl_xor(acc, 1);
        if half == 0 {
            *y.add(row * d_inner as usize + h * hd + p) = acc + d_h * x;
        }
        if RING {
            let rst = ring.add(t * ring_stride_words as usize * 4 + st_el * if H16 { 2 } else { 4 });
            unroll_hn4!(HN, i, {
                st_state4::<H16>(rst, i, F4(s[i], s[i + 1], s[i + 2], s[i + 3]));
            });
        }
        t += 1;
    }
    unroll_hn4!(HN, i, {
        st_state4::<H16>(st, i, F4(s[i], s[i + 1], s[i + 2], s[i + 3]));
    });
}

/// SSD phase 1: final state of every chunk from a ZERO initial state, plus the chunk's total decay
/// `exp(A * sum(dt))`. `sbuf[(chunk * heads + h) * head_dim * n_state + p * n_state + n]`,
/// `dbuf[chunk * heads + h]`. Chunk `c` covers rows `[chunk_row0[c], chunk_row0[c] + chunk_len[c])`.
/// Launch: `grid = (heads, n_chunks, 1), block = (head_dim * 2, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_chunk_state_f32(
    sbuf: *mut f32,
    dbuf: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    chunk_row0: *const u32,
    chunk_len: *const u32,
    heads: u32,
    head_dim: u32,
    n_state: u32,
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    by_half!(
        n_state / 2,
        chunk_state,
        (
            sbuf, dbuf, xbc, proj, dt_bias, a, chunk_row0, chunk_len, heads, head_dim, n_state, groups, conv_dim,
            p_stride, dt_off, d_inner
        )
    )
}

#[inline(always)]
unsafe fn chunk_state<const HN: usize>(
    sbuf: *mut f32,
    dbuf: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    chunk_row0: *const u32,
    chunk_len: *const u32,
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
    let ch = _block_idx_y() as usize;
    let tid = _thread_idx_x() as usize;
    let p = tid >> 1;
    let half = tid & 1;
    let hd = head_dim as usize;
    let ns = n_state as usize;
    let hn = HN;
    let g = h / (heads as usize / groups as usize);
    let row0 = *chunk_row0.add(ch) as usize;
    let len = *chunk_len.add(ch) as usize;
    let a_h = *a.add(h);
    let dtb = *dt_bias.add(h);
    let b_off = d_inner as usize + g * ns + half * hn;
    let mut s = [0.0f32; HN];
    let mut dt_sum = 0.0f32;
    let mut t = 0usize;
    while t < len {
        let row = row0 + t;
        let dt = math::softplus_one(*proj.add(row * p_stride as usize + dt_off as usize + h) + dtb);
        dt_sum += dt;
        let da = math::expf(dt * a_h);
        let dtx = dt * *xbc.add(row * conv_dim as usize + h * hd + p);
        let bp = xbc.add(row * conv_dim as usize + b_off);
        unroll_hn4!(HN, i, {
            let bv = *(bp.add(i) as *const F4);
            s[i] = s[i] * da + dtx * bv.0;
            s[i + 1] = s[i + 1] * da + dtx * bv.1;
            s[i + 2] = s[i + 2] * da + dtx * bv.2;
            s[i + 3] = s[i + 3] * da + dtx * bv.3;
        });
        t += 1;
    }
    let out = sbuf.add((ch * heads as usize + h) * hd * ns + p * ns + half * hn);
    unroll_hn4!(HN, i, {
        *(out.add(i) as *mut F4) = F4(s[i], s[i + 1], s[i + 2], s[i + 3]);
    });
    if tid == 0 {
        *dbuf.add(ch * heads as usize + h) = math::expf(a_h * dt_sum);
    }
}

/// SSD phase 2: carry the state across the chunks of each item. For chunk `c` of an item (in order):
/// `S_in[c] = running; running = running * dbuf[c] + S[c]` where `running` starts at the item's stored
/// state; `sbuf[c]` is overwritten with `S_in[c]` and the item's state is updated to the final `running`.
/// Launch: `grid = (ceil(heads * head_dim * n_state / 256), n_items, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_chunk_combine_f32(
    sbuf: *mut f32,
    dbuf: *const f32,
    state_ptrs: *const u64,
    item_first_chunk: *const u32,
    item_n_chunks: *const u32,
    heads: u32,
    per_head: u32,
) {
    let e = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    let total = (heads * per_head) as usize;
    if e >= total {
        return;
    }
    let item = _block_idx_y() as usize;
    let first = *item_first_chunk.add(item) as usize;
    let nc = *item_n_chunks.add(item) as usize;
    let st = (*state_ptrs.add(item) as *mut f32).add(e);
    let h = e / per_head as usize;
    let mut run = *st;
    let mut c = 0usize;
    while c < nc {
        let idx = (first + c) * total + e;
        let s_c = *sbuf.add(idx);
        *sbuf.add(idx) = run;
        run = run * *dbuf.add((first + c) * heads as usize + h) + s_c;
        c += 1;
    }
    *st = run;
}

/// [`nemh_ssm_chunk_combine_f32`] with the stored item state in f16.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_chunk_combine_f16(
    sbuf: *mut f32,
    dbuf: *const f32,
    state_ptrs: *const u64,
    item_first_chunk: *const u32,
    item_n_chunks: *const u32,
    heads: u32,
    per_head: u32,
) {
    let e = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    let total = (heads * per_head) as usize;
    if e >= total {
        return;
    }
    let item = _block_idx_y() as usize;
    let first = *item_first_chunk.add(item) as usize;
    let nc = *item_n_chunks.add(item) as usize;
    let st = (*state_ptrs.add(item) as *mut u16).add(e);
    let h = e / per_head as usize;
    let mut run = f16_to_f32(*st);
    let mut c = 0usize;
    while c < nc {
        let idx = (first + c) * total + e;
        let s_c = *sbuf.add(idx);
        *sbuf.add(idx) = run;
        run = run * *dbuf.add((first + c) * heads as usize + h) + s_c;
        c += 1;
    }
    *st = f32_to_f16(run);
}

/// SSD phase 3: like [`nemh_ssm_f32`] but per chunk, starting from `sbuf[chunk]` (the state entering the
/// chunk, from phase 2); does not touch the stored item state.
/// Launch: `grid = (heads, n_chunks, 1), block = (head_dim * 2, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_chunk_scan_f32(
    y: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    d: *const f32,
    sbuf: *const f32,
    chunk_row0: *const u32,
    chunk_len: *const u32,
    heads: u32,
    head_dim: u32,
    n_state: u32,
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    by_half!(
        n_state / 2,
        chunk_scan,
        (
            y, xbc, proj, dt_bias, a, d, sbuf, chunk_row0, chunk_len, heads, head_dim, n_state, groups, conv_dim,
            p_stride, dt_off, d_inner
        )
    )
}

#[inline(always)]
unsafe fn chunk_scan<const HN: usize>(
    y: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    d: *const f32,
    sbuf: *const f32,
    chunk_row0: *const u32,
    chunk_len: *const u32,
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
    let ch = _block_idx_y() as usize;
    let tid = _thread_idx_x() as usize;
    let p = tid >> 1;
    let half = tid & 1;
    let hd = head_dim as usize;
    let ns = n_state as usize;
    let hn = HN;
    let g = h / (heads as usize / groups as usize);
    let row0 = *chunk_row0.add(ch) as usize;
    let len = *chunk_len.add(ch) as usize;
    let st = sbuf.add((ch * heads as usize + h) * hd * ns + p * ns + half * hn);
    let mut s = [0.0f32; HN];
    unroll_hn4!(HN, i, {
        let v = *(st.add(i) as *const F4);
        s[i] = v.0;
        s[i + 1] = v.1;
        s[i + 2] = v.2;
        s[i + 3] = v.3;
    });
    let a_h = *a.add(h);
    let d_h = *d.add(h);
    let dtb = *dt_bias.add(h);
    let b_off = d_inner as usize + g * ns + half * hn;
    let c_off = d_inner as usize + groups as usize * ns + g * ns + half * hn;
    let mut t = 0usize;
    while t < len {
        let row = row0 + t;
        let dt = math::softplus_one(*proj.add(row * p_stride as usize + dt_off as usize + h) + dtb);
        let da = math::expf(dt * a_h);
        let x = *xbc.add(row * conv_dim as usize + h * hd + p);
        let dtx = dt * x;
        let bp = xbc.add(row * conv_dim as usize + b_off);
        let cp = xbc.add(row * conv_dim as usize + c_off);
        let mut acc = 0.0f32;
        unroll_hn4!(HN, i, {
            let bv = *(bp.add(i) as *const F4);
            let cv = *(cp.add(i) as *const F4);
            let s0 = s[i] * da + dtx * bv.0;
            let s1 = s[i + 1] * da + dtx * bv.1;
            let s2 = s[i + 2] * da + dtx * bv.2;
            let s3 = s[i + 3] * da + dtx * bv.3;
            s[i] = s0;
            s[i + 1] = s1;
            s[i + 2] = s2;
            s[i + 3] = s3;
            acc += s0 * cv.0 + s1 * cv.1 + s2 * cv.2 + s3 * cv.3;
        });
        acc += shfl_xor(acc, 1);
        if half == 0 {
            *y.add(row * d_inner as usize + h * hd + p) = acc + d_h * x;
        }
        t += 1;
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

/// Wave 11E: fused causal depthwise conv1d + bias + SiLU + state update for single-token decode items
/// (`len == 1` for every item in `[0..n_items)`). Replaces `nemh_conv_silu_f32` + `nemh_conv_state_f32`
/// with 1 launch and 1 state read.
/// Launch: `grid = (ceil(conv_dim / 128), n_items, 1), block = (128, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_conv_silu_state_m1_f32(
    out: *mut f32,
    proj: *const f32,
    w: *const f32,
    bias: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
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
    let row = *item_start.add(item) as usize;
    let st = *state_ptrs.add(item) as *mut f32;
    let kk = (k as usize).min(MAX_K);
    let hist = kk - 1;
    let mut win = [0.0f32; MAX_K];
    let mut j = 0usize;
    while j < hist {
        win[j] = *st.add(c * hist + j);
        j += 1;
    }
    let x = *proj.add(row * p_stride as usize + x_off as usize + c);
    win[hist] = x;
    let mut acc = if (bias as usize) != 0 { *bias.add(c) } else { 0.0 };
    j = 0;
    while j < kk {
        acc += *w.add(c * kk + j) * win[j];
        j += 1;
    }
    *out.add(row * conv_dim as usize + c) = math::silu_one(acc);
    j = 0;
    while j < hist {
        *st.add(c * hist + j) = win[j + 1];
        j += 1;
    }
}

/// Wave 11E: coalesced 1-token-per-item Mamba-2 SSM decode (`n_state == 128`, `head_dim % 4 == 0`).
/// Maps 1 warp per `(h, p)` and 32 lanes × 4 elements along `n_state = 128` -> 100%-coalesced
/// 512B warp loads/stores (eliminates old 256B uncoalesced stride), 4 regs/thread (0 spill),
/// and `heads * (head_dim / 4)` CTAs (512 CTAs on 64-SM A5000 vs old 32 CTAs!).
/// Launch: `grid = (heads * (head_dim / 4), n_items, 1), block = (128, 1, 1)`.
#[inline(always)]
unsafe fn ssm_m1_body<const H16: bool>(
    y: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    d: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
    heads: u32,
    head_dim: u32,
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let hd = head_dim as usize;
    let p_groups = hd >> 2;
    let bx = _block_idx_x() as usize;
    let h = bx.checked_div(p_groups).unwrap_or(0);
    let p = bx.checked_rem(p_groups).unwrap_or(0) * 4 + warp;
    if h >= heads as usize || p >= hd {
        return;
    }
    let item = _block_idx_y() as usize;
    let row = *item_start.add(item) as usize;
    let hpg = (heads as usize).checked_div(groups as usize).unwrap_or(1);
    let g = h.checked_div(hpg).unwrap_or(0);
    let dt = math::softplus_one(*proj.add(row * p_stride as usize + dt_off as usize + h) + *dt_bias.add(h));
    let da = math::expf(dt * *a.add(h));
    let x = *xbc.add(row * conv_dim as usize + h * hd + p);
    let dtx = dt * x;
    let n_off = lane * 4;
    let b_off = d_inner as usize + g * 128 + n_off;
    let c_off = d_inner as usize + groups as usize * 128 + g * 128 + n_off;
    let bv = *(xbc.add(row * conv_dim as usize + b_off) as *const F4);
    let cv = *(xbc.add(row * conv_dim as usize + c_off) as *const F4);
    let st_el = (h * hd + p) * 128;
    let st = (*state_ptrs.add(item) as *mut u8).add(st_el * if H16 { 2 } else { 4 });
    let sv = ld_state4::<H16>(st, n_off);
    let s0 = sv.0 * da + dtx * bv.0;
    let s1 = sv.1 * da + dtx * bv.1;
    let s2 = sv.2 * da + dtx * bv.2;
    let s3 = sv.3 * da + dtx * bv.3;
    st_state4::<H16>(st, n_off, F4(s0, s1, s2, s3));
    let acc = warp_sum_f32(s0 * cv.0 + s1 * cv.1 + s2 * cv.2 + s3 * cv.3);
    if lane == 0 {
        *y.add(row * d_inner as usize + h * hd + p) = acc + (*d.add(h)) * x;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_m1_f32(
    y: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    d: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
    heads: u32,
    head_dim: u32,
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    ssm_m1_body::<false>(
        y, xbc, proj, dt_bias, a, d, state_ptrs, item_start, heads, head_dim, groups, conv_dim, p_stride, dt_off,
        d_inner,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssm_m1_f16(
    y: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    d: *const f32,
    state_ptrs: *const u64,
    item_start: *const u32,
    heads: u32,
    head_dim: u32,
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    ssm_m1_body::<true>(
        y, xbc, proj, dt_bias, a, d, state_ptrs, item_start, heads, head_dim, groups, conv_dim, p_stride, dt_off,
        d_inner,
    );
}

/// Wave 11E: single-pass `group_rmsnorm(y * silu(z)) * w` fused with 40-byte `ActQ8` output quantization.
/// Caches `v = y * silu(z)` in `smem_f32()` (supports `group_size <= 2048` and `group_size % 32 == 0`),
/// halving `silu` evaluations and eliminating both `yn` f32 round-trip and separate `quantize_act_q8`.
/// Launch: `grid = (m, groups, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_gate_norm_quant_q8_f32(
    out_act: *mut u8,
    out_f32: *mut f32,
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
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let gs = group_size as usize;
    let base = g * gs;
    let v_smem = smem_f32();
    let ws_smem: *mut f32;
    {
        let p: u64;
        core::arch::asm!(
            ".shared .align 8 .b8 nemh_gnq8_ws[32];",
            "cvta.shared.u64 {0}, nemh_gnq8_ws;",
            out(reg64) p,
        );
        ws_smem = p as *mut f32;
    }
    let mut ss = 0.0f32;
    let mut j = tid;
    while j < gs {
        let zv = *proj.add(row * p_stride as usize + z_off as usize + base + j);
        let v = *y.add(row * d_inner as usize + base + j) * math::silu_one(zv);
        *v_smem.add(j) = v;
        ss += v * v;
        j += 256;
    }
    let wsum = warp_sum_f32(ss);
    if lane == 0 {
        *ws_smem.add(wid) = wsum;
    }
    _syncthreads();
    if wid == 0 {
        let v = if lane < 8 { *ws_smem.add(lane) } else { 0.0 };
        let tot = warp_sum_f32(v);
        if lane == 0 {
            *ws_smem = math::rms_scale(tot, gs as f32, eps);
        }
    }
    _syncthreads();
    let scale = *ws_smem;

    let nblk_g = gs >> 5;
    let nblk_row = (d_inner as usize) >> 5;
    let has_f32 = !out_f32.is_null();
    let mut kb = wid;
    while kb < nblk_g {
        let idx = kb * 32 + lane;
        let v = (*v_smem.add(idx)) * scale * (*w.add(base + idx));
        if has_f32 {
            *out_f32.add(row * d_inner as usize + base + idx) = v;
        }
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let sc = v * id;
        let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
        if qi > 127 {
            qi = 127;
        } else if qi < -127 {
            qi = -127;
        }
        let sum_q = warp_sum_i32(qi);
        let bp = out_act.add((row * nblk_row + g * nblk_g + kb) * 40);
        if lane == 0 {
            *(bp as *mut f32) = d;
            *(bp.add(4) as *mut i32) = sum_q;
        }
        *bp.add(8 + lane) = qi as i8 as u8;
        kb += 8;
    }
}
