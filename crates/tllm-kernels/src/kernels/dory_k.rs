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

/// Largest Householder count supported by the scan.
const MMAX: usize = 4;
/// Floats per `(row, key group)` of the Gram buffer.
const GRAM_STRIDE: usize = 16;

/// Index of the `k_a . k_b` entry (`a < b`) of a Gram row.
#[inline(always)]
fn gram_pair(a: usize, b: usize) -> usize {
    b * (b - 1) / 2 + a
}

/// Prepares the conv output rows for [`dory_gdp_scan_f32`]: L2-normalizes every key vector and the query
/// in place (`1 / sqrt(sum + 1e-6)`, the query additionally scaled by `K^-0.5`) and writes the per-(row,
/// key group) Gram entries `k_a . k_b` (`a < b < M`, at `gram_pair`) and `k_a . q` (at `M (M - 1) / 2 + a`)
/// of the normalized vectors to `gram` (`GRAM_STRIDE` floats per group). `conv` rows (`conv_stride`
/// floats) hold `[v_0..v_{M-1} | k_0..k_{M-1} | q]`.
/// Launch: `grid = (m, 1, 1), block = (256, 1, 1)`; requires `groups <= 8`, `K` a multiple of 32.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dory_gdp_prep_f32(
    conv: *mut f32,
    gram: *mut f32,
    gate: *mut f32,
    proj: *const f32,
    a_neg: *const f32,
    dt_bias: *const f32,
    groups: u32,
    k_dim: u32,
    m_hh: u32,
    v_all: u32,
    conv_stride: u32,
    hv_n: u32,
    p_stride: u32,
    b_off: u32,
    a_off: u32,
) {
    let row = _block_idx_x() as usize;
    // Per-(row, head) gates `[decay, beta_0.. beta_{M-1}]` (4 floats).
    {
        let h = _thread_idx_x() as usize;
        if h < hv_n as usize {
            let prow = proj.add(row * p_stride as usize);
            let g = *a_neg.add(h) * math::softplus_one(*prow.add(a_off as usize + h) + *dt_bias.add(h));
            let o = gate.add((row * hv_n as usize + h) * 4);
            *o = math::expf(g);
            let mut si = 0usize;
            while si < (m_hh as usize).min(3) {
                *o.add(1 + si) = math::sigmoid_one(*prow.add(b_off as usize + si * hv_n as usize + h));
                si += 1;
            }
        }
    }
    let warp = (_thread_idx_x() / 32) as usize;
    let lane = (_thread_idx_x() % 32) as usize;
    let kd = k_dim as usize;
    let g_n = groups as usize;
    let mm = (m_hh as usize).min(MMAX);
    let kall = g_n * kd;
    let crow = conv.add(row * conv_stride as usize);
    let kbase = crow.add(v_all as usize);
    let q_scale = 1.0 / math::sqrtf(kd as f32);
    let n_vec = (mm + 1) * g_n;
    let mut idx = warp;
    while idx < n_vec {
        let vi = idx / g_n;
        let g = idx % g_n;
        let p = kbase.add(vi * kall + g * kd);
        let mut ss = 0.0f32;
        let mut i = lane;
        while i < kd {
            let v = *p.add(i);
            ss += v * v;
            i += 32;
        }
        ss = warp_sum(ss);
        let mut inv = 1.0 / math::sqrtf(ss + 1e-6);
        if vi == mm {
            inv *= q_scale;
        }
        i = lane;
        while i < kd {
            *p.add(i) *= inv;
            i += 32;
        }
        idx += 8;
    }
    _syncthreads();
    let mut g = warp;
    while g < g_n {
        let out = gram.add((row * g_n + g) * GRAM_STRIDE);
        let mut b = 1usize;
        while b <= mm {
            // `b == mm` addresses the query: its dots with every key.
            let pb = kbase.add(b.min(mm) * kall + g * kd);
            let mut a = 0usize;
            while a < b {
                let pa = kbase.add(a * kall + g * kd);
                let mut d = 0.0f32;
                let mut i = lane;
                while i < kd {
                    d += *pa.add(i) * *pb.add(i);
                    i += 32;
                }
                d = warp_sum(d);
                if lane == 0 {
                    if b < mm {
                        *out.add(gram_pair(a, b)) = d;
                    } else {
                        // b == mm: `pb` is q.
                        *out.add(mm * (mm - 1) / 2 + a) = d;
                    }
                }
                a += 1;
            }
            b += 1;
        }
        g += 8;
    }
}

/// 16-byte non-coherent global load (`ld.global.nc.v4.f32`); `p` must be 16-byte aligned.
#[inline(always)]
unsafe fn ldg4(p: *const f32) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    core::arch::asm!(
        "ld.global.nc.v4.f32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        a = out(reg32) a,
        b = out(reg32) b,
        c = out(reg32) c,
        d = out(reg32) d,
        p = in(reg64) p,
    );
    [a, b, c, d]
}

/// Gated DeltaProduct recurrence of every (item, value head) over rows prepared by
/// [`dory_gdp_prep_f32`]. State `S[hv][V][K]`; per token the `M` Householder sub-steps are folded into two
/// passes over the state using the Gram entries: with `S0 = decay * S`, `kv_a = S0 k_a + sum_{b<a} d_b (k_b . k_a)`,
/// `d_a = beta_a (v_a - kv_a)`, `o = S0 q + sum_a d_a (k_a . q)` and `S = S0 + sum_a d_a k_a^T`.
/// Four lanes own one state row (`K / 4` elements each, reduced with two shuffles); the next token's keys,
/// Gram entries, gates and values are loaded into registers while the current token is computed (no shared
/// memory, no barriers). `conv` rows hold `[v | k | q]` (`conv_stride` floats); `gate` rows are `HV * 4`
/// floats `[decay, beta_0..]` per head. `state_ptrs[item]` addresses the item's `[HV][V][K]` state (read and
/// updated); when `snap_ptrs[item] != 0` the state after token `t` (for `t < len - 1`) is also written to
/// `snap + t * snap_stride + snap_off`. Output `y` rows are `HV * V` floats.
/// Launch: `grid = (HV, n_items, 1), block = (128, 1, 1)`; requires `V <= 32`, `K` in {16, 32, 64}.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dory_gdp_scan_f32(
    y: *mut f32,
    conv: *const f32,
    gram: *const f32,
    gate: *const f32,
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
    snap_stride: u32,
    snap_off: u32,
) {
    macro_rules! go {
        ($k:literal, $m:literal) => {
            scan_body::<$k, $m>(
                y,
                conv,
                gram,
                gate,
                state_ptrs,
                snap_ptrs,
                item_start,
                item_len,
                hv_n,
                groups,
                v_dim,
                conv_stride,
                snap_stride,
                snap_off,
            )
        };
    }
    macro_rules! by_m {
        ($k:literal) => {
            match m_hh {
                1 => go!($k, 1),
                2 => go!($k, 2),
                4 => go!($k, 4),
                _ => go!($k, 3),
            }
        };
    }
    match k_dim {
        64 => by_m!(64),
        32 => by_m!(32),
        _ => by_m!(16),
    }
}

/// One token's inputs of a (row, head) thread.
#[derive(Clone, Copy)]
struct Tok {
    k: [f32; 80],
    gram: [f32; 16],
    gate: [f32; 4],
    v: [f32; 4],
}

#[inline(always)]
unsafe fn load_tok<const KD: usize, const MM: usize>(
    t: &mut Tok,
    conv: *const f32,
    gram: *const f32,
    gate: *const f32,
    r: usize,
    cs: usize,
    vall: usize,
    kall: usize,
    grp: usize,
    g_n: usize,
    hv: usize,
    hvn: usize,
    vd: usize,
    j: usize,
    qd: usize,
) {
    let kq = KD / 4;
    let kp = conv.add(r * cs + MM * vall + grp * KD + qd * kq);
    let mut w = 0usize;
    while w <= MM {
        let p = kp.add(w * kall);
        let mut u = 0usize;
        while u < kq / 4 {
            let f = ldg4(p.add(u * 4));
            t.k[w * 16 + u * 4] = f[0];
            t.k[w * 16 + u * 4 + 1] = f[1];
            t.k[w * 16 + u * 4 + 2] = f[2];
            t.k[w * 16 + u * 4 + 3] = f[3];
            u += 1;
        }
        w += 1;
    }
    let gp = gram.add((r * g_n + grp) * GRAM_STRIDE);
    let mut u = 0usize;
    while u < 4 {
        let f = ldg4(gp.add(u * 4));
        t.gram[u * 4] = f[0];
        t.gram[u * 4 + 1] = f[1];
        t.gram[u * 4 + 2] = f[2];
        t.gram[u * 4 + 3] = f[3];
        u += 1;
    }
    t.gate = ldg4(gate.add((r * hvn + hv) * 4));
    let vp = conv.add(r * cs + hv * vd + j);
    let mut a = 0usize;
    while a < MM {
        t.v[a] = *vp.add(a * vall);
        a += 1;
    }
}

#[inline(always)]
unsafe fn scan_body<const KD: usize, const MM: usize>(
    y: *mut f32,
    conv: *const f32,
    gram: *const f32,
    gate: *const f32,
    state_ptrs: *const u64,
    snap_ptrs: *const u64,
    item_start: *const u32,
    item_len: *const u32,
    hv_n: u32,
    groups: u32,
    v_dim: u32,
    conv_stride: u32,
    snap_stride: u32,
    snap_off: u32,
) {
    let kq: usize = KD / 4;
    let tid = _thread_idx_x() as usize;
    let hv = _block_idx_x() as usize;
    let item = _block_idx_y() as usize;
    let j = tid >> 2;
    let qd = tid & 3;
    let hvn = hv_n as usize;
    let vd = v_dim as usize;
    let g_n = groups as usize;
    let grp = hv / (hvn / g_n);
    let start = *item_start.add(item) as usize;
    let len = *item_len.add(item) as usize;
    let vall = hvn * vd;
    let kall = g_n * KD;
    let cs = conv_stride as usize;
    let st = (*state_ptrs.add(item) as *mut f32).add(hv * vd * KD);
    let snap = *snap_ptrs.add(item) as *mut f32;
    let active = j < vd;
    let jr = if active { j } else { vd - 1 };

    let mut s = [0.0f32; 16];
    if active {
        let row = st.add(j * KD + qd * kq);
        let mut i = 0usize;
        while i < kq {
            s[i] = *row.add(i);
            i += 1;
        }
    }
    let mut cur = Tok { k: [0.0; 80], gram: [0.0; 16], gate: [0.0; 4], v: [0.0; 4] };
    let mut nxt = cur;
    if len > 0 {
        load_tok::<KD, MM>(&mut cur, conv, gram, gate, start, cs, vall, kall, grp, g_n, hv, hvn, vd, jr, qd);
    }
    let mut t = 0usize;
    while t < len {
        if t + 1 < len {
            load_tok::<KD, MM>(
                &mut nxt,
                conv,
                gram,
                gate,
                start + t + 1,
                cs,
                vall,
                kall,
                grp,
                g_n,
                hv,
                hvn,
                vd,
                jr,
                qd,
            );
        }
        let decay = cur.gate[0];
        // pass 1: S . k_a (a < MM) and S . q
        let mut dots = [0.0f32; MMAX + 1];
        let mut w = 0usize;
        while w <= MM {
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut i = 0usize;
            while i < kq {
                acc0 += s[i] * cur.k[w * 16 + i];
                acc1 += s[i + 1] * cur.k[w * 16 + i + 1];
                i += 2;
            }
            dots[w] = acc0 + acc1;
            w += 1;
        }
        w = 0;
        while w <= MM {
            dots[w] += shfl_xor(dots[w], 1);
            dots[w] += shfl_xor(dots[w], 2);
            w += 1;
        }
        // scalar recurrence over the Householder steps
        let mut d = [0.0f32; MMAX];
        let mut a = 0usize;
        while a < MM {
            let mut kv = decay * dots[a];
            let mut b = 0usize;
            while b < a {
                kv += d[b] * cur.gram[gram_pair(b, a)];
                b += 1;
            }
            d[a] = cur.gate[1 + a] * (cur.v[a] - kv);
            a += 1;
        }
        let mut o = decay * dots[MM];
        a = 0;
        while a < MM {
            o += d[a] * cur.gram[MM * (MM - 1) / 2 + a];
            a += 1;
        }
        // pass 2: S = decay * S + sum_a d_a k_a
        let mut i = 0usize;
        while i < kq {
            let mut v = decay * s[i];
            a = 0;
            while a < MM {
                v += d[a] * cur.k[a * 16 + i];
                a += 1;
            }
            s[i] = v;
            i += 1;
        }
        let r = start + t;
        if active {
            if qd == 0 {
                *y.add(r * vall + hv * vd + j) = o;
            }
            if (snap as usize) != 0 && t + 1 < len {
                let dst = snap.add(t * snap_stride as usize + snap_off as usize + (hv * vd + j) * KD + qd * kq);
                i = 0;
                while i < kq {
                    *dst.add(i) = s[i];
                    i += 1;
                }
            }
        }
        cur = nxt;
        t += 1;
    }
    if active {
        let row = st.add(j * KD + qd * kq);
        let mut i = 0usize;
        while i < kq {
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
