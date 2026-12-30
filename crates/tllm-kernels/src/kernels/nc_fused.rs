//! Fused `NemoChonk` decode helpers: the 3-stream wide-residual ("hyper-connection") readout,
//! readout + RMSNorm, and the in-place write/retention mix. Each replaces a chain of
//! `memcpy` + `scale_f32` + `add_assign_f32` launches (~8 per readout, ~33 per write at
//! `hc_count = 3`) with ONE launch, and reproduces those chains bit-for-bit: the same
//! products and sums in the same order, every `f32` op emitted as a non-contractible
//! `mul.rn` / `add.rn` (rustc never fuses `a * b + c` into an `fma`).
//!
//! Coefficient conventions (packed by the host from `WideConn`):
//! * readout: `v = s0 * c0`, then `v = v + s_j * c_j` for each `j >= 1` with bit `j` of `mask`.
//!   The host passes `c0 = 1.0` where the eager chain skipped the scale (`x * 1.0 == x`).
//! * write: output stream `o` starts from its first active input `j` (bit `o * 4 + j` of
//!   `mask`) as `s_j * m[o][j]` (host passes `1.0` where the eager chain skipped the scale),
//!   accumulates `v = v + s_j * m[o][j]` for later active inputs, is `0.0` with no active
//!   input, and finally adds `branch * w[o]` when bit `o` of `wmask` is set.

use crate::math;
use core::arch::nvptx::*;

/// Fully unroll `0..4` with a constant index (guarded by `$v < $lim`) so the small per-stream
/// arrays stay in registers instead of spilling to local memory.
macro_rules! u4 {
    ($v:ident, $lim:expr, $body:block) => {{
        { let $v: usize = 0; if $v < $lim $body }
        { let $v: usize = 1; if $v < $lim $body }
        { let $v: usize = 2; if $v < $lim $body }
        { let $v: usize = 3; if $v < $lim $body }
    }};
}

/// Up to four stream pointers selected by index (`hc_count <= 4`).
#[inline(always)]
unsafe fn pick(s0: *const f32, s1: *const f32, s2: *const f32, s3: *const f32, j: usize) -> *const f32 {
    match j {
        0 => s0,
        1 => s1,
        2 => s2,
        _ => s3,
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_read_one(
    s0: *const f32,
    s1: *const f32,
    s2: *const f32,
    s3: *const f32,
    idx: usize,
    n_streams: u32,
    mask: u32,
    c: [f32; 4],
) -> f32 {
    let mut v = *s0.add(idx) * c[0];
    u4!(j, n_streams as usize, {
        if j >= 1 && mask & (1 << j) != 0 {
            v += *pick(s0, s1, s2, s3, j).add(idx) * c[j];
        }
    });
    v
}

/// Wide-residual readout `out[i] = sum_j c_j * s_j[off + i]` (see module docs), `i < n`.
/// Launch `grid(n)` (256 threads).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn nc_hc_read_f32(
    out: *mut f32,
    s0: *const f32,
    s1: *const f32,
    s2: *const f32,
    s3: *const f32,
    off: u32,
    n: u32,
    n_streams: u32,
    mask: u32,
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,
) {
    let i = _block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32;
    if i >= n {
        return;
    }
    *out.add(i as usize) = hc_read_one(s0, s1, s2, s3, (off + i) as usize, n_streams, mask, [c0, c1, c2, c3]);
}

/// Wide-residual readout fused with RMSNorm: per row, `read = sum_j c_j * s_j` (stored to
/// `read_out`) and `norm_out = read * rms_scale(read) * w` — the exact arithmetic of
/// `nc_hc_read_f32` followed by `rms_norm_f32` (same strided sum-of-squares order and the same
/// shared-memory tree, so the result is bit-identical).
/// Launch `grid = (n_rows, 1, 1)`, `block = (256, 1, 1)` (power of two, `<= 2048`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn nc_hc_read_norm_f32(
    norm_out: *mut f32,
    read_out: *mut f32,
    s0: *const f32,
    s1: *const f32,
    s2: *const f32,
    s3: *const f32,
    w: *const f32,
    eps: f32,
    n_rows: u32,
    dim: u32,
    n_streams: u32,
    mask: u32,
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,
) {
    let row = _block_idx_x() as u32;
    if row >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let base = (row * dim) as usize;
    let c = [c0, c1, c2, c3];
    let mut ss = 0.0f32;
    let mut j = t;
    while j < dim {
        let v = hc_read_one(s0, s1, s2, s3, base + j as usize, n_streams, mask, c);
        *read_out.add(base + j as usize) = v;
        ss += v * v;
        j += bd;
    }
    let red = super::smem_f32();
    *red.add(t as usize) = ss;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            *red.add(t as usize) += *red.add((t + step) as usize);
        }
        _syncthreads();
        step >>= 1;
    }
    let scale = math::rms_scale(*red.add(0), dim as f32, eps);
    // Each thread re-reads only the elements it wrote itself (same `j` stride), so no barrier
    // is needed between the store above and this load.
    let mut j = t;
    while j < dim {
        *norm_out.add(base + j as usize) = *read_out.add(base + j as usize) * scale * *w.add(j as usize);
        j += bd;
    }
}

/// In-place wide-residual write + retention mix over all `n_streams` streams (see module docs):
/// `s_o[i] = sum_j m[o][j] * s_j[i] + w[o] * branch[i]` for every output stream `o`, reading all
/// inputs of element `i` before writing any output, so no second stream set is needed.
/// `m{o}{j}` is row-major `[out][in]`. Launch `grid(n)` (256 threads).
#[no_mangle]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub unsafe extern "ptx-kernel" fn nc_hc_write_f32(
    s0: *mut f32,
    s1: *mut f32,
    s2: *mut f32,
    s3: *mut f32,
    branch: *const f32,
    n: u32,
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
) {
    let i = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if i >= n as usize {
        return;
    }
    let nc = n_streams as usize;
    let mut x = [0.0f32; 4];
    u4!(j, nc, {
        x[j] = *pick(s0, s1, s2, s3, j).add(i);
    });
    let m = [[m00, m01, m02, m03], [m10, m11, m12, m13], [m20, m21, m22, m23], [m30, m31, m32, m33]];
    let wv = [w0, w1, w2, w3];
    let br = *branch.add(i);
    let mut y = [0.0f32; 4];
    u4!(o, nc, {
        let mut v = 0.0f32;
        let mut init = false;
        u4!(j, nc, {
            if mask & (1 << (o * 4 + j)) != 0 {
                if init {
                    v += x[j] * m[o][j];
                } else {
                    v = x[j] * m[o][j];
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
        *(pick(s0, s1, s2, s3, o) as *mut f32).add(i) = y[o];
    });
}

/// On-GPU MoE grouping for the grouped `dp4a` expert kernels, with a compacted active list:
/// buckets every pair `p < n_pairs` whose `top_ids[p]` lies in `[exp_start, exp_start +
/// exp_count)` into `exp_pairs[le * 64 + slot]` (`exp_counts[le]`, capped at 64 — each token
/// routes to distinct experts, so `<= 64` tokens never overflow), and appends every local expert
/// with at least one pair to `active[..*n_active]` (order unspecified; each expert's work is
/// independent). `exp_count <= 1024`. Launch `grid = (1, 1, 1)`, `block = (256, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn nc_moe_group_active_u32(
    exp_counts: *mut u32,
    exp_pairs: *mut u32,
    active: *mut u32,
    n_active: *mut u32,
    top_ids: *const u32,
    n_pairs: u32,
    exp_start: u32,
    exp_count: u32,
) {
    let t = _thread_idx_x() as usize;
    let ec = (exp_count as usize).min(1024);
    let sm = super::smem_f32() as *mut u32; // [1024] counts + [1] active counter
    let mut e = t;
    while e < ec {
        *sm.add(e) = 0;
        e += 256;
    }
    if t == 0 {
        *sm.add(1024) = 0;
    }
    _syncthreads();
    let mut p = t as u32;
    while p < n_pairs {
        let eid = *top_ids.add(p as usize);
        if eid >= exp_start && eid < exp_start + ec as u32 {
            let le = (eid - exp_start) as usize;
            let slot: u32;
            core::arch::asm!(
                "atom.add.u32 {old}, [{ptr}], 1;",
                old = out(reg32) slot,
                ptr = in(reg64) sm.add(le),
                options(nostack),
            );
            if slot < 64 {
                *exp_pairs.add(le * 64 + slot as usize) = p;
            }
        }
        p += 256;
    }
    _syncthreads();
    let mut e = t;
    while e < ec {
        let c = *sm.add(e);
        *exp_counts.add(e) = if c < 64 { c } else { 64 };
        if c > 0 {
            let pos: u32;
            core::arch::asm!(
                "atom.add.u32 {old}, [{ptr}], 1;",
                old = out(reg32) pos,
                ptr = in(reg64) sm.add(1024),
                options(nostack),
            );
            *active.add(pos as usize) = e as u32;
        }
        e += 256;
    }
    _syncthreads();
    if t == 0 {
        *n_active = *sm.add(1024);
    }
}

/// CUDA-graph form of `dsa_index_score_rows_fp8_f32`: identical math, but `len_base` is read
/// from device memory (`*lens`, the decode `seq_lens[0]`) so one captured launch serves every
/// step. The grid is sized for a capacity bucket; key tiles at or past the live length exit.
/// Launch `grid = (ceil(cap / 64), ceil(n_rows / 16), 1)`, `block = (256, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn nc_dsa_score_rows_dev_fp8_f32(
    scores: *mut f32,
    q_all: *const f32,
    w_vec: *const f32,
    idx_pool: *const u8,
    block_table: *const u32,
    n_rows: u32,
    s_stride: u32,
    lens: *const u32,
    row_off: u32,
    block_size: u32,
    idx_heads: u32,
    idx_dim: u32,
    w_scale: f32,
) {
    super::dsa_index_score_rows_core(
        scores,
        q_all,
        w_vec,
        idx_pool,
        block_table,
        n_rows,
        s_stride,
        *lens,
        row_off,
        block_size,
        idx_heads,
        idx_dim,
        w_scale,
    );
}

/// Wide-residual readout fused with `RMSNorm` + `ActQ8` quantization (`dim % 32 == 0`).
/// `norm_out` and `read_out` are both nullable (`null` skips writing them when only `ActQ8`
/// or `ActQ8 + norm_out` is needed!). Launch `grid = (n_rows, 1, 1), block = (256, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn nc_hc_read_norm_quant_q8_f32(
    out_act: *mut u8,
    norm_out: *mut f32,
    read_out: *mut f32,
    s0: *const f32,
    s1: *const f32,
    s2: *const f32,
    s3: *const f32,
    w: *const f32,
    eps: f32,
    n_rows: u32,
    dim: u32,
    n_streams: u32,
    mask: u32,
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,
) {
    let row = _block_idx_x() as u32;
    if row >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let wid = t >> 5;
    let lane = t & 31;
    let base = (row * dim) as usize;
    let c = [c0, c1, c2, c3];
    let mut ss = 0.0f32;
    let mut j = t;
    while j < dim {
        let v = hc_read_one(s0, s1, s2, s3, base + j as usize, n_streams, mask, c);
        if !read_out.is_null() {
            *read_out.add(base + j as usize) = v;
        }
        ss += v * v;
        j += bd;
    }
    let red = super::smem_f32();
    *red.add(t as usize) = ss;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            *red.add(t as usize) += *red.add((t + step) as usize);
        }
        _syncthreads();
        step >>= 1;
    }
    let scale = math::rms_scale(*red.add(0), dim as f32, eps);
    let n_blk_row = dim >> 5;
    let mut blk = wid;
    while blk < n_blk_row {
        let col = (blk * 32 + lane) as usize;
        let rv = if !read_out.is_null() {
            *read_out.add(base + col)
        } else {
            hc_read_one(s0, s1, s2, s3, base + col, n_streams, mask, c)
        };
        let nv = rv * scale * *w.add(col);
        if !norm_out.is_null() {
            *norm_out.add(base + col) = nv;
        }
        super::fused_ops::warp_quantize_q8_store(
            out_act.add((row as usize * n_blk_row as usize + blk as usize) * 40),
            lane,
            nv,
        );
        blk += 8;
    }
}

/// Fused GDP output gate (`v_out *= silu(gate)`) + grouped `RMSNorm(head_v)` * `nw` + `ActQ8`
/// quantization (`head_v % 32 == 0`). Replaces 4 launches per GDP layer with 1!
/// `out_act` and `nw` are nullable; `nw_is_full != 0` indexes `nw[h * head_v + j]`, else `nw[j]`.
/// Launch `grid = (t_n * nh_sh, 1, 1), block = (128, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gdp_gate_norm_quant_q8_f32(
    out_act: *mut u8,
    v_out: *mut f32,
    qkvg_all: *const f32,
    nw: *const f32,
    eps: f32,
    t_n: u32,
    nh_sh: u32,
    head_v: u32,
    total_qkvg: u32,
    conv_dim: u32,
    nw_is_full: u32,
) {
    let idx_head = _block_idx_x() as usize;
    let total_heads = (t_n * nh_sh) as usize;
    if idx_head >= total_heads {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32; // 128 = 4 warps
    let wid = t >> 5;
    let lane = t & 31;
    let nh = nh_sh as usize;
    let hv = head_v as usize;
    let ti = idx_head / nh;
    let h = idx_head % nh;
    let v_base = idx_head * hv;
    let g_base = ti * total_qkvg as usize + conv_dim as usize + h * hv;

    let mut ss = 0.0f32;
    let mut j = t as usize;
    while j < hv {
        let gv = *v_out.add(v_base + j) * math::silu_one(*qkvg_all.add(g_base + j));
        *v_out.add(v_base + j) = gv;
        ss += gv * gv;
        j += bd as usize;
    }
    let red = super::smem_f32();
    *red.add(t as usize) = ss;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            *red.add(t as usize) += *red.add((t + step) as usize);
        }
        _syncthreads();
        step >>= 1;
    }
    let scale = math::rms_scale(*red.add(0), head_v as f32, eps);
    let n_blk_hv = head_v >> 5;
    let mut blk = wid;
    while blk < n_blk_hv {
        let col = (blk * 32 + lane) as usize;
        let wv = if nw.is_null() {
            1.0
        } else if nw_is_full != 0 {
            *nw.add(h * hv + col)
        } else {
            *nw.add(col)
        };
        let nv = *v_out.add(v_base + col) * scale * wv;
        *v_out.add(v_base + col) = nv;
        if !out_act.is_null() {
            super::fused_ops::warp_quantize_q8_store(
                out_act.add((idx_head * n_blk_hv as usize + blk as usize) * 40),
                lane,
                nv,
            );
        }
        blk += 4;
    }
}

/// Fused MoE compacted activation + `ActQ8` quantization over `0 .. *n_local_ptr` local pairs
/// (`n_ff % 32 == 0`). Eliminates quantizing the 7/8ths of global pairs not owned by this GPU!
/// Launch `grid = (ceil((n_ff / 32) / 8), max_pairs, 1), block = (256, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn moe_act_quant_q8_dev_f32(
    out_act: *mut u8,
    x: *const f32,
    up: *const f32,
    n_local_ptr: *const u32,
    n_ff: u32,
    act_kind: u32,
    clamp: f32,
) {
    let row = _block_idx_y() as u32;
    if row >= *n_local_ptr {
        return;
    }
    let t = _thread_idx_x() as u32;
    let wid = t >> 5;
    let lane = t & 31;
    let n_blk_row = n_ff >> 5;
    let blk = _block_idx_x() as u32 * 8 + wid;
    if blk >= n_blk_row {
        return;
    }
    let idx = row as usize * n_ff as usize + (blk * 32 + lane) as usize;
    let g = *x.add(idx);
    let a = if act_kind == 2 {
        let rv = if g > 0.0 { g } else { 0.0 };
        let sq = rv * rv;
        if clamp > 0.0 {
            math::softcap_one(sq, clamp)
        } else {
            sq
        }
    } else {
        g / (1.0 + math::expf(-g))
    };
    let nv = if up.is_null() { a } else { a * *up.add(idx) };
    super::fused_ops::warp_quantize_q8_store(
        out_act.add((row as usize * n_blk_row as usize + blk as usize) * 40),
        lane,
        nv,
    );
}

// ----------------------------------------------------------------------------
// 8-warp `ld.global.nc.v4` shared-memory-staged Grouped MoE (`MXFP4` & `Q8_0`)
// ----------------------------------------------------------------------------

const MOE_V4_CHUNK: usize = 32;
const MOE_V4_SLICE: usize = 1104; // 32 * 34 + 16 (fits both Q8_0 1088 B and MXFP4 544 B)

macro_rules! moe_u8 {
    ($i:ident < $lim:expr => $body:block) => {{
        { let $i: usize = 0; if $i < $lim $body }
        { let $i: usize = 1; if $i < $lim $body }
        { let $i: usize = 2; if $i < $lim $body }
        { let $i: usize = 3; if $i < $lim $body }
        { let $i: usize = 4; if $i < $lim $body }
        { let $i: usize = 5; if $i < $lim $body }
        { let $i: usize = 6; if $i < $lim $body }
        { let $i: usize = 7; if $i < $lim $body }
    }};
}

#[inline(always)]
unsafe fn mv4_ldg_v4_bounded(w: *const u8, byte_off: usize, w_end: usize) -> [u32; 4] {
    if byte_off + 16 <= w_end {
        let (r0, r1, r2, r3): (u32, u32, u32, u32);
        core::arch::asm!(
            "ld.global.nc.v4.b32 {{{r0},{r1},{r2},{r3}}}, [{p}];",
            r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
            p = in(reg64) w.add(byte_off),
            options(readonly, nostack),
        );
        [r0, r1, r2, r3]
    } else if byte_off < w_end {
        let mut tmp = [0u32; 4];
        let mut b = 0usize;
        while b < 16 && byte_off + b < w_end {
            tmp[b >> 2] |= (*w.add(byte_off + b) as u32) << ((b & 3) * 8);
            b += 1;
        }
        tmp
    } else {
        [0; 4]
    }
}

#[inline(always)]
unsafe fn mv4_ldg_v2(p: *const u8) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.b32 {{{r0},{r1}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [r0, r1]
}

#[inline(always)]
unsafe fn mv4_ldg_f32(p: *const u8) -> f32 {
    let r: u32;
    core::arch::asm!("ld.global.nc.b32 {r}, [{p}];", r = out(reg32) r, p = in(reg64) p, options(readonly, nostack));
    f32::from_bits(r)
}

#[inline(always)]
unsafe fn mv4_sts_v4(addr: u32, v: [u32; 4]) {
    core::arch::asm!(
        "st.shared.v4.b32 [{a}], {{{x},{y},{z},{w}}};",
        a = in(reg32) addr,
        x = in(reg32) v[0], y = in(reg32) v[1], z = in(reg32) v[2], w = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn mv4_lds_u32(addr: u32) -> u32 {
    let r: u32;
    core::arch::asm!("ld.shared.b32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) addr, options(readonly, nostack));
    r
}

#[inline(always)]
unsafe fn mv4_lds_u32_b2(addr: u32) -> u32 {
    let out: u32;
    core::arch::asm!(
        "{{ .reg .b32 %lo, %hi; ld.shared.u16 %lo, [{a}]; ld.shared.u16 %hi, [{a}+2]; bfi.b32 {o}, %hi, %lo, 16, 16; }}",
        o = out(reg32) out,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    out
}

#[inline(always)]
unsafe fn mv4_lds_f16_as_f32(addr: u32) -> f32 {
    let bits: u32;
    core::arch::asm!(
        "{{ .reg .b16 %h; .reg .f32 %f; ld.shared.b16 %h, [{a}]; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
        o = out(reg32) bits,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    f32::from_bits(bits)
}

#[inline(always)]
unsafe fn mv4_syncwarp() {
    core::arch::asm!("bar.warp.sync 0xffffffff;", options(nostack));
}

#[inline(always)]
fn mv4_shf_r(a: u32, b: u32, sh: u32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "shf.r.clamp.b32 {r}, {a}, {b}, {s};",
            r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, s = in(reg32) sh,
            options(pure, nomem, nostack),
        );
    }
    r
}

#[inline(always)]
fn mv4_prmt(a: u32, b: u32, sel: u32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "prmt.b32 {r}, {a}, {b}, {s};",
            r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, s = in(reg32) sel,
            options(pure, nomem, nostack),
        );
    }
    r
}

#[inline(always)]
fn mv4_mxfp4_lut4(q: u32) -> u32 {
    const POS0: u32 = 0x0302_0100;
    const POS1: u32 = 0x0c08_0604;
    const NEG0: u32 = 0xfdfe_ff00;
    const NEG1: u32 = 0xf4f8_fafc;
    let sel = q & 0x7777;
    let pos = mv4_prmt(POS0, POS1, sel);
    let neg = mv4_prmt(NEG0, NEG1, sel);
    let mask = mv4_prmt(0x0000_ff00, 0, (q >> 3) & 0x1111);
    (pos & !mask) | (neg & mask)
}

#[inline(always)]
unsafe fn mv4_decode_smem_blk(sbase: u32, delta: usize, lane: usize, ty: u32) -> (f32, [u32; 8]) {
    if ty == 39 {
        let o = delta + lane * 17;
        let wb = sbase + (o & !3) as u32;
        let sub = (o & 3) as u32;
        let mut wv = [0u32; 5];
        moe_u8!(i < 5 => {
            wv[i] = mv4_lds_u32(wb + (i as u32) * 4);
        });
        let e = ((wv[0] >> (8 * sub)) & 0xff) as u8;
        let dw = 0.5 * math::e8m0_to_f32(e);
        let sh = 8 * (sub + 1);
        let mut q = [0u32; 8];
        moe_u8!(i < 4 => {
            let r = mv4_shf_r(wv[i], wv[i + 1], sh);
            let a = mv4_mxfp4_lut4(r);
            let b = mv4_mxfp4_lut4(r >> 16);
            q[i] = mv4_prmt(a, b, 0x6420);
            q[4 + i] = mv4_prmt(a, b, 0x7531);
        });
        (dw, q)
    } else {
        let sp = sbase + (delta + lane * 34) as u32;
        let dw = mv4_lds_f16_as_f32(sp);
        let mut q = [0u32; 8];
        moe_u8!(j < 8 => {
            q[j] = mv4_lds_u32_b2(sp + 2 + (j as u32) * 4);
        });
        (dw, q)
    }
}

#[inline(always)]
unsafe fn mv4_dot_act_blk(q: [u32; 8], xa: *const u8) -> (f32, i32) {
    let dx = mv4_ldg_f32(xa);
    let x01 = mv4_ldg_v2(xa.add(8));
    let x23 = mv4_ldg_v2(xa.add(16));
    let x45 = mv4_ldg_v2(xa.add(24));
    let x67 = mv4_ldg_v2(xa.add(32));
    let mut s = super::dp4a_s32(q[0], x01[0], 0);
    s = super::dp4a_s32(q[1], x01[1], s);
    s = super::dp4a_s32(q[2], x23[0], s);
    s = super::dp4a_s32(q[3], x23[1], s);
    s = super::dp4a_s32(q[4], x45[0], s);
    s = super::dp4a_s32(q[5], x45[1], s);
    s = super::dp4a_s32(q[6], x67[0], s);
    s = super::dp4a_s32(q[7], x67[1], s);
    (dx, s)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_grouped_up_v4_one(
    sbase: u32,
    le: usize,
    inter_out: *mut f32,
    z_lat_act: *const u8,
    up_ptrs: *const u64,
    gate_ptrs: *const u64,
    exp_counts: *const u32,
    exp_pairs: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    up_ty: u32,
    gate_ty: u32,
    act_kind: u32,
    sqrelu_clamp: f32,
) {
    let cnt = *exp_counts.add(le) as usize;
    if cnt == 0 {
        return;
    }
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let o = _block_idx_x() as usize * 8 + warp;
    if o >= n_ff as usize {
        return;
    }
    let nblk = (n_in >> 5) as usize;
    if nblk == 0 {
        return;
    }
    let act_stride = nblk * 40;
    let has_gate = (gate_ptrs as usize) != 0;
    let u_bblk = if up_ty == 39 { 17usize } else { 34usize };
    let u_w = *up_ptrs.add(le) as *const u8;
    let u_end = n_ff as usize * nblk * u_bblk;
    let u_row_off = o * nblk * u_bblk;
    let u_delta = u_row_off & 15;
    let u_base = u_row_off - u_delta;
    let pairs_base = exp_pairs.add(le * 64);

    if !has_gate {
        let mut p0 = 0usize;
        while p0 < cnt {
            let rm = (cnt - p0).min(8);
            let mut prs = [0u32; 8];
            let mut xrs = [core::ptr::null::<u8>(); 8];
            moe_u8!(r < 8 => {
                if r < rm {
                    let pr = *pairs_base.add(p0 + r);
                    prs[r] = pr;
                    xrs[r] = z_lat_act.add((pr / top_k) as usize * act_stride);
                }
            });

            let v0 = lane;
            let v1 = lane + 32;
            let v2 = lane + 64;
            let nb0 = nblk.min(MOE_V4_CHUNK);
            let nvec0 = (u_delta + nb0 * u_bblk).div_ceil(16);
            let mut a = if v0 < nvec0 { mv4_ldg_v4_bounded(u_w, u_base + v0 * 16, u_end) } else { [0; 4] };
            let mut b = if v1 < nvec0 { mv4_ldg_v4_bounded(u_w, u_base + v1 * 16, u_end) } else { [0; 4] };
            let mut c = if v2 < nvec0 { mv4_ldg_v4_bounded(u_w, u_base + v2 * 16, u_end) } else { [0; 4] };

            let mut acc = [0.0f32; 8];
            let mut c0 = 0usize;
            while c0 < nblk {
                let nb = (nblk - c0).min(MOE_V4_CHUNK);
                let nvec = (u_delta + nb * u_bblk).div_ceil(16);
                mv4_syncwarp();
                if v0 < nvec {
                    mv4_sts_v4(sbase + (v0 * 16) as u32, a);
                }
                if v1 < nvec {
                    mv4_sts_v4(sbase + (v1 * 16) as u32, b);
                }
                if v2 < nvec {
                    mv4_sts_v4(sbase + (v2 * 16) as u32, c);
                }
                mv4_syncwarp();

                let next_c0 = c0 + nb;
                if next_c0 < nblk {
                    let next_nb = (nblk - next_c0).min(MOE_V4_CHUNK);
                    let next_nvec = (u_delta + next_nb * u_bblk).div_ceil(16);
                    let next_off = u_base + next_c0 * u_bblk;
                    a = if v0 < next_nvec { mv4_ldg_v4_bounded(u_w, next_off + v0 * 16, u_end) } else { [0; 4] };
                    b = if v1 < next_nvec { mv4_ldg_v4_bounded(u_w, next_off + v1 * 16, u_end) } else { [0; 4] };
                    c = if v2 < next_nvec { mv4_ldg_v4_bounded(u_w, next_off + v2 * 16, u_end) } else { [0; 4] };
                }

                if lane < nb {
                    let (dw, q) = mv4_decode_smem_blk(sbase, u_delta, lane, up_ty);
                    let b_off = (c0 + lane) * 40;
                    moe_u8!(r < 8 => {
                        if r < rm {
                            let (dx, s) = mv4_dot_act_blk(q, xrs[r].add(b_off));
                            acc[r] += dw * dx * (s as f32);
                        }
                    });
                }
                c0 = next_c0;
            }

            moe_u8!(r < 8 => {
                if r < rm {
                    let u = super::warp_sum_f32(acc[r]);
                    if lane == 0 {
                        let fv = if act_kind == 2 {
                            let rv = if u > 0.0 { u } else { 0.0 };
                            let sq = rv * rv;
                            if sqrelu_clamp > 0.0 { math::softcap_one(sq, sqrelu_clamp) } else { sq }
                        } else {
                            u / (1.0 + math::expf(-u))
                        };
                        *inter_out.add(prs[r] as usize * n_ff as usize + o) = fv;
                    }
                }
            });
            p0 += 8;
        }
    } else {
        let g_bblk = if gate_ty == 39 { 17usize } else { 34usize };
        let g_w = *gate_ptrs.add(le) as *const u8;
        let g_end = n_ff as usize * nblk * g_bblk;
        let g_row_off = o * nblk * g_bblk;
        let g_delta = g_row_off & 15;
        let g_base = g_row_off - g_delta;

        let mut p0 = 0usize;
        while p0 < cnt {
            let rm = (cnt - p0).min(4);
            let mut prs = [0u32; 4];
            let mut xrs = [core::ptr::null::<u8>(); 4];
            moe_u8!(r < 4 => {
                if r < rm {
                    let pr = *pairs_base.add(p0 + r);
                    prs[r] = pr;
                    xrs[r] = z_lat_act.add((pr / top_k) as usize * act_stride);
                }
            });
            let mut au = [0.0f32; 4];
            let mut ag = [0.0f32; 4];
            let v0 = lane;
            let v1 = lane + 32;
            let v2 = lane + 64;
            let mut c0 = 0usize;
            while c0 < nblk {
                let nb = (nblk - c0).min(MOE_V4_CHUNK);
                // Up chunk
                let u_nvec = (u_delta + nb * u_bblk).div_ceil(16);
                let u_off = u_base + c0 * u_bblk;
                let ua = if v0 < u_nvec { mv4_ldg_v4_bounded(u_w, u_off + v0 * 16, u_end) } else { [0; 4] };
                let ub = if v1 < u_nvec { mv4_ldg_v4_bounded(u_w, u_off + v1 * 16, u_end) } else { [0; 4] };
                let uc = if v2 < u_nvec { mv4_ldg_v4_bounded(u_w, u_off + v2 * 16, u_end) } else { [0; 4] };
                // Gate chunk prefetched in parallel
                let g_nvec = (g_delta + nb * g_bblk).div_ceil(16);
                let g_off = g_base + c0 * g_bblk;
                let ga = if v0 < g_nvec { mv4_ldg_v4_bounded(g_w, g_off + v0 * 16, g_end) } else { [0; 4] };
                let gb = if v1 < g_nvec { mv4_ldg_v4_bounded(g_w, g_off + v1 * 16, g_end) } else { [0; 4] };
                let gc = if v2 < g_nvec { mv4_ldg_v4_bounded(g_w, g_off + v2 * 16, g_end) } else { [0; 4] };

                mv4_syncwarp();
                if v0 < u_nvec {
                    mv4_sts_v4(sbase + (v0 * 16) as u32, ua);
                }
                if v1 < u_nvec {
                    mv4_sts_v4(sbase + (v1 * 16) as u32, ub);
                }
                if v2 < u_nvec {
                    mv4_sts_v4(sbase + (v2 * 16) as u32, uc);
                }
                mv4_syncwarp();
                let (du, qu) = if lane < nb { mv4_decode_smem_blk(sbase, u_delta, lane, up_ty) } else { (0.0, [0; 8]) };

                mv4_syncwarp();
                if v0 < g_nvec {
                    mv4_sts_v4(sbase + (v0 * 16) as u32, ga);
                }
                if v1 < g_nvec {
                    mv4_sts_v4(sbase + (v1 * 16) as u32, gb);
                }
                if v2 < g_nvec {
                    mv4_sts_v4(sbase + (v2 * 16) as u32, gc);
                }
                mv4_syncwarp();
                if lane < nb {
                    let (dg, qg) = mv4_decode_smem_blk(sbase, g_delta, lane, gate_ty);
                    let b_off = (c0 + lane) * 40;
                    moe_u8!(r < 4 => {
                        if r < rm {
                            let xa = xrs[r].add(b_off);
                            let dx = mv4_ldg_f32(xa);
                            let x01 = mv4_ldg_v2(xa.add(8));
                            let x23 = mv4_ldg_v2(xa.add(16));
                            let x45 = mv4_ldg_v2(xa.add(24));
                            let x67 = mv4_ldg_v2(xa.add(32));
                            let mut su = super::dp4a_s32(qu[0], x01[0], 0);
                            su = super::dp4a_s32(qu[1], x01[1], su);
                            su = super::dp4a_s32(qu[2], x23[0], su);
                            su = super::dp4a_s32(qu[3], x23[1], su);
                            su = super::dp4a_s32(qu[4], x45[0], su);
                            su = super::dp4a_s32(qu[5], x45[1], su);
                            su = super::dp4a_s32(qu[6], x67[0], su);
                            su = super::dp4a_s32(qu[7], x67[1], su);
                            let mut sg = super::dp4a_s32(qg[0], x01[0], 0);
                            sg = super::dp4a_s32(qg[1], x01[1], sg);
                            sg = super::dp4a_s32(qg[2], x23[0], sg);
                            sg = super::dp4a_s32(qg[3], x23[1], sg);
                            sg = super::dp4a_s32(qg[4], x45[0], sg);
                            sg = super::dp4a_s32(qg[5], x45[1], sg);
                            sg = super::dp4a_s32(qg[6], x67[0], sg);
                            sg = super::dp4a_s32(qg[7], x67[1], sg);
                            au[r] += du * dx * (su as f32);
                            ag[r] += dg * dx * (sg as f32);
                        }
                    });
                }
                c0 += nb;
            }
            moe_u8!(r < 4 => {
                if r < rm {
                    let u = super::warp_sum_f32(au[r]);
                    let g = super::warp_sum_f32(ag[r]);
                    if lane == 0 {
                        let act_g = if act_kind == 2 {
                            let rv = if g > 0.0 { g } else { 0.0 };
                            let sq = rv * rv;
                            if sqrelu_clamp > 0.0 { math::softcap_one(sq, sqrelu_clamp) } else { sq }
                        } else {
                            g / (1.0 + math::expf(-g))
                        };
                        *inter_out.add(prs[r] as usize * n_ff as usize + o) = act_g * u;
                    }
                }
            });
            p0 += 4;
        }
    }
}

/// 8-warp `ld.global.nc.v4`-coalesced Grouped MoE Stage 1 (`MXFP4` & `Q8_0`):
/// `block = (256, 1, 1)`, `grid = (ceil(n_ff / 8), gy, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn moe_grouped_up_v4_f32(
    inter_out: *mut f32,
    z_lat_act: *const u8,
    up_ptrs: *const u64,
    gate_ptrs: *const u64,
    exp_counts: *const u32,
    exp_pairs: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    up_ty: u32,
    gate_ty: u32,
    act_kind: u32,
    sqrelu_clamp: f32,
    active: *const u32,
    n_active: *const u32,
) {
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 moe_up_v4_smem[8832];",
        "mov.u32 {0}, moe_up_v4_smem;",
        out(reg32) smem,
    );
    let warp = (_thread_idx_x() as usize) >> 5;
    let sbase = smem + (warp * MOE_V4_SLICE) as u32;
    let y = _block_idx_y() as usize;
    if active.is_null() {
        moe_grouped_up_v4_one(
            sbase,
            y,
            inter_out,
            z_lat_act,
            up_ptrs,
            gate_ptrs,
            exp_counts,
            exp_pairs,
            top_k,
            n_in,
            n_ff,
            up_ty,
            gate_ty,
            act_kind,
            sqrelu_clamp,
        );
        return;
    }
    let na = *n_active as usize;
    let gy = _grid_dim_y() as usize;
    let mut i = y;
    while i < na {
        moe_grouped_up_v4_one(
            sbase,
            *active.add(i) as usize,
            inter_out,
            z_lat_act,
            up_ptrs,
            gate_ptrs,
            exp_counts,
            exp_pairs,
            top_k,
            n_in,
            n_ff,
            up_ty,
            gate_ty,
            act_kind,
            sqrelu_clamp,
        );
        i += gy;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_grouped_down_v4_one(
    sbase: u32,
    le: usize,
    lat_out: *mut f32,
    inter_act: *const u8,
    down_ptrs: *const u64,
    exp_counts: *const u32,
    exp_pairs: *const u32,
    top_weights: *const f32,
    top_k: u32,
    n_ff: u32,
    n_out: u32,
    down_ty: u32,
) {
    let cnt = *exp_counts.add(le) as usize;
    if cnt == 0 {
        return;
    }
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let o = _block_idx_x() as usize * 8 + warp;
    if o >= n_out as usize {
        return;
    }
    let nblk = (n_ff >> 5) as usize;
    if nblk == 0 {
        return;
    }
    let act_stride = nblk * 40;
    let bblk = if down_ty == 39 { 17usize } else { 34usize };
    let d_w = *down_ptrs.add(le) as *const u8;
    let d_end = n_out as usize * nblk * bblk;
    let row_off = o * nblk * bblk;
    let delta = row_off & 15;
    let base_off = row_off - delta;
    let pairs_base = exp_pairs.add(le * 64);

    let mut p0 = 0usize;
    while p0 < cnt {
        let rm = (cnt - p0).min(8);
        let mut prs = [0u32; 8];
        let mut xrs = [core::ptr::null::<u8>(); 8];
        moe_u8!(r < 8 => {
            if r < rm {
                let pr = *pairs_base.add(p0 + r);
                prs[r] = pr;
                xrs[r] = inter_act.add(pr as usize * act_stride);
            }
        });

        let v0 = lane;
        let v1 = lane + 32;
        let v2 = lane + 64;
        let nb0 = nblk.min(MOE_V4_CHUNK);
        let nvec0 = (delta + nb0 * bblk).div_ceil(16);
        let mut a = if v0 < nvec0 { mv4_ldg_v4_bounded(d_w, base_off + v0 * 16, d_end) } else { [0; 4] };
        let mut b = if v1 < nvec0 { mv4_ldg_v4_bounded(d_w, base_off + v1 * 16, d_end) } else { [0; 4] };
        let mut c = if v2 < nvec0 { mv4_ldg_v4_bounded(d_w, base_off + v2 * 16, d_end) } else { [0; 4] };

        let mut acc = [0.0f32; 8];
        let mut c0 = 0usize;
        while c0 < nblk {
            let nb = (nblk - c0).min(MOE_V4_CHUNK);
            let nvec = (delta + nb * bblk).div_ceil(16);
            mv4_syncwarp();
            if v0 < nvec {
                mv4_sts_v4(sbase + (v0 * 16) as u32, a);
            }
            if v1 < nvec {
                mv4_sts_v4(sbase + (v1 * 16) as u32, b);
            }
            if v2 < nvec {
                mv4_sts_v4(sbase + (v2 * 16) as u32, c);
            }
            mv4_syncwarp();

            let next_c0 = c0 + nb;
            if next_c0 < nblk {
                let next_nb = (nblk - next_c0).min(MOE_V4_CHUNK);
                let next_nvec = (delta + next_nb * bblk).div_ceil(16);
                let next_off = base_off + next_c0 * bblk;
                a = if v0 < next_nvec { mv4_ldg_v4_bounded(d_w, next_off + v0 * 16, d_end) } else { [0; 4] };
                b = if v1 < next_nvec { mv4_ldg_v4_bounded(d_w, next_off + v1 * 16, d_end) } else { [0; 4] };
                c = if v2 < next_nvec { mv4_ldg_v4_bounded(d_w, next_off + v2 * 16, d_end) } else { [0; 4] };
            }

            if lane < nb {
                let (dw, q) = mv4_decode_smem_blk(sbase, delta, lane, down_ty);
                let b_off = (c0 + lane) * 40;
                moe_u8!(r < 8 => {
                    if r < rm {
                        let (dx, s) = mv4_dot_act_blk(q, xrs[r].add(b_off));
                        acc[r] += dw * dx * (s as f32);
                    }
                });
            }
            c0 = next_c0;
        }

        moe_u8!(r < 8 => {
            if r < rm {
                let dot = super::warp_sum_f32(acc[r]);
                if lane == 0 {
                    let pr = prs[r];
                    let ti = (pr / top_k) as usize;
                    let contrib = dot * *top_weights.add(pr as usize);
                    let dst = lat_out.add(ti * n_out as usize + o);
                    let _old: f32;
                    core::arch::asm!(
                        "atom.global.add.f32 {old}, [{ptr}], {val};",
                        old = out(reg32) _old,
                        ptr = in(reg64) dst,
                        val = in(reg32) contrib,
                        options(nostack),
                    );
                }
            }
        });
        p0 += 8;
    }
}

/// 8-warp `ld.global.nc.v4`-coalesced Grouped MoE Stage 2 (`MXFP4` & `Q8_0`):
/// `block = (256, 1, 1)`, `grid = (ceil(n_out / 8), gy, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn moe_grouped_down_v4_f32(
    lat_out: *mut f32,
    inter_act: *const u8,
    down_ptrs: *const u64,
    exp_counts: *const u32,
    exp_pairs: *const u32,
    top_weights: *const f32,
    top_k: u32,
    n_ff: u32,
    n_out: u32,
    down_ty: u32,
    active: *const u32,
    n_active: *const u32,
) {
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 moe_down_v4_smem[8832];",
        "mov.u32 {0}, moe_down_v4_smem;",
        out(reg32) smem,
    );
    let warp = (_thread_idx_x() as usize) >> 5;
    let sbase = smem + (warp * MOE_V4_SLICE) as u32;
    let y = _block_idx_y() as usize;
    if active.is_null() {
        moe_grouped_down_v4_one(
            sbase,
            y,
            lat_out,
            inter_act,
            down_ptrs,
            exp_counts,
            exp_pairs,
            top_weights,
            top_k,
            n_ff,
            n_out,
            down_ty,
        );
        return;
    }
    let na = *n_active as usize;
    let gy = _grid_dim_y() as usize;
    let mut i = y;
    while i < na {
        moe_grouped_down_v4_one(
            sbase,
            *active.add(i) as usize,
            lat_out,
            inter_act,
            down_ptrs,
            exp_counts,
            exp_pairs,
            top_weights,
            top_k,
            n_ff,
            n_out,
            down_ty,
        );
        i += gy;
    }
}
