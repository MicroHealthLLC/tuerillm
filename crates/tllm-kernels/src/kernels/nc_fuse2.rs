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
