//! Tensor-core SSD chunk kernels for Nemotron-H Mamba-2 prefill (`nemh_ssd_*`, sm_80+), the
//! `mamba_chunk_scan_combined` formulation (vLLM `mamba_ssm`) on TF32 `mma.sync` with f32 accumulation.
//!
//! Per (chunk of `L = 64` tokens, head) with `a_t = A * cumsum(dt)`:
//! * state (phase 1, zero initial state): `S[p,n] = sum_j exp(a_L - a_j) dt_j x_j[p] B_j[n]`
//! * output (phase 3): `y[i,p] = sum_{j<=i} (C_i . B_j) exp(a_i - a_j) dt_j x_j[p]  +  exp(a_i) sum_n C_i[n] S_in[p,n]  +  D x_i[p]`
//!
//! Both are small GEMMs over the chunk (`head_dim = 64`, `n_state = 128` only; the scalar kernels of
//! `nemh_k` remain the fallback). The carry across chunks (phase 2) is `nemh_ssm_chunk_combine_f32`.
//! Operands are staged in shared memory with TF32 rounding; fragment strides are chosen conflict-free.

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

const L: usize = 64;
const HD: usize = 64;
const NS: usize = 128;
/// Shared strides (floats).
const XS: usize = 72;
const BS: usize = 136;
const CS: usize = 132;
const MS: usize = 68;

core::arch::global_asm!(".extern .shared .align 16 .b8 nemh_ssd_dyn[];");

macro_rules! for4 {
    ($i:ident => $body:block) => {{
        {
            let $i: usize = 0;
            $body
        }
        {
            let $i: usize = 1;
            $body
        }
        {
            let $i: usize = 2;
            $body
        }
        {
            let $i: usize = 3;
            $body
        }
    }};
}

macro_rules! for8 {
    ($i:ident => $body:block) => {{
        {
            let $i: usize = 0;
            $body
        }
        {
            let $i: usize = 1;
            $body
        }
        {
            let $i: usize = 2;
            $body
        }
        {
            let $i: usize = 3;
            $body
        }
        {
            let $i: usize = 4;
            $body
        }
        {
            let $i: usize = 5;
            $body
        }
        {
            let $i: usize = 6;
            $body
        }
        {
            let $i: usize = 7;
            $body
        }
    }};
}

#[inline(always)]
unsafe fn lds(a: u32) -> u32 {
    let r: u32;
    core::arch::asm!("ld.shared.u32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) a, options(nostack));
    r
}

#[inline(always)]
unsafe fn sts(a: u32, v: u32) {
    core::arch::asm!("st.shared.u32 [{a}], {v};", a = in(reg32) a, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn sts2(a: u32, x: u32, y: u32) {
    core::arch::asm!("st.shared.v2.u32 [{a}], {{{x}, {y}}};", a = in(reg32) a, x = in(reg32) x, y = in(reg32) y, options(nostack));
}

#[inline(always)]
fn tf32(v: f32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!("cvt.rna.tf32.f32 {r}, {a};", r = out(reg32) r, a = in(reg32) v.to_bits(), options(pure, nomem, nostack));
    }
    r
}

#[inline(always)]
fn mma_tf32(a: [u32; 4], b: [u32; 2], c: [f32; 4]) -> [f32; 4] {
    let (d0, d1, d2, d3): (u32, u32, u32, u32);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{c0},{c1},{c2},{c3}}};",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1],
            c0 = in(reg32) c[0].to_bits(), c1 = in(reg32) c[1].to_bits(), c2 = in(reg32) c[2].to_bits(), c3 = in(reg32) c[3].to_bits(),
            options(pure, nomem, nostack),
        );
    }
    [f32::from_bits(d0), f32::from_bits(d1), f32::from_bits(d2), f32::from_bits(d3)]
}

#[inline(always)]
unsafe fn shfl_up(v: f32, d: u32) -> f32 {
    let o: u32;
    core::arch::asm!("shfl.sync.up.b32 {o}, {a}, {d}, 0x0, 0xffffffff;", o = out(reg32) o, a = in(reg32) v.to_bits(), d = in(reg32) d, options(nostack));
    f32::from_bits(o)
}

/// `dt` and the inclusive cumulative `a = A * cumsum(dt)` of the chunk into shared memory (`dts`, `cum`,
/// `L` floats each; tokens past `len` get `dt = 0` and the last real `cum`). `scratch` is one float.
/// Block-wide; ends with a barrier.
#[inline(always)]
unsafe fn dt_cum(
    dts: u32,
    cum: u32,
    scratch: u32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    row0: usize,
    len: usize,
    h: usize,
    p_stride: usize,
    dt_off: usize,
) {
    let tid = _thread_idx_x() as usize;
    if tid < 64 {
        let lane = tid & 31;
        let dt = if tid < len {
            math::softplus_one(*proj.add((row0 + tid) * p_stride + dt_off + h) + *dt_bias.add(h))
        } else {
            0.0
        };
        let mut v = dt;
        let mut off = 1u32;
        while off < 32 {
            let n = shfl_up(v, off);
            if lane >= off as usize {
                v += n;
            }
            off <<= 1;
        }
        sts(dts + (tid * 4) as u32, dt.to_bits());
        if tid == 31 {
            sts(scratch, v.to_bits());
        }
        // warp 1 adds warp 0's total after the barrier below; keep the in-warp scan in `cum` for now
        sts(cum + (tid * 4) as u32, v.to_bits());
    }
    _syncthreads();
    if tid >= 32 && tid < 64 {
        let t0 = f32::from_bits(lds(scratch));
        let v = f32::from_bits(lds(cum + (tid * 4) as u32)) + t0;
        sts(cum + (tid * 4) as u32, v.to_bits());
    }
    _syncthreads();
    if tid < 64 {
        let v = f32::from_bits(lds(cum + (tid * 4) as u32)) * *a.add(h);
        sts(cum + (tid * 4) as u32, v.to_bits());
    }
    _syncthreads();
}

/// Phase 1 of the chunked SSD scan on tensor cores: final state of every chunk from a zero initial
/// state plus the chunk decay, same buffers as `nemh_ssm_chunk_state_f32` (`head_dim = 64`, `n_state = 128`).
/// Launch: `grid = (heads, n_chunks, 1), block = (256, 1, 1)`, dynamic shared memory `SSD_STATE_SMEM`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssd_state_tc(
    sbuf: *mut f32,
    dbuf: *mut f32,
    xbc: *const f32,
    proj: *const f32,
    dt_bias: *const f32,
    a: *const f32,
    chunk_row0: *const u32,
    chunk_len: *const u32,
    heads: u32,
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_ssd_dyn;", out(reg32) smem);
    let xs = smem; // [L][XS]
    let bs = xs + (L * XS * 4) as u32; // [L][BS]
    let wv = bs + (L * BS * 4) as u32; // [L] weights
    let dts = wv + (L * 4) as u32;
    let cum = dts + (L * 4) as u32;
    let scr = cum + (L * 4) as u32;

    let h = _block_idx_x() as usize;
    let ch = _block_idx_y() as usize;
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let g = lane >> 2;
    let q = lane & 3;
    let gi = h / (heads as usize / groups as usize);
    let row0 = *chunk_row0.add(ch) as usize;
    let len = *chunk_len.add(ch) as usize;
    let cd = conv_dim as usize;

    dt_cum(dts, cum, scr, proj, dt_bias, a, row0, len, h, p_stride as usize, dt_off as usize);
    let cum_last = f32::from_bits(lds(cum + ((len - 1) * 4) as u32));
    if tid < L {
        let w = if tid < len {
            math::expf(cum_last - f32::from_bits(lds(cum + (tid * 4) as u32)))
                * f32::from_bits(lds(dts + (tid * 4) as u32))
        } else {
            0.0
        };
        sts(wv + (tid * 4) as u32, w.to_bits());
    }
    if tid == 0 {
        *dbuf.add(ch * heads as usize + h) = math::expf(cum_last);
    }
    _syncthreads();
    // Stage x * w (TF32) and B.
    let mut i = tid;
    while i < L * HD / 4 {
        let r = i / (HD / 4);
        let c4 = i % (HD / 4);
        let (mut v0, mut v1, mut v2, mut v3) = (0u32, 0u32, 0u32, 0u32);
        if r < len {
            let src = xbc.add((row0 + r) * cd + h * HD + c4 * 4);
            let w = f32::from_bits(lds(wv + (r * 4) as u32));
            v0 = tf32(*src * w);
            v1 = tf32(*src.add(1) * w);
            v2 = tf32(*src.add(2) * w);
            v3 = tf32(*src.add(3) * w);
        }
        let d = xs + ((r * XS + c4 * 4) * 4) as u32;
        sts2(d, v0, v1);
        sts2(d + 8, v2, v3);
        i += 256;
    }
    let mut i = tid;
    while i < L * NS / 4 {
        let r = i / (NS / 4);
        let c4 = i % (NS / 4);
        let (mut v0, mut v1, mut v2, mut v3) = (0u32, 0u32, 0u32, 0u32);
        if r < len {
            let src = xbc.add((row0 + r) * cd + d_inner as usize + gi * NS + c4 * 4);
            v0 = tf32(*src);
            v1 = tf32(*src.add(1));
            v2 = tf32(*src.add(2));
            v3 = tf32(*src.add(3));
        }
        let d = bs + ((r * BS + c4 * 4) * 4) as u32;
        sts2(d, v0, v1);
        sts2(d + 8, v2, v3);
        i += 256;
    }
    _syncthreads();
    // S[p][n] = sum_j xw[j][p] * B[j][n]; warp (mt, nh): p rows 16*mt.., n cols 64*nh..
    let mt = warp & 3;
    let nh = warp >> 2;
    let mut acc = [[0.0f32; 4]; 8];
    let mut ks = 0usize;
    while ks < L / 8 {
        let ab = xs + (((8 * ks + q) * XS + 16 * mt + g) * 4) as u32;
        let a_f =
            [lds(ab), lds(ab + (8 * 4) as u32), lds(ab + (4 * XS * 4) as u32), lds(ab + ((4 * XS + 8) * 4) as u32)];
        for8!(nt => {
            let bb = bs + (((8 * ks + q) * BS + 64 * nh + 8 * nt + g) * 4) as u32;
            let b_f = [lds(bb), lds(bb + (4 * BS * 4) as u32)];
            acc[nt] = mma_tf32(a_f, b_f, acc[nt]);
        });
        ks += 1;
    }
    let base = sbuf.add((ch * heads as usize + h) * HD * NS);
    for8!(nt => {
        let n = 64 * nh + 8 * nt + 2 * q;
        let p0 = 16 * mt + g;
        *(base.add(p0 * NS + n) as *mut [f32; 2]) = [acc[nt][0], acc[nt][1]];
        *(base.add((p0 + 8) * NS + n) as *mut [f32; 2]) = [acc[nt][2], acc[nt][3]];
    });
}

/// Phase 3 of the chunked SSD scan on tensor cores: outputs of every chunk from the carried-in state
/// (`sbuf` after `nemh_ssm_chunk_combine_f32`), same buffers as `nemh_ssm_chunk_scan_f32`.
/// Launch: `grid = (heads, n_chunks, 1), block = (256, 1, 1)`, dynamic shared memory `SSD_SCAN_SMEM`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_ssd_scan_tc(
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
    groups: u32,
    conv_dim: u32,
    p_stride: u32,
    dt_off: u32,
    d_inner: u32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_ssd_dyn;", out(reg32) smem);
    let cs = smem; // [L][CS]  C tile
    let bs = cs + (L * CS * 4) as u32; // [L][CS] B tile, then M [L][MS], then S_in [HD][CS]
    let xs = bs + (L * CS * 4) as u32; // [L][XS]
    let dts = xs + (L * XS * 4) as u32;
    let cum = dts + (L * 4) as u32;
    let scr = cum + (L * 4) as u32;

    let h = _block_idx_x() as usize;
    let ch = _block_idx_y() as usize;
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let g = lane >> 2;
    let q = lane & 3;
    let gi = h / (heads as usize / groups as usize);
    let row0 = *chunk_row0.add(ch) as usize;
    let len = *chunk_len.add(ch) as usize;
    let cd = conv_dim as usize;
    let mt = warp & 3;
    let nh = warp >> 2;

    dt_cum(dts, cum, scr, proj, dt_bias, a, row0, len, h, p_stride as usize, dt_off as usize);
    // Stage C, B (n_state wide) and x (head_dim wide), zero-filled past `len`.
    let mut i = tid;
    while i < L * NS / 4 {
        let r = i / (NS / 4);
        let c4 = i % (NS / 4);
        let z = [0u32; 8];
        let (mut c0, mut c1, mut c2, mut c3) = (z[0], z[1], z[2], z[3]);
        let (mut b0, mut b1, mut b2, mut b3) = (z[4], z[5], z[6], z[7]);
        if r < len {
            let rowp = xbc.add((row0 + r) * cd + d_inner as usize + gi * NS + c4 * 4);
            let cp = rowp.add(groups as usize * NS);
            b0 = tf32(*rowp);
            b1 = tf32(*rowp.add(1));
            b2 = tf32(*rowp.add(2));
            b3 = tf32(*rowp.add(3));
            c0 = tf32(*cp);
            c1 = tf32(*cp.add(1));
            c2 = tf32(*cp.add(2));
            c3 = tf32(*cp.add(3));
        }
        let o = ((r * CS + c4 * 4) * 4) as u32;
        sts2(cs + o, c0, c1);
        sts2(cs + o + 8, c2, c3);
        sts2(bs + o, b0, b1);
        sts2(bs + o + 8, b2, b3);
        i += 256;
    }
    let mut i = tid;
    while i < L * HD / 4 {
        let r = i / (HD / 4);
        let c4 = i % (HD / 4);
        let (mut v0, mut v1, mut v2, mut v3) = (0u32, 0u32, 0u32, 0u32);
        if r < len {
            let src = xbc.add((row0 + r) * cd + h * HD + c4 * 4);
            v0 = tf32(*src);
            v1 = tf32(*src.add(1));
            v2 = tf32(*src.add(2));
            v3 = tf32(*src.add(3));
        }
        let o = xs + ((r * XS + c4 * 4) * 4) as u32;
        sts2(o, v0, v1);
        sts2(o + 8, v2, v3);
        i += 256;
    }
    _syncthreads();
    // 1. CB[i][j] = sum_n C[i][n] B[j][n]; warp (mt, nh): rows 16*mt.., cols 32*nh..
    let mut cb = [[0.0f32; 4]; 4];
    let mut ks = 0usize;
    while ks < NS / 8 {
        let ab = cs + (((16 * mt + g) * CS + 8 * ks + q) * 4) as u32;
        let a_f = [lds(ab), lds(ab + (8 * CS * 4) as u32), lds(ab + 16), lds(ab + (8 * CS * 4) as u32 + 16)];
        for4!(nt => {
            let bb = bs + (((32 * nh + 8 * nt + g) * CS + 8 * ks + q) * 4) as u32;
            let b_f = [lds(bb), lds(bb + 16)];
            cb[nt] = mma_tf32(a_f, b_f, cb[nt]);
        });
        ks += 1;
    }
    _syncthreads();
    // M[i][j] = CB * exp(cum_i - cum_j) * dt_j for j <= i, into the B region (stride MS).
    {
        let i0 = 16 * mt + g;
        let cum_i = [f32::from_bits(lds(cum + (i0 * 4) as u32)), f32::from_bits(lds(cum + ((i0 + 8) * 4) as u32))];
        for4!(nt => {
            let j0 = 32 * nh + 8 * nt + 2 * q;
            let mut m = [0u32; 4];
            let mut e = 0usize;
            while e < 4 {
                let ii = i0 + 8 * (e >> 1);
                let jj = j0 + (e & 1);
                let v = if jj <= ii {
                    cb[nt][e]
                        * math::expf(cum_i[e >> 1] - f32::from_bits(lds(cum + (jj * 4) as u32)))
                        * f32::from_bits(lds(dts + (jj * 4) as u32))
                } else {
                    0.0
                };
                m[e] = tf32(v);
                e += 1;
            }
            sts2(bs + ((i0 * MS + j0) * 4) as u32, m[0], m[1]);
            sts2(bs + (((i0 + 8) * MS + j0) * 4) as u32, m[2], m[3]);
        });
    }
    _syncthreads();
    // 2. Y_diag[i][p] = sum_j M[i][j] x[j][p]; warp rows 16*mt.., p cols 32*nh..
    let mut yd = [[0.0f32; 4]; 4];
    let mut ks = 0usize;
    while ks < L / 8 {
        let ab = bs + (((16 * mt + g) * MS + 8 * ks + q) * 4) as u32;
        let a_f = [lds(ab), lds(ab + (8 * MS * 4) as u32), lds(ab + 16), lds(ab + (8 * MS * 4) as u32 + 16)];
        for4!(nt => {
            let bb = xs + (((8 * ks + q) * XS + 32 * nh + 8 * nt + g) * 4) as u32;
            let b_f = [lds(bb), lds(bb + (4 * XS * 4) as u32)];
            yd[nt] = mma_tf32(a_f, b_f, yd[nt]);
        });
        ks += 1;
    }
    _syncthreads();
    // Stage the carried-in state S_in[p][n] over the M region.
    let mut i = tid;
    while i < HD * NS / 4 {
        let r = i / (NS / 4);
        let c4 = i % (NS / 4);
        let src = sbuf.add((ch * heads as usize + h) * HD * NS + r * NS + c4 * 4);
        let o = bs + ((r * CS + c4 * 4) * 4) as u32;
        sts2(o, tf32(*src), tf32(*src.add(1)));
        sts2(o + 8, tf32(*src.add(2)), tf32(*src.add(3)));
        i += 256;
    }
    _syncthreads();
    // 3. Y_off[i][p] = sum_n C[i][n] S_in[p][n]
    let mut yo = [[0.0f32; 4]; 4];
    let mut ks = 0usize;
    while ks < NS / 8 {
        let ab = cs + (((16 * mt + g) * CS + 8 * ks + q) * 4) as u32;
        let a_f = [lds(ab), lds(ab + (8 * CS * 4) as u32), lds(ab + 16), lds(ab + (8 * CS * 4) as u32 + 16)];
        for4!(nt => {
            let bb = bs + (((32 * nh + 8 * nt + g) * CS + 8 * ks + q) * 4) as u32;
            let b_f = [lds(bb), lds(bb + 16)];
            yo[nt] = mma_tf32(a_f, b_f, yo[nt]);
        });
        ks += 1;
    }
    // 4. y = Y_diag + exp(cum_i) * Y_off + D * x
    let d_h = *d.add(h);
    let i0 = 16 * mt + g;
    for4!(nt => {
        let p = 32 * nh + 8 * nt + 2 * q;
        let mut half = 0usize;
        while half < 2 {
            let ii = i0 + 8 * half;
            if ii < len {
                let sc = math::expf(f32::from_bits(lds(cum + (ii * 4) as u32)));
                let xp = xbc.add((row0 + ii) * cd + h * HD + p);
                let o0 = yd[nt][2 * half] + sc * yo[nt][2 * half] + d_h * *xp;
                let o1 = yd[nt][2 * half + 1] + sc * yo[nt][2 * half + 1] + d_h * *xp.add(1);
                *(y.add((row0 + ii) * d_inner as usize + h * HD + p) as *mut [f32; 2]) = [o0, o1];
            }
            half += 1;
        }
    });
}
