//! Ling (`bailingmoe3`: Ling-3.2-Air / Ling-3.3-flash) kernels (`ling_*`) and the reusable absorbed-MLA kernels
//! (`mla_*`) that GLM-5.x / DeepSeek-V4.1 / Mistral-Large-4 share.
//!
//! * `ling_kda_conv_f32` / `ling_kda_scan_f32`: Kimi-Delta-Attention (per-channel gated delta rule), ported from
//!   llama.cpp `bailingmoe3.cpp` + the `gated_delta_net` op (fla `kda` semantics: `S[j][i] *= exp(g[i])`,
//!   `d[j] = beta (v[j] - S[j] . k)`, `S[j][i] += k[i] d[j]`, `o[j] = S[j] . q / sqrt(d)`).
//! * `mla_*`: absorbed multi-head latent attention over a **paged latent KV pool** (one `[latent | k_pe]` row per
//!   token, shared by every head), the vLLM / llama.cpp layout: `q_abs = k_b . q_nope | rope(q_pe)`, scores against the
//!   latent row, latent context expanded by `v_b`.
//! * `ling_route_f32`: DeepSeek-V3 group-limited sigmoid router with bias-corrected selection.
//! * `ling_moe_up_f32` / `ling_moe_down_f32`: expert GEMVs through device pointer tables (host-pinned experts are read
//!   over PCIe through UVA), with llama.cpp's clamped SwiGLU.

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn smem_f32() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 tllm_smem[32768];",
        "cvta.shared.u64 {0}, tllm_smem;",
        out(reg64) p,
    );
    p as *mut f32
}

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
unsafe fn shfl_xor_u(v: u32, lane_mask: u32) -> u32 {
    shfl_xor(f32::from_bits(v), lane_mask).to_bits()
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
unsafe fn warp_max(mut v: f32) -> f32 {
    let mut o = 16;
    while o > 0 {
        let x = shfl_xor(v, o);
        if x > v {
            v = x;
        }
        o >>= 1;
    }
    v
}

#[inline(always)]
unsafe fn warp_min_u(mut v: u32) -> u32 {
    let mut o = 16;
    while o > 0 {
        let x = shfl_xor_u(v, o);
        if x < v {
            v = x;
        }
        o >>= 1;
    }
    v
}

#[inline(always)]
unsafe fn block_sum(v: f32, red: *mut f32) -> f32 {
    let t = _thread_idx_x() as u32;
    let nw = (_block_dim_x() as u32 + 31) >> 5;
    let w = warp_sum(v);
    _syncthreads();
    if t & 31 == 0 {
        *red.add((t >> 5) as usize) = w;
    }
    _syncthreads();
    let mut s = 0.0f32;
    let mut i = 0;
    while i < nw {
        s += *red.add(i as usize);
        i += 1;
    }
    s
}

#[inline(always)]
unsafe fn h2f(h: u16) -> f32 {
    let r: f32;
    core::arch::asm!("cvt.f32.f16 {r}, {h};", r = out(reg32) r, h = in(reg16) h);
    r
}

#[inline(always)]
unsafe fn f2h(v: f32) -> u16 {
    let r: u16;
    core::arch::asm!("cvt.rn.f16.f32 {r}, {v};", r = out(reg16) r, v = in(reg32) v);
    r
}

#[inline(always)]
fn inv_sqrt(x: f32) -> f32 {
    1.0 / math::sqrtf(x)
}

// ------------------------------------------------------------------------------------------------
// Kimi-Delta-Attention
// ------------------------------------------------------------------------------------------------

/// Short causal depthwise conv + SiLU over the q / k / v projections of every segment, carrying the per-sequence
/// history. `cw [3][di][dc]`, `st[seg]` -> `[3][dc - 1][di]` f32 history (oldest first). `out [rows, 3 di]`
/// (q | k | v). Launch: grid `(ceil(3 di / 128), nseg)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_kda_conv_f32(
    out: *mut f32,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    ld: u32,
    cw: *const f32,
    st: *const u64,
    seg_row0: *const u32,
    seg_len: *const u32,
    di: u32,
    dc: u32,
) {
    let c = _block_idx_x() as usize * 128 + _thread_idx_x() as usize;
    let di = di as usize;
    if c >= 3 * di {
        return;
    }
    let seg = _block_idx_y() as usize;
    let part = c / di;
    let ch = c - part * di;
    let src = match part {
        0 => q,
        1 => k,
        _ => v,
    };
    let hist = dc as usize - 1;
    let state = (*st.add(seg) as *mut f32).add(part * hist * di + ch);
    let w = cw.add((part * di + ch) * dc as usize);
    let mut h = [0.0f32; 7];
    let mut j = 0;
    while j < hist {
        h[j] = *state.add(j * di);
        j += 1;
    }
    let r0 = *seg_row0.add(seg) as usize;
    let n = *seg_len.add(seg) as usize;
    let mut t = 0;
    while t < n {
        let x = *src.add((r0 + t) * ld as usize + ch);
        let mut acc = *w.add(hist) * x;
        j = 0;
        while j < hist {
            acc += *w.add(j) * h[j];
            j += 1;
        }
        *out.add((r0 + t) * 3 * di + c) = math::silu_one(acc);
        j = 0;
        while j + 1 < hist {
            h[j] = h[j + 1];
            j += 1;
        }
        h[hist - 1] = x;
        t += 1;
    }
    j = 0;
    while j < hist {
        *state.add(j * di) = h[j];
        j += 1;
    }
}

/// KDA prep: per `(row, head)`, l2-normalise q (also folding in `1/sqrt(128)`) and k **in place** in the conv output
/// `qkv [rows, 3 di]`, and write the per-channel decay `exp(lb * sigmoid((f + dt) * a[h]))` to `dec [rows, di]`.
/// Launch: grid `(nh, rows)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_kda_prep_f32(
    qkv: *mut f32,
    dec: *mut f32,
    f: *const f32,
    a: *const f32,
    dt: *const f32,
    ldf: u32,
    di: u32,
    lower_bound: f32,
    eps: f32,
) {
    let red = smem_f32();
    let h = _block_idx_x() as usize;
    let row = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let di = di as usize;
    let base = qkv.add(row * 3 * di);
    let qv = *base.add(h * 128 + t);
    let kv = *base.add(di + h * 128 + t);
    let sq = block_sum(qv * qv, red);
    let sk = block_sum(kv * kv, red);
    *base.add(h * 128 + t) = qv * inv_sqrt(sq + eps) * inv_sqrt(128.0);
    *base.add(di + h * 128 + t) = kv * inv_sqrt(sk + eps);
    let x = (*f.add(row * ldf as usize + h * 128 + t) + *dt.add(h * 128 + t)) * *a.add(h);
    *dec.add(row * di + h * 128 + t) = math::expf(lower_bound * math::sigmoid_one(x));
}

/// KDA delta-rule scan for every segment (state `[nh][128 (v)][128 (k)]` f32 per segment). The value rows are
/// independent, so each warp owns 8 of them (lane `l` the key columns `4 l .. 4 l + 4`) and runs its whole time loop
/// with no block-level synchronisation; a block (4 warps) covers 32 value rows, `blockIdx.x = 4 * head + row_group`.
/// Writes the raw `o [rows, di]` (normalised / gated by [`ling_kda_post_f32`]). Launch: grid `(4 nh, nseg)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_kda_scan_f32(
    out: *mut f32,
    qkv: *const f32,
    dec: *const f32,
    bt: *const f32,
    st: *const u64,
    seg_row0: *const u32,
    seg_len: *const u32,
    nh: u32,
) {
    let h = (_block_idx_x() >> 2) as usize;
    let jg = (_block_idx_x() & 3) as usize;
    let seg = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let warp = t >> 5;
    let di = nh as usize * 128;
    let v0 = jg * 32 + warp * 8;
    let state = *st.add(seg) as *mut f32;
    let mut s = [[0.0f32; 4]; 8];
    un8(|r| {
        let p = state.add((h * 128 + v0 + r) * 128 + lane * 4);
        s[r] = *(p as *const [f32; 4]);
    });
    let r0 = *seg_row0.add(seg) as usize;
    let n = *seg_len.add(seg) as usize;
    let mut tk = 0usize;
    while tk < n {
        let row = r0 + tk;
        let base = qkv.add(row * 3 * di + h * 128);
        let q4 = *(base.add(lane * 4) as *const [f32; 4]);
        let k4 = *(base.add(di + lane * 4) as *const [f32; 4]);
        let d4 = *(dec.add(row * di + h * 128 + lane * 4) as *const [f32; 4]);
        let v = *(base.add(2 * di + v0) as *const [f32; 8]);
        let beta = math::sigmoid_one(*bt.add(row * nh as usize + h));
        let mut kvd = [0.0f32; 8];
        un8(|r| {
            s[r][0] *= d4[0];
            s[r][1] *= d4[1];
            s[r][2] *= d4[2];
            s[r][3] *= d4[3];
            kvd[r] = s[r][0] * k4[0] + s[r][1] * k4[1] + s[r][2] * k4[2] + s[r][3] * k4[3];
        });
        un8(|r| kvd[r] = warp_sum(kvd[r]));
        let mut o = [0.0f32; 8];
        un8(|r| {
            let delta = (v[r] - kvd[r]) * beta;
            s[r][0] += delta * k4[0];
            s[r][1] += delta * k4[1];
            s[r][2] += delta * k4[2];
            s[r][3] += delta * k4[3];
            o[r] = s[r][0] * q4[0] + s[r][1] * q4[1] + s[r][2] * q4[2] + s[r][3] * q4[3];
        });
        un8(|r| o[r] = warp_sum(o[r]));
        if lane < 8 {
            let mut mine = o[0];
            un8(|r| {
                if r == lane {
                    mine = o[r];
                }
            });
            *out.add(row * di + h * 128 + v0 + lane) = mine;
        }
        tk += 1;
    }
    un8(|r| {
        let p = state.add((h * 128 + v0 + r) * 128 + lane * 4);
        *(p as *mut [f32; 4]) = s[r];
    });
}

/// KDA output: per-head RMS norm of `o` (in place), scaled by `onorm` and gated by `sigmoid(g_a)`.
/// Launch: grid `(nh, rows)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_kda_post_f32(
    o: *mut f32,
    g: *const f32,
    onorm: *const f32,
    ldg: u32,
    di: u32,
    eps: f32,
) {
    let red = smem_f32();
    let h = _block_idx_x() as usize;
    let row = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let p = o.add(row * di as usize + h * 128 + t);
    let yv = *p;
    let ss = block_sum(yv * yv, red);
    let gg = *g.add(row * ldg as usize + h * 128 + t);
    *p = yv * inv_sqrt(ss / 128.0 + eps) * *onorm.add(t) * math::sigmoid_one(gg);
}

/// Fully unrolled `0..2` / `0..4` (constant indices keep accumulator fragments in registers).
#[inline(always)]
fn un2<F: FnMut(usize)>(mut f: F) {
    f(0);
    f(1);
}

#[inline(always)]
fn un4<F: FnMut(usize)>(mut f: F) {
    f(0);
    f(1);
    f(2);
    f(3);
}

/// Fully unrolled `0..8` (keeps the per-row state fragments in registers).
#[inline(always)]
fn un8<F: FnMut(usize)>(mut f: F) {
    f(0);
    f(1);
    f(2);
    f(3);
    f(4);
    f(5);
    f(6);
    f(7);
}

// ------------------------------------------------------------------------------------------------
// Absorbed MLA over a paged latent KV pool
// ------------------------------------------------------------------------------------------------

/// Address of the latent row of token `pos` of segment `seg` in a paged pool `[n_blocks, bs, row] (f16)`.
#[inline(always)]
unsafe fn mla_row(
    pool: *mut u16,
    tables: *const u32,
    tstride: u32,
    seg: usize,
    pos: usize,
    bs: u32,
    row: u32,
) -> *mut u16 {
    let blk = *tables.add(seg * tstride as usize + pos / bs as usize) as usize;
    pool.add((blk * bs as usize + pos % bs as usize) * row as usize)
}

/// Normalise the latent (`rms_norm(kv) * w`), rotate `k_pe` (NEOX half-split pairs, `rope [rows, rot]` =
/// `cos[rot/2] | sin[rot/2]`) and store the row into the paged pool. `kv [rows, ldkv]` = `[latent | k_pe]`.
/// Launch: grid `(rows)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mla_store_f32(
    pool: *mut u16,
    tables: *const u32,
    kv: *const f32,
    w: *const f32,
    rope: *const f32,
    row_seg: *const u32,
    row_pos: *const u32,
    lat: u32,
    rot: u32,
    ldkv: u32,
    tstride: u32,
    bs: u32,
    eps: f32,
) {
    let sm = smem_f32();
    let r = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let src = kv.add(r * ldkv as usize);
    let mut ss = 0.0f32;
    let mut i = t;
    while i < lat as usize {
        let x = *src.add(i);
        ss += x * x;
        i += 128;
    }
    let tot = block_sum(ss, sm);
    let inv = inv_sqrt(tot / lat as f32 + eps);
    let dst = mla_row(pool, tables, tstride, *row_seg.add(r) as usize, *row_pos.add(r) as usize, bs, lat + rot);
    i = t;
    while i < lat as usize {
        *dst.add(i) = f2h(*src.add(i) * inv * *w.add(i));
        i += 128;
    }
    let half = rot as usize / 2;
    let rp = rope.add(r * rot as usize);
    i = t;
    while i < half {
        let (x0, x1) = (*src.add(lat as usize + i), *src.add(lat as usize + i + half));
        let (c, s) = (*rp.add(i), *rp.add(half + i));
        *dst.add(lat as usize + i) = f2h(x0 * c - x1 * s);
        *dst.add(lat as usize + i + half) = f2h(x0 * s + x1 * c);
        i += 128;
    }
}

/// `qv[row, h] = [ k_b[h] . q_nope | rope(q_pe) ]` (`k_b [nh][lat][nope]` f32, `q [rows, nh, nope + rot]`). Launch:
/// grid `(rows, nh)`, block 256 (warp per latent output, lanes over `nope`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mla_qabs_f32(
    qv: *mut f32,
    q: *const f32,
    kb: *const f32,
    rope: *const f32,
    nh: u32,
    lat: u32,
    nope: u32,
    rot: u32,
) {
    let r = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let warp = t >> 5;
    let qh = (nope + rot) as usize;
    let qrow = q.add((r * nh as usize + h) * qh);
    let out = qv.add((r * nh as usize + h) * (lat + rot) as usize);
    let w = kb.add(h * lat as usize * nope as usize);
    let mut o = warp;
    while o < lat as usize {
        let wr = w.add(o * nope as usize);
        let mut acc = 0.0f32;
        let mut i = lane * 4;
        while i < nope as usize {
            let a = *(wr.add(i) as *const [f32; 4]);
            let b = *(qrow.add(i) as *const [f32; 4]);
            acc += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
            i += 128;
        }
        let acc = warp_sum(acc);
        if lane == 0 {
            *out.add(o) = acc;
        }
        o += 8;
    }
    let half = rot as usize / 2;
    let rp = rope.add(r * rot as usize);
    let pe = qrow.add(nope as usize);
    let mut i = t;
    while i < half {
        let (x0, x1) = (*pe.add(i), *pe.add(i + half));
        let (c, s) = (*rp.add(i), *rp.add(half + i));
        *out.add(lat as usize + i) = x0 * c - x1 * s;
        *out.add(lat as usize + i + half) = x0 * s + x1 * c;
        i += 256;
    }
}

/// Causal attention of the absorbed queries against the paged latent pool; one block (8 warps) per `(row, head)`,
/// warp `w` scans the keys `w, w + 8, ..` with an online softmax, the partials merge through shared memory.
/// `ctx [rows, nh, lat]` is the latent context. `lat = 512`, `rot = 64`. Launch: grid `(rows, nh)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mla_attn_f32(
    ctx: *mut f32,
    qv: *const f32,
    pool: *mut u16,
    tables: *const u32,
    row_seg: *const u32,
    row_pos: *const u32,
    nh: u32,
    tstride: u32,
    bs: u32,
    scale: f32,
) {
    let sm = smem_f32();
    let r = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let warp = t >> 5;
    const LAT: usize = 512;
    const ROW: usize = 576;
    let seg = *row_seg.add(r) as usize;
    let pos = *row_pos.add(r) as usize;
    let q = qv.add((r * nh as usize + h) * ROW);
    // q pairs: word `l + 32 i` covers dims `2 (l + 32 i) .. +2` (i < 9)
    let mut qr = [[0.0f32; 2]; 9];
    let mut i = 0;
    while i < 9 {
        let d = 2 * (lane + 32 * i);
        qr[i] = [*q.add(d), *q.add(d + 1)];
        i += 1;
    }
    let mut m = f32::NEG_INFINITY;
    let mut l = 0.0f32;
    let mut acc = [[0.0f32; 2]; 8];
    let mut j = warp;
    while j <= pos {
        let kr = mla_row(pool, tables, tstride, seg, j, bs, ROW as u32) as *const u32;
        let mut words = [0u32; 9];
        i = 0;
        while i < 9 {
            words[i] = *kr.add(lane + 32 * i);
            i += 1;
        }
        let mut sc = 0.0f32;
        i = 0;
        while i < 9 {
            let lo = h2f(words[i] as u16);
            let hi = h2f((words[i] >> 16) as u16);
            sc += qr[i][0] * lo + qr[i][1] * hi;
            i += 1;
        }
        let sc = warp_sum(sc) * scale;
        let mn = if sc > m { sc } else { m };
        let corr = math::expf(m - mn);
        let p = math::expf(sc - mn);
        l = l * corr + p;
        i = 0;
        while i < 8 {
            let lo = h2f(words[i] as u16);
            let hi = h2f((words[i] >> 16) as u16);
            acc[i][0] = acc[i][0] * corr + p * lo;
            acc[i][1] = acc[i][1] * corr + p * hi;
            i += 1;
        }
        m = mn;
        j += 8;
    }
    // merge: smem = [m (8) | l (8) | o (8 * 512)]
    let ml = sm;
    let o_s = sm.add(16);
    if lane == 0 {
        *ml.add(warp) = m;
        *ml.add(8 + warp) = l;
    }
    i = 0;
    while i < 8 {
        let d = 2 * (lane + 32 * i);
        *o_s.add(warp * LAT + d) = acc[i][0];
        *o_s.add(warp * LAT + d + 1) = acc[i][1];
        i += 1;
    }
    _syncthreads();
    let mut mx = f32::NEG_INFINITY;
    let mut w = 0;
    while w < 8 {
        let x = *ml.add(w);
        if x > mx {
            mx = x;
        }
        w += 1;
    }
    let mut den = 0.0f32;
    w = 0;
    while w < 8 {
        let mw = *ml.add(w);
        if mw > f32::NEG_INFINITY {
            den += *ml.add(8 + w) * math::expf(mw - mx);
        }
        w += 1;
    }
    let inv = 1.0 / den;
    let dst = ctx.add((r * nh as usize + h) * LAT);
    let mut d = t;
    while d < LAT {
        let mut sum = 0.0f32;
        w = 0;
        while w < 8 {
            let mw = *ml.add(w);
            if mw > f32::NEG_INFINITY {
                sum += *o_s.add(w * LAT + d) * math::expf(mw - mx);
            }
            w += 1;
        }
        *dst.add(d) = sum * inv;
        d += 256;
    }
}

/// NoPE (`rot = 0`, `lat = 512`, `row = 512`) variant of [`mla_attn_f32`] for models such as `GLM-5.3-Flash`.
/// Launch: grid `(rows, nh)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mla_attn_nope_f32(
    ctx: *mut f32,
    qv: *const f32,
    pool: *mut u16,
    tables: *const u32,
    row_seg: *const u32,
    row_pos: *const u32,
    nh: u32,
    tstride: u32,
    bs: u32,
    scale: f32,
) {
    let sm = smem_f32();
    let r = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let warp = t >> 5;
    const LAT: usize = 512;
    let seg = *row_seg.add(r) as usize;
    let pos = *row_pos.add(r) as usize;
    let q = qv.add((r * nh as usize + h) * LAT);
    let mut qr = [[0.0f32; 2]; 8];
    let mut i = 0;
    while i < 8 {
        let d = 2 * (lane + 32 * i);
        qr[i] = [*q.add(d), *q.add(d + 1)];
        i += 1;
    }
    let mut m = f32::NEG_INFINITY;
    let mut l = 0.0f32;
    let mut acc = [[0.0f32; 2]; 8];
    let mut j = warp;
    while j <= pos {
        let kr = mla_row(pool, tables, tstride, seg, j, bs, LAT as u32) as *const u32;
        let mut words = [0u32; 8];
        i = 0;
        while i < 8 {
            words[i] = *kr.add(lane + 32 * i);
            i += 1;
        }
        let mut sc = 0.0f32;
        i = 0;
        while i < 8 {
            let lo = h2f(words[i] as u16);
            let hi = h2f((words[i] >> 16) as u16);
            sc += qr[i][0] * lo + qr[i][1] * hi;
            i += 1;
        }
        let sc = warp_sum(sc) * scale;
        let mn = if sc > m { sc } else { m };
        let corr = math::expf(m - mn);
        let p = math::expf(sc - mn);
        l = l * corr + p;
        i = 0;
        while i < 8 {
            let lo = h2f(words[i] as u16);
            let hi = h2f((words[i] >> 16) as u16);
            acc[i][0] = acc[i][0] * corr + p * lo;
            acc[i][1] = acc[i][1] * corr + p * hi;
            i += 1;
        }
        m = mn;
        j += 8;
    }
    let ml = sm;
    let o_s = sm.add(16);
    if lane == 0 {
        *ml.add(warp) = m;
        *ml.add(8 + warp) = l;
    }
    i = 0;
    while i < 8 {
        let d = 2 * (lane + 32 * i);
        *o_s.add(warp * LAT + d) = acc[i][0];
        *o_s.add(warp * LAT + d + 1) = acc[i][1];
        i += 1;
    }
    _syncthreads();
    let mut mx = f32::NEG_INFINITY;
    let mut w = 0;
    while w < 8 {
        let x = *ml.add(w);
        if x > mx {
            mx = x;
        }
        w += 1;
    }
    let mut den = 0.0f32;
    w = 0;
    while w < 8 {
        let mw = *ml.add(w);
        if mw > f32::NEG_INFINITY {
            den += *ml.add(8 + w) * math::expf(mw - mx);
        }
        w += 1;
    }
    let inv = 1.0 / den;
    let dst = ctx.add((r * nh as usize + h) * LAT);
    let mut d = t;
    while d < LAT {
        let mut sum = 0.0f32;
        w = 0;
        while w < 8 {
            let mw = *ml.add(w);
            if mw > f32::NEG_INFINITY {
                sum += *o_s.add(w * LAT + d) * math::expf(mw - mx);
            }
            w += 1;
        }
        *dst.add(d) = sum * inv;
        d += 256;
    }
}

/// NoPE (`rot = 0`, `lat = 512`, `row = 512`) prefill variant of [`mla_attn2_f32`].
/// `nh % 16 == 0`. Launch: grid `(rows, nh / 16)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mla_attn2_nope_f32(
    ctx: *mut f32,
    qv: *const f32,
    pool: *mut u16,
    tables: *const u32,
    row_seg: *const u32,
    row_pos: *const u32,
    nh: u32,
    tstride: u32,
    bs: u32,
    scale: f32,
) {
    let sm_ptr: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 tllm_mla2_nope_smem[32768];",
        "cvta.shared.u64 {0}, tllm_mla2_nope_smem;",
        out(reg64) sm_ptr,
    );
    let ks = sm_ptr as *mut u32; // [32 keys][256 words]
    let r = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let warp = t >> 5;
    const LAT: usize = 512;
    let seg = *row_seg.add(r) as usize;
    let pos = *row_pos.add(r) as usize;
    let h0 = _block_idx_y() as usize * 16 + warp * 2;
    let mut qr = [[[0.0f32; 2]; 8]; 2];
    un2(|a| {
        let q = qv.add((r * nh as usize + h0 + a) * LAT);
        let mut i = 0;
        while i < 8 {
            let d = 2 * (lane + 32 * i);
            qr[a][i] = [*q.add(d), *q.add(d + 1)];
            i += 1;
        }
    });
    let mut m = [f32::NEG_INFINITY; 2];
    let mut l = [0.0f32; 2];
    let mut acc = [[[0.0f32; 2]; 8]; 2];
    let mut j0 = 0usize;
    while j0 <= pos {
        let n = if pos + 1 - j0 < 32 { pos + 1 - j0 } else { 32 };
        // 64 x 16-byte chunks per key row
        let mut idx = t;
        while idx < n * 64 {
            let (kk, c) = (idx / 64, idx % 64);
            let src = mla_row(pool, tables, tstride, seg, j0 + kk, bs, LAT as u32) as *const u32;
            *(ks.add(kk * 256 + c * 4) as *mut [u32; 4]) = *(src.add(c * 4) as *const [u32; 4]);
            idx += 256;
        }
        _syncthreads();
        let mut kk = 0;
        while kk < n {
            let kw = ks.add(kk * 256);
            let mut kf = [[0.0f32; 2]; 8];
            let mut i = 0;
            while i < 8 {
                let w = *kw.add(lane + 32 * i);
                kf[i] = [h2f(w as u16), h2f((w >> 16) as u16)];
                i += 1;
            }
            un2(|a| {
                let mut sc = 0.0f32;
                let mut i = 0;
                while i < 8 {
                    sc += qr[a][i][0] * kf[i][0] + qr[a][i][1] * kf[i][1];
                    i += 1;
                }
                let sc = warp_sum(sc) * scale;
                let mn = if sc > m[a] { sc } else { m[a] };
                let corr = math::expf(m[a] - mn);
                let p = math::expf(sc - mn);
                l[a] = l[a] * corr + p;
                i = 0;
                while i < 8 {
                    acc[a][i][0] = acc[a][i][0] * corr + p * kf[i][0];
                    acc[a][i][1] = acc[a][i][1] * corr + p * kf[i][1];
                    i += 1;
                }
                m[a] = mn;
            });
            kk += 1;
        }
        _syncthreads();
        j0 += 32;
    }
    un2(|a| {
        let inv = 1.0 / l[a];
        let dst = ctx.add((r * nh as usize + h0 + a) * LAT);
        let mut i = 0;
        while i < 8 {
            let d = 2 * (lane + 32 * i);
            *dst.add(d) = acc[a][i][0] * inv;
            *dst.add(d + 1) = acc[a][i][1] * inv;
            i += 1;
        }
    });
}

/// Prefill variant of [`mla_attn_f32`]: one block (8 warps) per `(row, 16 heads)`; each warp owns two heads, the keys
/// are staged through shared memory in tiles of 32 so every latent row is read from the pool once per 16 heads
/// instead of once per head (the pool reads dominate the per-head kernel). `nh % 16 == 0`. Launch: grid
/// `(rows, nh / 16)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mla_attn2_f32(
    ctx: *mut f32,
    qv: *const f32,
    pool: *mut u16,
    tables: *const u32,
    row_seg: *const u32,
    row_pos: *const u32,
    nh: u32,
    tstride: u32,
    bs: u32,
    scale: f32,
) {
    let sm_ptr: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 tllm_mla2_smem[36864];",
        "cvta.shared.u64 {0}, tllm_mla2_smem;",
        out(reg64) sm_ptr,
    );
    let ks = sm_ptr as *mut u32; // [32 keys][288 words]
    let r = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let warp = t >> 5;
    const LAT: usize = 512;
    const ROW: usize = 576;
    let seg = *row_seg.add(r) as usize;
    let pos = *row_pos.add(r) as usize;
    let h0 = _block_idx_y() as usize * 16 + warp * 2;
    let mut qr = [[[0.0f32; 2]; 9]; 2];
    un2(|a| {
        let q = qv.add((r * nh as usize + h0 + a) * ROW);
        let mut i = 0;
        while i < 9 {
            let d = 2 * (lane + 32 * i);
            qr[a][i] = [*q.add(d), *q.add(d + 1)];
            i += 1;
        }
    });
    let mut m = [f32::NEG_INFINITY; 2];
    let mut l = [0.0f32; 2];
    let mut acc = [[[0.0f32; 2]; 8]; 2];
    let mut j0 = 0usize;
    while j0 <= pos {
        let n = if pos + 1 - j0 < 32 { pos + 1 - j0 } else { 32 };
        // 72 x 16-byte chunks per key row
        let mut idx = t;
        while idx < n * 72 {
            let (kk, c) = (idx / 72, idx % 72);
            let src = mla_row(pool, tables, tstride, seg, j0 + kk, bs, ROW as u32) as *const u32;
            *(ks.add(kk * 288 + c * 4) as *mut [u32; 4]) = *(src.add(c * 4) as *const [u32; 4]);
            idx += 256;
        }
        _syncthreads();
        let mut kk = 0;
        while kk < n {
            let kw = ks.add(kk * 288);
            let mut kf = [[0.0f32; 2]; 9];
            let mut i = 0;
            while i < 9 {
                let w = *kw.add(lane + 32 * i);
                kf[i] = [h2f(w as u16), h2f((w >> 16) as u16)];
                i += 1;
            }
            un2(|a| {
                let mut sc = 0.0f32;
                let mut i = 0;
                while i < 9 {
                    sc += qr[a][i][0] * kf[i][0] + qr[a][i][1] * kf[i][1];
                    i += 1;
                }
                let sc = warp_sum(sc) * scale;
                let mn = if sc > m[a] { sc } else { m[a] };
                let corr = math::expf(m[a] - mn);
                let p = math::expf(sc - mn);
                l[a] = l[a] * corr + p;
                i = 0;
                while i < 8 {
                    acc[a][i][0] = acc[a][i][0] * corr + p * kf[i][0];
                    acc[a][i][1] = acc[a][i][1] * corr + p * kf[i][1];
                    i += 1;
                }
                m[a] = mn;
            });
            kk += 1;
        }
        _syncthreads();
        j0 += 32;
    }
    un2(|a| {
        let inv = 1.0 / l[a];
        let dst = ctx.add((r * nh as usize + h0 + a) * LAT);
        let mut i = 0;
        while i < 8 {
            let d = 2 * (lane + 32 * i);
            *dst.add(d) = acc[a][i][0] * inv;
            *dst.add(d + 1) = acc[a][i][1] * inv;
            i += 1;
        }
    });
}

/// Row-batched [`mla_qabs_f32`]: a block handles 8 consecutive rows of one head, so each `k_b` row is read once per 8
/// rows. Launch: grid `(ceil(rows / 8), nh)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mla_qabs8_f32(
    qv: *mut f32,
    q: *const f32,
    kb: *const f32,
    rope: *const f32,
    rows: u32,
    nh: u32,
    lat: u32,
    nope: u32,
    rot: u32,
) {
    let r0 = _block_idx_x() as usize * 8;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let warp = t >> 5;
    let qh = (nope + rot) as usize;
    let w = kb.add(h * lat as usize * nope as usize);
    let mut qr = [[0.0f32; 4]; 8];
    un8(|rr| {
        if r0 + rr < rows as usize {
            qr[rr] = *(q.add(((r0 + rr) * nh as usize + h) * qh + lane * 4) as *const [f32; 4]);
        }
    });
    let mut o = warp;
    while o < lat as usize {
        let a = *(w.add(o * nope as usize + lane * 4) as *const [f32; 4]);
        let mut acc = [0.0f32; 8];
        un8(|rr| acc[rr] = a[0] * qr[rr][0] + a[1] * qr[rr][1] + a[2] * qr[rr][2] + a[3] * qr[rr][3]);
        un8(|rr| acc[rr] = warp_sum(acc[rr]));
        if lane < 8 {
            let mut mine = acc[0];
            un8(|rr| {
                if rr == lane {
                    mine = acc[rr];
                }
            });
            if r0 + lane < rows as usize {
                *qv.add(((r0 + lane) * nh as usize + h) * (lat + rot) as usize + o) = mine;
            }
        }
        o += 8;
    }
    let half = rot as usize / 2;
    un8(|rr| {
        let r = r0 + rr;
        if r < rows as usize {
            let rp = rope.add(r * rot as usize);
            let pe = q.add((r * nh as usize + h) * qh + nope as usize);
            let out = qv.add((r * nh as usize + h) * (lat + rot) as usize);
            let mut i = t;
            while i < half {
                let (x0, x1) = (*pe.add(i), *pe.add(i + half));
                let (c, s) = (*rp.add(i), *rp.add(half + i));
                *out.add(lat as usize + i) = x0 * c - x1 * s;
                *out.add(lat as usize + i + half) = x0 * s + x1 * c;
                i += 256;
            }
        }
    });
}

/// Row-batched [`mla_vb_f32`] (8 rows per block). Launch: grid `(ceil(rows / 8), nh)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mla_vb8_f32(
    out: *mut f32,
    ctx: *const f32,
    vb: *const f32,
    gate: *const f32,
    rows: u32,
    nh: u32,
    lat: u32,
    vd: u32,
) {
    let r0 = _block_idx_x() as usize * 8;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let warp = t >> 5;
    let w = vb.add(h * vd as usize * lat as usize);
    let mut d = warp;
    while d < vd as usize {
        let wr = w.add(d * lat as usize);
        let mut acc = [0.0f32; 8];
        let mut i = lane * 4;
        while i < lat as usize {
            let a = *(wr.add(i) as *const [f32; 4]);
            un8(|rr| {
                if r0 + rr < rows as usize {
                    let b = *(ctx.add(((r0 + rr) * nh as usize + h) * lat as usize + i) as *const [f32; 4]);
                    acc[rr] += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                }
            });
            i += 128;
        }
        un8(|rr| acc[rr] = warp_sum(acc[rr]));
        if lane < 8 && r0 + lane < rows as usize {
            let mut mine = acc[0];
            un8(|rr| {
                if rr == lane {
                    mine = acc[rr];
                }
            });
            let g = math::sigmoid_one(*gate.add((r0 + lane) * nh as usize + h));
            *out.add(((r0 + lane) * nh as usize + h) * vd as usize + d) = mine * g;
        }
        d += 8;
    }
}

/// `out[row, h, d] = sigmoid(gate[row, h]) * (v_b[h][d] . ctx[row, h])` (`v_b [nh][vd][lat]` f32). Launch: grid
/// `(rows, nh)`, block 256 (warp per output `d`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mla_vb_f32(
    out: *mut f32,
    ctx: *const f32,
    vb: *const f32,
    gate: *const f32,
    nh: u32,
    lat: u32,
    vd: u32,
) {
    let r = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let warp = t >> 5;
    let c = ctx.add((r * nh as usize + h) * lat as usize);
    let g = math::sigmoid_one(*gate.add(r * nh as usize + h));
    let w = vb.add(h * vd as usize * lat as usize);
    let mut d = warp;
    while d < vd as usize {
        let wr = w.add(d * lat as usize);
        let mut acc = 0.0f32;
        let mut i = lane * 4;
        while i < lat as usize {
            let a = *(wr.add(i) as *const [f32; 4]);
            let b = *(c.add(i) as *const [f32; 4]);
            acc += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
            i += 128;
        }
        let acc = warp_sum(acc);
        if lane == 0 {
            *out.add((r * nh as usize + h) * vd as usize + d) = acc * g;
        }
        d += 8;
    }
}

// ------------------------------------------------------------------------------------------------
// Routing + experts
// ------------------------------------------------------------------------------------------------

/// DeepSeek-V3 group-limited sigmoid routing: `p = sigmoid(logit)`, rank `p + bias`, the `groups_used` best groups
/// (group score = its two best ranks; ties -> lower group) are kept, then the `top_k` best experts of the kept groups
/// (ties -> lower index); weights are the unbiased `p`, optionally renormalised, times `scale`. `n_exp` is a multiple
/// of 32 and at most 512. One warp per row. Launch: grid `(rows)`, block 32.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_route_f32(
    ids: *mut u32,
    wts: *mut f32,
    logits: *const f32,
    bias: *const f32,
    n_exp: u32,
    top_k: u32,
    groups: u32,
    groups_used: u32,
    norm: u32,
    scale: f32,
) {
    // `n_exp / 32` registers per lane: the per-lane arrays must be compile-time sized to stay in registers
    match n_exp / 32 {
        1 => route_body::<1>(ids, wts, logits, bias, n_exp, top_k, groups, groups_used, norm, scale),
        2 => route_body::<2>(ids, wts, logits, bias, n_exp, top_k, groups, groups_used, norm, scale),
        4 => route_body::<4>(ids, wts, logits, bias, n_exp, top_k, groups, groups_used, norm, scale),
        8 => route_body::<8>(ids, wts, logits, bias, n_exp, top_k, groups, groups_used, norm, scale),
        _ => route_body::<16>(ids, wts, logits, bias, n_exp, top_k, groups, groups_used, norm, scale),
    }
}

#[inline(always)]
unsafe fn route_body<const NJ: usize>(
    ids: *mut u32,
    wts: *mut f32,
    logits: *const f32,
    bias: *const f32,
    n_exp: u32,
    top_k: u32,
    groups: u32,
    groups_used: u32,
    norm: u32,
    scale: f32,
) {
    let sm = smem_f32();
    let row = _block_idx_x() as usize;
    let lane = _thread_idx_x() as u32;
    let nj = NJ;
    let lg = logits.add(row * n_exp as usize);
    let mut p = [0.0f32; NJ];
    let mut rk = [0.0f32; NJ];
    let mut gj = [0u32; NJ];
    let per = (n_exp / groups) as usize;
    let mut j = 0;
    while j < nj {
        let e = lane as usize + 32 * j;
        gj[j] = (e / per) as u32;
        p[j] = math::sigmoid_one(*lg.add(e));
        rk[j] = p[j] + *bias.add(e);
        j += 1;
    }
    // group scores (sum of two best ranks), published through shared memory
    let gs = sm;
    let mut g = 0usize;
    while g < groups as usize {
        let mut b1 = f32::NEG_INFINITY;
        let mut b1i = 0xffff_ffffu32;
        j = 0;
        while j < nj {
            let e = lane as usize + 32 * j;
            if gj[j] as usize == g && (rk[j] > b1) {
                b1 = rk[j];
                b1i = e as u32;
            }
            j += 1;
        }
        let m1 = warp_max(b1);
        let i1 = warp_min_u(if b1 == m1 { b1i } else { 0xffff_ffff });
        let mut b2 = f32::NEG_INFINITY;
        j = 0;
        while j < nj {
            let e = lane as usize + 32 * j;
            if gj[j] as usize == g && e as u32 != i1 && rk[j] > b2 {
                b2 = rk[j];
            }
            j += 1;
        }
        let m2 = warp_max(b2);
        if lane == 0 {
            *gs.add(g) = m1 + m2;
        }
        g += 1;
    }
    core::arch::asm!("bar.warp.sync 0xffffffff;");
    // keep mask of the best `groups_used` groups (rank by score desc, index asc)
    let mut keep_mask = 0u32;
    g = 0;
    while g < groups as usize {
        let sg = *gs.add(g);
        let mut better = 0u32;
        let mut o = 0;
        while o < groups as usize {
            let so = *gs.add(o);
            if so > sg || (so == sg && o < g) {
                better += 1;
            }
            o += 1;
        }
        if better < groups_used {
            keep_mask |= 1 << g;
        }
        g += 1;
    }
    j = 0;
    while j < nj {
        if (keep_mask >> gj[j]) & 1 == 0 {
            rk[j] = f32::NEG_INFINITY;
        }
        j += 1;
    }
    let mut tot = 0.0f32;
    let mut my_idx = 0u32;
    let mut my_p = 0.0f32;
    let mut k = 0u32;
    while k < top_k {
        let mut best = f32::NEG_INFINITY;
        let mut bi = 0xffff_ffffu32;
        j = 0;
        while j < nj {
            if rk[j] > best {
                best = rk[j];
                bi = lane + 32 * j as u32;
            }
            j += 1;
        }
        let gbest = warp_max(best);
        let idx = warp_min_u(if best == gbest { bi } else { 0xffff_ffff });
        // unbiased weight of the winner
        let mut pw = 0.0f32;
        j = 0;
        while j < nj {
            if lane + 32 * j as u32 == idx {
                pw = p[j];
                rk[j] = f32::NEG_INFINITY;
            }
            j += 1;
        }
        let pw = warp_max(pw);
        if lane == k {
            my_idx = idx;
            my_p = pw;
        }
        tot += pw;
        k += 1;
    }
    if lane < top_k {
        let mut wv = my_p;
        if norm != 0 {
            wv /= if tot > 1e-12 { tot } else { 1e-12 };
        }
        *ids.add(row * top_k as usize + lane as usize) = my_idx;
        *wts.add(row * top_k as usize + lane as usize) = wv * scale;
    }
}

#[inline(always)]
unsafe fn rd16(w: *const u8, off: usize) -> u32 {
    *w.add(off) as u32 | ((*w.add(off + 1) as u32) << 8)
}

#[inline(always)]
unsafe fn rd32(w: *const u8, off: usize) -> u32 {
    rd16(w, off) | (rd16(w, off + 2) << 16)
}

#[inline(always)]
fn unpack8(g0: u32, g1: u32, signs: u32, scale: f32) -> [f32; 8] {
    let mut w = [0.0f32; 8];
    let mut j = 0u32;
    while j < 8 {
        let gv = (((if j < 4 { g0 } else { g1 }) >> ((j & 3) * 8)) & 0xff) as f32 * scale;
        w[j as usize] = if (signs >> j) & 1 != 0 { -gv } else { gv };
        j += 1;
    }
    w
}

/// Raw (not yet decoded) bytes of one 8-weight group of an IQ-type row; loading these for several groups before
/// decoding any of them keeps many independent memory requests in flight (decode is latency-bound otherwise).
#[derive(Clone, Copy)]
struct Raw {
    a: u32,
    b: u32,
    c: u32,
}

#[inline(always)]
fn is_iq(ty: u32) -> bool {
    ty == 16 || ty == 18 || ty == 21 || ty == 22
}

#[inline(always)]
unsafe fn raw_load(row: *const u8, g: usize, ty: u32) -> Raw {
    let (blk, ib32, l) = (g >> 5, (g >> 2) & 7, g & 3);
    match ty {
        16 => {
            let base = blk * 66;
            let off = base + 2 + ib32 * 8;
            Raw { a: rd16(row, base), b: rd32(row, off + 4), c: *row.add(off + l) as u32 }
        }
        18 => {
            let base = blk * 98;
            let q = base + 2 + ib32 * 8 + 2 * l;
            Raw {
                a: rd16(row, base),
                b: rd32(row, base + 66 + 4 * ib32),
                c: *row.add(q) as u32 | ((*row.add(q + 1) as u32) << 8),
            }
        }
        22 => {
            let base = blk * 82;
            Raw {
                a: rd16(row, base),
                b: *row.add(base + 74 + ib32) as u32
                    | ((*row.add(base + 66 + ib32) as u32) << 8)
                    | ((*row.add(base + 2 + ib32 * 4 + l) as u32) << 16)
                    | ((*row.add(base + 34 + ib32 * 4 + l) as u32) << 24),
                c: 0,
            }
        }
        _ => {
            let base = blk * 110;
            let q = base + 2 + ib32 * 8 + 2 * l;
            Raw {
                a: rd16(row, base),
                b: *row.add(base + 106 + (ib32 >> 1)) as u32
                    | ((*row.add(base + 66 + ib32) as u32) << 8)
                    | ((*row.add(q) as u32) << 16)
                    | ((*row.add(q + 1) as u32) << 24),
                c: *row.add(base + 74 + ib32 * 4 + l) as u32,
            }
        }
    }
}

#[inline(always)]
fn h2f32(bits: u32) -> f32 {
    math::f16_to_f32(bits as u8, (bits >> 8) as u8)
}

/// `(grid word 0, grid word 1, sign byte, scale)` of a [`Raw`] group: the 8 weights are
/// `scale * grid_byte[j] * (+1 | -1 by sign bit j)`.
#[inline(always)]
fn raw_parts(r: Raw, g: usize, ty: u32) -> (u32, u32, u32, f32) {
    let (ib32, l) = ((g >> 2) & 7, g & 3);
    let d = h2f32(r.a);
    // SAFETY: table reads are in range by construction (index <= 255 / 511 / 1023).
    unsafe {
        match ty {
            16 => {
                let db = d * (0.5 + (r.b >> 28) as f32) * 0.25;
                let gi = r.c as usize;
                let sg = math::iq_ksign(((r.b >> (7 * l)) & 127) as usize) as u32;
                (crate::iq_grids::IQ2XXS_GRID[gi * 2], crate::iq_grids::IQ2XXS_GRID[gi * 2 + 1], sg, db)
            }
            18 => {
                let db = d * (0.5 + (r.b >> 28) as f32) * 0.5;
                let g0 = crate::iq_grids::IQ3XXS_GRID[(r.c & 0xff) as usize];
                let g1 = crate::iq_grids::IQ3XXS_GRID[(r.c >> 8) as usize];
                let sg = math::iq_ksign(((r.b >> (7 * l)) & 127) as usize) as u32;
                (g0, g1, sg, db)
            }
            22 => {
                let sc = r.b & 0xff;
                let nib = if l < 2 { sc & 0x0f } else { sc >> 4 };
                let dl = d * (0.5 + nib as f32) * 0.25;
                let (qh, qs, sg) = (((r.b >> 8) & 0xff) as usize, ((r.b >> 16) & 0xff) as usize, r.b >> 24);
                let gi = qs | ((qh << (8 - 2 * l)) & 0x300);
                (crate::iq_grids::IQ2S_GRID[gi * 2], crate::iq_grids::IQ2S_GRID[gi * 2 + 1], sg, dl)
            }
            _ => {
                let sc = r.b & 0xff;
                let nib = if ib32 & 1 == 0 { sc & 0x0f } else { sc >> 4 };
                let db = d * (1 + 2 * nib) as f32;
                let qh = ((r.b >> 8) & 0xff) as usize;
                let gi0 = ((r.b >> 16) & 0xff) as usize | ((qh << (8 - 2 * l)) & 256);
                let gi1 = (r.b >> 24) as usize | ((qh << (7 - 2 * l)) & 256);
                (crate::iq_grids::IQ3S_GRID[gi0], crate::iq_grids::IQ3S_GRID[gi1], r.c, db)
            }
        }
    }
}

/// Decode a [`Raw`] group (`g` selects the sub-block / lane, as in [`raw_load`]).
#[inline(always)]
fn raw_w(r: Raw, g: usize, ty: u32) -> [f32; 8] {
    let (g0, g1, sg, sc) = raw_parts(r, g, ty);
    unpack8(g0, g1, sg, sc)
}

/// `dp4a.u32.s32`: four unsigned bytes of `a` times four signed bytes of `b`, summed into `c`.
#[inline(always)]
fn dp4a_us(a: u32, b: u32, c: i32) -> i32 {
    let out: i32;
    // SAFETY: pure register arithmetic (`sm_61+`).
    unsafe {
        core::arch::asm!("dp4a.u32.s32 {d}, {a}, {b}, {c};", d = out(reg32) out, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c);
    }
    out
}

/// Spread the low 4 bits of `b` to the four bytes of a word (`0xFF` where the bit is set).
#[inline(always)]
fn spread_mask4(b: u32) -> u32 {
    (((b & 0xf).wrapping_mul(0x0020_4081)) & 0x0101_0101).wrapping_mul(0xff)
}

/// Dot product of one decoded group with 8 `ActQ8` quantised activations (`act_blk` = the 40-byte block holding them,
/// `l` = the group's lane inside the 32-element block): integer `dp4a` over the unsigned grid bytes, with the sign
/// handled as `sum(g q) - 2 sum(g q | negative)`.
#[inline(always)]
unsafe fn dot_q8(parts: (u32, u32, u32, f32), act_blk: *const u8, l: usize) -> f32 {
    let (g0, g1, sg, sc) = parts;
    let q0 = *(act_blk.add(8 + l * 8) as *const u32);
    let q1 = *(act_blk.add(12 + l * 8) as *const u32);
    let (n0, n1) = (spread_mask4(sg), spread_mask4(sg >> 4));
    let mut i = dp4a_us(g0, q0, 0);
    i -= 2 * dp4a_us(g0 & n0, q0, 0);
    i += dp4a_us(g1, q1, 0);
    i -= 2 * dp4a_us(g1 & n1, q1, 0);
    *(act_blk as *const f32) * sc * i as f32
}

/// `row . act` for an IQ-type expert row (`n_in % 256 == 0`) against `ActQ8` activations `act` (`[n_in / 32]` blocks).
#[inline(always)]
unsafe fn row_dot_q8(row: *const u8, act: *const u8, n_in: u32, ty: u32, lane: u32) -> f32 {
    let ng = (n_in / 8) as usize;
    let mut g = lane as usize;
    let mut acc = 0.0f32;
    while g < ng {
        acc += dot_q8(raw_parts(raw_load(row, g, ty), g, ty), act.add((g >> 2) * 40), g & 3);
        g += 32;
    }
    warp_sum(acc)
}

/// The 8 consecutive weights of group `g` of a row (block `g / 32`, sub-block `(g >> 2) & 7`, lane `g & 3`), decoded
/// once per group instead of once per element.
#[inline(always)]
unsafe fn group_w(row: *const u8, g: usize, ty: u32) -> [f32; 8] {
    if is_iq(ty) {
        return raw_w(raw_load(row, g, ty), g, ty);
    }
    let mut w = [0.0f32; 8];
    let mut j = 0usize;
    if ty == 41 {
        // Q1_0: 128 elements / 18 B (`f16 d` + 16 sign bytes); group `g` is one byte of the block
        let base = (g >> 4) * 18;
        let d = math::f16_to_f32(*row.add(base), *row.add(base + 1));
        let byte = *row.add(base + 2 + (g & 15));
        while j < 8 {
            w[j] = if (byte >> j) & 1 != 0 { d } else { -d };
            j += 1;
        }
        return w;
    }
    while j < 8 {
        w[j] = math::dequant_gguf_elem(row, g * 8 + j, ty);
        j += 1;
    }
    w
}

#[inline(always)]
unsafe fn dot_w(w: [f32; 8], x: *const f32) -> f32 {
    let mut acc = 0.0f32;
    let mut j = 0usize;
    while j < 8 {
        acc += *x.add(j) * w[j];
        j += 1;
    }
    acc
}

#[inline(always)]
unsafe fn group_dot(row: *const u8, g: usize, x: *const f32, ty: u32) -> f32 {
    dot_w(group_w(row, g, ty), x)
}

/// Groups per lane per iteration whose raw bytes are loaded before any is decoded.
const UNROLL: usize = 1;

#[inline(always)]
unsafe fn row_dot(row: *const u8, x: *const f32, n_in: u32, ty: u32, lane: u32) -> f32 {
    let ng = (n_in / 8) as usize;
    let mut g = lane as usize;
    let mut acc = 0.0f32;
    if is_iq(ty) {
        while g + 32 * (UNROLL - 1) < ng {
            let mut raws = [Raw { a: 0, b: 0, c: 0 }; UNROLL];
            let mut u = 0;
            while u < UNROLL {
                raws[u] = raw_load(row, g + 32 * u, ty);
                u += 1;
            }
            u = 0;
            while u < UNROLL {
                acc += dot_w(raw_w(raws[u], g + 32 * u, ty), x.add((g + 32 * u) * 8));
                u += 1;
            }
            g += 32 * UNROLL;
        }
    }
    while g < ng {
        acc += group_dot(row, g, x.add(g * 8), ty);
        g += 32;
    }
    warp_sum(acc)
}

/// Gate and up dot products of one expert row in one loop (`2 * UNROLL` raw loads in flight per lane).
#[inline(always)]
unsafe fn row_dot_pair(
    rg: *const u8,
    ru: *const u8,
    x: *const f32,
    n_in: u32,
    tyg: u32,
    tyu: u32,
    lane: u32,
) -> (f32, f32) {
    let ng = (n_in / 8) as usize;
    let mut g = lane as usize;
    let (mut ag, mut au) = (0.0f32, 0.0f32);
    if is_iq(tyg) && is_iq(tyu) {
        while g + 32 * (UNROLL - 1) < ng {
            let mut rg_ = [Raw { a: 0, b: 0, c: 0 }; UNROLL];
            let mut ru_ = [Raw { a: 0, b: 0, c: 0 }; UNROLL];
            let mut u = 0;
            while u < UNROLL {
                rg_[u] = raw_load(rg, g + 32 * u, tyg);
                ru_[u] = raw_load(ru, g + 32 * u, tyu);
                u += 1;
            }
            u = 0;
            while u < UNROLL {
                let xp = x.add((g + 32 * u) * 8);
                ag += dot_w(raw_w(rg_[u], g + 32 * u, tyg), xp);
                au += dot_w(raw_w(ru_[u], g + 32 * u, tyu), xp);
                u += 1;
            }
            g += 32 * UNROLL;
        }
    }
    while g < ng {
        ag += group_dot(rg, g, x.add(g * 8), tyg);
        au += group_dot(ru, g, x.add(g * 8), tyu);
        g += 32;
    }
    (warp_sum(ag), warp_sum(au))
}

/// llama.cpp clamped SwiGLU (`limit > 0`): `min(silu(gate), limit) * clamp(up, -limit, limit)`; plain SwiGLU otherwise.
#[inline(always)]
fn swiglu(gate: f32, up: f32, limit: f32) -> f32 {
    if limit < -1e-6 {
        // DeepSeek-V4.1 mode (`limit = -c`): `silu(min(gate, c)) * clamp(up, -c, c)`
        let c = -limit;
        let g = if gate > c { c } else { gate };
        let u = if up > c {
            c
        } else if up < -c {
            -c
        } else {
            up
        };
        return math::silu_one(g) * u;
    }
    let a = math::silu_one(gate);
    if limit > 1e-6 {
        let a = if a > limit { limit } else { a };
        let u = if up > limit {
            limit
        } else if up < -limit {
            -limit
        } else {
            up
        };
        a * u
    } else {
        a * up
    }
}

/// `mid[pair, i] = swiglu(gate_e[i] . x, up_e[i] . x)` for every `(row, k)` pair; `gptrs[e]` / `uptrs[e]` are the
/// device (or UVA host) pointers of expert `e`'s `[n_ff, n_in]` weights. Launch: grid `(ceil(n_ff / 8), rows * top_k)`,
/// block 256 (one warp per output index).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_moe_up_f32(
    mid: *mut f32,
    x: *const f32,
    ids: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
    limit: f32,
) {
    let pair = _block_idx_y() as usize;
    let tok = pair / top_k as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let i = _block_idx_x() as usize * 8 + (t >> 5) as usize;
    if i >= n_ff as usize {
        return;
    }
    let e = *ids.add(pair) as usize;
    let xr = x.add(tok * n_in as usize);
    let rg = (*gptrs.add(e) as *const u8).add(i * math::gguf_row_bytes(n_in as usize, tyg));
    let ru = (*uptrs.add(e) as *const u8).add(i * math::gguf_row_bytes(n_in as usize, tyu));
    let (g, u) = row_dot_pair(rg, ru, xr, n_in, tyg, tyu, lane);
    if lane == 0 {
        *mid.add(pair * n_ff as usize + i) = swiglu(g, u, limit);
    }
}

/// `pair_out[pair, r] = down_e[r] . mid[pair]` for every `(row, k)` pair (summed with the router weights by
/// [`ling_moe_combine_f32`]). Launch: grid `(ceil(h / 8), rows * top_k)`, block 256 (one warp per output index).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_moe_down_f32(
    pair_out: *mut f32,
    mid: *const f32,
    ids: *const u32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    let pair = _block_idx_y() as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r = _block_idx_x() as usize * 8 + (t >> 5) as usize;
    if r >= h as usize {
        return;
    }
    let e = *ids.add(pair) as usize;
    let row = (*dptrs.add(e) as *const u8).add(r * math::gguf_row_bytes(n_in as usize, ty));
    let v = row_dot(row, mid.add(pair * n_in as usize), n_in, ty, lane);
    if lane == 0 {
        *pair_out.add(pair * h as usize + r) = v;
    }
}

/// `out[i] = swiglu(gate[i], up[i])` with `limit` (see [`swiglu`]). Launch: grid `(ceil(n / 256))`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_swiglu_f32(out: *mut f32, gate: *const f32, up: *const f32, n: u32, limit: f32) {
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i < n as usize {
        *out.add(i) = swiglu(*gate.add(i), *up.add(i), limit);
    }
}

/// `dst[i, :] = src[sel[i], :]` (row gather). Launch: grid `(n_sel)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_gather_rows_f32(dst: *mut f32, src: *const f32, sel: *const u32, dim: u32) {
    let i = _block_idx_x() as usize;
    let s = *sel.add(i) as usize;
    let mut d = _thread_idx_x() as usize;
    while d < dim as usize {
        *dst.add(i * dim as usize + d) = *src.add(s * dim as usize + d);
        d += 256;
    }
}

// ------------------------------------------------------------------------------------------------
// Grouped MoE prefill (tensor cores)
// ------------------------------------------------------------------------------------------------

/// Counting sort of the `(row, k)` expert assignments by expert (no atomics, deterministic) plus the tile table of the
/// grouped GEMM: `order[i]` = pair index (`row * top_k + k`) of the `i`-th pair in expert order, `tiles[3 t ..]` =
/// `(expert, first order index, pair count <= 64)`, `ntiles` = number of tiles. One block (512 threads); requires
/// `n_experts <= 8192`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_moe_sched_f32(
    order: *mut u32,
    tiles: *mut u32,
    ntiles: *mut u32,
    ids: *const u32,
    npairs: u32,
    ne: u32,
) {
    let cnt = smem_f32() as *mut u32;
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let mut e = t;
    while e < ne {
        let mut c = 0u32;
        let mut p = 0u32;
        while p < npairs {
            if *ids.add(p as usize) == e {
                c += 1;
            }
            p += 1;
        }
        *cnt.add(e as usize) = c;
        e += bd;
    }
    _syncthreads();
    if t == 0 {
        let (mut off, mut nt) = (0u32, 0u32);
        let mut e = 0u32;
        while e < ne {
            let c = *cnt.add(e as usize);
            *cnt.add(e as usize) = off;
            let mut o = 0u32;
            while o < c {
                *tiles.add(nt as usize * 3) = e;
                *tiles.add(nt as usize * 3 + 1) = off + o;
                *tiles.add(nt as usize * 3 + 2) = if c - o < 64 { c - o } else { 64 };
                nt += 1;
                o += 64;
            }
            off += c;
            e += 1;
        }
        *ntiles = nt;
    }
    _syncthreads();
    let mut e = t;
    while e < ne {
        let mut pos = *cnt.add(e as usize);
        let mut p = 0u32;
        while p < npairs {
            if *ids.add(p as usize) == e {
                *order.add(pos as usize) = p;
                pos += 1;
            }
            p += 1;
        }
        e += bd;
    }
}

/// `out[row] = sum_k wts[row, k] * pair_out[row * top_k + k]`. Launch: grid `(ceil(h / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_moe_combine_f32(
    out: *mut f32,
    pair_out: *const f32,
    wts: *const f32,
    h: u32,
    top_k: u32,
) {
    let c = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    let row = _block_idx_y() as usize;
    if c >= h as usize {
        return;
    }
    let mut acc = 0.0f32;
    let mut k = 0usize;
    while k < top_k as usize {
        let pair = row * top_k as usize + k;
        acc += *wts.add(pair) * *pair_out.add(pair * h as usize + c);
        k += 1;
    }
    *out.add(row * h as usize + c) = acc;
}

/// Two f32 -> one packed `bf16x2` (`lo` in the low half), round-to-nearest-even.
#[cfg(feature = "mma")]
#[inline(always)]
fn pack_bf16x2(lo: f32, hi: f32) -> u32 {
    let r: u32;
    // SAFETY: pure register arithmetic (`sm_80+`).
    unsafe {
        core::arch::asm!("cvt.rn.bf16x2.f32 {r}, {hi}, {lo};", r = out(reg32) r, hi = in(reg32) hi.to_bits(), lo = in(reg32) lo.to_bits());
    }
    r
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn load_b_tile(dst: *mut u16, wrow: *const u8, g: usize, ty: u32) {
    let w = group_w(wrow, g, ty);
    let mut i = 0usize;
    while i < 4 {
        *(dst.add(2 * i) as *mut u32) = pack_bf16x2(w[2 * i], w[2 * i + 1]);
        i += 1;
    }
}

/// Grouped expert GEMM (`sm_80+`, bf16 tensor cores, f32 accumulate) over the tile table of [`ling_moe_sched_f32`]:
/// each tile is one expert x up to 64 of its `(row, k)` pairs x 64 output columns, the quantised expert rows are
/// decoded into shared memory once per tile. `mode 0` (up): `out[pair, n] = swiglu(gate_e[n] . a[pair / top_k],
/// up_e[n] . a[pair / top_k])`; `mode 1` (down): `out[pair, n] = down_e[n] . a[pair]` (`b0` only). Launch: grid
/// `(ceil(n_out / 64), max_tiles)`, block 128 (4 warps as 2x2 of 32x32); `n_in` must be a multiple of 64.
#[cfg(feature = "mma")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_moe_gemm_f32(
    out: *mut f32,
    a: *const f32,
    order: *const u32,
    tiles: *const u32,
    ntiles: *const u32,
    b0: *const u64,
    b1: *const u64,
    n_in: u32,
    n_out: u32,
    top_k: u32,
    ty0: u32,
    ty1: u32,
    mode: u32,
    limit: f32,
) {
    const ST: u32 = 68;
    let sm_ptr: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 tllm_lmoe_smem[26624];",
        "cvta.shared.u64 {0}, tllm_lmoe_smem;",
        out(reg64) sm_ptr,
    );
    let smem_a = sm_ptr as *mut u16;
    let smem_b0 = smem_a.add(4352);
    let smem_b1 = smem_b0.add(4352);
    let arow = smem_b1.add(4352) as *mut u32;
    let asrc = arow.add(64);

    let ti = _block_idx_y() as usize;
    if ti >= *ntiles as usize {
        return;
    }
    let e = *tiles.add(ti * 3) as usize;
    let off = *tiles.add(ti * 3 + 1);
    let cnt = *tiles.add(ti * 3 + 2);
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = tid & 31;
    let (warp_m, warp_n) = (wid >> 1, wid & 1);
    let (group, tig) = (lane >> 2, lane & 3);
    let kbase = tig * 2;
    let block_col = _block_idx_x() as u32 * 64;
    if tid < 64 {
        let pr = if tid < cnt { *order.add((off + tid) as usize) } else { u32::MAX };
        *arow.add(tid as usize) = pr;
        *asrc.add(tid as usize) = if pr == u32::MAX || (mode & 1) == 1 { pr } else { pr / top_k };
    }
    _syncthreads();
    let rb0 = math::gguf_row_bytes(n_in as usize, ty0);
    let rb1 = math::gguf_row_bytes(n_in as usize, ty1);
    let wb0 = *b0.add(e) as *const u8;
    let dbg = mode >> 1;
    let mode = mode & 1;
    let wb1 = if mode == 0 { *b1.add(e) as *const u8 } else { wb0 };
    let pack = |lo: u16, hi: u16| -> u32 { (lo as u32) | ((hi as u32) << 16) };
    let mut acc0 = [[[0u32; 4]; 4]; 2];
    let mut acc1 = [[[0u32; 4]; 4]; 2];
    let u = tid & 7;
    let rr = tid >> 3;
    let n_k = n_in / 64;
    let mut kt = 0u32;
    while kt < n_k {
        let k0 = kt * 64;
        let mut step = 0u32;
        while step < 16 && dbg & 4 == 0 {
            let r = (tid >> 5) + step * 4;
            let c2 = (tid & 31) * 2;
            let pr = *arow.add(r as usize);
            let av = if pr != u32::MAX {
                let xr = *asrc.add(r as usize) as usize;
                *(a.add(xr * n_in as usize + (k0 + c2) as usize) as *const [f32; 2])
            } else {
                [0.0, 0.0]
            };
            *(smem_a.add((r * ST + c2) as usize) as *mut u32) = pack_bf16x2(av[0], av[1]);
            step += 1;
        }
        let mut s = 0u32;
        while s < 4 && dbg & 2 == 0 {
            let brow = rr + s * 16;
            let gc = block_col + brow;
            let d0 = smem_b0.add((brow * ST + u * 8) as usize);
            let d1 = smem_b1.add((brow * ST + u * 8) as usize);
            if gc >= n_out {
                let mut i = 0usize;
                while i < 4 {
                    *(d0.add(2 * i) as *mut u32) = 0;
                    *(d1.add(2 * i) as *mut u32) = 0;
                    i += 1;
                }
            } else {
                load_b_tile(d0, wb0.add(gc as usize * rb0), ((k0 >> 3) + u) as usize, ty0);
                if mode == 0 {
                    load_b_tile(d1, wb1.add(gc as usize * rb1), ((k0 >> 3) + u) as usize, ty1);
                }
            }
            s += 1;
        }
        _syncthreads();
        let sa = smem_a as *const u32;
        let sb0 = smem_b0 as *const u32;
        let sb1 = smem_b1 as *const u32;
        un4(|ks_idx| {
            if dbg & 8 != 0 {
                return;
            }
            // u32 fragment loads: `k_sub` is even and `ST` is even, so the (k, k + 1) pair is one aligned word
            let k_sub = ks_idx as u32 * 16 + kbase;
            un2(|im| {
                let r0 = warp_m * 32 + (im as u32) * 16;
                let a_r0 = (((r0 + group) * ST + k_sub) >> 1) as usize;
                let a_r1 = (((r0 + group + 8) * ST + k_sub) >> 1) as usize;
                let af = [*sa.add(a_r0), *sa.add(a_r1), *sa.add(a_r0 + 4), *sa.add(a_r1 + 4)];
                un4(|jn| {
                    let c0 = warp_n * 32 + (jn as u32) * 8;
                    let bc = (((c0 + group) * ST + k_sub) >> 1) as usize;
                    let bf = [*sb0.add(bc), *sb0.add(bc + 4)];
                    super::mma_m16n8k16_bf16(&mut acc0[im][jn], af, bf);
                    if mode == 0 {
                        let bg = [*sb1.add(bc), *sb1.add(bc + 4)];
                        super::mma_m16n8k16_bf16(&mut acc1[im][jn], af, bg);
                    }
                });
            });
        });
        _syncthreads();
        kt += 1;
    }
    un2(|im| {
        un4(|jn| {
            let gc0 = block_col + warp_n * 32 + (jn as u32) * 8;
            un4(|q| {
                let r = warp_m * 32 + (im as u32) * 16 + group + if q >= 2 { 8 } else { 0 };
                let col = gc0 + kbase + (q & 1) as u32;
                let pr = *arow.add(r as usize);
                if pr != u32::MAX && col < n_out {
                    let v0 = f32::from_bits(acc0[im][jn][q]);
                    let v = if mode == 0 { swiglu(v0, f32::from_bits(acc1[im][jn][q]), limit) } else { v0 };
                    *out.add(pr as usize * n_out as usize + col as usize) = v;
                }
            });
        });
    });
}

/// Dequantise a GGUF weight `[n_out, n_in]` of any supported type to bf16 (row-major), 8 elements per thread
/// (`n_in % 8 == 0`). Feeds the dense pipelined tensor-core GEMM for prefill. Launch: grid
/// `(ceil(n_in * n_out / 8 / 256))`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_dequant_bf16_f32(out: *mut u16, w: *const u8, n_in: u32, n_out: u32, ty: u32) {
    let i = (_block_idx_x() as usize * 256 + _thread_idx_x() as usize) * 8;
    let total = n_in as usize * n_out as usize;
    if i >= total {
        return;
    }
    let (row, col) = (i / n_in as usize, i % n_in as usize);
    let wrow = w.add(row * math::gguf_row_bytes(n_in as usize, ty));
    let g = group_w(wrow, col / 8, ty);
    let mut j = 0usize;
    while j < 8 {
        *out.add(i + j) = math::f32_to_bf16_bits(g[j]);
        j += 1;
    }
}

/// Small-batch f32 GEMV (the MoE router): `y[row, o] = w[o] . x[row]`, one warp per output, float4 loads
/// (`n_in % 4 == 0`). Launch: grid `(ceil(n_out / 8), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_gemv_f32_rows(y: *mut f32, w: *const f32, x: *const f32, n_in: u32, n_out: u32) {
    let row = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let o = _block_idx_x() as usize * 8 + (t >> 5);
    let lane = t & 31;
    if o >= n_out as usize {
        return;
    }
    let wr = w.add(o * n_in as usize);
    let xr = x.add(row * n_in as usize);
    let mut acc = [0.0f32; 2];
    let mut i = lane * 4;
    while i + 128 < n_in as usize {
        let a0 = *(wr.add(i) as *const [f32; 4]);
        let b0 = *(xr.add(i) as *const [f32; 4]);
        let a1 = *(wr.add(i + 128) as *const [f32; 4]);
        let b1 = *(xr.add(i + 128) as *const [f32; 4]);
        acc[0] += a0[0] * b0[0] + a0[1] * b0[1] + a0[2] * b0[2] + a0[3] * b0[3];
        acc[1] += a1[0] * b1[0] + a1[1] * b1[1] + a1[2] * b1[2] + a1[3] * b1[3];
        i += 256;
    }
    while i < n_in as usize {
        let a0 = *(wr.add(i) as *const [f32; 4]);
        let b0 = *(xr.add(i) as *const [f32; 4]);
        acc[0] += a0[0] * b0[0] + a0[1] * b0[1] + a0[2] * b0[2] + a0[3] * b0[3];
        i += 128;
    }
    let s = warp_sum(acc[0] + acc[1]);
    if lane == 0 {
        *y.add(row * n_out as usize + o) = s;
    }
}

/// Decode-time `mid[pair, i] = swiglu(gate_e[i] . x, up_e[i] . x)` against the `ActQ8` quantised `x` (IQ-type experts,
/// llama.cpp-style integer dot products). Launch: grid `(ceil(n_ff / 8), rows * top_k)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_moe_up_q8_f32(
    mid: *mut f32,
    act: *const u8,
    ids: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
    limit: f32,
) {
    let pair = _block_idx_y() as usize;
    let tok = pair / top_k as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let i = _block_idx_x() as usize * 8 + (t >> 5) as usize;
    if i >= n_ff as usize {
        return;
    }
    let e = *ids.add(pair) as usize;
    let a = act.add(tok * (n_in as usize / 32) * 40);
    let g =
        row_dot_q8((*gptrs.add(e) as *const u8).add(i * math::gguf_row_bytes(n_in as usize, tyg)), a, n_in, tyg, lane);
    let u =
        row_dot_q8((*uptrs.add(e) as *const u8).add(i * math::gguf_row_bytes(n_in as usize, tyu)), a, n_in, tyu, lane);
    if lane == 0 {
        *mid.add(pair * n_ff as usize + i) = swiglu(g, u, limit);
    }
}

/// Decode-time `pair_out[pair, r] = down_e[r] . mid[pair]` against the `ActQ8` quantised `mid` (one 40-byte block per
/// 32 elements, `n_in / 32` blocks per pair). Launch: grid `(ceil(h / 8), rows * top_k)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_moe_down_q8_f32(
    pair_out: *mut f32,
    act: *const u8,
    ids: *const u32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    let pair = _block_idx_y() as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r = _block_idx_x() as usize * 8 + (t >> 5) as usize;
    if r >= h as usize {
        return;
    }
    let e = *ids.add(pair) as usize;
    let row = (*dptrs.add(e) as *const u8).add(r * math::gguf_row_bytes(n_in as usize, ty));
    let v = row_dot_q8(row, act.add(pair * (n_in as usize / 32) * 40), n_in, ty, lane);
    if lane == 0 {
        *pair_out.add(pair * h as usize + r) = v;
    }
}
