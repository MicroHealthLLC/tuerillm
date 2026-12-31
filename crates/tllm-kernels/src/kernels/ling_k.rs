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

/// KDA delta-rule scan for every segment, fused with the per-head RMS norm and the `sigmoid(g_a)` output gate. One
/// block (16 warps) per `(head, segment)`: warp `w` owns the state rows `8 w .. 8 w + 8`, lane `l` the key columns
/// `4 l .. 4 l + 4` of each (state row = `[128 (k)]` contiguous). `qkv [rows, 3 di]` is the conv output, `f` the
/// `f_a` projection (`ldf`), `g` the `g_a` projection (`ldg`), `bt [rows, nh]` the beta logits. Launch: grid
/// `(nh, nseg)`, block 512.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_kda_scan_f32(
    out: *mut f32,
    qkv: *const f32,
    f: *const f32,
    g: *const f32,
    bt: *const f32,
    a: *const f32,
    dt: *const f32,
    onorm: *const f32,
    st: *const u64,
    seg_row0: *const u32,
    seg_len: *const u32,
    nh: u32,
    ldf: u32,
    ldg: u32,
    lower_bound: f32,
    eps: f32,
) {
    let sm = smem_f32();
    let red = sm;
    let qn = sm.add(32);
    let kn = sm.add(160);
    let ys = sm.add(288);
    let h = _block_idx_x() as usize;
    let seg = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = (t & 31) as u32;
    let warp = t >> 5;
    let di = nh as usize * 128;
    let state = *st.add(seg) as *mut f32;
    let mut s = [[0.0f32; 4]; 8];
    un8(|r| {
        let p = state.add((h * 128 + warp * 8 + r) * 128 + lane as usize * 4);
        s[r] = *(p as *const [f32; 4]);
    });
    let r0 = *seg_row0.add(seg) as usize;
    let n = *seg_len.add(seg) as usize;
    let ah = *a.add(h);
    let mut tk = 0usize;
    while tk < n {
        let row = r0 + tk;
        let base = qkv.add(row * 3 * di);
        let qv = if t < 128 { *base.add(h * 128 + t) } else { 0.0 };
        let kv_ = if t < 128 { *base.add(di + h * 128 + t) } else { 0.0 };
        let sq = block_sum(qv * qv, red);
        let sk = block_sum(kv_ * kv_, red);
        let qs = inv_sqrt(sq + eps) * inv_sqrt(128.0);
        let ks = inv_sqrt(sk + eps);
        if t < 128 {
            *qn.add(t) = qv * qs;
            *kn.add(t) = kv_ * ks;
        }
        _syncthreads();
        let beta = math::sigmoid_one(*bt.add(row * nh as usize + h));
        let fb = f.add(row * ldf as usize + h * 128 + lane as usize * 4);
        let dtb = dt.add(h * 128 + lane as usize * 4);
        let mut dec = [0.0f32; 4];
        let mut j = 0;
        while j < 4 {
            dec[j] = math::expf(lower_bound * math::sigmoid_one((*fb.add(j) + *dtb.add(j)) * ah));
            j += 1;
        }
        let q4 = *(qn.add(lane as usize * 4) as *const [f32; 4]);
        let k4 = *(kn.add(lane as usize * 4) as *const [f32; 4]);
        un8(|r| {
            let vi = warp * 8 + r;
            s[r][0] *= dec[0];
            s[r][1] *= dec[1];
            s[r][2] *= dec[2];
            s[r][3] *= dec[3];
            let kvd = warp_sum(s[r][0] * k4[0] + s[r][1] * k4[1] + s[r][2] * k4[2] + s[r][3] * k4[3]);
            let delta = (*base.add(2 * di + h * 128 + vi) - kvd) * beta;
            let mut o = 0.0f32;
            let mut jj = 0;
            while jj < 4 {
                s[r][jj] += delta * k4[jj];
                o += s[r][jj] * q4[jj];
                jj += 1;
            }
            let o = warp_sum(o);
            if lane == 0 {
                *ys.add(vi) = o;
            }
        });
        _syncthreads();
        let yv = if t < 128 { *ys.add(t) } else { 0.0 };
        let ss = block_sum(yv * yv, red);
        if t < 128 {
            let inv = inv_sqrt(ss / 128.0 + eps);
            let gg = *g.add(row * ldg as usize + h * 128 + t);
            *out.add(row * di + h * 128 + t) = yv * inv * *onorm.add(t) * math::sigmoid_one(gg);
        }
        _syncthreads();
        tk += 1;
    }
    un8(|r| {
        let p = state.add((h * 128 + warp * 8 + r) * 128 + lane as usize * 4);
        *(p as *mut [f32; 4]) = s[r];
    });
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
    let sm = smem_f32();
    let row = _block_idx_x() as usize;
    let lane = _thread_idx_x() as u32;
    let nj = (n_exp / 32) as usize;
    let lg = logits.add(row * n_exp as usize);
    let mut p = [0.0f32; 16];
    let mut rk = [0.0f32; 16];
    let mut j = 0;
    while j < nj {
        let e = lane as usize + 32 * j;
        p[j] = math::sigmoid_one(*lg.add(e));
        rk[j] = p[j] + *bias.add(e);
        j += 1;
    }
    let per = (n_exp / groups) as usize;
    // group scores (sum of two best ranks), published through shared memory
    let gs = sm;
    let mut g = 0usize;
    while g < groups as usize {
        let mut b1 = f32::NEG_INFINITY;
        let mut b1i = 0xffff_ffffu32;
        j = 0;
        while j < nj {
            let e = lane as usize + 32 * j;
            if e / per == g && (rk[j] > b1) {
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
            if e / per == g && e as u32 != i1 && rk[j] > b2 {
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
        let e = lane as usize + 32 * j;
        if (keep_mask >> (e / per)) & 1 == 0 {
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
unsafe fn row_dot(row: *const u8, x: *const f32, n_in: u32, ty: u32, lane: u32) -> f32 {
    let mut acc = 0.0f32;
    let mut e = lane;
    while e < n_in {
        acc += *x.add(e as usize) * math::dequant_gguf_elem(row, e as usize, ty);
        e += 32;
    }
    warp_sum(acc)
}

/// llama.cpp clamped SwiGLU (`limit > 0`): `min(silu(gate), limit) * clamp(up, -limit, limit)`; plain SwiGLU otherwise.
#[inline(always)]
fn swiglu(gate: f32, up: f32, limit: f32) -> f32 {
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
    let g =
        row_dot((*gptrs.add(e) as *const u8).add(i * math::gguf_row_bytes(n_in as usize, tyg)), xr, n_in, tyg, lane);
    let u =
        row_dot((*uptrs.add(e) as *const u8).add(i * math::gguf_row_bytes(n_in as usize, tyu)), xr, n_in, tyu, lane);
    if lane == 0 {
        *mid.add(pair * n_ff as usize + i) = swiglu(g, u, limit);
    }
}

/// `out[row, r] = sum_k w_k * (down_e_k[r] . mid[row, k])`. Launch: grid `(ceil(h / 8), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ling_moe_down_f32(
    out: *mut f32,
    mid: *const f32,
    ids: *const u32,
    wts: *const f32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    top_k: u32,
    ty: u32,
) {
    let tok = _block_idx_y() as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r = _block_idx_x() as usize * 8 + (t >> 5) as usize;
    if r >= h as usize {
        return;
    }
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let mut total = 0.0f32;
    let mut k = 0usize;
    while k < top_k as usize {
        let pair = tok * top_k as usize + k;
        let e = *ids.add(pair) as usize;
        let row = (*dptrs.add(e) as *const u8).add(r * rb);
        total += row_dot(row, mid.add(pair * n_in as usize), n_in, ty, lane) * *wts.add(pair);
        k += 1;
    }
    if lane == 0 {
        *out.add(tok * h as usize + r) = total;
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
