//! DeepSeek-V4.1-Flash (`deepseek41`) server kernels (`dsv4_*`).
//!
//! Everything the architecture adds on top of the shared quant-matmul / MoE kernels:
//!
//! * hyper-connections (4 streams): `dsv4_hc_split_f32` (sigmoid pre / post + Sinkhorn-normalised 4x4 comb),
//!   `dsv4_hc_pre_f32` (collapse the streams), `dsv4_hc_post_f32` (write back with post / comb mixing);
//! * un-normalised RoPE on a vector slice with host-built cos / sin rows (`dsv4_rope_f32`, YaRN or plain);
//! * the KV compressor (`dsv4_comp_pool_f32`: softmax-pooled block + RMS norm, `dsv4_comp_write_f32`), the per-position
//!   cache writer (`dsv4_cache_store_f32`);
//! * the lightning indexer (`dsv4_idx_score_f32` + exact radix-free top-k `dsv4_topk_f32`);
//! * MQA attention with a sliding window, selected compressed rows and attention sinks (`dsv4_attn_f32`), writing the
//!   head outputs de-rotated in the `[group][row][heads_per_group * head_dim]` layout of the grouped output projection;
//! * the sqrt-softplus MoE router (`dsv4_route_f32`) and the Engram gate (`dsv4_engram_apply_f32`).
//!
//! Semantics mirror the CPU reference `tllm-wgpu/src/cpu/deepseek41.rs` (llama.cpp `deepseek41.cpp`).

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
unsafe fn warp_sum(mut v: f32) -> f32 {
    v += shfl_xor(v, 16);
    v += shfl_xor(v, 8);
    v += shfl_xor(v, 4);
    v += shfl_xor(v, 2);
    v += shfl_xor(v, 1);
    v
}

/// Block-wide sum through `red` (>= 32 floats); every thread gets the total.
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

/// Block-wide max through `red` (>= 32 floats); every thread gets the result.
#[inline(always)]
unsafe fn block_max(v: f32, red: *mut f32) -> f32 {
    let t = _thread_idx_x() as u32;
    let nw = (_block_dim_x() as u32 + 31) >> 5;
    let mut w = v;
    let mut o = 16;
    while o > 0 {
        let x = shfl_xor(w, o);
        if x > w {
            w = x;
        }
        o >>= 1;
    }
    _syncthreads();
    if t & 31 == 0 {
        *red.add((t >> 5) as usize) = w;
    }
    _syncthreads();
    let mut m = f32::NEG_INFINITY;
    let mut i = 0;
    while i < nw {
        let x = *red.add(i as usize);
        if x > m {
            m = x;
        }
        i += 1;
    }
    m
}

#[inline(always)]
fn inv_sqrt(x: f32) -> f32 {
    1.0 / math::sqrtf(x)
}

// ------------------------------------------------------------------------------------------------
// Hyper-connections
// ------------------------------------------------------------------------------------------------

/// `out[row] = x[row] * rsqrt(mean(x^2) + eps)` (unit-weight RMS norm). Launch: grid `(rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_rms_nw_f32(out: *mut f32, x: *const f32, dim: u32, eps: f32) {
    let red = smem_f32();
    let row = _block_idx_x() as usize;
    let xr = x.add(row * dim as usize);
    let mut ss = 0.0f32;
    let mut d = _thread_idx_x() as usize;
    while d < dim as usize {
        let v = *xr.add(d);
        ss += v * v;
        d += _block_dim_x() as usize;
    }
    let tot = block_sum(ss, red);
    let inv = inv_sqrt(tot / dim as f32 + eps);
    d = _thread_idx_x() as usize;
    while d < dim as usize {
        *out.add(row * dim as usize + d) = *xr.add(d) * inv;
        d += _block_dim_x() as usize;
    }
}

/// Per row: `mix[row] = pre[4] | post[4] | comb[16]` from the 24 raw mixes (`hcw = base[24] | scale[3]`), `comb` is
/// Sinkhorn-normalised (`comb[dst + 4 src]`). One thread per row. Launch: grid `(ceil(rows / 64))`, block 64.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_hc_split_f32(
    mix: *mut f32,
    raw: *const f32,
    hcw: *const f32,
    rows: u32,
    iters: u32,
    eps: f32,
) {
    let row = _block_idx_x() as usize * 64 + _thread_idx_x() as usize;
    if row >= rows as usize {
        return;
    }
    let m = raw.add(row * 24);
    let base = hcw;
    let sc0 = *hcw.add(24);
    let sc1 = *hcw.add(25);
    let sc2 = *hcw.add(26);
    let o = mix.add(row * 24);
    let mut i = 0usize;
    while i < 4 {
        *o.add(i) = math::sigmoid_one(*m.add(i) * sc0 + *base.add(i)) + eps;
        *o.add(4 + i) = 2.0 * math::sigmoid_one(*m.add(4 + i) * sc1 + *base.add(4 + i));
        i += 1;
    }
    let mut c = [0.0f32; 16];
    i = 0;
    while i < 16 {
        c[i] = *m.add(8 + i) * sc2 + *base.add(8 + i);
        i += 1;
    }
    // softmax over dst for each src
    let mut s = 0usize;
    while s < 4 {
        let mut mx = c[s * 4];
        let mut d = 1;
        while d < 4 {
            if c[s * 4 + d] > mx {
                mx = c[s * 4 + d];
            }
            d += 1;
        }
        let mut sum = 0.0f32;
        d = 0;
        while d < 4 {
            let e = math::expf(c[s * 4 + d] - mx);
            c[s * 4 + d] = e;
            sum += e;
            d += 1;
        }
        d = 0;
        while d < 4 {
            c[s * 4 + d] = c[s * 4 + d] / sum + eps;
            d += 1;
        }
        s += 1;
    }
    let mut it = 0u32;
    while it < iters {
        if it > 0 {
            // normalise over dst per src
            s = 0;
            while s < 4 {
                let mut sum = eps;
                let mut d = 0;
                while d < 4 {
                    sum += c[d + 4 * s];
                    d += 1;
                }
                d = 0;
                while d < 4 {
                    c[d + 4 * s] /= sum;
                    d += 1;
                }
                s += 1;
            }
        }
        // normalise over src per dst
        let mut d = 0usize;
        while d < 4 {
            let mut sum = eps;
            s = 0;
            while s < 4 {
                sum += c[d + 4 * s];
                s += 1;
            }
            s = 0;
            while s < 4 {
                c[d + 4 * s] /= sum;
                s += 1;
            }
            d += 1;
        }
        it += 1;
    }
    i = 0;
    while i < 16 {
        *o.add(8 + i) = c[i];
        i += 1;
    }
}

/// `out[t, d] = sum_s pre[t, s] * res[t, s, d]` (`mix == null`: stream 0 only). `res` / `mix` start at row `row0`.
/// Launch: grid `(ceil(n / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_hc_pre_f32(out: *mut f32, res: *const f32, mix: *const f32, n: u32, row0: u32) {
    let d = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    let t = _block_idx_y() as usize;
    if d >= n as usize {
        return;
    }
    let r = row0 as usize + t;
    let rb = res.add(r * 4 * n as usize);
    let v = if mix.is_null() {
        *rb.add(d)
    } else {
        let p = mix.add(r * 24);
        let mut acc = 0.0f32;
        let mut s = 0usize;
        while s < 4 {
            acc += *p.add(s) * *rb.add(s * n as usize + d);
            s += 1;
        }
        acc
    };
    *out.add(t * n as usize + d) = v;
}

/// `out[t, dst, d] = post[dst] * x[t, d] + sum_src comb[dst + 4 src] * residual[t, src, d]`.
/// Launch: grid `(ceil(n / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_hc_post_f32(
    out: *mut f32,
    x: *const f32,
    residual: *const f32,
    mix: *const f32,
    n: u32,
) {
    let d = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    let t = _block_idx_y() as usize;
    if d >= n as usize {
        return;
    }
    let nn = n as usize;
    let p = mix.add(t * 24);
    let xv = *x.add(t * nn + d);
    let rb = residual.add(t * 4 * nn);
    let mut dst = 0usize;
    while dst < 4 {
        let mut acc = xv * *p.add(4 + dst);
        let mut src = 0usize;
        while src < 4 {
            acc += *rb.add(src * nn + d) * *p.add(8 + dst + 4 * src);
            src += 1;
        }
        *out.add((t * 4 + dst) * nn + d) = acc;
        dst += 1;
    }
}

/// `res[t, s, :] = x[t, :]` for the four streams. Launch: grid `(ceil(n / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_embed_expand_f32(res: *mut f32, x: *const f32, n: u32) {
    let d = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    let t = _block_idx_y() as usize;
    if d >= n as usize {
        return;
    }
    let v = *x.add(t * n as usize + d);
    let mut s = 0usize;
    while s < 4 {
        *res.add((t * 4 + s) * n as usize + d) = v;
        s += 1;
    }
}

/// Engram gate: per `(row, stream)` `key = rms(kv[s])`, `xs = rms(res[s])`,
/// `dot = sum(xs * key * gate[s]) / sqrt(n)`, `g = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))`,
/// `res[s] += kv[hc] * g`. `kv` rows are `(4 + 1) * n` floats. Launch: grid `(rows, 4)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_engram_apply_f32(
    res: *mut f32,
    kv: *const f32,
    gate: *const f32,
    n: u32,
    eps: f32,
) {
    let red = smem_f32();
    let t = _block_idx_x() as usize;
    let s = _block_idx_y() as usize;
    let nn = n as usize;
    let kvr = kv.add(t * 5 * nn);
    let key = kvr.add(s * nn);
    let value = kvr.add(4 * nn);
    let xs = res.add((t * 4 + s) * nn);
    let g = gate.add(s * nn);
    let mut sk = 0.0f32;
    let mut sx = 0.0f32;
    let mut d = _thread_idx_x() as usize;
    while d < nn {
        let k = *key.add(d);
        let x = *xs.add(d);
        sk += k * k;
        sx += x * x;
        d += 256;
    }
    let tk = block_sum(sk, red);
    let tx = block_sum(sx, red);
    let ik = inv_sqrt(tk / n as f32 + eps);
    let ix = inv_sqrt(tx / n as f32 + eps);
    let mut dot = 0.0f32;
    d = _thread_idx_x() as usize;
    while d < nn {
        dot += (*xs.add(d) * ix) * (*key.add(d) * ik) * *g.add(d);
        d += 256;
    }
    let dot = block_sum(dot, red) / math::sqrtf(n as f32);
    let a = if dot < 0.0 { -dot } else { dot };
    let a = if a < 1e-6 { 1e-6 } else { a };
    let mag = math::sqrtf(a);
    let gt = math::sigmoid_one(if dot >= 0.0 { mag } else { -mag });
    d = _thread_idx_x() as usize;
    while d < nn {
        *xs.add(d) += *value.add(d) * gt;
        d += 256;
    }
}

// ------------------------------------------------------------------------------------------------
// RoPE, KV cache
// ------------------------------------------------------------------------------------------------

/// NORM-layout rotation of `x[(r * nvec + v) * stride + off + 2i ..]` by `(cos, sin)[r * half + i]` for
/// `r < rows, v < nvec, i < half` (the host passes `-sin` for the inverse rotation). One thread per pair.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_rope_f32(
    x: *mut f32,
    cos: *const f32,
    sin: *const f32,
    stride: u32,
    off: u32,
    nvec: u32,
    half: u32,
    total: u32,
) {
    let idx = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if idx >= total as usize {
        return;
    }
    let per = (nvec * half) as usize;
    let r = idx / per;
    let rem = idx % per;
    let v = rem / half as usize;
    let i = rem % half as usize;
    let p = x.add((r * nvec as usize + v) * stride as usize + off as usize + 2 * i);
    let c = *cos.add(r * half as usize + i);
    let s = *sin.add(r * half as usize + i);
    let (x0, x1) = (*p, *p.add(1));
    *p = x0 * c - x1 * s;
    *p.add(1) = x0 * s + x1 * c;
}

/// `cache[(start + t) * kvw + off ..][..width] = a[t, ..width]` (`a == null`: zeros). Launch: grid
/// `(ceil(width / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_cache_store_f32(
    cache: *mut f32,
    a: *const f32,
    kvw: u32,
    off: u32,
    width: u32,
    start: u32,
) {
    let d = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    let t = _block_idx_y() as usize;
    if d >= width as usize {
        return;
    }
    let v = if a.is_null() { 0.0 } else { *a.add(t * width as usize + d) };
    *cache.add((start as usize + t) * kvw as usize + off as usize + d) = v;
}

/// Compressor pooling of the blocks starting at `b0[b]`: `comp[d] = sum_r ckv[b0 + r][d] * softmax_r(csc[b0 + r][d])`
/// followed by `rms(comp) * norm`. Launch: grid `(nb)`, block 256; smem `hd + 32` floats.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_comp_pool_f32(
    compbuf: *mut f32,
    cache: *const f32,
    b0s: *const u32,
    kvw: u32,
    hd: u32,
    off_ckv: u32,
    off_csc: u32,
    ratio: u32,
    norm: *const f32,
    eps: f32,
) {
    let sm = smem_f32();
    let red = sm.add(hd as usize);
    let b = _block_idx_x() as usize;
    let b0 = *b0s.add(b) as usize;
    let mut ss = 0.0f32;
    let mut d = _thread_idx_x() as usize;
    while d < hd as usize {
        let mut mx = f32::NEG_INFINITY;
        let mut r = 0usize;
        while r < ratio as usize {
            let s = *cache.add((b0 + r) * kvw as usize + off_csc as usize + d);
            if s > mx {
                mx = s;
            }
            r += 1;
        }
        let mut den = 0.0f32;
        let mut num = 0.0f32;
        r = 0;
        while r < ratio as usize {
            let row = (b0 + r) * kvw as usize;
            let e = math::expf(*cache.add(row + off_csc as usize + d) - mx);
            den += e;
            num += *cache.add(row + off_ckv as usize + d) * e;
            r += 1;
        }
        let v = num / den;
        *sm.add(d) = v;
        ss += v * v;
        d += _block_dim_x() as usize;
    }
    let tot = block_sum(ss, red);
    let inv = inv_sqrt(tot / hd as f32 + eps);
    d = _thread_idx_x() as usize;
    while d < hd as usize {
        *compbuf.add(b * hd as usize + d) = *sm.add(d) * inv * *norm.add(d);
        d += _block_dim_x() as usize;
    }
}

/// Write the pooled (RoPE'd) block row and its indexer key into the first slot of the block. Launch: grid `(nb)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_comp_write_f32(
    cache: *mut f32,
    compbuf: *const f32,
    ik: *const f32,
    b0s: *const u32,
    kvw: u32,
    hd: u32,
    idx_dim: u32,
    off_comp: u32,
    off_ik: u32,
) {
    let b = _block_idx_x() as usize;
    let b0 = *b0s.add(b) as usize;
    let slot = cache.add(b0 * kvw as usize);
    let mut d = _thread_idx_x() as usize;
    while d < hd as usize {
        *slot.add(off_comp as usize + d) = *compbuf.add(b * hd as usize + d);
        d += 256;
    }
    d = _thread_idx_x() as usize;
    while d < idx_dim as usize {
        *slot.add(off_ik as usize + d) = *ik.add(b * idx_dim as usize + d);
        d += 256;
    }
}

// ------------------------------------------------------------------------------------------------
// Indexer
// ------------------------------------------------------------------------------------------------

/// `scores[t, j] = sum_h relu(iq[t, h] . ik[j]) * iw[t, h] * wscale` for `j < n_vis(t) = (start + t + 1) / ratio`.
/// `ik[j]` lives in the first slot of block `j` of the source cache. Launch: grid `(ceil(max_vis / 8), rows)`,
/// block `32 * ceil(idx_h / 32)` (thread `h` owns head `h`); smem `idx_d` floats.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_idx_score_f32(
    scores: *mut f32,
    iq: *const f32,
    iw: *const f32,
    cache: *const f32,
    sc_stride: u32,
    kvw: u32,
    off_ik: u32,
    ratio: u32,
    idx_h: u32,
    idx_d: u32,
    start: u32,
    wscale: f32,
) {
    let sm = smem_f32();
    let red = sm.add(idx_d as usize);
    let t = _block_idx_y() as usize;
    let h = _thread_idx_x() as usize;
    let nv = (start as usize + t + 1) / ratio as usize;
    let q = iq.add((t * idx_h as usize + h.min(idx_h as usize - 1)) * idx_d as usize);
    let w = if h < idx_h as usize { *iw.add(t * idx_h as usize + h) * wscale } else { 0.0 };
    let mut jj = 0usize;
    while jj < 8 {
        let j = _block_idx_x() as usize * 8 + jj;
        jj += 1;
        if j >= nv {
            break;
        }
        let ik = cache.add(j * ratio as usize * kvw as usize + off_ik as usize);
        _syncthreads();
        let mut d = _thread_idx_x() as usize;
        while d < idx_d as usize {
            *sm.add(d) = *ik.add(d);
            d += _block_dim_x() as usize;
        }
        _syncthreads();
        let mut dot = 0.0f32;
        if h < idx_h as usize {
            d = 0;
            while d < idx_d as usize {
                dot += *q.add(d) * *sm.add(d);
                d += 1;
            }
            if dot < 0.0 {
                dot = 0.0;
            }
            dot *= w;
        }
        let tot = block_sum(dot, red);
        if _thread_idx_x() == 0 {
            *scores.add(t * sc_stride as usize + j) = tot;
        }
    }
}

#[inline(always)]
fn sort_key(s: f32) -> u32 {
    let b = s.to_bits();
    if b >> 31 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// Exact top-`top_k` selection of `scores[t, 0..n_vis)` (all rows when `n_vis <= top_k`). `sel[t, ..cnt[t]]` holds the
/// chosen block indices (ties at the threshold resolve to the lowest index; the order is unspecified).
/// Launch: grid `(rows)`, block 1024; smem `2 * 1024 + 32` floats.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_topk_f32(
    sel: *mut u32,
    cnt: *mut u32,
    scores: *const f32,
    sc_stride: u32,
    sel_stride: u32,
    start: u32,
    ratio: u32,
    top_k: u32,
) {
    let sm = smem_f32();
    let cg = sm as *mut u32;
    let ce = sm.add(1024) as *mut u32;
    let red = sm.add(2048);
    let t = _block_idx_x() as usize;
    let tid = _thread_idx_x() as usize;
    let nv = (start as usize + t + 1) / ratio as usize;
    let sc = scores.add(t * sc_stride as usize);
    let out = sel.add(t * sel_stride as usize);
    if nv <= top_k as usize {
        let mut i = tid;
        while i < nv {
            *out.add(i) = i as u32;
            i += 1024;
        }
        if tid == 0 {
            *cnt.add(t) = nv as u32;
        }
        return;
    }
    // largest key T with count(key >= T) >= top_k
    let mut lo = 0u32;
    let mut hi = 0xffff_ffffu32;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1) + 1;
        let mut c = 0.0f32;
        let mut i = tid;
        while i < nv {
            if sort_key(*sc.add(i)) >= mid {
                c += 1.0;
            }
            i += 1024;
        }
        let tot = block_sum(c, red);
        if tot >= top_k as f32 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let thr = lo;
    let chunk = nv.div_ceil(1024);
    let (b, e) = (tid * chunk, ((tid + 1) * chunk).min(nv));
    let (mut a_n, mut e_n) = (0u32, 0u32);
    let mut i = b;
    while i < e {
        let k = sort_key(*sc.add(i));
        if k > thr {
            a_n += 1;
        } else if k == thr {
            e_n += 1;
        }
        i += 1;
    }
    *cg.add(tid) = a_n;
    *ce.add(tid) = e_n;
    _syncthreads();
    if tid == 0 {
        let (mut sa, mut se) = (0u32, 0u32);
        let mut j = 0usize;
        while j < 1024 {
            let a = *cg.add(j);
            let e2 = *ce.add(j);
            *cg.add(j) = sa;
            *ce.add(j) = se;
            sa += a;
            se += e2;
            j += 1;
        }
        *red = sa as f32;
        *cnt.add(t) = top_k;
    }
    _syncthreads();
    let total_gt = *red as u32;
    let need_eq = top_k - total_gt;
    let mut go = *cg.add(tid);
    let mut eo = *ce.add(tid);
    i = b;
    while i < e {
        let k = sort_key(*sc.add(i));
        if k > thr {
            *out.add(go as usize) = i as u32;
            go += 1;
        } else if k == thr {
            if eo < need_eq {
                *out.add((total_gt + eo) as usize) = i as u32;
            }
            eo += 1;
        }
        i += 1;
    }
}

// ------------------------------------------------------------------------------------------------
// Attention
// ------------------------------------------------------------------------------------------------

/// MQA attention (K = V, one shared row per key) over the sliding window of raw rows plus the selected compressed rows,
/// with one attention-sink logit per head. The de-rotated head outputs are written as `out[g, t, hh * hd + d]`
/// (`g = h / hpg`, `hh = h % hpg`): the input layout of group `g` of the grouped output projection.
/// `cos` / `sin` are the (non-negated) RoPE rows of the layer's table at the query positions.
/// Launch: grid `(n_head, rows)`, block 128; smem `hd + sc_cap + 32` floats with `sc_cap = window + sel_stride`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_attn_f32(
    out: *mut f32,
    q: *const f32,
    own: *const f32,
    src: *const f32,
    sel: *const u32,
    cnt: *const u32,
    sinks: *const f32,
    cos: *const f32,
    sin: *const f32,
    hd: u32,
    nh: u32,
    hpg: u32,
    rows: u32,
    kvw_own: u32,
    kvw_src: u32,
    off_comp: u32,
    ratio: u32,
    window: u32,
    start: u32,
    sel_stride: u32,
    rope_dim: u32,
    scale: f32,
) {
    let sm = smem_f32();
    let hdn = hd as usize;
    let sc = sm.add(hdn);
    let red = sc.add((window + sel_stride) as usize);
    let h = _block_idx_x() as usize;
    let t = _block_idx_y() as usize;
    let tid = _thread_idx_x() as usize;
    let w = tid >> 5;
    let lane = tid & 31;
    let p = start as usize + t;
    let lo = (p + 1).saturating_sub(window as usize);
    let nw = p + 1 - lo;
    let nc = if ratio > 0 { *cnt.add(t) as usize } else { 0 };
    let nk = nw + nc;
    let qh = q.add((t * nh as usize + h) * hdn);
    let mut d = tid;
    while d < hdn {
        *sm.add(d) = *qh.add(d);
        d += 128;
    }
    _syncthreads();
    let mut i = w;
    while i < nk {
        let kp = if i < nw {
            own.add((lo + i) * kvw_own as usize)
        } else {
            let blk = *sel.add(t * sel_stride as usize + (i - nw)) as usize;
            src.add(blk * ratio as usize * kvw_src as usize + off_comp as usize)
        };
        let mut a = 0.0f32;
        let mut dd = lane;
        while dd < hdn {
            a += *sm.add(dd) * *kp.add(dd);
            dd += 32;
        }
        let a = warp_sum(a);
        if lane == 0 {
            *sc.add(i) = a * scale;
        }
        i += 4;
    }
    _syncthreads();
    let sink = *sinks.add(h);
    let mut mx = sink;
    i = tid;
    while i < nk {
        let v = *sc.add(i);
        if v > mx {
            mx = v;
        }
        i += 128;
    }
    let mx = block_max(mx, red);
    let mut den = 0.0f32;
    i = tid;
    while i < nk {
        let e = math::expf(*sc.add(i) - mx);
        *sc.add(i) = e;
        den += e;
        i += 128;
    }
    let den = block_sum(den, red) + math::expf(sink - mx);
    // weighted sum of the key rows into smem (reusing the q slot: all scores are final)
    _syncthreads();
    d = tid;
    while d < hdn {
        let mut acc = 0.0f32;
        let mut k = 0usize;
        while k < nk {
            let kp = if k < nw {
                own.add((lo + k) * kvw_own as usize)
            } else {
                let blk = *sel.add(t * sel_stride as usize + (k - nw)) as usize;
                src.add(blk * ratio as usize * kvw_src as usize + off_comp as usize)
            };
            acc += *sc.add(k) * *kp.add(d);
            k += 1;
        }
        *sm.add(d) = acc / den;
        d += 128;
    }
    _syncthreads();
    // de-rotate the rope slice (inverse rotation: negated sine) and write out in group-major layout
    let nope = hdn - rope_dim as usize;
    let half = (rope_dim / 2) as usize;
    let g = h / hpg as usize;
    let hh = h % hpg as usize;
    let ob = out.add(((g * rows as usize + t) * hpg as usize + hh) * hdn);
    d = tid;
    while d < nope {
        *ob.add(d) = *sm.add(d);
        d += 128;
    }
    let mut pi = tid;
    while pi < half {
        let c = *cos.add(t * half + pi);
        let s = -*sin.add(t * half + pi);
        let (x0, x1) = (*sm.add(nope + 2 * pi), *sm.add(nope + 2 * pi + 1));
        *ob.add(nope + 2 * pi) = x0 * c - x1 * s;
        *ob.add(nope + 2 * pi + 1) = x0 * s + x1 * c;
        pi += 128;
    }
}

/// `oa[t, gi * o_lora + j] = y[t, j]`. Launch: grid `(ceil(o_lora / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_group_scatter_f32(oa: *mut f32, y: *const f32, gi: u32, g: u32, o_lora: u32) {
    let j = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    let t = _block_idx_y() as usize;
    if j >= o_lora as usize {
        return;
    }
    *oa.add(t * (g * o_lora) as usize + (gi * o_lora) as usize + j) = *y.add(t * o_lora as usize + j);
}

// ------------------------------------------------------------------------------------------------
// MoE routing
// ------------------------------------------------------------------------------------------------

/// `p = sqrt(softplus(logit))`, rank `p + bias`, the `top_k` best ranks (ties -> lower index) with weights `p`,
/// optionally renormalised, times `scale` (`scale == 0`: unscaled); weights of experts outside `[e_lo, e_hi)` are zeroed (EP). One warp per row. Launch: grid `(rows)`, block 32;
/// smem `2 * n_exp` floats (`n_exp <= 4096`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_route_f32(
    ids: *mut u32,
    wts: *mut f32,
    logits: *const f32,
    bias: *const f32,
    n_exp: u32,
    top_k: u32,
    norm: u32,
    scale: f32,
    e_lo: u32,
    e_hi: u32,
) {
    let sm = smem_f32();
    let pr = sm;
    let rk = sm.add(n_exp as usize);
    let row = _block_idx_x() as usize;
    let lane = _thread_idx_x() as usize;
    let lg = logits.add(row * n_exp as usize);
    let mut e = lane;
    while e < n_exp as usize {
        let x = *lg.add(e);
        let sp = math::softplus_one(x);
        let p = math::sqrtf(sp);
        *pr.add(e) = p;
        *rk.add(e) = p + *bias.add(e);
        e += 32;
    }
    core::arch::asm!("bar.warp.sync 0xffffffff;");
    let mut tot = 0.0f32;
    let mut k = 0u32;
    while k < top_k {
        let mut best = f32::NEG_INFINITY;
        let mut bi = 0xffff_ffffu32;
        e = lane;
        while e < n_exp as usize {
            let r = *rk.add(e);
            if r > best {
                best = r;
                bi = e as u32;
            }
            e += 32;
        }
        // warp argmax (ties -> lower index)
        let mut o = 16u32;
        while o > 0 {
            let ob = shfl_xor(best, o);
            let oi = shfl_xor(f32::from_bits(bi), o).to_bits();
            if ob > best || (ob == best && oi < bi) {
                best = ob;
                bi = oi;
            }
            o >>= 1;
        }
        let w = *pr.add(bi as usize);
        if lane == 0 {
            *ids.add(row * top_k as usize + k as usize) = bi;
            *wts.add(row * top_k as usize + k as usize) = w;
            *rk.add(bi as usize) = f32::NEG_INFINITY;
        }
        core::arch::asm!("bar.warp.sync 0xffffffff;");
        tot += w;
        k += 1;
    }
    if lane == 0 {
        let tot = if tot < 1e-12 { 1e-12 } else { tot };
        let mut k = 0usize;
        while k < top_k as usize {
            let mut w = *wts.add(row * top_k as usize + k);
            if norm != 0 {
                w /= tot;
            }
            if scale != 0.0 {
                w *= scale;
            }
            // expert parallelism: experts owned by another GPU contribute nothing here (summed by the all-reduce)
            let e = *ids.add(row * top_k as usize + k);
            if e < e_lo || e >= e_hi {
                w = 0.0;
            }
            *wts.add(row * top_k as usize + k) = w;
            k += 1;
        }
    }
}

/// Zero the rows of `x[n_rows, dim]` whose `keep[row] == 0` (Engram rows owned by another GPU). Launch: grid
/// `(ceil(dim / 256), n_rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dsv4_mask_rows_f32(x: *mut f32, keep: *const u32, dim: u32) {
    let d = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    let r = _block_idx_y() as usize;
    if d < dim as usize && *keep.add(r) == 0 {
        *x.add(r * dim as usize + d) = 0.0;
    }
}
