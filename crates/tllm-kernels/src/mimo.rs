//! MiMo-V2 (`mimo2`) device kernels, written once as portable Rust (see [`crate::ink`] for the scheme): the same bodies
//! are compiled to PTX by `kernels/mimo_k.rs` and run on the host emulator by `tests/mimo_emul.rs`.
//!
//! Definitions follow llama.cpp `src/models/mimo2.cpp` and `build_attn` / `build_moe_ffn`:
//! * [`k_prep`]: split the fused `attn_qkv` row `[q (n_q x hd_k) | k (n_kv x hd_k) | v (n_kv x hd_v)]`, rotate q / k with
//!   partial NEOX RoPE and scatter K / V into the paged pools (`hd_k != hd_v`, one slot per token).
//! * [`k_attn`]: causal / sliding-window attention over the paged KV with a per-head sink logit (an extra softmax column
//!   with a zero value), one block per `(token, q head)`; decode and prefill share it (`tok_pos` / `tok_item`).
//! * [`k_route`]: sigmoid (or softmax) gating, top-k on `gate + bias`, unbiased normalised weights.
//! * [`k_gather_rows`] / [`k_scatter_add`]: expert-grouped prefill plumbing.

#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use crate::ink::dev::*;
use crate::math;

/// Keys per tile of [`k_attn`] (= its block size).
pub const ATTN_TILE: usize = 128;
/// Largest `hd_k` the attention kernel stages in shared memory.
pub const MAX_HD_K: usize = 256;
/// Largest routed-expert count of [`k_route`].
pub const MAX_ROUTE_EXPERTS: usize = 512;

#[inline(always)]
unsafe fn block_sum(red: *mut f32, v: f32) -> f32 {
    let t = tid();
    *red.add(t as usize) = v;
    sync();
    let mut step = bdim() >> 1;
    while step > 0 {
        if t < step {
            *red.add(t as usize) += *red.add((t + step) as usize);
        }
        sync();
        step >>= 1;
    }
    let r = *red;
    sync();
    r
}

#[inline(always)]
unsafe fn block_max(red: *mut f32, v: f32) -> f32 {
    let t = tid();
    *red.add(t as usize) = v;
    sync();
    let mut step = bdim() >> 1;
    while step > 0 {
        if t < step {
            let o = *red.add((t + step) as usize);
            if o > *red.add(t as usize) {
                *red.add(t as usize) = o;
            }
        }
        sync();
        step >>= 1;
    }
    let r = *red;
    sync();
    r
}

/// Fused-QKV split + partial NEOX RoPE + paged KV write. `qkv` rows are `n_q*hd_k + n_kv*hd_k + n_kv*hd_v` wide; `cos` /
/// `sin` are `[token][rope / 2]`. Writes `q_out [token, n_q, hd_k]` (rotated) and, at physical slot `slots[token]`, the
/// rotated K (`k_pool`, row width `n_kv*hd_k`) and V (`v_pool`, row width `n_kv*hd_v`). Launch: grid
/// `(tokens, n_q + 2 * n_kv)`, block 128.
#[inline(always)]
pub unsafe fn k_prep(
    q_out: *mut f32,
    k_pool: *mut u8,
    v_pool: *mut u8,
    qkv: *const f32,
    cos: *const f32,
    sin: *const f32,
    slots: *const u32,
    n_q: u32,
    n_kv: u32,
    hd_k: u32,
    hd_v: u32,
    rope: u32,
    kv_dtype: u32,
) {
    let tok = bid_x() as usize;
    let h = bid_y() as usize;
    let t = tid() as usize;
    let bd = bdim() as usize;
    let (nq, nkv, hdk, hdv, rope) = (n_q as usize, n_kv as usize, hd_k as usize, hd_v as usize, rope as usize);
    let half = rope / 2;
    let stride = nq * hdk + nkv * hdk + nkv * hdv;
    let row = qkv.add(tok * stride);
    let cs = cos.add(tok * half);
    let sn = sin.add(tok * half);
    if h >= nq + nkv {
        // V head: plain copy into the pool.
        let kvh = h - nq - nkv;
        let slot = *slots.add(tok) as usize;
        let src = row.add(nq * hdk + nkv * hdk + kvh * hdv);
        let base = slot * (nkv * hdv) + kvh * hdv;
        let mut d = t;
        while d < hdv {
            math::write_kv_elem(v_pool, base + d, *src.add(d), kv_dtype);
            d += bd;
        }
        return;
    }
    let is_q = h < nq;
    let src = if is_q { row.add(h * hdk) } else { row.add(nq * hdk + (h - nq) * hdk) };
    let slot = *slots.add(tok) as usize;
    let kbase = slot * (nkv * hdk) + if is_q { 0 } else { (h - nq) * hdk };
    let mut d = t;
    while d < hdk {
        if d < half {
            let (x0, x1) = (*src.add(d), *src.add(d + half));
            let (o0, o1) = math::rope_pair(x0, x1, *cs.add(d), *sn.add(d));
            if is_q {
                let dst = q_out.add((tok * nq + h) * hdk);
                *dst.add(d) = o0;
                *dst.add(d + half) = o1;
            } else {
                math::write_kv_elem(k_pool, kbase + d, o0, kv_dtype);
                math::write_kv_elem(k_pool, kbase + d + half, o1, kv_dtype);
            }
        } else if d >= rope {
            let v = *src.add(d);
            if is_q {
                *q_out.add((tok * nq + h) * hdk + d) = v;
            } else {
                math::write_kv_elem(k_pool, kbase + d, v, kv_dtype);
            }
        }
        d += bd;
    }
}

/// Attention with a per-head sink logit. `q [token, n_q, hd_k]`, `out [token, n_q, hd_v]`, `sinks [n_q]` (nullable: no
/// sink). `tok_item[token]` selects the block table row, `tok_pos[token]` the absolute position (keys `0..=pos`, or the
/// last `window` of them when `window > 0`). Launch: grid `(tokens, n_q)`, block 128 (`hd_v <= 256`, `hd_k <= 256`).
#[inline(always)]
pub unsafe fn k_attn(
    out: *mut f32,
    q: *const f32,
    sinks: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_tables: *const u32,
    tok_item: *const u32,
    tok_pos: *const u32,
    max_blocks: u32,
    block_size: u32,
    n_q: u32,
    n_kv: u32,
    hd_k: u32,
    hd_v: u32,
    window: u32,
    scale: f32,
    kv_dtype: u32,
) {
    let tok = bid_x() as usize;
    let qh = bid_y() as usize;
    let t = tid() as usize;
    let bd = bdim() as usize;
    let sm = smem();
    let ps = sm; // [bd] probabilities of the tile
    let red = sm.add(bd); // [bd]
    let qs = sm.add(2 * bd); // [hd_k]
    let (nq, hdk, hdv) = (n_q as usize, hd_k as usize, hd_v as usize);
    let item = *tok_item.add(tok) as usize;
    let pos = *tok_pos.add(tok) as usize;
    let gqa = if n_q / n_kv > 1 { (n_q / n_kv) as usize } else { 1 };
    let kvh = if qh / gqa < n_kv as usize { qh / gqa } else { n_kv as usize - 1 };
    let k_dim = n_kv as usize * hdk;
    let v_dim = n_kv as usize * hdv;
    let win = window as usize;
    let k_start = if win > 0 && pos + 1 > win { pos + 1 - win } else { 0 };
    let k_end = pos + 1;
    let bt = block_tables.add(item * max_blocks as usize);
    let bs = block_size as usize;

    let mut d = t;
    while d < hdk {
        *qs.add(d) = *q.add((tok * nq + qh) * hdk + d);
        d += bd;
    }
    sync();

    let mut m_run = -3.0e38f32;
    let mut l_run = 0.0f32;
    if !sinks.is_null() {
        m_run = *sinks.add(qh);
        l_run = 1.0;
    }
    let mut acc = [0.0f32; 2];
    let mut base = k_start;
    while base < k_end {
        let tile_n = if k_end - base < bd { k_end - base } else { bd };
        let j = base + t;
        let mut s = -3.0e38f32;
        if j < k_end {
            let slot = *bt.add(j / bs) as usize * bs + j % bs;
            let kb = slot * k_dim + kvh * hdk;
            let mut dot = 0.0f32;
            for dd in 0..hdk {
                dot += *qs.add(dd) * math::read_kv_elem(k_pool, kb + dd, kv_dtype);
            }
            s = dot * scale;
        }
        let tmax = block_max(red, s);
        let m_new = if tmax > m_run { tmax } else { m_run };
        let corr = math::expf(m_run - m_new);
        let p = if j < k_end { math::expf(s - m_new) } else { 0.0 };
        *ps.add(t) = p;
        let tsum = block_sum(red, p);
        l_run = l_run * corr + tsum;
        m_run = m_new;
        for i in 0..2usize {
            let dd = t + i * bd;
            if dd < hdv {
                let mut a = acc[i] * corr;
                for jj in 0..tile_n {
                    let jp = base + jj;
                    let slot = *bt.add(jp / bs) as usize * bs + jp % bs;
                    a += *ps.add(jj) * math::read_kv_elem(v_pool, slot * v_dim + kvh * hdv + dd, kv_dtype);
                }
                acc[i] = a;
            }
        }
        sync();
        base += bd;
    }
    let inv = 1.0 / if l_run > 1e-30 { l_run } else { 1e-30 };
    for i in 0..2usize {
        let dd = t + i * bd;
        if dd < hdv {
            *out.add((tok * nq + qh) * hdv + dd) = acc[i] * inv;
        }
    }
}

/// MoE router: gate = `sigmoid(logit)` (`sigmoid != 0`) or `softmax(logits)`, top-`top_k` of `gate + bias[e]` (ties ->
/// lowest index), weights = unbiased gates, divided by their sum (clamped to the f16 minimum) when `norm != 0`, times
/// `scale`. Writes `ids [row, top_k]` / `wts [row, top_k]` in selection order. Launch: grid `(rows)`, block 256
/// (`n_exp <= 512`, `top_k <= 16`).
#[inline(always)]
pub unsafe fn k_route(
    ids: *mut u32,
    wts: *mut f32,
    logits: *const f32,
    bias: *const f32,
    n_exp: u32,
    top_k: u32,
    sigmoid: u32,
    norm: u32,
    scale: f32,
) {
    let row = bid_x() as usize;
    let t = tid() as usize;
    let bd = bdim() as usize;
    let sm = smem();
    let red = sm; // [bd]
    let gate = sm.add(bd); // [n_exp]
    let sel = sm.add(bd + n_exp as usize); // [n_exp]
    let ne = n_exp as usize;
    let lg = logits.add(row * ne);
    let (mut mx, mut sum) = (0.0f32, 1.0f32);
    if sigmoid == 0 {
        let mut local = f32::NEG_INFINITY;
        let mut e = t;
        while e < ne {
            let l = *lg.add(e);
            if l > local {
                local = l;
            }
            e += bd;
        }
        mx = block_max(red, local);
        let mut ls = 0.0f32;
        e = t;
        while e < ne {
            ls += math::expf(*lg.add(e) - mx);
            e += bd;
        }
        sum = block_sum(red, ls);
    }
    let mut e = t;
    while e < ne {
        let g = if sigmoid != 0 { 1.0 / (1.0 + math::expf(-*lg.add(e))) } else { math::expf(*lg.add(e) - mx) / sum };
        *gate.add(e) = g;
        *sel.add(e) = g + if bias.is_null() { 0.0 } else { *bias.add(e) };
        e += bd;
    }
    sync();
    let mut k = 0usize;
    while k < top_k as usize {
        let mut best = f32::NEG_INFINITY;
        let mut e = t;
        while e < ne {
            let v = *sel.add(e);
            if v > best {
                best = v;
            }
            e += bd;
        }
        let bmax = block_max(red, best);
        let mut cand = 1.0e9f32;
        e = t;
        while e < ne {
            if *sel.add(e) == bmax {
                cand = e as f32;
                break;
            }
            e += bd;
        }
        let idx = (-block_max(red, -cand)) as usize;
        if t == 0 {
            *ids.add(row * top_k as usize + k) = idx as u32;
            *wts.add(row * top_k as usize + k) = *gate.add(idx);
            *sel.add(idx) = f32::NEG_INFINITY;
        }
        sync();
        k += 1;
    }
    if t == 0 {
        let mut total = 0.0f32;
        for i in 0..top_k as usize {
            total += *wts.add(row * top_k as usize + i);
        }
        let denom = if norm != 0 {
            if total > 6.103_515_6e-5 {
                total
            } else {
                6.103_515_6e-5
            }
        } else {
            1.0
        };
        for i in 0..top_k as usize {
            let w = wts.add(row * top_k as usize + i);
            *w = *w / denom * scale;
        }
    }
}

/// `dst[r, :] = src[idx[r], :]` for `r < n`. Launch: grid `(n)`, block 128.
#[inline(always)]
pub unsafe fn k_gather_rows(dst: *mut f32, src: *const f32, idx: *const u32, dim: u32) {
    let r = bid_x() as usize;
    let s = *idx.add(r) as usize;
    let mut d = tid() as usize;
    while d < dim as usize {
        *dst.add(r * dim as usize + d) = *src.add(s * dim as usize + d);
        d += bdim() as usize;
    }
}

/// `dst[idx[r], :] += w[r] * src[r, :]` (the `idx` of one launch are distinct). Launch: grid `(n)`, block 128.
#[inline(always)]
pub unsafe fn k_scatter_add(dst: *mut f32, src: *const f32, idx: *const u32, w: *const f32, dim: u32) {
    let r = bid_x() as usize;
    let s = *idx.add(r) as usize;
    let wv = *w.add(r);
    let mut d = tid() as usize;
    while d < dim as usize {
        *dst.add(s * dim as usize + d) += wv * *src.add(r * dim as usize + d);
        d += bdim() as usize;
    }
}
