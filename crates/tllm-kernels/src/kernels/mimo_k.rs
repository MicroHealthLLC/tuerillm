//! `extern "ptx-kernel"` entry points of the MiMo-V2 kernels (bodies: `crate::mimo`, host-emulated by
//! `tests/mimo_emul.rs`).

#![allow(clippy::too_many_arguments)]

use crate::mimo;
use core::arch::nvptx::*;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_prep_f32(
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
    mimo::k_prep(q_out, k_pool, v_pool, qkv, cos, sin, slots, n_q, n_kv, hd_k, hd_v, rope, kv_dtype)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_attn_f32(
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
    mimo::k_attn(
        out,
        q,
        sinks,
        k_pool,
        v_pool,
        block_tables,
        tok_item,
        tok_pos,
        max_blocks,
        block_size,
        n_q,
        n_kv,
        hd_k,
        hd_v,
        window,
        scale,
        kv_dtype,
    )
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_route_f32(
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
    mimo::k_route(ids, wts, logits, bias, n_exp, top_k, sigmoid, norm, scale)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_gather_rows_f32(dst: *mut f32, src: *const f32, idx: *const u32, dim: u32) {
    mimo::k_gather_rows(dst, src, idx, dim)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_scatter_add_f32(
    dst: *mut f32,
    src: *const f32,
    idx: *const u32,
    w: *const f32,
    dim: u32,
) {
    mimo::k_scatter_add(dst, src, idx, w, dim)
}

/// `out[i] = a[i] + s * b[i]` (residual add with the attention value scale folded in).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_scale_add_f32(out: *mut f32, a: *const f32, b: *const f32, s: f32, n: u32) {
    let i = (_block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32) as usize;
    if i < n as usize {
        *out.add(i) = *a.add(i) + s * *b.add(i);
    }
}

/// Tiled prefill attention for one run of consecutive tokens of one sequence (positions `pos0 + i`, `i < len`), with the
/// GQA group packed into the rows: a block owns 16 `(token, q head)` rows of one KV head, so every K / V tile is staged
/// once in shared memory (f32, bank-padded) and reused by all rows. Same math as [`k_attn`] (causal, optional sliding
/// window, per-head sink logit). `q` / `out` point at the run's first token; `block_table` at the sequence's row.
/// Requires `16 % (n_q / n_kv) == 0`, `hd_k <= 192`, `hd_v <= 128`, `hd_v % 4 == 0`.
/// Launch: grid `(ceil(len / (16 / gqa)), n_kv)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mimo_attn_tile_f32(
    out: *mut f32,
    q: *const f32,
    sinks: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_table: *const u32,
    pos0: u32,
    len: u32,
    block_size: u32,
    n_q: u32,
    n_kv: u32,
    hd_k: u32,
    hd_v: u32,
    window: u32,
    scale: f32,
    kv_dtype: u32,
) {
    const R: usize = 16;
    const QP: usize = 193;
    let p: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 tllm_mimo_attn_tile[36864];",
        "cvta.shared.u64 {0}, tllm_mimo_attn_tile;",
        out(reg64) p,
    );
    let sm = p as *mut f32;
    let qs = sm; // [16][QP]
    let ks = sm.add(R * QP); // [16][QP]
    let vs = sm.add(2 * R * QP); // [16][128]
    let ss = vs.add(R * 128); // [16][17]
    let mrow = ss.add(R * 17); // [16]
    let lrow = mrow.add(R); // [16]
    let crow = lrow.add(R); // [16]

    let t = _thread_idx_x() as usize;
    let kvh = _block_idx_y() as usize;
    let (nq, hdk, hdv) = (n_q as usize, hd_k as usize, hd_v as usize);
    let g = (n_q / n_kv) as usize;
    let tq = R / g;
    let bs = block_size as usize;
    let win = window as usize;
    let ti0 = _block_idx_x() as usize * tq;
    let ti_last = (if ti0 + tq < len as usize { ti0 + tq } else { len as usize }) - 1;
    let pos_lo = pos0 as usize + ti0;
    let k_hi = pos0 as usize + ti_last + 1;
    let k_lo = if win > 0 && pos_lo + 1 > win { pos_lo + 1 - win } else { 0 };
    let k_dim = n_kv as usize * hdk;
    let v_dim = n_kv as usize * hdv;

    // Q rows.
    let mut idx = t;
    while idx < R * hdk {
        let r = idx / hdk;
        let d = idx % hdk;
        let ti = ti0 + r / g;
        let qh = kvh * g + r % g;
        *qs.add(r * QP + d) = if ti < len as usize { *q.add((ti * nq + qh) * hdk + d) } else { 0.0 };
        idx += 256;
    }
    if t < R {
        let qh = kvh * g + t % g;
        if sinks.is_null() {
            *mrow.add(t) = -3.0e38;
            *lrow.add(t) = 0.0;
        } else {
            *mrow.add(t) = *sinks.add(qh);
            *lrow.add(t) = 1.0;
        }
    }
    let mut acc = [[0.0f32; 4]; 2];
    let rg = t >> 5; // rows 2*rg, 2*rg + 1
    let dx = t & 31;
    let kj = t & 15; // key of the score phase
    let kr = t >> 4; // row of the score phase
    _syncthreads();

    let mut base = k_lo;
    while base < k_hi {
        // K / V tiles (f32, 16 keys).
        let mut i = t;
        while i < 16 * hdk {
            let j = i / hdk;
            let d = i % hdk;
            let key = base + j;
            let v = if key < k_hi {
                let slot = *block_table.add(key / bs) as usize * bs + key % bs;
                crate::math::read_kv_elem(k_pool, slot * k_dim + kvh * hdk + d, kv_dtype)
            } else {
                0.0
            };
            *ks.add(j * QP + d) = v;
            i += 256;
        }
        let mut i = t;
        while i < 16 * hdv {
            let j = i / hdv;
            let d = i % hdv;
            let key = base + j;
            let v = if key < k_hi {
                let slot = *block_table.add(key / bs) as usize * bs + key % bs;
                crate::math::read_kv_elem(v_pool, slot * v_dim + kvh * hdv + d, kv_dtype)
            } else {
                0.0
            };
            *vs.add(j * 128 + d) = v;
            i += 256;
        }
        _syncthreads();
        // Scores: row `kr`, key `kj`.
        {
            let qrow = qs.add(kr * QP);
            let krow = ks.add(kj * QP);
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut d = 0usize;
            while d + 1 < hdk {
                s0 += *qrow.add(d) * *krow.add(d);
                s1 += *qrow.add(d + 1) * *krow.add(d + 1);
                d += 2;
            }
            if d < hdk {
                s0 += *qrow.add(d) * *krow.add(d);
            }
            let key = base + kj;
            let ti = ti0 + kr / g;
            let pos_r = pos0 as usize + ti;
            let ok = ti < len as usize && key <= pos_r && (win == 0 || key + win > pos_r) && key < k_hi;
            *ss.add(kr * 17 + kj) = if ok { (s0 + s1) * scale } else { -3.0e38 };
        }
        _syncthreads();
        // Online softmax statistics, one thread per row.
        if t < R {
            let row = ss.add(t * 17);
            let mut mx = *mrow.add(t);
            let m_old = mx;
            let mut j = 0usize;
            while j < 16 {
                let s = *row.add(j);
                if s > mx {
                    mx = s;
                }
                j += 1;
            }
            let corr = crate::math::expf(m_old - mx);
            let mut sum = 0.0f32;
            j = 0;
            while j < 16 {
                let s = *row.add(j);
                let pj = if s > -1.0e38 { crate::math::expf(s - mx) } else { 0.0 };
                *row.add(j) = pj;
                sum += pj;
                j += 1;
            }
            *lrow.add(t) = *lrow.add(t) * corr + sum;
            *mrow.add(t) = mx;
            *crow.add(t) = corr;
        }
        _syncthreads();
        // O += P V.
        if dx * 4 < hdv {
            let mut ri = 0usize;
            while ri < 2 {
                let r = rg * 2 + ri;
                let c = *crow.add(r);
                let mut a = [acc[ri][0] * c, acc[ri][1] * c, acc[ri][2] * c, acc[ri][3] * c];
                let prow = ss.add(r * 17);
                let mut j = 0usize;
                while j < 16 {
                    let pj = *prow.add(j);
                    let v = vs.add(j * 128 + dx * 4);
                    a[0] += pj * *v;
                    a[1] += pj * *v.add(1);
                    a[2] += pj * *v.add(2);
                    a[3] += pj * *v.add(3);
                    j += 1;
                }
                acc[ri] = a;
                ri += 1;
            }
        }
        _syncthreads();
        base += 16;
    }
    if dx * 4 < hdv {
        let mut ri = 0usize;
        while ri < 2 {
            let r = rg * 2 + ri;
            let ti = ti0 + r / g;
            if ti < len as usize {
                let qh = kvh * g + r % g;
                let l = *lrow.add(r);
                let inv = 1.0 / if l > 1e-30 { l } else { 1e-30 };
                let o = out.add((ti * nq + qh) * hdv + dx * 4);
                *o = acc[ri][0] * inv;
                *o.add(1) = acc[ri][1] * inv;
                *o.add(2) = acc[ri][2] * inv;
                *o.add(3) = acc[ri][3] * inv;
            }
            ri += 1;
        }
    }
}
