//! Speculative-decoding device kernels: the `DFlash2` draft head's candidate merge and the
//! selector-lattice walk, so a draft finishes on the GPU with a single readback.
//!
//! Ported from vLLM `_selector_walk_kernel` (`vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py`,
//! greedy branch) and sglang `select_walk_kernel` (`python/sglang/kernels/jit/csrc/speculative/
//! dflash_select_walk.cuh`): each TP rank reduces its vocab shard to a sorted top-K list, the lists
//! meet on one GPU, and one kernel merges them per row and walks the lattice. sm_86 has no thread-
//! block clusters / TMA, so the walk runs in a single CTA (the lattice is 15 rows x 16 candidates x
//! 256 ranks: microseconds) and only the chosen predecessor's codebook row is decoded per step,
//! exactly like the host walk in `tllm-cuda/src/dflash.rs` it replaces.

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

/// `(val, id)` strictly better: higher value first, then the lower token id (the host merge's
/// `b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))` order).
#[inline(always)]
fn better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    va > vb || (va == vb && ia < ib)
}

/// Element `r` of row `row` of a `Q8_0` table with `n_in` columns (`d * q`, as `q8_0_block`).
#[inline(always)]
unsafe fn q8_0_elem(tab: *const u8, row: u32, n_in: u32, r: u32) -> f32 {
    let row_bytes = (n_in / 32) as usize * 34;
    let base = tab.add(row as usize * row_bytes + (r / 32) as usize * 34);
    let d = math::f16_to_f32(*base, *base.add(1));
    d * (*base.add(2 + (r % 32) as usize) as i8) as f32
}

/// Per-row top-`top_k` of one rank's draft-head logits from `split` chunk-local top-`top_k`
/// index lists (`dsa_topk_select_rows_u32` output, `idx[(r * split + c) * top_k + j]`, chunk
/// `c` covering `[c * chunk, (c + 1) * chunk)` of the shard row). Writes the global ids
/// (`vocab_offset + c * chunk + idx`) and logits sorted best-first into
/// `out_ids / out_vals[r * top_k ..]`. Needs `split * top_k <= 1024`.
/// Launch: `grid = (n_rows, 1, 1)`, `block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn spec_k_pack_topk(
    out_ids: *mut u32,
    out_vals: *mut f32,
    idx: *const u32,
    logits: *const f32,
    n_rows: u32,
    split: u32,
    chunk: u32,
    vocab_sh: u32,
    top_k: u32,
    vocab_offset: u32,
) {
    let r = _block_idx_x() as u32;
    if r >= n_rows || top_k == 0 {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let n = split * top_k;
    let sm = super::smem_f32();
    let vals = sm;
    let ids = sm.add(1024) as *mut u32;
    let mut e = t;
    while e < n {
        let c = e / top_k;
        let local = *idx.add((r * n + e) as usize);
        let col = c * chunk + local;
        *vals.add(e as usize) = *logits.add(r as usize * vocab_sh as usize + col as usize);
        *ids.add(e as usize) = vocab_offset + col;
        e += bd;
    }
    _syncthreads();
    let mut e = t;
    while e < n {
        let (v, i) = (*vals.add(e as usize), *ids.add(e as usize));
        let mut rank = 0u32;
        let mut o = 0u32;
        while o < n {
            if better(*vals.add(o as usize), *ids.add(o as usize), v, i) {
                rank += 1;
            }
            o += 1;
        }
        if rank < top_k {
            *out_ids.add((r * top_k + rank) as usize) = i;
            *out_vals.add((r * top_k + rank) as usize) = v;
        }
        e += bd;
    }
}

/// Greedy `DFlash2` selector walk over `n_lists` per-rank candidate lists (`[n_lists, n_rows,
/// top_k]` ids + unary logits, any order inside a list). For draft row `j` (block row `j + 1`):
/// merge the lists to the global top `top_k` (value desc, id asc), then score candidate `k`
/// against the chosen predecessor `p` (the anchor for `j = 0`):
/// `unary[k] + sum_r (succ[cand_k][r] * pred[p][r]) * gate[j + 1][r]` and keep the first best
/// (strict `>`), as the host walk did. `sel_prev` / `sel_next` are `Q8_0` `[vocab, rank]`
/// codebooks, `gate` is `[n_rows + 1, rank]` f32. Writes `out_tokens[0..n_rows]`.
/// Needs `n_lists * top_k <= 256`, `top_k <= 32`, `rank <= 1024`, `rank % 32 == 0`.
/// Launch: `grid = (1, 1, 1)`, `block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn spec_k_merge_walk_q8(
    out_tokens: *mut u32,
    cand_ids: *const u32,
    cand_vals: *const f32,
    gate: *const f32,
    sel_prev: *const u8,
    sel_next: *const u8,
    anchor: u32,
    n_rows: u32,
    n_lists: u32,
    top_k: u32,
    rank: u32,
) {
    if top_k == 0 || top_k > 32 || n_lists * top_k > 256 || rank > 1024 {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    let n_warps = bd.div_ceil(32);
    let n = n_lists * top_k;
    // smem (2048 f32): pred row [1024] | list vals [256] | list ids [256] | merged vals [32] |
    // merged ids [32] | warp partials [8 * 32] | chosen predecessor [1].
    let sm = super::smem_f32();
    let pred = sm;
    let l_vals = sm.add(1024);
    let l_ids = sm.add(1280) as *mut u32;
    let m_vals = sm.add(1536);
    let m_ids = sm.add(1568) as *mut u32;
    let part = sm.add(1600);
    let chosen = sm.add(1856) as *mut u32;
    if t == 0 {
        *chosen = anchor;
    }
    let mut j = 0u32;
    while j < n_rows {
        if t < n {
            let l = t / top_k;
            let kk = t % top_k;
            let at = ((l * n_rows + j) * top_k + kk) as usize;
            *l_vals.add(t as usize) = *cand_vals.add(at);
            *l_ids.add(t as usize) = *cand_ids.add(at);
        }
        _syncthreads();
        let p_tok = *chosen;
        if t < n {
            let (v, i) = (*l_vals.add(t as usize), *l_ids.add(t as usize));
            let mut rk = 0u32;
            let mut o = 0u32;
            while o < n {
                if better(*l_vals.add(o as usize), *l_ids.add(o as usize), v, i) {
                    rk += 1;
                }
                o += 1;
            }
            if rk < top_k {
                *m_vals.add(rk as usize) = v;
                *m_ids.add(rk as usize) = i;
            }
        }
        let mut r = t;
        while r < rank {
            *pred.add(r as usize) = q8_0_elem(sel_prev, p_tok, rank, r);
            r += bd;
        }
        _syncthreads();
        let g_row = gate.add(((j + 1) * rank) as usize);
        let mut kk = 0u32;
        while kk < top_k {
            let c_tok = *m_ids.add(kk as usize);
            let mut acc = 0.0f32;
            let mut r = t;
            while r < rank {
                acc += q8_0_elem(sel_next, c_tok, rank, r) * *pred.add(r as usize) * *g_row.add(r as usize);
                r += bd;
            }
            let s = super::warp_sum_f32(acc);
            if lane == 0 {
                *part.add((warp * 32 + kk) as usize) = s;
            }
            kk += 1;
        }
        _syncthreads();
        if t == 0 {
            let mut best = 0u32;
            let mut best_sc = f32::NEG_INFINITY;
            let mut kk = 0u32;
            while kk < top_k {
                let mut sc = 0.0f32;
                let mut w = 0u32;
                while w < n_warps {
                    sc += *part.add((w * 32 + kk) as usize);
                    w += 1;
                }
                let sc = sc + *m_vals.add(kk as usize);
                if sc > best_sc {
                    best_sc = sc;
                    best = kk;
                }
                kk += 1;
            }
            let tok = *m_ids.add(best as usize);
            *out_tokens.add(j as usize) = tok;
            *chosen = tok;
        }
        _syncthreads();
        j += 1;
    }
}
