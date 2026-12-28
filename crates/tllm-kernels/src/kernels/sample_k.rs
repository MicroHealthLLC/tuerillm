//! Exact on-device sampling reduction (`sample_candidates_f32`): one CTA per logits row reduces
//! the row to an `O(K)` record the host samples from exactly (see `tllm_core::device_sample`).
//!
//! Ported from FlashInfer `include/flashinfer/sampling.cuh` (block-wide max / sum-exp reductions,
//! pivot-based top-k candidate selection instead of a full sort) and vLLM v1
//! `vllm/v1/sample/ops/topk_topp_sampler.py` `random_sample` (exponential race: `argmax(p_j / E_j)`
//! with `E_j ~ Exp(1)` is an exact sample of `p`; here in log space, `argmax(l_j / T - ln E_j)`).
//!
//! Per row (block of 1024 threads, three coalesced passes over the row, which stays in L2):
//!  1. row max and the Gumbel-max winner over the full vocabulary (counter-based noise,
//!     [`math::sample_uniform`]);
//!  2. `sum exp((l - max) / T)`, `sum exp(l - max)` and a 1024-bin histogram of `(max - l) * 32`
//!     (1/32-logit bins over the top 32 logits);
//!  3. the smallest bin prefix holding `>= kwant` logits (at most [`KMAX`]) is gathered and
//!     rank-sorted best-first (ties by lower id). The bin rule is monotone in the logit, so the
//!     gathered set is exactly "every token whose logit is `>=` some pivot": a complete prefix.
//!
//! Output row (`OUT_STRIDE` f32 words): `[max, sum_exp_t, sum_exp_1, gumbel_id (bits),
//! gumbel_logit, n (bits), gumbel_score, 0, ids[KMAX] (bits), logits[KMAX]]`. `n = 0` when even the
//! first 1/32-logit bin holds more than `KMAX` tokens (the host then needs the full row for any
//! filtered sampling; the unfiltered Gumbel winner is still exact).

use crate::math;
use core::arch::nvptx::*;

const KMAX: u32 = 256;
const NBINS: u32 = 1024;
const BINS_PER_LOGIT: f32 = 32.0;
const OUT_STRIDE: usize = 8 + 2 * KMAX as usize;

#[inline(always)]
unsafe fn lg2(x: f32) -> f32 {
    let y: f32;
    core::arch::asm!("lg2.approx.f32 {o}, {i};", o = out(reg32) y, i = in(reg32) x, options(pure, nomem, nostack));
    y
}

#[inline(always)]
unsafe fn ex2(x: f32) -> f32 {
    let y: f32;
    core::arch::asm!("ex2.approx.ftz.f32 {o}, {i};", o = out(reg32) y, i = in(reg32) x, options(pure, nomem, nostack));
    y
}

#[inline(always)]
unsafe fn shfl_bfly(v: u32, off: u32) -> u32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) o,
        a = in(reg32) v,
        d = in(reg32) off,
        options(nostack),
    );
    o
}

#[inline(always)]
unsafe fn atomic_inc(p: *mut u32) -> u32 {
    let old: u32;
    core::arch::asm!("atom.add.u32 {old}, [{ptr}], 1;", old = out(reg32) old, ptr = in(reg64) p, options(nostack));
    old
}

/// Gumbel noise `-ln E`, `E = -ln(1 - v)` (accurate `log1p` for small `v`, Goldberg's trick).
#[inline(always)]
unsafe fn gumbel_noise(seed: u64, j: u32) -> f32 {
    let v = math::sample_uniform(seed, j);
    let u = 1.0 - v;
    let log1p = if u == 1.0 { -v } else { lg2(u) * core::f32::consts::LN_2 * (-v / (u - 1.0)) };
    -(lg2(-log1p) * core::f32::consts::LN_2)
}

/// `(score, id)` strictly better: higher score, then lower id.
#[inline(always)]
fn better(sa: f32, ia: u32, sb: f32, ib: u32) -> bool {
    sa > sb || (sa == sb && ia < ib)
}

/// Bin of logit `l` below the row max (`>= NBINS` = outside the histogram; NaN never binned).
#[inline(always)]
fn bin_of(m: f32, l: f32) -> u32 {
    let d = (m - l) * BINS_PER_LOGIT;
    if d < NBINS as f32 {
        d as u32
    } else {
        NBINS
    }
}

/// See the module docs. `inv_temp[r]` / `seeds[r]` per row; rows are `ld` floats apart.
/// Launch: `grid = (n_rows, 1, 1)`, `block = (1024, 1, 1)`; `kwant <= 256`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn sample_candidates_f32(
    out: *mut f32,
    logits: *const f32,
    inv_temp: *const f32,
    seeds: *const u64,
    n_rows: u32,
    vocab: u32,
    ld: u32,
    kwant: u32,
) {
    let r = _block_idx_x() as u32;
    if r >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let (lane, warp, nw) = (t & 31, t >> 5, bd >> 5);
    let row = logits.add(r as usize * ld as usize);
    let it = *inv_temp.add(r as usize);
    let seed = *seeds.add(r as usize);

    let sm = super::smem_f32() as *mut u8;
    let hist = sm as *mut u32; // [NBINS]
    let cval = sm.add(4096) as *mut f32; // [KMAX]
    let cid = sm.add(5120) as *mut u32; // [KMAX]
    let red = sm.add(6144) as *mut u32; // [32 warps][4]
    let misc = sm.add(6656) as *mut u32; // [0] gather count, [1] pivot bin, [2] count, [16..48] lane sums

    let mut i = t;
    while i < NBINS {
        *hist.add(i as usize) = 0;
        i += bd;
    }
    if t == 0 {
        *misc = 0;
    }

    // Pass 1: max + Gumbel-max winner.
    let mut m = f32::NEG_INFINITY;
    let (mut gs, mut gi, mut gl) = (f32::NEG_INFINITY, u32::MAX, f32::NEG_INFINITY);
    let mut j = t;
    while j < vocab {
        let l = *row.add(j as usize);
        if l > m {
            m = l;
        }
        let s = l * it + gumbel_noise(seed, j);
        if better(s, j, gs, gi) {
            gs = s;
            gi = j;
            gl = l;
        }
        j += bd;
    }
    let mut off = 16u32;
    while off > 0 {
        let om = f32::from_bits(shfl_bfly(m.to_bits(), off));
        if om > m {
            m = om;
        }
        let os = f32::from_bits(shfl_bfly(gs.to_bits(), off));
        let oi = shfl_bfly(gi, off);
        let ol = f32::from_bits(shfl_bfly(gl.to_bits(), off));
        if better(os, oi, gs, gi) {
            gs = os;
            gi = oi;
            gl = ol;
        }
        off >>= 1;
    }
    if lane == 0 {
        let w = red.add(warp as usize * 4);
        *w = m.to_bits();
        *w.add(1) = gs.to_bits();
        *w.add(2) = gi;
        *w.add(3) = gl.to_bits();
    }
    _syncthreads();
    for w in 0..nw {
        let p = red.add(w as usize * 4);
        let om = f32::from_bits(*p);
        if om > m {
            m = om;
        }
        let (os, oi) = (f32::from_bits(*p.add(1)), *p.add(2));
        if better(os, oi, gs, gi) {
            gs = os;
            gi = oi;
            gl = f32::from_bits(*p.add(3));
        }
    }
    _syncthreads();

    // Pass 2: sum-exps + histogram below the max.
    let k_t = it * core::f32::consts::LOG2_E;
    let (mut st, mut s1) = (0.0f32, 0.0f32);
    let mut j = t;
    while j < vocab {
        let l = *row.add(j as usize);
        st += ex2((l - m) * k_t);
        s1 += ex2((l - m) * core::f32::consts::LOG2_E);
        let b = bin_of(m, l);
        if b < NBINS {
            atomic_inc(hist.add(b as usize));
        }
        j += bd;
    }
    let mut off = 16u32;
    while off > 0 {
        st += f32::from_bits(shfl_bfly(st.to_bits(), off));
        s1 += f32::from_bits(shfl_bfly(s1.to_bits(), off));
        off >>= 1;
    }
    if lane == 0 {
        let w = red.add(warp as usize * 4);
        *w = st.to_bits();
        *w.add(1) = s1.to_bits();
    }
    _syncthreads();
    // Pivot: lane partial sums of 32 bins each, then one thread scans.
    if warp == 0 {
        let mut ps = 0u32;
        for b in 0..32u32 {
            ps += *hist.add((lane * 32 + b) as usize);
        }
        *misc.add(16 + lane as usize) = ps;
    }
    _syncthreads();
    if t == 0 {
        let (mut st, mut s1) = (0.0f32, 0.0f32);
        for w in 0..nw {
            let p = red.add(w as usize * 4);
            st += f32::from_bits(*p);
            s1 += f32::from_bits(*p.add(1));
        }
        let mut cum = 0u32;
        let mut piv = NBINS - 1;
        for w in 0..32u32 {
            let ps = *misc.add(16 + w as usize);
            if cum + ps >= kwant {
                for b in w * 32..w * 32 + 32 {
                    cum += *hist.add(b as usize);
                    if cum >= kwant {
                        piv = b;
                        break;
                    }
                }
                break;
            }
            cum += ps;
        }
        let mut count = cum;
        if count > KMAX {
            if piv == 0 {
                count = 0;
            } else {
                count -= *hist.add(piv as usize);
                piv -= 1;
            }
        }
        *misc.add(1) = piv;
        *misc.add(2) = count;
        let o = out.add(r as usize * OUT_STRIDE);
        *o = m;
        *o.add(1) = st;
        *o.add(2) = s1;
        *o.add(3) = f32::from_bits(gi);
        *o.add(4) = gl;
        *o.add(5) = f32::from_bits(count);
        *o.add(6) = gs;
        *o.add(7) = 0.0;
    }
    _syncthreads();
    let piv = *misc.add(1);
    let count = *misc.add(2);

    // Pass 3: gather the complete prefix.
    if count > 0 {
        let mut j = t;
        while j < vocab {
            let l = *row.add(j as usize);
            if bin_of(m, l) <= piv {
                let slot = atomic_inc(misc);
                if slot < KMAX {
                    *cval.add(slot as usize) = l;
                    *cid.add(slot as usize) = j;
                }
            }
            j += bd;
        }
    }
    _syncthreads();
    let n = if count > 0 { (*misc).min(KMAX) } else { 0 };
    if t < n {
        let (v, id) = (*cval.add(t as usize), *cid.add(t as usize));
        let mut rank = 0usize;
        for q in 0..n {
            if better(*cval.add(q as usize), *cid.add(q as usize), v, id) {
                rank += 1;
            }
        }
        let o = out.add(r as usize * OUT_STRIDE + 8);
        *o.add(rank) = f32::from_bits(id);
        *o.add(KMAX as usize + rank) = v;
    }
}
