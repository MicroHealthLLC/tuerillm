//! Inkling-2 on-device MoE: sigmoid top-k routing and warp-per-row expert GEMVs with fused SiTU-GLU.
//!
//! The host used to read the router logits back every layer to route and then ran each active
//! expert as its own gather -> matmul -> SiTU -> matmul -> scatter chain. These kernels keep the
//! whole expert block on the device (so it can be captured in a CUDA graph):
//!   * `ink_route_f32`: per token, `sigmoid` scores, selection on `score + bias` (ties -> lowest
//!     index, like the CPU reference's stable sort), weights = scores renormalized and scaled;
//!   * `ink_moe_up_f32`: one warp per `(token, expert, n_ff index)` computes the gate and up dot
//!     products of the fused `gate_up` expert and applies SiTU-GLU in the epilogue;
//!   * `ink_moe_down_f32`: one warp per `(token, output row)` runs the `down` projection of the
//!     token's `top_k` experts and writes `sum_k w_k * y_k` (the routed-weight multiply and the
//!     expert sum are fused, so no scatter and no zeroing pass).
//! Expert weights are addressed through a device pointer table (`eptrs[e]`), per-expert tensor
//! scales (NVFP4 `.scale` tensors) through `escale`.

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn shfl_bfly_u(v: u32, off: u32) -> u32 {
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
unsafe fn warp_sum(mut v: f32) -> f32 {
    let mut off = 16;
    while off > 0 {
        v += f32::from_bits(shfl_bfly_u(v.to_bits(), off));
        off >>= 1;
    }
    v
}

#[inline(always)]
unsafe fn ldg_u32(p: *const u8) -> u32 {
    let r: u32;
    core::arch::asm!(
        "ld.global.nc.u32 {r}, [{p}];",
        r = out(reg32) r, p = in(reg64) p as usize,
        options(pure, readonly, nostack),
    );
    r
}

/// Doubled E2M1 magnitude (`0,1,2,3,4,6,8,12`) of the low 3 bits of `n`, signed by bit 3.
#[inline(always)]
fn fp4(n: u32) -> f32 {
    let e = (n >> 1) & 3;
    let m = n & 1;
    let mag = if e == 0 { m } else { (2 + m) << (e - 1) };
    let v = mag as f32;
    if n & 8 != 0 {
        -v
    } else {
        v
    }
}

/// Dot product of one weight row (`n_in` elements of GGUF type `ty`) with `x`, spread over a warp.
/// Every lane returns its partial sum; the caller reduces with [`warp_sum`].
#[inline(always)]
unsafe fn row_dot_partial(row: *const u8, x: *const f32, n_in: u32, ty: u32, lane: u32) -> f32 {
    let mut acc = 0.0f32;
    if ty == 44 {
        // NVFP4: 64 elems / 36 B; lane walks 16-element sub-blocks.
        let nsb = n_in / 16;
        let mut sb = lane;
        while sb < nsb {
            let blk = (sb >> 2) as usize;
            let s = (sb & 3) as usize;
            let b = row.add(blk * 36);
            let d = math::ue4m3_half(*b.add(s));
            let q = b.add(4 + s * 8);
            let (w0, w1) = (ldg_u32(q), ldg_u32(q.add(4)));
            let xp = x.add(sb as usize * 16);
            let mut a = 0.0f32;
            let mut k = 0;
            while k < 4 {
                let sh = k * 8;
                let byte = (w0 >> sh) & 0xff;
                a += fp4(byte & 0xf) * *xp.add(k as usize) + fp4(byte >> 4) * *xp.add(k as usize + 8);
                k += 1;
            }
            k = 0;
            while k < 4 {
                let sh = k * 8;
                let byte = (w1 >> sh) & 0xff;
                a += fp4(byte & 0xf) * *xp.add(k as usize + 4) + fp4(byte >> 4) * *xp.add(k as usize + 12);
                k += 1;
            }
            acc += a * d;
            sb += 32;
        }
    } else {
        let mut e = lane;
        while e < n_in {
            acc += *x.add(e as usize) * math::dequant_gguf_elem(row, e as usize, ty);
            e += 32;
        }
    }
    acc
}

#[inline(always)]
unsafe fn ldg_f4(p: *const f32) -> [f32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, p = in(reg64) p as usize,
        options(pure, readonly, nostack),
    );
    [f32::from_bits(a), f32::from_bits(b), f32::from_bits(c), f32::from_bits(d)]
}

/// Sub-blocks (of 16 weights) a lane loads per chunk before computing (memory-level parallelism).
const U: usize = 3;

/// NVFP4 dot products of `R` weight rows with `R` activation vectors (`xs[r]`), spread over a warp: each lane
/// walks 16-weight sub-blocks `lane, lane + 32, ...` and issues the loads of `U` sub-blocks of all `R` rows
/// before any math. Returns the per-lane partial sums (reduce with [`warp_sum`]).
#[inline(always)]
unsafe fn nv_dot_rows<const R: usize>(rows: [*const u8; R], xs: [*const f32; R], n_in: u32, lane: u32) -> [f32; R] {
    let nsb = n_in / 16;
    let mut acc = [0.0f32; R];
    let mut base = lane;
    while base < nsb {
        let mut sc = [[0u32; U]; R];
        let mut w0 = [[0u32; U]; R];
        let mut w1 = [[0u32; U]; R];
        let mut valid = [false; U];
        let mut idxs = [0u32; U];
        let mut u = 0;
        while u < U {
            let idx = base + 32 * u as u32;
            valid[u] = idx < nsb;
            idxs[u] = if idx < nsb { idx } else { base };
            u += 1;
        }
        let mut r = 0;
        while r < R {
            let mut u = 0;
            while u < U {
                let idx = idxs[u];
                let b = rows[r].add((idx >> 2) as usize * 36);
                let s = (idx & 3) as usize;
                sc[r][u] = *b.add(s) as u32;
                let q = b.add(4 + s * 8);
                w0[r][u] = ldg_u32(q);
                w1[r][u] = ldg_u32(q.add(4));
                u += 1;
            }
            r += 1;
        }
        let mut r = 0;
        while r < R {
            let mut u = 0;
            while u < U {
                if valid[u] {
                    let xp = xs[r].add(idxs[u] as usize * 16);
                    let (x0, x1, x2, x3) = (ldg_f4(xp), ldg_f4(xp.add(4)), ldg_f4(xp.add(8)), ldg_f4(xp.add(12)));
                    let d = math::ue4m3_half(sc[r][u] as u8);
                    let (a, b) = (w0[r][u], w1[r][u]);
                    let mut t = 0.0f32;
                    let mut j = 0usize;
                    while j < 4 {
                        let ba = (a >> (8 * j as u32)) & 0xff;
                        let bb = (b >> (8 * j as u32)) & 0xff;
                        t += fp4(ba & 0xf) * x0[j] + fp4(ba >> 4) * x2[j];
                        t += fp4(bb & 0xf) * x1[j] + fp4(bb >> 4) * x3[j];
                        j += 1;
                    }
                    acc[r] += t * d;
                }
                u += 1;
            }
            r += 1;
        }
        base += 32 * U as u32;
    }
    acc
}

/// Sigmoid top-k routing. Launch: grid `(m, 1)`, block 128 (`n_exp <= 512`).
/// `bias` may be null. Outputs `ids[m * top_k]` (selection order) and `wts[m * top_k]`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_route_f32(
    ids: *mut u32,
    wts: *mut f32,
    logits: *const f32,
    bias: *const f32,
    n_exp: u32,
    top_k: u32,
    weights_scale: f32,
) {
    let tok = _block_idx_x() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    // static shared: per-warp winner (key, index) and the selected probabilities.
    let sm: *mut u32;
    core::arch::asm!(
        ".shared .align 8 .b8 ink_route_smem[2048];",
        "cvta.shared.u64 {0}, ink_route_smem;",
        out(reg64) sm,
    );
    let wkey = sm as *mut f32; // [4]
    let widx = sm.add(4); // [4] u32
    let sel_p = sm.add(8) as *mut f32; // [top_k <= 64]
    let sel_i = sm.add(72); // [top_k]
    let lg = logits.add(tok as usize * n_exp as usize);
    // each thread owns up to 4 experts: t, t + 128, ...
    let mut key = [f32::NEG_INFINITY; 4];
    let mut prob = [0.0f32; 4];
    let mut c = 0;
    while c < 4 {
        let e = t + c as u32 * 128;
        if e < n_exp {
            let p = math::sigmoid_one(*lg.add(e as usize));
            prob[c] = p;
            key[c] = p + if bias.is_null() { 0.0 } else { *bias.add(e as usize) };
        }
        c += 1;
    }
    let mut it = 0;
    while it < top_k {
        // local best (ties -> lowest expert index = lowest c)
        let mut bk = key[0];
        let mut bc = 0u32;
        let mut c = 1;
        while c < 4 {
            if key[c] > bk {
                bk = key[c];
                bc = c as u32;
            }
            c += 1;
        }
        let mut bi = t + bc * 128;
        // warp argmax (larger key wins, ties -> smaller index)
        let mut off = 16;
        while off > 0 {
            let ok = f32::from_bits(shfl_bfly_u(bk.to_bits(), off));
            let oi = shfl_bfly_u(bi, off);
            if ok > bk || (ok == bk && oi < bi) {
                bk = ok;
                bi = oi;
            }
            off >>= 1;
        }
        if lane == 0 {
            *wkey.add(warp as usize) = bk;
            *widx.add(warp as usize) = bi;
        }
        _syncthreads();
        let mut wk = *wkey;
        let mut wi = *widx;
        let mut w = 1;
        while w < 4 {
            let k2 = *wkey.add(w);
            let i2 = *widx.add(w);
            if k2 > wk || (k2 == wk && i2 < wi) {
                wk = k2;
                wi = i2;
            }
            w += 1;
        }
        // owner of the winner records its probability and retires it
        if wi < n_exp && (wi & 127) == t {
            let c = (wi >> 7) as usize;
            *sel_p.add(it as usize) = prob[c];
            key[c] = f32::NEG_INFINITY;
        }
        if t == 0 {
            *sel_i.add(it as usize) = wi;
        }
        _syncthreads();
        it += 1;
    }
    if t == 0 {
        let mut sum = 0.0f32;
        let mut k = 0;
        while k < top_k {
            sum += *sel_p.add(k as usize);
            k += 1;
        }
        sum += 1e-20;
        k = 0;
        while k < top_k {
            let mut w = *sel_p.add(k as usize) / sum;
            if weights_scale != 0.0 {
                w *= weights_scale;
            }
            *ids.add((tok * top_k + k) as usize) = *sel_i.add(k as usize);
            *wts.add((tok * top_k + k) as usize) = w;
            k += 1;
        }
    }
}

/// Fused gate_up GEMV + SiTU-GLU. Launch: grid `(ceil(n_ff / 16), m * top_k)`, block 256 (8 warps, 2 `n_ff`
/// indices per warp). `mid[pair, n_ff]`; `eptrs[e]` = device pointer of expert `e`'s `[2 * n_ff, n_in]` weights.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_up_f32(
    mid: *mut f32,
    x: *const f32,
    ids: *const u32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    ty: u32,
    beta: f32,
    lin_beta: f32,
) {
    let pair = _block_idx_y() as u32;
    let tok = pair / top_k;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let i0 = _block_idx_x() as u32 * 16 + (t >> 5) * 2;
    if i0 >= n_ff {
        return;
    }
    let e = *ids.add(pair as usize) as usize;
    let base = *eptrs.add(e) as *const u8;
    let s = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let xr = x.add(tok as usize * n_in as usize);
    let i1 = if i0 + 1 < n_ff { i0 + 1 } else { i0 };
    let (g0, u0, g1, u1);
    if ty == 44 && n_in % 64 == 0 {
        let rows = [
            base.add(i0 as usize * rb),
            base.add((n_ff + i0) as usize * rb),
            base.add(i1 as usize * rb),
            base.add((n_ff + i1) as usize * rb),
        ];
        let a = nv_dot_rows::<4>(rows, [xr; 4], n_in, lane);
        g0 = warp_sum(a[0]);
        u0 = warp_sum(a[1]);
        g1 = warp_sum(a[2]);
        u1 = warp_sum(a[3]);
    } else {
        g0 = warp_sum(row_dot_partial(base.add(i0 as usize * rb), xr, n_in, ty, lane));
        u0 = warp_sum(row_dot_partial(base.add((n_ff + i0) as usize * rb), xr, n_in, ty, lane));
        g1 = warp_sum(row_dot_partial(base.add(i1 as usize * rb), xr, n_in, ty, lane));
        u1 = warp_sum(row_dot_partial(base.add((n_ff + i1) as usize * rb), xr, n_in, ty, lane));
    }
    if lane == 0 {
        let o = mid.add(pair as usize * n_ff as usize);
        let (g, u) = (g0 * s, u0 * s);
        let act = beta * math::libm_tanhf(g / beta) * math::sigmoid_one(g);
        let uv = if lin_beta > 0.0 { lin_beta * math::libm_tanhf(u / lin_beta) } else { u };
        *o.add(i0 as usize) = act * uv;
        if i1 != i0 {
            let (g, u) = (g1 * s, u1 * s);
            let act = beta * math::libm_tanhf(g / beta) * math::sigmoid_one(g);
            let uv = if lin_beta > 0.0 { lin_beta * math::libm_tanhf(u / lin_beta) } else { u };
            *o.add(i1 as usize) = act * uv;
        }
    }
}

/// down GEMV with fused routed-weight multiply and expert sum. Launch: grid `(ceil(h / 8), m)`, block 256
/// (one warp per output row).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_down_f32(
    out: *mut f32,
    mid: *const f32,
    ids: *const u32,
    wts: *const f32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    h: u32,
    top_k: u32,
    ty: u32,
) {
    let tok = _block_idx_y() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r = _block_idx_x() as u32 * 8 + (t >> 5);
    if r >= h {
        return;
    }
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let mut total = 0.0f32;
    if ty == 44 && n_in % 64 == 0 {
        let mut k0 = 0;
        while k0 < top_k {
            let mut rows = [core::ptr::null::<u8>(); 4];
            let mut xs = [core::ptr::null::<f32>(); 4];
            let mut coef = [0.0f32; 4];
            let mut j = 0usize;
            while j < 4 {
                let kj = k0 + j as u32;
                let kk = if kj < top_k { kj } else { k0 };
                let pair = (tok * top_k + kk) as usize;
                let e = *ids.add(pair) as usize;
                rows[j] = (*eptrs.add(e) as *const u8).add(r as usize * rb);
                xs[j] = mid.add(pair * n_in as usize);
                let sc = if escale.is_null() { 1.0 } else { *escale.add(e) };
                coef[j] = if kj < top_k { sc * *wts.add(pair) } else { 0.0 };
                j += 1;
            }
            let a = nv_dot_rows::<4>(rows, xs, n_in, lane);
            total += a[0] * coef[0] + a[1] * coef[1] + a[2] * coef[2] + a[3] * coef[3];
            k0 += 4;
        }
        total = warp_sum(total);
    } else {
        let mut k = 0;
        while k < top_k {
            let pair = (tok * top_k + k) as usize;
            let e = *ids.add(pair) as usize;
            let base = *eptrs.add(e) as *const u8;
            let d = warp_sum(row_dot_partial(base.add(r as usize * rb), mid.add(pair * n_in as usize), n_in, ty, lane));
            let sc = if escale.is_null() { 1.0 } else { *escale.add(e) };
            total += d * sc * *wts.add(pair);
            k += 1;
        }
    }
    if lane == 0 {
        *out.add(tok as usize * h as usize + r as usize) = total;
    }
}

/// `ink_moe_up_f32` for the `mmvq` weight types (IQ1/IQ2/IQ3, Q2_K, Q3_K, IQ4_*, Q4_1, Q5_1, ...): the expert rows
/// are dotted with the `ActQ8` activation `xa [tok, n_in / 32]` through `dp4a` instead of per-element f32 decode.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_up_mm_f32(
    mid: *mut f32,
    xa: *const u8,
    ids: *const u32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    ty: u32,
    beta: f32,
    lin_beta: f32,
) {
    let pair = _block_idx_y() as u32;
    let tok = pair / top_k;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let i0 = _block_idx_x() as u32 * 16 + (t >> 5) * 2;
    if i0 >= n_ff {
        return;
    }
    let e = *ids.add(pair as usize) as usize;
    let base = *eptrs.add(e) as *const u8;
    let s = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let xr = xa.add(tok as usize * (n_in as usize / 32) * 40);
    let i1 = if i0 + 1 < n_ff { i0 + 1 } else { i0 };
    let g0 = super::mmvq::dot_row_warp(ty, base.add(i0 as usize * rb), xr, n_in, lane);
    let u0 = super::mmvq::dot_row_warp(ty, base.add((n_ff + i0) as usize * rb), xr, n_in, lane);
    let g1 = super::mmvq::dot_row_warp(ty, base.add(i1 as usize * rb), xr, n_in, lane);
    let u1 = super::mmvq::dot_row_warp(ty, base.add((n_ff + i1) as usize * rb), xr, n_in, lane);
    if lane == 0 {
        let o = mid.add(pair as usize * n_ff as usize);
        let (g, u) = (g0 * s, u0 * s);
        let act = beta * math::libm_tanhf(g / beta) * math::sigmoid_one(g);
        let uv = if lin_beta > 0.0 { lin_beta * math::libm_tanhf(u / lin_beta) } else { u };
        *o.add(i0 as usize) = act * uv;
        if i1 != i0 {
            let (g, u) = (g1 * s, u1 * s);
            let act = beta * math::libm_tanhf(g / beta) * math::sigmoid_one(g);
            let uv = if lin_beta > 0.0 { lin_beta * math::libm_tanhf(u / lin_beta) } else { u };
            *o.add(i1 as usize) = act * uv;
        }
    }
}

/// `ink_moe_down_f32` for the `mmvq` weight types over the `ActQ8` intermediate `ma [pair, n_in / 32]`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_down_mm_f32(
    out: *mut f32,
    ma: *const u8,
    ids: *const u32,
    wts: *const f32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    h: u32,
    top_k: u32,
    ty: u32,
) {
    let tok = _block_idx_y() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r = _block_idx_x() as u32 * 8 + (t >> 5);
    if r >= h {
        return;
    }
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let mut total = 0.0f32;
    let mut k = 0;
    while k < top_k {
        let pair = (tok * top_k + k) as usize;
        let e = *ids.add(pair) as usize;
        let base = *eptrs.add(e) as *const u8;
        let d = super::mmvq::dot_row_warp(
            ty,
            base.add(r as usize * rb),
            ma.add(pair * (n_in as usize / 32) * 40),
            n_in,
            lane,
        );
        let sc = if escale.is_null() { 1.0 } else { *escale.add(e) };
        total += d * sc * *wts.add(pair);
        k += 1;
    }
    if lane == 0 {
        *out.add(tok as usize * h as usize + r as usize) = total;
    }
}

/// Depth-attention mix with warp-shuffle reductions (same contract as `ink_mix_f32`, see `ink::k_mix`).
/// Warp `w` scores states `w, w + 8, ...` (no block barriers per state); one barrier publishes the
/// scores, thread 0 does the softmax over the few states, then every thread mixes its columns.
/// Launch: grid `(m, n_q)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_mix_w_f32(
    ptrs: *const u64,
    n_q: u32,
    n_blocks: u32,
    cur: *const f32,
    query: *const f32,
    m: u32,
    h: u32,
    eps: f32,
) {
    let _ = m;
    let r = _block_idx_x() as u32;
    let q = _block_idx_y() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    let sm: *mut f32;
    core::arch::asm!(
        ".shared .align 8 .b8 ink_mixw_smem[4096];",
        "cvta.shared.u64 {0}, ink_mixw_smem;",
        out(reg64) sm,
    );
    let sc = sm; // [<= 512 states]
    let inv = sm.add(512);
    let n_states = n_blocks + 1;
    let qv = query.add((q * h) as usize);
    let inv_sqrt_h = 1.0 / math::sqrtf(h as f32);
    let mut s = warp;
    while s < n_states {
        let row = if s < n_blocks {
            (*ptrs.add((n_q + s) as usize) as *const f32).add((r * h) as usize)
        } else {
            cur.add((r * h) as usize)
        };
        let mut ss = 0.0f32;
        let mut dot = 0.0f32;
        let mut j = lane;
        while j < h {
            let v = *row.add(j as usize);
            ss += v * v;
            dot += v * *qv.add(j as usize);
            j += 32;
        }
        let ss = warp_sum(ss);
        let dot = warp_sum(dot);
        if lane == 0 {
            let inv_rms = math::rms_scale(ss, h as f32, eps);
            *sc.add(s as usize) = dot * inv_rms * inv_sqrt_h;
            *inv.add(s as usize) = inv_rms;
        }
        s += 8;
    }
    _syncthreads();
    if t == 0 {
        let mut mx = f32::NEG_INFINITY;
        let mut k = 0;
        while k < n_states {
            let v = *sc.add(k as usize);
            if v > mx {
                mx = v;
            }
            k += 1;
        }
        let mut sum = 0.0f32;
        k = 0;
        while k < n_states {
            let e = math::expf(*sc.add(k as usize) - mx);
            *sc.add(k as usize) = e;
            sum += e;
            k += 1;
        }
        let rinv = 1.0 / if sum > 1e-12 { sum } else { 1e-12 };
        k = 0;
        while k < n_states {
            *sc.add(k as usize) = *sc.add(k as usize) * rinv * *inv.add(k as usize);
            k += 1;
        }
    }
    _syncthreads();
    let dst = (*ptrs.add(q as usize) as *mut f32).add((r * h) as usize);
    let mut j = t;
    while j < h {
        let mut acc = 0.0f32;
        let mut k = 0;
        while k < n_states {
            let row = if k < n_blocks {
                (*ptrs.add((n_q + k) as usize) as *const f32).add((r * h) as usize)
            } else {
                cur.add((r * h) as usize)
            };
            acc += *sc.add(k as usize) * *row.add(j as usize);
            k += 1;
        }
        *dst.add(j as usize) = acc;
        j += 256;
    }
}

/// Split depth mix, stage 1: score one `(token, state)` against all `n_q` queries (`n_q <= 4`).
/// Scratch layout per token (`stride = (n_q + 1) * n_states`): `[q * n_states + s]` = pre-softmax score,
/// `[n_q * n_states + s]` = 1/rms of the state row. Launch: grid `(n_states, m)`, block 128, `h % 4 == 0`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_mix_score_f32(
    scratch: *mut f32,
    ptrs: *const u64,
    n_q: u32,
    n_blocks: u32,
    cur: *const f32,
    query: *const f32,
    h: u32,
    eps: f32,
) {
    let s = _block_idx_x() as u32;
    let r = _block_idx_y() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    let n_states = n_blocks + 1;
    let sm: *mut f32;
    core::arch::asm!(
        ".shared .align 8 .b8 ink_mixs_smem[80];",
        "cvta.shared.u64 {0}, ink_mixs_smem;",
        out(reg64) sm,
    );
    let row = if s < n_blocks {
        (*ptrs.add((n_q + s) as usize) as *const f32).add((r * h) as usize)
    } else {
        cur.add((r * h) as usize)
    } as *const [f32; 4];
    let nv = h / 4;
    let mut ss = 0.0f32;
    let mut dots = [0.0f32; 4];
    if n_q == 1 {
        let q0 = query as *const [f32; 4];
        let mut j = t;
        while j < nv {
            let v = *row.add(j as usize);
            let w = *q0.add(j as usize);
            ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            dots[0] += v[0] * w[0] + v[1] * w[1] + v[2] * w[2] + v[3] * w[3];
            j += 128;
        }
    } else {
        let mut j = t;
        while j < nv {
            let v = *row.add(j as usize);
            ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            let mut q = 0u32;
            while q < n_q {
                let w = *(query.add((q * h) as usize) as *const [f32; 4]).add(j as usize);
                dots[q as usize] += v[0] * w[0] + v[1] * w[1] + v[2] * w[2] + v[3] * w[3];
                q += 1;
            }
            j += 128;
        }
    }
    ss = warp_sum(ss);
    let mut q = 0u32;
    while q < 4 {
        dots[q as usize] = warp_sum(dots[q as usize]);
        q += 1;
    }
    if lane == 0 {
        *sm.add((warp * 5) as usize) = ss;
        let mut q = 0u32;
        while q < 4 {
            *sm.add((warp * 5 + 1 + q) as usize) = dots[q as usize];
            q += 1;
        }
    }
    _syncthreads();
    if t == 0 {
        let mut tot = [0.0f32; 5];
        let mut w = 0u32;
        while w < 4 {
            let mut k = 0u32;
            while k < 5 {
                tot[k as usize] += *sm.add((w * 5 + k) as usize);
                k += 1;
            }
            w += 1;
        }
        let inv_rms = math::rms_scale(tot[0], h as f32, eps);
        let inv_sqrt_h = 1.0 / math::sqrtf(h as f32);
        let base = scratch.add((r * (n_q + 1) * n_states) as usize);
        let mut q = 0u32;
        while q < n_q {
            *base.add((q * n_states + s) as usize) = tot[1 + q as usize] * inv_rms * inv_sqrt_h;
            q += 1;
        }
        *base.add((n_q * n_states + s) as usize) = inv_rms;
    }
}

/// Split depth mix, stage 2: softmax over the states of `(token, q)` (warp 0, results in shared memory),
/// then `out[q][r][j] = sum_s w_s * state_s[r][j]` with `w_s = softmax_s * inv_rms_s` using `float4` loads
/// and cached row pointers in shared memory.
/// Launch: grid `(ceil((h / 4) / 256), m, n_q)`, block 256, `h % 4 == 0`, `n_states <= 512`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_mix_apply_f32(
    scratch: *const f32,
    ptrs: *const u64,
    n_q: u32,
    n_blocks: u32,
    cur: *const f32,
    h: u32,
) {
    let jb = _block_idx_x() as u32;
    let r = _block_idx_y() as u32;
    let q = _block_idx_z() as u32;
    let t = _thread_idx_x() as u32;
    let n_states = n_blocks + 1;
    let sm_bytes: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 ink_mixa_smem[6144];",
        "cvta.shared.u64 {0}, ink_mixa_smem;",
        out(reg64) sm_bytes,
    );
    let sm = sm_bytes as *mut f32;
    let rp = (sm_bytes + 2048) as *mut u64;
    let base = scratch.add((r * (n_q + 1) * n_states) as usize);
    let row_off = (r * h) as usize;
    let mut k = t;
    while k < n_states {
        let p =
            if k < n_blocks { (*ptrs.add((n_q + k) as usize) as *const f32).add(row_off) } else { cur.add(row_off) };
        *rp.add(k as usize) = p as u64;
        k += 256;
    }
    if t < 32 {
        let lane = t;
        let mut mx = f32::NEG_INFINITY;
        let mut s = lane;
        while s < n_states {
            let v = *base.add((q * n_states + s) as usize);
            if v > mx {
                mx = v;
            }
            s += 32;
        }
        let mut off = 16;
        while off > 0 {
            let o = f32::from_bits(shfl_bfly_u(mx.to_bits(), off));
            if o > mx {
                mx = o;
            }
            off >>= 1;
        }
        let mut sum = 0.0f32;
        s = lane;
        while s < n_states {
            let e = math::expf(*base.add((q * n_states + s) as usize) - mx);
            *sm.add(s as usize) = e;
            sum += e;
            s += 32;
        }
        let sum = warp_sum(sum);
        let rinv = 1.0 / if sum > 1e-12 { sum } else { 1e-12 };
        s = lane;
        while s < n_states {
            *sm.add(s as usize) = *sm.add(s as usize) * rinv * *base.add((n_q * n_states + s) as usize);
            s += 32;
        }
    }
    _syncthreads();
    let nv = h / 4;
    let j = jb * 256 + t;
    if j < nv {
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut k = 0u32;
        while k < n_states {
            let w = *sm.add(k as usize);
            let v = *((*rp.add(k as usize) as *const [f32; 4]).add(j as usize));
            a0 += w * v[0];
            a1 += w * v[1];
            a2 += w * v[2];
            a3 += w * v[3];
            k += 1;
        }
        let out_p = ((*ptrs.add(q as usize) as *mut f32).add(row_off) as *mut [f32; 4]).add(j as usize);
        *out_p = [a0, a1, a2, a3];
    }
}

// ---------------------------------------------------------------------------------------------
// dp4a NVFP4 path: int8 activations (per-16 scale) x E2M1 weights expanded to int8 with `prmt` LUTs.
// ---------------------------------------------------------------------------------------------

#[inline(always)]
unsafe fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let d: u32;
    core::arch::asm!("prmt.b32 {d}, {a}, {b}, {s};", d = out(reg32) d, a = in(reg32) a, b = in(reg32) b, s = in(reg32) sel, options(pure, nomem, nostack));
    d
}

#[inline(always)]
unsafe fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let d: i32;
    core::arch::asm!("dp4a.s32.s32 {d}, {a}, {b}, {c};", d = out(reg32) d, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c, options(pure, nomem, nostack));
    d
}

/// Doubled-E2M1 table as four int8x4 words (codes 0..15).
const FP4_T0: u32 = 0x0302_0100;
const FP4_T1: u32 = 0x0C08_0604;
const FP4_T2: u32 = 0xFDFE_FF00;
const FP4_T3: u32 = 0xF4F8_FAFC;

/// Expand 8 nibbles (4 bytes) into `(low nibbles of bytes 0..3, high nibbles of bytes 0..3)` as int8x4 each.
/// The first-level selectors are masked to 3 bits (the `prmt` selector msb means "replicate sign").
#[inline(always)]
unsafe fn fp4_expand(q4: u32) -> (u32, u32) {
    let sel = q4 & 0x7777_7777;
    let hs = 0x3210_3210u32 | ((q4 & 0x8888_8888) >> 1);
    let l0 = prmt(FP4_T0, FP4_T1, sel);
    let h0 = prmt(FP4_T2, FP4_T3, sel);
    let t0 = prmt(l0, h0, hs);
    let l1 = prmt(FP4_T0, FP4_T1, sel >> 16);
    let h1 = prmt(FP4_T2, FP4_T3, sel >> 16);
    let t1 = prmt(l1, h1, hs >> 16);
    (prmt(t0, t1, 0x6420), prmt(t0, t1, 0x7531))
}

#[inline(always)]
unsafe fn ldg_u32x4(p: *const u8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, p = in(reg64) p as usize,
        options(pure, readonly, nostack),
    );
    [a, b, c, d]
}

/// Quantize `n_blocks` blocks of 16 floats to int8 with a per-block scale (`xd = amax / 127`).
/// One thread per block: grid `ceil(n_blocks / 128)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_quant16_f32(xq: *mut u8, xd: *mut f32, x: *const f32, n_blocks: u32) {
    let b = _block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32;
    if b >= n_blocks {
        return;
    }
    let p = x.add(b as usize * 16);
    let mut v = [0.0f32; 16];
    let mut amax = 0.0f32;
    let mut i = 0;
    while i < 4 {
        let f = ldg_f4(p.add(i * 4));
        let mut j = 0;
        while j < 4 {
            v[i * 4 + j] = f[j];
            let a = if f[j] < 0.0 { -f[j] } else { f[j] };
            if a > amax {
                amax = a;
            }
            j += 1;
        }
        i += 1;
    }
    let d = amax / 127.0;
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    *xd.add(b as usize) = d;
    let mut w = [0u32; 4];
    i = 0;
    while i < 16 {
        let sc = v[i] * id;
        let q = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
        w[i >> 2] |= ((q.clamp(-127, 127) as u32) & 0xff) << (8 * (i & 3) as u32);
        i += 1;
    }
    *(xq.add(b as usize * 16) as *mut [u32; 4]) = w;
}

/// Fully unrolled constant-index loop (keeps the small fragment arrays in registers, not `.local`).
macro_rules! un {
    ($i:ident < $lim:expr => $body:block) => {
        un!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

/// Int8-activation NVFP4 dot products of `R` weight rows with `R` activation vectors (`xq[r]`, `xd[r]`).
/// Same lane / sub-block walk as [`nv_dot_rows`].
#[inline(always)]
unsafe fn nv_dot_rows_q<const R: usize>(
    rows: [*const u8; R],
    xq: [*const u8; R],
    xd: [*const f32; R],
    n_in: u32,
    lane: u32,
) -> [f32; R] {
    let nsb = n_in / 16;
    let mut acc = [0.0f32; R];
    let mut base = lane;
    while base < nsb {
        let mut sc = [[0u32; U]; R];
        let mut w0 = [[0u32; U]; R];
        let mut w1 = [[0u32; U]; R];
        let mut valid = [false; U];
        let mut idxs = [0u32; U];
        un!(u < U => {
            let idx = base + 32 * u as u32;
            valid[u] = idx < nsb;
            idxs[u] = if idx < nsb { idx } else { base };
        });
        un!(r < R => {
            un!(u < U => {
                let idx = idxs[u];
                let b = rows[r].add((idx >> 2) as usize * 36);
                let s = (idx & 3) as usize;
                sc[r][u] = *b.add(s) as u32;
                let q = b.add(4 + s * 8);
                w0[r][u] = ldg_u32(q);
                w1[r][u] = ldg_u32(q.add(4));
            });
        });
        un!(r < R => {
            un!(u < U => {
                if valid[u] {
                    let idx = idxs[u] as usize;
                    let x = ldg_u32x4(xq[r].add(idx * 16));
                    let dx = *xd[r].add(idx);
                    let (l0, h0) = fp4_expand(w0[r][u]);
                    let (l1, h1) = fp4_expand(w1[r][u]);
                    let mut t = dp4a(x[0], l0, 0);
                    t = dp4a(x[1], l1, t);
                    t = dp4a(x[2], h0, t);
                    t = dp4a(x[3], h1, t);
                    acc[r] += t as f32 * (math::ue4m3_half(sc[r][u] as u8) * dx);
                }
            });
        });
        base += 32 * U as u32;
    }
    acc
}

/// Hardware `tanh.approx.f32` (PTX 7.0+ / sm_75+, ~10x fewer instructions than `libm_tanhf`).
#[inline(always)]
unsafe fn fast_tanhf(x: f32) -> f32 {
    let r: f32;
    core::arch::asm!("tanh.approx.f32 {0}, {1};", out(reg32) r, in(reg32) x, options(pure, nomem, nostack));
    r
}

/// Int8-activation NVFP4 dot products of 4 weight rows sharing one activation vector (`xq`, `xd`).
/// Loads `xq`/`xd` once per sub-block instead of four times; `NU` sets the unroll factor.
#[inline(always)]
unsafe fn nv_dot_4rows_same_x_q_u<const NU: usize>(
    rows: [*const u8; 4],
    xq: *const u8,
    xd: *const f32,
    n_in: u32,
    lane: u32,
) -> [f32; 4] {
    let nsb = n_in / 16;
    let mut acc = [0.0f32; 4];
    let mut base = lane;
    while base < nsb {
        let mut sc = [[0u32; NU]; 4];
        let mut w0 = [[0u32; NU]; 4];
        let mut w1 = [[0u32; NU]; 4];
        let mut valid = [false; NU];
        let mut idxs = [0u32; NU];
        un!(u < NU => {
            let idx = base + 32 * u as u32;
            valid[u] = idx < nsb;
            idxs[u] = if idx < nsb { idx } else { base };
        });
        un!(r < 4 => {
            un!(u < NU => {
                let idx = idxs[u];
                let b = rows[r].add((idx >> 2) as usize * 36);
                let s = (idx & 3) as usize;
                sc[r][u] = *b.add(s) as u32;
                let q = b.add(4 + s * 8);
                w0[r][u] = ldg_u32(q);
                w1[r][u] = ldg_u32(q.add(4));
            });
        });
        un!(u < NU => {
            if valid[u] {
                let idx = idxs[u] as usize;
                let x = ldg_u32x4(xq.add(idx * 16));
                let dx = *xd.add(idx);
                un!(r < 4 => {
                    let (l0, h0) = fp4_expand(w0[r][u]);
                    let (l1, h1) = fp4_expand(w1[r][u]);
                    let mut t = dp4a(x[0], l0, 0);
                    t = dp4a(x[1], l1, t);
                    t = dp4a(x[2], h0, t);
                    t = dp4a(x[3], h1, t);
                    acc[r] += t as f32 * (math::ue4m3_half(sc[r][u] as u8) * dx);
                });
            }
        });
        base += 32 * NU as u32;
    }
    acc
}

#[inline(always)]
unsafe fn nv_dot_4rows_same_x_q(rows: [*const u8; 4], xq: *const u8, xd: *const f32, n_in: u32, lane: u32) -> [f32; 4] {
    nv_dot_4rows_same_x_q_u::<U>(rows, xq, xd, n_in, lane)
}

/// [`ink_moe_up_f32`] for NVFP4 experts with int8 activations (`xq[tok, n_in]`, `xd[tok, n_in / 16]`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_up_q_f32(
    mid: *mut f32,
    xq: *const u8,
    xd: *const f32,
    ids: *const u32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    beta: f32,
    lin_beta: f32,
) {
    let pair = _block_idx_y() as u32;
    let tok = (pair / top_k) as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let i0 = _block_idx_x() as u32 * 16 + (t >> 5) * 2;
    if i0 >= n_ff {
        return;
    }
    let e = *ids.add(pair as usize) as usize;
    let base = *eptrs.add(e) as *const u8;
    let s = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let rb = (n_in as usize / 64) * 36;
    let (xqr, xdr) = (xq.add(tok * n_in as usize), xd.add(tok * (n_in as usize / 16)));
    let i1 = if i0 + 1 < n_ff { i0 + 1 } else { i0 };
    let rows = [
        base.add(i0 as usize * rb),
        base.add((n_ff + i0) as usize * rb),
        base.add(i1 as usize * rb),
        base.add((n_ff + i1) as usize * rb),
    ];
    let a = nv_dot_4rows_same_x_q(rows, xqr, xdr, n_in, lane);
    let (g0, u0, g1, u1) = (warp_sum(a[0]), warp_sum(a[1]), warp_sum(a[2]), warp_sum(a[3]));
    if lane == 0 {
        let o = mid.add(pair as usize * n_ff as usize);
        let (g, u) = (g0 * s, u0 * s);
        let act = beta * fast_tanhf(g / beta) * math::sigmoid_one(g);
        let uv = if lin_beta > 0.0 { lin_beta * fast_tanhf(u / lin_beta) } else { u };
        *o.add(i0 as usize) = act * uv;
        if i1 != i0 {
            let (g, u) = (g1 * s, u1 * s);
            let act = beta * fast_tanhf(g / beta) * math::sigmoid_one(g);
            let uv = if lin_beta > 0.0 { lin_beta * fast_tanhf(u / lin_beta) } else { u };
            *o.add(i1 as usize) = act * uv;
        }
    }
}

/// [`ink_moe_down_f32`] for NVFP4 experts with int8 activations (`mq[pair, n_in]`, `md[pair, n_in / 16]`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_down_q_f32(
    out: *mut f32,
    mq: *const u8,
    md: *const f32,
    ids: *const u32,
    wts: *const f32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    h: u32,
    top_k: u32,
) {
    let tok = _block_idx_y() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r = _block_idx_x() as u32 * 8 + (t >> 5);
    if r >= h {
        return;
    }
    let rb = (n_in as usize / 64) * 36;
    let mut total = 0.0f32;
    let mut k0 = 0;
    while k0 < top_k {
        let mut rows = [core::ptr::null::<u8>(); 4];
        let mut xs = [core::ptr::null::<u8>(); 4];
        let mut ds = [core::ptr::null::<f32>(); 4];
        let mut coef = [0.0f32; 4];
        un!(j < 4 => {
            let kj = k0 + j as u32;
            let kk = if kj < top_k { kj } else { k0 };
            let pair = (tok * top_k + kk) as usize;
            let e = *ids.add(pair) as usize;
            rows[j] = (*eptrs.add(e) as *const u8).add(r as usize * rb);
            xs[j] = mq.add(pair * n_in as usize);
            ds[j] = md.add(pair * (n_in as usize / 16));
            let sc = if escale.is_null() { 1.0 } else { *escale.add(e) };
            coef[j] = if kj < top_k { sc * *wts.add(pair) } else { 0.0 };
        });
        let a = nv_dot_rows_q::<4>(rows, xs, ds, n_in, lane);
        total += a[0] * coef[0] + a[1] * coef[1] + a[2] * coef[2] + a[3] * coef[3];
        k0 += 4;
    }
    total = warp_sum(total);
    if lane == 0 {
        *out.add(tok as usize * h as usize + r as usize) = total;
    }
}

// ---------------------------------------------------------------------------------------------
// Expert-grouped decode kernels: every active expert's weights are read once for all of its tokens
// (pairs sorted by expert, `moe_mmvq_align`), up to 4 tokens per pass (more tokens loop).
// ---------------------------------------------------------------------------------------------

#[inline(always)]
unsafe fn shfl_xor_f(v: f32, off: u32) -> f32 {
    f32::from_bits(shfl_bfly_u(v.to_bits(), off))
}

/// Sum 16 per-lane values across the warp with 16 shuffles (transposed butterfly). Returns the fully
/// reduced value of index `((lane >> 1) & 15)`; lanes `2k` and `2k + 1` hold the same value.
#[inline(always)]
unsafe fn reduce16(v: [f32; 16], lane: u32) -> f32 {
    let mut a = [0.0f32; 8];
    let hi = lane & 16 != 0;
    un!(i < 8 => {
        let (keep, send) = if hi { (v[i + 8], v[i]) } else { (v[i], v[i + 8]) };
        a[i] = keep + shfl_xor_f(send, 16);
    });
    let mut b = [0.0f32; 4];
    let hi = lane & 8 != 0;
    un!(i < 4 => {
        let (keep, send) = if hi { (a[i + 4], a[i]) } else { (a[i], a[i + 4]) };
        b[i] = keep + shfl_xor_f(send, 8);
    });
    let mut c = [0.0f32; 2];
    let hi = lane & 4 != 0;
    un!(i < 2 => {
        let (keep, send) = if hi { (b[i + 2], b[i]) } else { (b[i], b[i + 2]) };
        c[i] = keep + shfl_xor_f(send, 4);
    });
    let hi = lane & 2 != 0;
    let (keep, send) = if hi { (c[1], c[0]) } else { (c[0], c[1]) };
    let d = keep + shfl_xor_f(send, 2);
    d + shfl_xor_f(d, 1)
}

/// Dot products of 4 weight rows with up to 4 activation vectors (`nt` valid); result index `j * 4 + r`.
#[inline(always)]
unsafe fn nv_dot_g(
    rows: [*const u8; 4],
    xq: [*const u8; 4],
    xd: [*const f32; 4],
    nt: u32,
    n_in: u32,
    lane: u32,
) -> [f32; 16] {
    let nsb = n_in / 16;
    let mut acc = [0.0f32; 16];
    let mut base = lane;
    while base < nsb {
        let mut sc = [[0u32; U]; 4];
        let mut w0 = [[0u32; U]; 4];
        let mut w1 = [[0u32; U]; 4];
        let mut valid = [false; U];
        let mut idxs = [0u32; U];
        un!(u < U => {
            let idx = base + 32 * u as u32;
            valid[u] = idx < nsb;
            idxs[u] = if idx < nsb { idx } else { base };
        });
        un!(r < 4 => {
            un!(u < U => {
                let idx = idxs[u];
                let b = rows[r].add((idx >> 2) as usize * 36);
                let s = (idx & 3) as usize;
                sc[r][u] = *b.add(s) as u32;
                let q = b.add(4 + s * 8);
                w0[r][u] = ldg_u32(q);
                w1[r][u] = ldg_u32(q.add(4));
            });
        });
        un!(u < U => {
            if valid[u] {
                let idx = idxs[u] as usize;
                let mut l0 = [0u32; 4];
                let mut l1 = [0u32; 4];
                let mut h0 = [0u32; 4];
                let mut h1 = [0u32; 4];
                let mut sf = [0.0f32; 4];
                un!(r < 4 => {
                    let (a, b) = fp4_expand(w0[r][u]);
                    let (c, d) = fp4_expand(w1[r][u]);
                    l0[r] = a;
                    h0[r] = b;
                    l1[r] = c;
                    h1[r] = d;
                    sf[r] = math::ue4m3_half(sc[r][u] as u8);
                });
                un!(j < 4 => {
                    if (j as u32) < nt {
                        let x = ldg_u32x4(xq[j].add(idx * 16));
                        let dx = *xd[j].add(idx);
                        un!(r < 4 => {
                            let mut t = dp4a(x[0], l0[r], 0);
                            t = dp4a(x[1], l1[r], t);
                            t = dp4a(x[2], h0[r], t);
                            t = dp4a(x[3], h1[r], t);
                            acc[j * 4 + r] += t as f32 * (sf[r] * dx);
                        });
                    }
                });
            }
        });
        base += 32 * U as u32;
    }
    acc
}

#[inline(always)]
unsafe fn ldg_u16(p: *const u8) -> u32 {
    let r: u32;
    core::arch::asm!(
        "{{ .reg .u16 h; ld.global.nc.u16 h, [{p}]; cvt.u32.u16 {r}, h; }}",
        r = out(reg32) r, p = in(reg64) p as usize,
        options(pure, readonly, nostack),
    );
    r
}

/// 4-byte load from a 2-byte aligned address.
#[inline(always)]
unsafe fn ldg_u32_b2(p: *const u8) -> u32 {
    let a = (p as usize & !3) as *const u8;
    let lo = ldg_u32(a);
    if (p as usize) & 2 != 0 {
        let hi = ldg_u32(a.add(4));
        (lo >> 16) | (hi << 16)
    } else {
        lo
    }
}

/// [`nv_dot_g`] for Q8_0 weights (34 B / 32 elements): a lane owns 4 consecutive elements of one block.
#[inline(always)]
unsafe fn q8_dot_g(
    rows: [*const u8; 4],
    xq: [*const u8; 4],
    xd: [*const f32; 4],
    nt: u32,
    n_in: u32,
    lane: u32,
) -> [f32; 16] {
    let nblk = n_in / 32;
    let sl = (lane & 7) as usize * 4;
    let mut acc = [0.0f32; 16];
    let mut blk = lane >> 3;
    while blk < nblk {
        let mut x4 = [0u32; 4];
        let mut dx = [0.0f32; 4];
        un!(j < 4 => {
            if (j as u32) < nt {
                x4[j] = ldg_u32(xq[j].add(blk as usize * 32 + sl));
                dx[j] = *xd[j].add(blk as usize * 2 + (sl >> 4));
            }
        });
        let mut w4 = [0u32; 4];
        let mut dw = [0.0f32; 4];
        un!(r < 4 => {
            let b = rows[r].add(blk as usize * 34);
            let d = ldg_u16(b);
            dw[r] = math::f16_to_f32(d as u8, (d >> 8) as u8);
            w4[r] = ldg_u32_b2(b.add(2 + sl));
        });
        un!(j < 4 => {
            if (j as u32) < nt {
                un!(r < 4 => {
                    acc[j * 4 + r] += dp4a(x4[j], w4[r], 0) as f32 * (dw[r] * dx[j]);
                });
            }
        });
        blk += 4;
    }
    acc
}

/// [`nv_dot_g`] for Q5_K weights (176 B / 256 elements): a lane owns 4 consecutive elements of one 32-block.
#[inline(always)]
unsafe fn q5k_dot_g(
    rows: [*const u8; 4],
    xq: [*const u8; 4],
    xd: [*const f32; 4],
    nt: u32,
    n_in: u32,
    lane: u32,
) -> [f32; 16] {
    let nblk = n_in / 32;
    let l0 = (lane & 7) as usize * 4;
    let mut acc = [0.0f32; 16];
    let mut blk = lane >> 3;
    while blk < nblk {
        let sb = (blk >> 3) as usize;
        let is = (blk & 7) as usize;
        let chunk = is >> 1;
        let high = (is & 1) as u32 * 4;
        let mut x4 = [0u32; 4];
        let mut dx = [0.0f32; 4];
        let mut sq = [0i32; 4];
        un!(j < 4 => {
            if (j as u32) < nt {
                x4[j] = ldg_u32(xq[j].add(blk as usize * 32 + l0));
                dx[j] = *xd[j].add(blk as usize * 2 + (l0 >> 4));
                sq[j] = dp4a(x4[j], 0x0101_0101, 0);
            }
        });
        let mut w4 = [0u32; 4];
        let mut dw = [0.0f32; 4];
        let mut dm = [0.0f32; 4];
        un!(r < 4 => {
            let wsb = rows[r].add(sb * 176);
            let dd = ldg_u32(wsb);
            let hb4 = ldg_u32(wsb.add(16 + l0));
            let raw4 = ldg_u32(wsb.add(48 + chunk * 32 + l0));
            w4[r] = ((raw4 >> high) & 0x0f0f_0f0f) | (((hb4 >> is as u32) & 0x0101_0101) << 4);
            let d = math::f16_to_f32(dd as u8, (dd >> 8) as u8);
            let dmin = math::f16_to_f32((dd >> 16) as u8, (dd >> 24) as u8);
            let (sc, m) = math::scale_min_k4_ptr(wsb.add(4), is);
            dw[r] = d * sc as f32;
            dm[r] = dmin * m as f32;
        });
        un!(j < 4 => {
            if (j as u32) < nt {
                un!(r < 4 => {
                    let t = dp4a(x4[j], w4[r], 0);
                    acc[j * 4 + r] += dx[j] * (dw[r] * t as f32 - dm[r] * sq[j] as f32);
                });
            }
        });
        blk += 4;
    }
    acc
}

#[inline(always)]
unsafe fn dot_g(
    ty: u32,
    rows: [*const u8; 4],
    xq: [*const u8; 4],
    xd: [*const f32; 4],
    nt: u32,
    n_in: u32,
    lane: u32,
) -> [f32; 16] {
    if ty == 44 {
        nv_dot_g(rows, xq, xd, nt, n_in, lane)
    } else if ty == 8 {
        q8_dot_g(rows, xq, xd, nt, n_in, lane)
    } else {
        q5k_dot_g(rows, xq, xd, nt, n_in, lane)
    }
}

#[inline(always)]
unsafe fn sel4<T: Copy>(a: [T; 4], i: u32) -> T {
    if i == 0 {
        a[0]
    } else if i == 1 {
        a[1]
    } else if i == 2 {
        a[2]
    } else {
        a[3]
    }
}

/// Grouped [`ink_moe_up_q_f32`]: grid `(ceil(n_ff / 16), n_slots)`, block 256; slot `y` is the `y`-th active
/// expert (`active[y]`, early exit past `*n_active`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_up_g_f32(
    mid: *mut f32,
    xq: *const u8,
    xd: *const f32,
    sorted: *const u32,
    offs: *const u32,
    counts: *const u32,
    active: *const u32,
    n_active: *const u32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    ty: u32,
    beta: f32,
    lin_beta: f32,
) {
    let slot = _block_idx_y() as u32;
    if slot >= *n_active {
        return;
    }
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let i0 = _block_idx_x() as u32 * 16 + (t >> 5) * 2;
    if i0 >= n_ff {
        return;
    }
    let e = *active.add(slot as usize) as usize;
    let cnt = *counts.add(e);
    let off = *offs.add(e);
    let base = *eptrs.add(e) as *const u8;
    let s = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let i1 = if i0 + 1 < n_ff { i0 + 1 } else { i0 };
    let rows = [
        base.add(i0 as usize * rb),
        base.add((n_ff + i0) as usize * rb),
        base.add(i1 as usize * rb),
        base.add((n_ff + i1) as usize * rb),
    ];
    let v = (lane >> 1) & 15;
    let (jj, ifl, upf) = (v >> 2, (v >> 1) & 1, v & 1);
    let mut g = 0u32;
    while g < cnt {
        let nt = if cnt - g < 4 { cnt - g } else { 4 };
        let mut pr = [0u32; 4];
        let mut xs = [core::ptr::null::<u8>(); 4];
        let mut ds = [core::ptr::null::<f32>(); 4];
        un!(j < 4 => {
            let p = if (j as u32) < nt { *sorted.add((off + g) as usize + j) } else { *sorted.add(off as usize + g as usize) };
            pr[j] = p;
            let tok = (p / top_k) as usize;
            xs[j] = xq.add(tok * n_in as usize);
            ds[j] = xd.add(tok * (n_in as usize / 16));
        });
        let acc = dot_g(ty, rows, xs, ds, nt, n_in, lane);
        let val = reduce16(acc, lane);
        let partner = shfl_xor_f(val, 2);
        if upf == 0 && lane & 1 == 0 && jj < nt && (ifl == 0 || i1 != i0) {
            let (gv, uv0) = (val * s, partner * s);
            let act = beta * fast_tanhf(gv / beta) * math::sigmoid_one(gv);
            let uv = if lin_beta > 0.0 { lin_beta * fast_tanhf(uv0 / lin_beta) } else { uv0 };
            *mid.add(sel4(pr, jj) as usize * n_ff as usize + (i0 + ifl) as usize) = act * uv;
        }
        g += 4;
    }
}

/// Grouped down projection: writes `y[pair, h] = expert_scale * w_pair * (W_e mid[pair])` (no accumulation; the
/// per-token expert sum is [`ink_moe_sum_f32`]). Grid `(ceil(h / 32), n_slots)`, block 256 (warp = 4 rows).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_down_g_f32(
    y: *mut f32,
    mq: *const u8,
    md: *const f32,
    sorted: *const u32,
    offs: *const u32,
    counts: *const u32,
    active: *const u32,
    n_active: *const u32,
    wts: *const f32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    let slot = _block_idx_y() as u32;
    if slot >= *n_active {
        return;
    }
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r0 = _block_idx_x() as u32 * 32 + (t >> 5) * 4;
    if r0 >= h {
        return;
    }
    let e = *active.add(slot as usize) as usize;
    let cnt = *counts.add(e);
    let off = *offs.add(e);
    let base = *eptrs.add(e) as *const u8;
    let s = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let rows = [
        base.add(r0 as usize * rb),
        base.add((r0 + 1).min(h - 1) as usize * rb),
        base.add((r0 + 2).min(h - 1) as usize * rb),
        base.add((r0 + 3).min(h - 1) as usize * rb),
    ];
    let v = (lane >> 1) & 15;
    let (jj, rr) = (v >> 2, v & 3);
    let mut g = 0u32;
    while g < cnt {
        let nt = if cnt - g < 4 { cnt - g } else { 4 };
        let mut pr = [0u32; 4];
        let mut xs = [core::ptr::null::<u8>(); 4];
        let mut ds = [core::ptr::null::<f32>(); 4];
        un!(j < 4 => {
            let p = if (j as u32) < nt { *sorted.add((off + g) as usize + j) } else { *sorted.add(off as usize + g as usize) };
            pr[j] = p;
            xs[j] = mq.add(p as usize * n_in as usize);
            ds[j] = md.add(p as usize * (n_in as usize / 16));
        });
        let acc = dot_g(ty, rows, xs, ds, nt, n_in, lane);
        let val = reduce16(acc, lane);
        if lane & 1 == 0 && jj < nt && r0 + rr < h {
            let p = sel4(pr, jj) as usize;
            *y.add(p * h as usize + (r0 + rr) as usize) = val * s * *wts.add(p);
        }
        g += 4;
    }
}

// ---------------------------------------------------------------------------------------------
// Shared-memory staged grouped NVFP4 kernels (decode). A block `cp.async`-copies its whole weight tile (contiguous
// GGUF rows, every byte in flight at once) into shared memory, then runs the same dp4a math from there. This keeps
// the DRAM queue full independent of the per-lane load/compute interleave of [`nv_dot_g`].
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_u32_i(a: u32) -> u32 {
    let r: u32;
    core::arch::asm!("ld.shared.u32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) a, options(nostack));
    r
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_u8_i(a: u32) -> u32 {
    let r: u32;
    core::arch::asm!("{{ .reg .u16 h; ld.shared.u8 h, [{a}]; cvt.u32.u16 {r}, h; }}", r = out(reg32) r, a = in(reg32) a, options(nostack));
    r
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async8_i(dst: u32, src: usize) {
    core::arch::asm!("cp.async.ca.shared.global [{d}], [{s}], 8;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async_wait_all_i() {
    core::arch::asm!("cp.async.commit_group;", "cp.async.wait_all;", options(nostack));
}

/// [`nv_dot_g`] with the four weight rows read from shared memory (`rows[r]` = shared byte address).
#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn nv_dot_gs(
    rows: [u32; 4],
    xq: [*const u8; 4],
    xd: [*const f32; 4],
    nt: u32,
    n_in: u32,
    lane: u32,
) -> [f32; 16] {
    let nsb = n_in / 16;
    let mut acc = [0.0f32; 16];
    let mut base = lane;
    while base < nsb {
        let mut sc = [[0u32; U]; 4];
        let mut w0 = [[0u32; U]; 4];
        let mut w1 = [[0u32; U]; 4];
        let mut valid = [false; U];
        let mut idxs = [0u32; U];
        un!(u < U => {
            let idx = base + 32 * u as u32;
            valid[u] = idx < nsb;
            idxs[u] = if idx < nsb { idx } else { base };
        });
        un!(r < 4 => {
            un!(u < U => {
                let idx = idxs[u];
                let b = rows[r] + (idx >> 2) * 36;
                let s = idx & 3;
                sc[r][u] = lds_u8_i(b + s);
                let q = b + 4 + s * 8;
                w0[r][u] = lds_u32_i(q);
                w1[r][u] = lds_u32_i(q + 4);
            });
        });
        un!(u < U => {
            if valid[u] {
                let idx = idxs[u] as usize;
                let mut l0 = [0u32; 4];
                let mut l1 = [0u32; 4];
                let mut h0 = [0u32; 4];
                let mut h1 = [0u32; 4];
                let mut sf = [0.0f32; 4];
                un!(r < 4 => {
                    let (a, b) = fp4_expand(w0[r][u]);
                    let (c, d) = fp4_expand(w1[r][u]);
                    l0[r] = a;
                    h0[r] = b;
                    l1[r] = c;
                    h1[r] = d;
                    sf[r] = math::ue4m3_half(sc[r][u] as u8);
                });
                un!(j < 4 => {
                    if (j as u32) < nt {
                        let x = ldg_u32x4(xq[j].add(idx * 16));
                        let dx = *xd[j].add(idx);
                        un!(r < 4 => {
                            let mut t = dp4a(x[0], l0[r], 0);
                            t = dp4a(x[1], l1[r], t);
                            t = dp4a(x[2], h0[r], t);
                            t = dp4a(x[3], h1[r], t);
                            acc[j * 4 + r] += t as f32 * (sf[r] * dx);
                        });
                    }
                });
            }
        });
        base += 32 * U as u32;
    }
    acc
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_u16_i(a: u32) -> u32 {
    let r: u32;
    core::arch::asm!("{{ .reg .u16 h; ld.shared.u16 h, [{a}]; cvt.u32.u16 {r}, h; }}", r = out(reg32) r, a = in(reg32) a, options(nostack));
    r
}

/// 4-byte shared load from a 2-byte aligned address.
#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_u32_b2(a: u32) -> u32 {
    let al = a & !3;
    let lo = lds_u32_i(al);
    if a & 2 != 0 {
        let hi = lds_u32_i(al + 4);
        (lo >> 16) | (hi << 16)
    } else {
        lo
    }
}

/// [`q8_dot_g`] with the four weight rows read from shared memory.
#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn q8_dot_gs(
    rows: [u32; 4],
    xq: [*const u8; 4],
    xd: [*const f32; 4],
    nt: u32,
    n_in: u32,
    lane: u32,
) -> [f32; 16] {
    let nblk = n_in / 32;
    let sl = (lane & 7) * 4;
    let mut acc = [0.0f32; 16];
    let mut blk = lane >> 3;
    while blk < nblk {
        let mut x4 = [0u32; 4];
        let mut dx = [0.0f32; 4];
        un!(j < 4 => {
            if (j as u32) < nt {
                x4[j] = ldg_u32(xq[j].add(blk as usize * 32 + sl as usize));
                dx[j] = *xd[j].add(blk as usize * 2 + (sl >> 4) as usize);
            }
        });
        let mut w4 = [0u32; 4];
        let mut dw = [0.0f32; 4];
        un!(r < 4 => {
            let b = rows[r] + blk * 34;
            let d = lds_u16_i(b);
            dw[r] = math::f16_to_f32(d as u8, (d >> 8) as u8);
            w4[r] = lds_u32_b2(b + 2 + sl);
        });
        un!(j < 4 => {
            if (j as u32) < nt {
                un!(r < 4 => {
                    acc[j * 4 + r] += dp4a(x4[j], w4[r], 0) as f32 * (dw[r] * dx[j]);
                });
            }
        });
        blk += 4;
    }
    acc
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn dot_gs(
    ty: u32,
    rows: [u32; 4],
    xq: [*const u8; 4],
    xd: [*const f32; 4],
    nt: u32,
    n_in: u32,
    lane: u32,
) -> [f32; 16] {
    if ty == 44 {
        nv_dot_gs(rows, xq, xd, nt, n_in, lane)
    } else {
        q8_dot_gs(rows, xq, xd, nt, n_in, lane)
    }
}

#[cfg(feature = "mma")]
core::arch::global_asm!(".extern .shared .align 16 .b8 ink_moe_dyn[];");

/// Copy `n_rows` rows of `rb` bytes (`rb % 8 == 0`) into shared memory at `dst + r * rb`: with `extra_off == 0` the
/// rows are `first..` (clamped to `last`); otherwise the first half are `first..` and the second half
/// `extra_off + first..` (gate / up halves). All `nthr` threads of the block participate.
#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn stage_rows(
    dst: u32,
    base: *const u8,
    rb: u32,
    first: u32,
    last: u32,
    n_rows: u32,
    extra_off: u32,
    t: u32,
    nthr: u32,
) {
    let cpr = rb / 8;
    let total = n_rows * cpr;
    let half = if extra_off == 0 { n_rows } else { n_rows / 2 };
    let mut c = t;
    while c < total {
        let r = c / cpr;
        let k = c - r * cpr;
        let (grp, lr) = if r < half { (0, r) } else { (extra_off, r - half) };
        let mut row = first + lr;
        if row > last {
            row = last;
        }
        let row = row + grp;
        cp_async8_i(dst + r * rb + k * 8, base.add(row as usize * rb as usize + k as usize * 8) as usize);
        c += nthr;
    }
}

/// Shared-memory staged [`ink_moe_up_g_f32`] for NVFP4 (row bytes * 16 <= 20.7 KB): grid `(ceil(n_ff / 8), n_slots)`,
/// block 128 (4 warps x 2 intermediate rows).
#[cfg(feature = "mma")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_up_s_f32(
    mid: *mut f32,
    xq: *const u8,
    xd: *const f32,
    sorted: *const u32,
    offs: *const u32,
    counts: *const u32,
    active: *const u32,
    n_active: *const u32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    ty: u32,
    beta: f32,
    lin_beta: f32,
) {
    let slot = _block_idx_y() as u32;
    if slot >= *n_active {
        return;
    }
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let ff0 = _block_idx_x() as u32 * 8;
    let e = *active.add(slot as usize) as usize;
    let cnt = *counts.add(e);
    let off = *offs.add(e);
    let base = *eptrs.add(e) as *const u8;
    let s = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let rb = math::gguf_row_bytes(n_in as usize, ty) as u32;
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, ink_moe_dyn;", out(reg32) smem);
    // tile: 8 gate rows then 8 up rows
    stage_rows(smem, base, rb, ff0, n_ff - 1, 16, n_ff, t, 128);
    cp_async_wait_all_i();
    _syncthreads();
    let lw = (t >> 5) * 2;
    let i0 = ff0 + lw;
    if i0 >= n_ff {
        return;
    }
    let i1 = if i0 + 1 < n_ff { i0 + 1 } else { i0 };
    let rows = [smem + lw * rb, smem + (8 + lw) * rb, smem + (lw + 1) * rb, smem + (8 + lw + 1) * rb];
    let v = (lane >> 1) & 15;
    let (jj, ifl, upf) = (v >> 2, (v >> 1) & 1, v & 1);
    let mut g = 0u32;
    while g < cnt {
        let nt = if cnt - g < 4 { cnt - g } else { 4 };
        let mut pr = [0u32; 4];
        let mut xs = [core::ptr::null::<u8>(); 4];
        let mut ds = [core::ptr::null::<f32>(); 4];
        un!(j < 4 => {
            let p = if (j as u32) < nt { *sorted.add((off + g) as usize + j) } else { *sorted.add(off as usize + g as usize) };
            pr[j] = p;
            let tok = (p / top_k) as usize;
            xs[j] = xq.add(tok * n_in as usize);
            ds[j] = xd.add(tok * (n_in as usize / 16));
        });
        let acc = dot_gs(ty, rows, xs, ds, nt, n_in, lane);
        let val = reduce16(acc, lane);
        let partner = shfl_xor_f(val, 2);
        if upf == 0 && lane & 1 == 0 && jj < nt && (ifl == 0 || i1 != i0) {
            let (gv, uv0) = (val * s, partner * s);
            let act = beta * fast_tanhf(gv / beta) * math::sigmoid_one(gv);
            let uv = if lin_beta > 0.0 { lin_beta * fast_tanhf(uv0 / lin_beta) } else { uv0 };
            *mid.add(sel4(pr, jj) as usize * n_ff as usize + (i0 + ifl) as usize) = act * uv;
        }
        g += 4;
    }
}

/// Shared-memory staged [`ink_moe_down_g_f32`] for NVFP4: grid `(ceil(h / 16), n_slots)`, block 128 (warp = 4 rows).
#[cfg(feature = "mma")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_down_s_f32(
    y: *mut f32,
    mq: *const u8,
    md: *const f32,
    sorted: *const u32,
    offs: *const u32,
    counts: *const u32,
    active: *const u32,
    n_active: *const u32,
    wts: *const f32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    let slot = _block_idx_y() as u32;
    if slot >= *n_active {
        return;
    }
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let rb0 = _block_idx_x() as u32 * 16;
    let e = *active.add(slot as usize) as usize;
    let cnt = *counts.add(e);
    let off = *offs.add(e);
    let base = *eptrs.add(e) as *const u8;
    let s = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let rb = math::gguf_row_bytes(n_in as usize, ty) as u32;
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, ink_moe_dyn;", out(reg32) smem);
    stage_rows(smem, base, rb, rb0, h - 1, 16, 0, t, 128);
    cp_async_wait_all_i();
    _syncthreads();
    let lw = (t >> 5) * 4;
    let r0 = rb0 + lw;
    if r0 >= h {
        return;
    }
    let rows = [smem + lw * rb, smem + (lw + 1) * rb, smem + (lw + 2) * rb, smem + (lw + 3) * rb];
    let v = (lane >> 1) & 15;
    let (jj, rr) = (v >> 2, v & 3);
    let mut g = 0u32;
    while g < cnt {
        let nt = if cnt - g < 4 { cnt - g } else { 4 };
        let mut pr = [0u32; 4];
        let mut xs = [core::ptr::null::<u8>(); 4];
        let mut ds = [core::ptr::null::<f32>(); 4];
        un!(j < 4 => {
            let p = if (j as u32) < nt { *sorted.add((off + g) as usize + j) } else { *sorted.add(off as usize + g as usize) };
            pr[j] = p;
            xs[j] = mq.add(p as usize * n_in as usize);
            ds[j] = md.add(p as usize * (n_in as usize / 16));
        });
        let acc = dot_gs(ty, rows, xs, ds, nt, n_in, lane);
        let val = reduce16(acc, lane);
        if lane & 1 == 0 && jj < nt && r0 + rr < h {
            let p = sel4(pr, jj) as usize;
            *y.add(p * h as usize + (r0 + rr) as usize) = val * s * *wts.add(p);
        }
        g += 4;
    }
}

/// `out[tok, j] = sum_k y[tok * top_k + k, j]`. Grid `(ceil(h / 256), m)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_sum_f32(out: *mut f32, y: *const f32, top_k: u32, h: u32) {
    let j = _block_idx_x() as u32 * 256 + _thread_idx_x() as u32;
    let tok = _block_idx_y() as u32;
    if j >= h {
        return;
    }
    let mut a = 0.0f32;
    let mut k = 0;
    while k < top_k {
        a += *y.add(((tok * top_k + k) * h + j) as usize);
        k += 1;
    }
    *out.add((tok * h + j) as usize) = a;
}

// ---------------------------------------------------------------------------------------------
// Split-KV decode attention (head_dim 128, n_rel <= 32, gqa <= 4): one block per (split, kv head, token),
// warp-per-key coalesced K reads (4 dims per lane), relative bias folded into the warp reduction.
// ---------------------------------------------------------------------------------------------

const AD_TILE: u32 = 32;
/// Floats per split partial: running max, denominator, 128 accumulator dims (padded to 132).
pub const AD_PART: usize = 132;

#[inline(always)]
unsafe fn kv4(pool: *const u8, elem: usize, dtype: u32) -> [f32; 4] {
    if dtype >= 2 {
        let w = ldg_u32(pool.add(elem));
        [
            math::e4m3_to_f32(w as u8),
            math::e4m3_to_f32((w >> 8) as u8),
            math::e4m3_to_f32((w >> 16) as u8),
            math::e4m3_to_f32((w >> 24) as u8),
        ]
    } else {
        [
            math::read_kv_elem(pool, elem, dtype),
            math::read_kv_elem(pool, elem + 1, dtype),
            math::read_kv_elem(pool, elem + 2, dtype),
            math::read_kv_elem(pool, elem + 3, dtype),
        ]
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_attn_dec_f32(
    part: *mut f32,
    q: *const f32,
    r_cur: *const f32,
    sinks: *const f32,
    rel_bias: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_tables: *const u32,
    tok_item: *const u32,
    tok_pos: *const u32,
    max_blocks: u32,
    block_size: u32,
    n_q: u32,
    n_kv: u32,
    n_rel: u32,
    n_extent: u32,
    window: u32,
    scale: f32,
    kv_dtype: u32,
    n_splits: u32,
) {
    let sp = _block_idx_x() as u32;
    let kvh = _block_idx_y() as u32;
    let tok = _block_idx_z() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    let sm: *mut f32;
    core::arch::asm!(
        ".shared .align 8 .b8 ink_attd_smem[1920];",
        "cvta.shared.u64 {0}, ink_attd_smem;",
        out(reg64) sm,
    );
    let sl = sm.add(4 * 32) as *mut u32; // [32] slots
    let pb = sm.add(4 * 32 + 32); // [4][32] softmax weights
    let item = *tok_item.add(tok as usize) as usize;
    let pos = *tok_pos.add(tok as usize) as usize;
    let win = window as usize;
    let k_start = if win > 0 && pos + 1 > win { pos + 1 - win } else { 0 };
    let k_end = pos + 1;
    let len = k_end - k_start;
    let chunk = (len + n_splits as usize - 1) / n_splits as usize;
    let lo = k_start + sp as usize * chunk;
    if lo >= k_end {
        return;
    }
    let hi = if lo + chunk < k_end { lo + chunk } else { k_end };
    let g = n_q / n_kv;
    let kv_dim = n_kv as usize * 128;
    let bt = block_tables.add(item * max_blocks as usize);
    let nr = n_rel;
    let mut q4 = [[0.0f32; 4]; 4];
    let mut rs = [0.0f32; 4];
    let mut sk = [0.0f32; 4];
    un!(h < 4 => {
        if (h as u32) < g {
            let qh = (kvh * g) as usize + h;
            q4[h] = *(q.add((tok as usize * n_q as usize + qh) * 128 + lane as usize * 4) as *const [f32; 4]);
            rs[h] = if lane < nr { *r_cur.add((tok as usize * n_q as usize + qh) * nr as usize + lane as usize) } else { 0.0 };
            sk[h] = *sinks.add(tok as usize * n_q as usize + qh);
        }
    });
    let mut m_run = [-3.0e38f32; 4];
    let mut l_run = [0.0f32; 4];
    let mut acc = [0.0f32; 4];
    let mut base = lo;
    while base < hi {
        let nk = if hi - base < AD_TILE as usize { (hi - base) as u32 } else { AD_TILE };
        let mut i = warp;
        while i < nk {
            let j = base + i as usize;
            let slot = *bt.add(j / block_size as usize) as usize * block_size as usize + j % block_size as usize;
            if lane == 0 {
                *sl.add(i as usize) = slot as u32;
            }
            let k = kv4(k_pool, slot * kv_dim + kvh as usize * 128 + lane as usize * 4, kv_dtype);
            let dist = pos - j;
            let rbp = if lane < nr && (dist as u32) < n_extent {
                *rel_bias.add(dist * nr as usize + lane as usize)
            } else {
                0.0
            };
            un!(h < 4 => {
                if (h as u32) < g {
                    let d = q4[h][0] * k[0] + q4[h][1] * k[1] + q4[h][2] * k[2] + q4[h][3] * k[3];
                    let sc = warp_sum(d * scale + rbp * rs[h]);
                    if lane == 0 {
                        *sm.add(h * 32 + i as usize) = sc - sk[h];
                    }
                }
            });
            i += 4;
        }
        _syncthreads();
        // Softmax weights for the tile: thread `i < nk` owns key `i` per head (one expf per key and head).
        un!(h < 4 => {
            if (h as u32) < g {
                let mut tmax = -3.0e38f32;
                let mut i = 0;
                while i < nk {
                    let v = *sm.add(h * 32 + i as usize);
                    if v > tmax {
                        tmax = v;
                    }
                    i += 1;
                }
                let m_new = if tmax > m_run[h] { tmax } else { m_run[h] };
                let corr = math::expf(m_run[h] - m_new);
                acc[h] *= corr;
                l_run[h] *= corr;
                m_run[h] = m_new;
                if t < nk {
                    *pb.add(h * 32 + t as usize) = math::expf(*sm.add(h * 32 + t as usize) - m_new);
                }
            }
        });
        _syncthreads();
        // V is read once per key and shared by all GQA heads.
        let mut i = 0u32;
        while i < nk {
            let n4 = if nk - i < 4 { nk - i } else { 4 };
            let mut vv = [0.0f32; 4];
            un!(u < 4 => {
                if (u as u32) < n4 {
                    vv[u] = math::read_kv_elem(v_pool, *sl.add((i + u as u32) as usize) as usize * kv_dim + kvh as usize * 128 + t as usize, kv_dtype);
                }
            });
            un!(h < 4 => {
                if (h as u32) < g {
                    un!(u < 4 => {
                        if (u as u32) < n4 {
                            let p = *pb.add(h * 32 + (i + u as u32) as usize);
                            acc[h] += p * vv[u];
                            l_run[h] += p;
                        }
                    });
                }
            });
            i += 4;
        }
        _syncthreads();
        base += AD_TILE as usize;
    }
    un!(h < 4 => {
        if (h as u32) < g {
            let qh = (kvh * g) as usize + h;
            let o = part.add(((tok as usize * n_q as usize + qh) * n_splits as usize + sp as usize) * AD_PART);
            *o.add(4 + t as usize) = acc[h];
            if t == 0 {
                *o = m_run[h];
                *o.add(1) = l_run[h];
            }
        }
    });
}

/// Merge the split partials (and the implicit zero sink logit): grid `(n_tokens * n_q)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_attn_dec_merge_f32(
    out: *mut f32,
    part: *const f32,
    tok_pos: *const u32,
    n_q: u32,
    window: u32,
    n_splits: u32,
) {
    let idx = _block_idx_x() as u32;
    let tok = idx / n_q;
    let t = _thread_idx_x() as usize;
    let pos = *tok_pos.add(tok as usize) as usize;
    let win = window as usize;
    let k_start = if win > 0 && pos + 1 > win { pos + 1 - win } else { 0 };
    let len = pos + 1 - k_start;
    let chunk = (len + n_splits as usize - 1) / n_splits as usize;
    let nv = ((len + chunk - 1) / chunk) as u32;
    let pp = part.add(idx as usize * n_splits as usize * AD_PART);
    let mut m = 0.0f32;
    let mut sidx = 0;
    while sidx < nv {
        let v = *pp.add(sidx as usize * AD_PART);
        if v > m {
            m = v;
        }
        sidx += 1;
    }
    let mut l = math::expf(0.0 - m);
    let mut a = 0.0f32;
    sidx = 0;
    while sidx < nv {
        let o = pp.add(sidx as usize * AD_PART);
        let w = math::expf(*o - m);
        l += w * *o.add(1);
        a += w * *o.add(4 + t);
        sidx += 1;
    }
    *out.add(idx as usize * 128 + t) = a / if l > 1e-12 { l } else { 1e-12 };
}

// ---------------------------------------------------------------------------------------------
// Dense NVFP4 GEMV for Dory2 decode (m <= 8 activation rows), the same dp4a recipe as the expert kernels.
// ---------------------------------------------------------------------------------------------

/// Output rows a warp computes per pass in [`d2_nvfp4_gemv`].
const D2_RW: usize = 2;

/// `RW` NVFP4 weight rows against `M` int8-quantized activation rows (`xq[m, n_in]`, `xd[m, n_in / 16]`, the first
/// `m` rows valid). Per-lane partial sums `[row][activation]`; reduce with [`warp_sum`].
#[inline(always)]
unsafe fn nv_gemv_rows<const M: usize>(
    rows: [*const u8; D2_RW],
    xq: *const u8,
    xd: *const f32,
    m: u32,
    n_in: u32,
    lane: u32,
) -> [[f32; M]; D2_RW] {
    let nsb = n_in / 16;
    let mut acc = [[0.0f32; M]; D2_RW];
    let mut base = lane;
    while base < nsb {
        let mut sc = [[0u32; U]; D2_RW];
        let mut w0 = [[0u32; U]; D2_RW];
        let mut w1 = [[0u32; U]; D2_RW];
        let mut valid = [false; U];
        let mut idxs = [0u32; U];
        un!(u < U => {
            let idx = base + 32 * u as u32;
            valid[u] = idx < nsb;
            idxs[u] = if idx < nsb { idx } else { base };
        });
        un!(r < D2_RW => {
            un!(u < U => {
                let idx = idxs[u];
                let b = rows[r].add((idx >> 2) as usize * 36);
                let s = (idx & 3) as usize;
                sc[r][u] = *b.add(s) as u32;
                let q = b.add(4 + s * 8);
                w0[r][u] = ldg_u32(q);
                w1[r][u] = ldg_u32(q.add(4));
            });
        });
        un!(u < U => {
            if valid[u] {
                let idx = idxs[u] as usize;
                let mut l0 = [0u32; D2_RW];
                let mut h0 = [0u32; D2_RW];
                let mut l1 = [0u32; D2_RW];
                let mut h1 = [0u32; D2_RW];
                un!(r < D2_RW => {
                    let (a, b) = fp4_expand(w0[r][u]);
                    l0[r] = a;
                    h0[r] = b;
                    let (a, b) = fp4_expand(w1[r][u]);
                    l1[r] = a;
                    h1[r] = b;
                });
                un!(j < M => {
                    if (j as u32) < m {
                        let x = ldg_u32x4(xq.add(j * n_in as usize + idx * 16));
                        let dx = *xd.add(j * nsb as usize + idx);
                        un!(r < D2_RW => {
                            let mut t = dp4a(x[0], l0[r], 0);
                            t = dp4a(x[1], l1[r], t);
                            t = dp4a(x[2], h0[r], t);
                            t = dp4a(x[3], h1[r], t);
                            acc[r][j] += t as f32 * (math::ue4m3_half(sc[r][u] as u8) * dx);
                        });
                    }
                });
            }
        });
        base += 32 * U as u32;
    }
    acc
}

#[inline(always)]
unsafe fn d2_nvfp4_gemv<const M: usize>(
    y: *mut f32,
    w: *const u8,
    xq: *const u8,
    xd: *const f32,
    m: u32,
    n_in: u32,
    n_out: u32,
    ldy: u32,
    scale: f32,
) {
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r0 = (_block_idx_x() as u32 * (_block_dim_x() as u32 / 32) + (t >> 5)) * D2_RW as u32;
    if r0 >= n_out {
        return;
    }
    let rb = (n_in as usize / 64) * 36;
    let r1 = if r0 + 1 < n_out { r0 + 1 } else { r0 };
    let rows = [w.add(r0 as usize * rb), w.add(r1 as usize * rb)];
    let a = nv_gemv_rows::<M>(rows, xq, xd, m, n_in, lane);
    un!(j < M => {
        if (j as u32) < m {
            let (s0, s1) = (warp_sum(a[0][j]), warp_sum(a[1][j]));
            if lane == 0 {
                *y.add(j * ldy as usize + r0 as usize) = s0 * scale;
                if r1 != r0 {
                    *y.add(j * ldy as usize + r1 as usize) = s1 * scale;
                }
            }
        }
    });
}

macro_rules! d2_nvfp4_entry {
    ($name:ident, $m:literal) => {
        /// Dense NVFP4 GEMV `y[j, ldy] = scale * W[n_out, n_in] . x[j]` for `m <= $m` int8-quantized rows
        /// (see `ink_quant16_f32`). Grid `ceil(n_out / 8)`, block 128 (4 warps x 2 rows).
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            xq: *const u8,
            xd: *const f32,
            m: u32,
            n_in: u32,
            n_out: u32,
            ldy: u32,
            scale: f32,
        ) {
            d2_nvfp4_gemv::<$m>(y, w, xq, xd, m, n_in, n_out, ldy, scale)
        }
    };
}
d2_nvfp4_entry!(d2_nvfp4_gemv_m1, 1);
d2_nvfp4_entry!(d2_nvfp4_gemv_m2, 2);
d2_nvfp4_entry!(d2_nvfp4_gemv_m4, 4);
d2_nvfp4_entry!(d2_nvfp4_gemv_m8, 8);

// ---------------------------------------------------------------------------------------------
// Direct m=1 fused Q8_0 MoE decode kernels (skip align / moe_sum / 4x4 wasted nt=1 lanes).
// ---------------------------------------------------------------------------------------------

/// Direct `m=1` fused `Q8_0` gate_up + SiTU GEMV using `ink_quant16_f32` activations (`xq`/`xd`).
/// Grid `(ceil(n_ff / 16), pairs)`, block 256 (8 warps, 2 `n_ff` outputs = 4 rows per warp).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_up_q8_f32(
    mid: *mut f32,
    xq: *const u8,
    xd: *const f32,
    ids: *const u32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    beta: f32,
    lin_beta: f32,
) {
    let pair = _block_idx_y() as u32;
    let tok = (pair / top_k) as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let i0 = _block_idx_x() as u32 * 16 + (t >> 5) * 2;
    if i0 >= n_ff {
        return;
    }
    let e = *ids.add(pair as usize) as usize;
    let base = *eptrs.add(e) as *const u8;
    let s = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let nblk = n_in / 32;
    let rb = nblk as usize * 34;
    let i1 = if i0 + 1 < n_ff { i0 + 1 } else { i0 };
    let rows = [
        base.add(i0 as usize * rb),
        base.add((n_ff + i0) as usize * rb),
        base.add(i1 as usize * rb),
        base.add((n_ff + i1) as usize * rb),
    ];
    let xqr = xq.add(tok * n_in as usize);
    let xdr = xd.add(tok * (n_in as usize / 16));
    let sl = (lane & 7) as usize * 4;
    let mut acc = [0.0f32; 4];
    let mut blk = lane >> 3;
    while blk < nblk {
        let x4 = ldg_u32(xqr.add(blk as usize * 32 + sl));
        let dx = *xdr.add(blk as usize * 2 + (sl >> 4));
        let boff = blk as usize * 34;
        un!(r < 4 => {
            let b = rows[r].add(boff);
            let d = ldg_u16(b);
            let dw = math::f16_to_f32(d as u8, (d >> 8) as u8);
            let w4 = ldg_u32_b2(b.add(2 + sl));
            acc[r] += dp4a(x4, w4, 0) as f32 * (dw * dx);
        });
        blk += 4;
    }
    let (g0, u0, g1, u1) = (warp_sum(acc[0]), warp_sum(acc[1]), warp_sum(acc[2]), warp_sum(acc[3]));
    if lane == 0 {
        let o = mid.add(pair as usize * n_ff as usize);
        let (g, u) = (g0 * s, u0 * s);
        let act = beta * fast_tanhf(g / beta) * math::sigmoid_one(g);
        let uv = if lin_beta > 0.0 { lin_beta * fast_tanhf(u / lin_beta) } else { u };
        *o.add(i0 as usize) = act * uv;
        if i1 != i0 {
            let (g, u) = (g1 * s, u1 * s);
            let act = beta * fast_tanhf(g / beta) * math::sigmoid_one(g);
            let uv = if lin_beta > 0.0 { lin_beta * fast_tanhf(u / lin_beta) } else { u };
            *o.add(i1 as usize) = act * uv;
        }
    }
}

/// Direct `m=1` fused `Q8_0` down GEMV summing all `top_k` routed experts in registers.
/// Grid `(ceil(h / 8), m)`, block 256 (8 warps, 1 output row per warp).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_down_q8_f32(
    out: *mut f32,
    mq: *const u8,
    md: *const f32,
    ids: *const u32,
    wts: *const f32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    h: u32,
    top_k: u32,
) {
    let tok = _block_idx_y() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r = _block_idx_x() as u32 * 8 + (t >> 5);
    if r >= h {
        return;
    }
    let nblk = n_in / 32;
    let rb = nblk as usize * 34;
    let sl = (lane & 7) as usize * 4;
    let mut total = 0.0f32;
    let mut kj = 0u32;
    while kj < top_k {
        let pair = (tok * top_k + kj) as usize;
        let e = *ids.add(pair) as usize;
        let row = (*eptrs.add(e) as *const u8).add(r as usize * rb);
        let xqr = mq.add(pair * n_in as usize);
        let xdr = md.add(pair * (n_in as usize / 16));
        let sc = if escale.is_null() { 1.0 } else { *escale.add(e) };
        let coef = sc * *wts.add(pair);
        let mut acc = 0.0f32;
        let mut blk = lane >> 3;
        while blk < nblk {
            let x4 = ldg_u32(xqr.add(blk as usize * 32 + sl));
            let dx = *xdr.add(blk as usize * 2 + (sl >> 4));
            let b = row.add(blk as usize * 34);
            let d = ldg_u16(b);
            let dw = math::f16_to_f32(d as u8, (d >> 8) as u8);
            let w4 = ldg_u32_b2(b.add(2 + sl));
            acc += dp4a(x4, w4, 0) as f32 * (dw * dx);
            blk += 4;
        }
        total += acc * coef;
        kj += 1;
    }
    total = warp_sum(total);
    if lane == 0 {
        *out.add(tok as usize * h as usize + r as usize) = total;
    }
}

// ---------------------------------------------------------------------------------------------
// Fused Inkling-2-Loop control gate (BF16 weights): 2 launches replacing 5 (cat_norm2 + down +
// gain + forget + ctrl_apply).
// ---------------------------------------------------------------------------------------------

#[inline(always)]
fn bf16_to_f32_u16(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Stage 1: fused separate RMSNorm of `[cur, msg]` + BF16 `down[rank, 2*h]` GEMV -> `gate[m, rank]`.
/// Grid `(rank, m)`, block 256, `h % 8 == 0`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_ctrl_down_bf16_f32(
    gate: *mut f32,
    cur: *const f32,
    msg: *const f32,
    down: *const u16,
    h: u32,
    rank: u32,
    eps: f32,
) {
    let r = _block_idx_x() as u32;
    let tok = _block_idx_y() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    let sm: *mut f32;
    core::arch::asm!(
        ".shared .align 16 .b8 ink_ctld_smem[128];",
        "cvta.shared.u64 {0}, ink_ctld_smem;",
        out(reg64) sm,
    );
    let a = cur.add((tok * h) as usize);
    let b = msg.add((tok * h) as usize);
    let w_lo = down.add((r * 2 * h) as usize);
    let w_hi = w_lo.add(h as usize);
    let n8 = h / 8;
    let mut sa = 0.0f32;
    let mut sb = 0.0f32;
    let mut da = 0.0f32;
    let mut db = 0.0f32;
    let mut j = t;
    while j < n8 {
        let off = (j * 8) as usize;
        let a0 = *(a.add(off) as *const [f32; 4]);
        let a1 = *(a.add(off + 4) as *const [f32; 4]);
        let b0 = *(b.add(off) as *const [f32; 4]);
        let b1 = *(b.add(off + 4) as *const [f32; 4]);
        let wl = *(w_lo.add(off) as *const [u32; 4]);
        let wh = *(w_hi.add(off) as *const [u32; 4]);
        sa += a0[0] * a0[0]
            + a0[1] * a0[1]
            + a0[2] * a0[2]
            + a0[3] * a0[3]
            + a1[0] * a1[0]
            + a1[1] * a1[1]
            + a1[2] * a1[2]
            + a1[3] * a1[3];
        sb += b0[0] * b0[0]
            + b0[1] * b0[1]
            + b0[2] * b0[2]
            + b0[3] * b0[3]
            + b1[0] * b1[0]
            + b1[1] * b1[1]
            + b1[2] * b1[2]
            + b1[3] * b1[3];
        da += a0[0] * bf16_to_f32_u16(wl[0] as u16)
            + a0[1] * bf16_to_f32_u16((wl[0] >> 16) as u16)
            + a0[2] * bf16_to_f32_u16(wl[1] as u16)
            + a0[3] * bf16_to_f32_u16((wl[1] >> 16) as u16)
            + a1[0] * bf16_to_f32_u16(wl[2] as u16)
            + a1[1] * bf16_to_f32_u16((wl[2] >> 16) as u16)
            + a1[2] * bf16_to_f32_u16(wl[3] as u16)
            + a1[3] * bf16_to_f32_u16((wl[3] >> 16) as u16);
        db += b0[0] * bf16_to_f32_u16(wh[0] as u16)
            + b0[1] * bf16_to_f32_u16((wh[0] >> 16) as u16)
            + b0[2] * bf16_to_f32_u16(wh[1] as u16)
            + b0[3] * bf16_to_f32_u16((wh[1] >> 16) as u16)
            + b1[0] * bf16_to_f32_u16(wh[2] as u16)
            + b1[1] * bf16_to_f32_u16((wh[2] >> 16) as u16)
            + b1[2] * bf16_to_f32_u16(wh[3] as u16)
            + b1[3] * bf16_to_f32_u16((wh[3] >> 16) as u16);
        j += 256;
    }
    sa = warp_sum(sa);
    sb = warp_sum(sb);
    da = warp_sum(da);
    db = warp_sum(db);
    if lane == 0 {
        *sm.add((warp * 4) as usize) = sa;
        *sm.add((warp * 4 + 1) as usize) = sb;
        *sm.add((warp * 4 + 2) as usize) = da;
        *sm.add((warp * 4 + 3) as usize) = db;
    }
    _syncthreads();
    if t == 0 {
        let mut tsa = 0.0f32;
        let mut tsb = 0.0f32;
        let mut tda = 0.0f32;
        let mut tdb = 0.0f32;
        un!(w < 8 => {
            tsa += *sm.add(w * 4);
            tsb += *sm.add(w * 4 + 1);
            tda += *sm.add(w * 4 + 2);
            tdb += *sm.add(w * 4 + 3);
        });
        let ra = math::rms_scale(tsa, h as f32, eps);
        let rb = math::rms_scale(tsb, h as f32, eps);
        *gate.add((tok * rank + r) as usize) = tda * ra + tdb * rb;
    }
}

/// Stage 2: fused BF16 `gain[h, rank]` + `forget[h, rank]` GEMVs + `cur - tanh(f)*cur + tanh(g)*msg`.
/// Grid `(ceil(h / 8), m)`, block 256 (8 warps, 1 output row per warp), `rank <= 256`, `rank % 2 == 0`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_ctrl_up_apply_bf16_f32(
    out: *mut f32,
    cur: *const f32,
    msg: *const f32,
    gate: *const f32,
    gain: *const u16,
    forget: *const u16,
    h: u32,
    rank: u32,
) {
    let tok = _block_idx_y() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let i = _block_idx_x() as u32 * 8 + (t >> 5);
    let sm: *mut f32;
    core::arch::asm!(
        ".shared .align 16 .b8 ink_ctlu_smem[1024];",
        "cvta.shared.u64 {0}, ink_ctlu_smem;",
        out(reg64) sm,
    );
    if t < rank {
        *sm.add(t as usize) = *gate.add((tok * rank + t) as usize);
    }
    _syncthreads();
    if i >= h {
        return;
    }
    let gw = gain.add((i * rank) as usize);
    let fw = forget.add((i * rank) as usize);
    let mut dg = 0.0f32;
    let mut df = 0.0f32;
    let mut k = lane * 2;
    while k < rank {
        let gp = ldg_u32(gw.add(k as usize) as *const u8);
        let fp = ldg_u32(fw.add(k as usize) as *const u8);
        let g0 = *sm.add(k as usize);
        let g1 = *sm.add((k + 1) as usize);
        dg += bf16_to_f32_u16(gp as u16) * g0 + bf16_to_f32_u16((gp >> 16) as u16) * g1;
        df += bf16_to_f32_u16(fp as u16) * g0 + bf16_to_f32_u16((fp >> 16) as u16) * g1;
        k += 64;
    }
    dg = warp_sum(dg);
    df = warp_sum(df);
    if lane == 0 {
        let idx = (tok * h + i) as usize;
        let c = *cur.add(idx);
        *out.add(idx) = c - fast_tanhf(df) * c + fast_tanhf(dg) * *msg.add(idx);
    }
}

// ---------------------------------------------------------------------------------------------
// Round 2 Inkling-2 decode kernels:
//   - Expert-parallel split down GEMV (1 expert/block, 4 contiguous rows/warp, red.global.add)
//   - Fused sigmoid*mul gate apply
//   - Vectorized float4 router GEMV
// ---------------------------------------------------------------------------------------------

#[inline(always)]
unsafe fn red_add_f32_ink(p: *mut f32, v: f32) {
    core::arch::asm!("red.global.add.f32 [{p}], {v};", p = in(reg64) p, v = in(reg32) v.to_bits(), options(nostack));
}

/// Split-expert `NVFP4` down GEMV: 1 expert per block, 4 contiguous output rows per warp sharing
/// the same `mq`/`md` load (`nv_dot_4rows_same_x_q`). Accumulates into zeroed `out[tok, h]`.
/// Grid `(ceil(h / 32), pairs)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_down_q_split_f32(
    out: *mut f32,
    mq: *const u8,
    md: *const f32,
    ids: *const u32,
    wts: *const f32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    h: u32,
    top_k: u32,
) {
    let pair = _block_idx_y() as usize;
    let tok = pair / top_k as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r0 = _block_idx_x() as u32 * 32 + (t >> 5) * 4;
    if r0 >= h {
        return;
    }
    let e = *ids.add(pair) as usize;
    let base = *eptrs.add(e) as *const u8;
    let sc = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let coef = sc * *wts.add(pair);
    let rb = (n_in as usize / 64) * 36;
    let r1 = (r0 + 1).min(h - 1);
    let r2 = (r0 + 2).min(h - 1);
    let r3 = (r0 + 3).min(h - 1);
    let rows = [
        base.add(r0 as usize * rb),
        base.add(r1 as usize * rb),
        base.add(r2 as usize * rb),
        base.add(r3 as usize * rb),
    ];
    let xqr = mq.add(pair * n_in as usize);
    let xdr = md.add(pair * (n_in as usize / 16));
    let a = if n_in / 16 <= 72 {
        nv_dot_4rows_same_x_q_u::<2>(rows, xqr, xdr, n_in, lane)
    } else {
        nv_dot_4rows_same_x_q_u::<3>(rows, xqr, xdr, n_in, lane)
    };
    un!(j < 4 => {
        let s = warp_sum(a[j]);
        let r = r0 + j as u32;
        if lane == 0 && r < h {
            red_add_f32_ink(out.add(tok * h as usize + r as usize), s * coef);
        }
    });
}

/// Split-expert `Q8_0` down GEMV: 1 expert per block, 4 contiguous output rows per warp sharing
/// the same `mq`/`md` load. Accumulates into zeroed `out[tok, h]`.
/// Grid `(ceil(h / 32), pairs)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_down_q8_split_f32(
    out: *mut f32,
    mq: *const u8,
    md: *const f32,
    ids: *const u32,
    wts: *const f32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    h: u32,
    top_k: u32,
) {
    let pair = _block_idx_y() as usize;
    let tok = pair / top_k as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r0 = _block_idx_x() as u32 * 32 + (t >> 5) * 4;
    if r0 >= h {
        return;
    }
    let e = *ids.add(pair) as usize;
    let base = *eptrs.add(e) as *const u8;
    let sc = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let coef = sc * *wts.add(pair);
    let nblk = n_in / 32;
    let rb = nblk as usize * 34;
    let rows = [
        base.add(r0 as usize * rb),
        base.add((r0 + 1).min(h - 1) as usize * rb),
        base.add((r0 + 2).min(h - 1) as usize * rb),
        base.add((r0 + 3).min(h - 1) as usize * rb),
    ];
    let xqr = mq.add(pair * n_in as usize);
    let xdr = md.add(pair * (n_in as usize / 16));
    let sl = (lane & 7) as usize * 4;
    let mut acc = [0.0f32; 4];
    let mut blk = lane >> 3;
    while blk < nblk {
        let x4 = ldg_u32(xqr.add(blk as usize * 32 + sl));
        let dx = *xdr.add(blk as usize * 2 + (sl >> 4));
        let boff = blk as usize * 34;
        un!(r < 4 => {
            let b = rows[r].add(boff);
            let d = ldg_u16(b);
            let dw = math::f16_to_f32(d as u8, (d >> 8) as u8);
            let w4 = ldg_u32_b2(b.add(2 + sl));
            acc[r] += dp4a(x4, w4, 0) as f32 * (dw * dx);
        });
        blk += 4;
    }
    un!(j < 4 => {
        let s = warp_sum(acc[j]);
        let r = r0 + j as u32;
        if lane == 0 && r < h {
            red_add_f32_ink(out.add(tok * h as usize + r as usize), s * coef);
        }
    });
}

/// Fused in-place attention output gate: `out[i] *= sigmoid(gate[i])`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_sigmoid_mul_inplace_f32(out: *mut f32, gate: *const f32, n: u32) {
    let i = _block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32;
    if i < n {
        let idx = i as usize;
        *out.add(idx) *= math::sigmoid_one(*gate.add(idx));
    }
}

/// Vectorized `float4` F32 router GEMV: `logits[tok, o] = dot(w[o], x[tok])`.
/// Grid `(n_out, m)`, block 128 (4 warps, 1 row/block), `n_in % 4 == 0`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_router_f32(
    logits: *mut f32,
    w: *const f32,
    x: *const f32,
    n_in: u32,
    n_out: u32,
) {
    let o = _block_idx_x() as u32;
    let tok = _block_idx_y() as u32;
    if o >= n_out {
        return;
    }
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    let sm: *mut f32;
    core::arch::asm!(
        ".shared .align 16 .b8 ink_rtr_smem[32];",
        "cvta.shared.u64 {0}, ink_rtr_smem;",
        out(reg64) sm,
    );
    let wr = w.add((o * n_in) as usize) as *const [f32; 4];
    let xr = x.add((tok * n_in) as usize) as *const [f32; 4];
    let nv = n_in / 4;
    let mut acc = 0.0f32;
    let mut j = t;
    while j < nv {
        let wv = *wr.add(j as usize);
        let xv = *xr.add(j as usize);
        acc += wv[0] * xv[0] + wv[1] * xv[1] + wv[2] * xv[2] + wv[3] * xv[3];
        j += 128;
    }
    acc = warp_sum(acc);
    if lane == 0 {
        *sm.add(warp as usize) = acc;
    }
    _syncthreads();
    if t == 0 {
        *logits.add((tok * n_out + o) as usize) = *sm.add(0) + *sm.add(1) + *sm.add(2) + *sm.add(3);
    }
}

#[inline(always)]
unsafe fn shfl_idx_u(v: u32, src: u32) -> u32 {
    let r: u32;
    core::arch::asm!(
        "shfl.sync.idx.b32 {r}, {v}, {s}, 0x1f, 0xffffffff;",
        r = out(reg32) r,
        v = in(reg32) v,
        s = in(reg32) src,
        options(pure, nomem, nostack),
    );
    r
}

/// Single-warp top-k router for `n_exp <= 128`: zero `__syncthreads()`, zero shared memory.
/// Grid `(m, 1, 1)`, block `32`. Bit-exact tie-breaking (lowest expert index wins).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_route_w32_f32(
    ids: *mut u32,
    wts: *mut f32,
    logits: *const f32,
    bias: *const f32,
    n_exp: u32,
    top_k: u32,
    weights_scale: f32,
) {
    let tok = _block_idx_x() as u32;
    let lane = _thread_idx_x() as u32;
    let lg = logits.add((tok * n_exp) as usize);
    let mut key = [f32::NEG_INFINITY; 4];
    let mut prob = [0.0f32; 4];
    un!(c < 4 => {
        let e = lane + c as u32 * 32;
        if e < n_exp {
            let p = math::sigmoid_one(*lg.add(e as usize));
            prob[c] = p;
            key[c] = p + if bias.is_null() { 0.0 } else { *bias.add(e as usize) };
        }
    });
    let mut sum = 0.0f32;
    let mut it = 0u32;
    while it < top_k {
        let mut bk = key[0];
        let mut bc = 0u32;
        if key[1] > bk {
            bk = key[1];
            bc = 1;
        }
        if key[2] > bk {
            bk = key[2];
            bc = 2;
        }
        if key[3] > bk {
            bk = key[3];
            bc = 3;
        }
        let mut bi = lane + bc * 32;
        let mut off = 16u32;
        while off > 0 {
            let ok = f32::from_bits(shfl_bfly_u(bk.to_bits(), off));
            let oi = shfl_bfly_u(bi, off);
            if ok > bk || (ok == bk && oi < bi) {
                bk = ok;
                bi = oi;
            }
            off >>= 1;
        }
        let owner = bi & 31;
        let mut wp = 0.0f32;
        if owner == lane {
            let slot = bi >> 5;
            if slot == 0 {
                wp = prob[0];
                key[0] = f32::NEG_INFINITY;
            } else if slot == 1 {
                wp = prob[1];
                key[1] = f32::NEG_INFINITY;
            } else if slot == 2 {
                wp = prob[2];
                key[2] = f32::NEG_INFINITY;
            } else {
                wp = prob[3];
                key[3] = f32::NEG_INFINITY;
            }
        }
        let win_p = f32::from_bits(shfl_idx_u(wp.to_bits(), owner));
        sum += win_p;
        if lane == 0 {
            *ids.add((tok * top_k + it) as usize) = bi;
            *wts.add((tok * top_k + it) as usize) = win_p;
        }
        it += 1;
    }
    let scale = if weights_scale != 0.0 { weights_scale / (sum + 1e-20) } else { 1.0 / (sum + 1e-20) };
    let mut k = lane;
    while k < top_k {
        *wts.add((tok * top_k + k) as usize) *= scale;
        k += 32;
    }
}

// ---------------------------------------------------------------------------------------------
// Round 4 Inkling-2 decode kernels (latency-bound small kernels of the CUDA-graph step):
//   - `ink_attn_dec_merge2_f32`: split-KV merge with the split statistics reduced by one warp and the partial
//     rows summed with independent loads (7.5 -> 3 us).
//   - `ink_rms_norm_f32`: RMSNorm with one `__syncthreads` (warp shuffles + 8 partials) instead of a 9-step
//     shared-memory tree.
// ---------------------------------------------------------------------------------------------

/// [`ink_attn_dec_merge_f32`] with the split statistics reduced by one warp and the partial rows summed with
/// independent loads: grid `(n_tokens * n_q)`, block 128, `n_splits <= 32`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_attn_dec_merge2_f32(
    out: *mut f32,
    part: *const f32,
    tok_pos: *const u32,
    n_q: u32,
    window: u32,
    n_splits: u32,
) {
    let idx = _block_idx_x() as u32;
    let tok = idx / n_q;
    let t = _thread_idx_x() as u32;
    let sm: *mut f32;
    core::arch::asm!(
        ".shared .align 8 .b8 ink_attm2_smem[256];",
        "cvta.shared.u64 {0}, ink_attm2_smem;",
        out(reg64) sm,
    );
    let pos = *tok_pos.add(tok as usize) as usize;
    let win = window as usize;
    let k_start = if win > 0 && pos + 1 > win { pos + 1 - win } else { 0 };
    let len = pos + 1 - k_start;
    let chunk = (len + n_splits as usize - 1) / n_splits as usize;
    let nv = ((len + chunk - 1) / chunk) as u32;
    let pp = part.add(idx as usize * n_splits as usize * AD_PART);
    if t < 32 {
        let live = t < nv;
        let ms = if live { *pp.add(t as usize * AD_PART) } else { 0.0 };
        let ls = if live { *pp.add(t as usize * AD_PART + 1) } else { 0.0 };
        let mut m = if ms > 0.0 { ms } else { 0.0 }; // the implicit zero sink logit is part of the max
        let mut off = 16;
        while off > 0 {
            let o = f32::from_bits(shfl_bfly_u(m.to_bits(), off));
            if o > m {
                m = o;
            }
            off >>= 1;
        }
        let w = if live { math::expf(ms - m) } else { 0.0 };
        let lsum = warp_sum(w * ls);
        *sm.add(t as usize) = w;
        if t == 0 {
            *sm.add(32) = lsum + math::expf(0.0 - m);
        }
    }
    _syncthreads();
    let l = *sm.add(32);
    let mut a = 0.0f32;
    let mut s0 = 0u32;
    while s0 < nv {
        let mut v = [0.0f32; 4];
        un!(c < 4 => {
            let s = s0 + c as u32;
            if s < nv {
                v[c] = *pp.add(s as usize * AD_PART + 4 + t as usize);
            }
        });
        un!(c < 4 => {
            let s = s0 + c as u32;
            if s < nv {
                a += *sm.add(s as usize) * v[c];
            }
        });
        s0 += 4;
    }
    *out.add(idx as usize * 128 + t as usize) = a / if l > 1e-12 { l } else { 1e-12 };
}

/// RMSNorm `out = x / rms(x) * w`, one block (256 threads) per row; one `__syncthreads`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_rms_norm_f32(
    out: *mut f32,
    x: *const f32,
    w: *const f32,
    eps: f32,
    n_rows: u32,
    dim: u32,
) {
    let row = _block_idx_x() as u32;
    if row >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    let sm: *mut f32;
    core::arch::asm!(
        ".shared .align 4 .b8 ink_rn_smem[32];",
        "cvta.shared.u64 {0}, ink_rn_smem;",
        out(reg64) sm,
    );
    let base = (row * dim) as usize;
    let nv = dim / 4;
    let xr = x.add(base) as *const [f32; 4];
    let mut ss = 0.0f32;
    let mut j = t;
    while j < nv {
        let v = *xr.add(j as usize);
        ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        j += 256;
    }
    let mut jt = nv * 4 + t;
    while jt < dim {
        let v = *x.add(base + jt as usize);
        ss += v * v;
        jt += 256;
    }
    ss = warp_sum(ss);
    if lane == 0 {
        *sm.add(warp as usize) = ss;
    }
    _syncthreads();
    let tot = *sm.add(0) + *sm.add(1) + *sm.add(2) + *sm.add(3) + *sm.add(4) + *sm.add(5) + *sm.add(6) + *sm.add(7);
    let scale = math::rms_scale(tot, dim as f32, eps);
    let wr = w as *const [f32; 4];
    let or = out.add(base) as *mut [f32; 4];
    j = t;
    while j < nv {
        let v = *xr.add(j as usize);
        let ww = *wr.add(j as usize);
        *or.add(j as usize) = [v[0] * scale * ww[0], v[1] * scale * ww[1], v[2] * scale * ww[2], v[3] * scale * ww[3]];
        j += 256;
    }
    jt = nv * 4 + t;
    while jt < dim {
        *out.add(base + jt as usize) = *x.add(base + jt as usize) * scale * *w.add(jt as usize);
        jt += 256;
    }
}

/// Greedy argmax, pass 1: grid `(chunks, rows)`, block 256. Block `(c, r)` scans columns
/// `[c * 4096, min((c + 1) * 4096, n))` of row `r` (`stride` apart) and writes its `(max, index)` to
/// `part[(r * chunks + c) * 2 ..]`. One block per row serialised ~800 KB of reads on a single SM
/// (~140 us at m = 1); splitting the vocab over ~49 blocks makes it bandwidth bound (~8 us).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_argmax_part_f32(
    part: *mut u32,
    logits: *const f32,
    chunks: u32,
    stride: u32,
    n: u32,
) {
    let c = _block_idx_x() as u32;
    let row = _block_idx_y() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    let sm: *mut u32;
    core::arch::asm!(
        ".shared .align 4 .b8 ink_amp_smem[64];",
        "cvta.shared.u64 {0}, ink_amp_smem;",
        out(reg64) sm,
    );
    let r = logits.add(row as usize * stride as usize);
    let lo = c * 4096;
    let hi = if lo + 4096 < n { lo + 4096 } else { n };
    let mut bv = f32::NEG_INFINITY;
    let mut bi = u32::MAX;
    let mut j = lo + t;
    while j < hi {
        let v = *r.add(j as usize);
        if v > bv || (v == bv && j < bi) {
            bv = v;
            bi = j;
        }
        j += 256;
    }
    let mut off = 16;
    while off > 0 {
        let ov = f32::from_bits(shfl_bfly_u(bv.to_bits(), off));
        let oi = shfl_bfly_u(bi, off);
        if ov > bv || (ov == bv && oi < bi) {
            bv = ov;
            bi = oi;
        }
        off >>= 1;
    }
    if lane == 0 {
        *sm.add(warp as usize) = bv.to_bits();
        *sm.add(8 + warp as usize) = bi;
    }
    _syncthreads();
    if t == 0 {
        let mut fv = f32::from_bits(*sm);
        let mut fi = *sm.add(8);
        let mut w = 1;
        while w < 8 {
            let v = f32::from_bits(*sm.add(w));
            let i = *sm.add(8 + w);
            if v > fv || (v == fv && i < fi) {
                fv = v;
                fi = i;
            }
            w += 1;
        }
        let o = ((row * chunks + c) * 2) as usize;
        *part.add(o) = fv.to_bits();
        *part.add(o + 1) = fi;
    }
}

/// Greedy argmax, pass 2: one block (64 threads) per row merges the `chunks` partials into `out[row]`
/// (ties -> lowest index).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_argmax_fin_f32(out: *mut u32, part: *const u32, chunks: u32) {
    let row = _block_idx_x() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let sm: *mut u32;
    core::arch::asm!(
        ".shared .align 4 .b8 ink_amf_smem[16];",
        "cvta.shared.u64 {0}, ink_amf_smem;",
        out(reg64) sm,
    );
    let mut bv = f32::NEG_INFINITY;
    let mut bi = u32::MAX;
    let mut c = t;
    while c < chunks {
        let o = ((row * chunks + c) * 2) as usize;
        let v = f32::from_bits(*part.add(o));
        let i = *part.add(o + 1);
        if v > bv || (v == bv && i < bi) {
            bv = v;
            bi = i;
        }
        c += 64;
    }
    let mut off = 16;
    while off > 0 {
        let ov = f32::from_bits(shfl_bfly_u(bv.to_bits(), off));
        let oi = shfl_bfly_u(bi, off);
        if ov > bv || (ov == bv && oi < bi) {
            bv = ov;
            bi = oi;
        }
        off >>= 1;
    }
    let warp = t >> 5;
    if lane == 0 {
        *sm.add(warp as usize) = bv.to_bits();
        *sm.add(2 + warp as usize) = bi;
    }
    _syncthreads();
    if t == 0 {
        let (v0, i0) = (f32::from_bits(*sm), *sm.add(2));
        let (v1, i1) = (f32::from_bits(*sm.add(1)), *sm.add(3));
        let fi = if v1 > v0 || (v1 == v0 && i1 < i0) { i1 } else { i0 };
        *out.add(row as usize) = if fi == u32::MAX { 0 } else { fi };
    }
}

/// One RMS / L2 job of [`ink_qk_prep_f32`]: block of 128 threads, `row`-th row of `data[rows, vec_dim]`.
#[inline(always)]
unsafe fn qk_row_sumsq(data: *const f32, scale: *const f32, vec_dim: u32, t: u32) -> f32 {
    let mut ss = 0.0f32;
    let mut j = t;
    while j < vec_dim {
        let mut v = *data.add(j as usize);
        if !scale.is_null() {
            v *= *scale.add(j as usize);
        }
        ss += v * v;
        j += 128;
    }
    ss
}

/// Fused attention-input normalisation of one layer (replaces 3 `ink_l2_clip_f32` launches and the
/// V `rms_norm_inplace`): per token row, `q` and `r` are L2-clipped (`* scale[head, :] * tau`), `k` is
/// L2-clipped and `v` is RMS-normalised in place. Grid `mu * (2 * nqh + 2 * nkvh)` blocks of 128 threads:
/// the block index selects the job (q rows, then k, then v, then r).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_qk_prep_f32(
    q: *mut f32,
    q_scale: *const f32,
    k: *mut f32,
    v: *mut f32,
    r: *mut f32,
    r_scale: *const f32,
    tau: *const f32,
    nqh: u32,
    nkvh: u32,
    mu: u32,
    hd: u32,
    n_rel: u32,
    thr_q: f32,
    thr_r: f32,
    eps: f32,
) {
    let mut blk = _block_idx_x() as u32;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = t >> 5;
    let sm: *mut f32;
    core::arch::asm!(
        ".shared .align 4 .b8 ink_qkp_smem[16];",
        "cvta.shared.u64 {0}, ink_qkp_smem;",
        out(reg64) sm,
    );
    // job: 0 q (l2, scale, tau), 1 k (l2), 2 v (rms), 3 r (l2, scale, tau)
    let nq = mu * nqh;
    let nk = mu * nkvh;
    let (job, row) = if blk < nq {
        (0u32, blk)
    } else {
        blk -= nq;
        if blk < nk {
            (1, blk)
        } else {
            blk -= nk;
            if blk < nk {
                (2, blk)
            } else {
                (3, blk - nk)
            }
        }
    };
    let (data, scale, dim, heads) = match job {
        0 => (q, q_scale, hd, nqh),
        1 => (k, core::ptr::null(), hd, nkvh),
        2 => (v, core::ptr::null(), hd, nkvh),
        _ => (r, r_scale, n_rel, nqh),
    };
    let row_p = data.add(row as usize * dim as usize);
    let head = (row % heads) as usize;
    let sc = if scale.is_null() { core::ptr::null() } else { scale.add(head * dim as usize) };
    let ss = warp_sum(qk_row_sumsq(row_p, sc, dim, t));
    if lane == 0 {
        *sm.add(warp as usize) = ss;
    }
    _syncthreads();
    let tot = *sm + *sm.add(1) + *sm.add(2) + *sm.add(3);
    let f = if job == 2 {
        math::rms_scale(tot, dim as f32, eps)
    } else {
        let thr = if job == 3 { thr_r } else { thr_q };
        let norm = math::sqrtf(tot);
        let f = if norm > thr { thr / norm } else { 1.0 };
        if (job == 0 || job == 3) && !tau.is_null() {
            f * *tau.add((row / heads) as usize)
        } else {
            f
        }
    };
    let mut j = t;
    while j < dim {
        let mut x = *row_p.add(j as usize);
        if !sc.is_null() {
            x *= *sc.add(j as usize);
        }
        *row_p.add(j as usize) = x * f;
        j += 128;
    }
}
