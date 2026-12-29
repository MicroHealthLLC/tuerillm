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
