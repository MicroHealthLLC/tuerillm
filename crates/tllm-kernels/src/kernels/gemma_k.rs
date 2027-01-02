//! Gemma 4 decode kernels (`gemma_k_*`), loaded by `tllm-cuda/src/gemma.rs` only.
//!
//! # Split-KV paged decode attention (`gemma_k_decode_attn_d{256,512}` + `gemma_k_decode_reduce`)
//!
//! Port of FlashInfer's batch decode kernel (`include/flashinfer/attention/decode.cuh`:
//! `BatchDecodeWithPagedKVCacheDevice`, `compute_qk`, `update_local_state`, `sync_state`) with
//! vLLM's paged-attention v2 split/reduce structure (`csrc/attention/paged_attention_v2.cu`,
//! `paged_attention_v2_reduce_kernel`). The KV row of one head is spread over the 32 lanes of a
//! warp (`bdx = 32`, `vec_size = head_dim / 32` elements per lane), so every K/V row is ONE
//! perfectly coalesced 256 / 512 / 1024-byte warp load; the q·k partial dot is finished with an
//! xor-butterfly (`compute_qk`), the online softmax runs in the log2 domain (`exp2`, as FlashInfer
//! does), and the warps of a CTA (`bdz = 4`) take interleaved key tiles and merge their
//! `(m, d, o)` states through shared memory at the end (`sync_state`). GQA head packing: one CTA
//! serves up to 4 query heads of a KV head (`bdy`), each lane holding all 4 heads' accumulators,
//! so a K/V row is fetched once per group.
//!
//! The kernel it replaces (`paged_attn_decode_gqa_*`) gave each THREAD a whole key row (serial
//! 16-byte loads, 512 B / thread, uncoalesced across the warp) and capped splits at
//! `len / 128`, so a B=1 sliding-window layer (512 keys) ran on 8 CTAs and took ~60 µs
//! regardless of context; this one splits the keys over ~4 CTAs per SM.
//!
//! Launch: `grid = (batch * n_kv_heads * ceil(G / 4), n_splits)`, `block = 128`.
//! `n_splits == 1` writes normalized `out[b, h, :]`; otherwise it writes
//! `partials[((b * n_q + h) * n_splits + split) * (2 + hd)] = [m (log2 domain), l, acc[hd]]`
//! for `gemma_k_decode_reduce` (`grid = batch * n_q`, `block = 128`).

use core::arch::nvptx::*;

const NW: usize = 4; // warps per CTA (FlashInfer `bdz`)
const GH: usize = 4; // query heads per CTA (FlashInfer `bdy`)
const LOG2E: f32 = core::f32::consts::LOG2_E;

/// Fully unroll a `0..lim` loop (`lim <= 16`) with constant per-iteration indices.
macro_rules! gk_unroll {
    ($i:ident < $lim:expr => $body:block) => {
        gk_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

/// Panic-free division / remainder (`x / 0 == 0`): keeps the entries free of `core::panicking`
/// calls so the host can JIT them as a small stand-alone PTX module.
#[inline(always)]
fn udiv(a: usize, b: usize) -> usize {
    a.checked_div(b).unwrap_or(0)
}

#[inline(always)]
fn urem(a: usize, b: usize) -> usize {
    a.checked_rem(b).unwrap_or(0)
}

#[inline(always)]
unsafe fn ld_nc_v4(p: *const u8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [a, b, c, d]
}

#[inline(always)]
unsafe fn ld_nc_u32(p: *const u8) -> u32 {
    let a: u32;
    core::arch::asm!(
        "ld.global.nc.u32 {a}, [{p}];",
        a = out(reg32) a,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    a
}

#[inline(always)]
unsafe fn ld_nc_v2(p: *const u8) -> [u32; 2] {
    let (a, b): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.u32 {{{a}, {b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [a, b]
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
unsafe fn shfl_xor_i32(v: i32, lane_mask: u32) -> i32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) o,
        a = in(reg32) v as u32,
        d = in(reg32) lane_mask,
    );
    o as i32
}

#[inline(always)]
unsafe fn warp_max_f32(mut v: f32) -> f32 {
    let o16 = shfl_xor(v, 16);
    if o16 > v {
        v = o16;
    }
    let o8 = shfl_xor(v, 8);
    if o8 > v {
        v = o8;
    }
    let o4 = shfl_xor(v, 4);
    if o4 > v {
        v = o4;
    }
    let o2 = shfl_xor(v, 2);
    if o2 > v {
        v = o2;
    }
    let o1 = shfl_xor(v, 1);
    if o1 > v {
        v = o1;
    }
    v
}

#[inline(always)]
unsafe fn warp_sum_i32(mut v: i32) -> i32 {
    v = v.wrapping_add(shfl_xor_i32(v, 16));
    v = v.wrapping_add(shfl_xor_i32(v, 8));
    v = v.wrapping_add(shfl_xor_i32(v, 4));
    v = v.wrapping_add(shfl_xor_i32(v, 2));
    v = v.wrapping_add(shfl_xor_i32(v, 1));
    v
}

#[inline(always)]
unsafe fn shfl_idx_u32(v: u32, src: u32) -> u32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.idx.b32 {o}, {a}, {s}, 0x1f, 0xffffffff;",
        o = out(reg32) o,
        a = in(reg32) v,
        s = in(reg32) src,
    );
    o
}

#[inline(always)]
fn exp2_approx(x: f32) -> f32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "ex2.approx.ftz.f32 {r}, {x};",
            r = out(reg32) r, x = in(reg32) x.to_bits(),
            options(pure, nomem, nostack),
        );
    }
    f32::from_bits(r)
}

#[inline(always)]
fn f16x2_to_f32x2(pair: u32) -> (f32, f32) {
    let (lo, hi): (u32, u32);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "{{ .reg .b16 %l, %h; .reg .f32 %a, %b; mov.b32 {{%l, %h}}, {p}; cvt.f32.f16 %a, %l; cvt.f32.f16 %b, %h; mov.b32 {lo}, %a; mov.b32 {hi}, %b; }}",
            p = in(reg32) pair,
            lo = out(reg32) lo,
            hi = out(reg32) hi,
            options(pure, nomem, nostack),
        );
    }
    (f32::from_bits(lo), f32::from_bits(hi))
}

/// Four FP8 E4M3 values of `w` as f32 scaled by `2^-8` (E4M3 bits moved into an f16; the
/// caller folds the 256 back in). Same trick as `kv_word4_to_f32` in `lib.rs`.
#[inline(always)]
fn fp8x4_to_f32(w: u32) -> [f32; 4] {
    let p01 = ((w & 0x80) << 8) | ((w & 0x7f) << 7) | ((w & 0x8000) << 16) | ((w & 0x7f00) << 15);
    let w_hi = w >> 16;
    let p23 = ((w_hi & 0x80) << 8) | ((w_hi & 0x7f) << 7) | ((w_hi & 0x8000) << 16) | ((w_hi & 0x7f00) << 15);
    let (a, b) = f16x2_to_f32x2(p01);
    let (c, d) = f16x2_to_f32x2(p23);
    [a, b, c, d]
}

/// Raw words of this lane's `DL` contiguous elements of a KV row (`WD = DL / 2` words; FP8 uses
/// only the first `DL / 4`).
#[inline(always)]
unsafe fn load_lane<const DL: usize, const WD: usize>(p: *const u8, fp8: bool) -> [u32; WD] {
    let mut w = [0u32; WD];
    if fp8 {
        if DL == 4 {
            w[0] = ld_nc_u32(p);
        } else if DL == 8 {
            let v = ld_nc_v2(p);
            w[0] = v[0];
            w[1] = v[1];
        } else {
            gk_unroll!(c < DL / 16 => {
                let v = ld_nc_v4(p.add(c * 16));
                w[c * 4] = v[0];
                w[c * 4 + 1] = v[1];
                w[c * 4 + 2] = v[2];
                w[c * 4 + 3] = v[3];
            });
        }
    } else if DL == 4 {
        let v = ld_nc_v2(p);
        w[0] = v[0];
        w[1] = v[1];
    } else {
        gk_unroll!(c < DL / 8 => {
            let v = ld_nc_v4(p.add(c * 16));
            w[c * 4] = v[0];
            w[c * 4 + 1] = v[1];
            w[c * 4 + 2] = v[2];
            w[c * 4 + 3] = v[3];
        });
    }
    w
}

/// Decode `DL` elements from [`load_lane`] words (`kv_dtype`: 0 f16, 1 bf16, 2 fp8 (x 2^-8)).
#[inline(always)]
fn decode_lane<const DL: usize, const WD: usize>(w: &[u32; WD], kv_dtype: u32) -> [f32; DL] {
    let mut o = [0.0f32; DL];
    if kv_dtype == 2 {
        gk_unroll!(c < DL / 4 => {
            let f = fp8x4_to_f32(w[c]);
            o[c * 4] = f[0];
            o[c * 4 + 1] = f[1];
            o[c * 4 + 2] = f[2];
            o[c * 4 + 3] = f[3];
        });
    } else if kv_dtype == 0 {
        gk_unroll!(c < DL / 2 => {
            let (a, b) = f16x2_to_f32x2(w[c]);
            o[c * 2] = a;
            o[c * 2 + 1] = b;
        });
    } else {
        gk_unroll!(c < DL / 2 => {
            o[c * 2] = f32::from_bits(w[c] << 16);
            o[c * 2 + 1] = f32::from_bits(w[c] & 0xffff_0000);
        });
    }
    o
}

/// See the module docs. `DL = head_dim / 32`, `WD = DL / 2`, `KC` keys per warp per iteration.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_attn_core<const DL: usize, const WD: usize, const KC: usize>(
    out: *mut f32,
    partials: *mut f32,
    q: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_tables: *const u32,
    seq_lens: *const u32,
    max_blocks_per_seq: u32,
    block_size: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    scale: f32,
    window: u32,
    softcap: f32,
    kv_dtype: u32,
    n_splits: u32,
    sm: *mut f32,
) {
    let hd = DL * 32;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let wid = t >> 5;
    let g_full = udiv(n_q_heads as usize, n_kv_heads as usize);
    let n_sub = g_full.div_ceil(GH).max(1);
    let cta = _block_idx_x() as usize;
    let sub = urem(cta, n_sub);
    let bk = udiv(cta, n_sub);
    let b = udiv(bk, n_kv_heads as usize);
    let kvh = urem(bk, n_kv_heads as usize);
    let split = _block_idx_y() as u32;
    let g0 = sub * GH;
    let g_n = if g_full - g0 < GH { g_full - g0 } else { GH };
    let h0 = kvh * g_full + g0; // first query head of this CTA

    // smem: sq [GH][hd] | so [NW][GH][hd] | smd [NW][GH][2]
    let sq = sm;
    let so = sq.add(GH * hd);
    let smd = so.add(NW * GH * hd);

    let seq_len = *seq_lens.add(b);
    let start = if window > 0 && seq_len > window { seq_len - window } else { 0 };
    let total = seq_len.saturating_sub(start);
    let per = udiv(total as usize + n_splits as usize - 1, n_splits as usize) as u32;
    let p_start = start + split * per;
    let p_end = if p_start + per < seq_len { p_start + per } else { seq_len };

    let fp8 = kv_dtype == 2;
    // q pre-scaled by scale * log2(e) (log2-domain softmax), and by 256 for FP8 keys. Softcap
    // needs the natural-domain score, so it scales by log2(e) after the tanh instead.
    let qs = if softcap > 0.0 { scale } else { scale * LOG2E } * if fp8 { 256.0 } else { 1.0 };
    let q_base = q.add((b * n_q_heads as usize + h0) * hd);
    let mut i = t;
    while i < g_n * hd {
        *sq.add(i) = *q_base.add(i) * qs;
        i += NW * 32;
    }
    _syncthreads();

    let esz = if fp8 { 1usize } else { 2usize };
    let kv_stride = n_kv_heads as usize * hd;
    let lane_off = (kvh * hd + lane * DL) * esz;
    let bs = block_size as usize;
    let btable = block_tables.add(b * max_blocks_per_seq as usize);

    let mut m_run = [f32::NEG_INFINITY; GH];
    let mut l_run = [0.0f32; GH];
    let mut acc = [[0.0f32; DL]; GH];

    let mut c0 = p_start as usize + wid * KC;
    let step = NW * KC;
    while c0 < p_end as usize {
        // Lane k < KC resolves key c0 + k's physical row; broadcast with shuffles.
        let jl = c0 + lane;
        let my_row = if lane < KC && jl < p_end as usize {
            (*btable.add(udiv(jl, bs)) as usize * bs + urem(jl, bs)) as u32
        } else {
            0
        };
        let mut kw = [[0u32; WD]; KC];
        let mut vw = [[0u32; WD]; KC];
        gk_unroll!(k < KC => {
            let row = shfl_idx_u32(my_row, k as u32) as usize;
            if c0 + k < p_end as usize {
                let off = row * kv_stride * esz + lane_off;
                kw[k] = load_lane::<DL, WD>(k_pool.add(off), fp8);
                vw[k] = load_lane::<DL, WD>(v_pool.add(off), fp8);
            }
        });
        // ---- q·k (FlashInfer `compute_qk`): lane partial dot, xor-butterfly over 32 lanes ----
        let mut s = [[0.0f32; GH]; KC];
        gk_unroll!(k < KC => {
            let kf = decode_lane::<DL, WD>(&kw[k], kv_dtype);
            gk_unroll!(g < GH => {
                if g < g_n {
                    let qp = sq.add(g * hd + lane * DL);
                    let mut d = 0.0f32;
                    gk_unroll!(e < DL => {
                        d += *qp.add(e) * kf[e];
                    });
                    s[k][g] = d;
                }
            });
        });
        gk_unroll!(k < KC => {
            gk_unroll!(g < GH => {
                let mut v = s[k][g];
                v += shfl_xor(v, 16);
                v += shfl_xor(v, 8);
                v += shfl_xor(v, 4);
                v += shfl_xor(v, 2);
                v += shfl_xor(v, 1);
                s[k][g] = v;
            });
        });
        // ---- online softmax (log2 domain) + PV (FlashInfer `update_local_state`) ----
        gk_unroll!(g < GH => {
            if g < g_n {
                let mut mx = m_run[g];
                gk_unroll!(k < KC => {
                    let mut v = s[k][g];
                    if softcap > 0.0 {
                        v = crate::math::softcap_one(v, softcap) * LOG2E;
                    }
                    v = if c0 + k < p_end as usize { v } else { f32::NEG_INFINITY };
                    s[k][g] = v;
                    if v > mx {
                        mx = v;
                    }
                });
                let corr = if m_run[g] == f32::NEG_INFINITY { 0.0 } else { exp2_approx(m_run[g] - mx) };
                m_run[g] = mx;
                let mut lsum = 0.0f32;
                gk_unroll!(k < KC => {
                    let p = if s[k][g] == f32::NEG_INFINITY { 0.0 } else { exp2_approx(s[k][g] - mx) };
                    s[k][g] = p;
                    lsum += p;
                });
                l_run[g] = l_run[g] * corr + lsum;
                gk_unroll!(e < DL => {
                    acc[g][e] *= corr;
                });
            }
        });
        gk_unroll!(k < KC => {
            let vf = decode_lane::<DL, WD>(&vw[k], kv_dtype);
            gk_unroll!(g < GH => {
                if g < g_n {
                    let p = s[k][g];
                    gk_unroll!(e < DL => {
                        acc[g][e] += p * vf[e];
                    });
                }
            });
        });
        c0 += step;
    }

    // ---- merge the NW warp states (FlashInfer `sync_state`) ----
    gk_unroll!(g < GH => {
        if g < g_n {
            let dst = so.add((wid * GH + g) * hd + lane * DL);
            gk_unroll!(e < DL => {
                *dst.add(e) = acc[g][e];
            });
            if lane == 0 {
                *smd.add((wid * GH + g) * 2) = m_run[g];
                *smd.add((wid * GH + g) * 2 + 1) = l_run[g];
            }
        }
    });
    _syncthreads();
    let vscale = if fp8 { 256.0f32 } else { 1.0 };
    let mut idx = t;
    while idx < g_n * hd {
        let g = idx >> (DL.trailing_zeros() + 5);
        let d = idx & (hd - 1);
        let mut mm = f32::NEG_INFINITY;
        gk_unroll!(w < NW => {
            let mw = *smd.add((w * GH + g) * 2);
            if mw > mm {
                mm = mw;
            }
        });
        let mut ll = 0.0f32;
        let mut oo = 0.0f32;
        if mm != f32::NEG_INFINITY {
            gk_unroll!(w < NW => {
                let mw = *smd.add((w * GH + g) * 2);
                if mw != f32::NEG_INFINITY {
                    let f = exp2_approx(mw - mm);
                    ll += *smd.add((w * GH + g) * 2 + 1) * f;
                    oo += *so.add((w * GH + g) * hd + d) * f;
                }
            });
        }
        let bh = b * n_q_heads as usize + h0 + g;
        if n_splits > 1 {
            let dst = partials.add((bh * n_splits as usize + split as usize) * (2 + hd));
            if d == 0 {
                *dst = mm;
                *dst.add(1) = ll;
            }
            *dst.add(2 + d) = oo * vscale;
        } else {
            *out.add(bh * hd + d) = if ll > 0.0 { oo * vscale / ll } else { 0.0 };
        }
        idx += NW * 32;
    }
}

macro_rules! gk_decode_attn_kernel {
    ($name:ident, $dl:expr, $kc:expr, $smem:literal) => {
        /// See the module docs (`head_dim = 32 · DL`).
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            out: *mut f32,
            partials: *mut f32,
            q: *const f32,
            k_pool: *const u8,
            v_pool: *const u8,
            block_tables: *const u32,
            seq_lens: *const u32,
            max_blocks_per_seq: u32,
            block_size: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            scale: f32,
            window: u32,
            softcap: f32,
            kv_dtype: u32,
            n_splits: u32,
        ) {
            let sm_ptr: u64;
            core::arch::asm!(
                concat!(".shared .align 16 .b8 gk_dec_smem[", $smem, "];"),
                "cvta.shared.u64 {0}, gk_dec_smem;",
                out(reg64) sm_ptr,
            );
            decode_attn_core::<{ $dl }, { $dl / 2 }, { $kc }>(
                out,
                partials,
                q,
                k_pool,
                v_pool,
                block_tables,
                seq_lens,
                max_blocks_per_seq,
                block_size,
                n_q_heads,
                n_kv_heads,
                scale,
                window,
                softcap,
                kv_dtype,
                n_splits,
                sm_ptr as *mut f32,
            );
        }
    };
}
// smem bytes = 4 * (GH*hd + NW*GH*hd + NW*GH*2) = 4 * (20*hd + 32)
// head_dim 128 (Llama / Qwen / Mistral): 4 elements per lane, 8 keys per warp per iteration.
gk_decode_attn_kernel!(gemma_k_decode_attn_d128, 4, 8, "10368");
gk_decode_attn_kernel!(gemma_k_decode_attn_d256, 8, 4, "20608");
gk_decode_attn_kernel!(gemma_k_decode_attn_d512, 16, 2, "41088");

// ---------------------------------------------------------------------------------------------
// sm_80+ variant: FlashInfer's `cp.async` multi-stage K/V pipeline (`num_stages_smem`,
// `cp_async::pred_load` + `wait_group<..>` in `BatchDecodeWithPagedKVCacheDevice`). Each warp owns
// a contiguous key range and a private smem ring of `S` tiles x `KC` keys; every lane copies (and
// later reads back) only its own `DL`-element slice of each K/V row, so the ring needs no
// barriers, and `S - 1` tiles of loads stay in flight without holding registers. The warp's
// block-table entries are cached one per lane and broadcast with `shfl`.
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async16(dst: u32, src: *const u8) {
    core::arch::asm!("cp.async.cg.shared.global [{d}], [{s}], 16;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async8(dst: u32, src: *const u8) {
    core::arch::asm!("cp.async.ca.shared.global [{d}], [{s}], 8;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async_commit() {
    core::arch::asm!("cp.async.commit_group;", options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async_wait<const N: u32>() {
    core::arch::asm!("cp.async.wait_group {n};", n = const N, options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_v4(addr: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.shared.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg32) addr,
        options(readonly, nostack),
    );
    [a, b, c, d]
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_v2(addr: u32) -> [u32; 2] {
    let (a, b): (u32, u32);
    core::arch::asm!(
        "ld.shared.v2.u32 {{{a}, {b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b,
        p = in(reg32) addr,
        options(readonly, nostack),
    );
    [a, b]
}

/// This lane's slice of one ring row (`WD` words; FP8 fills the first `DL / 4`).
#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_lane<const DL: usize, const WD: usize>(addr: u32, fp8: bool) -> [u32; WD] {
    let mut w = [0u32; WD];
    if fp8 && DL == 8 {
        let v = lds_v2(addr);
        w[0] = v[0];
        w[1] = v[1];
    } else {
        let n16 = if fp8 { DL / 16 } else { DL / 8 };
        gk_unroll!(c < 4 => {
            if c < n16 {
                let v = lds_v4(addr + (c * 16) as u32);
                w[c * 4] = v[0];
                w[c * 4 + 1] = v[1];
                w[c * 4 + 2] = v[2];
                w[c * 4 + 3] = v[3];
            }
        });
    }
    w
}

/// `cp.async` this lane's slice of a K/V row (`DL * esz` bytes) into the ring.
#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_lane<const DL: usize>(dst: u32, src: *const u8, fp8: bool) {
    if fp8 && DL == 8 {
        cp_async8(dst, src);
    } else {
        let n16 = if fp8 { DL / 16 } else { DL / 8 };
        gk_unroll!(c < 4 => {
            if c < n16 {
                cp_async16(dst + (c * 16) as u32, src.add(c * 16));
            }
        });
    }
}

/// See the section comment. Same contract and launch as [`decode_attn_core`].
#[cfg(feature = "mma")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_attn_pipe<const DL: usize, const WD: usize, const KC: usize, const S: usize>(
    out: *mut f32,
    partials: *mut f32,
    q: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_tables: *const u32,
    seq_lens: *const u32,
    max_blocks_per_seq: u32,
    block_size: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    scale: f32,
    window: u32,
    softcap: f32,
    kv_dtype: u32,
    n_splits: u32,
    sm: *mut f32,
    sm_s: u32,
) {
    let hd = DL * 32;
    let ring = S * KC; // keys per warp ring
    let lb = DL * 2; // ring bytes per lane per row (bf16 width)
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let wid = t >> 5;
    let g_full = udiv(n_q_heads as usize, n_kv_heads as usize);
    let n_sub = g_full.div_ceil(GH).max(1);
    let cta = _block_idx_x() as usize;
    let sub = urem(cta, n_sub);
    let bk = udiv(cta, n_sub);
    let b = udiv(bk, n_kv_heads as usize);
    let kvh = urem(bk, n_kv_heads as usize);
    let split = _block_idx_y() as usize;
    let g0 = sub * GH;
    let g_n = if g_full - g0 < GH { g_full - g0 } else { GH };
    let h0 = kvh * g_full + g0;

    let seq_len = *seq_lens.add(b) as usize;
    let win = window as usize;
    let start = if win > 0 && seq_len > win { seq_len - win } else { 0 };
    let total = seq_len.saturating_sub(start);
    let per = udiv(total + n_splits as usize - 1, n_splits as usize);
    let p_start = start + split * per;
    let p_end = if p_start + per < seq_len { p_start + per } else { seq_len };
    let span = p_end.saturating_sub(p_start);
    let per_w = span.div_ceil(NW);
    let ws = p_start + wid * per_w;
    let we = if ws + per_w < p_end { ws + per_w } else { p_end };
    let n_keys = we.saturating_sub(ws);
    let n_tiles = n_keys.div_ceil(KC);

    let fp8 = kv_dtype == 2;
    let qs = if softcap > 0.0 { scale } else { scale * LOG2E } * if fp8 { 256.0 } else { 1.0 };
    let mut qr = [[0.0f32; DL]; GH];
    let q_base = q.add((b * n_q_heads as usize + h0) * hd + lane * DL);
    gk_unroll!(g < GH => {
        if g < g_n {
            gk_unroll!(e < DL => {
                qr[g][e] = *q_base.add(g * hd + e) * qs;
            });
        }
    });

    let esz = if fp8 { 1usize } else { 2usize };
    let row_bytes = n_kv_heads as usize * hd * esz;
    let lane_off = (kvh * hd + lane * DL) * esz;
    let bs = block_size as usize;
    let btable = block_tables.add(b * max_blocks_per_seq as usize);
    let n_bt = max_blocks_per_seq as usize;
    let ring_base = sm_s + (wid * ring * 2 * 32 * lb) as u32;
    let slot_addr = |slot: usize, kv: usize| -> u32 { ring_base + (((slot * 2 + kv) * 32 + lane) * lb) as u32 };

    // Block-table cache: lane l holds entry `bt0 + l`.
    let mut bt0 = udiv(ws, bs);
    let mut bt_l = if bt0 + lane < n_bt && n_keys > 0 { *btable.add(bt0 + lane) } else { 0 };

    macro_rules! issue {
        ($tile:expr) => {{
            let tile: usize = $tile;
            if tile < n_tiles {
                gk_unroll!(k < KC => {
                    let j = ws + tile * KC + k;
                    if j < we {
                        let blk = udiv(j, bs);
                        if blk >= bt0 + 32 {
                            bt0 = blk;
                            bt_l = if bt0 + lane < n_bt { *btable.add(bt0 + lane) } else { 0 };
                        }
                        let phys = shfl_idx_u32(bt_l, (blk - bt0) as u32) as usize;
                        let off = (phys * bs + urem(j, bs)) * row_bytes + lane_off;
                        let slot = urem(tile, S) * KC + k;
                        cp_lane::<DL>(slot_addr(slot, 0), k_pool.add(off), fp8);
                        cp_lane::<DL>(slot_addr(slot, 1), v_pool.add(off), fp8);
                    }
                });
            }
            cp_async_commit();
        }};
    }

    let mut m_run = [f32::NEG_INFINITY; GH];
    let mut l_run = [0.0f32; GH];
    let mut acc = [[0.0f32; DL]; GH];

    gk_unroll!(st < 8 => {
        if st + 1 < S {
            issue!(st);
        }
    });
    let mut tile = 0usize;
    while tile < n_tiles {
        issue!(tile + S - 1);
        match S {
            8 => cp_async_wait::<7>(),
            6 => cp_async_wait::<5>(),
            4 => cp_async_wait::<3>(),
            3 => cp_async_wait::<2>(),
            2 => cp_async_wait::<1>(),
            _ => cp_async_wait::<0>(),
        }
        let slot0 = urem(tile, S) * KC;
        let mut s = [[0.0f32; GH]; KC];
        gk_unroll!(k < KC => {
            let kw = lds_lane::<DL, WD>(slot_addr(slot0 + k, 0), fp8);
            let kf = decode_lane::<DL, WD>(&kw, kv_dtype);
            gk_unroll!(g < GH => {
                if g < g_n {
                    let mut d = 0.0f32;
                    gk_unroll!(e < DL => {
                        d += qr[g][e] * kf[e];
                    });
                    s[k][g] = d;
                }
            });
        });
        gk_unroll!(k < KC => {
            gk_unroll!(g < GH => {
                let mut v = s[k][g];
                v += shfl_xor(v, 16);
                v += shfl_xor(v, 8);
                v += shfl_xor(v, 4);
                v += shfl_xor(v, 2);
                v += shfl_xor(v, 1);
                s[k][g] = v;
            });
        });
        let j0 = ws + tile * KC;
        gk_unroll!(g < GH => {
            if g < g_n {
                let mut mx = m_run[g];
                gk_unroll!(k < KC => {
                    let mut v = s[k][g];
                    if softcap > 0.0 {
                        v = crate::math::softcap_one(v, softcap) * LOG2E;
                    }
                    v = if j0 + k < we { v } else { f32::NEG_INFINITY };
                    s[k][g] = v;
                    if v > mx {
                        mx = v;
                    }
                });
                let corr = if m_run[g] == f32::NEG_INFINITY { 0.0 } else { exp2_approx(m_run[g] - mx) };
                m_run[g] = mx;
                let mut lsum = 0.0f32;
                gk_unroll!(k < KC => {
                    let p = if s[k][g] == f32::NEG_INFINITY { 0.0 } else { exp2_approx(s[k][g] - mx) };
                    s[k][g] = p;
                    lsum += p;
                });
                l_run[g] = l_run[g] * corr + lsum;
                gk_unroll!(e < DL => {
                    acc[g][e] *= corr;
                });
            }
        });
        gk_unroll!(k < KC => {
            if j0 + k < we {
                let vw = lds_lane::<DL, WD>(slot_addr(slot0 + k, 1), fp8);
                let vf = decode_lane::<DL, WD>(&vw, kv_dtype);
                gk_unroll!(g < GH => {
                    if g < g_n {
                        let p = s[k][g];
                        gk_unroll!(e < DL => {
                            acc[g][e] += p * vf[e];
                        });
                    }
                });
            }
        });
        tile += 1;
    }
    cp_async_wait::<0>();
    _syncthreads();

    // ---- merge the NW warp states through the (now idle) ring memory ----
    let so = sm;
    let smd = sm.add(NW * GH * hd);
    gk_unroll!(g < GH => {
        if g < g_n {
            let dst = so.add((wid * GH + g) * hd + lane * DL);
            gk_unroll!(e < DL => {
                *dst.add(e) = acc[g][e];
            });
            if lane == 0 {
                *smd.add((wid * GH + g) * 2) = m_run[g];
                *smd.add((wid * GH + g) * 2 + 1) = l_run[g];
            }
        }
    });
    _syncthreads();
    let vscale = if fp8 { 256.0f32 } else { 1.0 };
    let mut idx = t;
    while idx < g_n * hd {
        let g = idx >> (DL.trailing_zeros() + 5);
        let d = idx & (hd - 1);
        let mut mm = f32::NEG_INFINITY;
        gk_unroll!(w < NW => {
            let mw = *smd.add((w * GH + g) * 2);
            if mw > mm {
                mm = mw;
            }
        });
        let mut ll = 0.0f32;
        let mut oo = 0.0f32;
        if mm != f32::NEG_INFINITY {
            gk_unroll!(w < NW => {
                let mw = *smd.add((w * GH + g) * 2);
                if mw != f32::NEG_INFINITY {
                    let f = exp2_approx(mw - mm);
                    ll += *smd.add((w * GH + g) * 2 + 1) * f;
                    oo += *so.add((w * GH + g) * hd + d) * f;
                }
            });
        }
        let bh = b * n_q_heads as usize + h0 + g;
        if n_splits > 1 {
            let dst = partials.add((bh * n_splits as usize + split) * (2 + hd));
            if d == 0 {
                *dst = mm;
                *dst.add(1) = ll;
            }
            *dst.add(2 + d) = oo * vscale;
        } else {
            *out.add(bh * hd + d) = if ll > 0.0 { oo * vscale / ll } else { 0.0 };
        }
        idx += NW * 32;
    }
}

macro_rules! gk_decode_attn_pipe_kernel {
    ($name:ident, $dl:expr, $kc:expr, $st:expr, $smem:literal) => {
        /// `cp.async`-pipelined decode attention (sm_80+); see [`decode_attn_pipe`].
        #[cfg(feature = "mma")]
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            out: *mut f32,
            partials: *mut f32,
            q: *const f32,
            k_pool: *const u8,
            v_pool: *const u8,
            block_tables: *const u32,
            seq_lens: *const u32,
            max_blocks_per_seq: u32,
            block_size: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            scale: f32,
            window: u32,
            softcap: f32,
            kv_dtype: u32,
            n_splits: u32,
        ) {
            let sm_ptr: u64;
            let sm_s: u32;
            core::arch::asm!(
                concat!(".shared .align 16 .b8 gk_pipe_smem[", $smem, "];"),
                "cvta.shared.u64 {0}, gk_pipe_smem;",
                "mov.u32 {1}, gk_pipe_smem;",
                out(reg64) sm_ptr,
                out(reg32) sm_s,
            );
            decode_attn_pipe::<{ $dl }, { $dl / 2 }, { $kc }, { $st }>(
                out,
                partials,
                q,
                k_pool,
                v_pool,
                block_tables,
                seq_lens,
                max_blocks_per_seq,
                block_size,
                n_q_heads,
                n_kv_heads,
                scale,
                window,
                softcap,
                kv_dtype,
                n_splits,
                sm_ptr as *mut f32,
                sm_s,
            );
        }
    };
}
// smem = max(ring NW*S*KC*2*32*2*DL, merge 4*(NW*GH*hd + NW*GH*2)) bytes
//   hd256: ring 4*8*128*8 = 32768, merge 16512 -> 32768
//   hd512: ring 4*4*128*16 = 32768, merge 32896 -> 32896
gk_decode_attn_pipe_kernel!(gemma_k_decode_attn_pipe_d256, 8, 2, 4, "32768");
gk_decode_attn_pipe_kernel!(gemma_k_decode_attn_pipe_d512, 16, 1, 4, "32896");

/// Log-sum-exp merge of `n_splits` partial states (log2-domain `m`) per `(b, q_head)`.
/// Launch `grid = (batch * n_q_heads, 1, 1)`, `block = (128, 1, 1)`; `n_splits <= 256`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_k_decode_reduce(
    out: *mut f32,
    partials: *const f32,
    n_total_heads: u32,
    n_splits: u32,
    head_dim: u32,
) {
    let bh = _block_idx_x() as usize;
    if bh >= n_total_heads as usize {
        return;
    }
    let sm_ptr: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 gk_red_smem[1024];",
        "cvta.shared.u64 {0}, gk_red_smem;",
        out(reg64) sm_ptr,
    );
    let sw = sm_ptr as *mut f32; // per-split weight exp2(m_s - M) (n_splits <= 256)
    let t = _thread_idx_x() as usize;
    let hd = head_dim as usize;
    let ns = if n_splits > 256 { 256 } else { n_splits as usize };
    let stride = 2 + hd;
    let base = partials.add(bh * n_splits as usize * stride);
    let mut mm = f32::NEG_INFINITY;
    let mut s = 0usize;
    while s < ns {
        let l = *base.add(s * stride + 1);
        let m = *base.add(s * stride);
        if l > 0.0 && m > mm {
            mm = m;
        }
        s += 1;
    }
    let mut s = t;
    while s < ns {
        let l = *base.add(s * stride + 1);
        let m = *base.add(s * stride);
        *sw.add(s) = if l > 0.0 && mm != f32::NEG_INFINITY { exp2_approx(m - mm) } else { 0.0 };
        s += 128;
    }
    _syncthreads();
    let mut lt = 0.0f32;
    let mut s = 0usize;
    while s < ns {
        lt += *base.add(s * stride + 1) * *sw.add(s);
        s += 1;
    }
    let inv = if lt > 0.0 { 1.0 / lt } else { 0.0 };
    let mut d = t;
    while d < hd {
        let mut o = 0.0f32;
        let mut s = 0usize;
        while s < ns {
            let w = *sw.add(s);
            if w != 0.0 {
                o += *base.add(s * stride + 2 + d) * w;
            }
            s += 1;
        }
        *out.add(bh * hd + d) = o * inv;
        d += 128;
    }
}

/// Log-sum-exp merge of `n_splits` partial states (log2-domain `m`) per `(b, q_head)`,
/// writing 40-byte `ActQ8` blocks directly (skipping the f32 `attn` write/read + quantize launch).
/// Launch `grid = (batch * n_q_heads, 1, 1)`, `block = (128, 1, 1)`; `n_splits <= 256`,
/// `head_dim` a multiple of 32 (256 or 512).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_k_decode_reduce_act_q8(
    out_act: *mut u8,
    partials: *const f32,
    n_total_heads: u32,
    n_splits: u32,
    head_dim: u32,
) {
    let bh = _block_idx_x() as usize;
    if bh >= n_total_heads as usize {
        return;
    }
    let sm_ptr: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 gk_red_q8_smem[1024];",
        "cvta.shared.u64 {0}, gk_red_q8_smem;",
        out(reg64) sm_ptr,
    );
    let sw = sm_ptr as *mut f32; // per-split weight exp2(m_s - M) (n_splits <= 256)
    let t = _thread_idx_x() as usize;
    let wid = t >> 5;
    let lane = t & 31;
    let hd = head_dim as usize;
    let n_blk = hd >> 5;
    let ns = if n_splits > 256 { 256 } else { n_splits as usize };
    let stride = 2 + hd;
    let base = partials.add(bh * n_splits as usize * stride);
    let mut mm = f32::NEG_INFINITY;
    let mut s = 0usize;
    while s < ns {
        let l = *base.add(s * stride + 1);
        let m = *base.add(s * stride);
        if l > 0.0 && m > mm {
            mm = m;
        }
        s += 1;
    }
    let mut s = t;
    while s < ns {
        let l = *base.add(s * stride + 1);
        let m = *base.add(s * stride);
        *sw.add(s) = if l > 0.0 && mm != f32::NEG_INFINITY { exp2_approx(m - mm) } else { 0.0 };
        s += 128;
    }
    _syncthreads();
    let mut lt = 0.0f32;
    let mut s = 0usize;
    while s < ns {
        lt += *base.add(s * stride + 1) * *sw.add(s);
        s += 1;
    }
    let inv = if lt > 0.0 { 1.0 / lt } else { 0.0 };

    // 4 warps = 128 threads; each warp reduces and quantizes 1 32-element block per iteration.
    let mut b32 = wid;
    while b32 < n_blk {
        let d = b32 * 32 + lane;
        let mut o = 0.0f32;
        let mut s = 0usize;
        while s < ns {
            let w = *sw.add(s);
            if w != 0.0 {
                o += *base.add(s * stride + 2 + d) * w;
            }
            s += 1;
        }
        let v = o * inv;
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_max_f32(av);
        let dq = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let sc = v * id;
        let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
        if qi > 127 {
            qi = 127;
        } else if qi < -127 {
            qi = -127;
        }
        let sum_q = warp_sum_i32(qi);
        let dst = out_act.add((bh * n_blk + b32) * 40);
        if lane == 0 {
            *(dst as *mut f32) = dq;
            *(dst.add(4) as *mut i32) = sum_q;
        }
        *dst.add(8 + lane) = (qi as i8) as u8;
        b32 += 4;
    }
}

// =============================================================================================
// Small-batch (m = 2..64) Q8_0 x ActQ8 int8 tensor-core GEMM with split-K
// (`gemma_k_w8a8_sk_t{16,32,64}` + `gemma_k_splitk_reduce`).
//
// llama.cpp `mmq.cuh` structure for the memory-bound decode regime: weight tiles (64 rows x 8
// Q8_0 blocks = 64 x 272 B) and activation tiles (`NT * 8` tokens x 8 `ActQ8` blocks) are staged
// in shared memory by coalesced `cp.async` copies (`load_tiles_q8_0` / `load_tiles_q8_1`
// analogue), consumed by `mma.m16n8k32.s8` (`vec_dot_q8_0_q8_1_mma`), and K is split across CTAs
// (`mul_mat_q_process_tile` + `mul_mat_q_stream_k_fixup`, here as fixed split-K partials plus a
// reduce) so skinny projections (Gemma `ffn_down` 10240 -> 2560, `attn_output` 2048 -> 2560)
// fill the GPU: the register-direct W8A8 tile launches only `n_out / 16` CTAs there, and the
// smem-tiled 128x32 one has no split-K at all.
//
// CTA = 4 warps; warp `w` owns weight rows `16w..16w+16` of the tile and all `NT` token tiles.
// Smem stage: W `[64][272]` (row stride 68 words -> conflict-free A-fragment reads) then A
// `[NT*8][336]` (8 x 40-byte `ActQ8` blocks + 16 B pad -> conflict-free B-fragment reads).
// Launch: `grid = (ceil(n_out / 64), n_splits)`, `block = 128`, dynamic smem `ST * stage`.
// Preconditions (host): `n_in % 256 == 0`, `w` and `x_act` 16 / 8-byte aligned, `m <= NT * 8`.
// `n_splits == 1` writes `y[m][n_out]`; else `part[split][m][n_out]` for `gemma_k_splitk_reduce`.
// =============================================================================================

#[cfg(feature = "mma")]
core::arch::global_asm!(".extern .shared .align 128 .b8 gk_dyn_smem[];");

#[cfg(feature = "mma")]
const SK_ROWS: usize = 64;
#[cfg(feature = "mma")]
const SK_WROW: usize = 272; // 8 Q8_0 blocks
#[cfg(feature = "mma")]
const SK_AROW: usize = 336; // 8 ActQ8 blocks (320 B) + 16 B pad

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_u16x2_b2(addr: u32) -> u32 {
    let out: u32;
    core::arch::asm!(
        "{{ .reg .b32 %lo, %hi; ld.shared.u16 %lo, [{a}]; ld.shared.u16 %hi, [{a}+2]; bfi.b32 {o}, %hi, %lo, 16, 16; }}",
        o = out(reg32) out,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    out
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_u32(addr: u32) -> u32 {
    let r: u32;
    core::arch::asm!("ld.shared.b32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) addr, options(readonly, nostack));
    r
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn lds_f16_f32(addr: u32) -> f32 {
    let bits: u32;
    core::arch::asm!(
        "{{ .reg .b16 %h; .reg .f32 %f; ld.shared.b16 %h, [{a}]; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
        o = out(reg32) bits,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    f32::from_bits(bits)
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn mma_s8(a: [u32; 4], b: [u32; 2]) -> [i32; 4] {
    let (d0, d1, d2, d3): (i32, i32, i32, i32);
    let z = 0i32;
    core::arch::asm!(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{z},{z},{z},{z}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b[0], b1 = in(reg32) b[1],
        z = in(reg32) z,
        options(pure, nomem, nostack),
    );
    [d0, d1, d2, d3]
}

#[cfg(feature = "mma")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn w8a8_sk_core<const NT: usize, const ST: usize>(
    y: *mut f32,
    part: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    n_splits: u32,
    sm_s: u32,
) {
    let ntok = NT * 8;
    let stage = SK_ROWS * SK_WROW + ntok * SK_AROW;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let wid = t >> 5;
    let group = lane >> 2;
    let tig = lane & 3;
    let row0 = _block_idx_x() as usize * SK_ROWS;
    let split = _block_idx_y() as usize;
    let nblk = (n_in >> 5) as usize;
    let n_chunks = nblk >> 3;
    let per = udiv(n_chunks + n_splits as usize - 1, n_splits as usize);
    let c_begin = split * per;
    let c_end = if c_begin + per < n_chunks { c_begin + per } else { n_chunks };
    let n_my = c_end.saturating_sub(c_begin);
    let row_bytes = nblk * 34;
    let a_stride = nblk * 40;
    let mm = m as usize;
    let no = n_out as usize;

    // Producer: every thread copies its share of the stage (W: 64 rows x 17 x 16 B; A: tokens x
    // 8 blocks x 5 x 8 B). Out-of-range rows / tokens are skipped (masked at the store).
    macro_rules! issue {
        ($ci:expr) => {{
            let ci: usize = $ci;
            if ci < n_my {
                let c = c_begin + ci;
                let base = sm_s + (urem(ci, ST) * stage) as u32;
                let mut i = t;
                while i < SK_ROWS * 17 {
                    let r = i / 17;
                    let col = i - r * 17;
                    if row0 + r < no {
                        cp_async16(
                            base + (r * SK_WROW + col * 16) as u32,
                            w.add((row0 + r) * row_bytes + c * SK_WROW + col * 16),
                        );
                    }
                    i += 128;
                }
                let abase = base + (SK_ROWS * SK_WROW) as u32;
                let mut i = t;
                while i < ntok * 40 {
                    let tok = i / 40;
                    let rem = i - tok * 40;
                    if tok < mm {
                        // rem = blk * 5 + piece
                        let blk = rem / 5;
                        let piece = rem - blk * 5;
                        cp_async8(
                            abase + (tok * SK_AROW + blk * 40 + piece * 8) as u32,
                            x_act.add(tok * a_stride + (c * 8 + blk) * 40 + piece * 8),
                        );
                    }
                    i += 128;
                }
            }
            cp_async_commit();
        }};
    }

    let mut acc = [[0.0f32; 4]; NT];
    gk_unroll!(st < 8 => {
        if st + 1 < ST {
            issue!(st);
        }
    });
    let mut ci = 0usize;
    while ci < n_my {
        issue!(ci + ST - 1);
        match ST {
            4 => cp_async_wait::<3>(),
            3 => cp_async_wait::<2>(),
            2 => cp_async_wait::<1>(),
            _ => cp_async_wait::<0>(),
        }
        _syncthreads();
        let base = sm_s + (urem(ci, ST) * stage) as u32;
        let wlo = base + ((wid * 16 + group) * SK_WROW) as u32;
        let whi = wlo + (8 * SK_WROW) as u32;
        let abase = base + (SK_ROWS * SK_WROW) as u32;
        gk_unroll!(blk < 8 => {
            let bo = (blk * 34) as u32;
            let a = [
                lds_u16x2_b2(wlo + bo + 2 + (tig * 4) as u32),
                lds_u16x2_b2(whi + bo + 2 + (tig * 4) as u32),
                lds_u16x2_b2(wlo + bo + 18 + (tig * 4) as u32),
                lds_u16x2_b2(whi + bo + 18 + (tig * 4) as u32),
            ];
            let sw0 = lds_f16_f32(wlo + bo);
            let sw1 = lds_f16_f32(whi + bo);
            gk_unroll!(nt < NT => {
                let tb = abase + ((nt * 8 + group) * SK_AROW + blk * 40 + 8 + tig * 4) as u32;
                let bfr = [lds_u32(tb), lds_u32(tb + 16)];
                let ts = abase + ((nt * 8 + tig * 2) * SK_AROW + blk * 40) as u32;
                let sx0 = f32::from_bits(lds_u32(ts));
                let sx1 = f32::from_bits(lds_u32(ts + SK_AROW as u32));
                let d = mma_s8(a, bfr);
                acc[nt][0] += d[0] as f32 * (sw0 * sx0);
                acc[nt][1] += d[1] as f32 * (sw0 * sx1);
                acc[nt][2] += d[2] as f32 * (sw1 * sx0);
                acc[nt][3] += d[3] as f32 * (sw1 * sx1);
            });
        });
        _syncthreads();
        ci += 1;
    }
    cp_async_wait::<0>();

    let dst = if n_splits > 1 { part.add(split * mm * no) } else { y };
    let r_lo = row0 + wid * 16 + group;
    gk_unroll!(nt < NT => {
        let t0 = nt * 8 + tig * 2;
        let v = acc[nt];
        if r_lo < no {
            if t0 < mm {
                *dst.add(t0 * no + r_lo) = v[0];
            }
            if t0 + 1 < mm {
                *dst.add((t0 + 1) * no + r_lo) = v[1];
            }
        }
        if r_lo + 8 < no {
            if t0 < mm {
                *dst.add(t0 * no + r_lo + 8) = v[2];
            }
            if t0 + 1 < mm {
                *dst.add((t0 + 1) * no + r_lo + 8) = v[3];
            }
        }
    });
}

macro_rules! gk_w8a8_sk_kernel {
    ($name:ident, $nt:expr, $st:expr) => {
        /// Split-K small-batch W8A8 GEMM; see the section comment above.
        #[cfg(feature = "mma")]
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            part: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
            n_splits: u32,
        ) {
            let sm_s: u32;
            core::arch::asm!("mov.u32 {0}, gk_dyn_smem;", out(reg32) sm_s);
            w8a8_sk_core::<{ $nt }, { $st }>(y, part, w, x_act, m, n_in, n_out, n_splits, sm_s);
        }
    };
}
// dynamic smem = ST * (64*272 + NT*8*336): t16 4*22784 = 91136, t32 3*28160 = 84480, t64 2*38912 = 77824
gk_w8a8_sk_kernel!(gemma_k_w8a8_sk_t16, 2, 4);
gk_w8a8_sk_kernel!(gemma_k_w8a8_sk_t32, 4, 3);
gk_w8a8_sk_kernel!(gemma_k_w8a8_sk_t64, 8, 2);

// =============================================================================================
// Small-batch (m = 2..64) Q4_0 / Q4_1 x ActQ8 int8 tensor-core GEMM with split-K
// (`gemma_k_w4_sk_{q40,q41}_t{16,32,64}`, same split-K reduce as the Q8_0 kernel).
//
// Same structure as `w8a8_sk_core`; only the weight tile differs: GGML Q4_0 blocks (18 B: f16 `d`, 16 bytes
// of nibbles, element `j` = low nibble of byte `j`, element `j + 16` = high nibble) or Q4_1 blocks (20 B: f16
// `d`, f16 `m`, nibbles; value = `d * q + m`), 8 blocks per K-chunk (144 / 160 B per row, 16-byte aligned
// because `n_in % 256 == 0`). The unsigned nibbles go straight into the s8 MMA A-fragments (0..15 fits s8):
//   Q4_0: sum_k (q_k - 8) x_k = mma - 8 * sumq_x        (`sumq_x` = the i32 sum already stored in ActQ8)
//   Q4_1: sum_k (d q_k + m) x_k = d * dx * mma + m * dx * sumq_x
// so the weights are read from HBM exactly once at 4 bits and never dequantized to memory.
// Weight smem row stride: 144 B (Q4_0, 36 words -> conflict-free A reads) / 176 B (Q4_1, 160 B + pad).
// Preconditions (host): `n_in % 256 == 0`, `w` 16 / `x_act` 8-byte aligned, `m <= NT * 8`.
// =============================================================================================

#[cfg(feature = "mma")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn w4_sk_core<const Q1: bool, const NT: usize, const ST: usize>(
    y: *mut f32,
    part: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    n_splits: u32,
    sm_s: u32,
) {
    let wblk: usize = if Q1 { 20 } else { 18 }; // global block bytes
    let wchunk: usize = wblk * 8; // 144 / 160 B per row per K-chunk
    let wpieces: usize = wchunk / 16; // 9 / 10 cp.async16 per row per chunk
    let wrow: usize = if Q1 { 176 } else { 144 }; // smem row stride
    let qoff: usize = if Q1 { 4 } else { 2 }; // nibble bytes start inside a block
    let ntok = NT * 8;
    let stage = SK_ROWS * wrow + ntok * SK_AROW;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let wid = t >> 5;
    let group = lane >> 2;
    let tig = lane & 3;
    let row0 = _block_idx_x() as usize * SK_ROWS;
    let split = _block_idx_y() as usize;
    let nblk = (n_in >> 5) as usize;
    let n_chunks = nblk >> 3;
    let per = udiv(n_chunks + n_splits as usize - 1, n_splits as usize);
    let c_begin = split * per;
    let c_end = if c_begin + per < n_chunks { c_begin + per } else { n_chunks };
    let n_my = c_end.saturating_sub(c_begin);
    let row_bytes = nblk * wblk;
    let a_stride = nblk * 40;
    let mm = m as usize;
    let no = n_out as usize;

    macro_rules! issue {
        ($ci:expr) => {{
            let ci: usize = $ci;
            if ci < n_my {
                let c = c_begin + ci;
                let base = sm_s + (urem(ci, ST) * stage) as u32;
                let mut i = t;
                while i < SK_ROWS * wpieces {
                    let r = udiv(i, wpieces);
                    let col = i - r * wpieces;
                    if row0 + r < no {
                        cp_async16(
                            base + (r * wrow + col * 16) as u32,
                            w.add((row0 + r) * row_bytes + c * wchunk + col * 16),
                        );
                    }
                    i += 128;
                }
                let abase = base + (SK_ROWS * wrow) as u32;
                let mut i = t;
                while i < ntok * 40 {
                    let tok = i / 40;
                    let rem = i - tok * 40;
                    if tok < mm {
                        let blk = rem / 5;
                        let piece = rem - blk * 5;
                        cp_async8(
                            abase + (tok * SK_AROW + blk * 40 + piece * 8) as u32,
                            x_act.add(tok * a_stride + (c * 8 + blk) * 40 + piece * 8),
                        );
                    }
                    i += 128;
                }
            }
            cp_async_commit();
        }};
    }

    let mut acc = [[0.0f32; 4]; NT];
    gk_unroll!(st < 8 => {
        if st + 1 < ST {
            issue!(st);
        }
    });
    let mut ci = 0usize;
    while ci < n_my {
        issue!(ci + ST - 1);
        match ST {
            4 => cp_async_wait::<3>(),
            3 => cp_async_wait::<2>(),
            2 => cp_async_wait::<1>(),
            _ => cp_async_wait::<0>(),
        }
        _syncthreads();
        let base = sm_s + (urem(ci, ST) * stage) as u32;
        let wlo = base + ((wid * 16 + group) * wrow) as u32;
        let whi = wlo + (8 * wrow) as u32;
        let abase = base + (SK_ROWS * wrow) as u32;
        gk_unroll!(blk < 8 => {
            let bo = (blk * wblk) as u32;
            let qa = (qoff + tig * 4) as u32;
            let (w_lo, w_hi) = if Q1 {
                (lds_u32(wlo + bo + qa), lds_u32(whi + bo + qa))
            } else {
                (lds_u16x2_b2(wlo + bo + qa), lds_u16x2_b2(whi + bo + qa))
            };
            let a = [
                w_lo & 0x0f0f_0f0f,
                w_hi & 0x0f0f_0f0f,
                (w_lo >> 4) & 0x0f0f_0f0f,
                (w_hi >> 4) & 0x0f0f_0f0f,
            ];
            let sw0 = lds_f16_f32(wlo + bo);
            let sw1 = lds_f16_f32(whi + bo);
            let (mw0, mw1) = if Q1 { (lds_f16_f32(wlo + bo + 2), lds_f16_f32(whi + bo + 2)) } else { (0.0, 0.0) };
            gk_unroll!(nt < NT => {
                let tb = abase + ((nt * 8 + group) * SK_AROW + blk * 40 + 8 + tig * 4) as u32;
                let bfr = [lds_u32(tb), lds_u32(tb + 16)];
                let ts = abase + ((nt * 8 + tig * 2) * SK_AROW + blk * 40) as u32;
                let sx0 = f32::from_bits(lds_u32(ts));
                let sx1 = f32::from_bits(lds_u32(ts + SK_AROW as u32));
                let sq0 = lds_u32(ts + 4) as i32;
                let sq1 = lds_u32(ts + SK_AROW as u32 + 4) as i32;
                let d = mma_s8(a, bfr);
                if Q1 {
                    acc[nt][0] += d[0] as f32 * (sw0 * sx0) + sq0 as f32 * (mw0 * sx0);
                    acc[nt][1] += d[1] as f32 * (sw0 * sx1) + sq1 as f32 * (mw0 * sx1);
                    acc[nt][2] += d[2] as f32 * (sw1 * sx0) + sq0 as f32 * (mw1 * sx0);
                    acc[nt][3] += d[3] as f32 * (sw1 * sx1) + sq1 as f32 * (mw1 * sx1);
                } else {
                    acc[nt][0] += (d[0] - 8 * sq0) as f32 * (sw0 * sx0);
                    acc[nt][1] += (d[1] - 8 * sq1) as f32 * (sw0 * sx1);
                    acc[nt][2] += (d[2] - 8 * sq0) as f32 * (sw1 * sx0);
                    acc[nt][3] += (d[3] - 8 * sq1) as f32 * (sw1 * sx1);
                }
            });
        });
        _syncthreads();
        ci += 1;
    }
    cp_async_wait::<0>();

    let dst = if n_splits > 1 { part.add(split * mm * no) } else { y };
    let r_lo = row0 + wid * 16 + group;
    gk_unroll!(nt < NT => {
        let t0 = nt * 8 + tig * 2;
        let v = acc[nt];
        if r_lo < no {
            if t0 < mm {
                *dst.add(t0 * no + r_lo) = v[0];
            }
            if t0 + 1 < mm {
                *dst.add((t0 + 1) * no + r_lo) = v[1];
            }
        }
        if r_lo + 8 < no {
            if t0 < mm {
                *dst.add(t0 * no + r_lo + 8) = v[2];
            }
            if t0 + 1 < mm {
                *dst.add((t0 + 1) * no + r_lo + 8) = v[3];
            }
        }
    });
}

macro_rules! gk_w4_sk_kernel {
    ($name:ident, $q1:expr, $nt:expr, $st:expr) => {
        /// Split-K small-batch W4A8 GEMM; see the section comment above.
        #[cfg(feature = "mma")]
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            part: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
            n_splits: u32,
        ) {
            let sm_s: u32;
            core::arch::asm!("mov.u32 {0}, gk_dyn_smem;", out(reg32) sm_s);
            w4_sk_core::<{ $q1 }, { $nt }, { $st }>(y, part, w, x_act, m, n_in, n_out, n_splits, sm_s);
        }
    };
}
// dynamic smem = ST * (64 * WROW + NT*8*336):
//   q40: t16 4*14592 = 58368, t32 4*19968 = 79872, t64 3*30720 = 92160
//   q41: t16 4*16640 = 66560, t32 4*22016 = 88064, t64 3*32768 = 98304
gk_w4_sk_kernel!(gemma_k_w4_sk_q40_t16, false, 2, 4);
gk_w4_sk_kernel!(gemma_k_w4_sk_q40_t32, false, 4, 4);
gk_w4_sk_kernel!(gemma_k_w4_sk_q40_t64, false, 8, 3);
gk_w4_sk_kernel!(gemma_k_w4_sk_q41_t16, true, 2, 4);
gk_w4_sk_kernel!(gemma_k_w4_sk_q41_t32, true, 4, 4);
gk_w4_sk_kernel!(gemma_k_w4_sk_q41_t64, true, 8, 3);

/// `y[i] = sum_s part[s * n + i]` for `i < n` (split-K reduction). `grid = ceil(n / 256)`, `block = 256`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_k_splitk_reduce(y: *mut f32, part: *const f32, n: u32, n_splits: u32) {
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= n as usize {
        return;
    }
    let mut a = 0.0f32;
    let mut s = 0usize;
    while s < n_splits as usize {
        a += *part.add(s * n as usize + i);
        s += 1;
    }
    *y.add(i) = a;
}

// =============================================================================================
// Fused Gemma decode QKV epilogue (`gemma_k_qkv_post_d{256,512}`): per (token, head) one warp
//   q head : RMSNorm (q_norm) -> NEOX RoPE -> q_out
//   k head : RMSNorm (k_norm) -> NEOX RoPE -> paged K pool (slot[token], kv dtype)
//   v head : RMSNorm (no weight)          -> paged V pool
// replacing split3_rows + rms_norm(q) + rope(q) + rms_norm(k) + rms_norm(v) + rope(k) +
// paged_kv_write (7 launches per own-KV layer, 2 per shared-KV layer) with one. Same math as
// `rms_norm_f32` / `rope_neox_f32` / `paged_kv_write_f32` (`math::rms_scale`,
// `math::rope_pair`, `math::write_kv_elem`); only the sum-of-squares order differs.
// Lane `l` owns dims `l*DL..l*DL+DL`; its NEOX partner (`kk +- hd/2`) lives in lane `l ^ 16`.
// Source rows: q at `src_q + t*stride_q + h*hd`, k at `src_k + t*stride_kv + h*hd`, v likewise
// (fused `[q | k | v]` rows or separate buffers). `own_kv == 0` processes only the q heads.
// Launch `grid = (ceil(m * n_slots / 4), 1, 1)`, `block = 128`, `n_slots = nq + (own ? 2*nkv : 0)`.
// =============================================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qkv_post_core<const DL: usize>(
    q_out: *mut f32,
    k_pool: *mut u8,
    v_pool: *mut u8,
    src_q: *const f32,
    src_k: *const f32,
    src_v: *const f32,
    stride_q: u32,
    stride_kv: u32,
    q_norm: *const f32,
    k_norm: *const f32,
    cos: *const f32,
    sin: *const f32,
    slots: *const u32,
    m: u32,
    nq: u32,
    nkv: u32,
    own_kv: u32,
    eps: f32,
    kv_dtype: u32,
) {
    let hd = DL * 32;
    let half = hd / 2;
    let lane = _thread_idx_x() as usize & 31;
    let gw = _block_idx_x() as usize * 4 + (_thread_idx_x() as usize >> 5);
    let n_slots = nq as usize + if own_kv != 0 { 2 * nkv as usize } else { 0 };
    let t = udiv(gw, n_slots);
    if t >= m as usize {
        return; // whole warp
    }
    let sl = gw - t * n_slots;
    let (kind, h) = if sl < nq as usize {
        (0usize, sl)
    } else if sl < (nq + nkv) as usize {
        (1, sl - nq as usize)
    } else {
        (2, sl - (nq + nkv) as usize)
    };
    let src = match kind {
        0 => src_q.add(t * stride_q as usize + h * hd),
        1 => src_k.add(t * stride_kv as usize + h * hd),
        _ => src_v.add(t * stride_kv as usize + h * hd),
    };
    let d0 = lane * DL;
    let mut x = [0.0f32; DL];
    let mut ss = 0.0f32;
    gk_unroll!(e < DL => {
        x[e] = *src.add(d0 + e);
        ss += x[e] * x[e];
    });
    ss += shfl_xor(ss, 16);
    ss += shfl_xor(ss, 8);
    ss += shfl_xor(ss, 4);
    ss += shfl_xor(ss, 2);
    ss += shfl_xor(ss, 1);
    let sc = crate::math::rms_scale(ss, hd as f32, eps);
    let w = match kind {
        0 => q_norm,
        1 => k_norm,
        _ => core::ptr::null(),
    };
    gk_unroll!(e < DL => {
        x[e] = if w.is_null() { x[e] * sc } else { x[e] * sc * *w.add(d0 + e) };
    });
    if kind < 2 {
        let lo = lane < 16;
        let kk0 = (lane & 15) * DL;
        let cb = t * half + kk0;
        gk_unroll!(e < DL => {
            let p = shfl_xor(x[e], 16);
            let c = *cos.add(cb + e);
            let s = *sin.add(cb + e);
            x[e] = if lo { crate::math::rope_pair(x[e], p, c, s).0 } else { crate::math::rope_pair(p, x[e], c, s).1 };
        });
    }
    if kind == 0 {
        let dst = q_out.add((t * nq as usize + h) * hd + d0);
        gk_unroll!(e < DL => {
            *dst.add(e) = x[e];
        });
    } else {
        let slot = *slots.add(t) as usize;
        let pool = if kind == 1 { k_pool } else { v_pool };
        let base = (slot * nkv as usize + h) * hd + d0;
        gk_unroll!(e < DL => {
            crate::math::write_kv_elem(pool, base + e, x[e], kv_dtype);
        });
    }
}

macro_rules! gk_qkv_post_kernel {
    ($name:ident, $dl:expr) => {
        /// Fused QKV epilogue; see [`qkv_post_core`].
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            q_out: *mut f32,
            k_pool: *mut u8,
            v_pool: *mut u8,
            src_q: *const f32,
            src_k: *const f32,
            src_v: *const f32,
            stride_q: u32,
            stride_kv: u32,
            q_norm: *const f32,
            k_norm: *const f32,
            cos: *const f32,
            sin: *const f32,
            slots: *const u32,
            m: u32,
            nq: u32,
            nkv: u32,
            own_kv: u32,
            eps: f32,
            kv_dtype: u32,
        ) {
            qkv_post_core::<{ $dl }>(
                q_out, k_pool, v_pool, src_q, src_k, src_v, stride_q, stride_kv, q_norm, k_norm, cos, sin, slots, m,
                nq, nkv, own_kv, eps, kv_dtype,
            );
        }
    };
}
gk_qkv_post_kernel!(gemma_k_qkv_post_d256, 8);
gk_qkv_post_kernel!(gemma_k_qkv_post_d512, 16);
