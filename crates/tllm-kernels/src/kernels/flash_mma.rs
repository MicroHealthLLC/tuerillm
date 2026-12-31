//! Tensor-core (`mma.sync.m16n8k16.f16`, f32 accumulate) FlashAttention-2 paged prefill
//! for Ampere/Ada (`sm_80+`, only built with the `mma` feature into the sm_80 PTX).
//!
//! Same contract as `paged_flash_prefill_f32` (the CUDA-core fallback): `q`/`out` are
//! `[chunk_len, n_q_heads, HD]` f32; chunk token `i` sits at absolute position
//! `start_pos + i` and attends causally to `[window_start, start_pos + i]` of the paged K/V
//! pool (its own K/V already written), with optional `softcap` and sliding `window`.
//!
//! Layout of one CTA (`32 * RW * DW` threads, `grid = (ceil(chunk_len*gqa / (16*RW)), n_kv_heads)`):
//! * Rows are packed `(token, q_head)` pairs that share the CTA's KV head (GQA packing), so
//!   each K/V tile is fetched + converted once for all `16 * RW` query rows.
//! * Warp `(rw, dw)` owns query rows `[16*rw, 16*rw+16)` and the head-dim slice
//!   `[sl*dw, sl*dw+sl)` (`sl = HD/DW = 128`). `S = Q·Kᵀ` is split-K over the `DW` slices
//!   (partials summed through shared memory in a fixed order, so every warp of a row group
//!   sees bit-identical scores), the online softmax runs in registers, and
//!   `O[:, slice] += P·V[:, slice]` keeps a 16×sl f32 accumulator per warp — that is what lets head_dim 512 fit.
//! * K/V tiles of `N` keys are staged as f16 in XOR-swizzled shared memory (conflict-free
//!   `ldmatrix`, `.trans` for V). FP8 E4M3 converts exactly to f16 by a bit shift (value/256,
//!   folded back into the score scale and the output normalisation); F16 is copied; BF16 is
//!   rounded to f16.
//! * The next tile's global K/V loads are issued (into registers) right after the current
//!   tile lands in smem, hiding their latency behind the tile's mma work.
//!
//! Configurations (tuned on RTX 4090; ~225-250 regs/thread → one CTA per SM):
//! HD128 → (DW 1, RW 8, N 32, 256 thr, 32 KB smem); HD256 → (DW 2, RW 4, N 32, 256 thr, 48 KB);
//! HD512 → (DW 4, RW 2, N 16, 256 thr, 40 KB). The host launcher in `tllm-cuda::ptx`
//! (`paged_attn_prefill_impl`) mirrors the (rows = 16·RW, threads) of each entry.

// `fa_unroll!` emits constant-index arms that are dead for small limits (guarded by `if i < LIM`).
#![allow(unconditional_panic)]

use crate::math;
use core::arch::nvptx::*;

/// Expand `$body` for the constant indices `0..16` that are `< $lim` (forces full unrolling
/// so the fragment arrays stay in registers instead of spilling to `.local`).
macro_rules! fa_unroll {
    ($i:ident < $lim:expr => $body:block) => {
        fa_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

const LOG2E: f32 = core::f32::consts::LOG2_E;
/// Distance columns of the per-warp relative-bias tile (16 rows + 32 keys).
const NWD: usize = 48;

#[inline(always)]
unsafe fn mma_f16(c: &mut [f32; 4], a: &[u32; 4], b0: u32, b1: u32) {
    let (mut c0, mut c1, mut c2, mut c3) = (c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), c[3].to_bits());
    core::arch::asm!(
        "{{",
        ".reg .f32 cf0,cf1,cf2,cf3;",
        "mov.b32 cf0, {c0};",
        "mov.b32 cf1, {c1};",
        "mov.b32 cf2, {c2};",
        "mov.b32 cf3, {c3};",
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{cf0,cf1,cf2,cf3}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{cf0,cf1,cf2,cf3}};",
        "mov.b32 {c0}, cf0;",
        "mov.b32 {c1}, cf1;",
        "mov.b32 {c2}, cf2;",
        "mov.b32 {c3}, cf3;",
        "}}",
        c0 = inout(reg32) c0, c1 = inout(reg32) c1, c2 = inout(reg32) c2, c3 = inout(reg32) c3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b0, b1 = in(reg32) b1,
        options(pure, nomem, nostack),
    );
    *c = [f32::from_bits(c0), f32::from_bits(c1), f32::from_bits(c2), f32::from_bits(c3)];
}

#[inline(always)]
unsafe fn ldsm_x4(addr: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r0},{r1},{r2},{r3}}}, [{a}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn ldsm_x4_trans(addr: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{r0},{r1},{r2},{r3}}}, [{a}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn st_shared_v4(addr: u32, v: [u32; 4]) {
    core::arch::asm!(
        "st.shared.v4.b32 [{a}], {{{x},{y},{z},{w}}};",
        a = in(reg32) addr,
        x = in(reg32) v[0], y = in(reg32) v[1], z = in(reg32) v[2], w = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn ld_shared_v4(addr: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.shared.v4.b32 {{{r0},{r1},{r2},{r3}}}, [{a}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn ld_global_nc_v2(p: *const u8) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.b32 {{{r0},{r1}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [r0, r1]
}

#[inline(always)]
unsafe fn ld_global_nc_v4(p: *const u8) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.b32 {{{r0},{r1},{r2},{r3}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [r0, r1, r2, r3]
}

/// Pack two f32 into an f16x2 (`lo` in the low half), round-to-nearest-even.
#[inline(always)]
unsafe fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    let r: u32;
    core::arch::asm!(
        "{{ .reg .f32 a, b; mov.b32 a, {hi}; mov.b32 b, {lo}; cvt.rn.f16x2.f32 {r}, a, b; }}",
        r = out(reg32) r,
        hi = in(reg32) hi.to_bits(),
        lo = in(reg32) lo.to_bits(),
        options(pure, nomem, nostack),
    );
    r
}

/// Load one f16 from shared memory as f32.
#[inline(always)]
unsafe fn ld_shared_f16(addr: u32) -> f32 {
    let r: u32;
    core::arch::asm!(
        "{{ .reg .b16 t; .reg .f32 f; ld.shared.b16 t, [{a}]; cvt.f32.f16 f, t; mov.b32 {r}, f; }}",
        a = in(reg32) addr,
        r = out(reg32) r,
        options(readonly, nostack),
    );
    f32::from_bits(r)
}

#[inline(always)]
unsafe fn st_shared_b32(addr: u32, v: u32) {
    core::arch::asm!("st.shared.b32 [{a}], {v};", a = in(reg32) addr, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn warp_sync() {
    core::arch::asm!("bar.warp.sync 0xffffffff;", options(nostack));
}

#[inline(always)]
unsafe fn ex2(x: f32) -> f32 {
    let r: u32;
    core::arch::asm!(
        "{{ .reg .f32 t; mov.b32 t, {i}; ex2.approx.ftz.f32 t, t; mov.b32 {o}, t; }}",
        o = out(reg32) r,
        i = in(reg32) x.to_bits(),
        options(pure, nomem, nostack),
    );
    f32::from_bits(r)
}

#[inline(always)]
unsafe fn shfl_bfly(v: f32, off: u32) -> f32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) o,
        a = in(reg32) v.to_bits(),
        d = in(reg32) off,
        options(nostack),
    );
    f32::from_bits(o)
}

#[inline(always)]
unsafe fn quad_max(v: f32) -> f32 {
    let v = v.max(shfl_bfly(v, 1));
    v.max(shfl_bfly(v, 2))
}

#[inline(always)]
unsafe fn quad_sum(v: f32) -> f32 {
    let v = v + shfl_bfly(v, 1);
    v + shfl_bfly(v, 2)
}

/// 4 FP8 E4M3 bytes → 2× f16x2 holding `value / 256` (exact, subnormals included).
#[inline(always)]
fn e4m3x4_to_f16x2(w: u32) -> [u32; 2] {
    // Place byte0/byte1 in the high byte of each 16-bit half, then shift exp+mantissa right
    // by one (sign stays put): `s eeee mmm` → f16 `s 0eeee mmm0000000` = value·2^-8.
    let lo = ((w & 0xff) << 8) | ((w & 0xff00) << 16);
    let hi = ((w & 0x00ff_0000) >> 8) | (w & 0xff00_0000);
    let f = |t: u32| (t & 0x8000_8000) | ((t >> 1) & 0x3f80_3f80);
    [f(lo), f(hi)]
}

/// bf16x2 → f16x2 (round to nearest; out-of-range saturates to ±inf like a plain cast).
#[inline(always)]
unsafe fn bf16x2_to_f16x2(w: u32) -> u32 {
    let lo = f32::from_bits(w << 16);
    let hi = f32::from_bits(w & 0xffff_0000);
    pack_f16x2(lo, hi)
}

/// Fetch this thread's share (`N·HD/8/T` 8-element chunks) of the K/V tile starting at
/// absolute key `kt` into registers (raw pool bits: 8 B per chunk for FP8, 16 B otherwise).
/// Keys `>= kv_end` read as zero (so `P = 0` never multiplies uninitialised smem NaNs).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fetch_kv<const HD: usize, const N: usize, const T: usize, const FP8: bool>(
    kr: &mut [[u32; 4]; 8],
    vr: &mut [[u32; 4]; 8],
    k_pool: *const u8,
    v_pool: *const u8,
    block_table: *const u32,
    kt: u32,
    kv_end: u32,
    block_size: u32,
    kv_stride: usize,
    kv_base: usize,
    tid: usize,
) {
    let cpr = HD / 8; // 16-byte f16 chunks per row
    let cpt = N * cpr / T; // chunks per thread (≤ 8)
    let esz = if FP8 { 1 } else { 2 };
    fa_unroll!(i < cpt => {
        let id = tid + i * T;
        let row = id / cpr;
        let c = id % cpr;
        let j = kt + row as u32;
        if j < kv_end {
            let phys = *block_table.add((j / block_size) as usize) as usize;
            let off = ((phys * block_size as usize + (j % block_size) as usize) * kv_stride + kv_base + c * 8) * esz;
            if FP8 {
                let a = ld_global_nc_v2(k_pool.add(off));
                let b = ld_global_nc_v2(v_pool.add(off));
                kr[i] = [a[0], a[1], 0, 0];
                vr[i] = [b[0], b[1], 0, 0];
            } else {
                kr[i] = ld_global_nc_v4(k_pool.add(off));
                vr[i] = ld_global_nc_v4(v_pool.add(off));
            }
        } else {
            kr[i] = [0; 4];
            vr[i] = [0; 4];
        }
    });
}

/// Convert fetched chunks to f16 and store them into the XOR-swizzled `[N][HD]` smem tiles
/// (16-byte chunk `c` of row `r` lives at chunk slot `c ^ (r & 7)` → conflict-free ldmatrix).
#[inline(always)]
unsafe fn store_kv<const HD: usize, const N: usize, const T: usize, const FP8: bool>(
    sk: u32,
    sv: u32,
    kr: &[[u32; 4]; 8],
    vr: &[[u32; 4]; 8],
    bf: bool,
    tid: usize,
) {
    let cpr = HD / 8;
    let cpt = N * cpr / T;
    fa_unroll!(i < cpt => {
        let id = tid + i * T;
        let row = id / cpr;
        let c = id % cpr;
        let so = (row * HD * 2 + ((c ^ (row & 7)) * 16)) as u32;
        if FP8 {
            let k0 = e4m3x4_to_f16x2(kr[i][0]);
            let k1 = e4m3x4_to_f16x2(kr[i][1]);
            st_shared_v4(sk + so, [k0[0], k0[1], k1[0], k1[1]]);
            let v0 = e4m3x4_to_f16x2(vr[i][0]);
            let v1 = e4m3x4_to_f16x2(vr[i][1]);
            st_shared_v4(sv + so, [v0[0], v0[1], v1[0], v1[1]]);
        } else {
            let mut kk = kr[i];
            let mut vv = vr[i];
            if bf {
                fa_unroll!(e < 4 => {
                    kk[e] = bf16x2_to_f16x2(kk[e]);
                    vv[e] = bf16x2_to_f16x2(vv[e]);
                });
            }
            st_shared_v4(sk + so, kk);
            st_shared_v4(sv + so, vv);
        }
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn flash_prefill_mma_body<
    const HD: usize,
    const DW: usize,
    const RW: usize,
    const N: usize,
    const T: usize,
    const FP8: bool,
    const PF: bool,
    const INK: bool,
>(
    sm_gen: u64,
    sm_s: u32,
    out: *mut f32,
    q: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_table: *const u32,
    start_pos: u32,
    chunk_len: u32,
    block_size: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    scale: f32,
    window: u32,
    softcap: f32,
    kv_dtype: u32,
    ink_bias: *const f32,
    ink_r: *const f32,
    ink_sinks: *const f32,
    ink_extent: u32,
) {
    let sl: usize = HD / DW; // head-dim slice per warp (≤ 128)
    let m_rows = (16 * RW) as u32;
    let tile_bytes = N * HD * 2;
    let sk = sm_s;
    let sv = sm_s + tile_bytes as u32;
    let red = sm_s + 2 * tile_bytes as u32; // [DW][RW][N/8][32 lanes] × 16 B
    let _ = sm_gen;

    let kv_h = _block_idx_y() as u32;
    if kv_h >= n_kv_heads || chunk_len == 0 {
        return;
    }
    let gqa = n_q_heads / n_kv_heads;
    let total = chunk_len * gqa;
    // Heavy (late, longest-causal) tiles first for better tail balance.
    let tile = _grid_dim_x() as u32 - 1 - _block_idx_x() as u32;
    let row0 = tile * m_rows;
    if row0 >= total {
        return;
    }
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let rw = warp / DW;
    let dw = warp % DW;
    let g = lane >> 2;
    let tig = lane & 3;

    let win_start = |p: u32| -> u32 {
        if window > 0 && p + 1 > window {
            p + 1 - window
        } else {
            0
        }
    };
    let last_row = (if row0 + m_rows < total { row0 + m_rows } else { total }) - 1;
    let kv_start = win_start(start_pos + row0 / gqa);
    let kv_end = start_pos + last_row / gqa + 1;

    // This thread's two query rows (`g` and `g + 8` of the warp's 16-row tile).
    let ra = row0 + (rw as u32) * 16 + g as u32;
    let rb = ra + 8;
    let valid_a = ra < total;
    let valid_b = rb < total;
    let (pa, sta) = if valid_a {
        let p = start_pos + ra / gqa;
        (p, win_start(p))
    } else {
        (0, u32::MAX)
    };
    let (pb, stb) = if valid_b {
        let p = start_pos + rb / gqa;
        (p, win_start(p))
    } else {
        (0, u32::MAX)
    };
    let nqh = n_q_heads as usize;
    let row_off = |r: u32| -> usize { ((r / gqa) as usize * nqh + (kv_h * gqa + r % gqa) as usize) * HD + dw * sl };
    let qa = q.add(if valid_a { row_off(ra) } else { 0 });
    let qb = q.add(if valid_b { row_off(rb) } else { 0 });

    // Q fragments (f16) for this warp's 128-wide head-dim slice: 8 k-steps × 4 regs.
    let mut qf = [[0u32; 4]; 8];
    fa_unroll!(ks < sl / 16 => {
        let d0 = ks * 16 + tig * 2;
        if valid_a {
            let x = *(qa.add(d0) as *const [f32; 2]);
            let y = *(qa.add(d0 + 8) as *const [f32; 2]);
            qf[ks][0] = pack_f16x2(x[0], x[1]);
            qf[ks][2] = pack_f16x2(y[0], y[1]);
        }
        if valid_b {
            let x = *(qb.add(d0) as *const [f32; 2]);
            let y = *(qb.add(d0 + 8) as *const [f32; 2]);
            qf[ks][1] = pack_f16x2(x[0], x[1]);
            qf[ks][3] = pack_f16x2(y[0], y[1]);
        }
    });

    let kscale = if FP8 { 256.0f32 } else { 1.0 };
    let bf = kv_dtype == 1;
    let use_cap = softcap > 0.0;
    // Scores in log2 units: s2 = (q·k)·scale·log2e (softcap applied in natural units first).
    let sc = scale * kscale * if use_cap { 1.0 } else { LOG2E };
    let kv_stride = (n_kv_heads as usize) * HD;
    let kv_base = (kv_h as usize) * HD;

    let mut m_a = f32::NEG_INFINITY;
    let mut m_b = f32::NEG_INFINITY;
    let mut l_a = 0.0f32;
    let mut l_b = 0.0f32;
    let mut o = [[0.0f32; 4]; 16];

    // Inkling-2 extras: relative-position bias (d_rel = 16, via one mma per 8 distances of the
    // Toeplitz tile) and the per-(token, head) sink logit (an implicit key with score 0 after
    // subtracting the sink: running max 0, denominator 1).
    let mut rf = [0u32; 4];
    let mut sink_a = 0.0f32;
    let mut sink_b = 0.0f32;
    let wbase = red + if DW > 1 { (DW * RW * (N / 8) * 512) as u32 } else { 0 } + (warp as u32) * (16 * NWD * 2) as u32;
    if INK {
        m_a = 0.0;
        m_b = 0.0;
        if tig == 0 {
            l_a = 1.0;
            l_b = 1.0;
        }
        let idx = |r: u32| -> usize { (r / gqa) as usize * nqh + (kv_h * gqa + r % gqa) as usize };
        if valid_a {
            sink_a = *ink_sinks.add(idx(ra)) * LOG2E;
            let rp = ink_r.add(idx(ra) * 16);
            rf[0] = pack_f16x2(*rp.add(tig * 2), *rp.add(tig * 2 + 1));
            rf[2] = pack_f16x2(*rp.add(tig * 2 + 8), *rp.add(tig * 2 + 9));
        }
        if valid_b {
            sink_b = *ink_sinks.add(idx(rb)) * LOG2E;
            let rp = ink_r.add(idx(rb) * 16);
            rf[1] = pack_f16x2(*rp.add(tig * 2), *rp.add(tig * 2 + 1));
            rf[3] = pack_f16x2(*rp.add(tig * 2 + 8), *rp.add(tig * 2 + 9));
        }
    }
    // Warp's query-position span (rows are (token, head) pairs; positions are non-decreasing).
    let w_row0 = row0 + (rw as u32) * 16;
    let w_live = w_row0 < total;
    let p_lo = start_pos + w_row0 / gqa;
    let p_hi = start_pos + (if w_row0 + 15 < total { w_row0 + 15 } else { total - 1 }) / gqa;

    // K/V staging registers. With `PF` the next tile's global loads are issued right after
    // the current tile lands in smem, so their latency hides behind this tile's mma work.
    let mut kr = [[0u32; 4]; 8];
    let mut vr = [[0u32; 4]; 8];
    let mut kt = kv_start;
    if PF && kt < kv_end {
        fetch_kv::<HD, N, T, FP8>(
            &mut kr,
            &mut vr,
            k_pool,
            v_pool,
            block_table,
            kt,
            kv_end,
            block_size,
            kv_stride,
            kv_base,
            tid,
        );
    }
    while kt < kv_end {
        if !PF {
            fetch_kv::<HD, N, T, FP8>(
                &mut kr,
                &mut vr,
                k_pool,
                v_pool,
                block_table,
                kt,
                kv_end,
                block_size,
                kv_stride,
                kv_base,
                tid,
            );
        }
        store_kv::<HD, N, T, FP8>(sk, sv, &kr, &vr, bf, tid);
        _syncthreads();
        if PF && kt + (N as u32) < kv_end {
            fetch_kv::<HD, N, T, FP8>(
                &mut kr,
                &mut vr,
                k_pool,
                v_pool,
                block_table,
                kt + N as u32,
                kv_end,
                block_size,
                kv_stride,
                kv_base,
                tid,
            );
        }

        // ---- S = Q · Kᵀ over this warp's head-dim slice --------------------------------
        let mut s = [[0.0f32; 4]; 8];
        fa_unroll!(ks < sl / 16 => {
            fa_unroll!(np < N / 16 => {
                let key = np * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                let chunk = dw * (sl / 8) + ks * 2 + ((lane >> 3) & 1);
                let b = ldsm_x4(sk + (key * HD * 2 + ((chunk ^ (key & 7)) * 16)) as u32);
                mma_f16(&mut s[2 * np], &qf[ks], b[0], b[1]);
                mma_f16(&mut s[2 * np + 1], &qf[ks], b[2], b[3]);
            });
        });

        if DW > 1 {
            // Split-K reduction across the DW warps of this row group (fixed summation order).
            let slot = |d: usize, j: usize| -> u32 { red + ((((d * RW + rw) * (N / 8) + j) * 32 + lane) * 16) as u32 };
            fa_unroll!(j < N / 8 => {
                st_shared_v4(slot(dw, j), [s[j][0].to_bits(), s[j][1].to_bits(), s[j][2].to_bits(), s[j][3].to_bits()]);
            });
            _syncthreads();
            let mut tot = [[0.0f32; 4]; 8];
            fa_unroll!(d < DW => {
                fa_unroll!(j < N / 8 => {
                    let v = if d == dw {
                        s[j]
                    } else {
                        let r = ld_shared_v4(slot(d, j));
                        [f32::from_bits(r[0]), f32::from_bits(r[1]), f32::from_bits(r[2]), f32::from_bits(r[3])]
                    };
                    tot[j][0] += v[0];
                    tot[j][1] += v[1];
                    tot[j][2] += v[2];
                    tot[j][3] += v[3];
                });
            });
            s = tot;
        }

        // ---- Inkling relative-position bias tile (distances dmin .. dmin + nbn * 8) --------
        let dmin = p_lo as i32 - (kt as i32 + N as i32 - 1);
        let mut have_bias = false;
        if INK && w_live && dmin < ink_extent as i32 && p_hi + 1 > kt {
            have_bias = true;
            let nbn = (p_hi - p_lo + N as u32 + 7) / 8;
            fa_unroll!(nb < NWD / 8 => {
                if (nb as u32) < nbn {
                    let dist = dmin + (nb * 8) as i32 + g as i32;
                    let mut b0 = 0u32;
                    let mut b1 = 0u32;
                    if dist >= 0 && (dist as u32) < ink_extent {
                        let bp = ink_bias.add(dist as usize * 16);
                        b0 = pack_f16x2(*bp.add(tig * 2), *bp.add(tig * 2 + 1));
                        b1 = pack_f16x2(*bp.add(tig * 2 + 8), *bp.add(tig * 2 + 9));
                    }
                    let mut w = [0.0f32; 4];
                    mma_f16(&mut w, &rf, b0, b1);
                    st_shared_b32(wbase + ((g * NWD + nb * 8 + tig * 2) * 2) as u32, pack_f16x2(w[0], w[1]));
                    st_shared_b32(wbase + (((g + 8) * NWD + nb * 8 + tig * 2) * 2) as u32, pack_f16x2(w[2], w[3]));
                }
            });
            warp_sync();
        }

        // ---- scale / softcap / causal+window mask, online softmax ---------------------
        let mut mx_a = f32::NEG_INFINITY;
        let mut mx_b = f32::NEG_INFINITY;
        fa_unroll!(j < N / 8 => {
            let key0 = kt + (j * 8 + tig * 2) as u32;
            fa_unroll!(e < 4 => {
                let key = key0 + (e & 1) as u32;
                let mut x = s[j][e] * sc;
                if use_cap {
                    x = math::softcap_one(x, softcap) * LOG2E;
                }
                if INK {
                    let (p, sk) = if e < 2 { (pa, sink_a) } else { (pb, sink_b) };
                    let dist = p as i32 - key as i32;
                    let mut bias = 0.0f32;
                    if have_bias && dist >= 0 && (dist as u32) < ink_extent {
                        let row = if e < 2 { g } else { g + 8 };
                        let di = (dist - dmin) as usize;
                        bias = ld_shared_f16(wbase + ((row * NWD + di) * 2) as u32) * LOG2E;
                    }
                    x += bias - sk;
                }
                let (st, p) = if e < 2 { (sta, pa) } else { (stb, pb) };
                let ok = key >= st && key <= p;
                let x = if ok { x } else { f32::NEG_INFINITY };
                s[j][e] = x;
                if e < 2 {
                    mx_a = mx_a.max(x);
                } else {
                    mx_b = mx_b.max(x);
                }
            });
        });
        mx_a = quad_max(mx_a);
        mx_b = quad_max(mx_b);
        let mn_a = m_a.max(mx_a);
        let mn_b = m_b.max(mx_b);
        let mu_a = if mn_a == f32::NEG_INFINITY { 0.0 } else { mn_a };
        let mu_b = if mn_b == f32::NEG_INFINITY { 0.0 } else { mn_b };
        let al_a = ex2(m_a - mu_a);
        let al_b = ex2(m_b - mu_b);
        m_a = mn_a;
        m_b = mn_b;
        let mut sum_a = 0.0f32;
        let mut sum_b = 0.0f32;
        fa_unroll!(j < N / 8 => {
            s[j][0] = ex2(s[j][0] - mu_a);
            s[j][1] = ex2(s[j][1] - mu_a);
            s[j][2] = ex2(s[j][2] - mu_b);
            s[j][3] = ex2(s[j][3] - mu_b);
            sum_a += s[j][0] + s[j][1];
            sum_b += s[j][2] + s[j][3];
        });
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;
        fa_unroll!(n < sl / 8 => {
            o[n][0] *= al_a;
            o[n][1] *= al_a;
            o[n][2] *= al_b;
            o[n][3] *= al_b;
        });

        // ---- O += P · V over this warp's head-dim slice --------------------------------
        fa_unroll!(t < N / 16 => {
            let pf = [
                pack_f16x2(s[2 * t][0], s[2 * t][1]),
                pack_f16x2(s[2 * t][2], s[2 * t][3]),
                pack_f16x2(s[2 * t + 1][0], s[2 * t + 1][1]),
                pack_f16x2(s[2 * t + 1][2], s[2 * t + 1][3]),
            ];
            fa_unroll!(dp < sl / 16 => {
                let key = t * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                let chunk = dw * (sl / 8) + dp * 2 + (lane >> 4);
                let b = ldsm_x4_trans(sv + (key * HD * 2 + ((chunk ^ (key & 7)) * 16)) as u32);
                mma_f16(&mut o[2 * dp], &pf, b[0], b[1]);
                mma_f16(&mut o[2 * dp + 1], &pf, b[2], b[3]);
            });
        });
        _syncthreads();
        kt += N as u32;
    }

    // ---- normalise + store ------------------------------------------------------------
    let l_a = quad_sum(l_a);
    let l_b = quad_sum(l_b);
    let inv_a = if l_a > 0.0 { kscale / l_a } else { 0.0 };
    let inv_b = if l_b > 0.0 { kscale / l_b } else { 0.0 };
    if valid_a {
        let oa = out.add(row_off(ra));
        fa_unroll!(n < sl / 8 => {
            *(oa.add(n * 8 + tig * 2) as *mut [f32; 2]) = [o[n][0] * inv_a, o[n][1] * inv_a];
        });
    }
    if valid_b {
        let ob = out.add(row_off(rb));
        fa_unroll!(n < sl / 8 => {
            *(ob.add(n * 8 + tig * 2) as *mut [f32; 2]) = [o[n][2] * inv_b, o[n][3] * inv_b];
        });
    }
}

macro_rules! fa_entry {
    ($name:ident, $smem:ident, $bytes:literal, $hd:literal, $dw:literal, $rw:literal, $n:literal, $pf:literal) => {
        /// Tensor-core FA2 paged prefill (see module docs). Launch:
        #[doc = concat!("`block = (", stringify!($dw), " * ", stringify!($rw), " * 32, 1, 1)`, `grid = (ceil(chunk_len * gqa / (16 * ", stringify!($rw), ")), n_kv_heads, 1)`.")]
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            out: *mut f32,
            q: *const f32,
            k_pool: *const u8,
            v_pool: *const u8,
            block_table: *const u32,
            start_pos: u32,
            chunk_len: u32,
            block_size: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            scale: f32,
            window: u32,
            softcap: f32,
            kv_dtype: u32,
        ) {
            let g: u64;
            let s: u32;
            core::arch::asm!(
                concat!(".shared .align 128 .b8 ", stringify!($smem), "[", stringify!($bytes), "];"),
                concat!("cvta.shared.u64 {0}, ", stringify!($smem), ";"),
                concat!("mov.u32 {1}, ", stringify!($smem), ";"),
                out(reg64) g,
                out(reg32) s,
            );
            if kv_dtype >= 2 {
                flash_prefill_mma_body::<$hd, $dw, $rw, $n, { $dw * $rw * 32 }, true, $pf, false>(
                    g, s, out, q, k_pool, v_pool, block_table, start_pos, chunk_len, block_size, n_q_heads,
                    n_kv_heads, scale, window, softcap, kv_dtype, core::ptr::null(), core::ptr::null(),
                    core::ptr::null(), 0,
                );
            } else {
                flash_prefill_mma_body::<$hd, $dw, $rw, $n, { $dw * $rw * 32 }, false, $pf, false>(
                    g, s, out, q, k_pool, v_pool, block_table, start_pos, chunk_len, block_size, n_q_heads,
                    n_kv_heads, scale, window, softcap, kv_dtype, core::ptr::null(), core::ptr::null(),
                    core::ptr::null(), 0,
                );
            }
        }
    };
}

// smem = 2·N·HD·2 (K + V f16) + DW·RW·N·64 (split-K partials when DW > 1).
fa_entry!(flash_prefill_mma_hd64_f32, tllm_fa64_smem, 16384, 64, 1, 8, 32, true);
fa_entry!(flash_prefill_mma_hd128_f32, tllm_fa128_smem, 32768, 128, 1, 8, 32, true);
fa_entry!(flash_prefill_mma_hd256_f32, tllm_fa256_smem, 49152, 256, 2, 4, 32, true);
fa_entry!(flash_prefill_mma_hd512_f32, tllm_fa512_smem, 40960, 512, 4, 2, 16, true);

/// Inkling-2 tensor-core FA2 prefill (head_dim 128, d_rel 16): causal/windowed attention with the
/// relative-position bias `sum_r rel_bias[dist, r] * r_cur[tok, head, r]` (dist < `n_extent`) and the
/// per-(token, head) sink logit. `q`/`out`/`r_cur`/`sinks` are chunk-local (`[tok, head, ..]`).
/// Launch: `block = (256, 1, 1)`, `grid = (ceil(chunk_len * gqa / 128), n_kv_heads, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn ink_flash_prefill_hd128_f32(
    out: *mut f32,
    q: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_table: *const u32,
    start_pos: u32,
    chunk_len: u32,
    block_size: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    scale: f32,
    window: u32,
    kv_dtype: u32,
    rel_bias: *const f32,
    r_cur: *const f32,
    sinks: *const f32,
    n_extent: u32,
) {
    let g: u64;
    let s: u32;
    core::arch::asm!(
        ".shared .align 128 .b8 tllm_inkfa_smem[45056];",
        "cvta.shared.u64 {0}, tllm_inkfa_smem;",
        "mov.u32 {1}, tllm_inkfa_smem;",
        out(reg64) g,
        out(reg32) s,
    );
    if kv_dtype >= 2 {
        flash_prefill_mma_body::<128, 1, 8, 32, 256, true, true, true>(
            g,
            s,
            out,
            q,
            k_pool,
            v_pool,
            block_table,
            start_pos,
            chunk_len,
            block_size,
            n_q_heads,
            n_kv_heads,
            scale,
            window,
            0.0,
            kv_dtype,
            rel_bias,
            r_cur,
            sinks,
            n_extent,
        );
    } else {
        flash_prefill_mma_body::<128, 1, 8, 32, 256, false, true, true>(
            g,
            s,
            out,
            q,
            k_pool,
            v_pool,
            block_table,
            start_pos,
            chunk_len,
            block_size,
            n_q_heads,
            n_kv_heads,
            scale,
            window,
            0.0,
            kv_dtype,
            rel_bias,
            r_cur,
            sinks,
            n_extent,
        );
    }
}

// ---------------------------------------------------------------------------------------
// DSA sparse (per-row selected keys) tensor-core attention.
// ---------------------------------------------------------------------------------------

/// [`fetch_kv`] over a per-row selection list: tile key `row` is position `sel_row[kt + row]`
/// (entries `>= n_sel` read as zero).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fetch_kv_sel<const HD: usize, const N: usize, const T: usize, const FP8: bool>(
    kr: &mut [[u32; 4]; 8],
    vr: &mut [[u32; 4]; 8],
    k_pool: *const u8,
    v_pool: *const u8,
    block_table: *const u32,
    sel_row: *const u32,
    kt: u32,
    n_sel: u32,
    block_size: u32,
    kv_stride: usize,
    kv_base: usize,
    tid: usize,
) {
    let cpr = HD / 8;
    let cpt = N * cpr / T;
    let esz = if FP8 { 1 } else { 2 };
    fa_unroll!(i < cpt => {
        let id = tid + i * T;
        let row = id / cpr;
        let c = id % cpr;
        let si = kt + row as u32;
        if si < n_sel {
            let j = *sel_row.add(si as usize);
            let phys = *block_table.add((j / block_size) as usize) as usize;
            let off = ((phys * block_size as usize + (j % block_size) as usize) * kv_stride + kv_base + c * 8) * esz;
            if FP8 {
                let a = ld_global_nc_v2(k_pool.add(off));
                let b = ld_global_nc_v2(v_pool.add(off));
                kr[i] = [a[0], a[1], 0, 0];
                vr[i] = [b[0], b[1], 0, 0];
            } else {
                kr[i] = ld_global_nc_v4(k_pool.add(off));
                vr[i] = ld_global_nc_v4(v_pool.add(off));
            }
        } else {
            kr[i] = [0; 4];
            vr[i] = [0; 4];
        }
    });
}

/// One CTA = one query token x 16 query heads of one KV head (`M = 16` mma rows, MQA/GQA
/// packing) attending over that token's `n_sel` selected positions in tiles of `N`; `DW` warps
/// split the head dim (`sl = HD / DW`), with the `S` split-K partials summed through shared
/// memory in a fixed order. Otherwise identical math to [`flash_prefill_mma_body`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn flash_sparse_mma_body<const HD: usize, const DW: usize, const N: usize, const T: usize, const FP8: bool>(
    sm_s: u32,
    out: *mut f32,
    q: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_table: *const u32,
    sel: *const u32,
    sel_stride: u32,
    n_sel: u32,
    row_off: u32,
    block_size: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    scale: f32,
    softcap: f32,
    kv_dtype: u32,
) {
    let sl: usize = HD / DW;
    let tile_bytes = N * HD * 2;
    let sk = sm_s;
    let sv = sm_s + tile_bytes as u32;
    let red = sm_s + 2 * tile_bytes as u32; // [DW][N/8][32 lanes] x 16 B

    let kv_h = _block_idx_y() as u32;
    if kv_h >= n_kv_heads {
        return;
    }
    let gqa = n_q_heads / n_kv_heads;
    let tpt = gqa.div_ceil(16);
    let bx = _block_idx_x() as u32;
    let tok = row_off + bx / tpt;
    let ht = bx % tpt;
    let tid = _thread_idx_x() as usize;
    let dw = tid >> 5;
    let lane = tid & 31;
    let g = lane >> 2;
    let tig = lane & 3;

    let ha = ht * 16 + g as u32;
    let hb = ha + 8;
    let valid_a = ha < gqa;
    let valid_b = hb < gqa;
    let nqh = n_q_heads as usize;
    let q_off = |h: u32| -> usize { ((tok as usize) * nqh + (kv_h * gqa + h) as usize) * HD + dw * sl };
    let qa = q.add(if valid_a { q_off(ha) } else { 0 });
    let qb = q.add(if valid_b { q_off(hb) } else { 0 });

    let mut qf = [[0u32; 4]; 8];
    fa_unroll!(ks < sl / 16 => {
        let d0 = ks * 16 + tig * 2;
        if valid_a {
            let x = *(qa.add(d0) as *const [f32; 2]);
            let y = *(qa.add(d0 + 8) as *const [f32; 2]);
            qf[ks][0] = pack_f16x2(x[0], x[1]);
            qf[ks][2] = pack_f16x2(y[0], y[1]);
        }
        if valid_b {
            let x = *(qb.add(d0) as *const [f32; 2]);
            let y = *(qb.add(d0 + 8) as *const [f32; 2]);
            qf[ks][1] = pack_f16x2(x[0], x[1]);
            qf[ks][3] = pack_f16x2(y[0], y[1]);
        }
    });

    let kscale = if FP8 { 256.0f32 } else { 1.0 };
    let bf = kv_dtype == 1;
    let use_cap = softcap > 0.0;
    let sc = scale * kscale * if use_cap { 1.0 } else { LOG2E };
    let kv_stride = (n_kv_heads as usize) * HD;
    let kv_base = (kv_h as usize) * HD;
    let sel_row = sel.add((tok as usize) * sel_stride as usize);

    let mut m_a = f32::NEG_INFINITY;
    let mut m_b = f32::NEG_INFINITY;
    let mut l_a = 0.0f32;
    let mut l_b = 0.0f32;
    let mut o = [[0.0f32; 4]; 16];

    let mut kr = [[0u32; 4]; 8];
    let mut vr = [[0u32; 4]; 8];
    let mut kt = 0u32;
    if kt < n_sel {
        fetch_kv_sel::<HD, N, T, FP8>(
            &mut kr,
            &mut vr,
            k_pool,
            v_pool,
            block_table,
            sel_row,
            kt,
            n_sel,
            block_size,
            kv_stride,
            kv_base,
            tid,
        );
    }
    while kt < n_sel {
        store_kv::<HD, N, T, FP8>(sk, sv, &kr, &vr, bf, tid);
        _syncthreads();
        if kt + (N as u32) < n_sel {
            fetch_kv_sel::<HD, N, T, FP8>(
                &mut kr,
                &mut vr,
                k_pool,
                v_pool,
                block_table,
                sel_row,
                kt + N as u32,
                n_sel,
                block_size,
                kv_stride,
                kv_base,
                tid,
            );
        }

        let mut s = [[0.0f32; 4]; 8];
        fa_unroll!(ks < sl / 16 => {
            fa_unroll!(np < N / 16 => {
                let key = np * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                let chunk = dw * (sl / 8) + ks * 2 + ((lane >> 3) & 1);
                let b = ldsm_x4(sk + (key * HD * 2 + ((chunk ^ (key & 7)) * 16)) as u32);
                mma_f16(&mut s[2 * np], &qf[ks], b[0], b[1]);
                mma_f16(&mut s[2 * np + 1], &qf[ks], b[2], b[3]);
            });
        });

        if DW > 1 {
            let slot = |d: usize, j: usize| -> u32 { red + (((d * (N / 8) + j) * 32 + lane) * 16) as u32 };
            fa_unroll!(j < N / 8 => {
                st_shared_v4(slot(dw, j), [s[j][0].to_bits(), s[j][1].to_bits(), s[j][2].to_bits(), s[j][3].to_bits()]);
            });
            _syncthreads();
            let mut tot = [[0.0f32; 4]; 8];
            fa_unroll!(d < DW => {
                fa_unroll!(j < N / 8 => {
                    let v = if d == dw {
                        s[j]
                    } else {
                        let r = ld_shared_v4(slot(d, j));
                        [f32::from_bits(r[0]), f32::from_bits(r[1]), f32::from_bits(r[2]), f32::from_bits(r[3])]
                    };
                    tot[j][0] += v[0];
                    tot[j][1] += v[1];
                    tot[j][2] += v[2];
                    tot[j][3] += v[3];
                });
            });
            s = tot;
        }

        let mut mx_a = f32::NEG_INFINITY;
        let mut mx_b = f32::NEG_INFINITY;
        fa_unroll!(j < N / 8 => {
            let si0 = kt + (j * 8 + tig * 2) as u32;
            fa_unroll!(e < 4 => {
                let si = si0 + (e & 1) as u32;
                let mut x = s[j][e] * sc;
                if use_cap {
                    x = math::softcap_one(x, softcap) * LOG2E;
                }
                let x = if si < n_sel { x } else { f32::NEG_INFINITY };
                s[j][e] = x;
                if e < 2 {
                    mx_a = mx_a.max(x);
                } else {
                    mx_b = mx_b.max(x);
                }
            });
        });
        mx_a = quad_max(mx_a);
        mx_b = quad_max(mx_b);
        let mn_a = m_a.max(mx_a);
        let mn_b = m_b.max(mx_b);
        let mu_a = if mn_a == f32::NEG_INFINITY { 0.0 } else { mn_a };
        let mu_b = if mn_b == f32::NEG_INFINITY { 0.0 } else { mn_b };
        let al_a = ex2(m_a - mu_a);
        let al_b = ex2(m_b - mu_b);
        m_a = mn_a;
        m_b = mn_b;
        let mut sum_a = 0.0f32;
        let mut sum_b = 0.0f32;
        fa_unroll!(j < N / 8 => {
            s[j][0] = ex2(s[j][0] - mu_a);
            s[j][1] = ex2(s[j][1] - mu_a);
            s[j][2] = ex2(s[j][2] - mu_b);
            s[j][3] = ex2(s[j][3] - mu_b);
            sum_a += s[j][0] + s[j][1];
            sum_b += s[j][2] + s[j][3];
        });
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;
        fa_unroll!(n < sl / 8 => {
            o[n][0] *= al_a;
            o[n][1] *= al_a;
            o[n][2] *= al_b;
            o[n][3] *= al_b;
        });

        fa_unroll!(t < N / 16 => {
            let pf = [
                pack_f16x2(s[2 * t][0], s[2 * t][1]),
                pack_f16x2(s[2 * t][2], s[2 * t][3]),
                pack_f16x2(s[2 * t + 1][0], s[2 * t + 1][1]),
                pack_f16x2(s[2 * t + 1][2], s[2 * t + 1][3]),
            ];
            fa_unroll!(dp < sl / 16 => {
                let key = t * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                let chunk = dw * (sl / 8) + dp * 2 + (lane >> 4);
                let b = ldsm_x4_trans(sv + (key * HD * 2 + ((chunk ^ (key & 7)) * 16)) as u32);
                mma_f16(&mut o[2 * dp], &pf, b[0], b[1]);
                mma_f16(&mut o[2 * dp + 1], &pf, b[2], b[3]);
            });
        });
        _syncthreads();
        kt += N as u32;
    }

    let l_a = quad_sum(l_a);
    let l_b = quad_sum(l_b);
    let inv_a = if l_a > 0.0 { kscale / l_a } else { 0.0 };
    let inv_b = if l_b > 0.0 { kscale / l_b } else { 0.0 };
    if valid_a {
        let oa = out.add(q_off(ha));
        fa_unroll!(n < sl / 8 => {
            *(oa.add(n * 8 + tig * 2) as *mut [f32; 2]) = [o[n][0] * inv_a, o[n][1] * inv_a];
        });
    }
    if valid_b {
        let ob = out.add(q_off(hb));
        fa_unroll!(n < sl / 8 => {
            *(ob.add(n * 8 + tig * 2) as *mut [f32; 2]) = [o[n][2] * inv_b, o[n][3] * inv_b];
        });
    }
}

macro_rules! fa_sparse_entry {
    ($name:ident, $smem:ident, $bytes:literal, $hd:literal, $dw:literal, $n:literal) => {
        /// Tensor-core DSA sparse attention over per-row selections (see
        /// `flash_sparse_mma_body`). Query token `row_off + r` attends `sel[(row_off + r) *
        /// sel_stride ..][..n_sel]`. Launch:
        #[doc = concat!("`block = (", stringify!($dw), " * 32, 1, 1)`, `grid = (n_rows * ceil(gqa / 16), n_kv_heads, 1)`.")]
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            out: *mut f32,
            q: *const f32,
            k_pool: *const u8,
            v_pool: *const u8,
            block_table: *const u32,
            sel: *const u32,
            sel_stride: u32,
            n_sel: u32,
            row_off: u32,
            block_size: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            scale: f32,
            softcap: f32,
            kv_dtype: u32,
        ) {
            let s: u32;
            core::arch::asm!(
                concat!(".shared .align 128 .b8 ", stringify!($smem), "[", stringify!($bytes), "];"),
                concat!("mov.u32 {0}, ", stringify!($smem), ";"),
                out(reg32) s,
            );
            if kv_dtype >= 2 {
                flash_sparse_mma_body::<$hd, $dw, $n, { $dw * 32 }, true>(
                    s, out, q, k_pool, v_pool, block_table, sel, sel_stride, n_sel, row_off, block_size, n_q_heads,
                    n_kv_heads, scale, softcap, kv_dtype,
                );
            } else {
                flash_sparse_mma_body::<$hd, $dw, $n, { $dw * 32 }, false>(
                    s, out, q, k_pool, v_pool, block_table, sel, sel_stride, n_sel, row_off, block_size, n_q_heads,
                    n_kv_heads, scale, softcap, kv_dtype,
                );
            }
        }
    };
}

// smem = 2·N·HD·2 (K + V f16) + DW·N·64 (split-K partials).
fa_sparse_entry!(flash_sparse_mma_hd128_f32, tllm_fs128_smem, 20480, 128, 2, 32);
fa_sparse_entry!(flash_sparse_mma_hd256_f32, tllm_fs256_smem, 40960, 256, 4, 32);

// ---------------------------------------------------------------------------------------
// Inkling-2 grouped MoE prefill GEMM (NVFP4 experts, f16 tensor cores).
// ---------------------------------------------------------------------------------------
//
// vLLM `fused_moe` shape: pairs `(token, expert)` are sorted by expert (`moe_mmvq_align`), cut into
// tiles of at most `MPF_M` pairs of one expert (`ink_moe_tiles`), and one CTA computes a
// `MPF_M x 64` tile of `A * W^T` with the NVFP4 weights dequantized to f16 straight into
// XOR-swizzled shared memory (`mma.sync.m16n8k16`, f32 accumulate). The up kernel owns 32 `n_ff`
// outputs per CTA (16 gate rows + the matching 16 up rows per warp) so SiTU-GLU fuses into the
// epilogue; the down kernel scales by `expert_scale * routed_weight` and `red.add`s into the token row.
// Static shared memory: two stages of A (f16 `[64][64]`) and W (f16 `[64][64]`) = 32 KB.

const MPF_M: usize = 64;
const MPF_KB: usize = 64;

/// Doubled E2M1 magnitude of a 4-bit code, signed.
#[inline(always)]
fn fp4_doubled(n: u32) -> f32 {
    let mag = (0xC864_3210u32 >> ((n & 7) * 4)) & 0xF;
    let v = mag as f32;
    if n & 8 != 0 {
        -v
    } else {
        v
    }
}

#[inline(always)]
unsafe fn ldg_u32_mm(p: *const u8) -> u32 {
    let r: u32;
    core::arch::asm!("ld.global.nc.u32 {r}, [{p}];", r = out(reg32) r, p = in(reg64) p, options(readonly, nostack));
    r
}

#[inline(always)]
unsafe fn red_add_f32(p: *mut f32, v: f32) {
    core::arch::asm!("red.global.add.f32 [{p}], {v};", p = in(reg64) p, v = in(reg32) v.to_bits(), options(nostack));
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn ink_moe_pf_body<const GATED: bool>(
    sm_s: u32,
    dst: *mut f32,
    a: *const f32,
    sorted: *const u32,
    tile_exp: *const u32,
    tile_off: *const u32,
    tile_cnt: *const u32,
    n_tiles: *const u32,
    eptrs: *const u64,
    escale: *const f32,
    top_w: *const f32,
    n_in: u32,
    n_out: u32,
    top_k: u32,
    beta: f32,
    lin_beta: f32,
) {
    let by = _block_idx_y() as u32;
    if by >= *n_tiles {
        return;
    }
    let bx = _block_idx_x() as usize;
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let (wm, wn) = (warp & 3, warp >> 2);
    let (g, tig) = (lane >> 2, lane & 3);
    let e = *tile_exp.add(by as usize) as usize;
    let off = *tile_off.add(by as usize) as usize;
    let cnt = *tile_cnt.add(by as usize) as usize;
    let base = *eptrs.add(e) as *const u8;
    let s_exp = if escale.is_null() { 1.0 } else { *escale.add(e) };
    let nk = (n_in as usize) / MPF_KB;
    let rb = nk * 36;

    // This thread's loader row / quarter.
    let r = tid >> 2;
    let part = tid & 3;
    let a_valid = r < cnt;
    let pair = if a_valid { *sorted.add(off + r) as usize } else { 0 };
    let a_row = if GATED { pair / top_k as usize } else { pair };
    let a_ptr = a.add(a_row * n_in as usize + part * 16);
    let w_row = if GATED {
        let (wg, i) = (r >> 5, r & 31);
        let n0 = bx * 32 + wg * 16;
        if i < 16 {
            n0 + i
        } else {
            n_out as usize + n0 + (i - 16)
        }
    } else {
        bx * 64 + r
    };
    let w_ptr = base.add(w_row * rb);

    let stage_bytes = 2 * 64 * 128; // A + W
    let swz = |row: usize, chunk: usize| -> u32 { (row * 128 + ((chunk ^ (row & 7)) * 16)) as u32 };

    let mut ar = [[0.0f32; 4]; 4];
    let mut w0 = 0u32;
    let mut w1 = 0u32;
    let mut sc = 0u32;
    let load = |kc: usize, ar: &mut [[f32; 4]; 4], w0: &mut u32, w1: &mut u32, sc: &mut u32| {
        if a_valid {
            let p = a_ptr.add(kc * MPF_KB);
            fa_unroll!(i < 4 => {
                ar[i] = *(p.add(i * 4) as *const [f32; 4]);
            });
        }
        let blk = w_ptr.add(kc * 36);
        *sc = *blk.add(part) as u32;
        let q = blk.add(4 + part * 8);
        *w0 = ldg_u32_mm(q);
        *w1 = ldg_u32_mm(q.add(4));
    };
    let store = |stage: usize, ar: &[[f32; 4]; 4], w0: u32, w1: u32, sc: u32| {
        let sa = sm_s + (stage * stage_bytes) as u32;
        let sw = sa + (64 * 128) as u32;
        st_shared_v4(
            sa + swz(r, part * 2),
            [
                pack_f16x2(ar[0][0], ar[0][1]),
                pack_f16x2(ar[0][2], ar[0][3]),
                pack_f16x2(ar[1][0], ar[1][1]),
                pack_f16x2(ar[1][2], ar[1][3]),
            ],
        );
        st_shared_v4(
            sa + swz(r, part * 2 + 1),
            [
                pack_f16x2(ar[2][0], ar[2][1]),
                pack_f16x2(ar[2][2], ar[2][3]),
                pack_f16x2(ar[3][0], ar[3][1]),
                pack_f16x2(ar[3][2], ar[3][3]),
            ],
        );
        let d = math::ue4m3_half(sc as u8);
        let byte = |j: usize| -> u32 { (if j < 4 { w0 >> (8 * j) } else { w1 >> (8 * (j - 4)) }) & 0xff };
        let mut lo = [0u32; 4];
        let mut hi = [0u32; 4];
        fa_unroll!(p < 4 => {
            let (b0, b1) = (byte(2 * p), byte(2 * p + 1));
            lo[p] = pack_f16x2(fp4_doubled(b0 & 0xf) * d, fp4_doubled(b1 & 0xf) * d);
            hi[p] = pack_f16x2(fp4_doubled(b0 >> 4) * d, fp4_doubled(b1 >> 4) * d);
        });
        st_shared_v4(sw + swz(r, part * 2), lo);
        st_shared_v4(sw + swz(r, part * 2 + 1), hi);
    };

    let mut acc = [[0.0f32; 4]; 4];
    load(0, &mut ar, &mut w0, &mut w1, &mut sc);
    store(0, &ar, w0, w1, sc);
    _syncthreads();
    let mut kc = 0usize;
    while kc < nk {
        let cur = kc & 1;
        if kc + 1 < nk {
            load(kc + 1, &mut ar, &mut w0, &mut w1, &mut sc);
        }
        let sa = sm_s + (cur * stage_bytes) as u32;
        let sw = sa + (64 * 128) as u32;
        fa_unroll!(ks < 4 => {
            let arow = wm * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            let af = ldsm_x4(sa + swz(arow, ks * 2 + (lane >> 4)));
            fa_unroll!(np < 2 => {
                let brow = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                let bf = ldsm_x4(sw + swz(brow, ks * 2 + ((lane >> 3) & 1)));
                mma_f16(&mut acc[2 * np], &af, bf[0], bf[1]);
                mma_f16(&mut acc[2 * np + 1], &af, bf[2], bf[3]);
            });
        });
        if kc + 1 < nk {
            store(cur ^ 1, &ar, w0, w1, sc);
        }
        _syncthreads();
        kc += 1;
    }

    // Epilogue.
    fa_unroll!(rr < 2 => {
        let row = wm * 16 + g + rr * 8;
        if row < cnt {
            let pr = *sorted.add(off + row) as usize;
            if GATED {
                fa_unroll!(nb < 2 => {
                    fa_unroll!(ee < 2 => {
                        let col = bx * 32 + wn * 16 + nb * 8 + tig * 2 + ee;
                        let gate = acc[nb][rr * 2 + ee] * s_exp;
                        let up = acc[2 + nb][rr * 2 + ee] * s_exp;
                        let act = beta * math::libm_tanhf(gate / beta) * math::sigmoid_one(gate);
                        let uv = if lin_beta > 0.0 { lin_beta * math::libm_tanhf(up / lin_beta) } else { up };
                        *dst.add(pr * n_out as usize + col) = act * uv;
                    });
                });
            } else {
                let coef = s_exp * *top_w.add(pr);
                let tok = pr / top_k as usize;
                fa_unroll!(nb < 4 => {
                    fa_unroll!(ee < 2 => {
                        let col = bx * 64 + wn * 32 + nb * 8 + tig * 2 + ee;
                        red_add_f32(dst.add(tok * n_out as usize + col), acc[nb][rr * 2 + ee] * coef);
                    });
                });
            }
        }
    });
}

/// Up GEMM + SiTU-GLU: grid `(n_ff / 32, max_tiles)`, block 256. `mid[pair, n_ff]`; `n_in % 64 == 0`, `n_ff % 32 == 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn ink_moe_pf_up_f32(
    mid: *mut f32,
    x: *const f32,
    sorted: *const u32,
    tile_exp: *const u32,
    tile_off: *const u32,
    tile_cnt: *const u32,
    n_tiles: *const u32,
    eptrs: *const u64,
    escale: *const f32,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    beta: f32,
    lin_beta: f32,
) {
    let s: u32;
    core::arch::asm!(".shared .align 128 .b8 tllm_inkmoe_up_smem[32768];", "mov.u32 {0}, tllm_inkmoe_up_smem;", out(reg32) s);
    ink_moe_pf_body::<true>(
        s,
        mid,
        x,
        sorted,
        tile_exp,
        tile_off,
        tile_cnt,
        n_tiles,
        eptrs,
        escale,
        core::ptr::null(),
        n_in,
        n_ff,
        top_k,
        beta,
        lin_beta,
    );
}

/// Down GEMM with fused routed-weight multiply and expert sum (`red.add` into the zeroed `out[tok, h]`):
/// grid `(h / 64, max_tiles)`, block 256. `n_in % 64 == 0`, `h % 64 == 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn ink_moe_pf_down_f32(
    out: *mut f32,
    mid: *const f32,
    sorted: *const u32,
    tile_exp: *const u32,
    tile_off: *const u32,
    tile_cnt: *const u32,
    n_tiles: *const u32,
    eptrs: *const u64,
    escale: *const f32,
    wts: *const f32,
    n_in: u32,
    h: u32,
    top_k: u32,
) {
    let s: u32;
    core::arch::asm!(".shared .align 128 .b8 tllm_inkmoe_dn_smem[32768];", "mov.u32 {0}, tllm_inkmoe_dn_smem;", out(reg32) s);
    ink_moe_pf_body::<false>(
        s, out, mid, sorted, tile_exp, tile_off, tile_cnt, n_tiles, eptrs, escale, wts, n_in, h, top_k, 0.0, 0.0,
    );
}

/// Cut the expert-sorted pairs into tiles of at most 64 pairs of one expert. One thread; `n_exp <= 1024`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ink_moe_tiles_f32(
    tile_exp: *mut u32,
    tile_off: *mut u32,
    tile_cnt: *mut u32,
    n_tiles: *mut u32,
    exp_counts: *const u32,
    exp_offs: *const u32,
    n_exp: u32,
) {
    if _thread_idx_x() != 0 {
        return;
    }
    let mut nt = 0usize;
    let mut e = 0usize;
    while e < n_exp as usize {
        let c = *exp_counts.add(e) as usize;
        let o = *exp_offs.add(e) as usize;
        let mut r = 0usize;
        while r < c {
            *tile_exp.add(nt) = e as u32;
            *tile_off.add(nt) = (o + r) as u32;
            *tile_cnt.add(nt) = if c - r < MPF_M { (c - r) as u32 } else { MPF_M as u32 };
            nt += 1;
            r += MPF_M;
        }
        e += 1;
    }
    *n_tiles = nt as u32;
}
