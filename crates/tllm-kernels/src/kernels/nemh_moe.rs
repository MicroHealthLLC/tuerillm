//! Fragment-ordered `Q8_0` grouped MoE experts on int8 tensor cores (Nemotron-H decode and prefill).
//!
//! At 8-32 users every touched expert sees several tokens, and the dp4a grouped GEMV (`moe_grouped`)
//! turns ALU-bound (4 tokens per weight pass, ~270 GB/s at 8 tokens/expert on an A6000). Here the
//! weights are repacked once at load into the `mma.m16n8k32.s8` A-fragment order, so a warp streams
//! its 32 weight rows with one fully coalesced `ld.global.nc.v4` per lane and tile, and the
//! tensor core consumes up to 16 tokens of the expert per weight pass: the kernel is bound by the
//! weight bytes (each expert is read once per 16 pairs), not by math.
//!
//! Weight layout (same total size as plain `Q8_0`, 34 bytes per row and K-block): for every unit of
//! 32 rows and K-block `kb` a 1088-byte record `[tile0 frags 512 B][tile1 frags 512 B][scales 64 B]`.
//! Tile `t` covers rows `16t..16t+15`; lane `l` of the fragment holds the 16 bytes
//! `a0 = q[row l/4][4(l%4)..]`, `a1 = q[row l/4+8][4(l%4)..]`, `a2 = q[row l/4][16+4(l%4)..]`,
//! `a3 = q[row l/4+8][16+4(l%4)..]`. Scales: 16 `u32` (tile-major), `u32[t*8 + g]` = f16 of row
//! `16t+g` in the low half and of row `16t+g+8` in the high half.
//!
//! Records are `unit * nkb + kb` apart. The activations (`ActQ8`, 40 B `{f32 d, i32 sum, i8 qs[32]}`)
//! of up to 16 pairs are staged in shared memory (row stride `K + 16` bytes: conflict-free B
//! fragments); each warp owns one 32-row unit and accumulates `d_w * d_a * (A.B)` per K-block in f32.
//! The up kernel's warp covers exactly one `ActQ8` block of the intermediate (32 `n_ff` rows), so it
//! applies the squared ReLU and quantizes in its epilogue; the down kernel accumulates
//! `top_w * y` atomically into the per-token output (fused `moe_sum`).

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

/// Warps (= 32-row units) per CTA.
const NW: usize = 4;
/// Row stride padding of the staged quants (bytes).
const PAD: usize = 16;

macro_rules! unr {
    ($i:ident < $lim:expr => $body:block) => {{
        const { assert!($lim <= 8) };
        unr!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7)
    }};
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        { $( { let $i: usize = $n; if $i < $lim $body } )* }
    };
}

#[inline(always)]
unsafe fn ldg_v4(addr: usize) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, p = in(reg64) addr,
        options(pure, readonly, nostack),
    );
    [a, b, c, d]
}

/// Like [`ldg_v4`] but not `pure`: the compiler keeps it where written (software-pipelined prefetch).
#[inline(always)]
unsafe fn ldg_v4_pf(addr: usize) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, p = in(reg64) addr,
        options(nostack),
    );
    [a, b, c, d]
}

#[inline(always)]
unsafe fn ldg_u32_pf(addr: usize) -> u32 {
    let r: u32;
    core::arch::asm!("ld.global.nc.u32 {r}, [{p}];", r = out(reg32) r, p = in(reg64) addr, options(nostack));
    r
}

#[inline(always)]
unsafe fn ldg_u32(addr: usize) -> u32 {
    let r: u32;
    core::arch::asm!(
        "ld.global.nc.u32 {r}, [{p}];",
        r = out(reg32) r, p = in(reg64) addr,
        options(pure, readonly, nostack),
    );
    r
}

#[inline(always)]
unsafe fn lds_u32(a: u32) -> u32 {
    let r: u32;
    core::arch::asm!("ld.shared.u32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) a, options(nostack));
    r
}

#[inline(always)]
unsafe fn sts_u32(a: u32, v: u32) {
    core::arch::asm!("st.shared.u32 [{a}], {v};", a = in(reg32) a, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn red_add_f32(p: *mut f32, v: f32) {
    core::arch::asm!("red.global.add.f32 [{p}], {v};", p = in(reg64) p, v = in(reg32) v.to_bits(), options(nostack));
}

#[inline(always)]
fn f16_lo(h: u32) -> f32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "{{ .reg .b16 %h; .reg .f32 %f; cvt.u16.u32 %h, {i}; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
            i = in(reg32) h & 0xffff, o = out(reg32) r, options(pure, nomem, nostack),
        );
    }
    f32::from_bits(r)
}

const MAGIC_BITS: u32 = 0x4B40_0000;
const MAGIC_F: f32 = 12_582_912.0;

/// `m16n8k32` int8 mma with the accumulator preset to `1.5*2^23` so each result lane is the exact
/// f32 dot after one `fsub` (see `gemma_mm::mma_s8_magic`).
#[inline(always)]
fn mma_s8_magic(a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (d0, d1, d2, d3): (u32, u32, u32, u32);
    let z = MAGIC_BITS;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{z},{z},{z},{z}}};",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1],
            z = in(reg32) z,
            options(pure, nomem, nostack),
        );
    }
    [
        f32::from_bits(d0) - MAGIC_F,
        f32::from_bits(d1) - MAGIC_F,
        f32::from_bits(d2) - MAGIC_F,
        f32::from_bits(d3) - MAGIC_F,
    ]
}

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "fma.rn.f32 {r}, {a}, {b}, {c};",
            r = out(reg32) r, a = in(reg32) a.to_bits(), b = in(reg32) b.to_bits(), c = in(reg32) c.to_bits(),
            options(pure, nomem, nostack),
        );
    }
    f32::from_bits(r)
}

#[inline(always)]
unsafe fn xor_u32(v: u32, off: u32) -> u32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) o, a = in(reg32) v, d = in(reg32) off,
        options(nostack),
    );
    o
}

#[inline(always)]
fn fabs(v: f32) -> f32 {
    if v < 0.0 {
        -v
    } else {
        v
    }
}

#[inline(always)]
fn act_sqrelu(v: f32, clamp: f32) -> f32 {
    let r = if v > 0.0 { v } else { 0.0 };
    let sq = r * r;
    if clamp > 0.0 {
        math::softcap_one(sq, clamp)
    } else {
        sq
    }
}

/// Record bytes per (32-row unit, K-block): `Q8_0` 1088, native `Q5_0` 704.
#[inline(always)]
const fn rec_bytes<const Q5: bool>() -> usize {
    if Q5 {
        704
    } else {
        1088
    }
}

#[inline(always)]
unsafe fn ldg_v2_pf(addr: usize) -> [u32; 2] {
    let (a, b): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.u32 {{{a},{b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, p = in(reg64) addr,
        options(nostack),
    );
    [a, b]
}

#[inline(always)]
unsafe fn ldg_v2(addr: usize) -> [u32; 2] {
    let (a, b): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.u32 {{{a},{b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, p = in(reg64) addr,
        options(pure, readonly, nostack),
    );
    [a, b]
}

/// Raw registers of one K-block of a warp's unit: `Q8_0` `v[0..4]` / `v[4..8]` = the two tiles' A
/// fragments; `Q5_0` `v[0..2]` / `v[2..4]` = nibble words of tile 0 / 1, `v[4]` = inverted high bits.
#[derive(Clone, Copy)]
struct Raw {
    v: [u32; 8],
    sc: [u32; 2],
}

const RAW0: Raw = Raw { v: [0; 8], sc: [0; 2] };

/// Load one K-block record (`PF`: ordered, non-`pure` loads for software pipelining).
#[inline(always)]
unsafe fn load_raw<const Q5: bool, const PF: bool>(rec: usize, lane: usize) -> Raw {
    let g = lane >> 2;
    let mut r = RAW0;
    if Q5 {
        let (n0, n1, h, s0, s1) = if PF {
            (
                ldg_v2_pf(rec + lane * 8),
                ldg_v2_pf(rec + 256 + lane * 8),
                ldg_u32_pf(rec + 512 + lane * 4),
                ldg_u32_pf(rec + 640 + g * 4),
                ldg_u32_pf(rec + 672 + g * 4),
            )
        } else {
            (
                ldg_v2(rec + lane * 8),
                ldg_v2(rec + 256 + lane * 8),
                ldg_u32(rec + 512 + lane * 4),
                ldg_u32(rec + 640 + g * 4),
                ldg_u32(rec + 672 + g * 4),
            )
        };
        r.v[0] = n0[0];
        r.v[1] = n0[1];
        r.v[2] = n1[0];
        r.v[3] = n1[1];
        r.v[4] = h;
        r.sc = [s0, s1];
    } else {
        let (a0, a1, s0, s1) = if PF {
            (
                ldg_v4_pf(rec + lane * 16),
                ldg_v4_pf(rec + 512 + lane * 16),
                ldg_u32_pf(rec + 1024 + g * 4),
                ldg_u32_pf(rec + 1056 + g * 4),
            )
        } else {
            (
                ldg_v4(rec + lane * 16),
                ldg_v4(rec + 512 + lane * 16),
                ldg_u32(rec + 1024 + g * 4),
                ldg_u32(rec + 1056 + g * 4),
            )
        };
        r.v = [a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]];
        r.sc = [s0, s1];
    }
    r
}

/// A fragments (`[tile][a0..a3]`, int8 per byte) of a raw K-block. `Q5_0`: byte = `(q4 | hi << 4) - 16`
/// built as the low nibble OR-ed with `0xF0` where the (stored inverted) high bit is set.
#[inline(always)]
fn frags<const Q5: bool>(r: &Raw) -> [[u32; 4]; 2] {
    if Q5 {
        let mut o = [[0u32; 4]; 2];
        unr!(t < 2 => {
            unr!(k < 4 => {
                let w = r.v[2 * t + (k >> 1)];
                let lo = if k & 1 == 0 { w & 0x0F0F_0F0F } else { (w >> 4) & 0x0F0F_0F0F };
                let hn = (r.v[4] >> (4 * t + k)) & 0x0101_0101;
                o[t][k] = lo | hn.wrapping_mul(0xF0);
            });
        });
        o
    } else {
        [[r.v[0], r.v[1], r.v[2], r.v[3]], [r.v[4], r.v[5], r.v[6], r.v[7]]]
    }
}

/// `U` consecutive K-blocks: all weight loads first, then the mma / scale chain.
#[inline(always)]
unsafe fn kb_step<const U: usize, const NT: usize, const Q5: bool>(
    wbase: usize,
    kb: usize,
    kl: usize,
    lane: usize,
    smem: u32,
    sd_base: u32,
    kp: usize,
    nkb: usize,
    acc: &mut [[[f32; 4]; 2]; NT],
) {
    let g = lane >> 2;
    let q = lane & 3;
    let mut raw = [RAW0; U];
    unr!(j < U => {
        raw[j] = load_raw::<Q5, false>(wbase + (kb + j) * rec_bytes::<Q5>(), lane);
    });
    unr!(j < U => {
        let kk = kl + j;
        let fr = frags::<Q5>(&raw[j]);
        let sc = raw[j].sc;
        let dw = [[f16_lo(sc[0]), f16_lo(sc[0] >> 16)], [f16_lo(sc[1]), f16_lo(sc[1] >> 16)]];
        unr!(nt < NT => {
            let ba = smem + ((nt * 8 + g) * kp + kk * 32 + 4 * q) as u32;
            let b = [lds_u32(ba), lds_u32(ba + 16)];
            let da0 = f32::from_bits(lds_u32(sd_base + (((nt * 8 + 2 * q) * nkb + kk) * 4) as u32));
            let da1 = f32::from_bits(lds_u32(sd_base + (((nt * 8 + 2 * q + 1) * nkb + kk) * 4) as u32));
            unr!(t < 2 => {
                let c = mma_s8_magic(fr[t], b);
                acc[nt][t][0] = fma(c[0], dw[t][0] * da0, acc[nt][t][0]);
                acc[nt][t][1] = fma(c[1], dw[t][0] * da1, acc[nt][t][1]);
                acc[nt][t][2] = fma(c[2], dw[t][1] * da0, acc[nt][t][2]);
                acc[nt][t][3] = fma(c[3], dw[t][1] * da1, acc[nt][t][3]);
            });
        });
    });
}

/// Accumulator epilogue of one pair chunk (see [`body`]).
#[inline(always)]
unsafe fn epilogue<const UP: bool, const NT: usize>(
    acc: &[[[f32; 4]; 2]; NT],
    dst: *mut u8,
    plist: *const u32,
    top_w: *const f32,
    p0: usize,
    tc: usize,
    u: usize,
    units: usize,
    top_k: u32,
    n_rows: u32,
    clamp: f32,
    g: usize,
    q: usize,
) {
    unr!(nt < NT => {
        unr!(cc < 2 => {
            let slot = nt * 8 + 2 * q + cc;
            if UP {
                let v0 = act_sqrelu(acc[nt][0][cc], clamp);
                let v1 = act_sqrelu(acc[nt][0][2 + cc], clamp);
                let v2 = act_sqrelu(acc[nt][1][cc], clamp);
                let v3 = act_sqrelu(acc[nt][1][2 + cc], clamp);
                let mut amax = fabs(v0).max(fabs(v1)).max(fabs(v2).max(fabs(v3)));
                amax = amax.max(f32::from_bits(xor_u32(amax.to_bits(), 4)));
                amax = amax.max(f32::from_bits(xor_u32(amax.to_bits(), 8)));
                amax = amax.max(f32::from_bits(xor_u32(amax.to_bits(), 16)));
                let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                let rq = |v: f32| -> i32 {
                    let s = v * id;
                    (if s >= 0.0 { (s + 0.5) as i32 } else { (s - 0.5) as i32 }).clamp(-127, 127)
                };
                let (q0, q1, q2, q3) = (rq(v0), rq(v1), rq(v2), rq(v3));
                let mut sum = q0 + q1 + q2 + q3;
                sum += xor_u32(sum as u32, 4) as i32;
                sum += xor_u32(sum as u32, 8) as i32;
                sum += xor_u32(sum as u32, 16) as i32;
                if slot < tc {
                    let pr = *plist.add(p0 + slot) as usize;
                    let rec = dst.add((pr * units + u) * 40);
                    if g == 0 {
                        *(rec as *mut f32) = d;
                        *(rec.add(4) as *mut i32) = sum;
                    }
                    *rec.add(8 + g) = (q0 as i8) as u8;
                    *rec.add(16 + g) = (q1 as i8) as u8;
                    *rec.add(24 + g) = (q2 as i8) as u8;
                    *rec.add(32 + g) = (q3 as i8) as u8;
                }
            } else if slot < tc {
                let pr = *plist.add(p0 + slot) as usize;
                let wt = *top_w.add(pr);
                let o = (dst as *mut f32).add((pr / top_k as usize) * n_rows as usize + u * 32 + g);
                red_add_f32(o, acc[nt][0][cc] * wt);
                red_add_f32(o.add(8), acc[nt][0][2 + cc] * wt);
                red_add_f32(o.add(16), acc[nt][1][cc] * wt);
                red_add_f32(o.add(24), acc[nt][1][2 + cc] * wt);
            }
        });
    });
}

/// Shared body. `UP`: `src` = `z_act` (row = token), `dst` = `inter_act` (row = pair, `n_rows / 32`
/// blocks); down: `src` = `inter_act` (row = pair), `dst` = f32 `out[token, n_rows]`.
#[inline(always)]
unsafe fn body<const UP: bool, const NT: usize, const Q5: bool>(
    smem: u32,
    dst: *mut u8,
    src: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    top_w: *const f32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    k_dim: u32,
    n_rows: u32,
    clamp: f32,
    ksplit: u32,
) {
    const { assert!(NT == 2 || NT == 4) };
    let ch = NT * 8;
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let g = lane >> 2;
    let q = lane & 3;
    let nkb_tot = (k_dim >> 5) as usize;
    // Split-K (dense projections): this CTA covers K-blocks `kb0..kb0 + nkb` of its row tile.
    let ks = ksplit.max(1) as usize;
    let per = nkb_tot.div_ceil(ks);
    let kb0 = (_block_idx_z() as usize % ks) * per;
    let nkb = nkb_tot.saturating_sub(kb0).min(per);
    let kp = nkb * 32 + PAD;
    let sd_base = smem + (ch * kp) as u32;
    let units = (n_rows >> 5) as usize;
    let u = (_block_idx_z() as usize / ks) * NW + warp;
    let live = u < units;
    let na = *n_active as usize;
    let gy = _grid_dim_y() as usize;
    let mut yi = _block_idx_y() as usize;
    while yi < na {
        let le = *active.add(yi) as usize;
        yi += gy;
        let cnt = *counts.add(le) as usize;
        let w = *w_ptrs.add(le) as usize;
        let plist = if offs.is_null() { pairs.add(le * 64) } else { pairs.add(*offs.add(le) as usize) };
        let gx = _grid_dim_x() as usize;
        let mut p0 = _block_idx_x() as usize * ch;
        while p0 < cnt {
            let tc = (cnt - p0).min(ch);
            // Stage the activations of this pair chunk.
            let tot = tc * nkb;
            let mut it = tid;
            while it < tot {
                let j = it / nkb;
                let kb = it - j * nkb;
                let pr = *plist.add(p0 + j) as usize;
                let row = if UP { pr / top_k as usize } else { pr };
                let rec = src.add((row * nkb_tot + kb0 + kb) * 40);
                sts_u32(sd_base + ((j * nkb + kb) * 4) as u32, *(rec as *const u32));
                let qa = smem + (j * kp + kb * 32) as u32;
                let mut i = 0usize;
                while i < 8 {
                    sts_u32(qa + (i * 4) as u32, *(rec.add(8 + i * 4) as *const u32));
                    i += 1;
                }
                it += NW * 32;
            }
            _syncthreads();
            if live {
                let wbase = w + u * nkb_tot * rec_bytes::<Q5>();
                let mut acc = [[[0.0f32; 4]; 2]; NT];
                let mut kb = 0usize;
                while kb + 4 <= nkb {
                    kb_step::<4, NT, Q5>(wbase, kb0 + kb, kb, lane, smem, sd_base, kp, nkb, &mut acc);
                    kb += 4;
                }
                while kb < nkb {
                    kb_step::<1, NT, Q5>(wbase, kb0 + kb, kb, lane, smem, sd_base, kp, nkb, &mut acc);
                    kb += 1;
                }
                epilogue::<UP, NT>(&acc, dst, plist, top_w, p0, tc, u, units, top_k, n_rows, clamp, g, q);
            }
            _syncthreads();
            p0 += gx * ch;
        }
    }
}

/// Up projection + squared ReLU + `ActQ8` quantization of the intermediate.
/// `block = (128, 1, 1)`, `grid = (pair-chunk CTAs, rows_y, ceil(n_ff / 128))`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_up_f32(
    inter_act: *mut u8,
    z_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    clamp: f32,
) {
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 nemh_moe_up_smem[49152];",
        "mov.u32 {0}, nemh_moe_up_smem;",
        out(reg32) smem,
    );
    body::<true, 2, false>(
        smem,
        inter_act,
        z_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        core::ptr::null(),
        active,
        n_active,
        top_k,
        n_in,
        n_ff,
        clamp,
        1,
    );
}

/// Down projection with the routed weight and the per-token sum fused (`red.add`).
/// `block = (128, 1, 1)`, `grid = (pair-chunk CTAs, rows_y, ceil(n_out / 128))`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_down_f32(
    out: *mut f32,
    inter_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    top_w: *const f32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_ff: u32,
    n_out: u32,
    ksplit: u32,
) {
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 nemh_moe_down_smem[49152];",
        "mov.u32 {0}, nemh_moe_down_smem;",
        out(reg32) smem,
    );
    body::<false, 2, false>(
        smem,
        out as *mut u8,
        inter_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        top_w,
        active,
        n_active,
        top_k,
        n_ff,
        n_out,
        0.0,
        ksplit,
    );
}

// 32-pair variants (four n-tiles, 97 KB dynamic shared memory, opt-in) for expert batches > 16 pairs (prefill).
core::arch::global_asm!(".extern .shared .align 16 .b8 nemh_moe_dyn[];");

/// [`nemh_moe_up_f32`] with 32 pairs per weight pass (dynamic shared memory `32 * (K + 16) + 32 * K / 8`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_up4_f32(
    inter_act: *mut u8,
    z_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    clamp: f32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_moe_dyn;", out(reg32) smem);
    body::<true, 4, false>(
        smem,
        inter_act,
        z_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        core::ptr::null(),
        active,
        n_active,
        top_k,
        n_in,
        n_ff,
        clamp,
        1,
    );
}

/// [`nemh_moe_down_f32`] with 32 pairs per weight pass.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_down4_f32(
    out: *mut f32,
    inter_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    top_w: *const f32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_ff: u32,
    n_out: u32,
    ksplit: u32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_moe_dyn;", out(reg32) smem);
    body::<false, 4, false>(
        smem,
        out as *mut u8,
        inter_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        top_w,
        active,
        n_active,
        top_k,
        n_ff,
        n_out,
        0.0,
        ksplit,
    );
}

// ---------------------------------------------------------------------------------------------
// Prefill variant: 64 pairs per weight pass, K streamed in slices of 8 blocks through a double-
// buffered shared-memory stage (the activation rows no longer have to fit whole), so each weight
// fragment feeds 8 n-tiles of mma (half the L2 weight traffic of the 32-pair kernels, 2 CTAs / SM).
// ---------------------------------------------------------------------------------------------

/// Pairs per chunk of the prefill kernels.
const PF_CH: usize = 64;
/// K-blocks per staged slice.
const PF_KB: usize = 8;
/// Bytes per staged pair row (8 blocks of 32 quants + padding: conflict-free B fragments).
const PF_QS: usize = PF_KB * 32 + 16;
/// Records (`{f32 d, i32 sum}` pairs) per staged pair row (odd stride: conflict-free scale reads).
const PF_DS: usize = PF_KB + 1;
/// Bytes of one stage buffer.
const PF_BUF: usize = PF_CH * PF_QS + PF_CH * PF_DS * 8;

#[inline(always)]
unsafe fn cp_async8(dst: u32, src: usize) {
    core::arch::asm!("cp.async.ca.shared.global [{d}], [{s}], 8;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

#[inline(always)]
unsafe fn cp_commit() {
    core::arch::asm!("cp.async.commit_group;", options(nostack));
}

#[inline(always)]
unsafe fn cp_wait_all() {
    core::arch::asm!("cp.async.wait_all;", options(nostack));
}

/// mma chain of one K-block: `kl` = block index inside the staged slice at `cur`.
#[inline(always)]
unsafe fn compute_kb<const Q5: bool>(af: &Raw, kl: usize, lane: usize, bq: u32, bd: u32, acc: &mut [[[f32; 4]; 2]; 8]) {
    let g = lane >> 2;
    let q = lane & 3;
    let dw = [[f16_lo(af.sc[0]), f16_lo(af.sc[0] >> 16)], [f16_lo(af.sc[1]), f16_lo(af.sc[1] >> 16)]];
    let fr = frags::<Q5>(af);
    unr!(nt < 8 => {
        let ba = bq + ((nt * 8 + g) * PF_QS + kl * 32 + 4 * q) as u32;
        let b = [lds_u32(ba), lds_u32(ba + 16)];
        let da0 = f32::from_bits(lds_u32(bd + (((nt * 8 + 2 * q) * PF_DS + kl) * 8) as u32));
        let da1 = f32::from_bits(lds_u32(bd + (((nt * 8 + 2 * q + 1) * PF_DS + kl) * 8) as u32));
        unr!(t < 2 => {
            let c = mma_s8_magic(fr[t], b);
            acc[nt][t][0] = fma(c[0], dw[t][0] * da0, acc[nt][t][0]);
            acc[nt][t][1] = fma(c[1], dw[t][0] * da1, acc[nt][t][1]);
            acc[nt][t][2] = fma(c[2], dw[t][1] * da0, acc[nt][t][2]);
            acc[nt][t][3] = fma(c[3], dw[t][1] * da1, acc[nt][t][3]);
        });
    });
}

/// Asynchronous global-to-shared copy of slice `s` of the staged activations into `buf`.
#[inline(always)]
unsafe fn pf_copy(
    buf: u32,
    src: *const u8,
    plist: *const u32,
    p0: usize,
    tc: usize,
    s: usize,
    nkb: usize,
    tid: usize,
    top_k: usize,
    up: bool,
) {
    let nk = (nkb - s * PF_KB).min(PF_KB);
    unr!(i < 4 => {
        let it = tid + i * 128;
        let j = it >> 3;
        let kl = it & 7;
        if j < tc && kl < nk {
            let pr = *plist.add(p0 + j) as usize;
            let row = if up { pr / top_k } else { pr };
            let rec = src.add((row * nkb + s * PF_KB + kl) * 40) as usize;
            let qa = buf + (j * PF_QS + kl * 32) as u32;
            cp_async8(buf + (PF_CH * PF_QS + (j * PF_DS + kl) * 8) as u32, rec);
            unr!(w < 4 => {
                cp_async8(qa + (w * 8) as u32, rec + 8 + w * 8);
            });
        }
    });
}

#[inline(always)]
unsafe fn body_pf<const UP: bool, const Q5: bool>(
    smem: u32,
    dst: *mut u8,
    src: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    top_w: *const f32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    k_dim: u32,
    n_rows: u32,
    clamp: f32,
) {
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let g = lane >> 2;
    let q = lane & 3;
    let nkb = (k_dim >> 5) as usize; // even (host-checked)
    let nsl = nkb.div_ceil(PF_KB);
    let units = (n_rows >> 5) as usize;
    let u = _block_idx_z() as usize * NW + warp;
    let live = u < units;
    let na = *n_active as usize;
    let gy = _grid_dim_y() as usize;
    let gx = _grid_dim_x() as usize;
    let mut yi = _block_idx_y() as usize;
    while yi < na {
        let le = *active.add(yi) as usize;
        yi += gy;
        let cnt = *counts.add(le) as usize;
        let w = *w_ptrs.add(le) as usize;
        let plist = if offs.is_null() { pairs.add(le * 64) } else { pairs.add(*offs.add(le) as usize) };
        let mut p0 = _block_idx_x() as usize * PF_CH;
        while p0 < cnt {
            let tc = (cnt - p0).min(PF_CH);
            let wbase = w + u * nkb * rec_bytes::<Q5>();
            let mut acc = [[[0.0f32; 4]; 2]; 8];
            pf_copy(smem, src, plist, p0, tc, 0, nkb, tid, top_k as usize, UP);
            cp_commit();
            let mut cur = [RAW0; 2];
            if live {
                cur = [load_raw::<Q5, true>(wbase, lane), load_raw::<Q5, true>(wbase + rec_bytes::<Q5>(), lane)];
            }
            let mut s = 0usize;
            while s < nsl {
                let bufc = smem + (s & 1) as u32 * PF_BUF as u32;
                cp_wait_all();
                _syncthreads();
                if s + 1 < nsl {
                    let bufn = smem + ((s + 1) & 1) as u32 * PF_BUF as u32;
                    pf_copy(bufn, src, plist, p0, tc, s + 1, nkb, tid, top_k as usize, UP);
                    cp_commit();
                }
                if live {
                    let nk = (nkb - s * PF_KB).min(PF_KB);
                    let bd = bufc + (PF_CH * PF_QS) as u32;
                    let mut kl = 0usize;
                    while kl < nk {
                        let kbg = s * PF_KB + kl;
                        let nx = if kbg + 2 < nkb {
                            [
                                load_raw::<Q5, true>(wbase + (kbg + 2) * rec_bytes::<Q5>(), lane),
                                load_raw::<Q5, true>(wbase + (kbg + 3) * rec_bytes::<Q5>(), lane),
                            ]
                        } else {
                            cur
                        };
                        compute_kb::<Q5>(&cur[0], kl, lane, bufc, bd, &mut acc);
                        compute_kb::<Q5>(&cur[1], kl + 1, lane, bufc, bd, &mut acc);
                        cur = nx;
                        kl += 2;
                    }
                }
                s += 1;
            }
            _syncthreads();
            if live {
                epilogue::<UP, 8>(&acc, dst, plist, top_w, p0, tc, u, units, top_k, n_rows, clamp, g, q);
            }
            p0 += gx * PF_CH;
        }
    }
}

/// [`nemh_moe_up_f32`] with 64 pairs per weight pass and sliced K (dynamic shared memory [`PF_SMEM`]).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_up8_f32(
    inter_act: *mut u8,
    z_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    clamp: f32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_moe_dyn;", out(reg32) smem);
    body_pf::<true, false>(
        smem,
        inter_act,
        z_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        core::ptr::null(),
        active,
        n_active,
        top_k,
        n_in,
        n_ff,
        clamp,
    );
}

/// [`nemh_moe_down_f32`] with 64 pairs per weight pass and sliced K.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_down8_f32(
    out: *mut f32,
    inter_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    top_w: *const f32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_ff: u32,
    n_out: u32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_moe_dyn;", out(reg32) smem);
    body_pf::<false, false>(
        smem,
        out as *mut u8,
        inter_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        top_w,
        active,
        n_active,
        top_k,
        n_ff,
        n_out,
        0.0,
    );
}

// Native Q5_0 variants (record layout `repack_q5_frag`): same kernels with the 5-bit decode.

/// Native `Q5_0` variant of [`nemh_moe_up_f32`].
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_up5_f32(
    inter_act: *mut u8,
    z_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    clamp: f32,
) {
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 nemh_moe_up5_smem[49152];",
        "mov.u32 {0}, nemh_moe_up5_smem;",
        out(reg32) smem,
    );
    body::<true, 2, true>(
        smem,
        inter_act,
        z_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        core::ptr::null(),
        active,
        n_active,
        top_k,
        n_in,
        n_ff,
        clamp,
        1,
    );
}

/// Native `Q5_0` variant of [`nemh_moe_down_f32`].
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_down5_f32(
    out: *mut f32,
    inter_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    top_w: *const f32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_ff: u32,
    n_out: u32,
    ksplit: u32,
) {
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 nemh_moe_down5_smem[49152];",
        "mov.u32 {0}, nemh_moe_down5_smem;",
        out(reg32) smem,
    );
    body::<false, 2, true>(
        smem,
        out as *mut u8,
        inter_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        top_w,
        active,
        n_active,
        top_k,
        n_ff,
        n_out,
        0.0,
        ksplit,
    );
}

/// Native `Q5_0` variant of [`nemh_moe_up4_f32`].
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_up45_f32(
    inter_act: *mut u8,
    z_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    clamp: f32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_moe_dyn;", out(reg32) smem);
    body::<true, 4, true>(
        smem,
        inter_act,
        z_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        core::ptr::null(),
        active,
        n_active,
        top_k,
        n_in,
        n_ff,
        clamp,
        1,
    );
}

/// Native `Q5_0` variant of [`nemh_moe_down4_f32`].
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_down45_f32(
    out: *mut f32,
    inter_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    top_w: *const f32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_ff: u32,
    n_out: u32,
    ksplit: u32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_moe_dyn;", out(reg32) smem);
    body::<false, 4, true>(
        smem,
        out as *mut u8,
        inter_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        top_w,
        active,
        n_active,
        top_k,
        n_ff,
        n_out,
        0.0,
        ksplit,
    );
}

/// Native `Q5_0` variant of [`nemh_moe_up8_f32`].
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_up85_f32(
    inter_act: *mut u8,
    z_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    clamp: f32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_moe_dyn;", out(reg32) smem);
    body_pf::<true, true>(
        smem,
        inter_act,
        z_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        core::ptr::null(),
        active,
        n_active,
        top_k,
        n_in,
        n_ff,
        clamp,
    );
}

/// Native `Q5_0` variant of [`nemh_moe_down8_f32`].
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nemh_moe_down85_f32(
    out: *mut f32,
    inter_act: *const u8,
    w_ptrs: *const u64,
    counts: *const u32,
    pairs: *const u32,
    offs: *const u32,
    top_w: *const f32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_ff: u32,
    n_out: u32,
) {
    let smem: u32;
    core::arch::asm!("mov.u32 {0}, nemh_moe_dyn;", out(reg32) smem);
    body_pf::<false, true>(
        smem,
        out as *mut u8,
        inter_act,
        w_ptrs,
        counts,
        pairs,
        offs,
        top_w,
        active,
        n_active,
        top_k,
        n_ff,
        n_out,
        0.0,
    );
}
