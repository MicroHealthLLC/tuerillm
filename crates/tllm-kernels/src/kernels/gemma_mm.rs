//! Gemma prefill FFN `gate_up` GEMM with the GeGLU + `ActQ8` quantization fused into the
//! epilogue (`gemma_mm_gated_128x128`).
//!
//! Port of the TensorRT-LLM / CUTLASS "fused gated activation" FFN epilogue (CUTLASS
//! `epilogue/thread/activation.h` + TRT-LLM `fused_gated_gemm`): the `[gate; up]` GEMM never
//! writes its `[m, 2·inter]` f32 output; each CTA computes matching gate and up columns and the
//! epilogue emits `gelu_tanh(gate) · up` directly as the down projection's `ActQ8` input. At an
//! 8k-token prefill chunk that removes a 671 MB f32 write + read and one launch per layer.
//!
//! The GEMM core is the smem-staged warp-specialized int8 `mma.m16n8k32` kernel of
//! `w8a8_tiled.rs` (128 × 128 tile, 8 producer + 8 consumer warps, 4-stage ring, `Q8_0`
//! weights only), with one change: weight-tile rows are remapped so every 16-row `mma` tile
//! holds 8 gate rows (`f..f+8`) and the matching 8 up rows (`inter + f..`). A consumer lane's
//! accumulator pair `c[0]` / `c[2]` is then `gate(f, t)` / `up(f, t)` for the same feature and
//! token, and a warp's 64 rows cover exactly one 32-feature `ActQ8` block per token, so the
//! quantization (amax / sum over 8 lanes × 4 row tiles) needs only 3 butterfly shuffles.
//!
//! Numerics are bit-identical to `gate_up` GEMM → `gated_mlp_split_quant_q8_f32(act = gelu)`:
//! the same per-block accumulation order, `math::gelu_tanh_one`, and the same ActQ8 rounding.
//!
//! Preconditions (host): `n_in % 64 == 0`, `inter % 64 == 0`, 16-byte aligned `w` / `x_act`.
//! Launch: `block = 512`, `grid = (ceil(m / 128), inter / 64, 1)`, dynamic smem
//! `4·256·88 = 90,112` bytes, `.maxntid 512` / `.minnctapersm 1` patched in by the host.

// `gmm_unroll!` emits constant-index arms that are dead for small limits.
#![allow(unconditional_panic)]

use crate::math;
use core::arch::nvptx::*;

/// Expand `$body` for the constant indices `0..16` that are `< $lim` (forces full unrolling so
/// fragment / accumulator arrays stay in registers instead of spilling to `.local`).
macro_rules! gmm_unroll {
    ($i:ident < 2 => $body:block) => { gmm_unroll!(@go $i, 2, $body; 0 1) };
    ($i:ident < 4 => $body:block) => { gmm_unroll!(@go $i, 4, $body; 0 1 2 3) };
    ($i:ident < 5 => $body:block) => { gmm_unroll!(@go $i, 5, $body; 0 1 2 3 4) };
    ($i:ident < 8 => $body:block) => { gmm_unroll!(@go $i, 8, $body; 0 1 2 3 4 5 6 7) };
    ($i:ident < 16 => $body:block) => { gmm_unroll!(@go $i, 16, $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) };
    // Generic bound: expands 8 guarded copies (keeps macro expansion — and rustc's memory —
    // small when these nest); the bound is checked at compile time.
    ($i:ident < $lim:expr => $body:block) => {
        const { assert!($lim <= 8) };
        gmm_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

#[inline(always)]
unsafe fn ldg_v4(p: *const u8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, p = in(reg64) p,
        options(readonly, nostack),
    );
    [a, b, c, d]
}

#[inline(always)]
unsafe fn ldg_u32(p: *const u8) -> u32 {
    let a: u32;
    core::arch::asm!("ld.global.nc.u32 {a}, [{p}];", a = out(reg32) a, p = in(reg64) p, options(readonly, nostack));
    a
}

#[inline(always)]
unsafe fn syncwarp() {
    core::arch::asm!("bar.warp.sync 0xffffffff;", options(nostack));
}

#[inline(always)]
unsafe fn lds_u32(addr: u32) -> u32 {
    let r: u32;
    core::arch::asm!("ld.shared.b32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) addr, options(readonly, nostack));
    r
}

#[inline(always)]
unsafe fn lds_u32x2(addr: u32) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    core::arch::asm!(
        "ld.shared.v2.b32 {{{r0},{r1}}}, [{a}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, a = in(reg32) addr,
        options(readonly, nostack),
    );
    [r0, r1]
}

#[inline(always)]
unsafe fn sts_u32(addr: u32, v: u32) {
    core::arch::asm!("st.shared.b32 [{a}], {v};", a = in(reg32) addr, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn lds_v4(addr: u32) -> [u32; 4] {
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
unsafe fn sts_v4(addr: u32, v: [u32; 4]) {
    core::arch::asm!(
        "st.shared.v4.b32 [{a}], {{{x},{y},{z},{w}}};",
        a = in(reg32) addr, x = in(reg32) v[0], y = in(reg32) v[1], z = in(reg32) v[2], w = in(reg32) v[3],
        options(nostack),
    );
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

/// `(b:a) >> min(sh, 32)` (low 32 bits): realigns a word straddling two aligned words.
#[inline(always)]
fn shf_r_clamp(a: u32, b: u32, sh: u32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "shf.r.clamp.b32 {r}, {a}, {b}, {s};",
            r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, s = in(reg32) sh,
            options(pure, nomem, nostack),
        );
    }
    r
}

#[inline(always)]
fn f16_bits_to_f32(h: u32) -> f32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "{{ .reg .b16 %h; .reg .f32 %f; cvt.u16.u32 %h, {h}; cvt.f32.f16 %f, %h; mov.b32 {r}, %f; }}",
            r = out(reg32) r, h = in(reg32) h,
            options(pure, nomem, nostack),
        );
    }
    f32::from_bits(r)
}

/// `1.5·2²³`: for `|i| < 2²²`, the f32 with bits `0x4B40_0000 + i` is exactly `1.5·2²³ + i`.
const MAGIC_BITS: u32 = 0x4B40_0000;
const MAGIC_F: f32 = 12_582_912.0;

/// `m16n8k32` int8 mma with the accumulator input preset to [`MAGIC_BITS`], so each returned
/// int32 lane `D = MAGIC_BITS + A·B` reinterprets as the f32 `1.5·2²³ + dot` and a single
/// `fsub` recovers the exact dot as f32 (no quarter-rate `I2F` on sm_86/89, no extra `iadd`).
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

/// Smem row stride (bytes) of both operands in a ring stage: a weight row's raw 2-block slab
/// (68 B Q8_0 / 34 B MXFP4, copied from the 16-aligned address at or below it, so it sits
/// `shift <= 14` bytes in) is converted in place to `[64 B int8 | 2 × f32 scale]`; a token's
/// raw 2-block `ActQ8` slab is 80 B. 80 = 5 × 16 B makes `ldmatrix` rows (`5r mod 8`) and the
/// `group`-strided fragment words (`20g mod 32`) bank-conflict-free without swizzling.
const STRIDE: usize = 80;

/// Named-barrier helpers (`bar.sync` / `bar.arrive` with an explicit thread count).
#[inline(always)]
unsafe fn bar_sync(id: u32, n: u32) {
    core::arch::asm!("bar.sync {i}, {n};", i = in(reg32) id, n = in(reg32) n, options(nostack));
}

#[inline(always)]
unsafe fn bar_arrive(id: u32, n: u32) {
    core::arch::asm!("bar.arrive {i}, {n};", i = in(reg32) id, n = in(reg32) n, options(nostack));
}

#[inline(always)]
unsafe fn shfl_bfly(v: u32, off: u32) -> u32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) o, a = in(reg32) v, d = in(reg32) off,
        options(nostack),
    );
    o
}

#[inline(always)]
unsafe fn st_u8(p: *mut u8, v: u32) {
    core::arch::asm!("st.global.u8 [{p}], {v};", p = in(reg64) p, v = in(reg32) v, options(nostack));
}

/// ActQ8 rounding of `warp_quantize_q8_store` (`fused_ops.rs`) for one value.
#[inline(always)]
fn quant_one(nv: f32, id: f32) -> i32 {
    let sc = nv * id;
    let qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
    qi.clamp(-127, 127)
}

const NC: usize = 8;
const NP: usize = 8;
const WM: usize = 2;
const RT: usize = 4;
const NT: usize = 4;
const ST: usize = 4;
const LAG: usize = 5;

/// Fused GeGLU `gate_up` GEMM (see the module docs). `w`: `[2·inter, n_in]` `Q8_0` rows
/// (`[gate; up]`), `x_act`: `[m, n_in/32]` ActQ8, `out_act`: `[m, inter/32]` ActQ8.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_mm_gated_128x128(
    out_act: *mut u8,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    inter: u32,
) {
    let sbase: u32;
    core::arch::asm!("mov.u32 {0}, tllm_w8t_smem;", out(reg32) sbase);
    let bm: usize = WM * RT * 16;
    let bn: usize = (NC / WM) * NT * 8;
    let tok_base = _block_idx_x() as u32 * bn as u32;
    // First feature of this CTA (64 features = 128 weight rows).
    let fbase = _block_idx_y() as usize * (bm / 2);
    let n_out = 2 * inter as usize;
    let nthr = ((NC + NP) * 32) as u32;
    let stage_bytes = ((bm + bn) * (STRIDE + 8)) as u32;
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = tid & 31;
    let nblk = (n_in >> 5) as usize;
    let ns = nblk / 2;
    let full = |slot: usize| 1 + slot as u32;
    let empty = |slot: usize| (1 + ST + slot) as u32;
    // Tile row -> physical weight row: rows 0..7 of each 16-row mma tile are gate features
    // `f..f+8`, rows 8..15 the matching up rows.
    let phys = |r: usize| fbase + (r >> 4) * 8 + (r & 7) + ((r >> 3) & 1) * inter as usize;

    let sw_pos = |r: usize| {
        let span = r / (RT * 16);
        let rl = r - span * RT * 16;
        span * RT * 16 + (rl & 7) * 2 * RT + (rl >> 4) * 2 + ((rl >> 3) & 1)
    };
    let sx_pos = |t: usize| {
        let span = t / (NT * 8);
        let tl = t - span * NT * 8;
        span * NT * 8 + ((tl >> 1) & 3) * 2 * NT + (tl >> 3) * 2 + (tl & 1)
    };
    if wid as usize >= NC {
        // ------------------------------- producer warps -------------------------------
        let pw = wid as usize - NC;
        let slab: usize = 68;
        let ppr_a: usize = 5;
        let row_bytes = nblk * slab / 2;
        let act_stride = nblk * 40;
        let w_end = n_out * row_bytes;
        let ra_n = bm / NP;
        let rb_n = bn / NP;
        let a0 = pw * ra_n;
        let b0 = pw * rb_n;
        let pa = ra_n * ppr_a;
        let pieces = pa + rb_n * 5;
        let ln = lane as usize;

        macro_rules! ldg_stage {
            ($s:expr, $r:ident) => {{
                let s: usize = $s;
                gmm_unroll!(i < LAG => {
                    let p = ln + 32 * i;
                    $r[i] = [0; 4];
                    if p < pa {
                        let r = p / ppr_a;
                        let k = p - r * ppr_a;
                        let gr = phys(a0 + r);
                        if fbase + (a0 + r) / 16 * 8 + ((a0 + r) & 7) < inter as usize {
                            let start_b = gr * row_bytes + s * slab;
                            let off = (start_b & !15) + k * 16;
                            if off + 16 <= w_end {
                                $r[i] = ldg_v4(w.add(off));
                            } else {
                                for q in 0..4 {
                                    if off + 4 * q + 4 <= w_end {
                                        $r[i][q] = ldg_u32(w.add(off + 4 * q));
                                    } else {
                                        let mut b = 0usize;
                                        while b < 4 && off + 4 * q + b < w_end {
                                            $r[i][q] |= (*w.add(off + 4 * q + b) as u32) << (b * 8);
                                            b += 1;
                                        }
                                    }
                                }
                            }
                        }
                    } else if p < pieces {
                        let qq = p - pa;
                        let t = qq / 5;
                        let k = qq - t * 5;
                        let gt = tok_base + (b0 + t) as u32;
                        if gt < m {
                            $r[i] = ldg_v4(x_act.add(gt as usize * act_stride + s * 80 + k * 16));
                        }
                    }
                });
            }};
        }
        macro_rules! sts_stage {
            ($s:expr, $r:ident) => {{
                let s: usize = $s;
                let st = sbase + (s % ST) as u32 * stage_bytes;
                gmm_unroll!(i < LAG => {
                    let p = ln + 32 * i;
                    if p < pa {
                        let r = p / ppr_a;
                        let k = p - r * ppr_a;
                        sts_v4(st + ((a0 + r) * STRIDE + k * 16) as u32, $r[i]);
                    } else if p < pieces {
                        let qq = p - pa;
                        let t = qq / 5;
                        let k = qq - t * 5;
                        sts_v4(st + ((bm + b0 + t) * STRIDE + k * 16) as u32, $r[i]);
                    }
                });
            }};
        }
        macro_rules! step {
            ($s:expr, $r:ident) => {{
                let s: usize = $s;
                let slot = s % ST;
                if s >= ST {
                    bar_sync(empty(slot), nthr);
                }
                sts_stage!(s, $r);
                if s + 2 < ns {
                    ldg_stage!(s + 2, $r);
                }
                syncwarp();
                let st = sbase + slot as u32 * stage_bytes;
                let swp = st + ((bm + bn) * STRIDE) as u32;
                let sxp = swp + (2 * bm * 4) as u32;
                let j = ln & 1;
                let mut it = ln;
                let iend = 2 * if ra_n > rb_n { ra_n } else { rb_n };
                while it < iend {
                    let row = a0 + (it >> 1);
                    let brow = bm + b0 + (it >> 1);
                    let do_a = it < 2 * ra_n;
                    let do_b = it < 2 * rb_n;
                    let rb = st + (row * STRIDE) as u32;
                    let shift = (phys(row) * row_bytes + s * slab) & 15;
                    let (q, d) = if !do_a {
                        ([0u32; 8], 0.0)
                    } else {
                        let wb = rb + ((shift + 34 * j) & !3) as u32;
                        let sh = if j == 0 { 16 } else { 32 };
                        let mut wv = [0u32; 9];
                        gmm_unroll!(i < 8 => { wv[i] = lds_u32(wb + 4 * i as u32); });
                        wv[8] = lds_u32(wb + 32);
                        let mut q = [0u32; 8];
                        gmm_unroll!(i < 8 => { q[i] = shf_r_clamp(wv[i], wv[i + 1], sh); });
                        (q, f16_bits_to_f32((wv[0] >> (sh - 16)) & 0xffff))
                    };
                    let bb = st + (brow * STRIDE) as u32;
                    let (mut v0, mut v1, mut v2, mut v3, mut db) = ([0u32; 2], [0u32; 2], [0u32; 2], [0u32; 2], 0u32);
                    if do_b {
                        let qb = bb + (40 * j + 8) as u32;
                        v0 = lds_u32x2(qb);
                        v1 = lds_u32x2(qb + 8);
                        v2 = lds_u32x2(qb + 16);
                        v3 = lds_u32x2(qb + 24);
                        db = lds_u32(bb + 40 * j as u32);
                    }
                    syncwarp();
                    if do_a {
                        let o = rb + (32 * j) as u32;
                        sts_v4(o, [q[0], q[1], q[2], q[3]]);
                        sts_v4(o + 16, [q[4], q[5], q[6], q[7]]);
                        sts_u32(swp + ((j * bm + sw_pos(row)) * 4) as u32, d.to_bits());
                    }
                    if do_b {
                        let o = bb + (32 * j) as u32;
                        sts_v4(o, [v0[0], v0[1], v1[0], v1[1]]);
                        sts_v4(o + 16, [v2[0], v2[1], v3[0], v3[1]]);
                        sts_u32(sxp + ((j * bn + sx_pos(brow - bm)) * 4) as u32, db);
                    }
                    it += 32;
                }
                bar_arrive(full(slot), nthr);
            }};
        }
        let mut ra = [[0u32; 4]; LAG];
        let mut rb = [[0u32; 4]; LAG];
        ldg_stage!(0, ra);
        if ns > 1 {
            ldg_stage!(1, rb);
        }
        let mut s = 0usize;
        while s < ns {
            step!(s, ra);
            if s + 1 < ns {
                step!(s + 1, rb);
            }
            s += 2;
        }
        return;
    }

    // ------------------------------- consumer warps -------------------------------
    let group = lane >> 2;
    let tig = lane & 3;
    let wm = wid as usize % WM;
    let wn = wid as usize / WM;
    let row0 = wm * RT * 16;
    let tok0 = wn * NT * 8;
    let a_off = ((row0 + (lane & 7) as usize + (((lane >> 3) & 1) as usize) * 8) * STRIDE) as u32 + (lane >> 4) * 16;
    let b_off = ((tok0 + (lane & 7) as usize + ((lane >> 4) as usize) * 8) * STRIDE) as u32 + ((lane >> 3) & 1) * 16;
    let sw_off = ((bm + bn) * STRIDE + (row0 + group as usize * 2 * RT) * 4) as u32;
    let sx_off = ((bm + bn) * STRIDE + 2 * bm * 4 + (tok0 + tig as usize * 2 * NT) * 4) as u32;
    let mut acc = [[[0.0f32; 4]; NT]; RT];
    let mut s = 0usize;
    while s < ns {
        let slot = s % ST;
        bar_sync(full(slot), nthr);
        let abase = sbase + slot as u32 * stage_bytes;
        let bbase = abase + (bm * STRIDE) as u32;
        gmm_unroll!(kk < 2 => {
            let kk = kk as u32;
            let mut a = [[0u32; 4]; RT];
            gmm_unroll!(rt < RT => {
                a[rt] = ldsm_x4(abase + a_off + (rt * 16 * STRIDE) as u32 + 32 * kk);
            });
            let mut swv = [0u32; 16];
            gmm_unroll!(v < 4 => {
                if v * 4 < 2 * RT {
                    let x = lds_v4(abase + sw_off + ((kk as usize * bm + 4 * v) * 4) as u32);
                    gmm_unroll!(e < 4 => { swv[4 * v + e] = x[e]; });
                }
            });
            let mut b = [[0u32; 2]; NT];
            gmm_unroll!(np < NT / 2 => {
                let r = ldsm_x4(bbase + b_off + (np * 16 * STRIDE) as u32 + 32 * kk);
                b[2 * np] = [r[0], r[1]];
                b[2 * np + 1] = [r[2], r[3]];
            });
            let mut sxv = [0u32; 16];
            gmm_unroll!(v < 4 => {
                if v * 4 < 2 * NT {
                    let x = lds_v4(abase + sx_off + ((kk as usize * bn + 4 * v) * 4) as u32);
                    gmm_unroll!(e < 4 => { sxv[4 * v + e] = x[e]; });
                }
            });
            let sw: [[f32; 2]; RT] = core::array::from_fn(|rt| [f32::from_bits(swv[2 * rt]), f32::from_bits(swv[2 * rt + 1])]);
            let sx: [[f32; 2]; NT] = core::array::from_fn(|nt| [f32::from_bits(sxv[2 * nt]), f32::from_bits(sxv[2 * nt + 1])]);
            gmm_unroll!(rt < RT => {
                gmm_unroll!(nt < NT => {
                    let d = mma_s8_magic(a[rt], b[nt]);
                    let c = &mut acc[rt][nt];
                    c[0] += d[0] * (sw[rt][0] * sx[nt][0]);
                    c[1] += d[1] * (sw[rt][0] * sx[nt][1]);
                    c[2] += d[2] * (sw[rt][1] * sx[nt][0]);
                    c[3] += d[3] * (sw[rt][1] * sx[nt][1]);
                });
            });
        });
        if s + ST < ns {
            bar_arrive(empty(slot), nthr);
        }
        s += 1;
    }

    // ------------------------- fused GeGLU + ActQ8 epilogue -------------------------
    // This warp's 64 rows = features `fw..fw+32` (one ActQ8 block); lane holds feature
    // `fw + rt·8 + group` for tokens `t0`, `t0 + 1` of each `nt`.
    let fw = fbase + wm * 32;
    if fw >= inter as usize {
        return;
    }
    let blk = fw / 32;
    let n_blk_out = (inter >> 5) as usize;
    gmm_unroll!(nt < NT => {
        let t0 = tok_base + (tok0 + nt * 8) as u32 + tig * 2;
        gmm_unroll!(h < 2 => {
            let mut v = [0.0f32; RT];
            let mut amax = 0.0f32;
            gmm_unroll!(rt < RT => {
                let c = acc[rt][nt];
                let nv = math::gelu_tanh_one(c[h]) * c[2 + h];
                v[rt] = nv;
                let av = if nv < 0.0 { -nv } else { nv };
                if av > amax {
                    amax = av;
                }
            });
            gmm_unroll!(o < 3 => {
                let other = f32::from_bits(shfl_bfly(amax.to_bits(), 4 << o));
                if other > amax {
                    amax = other;
                }
            });
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let mut q = [0i32; RT];
            let mut sum = 0i32;
            gmm_unroll!(rt < RT => {
                q[rt] = quant_one(v[rt], id);
                sum += q[rt];
            });
            gmm_unroll!(o < 3 => {
                sum += shfl_bfly(sum as u32, 4 << o) as i32;
            });
            let t = t0 + h as u32;
            if t < m {
                let dst = out_act.add((t as usize * n_blk_out + blk) * 40);
                if group == 0 {
                    *(dst as *mut f32) = d;
                    *(dst.add(4) as *mut i32) = sum;
                }
                gmm_unroll!(rt < RT => {
                    st_u8(dst.add(8 + rt * 8 + group as usize), q[rt] as u32);
                });
            }
        });
    });
}

// =============================================================================================
// Repacked Q8_0 (`qs` + `scales`) + Split-ActQ8 all-consumer `cp.async` INT8 Tensor-Core GEMM
// =============================================================================================
//
// Layout (ZERO extra VRAM vs raw 34-byte GGUF `Q8_0`):
// * `w_qs`: `[n_out, n_in]` contiguous `i8` (16B-aligned rows, `n_in % 64 == 0`).
// * `w_scales`: `[n_blk / 2, n_out_al, 2]` `f16` (4 B per `(k2, row)`, `n_out_al = (n_out+3)&!3`,
//   so a 128-row K=64 tile is 512 contiguous 16B-aligned bytes -> 1 single `cp.async` per lane).
// * `a_qs`: `[m, n_in]` contiguous `i8` (16B-aligned rows, 20% smaller than 40B `ActQ8`).
// * `a_scales`: `[n_blk / 2, m_al, 2]` `f32` (8 B per `(k2, tok)`, `m_al = (m+3)&!3`,
//   so a 128-token K=64 tile is 1024 contiguous 16B-aligned bytes -> 1 single `cp.async` per lane).
//
// Every warp in the 256-thread (8-warp) CTA is a Tensor-Core consumer (zero dedicated producer
// warps, zero unaligned funnel shifts, zero in-place SMEM conversion). SMEM tiles are
// XOR-swizzled (`c ^ ((r >> 1) & 3)`) for zero bank conflicts on both `cp.async` and `ldmatrix`.

#[inline(always)]
fn udiv(a: usize, b: usize) -> usize {
    a.checked_div(b).unwrap_or(0)
}

#[inline(always)]
fn urem(a: usize, b: usize) -> usize {
    a.checked_rem(b).unwrap_or(0)
}

#[inline(always)]
fn udiv32(a: u32, b: u32) -> u32 {
    a.checked_div(b).unwrap_or(0)
}

#[inline(always)]
fn urem32(a: u32, b: u32) -> u32 {
    a.checked_rem(b).unwrap_or(0)
}

#[inline(always)]
unsafe fn cp_async_cg_16_z(smem_addr: u32, gmem_ptr: *const u8, pred: bool) {
    let src_bytes: u32 = if pred { 16 } else { 0 };
    core::arch::asm!(
        "cp.async.cg.shared.global [{s}], [{g}], 16, {z};",
        s = in(reg32) smem_addr,
        g = in(reg64) gmem_ptr,
        z = in(reg32) src_bytes,
        options(nostack),
    );
}

#[inline(always)]
unsafe fn cp_async_commit() {
    core::arch::asm!("cp.async.commit_group;", options(nostack));
}

#[inline(always)]
unsafe fn cp_async_wait<const N: u32>() {
    core::arch::asm!("cp.async.wait_group {n};", n = const N, options(nostack));
}

#[inline(always)]
fn f16x2_to_f32x2(pair: u32) -> (f32, f32) {
    let (lo, hi): (u32, u32);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "{{ .reg .b16 %a, %b; .reg .f32 %fa, %fb; mov.b32 {{%a, %b}}, {p}; cvt.f32.f16 %fa, %a; cvt.f32.f16 %fb, %b; mov.b32 {lo}, %fa; mov.b32 {hi}, %fb; }}",
            lo = out(reg32) lo, hi = out(reg32) hi, p = in(reg32) pair,
            options(pure, nomem, nostack),
        );
    }
    (f32::from_bits(lo), f32::from_bits(hi))
}

#[inline(always)]
unsafe fn st_cs_v4(p: *mut u8, v: [u32; 4]) {
    core::arch::asm!(
        "st.global.cs.v4.u32 [{p}], {{{x},{y},{z},{w}}};",
        p = in(reg64) p, x = in(reg32) v[0], y = in(reg32) v[1], z = in(reg32) v[2], w = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn sts_u8(addr: u32, v: u32) {
    core::arch::asm!("st.shared.u8 [{a}], {v};", a = in(reg32) addr, v = in(reg32) v, options(nostack));
}

#[inline(always)]
fn mma_s8_zero_i32(a: [u32; 4], b: [u32; 2]) -> [i32; 4] {
    let (d0, d1, d2, d3): (i32, i32, i32, i32);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{0,0,0,0}};",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1],
            options(pure, nomem, nostack),
        );
    }
    [d0, d1, d2, d3]
}

#[inline(always)]
fn mma_s8_magic_raw(a: [u32; 4], b: [u32; 2]) -> [u32; 4] {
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
    [d0, d1, d2, d3]
}

#[inline(always)]
unsafe fn st_cs_f32(p: *mut f32, v: f32) {
    core::arch::asm!("st.global.cs.f32 [{p}], {v};", p = in(reg64) p, v = in(reg32) v.to_bits(), options(nostack));
}

#[inline(always)]
fn rsqrt_f32(x: f32) -> f32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "{{ .reg .f32 %a, %b; mov.b32 %a, {x}; rsqrt.approx.f32 %b, %a; mov.b32 {r}, %b; }}",
            r = out(reg32) r, x = in(reg32) x.to_bits(),
            options(pure, nomem, nostack),
        );
    }
    f32::from_bits(r)
}

#[inline(always)]
unsafe fn warp_amax_f32(mut v: f32) -> f32 {
    let o16 = f32::from_bits(shfl_bfly(v.to_bits(), 16));
    if o16 > v {
        v = o16;
    }
    let o8 = f32::from_bits(shfl_bfly(v.to_bits(), 8));
    if o8 > v {
        v = o8;
    }
    let o4 = f32::from_bits(shfl_bfly(v.to_bits(), 4));
    if o4 > v {
        v = o4;
    }
    let o2 = f32::from_bits(shfl_bfly(v.to_bits(), 2));
    if o2 > v {
        v = o2;
    }
    let o1 = f32::from_bits(shfl_bfly(v.to_bits(), 1));
    if o1 > v {
        v = o1;
    }
    v
}

#[inline(always)]
unsafe fn warp_sum_f32(mut v: f32) -> f32 {
    v += f32::from_bits(shfl_bfly(v.to_bits(), 16));
    v += f32::from_bits(shfl_bfly(v.to_bits(), 8));
    v += f32::from_bits(shfl_bfly(v.to_bits(), 4));
    v += f32::from_bits(shfl_bfly(v.to_bits(), 2));
    v += f32::from_bits(shfl_bfly(v.to_bits(), 1));
    v
}

#[inline(always)]
unsafe fn warp_sum_i32(mut v: i32) -> i32 {
    v = v.wrapping_add(shfl_bfly(v as u32, 16) as i32);
    v = v.wrapping_add(shfl_bfly(v as u32, 8) as i32);
    v = v.wrapping_add(shfl_bfly(v as u32, 4) as i32);
    v = v.wrapping_add(shfl_bfly(v as u32, 2) as i32);
    v = v.wrapping_add(shfl_bfly(v as u32, 1) as i32);
    v
}

/// Repack raw GGUF `Q8_0` (`[n_out, n_in/32] * 34 B`) into `qs_out: [n_out, n_in] i8` and
/// `scales_out: [n_in/64, n_out_al, 2] f16` (`u16`).
/// Launch: `block = 256` (8 warps, 1 warp = 1 block of 32), `grid = (ceil(n_out * nblk / 8), 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_repack_q8_0(
    qs_out: *mut u8,
    scales_out: *mut u16,
    w_raw: *const u8,
    n_in: u32,
    n_out: u32,
    n_out_al: u32,
) {
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = (tid & 31) as usize;
    let nblk = (n_in >> 5) as usize;
    let total_blks = n_out as usize * nblk;
    let bid = _block_idx_x() as usize * 8 + wid as usize;
    if bid >= total_blks {
        return;
    }
    let row = udiv(bid, nblk);
    let kb = urem(bid, nblk);
    let src = w_raw.add(bid * 34);
    if lane == 0 {
        let lo = *src as u16;
        let hi = *src.add(1) as u16;
        let d_bits = lo | (hi << 8);
        let sc_idx = ((kb >> 1) * n_out_al as usize + row) * 2 + (kb & 1);
        *scales_out.add(sc_idx) = d_bits;
    }
    let q_byte = *src.add(2 + lane);
    *qs_out.add(row * n_in as usize + kb * 32 + lane) = q_byte;
}

/// Quantize `x: [m, n_in] f32` into Split-ActQ8 (`a_qs: [m, n_in] i8`,
/// `a_scales: [n_in/64, m_al, 2] f32`).
/// Launch: `block = 256` (8 warps, 1 warp = 1 block of 32), `grid = (ceil(m * nblk / 8), 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_quant_split_q8(
    a_qs: *mut u8,
    a_scales: *mut f32,
    x: *const f32,
    m: u32,
    n_in: u32,
    m_al: u32,
) {
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = (tid & 31) as usize;
    let nblk = (n_in >> 5) as usize;
    let total_blks = m as usize * nblk;
    let bid = _block_idx_x() as usize * 8 + wid as usize;
    if bid >= total_blks {
        return;
    }
    let row = udiv(bid, nblk);
    let kb = urem(bid, nblk);
    let off = row * n_in as usize + kb * 32 + lane;
    let v = *x.add(off);
    let av = if v < 0.0 { -v } else { v };
    let amax = warp_amax_f32(av);
    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let q = quant_one(v, id);
    *a_qs.add(off) = q as u8;
    if lane == 0 {
        let sc_idx = ((kb >> 1) * m_al as usize + row) * 2 + (kb & 1);
        *a_scales.add(sc_idx) = d;
    }
}

/// Fused RMSNorm + Split-ActQ8 quantization (1 CTA = 1 row, 256 threads = 8 warps).
/// Launch: `block = 256`, `grid = (m, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_rms_norm_quant_split_q8(
    a_qs: *mut u8,
    a_scales: *mut f32,
    x: *const f32,
    weight: *const f32,
    eps: f32,
    m: u32,
    n_in: u32,
    m_al: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= m as usize {
        return;
    }
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_rn_smem[32];",
        "mov.u32 {0}, gmm_rn_smem;",
        out(reg32) smem,
    );
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let n = n_in as usize;
    let nblk = n >> 5;
    let xr = x.add(row * n);

    let mut ssq = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = *xr.add(i);
        ssq += v * v;
        i += 256;
    }
    let ws = warp_sum_f32(ssq);
    if lane == 0 {
        sts_u32(smem + (wid * 4) as u32, ws.to_bits());
    }
    _syncthreads();
    if wid == 0 {
        let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
        let tot = warp_sum_f32(v);
        if lane == 0 {
            let inv = rsqrt_f32(tot / (n as f32) + eps);
            sts_u32(smem, inv.to_bits());
        }
    }
    _syncthreads();
    let inv = f32::from_bits(lds_u32(smem));

    let qr = a_qs.add(row * n);
    let mut kb = wid;
    while kb < nblk {
        let idx = kb * 32 + lane;
        let v = (*xr.add(idx)) * inv * (*weight.add(idx));
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *qr.add(idx) = quant_one(v, id) as u8;
        if lane == 0 {
            let sc_idx = ((kb >> 1) * m_al as usize + row) * 2 + (kb & 1);
            *a_scales.add(sc_idx) = d;
        }
        kb += 8;
    }
}

/// Fused `x += add_in` + RMSNorm + Split-ActQ8 quantization (1 CTA = 1 row, 256 threads).
/// Launch: `block = 256`, `grid = (m, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_rms_norm_add_quant_split_q8(
    a_qs: *mut u8,
    a_scales: *mut f32,
    x_io: *mut f32,
    add_in: *const f32,
    weight: *const f32,
    eps: f32,
    m: u32,
    n_in: u32,
    m_al: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= m as usize {
        return;
    }
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_rna_smem[32];",
        "mov.u32 {0}, gmm_rna_smem;",
        out(reg32) smem,
    );
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let n = n_in as usize;
    let nblk = n >> 5;
    let xr = x_io.add(row * n);
    let ar = add_in.add(row * n);

    let mut ssq = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = *xr.add(i) + *ar.add(i);
        *xr.add(i) = v;
        ssq += v * v;
        i += 256;
    }
    let ws = warp_sum_f32(ssq);
    if lane == 0 {
        sts_u32(smem + (wid * 4) as u32, ws.to_bits());
    }
    _syncthreads();
    if wid == 0 {
        let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
        let tot = warp_sum_f32(v);
        if lane == 0 {
            let inv = rsqrt_f32(tot / (n as f32) + eps);
            sts_u32(smem, inv.to_bits());
        }
    }
    _syncthreads();
    let inv = f32::from_bits(lds_u32(smem));

    let qr = a_qs.add(row * n);
    let mut kb = wid;
    while kb < nblk {
        let idx = kb * 32 + lane;
        let v = (*xr.add(idx)) * inv * (*weight.add(idx));
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *qr.add(idx) = quant_one(v, id) as u8;
        if lane == 0 {
            let sc_idx = ((kb >> 1) * m_al as usize + row) * 2 + (kb & 1);
            *a_scales.add(sc_idx) = d;
        }
        kb += 8;
    }
}

/// Fused `post_norm(o)` + `x += o` + `next_norm(x)` + Split-ActQ8 quantization in ONE pass!
/// Replaces `rms_norm_inplace(o, post_w)` + `rms_norm_add_quant_split_q8(x, o, next_w)`.
/// Launch: `block = 256`, `grid = (m, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_post_add_norm_quant_split_q8(
    a_qs: *mut u8,
    a_scales: *mut f32,
    x_io: *mut f32,
    o_in: *const f32,
    post_w: *const f32,
    next_w: *const f32,
    eps: f32,
    m: u32,
    n_in: u32,
    m_al: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= m as usize {
        return;
    }
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_pan_smem[32];",
        "mov.u32 {0}, gmm_pan_smem;",
        out(reg32) smem,
    );
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let n = n_in as usize;
    let nblk = n >> 5;
    let xr = x_io.add(row * n);
    let or = o_in.add(row * n);

    // Pass 1: rms of `o_in`
    let mut ssq_o = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = *or.add(i);
        ssq_o += v * v;
        i += 256;
    }
    let ws = warp_sum_f32(ssq_o);
    if lane == 0 {
        sts_u32(smem + (wid * 4) as u32, ws.to_bits());
    }
    _syncthreads();
    if wid == 0 {
        let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
        let tot = warp_sum_f32(v);
        if lane == 0 {
            let inv = rsqrt_f32(tot / (n as f32) + eps);
            sts_u32(smem, inv.to_bits());
        }
    }
    _syncthreads();
    let inv_o = f32::from_bits(lds_u32(smem));

    // Pass 2: `x += o * inv_o * post_w` + rms of updated `x`
    let mut ssq_x = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = *xr.add(i) + (*or.add(i)) * inv_o * (*post_w.add(i));
        *xr.add(i) = v;
        ssq_x += v * v;
        i += 256;
    }
    let ws2 = warp_sum_f32(ssq_x);
    if lane == 0 {
        sts_u32(smem + (wid * 4) as u32, ws2.to_bits());
    }
    _syncthreads();
    if wid == 0 {
        let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
        let tot = warp_sum_f32(v);
        if lane == 0 {
            let inv = rsqrt_f32(tot / (n as f32) + eps);
            sts_u32(smem, inv.to_bits());
        }
    }
    _syncthreads();
    let inv_x = f32::from_bits(lds_u32(smem));

    // Pass 3: quantize `x * inv_x * next_w` into Split-ActQ8
    let qr = a_qs.add(row * n);
    let mut kb = wid;
    while kb < nblk {
        let idx = kb * 32 + lane;
        let v = (*xr.add(idx)) * inv_x * (*next_w.add(idx));
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *qr.add(idx) = quant_one(v, id) as u8;
        if lane == 0 {
            let sc_idx = ((kb >> 1) * m_al as usize + row) * 2 + (kb & 1);
            *a_scales.add(sc_idx) = d;
        }
        kb += 8;
    }
}

/// Fused `post_norm(o)` + `x += o` + Split-ActQ8 quantization of `x` (without a second norm) in ONE launch!
/// Replaces `rms_norm_inplace(o, post_ffw_norm)` + `add_assign(x, o)` + `quant_split_q8(x)` before PLE.
/// Launch: `block = 256`, `grid = (m, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_post_add_quant_split_q8(
    a_qs: *mut u8,
    a_scales: *mut f32,
    x_io: *mut f32,
    o_in: *const f32,
    post_w: *const f32,
    eps: f32,
    m: u32,
    n_in: u32,
    m_al: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= m as usize {
        return;
    }
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_paq_smem[32];",
        "mov.u32 {0}, gmm_paq_smem;",
        out(reg32) smem,
    );
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let n = n_in as usize;
    let nblk = n >> 5;
    let xr = x_io.add(row * n);
    let or = o_in.add(row * n);

    let mut ssq_o = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = *or.add(i);
        ssq_o += v * v;
        i += 256;
    }
    let ws = warp_sum_f32(ssq_o);
    if lane == 0 {
        sts_u32(smem + (wid * 4) as u32, ws.to_bits());
    }
    _syncthreads();
    if wid == 0 {
        let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
        let tot = warp_sum_f32(v);
        if lane == 0 {
            let inv = rsqrt_f32(tot / (n as f32) + eps);
            sts_u32(smem, inv.to_bits());
        }
    }
    _syncthreads();
    let inv_o = f32::from_bits(lds_u32(smem));

    // Pass 2: update `x += o * inv_o * post_w` AND quantize `x` into Split-ActQ8 in one sweep!
    let qr = a_qs.add(row * n);
    let mut kb = wid;
    while kb < nblk {
        let idx = kb * 32 + lane;
        let v = *xr.add(idx) + (*or.add(idx)) * inv_o * (*post_w.add(idx));
        *xr.add(idx) = v;
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *qr.add(idx) = quant_one(v, id) as u8;
        if lane == 0 {
            let sc_idx = ((kb >> 1) * m_al as usize + row) * 2 + (kb & 1);
            *a_scales.add(sc_idx) = d;
        }
        kb += 8;
    }
}

/// Fused `gelu_tanh(pe) * ple_tok` -> Split-ActQ8 quantization in ONE launch!
/// Replaces `gelu_tanh_inplace(pe)` + `mul_assign(pe, ple_tok)` + `quant_split_q8(pe)` in PLE.
/// Launch: `block = 256` (8 warps, 1 warp = 1 block of 32), `grid = (ceil(m * nblk / 8), 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_gelu_mul_quant_split_q8(
    a_qs: *mut u8,
    a_scales: *mut f32,
    pe: *const f32,
    ple_tok: *const f32,
    m: u32,
    n_in: u32,
    m_al: u32,
) {
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = (tid & 31) as usize;
    let nblk = (n_in >> 5) as usize;
    let total_blks = m as usize * nblk;
    let bid = _block_idx_x() as usize * 8 + wid as usize;
    if bid >= total_blks {
        return;
    }
    let row = udiv(bid, nblk);
    let kb = urem(bid, nblk);
    let off = row * n_in as usize + kb * 32 + lane;
    let v = math::gelu_tanh_one(*pe.add(off)) * (*ple_tok.add(off));
    let av = if v < 0.0 { -v } else { v };
    let amax = warp_amax_f32(av);
    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    *a_qs.add(off) = quant_one(v, id) as u8;
    if lane == 0 {
        let sc_idx = ((kb >> 1) * m_al as usize + row) * 2 + (kb & 1);
        *a_scales.add(sc_idx) = d;
    }
}

/// Fused `post_norm(o)` + `x += o` + optional `out_norm = next_norm(x)` + 40-byte `ActQ8` quantization.
/// Replaces `rms_norm_add` + `scale` + `rms_norm_quantize_q8` (or `rms_norm_inplace` + `rms_norm_add_quantize_q8`).
/// Launch: `block = 256`, `grid = (m, 1, 1)`, `0 B` dynamic smem (`n_in % 32 == 0`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_post_add_norm_quant_q8(
    out_act: *mut u8,
    out_norm: *mut f32,
    x_io: *mut f32,
    o_in: *const f32,
    post_w: *const f32,
    next_w: *const f32,
    eps: f32,
    out_scale: f32,
    m: u32,
    n_in: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= m as usize {
        return;
    }
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_pan_q8_smem[16416];",
        "mov.u32 {0}, gmm_pan_q8_smem;",
        out(reg32) smem,
    );
    let buf_sm = smem + 32;
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let n = n_in as usize;
    let nblk = n >> 5;
    let xr = x_io.add(row * n);
    let or = o_in.add(row * n);

    let has_norm = !out_norm.is_null();
    let nr = if has_norm { out_norm.add(row * n) } else { core::ptr::null_mut() };

    if n <= 4096 {
        // Wave 12A fast path (n_in <= 4096): compact 16 KB SMEM cache — 1 single global read of
        // `o_in`, 1 single global read+write of `x_io`, tiny icache footprint, zero register spill!
        let mut ssq_o = 0.0f32;
        let mut kb = wid;
        while kb < nblk {
            let idx = kb * 32 + lane;
            let v = *or.add(idx);
            sts_u32(buf_sm + (idx * 4) as u32, v.to_bits());
            ssq_o += v * v;
            kb += 8;
        }
        let ws = warp_sum_f32(ssq_o);
        if lane == 0 {
            sts_u32(smem + (wid * 4) as u32, ws.to_bits());
        }
        _syncthreads();
        if wid == 0 {
            let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
            let tot = warp_sum_f32(v);
            if lane == 0 {
                let inv = rsqrt_f32(tot / (n as f32) + eps);
                sts_u32(smem, inv.to_bits());
            }
        }
        _syncthreads();
        let inv_o = f32::from_bits(lds_u32(smem));

        let mut ssq_x = 0.0f32;
        let mut kb = wid;
        while kb < nblk {
            let idx = kb * 32 + lane;
            let ov = f32::from_bits(lds_u32(buf_sm + (idx * 4) as u32));
            let v = (*xr.add(idx) + ov * inv_o * (*post_w.add(idx))) * out_scale;
            *xr.add(idx) = v;
            sts_u32(buf_sm + (idx * 4) as u32, v.to_bits());
            ssq_x += v * v;
            kb += 8;
        }
        let ws2 = warp_sum_f32(ssq_x);
        if lane == 0 {
            sts_u32(smem + (wid * 4) as u32, ws2.to_bits());
        }
        _syncthreads();
        if wid == 0 {
            let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
            let tot = warp_sum_f32(v);
            if lane == 0 {
                let inv = rsqrt_f32(tot / (n as f32) + eps);
                sts_u32(smem, inv.to_bits());
            }
        }
        _syncthreads();
        let inv_x = f32::from_bits(lds_u32(smem));

        let mut kb = wid;
        while kb < nblk {
            let idx = kb * 32 + lane;
            let xv = f32::from_bits(lds_u32(buf_sm + (idx * 4) as u32));
            let v = xv * inv_x * (*next_w.add(idx));
            if has_norm {
                *nr.add(idx) = v;
            }
            let av = if v < 0.0 { -v } else { v };
            let amax = warp_amax_f32(av);
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let qi = quant_one(v, id);
            let sum_q = warp_sum_i32(qi);
            let dst = out_act.add((row * nblk + kb) * 40);
            if lane == 0 {
                *(dst as *mut f32) = d;
                *(dst.add(4) as *mut i32) = sum_q;
            }
            *dst.add(8 + lane) = (qi as i8) as u8;
            kb += 8;
        }
        return;
    }

    // Fallback for n_in > 4096 (e.g. Gemma 4 31B hidden = 5376):
    // Pass 1: rms of `o_in`
    let mut ssq_o = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = *or.add(i);
        ssq_o += v * v;
        i += 256;
    }
    let ws = warp_sum_f32(ssq_o);
    if lane == 0 {
        sts_u32(smem + (wid * 4) as u32, ws.to_bits());
    }
    _syncthreads();
    if wid == 0 {
        let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
        let tot = warp_sum_f32(v);
        if lane == 0 {
            let inv = rsqrt_f32(tot / (n as f32) + eps);
            sts_u32(smem, inv.to_bits());
        }
    }
    _syncthreads();
    let inv_o = f32::from_bits(lds_u32(smem));

    // Pass 2: `x = (x + o * inv_o * post_w) * out_scale` + rms of updated `x`
    let mut ssq_x = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = (*xr.add(i) + (*or.add(i)) * inv_o * (*post_w.add(i))) * out_scale;
        *xr.add(i) = v;
        ssq_x += v * v;
        i += 256;
    }
    let ws2 = warp_sum_f32(ssq_x);
    if lane == 0 {
        sts_u32(smem + (wid * 4) as u32, ws2.to_bits());
    }
    _syncthreads();
    if wid == 0 {
        let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
        let tot = warp_sum_f32(v);
        if lane == 0 {
            let inv = rsqrt_f32(tot / (n as f32) + eps);
            sts_u32(smem, inv.to_bits());
        }
    }
    _syncthreads();
    let inv_x = f32::from_bits(lds_u32(smem));

    // Pass 3: quantize `x * inv_x * next_w` into 40-byte `ActQ8` (matching `quantize_act_q8_f32`).
    let mut kb = wid;
    while kb < nblk {
        let idx = kb * 32 + lane;
        let v = (*xr.add(idx)) * inv_x * (*next_w.add(idx));
        if has_norm {
            *nr.add(idx) = v;
        }
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let qi = quant_one(v, id);
        let sum_q = warp_sum_i32(qi);
        let dst = out_act.add((row * nblk + kb) * 40);
        if lane == 0 {
            *(dst as *mut f32) = d;
            *(dst.add(4) as *mut i32) = sum_q;
        }
        *dst.add(8 + lane) = (qi as i8) as u8;
        kb += 8;
    }
}

/// Fused `post_norm(o)` + `x += o` + 40-byte `ActQ8` quantization of `x` (without a second norm).
/// Replaces `rms_norm_add` + `quantize_act_q8_f32(x)` (or `rms_norm_inplace` + `add_assign` + `quantize_act_q8_f32`) before PLE.
/// Launch: `block = 256`, `grid = (m, 1, 1)`, `0 B` dynamic smem (`n_in % 32 == 0`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_post_add_quant_q8(
    out_act: *mut u8,
    x_io: *mut f32,
    o_in: *const f32,
    post_w: *const f32,
    eps: f32,
    m: u32,
    n_in: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= m as usize {
        return;
    }
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_paq_q8_smem[16416];",
        "mov.u32 {0}, gmm_paq_q8_smem;",
        out(reg32) smem,
    );
    let buf_sm = smem + 32;
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let n = n_in as usize;
    let nblk = n >> 5;
    let xr = x_io.add(row * n);
    let or = o_in.add(row * n);

    if n <= 4096 {
        let mut ssq_o = 0.0f32;
        let mut kb = wid;
        while kb < nblk {
            let idx = kb * 32 + lane;
            let v = *or.add(idx);
            sts_u32(buf_sm + (idx * 4) as u32, v.to_bits());
            ssq_o += v * v;
            kb += 8;
        }
        let ws = warp_sum_f32(ssq_o);
        if lane == 0 {
            sts_u32(smem + (wid * 4) as u32, ws.to_bits());
        }
        _syncthreads();
        if wid == 0 {
            let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
            let tot = warp_sum_f32(v);
            if lane == 0 {
                let inv = rsqrt_f32(tot / (n as f32) + eps);
                sts_u32(smem, inv.to_bits());
            }
        }
        _syncthreads();
        let inv_o = f32::from_bits(lds_u32(smem));

        let mut kb = wid;
        while kb < nblk {
            let idx = kb * 32 + lane;
            let ov = f32::from_bits(lds_u32(buf_sm + (idx * 4) as u32));
            let v = *xr.add(idx) + ov * inv_o * (*post_w.add(idx));
            *xr.add(idx) = v;
            let av = if v < 0.0 { -v } else { v };
            let amax = warp_amax_f32(av);
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let qi = quant_one(v, id);
            let sum_q = warp_sum_i32(qi);
            let dst = out_act.add((row * nblk + kb) * 40);
            if lane == 0 {
                *(dst as *mut f32) = d;
                *(dst.add(4) as *mut i32) = sum_q;
            }
            *dst.add(8 + lane) = (qi as i8) as u8;
            kb += 8;
        }
        return;
    }

    let mut ssq_o = 0.0f32;
    let mut i = tid;
    while i < n {
        let v = *or.add(i);
        ssq_o += v * v;
        i += 256;
    }
    let ws = warp_sum_f32(ssq_o);
    if lane == 0 {
        sts_u32(smem + (wid * 4) as u32, ws.to_bits());
    }
    _syncthreads();
    if wid == 0 {
        let v = if lane < 8 { f32::from_bits(lds_u32(smem + (lane * 4) as u32)) } else { 0.0 };
        let tot = warp_sum_f32(v);
        if lane == 0 {
            let inv = rsqrt_f32(tot / (n as f32) + eps);
            sts_u32(smem, inv.to_bits());
        }
    }
    _syncthreads();
    let inv_o = f32::from_bits(lds_u32(smem));

    // Pass 2: update `x += o * inv_o * post_w` AND quantize `x` into 40-byte `ActQ8`.
    let mut kb = wid;
    while kb < nblk {
        let idx = kb * 32 + lane;
        let v = *xr.add(idx) + (*or.add(idx)) * inv_o * (*post_w.add(idx));
        *xr.add(idx) = v;
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let qi = quant_one(v, id);
        let sum_q = warp_sum_i32(qi);
        let dst = out_act.add((row * nblk + kb) * 40);
        if lane == 0 {
            *(dst as *mut f32) = d;
            *(dst.add(4) as *mut i32) = sum_q;
        }
        *dst.add(8 + lane) = (qi as i8) as u8;
        kb += 8;
    }
}

/// Fused `gelu_tanh(pe) * ple_tok` -> 40-byte `ActQ8` quantization in ONE launch!
/// Replaces `gelu_tanh_inplace(pe)` + `mul_assign(pe, ple_tok)` + `quantize_act_q8_f32(pe)` in PLE.
/// Launch: `block = 256` (8 warps = 8 blocks/CTA), `grid = (ceil(n_blocks / 8), 1, 1)`, `0 B` smem.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_gelu_mul_quant_q8(
    out_act: *mut u8,
    pe: *const f32,
    ple_tok: *const f32,
    n_blocks: u32,
) {
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = (tid & 31) as usize;
    let blk = _block_idx_x() as u32 * 8 + wid;
    if blk >= n_blocks {
        return;
    }
    let idx = blk as usize * 32 + lane;
    let v = math::gelu_tanh_one(*pe.add(idx)) * (*ple_tok.add(idx));
    let av = if v < 0.0 { -v } else { v };
    let amax = warp_amax_f32(av);
    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let qi = quant_one(v, id);
    let sum_q = warp_sum_i32(qi);
    let dst = out_act.add(blk as usize * 40);
    if lane == 0 {
        *(dst as *mut f32) = d;
        *(dst.add(4) as *mut i32) = sum_q;
    }
    *dst.add(8 + lane) = (qi as i8) as u8;
}

/// Stage layout for `128 x 64 x 64` all-consumer repacked GEMM (2 CTAs/SM with 3 stages = 39 KB!):
/// `[A_qs: 8192 B][B_qs: 4096 B][A_sc: 512 B][B_sc: 512 B]` = `13,312 B` per stage.
const RP64_STAGE_BYTES: u32 = 13_312;
const RP64_A_OFF: u32 = 0;
const RP64_B_OFF: u32 = 8192;
const RP64_ASC_OFF: u32 = 12_288;
const RP64_BSC_OFF: u32 = 12_800;

/// Compute 2D L2-swizzled `(tile_n, tile_m)` CTA coordinates (8-row M-groups).
#[inline(always)]
unsafe fn swizzle_2d() -> (u32, u32) {
    let grid_n = _grid_dim_x() as u32;
    let grid_m = _grid_dim_y() as u32;
    let linear = _block_idx_y() as u32 * grid_n + _block_idx_x() as u32;
    const GRP_M: u32 = 8;
    let ctas_per_grp = GRP_M * grid_n;
    let grp_id = udiv32(linear, ctas_per_grp);
    let in_grp = urem32(linear, ctas_per_grp);
    let first_m = grp_id * GRP_M;
    let cur_gm = if first_m + GRP_M <= grid_m { GRP_M } else { grid_m - first_m };
    let tile_m = first_m + urem32(in_grp, cur_gm);
    let tile_n = udiv32(in_grp, cur_gm);
    (tile_n, tile_m)
}

/// `128 x 64 x 64` all-consumer `cp.async.cg` repacked GEMM: 256 threads (WM=2, WN=4, RT=4, NT=2
/// -> 0B spill at 2 CTAs/SM!), 3 stages (39 KB SMEM -> 2 CTAs/SM = 78 KB!), 1 `_syncthreads()`/stage!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemma_mm_repacked_128x64_body<const GATED: bool, const USE_I2F: bool>(
    y_f32: *mut f32,
    out_qs: *mut u8,
    out_scales: *mut f32,
    w_qs: *const u8,
    w_scales: *const u16,
    a_qs: *const u8,
    a_scales: *const f32,
    m: u32,
    n_in: u32,
    n_out: u32,
    n_out_al: u32,
    m_al: u32,
) {
    const ST: usize = 3;
    let sbase: u32;
    core::arch::asm!("mov.u32 {0}, tllm_w8t_smem;", out(reg32) sbase);

    let (tile_n, tile_m) = swizzle_2d();
    let tok_base = tile_n * 64;
    let row_base = tile_m * 128;
    let fbase = (tile_m as usize) * 64;
    let inter = n_out as usize;
    let phys_rows = if GATED { 2 * inter } else { n_out as usize };

    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let ns = (n_in >> 6) as usize;
    let n_in_us = n_in as usize;
    let n_out_al_us = n_out_al as usize;
    let m_al_us = m_al as usize;

    let phys = |r: usize| -> usize {
        if GATED {
            fbase + (r >> 4) * 8 + (r & 7) + ((r >> 3) & 1) * inter
        } else {
            row_base as usize + r
        }
    };

    let ar0 = tid >> 2;
    let ac0 = tid & 3;
    let ar1 = (tid + 256) >> 2;
    let ac1 = (tid + 256) & 3;
    let a_smem0 = RP64_A_OFF + (ar0 * 64 + ((ac0 ^ ((ar0 >> 1) & 3)) * 16)) as u32;
    let a_smem1 = RP64_A_OFF + (ar1 * 64 + ((ac1 ^ ((ar1 >> 1) & 3)) * 16)) as u32;
    let gr0 = phys(ar0);
    let gr1 = phys(ar1);
    let ok_a0 = if GATED { fbase + (ar0 >> 4) * 8 + (ar0 & 7) < inter } else { gr0 < phys_rows };
    let ok_a1 = if GATED { fbase + (ar1 >> 4) * 8 + (ar1 & 7) < inter } else { gr1 < phys_rows };
    let a_gbase0 = if ok_a0 { gr0 * n_in_us + ac0 * 16 } else { 0 };
    let a_gbase1 = if ok_a1 { gr1 * n_in_us + ac1 * 16 } else { 0 };

    let b_smem = RP64_B_OFF + (ar0 * 64 + ((ac0 ^ ((ar0 >> 1) & 3)) * 16)) as u32;
    let gt0 = tok_base as usize + ar0;
    let ok_b = gt0 < m as usize;
    let b_gbase = if ok_b { gt0 * n_in_us + ac0 * 16 } else { 0 };

    let do_asc = tid < 32;
    let asc_r4 = tid * 4;
    let asc_gr4 = phys(asc_r4);
    let ok_asc = do_asc && if GATED { fbase + (asc_r4 >> 4) * 8 + (asc_r4 & 7) < inter } else { asc_gr4 < n_out_al_us };
    let asc_smem = RP64_ASC_OFF + (tid * 16) as u32;

    let do_bsc = tid >= 32 && tid < 64;
    let bsc_u = tid.wrapping_sub(32);
    let bsc_gt2 = tok_base as usize + bsc_u * 2;
    let ok_bsc = do_bsc && bsc_gt2 < m_al_us;
    let bsc_smem = RP64_BSC_OFF + (bsc_u * 16) as u32;

    let group = lane >> 2;
    let tig = lane & 3;
    let wm = wid & 1;
    let wn = wid >> 1;
    let row0 = wm * 64;
    let tok0 = wn * 16;

    let swiz_lane = (lane & 7) >> 1;
    let a_row_l = row0 + (lane & 7) + ((lane >> 3) & 1) * 8;
    let a_off_k0 = (a_row_l * 64 + (((lane >> 4) ^ swiz_lane) * 16)) as u32;
    let a_off_k1 = (a_row_l * 64 + ((((lane >> 4) + 2) ^ swiz_lane) * 16)) as u32;

    let b_tok_l = tok0 + (lane & 7) + (lane >> 4) * 8;
    let b_off_k0 = (b_tok_l * 64 + ((((lane >> 3) & 1) ^ swiz_lane) * 16)) as u32;
    let b_off_k1 = (b_tok_l * 64 + (((((lane >> 3) & 1) + 2) ^ swiz_lane) * 16)) as u32;

    let asc_lane = RP64_ASC_OFF + ((row0 + group) * 4) as u32;
    let bsc_lane = RP64_BSC_OFF + ((tok0 + tig * 2) * 8) as u32;

    let mut acc = [[[0.0f32; 4]; 2]; 4];

    macro_rules! issue_s {
        ($s:expr, $slot:expr) => {{
            let s: usize = $s;
            let st = sbase + ($slot as u32) * RP64_STAGE_BYTES;
            let k_off = s * 64;
            cp_async_cg_16_z(st + a_smem0, w_qs.add(a_gbase0 + k_off), ok_a0);
            cp_async_cg_16_z(st + a_smem1, w_qs.add(a_gbase1 + k_off), ok_a1);
            cp_async_cg_16_z(st + b_smem, a_qs.add(b_gbase + k_off), ok_b);
            if do_asc {
                let p = if ok_asc {
                    (w_scales as *const u8).add((s * n_out_al_us + asc_gr4) * 4)
                } else {
                    w_scales as *const u8
                };
                cp_async_cg_16_z(st + asc_smem, p, ok_asc);
            } else if do_bsc {
                let p = if ok_bsc {
                    (a_scales as *const u8).add((s * m_al_us + bsc_gt2) * 8)
                } else {
                    a_scales as *const u8
                };
                cp_async_cg_16_z(st + bsc_smem, p, ok_bsc);
            }
            cp_async_commit();
        }};
    }
    let pre = if ns < ST - 1 { ns } else { ST - 1 };
    let mut p = 0usize;
    while p < pre {
        issue_s!(p, p);
        p += 1;
    }
    let mut s = 0usize;
    while s < ns {
        if s + ST - 1 < ns {
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        _syncthreads();
        if s + ST - 1 < ns {
            let next_s = s + ST - 1;
            issue_s!(next_s, next_s % ST);
        }
        let st = sbase + ((s % ST) as u32) * RP64_STAGE_BYTES;
        let abase = st + RP64_A_OFF;
        let bbase = st + RP64_B_OFF;
        let mut asc_lo = [0u32; 4];
        let mut asc_hi = [0u32; 4];
        gmm_unroll!(rt < 4 => {
            asc_lo[rt] = lds_u32(st + asc_lane + (rt * 64) as u32);
            asc_hi[rt] = lds_u32(st + asc_lane + (rt * 64 + 32) as u32);
        });
        let v0 = lds_v4(st + bsc_lane);
        let v1 = lds_v4(st + bsc_lane + 64);
        gmm_unroll!(kk < 2 => {
            let a_off = if kk == 0 { a_off_k0 } else { a_off_k1 };
            let b_off = if kk == 0 { b_off_k0 } else { b_off_k1 };
            let r = ldsm_x4(bbase + b_off);
            let b: [[u32; 2]; 2] = [[r[0], r[1]], [r[2], r[3]]];
            let sx: [[f32; 2]; 2] = if kk == 0 {
                [[f32::from_bits(v0[0]), f32::from_bits(v0[2])], [f32::from_bits(v1[0]), f32::from_bits(v1[2])]]
            } else {
                [[f32::from_bits(v0[1]), f32::from_bits(v0[3])], [f32::from_bits(v1[1]), f32::from_bits(v1[3])]]
            };
            gmm_unroll!(rt < 4 => {
                let a = ldsm_x4(abase + a_off + (rt * 1024) as u32);
                let (lo0, lo1) = f16x2_to_f32x2(asc_lo[rt]);
                let (hi0, hi1) = f16x2_to_f32x2(asc_hi[rt]);
                let sw0 = if kk == 0 { lo0 } else { lo1 };
                let sw1 = if kk == 0 { hi0 } else { hi1 };
                if USE_I2F {
                    let d0 = mma_s8_zero_i32(a, b[0]);
                    let d1 = mma_s8_zero_i32(a, b[1]);
                    let d = [d0, d1];
                    gmm_unroll!(nt < 2 => {
                        let c = &mut acc[rt][nt];
                        c[0] += (d[nt][0] as f32) * (sw0 * sx[nt][0]);
                        c[1] += (d[nt][1] as f32) * (sw0 * sx[nt][1]);
                        c[2] += (d[nt][2] as f32) * (sw1 * sx[nt][0]);
                        c[3] += (d[nt][3] as f32) * (sw1 * sx[nt][1]);
                    });
                } else {
                    let d0 = mma_s8_magic_raw(a, b[0]);
                    let d1 = mma_s8_magic_raw(a, b[1]);
                    let d = [d0, d1];
                    gmm_unroll!(nt < 2 => {
                        let c = &mut acc[rt][nt];
                        c[0] += (f32::from_bits(d[nt][0]) - MAGIC_F) * (sw0 * sx[nt][0]);
                        c[1] += (f32::from_bits(d[nt][1]) - MAGIC_F) * (sw0 * sx[nt][1]);
                        c[2] += (f32::from_bits(d[nt][2]) - MAGIC_F) * (sw1 * sx[nt][0]);
                        c[3] += (f32::from_bits(d[nt][3]) - MAGIC_F) * (sw1 * sx[nt][1]);
                    });
                }
            });
        });
        s += 1;
    }

    if GATED {
        // Coalesced GeGLU epilogue via SMEM (reusing `sbase`: 64 tokens x 64 features = 4096 B).
        _syncthreads();
        let fw = fbase + wm * 32;
        let blk = fw >> 5;
        let sc_base = (blk >> 1) * m_al_us;
        let sc_bit = blk & 1;
        if fw < inter {
            gmm_unroll!(nt < 2 => {
                let tl0 = tok0 + nt * 8 + tig * 2;
                let t0 = tok_base + tl0 as u32;
                gmm_unroll!(h < 2 => {
                    let mut v = [0.0f32; 4];
                    let mut amax = 0.0f32;
                    gmm_unroll!(rt < 4 => {
                        let c = acc[rt][nt];
                        let nv = math::gelu_tanh_one(c[h]) * c[2 + h];
                        v[rt] = nv;
                        let av = if nv < 0.0 { -nv } else { nv };
                        if av > amax { amax = av; }
                    });
                    gmm_unroll!(o < 3 => {
                        let other = f32::from_bits(shfl_bfly(amax.to_bits(), 4 << o));
                        if other > amax { amax = other; }
                    });
                    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    let t = t0 + h as u32;
                    if group == 0 && t < m {
                        *out_scales.add((sc_base + t as usize) * 2 + sc_bit) = d;
                    }
                    let sm_row = sbase + ((tl0 + h) * 64 + wm * 32 + group) as u32;
                    gmm_unroll!(rt < 4 => {
                        sts_u8(sm_row + (rt * 8) as u32, quant_one(v[rt], id) as u32);
                    });
                });
            });
        }
        _syncthreads();
        // 64 tokens x 64 B = 256 x 16B = ONE coalesced `st.global.cs.v4.u32` per thread!
        let tl = tid >> 2;
        let c = tid & 3;
        let t = tok_base as usize + tl;
        let col = fbase + c * 16;
        if t < m as usize && col < inter {
            let v = lds_v4(sbase + (tl * 64 + c * 16) as u32);
            st_cs_v4(out_qs.add(t * inter + col), v);
        }
    } else {
        let n_out_us = n_out as usize;
        gmm_unroll!(rt < 4 => {
            let r_lo = row_base + (row0 + rt * 16 + group) as u32;
            gmm_unroll!(nt < 2 => {
                let t0 = tok_base + (tok0 + nt * 8 + tig * 2) as u32;
                let v = acc[rt][nt];
                if t0 < m {
                    let yp = y_f32.add(t0 as usize * n_out_us);
                    if r_lo < n_out { st_cs_f32(yp.add(r_lo as usize), v[0]); }
                    if r_lo + 8 < n_out { st_cs_f32(yp.add(r_lo as usize + 8), v[2]); }
                }
                if t0 + 1 < m {
                    let yp = y_f32.add((t0 + 1) as usize * n_out_us);
                    if r_lo < n_out { st_cs_f32(yp.add(r_lo as usize), v[1]); }
                    if r_lo + 8 < n_out { st_cs_f32(yp.add(r_lo as usize + 8), v[3]); }
                }
            });
        });
    }
}

/// 3-stage `128 x 64` `cp.async.cg` repacked Q8_0 prefill GEMM (2 CTAs/SM, 39 KB smem, 1 barrier/stage, I2F).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_mm_repacked_128x64(
    y: *mut f32,
    w_qs: *const u8,
    w_scales: *const u16,
    a_qs: *const u8,
    a_scales: *const f32,
    m: u32,
    n_in: u32,
    n_out: u32,
    n_out_al: u32,
    m_al: u32,
) {
    gemma_mm_repacked_128x64_body::<false, true>(
        y,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        w_qs,
        w_scales,
        a_qs,
        a_scales,
        m,
        n_in,
        n_out,
        n_out_al,
        m_al,
    );
}

/// 3-stage `128 x 64` `cp.async.cg` repacked fused GeGLU + Split-ActQ8 GEMM (2 CTAs/SM, 39 KB smem, I2F).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_mm_repacked_gated_128x64(
    out_qs: *mut u8,
    out_scales: *mut f32,
    w_qs: *const u8,
    w_scales: *const u16,
    a_qs: *const u8,
    a_scales: *const f32,
    m: u32,
    n_in: u32,
    inter: u32,
    n_out_al: u32,
    m_al: u32,
) {
    gemma_mm_repacked_128x64_body::<true, true>(
        core::ptr::null_mut(),
        out_qs,
        out_scales,
        w_qs,
        w_scales,
        a_qs,
        a_scales,
        m,
        n_in,
        inter,
        n_out_al,
        m_al,
    );
}

// =============================================================================================
// Decode GEMV (`m = 1..8`) and Split-K GEMM (`m = 9..64`) directly on `RepackedQ8`
// (allows dropping raw 34-byte GGUF `Q8_0` weights -> ZERO extra VRAM!).
// =============================================================================================

#[inline(always)]
unsafe fn ldg_v2(p: *const u8) -> [u32; 2] {
    let (a, b): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.u32 {{{a},{b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, p = in(reg64) p,
        options(readonly, nostack),
    );
    [a, b]
}

#[inline(always)]
unsafe fn ldg_u16(p: *const u16) -> u32 {
    let r: u32;
    core::arch::asm!("ld.global.nc.u16 {r}, [{p}];", r = out(reg32) r, p = in(reg64) p, options(readonly, nostack));
    r
}

#[inline(always)]
unsafe fn dp4a_s8(a: u32, b: u32, c: i32) -> i32 {
    let d: i32;
    core::arch::asm!(
        "dp4a.s32.s32 {d}, {a}, {b}, {c};",
        d = out(reg32) d, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c,
        options(pure, nomem, nostack),
    );
    d
}

/// Coalesced zero-SMEM `dp4a` GEMV on `RepackedQ8` (`1 <= m <= M`).
/// Launch: `block = 256` (8 warps, 1 row/warp), `grid = (ceil(n_out / 8), 1, 1)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemma_gemv_repacked_body<const M: usize>(
    y: *mut f32,
    w_qs: *const u8,
    w_scales: *const u16,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    n_out_al: u32,
) {
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let row = _block_idx_x() as usize * 8 + wid;
    if row >= n_out as usize {
        return;
    }
    let nblk = (n_in >> 5) as usize;
    let act_stride = nblk * 40;
    let w_row = w_qs.add(row * n_in as usize);
    let n_out_al_us = n_out_al as usize;
    let mut acc = [0.0f32; M];
    if M == 1 {
        // Wave 11C: 4 lanes per Q8_0 block (8 blocks/warp-iter) at M=1 — 256B coalesced weight
        // reads, 4x fewer strided `w_scales` sectors, and 0% idle lanes on K=256 and K=2560.
        let blk_lane = lane >> 2;
        let t = lane & 3;
        let mut kb = blk_lane;
        while kb < nblk {
            let w = ldg_v2(w_row.add(kb * 32 + t * 8));
            let sc_idx = ((kb >> 1) * n_out_al_us + row) * 2 + (kb & 1);
            let d_w = f16_bits_to_f32(ldg_u16(w_scales.add(sc_idx)));
            let xp = x_act.add(kb * 40);
            let d_x = f32::from_bits(ldg_u32(xp));
            let xv = ldg_v2(xp.add(8 + t * 8));
            let dot = dp4a_s8(w[1], xv[1], dp4a_s8(w[0], xv[0], 0));
            acc[0] += (dot as f32) * (d_w * d_x);
            kb += 8;
        }
    } else {
        // For M >= 2, keep 1 lane per Q8_0 block so w0/w1 stay in registers across all M rows.
        let mut kb = lane;
        while kb < nblk {
            let w0 = ldg_v4(w_row.add(kb * 32));
            let w1 = ldg_v4(w_row.add(kb * 32 + 16));
            let sc_idx = ((kb >> 1) * n_out_al_us + row) * 2 + (kb & 1);
            let d_w = f16_bits_to_f32(ldg_u16(w_scales.add(sc_idx)));
            gmm_unroll!(r < M => {
                if (r as u32) < m {
                    let xp = x_act.add(r * act_stride + kb * 40);
                    let d_x = f32::from_bits(ldg_u32(xp));
                    let x0 = ldg_v2(xp.add(8));
                    let x1 = ldg_v2(xp.add(16));
                    let x2 = ldg_v2(xp.add(24));
                    let x3 = ldg_v2(xp.add(32));
                    let mut dot = 0i32;
                    dot = dp4a_s8(w0[0], x0[0], dot);
                    dot = dp4a_s8(w0[1], x0[1], dot);
                    dot = dp4a_s8(w0[2], x1[0], dot);
                    dot = dp4a_s8(w0[3], x1[1], dot);
                    dot = dp4a_s8(w1[0], x2[0], dot);
                    dot = dp4a_s8(w1[1], x2[1], dot);
                    dot = dp4a_s8(w1[2], x3[0], dot);
                    dot = dp4a_s8(w1[3], x3[1], dot);
                    acc[r] += (dot as f32) * (d_w * d_x);
                }
            });
            kb += 32;
        }
    }
    let n_out_us = n_out as usize;
    gmm_unroll!(r < M => {
        if (r as u32) < m {
            let sum = warp_sum_f32(acc[r]);
            if lane == 0 {
                *y.add(r * n_out_us + row) = sum;
            }
        }
    });
}

macro_rules! gemv_rp_entry {
    ($name:ident, $m:literal) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w_qs: *const u8,
            w_scales: *const u16,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
            n_out_al: u32,
        ) {
            gemma_gemv_repacked_body::<$m>(y, w_qs, w_scales, x_act, m, n_in, n_out, n_out_al);
        }
    };
}

gemv_rp_entry!(gemma_gemv_repacked_m1, 1);
gemv_rp_entry!(gemma_gemv_repacked_m2, 2);
gemv_rp_entry!(gemma_gemv_repacked_m4, 4);
gemv_rp_entry!(gemma_gemv_repacked_m8, 8);

/// 2-row-per-warp `m = 1` coalesced `dp4a` GEMV on `RepackedQ8` (halves `x_act` loads and doubles
/// ILP while keeping `grid = ceil(n_out / 16)` >= 160 CTAs on `n_out >= 2560`).
/// Launch: `block = 256` (8 warps, 16 rows/CTA), `grid = (ceil(n_out / 16), 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_gemv_repacked_m1_r2(
    y: *mut f32,
    w_qs: *const u8,
    w_scales: *const u16,
    x_act: *const u8,
    n_in: u32,
    n_out: u32,
    n_out_al: u32,
) {
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let r0 = _block_idx_x() as usize * 16 + wid * 2;
    if r0 >= n_out as usize {
        return;
    }
    let r1 = r0 + 1;
    let has_r1 = r1 < n_out as usize;
    let nblk = (n_in >> 5) as usize;
    let n_in_us = n_in as usize;
    let n_out_al_us = n_out_al as usize;
    let w_row0 = w_qs.add(r0 * n_in_us);
    let w_row1 = if has_r1 { w_qs.add(r1 * n_in_us) } else { w_row0 };
    let blk_lane = lane >> 2;
    let t = lane & 3;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut kb = blk_lane;
    while kb < nblk {
        let xp = x_act.add(kb * 40);
        let d_x = f32::from_bits(ldg_u32(xp));
        let xv = ldg_v2(xp.add(8 + t * 8));
        let sc_base = (kb >> 1) * n_out_al_us;
        let k_off = kb * 32 + t * 8;
        let w0 = ldg_v2(w_row0.add(k_off));
        let dw0 = f16_bits_to_f32(ldg_u16(w_scales.add((sc_base + r0) * 2 + (kb & 1))));
        let dot0 = dp4a_s8(w0[1], xv[1], dp4a_s8(w0[0], xv[0], 0));
        acc0 += (dot0 as f32) * (dw0 * d_x);
        if has_r1 {
            let w1 = ldg_v2(w_row1.add(k_off));
            let dw1 = f16_bits_to_f32(ldg_u16(w_scales.add((sc_base + r1) * 2 + (kb & 1))));
            let dot1 = dp4a_s8(w1[1], xv[1], dp4a_s8(w1[0], xv[0], 0));
            acc1 += (dot1 as f32) * (dw1 * d_x);
        }
        kb += 8;
    }
    let s0 = warp_sum_f32(acc0);
    let s1 = warp_sum_f32(acc1);
    if lane == 0 {
        *y.add(r0) = s0;
        if has_r1 {
            *y.add(r1) = s1;
        }
    }
}

/// Fused `m = 1` GeGLU + 40-byte `ActQ8` `gate_up` GEMV on `RepackedQ8` (`[gate; up]` rows).
/// Eliminates the `[2 * inter]` f32 round-trip and separate `gated_mlp_split_quant_q8` launch.
/// Uses `block = 512` (16 warps = 3 CTAs/SM = 100% occupancy on Ampere/Ada) with 1 sequential
/// DRAM row stream per warp at a time (16 consecutive `gate` rows, then 16 consecutive `up` rows).
/// Launch: `block = 512` (16 warps, 2 passes = 32 features = 1 ActQ8 block/CTA), `grid = (inter / 32, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_gemv_repacked_gated_m1(
    out_act: *mut u8,
    w_qs: *const u8,
    w_scales: *const u16,
    x_act: *const u8,
    n_in: u32,
    inter: u32,
    n_out_al: u32,
) {
    let blk = _block_idx_x() as usize;
    let fbase = blk * 32;
    let inter_us = inter as usize;
    if fbase >= inter_us {
        return;
    }
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_gated_m1_smem[128];",
        "mov.u32 {0}, gmm_gated_m1_smem;",
        out(reg32) smem,
    );
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let nblk = (n_in >> 5) as usize;
    let n_in_us = n_in as usize;
    let n_out_al_us = n_out_al as usize;
    let blk_lane = lane >> 2;
    let t = lane & 3;
    let mut pass = 0usize;
    while pass < 2 {
        let feat = pass * 16 + wid;
        let rg = fbase + feat;
        let ru = inter_us + rg;
        let wg_row = w_qs.add(rg * n_in_us);
        let mut acc_g = 0.0f32;
        let mut kb = blk_lane;
        while kb < nblk {
            let w = ldg_v2(wg_row.add(kb * 32 + t * 8));
            let sc_idx = ((kb >> 1) * n_out_al_us + rg) * 2 + (kb & 1);
            let d_w = f16_bits_to_f32(ldg_u16(w_scales.add(sc_idx)));
            let xp = x_act.add(kb * 40);
            let d_x = f32::from_bits(ldg_u32(xp));
            let xv = ldg_v2(xp.add(8 + t * 8));
            let dot = dp4a_s8(w[1], xv[1], dp4a_s8(w[0], xv[0], 0));
            acc_g += (dot as f32) * (d_w * d_x);
            kb += 8;
        }
        let sg = warp_sum_f32(acc_g);
        let wu_row = w_qs.add(ru * n_in_us);
        let mut acc_u = 0.0f32;
        kb = blk_lane;
        while kb < nblk {
            let w = ldg_v2(wu_row.add(kb * 32 + t * 8));
            let sc_idx = ((kb >> 1) * n_out_al_us + ru) * 2 + (kb & 1);
            let d_w = f16_bits_to_f32(ldg_u16(w_scales.add(sc_idx)));
            let xp = x_act.add(kb * 40);
            let d_x = f32::from_bits(ldg_u32(xp));
            let xv = ldg_v2(xp.add(8 + t * 8));
            let dot = dp4a_s8(w[1], xv[1], dp4a_s8(w[0], xv[0], 0));
            acc_u += (dot as f32) * (d_w * d_x);
            kb += 8;
        }
        let su = warp_sum_f32(acc_u);
        if lane == 0 {
            let v = math::gelu_tanh_one(sg) * su;
            sts_u32(smem + (feat * 4) as u32, v.to_bits());
        }
        pass += 1;
    }
    _syncthreads();
    if wid == 0 {
        let v = f32::from_bits(lds_u32(smem + (lane * 4) as u32));
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let qi = quant_one(v, id);
        let sum_q = warp_sum_i32(qi);
        let dst = out_act.add(blk * 40);
        if lane == 0 {
            *(dst as *mut f32) = d;
            *(dst.add(4) as *mut i32) = sum_q;
        }
        *dst.add(8 + lane) = (qi as i8) as u8;
    }
}

/// Fused `m = 1` PLE `inp_gate` GEMV + `gelu_tanh` + `* ple_tok` on `RepackedQ8` (`block = 64` ->
/// `grid = ceil(n_ple / 2)` = 128 CTAs for `n_ple = 256`, filling all SMs on A5000 & RTX 4090!).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_ple_gate_mul_m1(
    pe: *mut f32,
    w_qs: *const u8,
    w_scales: *const u16,
    x_act: *const u8,
    ple_tok: *const f32,
    n_in: u32,
    n_out: u32,
    n_out_al: u32,
) {
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let row = _block_idx_x() as usize * 2 + wid;
    if row >= n_out as usize {
        return;
    }
    let nblk = (n_in >> 5) as usize;
    let w_row = w_qs.add(row * n_in as usize);
    let n_out_al_us = n_out_al as usize;
    let blk_lane = lane >> 2;
    let t = lane & 3;
    let mut acc = 0.0f32;
    let mut kb = blk_lane;
    while kb < nblk {
        let w = ldg_v2(w_row.add(kb * 32 + t * 8));
        let sc_idx = ((kb >> 1) * n_out_al_us + row) * 2 + (kb & 1);
        let d_w = f16_bits_to_f32(ldg_u16(w_scales.add(sc_idx)));
        let xp = x_act.add(kb * 40);
        let d_x = f32::from_bits(ldg_u32(xp));
        let xv = ldg_v2(xp.add(8 + t * 8));
        let dot = dp4a_s8(w[1], xv[1], dp4a_s8(w[0], xv[0], 0));
        acc += (dot as f32) * (d_w * d_x);
        kb += 8;
    }
    let sum = warp_sum_f32(acc);
    if lane == 0 {
        *pe.add(row) = math::gelu_tanh_one(sum) * (*ple_tok.add(row));
    }
}

/// Fused `m = 1` PLE `pe[0..n_in]` SMEM `ActQ8` quantization + 1-row/warp `RepackedQ8` `ple_proj`
/// GEMV (`n_in % 32 == 0 && n_in <= 1024`). Eliminates the separate `gelu_mul_quant_q8` launch
/// AND global `x_act` round-trip!
/// Launch: `block = 256` (8 warps = 8 rows/CTA), `grid = (ceil(n_out / 8), 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_ple_proj_m1(
    y: *mut f32,
    w_qs: *const u8,
    w_scales: *const u16,
    pe: *const f32,
    n_in: u32,
    n_out: u32,
    n_out_al: u32,
) {
    let smem: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_ple_p_smem[1152];",
        "mov.u32 {0}, gmm_ple_p_smem;",
        out(reg32) smem,
    );
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let n_in_us = n_in as usize;
    let nblk = n_in_us >> 5;

    // Step 1: quantize `pe[0..n_in]` into SMEM (`q: [0..1024)`, `d: [1024..1152)`).
    let mut kb = wid;
    while kb < nblk {
        let idx = kb * 32 + lane;
        let v = *pe.add(idx);
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let qi = quant_one(v, id);
        sts_u8(smem + idx as u32, ((qi as i8) as u8) as u32);
        if lane == 0 {
            sts_u32(smem + 1024 + (kb * 4) as u32, d.to_bits());
        }
        kb += 8;
    }
    _syncthreads();

    // Step 2: 1 output row per warp (8 rows/CTA -> 320 CTAs for hidden=2560, full SM occupancy)
    // reading quantized `pe` straight from SMEM.
    let row = _block_idx_x() as usize * 8 + wid;
    if row >= n_out as usize {
        return;
    }
    let n_out_al_us = n_out_al as usize;
    let blk_lane = lane >> 2;
    let t = lane & 3;
    let w_row = w_qs.add(row * n_in_us);
    let mut acc = 0.0f32;
    let mut kb = blk_lane;
    while kb < nblk {
        let xv = lds_u32x2(smem + (kb * 32 + t * 8) as u32);
        let d_x = f32::from_bits(lds_u32(smem + 1024 + (kb * 4) as u32));
        let sc_idx = ((kb >> 1) * n_out_al_us + row) * 2 + (kb & 1);
        let w = ldg_v2(w_row.add(kb * 32 + t * 8));
        let dw = f16_bits_to_f32(ldg_u16(w_scales.add(sc_idx)));
        let dot = dp4a_s8(w[1], xv[1], dp4a_s8(w[0], xv[0], 0));
        acc += (dot as f32) * (dw * d_x);
        kb += 8;
    }
    let s0 = warp_sum_f32(acc);
    if lane == 0 {
        *y.add(row) = s0;
    }
}

/// Apply Gemma 4 MoE per-expert `ffn_down_exps.scale` into top-k router weights in place:
/// `top_weights[i] *= down_scales[top_ids[i]]` for `i < n_pairs`.
/// Launch: `block = 256`, `grid = (ceil(n_pairs / 256), 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemma_moe_scale_weights(
    top_weights: *mut f32,
    top_ids: *const u32,
    down_scales: *const f32,
    n_pairs: u32,
    n_experts: u32,
) {
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= n_pairs as usize {
        return;
    }
    let eid = *top_ids.add(i) as usize;
    if eid < n_experts as usize {
        *top_weights.add(i) *= *down_scales.add(eid);
    }
}

/// Split-K small-batch (`9 <= m <= 64`) W8A8 MMA GEMM on `RepackedQ8` (`n_in % 256 == 0`).
/// Stage layout: `W_qs[64][272 B]` (16 B pad/row -> bank-conflict-free) + `W_sc[4][64][4 B]` + `A[NT*8][336 B]`.
/// Launch: `grid = (ceil(n_out / 64), n_splits)`, `block = 128`, dynamic smem = `ST * stage`.
const RSK_ROWS: usize = 64;
const RSK_WROW: usize = 272; // 256 B qs + 16 B pad
const RSK_WSC: usize = 1024; // 4 k2-pairs x 64 rows x 4 B
const RSK_AROW: usize = 336; // 8 x 40 B ActQ8 + 16 B pad

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemma_sk_repacked_core<const NT: usize, const ST: usize>(
    y: *mut f32,
    part: *mut f32,
    w_qs: *const u8,
    w_scales: *const u16,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    n_out_al: u32,
    n_splits: u32,
) {
    let sm_s: u32;
    core::arch::asm!("mov.u32 {0}, tllm_w8t_smem;", out(reg32) sm_s);
    let ntok = NT * 8;
    let wqs_bytes = RSK_ROWS * RSK_WROW; // 17,408 B
    let stage = wqs_bytes + RSK_WSC + ntok * RSK_AROW;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let wid = t >> 5;
    let group = lane >> 2;
    let tig = lane & 3;
    let row0 = _block_idx_x() as usize * RSK_ROWS;
    let split = _block_idx_y() as usize;
    let nblk = (n_in >> 5) as usize;
    let n_chunks = nblk >> 3;
    let c_begin = udiv(split * n_chunks, n_splits as usize);
    let c_end = udiv((split + 1) * n_chunks, n_splits as usize);
    let n_in_us = n_in as usize;
    let n_out_al_us = n_out_al as usize;
    let a_row_b = nblk * 40;

    let mut acc = [[0.0f32; 4]; NT];

    macro_rules! load_chunk {
        ($ci:expr, $slot:expr) => {{
            let ci: usize = $ci;
            let st = sm_s + ($slot * stage) as u32;
            // 1. W_qs: 64 rows x 16 chunks of 16B = 1024 cp.async = 8 per thread
            let k_off = ci * 256;
            gmm_unroll!(i < 8 => {
                let p = t + 128 * i;
                let r = p >> 4;
                let c = p & 15;
                let gr = row0 + r;
                let ok = gr < n_out as usize;
                let src = if ok { w_qs.add(gr * n_in_us + k_off + c * 16) } else { w_qs };
                cp_async_cg_16_z(st + (r * RSK_WROW + c * 16) as u32, src, ok);
            });
            // 2. W_sc: 4 k2-pairs x 64 rows x 4B = 1024 B = 64 x 16B (threads 0..64)
            if t < 64 {
                let kp = t >> 4; // 0..4
                let r4 = (t & 15) * 4;
                let gr = row0 + r4;
                let ok = gr < n_out_al_us;
                let k2 = ci * 4 + kp;
                let src = if ok {
                    (w_scales as *const u8).add((k2 * n_out_al_us + gr) * 4)
                } else {
                    w_scales as *const u8
                };
                cp_async_cg_16_z(st + (wqs_bytes + t * 16) as u32, src, ok);
            }
            // 3. A (ActQ8): ntok x 20 chunks of 16B
            let a_dst_base = st + (wqs_bytes + RSK_WSC) as u32;
            let mut p = t;
            let a_pieces = ntok * 20;
            while p < a_pieces {
                let tok = udiv(p, 20);
                let c = urem(p, 20);
                let ok = tok < m as usize;
                let src = if ok { x_act.add(tok * a_row_b + ci * 320 + c * 16) } else { x_act };
                cp_async_cg_16_z(a_dst_base + (tok * RSK_AROW + c * 16) as u32, src, ok);
                p += 128;
            }
            cp_async_commit();
        }};
    }

    let n_it = c_end - c_begin;
    let pre = if n_it < ST - 1 { n_it } else { ST - 1 };
    let mut i = 0usize;
    while i < pre {
        load_chunk!(c_begin + i, i);
        i += 1;
    }

    let mut it = 0usize;
    while it < n_it {
        if it + ST - 1 < n_it {
            if ST == 3 {
                cp_async_wait::<1>();
            } else {
                cp_async_wait::<0>();
            }
        } else {
            cp_async_wait::<0>();
        }
        _syncthreads();
        if ST == 3 && it + ST - 1 < n_it {
            let nxt = it + ST - 1;
            load_chunk!(c_begin + nxt, nxt % ST);
        }

        let st = sm_s + ((it % ST) * stage) as u32;
        let wsc_base = st + wqs_bytes as u32;
        let a_base = st + (wqs_bytes + RSK_WSC) as u32;
        let r_lo = wid * 16 + group;
        let r_hi = r_lo + 8;

        gmm_unroll!(b < 8 => {
            let wa = st + (r_lo * RSK_WROW + b * 32 + tig * 4) as u32;
            let a_frag = [
                lds_u32(wa),
                lds_u32(wa + (8 * RSK_WROW) as u32),
                lds_u32(wa + 16),
                lds_u32(wa + (8 * RSK_WROW + 16) as u32),
            ];
            let (lo0, lo1) = f16x2_to_f32x2(lds_u32(wsc_base + (((b >> 1) * 64 + r_lo) * 4) as u32));
            let (hi0, hi1) = f16x2_to_f32x2(lds_u32(wsc_base + (((b >> 1) * 64 + r_hi) * 4) as u32));
            let dw0 = if (b & 1) == 0 { lo0 } else { lo1 };
            let dw1 = if (b & 1) == 0 { hi0 } else { hi1 };
            gmm_unroll!(nt < NT => {
                let tok = nt * 8 + group;
                let ap = a_base + (tok * RSK_AROW + b * 40) as u32;
                let b_frag = [lds_u32(ap + 8 + (tig * 4) as u32), lds_u32(ap + 24 + (tig * 4) as u32)];
                let d_tok = f32::from_bits(lds_u32(ap));
                let dx0 = f32::from_bits(shfl_idx_u32(d_tok.to_bits(), ((tig * 2) << 2) as u32));
                let dx1 = f32::from_bits(shfl_idx_u32(d_tok.to_bits(), ((tig * 2 + 1) << 2) as u32));
                let d = mma_s8_zero_i32(a_frag, b_frag);
                acc[nt][0] += (d[0] as f32) * (dw0 * dx0);
                acc[nt][1] += (d[1] as f32) * (dw0 * dx1);
                acc[nt][2] += (d[2] as f32) * (dw1 * dx0);
                acc[nt][3] += (d[3] as f32) * (dw1 * dx1);
            });
        });

        if ST < 3 {
            _syncthreads();
            if it + ST - 1 < n_it {
                let nxt = it + ST - 1;
                load_chunk!(c_begin + nxt, nxt % ST);
            }
        }
        it += 1;
    }

    let n_out_us = n_out as usize;
    let dst = if n_splits == 1 { y } else { part.add(split * m as usize * n_out_us) };
    let gr_lo = row0 + wid * 16 + group;
    let gr_hi = gr_lo + 8;
    gmm_unroll!(nt < NT => {
        let t0 = nt * 8 + tig * 2;
        if t0 < m as usize {
            if gr_lo < n_out_us { *dst.add(t0 * n_out_us + gr_lo) = acc[nt][0]; }
            if gr_hi < n_out_us { *dst.add(t0 * n_out_us + gr_hi) = acc[nt][2]; }
        }
        if t0 + 1 < m as usize {
            if gr_lo < n_out_us { *dst.add((t0 + 1) * n_out_us + gr_lo) = acc[nt][1]; }
            if gr_hi < n_out_us { *dst.add((t0 + 1) * n_out_us + gr_hi) = acc[nt][3]; }
        }
    });
}

#[inline(always)]
unsafe fn shfl_idx_u32(v: u32, src: u32) -> u32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.idx.b32 {o}, {a}, {s}, 0x1f, 0xffffffff;",
        o = out(reg32) o, a = in(reg32) v, s = in(reg32) src,
        options(nostack),
    );
    o
}

macro_rules! sk_rp_entry {
    ($name:ident, $nt:literal, $st:literal) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            part: *mut f32,
            w_qs: *const u8,
            w_scales: *const u16,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
            n_out_al: u32,
            n_splits: u32,
        ) {
            gemma_sk_repacked_core::<$nt, $st>(y, part, w_qs, w_scales, x_act, m, n_in, n_out, n_out_al, n_splits);
        }
    };
}

sk_rp_entry!(gemma_sk_repacked_t16, 2, 3);
sk_rp_entry!(gemma_sk_repacked_t32, 4, 3);
sk_rp_entry!(gemma_sk_repacked_t64, 8, 2);

// =============================================================================================
// Dedicated Gemma-4 Global Attention (`head_dim = 512`) Prefill Kernel (`N = 32` keys/tile!)
// =============================================================================================
//
// Beats `flash_prefill_mma_hd512_f32` (`N = 16`, 3 full `_syncthreads()`/16 keys, per-element
// mask+softcap checks) via:
// * `N = 32` keys/tile (2x fewer tiles, 2x fewer barriers, 2x less `o *= al` rescaling; 80 KB smem)
// * Named half-CTA barriers (`bar.sync 1+rw, 128`) for the `DW = 4` split-K reduction
// * Unmasked interior fast path for all tiles strictly inside the causal window (~98% at 32k!)
// * Optional `F16_TILE` mode: runs both `Q·Kᵀ` and per-tile `P·V` on Ada's 330 TFLOPS FP16-accum
//   Tensor Cores (2x peak vs 165 TFLOPS FP32-accum) while accumulating `O` in FP32 across tiles!

const FA_LOG2E: f32 = core::f32::consts::LOG2_E;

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
unsafe fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    let r: u32;
    core::arch::asm!(
        "{{ .reg .f32 a, b; mov.b32 a, {hi}; mov.b32 b, {lo}; cvt.rn.f16x2.f32 {r}, a, b; }}",
        r = out(reg32) r, hi = in(reg32) hi.to_bits(), lo = in(reg32) lo.to_bits(),
        options(pure, nomem, nostack),
    );
    r
}

#[inline(always)]
unsafe fn mma_f16_f32(c: &mut [f32; 4], a: &[u32; 4], b0: u32, b1: u32) {
    let (mut c0, mut c1, mut c2, mut c3) = (c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), c[3].to_bits());
    core::arch::asm!(
        "{{ .reg .f32 cf0,cf1,cf2,cf3; mov.b32 cf0,{c0}; mov.b32 cf1,{c1}; mov.b32 cf2,{c2}; mov.b32 cf3,{c3}; \
         mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{cf0,cf1,cf2,cf3}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{cf0,cf1,cf2,cf3}}; \
         mov.b32 {c0},cf0; mov.b32 {c1},cf1; mov.b32 {c2},cf2; mov.b32 {c3},cf3; }}",
        c0 = inout(reg32) c0, c1 = inout(reg32) c1, c2 = inout(reg32) c2, c3 = inout(reg32) c3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b0, b1 = in(reg32) b1,
        options(pure, nomem, nostack),
    );
    *c = [f32::from_bits(c0), f32::from_bits(c1), f32::from_bits(c2), f32::from_bits(c3)];
}

#[inline(always)]
unsafe fn mma_f16_f16(c: &mut [u32; 2], a: &[u32; 4], b0: u32, b1: u32) {
    let (mut c0, mut c1) = (c[0], c[1]);
    core::arch::asm!(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{{c0},{c1}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{c0},{c1}}};",
        c0 = inout(reg32) c0, c1 = inout(reg32) c1,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b0, b1 = in(reg32) b1,
        options(pure, nomem, nostack),
    );
    *c = [c0, c1];
}

#[inline(always)]
unsafe fn ex2_ftz(x: f32) -> f32 {
    let r: u32;
    core::arch::asm!(
        "{{ .reg .f32 t; mov.b32 t, {i}; ex2.approx.ftz.f32 t, t; mov.b32 {o}, t; }}",
        o = out(reg32) r, i = in(reg32) x.to_bits(),
        options(pure, nomem, nostack),
    );
    f32::from_bits(r)
}

#[inline(always)]
unsafe fn quad_max_f32(v: f32) -> f32 {
    let o1 = f32::from_bits(shfl_bfly(v.to_bits(), 1));
    let v = if o1 > v { o1 } else { v };
    let o2 = f32::from_bits(shfl_bfly(v.to_bits(), 2));
    if o2 > v {
        o2
    } else {
        v
    }
}

#[inline(always)]
unsafe fn quad_sum_f32(v: f32) -> f32 {
    let v = v + f32::from_bits(shfl_bfly(v.to_bits(), 1));
    v + f32::from_bits(shfl_bfly(v.to_bits(), 2))
}

#[inline(always)]
fn e4m3x4_to_f16x2(w: u32) -> [u32; 2] {
    let lo = ((w & 0xff) << 8) | ((w & 0xff00) << 16);
    let hi = ((w & 0x00ff_0000) >> 8) | (w & 0xff00_0000);
    let f = |t: u32| (t & 0x8000_8000) | ((t >> 1) & 0x3f80_3f80);
    [f(lo), f(hi)]
}

#[inline(always)]
unsafe fn bf16x2_to_f16x2(w: u32) -> u32 {
    pack_f16x2(f32::from_bits(w << 16), f32::from_bits(w & 0xffff_0000))
}

/// Expand `$body` for constant indices `0..16` `< $lim`.
macro_rules! gfa_unroll16 {
    ($i:ident < $lim:expr => $body:block) => {
        gfa_unroll16!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemma_fa_hd512_body<const FP8: bool, const F16_TILE: bool>(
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
    kv_dtype: u32,
) {
    // BM = 64 Q-rows x BN = 32 keys x HD = 512, 8 warps = 4 M-groups (rw=0..4) x 2 D-halves (dw=0..2).
    // SMEM = 64 KB Q (64x512 f16, swizzled) + 32 KB KV (32x512 f16, swizzled; shared with 16 KB
    // 2-way Q·Kᵀ reduction) = 96 KB (98,304 B <= 101,376 B opt-in limit on sm_89!).
    const HD: usize = 512;
    const BM: usize = 64;
    const N: usize = 32;
    const SL: usize = 256; // HD / 2

    let sm_s: u32;
    core::arch::asm!("mov.u32 {0}, tllm_w8t_smem;", out(reg32) sm_s);
    let sq = sm_s;
    let skv = sm_s + (BM * HD * 2) as u32; // +65,536 B

    let kv_h = _block_idx_y() as u32;
    if kv_h >= n_kv_heads || chunk_len == 0 {
        return;
    }
    let gqa = udiv32(n_q_heads, n_kv_heads);
    let total = chunk_len * gqa;
    let tile = _grid_dim_x() as u32 - 1 - _block_idx_x() as u32;
    let row0 = tile * (BM as u32);
    if row0 >= total {
        return;
    }
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let rw = warp >> 1; // 0..4 (16 Q-rows per M-group)
    let dw = warp & 1; // 0..2 (256 D-cols per D-half)
    let g = lane >> 2;
    let tig = lane & 3;

    let last_row = (if row0 + (BM as u32) < total { row0 + (BM as u32) } else { total }) - 1;
    let kv_end = start_pos + udiv32(last_row, gqa) + 1;
    let first_tok_pos = start_pos + udiv32(row0, gqa);

    let ra = row0 + (rw as u32) * 16 + g as u32;
    let rb = ra + 8;
    let valid_a = ra < total;
    let valid_b = rb < total;
    let pa = if valid_a { start_pos + udiv32(ra, gqa) } else { 0 };
    let pb = if valid_b { start_pos + udiv32(rb, gqa) } else { 0 };

    let nqh = n_q_heads as usize;
    let row_base = |r: u32| -> usize { (udiv32(r, gqa) as usize * nqh + (kv_h * gqa + urem32(r, gqa)) as usize) * HD };

    // Scale Q by 16 in `F16_TILE && FP8` so `Q_smem · K_smem` sits right in FP16's normal sweet spot.
    let q_pre = if F16_TILE && FP8 { 16.0f32 } else { 1.0f32 };
    // Cooperatively load Q[64, 512] f32 -> swizzled f16 into `sq` (64 KB) ONCE!
    // 64 rows x 64 chunks of 8 f32 = 4096 chunks / 256 threads = 16 iterations per thread.
    let q_c = tid & 63; // 0..64 (8 f32 = 16B f16)
    let q_r0 = tid >> 6; // 0..4
    let mut qi = 0usize;
    while qi < 16 {
        let r = q_r0 + qi * 4;
        let gr = row0 + r as u32;
        let v = if gr < total {
            let p = q.add(row_base(gr) + q_c * 8);
            let a = ldg_v4(p as *const u8);
            let b = ldg_v4(p.add(4) as *const u8);
            [
                pack_f16x2(f32::from_bits(a[0]) * q_pre, f32::from_bits(a[1]) * q_pre),
                pack_f16x2(f32::from_bits(a[2]) * q_pre, f32::from_bits(a[3]) * q_pre),
                pack_f16x2(f32::from_bits(b[0]) * q_pre, f32::from_bits(b[1]) * q_pre),
                pack_f16x2(f32::from_bits(b[2]) * q_pre, f32::from_bits(b[3]) * q_pre),
            ]
        } else {
            [0u32; 4]
        };
        sts_v4(sq + (r * HD * 2 + ((q_c ^ (r & 7)) * 16)) as u32, v);
        qi += 1;
    }

    let kscale = if FP8 { 256.0f32 } else { 1.0 };
    let kscale_q = if F16_TILE && FP8 { 16.0f32 } else { kscale };
    let bf = kv_dtype == 1;
    let sc = scale * kscale_q * FA_LOG2E;
    let kv_stride = (n_kv_heads as usize) * HD;
    let kv_base = (kv_h as usize) * HD;
    let bs_is_16 = block_size == 16;

    let mut m_a = f32::NEG_INFINITY;
    let mut m_b = f32::NEG_INFINITY;
    let mut l_a = 0.0f32;
    let mut l_b = 0.0f32;
    let mut o = [[0.0f32; 4]; 32]; // 128 regs (16 rows x 256 D-cols)

    // For FP8: 32 rows x 512 B = 16 KB -> 4 x ldg_v4 (16 regs total, reused for K then V!).
    // For F16/BF16: 32 rows x 1024 B = 32 KB -> 8 x ldg_v4 (loaded on demand for K and V).
    let mut fp8_buf = [[0u32; 4]; 4];

    macro_rules! fetch_fp8 {
        ($pool:expr, $kt:expr) => {{
            let kt_v: u32 = $kt;
            let c16 = lane; // 0..32 (16 FP8 bytes -> 32B f16)
            if bs_is_16 {
                let blk0 = (kt_v >> 4) as usize;
                let phys0 = if kt_v < kv_end { *block_table.add(blk0) as usize } else { 0 };
                let phys1 = if kt_v + 16 < kv_end { *block_table.add(blk0 + 1) as usize } else { 0 };
                let b0_base = (phys0 * 16) * kv_stride + kv_base + c16 * 16;
                let b1_base = (phys1 * 16) * kv_stride + kv_base + c16 * 16;
                gmm_unroll!(i < 4 => {
                    let row = warp + i * 8;
                    let j = kt_v + row as u32;
                    if j < kv_end {
                        let off = if i < 2 {
                            b0_base + row * kv_stride
                        } else {
                            b1_base + (row - 16) * kv_stride
                        };
                        fp8_buf[i] = ldg_v4($pool.add(off));
                    } else {
                        fp8_buf[i] = [0; 4];
                    }
                });
            } else {
                gmm_unroll!(i < 4 => {
                    let row = warp + i * 8;
                    let j = kt_v + row as u32;
                    if j < kv_end {
                        let phys = *block_table.add(udiv32(j, block_size) as usize) as usize;
                        let off = (phys * block_size as usize + urem32(j, block_size) as usize) * kv_stride + kv_base + c16 * 16;
                        fp8_buf[i] = ldg_v4($pool.add(off));
                    } else {
                        fp8_buf[i] = [0; 4];
                    }
                });
            }
        }};
    }

    macro_rules! store_fp8 {
        () => {{
            let c16 = lane; // 0..32
            let cf0 = c16 * 2;
            let cf1 = cf0 + 1;
            gmm_unroll!(i < 4 => {
                let row = warp + i * 8;
                let r_sw = row & 7;
                let r_base = (row * HD * 2) as u32;
                let a = e4m3x4_to_f16x2(fp8_buf[i][0]);
                let b = e4m3x4_to_f16x2(fp8_buf[i][1]);
                sts_v4(skv + r_base + ((cf0 ^ r_sw) * 16) as u32, [a[0], a[1], b[0], b[1]]);
                let c = e4m3x4_to_f16x2(fp8_buf[i][2]);
                let d = e4m3x4_to_f16x2(fp8_buf[i][3]);
                sts_v4(skv + r_base + ((cf1 ^ r_sw) * 16) as u32, [c[0], c[1], d[0], d[1]]);
            });
        }};
    }

    macro_rules! load_f16_tile {
        ($pool:expr, $kt:expr) => {{
            let kt_v: u32 = $kt;
            let c = tid & 63;
            let r0 = tid >> 6; // 0..4
            if bs_is_16 {
                let blk0 = (kt_v >> 4) as usize;
                let phys0 = if kt_v < kv_end { *block_table.add(blk0) as usize } else { 0 };
                let phys1 = if kt_v + 16 < kv_end { *block_table.add(blk0 + 1) as usize } else { 0 };
                let b0_base = ((phys0 * 16) * kv_stride + kv_base + c * 8) * 2;
                let b1_base = ((phys1 * 16) * kv_stride + kv_base + c * 8) * 2;
                gmm_unroll!(i < 8 => {
                    let row = r0 + i * 4;
                    let j = kt_v + row as u32;
                    let mut v = if j < kv_end {
                        let off = if i < 4 {
                            b0_base + row * kv_stride * 2
                        } else {
                            b1_base + (row - 16) * kv_stride * 2
                        };
                        ldg_v4($pool.add(off))
                    } else {
                        [0; 4]
                    };
                    if bf {
                        gmm_unroll!(e < 4 => { v[e] = bf16x2_to_f16x2(v[e]); });
                    }
                    sts_v4(skv + (row * HD * 2 + ((c ^ (row & 7)) * 16)) as u32, v);
                });
            } else {
                gmm_unroll!(i < 8 => {
                    let row = r0 + i * 4;
                    let j = kt_v + row as u32;
                    let mut v = if j < kv_end {
                        let phys = *block_table.add(udiv32(j, block_size) as usize) as usize;
                        let off = ((phys * block_size as usize + urem32(j, block_size) as usize) * kv_stride + kv_base + c * 8) * 2;
                        ldg_v4($pool.add(off))
                    } else {
                        [0; 4]
                    };
                    if bf {
                        gmm_unroll!(e < 4 => { v[e] = bf16x2_to_f16x2(v[e]); });
                    }
                    sts_v4(skv + (row * HD * 2 + ((c ^ (row & 7)) * 16)) as u32, v);
                });
            }
        }};
    }

    // Precompute per-lane ldmatrix base addresses for Q, K, V
    let q_r = rw * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    let q_r_sw = q_r & 7;
    let q_r_base = sq + (q_r * HD * 2) as u32;
    let q_half = lane >> 4; // 0 or 1

    let k_row_lo = (lane & 7) + ((lane >> 4) & 1) * 8;
    let k_row_hi = 16 + k_row_lo;
    let k_sw_lo = k_row_lo & 7;
    let k_sw_hi = k_row_hi & 7;
    let k_base_lo = skv + (k_row_lo * HD * 2) as u32;
    let k_base_hi = skv + (k_row_hi * HD * 2) as u32;
    let k_half = (lane >> 3) & 1;

    let v_row_lo = (lane & 7) + ((lane >> 3) & 1) * 8;
    let v_row_hi = 16 + v_row_lo;
    let v_sw_lo = v_row_lo & 7;
    let v_sw_hi = v_row_hi & 7;
    let v_base_lo = skv + (v_row_lo * HD * 2) as u32;
    let v_base_hi = skv + (v_row_hi * HD * 2) as u32;
    let v_half = lane >> 4;

    let dw_c0 = dw * 32; // 0 or 32 (in 16B f16 chunks)
    let bar_rw = (1 + rw) as u32;

    // Issue first K prefetch (overlaps with Q store -> _syncthreads!)
    let mut kt = 0u32;
    if FP8 && kt < kv_end {
        fetch_fp8!(k_pool, kt);
    }

    while kt < kv_end {
        // ---- 0. Store K[32, 512] into `skv` --------------------------------------------
        if FP8 {
            store_fp8!();
        } else {
            load_f16_tile!(k_pool, kt);
        }
        _syncthreads(); // Q (first iter) and K ready in SMEM!

        // Immediately prefetch V[32, 512] for this tile (runs during 64 Q·Kᵀ MMAs!)
        if FP8 {
            fetch_fp8!(v_pool, kt);
        }

        // ---- 1. S = Q · Kᵀ over this warp's 256-wide D-half (64 MMAs/warp!) -----------
        let mut s = [[0.0f32; 4]; 4];
        if F16_TILE {
            let mut sh = [[0u32; 2]; 4];
            gfa_unroll16!(ks < 16 => {
                let c_q = dw_c0 + ks * 2 + q_half;
                let a = ldsm_x4(q_r_base + ((c_q ^ q_r_sw) * 16) as u32);
                let c_k = dw_c0 + ks * 2 + k_half;
                let b0 = ldsm_x4(k_base_lo + ((c_k ^ k_sw_lo) * 16) as u32);
                mma_f16_f16(&mut sh[0], &a, b0[0], b0[1]);
                mma_f16_f16(&mut sh[1], &a, b0[2], b0[3]);
                let b1 = ldsm_x4(k_base_hi + ((c_k ^ k_sw_hi) * 16) as u32);
                mma_f16_f16(&mut sh[2], &a, b1[0], b1[1]);
                mma_f16_f16(&mut sh[3], &a, b1[2], b1[3]);
            });
            gmm_unroll!(j < 4 => {
                let (e0, e1) = f16x2_to_f32x2(sh[j][0]);
                let (e2, e3) = f16x2_to_f32x2(sh[j][1]);
                s[j] = [e0, e1, e2, e3];
            });
        } else {
            gfa_unroll16!(ks < 16 => {
                let c_q = dw_c0 + ks * 2 + q_half;
                let a = ldsm_x4(q_r_base + ((c_q ^ q_r_sw) * 16) as u32);
                let c_k = dw_c0 + ks * 2 + k_half;
                let b0 = ldsm_x4(k_base_lo + ((c_k ^ k_sw_lo) * 16) as u32);
                mma_f16_f32(&mut s[0], &a, b0[0], b0[1]);
                mma_f16_f32(&mut s[1], &a, b0[2], b0[3]);
                let b1 = ldsm_x4(k_base_hi + ((c_k ^ k_sw_hi) * 16) as u32);
                mma_f16_f32(&mut s[2], &a, b1[0], b1[1]);
                mma_f16_f32(&mut s[3], &a, b1[2], b1[3]);
            });
        }

        // ---- 2. 2-way D-half reduction in `skv[0..16KB]` -------------------------------
        _syncthreads(); // All warps done reading K from `skv`
        let slot = |d: usize, j: usize| -> u32 { skv + ((((rw * 2 + d) * 4 + j) * 32 + lane) * 16) as u32 };
        gmm_unroll!(j < 4 => {
            sts_v4(slot(dw, j), [s[j][0].to_bits(), s[j][1].to_bits(), s[j][2].to_bits(), s[j][3].to_bits()]);
        });
        bar_sync(bar_rw, 64);
        let peer = dw ^ 1;
        gmm_unroll!(j < 4 => {
            let r = lds_v4(slot(peer, j));
            s[j][0] += f32::from_bits(r[0]);
            s[j][1] += f32::from_bits(r[1]);
            s[j][2] += f32::from_bits(r[2]);
            s[j][3] += f32::from_bits(r[3]);
        });
        _syncthreads(); // All warps done reading reduction slots from `skv`

        // ---- 3. Store V[32, 512] into `skv` + prefetch next K --------------------------
        if FP8 {
            store_fp8!();
        } else {
            load_f16_tile!(v_pool, kt);
        }
        _syncthreads();
        if FP8 && kt + (N as u32) < kv_end {
            fetch_fp8!(k_pool, kt + N as u32);
        }

        // ---- 4. Scale + causal mask (fast unmasked interior path!) + online softmax ----
        let mut mx_a = f32::NEG_INFINITY;
        let mut mx_b = f32::NEG_INFINITY;
        if kt + (N as u32) <= first_tok_pos + 1 {
            gmm_unroll!(j < 4 => {
                s[j][0] *= sc;
                s[j][1] *= sc;
                s[j][2] *= sc;
                s[j][3] *= sc;
                if s[j][0] > mx_a { mx_a = s[j][0]; }
                if s[j][1] > mx_a { mx_a = s[j][1]; }
                if s[j][2] > mx_b { mx_b = s[j][2]; }
                if s[j][3] > mx_b { mx_b = s[j][3]; }
            });
        } else {
            gmm_unroll!(j < 4 => {
                let key0 = kt + (j * 8 + tig * 2) as u32;
                gmm_unroll!(e < 4 => {
                    let key = key0 + (e & 1) as u32;
                    let p = if e < 2 { pa } else { pb };
                    let x = if key <= p { s[j][e] * sc } else { f32::NEG_INFINITY };
                    s[j][e] = x;
                    if e < 2 {
                        if x > mx_a { mx_a = x; }
                    } else if x > mx_b {
                        mx_b = x;
                    }
                });
            });
        }
        mx_a = quad_max_f32(mx_a);
        mx_b = quad_max_f32(mx_b);
        let mn_a = if mx_a > m_a { mx_a } else { m_a };
        let mn_b = if mx_b > m_b { mx_b } else { m_b };
        let mu_a = if mn_a == f32::NEG_INFINITY { 0.0 } else { mn_a };
        let mu_b = if mn_b == f32::NEG_INFINITY { 0.0 } else { mn_b };
        let al_a = ex2_ftz(m_a - mu_a);
        let al_b = ex2_ftz(m_b - mu_b);
        m_a = mn_a;
        m_b = mn_b;
        let p_bias = if F16_TILE && FP8 { 8.0f32 } else { 0.0f32 };
        let mut sum_a = 0.0f32;
        let mut sum_b = 0.0f32;
        gmm_unroll!(j < 4 => {
            s[j][0] = ex2_ftz(s[j][0] - mu_a + p_bias);
            s[j][1] = ex2_ftz(s[j][1] - mu_a + p_bias);
            s[j][2] = ex2_ftz(s[j][2] - mu_b + p_bias);
            s[j][3] = ex2_ftz(s[j][3] - mu_b + p_bias);
            sum_a += s[j][0] + s[j][1];
            sum_b += s[j][2] + s[j][3];
        });
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;

        let pf0 = [
            pack_f16x2(s[0][0], s[0][1]),
            pack_f16x2(s[0][2], s[0][3]),
            pack_f16x2(s[1][0], s[1][1]),
            pack_f16x2(s[1][2], s[1][3]),
        ];
        let pf1 = [
            pack_f16x2(s[2][0], s[2][1]),
            pack_f16x2(s[2][2], s[2][3]),
            pack_f16x2(s[3][0], s[3][1]),
            pack_f16x2(s[3][2], s[3][3]),
        ];

        // ---- 5. O = O * al + P · V (64 MMAs/warp!) ------------------------------------
        if F16_TILE {
            // 4 chunks of 64 D-cols -> only 16 extra regs for `oh` (ZERO register spills!)
            gmm_unroll!(cg < 4 => {
                let mut oh = [[0u32; 2]; 8];
                gmm_unroll!(di < 4 => {
                    let dp = cg * 4 + di;
                    let c_v = dw_c0 + dp * 2 + v_half;
                    let b0 = ldsm_x4_trans(v_base_lo + ((c_v ^ v_sw_lo) * 16) as u32);
                    mma_f16_f16(&mut oh[2 * di], &pf0, b0[0], b0[1]);
                    mma_f16_f16(&mut oh[2 * di + 1], &pf0, b0[2], b0[3]);
                    let b1 = ldsm_x4_trans(v_base_hi + ((c_v ^ v_sw_hi) * 16) as u32);
                    mma_f16_f16(&mut oh[2 * di], &pf1, b1[0], b1[1]);
                    mma_f16_f16(&mut oh[2 * di + 1], &pf1, b1[2], b1[3]);
                });
                gmm_unroll!(k < 8 => {
                    let idx = cg * 8 + k;
                    let (e0, e1) = f16x2_to_f32x2(oh[k][0]);
                    let (e2, e3) = f16x2_to_f32x2(oh[k][1]);
                    o[idx][0] = o[idx][0] * al_a + e0;
                    o[idx][1] = o[idx][1] * al_a + e1;
                    o[idx][2] = o[idx][2] * al_b + e2;
                    o[idx][3] = o[idx][3] * al_b + e3;
                });
            });
        } else {
            gfa_unroll16!(dp < 16 => {
                o[2 * dp][0] *= al_a;
                o[2 * dp][1] *= al_a;
                o[2 * dp][2] *= al_b;
                o[2 * dp][3] *= al_b;
                o[2 * dp + 1][0] *= al_a;
                o[2 * dp + 1][1] *= al_a;
                o[2 * dp + 1][2] *= al_b;
                o[2 * dp + 1][3] *= al_b;
                let c_v = dw_c0 + dp * 2 + v_half;
                let b0 = ldsm_x4_trans(v_base_lo + ((c_v ^ v_sw_lo) * 16) as u32);
                mma_f16_f32(&mut o[2 * dp], &pf0, b0[0], b0[1]);
                mma_f16_f32(&mut o[2 * dp + 1], &pf0, b0[2], b0[3]);
                let b1 = ldsm_x4_trans(v_base_hi + ((c_v ^ v_sw_hi) * 16) as u32);
                mma_f16_f32(&mut o[2 * dp], &pf1, b1[0], b1[1]);
                mma_f16_f32(&mut o[2 * dp + 1], &pf1, b1[2], b1[3]);
            });
        }
        _syncthreads(); // All warps done reading V before next tile writes K into `skv`
        kt += N as u32;
    }

    let l_a = quad_sum_f32(l_a);
    let l_b = quad_sum_f32(l_b);
    let inv_a = if l_a > 0.0 { kscale / l_a } else { 0.0 };
    let inv_b = if l_b > 0.0 { kscale / l_b } else { 0.0 };
    if valid_a {
        let oa = out.add(row_base(ra) + dw * SL);
        gfa_unroll16!(dp < 16 => {
            *(oa.add((2 * dp) * 8 + tig * 2) as *mut [f32; 2]) = [o[2 * dp][0] * inv_a, o[2 * dp][1] * inv_a];
            *(oa.add((2 * dp + 1) * 8 + tig * 2) as *mut [f32; 2]) = [o[2 * dp + 1][0] * inv_a, o[2 * dp + 1][1] * inv_a];
        });
    }
    if valid_b {
        let ob = out.add(row_base(rb) + dw * SL);
        gfa_unroll16!(dp < 16 => {
            *(ob.add((2 * dp) * 8 + tig * 2) as *mut [f32; 2]) = [o[2 * dp][2] * inv_b, o[2 * dp][3] * inv_b];
            *(ob.add((2 * dp + 1) * 8 + tig * 2) as *mut [f32; 2]) = [o[2 * dp + 1][2] * inv_b, o[2 * dp + 1][3] * inv_b];
        });
    }
}

/// Global (`head_dim = 512`, `window = 0`, `softcap = 0`) FlashAttention-2 prefill (`N = 32`,
/// 80 KB dynamic smem, exact FP32 accum).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_fa_prefill_hd512_f32(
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
    kv_dtype: u32,
) {
    if kv_dtype >= 2 {
        gemma_fa_hd512_body::<true, false>(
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
            kv_dtype,
        );
    } else {
        gemma_fa_hd512_body::<false, false>(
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
            kv_dtype,
        );
    }
}

/// Global (`head_dim = 512`) FlashAttention-2 prefill with FP16 per-tile MMA accum (330 TFLOPS on
/// RTX 4090) accumulated into FP32 `O` across tiles (`N = 32`, 80 KB dynamic smem).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_fa_prefill_hd512_f16t(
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
    kv_dtype: u32,
) {
    if kv_dtype >= 2 {
        gemma_fa_hd512_body::<true, true>(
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
            kv_dtype,
        );
    } else {
        gemma_fa_hd512_body::<false, true>(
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
            kv_dtype,
        );
    }
}

// =============================================================================================
// Fused `n_splits == 1` Pipelined Decode Attention Directly Outputting 40-byte `ActQ8`
// (`gemma_decode_attn_pipe_q8_d256` & `gemma_decode_attn_pipe_q8_d512`)
// =============================================================================================
//
// Eliminates the FP32 `attn` write/read AND separate `quantize_act_q8` launch whenever
// `n_splits == 1` (short-context `B=1`, plus ALL `B=5`/`B=32` decode steps!). Same 4-stage
// `cp.async` ring and log2-domain online softmax as `gemma_k_decode_attn_pipe_d{256,512}`.

#[inline(always)]
unsafe fn cp_async16_attn(dst: u32, src: *const u8) {
    core::arch::asm!("cp.async.cg.shared.global [{d}], [{s}], 16;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

#[inline(always)]
unsafe fn cp_async8_attn(dst: u32, src: *const u8) {
    core::arch::asm!("cp.async.ca.shared.global [{d}], [{s}], 8;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

#[inline(always)]
fn fp8x4_to_f32_attn(w: u32) -> [f32; 4] {
    let p01 = ((w & 0x80) << 8) | ((w & 0x7f) << 7) | ((w & 0x8000) << 16) | ((w & 0x7f00) << 15);
    let w_hi = w >> 16;
    let p23 = ((w_hi & 0x80) << 8) | ((w_hi & 0x7f) << 7) | ((w_hi & 0x8000) << 16) | ((w_hi & 0x7f00) << 15);
    let (a, b) = f16x2_to_f32x2(p01);
    let (c, d) = f16x2_to_f32x2(p23);
    [a, b, c, d]
}

#[inline(always)]
unsafe fn lds_lane_attn<const DL: usize, const WD: usize>(addr: u32, fp8: bool) -> [u32; WD] {
    let mut w = [0u32; WD];
    if fp8 && DL == 8 {
        let v = lds_u32x2(addr);
        w[0] = v[0];
        w[1] = v[1];
    } else {
        let n16 = if fp8 { DL / 16 } else { DL / 8 };
        gmm_unroll!(c < 4 => {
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

#[inline(always)]
unsafe fn cp_lane_attn<const DL: usize>(dst: u32, src: *const u8, fp8: bool) {
    if fp8 && DL == 8 {
        cp_async8_attn(dst, src);
    } else {
        let n16 = if fp8 { DL / 16 } else { DL / 8 };
        gmm_unroll!(c < 4 => {
            if c < n16 {
                cp_async16_attn(dst + (c * 16) as u32, src.add(c * 16));
            }
        });
    }
}

#[inline(always)]
fn decode_lane_attn<const DL: usize, const WD: usize>(w: &[u32; WD], kv_dtype: u32) -> [f32; DL] {
    let mut o = [0.0f32; DL];
    if kv_dtype == 2 {
        gmm_unroll!(c < 4 => {
            if c < DL / 4 {
                let f = fp8x4_to_f32_attn(w[c]);
                o[c * 4] = f[0];
                o[c * 4 + 1] = f[1];
                o[c * 4 + 2] = f[2];
                o[c * 4 + 3] = f[3];
            }
        });
    } else if kv_dtype == 0 {
        gmm_unroll!(c < 8 => {
            if c < DL / 2 {
                let (a, b) = f16x2_to_f32x2(w[c]);
                o[c * 2] = a;
                o[c * 2 + 1] = b;
            }
        });
    } else {
        gmm_unroll!(c < 8 => {
            if c < DL / 2 {
                o[c * 2] = f32::from_bits(w[c] << 16);
                o[c * 2 + 1] = f32::from_bits(w[c] & 0xffff_0000);
            }
        });
    }
    o
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_attn_pipe_q8<const DL: usize, const WD: usize, const KC: usize, const S: usize>(
    out_act: *mut u8,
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
    sm: *mut f32,
    sm_s: u32,
) {
    const NW: usize = 4;
    const GH: usize = 4;
    let hd = DL * 32;
    let ring = S * KC;
    let lb = DL * 2;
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
    let g0 = sub * GH;
    let g_n = if g_full - g0 < GH { g_full - g0 } else { GH };
    let h0 = kvh * g_full + g0;

    let seq_len = *seq_lens.add(b) as usize;
    let win = window as usize;
    let p_start = if win > 0 && seq_len > win { seq_len - win } else { 0 };
    let p_end = seq_len;
    let span = p_end.saturating_sub(p_start);
    let per_w = span.div_ceil(NW);
    let ws = p_start + wid * per_w;
    let we = if ws + per_w < p_end { ws + per_w } else { p_end };
    let n_keys = we.saturating_sub(ws);
    let n_tiles = n_keys.div_ceil(KC);

    let fp8 = kv_dtype == 2;
    let qs = if softcap > 0.0 { scale } else { scale * FA_LOG2E } * if fp8 { 256.0 } else { 1.0 };
    let mut qr = [[0.0f32; DL]; GH];
    let q_base = q.add((b * n_q_heads as usize + h0) * hd + lane * DL);
    gmm_unroll!(g < 4 => {
        if g < g_n {
            gmm_unroll!(e < 16 => {
                if e < DL {
                    qr[g][e] = *q_base.add(g * hd + e) * qs;
                }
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

    let mut bt0 = udiv(ws, bs);
    let mut bt_l = if bt0 + lane < n_bt && n_keys > 0 { *btable.add(bt0 + lane) } else { 0 };

    macro_rules! issue {
        ($tile:expr) => {{
            let tile: usize = $tile;
            if tile < n_tiles {
                gmm_unroll!(k < 2 => {
                    if k < KC {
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
                            cp_lane_attn::<DL>(slot_addr(slot, 0), k_pool.add(off), fp8);
                            cp_lane_attn::<DL>(slot_addr(slot, 1), v_pool.add(off), fp8);
                        }
                    }
                });
            }
            cp_async_commit();
        }};
    }

    let mut m_run = [f32::NEG_INFINITY; GH];
    let mut l_run = [0.0f32; GH];
    let mut acc = [[0.0f32; DL]; GH];

    gmm_unroll!(st < 4 => {
        if st + 1 < S {
            issue!(st);
        }
    });
    let mut tile = 0usize;
    while tile < n_tiles {
        issue!(tile + S - 1);
        match S {
            4 => cp_async_wait::<3>(),
            3 => cp_async_wait::<2>(),
            2 => cp_async_wait::<1>(),
            _ => cp_async_wait::<0>(),
        }
        let slot0 = urem(tile, S) * KC;
        let mut s = [[0.0f32; GH]; KC];
        gmm_unroll!(k < 2 => {
            if k < KC {
                let kw = lds_lane_attn::<DL, WD>(slot_addr(slot0 + k, 0), fp8);
                let kf = decode_lane_attn::<DL, WD>(&kw, kv_dtype);
                gmm_unroll!(g < 4 => {
                    if g < g_n {
                        let mut d = 0.0f32;
                        gmm_unroll!(e < 16 => {
                            if e < DL {
                                d += qr[g][e] * kf[e];
                            }
                        });
                        s[k][g] = d;
                    }
                });
            }
        });
        gmm_unroll!(k < 2 => {
            if k < KC {
                gmm_unroll!(g < 4 => {
                    s[k][g] = warp_sum_f32(s[k][g]);
                });
            }
        });
        let j0 = ws + tile * KC;
        gmm_unroll!(g < 4 => {
            if g < g_n {
                let mut mx = m_run[g];
                gmm_unroll!(k < 2 => {
                    if k < KC {
                        let mut v = s[k][g];
                        if softcap > 0.0 {
                            v = math::softcap_one(v, softcap) * FA_LOG2E;
                        }
                        v = if j0 + k < we { v } else { f32::NEG_INFINITY };
                        s[k][g] = v;
                        if v > mx {
                            mx = v;
                        }
                    }
                });
                let corr = if m_run[g] == f32::NEG_INFINITY { 0.0 } else { ex2_ftz(m_run[g] - mx) };
                m_run[g] = mx;
                let mut lsum = 0.0f32;
                gmm_unroll!(k < 2 => {
                    if k < KC {
                        let p = if s[k][g] == f32::NEG_INFINITY { 0.0 } else { ex2_ftz(s[k][g] - mx) };
                        s[k][g] = p;
                        lsum += p;
                    }
                });
                l_run[g] = l_run[g] * corr + lsum;
                gmm_unroll!(e < 16 => {
                    if e < DL {
                        acc[g][e] *= corr;
                    }
                });
            }
        });
        gmm_unroll!(k < 2 => {
            if k < KC && j0 + k < we {
                let vw = lds_lane_attn::<DL, WD>(slot_addr(slot0 + k, 1), fp8);
                let vf = decode_lane_attn::<DL, WD>(&vw, kv_dtype);
                gmm_unroll!(g < 4 => {
                    if g < g_n {
                        let p = s[k][g];
                        gmm_unroll!(e < 16 => {
                            if e < DL {
                                acc[g][e] += p * vf[e];
                            }
                        });
                    }
                });
            }
        });
        tile += 1;
    }
    cp_async_wait::<0>();
    _syncthreads();

    // ---- merge the NW warp states and quantize directly into 40-byte ActQ8 ----
    let so = sm;
    let smd = sm.add(NW * GH * hd);
    gmm_unroll!(g < 4 => {
        if g < g_n {
            let dst = so.add((wid * GH + g) * hd + lane * DL);
            gmm_unroll!(e < 16 => {
                if e < DL {
                    *dst.add(e) = acc[g][e];
                }
            });
            if lane == 0 {
                *smd.add((wid * GH + g) * 2) = m_run[g];
                *smd.add((wid * GH + g) * 2 + 1) = l_run[g];
            }
        }
    });
    _syncthreads();

    let vscale = if fp8 { 256.0f32 } else { 1.0 };
    let n_blk_hd = hd >> 5;
    let total_blks = g_n * n_blk_hd;
    let mut b32 = wid;
    while b32 < total_blks {
        let g = if DL == 8 { b32 >> 3 } else { b32 >> 4 };
        let blk_in_h = b32 & (n_blk_hd - 1);
        let d = blk_in_h * 32 + lane;
        let mut mm = f32::NEG_INFINITY;
        gmm_unroll!(w < 4 => {
            let mw = *smd.add((w * GH + g) * 2);
            if mw > mm {
                mm = mw;
            }
        });
        let mut ll = 0.0f32;
        let mut oo = 0.0f32;
        if mm != f32::NEG_INFINITY {
            gmm_unroll!(w < 4 => {
                let mw = *smd.add((w * GH + g) * 2);
                if mw != f32::NEG_INFINITY {
                    let f = ex2_ftz(mw - mm);
                    ll += *smd.add((w * GH + g) * 2 + 1) * f;
                    oo += *so.add((w * GH + g) * hd + d) * f;
                }
            });
        }
        let v = if ll > 0.0 { oo * vscale / ll } else { 0.0 };
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_amax_f32(av);
        let dq = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let qi = quant_one(v, id);
        let sum_q = warp_sum_i32(qi);
        let bh = b * n_q_heads as usize + h0 + g;
        let dst = out_act.add((bh * n_blk_hd + blk_in_h) * 40);
        if lane == 0 {
            *(dst as *mut f32) = dq;
            *(dst.add(4) as *mut i32) = sum_q;
        }
        *dst.add(8 + lane) = (qi as i8) as u8;
        b32 += NW;
    }
}

/// Fused `n_splits == 1` pipelined decode attention (`head_dim = 256`) outputting `ActQ8`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_decode_attn_pipe_q8_d256(
    out_act: *mut u8,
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
) {
    let sm_ptr: u64;
    let sm_s: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_pipe_q8_smem_256[32768];",
        "cvta.shared.u64 {0}, gmm_pipe_q8_smem_256;",
        "mov.u32 {1}, gmm_pipe_q8_smem_256;",
        out(reg64) sm_ptr,
        out(reg32) sm_s,
    );
    decode_attn_pipe_q8::<8, 4, 2, 4>(
        out_act,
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
        sm_ptr as *mut f32,
        sm_s,
    );
}

/// Fused `n_splits == 1` pipelined decode attention (`head_dim = 512`) outputting `ActQ8`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn gemma_decode_attn_pipe_q8_d512(
    out_act: *mut u8,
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
) {
    let sm_ptr: u64;
    let sm_s: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 gmm_pipe_q8_smem_512[32896];",
        "cvta.shared.u64 {0}, gmm_pipe_q8_smem_512;",
        "mov.u32 {1}, gmm_pipe_q8_smem_512;",
        out(reg64) sm_ptr,
        out(reg32) sm_s,
    );
    decode_attn_pipe_q8::<16, 8, 1, 4>(
        out_act,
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
        sm_ptr as *mut f32,
        sm_s,
    );
}
