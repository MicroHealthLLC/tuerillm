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
