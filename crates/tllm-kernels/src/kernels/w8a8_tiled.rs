//! Shared-memory-staged, warp-specialized int8 tensor-core GEMM for LARGE `m` (prefill),
//! `sm_80+` only (`mma.sync` / `ldmatrix` / named barriers — nothing sm_89-specific).
//!
//! `y[m, n_out] = x[m, n_in] · Wᵀ` with `Q8_0` / `MXFP4` GGUF weights and `ActQ8` (40-byte
//! `{f32 d, i32 sum, i8[32]}`) pre-quantized activations — the same contract as the
//! register-direct `w8a8_mma_core` in `lib.rs`, which stays the small-`m` path.
//!
//! Orientation matches `w8a8_mma_core`: weight rows are the `mma` M side, tokens the N side,
//! so both operands are K-contiguous and both fragments come from non-transposed `ldmatrix`
//! (`b16` view of int8: lane `l` gets bytes `4·(l%4)..+3` of row `l/4`, exactly the
//! `m16n8k32.s8` fragment layout).
//!
//! CTA = `NC` consumer warps + `NP` producer warps; tile `BM = WM·RT·16` weight rows ×
//! `BN = (NC/WM)·NT·8` tokens; K step (stage) = 64 = two GGUF blocks; a ring of `ST` stages
//! in dynamic shared memory, each `(BM + BN)` rows of [`STRIDE`] bytes + `2·(BM + BN)` f32
//! scales.
//! * Producers own a fixed slice of the stage's rows. Per stage they store the raw slabs
//!   (prefetched two stages earlier with `ld.global.nc.v4` into registers — ~1.8× the
//!   L2→SM throughput of `cp.async` on Ada) and convert them in place: Q8_0 quants are only
//!   2-byte aligned (funnel shifts), MXFP4 nibbles expand to exact `2·E2M1` int8 via `prmt`
//!   lookups (scale `e8m0/2`), `ActQ8` quants drop their 8-byte header. Then `bar.arrive
//!   FULL[slot]`.
//! * Consumers `bar.sync FULL[slot]`, run `RT·NT` `mma.m16n8k32.s8` per block from
//!   conflict-free `ldmatrix.x4`, scale each block's int32 partial by `d_w·d_a` into f32
//!   accumulators (exact int→f32 via the `1.5·2²³` magic, see [`mma_s8_magic`]), and
//!   `bar.arrive EMPTY[slot]`.
//!
//! Preconditions (checked by the host): `n_in % 64 == 0`; `w` / `x_act` 16-byte aligned.
//! Any `m`, `n_out`: tails are zero-filled on load and masked on store.
//! Launch: `block = (32·(NC+NP), 1, 1)`, `grid = (ceil(m / BN), ceil(n_out / BM), 1)` (tokens
//! fastest, so co-resident CTAs share weight tiles in L2), dynamic smem `ST·(BM+BN)·88` bytes
//! (mirrored by the host's `W8A8_TILED`). `.maxntid` / `.minnctapersm` are patched into the PTX
//! by `build-ptx.sh` so ptxas caps registers for the 512-thread CTA.

// `w8t_unroll!` emits constant-index arms that are dead for small limits (guarded by `if i < LIM`).
#![allow(unconditional_panic)]

use crate::math;
use core::arch::nvptx::*;

/// Expand `$body` for the constant indices `0..16` that are `< $lim` (forces full unrolling so
/// fragment / accumulator arrays stay in registers instead of spilling to `.local`).
macro_rules! w8t_unroll {
    ($i:ident < 2 => $body:block) => { w8t_unroll!(@go $i, 2, $body; 0 1) };
    ($i:ident < 4 => $body:block) => { w8t_unroll!(@go $i, 4, $body; 0 1 2 3) };
    ($i:ident < 5 => $body:block) => { w8t_unroll!(@go $i, 5, $body; 0 1 2 3 4) };
    ($i:ident < 8 => $body:block) => { w8t_unroll!(@go $i, 8, $body; 0 1 2 3 4 5 6 7) };
    // Generic bound: expands 8 guarded copies (keeps macro expansion — and rustc's memory —
    // small when these nest); the bound is checked at compile time.
    ($i:ident < $lim:expr => $body:block) => {
        const { assert!($lim <= 8) };
        w8t_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7)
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
fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "prmt.b32 {r}, {a}, {b}, {s};",
            r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, s = in(reg32) sel,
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

/// Decode 4 MXFP4 nibbles (selector nibbles `q & 0xffff`, one per output byte) to exact
/// `2·E2M1` int8: magnitude via a 3-bit `prmt` lookup, sign via a second (negated) table,
/// picked per byte by a sign mask built from bit 3 of each nibble.
#[inline(always)]
fn mxfp4_lut4(q: u32) -> u32 {
    const POS0: u32 = 0x0302_0100; // 0, 1, 2, 3
    const POS1: u32 = 0x0c08_0604; // 4, 6, 8, 12
    const NEG0: u32 = 0xfdfe_ff00; // 0, -1, -2, -3
    const NEG1: u32 = 0xf4f8_fafc; // -4, -6, -8, -12
    let sel = q & 0x7777;
    let pos = prmt(POS0, POS1, sel);
    let neg = prmt(NEG0, NEG1, sel);
    let mask = prmt(0x0000_ff00, 0, (q >> 3) & 0x1111);
    (pos & !mask) | (neg & mask)
}

/// 16 raw MXFP4 bytes (4 words; low nibbles = elements 0..15, high = 16..31) → 8 int8 words
/// in element order.
#[inline(always)]
fn mxfp4_expand(raw: [u32; 4]) -> [u32; 8] {
    let mut o = [0u32; 8];
    w8t_unroll!(i < 4 => {
        // Nibble order in `raw[i]`: lo(j), hi(j), lo(j+1), hi(j+1), ... (j = 4i).
        let a = mxfp4_lut4(raw[i]); // [v(j), v(j+16), v(j+1), v(j+17)]
        let b = mxfp4_lut4(raw[i] >> 16); // [v(j+2), v(j+18), v(j+3), v(j+19)]
        o[i] = prmt(a, b, 0x6420);
        o[4 + i] = prmt(a, b, 0x7531);
    });
    o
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

/// Streaming (evict-first) f32 store: the GEMM output is written once and must not push the
/// re-read weight/activation tiles out of L2.
#[inline(always)]
unsafe fn st_cs(p: *mut f32, v: f32) {
    core::arch::asm!("st.global.cs.f32 [{p}], {v};", p = in(reg64) p, v = in(reg32) v.to_bits(), options(nostack));
}

#[inline(always)]
unsafe fn atom_add_f32(p: *mut f32, v: f32) {
    let _old: f32;
    core::arch::asm!(
        "atom.global.add.f32 {old}, [{p}], {v};",
        old = out(reg32) _old,
        p = in(reg64) p,
        v = in(reg32) v,
        options(nostack),
    );
}

/// Named-barrier helpers (`bar.sync` / `bar.arrive` with an explicit thread count).
#[inline(always)]
unsafe fn bar_sync(id: u32, n: u32) {
    core::arch::asm!("bar.sync {i}, {n};", i = in(reg32) id, n = in(reg32) n, options(nostack));
}

#[inline(always)]
unsafe fn bar_arrive(id: u32, n: u32) {
    core::arch::asm!("bar.arrive {i}, {n};", i = in(reg32) id, n = in(reg32) n, options(nostack));
}

/// GEMM body (see the module docs). Stage hand-off uses named barriers: `FULL[slot]`
/// (producers arrive after converting, consumers sync) and `EMPTY[slot]` (consumers arrive
/// after their mma, producers sync before refilling). `LAG` = 16-byte global pieces per
/// producer lane per stage (`>= ceil(5·(BM+BN) / (32·NP))`). `MX`: weights are MXFP4.
/// When `sorted` is non-null, operates as a MoE 32-pair tile (`row_base` from `blockIdx.x`,
/// `tok_base = 0`, `m = cnt <= BN`): `mode == 0` reads `x_act[sorted[start + t] / act_div]`
/// and writes `y[start + t]`; `mode == 1` reads `x_act[start + t]` and either writes
/// `y[sorted[start + t]]` (`top_w == null`) or atomically adds `val * top_w[pr]` into
/// `y[(pr / act_div) * n_out + col]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn w8a8_tiled_body<
    const NC: usize,
    const NP: usize,
    const WM: usize,
    const RT: usize,
    const NT: usize,
    const ST: usize,
    const LAG: usize,
    const MX: bool,
>(
    sbase: u32,
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    tok_base: u32,
    row_base: u32,
    sorted: *const u32,
    start: u32,
    top_w: *const f32,
    act_div: u32,
    mode: u32,
) {
    let bm: usize = WM * RT * 16;
    let bn: usize = (NC / WM) * NT * 8;
    let nthr = ((NC + NP) * 32) as u32;
    let stage_bytes = ((bm + bn) * (STRIDE + 8)) as u32;
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = tid & 31;
    let nblk = (n_in >> 5) as usize;
    let ns = nblk / 2;
    let full = |slot: usize| 1 + slot as u32;
    let empty = |slot: usize| (1 + ST + slot) as u32;

    // Scale arrays are permuted so each consumer lane's 2·RT weight scales (rows
    // rt·16 + group + {0, 8}) and 2·NT activation scales (tokens nt·8 + 2·tig + {0, 1}) are
    // contiguous: a couple of `ld.shared.v4` per K block instead of 3·(RT + NT) scalar loads.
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
        let mxfp4 = MX;
        let slab: usize = if mxfp4 { 34 } else { 68 };
        let ppr_a: usize = if mxfp4 { 3 } else { 5 };
        let row_bytes = nblk * slab / 2;
        let act_stride = nblk * 40;
        let w_end = n_out as usize * row_bytes;
        let ra_n = bm / NP; // weight rows per producer warp
        let rb_n = bn / NP; // tokens per producer warp
        let a0 = pw * ra_n;
        let b0 = pw * rb_n;
        let pa = ra_n * ppr_a;
        let pieces = pa + rb_n * 5;
        let ln = lane as usize;

        macro_rules! ldg_stage {
            ($s:expr, $r:ident) => {{
                let s: usize = $s;
                w8t_unroll!(i < LAG => {
                    let p = ln + 32 * i;
                    $r[i] = [0; 4];
                    if p < pa {
                        let r = p / ppr_a;
                        let k = p - r * ppr_a;
                        let gr = row_base + (a0 + r) as u32;
                        if gr < n_out {
                            let start_b = gr as usize * row_bytes + s * slab;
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
                            let src_row = if sorted.is_null() {
                                gt as usize
                            } else if mode == 0 {
                                let pr = *sorted.add((start + gt) as usize);
                                (pr / act_div) as usize
                            } else {
                                (start + gt) as usize
                            };
                            $r[i] = ldg_v4(x_act.add(src_row * act_stride + s * 80 + k * 16));
                        }
                    }
                });
            }};
        }
        macro_rules! sts_stage {
            ($s:expr, $r:ident) => {{
                let s: usize = $s;
                let st = sbase + (s % ST) as u32 * stage_bytes;
                w8t_unroll!(i < LAG => {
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
                    let shift = ((row_base as usize + row) * row_bytes + s * slab) & 15;
                    let (q, d) = if !do_a {
                        ([0u32; 8], 0.0)
                    } else if mxfp4 {
                        let o = shift + 17 * j;
                        let wb = rb + (o & !3) as u32;
                        let sub = (o & 3) as u32;
                        let mut wv = [0u32; 5];
                        w8t_unroll!(i < 5 => { wv[i] = lds_u32(wb + 4 * i as u32); });
                        let e = (wv[0] >> (8 * sub)) & 0xff;
                        let sh = 8 * (sub + 1);
                        let mut rq = [0u32; 4];
                        w8t_unroll!(i < 4 => { rq[i] = shf_r_clamp(wv[i], wv[i + 1], sh); });
                        (mxfp4_expand(rq), 0.5 * math::e8m0_to_f32(e as u8))
                    } else {
                        let wb = rb + ((shift + 34 * j) & !3) as u32;
                        let sh = if j == 0 { 16 } else { 32 };
                        let mut wv = [0u32; 9];
                        w8t_unroll!(i < 8 => { wv[i] = lds_u32(wb + 4 * i as u32); });
                        wv[8] = lds_u32(wb + 32);
                        let mut q = [0u32; 8];
                        w8t_unroll!(i < 8 => { q[i] = shf_r_clamp(wv[i], wv[i + 1], sh); });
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
        w8t_unroll!(kk < 2 => {
            let kk = kk as u32;
            let mut a = [[0u32; 4]; RT];
            w8t_unroll!(rt < RT => {
                a[rt] = ldsm_x4(abase + a_off + (rt * 16 * STRIDE) as u32 + 32 * kk);
            });
            let mut swv = [0u32; 16];
            w8t_unroll!(v < 4 => {
                if v * 4 < 2 * RT {
                    let x = lds_v4(abase + sw_off + ((kk as usize * bm + 4 * v) * 4) as u32);
                    w8t_unroll!(e < 4 => { swv[4 * v + e] = x[e]; });
                }
            });
            let mut b = [[0u32; 2]; NT];
            w8t_unroll!(np < NT / 2 => {
                let r = ldsm_x4(bbase + b_off + (np * 16 * STRIDE) as u32 + 32 * kk);
                b[2 * np] = [r[0], r[1]];
                b[2 * np + 1] = [r[2], r[3]];
            });
            let mut sxv = [0u32; 16];
            w8t_unroll!(v < 4 => {
                if v * 4 < 2 * NT {
                    let x = lds_v4(abase + sx_off + ((kk as usize * bn + 4 * v) * 4) as u32);
                    w8t_unroll!(e < 4 => { sxv[4 * v + e] = x[e]; });
                }
            });
            let sw: [[f32; 2]; RT] = core::array::from_fn(|rt| [f32::from_bits(swv[2 * rt]), f32::from_bits(swv[2 * rt + 1])]);
            let sx: [[f32; 2]; NT] = core::array::from_fn(|nt| [f32::from_bits(sxv[2 * nt]), f32::from_bits(sxv[2 * nt + 1])]);
            w8t_unroll!(rt < RT => {
                w8t_unroll!(nt < NT => {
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

    let n_out_us = n_out as usize;
    let store_pair = |gt: u32, r_lo: u32, v_lo: f32, v_hi: f32| {
        if gt >= m {
            return;
        }
        if sorted.is_null() {
            let yp = y.add(gt as usize * n_out_us);
            if r_lo < n_out {
                st_cs(yp.add(r_lo as usize), v_lo);
            }
            if r_lo + 8 < n_out {
                st_cs(yp.add(r_lo as usize + 8), v_hi);
            }
        } else if mode == 0 {
            let yp = y.add((start + gt) as usize * n_out_us);
            if r_lo < n_out {
                st_cs(yp.add(r_lo as usize), v_lo);
            }
            if r_lo + 8 < n_out {
                st_cs(yp.add(r_lo as usize + 8), v_hi);
            }
        } else {
            let pr = *sorted.add((start + gt) as usize);
            if top_w.is_null() {
                let yp = y.add(pr as usize * n_out_us);
                if r_lo < n_out {
                    st_cs(yp.add(r_lo as usize), v_lo);
                }
                if r_lo + 8 < n_out {
                    st_cs(yp.add(r_lo as usize + 8), v_hi);
                }
            } else {
                let wgt = *top_w.add(pr as usize);
                let yp = y.add((pr / act_div) as usize * n_out_us);
                if r_lo < n_out {
                    atom_add_f32(yp.add(r_lo as usize), v_lo * wgt);
                }
                if r_lo + 8 < n_out {
                    atom_add_f32(yp.add(r_lo as usize + 8), v_hi * wgt);
                }
            }
        }
    };
    w8t_unroll!(rt < RT => {
        let r_lo = row_base + (row0 + rt * 16) as u32 + group;
        w8t_unroll!(nt < NT => {
            let t0 = tok_base + (tok0 + nt * 8) as u32 + tig * 2;
            let v = acc[rt][nt];
            store_pair(t0, r_lo, v[0], v[2]);
            store_pair(t0 + 1, r_lo, v[1], v[3]);
        });
    });
}

macro_rules! w8t_entry {
    ($name:ident, $nc:literal, $np:literal, $wm:literal, $rt:literal, $nt:literal, $st:literal, $lag:literal) => {
        /// Smem-staged, warp-specialized int8 tensor-core prefill GEMM (see [`w8a8_tiled_body`]).
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
            ty: u32,
        ) {
            let s: u32;
            core::arch::asm!("mov.u32 {0}, tllm_w8t_smem;", out(reg32) s);
            let bn: u32 = (($nc / $wm) * $nt * 8) as u32;
            let bm: u32 = ($wm * $rt * 16) as u32;
            let tok_base = _block_idx_x() as u32 * bn;
            let row_base = _block_idx_y() as u32 * bm;
            if ty == 39 {
                w8a8_tiled_body::<$nc, $np, $wm, $rt, $nt, $st, $lag, true>(
                    s,
                    y,
                    w,
                    x_act,
                    m,
                    n_in,
                    n_out,
                    tok_base,
                    row_base,
                    core::ptr::null(),
                    0,
                    core::ptr::null(),
                    1,
                    0,
                );
            } else {
                w8a8_tiled_body::<$nc, $np, $wm, $rt, $nt, $st, $lag, false>(
                    s,
                    y,
                    w,
                    x_act,
                    m,
                    n_in,
                    n_out,
                    tok_base,
                    row_base,
                    core::ptr::null(),
                    0,
                    core::ptr::null(),
                    1,
                    0,
                );
            }
        }
    };
}

// Dynamic shared memory must be declared at module scope in PTX (`.extern` is illegal inside a
// function body); like CUDA's `extern __shared__`, every entry's dynamic smem starts at it.
core::arch::global_asm!(".extern .shared .align 128 .b8 tllm_w8t_smem[];");

// Args: consumer warps, producer warps, WM, RT, NT, stages, LAG. All are 512-thread CTAs
// (8 consumer warps + 8 producer warps), one CTA per SM.
// 128 rows × 128 tokens, 4 stages: 88 KB smem — the large-m workhorse.
w8t_entry!(gemm_w8a8_tiled_128x128, 8, 8, 2, 4, 4, 4, 5);
// 128 rows × 64 tokens, 4 stages: 66 KB smem — more CTAs when the 128×128 grid is under a wave.
w8t_entry!(gemm_w8a8_tiled_128x64, 8, 8, 4, 2, 4, 4, 4);
// 128 rows × 32 tokens, 4 stages: 55 KB smem — medium batch (`m = 17..48`, e.g. 32-user decode!).
w8t_entry!(gemm_w8a8_tiled_128x32, 8, 8, 4, 2, 2, 4, 4);

/// MoE expert-tiled warp-specialized `ld.global.nc.v4` + `ldmatrix.x4` + `mma_s8_magic` GEMM:
/// 128 rows × 32 pairs (`56,320` B dynamic smem), `grid = (ceil(n_out / 128), max_tiles, 1)`, `block = 512`.
/// When `mode == 1` and `top_w != null`, multiplies by `top_w[pr]` and atomically accumulates
/// directly into `y[(pr / act_div) * n_out + col]`, eliminating `ypair` and `moe_pair_reduce`!
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn moe_w8a8_tiled_128x32(
    y: *mut f32,
    w_ptrs: *const u64,
    x_act: *const u8,
    sorted: *const u32,
    tiles: *const u32,
    top_w: *const f32,
    n_in: u32,
    n_out: u32,
    ty: u32,
    act_div: u32,
    mode: u32,
) {
    let t = _block_idx_y() as usize;
    let e = *tiles.add(3 * t);
    if e == u32::MAX {
        return;
    }
    let start = *tiles.add(3 * t + 1);
    let cnt = *tiles.add(3 * t + 2);
    let w = *w_ptrs.add(e as usize) as *const u8;
    let row_base = _block_idx_x() as u32 * 128;
    let s: u32;
    core::arch::asm!("mov.u32 {0}, tllm_w8t_smem;", out(reg32) s);
    if ty == 39 {
        w8a8_tiled_body::<8, 8, 4, 2, 2, 4, 4, true>(
            s, y, w, x_act, cnt, n_in, n_out, 0, row_base, sorted, start, top_w, act_div, mode,
        );
    } else {
        w8a8_tiled_body::<8, 8, 4, 2, 2, 4, 4, false>(
            s, y, w, x_act, cnt, n_in, n_out, 0, row_base, sorted, start, top_w, act_div, mode,
        );
    }
}

// =============================================================================================
// All-Consumer 8-Warp (256-thread, 2 CTAs/SM, `cp.async.cg` + `ldmatrix.x4`) W8A8 GEMMs
// =============================================================================================
//
// Upgrades the 16-warp (8 producer + 8 consumer, 55-88 KB smem = 1 CTA/SM) warp-specialized
// kernel above using the proven all-consumer pattern from `gemma_mm_repacked_128x64`:
// * 256 threads (8 warps), ALL 8 warps issue 16-byte `cp.async.cg.shared.global` DMA directly
//   from raw GGUF `Q8_0` / `MXFP4` weights and `ActQ8` activations into a 2-stage raw SMEM ring
//   (0 prefetch registers -> 0B register spill at 2 CTAs/SM!).
// * Each thread unpacks EXACTLY ONE 32-element weight block (`128 rows × 2 blocks = 256 threads`,
//   zero `SHFL`, zero `brx.idx`!) and warps 0..3 unpack `ActQ8` into a 1-stage XOR-swizzled
//   compute buffer (`comp`: `13,824 B` for `128x64`, `11,520 B` for `128x32`).
// * ALL 8 warps then run `gemma_mm_repacked_128x64`'s exact conflict-free `ldmatrix.x4` +
//   `mma.sync.m16n8k32.s8` inner loop while `cp.async.cg` prefetches `s + 2` in hardware!
// * Total SMEM per CTA (all `<= 43.5 KiB` -> **2 CTAs/SM** on sm_80, sm_86, sm_89!):
//   - `Q8_0` `128x64`: `2 * 15,360 + 13,824 = 44,544 B` (`43.5 KiB`)
//   - `MXFP4` `128x64`: `2 * 11,264 + 13,824 = 36,352 B` (`35.5 KiB`)
//   - `Q8_0` `128x32`: `2 * 12,800 + 11,520 = 37,120 B` (`36.25 KiB`)
//   - `MXFP4` `128x32`: `2 * 8,704 + 11,520 = 28,928 B` (`28.25 KiB`)

#[inline(always)]
unsafe fn cp_async_cg_16_n(smem_addr: u32, gmem_ptr: *const u8, src_bytes: u32) {
    core::arch::asm!(
        "cp.async.cg.shared.global [{s}], [{g}], 16, {z};",
        s = in(reg32) smem_addr,
        g = in(reg64) gmem_ptr,
        z = in(reg32) src_bytes,
        options(nostack),
    );
}

#[inline(always)]
unsafe fn cp_async_ca_8_n(smem_addr: u32, gmem_ptr: *const u8, src_bytes: u32) {
    core::arch::asm!(
        "cp.async.ca.shared.global [{s}], [{g}], 8, {z};",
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
fn udiv32(a: u32, b: u32) -> u32 {
    a.checked_div(b).unwrap_or(0)
}

#[inline(always)]
fn urem32(a: u32, b: u32) -> u32 {
    a.checked_rem(b).unwrap_or(0)
}

/// 2D L2-swizzled `(tile_n, tile_m)` CTA coordinates (8-row M-groups) for Q8_0 `128×128` GEMM.
#[inline(always)]
unsafe fn swizzle_2d_ac() -> (u32, u32) {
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

#[inline(always)]
unsafe fn sts_u32x2(addr: u32, v0: u32, v1: u32) {
    core::arch::asm!(
        "st.shared.v2.b32 [{a}], {{{x},{y}}};",
        a = in(reg32) addr, x = in(reg32) v0, y = in(reg32) v1,
        options(nostack),
    );
}

/// Bounds-checked 16-byte global load for Q8_0 (`w_end` is always a multiple of 4B).
#[inline(always)]
unsafe fn ldg_v4_q8_safe(w: *const u8, off: usize, w_end: usize) -> [u32; 4] {
    if off + 16 <= w_end {
        return ldg_v4(w.add(off));
    }
    if off >= w_end {
        return [0u32; 4];
    }
    let r0 = if off + 4 <= w_end { ldg_u32(w.add(off)) } else { 0 };
    let r1 = if off + 8 <= w_end { ldg_u32(w.add(off + 4)) } else { 0 };
    let r2 = if off + 12 <= w_end { ldg_u32(w.add(off + 8)) } else { 0 };
    [r0, r1, r2, 0]
}

#[inline(always)]
unsafe fn ldg_u16(p: *const u8) -> u32 {
    let a: u16;
    core::arch::asm!("ld.global.nc.u16 {a}, [{p}];", a = out(reg16) a, p = in(reg64) p, options(readonly, nostack));
    a as u32
}

/// Loop-free bounds-checked 16-byte global load for MXFP4 (`w_end` is always a multiple of 2B).
#[inline(always)]
unsafe fn ldg_v4_mx_safe(w: *const u8, off: usize, w_end: usize) -> [u32; 4] {
    if off + 16 <= w_end {
        return ldg_v4(w.add(off));
    }
    if off >= w_end {
        return [0u32; 4];
    }
    let ld_w = |p: usize| -> u32 {
        if p + 4 <= w_end {
            ldg_u32(w.add(p))
        } else if p + 2 <= w_end {
            ldg_u16(w.add(p))
        } else {
            0
        }
    };
    [ld_w(off), ld_w(off + 4), ld_w(off + 8), ld_w(off + 12)]
}

/// Low-register, zero-`SELP` unpack of one weight block (`uj ∈ {0, 1}`) from 16B-aligned `u_raw_a`
/// (`80 B` Q8_0 or `48 B` MXFP4) into XOR-swizzled `comp_A` + `f32` `comp_Asc` (`0B` spill!).
#[inline(always)]
unsafe fn unpack_weight_blk_v4<const MX: bool>(
    u_raw_a: u32,
    shift: u32,
    uj: usize,
    u_comp_a0: u32,
    u_comp_a1: u32,
    u_comp_asc: u32,
) {
    if MX {
        let o = shift + (17 * uj) as u32;
        let wb = u_raw_a + (o & !3);
        let sub = o & 3;
        let w0 = lds_u32(wb);
        let w1 = lds_u32(wb + 4);
        let w2 = lds_u32(wb + 8);
        let w3 = lds_u32(wb + 12);
        let w4 = lds_u32(wb + 16);
        let e = (w0 >> (sub << 3)) & 0xff;
        let sh = (sub + 1) << 3;
        let rq = [shf_r_clamp(w0, w1, sh), shf_r_clamp(w1, w2, sh), shf_r_clamp(w2, w3, sh), shf_r_clamp(w3, w4, sh)];
        let q = mxfp4_expand(rq);
        sts_v4(u_comp_a0, [q[0], q[1], q[2], q[3]]);
        sts_v4(u_comp_a1, [q[4], q[5], q[6], q[7]]);
        let d = 0.5 * math::e8m0_to_f32(e as u8);
        sts_u32(u_comp_asc, d.to_bits());
    } else if uj == 0 {
        let wb = u_raw_a + shift;
        let w0 = lds_u32(wb);
        let d = f16_bits_to_f32(w0 & 0xffff);
        sts_u32(u_comp_asc, d.to_bits());
        let w1 = lds_u32(wb + 4);
        let w2 = lds_u32(wb + 8);
        let w3 = lds_u32(wb + 12);
        let w4 = lds_u32(wb + 16);
        sts_v4(
            u_comp_a0,
            [shf_r_clamp(w0, w1, 16), shf_r_clamp(w1, w2, 16), shf_r_clamp(w2, w3, 16), shf_r_clamp(w3, w4, 16)],
        );
        let w5 = lds_u32(wb + 20);
        let w6 = lds_u32(wb + 24);
        let w7 = lds_u32(wb + 28);
        let w8 = lds_u32(wb + 32);
        sts_v4(
            u_comp_a1,
            [shf_r_clamp(w4, w5, 16), shf_r_clamp(w5, w6, 16), shf_r_clamp(w6, w7, 16), shf_r_clamp(w7, w8, 16)],
        );
    } else {
        let wb = u_raw_a + shift + 32;
        let d = f16_bits_to_f32(lds_u32(wb) >> 16);
        sts_v4(u_comp_a0, [lds_u32(wb + 4), lds_u32(wb + 8), lds_u32(wb + 12), lds_u32(wb + 16)]);
        sts_v4(u_comp_a1, [lds_u32(wb + 20), lds_u32(wb + 24), lds_u32(wb + 28), lds_u32(wb + 32)]);
        sts_u32(u_comp_asc, d.to_bits());
    }
}

/// Zero-bank-conflict `lds_v4` unpack of one 80B `ActQ8` token (both blocks) into XOR-swizzled `comp_B`.
#[inline(always)]
unsafe fn unpack_act_row_v4(raw_b_row: u32, comp_b_row: u32, ut_swiz: usize, comp_bsc_row: u32) {
    let v0 = lds_v4(raw_b_row);
    let v1 = lds_v4(raw_b_row + 16);
    let v2 = lds_v4(raw_b_row + 32);
    let v3 = lds_v4(raw_b_row + 48);
    let v4 = lds_v4(raw_b_row + 64);
    sts_v4(comp_b_row + ((0 ^ ut_swiz) * 16) as u32, [v0[2], v0[3], v1[0], v1[1]]);
    sts_v4(comp_b_row + ((1 ^ ut_swiz) * 16) as u32, [v1[2], v1[3], v2[0], v2[1]]);
    sts_v4(comp_b_row + ((2 ^ ut_swiz) * 16) as u32, v3);
    sts_v4(comp_b_row + ((3 ^ ut_swiz) * 16) as u32, v4);
    sts_u32x2(comp_bsc_row, v0[0], v2[2]);
}

/// Upgraded warp-specialized `128 × 128` dense W8A8 GEMM (8 producer + 8 consumer warps,
/// 4 stages, 2-stage `ldg_v4` prefetch with exact `LAG = 4 (MX) / 5 (Q8)`, half-warp-aligned
/// zero-divergence producer unpack, paired `I2F` `mma_s8_zero_i32` consumer).
/// `SWIZZLE = true` (8-row M-groups) for Q8_0 (`0B` spill, +14–19% over baseline);
/// `SWIZZLE = false` (tokens-fastest) for MXFP4 (maximizes L2 weight reuse across waves).
#[inline(always)]
unsafe fn w8a8_ws_128x128_body<const MX: bool, const LAG: usize, const SWIZZLE: bool>(
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    const NC: usize = 8;
    const NP: usize = 8;
    const WM: usize = 2;
    const RT: usize = 4;
    const NT: usize = 4;
    const ST: usize = 4;
    let bm: usize = 128;
    let bn: usize = 128;
    let nthr: u32 = 512;
    let stage_bytes = ((bm + bn) * (STRIDE + 8)) as u32;

    let sbase: u32;
    core::arch::asm!("mov.u32 {0}, tllm_w8t_smem;", out(reg32) sbase);

    let (tok_base, row_base) = if SWIZZLE {
        let (tile_n, tile_m) = swizzle_2d_ac();
        (tile_n * 128, tile_m * 128)
    } else {
        (_block_idx_x() as u32 * 128, _block_idx_y() as u32 * 128)
    };

    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = tid & 31;
    let nblk = (n_in >> 5) as usize;
    let ns = nblk / 2;
    let full = |slot: usize| 1 + slot as u32;
    let empty = |slot: usize| (1 + ST + slot) as u32;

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
        let pw = wid as usize - NC;
        let slab: usize = if MX { 34 } else { 68 };
        let ppr_a: usize = if MX { 3 } else { 5 };
        let row_bytes = ns * slab;
        let act_stride = nblk * 40;
        let w_end = n_out as usize * row_bytes;
        let ra_n = bm / NP; // 16
        let rb_n = bn / NP; // 16
        let a0 = pw * ra_n;
        let b0 = pw * rb_n;
        let pa = ra_n * ppr_a; // 48 (MX, LAG=4) or 80 (Q8, LAG=5); pieces = 32 * LAG exactly!
        let ln = lane as usize;

        // Half-warp-aligned unpack mapping (`rl = ln & 15`, `j = ln >> 4`): zero divergence on `j == 0`!
        let rl = ln & 15;
        let j = ln >> 4;
        let row = a0 + rl;
        let brow = bm + b0 + rl;
        let sw_dst_off = ((bm + bn) * STRIDE + (j * bm + sw_pos(row)) * 4) as u32;
        let sx_dst_off = ((bm + bn) * STRIDE + 2 * bm * 4 + (j * bn + sx_pos(brow - bm)) * 4) as u32;

        macro_rules! ldg_stage {
            ($s:expr, $r:ident) => {{
                let s: usize = $s;
                w8t_unroll!(i < LAG => {
                    let p = ln + 32 * i;
                    $r[i] = [0; 4];
                    if p < pa {
                        let r = p / ppr_a;
                        let k = p - r * ppr_a;
                        let gr = row_base + (a0 + r) as u32;
                        if gr < n_out {
                            let start_b = gr as usize * row_bytes + s * slab;
                            let off = (start_b & !15) + k * 16;
                            $r[i] = if s + 1 == ns {
                                if MX { ldg_v4_mx_safe(w, off, w_end) } else { ldg_v4_q8_safe(w, off, w_end) }
                            } else {
                                ldg_v4(w.add(off))
                            };
                        }
                    } else {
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
                w8t_unroll!(i < LAG => {
                    let p = ln + 32 * i;
                    if p < pa {
                        let r = p / ppr_a;
                        let k = p - r * ppr_a;
                        sts_v4(st + ((a0 + r) * STRIDE + k * 16) as u32, $r[i]);
                    } else {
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
                let rb = st + (row * STRIDE) as u32;
                let shift = ((row_base as usize + row) * row_bytes + s * slab) & 15;
                let (q, d) = if MX {
                    let o = shift + 17 * j;
                    let wb = rb + (o & !3) as u32;
                    let sub = (o & 3) as u32;
                    let w0 = lds_u32(wb);
                    let w1 = lds_u32(wb + 4);
                    let w2 = lds_u32(wb + 8);
                    let w3 = lds_u32(wb + 12);
                    let w4 = lds_u32(wb + 16);
                    let e = (w0 >> (8 * sub)) & 0xff;
                    let sh = 8 * (sub + 1);
                    let rq = [
                        shf_r_clamp(w0, w1, sh),
                        shf_r_clamp(w1, w2, sh),
                        shf_r_clamp(w2, w3, sh),
                        shf_r_clamp(w3, w4, sh),
                    ];
                    (mxfp4_expand(rq), 0.5 * math::e8m0_to_f32(e as u8))
                } else if j == 0 {
                    let wb = rb + shift as u32;
                    let w0 = lds_u32(wb);
                    let w1 = lds_u32(wb + 4);
                    let w2 = lds_u32(wb + 8);
                    let w3 = lds_u32(wb + 12);
                    let w4 = lds_u32(wb + 16);
                    let w5 = lds_u32(wb + 20);
                    let w6 = lds_u32(wb + 24);
                    let w7 = lds_u32(wb + 28);
                    let w8 = lds_u32(wb + 32);
                    let q = [
                        shf_r_clamp(w0, w1, 16),
                        shf_r_clamp(w1, w2, 16),
                        shf_r_clamp(w2, w3, 16),
                        shf_r_clamp(w3, w4, 16),
                        shf_r_clamp(w4, w5, 16),
                        shf_r_clamp(w5, w6, 16),
                        shf_r_clamp(w6, w7, 16),
                        shf_r_clamp(w7, w8, 16),
                    ];
                    (q, f16_bits_to_f32(w0 & 0xffff))
                } else {
                    let wb = rb + (shift + 32) as u32;
                    let d = f16_bits_to_f32(lds_u32(wb) >> 16);
                    let q = [
                        lds_u32(wb + 4),
                        lds_u32(wb + 8),
                        lds_u32(wb + 12),
                        lds_u32(wb + 16),
                        lds_u32(wb + 20),
                        lds_u32(wb + 24),
                        lds_u32(wb + 28),
                        lds_u32(wb + 32),
                    ];
                    (q, d)
                };
                let bb = st + (brow * STRIDE) as u32;
                let (bq0, bq1, db) = if j == 0 {
                    let v0 = lds_v4(bb);
                    let v1 = lds_v4(bb + 16);
                    let v2 = lds_v4(bb + 32);
                    ([v0[2], v0[3], v1[0], v1[1]], [v1[2], v1[3], v2[0], v2[1]], v0[0])
                } else {
                    let db1 = lds_u32(bb + 40);
                    (lds_v4(bb + 48), lds_v4(bb + 64), db1)
                };
                syncwarp();
                let oa = rb + (32 * j) as u32;
                sts_v4(oa, [q[0], q[1], q[2], q[3]]);
                sts_v4(oa + 16, [q[4], q[5], q[6], q[7]]);
                sts_u32(st + sw_dst_off, d.to_bits());
                let ob = bb + (32 * j) as u32;
                sts_v4(ob, bq0);
                sts_v4(ob + 16, bq1);
                sts_u32(st + sx_dst_off, db);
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

    // Consumer warps: paired `mma_s8_zero_i32` (`d0, d1` in flight together) with zero extra scale regs.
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
        w8t_unroll!(kk < 2 => {
            let kk = kk as u32;
            let mut b = [[0u32; 2]; NT];
            w8t_unroll!(np < 2 => {
                let r = ldsm_x4(bbase + b_off + (np * 16 * STRIDE) as u32 + 32 * kk);
                b[2 * np] = [r[0], r[1]];
                b[2 * np + 1] = [r[2], r[3]];
            });
            let sx0 = lds_v4(abase + sx_off + (kk as usize * bn * 4) as u32);
            let sx1 = lds_v4(abase + sx_off + ((kk as usize * bn + 4) * 4) as u32);
            let sx: [[f32; 2]; 4] = [
                [f32::from_bits(sx0[0]), f32::from_bits(sx0[1])],
                [f32::from_bits(sx0[2]), f32::from_bits(sx0[3])],
                [f32::from_bits(sx1[0]), f32::from_bits(sx1[1])],
                [f32::from_bits(sx1[2]), f32::from_bits(sx1[3])],
            ];
            let sw_k_base = abase + sw_off + (kk as usize * bm * 4) as u32;
            w8t_unroll!(rt < RT => {
                let a = ldsm_x4(abase + a_off + (rt * 16 * STRIDE) as u32 + 32 * kk);
                let sw_p = lds_u32x2(sw_k_base + (rt * 8) as u32);
                let sw_lo = f32::from_bits(sw_p[0]);
                let sw_hi = f32::from_bits(sw_p[1]);
                w8t_unroll!(np < 2 => {
                    let nt0 = 2 * np;
                    let nt1 = 2 * np + 1;
                    let d0 = mma_s8_zero_i32(a, b[nt0]);
                    let d1 = mma_s8_zero_i32(a, b[nt1]);
                    let c0 = &mut acc[rt][nt0];
                    c0[0] += (d0[0] as f32) * (sw_lo * sx[nt0][0]);
                    c0[1] += (d0[1] as f32) * (sw_lo * sx[nt0][1]);
                    c0[2] += (d0[2] as f32) * (sw_hi * sx[nt0][0]);
                    c0[3] += (d0[3] as f32) * (sw_hi * sx[nt0][1]);
                    let c1 = &mut acc[rt][nt1];
                    c1[0] += (d1[0] as f32) * (sw_lo * sx[nt1][0]);
                    c1[1] += (d1[1] as f32) * (sw_lo * sx[nt1][1]);
                    c1[2] += (d1[2] as f32) * (sw_hi * sx[nt1][0]);
                    c1[3] += (d1[3] as f32) * (sw_hi * sx[nt1][1]);
                });
            });
        });
        if s + ST < ns {
            bar_arrive(empty(slot), nthr);
        }
        s += 1;
    }

    let n_out_us = n_out as usize;
    w8t_unroll!(nt < NT => {
        let t0 = tok_base + (tok0 + nt * 8) as u32 + tig * 2;
        let ok0 = t0 < m;
        let ok1 = t0 + 1 < m;
        let yp0 = if ok0 { y.add(t0 as usize * n_out_us) } else { y };
        let yp1 = if ok1 { y.add((t0 + 1) as usize * n_out_us) } else { y };
        w8t_unroll!(rt < RT => {
            let r_lo = row_base + (row0 + rt * 16) as u32 + group;
            let v = acc[rt][nt];
            if ok0 {
                if r_lo < n_out { st_cs(yp0.add(r_lo as usize), v[0]); }
                if r_lo + 8 < n_out { st_cs(yp0.add(r_lo as usize + 8), v[2]); }
            }
            if ok1 {
                if r_lo < n_out { st_cs(yp1.add(r_lo as usize), v[1]); }
                if r_lo + 8 < n_out { st_cs(yp1.add(r_lo as usize + 8), v[3]); }
            }
        });
    });
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemm_w8a8_ws_q8_128x128(
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    w8a8_ws_128x128_body::<false, 5, true>(y, w, x_act, m, n_in, n_out);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemm_w8a8_ws_mx_128x128(
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    w8a8_ws_128x128_body::<true, 4, false>(y, w, x_act, m, n_in, n_out);
}

/// All-consumer 8-warp (256-thread, 2 CTAs/SM, 2-stage `cp.async.cg` raw ring + 1-stage
/// XOR-swizzled `ldmatrix.x4` compute tile) dense W8A8 GEMM body on raw `ActQ8` activations.
/// Supports `BM=128, BN=64 (RT=4, NT=2)` and `BM=128, BN=32 (RT=2, NT=2)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn w8a8_ac_dense_body<
    const BN: usize,
    const RT: usize,
    const MX: bool,
    const A_SLOTS: usize,
    const B_SLOTS: usize,
>(
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    const BM: usize = 128;
    const NT: usize = 2;
    const B_RAW_STRIDE: usize = 80;
    let a_ppr: usize = if MX { 3 } else { 5 };
    let a_raw_stride: usize = a_ppr * 16; // 48 (MX) or 80 (Q8)
    let a_chunks: usize = BM * a_ppr;
    let b_chunks: usize = BN * 5;

    let comp_a_off: u32 = 0;
    let comp_b_off: u32 = (BM * 64) as u32;
    let comp_asc_off: u32 = comp_b_off + (BN * 64) as u32;
    let comp_bsc_off: u32 = comp_asc_off + (BM * 8) as u32;
    let comp_bytes: u32 = comp_bsc_off + (BN * 8) as u32;

    let raw_b_off: u32 = (BM * a_raw_stride) as u32;
    let raw_stage_bytes: u32 = raw_b_off + (BN * B_RAW_STRIDE) as u32;

    let sbase: u32;
    core::arch::asm!("mov.u32 {0}, tllm_w8t_smem;", out(reg32) sbase);

    let tok_base = _block_idx_x() as u32 * (BN as u32);
    let row_base = _block_idx_y() as u32 * (BM as u32);

    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;

    let nblk = (n_in >> 5) as usize;
    let ns = nblk >> 1;
    let slab: usize = if MX { 34 } else { 68 };
    let row_bytes = ns * slab;
    let act_stride = nblk * 40;
    let w_end = n_out as usize * row_bytes;

    let mut a_rstart = [0u32; A_SLOTS];
    let mut a_c16_pack: u32 = 0;
    let mut a_ok_mask: u32 = 0;
    w8t_unroll!(i < A_SLOTS => {
        let p = tid + 256 * i;
        if p < a_chunks {
            let r = p / a_ppr;
            let c = p - r * a_ppr;
            let gr = row_base as usize + r;
            if gr < n_out as usize {
                a_ok_mask |= 1u32 << i;
                a_rstart[i] = (gr * row_bytes) as u32;
                a_c16_pack |= ((c * 16) as u32) << ((i & 3) * 8);
            }
        }
    });

    let mut b_base = [0u32; B_SLOTS];
    let mut b_ok_mask: u32 = 0;
    w8t_unroll!(i < B_SLOTS => {
        let p = tid + 256 * i;
        if p < b_chunks {
            let t = p / 5;
            let c = p - t * 5;
            let gt = tok_base + t as u32;
            if gt < m {
                b_ok_mask |= 1u32 << i;
                b_base[i] = (gt as usize * act_stride + c * 16) as u32;
            }
        }
    });

    let ur = tid & (BM - 1);
    let u_sh0 = (((row_base as usize + ur) * row_bytes) & 15) as u32;

    let wm_cnt: usize = BM / (RT * 16);
    let group = lane >> 2;
    let tig = lane & 3;
    let wm = wid & (wm_cnt - 1);
    let wn = wid >> (if wm_cnt == 2 { 1 } else { 2 });
    let row0 = wm * RT * 16;
    let tok0 = wn * NT * 8;

    let swiz_lane = (lane & 7) >> 1;
    let a_row_l = row0 + (lane & 7) + ((lane >> 3) & 1) * 8;
    let a_off_k0 = sbase + comp_a_off + (a_row_l * 64 + (((lane >> 4) ^ swiz_lane) * 16)) as u32;
    let b_tok_l = tok0 + (lane & 7) + (lane >> 4) * 8;
    let b_off_k0 = sbase + comp_b_off + (b_tok_l * 64 + ((((lane >> 3) & 1) ^ swiz_lane) * 16)) as u32;

    let asc_lane = sbase + comp_asc_off + ((row0 + group) * 8) as u32;
    let bsc_lane = sbase + comp_bsc_off + ((tok0 + tig * 2) * 8) as u32;

    macro_rules! issue_raw {
        ($s:expr, $rslot:expr) => {{
            let s: usize = $s;
            let rst = sbase + comp_bytes + ($rslot as u32) * raw_stage_bytes;
            let k_w = s * slab;
            w8t_unroll!(i < A_SLOTS => {
                let p = tid + 256 * i;
                if p < a_chunks {
                    let sm = rst + (p * 16) as u32;
                    let ok = (a_ok_mask & (1u32 << i)) != 0;
                    let c16 = ((a_c16_pack >> ((i & 3) * 8)) & 0xff) as usize;
                    let off = ((a_rstart[i] as usize + k_w) & !15) + c16;
                    let nbytes: u32 = if !ok || off >= w_end {
                        0
                    } else if off + 16 <= w_end {
                        16
                    } else {
                        (w_end - off) as u32
                    };
                    let ptr = if nbytes != 0 { w.add(off) } else { w };
                    cp_async_cg_16_n(sm, ptr, nbytes);
                }
            });
            let k_b = s * 80;
            w8t_unroll!(i < B_SLOTS => {
                let p = tid + 256 * i;
                if p < b_chunks {
                    let sm = rst + raw_b_off + (p * 16) as u32;
                    let ok = (b_ok_mask & (1u32 << i)) != 0;
                    let ptr = if ok { x_act.add(b_base[i] as usize + k_b) } else { x_act };
                    cp_async_cg_16_n(sm, ptr, if ok { 16 } else { 0 });
                }
            });
            cp_async_commit();
        }};
    }

    let mut acc = [[[0.0f32; 4]; NT]; RT];

    if ns > 0 {
        issue_raw!(0, 0);
    }
    if ns > 1 {
        issue_raw!(1, 1);
    }

    let mut s = 0usize;
    while s < ns {
        let rslot = s & 1;
        if s + 1 < ns {
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        _syncthreads();

        let rst = sbase + comp_bytes + (rslot as u32) * raw_stage_bytes;
        let shift = (u_sh0 + ((s * slab) & 15) as u32) & 15;
        let uj = tid >> 7;
        let u_swiz = (ur >> 1) & 3;
        let u_comp_a0 = sbase + comp_a_off + (ur * 64 + (((2 * uj) ^ u_swiz) * 16)) as u32;
        let u_comp_a1 = sbase + comp_a_off + (ur * 64 + (((2 * uj + 1) ^ u_swiz) * 16)) as u32;
        let u_comp_asc = sbase + comp_asc_off + (ur * 8 + uj * 4) as u32;
        let u_raw_a = rst + (ur * a_raw_stride) as u32;
        unpack_weight_blk_v4::<MX>(u_raw_a, shift, uj, u_comp_a0, u_comp_a1, u_comp_asc);

        let b_thr0 = 256 - BN;
        if tid >= b_thr0 {
            let ut = tid - b_thr0;
            let ut_swiz = (ut >> 1) & 3;
            unpack_act_row_v4(
                rst + raw_b_off + (ut * B_RAW_STRIDE) as u32,
                sbase + comp_b_off + (ut * 64) as u32,
                ut_swiz,
                sbase + comp_bsc_off + (ut * 8) as u32,
            );
        }

        _syncthreads();

        if s + 2 < ns {
            issue_raw!(s + 2, rslot);
        }

        w8t_unroll!(kk < 2 => {
            let a_addr = if kk == 0 { a_off_k0 } else { a_off_k0 ^ 32 };
            let b_addr = if kk == 0 { b_off_k0 } else { b_off_k0 ^ 32 };
            let r = ldsm_x4(b_addr);
            let b: [[u32; 2]; 2] = [[r[0], r[1]], [r[2], r[3]]];
            let k_sc = (kk * 4) as u32;
            let sx: [[f32; 2]; 2] = [
                [f32::from_bits(lds_u32(bsc_lane + k_sc)), f32::from_bits(lds_u32(bsc_lane + 8 + k_sc))],
                [f32::from_bits(lds_u32(bsc_lane + 64 + k_sc)), f32::from_bits(lds_u32(bsc_lane + 72 + k_sc))],
            ];
            w8t_unroll!(rt < RT => {
                let a = ldsm_x4(a_addr + (rt * 1024) as u32);
                let sw0 = f32::from_bits(lds_u32(asc_lane + (rt * 128) as u32 + k_sc));
                let sw1 = f32::from_bits(lds_u32(asc_lane + (rt * 128 + 64) as u32 + k_sc));
                let d0 = mma_s8_zero_i32(a, b[0]);
                let d1 = mma_s8_zero_i32(a, b[1]);
                let c0 = &mut acc[rt][0];
                c0[0] += (d0[0] as f32) * (sw0 * sx[0][0]);
                c0[1] += (d0[1] as f32) * (sw0 * sx[0][1]);
                c0[2] += (d0[2] as f32) * (sw1 * sx[0][0]);
                c0[3] += (d0[3] as f32) * (sw1 * sx[0][1]);
                let c1 = &mut acc[rt][1];
                c1[0] += (d1[0] as f32) * (sw0 * sx[1][0]);
                c1[1] += (d1[1] as f32) * (sw0 * sx[1][1]);
                c1[2] += (d1[2] as f32) * (sw1 * sx[1][0]);
                c1[3] += (d1[3] as f32) * (sw1 * sx[1][1]);
            });
        });

        s += 1;
    }

    let n_out_us = n_out as usize;
    w8t_unroll!(nt < NT => {
        let t0 = tok_base + (tok0 + nt * 8 + tig * 2) as u32;
        let ok0 = t0 < m;
        let ok1 = t0 + 1 < m;
        let yp0 = if ok0 { y.add(t0 as usize * n_out_us) } else { y };
        let yp1 = if ok1 { y.add((t0 + 1) as usize * n_out_us) } else { y };
        w8t_unroll!(rt < RT => {
            let r_lo = row_base + (row0 + rt * 16 + group) as u32;
            let v = acc[rt][nt];
            if ok0 {
                if r_lo < n_out { st_cs(yp0.add(r_lo as usize), v[0]); }
                if r_lo + 8 < n_out { st_cs(yp0.add(r_lo as usize + 8), v[2]); }
            }
            if ok1 {
                if r_lo < n_out { st_cs(yp1.add(r_lo as usize), v[1]); }
                if r_lo + 8 < n_out { st_cs(yp1.add(r_lo as usize + 8), v[3]); }
            }
        });
    });
}

/// Warp-level Split-ActQ8 quantization (`qs: i8[32]`, `sc: f32` — 10% smaller than 40B `ActQ8`
/// and 16-byte aligned for direct `cp.async.cg` into XOR-swizzled SMEM!).
#[inline(always)]
unsafe fn warp_quantize_split_q8_store(dst_qs: *mut u8, dst_sc: *mut f32, lane: u32, nv: f32) {
    let av = if nv < 0.0 { -nv } else { nv };
    let amax = super::warp_max_f32(av);
    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let sc = nv * id;
    let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
    if qi > 127 {
        qi = 127;
    } else if qi < -127 {
        qi = -127;
    }
    if lane == 0 {
        *dst_sc = d;
    }
    *dst_qs.add(lane as usize) = (qi as i8) as u8;
}

/// Quantize `n_blks` contiguous 32-element f32 blocks into Split-ActQ8 (`out_qs`, `out_sc`).
/// Launch `grid = (ceil(n_blks / 8), 1, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn quantize_split_q8_f32(out_qs: *mut u8, out_sc: *mut f32, x: *const f32, n_blks: u32) {
    let tid = _thread_idx_x() as u32;
    let wid = tid >> 5;
    let lane = tid & 31;
    let blk = _block_idx_x() as u32 * 8 + wid;
    if blk >= n_blks {
        return;
    }
    let idx = (blk * 32 + lane) as usize;
    let v = *x.add(idx);
    warp_quantize_split_q8_store(out_qs.add(blk as usize * 32), out_sc.add(blk as usize), lane, v);
}

/// Fused MoE compacted activation + Split-ActQ8 quantization over `0 .. *n_local_ptr` local pairs
/// (`n_ff % 32 == 0`). Uses a grid-stride Y loop so capped `grid_y <= 2048` avoids launching 250K+
/// empty CTAs when `n_local << n_pairs`.
/// Launch `grid = (ceil((n_ff / 32) / 8), min(max_pairs, 2048), 1), block = (256, 1, 1)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn moe_act_quant_split_q8_dev_f32(
    out_qs: *mut u8,
    out_sc: *mut f32,
    x: *const f32,
    up: *const f32,
    n_local_ptr: *const u32,
    n_ff: u32,
    act_kind: u32,
    clamp: f32,
) {
    let n_local = *n_local_ptr;
    let mut row = _block_idx_y() as u32;
    if row >= n_local {
        return;
    }
    let t = _thread_idx_x() as u32;
    let wid = t >> 5;
    let lane = t & 31;
    let n_blk_row = n_ff >> 5;
    let blk = _block_idx_x() as u32 * 8 + wid;
    if blk >= n_blk_row {
        return;
    }
    let y_stride = _grid_dim_y() as u32;
    while row < n_local {
        let idx = row as usize * n_ff as usize + (blk * 32 + lane) as usize;
        let g = *x.add(idx);
        let a = if act_kind == 2 {
            let rv = if g > 0.0 { g } else { 0.0 };
            let sq = rv * rv;
            if clamp > 0.0 {
                math::softcap_one(sq, clamp)
            } else {
                sq
            }
        } else {
            g / (1.0 + math::expf(-g))
        };
        let nv = if up.is_null() { a } else { a * *up.add(idx) };
        let blk_idx = row as usize * n_blk_row as usize + blk as usize;
        warp_quantize_split_q8_store(out_qs.add(blk_idx * 32), out_sc.add(blk_idx), lane, nv);
        row += y_stride;
    }
}

/// All-consumer 8-warp (256-thread, **2 CTAs/SM**, **1 `_syncthreads()`/stage**, **0B spill**)
/// Split-ActQ8 MoE W8A8 prefill GEMM with **2-stage hardware `cp.async.cg` weight prefetch**:
/// * `2 × comp` + `2 × warp-private raw_A` (all `<= 47.0 KiB` -> **2 CTAs/SM** on sm_80/86/89!):
///   - `128x64`: `47.0 KiB` (Q8_0) / `39.0 KiB` (MXFP4)
///   - `128x32`: `42.5 KiB` (Q8_0) / `34.5 KiB` (MXFP4)
/// * **Zero `raw_B` SMEM & zero `ActQ8` unpack**: `B_qs` copies via 16B `cp.async.cg` directly
///   into XOR-swizzled `comp_B[nxt]`, and `B_sc` copies via 8B `cp.async.ca` directly into
///   `comp_Bsc[nxt]`!
/// * **Zero weight prefetch registers (`ra` eliminated!)**: weights stream via 2-stage
///   `cp.async.cg` (`A[s + 2]` in flight while `mma(s)` runs!) into each warp's private 16-row
///   `raw_A[rslot]` slice -> `syncwarp()` -> zero-bank-conflict `lds_v4` unpack into `comp_A[nxt]`
///   — **ONLY 1 CTA barrier per K=64 stage AND 0B register spill!**
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn moe_w8a8_ac_split_body<const BN: usize, const RT: usize, const MX: bool, const A_SLOTS: usize>(
    y: *mut f32,
    w: *const u8,
    x_qs: *const u8,
    x_sc: *const f32,
    cnt: u32,
    n_in: u32,
    n_out: u32,
    row_base: u32,
    sorted: *const u32,
    start: u32,
    top_w: *const f32,
    act_div: u32,
    mode: u32,
) {
    const BM: usize = 128;
    const NT: usize = 2;
    let a_ppr: usize = if MX { 3 } else { 5 };
    let a_raw_stride: usize = a_ppr * 16; // 48 (MX) or 80 (Q8)
    let raw_a_stage_bytes: u32 = (BM * a_raw_stride) as u32;

    // SMEM layout: `[comp_0][comp_1][raw_A_0][raw_A_1]`
    let comp_a_off: u32 = 0;
    let comp_b_off: u32 = (BM * 64) as u32;
    let comp_asc_off: u32 = comp_b_off + (BN * 64) as u32;
    let comp_bsc_off: u32 = comp_asc_off + (BM * 8) as u32;
    let comp_bytes: u32 = comp_bsc_off + (BN * 8) as u32;
    let raw_a_off: u32 = 2 * comp_bytes;

    let sbase: u32;
    core::arch::asm!("mov.u32 {0}, tllm_w8t_smem;", out(reg32) sbase);

    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;

    let nblk = (n_in >> 5) as usize;
    let ns = nblk >> 1;
    let slab: usize = if MX { 34 } else { 68 };
    let row_bytes = ns * slab;
    let w_end = n_out as usize * row_bytes;

    // Warp-private 16 weight rows (`w_row0 = wid * 16`): `48` chunks (MX, `A_SLOTS=2`) or `80` (Q8, `A_SLOTS=3`).
    let w_row0 = wid * 16;
    let w_chunks = 16 * a_ppr;
    let raw_warp_base0 = sbase + raw_a_off + (w_row0 * a_raw_stride) as u32;

    let mut a_rstart = [0u32; A_SLOTS];
    let mut a_c16_pack: u32 = 0;
    let mut a_ok_mask: u32 = 0;
    w8t_unroll!(i < A_SLOTS => {
        let p = lane + 32 * i;
        if p < w_chunks {
            let r = p / a_ppr;
            let c = p - r * a_ppr;
            let gr = row_base as usize + w_row0 + r;
            if gr < n_out as usize {
                a_ok_mask |= 1u32 << i;
                a_rstart[i] = (gr * row_bytes) as u32;
                a_c16_pack |= ((c * 16) as u32) << ((i & 3) * 8);
            }
        }
    });

    // B_qs direct XOR-swizzled `cp.async.cg` (16B) using `u32` byte offset (saves 2 regs -> 0B spill!).
    let b_qs_ok = tid < BN * 4 && ((tid >> 2) as u32) < cnt;
    let b_qs_off: u32 = if b_qs_ok {
        let bt = (tid >> 2) as u32;
        let bc = tid & 3;
        let src_row = if mode == 0 {
            let pr = *sorted.add((start + bt) as usize);
            (pr / act_div) as usize
        } else {
            (start + bt) as usize
        };
        (src_row * n_in as usize + bc * 16) as u32
    } else {
        0
    };
    let b_qs_smem_rel = {
        let bt = tid >> 2;
        let bc = tid & 3;
        let swiz = (bt >> 1) & 3;
        comp_b_off + (bt * 64 + ((bc ^ swiz) * 16)) as u32
    };

    // B_sc direct `cp.async.ca` (8B) using `u32` byte offset (saves 2 regs -> 0B spill!).
    let b_sc_ok = tid < BN && (tid as u32) < cnt;
    let b_sc_off: u32 = if b_sc_ok {
        let src_row = if mode == 0 {
            let pr = *sorted.add((start + tid as u32) as usize);
            (pr / act_div) as usize
        } else {
            (start + tid as u32) as usize
        };
        (src_row * nblk * 4) as u32
    } else {
        0
    };

    // Minimal live unpack state: only `u_sh0` (`1` reg; recompute SMEM offsets inline during unpack!).
    let ul_r = lane & 15;
    let ul_j = lane >> 4;
    let g_r = w_row0 + ul_r;
    let u_sh0 = (((row_base as usize + g_r) * row_bytes) & 15) as u32;

    // Consumer MMA coords (all 8 warps: `WM=2, WN=4` for 128x64, `WM=4, WN=2` for 128x32).
    let wm_cnt: usize = BM / (RT * 16);
    let group = lane >> 2;
    let tig = lane & 3;
    let wm = wid & (wm_cnt - 1);
    let wn = wid >> (if wm_cnt == 2 { 1 } else { 2 });
    let row0 = wm * RT * 16;
    let tok0 = wn * NT * 8;

    let swiz_lane = (lane & 7) >> 1;
    let a_row_l = row0 + (lane & 7) + ((lane >> 3) & 1) * 8;
    let a_off_k0_rel = comp_a_off + (a_row_l * 64 + (((lane >> 4) ^ swiz_lane) * 16)) as u32;
    let b_tok_l = tok0 + (lane & 7) + (lane >> 4) * 8;
    let b_off_k0_rel = comp_b_off + (b_tok_l * 64 + ((((lane >> 3) & 1) ^ swiz_lane) * 16)) as u32;
    let asc_rel = comp_asc_off + ((row0 + group) * 8) as u32;
    let bsc_rel = comp_bsc_off + ((tok0 + tig * 2) * 8) as u32;

    macro_rules! issue_a_async {
        ($s:expr, $rslot:expr) => {{
            let s: usize = $s;
            let rbase = raw_warp_base0 + ($rslot as u32) * raw_a_stage_bytes;
            let k_w = s * slab;
            w8t_unroll!(i < A_SLOTS => {
                let p = lane + 32 * i;
                if p < w_chunks {
                    let sm = rbase + (p * 16) as u32;
                    let ok = (a_ok_mask & (1u32 << i)) != 0;
                    let c16 = ((a_c16_pack >> ((i & 3) * 8)) & 0xff) as usize;
                    let off = ((a_rstart[i] as usize + k_w) & !15) + c16;
                    let nbytes: u32 = if !ok || off >= w_end {
                        0
                    } else if off + 16 <= w_end {
                        16
                    } else {
                        (w_end - off) as u32
                    };
                    let ptr = if nbytes != 0 { w.add(off) } else { w };
                    cp_async_cg_16_n(sm, ptr, nbytes);
                }
            });
        }};
    }

    macro_rules! issue_b_async {
        ($s:expr, $cslot:expr) => {{
            let s: usize = $s;
            let cbase = sbase + ($cslot as u32) * comp_bytes;
            if tid < BN * 4 {
                let ptr = if b_qs_ok { x_qs.add(b_qs_off as usize + s * 64) } else { x_qs };
                cp_async_cg_16_n(cbase + b_qs_smem_rel, ptr, if b_qs_ok { 16 } else { 0 });
            }
            if tid < BN {
                let ptr = if b_sc_ok { (x_sc as *const u8).add(b_sc_off as usize + s * 8) } else { x_sc as *const u8 };
                cp_async_ca_8_n(cbase + comp_bsc_off + (tid * 8) as u32, ptr, if b_sc_ok { 8 } else { 0 });
            }
        }};
    }

    macro_rules! unpack_a {
        ($s:expr, $rslot:expr, $cslot:expr) => {{
            let s: usize = $s;
            let rbase = raw_warp_base0 + ($rslot as u32) * raw_a_stage_bytes;
            let cbase = sbase + ($cslot as u32) * comp_bytes;
            let u_swiz = (g_r >> 1) & 3;
            let u_comp_a0 = cbase + comp_a_off + (g_r * 64 + (((2 * ul_j) ^ u_swiz) * 16)) as u32;
            let u_comp_a1 = cbase + comp_a_off + (g_r * 64 + (((2 * ul_j + 1) ^ u_swiz) * 16)) as u32;
            let u_comp_asc = cbase + comp_asc_off + (g_r * 8 + ul_j * 4) as u32;
            let u_raw_a = rbase + (ul_r * a_raw_stride) as u32;
            let shift = (u_sh0 + ((s * slab) & 15) as u32) & 15;
            unpack_weight_blk_v4::<MX>(u_raw_a, shift, ul_j, u_comp_a0, u_comp_a1, u_comp_asc);
        }};
    }

    let mut acc = [[[0.0f32; 4]; NT]; RT];

    macro_rules! mma_slot {
        ($cslot:expr) => {{
            let cbase = sbase + ($cslot as u32) * comp_bytes;
            let a_base0 = cbase + a_off_k0_rel;
            let b_base0 = cbase + b_off_k0_rel;
            let asc_base = cbase + asc_rel;
            let bsc_base = cbase + bsc_rel;
            w8t_unroll!(kk < 2 => {
                let a_addr = if kk == 0 { a_base0 } else { a_base0 ^ 32 };
                let b_addr = if kk == 0 { b_base0 } else { b_base0 ^ 32 };
                let r = ldsm_x4(b_addr);
                let b: [[u32; 2]; 2] = [[r[0], r[1]], [r[2], r[3]]];
                let k_sc = (kk * 4) as u32;
                let sx: [[f32; 2]; 2] = [
                    [f32::from_bits(lds_u32(bsc_base + k_sc)), f32::from_bits(lds_u32(bsc_base + 8 + k_sc))],
                    [f32::from_bits(lds_u32(bsc_base + 64 + k_sc)), f32::from_bits(lds_u32(bsc_base + 72 + k_sc))],
                ];
                w8t_unroll!(rt < RT => {
                    let a = ldsm_x4(a_addr + (rt * 1024) as u32);
                    let sw0 = f32::from_bits(lds_u32(asc_base + (rt * 128) as u32 + k_sc));
                    let sw1 = f32::from_bits(lds_u32(asc_base + (rt * 128 + 64) as u32 + k_sc));
                    let d0 = mma_s8_zero_i32(a, b[0]);
                    let d1 = mma_s8_zero_i32(a, b[1]);
                    let c0 = &mut acc[rt][0];
                    c0[0] += (d0[0] as f32) * (sw0 * sx[0][0]);
                    c0[1] += (d0[1] as f32) * (sw0 * sx[0][1]);
                    c0[2] += (d0[2] as f32) * (sw1 * sx[0][0]);
                    c0[3] += (d0[3] as f32) * (sw1 * sx[0][1]);
                    let c1 = &mut acc[rt][1];
                    c1[0] += (d1[0] as f32) * (sw0 * sx[1][0]);
                    c1[1] += (d1[1] as f32) * (sw0 * sx[1][1]);
                    c1[2] += (d1[2] as f32) * (sw1 * sx[1][0]);
                    c1[3] += (d1[3] as f32) * (sw1 * sx[1][1]);
                });
            });
        }};
    }

    // Prologue: 2-stage weight prefetch (`A0` + `A1`) + `B0`, then launch `B1` + `A2`!
    if ns > 0 {
        issue_a_async!(0, 0);
        issue_b_async!(0, 0);
        cp_async_commit();
        if ns > 1 {
            issue_a_async!(1, 1);
            cp_async_commit();
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        syncwarp();
        unpack_a!(0, 0, 0);
        _syncthreads();
        if ns > 1 {
            issue_b_async!(1, 1);
            cp_async_commit();
            if ns > 2 {
                issue_a_async!(2, 0);
                cp_async_commit();
            }
        }
    }

    let mut s = 0usize;
    while s < ns {
        let cur = s & 1;
        if cur == 0 {
            mma_slot!(0);
        } else {
            mma_slot!(1);
        }
        if s + 1 < ns {
            if s + 2 < ns {
                cp_async_wait::<1>();
            } else {
                cp_async_wait::<0>();
            }
            syncwarp();
            if cur == 0 {
                unpack_a!(s + 1, 1, 1);
            } else {
                unpack_a!(s + 1, 0, 0);
            }
            _syncthreads();
            if s + 2 < ns {
                if cur == 0 {
                    issue_b_async!(s + 2, 0);
                } else {
                    issue_b_async!(s + 2, 1);
                }
                cp_async_commit();
                if s + 3 < ns {
                    if cur == 0 {
                        issue_a_async!(s + 3, 1);
                    } else {
                        issue_a_async!(s + 3, 0);
                    }
                    cp_async_commit();
                }
            }
        }
        s += 1;
    }

    // Epilogue (hoisted token index / weight lookup outside `rt` loop).
    let n_out_us = n_out as usize;
    if mode == 0 {
        w8t_unroll!(nt < NT => {
            let t0 = (tok0 + nt * 8 + tig * 2) as u32;
            let ok0 = t0 < cnt;
            let ok1 = t0 + 1 < cnt;
            let yp0 = if ok0 { y.add((start + t0) as usize * n_out_us) } else { y };
            let yp1 = if ok1 { y.add((start + t0 + 1) as usize * n_out_us) } else { y };
            w8t_unroll!(rt < RT => {
                let r_lo = row_base + (row0 + rt * 16 + group) as u32;
                let v = acc[rt][nt];
                if ok0 {
                    if r_lo < n_out { st_cs(yp0.add(r_lo as usize), v[0]); }
                    if r_lo + 8 < n_out { st_cs(yp0.add(r_lo as usize + 8), v[2]); }
                }
                if ok1 {
                    if r_lo < n_out { st_cs(yp1.add(r_lo as usize), v[1]); }
                    if r_lo + 8 < n_out { st_cs(yp1.add(r_lo as usize + 8), v[3]); }
                }
            });
        });
    } else if top_w.is_null() {
        w8t_unroll!(nt < NT => {
            let t0 = (tok0 + nt * 8 + tig * 2) as u32;
            let ok0 = t0 < cnt;
            let ok1 = t0 + 1 < cnt;
            let yp0 = if ok0 { y.add((*sorted.add((start + t0) as usize)) as usize * n_out_us) } else { y };
            let yp1 = if ok1 { y.add((*sorted.add((start + t0 + 1) as usize)) as usize * n_out_us) } else { y };
            w8t_unroll!(rt < RT => {
                let r_lo = row_base + (row0 + rt * 16 + group) as u32;
                let v = acc[rt][nt];
                if ok0 {
                    if r_lo < n_out { st_cs(yp0.add(r_lo as usize), v[0]); }
                    if r_lo + 8 < n_out { st_cs(yp0.add(r_lo as usize + 8), v[2]); }
                }
                if ok1 {
                    if r_lo < n_out { st_cs(yp1.add(r_lo as usize), v[1]); }
                    if r_lo + 8 < n_out { st_cs(yp1.add(r_lo as usize + 8), v[3]); }
                }
            });
        });
    } else {
        w8t_unroll!(nt < NT => {
            let t0 = (tok0 + nt * 8 + tig * 2) as u32;
            let ok0 = t0 < cnt;
            let ok1 = t0 + 1 < cnt;
            let (yp0, wgt0) = if ok0 {
                let pr = *sorted.add((start + t0) as usize);
                (y.add((pr / act_div) as usize * n_out_us), *top_w.add(pr as usize))
            } else {
                (y, 0.0f32)
            };
            let (yp1, wgt1) = if ok1 {
                let pr = *sorted.add((start + t0 + 1) as usize);
                (y.add((pr / act_div) as usize * n_out_us), *top_w.add(pr as usize))
            } else {
                (y, 0.0f32)
            };
            w8t_unroll!(rt < RT => {
                let r_lo = row_base + (row0 + rt * 16 + group) as u32;
                let v = acc[rt][nt];
                if ok0 {
                    if r_lo < n_out { atom_add_f32(yp0.add(r_lo as usize), v[0] * wgt0); }
                    if r_lo + 8 < n_out { atom_add_f32(yp0.add(r_lo as usize + 8), v[2] * wgt0); }
                }
                if ok1 {
                    if r_lo < n_out { atom_add_f32(yp1.add(r_lo as usize), v[1] * wgt1); }
                    if r_lo + 8 < n_out { atom_add_f32(yp1.add(r_lo as usize + 8), v[3] * wgt1); }
                }
            });
        });
    }
}

macro_rules! w8ac_dense_entry {
    ($name:ident, $bn:literal, $rt:literal, $mx:literal, $as:literal, $bs:literal) => {
        /// All-consumer 8-warp (256-thread, 2 CTAs/SM, `cp.async.cg` + `ldmatrix.x4`) dense W8A8 GEMM.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            w8a8_ac_dense_body::<$bn, $rt, $mx, $as, $bs>(y, w, x_act, m, n_in, n_out);
        }
    };
}

macro_rules! w8ac_moe_split_entry {
    ($name:ident, $bn:literal, $rt:literal, $mx:literal, $as:literal) => {
        /// All-consumer 8-warp (256-thread, 2 CTAs/SM, 1-barrier Split-ActQ8) MoE W8A8 GEMM.
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w_ptrs: *const u64,
            x_qs: *const u8,
            x_sc: *const f32,
            sorted: *const u32,
            tiles: *const u32,
            top_w: *const f32,
            n_in: u32,
            n_out: u32,
            act_div: u32,
            mode: u32,
        ) {
            let t = _block_idx_y() as usize;
            let e = *tiles.add(3 * t);
            if e == u32::MAX {
                return;
            }
            let start = *tiles.add(3 * t + 1);
            let cnt = *tiles.add(3 * t + 2);
            let w = *w_ptrs.add(e as usize) as *const u8;
            let row_base = _block_idx_x() as u32 * 128;
            moe_w8a8_ac_split_body::<$bn, $rt, $mx, $as>(
                y, w, x_qs, x_sc, cnt, n_in, n_out, row_base, sorted, start, top_w, act_div, mode,
            );
        }
    };
}

w8ac_dense_entry!(gemm_w8a8_ac_q8_128x64, 64, 4, false, 3, 2);
w8ac_dense_entry!(gemm_w8a8_ac_mx_128x64, 64, 4, true, 2, 2);
w8ac_dense_entry!(gemm_w8a8_ac_q8_128x32, 32, 2, false, 3, 1);
w8ac_dense_entry!(gemm_w8a8_ac_mx_128x32, 32, 2, true, 2, 1);

w8ac_moe_split_entry!(moe_w8a8_ac_split_q8_128x64, 64, 4, false, 3);
w8ac_moe_split_entry!(moe_w8a8_ac_split_mx_128x64, 64, 4, true, 2);
w8ac_moe_split_entry!(moe_w8a8_ac_split_q8_128x32, 32, 2, false, 3);
w8ac_moe_split_entry!(moe_w8a8_ac_split_mx_128x32, 32, 2, true, 2);

/// Build expert-sorted MoE tiles of size `<= 64` pairs for `moe_w8a8_ac_*_128x64`.
/// Launch: `grid = 1`, `block = 1024`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn moe_build_tiles_64_u32(
    sorted: *mut u32,
    tiles: *mut u32,
    n_local_out: *mut u32,
    top_ids: *const u32,
    n_pairs: u32,
    exp_start: u32,
    exp_count: u32,
    max_tiles: u32,
) {
    let sm_ptr: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 tllm_moe_tiles64_smem[8192];",
        "cvta.shared.u64 {0}, tllm_moe_tiles64_smem;",
        out(reg64) sm_ptr,
    );
    let counts = sm_ptr as *mut u32;
    let cursor = counts.add(1024);
    let tid = _thread_idx_x() as u32;
    let ec = if exp_count < 1024 { exp_count } else { 1024 };
    let mut i = tid;
    while i < ec {
        *counts.add(i as usize) = 0;
        i += 1024;
    }
    let mut i = tid;
    while i < max_tiles {
        *tiles.add(3 * i as usize) = u32::MAX;
        i += 1024;
    }
    _syncthreads();
    let mut p = tid;
    while p < n_pairs {
        let e = *top_ids.add(p as usize);
        if e >= exp_start && e - exp_start < ec {
            let c = counts.add((e - exp_start) as usize);
            core::arch::asm!("red.add.u32 [{ptr}], 1;", ptr = in(reg64) c, options(nostack));
        }
        p += 1024;
    }
    _syncthreads();
    if tid == 0 {
        let mut off = 0u32;
        let mut ti = 0u32;
        let mut e = 0u32;
        while e < ec {
            let c = *counts.add(e as usize);
            *cursor.add(e as usize) = off;
            let mut j = 0u32;
            while j < c && ti < max_tiles {
                let n = if c - j < 64 { c - j } else { 64 };
                *tiles.add(3 * ti as usize) = e;
                *tiles.add(3 * ti as usize + 1) = off + j;
                *tiles.add(3 * ti as usize + 2) = n;
                ti += 1;
                j += 64;
            }
            off += c;
            e += 1;
        }
        if !n_local_out.is_null() {
            *n_local_out = off;
        }
    }
    _syncthreads();
    let mut p = tid;
    while p < n_pairs {
        let e = *top_ids.add(p as usize);
        if e >= exp_start && e - exp_start < ec {
            let c = cursor.add((e - exp_start) as usize);
            let slot: u32;
            core::arch::asm!(
                "atom.add.u32 {old}, [{ptr}], 1;",
                old = out(reg32) slot,
                ptr = in(reg64) c,
                options(nostack),
            );
            *sorted.add(slot as usize) = p;
        }
        p += 1024;
    }
}
