//! Coalesced `Q8_0` GEMV for `1 <= m <= 8` activation rows (decode, batched decode, speculative
//! verify): `y[r, o] = sum_k x[r, k] * W[o, k]` with `W` in GGUF `Q8_0` and `x` in `ActQ8`.
//!
//! Why: a `Q8_0` block is 34 bytes (f16 scale + 32 int8), so the classic dp4a GEMV reads its
//! quants as pairs of 2-byte loads at a 34-byte stride and tops out near 40% of DRAM bandwidth
//! (measured 403 GB/s on a 1008 GB/s RTX 4090 for the 713 MB Gemma LM head). The format itself
//! is fine: when `n_in % 256 == 0` every row starts 16-byte aligned (`nblk * 34` is a multiple of
//! 272) and 32 blocks are exactly 1088 bytes = 68 `uint4`. So each warp streams its row in
//! 32-block chunks with perfectly coalesced 16-byte loads into its own shared-memory slice and
//! computes from there (shared memory has no coalescing rules, only 2-byte alignment for the
//! quants). One weight read serves all `m` activation rows, so `m = 2..8` costs about as much
//! as `m = 1` instead of 3-10x (what speculative verify and small-batch decode need).
//!
//! Launch: `block = (256, 1, 1)` (8 warps, one output row each), `grid = (ceil(n_out / 8), 1, 1)`.
//! `x_act` is `[m][n_in / 32]` `ActQ8` blocks (40 B: f32 scale, i32 sum, 32 int8); `y` is
//! `[m][n_out]`. Preconditions (checked by the host): `n_in % 32 == 0`, `w` 16-byte aligned,
//! `m <= M`. When `n_in % 256 != 0` rows start at a 2-byte offset; the warp loads from the
//! 16-byte boundary below (reading at most 15 bytes past the last row) and skips the offset.

// `gv_unroll!` emits constant-index arms that are dead for small `M` (guarded by `if r < M`).
#![allow(unconditional_panic)]

use core::arch::nvptx::*;

const CHUNK_BLOCKS: usize = 32;
#[allow(dead_code)]
const CHUNK_BYTES: usize = CHUNK_BLOCKS * 34; // 1088 = 68 * 16
/// Per-warp smem slice: one chunk plus up to 14 bytes of row-start misalignment, rounded to 16.
const SLICE_BYTES: usize = 1104;
const WARPS: usize = 8;

/// Expand `$body` for the constant indices `0..16` that are `< $lim`.
macro_rules! gv_unroll {
    ($i:ident < $lim:expr => $body:block) => {
        gv_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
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
unsafe fn ld_global_nc_f32(p: *const u8) -> f32 {
    let r: u32;
    core::arch::asm!("ld.global.nc.b32 {r}, [{p}];", r = out(reg32) r, p = in(reg64) p, options(readonly, nostack));
    f32::from_bits(r)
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

/// 4 bytes at a 2-byte-aligned shared address (two `ld.shared.u16` + `bfi`).
#[inline(always)]
unsafe fn ld_shared_u32_b2(addr: u32) -> u32 {
    let out: u32;
    core::arch::asm!(
        "{{ .reg .b32 %lo, %hi; ld.shared.u16 %lo, [{a}]; ld.shared.u16 %hi, [{a}+2]; bfi.b32 {o}, %hi, %lo, 16, 16; }}",
        o = out(reg32) out,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    out
}

/// f16 at a 2-byte-aligned shared address, widened to f32.
#[inline(always)]
unsafe fn ld_shared_f16_as_f32(addr: u32) -> f32 {
    let bits: u32;
    core::arch::asm!(
        "{{ .reg .b16 %h; .reg .f32 %f; ld.shared.b16 %h, [{a}]; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
        o = out(reg32) bits,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    f32::from_bits(bits)
}

#[inline(always)]
unsafe fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let out: i32;
    core::arch::asm!("dp4a.s32.s32 {d}, {a}, {b}, {c};", d = out(reg32) out, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c);
    out
}

#[inline(always)]
unsafe fn warp_sum(v: f32) -> f32 {
    let mut acc = v;
    let mut off = 16u32;
    while off > 0 {
        let o: u32;
        core::arch::asm!(
            "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
            o = out(reg32) o,
            a = in(reg32) acc.to_bits(),
            d = in(reg32) off,
        );
        acc += f32::from_bits(o);
        off >>= 1;
    }
    acc
}

#[inline(always)]
unsafe fn syncwarp() {
    core::arch::asm!("bar.warp.sync 0xffffffff;", options(nostack));
}

#[inline(always)]
unsafe fn lds_u32_aligned(addr: u32) -> u32 {
    let r: u32;
    core::arch::asm!("ld.shared.b32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) addr, options(readonly, nostack));
    r
}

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
fn mxfp4_lut4(q: u32) -> u32 {
    const POS0: u32 = 0x0302_0100;
    const POS1: u32 = 0x0c08_0604;
    const NEG0: u32 = 0xfdfe_ff00;
    const NEG1: u32 = 0xf4f8_fafc;
    let sel = q & 0x7777;
    let pos = prmt(POS0, POS1, sel);
    let neg = prmt(NEG0, NEG1, sel);
    let mask = prmt(0x0000_ff00, 0, (q >> 3) & 0x1111);
    (pos & !mask) | (neg & mask)
}

#[inline(always)]
fn mxfp4_expand(raw: [u32; 4]) -> [u32; 8] {
    let mut o = [0u32; 8];
    gv_unroll!(i < 4 => {
        let a = mxfp4_lut4(raw[i]);
        let b = mxfp4_lut4(raw[i] >> 16);
        o[i] = prmt(a, b, 0x6420);
        o[4 + i] = prmt(a, b, 0x7531);
    });
    o
}

#[inline(always)]
unsafe fn ld_global_nc_v4_bounded(w: *const u8, byte_off: usize, w_end: usize) -> [u32; 4] {
    if byte_off + 16 <= w_end {
        ld_global_nc_v4(w.add(byte_off))
    } else if byte_off < w_end {
        let mut tmp = [0u32; 4];
        let mut b = 0usize;
        while b < 16 && byte_off + b < w_end {
            tmp[b >> 2] |= (*w.add(byte_off + b) as u32) << ((b & 3) * 8);
            b += 1;
        }
        tmp
    } else {
        [0; 4]
    }
}

#[inline(always)]
unsafe fn gemv_q8_0_v4_body<const M: usize>(
    smem: u32,
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    bx: usize,
) {
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let row = bx * WARPS + warp;
    if row >= n_out as usize {
        return; // whole warp
    }
    let m = (m as usize).min(M);
    let nblk = (n_in >> 5) as usize;
    if nblk == 0 {
        return;
    }
    let w_end = n_out as usize * nblk * 34;
    // Row starts are 2-byte aligned (`34 * nblk` is even); load from the 16-byte boundary below
    // and skip `delta` bytes in smem. `1088 % 16 == 0`, so `delta` is the same for every chunk.
    let row_off = row * nblk * 34;
    let delta = row_off & 15;
    let base_off = row_off - delta;
    let sbase = smem + (warp * SLICE_BYTES) as u32;
    let mut acc = [0.0f32; M];

    let v0 = lane;
    let v1 = lane + 32;
    let v2 = lane + 64;
    let nb0 = nblk.min(CHUNK_BLOCKS);
    let nvec0 = (delta + nb0 * 34).div_ceil(16);
    let mut a = if v0 < nvec0 { ld_global_nc_v4_bounded(w, base_off + v0 * 16, w_end) } else { [0; 4] };
    let mut b = if v1 < nvec0 { ld_global_nc_v4_bounded(w, base_off + v1 * 16, w_end) } else { [0; 4] };
    let mut c = if v2 < nvec0 { ld_global_nc_v4_bounded(w, base_off + v2 * 16, w_end) } else { [0; 4] };

    let mut c0 = 0usize;
    while c0 < nblk {
        let nb = if nblk - c0 < CHUNK_BLOCKS { nblk - c0 } else { CHUNK_BLOCKS };
        let nvec = (delta + nb * 34).div_ceil(16);
        syncwarp();
        if v0 < nvec {
            st_shared_v4(sbase + (v0 * 16) as u32, a);
        }
        if v1 < nvec {
            st_shared_v4(sbase + (v1 * 16) as u32, b);
        }
        if v2 < nvec {
            st_shared_v4(sbase + (v2 * 16) as u32, c);
        }
        syncwarp();

        let next_c0 = c0 + nb;
        if next_c0 < nblk {
            let next_nb = if nblk - next_c0 < CHUNK_BLOCKS { nblk - next_c0 } else { CHUNK_BLOCKS };
            let next_nvec = (delta + next_nb * 34).div_ceil(16);
            let next_off = base_off + next_c0 * 34;
            a = if v0 < next_nvec { ld_global_nc_v4_bounded(w, next_off + v0 * 16, w_end) } else { [0; 4] };
            b = if v1 < next_nvec { ld_global_nc_v4_bounded(w, next_off + v1 * 16, w_end) } else { [0; 4] };
            c = if v2 < next_nvec { ld_global_nc_v4_bounded(w, next_off + v2 * 16, w_end) } else { [0; 4] };
        }

        if lane < nb {
            let sp = sbase + (delta + lane * 34) as u32;
            let dw = ld_shared_f16_as_f32(sp);
            let mut q = [0u32; 8];
            gv_unroll!(j < 8 => {
                q[j] = ld_shared_u32_b2(sp + 2 + (j as u32) * 4);
            });
            let blk = c0 + lane;
            gv_unroll!(r < M => {
                if r < m {
                    let xa = x_act.add((r * nblk + blk) * 40);
                    let dx = ld_global_nc_f32(xa);
                    let x01 = ld_global_nc_v2(xa.add(8));
                    let x23 = ld_global_nc_v2(xa.add(16));
                    let x45 = ld_global_nc_v2(xa.add(24));
                    let x67 = ld_global_nc_v2(xa.add(32));
                    let mut s = dp4a(q[0], x01[0], 0);
                    s = dp4a(q[1], x01[1], s);
                    s = dp4a(q[2], x23[0], s);
                    s = dp4a(q[3], x23[1], s);
                    s = dp4a(q[4], x45[0], s);
                    s = dp4a(q[5], x45[1], s);
                    s = dp4a(q[6], x67[0], s);
                    s = dp4a(q[7], x67[1], s);
                    acc[r] += dw * dx * (s as f32);
                }
            });
        }
        c0 = next_c0;
    }
    gv_unroll!(r < M => {
        if r < m {
            let t = warp_sum(acc[r]);
            if lane == 0 {
                *y.add(r * n_out as usize + row) = t;
            }
        }
    });
}

const MX_SLICE_BYTES: usize = 560; // 32 * 17 = 544 + 16 misalignment headroom

#[inline(always)]
unsafe fn gemv_mxfp4_v4_body<const M: usize>(
    smem: u32,
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let row = _block_idx_x() as usize * WARPS + warp;
    if row >= n_out as usize {
        return;
    }
    let m = (m as usize).min(M);
    let nblk = (n_in >> 5) as usize;
    if nblk == 0 {
        return;
    }
    let w_end = n_out as usize * nblk * 17;
    // 32 MXFP4 blocks = 544 bytes = 34 * 16 bytes, so `delta = row_off & 15` is invariant across chunks!
    let row_off = row * nblk * 17;
    let delta = row_off & 15;
    let base_off = row_off - delta;
    let sbase = smem + (warp * MX_SLICE_BYTES) as u32;
    let mut acc = [0.0f32; M];

    let v0 = lane;
    let v1 = lane + 32;
    let nb0 = nblk.min(CHUNK_BLOCKS);
    let nvec0 = (delta + nb0 * 17).div_ceil(16);
    let mut a = if v0 < nvec0 { ld_global_nc_v4_bounded(w, base_off + v0 * 16, w_end) } else { [0; 4] };
    let mut b = if v1 < nvec0 { ld_global_nc_v4_bounded(w, base_off + v1 * 16, w_end) } else { [0; 4] };

    let mut c0 = 0usize;
    while c0 < nblk {
        let nb = if nblk - c0 < CHUNK_BLOCKS { nblk - c0 } else { CHUNK_BLOCKS };
        let nvec = (delta + nb * 17).div_ceil(16);
        syncwarp();
        if v0 < nvec {
            st_shared_v4(sbase + (v0 * 16) as u32, a);
        }
        if v1 < nvec {
            st_shared_v4(sbase + (v1 * 16) as u32, b);
        }
        syncwarp();

        let next_c0 = c0 + nb;
        if next_c0 < nblk {
            let next_nb = if nblk - next_c0 < CHUNK_BLOCKS { nblk - next_c0 } else { CHUNK_BLOCKS };
            let next_nvec = (delta + next_nb * 17).div_ceil(16);
            let next_off = base_off + next_c0 * 17;
            a = if v0 < next_nvec { ld_global_nc_v4_bounded(w, next_off + v0 * 16, w_end) } else { [0; 4] };
            b = if v1 < next_nvec { ld_global_nc_v4_bounded(w, next_off + v1 * 16, w_end) } else { [0; 4] };
        }

        if lane < nb {
            let o = delta + lane * 17;
            let wb = sbase + (o & !3) as u32;
            let sub = (o & 3) as u32;
            let mut wv = [0u32; 5];
            gv_unroll!(i < 5 => {
                wv[i] = lds_u32_aligned(wb + (i as u32) * 4);
            });
            let e = ((wv[0] >> (8 * sub)) & 0xff) as u8;
            let dw = 0.5 * crate::math::e8m0_to_f32(e);
            let sh = 8 * (sub + 1);
            let mut rq = [0u32; 4];
            gv_unroll!(i < 4 => {
                rq[i] = shf_r_clamp(wv[i], wv[i + 1], sh);
            });
            let q = mxfp4_expand(rq);
            let blk = c0 + lane;
            gv_unroll!(r < M => {
                if r < m {
                    let xa = x_act.add((r * nblk + blk) * 40);
                    let dx = ld_global_nc_f32(xa);
                    let x01 = ld_global_nc_v2(xa.add(8));
                    let x23 = ld_global_nc_v2(xa.add(16));
                    let x45 = ld_global_nc_v2(xa.add(24));
                    let x67 = ld_global_nc_v2(xa.add(32));
                    let mut s = dp4a(q[0], x01[0], 0);
                    s = dp4a(q[1], x01[1], s);
                    s = dp4a(q[2], x23[0], s);
                    s = dp4a(q[3], x23[1], s);
                    s = dp4a(q[4], x45[0], s);
                    s = dp4a(q[5], x45[1], s);
                    s = dp4a(q[6], x67[0], s);
                    s = dp4a(q[7], x67[1], s);
                    acc[r] += dw * dx * (s as f32);
                }
            });
        }
        c0 = next_c0;
    }
    gv_unroll!(r < M => {
        if r < m {
            let t = warp_sum(acc[r]);
            if lane == 0 {
                *y.add(r * n_out as usize + row) = t;
            }
        }
    });
}

macro_rules! gv_entry {
    ($name:ident, $smem:ident, $m:literal) => {
        /// Coalesced `Q8_0` x `ActQ8` GEMV for up to
        #[doc = concat!(stringify!($m), " activation rows (see module docs).")]
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            let s: u32;
            core::arch::asm!(
                concat!(".shared .align 16 .b8 ", stringify!($smem), "[8832];"),
                concat!("mov.u32 {0}, ", stringify!($smem), ";"),
                out(reg32) s,
            );
            gemv_q8_0_v4_body::<$m>(s, y, w, x_act, m, n_in, n_out, _block_idx_x() as usize);
        }
    };
}

macro_rules! gv_mx_entry {
    ($name:ident, $smem:ident, $m:literal) => {
        /// Coalesced `MXFP4` x `ActQ8` GEMV for up to
        #[doc = concat!(stringify!($m), " activation rows (`544 B = 34 x v4` chunks + `prmt` LUT).")]
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            let s: u32;
            core::arch::asm!(
                concat!(".shared .align 16 .b8 ", stringify!($smem), "[4480];"),
                concat!("mov.u32 {0}, ", stringify!($smem), ";"),
                out(reg32) s,
            );
            gemv_mxfp4_v4_body::<$m>(s, y, w, x_act, m, n_in, n_out);
        }
    };
}

gv_entry!(gemv_q8_0_v4_m1, gv_smem_m1, 1);
gv_entry!(gemv_q8_0_v4_m2, gv_smem_m2, 2);
gv_entry!(gemv_q8_0_v4_m4, gv_smem_m4, 4);
gv_entry!(gemv_q8_0_v4_m8, gv_smem_m8, 8);
gv_entry!(gemv_q8_0_v4_m16, gv_smem_m16, 16);

gv_mx_entry!(gemv_mxfp4_v4_m1, gv_mx_smem_m1, 1);
gv_mx_entry!(gemv_mxfp4_v4_m2, gv_mx_smem_m2, 2);
gv_mx_entry!(gemv_mxfp4_v4_m4, gv_mx_smem_m4, 4);
gv_mx_entry!(gemv_mxfp4_v4_m8, gv_mx_smem_m8, 8);
gv_mx_entry!(gemv_mxfp4_v4_m16, gv_mx_smem_m16, 16);

/// Multi-segment `Q8_0` x `ActQ8` GEMV: one launch for several projections sharing `n_in`. `tab` holds
/// `n_seg` records `[w ptr, y ptr, x_act ptr, n_out]` (u64 each); block `b` of the grid maps onto the segments
/// in order (`ceil(n_out / 8)` blocks each).
macro_rules! gv_multi_entry {
    ($name:ident, $smem:ident, $m:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(tab: *const u64, n_seg: u32, m: u32, n_in: u32) {
            let s: u32;
            core::arch::asm!(
                concat!(".shared .align 16 .b8 ", stringify!($smem), "[8832];"),
                concat!("mov.u32 {0}, ", stringify!($smem), ";"),
                out(reg32) s,
            );
            let mut bx = _block_idx_x() as usize;
            let mut sg = 0usize;
            while sg < n_seg as usize {
                let nb = (*tab.add(sg * 4 + 3) as usize).div_ceil(WARPS);
                if bx < nb {
                    break;
                }
                bx -= nb;
                sg += 1;
            }
            if sg >= n_seg as usize {
                return;
            }
            let w = *tab.add(sg * 4) as *const u8;
            let y = *tab.add(sg * 4 + 1) as *mut f32;
            let x = *tab.add(sg * 4 + 2) as *const u8;
            let n_out = *tab.add(sg * 4 + 3) as u32;
            gemv_q8_0_v4_body::<$m>(s, y, w, x, m, n_in, n_out, bx);
        }
    };
}

gv_multi_entry!(gemv_q8_0_v4_multi_m1, gv_msmem_m1, 1);
gv_multi_entry!(gemv_q8_0_v4_multi_m2, gv_msmem_m2, 2);
gv_multi_entry!(gemv_q8_0_v4_multi_m4, gv_msmem_m4, 4);
gv_multi_entry!(gemv_q8_0_v4_multi_m8, gv_msmem_m8, 8);
gv_multi_entry!(gemv_q8_0_v4_multi_m16, gv_msmem_m16, 16);
