//! fp16 tensor-core `Q4_K` GEMV (`gemv_q4_k_f16_nt{1,2,4}_f32`, `sm_80+`) for `9 <= m <= 32` token rows.
//!
//! Dequantizes the K-quant weights to f16 in registers (Marlin / Machete style) and feeds
//! `mma.m16n8k16.f16` against lane-ordered f16 activations (`actq8_to_f16_frag_f32`). Unlike the int8 kernel
//! in `gemv_kq_mma.rs` there is no per-sub-block float epilogue: scale and min are folded into the A fragment
//! (`w = q * (d * sc) - dmin * mn`, one HSUB2 + one HFMA2 per weight pair) and the accumulators stay in the
//! tensor-core C registers for the whole K loop.
//!
//! Work split: a warp owns 16 consecutive weight rows (`g`, `g + 8`) and walks super-blocks `wp, wp + 4, ..`; the
//! CTA's 4 warps reduce through shared memory. Weights are streamed with two coalesced 16-byte loads per row and
//! super-block (lane `t` takes 16-byte chunks `t` and `t + 4` of the 128-byte `qs`, i.e. the 64 weights of
//! sub-blocks `2 (t / 2) + {0, 1, 4, 5}`, elements `16 (t % 2) .. +16`). Every A element is dequantized with its
//! own scale, so the `k` axis of the `m16n8k16` may mix sub-blocks freely and the repacked f16 activations simply
//! carry the same per-lane assignment.

#![allow(unconditional_panic)]

use super::{ld_nc_v4_u32, smem_f32};

core::arch::global_asm!(".extern .shared .align 128 .b8 tllm_f16x_smem[];");
use core::arch::nvptx::*;

macro_rules! unr {
    ($i:ident < $lim:expr => $body:block) => {
        unr!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

/// `D += A · B` (`m16n8k16`, f16 x f16 -> f32); `c` holds the f32 accumulators as raw bits. One line of PTX:
/// `extract_entries` cuts kernels at the first lone `}` line.
#[inline(always)]
unsafe fn mma_f16(c: &mut [u32; 4], a: [u32; 4], b: [u32; 2]) {
    core::arch::asm!(
        "{{ .reg .f32 cf0,cf1,cf2,cf3; mov.b32 cf0, {c0}; mov.b32 cf1, {c1}; mov.b32 cf2, {c2}; mov.b32 cf3, {c3}; \
         mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{cf0,cf1,cf2,cf3}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{cf0,cf1,cf2,cf3}}; \
         mov.b32 {c0}, cf0; mov.b32 {c1}, cf1; mov.b32 {c2}, cf2; mov.b32 {c3}, cf3; }}",
        c0 = inout(reg32) c[0], c1 = inout(reg32) c[1],
        c2 = inout(reg32) c[2], c3 = inout(reg32) c[3],
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b[0], b1 = in(reg32) b[1],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn hsub2(a: u32, b: u32) -> u32 {
    let d: u32;
    core::arch::asm!("sub.rn.f16x2 {d}, {a}, {b};", d = out(reg32) d, a = in(reg32) a, b = in(reg32) b,
        options(pure, nomem, nostack));
    d
}

#[inline(always)]
unsafe fn hmul2(a: u32, b: u32) -> u32 {
    let d: u32;
    core::arch::asm!("mul.rn.f16x2 {d}, {a}, {b};", d = out(reg32) d, a = in(reg32) a, b = in(reg32) b,
        options(pure, nomem, nostack));
    d
}

#[inline(always)]
unsafe fn hfma2(a: u32, b: u32, c: u32) -> u32 {
    let d: u32;
    core::arch::asm!("fma.rn.f16x2 {d}, {a}, {b}, {c};", d = out(reg32) d, a = in(reg32) a, b = in(reg32) b,
        c = in(reg32) c, options(pure, nomem, nostack));
    d
}

#[inline(always)]
unsafe fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let d: u32;
    core::arch::asm!("prmt.b32 {d}, {a}, {b}, {s};", d = out(reg32) d, a = in(reg32) a, b = in(reg32) b,
        s = in(reg32) sel, options(pure, nomem, nostack));
    d
}

/// `(1024 + q_lo, 1024 + q_hi)` as f16x2 from the nibbles at bit `sh` and `sh + 16` of `w`.
#[inline(always)]
fn nib2(w: u32, sh: u32) -> u32 {
    ((w >> sh) & 0x000f_000f) | 0x6400_6400
}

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

/// Per-superblock, per-row decoded `Q4_K` header: `(d, -dmin)` as f16x2 and the packed scale / min bytes.
#[derive(Clone, Copy)]
struct Hdr16 {
    dm: u32,
    sc: [u32; 2],
    mn: [u32; 2],
}

#[inline(always)]
unsafe fn dec_hdr(h: [u32; 4]) -> Hdr16 {
    let (d, dmin) = super::f16x2_to_f32x2(h[0]);
    let dm = pack_f16x2(d, -dmin);
    let (s0, s1, s2) = (h[1], h[2], h[3]);
    let sc = [s0 & 0x3f3f_3f3f, (s2 & 0x0f0f_0f0f) | (((s0 >> 6) & 0x0303_0303) << 4)];
    let mn = [s1 & 0x3f3f_3f3f, ((s2 >> 4) & 0x0f0f_0f0f) | (((s1 >> 6) & 0x0303_0303) << 4)];
    Hdr16 { dm, sc, mn }
}

/// `(d * sc, -dmin * mn)` of sub-block `sub` (0..8, runtime) as two broadcast f16x2 values.
#[inline(always)]
unsafe fn sub_scales(h: &Hdr16, sub: u32) -> (u32, u32) {
    let sel = sub * 0x1111;
    let sc = prmt(h.sc[0], h.sc[1], sel);
    let mn = prmt(h.mn[0], h.mn[1], sel);
    let x = prmt(sc, mn, 0x4440);
    let v = hsub2((x & 0x00ff_00ff) | 0x6400_6400, 0x6400_6400);
    let p = hmul2(v, h.dm);
    (prmt(p, p, 0x1010), prmt(p, p, 0x3232))
}

/// One super-block of the two rows a lane serves: header + the lane's two 16-byte `qs` chunks per row.
#[derive(Clone, Copy)]
struct SbV {
    h0: [u32; 4],
    h1: [u32; 4],
    q0: [[u32; 4]; 2],
    q1: [[u32; 4]; 2],
}

#[inline(always)]
unsafe fn load_sbv(w0: *const u8, w1: *const u8, sb: usize, t: usize) -> SbV {
    let p0 = w0.add(sb * 144);
    let p1 = w1.add(sb * 144);
    SbV {
        h0: ld_nc_v4_u32(p0),
        h1: ld_nc_v4_u32(p1),
        q0: [ld_nc_v4_u32(p0.add(16 + 16 * t)), ld_nc_v4_u32(p0.add(16 + 16 * (t + 4)))],
        q1: [ld_nc_v4_u32(p1.add(16 + 16 * t)), ld_nc_v4_u32(p1.add(16 + 16 * (t + 4)))],
    }
}

#[inline(always)]
unsafe fn q4_k_f16<const NT: usize>(y: *mut f32, w: *const u8, xh: *const u8, m: u32, n_in: u32, n_out: u32) {
    let tid = _thread_idx_x() as u32;
    let lane = tid & 31;
    let g = (lane >> 2) as usize;
    let t = (lane & 3) as usize;
    let wp = (tid >> 5) as usize;
    let row_base = _block_idx_x() as u32 * 16;
    let (sb0, stp) = (wp, 4usize);
    if row_base >= n_out {
        return;
    }
    let last = n_out - 1;
    let r0 = (row_base + g as u32).min(last);
    let r1 = (row_base + g as u32 + 8).min(last);
    let nsb = (n_in >> 8) as usize;
    let rb = nsb * 144;
    let w0 = w.add(r0 as usize * rb);
    let w1 = w.add(r1 as usize * rb);
    let mut acc = [[0u32; 4]; NT];
    let c0 = sb0.min(nsb - 1);
    let mut cur = load_sbv(w0, w1, c0, t);
    let mut sb = sb0;
    let lane_off = lane as usize * 16;
    let sub_base = 2 * (t as u32 >> 1);
    // Activation fragments of group `grp` (0..4 = cc * 2 + s) of super-block `sb`: two 16-byte loads per tile.
    let ldx = |sb: usize, grp: usize| -> [[[u32; 4]; 2]; NT] {
        let mut o = [[[0u32; 4]; 2]; NT];
        unr!(j < NT => {
            let base = (sb * NT + j) * 8 + grp * 2;
            o[j][0] = ld_nc_v4_u32(xh.add(base * 512 + lane_off));
            o[j][1] = ld_nc_v4_u32(xh.add((base + 1) * 512 + lane_off));
        });
        o
    };
    let mut xc = if NT >= 4 { [[[0u32; 4]; 2]; NT] } else { ldx(c0, 0) };
    while sb < nsb {
        let nxt = if sb + stp < nsb { load_sbv(w0, w1, sb + stp, t) } else { cur };
        let h0 = dec_hdr(cur.h0);
        let h1 = dec_hdr(cur.h1);
        unr!(cc < 2 => {
            unr!(s < 2 => {
                let grp = cc * 2 + s;
                let sh = 4 * s as u32;
                let sub = sub_base + (4 * cc + s) as u32;
                let (ds0, nm0) = sub_scales(&h0, sub);
                let (ds1, nm1) = sub_scales(&h1, sub);
                // NT = 4 has no registers to spare for a second activation buffer: load just in time (L1 hits).
                let xcur = if NT >= 4 {
                    ldx(sb, grp)
                } else {
                    let x = xc;
                    xc = if grp < 3 {
                        ldx(sb, grp + 1)
                    } else if sb + stp < nsb {
                        ldx(sb + stp, 0)
                    } else {
                        xc
                    };
                    x
                };
                unr!(k < 4 => {
                    // w = q * (d * sc) - dmin * mn; q is exact in f16 once the 1024 magic is removed.
                    let wa = cur.q0[cc][k];
                    let wb = cur.q1[cc][k];
                    let a02 = hfma2(hsub2(nib2(wa, sh), 0x6400_6400), ds0, nm0);
                    let a13 = hfma2(hsub2(nib2(wa, sh + 8), 0x6400_6400), ds0, nm0);
                    let b02 = hfma2(hsub2(nib2(wb, sh), 0x6400_6400), ds1, nm1);
                    let b13 = hfma2(hsub2(nib2(wb, sh + 8), 0x6400_6400), ds1, nm1);
                    unr!(j < NT => {
                        let x = xcur[j][k >> 1];
                        let o = (k & 1) * 2;
                        mma_f16(&mut acc[j], [a02, b02, a13, b13], [x[o], x[o + 1]]);
                    });
                });
            });
        });
        cur = nxt;
        sb += stp;
    }
    let red = smem_f32();
    if wp > 0 {
        unr!(j < NT => {
            unr!(e < 4 => {
                *red.add((((wp - 1) * NT + j) * 4 + e) * 32 + lane as usize) = f32::from_bits(acc[j][e]);
            });
        });
    }
    _syncthreads();
    if wp > 0 {
        return;
    }
    let row_a = row_base + g as u32;
    let row_b = row_a + 8;
    unr!(j < NT => {
        let mut v = [0.0f32; 4];
        unr!(e < 4 => {
            let mut s = f32::from_bits(acc[j][e]);
            let mut q = 0usize;
            while q < 3 {
                s += *red.add(((q * NT + j) * 4 + e) * 32 + lane as usize);
                q += 1;
            }
            v[e] = s;
        });
        let ta = (8 * j + 2 * t) as u32;
        let tb = ta + 1;
        if ta < m {
            if row_a < n_out {
                *y.add(ta as usize * n_out as usize + row_a as usize) = v[0];
            }
            if row_b < n_out {
                *y.add(ta as usize * n_out as usize + row_b as usize) = v[2];
            }
        }
        if tb < m {
            if row_a < n_out {
                *y.add(tb as usize * n_out as usize + row_a as usize) = v[1];
            }
            if row_b < n_out {
                *y.add(tb as usize * n_out as usize + row_b as usize) = v[3];
            }
        }
    });
}

macro_rules! f16_entry {
    ($name:ident, $imp:ident, $nt:literal) => {
        /// `Q4_K x f16` tensor-core GEMV (token tiles of 8 rows; lane-ordered f16 activations from
        /// `actq8_to_f16_frag_f32`).
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            xh: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            $imp::<$nt>(y, w, xh, m, n_in, n_out)
        }
    };
}

f16_entry!(gemv_q4_k_f16_nt1_f32, q4_k_f16, 1);
f16_entry!(gemv_q4_k_f16_nt2_f32, q4_k_f16, 2);
f16_entry!(gemv_q4_k_f16_nt4_f32, q4_k_f16, 4);

#[inline(always)]
unsafe fn smem_x_base() -> u32 {
    let b: u32;
    core::arch::asm!("mov.u32 {b}, tllm_f16x_smem;", b = out(reg32) b, options(pure, nomem, nostack));
    b
}

#[inline(always)]
unsafe fn cp_async16(dst: u32, src: *const u8) {
    core::arch::asm!("cp.async.cg.shared.global [{d}], [{s}], 16;", d = in(reg32) dst, s = in(reg64) src,
        options(nostack));
}

#[inline(always)]
unsafe fn ld_shared_v4(addr: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.shared.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg32) addr,
        options(readonly, nostack),
    );
    [a, b, c, d]
}

/// Shared-activation variant: the CTA's 4 warps own 4 x 16 consecutive weight rows and all walk the same
/// super-blocks `[lo, hi)` (`blockIdx.y` picks the K-split), so each super-block's f16 activation slab
/// (`NT * 4096` B) is staged once per CTA into a 2-stage `cp.async` ring instead of being re-read from L2 by every
/// warp (that traffic was 3-7x the weight traffic and capped the warp-private kernel at ~45 % of DRAM bandwidth).
/// Split `s` writes `y + s * m * n_out` (the host reduces with `glim_sk_reduce` when `ks > 1`).
/// Launch: `grid = (ceil(n_out / 64), ks)`, `block = 128`, dynamic smem `2 * NT * 4096`.
#[inline(always)]
unsafe fn q4_k_f16s<const NT: usize>(y: *mut f32, w: *const u8, xh: *const u8, m: u32, n_in: u32, n_out: u32) {
    let tid = _thread_idx_x() as u32;
    let lane = tid & 31;
    let g = (lane >> 2) as usize;
    let t = (lane & 3) as usize;
    let wp = (tid >> 5) as usize;
    let row_base = _block_idx_x() as u32 * 64 + wp as u32 * 16;
    let nsb = (n_in >> 8) as usize;
    let ks = _grid_dim_y() as usize;
    let per = nsb.div_ceil(ks);
    let lo = (_block_idx_y() as usize * per).min(nsb);
    let hi = (lo + per).min(nsb);
    let y = y.add(_block_idx_y() as usize * m as usize * n_out as usize);
    let last = n_out - 1;
    let r0 = (row_base + g as u32).min(last);
    let r1 = (row_base + g as u32 + 8).min(last);
    let rb = nsb * 144;
    let w0 = w.add(r0 as usize * rb);
    let w1 = w.add(r1 as usize * rb);
    let sbase = smem_x_base();
    let stage_b = (NT * 4096) as u32;
    let issue = |sb: usize, stage: u32| {
        let src = xh.add(sb * NT * 4096);
        let dst = sbase + stage * stage_b;
        let mut c = tid as usize;
        while c < NT * 256 {
            cp_async16(dst + (c as u32) * 16, src.add(c * 16));
            c += 128;
        }
    };
    let mut acc = [[0u32; 4]; NT];
    let sub_base = 2 * (t as u32 >> 1);
    let lane_off = lane * 16;
    if lo < hi {
        let mut cur = load_sbv(w0, w1, lo, t);
        issue(lo, 0);
        core::arch::asm!("cp.async.commit_group;", options(nostack));
        let mut sb = lo;
        let mut stage = 0u32;
        while sb < hi {
            let nxt = if sb + 1 < hi { load_sbv(w0, w1, sb + 1, t) } else { cur };
            core::arch::asm!("cp.async.wait_group 0;", options(nostack));
            _syncthreads();
            if sb + 1 < hi {
                issue(sb + 1, stage ^ 1);
            }
            core::arch::asm!("cp.async.commit_group;", options(nostack));
            let xb = sbase + stage * stage_b + lane_off;
            let h0 = dec_hdr(cur.h0);
            let h1 = dec_hdr(cur.h1);
            unr!(cc < 2 => {
                unr!(s < 2 => {
                    let grp = cc * 2 + s;
                    let sh = 4 * s as u32;
                    let sub = sub_base + (4 * cc + s) as u32;
                    let (ds0, nm0) = sub_scales(&h0, sub);
                    let (ds1, nm1) = sub_scales(&h1, sub);
                    unr!(k < 4 => {
                        let wa = cur.q0[cc][k];
                        let wb = cur.q1[cc][k];
                        let a02 = hfma2(hsub2(nib2(wa, sh), 0x6400_6400), ds0, nm0);
                        let a13 = hfma2(hsub2(nib2(wa, sh + 8), 0x6400_6400), ds0, nm0);
                        let b02 = hfma2(hsub2(nib2(wb, sh), 0x6400_6400), ds1, nm1);
                        let b13 = hfma2(hsub2(nib2(wb, sh + 8), 0x6400_6400), ds1, nm1);
                        unr!(j < NT => {
                            let x = ld_shared_v4(xb + ((j * 8 + grp * 2 + (k >> 1)) * 512) as u32);
                            let o = (k & 1) * 2;
                            mma_f16(&mut acc[j], [a02, b02, a13, b13], [x[o], x[o + 1]]);
                        });
                    });
                });
            });
            cur = nxt;
            sb += 1;
            stage ^= 1;
        }
        core::arch::asm!("cp.async.wait_group 0;", options(nostack));
    }
    let row_a = row_base + g as u32;
    let row_b = row_a + 8;
    unr!(j < NT => {
        let ta = (8 * j + 2 * t) as u32;
        let tb = ta + 1;
        if ta < m {
            if row_a < n_out {
                *y.add(ta as usize * n_out as usize + row_a as usize) = f32::from_bits(acc[j][0]);
            }
            if row_b < n_out {
                *y.add(ta as usize * n_out as usize + row_b as usize) = f32::from_bits(acc[j][2]);
            }
        }
        if tb < m {
            if row_a < n_out {
                *y.add(tb as usize * n_out as usize + row_a as usize) = f32::from_bits(acc[j][1]);
            }
            if row_b < n_out {
                *y.add(tb as usize * n_out as usize + row_b as usize) = f32::from_bits(acc[j][3]);
            }
        }
    });
}

macro_rules! f16s_entry {
    ($name:ident, $nt:literal) => {
        /// `Q4_K x f16` tensor-core GEMV with CTA-shared activation staging (see `q4_k_f16s`).
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            xh: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            q4_k_f16s::<$nt>(y, w, xh, m, n_in, n_out)
        }
    };
}

f16s_entry!(gemv_q4_k_f16s_nt2_f32, 2);
f16s_entry!(gemv_q4_k_f16s_nt4_f32, 4);

/// Converts `m` `ActQ8` rows (`[m][nblk]` x 40 B) into the lane-ordered f16 activations the f16 GEMVs read. Per
/// `(super-block, tile of 8 tokens)` there are eight 512 B slabs `q = (cc * 2 + s) * 2 + kh`; lane `(g = token,
/// t)` at `16 * lane` of slab `q` holds, for `k = 2 kh, 2 kh + 1`, the f16x2 words `(x[e], x[e+2]), (x[e+1],
/// x[e+3])` with `e = 16 (t & 1) + 4 k` of sub-block `2 (t >> 1) + 4 cc + s` (tokens `>= m` are zero). Threads:
/// `nblk * nt * 8` (one per `(super-block, tile, lane, cc)`), `block = 128`; `nt` is a power of two.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn actq8_to_f16_frag_f32(dst: *mut u8, src: *const u8, m: u32, nblk: u32, nt: u32) {
    let i = super::gid();
    let total = nblk * nt * 8;
    if i >= total {
        return;
    }
    let cc = (i & 1) as usize;
    let lane = ((i >> 1) & 31) as usize;
    let bt = i >> 6;
    let tile = (bt & (nt - 1)) as usize;
    let sb = (bt >> nt.trailing_zeros()) as usize;
    let t = lane & 3;
    let g = lane >> 2;
    let tok = tile * 8 + g;
    let mut s = 0usize;
    while s < 2 {
        let sub = 2 * (t >> 1) + 4 * cc + s;
        let mut out = [0u32; 8];
        if (tok as u32) < m {
            let b = src.add((tok * nblk as usize + sb * 8 + sub) * 40);
            let dx = *(b as *const f32);
            let q = b.add(8 + 16 * (t & 1)) as *const i8;
            let mut k = 0usize;
            while k < 4 {
                let v = |e: usize| -> f32 { (*q.add(4 * k + e)) as i32 as f32 * dx };
                out[2 * k] = pack_f16x2(v(0), v(2));
                out[2 * k + 1] = pack_f16x2(v(1), v(3));
                k += 1;
            }
        }
        let mut kh = 0usize;
        while kh < 2 {
            let slab = ((sb * nt as usize + tile) * 8 + (cc * 2 + s) * 2 + kh) * 512;
            let d = dst.add(slab + lane * 16) as *mut u32;
            *d = out[4 * kh];
            *d.add(1) = out[4 * kh + 1];
            *d.add(2) = out[4 * kh + 2];
            *d.add(3) = out[4 * kh + 3];
            kh += 1;
        }
        s += 1;
    }
}
