//! Lossless load-time split-plane repacking and fast `dp4a` / `mma` kernels for `IQ3_S`, `IQ3_XXS`,
//! and `IQ2_{XXS,XS,S}`.
//!
//! Why: every `IQ2_*` grid entry uses only 3 magnitudes (`{8, 25, 43}` -> 6 signed values),
//! `IQ3_XXS` uses 8 magnitudes (`{4, 12, 20, 28, 36, 44, 52, 62}` -> 16 signed values), and
//! `IQ3_S` uses `{1, 3, 5, 7, 9, 11, 13, 15}` -> exact linear 4-bit `2 * q4 - 15` (zero lookup!).
//! Splitting into 16-byte-aligned structure-of-arrays planes eliminates unaligned `ld2` loads,
//! shared-memory grid tables, bank conflicts, `ksigns` parity popcounts, and `cp.async` padding:
//!
//! * **`IQ3S4`** (`IQ3_S`, `136 B / 256 wt`, 100% bit-exact):
//!   - `qs`: `[n_out, nb, 128 B]` (16B/sub-block, `lo` = elems `0..16`, `hi` = elems `16..32`, `w = 2*q4 - 15`).
//!   - `meta`: `[n_out, nb, 8 B]` (`d: f16`, `scales: [u8; 4]`, `pad: u16`).
//! * **`IQ3X4`** (`IQ3_XXS`, `136 B / 256 wt`, 100% bit-exact):
//!   - Same split-plane layout as `IQ3S4`; 4-bit codes index `KV_IQ3XXS` (`prmt` in registers).
//! * **`IQ2P3`** (`IQ2_XXS` / `IQ2_XS` / `IQ2_S`, `108 B / 256 wt`, 100% bit-exact):
//!   - `mag`: `[n_out, nb, 64 B]` (8B/sub-block = 4 x `u16` interleaved 2-bit codes for zero-unshuffle `prmt`).
//!   - `sgn`: `[n_out, nb, 32 B]` (4B/sub-block = 32 sign bits).
//!   - `meta`: `[n_out, nb, 12 B]` (`d: f16`, `scales: [u8; 8]`, `pad: u16`).

#![allow(unconditional_panic)]
#![allow(clippy::too_many_arguments)]

use super::mmvq::{
    ad, aq, asum, dp4a, iq_neg_nib, iq_sign_pair, ksigns_byte, ld2, ld4, ldf16, ldu16, ldu8, lut16, smem, warp_sum,
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};
use core::arch::nvptx::*;

const fn pack4(a: [i8; 4]) -> u32 {
    (a[0] as u8 as u32) | ((a[1] as u8 as u32) << 8) | ((a[2] as u8 as u32) << 16) | ((a[3] as u8 as u32) << 24)
}

const KV_IQ3XXS: [u32; 4] =
    [pack4([-62, -52, -44, -36]), pack4([-28, -20, -12, -4]), pack4([4, 12, 20, 28]), pack4([36, 44, 52, 62])];

/// `prmt(a, b, s)` helper.
#[inline(always)]
fn prmt(a: u32, b: u32, s: u32) -> u32 {
    let o: u32;
    unsafe {
        core::arch::asm!("prmt.b32 {o}, {a}, {b}, {s};", o = out(reg32) o, a = in(reg32) a, b = in(reg32) b, s = in(reg32) s, options(pure, nomem, nostack));
    }
    o
}

/// Convert 4 packed `q4` nibbles (low 4 bits of each byte, `0..15`) to signed `i8` `2 * q4 - 15`
/// (`{-15, -13, ..., -1, +1, ..., +15}`) with zero borrows and zero lookup tables.
#[inline(always)]
fn iq3s_nibs_to_i8(q: u32) -> u32 {
    ((q << 1).wrapping_add(0x7171_7171)) ^ 0x8080_8080
}

#[inline(always)]
unsafe fn ldv4(p: *const u8) -> (u32, u32, u32, u32) {
    let (a, b, c, d): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.b32 {{{a},{b},{c},{d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg64) p, options(pure, readonly, nostack),
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn ldv2(p: *const u8) -> (u32, u32) {
    let (a, b): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.b32 {{{a},{b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b,
        p = in(reg64) p, options(pure, readonly, nostack),
    );
    (a, b)
}

#[inline(always)]
unsafe fn st_v4(p: *mut u8, a: u32, b: u32, c: u32, d: u32) {
    core::arch::asm!(
        "st.global.v4.b32 [{p}], {{{a},{b},{c},{d}}};",
        p = in(reg64) p, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c, d = in(reg32) d,
        options(nostack),
    );
}

#[inline(always)]
unsafe fn st_v2(p: *mut u8, a: u32, b: u32) {
    core::arch::asm!(
        "st.global.v2.b32 [{p}], {{{a},{b}}};",
        p = in(reg64) p, a = in(reg32) a, b = in(reg32) b,
        options(nostack),
    );
}

/// Unpack 2 bytes (`q: u16` interleaved 2-bit codes) into two `u32` magnitude words (`{8, 25, 43}`).
#[inline(always)]
fn iq2p3_mag(q16: u32) -> (u32, u32) {
    let g0 = prmt(0x002B_1908, 0, q16 & 0x3333);
    let g1 = prmt(0x002B_1908, 0, (q16 >> 2) & 0x3333);
    (g0, g1)
}

#[inline(always)]
fn pack_iq2_u16(e: [u32; 8]) -> u32 {
    e[0] | (e[4] << 2) | (e[1] << 4) | (e[5] << 6) | (e[2] << 8) | (e[6] << 10) | (e[3] << 12) | (e[7] << 14)
}

#[inline(always)]
fn iq3xxs_mag_to_q4(mag: u32, neg: u32) -> u32 {
    let idx = if mag == 62 { 7 } else { (mag - 4) >> 3 };
    if neg != 0 {
        7 - idx
    } else {
        8 + idx
    }
}

// ---------------------------------------------------------------------------------------------
// Load-time GPU repack kernels (1 thread = 1 superblock of 256 weights).
// ---------------------------------------------------------------------------------------------

/// Repack `IQ3_S` (`110 B/sb`) -> `IQ3S4` (`qs: 128 B/sb`, `meta: 8 B/sb`).
/// Launch: `block = (128, 1, 1)`, `grid = (ceil(total_sb / 128), 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn repack_iq3s_to_s4(out_qs: *mut u8, out_meta: *mut u8, src: *const u8, total_sb: u32) {
    let sb = _block_idx_x() as u32 * 128 + _thread_idx_x() as u32;
    if sb >= total_sb {
        return;
    }
    let sp = src.add(sb as usize * 110);
    let qp = out_qs.add(sb as usize * 128);
    let mp = out_meta.add(sb as usize * 8);

    // meta: scales (4B, 4B-aligned) + d (2B) + pad (2B)
    let d_u16 = ldu16(sp) as u16;
    let sc_u32 = ld2(sp.add(106));
    *(mp as *mut u32) = sc_u32;
    *(mp.add(4) as *mut u16) = d_u16;
    *(mp.add(6) as *mut u16) = 0;

    let mut ib = 0u32;
    while ib < 8 {
        let qh = ldu8(sp.add(66 + ib as usize));
        let qa = ld2(sp.add(2 + 8 * ib as usize));
        let qb = ld2(sp.add(2 + 8 * ib as usize + 4));
        let signs32 = ld2(sp.add(74 + 4 * ib as usize));
        let mut words = [0u32; 4];
        let mut grp = 0u32;
        while grp < 4 {
            let l0 = grp * 2;
            let q = if grp < 2 { qa } else { qb };
            let i0 = ((q >> (8 * (l0 & 3))) & 0xff) | ((qh << (8 - l0)) & 0x100);
            let i1 = ((q >> (8 * ((l0 + 1) & 3))) & 0xff) | ((qh << (7 - l0)) & 0x100);
            let g0 = *IQ3S_GRID.as_ptr().add(i0 as usize);
            let g1 = *IQ3S_GRID.as_ptr().add(i1 as usize);
            let sp8 = (signs32 >> (8 * grp)) & 0xff;
            let mut b0 = 0u32;
            let mut b1 = 0u32;
            let mut k = 0u32;
            while k < 4 {
                let m0 = (g0 >> (8 * k)) & 0xff;
                let s0 = (sp8 >> k) & 1;
                let q0 = if s0 != 0 { (15 - m0) >> 1 } else { (15 + m0) >> 1 };
                b0 |= q0 << (8 * k);
                let m1 = (g1 >> (8 * k)) & 0xff;
                let s1 = (sp8 >> (k + 4)) & 1;
                let q1 = if s1 != 0 { (15 - m1) >> 1 } else { (15 + m1) >> 1 };
                b1 |= q1 << (8 * k);
                k += 1;
            }
            // Pack lo = elems 0..16, hi = elems 16..32 matching Q4_0/IQ4_XS layout.
            if grp < 2 {
                words[2 * grp as usize] = b0;
                words[2 * grp as usize + 1] = b1;
            } else {
                words[2 * (grp - 2) as usize] |= b0 << 4;
                words[2 * (grp - 2) as usize + 1] |= b1 << 4;
            }
            grp += 1;
        }
        st_v4(qp.add(16 * ib as usize), words[0], words[1], words[2], words[3]);
        ib += 1;
    }
}

/// Repack `IQ3_XXS` (`98 B/sb`) -> `IQ3X4` (`qs: 128 B/sb`, `meta: 8 B/sb`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn repack_iq3xxs_to_x4(
    out_qs: *mut u8,
    out_meta: *mut u8,
    src: *const u8,
    total_sb: u32,
) {
    let sb = _block_idx_x() as u32 * 128 + _thread_idx_x() as u32;
    if sb >= total_sb {
        return;
    }
    let sp = src.add(sb as usize * 98);
    let qp = out_qs.add(sb as usize * 128);
    let mp = out_meta.add(sb as usize * 8);

    let mut sc_pack = 0u32;
    let mut ib = 0u32;
    while ib < 8 {
        let aux = ld2(sp.add(66 + 4 * ib as usize));
        sc_pack |= (aux >> 28) << (4 * ib);
        let qa = ld2(sp.add(2 + 8 * ib as usize));
        let qb = ld2(sp.add(2 + 8 * ib as usize + 4));
        let mut words = [0u32; 4];
        let mut grp = 0u32;
        while grp < 4 {
            let l0 = grp * 2;
            let q = if grp < 2 { qa } else { qb };
            let i0 = (q >> (8 * (l0 & 3))) & 0xff;
            let i1 = (q >> (8 * ((l0 + 1) & 3))) & 0xff;
            let g0 = *IQ3XXS_GRID.as_ptr().add(i0 as usize);
            let g1 = *IQ3XXS_GRID.as_ptr().add(i1 as usize);
            let sp8 = ksigns_byte(aux >> (7 * grp));
            let mut b0 = 0u32;
            let mut b1 = 0u32;
            let mut k = 0u32;
            while k < 4 {
                b0 |= iq3xxs_mag_to_q4((g0 >> (8 * k)) & 0xff, (sp8 >> k) & 1) << (8 * k);
                b1 |= iq3xxs_mag_to_q4((g1 >> (8 * k)) & 0xff, (sp8 >> (k + 4)) & 1) << (8 * k);
                k += 1;
            }
            if grp < 2 {
                words[2 * grp as usize] = b0;
                words[2 * grp as usize + 1] = b1;
            } else {
                words[2 * (grp - 2) as usize] |= b0 << 4;
                words[2 * (grp - 2) as usize + 1] |= b1 << 4;
            }
            grp += 1;
        }
        st_v4(qp.add(16 * ib as usize), words[0], words[1], words[2], words[3]);
        ib += 1;
    }
    *(mp as *mut u32) = sc_pack;
    *(mp.add(4) as *mut u16) = ldu16(sp) as u16;
    *(mp.add(6) as *mut u16) = 0;
}

/// Repack `IQ2_XXS` (`16`), `IQ2_XS` (`17`), or `IQ2_S` (`22`) -> unified `IQ2P3`
/// (`mag: 64 B/sb`, `sgn: 32 B/sb`, `meta: 12 B/sb`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn repack_iq2_to_p3(
    out_mag: *mut u8,
    out_sgn: *mut u8,
    out_meta: *mut u8,
    src: *const u8,
    ty: u32,
    total_sb: u32,
) {
    let sb = _block_idx_x() as u32 * 128 + _thread_idx_x() as u32;
    if sb >= total_sb {
        return;
    }
    let bsz: usize = match ty {
        16 => 66,
        17 => 74,
        _ => 82,
    };
    let sp = src.add(sb as usize * bsz);
    let mg = out_mag.add(sb as usize * 64);
    let sg = out_sgn.add(sb as usize * 32);
    let mp = out_meta.add(sb as usize * 12);

    *(mp as *mut u16) = ldu16(sp) as u16;
    *(mp.add(10) as *mut u16) = 0;

    let mut ib = 0u32;
    while ib < 8 {
        let mut mag_w0 = 0u32;
        let mut mag_w1 = 0u32;
        let mut sgn_w = 0u32;
        let sc_byte: u8;
        match ty {
            16 => {
                // IQ2_XXS
                let q2 = ld2(sp.add(2 + 8 * ib as usize));
                let aux = ld2(sp.add(2 + 8 * ib as usize + 4));
                let sn = (aux >> 28) as u8;
                sc_byte = sn | (sn << 4);
                let mut grp = 0u32;
                while grp < 4 {
                    let gi = (q2 >> (8 * grp)) & 0xff;
                    let g0 = *IQ2XXS_GRID.as_ptr().add((gi * 2) as usize);
                    let g1 = *IQ2XXS_GRID.as_ptr().add((gi * 2 + 1) as usize);
                    let sb8 = ksigns_byte(aux >> (7 * grp));
                    let mut e = [0u32; 8];
                    let mut k = 0usize;
                    while k < 4 {
                        e[k] = ((g0 >> (8 * k)) & 0xff) >> 4;
                        e[k + 4] = ((g1 >> (8 * k)) & 0xff) >> 4;
                        k += 1;
                    }
                    let q16 = pack_iq2_u16(e);
                    if grp < 2 {
                        mag_w0 |= q16 << (16 * grp);
                    } else {
                        mag_w1 |= q16 << (16 * (grp - 2));
                    }
                    sgn_w |= sb8 << (8 * grp);
                    grp += 1;
                }
            }
            17 => {
                // IQ2_XS
                sc_byte = ldu8(sp.add(66 + ib as usize)) as u8;
                let mut grp = 0u32;
                while grp < 4 {
                    let v = ldu16(sp.add(2 + (4 * ib + grp) as usize * 2));
                    let gi = v & 0x1ff;
                    let g0 = *IQ2XS_GRID.as_ptr().add((gi * 2) as usize);
                    let g1 = *IQ2XS_GRID.as_ptr().add((gi * 2 + 1) as usize);
                    let sb8 = ksigns_byte(v >> 9);
                    let mut e = [0u32; 8];
                    let mut k = 0usize;
                    while k < 4 {
                        e[k] = ((g0 >> (8 * k)) & 0xff) >> 4;
                        e[k + 4] = ((g1 >> (8 * k)) & 0xff) >> 4;
                        k += 1;
                    }
                    let q16 = pack_iq2_u16(e);
                    if grp < 2 {
                        mag_w0 |= q16 << (16 * grp);
                    } else {
                        mag_w1 |= q16 << (16 * (grp - 2));
                    }
                    sgn_w |= sb8 << (8 * grp);
                    grp += 1;
                }
            }
            _ => {
                // IQ2_S
                let qh = ldu8(sp.add(66 + ib as usize));
                sc_byte = ldu8(sp.add(74 + ib as usize)) as u8;
                let mut grp = 0u32;
                while grp < 4 {
                    let qs = ldu8(sp.add(2 + (4 * ib + grp) as usize));
                    let gi = qs | ((qh << (8 - 2 * grp)) & 0x300);
                    let g0 = *IQ2S_GRID.as_ptr().add((gi * 2) as usize);
                    let g1 = *IQ2S_GRID.as_ptr().add((gi * 2 + 1) as usize);
                    let sb8 = ldu8(sp.add(34 + (4 * ib + grp) as usize));
                    let mut e = [0u32; 8];
                    let mut k = 0usize;
                    while k < 4 {
                        e[k] = ((g0 >> (8 * k)) & 0xff) >> 4;
                        e[k + 4] = ((g1 >> (8 * k)) & 0xff) >> 4;
                        k += 1;
                    }
                    let q16 = pack_iq2_u16(e);
                    if grp < 2 {
                        mag_w0 |= q16 << (16 * grp);
                    } else {
                        mag_w1 |= q16 << (16 * (grp - 2));
                    }
                    sgn_w |= sb8 << (8 * grp);
                    grp += 1;
                }
            }
        }
        *mp.add(2 + ib as usize) = sc_byte;
        st_v2(mg.add(8 * ib as usize), mag_w0, mag_w1);
        *(sg.add(4 * ib as usize) as *mut u32) = sgn_w;
        ib += 1;
    }
}

// ---------------------------------------------------------------------------------------------
// Fast m = 1 GEMV kernels (zero shared-memory tables, 128-bit coalesced weight loads).
// Launch: block = (32, 4, 1), grid = (n_out, 1, 1); n_in % 256 == 0.
// ---------------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "ptx-kernel" fn iq3s4_m1(
    y: *mut f32,
    qs: *const u8,
    meta: *const u8,
    act: *const u8,
    n_in: u32,
    n_out: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= n_out as usize {
        return;
    }
    let ty = _thread_idx_y() as u32;
    let tx = _thread_idx_x() as u32;
    let tid = ty * 32 + tx;
    let nb = n_in / 256;
    let ib = tid & 7; // 8 threads per superblock -> 1 coalesced 128B cache line!
    let mut kb = tid >> 3;
    let qrow = qs.add(row * nb as usize * 128);
    let mrow = meta.add(row * nb as usize * 8);
    let mut acc = 0.0f32;
    while kb < nb {
        let (v0, v1, v2, v3) = ldv4(qrow.add(kb as usize * 128 + ib as usize * 16));
        let ab = act.add((kb as usize * 8 + ib as usize) * 40);
        let mut s = 0i32;
        s = dp4a(v0 & 0x0f0f_0f0f, aq(ab, 0), s);
        s = dp4a(v1 & 0x0f0f_0f0f, aq(ab, 1), s);
        s = dp4a(v2 & 0x0f0f_0f0f, aq(ab, 2), s);
        s = dp4a(v3 & 0x0f0f_0f0f, aq(ab, 3), s);
        s = dp4a((v0 >> 4) & 0x0f0f_0f0f, aq(ab, 4), s);
        s = dp4a((v1 >> 4) & 0x0f0f_0f0f, aq(ab, 5), s);
        s = dp4a((v2 >> 4) & 0x0f0f_0f0f, aq(ab, 6), s);
        s = dp4a((v3 >> 4) & 0x0f0f_0f0f, aq(ab, 7), s);
        let mp = mrow.add(kb as usize * 8);
        let sc = (ldu8(mp.add((ib >> 1) as usize)) >> (4 * (ib & 1))) & 0xf;
        let mult = (1 + 2 * sc) as i32;
        acc += ldf16(mp.add(4)) * ad(ab) * (((2 * s - 15 * asum(ab)) * mult) as f32);
        kb += 16;
    }
    let sm = smem();
    let s = warp_sum(acc);
    if tx == 0 {
        *sm.add(ty as usize) = s;
    }
    _syncthreads();
    if ty == 0 && tx == 0 {
        *y.add(row) = *sm + *sm.add(1) + *sm.add(2) + *sm.add(3);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn iq3x4_m1(
    y: *mut f32,
    qs: *const u8,
    meta: *const u8,
    act: *const u8,
    n_in: u32,
    n_out: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= n_out as usize {
        return;
    }
    let ty = _thread_idx_y() as u32;
    let tx = _thread_idx_x() as u32;
    let tid = ty * 32 + tx;
    let nb = n_in / 256;
    let ib = tid & 7;
    let mut kb = tid >> 3;
    let qrow = qs.add(row * nb as usize * 128);
    let mrow = meta.add(row * nb as usize * 8);
    let mut acc = 0.0f32;
    while kb < nb {
        let (v0, v1, v2, v3) = ldv4(qrow.add(kb as usize * 128 + ib as usize * 16));
        let ab = act.add((kb as usize * 8 + ib as usize) * 40);
        let (l0, h0) = lut16(v0, &KV_IQ3XXS);
        let (l1, h1) = lut16(v1, &KV_IQ3XXS);
        let (l2, h2) = lut16(v2, &KV_IQ3XXS);
        let (l3, h3) = lut16(v3, &KV_IQ3XXS);
        let mut s = 0i32;
        s = dp4a(l0, aq(ab, 0), s);
        s = dp4a(l1, aq(ab, 1), s);
        s = dp4a(l2, aq(ab, 2), s);
        s = dp4a(l3, aq(ab, 3), s);
        s = dp4a(h0, aq(ab, 4), s);
        s = dp4a(h1, aq(ab, 5), s);
        s = dp4a(h2, aq(ab, 6), s);
        s = dp4a(h3, aq(ab, 7), s);
        let mp = mrow.add(kb as usize * 8);
        let sc = (ldu8(mp.add((ib >> 1) as usize)) >> (4 * (ib & 1))) & 0xf;
        let mult = (2 * sc + 1) as f32 * 0.25;
        acc += ldf16(mp.add(4)) * ad(ab) * (s as f32) * mult;
        kb += 16;
    }
    let sm = smem();
    let s = warp_sum(acc);
    if tx == 0 {
        *sm.add(ty as usize) = s;
    }
    _syncthreads();
    if ty == 0 && tx == 0 {
        *y.add(row) = *sm + *sm.add(1) + *sm.add(2) + *sm.add(3);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn iq2p3_m1(
    y: *mut f32,
    mag: *const u8,
    sgn: *const u8,
    meta: *const u8,
    act: *const u8,
    n_in: u32,
    n_out: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= n_out as usize {
        return;
    }
    let ty = _thread_idx_y() as u32;
    let tx = _thread_idx_x() as u32;
    let tid = ty * 32 + tx;
    let nb = n_in / 256;
    let ib = tid & 7;
    let mut kb = tid >> 3;
    let mrow_mag = mag.add(row * nb as usize * 64);
    let mrow_sgn = sgn.add(row * nb as usize * 32);
    let mrow = meta.add(row * nb as usize * 12);
    let mut acc = 0.0f32;
    while kb < nb {
        let (mw0, mw1) = ldv2(mrow_mag.add(kb as usize * 64 + ib as usize * 8));
        let sw = ld4(mrow_sgn.add(kb as usize * 32 + ib as usize * 4));
        let ab = act.add((kb as usize * 8 + ib as usize) * 40);
        let (g0, g1) = iq2p3_mag(mw0);
        let (g0, g1) = iq_sign_pair(g0, g1, sw);
        let (g2, g3) = iq2p3_mag(mw0 >> 16);
        let (g2, g3) = iq_sign_pair(g2, g3, sw >> 8);
        let mut s0 = dp4a(g1, aq(ab, 1), dp4a(g0, aq(ab, 0), 0));
        s0 = dp4a(g3, aq(ab, 3), dp4a(g2, aq(ab, 2), s0));

        let (g4, g5) = iq2p3_mag(mw1);
        let (g4, g5) = iq_sign_pair(g4, g5, sw >> 16);
        let (g6, g7) = iq2p3_mag(mw1 >> 16);
        let (g6, g7) = iq_sign_pair(g6, g7, sw >> 24);
        let mut s1 = dp4a(g5, aq(ab, 5), dp4a(g4, aq(ab, 4), 0));
        s1 = dp4a(g7, aq(ab, 7), dp4a(g6, aq(ab, 6), s1));

        let mp = mrow.add(kb as usize * 12);
        let sc = ldu8(mp.add(2 + ib as usize));
        let ls0 = (2 * (sc & 0xf) + 1) as i32;
        let ls1 = (2 * (sc >> 4) + 1) as i32;
        acc += ldf16(mp) * ad(ab) * ((s0 * ls0 + s1 * ls1) as f32) * 0.125;
        kb += 16;
    }
    let sm = smem();
    let s = warp_sum(acc);
    if tx == 0 {
        *sm.add(ty as usize) = s;
    }
    _syncthreads();
    if ty == 0 && tx == 0 {
        *y.add(row) = *sm + *sm.add(1) + *sm.add(2) + *sm.add(3);
    }
}

// ---------------------------------------------------------------------------------------------
// Fast m = 2..64 int8 tensor-core MMQ kernels (100% 16B-aligned, ZERO grid tables, 2-stage cp.async).
// Launch: block = (128, 1, 1), grid = (ceil(n_out / 64), 1, 1),
//   smem = 2 * 64 * RAW_BYTES + 2 * (8 * NT) * 336.
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "mma")]
mod mmq_fast {
    use super::*;

    core::arch::global_asm!(".extern .shared .align 16 .b8 iq_fast_dyn[];");

    const ROWS: u32 = 64;
    const ARS: u32 = 336;
    const MAGIC: i32 = 0x4B40_0000;
    const MAGIC4: [i32; 4] = [MAGIC; 4];

    #[inline(always)]
    fn unmagic(x: i32) -> f32 {
        f32::from_bits(x as u32) - 12582912.0
    }

    #[inline(always)]
    unsafe fn lds(a: u32) -> u32 {
        let o: u32;
        core::arch::asm!("ld.shared.b32 {o}, [{a}];", o = out(reg32) o, a = in(reg32) a, options(readonly, nostack));
        o
    }
    #[inline(always)]
    unsafe fn s8(a: u32) -> u32 {
        let o: u32;
        core::arch::asm!("{{ .reg .b16 %h; ld.shared.u8 %h, [{a}]; cvt.u32.u8 {o}, %h; }}", o = out(reg32) o, a = in(reg32) a, options(readonly, nostack));
        o
    }
    #[inline(always)]
    unsafe fn s16(a: u32) -> u32 {
        let o: u32;
        core::arch::asm!("{{ .reg .b16 %h; ld.shared.u16 %h, [{a}]; cvt.u32.u16 {o}, %h; }}", o = out(reg32) o, a = in(reg32) a, options(readonly, nostack));
        o
    }
    #[inline(always)]
    unsafe fn sf16(a: u32) -> f32 {
        let o: u32;
        core::arch::asm!(
            "{{ .reg .b16 %h; .reg .f32 %f; ld.shared.b16 %h, [{a}]; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
            o = out(reg32) o, a = in(reg32) a, options(readonly, nostack),
        );
        f32::from_bits(o)
    }
    #[inline(always)]
    unsafe fn cp16(dst: u32, src: *const u8) {
        core::arch::asm!("cp.async.cg.shared.global [{d}], [{s}], 16;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
    }
    #[inline(always)]
    unsafe fn cp_commit() {
        core::arch::asm!("cp.async.commit_group;", options(nostack));
    }
    #[inline(always)]
    unsafe fn cp_wait1() {
        core::arch::asm!("cp.async.wait_group 1;", options(nostack));
    }
    #[inline(always)]
    unsafe fn mma_k32(a: [u32; 4], b: [u32; 2], c: [i32; 4]) -> [i32; 4] {
        let (d0, d1, d2, d3): (i32, i32, i32, i32);
        core::arch::asm!(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{c0},{c1},{c2},{c3}}};",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1],
            c0 = in(reg32) c[0], c1 = in(reg32) c[1], c2 = in(reg32) c[2], c3 = in(reg32) c[3],
            options(pure, nomem, nostack),
        );
        [d0, d1, d2, d3]
    }
    #[inline(always)]
    unsafe fn mma_k16(a0: u32, a1: u32, b: u32, c: [i32; 4]) -> [i32; 4] {
        let (d0, d1, d2, d3): (i32, i32, i32, i32);
        core::arch::asm!(
            "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1}}}, {{{b0}}}, {{{c0},{c1},{c2},{c3}}};",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            a0 = in(reg32) a0, a1 = in(reg32) a1, b0 = in(reg32) b,
            c0 = in(reg32) c[0], c1 = in(reg32) c[1], c2 = in(reg32) c[2], c3 = in(reg32) c[3],
            options(pure, nomem, nostack),
        );
        [d0, d1, d2, d3]
    }

    macro_rules! rep {
        ($lim:expr, $f:ident) => {
            rep!(@ $lim, $f, 0 1 2 3 4 5 6 7)
        };
        (@ $lim:expr, $f:ident, $($j:literal)*) => { $( if $j < $lim { $f!($j); } )* };
    }

    /// `IQ3S4` / `IQ3X4` MMQ (`qs` 128B/sb 16B-aligned, `meta` 8B/sb read via `ld.global.nc`).
    /// `IS_S4 = true`: exact `2 * q4 - 15` (zero LUT); `false`: `lut16(KV_IQ3XXS)`.
    #[inline(always)]
    unsafe fn mmq_q4_fast<const IS_S4: bool, const NT: usize>(
        y: *mut f32,
        qs: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let tok = NT as u32 * 8;
        let tid = _thread_idx_x() as u32;
        let (warp, lane) = (tid >> 5, tid & 31);
        let (g, t) = (lane >> 2, lane & 3);
        let row0 = _block_idx_x() as u32 * ROWS;
        let nb = n_in / 256;
        let astride = (n_in / 32) as usize * 40;
        let rb_q = nb as usize * 128;
        let rb_m = nb as usize * 8;
        let base: u32;
        core::arch::asm!("mov.u32 {0}, iq_fast_dyn;", out(reg32) base);
        let raw_bytes = ROWS * 128;
        let act0 = base + 2 * raw_bytes;
        let act_bytes = tok * ARS;

        macro_rules! issue {
            ($kb:expr, $stage:expr) => {{
                let kb: u32 = $kb;
                let stage: u32 = $stage;
                let rawp = base + stage * raw_bytes;
                let mut idx = tid;
                while idx < ROWS * 8 {
                    let r = idx >> 3;
                    let c = idx & 7;
                    let rr = row0 + r;
                    let row = if rr < n_out { rr } else { n_out - 1 };
                    cp16(rawp + r * 128 + c * 16, qs.add(row as usize * rb_q + kb as usize * 128 + c as usize * 16));
                    idx += 128;
                }
                let ap = act0 + stage * act_bytes;
                let mut idx = tid;
                while idx < tok * 20 {
                    let tk = idx / 20;
                    let c = idx - tk * 20;
                    if tk < m {
                        cp16(
                            ap + tk * ARS + 16 * c,
                            act.add(tk as usize * astride + kb as usize * 320 + 16 * c as usize),
                        );
                    }
                    idx += 128;
                }
                cp_commit();
            }};
        }

        let mut acc = [[0.0f32; 4]; NT];
        let ra = warp * 16 + g;
        let rbw = ra + 8;
        let rowa = if row0 + ra < n_out { row0 + ra } else { n_out - 1 };
        let rowb = if row0 + rbw < n_out { row0 + rbw } else { n_out - 1 };
        let ma_base = meta.add(rowa as usize * rb_m);
        let mb_base = meta.add(rowb as usize * rb_m);
        issue!(0, 0);
        let mut kb = 0u32;
        while kb < nb {
            if kb + 1 < nb {
                issue!(kb + 1, (kb + 1) & 1);
            } else {
                cp_commit();
            }
            cp_wait1();
            _syncthreads();
            let stage = kb & 1;
            let pa = base + stage * raw_bytes + ra * 128;
            let pb = base + stage * raw_bytes + rbw * 128;
            let ap = act0 + stage * act_bytes;
            let mpa = ma_base.add(kb as usize * 8);
            let mpb = mb_base.add(kb as usize * 8);
            let sca = ld4(mpa);
            let scb = ld4(mpb);
            let da_w = ldf16(mpa.add(4));
            let db_w = ldf16(mpb.add(4));
            let mut sb = 0u32;
            while sb < 8 {
                let qa = lds(pa + 16 * sb + 4 * t);
                let qb = lds(pb + 16 * sb + 4 * t);
                let (al0, al1, bl0, bl1) = if IS_S4 {
                    (
                        iq3s_nibs_to_i8(qa & 0x0f0f_0f0f),
                        iq3s_nibs_to_i8((qa >> 4) & 0x0f0f_0f0f),
                        iq3s_nibs_to_i8(qb & 0x0f0f_0f0f),
                        iq3s_nibs_to_i8((qb >> 4) & 0x0f0f_0f0f),
                    )
                } else {
                    let (a0, a1) = lut16(qa, &KV_IQ3XXS);
                    let (b0, b1) = lut16(qb, &KV_IQ3XXS);
                    (a0, a1, b0, b1)
                };
                let sa_n = (sca >> (4 * sb)) & 0xf;
                let sb_n = (scb >> (4 * sb)) & 0xf;
                let (sa_f, sb_f) = if IS_S4 {
                    (da_w * (1 + 2 * sa_n) as f32, db_w * (1 + 2 * sb_n) as f32)
                } else {
                    (da_w * (2 * sa_n + 1) as f32 * 0.25, db_w * (2 * sb_n + 1) as f32 * 0.25)
                };
                let mut xl = [[0i32; 4]; NT];
                macro_rules! mma_tile {
                    ($i:literal) => {{
                        let bp = ap + ($i * 8 + g) * ARS + sb * 40 + 8 + 4 * t;
                        xl[$i] = mma_k32([al0, bl0, al1, bl1], [lds(bp), lds(bp + 16)], MAGIC4);
                    }};
                }
                macro_rules! epi_tile {
                    ($i:literal) => {{
                        let pd = ap + ($i * 8 + 2 * t) * ARS + sb * 40;
                        let da0 = f32::from_bits(lds(pd));
                        let da1 = f32::from_bits(lds(pd + ARS));
                        let x = xl[$i];
                        let r = &mut acc[$i];
                        r[0] += (da0 * sa_f) * unmagic(x[0]);
                        r[1] += (da1 * sa_f) * unmagic(x[1]);
                        r[2] += (da0 * sb_f) * unmagic(x[2]);
                        r[3] += (da1 * sb_f) * unmagic(x[3]);
                    }};
                }
                rep!(NT, mma_tile);
                rep!(NT, epi_tile);
                sb += 1;
            }
            _syncthreads();
            kb += 1;
        }
        macro_rules! out {
            ($i:literal) => {{
                let c0 = $i * 8 + 2 * t;
                let (ya, yb) = (row0 + ra, row0 + rbw);
                if c0 < m {
                    if ya < n_out {
                        *y.add(c0 as usize * n_out as usize + ya as usize) = acc[$i][0];
                    }
                    if yb < n_out {
                        *y.add(c0 as usize * n_out as usize + yb as usize) = acc[$i][2];
                    }
                }
                if c0 + 1 < m {
                    if ya < n_out {
                        *y.add((c0 + 1) as usize * n_out as usize + ya as usize) = acc[$i][1];
                    }
                    if yb < n_out {
                        *y.add((c0 + 1) as usize * n_out as usize + yb as usize) = acc[$i][3];
                    }
                }
            }};
        }
        rep!(NT, out);
    }

    /// `IQ2P3` MMQ (`mag`: 64B/sb, `sgn`: 32B/sb -> 96B/sb 16B-aligned, `meta`: 12B/sb).
    #[inline(always)]
    unsafe fn mmq_iq2p3<const NT: usize>(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let tok = NT as u32 * 8;
        let tid = _thread_idx_x() as u32;
        let (warp, lane) = (tid >> 5, tid & 31);
        let (g, t) = (lane >> 2, lane & 3);
        let row0 = _block_idx_x() as u32 * ROWS;
        let nb = n_in / 256;
        let astride = (n_in / 32) as usize * 40;
        let rb_mg = nb as usize * 64;
        let rb_sg = nb as usize * 32;
        let rb_m = nb as usize * 12;
        let base: u32;
        core::arch::asm!("mov.u32 {0}, iq_fast_dyn;", out(reg32) base);
        let raw_bytes = ROWS * 96; // 64B mag + 32B sgn per row
        let act0 = base + 2 * raw_bytes;
        let act_bytes = tok * ARS;

        macro_rules! issue {
            ($kb:expr, $stage:expr) => {{
                let kb: u32 = $kb;
                let stage: u32 = $stage;
                let rawp = base + stage * raw_bytes;
                let mut idx = tid;
                while idx < ROWS * 6 {
                    let r = idx / 6;
                    let c = idx - r * 6;
                    let rr = row0 + r;
                    let row = if rr < n_out { rr } else { n_out - 1 };
                    let dst = rawp + r * 96 + c * 16;
                    if c < 4 {
                        cp16(dst, mag.add(row as usize * rb_mg + kb as usize * 64 + c as usize * 16));
                    } else {
                        cp16(dst, sgn.add(row as usize * rb_sg + kb as usize * 32 + (c - 4) as usize * 16));
                    }
                    idx += 128;
                }
                let ap = act0 + stage * act_bytes;
                let mut idx = tid;
                while idx < tok * 20 {
                    let tk = idx / 20;
                    let c = idx - tk * 20;
                    if tk < m {
                        cp16(
                            ap + tk * ARS + 16 * c,
                            act.add(tk as usize * astride + kb as usize * 320 + 16 * c as usize),
                        );
                    }
                    idx += 128;
                }
                cp_commit();
            }};
        }

        let mut acc = [[0.0f32; 4]; NT];
        let ra = warp * 16 + g;
        let rbw = ra + 8;
        let rowa = if row0 + ra < n_out { row0 + ra } else { n_out - 1 };
        let rowb = if row0 + rbw < n_out { row0 + rbw } else { n_out - 1 };
        let ma_base = meta.add(rowa as usize * rb_m);
        let mb_base = meta.add(rowb as usize * rb_m);
        issue!(0, 0);
        let mut kb = 0u32;
        while kb < nb {
            if kb + 1 < nb {
                issue!(kb + 1, (kb + 1) & 1);
            } else {
                cp_commit();
            }
            cp_wait1();
            _syncthreads();
            let stage = kb & 1;
            let pa = base + stage * raw_bytes + ra * 96;
            let pb = base + stage * raw_bytes + rbw * 96;
            let ap = act0 + stage * act_bytes;
            let mpa = ma_base.add(kb as usize * 12);
            let mpb = mb_base.add(kb as usize * 12);
            let da_w = ldf16(mpa) * 0.125;
            let db_w = ldf16(mpb) * 0.125;
            let (gs, h) = (t >> 1, t & 1);
            let mut sb = 0u32;
            while sb < 8 {
                let sc_a = ldu8(mpa.add(2 + sb as usize));
                let sc_b = ldu8(mpb.add(2 + sb as usize));
                let sa0 = da_w * (2 * (sc_a & 0xf) + 1) as f32;
                let sa1 = da_w * (2 * (sc_a >> 4) + 1) as f32;
                let sb0 = db_w * (2 * (sc_b & 0xf) + 1) as f32;
                let sb1 = db_w * (2 * (sc_b >> 4) + 1) as f32;

                // grp0 = gs (first 16 weights), grp1 = gs + 2 (second 16 weights)
                let (ma0, ma1) = (s16(pa + 8 * sb + 2 * gs), s16(pa + 8 * sb + 2 * (gs + 2)));
                let (mb0, mb1) = (s16(pb + 8 * sb + 2 * gs), s16(pb + 8 * sb + 2 * (gs + 2)));
                let (sga0, sga1) = (s8(pa + 64 + 4 * sb + gs), s8(pa + 64 + 4 * sb + gs + 2));
                let (sgb0, sgb1) = (s8(pb + 64 + 4 * sb + gs), s8(pb + 64 + 4 * sb + gs + 2));

                let (ga0l, ga0h) = iq2p3_mag(ma0);
                let (ga1l, ga1h) = iq2p3_mag(ma1);
                let (gb0l, gb0h) = iq2p3_mag(mb0);
                let (gb1l, gb1h) = iq2p3_mag(mb1);
                let fa0 = iq_neg_nib(if h == 0 { ga0l } else { ga0h }, sga0 >> (4 * h));
                let fa1 = iq_neg_nib(if h == 0 { ga1l } else { ga1h }, sga1 >> (4 * h));
                let fb0 = iq_neg_nib(if h == 0 { gb0l } else { gb0h }, sgb0 >> (4 * h));
                let fb1 = iq_neg_nib(if h == 0 { gb1l } else { gb1h }, sgb1 >> (4 * h));

                let mut xl = [[0i32; 4]; NT];
                let mut xh = [[0i32; 4]; NT];
                macro_rules! mma_tile {
                    ($i:literal) => {{
                        let bp = ap + ($i * 8 + g) * ARS + sb * 40 + 8 + 4 * t;
                        xl[$i] = mma_k16(fa0, fb0, lds(bp), MAGIC4);
                        xh[$i] = mma_k16(fa1, fb1, lds(bp + 16), MAGIC4);
                    }};
                }
                macro_rules! epi_tile {
                    ($i:literal) => {{
                        let pd = ap + ($i * 8 + 2 * t) * ARS + sb * 40;
                        let da0 = f32::from_bits(lds(pd));
                        let da1 = f32::from_bits(lds(pd + ARS));
                        let (lo_a, hi_a) = (xl[$i], xh[$i]);
                        let r = &mut acc[$i];
                        r[0] += da0 * (unmagic(lo_a[0]) * sa0 + unmagic(hi_a[0]) * sa1);
                        r[1] += da1 * (unmagic(lo_a[1]) * sa0 + unmagic(hi_a[1]) * sa1);
                        r[2] += da0 * (unmagic(lo_a[2]) * sb0 + unmagic(hi_a[2]) * sb1);
                        r[3] += da1 * (unmagic(lo_a[3]) * sb0 + unmagic(hi_a[3]) * sb1);
                    }};
                }
                rep!(NT, mma_tile);
                rep!(NT, epi_tile);
                sb += 1;
            }
            _syncthreads();
            kb += 1;
        }
        macro_rules! out {
            ($i:literal) => {{
                let c0 = $i * 8 + 2 * t;
                let (ya, yb) = (row0 + ra, row0 + rbw);
                if c0 < m {
                    if ya < n_out {
                        *y.add(c0 as usize * n_out as usize + ya as usize) = acc[$i][0];
                    }
                    if yb < n_out {
                        *y.add(c0 as usize * n_out as usize + yb as usize) = acc[$i][2];
                    }
                }
                if c0 + 1 < m {
                    if ya < n_out {
                        *y.add((c0 + 1) as usize * n_out as usize + ya as usize) = acc[$i][1];
                    }
                    if yb < n_out {
                        *y.add((c0 + 1) as usize * n_out as usize + yb as usize) = acc[$i][3];
                    }
                }
            }};
        }
        rep!(NT, out);
    }

    macro_rules! q4_entries {
        ($is_s4:expr, [$n1:ident, $n2:ident, $n4:ident, $n8:ident]) => {
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n1(
                y: *mut f32,
                qs: *const u8,
                meta: *const u8,
                act: *const u8,
                m: u32,
                n_in: u32,
                n_out: u32,
            ) {
                mmq_q4_fast::<$is_s4, 1>(y, qs, meta, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n2(
                y: *mut f32,
                qs: *const u8,
                meta: *const u8,
                act: *const u8,
                m: u32,
                n_in: u32,
                n_out: u32,
            ) {
                mmq_q4_fast::<$is_s4, 2>(y, qs, meta, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n4(
                y: *mut f32,
                qs: *const u8,
                meta: *const u8,
                act: *const u8,
                m: u32,
                n_in: u32,
                n_out: u32,
            ) {
                mmq_q4_fast::<$is_s4, 4>(y, qs, meta, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n8(
                y: *mut f32,
                qs: *const u8,
                meta: *const u8,
                act: *const u8,
                m: u32,
                n_in: u32,
                n_out: u32,
            ) {
                mmq_q4_fast::<$is_s4, 8>(y, qs, meta, act, m, n_in, n_out)
            }
        };
    }

    q4_entries!(true, [iq3s4_mmq_nt1, iq3s4_mmq_nt2, iq3s4_mmq_nt4, iq3s4_mmq_nt8]);
    q4_entries!(false, [iq3x4_mmq_nt1, iq3x4_mmq_nt2, iq3x4_mmq_nt4, iq3x4_mmq_nt8]);

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn iq2p3_mmq_nt1(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        mmq_iq2p3::<1>(y, mag, sgn, meta, act, m, n_in, n_out)
    }
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn iq2p3_mmq_nt2(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        mmq_iq2p3::<2>(y, mag, sgn, meta, act, m, n_in, n_out)
    }
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn iq2p3_mmq_nt4(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        mmq_iq2p3::<4>(y, mag, sgn, meta, act, m, n_in, n_out)
    }
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn iq2p3_mmq_nt8(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        mmq_iq2p3::<8>(y, mag, sgn, meta, act, m, n_in, n_out)
    }

    // -----------------------------------------------------------------------------------------
    // v2: ROWS = 32 (2 warps/CTA, 2x CTAs/SM, half weight smem), register-prefetched meta
    //     overlapped with cp.async, branchless cp16 loops for IQ2P3.
    //     Launch: block = (64, 1, 1), grid = (ceil(n_out / 32), 1, 1),
    //       smem = 2 * 32 * RAW_BYTES + 2 * (8 * NT) * 336.
    // -----------------------------------------------------------------------------------------

    const R32: u32 = 32;

    #[inline(always)]
    unsafe fn mmq32_q4_fast<const IS_S4: bool, const NT: usize>(
        y: *mut f32,
        qs: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let tok = NT as u32 * 8;
        let tid = _thread_idx_x() as u32;
        let (warp, lane) = (tid >> 5, tid & 31);
        let (g, t) = (lane >> 2, lane & 3);
        let row0 = _block_idx_x() as u32 * R32;
        let nb = n_in / 256;
        let astride = (n_in / 32) as usize * 40;
        let rb_q = nb as usize * 128;
        let rb_m = nb as usize * 8;
        let base: u32;
        core::arch::asm!("mov.u32 {0}, iq_fast_dyn;", out(reg32) base);
        let raw_bytes = R32 * 128;
        let act0 = base + 2 * raw_bytes;
        let act_bytes = tok * ARS;

        macro_rules! issue {
            ($kb:expr, $stage:expr) => {{
                let kb: u32 = $kb;
                let stage: u32 = $stage;
                let rawp = base + stage * raw_bytes;
                let mut idx = tid;
                while idx < R32 * 8 {
                    let r = idx >> 3;
                    let c = idx & 7;
                    let rr = row0 + r;
                    let row = if rr < n_out { rr } else { n_out - 1 };
                    cp16(rawp + r * 128 + c * 16, qs.add(row as usize * rb_q + kb as usize * 128 + c as usize * 16));
                    idx += 64;
                }
                let ap = act0 + stage * act_bytes;
                let mut idx = tid;
                while idx < tok * 20 {
                    let tk = idx / 20;
                    let c = idx - tk * 20;
                    if tk < m {
                        cp16(
                            ap + tk * ARS + 16 * c,
                            act.add(tk as usize * astride + kb as usize * 320 + 16 * c as usize),
                        );
                    }
                    idx += 64;
                }
                cp_commit();
            }};
        }

        let mut acc = [[0.0f32; 4]; NT];
        let ra = warp * 16 + g;
        let rbw = ra + 8;
        let rowa = if row0 + ra < n_out { row0 + ra } else { n_out - 1 };
        let rowb = if row0 + rbw < n_out { row0 + rbw } else { n_out - 1 };
        let ma_base = meta.add(rowa as usize * rb_m);
        let mb_base = meta.add(rowb as usize * rb_m);
        issue!(0, 0);
        let mut sca_c = ld4(ma_base);
        let mut scb_c = ld4(mb_base);
        let mut da_c = ldf16(ma_base.add(4));
        let mut db_c = ldf16(mb_base.add(4));
        let mut kb = 0u32;
        while kb < nb {
            let (sca_n, scb_n, da_n, db_n) = if kb + 1 < nb {
                issue!(kb + 1, (kb + 1) & 1);
                let mn_a = ma_base.add((kb + 1) as usize * 8);
                let mn_b = mb_base.add((kb + 1) as usize * 8);
                (ld4(mn_a), ld4(mn_b), ldf16(mn_a.add(4)), ldf16(mn_b.add(4)))
            } else {
                cp_commit();
                (0, 0, 0.0, 0.0)
            };
            cp_wait1();
            _syncthreads();
            let stage = kb & 1;
            let pa = base + stage * raw_bytes + ra * 128;
            let pb = base + stage * raw_bytes + rbw * 128;
            let ap = act0 + stage * act_bytes;
            let mut sb = 0u32;
            while sb < 8 {
                let qa = lds(pa + 16 * sb + 4 * t);
                let qb = lds(pb + 16 * sb + 4 * t);
                let (al0, al1, bl0, bl1) = if IS_S4 {
                    (
                        iq3s_nibs_to_i8(qa & 0x0f0f_0f0f),
                        iq3s_nibs_to_i8((qa >> 4) & 0x0f0f_0f0f),
                        iq3s_nibs_to_i8(qb & 0x0f0f_0f0f),
                        iq3s_nibs_to_i8((qb >> 4) & 0x0f0f_0f0f),
                    )
                } else {
                    let (a0, a1) = lut16(qa, &KV_IQ3XXS);
                    let (b0, b1) = lut16(qb, &KV_IQ3XXS);
                    (a0, a1, b0, b1)
                };
                let sa_n = (sca_c >> (4 * sb)) & 0xf;
                let sb_n = (scb_c >> (4 * sb)) & 0xf;
                let (sa_f, sb_f) = if IS_S4 {
                    (da_c * (1 + 2 * sa_n) as f32, db_c * (1 + 2 * sb_n) as f32)
                } else {
                    (da_c * (2 * sa_n + 1) as f32 * 0.25, db_c * (2 * sb_n + 1) as f32 * 0.25)
                };
                let mut xl = [[0i32; 4]; NT];
                macro_rules! mma_tile {
                    ($i:literal) => {{
                        let bp = ap + ($i * 8 + g) * ARS + sb * 40 + 8 + 4 * t;
                        xl[$i] = mma_k32([al0, bl0, al1, bl1], [lds(bp), lds(bp + 16)], MAGIC4);
                    }};
                }
                macro_rules! epi_tile {
                    ($i:literal) => {{
                        let pd = ap + ($i * 8 + 2 * t) * ARS + sb * 40;
                        let da0 = f32::from_bits(lds(pd));
                        let da1 = f32::from_bits(lds(pd + ARS));
                        let x = xl[$i];
                        let r = &mut acc[$i];
                        r[0] += (da0 * sa_f) * unmagic(x[0]);
                        r[1] += (da1 * sa_f) * unmagic(x[1]);
                        r[2] += (da0 * sb_f) * unmagic(x[2]);
                        r[3] += (da1 * sb_f) * unmagic(x[3]);
                    }};
                }
                rep!(NT, mma_tile);
                rep!(NT, epi_tile);
                sb += 1;
            }
            sca_c = sca_n;
            scb_c = scb_n;
            da_c = da_n;
            db_c = db_n;
            _syncthreads();
            kb += 1;
        }
        macro_rules! out {
            ($i:literal) => {{
                let c0 = $i * 8 + 2 * t;
                let (ya, yb) = (row0 + ra, row0 + rbw);
                if c0 < m {
                    if ya < n_out {
                        *y.add(c0 as usize * n_out as usize + ya as usize) = acc[$i][0];
                    }
                    if yb < n_out {
                        *y.add(c0 as usize * n_out as usize + yb as usize) = acc[$i][2];
                    }
                }
                if c0 + 1 < m {
                    if ya < n_out {
                        *y.add((c0 + 1) as usize * n_out as usize + ya as usize) = acc[$i][1];
                    }
                    if yb < n_out {
                        *y.add((c0 + 1) as usize * n_out as usize + yb as usize) = acc[$i][3];
                    }
                }
            }};
        }
        rep!(NT, out);
    }

    #[inline(always)]
    unsafe fn mmq32_iq2p3<const NT: usize>(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let tok = NT as u32 * 8;
        let tid = _thread_idx_x() as u32;
        let (warp, lane) = (tid >> 5, tid & 31);
        let (g, t) = (lane >> 2, lane & 3);
        let row0 = _block_idx_x() as u32 * R32;
        let nb = n_in / 256;
        let astride = (n_in / 32) as usize * 40;
        let rb_mg = nb as usize * 64;
        let rb_sg = nb as usize * 32;
        let rb_m = nb as usize * 12;
        let base: u32;
        core::arch::asm!("mov.u32 {0}, iq_fast_dyn;", out(reg32) base);
        let raw_bytes = R32 * 96; // 64B mag + 32B sgn per row
        let act0 = base + 2 * raw_bytes;
        let act_bytes = tok * ARS;

        macro_rules! issue {
            ($kb:expr, $stage:expr) => {{
                let kb: u32 = $kb;
                let stage: u32 = $stage;
                let rawp = base + stage * raw_bytes;
                // 32 * 4 = 128 mag chunks (branchless power-of-2)
                let mut idx = tid;
                while idx < R32 * 4 {
                    let r = idx >> 2;
                    let c = idx & 3;
                    let rr = row0 + r;
                    let row = if rr < n_out { rr } else { n_out - 1 };
                    cp16(rawp + r * 96 + c * 16, mag.add(row as usize * rb_mg + kb as usize * 64 + c as usize * 16));
                    idx += 64;
                }
                // 32 * 2 = 64 sgn chunks (1 per thread, zero loop!)
                let sr = tid >> 1;
                let sc = tid & 1;
                let srr = row0 + sr;
                let srow = if srr < n_out { srr } else { n_out - 1 };
                cp16(
                    rawp + sr * 96 + 64 + sc * 16,
                    sgn.add(srow as usize * rb_sg + kb as usize * 32 + sc as usize * 16),
                );
                let ap = act0 + stage * act_bytes;
                let mut idx = tid;
                while idx < tok * 20 {
                    let tk = idx / 20;
                    let c = idx - tk * 20;
                    if tk < m {
                        cp16(
                            ap + tk * ARS + 16 * c,
                            act.add(tk as usize * astride + kb as usize * 320 + 16 * c as usize),
                        );
                    }
                    idx += 64;
                }
                cp_commit();
            }};
        }

        let mut acc = [[0.0f32; 4]; NT];
        let ra = warp * 16 + g;
        let rbw = ra + 8;
        let rowa = if row0 + ra < n_out { row0 + ra } else { n_out - 1 };
        let rowb = if row0 + rbw < n_out { row0 + rbw } else { n_out - 1 };
        let ma_base = meta.add(rowa as usize * rb_m);
        let mb_base = meta.add(rowb as usize * rb_m);
        issue!(0, 0);
        let mut ma_c = (ldf16(ma_base) * 0.125, {
            let w0 = ld4(ma_base);
            let w1 = ld4(ma_base.add(4));
            ((w0 >> 16) | ((w1 & 0xffff) << 16), (w1 >> 16) | (ldu16(ma_base.add(8)) << 16))
        });
        let mut mb_c = (ldf16(mb_base) * 0.125, {
            let w0 = ld4(mb_base);
            let w1 = ld4(mb_base.add(4));
            ((w0 >> 16) | ((w1 & 0xffff) << 16), (w1 >> 16) | (ldu16(mb_base.add(8)) << 16))
        });
        let (gs, h) = (t >> 1, t & 1);
        let mut kb = 0u32;
        while kb < nb {
            let (ma_n, mb_n) = if kb + 1 < nb {
                issue!(kb + 1, (kb + 1) & 1);
                let mpa = ma_base.add((kb + 1) as usize * 12);
                let mpb = mb_base.add((kb + 1) as usize * 12);
                let aw0 = ld4(mpa);
                let aw1 = ld4(mpa.add(4));
                let aw2 = ldu16(mpa.add(8));
                let bw0 = ld4(mpb);
                let bw1 = ld4(mpb.add(4));
                let bw2 = ldu16(mpb.add(8));
                (
                    (ldf16(mpa) * 0.125, ((aw0 >> 16) | ((aw1 & 0xffff) << 16), (aw1 >> 16) | (aw2 << 16))),
                    (ldf16(mpb) * 0.125, ((bw0 >> 16) | ((bw1 & 0xffff) << 16), (bw1 >> 16) | (bw2 << 16))),
                )
            } else {
                cp_commit();
                ((0.0, (0, 0)), (0.0, (0, 0)))
            };
            cp_wait1();
            _syncthreads();
            let stage = kb & 1;
            let pa = base + stage * raw_bytes + ra * 96;
            let pb = base + stage * raw_bytes + rbw * 96;
            let ap = act0 + stage * act_bytes;
            let (da_w, (sa_w0, sa_w1)) = ma_c;
            let (db_w, (sb_w0, sb_w1)) = mb_c;
            let mut sb = 0u32;
            while sb < 8 {
                let sw_a = if sb < 4 { sa_w0 } else { sa_w1 };
                let sw_b = if sb < 4 { sb_w0 } else { sb_w1 };
                let sc_a = (sw_a >> (8 * (sb & 3))) & 0xff;
                let sc_b = (sw_b >> (8 * (sb & 3))) & 0xff;
                let sa0 = da_w * (2 * (sc_a & 0xf) + 1) as f32;
                let sa1 = da_w * (2 * (sc_a >> 4) + 1) as f32;
                let sb0 = db_w * (2 * (sc_b & 0xf) + 1) as f32;
                let sb1 = db_w * (2 * (sc_b >> 4) + 1) as f32;

                let (ma0, ma1) = (s16(pa + 8 * sb + 2 * gs), s16(pa + 8 * sb + 2 * (gs + 2)));
                let (mb0, mb1) = (s16(pb + 8 * sb + 2 * gs), s16(pb + 8 * sb + 2 * (gs + 2)));
                let (sga0, sga1) = (s8(pa + 64 + 4 * sb + gs), s8(pa + 64 + 4 * sb + gs + 2));
                let (sgb0, sgb1) = (s8(pb + 64 + 4 * sb + gs), s8(pb + 64 + 4 * sb + gs + 2));

                let (ga0l, ga0h) = iq2p3_mag(ma0);
                let (ga1l, ga1h) = iq2p3_mag(ma1);
                let (gb0l, gb0h) = iq2p3_mag(mb0);
                let (gb1l, gb1h) = iq2p3_mag(mb1);
                let fa0 = iq_neg_nib(if h == 0 { ga0l } else { ga0h }, sga0 >> (4 * h));
                let fa1 = iq_neg_nib(if h == 0 { ga1l } else { ga1h }, sga1 >> (4 * h));
                let fb0 = iq_neg_nib(if h == 0 { gb0l } else { gb0h }, sgb0 >> (4 * h));
                let fb1 = iq_neg_nib(if h == 0 { gb1l } else { gb1h }, sgb1 >> (4 * h));

                let mut xl = [[0i32; 4]; NT];
                let mut xh = [[0i32; 4]; NT];
                macro_rules! mma_tile {
                    ($i:literal) => {{
                        let bp = ap + ($i * 8 + g) * ARS + sb * 40 + 8 + 4 * t;
                        xl[$i] = mma_k16(fa0, fb0, lds(bp), MAGIC4);
                        xh[$i] = mma_k16(fa1, fb1, lds(bp + 16), MAGIC4);
                    }};
                }
                macro_rules! epi_tile {
                    ($i:literal) => {{
                        let pd = ap + ($i * 8 + 2 * t) * ARS + sb * 40;
                        let da0 = f32::from_bits(lds(pd));
                        let da1 = f32::from_bits(lds(pd + ARS));
                        let (lo_a, hi_a) = (xl[$i], xh[$i]);
                        let r = &mut acc[$i];
                        r[0] += da0 * (unmagic(lo_a[0]) * sa0 + unmagic(hi_a[0]) * sa1);
                        r[1] += da1 * (unmagic(lo_a[1]) * sa0 + unmagic(hi_a[1]) * sa1);
                        r[2] += da0 * (unmagic(lo_a[2]) * sb0 + unmagic(hi_a[2]) * sb1);
                        r[3] += da1 * (unmagic(lo_a[3]) * sb0 + unmagic(hi_a[3]) * sb1);
                    }};
                }
                rep!(NT, mma_tile);
                rep!(NT, epi_tile);
                sb += 1;
            }
            ma_c = ma_n;
            mb_c = mb_n;
            _syncthreads();
            kb += 1;
        }
        macro_rules! out {
            ($i:literal) => {{
                let c0 = $i * 8 + 2 * t;
                let (ya, yb) = (row0 + ra, row0 + rbw);
                if c0 < m {
                    if ya < n_out {
                        *y.add(c0 as usize * n_out as usize + ya as usize) = acc[$i][0];
                    }
                    if yb < n_out {
                        *y.add(c0 as usize * n_out as usize + yb as usize) = acc[$i][2];
                    }
                }
                if c0 + 1 < m {
                    if ya < n_out {
                        *y.add((c0 + 1) as usize * n_out as usize + ya as usize) = acc[$i][1];
                    }
                    if yb < n_out {
                        *y.add((c0 + 1) as usize * n_out as usize + yb as usize) = acc[$i][3];
                    }
                }
            }};
        }
        rep!(NT, out);
    }

    macro_rules! q4_entries32 {
        ($is_s4:expr, [$n1:ident, $n2:ident, $n4:ident, $n8:ident]) => {
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n1(
                y: *mut f32,
                qs: *const u8,
                meta: *const u8,
                act: *const u8,
                m: u32,
                n_in: u32,
                n_out: u32,
            ) {
                mmq32_q4_fast::<$is_s4, 1>(y, qs, meta, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n2(
                y: *mut f32,
                qs: *const u8,
                meta: *const u8,
                act: *const u8,
                m: u32,
                n_in: u32,
                n_out: u32,
            ) {
                mmq32_q4_fast::<$is_s4, 2>(y, qs, meta, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n4(
                y: *mut f32,
                qs: *const u8,
                meta: *const u8,
                act: *const u8,
                m: u32,
                n_in: u32,
                n_out: u32,
            ) {
                mmq32_q4_fast::<$is_s4, 4>(y, qs, meta, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n8(
                y: *mut f32,
                qs: *const u8,
                meta: *const u8,
                act: *const u8,
                m: u32,
                n_in: u32,
                n_out: u32,
            ) {
                mmq32_q4_fast::<$is_s4, 8>(y, qs, meta, act, m, n_in, n_out)
            }
        };
    }

    q4_entries32!(true, [iq3s4_mmq32_nt1, iq3s4_mmq32_nt2, iq3s4_mmq32_nt4, iq3s4_mmq32_nt8]);
    q4_entries32!(false, [iq3x4_mmq32_nt1, iq3x4_mmq32_nt2, iq3x4_mmq32_nt4, iq3x4_mmq32_nt8]);

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn iq2p3_mmq32_nt1(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        mmq32_iq2p3::<1>(y, mag, sgn, meta, act, m, n_in, n_out)
    }
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn iq2p3_mmq32_nt2(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        mmq32_iq2p3::<2>(y, mag, sgn, meta, act, m, n_in, n_out)
    }
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn iq2p3_mmq32_nt4(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        mmq32_iq2p3::<4>(y, mag, sgn, meta, act, m, n_in, n_out)
    }
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn iq2p3_mmq32_nt8(
        y: *mut f32,
        mag: *const u8,
        sgn: *const u8,
        meta: *const u8,
        act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        mmq32_iq2p3::<8>(y, mag, sgn, meta, act, m, n_in, n_out)
    }
}

// ---------------------------------------------------------------------------------------------
// v2: 1-warp-per-row pure dp4a multi-column kernels (m = 1, 4, 8, 16).
// Zero weight shared memory, zero cp.async, zero __syncthreads() inside the K loop!
// Launch: block = (32, 4, 1), grid = (ceil(n_out / 4), 1, 1); n_in % 256 == 0.
// Every weight byte is loaded ONCE via 128-bit coalesced ldv4/ldv2; activations hit L1/L2.
// ---------------------------------------------------------------------------------------------

#[inline(always)]
unsafe fn iq3s4_mc_impl<const C: usize>(
    y: *mut f32,
    qs: *const u8,
    meta: *const u8,
    act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    let ty = _thread_idx_y() as u32;
    let tx = _thread_idx_x() as u32;
    let row = (_block_idx_x() as u32 * 4 + ty) as usize;
    if row >= n_out as usize {
        return;
    }
    let nb = n_in / 256;
    let astride = (n_in / 32) as usize * 40;
    let ib = tx & 7; // 8 threads = 128B coalesced line!
    let mut kb = tx >> 3;
    let qrow = qs.add(row * nb as usize * 128);
    let mrow = meta.add(row * nb as usize * 8);
    let mut acc = [0.0f32; C];
    while kb < nb {
        let (v0, v1, v2, v3) = ldv4(qrow.add(kb as usize * 128 + ib as usize * 16));
        let l0 = v0 & 0x0f0f_0f0f;
        let l1 = v1 & 0x0f0f_0f0f;
        let l2 = v2 & 0x0f0f_0f0f;
        let l3 = v3 & 0x0f0f_0f0f;
        let h0 = (v0 >> 4) & 0x0f0f_0f0f;
        let h1 = (v1 >> 4) & 0x0f0f_0f0f;
        let h2 = (v2 >> 4) & 0x0f0f_0f0f;
        let h3 = (v3 >> 4) & 0x0f0f_0f0f;
        let mp = mrow.add(kb as usize * 8);
        let sc = (ldu8(mp.add((ib >> 1) as usize)) >> (4 * (ib & 1))) & 0xf;
        let wm = ldf16(mp.add(4)) * ((1 + 2 * sc) as f32);
        let a_off = (kb as usize * 8 + ib as usize) * 40;
        let mut c = 0usize;
        while c < C {
            if (c as u32) < m {
                let ab = act.add(c * astride + a_off);
                let (d_bits, sum_bits) = ldv2(ab);
                let (a0, a1) = ldv2(ab.add(8));
                let (a2, a3) = ldv2(ab.add(16));
                let (a4, a5) = ldv2(ab.add(24));
                let (a6, a7) = ldv2(ab.add(32));
                let mut s = dp4a(l0, a0, 0);
                s = dp4a(l1, a1, s);
                s = dp4a(l2, a2, s);
                s = dp4a(l3, a3, s);
                s = dp4a(h0, a4, s);
                s = dp4a(h1, a5, s);
                s = dp4a(h2, a6, s);
                s = dp4a(h3, a7, s);
                let da = f32::from_bits(d_bits);
                let sa = sum_bits as i32;
                acc[c] += (da * wm) * ((2 * s - 15 * sa) as f32);
            }
            c += 1;
        }
        kb += 4;
    }
    let mut c = 0usize;
    while c < C {
        let s = warp_sum(acc[c]);
        if tx == 0 && (c as u32) < m {
            *y.add(c * n_out as usize + row) = s;
        }
        c += 1;
    }
}

#[inline(always)]
unsafe fn iq3x4_mc_impl<const C: usize>(
    y: *mut f32,
    qs: *const u8,
    meta: *const u8,
    act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    let ty = _thread_idx_y() as u32;
    let tx = _thread_idx_x() as u32;
    let row = (_block_idx_x() as u32 * 4 + ty) as usize;
    if row >= n_out as usize {
        return;
    }
    let nb = n_in / 256;
    let astride = (n_in / 32) as usize * 40;
    let ib = tx & 7;
    let mut kb = tx >> 3;
    let qrow = qs.add(row * nb as usize * 128);
    let mrow = meta.add(row * nb as usize * 8);
    let mut acc = [0.0f32; C];
    while kb < nb {
        let (v0, v1, v2, v3) = ldv4(qrow.add(kb as usize * 128 + ib as usize * 16));
        let (l0, h0) = lut16(v0, &KV_IQ3XXS);
        let (l1, h1) = lut16(v1, &KV_IQ3XXS);
        let (l2, h2) = lut16(v2, &KV_IQ3XXS);
        let (l3, h3) = lut16(v3, &KV_IQ3XXS);
        let mp = mrow.add(kb as usize * 8);
        let sc = (ldu8(mp.add((ib >> 1) as usize)) >> (4 * (ib & 1))) & 0xf;
        let wm = ldf16(mp.add(4)) * ((2 * sc + 1) as f32 * 0.25);
        let a_off = (kb as usize * 8 + ib as usize) * 40;
        let mut c = 0usize;
        while c < C {
            if (c as u32) < m {
                let ab = act.add(c * astride + a_off);
                let d_bits = ld4(ab);
                let (a0, a1) = ldv2(ab.add(8));
                let (a2, a3) = ldv2(ab.add(16));
                let (a4, a5) = ldv2(ab.add(24));
                let (a6, a7) = ldv2(ab.add(32));
                let mut s = dp4a(l0, a0, 0);
                s = dp4a(l1, a1, s);
                s = dp4a(l2, a2, s);
                s = dp4a(l3, a3, s);
                s = dp4a(h0, a4, s);
                s = dp4a(h1, a5, s);
                s = dp4a(h2, a6, s);
                s = dp4a(h3, a7, s);
                acc[c] += (f32::from_bits(d_bits) * wm) * (s as f32);
            }
            c += 1;
        }
        kb += 4;
    }
    let mut c = 0usize;
    while c < C {
        let s = warp_sum(acc[c]);
        if tx == 0 && (c as u32) < m {
            *y.add(c * n_out as usize + row) = s;
        }
        c += 1;
    }
}

#[inline(always)]
unsafe fn iq2p3_mc_impl<const C: usize>(
    y: *mut f32,
    mag: *const u8,
    sgn: *const u8,
    meta: *const u8,
    act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    let ty = _thread_idx_y() as u32;
    let tx = _thread_idx_x() as u32;
    let row = (_block_idx_x() as u32 * 4 + ty) as usize;
    if row >= n_out as usize {
        return;
    }
    let nb = n_in / 256;
    let astride = (n_in / 32) as usize * 40;
    let ib = tx & 7;
    let mut kb = tx >> 3;
    let mrow_mag = mag.add(row * nb as usize * 64);
    let mrow_sgn = sgn.add(row * nb as usize * 32);
    let mrow = meta.add(row * nb as usize * 12);
    let mut acc = [0.0f32; C];
    while kb < nb {
        let (mw0, mw1) = ldv2(mrow_mag.add(kb as usize * 64 + ib as usize * 8));
        let sw = ld4(mrow_sgn.add(kb as usize * 32 + ib as usize * 4));
        let (g0, g1) = iq2p3_mag(mw0);
        let (g0, g1) = iq_sign_pair(g0, g1, sw);
        let (g2, g3) = iq2p3_mag(mw0 >> 16);
        let (g2, g3) = iq_sign_pair(g2, g3, sw >> 8);
        let (g4, g5) = iq2p3_mag(mw1);
        let (g4, g5) = iq_sign_pair(g4, g5, sw >> 16);
        let (g6, g7) = iq2p3_mag(mw1 >> 16);
        let (g6, g7) = iq_sign_pair(g6, g7, sw >> 24);
        let mp = mrow.add(kb as usize * 12);
        let sc = ldu8(mp.add(2 + ib as usize));
        let dw = ldf16(mp) * 0.125;
        let wls0 = dw * (2 * (sc & 0xf) + 1) as f32;
        let wls1 = dw * (2 * (sc >> 4) + 1) as f32;
        let a_off = (kb as usize * 8 + ib as usize) * 40;
        let mut c = 0usize;
        while c < C {
            if (c as u32) < m {
                let ab = act.add(c * astride + a_off);
                let d_bits = ld4(ab);
                let (a0, a1) = ldv2(ab.add(8));
                let (a2, a3) = ldv2(ab.add(16));
                let (a4, a5) = ldv2(ab.add(24));
                let (a6, a7) = ldv2(ab.add(32));
                let mut s0 = dp4a(g1, a1, dp4a(g0, a0, 0));
                s0 = dp4a(g3, a3, dp4a(g2, a2, s0));
                let mut s1 = dp4a(g5, a5, dp4a(g4, a4, 0));
                s1 = dp4a(g7, a7, dp4a(g6, a6, s1));
                acc[c] += f32::from_bits(d_bits) * ((s0 as f32) * wls0 + (s1 as f32) * wls1);
            }
            c += 1;
        }
        kb += 4;
    }
    let mut c = 0usize;
    while c < C {
        let s = warp_sum(acc[c]);
        if tx == 0 && (c as u32) < m {
            *y.add(c * n_out as usize + row) = s;
        }
        c += 1;
    }
}

macro_rules! mc_entries {
    ($fn_impl:ident, [$n1:ident, $n4:ident, $n8:ident, $n16:ident]) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $n1(
            y: *mut f32,
            qs: *const u8,
            meta: *const u8,
            act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            $fn_impl::<1>(y, qs, meta, act, m, n_in, n_out)
        }
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $n4(
            y: *mut f32,
            qs: *const u8,
            meta: *const u8,
            act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            $fn_impl::<4>(y, qs, meta, act, m, n_in, n_out)
        }
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $n8(
            y: *mut f32,
            qs: *const u8,
            meta: *const u8,
            act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            $fn_impl::<8>(y, qs, meta, act, m, n_in, n_out)
        }
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $n16(
            y: *mut f32,
            qs: *const u8,
            meta: *const u8,
            act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            $fn_impl::<16>(y, qs, meta, act, m, n_in, n_out)
        }
    };
}

mc_entries!(iq3s4_mc_impl, [iq3s4_w1_m1, iq3s4_mc4, iq3s4_mc8, iq3s4_mc16]);
mc_entries!(iq3x4_mc_impl, [iq3x4_w1_m1, iq3x4_mc4, iq3x4_mc8, iq3x4_mc16]);

#[no_mangle]
pub unsafe extern "ptx-kernel" fn iq2p3_w1_m1(
    y: *mut f32,
    mag: *const u8,
    sgn: *const u8,
    meta: *const u8,
    act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    iq2p3_mc_impl::<1>(y, mag, sgn, meta, act, m, n_in, n_out)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn iq2p3_mc4(
    y: *mut f32,
    mag: *const u8,
    sgn: *const u8,
    meta: *const u8,
    act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    iq2p3_mc_impl::<4>(y, mag, sgn, meta, act, m, n_in, n_out)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn iq2p3_mc8(
    y: *mut f32,
    mag: *const u8,
    sgn: *const u8,
    meta: *const u8,
    act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    iq2p3_mc_impl::<8>(y, mag, sgn, meta, act, m, n_in, n_out)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn iq2p3_mc16(
    y: *mut f32,
    mag: *const u8,
    sgn: *const u8,
    meta: *const u8,
    act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    iq2p3_mc_impl::<16>(y, mag, sgn, meta, act, m, n_in, n_out)
}
