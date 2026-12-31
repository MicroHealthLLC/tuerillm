//! Multi-column (`m = 2..16`) `mmvq` for the IQ1/IQ2/IQ3/IQ4_XS types the Ora GGUFs are made of.
//!
//! `mmvq.rs`'s `dot` re-decodes the weight block (grid lookups, sign expansion) for every activation column,
//! so `m = 2..8` costs ~`m x` the `m = 1` time (compute bound) instead of one weight pass. Here each thread
//! decodes its weight words ONCE into registers (`g[8]`) and runs `dp4a` against all `M` columns, so
//! speculative verify (`m = 16`), batched decode (`m = 2..16`) and MoE prefill stay bandwidth bound.
//!
//! Entry points `mmvqm_<type>_m{2,4,8,16}(y, w, act, m, n_in, n_out)`; same launch contract as `mmvq`
//! (`block = (32, 4)`, `grid = (n_out, 1, 1)`, `act` = `[m][n_in / 32]` `ActQ8` blocks, `y` = `[m][n_out]`).

#![allow(unconditional_panic)]
#![allow(clippy::too_many_arguments)]

use super::mmvq::*;
use core::arch::nvptx::*;

pub trait QM {
    const QK: u32;
    const QI: u32;
    const VDR: u32;
    const BYTES: usize;
    /// Accumulate `acc[j] += dot(block, column j)` for `j < min(M, m)`; `astride` = bytes between columns.
    unsafe fn dotm<const M: usize>(w: *const u8, a: *const u8, astride: usize, iqs: u32, m: u32, acc: &mut [f32; M]);
}

macro_rules! qm {
    ($name:ident, $qk:expr, $qi:expr, $vdr:expr, $bytes:expr,
     |$w:ident, $a:ident, $astride:ident, $iqs:ident, $m:ident, $acc:ident, $M:ident| $body:block) => {
        pub struct $name;
        impl QM for $name {
            const QK: u32 = $qk;
            const QI: u32 = $qi;
            const VDR: u32 = $vdr;
            const BYTES: usize = $bytes;
            #[inline(always)]
            unsafe fn dotm<const $M: usize>(
                $w: *const u8,
                $a: *const u8,
                $astride: usize,
                $iqs: u32,
                $m: u32,
                $acc: &mut [f32; $M],
            ) $body
        }
    };
}

/// `sum_i dp4a(g[i], aq(ab, i))` for `i in lo..hi`.
#[inline(always)]
unsafe fn dsum(g: &[u32; 8], ab: *const u8, lo: u32, hi: u32) -> i32 {
    let mut s = 0i32;
    let mut i = lo;
    while i < hi {
        s = dp4a(g[i as usize], aq(ab, i), s);
        i += 1;
    }
    s
}

qm!(MIQ2XXS, 256, 16, 2, 66, |w, a, astride, iqs, m, acc, M| {
    let q2 = ld2(w.add(2 + 4 * iqs as usize));
    let aux32 = ld2(w.add(2 + 4 * (iqs + 1) as usize));
    let mut g = [0u32; 8];
    let mut k0 = 0u32;
    while k0 < 8 {
        let gi = (q2 >> (4 * k0)) & 0xff;
        let (gl, gh) =
            iq_sign_apply(tbl(&IQ2XXS_GRID, gi * 2), tbl(&IQ2XXS_GRID, gi * 2 + 1), ksigns(aux32 >> (7 * k0 / 2)));
        g[k0 as usize] = gl;
        g[k0 as usize + 1] = gh;
        k0 += 2;
    }
    let ls = ((aux32 >> 27) | 1) as i32;
    let d = ldf16(w);
    let aoff = 40 * (iqs >> 1) as usize;
    let mut j = 0usize;
    while j < M {
        if (j as u32) < m {
            let ab = a.add(j * astride + aoff);
            let s = dsum(&g, ab, 0, 8) * ls / 8;
            acc[j] += d * ad(ab) * (s as f32);
        }
        j += 1;
    }
});

qm!(MIQ2XS, 256, 16, 2, 74, |w, a, astride, iqs, m, acc, M| {
    let qa = ld2(w.add(2 + 4 * iqs as usize));
    let qb = ld2(w.add(2 + 4 * (iqs + 1) as usize));
    let sc = ldu8(w.add(66 + (iqs >> 1) as usize));
    let (ls0, ls1) = ((sc & 0xf) as i32, (sc >> 4) as i32);
    let mut g = [0u32; 8];
    let mut l0 = 0u32;
    while l0 < 8 {
        let qq = if l0 < 4 { qa } else { qb };
        let v = (qq >> (16 * ((l0 >> 1) & 1))) & 0xffff;
        let gi = v & 0x1ff;
        let (gl, gh) = iq_sign_apply(tbl(&IQ2XS_GRID, gi * 2), tbl(&IQ2XS_GRID, gi * 2 + 1), ksigns(v >> 9));
        g[l0 as usize] = gl;
        g[l0 as usize + 1] = gh;
        l0 += 2;
    }
    let d = ldf16(w);
    let aoff = 40 * (iqs >> 1) as usize;
    let mut j = 0usize;
    while j < M {
        if (j as u32) < m {
            let ab = a.add(j * astride + aoff);
            let s0 = dsum(&g, ab, 0, 4);
            let s1 = dsum(&g, ab, 4, 8);
            let s = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
            acc[j] += d * ad(ab) * (s as f32);
        }
        j += 1;
    }
});

qm!(MIQ2S, 256, 16, 2, 82, |w, a, astride, iqs, m, acc, M| {
    let qs = ld2(w.add(2 + 4 * (iqs >> 1) as usize));
    let qh = ldu8(w.add(66 + (iqs >> 1) as usize));
    let sp32 = ld2(w.add(2 + 4 * (8 + (iqs >> 1)) as usize));
    let sc = ldu8(w.add(74 + (iqs >> 1) as usize));
    let (ls0, ls1) = ((sc & 0xf) as i32, (sc >> 4) as i32);
    let mut g = [0u32; 8];
    let mut l0 = 0u32;
    while l0 < 8 {
        let gi = ((qs >> (8 * (l0 >> 1))) & 0xff) | ((qh << (8 - l0)) & 0x300);
        let sp = (sp32 >> (8 * (l0 >> 1))) & 0xff;
        let (gl, gh) = iq_sign_apply_s(tbl(&IQ2S_GRID, gi * 2), tbl(&IQ2S_GRID, gi * 2 + 1), sp);
        g[l0 as usize] = gl;
        g[l0 as usize + 1] = gh;
        l0 += 2;
    }
    let d = ldf16(w);
    let aoff = 40 * (iqs >> 1) as usize;
    let mut j = 0usize;
    while j < M {
        if (j as u32) < m {
            let ab = a.add(j * astride + aoff);
            let s0 = dsum(&g, ab, 0, 4);
            let s1 = dsum(&g, ab, 4, 8);
            let s = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
            acc[j] += d * ad(ab) * (s as f32);
        }
        j += 1;
    }
});

qm!(MIQ3XXS, 256, 16, 2, 98, |w, a, astride, iqs, m, acc, M| {
    let qa = ld2(w.add(2 + 4 * iqs as usize));
    let qb = ld2(w.add(2 + 4 * (iqs + 1) as usize));
    let aux32 = ld2(w.add(2 + 4 * (16 + (iqs >> 1)) as usize));
    let mut g = [0u32; 8];
    let mut l0 = 0u32;
    while l0 < 8 {
        let q = if l0 < 4 { qa } else { qb };
        let i0 = (q >> (8 * (l0 & 3))) & 0xff;
        let i1 = (q >> (8 * ((l0 + 1) & 3))) & 0xff;
        let (gl, gh) = iq_sign_apply(tbl(&IQ3XXS_GRID, i0), tbl(&IQ3XXS_GRID, i1), ksigns(aux32 >> (7 * l0 / 2)));
        g[l0 as usize] = gl;
        g[l0 as usize + 1] = gh;
        l0 += 2;
    }
    let ls = (aux32 >> 28) as i32;
    let d = ldf16(w);
    let aoff = 40 * (iqs >> 1) as usize;
    let mut j = 0usize;
    while j < M {
        if (j as u32) < m {
            let ab = a.add(j * astride + aoff);
            let s0 = dsum(&g, ab, 0, 8);
            let s = (ls * s0 + s0 / 2) / 2;
            acc[j] += d * ad(ab) * (s as f32);
        }
        j += 1;
    }
});

qm!(MIQ3S, 256, 16, 2, 110, |w, a, astride, iqs, m, acc, M| {
    let qa = ld2(w.add(2 + 4 * iqs as usize));
    let qb = ld2(w.add(2 + 4 * (iqs + 1) as usize));
    let qh = ldu8(w.add(66 + (iqs >> 1) as usize));
    let sp32 = ld2(w.add(74 + 4 * (iqs >> 1) as usize));
    let mut g = [0u32; 8];
    let mut l0 = 0u32;
    while l0 < 8 {
        let q = if l0 < 4 { qa } else { qb };
        let i0 = ((q >> (8 * (l0 & 3))) & 0xff) | ((qh << (8 - l0)) & 0x100);
        let i1 = ((q >> (8 * ((l0 + 1) & 3))) & 0xff) | ((qh << (7 - l0)) & 0x100);
        let sp = (sp32 >> (8 * (l0 >> 1))) & 0xff;
        let (gl, gh) = iq_sign_apply_s(tbl(&IQ3S_GRID, i0), tbl(&IQ3S_GRID, i1), sp);
        g[l0 as usize] = gl;
        g[l0 as usize + 1] = gh;
        l0 += 2;
    }
    let sc = ldu8(w.add(106 + (iqs >> 2) as usize));
    let mult = 1 + 2 * ((sc >> ((iqs << 1) & 4)) & 0xf) as i32;
    let d = ldf16(w);
    let aoff = 40 * (iqs >> 1) as usize;
    let mut j = 0usize;
    while j < M {
        if (j as u32) < m {
            let ab = a.add(j * astride + aoff);
            let s = dsum(&g, ab, 0, 8) * mult;
            acc[j] += d * ad(ab) * (s as f32);
        }
        j += 1;
    }
});

qm!(MIQ1S, 256, 8, 1, 50, |w, a, astride, iqs, m, acc, M| {
    let qs = ld2(w.add(2 + 4 * iqs as usize));
    let qh = ldu16(w.add(34 + 2 * iqs as usize));
    let mut g = [0u32; 8];
    let mut l0 = 0u32;
    while l0 < 8 {
        let gi = ((qs >> (8 * (l0 >> 1))) & 0xff) | (((qh >> (3 * (l0 >> 1))) & 7) << 8);
        let gw = tbl(&IQ1S_GRID_GPU, gi);
        g[l0 as usize] = gw & 0x0f0f_0f0f;
        g[l0 as usize + 1] = (gw >> 4) & 0x0f0f_0f0f;
        l0 += 2;
    }
    let d1q = ldf16(w) * (((qh >> 11) & 0x0e) + 1) as f32;
    let delta = -0.875 - if qh & 0x8000 != 0 { 0.25 } else { 0.0 };
    let aoff = 40 * iqs as usize;
    let mut j = 0usize;
    while j < M {
        if (j as u32) < m {
            let ab = a.add(j * astride + aoff);
            let s = dsum(&g, ab, 0, 8);
            let dx = ad(ab);
            acc[j] += d1q * (dx * (s as f32) + dx * (asum(ab) as f32) * delta);
        }
        j += 1;
    }
});

qm!(MIQ1M, 256, 8, 1, 56, |w, a, astride, iqs, m, acc, M| {
    let qs = ld4(w.add(4 * iqs as usize));
    let mut g = [0u32; 8];
    let mut dl = [0.0f32; 4];
    let mut l0 = 0u32;
    while l0 < 8 {
        let qhl = ldu8(w.add(32 + (2 * iqs + (l0 >> 2)) as usize)) >> (4 * ((l0 >> 1) & 1));
        let gi = ((qs >> (8 * (l0 >> 1))) & 0xff) | ((qhl & 7) << 8);
        let gw = tbl(&IQ1S_GRID_GPU, gi);
        g[l0 as usize] = gw & 0x0f0f_0f0f;
        g[l0 as usize + 1] = (gw >> 4) & 0x0f0f_0f0f;
        dl[(l0 >> 1) as usize] = -0.875 - if qhl & 8 != 0 { 0.25 } else { 0.0 };
        l0 += 2;
    }
    let sc0 = ldu16(w.add(48));
    let sc1 = ldu16(w.add(50));
    let sc2 = ldu16(w.add(52));
    let sc3 = ldu16(w.add(54));
    let scale = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
    let dd = f16bits(scale);
    let scw = ldu16(w.add(48 + 2 * (iqs >> 1) as usize));
    let tmp = scw >> (6 * (iqs & 1));
    let c0 = (2 * (tmp & 7) + 1) as f32;
    let c1 = (2 * ((tmp >> 3) & 7) + 1) as f32;
    let aoff = 40 * iqs as usize;
    let mut j = 0usize;
    while j < M {
        if (j as u32) < m {
            let ab = a.add(j * astride + aoff);
            let mut si = [0i32; 2];
            let mut sf = [0.0f32; 2];
            let mut p = 0u32;
            while p < 4 {
                let (u0, u1) = (aq(ab, 2 * p), aq(ab, 2 * p + 1));
                let k = (p >> 1) as usize;
                si[k] = dp4a(g[2 * p as usize + 1], u1, dp4a(g[2 * p as usize], u0, si[k]));
                let sy = dp4a(u1, 0x0101_0101, dp4a(u0, 0x0101_0101, 0));
                sf[k] += dl[p as usize] * (sy as f32);
                p += 1;
            }
            acc[j] += dd * ad(ab) * ((si[0] as f32 + sf[0]) * c0 + (si[1] as f32 + sf[1]) * c1);
        }
        j += 1;
    }
});

qm!(MIQ4XS, 256, 32, 4, 136, |w, a, astride, iqs, m, acc, M| {
    let mut g = [0u32; 8];
    let mut jj = 0u32;
    while jj < 4 {
        let (vx, vy) = lut16(ld4(w.add(8 + 4 * (iqs + jj) as usize)), &KV_IQ4NL);
        g[jj as usize] = vx;
        g[jj as usize + 4] = vy;
        jj += 1;
    }
    let sl = ldu8(w.add(4 + (iqs >> 3) as usize));
    let sh = ldu16(w.add(2));
    let ls = (((sl >> (iqs & 4)) & 0xf) | (((sh >> (iqs >> 1)) & 3) << 4)) as i32 - 32;
    let d = ldf16(w);
    let aoff = 40 * (iqs >> 2) as usize;
    let mut j = 0usize;
    while j < M {
        if (j as u32) < m {
            let ab = a.add(j * astride + aoff);
            // llama.cpp order: s += dp4a(vx_j, a[j]) + dp4a(vy_j, a[j + 4]).
            let mut s = 0i32;
            let mut i = 0u32;
            while i < 4 {
                s = dp4a(g[i as usize], aq(ab, i), s);
                s = dp4a(g[i as usize + 4], aq(ab, i + 4), s);
                i += 1;
            }
            acc[j] += d * ad(ab) * ((s * ls) as f32);
        }
        j += 1;
    }
});

qm!(MQ5K, 256, 32, 2, 176, |w, a, astride, iqs, m, acc, M| {
    let h = iqs >> 1;
    let bq8 = 2 * (h >> 2);
    let r = h & 3;
    let ql = w.add(48 + 16 * bq8 as usize + 4 * r as usize);
    let (vl0, vl1) = (ld4(ql), ld4(ql.add(16)));
    let qh = w.add(16 + 4 * r as usize);
    let (vh0, vh1) = (ld4(qh) >> bq8, ld4(qh.add(16)) >> bq8);
    let j = (bq8 >> 1) as usize;
    let sc16 = |i: usize| ldu16(w.add(4 + 2 * i));
    let (aux0, aux1) = if j < 2 {
        (sc16(j) & 0x3f3f, sc16(j + 2) & 0x3f3f)
    } else {
        (
            ((sc16(j + 2)) & 0x0f0f) | ((sc16(j - 2) & 0xc0c0) >> 2),
            ((sc16(j + 2) >> 4) & 0x0f0f) | ((sc16(j) & 0xc0c0) >> 2),
        )
    };
    let sc = [(aux0 & 0xff) as i32, ((aux0 >> 8) & 0xff) as i32];
    let mn = [(aux1 & 0xff) as i32, ((aux1 >> 8) & 0xff) as i32];
    let d = ldf16(w);
    let dmin = ldf16(w.add(2));
    let mut v = [[0u32; 2]; 2];
    let mut i = 0u32;
    while i < 2 {
        let vil0 = (vl0 >> (4 * i)) & 0x0f0f_0f0f;
        let vil1 = (vl1 >> (4 * i)) & 0x0f0f_0f0f;
        let vih0 = ((vh0 >> i) << 4) & 0x1010_1010;
        let vih1 = ((vh1 >> i) << 4) & 0x1010_1010;
        v[i as usize] = [vil0 | vih0, vil1 | vih1];
        i += 1;
    }
    let mut jc = 0usize;
    while jc < M {
        if (jc as u32) < m {
            let mut sumd = 0.0f32;
            let mut summ = 0.0f32;
            let mut i = 0usize;
            while i < 2 {
                let ab = a.add(jc * astride + 40 * (bq8 as usize + i));
                let u0 = aq(ab, r);
                let u1 = aq(ab, r + 4);
                let dot1 = dp4a(v[i][0], u0, dp4a(v[i][1], u1, 0));
                let dot2 = dp4a(0x0101_0101, u0, dp4a(0x0101_0101, u1, 0));
                let d8 = ad(ab);
                sumd += d8 * ((dot1 * sc[i]) as f32);
                summ += d8 * ((dot2 * mn[i]) as f32);
                i += 1;
            }
            acc[jc] += d * sumd - dmin * summ;
        }
        jc += 1;
    }
});

#[inline(always)]
unsafe fn smem16() -> *mut f32 {
    let p: u64;
    core::arch::asm!(".shared .align 4 .b8 mmvqm_smem[256];", "cvta.shared.u64 {0}, mmvqm_smem;", out(reg64) p);
    p as *mut f32
}

#[inline(always)]
unsafe fn mmvqm<T: QM, const M: usize>(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
    let row = _block_idx_x() as u32;
    let ty = _thread_idx_y() as u32;
    let tx = _thread_idx_x() as u32;
    let tid = ty * 32 + tx;
    let nb = n_in / T::QK;
    let nb32 = (n_in / 32) as usize;
    let astride = nb32 * 40;
    let tpb = T::QI / T::VDR;
    let per_iter = T::VDR * 128 / T::QI;
    let kqs = T::VDR * (tid % tpb);
    let wrow = w.add(row as usize * nb as usize * T::BYTES);
    let mut tmp = [0.0f32; M];
    let mut kbx = tid / tpb;
    while kbx < nb {
        let wb = wrow.add(kbx as usize * T::BYTES);
        let kby = kbx as usize * (T::QK as usize / 32);
        T::dotm::<M>(wb, act.add(kby * 40), astride, kqs, m, &mut tmp);
        kbx += per_iter;
    }
    let sm = smem16();
    let mut j = 0usize;
    while j < M {
        let s = warp_sum(tmp[j]);
        if tx == 0 {
            *sm.add(ty as usize * M + j) = s;
        }
        j += 1;
    }
    _syncthreads();
    if ty == 0 && (tx as usize) < M && tx < m {
        let j = tx as usize;
        let t = *sm.add(j) + *sm.add(M + j) + *sm.add(2 * M + j) + *sm.add(3 * M + j);
        *y.add(j * n_out as usize + row as usize) = t;
    }
}

macro_rules! mmvqm_entries {
    ($( $t:ident => [$n2:ident, $n4:ident, $n8:ident, $n16:ident] ),* $(,)?) => {
        $(
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n2(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvqm::<$t, 2>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n4(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvqm::<$t, 4>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n8(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvqm::<$t, 8>(y, w, act, m, n_in, n_out)
            }
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $n16(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
                mmvqm::<$t, 16>(y, w, act, m, n_in, n_out)
            }
        )*
    };
}

mmvqm_entries! {
    MIQ2XXS => [mmvqm_iq2_xxs_m2, mmvqm_iq2_xxs_m4, mmvqm_iq2_xxs_m8, mmvqm_iq2_xxs_m16],
    MIQ2XS => [mmvqm_iq2_xs_m2, mmvqm_iq2_xs_m4, mmvqm_iq2_xs_m8, mmvqm_iq2_xs_m16],
    MIQ2S => [mmvqm_iq2_s_m2, mmvqm_iq2_s_m4, mmvqm_iq2_s_m8, mmvqm_iq2_s_m16],
    MIQ3XXS => [mmvqm_iq3_xxs_m2, mmvqm_iq3_xxs_m4, mmvqm_iq3_xxs_m8, mmvqm_iq3_xxs_m16],
    MIQ3S => [mmvqm_iq3_s_m2, mmvqm_iq3_s_m4, mmvqm_iq3_s_m8, mmvqm_iq3_s_m16],
    MIQ1S => [mmvqm_iq1_s_m2, mmvqm_iq1_s_m4, mmvqm_iq1_s_m8, mmvqm_iq1_s_m16],
    MIQ1M => [mmvqm_iq1_m_m2, mmvqm_iq1_m_m4, mmvqm_iq1_m_m8, mmvqm_iq1_m_m16],
    MIQ4XS => [mmvqm_iq4_xs_m2, mmvqm_iq4_xs_m4, mmvqm_iq4_xs_m8, mmvqm_iq4_xs_m16],
    MQ5K => [mmvqm_q5_k_m2, mmvqm_q5_k_m4, mmvqm_q5_k_m8, mmvqm_q5_k_m16],
}

/// `Q5_K` also exposes the `mmvq_*` dense names the host table expects (`m1/m2/m4/m8` + MoE `ids`).
macro_rules! q5k_dense {
    ($($n:ident => $m:expr),*) => {$(
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $n(y: *mut f32, w: *const u8, act: *const u8, m: u32, n_in: u32, n_out: u32) {
            mmvqm::<MQ5K, $m>(y, w, act, m, n_in, n_out)
        }
    )*};
}
q5k_dense!(mmvq_q5_k_m1 => 1, mmvq_q5_k_m2 => 2, mmvq_q5_k_m4 => 4, mmvq_q5_k_m8 => 8);

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mmvq_ids_q5_k(
    y: *mut f32,
    w: *const u8,
    act: *const u8,
    ids: *const u32,
    act_rows: *const u32,
    expert_stride: u64,
    n_in: u32,
    n_out: u32,
) {
    let p = _block_idx_y() as usize;
    let e = *ids.add(p) as u64;
    let ar = *act_rows.add(p) as usize;
    let a = act.add(ar * (n_in as usize / 32) * 40);
    let wq = w.add((e * expert_stride) as usize);
    mmvqm::<MQ5K, 1>(y.add(p * n_out as usize), wq, a, 1, n_in, n_out)
}
