//! Fused multi-GPU BF16 1-stage & 2-stage PCIe all-reduce kernels, column-parallel projection
//! row deinterleavers (`split{2,3,4}_rows_f32`), fused `[gate; up]` GeGLU/SwiGLU/SqReLU
//! (`gated_mlp_split_f32`), `argmax_rows_val_f32`, and zero-DtoH stochastic Gumbel-Max sampling.

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

/// Unroll `0..8` with compile-time constant indices so register arrays never spill to `.local`.
macro_rules! u8_unroll {
    ($v:ident, $lim:expr, $body:block) => {{
        { let $v: usize = 0; if $v < $lim $body }
        { let $v: usize = 1; if $v < $lim $body }
        { let $v: usize = 2; if $v < $lim $body }
        { let $v: usize = 3; if $v < $lim $body }
        { let $v: usize = 4; if $v < $lim $body }
        { let $v: usize = 5; if $v < $lim $body }
        { let $v: usize = 6; if $v < $lim $body }
        { let $v: usize = 7; if $v < $lim $body }
    }};
}

#[inline(always)]
unsafe fn ld_sys_cv_u32(ptr: *const u32) -> u32 {
    let out: u32;
    core::arch::asm!(
        "ld.global.cv.u32 {r}, [{p}];",
        r = out(reg32) out,
        p = in(reg64) ptr,
        options(nostack),
    );
    out
}

#[inline(always)]
unsafe fn st_sys_wt_u32(ptr: *mut u32, val: u32) {
    core::arch::asm!(
        "st.global.wt.u32 [{p}], {r};",
        p = in(reg64) ptr,
        r = in(reg32) val,
        options(nostack),
    );
}

#[inline(always)]
unsafe fn ld_nc_v4_u32(ptr: *const u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.b32 {{{r0}, {r1}, {r2}, {r3}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        p = in(reg64) ptr,
        options(readonly, nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn ld_cv_v4_u32(ptr: *const u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.cv.v4.b32 {{{r0}, {r1}, {r2}, {r3}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        p = in(reg64) ptr,
        options(nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn st_wt_v4_u32(ptr: *mut u32, v: [u32; 4]) {
    core::arch::asm!(
        "st.global.wt.v4.b32 [{p}], {{{r0}, {r1}, {r2}, {r3}}};",
        p = in(reg64) ptr,
        r0 = in(reg32) v[0], r1 = in(reg32) v[1], r2 = in(reg32) v[2], r3 = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn st_global_v4_u32(ptr: *mut u32, v: [u32; 4]) {
    core::arch::asm!(
        "st.global.v4.b32 [{p}], {{{r0}, {r1}, {r2}, {r3}}};",
        p = in(reg64) ptr,
        r0 = in(reg32) v[0], r1 = in(reg32) v[1], r2 = in(reg32) v[2], r3 = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn ld_cv_u16(ptr: *const u16) -> u16 {
    let out: u16;
    core::arch::asm!(
        "ld.global.cv.u16 {r}, [{p}];",
        r = out(reg16) out,
        p = in(reg64) ptr,
        options(nostack),
    );
    out
}

#[inline(always)]
unsafe fn st_wt_u16(ptr: *mut u16, val: u16) {
    core::arch::asm!(
        "st.global.wt.u16 [{p}], {r};",
        p = in(reg64) ptr,
        r = in(reg16) val,
        options(nostack),
    );
}

#[inline(always)]
fn pack_bf16x2(a: f32, b: f32) -> u32 {
    let lo = math::f32_to_bf16_bits(a) as u32;
    let hi = math::f32_to_bf16_bits(b) as u32;
    lo | (hi << 16)
}

#[inline(always)]
fn unpack_bf16x2(packed: u32) -> (f32, f32) {
    let a = f32::from_bits(packed << 16);
    let b = f32::from_bits(packed & 0xffff_0000);
    (a, b)
}

#[inline(always)]
unsafe fn ld_own_bf16x8_as_f32(buf: *const f32, off8: usize) -> ([u32; 4], [f32; 8]) {
    let lo = ld_nc_v4_u32(buf.add(off8) as *const u32);
    let hi = ld_nc_v4_u32(buf.add(off8 + 4) as *const u32);
    let p0 = pack_bf16x2(f32::from_bits(lo[0]), f32::from_bits(lo[1]));
    let p1 = pack_bf16x2(f32::from_bits(lo[2]), f32::from_bits(lo[3]));
    let p2 = pack_bf16x2(f32::from_bits(hi[0]), f32::from_bits(hi[1]));
    let p3 = pack_bf16x2(f32::from_bits(hi[2]), f32::from_bits(hi[3]));
    let (v0, v1) = unpack_bf16x2(p0);
    let (v2, v3) = unpack_bf16x2(p1);
    let (v4, v5) = unpack_bf16x2(p2);
    let (v6, v7) = unpack_bf16x2(p3);
    ([p0, p1, p2, p3], [v0, v1, v2, v3, v4, v5, v6, v7])
}

#[inline(always)]
fn unpack_bf16x8(p: [u32; 4]) -> [f32; 8] {
    let (v0, v1) = unpack_bf16x2(p[0]);
    let (v2, v3) = unpack_bf16x2(p[1]);
    let (v4, v5) = unpack_bf16x2(p[2]);
    let (v6, v7) = unpack_bf16x2(p[3]);
    [v0, v1, v2, v3, v4, v5, v6, v7]
}

#[inline(always)]
unsafe fn st_f32x8(buf: *mut f32, off8: usize, v: [f32; 8]) {
    st_global_v4_u32(buf.add(off8) as *mut u32, [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), v[3].to_bits()]);
    st_global_v4_u32(buf.add(off8 + 4) as *mut u32, [v[4].to_bits(), v[5].to_bits(), v[6].to_bits(), v[7].to_bits()]);
}

#[inline(always)]
fn peer_ptr(p0: u64, p1: u64, p2: u64, p3: u64, p4: u64, p5: u64, p6: u64, p7: u64, idx: usize) -> u64 {
    match idx {
        0 => p0,
        1 => p1,
        2 => p2,
        3 => p3,
        4 => p4,
        5 => p5,
        6 => p6,
        _ => p7,
    }
}

/// 1-stage BF16 GPU-spinning PCIe all-reduce (`grid = (16, 1, 1), block = (128, 1, 1)`).
///
/// Writes `2 B/elem` (`bf16`) via 128-bit `st.global.wt.v4.b32` (`8 bf16`s/burst), skips reading
/// `rank`'s own slot over PCIe (keeps quantized own values from VRAM), and accumulates in
/// canonical `0..w` order so all `w` ranks obtain 100% bit-identical `f32` outputs (`2.67x` less
/// PCIe read on TP4, `2.29x` less on TP8, single barrier fence).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn custom_allreduce_1stage_bf16(
    own_buf: *mut f32,
    buf_off: u32,
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    p4: u64,
    p5: u64,
    p6: u64,
    p7: u64,
    ready_flags_u64: u64,
    done_flags_u64: u64,
    rank: u32,
    w: u32,
    n: u32,
    seq_u64: u64,
    slot_stride: u32,
    flag_slot_stride: u32,
) {
    let cta = _block_idx_x() as usize;
    let tid = _thread_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let wu = w as usize;
    let ru = rank as usize;

    let seq_ptr = seq_u64 as *mut u32;
    let seq = ld_sys_cv_u32(seq_ptr);
    let slot = (seq & 7) as usize;
    let epoch = ((seq >> 3) + 1) * 2;
    let soff_bytes = 4 * (slot * slot_stride as usize) as u64;
    let (p0, p1, p2, p3) = (p0 + soff_bytes, p1 + soff_bytes, p2 + soff_bytes, p3 + soff_bytes);
    let (p4, p5, p6, p7) = (p4 + soff_bytes, p5 + soff_bytes, p6 + soff_bytes, p7 + soff_bytes);
    let foff = slot * flag_slot_stride as usize;
    let ready_base = (ready_flags_u64 as *mut u32).add(foff + cta * 8 * 32);
    let done_base = (done_flags_u64 as *mut u32).add(foff + cta * 8 * 32);

    if seq >= 8 {
        if tid < wu {
            let prev = epoch - 2;
            let peer_done = done_base.add(tid * 32);
            while ld_sys_cv_u32(peer_done) < prev {
                core::arch::asm!("nanosleep.u32 64;", options(nostack));
            }
            core::arch::asm!("membar.sys;", options(nostack));
        }
        _syncthreads();
    }

    let own_u64 = peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, ru);
    let own_shm = own_u64 as *mut u32;
    let buf_ptr = own_buf.add(buf_off as usize);
    let n_vec8 = (n as usize) >> 3;
    let total_threads = n_ctas * 128;

    let mut vid = cta * 128 + tid;
    while vid < n_vec8 {
        let off8 = vid * 8;
        let (packed, _) = ld_own_bf16x8_as_f32(buf_ptr, off8);
        st_wt_v4_u32(own_shm.add(vid * 4), packed);
        vid += total_threads;
    }
    let rem = (n as usize) & 7;
    if cta == 0 && tid < rem {
        let ri = n_vec8 * 8 + tid;
        st_wt_u16((own_u64 as *mut u16).add(ri), math::f32_to_bf16_bits(*buf_ptr.add(ri)));
    }

    _syncthreads();
    if tid == 0 {
        core::arch::asm!("membar.sys;", options(nostack));
        st_sys_wt_u32(ready_base.add(ru * 32), epoch);
        core::arch::asm!("membar.sys;", options(nostack));
    }
    if tid < wu {
        let peer_ready = ready_base.add(tid * 32);
        while ld_sys_cv_u32(peer_ready) < epoch {
            core::arch::asm!("nanosleep.u32 64;", options(nostack));
        }
        core::arch::asm!("membar.sys;", options(nostack));
    }
    _syncthreads();

    let mut vid = cta * 128 + tid;
    while vid < n_vec8 {
        let off8 = vid * 8;
        let (_, own_v) = ld_own_bf16x8_as_f32(buf_ptr, off8);
        let mut s = [0.0f32; 8];
        u8_unroll!(p, wu, {
            let v = if p == ru {
                own_v
            } else {
                let ptr = (peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, p) as *const u32).add(vid * 4);
                unpack_bf16x8(ld_cv_v4_u32(ptr))
            };
            s[0] += v[0];
            s[1] += v[1];
            s[2] += v[2];
            s[3] += v[3];
            s[4] += v[4];
            s[5] += v[5];
            s[6] += v[6];
            s[7] += v[7];
        });
        st_f32x8(buf_ptr, off8, s);
        vid += total_threads;
    }
    if cta == 0 && tid < rem {
        let ri = n_vec8 * 8 + tid;
        let own_s = math::bf16_bits_to_f32(math::f32_to_bf16_bits(*buf_ptr.add(ri)));
        let mut s = 0.0f32;
        u8_unroll!(p, wu, {
            let v = if p == ru {
                own_s
            } else {
                let ptr = (peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, p) as *const u16).add(ri);
                math::bf16_bits_to_f32(ld_cv_u16(ptr))
            };
            s += v;
        });
        *buf_ptr.add(ri) = s;
    }

    _syncthreads();
    if tid == 0 {
        core::arch::asm!("membar.sys;", options(nostack));
        st_sys_wt_u32(done_base.add(ru * 32), epoch);
        core::arch::asm!("membar.sys;", options(nostack));
        let fin_ptr = seq_ptr.add(1);
        let old: u32;
        core::arch::asm!(
            "atom.add.u32 {old}, [{ptr}], 1;",
            old = out(reg32) old,
            ptr = in(reg64) fin_ptr,
            options(nostack),
        );
        if old as usize == n_ctas - 1 {
            *fin_ptr = 0;
            core::arch::asm!("membar.gl;", options(nostack));
            st_sys_wt_u32(seq_ptr, seq + 1);
        }
    }
}

/// 2-stage BF16 Reduce-Scatter + All-Gather GPU-spinning PCIe all-reduce (`grid = (16, 1, 1), block = (128, 1, 1)`).
///
/// Preconditions (checked on host): `n <= 524_288`, `n % (w * 8) == 0`, `2 <= w <= 8`.
/// Stage 1 writes `bf16` partials into `[0 .. 1 MiB)` of each rank's 2 MiB slot (`epoch - 1`),
/// reduces segment `rank` (`n / w` elements) in canonical `0..w` order, writes `bf16` reduced
/// segment into `[1 MiB .. 2 MiB)` (`epoch`), and Stage 2 gathers peer reduced segments.
/// Cuts PCIe read traffic from `4 * w` B/elem (`32 B/elem` on TP8) to `4 * (w - 1) / w` B/elem
/// (`3.5 B/elem` on TP8 = **9.14x less PCIe read**) in ONE CUDA-graph-replayable launch!
#[no_mangle]
pub unsafe extern "ptx-kernel" fn custom_allreduce_2stage_bf16(
    own_buf: *mut f32,
    buf_off: u32,
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    p4: u64,
    p5: u64,
    p6: u64,
    p7: u64,
    ready_flags_u64: u64,
    done_flags_u64: u64,
    rank: u32,
    w: u32,
    n: u32,
    seq_u64: u64,
    slot_stride: u32,
    flag_slot_stride: u32,
) {
    const STAGE2_BYTE_OFF: u64 = 1_048_576; // Second half (+1 MiB) of each rank's 2 MiB ring slot.
    let cta = _block_idx_x() as usize;
    let tid = _thread_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let wu = w as usize;
    let ru = rank as usize;

    let seq_ptr = seq_u64 as *mut u32;
    let seq = ld_sys_cv_u32(seq_ptr);
    let slot = (seq & 7) as usize;
    let epoch2 = ((seq >> 3) + 1) * 2;
    let epoch1 = epoch2 - 1;
    let soff_bytes = 4 * (slot * slot_stride as usize) as u64;
    let (p0, p1, p2, p3) = (p0 + soff_bytes, p1 + soff_bytes, p2 + soff_bytes, p3 + soff_bytes);
    let (p4, p5, p6, p7) = (p4 + soff_bytes, p5 + soff_bytes, p6 + soff_bytes, p7 + soff_bytes);
    let foff = slot * flag_slot_stride as usize;
    let ready_base = (ready_flags_u64 as *mut u32).add(foff + cta * 8 * 32);
    let done_base = (done_flags_u64 as *mut u32).add(foff + cta * 8 * 32);

    // 1. Wait for previous slot reuse (`epoch2 - 2`) before writing Stage 1.
    if seq >= 8 {
        if tid < wu {
            let prev = epoch2 - 2;
            let peer_done = done_base.add(tid * 32);
            while ld_sys_cv_u32(peer_done) < prev {
                core::arch::asm!("nanosleep.u32 64;", options(nostack));
            }
            core::arch::asm!("membar.sys;", options(nostack));
        }
        _syncthreads();
    }

    let own_u64 = peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, ru);
    let own_s1 = own_u64 as *mut u32;
    let own_s2 = (own_u64 + STAGE2_BYTE_OFF) as *mut u32;
    let buf_ptr = own_buf.add(buf_off as usize);
    let seg_vec8 = (n as usize / wu) >> 3;
    let total_threads = n_ctas * 128;

    // 2. Stage 1 write: CTA `c` writes `s_vec = c * 128 + tid` within EVERY segment `p = 0..w`
    // (skipping `p == rank` because rank `rank` reads its own segment directly from VRAM!).
    let mut s_vec = cta * 128 + tid;
    while s_vec < seg_vec8 {
        u8_unroll!(p, wu, {
            if p != ru {
                let vid = p * seg_vec8 + s_vec;
                let (packed, _) = ld_own_bf16x8_as_f32(buf_ptr, vid * 8);
                st_wt_v4_u32(own_s1.add(vid * 4), packed);
            }
        });
        s_vec += total_threads;
    }

    // 3. Stage 1 barrier (`epoch1`): CTA `c` waits for CTA `c` on every peer.
    _syncthreads();
    if tid == 0 {
        core::arch::asm!("membar.sys;", options(nostack));
        st_sys_wt_u32(ready_base.add(ru * 32), epoch1);
        core::arch::asm!("membar.sys;", options(nostack));
    }
    if tid < wu {
        let peer_ready = ready_base.add(tid * 32);
        while ld_sys_cv_u32(peer_ready) < epoch1 {
            core::arch::asm!("nanosleep.u32 64;", options(nostack));
        }
        core::arch::asm!("membar.sys;", options(nostack));
    }
    _syncthreads();

    // 4. Reduce-Scatter segment `ru`: sum `0..w` in canonical order, round to `bf16`, store both
    // to `own_buf[ru_seg]` (f32) and `own_s2` (bf16 for peers' Stage 2 All-Gather).
    let mut s_vec = cta * 128 + tid;
    while s_vec < seg_vec8 {
        let vid = ru * seg_vec8 + s_vec;
        let off8 = vid * 8;
        let (_, own_v) = ld_own_bf16x8_as_f32(buf_ptr, off8);
        let mut s = [0.0f32; 8];
        u8_unroll!(p, wu, {
            let v = if p == ru {
                own_v
            } else {
                let ptr = (peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, p) as *const u32).add(vid * 4);
                unpack_bf16x8(ld_cv_v4_u32(ptr))
            };
            s[0] += v[0];
            s[1] += v[1];
            s[2] += v[2];
            s[3] += v[3];
            s[4] += v[4];
            s[5] += v[5];
            s[6] += v[6];
            s[7] += v[7];
        });
        let r_packed =
            [pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]), pack_bf16x2(s[6], s[7])];
        st_wt_v4_u32(own_s2.add(s_vec * 4), r_packed);
        st_f32x8(buf_ptr, off8, unpack_bf16x8(r_packed));
        s_vec += total_threads;
    }

    // 5. Stage 2 barrier (`epoch2`): all peers' reduced segments are visible in `peer_s2`.
    _syncthreads();
    if tid == 0 {
        core::arch::asm!("membar.sys;", options(nostack));
        st_sys_wt_u32(ready_base.add(ru * 32), epoch2);
        core::arch::asm!("membar.sys;", options(nostack));
    }
    if tid < wu {
        let peer_ready = ready_base.add(tid * 32);
        while ld_sys_cv_u32(peer_ready) < epoch2 {
            core::arch::asm!("nanosleep.u32 64;", options(nostack));
        }
        core::arch::asm!("membar.sys;", options(nostack));
    }
    _syncthreads();

    // 6. All-Gather: read each peer `p != ru`'s reduced segment from `peer_s2` into `own_buf`.
    let mut s_vec = cta * 128 + tid;
    while s_vec < seg_vec8 {
        u8_unroll!(p, wu, {
            if p != ru {
                let peer_s2 =
                    ((peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, p) + STAGE2_BYTE_OFF) as *const u32).add(s_vec * 4);
                let r_packed = ld_cv_v4_u32(peer_s2);
                let vid = p * seg_vec8 + s_vec;
                st_f32x8(buf_ptr, vid * 8, unpack_bf16x8(r_packed));
            }
        });
        s_vec += total_threads;
    }

    // 7. Mark slot consumed (`done = epoch2`) and advance ring `seq`.
    _syncthreads();
    if tid == 0 {
        core::arch::asm!("membar.sys;", options(nostack));
        st_sys_wt_u32(done_base.add(ru * 32), epoch2);
        core::arch::asm!("membar.sys;", options(nostack));
        let fin_ptr = seq_ptr.add(1);
        let old: u32;
        core::arch::asm!(
            "atom.add.u32 {old}, [{ptr}], 1;",
            old = out(reg32) old,
            ptr = in(reg64) fin_ptr,
            options(nostack),
        );
        if old as usize == n_ctas - 1 {
            *fin_ptr = 0;
            core::arch::asm!("membar.gl;", options(nostack));
            st_sys_wt_u32(seq_ptr, seq + 1);
        }
    }
}

// Push-only P2P BAR1 ring layout (`9.25 MiB` = `9,699,456` B single VRAM buffer per GPU,
// keeping total peer BAR1 mapped <= 64.75 MiB on TP8 and <= 27.75 MiB on TP4 — well within
// A5000/A6000's 251 MiB BAR1 and 4090D's 32 GiB BAR1):
//   [0 .. 8 MiB)               : Stage-1 inbox `[4 slots][8 senders][256 KiB]` (`n <= 131_072` bf16)
//   [8 MiB .. 9 MiB)           : Stage-2 inbox `[4 slots][256 KiB]`
//   [9 MiB .. 9 MiB + 128 KiB) : `ready_flags` `[4 slots][32 CTAs][8 senders]` (`128 B` cacheline stride)
//   [9 MiB + 128 KiB .. +256K) : `done_flags`  `[4 slots][32 CTAs][8 senders]` (`128 B` cacheline stride)
//   [9 MiB + 256 KiB .. +128B) : `[seq, cta_done_counter]` in local VRAM!
const PUSH_S1_SENDER_BYTES: u64 = 262_144;
const PUSH_S2_BASE_OFF: u64 = 8_388_608;
const PUSH_S2_SLOT_BYTES: u64 = 262_144;
const PUSH_READY_BASE_OFF: u64 = 9_437_184;
const PUSH_DONE_BASE_OFF: u64 = 9_568_256;
const PUSH_SEQ_BASE_OFF: u64 = 9_699_328;

#[inline(always)]
fn push_flag_ptr(base: u64, table_off: u64, slot: usize, cta: usize, sender: usize) -> *mut u32 {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe { ((base + table_off) as *mut u32).add(((slot * 32 + cta) * 8 + sender) * 32) }
}

/// 1-stage Push-Only P2P BAR1 BF16 All-Reduce (`grid = (16, 1, 1), block = (128, 1, 1)`).
///
/// Preconditions: `n <= 131_072`, `2 <= w <= 8`, peer access enabled across `0..w`.
/// Every cross-GPU transfer is a PCIe Posted Write (`st.global.wt`); flag spinning, `seq`, and
/// payload reduction execute 100% in local GDDR6X VRAM (**0 PCIe reads**).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn custom_allreduce_push_1stage_bf16(
    own_buf: *mut f32,
    buf_off: u32,
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    p4: u64,
    p5: u64,
    p6: u64,
    p7: u64,
    rank: u32,
    w: u32,
    n: u32,
) {
    let cta = _block_idx_x() as usize;
    let tid = _thread_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let wu = w as usize;
    let ru = rank as usize;

    let own_base = peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, ru);
    let seq_ptr = (own_base + PUSH_SEQ_BASE_OFF) as *mut u32;
    let seq = ld_sys_cv_u32(seq_ptr);
    let slot = (seq & 3) as usize;
    let epoch = ((seq >> 2) + 1) * 2;

    if seq >= 4 {
        if tid < wu && tid != ru {
            let prev = epoch - 2;
            let own_done = push_flag_ptr(own_base, PUSH_DONE_BASE_OFF, slot, cta, tid);
            while ld_sys_cv_u32(own_done) < prev {
                core::arch::asm!("nanosleep.u32 64;", options(nostack));
            }
        }
        core::arch::asm!("membar.gl;", options(nostack));
        _syncthreads();
    }

    let buf_ptr = own_buf.add(buf_off as usize);
    let n_vec8 = (n as usize) >> 3;
    let total_threads = n_ctas * 128;
    let sender_slot_off = ((slot * 8 + ru) as u64) * PUSH_S1_SENDER_BYTES;

    let mut vid = cta * 128 + tid;
    while vid < n_vec8 {
        let (packed, _) = ld_own_bf16x8_as_f32(buf_ptr, vid * 8);
        u8_unroll!(p, wu, {
            if p != ru {
                let dst = ((peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, p) + sender_slot_off) as *mut u32).add(vid * 4);
                st_wt_v4_u32(dst, packed);
            }
        });
        vid += total_threads;
    }
    let rem = (n as usize) & 7;
    if cta == 0 && tid < rem {
        let ri = n_vec8 * 8 + tid;
        let bits = math::f32_to_bf16_bits(*buf_ptr.add(ri));
        u8_unroll!(p, wu, {
            if p != ru {
                let dst = ((peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, p) + sender_slot_off) as *mut u16).add(ri);
                st_wt_u16(dst, bits);
            }
        });
    }

    _syncthreads();
    core::arch::asm!("membar.sys;", options(nostack));
    if tid < wu && tid != ru {
        let peer_b = peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, tid);
        st_sys_wt_u32(push_flag_ptr(peer_b, PUSH_READY_BASE_OFF, slot, cta, ru), epoch);
    }
    if tid < wu && tid != ru {
        let own_ready = push_flag_ptr(own_base, PUSH_READY_BASE_OFF, slot, cta, tid);
        while ld_sys_cv_u32(own_ready) < epoch {
            core::arch::asm!("nanosleep.u32 64;", options(nostack));
        }
    }
    core::arch::asm!("membar.gl;", options(nostack));
    _syncthreads();

    let mut vid = cta * 128 + tid;
    while vid < n_vec8 {
        let off8 = vid * 8;
        let (_, own_v) = ld_own_bf16x8_as_f32(buf_ptr, off8);
        let mut s = [0.0f32; 8];
        u8_unroll!(p, wu, {
            let v = if p == ru {
                own_v
            } else {
                let src = ((own_base + ((slot * 8 + p) as u64) * PUSH_S1_SENDER_BYTES) as *const u32).add(vid * 4);
                unpack_bf16x8(ld_cv_v4_u32(src))
            };
            s[0] += v[0];
            s[1] += v[1];
            s[2] += v[2];
            s[3] += v[3];
            s[4] += v[4];
            s[5] += v[5];
            s[6] += v[6];
            s[7] += v[7];
        });
        st_f32x8(buf_ptr, off8, s);
        vid += total_threads;
    }
    if cta == 0 && tid < rem {
        let ri = n_vec8 * 8 + tid;
        let own_s = math::bf16_bits_to_f32(math::f32_to_bf16_bits(*buf_ptr.add(ri)));
        let mut s = 0.0f32;
        u8_unroll!(p, wu, {
            let v = if p == ru {
                own_s
            } else {
                let src = ((own_base + ((slot * 8 + p) as u64) * PUSH_S1_SENDER_BYTES) as *const u16).add(ri);
                math::bf16_bits_to_f32(ld_cv_u16(src))
            };
            s += v;
        });
        *buf_ptr.add(ri) = s;
    }

    _syncthreads();
    if tid < wu && tid != ru {
        let peer_b = peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, tid);
        st_sys_wt_u32(push_flag_ptr(peer_b, PUSH_DONE_BASE_OFF, slot, cta, ru), epoch);
    }
    if tid == 0 {
        let fin_ptr = seq_ptr.add(1);
        let old: u32;
        core::arch::asm!(
            "atom.add.u32 {old}, [{ptr}], 1;",
            old = out(reg32) old,
            ptr = in(reg64) fin_ptr,
            options(nostack),
        );
        if old as usize == n_ctas - 1 {
            *fin_ptr = 0;
            core::arch::asm!("membar.gl;", options(nostack));
            st_sys_wt_u32(seq_ptr, seq + 1);
        }
    }
}

/// 2-stage Push-Only P2P BAR1 BF16 Reduce-Scatter + All-Gather (`grid = (16, 1, 1), block = (128, 1, 1)`).
///
/// Preconditions: `n <= 131_072`, `n % (w * 8) == 0`, `2 <= w <= 8`.
/// Transfers only `3.5 B/elem` on TP8 (`3.0 B/elem` on TP4) using 100% PCIe Posted Writes (`MWr`),
/// with **0 PCIe reads** and **0 PCIe flag-polling reads**.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn custom_allreduce_push_2stage_bf16(
    own_buf: *mut f32,
    buf_off: u32,
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    p4: u64,
    p5: u64,
    p6: u64,
    p7: u64,
    rank: u32,
    w: u32,
    n: u32,
) {
    let cta = _block_idx_x() as usize;
    let tid = _thread_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let wu = w as usize;
    let ru = rank as usize;

    let own_base = peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, ru);
    let seq_ptr = (own_base + PUSH_SEQ_BASE_OFF) as *mut u32;
    let seq = ld_sys_cv_u32(seq_ptr);
    let slot = (seq & 3) as usize;
    let epoch2 = ((seq >> 2) + 1) * 2;
    let epoch1 = epoch2 - 1;

    if seq >= 4 {
        if tid < wu && tid != ru {
            let prev = epoch2 - 2;
            let own_done = push_flag_ptr(own_base, PUSH_DONE_BASE_OFF, slot, cta, tid);
            while ld_sys_cv_u32(own_done) < prev {
                core::arch::asm!("nanosleep.u32 64;", options(nostack));
            }
        }
        core::arch::asm!("membar.gl;", options(nostack));
        _syncthreads();
    }

    let buf_ptr = own_buf.add(buf_off as usize);
    let seg_vec8 = (n as usize / wu) >> 3;
    let total_threads = n_ctas * 128;
    let sender_s1_off = ((slot * 8 + ru) as u64) * PUSH_S1_SENDER_BYTES;
    let s2_slot_off = PUSH_S2_BASE_OFF + (slot as u64) * PUSH_S2_SLOT_BYTES;

    // Stage 1: scatter-push segment `p` directly to peer `p`'s local VRAM inbox.
    let mut s_vec = cta * 128 + tid;
    while s_vec < seg_vec8 {
        u8_unroll!(p, wu, {
            if p != ru {
                let vid = p * seg_vec8 + s_vec;
                let (packed, _) = ld_own_bf16x8_as_f32(buf_ptr, vid * 8);
                let dst = ((peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, p) + sender_s1_off) as *mut u32).add(s_vec * 4);
                st_wt_v4_u32(dst, packed);
            }
        });
        s_vec += total_threads;
    }

    _syncthreads();
    core::arch::asm!("membar.sys;", options(nostack));
    if tid < wu && tid != ru {
        let peer_b = peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, tid);
        st_sys_wt_u32(push_flag_ptr(peer_b, PUSH_READY_BASE_OFF, slot, cta, ru), epoch1);
    }
    if tid < wu && tid != ru {
        let own_ready = push_flag_ptr(own_base, PUSH_READY_BASE_OFF, slot, cta, tid);
        while ld_sys_cv_u32(own_ready) < epoch1 {
            core::arch::asm!("nanosleep.u32 64;", options(nostack));
        }
    }
    core::arch::asm!("membar.gl;", options(nostack));
    _syncthreads();

    // Reduce segment `ru` in local VRAM and push reduced segment `ru` to every peer's Stage-2 inbox.
    let mut s_vec = cta * 128 + tid;
    while s_vec < seg_vec8 {
        let vid = ru * seg_vec8 + s_vec;
        let off8 = vid * 8;
        let (_, own_v) = ld_own_bf16x8_as_f32(buf_ptr, off8);
        let mut s = [0.0f32; 8];
        u8_unroll!(p, wu, {
            let v = if p == ru {
                own_v
            } else {
                let src = ((own_base + ((slot * 8 + p) as u64) * PUSH_S1_SENDER_BYTES) as *const u32).add(s_vec * 4);
                unpack_bf16x8(ld_cv_v4_u32(src))
            };
            s[0] += v[0];
            s[1] += v[1];
            s[2] += v[2];
            s[3] += v[3];
            s[4] += v[4];
            s[5] += v[5];
            s[6] += v[6];
            s[7] += v[7];
        });
        let r_packed =
            [pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]), pack_bf16x2(s[6], s[7])];
        st_f32x8(buf_ptr, off8, unpack_bf16x8(r_packed));
        u8_unroll!(p, wu, {
            if p != ru {
                let dst = ((peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, p) + s2_slot_off) as *mut u32).add(vid * 4);
                st_wt_v4_u32(dst, r_packed);
            }
        });
        s_vec += total_threads;
    }

    _syncthreads();
    core::arch::asm!("membar.sys;", options(nostack));
    if tid < wu && tid != ru {
        let peer_b = peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, tid);
        st_sys_wt_u32(push_flag_ptr(peer_b, PUSH_READY_BASE_OFF, slot, cta, ru), epoch2);
    }
    if tid < wu && tid != ru {
        let own_ready = push_flag_ptr(own_base, PUSH_READY_BASE_OFF, slot, cta, tid);
        while ld_sys_cv_u32(own_ready) < epoch2 {
            core::arch::asm!("nanosleep.u32 64;", options(nostack));
        }
    }
    core::arch::asm!("membar.gl;", options(nostack));
    _syncthreads();

    // Unpack peer reduced segments from local VRAM Stage-2 inbox into `own_buf`.
    let own_s2 = (own_base + s2_slot_off) as *const u32;
    let mut s_vec = cta * 128 + tid;
    while s_vec < seg_vec8 {
        u8_unroll!(p, wu, {
            if p != ru {
                let vid = p * seg_vec8 + s_vec;
                let r_packed = ld_cv_v4_u32(own_s2.add(vid * 4));
                st_f32x8(buf_ptr, vid * 8, unpack_bf16x8(r_packed));
            }
        });
        s_vec += total_threads;
    }

    _syncthreads();
    if tid < wu && tid != ru {
        let peer_b = peer_ptr(p0, p1, p2, p3, p4, p5, p6, p7, tid);
        st_sys_wt_u32(push_flag_ptr(peer_b, PUSH_DONE_BASE_OFF, slot, cta, ru), epoch2);
    }
    if tid == 0 {
        let fin_ptr = seq_ptr.add(1);
        let old: u32;
        core::arch::asm!(
            "atom.add.u32 {old}, [{ptr}], 1;",
            old = out(reg32) old,
            ptr = in(reg64) fin_ptr,
            options(nostack),
        );
        if old as usize == n_ctas - 1 {
            *fin_ptr = 0;
            core::arch::asm!("membar.gl;", options(nostack));
            st_sys_wt_u32(seq_ptr, seq + 1);
        }
    }
}

#[inline(always)]
pub(super) unsafe fn warp_quantize_q8_store(dst_blk: *mut u8, lane: u32, nv: f32) {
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
    let sum_q = super::warp_sum_i32(qi);
    if lane == 0 {
        *(dst_blk as *mut f32) = d;
        *(dst_blk.add(4) as *mut i32) = sum_q;
    }
    *dst_blk.add(8 + lane as usize) = (qi as i8) as u8;
}

/// Fused `RMSNorm` + `ActQ8` quantization (`dim % 32 == 0`).
/// Writes optional `norm_out` (`f32`, nullable) and `out_act` (`[n_rows, dim / 32]` 40-byte `ActQ8` blocks).
/// Launch `grid = (n_rows, 1, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn rms_norm_quantize_q8_f32(
    out_act: *mut u8,
    norm_out: *mut f32,
    x: *const f32,
    w: *const f32,
    eps: f32,
    n_rows: u32,
    dim: u32,
) {
    let row = _block_idx_x() as u32;
    if row >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let wid = t >> 5;
    let lane = t & 31;
    let base = (row * dim) as usize;
    let mut ss = 0.0f32;
    let mut j = t;
    while j < dim {
        let v = *x.add(base + j as usize);
        ss += v * v;
        j += bd;
    }
    let red = super::smem_f32();
    *red.add(t as usize) = ss;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            *red.add(t as usize) += *red.add((t + step) as usize);
        }
        _syncthreads();
        step >>= 1;
    }
    let scale = math::rms_scale(*red.add(0), dim as f32, eps);
    let n_blk_row = dim >> 5;
    let mut blk = wid;
    while blk < n_blk_row {
        let col = (blk * 32 + lane) as usize;
        let nv = *x.add(base + col) * scale * *w.add(col);
        if !norm_out.is_null() {
            *norm_out.add(base + col) = nv;
        }
        warp_quantize_q8_store(out_act.add((row as usize * n_blk_row as usize + blk as usize) * 40), lane, nv);
        blk += 8;
    }
}

/// Fused in-place residual add (`x += r`) + `RMSNorm` + `ActQ8` quantization (`dim % 32 == 0`).
/// Launch `grid = (n_rows, 1, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn rms_norm_add_quantize_q8_f32(
    out_act: *mut u8,
    norm_out: *mut f32,
    x: *mut f32,
    r: *const f32,
    w: *const f32,
    eps: f32,
    n_rows: u32,
    dim: u32,
) {
    let row = _block_idx_x() as u32;
    if row >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let wid = t >> 5;
    let lane = t & 31;
    let base = (row * dim) as usize;
    let mut ss = 0.0f32;
    let mut j = t;
    while j < dim {
        let idx = base + j as usize;
        let v = *x.add(idx) + *r.add(idx);
        *x.add(idx) = v;
        ss += v * v;
        j += bd;
    }
    let red = super::smem_f32();
    *red.add(t as usize) = ss;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            *red.add(t as usize) += *red.add((t + step) as usize);
        }
        _syncthreads();
        step >>= 1;
    }
    let scale = math::rms_scale(*red.add(0), dim as f32, eps);
    let n_blk_row = dim >> 5;
    let mut blk = wid;
    while blk < n_blk_row {
        let col = (blk * 32 + lane) as usize;
        let nv = *x.add(base + col) * scale * *w.add(col);
        if !norm_out.is_null() {
            *norm_out.add(base + col) = nv;
        }
        warp_quantize_q8_store(out_act.add((row as usize * n_blk_row as usize + blk as usize) * 40), lane, nv);
        blk += 8;
    }
}

/// Fused `[gate; up]` split + GeGLU/SwiGLU/SqReLU + `ActQ8` quantization (`inter % 32 == 0`).
/// `out_f32` is nullable (`null` skips writing the intermediate `f32` tensor completely!).
/// Launch `grid = (ceil((m * (inter / 32)) / 8), 1, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gated_mlp_split_quant_q8_f32(
    out_act: *mut u8,
    out_f32: *mut f32,
    gate_up: *const f32,
    m: u32,
    inter: u32,
    act_kind: u32,
    clamp: f32,
) {
    let t = _thread_idx_x() as u32;
    let wid = t >> 5;
    let lane = t & 31;
    let n_blk_row = inter >> 5;
    let total_blks = m * n_blk_row;
    let gblk = _block_idx_x() as u32 * 8 + wid;
    if gblk >= total_blks {
        return;
    }
    let row = (gblk / n_blk_row) as usize;
    let blk = (gblk % n_blk_row) as usize;
    let col = blk * 32 + lane as usize;
    let iu = inter as usize;
    let base = row * (2 * iu);
    let mut g = *gate_up.add(base + col);
    let mut u = *gate_up.add(base + iu + col);
    if act_kind == 3 {
        // Clamped SwiGLU (Ripple): `silu(min(g, c)) * clamp(u, -c, c)`.
        g = g.min(clamp);
        u = u.max(-clamp).min(clamp);
    }
    let ag = match act_kind {
        1 => math::gelu_tanh_one(g),
        2 => math::squared_relu_clamped_one(g, clamp),
        _ => math::silu_one(g),
    };
    let nv = ag * u;
    if !out_f32.is_null() {
        *out_f32.add(row * iu + col) = nv;
    }
    warp_quantize_q8_store(out_act.add(gblk as usize * 40), lane, nv);
}

/// Fused gated-MLP activation on concatenated `[gate; up]` rows (`gate_up: [m, 2 * inter] -> out: [m, inter]`):
/// `out[r, c] = act(gate_up[r, c]) * gate_up[r, inter + c]`, where `act_kind`:
/// `0 = silu`, `1 = gelu_tanh`, `2 = sqrelu` (with optional `clamp > 0`), `3 = silu` with Ripple's clamp (`gate <= clamp`, `|up| <= clamp`).
/// Launch `grid(m * inter)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gated_mlp_split_f32(
    out: *mut f32,
    gate_up: *const f32,
    m: u32,
    inter: u32,
    act_kind: u32,
    clamp: f32,
) {
    let idx = super::gid();
    let total = m * inter;
    if idx >= total {
        return;
    }
    let r = (idx / inter) as usize;
    let c = (idx % inter) as usize;
    let iu = inter as usize;
    let base = r * (2 * iu);
    let mut g = *gate_up.add(base + c);
    let mut u = *gate_up.add(base + iu + c);
    if act_kind == 3 {
        g = g.min(clamp);
        u = u.max(-clamp).min(clamp);
    }
    let ag = match act_kind {
        1 => math::gelu_tanh_one(g),
        2 => math::squared_relu_clamped_one(g, clamp),
        _ => math::silu_one(g),
    };
    *out.add(idx as usize) = ag * u;
}

/// Deinterleave `src: [m, d0 + d1]` into `o0: [m, d0]` and `o1: [m, d1]` in one launch.
/// Launch `grid(m * (d0 + d1))`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn split2_rows_f32(
    o0: *mut f32,
    o1: *mut f32,
    src: *const f32,
    m: u32,
    d0: u32,
    d1: u32,
) {
    let idx = super::gid();
    let stride = d0 + d1;
    let total = m * stride;
    if idx >= total {
        return;
    }
    let r = (idx / stride) as usize;
    let c = idx % stride;
    let v = *src.add(idx as usize);
    if c < d0 {
        *o0.add(r * d0 as usize + c as usize) = v;
    } else {
        *o1.add(r * d1 as usize + (c - d0) as usize) = v;
    }
}

/// Deinterleave `src: [m, d0 + d1 + d2]` into `o0: [m, d0]`, `o1: [m, d1]`, `o2: [m, d2]` in one launch.
/// Launch `grid(m * (d0 + d1 + d2))`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn split3_rows_f32(
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    src: *const f32,
    m: u32,
    d0: u32,
    d1: u32,
    d2: u32,
) {
    let idx = super::gid();
    let d01 = d0 + d1;
    let stride = d01 + d2;
    let total = m * stride;
    if idx >= total {
        return;
    }
    let r = (idx / stride) as usize;
    let c = idx % stride;
    let v = *src.add(idx as usize);
    if c < d0 {
        *o0.add(r * d0 as usize + c as usize) = v;
    } else if c < d01 {
        *o1.add(r * d1 as usize + (c - d0) as usize) = v;
    } else {
        *o2.add(r * d2 as usize + (c - d01) as usize) = v;
    }
}

/// Deinterleave `src: [m, d0 + d1 + d2 + d3]` into `o0..o3` in one launch (`[wq; wk; wv; wgate]`).
/// Launch `grid(m * (d0 + d1 + d2 + d3))`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn split4_rows_f32(
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    o3: *mut f32,
    src: *const f32,
    m: u32,
    d0: u32,
    d1: u32,
    d2: u32,
    d3: u32,
) {
    let idx = super::gid();
    let d01 = d0 + d1;
    let d012 = d01 + d2;
    let stride = d012 + d3;
    let total = m * stride;
    if idx >= total {
        return;
    }
    let r = (idx / stride) as usize;
    let c = idx % stride;
    let v = *src.add(idx as usize);
    if c < d0 {
        *o0.add(r * d0 as usize + c as usize) = v;
    } else if c < d01 {
        *o1.add(r * d1 as usize + (c - d0) as usize) = v;
    } else if c < d012 {
        *o2.add(r * d2 as usize + (c - d01) as usize) = v;
    } else {
        *o3.add(r * d3 as usize + (c - d012) as usize) = v;
    }
}

/// Row-wise argmax emitting BOTH `out_ids[r] = vocab_offset + best_j` AND `out_vals[r] = best_v`
/// in a single launch (eliminates TP-shard `memcpy_dtod` + double `cuStreamSynchronize`).
/// Launch `grid = (n_rows, 1, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn argmax_rows_val_f32(
    out_ids: *mut u32,
    out_vals: *mut f32,
    logits: *const f32,
    n_rows: u32,
    vocab: u32,
    vocab_offset: u32,
) {
    let r = _block_idx_x() as u32;
    if r >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let row = logits.add(r as usize * vocab as usize);
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    let mut j = t;
    while j < vocab {
        let v = *row.add(j as usize);
        if v > best_v {
            best_v = v;
            best_i = j;
        }
        j += bd;
    }
    let sm = super::smem_f32();
    let vals = sm;
    let idxs = sm.add(bd as usize) as *mut u32;
    *vals.add(t as usize) = best_v;
    *idxs.add(t as usize) = best_i;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            let tu = t as usize;
            let su = (t + step) as usize;
            let va = *vals.add(tu);
            let vb = *vals.add(su);
            let ia = *idxs.add(tu);
            let ib = *idxs.add(su);
            if vb > va || (vb == va && ib < ia) {
                *vals.add(tu) = vb;
                *idxs.add(tu) = ib;
            }
        }
        _syncthreads();
        step >>= 1;
    }
    if t == 0 {
        *out_ids.add(r as usize) = vocab_offset + *idxs.add(0);
        if !out_vals.is_null() {
            *out_vals.add(r as usize) = *vals.add(0);
        }
    }
}

#[inline(always)]
unsafe fn ptx_ln(x: f32) -> f32 {
    let lg2: f32;
    core::arch::asm!(
        "lg2.approx.f32 {o}, {i};",
        o = out(reg32) lg2,
        i = in(reg32) x,
        options(pure, nomem, nostack),
    );
    lg2 * core::f32::consts::LN_2
}

#[inline(always)]
fn splitmix64_u01(seed: u64, row: u32, global_idx: u32) -> f32 {
    let mut z = seed.wrapping_add(((row as u64) << 32) | (global_idx as u64)).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    // Uniform in (0, 1) strictly away from 0 and 1 (`((bits >> 40) + 0.5) * 2^-24`).
    let u24 = (z >> 40) as u32;
    ((u24 as f32) + 0.5) * (1.0 / 16_777_216.0)
}

/// On-GPU stochastic Gumbel-Max categorical sampler (`logits[j] * inv_temp - ln(-ln(U_j))`),
/// emitting global `out_ids[r] = vocab_offset + best_j` and `out_vals[r] = best_score` so it
/// works identically on single-GPU and TP-sharded vocabularies with zero full-vocab DtoH!
/// Launch `grid = (n_rows, 1, 1), block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gumbel_max_rows_f32(
    out_ids: *mut u32,
    out_vals: *mut f32,
    logits: *const f32,
    seeds: *const u64,
    n_rows: u32,
    vocab: u32,
    vocab_offset: u32,
    inv_temp: f32,
) {
    let r = _block_idx_x() as u32;
    if r >= n_rows {
        return;
    }
    let t = _thread_idx_x() as u32;
    let bd = _block_dim_x() as u32;
    let seed = *seeds.add(r as usize);
    let row = logits.add(r as usize * vocab as usize);
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    let mut j = t;
    while j < vocab {
        let g_idx = vocab_offset + j;
        let u = splitmix64_u01(seed, r, g_idx);
        let gumbel = -ptx_ln(-ptx_ln(u));
        let score = *row.add(j as usize) * inv_temp + gumbel;
        if score > best_v {
            best_v = score;
            best_i = g_idx;
        }
        j += bd;
    }
    let sm = super::smem_f32();
    let vals = sm;
    let idxs = sm.add(bd as usize) as *mut u32;
    *vals.add(t as usize) = best_v;
    *idxs.add(t as usize) = best_i;
    _syncthreads();
    let mut step = bd >> 1;
    while step > 0 {
        if t < step {
            let tu = t as usize;
            let su = (t + step) as usize;
            let va = *vals.add(tu);
            let vb = *vals.add(su);
            let ia = *idxs.add(tu);
            let ib = *idxs.add(su);
            if vb > va || (vb == va && ib < ia) {
                *vals.add(tu) = vb;
                *idxs.add(tu) = ib;
            }
        }
        _syncthreads();
        step >>= 1;
    }
    if t == 0 {
        *out_ids.add(r as usize) = *idxs.add(0);
        if !out_vals.is_null() {
            *out_vals.add(r as usize) = *vals.add(0);
        }
    }
}
