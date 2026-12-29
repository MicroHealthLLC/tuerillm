//! Low-latency one-shot BF16 all-reduce for decode-sized messages (`ll_allreduce_bf16`).
//!
//! Port of the TensorRT-LLM / SGLang "Lamport" custom all-reduce
//! (`cpp/tensorrt_llm/kernels/customAllReduceKernels.cu` `oneShotAllReduceKernel` with
//! `PUSH_MODE` lamport buffers; SGLang `sgl-kernel/csrc/allreduce/trt_reduce_internal.cu`), which
//! is NCCL's LL protocol (`src/device/prims_ll.h`: data and "ready" travel in the same store, the
//! receiver polls the data itself) taken to 100% wire efficiency: line buffers are pre-filled with
//! a sentinel (bf16 `-0.0` = `0x8000`), a writer maps real `-0.0` to `+0.0`, and a reader polls each
//! 16-byte line until none of its 8 bf16 lanes is the sentinel. No flags, no barrier round trip,
//! no fence on the read path. Buffers are triple-buffered by `seq % 3`: at step `s` a rank writes
//! buffer `s % 3` and re-arms (sentinel-fills) buffer `(s + 1) % 3`, last written at step `s - 2`;
//! every reader of that step is done (a rank reaches step `s` only after reading every peer's
//! step `s - 1` data, published after those peers finished step `s - 2`), and the re-arm is
//! fenced (`membar.sys`) before this step's data, so a reader that saw step `s` data also sees the
//! re-armed buffer at step `s + 1`.
//!
//! Like vLLM's one-shot `cross_device_reduce_1stage` (`csrc/custom_all_reduce.cuh`) every rank
//! reduces all `w` partials in canonical `0..w` order (own value bf16-rounded too), so all ranks get
//! bit-identical `f32` sums with the same numerics as `custom_allreduce_1stage_bf16`. The step
//! counter lives in device memory and is bumped by the last CTA, so the launch is CUDA-graph
//! replayable. The counter also records each buffer's written length so re-arming covers exactly
//! what was written, whatever message sizes interleave.
//!
//! Two transports (`mode`):
//! * `0` = pinned host: rank `r` publishes once into its own device-mapped host slot (posted PCIe
//!   writes) and re-arms it; every rank reads all peer slots. Avoids slow cross-socket P2P.
//! * `1` = push into peer VRAM: rank `r` writes into inbox `[r]` of every peer (posted P2P writes),
//!   polls only local VRAM and re-arms its own inboxes (single-NUMA `PIX`/`PHB` boxes).

#![allow(clippy::too_many_arguments)]

use crate::math;
use core::arch::nvptx::*;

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
unsafe fn syncwarp() {
    core::arch::asm!("bar.warp.sync 0xffffffff;", options(nostack));
}

#[inline(always)]
unsafe fn st_shared_f32(addr: u32, v: f32) {
    core::arch::asm!("st.shared.f32 [{a}], {v};", a = in(reg32) addr, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn ld_shared_f32(addr: u32) -> f32 {
    let r: f32;
    core::arch::asm!("ld.shared.f32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) addr, options(readonly, nostack));
    r
}

/// Warp-uniform coalesced load of 32 consecutive 14-element lines (`448` contiguous `f32`s)
/// from `buf + base_e` into per-warp shared memory (`w_smem`, `448 * 4` bytes), then per-lane
/// gather. Eliminates 14x stride-56B cache-line amplification.
#[inline(always)]
unsafe fn load_own_14_coop(w_smem: u32, buf: *const f32, base_e: usize, lane: usize) -> [f32; 14] {
    let base_ptr = buf.add(base_e);
    let mut k = 0usize;
    while k < 14 {
        let idx = k * 32 + lane;
        st_shared_f32(w_smem + (idx * 4) as u32, *base_ptr.add(idx));
        k += 1;
    }
    syncwarp();
    let l_off = w_smem + (lane * 14 * 4) as u32;
    let out = [
        ld_shared_f32(l_off),
        ld_shared_f32(l_off + 4),
        ld_shared_f32(l_off + 8),
        ld_shared_f32(l_off + 12),
        ld_shared_f32(l_off + 16),
        ld_shared_f32(l_off + 20),
        ld_shared_f32(l_off + 24),
        ld_shared_f32(l_off + 28),
        ld_shared_f32(l_off + 32),
        ld_shared_f32(l_off + 36),
        ld_shared_f32(l_off + 40),
        ld_shared_f32(l_off + 44),
        ld_shared_f32(l_off + 48),
        ld_shared_f32(l_off + 52),
    ];
    syncwarp();
    out
}

/// Warp-uniform coalesced dequant + store of 32 consecutive 14-element Q8 lines (`448` contiguous
/// `f32`s) to `buf + base_e` through `w_smem`.
#[inline(always)]
unsafe fn store_q8_14_coop(w_smem: u32, buf: *mut f32, base_e: usize, lane: usize, d: [u32; 4]) {
    let scale = f32::from_bits(d[0] << 16);
    let l_off = w_smem + (lane * 14 * 4) as u32;
    st_shared_f32(l_off, ((d[0] >> 16) as i8 as f32) * scale);
    st_shared_f32(l_off + 4, ((d[0] >> 24) as i8 as f32) * scale);
    st_shared_f32(l_off + 8, (d[1] as i8 as f32) * scale);
    st_shared_f32(l_off + 12, ((d[1] >> 8) as i8 as f32) * scale);
    st_shared_f32(l_off + 16, ((d[1] >> 16) as i8 as f32) * scale);
    st_shared_f32(l_off + 20, ((d[1] >> 24) as i8 as f32) * scale);
    st_shared_f32(l_off + 24, (d[2] as i8 as f32) * scale);
    st_shared_f32(l_off + 28, ((d[2] >> 8) as i8 as f32) * scale);
    st_shared_f32(l_off + 32, ((d[2] >> 16) as i8 as f32) * scale);
    st_shared_f32(l_off + 36, ((d[2] >> 24) as i8 as f32) * scale);
    st_shared_f32(l_off + 40, (d[3] as i8 as f32) * scale);
    st_shared_f32(l_off + 44, ((d[3] >> 8) as i8 as f32) * scale);
    st_shared_f32(l_off + 48, ((d[3] >> 16) as i8 as f32) * scale);
    st_shared_f32(l_off + 52, ((d[3] >> 24) as i8 as f32) * scale);
    syncwarp();
    let base_ptr = buf.add(base_e);
    let mut k = 0usize;
    while k < 14 {
        let idx = k * 32 + lane;
        *base_ptr.add(idx) = ld_shared_f32(w_smem + (idx * 4) as u32);
        k += 1;
    }
    syncwarp();
}

/// Warp-uniform coalesced load of 32 consecutive 8-element lines (`256` contiguous `f32`s)
/// packed as bf16 pairs through `w_smem` (`256 * 4` bytes).
#[inline(always)]
unsafe fn pack_own_bf16x8_coop(w_smem: u32, buf: *const f32, base_e: usize, lane: usize) -> [u32; 4] {
    let base_ptr = buf.add(base_e);
    let mut k = 0usize;
    while k < 8 {
        let idx = k * 32 + lane;
        st_shared_f32(w_smem + (idx * 4) as u32, *base_ptr.add(idx));
        k += 1;
    }
    syncwarp();
    let l_off = w_smem + (lane * 8 * 4) as u32;
    let p0 = (math::f32_to_bf16_bits(ld_shared_f32(l_off)) as u32)
        | ((math::f32_to_bf16_bits(ld_shared_f32(l_off + 4)) as u32) << 16);
    let p1 = (math::f32_to_bf16_bits(ld_shared_f32(l_off + 8)) as u32)
        | ((math::f32_to_bf16_bits(ld_shared_f32(l_off + 12)) as u32) << 16);
    let p2 = (math::f32_to_bf16_bits(ld_shared_f32(l_off + 16)) as u32)
        | ((math::f32_to_bf16_bits(ld_shared_f32(l_off + 20)) as u32) << 16);
    let p3 = (math::f32_to_bf16_bits(ld_shared_f32(l_off + 24)) as u32)
        | ((math::f32_to_bf16_bits(ld_shared_f32(l_off + 28)) as u32) << 16);
    syncwarp();
    [p0, p1, p2, p3]
}

/// Warp-uniform coalesced load of 32 consecutive 8-element `f32` lines through `w_smem`.
#[inline(always)]
unsafe fn load_own_8_coop(w_smem: u32, buf: *const f32, base_e: usize, lane: usize) -> [f32; 8] {
    let base_ptr = buf.add(base_e);
    let mut k = 0usize;
    while k < 8 {
        let idx = k * 32 + lane;
        st_shared_f32(w_smem + (idx * 4) as u32, *base_ptr.add(idx));
        k += 1;
    }
    syncwarp();
    let l_off = w_smem + (lane * 8 * 4) as u32;
    let out = [
        ld_shared_f32(l_off),
        ld_shared_f32(l_off + 4),
        ld_shared_f32(l_off + 8),
        ld_shared_f32(l_off + 12),
        ld_shared_f32(l_off + 16),
        ld_shared_f32(l_off + 20),
        ld_shared_f32(l_off + 24),
        ld_shared_f32(l_off + 28),
    ];
    syncwarp();
    out
}

/// Warp-uniform coalesced store of 32 consecutive 8-element bf16 lines as `f32` through `w_smem`.
#[inline(always)]
unsafe fn store_bf16x8_coop(w_smem: u32, buf: *mut f32, base_e: usize, lane: usize, d: [u32; 4]) {
    let l_off = w_smem + (lane * 8 * 4) as u32;
    st_shared_f32(l_off, f32::from_bits(d[0] << 16));
    st_shared_f32(l_off + 4, f32::from_bits(d[0] & 0xffff_0000));
    st_shared_f32(l_off + 8, f32::from_bits(d[1] << 16));
    st_shared_f32(l_off + 12, f32::from_bits(d[1] & 0xffff_0000));
    st_shared_f32(l_off + 16, f32::from_bits(d[2] << 16));
    st_shared_f32(l_off + 20, f32::from_bits(d[2] & 0xffff_0000));
    st_shared_f32(l_off + 24, f32::from_bits(d[3] << 16));
    st_shared_f32(l_off + 28, f32::from_bits(d[3] & 0xffff_0000));
    syncwarp();
    let base_ptr = buf.add(base_e);
    let mut k = 0usize;
    while k < 8 {
        let idx = k * 32 + lane;
        *base_ptr.add(idx) = ld_shared_f32(w_smem + (idx * 4) as u32);
        k += 1;
    }
    syncwarp();
}

#[inline(always)]
unsafe fn ld_volatile_v4(ptr: u64) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.volatile.global.v4.u32 {{{r0}, {r1}, {r2}, {r3}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        p = in(reg64) ptr,
        options(nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn st_volatile_v4(ptr: u64, v: [u32; 4]) {
    core::arch::asm!(
        "st.volatile.global.v4.u32 [{p}], {{{r0}, {r1}, {r2}, {r3}}};",
        p = in(reg64) ptr,
        r0 = in(reg32) v[0], r1 = in(reg32) v[1], r2 = in(reg32) v[2], r3 = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn ld_cv_v4(ptr: u64) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.cv.v4.u32 {{{r0}, {r1}, {r2}, {r3}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        p = in(reg64) ptr,
        options(nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn st_wt_v4(ptr: u64, v: [u32; 4]) {
    core::arch::asm!(
        "st.global.wt.v4.u32 [{p}], {{{r0}, {r1}, {r2}, {r3}}};",
        p = in(reg64) ptr,
        r0 = in(reg32) v[0], r1 = in(reg32) v[1], r2 = in(reg32) v[2], r3 = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn ld_cv_u32(ptr: u64) -> u32 {
    let out: u32;
    core::arch::asm!("ld.global.cv.u32 {r}, [{p}];", r = out(reg32) out, p = in(reg64) ptr, options(nostack));
    out
}

#[inline(always)]
unsafe fn st_wt_u32(ptr: u64, v: u32) {
    core::arch::asm!("st.global.wt.u32 [{p}], {v};", p = in(reg64) ptr, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn ld_volatile_u32(ptr: *const u32) -> u32 {
    let out: u32;
    core::arch::asm!("ld.volatile.global.u32 {r}, [{p}];", r = out(reg32) out, p = in(reg64) ptr, options(nostack));
    out
}

#[inline(always)]
unsafe fn f32_to_i32_rn(x: f32) -> i32 {
    let out: i32;
    core::arch::asm!("cvt.rni.s32.f32 {o}, {x};", o = out(reg32) out, x = in(reg32) x, options(nostack, pure, nomem));
    out
}

#[inline(always)]
unsafe fn rcp_approx_f32(x: f32) -> f32 {
    let out: f32;
    core::arch::asm!("rcp.approx.f32 {o}, {x};", o = out(reg32) out, x = in(reg32) x, options(nostack, pure, nomem));
    out
}

#[inline(always)]
unsafe fn max_f32(a: f32, b: f32) -> f32 {
    let out: f32;
    core::arch::asm!("max.f32 {o}, {a}, {b};", o = out(reg32) out, a = in(reg32) a, b = in(reg32) b, options(nostack, pure, nomem));
    out
}

/// 14-element symmetric Q8 wire line (16 bytes = `1.143 B/elem`, 1.75x fewer PCIe bytes than BF16):
/// * `v[0] & 0xffff`: non-negative BF16 scale `d_wire = ceil_bf16(amax / 127)` (`0x0000` or
///   `0x0100..=0x7f7f`), so bit 15 is ALWAYS `0` and byte 1 is NEVER `0x80`.
/// * `v[0] >> 16` (2 bytes) and `v[1..4]` (12 bytes): 14 `i8` quants clamped to `-127..=127`,
///   so byte `0x80` (`-128i8`) NEVER occurs in any quant byte.
///
/// Pre-filling every buffer byte with `0x80` (`Q8_SENT_LINE = [0x8080_8080; 4]`) makes every
/// 16-byte line independently self-synchronizing under arbitrary PCIe TLP reordering.
const Q8_LINE_ELEMS: usize = 14;
const Q8_SENT_LINE: [u32; 4] = [0x8080_8080; 4];

#[inline(always)]
fn has_q8_sentinel(v: [u32; 4]) -> bool {
    // Byte 0 of `v[0]` is the low byte of the BF16 scale and may legitimately be `0x80` (e.g. `1.0`).
    // Forcing it to `0xff` after XOR leaves bytes 1, 2, 3 of `v[0]` and all 4 bytes of `v[1..4]`
    // checked for `== 0x80` via SWAR zero-byte detection (`15` of `16` bytes, covering all 4 dwords).
    let x0 = (v[0] ^ 0x8080_8080) | 0x0000_00ff;
    let x1 = v[1] ^ 0x8080_8080;
    let x2 = v[2] ^ 0x8080_8080;
    let x3 = v[3] ^ 0x8080_8080;
    let m0 = x0.wrapping_sub(0x0101_0101) & !x0;
    let m1 = x1.wrapping_sub(0x0101_0101) & !x1;
    let m2 = x2.wrapping_sub(0x0101_0101) & !x2;
    let m3 = x3.wrapping_sub(0x0101_0101) & !x3;
    ((m0 | m1 | m2 | m3) & 0x8080_8080) != 0
}

#[inline(always)]
unsafe fn q8_quant_byte(v: f32, inv_d: f32) -> u32 {
    let mut q = f32_to_i32_rn(v * inv_d);
    if q > 127 {
        q = 127;
    } else if q < -127 {
        q = -127;
    }
    (q as i8 as u8) as u32
}

#[inline(always)]
fn abs_f32(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & 0x7fff_ffff)
}

/// Pack 14 `f32` values into one 16-byte Lamport-safe Q8 line.
#[inline(always)]
unsafe fn pack_q8_14(x: [f32; 14]) -> [u32; 4] {
    let m0 = max_f32(abs_f32(x[0]), abs_f32(x[1]));
    let m1 = max_f32(abs_f32(x[2]), abs_f32(x[3]));
    let m2 = max_f32(abs_f32(x[4]), abs_f32(x[5]));
    let m3 = max_f32(abs_f32(x[6]), abs_f32(x[7]));
    let m4 = max_f32(abs_f32(x[8]), abs_f32(x[9]));
    let m5 = max_f32(abs_f32(x[10]), abs_f32(x[11]));
    let m6 = max_f32(abs_f32(x[12]), abs_f32(x[13]));
    let amax = max_f32(max_f32(max_f32(m0, m1), max_f32(m2, m3)), max_f32(max_f32(m4, m5), m6));
    let (d_bits, inv_d) = if amax > 0.0 {
        let d = amax * (1.0 / 127.0);
        // Round UP to BF16 so `127 * d_wire >= amax` (eliminates clipping and scale-rounding bias
        // because we quantize with `1.0 / d_wire`). Clamped to `[0x0100, 0x7f7f]` so both `d_wire`
        // and `1.0 / d_wire` are finite positive normals and byte 1 is strictly in `0x01..=0x7f`.
        let mut b = (d.to_bits().wrapping_add(0xffff)) >> 16;
        if b < 0x0100 {
            b = 0x0100;
        } else if b > 0x7f7f {
            b = 0x7f7f;
        }
        (b, rcp_approx_f32(f32::from_bits(b << 16)))
    } else {
        (0u32, 0.0f32)
    };
    let v0 = d_bits | (q8_quant_byte(x[0], inv_d) << 16) | (q8_quant_byte(x[1], inv_d) << 24);
    let v1 = q8_quant_byte(x[2], inv_d)
        | (q8_quant_byte(x[3], inv_d) << 8)
        | (q8_quant_byte(x[4], inv_d) << 16)
        | (q8_quant_byte(x[5], inv_d) << 24);
    let v2 = q8_quant_byte(x[6], inv_d)
        | (q8_quant_byte(x[7], inv_d) << 8)
        | (q8_quant_byte(x[8], inv_d) << 16)
        | (q8_quant_byte(x[9], inv_d) << 24);
    let v3 = q8_quant_byte(x[10], inv_d)
        | (q8_quant_byte(x[11], inv_d) << 8)
        | (q8_quant_byte(x[12], inv_d) << 16)
        | (q8_quant_byte(x[13], inv_d) << 24);
    [v0, v1, v2, v3]
}

/// Load 14 own elements for line `i` (`0.0` past `n`).
#[inline(always)]
unsafe fn load_own_14(buf: *const f32, i: usize, nu: usize) -> [f32; 14] {
    let e = i * Q8_LINE_ELEMS;
    if e + 14 <= nu {
        [
            *buf.add(e),
            *buf.add(e + 1),
            *buf.add(e + 2),
            *buf.add(e + 3),
            *buf.add(e + 4),
            *buf.add(e + 5),
            *buf.add(e + 6),
            *buf.add(e + 7),
            *buf.add(e + 8),
            *buf.add(e + 9),
            *buf.add(e + 10),
            *buf.add(e + 11),
            *buf.add(e + 12),
            *buf.add(e + 13),
        ]
    } else {
        let v = |k: usize| if e + k < nu { *buf.add(e + k) } else { 0.0 };
        [v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7), v(8), v(9), v(10), v(11), v(12), v(13)]
    }
}

/// Own 14 elements of line `i` packed as a Lamport-safe Q8 line.
#[inline(always)]
unsafe fn own_q8_14_line(buf: *const f32, i: usize, nu: usize) -> [u32; 4] {
    pack_q8_14(load_own_14(buf, i, nu))
}

/// Accumulate one dequantized 14-element Q8 line into `s`.
#[inline(always)]
fn q8_14_add_line(s: &mut [f32; 14], d: [u32; 4]) {
    let scale = f32::from_bits(d[0] << 16);
    s[0] += ((d[0] >> 16) as i8 as f32) * scale;
    s[1] += ((d[0] >> 24) as i8 as f32) * scale;
    s[2] += (d[1] as i8 as f32) * scale;
    s[3] += ((d[1] >> 8) as i8 as f32) * scale;
    s[4] += ((d[1] >> 16) as i8 as f32) * scale;
    s[5] += ((d[1] >> 24) as i8 as f32) * scale;
    s[6] += (d[2] as i8 as f32) * scale;
    s[7] += ((d[2] >> 8) as i8 as f32) * scale;
    s[8] += ((d[2] >> 16) as i8 as f32) * scale;
    s[9] += ((d[2] >> 24) as i8 as f32) * scale;
    s[10] += (d[3] as i8 as f32) * scale;
    s[11] += ((d[3] >> 8) as i8 as f32) * scale;
    s[12] += ((d[3] >> 16) as i8 as f32) * scale;
    s[13] += ((d[3] >> 24) as i8 as f32) * scale;
}

/// Dequantize one 14-element Q8 line and store to `buf[line * 14 ..]`.
#[inline(always)]
unsafe fn store_q8_14_to_f32(buf: *mut f32, line: usize, nu: usize, d: [u32; 4]) {
    let scale = f32::from_bits(d[0] << 16);
    let e = line * Q8_LINE_ELEMS;
    if e + 14 <= nu {
        *buf.add(e) = ((d[0] >> 16) as i8 as f32) * scale;
        *buf.add(e + 1) = ((d[0] >> 24) as i8 as f32) * scale;
        *buf.add(e + 2) = (d[1] as i8 as f32) * scale;
        *buf.add(e + 3) = ((d[1] >> 8) as i8 as f32) * scale;
        *buf.add(e + 4) = ((d[1] >> 16) as i8 as f32) * scale;
        *buf.add(e + 5) = ((d[1] >> 24) as i8 as f32) * scale;
        *buf.add(e + 6) = (d[2] as i8 as f32) * scale;
        *buf.add(e + 7) = ((d[2] >> 8) as i8 as f32) * scale;
        *buf.add(e + 8) = ((d[2] >> 16) as i8 as f32) * scale;
        *buf.add(e + 9) = ((d[2] >> 24) as i8 as f32) * scale;
        *buf.add(e + 10) = (d[3] as i8 as f32) * scale;
        *buf.add(e + 11) = ((d[3] >> 8) as i8 as f32) * scale;
        *buf.add(e + 12) = ((d[3] >> 16) as i8 as f32) * scale;
        *buf.add(e + 13) = ((d[3] >> 24) as i8 as f32) * scale;
    } else {
        if e < nu {
            *buf.add(e) = ((d[0] >> 16) as i8 as f32) * scale;
        }
        if e + 1 < nu {
            *buf.add(e + 1) = ((d[0] >> 24) as i8 as f32) * scale;
        }
        if e + 2 < nu {
            *buf.add(e + 2) = (d[1] as i8 as f32) * scale;
        }
        if e + 3 < nu {
            *buf.add(e + 3) = ((d[1] >> 8) as i8 as f32) * scale;
        }
        if e + 4 < nu {
            *buf.add(e + 4) = ((d[1] >> 16) as i8 as f32) * scale;
        }
        if e + 5 < nu {
            *buf.add(e + 5) = ((d[1] >> 24) as i8 as f32) * scale;
        }
        if e + 6 < nu {
            *buf.add(e + 6) = (d[2] as i8 as f32) * scale;
        }
        if e + 7 < nu {
            *buf.add(e + 7) = ((d[2] >> 8) as i8 as f32) * scale;
        }
        if e + 8 < nu {
            *buf.add(e + 8) = ((d[2] >> 16) as i8 as f32) * scale;
        }
        if e + 9 < nu {
            *buf.add(e + 9) = ((d[2] >> 24) as i8 as f32) * scale;
        }
        if e + 10 < nu {
            *buf.add(e + 10) = (d[3] as i8 as f32) * scale;
        }
        if e + 11 < nu {
            *buf.add(e + 11) = ((d[3] >> 8) as i8 as f32) * scale;
        }
        if e + 12 < nu {
            *buf.add(e + 12) = ((d[3] >> 16) as i8 as f32) * scale;
        }
        if e + 13 < nu {
            *buf.add(e + 13) = ((d[3] >> 24) as i8 as f32) * scale;
        }
    }
}

/// Back off between failed polls so spinning readers do not flood PCIe / host memory with
/// re-reads of lines that have not landed yet (`ns = 0` spins flat out).
#[inline(always)]
unsafe fn backoff(ns: u32) {
    if ns != 0 {
        core::arch::asm!("nanosleep.u32 {r};", r = in(reg32) ns, options(nostack));
    }
}

#[inline(always)]
fn pick(p0: u64, p1: u64, p2: u64, p3: u64, p4: u64, p5: u64, p6: u64, p7: u64, idx: usize) -> u64 {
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

const SENTINEL: u32 = 0x8000;
const SENTINEL_LINE: [u32; 4] = [0x8000_8000; 4];

/// bf16 bits of one own element, `-0.0` mapped to `+0.0` (the sentinel is never real data).
#[inline(always)]
fn bf16_wire(x: f32) -> u32 {
    let b = math::f32_to_bf16_bits(x) as u32;
    if b == SENTINEL {
        0
    } else {
        b
    }
}

/// Own 8 elements of line `i` packed as 4 bf16 pairs (`+0.0` past `n`).
#[inline(always)]
unsafe fn own_line(buf: *const f32, i: usize, n: usize) -> [u32; 4] {
    let e = i * 8;
    let v = |k: usize| if e + k < n { *buf.add(e + k) } else { 0.0 };
    let pair = |k: usize| bf16_wire(v(k)) | (bf16_wire(v(k + 1)) << 16);
    [pair(0), pair(2), pair(4), pair(6)]
}

#[inline(always)]
fn has_sentinel(v: [u32; 4]) -> bool {
    let mut any = false;
    u8_unroll!(k, 4, {
        any |= (v[k] & 0xffff) == SENTINEL || (v[k] >> 16) == SENTINEL;
    });
    any
}

/// One-shot sentinel ("Lamport") BF16 all-reduce (`block = (256, 1, 1)`, any grid; all CTAs must
/// be co-resident since they spin on peers).
///
/// `p*` are per-rank base pointers valid in this context. Line `i` (8 elements, 16 bytes) of
/// buffer `b`: host (`mode = 0`) rank `q`'s slot is `p_q + b * buf_stride + 16 i`; push (`mode = 1`)
/// rank `q`'s inbox from sender `s` is `p_q + b * buf_stride + s * sender_stride + 16 i`.
/// `ctr_u64` points at this rank's `[seq, finished_ctas, len0, len1, len2]` `u32` device counter.
/// `poll_ns`: `nanosleep` between failed polls.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ll_allreduce_bf16(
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
    ctr_u64: u64,
    buf_stride: u64,
    sender_stride: u64,
    mode: u32,
    poll_ns: u32,
) {
    let tid = _thread_idx_x() as usize;
    let cta = _block_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let nthreads = n_ctas * _block_dim_x() as usize;
    let gtid = cta * _block_dim_x() as usize + tid;
    let wu = w as usize;
    let ru = rank as usize;
    let nu = n as usize;
    let lines = nu.div_ceil(8);
    let push = mode == 1;

    let ctr = ctr_u64 as *mut u32;
    let seq = ld_volatile_u32(ctr);
    let b = (seq % 3) as usize;
    let c = (b + 1) % 3;
    let stale_lines = (ld_volatile_u32(ctr.add(2 + c)) as usize).div_ceil(8);
    let cur_off = (b as u64) * buf_stride;
    let arm_off = (c as u64) * buf_stride;
    let buf = own_buf.add(buf_off as usize) as *const f32;
    let own_base = pick(p0, p1, p2, p3, p4, p5, p6, p7, ru);

    // Phase 0: re-arm buffer `c` (written at step `seq - 2`, read by everyone by now).
    let mut i = gtid;
    while i < stale_lines {
        let off = (i * 16) as u64;
        if push {
            u8_unroll!(s, wu, {
                if s != ru {
                    st_volatile_v4(own_base + arm_off + (s as u64) * sender_stride + off, SENTINEL_LINE);
                }
            });
        } else {
            st_volatile_v4(own_base + arm_off + off, SENTINEL_LINE);
        }
        i += nthreads;
    }
    core::arch::asm!("membar.sys;", options(nostack));

    // Phase 1: publish this step's bf16 partial into buffer `b`.
    let mut i = gtid;
    while i < lines {
        let line = own_line(buf, i, nu);
        let off = (i * 16) as u64;
        if push {
            let s_off = cur_off + (ru as u64) * sender_stride + off;
            u8_unroll!(q, wu, {
                if q != ru {
                    st_volatile_v4(pick(p0, p1, p2, p3, p4, p5, p6, p7, q) + s_off, line);
                }
            });
        } else {
            st_volatile_v4(own_base + cur_off + off, line);
        }
        i += nthreads;
    }

    // Phase 2: poll every peer's line until no lane holds the sentinel, then reduce in `0..w` order.
    let mut i = gtid;
    while i < lines {
        let off = (i * 16) as u64;
        let mut v = [[0u32; 4]; 8];
        u8_unroll!(p, wu, {
            if p != ru {
                let src = if push {
                    own_base + cur_off + (p as u64) * sender_stride + off
                } else {
                    pick(p0, p1, p2, p3, p4, p5, p6, p7, p) + cur_off + off
                };
                v[p] = ld_volatile_v4(src);
            }
        });
        let own = own_line(buf, i, nu);
        let mut s = [0.0f32; 8];
        u8_unroll!(p, wu, {
            let d = if p == ru {
                own
            } else {
                let src = if push {
                    own_base + cur_off + (p as u64) * sender_stride + off
                } else {
                    pick(p0, p1, p2, p3, p4, p5, p6, p7, p) + cur_off + off
                };
                while has_sentinel(v[p]) {
                    backoff(poll_ns);
                    v[p] = ld_volatile_v4(src);
                }
                v[p]
            };
            u8_unroll!(k, 4, {
                s[2 * k] += f32::from_bits(d[k] << 16);
                s[2 * k + 1] += f32::from_bits(d[k] & 0xffff_0000);
            });
        });
        let e = i * 8;
        let out = own_buf.add(buf_off as usize);
        u8_unroll!(k, 8, {
            if e + k < nu {
                *out.add(e + k) = s[k];
            }
        });
        i += nthreads;
    }

    // Record what buffer `b` now holds (re-armed at step `seq + 2`) and bump the step counter
    // once every CTA is done; the kernel boundary publishes both to the next launch.
    _syncthreads();
    if tid == 0 {
        let fin_ptr = ctr.add(1);
        let old: u32;
        core::arch::asm!(
            "atom.add.u32 {old}, [{ptr}], 1;",
            old = out(reg32) old,
            ptr = in(reg64) fin_ptr,
            options(nostack),
        );
        if old as usize == n_ctas - 1 {
            *fin_ptr = 0;
            *ctr.add(2 + b) = n;
            // `u32::MAX` is a multiple of 3, so wrapping there keeps the `seq % 3` cycle intact.
            *ctr = if seq + 1 == u32::MAX { 0 } else { seq + 1 };
        }
    }
}

/// Two-shot sentinel BF16 all-reduce (`block = (256, 1, 1)`, any grid, all CTAs co-resident):
/// the TensorRT-LLM lamport `twoShotAllReduceKernel` shape (reduce-scatter + all-gather) with
/// data-as-flag polling in both stages. Every rank moves `2 (w - 1) / w` of the message instead of
/// `w - 1` copies.
///
/// Two transports (`mode`):
/// * `0` = pinned host: rank `q`'s slot in buffer `b` is `p_q + b * buf_stride` with partial lines
///   at `+ 16 i` and reduced lines at `+ r_off + 16 i` (owner writes `[q * seg, (q + 1) * seg)`).
/// * `1` = peer VRAM push (0 PCIe reads, 0 flag barriers): rank `q`'s Stage-1 inbox from sender
///   `s` is `p_q + b * buf_stride + s * sender_stride + 16 * (i - q * seg)`, and its Stage-2
///   inbox is `p_q + b * buf_stride + r_off + 16 i`. Scatter writes iterate outer-over-peer so
///   every warp emits contiguous PCIe Posted Write bursts.
///
/// `ctr_u64`: `[seq, finished_ctas, len0, len1, len2]`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ll_allreduce_2stage_bf16(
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
    ctr_u64: u64,
    buf_stride: u64,
    r_off: u64,
    sender_stride: u64,
    mode: u32,
    poll_ns: u32,
) {
    let tid = _thread_idx_x() as usize;
    let cta = _block_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let nthreads = n_ctas * _block_dim_x() as usize;
    let gtid = cta * _block_dim_x() as usize + tid;
    let wu = w as usize;
    let ru = rank as usize;
    let nu = n as usize;
    let lines = nu.div_ceil(8);
    // `max(1)`s let LLVM prove the divisors non-zero (no panic call in the entry).
    let wd = wu.max(1);
    let seg = lines.div_ceil(wd).max(1);
    let push = mode == 1;

    let ctr = ctr_u64 as *mut u32;
    let seq = ld_volatile_u32(ctr);
    let b = (seq % 3) as usize;
    let c = (b + 1) % 3;
    let stale_lines = (ld_volatile_u32(ctr.add(2 + c)) as usize).div_ceil(8);
    let stale_seg = stale_lines.div_ceil(wd);
    let cur_off = (b as u64) * buf_stride;
    let arm_off = (c as u64) * buf_stride;
    let buf = own_buf.add(buf_off as usize) as *const f32;
    let out = own_buf.add(buf_off as usize);
    let own_base = pick(p0, p1, p2, p3, p4, p5, p6, p7, ru);

    // Phase 0: re-arm buffer `c` — partial lines (or local Stage-1 inboxes) and Stage-2 slot.
    let (sa, sb) = ((ru * stale_seg).min(stale_lines), ((ru + 1) * stale_seg).min(stale_lines));
    if push {
        let stale_cnt = sb - sa;
        let mut li = gtid;
        while li < stale_cnt {
            let off = (li * 16) as u64;
            u8_unroll!(s, wu, {
                if s != ru {
                    st_wt_v4(own_base + arm_off + (s as u64) * sender_stride + off, SENTINEL_LINE);
                }
            });
            li += nthreads;
        }
        let mut i = gtid;
        while i < stale_lines {
            if i < sa || i >= sb {
                st_wt_v4(own_base + arm_off + r_off + (i * 16) as u64, SENTINEL_LINE);
            }
            i += nthreads;
        }
    } else {
        let mut i = gtid;
        while i < stale_lines {
            st_volatile_v4(own_base + arm_off + (i * 16) as u64, SENTINEL_LINE);
            if i >= sa && i < sb {
                st_volatile_v4(own_base + arm_off + r_off + (i * 16) as u64, SENTINEL_LINE);
            }
            i += nthreads;
        }
    }
    core::arch::asm!("membar.sys;", options(nostack));

    // Phase 1: publish the bf16 partial (peers only read their own segment of it).
    let (ma, mb) = ((ru * seg).min(lines), ((ru + 1) * seg).min(lines));
    if push {
        // Outer loop over destination peer `q` so each warp emits contiguous PCIe posted writes.
        u8_unroll!(q, wu, {
            if q != ru {
                let (qa, qb) = ((q * seg).min(lines), ((q + 1) * seg).min(lines));
                let qcnt = qb - qa;
                let dst_base = pick(p0, p1, p2, p3, p4, p5, p6, p7, q) + cur_off + (ru as u64) * sender_stride;
                let mut li = gtid;
                while li < qcnt {
                    st_wt_v4(dst_base + (li * 16) as u64, own_line(buf, qa + li, nu));
                    li += nthreads;
                }
            }
        });
    } else {
        let mut i = gtid;
        while i < lines {
            if i < ma || i >= mb {
                st_volatile_v4(own_base + cur_off + (i * 16) as u64, own_line(buf, i, nu));
            }
            i += nthreads;
        }
    }

    // Phase 2: reduce-scatter — sum this rank's segment over all ranks, publish it as bf16.
    let own_cnt = mb - ma;
    let mut li = gtid;
    while li < own_cnt {
        let i = ma + li;
        let off = (i * 16) as u64;
        let loff = (li * 16) as u64;
        let mut v = [[0u32; 4]; 8];
        u8_unroll!(p, wu, {
            if p != ru {
                let src = if push {
                    own_base + cur_off + (p as u64) * sender_stride + loff
                } else {
                    pick(p0, p1, p2, p3, p4, p5, p6, p7, p) + cur_off + off
                };
                v[p] = if push { ld_cv_v4(src) } else { ld_volatile_v4(src) };
            }
        });
        let own = own_line(buf, i, nu);
        let mut s = [0.0f32; 8];
        u8_unroll!(p, wu, {
            let d = if p == ru {
                own
            } else {
                let src = if push {
                    own_base + cur_off + (p as u64) * sender_stride + loff
                } else {
                    pick(p0, p1, p2, p3, p4, p5, p6, p7, p) + cur_off + off
                };
                while has_sentinel(v[p]) {
                    backoff(poll_ns);
                    v[p] = if push { ld_cv_v4(src) } else { ld_volatile_v4(src) };
                }
                v[p]
            };
            u8_unroll!(k, 4, {
                s[2 * k] += f32::from_bits(d[k] << 16);
                s[2 * k + 1] += f32::from_bits(d[k] & 0xffff_0000);
            });
        });
        let mut red = [0u32; 4];
        u8_unroll!(k, 4, {
            red[k] = bf16_wire(s[2 * k]) | (bf16_wire(s[2 * k + 1]) << 16);
        });
        if push {
            u8_unroll!(q, wu, {
                if q != ru {
                    st_wt_v4(pick(p0, p1, p2, p3, p4, p5, p6, p7, q) + cur_off + r_off + off, red);
                }
            });
        } else {
            st_volatile_v4(own_base + cur_off + r_off + off, red);
        }
        let e = i * 8;
        u8_unroll!(k, 4, {
            if e + 2 * k < nu {
                *out.add(e + 2 * k) = f32::from_bits(red[k] << 16);
            }
            if e + 2 * k + 1 < nu {
                *out.add(e + 2 * k + 1) = f32::from_bits(red[k] & 0xffff_0000);
            }
        });
        li += nthreads;
    }

    // Phase 3: all-gather — poll each other segment's reduced lines from its owner (or local Stage-2 inbox).
    let mut i = gtid;
    while i < lines {
        if i < ma || i >= mb {
            let src = if push {
                own_base + cur_off + r_off + (i * 16) as u64
            } else {
                pick(p0, p1, p2, p3, p4, p5, p6, p7, i / seg) + cur_off + r_off + (i * 16) as u64
            };
            let mut d = if push { ld_cv_v4(src) } else { ld_volatile_v4(src) };
            while has_sentinel(d) {
                backoff(poll_ns);
                d = if push { ld_cv_v4(src) } else { ld_volatile_v4(src) };
            }
            let e = i * 8;
            u8_unroll!(k, 4, {
                if e + 2 * k < nu {
                    *out.add(e + 2 * k) = f32::from_bits(d[k] << 16);
                }
                if e + 2 * k + 1 < nu {
                    *out.add(e + 2 * k + 1) = f32::from_bits(d[k] & 0xffff_0000);
                }
            });
        }
        i += nthreads;
    }

    _syncthreads();
    if tid == 0 {
        let fin_ptr = ctr.add(1);
        let old: u32;
        core::arch::asm!(
            "atom.add.u32 {old}, [{ptr}], 1;",
            old = out(reg32) old,
            ptr = in(reg64) fin_ptr,
            options(nostack),
        );
        if old as usize == n_ctas - 1 {
            *fin_ptr = 0;
            *ctr.add(2 + b) = n;
            *ctr = if seq + 1 == u32::MAX { 0 } else { seq + 1 };
        }
    }
}

/// Two-shot sentinel ("Lamport") Q8 all-reduce (`block = (256, 1, 1)`, any grid `<= ceil(seg / 256)`,
/// all CTAs co-resident): reduce-scatter + all-gather packing **14 elements per 16-byte line**
/// (`1.143 B/elem` = **1.75x fewer PCIe bytes** than `ll_allreduce_2stage_bf16`) with per-line
/// `0x80` sentinel polling in both stages (zero flag barriers, 100% CUDA-graph replayable).
///
/// Every rank accumulates its owned segment in canonical `0..w` order and broadcasts the quantized
/// reduced line, so all ranks produce bit-identical `f32` outputs.
///
/// Two transports (`mode`):
/// * `0` = pinned host: rank `q`'s slot in buffer `b` is `p_q + b * buf_stride` with partial lines
///   at `+ 16 i` and reduced lines at `+ r_off + 16 i`.
/// * `1` = peer VRAM push (0 PCIe reads): rank `q`'s Stage-1 inbox from sender `s` is
///   `p_q + b * buf_stride + s * sender_stride + 16 * (i - q * seg)` and its Stage-2 inbox is
///   `p_q + b * buf_stride + r_off + 16 i`.
///
/// `ctr_u64`: `[seq, finished_ctas, len0, len1, len2]`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ll_allreduce_2stage_q8(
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
    ctr_u64: u64,
    buf_stride: u64,
    r_off: u64,
    sender_stride: u64,
    mode: u32,
    poll_ns: u32,
) {
    let tid = _thread_idx_x() as usize;
    let cta = _block_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let nthreads = n_ctas * _block_dim_x() as usize;
    let gtid = cta * _block_dim_x() as usize + tid;
    let wu = w as usize;
    let ru = rank as usize;
    let nu = n as usize;
    let lines = nu.div_ceil(Q8_LINE_ELEMS);
    let wd = wu.max(1);
    let seg = lines.div_ceil(wd).max(1);
    let push = mode == 1;

    let ctr = ctr_u64 as *mut u32;
    let seq = ld_volatile_u32(ctr);
    let b = (seq % 3) as usize;
    let c = (b + 1) % 3;
    let stale_lines = (ld_volatile_u32(ctr.add(2 + c)) as usize).div_ceil(Q8_LINE_ELEMS);
    let stale_seg = stale_lines.div_ceil(wd);
    let cur_off = (b as u64) * buf_stride;
    let arm_off = (c as u64) * buf_stride;
    let buf = own_buf.add(buf_off as usize) as *const f32;
    let out = own_buf.add(buf_off as usize);
    let own_base = pick(p0, p1, p2, p3, p4, p5, p6, p7, ru);

    // Phase 0: re-arm buffer `c` (written at step `seq - 2`). `_syncthreads()` ensures every thread
    // in this CTA finishes re-arming even when `stale_lines > lines` before any thread publishes.
    let (sa, sb) = ((ru * stale_seg).min(stale_lines), ((ru + 1) * stale_seg).min(stale_lines));
    if push {
        let stale_cnt = sb - sa;
        // Outer loop over sender `s` so each warp emits contiguous local re-arm bursts.
        let mut s = 0usize;
        while s < wu {
            if s != ru {
                let dst = own_base + arm_off + (s as u64) * sender_stride;
                let mut li = gtid;
                while li < stale_cnt {
                    st_wt_v4(dst + (li * 16) as u64, Q8_SENT_LINE);
                    li += nthreads;
                }
            }
            s += 1;
        }
        let mut i = gtid;
        while i < stale_lines {
            if i < sa || i >= sb {
                st_wt_v4(own_base + arm_off + r_off + (i * 16) as u64, Q8_SENT_LINE);
            }
            i += nthreads;
        }
    } else {
        let mut i = gtid;
        while i < stale_lines {
            if i < sa || i >= sb {
                st_volatile_v4(own_base + arm_off + (i * 16) as u64, Q8_SENT_LINE);
            } else {
                st_volatile_v4(own_base + arm_off + r_off + (i * 16) as u64, Q8_SENT_LINE);
            }
            i += nthreads;
        }
    }
    _syncthreads();
    core::arch::asm!("membar.sys;", options(nostack));

    // Phase 1: publish this rank's Q8 partials (outer-over-peer loop in push mode avoids 8x PTX
    // code duplication of `own_q8_14_line` while preserving contiguous PCIe posted-write bursts).
    let (ma, mb) = ((ru * seg).min(lines), ((ru + 1) * seg).min(lines));
    if push {
        let mut q = 0usize;
        while q < wu {
            if q != ru {
                let (qa, qb) = ((q * seg).min(lines), ((q + 1) * seg).min(lines));
                let qcnt = qb - qa;
                let dst_base = pick(p0, p1, p2, p3, p4, p5, p6, p7, q) + cur_off + (ru as u64) * sender_stride;
                let mut li = gtid;
                while li < qcnt {
                    st_wt_v4(dst_base + (li * 16) as u64, own_q8_14_line(buf, qa + li, nu));
                    li += nthreads;
                }
            }
            q += 1;
        }
    } else {
        let mut i = gtid;
        while i < lines {
            if i < ma || i >= mb {
                st_volatile_v4(own_base + cur_off + (i * 16) as u64, own_q8_14_line(buf, i, nu));
            }
            i += nthreads;
        }
    }

    // Phase 2: reduce-scatter — poll peers for our segment, sum in canonical `0..w` order, publish Q8.
    let own_cnt = mb - ma;
    let mut li = gtid;
    while li < own_cnt {
        let i = ma + li;
        let off = (i * 16) as u64;
        let loff = (li * 16) as u64;
        let mut v = [[0u32; 4]; 8];
        u8_unroll!(p, wu, {
            if p != ru {
                let src = if push {
                    own_base + cur_off + (p as u64) * sender_stride + loff
                } else {
                    pick(p0, p1, p2, p3, p4, p5, p6, p7, p) + cur_off + off
                };
                v[p] = if push { ld_cv_v4(src) } else { ld_volatile_v4(src) };
            }
        });
        let own = own_q8_14_line(buf, i, nu);
        let mut s = [0.0f32; 14];
        u8_unroll!(p, wu, {
            let d = if p == ru {
                own
            } else {
                let src = if push {
                    own_base + cur_off + (p as u64) * sender_stride + loff
                } else {
                    pick(p0, p1, p2, p3, p4, p5, p6, p7, p) + cur_off + off
                };
                while has_q8_sentinel(v[p]) {
                    backoff(poll_ns);
                    v[p] = if push { ld_cv_v4(src) } else { ld_volatile_v4(src) };
                }
                v[p]
            };
            q8_14_add_line(&mut s, d);
        });
        let red = pack_q8_14(s);
        if push {
            u8_unroll!(q, wu, {
                if q != ru {
                    st_wt_v4(pick(p0, p1, p2, p3, p4, p5, p6, p7, q) + cur_off + r_off + off, red);
                }
            });
        } else {
            st_volatile_v4(own_base + cur_off + r_off + off, red);
        }
        store_q8_14_to_f32(out, i, nu, red);
        li += nthreads;
    }

    // Phase 3: all-gather — poll every other segment's reduced Q8 lines and dequantize.
    let mut i = gtid;
    while i < lines {
        if i < ma || i >= mb {
            let src = if push {
                own_base + cur_off + r_off + (i * 16) as u64
            } else {
                pick(p0, p1, p2, p3, p4, p5, p6, p7, i / seg) + cur_off + r_off + (i * 16) as u64
            };
            let mut d = if push { ld_cv_v4(src) } else { ld_volatile_v4(src) };
            while has_q8_sentinel(d) {
                backoff(poll_ns);
                d = if push { ld_cv_v4(src) } else { ld_volatile_v4(src) };
            }
            store_q8_14_to_f32(out, i, nu, d);
        }
        i += nthreads;
    }

    _syncthreads();
    if tid == 0 {
        let fin_ptr = ctr.add(1);
        let old: u32;
        core::arch::asm!(
            "atom.add.u32 {old}, [{ptr}], 1;",
            old = out(reg32) old,
            ptr = in(reg64) fin_ptr,
            options(nostack),
        );
        if old as usize == n_ctas - 1 {
            *fin_ptr = 0;
            *ctr.add(2 + b) = n;
            *ctr = if seq + 1 == u32::MAX { 0 } else { seq + 1 };
        }
    }
}

// ============================================================================
// Pipelined SM-Push P2P Ring All-Reduce (NCCL Ring-Simple style, zero host RAM)
// ============================================================================
//
// Per-GPU VRAM ring buffer (`cuMemAlloc_v2`, 8,400,896 B = ~8.01 MiB, peer-mapped across all GPUs):
//   [0 .. 8,388,608) : data slots `[RING_MAX_CTAS = 32][RING_SLOTS = 4][64 KiB]`
//                      - `p2p_ring_q8`   : `[0..64 KiB)` 14-elem Q8 lines (4,096 lines = 57,344 elems).
//                      - `p2p_ring_bf16` : `[0..64 KiB)` 8-elem bf16 lines (4,096 lines = 32,768 elems).
//   [8,388,608 .. +4096) : `recv_ready[32]` (`128 B` stride; written by `prev`, polled locally)
//   [8,392,704 .. +4096) : `recv_done[32]`  (`128 B` stride; written by `next`, polled locally)
//   [8,396,800 .. +4096) : `step_ctr[32]`   (`128 B` stride; local CTA persistent step counter)
//
// Every CTA `c` is an independent ring channel with its own flags and step counter, so arbitrary
// message sizes and CTA counts interleave cleanly and launches are 100% CUDA-graph replayable.
// When `bidir != 0`, even CTAs run clockwise (`g -> (g+1)%w`) and odd CTAs run counter-clockwise
// (`g -> (g+w-1)%w`, virtual rank `w - 1 - g`), spreading cross-NUMA / cross-root-port traffic
// evenly across both ring neighbors with zero extra flags or cross-CTA synchronization.
// All cross-GPU traffic is 100% 32-thread coalesced 128-bit PCIe Posted Writes (`st.global.wt.v4`)
// and all polling/reads execute 100% in local VRAM (`ld.global.cv`).

const RING_SLOTS: u32 = 4;
const RING_SLOT_BYTES: u64 = 65_536;
const RING_FLAGS_OFF: u64 = 8_388_608;
const RING_READY_OFF: u64 = RING_FLAGS_OFF;
const RING_DONE_OFF: u64 = RING_FLAGS_OFF + 4_096;
const RING_STEP_OFF: u64 = RING_FLAGS_OFF + 8_192;
const RING_Q8_CHUNK_LINES: usize = 4096; // 57,344 f32 elems = 64 KiB Q8 (14 elems / 16 B line)
const RING_BF16_CHUNK_LINES: usize = 4096; // 32,768 f32 elems = 64 KiB bf16

#[inline(always)]
fn ring_slot_ptr(base: u64, cta: usize, step: u32) -> u64 {
    base + ((cta * (RING_SLOTS as usize) + (step & (RING_SLOTS - 1)) as usize) as u64) * RING_SLOT_BYTES
}

#[inline(always)]
unsafe fn ring_wait_credit(own_done: u64, step: u32, tid: usize, poll_ns: u32) {
    if step >= RING_SLOTS {
        let need = step - RING_SLOTS + 1;
        if tid == 0 {
            while ld_cv_u32(own_done) < need {
                backoff(poll_ns);
            }
        }
        _syncthreads();
    }
}

#[inline(always)]
unsafe fn ring_wait_ready(own_ready: u64, step: u32, tid: usize, poll_ns: u32) {
    let want = step + 1;
    if tid == 0 {
        while ld_cv_u32(own_ready) < want {
            backoff(poll_ns);
        }
        core::arch::asm!("membar.gl;", options(nostack));
    }
    _syncthreads();
}

/// Pipelined SM-push P2P Ring Q8 all-reduce (`block = (256, 1, 1)`, `1 <= grid <= 32`, any `n`).
///
/// Packs 14 elements per 16-byte line (`1.143 B/elem`), staging `own_buf` reads/writes cooperatively
/// through per-warp shared memory (100% coalesced 128B global transactions, zero stride-56B
/// amplification). Supports optional dual-ring bidirectional mode (`bidir != 0`: even CTAs CW,
/// odd CTAs CCW). Every rank ends with bit-identical `f32` outputs.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn p2p_ring_q8(
    own_buf: *mut f32,
    buf_off: u32,
    own_base: u64,
    next_base_cw: u64,
    prev_base_cw: u64,
    rank: u32,
    w: u32,
    n: u32,
    poll_ns: u32,
    bidir: u32,
) {
    let smem_base: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 p2p_ring_q8_smem[14336];",
        "mov.u32 {0}, p2p_ring_q8_smem;",
        out(reg32) smem_base,
    );
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let w_smem = smem_base + (warp as u32) * (448 * 4);
    let cta = _block_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let bdim = _block_dim_x() as usize;
    let wu = (w as usize).max(2);
    let ccw = bidir != 0 && (cta & 1) != 0;
    let ru = if ccw { wu - 1 - (rank as usize) } else { rank as usize };
    let (next_base, prev_base) = if ccw { (prev_base_cw, next_base_cw) } else { (next_base_cw, prev_base_cw) };
    let nu = n as usize;
    let n_lines = nu.div_ceil(Q8_LINE_ELEMS);
    let cta_a = (cta * n_lines) / n_ctas;
    let cta_b = ((cta + 1) * n_lines) / n_ctas;
    let cta_lines = cta_b - cta_a;
    if cta_lines == 0 {
        return;
    }

    let max_seg_lines = cta_lines.div_ceil(wu);
    let n_sub = max_seg_lines.div_ceil(RING_Q8_CHUNK_LINES);
    let buf = own_buf.add(buf_off as usize);

    let flag_off = (cta as u64) * 128;
    let own_ready = own_base + RING_READY_OFF + flag_off;
    let own_done = own_base + RING_DONE_OFF + flag_off;
    let own_step = own_base + RING_STEP_OFF + flag_off;
    let next_ready = next_base + RING_READY_OFF + flag_off;
    let prev_done = prev_base + RING_DONE_OFF + flag_off;

    let mut step = ld_cv_u32(own_step);

    let mut m = 0usize;
    while m < n_sub {
        // Prologue: quantize own initial segment `ru` and push 128-bit coalesced lines to `next`.
        ring_wait_credit(own_done, step, tid, poll_ns);
        {
            let seg_a = cta_a + (ru * cta_lines) / wu;
            let seg_b = cta_a + ((ru + 1) * cta_lines) / wu;
            let sub_a = (seg_a + m * RING_Q8_CHUNK_LINES).min(seg_b);
            let sub_b = (seg_a + (m + 1) * RING_Q8_CHUNK_LINES).min(seg_b);
            let cnt = sub_b - sub_a;
            let dst_slot = ring_slot_ptr(next_base, cta, step);
            let mut l_base = warp * 32;
            while l_base < cnt {
                let l = l_base + lane;
                let base_line = sub_a + l_base;
                let base_e = base_line * Q8_LINE_ELEMS;
                if l_base + 32 <= cnt && base_e + 448 <= nu {
                    let x = load_own_14_coop(w_smem, buf, base_e, lane);
                    st_wt_v4(dst_slot + (l * 16) as u64, pack_q8_14(x));
                } else if l < cnt {
                    st_wt_v4(dst_slot + (l * 16) as u64, own_q8_14_line(buf, sub_a + l, nu));
                }
                l_base += bdim;
            }
        }
        _syncthreads();
        if tid == 0 {
            core::arch::asm!("membar.sys;", options(nostack));
            st_wt_u32(next_ready, step + 1);
        }

        // Reduce-Scatter (`w - 1` hops).
        let mut h = 0usize;
        while h < wu - 1 {
            ring_wait_ready(own_ready, step, tid, poll_ns);
            ring_wait_credit(own_done, step + 1, tid, poll_ns);
            let s_in = (ru + wu - 1 - h) % wu;
            let seg_a = cta_a + (s_in * cta_lines) / wu;
            let seg_b = cta_a + ((s_in + 1) * cta_lines) / wu;
            let sub_a = (seg_a + m * RING_Q8_CHUNK_LINES).min(seg_b);
            let sub_b = (seg_a + (m + 1) * RING_Q8_CHUNK_LINES).min(seg_b);
            let cnt = sub_b - sub_a;
            let src_slot = ring_slot_ptr(own_base, cta, step);
            let dst_slot = ring_slot_ptr(next_base, cta, step + 1);
            let is_final = h == wu - 2;
            let mut l_base = warp * 32;
            while l_base < cnt {
                let l = l_base + lane;
                let base_line = sub_a + l_base;
                let base_e = base_line * Q8_LINE_ELEMS;
                if l_base + 32 <= cnt && base_e + 448 <= nu {
                    let d_in = ld_cv_v4(src_slot + (l * 16) as u64);
                    let mut acc = load_own_14_coop(w_smem, buf, base_e, lane);
                    q8_14_add_line(&mut acc, d_in);
                    let out_v = pack_q8_14(acc);
                    st_wt_v4(dst_slot + (l * 16) as u64, out_v);
                    if is_final {
                        store_q8_14_coop(w_smem, buf, base_e, lane, out_v);
                    }
                } else if l < cnt {
                    let d_in = ld_cv_v4(src_slot + (l * 16) as u64);
                    let line = sub_a + l;
                    let mut acc = load_own_14(buf, line, nu);
                    q8_14_add_line(&mut acc, d_in);
                    let out_v = pack_q8_14(acc);
                    st_wt_v4(dst_slot + (l * 16) as u64, out_v);
                    if is_final {
                        store_q8_14_to_f32(buf, line, nu, out_v);
                    }
                }
                l_base += bdim;
            }
            _syncthreads();
            if tid == 0 {
                core::arch::asm!("membar.sys;", options(nostack));
                st_wt_u32(next_ready, step + 2);
                st_wt_u32(prev_done, step + 1);
            }
            step += 1;
            h += 1;
        }

        // All-Gather (`w - 1` hops): forward raw Q8 lines without re-quantizing, then dequantize.
        let mut h = 0usize;
        while h < wu - 1 {
            ring_wait_ready(own_ready, step, tid, poll_ns);
            let fwd = h < wu - 2;
            if fwd {
                ring_wait_credit(own_done, step + 1, tid, poll_ns);
            }
            let s_in = (ru + wu - h) % wu;
            let seg_a = cta_a + (s_in * cta_lines) / wu;
            let seg_b = cta_a + ((s_in + 1) * cta_lines) / wu;
            let sub_a = (seg_a + m * RING_Q8_CHUNK_LINES).min(seg_b);
            let sub_b = (seg_a + (m + 1) * RING_Q8_CHUNK_LINES).min(seg_b);
            let cnt = sub_b - sub_a;
            let src_slot = ring_slot_ptr(own_base, cta, step);
            let dst_slot = ring_slot_ptr(next_base, cta, step + 1);
            let mut l_base = warp * 32;
            while l_base < cnt {
                let l = l_base + lane;
                let base_line = sub_a + l_base;
                let base_e = base_line * Q8_LINE_ELEMS;
                if l_base + 32 <= cnt && base_e + 448 <= nu {
                    let d_in = ld_cv_v4(src_slot + (l * 16) as u64);
                    if fwd {
                        st_wt_v4(dst_slot + (l * 16) as u64, d_in);
                    }
                    store_q8_14_coop(w_smem, buf, base_e, lane, d_in);
                } else if l < cnt {
                    let d_in = ld_cv_v4(src_slot + (l * 16) as u64);
                    if fwd {
                        st_wt_v4(dst_slot + (l * 16) as u64, d_in);
                    }
                    store_q8_14_to_f32(buf, sub_a + l, nu, d_in);
                }
                l_base += bdim;
            }
            _syncthreads();
            if tid == 0 {
                if fwd {
                    core::arch::asm!("membar.sys;", options(nostack));
                    st_wt_u32(next_ready, step + 2);
                }
                st_wt_u32(prev_done, step + 1);
            }
            step += 1;
            h += 1;
        }

        m += 1;
    }

    if tid == 0 {
        st_wt_u32(own_step, step);
    }
}

#[inline(always)]
unsafe fn pack_own_bf16x8(buf: *const f32, line: usize, nu: usize) -> [u32; 4] {
    let e = line * 8;
    let v = |k: usize| if e + k < nu { *buf.add(e + k) } else { 0.0 };
    let pair = |k: usize| (math::f32_to_bf16_bits(v(k)) as u32) | ((math::f32_to_bf16_bits(v(k + 1)) as u32) << 16);
    [pair(0), pair(2), pair(4), pair(6)]
}

#[inline(always)]
unsafe fn store_bf16x8_to_f32(buf: *mut f32, line: usize, nu: usize, d: [u32; 4]) {
    let e = line * 8;
    u8_unroll!(k, 4, {
        if e + 2 * k < nu {
            *buf.add(e + 2 * k) = f32::from_bits(d[k] << 16);
        }
        if e + 2 * k + 1 < nu {
            *buf.add(e + 2 * k + 1) = f32::from_bits(d[k] & 0xffff_0000);
        }
    });
}

/// Pipelined SM-push P2P Ring BF16 all-reduce (`block = (256, 1, 1)`, `1 <= grid <= 32`, any `n`).
///
/// Shares the exact same `8.01 MiB`/GPU ring buffer & flag layout as `p2p_ring_q8`, transferring
/// `2.0 B/elem` (bf16) via 128-bit `st.global.wt.v4.u32` PCIe Posted Writes with warp-coalesced
/// shared-memory staging, optional bidirectional dual-ring (`bidir != 0`), bit-identical outputs
/// across all ranks, and full CUDA-graph replayability.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn p2p_ring_bf16(
    own_buf: *mut f32,
    buf_off: u32,
    own_base: u64,
    next_base_cw: u64,
    prev_base_cw: u64,
    rank: u32,
    w: u32,
    n: u32,
    poll_ns: u32,
    bidir: u32,
) {
    let smem_base: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 p2p_ring_bf16_smem[8192];",
        "mov.u32 {0}, p2p_ring_bf16_smem;",
        out(reg32) smem_base,
    );
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let w_smem = smem_base + (warp as u32) * (256 * 4);
    let cta = _block_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let bdim = _block_dim_x() as usize;
    let wu = (w as usize).max(2);
    let ccw = bidir != 0 && (cta & 1) != 0;
    let ru = if ccw { wu - 1 - (rank as usize) } else { rank as usize };
    let (next_base, prev_base) = if ccw { (prev_base_cw, next_base_cw) } else { (next_base_cw, prev_base_cw) };
    let nu = n as usize;
    let n_lines = nu.div_ceil(8);
    let cta_a = (cta * n_lines) / n_ctas;
    let cta_b = ((cta + 1) * n_lines) / n_ctas;
    let cta_lines = cta_b - cta_a;
    if cta_lines == 0 {
        return;
    }

    let max_seg_lines = cta_lines.div_ceil(wu);
    let n_sub = max_seg_lines.div_ceil(RING_BF16_CHUNK_LINES);
    let buf = own_buf.add(buf_off as usize);

    let flag_off = (cta as u64) * 128;
    let own_ready = own_base + RING_READY_OFF + flag_off;
    let own_done = own_base + RING_DONE_OFF + flag_off;
    let own_step = own_base + RING_STEP_OFF + flag_off;
    let next_ready = next_base + RING_READY_OFF + flag_off;
    let prev_done = prev_base + RING_DONE_OFF + flag_off;

    let mut step = ld_cv_u32(own_step);

    let mut m = 0usize;
    while m < n_sub {
        // Prologue: pack own segment `ru` to bf16 and push to `next` slot `step`.
        ring_wait_credit(own_done, step, tid, poll_ns);
        {
            let seg_a = cta_a + (ru * cta_lines) / wu;
            let seg_b = cta_a + ((ru + 1) * cta_lines) / wu;
            let sub_a = (seg_a + m * RING_BF16_CHUNK_LINES).min(seg_b);
            let sub_b = (seg_a + (m + 1) * RING_BF16_CHUNK_LINES).min(seg_b);
            let cnt = sub_b - sub_a;
            let dst_slot = ring_slot_ptr(next_base, cta, step);
            let mut l_base = warp * 32;
            while l_base < cnt {
                let l = l_base + lane;
                let base_e = (sub_a + l_base) * 8;
                if l_base + 32 <= cnt && base_e + 256 <= nu {
                    st_wt_v4(dst_slot + (l * 16) as u64, pack_own_bf16x8_coop(w_smem, buf, base_e, lane));
                } else if l < cnt {
                    st_wt_v4(dst_slot + (l * 16) as u64, pack_own_bf16x8(buf, sub_a + l, nu));
                }
                l_base += bdim;
            }
        }
        _syncthreads();
        if tid == 0 {
            core::arch::asm!("membar.sys;", options(nostack));
            st_wt_u32(next_ready, step + 1);
        }

        // Reduce-Scatter (`w - 1` hops).
        let mut h = 0usize;
        while h < wu - 1 {
            ring_wait_ready(own_ready, step, tid, poll_ns);
            ring_wait_credit(own_done, step + 1, tid, poll_ns);
            let s_in = (ru + wu - 1 - h) % wu;
            let seg_a = cta_a + (s_in * cta_lines) / wu;
            let seg_b = cta_a + ((s_in + 1) * cta_lines) / wu;
            let sub_a = (seg_a + m * RING_BF16_CHUNK_LINES).min(seg_b);
            let sub_b = (seg_a + (m + 1) * RING_BF16_CHUNK_LINES).min(seg_b);
            let cnt = sub_b - sub_a;
            let src_slot = ring_slot_ptr(own_base, cta, step);
            let dst_slot = ring_slot_ptr(next_base, cta, step + 1);
            let is_final = h == wu - 2;
            let mut l_base = warp * 32;
            while l_base < cnt {
                let l = l_base + lane;
                let base_e = (sub_a + l_base) * 8;
                if l_base + 32 <= cnt && base_e + 256 <= nu {
                    let d_in = ld_cv_v4(src_slot + (l * 16) as u64);
                    let a = load_own_8_coop(w_smem, buf, base_e, lane);
                    let mut out_v = [0u32; 4];
                    u8_unroll!(k, 4, {
                        let s0 = a[2 * k] + f32::from_bits(d_in[k] << 16);
                        let s1 = a[2 * k + 1] + f32::from_bits(d_in[k] & 0xffff_0000);
                        out_v[k] = (math::f32_to_bf16_bits(s0) as u32) | ((math::f32_to_bf16_bits(s1) as u32) << 16);
                    });
                    st_wt_v4(dst_slot + (l * 16) as u64, out_v);
                    if is_final {
                        store_bf16x8_coop(w_smem, buf, base_e, lane, out_v);
                    }
                } else if l < cnt {
                    let d_in = ld_cv_v4(src_slot + (l * 16) as u64);
                    let line = sub_a + l;
                    let e = line * 8;
                    let mut out_v = [0u32; 4];
                    u8_unroll!(k, 4, {
                        let a0 = if e + 2 * k < nu { *buf.add(e + 2 * k) } else { 0.0 };
                        let a1 = if e + 2 * k + 1 < nu { *buf.add(e + 2 * k + 1) } else { 0.0 };
                        let s0 = a0 + f32::from_bits(d_in[k] << 16);
                        let s1 = a1 + f32::from_bits(d_in[k] & 0xffff_0000);
                        out_v[k] = (math::f32_to_bf16_bits(s0) as u32) | ((math::f32_to_bf16_bits(s1) as u32) << 16);
                    });
                    st_wt_v4(dst_slot + (l * 16) as u64, out_v);
                    if is_final {
                        store_bf16x8_to_f32(buf, line, nu, out_v);
                    }
                }
                l_base += bdim;
            }
            _syncthreads();
            if tid == 0 {
                core::arch::asm!("membar.sys;", options(nostack));
                st_wt_u32(next_ready, step + 2);
                st_wt_u32(prev_done, step + 1);
            }
            step += 1;
            h += 1;
        }

        // All-Gather (`w - 1` hops).
        let mut h = 0usize;
        while h < wu - 1 {
            ring_wait_ready(own_ready, step, tid, poll_ns);
            let fwd = h < wu - 2;
            if fwd {
                ring_wait_credit(own_done, step + 1, tid, poll_ns);
            }
            let s_in = (ru + wu - h) % wu;
            let seg_a = cta_a + (s_in * cta_lines) / wu;
            let seg_b = cta_a + ((s_in + 1) * cta_lines) / wu;
            let sub_a = (seg_a + m * RING_BF16_CHUNK_LINES).min(seg_b);
            let sub_b = (seg_a + (m + 1) * RING_BF16_CHUNK_LINES).min(seg_b);
            let cnt = sub_b - sub_a;
            let src_slot = ring_slot_ptr(own_base, cta, step);
            let dst_slot = ring_slot_ptr(next_base, cta, step + 1);
            let mut l_base = warp * 32;
            while l_base < cnt {
                let l = l_base + lane;
                let base_e = (sub_a + l_base) * 8;
                if l_base + 32 <= cnt && base_e + 256 <= nu {
                    let d_in = ld_cv_v4(src_slot + (l * 16) as u64);
                    if fwd {
                        st_wt_v4(dst_slot + (l * 16) as u64, d_in);
                    }
                    store_bf16x8_coop(w_smem, buf, base_e, lane, d_in);
                } else if l < cnt {
                    let d_in = ld_cv_v4(src_slot + (l * 16) as u64);
                    if fwd {
                        st_wt_v4(dst_slot + (l * 16) as u64, d_in);
                    }
                    store_bf16x8_to_f32(buf, sub_a + l, nu, d_in);
                }
                l_base += bdim;
            }
            _syncthreads();
            if tid == 0 {
                if fwd {
                    core::arch::asm!("membar.sys;", options(nostack));
                    st_wt_u32(next_ready, step + 2);
                }
                st_wt_u32(prev_done, step + 1);
            }
            step += 1;
            h += 1;
        }

        m += 1;
    }

    if tid == 0 {
        st_wt_u32(own_step, step);
    }
}
