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
unsafe fn ld_cv_f32(ptr: u64) -> f32 {
    let out: f32;
    core::arch::asm!("ld.global.cv.f32 {r}, [{p}];", r = out(reg32) out, p = in(reg64) ptr, options(nostack));
    out
}

#[inline(always)]
unsafe fn st_wt_f32(ptr: u64, v: f32) {
    core::arch::asm!("st.global.wt.f32 [{p}], {v};", p = in(reg64) ptr, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn ld_volatile_u32(ptr: *const u32) -> u32 {
    let out: u32;
    core::arch::asm!("ld.volatile.global.u32 {r}, [{p}];", r = out(reg32) out, p = in(reg64) ptr, options(nostack));
    out
}

#[inline(always)]
unsafe fn shfl_down_u32(v: u32, d: u32) -> u32 {
    let out: u32;
    core::arch::asm!(
        "shfl.sync.down.b32 {o}, {v}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) out, v = in(reg32) v, d = in(reg32) d,
        options(nostack),
    );
    out
}

#[inline(always)]
unsafe fn shfl_idx_u32(v: u32, lane: u32) -> u32 {
    let out: u32;
    core::arch::asm!(
        "shfl.sync.idx.b32 {o}, {v}, {l}, 0x1f, 0xffffffff;",
        o = out(reg32) out, v = in(reg32) v, l = in(reg32) lane,
        options(nostack),
    );
    out
}

#[inline(always)]
unsafe fn shfl_idx_f32(v: f32, lane: u32) -> f32 {
    let out: f32;
    core::arch::asm!(
        "shfl.sync.idx.b32 {o}, {v}, {l}, 0x1f, 0xffffffff;",
        o = out(reg32) out, v = in(reg32) v, l = in(reg32) lane,
        options(nostack),
    );
    out
}

#[inline(always)]
unsafe fn warp_max_f32(mut v: f32) -> f32 {
    let mut s = 16u32;
    while s > 0 {
        let other: f32;
        core::arch::asm!(
            "shfl.sync.bfly.b32 {o}, {v}, {s}, 0x1f, 0xffffffff;",
            o = out(reg32) other, v = in(reg32) v, s = in(reg32) s,
            options(nostack),
        );
        if other > v {
            v = other;
        }
        s >>= 1;
    }
    v
}

/// Symmetric int8 quantization for one 32-element warp block (`d = amax / 127`).
#[inline(always)]
unsafe fn q8_lane(v: f32) -> (i8, f32) {
    let a = if v < 0.0 { -v } else { v };
    let amax = warp_max_f32(a);
    let d = amax / 127.0;
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let sc = v * id;
    let mut q = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
    if q > 127 {
        q = 127;
    } else if q < -127 {
        q = -127;
    }
    (q as i8, d)
}

/// Pack 32 per-lane `i8` quants into 8 `u32` words held in lanes `0, 4, 8, ..., 28`.
#[inline(always)]
unsafe fn pack_warp_i8(qi: i8) -> u32 {
    let q0 = (qi as u8) as u32;
    let q1 = shfl_down_u32(q0, 1);
    let q2 = shfl_down_u32(q0, 2);
    let q3 = shfl_down_u32(q0, 3);
    q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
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

// ============================================================================
// Pipelined SM-Push P2P Ring All-Reduce (NCCL Ring-Simple style, zero host RAM)
// ============================================================================
//
// Per-GPU VRAM ring buffer (`cuMemAlloc_v2`, 4,206,592 B = ~4.01 MiB, peer-mapped across all GPUs):
//   [0 .. 4,194,304) : data slots `[RING_MAX_CTAS = 32][RING_SLOTS = 2][64 KiB]`
//                      - `p2p_ring_q8`   : `[0..48 KiB)` quants (up to 1,536 blks = 49,152 elems),
//                                          `[48 KiB..54 KiB)` f32 scales (1,536 f32s).
//                      - `p2p_ring_bf16` : `[0..64 KiB)` bf16 lines (up to 4,096 lines = 32,768 elems).
//   [4,194,304 .. +4096) : `recv_ready[32]` (`128 B` stride; written by `prev`, polled locally)
//   [4,198,400 .. +4096) : `recv_done[32]`  (`128 B` stride; written by `next`, polled locally)
//   [4,202,496 .. +4096) : `step_ctr[32]`   (`128 B` stride; local CTA persistent step counter)
//
// Every CTA `c` is an independent ring channel with its own flags and step counter, so arbitrary
// message sizes and CTA counts interleave cleanly and launches are 100% CUDA-graph replayable.
// All cross-GPU traffic is 100% 128-bit coalesced PCIe Posted Writes (`st.global.wt.v4.u32`) to
// ONE neighbor (`next_base`), and all polling/reads execute 100% in local VRAM (`ld.global.cv`).

const RING_SLOTS: u32 = 2;
const RING_SLOT_BYTES: u64 = 65_536;
const RING_FLAGS_OFF: u64 = 4_194_304;
const RING_READY_OFF: u64 = RING_FLAGS_OFF;
const RING_DONE_OFF: u64 = RING_FLAGS_OFF + 4_096;
const RING_STEP_OFF: u64 = RING_FLAGS_OFF + 8_192;
const RING_Q8_CHUNK_BLKS: usize = 1536; // 49,152 f32 elems = 48 KiB quants + 6 KiB scales
const RING_Q8_SCALE_OFF: u64 = 49_152;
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

#[inline(always)]
unsafe fn ring_load_q8_4blks(src_slot: u64, b0: usize, lane: u32) -> (u32, f32) {
    let rv = if lane < 8 { ld_cv_v4(src_slot + (b0 as u64) * 32 + (lane as u64) * 16) } else { [0u32; 4] };
    let src_l = lane >> 2;
    let w0 = shfl_idx_u32(rv[0], src_l);
    let w1 = shfl_idx_u32(rv[1], src_l);
    let w2 = shfl_idx_u32(rv[2], src_l);
    let w3 = shfl_idx_u32(rv[3], src_l);
    let w_in = match lane & 3 {
        0 => w0,
        1 => w1,
        2 => w2,
        _ => w3,
    };
    let sv = if lane == 0 { ld_cv_v4(src_slot + RING_Q8_SCALE_OFF + (b0 as u64) * 4) } else { [0u32; 4] };
    let s0 = shfl_idx_u32(sv[0], 0);
    let s1 = shfl_idx_u32(sv[1], 0);
    let s2 = shfl_idx_u32(sv[2], 0);
    let s3 = shfl_idx_u32(sv[3], 0);
    let d_bits = match lane {
        0 => s0,
        1 => s1,
        2 => s2,
        3 => s3,
        _ => 0,
    };
    (w_in, f32::from_bits(d_bits))
}

#[inline(always)]
unsafe fn ring_store_q8_4blks(dst_slot: u64, b0: usize, lane: u32, my_word: u32, my_scale: f32) {
    let base_l = (lane & 7) * 4;
    let v0 = shfl_idx_u32(my_word, base_l);
    let v1 = shfl_idx_u32(my_word, base_l + 1);
    let v2 = shfl_idx_u32(my_word, base_l + 2);
    let v3 = shfl_idx_u32(my_word, base_l + 3);
    if lane < 8 {
        st_wt_v4(dst_slot + (b0 as u64) * 32 + (lane as u64) * 16, [v0, v1, v2, v3]);
    }
    let s0 = shfl_idx_f32(my_scale, 0);
    let s1 = shfl_idx_f32(my_scale, 1);
    let s2 = shfl_idx_f32(my_scale, 2);
    let s3 = shfl_idx_f32(my_scale, 3);
    if lane == 0 {
        st_wt_v4(
            dst_slot + RING_Q8_SCALE_OFF + (b0 as u64) * 4,
            [s0.to_bits(), s1.to_bits(), s2.to_bits(), s3.to_bits()],
        );
    }
}

#[inline(always)]
unsafe fn ring_load_q8_block(src_slot: u64, b: usize, lane: u32) -> f32 {
    let src_q = src_slot + (b as u64) * 32;
    let src_s = src_slot + RING_Q8_SCALE_OFF + (b as u64) * 4;
    let w = if lane < 8 { ld_cv_u32(src_q + (lane as u64) * 4) } else { 0 };
    let my_w = shfl_idx_u32(w, lane >> 2);
    let qv = ((my_w >> ((lane & 3) * 8)) as i8) as f32;
    let d = shfl_idx_f32(if lane == 0 { ld_cv_f32(src_s) } else { 0.0 }, 0);
    qv * d
}

#[inline(always)]
unsafe fn ring_store_q8_block(dst_slot: u64, b: usize, lane: u32, qi: i8, d: f32) {
    let packed4 = pack_warp_i8(qi);
    let w = shfl_idx_u32(packed4, (lane & 7) * 4);
    if lane < 8 {
        st_wt_u32(dst_slot + (b as u64) * 32 + (lane as u64) * 4, w);
    }
    if lane == 0 {
        st_wt_f32(dst_slot + RING_Q8_SCALE_OFF + (b as u64) * 4, d);
    }
}

/// Pipelined SM-push P2P Ring Q8 all-reduce (`block = (256, 1, 1)`, `1 <= grid <= 32`, `n % 32 == 0`).
///
/// `own_base`, `next_base`, `prev_base` are the `cuMemAlloc_v2` ring buffers of this rank and its
/// ring neighbors (host picks ring order, e.g. `0->1->2->3->4->5->6->7->0` on dual-NUMA `w=8` so
/// only 2 of 8 edges cross UPI). Every rank ends with bit-identical `f32` outputs.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn p2p_ring_q8(
    own_buf: *mut f32,
    buf_off: u32,
    own_base: u64,
    next_base: u64,
    prev_base: u64,
    rank: u32,
    w: u32,
    n: u32,
    poll_ns: u32,
) {
    let tid = _thread_idx_x() as usize;
    let cta = _block_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let warp = tid >> 5;
    let lane = (tid & 31) as u32;
    let n_warps = (_block_dim_x() as usize) >> 5;
    let wu = (w as usize).max(2);
    let ru = rank as usize;
    let n_blks = (n as usize) >> 5;
    let cta_a = (cta * n_blks) / n_ctas;
    let cta_b = ((cta + 1) * n_blks) / n_ctas;
    let cta_blks = cta_b - cta_a;
    if cta_blks == 0 {
        return;
    }

    let max_seg_blks = cta_blks.div_ceil(wu);
    let n_sub = max_seg_blks.div_ceil(RING_Q8_CHUNK_BLKS);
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
        // Prologue: quantize own initial segment `ru` and push to `next` slot `step` (128-bit v4).
        ring_wait_credit(own_done, step, tid, poll_ns);
        {
            let seg_a = cta_a + (ru * cta_blks) / wu;
            let seg_b = cta_a + ((ru + 1) * cta_blks) / wu;
            let sub_a = (seg_a + m * RING_Q8_CHUNK_BLKS).min(seg_b);
            let sub_b = (seg_a + (m + 1) * RING_Q8_CHUNK_BLKS).min(seg_b);
            let cnt = sub_b - sub_a;
            let dst_slot = ring_slot_ptr(next_base, cta, step);
            let mut b0 = warp * 4;
            while b0 + 4 <= cnt {
                let mut my_word = 0u32;
                let mut my_scale = 0.0f32;
                let mut k = 0u32;
                while k < 4 {
                    let v = *buf.add((sub_a + b0 + k as usize) * 32 + lane as usize);
                    let (qi, d) = q8_lane(v);
                    let w_k = shfl_idx_u32(pack_warp_i8(qi), (lane & 7) * 4);
                    if (lane >> 3) == k {
                        my_word = w_k;
                    }
                    if lane == k {
                        my_scale = d;
                    }
                    k += 1;
                }
                ring_store_q8_4blks(dst_slot, b0, lane, my_word, my_scale);
                b0 += n_warps * 4;
            }
            let tail_start = cnt & !3usize;
            let mut b = tail_start + warp;
            while b < cnt {
                let v = *buf.add((sub_a + b) * 32 + lane as usize);
                let (qi, d) = q8_lane(v);
                ring_store_q8_block(dst_slot, b, lane, qi, d);
                b += n_warps;
            }
        }
        _syncthreads();
        if tid == 0 {
            core::arch::asm!("membar.sys;", options(nostack));
            st_wt_u32(next_ready, step + 1);
        }

        // Reduce-Scatter (`w - 1` hops): read incoming from `own` slot `step` (128-bit v4), add
        // `own_buf`, quantize, and push directly to `next` slot `step + 1` (128-bit v4).
        let mut h = 0usize;
        while h < wu - 1 {
            ring_wait_ready(own_ready, step, tid, poll_ns);
            ring_wait_credit(own_done, step + 1, tid, poll_ns);
            let s_in = (ru + wu - 1 - h) % wu;
            let seg_a = cta_a + (s_in * cta_blks) / wu;
            let seg_b = cta_a + ((s_in + 1) * cta_blks) / wu;
            let sub_a = (seg_a + m * RING_Q8_CHUNK_BLKS).min(seg_b);
            let sub_b = (seg_a + (m + 1) * RING_Q8_CHUNK_BLKS).min(seg_b);
            let cnt = sub_b - sub_a;
            let src_slot = ring_slot_ptr(own_base, cta, step);
            let dst_slot = ring_slot_ptr(next_base, cta, step + 1);
            let is_final = h == wu - 2;
            let mut b0 = warp * 4;
            while b0 + 4 <= cnt {
                let (w_in, d_in) = ring_load_q8_4blks(src_slot, b0, lane);
                let mut my_word = 0u32;
                let mut my_scale = 0.0f32;
                let mut k = 0u32;
                while k < 4 {
                    let in_word = shfl_idx_u32(w_in, k * 8 + (lane >> 2));
                    let dk = shfl_idx_f32(d_in, k);
                    let in_v = (((in_word >> ((lane & 3) * 8)) as i8) as f32) * dk;
                    let idx = (sub_a + b0 + k as usize) * 32 + lane as usize;
                    let acc = *buf.add(idx) + in_v;
                    let (qi, d) = q8_lane(acc);
                    if is_final {
                        *buf.add(idx) = (qi as f32) * d;
                    }
                    let w_k = shfl_idx_u32(pack_warp_i8(qi), (lane & 7) * 4);
                    if (lane >> 3) == k {
                        my_word = w_k;
                    }
                    if lane == k {
                        my_scale = d;
                    }
                    k += 1;
                }
                ring_store_q8_4blks(dst_slot, b0, lane, my_word, my_scale);
                b0 += n_warps * 4;
            }
            let tail_start = cnt & !3usize;
            let mut b = tail_start + warp;
            while b < cnt {
                let in_v = ring_load_q8_block(src_slot, b, lane);
                let idx = (sub_a + b) * 32 + lane as usize;
                let (qi, d) = q8_lane(*buf.add(idx) + in_v);
                if is_final {
                    *buf.add(idx) = (qi as f32) * d;
                }
                ring_store_q8_block(dst_slot, b, lane, qi, d);
                b += n_warps;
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

        // All-Gather (`w - 1` hops): read reduced Q8 from `own` slot `step` (128-bit v4), forward
        // raw Q8 bytes via 128-bit v4 to `next` slot `step + 1` for `h < w - 2`, and dequantize.
        let mut h = 0usize;
        while h < wu - 1 {
            ring_wait_ready(own_ready, step, tid, poll_ns);
            let fwd = h < wu - 2;
            if fwd {
                ring_wait_credit(own_done, step + 1, tid, poll_ns);
            }
            let s_in = (ru + wu - h) % wu;
            let seg_a = cta_a + (s_in * cta_blks) / wu;
            let seg_b = cta_a + ((s_in + 1) * cta_blks) / wu;
            let sub_a = (seg_a + m * RING_Q8_CHUNK_BLKS).min(seg_b);
            let sub_b = (seg_a + (m + 1) * RING_Q8_CHUNK_BLKS).min(seg_b);
            let cnt = sub_b - sub_a;
            let src_slot = ring_slot_ptr(own_base, cta, step);
            let dst_slot = ring_slot_ptr(next_base, cta, step + 1);
            let mut b0 = warp * 4;
            while b0 + 4 <= cnt {
                let rv = if lane < 8 { ld_cv_v4(src_slot + (b0 as u64) * 32 + (lane as u64) * 16) } else { [0u32; 4] };
                let sv = if lane == 0 { ld_cv_v4(src_slot + RING_Q8_SCALE_OFF + (b0 as u64) * 4) } else { [0u32; 4] };
                if fwd {
                    if lane < 8 {
                        st_wt_v4(dst_slot + (b0 as u64) * 32 + (lane as u64) * 16, rv);
                    }
                    if lane == 0 {
                        st_wt_v4(dst_slot + RING_Q8_SCALE_OFF + (b0 as u64) * 4, sv);
                    }
                }
                let src_l = lane >> 2;
                let w0 = shfl_idx_u32(rv[0], src_l);
                let w1 = shfl_idx_u32(rv[1], src_l);
                let w2 = shfl_idx_u32(rv[2], src_l);
                let w3 = shfl_idx_u32(rv[3], src_l);
                let w_in = match lane & 3 {
                    0 => w0,
                    1 => w1,
                    2 => w2,
                    _ => w3,
                };
                let s0 = f32::from_bits(shfl_idx_u32(sv[0], 0));
                let s1 = f32::from_bits(shfl_idx_u32(sv[1], 0));
                let s2 = f32::from_bits(shfl_idx_u32(sv[2], 0));
                let s3 = f32::from_bits(shfl_idx_u32(sv[3], 0));
                let mut k = 0u32;
                while k < 4 {
                    let in_word = shfl_idx_u32(w_in, k * 8 + (lane >> 2));
                    let dk = match k {
                        0 => s0,
                        1 => s1,
                        2 => s2,
                        _ => s3,
                    };
                    let val = (((in_word >> ((lane & 3) * 8)) as i8) as f32) * dk;
                    *buf.add((sub_a + b0 + k as usize) * 32 + lane as usize) = val;
                    k += 1;
                }
                b0 += n_warps * 4;
            }
            let tail_start = cnt & !3usize;
            let mut b = tail_start + warp;
            while b < cnt {
                let src_q = src_slot + (b as u64) * 32;
                let src_s = src_slot + RING_Q8_SCALE_OFF + (b as u64) * 4;
                let w_raw = if lane < 8 { ld_cv_u32(src_q + (lane as u64) * 4) } else { 0 };
                let d_raw = if lane == 0 { ld_cv_f32(src_s) } else { 0.0 };
                if fwd {
                    if lane < 8 {
                        st_wt_u32(dst_slot + (b as u64) * 32 + (lane as u64) * 4, w_raw);
                    }
                    if lane == 0 {
                        st_wt_f32(dst_slot + RING_Q8_SCALE_OFF + (b as u64) * 4, d_raw);
                    }
                }
                let my_w = shfl_idx_u32(w_raw, lane >> 2);
                let dk = shfl_idx_f32(d_raw, 0);
                let val = (((my_w >> ((lane & 3) * 8)) as i8) as f32) * dk;
                *buf.add((sub_a + b) * 32 + lane as usize) = val;
                b += n_warps;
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
/// Shares the exact same `4.01 MiB`/GPU ring buffer & flag layout as `p2p_ring_q8`, transferring
/// `2.0 B/elem` (bf16) via 128-bit `st.global.wt.v4.u32` PCIe Posted Writes with bit-identical
/// outputs across all ranks and full CUDA-graph replayability.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn p2p_ring_bf16(
    own_buf: *mut f32,
    buf_off: u32,
    own_base: u64,
    next_base: u64,
    prev_base: u64,
    rank: u32,
    w: u32,
    n: u32,
    poll_ns: u32,
) {
    let tid = _thread_idx_x() as usize;
    let cta = _block_idx_x() as usize;
    let n_ctas = _grid_dim_x() as usize;
    let bdim = _block_dim_x() as usize;
    let wu = (w as usize).max(2);
    let ru = rank as usize;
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
            let mut l = tid;
            while l < cnt {
                st_wt_v4(dst_slot + (l * 16) as u64, pack_own_bf16x8(buf, sub_a + l, nu));
                l += bdim;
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
            let mut l = tid;
            while l < cnt {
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
                if is_final {
                    store_bf16x8_to_f32(buf, line, nu, out_v);
                }
                st_wt_v4(dst_slot + (l * 16) as u64, out_v);
                l += bdim;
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
            let mut l = tid;
            while l < cnt {
                let d_in = ld_cv_v4(src_slot + (l * 16) as u64);
                if fwd {
                    st_wt_v4(dst_slot + (l * 16) as u64, d_in);
                }
                store_bf16x8_to_f32(buf, sub_a + l, nu, d_in);
                l += bdim;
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
