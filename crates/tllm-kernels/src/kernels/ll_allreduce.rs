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
unsafe fn ld_volatile_u32(ptr: *const u32) -> u32 {
    let out: u32;
    core::arch::asm!("ld.volatile.global.u32 {r}, [{p}];", r = out(reg32) out, p = in(reg64) ptr, options(nostack));
    out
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

/// Two-shot sentinel BF16 all-reduce over pinned host memory (`block = (256, 1, 1)`, any grid,
/// all CTAs co-resident): the TensorRT-LLM lamport `twoShotAllReduceKernel` shape
/// (reduce-scatter + all-gather) with data-as-flag polling in both stages. Every rank reads
/// `2 (w - 1) / w` of the message instead of `w - 1` copies, which on dual-NUMA boxes (where all
/// ranks' host reads share one memory controller / UPI link) is what bounds the one-shot kernel.
///
/// Slot of rank `q` in buffer `b` is `p_q + b * buf_stride`: partial lines at `+ 16 i`, reduced
/// lines at `+ r_off + 16 i` (only the owner's segment `[q * seg, (q + 1) * seg)` of lines is
/// written). Own partial is bf16-rounded, the reduced segment travels as bf16 and every rank
/// (owner included) uses the bf16-rounded sum, so all ranks end bit-identical — the numerics of
/// `custom_allreduce_2stage_bf16`. `ctr_u64`: `[seq, finished_ctas, len0, len1, len2]`.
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

    // Phase 0: re-arm buffer `c` — partial lines and this rank's reduced segment.
    let (sa, sb) = ((ru * stale_seg).min(stale_lines), ((ru + 1) * stale_seg).min(stale_lines));
    let mut i = gtid;
    while i < stale_lines {
        st_volatile_v4(own_base + arm_off + (i * 16) as u64, SENTINEL_LINE);
        if i >= sa && i < sb {
            st_volatile_v4(own_base + arm_off + r_off + (i * 16) as u64, SENTINEL_LINE);
        }
        i += nthreads;
    }
    core::arch::asm!("membar.sys;", options(nostack));

    // Phase 1: publish the bf16 partial (peers only read their own segment of it).
    let (ma, mb) = ((ru * seg).min(lines), ((ru + 1) * seg).min(lines));
    let mut i = gtid;
    while i < lines {
        if i < ma || i >= mb {
            st_volatile_v4(own_base + cur_off + (i * 16) as u64, own_line(buf, i, nu));
        }
        i += nthreads;
    }

    // Phase 2: reduce-scatter — sum this rank's segment over all ranks, publish it as bf16.
    let mut i = ma + gtid;
    while i < mb {
        let off = (i * 16) as u64;
        let mut v = [[0u32; 4]; 8];
        u8_unroll!(p, wu, {
            if p != ru {
                v[p] = ld_volatile_v4(pick(p0, p1, p2, p3, p4, p5, p6, p7, p) + cur_off + off);
            }
        });
        let own = own_line(buf, i, nu);
        let mut s = [0.0f32; 8];
        u8_unroll!(p, wu, {
            let d = if p == ru {
                own
            } else {
                let src = pick(p0, p1, p2, p3, p4, p5, p6, p7, p) + cur_off + off;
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
        let mut red = [0u32; 4];
        u8_unroll!(k, 4, {
            red[k] = bf16_wire(s[2 * k]) | (bf16_wire(s[2 * k + 1]) << 16);
        });
        st_volatile_v4(own_base + cur_off + r_off + off, red);
        let e = i * 8;
        u8_unroll!(k, 4, {
            if e + 2 * k < nu {
                *out.add(e + 2 * k) = f32::from_bits(red[k] << 16);
            }
            if e + 2 * k + 1 < nu {
                *out.add(e + 2 * k + 1) = f32::from_bits(red[k] & 0xffff_0000);
            }
        });
        i += nthreads;
    }

    // Phase 3: all-gather — poll each other segment's reduced lines from its owner.
    let mut i = gtid;
    while i < lines {
        if i < ma || i >= mb {
            let src = pick(p0, p1, p2, p3, p4, p5, p6, p7, i / seg) + cur_off + r_off + (i * 16) as u64;
            let mut d = ld_volatile_v4(src);
            while has_sentinel(d) {
                backoff(poll_ns);
                d = ld_volatile_v4(src);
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
