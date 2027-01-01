//! Tensor-parallel multi-GPU support (no NCCL): the P2P all-reduce primitive that lets a
//! model too big for one card (e.g. Muse Glimmer 30B Q8 on 2×24 GB) run split across GPUs.
//!
//! Each GPU has its own `CudaContext`/stream/`Kernels`. Collectives move data GPU→GPU with
//! cudarc's `memcpy_dtod`, which dispatches to `cuMemcpyPeerAsync` across contexts (direct
//! PCIe/NVLink P2P when the pair supports it, host-staged otherwise). The TP math is the
//! standard Megatron layout: column-parallel QKV/gate/up (split output rows), row-parallel
//! o-proj/down (split input), with an all-reduce after the o-proj and the down-proj so every
//! GPU holds the full hidden state again.
//!
//! This module is the reusable core (group management + all_reduce); the sharded transformer
//! forward is in the per-arch backend. Correctness-first: TP=2 is implemented and tested; the
//! all_reduce generalizes to N via a straightforward all-to-all but is validated at N=2.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use cudarc::driver::{sys as cu, CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};

use crate::ptx::Kernels;

/// `CU_EVENT_DISABLE_TIMING` (`0x2` in `cuda.h`): lightweight GPU-only synchronization event
/// without timing hardware counter overhead.
const CU_EVENT_DISABLE_TIMING: u32 = 0x2;
/// `CU_MEMHOSTALLOC_PORTABLE` (`0x01`): page-locked host memory usable by all CUDA contexts for async DMA.
const CU_MEMHOSTALLOC_PORTABLE: u32 = 0x01;
/// `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP` (`0x01 | 0x02` in `cuda.h`):
/// page-locked host RAM mapped into every CUDA context's Unified Virtual Address space.
const CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP: u32 = 0x01 | 0x02;
/// 8-way ring buffer so consecutive PCIe shared-memory collectives have ample asynchronous cushion.
const SHM_RING_SLOTS: usize = 8;
/// 524,288 `f32`s (`2 MiB`) per GPU per ring slot (`128 MiB` total host RAM at `TP8`), covering up to
/// `m = 64, hidden = 8192` in one pass and striping larger prefills (`m = 2048`) cleanly with zero allocations.
const SHM_SLOT_FLOATS: usize = 524_288;
/// Per-slot flag block size (`16 CTAs * 8 ranks * 128 B = 16,384 B`: 1 isolated 128B cache line per `(cta, rank)`!).
const FLAG_SLOT_BYTES: usize = 16_384;
/// Default `PinnedHostArena` ring capacity (`4 MiB`), wrapping only once every ~1,000+ decode steps!
const PINNED_ARENA_BYTES: usize = 4 << 20;
/// Reuse-tracking granularity of a [`PinnedHostArena`]: one completion event per `cap / 16` bytes.
const PINNED_ARENA_SEGMENTS: u64 = 16;

/// Page-locked host staging ring buffer (`cuMemHostAlloc`) that issues genuinely asynchronous
/// `cuMemcpyHtoDAsync_v2` transfers with **ZERO `cuStreamSynchronize` host stalls** (bypassing
/// `cudarc::CudaStream::memcpy_htod`'s `SyncOnDrop::Sync` stream drain on pageable `&[T]`!).
///
/// Staged bytes must stay untouched until the GPU has executed the copy, which can be far in
/// the future: the copy is queued behind every kernel already on the stream (a whole un-synced
/// prefill chunk, ~250 ms at 4096 tokens). So before the ring wraps onto bytes staged during the
/// previous lap, the host waits on a completion event recorded after those copies (one event per
/// `cap / 16` segment, re-recorded in place). Without this, a wrap overwrote still-queued `slots` /
/// `ids` staging with RoPE tables and the paged KV write scattered to garbage slots
/// (`CUDA_ERROR_ILLEGAL_ADDRESS` on long Gemma prefills).
pub struct PinnedHostArena {
    base: *mut u8,
    cap: usize,
    cursor: usize,
    /// Linear (never-wrapping) byte position of the current lap's offset `0`.
    lap: u64,
    /// `(linear start of the segment's first copy, event recorded after its latest copy)`, oldest first.
    pending: std::collections::VecDeque<(u64, RawCudaEvent)>,
    spare: Vec<RawCudaEvent>,
}

// SAFETY: Owned page-locked host allocation accessed exclusively through `&mut self` and freed once on `Drop`.
unsafe impl Send for PinnedHostArena {}
unsafe impl Sync for PinnedHostArena {}

impl PinnedHostArena {
    pub fn new(ctx: &CudaContext) -> Self {
        Self::with_capacity(ctx, PINNED_ARENA_BYTES)
    }

    pub fn with_capacity(ctx: &CudaContext, cap: usize) -> Self {
        let cap = cap.max(64 << 10);
        let mut ptr: *mut core::ffi::c_void = core::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
            if cu::cuMemHostAlloc(&mut ptr, cap, CU_MEMHOSTALLOC_PORTABLE) != cu::CUresult::CUDA_SUCCESS {
                ptr = core::ptr::null_mut();
            }
        }
        Self {
            base: ptr as *mut u8,
            cap: if ptr.is_null() { 0 } else { cap },
            cursor: 0,
            lap: 0,
            pending: std::collections::VecDeque::new(),
            spare: Vec::new(),
        }
    }

    /// Ring placement `(offset, linear start)` of the next `nbytes` copy (`nbytes <= cap`).
    fn place(&mut self, nbytes: usize) -> (usize, u64) {
        let aligned = (self.cursor + 15) & !15usize;
        let off = if aligned + nbytes <= self.cap {
            aligned
        } else {
            self.lap += self.cap as u64;
            0
        };
        self.cursor = off + nbytes;
        (off, self.lap + off as u64)
    }

    /// Block until every copy that staged from the bytes about to be reused (linear
    /// `[lin_end - cap, ..)` of the previous lap) has executed on the GPU.
    fn wait_reuse(&mut self, lin_end: u64) -> Result<()> {
        let limit = lin_end.saturating_sub(self.cap as u64);
        let mut last: Option<RawCudaEvent> = None;
        while self.pending.front().is_some_and(|(start, _)| *start < limit) {
            let (_, ev) = self.pending.pop_front().unwrap();
            if let Some(old) = last.replace(ev) {
                self.spare.push(old);
            }
        }
        if let Some(ev) = last {
            // Events complete in stream order: the newest one covers every older segment.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            let res = unsafe { cu::cuEventSynchronize(ev.0) };
            self.spare.push(ev);
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("pinned arena cuEventSynchronize failed: {:?}", res);
            }
        }
        Ok(())
    }

    /// Record completion of the copy staged at linear `lin_start` (merged into its segment's event).
    fn track(&mut self, stream: &Arc<CudaStream>, lin_start: u64) -> Result<()> {
        let seg = (self.cap as u64 / PINNED_ARENA_SEGMENTS).max(1);
        let same_seg = self.pending.back().is_some_and(|(start, _)| start / seg == lin_start / seg);
        let ev = if same_seg {
            self.pending.back().map(|(_, ev)| ev.0).unwrap()
        } else {
            let ev = match self.spare.pop() {
                Some(ev) => ev,
                None => RawCudaEvent::new_disable_timing(stream.context())?,
            };
            let raw = ev.0;
            self.pending.push_back((lin_start, ev));
            raw
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        let res = unsafe { cu::cuEventRecord(ev, stream.cu_stream()) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("pinned arena cuEventRecord failed: {:?}", res);
        }
        Ok(())
    }

    /// Asynchronously stage `src` through page-locked memory onto `dst` on `stream` without
    /// draining `stream` (`0` `cuStreamSynchronize` calls; the host only waits when the ring
    /// wraps onto bytes whose copies the GPU has not executed yet).
    #[inline]
    pub fn upload_async<T: Copy, D: DevicePtrMut<T>>(
        &mut self,
        stream: &Arc<CudaStream>,
        src: &[T],
        dst: &mut D,
    ) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        assert!(dst.len() >= src.len());
        let nbytes = core::mem::size_of_val(src);
        if self.base.is_null() || nbytes > self.cap {
            stream.memcpy_htod_fallback(src, dst)?;
            return Ok(());
        }
        let _ = stream.context().bind_to_thread();
        // Host waits / event records are not legal inside a graph capture. A staged upload
        // captured into a graph is also WRONG: the graph bakes this ring slot's host address and
        // every replay copies whatever the slot holds by then. Callers must stage before capture;
        // shout once so a new offender shows up in the logs instead of as corrupted data.
        let tracked = !stream_is_capturing(stream);
        if !tracked {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::error!(
                    nbytes,
                    "PinnedHostArena::upload_async inside a CUDA graph capture: replays will read a \
                     stale staging slot (stage the upload before capture)"
                );
            });
        }
        let (off, lin_start) = self.place(nbytes);
        if tracked {
            self.wait_reuse(lin_start + nbytes as u64)?;
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let stage = self.base.add(off);
            core::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, stage, nbytes);
            let (dst_ptr, _guard) = dst.device_ptr_mut(stream);
            let res = cu::cuMemcpyHtoDAsync_v2(dst_ptr, stage as *const core::ffi::c_void, nbytes, stream.cu_stream());
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuMemcpyHtoDAsync_v2({nbytes} B) failed: {:?}", res);
            }
        }
        if tracked {
            self.track(stream, lin_start)?;
        }
        Ok(())
    }
}

/// True while `stream` is being captured into a CUDA graph.
fn stream_is_capturing(stream: &CudaStream) -> bool {
    let mut st = cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
    let res = unsafe { cu::cuStreamIsCapturing(stream.cu_stream(), &mut st) };
    res != cu::CUresult::CUDA_SUCCESS || st != cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
}

trait FallbackHtod<T> {
    fn memcpy_htod_fallback<D: DevicePtrMut<T>>(&self, src: &[T], dst: &mut D) -> Result<()>;
}

impl<T: Copy> FallbackHtod<T> for Arc<CudaStream> {
    /// Stream-ordered copy from pageable memory: the driver stages `src` before returning, and
    /// the DMA runs after the work already queued on this stream (a plain `cuMemcpyHtoD` would
    /// run on the legacy stream, unordered against this non-blocking stream, and could overwrite
    /// a buffer queued kernels have not read yet).
    fn memcpy_htod_fallback<D: DevicePtrMut<T>>(&self, src: &[T], dst: &mut D) -> Result<()> {
        let nbytes = core::mem::size_of_val(src);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = self.context().bind_to_thread();
            let (dst_ptr, _guard) = dst.device_ptr_mut(self);
            let res =
                cu::cuMemcpyHtoDAsync_v2(dst_ptr, src.as_ptr() as *const core::ffi::c_void, nbytes, self.cu_stream());
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuMemcpyHtoDAsync_v2(pageable, {nbytes} B) failed: {:?}", res);
            }
        }
        Ok(())
    }
}

impl Drop for PinnedHostArena {
    fn drop(&mut self) {
        // Queued copies may still read the staging ring: let them finish before freeing it.
        if let Some((_, ev)) = self.pending.back() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuEventSynchronize(ev.0);
            }
        }
        self.pending.clear();
        if !self.base.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuMemFreeHost(self.base as *mut core::ffi::c_void);
            }
        }
    }
}

/// Default elements per rank per piece of the host-staged all-reduce (`16M` elements = `32 MiB` bf16,
/// covering up to `t_n = 2048, hidden = 8192` or `t_n = 4096, hidden = 4096` in ONE single pass!).
const HOST_AR_CAP_DEFAULT: usize = 16 << 20;
const HOST_AR_CAP_FALLBACK: usize = 4 << 20;

/// True when every ordered GPU pair reports peer access (`cuDeviceCanAccessPeer`). Ranks on the same
/// device count as peers. GeForce cards and many PCIe topologies report 0 even when `nvidia-smi topo`
/// shows a P2P-capable path; then `cuMemcpyPeer` is silently host-staged by the driver.
fn all_pairs_p2p(ctxs: &[Arc<CudaContext>]) -> bool {
    for i in 0..ctxs.len() {
        for j in 0..ctxs.len() {
            let (di, dj) = (ctxs[i].cu_device(), ctxs[j].cu_device());
            if i == j || di == dj {
                continue;
            }
            let mut ok = 0i32;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            if unsafe { cu::cuDeviceCanAccessPeer(&mut ok, di, dj) } != cu::CUresult::CUDA_SUCCESS || ok == 0 {
                return false;
            }
        }
    }
    true
}

/// Int8 wire format for the host-staged all-reduce (`TLLM_AR_Q8=0` restores bf16).
fn ar_q8_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_AR_Q8").map(|v| v != "0").unwrap_or(true))
}

/// 1-shot parallel host-CPU SIMD reduction (`TLLM_AR_HOST_CPU=0` restores 4-phase GPU segment gather).
fn ar_host_cpu_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Default OFF: live on 4x A5000 (Muse-Glimmer) and 8x 4090D (NemoChonk-Flash), async GPU
    // `ar_q8_seg_sum` + `CUevent` copy engines beat CPU host reduction by +17% to +28% on prefill.
    *V.get_or_init(|| std::env::var("TLLM_AR_HOST_CPU").is_ok_and(|v| v == "1"))
}

/// BF16 wire format for the GPU-spinning PCIe all-reduce (`TLLM_AR_BF16=0` restores f32).
fn ar_bf16_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_AR_BF16").map(|v| v != "0").unwrap_or(true))
}

/// 2-stage BF16 Reduce-Scatter + All-Gather spin collective for `n > ar_2stage_min()` (`TLLM_AR_2STAGE=0` forces 1-stage).
fn ar_2stage_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_AR_2STAGE").map(|v| v != "0").unwrap_or(true))
}

/// Element-count crossover above which `all_reduce_gpu_spin` selects 2-stage BF16 instead of
/// 1-stage BF16 (`TLLM_AR_2STAGE_MIN=<elems>`, default `8192`).
fn ar_2stage_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_AR_2STAGE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(8192))
}

/// 2-level hierarchical Q8 all-reduce for dual-NUMA `w == 8` (`{0..4}` and `{4..8}`) with
/// per-NUMA pinned buffers (`TLLM_AR_HIER=1` enables; cuts cross-NUMA `SYS` traffic from `11.5 B`
/// to `2.0 B` and DMA launches from `32` to `14` per collective).
fn ar_hier_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_AR_HIER").is_ok_and(|v| v == "1"))
}

/// Contiguous byte stride for a packed Q8 segment (`[seg i8 quants | (seg / 32) f32 scales]`),
/// rounded up to a 128-byte cache-line boundary to avoid false sharing across ranks in `slot(w)`.
#[inline]
const fn q8_packed_stride(seg: usize) -> usize {
    let raw = seg + seg / 8;
    (raw + 127) & !127usize
}

/// Segment size (multiple of 64) for `w` ranks splitting `l` elements.
#[inline]
fn host_ar_seg(l: usize, w: usize) -> usize {
    l.div_ceil(w).next_multiple_of(64)
}

/// Push-only P2P BAR1 all-reduce (`TLLM_AR_PUSH_P2P=0` disables and falls back to pinned host ring).
/// `TLLM_AR_PUSH_P2P=0|1` overrides topology default. On `<= 4` GPUs (single-NUMA `PIX`/`PHB`),
/// BAR1 posted-writes avoid host RAM traffic; on `> 4` GPUs (dual-NUMA `SYS` PCIe servers such as
/// 8x 4090D / 8x A6000), pinned host ring beats cross-NUMA `push_p2p` by 2x-4x at batch.
fn ar_push_p2p_enabled(world: usize) -> bool {
    match std::env::var("TLLM_AR_PUSH_P2P").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => world <= 4,
    }
}

const PUSH_P2P_MAX_FLOATS: usize = 131_072; // 256 KiB bf16 per sender per slot
const PUSH_P2P_TOTAL_BYTES: usize = 9_699_456; // 9.25 MiB per GPU (<= 64.75 MiB peer BAR1 at TP8)

/// Per-GPU `9.25 MiB` VRAM inbox + local-VRAM flags for `custom_allreduce_push_{1,2}stage_bf16`.
/// Keeps total mapped peer BAR1 `< 65 MiB` (fitting A5000/A6000's 251 MiB BAR1 and 4090D's 32 GiB BAR1)
/// and executes 100% of cross-GPU transfers as PCIe Posted Writes (`0` PCIe reads!).
struct PushP2pShm {
    dev_allocs: Vec<(Arc<CudaContext>, cu::CUdeviceptr)>,
    ptrs: [u64; 8],
}

unsafe impl Send for PushP2pShm {}
unsafe impl Sync for PushP2pShm {}

impl PushP2pShm {
    fn allocate(ctxs: &[Arc<CudaContext>]) -> Option<Self> {
        let w = ctxs.len();
        if !ar_push_p2p_enabled(w) || w <= 1 || w > 8 {
            return None;
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            for i in 0..w {
                for j in 0..w {
                    if i == j {
                        continue;
                    }
                    let (di, dj) = (ctxs[i].cu_device(), ctxs[j].cu_device());
                    if di == dj {
                        // Multiple ranks on the same physical GPU (unit tests): use host ring.
                        return None;
                    }
                    let mut ok = 0i32;
                    if cu::cuDeviceCanAccessPeer(&mut ok, di, dj) != cu::CUresult::CUDA_SUCCESS || ok == 0 {
                        return None;
                    }
                }
            }
            for i in 0..w {
                if cu::cuCtxSetCurrent(ctxs[i].cu_ctx()) != cu::CUresult::CUDA_SUCCESS {
                    return None;
                }
                for j in 0..w {
                    if i == j || Arc::ptr_eq(&ctxs[i], &ctxs[j]) {
                        continue;
                    }
                    let r = cu::cuCtxEnablePeerAccess(ctxs[j].cu_ctx(), 0);
                    if r != cu::CUresult::CUDA_SUCCESS && r != cu::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                        return None;
                    }
                }
            }
            let mut me = Self { dev_allocs: Vec::with_capacity(w), ptrs: [0u64; 8] };
            for (g, ctx) in ctxs.iter().enumerate() {
                let mut p: cu::CUdeviceptr = 0;
                if cu::cuCtxSetCurrent(ctx.cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuMemAlloc_v2(&mut p, PUSH_P2P_TOTAL_BYTES) != cu::CUresult::CUDA_SUCCESS
                {
                    return None;
                }
                if cu::cuMemsetD8_v2(p, 0, PUSH_P2P_TOTAL_BYTES) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuCtxSynchronize() != cu::CUresult::CUDA_SUCCESS
                {
                    let _ = cu::cuMemFree_v2(p);
                    return None;
                }
                me.dev_allocs.push((ctx.clone(), p));
                me.ptrs[g] = p as u64;
            }
            Some(me)
        }
    }
}

impl Drop for PushP2pShm {
    fn drop(&mut self) {
        for (ctx, p) in self.dev_allocs.drain(..) {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
                let _ = cu::cuMemFree_v2(p);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn reduce_bf16_slice_avx2(slot_ptrs: &[*const u16], out_s: *mut u16, i_a: usize, i_b: usize) {
    use core::arch::x86_64::*;
    let w = slot_ptrs.len();
    let mut idx = i_a;
    while idx + 8 <= i_b {
        let mut sum = _mm256_setzero_ps();
        for &sp in slot_ptrs.iter().take(w) {
            let b16 = _mm_loadu_si128(sp.add(idx) as *const __m128i);
            let i32s = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
            sum = _mm256_add_ps(sum, _mm256_castsi256_ps(i32s));
        }
        let bits = _mm256_castps_si256(sum);
        let odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        let rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), odd)), 16);
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, rounded);
        for k in 0..8 {
            *out_s.add(idx + k) = lanes[k] as u16;
        }
        idx += 8;
    }
    while idx < i_b {
        let mut sum = 0.0f32;
        for &sp in slot_ptrs.iter().take(w) {
            sum += host_bf16_bits_to_f32(*sp.add(idx));
        }
        *out_s.add(idx) = host_f32_to_bf16_bits(sum);
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn reduce_q8_blocks_avx2(slot_ptrs: &[*const u8], out_s: *mut u8, l: usize, blk_a: usize, blk_b: usize) {
    use core::arch::x86_64::*;
    let w = slot_ptrs.len();
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let min_v = _mm256_set1_epi32(-127);
    let max_v = _mm256_set1_epi32(127);
    for bi in blk_a..blk_b {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        for &ps in slot_ptrs.iter().take(w) {
            let pq = ps.add(bi * 32);
            let d = _mm256_set1_ps(*(ps.add(l + bi * 4) as *const f32));
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(pq as *const __m128i)));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(pq.add(8) as *const __m128i)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(pq.add(16) as *const __m128i)));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(pq.add(24) as *const __m128i)));
            a0 = _mm256_fmadd_ps(q0, d, a0);
            a1 = _mm256_fmadd_ps(q1, d, a1);
            a2 = _mm256_fmadd_ps(q2, d, a2);
            a3 = _mm256_fmadd_ps(q3, d, a3);
        }
        let m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, a0), _mm256_andnot_ps(sign_mask, a1));
        let m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, a2), _mm256_andnot_ps(sign_mask, a3));
        let m_all = _mm256_max_ps(m01, m23);
        let mut m_arr = [0.0f32; 8];
        _mm256_storeu_ps(m_arr.as_mut_ptr(), m_all);
        let mut amax = 0.0f32;
        for &v in &m_arr {
            if v > amax {
                amax = v;
            }
        }
        let out_d = amax / 127.0;
        let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *(out_s.add(l + bi * 4) as *mut f32) = out_d;
        let v_inv = _mm256_set1_ps(inv_d);
        let oq = out_s.add(bi * 32) as *mut i8;
        let q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a0, v_inv)), min_v), max_v);
        let q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a1, v_inv)), min_v), max_v);
        let q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a2, v_inv)), min_v), max_v);
        let q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a3, v_inv)), min_v), max_v);
        // Pack 4x8 i32 lanes into 32 contiguous i8 lanes in-order (RNE via MXCSR).
        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        let packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(oq as *mut __m256i, packed);
    }
}

#[inline(always)]
fn host_f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x0000_7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline(always)]
fn host_bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Pinned host slots + per-rank device scratch for [`TpEventBarrier::all_reduce_host`].
type HostArScratch = (CudaSlice<u16>, CudaSlice<u16>, Vec<CudaSlice<u16>>);

struct HostAr {
    /// `2 (parity) * (w + 1) * cap` bf16 elements of portable page-locked host memory
    /// (`slot 0..w` = per-rank uploads, `slot w` = shared reduced output slot).
    host: *mut core::ffi::c_void,
    /// Optional NUMA-split pinned group buffers for 2-level hierarchical `w == 8` (`TLLM_AR_HIER=1`):
    /// `hier_hosts[0]` allocated on `ctxs[0]` (`{0..4}`), `hier_hosts[1]` allocated on `ctxs[4]` (`{4..8}`).
    /// Each holds `2 (parity) * 5 * cap` bf16 elements (`0..4` = group rank slots, `4` = group bridge).
    hier_hosts: Option<[*mut core::ffi::c_void; 2]>,
    cap: usize,
    /// Per rank: (`send`: `cap` bf16, `recv`: `(w-1) * seg_cap` bf16, `gather`: contiguous q8 peer slices).
    scratch: Vec<std::sync::Mutex<HostArScratch>>,
    /// Per-rank fixed device pointers for `send` and `gather[0..2]` (used by direct/CE P2P Q8).
    send_ptrs: [u64; 8],
    red_ptrs: [u64; 8],
    gather1_ptrs: [u64; 8],
    parity: Vec<AtomicUsize>,
}

// SAFETY: `host` and `hier_hosts` are portable pinned memory touched only by copy engines /
// barrier-synchronized rank workers; freed once on `Drop`.
unsafe impl Send for HostAr {}
unsafe impl Sync for HostAr {}

impl HostAr {
    fn allocate(ctxs: &[Arc<CudaContext>], streams: &[Arc<CudaStream>]) -> Option<Self> {
        let w = ctxs.len();
        let slots_per_parity = w + 1;
        let mut cap = HOST_AR_CAP_DEFAULT;
        let mut host: *mut core::ffi::c_void = core::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            if cu::cuCtxSetCurrent(ctxs[0].cu_ctx()) != cu::CUresult::CUDA_SUCCESS {
                return None;
            }
            let bytes_hi = 2 * slots_per_parity * cap * 2;
            if cu::cuMemHostAlloc(&mut host, bytes_hi, CU_MEMHOSTALLOC_PORTABLE) != cu::CUresult::CUDA_SUCCESS
                || host.is_null()
            {
                cap = HOST_AR_CAP_FALLBACK;
                host = core::ptr::null_mut();
                let bytes_lo = 2 * slots_per_parity * cap * 2;
                if cu::cuMemHostAlloc(&mut host, bytes_lo, CU_MEMHOSTALLOC_PORTABLE) != cu::CUresult::CUDA_SUCCESS
                    || host.is_null()
                {
                    return None;
                }
            }
        }
        let hier_hosts = if w == 8 && ar_hier_enabled() && !ar_host_cpu_enabled() && ar_q8_enabled() {
            let group_bytes = 2 * 5 * cap * 2;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let mut h0: *mut core::ffi::c_void = core::ptr::null_mut();
                let mut h1: *mut core::ffi::c_void = core::ptr::null_mut();
                let ok0 = cu::cuCtxSetCurrent(ctxs[0].cu_ctx()) == cu::CUresult::CUDA_SUCCESS
                    && cu::cuMemHostAlloc(&mut h0, group_bytes, CU_MEMHOSTALLOC_PORTABLE) == cu::CUresult::CUDA_SUCCESS
                    && !h0.is_null();
                let ok1 = ok0
                    && cu::cuCtxSetCurrent(ctxs[4].cu_ctx()) == cu::CUresult::CUDA_SUCCESS
                    && cu::cuMemHostAlloc(&mut h1, group_bytes, CU_MEMHOSTALLOC_PORTABLE) == cu::CUresult::CUDA_SUCCESS
                    && !h1.is_null();
                if ok0 && ok1 {
                    Some([h0, h1])
                } else {
                    if !h0.is_null() {
                        let _ = cu::cuMemFreeHost(h0);
                    }
                    if !h1.is_null() {
                        let _ = cu::cuMemFreeHost(h1);
                    }
                    None
                }
            }
        } else {
            None
        };
        let mut me = HostAr {
            host,
            hier_hosts,
            cap,
            scratch: Vec::new(),
            send_ptrs: [0u64; 8],
            red_ptrs: [0u64; 8],
            gather1_ptrs: [0u64; 8],
            parity: Vec::new(),
        };
        let seg_cap = host_ar_seg(cap, w);
        let recv_elems = if ar_host_cpu_enabled() { 64 } else { (w - 1) * seg_cap };
        let (gather_cnt, gather_u16) = if ar_host_cpu_enabled() || !ar_q8_enabled() {
            (0usize, 0usize)
        } else if me.hier_hosts.is_some() {
            let seg4_cap = host_ar_seg(cap, 4);
            (3usize, q8_packed_stride(seg4_cap) / 2)
        } else {
            (w - 1, q8_packed_stride(seg_cap) / 2)
        };
        let mut scratch = Vec::with_capacity(w);
        for (g, s) in streams.iter().enumerate() {
            let send = s.alloc_zeros::<u16>(cap).ok()?;
            let recv = s.alloc_zeros::<u16>(recv_elems).ok()?;
            let mut gather = Vec::with_capacity(gather_cnt);
            for _ in 0..gather_cnt {
                gather.push(s.alloc_zeros::<u16>(gather_u16).ok()?);
            }
            me.send_ptrs[g] = {
                let (p, _g) = send.device_ptr(s);
                p
            };
            if let Some(g0) = gather.first() {
                me.red_ptrs[g] = {
                    let (p, _g) = g0.device_ptr(s);
                    p
                };
            }
            if let Some(g1) = gather.get(1) {
                me.gather1_ptrs[g] = {
                    let (p, _g) = g1.device_ptr(s);
                    p
                };
            }
            scratch.push(std::sync::Mutex::new((send, recv, gather)));
        }
        me.scratch = scratch;
        me.parity = (0..w).map(|_| AtomicUsize::new(0)).collect();
        Some(me)
    }
}

impl Drop for HostAr {
    fn drop(&mut self) {
        if !self.host.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuMemFreeHost(self.host);
            }
        }
        if let Some([h0, h1]) = self.hier_hosts {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                if !h0.is_null() {
                    let _ = cu::cuMemFreeHost(h0);
                }
                if !h1.is_null() {
                    let _ = cu::cuMemFreeHost(h1);
                }
            }
        }
    }
}

struct PinnedRingShm {
    host_base: *mut core::ffi::c_void,
    /// Device-memory backing (P2P mode): `(ctx, ptr)` per allocation, freed on `Drop`.
    dev_allocs: Vec<(Arc<CudaContext>, cu::CUdeviceptr)>,
    /// Floats between consecutive ring slots of one rank's payload pointer.
    slot_stride: u32,
    /// Device-mapped payload pointers `[slot][8]` (`0` for `g >= world`).
    dev_ptrs: [[u64; 8]; SHM_RING_SLOTS],
    /// Device-mapped `ready_flags` pointer `[slot][rank]` (`16 CTAs * 8 ranks` `u32`s per slot).
    ready_dev_ptrs: [[u64; 8]; SHM_RING_SLOTS],
    /// Device-mapped `done_flags` pointer `[slot][rank]` (`16 CTAs * 8 ranks` `u32`s per slot).
    done_dev_ptrs: [[u64; 8]; SHM_RING_SLOTS],
}

// SAFETY: `host_base` is page-locked portable host memory accessed exclusively by GPU kernels
// ordered by `custom_allreduce_1stage_f32` flags / `TpEventBarrier`; freed once on `Drop`.
unsafe impl Send for PinnedRingShm {}
unsafe impl Sync for PinnedRingShm {}

impl PinnedRingShm {
    /// Prefer the device-memory P2P ring (each rank's staging slots live in its own VRAM and peers
    /// read them directly over PCIe P2P, flags live in rank 0's VRAM) when every GPU pair supports
    /// peer access, and only when `TLLM_AR_P2P=1`; otherwise use the device-mapped pinned host ring.
    /// Opt-in: live on 8x A6000 (NemoChonk Nano TP8) the device ring more than halved decode speed
    /// (every rank polls flags in rank 0's VRAM over PCIe), while the pinned host ring is proven.
    fn allocate(ctxs: &[Arc<CudaContext>]) -> Option<Self> {
        let p2p_on = std::env::var("TLLM_AR_P2P").is_ok_and(|v| v == "1");
        if p2p_on {
            if let Some(r) = Self::allocate_p2p(ctxs) {
                tracing::info!(world = ctxs.len(), "tp all-reduce: device-memory P2P ring");
                return Some(r);
            }
        }
        tracing::info!(world = ctxs.len(), "tp all-reduce: pinned host ring");
        Self::allocate_host(ctxs)
    }

    fn allocate_p2p(ctxs: &[Arc<CudaContext>]) -> Option<Self> {
        let w = ctxs.len();
        if w <= 1 || w > 8 {
            return None;
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            for i in 0..w {
                for j in 0..w {
                    let (di, dj) = (ctxs[i].cu_device(), ctxs[j].cu_device());
                    if i == j || di == dj {
                        continue;
                    }
                    let mut ok = 0i32;
                    if cu::cuDeviceCanAccessPeer(&mut ok, di, dj) != cu::CUresult::CUDA_SUCCESS || ok == 0 {
                        return None;
                    }
                }
            }
            for i in 0..w {
                if cu::cuCtxSetCurrent(ctxs[i].cu_ctx()) != cu::CUresult::CUDA_SUCCESS {
                    return None;
                }
                for j in 0..w {
                    if i == j || Arc::ptr_eq(&ctxs[i], &ctxs[j]) {
                        continue;
                    }
                    let r = cu::cuCtxEnablePeerAccess(ctxs[j].cu_ctx(), 0);
                    if r != cu::CUresult::CUDA_SUCCESS && r != cu::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                        return None;
                    }
                }
            }
            let slot_bytes = SHM_SLOT_FLOATS * core::mem::size_of::<f32>();
            let mut me = Self {
                host_base: core::ptr::null_mut(),
                dev_allocs: Vec::with_capacity(w + 1),
                slot_stride: SHM_SLOT_FLOATS as u32,
                dev_ptrs: [[0u64; 8]; SHM_RING_SLOTS],
                ready_dev_ptrs: [[0u64; 8]; SHM_RING_SLOTS],
                done_dev_ptrs: [[0u64; 8]; SHM_RING_SLOTS],
            };
            let alloc = |ctx: &Arc<CudaContext>, bytes: usize| -> Option<cu::CUdeviceptr> {
                let mut p: cu::CUdeviceptr = 0;
                if cu::cuCtxSetCurrent(ctx.cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuMemAlloc_v2(&mut p, bytes) != cu::CUresult::CUDA_SUCCESS
                {
                    return None;
                }
                if cu::cuMemsetD8_v2(p, 0, bytes) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuCtxSynchronize() != cu::CUresult::CUDA_SUCCESS
                {
                    let _ = cu::cuMemFree_v2(p);
                    return None;
                }
                Some(p)
            };
            let flags_bytes = 2 * SHM_RING_SLOTS * FLAG_SLOT_BYTES;
            let flags = alloc(&ctxs[0], flags_bytes)?;
            me.dev_allocs.push((ctxs[0].clone(), flags));
            for (g, ctx) in ctxs.iter().enumerate() {
                let base = alloc(ctx, SHM_RING_SLOTS * slot_bytes)?; // `me` drop frees earlier allocs
                me.dev_allocs.push((ctx.clone(), base));
                for slot in 0..SHM_RING_SLOTS {
                    me.dev_ptrs[slot][g] = base + (slot * slot_bytes) as u64;
                }
            }
            for slot in 0..SHM_RING_SLOTS {
                for g in 0..w {
                    me.ready_dev_ptrs[slot][g] = flags + (slot * FLAG_SLOT_BYTES) as u64;
                    me.done_dev_ptrs[slot][g] = flags + ((SHM_RING_SLOTS + slot) * FLAG_SLOT_BYTES) as u64;
                }
            }
            Some(me)
        }
    }

    fn allocate_host(ctxs: &[Arc<CudaContext>]) -> Option<Self> {
        let w = ctxs.len();
        if w <= 1 || w > 8 {
            return None;
        }
        let slot_bytes = SHM_SLOT_FLOATS * core::mem::size_of::<f32>();
        let payload_bytes = SHM_RING_SLOTS * w * slot_bytes;
        let flags_bytes = 2 * SHM_RING_SLOTS * FLAG_SLOT_BYTES;
        let total_bytes = payload_bytes + flags_bytes;
        let mut host_base: *mut core::ffi::c_void = core::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            if cu::cuCtxSetCurrent(ctxs[0].cu_ctx()) != cu::CUresult::CUDA_SUCCESS {
                return None;
            }
            if cu::cuMemHostAlloc(&mut host_base, total_bytes, CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP)
                != cu::CUresult::CUDA_SUCCESS
                || host_base.is_null()
            {
                return None;
            }
            core::ptr::write_bytes(host_base as *mut u8, 0, total_bytes);
            let mut dev_ptrs = [[0u64; 8]; SHM_RING_SLOTS];
            let mut ready_dev_ptrs = [[0u64; 8]; SHM_RING_SLOTS];
            let mut done_dev_ptrs = [[0u64; 8]; SHM_RING_SLOTS];
            for slot in 0..SHM_RING_SLOTS {
                let ready_host =
                    (host_base as *mut u8).add(payload_bytes + slot * FLAG_SLOT_BYTES) as *mut core::ffi::c_void;
                let done_host = (host_base as *mut u8).add(payload_bytes + (SHM_RING_SLOTS + slot) * FLAG_SLOT_BYTES)
                    as *mut core::ffi::c_void;
                for g in 0..w {
                    let sub_host = (host_base as *mut u8).add((slot * w + g) * slot_bytes) as *mut core::ffi::c_void;
                    let mut dptr: cu::CUdeviceptr = 0;
                    let mut rptr: cu::CUdeviceptr = 0;
                    let mut cptr: cu::CUdeviceptr = 0;
                    if cu::cuCtxSetCurrent(ctxs[g].cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                        || cu::cuMemHostGetDevicePointer_v2(&mut dptr, sub_host, 0) != cu::CUresult::CUDA_SUCCESS
                        || cu::cuMemHostGetDevicePointer_v2(&mut rptr, ready_host, 0) != cu::CUresult::CUDA_SUCCESS
                        || cu::cuMemHostGetDevicePointer_v2(&mut cptr, done_host, 0) != cu::CUresult::CUDA_SUCCESS
                    {
                        let _ = cu::cuMemFreeHost(host_base);
                        return None;
                    }
                    dev_ptrs[slot][g] = dptr as u64;
                    ready_dev_ptrs[slot][g] = rptr as u64;
                    done_dev_ptrs[slot][g] = cptr as u64;
                }
            }
            Some(Self {
                host_base,
                dev_allocs: Vec::new(),
                slot_stride: (w * SHM_SLOT_FLOATS) as u32,
                dev_ptrs,
                ready_dev_ptrs,
                done_dev_ptrs,
            })
        }
    }
}

impl Drop for PinnedRingShm {
    fn drop(&mut self) {
        for (ctx, p) in self.dev_allocs.drain(..) {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
                let _ = cu::cuMemFree_v2(p);
            }
        }
        if !self.host_base.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuMemFreeHost(self.host_base);
            }
        }
    }
}

/// `TLLM_AR_LL=auto|0|1|host|push`: sentinel ("Lamport") one-shot all-reduce (`ll_allreduce_bf16`,
/// TensorRT-LLM / NCCL-LL style: data is its own ready flag) for small
/// (decode-sized) messages. `auto` (default) routes `len <= ll_max_floats(world)` to it, using peer
/// VRAM (`push`) on single-NUMA `world <= 4` boxes with full P2P and pinned host memory otherwise;
/// `1` forces it for every message up to [`LL_CAP_FLOATS`] per launch; `0` disables it.
fn ar_ll_setting() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("TLLM_AR_LL").unwrap_or_else(|_| "auto".into()).trim().to_ascii_lowercase())
}

/// Largest message (f32 elements) `TLLM_AR_LL=auto` sends over the LL path (`TLLM_AR_LL_MAX`
/// overrides). Measured crossover vs the flag-based spin kernels.
fn ll_max_floats(world: usize) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("TLLM_AR_LL_MAX").ok().and_then(|v| v.parse().ok()));
    env.unwrap_or(if world <= 4 { LL_AUTO_MAX_W4 } else { LL_AUTO_MAX_W8 })
}

/// `auto` crossover for `world <= 4` (single-NUMA push into peer VRAM). On 4x RTX A5000 PCIe Gen3,
/// `ll_allreduce_2stage_bf16` push mode (`poll_ns = 0`, 8 CTAs) beats `custom_allreduce_push_2stage_bf16`
/// across every decode/verify batch (`6656`: 16.1 vs 40.2 us min, `53248`: 79.5 vs 148.4 us,
/// `106496`: 149.2 vs 287.1 us, `212992`: 404.7 vs 559.6 us).
const LL_AUTO_MAX_W4: usize = 262_144;
/// `auto` crossover for `world > 4` (pinned host). On 8x 4090D dual-NUMA, `ll_allreduce_bf16` /
/// `ll_allreduce_2stage_bf16` handle `n < 8192` (`4096`: 16 us, `6144`: 22 us), `ll_allreduce_2stage_q8`
/// wins for `8192..49151` (`16384`: 25.7 us, `24576`: 31.5 us, `40960`: 47.5 us), and `p2p_ring_bf16`
/// wins from `49152` up to prefill (`65536`: 69 us, `81920`: 73 us, `122880`: 80 us, `196608`: 92.6 us).
const LL_AUTO_MAX_W8: usize = 49_151;
/// Elements per LL launch (bf16 on the wire, 8 per 16-byte line).
const LL_CAP_FLOATS: usize = 131_072;
const LL_SLOT_BYTES: usize = LL_CAP_FLOATS * 2;
/// Elements per Q8 LL 2-stage launch (14 elems per 16-byte line; exact multiple of `14 * 8 = 112`
/// so multi-chunk boundaries stay aligned to 14-element Q8 blocks, covering up to `262,192` elems
/// — every Glimmer/Nano/Flash decode & verify step — in ONE launch).
const LL_Q8_LINE_ELEMS: usize = 14;
const LL_Q8_CAP_FLOATS: usize = 18_728 * LL_Q8_LINE_ELEMS; // 262,192
const LL_Q8_MAX_LINES: usize = LL_Q8_CAP_FLOATS / LL_Q8_LINE_ELEMS;
const LL_Q8_SLOT_BYTES: usize = (LL_Q8_MAX_LINES * 16).next_multiple_of(256);
/// Triple-buffered: write `seq % 3`, re-arm `(seq + 1) % 3`, peers may still read `(seq - 1) % 3`.
const LL_BUFS: usize = 3;

/// Kill-switch for Lamport 2-stage Q8 all-reduce (`TLLM_AR_LL_Q8=0` disables and restores BF16;
/// `=1` forces Q8 for all 2-stage LL calls; default `auto` enables for `len >= ll_q8_min(world)`).
fn ar_ll_q8_setting() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("TLLM_AR_LL_Q8").unwrap_or_else(|_| "auto".into()).trim().to_ascii_lowercase())
}

/// Minimum length (f32 elements) for `ll_allreduce_2stage_q8` (`TLLM_AR_LL_Q8_MIN` overrides).
fn ll_q8_min(world: usize) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("TLLM_AR_LL_Q8_MIN").ok().and_then(|v| v.parse().ok()));
    env.unwrap_or(if world <= 4 { LL_Q8_MIN_W4 } else { LL_Q8_MIN_W8 })
}
const LL_Q8_MIN_W4: usize = 8_192;
const LL_Q8_MIN_W8: usize = 8_192;

/// `nanosleep` between failed LL Q8 polls (`TLLM_AR_LL_POLL_NS` overrides).
/// Measured on both 4x A5000 (`mode = 1`) and 8x 4090D (`mode = 0`, `4K..65K`): `0` ns minimizes
/// latency across the entire decode/verify range (25.7 us at 16K, 31.5 us at 24.6K, 47.5 us at 41K).
fn ll_q8_poll_ns() -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("TLLM_AR_LL_POLL_NS").ok().and_then(|v| v.parse().ok()));
    env.unwrap_or(0)
}

/// Upper bound on LL Q8 CTAs (`TLLM_AR_LL_CTAS` overrides; default 4 for peer-VRAM push / 32 for host).
/// On 4x A5000 Gen3 (`w <= 4`), 4 CTAs saturates BAR1 posted writes without thrashing (`129.5 us`
/// min / `135.1 us` med at `81,920` vs `146.5 / 156.5 us` at 8 CTAs).
fn ll_q8_max_ctas(push: bool) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("TLLM_AR_LL_CTAS").ok().and_then(|v| v.parse().ok()));
    env.unwrap_or(if push { 4 } else { 32 }).clamp(1, 64)
}

/// `nanosleep` between failed LL polls (`TLLM_AR_LL_POLL_NS` overrides).
/// Push mode (`mode == 1`) polls 100% local VRAM/L2 (zero PCIe reads), so `0` ns minimizes latency;
/// pinned host mode (`mode == 0`) backs off 200 ns from ~6K elems so spinning doesn't flood PCIe.
fn ll_poll_ns(n: usize, push: bool) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("TLLM_AR_LL_POLL_NS").ok().and_then(|v| v.parse().ok()));
    env.unwrap_or(if push || n < 6144 { 0 } else { 200 })
}

/// LL CTA size (`TLLM_AR_LL_THREADS`, default 256; the kernel is block-size agnostic).
fn ll_threads() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TLLM_AR_LL_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(256u32).clamp(32, 1024) / 32
            * 32
    })
}

/// Upper bound on LL CTAs (`TLLM_AR_LL_CTAS`, default 8 for peer-VRAM push / 32 for host, max 64).
/// On A5000 (`w <= 4`), 8 CTAs avoids BAR1 posted-write queue thrashing (`149 us` vs `246 us` at 106K).
fn ll_max_ctas(push: bool) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("TLLM_AR_LL_CTAS").ok().and_then(|v| v.parse().ok()));
    env.unwrap_or(if push { 8 } else { 32 }).clamp(1, 64)
}

/// `TLLM_AR_LL_2STAGE_MIN` (elements, default per world) switches the LL transport from the
/// one-shot to the two-shot kernel; `0` = always two-shot, huge = never.
fn ll_2stage_min(world: usize) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("TLLM_AR_LL_2STAGE_MIN").ok().and_then(|v| v.parse().ok()));
    env.unwrap_or(if world <= 4 { LL_2STAGE_MIN_W4 } else { LL_2STAGE_MIN_W8 })
}
const LL_2STAGE_MIN_W4: usize = 4_096;
const LL_2STAGE_MIN_W8: usize = 4_096;

fn ll_kernel_ptx() -> Option<String> {
    let src = crate::ptx::KERNELS_PTX;
    let mut out = String::new();
    for line in src.lines().take(64) {
        let t = line.trim_start();
        if t.starts_with(".version") || t.starts_with(".target") || t.starts_with(".address_size") {
            out.push_str(line);
            out.push('\n');
        }
    }
    for entry in
        ["ll_allreduce_bf16", "ll_allreduce_2stage_bf16", "ll_allreduce_2stage_q8", "p2p_ring_q8", "p2p_ring_bf16"]
    {
        let start = src.find(&format!(".visible .entry {entry}("))?;
        let body = &src[start..];
        let end = body.find("\n}\n")? + 3;
        out.push_str(&body[..end]);
    }
    if out.contains("call.uni") || out.contains("call ") {
        return None;
    }
    Some(out)
}

/// `TLLM_AR_P2P_RING=0|1|auto`: pipelined SM-push P2P Ring Reduce-Scatter + All-Gather
/// (`p2p_ring_q8` / `p2p_ring_bf16`) for large prefill collectives (`all_reduce_seg`).
fn ar_p2p_ring_setting() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("TLLM_AR_P2P_RING").unwrap_or_else(|_| "auto".into()).trim().to_ascii_lowercase())
}

/// `TLLM_AR_P2P_RING_FMT=auto|q8|bf16`: wire format for `P2pRingShm` (`auto` uses Q8 when
/// `ar_q8_enabled()` and `n % 32 == 0`, else BF16).
fn ar_p2p_ring_fmt() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("TLLM_AR_P2P_RING_FMT").unwrap_or_else(|_| "auto".into()).trim().to_ascii_lowercase()
    })
}

/// Explicit override for P2P Ring CTAs (`TLLM_AR_RING_CTAS`, clamped `1..=32`).
fn p2p_ring_ctas_override() -> Option<u32> {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_AR_RING_CTAS").ok().and_then(|v| v.parse().ok()).map(|c: u32| c.clamp(1, 32)))
}

/// Local-VRAM flag poll backoff (`TLLM_AR_RING_POLL_NS`, default 32 ns).
fn p2p_ring_poll_ns() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_AR_RING_POLL_NS").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}

/// Bidirectional dual-ring mode (opt-in `TLLM_AR_RING_BIDIR=1`; default `0` unidirectional CW-only ring).
/// Measured live on 2026-12-28: `bidir=1` collapsed dual-NUMA Gen4 prefill (Nano `1,940` vs `7,610 tok/s`,
/// Flash `805` vs `5,242 tok/s`) due to cross-link posted-write flow-control contention; unidirectional
/// CW-only 4-slot coalesced ring (`bidir=0`) wins decisively across both 8× A6000 and 8× 4090D.
fn p2p_ring_bidir() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| if std::env::var("TLLM_AR_RING_BIDIR").is_ok_and(|v| v == "1") { 1 } else { 0 })
}

/// Minimum length (f32 elements) for `all_reduce_gpu_spin` to route through `p2p_ring_bf16`
/// (`TLLM_AR_RING_SPIN_MIN`). Default: `49_152` on `w > 4` (beats pinned-host LL Q8 above 49K:
/// `65536`: 69 vs 89 us, `81920`: 73 us, `122880`: 80 us, `196608`: 92.6 us), disabled on `w <= 4`.
fn p2p_ring_spin_min(world: usize) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("TLLM_AR_RING_SPIN_MIN").ok().and_then(|v| v.parse().ok()));
    env.unwrap_or(if world > 4 { 49_152 } else { usize::MAX })
}

/// `TLLM_AR_CE_RING=0|1|auto`: copy-engine (`cuMemcpyPeerAsync`) P2P Ring Q8 for `all_reduce_seg`
/// (reuses `HostAr`'s GPU scratch with zero extra VRAM).
fn ar_ce_ring_setting() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("TLLM_AR_CE_RING").unwrap_or_else(|_| "0".into()).trim().to_ascii_lowercase())
}

/// `TLLM_AR_CE_RING_PUSH=1` (default) pushes to `next` on sender's stream; `0` pulls from `prev`.
fn ar_ce_ring_push() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_AR_CE_RING_PUSH").map(|v| v != "0").unwrap_or(true))
}

/// `TLLM_AR_P2P_DIRECT_Q8=1`: direct all-to-all copy-engine P2P Q8 reduce-scatter + all-gather
/// (benchmark/comparison mode reusing `HostAr`'s GPU scratch).
fn ar_p2p_direct_q8_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_AR_P2P_DIRECT_Q8").is_ok_and(|v| v == "1"))
}

/// Per-GPU `8,400,896 B` (~8.01 MiB) VRAM ring buffer for `p2p_ring_q8` / `p2p_ring_bf16`.
/// Matches `RING_*` constants (`32 CTAs * 4 slots * 64 KiB + 12 KiB flags`) in
/// `crates/tllm-kernels/src/kernels/ll_allreduce.rs`.
const P2P_RING_BUF_BYTES: usize = 8_400_896;

/// Pipelined SM-push P2P Ring transport (NCCL Ring-Simple style, zero host RAM bounce).
/// Ring order follows rank order `0 -> 1 -> ... -> (w - 1) -> 0`, which on dual-NUMA `w = 8`
/// (`{0..4}` on NUMA 0, `{4..8}` on NUMA 1) crosses UPI on only 2 of 8 edges (`3->4` and `7->0`).
struct P2pRingShm {
    dev_allocs: Vec<(Arc<CudaContext>, cu::CUdeviceptr)>,
    ptrs: [u64; 8],
    funcs_q8: Vec<cudarc::driver::CudaFunction>,
    funcs_bf16: Vec<cudarc::driver::CudaFunction>,
}

// SAFETY: peer-mapped `cuMemAlloc_v2` buffers touched only by stream-ordered `p2p_ring_*` kernels;
// freed once on `Drop`.
unsafe impl Send for P2pRingShm {}
unsafe impl Sync for P2pRingShm {}

impl P2pRingShm {
    fn allocate(ctxs: &[Arc<CudaContext>]) -> Option<Self> {
        let w = ctxs.len();
        let setting = ar_p2p_ring_setting();
        // `auto` enables SM-push P2P Ring on `w > 4` prefill (`all_reduce_seg`):
        // - Dual-NUMA `w > 4` Gen4: beats `host_q8` by 1.5x-2.0x on prefill and 2.0x-3.5x on large-batch decode
        //   (Flash `5,242 / 4,619 tok/s`, Nano `7,610 / 6,412 tok/s` with `bidir=0`).
        // - Single-NUMA `w == 4` Gen3 (4x A5000 `0,1,2` PIX + `3` PHB): measured live 2026-12-28,
        //   `host_q8` beat `p2p_ring` (`1,281 / 1,277` vs `1,095 / 1,093 tok/s`, `attn-ar+ffn-ar`
        //   `1,132` vs `1,394 ms`, single `39.1` vs `26.5 tok/s`).
        // `TLLM_AR_P2P_RING=1` forces on; `=0` forces off.
        let enabled = match setting {
            "0" | "off" | "false" => false,
            "1" | "on" | "true" => true,
            // `w == 2` (single PCIe P2P pair): measured live 2026-12-29 on 2x A6000 Ripple-65B, the Q8 SM-push
            // ring cut prefill all-reduce time 550 -> 350 ms per 4096-token chunk vs the pinned host ring.
            _ => w > 4 || w == 2,
        };
        if !enabled || w <= 1 || w > 8 {
            return None;
        }
        let distinct = (0..w).all(|i| (0..i).all(|j| ctxs[i].cu_device() != ctxs[j].cu_device()));
        if !distinct || !all_pairs_p2p(ctxs) {
            return None;
        }
        let ptx = ll_kernel_ptx()?;
        let mut funcs_q8 = Vec::with_capacity(w);
        let mut funcs_bf16 = Vec::with_capacity(w);
        for ctx in ctxs {
            let m = ctx.load_module(cudarc::nvrtc::Ptx::from_src(ptx.clone())).ok()?;
            funcs_q8.push(m.load_function("p2p_ring_q8").ok()?);
            funcs_bf16.push(m.load_function("p2p_ring_bf16").ok()?);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            for i in 0..w {
                if cu::cuCtxSetCurrent(ctxs[i].cu_ctx()) != cu::CUresult::CUDA_SUCCESS {
                    return None;
                }
                for j in 0..w {
                    if i == j {
                        continue;
                    }
                    let r = cu::cuCtxEnablePeerAccess(ctxs[j].cu_ctx(), 0);
                    if r != cu::CUresult::CUDA_SUCCESS && r != cu::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                        return None;
                    }
                }
            }
            let mut me = Self { dev_allocs: Vec::with_capacity(w), ptrs: [0u64; 8], funcs_q8, funcs_bf16 };
            for (g, ctx) in ctxs.iter().enumerate() {
                let mut p: cu::CUdeviceptr = 0;
                if cu::cuCtxSetCurrent(ctx.cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuMemAlloc_v2(&mut p, P2P_RING_BUF_BYTES) != cu::CUresult::CUDA_SUCCESS
                {
                    return None;
                }
                me.dev_allocs.push((ctx.clone(), p));
                if cu::cuMemsetD8_v2(p, 0, P2P_RING_BUF_BYTES) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuCtxSynchronize() != cu::CUresult::CUDA_SUCCESS
                {
                    return None;
                }
                me.ptrs[g] = p as u64;
            }
            tracing::info!(world = w, bytes_per_gpu = P2P_RING_BUF_BYTES, "tp all-reduce: P2P SM-push ring");
            Some(me)
        }
    }

    fn run(&self, g: usize, w: usize, k: &Kernels, own_buf: &mut CudaSlice<f32>, len: u32, use_q8: bool) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let n = len as usize;
        if n == 0 {
            return Ok(());
        }
        // Medium messages (`<= 524K`) use the minimum CTAs needed for 1 sub-chunk (`2` CTAs on w=8),
        // avoiding `membar.sys` serialization across 32 CTAs; large prefills use 32 CTAs for full
        // PCIe Gen4 posted-write concurrency.
        let ctas = if let Some(c) = p2p_ring_ctas_override() {
            c
        } else if n <= 524_288 {
            let per_seg = n.div_ceil(w);
            let chunk_elems = if use_q8 { 57_344 } else { 32_768 };
            per_seg.div_ceil(chunk_elems).clamp(2, 8) as u32
        } else {
            32
        };
        let bidir = p2p_ring_bidir();
        let max_valid = if use_q8 { n.div_ceil(LL_Q8_LINE_ELEMS) / w } else { n.div_ceil(8) / w };
        let mut ctas = ctas.min(max_valid.max(1) as u32).clamp(1, 32);
        if bidir != 0 && ctas >= 2 && (ctas & 1) != 0 {
            ctas = if ctas < 32 && ctas < max_valid as u32 { ctas + 1 } else { ctas - 1 };
        }
        let cfg = LaunchConfig { grid_dim: (ctas, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let next = (g + 1) % w;
        let prev = (g + w - 1) % w;
        let (own_base, next_base, prev_base) = (self.ptrs[g], self.ptrs[next], self.ptrs[prev]);
        let (off_u, rank, wu, poll_ns) = (0u32, g as u32, w as u32, p2p_ring_poll_ns());
        let func = if use_q8 { &self.funcs_q8[g] } else { &self.funcs_bf16[g] };
        let mut lb = k.stream().launch_builder(func);
        lb.arg(&mut *own_buf)
            .arg(&off_u)
            .arg(&own_base)
            .arg(&next_base)
            .arg(&prev_base)
            .arg(&rank)
            .arg(&wu)
            .arg(&len)
            .arg(&poll_ns)
            .arg(&bidir);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

impl Drop for P2pRingShm {
    fn drop(&mut self) {
        for (ctx, p) in self.dev_allocs.drain(..) {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
                let _ = cu::cuMemFree_v2(p);
            }
        }
    }
}

/// Sentinel-armed line buffers + per-rank step counters for `ll_allreduce_bf16`,
/// `ll_allreduce_2stage_bf16`, and `ll_allreduce_2stage_q8`.
struct LlShm {
    /// `0` = pinned host (each rank publishes once, peers read), `1` = push into peer VRAM inboxes.
    mode: u32,
    /// `ptrs[g][p]`: rank `p`'s base pointer as seen from rank `g`'s context.
    ptrs: [[u64; 8]; 8],
    buf_stride: u64,
    sender_stride: u64,
    funcs: Vec<cudarc::driver::CudaFunction>,
    /// Per-rank `[seq, finished_ctas, len0, len1, len2]` device counter (graph-replayable).
    seq: Vec<CudaSlice<u32>>,
    host_base: *mut core::ffi::c_void,
    /// Two-shot BF16 transport (`ll_allreduce_2stage_bf16`): `mode2 = 0` (pinned host) or `1` (peer VRAM push).
    mode2: u32,
    buf_stride2: u64,
    r_off2: u64,
    sender_stride2: u64,
    funcs2: Vec<cudarc::driver::CudaFunction>,
    seq2: Vec<CudaSlice<u32>>,
    ptrs2: [[u64; 8]; 8],
    host2: *mut core::ffi::c_void,
    /// Two-shot Q8 transport (`ll_allreduce_2stage_q8`, 14 elems / 16 B line, `0x80` sentinel):
    /// isolated from BF16 buffers so arbitrary BF16/Q8 calls interleave cleanly.
    mode_q8: u32,
    buf_stride_q8: u64,
    r_off_q8: u64,
    sender_stride_q8: u64,
    funcs_q8: Vec<cudarc::driver::CudaFunction>,
    seq_q8: Vec<CudaSlice<u32>>,
    ptrs_q8: [[u64; 8]; 8],
    host_q8: *mut core::ffi::c_void,
    has_q8: bool,
    dev_allocs: Vec<(Arc<CudaContext>, cu::CUdeviceptr)>,
}

// SAFETY: raw buffers are only touched by `ll_allreduce_*` launches ordered on each rank's stream
// (LL sentinels order cross-rank access); freed once on `Drop`.
unsafe impl Send for LlShm {}
unsafe impl Sync for LlShm {}

impl LlShm {
    fn allocate(ctxs: &[Arc<CudaContext>], streams: &[Arc<CudaStream>]) -> Option<Self> {
        let w = ctxs.len();
        let setting = ar_ll_setting();
        if w <= 1 || w > 8 || matches!(setting, "0" | "off" | "false") {
            return None;
        }
        let distinct = (0..w).all(|i| (0..i).all(|j| ctxs[i].cu_device() != ctxs[j].cu_device()));
        let want_push = match std::env::var("TLLM_AR_LL_MODE").ok().as_deref() {
            Some("push") => true,
            Some("host") => false,
            _ => setting == "push" || (setting != "host" && w <= 4),
        };
        let want_q8 = !matches!(ar_ll_q8_setting(), "0" | "off" | "false");
        let ptx = ll_kernel_ptx()?;
        let mut funcs = Vec::with_capacity(w);
        let mut funcs2 = Vec::with_capacity(w);
        let mut funcs_q8 = Vec::with_capacity(w);
        for ctx in ctxs {
            let m = ctx.load_module(cudarc::nvrtc::Ptx::from_src(ptx.clone())).ok()?;
            funcs.push(m.load_function("ll_allreduce_bf16").ok()?);
            funcs2.push(m.load_function("ll_allreduce_2stage_bf16").ok()?);
            funcs_q8.push(m.load_function("ll_allreduce_2stage_q8").ok()?);
        }
        let seq = streams.iter().map(|s| s.alloc_zeros::<u32>(5)).collect::<Result<Vec<_>, _>>().ok()?;
        let seq2 = streams.iter().map(|s| s.alloc_zeros::<u32>(5)).collect::<Result<Vec<_>, _>>().ok()?;
        let seq_q8 = streams.iter().map(|s| s.alloc_zeros::<u32>(5)).collect::<Result<Vec<_>, _>>().ok()?;
        let mut me = Self {
            mode: 0,
            ptrs: [[0u64; 8]; 8],
            buf_stride: 0,
            sender_stride: 0,
            funcs,
            seq,
            host_base: core::ptr::null_mut(),
            mode2: 0,
            buf_stride2: 0,
            r_off2: 0,
            sender_stride2: 0,
            funcs2,
            seq2,
            ptrs2: [[0u64; 8]; 8],
            host2: core::ptr::null_mut(),
            mode_q8: 0,
            buf_stride_q8: 0,
            r_off_q8: 0,
            sender_stride_q8: 0,
            funcs_q8,
            seq_q8,
            ptrs_q8: [[0u64; 8]; 8],
            host_q8: core::ptr::null_mut(),
            has_q8: false,
            dev_allocs: Vec::new(),
        };
        let can_push = want_push && distinct && all_pairs_p2p(ctxs);
        if can_push && me.alloc_push(ctxs) {
            tracing::info!(world = w, "tp all-reduce: LL one-shot (peer VRAM push)");
            if me.alloc_push2(ctxs) {
                tracing::info!(world = w, "tp all-reduce: LL two-shot BF16 (peer VRAM push)");
            } else {
                me.alloc_host2(ctxs)?;
            }
            if want_q8 {
                if me.alloc_push_q8(ctxs) {
                    tracing::info!(world = w, "tp all-reduce: LL two-shot Q8 (peer VRAM push)");
                } else if me.alloc_host_q8(ctxs).is_some() {
                    tracing::info!(world = w, "tp all-reduce: LL two-shot Q8 (pinned host)");
                }
            }
        } else if me.alloc_host(ctxs) {
            tracing::info!(world = w, "tp all-reduce: LL one-shot (pinned host)");
            me.alloc_host2(ctxs)?;
            if want_q8 && me.alloc_host_q8(ctxs).is_some() {
                tracing::info!(world = w, "tp all-reduce: LL two-shot Q8 (pinned host)");
            }
        } else {
            return None;
        }
        for s in streams {
            s.synchronize().ok()?;
        }
        Some(me)
    }

    fn alloc_host_q8(&mut self, ctxs: &[Arc<CudaContext>]) -> Option<()> {
        let w = ctxs.len();
        self.host_q8 = alloc_mapped_host_bytes(
            ctxs,
            LL_BUFS * w * 2 * LL_Q8_SLOT_BYTES,
            2 * LL_Q8_SLOT_BYTES,
            0x80u8,
            &mut self.ptrs_q8,
        )?;
        self.mode_q8 = 0;
        self.buf_stride_q8 = (w * 2 * LL_Q8_SLOT_BYTES) as u64;
        self.r_off_q8 = LL_Q8_SLOT_BYTES as u64;
        self.sender_stride_q8 = 0;
        self.has_q8 = true;
        Some(())
    }

    fn alloc_push_q8(&mut self, ctxs: &[Arc<CudaContext>]) -> bool {
        let w = ctxs.len();
        // Stage-1 inbox per sender holds `ceil(LL_Q8_MAX_LINES / w)` lines (`~1.8 MiB/GPU` total).
        let s1_lines = LL_Q8_MAX_LINES.div_ceil(w);
        let s1_stride = (s1_lines * 16).next_multiple_of(256);
        let r_off = w * s1_stride;
        let buf_stride = r_off + LL_Q8_SLOT_BYTES;
        let bytes = LL_BUFS * buf_stride;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            for (q, ctx) in ctxs.iter().enumerate() {
                let mut p: cu::CUdeviceptr = 0;
                if cu::cuCtxSetCurrent(ctx.cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuMemAlloc_v2(&mut p, bytes) != cu::CUresult::CUDA_SUCCESS
                {
                    return false;
                }
                self.dev_allocs.push((ctx.clone(), p));
                if cu::cuMemsetD8_v2(p, 0x80, bytes) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuCtxSynchronize() != cu::CUresult::CUDA_SUCCESS
                {
                    return false;
                }
                for g in 0..w {
                    self.ptrs_q8[g][q] = p as u64;
                }
            }
        }
        self.mode_q8 = 1;
        self.buf_stride_q8 = buf_stride as u64;
        self.r_off_q8 = r_off as u64;
        self.sender_stride_q8 = s1_stride as u64;
        self.has_q8 = true;
        true
    }

    fn alloc_host2(&mut self, ctxs: &[Arc<CudaContext>]) -> Option<()> {
        let w = ctxs.len();
        self.host2 = alloc_mapped_host(ctxs, LL_BUFS * w * 2 * LL_SLOT_BYTES, 2 * LL_SLOT_BYTES, &mut self.ptrs2)?;
        self.mode2 = 0;
        self.buf_stride2 = (w * 2 * LL_SLOT_BYTES) as u64;
        self.r_off2 = LL_SLOT_BYTES as u64;
        self.sender_stride2 = 0;
        Some(())
    }

    fn alloc_push2(&mut self, ctxs: &[Arc<CudaContext>]) -> bool {
        let w = ctxs.len();
        // Stage-1 inbox per sender holds `ceil(lines / w) <= LL_CAP_FLOATS / 16` lines = `LL_SLOT_BYTES / 2` bytes.
        let s1_stride = LL_SLOT_BYTES / 2;
        let r_off = 8 * s1_stride;
        let buf_stride = r_off + LL_SLOT_BYTES;
        let bytes = LL_BUFS * buf_stride; // 3 * 1.25 MiB = 3.75 MiB per GPU

        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            for (q, ctx) in ctxs.iter().enumerate() {
                let mut p: cu::CUdeviceptr = 0;
                if cu::cuCtxSetCurrent(ctx.cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuMemAlloc_v2(&mut p, bytes) != cu::CUresult::CUDA_SUCCESS
                {
                    return false;
                }
                self.dev_allocs.push((ctx.clone(), p));
                if cu::cuMemsetD16_v2(p, 0x8000, bytes / 2) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuCtxSynchronize() != cu::CUresult::CUDA_SUCCESS
                {
                    return false;
                }
                for g in 0..w {
                    self.ptrs2[g][q] = p as u64;
                }
            }
        }
        self.mode2 = 1;
        self.buf_stride2 = buf_stride as u64;
        self.r_off2 = r_off as u64;
        self.sender_stride2 = s1_stride as u64;
        true
    }

    fn alloc_push(&mut self, ctxs: &[Arc<CudaContext>]) -> bool {
        let w = ctxs.len();
        let bytes = LL_BUFS * 8 * LL_SLOT_BYTES;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            for i in 0..w {
                if cu::cuCtxSetCurrent(ctxs[i].cu_ctx()) != cu::CUresult::CUDA_SUCCESS {
                    return false;
                }
                for j in 0..w {
                    if i == j {
                        continue;
                    }
                    let r = cu::cuCtxEnablePeerAccess(ctxs[j].cu_ctx(), 0);
                    if r != cu::CUresult::CUDA_SUCCESS && r != cu::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                        return false;
                    }
                }
            }
            for (q, ctx) in ctxs.iter().enumerate() {
                let mut p: cu::CUdeviceptr = 0;
                if cu::cuCtxSetCurrent(ctx.cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuMemAlloc_v2(&mut p, bytes) != cu::CUresult::CUDA_SUCCESS
                {
                    return false; // `Drop` frees the earlier inboxes
                }
                self.dev_allocs.push((ctx.clone(), p));
                if cu::cuMemsetD16_v2(p, 0x8000, bytes / 2) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuCtxSynchronize() != cu::CUresult::CUDA_SUCCESS
                {
                    return false;
                }
                for g in 0..w {
                    self.ptrs[g][q] = p as u64;
                }
            }
        }
        self.mode = 1;
        self.buf_stride = (8 * LL_SLOT_BYTES) as u64;
        self.sender_stride = LL_SLOT_BYTES as u64;
        true
    }

    fn alloc_host(&mut self, ctxs: &[Arc<CudaContext>]) -> bool {
        for (ctx, p) in self.dev_allocs.drain(..) {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
                let _ = cu::cuMemFree_v2(p);
            }
        }
        let w = ctxs.len();
        match alloc_mapped_host(ctxs, LL_BUFS * w * LL_SLOT_BYTES, LL_SLOT_BYTES, &mut self.ptrs) {
            Some(h) => self.host_base = h,
            None => return false,
        }
        self.mode = 0;
        self.buf_stride = (w * LL_SLOT_BYTES) as u64;
        self.sender_stride = 0;
        true
    }

    /// One two-shot Q8 launch per `<= LL_Q8_CAP_FLOATS` chunk on rank `g`'s kernel stream.
    fn run_2stage_q8(&self, g: usize, w: usize, k: &Kernels, own_buf: &mut CudaSlice<f32>, len: u32) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let total = len as usize;
        let push = self.mode_q8 == 1;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(LL_Q8_CAP_FLOATS);
            let lines = chunk.div_ceil(LL_Q8_LINE_ELEMS);
            let seg = lines.div_ceil(w).max(1) as u32;
            let threads = ll_threads();
            // Cap CTAs at `ceil(seg / threads)` so every CTA participates in Phase 1 publish,
            // making Phase 0 re-arming airtight even when `stale_lines > lines`.
            let ctas = seg.div_ceil(threads).clamp(1, ll_q8_max_ctas(push));
            let cfg = LaunchConfig { grid_dim: (ctas, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
            let (off_u, rank, wu, n, poll_ns) = (off as u32, g as u32, w as u32, chunk as u32, ll_q8_poll_ns());
            let p = &self.ptrs_q8[g];
            let mut lb = k.stream().launch_builder(&self.funcs_q8[g]);
            lb.arg(&mut *own_buf)
                .arg(&off_u)
                .arg(&p[0])
                .arg(&p[1])
                .arg(&p[2])
                .arg(&p[3])
                .arg(&p[4])
                .arg(&p[5])
                .arg(&p[6])
                .arg(&p[7])
                .arg(&rank)
                .arg(&wu)
                .arg(&n)
                .arg(&self.seq_q8[g])
                .arg(&self.buf_stride_q8)
                .arg(&self.r_off_q8)
                .arg(&self.sender_stride_q8)
                .arg(&self.mode_q8)
                .arg(&poll_ns);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe { lb.launch(cfg) }?;
            off += chunk;
        }
        Ok(())
    }

    /// One two-shot launch per `<= LL_CAP_FLOATS` chunk on rank `g`'s kernel stream.
    fn run_2stage(&self, g: usize, w: usize, k: &Kernels, own_buf: &mut CudaSlice<f32>, len: u32) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let total = len as usize;
        let push = self.mode2 == 1;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(LL_CAP_FLOATS);
            let lines = chunk.div_ceil(8) as u32;
            let threads = ll_threads();
            let ctas = lines.div_ceil(threads).clamp(1, ll_max_ctas(push));
            let cfg = LaunchConfig { grid_dim: (ctas, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
            let (off_u, rank, wu, n, poll_ns) = (off as u32, g as u32, w as u32, chunk as u32, ll_poll_ns(chunk, push));
            let p = &self.ptrs2[g];
            let mut lb = k.stream().launch_builder(&self.funcs2[g]);
            lb.arg(&mut *own_buf)
                .arg(&off_u)
                .arg(&p[0])
                .arg(&p[1])
                .arg(&p[2])
                .arg(&p[3])
                .arg(&p[4])
                .arg(&p[5])
                .arg(&p[6])
                .arg(&p[7])
                .arg(&rank)
                .arg(&wu)
                .arg(&n)
                .arg(&self.seq2[g])
                .arg(&self.buf_stride2)
                .arg(&self.r_off2)
                .arg(&self.sender_stride2)
                .arg(&self.mode2)
                .arg(&poll_ns);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe { lb.launch(cfg) }?;
            off += chunk;
        }
        Ok(())
    }

    /// One LL launch per `<= LL_CAP_FLOATS` chunk on rank `g`'s kernel stream.
    fn run(&self, g: usize, w: usize, k: &Kernels, own_buf: &mut CudaSlice<f32>, len: u32) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let total = len as usize;
        let push = self.mode == 1;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(LL_CAP_FLOATS);
            let lines = chunk.div_ceil(8) as u32;
            let threads = ll_threads();
            let ctas = lines.div_ceil(threads).clamp(1, ll_max_ctas(push));
            let cfg = LaunchConfig { grid_dim: (ctas, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
            let (off_u, rank, wu, n, poll_ns) = (off as u32, g as u32, w as u32, chunk as u32, ll_poll_ns(chunk, push));
            let p = &self.ptrs[g];
            let mut lb = k.stream().launch_builder(&self.funcs[g]);
            lb.arg(&mut *own_buf)
                .arg(&off_u)
                .arg(&p[0])
                .arg(&p[1])
                .arg(&p[2])
                .arg(&p[3])
                .arg(&p[4])
                .arg(&p[5])
                .arg(&p[6])
                .arg(&p[7])
                .arg(&rank)
                .arg(&wu)
                .arg(&n)
                .arg(&self.seq[g])
                .arg(&self.buf_stride)
                .arg(&self.sender_stride)
                .arg(&self.mode)
                .arg(&poll_ns);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe { lb.launch(cfg) }?;
            off += chunk;
        }
        Ok(())
    }
}

impl Drop for LlShm {
    fn drop(&mut self) {
        for (ctx, p) in self.dev_allocs.drain(..) {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
                let _ = cu::cuMemFree_v2(p);
            }
        }
        for h in [self.host_base, self.host2, self.host_q8] {
            if !h.is_null() {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                unsafe {
                    let _ = cu::cuMemFreeHost(h);
                }
            }
        }
    }
}

/// Portable device-mapped pinned allocation of `bytes`, filled with `fill_byte` (`0x80` for Q8).
fn alloc_mapped_host_bytes(
    ctxs: &[Arc<CudaContext>],
    bytes: usize,
    slot_bytes: usize,
    fill_byte: u8,
    ptrs: &mut [[u64; 8]; 8],
) -> Option<*mut core::ffi::c_void> {
    let mut base: *mut core::ffi::c_void = core::ptr::null_mut();
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
    unsafe {
        if cu::cuCtxSetCurrent(ctxs[0].cu_ctx()) != cu::CUresult::CUDA_SUCCESS
            || cu::cuMemHostAlloc(&mut base, bytes, CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP) != cu::CUresult::CUDA_SUCCESS
            || base.is_null()
        {
            return None;
        }
        core::ptr::write_bytes(base as *mut u8, fill_byte, bytes);
        for (g, ctx) in ctxs.iter().enumerate() {
            for (p, slot) in ptrs[g].iter_mut().enumerate().take(ctxs.len()) {
                let h = (base as *mut u8).add(p * slot_bytes) as *mut core::ffi::c_void;
                let mut d: cu::CUdeviceptr = 0;
                if cu::cuCtxSetCurrent(ctx.cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuMemHostGetDevicePointer_v2(&mut d, h, 0) != cu::CUresult::CUDA_SUCCESS
                {
                    let _ = cu::cuMemFreeHost(base);
                    return None;
                }
                *slot = d as u64;
            }
        }
    }
    Some(base)
}

/// Portable device-mapped pinned allocation of `bytes`, armed with bf16 `-0.0` (`0x8000`);
/// `ptrs[g][p]` = rank `p`'s slot (`base + p * slot_bytes`) as seen from rank `g`'s context.
fn alloc_mapped_host(
    ctxs: &[Arc<CudaContext>],
    bytes: usize,
    slot_bytes: usize,
    ptrs: &mut [[u64; 8]; 8],
) -> Option<*mut core::ffi::c_void> {
    let mut base: *mut core::ffi::c_void = core::ptr::null_mut();
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
    unsafe {
        if cu::cuCtxSetCurrent(ctxs[0].cu_ctx()) != cu::CUresult::CUDA_SUCCESS
            || cu::cuMemHostAlloc(&mut base, bytes, CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP) != cu::CUresult::CUDA_SUCCESS
            || base.is_null()
        {
            return None;
        }
        core::slice::from_raw_parts_mut(base as *mut u16, bytes / 2).fill(0x8000);
        for (g, ctx) in ctxs.iter().enumerate() {
            for (p, slot) in ptrs[g].iter_mut().enumerate().take(ctxs.len()) {
                let h = (base as *mut u8).add(p * slot_bytes) as *mut core::ffi::c_void;
                let mut d: cu::CUdeviceptr = 0;
                if cu::cuCtxSetCurrent(ctx.cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                    || cu::cuMemHostGetDevicePointer_v2(&mut d, h, 0) != cu::CUresult::CUDA_SUCCESS
                {
                    let _ = cu::cuMemFreeHost(base);
                    return None;
                }
                *slot = d as u64;
            }
        }
    }
    Some(base)
}

struct RawCudaEvent(cu::CUevent);

// SAFETY: `CUevent` handles are thread-safe across CUDA streams/contexts; lifetime is tied to `TpEventBarrier`.
unsafe impl Send for RawCudaEvent {}
unsafe impl Sync for RawCudaEvent {}

impl RawCudaEvent {
    fn new_disable_timing(ctx: &CudaContext) -> Result<Self> {
        let mut ev: cu::CUevent = std::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let set_res = cu::cuCtxSetCurrent(ctx.cu_ctx());
            if set_res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuCtxSetCurrent failed while creating event: {:?}", set_res);
            }
            let res = cu::cuEventCreate(&mut ev, CU_EVENT_DISABLE_TIMING);
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuEventCreate(CU_EVENT_DISABLE_TIMING) failed: {:?}", res);
            }
        }
        Ok(Self(ev))
    }
}

impl Drop for RawCudaEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuEventDestroy_v2(self.0);
            }
        }
    }
}

/// Thread-safe (`Send + Sync`) GPU cross-stream event barrier + PCIe zero-copy ring all-reduce
/// across all GPUs in a [`TpGroup`].
///
/// Replaces both `cuStreamSynchronize()` CPU stalls AND unsupported cross-PHB/NODE/SYS
/// `cuMemcpyPeerAsync` driver fallbacks with device-mapped pinned host memory + pure `CUevent` sync.
pub struct TpEventBarrier {
    ctxs: Vec<Arc<CudaContext>>,
    streams: Vec<Arc<CudaStream>>,
    ready: Vec<RawCudaEvent>,
    done: Vec<RawCudaEvent>,
    /// Third barrier event used exclusively by the 2-level hierarchical Q8 cross-NUMA step so
    /// consecutive pieces never reuse `ready` without an intervening host barrier.
    mid: Vec<RawCudaEvent>,
    ring_events: Vec<[RawCudaEvent; SHM_RING_SLOTS]>,
    push_p2p: Option<PushP2pShm>,
    shm: Option<PinnedRingShm>,
    /// NCCL-LL one-shot / two-shot transport for small messages (`TLLM_AR_LL`).
    ll: Option<LlShm>,
    /// Pipelined SM-push P2P Ring transport for large prefill messages (`TLLM_AR_P2P_RING`).
    p2p_ring: Option<P2pRingShm>,
    /// Per-rank device ring counter `[seq, finished_ctas]` for the spin all-reduce (graph-replayable).
    spin_seq: Vec<CudaSlice<u32>>,
    /// Every GPU pair supports peer access (P2P copy-engine segmented all-reduce usable).
    p2p: bool,
    /// Host-staged bf16 all-reduce state (used for large messages when `!p2p`).
    host_ar: Option<HostAr>,
    /// Runtime-configurable spin strategy (`0 = auto`, `1 = 1stage_bf16`, `2 = 2stage_bf16`, `3 = 1stage_f32`).
    spin_strategy: AtomicUsize,
    per_rank_seq: Vec<AtomicUsize>,
}

impl TpEventBarrier {
    pub fn new(ctxs: &[Arc<CudaContext>], streams: &[Arc<CudaStream>]) -> Result<Self> {
        let w = ctxs.len();
        let mut ready = Vec::with_capacity(w);
        let mut done = Vec::with_capacity(w);
        let mut mid = Vec::with_capacity(w);
        let mut ring_events = Vec::with_capacity(w);
        let mut per_rank_seq = Vec::with_capacity(w);
        for ctx in ctxs {
            ready.push(RawCudaEvent::new_disable_timing(ctx)?);
            done.push(RawCudaEvent::new_disable_timing(ctx)?);
            mid.push(RawCudaEvent::new_disable_timing(ctx)?);
            ring_events.push([
                RawCudaEvent::new_disable_timing(ctx)?,
                RawCudaEvent::new_disable_timing(ctx)?,
                RawCudaEvent::new_disable_timing(ctx)?,
                RawCudaEvent::new_disable_timing(ctx)?,
                RawCudaEvent::new_disable_timing(ctx)?,
                RawCudaEvent::new_disable_timing(ctx)?,
                RawCudaEvent::new_disable_timing(ctx)?,
                RawCudaEvent::new_disable_timing(ctx)?,
            ]);
            per_rank_seq.push(AtomicUsize::new(0));
        }
        let push_p2p = PushP2pShm::allocate(ctxs);
        let shm = PinnedRingShm::allocate(ctxs);
        let ll = LlShm::allocate(ctxs, streams);
        let p2p_ring = P2pRingShm::allocate(ctxs);
        let spin_seq = streams.iter().map(|s| s.alloc_zeros::<u32>(2)).collect::<Result<Vec<_>, _>>()?;
        for s in streams {
            s.synchronize()?;
        }
        let p2p = all_pairs_p2p(ctxs);
        let want_host = !(p2p && std::env::var("TLLM_AR_HOST").is_ok_and(|v| v == "0"));
        let host_ar = if w > 1 && want_host && Self::seg_min() > 0 { HostAr::allocate(ctxs, streams) } else { None };
        let init_strat = std::env::var("TLLM_AR_STRATEGY").ok().map(|s| Self::parse_strategy_code(&s)).unwrap_or(0);
        tracing::info!(
            world = w,
            p2p,
            push_p2p = push_p2p.is_some(),
            p2p_ring = p2p_ring.is_some(),
            ll = ll.as_ref().map(|l| if l.mode == 1 { "push" } else { "host" }).unwrap_or("off"),
            ll2 = ll.as_ref().map(|l| if l.mode2 == 1 { "push" } else { "host" }).unwrap_or("off"),
            ll_q8 =
                ll.as_ref().filter(|l| l.has_q8).map(|l| if l.mode_q8 == 1 { "push" } else { "host" }).unwrap_or("off"),
            host_ar_cap = host_ar.as_ref().map(|h| h.cap).unwrap_or(0),
            host_hier = host_ar.as_ref().is_some_and(|h| h.hier_hosts.is_some()),
            host_cpu = ar_host_cpu_enabled(),
            bf16_spin = ar_bf16_enabled(),
            two_stage_min = ar_2stage_min(),
            "tp all-reduce transports"
        );
        Ok(Self {
            ctxs: ctxs.to_vec(),
            streams: streams.to_vec(),
            ready,
            done,
            mid,
            ring_events,
            push_p2p,
            shm,
            ll,
            p2p_ring,
            spin_seq,
            p2p,
            host_ar,
            spin_strategy: AtomicUsize::new(init_strat),
            per_rank_seq,
        })
    }

    fn parse_strategy_code(s: &str) -> usize {
        match s.trim().to_ascii_lowercase().as_str() {
            "1stage" | "1stage_bf16" | "oneshot" => 1,
            "2stage" | "2stage_bf16" | "twoshot" => 2,
            "f32" | "1stage_f32" => 3,
            "off" | "none" | "false" | "ring" | "host" | "p2p" => 4,
            _ => 0,
        }
    }

    pub fn set_strategy(&self, s: &str) {
        self.spin_strategy.store(Self::parse_strategy_code(s), Ordering::Relaxed);
    }

    #[inline]
    pub fn has_shm(&self) -> bool {
        self.shm.is_some()
    }

    #[inline]
    pub fn spin_enabled(&self) -> bool {
        (self.push_p2p.is_some() || self.shm.is_some() || self.ll.is_some())
            && self.spin_strategy.load(Ordering::Relaxed) != 4
    }

    /// `vLLM` `custom_all_reduce.cuh`-style single-kernel GPU-spinning 1-stage / 2-stage PCIe all-reduce:
    /// Prefers Push-Only P2P BAR1 (`0` PCIe reads!) when peer access is enabled and `len <= 131_072`,
    /// falling back to pinned-host 1-stage/2-stage BF16 spin for larger messages or non-P2P topologies.
    pub fn all_reduce_gpu_spin(
        &self,
        g: usize,
        w: usize,
        k: &Kernels,
        own_buf: &mut CudaSlice<f32>,
        len: u32,
    ) -> Option<Result<()>> {
        if w <= 1 || len == 0 {
            return Some(Ok(()));
        }
        let strat = self.spin_strategy.load(Ordering::Relaxed);
        if strat == 4 {
            return None;
        }
        let ll_forced = matches!(ar_ll_setting(), "1" | "on" | "true");
        if !ll_forced {
            if let Some(ring) = self.p2p_ring.as_ref() {
                if strat != 3 && len as usize >= p2p_ring_spin_min(w) {
                    let use_q8 = ar_p2p_ring_fmt() == "q8";
                    return Some(ring.run(g, w, k, own_buf, len, use_q8));
                }
            }
        }
        if let Some(ll) = self.ll.as_ref() {
            if strat != 3 && (ll_forced || len as usize <= ll_max_floats(w)) {
                let q8_setting = ar_ll_q8_setting();
                let q8_forced = matches!(q8_setting, "1" | "on" | "true");
                let q8_on = ll.has_q8
                    && (q8_forced || (!matches!(q8_setting, "0" | "off" | "false") && len as usize >= ll_q8_min(w)));
                if q8_on && (q8_forced || len as usize >= ll_2stage_min(w)) {
                    return Some(ll.run_2stage_q8(g, w, k, own_buf, len));
                }
                if len as usize >= ll_2stage_min(w) {
                    return Some(ll.run_2stage(g, w, k, own_buf, len));
                }
                return Some(ll.run(g, w, k, own_buf, len));
            }
        }
        let use_bf16 = strat != 3 && ar_bf16_enabled();
        let allow_2stage = strat != 1 && ar_2stage_enabled();
        let force_2stage = strat == 2;
        let two_stage_min = ar_2stage_min();
        if use_bf16 {
            if let Some(pp) = self.push_p2p.as_ref() {
                let mut run_push = || -> Result<()> {
                    let total = len as usize;
                    let mut off = 0usize;
                    while off < total {
                        let chunk = (total - off).min(PUSH_P2P_MAX_FLOATS);
                        if (force_2stage || (allow_2stage && w > 2 && chunk > two_stage_min))
                            && chunk.is_multiple_of(w * 8)
                        {
                            k.custom_allreduce_push_2stage_bf16(
                                own_buf,
                                off as u32,
                                &pp.ptrs,
                                g as u32,
                                w as u32,
                                chunk as u32,
                            )?;
                        } else {
                            k.custom_allreduce_push_1stage_bf16(
                                own_buf,
                                off as u32,
                                &pp.ptrs,
                                g as u32,
                                w as u32,
                                chunk as u32,
                            )?;
                        }
                        off += chunk;
                    }
                    Ok(())
                };
                return Some(run_push());
            }
        }
        let shm = self.shm.as_ref()?;
        let mut run = || -> Result<()> {
            let total = len as usize;
            let mut off = 0usize;
            while off < total {
                let chunk = (total - off).min(SHM_SLOT_FLOATS);
                let flag_stride = (FLAG_SLOT_BYTES / 4) as u32;
                if !use_bf16 {
                    k.custom_allreduce_1stage(
                        own_buf,
                        off as u32,
                        &shm.dev_ptrs[0],
                        shm.ready_dev_ptrs[0][g],
                        shm.done_dev_ptrs[0][g],
                        g as u32,
                        w as u32,
                        chunk as u32,
                        &self.spin_seq[g],
                        shm.slot_stride,
                        flag_stride,
                    )?;
                } else if (force_2stage || (allow_2stage && w > 2 && chunk > two_stage_min))
                    && chunk <= SHM_SLOT_FLOATS
                    && chunk.is_multiple_of(w * 8)
                {
                    k.custom_allreduce_2stage_bf16(
                        own_buf,
                        off as u32,
                        &shm.dev_ptrs[0],
                        shm.ready_dev_ptrs[0][g],
                        shm.done_dev_ptrs[0][g],
                        g as u32,
                        w as u32,
                        chunk as u32,
                        &self.spin_seq[g],
                        shm.slot_stride,
                        flag_stride,
                    )?;
                } else {
                    k.custom_allreduce_1stage_bf16(
                        own_buf,
                        off as u32,
                        &shm.dev_ptrs[0],
                        shm.ready_dev_ptrs[0][g],
                        shm.done_dev_ptrs[0][g],
                        g as u32,
                        w as u32,
                        chunk as u32,
                        &self.spin_seq[g],
                        shm.slot_stride,
                        flag_stride,
                    )?;
                }
                off += chunk;
            }
            Ok(())
        };
        Some(run())
    }

    /// Minimum all-reduce length (f32 elements) routed to [`Self::all_reduce_seg`] instead of the
    /// GPU-spinning kernel. Default `SHM_SLOT_FLOATS` (`524_288`) keeps every decode/verify step
    /// (`<= 64 x 8192`) in ONE single spin launch (`1stage_bf16` / `2stage_bf16`) and routes large
    /// prefill chunks (`m >= 256`) to the 1-shot parallel host-SIMD reduction!
    pub fn seg_min() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("TLLM_AR_SEG_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(SHM_SLOT_FLOATS))
    }

    /// Copy-engine reduce-scatter + all-gather all-reduce for large messages (NCCL ring-style
    /// traffic: each GPU moves `2 (w-1)/w * len` floats over P2P instead of `w * len` through host
    /// RAM). `peer(p)` returns GPU `p`'s partial buffer (`peer(g)` is `own`). `recv` must hold
    /// `(w-1) * ceil(len/w)` floats. Returns `None` when the message is too small or `recv` too short.
    ///
    /// Ordering: three host-barrier + `CUevent` fences: (1) all partials ready, (2) every GPU's
    /// segment reduced in place, (3) every GPU finished gathering (so the caller may overwrite `own`).
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_seg<'a>(
        &self,
        g: usize,
        w: usize,
        k: &Kernels,
        s: &Arc<CudaStream>,
        own: &mut CudaSlice<f32>,
        peer: &dyn Fn(usize) -> &'a CudaSlice<f32>,
        recv: &mut CudaSlice<f32>,
        len: u32,
        barrier: &std::sync::Barrier,
    ) -> Option<Result<()>> {
        let n = len as usize;
        let min = Self::seg_min();
        if w <= 1 || min == 0 || n < min {
            return None;
        }
        if !ar_p2p_direct_q8_enabled() && ar_ce_ring_setting() != "1" {
            if let Some(ring) = self.p2p_ring.as_ref() {
                let use_q8 = match ar_p2p_ring_fmt() {
                    "bf16" => false,
                    "q8" => true,
                    _ => ar_q8_enabled(),
                };
                return Some(ring.run(g, w, k, own, len, use_q8));
            }
        }
        if ar_ce_ring_setting() == "1" && self.p2p && n.is_multiple_of(32) {
            if let Some(ha) = self.host_ar.as_ref() {
                return Some(self.all_reduce_p2p_ce_ring_q8(ha, g, w, k, s, own, n, barrier));
            }
        }
        if ar_p2p_direct_q8_enabled() && self.p2p && n.is_multiple_of(32) {
            if let Some(ha) = self.host_ar.as_ref() {
                return Some(self.all_reduce_p2p_direct_q8(ha, g, w, k, s, own, n, barrier));
            }
        }
        if let Some(ha) = self.host_ar.as_ref() {
            return Some(self.all_reduce_host(ha, g, w, k, s, own, n, barrier));
        }
        if !self.p2p {
            return None;
        }
        let seg = n.div_ceil(w).next_multiple_of(64);
        if recv.len() < (w - 1) * seg {
            return None;
        }
        let range = |p: usize| ((p * seg).min(n), ((p + 1) * seg).min(n));
        let mut run = || -> Result<()> {
            self.record_ready_stream(g, s)?;
            barrier.wait();
            self.wait_all_ready_stream(g, s)?;
            let (a, b) = range(g);
            let m = b - a;
            if m > 0 {
                let mut j = 0usize;
                for p in 0..w {
                    if p == g {
                        continue;
                    }
                    s.memcpy_dtod(&peer(p).slice(a..b), &mut recv.slice_mut(j * m..(j + 1) * m))?;
                    j += 1;
                }
                k.ar_seg_sum(own, a as u32, recv, (w - 1) as u32, m as u32)?;
            }
            self.record_done_stream(g, s)?;
            barrier.wait();
            self.wait_all_done_stream(g, s)?;
            for p in 0..w {
                if p == g {
                    continue;
                }
                let (pa, pb) = range(p);
                if pb > pa {
                    s.memcpy_dtod(&peer(p).slice(pa..pb), &mut own.slice_mut(pa..pb))?;
                }
            }
            self.record_ready_stream(g, s)?;
            barrier.wait();
            self.wait_all_ready_stream(g, s)?;
            Ok(())
        };
        Some(run())
    }

    /// Host-staged bf16 reduce-scatter + all-gather (no P2P): per piece of `<= HOST_AR_CAP` elements,
    /// (1) every rank uploads `bf16(own)` to its pinned host slot, (2) rank `g` downloads segment
    /// `g` of every peer slot, sums it (bit-identical bf16 result on all ranks) and uploads the
    /// reduced segment back into its own slot, (3) every rank downloads the other reduced segments.
    /// Per-GPU PCIe traffic is `(1 + 1/w)` up and `2 (w-1)/w` down at 2 bytes/element, all on copy
    /// engines. Host slots are double-buffered by piece parity, so no trailing barrier is needed: a
    /// rank only rewrites a slot after passing the next piece's ready fence, which peers record
    /// after their last reads of that slot.
    #[allow(clippy::too_many_arguments)]
    fn all_reduce_host(
        &self,
        ha: &HostAr,
        g: usize,
        w: usize,
        k: &Kernels,
        s: &Arc<CudaStream>,
        own: &mut CudaSlice<f32>,
        n: usize,
        barrier: &std::sync::Barrier,
    ) -> Result<()> {
        if n.is_multiple_of(32) && ar_q8_enabled() {
            return self.all_reduce_host_q8(ha, g, w, k, s, own, n, barrier);
        }
        let cap = ha.cap;
        let slots_per_p = w + 1;
        let mut guard = ha.scratch[g].lock().map_err(|_| anyhow::anyhow!("host all-reduce scratch poisoned"))?;
        let (send, recv, _) = &mut *guard;
        let sp = {
            let (p, _g) = send.device_ptr(s);
            p
        };
        let raw = s.cu_stream();
        let ck = |r: cu::CUresult, what: &str| -> Result<()> {
            if r != cu::CUresult::CUDA_SUCCESS {
                bail!("host all-reduce {what} (rank {g}) failed: {r:?}");
            }
            Ok(())
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[g].cu_ctx());
        }
        if ar_host_cpu_enabled() {
            let mut off = 0usize;
            while off < n {
                let l = (n - off).min(cap);
                let b = ha.parity[g].fetch_add(1, Ordering::Relaxed) & 1;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                let slot = |r: usize| unsafe { (ha.host as *mut u16).add((b * slots_per_p + r) * cap) };
                k.ar_f32_to_bf16(send, own, off as u32, l as u32)?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyDtoHAsync_v2(slot(g).cast(), sp, l * 2, raw) }, "upload")?;
                s.synchronize()?;
                barrier.wait();
                let i_a = (g * l) / w;
                let i_b = ((g + 1) * l) / w;
                let out_s = slot(w);
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    let mut ptrs = [core::ptr::null::<u16>(); 8];
                    for (p, slot_p) in ptrs.iter_mut().enumerate().take(w) {
                        *slot_p = slot(p) as *const u16;
                    }
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    unsafe { reduce_bf16_slice_avx2(&ptrs[..w], out_s, i_a, i_b) };
                } else {
                    for idx in i_a..i_b {
                        let mut sum = 0.0f32;
                        for p in 0..w {
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                            sum += host_bf16_bits_to_f32(unsafe { *slot(p).add(idx) });
                        }
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                        unsafe {
                            *out_s.add(idx) = host_f32_to_bf16_bits(sum);
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for idx in i_a..i_b {
                    let mut sum = 0.0f32;
                    for p in 0..w {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                        sum += host_bf16_bits_to_f32(unsafe { *slot(p).add(idx) });
                    }
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    unsafe {
                        *out_s.add(idx) = host_f32_to_bf16_bits(sum);
                    }
                }
                barrier.wait();
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyHtoDAsync_v2(sp, out_s.cast(), l * 2, raw) }, "download")?;
                k.ar_bf16_to_f32(own, off as u32, send, l as u32)?;
                off += l;
            }
            return Ok(());
        }
        let rp = {
            let (p, _g) = recv.device_ptr(s);
            p
        };
        let mut off = 0usize;
        while off < n {
            let l = (n - off).min(cap);
            let b = ha.parity[g].fetch_add(1, Ordering::Relaxed) & 1;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            let slot = |r: usize| unsafe { (ha.host as *mut u16).add((b * slots_per_p + r) * cap) };
            let seg = host_ar_seg(l, w);
            let range = |p: usize| ((p * seg).min(l), ((p + 1) * seg).min(l));
            k.ar_f32_to_bf16(send, own, off as u32, l as u32)?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            ck(unsafe { cu::cuMemcpyDtoHAsync_v2(slot(g).cast(), sp, l * 2, raw) }, "upload")?;
            self.record_ready_cur(g, s)?;
            barrier.wait();
            self.wait_all_ready_cur(g, s)?;
            let (a, bnd) = range(g);
            let m = bnd - a;
            if m > 0 {
                let mut j = 0usize;
                for p in 0..w {
                    if p == g {
                        continue;
                    }
                    let dst = rp + (j * m * 2) as u64;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(dst, slot(p).add(a).cast(), m * 2, raw) }, "seg download")?;
                    j += 1;
                }
                k.ar_bf16_seg_sum(own, (off + a) as u32, recv, (w - 1) as u32, m as u32, send, a as u32)?;
                let src = sp + (a * 2) as u64;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyDtoHAsync_v2(slot(g).add(a).cast(), src, m * 2, raw) }, "seg upload")?;
            }
            self.record_done_cur(g, s)?;
            barrier.wait();
            self.wait_all_done_cur(g, s)?;
            for p in 0..w {
                if p == g {
                    continue;
                }
                let (pa, pb) = range(p);
                if pb > pa {
                    let dst = sp + (pa * 2) as u64;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(dst, slot(p).add(pa).cast(), (pb - pa) * 2, raw) }, "gather")?;
                }
            }
            k.ar_bf16_to_f32(own, off as u32, send, l as u32)?;
            off += l;
        }
        Ok(())
    }

    /// Copy-engine (`cuMemcpyPeerAsync`) P2P Ring Q8 reduce-scatter + all-gather (`TLLM_AR_CE_RING=1`):
    /// zero host RAM bounce and zero extra VRAM (reuses `HostAr`'s GPU `send`/`gather[0..2]` slices).
    /// Supports push (`TLLM_AR_CE_RING_PUSH=1`, default) and pull (`=0`) around `0->1->...->(w-1)->0`.
    #[allow(clippy::too_many_arguments)]
    fn all_reduce_p2p_ce_ring_q8(
        &self,
        ha: &HostAr,
        g: usize,
        w: usize,
        k: &Kernels,
        s: &Arc<CudaStream>,
        own: &mut CudaSlice<f32>,
        n: usize,
        barrier: &std::sync::Barrier,
    ) -> Result<()> {
        let cap = ha.cap;
        let mut guard = ha.scratch[g].lock().map_err(|_| anyhow::anyhow!("host all-reduce scratch poisoned"))?;
        let (send, recv, gather) = &mut *guard;
        if gather.len() < 2 {
            return self.all_reduce_host_q8(ha, g, w, k, s, own, n, barrier);
        }
        let raw = s.cu_stream();
        let my_ctx = self.ctxs[g].cu_ctx();
        let next = (g + 1) % w;
        let prev = (g + w - 1) % w;
        let next_ctx = self.ctxs[next].cu_ctx();
        let prev_ctx = self.ctxs[prev].cu_ctx();
        let push = ar_ce_ring_push();
        let ck = |r: cu::CUresult, what: &str| -> Result<()> {
            if r != cu::CUresult::CUDA_SUCCESS {
                bail!("p2p ce ring q8 {what} (rank {g}) failed: {r:?}");
            }
            Ok(())
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(my_ctx);
        }
        let recv_ptr = {
            let (p, _g) = recv.device_ptr(s);
            p
        };
        let mut off = 0usize;
        while off < n {
            let l = (n - off).min(cap);
            let seg = host_ar_seg(l, w);
            let range = |p: usize| ((p * seg).min(l), ((p + 1) * seg).min(l));
            let ev_at = |step: usize| -> &[RawCudaEvent] {
                match step % 3 {
                    0 => &self.ready,
                    1 => &self.done,
                    _ => &self.mid,
                }
            };
            let wait_peer = |evs: &[RawCudaEvent], peer: usize| -> Result<()> {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                let res = unsafe { cu::cuStreamWaitEvent(raw, evs[peer].0, 0) };
                if res != cu::CUresult::CUDA_SUCCESS {
                    bail!("ce ring cuStreamWaitEvent(rank {g} <- {peer}) failed: {res:?}");
                }
                Ok(())
            };
            let rec = |evs: &[RawCudaEvent]| -> Result<()> {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                let res = unsafe { cu::cuEventRecord(evs[g].0, raw) };
                if res != cu::CUresult::CUDA_SUCCESS {
                    bail!("ce ring cuEventRecord(rank {g}) failed: {res:?}");
                }
                Ok(())
            };
            let peer_gptr = |peer: usize, slot: usize| -> u64 {
                if slot == 0 {
                    ha.red_ptrs[peer]
                } else {
                    ha.gather1_ptrs[peer]
                }
            };

            let mut step = 0usize;
            if push {
                // Prologue: quantize initial segment `g` into `send`.
                let (a0, b0) = range(g);
                let m0 = b0 - a0;
                if m0 > 0 {
                    k.ar_f32_to_q8(send, m0 as u32, own, (off + a0) as u32, m0 as u32)?;
                }
                // Reduce-Scatter (`w - 1` hops): push `send` -> `next`'s `gather[step & 1]`,
                // wait `prev`'s push into `own`'s `gather[step & 1]`, sum -> `send`.
                for h in 0..(w - 1) {
                    let s_out = (g + w - h) % w;
                    let (ao, bo) = range(s_out);
                    let mo = bo - ao;
                    let dst_slot = step & 1;
                    if step >= 2 {
                        // `ev_at(step - 1)` on `next` was recorded after `next` finished reading `next.gather[dst_slot]` at `step - 2`.
                        wait_peer(ev_at(step - 1), next)?;
                    }
                    if mo > 0 {
                        let dst = peer_gptr(next, dst_slot);
                        ck(
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                            unsafe { cu::cuMemcpyPeerAsync(dst, next_ctx, ha.send_ptrs[g], my_ctx, mo + mo / 8, raw) },
                            "rs push",
                        )?;
                    }
                    rec(ev_at(step))?;
                    barrier.wait();
                    wait_peer(ev_at(step), prev)?;
                    let s_in = (g + w - 1 - h) % w;
                    let (ai, bi) = range(s_in);
                    let mi = bi - ai;
                    if mi > 0 {
                        k.ar_q8_seg_sum(
                            own,
                            (off + ai) as u32,
                            &gather[dst_slot],
                            mi as u32,
                            1,
                            mi as u32,
                            send,
                            0,
                            mi as u32,
                        )?;
                    }
                    step += 1;
                }
                // All-Gather (`w - 1` hops): push `send` (or last received `gather`) -> `next`'s `gather[step & 1]`.
                for h in 0..(w - 1) {
                    let s_out = (g + w + 1 - h) % w;
                    let (ao, bo) = range(s_out);
                    let mo = bo - ao;
                    let dst_slot = step & 1;
                    if step >= 2 {
                        wait_peer(ev_at(step - 1), next)?;
                    }
                    if mo > 0 {
                        let src_ptr = if h == 0 { ha.send_ptrs[g] } else { peer_gptr(g, (step - 1) & 1) };
                        let dst = peer_gptr(next, dst_slot);
                        ck(
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                            unsafe { cu::cuMemcpyPeerAsync(dst, next_ctx, src_ptr, my_ctx, mo + mo / 8, raw) },
                            "ag push",
                        )?;
                    }
                    rec(ev_at(step))?;
                    barrier.wait();
                    wait_peer(ev_at(step), prev)?;
                    let s_in = (g + w - h) % w;
                    let (ai, bi) = range(s_in);
                    let mi = bi - ai;
                    if mi > 0 {
                        k.ar_q8_to_f32(own, (off + ai) as u32, &gather[dst_slot], mi as u32, mi as u32)?;
                    }
                    step += 1;
                }
                // Final fence so next piece's push into `next.gather[0..2]` never races with trailing reads.
                rec(ev_at(step))?;
                barrier.wait();
                wait_peer(ev_at(step), next)?;
            } else {
                // Pull mode: rank `g` produces into `gather[step & 1]` and pulls from `prev.gather[step & 1]` into `recv`.
                let (a0, b0) = range(g);
                let m0 = b0 - a0;
                if m0 > 0 {
                    k.ar_f32_to_q8(&mut gather[0], m0 as u32, own, (off + a0) as u32, m0 as u32)?;
                }
                for h in 0..(w - 1) {
                    rec(ev_at(step))?;
                    barrier.wait();
                    wait_peer(ev_at(step), prev)?;
                    let s_in = (g + w - 1 - h) % w;
                    let (ai, bi) = range(s_in);
                    let mi = bi - ai;
                    let src_slot = step & 1;
                    let out_slot = (step + 1) & 1;
                    if step >= 1 {
                        wait_peer(ev_at(step), next)?;
                    }
                    if mi > 0 {
                        let src = peer_gptr(prev, src_slot);
                        ck(
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                            unsafe { cu::cuMemcpyPeerAsync(recv_ptr, my_ctx, src, prev_ctx, mi + mi / 8, raw) },
                            "rs pull",
                        )?;
                        k.ar_q8_seg_sum(
                            own,
                            (off + ai) as u32,
                            recv,
                            mi as u32,
                            1,
                            mi as u32,
                            &mut gather[out_slot],
                            0,
                            mi as u32,
                        )?;
                    }
                    step += 1;
                }
                for h in 0..(w - 1) {
                    rec(ev_at(step))?;
                    barrier.wait();
                    wait_peer(ev_at(step), prev)?;
                    let s_in = (g + w - h) % w;
                    let (ai, bi) = range(s_in);
                    let mi = bi - ai;
                    let src_slot = step & 1;
                    let out_slot = (step + 1) & 1;
                    if step >= 1 {
                        wait_peer(ev_at(step), next)?;
                    }
                    if mi > 0 {
                        let src = peer_gptr(prev, src_slot);
                        let dst = peer_gptr(g, out_slot);
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                        ck(unsafe { cu::cuMemcpyPeerAsync(dst, my_ctx, src, prev_ctx, mi + mi / 8, raw) }, "ag pull")?;
                        k.ar_q8_to_f32(own, (off + ai) as u32, &gather[out_slot], mi as u32, mi as u32)?;
                    }
                    step += 1;
                }
                rec(ev_at(step))?;
                barrier.wait();
                wait_peer(ev_at(step), next)?;
            }
            off += l;
        }
        Ok(())
    }

    /// Direct all-to-all P2P copy-engine Q8 reduce-scatter + all-gather (`TLLM_AR_P2P_DIRECT_Q8=1`):
    /// skips host RAM by issuing `cuMemcpyPeerAsync` directly between peer `HostAr` GPU scratch buffers.
    #[allow(clippy::too_many_arguments)]
    fn all_reduce_p2p_direct_q8(
        &self,
        ha: &HostAr,
        g: usize,
        w: usize,
        k: &Kernels,
        s: &Arc<CudaStream>,
        own: &mut CudaSlice<f32>,
        n: usize,
        barrier: &std::sync::Barrier,
    ) -> Result<()> {
        let cap = ha.cap;
        let mut guard = ha.scratch[g].lock().map_err(|_| anyhow::anyhow!("host all-reduce scratch poisoned"))?;
        let (send, recv, gather) = &mut *guard;
        if gather.is_empty() {
            return self.all_reduce_host_q8(ha, g, w, k, s, own, n, barrier);
        }
        let rp = {
            let (p, _g) = recv.device_ptr(s);
            p
        };
        let raw = s.cu_stream();
        let my_ctx = self.ctxs[g].cu_ctx();
        let ck = |r: cu::CUresult, what: &str| -> Result<()> {
            if r != cu::CUresult::CUDA_SUCCESS {
                bail!("p2p direct q8 {what} (rank {g}) failed: {r:?}");
            }
            Ok(())
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(my_ctx);
        }
        let seg_cap = host_ar_seg(cap, w);
        let rs = (w - 1) * seg_cap;
        let mut off = 0usize;
        while off < n {
            let l = (n - off).min(cap);
            let seg = host_ar_seg(l, w);
            let range = |p: usize| ((p * seg).min(l), ((p + 1) * seg).min(l));
            k.ar_f32_to_q8(send, l as u32, own, off as u32, l as u32)?;
            self.record_ready_cur(g, s)?;
            barrier.wait();
            self.wait_all_ready_cur(g, s)?;
            let (a, bnd) = range(g);
            let m = bnd - a;
            if m > 0 {
                let mut j = 0usize;
                for p in 0..w {
                    if p == g {
                        continue;
                    }
                    let dq = rp + (j * m) as u64;
                    let ds = rp + (rs + j * (m / 32) * 4) as u64;
                    let sq = ha.send_ptrs[p] + a as u64;
                    let ss = ha.send_ptrs[p] + (l + (a / 32) * 4) as u64;
                    let pctx = self.ctxs[p].cu_ctx();
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyPeerAsync(dq, my_ctx, sq, pctx, m, raw) }, "rs q")?;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyPeerAsync(ds, my_ctx, ss, pctx, m / 8, raw) }, "rs s")?;
                    j += 1;
                }
                k.ar_q8_seg_sum(
                    own,
                    (off + a) as u32,
                    recv,
                    rs as u32,
                    (w - 1) as u32,
                    m as u32,
                    &mut gather[0],
                    0,
                    m as u32,
                )?;
            }
            self.record_done_cur(g, s)?;
            barrier.wait();
            self.wait_all_done_cur(g, s)?;
            let mut j = 0usize;
            for p in 0..w {
                if p == g {
                    continue;
                }
                let (pa, pb) = range(p);
                if pb > pa {
                    let mm = pb - pa;
                    let dst = ha.send_ptrs[g] + (j * q8_packed_stride(seg)) as u64;
                    let src = ha.red_ptrs[p];
                    let pctx = self.ctxs[p].cu_ctx();
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyPeerAsync(dst, my_ctx, src, pctx, mm + mm / 8, raw) }, "ag q8")?;
                }
                j += 1;
            }
            self.record_mid_cur(g, s)?;
            barrier.wait();
            self.wait_all_mid_cur(g, s)?;
            let mut j = 0usize;
            for p in 0..w {
                if p == g {
                    continue;
                }
                let (pa, pb) = range(p);
                if pb > pa {
                    let mm = pb - pa;
                    let off_u16 = (j * q8_packed_stride(seg)) / 2;
                    let len_u16 = (mm + mm / 8) / 2;
                    let slice = send.slice(off_u16..off_u16 + len_u16);
                    // Re-use `gather[0]` on rank g after mid barrier (all peers done reading `red_ptrs[g]`).
                    s.memcpy_dtod(&slice, &mut gather[0].slice_mut(0..len_u16))?;
                    k.ar_q8_to_f32(own, (off + pa) as u32, &gather[0], mm as u32, mm as u32)?;
                }
                j += 1;
            }
            off += l;
        }
        Ok(())
    }

    /// 1-Shot Contiguous Parallel Host-SIMD Int8 All-Reduce (`1.125 B/elem` up + `1.125 B/elem` down):
    /// When `ar_host_cpu_enabled()` (default), each GPU packs `[quants (0..l) | scales (l .. l + l/8)]`
    /// contiguously and issues ONE `cuMemcpyDtoHAsync_v2`, the `w` CPU worker threads reduce `1/w`
    /// of the blocks in host DDR4/DDR5 using auto-vectorized 32-lane FMA into `slot(w)`, and each GPU
    /// downloads `slot(w)` in ONE contiguous `cuMemcpyHtoDAsync_v2`!
    #[allow(clippy::too_many_arguments)]
    fn all_reduce_host_q8(
        &self,
        ha: &HostAr,
        g: usize,
        w: usize,
        k: &Kernels,
        s: &Arc<CudaStream>,
        own: &mut CudaSlice<f32>,
        n: usize,
        barrier: &std::sync::Barrier,
    ) -> Result<()> {
        if !ar_host_cpu_enabled() && w == 8 {
            if let Some(hier_hosts) = ha.hier_hosts {
                return self.all_reduce_host_q8_hier(ha, hier_hosts, g, k, s, own, n, barrier);
            }
        }
        let cap = ha.cap;
        let slots_per_p = w + 1;
        let mut guard = ha.scratch[g].lock().map_err(|_| anyhow::anyhow!("host all-reduce scratch poisoned"))?;
        let (send, recv, gather) = &mut *guard;
        let sp = {
            let (p, _g) = send.device_ptr(s);
            p
        };
        let raw = s.cu_stream();
        let ck = |r: cu::CUresult, what: &str| -> Result<()> {
            if r != cu::CUresult::CUDA_SUCCESS {
                bail!("host q8 all-reduce {what} (rank {g}) failed: {r:?}");
            }
            Ok(())
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[g].cu_ctx());
        }
        if ar_host_cpu_enabled() {
            let mut off = 0usize;
            while off < n {
                let l = (n - off).min(cap);
                let q8_bytes = l + (l / 8); // contiguous `[l i8 quants | (l/32) f32 scales]`
                let b = ha.parity[g].fetch_add(1, Ordering::Relaxed) & 1;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                let slot = |r: usize| unsafe { (ha.host as *mut u8).add((b * slots_per_p + r) * cap * 2) };
                k.ar_f32_to_q8(send, l as u32, own, off as u32, l as u32)?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyDtoHAsync_v2(slot(g).cast(), sp, q8_bytes, raw) }, "upload q8")?;
                s.synchronize()?;
                barrier.wait();

                let n_blks = l / 32;
                let blk_a = (g * n_blks) / w;
                let blk_b = ((g + 1) * n_blks) / w;
                let out_s = slot(w);
                #[cfg(target_arch = "x86_64")]
                let used_avx2 =
                    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
                #[cfg(not(target_arch = "x86_64"))]
                let used_avx2 = false;
                if used_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let mut ptrs = [core::ptr::null::<u8>(); 8];
                        for (p, slot_p) in ptrs.iter_mut().enumerate().take(w) {
                            *slot_p = slot(p) as *const u8;
                        }
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                        unsafe { reduce_q8_blocks_avx2(&ptrs[..w], out_s, l, blk_a, blk_b) };
                    }
                } else {
                    for bi in blk_a..blk_b {
                        let mut acc = [0.0f32; 32];
                        for p in 0..w {
                            let ps_base = slot(p);
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                            let pq = unsafe { (ps_base as *const i8).add(bi * 32) };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                            let d = unsafe { *(ps_base.add(l + bi * 4) as *const f32) };
                            for (lane, a_lane) in acc.iter_mut().enumerate() {
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                                *a_lane += (unsafe { *pq.add(lane) } as f32) * d;
                            }
                        }
                        let mut amax = 0.0f32;
                        for &v in &acc {
                            let av = v.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let out_d = amax / 127.0;
                        let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                        unsafe {
                            *(out_s.add(l + bi * 4) as *mut f32) = out_d;
                            let oq = (out_s as *mut i8).add(bi * 32);
                            for (lane, &v) in acc.iter().enumerate() {
                                let sc = v * inv_d;
                                let qi =
                                    (if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 }).clamp(-127, 127);
                                *oq.add(lane) = qi as i8;
                            }
                        }
                    }
                }
                barrier.wait();

                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyHtoDAsync_v2(sp, out_s.cast(), q8_bytes, raw) }, "download q8")?;
                k.ar_q8_to_f32(own, off as u32, send, l as u32, l as u32)?;
                off += l;
            }
            return Ok(());
        }

        // Async GPU Q8 reduce-scatter + all-gather with contiguous DMA packing:
        // - Upload packs `[quants (0..l) | scales (l..l+l/8)]` into 1 DMA (was 2) with zero `cap-l` gap.
        // - Reduced segment `g` is packed contiguously `[0..m | m..m+m/8]` into unused `slot(w)` at
        //   128B-aligned `g * seg_pack` in 1 DMA (was 2).
        // - Gather downloads each peer's reduced segment in 1 contiguous DMA into `gather[j]` (was 2),
        //   queuing all HtoD DMAs back-to-back before launching `ar_q8_to_f32` (32 -> 23 DMAs at w=8).
        let rp = {
            let (p, _g) = recv.device_ptr(s);
            p
        };
        let seg_cap = host_ar_seg(cap, w);
        let rs = (w - 1) * seg_cap;
        let mut off = 0usize;
        while off < n {
            let l = (n - off).min(cap);
            let q8_bytes = l + l / 8;
            let b = ha.parity[g].fetch_add(1, Ordering::Relaxed) & 1;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            let slot = |r: usize| unsafe { (ha.host as *mut u8).add((b * slots_per_p + r) * cap * 2) };
            let seg = host_ar_seg(l, w);
            let seg_pack = q8_packed_stride(seg);
            debug_assert!(w * seg_pack <= cap * 2);
            let range = |p: usize| ((p * seg).min(l), ((p + 1) * seg).min(l));
            k.ar_f32_to_q8(send, l as u32, own, off as u32, l as u32)?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            ck(unsafe { cu::cuMemcpyDtoHAsync_v2(slot(g).cast(), sp, q8_bytes, raw) }, "upload q8")?;
            self.record_ready_cur(g, s)?;
            barrier.wait();
            self.wait_all_ready_cur(g, s)?;
            let (a, bnd) = range(g);
            let m = bnd - a;
            if m > 0 {
                let mut j = 0usize;
                for p in 0..w {
                    if p == g {
                        continue;
                    }
                    let dq = rp + (j * m) as u64;
                    let ds = rp + (rs + j * (m / 32) * 4) as u64;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(dq, slot(p).add(a).cast(), m, raw) }, "seg download q")?;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    let src_s = unsafe { slot(p).add(l + (a / 32) * 4) };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(ds, src_s.cast(), m / 8, raw) }, "seg download s")?;
                    j += 1;
                }
                k.ar_q8_seg_sum(own, (off + a) as u32, recv, rs as u32, (w - 1) as u32, m as u32, send, 0, m as u32)?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                let dst_w = unsafe { slot(w).add(g * seg_pack) };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyDtoHAsync_v2(dst_w.cast(), sp, m + m / 8, raw) }, "seg upload q8")?;
            }
            self.record_done_cur(g, s)?;
            barrier.wait();
            self.wait_all_done_cur(g, s)?;
            let mut j = 0usize;
            for p in 0..w {
                if p == g {
                    continue;
                }
                let (pa, pb) = range(p);
                if pb > pa {
                    let mm = pb - pa;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    let src_w = unsafe { slot(w).add(p * seg_pack) };
                    let gp = {
                        let (ptr, _g) = gather[j].device_ptr(s);
                        ptr
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(gp, src_w.cast(), mm + mm / 8, raw) }, "gather q8")?;
                }
                j += 1;
            }
            let mut j = 0usize;
            for p in 0..w {
                if p == g {
                    continue;
                }
                let (pa, pb) = range(p);
                if pb > pa {
                    let mm = pb - pa;
                    k.ar_q8_to_f32(own, (off + pa) as u32, &gather[j], mm as u32, mm as u32)?;
                }
                j += 1;
            }
            off += l;
        }
        Ok(())
    }

    /// 2-level hierarchical async GPU Q8 all-reduce for dual-NUMA `w == 8` (`TLLM_AR_HIER=1`):
    /// groups `{0..4}` and `{4..8}` each use their own NUMA-local pinned host pool (`hier_hosts[0..2]`).
    /// - Step 1: NUMA-local contiguous upload (1 DMA).
    /// - Step 2: NUMA-local intra-group reduce-scatter (`nsrc = 3`, 6 DMAs) + contiguous upload to
    ///   group bridge `slot(4)` (1 DMA).
    /// - Step 3: Cross-NUMA partner exchange (`g ^ 4`, `nsrc = 1`, 2 DMAs = `0.25 B` per GPU,
    ///   `2.0 B` total vs `11.5 B` flat!) + NUMA-local contiguous upload back to `slot(sub)` (1 DMA).
    /// - Step 4: NUMA-local intra-group contiguous gather (3 DMAs) + `ar_q8_to_f32`.
    ///
    /// Total: `14` DMAs per GPU (vs `32` original / `23` flat contiguous), bitwise identical across
    /// all 8 ranks (f32 addition in Step 3 is commutative on the two group Q8 sums).
    #[allow(clippy::too_many_arguments)]
    fn all_reduce_host_q8_hier(
        &self,
        ha: &HostAr,
        hier_hosts: [*mut core::ffi::c_void; 2],
        g: usize,
        k: &Kernels,
        s: &Arc<CudaStream>,
        own: &mut CudaSlice<f32>,
        n: usize,
        barrier: &std::sync::Barrier,
    ) -> Result<()> {
        let cap = ha.cap;
        let grp = g / 4; // 0 for {0..4}, 1 for {4..8}
        let sub = g % 4;
        let other = 1 - grp;
        let mut guard = ha.scratch[g].lock().map_err(|_| anyhow::anyhow!("host all-reduce scratch poisoned"))?;
        let (send, recv, gather) = &mut *guard;
        let sp = {
            let (p, _g) = send.device_ptr(s);
            p
        };
        let rp = {
            let (p, _g) = recv.device_ptr(s);
            p
        };
        let raw = s.cu_stream();
        let ck = |r: cu::CUresult, what: &str| -> Result<()> {
            if r != cu::CUresult::CUDA_SUCCESS {
                bail!("host q8 hier all-reduce {what} (rank {g}) failed: {r:?}");
            }
            Ok(())
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[g].cu_ctx());
        }
        let mut off = 0usize;
        while off < n {
            let l = (n - off).min(cap);
            let q8_bytes = l + l / 8;
            let b = ha.parity[g].fetch_add(1, Ordering::Relaxed) & 1;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            let hslot = |hg: usize, r: usize| unsafe { (hier_hosts[hg] as *mut u8).add((b * 5 + r) * cap * 2) };
            let seg4 = host_ar_seg(l, 4);
            let seg4_pack = q8_packed_stride(seg4);
            let rs3 = 3 * seg4;
            debug_assert!(4 * seg4_pack <= cap * 2);
            debug_assert!(rs3 + 3 * (seg4 / 8) <= recv.len() * 2);
            let range4 = |p: usize| ((p * seg4).min(l), ((p + 1) * seg4).min(l));

            // Step 1: NUMA-local contiguous Q8 upload.
            k.ar_f32_to_q8(send, l as u32, own, off as u32, l as u32)?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            ck(unsafe { cu::cuMemcpyDtoHAsync_v2(hslot(grp, sub).cast(), sp, q8_bytes, raw) }, "hier upload q8")?;
            self.record_ready_cur(g, s)?;
            barrier.wait();
            self.wait_all_ready_cur(g, s)?;

            // Step 2: NUMA-local intra-group reduce-scatter (`nsrc = 3`) -> group bridge `slot(4)`.
            let (a, bnd) = range4(sub);
            let m = bnd - a;
            if m > 0 {
                let mut j = 0usize;
                for p in 0..4 {
                    if p == sub {
                        continue;
                    }
                    let dq = rp + (j * m) as u64;
                    let ds = rp + (rs3 + j * (m / 32) * 4) as u64;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    let src_q = unsafe { hslot(grp, p).add(a) };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    let src_s = unsafe { hslot(grp, p).add(l + (a / 32) * 4) };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(dq, src_q.cast(), m, raw) }, "hier seg dl q")?;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(ds, src_s.cast(), m / 8, raw) }, "hier seg dl s")?;
                    j += 1;
                }
                k.ar_q8_seg_sum(own, (off + a) as u32, recv, rs3 as u32, 3, m as u32, send, 0, m as u32)?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                let dst_b = unsafe { hslot(grp, 4).add(sub * seg4_pack) };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyDtoHAsync_v2(dst_b.cast(), sp, m + m / 8, raw) }, "hier bridge ul")?;
            }
            self.record_done_cur(g, s)?;
            barrier.wait();
            self.wait_all_done_cur(g, s)?;

            // Step 3: Cross-NUMA partner exchange (`g ^ 4`, `nsrc = 1`) -> NUMA-local `slot(sub)`.
            if m > 0 {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                let src_b = unsafe { hslot(other, 4).add(sub * seg4_pack) };
                let ds = rp + seg4 as u64;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyHtoDAsync_v2(rp, src_b.cast(), m, raw) }, "hier xnuma dl q")?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                let src_bs = unsafe { src_b.add(m) };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyHtoDAsync_v2(ds, src_bs.cast(), m / 8, raw) }, "hier xnuma dl s")?;
                k.ar_q8_seg_sum(own, (off + a) as u32, recv, seg4 as u32, 1, m as u32, send, 0, m as u32)?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                ck(unsafe { cu::cuMemcpyDtoHAsync_v2(hslot(grp, sub).cast(), sp, m + m / 8, raw) }, "hier final ul")?;
            }
            self.record_mid_cur(g, s)?;
            barrier.wait();
            self.wait_all_mid_cur(g, s)?;

            // Step 4: NUMA-local intra-group contiguous all-gather (`3` peers).
            let mut j = 0usize;
            for p in 0..4 {
                if p == sub {
                    continue;
                }
                let (pa, pb) = range4(p);
                if pb > pa {
                    let mm = pb - pa;
                    let src_g = hslot(grp, p);
                    let gp = {
                        let (ptr, _g) = gather[j].device_ptr(s);
                        ptr
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(gp, src_g.cast(), mm + mm / 8, raw) }, "hier gather")?;
                }
                j += 1;
            }
            let mut j = 0usize;
            for p in 0..4 {
                if p == sub {
                    continue;
                }
                let (pa, pb) = range4(p);
                if pb > pa {
                    let mm = pb - pa;
                    k.ar_q8_to_f32(own, (off + pa) as u32, &gather[j], mm as u32, mm as u32)?;
                }
                j += 1;
            }
            off += l;
        }
        Ok(())
    }

    /// Cooperative PCIe zero-copy ring all-reduce (sum in place on `own_buf[0..len]`) across `w`
    /// worker threads. Eliminates `cuMemcpyPeerAsync` fallbacks on PHB/NODE/SYS topologies and
    /// requires only ONE barrier + ONE fused read-sum kernel per stripe!
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_shm_coop(
        &self,
        g: usize,
        w: usize,
        k: &Kernels,
        s: &CudaStream,
        own_buf: &mut CudaSlice<f32>,
        len: u32,
        barrier: &std::sync::Barrier,
    ) -> Option<Result<()>> {
        let shm = self.shm.as_ref()?;
        if w <= 1 || len == 0 {
            return Some(Ok(()));
        }
        let mut run = || -> Result<()> {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe {
                let _ = cu::cuCtxSetCurrent(self.ctxs[g].cu_ctx());
            }
            let total = len as usize;
            let mut off = 0usize;
            while off < total {
                let chunk = (total - off).min(SHM_SLOT_FLOATS);
                let slot = self.per_rank_seq[g].fetch_add(1, Ordering::Relaxed) & (SHM_RING_SLOTS - 1);
                k.shm_write(shm.dev_ptrs[slot][g], own_buf, off as u32, chunk as u32)?;
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                unsafe {
                    let res = cu::cuEventRecord(self.ring_events[g][slot].0, s.cu_stream());
                    if res != cu::CUresult::CUDA_SUCCESS {
                        bail!("cuEventRecord(ring[{g}][{slot}]) failed: {:?}", res);
                    }
                }
                barrier.wait();
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                unsafe {
                    let raw_s = s.cu_stream();
                    for p in 0..w {
                        if p == g {
                            continue;
                        }
                        let res = cu::cuStreamWaitEvent(raw_s, self.ring_events[p][slot].0, 0);
                        if res != cu::CUresult::CUDA_SUCCESS {
                            bail!("cuStreamWaitEvent(stream[{g}] <- ring[{p}][{slot}]) failed: {:?}", res);
                        }
                    }
                }
                k.shm_allreduce_sum(own_buf, off as u32, &shm.dev_ptrs[slot], w as u32, chunk as u32)?;
                off += chunk;
            }
            Ok(())
        };
        Some(run())
    }

    #[inline]
    pub fn world(&self) -> usize {
        self.ctxs.len()
    }

    /// Record GPU `gi`'s `ready` event on its default `TpGroup` stream (`cuEventRecord`).
    #[inline]
    pub fn record_ready(&self, gi: usize) -> Result<()> {
        self.record_ready_stream(gi, &self.streams[gi])
    }

    /// Record `evs[gi]` on `stream`, assuming `self.ctxs[gi]` is already current on this thread.
    #[inline]
    fn record_ev_cur(&self, evs: &[RawCudaEvent], gi: usize, stream: &CudaStream, name: &str) -> Result<()> {
        if self.world() <= 1 {
            return Ok(());
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        let res = unsafe { cu::cuEventRecord(evs[gi].0, stream.cu_stream()) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("cuEventRecord({name}[{gi}]) failed: {:?}", res);
        }
        Ok(())
    }

    /// Wait on all peers' `evs[p]` (`p != gi`), assuming `self.ctxs[gi]` is already current.
    #[inline]
    fn wait_all_ev_cur(&self, evs: &[RawCudaEvent], gi: usize, stream: &CudaStream, name: &str) -> Result<()> {
        let w = self.world();
        if w <= 1 {
            return Ok(());
        }
        let raw_s = stream.cu_stream();
        for p in 0..w {
            if p == gi {
                continue;
            }
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            let res = unsafe { cu::cuStreamWaitEvent(raw_s, evs[p].0, 0) };
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuStreamWaitEvent(stream[{gi}] <- {name}[{p}]) failed: {:?}", res);
            }
        }
        Ok(())
    }

    #[inline]
    fn record_ready_cur(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        self.record_ev_cur(&self.ready, gi, stream, "ready")
    }

    #[inline]
    fn wait_all_ready_cur(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        self.wait_all_ev_cur(&self.ready, gi, stream, "ready")
    }

    #[inline]
    fn record_done_cur(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        self.record_ev_cur(&self.done, gi, stream, "done")
    }

    #[inline]
    fn wait_all_done_cur(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        self.wait_all_ev_cur(&self.done, gi, stream, "done")
    }

    #[inline]
    fn record_mid_cur(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        self.record_ev_cur(&self.mid, gi, stream, "mid")
    }

    #[inline]
    fn wait_all_mid_cur(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        self.wait_all_ev_cur(&self.mid, gi, stream, "mid")
    }

    /// Record GPU `gi`'s `ready` event on an explicit `stream` belonging to GPU `gi`.
    #[inline]
    pub fn record_ready_stream(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        if self.world() <= 1 {
            return Ok(());
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[gi].cu_ctx());
        }
        self.record_ready_cur(gi, stream)
    }

    /// Make GPU `gi`'s default `TpGroup` stream wait on every peer `p != gi`'s `ready` event (`cuStreamWaitEvent`).
    #[inline]
    pub fn wait_all_ready(&self, gi: usize) -> Result<()> {
        self.wait_all_ready_stream(gi, &self.streams[gi])
    }

    /// Make `stream` (on GPU `gi`) wait on every peer `p != gi`'s `ready` event (`cuStreamWaitEvent`).
    #[inline]
    pub fn wait_all_ready_stream(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        if self.world() <= 1 {
            return Ok(());
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[gi].cu_ctx());
        }
        self.wait_all_ready_cur(gi, stream)
    }

    /// Record GPU `gi`'s `done` event on its default `TpGroup` stream after peer reads are queued.
    #[inline]
    pub fn record_done(&self, gi: usize) -> Result<()> {
        self.record_done_stream(gi, &self.streams[gi])
    }

    /// Record GPU `gi`'s `done` event on an explicit `stream` belonging to GPU `gi`.
    #[inline]
    pub fn record_done_stream(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        if self.world() <= 1 {
            return Ok(());
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[gi].cu_ctx());
        }
        self.record_done_cur(gi, stream)
    }

    /// Make GPU `gi`'s default `TpGroup` stream wait on every peer `p != gi`'s `done` event before write-back.
    #[inline]
    pub fn wait_all_done(&self, gi: usize) -> Result<()> {
        self.wait_all_done_stream(gi, &self.streams[gi])
    }

    /// Make `stream` (on GPU `gi`) wait on every peer `p != gi`'s `done` event before write-back.
    #[inline]
    pub fn wait_all_done_stream(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        if self.world() <= 1 {
            return Ok(());
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[gi].cu_ctx());
        }
        self.wait_all_done_cur(gi, stream)
    }
}

#[derive(Default)]
struct TpWorkerState {
    gen: u64,
    done_gen: u64,
    stop: bool,
    data: usize,
    call: Option<unsafe fn(usize, usize)>,
}

struct TpWorkerSlot {
    mu: std::sync::Mutex<TpWorkerState>,
    cv_work: std::sync::Condvar,
    cv_done: std::sync::Condvar,
}

/// Persistent CUDA-context-bound fork-join worker pool (`w - 1` background OS threads + rank `0`
/// inline on the caller thread). Eliminates `pthread_create` / `pthread_join` overhead on every
/// TP decode and MTP step while safely executing stack-borrowing closures via an unwind-safe
/// `Drop` join guard!
pub struct TpScopePool {
    ctxs: Vec<Arc<CudaContext>>,
    slots: Vec<Arc<TpWorkerSlot>>,
    handles: Vec<std::thread::JoinHandle<()>>,
    dispatch_lock: std::sync::Mutex<()>,
}

impl TpScopePool {
    fn new(ctxs: &[Arc<CudaContext>]) -> Self {
        let w = ctxs.len();
        let mut slots = Vec::with_capacity(w.saturating_sub(1));
        let mut handles = Vec::with_capacity(w.saturating_sub(1));
        for (idx, ctx) in ctxs.iter().enumerate().skip(1) {
            let slot = Arc::new(TpWorkerSlot {
                mu: std::sync::Mutex::new(TpWorkerState::default()),
                cv_work: std::sync::Condvar::new(),
                cv_done: std::sync::Condvar::new(),
            });
            let slot_w = slot.clone();
            let ctx_w = ctx.clone();
            let hdl = std::thread::Builder::new()
                .name(format!("tllm-tp-{idx}"))
                .spawn(move || {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                    unsafe {
                        let _ = cu::cuCtxSetCurrent(ctx_w.cu_ctx());
                    }
                    let mut last_gen = 0u64;
                    loop {
                        let (target_gen, data, call) = {
                            let mut st = slot_w.mu.lock().unwrap();
                            while st.gen == last_gen && !st.stop {
                                st = slot_w.cv_work.wait(st).unwrap();
                            }
                            if st.stop {
                                return;
                            }
                            last_gen = st.gen;
                            (last_gen, st.data, st.call.unwrap())
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                            call(data, idx);
                        }));
                        let mut st = slot_w.mu.lock().unwrap();
                        st.done_gen = target_gen;
                        slot_w.cv_done.notify_one();
                    }
                })
                .expect("spawn persistent TP worker thread");
            slots.push(slot);
            handles.push(hdl);
        }
        Self { ctxs: ctxs.to_vec(), slots, handles, dispatch_lock: std::sync::Mutex::new(()) }
    }

    pub fn parallel_for<R, F>(&self, body: F) -> Result<Vec<R>>
    where
        R: Send,
        F: Fn(usize) -> Result<R> + Sync,
    {
        let w = self.ctxs.len();
        if w == 0 {
            return Ok(Vec::new());
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[0].cu_ctx());
        }
        if w == 1 {
            return Ok(vec![body(0)?]);
        }
        let _serial = self.dispatch_lock.lock().unwrap();
        struct CallCtx<'a, R, F> {
            body: &'a F,
            out: Vec<std::sync::Mutex<Option<std::thread::Result<Result<R>>>>>,
        }
        unsafe fn trampoline<R: Send, F: Fn(usize) -> Result<R> + Sync>(data: usize, gi: usize) {
            let ctx = &*(data as *const CallCtx<'_, R, F>);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (ctx.body)(gi)));
            *ctx.out[gi].lock().unwrap() = Some(res);
        }
        let call_ctx = CallCtx { body: &body, out: (0..w).map(|_| std::sync::Mutex::new(None)).collect() };
        let data_ptr = (&call_ctx as *const CallCtx<'_, R, F>) as usize;

        struct JoinGuard<'a> {
            slots: &'a [Arc<TpWorkerSlot>],
            targets: Vec<u64>,
        }
        impl Drop for JoinGuard<'_> {
            fn drop(&mut self) {
                for (slot, &tgt) in self.slots.iter().zip(&self.targets) {
                    if tgt == 0 {
                        continue;
                    }
                    let mut st = slot.mu.lock().unwrap();
                    while st.done_gen < tgt {
                        st = slot.cv_done.wait(st).unwrap();
                    }
                }
            }
        }
        let mut guard = JoinGuard { slots: &self.slots, targets: vec![0u64; self.slots.len()] };
        for (i, slot) in self.slots.iter().enumerate() {
            let mut st = slot.mu.lock().unwrap();
            let next_g = st.gen + 1;
            st.data = data_ptr;
            st.call = Some(trampoline::<R, F>);
            st.gen = next_g;
            guard.targets[i] = next_g;
            slot.cv_work.notify_one();
        }
        let r0 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(0)));
        *call_ctx.out[0].lock().unwrap() = Some(r0);
        drop(guard);

        let mut results = Vec::with_capacity(w);
        for (gi, m) in call_ctx.out.into_iter().enumerate() {
            match m.into_inner().unwrap() {
                Some(Ok(Ok(v))) => results.push(v),
                Some(Ok(Err(e))) => return Err(e),
                Some(Err(_)) => bail!("TP worker {gi} panicked"),
                None => bail!("TP worker {gi} produced no result"),
            }
        }
        Ok(results)
    }
}

impl Drop for TpScopePool {
    fn drop(&mut self) {
        for slot in &self.slots {
            let mut st = slot.mu.lock().unwrap();
            st.stop = true;
            slot.cv_work.notify_one();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// A set of GPUs cooperating on one model (`world >= 1`). `g`-indexed vectors are per-GPU.
pub struct TpGroup {
    pub ctxs: Vec<Arc<CudaContext>>,
    pub streams: Vec<Arc<CudaStream>>,
    pub kernels: Vec<Kernels>,
    pub events: Arc<TpEventBarrier>,
    pub pool: Arc<TpScopePool>,
    /// Reusable per-GPU receive scratch for all_reduce, grown on demand (avoids a cudaMalloc
    /// per collective — 100+ per decode token).
    recv: std::cell::RefCell<Vec<CudaSlice<f32>>>,
    /// Reusable per-GPU accumulator scratch for the N>2 on-device all_reduce.
    acc: std::cell::RefCell<Vec<CudaSlice<f32>>>,
}

impl TpGroup {
    /// Create a group over the given device ordinals (`ordinals.len() >= 1`) and best-effort
    /// enable P2P between every ordered pair (`len == 1` is a single-GPU group with no-op P2P).
    pub fn new(ordinals: &[usize]) -> Result<TpGroup> {
        if ordinals.is_empty() {
            bail!("TpGroup needs >= 1 GPU, got 0");
        }
        let mut ctxs = Vec::with_capacity(ordinals.len());
        let mut streams = Vec::with_capacity(ordinals.len());
        let mut kernels = Vec::with_capacity(ordinals.len());
        // Ranks sharing a device (test setups) need their own streams: spin all-reduce kernels of
        // every rank must be resident at once, which one shared legacy stream would serialize.
        let shared = (1..ordinals.len()).any(|i| ordinals[..i].contains(&ordinals[i]));
        for &o in ordinals {
            let ctx = CudaContext::new(o)?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            unsafe { ctx.disable_event_tracking() };
            let mut k = Kernels::load(&ctx)?;
            if shared {
                let st = ctx.new_stream()?;
                ctx.synchronize()?;
                k.set_stream(st.clone());
                streams.push(st);
            } else {
                streams.push(ctx.default_stream());
            }
            kernels.push(k);
            ctxs.push(ctx);
        }
        let events = Arc::new(TpEventBarrier::new(&ctxs, &streams)?);
        let pool = Arc::new(TpScopePool::new(&ctxs));
        let grp = TpGroup {
            ctxs,
            streams,
            kernels,
            events,
            pool,
            recv: std::cell::RefCell::new(Vec::new()),
            acc: std::cell::RefCell::new(Vec::new()),
        };
        grp.enable_peer_access();
        Ok(grp)
    }

    #[inline]
    pub fn parallel_for<R, F>(&self, body: F) -> Result<Vec<R>>
    where
        R: Send,
        F: Fn(usize) -> Result<R> + Sync,
    {
        self.pool.parallel_for(body)
    }

    pub fn world(&self) -> usize {
        self.ctxs.len()
    }

    #[inline]
    pub fn event_barrier(&self) -> &Arc<TpEventBarrier> {
        &self.events
    }

    #[inline]
    pub fn record_ready(&self, gi: usize) -> Result<()> {
        self.events.record_ready(gi)
    }

    #[inline]
    pub fn wait_all_ready(&self, gi: usize) -> Result<()> {
        self.events.wait_all_ready(gi)
    }

    #[inline]
    pub fn record_done(&self, gi: usize) -> Result<()> {
        self.events.record_done(gi)
    }

    #[inline]
    pub fn wait_all_done(&self, gi: usize) -> Result<()> {
        self.events.wait_all_done(gi)
    }

    /// Best-effort `cuCtxEnablePeerAccess` for each ordered pair. No-op for single-GPU groups.
    fn enable_peer_access(&self) {
        if self.world() <= 1 {
            return;
        }
        for i in 0..self.world() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
            if unsafe { cu::cuCtxSetCurrent(self.ctxs[i].cu_ctx()) } != cu::CUresult::CUDA_SUCCESS {
                continue;
            }
            for j in 0..self.world() {
                if i == j {
                    continue;
                }
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel events, peer access, IPC, or sync
                unsafe { cu::cuCtxEnablePeerAccess(self.ctxs[j].cu_ctx(), 0) };
            }
        }
    }

    /// In-place all-reduce (sum) of one `len`-element f32 buffer per GPU: afterwards every
    /// `bufs[g]` holds the element-wise sum across all GPUs. Uses the single-kernel GPU-spinning
    /// P2P/LL/host-spin transport (`TpEventBarrier::all_reduce_gpu_spin`) whenever available,
    /// falling back to `cuEventRecord` + `cuStreamWaitEvent` + P2P copy otherwise.
    pub fn all_reduce_sum(&self, bufs: &mut [CudaSlice<f32>], len: u32) -> Result<()> {
        let w = self.world();
        if bufs.len() != w {
            bail!("all_reduce: {} bufs != world {}", bufs.len(), w);
        }
        if w <= 1 || len == 0 {
            return Ok(());
        }
        // Fast path: 1-kernel GPU-spinning all-reduce (zero cuEventRecord/Wait, zero memcpy_dtod).
        // Safe to launch across `self.streams[0..w]` because each rank has its own CUDA context/stream.
        if self.events.spin_enabled()
            && (len as usize) <= SHM_SLOT_FLOATS
            && std::env::var("TLLM_TP_SPIN_AR").map_or(true, |v| v != "0")
        {
            let mut all_ok = true;
            for (g, buf) in bufs.iter_mut().enumerate() {
                // SAFETY: binds live context owned by `self.ctxs[g]` before enqueueing rank `g`'s spin kernel.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for tensor-parallel context binding
                let _ = unsafe { cu::cuCtxSetCurrent(self.ctxs[g].cu_ctx()) };
                if let Some(res) = self.events.all_reduce_gpu_spin(g, w, &self.kernels[g], buf, len) {
                    res?;
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return Ok(());
            }
        }
        let n = len as usize;
        if w == 2 {
            {
                let mut recv = self.recv.borrow_mut();
                if recv.len() < 2 || recv[0].len() < n {
                    recv.clear();
                    recv.push(self.streams[0].alloc_zeros::<f32>(n)?);
                    recv.push(self.streams[1].alloc_zeros::<f32>(n)?);
                }
            }
            for g in 0..2 {
                self.record_ready(g)?;
            }
            for g in 0..2 {
                self.wait_all_ready(g)?;
            }
            let mut recv = self.recv.borrow_mut();
            let (left, right) = bufs.split_at_mut(1);
            self.streams[0].memcpy_dtod(&right[0].slice(0..n), &mut recv[0].slice_mut(0..n))?;
            self.streams[1].memcpy_dtod(&left[0].slice(0..n), &mut recv[1].slice_mut(0..n))?;
            for g in 0..2 {
                self.record_done(g)?;
            }
            for g in 0..2 {
                self.wait_all_done(g)?;
            }
            self.kernels[0].add_assign(&mut left[0], &recv[0], len)?;
            self.kernels[1].add_assign(&mut right[0], &recv[1], len)?;
            return Ok(());
        }

        {
            let mut recv = self.recv.borrow_mut();
            let mut acc = self.acc.borrow_mut();
            if recv.len() < w || recv[0].len() < n {
                recv.clear();
                acc.clear();
                for g in 0..w {
                    recv.push(self.streams[g].alloc_zeros::<f32>(n)?);
                    acc.push(self.streams[g].alloc_zeros::<f32>(n)?);
                }
            }
        }
        // Phase 0: GPU-side barrier ensuring all partials `bufs[p]` are materialized before peer reads.
        for g in 0..w {
            self.record_ready(g)?;
        }
        for g in 0..w {
            self.wait_all_ready(g)?;
        }
        let mut recv = self.recv.borrow_mut();
        let mut acc = self.acc.borrow_mut();
        // Phase 1: acc[g] = bufs[g] + sum_{p!=g} bufs[p].
        for g in 0..w {
            self.streams[g].memcpy_dtod(&bufs[g].slice(0..n), &mut acc[g].slice_mut(0..n))?;
            for p in 0..w {
                if p == g {
                    continue;
                }
                self.streams[g].memcpy_dtod(&bufs[p].slice(0..n), &mut recv[g].slice_mut(0..n))?;
                self.kernels[g].add_assign(&mut acc[g], &recv[g], len)?;
            }
        }
        // Phase 2: GPU-side barrier before write-back so no `bufs[g]` is overwritten while a peer reads it.
        for g in 0..w {
            self.record_done(g)?;
        }
        for g in 0..w {
            self.wait_all_done(g)?;
        }
        for g in 0..w {
            self.streams[g].memcpy_dtod(&acc[g].slice(0..n), &mut bufs[g].slice_mut(0..n))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GPU: the pinned staging ring must not reuse bytes whose copy is still queued behind GPU
    /// work. Twelve 16 KiB uploads through a 64 KiB ring while the stream is busy wrap it three
    /// times; every destination must still receive its own bytes (before the fix, uploads 0..8
    /// were silently replaced by later ones — the Gemma long-prefill `ILLEGAL_ADDRESS`).
    #[test]
    fn gpu_pinned_arena_wrap_waits_for_queued_copies() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_pinned_arena_wrap_waits_for_queued_copies: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let mut arena = PinnedHostArena::with_capacity(&ctx, 64 << 10);
        let n = 4096usize;
        let busy_n = 32u32 << 20;
        let mut busy = s.alloc_zeros::<f32>(busy_n as usize)?;
        let mut dsts = (0..12).map(|_| s.alloc_zeros::<u32>(n)).collect::<Result<Vec<_>, _>>()?;
        s.synchronize()?;
        // ~50 ms of queued kernels: the copies below stay pending while the host races ahead.
        for _ in 0..200 {
            k.scale(&mut busy, 1.0, busy_n)?;
        }
        let pat = |i: usize, j: usize| ((i as u32) << 24) | j as u32;
        for (i, d) in dsts.iter_mut().enumerate() {
            let src: Vec<u32> = (0..n).map(|j| pat(i, j)).collect();
            arena.upload_async(&s, &src, d)?;
        }
        // Larger than the ring: the pageable fallback must be stream-ordered too.
        let big: Vec<u32> = (0..(32 << 10)).collect();
        let mut big_d = s.alloc_zeros::<u32>(big.len())?;
        for _ in 0..50 {
            k.scale(&mut busy, 1.0, busy_n)?;
        }
        arena.upload_async(&s, &big, &mut big_d)?;
        s.synchronize()?;
        for (i, d) in dsts.iter().enumerate() {
            let got = s.clone_dtoh(d)?;
            let bad = got.iter().enumerate().filter(|&(j, &v)| v != pat(i, j)).count();
            assert_eq!(bad, 0, "upload {i}: {bad}/{n} words overwritten by staging-ring reuse");
        }
        assert_eq!(s.clone_dtoh(&big_d)?, big);
        Ok(())
    }

    #[test]
    fn q8_packed_stride_alignment_and_bounds() {
        for cap in [HOST_AR_CAP_FALLBACK, HOST_AR_CAP_DEFAULT] {
            for w in [2usize, 3, 4, 8] {
                let seg_cap = host_ar_seg(cap, w);
                let seg_pack_cap = q8_packed_stride(seg_cap);
                assert_eq!(seg_pack_cap % 128, 0);
                assert!(seg_pack_cap >= seg_cap + seg_cap / 8);
                assert!(w * seg_pack_cap <= cap * 2, "w={w} cap={cap} overflowed slot(w)");
                let gather_u16 = seg_pack_cap / 2;
                assert_eq!(gather_u16 * 2, seg_pack_cap);
                for l in [32usize, 64, 192, 6656, SHM_SLOT_FLOATS, cap - 32, cap] {
                    let seg = host_ar_seg(l, w);
                    let seg_pack = q8_packed_stride(seg);
                    assert!(seg <= seg_cap);
                    assert!(seg_pack <= seg_pack_cap);
                    assert_eq!(seg_pack % 128, 0);
                    let mut covered = 0usize;
                    for p in 0..w {
                        let a = (p * seg).min(l);
                        let b = ((p + 1) * seg).min(l);
                        let m = b - a;
                        assert_eq!(m % 32, 0, "l={l} w={w} p={p} m={m} not mult of 32");
                        assert!(m + m / 8 <= seg_pack);
                        assert!(p * seg_pack + m + m / 8 <= cap * 2);
                        covered += m;
                    }
                    assert_eq!(covered, l);
                }
            }
        }
    }

    #[test]
    fn hier_q8_buffer_bounds() {
        for cap in [HOST_AR_CAP_FALLBACK, HOST_AR_CAP_DEFAULT] {
            let seg8_cap = host_ar_seg(cap, 8);
            let recv_bytes = 7 * seg8_cap * 2;
            let seg4_cap = host_ar_seg(cap, 4);
            let seg4_pack_cap = q8_packed_stride(seg4_cap);
            assert!(4 * seg4_pack_cap <= cap * 2, "hier bridge slot(4) overflow");
            assert!(3 * seg4_cap + 3 * (seg4_cap / 8) <= recv_bytes, "hier recv overflow");
            assert_eq!(seg4_pack_cap % 128, 0);
            for l in [32usize, 192, 256, 6656, SHM_SLOT_FLOATS, cap - 32, cap] {
                let seg4 = host_ar_seg(l, 4);
                let seg4_pack = q8_packed_stride(seg4);
                let rs3 = 3 * seg4;
                assert!(seg4 <= seg4_cap);
                assert!(seg4_pack <= seg4_pack_cap);
                assert!(rs3 + 3 * (seg4 / 8) <= recv_bytes);
                let mut covered = 0usize;
                for sub in 0..4 {
                    let a = (sub * seg4).min(l);
                    let b = ((sub + 1) * seg4).min(l);
                    let m = b - a;
                    assert_eq!(m % 32, 0);
                    assert!(sub * seg4_pack + m + m / 8 <= cap * 2);
                    assert!(m + m / 8 <= seg4_pack_cap);
                    covered += m;
                }
                assert_eq!(covered, l);
            }
        }
    }

    #[test]
    fn ll_kernel_ptx_is_self_contained() {
        let ptx = ll_kernel_ptx().expect("ll_allreduce_bf16 entry extractable from embedded PTX");
        assert!(ptx.contains(".target sm_75") && ptx.contains(".address_size 64"));
        assert!(ptx.trim_end().ends_with('}'));
        assert!(!ptx.contains(".func"), "LL entry must not call helper functions");
        assert!(ptx.contains(".entry ll_allreduce_bf16(") && ptx.contains(".entry ll_allreduce_2stage_bf16("));
        assert!(ptx.contains(".entry ll_allreduce_2stage_q8("));
        assert!(ptx.contains(".entry p2p_ring_q8(") && ptx.contains(".entry p2p_ring_bf16("));
        assert!(LL_CAP_FLOATS.is_multiple_of(4) && ll_max_floats(8) <= LL_CAP_FLOATS);
        assert!(LL_Q8_CAP_FLOATS.is_multiple_of(LL_Q8_LINE_ELEMS));
        assert!(LL_Q8_SLOT_BYTES >= LL_Q8_MAX_LINES * 16 && LL_Q8_SLOT_BYTES.is_multiple_of(256));
    }

    #[test]
    fn strategy_codes_roundtrip() {
        assert_eq!(TpEventBarrier::parse_strategy_code("auto"), 0);
        assert_eq!(TpEventBarrier::parse_strategy_code("1stage_bf16"), 1);
        assert_eq!(TpEventBarrier::parse_strategy_code("2stage"), 2);
        assert_eq!(TpEventBarrier::parse_strategy_code("f32"), 3);
        assert_eq!(TpEventBarrier::parse_strategy_code("host"), 4);
    }

    #[test]
    fn p2p_ring_layout_and_bidir_bijection() {
        // 32 CTAs * 4 slots * 65_536 B + 3 * 4_096 B flags.
        assert_eq!(P2P_RING_BUF_BYTES, 32 * 4 * 65_536 + 3 * 4_096);
        for w in 2..=8usize {
            let mut seen = vec![false; w];
            for g in 0..w {
                let rr = w - 1 - g;
                assert!(!seen[rr]);
                seen[rr] = true;
                let phys_prev = (g + w - 1) % w;
                let phys_next = (g + 1) % w;
                assert_eq!(w - 1 - phys_prev, (rr + 1) % w, "w={w} g={g} next mismatch");
                assert_eq!(w - 1 - phys_next, (rr + w - 1) % w, "w={w} g={g} prev mismatch");
            }
        }
    }
}
