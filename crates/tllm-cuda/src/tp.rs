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

/// Page-locked host staging ring buffer (`cuMemHostAlloc`) that issues genuinely asynchronous
/// `cuMemcpyHtoDAsync_v2` transfers with **ZERO `cuStreamSynchronize` host stalls** (bypassing
/// `cudarc::CudaStream::memcpy_htod`'s `SyncOnDrop::Sync` stream drain on pageable `&[T]`!).
pub struct PinnedHostArena {
    base: *mut u8,
    cap: usize,
    cursor: usize,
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
        unsafe {
            let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
            if cu::cuMemHostAlloc(&mut ptr, cap, CU_MEMHOSTALLOC_PORTABLE) != cu::CUresult::CUDA_SUCCESS {
                ptr = core::ptr::null_mut();
            }
        }
        Self { base: ptr as *mut u8, cap: if ptr.is_null() { 0 } else { cap }, cursor: 0 }
    }

    /// Asynchronously stage `src` through page-locked memory onto `dst` on `stream` without
    /// draining `stream` (`0` `cuStreamSynchronize` calls!).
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
        let aligned = (self.cursor + 15) & !15usize;
        let off = if aligned + nbytes <= self.cap { aligned } else { 0 };
        self.cursor = off + nbytes;
        unsafe {
            let _ = stream.context().bind_to_thread();
            let stage = self.base.add(off);
            core::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, stage, nbytes);
            let (dst_ptr, _guard) = dst.device_ptr_mut(stream);
            let res = cu::cuMemcpyHtoDAsync_v2(dst_ptr, stage as *const core::ffi::c_void, nbytes, stream.cu_stream());
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuMemcpyHtoDAsync_v2({nbytes} B) failed: {:?}", res);
            }
        }
        Ok(())
    }
}

trait FallbackHtod<T> {
    fn memcpy_htod_fallback<D: DevicePtrMut<T>>(&self, src: &[T], dst: &mut D) -> Result<()>;
}

impl<T: Copy> FallbackHtod<T> for Arc<CudaStream> {
    fn memcpy_htod_fallback<D: DevicePtrMut<T>>(&self, src: &[T], dst: &mut D) -> Result<()> {
        let nbytes = core::mem::size_of_val(src);
        unsafe {
            let _ = self.context().bind_to_thread();
            let (dst_ptr, _guard) = dst.device_ptr_mut(self);
            let res = cu::cuMemcpyHtoD_v2(dst_ptr, src.as_ptr() as *const core::ffi::c_void, nbytes);
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuMemcpyHtoD_v2({nbytes} B) failed: {:?}", res);
            }
        }
        Ok(())
    }
}

impl Drop for PinnedHostArena {
    fn drop(&mut self) {
        if !self.base.is_null() {
            unsafe {
                let _ = cu::cuMemFreeHost(self.base as *mut core::ffi::c_void);
            }
        }
    }
}

/// Elements per rank per piece of the host-staged bf16 all-reduce (8 MiB of bf16).
const HOST_AR_CAP: usize = 4 << 20;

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

/// Pinned host slots + per-rank device scratch for [`TpEventBarrier::all_reduce_host`].
struct HostAr {
    /// `2 (parity) * w * HOST_AR_CAP` bf16 elements of portable page-locked host memory.
    host: *mut core::ffi::c_void,
    /// Per rank: (`send`: `HOST_AR_CAP` bf16, `recv`: `(w-1) * seg_cap` bf16).
    scratch: Vec<std::sync::Mutex<(CudaSlice<u16>, CudaSlice<u16>)>>,
    parity: Vec<AtomicUsize>,
}

// SAFETY: `host` is portable pinned memory touched only by copy engines, ordered by the
// `TpEventBarrier` fences; it is freed once on `Drop`.
unsafe impl Send for HostAr {}
unsafe impl Sync for HostAr {}

impl HostAr {
    fn allocate(ctxs: &[Arc<CudaContext>], streams: &[Arc<CudaStream>]) -> Option<Self> {
        let w = ctxs.len();
        let bytes = 2 * w * HOST_AR_CAP * 2;
        let mut host: *mut core::ffi::c_void = core::ptr::null_mut();
        unsafe {
            if cu::cuCtxSetCurrent(ctxs[0].cu_ctx()) != cu::CUresult::CUDA_SUCCESS
                || cu::cuMemHostAlloc(&mut host, bytes, CU_MEMHOSTALLOC_PORTABLE) != cu::CUresult::CUDA_SUCCESS
                || host.is_null()
            {
                return None;
            }
        }
        let me_host = HostAr { host, scratch: Vec::new(), parity: Vec::new() };
        let seg_cap = HOST_AR_CAP.div_ceil(w).next_multiple_of(64);
        let mut scratch = Vec::with_capacity(w);
        for s in streams {
            let send = s.alloc_zeros::<u16>(HOST_AR_CAP).ok()?;
            let recv = s.alloc_zeros::<u16>((w - 1) * seg_cap).ok()?;
            scratch.push(std::sync::Mutex::new((send, recv)));
        }
        let mut me = me_host;
        me.scratch = scratch;
        me.parity = (0..w).map(|_| AtomicUsize::new(0)).collect();
        Some(me)
    }
}

impl Drop for HostAr {
    fn drop(&mut self) {
        if !self.host.is_null() {
            unsafe {
                let _ = cu::cuMemFreeHost(self.host);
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
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
                let _ = cu::cuMemFree_v2(p);
            }
        }
        if !self.host_base.is_null() {
            unsafe {
                let _ = cu::cuMemFreeHost(self.host_base);
            }
        }
    }
}

struct RawCudaEvent(cu::CUevent);

// SAFETY: `CUevent` handles are thread-safe across CUDA streams/contexts; lifetime is tied to `TpEventBarrier`.
unsafe impl Send for RawCudaEvent {}
unsafe impl Sync for RawCudaEvent {}

impl RawCudaEvent {
    fn new_disable_timing(ctx: &CudaContext) -> Result<Self> {
        let mut ev: cu::CUevent = std::ptr::null_mut();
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
    ring_events: Vec<[RawCudaEvent; SHM_RING_SLOTS]>,
    shm: Option<PinnedRingShm>,
    /// Per-rank device ring counter `[seq, finished_ctas]` for the spin all-reduce (graph-replayable).
    spin_seq: Vec<CudaSlice<u32>>,
    /// Every GPU pair supports peer access (P2P copy-engine segmented all-reduce usable).
    p2p: bool,
    /// Host-staged bf16 all-reduce state (used for large messages when `!p2p`).
    host_ar: Option<HostAr>,
    per_rank_seq: Vec<AtomicUsize>,
}

impl TpEventBarrier {
    pub fn new(ctxs: &[Arc<CudaContext>], streams: &[Arc<CudaStream>]) -> Result<Self> {
        let w = ctxs.len();
        let mut ready = Vec::with_capacity(w);
        let mut done = Vec::with_capacity(w);
        let mut ring_events = Vec::with_capacity(w);
        let mut per_rank_seq = Vec::with_capacity(w);
        for ctx in ctxs {
            ready.push(RawCudaEvent::new_disable_timing(ctx)?);
            done.push(RawCudaEvent::new_disable_timing(ctx)?);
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
        let shm = PinnedRingShm::allocate(ctxs);
        let spin_seq = streams.iter().map(|s| s.alloc_zeros::<u32>(2)).collect::<Result<Vec<_>, _>>()?;
        for s in streams {
            s.synchronize()?;
        }
        // Large messages use the host-staged bf16 path by default, even on P2P groups: measured on
        // 4x A5000 under load, 54.5 MB all-reduce = 32.6 ms host-staged vs 46 ms P2P segmented
        // (concurrent P2P tops out near 10 GB/s aggregate, pinned host DMA near 15 GB/s).
        // `TLLM_AR_HOST=0` selects the P2P segmented path where every pair supports P2P.
        let p2p = all_pairs_p2p(ctxs);
        let want_host = !(p2p && std::env::var("TLLM_AR_HOST").is_ok_and(|v| v == "0"));
        let host_ar = if w > 1 && want_host && Self::seg_min() > 0 { HostAr::allocate(ctxs, streams) } else { None };
        tracing::info!(world = w, p2p, host_ar = host_ar.is_some(), "tp all-reduce transports");
        Ok(Self {
            ctxs: ctxs.to_vec(),
            streams: streams.to_vec(),
            ready,
            done,
            ring_events,
            shm,
            spin_seq,
            p2p,
            host_ar,
            per_rank_seq,
        })
    }

    #[inline]
    pub fn has_shm(&self) -> bool {
        self.shm.is_some()
    }

    /// `vLLM` `custom_all_reduce.cuh` single-kernel GPU-spinning 1-stage PCIe all-reduce:
    /// Enqueues `custom_allreduce_1stage_f32` directly onto GPU `g`'s stream with **ZERO**
    /// CPU `Barrier::wait()`, **ZERO** `cuEventRecord`, and **ZERO** `cuStreamWaitEvent`!
    pub fn all_reduce_gpu_spin(
        &self,
        g: usize,
        w: usize,
        k: &Kernels,
        own_buf: &mut CudaSlice<f32>,
        len: u32,
    ) -> Option<Result<()>> {
        let shm = self.shm.as_ref()?;
        if w <= 1 || len == 0 {
            return Some(Ok(()));
        }
        let mut run = || -> Result<()> {
            let total = len as usize;
            let mut off = 0usize;
            while off < total {
                let chunk = (total - off).min(SHM_SLOT_FLOATS);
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
                    (FLAG_SLOT_BYTES / 4) as u32,
                )?;
                off += chunk;
            }
            Ok(())
        };
        Some(run())
    }

    /// Minimum all-reduce length (f32 elements) routed to [`Self::all_reduce_seg`] instead of the
    /// host-pinned spin kernel. The pinned path reads every peer's full buffer back over PCIe from
    /// host RAM, which is fine for decode-sized messages but collapses to ~0.2 GB/s for prefill
    /// chunks (measured live: 3.6 s of all-reduce per 2048-token Glimmer TP4 chunk vs 1.3 s compute).
    /// Default 1M elements keeps batched decode (`<= 64 x hidden`) on the barrier-free spin kernel.
    /// `TLLM_AR_SEG_MIN` overrides (0 disables the segmented path).
    pub fn seg_min() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("TLLM_AR_SEG_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20))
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
        let mut guard = ha.scratch[g].lock().map_err(|_| anyhow::anyhow!("host all-reduce scratch poisoned"))?;
        let (send, recv) = &mut *guard;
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
                bail!("host all-reduce {what} (rank {g}) failed: {r:?}");
            }
            Ok(())
        };
        let mut off = 0usize;
        while off < n {
            let l = (n - off).min(HOST_AR_CAP);
            let b = ha.parity[g].fetch_add(1, Ordering::Relaxed) & 1;
            let slot = |r: usize| unsafe { (ha.host as *mut u16).add((b * w + r) * HOST_AR_CAP) };
            let seg = l.div_ceil(w).next_multiple_of(64);
            let range = |p: usize| ((p * seg).min(l), ((p + 1) * seg).min(l));
            unsafe {
                let _ = cu::cuCtxSetCurrent(self.ctxs[g].cu_ctx());
            }
            k.ar_f32_to_bf16(send, own, off as u32, l as u32)?;
            ck(unsafe { cu::cuMemcpyDtoHAsync_v2(slot(g).cast(), sp, l * 2, raw) }, "upload")?;
            self.record_ready_stream(g, s)?;
            barrier.wait();
            self.wait_all_ready_stream(g, s)?;
            let (a, bnd) = range(g);
            let m = bnd - a;
            if m > 0 {
                let mut j = 0usize;
                for p in 0..w {
                    if p == g {
                        continue;
                    }
                    let dst = rp + (j * m * 2) as u64;
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(dst, slot(p).add(a).cast(), m * 2, raw) }, "seg download")?;
                    j += 1;
                }
                k.ar_bf16_seg_sum(own, (off + a) as u32, recv, (w - 1) as u32, m as u32, send, a as u32)?;
                let src = sp + (a * 2) as u64;
                ck(unsafe { cu::cuMemcpyDtoHAsync_v2(slot(g).add(a).cast(), src, m * 2, raw) }, "seg upload")?;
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
                    let dst = sp + (pa * 2) as u64;
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(dst, slot(p).add(pa).cast(), (pb - pa) * 2, raw) }, "gather")?;
                }
            }
            k.ar_bf16_to_f32(own, off as u32, send, l as u32)?;
            off += l;
        }
        Ok(())
    }

    /// [`Self::all_reduce_host`] with an int8 wire format (Q8_0-style: 32 int8 + one f32 scale per
    /// block, 1.125 B/element vs bf16's 2). Large TP all-reduces run at the host-DMA ceiling
    /// (~15 GB/s aggregate on 4x A5000), so 44% fewer bytes is 44% less time. Per-block int8 has
    /// the same error scale as the per-32 activation quantization every W8A8 GEMM already applies.
    /// Same three fences and parity double-buffering as the bf16 path. Byte layout of each host
    /// slot / `send`: quants at 0, block scales at `HOST_AR_CAP`; `recv`: quants of peer `j` at
    /// `j * m`, scales at `(w - 1) * seg_cap + j * (m / 32) * 4`. Needs `n % 32 == 0`.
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
        let mut guard = ha.scratch[g].lock().map_err(|_| anyhow::anyhow!("host all-reduce scratch poisoned"))?;
        let (send, recv) = &mut *guard;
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
                bail!("host q8 all-reduce {what} (rank {g}) failed: {r:?}");
            }
            Ok(())
        };
        let cap = HOST_AR_CAP; // byte offset of the scales inside a slot / `send`
        let seg_cap = HOST_AR_CAP.div_ceil(w).next_multiple_of(64);
        let rs = (w - 1) * seg_cap; // byte offset of the scales inside `recv`
        let mut off = 0usize;
        while off < n {
            let l = (n - off).min(HOST_AR_CAP);
            let b = ha.parity[g].fetch_add(1, Ordering::Relaxed) & 1;
            let slot = |r: usize| unsafe { (ha.host as *mut u8).add((b * w + r) * HOST_AR_CAP * 2) };
            let seg = l.div_ceil(w).next_multiple_of(64);
            let range = |p: usize| ((p * seg).min(l), ((p + 1) * seg).min(l));
            unsafe {
                let _ = cu::cuCtxSetCurrent(self.ctxs[g].cu_ctx());
            }
            k.ar_f32_to_q8(send, cap as u32, own, off as u32, l as u32)?;
            ck(unsafe { cu::cuMemcpyDtoHAsync_v2(slot(g).cast(), sp, l, raw) }, "upload q")?;
            ck(unsafe { cu::cuMemcpyDtoHAsync_v2(slot(g).add(cap).cast(), sp + cap as u64, l / 8, raw) }, "upload s")?;
            self.record_ready_stream(g, s)?;
            barrier.wait();
            self.wait_all_ready_stream(g, s)?;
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
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(dq, slot(p).add(a).cast(), m, raw) }, "seg download q")?;
                    let src_s = unsafe { slot(p).add(cap + (a / 32) * 4) };
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(ds, src_s.cast(), m / 8, raw) }, "seg download s")?;
                    j += 1;
                }
                k.ar_q8_seg_sum(
                    own,
                    (off + a) as u32,
                    recv,
                    rs as u32,
                    (w - 1) as u32,
                    m as u32,
                    send,
                    a as u32,
                    cap as u32,
                )?;
                let dst_q = unsafe { slot(g).add(a) };
                let dst_s = unsafe { slot(g).add(cap + (a / 32) * 4) };
                ck(unsafe { cu::cuMemcpyDtoHAsync_v2(dst_q.cast(), sp + a as u64, m, raw) }, "seg upload q")?;
                let src_s = sp + (cap + (a / 32) * 4) as u64;
                ck(unsafe { cu::cuMemcpyDtoHAsync_v2(dst_s.cast(), src_s, m / 8, raw) }, "seg upload s")?;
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
                    let mm = pb - pa;
                    let src_q = unsafe { slot(p).add(pa) };
                    let src_s = unsafe { slot(p).add(cap + (pa / 32) * 4) };
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(sp + pa as u64, src_q.cast(), mm, raw) }, "gather q")?;
                    let dst_s = sp + (cap + (pa / 32) * 4) as u64;
                    ck(unsafe { cu::cuMemcpyHtoDAsync_v2(dst_s, src_s.cast(), mm / 8, raw) }, "gather s")?;
                }
            }
            k.ar_q8_to_f32(own, off as u32, send, cap as u32, l as u32)?;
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
            let total = len as usize;
            let mut off = 0usize;
            while off < total {
                let chunk = (total - off).min(SHM_SLOT_FLOATS);
                let slot = self.per_rank_seq[g].fetch_add(1, Ordering::Relaxed) & (SHM_RING_SLOTS - 1);
                k.shm_write(shm.dev_ptrs[slot][g], own_buf, off as u32, chunk as u32)?;
                unsafe {
                    let _ = cu::cuCtxSetCurrent(self.ctxs[g].cu_ctx());
                    let res = cu::cuEventRecord(self.ring_events[g][slot].0, s.cu_stream());
                    if res != cu::CUresult::CUDA_SUCCESS {
                        bail!("cuEventRecord(ring[{g}][{slot}]) failed: {:?}", res);
                    }
                }
                barrier.wait();
                unsafe {
                    let _ = cu::cuCtxSetCurrent(self.ctxs[g].cu_ctx());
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

    /// Record GPU `gi`'s `ready` event on an explicit `stream` belonging to GPU `gi`.
    #[inline]
    pub fn record_ready_stream(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        if self.world() <= 1 {
            return Ok(());
        }
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[gi].cu_ctx());
            let res = cu::cuEventRecord(self.ready[gi].0, stream.cu_stream());
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuEventRecord(ready[{gi}]) failed: {:?}", res);
            }
        }
        Ok(())
    }

    /// Make GPU `gi`'s default `TpGroup` stream wait on every peer `p != gi`'s `ready` event (`cuStreamWaitEvent`).
    #[inline]
    pub fn wait_all_ready(&self, gi: usize) -> Result<()> {
        self.wait_all_ready_stream(gi, &self.streams[gi])
    }

    /// Make `stream` (on GPU `gi`) wait on every peer `p != gi`'s `ready` event (`cuStreamWaitEvent`).
    #[inline]
    pub fn wait_all_ready_stream(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        let w = self.world();
        if w <= 1 {
            return Ok(());
        }
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[gi].cu_ctx());
            let raw_s = stream.cu_stream();
            for p in 0..w {
                if p == gi {
                    continue;
                }
                let res = cu::cuStreamWaitEvent(raw_s, self.ready[p].0, 0);
                if res != cu::CUresult::CUDA_SUCCESS {
                    bail!("cuStreamWaitEvent(stream[{gi}] <- ready[{p}]) failed: {:?}", res);
                }
            }
        }
        Ok(())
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
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[gi].cu_ctx());
            let res = cu::cuEventRecord(self.done[gi].0, stream.cu_stream());
            if res != cu::CUresult::CUDA_SUCCESS {
                bail!("cuEventRecord(done[{gi}]) failed: {:?}", res);
            }
        }
        Ok(())
    }

    /// Make GPU `gi`'s default `TpGroup` stream wait on every peer `p != gi`'s `done` event before write-back.
    #[inline]
    pub fn wait_all_done(&self, gi: usize) -> Result<()> {
        self.wait_all_done_stream(gi, &self.streams[gi])
    }

    /// Make `stream` (on GPU `gi`) wait on every peer `p != gi`'s `done` event before write-back.
    #[inline]
    pub fn wait_all_done_stream(&self, gi: usize, stream: &CudaStream) -> Result<()> {
        let w = self.world();
        if w <= 1 {
            return Ok(());
        }
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctxs[gi].cu_ctx());
            let raw_s = stream.cu_stream();
            for p in 0..w {
                if p == gi {
                    continue;
                }
                let res = cu::cuStreamWaitEvent(raw_s, self.done[p].0, 0);
                if res != cu::CUresult::CUDA_SUCCESS {
                    bail!("cuStreamWaitEvent(stream[{gi}] <- done[{p}]) failed: {:?}", res);
                }
            }
        }
        Ok(())
    }
}

/// A set of GPUs cooperating on one model (`world >= 1`). `g`-indexed vectors are per-GPU.
pub struct TpGroup {
    pub ctxs: Vec<Arc<CudaContext>>,
    pub streams: Vec<Arc<CudaStream>>,
    pub kernels: Vec<Kernels>,
    pub events: Arc<TpEventBarrier>,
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
        let grp = TpGroup {
            ctxs,
            streams,
            kernels,
            events,
            recv: std::cell::RefCell::new(Vec::new()),
            acc: std::cell::RefCell::new(Vec::new()),
        };
        grp.enable_peer_access();
        Ok(grp)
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
            if unsafe { cu::cuCtxSetCurrent(self.ctxs[i].cu_ctx()) } != cu::CUresult::CUDA_SUCCESS {
                continue;
            }
            for j in 0..self.world() {
                if i == j {
                    continue;
                }
                unsafe { cu::cuCtxEnablePeerAccess(self.ctxs[j].cu_ctx(), 0) };
            }
        }
    }

    /// In-place all-reduce (sum) of one `len`-element f32 buffer per GPU: afterwards every
    /// `bufs[g]` holds the element-wise sum across all GPUs. Uses `cuEventRecord` +
    /// `cuStreamWaitEvent` on GPU without stalling the host CPU via `cuStreamSynchronize`.
    pub fn all_reduce_sum(&self, bufs: &mut [CudaSlice<f32>], len: u32) -> Result<()> {
        let w = self.world();
        if bufs.len() != w {
            bail!("all_reduce: {} bufs != world {}", bufs.len(), w);
        }
        if w <= 1 || len == 0 {
            return Ok(());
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
