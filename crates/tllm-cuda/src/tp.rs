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

use std::sync::Arc;

use anyhow::{bail, Result};
use cudarc::driver::{sys as cu, CudaContext, CudaSlice, CudaStream};

use crate::ptx::Kernels;

/// `CU_EVENT_DISABLE_TIMING` (`0x2` in `cuda.h`): lightweight GPU-only synchronization event
/// without timing hardware counter overhead.
const CU_EVENT_DISABLE_TIMING: u32 = 0x2;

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

/// Thread-safe (`Send + Sync`) GPU cross-stream event barrier across all GPUs in a [`TpGroup`].
///
/// Replaces `cuStreamSynchronize()` CPU stalls during multi-GPU collectives (`all_reduce_sum`
/// and multi-threaded `all_reduce_coop`) with pure device-side `cuEventRecord` + `cuStreamWaitEvent`.
pub struct TpEventBarrier {
    ctxs: Vec<Arc<CudaContext>>,
    streams: Vec<Arc<CudaStream>>,
    ready: Vec<RawCudaEvent>,
    done: Vec<RawCudaEvent>,
}

impl TpEventBarrier {
    pub fn new(ctxs: &[Arc<CudaContext>], streams: &[Arc<CudaStream>]) -> Result<Self> {
        let w = ctxs.len();
        let mut ready = Vec::with_capacity(w);
        let mut done = Vec::with_capacity(w);
        for ctx in ctxs {
            ready.push(RawCudaEvent::new_disable_timing(ctx)?);
            done.push(RawCudaEvent::new_disable_timing(ctx)?);
        }
        Ok(Self { ctxs: ctxs.to_vec(), streams: streams.to_vec(), ready, done })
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
        for &o in ordinals {
            let ctx = CudaContext::new(o)?;
            let k = Kernels::load(&ctx)?;
            streams.push(ctx.default_stream());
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
