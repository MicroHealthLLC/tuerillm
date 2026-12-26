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
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};

use crate::ptx::Kernels;

/// A set of GPUs cooperating on one model. `g`-indexed vectors are per-GPU.
pub struct TpGroup {
    pub ctxs: Vec<Arc<CudaContext>>,
    pub streams: Vec<Arc<CudaStream>>,
    pub kernels: Vec<Kernels>,
    /// Reusable per-GPU receive scratch for all_reduce, grown on demand (avoids a cudaMalloc
    /// per collective — 100+ per decode token).
    recv: std::cell::RefCell<Vec<CudaSlice<f32>>>,
    /// Reusable per-GPU accumulator scratch for the N>2 on-device all_reduce.
    acc: std::cell::RefCell<Vec<CudaSlice<f32>>>,
}

impl TpGroup {
    /// Create a group over the given device ordinals and best-effort enable P2P between every
    /// ordered pair (ignored if a pair can't peer — `memcpy_dtod` still works, host-staged).
    pub fn new(ordinals: &[usize]) -> Result<TpGroup> {
        if ordinals.len() < 2 {
            bail!("TpGroup needs >= 2 GPUs, got {}", ordinals.len());
        }
        let mut ctxs = Vec::new();
        let mut streams = Vec::new();
        let mut kernels = Vec::new();
        for &o in ordinals {
            let ctx = CudaContext::new(o)?;
            let k = Kernels::load(&ctx)?;
            streams.push(ctx.default_stream());
            kernels.push(k);
            ctxs.push(ctx);
        }
        let grp = TpGroup {
            ctxs,
            streams,
            kernels,
            recv: std::cell::RefCell::new(Vec::new()),
            acc: std::cell::RefCell::new(Vec::new()),
        };
        grp.enable_peer_access();
        Ok(grp)
    }

    pub fn world(&self) -> usize {
        self.ctxs.len()
    }

    /// Best-effort `cuCtxEnablePeerAccess` for each ordered pair. Errors are swallowed: a pair
    /// that can't peer (e.g. across PCIe host bridges) just falls back to host-staged copies.
    fn enable_peer_access(&self) {
        use cudarc::driver::sys as cu;
        for i in 0..self.world() {
            // Make ctx i current, then allow it to access each other ctx's memory.
            if unsafe { cu::cuCtxSetCurrent(self.ctxs[i].cu_ctx()) } != cu::CUresult::CUDA_SUCCESS {
                continue;
            }
            for j in 0..self.world() {
                if i == j {
                    continue;
                }
                // flags must be 0; already-enabled / unsupported return non-SUCCESS, ignore.
                unsafe { cu::cuCtxEnablePeerAccess(self.ctxs[j].cu_ctx(), 0) };
            }
        }
    }

    /// In-place all-reduce (sum) of one `len`-element f32 buffer per GPU: afterwards every
    /// `bufs[g]` holds the element-wise sum across all GPUs. TP=2 fast path.
    pub fn all_reduce_sum(&self, bufs: &mut [CudaSlice<f32>], len: u32) -> Result<()> {
        if bufs.len() != self.world() {
            bail!("all_reduce: {} bufs != world {}", bufs.len(), self.world());
        }
        if self.world() == 2 {
            // Reusable recv scratch (grown on demand), not a fresh alloc per call.
            {
                let mut recv = self.recv.borrow_mut();
                if recv.len() < 2 || recv[0].len() < len as usize {
                    recv.clear();
                    recv.push(self.streams[0].alloc_zeros::<f32>(len as usize)?);
                    recv.push(self.streams[1].alloc_zeros::<f32>(len as usize)?);
                }
            }
            let mut recv = self.recv.borrow_mut();
            let (left, right) = bufs.split_at_mut(1); // left=[g0], right=[g1]
                                                      // pull the peer's partial onto each GPU (cuMemcpyPeerAsync under the hood)
            self.streams[0].memcpy_dtod(&right[0], &mut recv[0])?; // g1 -> g0
            self.streams[1].memcpy_dtod(&left[0], &mut recv[1])?; // g0 -> g1
                                                                  // local sum
            self.kernels[0].add_assign(&mut left[0], &recv[0], len)?;
            self.kernels[1].add_assign(&mut right[0], &recv[1], len)?;
            self.streams[0].synchronize()?;
            self.streams[1].synchronize()?;
            return Ok(());
        }
        // General N (e.g. TP4): fully on-device all-reduce via P2P peer copies — no host
        // staging. Each GPU g builds acc[g] = sum_p bufs[p] by pulling every peer's partial
        // over cuMemcpyPeerAsync (direct PCIe/NVLink P2P) into reusable recv scratch, then
        // writes the sum back into bufs[g]. Reads and write-back are separated by a barrier so
        // no GPU observes a half-written peer buffer. The host-staged D2H+H2D path this
        // replaces cost ~104 round-trips per decode token and was the TP4 bottleneck (~9 tok/s).
        let w = self.world();
        let n = len as usize;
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
        // Make sure every partial is materialized before any peer reads it.
        for g in 0..w {
            self.streams[g].synchronize()?;
        }
        let mut recv = self.recv.borrow_mut();
        let mut acc = self.acc.borrow_mut();
        // Phase 1: acc[g] = bufs[g] + sum_{p!=g} bufs[p]. recv[g] is reused per peer; the
        // pull→add pair is serialized on stream[g], so the next pull can't clobber it early.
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
        // Barrier before write-back: no bufs[*] is mutated until every peer read has finished.
        for g in 0..w {
            self.streams[g].synchronize()?;
        }
        // Phase 2: bufs[g] <- acc[g] (local copy on each stream). No trailing host sync: the
        // caller's next kernel on stream[g] is ordered after this same-stream copy.
        for g in 0..w {
            self.streams[g].memcpy_dtod(&acc[g].slice(0..n), &mut bufs[g].slice_mut(0..n))?;
        }
        Ok(())
    }
}
