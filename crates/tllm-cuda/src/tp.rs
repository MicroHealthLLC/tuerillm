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
        let grp = TpGroup { ctxs, streams, kernels };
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
            // recv scratch on each GPU
            let mut recv0 = self.streams[0].alloc_zeros::<f32>(len as usize)?;
            let mut recv1 = self.streams[1].alloc_zeros::<f32>(len as usize)?;
            let (left, right) = bufs.split_at_mut(1); // left=[g0], right=[g1]
            // pull the peer's partial onto each GPU (cuMemcpyPeerAsync under the hood)
            self.streams[0].memcpy_dtod(&right[0], &mut recv0)?; // g1 -> g0
            self.streams[1].memcpy_dtod(&left[0], &mut recv1)?; // g0 -> g1
            // local sum
            self.kernels[0].add_assign(&mut left[0], &recv0, len)?;
            self.kernels[1].add_assign(&mut right[0], &recv1, len)?;
            self.streams[0].synchronize()?;
            self.streams[1].synchronize()?;
            return Ok(());
        }
        // General N: naive all-to-all — each GPU pulls and adds every peer's buffer.
        // (Correct but O(N^2) copies; TP>2 isn't a target yet. Kept simple on purpose.)
        let snapshot: Vec<Vec<f32>> = (0..self.world()).map(|g| self.streams[g].clone_dtoh(&bufs[g])).collect::<Result<_, _>>()?;
        for g in 0..self.world() {
            let mut acc = snapshot[g].clone();
            for (p, snap) in snapshot.iter().enumerate() {
                if p != g {
                    for (a, b) in acc.iter_mut().zip(snap) {
                        *a += *b;
                    }
                }
            }
            bufs[g] = self.streams[g].clone_htod(&acc)?;
        }
        Ok(())
    }
}
