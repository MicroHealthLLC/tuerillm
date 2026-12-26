//! Tensor-parallel Muse Glimmer forward (Megatron layout) across a `TpGroup`.
//!
//! Runs the 30B Q8 model split over N GPUs (N=2 for 2×24 GB, the origin cards). Per layer:
//! column-parallel QKV / attn_gate / ffn_gate / ffn_up (each GPU owns a slice of the output
//! heads/channels), row-parallel o-proj / ffn-down (each GPU owns a slice of the input), with
//! a P2P all-reduce after the o-proj and after ffn-down so every GPU holds the full hidden
//! state. Norms/residuals are replicated; the LM head is column-parallel over vocab and the
//! final logits are gathered on the host. Same numerics as the single-GPU `glimmer.rs`
//! (validated against the llama.cpp oracle), just sharded.

use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use half::f16;
use tllm_gguf::{GgmlType, Gguf};

use crate::glimmer::GlimmerConfig;
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{rope_neox_tables_at, rope_neox_tables_range, Kernels};
use crate::tp::TpGroup;

/// Per-GPU shard of one layer's weights.
struct LayerShard {
    attn_norm: CudaSlice<f32>, // replicated
    wq: CudaSlice<u8>,         // col-parallel [n_q_heads/W * hd, hidden]
    wk: CudaSlice<u8>,         // col-parallel [n_kv_heads/W * hd, hidden]
    wv: CudaSlice<u8>,
    wo: CudaSlice<u8>,        // row-parallel [hidden, n_q_heads/W * hd]
    q_norm: CudaSlice<f32>,   // replicated [hd]
    k_norm: CudaSlice<f32>,   // replicated [hd]
    attn_gate: CudaSlice<u8>, // col-parallel [n_q_heads/W * hd, hidden]
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: CudaSlice<u8>, // col-parallel [n_ff/W, hidden]
    ffn_up: CudaSlice<u8>,   // col-parallel [n_ff/W, hidden]
    ffn_down: CudaSlice<u8>, // row-parallel [hidden, n_ff/W]
    post_ffn_norm: CudaSlice<f32>,
}

struct KvCache {
    len: usize,
    cap: usize,
    k: Vec<CudaSlice<f32>>, // per layer [cap, n_kv_heads/W, hd]
    v: Vec<CudaSlice<f32>>,
}

/// Per-GPU scratch + persistent state for one step. One instance per GPU so each worker
/// thread owns exactly one `&mut`, letting the step drive all GPUs concurrently.
struct GpuBufs {
    x: CudaSlice<f32>,   // running hidden state (persists across layers)
    cos: CudaSlice<f32>, // rope tables (persist across layers)
    sin: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kbuf: CudaSlice<f32>,
    vbuf: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    gatev: CudaSlice<f32>,
    gatef: CudaSlice<f32>,
    up: CudaSlice<f32>,
    acc: CudaSlice<f32>,  // all-reduce accumulator (own)
    recv: CudaSlice<f32>, // all-reduce peer-pull scratch (own)
}

/// A per-GPU all-reduce partial buffer shared across the worker threads. During a decode step
/// only one worker writes index `g` (its own partial) and all workers read every index, with
/// the two phases separated by a [`std::sync::Barrier`]; that discipline makes the interior
/// mutability sound (and `CudaSlice` is already `Send + Sync`). The write-back phase after the
/// read barrier mirrors the original single-threaded `TpGroup::all_reduce_sum`.
struct SyncCell(std::cell::UnsafeCell<CudaSlice<f32>>);
// SAFETY: concurrent access is disjoint-by-index for writes and read-only otherwise, enforced
// by the barriers in `all_reduce_coop`; the underlying `CudaSlice` is itself `Sync`.
unsafe impl Sync for SyncCell {}
impl SyncCell {
    fn new(s: CudaSlice<f32>) -> Self {
        SyncCell(std::cell::UnsafeCell::new(s))
    }
    fn get(&self) -> *mut CudaSlice<f32> {
        self.0.get()
    }
}

/// Cooperative on-device all-reduce (sum), run by every worker thread for its own GPU `g`.
/// Bit-identical to `TpGroup::all_reduce_sum`'s N-way path (same summation order
/// `acc = cells[g] + Σ_{p≠g} cells[p]`, same write-back), but the per-GPU peer pulls + adds
/// issue in parallel from each worker's thread instead of serially from one host thread, and
/// the two cross-GPU barriers are plain host `Barrier`s the workers already hold.
#[allow(clippy::too_many_arguments)]
fn all_reduce_coop(
    g: usize,
    w: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    len: u32,
    barrier: &std::sync::Barrier,
) -> Result<()> {
    let n = len as usize;
    // Read phase: acc = own partial, then += each peer's partial (p = 0..w, skipping g).
    // SAFETY: all partials were materialized (each worker synced its stream) before the
    // barrier that precedes this call; here we only read cells[*].
    {
        let own = unsafe { &*cells[g].get() };
        s.memcpy_dtod(&own.slice(0..n), &mut acc.slice_mut(0..n))?;
    }
    for p in 0..w {
        if p == g {
            continue;
        }
        let peer = unsafe { &*cells[p].get() };
        s.memcpy_dtod(&peer.slice(0..n), &mut recv.slice_mut(0..n))?;
        k.add_assign(acc, recv, len)?;
    }
    // Make sure this worker's peer reads have completed before any peer overwrites its cell.
    s.synchronize()?;
    barrier.wait();
    // Write-back phase: store the reduced sum into this GPU's own cell (disjoint by index).
    // SAFETY: the barrier above guarantees every worker finished reading cells[*].
    {
        let own = unsafe { &mut *cells[g].get() };
        s.memcpy_dtod(&acc.slice(0..n), &mut own.slice_mut(0..n))?;
    }
    Ok(())
}

/// Borrow-bundle of one GPU's immutable resources, built per layer and moved into that GPU's
/// worker thread. Every field is `Sync`, so the bundle is `Send` — unlike `&MuseGlimmerTpBackend`
/// as a whole, which is not `Send` because `TpGroup` holds `RefCell` all-reduce scratch (only
/// ever touched on the main thread, between the threaded phases).
struct PhaseCtx<'a> {
    k: &'a Kernels,
    s: &'a Arc<CudaStream>,
    layer: &'a LayerShard,
    cfg: &'a GlimmerConfig,
    il: usize,
    nqh_sh: usize,
    nkvh_sh: usize,
    nff_sh: usize,
}

impl PhaseCtx<'_> {
    /// Attention for one GPU: norm → QKV → q/k-norm → rope → KV append → flash/gqa attend →
    /// sigmoid gate → row-parallel o-proj into `o_part`. Identical math/op-order to the serial
    /// version; only the host thread issuing the launches differs.
    fn attn(
        &self,
        pos0: usize,
        t_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        cache: &mut KvCache,
    ) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let (m, hu) = (t_n as u32, c.hidden as u32);
        let q_cols = (self.nqh_sh * hd) as u32;
        let kv_cols = (self.nkvh_sh * hd) as u32;
        let per = self.nkvh_sh * hd;
        let qsz = (t_n * self.nqh_sh * hd) as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, s, lw, il) = (self.k, self.s, self.layer, self.il);
        k.rms_norm(&mut b.normed, &b.x, &lw.attn_norm, c.eps, m, hu)?;
        k.gemm_q8_0(&mut b.q, &lw.wq, &b.normed, m, hu, q_cols)?;
        k.gemm_q8_0(&mut b.kbuf, &lw.wk, &b.normed, m, hu, kv_cols)?;
        k.gemm_q8_0(&mut b.vbuf, &lw.wv, &b.normed, m, hu, kv_cols)?;
        k.rms_norm_inplace(&mut b.q, &lw.q_norm, c.eps, (t_n * self.nqh_sh) as u32, hd as u32)?;
        k.rms_norm_inplace(&mut b.kbuf, &lw.k_norm, c.eps, (t_n * self.nkvh_sh) as u32, hd as u32)?;
        // Muse-Glimmer uses NORM (interleaved 2i,2i+1) RoPE, not split-half NEOX.
        k.rope(&mut b.q, &b.cos, &b.sin, m, self.nqh_sh as u32, hd as u32)?;
        k.rope(&mut b.kbuf, &b.cos, &b.sin, m, self.nkvh_sh as u32, hd as u32)?;
        let off = pos0 * per;
        let n = t_n * per;
        s.memcpy_dtod(&b.kbuf.slice(0..n), &mut cache.k[il].slice_mut(off..off + n))?;
        s.memcpy_dtod(&b.vbuf.slice(0..n), &mut cache.v[il].slice_mut(off..off + n))?;
        if m == 1 {
            k.attn_decode(
                &mut b.attn,
                &b.q,
                &cache.k[il],
                &cache.v[il],
                pos0 as u32,
                self.nqh_sh as u32,
                self.nkvh_sh as u32,
                hd as u32,
                scale,
                window,
            )?;
        } else {
            k.attn_gqa_window_kv(
                &mut b.attn,
                &b.q,
                &cache.k[il],
                &cache.v[il],
                m,
                (pos0 + t_n) as u32,
                pos0 as u32,
                self.nqh_sh as u32,
                self.nkvh_sh as u32,
                hd as u32,
                scale,
                window,
            )?;
        }
        k.gemm_q8_0(&mut b.gatev, &lw.attn_gate, &b.normed, m, hu, q_cols)?;
        k.sigmoid_inplace(&mut b.gatev, qsz)?;
        k.mul_assign(&mut b.attn, &b.gatev, qsz)?;
        k.gemm_q8_0(o_part, &lw.wo, &b.attn, m, q_cols, hu)?;
        Ok(())
    }

    /// Batched (continuous-batching) attention for one GPU: `b_n` sequences each decode one token,
    /// each attending ITS OWN per-sequence KV cache (`kptr[bi]`/`vptr[bi]`) at its own position
    /// (`pos_dev[bi]`). Same math/op-order as the single-stream `attn`, but the GEMMs run at m=B
    /// (weights read once, amortized across B users) and the KV append + flash decode use the
    /// batched kernels. For `b_n == 1` every kernel reduces to its single-stream counterpart
    /// bit-for-bit, so a sequence decoded in a batch matches the same sequence decoded alone.
    #[allow(clippy::too_many_arguments)]
    fn attn_batched(
        &self,
        b_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        pos_dev: &CudaSlice<u32>,
        kptr: &CudaSlice<u64>,
        vptr: &CudaSlice<u64>,
    ) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let (m, hu) = (b_n as u32, c.hidden as u32);
        let q_cols = (self.nqh_sh * hd) as u32;
        let kv_cols = (self.nkvh_sh * hd) as u32;
        let per = self.nkvh_sh * hd;
        let qsz = (b_n * self.nqh_sh * hd) as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, lw) = (self.k, self.layer);
        k.rms_norm(&mut b.normed, &b.x, &lw.attn_norm, c.eps, m, hu)?;
        k.gemm_q8_0(&mut b.q, &lw.wq, &b.normed, m, hu, q_cols)?;
        k.gemm_q8_0(&mut b.kbuf, &lw.wk, &b.normed, m, hu, kv_cols)?;
        k.gemm_q8_0(&mut b.vbuf, &lw.wv, &b.normed, m, hu, kv_cols)?;
        k.rms_norm_inplace(&mut b.q, &lw.q_norm, c.eps, (b_n * self.nqh_sh) as u32, hd as u32)?;
        k.rms_norm_inplace(&mut b.kbuf, &lw.k_norm, c.eps, (b_n * self.nkvh_sh) as u32, hd as u32)?;
        k.rope(&mut b.q, &b.cos, &b.sin, m, self.nqh_sh as u32, hd as u32)?;
        k.rope(&mut b.kbuf, &b.cos, &b.sin, m, self.nkvh_sh as u32, hd as u32)?;
        // Append each sequence's new K/V row into its own cache at its own position (one launch).
        k.kv_append_batched(kptr, vptr, &b.kbuf, &b.vbuf, pos_dev, m, per as u32)?;
        k.attn_decode_batched(
            &mut b.attn,
            &b.q,
            kptr,
            vptr,
            pos_dev,
            m,
            self.nqh_sh as u32,
            self.nkvh_sh as u32,
            hd as u32,
            scale,
            window,
        )?;
        k.gemm_q8_0(&mut b.gatev, &lw.attn_gate, &b.normed, m, hu, q_cols)?;
        k.sigmoid_inplace(&mut b.gatev, qsz)?;
        k.mul_assign(&mut b.attn, &b.gatev, qsz)?;
        k.gemm_q8_0(o_part, &lw.wo, &b.attn, m, q_cols, hu)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_paged(
        &self,
        pos0: usize,
        t_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        kv_pool: &mut PagedKvPool,
        slots_dev: &CudaSlice<u32>,
        btable_dev: &CudaSlice<u32>,
    ) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let (m, hu) = (t_n as u32, c.hidden as u32);
        let q_cols = (self.nqh_sh * hd) as u32;
        let kv_cols = (self.nkvh_sh * hd) as u32;
        let qsz = (t_n * self.nqh_sh * hd) as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, lw, il) = (self.k, self.layer, self.il);
        k.rms_norm(&mut b.normed, &b.x, &lw.attn_norm, c.eps, m, hu)?;
        k.gemm_q8_0(&mut b.q, &lw.wq, &b.normed, m, hu, q_cols)?;
        k.gemm_q8_0(&mut b.kbuf, &lw.wk, &b.normed, m, hu, kv_cols)?;
        k.gemm_q8_0(&mut b.vbuf, &lw.wv, &b.normed, m, hu, kv_cols)?;
        k.rms_norm_inplace(&mut b.q, &lw.q_norm, c.eps, (t_n * self.nqh_sh) as u32, hd as u32)?;
        k.rms_norm_inplace(&mut b.kbuf, &lw.k_norm, c.eps, (t_n * self.nkvh_sh) as u32, hd as u32)?;
        k.rope(&mut b.q, &b.cos, &b.sin, m, self.nqh_sh as u32, hd as u32)?;
        k.rope(&mut b.kbuf, &b.cos, &b.sin, m, self.nkvh_sh as u32, hd as u32)?;
        kv_pool.write_layer(k, il, &b.kbuf, &b.vbuf, slots_dev, m)?;
        k.paged_attn_prefill(
            &mut b.attn,
            &b.q,
            &kv_pool.k_pools[il],
            &kv_pool.v_pools[il],
            btable_dev,
            pos0 as u32,
            m,
            kv_pool.block_size as u32,
            self.nqh_sh as u32,
            self.nkvh_sh as u32,
            hd as u32,
            scale,
            window,
            0.0,
            kv_pool.dtype.code(),
        )?;
        k.gemm_q8_0(&mut b.gatev, &lw.attn_gate, &b.normed, m, hu, q_cols)?;
        k.sigmoid_inplace(&mut b.gatev, qsz)?;
        k.mul_assign(&mut b.attn, &b.gatev, qsz)?;
        k.gemm_q8_0(o_part, &lw.wo, &b.attn, m, q_cols, hu)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_paged_batched(
        &self,
        b_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        kv_pool: &mut PagedKvPool,
        slots_dev: &CudaSlice<u32>,
        bt_dev: &CudaSlice<u32>,
        seq_lens_dev: &CudaSlice<u32>,
        max_blks: u32,
    ) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let (m, hu) = (b_n as u32, c.hidden as u32);
        let q_cols = (self.nqh_sh * hd) as u32;
        let kv_cols = (self.nkvh_sh * hd) as u32;
        let qsz = (b_n * self.nqh_sh * hd) as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, lw, il) = (self.k, self.layer, self.il);
        k.rms_norm(&mut b.normed, &b.x, &lw.attn_norm, c.eps, m, hu)?;
        k.gemm_q8_0(&mut b.q, &lw.wq, &b.normed, m, hu, q_cols)?;
        k.gemm_q8_0(&mut b.kbuf, &lw.wk, &b.normed, m, hu, kv_cols)?;
        k.gemm_q8_0(&mut b.vbuf, &lw.wv, &b.normed, m, hu, kv_cols)?;
        k.rms_norm_inplace(&mut b.q, &lw.q_norm, c.eps, (b_n * self.nqh_sh) as u32, hd as u32)?;
        k.rms_norm_inplace(&mut b.kbuf, &lw.k_norm, c.eps, (b_n * self.nkvh_sh) as u32, hd as u32)?;
        k.rope(&mut b.q, &b.cos, &b.sin, m, self.nqh_sh as u32, hd as u32)?;
        k.rope(&mut b.kbuf, &b.cos, &b.sin, m, self.nkvh_sh as u32, hd as u32)?;
        kv_pool.write_layer(k, il, &b.kbuf, &b.vbuf, slots_dev, m)?;
        k.paged_attn_decode(
            &mut b.attn,
            &b.q,
            &kv_pool.k_pools[il],
            &kv_pool.v_pools[il],
            bt_dev,
            seq_lens_dev,
            m,
            max_blks,
            kv_pool.block_size as u32,
            self.nqh_sh as u32,
            self.nkvh_sh as u32,
            hd as u32,
            scale,
            window,
            0.0,
            kv_pool.dtype.code(),
        )?;
        k.gemm_q8_0(&mut b.gatev, &lw.attn_gate, &b.normed, m, hu, q_cols)?;
        k.sigmoid_inplace(&mut b.gatev, qsz)?;
        k.mul_assign(&mut b.attn, &b.gatev, qsz)?;
        k.gemm_q8_0(o_part, &lw.wo, &b.attn, m, q_cols, hu)?;
        Ok(())
    }

    /// Post-attn norm + residual (on the all-reduced `o_part`) then FFN for one GPU, into
    /// `down_part`. Identical math/op-order to the serial version.
    fn ffn(
        &self,
        t_n: usize,
        b: &mut GpuBufs,
        o_part: &mut CudaSlice<f32>,
        down_part: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let c = self.cfg;
        let (h, hu) = (c.hidden, c.hidden as u32);
        let m = t_n as u32;
        let ffsz = (t_n * self.nff_sh) as u32;
        let (k, lw) = (self.k, self.layer);
        k.rms_norm_inplace(o_part, &lw.post_attn_norm, c.post_eps, m, hu)?;
        k.add_assign(&mut b.x, o_part, (t_n * h) as u32)?;
        k.rms_norm(&mut b.normed, &b.x, &lw.ffn_norm, c.eps, m, hu)?;
        if m == 1 {
            k.ffn_gate_up_silu_q8(&mut b.gatef, &lw.ffn_gate, &lw.ffn_up, &b.normed, hu, self.nff_sh as u32)?;
        } else {
            k.gemm_q8_0(&mut b.gatef, &lw.ffn_gate, &b.normed, m, hu, self.nff_sh as u32)?;
            k.gemm_q8_0(&mut b.up, &lw.ffn_up, &b.normed, m, hu, self.nff_sh as u32)?;
            k.silu_inplace(&mut b.gatef, ffsz)?;
            k.mul_assign(&mut b.gatef, &b.up, ffsz)?;
        }
        k.gemm_q8_0(down_part, &lw.ffn_down, &b.gatef, m, self.nff_sh as u32, hu)?;
        Ok(())
    }
}

pub struct MuseGlimmerTpBackend {
    cfg: GlimmerConfig,
    tp: TpGroup,
    world: usize,
    nqh_sh: usize,                    // n_q_heads per GPU
    nkvh_sh: usize,                   // n_kv_heads per GPU
    nff_sh: usize,                    // n_ff per GPU
    vocab_sh: usize,                  // vocab per GPU
    layers: Vec<Vec<LayerShard>>,     // [gpu][layer]
    output_norm: Vec<CudaSlice<f32>>, // replicated per gpu
    output: Vec<CudaSlice<u8>>,       // col-parallel LM head [vocab/W, hidden]
    ones_hidden: Vec<CudaSlice<f32>>,
    g: Gguf,
    max_context: usize,
    caches: std::collections::HashMap<tllm_core::kv::SeqId, Vec<KvCache>>, // per gpu
    kv_pools: Option<Vec<PagedKvPool>>,
    fallback_tables: std::collections::HashMap<tllm_core::kv::SeqId, Vec<u32>>,
    next_fallback_block: u32,
}

/// Device base address (as u64) of a slice, for building per-sequence KV pointer arrays
/// consumed by the batched append / flash-decode kernels.
fn dev_addr(s: &CudaStream, sl: &CudaSlice<f32>) -> u64 {
    let (p, _g) = sl.device_ptr(s);
    p
}

fn dequant_q8_0_row(bytes: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for b in 0..n / 32 {
        let blk = &bytes[b * 34..b * 34 + 34];
        let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for i in 0..32 {
            out[b * 32 + i] = scale * (blk[2 + i] as i8 as f32);
        }
    }
    out
}

impl MuseGlimmerTpBackend {
    pub fn load(
        path: impl AsRef<std::path::Path>,
        ordinals: &[usize],
        cfg: GlimmerConfig,
    ) -> Result<MuseGlimmerTpBackend> {
        let world = ordinals.len();
        let tp = TpGroup::new(ordinals)?;
        let g = Gguf::open(&path)?;
        let hd = cfg.head_dim;
        // GQA tensor-parallel: Q heads, FFN channels and vocab split evenly across the world.
        // KV heads split too when world <= n_kv_heads; when world > n_kv_heads (e.g. TP4 with
        // Glimmer's 2 KV heads) each KV head is *replicated* across a group of world/n_kv_heads
        // GPUs — the standard GQA-TP layout (vLLM does the same). GPU gi then owns the single
        // KV head `gi*n_kv_heads/world`, computed/cached redundantly within its group, while its
        // n_q_heads/world query heads attend it. Requires world | n_kv_heads OR n_kv_heads | world.
        let kv_ok = cfg.n_kv_heads.is_multiple_of(world) || world.is_multiple_of(cfg.n_kv_heads);
        if !cfg.n_q_heads.is_multiple_of(world)
            || !kv_ok
            || !cfg.n_ff.is_multiple_of(world)
            || !cfg.vocab.is_multiple_of(world)
        {
            bail!(
                "world {world}: need world | n_q_heads {} ({}), (world | n_kv_heads {} or n_kv_heads | world) ({}), \
                 world | n_ff {} ({}), world | vocab {} ({})",
                cfg.n_q_heads,
                cfg.n_q_heads.is_multiple_of(world),
                cfg.n_kv_heads,
                kv_ok,
                cfg.n_ff,
                cfg.n_ff.is_multiple_of(world),
                cfg.vocab,
                cfg.vocab.is_multiple_of(world),
            );
        }
        let nkvh_sh = (cfg.n_kv_heads / world).max(1);
        let (nqh_sh, nff_sh, vocab_sh) = (cfg.n_q_heads / world, cfg.n_ff / world, cfg.vocab / world);

        // Raw Q8 tensor as bytes + its [n_out, n_in] (ne1, ne0) dims.
        let q8_raw = |name: &str| -> Result<(Vec<u8>, usize, usize)> {
            let t = g.tensor(name)?;
            if t.ty != GgmlType::Q8_0 {
                bail!("{name}: expected Q8_0, got {:?}", t.ty);
            }
            let n_in = t.dims.first().copied().context("dim0")? as usize;
            let n_out = t.dims.get(1).copied().unwrap_or(1) as usize;
            Ok((g.tensor_bytes(t)?.to_vec(), n_out, n_in))
        };
        // Column-parallel: output rows [g*n_out/W, ..) — a contiguous byte range (rows are
        // contiguous Q8). Returns this gpu's shard bytes.
        let col = |name: &str, gi: usize| -> Result<CudaSlice<u8>> {
            let (bytes, n_out, n_in) = q8_raw(name)?;
            let row_bytes = (n_in / 32) * 34;
            let rows = n_out / world;
            let start = gi * rows * row_bytes;
            Ok(tp.streams[gi].clone_htod(&bytes[start..start + rows * row_bytes])?)
        };
        // KV column shard with replication: GPU gi owns `nkvh_sh` KV head(s) starting at head
        // `gi*n_kv_heads/world`. When world>n_kv_heads this maps several GPUs to the same head
        // (replicated); when world<=n_kv_heads it's the plain contiguous split. n_out = n_kv_heads*hd.
        let kv_col = |name: &str, gi: usize| -> Result<CudaSlice<u8>> {
            let (bytes, n_out, n_in) = q8_raw(name)?;
            let row_bytes = (n_in / 32) * 34;
            let head_start = gi * cfg.n_kv_heads / world;
            let start_row = head_start * hd;
            let rows = nkvh_sh * hd;
            if start_row + rows > n_out {
                bail!("{name}: kv shard [{start_row}..{}] exceeds n_out {n_out}", start_row + rows);
            }
            let start = start_row * row_bytes;
            Ok(tp.streams[gi].clone_htod(&bytes[start..start + rows * row_bytes])?)
        };
        // Row-parallel: input columns [g*n_in/W, ..) — per output row, take that block sub-range
        // and repack into a dense [n_out, n_in/W] Q8 tensor for this gpu.
        let row = |name: &str, gi: usize| -> Result<CudaSlice<u8>> {
            let (bytes, n_out, n_in) = q8_raw(name)?;
            let row_bytes = (n_in / 32) * 34;
            let sh_blocks = (n_in / world) / 32;
            let sh_row_bytes = sh_blocks * 34;
            let off = gi * sh_row_bytes;
            let mut out = Vec::with_capacity(n_out * sh_row_bytes);
            for r in 0..n_out {
                let base = r * row_bytes + off;
                out.extend_from_slice(&bytes[base..base + sh_row_bytes]);
            }
            Ok(tp.streams[gi].clone_htod(&out)?)
        };
        // Replicated F32 tensor on every gpu.
        let f32_rep = |name: &str| -> Result<Vec<CudaSlice<f32>>> {
            let t = g.tensor(name)?;
            if t.ty != GgmlType::F32 {
                bail!("{name}: expected F32, got {:?}", t.ty);
            }
            let v: Vec<f32> = g
                .tensor_bytes(t)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            (0..world).map(|gi| Ok(tp.streams[gi].clone_htod(&v)?)).collect()
        };

        let mut layers: Vec<Vec<LayerShard>> = (0..world).map(|_| Vec::with_capacity(cfg.n_layers)).collect();
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let an = f32_rep(&format!("{p}.attn_norm.weight"))?;
            let qn = f32_rep(&format!("{p}.attn_q_norm.weight"))?;
            let kn = f32_rep(&format!("{p}.attn_k_norm.weight"))?;
            let pan = f32_rep(&format!("{p}.post_attention_norm.weight"))?;
            let fn_ = f32_rep(&format!("{p}.ffn_norm.weight"))?;
            let pfn = f32_rep(&format!("{p}.post_ffw_norm.weight"))?;
            for (gi, lv) in layers.iter_mut().enumerate() {
                lv.push(LayerShard {
                    attn_norm: an[gi].clone(),
                    wq: col(&format!("{p}.attn_q.weight"), gi)?,
                    wk: kv_col(&format!("{p}.attn_k.weight"), gi)?,
                    wv: kv_col(&format!("{p}.attn_v.weight"), gi)?,
                    wo: row(&format!("{p}.attn_output.weight"), gi)?,
                    q_norm: qn[gi].clone(),
                    k_norm: kn[gi].clone(),
                    attn_gate: col(&format!("{p}.attn_gate.weight"), gi)?,
                    post_attn_norm: pan[gi].clone(),
                    ffn_norm: fn_[gi].clone(),
                    ffn_gate: col(&format!("{p}.ffn_gate.weight"), gi)?,
                    ffn_up: col(&format!("{p}.ffn_up.weight"), gi)?,
                    ffn_down: row(&format!("{p}.ffn_down.weight"), gi)?,
                    post_ffn_norm: pfn[gi].clone(),
                });
            }
        }
        let output_norm = f32_rep("output_norm.weight")?;
        let output: Vec<CudaSlice<u8>> = (0..world).map(|gi| col("output.weight", gi)).collect::<Result<_>>()?;
        let ones_hidden: Vec<CudaSlice<f32>> =
            (0..world).map(|gi| Ok(tp.streams[gi].clone_htod(&vec![1f32; cfg.hidden])?)).collect::<Result<_>>()?;
        let max_context = g.arch_key("context_length").and_then(|v| v.as_u64()).unwrap_or(8192) as usize;

        Ok(MuseGlimmerTpBackend {
            cfg,
            tp,
            world,
            nqh_sh,
            nkvh_sh,
            nff_sh,
            vocab_sh,
            layers,
            output_norm,
            output,
            ones_hidden,
            g,
            max_context,
            caches: std::collections::HashMap::new(),
            kv_pools: None,
            fallback_tables: std::collections::HashMap::new(),
            next_fallback_block: 0,
        })
    }

    /// Upgrade TP Glimmer to `PagedKvPool` (`F16`, `BF16`, or `FP8_E4M3`) sized to GPU VRAM,
    /// cutting KV memory 2×–4× and enabling `1M` context, high `m = B` concurrency, and prefix caching!
    pub fn enable_paged_kv(
        &mut self,
        cc: tllm_core::gpu::ComputeCap,
        kv_cache_dtype: &str,
        kv_block_size: usize,
        max_context: usize,
        kv_bytes_budget: u64,
    ) -> Result<()> {
        let kv_dtype = KvDtype::resolve(kv_cache_dtype, cc)?;
        let block_size = kv_block_size.max(16);
        let per = self.nkvh_sh * self.cfg.head_dim;
        let kv_dims = vec![per; self.cfg.n_layers];
        let bytes_per_block_per_gpu = self.cfg.n_layers * 2 * block_size * per * kv_dtype.bytes_per_elem();

        let min_free = self
            .tp
            .ctxs
            .iter()
            .filter_map(|ctx| ctx.mem_get_info().ok().map(|(f, _)| f as u64))
            .min()
            .unwrap_or(4 << 30);
        let safe_free = min_free.saturating_sub((min_free * 15 / 100).max(1536 << 20));
        let budget_per_gpu =
            if kv_bytes_budget > 0 { (kv_bytes_budget / self.world as u64).min(safe_free) } else { safe_free };
        let num_blocks = ((budget_per_gpu as usize) / bytes_per_block_per_gpu.max(1)).clamp(64, 524_288);
        let mut pools = Vec::with_capacity(self.world);
        for gi in 0..self.world {
            pools.push(PagedKvPool::allocate(&self.tp.streams[gi], num_blocks, block_size, kv_dims.clone(), kv_dtype)?);
        }
        if max_context > 0 {
            self.max_context = max_context;
        }
        tracing::info!(
            "MuseGlimmer TP{} enabled {:?} PagedKvPool: {} blocks ({} tokens/replica)",
            self.world,
            kv_dtype,
            num_blocks,
            num_blocks * block_size
        );
        self.kv_pools = Some(pools);
        Ok(())
    }

    fn ensure_block_table(&mut self, seq: tllm_core::kv::SeqId, needed_len: usize, provided: &[u32]) -> Vec<u32> {
        if !provided.is_empty() {
            return provided.to_vec();
        }
        let pools = self.kv_pools.as_ref().unwrap();
        let bs = pools[0].block_size;
        let max_blks = pools[0].num_blocks as u32;
        let needed = needed_len.div_ceil(bs).max(1);
        let entry = self.fallback_tables.entry(seq).or_default();
        while entry.len() < needed {
            let b = self.next_fallback_block % max_blks.max(1);
            self.next_fallback_block = self.next_fallback_block.wrapping_add(1);
            entry.push(b);
        }
        entry.clone()
    }

    pub fn prefill_last_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut caches = self.alloc_caches(tokens.len().max(16))?;
        let r = self.step(&mut caches, 0, tokens, true)?;
        r.context("need_logits")
    }

    fn alloc_caches(&self, cap: usize) -> Result<Vec<KvCache>> {
        let c = &self.cfg;
        let per = self.nkvh_sh * c.head_dim;
        (0..self.world)
            .map(|gi| {
                let mut k = Vec::with_capacity(c.n_layers);
                let mut v = Vec::with_capacity(c.n_layers);
                for _ in 0..c.n_layers {
                    k.push(self.tp.streams[gi].alloc_zeros::<f32>(cap * per)?);
                    v.push(self.tp.streams[gi].alloc_zeros::<f32>(cap * per)?);
                }
                Ok(KvCache { len: 0, cap, k, v })
            })
            .collect()
    }

    fn ensure_cap(&self, caches: &mut [KvCache], needed: usize) -> Result<()> {
        if needed <= caches[0].cap {
            return Ok(());
        }
        let c = &self.cfg;
        let per = self.nkvh_sh * c.head_dim;
        let newcap = needed.next_power_of_two().max(256).min(self.max_context.max(needed));
        for gi in 0..self.world {
            for il in 0..c.n_layers {
                let mut nk = self.tp.streams[gi].alloc_zeros::<f32>(newcap * per)?;
                let mut nv = self.tp.streams[gi].alloc_zeros::<f32>(newcap * per)?;
                if caches[gi].len > 0 {
                    let n = caches[gi].len * per;
                    self.tp.streams[gi].memcpy_dtod(&caches[gi].k[il].slice(0..n), &mut nk.slice_mut(0..n))?;
                    self.tp.streams[gi].memcpy_dtod(&caches[gi].v[il].slice(0..n), &mut nv.slice_mut(0..n))?;
                }
                caches[gi].k[il] = nk;
                caches[gi].v[il] = nv;
            }
            caches[gi].cap = newcap;
        }
        Ok(())
    }

    // `W` is the tensor-parallel world size, named to match the Megatron sharding math.
    #[allow(non_snake_case)]
    fn step(
        &self,
        caches: &mut [KvCache],
        pos0: usize,
        new_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        if new_tokens.is_empty() {
            return Ok(None);
        }
        if pos0 < caches[0].len {
            for cc in caches.iter_mut() {
                cc.len = pos0;
            }
        } else if pos0 > caches[0].len {
            bail!("kv cache gap: pos0 {pos0} > len {}", caches[0].len);
        }
        let (h, hd) = (c.hidden, c.head_dim);
        let t_n = new_tokens.len();
        let total = pos0 + t_n;
        self.ensure_cap(caches, total)?;
        let (m, hu) = (t_n as u32, h as u32);
        let W = self.world;

        // input embedding (host Q8 gather + RMS-norm with ones), replicated to every gpu
        let embd = self.g.tensor("token_embd.weight")?;
        let embd_bytes = self.g.tensor_bytes(embd)?;
        let row_q8 = (h / 32) * 34;
        let mut x_host = vec![0f32; t_n * h];
        for (ti, &tok) in new_tokens.iter().enumerate() {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
            let d = dequant_q8_0_row(&embd_bytes[tok as usize * row_q8..(tok as usize + 1) * row_q8], h);
            x_host[ti * h..(ti + 1) * h].copy_from_slice(&d);
        }
        // rope tables (replicated)
        let (cos_h, sin_h) = rope_neox_tables_range(pos0, t_n, hd, c.rope_base, None);

        // Per-GPU buffers, allocated ONCE and reused across all 52 layers. One `GpuBufs` per
        // GPU (plus the two all-reduce partial Vecs) so each worker thread owns exactly one
        // `&mut` set and the borrow checker lets us drive all GPUs from separate host threads.
        let qsz = t_n * self.nqh_sh * hd;
        let kvsz = t_n * self.nkvh_sh * hd;
        let ffsz = t_n * self.nff_sh;
        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let mut xi = s.clone_htod(&x_host)?;
            self.tp.kernels[gi].rms_norm_inplace(&mut xi, &self.ones_hidden[gi], c.eps, m, hu)?;
            bufs.push(GpuBufs {
                x: xi,
                cos: s.clone_htod(&cos_h)?,
                sin: s.clone_htod(&sin_h)?,
                normed: s.alloc_zeros::<f32>(t_n * h)?,
                q: s.alloc_zeros::<f32>(qsz)?,
                kbuf: s.alloc_zeros::<f32>(kvsz)?,
                vbuf: s.alloc_zeros::<f32>(kvsz)?,
                attn: s.alloc_zeros::<f32>(qsz)?,
                gatev: s.alloc_zeros::<f32>(qsz)?,
                gatef: s.alloc_zeros::<f32>(ffsz)?,
                up: s.alloc_zeros::<f32>(ffsz)?,
                acc: s.alloc_zeros::<f32>(t_n * h)?,
                recv: s.alloc_zeros::<f32>(t_n * h)?,
            });
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
        }

        // One persistent host thread per GPU for the whole layer stack: launches issue
        // concurrently and the two per-layer all-reduces are cooperative (each worker pulls its
        // peers and adds, synchronizing only at plain `Barrier`s). Spawning W threads ONCE per
        // step — not per phase — is what makes this a win over the single-thread baseline.
        // Each closure borrows only `Sync` resources of its GPU (kernels/stream/layer-shard/cfg)
        // plus its own `&mut GpuBufs`/`&mut KvCache`; the shared all-reduce partials live in
        // `SyncCell`s guarded by the barriers. The whole scope joins before the head below.
        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let len = (t_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        std::thread::scope(|sc| -> Result<()> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .zip(caches.iter_mut())
                .enumerate()
                .map(|(gi, (b, cache))| {
                    let kernels_g = &self.tp.kernels[gi];
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let cfg = c;
                    let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
                    sc.spawn(move || -> Result<()> {
                        for il in 0..cfg.n_layers {
                            let ctx = PhaseCtx {
                                k: kernels_g,
                                s: stream_g,
                                layer: &layers_g[il],
                                cfg,
                                il,
                                nqh_sh: nqh,
                                nkvh_sh: nkvh,
                                nff_sh: nff,
                            };
                            // attention -> own o-partial
                            // SAFETY: only this worker writes o_cells[gi]; peers read it only
                            // after the barrier below, once we have synced our stream.
                            let o = unsafe { &mut *o_cells[gi].get() };
                            ctx.attn(pos0, t_n, b, o, cache)?;
                            stream_g.synchronize()?;
                            barrier.wait();
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            // post-attn norm + residual + FFN -> own down-partial
                            // SAFETY: disjoint-by-index writes; the reduced o-partial for this
                            // GPU sits in o_cells[gi] after the all-reduce write-back.
                            let o = unsafe { &mut *o_cells[gi].get() };
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(t_n, b, o, d)?;
                            stream_g.synchronize()?;
                            barrier.wait();
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                d_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            // post-ffn norm + residual (own GPU, no cross-GPU dependency)
                            // SAFETY: disjoint-by-index; no peer reads d_cells[gi] past the
                            // all-reduce write-back above.
                            let d = unsafe { &mut *d_cells[gi].get() };
                            kernels_g.rms_norm_inplace(d, &layers_g[il].post_ffn_norm, cfg.post_eps, m, hu)?;
                            kernels_g.add_assign(&mut b.x, d, len)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            for hdl in handles {
                hdl.join().map_err(|_| anyhow!("decode worker thread panicked"))??;
            }
            Ok(())
        })?;

        for cc in caches.iter_mut() {
            cc.len = total;
        }
        if !need_logits {
            for gi in 0..W {
                self.tp.streams[gi].synchronize()?;
            }
            return Ok(None);
        }

        // --- head: output_norm (replicated), col-parallel LM head, gather last-token logits ---
        let last = t_n - 1;
        let mut full = vec![0f32; c.vocab];
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut normed = s.alloc_zeros::<f32>(t_n * h)?;
            k.rms_norm(&mut normed, &bufs[gi].x, &self.output_norm[gi], c.eps, m, hu)?;
            let mut logits = s.alloc_zeros::<f32>(t_n * self.vocab_sh)?;
            k.gemm_q8_0(&mut logits, &self.output[gi], &normed, m, hu, self.vocab_sh as u32)?;
            if (c.logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, c.logit_scale, (t_n * self.vocab_sh) as u32)?;
            }
            if c.final_softcap > 0.0 {
                k.softcap(&mut logits, c.final_softcap, (t_n * self.vocab_sh) as u32)?;
            }
            s.synchronize()?;
            let part = s.clone_dtoh(&logits)?;
            // this gpu owns vocab slice [gi*vocab_sh, (gi+1)*vocab_sh)
            full[gi * self.vocab_sh..(gi + 1) * self.vocab_sh]
                .copy_from_slice(&part[last * self.vocab_sh..(last + 1) * self.vocab_sh]);
        }
        Ok(Some(full))
    }

    /// **Continuous-batching decode**: `B` sequences each decode one token this step. Every weight
    /// GEMM runs at m=B so each weight matrix is read ONCE and amortized across all B users' tokens
    /// (single-stream TP4 decode is memory-bandwidth-bound down a 52-deep serial chain of tiny m=1
    /// kernels + 2 cross-GPU all-reduces per layer — batching is the multi-user throughput lever:
    /// the m=1 kernels become m=B and do real work, and each all-reduce now carries [B, hidden]
    /// instead of [1, hidden] for the same collective cost). Each sequence keeps its own per-GPU KV
    /// cache; the batched append + flash-decode kernels keep every user's attention over its own KV
    /// range. For `b_n == 1` the path is bit-for-bit the single-stream `step` decode.
    #[allow(non_snake_case)]
    fn step_batched(
        &self,
        seq_caches: &mut [Vec<KvCache>],
        positions: &[u32],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let b_n = tokens.len();
        let (h, hd) = (c.hidden, c.head_dim);
        let (m, hu) = (b_n as u32, h as u32);
        let W = self.world;

        // input embedding (host Q8 gather + RMS-norm with ones), replicated to every gpu
        let embd = self.g.tensor("token_embd.weight")?;
        let embd_bytes = self.g.tensor_bytes(embd)?;
        let row_q8 = (h / 32) * 34;
        let mut x_host = vec![0f32; b_n * h];
        for (bi, &tok) in tokens.iter().enumerate() {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
            let d = dequant_q8_0_row(&embd_bytes[tok as usize * row_q8..(tok as usize + 1) * row_q8], h);
            x_host[bi * h..(bi + 1) * h].copy_from_slice(&d);
        }
        // Per-sequence rope tables: each sequence's token sits at its own absolute position.
        let (cos_h, sin_h) = rope_neox_tables_at(positions, hd, c.rope_base, None);

        // Per-GPU buffers sized m=B, allocated ONCE and reused across all 52 layers. Plus the
        // per-GPU per-layer per-sequence KV base-address arrays and per-GPU positions, uploaded
        // once (base addresses are stable — `ensure_cap` already ran, no realloc this step).
        let qsz = b_n * self.nqh_sh * hd;
        let kvsz = b_n * self.nkvh_sh * hd;
        let ffsz = b_n * self.nff_sh;
        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut kptr_dev: Vec<Vec<CudaSlice<u64>>> = Vec::with_capacity(W);
        let mut vptr_dev: Vec<Vec<CudaSlice<u64>>> = Vec::with_capacity(W);
        let mut pos_dev: Vec<CudaSlice<u32>> = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let mut xi = s.clone_htod(&x_host)?;
            self.tp.kernels[gi].rms_norm_inplace(&mut xi, &self.ones_hidden[gi], c.eps, m, hu)?;
            bufs.push(GpuBufs {
                x: xi,
                cos: s.clone_htod(&cos_h)?,
                sin: s.clone_htod(&sin_h)?,
                normed: s.alloc_zeros::<f32>(b_n * h)?,
                q: s.alloc_zeros::<f32>(qsz)?,
                kbuf: s.alloc_zeros::<f32>(kvsz)?,
                vbuf: s.alloc_zeros::<f32>(kvsz)?,
                attn: s.alloc_zeros::<f32>(qsz)?,
                gatev: s.alloc_zeros::<f32>(qsz)?,
                gatef: s.alloc_zeros::<f32>(ffsz)?,
                up: s.alloc_zeros::<f32>(ffsz)?,
                acc: s.alloc_zeros::<f32>(b_n * h)?,
                recv: s.alloc_zeros::<f32>(b_n * h)?,
            });
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            pos_dev.push(s.clone_htod(positions)?);
            let mut kl = Vec::with_capacity(c.n_layers);
            let mut vl = Vec::with_capacity(c.n_layers);
            for il in 0..c.n_layers {
                let kps: Vec<u64> = (0..b_n).map(|bi| dev_addr(s, &seq_caches[bi][gi].k[il])).collect();
                let vps: Vec<u64> = (0..b_n).map(|bi| dev_addr(s, &seq_caches[bi][gi].v[il])).collect();
                kl.push(s.clone_htod(&kps)?);
                vl.push(s.clone_htod(&vps)?);
            }
            kptr_dev.push(kl);
            vptr_dev.push(vl);
        }

        // One persistent host thread per GPU for the whole layer stack (same architecture as the
        // single-stream `step`): the two per-layer all-reduces are cooperative, now reducing
        // [B, hidden] per GPU. The worker drives the batched kernels via the per-GPU device
        // pointer arrays built above; `seq_caches` stays alive (and untouched by the host) for the
        // whole scope, so the on-device writes through those pointers are sound.
        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let len = (b_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let kptr_dev = &kptr_dev;
        let vptr_dev = &vptr_dev;
        let pos_dev = &pos_dev;
        std::thread::scope(|sc| -> Result<()> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .enumerate()
                .map(|(gi, b)| {
                    let kernels_g = &self.tp.kernels[gi];
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let cfg = c;
                    let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
                    let kptr_g = &kptr_dev[gi];
                    let vptr_g = &vptr_dev[gi];
                    let pos_g = &pos_dev[gi];
                    sc.spawn(move || -> Result<()> {
                        for il in 0..cfg.n_layers {
                            let ctx = PhaseCtx {
                                k: kernels_g,
                                s: stream_g,
                                layer: &layers_g[il],
                                cfg,
                                il,
                                nqh_sh: nqh,
                                nkvh_sh: nkvh,
                                nff_sh: nff,
                            };
                            // attention -> own o-partial
                            let o = unsafe { &mut *o_cells[gi].get() };
                            ctx.attn_batched(b_n, b, o, pos_g, &kptr_g[il], &vptr_g[il])?;
                            stream_g.synchronize()?;
                            barrier.wait();
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            // post-attn norm + residual + FFN -> own down-partial
                            let o = unsafe { &mut *o_cells[gi].get() };
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(b_n, b, o, d)?;
                            stream_g.synchronize()?;
                            barrier.wait();
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                d_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            // post-ffn norm + residual (own GPU, no cross-GPU dependency)
                            let d = unsafe { &mut *d_cells[gi].get() };
                            kernels_g.rms_norm_inplace(d, &layers_g[il].post_ffn_norm, cfg.post_eps, m, hu)?;
                            kernels_g.add_assign(&mut b.x, d, len)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            for hdl in handles {
                hdl.join().map_err(|_| anyhow!("batched decode worker thread panicked"))??;
            }
            Ok(())
        })?;

        // --- head: output_norm (replicated), col-parallel LM head, per-sequence logits ---
        let mut full: Vec<Vec<f32>> = (0..b_n).map(|_| vec![0f32; c.vocab]).collect();
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut normed = s.alloc_zeros::<f32>(b_n * h)?;
            k.rms_norm(&mut normed, &bufs[gi].x, &self.output_norm[gi], c.eps, m, hu)?;
            let mut logits = s.alloc_zeros::<f32>(b_n * self.vocab_sh)?;
            k.gemm_q8_0(&mut logits, &self.output[gi], &normed, m, hu, self.vocab_sh as u32)?;
            if (c.logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, c.logit_scale, (b_n * self.vocab_sh) as u32)?;
            }
            if c.final_softcap > 0.0 {
                k.softcap(&mut logits, c.final_softcap, (b_n * self.vocab_sh) as u32)?;
            }
            s.synchronize()?;
            let part = s.clone_dtoh(&logits)?;
            // this gpu owns vocab slice [gi*vocab_sh, (gi+1)*vocab_sh) for every sequence row
            for (bi, fv) in full.iter_mut().enumerate() {
                fv[gi * self.vocab_sh..(gi + 1) * self.vocab_sh]
                    .copy_from_slice(&part[bi * self.vocab_sh..(bi + 1) * self.vocab_sh]);
            }
        }
        Ok(full)
    }

    /// Continuous-batching entry: pull each sequence's per-GPU KV caches, decode one token for all
    /// B sequences together at m=B, then reinsert the (one-token-longer) caches. One logit vector
    /// per input item, in order. Every item must be a single-token decode with logits requested.
    fn forward_batched(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let b_n = items.len();
        let mut seq_caches: Vec<Vec<KvCache>> = Vec::with_capacity(b_n);
        let mut positions: Vec<u32> = Vec::with_capacity(b_n);
        let mut tokens: Vec<u32> = Vec::with_capacity(b_n);
        for it in items {
            let pos0 = it.start_pos;
            let mut caches = match self.caches.remove(&it.seq) {
                Some(cc) => cc,
                None => self.alloc_caches((pos0 + 1).max(256))?,
            };
            if pos0 < caches[0].len {
                for cc in caches.iter_mut() {
                    cc.len = pos0;
                }
            } else if pos0 > caches[0].len {
                bail!("kv cache gap: pos0 {pos0} > len {} (prefix caching must be off)", caches[0].len);
            }
            self.ensure_cap(&mut caches, pos0 + 1)?;
            seq_caches.push(caches);
            positions.push(pos0 as u32);
            tokens.push(it.tokens[0]);
        }
        let out = self.step_batched(&mut seq_caches, &positions, &tokens)?;
        for (it, mut caches) in items.iter().zip(seq_caches) {
            let newlen = it.start_pos + 1;
            for cc in caches.iter_mut() {
                cc.len = newlen;
            }
            self.caches.insert(it.seq, caches);
        }
        Ok(out)
    }

    fn forward_cached(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut caches = match self.caches.remove(&seq) {
            Some(c) => c,
            None => self.alloc_caches((pos0 + new_tokens.len()).max(256))?,
        };
        let r = self.step(&mut caches, pos0, new_tokens, need_logits);
        self.caches.insert(seq, caches);
        r
    }

    #[allow(non_snake_case)]
    fn step_paged(&mut self, it: &tllm_core::engine::ForwardItem) -> Result<Option<Vec<f32>>> {
        let new_tokens = &it.tokens;
        if new_tokens.is_empty() {
            return Ok(None);
        }
        let pos0 = it.start_pos;
        let t_n = new_tokens.len();
        let btable = self.ensure_block_table(it.seq, pos0 + t_n, &it.block_table);
        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let (m, hu) = (t_n as u32, h as u32);
        let W = self.world;

        let embd = self.g.tensor("token_embd.weight")?;
        let embd_bytes = self.g.tensor_bytes(embd)?;
        let row_q8 = (h / 32) * 34;
        let mut x_host = vec![0f32; t_n * h];
        for (ti, &tok) in new_tokens.iter().enumerate() {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
            let d = dequant_q8_0_row(&embd_bytes[tok as usize * row_q8..(tok as usize + 1) * row_q8], h);
            x_host[ti * h..(ti + 1) * h].copy_from_slice(&d);
        }
        let (cos_h, sin_h) = rope_neox_tables_range(pos0, t_n, hd, c.rope_base, None);
        let slots = self.kv_pools.as_ref().unwrap()[0].build_slots(&btable, pos0, t_n)?;

        let qsz = t_n * self.nqh_sh * hd;
        let kvsz = t_n * self.nkvh_sh * hd;
        let ffsz = t_n * self.nff_sh;
        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut slots_devs = Vec::with_capacity(W);
        let mut btable_devs = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let mut xi = s.clone_htod(&x_host)?;
            self.tp.kernels[gi].rms_norm_inplace(&mut xi, &self.ones_hidden[gi], c.eps, m, hu)?;
            bufs.push(GpuBufs {
                x: xi,
                cos: s.clone_htod(&cos_h)?,
                sin: s.clone_htod(&sin_h)?,
                normed: s.alloc_zeros::<f32>(t_n * h)?,
                q: s.alloc_zeros::<f32>(qsz)?,
                kbuf: s.alloc_zeros::<f32>(kvsz)?,
                vbuf: s.alloc_zeros::<f32>(kvsz)?,
                attn: s.alloc_zeros::<f32>(qsz)?,
                gatev: s.alloc_zeros::<f32>(qsz)?,
                gatef: s.alloc_zeros::<f32>(ffsz)?,
                up: s.alloc_zeros::<f32>(ffsz)?,
                acc: s.alloc_zeros::<f32>(t_n * h)?,
                recv: s.alloc_zeros::<f32>(t_n * h)?,
            });
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            slots_devs.push(s.clone_htod(&slots)?);
            btable_devs.push(s.clone_htod(&btable)?);
        }

        let kv_pools = self.kv_pools.as_mut().unwrap();
        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let len = (t_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        std::thread::scope(|sc| -> Result<()> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .zip(kv_pools.iter_mut())
                .zip(slots_devs.iter())
                .zip(btable_devs.iter())
                .enumerate()
                .map(|(gi, (((b, kv_g), sl_g), bt_g))| {
                    let kernels_g = &self.tp.kernels[gi];
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let cfg = c;
                    let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
                    sc.spawn(move || -> Result<()> {
                        for il in 0..cfg.n_layers {
                            let ctx = PhaseCtx {
                                k: kernels_g,
                                s: stream_g,
                                layer: &layers_g[il],
                                cfg,
                                il,
                                nqh_sh: nqh,
                                nkvh_sh: nkvh,
                                nff_sh: nff,
                            };
                            let o = unsafe { &mut *o_cells[gi].get() };
                            ctx.attn_paged(pos0, t_n, b, o, kv_g, sl_g, bt_g)?;
                            stream_g.synchronize()?;
                            barrier.wait();
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            let o = unsafe { &mut *o_cells[gi].get() };
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(t_n, b, o, d)?;
                            stream_g.synchronize()?;
                            barrier.wait();
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                d_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            let d = unsafe { &mut *d_cells[gi].get() };
                            kernels_g.rms_norm_inplace(d, &layers_g[il].post_ffn_norm, cfg.post_eps, m, hu)?;
                            kernels_g.add_assign(&mut b.x, d, len)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            for hdl in handles {
                hdl.join().map_err(|_| anyhow!("paged decode worker panicked"))??;
            }
            Ok(())
        })?;

        if !it.need_logits {
            for gi in 0..W {
                self.tp.streams[gi].synchronize()?;
            }
            return Ok(None);
        }
        let last = t_n - 1;
        let mut full = vec![0f32; c.vocab];
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut normed = s.alloc_zeros::<f32>(t_n * h)?;
            k.rms_norm(&mut normed, &bufs[gi].x, &self.output_norm[gi], c.eps, m, hu)?;
            let mut logits = s.alloc_zeros::<f32>(t_n * self.vocab_sh)?;
            k.gemm_q8_0(&mut logits, &self.output[gi], &normed, m, hu, self.vocab_sh as u32)?;
            if (c.logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, c.logit_scale, (t_n * self.vocab_sh) as u32)?;
            }
            if c.final_softcap > 0.0 {
                k.softcap(&mut logits, c.final_softcap, (t_n * self.vocab_sh) as u32)?;
            }
            s.synchronize()?;
            let part = s.clone_dtoh(&logits)?;
            full[gi * self.vocab_sh..(gi + 1) * self.vocab_sh]
                .copy_from_slice(&part[last * self.vocab_sh..(last + 1) * self.vocab_sh]);
        }
        Ok(Some(full))
    }

    #[allow(non_snake_case)]
    fn forward_batched_paged(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let b_n = items.len();
        let mut btables = Vec::with_capacity(b_n);
        let mut positions = Vec::with_capacity(b_n);
        let mut seq_lens = Vec::with_capacity(b_n);
        let mut tokens = Vec::with_capacity(b_n);
        for it in items {
            let bt = self.ensure_block_table(it.seq, it.start_pos + 1, &it.block_table);
            btables.push(bt);
            positions.push(it.start_pos as u32);
            seq_lens.push((it.start_pos + 1) as u32);
            tokens.push(it.tokens[0]);
        }
        let max_blks = btables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        let mut flat_bt = vec![0u32; b_n * max_blks];
        let mut all_slots = Vec::with_capacity(b_n);
        {
            let p0 = &self.kv_pools.as_ref().unwrap()[0];
            for bi in 0..b_n {
                flat_bt[bi * max_blks..bi * max_blks + btables[bi].len()].copy_from_slice(&btables[bi]);
                all_slots.push(p0.build_slots(&btables[bi], items[bi].start_pos, 1)?[0]);
            }
        }

        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let (m, hu) = (b_n as u32, h as u32);
        let W = self.world;

        let embd = self.g.tensor("token_embd.weight")?;
        let embd_bytes = self.g.tensor_bytes(embd)?;
        let row_q8 = (h / 32) * 34;
        let mut x_host = vec![0f32; b_n * h];
        for (bi, &tok) in tokens.iter().enumerate() {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
            let d = dequant_q8_0_row(&embd_bytes[tok as usize * row_q8..(tok as usize + 1) * row_q8], h);
            x_host[bi * h..(bi + 1) * h].copy_from_slice(&d);
        }
        let (cos_h, sin_h) = rope_neox_tables_at(&positions, hd, c.rope_base, None);

        let qsz = b_n * self.nqh_sh * hd;
        let kvsz = b_n * self.nkvh_sh * hd;
        let ffsz = b_n * self.nff_sh;
        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut slots_devs = Vec::with_capacity(W);
        let mut bt_devs = Vec::with_capacity(W);
        let mut sl_devs = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let mut xi = s.clone_htod(&x_host)?;
            self.tp.kernels[gi].rms_norm_inplace(&mut xi, &self.ones_hidden[gi], c.eps, m, hu)?;
            bufs.push(GpuBufs {
                x: xi,
                cos: s.clone_htod(&cos_h)?,
                sin: s.clone_htod(&sin_h)?,
                normed: s.alloc_zeros::<f32>(b_n * h)?,
                q: s.alloc_zeros::<f32>(qsz)?,
                kbuf: s.alloc_zeros::<f32>(kvsz)?,
                vbuf: s.alloc_zeros::<f32>(kvsz)?,
                attn: s.alloc_zeros::<f32>(qsz)?,
                gatev: s.alloc_zeros::<f32>(qsz)?,
                gatef: s.alloc_zeros::<f32>(ffsz)?,
                up: s.alloc_zeros::<f32>(ffsz)?,
                acc: s.alloc_zeros::<f32>(b_n * h)?,
                recv: s.alloc_zeros::<f32>(b_n * h)?,
            });
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            slots_devs.push(s.clone_htod(&all_slots)?);
            bt_devs.push(s.clone_htod(&flat_bt)?);
            sl_devs.push(s.clone_htod(&seq_lens)?);
        }

        let kv_pools = self.kv_pools.as_mut().unwrap();
        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let len = (b_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        std::thread::scope(|sc| -> Result<()> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .zip(kv_pools.iter_mut())
                .zip(slots_devs.iter().zip(bt_devs.iter()).zip(sl_devs.iter()))
                .enumerate()
                .map(|(gi, ((b, kv_g), ((slots_g, bt_g), sl_g)))| {
                    let kernels_g = &self.tp.kernels[gi];
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let cfg = c;
                    let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
                    sc.spawn(move || -> Result<()> {
                        for il in 0..cfg.n_layers {
                            let ctx = PhaseCtx {
                                k: kernels_g,
                                s: stream_g,
                                layer: &layers_g[il],
                                cfg,
                                il,
                                nqh_sh: nqh,
                                nkvh_sh: nkvh,
                                nff_sh: nff,
                            };
                            let o = unsafe { &mut *o_cells[gi].get() };
                            ctx.attn_paged_batched(b_n, b, o, kv_g, slots_g, bt_g, sl_g, max_blks as u32)?;
                            stream_g.synchronize()?;
                            barrier.wait();
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            let o = unsafe { &mut *o_cells[gi].get() };
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(b_n, b, o, d)?;
                            stream_g.synchronize()?;
                            barrier.wait();
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                d_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            let d = unsafe { &mut *d_cells[gi].get() };
                            kernels_g.rms_norm_inplace(d, &layers_g[il].post_ffn_norm, cfg.post_eps, m, hu)?;
                            kernels_g.add_assign(&mut b.x, d, len)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            for hdl in handles {
                hdl.join().map_err(|_| anyhow!("batched paged decode worker panicked"))??;
            }
            Ok(())
        })?;

        let mut full: Vec<Vec<f32>> = (0..b_n).map(|_| vec![0f32; c.vocab]).collect();
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut normed = s.alloc_zeros::<f32>(b_n * h)?;
            k.rms_norm(&mut normed, &bufs[gi].x, &self.output_norm[gi], c.eps, m, hu)?;
            let mut logits = s.alloc_zeros::<f32>(b_n * self.vocab_sh)?;
            k.gemm_q8_0(&mut logits, &self.output[gi], &normed, m, hu, self.vocab_sh as u32)?;
            if (c.logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, c.logit_scale, (b_n * self.vocab_sh) as u32)?;
            }
            if c.final_softcap > 0.0 {
                k.softcap(&mut logits, c.final_softcap, (b_n * self.vocab_sh) as u32)?;
            }
            s.synchronize()?;
            let part = s.clone_dtoh(&logits)?;
            for (bi, fv) in full.iter_mut().enumerate() {
                fv[gi * self.vocab_sh..(gi + 1) * self.vocab_sh]
                    .copy_from_slice(&part[bi * self.vocab_sh..(bi + 1) * self.vocab_sh]);
            }
        }
        Ok(full)
    }
}

impl tllm_core::engine::Backend for MuseGlimmerTpBackend {
    fn info(&self) -> tllm_core::engine::BackendInfo {
        if let Some(pools) = &self.kv_pools {
            return tllm_core::engine::BackendInfo {
                num_kv_blocks: pools[0].num_blocks,
                block_size: pools[0].block_size,
                vocab: self.cfg.vocab,
                max_context: self.max_context,
            };
        }
        let block_size = 16;
        let num_kv_blocks = (self.max_context / block_size + 1) * 16;
        tllm_core::engine::BackendInfo {
            num_kv_blocks,
            block_size,
            vocab: self.cfg.vocab,
            max_context: self.max_context,
        }
    }

    fn forward(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let all_single_decode =
            items.len() > 1 && items.iter().all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits);
        if self.kv_pools.is_some() {
            if all_single_decode {
                return self.forward_batched_paged(items);
            }
            let mut out = Vec::new();
            for it in items {
                let logits = self.step_paged(it)?;
                if it.need_logits {
                    out.push(logits.expect("need_logits step must return logits"));
                }
            }
            return Ok(out);
        }
        if all_single_decode {
            return self.forward_batched(items);
        }
        let mut out = Vec::new();
        for it in items {
            let logits = self.forward_cached(it.seq, it.start_pos, &it.tokens, it.need_logits)?;
            if it.need_logits {
                out.push(logits.expect("need_logits step must return logits"));
            }
        }
        Ok(out)
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Muse Glimmer is a chat model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: tllm_core::kv::SeqId) {
        self.caches.remove(&seq);
        self.fallback_tables.remove(&seq);
    }
}
