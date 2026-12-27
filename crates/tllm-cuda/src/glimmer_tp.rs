//! Tensor-parallel Muse Glimmer forward (Megatron layout) across a `TpGroup`.
//!
//! Runs the 30B model split over `W` GPUs (`TP2` or `TP4` across 4×24 GB RTX A5000s). Per layer:
//! column-parallel QKV / attn_gate / ffn_gate / ffn_up (each GPU owns a slice of the output
//! heads/channels), row-parallel o-proj / ffn-down (each GPU owns a slice of the input), with
//! a pure-GPU `CUevent` P2P all-reduce after o-proj and after ffn-down so every GPU holds the full
//! hidden state with zero `cuStreamSynchronize` host stalls. Supports `PagedKvPool` (`FP8`/`BF16`/`F16`),
//! sub-chunked `m = 2048` Tensor-Core (`mma.sync`) prefill, hardware `dp4a` `m = 1` decode,
//! persistent zero-alloc `m = B` continuous-batching decode, single-pass `m = K + 1` speculative
//! draft verification, and parallel on-GPU `argmax` greedy selection.

use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use tllm_core::engine::StepLogits;
use tllm_gguf::Gguf;

use crate::glimmer::GlimmerConfig;
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{rope_neox_tables_at, rope_neox_tables_range, Kernels};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};
use crate::tp::{PinnedHostArena, TpEventBarrier, TpGroup};

const MAX_PREFILL_CHUNK: usize = 2048;
const MAX_DECODE_BATCH: usize = 64;
const MAX_DECODE_BLOCKS_PER_SEQ: usize = 65_536;

/// Per-GPU shard of one layer's weights (supports `Q8_0`, `BF16`, `F16`, `Q4_K`, `Q6_K`, `UD-*`, etc.).
struct LayerShard {
    attn_norm: CudaSlice<f32>, // replicated
    wq: QuantWeight,           // col-parallel [n_q_heads/W * hd, hidden]
    wk: QuantWeight,           // col-parallel [nkvh_sh * hd, hidden]
    wv: QuantWeight,
    wo: QuantWeight,        // row-parallel [hidden, n_q_heads/W * hd]
    q_norm: CudaSlice<f32>, // replicated [hd]
    k_norm: CudaSlice<f32>, // replicated [hd]
    attn_gate: QuantWeight, // col-parallel [n_q_heads/W * hd, hidden]
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: QuantWeight, // col-parallel [n_ff/W, hidden]
    ffn_up: QuantWeight,   // col-parallel [n_ff/W, hidden]
    ffn_down: QuantWeight, // row-parallel [hidden, n_ff/W]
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
    x: CudaSlice<f32>, // running hidden state (persists across layers)
    last_x: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    cos: CudaSlice<f32>, // rope tables (persist across layers)
    sin: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    x_act: CudaSlice<u8>,
    q: CudaSlice<f32>,
    kbuf: CudaSlice<f32>,
    vbuf: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    gatev: CudaSlice<f32>,
    gatef: CudaSlice<f32>,
    up: CudaSlice<f32>,
    acc: CudaSlice<f32>,  // all-reduce accumulator (own)
    recv: CudaSlice<f32>, // all-reduce peer-pull scratch (own)
    logits_1: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_ids: CudaSlice<u32>,
    argmax_vals: CudaSlice<f32>,
}

impl GpuBufs {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        s: &Arc<CudaStream>,
        cfg: &GlimmerConfig,
        nqh_sh: usize,
        nkvh_sh: usize,
        nff_sh: usize,
        vocab_sh: usize,
        rows: usize,
        logit_rows: usize,
    ) -> Result<Self> {
        let r = rows.max(1);
        let lr = logit_rows.max(1);
        let h = cfg.hidden;
        let hd = cfg.head_dim;
        let q_cols = nqh_sh * hd;
        let kv_cols = nkvh_sh * hd;
        let max_act_dim = h.max(q_cols).max(nff_sh);
        Ok(Self {
            x: s.alloc_zeros::<f32>(r * h)?,
            last_x: s.alloc_zeros::<f32>(h)?,
            ids: s.alloc_zeros::<u32>(r)?,
            cos: s.alloc_zeros::<f32>(r * (hd / 2).max(1))?,
            sin: s.alloc_zeros::<f32>(r * (hd / 2).max(1))?,
            normed: s.alloc_zeros::<f32>(r * h)?,
            x_act: s.alloc_zeros::<u8>(max_act_dim.div_ceil(32).max(1) * 40)?,
            q: s.alloc_zeros::<f32>(r * q_cols)?,
            kbuf: s.alloc_zeros::<f32>(r * kv_cols)?,
            vbuf: s.alloc_zeros::<f32>(r * kv_cols)?,
            attn: s.alloc_zeros::<f32>(r * q_cols)?,
            gatev: s.alloc_zeros::<f32>(r * q_cols)?,
            gatef: s.alloc_zeros::<f32>(r * nff_sh)?,
            up: s.alloc_zeros::<f32>(r * nff_sh)?,
            acc: s.alloc_zeros::<f32>(r * h)?,
            recv: s.alloc_zeros::<f32>(r * h)?,
            logits_1: s.alloc_zeros::<f32>(vocab_sh)?,
            logits: s.alloc_zeros::<f32>(lr * vocab_sh)?,
            argmax_ids: s.alloc_zeros::<u32>(r)?,
            argmax_vals: s.alloc_zeros::<f32>(r)?,
        })
    }
}

/// Persistent per-GPU workspace for `m <= MAX_DECODE_BATCH` (`64`), eliminating `cudaMalloc`
/// churn on single-user decode (`m = 1`), speculative verify (`m = K + 1`), and batch decode (`m = B`).
struct PagedDecodeBufs {
    b: GpuBufs,
    slots: CudaSlice<u32>,
    seq_lens: CudaSlice<u32>,
    btable_1: CudaSlice<u32>,
    pinned: PinnedHostArena,
    /// CUDA-graph replay of the single-sequence `t_n == 1` layer loop (`TLLM_TP_GRAPH=0` disables).
    cap: Option<DecodeGraph>,
    /// GPU 0 only, with a `DFlash` drafter attached: `[MAX_DECODE_BATCH, n_taps * hidden]` target-layer
    /// input hiddens of the step's rows (fixed address, so the decode graph writes it too).
    dflash_feats: Option<CudaSlice<f32>>,
}

/// Per-GPU capture state: a second `Kernels` bound to a capturable (non-legacy) stream, and the
/// instantiated graph of the whole layer loop (embed and LM head stay on the main stream). All
/// per-step inputs (`ids`/`x`, rope tables, slot, block table, `seq_lens`) live in fixed device
/// buffers, attention sizes its splits from the static block-table capacity, and the spin
/// all-reduce takes its ring position from a device counter, so one capture serves every step.
struct DecodeGraph {
    k: Kernels,
    s: Arc<CudaStream>,
    graph: Option<SendGraph>,
}

struct SendGraph(cudarc::driver::CudaGraph);
// SAFETY: the graph exec handle is only launched by the single worker thread that owns this GPU's
// `PagedDecodeBufs` at a time (moved into one scoped thread per step).
unsafe impl Send for SendGraph {}

fn tp_graph_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_TP_GRAPH").map(|v| v != "0").unwrap_or(true))
}

enum ShardHeadOut {
    None,
    Greedy(Vec<(u32, f32)>),
    Full(Vec<f32>),
}

/// A per-GPU all-reduce partial buffer shared across the worker threads.
struct SyncCell(std::cell::UnsafeCell<CudaSlice<f32>>);
// SAFETY: concurrent access is disjoint-by-index for writes and read-only otherwise, enforced
// by the host + CUevent barriers in `all_reduce_coop`; the underlying `CudaSlice` is itself `Sync`.
unsafe impl Sync for SyncCell {}
impl SyncCell {
    fn new(s: CudaSlice<f32>) -> Self {
        SyncCell(std::cell::UnsafeCell::new(s))
    }
    fn get(&self) -> *mut CudaSlice<f32> {
        self.0.get()
    }
}

/// Cooperative pure-GPU cross-stream all-reduce (sum) using [`TpEventBarrier`] (`cuEventRecord` +
/// `cuStreamWaitEvent`), eliminating all 208 `cuStreamSynchronize` host stalls per step!
#[allow(clippy::too_many_arguments)]
fn all_reduce_coop(
    g: usize,
    w: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    events: &TpEventBarrier,
    cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    len: u32,
    barrier: &std::sync::Barrier,
) -> Result<()> {
    if w <= 1 || len == 0 {
        return Ok(());
    }
    {
        let own = unsafe { &mut *cells[g].get() };
        let peer = |p: usize| -> &CudaSlice<f32> { unsafe { &*cells[p].get() } };
        if let Some(res) = events.all_reduce_seg(g, w, k, s, own, &peer, recv, len, barrier) {
            return res;
        }
        if let Some(res) = events.all_reduce_gpu_spin(g, w, k, own, len) {
            return res;
        }
        if let Some(res) = events.all_reduce_shm_coop(g, w, k, s, own, len, barrier) {
            return res;
        }
    }
    let n = len as usize;
    events.record_ready_stream(g, s)?;
    barrier.wait();
    events.wait_all_ready_stream(g, s)?;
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
    events.record_done_stream(g, s)?;
    barrier.wait();
    events.wait_all_done_stream(g, s)?;
    {
        let own = unsafe { &mut *cells[g].get() };
        s.memcpy_dtod(&acc.slice(0..n), &mut own.slice_mut(0..n))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_shard_lm_head(
    gi: usize,
    vocab_sh: usize,
    t_n: usize,
    lm_rows: u32,
    fast_greedy: bool,
    sync_if_no_logits: bool,
    need_logits: bool,
    cfg: &GlimmerConfig,
    k: &Kernels,
    s: &Arc<CudaStream>,
    out_norm: &CudaSlice<f32>,
    out_w: &QuantWeight,
    b: &mut GpuBufs,
) -> Result<ShardHeadOut> {
    if !need_logits {
        if sync_if_no_logits {
            s.synchronize()?;
        }
        return Ok(ShardHeadOut::None);
    }
    let h = cfg.hidden;
    let hu = h as u32;
    if lm_rows == 1 && t_n > 1 {
        s.memcpy_dtod(&b.x.slice((t_n - 1) * h..t_n * h), &mut b.last_x)?;
        k.rms_norm(&mut b.normed, &b.last_x, out_norm, cfg.eps, 1, hu)?;
    } else {
        k.rms_norm(&mut b.normed, &b.x, out_norm, cfg.eps, lm_rows, hu)?;
    }

    if lm_rows == 1 {
        let act = if h.is_multiple_of(32) {
            k.quantize_act_q8(&mut b.x_act, &b.normed, (h / 32) as u32)?;
            Some(&b.x_act)
        } else {
            None
        };
        out_w.matmul(k, &mut b.logits_1, &b.normed, act, 1)?;
        if (cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            k.scale(&mut b.logits_1, cfg.logit_scale, vocab_sh as u32)?;
        }
        if cfg.final_softcap > 0.0 {
            k.softcap(&mut b.logits_1, cfg.final_softcap, vocab_sh as u32)?;
        }
        if fast_greedy {
            k.argmax_rows(&mut b.argmax_ids, &b.logits_1, 1, vocab_sh as u32)?;
            s.synchronize()?;
            let id_local = s.clone_dtoh(&b.argmax_ids.slice(0..1))?[0];
            let idx = id_local as usize;
            s.memcpy_dtod(&b.logits_1.slice(idx..idx + 1), &mut b.argmax_vals.slice_mut(0..1))?;
            s.synchronize()?;
            let val = s.clone_dtoh(&b.argmax_vals.slice(0..1))?[0];
            return Ok(ShardHeadOut::Greedy(vec![((gi * vocab_sh) as u32 + id_local, val)]));
        }
        s.synchronize()?;
        return Ok(ShardHeadOut::Full(s.clone_dtoh(&b.logits_1)?));
    }

    out_w.matmul(k, &mut b.logits, &b.normed, None, lm_rows)?;
    let rows_u = lm_rows as usize;
    let total_lg = rows_u * vocab_sh;
    if (cfg.logit_scale - 1.0).abs() > f32::EPSILON {
        k.scale(&mut b.logits, cfg.logit_scale, total_lg as u32)?;
    }
    if cfg.final_softcap > 0.0 {
        k.softcap(&mut b.logits, cfg.final_softcap, total_lg as u32)?;
    }
    if fast_greedy {
        k.argmax_rows(&mut b.argmax_ids, &b.logits, lm_rows, vocab_sh as u32)?;
        s.synchronize()?;
        let ids_h = s.clone_dtoh(&b.argmax_ids.slice(0..rows_u))?;
        for (r, &id_loc) in ids_h.iter().enumerate() {
            let idx = r * vocab_sh + (id_loc as usize);
            s.memcpy_dtod(&b.logits.slice(idx..idx + 1), &mut b.argmax_vals.slice_mut(r..r + 1))?;
        }
        s.synchronize()?;
        let vals_h = s.clone_dtoh(&b.argmax_vals.slice(0..rows_u))?;
        let base_id = (gi * vocab_sh) as u32;
        let pairs = (0..rows_u).map(|r| (base_id + ids_h[r], vals_h[r])).collect();
        return Ok(ShardHeadOut::Greedy(pairs));
    }
    s.synchronize()?;
    Ok(ShardHeadOut::Full(s.clone_dtoh(&b.logits.slice(0..total_lg))?))
}

fn merge_shard_heads(
    shards: Vec<ShardHeadOut>,
    rows: usize,
    vocab: usize,
    vocab_sh: usize,
    fast_greedy: &[bool],
) -> Vec<StepLogits> {
    if shards.is_empty() || matches!(shards[0], ShardHeadOut::None) {
        return Vec::new();
    }
    if matches!(shards[0], ShardHeadOut::Greedy(_)) {
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for sh in &shards {
                if let ShardHeadOut::Greedy(pairs) = sh {
                    let (id, val) = pairs[r];
                    if val > best_val || (val == best_val && id < best_id) {
                        best_val = val;
                        best_id = id;
                    }
                }
            }
            out.push(StepLogits::GreedyToken(best_id));
        }
        return out;
    }
    let mut full: Vec<Vec<f32>> = (0..rows).map(|_| vec![0.0f32; vocab]).collect();
    for (gi, sh) in shards.into_iter().enumerate() {
        if let ShardHeadOut::Full(part) = sh {
            for (r, fv) in full.iter_mut().enumerate() {
                fv[gi * vocab_sh..(gi + 1) * vocab_sh].copy_from_slice(&part[r * vocab_sh..(r + 1) * vocab_sh]);
            }
        }
    }
    full.into_iter()
        .enumerate()
        .map(|(r, row)| {
            if fast_greedy.get(r).copied().unwrap_or(false) {
                let best = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                StepLogits::GreedyToken(best)
            } else {
                StepLogits::Full(row)
            }
        })
        .collect()
}

fn unpack_full_logits(steps: Vec<StepLogits>) -> Result<Vec<Vec<f32>>> {
    steps
        .into_iter()
        .map(|s| match s {
            StepLogits::Full(v) => Ok(v),
            StepLogits::GreedyToken(_) => bail!("unexpected GreedyToken when full logits were requested"),
        })
        .collect()
}

/// Borrow-bundle of one GPU's immutable resources, built per layer and moved into that GPU's
/// worker thread. Every field is `Sync`, so the bundle is `Send`.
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
    fn project_qkv_and_rope(&self, t_n: usize, b: &mut GpuBufs) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let (m, hu) = (t_n as u32, c.hidden as u32);
        let (k, lw) = (self.k, self.layer);
        k.rms_norm(&mut b.normed, &b.x, &lw.attn_norm, c.eps, m, hu)?;
        if m == 1 && c.hidden.is_multiple_of(32) {
            k.quantize_act_q8(&mut b.x_act, &b.normed, (c.hidden / 32) as u32)?;
            lw.wq.matmul(k, &mut b.q, &b.normed, Some(&b.x_act), 1)?;
            lw.wk.matmul(k, &mut b.kbuf, &b.normed, Some(&b.x_act), 1)?;
            lw.wv.matmul(k, &mut b.vbuf, &b.normed, Some(&b.x_act), 1)?;
            lw.attn_gate.matmul(k, &mut b.gatev, &b.normed, Some(&b.x_act), 1)?;
        } else {
            lw.wq.matmul(k, &mut b.q, &b.normed, None, m)?;
            lw.wk.matmul(k, &mut b.kbuf, &b.normed, None, m)?;
            lw.wv.matmul(k, &mut b.vbuf, &b.normed, None, m)?;
            lw.attn_gate.matmul(k, &mut b.gatev, &b.normed, None, m)?;
        }
        k.rms_norm_inplace(&mut b.q, &lw.q_norm, c.eps, (t_n * self.nqh_sh) as u32, hd as u32)?;
        k.rms_norm_inplace(&mut b.kbuf, &lw.k_norm, c.eps, (t_n * self.nkvh_sh) as u32, hd as u32)?;
        // Muse-Glimmer uses iRoPE (`layer_rope_theta = 0` / NoPE on global `!is_swa` layers,
        // NORM interleaved RoPE on sliding-window `is_swa` layers).
        if c.is_swa[self.il] {
            k.rope(&mut b.q, &b.cos, &b.sin, m, self.nqh_sh as u32, hd as u32)?;
            k.rope(&mut b.kbuf, &b.cos, &b.sin, m, self.nkvh_sh as u32, hd as u32)?;
        }
        Ok(())
    }

    fn finish_attn_out(&self, t_n: usize, b: &mut GpuBufs, o_part: &mut CudaSlice<f32>) -> Result<()> {
        let q_cols = self.nqh_sh * self.cfg.head_dim;
        let m = t_n as u32;
        let qsz = (t_n * q_cols) as u32;
        let (k, lw) = (self.k, self.layer);
        k.sigmoid_inplace(&mut b.gatev, qsz)?;
        k.mul_assign(&mut b.attn, &b.gatev, qsz)?;
        if m == 1 && q_cols.is_multiple_of(32) {
            k.quantize_act_q8(&mut b.x_act, &b.attn, (q_cols / 32) as u32)?;
            lw.wo.matmul(k, o_part, &b.attn, Some(&b.x_act), 1)?;
        } else {
            lw.wo.matmul(k, o_part, &b.attn, None, m)?;
        }
        Ok(())
    }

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
        let m = t_n as u32;
        let per = self.nkvh_sh * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, s, il) = (self.k, self.s, self.il);
        self.project_qkv_and_rope(t_n, b)?;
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
        self.finish_attn_out(t_n, b, o_part)
    }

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
        let m = b_n as u32;
        let per = self.nkvh_sh * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let k = self.k;
        self.project_qkv_and_rope(b_n, b)?;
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
        self.finish_attn_out(b_n, b, o_part)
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
        seq_lens_dev: Option<&CudaSlice<u32>>,
        max_blks: u32,
        graph: bool,
    ) -> Result<()> {
        let c = self.cfg;
        let hd = c.head_dim;
        let m = t_n as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, il) = (self.k, self.il);
        self.project_qkv_and_rope(t_n, b)?;
        kv_pool.write_layer(k, il, &b.kbuf, &b.vbuf, slots_dev, m)?;
        if let (1, Some(sl_dev), true) = (t_n, seq_lens_dev, graph) {
            // `max_blks` is the static block-table capacity; lengths come from `sl_dev` at replay.
            k.paged_attn_decode_graph(
                &mut b.attn,
                &b.q,
                &kv_pool.k_pools[il],
                &kv_pool.v_pools[il],
                btable_dev,
                sl_dev,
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
        } else if let Some(sl_dev) = seq_lens_dev {
            // `t_n == 1` decode, or a short verify step with one query row per token (see
            // `verify_decode` in `step_paged_slice`): `btable_dev` holds `t_n` copies of the table.
            k.paged_attn_decode(
                &mut b.attn,
                &b.q,
                &kv_pool.k_pools[il],
                &kv_pool.v_pools[il],
                btable_dev,
                sl_dev,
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
        } else {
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
        }
        self.finish_attn_out(t_n, b, o_part)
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
        let m = b_n as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.is_swa[self.il] { c.sliding_window } else { 0 };
        let (k, il) = (self.k, self.il);
        self.project_qkv_and_rope(b_n, b)?;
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
        self.finish_attn_out(b_n, b, o_part)
    }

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
        if (1..=8).contains(&m)
            && h.is_multiple_of(32)
            && matches!(lw.ffn_gate.ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4)
            && matches!(lw.ffn_up.ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4)
        {
            k.ffn_gate_up_dp4a_b8(
                &mut b.gatef,
                &lw.ffn_gate.bytes,
                lw.ffn_gate.ty,
                &lw.ffn_up.bytes,
                lw.ffn_up.ty,
                &b.normed,
                None,
                m,
                hu,
                self.nff_sh as u32,
                0,
            )?;
        } else {
            lw.ffn_gate.matmul(k, &mut b.gatef, &b.normed, None, m)?;
            lw.ffn_up.matmul(k, &mut b.up, &b.normed, None, m)?;
            k.silu_inplace(&mut b.gatef, ffsz)?;
            k.mul_assign(&mut b.gatef, &b.up, ffsz)?;
        }
        if m == 1 && self.nff_sh.is_multiple_of(32) {
            k.quantize_act_q8(&mut b.x_act, &b.gatef, (self.nff_sh / 32) as u32)?;
            lw.ffn_down.matmul(k, down_part, &b.gatef, Some(&b.x_act), 1)?;
        } else {
            lw.ffn_down.matmul(k, down_part, &b.gatef, None, m)?;
        }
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
    token_embd: Vec<QuantWeight>,     // replicated per GPU for zero-CPU GPU embed_gather
    layers: Vec<Vec<LayerShard>>,     // [gpu][layer]
    output_norm: Vec<CudaSlice<f32>>, // replicated per GPU
    output: Vec<QuantWeight>,         // col-parallel LM head [vocab/W, hidden]
    ones_hidden: Vec<CudaSlice<f32>>,
    decode_bufs: Vec<PagedDecodeBufs>,
    decode_o_cells: Vec<SyncCell>,
    decode_d_cells: Vec<SyncCell>,
    max_context: usize,
    caches: std::collections::HashMap<tllm_core::kv::SeqId, Vec<KvCache>>, // per gpu
    kv_pools: Option<Vec<PagedKvPool>>,
    fallback_tables: std::collections::HashMap<tllm_core::kv::SeqId, Vec<u32>>,
    next_fallback_block: u32,
    dflash: Option<DflashTp>,
}

/// `DFlash2` speculative drafter state for the TP backend (drafter + context caches on GPU 0).
struct DflashTp {
    draft: crate::dflash::Dflash2Draft,
    /// `taps[j]` = feature slots filled from the input of layer `j` (`j == n_layers`: final hidden).
    taps: Vec<Vec<usize>>,
    feat_width: usize,
    head: DflashHeadBufs,
    stats: DflashStats,
}

/// Per-GPU scratch for the drafter's LM-head top-k: each `vocab_sh` logits row is split into
/// `split` chunks (more CTAs for the row top-k), whose per-chunk top-k merge on the host.
struct DflashHeadBufs {
    split: usize,
    lens: Vec<CudaSlice<u32>>,
    idx: Vec<CudaSlice<u32>>,
    flat: Vec<CudaSlice<u32>>,
    vals: Vec<CudaSlice<f32>>,
}

#[derive(Default)]
struct DflashStats {
    every: u64,
    drafts: u64,
    proposed: u64,
    scored: u64,
    accepted: u64,
    draft_ms: f64,
    verifies: u64,
    verify_rows: u64,
    verify_ms: f64,
    /// Last draft per sequence: `(tokens.len() at draft time, drafted tokens)`.
    last: std::collections::HashMap<tllm_core::kv::SeqId, (usize, Vec<u32>)>,
}

impl DflashStats {
    fn score(&mut self, seq: tllm_core::kv::SeqId, tokens: &[u32]) {
        if let Some((at, d)) = self.last.remove(&seq) {
            if tokens.len() > at {
                let acc = d.iter().zip(&tokens[at..]).take_while(|(a, b)| a == b).count();
                self.scored += d.len() as u64;
                self.accepted += acc as u64;
            }
        }
    }

    fn maybe_log(&self) {
        if self.every == 0 || self.drafts == 0 || !self.drafts.is_multiple_of(self.every) {
            return;
        }
        let d = self.drafts as f64;
        let v = self.verifies.max(1) as f64;
        tracing::info!(
            "dflash: drafts {} proposed/draft {:.2} accepted/draft {:.2} (accept rate {:.1}%) draft {:.2} ms, verify {:.2} ms (avg {:.1} rows)",
            self.drafts,
            self.proposed as f64 / d,
            self.accepted as f64 / self.scored.max(1) as f64 * (self.proposed as f64 / d),
            100.0 * self.accepted as f64 / self.scored.max(1) as f64,
            self.draft_ms / d,
            self.verify_ms / v,
            self.verify_rows as f64 / v
        );
    }
}

/// Sampled per-phase timing of the single-token TP decode step on GPU 0: one step in every
/// `TLLM_STEP_PROFILE` (synchronizes GPU 0's stream at phase boundaries on that step only).
/// Sections: 0 embed+uploads (incl. worker start), 1 qkv+attn+o, 2 attn all-reduce, 3 FFN,
/// 4 FFN all-reduce+norm, 5 LM head.
struct TpProf {
    on: bool,
    t: std::time::Instant,
    acc: [f64; 6],
    t_n: usize,
}

static TP_PROF_STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl TpProf {
    fn sample(lead: bool, s: &Arc<CudaStream>) -> Self {
        let every: u64 = std::env::var("TLLM_STEP_PROFILE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let on =
            lead && every > 0 && TP_PROF_STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(every);
        if on {
            let _ = s.synchronize();
        }
        Self { on, t: std::time::Instant::now(), acc: [0.0; 6], t_n: 1 }
    }
    /// Prefill chunks (`t_n >= 256`) are all timed when `TLLM_STEP_PROFILE` is set: the per-layer
    /// syncs are negligible next to a multi-hundred-ms chunk.
    fn prefill(lead: bool, t_n: usize, s: &Arc<CudaStream>) -> Self {
        let on = lead && t_n >= 256 && std::env::var("TLLM_STEP_PROFILE").is_ok_and(|v| v != "0" && !v.is_empty());
        if on {
            let _ = s.synchronize();
        }
        Self { on, t: std::time::Instant::now(), acc: [0.0; 6], t_n }
    }
    fn mark(&mut self, s: &Arc<CudaStream>, sec: usize) {
        if self.on {
            let _ = s.synchronize();
            self.acc[sec] += self.t.elapsed().as_secs_f64() * 1e3;
            self.t = std::time::Instant::now();
        }
    }
    fn finish(&self) {
        if self.on {
            let a = self.acc;
            tracing::info!(
                "glimmer-tp-prof t_n={} ms: embed {:.2} attn {:.2} attn-ar {:.2} ffn {:.2} ffn-ar {:.2} head {:.2} total {:.2}",
                self.t_n,
                a[0],
                a[1],
                a[2],
                a[3],
                a[4],
                a[5],
                a.iter().sum::<f64>()
            );
        }
    }
}

/// Target LM head over the drafter's block rows on every TP rank (vocab-sharded), returning the
/// global top-`top_k` `(token, logit)` per row. `normed` lives on GPU 0's stream.
#[allow(clippy::too_many_arguments)]
fn dflash_head(
    tp: &TpGroup,
    decode_bufs: &mut [PagedDecodeBufs],
    output: &[QuantWeight],
    hb: &mut DflashHeadBufs,
    vs: usize,
    h: usize,
    normed: &CudaSlice<f32>,
    rows: usize,
    top_k: usize,
) -> Result<Vec<Vec<(u32, f32)>>> {
    let world = output.len();
    let host_rows = if world > 1 { Some(tp.streams[0].clone_dtoh(&normed.slice(0..rows * h))?) } else { None };
    for gi in 0..world {
        let (k, s) = (&tp.kernels[gi], &tp.streams[gi]);
        let b = &mut decode_bufs[gi].b;
        if gi > 0 {
            s.memcpy_htod(host_rows.as_ref().expect("world > 1"), &mut b.normed.slice_mut(0..rows * h))?;
        }
        let x = if gi == 0 { normed } else { &b.normed };
        output[gi].matmul(k, &mut b.logits, x, None, rows as u32)?;
        k.dsa_topk_select_rows(
            &mut hb.idx[gi],
            &b.logits,
            (rows * hb.split) as u32,
            (vs / hb.split) as u32,
            0,
            top_k as u32,
            top_k as u32,
            0,
            Some(&hb.lens[gi]),
        )?;
    }
    let mut cand: Vec<Vec<(u32, f32)>> = vec![Vec::with_capacity(top_k * world * hb.split); rows];
    for gi in 0..world {
        let (k, s) = (&tp.kernels[gi], &tp.streams[gi]);
        let (split, chunk) = (hb.split, vs / hb.split);
        let n = rows * split * top_k;
        let idx = s.clone_dtoh(&hb.idx[gi].slice(0..n))?;
        // Chunk row `cr = r * split + c` starts at flat logit `cr * chunk` (rows are contiguous).
        let flat: Vec<u32> = idx.iter().enumerate().map(|(i, &t)| ((i / top_k) * chunk) as u32 + t).collect();
        s.memcpy_htod(&flat, &mut hb.flat[gi].slice_mut(0..n))?;
        k.embed_gather(&mut hb.vals[gi], &decode_bufs[gi].b.logits, &hb.flat[gi], 1, n as u32)?;
        let vals = s.clone_dtoh(&hb.vals[gi].slice(0..n))?;
        for i in 0..n {
            let cr = i / top_k;
            let tok = gi * vs + (cr % split) * chunk + idx[i] as usize;
            cand[cr / split].push((tok as u32, vals[i]));
        }
    }
    for row in &mut cand {
        row.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        row.truncate(top_k);
    }
    Ok(cand)
}

fn dev_addr(s: &CudaStream, sl: &CudaSlice<f32>) -> u64 {
    let (p, _g) = sl.device_ptr(s);
    p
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

        let f32_rep = |name: &str| -> Result<Vec<CudaSlice<f32>>> {
            let v = load_f32_vec(&g, &tp.streams[0], name)?.1;
            (0..world).map(|gi| Ok(tp.streams[gi].clone_htod(&v)?)).collect()
        };

        let embd_host = QuantWeight::prepare_2d_host(&g, "token_embd.weight", IsqMode::None)?;
        let mut token_embd = Vec::with_capacity(world);
        for gi in 0..world {
            token_embd.push(embd_host.upload(&tp.streams[gi])?);
        }

        let q_rows = nqh_sh * hd;
        let kv_rows = nkvh_sh * hd;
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
                let s = &tp.streams[gi];
                let q_start = gi * q_rows;
                let kv_start = (gi * cfg.n_kv_heads / world) * hd;
                let ff_start = gi * nff_sh;
                lv.push(LayerShard {
                    attn_norm: an[gi].clone(),
                    wq: QuantWeight::load_2d_col_shard(
                        &g,
                        s,
                        &format!("{p}.attn_q.weight"),
                        IsqMode::None,
                        q_start,
                        q_rows,
                    )?,
                    wk: QuantWeight::load_2d_col_shard(
                        &g,
                        s,
                        &format!("{p}.attn_k.weight"),
                        IsqMode::None,
                        kv_start,
                        kv_rows,
                    )?,
                    wv: QuantWeight::load_2d_col_shard(
                        &g,
                        s,
                        &format!("{p}.attn_v.weight"),
                        IsqMode::None,
                        kv_start,
                        kv_rows,
                    )?,
                    wo: QuantWeight::load_2d_row_shard(
                        &g,
                        s,
                        &format!("{p}.attn_output.weight"),
                        IsqMode::None,
                        q_start,
                        q_rows,
                    )?,
                    q_norm: qn[gi].clone(),
                    k_norm: kn[gi].clone(),
                    attn_gate: QuantWeight::load_2d_col_shard(
                        &g,
                        s,
                        &format!("{p}.attn_gate.weight"),
                        IsqMode::None,
                        q_start,
                        q_rows,
                    )?,
                    post_attn_norm: pan[gi].clone(),
                    ffn_norm: fn_[gi].clone(),
                    ffn_gate: QuantWeight::load_2d_col_shard(
                        &g,
                        s,
                        &format!("{p}.ffn_gate.weight"),
                        IsqMode::None,
                        ff_start,
                        nff_sh,
                    )?,
                    ffn_up: QuantWeight::load_2d_col_shard(
                        &g,
                        s,
                        &format!("{p}.ffn_up.weight"),
                        IsqMode::None,
                        ff_start,
                        nff_sh,
                    )?,
                    ffn_down: QuantWeight::load_2d_row_shard(
                        &g,
                        s,
                        &format!("{p}.ffn_down.weight"),
                        IsqMode::None,
                        ff_start,
                        nff_sh,
                    )?,
                    post_ffn_norm: pfn[gi].clone(),
                });
            }
        }
        let output_norm = f32_rep("output_norm.weight")?;
        let lm_name = if g.has_tensor("output.weight") { "output.weight" } else { "token_embd.weight" };
        let output: Vec<QuantWeight> = (0..world)
            .map(|gi| {
                QuantWeight::load_2d_col_shard(&g, &tp.streams[gi], lm_name, IsqMode::None, gi * vocab_sh, vocab_sh)
            })
            .collect::<Result<_>>()?;
        let ones_hidden: Vec<CudaSlice<f32>> =
            (0..world).map(|gi| Ok(tp.streams[gi].clone_htod(&vec![1f32; cfg.hidden])?)).collect::<Result<_>>()?;
        let max_context = g.arch_key("context_length").and_then(|v| v.as_u64()).unwrap_or(8192) as usize;

        let mut decode_bufs = Vec::with_capacity(world);
        let mut decode_o_cells = Vec::with_capacity(world);
        let mut decode_d_cells = Vec::with_capacity(world);
        for gi in 0..world {
            let s = &tp.streams[gi];
            decode_bufs.push(PagedDecodeBufs {
                b: GpuBufs::allocate(s, &cfg, nqh_sh, nkvh_sh, nff_sh, vocab_sh, MAX_DECODE_BATCH, MAX_DECODE_BATCH)?,
                slots: s.alloc_zeros::<u32>(MAX_DECODE_BATCH)?,
                seq_lens: s.alloc_zeros::<u32>(MAX_DECODE_BATCH)?,
                btable_1: s.alloc_zeros::<u32>(MAX_DECODE_BLOCKS_PER_SEQ)?,
                pinned: PinnedHostArena::new(&tp.ctxs[gi]),
                dflash_feats: None,
                cap: if tp_graph_enabled() && (world == 1 || tp.events.has_shm()) {
                    let cs = tp.ctxs[gi].new_stream()?;
                    let mut ck = Kernels::load(&tp.ctxs[gi])?;
                    ck.set_stream(cs.clone());
                    Some(DecodeGraph { k: ck, s: cs, graph: None })
                } else {
                    None
                },
            });
            decode_o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(MAX_DECODE_BATCH * cfg.hidden)?));
            decode_d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(MAX_DECODE_BATCH * cfg.hidden)?));
        }

        Ok(MuseGlimmerTpBackend {
            cfg,
            tp,
            world,
            nqh_sh,
            nkvh_sh,
            nff_sh,
            vocab_sh,
            token_embd,
            layers,
            output_norm,
            output,
            ones_hidden,
            decode_bufs,
            decode_o_cells,
            decode_d_cells,
            max_context,
            caches: std::collections::HashMap::new(),
            kv_pools: None,
            fallback_tables: std::collections::HashMap::new(),
            next_fallback_block: 0,
            dflash: None,
        })
    }

    /// Attach a companion `dflash-*.gguf` `DFlash2` drafter on GPU 0. Call BEFORE
    /// [`Self::enable_paged_kv`] so the KV pool is sized around the drafter's weights.
    pub fn attach_dflash(&mut self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let mut draft = crate::dflash::Dflash2Draft::load(path, &self.tp.ctxs[0], self.tp.streams[0].clone())?;
        let nl = self.cfg.n_layers;
        let dc = draft.config().clone();
        if dc.hidden != self.cfg.hidden {
            bail!("dflash hidden {} != target hidden {}", dc.hidden, self.cfg.hidden);
        }
        // `TLLM_DFLASH_TARGET_LAYERS=a,b,..` overrides the taps (layer-cut test targets); otherwise
        // taps beyond the target depth are clamped to the final hidden state.
        let mut tl = dc.target_layers.clone();
        if let Ok(v) = std::env::var("TLLM_DFLASH_TARGET_LAYERS") {
            let o: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if o.len() == tl.len() {
                tl = o;
            } else {
                bail!("TLLM_DFLASH_TARGET_LAYERS needs {} entries, got {v:?}", tl.len());
            }
        }
        if tl.iter().any(|&t| t > nl) {
            tracing::warn!(
                "dflash target_layers {tl:?} exceed the target's {nl} layers; clamping (drafts will be poor)"
            );
            tl.iter_mut().for_each(|t| *t = (*t).min(nl));
        }
        draft.set_target_layers(tl.clone());
        let mut taps = vec![Vec::new(); nl + 1];
        for (slot, &t) in tl.iter().enumerate() {
            taps[t].push(slot);
        }
        let feat_width = draft.feat_width();
        let s0 = &self.tp.streams[0];
        self.decode_bufs[0].dflash_feats = Some(s0.alloc_zeros::<f32>(MAX_DECODE_BATCH * feat_width)?);
        for db in &mut self.decode_bufs {
            if let Some(cap) = db.cap.as_mut() {
                cap.graph = None;
            }
        }
        let blk = dc.block_size;
        let top_k = dc.selector_top_k;
        // Largest chunk count <= 64 dividing the shard vocab with chunks of >= 4 * top_k logits.
        let split = (1..=64usize)
            .rev()
            .find(|&d| self.vocab_sh.is_multiple_of(d) && self.vocab_sh / d >= 4 * top_k)
            .unwrap_or(1);
        let chunk = self.vocab_sh / split;
        let mut head_lens = Vec::with_capacity(self.world);
        let mut head_idx = Vec::with_capacity(self.world);
        let mut head_flat = Vec::with_capacity(self.world);
        let mut head_vals = Vec::with_capacity(self.world);
        for s in &self.tp.streams {
            head_lens.push(s.clone_htod(&vec![chunk as u32; blk * split])?);
            head_idx.push(s.alloc_zeros::<u32>(blk * split * top_k)?);
            head_flat.push(s.alloc_zeros::<u32>(blk * split * top_k)?);
            head_vals.push(s.alloc_zeros::<f32>(blk * split * top_k)?);
        }
        let every = std::env::var("TLLM_DFLASH_STATS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        tracing::info!(
            "DFlash2 drafter on GPU 0: {} blocks, block_size {blk}, taps (layer inputs) {tl:?}, selector top-{top_k}",
            dc.n_blocks
        );
        self.dflash = Some(DflashTp {
            draft,
            taps,
            feat_width,
            head: DflashHeadBufs { split, lens: head_lens, idx: head_idx, flat: head_flat, vals: head_vals },
            stats: DflashStats { every, ..Default::default() },
        });
        Ok(())
    }

    fn note_verify(&mut self, rows: usize, t0: std::time::Instant) {
        if let Some(df) = self.dflash.as_mut() {
            df.stats.verifies += 1;
            df.stats.verify_rows += rows as u64;
            df.stats.verify_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
    }

    /// Copy the `t_n` rows of `x` (the input of layer `j`) into the feature slots tapped there.
    fn dflash_capture(
        k: &Kernels,
        taps: Option<&[Vec<usize>]>,
        j: usize,
        feats: Option<&mut CudaSlice<f32>>,
        x: &CudaSlice<f32>,
        t_n: usize,
        h: usize,
    ) -> Result<()> {
        let (Some(taps), Some(feats)) = (taps, feats) else {
            return Ok(());
        };
        let fw = taps.iter().map(Vec::len).sum::<usize>() * h;
        for &slot in &taps[j] {
            k.strided_copy_rows(feats, x, t_n as u32, h as u32, h as u32, 0, fw as u32, (slot * h) as u32)?;
        }
        Ok(())
    }

    /// Upgrade TP Glimmer to `PagedKvPool` (`F16`, `BF16`, or `FP8_E4M3`) sized directly from live
    /// post-weight GPU VRAM so 4×24 GB RTX A5000s fit full `1,048,576` (`>66,000` blocks) context!
    pub fn enable_paged_kv(
        &mut self,
        cc: tllm_core::gpu::ComputeCap,
        kv_cache_dtype: &str,
        kv_block_size: usize,
        max_context: usize,
        _kv_bytes_budget: u64,
    ) -> Result<()> {
        let kv_dtype = KvDtype::resolve(kv_cache_dtype, cc)?;
        let block_size = kv_block_size.max(16);
        let per = self.nkvh_sh * self.cfg.head_dim;
        let kv_dims = vec![per; self.cfg.n_layers];
        let bytes_per_block_per_gpu = self.cfg.n_layers * 2 * block_size * per * kv_dtype.bytes_per_elem();

        // Prefill is sub-chunked to `MAX_PREFILL_CHUNK = 2048` (~400 MiB transient per GPU) and
        // decode uses pre-allocated `decode_bufs`, so 1.35 GiB headroom leaves ~14.4 GiB/GPU for
        // `PagedKvPool` (~71,000 blocks = ~1.13M tokens > 1,048,576 on 4×24 GB A5000s!).
        let min_free = self
            .tp
            .ctxs
            .iter()
            .filter_map(|ctx| ctx.mem_get_info().ok().map(|(f, _)| f as u64))
            .min()
            .unwrap_or(4 << 30);
        let budget_per_gpu = min_free.saturating_sub(1382 << 20);
        let num_blocks = ((budget_per_gpu as usize) / bytes_per_block_per_gpu.max(1)).clamp(64, 524_288);
        // `TLLM_KV_BLOCKS` caps the pool (test hook: forces KV-full preemption on small runs).
        let num_blocks = std::env::var("TLLM_KV_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(num_blocks, |cap| num_blocks.min(cap.max(64)));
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
        for db in &mut self.decode_bufs {
            if let Some(cap) = db.cap.as_mut() {
                cap.graph = None;
            }
        }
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

    #[allow(clippy::too_many_arguments)]
    fn embed_tokens_on_gpu(
        k: &Kernels,
        s: &Arc<CudaStream>,
        pinned: Option<&mut PinnedHostArena>,
        embd: &QuantWeight,
        ones_hidden: &CudaSlice<f32>,
        cfg: &GlimmerConfig,
        tokens: &[u32],
        ids_buf: &mut CudaSlice<u32>,
        x_buf: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let t_n = tokens.len();
        for &tok in tokens {
            if tok as usize >= cfg.vocab {
                bail!("token {tok} >= vocab {}", cfg.vocab);
            }
        }
        if let Some(pa) = pinned {
            pa.upload_async(s, tokens, &mut ids_buf.slice_mut(0..t_n))?;
        } else {
            s.memcpy_htod(tokens, &mut ids_buf.slice_mut(0..t_n))?;
        }
        k.embed_gather_gguf(x_buf, &embd.bytes, ids_buf, cfg.hidden as u32, t_n as u32, embd.ty)?;
        k.rms_norm_inplace(x_buf, ones_hidden, cfg.eps, t_n as u32, cfg.hidden as u32)?;
        Ok(())
    }

    pub fn prefill_last_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut caches = self.alloc_caches(tokens.len().max(16))?;
        let mut r = None;
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + MAX_PREFILL_CHUNK).min(tokens.len());
            let is_last = end == tokens.len();
            r = self.step(&mut caches, off, &tokens[off..end], is_last)?;
            off = end;
        }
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

        let (cos_h, sin_h) = rope_neox_tables_range(pos0, t_n, hd, c.rope_base, None);
        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut b = GpuBufs::allocate(s, c, self.nqh_sh, self.nkvh_sh, self.nff_sh, self.vocab_sh, t_n, 1)?;
            Self::embed_tokens_on_gpu(
                k,
                s,
                None,
                &self.token_embd[gi],
                &self.ones_hidden[gi],
                c,
                new_tokens,
                &mut b.ids,
                &mut b.x,
            )?;
            s.memcpy_htod(&cos_h, &mut b.cos.slice_mut(0..cos_h.len()))?;
            s.memcpy_htod(&sin_h, &mut b.sin.slice_mut(0..sin_h.len()))?;
            bufs.push(b);
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
        }

        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let events = &*self.tp.events;
        let len = (t_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let vocab_sh = self.vocab_sh;
        let shards = std::thread::scope(|sc| -> Result<Vec<ShardHeadOut>> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .zip(caches.iter_mut())
                .enumerate()
                .map(|(gi, (b, cache))| {
                    let kernels_g = &self.tp.kernels[gi];
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let out_norm_g = &self.output_norm[gi];
                    let out_w_g = &self.output[gi];
                    let cfg = c;
                    let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
                    sc.spawn(move || -> Result<ShardHeadOut> {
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
                            ctx.attn(pos0, t_n, b, o, cache)?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            let o = unsafe { &mut *o_cells[gi].get() };
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(t_n, b, o, d)?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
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
                        run_shard_lm_head(
                            gi,
                            vocab_sh,
                            t_n,
                            1,
                            false,
                            true,
                            need_logits,
                            cfg,
                            kernels_g,
                            stream_g,
                            out_norm_g,
                            out_w_g,
                            b,
                        )
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(W);
            for hdl in handles {
                out.push(hdl.join().map_err(|_| anyhow!("decode worker thread panicked"))??);
            }
            Ok(out)
        })?;

        for cc in caches.iter_mut() {
            cc.len = total;
        }
        if !need_logits {
            return Ok(None);
        }
        let mut merged = merge_shard_heads(shards, 1, c.vocab, vocab_sh, &[false]);
        match merged.pop() {
            Some(StepLogits::Full(v)) => Ok(Some(v)),
            _ => bail!("expected full logits from step"),
        }
    }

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
        let (cos_h, sin_h) = rope_neox_tables_at(positions, hd, c.rope_base, None);

        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut kptr_dev: Vec<Vec<CudaSlice<u64>>> = Vec::with_capacity(W);
        let mut vptr_dev: Vec<Vec<CudaSlice<u64>>> = Vec::with_capacity(W);
        let mut pos_dev: Vec<CudaSlice<u32>> = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut b = GpuBufs::allocate(s, c, self.nqh_sh, self.nkvh_sh, self.nff_sh, self.vocab_sh, b_n, b_n)?;
            Self::embed_tokens_on_gpu(
                k,
                s,
                None,
                &self.token_embd[gi],
                &self.ones_hidden[gi],
                c,
                tokens,
                &mut b.ids,
                &mut b.x,
            )?;
            s.memcpy_htod(&cos_h, &mut b.cos.slice_mut(0..cos_h.len()))?;
            s.memcpy_htod(&sin_h, &mut b.sin.slice_mut(0..sin_h.len()))?;
            bufs.push(b);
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

        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let events = &*self.tp.events;
        let len = (b_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let kptr_dev = &kptr_dev;
        let vptr_dev = &vptr_dev;
        let pos_dev = &pos_dev;
        let vocab_sh = self.vocab_sh;
        let shards = std::thread::scope(|sc| -> Result<Vec<ShardHeadOut>> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .enumerate()
                .map(|(gi, b)| {
                    let kernels_g = &self.tp.kernels[gi];
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let out_norm_g = &self.output_norm[gi];
                    let out_w_g = &self.output[gi];
                    let cfg = c;
                    let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
                    let kptr_g = &kptr_dev[gi];
                    let vptr_g = &vptr_dev[gi];
                    let pos_g = &pos_dev[gi];
                    sc.spawn(move || -> Result<ShardHeadOut> {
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
                            ctx.attn_batched(b_n, b, o, pos_g, &kptr_g[il], &vptr_g[il])?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            let o = unsafe { &mut *o_cells[gi].get() };
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(b_n, b, o, d)?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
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
                        run_shard_lm_head(
                            gi, vocab_sh, b_n, m, false, true, true, cfg, kernels_g, stream_g, out_norm_g, out_w_g, b,
                        )
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(W);
            for hdl in handles {
                out.push(hdl.join().map_err(|_| anyhow!("batched decode worker thread panicked"))??);
            }
            Ok(out)
        })?;

        let fg = vec![false; b_n];
        unpack_full_logits(merge_shard_heads(shards, b_n, c.vocab, vocab_sh, &fg))
    }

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
        if new_tokens.is_empty() {
            return Ok(None);
        }
        let mut caches = match self.caches.remove(&seq) {
            Some(c) => c,
            None => self.alloc_caches((pos0 + new_tokens.len()).max(256))?,
        };
        let mut last_out = None;
        let mut off = 0usize;
        while off < new_tokens.len() {
            let end = (off + MAX_PREFILL_CHUNK).min(new_tokens.len());
            let want = need_logits && end == new_tokens.len();
            match self.step(&mut caches, pos0 + off, &new_tokens[off..end], want) {
                Ok(v) => last_out = v,
                Err(e) => {
                    self.caches.insert(seq, caches);
                    return Err(e);
                }
            }
            off = end;
        }
        self.caches.insert(seq, caches);
        Ok(last_out)
    }

    /// Execute one paged step (single-user decode `t_n == 1`, speculative draft verify `all_logits = true`,
    /// or one `<= MAX_PREFILL_CHUNK` prefill slice). Reuses pre-allocated `decode_bufs` whenever
    /// `t_n <= MAX_DECODE_BATCH` and `btable.len() <= MAX_DECODE_BLOCKS_PER_SEQ` (**0 `cudaMalloc`s**!).
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn step_paged_slice(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        provided_btable: &[u32],
        need_logits: bool,
        all_logits: bool,
        fast_greedy: bool,
    ) -> Result<Vec<StepLogits>> {
        if new_tokens.is_empty() {
            return Ok(Vec::new());
        }
        let t_n = new_tokens.len();
        let btable = self.ensure_block_table(seq, pos0 + t_n, provided_btable);
        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let (m, hu) = (t_n as u32, h as u32);
        let W = self.world;
        let lm_rows = if all_logits { m } else { 1 };
        let (cos_h, sin_h) = rope_neox_tables_range(pos0, t_n, hd, c.rope_base, None);
        let slots = self.kv_pools.as_ref().unwrap()[0].build_slots(&btable, pos0, t_n)?;
        let max_blks = btable.len().max(1) as u32;
        // Short multi-token steps (speculative verify, K + 1 <= 16) attend with the split-KV
        // decode kernel: each new token is its own query row with `seq_len = pos0 + i + 1` over a
        // replicated block table (causally exact: all t_n K/V rows are written first). The
        // prefill kernel would launch one CTA per KV head and walk the whole context serially
        // (live: 135-154 ms per 4-row Glimmer TP4 verify vs ~32 ms per decode step).
        let verify_decode = t_n > 1
            && t_n <= 16
            && btable.len() * t_n <= MAX_DECODE_BLOCKS_PER_SEQ
            && std::env::var("TLLM_VERIFY_DECODE_ATTN").map_or(true, |v| v != "0");
        let seq_lens_h: Vec<u32> =
            if verify_decode { (0..t_n).map(|i| (pos0 + i + 1) as u32).collect() } else { vec![(pos0 + t_n) as u32] };
        let btable_up: Vec<u32> = if verify_decode { btable.repeat(t_n) } else { btable.clone() };

        // Fast zero-alloc path using persistent `self.decode_bufs` for `t_n <= MAX_DECODE_BATCH`!
        if t_n <= MAX_DECODE_BATCH && btable.len() <= MAX_DECODE_BLOCKS_PER_SEQ {
            let kv_pools = self.kv_pools.as_mut().unwrap();
            let o_cells = &self.decode_o_cells;
            let d_cells = &self.decode_d_cells;
            let events = &*self.tp.events;
            let len = (t_n * h) as u32;
            let barrier = std::sync::Barrier::new(W);
            let barrier = &barrier;
            let vocab_sh = self.vocab_sh;
            let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
            let cos_ref = &cos_h;
            let sin_ref = &sin_h;
            let slots_ref = &slots;
            let btable_ref = &btable_up;
            let sl1_ref = &seq_lens_h;
            let embd_ref = &self.token_embd;
            let ones_ref = &self.ones_hidden;
            let taps_ref: Option<&[Vec<usize>]> = self.dflash.as_ref().map(|d| d.taps.as_slice());
            let shards = std::thread::scope(|sc| -> Result<Vec<ShardHeadOut>> {
                let handles: Vec<_> = self
                    .decode_bufs
                    .iter_mut()
                    .zip(kv_pools.iter_mut())
                    .enumerate()
                    .map(|(gi, (db, kv_g))| {
                        let kernels_g = &self.tp.kernels[gi];
                        let stream_g = &self.tp.streams[gi];
                        let layers_g = &self.layers[gi];
                        let out_norm_g = &self.output_norm[gi];
                        let out_w_g = &self.output[gi];
                        let cfg = c;
                        sc.spawn(move || -> Result<ShardHeadOut> {
                            let mut prof = TpProf::sample(gi == 0 && t_n == 1, stream_g);
                            Self::embed_tokens_on_gpu(
                                kernels_g,
                                stream_g,
                                Some(&mut db.pinned),
                                &embd_ref[gi],
                                &ones_ref[gi],
                                cfg,
                                new_tokens,
                                &mut db.b.ids,
                                &mut db.b.x,
                            )?;
                            db.pinned.upload_async(stream_g, cos_ref, &mut db.b.cos.slice_mut(0..cos_ref.len()))?;
                            db.pinned.upload_async(stream_g, sin_ref, &mut db.b.sin.slice_mut(0..sin_ref.len()))?;
                            db.pinned.upload_async(stream_g, slots_ref, &mut db.slots.slice_mut(0..slots_ref.len()))?;
                            db.pinned.upload_async(
                                stream_g,
                                btable_ref,
                                &mut db.btable_1.slice_mut(0..btable_ref.len()),
                            )?;
                            if t_n == 1 || verify_decode {
                                db.pinned.upload_async(
                                    stream_g,
                                    sl1_ref,
                                    &mut db.seq_lens.slice_mut(0..sl1_ref.len()),
                                )?;
                            }
                            // One layer loop, run either directly on the main stream or captured
                            // into this GPU's decode graph (`graph = true`).
                            let run_layers = |k: &Kernels,
                                              s: &Arc<CudaStream>,
                                              graph: bool,
                                              prof: &mut TpProf,
                                              db: &mut PagedDecodeBufs,
                                              kv_g: &mut PagedKvPool|
                             -> Result<()> {
                                let sl_opt = (t_n == 1 || verify_decode).then_some(&db.seq_lens);
                                let blks = if graph { MAX_DECODE_BLOCKS_PER_SEQ as u32 } else { max_blks };
                                Self::dflash_capture(k, taps_ref, 0, db.dflash_feats.as_mut(), &db.b.x, t_n, h)?;
                                for il in 0..cfg.n_layers {
                                    let ctx = PhaseCtx {
                                        k,
                                        s,
                                        layer: &layers_g[il],
                                        cfg,
                                        il,
                                        nqh_sh: nqh,
                                        nkvh_sh: nkvh,
                                        nff_sh: nff,
                                    };
                                    let o = unsafe { &mut *o_cells[gi].get() };
                                    ctx.attn_paged(
                                        pos0,
                                        t_n,
                                        &mut db.b,
                                        o,
                                        kv_g,
                                        &db.slots,
                                        &db.btable_1,
                                        sl_opt,
                                        blks,
                                        graph,
                                    )?;
                                    prof.mark(s, 1);
                                    if graph {
                                        if W > 1 {
                                            let o = unsafe { &mut *o_cells[gi].get() };
                                            events.all_reduce_gpu_spin(gi, W, k, o, len).ok_or_else(|| {
                                                anyhow!("TP decode graph needs the spin all-reduce ring")
                                            })??;
                                        }
                                    } else {
                                        all_reduce_coop(
                                            gi,
                                            W,
                                            k,
                                            s,
                                            events,
                                            o_cells,
                                            &mut db.b.acc,
                                            &mut db.b.recv,
                                            len,
                                            barrier,
                                        )?;
                                    }
                                    prof.mark(s, 2);
                                    let o = unsafe { &mut *o_cells[gi].get() };
                                    let d = unsafe { &mut *d_cells[gi].get() };
                                    ctx.ffn(t_n, &mut db.b, o, d)?;
                                    prof.mark(s, 3);
                                    if graph {
                                        if W > 1 {
                                            let d = unsafe { &mut *d_cells[gi].get() };
                                            events.all_reduce_gpu_spin(gi, W, k, d, len).ok_or_else(|| {
                                                anyhow!("TP decode graph needs the spin all-reduce ring")
                                            })??;
                                        }
                                    } else {
                                        all_reduce_coop(
                                            gi,
                                            W,
                                            k,
                                            s,
                                            events,
                                            d_cells,
                                            &mut db.b.acc,
                                            &mut db.b.recv,
                                            len,
                                            barrier,
                                        )?;
                                    }
                                    let d = unsafe { &mut *d_cells[gi].get() };
                                    k.rms_norm_inplace(d, &layers_g[il].post_ffn_norm, cfg.post_eps, m, hu)?;
                                    k.add_assign(&mut db.b.x, d, len)?;
                                    Self::dflash_capture(
                                        k,
                                        taps_ref,
                                        il + 1,
                                        db.dflash_feats.as_mut(),
                                        &db.b.x,
                                        t_n,
                                        h,
                                    )?;
                                    prof.mark(s, 4);
                                }
                                Ok(())
                            };
                            prof.mark(stream_g, 0);
                            let mut cap = if t_n == 1 { db.cap.take() } else { None };
                            if let Some(cg) = cap.as_mut() {
                                cg.s.join(stream_g)?;
                                if cg.graph.is_none() {
                                    cg.s.begin_capture(
                                        cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
                                    )?;
                                    let mut off = TpProf::sample(false, stream_g);
                                    let r = run_layers(&cg.k, &cg.s, true, &mut off, db, kv_g);
                                    let g = cg.s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                                    match (r, g) {
                                        (Ok(()), Ok(Some(g))) => cg.graph = Some(SendGraph(g)),
                                        (r, g) => {
                                            tracing::warn!(
                                                gpu = gi,
                                                layers = ?r.err(),
                                                capture = ?g.err(),
                                                "TP decode graph capture failed; this GPU falls back to eager launches"
                                            );
                                            cap = None;
                                        }
                                    }
                                }
                            }
                            if let Some(cg) = cap.as_ref() {
                                cg.graph.as_ref().expect("captured above").0.launch()?;
                                stream_g.join(&cg.s)?;
                                prof.mark(stream_g, 1);
                                db.cap = cap;
                            } else {
                                run_layers(kernels_g, stream_g, false, &mut prof, db, kv_g)?;
                            }
                            let head_out = run_shard_lm_head(
                                gi,
                                vocab_sh,
                                t_n,
                                lm_rows,
                                fast_greedy && !all_logits,
                                true,
                                need_logits,
                                cfg,
                                kernels_g,
                                stream_g,
                                out_norm_g,
                                out_w_g,
                                &mut db.b,
                            );
                            prof.mark(stream_g, 5);
                            prof.finish();
                            head_out
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(W);
                for hdl in handles {
                    out.push(hdl.join().map_err(|_| anyhow!("paged decode worker panicked"))??);
                }
                Ok(out)
            })?;

            if let Some(df) = self.dflash.as_mut() {
                let feats = self.decode_bufs[0].dflash_feats.as_ref().expect("attach_dflash allocates");
                df.draft.ingest(feats, t_n, &[crate::dflash::IngestSeg { seq, pos0, row0: 0, n: t_n }])?;
            }
            if !need_logits {
                return Ok(Vec::new());
            }
            let out_rows = lm_rows as usize;
            let fg = vec![fast_greedy && !all_logits; out_rows];
            return Ok(merge_shard_heads(shards, out_rows, c.vocab, vocab_sh, &fg));
        }

        // Prefill chunk path (`t_n <= MAX_PREFILL_CHUNK = 2048`): `logit_rows = 1` unless `all_logits`,
        // avoiding any multi-GB `[t_n, vocab]` allocation!
        let logit_rows = if need_logits { lm_rows as usize } else { 1 };
        let mut bufs: Vec<GpuBufs> = Vec::with_capacity(W);
        let mut o_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut d_cells: Vec<SyncCell> = Vec::with_capacity(W);
        let mut slots_devs = Vec::with_capacity(W);
        let mut btable_devs = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut b =
                GpuBufs::allocate(s, c, self.nqh_sh, self.nkvh_sh, self.nff_sh, self.vocab_sh, t_n, logit_rows)?;
            let pa = &mut self.decode_bufs[gi].pinned;
            Self::embed_tokens_on_gpu(
                k,
                s,
                Some(pa),
                &self.token_embd[gi],
                &self.ones_hidden[gi],
                c,
                new_tokens,
                &mut b.ids,
                &mut b.x,
            )?;
            pa.upload_async(s, &cos_h, &mut b.cos.slice_mut(0..cos_h.len()))?;
            pa.upload_async(s, &sin_h, &mut b.sin.slice_mut(0..sin_h.len()))?;
            bufs.push(b);
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            slots_devs.push(s.clone_htod(&slots)?);
            btable_devs.push(s.clone_htod(&btable)?);
        }
        let mut pf_feats: Vec<Option<CudaSlice<f32>>> = (0..W).map(|_| None).collect();
        if let Some(df) = self.dflash.as_ref() {
            pf_feats[0] = Some(self.tp.streams[0].alloc_zeros::<f32>(t_n * df.feat_width)?);
        }
        let taps_ref: Option<&[Vec<usize>]> = self.dflash.as_ref().map(|d| d.taps.as_slice());

        let kv_pools = self.kv_pools.as_mut().unwrap();
        let o_cells = &o_cells;
        let d_cells = &d_cells;
        let events = &*self.tp.events;
        let len = (t_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let vocab_sh = self.vocab_sh;
        let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
        let shards = std::thread::scope(|sc| -> Result<Vec<ShardHeadOut>> {
            let handles: Vec<_> = bufs
                .iter_mut()
                .zip(kv_pools.iter_mut())
                .zip(slots_devs.iter())
                .zip(btable_devs.iter())
                .zip(pf_feats.iter_mut())
                .enumerate()
                .map(|(gi, ((((b, kv_g), sl_g), bt_g), feats_g))| {
                    let kernels_g = &self.tp.kernels[gi];
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let out_norm_g = &self.output_norm[gi];
                    let out_w_g = &self.output[gi];
                    let cfg = c;
                    sc.spawn(move || -> Result<ShardHeadOut> {
                        let mut prof = TpProf::prefill(gi == 0, t_n, stream_g);
                        Self::dflash_capture(kernels_g, taps_ref, 0, feats_g.as_mut(), &b.x, t_n, h)?;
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
                            ctx.attn_paged(pos0, t_n, b, o, kv_g, sl_g, bt_g, None, max_blks, false)?;
                            prof.mark(stream_g, 1);
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                o_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            prof.mark(stream_g, 2);
                            let o = unsafe { &mut *o_cells[gi].get() };
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(t_n, b, o, d)?;
                            prof.mark(stream_g, 3);
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                d_cells,
                                &mut b.acc,
                                &mut b.recv,
                                len,
                                barrier,
                            )?;
                            let d = unsafe { &mut *d_cells[gi].get() };
                            kernels_g.rms_norm_inplace(d, &layers_g[il].post_ffn_norm, cfg.post_eps, m, hu)?;
                            kernels_g.add_assign(&mut b.x, d, len)?;
                            Self::dflash_capture(kernels_g, taps_ref, il + 1, feats_g.as_mut(), &b.x, t_n, h)?;
                            prof.mark(stream_g, 4);
                        }
                        let head_out = run_shard_lm_head(
                            gi,
                            vocab_sh,
                            t_n,
                            lm_rows,
                            fast_greedy && !all_logits,
                            true,
                            need_logits,
                            cfg,
                            kernels_g,
                            stream_g,
                            out_norm_g,
                            out_w_g,
                            b,
                        );
                        prof.mark(stream_g, 5);
                        prof.finish();
                        head_out
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(W);
            for hdl in handles {
                out.push(hdl.join().map_err(|_| anyhow!("paged prefill worker panicked"))??);
            }
            Ok(out)
        })?;

        if let (Some(df), Some(feats)) = (self.dflash.as_mut(), pf_feats[0].as_ref()) {
            df.draft.ingest(feats, t_n, &[crate::dflash::IngestSeg { seq, pos0, row0: 0, n: t_n }])?;
        }
        if !need_logits {
            return Ok(Vec::new());
        }
        let out_rows = lm_rows as usize;
        let fg = vec![fast_greedy && !all_logits; out_rows];
        Ok(merge_shard_heads(shards, out_rows, c.vocab, vocab_sh, &fg))
    }

    fn step_paged_item(
        &mut self,
        it: &tllm_core::engine::ForwardItem,
        fast_greedy: bool,
    ) -> Result<Option<StepLogits>> {
        if it.tokens.is_empty() {
            return Ok(None);
        }
        let mut last = None;
        let mut off = 0usize;
        while off < it.tokens.len() {
            let end = (off + MAX_PREFILL_CHUNK).min(it.tokens.len());
            let want = it.need_logits && end == it.tokens.len();
            let mut v = self.step_paged_slice(
                it.seq,
                it.start_pos + off,
                &it.tokens[off..end],
                &it.block_table,
                want,
                false,
                fast_greedy,
            )?;
            if want {
                last = v.pop();
            }
            off = end;
        }
        Ok(last)
    }

    #[allow(non_snake_case)]
    fn forward_batched_paged_step(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        fast_greedy: &[bool],
    ) -> Result<Vec<StepLogits>> {
        // Rows, not items, bound the persistent buffers: an item may carry several tokens (a
        // speculative verify of `[last, d_0..d_{K-1}]`); every token is its own attention row.
        let rows_of = |its: &[tllm_core::engine::ForwardItem]| its.iter().map(|it| it.tokens.len()).sum::<usize>();
        if rows_of(items) > MAX_DECODE_BATCH {
            let mut all = Vec::with_capacity(rows_of(items));
            let (mut off, mut fg_off) = (0usize, 0usize);
            while off < items.len() {
                let mut end = off + 1;
                while end < items.len() && rows_of(&items[off..=end]) <= MAX_DECODE_BATCH {
                    end += 1;
                }
                let r = rows_of(&items[off..end]);
                if r > MAX_DECODE_BATCH {
                    bail!("batched paged step: one item has {r} rows (max {MAX_DECODE_BATCH})");
                }
                let fg_slice = if fast_greedy.len() >= fg_off + r { &fast_greedy[fg_off..fg_off + r] } else { &[] };
                all.extend(self.forward_batched_paged_step(&items[off..end], fg_slice)?);
                off = end;
                fg_off += r;
            }
            return Ok(all);
        }

        // `b_n` counts rows; `fast_greedy` is per row.
        let b_n = rows_of(items);
        let all_fast_greedy = fast_greedy.len() == b_n && fast_greedy.iter().all(|&g| g);
        let mut btables = Vec::with_capacity(items.len());
        let mut positions = Vec::with_capacity(b_n);
        let mut seq_lens = Vec::with_capacity(b_n);
        let mut tokens = Vec::with_capacity(b_n);
        for it in items {
            let n = it.tokens.len();
            let bt = self.ensure_block_table(it.seq, it.start_pos + n, &it.block_table);
            btables.push(bt);
            for (j, &tok) in it.tokens.iter().enumerate() {
                positions.push((it.start_pos + j) as u32);
                seq_lens.push((it.start_pos + j + 1) as u32);
                tokens.push(tok);
            }
        }
        let max_blks = btables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        let mut flat_bt = vec![0u32; b_n * max_blks];
        let mut all_slots = Vec::with_capacity(b_n);
        {
            let p0 = &self.kv_pools.as_ref().unwrap()[0];
            let mut r = 0usize;
            for (it, bt) in items.iter().zip(&btables) {
                all_slots.extend(p0.build_slots(bt, it.start_pos, it.tokens.len())?);
                for _ in 0..it.tokens.len() {
                    flat_bt[r * max_blks..r * max_blks + bt.len()].copy_from_slice(bt);
                    r += 1;
                }
            }
        }

        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let (m, hu) = (b_n as u32, h as u32);
        let W = self.world;
        let (cos_h, sin_h) = rope_neox_tables_at(&positions, hd, c.rope_base, None);

        for gi in 0..W {
            if flat_bt.len() > self.decode_bufs[gi].btable_1.len() {
                self.decode_bufs[gi].btable_1 =
                    self.tp.streams[gi].alloc_zeros::<u32>(flat_bt.len().next_power_of_two())?;
                // The t_n = 1 decode graph baked the old `btable_1` address into its attention
                // node; replaying it would read freed memory (live: garbage output, then
                // CUDA_ERROR_ILLEGAL_ADDRESS once the pool trimmed the old allocation). Recapture.
                if let Some(cap) = self.decode_bufs[gi].cap.as_mut() {
                    cap.graph = None;
                }
            }
        }

        let kv_pools = self.kv_pools.as_mut().unwrap();
        let o_cells = &self.decode_o_cells;
        let d_cells = &self.decode_d_cells;
        let events = &*self.tp.events;
        let len = (b_n * h) as u32;
        let barrier = std::sync::Barrier::new(W);
        let barrier = &barrier;
        let vocab_sh = self.vocab_sh;
        let (nqh, nkvh, nff) = (self.nqh_sh, self.nkvh_sh, self.nff_sh);
        let toks_ref = &tokens;
        let cos_ref = &cos_h;
        let sin_ref = &sin_h;
        let slots_ref = &all_slots;
        let sl_ref = &seq_lens;
        let bt_ref = &flat_bt;
        let embd_ref = &self.token_embd;
        let ones_ref = &self.ones_hidden;
        let taps_ref: Option<&[Vec<usize>]> = self.dflash.as_ref().map(|d| d.taps.as_slice());
        let shards = std::thread::scope(|sc| -> Result<Vec<ShardHeadOut>> {
            let handles: Vec<_> = self
                .decode_bufs
                .iter_mut()
                .zip(kv_pools.iter_mut())
                .enumerate()
                .map(|(gi, (db, kv_g))| {
                    let kernels_g = &self.tp.kernels[gi];
                    let stream_g = &self.tp.streams[gi];
                    let layers_g = &self.layers[gi];
                    let out_norm_g = &self.output_norm[gi];
                    let out_w_g = &self.output[gi];
                    let cfg = c;
                    sc.spawn(move || -> Result<ShardHeadOut> {
                        Self::embed_tokens_on_gpu(
                            kernels_g,
                            stream_g,
                            Some(&mut db.pinned),
                            &embd_ref[gi],
                            &ones_ref[gi],
                            cfg,
                            toks_ref,
                            &mut db.b.ids,
                            &mut db.b.x,
                        )?;
                        db.pinned.upload_async(stream_g, cos_ref, &mut db.b.cos.slice_mut(0..cos_ref.len()))?;
                        db.pinned.upload_async(stream_g, sin_ref, &mut db.b.sin.slice_mut(0..sin_ref.len()))?;
                        db.pinned.upload_async(stream_g, slots_ref, &mut db.slots.slice_mut(0..b_n))?;
                        db.pinned.upload_async(stream_g, sl_ref, &mut db.seq_lens.slice_mut(0..b_n))?;
                        db.pinned.upload_async(stream_g, bt_ref, &mut db.btable_1.slice_mut(0..bt_ref.len()))?;
                        Self::dflash_capture(kernels_g, taps_ref, 0, db.dflash_feats.as_mut(), &db.b.x, b_n, h)?;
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
                            ctx.attn_paged_batched(
                                b_n,
                                &mut db.b,
                                o,
                                kv_g,
                                &db.slots,
                                &db.btable_1,
                                &db.seq_lens,
                                max_blks as u32,
                            )?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                o_cells,
                                &mut db.b.acc,
                                &mut db.b.recv,
                                len,
                                barrier,
                            )?;
                            let o = unsafe { &mut *o_cells[gi].get() };
                            let d = unsafe { &mut *d_cells[gi].get() };
                            ctx.ffn(b_n, &mut db.b, o, d)?;
                            all_reduce_coop(
                                gi,
                                W,
                                kernels_g,
                                stream_g,
                                events,
                                d_cells,
                                &mut db.b.acc,
                                &mut db.b.recv,
                                len,
                                barrier,
                            )?;
                            let d = unsafe { &mut *d_cells[gi].get() };
                            kernels_g.rms_norm_inplace(d, &layers_g[il].post_ffn_norm, cfg.post_eps, m, hu)?;
                            kernels_g.add_assign(&mut db.b.x, d, len)?;
                            Self::dflash_capture(
                                kernels_g,
                                taps_ref,
                                il + 1,
                                db.dflash_feats.as_mut(),
                                &db.b.x,
                                b_n,
                                h,
                            )?;
                        }
                        run_shard_lm_head(
                            gi,
                            vocab_sh,
                            b_n,
                            m,
                            all_fast_greedy,
                            true,
                            true,
                            cfg,
                            kernels_g,
                            stream_g,
                            out_norm_g,
                            out_w_g,
                            &mut db.b,
                        )
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(W);
            for hdl in handles {
                out.push(hdl.join().map_err(|_| anyhow!("batched paged decode worker panicked"))??);
            }
            Ok(out)
        })?;

        if let Some(df) = self.dflash.as_mut() {
            let feats = self.decode_bufs[0].dflash_feats.as_ref().expect("attach_dflash allocates");
            let mut row0 = 0usize;
            let segs: Vec<crate::dflash::IngestSeg> = items
                .iter()
                .map(|it| {
                    let n = it.tokens.len();
                    let seg = crate::dflash::IngestSeg { seq: it.seq, pos0: it.start_pos, row0, n };
                    row0 += n;
                    seg
                })
                .collect();
            df.draft.ingest(feats, b_n, &segs)?;
        }
        let fg = if fast_greedy.len() == b_n { fast_greedy.to_vec() } else { vec![false; b_n] };
        Ok(merge_shard_heads(shards, b_n, c.vocab, vocab_sh, &fg))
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
        let fg = vec![false; items.len()];
        unpack_full_logits(self.forward_step(items, &fg)?)
    }

    fn forward_step(
        &mut self,
        items: &[tllm_core::engine::ForwardItem],
        fast_greedy: &[bool],
    ) -> Result<Vec<StepLogits>> {
        let all_single_decode =
            items.len() > 1 && items.iter().all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits);
        if self.kv_pools.is_some() {
            if all_single_decode {
                return self.forward_batched_paged_step(items, fast_greedy);
            }
            let mut out = Vec::new();
            let mut fg_idx = 0usize;
            for it in items {
                let want_fg = if it.need_logits {
                    let g = fast_greedy.get(fg_idx).copied().unwrap_or(false);
                    fg_idx += 1;
                    g
                } else {
                    false
                };
                let logits = self.step_paged_item(it, want_fg)?;
                if it.need_logits {
                    out.push(logits.expect("need_logits step must return logits"));
                }
            }
            return Ok(out);
        }
        if all_single_decode {
            return Ok(self.forward_batched(items)?.into_iter().map(StepLogits::Full).collect());
        }
        let mut out = Vec::new();
        for it in items {
            let logits = self.forward_cached(it.seq, it.start_pos, &it.tokens, it.need_logits)?;
            if it.need_logits {
                out.push(StepLogits::Full(logits.expect("need_logits step must return logits")));
            }
        }
        Ok(out)
    }

    fn propose_draft(&mut self, seq: tllm_core::kv::SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let Some(df) = self.dflash.as_mut() else {
            return Ok(vec![]);
        };
        let Some(&anchor) = tokens.last() else {
            return Ok(vec![]);
        };
        df.stats.score(seq, tokens);
        let t0 = std::time::Instant::now();
        let (h, vs) = (self.cfg.hidden, self.vocab_sh);
        let (tp, decode_bufs, output, embd0) = (&self.tp, &mut self.decode_bufs, &self.output, &self.token_embd[0]);
        let hb = &mut df.head;
        let mut head = |normed: &CudaSlice<f32>, rows: usize, top_k: usize| {
            dflash_head(tp, decode_bufs, output, hb, vs, h, normed, rows, top_k)
        };
        let draft = df.draft.draft(seq, anchor, tokens.len() - 1, max_draft, embd0, &mut head)?;
        if !draft.is_empty() {
            let st = &mut df.stats;
            st.drafts += 1;
            st.proposed += draft.len() as u64;
            st.draft_ms += t0.elapsed().as_secs_f64() * 1e3;
            st.last.insert(seq, (tokens.len(), draft.clone()));
            st.maybe_log();
        }
        Ok(draft)
    }

    fn verify_draft(
        &mut self,
        seq: tllm_core::kv::SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if self.kv_pools.is_some() {
            let t0 = std::time::Instant::now();
            let steps = self.step_paged_slice(seq, start_pos, tokens, block_table, true, true, false)?;
            self.note_verify(tokens.len(), t0);
            return unpack_full_logits(steps);
        }
        let mut rows = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            let row = self.forward_cached(seq, start_pos + i, &[tok], true)?.context("verify_draft missing logits")?;
            rows.push(row);
        }
        Ok(rows)
    }

    fn verify_draft_greedy(
        &mut self,
        seq: tllm_core::kv::SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<u32>> {
        if self.kv_pools.is_some() {
            let t0 = std::time::Instant::now();
            let steps = self.step_paged_slice(seq, start_pos, tokens, block_table, true, true, true)?;
            self.note_verify(tokens.len(), t0);
            return steps
                .into_iter()
                .map(|s| match s {
                    StepLogits::GreedyToken(t) => Ok(t),
                    StepLogits::Full(r) => {
                        let (idx, _) = r
                            .iter()
                            .copied()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                            .unwrap_or((0, f32::NEG_INFINITY));
                        Ok(idx as u32)
                    }
                })
                .collect();
        }
        let rows = self.verify_draft(seq, start_pos, tokens, block_table)?;
        Ok(rows
            .iter()
            .map(|r| {
                r.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i as u32).unwrap_or(0)
            })
            .collect())
    }

    fn batched_verify(&self) -> bool {
        self.kv_pools.is_some()
    }

    fn verify_batch(&mut self, items: &[tllm_core::engine::ForwardItem], greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
        if self.kv_pools.is_none() || items.iter().any(|it| it.tokens.is_empty()) {
            return tllm_core::engine::verify_each(self, items, greedy);
        }
        // One batched pass over every sequence's `[last, d_0..]` rows (split-KV decode attention
        // with per-row seq_len, so each row sees exactly its causal prefix).
        let t0 = std::time::Instant::now();
        let rows: usize = items.iter().map(|it| it.tokens.len()).sum();
        let fg = vec![greedy; rows];
        let mut flat = self.forward_batched_paged_step(items, &fg)?.into_iter();
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            out.push(flat.by_ref().take(it.tokens.len()).collect::<Vec<_>>());
        }
        self.note_verify(rows, t0);
        Ok(out)
    }

    fn truncate_seq(&mut self, seq: tllm_core::kv::SeqId, keep_len: usize) {
        if let Some(caches) = self.caches.get_mut(&seq) {
            for cc in caches.iter_mut() {
                cc.len = cc.len.min(keep_len);
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.draft.truncate(seq, keep_len);
        }
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Muse Glimmer is a chat model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: tllm_core::kv::SeqId) {
        self.caches.remove(&seq);
        self.fallback_tables.remove(&seq);
        if let Some(df) = self.dflash.as_mut() {
            df.draft.release(seq);
            df.stats.last.remove(&seq);
        }
    }
}
