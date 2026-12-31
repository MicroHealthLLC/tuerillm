//! Xiaomi MiMo-V2.x (`mimo2`) CUDA backend: every weight resident in VRAM, tensor-parallel attention + expert-parallel MoE.
//!
//! Model definition: [`tllm_core::mimo2::Mimo2Config`] (port of llama.cpp `models/mimo2.cpp`). On `W` GPUs (1, 2 or 4):
//!
//! * **attention (TP)**: query heads and KV heads are split across ranks (the fused `attn_qkv` rows are sliced per
//!   rank, `attn_output` is sliced by input columns), every rank keeps the paged KV of its own KV heads only, and
//!   the `attn_output` partial products are summed with the shared all-reduce of the Nemotron-H / NemoChonk path.
//! * **MoE (EP)**: the 256 routed experts are sharded contiguously across ranks (`n_experts / W` each). Router and
//!   top-k run replicated; every rank computes only the experts it owns (null pointer-table entries are skipped by
//!   the expert kernels) and the partial MoE outputs are summed with one all-reduce.
//! * embeddings, the layer-0 dense FFN, norms and the router are replicated; the LM head lives on rank 0.
//!
//! No host offload and no CPU compute. Kernels: `tllm-kernels` `mimo.rs` (fused QKV split + RoPE + paged KV write,
//! sink / sliding-window attention, sigmoid router) and the pointer-table expert GEMVs of `q4_k.rs`.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys as cu, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits};
use tllm_core::gpu::ComputeCap;
use tllm_core::mimo2::Mimo2Config;
use tllm_gguf::Gguf;

use crate::moe::{GroupedMoe, MoeBufs, MoeShape, MAX_TOKENS};
use crate::nemochonk::{all_reduce_coop, nc_all_reduce, SyncCell};
use crate::paged_kv::KvDtype;
use crate::ptx::{Kernels, KERNELS_PTX};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};
use crate::tp::{PinnedHostArena, TpEventBarrier, TpGroup};

pub struct MimoLoadOpts {
    /// Device ordinals of the TP/EP group (`1`, `2` or `4` GPUs).
    pub ordinals: Vec<usize>,
    pub cc: ComputeCap,
    /// Per-GPU KV budget in bytes (0 = half of the VRAM left after the weights).
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    /// Tokens per forward batch (prefill chunk).
    pub max_rows: usize,
    /// All-reduce wire format (`f32`, `1stage_bf16`, `2stage`, `auto`; empty = `f32`). The bf16 / int8 low-latency
    /// collectives shift the logits of a 48-layer trunk noticeably, so MiMo defaults to exact f32 sums.
    pub allreduce_strategy: String,
}

struct MimoKernels {
    prep: CudaFunction,
    attn: CudaFunction,
    attn_tile: CudaFunction,
    route: CudaFunction,
    scale_add: CudaFunction,
}

impl MimoKernels {
    fn load(s: &Arc<CudaStream>) -> Result<Self> {
        // `TLLM_MIMO_PTX=<file>` loads these kernels from a freshly built PTX (kernel development).
        let src = match std::env::var("TLLM_MIMO_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_MIMO_PTX {p}"))?,
            Err(_) => KERNELS_PTX.to_string(),
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load MiMo PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with `crates/tllm-kernels/build-ptx.sh`"
                )
            })
        };
        Ok(Self {
            prep: f("mimo_prep_f32")?,
            attn: f("mimo_attn_f32")?,
            attn_tile: f("mimo_attn_tile_f32")?,
            route: f("mimo_route_f32")?,
            scale_add: f("mimo_scale_add_f32")?,
        })
    }
}

fn cfg1(grid: (u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

/// One MoE layer's locally owned routed experts: contiguous weight slabs plus device pointer tables indexed by the
/// local expert (`global id - exp_start`), consumed by the grouped (expert-sorted) MoE kernels of `moe.rs`.
struct ExpertShard {
    _slabs: [CudaSlice<u8>; 3],
    gate: CudaSlice<u64>,
    up: CudaSlice<u64>,
    down: CudaSlice<u64>,
    shape: MoeShape,
}

#[allow(clippy::large_enum_variant)]
enum Ffn {
    Dense { gate: QuantWeight, up: QuantWeight, down: QuantWeight },
    Moe { router: QuantWeight, bias: CudaSlice<f32>, experts: ExpertShard },
}

struct Layer {
    attn_norm: CudaSlice<f32>,
    /// This rank's fused `[q | k | v]` slice.
    wqkv: QuantWeight,
    /// This rank's input-column slice of `attn_output`.
    wo: QuantWeight,
    sinks: Option<CudaSlice<f32>>,
    ffn_norm: CudaSlice<f32>,
    ffn: Ffn,
}

struct Scratch {
    x: CudaSlice<f32>,
    x2: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    q: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    ffn_out: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    r_logits: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    /// Decode-path (`m <= 64`) buffers of the grouped MoE; larger batches use its own prefill scratch.
    moe_z_act: CudaSlice<u8>,
    moe_counts: CudaSlice<u32>,
    moe_pairs: CudaSlice<u32>,
    moe_active: CudaSlice<u32>,
    moe_n_active: CudaSlice<u32>,
    moe_inter: CudaSlice<u8>,
    ar_acc: CudaSlice<f32>,
    ar_recv: CudaSlice<f32>,
}

/// Everything one GPU owns.
struct Rank {
    mk: MimoKernels,
    gm: Arc<GroupedMoe>,
    token_embd: QuantWeight,
    /// LM head + final norm: rank 0 only.
    head: Option<(QuantWeight, CudaSlice<f32>)>,
    layers: Vec<Layer>,
    k_pools: Vec<CudaSlice<u8>>,
    v_pools: Vec<CudaSlice<u8>>,
    sc: Scratch,
    inp: Inputs,
    gs: Option<GraphState>,
}

/// Persistent per-rank device copies of the batch description (graph replay reads fixed addresses).
struct Inputs {
    ids: CudaSlice<u32>,
    slots: CudaSlice<u32>,
    pos: CudaSlice<u32>,
    item: CudaSlice<u32>,
    tab: CudaSlice<u32>,
    cos_g: CudaSlice<f32>,
    sin_g: CudaSlice<f32>,
    cos_s: CudaSlice<f32>,
    sin_s: CudaSlice<f32>,
}

struct SendGraph(cudarc::driver::CudaGraph);
// SAFETY: a graph exec is only launched by the one worker thread that owns this rank for the step.
unsafe impl Send for SendGraph {}

/// Per-rank CUDA graphs of the layer loop, keyed by the batch row count `m`.
struct GraphState {
    cap_stream: Arc<CudaStream>,
    cap_k: Kernels,
    graphs: HashMap<usize, SendGraph>,
    warm: HashSet<usize>,
}

/// Launch-invariant parameters of one batch's layer loop.
struct Env<'a> {
    cfg: &'a Mimo2Config,
    w: usize,
    kv_dtype: KvDtype,
    bs: u32,
    /// Block-table row stride (`u32` entries per item).
    stride: u32,
    /// Prefill runs `(first token, length, item row, first position)`; empty = decode shape (one token per item).
    runs: Vec<(usize, usize, u32, u32)>,
    events: &'a TpEventBarrier,
    cells: &'a [SyncCell],
    barrier: &'a std::sync::Barrier,
}

/// Largest batch replayed from a CUDA graph (the spin all-reduce covers `<= 64 x 8192` floats in one launch).
const GRAPH_MAX_ROWS: usize = 64;

/// Set when any rank's graph capture fails: every rank stays eager from the next batch on.
static MIMO_GRAPH_BROKEN: AtomicBool = AtomicBool::new(false);

/// `TLLM_MIMO_GRAPH=0` disables CUDA-graph replay of the layer loop.
fn mimo_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_MIMO_GRAPH").map_or(true, |v| v != "0"))
}

impl Rank {
    /// The whole trunk for the `m` tokens already uploaded into `self.inp`; leaves hidden states in `sc.x`. With
    /// `graph` the launches are being captured (spin all-reduce, no host synchronisation).
    #[allow(clippy::too_many_lines)]
    fn forward(
        &mut self,
        env: &Env<'_>,
        gi: usize,
        s: &Arc<CudaStream>,
        k: &Kernels,
        graph: bool,
        m: usize,
    ) -> Result<()> {
        let cfg = env.cfg;
        let w = env.w;
        let h = cfg.hidden;
        let (mu, hu) = (m as u32, h as u32);
        let Rank { mk, gm, token_embd, layers, k_pools, v_pools, sc, inp, .. } = self;
        // SAFETY: each rank only writes its own cell; peers read it between the all-reduce fences.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — per-GPU all-reduce cell
        let cell = || unsafe { &mut *env.cells[gi].get() };
        let reduce = |acc: &mut CudaSlice<f32>, recv: &mut CudaSlice<f32>| -> Result<()> {
            let len = mu * hu;
            if graph {
                nc_all_reduce(true, gi, w, k, s, env.events, env.cells, acc, recv, len, env.barrier)
            } else {
                all_reduce_coop(gi, w, k, s, env.events, env.cells, acc, recv, len, env.barrier)
            }
        };
        token_embd.gather(k, &mut sc.x, &inp.ids, mu)?;
        let (hdk, hdv, rope) = (cfg.head_dim_k as u32, cfg.head_dim_v as u32, cfg.rope_dim as u32);
        let scale = cfg.attn_scale();
        let dt = env.kv_dtype.code();
        let (bs, mb) = (env.bs, env.stride);
        for il in 0..cfg.n_layers {
            let swa = cfg.is_swa[il];
            let (nq_l, nkv_l) = local_heads(cfg, il, w);
            let (nq, nkv) = (nq_l as u32, nkv_l as u32);
            let window = cfg.window(il) as u32;
            let (cos, sin) = if swa { (&inp.cos_s, &inp.sin_s) } else { (&inp.cos_g, &inp.sin_g) };
            let lw = &layers[il];
            k.rms_norm(&mut sc.normed, &sc.x, &lw.attn_norm, cfg.eps, mu, hu)?;
            lw.wqkv.matmul(k, &mut sc.qkv, &sc.normed, None, mu)?;
            {
                let mut lb = s.launch_builder(&mk.prep);
                lb.arg(&mut sc.q).arg(&mut k_pools[il]).arg(&mut v_pools[il]).arg(&sc.qkv).arg(cos).arg(sin);
                lb.arg(&inp.slots).arg(&nq).arg(&nkv).arg(&hdk).arg(&hdv).arg(&rope).arg(&dt);
                // SAFETY: scratch sized for `max_rows`; slots index the pool.
                unsafe { lb.launch(cfg1((mu, nq + 2 * nkv), 128)) }?;
            }
            if env.runs.is_empty()
                || 16 % (nq_l / nkv_l.max(1)).max(1) != 0
                || cfg.head_dim_k > 192
                || cfg.head_dim_v > 128
            {
                let null = 0u64;
                let mut lb = s.launch_builder(&mk.attn);
                lb.arg(&mut sc.attn).arg(&sc.q);
                match &lw.sinks {
                    Some(sk) => lb.arg(sk),
                    None => lb.arg(&null),
                };
                lb.arg(&k_pools[il]).arg(&v_pools[il]).arg(&inp.tab).arg(&inp.item).arg(&inp.pos);
                lb.arg(&mb).arg(&bs).arg(&nq).arg(&nkv).arg(&hdk).arg(&hdv).arg(&window).arg(&scale).arg(&dt);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((mu, nq), 128)) }?;
            } else {
                // Prefill: one tiled launch per run of consecutive tokens of a sequence.
                let g = nq_l / nkv_l;
                let (q_base, o_base, t_base) = {
                    let (a, _g1) = sc.q.device_ptr(s);
                    let (b, _g2) = sc.attn.device_ptr(s);
                    let (c, _g3) = inp.tab.device_ptr(s);
                    (a, b, c)
                };
                let sink_ptr = match &lw.sinks {
                    Some(sk) => sk.device_ptr(s).0,
                    None => 0u64,
                };
                let (kp, vp) = (k_pools[il].device_ptr(s).0, v_pools[il].device_ptr(s).0);
                for &(tok0, len, item, pos0) in &env.runs {
                    let qp = q_base + (tok0 * nq_l * cfg.head_dim_k * 4) as u64;
                    let op = o_base + (tok0 * nq_l * cfg.head_dim_v * 4) as u64;
                    let tp = t_base + (item as usize * env.stride as usize * 4) as u64;
                    let lenu = len as u32;
                    let mut lb = s.launch_builder(&mk.attn_tile);
                    lb.arg(&op).arg(&qp).arg(&sink_ptr).arg(&kp).arg(&vp).arg(&tp).arg(&pos0).arg(&lenu);
                    lb.arg(&bs).arg(&nq).arg(&nkv).arg(&hdk).arg(&hdv).arg(&window).arg(&scale).arg(&dt);
                    let blocks = len.div_ceil(16 / g) as u32;
                    // SAFETY: pointers address this rank's scratch / pools; the run lies inside the batch.
                    unsafe {
                        lb.launch(LaunchConfig {
                            grid_dim: (blocks, nkv, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }?;
                }
            }
            lw.wo.matmul(k, cell(), &sc.attn, None, mu)?;
            reduce(&mut sc.ar_acc, &mut sc.ar_recv)?;
            {
                let n = mu * hu;
                let vs = cfg.value_scale;
                let mut lb = s.launch_builder(&mk.scale_add);
                lb.arg(&mut sc.x2).arg(&sc.x).arg(&*cell()).arg(&vs).arg(&n);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((n.div_ceil(256), 1), 256)) }?;
            }
            k.rms_norm(&mut sc.normed, &sc.x2, &lw.ffn_norm, cfg.eps, mu, hu)?;
            match &lw.ffn {
                Ffn::Dense { gate, up, down } => {
                    let inter = down.n_in;
                    gate.matmul(k, &mut sc.gate, &sc.normed, None, mu)?;
                    up.matmul(k, &mut sc.up, &sc.normed, None, mu)?;
                    k.silu_inplace(&mut sc.gate, (m * inter) as u32)?;
                    k.mul_assign(&mut sc.gate, &sc.up, (m * inter) as u32)?;
                    down.matmul(k, &mut sc.ffn_out, &sc.gate, None, mu)?;
                    k.add(&mut sc.x, &sc.x2, &sc.ffn_out, mu * hu)?;
                }
                Ffn::Moe { router, bias, experts } => {
                    let (ne, tk) = (cfg.n_experts as u32, cfg.n_experts_used as u32);
                    router.matmul(k, &mut sc.r_logits, &sc.normed, None, mu)?;
                    {
                        let (sig, norm, ws) =
                            (cfg.moe_sigmoid as u32, cfg.moe_norm_weights as u32, cfg.expert_weights_scale);
                        let mut lb = s.launch_builder(&mk.route);
                        lb.arg(&mut sc.ids)
                            .arg(&mut sc.wts)
                            .arg(&sc.r_logits)
                            .arg(bias)
                            .arg(&ne)
                            .arg(&tk)
                            .arg(&sig)
                            .arg(&norm)
                            .arg(&ws);
                        // SAFETY: as above.
                        unsafe { lb.launch(cfg1((mu, 1), 256)) }?;
                    }
                    s.memset_zeros(&mut cell().slice_mut(0..m * h))?;
                    gm.forward(
                        s,
                        cell(),
                        &sc.normed,
                        &sc.ids,
                        &sc.wts,
                        &experts.up,
                        Some(&experts.gate),
                        &experts.down,
                        &experts.shape,
                        m,
                        MoeBufs {
                            z_act: &mut sc.moe_z_act,
                            exp_counts: &mut sc.moe_counts,
                            exp_pairs: &mut sc.moe_pairs,
                            active: &mut sc.moe_active,
                            n_active: &mut sc.moe_n_active,
                            inter_act: &mut sc.moe_inter,
                        },
                    )?;
                    reduce(&mut sc.ar_acc, &mut sc.ar_recv)?;
                    k.add(&mut sc.x, &sc.x2, &*cell(), mu * hu)?;
                }
            }
        }
        Ok(())
    }
}

pub struct MimoBackend {
    cfg: Mimo2Config,
    tp: TpGroup,
    ranks: Vec<Mutex<Rank>>,
    /// Per-rank all-reduce buffers (partial `attn_output` / MoE output, `max_rows * hidden`).
    cells: Vec<SyncCell>,
    kv_dtype: KvDtype,
    block_size: usize,
    /// Block-table row stride (`u32`s per batch item) of the persistent device table.
    tab_stride: usize,
    num_blocks: usize,
    max_rows: usize,
    max_context: usize,
    _gguf: Arc<Gguf>,
}

/// Local head counts of layer `il` for a world of `w` ranks.
fn local_heads(cfg: &Mimo2Config, il: usize, w: usize) -> (usize, usize) {
    (cfg.n_q_heads / w, cfg.n_kv_heads[il] / w)
}

fn expert_tables(
    g: &Gguf,
    s: &Arc<CudaStream>,
    arena: &mut PinnedHostArena,
    cfg: &Mimo2Config,
    il: usize,
    e0: usize,
    e1: usize,
) -> Result<ExpertShard> {
    let layer = format!("blk.{il}");
    let mut slabs = Vec::new();
    let mut tabs = Vec::new();
    let mut tys = Vec::new();
    for suf in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
        let name = format!("{layer}.{suf}.weight");
        let t = g.tensor(&name)?;
        ensure!(t.dims.len() == 3, "{name}: expected 3-D");
        let n_exp = t.dims[2] as usize;
        let per = t.ty.bytes_for(t.dims[0] * t.dims[1]);
        let raw = g.tensor_bytes(t)?;
        ensure!(raw.len() == per * n_exp, "{name}: unexpected byte size");
        let src = &raw[e0 * per..e1 * per];
        // Stage through page-locked memory in 32 MiB pieces (pageable copies of mmap'd pages run at a fraction of PCIe).
        let mut slab = s.alloc_zeros::<u8>(src.len().max(1))?;
        for (i, c) in src.chunks(32 << 20).enumerate() {
            arena.upload_async(s, c, &mut slab.slice_mut(i * (32 << 20)..i * (32 << 20) + c.len()))?;
        }
        let base = {
            let (p, _g) = slab.device_ptr(s);
            p
        };
        let v: Vec<u64> = (0..e1 - e0).map(|le| base + (le * per) as u64).collect();
        tabs.push(s.clone_htod(&v)?);
        tys.push(t.ty);
        slabs.push(slab);
    }
    let down = tabs.pop().unwrap();
    let up = tabs.pop().unwrap();
    let gate = tabs.pop().unwrap();
    let down_slab = slabs.pop().unwrap();
    let up_slab = slabs.pop().unwrap();
    let gate_slab = slabs.pop().unwrap();
    let shape = MoeShape {
        exp_start: e0 as u32,
        exp_cnt: (e1 - e0) as u32,
        n_exp_total: cfg.n_experts as u32,
        top_k: cfg.n_experts_used as u32,
        n_in: cfg.hidden as u32,
        n_ff: cfg.n_ff_exp[il] as u32,
        up_ty: tys[1],
        gate_ty: tys[0],
        down_ty: tys[2],
        act_kind: 1,
        clamp: 0.0,
        frag: false,
    };
    ensure!(
        GroupedMoe::supports(&shape, true, 1),
        "{layer}: unsupported expert quantization (gate {:?}, up {:?}, down {:?}); the grouped MoE path serves Q2_K or Q8_0/MXFP4 gate+up with Q8_0/MXFP4 down",
        tys[0],
        tys[1],
        tys[2]
    );
    Ok(ExpertShard { _slabs: [gate_slab, up_slab, down_slab], gate, up, down, shape })
}

struct Batch<'a> {
    tokens: &'a [u32],
    pos: &'a [u32],
    slots: &'a [u32],
    item: &'a [u32],
    tables: &'a [u32],
    rows: &'a [usize],
}

/// Most distinct sequences in one batch (rows of the persistent block table).
const MAX_ITEMS: usize = 256;

type BatchOut = Option<(CudaSlice<f32>, Vec<u32>)>;

impl MimoBackend {
    pub fn load(path: impl AsRef<std::path::Path>, cfg: Mimo2Config, opts: MimoLoadOpts) -> Result<Self> {
        let w = opts.ordinals.len();
        ensure!(matches!(w, 1 | 2 | 4), "MiMo TP/EP supports 1, 2 or 4 GPUs (got {w})");
        ensure!(
            cfg.n_q_heads.is_multiple_of(w) && cfg.n_kv_heads[..cfg.n_layers].iter().all(|n| n.is_multiple_of(w)),
            "attention heads do not split over {w} GPUs"
        );
        ensure!(cfg.n_experts.is_multiple_of(w), "{} experts do not split over {w} GPUs", cfg.n_experts);
        let tp = TpGroup::new(&opts.ordinals)?;
        let ars = opts.allreduce_strategy.trim();
        tp.events.set_strategy(if ars.is_empty() || ars.eq_ignore_ascii_case("auto") { "f32" } else { ars });
        let g = Arc::new(Gguf::open(&path)?);
        ensure!(g.architecture() == Some("mimo2"), "not a mimo2 GGUF");
        let t0 = std::time::Instant::now();
        let h = cfg.hidden;
        let r = opts.max_rows.max(64);
        let per_rank = cfg.n_experts / w;
        let tab_stride = opts.max_context.min(cfg.max_context).max(1) / opts.kv_block_size.max(8) + 2;
        let half = cfg.rope_dim / 2;

        let (ctxs, streams) = (&tp.ctxs, &tp.streams);
        let loaded: Vec<(Rank, usize)> = tp.pool.parallel_for(|gi| -> Result<(Rank, usize)> {
            // SAFETY: bind this worker thread to its GPU context.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, thread context binding
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctxs[gi].cu_ctx());
            }
            let s = streams[gi].clone();
            let mk = MimoKernels::load(&s)?;
            let gm = GroupedMoe::for_stream(&s)?;
            let token_embd = QuantWeight::load_2d(&g, &s, "token_embd.weight", IsqMode::None)?;
            let head = if gi == 0 {
                Some((
                    QuantWeight::load_2d(&g, &s, "output.weight", IsqMode::None)?,
                    load_f32_vec(&g, &s, "output_norm.weight")?.0,
                ))
            } else {
                None
            };
            let mut arena = PinnedHostArena::with_capacity(&ctxs[gi], 256 << 20);
            let mut layers = Vec::with_capacity(cfg.n_layers);
            for il in 0..cfg.n_layers {
                let p = format!("blk.{il}");
                let (nq, nkv) = local_heads(&cfg, il, w);
                let (hdk, hdv) = (cfg.head_dim_k, cfg.head_dim_v);
                let qn = format!("{p}.attn_qkv.weight");
                let q_dim = cfg.q_dim();
                let k_off = q_dim + gi * nkv * hdk;
                let v_off = q_dim + cfg.n_kv_heads[il] * hdk + gi * nkv * hdv;
                let wqkv = QuantWeight::concat_2d_col_shards(
                    &g,
                    &s,
                    &[(&qn, gi * nq * hdk, nq * hdk), (&qn, k_off, nkv * hdk), (&qn, v_off, nkv * hdv)],
                    IsqMode::None,
                )?;
                ensure!(wqkv.n_out == nq * hdk + nkv * (hdk + hdv));
                let wo = QuantWeight::load_2d_row_shard(
                    &g,
                    &s,
                    &format!("{p}.attn_output.weight"),
                    IsqMode::None,
                    gi * nq * hdv,
                    nq * hdv,
                )?;
                let sinks = if g.has_tensor(&format!("{p}.attn_sinks.weight")) {
                    let (_, host) = load_f32_vec(&g, &s, &format!("{p}.attn_sinks.weight"))?;
                    Some(s.clone_htod(&host[gi * nq..(gi + 1) * nq])?)
                } else {
                    None
                };
                let ffn = if g.has_tensor(&format!("{p}.ffn_gate_inp.weight")) {
                    let router = QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_gate_inp.weight"), IsqMode::None)?;
                    let bias = load_f32_vec(&g, &s, &format!("{p}.exp_probs_b.bias"))?.0;
                    let experts = expert_tables(&g, &s, &mut arena, &cfg, il, gi * per_rank, (gi + 1) * per_rank)?;
                    Ffn::Moe { router, bias, experts }
                } else {
                    Ffn::Dense {
                        gate: QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_gate.weight"), IsqMode::None)?,
                        up: QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_up.weight"), IsqMode::None)?,
                        down: QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_down.weight"), IsqMode::None)?,
                    }
                };
                layers.push(Layer {
                    attn_norm: load_f32_vec(&g, &s, &format!("{p}.attn_norm.weight"))?.0,
                    wqkv,
                    wo,
                    sinks,
                    ffn_norm: load_f32_vec(&g, &s, &format!("{p}.ffn_norm.weight"))?.0,
                    ffn,
                });
            }
            s.synchronize()?;
            let max_qkv = (0..cfg.n_layers)
                .map(|il| {
                    let (nq, nkv) = local_heads(&cfg, il, w);
                    nq * cfg.head_dim_k + nkv * (cfg.head_dim_k + cfg.head_dim_v)
                })
                .max()
                .unwrap_or(0);
            let top_k = cfg.n_experts_used.max(1);
            let n_ff_exp = cfg.n_ff_exp.iter().copied().max().unwrap_or(0).max(32);
            let nq_l = cfg.n_q_heads / w;
            let z = |n: usize| s.alloc_zeros::<f32>(n.max(1));
            let sc = Scratch {
                x: z(r * h)?,
                x2: z(r * h)?,
                normed: z(r * h)?,
                qkv: z(r * max_qkv)?,
                q: z(r * nq_l * cfg.head_dim_k)?,
                attn: z(r * nq_l * cfg.head_dim_v)?,
                ffn_out: z(r * h)?,
                gate: z(r * cfg.n_ff.max(1))?,
                up: z(r * cfg.n_ff.max(1))?,
                r_logits: z(r * cfg.n_experts.max(1))?,
                ids: s.alloc_zeros::<u32>(r * top_k)?,
                wts: z(r * top_k)?,
                moe_z_act: s.alloc_zeros::<u8>(MAX_TOKENS * (h / 32) * 40 + 64)?,
                moe_counts: s.alloc_zeros::<u32>(per_rank)?,
                moe_pairs: s.alloc_zeros::<u32>(per_rank * 64)?,
                moe_active: s.alloc_zeros::<u32>(per_rank)?,
                moe_n_active: s.alloc_zeros::<u32>(1)?,
                moe_inter: s.alloc_zeros::<u8>(MAX_TOKENS * top_k * (n_ff_exp / 32) * 40 + 64)?,
                ar_acc: z(r * h)?,
                ar_recv: z(r * h)?,
            };
            let (free, _) = ctxs[gi].mem_get_info().context("mem_get_info")?;
            let u = |n: usize| s.alloc_zeros::<u32>(n.max(1));
            let inp = Inputs {
                ids: u(r)?,
                slots: u(r)?,
                pos: u(r)?,
                item: u(r)?,
                tab: u(MAX_ITEMS * tab_stride)?,
                cos_g: z(r * half)?,
                sin_g: z(r * half)?,
                cos_s: z(r * half)?,
                sin_s: z(r * half)?,
            };
            let gs = if mimo_graph_enabled() && w >= 1 {
                let cap_stream = ctxs[gi].new_stream()?;
                let mut cap_k = Kernels::load(&ctxs[gi])?;
                cap_k.set_stream(cap_stream.clone());
                Some(GraphState { cap_stream, cap_k, graphs: HashMap::new(), warm: HashSet::new() })
            } else {
                None
            };
            let rank = Rank { mk, gm, token_embd, head, layers, k_pools: Vec::new(), v_pools: Vec::new(), sc, inp, gs };
            Ok((rank, free))
        })?;
        tracing::info!("MiMo: weights loaded on {w} GPU(s) in {:.1}s", t0.elapsed().as_secs_f64());

        // Paged KV (same block count on every rank; each rank stores only its own KV heads).
        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let bs = opts.kv_block_size.max(8);
        let bpe = kv_dtype.bytes_per_elem();
        let per_block: usize = (0..cfg.n_layers)
            .map(|il| {
                let (_, nkv) = local_heads(&cfg, il, w);
                bs * nkv * (cfg.head_dim_k + cfg.head_dim_v) * bpe
            })
            .sum();
        let min_free = loaded.iter().map(|l| l.1).min().unwrap_or(0);
        let reserve = 1usize << 30;
        let cap_free = min_free.saturating_sub(reserve);
        let budget =
            if opts.kv_bytes_budget > 0 { (opts.kv_bytes_budget as usize).min(cap_free) } else { cap_free / 2 };
        let want_blocks = (opts.max_context / bs + 1).max(64);
        let num_blocks = (budget / per_block.max(1)).clamp(64, want_blocks.max(64) * 16).min(1 << 20);
        let mut ranks: Vec<Rank> = loaded.into_iter().map(|l| l.0).collect();
        for (gi, rank) in ranks.iter_mut().enumerate() {
            let s = &tp.streams[gi];
            for il in 0..cfg.n_layers {
                let (_, nkv) = local_heads(&cfg, il, w);
                let phys = num_blocks + 1;
                rank.k_pools.push(s.alloc_zeros::<u8>(phys * bs * nkv * cfg.head_dim_k * bpe)?);
                rank.v_pools.push(s.alloc_zeros::<u8>(phys * bs * nkv * cfg.head_dim_v * bpe)?);
            }
        }
        tracing::info!(
            "MiMo: KV pool {num_blocks} blocks x {bs} per GPU ({:.2} GiB, {:?}); min free VRAM before KV {:.2} GiB",
            (num_blocks * per_block) as f64 / (1u64 << 30) as f64,
            kv_dtype,
            min_free as f64 / (1u64 << 30) as f64
        );
        let cells: Vec<SyncCell> =
            (0..w).map(|gi| Ok(SyncCell::new(tp.streams[gi].alloc_zeros::<f32>(r * h)?))).collect::<Result<_>>()?;
        let max_context = opts.max_context.min(cfg.max_context).max(1);
        Ok(Self {
            cfg,
            tp,
            ranks: ranks.into_iter().map(Mutex::new).collect(),
            cells,
            kv_dtype,
            block_size: bs,
            tab_stride,
            num_blocks,
            max_rows: r,
            max_context,
            _gguf: g,
        })
    }

    fn rope_tables(&self, pos: &[u32], base: f64) -> (Vec<f32>, Vec<f32>) {
        let half = self.cfg.rope_dim / 2;
        let mut cos = vec![0f32; pos.len() * half];
        let mut sin = vec![0f32; pos.len() * half];
        let inv: Vec<f64> = (0..half).map(|i| 1.0 / base.powf((2 * i) as f64 / self.cfg.rope_dim as f64)).collect();
        for (t, &p) in pos.iter().enumerate() {
            for (i, &f) in inv.iter().enumerate() {
                let a = p as f64 * f;
                cos[t * half + i] = a.cos() as f32;
                sin[t * half + i] = a.sin() as f32;
            }
        }
        (cos, sin)
    }

    /// Run one flat batch of `m <= max_rows` tokens on every rank (one thread per GPU). Rank 0 returns the
    /// `[rows.len() * vocab]` logits (device) and the greedy argmax of every requested row.
    fn run_batch(&self, b: &Batch<'_>) -> Result<BatchOut> {
        let cfg = &self.cfg;
        let w = self.tp.world();
        let m = b.tokens.len();
        let h = cfg.hidden;
        let (cg, sg) = self.rope_tables(b.pos, cfg.rope_base);
        let (cs, ss) = self.rope_tables(b.pos, cfg.rope_base_swa);
        // Runs of consecutive tokens of one sequence; a batch of single-token runs is the decode shape.
        let mut runs: Vec<(usize, usize, u32, u32)> = Vec::new();
        for i in 0..m {
            match runs.last_mut() {
                Some(r) if r.2 == b.item[i] && b.pos[i] == r.3 + r.1 as u32 => r.1 += 1,
                _ => runs.push((i, 1, b.item[i], b.pos[i])),
            }
        }
        let tile_on = std::env::var("TLLM_MIMO_TILE").map_or(true, |v| v != "0");
        let decode_shape = runs.iter().all(|r| r.1 == 1) || !tile_on;
        let runs = if decode_shape { Vec::new() } else { runs };
        let barrier = std::sync::Barrier::new(w);
        let (ctxs, streams, kernels, events) = (&self.tp.ctxs, &self.tp.streams, &self.tp.kernels, &*self.tp.events);
        let (ranks, cells) = (&self.ranks, &self.cells);
        let env = Env {
            cfg,
            w,
            kv_dtype: self.kv_dtype,
            bs: self.block_size as u32,
            stride: self.tab_stride as u32,
            runs,
            events,
            cells,
            barrier: &barrier,
        };
        let use_graph =
            mimo_graph_enabled() && decode_shape && m <= GRAPH_MAX_ROWS && !MIMO_GRAPH_BROKEN.load(Ordering::Relaxed);
        let outs = self.tp.pool.parallel_for(|gi| -> Result<BatchOut> {
            // SAFETY: bind this worker thread to its GPU context.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, thread context binding
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctxs[gi].cu_ctx());
            }
            let s = streams[gi].clone();
            let k = &kernels[gi];
            let mut guard = ranks[gi].lock().unwrap();
            let rank = &mut *guard;
            {
                let inp = &mut rank.inp;
                s.memcpy_htod(b.tokens, &mut inp.ids.slice_mut(0..m))?;
                s.memcpy_htod(b.slots, &mut inp.slots.slice_mut(0..m))?;
                s.memcpy_htod(b.pos, &mut inp.pos.slice_mut(0..m))?;
                s.memcpy_htod(b.item, &mut inp.item.slice_mut(0..m))?;
                s.memcpy_htod(b.tables, &mut inp.tab.slice_mut(0..b.tables.len()))?;
                s.memcpy_htod(&cg, &mut inp.cos_g.slice_mut(0..cg.len()))?;
                s.memcpy_htod(&sg, &mut inp.sin_g.slice_mut(0..sg.len()))?;
                s.memcpy_htod(&cs, &mut inp.cos_s.slice_mut(0..cs.len()))?;
                s.memcpy_htod(&ss, &mut inp.sin_s.slice_mut(0..ss.len()))?;
            }
            let mut ran = false;
            if use_graph {
                let mut gs = rank.gs.take().context("graph state")?;
                if !gs.graphs.contains_key(&m) && gs.warm.contains(&m) {
                    gs.cap_stream.join(&s)?;
                    gs.cap_stream.begin_capture(cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                    let r = rank.forward(&env, gi, &gs.cap_stream, &gs.cap_k, true, m);
                    let g = gs.cap_stream.end_capture(cu::CUgraphInstantiate_flags(0));
                    let g = match g {
                        Ok(Some(g)) => g.upload().map(|()| Some(g)),
                        other => other,
                    };
                    if w > 1 {
                        // Hold every rank until all graphs are instantiated and uploaded.
                        barrier.wait();
                    }
                    match (r, g) {
                        (Ok(()), Ok(Some(g))) => {
                            if gi == 0 {
                                tracing::info!("MiMo decode graph captured for m={m} ({} cached)", gs.graphs.len() + 1);
                            }
                            gs.graphs.insert(m, SendGraph(g));
                        }
                        (r, g) => {
                            tracing::warn!(gpu = gi, layers = ?r.err(), capture = ?g.err(), "MiMo graph capture failed; eager from now on");
                            MIMO_GRAPH_BROKEN.store(true, Ordering::Relaxed);
                        }
                    }
                }
                if let Some(g) = gs.graphs.get(&m) {
                    // SAFETY: the exec was instantiated for this GPU's context and is launched by this thread only.
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA graph launch
                    unsafe { cu::cuGraphLaunch(g.0.cu_graph_exec(), s.cu_stream()) }.result()?;
                    ran = true;
                } else {
                    gs.warm.insert(m);
                }
                rank.gs = Some(gs);
            }
            if !ran {
                rank.forward(&env, gi, &s, k, false, m)?;
            }
            let Rank { sc, head, .. } = rank;
            let Some((output, output_norm)) = head.as_ref() else {
                s.synchronize()?;
                return Ok(None);
            };
            if b.rows.is_empty() {
                s.synchronize()?;
                return Ok(None);
            }
            let n = b.rows.len();
            let mut xl = s.alloc_zeros::<f32>(n * h)?;
            for (i, &row) in b.rows.iter().enumerate() {
                s.memcpy_dtod(&sc.x.slice(row * h..(row + 1) * h), &mut xl.slice_mut(i * h..(i + 1) * h))?;
            }
            let mut xn = s.alloc_zeros::<f32>(n * h)?;
            k.rms_norm(&mut xn, &xl, output_norm, cfg.eps, n as u32, h as u32)?;
            let mut logits = s.alloc_zeros::<f32>(n * cfg.vocab)?;
            output.matmul(k, &mut logits, &xn, None, n as u32)?;
            let mut am = s.alloc_zeros::<u32>(n)?;
            k.argmax_rows(&mut am, &logits, n as u32, cfg.vocab as u32)?;
            let amh = s.clone_dtoh(&am)?;
            s.synchronize()?;
            Ok(Some((logits, amh)))
        })?;
        Ok(outs.into_iter().next().flatten())
    }

    fn run(&mut self, items: &[ForwardItem], greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let mut out: Vec<Option<StepLogits>> = vec![None; items.len()];
        let mut cursor: Vec<usize> = vec![0; items.len()];
        let bs = self.block_size;
        loop {
            let mut tokens = Vec::new();
            let mut pos = Vec::new();
            let mut slots = Vec::new();
            let mut item_of = Vec::new();
            let mut batch_items: Vec<usize> = Vec::new();
            let mut last_rows: Vec<(usize, usize)> = Vec::new();
            for (ii, it) in items.iter().enumerate() {
                if cursor[ii] >= it.tokens.len() {
                    continue;
                }
                let room = self.max_rows - tokens.len();
                if room == 0 || batch_items.len() >= MAX_ITEMS {
                    break;
                }
                let n = (it.tokens.len() - cursor[ii]).min(room);
                let bi = batch_items.len() as u32;
                batch_items.push(ii);
                for j in 0..n {
                    let p = it.start_pos + cursor[ii] + j;
                    let blk =
                        *it.block_table.get(p / bs).with_context(|| format!("block table too short for pos {p}"))?;
                    tokens.push(it.tokens[cursor[ii] + j]);
                    pos.push(p as u32);
                    slots.push(blk * bs as u32 + (p % bs) as u32);
                    item_of.push(bi);
                }
                cursor[ii] += n;
                if cursor[ii] == it.tokens.len() && it.need_logits {
                    last_rows.push((ii, tokens.len() - 1));
                }
            }
            if tokens.is_empty() {
                break;
            }
            let stride = self.tab_stride;
            let mut tables = vec![0u32; batch_items.len() * stride];
            for (bi, &ii) in batch_items.iter().enumerate() {
                let bt = &items[ii].block_table;
                ensure!(bt.len() <= stride, "block table of {} blocks exceeds the context cap of {stride}", bt.len());
                tables[bi * stride..bi * stride + bt.len()].copy_from_slice(bt);
            }
            for &t in &tokens {
                ensure!((t as usize) < self.cfg.vocab, "token {t} >= vocab {}", self.cfg.vocab);
            }
            let rows: Vec<usize> = last_rows.iter().map(|r| r.1).collect();
            let res = self.run_batch(&Batch {
                tokens: &tokens,
                pos: &pos,
                slots: &slots,
                item: &item_of,
                tables: &tables,
                rows: &rows,
            })?;
            if let Some((logits, amh)) = res {
                let v = self.cfg.vocab;
                let want_greedy: Vec<bool> =
                    last_rows.iter().map(|r| greedy.get(r.0).copied().unwrap_or(false)).collect();
                let host =
                    if want_greedy.iter().all(|&g| g) { Vec::new() } else { self.tp.streams[0].clone_dtoh(&logits)? };
                for (i, &(ii, _)) in last_rows.iter().enumerate() {
                    out[ii] = Some(if want_greedy[i] {
                        StepLogits::GreedyToken(amh[i])
                    } else {
                        StepLogits::Full(host[i * v..(i + 1) * v].to_vec())
                    });
                }
            }
        }
        let mut res = Vec::new();
        for (ii, it) in items.iter().enumerate() {
            if it.need_logits {
                res.push(out[ii].take().with_context(|| format!("item {ii} produced no logits"))?);
            }
        }
        Ok(res)
    }
}

impl Backend for MimoBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            num_kv_blocks: self.num_blocks,
            block_size: self.block_size,
            vocab: self.cfg.vocab,
            max_context: self.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let rows = self.run(items, &[])?;
        Ok(rows
            .into_iter()
            .map(|r| match r {
                StepLogits::Full(v) => v,
                StepLogits::GreedyToken(_) => unreachable!("full logits requested"),
            })
            .collect())
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        self.run(items, fast_greedy)
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("MiMo is a chat/completion model; use /v1/chat/completions")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;

    /// GPU: the tiled prefill attention must match the per-(token, head) reference kernel (sinks, GQA packing, sliding
    /// window, runs starting at a non-zero position).
    #[test]
    fn gpu_attn_tile_matches_reference() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_attn_tile_matches_reference: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let s = ctx.default_stream();
        let mk = MimoKernels::load(&s)?;
        let (hdk, hdv, bs) = (192usize, 128usize, 16usize);
        let mut seed = 0x1234_5678_u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        };
        for &(nq, nkv, window, pos0, len) in
            &[(16usize, 1usize, 0usize, 0usize, 37usize), (16, 2, 0, 0, 37), (16, 2, 12, 20, 45), (16, 1, 0, 33, 7)]
        {
            let total = pos0 + len;
            let nblk = total.div_ceil(bs) + 1;
            let bf = |x: f32| (x.to_bits() >> 16) as u16;
            let kdata: Vec<u16> = (0..nblk * bs * nkv * hdk).map(|_| bf(rnd() * 2.0)).collect();
            let vdata: Vec<u16> = (0..nblk * bs * nkv * hdv).map(|_| bf(rnd() * 2.0)).collect();
            let kb: Vec<u8> = kdata.iter().flat_map(|v| v.to_le_bytes()).collect();
            let vb: Vec<u8> = vdata.iter().flat_map(|v| v.to_le_bytes()).collect();
            let q: Vec<f32> = (0..len * nq * hdk).map(|_| rnd() * 2.0).collect();
            let sinks: Vec<f32> = (0..nq).map(|_| rnd() * 2.0).collect();
            let table: Vec<u32> = (0..nblk as u32).collect();
            let (k_pool, v_pool) = (s.clone_htod(&kb)?, s.clone_htod(&vb)?);
            let (qd, sk, tab) = (s.clone_htod(&q)?, s.clone_htod(&sinks)?, s.clone_htod(&table)?);
            let item = s.clone_htod(&vec![0u32; len])?;
            let pos: Vec<u32> = (0..len as u32).map(|i| pos0 as u32 + i).collect();
            let posd = s.clone_htod(&pos)?;
            let mut ref_out = s.alloc_zeros::<f32>(len * nq * hdv)?;
            let mut tile_out = s.alloc_zeros::<f32>(len * nq * hdv)?;
            let (mb, bsu, nqu, nkvu, hdku, hdvu, win, scale, dt) =
                (nblk as u32, bs as u32, nq as u32, nkv as u32, hdk as u32, hdv as u32, window as u32, 0.07f32, 1u32);
            {
                let mut lb = s.launch_builder(&mk.attn);
                lb.arg(&mut ref_out).arg(&qd).arg(&sk).arg(&k_pool).arg(&v_pool).arg(&tab).arg(&item).arg(&posd);
                lb.arg(&mb).arg(&bsu).arg(&nqu).arg(&nkvu).arg(&hdku).arg(&hdvu).arg(&win).arg(&scale).arg(&dt);
                // SAFETY: buffers sized above.
                unsafe { lb.launch(cfg1((len as u32, nqu), 128)) }?;
            }
            {
                let g = nq / nkv;
                let (p0, l32) = (pos0 as u32, len as u32);
                let mut lb = s.launch_builder(&mk.attn_tile);
                lb.arg(&mut tile_out).arg(&qd).arg(&sk).arg(&k_pool).arg(&v_pool).arg(&tab).arg(&p0).arg(&l32);
                lb.arg(&bsu).arg(&nqu).arg(&nkvu).arg(&hdku).arg(&hdvu).arg(&win).arg(&scale).arg(&dt);
                // SAFETY: as above.
                unsafe {
                    lb.launch(LaunchConfig {
                        grid_dim: (len.div_ceil(16 / g) as u32, nkvu, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }?;
            }
            let (a, b) = (s.clone_dtoh(&ref_out)?, s.clone_dtoh(&tile_out)?);
            let maxd = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let maxv = a.iter().map(|x| x.abs()).fold(0f32, f32::max);
            assert!(
                maxd < 2e-4 * maxv.max(1.0),
                "nq {nq} nkv {nkv} win {window} pos0 {pos0} len {len}: max diff {maxd} (max |ref| {maxv})"
            );
        }
        Ok(())
    }
}
