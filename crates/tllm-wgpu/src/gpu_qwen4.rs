//! GPU-resident single-command-buffer forward pass for Qwen4-35B-A3B (`qwen4exp`).
//!
//! One decode token, one prefill chunk or a speculative-verify wave is recorded into one command buffer:
//!
//! - hyper-connections (4 residual streams): a fused "fold previous block + per-stream RMS" kernel, the low-rank
//!   down / up matvecs and the sigmoid mix (`q4_hc_*`),
//! - Gated DeltaNet layers (private kernels: tiled value-head order `kh = vh % nk`, sigmoid output gate, merged
//!   qkv/z and beta/alpha rows),
//! - QSA attention layers (block pooling, indexer top-k, selected GQA attention with the sigmoid output gate),
//! - the n-gram PLE module (the table rows are gathered from the mmap on the host),
//! - the 256-expert MoE (router + job tables fused, expert-grouped prefill) and the sigmoid-gated shared expert,
//! - the hyper-connection head mix, LM head and optional GPU sampling.
//!
//! Unlike the Inkling graph the GPU copy of the KV / recurrent state is **authoritative** (no per-step readback):
//! `truncate_seq` restores a GPU-side recurrent snapshot taken before every forward (and every verify token).

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;

use crate::backend::{GpuExpertBank, WgpuAccel};
use crate::cpu::{CpuGgufBackend, InkWRef, Q4Desc, Q4Hc, Q4Layer, Q4Mix, Q4Moe};
use crate::gpu_decode::{
    check_kquant_align, f32_buf, scratch_buf, staging_buf, CopyParams, Pipes, Rec, ScaleParams, PARAM_SLOT,
    PARAM_SLOTS, SHARED_GATE_ADD_WGSL,
};
use crate::gpu_inkling::{ink_route_fused_wgsl, INK_GROUP_JOBS_WGSL};
use crate::gpu_qwen4_rec::{skip_set, BgCache, Q4Rec};
use crate::gpu_qwen4_shaders::*;
use crate::gpu_sample::{GpuSampler, SampleReq};
use crate::kquant_shaders::{q4_moe_decode_wgsl_with, QKind};
use crate::moe_shaders::{MoeCombineParams, MoeRouteParams, MulMatIdParams, MOE_JOB_STRIDE};
use crate::shaders::{tiled_workgroups, ElemParams, MatvecParams};
use crate::tile_gemm::TileRec;

/// Most positions one attention row may touch (`top_k + kpool`), bounded by the attention kernel's shared scores.
macro_rules! qdbg {
    ($($t:tt)*) => {{
        if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
            eprintln!("[qwen4] {}", stringify!($($t)*));
        }
        tracing::info!($($t)*);
    }};
}

const MAX_ATTN_LEN: usize = 2560;
/// Verify tokens per submission (the parameter ring bounds it further).
const MAX_WAVE_TOKENS: usize = 8;

fn snap_slots() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_WGPU_Q4_SNAPS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3))
}

struct Q4Pipes {
    expand: wgpu::ComputePipeline,
    mtp_in: wgpu::ComputePipeline,
    l_mtp_in: wgpu::BindGroupLayout,
    hc_in: wgpu::ComputePipeline,
    hc_act: wgpu::ComputePipeline,
    hc_mix: wgpu::ComputePipeline,
    dn_conv: wgpu::ComputePipeline,
    dn_step: wgpu::ComputePipeline,
    dn_gnorm: wgpu::ComputePipeline,
    ple_gate: wgpu::ComputePipeline,
    ple_conv: wgpu::ComputePipeline,
    q_prep: wgpu::ComputePipeline,
    k_prep: wgpu::ComputePipeline,
    pool: wgpu::ComputePipeline,
    select: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
    /// Decode Q8_0 matvec, one pipeline per threads-per-row `16 << i`.
    q8mv: Vec<wgpu::ComputePipeline>,
    /// Same with `silu(x * inv_hc)` applied to the input (hyper-connection up projection).
    q8mv_act: Vec<wgpu::ComputePipeline>,
    /// Fused `silu(gate) * up` Q8_0 matvec (shared expert).
    q8glu: Vec<wgpu::ComputePipeline>,
    route: wgpu::ComputePipeline,
    route_ser: wgpu::ComputePipeline,
    moe_final: wgpu::ComputePipeline,
    l_moe_final: wgpu::BindGroupLayout,
    group_jobs: wgpu::ComputePipeline,
    l_expand: wgpu::BindGroupLayout,
    l_hc_in: wgpu::BindGroupLayout,
    l_hc_act: wgpu::BindGroupLayout,
    l_hc_mix: wgpu::BindGroupLayout,
    l_dn_conv: wgpu::BindGroupLayout,
    l_dn_step: wgpu::BindGroupLayout,
    l_dn_gnorm: wgpu::BindGroupLayout,
    l_ple_gate: wgpu::BindGroupLayout,
    l_ple_conv: wgpu::BindGroupLayout,
    l_q_prep: wgpu::BindGroupLayout,
    l_k_prep: wgpu::BindGroupLayout,
    l_pool: wgpu::BindGroupLayout,
    l_select: wgpu::BindGroupLayout,
    l_attn: wgpu::BindGroupLayout,
    l_route: wgpu::BindGroupLayout,
    l_group_jobs: wgpu::BindGroupLayout,
}

impl Q4Pipes {
    fn new(device: &wgpu::Device, l_mv: &wgpu::BindGroupLayout, l_glu: &wgpu::BindGroupLayout) -> Self {
        // `spec`: one bool per storage binding (`true` = read-only); binding 0 is the uniform block.
        let layout = |label: &str, spec: &[bool]| {
            let mut entries = vec![wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }];
            for (i, &ro) in spec.iter().enumerate() {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: i as u32 + 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: ro },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
            }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
        };
        let make = |label: &str, wgsl: &str, l: &wgpu::BindGroupLayout| {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) },
            );
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(l)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let (t, f) = (true, false);
        let l_expand = layout("q4-expand", &[t, f]);
        let l_mtp_in = layout("q4-mtp-in", &[t, t, t, t, f]);
        let l_hc_in = layout("q4-hc-in", &[f, t, t, t, f]);
        let l_hc_act = layout("q4-hc-act", &[t, f, f]);
        let l_hc_mix = layout("q4-hc-mix", &[t, t, f]);
        let l_dn_conv = layout("q4-dn-conv", &[t, t, f, f]);
        let l_dn_step = layout("q4-dn-step", &[t, t, t, f, f]);
        let l_dn_gnorm = layout("q4-dn-gnorm", &[t, t, t, f]);
        let l_ple_gate = layout("q4-ple-gate", &[t, t, t, t, t, t, f, f]);
        let l_ple_conv = layout("q4-ple-conv", &[t, t, t, f]);
        let l_q_prep = layout("q4-q-prep", &[t, t, t, t, f]);
        let l_k_prep = layout("q4-k-prep", &[t, t, t, t, t, t, f]);
        let l_pool = layout("q4-pool", &[t, t, t, t, f]);
        let l_select = layout("q4-select", &[t, t, t, t, t, f, f]);
        let l_attn = layout("q4-attn", &[t, t, t, t, f]);
        let l_route = layout("q4-route", &[t, t, f, f, f, f]);
        let l_moe_final = layout("q4-moe-final", &[t, t, t, t, t, f]);
        let l_group_jobs = layout("q4-group-jobs", &[t, f, f, f]);
        let q8mv = (4..=8).map(|b| make("q4-q8mv", &q4_q8_matvec_wgsl(1 << b, 1, false), l_mv)).collect();
        let q8mv_act = (4..=8).map(|b| make("q4-q8mv-act", &q4_q8_matvec_wgsl(1 << b, 1, true), l_mv)).collect();
        let q8glu = (4..=8).map(|b| make("q4-q8glu", &q4_q8_glu_wgsl(1 << b), l_glu)).collect();
        Self {
            q8mv,
            q8mv_act,
            q8glu,
            expand: make("q4-expand", Q4_EXPAND_WGSL, &l_expand),
            mtp_in: make("q4-mtp-in", Q4_MTP_IN_WGSL, &l_mtp_in),
            l_mtp_in,
            hc_in: make("q4-hc-in", Q4_HC_IN_WGSL, &l_hc_in),
            hc_act: make("q4-hc-act", Q4_HC_ACT_WGSL, &l_hc_act),
            hc_mix: make("q4-hc-mix", Q4_HC_MIX_WGSL, &l_hc_mix),
            dn_conv: make("q4-dn-conv", Q4_DN_CONV_WGSL, &l_dn_conv),
            dn_step: make("q4-dn-step", Q4_DN_STEP_WGSL, &l_dn_step),
            dn_gnorm: make("q4-dn-gnorm", Q4_DN_GNORM_WGSL, &l_dn_gnorm),
            ple_gate: make("q4-ple-gate", Q4_PLE_GATE_WGSL, &l_ple_gate),
            ple_conv: make("q4-ple-conv", Q4_PLE_CONV_WGSL, &l_ple_conv),
            q_prep: make("q4-q-prep", Q4_Q_PREP_WGSL, &l_q_prep),
            k_prep: make("q4-k-prep", Q4_K_PREP_WGSL, &l_k_prep),
            pool: make("q4-pool", Q4_POOL_WGSL, &l_pool),
            select: make("q4-select", Q4_SELECT_WGSL, &l_select),
            attn: make("q4-attn", Q4_ATTN_WGSL, &l_attn),
            route: make("q4-route", Q4_ROUTE_WGSL, &l_route),
            moe_final: make("q4-moe-final", Q4_MOE_FINAL_WGSL, &l_moe_final),
            l_moe_final,
            route_ser: make("q4-route-ser", &ink_route_fused_wgsl(), &l_route),
            group_jobs: make("q4-group-jobs", INK_GROUP_JOBS_WGSL, &l_group_jobs),
            l_expand,
            l_hc_in,
            l_hc_act,
            l_hc_mix,
            l_dn_conv,
            l_dn_step,
            l_dn_gnorm,
            l_ple_gate,
            l_ple_conv,
            l_q_prep,
            l_k_prep,
            l_pool,
            l_select,
            l_attn,
            l_route,
            l_group_jobs,
        }
    }
}

/// Small per-layer constants uploaded once.
struct HcBuf {
    norm: wgpu::Buffer,
}

enum MixBuf {
    Lin { conv_w: wgpu::Buffer, adt: wgpu::Buffer, norm: wgpu::Buffer },
    Att { q_norm: wgpu::Buffer, k_norm: wgpu::Buffer, idx_q_norm: wgpu::Buffer, idx_k_norm: wgpu::Buffer },
}

struct PleBuf {
    nk: wgpu::Buffer,
    nq: wgpu::Buffer,
    nc: wgpu::Buffer,
    conv_w: wgpu::Buffer,
}

struct LayerBufs {
    attn_hc: HcBuf,
    ffn_hc: HcBuf,
    mix: MixBuf,
    ple: Option<PleBuf>,
    shared_gate: Option<wgpu::Buffer>,
}

struct SnapSlot {
    /// Position the snapshot restores (`usize::MAX` = empty).
    pos: usize,
    conv: Vec<Option<wgpu::Buffer>>,
    s: Vec<Option<wgpu::Buffer>>,
    ple: Option<wgpu::Buffer>,
}

struct GpuSeq {
    /// Per layer (attention only): `[cap][row]` rows of `[k | v | raw indexer key]`.
    kv: Vec<Option<wgpu::Buffer>>,
    /// Per layer (attention only): pooled indexer keys `[cap / kp + 1][idx_dim]`.
    pool: Vec<Option<wgpu::Buffer>>,
    /// Per layer (DeltaNet only): conv history and state matrix.
    conv: Vec<Option<wgpu::Buffer>>,
    s: Vec<Option<wgpu::Buffer>>,
    /// PLE conv history `[hist][hc * n]`.
    ple: Option<wgpu::Buffer>,
    snaps: Vec<SnapSlot>,
    snap_next: usize,
    cap: usize,
    len: usize,
    /// A truncate had no snapshot to restore: the recurrent state is gone.
    lost: Option<usize>,
}

/// GPU side of the in-file MTP head: its norms and constants (the weights live in `accel.weights`).
struct MtpGpu {
    layer: LayerBufs,
    head: HcBuf,
    enorm: wgpu::Buffer,
    hnorm: wgpu::Buffer,
}

/// Per-sequence MTP state. The MTP layer has its own KV cache (and pooled indexer keys) that holds, for every
/// position `< mtp_len`, the entry computed from the target's *real* hidden row. Target hidden rows (`h_nextn`, the
/// hc-wide residual before the output mixer) are exported by the target graph into `hrows`: row 0 is the carry
/// (`h` of position `wstart - 1`), row `1 + p - wstart` is the row of position `p` for `wstart <= p < wend`.
struct MtpSeq {
    kv: wgpu::Buffer,
    pool: wgpu::Buffer,
    cap: usize,
    hrows: wgpu::Buffer,
    /// The MTP layer's own previous output (`h` of the next draft step).
    hdraft: wgpu::Buffer,
    /// Token of every position the target has run (the catch-up feeds them again).
    toks: Vec<u32>,
    mtp_len: usize,
    wstart: usize,
    wend: usize,
    /// Row 0 of `hrows` holds `h(wstart - 1)` (or zeros for `wstart == 0`).
    carry_ok: bool,
    /// The hidden rows needed to catch the MTP KV up are gone: no more drafts for this sequence until position 0.
    broken: bool,
}

/// Activation scratch sized for `m_cap` tokens.
struct Scratch {
    m_cap: usize,
    /// MTP `eh_proj` input rows `[m * hc][2n]`.
    eh: wgpu::Buffer,
    emb: wgpu::Buffer,
    emb1: wgpu::Buffer,
    ple_emb: wgpu::Buffer,
    ple1: wgpu::Buffer,
    res: wgpu::Buffer,
    xn: wgpu::Buffer,
    li: wgpu::Buffer,
    lo: wgpu::Buffer,
    inj: wgpu::Buffer,
    gate: wgpu::Buffer,
    mixed: wgpu::Buffer,
    blk: wgpu::Buffer,
    qz: wgpu::Buffer,
    ba: wgpu::Buffer,
    cv: wgpu::Buffer,
    o: wgpu::Buffer,
    y: wgpu::Buffer,
    qfull: wgpu::Buffer,
    kall: wgpu::Buffer,
    vall: wgpu::Buffer,
    ik: wgpu::Buffer,
    iq: wgpu::Buffer,
    q: wgpu::Buffer,
    ao: wgpu::Buffer,
    sel: wgpu::Buffer,
    scores: wgpu::Buffer,
    pkey: wgpu::Buffer,
    pval: wgpu::Buffer,
    pgated: wgpu::Buffer,
    ppad: wgpu::Buffer,
    moe_logits: wgpu::Buffer,
    moe_route: wgpu::Buffer,
    moe_jobs: wgpu::Buffer,
    moe_jobs_dn: wgpu::Buffer,
    moe_args: wgpu::Buffer,
    route_hist: wgpu::Buffer,
    moe_g: wgpu::Buffer,
    moe_u: wgpu::Buffer,
    moe_mid: wgpu::Buffer,
    moe_fd: wgpu::Buffer,
    moe_out: wgpu::Buffer,
    sh_g: wgpu::Buffer,
    sh_u: wgpu::Buffer,
    sh_mid: wgpu::Buffer,
    sh_out: wgpu::Buffer,
    logits_one: wgpu::Buffer,
    logits: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
}

/// Static sizes derived from the model description.
struct Dims {
    n: usize,
    hc: usize,
    lr: usize,
    qkv: usize,
    v_dim: usize,
    q_all: usize,
    kv_part: usize,
    kv_row: usize,
    n_top: usize,
    sc_stride: usize,
    max_ff: usize,
    max_sff: usize,
    ple_dim: usize,
    ple_hist: usize,
    half: usize,
    conv_len: usize,
    s_len: usize,
    max_tokens: usize,
}

pub(crate) struct Qwen4GpuDecoder {
    desc: Q4Desc,
    dims: Dims,
    base: Pipes,
    ip: Q4Pipes,
    shared_gate_pipe: wgpu::ComputePipeline,
    /// Decode routed-expert kernels by (gate kind, up kind or `None`, threads per row).
    moe_pipes: HashMap<(tllm_gguf::GgmlType, Option<tllm_gguf::GgmlType>, u32), wgpu::ComputePipeline>,
    l_moe1: wgpu::BindGroupLayout,
    l_moe2: wgpu::BindGroupLayout,
    layers: Vec<LayerBufs>,
    head_hc: HcBuf,
    dummy: wgpu::Buffer,
    s: Scratch,
    params: wgpu::Buffer,
    seqs: HashMap<SeqId, GpuSeq>,
    chunk_cap: usize,
    wave_cap: usize,
    cos_tbl: wgpu::Buffer,
    sin_tbl: wgpu::Buffer,
    rope_cap: usize,
    sampler: Option<GpuSampler>,
    sample_req: Option<SampleReq>,
    sample_out: Option<SampleCandidates>,
    /// Bind groups of the recorded graph, reused across tokens (cleared whenever a buffer is (re)allocated).
    bg_cache: std::cell::RefCell<BgCache>,
    skip: std::cell::OnceCell<std::collections::HashSet<usize>>,
    /// The in-file MTP head, when its weights are fully resident.
    mtp: Option<MtpGpu>,
    mtp_seqs: HashMap<SeqId, MtpSeq>,
    /// MTP drafting is armed: the target graph exports its hidden rows and `mtp_draft` may run.
    mtp_on: bool,
    /// Most tokens one MTP round drafts (`TLLM_WGPU_MTP_DRAFT`, llama.cpp default 3).
    mtp_k: usize,
    /// Submit the graph every this many layers (`TLLM_Q4_FLUSH`, `0` = one submit per graph).
    flush_every: usize,
    no_q8mv: bool,
}

fn rd_buf(device: &wgpu::Device, label: &str, floats: usize) -> wgpu::Buffer {
    scratch_buf(device, label, floats.max(4))
}

fn check_buf_limit(bytes: usize, limit: u64, what: &str) -> Result<()> {
    if bytes as u64 > limit {
        bail!("Qwen4 GPU scratch {what} ({bytes} B) exceeds the adapter's max buffer ({limit} B)");
    }
    Ok(())
}

impl Scratch {
    fn allocate(device: &wgpu::Device, d: &Q4Desc, dm: &Dims, m: usize, wave_cap: usize) -> Self {
        let n = dm.n;
        let hcn = dm.hc * n;
        let b = |label: &str, floats: usize| rd_buf(device, label, floats);
        let topk = d.n_used;
        let ni = d.layers[0].attn_hc.n_inject;
        Self {
            m_cap: m,
            eh: b("q4_mtp_eh", if d.mtp.is_some() { m * dm.hc * 2 * n } else { 4 }),
            emb: b("q4_emb", m * n),
            emb1: b("q4_emb1", n),
            ple_emb: b("q4_ple_emb", m * dm.ple_dim),
            ple1: b("q4_ple1", dm.ple_dim),
            res: b("q4_res", m * hcn),
            xn: b("q4_xn", m * hcn),
            li: b("q4_li", m * (dm.lr + ni)),
            lo: b("q4_lo", m * dm.lr),
            inj: b("q4_inj", m * ni.max(dm.hc)),
            gate: b("q4_gate", m * hcn),
            mixed: b("q4_mixed", m * n),
            blk: b("q4_blk", m * n),
            qz: b("q4_qz", m * (dm.qkv + dm.v_dim)),
            ba: b("q4_ba", m * 2 * d.nv),
            cv: b("q4_cv", m * dm.qkv),
            o: b("q4_o", m * dm.v_dim),
            y: b("q4_y", m * dm.v_dim),
            qfull: b("q4_qfull", m * 2 * dm.q_all),
            kall: b("q4_kall", m * dm.kv_part),
            vall: b("q4_vall", m * dm.kv_part),
            ik: b("q4_ik", m * d.idx_dim),
            iq: b("q4_iq", m * d.idx_heads * d.idx_dim),
            q: b("q4_q", m * dm.q_all),
            ao: b("q4_ao", m * dm.q_all),
            sel: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("q4_sel"),
                size: ((m * dm.n_top.max(1) * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            scores: b("q4_scores", m * dm.sc_stride),
            pkey: b("q4_pkey", m * hcn),
            pval: b("q4_pval", m * n),
            pgated: b("q4_pgated", m * hcn),
            ppad: b("q4_ppad", (dm.ple_hist + m) * hcn),
            moe_logits: b("q4_moe_logits", m * d.n_experts),
            moe_route: b("q4_moe_route", m * topk * 2),
            moe_jobs: b("q4_moe_jobs", m * topk * MOE_JOB_STRIDE),
            moe_jobs_dn: b("q4_moe_jobs_dn", m * topk * MOE_JOB_STRIDE),
            moe_args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("q4_moe_args"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            route_hist: b("q4_route_hist", (d.layers.len() + 1) * topk),
            moe_g: b("q4_moe_g", m * topk * dm.max_ff),
            moe_u: b("q4_moe_u", m * topk * dm.max_ff),
            moe_mid: b("q4_moe_mid", m * topk * dm.max_ff),
            moe_fd: b("q4_moe_fd", m * topk * n),
            moe_out: b("q4_moe_out", m * n),
            sh_g: b("q4_sh_g", m * dm.max_sff),
            sh_u: b("q4_sh_u", m * dm.max_sff),
            sh_mid: b("q4_sh_mid", m * dm.max_sff),
            sh_out: b("q4_sh_out", m * n),
            logits_one: b("q4_logits_one", d.vocab),
            logits: b("q4_logits", wave_cap * d.vocab),
            staging_logits: staging_buf(device, "q4_staging_logits", wave_cap * d.vocab),
        }
    }
}

fn read_staging(device: &wgpu::Device, bufs: &[(&wgpu::Buffer, usize)]) -> Result<Vec<Vec<f32>>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut pending = 0usize;
    for (i, (b, floats)) in bufs.iter().enumerate() {
        if *floats == 0 {
            continue;
        }
        let tx = tx.clone();
        b.slice(..(*floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send((i, res));
        });
        pending += 1;
    }
    crate::profile::wait(device);
    for _ in 0..pending {
        let (i, res) = rx.recv().context("wgpu map channel closed")?;
        res.with_context(|| format!("mapping qwen4 readback {i}"))?;
    }
    let mut out = Vec::with_capacity(bufs.len());
    for (b, floats) in bufs {
        if *floats == 0 {
            out.push(Vec::new());
            continue;
        }
        let v: Vec<f32> = bytemuck::cast_slice(&b.slice(..(*floats * 4) as u64).get_mapped_range()).to_vec();
        b.unmap();
        out.push(v);
    }
    Ok(out)
}

fn rope_tables(half: usize, n_rot: usize, base: f64, cap: usize) -> (Vec<f32>, Vec<f32>) {
    let mut c = vec![0.0f32; cap * half.max(1)];
    let mut s = vec![0.0f32; cap * half.max(1)];
    for pos in 0..cap {
        for i in 0..half {
            let inv = 1.0 / base.powf((2 * i) as f64 / n_rot as f64);
            let ang = pos as f64 * inv;
            c[pos * half + i] = ang.cos() as f32;
            s[pos * half + i] = ang.sin() as f32;
        }
    }
    (c, s)
}

/// Threads per output row of the decode Q8_0 matvec: the smallest power of two (16..=256) that gives >= 256 workgroups,
/// never more than one thread per 8 weights.
fn q8_threads(n_in: usize, n_out: usize) -> usize {
    let mut t = 16usize;
    while t < 256 && (n_out * t).div_ceil(256) < 256 {
        t *= 2;
    }
    t.min(((n_in / 32) * 4).max(16))
}

/// Threads per output row of the decode expert kernels (measured on an RTX A5000: few for the wide gate/up rows,
/// eight for the 512-wide down rows).
fn moe_threads(n_in: usize) -> u32 {
    if n_in >= 2048 {
        4
    } else {
        8
    }
}

/// Page the host-side tables (n-gram PLE table, token embeddings) in from a background thread at load: their rows are
/// gathered on the CPU every token, and a cold mmap page costs a disk read in the middle of decoding (run-to-run swings
/// of 3x). `TLLM_Q4_PREFAULT=0` disables it.
fn prefault_mmap_tensors(inner: &CpuGgufBackend) {
    if std::env::var("TLLM_Q4_PREFAULT").is_ok_and(|v| v == "0") {
        return;
    }
    let gguf = std::sync::Arc::clone(&inner.gguf);
    let _ = std::thread::Builder::new().name("q4-prefault".into()).spawn(move || {
        let t0 = std::time::Instant::now();
        let mut total = 0usize;
        let mut sink = 0u8;
        for name in ["token_embd.weight", "per_layer_token_embd.weight"] {
            let Ok(t) = gguf.tensor(name) else { continue };
            let Ok(bytes) = gguf.tensor_bytes(t) else { continue };
            gguf.prefetch(t, 0, bytes.len());
            for chunk in bytes.chunks(64 << 20) {
                for i in (0..chunk.len()).step_by(4096) {
                    sink = sink.wrapping_add(chunk[i]);
                }
            }
            total += bytes.len();
        }
        std::hint::black_box(sink);
        tracing::info!(mb = total >> 20, secs = t0.elapsed().as_secs_f32(), "Qwen4 host tables prefaulted");
    });
}

impl Qwen4GpuDecoder {
    /// Build the graph when every weight it needs is resident in VRAM (dense weights and all routed experts in
    /// single-chunk banks). Returns `None` (per-op path) otherwise.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some()
            || std::env::var_os("TLLM_WGPU_NO_QWEN4_GRAPH").is_some()
        {
            return None;
        }
        let desc = inner.q4_desc()?;
        prefault_mmap_tensors(inner);
        let device = &accel.device;
        let n = desc.hidden;
        let hc = desc.hc;
        let hd = desc.head_dim;
        let reject = |why: &str| {
            if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                eprintln!("[qwen4] disabled: {why}");
            }
            tracing::info!("Qwen4 GPU graph disabled: {why}");
        };
        if desc.layers.is_empty() || hc == 0 || desc.d_conv < 2 || desc.d_head == 0 {
            reject("unsupported geometry");
            return None;
        }
        if hd > 256
            || desc.idx_dim > 256
            || desc.idx_heads * desc.idx_dim > 1024
            || desc.d_head > 256
            || !desc.d_head.is_multiple_of(4)
            || desc.n_rot == 0
            || !desc.n_rot.is_multiple_of(2)
            || desc.n_rot > hd
            || desc.n_q == 0
            || desc.n_kv == 0
            || !desc.n_q.is_multiple_of(desc.n_kv)
            || desc.nk == 0
            || desc.nv == 0
        {
            reject("unsupported head dimensions");
            return None;
        }
        let kp = desc.kpool;
        let has_attn = desc.layers.iter().any(|l| matches!(l.mix, Q4Mix::Att { .. }));
        if has_attn
            && (kp == 0
                || desc.idx_dim == 0
                || desc.n_rot > desc.idx_dim
                || !desc.top_k.is_multiple_of(kp)
                || desc.top_k + kp > MAX_ATTN_LEN)
        {
            reject("unsupported indexer geometry");
            return None;
        }
        let qkv = 2 * desc.nk * desc.d_head + desc.nv * desc.d_head;
        let v_dim = desc.nv * desc.d_head;
        let ple_dim = desc.ple.as_ref().map_or(0, |p| p.n_heads() * p.head_dim);
        let ple_hist = desc.ple.as_ref().map_or(0, |p| (p.conv_k - 1) * p.ngram);

        let check_w = |w: &InkWRef, is_head: bool| -> bool {
            let Some(gw) = accel.weights.get(&w.name) else {
                if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                    eprintln!("[qwen4] not resident: {}", w.name);
                }
                return false;
            };
            if !is_head && gw.chunks.len() != 1 {
                qdbg!(tensor = %w.name, "Qwen4 GPU graph disabled: chunked weight");
                return false;
            }
            accel.pipelines.matvec_pipeline_for(gw.ty, w.n_in).is_some() && check_kquant_align(gw.ty, w.n_in)
        };
        let check_hc = |h: &Q4Hc, head: bool| -> bool {
            h.norm.len() == hc * n
                && h.down.n_in == hc * n
                && h.down.n_out == h.lr + h.n_inject
                && h.up.n_in == h.lr
                && h.up.n_out == hc * n
                && (h.n_inject == hc || (head && h.n_inject == 0))
                && check_w(&h.down, false)
                && check_w(&h.up, false)
        };
        if desc.lm_head.n_in != n || desc.lm_head.n_out != desc.vocab || !check_w(&desc.lm_head, true) {
            reject("LM head");
            return None;
        }
        if !check_hc(&desc.head, true) {
            reject("output hyper-connection head");
            return None;
        }
        let mut max_ff = 1usize;
        let mut max_sff = 1usize;
        // The MTP layer (checked last) disables only MTP when it fails; any other layer disables the graph.
        let mut mtp_ok = desc.mtp.is_some();
        let all_layers: Vec<(usize, &Q4Layer, bool)> = desc
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| (i, l, false))
            .chain(desc.mtp.iter().map(|m| (desc.layers.len(), &m.layer, true)))
            .collect();
        for (il, l, is_mtp) in all_layers {
            if is_mtp && !mtp_ok {
                break;
            }
            let mut ok = check_hc(&l.attn_hc, false) && check_hc(&l.ffn_hc, false);
            match &l.mix {
                Q4Mix::Lin { qkv_z, ba, conv_w, adt, norm, out } => {
                    ok &= qkv_z.n_out == qkv + v_dim
                        && qkv_z.n_in == n
                        && ba.n_out == 2 * desc.nv
                        && out.n_in == v_dim
                        && out.n_out == n
                        && conv_w.len() >= qkv * desc.d_conv
                        && adt.len() == 2 * desc.nv
                        && norm.len() >= desc.d_head
                        && check_w(qkv_z, false)
                        && check_w(ba, false)
                        && check_w(out, false);
                }
                Q4Mix::Att { wq, wk, wv, wo, q_norm, k_norm, idx } => {
                    let Some((iqp, ikp, iqn, ikn)) = idx else {
                        if is_mtp {
                            mtp_ok = false;
                            break;
                        }
                        reject("attention layer without an indexer");
                        return None;
                    };
                    ok &= wq.n_out == desc.n_q * hd * 2
                        && wk.n_out == desc.n_kv * hd
                        && wv.n_out == desc.n_kv * hd
                        && wo.n_in == desc.n_q * hd
                        && wo.n_out == n
                        && q_norm.len() >= hd
                        && k_norm.len() >= hd
                        && iqp.n_out == desc.idx_heads * desc.idx_dim
                        && ikp.n_out == desc.idx_dim
                        && iqn.len() >= desc.idx_dim
                        && ikn.len() >= desc.idx_dim
                        && [wq, wk, wv, wo, iqp, ikp].iter().all(|w| check_w(w, false));
                }
            }
            if let Some(p) = &l.ple {
                ok &= desc.ple.is_some()
                    && p.key.n_out == hc * n
                    && p.key.n_in == ple_dim
                    && p.value.n_out == n
                    && p.value.n_in == ple_dim
                    && p.norm_key.len() == hc * n
                    && p.norm_query.len() == hc * n
                    && p.norm_conv.len() == hc * n
                    && check_w(&p.key, false)
                    && check_w(&p.value, false);
            }
            let m = &l.moe;
            ok &= m.router.n_out == desc.n_experts && m.router.n_in == n && check_w(&m.router, false);
            let mut banks_ok = true;
            for name in [&m.gate, &m.up, &m.down] {
                match accel.expert_banks.get(name) {
                    Some(b)
                        if b.chunks.len() == 1
                            && b.n_vram_experts >= desc.n_experts
                            && accel.pipelines.moe.mul_mat_id_pipeline_for(b.ty, b.n_in).is_some()
                            && check_kquant_align(b.ty, b.n_in) => {}
                    _ => {
                        if is_mtp {
                            qdbg!(bank = %name, "Qwen4 MTP disabled: expert bank not fully resident");
                            banks_ok = false;
                            break;
                        }
                        qdbg!(layer = il, bank = %name, "Qwen4 GPU graph disabled: expert bank not fully resident");
                        return None;
                    }
                }
            }
            if !banks_ok {
                mtp_ok = false;
                break;
            }
            let (g, u, dn) = (&accel.expert_banks[&m.gate], &accel.expert_banks[&m.up], &accel.expert_banks[&m.down]);
            ok &= g.n_out == m.n_ff && u.n_out == m.n_ff && g.n_in == n && dn.n_in == m.n_ff && dn.n_out == n;
            if let Some((sg, su, sd, gw)) = &m.shared {
                ok &= gw.len() >= n
                    && sg.n_in == n
                    && su.n_in == n
                    && sg.n_out == su.n_out
                    && sd.n_in == sg.n_out
                    && sd.n_out == n
                    && [sg, su, sd].iter().all(|w| check_w(w, false));
            }
            if is_mtp {
                if !ok || desc.n_used == 0 || desc.n_used > desc.n_experts {
                    qdbg!("Qwen4 MTP disabled: layer checks failed");
                    mtp_ok = false;
                }
            } else {
                if !ok {
                    qdbg!(layer = il, "Qwen4 GPU graph disabled: layer checks failed");
                }
                if !ok || desc.n_used == 0 || desc.n_used > desc.n_experts || desc.n_experts > 1024 {
                    qdbg!(layer = il, "Qwen4 GPU graph disabled: unexpected tensor shapes");
                    return None;
                }
            }
            if !is_mtp || mtp_ok {
                max_ff = max_ff.max(m.n_ff);
                if let Some((sg, ..)) = &m.shared {
                    max_sff = max_sff.max(sg.n_out);
                }
            }
        }
        if let Some(mt) = desc.mtp.as_ref().filter(|_| mtp_ok) {
            let eh_ok = mt.eh_proj.n_in == 2 * n
                && mt.eh_proj.n_out == n
                && mt.enorm.len() == n
                && mt.hnorm.len() == hc * n
                && check_w(&mt.eh_proj, false)
                && check_hc(&mt.head, true);
            if !eh_ok {
                qdbg!("Qwen4 MTP disabled: eh_proj / output mixer checks failed");
                mtp_ok = false;
            }
        }
        let mtp_ok = mtp_ok && desc.mtp.is_some() && !std::env::var_os("TLLM_WGPU_NO_MTP").is_some_and(|v| v == "1");

        let kv_part = desc.n_kv * hd;
        let kv_row = 2 * kv_part + desc.idx_dim;
        let max_tokens = {
            let by_buf = accel.max_single_buf as usize / (kv_row * 4).max(1);
            desc.max_context.max(1).min(by_buf).min(1 << 20)
        };
        if max_tokens < 64 {
            reject("KV buffer limit");
            return None;
        }
        let n_top = desc.top_k.checked_div(kp).unwrap_or(0);
        let sc_stride = max_tokens.checked_div(kp).map_or(1, |v| v + 2);
        let half = desc.n_rot / 2;
        let dims = Dims {
            n,
            hc,
            lr: desc.layers[0].attn_hc.lr,
            qkv,
            v_dim,
            q_all: desc.n_q * hd,
            kv_part,
            kv_row,
            n_top,
            sc_stride,
            max_ff,
            max_sff,
            ple_dim,
            ple_hist,
            half,
            conv_len: (desc.d_conv - 1) * qkv,
            s_len: desc.nv * desc.d_head * desc.d_head,
            max_tokens,
        };
        let lim = accel.max_single_buf as usize;
        if desc.vocab * 4 > lim || dims.s_len * 4 > lim {
            reject("buffer limits");
            return None;
        }
        let per_tok = [
            sc_stride * 4,
            hc * n * 4,
            desc.n_used * n * 4,
            desc.n_used * max_ff * 4,
            (dims.qkv + dims.v_dim) * 4,
            desc.n_experts * 4,
        ]
        .into_iter()
        .max()
        .unwrap_or(4);
        let chunk_cap = crate::gpu_decode::prefill_chunk().min((lim / per_tok.max(1)).max(1)).min(512);
        let wave_cap = MAX_WAVE_TOKENS.min(chunk_cap).min((lim / (desc.vocab * 4)).max(1));

        let fb = |label: &str, v: &[f32]| f32_buf(device, label, v);
        let hcb = |h: &Q4Hc| HcBuf { norm: fb("q4_hc_norm", &h.norm) };
        let mk_lb = |l: &Q4Layer| LayerBufs {
            attn_hc: hcb(&l.attn_hc),
            ffn_hc: hcb(&l.ffn_hc),
            mix: match &l.mix {
                Q4Mix::Lin { conv_w, adt, norm, .. } => MixBuf::Lin {
                    conv_w: fb("q4_conv_w", conv_w),
                    adt: fb("q4_adt", adt),
                    norm: fb("q4_dn_norm", norm),
                },
                Q4Mix::Att { q_norm, k_norm, idx, .. } => {
                    let (_, _, iq, ik) = idx.as_ref().expect("checked above");
                    MixBuf::Att {
                        q_norm: fb("q4_q_norm", q_norm),
                        k_norm: fb("q4_k_norm", k_norm),
                        idx_q_norm: fb("q4_idx_q_norm", iq),
                        idx_k_norm: fb("q4_idx_k_norm", ik),
                    }
                }
            },
            ple: l.ple.as_ref().map(|p| PleBuf {
                nk: fb("q4_ple_nk", &p.norm_key),
                nq: fb("q4_ple_nq", &p.norm_query),
                nc: fb("q4_ple_nc", &p.norm_conv),
                conv_w: fb("q4_ple_conv_w", &p.conv_w),
            }),
            shared_gate: l.moe.shared.as_ref().map(|(_, _, _, g)| fb("q4_shared_gate", g)),
        };
        let layers: Vec<LayerBufs> = desc.layers.iter().map(mk_lb).collect();
        let mtp = desc.mtp.as_ref().filter(|_| mtp_ok).map(|m| MtpGpu {
            layer: mk_lb(&m.layer),
            head: hcb(&m.head),
            enorm: fb("q4_mtp_enorm", &m.enorm),
            hnorm: fb("q4_mtp_hnorm", &m.hnorm),
        });
        let head_hc = hcb(&desc.head);
        let dummy = fb("q4_dummy", &[0.0; 4]);
        let s = Scratch::allocate(device, &desc, &dims, 1, 1);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("q4_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shared_gate_pipe = {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor {
                    label: Some("q4-shared-gate"),
                    source: wgpu::ShaderSource::Wgsl(SHARED_GATE_ADD_WGSL.into()),
                },
            );
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("q4-shared-gate"),
                bind_group_layouts: &[Some(&accel.pipelines.layout_ro3_rw)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("q4-shared-gate"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let moe_layout = |two: bool| {
            let n = if two { 5u32 } else { 4 };
            let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..=n)
                .map(|i| wgpu::BindGroupLayoutEntry {
                    binding: i,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if i == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage { read_only: i != n }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("q4-moe"), entries: &entries })
        };
        let (l_moe1, l_moe2) = (moe_layout(false), moe_layout(true));
        let mut moe_pipes = HashMap::new();
        if std::env::var_os("TLLM_Q4_NO_MOE_DECODE").is_none() {
            for l in desc.layers.iter().chain(desc.mtp.iter().filter(|_| mtp.is_some()).map(|m| &m.layer)) {
                let (Some(g), Some(u), Some(d)) = (
                    accel.expert_banks.get(&l.moe.gate),
                    accel.expert_banks.get(&l.moe.up),
                    accel.expert_banks.get(&l.moe.down),
                ) else {
                    continue;
                };
                let kind = |b: &GpuExpertBank| QKind::from_ggml(b.ty, b.n_in).filter(|k| k.q4_moe_ok());
                let (Some(kg), Some(ku), Some(kd)) = (kind(g), kind(u), kind(d)) else { continue };
                for (a, b, bank, ka, kb) in [(g.ty, Some(u.ty), g, kg, Some(ku)), (d.ty, None, d, kd, None)] {
                    let t = moe_threads(bank.n_in);
                    moe_pipes.entry((a, b, t)).or_insert_with(|| {
                        let module = crate::device::create_module(
                            device,
                            wgpu::ShaderModuleDescriptor {
                                label: Some("q4-moe"),
                                source: wgpu::ShaderSource::Wgsl(
                                    q4_moe_decode_wgsl_with(ka, kb, t, accel.pipelines.sg.is_some()).into(),
                                ),
                            },
                        );
                        let lay = if kb.is_some() { &l_moe2 } else { &l_moe1 };
                        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("q4-moe"),
                            bind_group_layouts: &[Some(lay)],
                            immediate_size: 0,
                        });
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("q4-moe"),
                            layout: Some(&pl),
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            cache: None,
                        })
                    });
                }
            }
        }
        let (c0, s0) = rope_tables(half, desc.n_rot, desc.rope_base, 64);
        Some(Self {
            moe_pipes,
            l_moe1,
            l_moe2,
            dims,
            base: Pipes::new(device),
            ip: Q4Pipes::new(device, &accel.pipelines.layout_ro_ro_rw, &accel.pipelines.layout_ro3_rw),
            shared_gate_pipe,
            layers,
            mtp,
            mtp_seqs: HashMap::new(),
            mtp_on: false,
            mtp_k: std::env::var("TLLM_WGPU_MTP_DRAFT")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(3)
                .clamp(1, wave_cap.saturating_sub(1).max(1)),
            head_hc,
            dummy,
            s,
            params,
            seqs: HashMap::new(),
            chunk_cap,
            wave_cap,
            cos_tbl: f32_buf(device, "q4_cos", &c0),
            sin_tbl: f32_buf(device, "q4_sin", &s0),
            rope_cap: 64,
            sampler: GpuSampler::supports(desc.vocab_unpadded, accel.max_single_buf)
                .then(|| GpuSampler::new(device, desc.vocab_unpadded)),
            sample_req: None,
            sample_out: None,
            bg_cache: std::cell::RefCell::new(HashMap::new()),
            skip: std::cell::OnceCell::new(),
            no_q8mv: std::env::var_os("TLLM_Q4_NO_Q8MV").is_some(),
            flush_every: std::env::var("TLLM_Q4_FLUSH").ok().and_then(|v| v.parse::<usize>().ok()).map_or_else(
                || if crate::metal_mem::recommended_working_set(device).is_some() { usize::MAX } else { 8 },
                |v| {
                    if v == 0 {
                        usize::MAX
                    } else {
                        v
                    }
                },
            ),
            desc,
        })
    }

    pub(crate) fn can_sample(&self) -> bool {
        self.sampler.is_some()
    }

    pub(crate) fn set_sample_request(&mut self, req: Option<SampleReq>) {
        self.sample_req = req;
        self.sample_out = None;
    }

    pub(crate) fn take_sample_result(&mut self) -> Option<SampleCandidates> {
        self.sample_req = None;
        self.sample_out.take()
    }

    pub(crate) fn read_logits_row(&self, accel: &WgpuAccel) -> Result<Vec<f32>> {
        let n = self.desc.vocab_unpadded;
        let mut enc =
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_logits_row") });
        enc.copy_buffer_to_buffer(&self.s.logits, 0, &self.s.staging_logits, 0, (n * 4) as u64);
        accel.queue.submit(Some(enc.finish()));
        Ok(read_staging(&accel.device, &[(&self.s.staging_logits, n)])?.remove(0))
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.bg_cache.get_mut().clear();
        self.seqs.remove(&seq);
        self.mtp_seqs.remove(&seq);
    }

    /// The MTP state follows a target rollback: hidden rows and KV past `new_len` are stale.
    fn mtp_truncate(&mut self, seq: SeqId, new_len: usize) {
        let Some(ms) = self.mtp_seqs.get_mut(&seq) else { return };
        if new_len == 0 {
            // Back to a fresh sequence (the carry row is zeros again).
            ms.toks.clear();
            ms.mtp_len = 0;
            ms.wstart = 0;
            ms.wend = 0;
            ms.carry_ok = true;
            ms.broken = false;
            return;
        }
        ms.toks.truncate(new_len);
        ms.mtp_len = ms.mtp_len.min(new_len);
        if new_len < ms.wstart {
            // The window (and its carry row) lies beyond the rollback point.
            ms.wstart = new_len;
            ms.wend = new_len;
            ms.carry_ok = false;
        } else {
            ms.wend = ms.wend.min(new_len);
        }
    }

    /// Roll the GPU state back to `new_len`: attention caches only need the length, the recurrent state comes from
    /// the snapshot taken before the forward that started at `new_len`.
    pub(crate) fn truncate_seq(&mut self, accel: &WgpuAccel, seq: SeqId, new_len: usize) {
        let Some(gs) = self.seqs.get_mut(&seq) else { return };
        if new_len >= gs.len {
            return;
        }
        let device = &accel.device;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_truncate") });
        if new_len == 0 {
            for b in gs.conv.iter().chain(gs.s.iter()).flatten().chain(gs.ple.iter()) {
                enc.clear_buffer(b, 0, None);
            }
            for sn in &mut gs.snaps {
                sn.pos = usize::MAX;
            }
            gs.lost = None;
        } else if let Some(si) = gs.snaps.iter().position(|sn| sn.pos == new_len) {
            let sn = &gs.snaps[si];
            let pairs =
                gs.conv.iter().zip(&sn.conv).chain(gs.s.iter().zip(&sn.s)).chain(std::iter::once((&gs.ple, &sn.ple)));
            for (dst, src) in pairs {
                if let (Some(d), Some(s)) = (dst, src) {
                    enc.copy_buffer_to_buffer(s, 0, d, 0, d.size());
                }
            }
            for sn in &mut gs.snaps {
                if sn.pos != usize::MAX && sn.pos > new_len {
                    sn.pos = usize::MAX;
                }
            }
            gs.lost = None;
        } else {
            tracing::warn!(new_len, "no recurrent snapshot at the truncate point; the GPU state is lost");
            gs.lost = Some(new_len);
        }
        crate::profile::submit(&accel.queue, enc.finish());
        gs.len = new_len;
        self.mtp_truncate(seq, new_len);
    }

    fn ensure_scratch(&mut self, accel: &WgpuAccel, m: usize) -> Result<()> {
        if self.s.m_cap >= m {
            return Ok(());
        }
        let new_m = m.next_power_of_two().min(self.chunk_cap.max(m));
        let lim = accel.max_single_buf;
        let d = &self.desc;
        let dm = &self.dims;
        check_buf_limit(new_m * dm.sc_stride * 4, lim, "indexer scores")?;
        check_buf_limit(new_m * dm.hc * dm.n * 4, lim, "residual streams")?;
        check_buf_limit(new_m * d.n_used * dm.n * 4, lim, "moe down")?;
        self.s = Scratch::allocate(&accel.device, &self.desc, &self.dims, new_m, self.wave_cap);
        self.bg_cache.get_mut().clear();
        Ok(())
    }

    fn ensure_seq(&mut self, accel: &WgpuAccel, seq: SeqId, need: usize) -> Result<()> {
        if need > self.dims.max_tokens {
            bail!("context {need} exceeds the GPU KV buffer limit ({} tokens)", self.dims.max_tokens);
        }
        let device = &accel.device;
        let desc = &self.desc;
        let dm = &self.dims;
        let n_layers = desc.layers.len();
        let hcn = dm.hc * dm.n;
        let kp = desc.kpool.max(1);
        let is_att: Vec<bool> = desc.layers.iter().map(|l| matches!(l.mix, Q4Mix::Att { .. })).collect();
        let entry = self.seqs.entry(seq).or_insert_with(|| {
            let mk = |on: bool, f: usize| on.then(|| scratch_buf(device, "q4_state", f));
            let snaps = (0..snap_slots())
                .map(|_| SnapSlot {
                    pos: usize::MAX,
                    conv: is_att.iter().map(|&a| mk(!a, dm.conv_len)).collect(),
                    s: is_att.iter().map(|&a| mk(!a, dm.s_len)).collect(),
                    ple: (dm.ple_hist > 0).then(|| scratch_buf(device, "q4_snap_ple", dm.ple_hist * hcn)),
                })
                .collect();
            GpuSeq {
                kv: vec![None; n_layers],
                pool: vec![None; n_layers],
                conv: is_att.iter().map(|&a| mk(!a, dm.conv_len)).collect(),
                s: is_att.iter().map(|&a| mk(!a, dm.s_len)).collect(),
                ple: (dm.ple_hist > 0).then(|| scratch_buf(device, "q4_ple_hist", dm.ple_hist * hcn)),
                snaps,
                snap_next: 0,
                cap: 0,
                len: 0,
                lost: None,
            }
        });
        if entry.cap >= need {
            return Ok(());
        }
        let new_cap = need.next_power_of_two().max(512).min(dm.max_tokens.max(need));
        let mkbuf = |floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("q4_kv"),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_kv_grow") });
        let mut copied = false;
        for il in 0..n_layers {
            if !is_att[il] {
                continue;
            }
            let nk = mkbuf(new_cap * dm.kv_row);
            let np = mkbuf((new_cap / kp + 2) * desc.idx_dim);
            if entry.len > 0 {
                if let Some(old) = &entry.kv[il] {
                    enc.copy_buffer_to_buffer(old, 0, &nk, 0, (entry.len * dm.kv_row * 4) as u64);
                    copied = true;
                }
                if let Some(old) = &entry.pool[il] {
                    enc.copy_buffer_to_buffer(old, 0, &np, 0, ((entry.len / kp) * desc.idx_dim * 4) as u64);
                    copied = true;
                }
            }
            entry.kv[il] = Some(nk);
            entry.pool[il] = Some(np);
        }
        if copied {
            crate::profile::submit(&accel.queue, enc.finish());
        }
        entry.cap = new_cap;
        self.bg_cache.get_mut().clear();
        // RoPE tables cover every position (and block start) up to the capacity.
        if self.rope_cap < new_cap {
            let (c, s) = rope_tables(dm.half, desc.n_rot, desc.rope_base, new_cap);
            self.cos_tbl = f32_buf(device, "q4_cos", &c);
            self.sin_tbl = f32_buf(device, "q4_sin", &s);
            self.rope_cap = new_cap;
        }
        Ok(())
    }

    /// Forward `tokens` on the GPU. Returns the logit rows (`vocab_unpadded` wide): the last token's row for
    /// `need_logits && !all_logits`, or one row per token for `all_logits` (verify).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tokens(
        &mut self,
        inner: &mut CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_logits: bool,
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        let per_token = all_logits && need_logits && tokens.len() > 1;
        let mut out = Vec::new();
        let mut off = 0usize;
        let n_dim = self.desc.hidden;
        while off < tokens.len() {
            let cap = if per_token { self.wave_cap } else { self.chunk_cap };
            let n = (tokens.len() - off).min(cap);
            let is_last = off + n == tokens.len();
            // Re-base the embedding overrides onto this chunk.
            let mut ov: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
            for (o, flat) in overrides {
                let rows = flat.len() / n_dim.max(1);
                for r in 0..rows {
                    let at = o + r;
                    if at >= off && at < off + n {
                        ov.push((at - off, std::sync::Arc::new(flat[r * n_dim..(r + 1) * n_dim].to_vec())));
                    }
                }
            }
            let (rows, consumed) = self.run_chunk(
                inner,
                accel,
                seq,
                &tokens[off..off + n],
                start_pos + off,
                need_logits && (per_token || is_last),
                per_token,
                &ov,
            )?;
            out.extend(rows);
            off += consumed;
        }
        Ok(out)
    }

    /// Copy the recurrent state into the next snapshot slot (state *before* the forward starting at `pos`).
    fn snapshot(&self, enc: &mut wgpu::CommandEncoder, gs: &mut GpuSeq, pos: usize) {
        if pos == 0 || gs.snaps.is_empty() {
            return;
        }
        if gs.snaps.iter().any(|s| s.pos == pos) {
            return;
        }
        let si = gs.snap_next % gs.snaps.len();
        gs.snap_next += 1;
        let sn = &mut gs.snaps[si];
        let pairs =
            gs.conv.iter().zip(&sn.conv).chain(gs.s.iter().zip(&sn.s)).chain(std::iter::once((&gs.ple, &sn.ple)));
        for (src, dst) in pairs {
            if let (Some(s), Some(d)) = (src, dst) {
                enc.copy_buffer_to_buffer(s, 0, d, 0, s.size());
            }
        }
        sn.pos = pos;
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &mut self,
        inner: &mut CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        per_token: bool,
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        let n = tokens.len();
        let sample_req =
            if need_logits && !per_token && n == 1 && self.sampler.is_some() { self.sample_req.take() } else { None };
        // MTP: keep the exported hidden-row window contiguous (this may run catch-up passes of its own).
        if self.mtp_on && self.mtp.is_some() {
            self.mtp_before_chunk(inner, accel, seq, tokens, start_pos)?;
        }
        let mtp_export: Option<(wgpu::Buffer, usize)> = if self.mtp_on {
            self.mtp_seqs.get(&seq).filter(|m| !m.broken).map(|m| (m.hrows.clone(), m.wstart))
        } else {
            None
        };
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        let (emb, ple_emb) = inner.q4_prepare(seq, tokens, start_pos, overrides)?;
        self.ensure_scratch(accel, n)?;
        self.ensure_seq(accel, seq, start_pos + n)?;
        let queue = &accel.queue;
        let device = &accel.device;
        {
            let gs = self.seqs.get_mut(&seq).unwrap();
            if gs.len > start_pos {
                bail!("Qwen4 GPU state is at {} but the batch starts at {start_pos} (missing truncate_seq)", gs.len);
            }
            if gs.len < start_pos {
                bail!("Qwen4 GPU state is at {} but the batch starts at {start_pos}", gs.len);
            }
            if let Some(l) = gs.lost {
                bail!("Qwen4 recurrent state was lost by a truncate to {l}; the sequence must be re-prefilled");
            }
        }
        queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
        if let Some(p) = &ple_emb {
            queue.write_buffer(&self.s.ple_emb, 0, bytemuck::cast_slice(p));
        }
        drop(book);

        let vocab = self.desc.vocab;
        let max_wg = accel.pipelines.max_workgroups_per_dim;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_forward") });
        let mut gs = self.seqs.remove(&seq).unwrap();
        let mut timer = crate::profile::GpuTimer::new(device, queue, self.kernel_names(accel));
        let mut slot_used = 0usize;
        let mut consumed = n;
        let mut graph_slots = 0usize;
        let res: Result<()> = (|| {
            if per_token {
                consumed = 0;
                for j in 0..n {
                    if j > 0 && slot_used + graph_slots + 8 > PARAM_SLOTS {
                        break;
                    }
                    self.snapshot(&mut enc, &mut gs, start_pos + j);
                    let before = slot_used;
                    let args = GraphArgs {
                        m: 1,
                        tok_off: j,
                        pos0: start_pos + j,
                        logits_row: need_logits.then_some(j),
                        from_row: true,
                        h_dst: mtp_export.as_ref().map(|(b, ws)| (b, 1 + start_pos + j - ws)),
                    };
                    slot_used = self.record_graph(accel, &mut enc, slot_used, &gs, &args, &mut timer)?;
                    graph_slots = slot_used - before;
                    consumed = j + 1;
                }
            } else {
                self.snapshot(&mut enc, &mut gs, start_pos);
                let args = GraphArgs {
                    m: n,
                    tok_off: 0,
                    pos0: start_pos,
                    logits_row: need_logits.then_some(0),
                    from_row: false,
                    h_dst: mtp_export.as_ref().map(|(b, ws)| (b, 1 + start_pos - ws)),
                };
                slot_used = self.record_graph(accel, &mut enc, 0, &gs, &args, &mut timer)?;
            }
            Ok(())
        })();
        let s = &self.s;
        if let Err(e) = res {
            // The recorded work is dropped (never submitted): the GPU state is unchanged.
            self.seqs.insert(seq, gs);
            return Err(e);
        }
        let n_rows = if need_logits {
            if per_token {
                consumed
            } else {
                1
            }
        } else {
            0
        };
        if n_rows > 0 && ((self.desc.logit_scale - 1.0).abs() > f32::EPSILON || self.desc.final_softcap > 0.0) {
            let pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("q4_logit_fix"),
                    timestamp_writes: None,
                })
                .forget_lifetime();
            let mut r = Rec {
                device,
                queue,
                params: &self.params,
                pass: Some(pass),
                slot: slot_used,
                max_wg,
                enc: None,
                timer: None,
            };
            let len = n_rows * vocab;
            let g = r.elem_groups(len);
            let prm =
                ScaleParams { len: len as u32, wg_x: g.0, scale: self.desc.logit_scale, cap: self.desc.final_softcap };
            r.dispatch(
                &self.base.scale_softcap,
                &self.base.l_rw,
                &[&s.logits],
                bytemuck::bytes_of(&prm),
                (g.0, g.1, 1),
            )?;
        }
        if let (Some(req), Some(sampler)) = (&sample_req, &self.sampler) {
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("q4_sample"), timestamp_writes: None })
                .forget_lifetime();
            sampler.encode(device, queue, &mut pass, &s.logits, req);
        }
        let n_rows = if sample_req.is_some() { 0 } else { n_rows };
        if n_rows > 0 {
            enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (n_rows * vocab * 4) as u64);
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            sampler.copy_out(&mut enc);
        }
        let prof_buf = timer.as_ref().and_then(|t| t.resolve(device, &mut enc));
        crate::profile::submit(queue, enc.finish());
        let (stx, srx) = std::sync::mpsc::channel();
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            sampler.map_async(move |res| {
                let _ = stx.send(res);
            });
        }
        let mut reads: Vec<(&wgpu::Buffer, usize)> = Vec::new();
        if n_rows > 0 {
            reads.push((&s.staging_logits, n_rows * vocab));
        }
        let logits = if reads.is_empty() {
            None
        } else {
            let r = read_staging(device, &reads);
            match r {
                Ok(mut v) => v.pop(),
                Err(e) => {
                    gs.len = start_pos + consumed;
                    self.seqs.insert(seq, gs);
                    return Err(e);
                }
            }
        };
        if let (Some(t), Some(buf)) = (timer.take(), prof_buf) {
            t.collect(device, &buf);
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            if reads.is_empty() {
                // On-GPU sampling reads no logits, so nothing has polled the device: without this the map
                // callback never fires and `recv` blocks forever.
                crate::profile::wait(device);
            }
            srx.recv().context("wgpu map channel closed")?.context("mapping sample record")?;
            self.sample_out = Some(sampler.finish_read());
        }
        gs.len = start_pos + consumed;
        self.seqs.insert(seq, gs);
        if mtp_export.is_some() {
            self.mtp_after_chunk(seq, start_pos + consumed);
        }
        let rows = logits
            .map(|raw| raw.chunks_exact(vocab).map(|c| c[..self.desc.vocab_unpadded].to_vec()).collect())
            .unwrap_or_default();
        Ok((rows, consumed))
    }

    // -----------------------------------------------------------------------------------------------------------
    // MTP (NextN) speculative drafting. Port of llama.cpp's `graph_mtp` + `common_speculative_impl_draft_mtp`:
    // the head embeds the last token, norms it with the target's trunk hidden row of the previous position
    // (`eh_proj` per hyper-connection stream), runs one attention + MoE layer on its own KV cache and scores the LM
    // head. KV entries are always written from *real* target hidden rows (catch-up); the draft chain after the first
    // step feeds the head its own previous output and its entries are rewritten by the next catch-up.
    // -----------------------------------------------------------------------------------------------------------

    /// Whether the GGUF's MTP head is resident and usable.
    pub(crate) fn mtp_available(&self) -> bool {
        self.mtp.is_some()
    }

    /// Arm / disarm MTP drafting. Armed, the target graph exports its hidden rows (one extra residual fold and a copy
    /// per forward).
    pub(crate) fn set_mtp(&mut self, on: bool) {
        let on = on && self.mtp.is_some();
        if !on {
            self.mtp_seqs.clear();
        }
        self.mtp_on = on;
    }

    pub(crate) fn mtp_armed(&self) -> bool {
        self.mtp_on
    }

    /// Drafts per MTP round (llama.cpp `--spec-draft-n-max`, default 3).
    pub(crate) fn set_mtp_draft_tokens(&mut self, k: usize) {
        self.mtp_k = k.clamp(1, self.wave_cap.saturating_sub(1).max(1));
    }

    fn ensure_rope(&mut self, accel: &WgpuAccel, cap: usize) {
        if self.rope_cap < cap {
            let (c, s) = rope_tables(self.dims.half, self.desc.n_rot, self.desc.rope_base, cap);
            self.cos_tbl = f32_buf(&accel.device, "q4_cos", &c);
            self.sin_tbl = f32_buf(&accel.device, "q4_sin", &s);
            self.rope_cap = cap;
            self.bg_cache.get_mut().clear();
        }
    }

    fn new_mtp_seq(&mut self, accel: &WgpuAccel, start_pos: usize) -> MtpSeq {
        let device = &accel.device;
        let hcn = self.dims.hc * self.dims.n;
        let cap = 512usize.min(self.dims.max_tokens);
        let kp = self.desc.kpool.max(1);
        let mk = |floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("q4_mtp"),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let hrows = mk((1 + self.chunk_cap) * hcn);
        // Row 0 is the carry (zeros for position -1).
        accel.queue.write_buffer(&hrows, 0, bytemuck::cast_slice(&vec![0.0f32; hcn]));
        self.ensure_rope(accel, cap);
        self.bg_cache.get_mut().clear();
        MtpSeq {
            kv: mk(cap * self.dims.kv_row),
            pool: mk((cap / kp + 2) * self.desc.idx_dim),
            cap,
            hrows,
            hdraft: mk(hcn),
            toks: Vec::new(),
            mtp_len: 0,
            wstart: 0,
            wend: 0,
            carry_ok: true,
            // A sequence whose first forward does not start at 0 has no hidden rows for the prefix.
            broken: start_pos != 0,
        }
    }

    fn ensure_mtp_kv(&mut self, accel: &WgpuAccel, ms: &mut MtpSeq, need: usize) -> Result<()> {
        if need > self.dims.max_tokens {
            bail!("context {need} exceeds the GPU KV buffer limit ({} tokens)", self.dims.max_tokens);
        }
        if ms.cap >= need {
            return Ok(());
        }
        let device = &accel.device;
        let kp = self.desc.kpool.max(1);
        let new_cap = need.next_power_of_two().max(512).min(self.dims.max_tokens.max(need));
        let mk = |floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("q4_mtp_kv"),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let nk = mk(new_cap * self.dims.kv_row);
        let np = mk((new_cap / kp + 2) * self.desc.idx_dim);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_mtp_grow") });
        enc.copy_buffer_to_buffer(&ms.kv, 0, &nk, 0, ms.kv.size().min(nk.size()));
        enc.copy_buffer_to_buffer(&ms.pool, 0, &np, 0, ms.pool.size().min(np.size()));
        crate::profile::submit(&accel.queue, enc.finish());
        ms.kv = nk;
        ms.pool = np;
        ms.cap = new_cap;
        self.bg_cache.get_mut().clear();
        self.ensure_rope(accel, new_cap);
        Ok(())
    }

    /// Row of `ms.hrows` holding `h(p0 - 1)`, such that rows `base + t` hold `h(p0 - 1 + t)` while the window lasts.
    fn mtp_h_base(ms: &MtpSeq, p0: usize) -> Option<usize> {
        if p0 == 0 {
            return (ms.wstart == 0 && ms.carry_ok).then_some(0);
        }
        let q = p0 - 1;
        if q >= ms.wstart && q < ms.wend {
            Some(1 + q - ms.wstart)
        } else if q + 1 == ms.wstart && ms.carry_ok {
            Some(0)
        } else {
            None
        }
    }

    /// Record one MTP layer pass (`Gb::run_mtp`) into `enc`; returns the next parameter slot.
    fn record_mtp(
        &self,
        accel: &WgpuAccel,
        enc: &mut wgpu::CommandEncoder,
        slot_start: usize,
        ms: &MtpSeq,
        a: &MtpArgs<'_>,
    ) -> Result<usize> {
        let pass = enc
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("q4_mtp_graph"), timestamp_writes: None })
            .forget_lifetime();
        let skip = self.skip.get_or_init(|| skip_set(&self.kernel_names(accel)));
        let mut cache = self.bg_cache.borrow_mut();
        let mut r = Q4Rec::new(
            &accel.device,
            &accel.queue,
            &self.params,
            pass,
            slot_start,
            accel.pipelines.max_workgroups_per_dim,
            &mut cache,
            skip,
        );
        let fresh = accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_idle") });
        r.enc = Some(std::mem::replace(enc, fresh));
        let mut gb = Gb { d: self, accel, r, inj_li: None, m: a.m, pos0: a.pos0 };
        let run = gb.run_mtp(ms, a);
        gb.r.write_params();
        let slot = gb.r.slot;
        gb.r.pass = None;
        let back = gb.r.enc.take();
        if let Some(e) = back {
            *enc = e;
        }
        run?;
        Ok(slot)
    }

    /// Catch the MTP KV up over positions `p0..p1` (their tokens are in `ms.toks`, the hidden rows in `ms.hrows`).
    fn mtp_feed(&mut self, accel: &WgpuAccel, inner: &CpuGgufBackend, ms: &mut MtpSeq, p1: usize) -> Result<()> {
        while ms.mtp_len < p1 {
            let p0 = ms.mtp_len;
            let b = (p1 - p0).min(self.chunk_cap);
            let Some(base) = Self::mtp_h_base(ms, p0) else {
                ms.broken = true;
                bail!("MTP: the hidden rows of position {} are gone", p0.saturating_sub(1));
            };
            // The rows `base .. base + b` must all be inside the window.
            if p0 + b - 1 > ms.wend || (base == 0 && p0 != ms.wstart) {
                ms.broken = true;
                bail!("MTP: the hidden rows {}..{} are not exported", p0, p0 + b);
            }
            self.ensure_scratch(accel, b)?;
            self.ensure_mtp_kv(accel, ms, p0 + b)?;
            let emb = inner.q4_embed_rows(&ms.toks[p0..p0 + b])?;
            accel.queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
            let mut enc =
                accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_mtp_feed") });
            let args = MtpArgs { m: b, pos0: p0, emb_row0: 0, h_src: &ms.hrows, h_row0: base, kv_only: true };
            self.record_mtp(accel, &mut enc, 0, ms, &args)?;
            crate::profile::submit(&accel.queue, enc.finish());
            ms.mtp_len = p0 + b;
        }
        Ok(())
    }

    /// Bookkeeping before a target forward of `tokens` at `start_pos`: record the tokens, keep the hidden-row window
    /// contiguous and flush it into the MTP KV when it would overflow.
    fn mtp_before_chunk(
        &mut self,
        inner: &CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<()> {
        let mut ms = match self.mtp_seqs.remove(&seq) {
            Some(ms) => ms,
            None => self.new_mtp_seq(accel, start_pos),
        };
        let r = self.mtp_before_chunk_inner(inner, accel, &mut ms, tokens, start_pos);
        if r.is_err() {
            ms.broken = true;
        }
        self.mtp_seqs.insert(seq, ms);
        Ok(())
    }

    fn mtp_before_chunk_inner(
        &mut self,
        inner: &CpuGgufBackend,
        accel: &WgpuAccel,
        ms: &mut MtpSeq,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<()> {
        ms.toks.truncate(start_pos);
        if ms.toks.len() < start_pos {
            ms.broken = true;
            ms.toks.resize(start_pos, 0);
        }
        ms.toks.extend_from_slice(tokens);
        if ms.broken {
            return Ok(());
        }
        if start_pos != ms.wend {
            // Rows of positions `wend..start_pos` were never exported.
            ms.broken = true;
            return Ok(());
        }
        let n = tokens.len();
        if ms.wend - ms.wstart + n > self.chunk_cap {
            // The window cannot take this forward: feed what is pending, then restart it at `start_pos` with the
            // carry row `h(start_pos - 1)`.
            if ms.mtp_len < ms.wend {
                let end = ms.wend;
                self.mtp_feed(accel, inner, ms, end)?;
            }
            if ms.wend > ms.wstart {
                let row = 1 + (ms.wend - 1 - ms.wstart);
                let hcn = self.dims.hc * self.dims.n;
                let mut enc = accel
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_mtp_carry") });
                // wgpu forbids a same-buffer copy: bounce through a temporary.
                let tmp = accel.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("q4_mtp_carry_tmp"),
                    size: (hcn * 4) as u64,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                enc.copy_buffer_to_buffer(&ms.hrows, (row * hcn * 4) as u64, &tmp, 0, (hcn * 4) as u64);
                enc.copy_buffer_to_buffer(&tmp, 0, &ms.hrows, 0, (hcn * 4) as u64);
                crate::profile::submit(&accel.queue, enc.finish());
                ms.carry_ok = true;
            }
            ms.wstart = ms.wend;
        }
        Ok(())
    }

    /// After a target forward: the window now ends at `end`.
    fn mtp_after_chunk(&mut self, seq: SeqId, end: usize) {
        if let Some(ms) = self.mtp_seqs.get_mut(&seq) {
            if !ms.broken {
                ms.wend = end;
            }
        }
    }

    /// Greedy token of `s.logits` row 0 (and the row itself for tests), from the graph recorded in `enc`.
    fn mtp_sample(
        &self,
        accel: &WgpuAccel,
        mut enc: wgpu::CommandEncoder,
        slot_used: usize,
        want_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>)> {
        let device = &accel.device;
        let queue = &accel.queue;
        let s = &self.s;
        let vocab = self.desc.vocab;
        if (self.desc.logit_scale - 1.0).abs() > f32::EPSILON || self.desc.final_softcap > 0.0 {
            let pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("q4_mtp_logit_fix"),
                    timestamp_writes: None,
                })
                .forget_lifetime();
            let mut r = Rec {
                device,
                queue,
                params: &self.params,
                pass: Some(pass),
                slot: slot_used,
                max_wg: accel.pipelines.max_workgroups_per_dim,
                enc: None,
                timer: None,
            };
            let g = r.elem_groups(vocab);
            let prm = ScaleParams {
                len: vocab as u32,
                wg_x: g.0,
                scale: self.desc.logit_scale,
                cap: self.desc.final_softcap,
            };
            r.dispatch(
                &self.base.scale_softcap,
                &self.base.l_rw,
                &[&s.logits],
                bytemuck::bytes_of(&prm),
                (g.0, g.1, 1),
            )?;
        }
        let mut token = None;
        if let Some(sampler) = &self.sampler {
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("q4_mtp_sample"),
                    timestamp_writes: None,
                })
                .forget_lifetime();
            sampler.encode(device, queue, &mut pass, &s.logits, &SampleReq::greedy());
            drop(pass);
            sampler.copy_out(&mut enc);
            if want_logits {
                enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (vocab * 4) as u64);
            }
            crate::profile::submit(queue, enc.finish());
            let (tx, rx) = std::sync::mpsc::channel();
            sampler.map_async(move |res| {
                let _ = tx.send(res);
            });
            crate::profile::wait(device);
            rx.recv().context("wgpu map channel closed")?.context("mapping sample record")?;
            token = sampler.finish_read().ids.first().copied();
        } else {
            enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (vocab * 4) as u64);
            crate::profile::submit(queue, enc.finish());
        }
        let row = if want_logits || token.is_none() {
            let raw = read_staging(device, &[(&s.staging_logits, vocab)])?.remove(0);
            let row = raw[..self.desc.vocab_unpadded].to_vec();
            if token.is_none() {
                token = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32);
            }
            Some(row)
        } else {
            None
        };
        Ok((token.context("MTP: no draft token")?, row.filter(|_| want_logits)))
    }

    /// Draft up to `max_draft` tokens for `seq` (`tokens` = the whole history, the last token not yet run by the
    /// target). Empty when MTP is off, unavailable for this sequence, or the target state does not match.
    pub(crate) fn mtp_draft(
        &mut self,
        inner: &CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        max_draft: usize,
        want_logits: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let none = (Vec::new(), Vec::new());
        let k = max_draft.min(self.mtp_k);
        let len = tokens.len();
        if !self.mtp_on || self.mtp.is_none() || k == 0 || len == 0 {
            return Ok(none);
        }
        if self.seqs.get(&seq).is_none_or(|g| g.len != len - 1 || g.lost.is_some()) {
            return Ok(none);
        }
        let Some(mut ms) = self.mtp_seqs.remove(&seq) else { return Ok(none) };
        let r = self.mtp_draft_inner(inner, accel, &mut ms, tokens, k, want_logits);
        if r.is_err() {
            ms.broken = true;
        }
        self.mtp_seqs.insert(seq, ms);
        match r {
            Ok(v) => Ok(v),
            Err(e) => {
                tracing::warn!(error = %e, "Qwen4 MTP drafting stopped for this sequence");
                Ok(none)
            }
        }
    }

    fn mtp_draft_inner(
        &mut self,
        inner: &CpuGgufBackend,
        accel: &WgpuAccel,
        ms: &mut MtpSeq,
        tokens: &[u32],
        k: usize,
        want_logits: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let none = (Vec::new(), Vec::new());
        let len = tokens.len();
        if ms.broken || ms.wend < len - 1 {
            return Ok(none);
        }
        // The engine's history is the truth for the positions the target has run.
        ms.toks.clear();
        ms.toks.extend_from_slice(tokens);
        let p0 = ms.mtp_len.min(len - 1);
        ms.mtp_len = p0;
        // Catch up positions `p0 .. len - 1` from the real hidden rows (KV only), then run position `len - 1`
        // fully: its logits are the first draft.
        self.ensure_mtp_kv(accel, ms, len + k)?;
        self.mtp_feed(accel, inner, ms, len - 1)?;
        let base = Self::mtp_h_base(ms, len - 1).context("MTP: hidden row of the previous position is gone")?;
        if (len - 1 > ms.wend) || (base == 0 && len - 1 != ms.wstart) {
            bail!("MTP: the hidden rows are not exported");
        }
        self.ensure_scratch(accel, 1)?;
        let emb = inner.q4_embed_rows(&tokens[len - 1..])?;
        accel.queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
        let mut enc =
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_mtp_draft") });
        let args = MtpArgs { m: 1, pos0: len - 1, emb_row0: 0, h_src: &ms.hrows, h_row0: base, kv_only: false };
        let slot = self.record_mtp(accel, &mut enc, 0, ms, &args)?;
        let (mut tok, mut row) = self.mtp_sample(accel, enc, slot, want_logits)?;
        ms.mtp_len = len;
        let mut drafts = vec![tok];
        let mut rows: Vec<Vec<f32>> = row.take().into_iter().collect();
        while drafts.len() < k {
            let emb = inner.q4_embed_rows(&[tok])?;
            accel.queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
            let mut enc =
                accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_mtp_draft") });
            let args = MtpArgs {
                m: 1,
                pos0: len - 1 + drafts.len(),
                emb_row0: 0,
                h_src: &ms.hdraft,
                h_row0: 0,
                kv_only: false,
            };
            let slot = self.record_mtp(accel, &mut enc, 0, ms, &args)?;
            (tok, row) = self.mtp_sample(accel, enc, slot, want_logits)?;
            drafts.push(tok);
            rows.extend(row.take());
        }
        Ok((drafts, rows))
    }

    fn kernel_names(&self, accel: &WgpuAccel) -> HashMap<usize, String> {
        let mut out = HashMap::new();
        self.base.names(&mut out);
        crate::gpu_decode::base_kernel_names(&accel.pipelines, &mut out);
        let ip = &self.ip;
        for (k, p) in &self.moe_pipes {
            let n = if k.1.is_some() { "q4/moe_gu" } else { "q4/moe_dn" };
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        }
        for p in &ip.q8mv {
            out.insert(p as *const wgpu::ComputePipeline as usize, "q4/q8mv".to_owned());
        }
        for p in &ip.q8glu {
            out.insert(p as *const wgpu::ComputePipeline as usize, "q4/q8glu".to_owned());
        }
        for p in &ip.q8mv_act {
            out.insert(p as *const wgpu::ComputePipeline as usize, "q4/q8mv_act".to_owned());
        }
        for (p, n) in [
            (&ip.expand, "q4/expand"),
            (&ip.hc_in, "q4/hc_in"),
            (&ip.hc_act, "q4/hc_act"),
            (&ip.hc_mix, "q4/hc_mix"),
            (&ip.dn_conv, "q4/dn_conv"),
            (&ip.dn_step, "q4/dn_step"),
            (&ip.dn_gnorm, "q4/dn_gnorm"),
            (&ip.ple_gate, "q4/ple_gate"),
            (&ip.ple_conv, "q4/ple_conv"),
            (&ip.q_prep, "q4/q_prep"),
            (&ip.k_prep, "q4/k_prep"),
            (&ip.pool, "q4/pool"),
            (&ip.select, "q4/select"),
            (&ip.attn, "q4/attn"),
            (&ip.route, "q4/route"),
            (&ip.route_ser, "q4/route_ser"),
            (&ip.moe_final, "q4/moe_final"),
            (&ip.group_jobs, "q4/group_jobs"),
            (&self.shared_gate_pipe, "q4/shared_gate"),
        ] {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn record_graph(
        &self,
        accel: &WgpuAccel,
        enc: &mut wgpu::CommandEncoder,
        slot_start: usize,
        gs: &GpuSeq,
        a: &GraphArgs<'_>,
        timer: &mut Option<crate::profile::GpuTimer>,
    ) -> Result<usize> {
        let _rec = crate::profile::scope(crate::profile::Bucket::Record);
        let pass = enc
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("q4_graph"), timestamp_writes: None })
            .forget_lifetime();
        let skip = self.skip.get_or_init(|| skip_set(&self.kernel_names(accel)));
        let mut cache = self.bg_cache.borrow_mut();
        let mut r = Q4Rec::new(
            &accel.device,
            &accel.queue,
            &self.params,
            pass,
            slot_start,
            accel.pipelines.max_workgroups_per_dim,
            &mut cache,
            skip,
        );
        // The recorder owns the encoder while the graph is recorded: kernel profiling opens one pass per dispatch,
        // and the graph submits itself in segments (see `Gb::flush`) so the GPU starts before the host is done.
        let fresh = accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_idle") });
        r.enc = Some(std::mem::replace(enc, fresh));
        if let Some(t) = timer.take() {
            r.timer = Some(t);
        }
        let mut gb = Gb { d: self, accel, r, inj_li: None, m: a.m, pos0: a.pos0 };
        let run = gb.run(gs, a);
        gb.r.write_params();
        let slot = gb.r.slot;
        gb.r.pass = None;
        let back = gb.r.enc.take();
        *timer = gb.r.timer.take();
        if let Some(e) = back {
            *enc = e;
        }
        run?;
        crate::profile::note_dispatches(slot.saturating_sub(slot_start));
        Ok(slot)
    }
}

struct GraphArgs<'a> {
    m: usize,
    tok_off: usize,
    pos0: usize,
    logits_row: Option<usize>,
    from_row: bool,
    /// Export the hidden rows (the hc-wide residual after the last layer) of this graph's `m` tokens into the
    /// buffer, starting at row `.1` (MTP).
    h_dst: Option<(&'a wgpu::Buffer, usize)>,
}

/// One MTP layer pass (`Gb::run_mtp`).
struct MtpArgs<'a> {
    m: usize,
    pos0: usize,
    /// Row of `Scratch::emb` / of `h_src` that feeds graph row 0.
    emb_row0: usize,
    h_src: &'a wgpu::Buffer,
    h_row0: usize,
    /// Only write the K / V / pooled indexer keys (catch-up rows).
    kv_only: bool,
}

/// Graph builder: owns the dispatch recorder and the per-graph token count.
struct Gb<'a, 'r> {
    d: &'a Qwen4GpuDecoder,
    accel: &'a WgpuAccel,
    r: Q4Rec<'r>,
    /// Where the previous hyper-connection's inject values live: `Some((row stride, offset))` in `li`, else `inj`.
    inj_li: Option<(usize, usize)>,
    m: usize,
    pos0: usize,
}

impl<'a, 'r> Gb<'a, 'r> {
    fn copy(
        &mut self,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        src_off: usize,
        dst_off: usize,
    ) -> Result<()> {
        let d = self.d;
        let g = self.r.elem_groups(len);
        let prm = CopyParams { len: len as u32, src_off: src_off as u32, dst_off: dst_off as u32, wg_x: g.0 };
        self.r.dispatch(&d.base.copy, &d.base.l_ro_rw, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    fn matmul(&mut self, w: &InkWRef, x: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize) -> Result<()> {
        let pl = &self.accel.pipelines;
        let max_wg = self.r.max_wg;
        let gw = self.accel.weights.get(&w.name).context("resident weight missing")?;
        let (n_in, n_out) = (w.n_in, w.n_out);
        if std::env::var_os("TLLM_Q4_SHAPES").is_some() && rows == 1 {
            static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            let k = format!("{:?} n_in={n_in} n_out={n_out} {}", gw.ty, w.name.rsplit('.').next().unwrap_or(""));
            let mut g = SEEN.lock().unwrap();
            if !g.contains(&k) {
                eprintln!("[q4 shape] {k}  ({})", w.name);
                g.push(k);
            }
        }
        if rows >= crate::shaders::GEMM_MIN_ROWS {
            if let Some(gemm) = pl.gemm_pipeline_for(gw.ty, n_in, n_out, rows) {
                let n_tiles = (n_out as u32).div_ceil(pl.gemm_bn_for(gw.ty, n_out, rows));
                let (gx, gy) = tiled_workgroups(n_tiles, max_wg);
                let gz = (rows as u32).div_ceil(pl.gemm_bm_for(gw.ty, n_out, rows));
                let prm = MatvecParams {
                    n_in: n_in as u32,
                    n_out: n_out as u32,
                    n_rows: rows as u32,
                    out_tile_x: gx,
                    w_off: gw.chunks[0].buf.w_off(),
                };
                return self.r.dispatch(
                    gemm,
                    &pl.layout_ro_ro_rw,
                    &[x, &gw.chunks[0].buf, out],
                    bytemuck::bytes_of(&prm),
                    (gx, gy, gz),
                );
            }
        }
        if rows == 1 && self.q8mv_ok(gw.ty, n_in) {
            return self.q8mv(w, x, out, None);
        }
        let (pipe, rpw) = pl.matvec_pipeline_for(gw.ty, n_in).context("no matvec kernel")?;
        let (gx, gy) = pl.matvec_groups_for(gw.ty, n_out, n_in);
        let prm = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: rows as u32,
            out_tile_x: gx,
            w_off: gw.chunks[0].buf.w_off(),
        };
        self.r.dispatch(
            pipe,
            &pl.layout_ro_ro_rw,
            &[x, &gw.chunks[0].buf, out],
            bytemuck::bytes_of(&prm),
            (gx, gy, (rows as u32).div_ceil(rpw)),
        )
    }

    fn q8mv_ok(&self, ty: tllm_gguf::GgmlType, n_in: usize) -> bool {
        ty == tllm_gguf::GgmlType::Q8_0 && n_in.is_multiple_of(64) && !self.d.no_q8mv
    }

    /// Decode Q8_0 matvec (see `q4_q8_matvec_wgsl`); `act = Some(inv_hc bits)` applies `silu(x * inv_hc)` to the input.
    fn q8mv(&mut self, w: &InkWRef, x: &wgpu::Buffer, out: &wgpu::Buffer, act: Option<u32>) -> Result<()> {
        let pl = &self.accel.pipelines;
        let max_wg = self.r.max_wg;
        let gw = self.accel.weights.get(&w.name).context("resident weight missing")?;
        let (n_in, n_out) = (w.n_in, w.n_out);
        // Threads per row: the smallest power of two (16..=256) that gives >= 256 workgroups, never more than
        // one thread per 8 weights.
        let t = q8_threads(n_in, n_out);
        let ix = (t.trailing_zeros() - 4) as usize;
        let pipe = if act.is_some() { &self.d.ip.q8mv_act[ix] } else { &self.d.ip.q8mv[ix] };
        let (gx, gy) = tiled_workgroups((n_out as u32).div_ceil(256 / t as u32), max_wg);
        let prm = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: act.unwrap_or(1),
            out_tile_x: gx,
            w_off: gw.chunks[0].buf.w_off(),
        };
        self.r.dispatch(pipe, &pl.layout_ro_ro_rw, &[x, &gw.chunks[0].buf, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    fn lm_head(&mut self, x: &wgpu::Buffer, out: &wgpu::Buffer) -> Result<()> {
        let pl = &self.accel.pipelines;
        let w = &self.d.desc.lm_head;
        let gw = self.accel.weights.get(&w.name).context("resident LM head missing")?;
        let (pipe, _) = pl.matvec_pipeline_for(gw.ty, w.n_in).context("no matvec kernel")?;
        let mut row_start = 0usize;
        for c in &gw.chunks {
            let (gx, gy) = pl.matvec_groups_for(gw.ty, c.rows, w.n_in);
            let prm = MatvecParams {
                n_in: w.n_in as u32,
                n_out: c.rows as u32,
                n_rows: 1,
                out_tile_x: gx,
                w_off: c.buf.w_off(),
            };
            let out_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: out,
                offset: (row_start * 4) as u64,
                size: NonZeroU64::new((c.rows * 4) as u64),
            });
            self.r.dispatch_res(
                pipe,
                &pl.layout_ro_ro_rw,
                vec![x.as_entire_binding(), c.buf.binding(), out_res],
                bytemuck::bytes_of(&prm),
                (gx, gy, 1),
            )?;
            row_start += c.rows;
        }
        Ok(())
    }

    fn mul_mat_id(
        &mut self,
        bank: &GpuExpertBank,
        x: &wgpu::Buffer,
        jobs: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_groups: usize,
        indirect_at: Option<u64>,
    ) -> Result<()> {
        let pl = &self.accel.pipelines;
        let pipe = pl.moe.mul_mat_id_pipeline_for(bank.ty, bank.n_in).context("no mul_mat_id pipeline")?;
        let (gx, gy) = pl.moe.mul_mat_id_groups_for(bank.ty, bank.n_out, bank.n_in, self.r.max_wg);
        let prm = MulMatIdParams {
            n_in: bank.n_in as u32,
            n_out: bank.n_out as u32,
            n_groups: n_groups as u32,
            out_tile_x: gx,
            exp_stride_bytes: bank.exp_stride_bytes as u32,
            w_off: bank.chunks[0].w_off(),
            _p2: 0,
            _p3: 0,
        };
        if let Some(at) = indirect_at {
            return self.r.dispatch_indirect(
                pipe,
                &pl.layout_ro3_rw,
                &[x, &bank.chunks[0], jobs, out],
                bytemuck::bytes_of(&prm),
                &self.d.s.moe_args,
                at,
            );
        }
        self.r.dispatch(
            pipe,
            &pl.layout_ro3_rw,
            &[x, &bank.chunks[0], jobs, out],
            bytemuck::bytes_of(&prm),
            (gx, gy, n_groups as u32),
        )
    }

    fn silu_mul(&mut self, g: &wgpu::Buffer, u: &wgpu::Buffer, out: &wgpu::Buffer, len: usize) -> Result<()> {
        let pl = &self.accel.pipelines;
        let eg = self.r.elem_groups(len);
        let prm = ElemParams { len: len as u32, wg_x: eg.0, _p1: 0, _p2: 0 };
        self.r.dispatch(&pl.silu_mul, &pl.layout_ro_ro_rw, &[g, u, out], bytemuck::bytes_of(&prm), (eg.0, eg.1, 1))
    }

    /// `mixed[rows][n]` = hyper-connection mix of residual rows `row0..row0 + rows`. `pending` folds the previous
    /// block (`blk`, with the inject vector left in `inj` by its mixer) into the streams first.
    fn hc_mix(
        &mut self,
        hc: &Q4Hc,
        norm: &HcBuf,
        pending: Option<&wgpu::Buffer>,
        row0: usize,
        rows: usize,
    ) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let (n, hcn) = (dm.n, dm.hc);
        let inv_hc = (1.0f32 / hcn as f32).to_bits();
        let eps = d.desc.eps.to_bits();
        let blk = pending.unwrap_or(&s.blk);
        let (inj_buf, ist, ioff, isc) = Self::inj_src(d, self.inj_li);
        let prm = [n as u32, hcn as u32, eps, u32::from(pending.is_some()), row0 as u32, rows as u32, ist, ioff, isc];
        self.r.dispatch(
            &d.ip.hc_in,
            &d.ip.l_hc_in,
            &[&s.res, &norm.norm, blk, inj_buf, &s.xn],
            bytemuck::bytes_of(&prm),
            ((rows * hcn) as u32, 1, 1),
        )?;
        self.matmul(&hc.down, &s.xn, &s.li, rows)?;
        let ni = hc.n_inject;
        let up_ty = self.accel.weights.get(&hc.up.name).map(|g| g.ty);
        if rows == 1 && up_ty.is_some_and(|ty| self.q8mv_ok(ty, hc.up.n_in)) && hc.up.n_in == hc.lr {
            // Decode: skip the activation pass. The up matvec applies silu(li * inv_hc) to its input and the next
            // hyper-connection input stage reads the inject values straight from `li`.
            self.inj_li = Some((hc.lr + ni, hc.lr));
            self.q8mv(&hc.up, &s.li, &s.gate, Some(inv_hc))?;
            return self.hc_mix_tail(rows);
        }
        self.inj_li = None;
        let len = rows * (hc.lr + ni);
        let g = self.r.elem_groups(len);
        let prm = [rows as u32, hc.lr as u32, ni as u32, inv_hc, g.0, 0, 0, 0];
        self.r.dispatch(
            &d.ip.hc_act,
            &d.ip.l_hc_act,
            &[&s.li, &s.lo, &s.inj],
            bytemuck::bytes_of(&prm),
            (g.0, g.1, 1),
        )?;
        self.matmul(&hc.up, &s.lo, &s.gate, rows)?;
        self.hc_mix_tail(rows)
    }

    /// `(buffer, row stride, offset, scale bits)` of the previous hyper-connection's inject values.
    fn inj_src(d: &'a Qwen4GpuDecoder, inj_li: Option<(usize, usize)>) -> (&'a wgpu::Buffer, u32, u32, u32) {
        let s = &d.s;
        match inj_li {
            Some((stride, off)) => (&s.li, stride as u32, off as u32, (1.0f32 / d.dims.hc as f32).to_bits()),
            None => (&s.inj, d.dims.hc as u32, 0, 1.0f32.to_bits()),
        }
    }

    fn hc_mix_tail(&mut self, rows: usize) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let (n, hcn) = (d.dims.n, d.dims.hc);
        let inv_hc = (1.0f32 / hcn as f32).to_bits();
        let g = self.r.elem_groups(rows * n);
        let prm = [rows as u32, n as u32, hcn as u32, inv_hc, g.0, 0, 0, 0];
        self.r.dispatch(
            &d.ip.hc_mix,
            &d.ip.l_hc_mix,
            &[&s.xn, &s.gate, &s.mixed],
            bytemuck::bytes_of(&prm),
            (g.0, g.1, 1),
        )
    }

    /// Submit what has been recorded so far and continue in a fresh pass. Overlaps host recording with GPU
    /// execution (a 40-layer decode graph costs ~8 ms to record). A no-op while kernels are profiled.
    fn flush(&mut self) {
        if self.r.timer.is_some() || self.d.flush_every == usize::MAX {
            return;
        }
        self.r.write_params();
        let Some(enc) = self.r.enc.as_mut() else { return };
        self.r.pass = None;
        let fresh = self.accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("q4_seg") });
        let done = std::mem::replace(enc, fresh);
        crate::profile::submit(&self.accel.queue, done.finish());
        self.r.pass = Some(
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("q4_graph"), timestamp_writes: None })
                .forget_lifetime(),
        );
    }

    fn run(&mut self, gs: &GpuSeq, a: &GraphArgs<'_>) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let dm = &d.dims;
        let (n, m) = (dm.n, self.m);
        let hcn = dm.hc * n;
        if m * dm.hc > 65535 {
            bail!("too many rows for one graph");
        }

        // Embedding -> `hc` replicated streams (and the PLE rows of a per-token graph).
        let emb: &wgpu::Buffer = if a.from_row {
            self.copy(&s.emb, &s.emb1, n, a.tok_off * n, 0)?;
            &s.emb1
        } else {
            &s.emb
        };
        {
            let g = self.r.elem_groups(m * hcn);
            let prm = [m as u32, n as u32, dm.hc as u32, g.0];
            self.r.dispatch(&d.ip.expand, &d.ip.l_expand, &[emb, &s.res], bytemuck::bytes_of(&prm), (g.0, g.1, 1))?;
        }
        let ple_src: &wgpu::Buffer = if a.from_row && dm.ple_dim > 0 {
            self.copy(&s.ple_emb, &s.ple1, dm.ple_dim, a.tok_off * dm.ple_dim, 0)?;
            &s.ple1
        } else {
            &s.ple_emb
        };

        let mut pending: Option<&wgpu::Buffer> = None;
        for (il, l) in desc.layers.iter().enumerate() {
            let lb = &d.layers[il];
            if let (Some(pw), Some(pb)) = (&l.ple, &lb.ple) {
                if pending.is_some() {
                    // Fold the previous block into the streams before the PLE module reads them.
                    self.hc_fold(&l.attn_hc, &lb.attn_hc, pending.take().unwrap())?;
                }
                self.ple(gs, pw, pb, ple_src)?;
            }
            self.hc_mix(&l.attn_hc, &lb.attn_hc, pending.take(), 0, m)?;
            match &l.mix {
                Q4Mix::Lin { qkv_z, ba, out, .. } => self.deltanet(gs, il, lb, qkv_z, ba, out)?,
                Q4Mix::Att { wq, wk, wv, wo, idx, .. } => {
                    let kv = gs.kv[il].as_ref().context("missing KV cache")?;
                    let pool = gs.pool[il].as_ref().context("missing pooled keys")?;
                    self.attention(kv, pool, lb, wq, wk, wv, wo, idx.as_ref().unwrap(), false)?
                }
            }
            self.hc_mix(&l.ffn_hc, &lb.ffn_hc, Some(&s.blk), 0, m)?;
            self.moe(il, &l.moe, lb)?;
            pending = Some(&s.moe_out);
            if d.flush_every != usize::MAX && il + 1 < desc.layers.len() && (il == 1 || (il + 1) % d.flush_every == 0) {
                self.flush();
            }
        }

        if let Some((hbuf, row)) = a.h_dst {
            // MTP: the hidden row of every token of this graph (the residual before the output mixer).
            if let Some(p) = pending.take() {
                self.hc_fold(&desc.head, &d.head_hc, p)?;
            }
            self.copy(&s.res, hbuf, m * hcn, 0, row * hcn)?;
        }
        if let Some(row) = a.logits_row {
            let (row0, rows) = (m - 1, 1);
            self.hc_mix(&desc.head, &d.head_hc, pending.take(), row0, rows)?;
            // The head mixer's output (row 0 of `mixed`) feeds the LM head.
            if row == 0 {
                self.lm_head(&s.mixed, &s.logits)?;
            } else {
                self.lm_head(&s.mixed, &s.logits_one)?;
                self.copy(&s.logits_one, &s.logits, desc.vocab, 0, row * desc.vocab)?;
            }
        }
        Ok(())
    }

    /// One pass of the MTP layer over `m` rows (llama.cpp `graph_mtp`): `eh_proj` of the normed embedding and trunk
    /// hidden row per stream, the hyper-connected attention + MoE block on the MTP KV cache, and (unless `kv_only`)
    /// the output mixer + LM head into `s.logits` row 0. The last row's final residual is kept in `ms.hdraft`.
    fn run_mtp(&mut self, ms: &MtpSeq, a: &MtpArgs<'_>) -> Result<()> {
        let d = self.d;
        let (Some(mt), Some(md)) = (d.mtp.as_ref(), d.desc.mtp.as_ref()) else { bail!("no MTP head") };
        let s = &d.s;
        let dm = &d.dims;
        let desc = &d.desc;
        let (n, hc, m) = (dm.n, dm.hc, self.m);
        let hcn = hc * n;
        if m * hc > 65535 {
            bail!("too many rows for one MTP graph");
        }
        let prm = [n as u32, hc as u32, desc.eps.to_bits(), a.emb_row0 as u32, a.h_row0 as u32, 0, 0, 0];
        self.r.dispatch(
            &d.ip.mtp_in,
            &d.ip.l_mtp_in,
            &[&s.emb, a.h_src, &mt.enorm, &mt.hnorm, &s.eh],
            bytemuck::bytes_of(&prm),
            (m as u32, 1, 1),
        )?;
        self.matmul(&md.eh_proj, &s.eh, &s.res, m * hc)?;
        let l = &md.layer;
        self.hc_mix(&l.attn_hc, &mt.layer.attn_hc, None, 0, m)?;
        let Q4Mix::Att { wq, wk, wv, wo, idx, .. } = &l.mix else { bail!("the MTP layer is not attention") };
        self.attention(&ms.kv, &ms.pool, &mt.layer, wq, wk, wv, wo, idx.as_ref().context("MTP indexer")?, a.kv_only)?;
        if a.kv_only {
            return Ok(());
        }
        self.hc_mix(&l.ffn_hc, &mt.layer.ffn_hc, Some(&s.blk), 0, m)?;
        self.moe(desc.layers.len(), &l.moe, &mt.layer)?;
        // The output mixer folds the last row's MoE block into the stream; that residual is the next draft's `h`.
        self.hc_mix(&md.head, &mt.head, Some(&s.moe_out), m - 1, 1)?;
        self.lm_head(&s.mixed, &s.logits)?;
        self.copy(&s.res, &ms.hdraft, hcn, (m - 1) * hcn, 0)
    }

    /// Fold `blk` into the residual streams (the `hc_in` kernel with its normed output ignored).
    fn hc_fold(&mut self, _hc: &Q4Hc, norm: &HcBuf, blk: &wgpu::Buffer) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let m = self.m;
        let (inj_buf, ist, ioff, isc) = Self::inj_src(d, self.inj_li);
        let prm = [dm.n as u32, dm.hc as u32, d.desc.eps.to_bits(), 1, 0, m as u32, ist, ioff, isc];
        self.r.dispatch(
            &d.ip.hc_in,
            &d.ip.l_hc_in,
            &[&s.res, &norm.norm, blk, inj_buf, &s.xn],
            bytemuck::bytes_of(&prm),
            ((m * dm.hc) as u32, 1, 1),
        )
    }

    fn ple(&mut self, gs: &GpuSeq, pw: &crate::cpu::Q4Ple, pb: &PleBuf, ple_src: &wgpu::Buffer) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let pc = d.desc.ple.as_ref().context("PLE layer without PLE config")?;
        let (n, m, hcn) = (dm.n, self.m, dm.hc * dm.n);
        let hist_buf = gs.ple.as_ref().context("missing PLE history")?;
        self.matmul(&pw.key, ple_src, &s.pkey, m)?;
        self.matmul(&pw.value, ple_src, &s.pval, m)?;
        // padded = [history | this batch's normed rows]
        self.copy(hist_buf, &s.ppad, dm.ple_hist * hcn, 0, 0)?;
        let prm = [n as u32, dm.hc as u32, d.desc.eps.to_bits(), dm.ple_hist as u32, 0, 0, 0, 0];
        self.r.dispatch(
            &d.ip.ple_gate,
            &d.ip.l_ple_gate,
            &[&s.pkey, &s.res, &s.pval, &pb.nk, &pb.nq, &pb.nc, &s.pgated, &s.ppad],
            bytemuck::bytes_of(&prm),
            ((m * dm.hc) as u32, 1, 1),
        )?;
        let g = self.r.elem_groups(m * hcn);
        let prm = [hcn as u32, pc.conv_k as u32, pc.ngram as u32, dm.ple_hist as u32, m as u32, g.0, 0, 0];
        self.r.dispatch(
            &d.ip.ple_conv,
            &d.ip.l_ple_conv,
            &[&s.pgated, &s.ppad, &pb.conv_w, &s.res],
            bytemuck::bytes_of(&prm),
            (g.0, g.1, 1),
        )?;
        // New history = the last `hist` rows of padded.
        self.copy(&s.ppad, hist_buf, dm.ple_hist * hcn, m * hcn, 0)
    }

    fn deltanet(
        &mut self,
        gs: &GpuSeq,
        il: usize,
        lb: &LayerBufs,
        qkv_z: &InkWRef,
        ba: &InkWRef,
        out: &InkWRef,
    ) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let desc = &d.desc;
        let m = self.m;
        let MixBuf::Lin { conv_w, adt, norm } = &lb.mix else { bail!("layer {il} is not DeltaNet") };
        let conv = gs.conv[il].as_ref().context("missing conv state")?;
        let st = gs.s[il].as_ref().context("missing DeltaNet state")?;
        let zstride = dm.qkv + dm.v_dim;
        self.matmul(qkv_z, &s.mixed, &s.qz, m)?;
        self.matmul(ba, &s.mixed, &s.ba, m)?;
        let prm = [dm.qkv as u32, desc.d_conv as u32, m as u32, zstride as u32];
        self.r.dispatch(
            &d.ip.dn_conv,
            &d.ip.l_dn_conv,
            &[&s.qz, conv_w, conv, &s.cv],
            bytemuck::bytes_of(&prm),
            ((dm.qkv as u32).div_ceil(256), 1, 1),
        )?;
        let tiles = desc.d_head.div_ceil(32);
        let q_scale = (1.0 / (desc.d_head as f32).sqrt()).to_bits();
        let prm = [
            desc.d_head as u32,
            desc.d_head as u32,
            desc.nk as u32,
            desc.nv as u32,
            m as u32,
            dm.qkv as u32,
            q_scale,
            0,
        ];
        self.r.dispatch(
            &d.ip.dn_step,
            &d.ip.l_dn_step,
            &[&s.cv, &s.ba, adt, st, &s.o],
            bytemuck::bytes_of(&prm),
            ((desc.nv * tiles) as u32, 1, 1),
        )?;
        let prm = [desc.d_head as u32, desc.nv as u32, desc.eps.to_bits(), dm.qkv as u32, zstride as u32, 0, 0, 0];
        self.r.dispatch(
            &d.ip.dn_gnorm,
            &d.ip.l_dn_gnorm,
            &[&s.o, &s.qz, norm, &s.y],
            bytemuck::bytes_of(&prm),
            ((m * desc.nv) as u32, 1, 1),
        )?;
        self.matmul(out, &s.y, &s.blk, m)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        kv: &wgpu::Buffer,
        pool: &wgpu::Buffer,
        lb: &LayerBufs,
        wq: &InkWRef,
        wk: &InkWRef,
        wv: &InkWRef,
        wo: &InkWRef,
        idx: &(InkWRef, InkWRef, Vec<f32>, Vec<f32>),
        kv_only: bool,
    ) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let desc = &d.desc;
        let m = self.m;
        let MixBuf::Att { q_norm, k_norm, idx_q_norm, idx_k_norm } = &lb.mix else { bail!("not an attention layer") };
        let (iq_w, ik_w, _, _) = idx;
        let (hd, kp) = (desc.head_dim, desc.kpool);
        if !kv_only {
            self.matmul(wq, &s.mixed, &s.qfull, m)?;
        }
        self.matmul(wk, &s.mixed, &s.kall, m)?;
        self.matmul(wv, &s.mixed, &s.vall, m)?;
        self.matmul(ik_w, &s.mixed, &s.ik, m)?;
        if !kv_only {
            self.matmul(iq_w, &s.mixed, &s.iq, m)?;
        }
        let eps = desc.eps.to_bits();
        if !kv_only {
            let prm = [desc.n_q as u32, hd as u32, desc.n_rot as u32, eps, self.pos0 as u32, 0, 0, 0];
            self.r.dispatch(
                &d.ip.q_prep,
                &d.ip.l_q_prep,
                &[&s.qfull, q_norm, &d.cos_tbl, &d.sin_tbl, &s.q],
                bytemuck::bytes_of(&prm),
                ((m * desc.n_q) as u32, 1, 1),
            )?;
        }
        let prm = [
            desc.n_kv as u32,
            hd as u32,
            desc.n_rot as u32,
            eps,
            self.pos0 as u32,
            dm.kv_row as u32,
            desc.idx_dim as u32,
            1,
        ];
        self.r.dispatch(
            &d.ip.k_prep,
            &d.ip.l_k_prep,
            &[&s.kall, &s.vall, &s.ik, k_norm, &d.cos_tbl, &d.sin_tbl, kv],
            bytemuck::bytes_of(&prm),
            ((m * desc.n_kv) as u32, 1, 1),
        )?;
        // Blocks completed by this batch.
        let (b0, b1) = (self.pos0 / kp, (self.pos0 + m) / kp);
        if b1 > b0 {
            let prm = [
                b0 as u32,
                kp as u32,
                desc.idx_dim as u32,
                desc.n_rot as u32,
                eps,
                dm.kv_row as u32,
                dm.kv_part as u32,
                0,
            ];
            self.r.dispatch(
                &d.ip.pool,
                &d.ip.l_pool,
                &[kv, idx_k_norm, &d.cos_tbl, &d.sin_tbl, pool],
                bytemuck::bytes_of(&prm),
                ((b1 - b0) as u32, 1, 1),
            )?;
        }
        if kv_only {
            return Ok(());
        }
        // Indexer top-k over the pooled blocks (only needed once some token sees more than `n_top` blocks).
        let max_nb = (self.pos0 + m) / kp;
        if max_nb > dm.n_top {
            let inv_sqrt = (1.0 / (desc.idx_dim as f32).sqrt()).to_bits();
            let prm = [
                kp as u32,
                dm.n_top as u32,
                desc.idx_heads as u32,
                desc.idx_dim as u32,
                desc.n_rot as u32,
                eps,
                self.pos0 as u32,
                dm.sc_stride as u32,
                inv_sqrt,
                0,
                0,
                0,
            ];
            self.r.dispatch(
                &d.ip.select,
                &d.ip.l_select,
                &[&s.iq, idx_q_norm, &d.cos_tbl, &d.sin_tbl, pool, &s.scores, &s.sel],
                bytemuck::bytes_of(&prm),
                (m as u32, 1, 1),
            )?;
        }
        let prm = [
            desc.n_q as u32,
            desc.n_kv as u32,
            hd as u32,
            dm.kv_row as u32,
            dm.kv_part as u32,
            kp as u32,
            dm.n_top as u32,
            self.pos0 as u32,
            desc.attn_scale.to_bits(),
            0,
            0,
            0,
        ];
        self.r.dispatch(
            &d.ip.attn,
            &d.ip.l_attn,
            &[&s.qfull, &s.q, kv, &s.sel, &s.ao],
            bytemuck::bytes_of(&prm),
            ((m * desc.n_q) as u32, 1, 1),
        )?;
        self.matmul(wo, &s.ao, &s.blk, m)
    }

    fn moe(&mut self, il: usize, l: &Q4Moe, lb: &LayerBufs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let (n, m) = (d.dims.n, self.m);
        let top_k = desc.n_used;
        let n_slots = m * top_k;
        let accel = self.accel;
        self.matmul(&l.router, &s.mixed, &s.moe_logits, m)?;
        let grouped =
            m > 1 && n_slots as u32 <= self.r.max_wg && std::env::var_os("TLLM_WGPU_NO_MOE_GROUPING").is_none();
        let prm = MoeRouteParams {
            n_tokens: m as u32,
            n_experts: desc.n_experts as u32,
            top_k: top_k as u32,
            use_sigmoid: u32::from(desc.use_sigmoid),
            norm_weights: u32::from(desc.norm_weights),
            has_bias: 0,
            weights_scale: desc.weights_scale,
            _p: (il * top_k) as u32,
        };
        let route = if desc.n_experts <= 256 && top_k <= 16 { &d.ip.route } else { &d.ip.route_ser };
        self.r.dispatch(
            route,
            &d.ip.l_route,
            &[&s.moe_logits, &d.dummy, &s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.route_hist],
            bytemuck::bytes_of(&prm),
            (m as u32, 1, 1),
        )?;
        let gate = &accel.expert_banks[&l.gate];
        let up = &accel.expert_banks[&l.up];
        let down = &accel.expert_banks[&l.down];
        // Prefill batches take the expert-sorted tiled GEMM (`tile_gemm`) when the bank types have a kernel;
        // single-token decode takes the fused gate+up+SiLU / down kernels.
        let tiled = grouped
            && std::env::var_os("TLLM_WGPU_NO_MOE_TILE").is_none()
            && crate::tile_gemm::tiled_usable(&accel.pipelines.moe, &[gate, up, down], m, n_slots, desc.n_experts);
        let fused = if m == 1 {
            d.moe_pipes.get(&(gate.ty, Some(up.ty), moe_threads(gate.n_in))).zip(d.moe_pipes.get(&(
                down.ty,
                None,
                moe_threads(down.n_in),
            )))
        } else {
            None
        };
        if tiled {
            let moe = &accel.pipelines.moe;
            let l3 = &accel.pipelines.layout_ro3_rw;
            let (ne, jobs, args) = (desc.n_experts, &s.moe_jobs, &s.moe_args);
            self.r.tile_jobs(moe, &s.moe_route, jobs, args, gate, down, n_slots, ne)?;
            self.r.tiled_mul_mat_id(moe, l3, gate, &s.mixed, jobs, &s.moe_g, args, top_k, n_slots, ne, 0)?;
            self.r.tiled_mul_mat_id(moe, l3, up, &s.mixed, jobs, &s.moe_u, args, top_k, n_slots, ne, 0)?;
            self.silu_mul(&s.moe_g, &s.moe_u, &s.moe_mid, n_slots * l.n_ff)?;
            self.r.tiled_mul_mat_id(moe, l3, down, &s.moe_mid, jobs, &s.moe_fd, args, 1, n_slots, ne, 16)?;
        } else if let Some((p_gu, p_dn)) = fused {
            let t_gu = moe_threads(gate.n_in);
            let prm = [
                gate.n_in as u32,
                gate.n_out as u32,
                n_slots as u32,
                0,
                gate.exp_stride_bytes as u32,
                gate.chunks[0].w_off(),
                up.chunks[0].w_off(),
                up.exp_stride_bytes as u32,
            ];
            self.r.dispatch(
                p_gu,
                &d.l_moe2,
                &[&s.mixed, &gate.chunks[0], &up.chunks[0], &s.moe_jobs, &s.moe_mid],
                bytemuck::bytes_of(&prm),
                ((gate.n_out as u32).div_ceil(256 / t_gu), 1, n_slots as u32),
            )?;
            let t_dn = moe_threads(down.n_in);
            let prm = [
                down.n_in as u32,
                down.n_out as u32,
                n_slots as u32,
                0,
                down.exp_stride_bytes as u32,
                down.chunks[0].w_off(),
                0,
                0,
            ];
            self.r.dispatch(
                p_dn,
                &d.l_moe1,
                &[&s.moe_mid, &down.chunks[0], &s.moe_jobs_dn, &s.moe_fd],
                bytemuck::bytes_of(&prm),
                ((down.n_out as u32).div_ceil(256 / t_dn), 1, n_slots as u32),
            )?;
        } else {
            if grouped {
                let pl = &accel.pipelines;
                let (gx_gu, gy_gu) = pl.moe.mul_mat_id_groups_for(gate.ty, gate.n_out, gate.n_in, self.r.max_wg);
                let (gx_dn, gy_dn) = pl.moe.mul_mat_id_groups_for(down.ty, down.n_out, down.n_in, self.r.max_wg);
                // gate and up may use different kernels (and so grid shapes); the grouped record serves the gate/up
                // pair only when their grids agree.
                let (gx_u, gy_u) = pl.moe.mul_mat_id_groups_for(up.ty, up.n_out, up.n_in, self.r.max_wg);
                if (gx_u, gy_u) != (gx_gu, gy_gu) {
                    bail!("gate / up banks need different dispatch grids");
                }
                let prm = [n_slots as u32, top_k as u32, desc.n_experts as u32, gx_gu, gy_gu, gx_dn, gy_dn, 0u32];
                self.r.dispatch(
                    &d.ip.group_jobs,
                    &d.ip.l_group_jobs,
                    &[&s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.moe_args],
                    bytemuck::bytes_of(&prm),
                    (1, 1, 1),
                )?;
            }
            self.mul_mat_id(gate, &s.mixed, &s.moe_jobs, &s.moe_g, n_slots, grouped.then_some(0))?;
            self.mul_mat_id(up, &s.mixed, &s.moe_jobs, &s.moe_u, n_slots, grouped.then_some(0))?;
            self.silu_mul(&s.moe_g, &s.moe_u, &s.moe_mid, n_slots * l.n_ff)?;
            self.mul_mat_id(down, &s.moe_mid, &s.moe_jobs_dn, &s.moe_fd, n_slots, grouped.then_some(16))?;
        }
        if l.shared.is_none() {
            let pl = &accel.pipelines;
            let g = self.r.elem_groups(m * n);
            let prm = MoeCombineParams { n_tokens: m as u32, hidden: n as u32, top_k: top_k as u32, wg_x: g.0 };
            self.r.dispatch(
                &pl.moe.combine,
                &pl.layout_ro_ro_rw,
                &[&s.moe_fd, &s.moe_route, &s.moe_out],
                bytemuck::bytes_of(&prm),
                (g.0, g.1, 1),
            )?;
        }
        if let Some((sg, su, sd, _)) = &l.shared {
            let glu = (|| {
                let a = accel.weights.get(&sg.name)?;
                let b = accel.weights.get(&su.name)?;
                (m == 1
                    && self.q8mv_ok(a.ty, sg.n_in)
                    && self.q8mv_ok(b.ty, su.n_in)
                    && (sg.n_in, sg.n_out) == (su.n_in, su.n_out))
                    .then_some((a, b))
            })();
            if let Some((a, b)) = glu {
                let t = q8_threads(sg.n_in, sg.n_out);
                let (gx, gy) = tiled_workgroups((sg.n_out as u32).div_ceil(256 / t as u32), self.r.max_wg);
                let prm = [sg.n_in as u32, sg.n_out as u32, 1, gx, a.chunks[0].buf.w_off(), b.chunks[0].buf.w_off()];
                self.r.dispatch(
                    &d.ip.q8glu[(t.trailing_zeros() - 4) as usize],
                    &accel.pipelines.layout_ro3_rw,
                    &[&s.mixed, &a.chunks[0].buf, &b.chunks[0].buf, &s.sh_mid],
                    bytemuck::bytes_of(&prm),
                    (gx, gy, 1),
                )?;
            } else {
                self.matmul(sg, &s.mixed, &s.sh_g, m)?;
                self.matmul(su, &s.mixed, &s.sh_u, m)?;
                self.silu_mul(&s.sh_g, &s.sh_u, &s.sh_mid, m * sg.n_out)?;
            }
            self.matmul(sd, &s.sh_mid, &s.sh_out, m)?;
            let gw = lb.shared_gate.as_ref().context("missing shared-expert gate")?;
            let prm = [n as u32, top_k as u32, 0u32, 0u32];
            self.r.dispatch(
                &d.ip.moe_final,
                &d.ip.l_moe_final,
                &[&s.mixed, gw, &s.sh_out, &s.moe_fd, &s.moe_route, &s.moe_out],
                bytemuck::bytes_of(&prm),
                (m as u32, 1, 1),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::WgpuBackend;
    use crate::cpu::qwen4_test::{build_synthetic_qwen4_gguf, build_synthetic_qwen4_gguf_opts, item};
    use crate::cpu::TieredBudget;
    use tllm_core::engine::Backend;

    fn agree(c: &[f32], g: &[f32], what: &str) {
        assert_eq!(c.len(), g.len(), "{what}: logits length");
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in c.iter().zip(g) {
            dot += a as f64 * b as f64;
            na += a as f64 * a as f64;
            nb += b as f64 * b as f64;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let md = c.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        assert!(cos >= 0.9999 && md < 5e-3, "{what}: cosine {cos}, max diff {md}");
        assert_eq!(am(c), am(g), "{what}: argmax");
    }

    /// The Qwen4 resident graph (hyper-connections, GDN, QSA with sparse block selection, PLE, MoE + shared expert)
    /// must reproduce the CPU reference across prefill -> decode -> verify -> truncate -> decode.
    fn qwen4_graph_parity(path: std::path::PathBuf) {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("qwen4 resident graph test SKIPPED: no wgpu adapter");
            return;
        }
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = crate::cpu::CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.qwen4_decode_active(), "Qwen4 GPU graph must be active");
        // Includes the PLE EOS token (23) mid-prompt, and enough tokens for sparse block selection (budget = 2 blocks).
        let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 23, 6, 2, 11, 13, 1, 5];
        let seq = 1u64;
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &g[0], "prefill");
        let mut pos = prompt.len();
        for tok in [6u32, 8, 10, 9, 11, 3] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &g[0], &format!("decode pos {pos}"));
            pos += 1;
        }
        // Speculative verify of 3 tokens, accept 1 and roll back.
        let c_ver = cpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
        let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
        assert_eq!(g_ver.len(), 3);
        for i in 0..3 {
            agree(&c_ver[i], &g_ver[i], &format!("verify row {i}"));
        }
        pos += 1;
        cpu.truncate_seq(seq, pos);
        gpu.truncate_seq(seq, pos);
        for tok in [4u32, 12, 13] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &g[0], &format!("decode after truncate pos {pos}"));
            pos += 1;
        }
        // Roll back two decode steps and replay them as one chunk.
        cpu.truncate_seq(seq, pos - 2);
        gpu.truncate_seq(seq, pos - 2);
        let c = cpu.forward(&[item(seq, vec![12, 13, 2], pos - 2)]).unwrap();
        let g = gpu.forward(&[item(seq, vec![12, 13, 2], pos - 2)]).unwrap();
        agree(&c[0], &g[0], "chunk after truncate");
        // A fresh sequence prefilled in two chunks equals the one-shot prefill.
        gpu.forward(&[item(9, prompt[..9].to_vec(), 0)]).unwrap();
        let g2 = gpu.forward(&[item(9, prompt[9..].to_vec(), 9)]).unwrap();
        let c9 = cpu.forward(&[item(9, prompt.clone(), 0)]).unwrap();
        agree(&c9[0], &g2[0], "chunked prefill");
        // Back to zero and re-prefill.
        gpu.truncate_seq(seq, 0);
        cpu.truncate_seq(seq, 0);
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &g[0], "re-prefill after truncate(0)");
        assert!(gpu.qwen4_decode_active());
    }

    fn am(v: &[f32]) -> u32 {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
    }

    /// The GPU MTP head (catch-up KV passes, hidden-row window, draft chain, rollback) reproduces the CPU oracle
    /// across prefill chunks -> propose -> verify -> partial accept -> truncate -> propose ...
    fn qwen4_mtp_parity(bf16: bool) {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("qwen4 mtp test SKIPPED: no wgpu adapter");
            return;
        }
        let path = build_synthetic_qwen4_gguf_opts(if bf16 { "mtp-gpu-bf16" } else { "mtp-gpu" }, bf16, true);
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = crate::cpu::CpuGgufBackend::load(&path, budget).unwrap();
        cpu.q4_capture_hidden();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.qwen4_decode_active() && gpu.qwen4_mtp_available(), "the MTP head must be resident");
        assert!(gpu.set_qwen4_mtp(true));
        let seq = 1u64;
        let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 23, 6, 2, 11, 13, 1, 5];
        // Prefill in two chunks (the second starts mid-window).
        cpu.forward(&[item(seq, prompt[..9].to_vec(), 0)]).unwrap();
        gpu.forward(&[item(seq, prompt[..9].to_vec(), 0)]).unwrap();
        let c = cpu.forward(&[item(seq, prompt[9..].to_vec(), 9)]).unwrap();
        let g = gpu.forward(&[item(seq, prompt[9..].to_vec(), 9)]).unwrap();
        agree(&c[0], &g[0], "prefill");
        let mut hist = prompt.clone();
        hist.push(am(&c[0]));
        let k = 3usize;
        let mut drafted = 0usize;
        for round in 0..6 {
            let (cd, crow) = cpu.q4_mtp_propose(seq, &hist, k).unwrap();
            let (gd, grow) = gpu.qwen4_mtp_draft_debug(seq, &hist, k).unwrap();
            assert_eq!(gd.len(), k, "round {round}: GPU drafted {}", gd.len());
            for i in 0..k {
                agree(&crow[i], &grow[i], &format!("round {round} draft logits {i}"));
            }
            assert_eq!(cd, gd, "round {round}: draft tokens");
            drafted += gd.len();
            // Verify [last, drafts...] on both targets, accept the leading run that matches the CPU target.
            let base = hist.len() - 1;
            let mut vin = vec![*hist.last().unwrap()];
            vin.extend_from_slice(&cd);
            let cv = cpu.verify_draft(seq, base, &vin, &[0]).unwrap();
            let gv = gpu.verify_draft(seq, base, &vin, &[0]).unwrap();
            for i in 0..vin.len() {
                agree(&cv[i], &gv[i], &format!("round {round} verify row {i}"));
            }
            let mut emitted = Vec::new();
            for (i, &d) in cd.iter().enumerate() {
                let t = am(&cv[i]);
                emitted.push(t);
                if t != d {
                    break;
                }
            }
            if emitted.len() == cd.len() && *emitted.last().unwrap() == *cd.last().unwrap() {
                emitted.push(am(&cv[cd.len()]));
            }
            // Force variety: in some rounds accept nothing beyond the first target token.
            if round % 3 == 2 {
                emitted.truncate(1);
            }
            hist.extend_from_slice(&emitted);
            cpu.truncate_seq(seq, hist.len() - 1);
            gpu.truncate_seq(seq, hist.len() - 1);
            if round == 3 {
                // A plain decode step between rounds (no propose) keeps the window contiguous.
                let t = *hist.last().unwrap();
                let c = cpu.forward(&[item(seq, vec![t], hist.len() - 1)]).unwrap();
                let g = gpu.forward(&[item(seq, vec![t], hist.len() - 1)]).unwrap();
                agree(&c[0], &g[0], "plain step");
                hist.push(am(&c[0]));
            }
        }
        assert!(drafted > 0);
        // Rolling all the way back to 0 and starting over resets the MTP state.
        cpu.truncate_seq(seq, 0);
        gpu.truncate_seq(seq, 0);
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let mut h2 = prompt.clone();
        h2.push(am(&c[0]));
        cpu.q4_drop_mtp_kv(seq);
        let (cd, crow) = cpu.q4_mtp_propose(seq, &h2, 2).unwrap();
        let (gd, grow) = gpu.qwen4_mtp_draft_debug(seq, &h2, 2).unwrap();
        assert_eq!(cd, gd);
        agree(&crow[1], &grow[1], "after reset");
    }

    #[test]
    fn qwen4_mtp_gpu_matches_cpu_oracle() {
        qwen4_mtp_parity(false);
    }

    #[test]
    fn qwen4_mtp_bf16_gpu_matches_cpu_oracle() {
        qwen4_mtp_parity(true);
    }

    /// Greedy decoding with MTP speculation (the engine's draft / verify / truncate loop) produces exactly the
    /// tokens of plain greedy decoding.
    #[test]
    fn qwen4_mtp_speculation_is_lossless() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let path = build_synthetic_qwen4_gguf_opts("mtp-lossless", false, true);
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut plain = WgpuBackend::load(&path, budget, None).unwrap();
        let mut spec = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(plain.qwen4_decode_active() && !plain.qwen4_mtp_active());
        assert!(spec.set_qwen4_mtp(true));
        let prompt = vec![1u32, 3, 5, 7, 2, 4, 8, 6, 9, 11];
        let n_new = 50usize;
        let logits = plain.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        let mut want = prompt.clone();
        want.push(am(&logits[0]));
        while want.len() < prompt.len() + n_new {
            let pos = want.len() - 1;
            let l = plain.forward(&[item(1, vec![want[pos]], pos)]).unwrap();
            want.push(am(&l[0]));
        }
        let logits = spec.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        let mut got = prompt.clone();
        got.push(am(&logits[0]));
        let (mut drafted, mut accepted, mut rounds) = (0usize, 0usize, 0usize);
        while got.len() < prompt.len() + n_new {
            let mut draft = spec.propose_draft(1, &got, 3).unwrap();
            let base = got.len() - 1;
            // The synthetic head accepts almost nothing: substitute the true continuation in some rounds (the MTP
            // state is advanced by `propose_draft` either way) so full / partial acceptance and the bonus token are
            // exercised too.
            let nd = draft.len();
            if nd > 0 && base + 1 + nd <= want.len() {
                match rounds % 3 {
                    1 => draft.copy_from_slice(&want[base + 1..base + 1 + nd]),
                    2 => {
                        draft.copy_from_slice(&want[base + 1..base + 1 + nd]);
                        let last = nd - 1;
                        draft[last] = (draft[last] + 1) % 20;
                    }
                    _ => {}
                }
            }
            if draft.is_empty() {
                let l = spec.forward(&[item(1, vec![got[base]], base)]).unwrap();
                got.push(am(&l[0]));
                continue;
            }
            let mut vin = vec![got[base]];
            vin.extend_from_slice(&draft);
            let rows = spec.verify_draft(1, base, &vin, &[0]).unwrap();
            drafted += draft.len();
            rounds += 1;
            let mut all = true;
            for (i, &d) in draft.iter().enumerate() {
                let t = am(&rows[i]);
                got.push(t);
                if t != d {
                    all = false;
                    break;
                }
                accepted += 1;
            }
            if all {
                got.push(am(&rows[draft.len()]));
            }
            spec.truncate_seq(1, got.len() - 1);
        }
        got.truncate(want.len());
        assert_eq!(got, want, "MTP speculation changed the greedy output");
        eprintln!("mtp lossless: {rounds} rounds, drafted {drafted}, accepted {accepted}");
        assert!(drafted > 0, "MTP never drafted");
    }

    #[test]
    fn qwen4_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
        qwen4_graph_parity(build_synthetic_qwen4_gguf("gpu", false));
    }

    #[test]
    fn qwen4_bf16_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
        qwen4_graph_parity(build_synthetic_qwen4_gguf("gpu-bf16", true));
    }

    /// `forward_step` with on-GPU greedy sampling reads no logits; it once blocked forever on the map callback.
    #[test]
    fn qwen4_forward_step_greedy_matches_cpu() {
        use tllm_core::engine::StepLogits;
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let d2 = done.clone();
        std::thread::spawn(move || {
            for _ in 0..1500 {
                std::thread::sleep(std::time::Duration::from_millis(200));
                if d2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
            }
            eprintln!("qwen4 forward_step greedy hung (>300 s)");
            std::process::abort();
        });
        let path = build_synthetic_qwen4_gguf("greedy_step", false);
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = crate::cpu::CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.qwen4_decode_active());
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
        let prompt = vec![1u32, 3, 5, 7, 2, 4];
        let c = cpu.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        let mut want = am(&c[0]);
        gpu.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        let mut got = want;
        for (i, pos) in (prompt.len()..).take(4).enumerate() {
            let c = cpu.forward(&[item(1, vec![want], pos)]).unwrap();
            want = am(&c[0]);
            let StepLogits::GreedyToken(t) = gpu.forward_step(&[item(1, vec![got], pos)], &[true]).unwrap()[0] else {
                panic!("expected a greedy token")
            };
            got = t;
            assert_eq!(got, want, "decode step {i}");
        }
        done.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}
