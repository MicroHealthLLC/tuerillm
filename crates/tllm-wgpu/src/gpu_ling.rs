//! GPU-resident single-command-buffer forward pass for Ling-3.2-Air (`bailingmoe3`).
//!
//! One decode token, one prefill chunk or a speculative-verify wave is recorded into one command buffer:
//!
//! - Kimi-Delta-Attention layers (private kernels: per-channel gated delta rule, short convs, gated head norm),
//! - absorbed-MLA layers (latent KV row `[kv | k_pe]`, q absorption through `attn_k_b`, online-softmax latent
//!   attention, `attn_v_b` expansion with the sigmoid head gate),
//! - the dense SwiGLU head layers and the 512-expert group-limited sigmoid MoE (router + job tables fused,
//!   expert-grouped prefill) with the shared expert,
//! - the output norm, LM head and optional GPU sampling.
//!
//! The GPU copy of the KV / recurrent state is **authoritative** (no per-step readback): `truncate_seq` restores a
//! GPU-side recurrent snapshot taken before every forward (and every verify token).

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;

use crate::backend::WgpuAccel;
use crate::cpu::{CpuGgufBackend, InkWRef, LingDesc, LingFfnDesc, LingMixDesc, LingQDesc};
use crate::expert_arena::{
    arena_ahead_copy, arena_ahead_plan, arena_route, arena_wave_load, pred_cands, read_seg, Ahead, PredTarget,
    PRED_ROWS,
};
use crate::expert_predict::MAX_LEAD;
use crate::gpu_decode::{
    check_kquant_align, f32_buf, scratch_buf, staging_buf, CopyParams, Pipes, Rec, ScaleParams, PARAM_SLOT, PARAM_SLOTS,
};
use crate::gpu_inkling::INK_GROUP_JOBS_WGSL;
use crate::gpu_ling_shaders::*;
use crate::gpu_sample::{GpuSampler, SampleReq};
use crate::moe_shaders::{MoeCombineParams, MoePackJobsParams, MoeRouteParams, MulMatIdParams, MOE_JOB_STRIDE};
use crate::shaders::{tiled_workgroups, ElemParams, MatvecParams, RmsNormParams};

macro_rules! ldbg {
    ($($t:tt)*) => {{
        if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
            eprintln!("[ling] {}", stringify!($($t)*));
        }
        tracing::info!($($t)*);
    }};
}

/// Verify tokens per submission (the parameter ring bounds it further).
const MAX_WAVE_TOKENS: usize = 8;

fn snap_slots() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_WGPU_LING_SNAPS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3))
}

struct LingPipes {
    kda_conv: wgpu::ComputePipeline,
    kda_step: wgpu::ComputePipeline,
    mla_kv: wgpu::ComputePipeline,
    mla_q: wgpu::ComputePipeline,
    mla_attn: wgpu::ComputePipeline,
    mla_vb: wgpu::ComputePipeline,
    route: wgpu::ComputePipeline,
    group_jobs: wgpu::ComputePipeline,
    l_kda_conv: wgpu::BindGroupLayout,
    l_kda_step: wgpu::BindGroupLayout,
    l_mla_kv: wgpu::BindGroupLayout,
    l_mla_q: wgpu::BindGroupLayout,
    l_mla_attn: wgpu::BindGroupLayout,
    l_mla_vb: wgpu::BindGroupLayout,
    l_route: wgpu::BindGroupLayout,
    l_group_jobs: wgpu::BindGroupLayout,
}

impl LingPipes {
    fn new(device: &wgpu::Device) -> Self {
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
        let l_kda_conv = layout("ling-kda-conv", &[t, t, f, f]);
        let l_kda_step = layout("ling-kda-step", &[t, t, t, t, t, t, f, f]);
        let l_mla_kv = layout("ling-mla-kv", &[t, t, t, t, f]);
        let l_mla_q = layout("ling-mla-q", &[t, t, t, t, f]);
        let l_mla_attn = layout("ling-mla-attn", &[t, t, f]);
        let l_mla_vb = layout("ling-mla-vb", &[t, t, t, f]);
        let l_route = layout("ling-route", &[t, t, f, f, f, f]);
        let l_group_jobs = layout("ling-group-jobs", &[t, f, f, f]);
        Self {
            kda_conv: make("ling-kda-conv", LING_KDA_CONV_WGSL, &l_kda_conv),
            kda_step: make("ling-kda-step", LING_KDA_STEP_WGSL, &l_kda_step),
            mla_kv: make("ling-mla-kv", LING_MLA_KV_WGSL, &l_mla_kv),
            mla_q: make("ling-mla-q", LING_MLA_Q_WGSL, &l_mla_q),
            mla_attn: make("ling-mla-attn", LING_MLA_ATTN_WGSL, &l_mla_attn),
            mla_vb: make("ling-mla-vb", LING_MLA_VB_WGSL, &l_mla_vb),
            route: make("ling-route", &ling_route_wgsl(), &l_route),
            group_jobs: make("ling-group-jobs", INK_GROUP_JOBS_WGSL, &l_group_jobs),
            l_kda_conv,
            l_kda_step,
            l_mla_kv,
            l_mla_q,
            l_mla_attn,
            l_mla_vb,
            l_route,
            l_group_jobs,
        }
    }
}

enum MixBuf {
    Kda { conv_w: wgpu::Buffer, adt: wgpu::Buffer, o_norm: wgpu::Buffer },
    Mla { kv_norm: wgpu::Buffer, k_b: wgpu::Buffer, v_b: wgpu::Buffer, q_norm: Option<wgpu::Buffer> },
}

struct LayerBufs {
    attn_norm: wgpu::Buffer,
    ffn_norm: wgpu::Buffer,
    mix: MixBuf,
    /// MoE selection bias.
    bias: Option<wgpu::Buffer>,
}

struct SnapSlot {
    /// Position the snapshot restores (`usize::MAX` = empty).
    pos: usize,
    conv: Vec<Option<wgpu::Buffer>>,
    s: Vec<Option<wgpu::Buffer>>,
}

struct GpuSeq {
    /// Per MLA layer: `[cap][kv_row]` latent rows.
    kv: Vec<Option<wgpu::Buffer>>,
    /// Per KDA layer: conv history `[3][d_conv - 1][d_inner]` and the delta matrices `[head][j][i]`.
    conv: Vec<Option<wgpu::Buffer>>,
    s: Vec<Option<wgpu::Buffer>>,
    snaps: Vec<SnapSlot>,
    snap_next: usize,
    cap: usize,
    len: usize,
    /// A truncate had no snapshot to restore: the recurrent state is gone.
    lost: Option<usize>,
}

/// Activation scratch sized for `m_cap` tokens.
struct Scratch {
    m_cap: usize,
    emb: wgpu::Buffer,
    emb1: wgpu::Buffer,
    x: wgpu::Buffer,
    xn: wgpu::Buffer,
    blk: wgpu::Buffer,
    qp: wgpu::Buffer,
    kp: wgpu::Buffer,
    vp: wgpu::Buffer,
    fp: wgpu::Buffer,
    gp: wgpu::Buffer,
    bp: wgpu::Buffer,
    cqkv: wgpu::Buffer,
    y: wgpu::Buffer,
    ql: wgpu::Buffer,
    qln: wgpu::Buffer,
    qfull: wgpu::Buffer,
    kva: wgpu::Buffer,
    gts: wgpu::Buffer,
    qabs: wgpu::Buffer,
    olat: wgpu::Buffer,
    ctx: wgpu::Buffer,
    dg: wgpu::Buffer,
    du: wgpu::Buffer,
    dmid: wgpu::Buffer,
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
    moe_pred: wgpu::Buffer,
    moe_pred_xn: wgpu::Buffer,
    moe_pred_route: Vec<wgpu::Buffer>,
    staging_seg: wgpu::Buffer,
    logits_one: wgpu::Buffer,
    logits: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
}

/// Static sizes derived from the model description.
struct Dims {
    n: usize,
    di: usize,
    qh: usize,
    row: usize,
    q_lora: usize,
    max_dense: usize,
    max_ff: usize,
    max_sff: usize,
    half: usize,
    conv_len: usize,
    s_len: usize,
    max_tokens: usize,
}

pub(crate) struct LingGpuDecoder {
    /// Per layer: experts resident in the VRAM arena (`usize::MAX` = dense or fully resident).
    moe_hot: Vec<usize>,
    moe_cache: std::sync::Mutex<crate::gpu_decode::MoeCache>,
    desc: LingDesc,
    dims: Dims,
    base: Pipes,
    ip: LingPipes,
    layers: Vec<LayerBufs>,
    out_norm: wgpu::Buffer,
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
}

fn rd_buf(device: &wgpu::Device, label: &str, floats: usize) -> wgpu::Buffer {
    scratch_buf(device, label, floats.max(4))
}

fn check_buf_limit(bytes: usize, limit: u64, what: &str) -> Result<()> {
    if bytes as u64 > limit {
        bail!("Ling GPU scratch {what} ({bytes} B) exceeds the adapter's max buffer ({limit} B)");
    }
    Ok(())
}

impl Scratch {
    fn allocate(device: &wgpu::Device, d: &LingDesc, dm: &Dims, m: usize, wave_cap: usize) -> Self {
        let n = dm.n;
        let b = |label: &str, floats: usize| rd_buf(device, label, floats);
        let topk = d.n_used;
        let nh = d.n_head;
        Self {
            m_cap: m,
            emb: b("ling_emb", m * n),
            emb1: b("ling_emb1", n),
            x: b("ling_x", m * n),
            xn: b("ling_xn", m * n),
            blk: b("ling_blk", m * n),
            qp: b("ling_qp", m * dm.di),
            kp: b("ling_kp", m * dm.di),
            vp: b("ling_vp", m * dm.di),
            fp: b("ling_fp", m * dm.di),
            gp: b("ling_gp", m * dm.di),
            bp: b("ling_bp", m * nh),
            cqkv: b("ling_cqkv", 3 * m * dm.di),
            y: b("ling_y", m * dm.di),
            ql: b("ling_ql", m * dm.q_lora.max(1)),
            qln: b("ling_qln", m * dm.q_lora.max(1)),
            qfull: b("ling_qfull", m * nh * dm.qh),
            kva: b("ling_kva", m * dm.row),
            gts: b("ling_gts", m * nh),
            qabs: b("ling_qabs", m * nh * dm.row),
            olat: b("ling_olat", m * nh * d.kv_lora),
            ctx: b("ling_ctx", m * nh * d.v_head),
            dg: b("ling_dg", m * dm.max_dense),
            du: b("ling_du", m * dm.max_dense),
            dmid: b("ling_dmid", m * dm.max_dense),
            moe_logits: b("ling_moe_logits", m * d.n_experts),
            moe_route: b("ling_moe_route", m * topk * 2),
            moe_jobs: b("ling_moe_jobs", m * topk * MOE_JOB_STRIDE),
            moe_jobs_dn: b("ling_moe_jobs_dn", m * topk * MOE_JOB_STRIDE),
            moe_args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ling_moe_args"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            route_hist: b("ling_route_hist", d.layers.len() * topk),
            moe_g: b("ling_moe_g", m * topk * dm.max_ff),
            moe_u: b("ling_moe_u", m * topk * dm.max_ff),
            moe_mid: b("ling_moe_mid", m * topk * dm.max_ff),
            moe_fd: b("ling_moe_fd", m * topk * n),
            moe_out: b("ling_moe_out", m * n),
            sh_g: b("ling_sh_g", m * dm.max_sff),
            sh_u: b("ling_sh_u", m * dm.max_sff),
            sh_mid: b("ling_sh_mid", m * dm.max_sff),
            sh_out: b("ling_sh_out", m * n),
            moe_pred: b("ling_moe_pred", PRED_ROWS * d.n_experts),
            moe_pred_xn: b("ling_moe_pred_xn", PRED_ROWS * n),
            moe_pred_route: (0..MAX_LEAD)
                .map(|_| b("ling_moe_pred_route", PRED_ROWS * 2 * pred_cands(topk, d.n_experts).max(1)))
                .collect(),
            staging_seg: staging_buf(
                device,
                "ling_staging_seg",
                m * topk * 2 + MAX_LEAD * PRED_ROWS * 2 * pred_cands(topk, d.n_experts).max(1),
            ),
            logits_one: b("ling_logits_one", d.vocab),
            logits: b("ling_logits", wave_cap * d.vocab),
            staging_logits: staging_buf(device, "ling_staging_logits", wave_cap * d.vocab),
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
        res.with_context(|| format!("mapping ling readback {i}"))?;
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

impl LingGpuDecoder {
    /// Build the graph when every weight it needs is resident in VRAM (dense weights and all routed experts in
    /// single-chunk banks). Returns `None` (per-op path) otherwise.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some()
            || std::env::var_os("TLLM_WGPU_NO_LING_GRAPH").is_some()
        {
            return None;
        }
        let desc = inner.ling_desc()?;
        let device = &accel.device;
        let n = desc.hidden;
        let reject = |why: &str| {
            if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                eprintln!("[ling] disabled: {why}");
            }
            tracing::info!("Ling GPU graph disabled: {why}");
        };
        let (nh, hd) = (desc.n_head, desc.kda_dim);
        let (nope, rope, lat, vh) = (desc.qk_nope, desc.qk_rope, desc.kv_lora, desc.v_head);
        if desc.layers.is_empty()
            || hd == 0
            || hd > 128
            || desc.d_conv < 2
            || rope == 0
            || !rope.is_multiple_of(2)
            || lat == 0
            || lat > 1024
            || nope > 512
            || lat + rope > 1280
            || vh == 0
            || nh == 0
            || nh * hd > 1 << 20
        {
            reject("unsupported geometry");
            return None;
        }
        let check_w = |w: &InkWRef, is_head: bool| -> bool {
            let Some(gw) = accel.weights.get(&w.name) else {
                if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                    eprintln!("[ling] not resident: {}", w.name);
                }
                return false;
            };
            if !is_head && gw.chunks.len() != 1 {
                ldbg!(tensor = %w.name, "Ling GPU graph disabled: chunked weight");
                return false;
            }
            accel.pipelines.matvec_pipeline_for(gw.ty, w.n_in).is_some() && check_kquant_align(gw.ty, w.n_in)
        };
        if desc.lm_head.n_in != n || desc.lm_head.n_out != desc.vocab || !check_w(&desc.lm_head, true) {
            reject("LM head");
            return None;
        }
        let di = nh * hd;
        let qh = nope + rope;
        let row = lat + rope;
        let mut q_lora = 0usize;
        let mut max_dense = 1usize;
        let mut max_ff = 1usize;
        let mut max_sff = 1usize;
        let mut moe_hot: Vec<usize> = Vec::with_capacity(desc.layers.len());
        for (il, l) in desc.layers.iter().enumerate() {
            let mut ok = l.attn_norm.len() == n && l.ffn_norm.len() == n;
            match &l.mix {
                LingMixDesc::Kda { q, k, v, f_a, beta, g_a, out, conv, adt, o_norm } => {
                    ok &= [q, k, v, f_a, g_a].iter().all(|w| w.n_in == n && w.n_out == di)
                        && beta.n_in == n
                        && beta.n_out == nh
                        && out.n_in == di
                        && out.n_out == n
                        && conv.len() == 3 * di * desc.d_conv
                        && adt.len() == nh + di
                        && o_norm.len() == hd
                        && [q, k, v, f_a, beta, g_a, out].iter().all(|w| check_w(w, false));
                }
                LingMixDesc::Mla { q, kv_a, kv_norm, k_b, v_b, gate, out } => {
                    ok &= kv_a.n_in == n
                        && kv_a.n_out == row
                        && kv_norm.len() == lat
                        && k_b.len() == nh * lat * nope
                        && v_b.len() == nh * lat * vh
                        && gate.n_out == nh
                        && out.n_in == nh * vh
                        && out.n_out == n
                        && [kv_a, gate, out].iter().all(|w| check_w(w, false));
                    match q {
                        LingQDesc::Plain(wq) => ok &= wq.n_out == nh * qh && check_w(wq, false),
                        LingQDesc::Lora { a, norm, b } => {
                            ok &= b.n_out == nh * qh && a.n_out == norm.len() && b.n_in == a.n_out;
                            ok &= check_w(a, false) && check_w(b, false);
                            q_lora = q_lora.max(a.n_out);
                        }
                    }
                }
            }
            match &l.ffn {
                LingFfnDesc::Dense { gate, up, down } => {
                    moe_hot.push(usize::MAX);
                    ok &= gate.n_out == up.n_out
                        && down.n_in == gate.n_out
                        && down.n_out == n
                        && [gate, up, down].iter().all(|w| check_w(w, false));
                    max_dense = max_dense.max(gate.n_out);
                }
                LingFfnDesc::Moe { router, bias, gate, up, down, n_ff, shared } => {
                    ok &= router.n_out == desc.n_experts
                        && router.n_in == n
                        && bias.len() == desc.n_experts
                        && check_w(router, false);
                    let mut hot = desc.n_experts;
                    for name in [gate, up, down] {
                        match accel.expert_banks.get(name) {
                            Some(b)
                                if b.chunks.len() == 1
                                    && b.n_vram_experts >= desc.n_used.min(desc.n_experts)
                                    && accel.pipelines.moe.mul_mat_id_pipeline_for(b.ty, b.n_in).is_some()
                                    && check_kquant_align(b.ty, b.n_in) =>
                            {
                                hot = hot.min(b.n_vram_experts);
                            }
                            _ => {
                                ldbg!(layer = il, bank = %name, "Ling GPU graph disabled: expert bank unusable");
                                return None;
                            }
                        }
                    }
                    moe_hot.push(if hot >= desc.n_experts { usize::MAX } else { hot });
                    let (g, u, dn) = (&accel.expert_banks[gate], &accel.expert_banks[up], &accel.expert_banks[down]);
                    ok &= g.n_out == *n_ff && u.n_out == *n_ff && g.n_in == n && dn.n_in == *n_ff && dn.n_out == n;
                    max_ff = max_ff.max(*n_ff);
                    if let Some((sg, su, sd)) = shared {
                        ok &= sg.n_in == n
                            && su.n_in == n
                            && sg.n_out == su.n_out
                            && sd.n_in == sg.n_out
                            && sd.n_out == n
                            && [sg, su, sd].iter().all(|w| check_w(w, false));
                        max_sff = max_sff.max(sg.n_out);
                    }
                }
            }
            if !ok {
                ldbg!(layer = il, "Ling GPU graph disabled: layer checks failed");
                return None;
            }
        }
        if desc.n_used == 0 || desc.n_used > desc.n_experts || desc.n_experts > 1024 || desc.groups > 64 {
            reject("unexpected expert geometry");
            return None;
        }
        if desc.groups > 1 && (!desc.n_experts.is_multiple_of(desc.groups) || desc.groups_used > desc.groups) {
            reject("unexpected expert groups");
            return None;
        }

        let max_tokens = {
            let by_buf = accel.max_single_buf as usize / (row * 4).max(1);
            desc.max_context.max(1).min(by_buf).min(1 << 20)
        };
        if max_tokens < 64 {
            reject("KV buffer limit");
            return None;
        }
        let dims = Dims {
            n,
            di,
            qh,
            row,
            q_lora,
            max_dense,
            max_ff,
            max_sff,
            half: rope / 2,
            conv_len: 3 * (desc.d_conv - 1) * di,
            s_len: nh * hd * hd,
            max_tokens,
        };
        let lim = accel.max_single_buf as usize;
        let max_kb = desc.layers.iter().map(|l| match &l.mix {
            LingMixDesc::Mla { k_b, v_b, .. } => k_b.len().max(v_b.len()) * 4,
            _ => 0,
        });
        if desc.vocab * 4 > lim || dims.s_len * 4 > lim || max_kb.max().unwrap_or(0) > lim {
            reject("buffer limits");
            return None;
        }
        let per_tok = [
            nh * row * 4,
            3 * di * 4,
            desc.n_used * n * 4,
            desc.n_used * max_ff * 4,
            desc.n_experts * 4,
            max_dense * 4,
        ]
        .into_iter()
        .max()
        .unwrap_or(4);
        let chunk_cap = crate::gpu_decode::prefill_chunk().min((lim / per_tok.max(1)).max(1)).min(512);
        let wave_cap = MAX_WAVE_TOKENS.min(chunk_cap).min((lim / (desc.vocab * 4)).max(1));

        let fb = |label: &str, v: &[f32]| f32_buf(device, label, v);
        let layers: Vec<LayerBufs> = desc
            .layers
            .iter()
            .map(|l| LayerBufs {
                attn_norm: fb("ling_attn_norm", &l.attn_norm),
                ffn_norm: fb("ling_ffn_norm", &l.ffn_norm),
                mix: match &l.mix {
                    LingMixDesc::Kda { conv, adt, o_norm, .. } => MixBuf::Kda {
                        conv_w: fb("ling_conv_w", conv),
                        adt: fb("ling_adt", adt),
                        o_norm: fb("ling_o_norm", o_norm),
                    },
                    LingMixDesc::Mla { q, kv_norm, k_b, v_b, .. } => MixBuf::Mla {
                        kv_norm: fb("ling_kv_norm", kv_norm),
                        k_b: fb("ling_k_b", k_b),
                        v_b: fb("ling_v_b", v_b),
                        q_norm: match q {
                            LingQDesc::Lora { norm, .. } => Some(fb("ling_q_norm", norm)),
                            LingQDesc::Plain(_) => None,
                        },
                    },
                },
                bias: match &l.ffn {
                    LingFfnDesc::Moe { bias, .. } => Some(fb("ling_route_bias", bias)),
                    LingFfnDesc::Dense { .. } => None,
                },
            })
            .collect();
        let out_norm = fb("ling_out_norm", &desc.output_norm);
        let dummy = fb("ling_dummy", &[0.0; 4]);
        let s = Scratch::allocate(device, &desc, &dims, 1, 1);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ling_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (c0, s0) = rope_tables(dims.half, rope, desc.rope_base, 64);
        let moe_cache = std::sync::Mutex::new(crate::gpu_decode::MoeCache::new(
            moe_hot.iter().map(|&h| (h != usize::MAX).then_some((desc.n_experts, h, desc.n_used))),
        ));
        Some(Self {
            moe_hot,
            moe_cache,
            dims,
            base: Pipes::new(device),
            ip: LingPipes::new(device),
            layers,
            out_norm,
            dummy,
            s,
            params,
            seqs: HashMap::new(),
            chunk_cap,
            wave_cap,
            cos_tbl: f32_buf(device, "ling_cos", &c0),
            sin_tbl: f32_buf(device, "ling_sin", &s0),
            rope_cap: 64,
            sampler: GpuSampler::supports(desc.vocab_unpadded, accel.max_single_buf)
                .then(|| GpuSampler::new(device, desc.vocab_unpadded)),
            sample_req: None,
            sample_out: None,
            desc,
        })
    }

    pub(crate) fn expert_arena_stats(&self) -> crate::gpu_decode::ExpertArenaStats {
        self.moe_cache.lock().map(|g| g.stats).unwrap_or_default()
    }

    /// Number of MoE layers whose experts stream through a VRAM arena.
    pub(crate) fn split_layers(&self) -> usize {
        self.moe_hot.iter().filter(|&&h| h != usize::MAX).count()
    }

    /// Fewest resident expert slots among the split layers (0 when nothing is split).
    pub(crate) fn arena_slots(&self) -> usize {
        self.moe_hot.iter().copied().filter(|&h| h != usize::MAX).min().unwrap_or(0)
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
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ling_logits_row") });
        enc.copy_buffer_to_buffer(&self.s.logits, 0, &self.s.staging_logits, 0, (n * 4) as u64);
        accel.queue.submit(Some(enc.finish()));
        Ok(read_staging(&accel.device, &[(&self.s.staging_logits, n)])?.remove(0))
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    /// Roll the GPU state back to `new_len`: the MLA caches only need the length, the recurrent state comes from the
    /// snapshot taken before the forward that started at `new_len`.
    pub(crate) fn truncate_seq(&mut self, accel: &WgpuAccel, seq: SeqId, new_len: usize) {
        let Some(gs) = self.seqs.get_mut(&seq) else { return };
        if new_len >= gs.len {
            return;
        }
        let device = &accel.device;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ling_truncate") });
        if new_len == 0 {
            for b in gs.conv.iter().chain(gs.s.iter()).flatten() {
                enc.clear_buffer(b, 0, None);
            }
            for sn in &mut gs.snaps {
                sn.pos = usize::MAX;
            }
            gs.lost = None;
        } else if let Some(si) = gs.snaps.iter().position(|sn| sn.pos == new_len) {
            let sn = &gs.snaps[si];
            for (dst, src) in gs.conv.iter().zip(&sn.conv).chain(gs.s.iter().zip(&sn.s)) {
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
    }

    fn ensure_scratch(&mut self, accel: &WgpuAccel, m: usize) -> Result<()> {
        if self.s.m_cap >= m {
            return Ok(());
        }
        let new_m = m.next_power_of_two().min(self.chunk_cap.max(m));
        let lim = accel.max_single_buf;
        let d = &self.desc;
        let dm = &self.dims;
        check_buf_limit(new_m * d.n_head * dm.row * 4, lim, "latent queries")?;
        check_buf_limit(3 * new_m * dm.di * 4, lim, "kda conv outputs")?;
        check_buf_limit(new_m * d.n_used * dm.n * 4, lim, "moe down")?;
        self.s = Scratch::allocate(&accel.device, &self.desc, &self.dims, new_m, self.wave_cap);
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
        let is_kda: Vec<bool> = desc.layers.iter().map(|l| matches!(l.mix, LingMixDesc::Kda { .. })).collect();
        let entry = self.seqs.entry(seq).or_insert_with(|| {
            let mk = |on: bool, f: usize| on.then(|| scratch_buf(device, "ling_state", f));
            let snaps = (0..snap_slots())
                .map(|_| SnapSlot {
                    pos: usize::MAX,
                    conv: is_kda.iter().map(|&a| mk(a, dm.conv_len)).collect(),
                    s: is_kda.iter().map(|&a| mk(a, dm.s_len)).collect(),
                })
                .collect();
            GpuSeq {
                kv: vec![None; n_layers],
                conv: is_kda.iter().map(|&a| mk(a, dm.conv_len)).collect(),
                s: is_kda.iter().map(|&a| mk(a, dm.s_len)).collect(),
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
                label: Some("ling_kv"),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ling_kv_grow") });
        let mut copied = false;
        for il in 0..n_layers {
            if is_kda[il] {
                continue;
            }
            let nk = mkbuf(new_cap * dm.row);
            if entry.len > 0 {
                if let Some(old) = &entry.kv[il] {
                    enc.copy_buffer_to_buffer(old, 0, &nk, 0, (entry.len * dm.row * 4) as u64);
                    copied = true;
                }
            }
            entry.kv[il] = Some(nk);
        }
        if copied {
            crate::profile::submit(&accel.queue, enc.finish());
        }
        entry.cap = new_cap;
        if self.rope_cap < new_cap {
            let (c, s) = rope_tables(dm.half, desc.qk_rope, desc.rope_base, new_cap);
            self.cos_tbl = f32_buf(device, "ling_cos", &c);
            self.sin_tbl = f32_buf(device, "ling_sin", &s);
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
        for (src, dst) in gs.conv.iter().zip(&sn.conv).chain(gs.s.iter().zip(&sn.s)) {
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
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        let emb = inner.ling_prepare(tokens, overrides)?;
        self.moe_cache.lock().unwrap_or_else(|e| e.into_inner()).stats.tokens += n as u64;
        self.ensure_scratch(accel, n)?;
        self.ensure_seq(accel, seq, start_pos + n)?;
        let queue = &accel.queue;
        let device = &accel.device;
        {
            let gs = self.seqs.get_mut(&seq).unwrap();
            if gs.len != start_pos {
                bail!("Ling GPU state is at {} but the batch starts at {start_pos} (missing truncate_seq)", gs.len);
            }
            if let Some(l) = gs.lost {
                bail!("Ling recurrent state was lost by a truncate to {l}; the sequence must be re-prefilled");
            }
        }
        queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
        drop(book);

        let vocab = self.desc.vocab;
        let max_wg = accel.pipelines.max_workgroups_per_dim;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ling_forward") });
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
                    };
                    slot_used = self.record_graph(&*inner, accel, &mut enc, slot_used, &gs, &args, &mut timer)?;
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
                };
                slot_used = self.record_graph(&*inner, accel, &mut enc, 0, &gs, &args, &mut timer)?;
            }
            Ok(())
        })();
        let s = &self.s;
        if let Err(e) = res {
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
                    label: Some("ling_logit_fix"),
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
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ling_sample"), timestamp_writes: None })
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
            match read_staging(device, &reads) {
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
            // Nothing else read back this step: drive the map callback.
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            srx.recv().context("wgpu map channel closed")?.context("mapping sample record")?;
            self.sample_out = Some(sampler.finish_read());
        }
        gs.len = start_pos + consumed;
        self.seqs.insert(seq, gs);
        let rows = logits
            .map(|raw| raw.chunks_exact(vocab).map(|c| c[..self.desc.vocab_unpadded].to_vec()).collect())
            .unwrap_or_default();
        Ok((rows, consumed))
    }

    fn kernel_names(&self, accel: &WgpuAccel) -> HashMap<usize, String> {
        let mut out = HashMap::new();
        self.base.names(&mut out);
        crate::gpu_decode::base_kernel_names(&accel.pipelines, &mut out);
        let ip = &self.ip;
        for (p, n) in [
            (&ip.kda_conv, "ling/kda_conv"),
            (&ip.kda_step, "ling/kda_step"),
            (&ip.mla_kv, "ling/mla_kv"),
            (&ip.mla_q, "ling/mla_q"),
            (&ip.mla_attn, "ling/mla_attn"),
            (&ip.mla_vb, "ling/mla_vb"),
            (&ip.route, "ling/route"),
            (&ip.group_jobs, "ling/group_jobs"),
        ] {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn record_graph(
        &self,
        inner: &CpuGgufBackend,
        accel: &WgpuAccel,
        enc: &mut wgpu::CommandEncoder,
        slot_start: usize,
        gs: &GpuSeq,
        a: &GraphArgs,
        timer: &mut Option<crate::profile::GpuTimer>,
    ) -> Result<usize> {
        let _rec = crate::profile::scope(crate::profile::Bucket::Record);
        let pass = enc
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ling_graph"), timestamp_writes: None })
            .forget_lifetime();
        let mut r = Rec {
            device: &accel.device,
            queue: &accel.queue,
            params: &self.params,
            pass: Some(pass),
            slot: slot_start,
            max_wg: accel.pipelines.max_workgroups_per_dim,
            enc: None,
            timer: None,
        };
        if let Some(t) = timer.take() {
            let fresh =
                accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ling_idle") });
            r.enc = Some(std::mem::replace(enc, fresh));
            r.timer = Some(t);
        }
        let mut gb = Gb { d: self, accel, inner, r, enc: &mut *enc, m: a.m, pos0: a.pos0 };
        let run = gb.run(gs, a);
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

struct GraphArgs {
    m: usize,
    tok_off: usize,
    pos0: usize,
    logits_row: Option<usize>,
    from_row: bool,
}

/// Graph builder: owns the dispatch recorder and the per-graph token count.
struct Gb<'a, 'r> {
    d: &'a LingGpuDecoder,
    accel: &'a WgpuAccel,
    inner: &'a CpuGgufBackend,
    r: Rec<'r>,
    enc: &'r mut wgpu::CommandEncoder,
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

    /// `a += b` over `len` floats.
    fn add(&mut self, a: &wgpu::Buffer, b: &wgpu::Buffer, len: usize) -> Result<()> {
        let d = self.d;
        let g = self.r.elem_groups(len);
        let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
        self.r.dispatch(&d.base.add, &d.base.l_rw_ro, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    fn rms(&mut self, x: &wgpu::Buffer, w: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize, dim: usize) -> Result<()> {
        let pl = &self.accel.pipelines;
        let (gx, gy) = tiled_workgroups(rows as u32, self.r.max_wg);
        let prm = RmsNormParams { n_rows: rows as u32, dim: dim as u32, eps: self.d.desc.eps, wg_x: gx };
        self.r.dispatch(&pl.rms_norm, &pl.layout_ro_ro_rw, &[x, w, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    fn matmul(&mut self, w: &InkWRef, x: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize) -> Result<()> {
        let pl = &self.accel.pipelines;
        let max_wg = self.r.max_wg;
        let gw = self.accel.weights.get(&w.name).context("resident weight missing")?;
        let (n_in, n_out) = (w.n_in, w.n_out);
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
        bank: &crate::backend::GpuExpertBank,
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

    fn run(&mut self, gs: &GpuSeq, a: &GraphArgs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let dm = &d.dims;
        let (n, m) = (dm.n, self.m);
        if m * desc.n_head > 65535 {
            bail!("too many rows for one graph");
        }
        // Embedding -> residual stream.
        if a.from_row {
            self.copy(&s.emb, &s.x, n, a.tok_off * n, 0)?;
        } else {
            self.copy(&s.emb, &s.x, m * n, 0, 0)?;
        }
        for (il, l) in desc.layers.iter().enumerate() {
            let lb = &d.layers[il];
            self.rms(&s.x, &lb.attn_norm, &s.xn, m, n)?;
            match &l.mix {
                LingMixDesc::Kda { q, k, v, f_a, beta, g_a, out, .. } => {
                    self.kda(gs, il, lb, [q, k, v, f_a, beta, g_a], out)?
                }
                LingMixDesc::Mla { q, kv_a, gate, out, .. } => self.mla(gs, il, lb, q, kv_a, gate, out)?,
            }
            self.add(&s.x, &s.blk, m * n)?;
            self.rms(&s.x, &lb.ffn_norm, &s.xn, m, n)?;
            match &l.ffn {
                LingFfnDesc::Dense { gate, up, down } => {
                    self.matmul(gate, &s.xn, &s.dg, m)?;
                    self.matmul(up, &s.xn, &s.du, m)?;
                    self.silu_mul(&s.dg, &s.du, &s.dmid, m * gate.n_out)?;
                    self.matmul(down, &s.dmid, &s.blk, m)?;
                    self.add(&s.x, &s.blk, m * n)?;
                }
                LingFfnDesc::Moe { .. } => {
                    self.moe(il, lb)?;
                    self.add(&s.x, &s.moe_out, m * n)?;
                }
            }
        }

        if let Some(row) = a.logits_row {
            // Output norm of the last token's residual row, then the LM head.
            self.copy(&s.x, &s.emb1, n, (m - 1) * n, 0)?;
            self.rms(&s.emb1, &d.out_norm, &s.xn, 1, n)?;
            if row == 0 {
                self.lm_head(&s.xn, &s.logits)?;
            } else {
                self.lm_head(&s.xn, &s.logits_one)?;
                self.copy(&s.logits_one, &s.logits, desc.vocab, 0, row * desc.vocab)?;
            }
        }
        Ok(())
    }

    fn kda(&mut self, gs: &GpuSeq, il: usize, lb: &LayerBufs, w: [&InkWRef; 6], out: &InkWRef) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let desc = &d.desc;
        let m = self.m;
        let MixBuf::Kda { conv_w, adt, o_norm } = &lb.mix else { bail!("layer {il} is not KDA") };
        let conv = gs.conv[il].as_ref().context("missing conv state")?;
        let st = gs.s[il].as_ref().context("missing KDA state")?;
        let [wq, wk, wv, wf, wb, wg] = w;
        self.matmul(wq, &s.xn, &s.qp, m)?;
        self.matmul(wk, &s.xn, &s.kp, m)?;
        self.matmul(wv, &s.xn, &s.vp, m)?;
        self.matmul(wf, &s.xn, &s.fp, m)?;
        self.matmul(wb, &s.xn, &s.bp, m)?;
        self.matmul(wg, &s.xn, &s.gp, m)?;
        let (di, k) = (dm.di, desc.d_conv);
        for (part, inp) in [&s.qp, &s.kp, &s.vp].into_iter().enumerate() {
            let prm = [
                di as u32,
                k as u32,
                m as u32,
                (part * di * k) as u32,
                (part * (k - 1) * di) as u32,
                (part * m * di) as u32,
                0,
                0,
            ];
            self.r.dispatch(
                &d.ip.kda_conv,
                &d.ip.l_kda_conv,
                &[inp, conv_w, conv, &s.cqkv],
                bytemuck::bytes_of(&prm),
                ((di as u32).div_ceil(256), 1, 1),
            )?;
        }
        let prm = [
            desc.kda_dim as u32,
            desc.n_head as u32,
            m as u32,
            desc.eps.to_bits(),
            desc.lower_bound.to_bits(),
            (1.0 / (desc.kda_dim as f32).sqrt()).to_bits(),
            0,
            0,
        ];
        self.r.dispatch(
            &d.ip.kda_step,
            &d.ip.l_kda_step,
            &[&s.cqkv, &s.fp, &s.gp, &s.bp, adt, o_norm, st, &s.y],
            bytemuck::bytes_of(&prm),
            (desc.n_head as u32, 1, 1),
        )?;
        self.matmul(out, &s.y, &s.blk, m)
    }

    #[allow(clippy::too_many_arguments)]
    fn mla(
        &mut self,
        gs: &GpuSeq,
        il: usize,
        lb: &LayerBufs,
        q: &LingQDesc,
        kv_a: &InkWRef,
        gate: &InkWRef,
        out: &InkWRef,
    ) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let desc = &d.desc;
        let m = self.m;
        let MixBuf::Mla { kv_norm, k_b, v_b, q_norm } = &lb.mix else { bail!("layer {il} is not MLA") };
        let kv = gs.kv[il].as_ref().context("missing MLA cache")?;
        let (nh, nope, rope, lat, vh) = (desc.n_head, desc.qk_nope, desc.qk_rope, desc.kv_lora, desc.v_head);
        let neox = u32::from(desc.rope_neox);
        match q {
            LingQDesc::Plain(wq) => self.matmul(wq, &s.xn, &s.qfull, m)?,
            LingQDesc::Lora { a, b, .. } => {
                self.matmul(a, &s.xn, &s.ql, m)?;
                let qn = q_norm.as_ref().context("missing q norm")?;
                self.rms(&s.ql, qn, &s.qln, m, a.n_out)?;
                self.matmul(b, &s.qln, &s.qfull, m)?;
            }
        }
        self.matmul(kv_a, &s.xn, &s.kva, m)?;
        self.matmul(gate, &s.xn, &s.gts, m)?;
        let prm =
            [lat as u32, rope as u32, dm.row as u32, self.pos0 as u32, desc.eps.to_bits(), dm.half as u32, neox, 0];
        self.r.dispatch(
            &d.ip.mla_kv,
            &d.ip.l_mla_kv,
            &[&s.kva, kv_norm, &d.cos_tbl, &d.sin_tbl, kv],
            bytemuck::bytes_of(&prm),
            (m as u32, 1, 1),
        )?;
        let prm = [nh as u32, nope as u32, rope as u32, lat as u32, self.pos0 as u32, dm.half as u32, neox, 0];
        self.r.dispatch(
            &d.ip.mla_q,
            &d.ip.l_mla_q,
            &[&s.qfull, k_b, &d.cos_tbl, &d.sin_tbl, &s.qabs],
            bytemuck::bytes_of(&prm),
            ((m * nh) as u32, 1, 1),
        )?;
        let scale = (1.0 / (dm.qh as f32).sqrt()).to_bits();
        let prm = [nh as u32, lat as u32, rope as u32, self.pos0 as u32, scale, 0, 0, 0];
        self.r.dispatch(
            &d.ip.mla_attn,
            &d.ip.l_mla_attn,
            &[&s.qabs, kv, &s.olat],
            bytemuck::bytes_of(&prm),
            ((m * nh) as u32, 1, 1),
        )?;
        let prm = [nh as u32, lat as u32, vh as u32, 0];
        self.r.dispatch(
            &d.ip.mla_vb,
            &d.ip.l_mla_vb,
            &[&s.olat, v_b, &s.gts, &s.ctx],
            bytemuck::bytes_of(&prm),
            ((m * nh) as u32, 1, 1),
        )?;
        self.matmul(out, &s.ctx, &s.blk, m)
    }

    /// Split layer: end the segment, read the route back, map it onto the layer's VRAM expert arena (copying in
    /// every routed expert that is not resident; extra waves when a step needs more distinct experts than slots),
    /// then run the routed experts on the GPU. The next MoE layers' routers are applied to this layer's
    /// residual meanwhile so the host can stage their experts ahead of time.
    fn moe_split(&mut self, il: usize, hot: usize, routed: &dyn Fn(&mut Self) -> Result<()>) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let (n, m) = (d.dims.n, self.m);
        let top_k = desc.n_used;
        let n_slots = m * top_k;
        let accel = self.accel;
        if self.r.enc.is_some() || self.r.timer.is_some() {
            bail!("per-kernel GPU timing is not supported while experts stream");
        }
        let LingFfnDesc::Moe { gate: gname, up: uname, down: dname, .. } = &desc.layers[il].ffn else {
            bail!("layer {il} is not MoE")
        };
        let device = &accel.device;
        let queue = &accel.queue;
        // Predict the next split layers' routing from this layer's residual.
        let la = crate::expert_predict::params().lookahead.min(MAX_LEAD);
        let next: Vec<usize> = (il + 1..desc.layers.len()).filter(|&np| d.moe_hot[np] != usize::MAX).take(la).collect();
        let pm = m.min(PRED_ROWS);
        let mut pred_meta: Vec<(usize, usize, usize)> = Vec::new();
        for (lead0, &np) in next.iter().enumerate() {
            let kc = pred_cands(top_k, desc.n_experts);
            if kc == 0 {
                continue;
            }
            let src = if crate::expert_predict::pred_from_residual() {
                self.rms(&s.x, &d.layers[np].ffn_norm, &s.moe_pred_xn, pm, n)?;
                &s.moe_pred_xn
            } else {
                &s.xn
            };
            let LingFfnDesc::Moe { router, .. } = &desc.layers[np].ffn else { continue };
            self.matmul(router, src, &s.moe_pred, pm)?;
            let pl = &accel.pipelines;
            let prm = MoeRouteParams {
                n_tokens: pm as u32,
                n_experts: desc.n_experts as u32,
                top_k: kc as u32,
                use_sigmoid: 1,
                norm_weights: 0,
                has_bias: 1,
                weights_scale: 0.0,
                _p: 0,
            };
            let bias = d.layers[np].bias.as_ref().unwrap_or(&d.dummy);
            self.r.dispatch(
                &pl.moe.route,
                &pl.layout_ro_ro_rw,
                &[&s.moe_pred, bias, &s.moe_pred_route[lead0]],
                bytemuck::bytes_of(&prm),
                (pm as u32, 1, 1),
            )?;
            pred_meta.push((np, lead0 + 1, pm * kc * 2));
        }
        self.r.pass = None;
        let route_words = n_slots * 2;
        self.enc.copy_buffer_to_buffer(&s.moe_route, 0, &s.staging_seg, 0, (route_words * 4) as u64);
        let mut pred_off = route_words;
        for &(_, lead, words) in &pred_meta {
            self.enc.copy_buffer_to_buffer(
                &s.moe_pred_route[lead - 1],
                0,
                &s.staging_seg,
                (pred_off * 4) as u64,
                (words * 4) as u64,
            );
            pred_off += words;
        }
        let pred_words: usize = pred_meta.iter().map(|p| p.2).sum();
        let begin = |enc: &mut wgpu::CommandEncoder| {
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ling_graph_seg"),
                timestamp_writes: None,
            })
            .forget_lifetime()
        };
        let fresh =
            || device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ling_forward_seg") });
        let done = std::mem::replace(&mut *self.enc, fresh());
        crate::profile::submit(queue, done.finish());
        let host_turn = crate::profile::scope(crate::profile::Bucket::HostTurn);
        let seg = read_seg(device, &s.staging_seg, route_words, 0, pred_words)?;
        let mut route = seg.route;
        let banks = [gname, uname, dname];
        let ro = arena_route(&d.moe_cache, il, hot, &mut route, top_k, &banks, self.inner, accel)?;
        if !ro.cold.is_empty() {
            bail!("Ling streaming expects the GPU-only expert policy (unset TLLM_EXPERT_CPU_OVERLAP)");
        }
        let waves = ro.waves;
        queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&route));
        let ahead = if pred_meta.is_empty() {
            Ahead::none()
        } else {
            let mut at = 0;
            let mut targets = Vec::with_capacity(pred_meta.len());
            for &(np, lead, words) in &pred_meta {
                let LingFfnDesc::Moe { gate, up, down, .. } = &desc.layers[np].ffn else { continue };
                targets.push(PredTarget {
                    il: np,
                    lead,
                    hot: d.moe_hot[np],
                    banks: vec![gate, up, down],
                    words: &seg.pred[at..at + words],
                });
                at += words;
            }
            arena_ahead_plan(&d.moe_cache, &targets, pm, self.inner, accel)
        };
        self.r.pass = Some(begin(&mut *self.enc));
        routed(self)?;
        if !waves.is_empty() {
            // More distinct experts than slots: accumulate the waves in `blk` (free until the next layer).
            self.copy(&s.moe_out, &s.blk, m * n, 0, 0)?;
            for wave in &waves {
                self.r.pass = None;
                let done = std::mem::replace(&mut *self.enc, fresh());
                queue.submit(Some(done.finish()));
                arena_wave_load(&d.moe_cache, wave, &banks, self.inner, accel)?;
                queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&wave.route));
                self.r.pass = Some(begin(&mut *self.enc));
                routed(self)?;
                self.add(&s.blk, &s.moe_out, m * n)?;
            }
            self.copy(&s.blk, &s.moe_out, m * n, 0, 0)?;
        }
        self.r.pass = None;
        if !ahead.is_empty() {
            let done = std::mem::replace(&mut *self.enc, fresh());
            crate::profile::submit(queue, done.finish());
        }
        arena_ahead_copy(&d.moe_cache, &ahead, self.inner, accel)?;
        drop(host_turn);
        self.r.pass = Some(begin(&mut *self.enc));
        Ok(())
    }

    fn moe(&mut self, il: usize, lb: &LayerBufs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let LingFfnDesc::Moe { router, gate: gname, up: uname, down: dname, n_ff, shared, .. } = &desc.layers[il].ffn
        else {
            bail!("layer {il} is not MoE")
        };
        let (n, m) = (d.dims.n, self.m);
        let top_k = desc.n_used;
        let n_slots = m * top_k;
        let accel = self.accel;
        let bias = lb.bias.as_ref().context("missing router bias")?;
        self.matmul(router, &s.xn, &s.moe_logits, m)?;
        let grouped =
            m > 1 && n_slots as u32 <= self.r.max_wg && std::env::var_os("TLLM_WGPU_NO_MOE_GROUPING").is_none();
        let prm = [
            m as u32,
            desc.n_experts as u32,
            top_k as u32,
            1u32,
            u32::from(desc.norm_weights),
            1u32,
            desc.weights_scale.to_bits(),
            (il * top_k) as u32,
            desc.groups as u32,
            desc.groups_used as u32,
            0,
            0,
        ];
        self.r.dispatch(
            &d.ip.route,
            &d.ip.l_route,
            &[&s.moe_logits, bias, &s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.route_hist],
            bytemuck::bytes_of(&prm),
            (m as u32, 1, 1),
        )?;
        let gate = &accel.expert_banks[gname];
        let up = &accel.expert_banks[uname];
        let down = &accel.expert_banks[dname];
        let hot = d.moe_hot[il];
        let split = hot != usize::MAX;
        // The routed experts' work: job tables, gate/up, SwiGLU, down, weighted combine into `moe_out`.
        let routed = |gb: &mut Self| -> Result<()> {
            let pl = &gb.accel.pipelines;
            if grouped {
                let (gx_gu, gy_gu) = pl.moe.mul_mat_id_groups_for(gate.ty, gate.n_out, gate.n_in, gb.r.max_wg);
                let (gx_dn, gy_dn) = pl.moe.mul_mat_id_groups_for(down.ty, down.n_out, down.n_in, gb.r.max_wg);
                let (gx_u, gy_u) = pl.moe.mul_mat_id_groups_for(up.ty, up.n_out, up.n_in, gb.r.max_wg);
                if (gx_u, gy_u) != (gx_gu, gy_gu) {
                    bail!("gate / up banks need different dispatch grids");
                }
                let prm = [n_slots as u32, top_k as u32, desc.n_experts as u32, gx_gu, gy_gu, gx_dn, gy_dn, 0u32];
                gb.r.dispatch(
                    &d.ip.group_jobs,
                    &d.ip.l_group_jobs,
                    &[&s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.moe_args],
                    bytemuck::bytes_of(&prm),
                    (1, 1, 1),
                )?;
            } else if split {
                // The host rewrote the route to arena slots: re-pack both job tables from it.
                for mode in 0..2u32 {
                    let prm = MoePackJobsParams { n_tokens: m as u32, top_k: top_k as u32, mode, _p: 0 };
                    let dst = if mode == 0 { &s.moe_jobs } else { &s.moe_jobs_dn };
                    gb.r.dispatch(
                        &pl.moe.pack_jobs,
                        &pl.moe.layout_ro_rw,
                        &[&s.moe_route, dst],
                        bytemuck::bytes_of(&prm),
                        ((n_slots as u32).div_ceil(64), 1, 1),
                    )?;
                }
            }
            gb.mul_mat_id(gate, &s.xn, &s.moe_jobs, &s.moe_g, n_slots, grouped.then_some(0))?;
            gb.mul_mat_id(up, &s.xn, &s.moe_jobs, &s.moe_u, n_slots, grouped.then_some(0))?;
            gb.silu_mul(&s.moe_g, &s.moe_u, &s.moe_mid, n_slots * n_ff)?;
            gb.mul_mat_id(down, &s.moe_mid, &s.moe_jobs_dn, &s.moe_fd, n_slots, grouped.then_some(16))?;
            let pl = &gb.accel.pipelines;
            let g = gb.r.elem_groups(m * n);
            let prm = MoeCombineParams { n_tokens: m as u32, hidden: n as u32, top_k: top_k as u32, wg_x: g.0 };
            gb.r.dispatch(
                &pl.moe.combine,
                &pl.layout_ro_ro_rw,
                &[&s.moe_fd, &s.moe_route, &s.moe_out],
                bytemuck::bytes_of(&prm),
                (g.0, g.1, 1),
            )
        };
        if !split {
            routed(self)?;
        } else {
            self.moe_split(il, hot, &routed)?;
        }
        if let Some((sg, su, sd)) = shared {
            self.matmul(sg, &s.xn, &s.sh_g, m)?;
            self.matmul(su, &s.xn, &s.sh_u, m)?;
            self.silu_mul(&s.sh_g, &s.sh_u, &s.sh_mid, m * sg.n_out)?;
            self.matmul(sd, &s.sh_mid, &s.sh_out, m)?;
            self.add(&s.moe_out, &s.sh_out, m * n)?;
        }
        let _ = &d.dummy;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::WgpuBackend;
    use crate::cpu::ling_test::{build_synthetic_ling_gguf, item};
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

    /// The Ling resident graph (hyper-connections, GDN, QSA with sparse block selection, PLE, MoE + shared expert)
    /// must reproduce the CPU reference across prefill -> decode -> verify -> truncate -> decode.
    fn ling_graph_parity(path: std::path::PathBuf) {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("ling resident graph test SKIPPED: no wgpu adapter");
            return;
        }
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let gpu = ling_parity_case(&path, budget, budget);
        assert_eq!(gpu.ling_decoder.as_ref().unwrap().split_layers(), 0, "all experts should be resident");
    }

    /// Prefill / decode / verify / truncate parity with the GPU on `gpu_budget` (a budget below the experts'
    /// size streams them through the arena).
    fn ling_parity_case(path: &std::path::Path, budget: TieredBudget, gpu_budget: TieredBudget) -> WgpuBackend {
        let mut cpu = crate::cpu::CpuGgufBackend::load(path, budget).unwrap();
        let mut gpu = WgpuBackend::load(path, gpu_budget, None).unwrap();
        assert!(gpu.ling_decode_active(), "Ling GPU graph must be active");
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
        assert!(gpu.ling_decode_active());
        // GPU argmax through `forward_step` (what `desktop serve` and gen_bench use).
        let want = gpu.forward(&[item(seq, vec![6], 14)]).unwrap().remove(0);
        gpu.truncate_seq(seq, 14);
        let top = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let out = gpu.forward_step(&[item(seq, vec![6], 14)], &[true]).unwrap();
        let tllm_core::engine::StepLogits::GreedyToken(t) = &out[0] else { panic!("greedy: {out:?}") };
        assert!(want[*t as usize] >= top - 1e-4, "GPU argmax {t} is not the full-logits argmax");
        gpu
    }

    /// Experts over the VRAM budget stream through the per-layer arena (GPU only, copy-and-wait, waves, predicted
    /// read-ahead) and still reproduce the CPU reference.
    #[test]
    fn ling_streamed_experts_match_cpu_prefill_decode_verify_truncate() {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("ling streaming test SKIPPED: no wgpu adapter");
            return;
        }
        if crate::file_views::forced_on() {
            return;
        }
        let path = build_synthetic_ling_gguf("gpu-stream", true);
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut seen = std::collections::HashSet::new();
        for kib in (40..400usize).rev().step_by(8) {
            if seen.len() >= 2 {
                break;
            }
            let small = TieredBudget { vram_bytes: (kib * 1024) as u64, ..budget };
            let Ok(probe) = WgpuBackend::load(&path, small, None) else { continue };
            let Some(dec) = probe.ling_decoder.as_ref() else { continue };
            let (n_split, hot) = (dec.split_layers(), dec.arena_slots());
            if n_split == 0 || !seen.insert(hot) {
                continue;
            }
            drop(probe);
            let g = ling_parity_case(&path, budget, small);
            let a = g.ling_decoder.as_ref().unwrap().expert_arena_stats();
            assert_eq!((a.cpu, a.cpu_layers), (0, 0), "hot={hot}: GPU-only policy computed on the CPU: {a:?}");
            assert!(a.loads > 0, "hot={hot}: no expert was copied into VRAM: {a:?}");
        }
        assert!(!seen.is_empty(), "no budget produced a partially resident Ling MoE layer");
    }

    #[test]
    fn ling_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
        ling_graph_parity(build_synthetic_ling_gguf("gpu", false));
    }

    #[test]
    fn ling_qlora_mrope_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
        ling_graph_parity(build_synthetic_ling_gguf("gpu-q", true));
    }
}
