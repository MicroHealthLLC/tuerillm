//! GPU-resident single-command-buffer forward pass for GLM-5.3-Flash (`glm5-next` / `glm5_next`).
//!
//! 100% resident on unified-memory GPUs (e.g. M2 Ultra 192 GB UMA holds the full 103 GB model with
//! zero expert streaming/arena). Composes verified existing WGSL kernels:
//! - 4-stream Sinkhorn hyper-connections (`HcMode::Immediate`, `HcHeadMode::Mean`):
//!   `Q4_EXPAND_WGSL`, `DS_RMS_WGSL`, `DS_HC_SPLIT_WGSL`, `DS_PRE_NORM_WGSL`, `DS_HC_POST_WGSL`.
//! - KDA (Kimi-Delta-Attention): `LING_KDA_CONV_WGSL`, `LING_KDA_STEP_WGSL`, GPU `SnapSlot`
//!   snapshots for exact `truncate_seq` rollback, optional low-rank `ssm_f_b` / `ssm_g_b` adapters,
//!   and `ssm_a` sign normalization (handled at load time in `cpu/glm5.rs`).
//! - Absorbed MLA: `LING_MLA_{KV,Q,ATTN,VB}_WGSL` with NoPE (`p.half == 0u`) and optional
//!   `attn_gate.weight` (`p.no_gate == 1u` when absent). Dense causal attention over the latent KV
//!   cache matches `crates/tllm-cuda/src/glm5.rs:2548-2550`.
//! - MoE: `ling_route_wgsl()` (bounds-checked for non-power-of-2 `n_experts = 288`, supports
//!   group-limited selection and `gating_func`: `1` = softmax, `2` = sigmoid, `4` = sqrt-softplus),
//!   two `mul_mat_id` calls (`gate`, `up`) + `DS_SWIGLU_WGSL` (or `base.swiglu` when unclamped) so
//!   mixed quants (`Q2_K_S`, `IQ*`) are handled cleanly, `mul_mat_id` (`down`), weighted combine,
//!   and optional shared expert.
//! - Output norm (fused with 4-stream mean collapse via `DS_PRE_NORM_WGSL`), LM head (supports
//!   chunked rows), and optional GPU sampling.
//!
//! The GPU copy of the KV / recurrent state is **authoritative** (no per-step readback).

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;

use crate::backend::WgpuAccel;
use crate::cpu::{CpuGgufBackend, Glm5Desc, Glm5FfnDesc, Glm5MixDesc, Glm5QDesc, InkWRef};
use crate::gpu_decode::{
    check_kquant_align, f32_buf, scratch_buf, staging_buf, CopyParams, Pipes, Rec, PARAM_SLOT, PARAM_SLOTS,
};
use crate::gpu_dsv4_shaders::{DS_HC_POST_WGSL, DS_HC_SPLIT_WGSL, DS_PRE_NORM_WGSL, DS_RMS_WGSL, DS_SWIGLU_WGSL};
use crate::gpu_inkling::INK_GROUP_JOBS_WGSL;
use crate::gpu_ling_shaders::{
    ling_route_wgsl, LING_KDA_CONV_WGSL, LING_KDA_STEP_WGSL, LING_MLA_ATTN_WGSL, LING_MLA_KV_WGSL, LING_MLA_Q_WGSL,
    LING_MLA_VB_WGSL,
};
use crate::gpu_qwen4_shaders::Q4_EXPAND_WGSL;
use crate::gpu_sample::{GpuSampler, SampleReq};
use crate::moe_shaders::{MoeCombineParams, MulMatIdParams, MOE_JOB_STRIDE};
use crate::shaders::{ElemParams, MatvecParams, RmsNormParams};

macro_rules! g5dbg {
    ($($t:tt)*) => {{
        if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
            eprintln!("[glm5] {}", stringify!($($t)*));
        }
        tracing::info!($($t)*);
    }};
}

const MAX_WAVE_TOKENS: usize = 8;

fn snap_slots() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_WGPU_GLM5_SNAPS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3))
}

struct Kern {
    pipe: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

fn kern(device: &wgpu::Device, label: &str, wgsl: &str, spec: &str) -> Kern {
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
    for (i, c) in spec.chars().enumerate() {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: i as u32 + 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: c == 'r' },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    let layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries });
    let module = crate::device::create_module(
        device,
        wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) },
    );
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    Kern { pipe, layout }
}

struct Glm5Pipes {
    expand: Kern,
    rms: Kern,
    hc_split: Kern,
    pre_norm: Kern,
    hc_post: Kern,
    swiglu_clamp: Kern,
    kda_conv: Kern,
    kda_step: Kern,
    mla_kv: Kern,
    mla_q: Kern,
    mla_attn: Kern,
    mla_vb: Kern,
    route: Kern,
    group_jobs: Kern,
}

impl Glm5Pipes {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            expand: kern(device, "glm5-expand", Q4_EXPAND_WGSL, "rw"),
            rms: kern(device, "glm5-rms", DS_RMS_WGSL, "rrw"),
            hc_split: kern(device, "glm5-hc-split", DS_HC_SPLIT_WGSL, "rrw"),
            pre_norm: kern(device, "glm5-pre-norm", DS_PRE_NORM_WGSL, "rrrw"),
            hc_post: kern(device, "glm5-hc-post", DS_HC_POST_WGSL, "rrw"),
            swiglu_clamp: kern(device, "glm5-swiglu-clamp", DS_SWIGLU_WGSL, "rrw"),
            kda_conv: kern(device, "glm5-kda-conv", LING_KDA_CONV_WGSL, "rrww"),
            kda_step: kern(device, "glm5-kda-step", LING_KDA_STEP_WGSL, "rrrrrrww"),
            mla_kv: kern(device, "glm5-mla-kv", LING_MLA_KV_WGSL, "rrrrw"),
            mla_q: kern(device, "glm5-mla-q", LING_MLA_Q_WGSL, "rrrrw"),
            mla_attn: kern(device, "glm5-mla-attn", LING_MLA_ATTN_WGSL, "rrw"),
            mla_vb: kern(device, "glm5-mla-vb", LING_MLA_VB_WGSL, "rrrw"),
            route: kern(device, "glm5-route", &ling_route_wgsl(), "rrwwww"),
            group_jobs: kern(device, "glm5-group-jobs", INK_GROUP_JOBS_WGSL, "rwww"),
        }
    }
}

enum MixBuf {
    Kda { conv: wgpu::Buffer, adt: wgpu::Buffer, o_norm: wgpu::Buffer },
    Mla { kv_norm: wgpu::Buffer, k_b: wgpu::Buffer, v_b: wgpu::Buffer, q_norm: Option<wgpu::Buffer> },
}

struct LayerBufs {
    attn_norm: wgpu::Buffer,
    hcw_attn: wgpu::Buffer,
    mix: MixBuf,
    ffn_norm: wgpu::Buffer,
    hcw_ffn: wgpu::Buffer,
    bias: Option<wgpu::Buffer>,
}

struct SnapSlot {
    pos: usize,
    conv: Vec<Option<wgpu::Buffer>>,
    s: Vec<Option<wgpu::Buffer>>,
}

struct GpuSeq {
    conv: Vec<Option<wgpu::Buffer>>,
    s: Vec<Option<wgpu::Buffer>>,
    kv: Vec<Option<wgpu::Buffer>>,
    snaps: Vec<SnapSlot>,
    snap_next: usize,
    cap: usize,
    len: usize,
    lost: Option<usize>,
}

struct Scratch {
    m_cap: usize,
    emb: wgpu::Buffer,
    res: wgpu::Buffer,
    xnf: wgpu::Buffer,
    mm: wgpu::Buffer,
    mix_attn: wgpu::Buffer,
    mix_ffn: wgpu::Buffer,
    cur: wgpu::Buffer,
    xn: wgpu::Buffer,
    blk: wgpu::Buffer,
    head_mix: wgpu::Buffer,
    // KDA
    qp: wgpu::Buffer,
    kp: wgpu::Buffer,
    vp: wgpu::Buffer,
    cqkv: wgpu::Buffer,
    kda_lora: wgpu::Buffer,
    fp: wgpu::Buffer,
    gp: wgpu::Buffer,
    bp: wgpu::Buffer,
    y: wgpu::Buffer,
    // MLA
    ql: wgpu::Buffer,
    qln: wgpu::Buffer,
    qfull: wgpu::Buffer,
    kva: wgpu::Buffer,
    gts: wgpu::Buffer,
    qabs: wgpu::Buffer,
    olat: wgpu::Buffer,
    ctx: wgpu::Buffer,
    // Dense / shared / MoE
    dg: wgpu::Buffer,
    du: wgpu::Buffer,
    dmid: wgpu::Buffer,
    moe_logits: wgpu::Buffer,
    moe_route: wgpu::Buffer,
    moe_jobs: wgpu::Buffer,
    moe_jobs_dn: wgpu::Buffer,
    moe_args: wgpu::Buffer,
    moe_hist: wgpu::Buffer,
    moe_g: wgpu::Buffer,
    moe_u: wgpu::Buffer,
    moe_mid: wgpu::Buffer,
    moe_fd: wgpu::Buffer,
    moe_out: wgpu::Buffer,
    sh_g: wgpu::Buffer,
    sh_u: wgpu::Buffer,
    sh_mid: wgpu::Buffer,
    sh_out: wgpu::Buffer,
    // Output
    xf: wgpu::Buffer,
    logits_one: wgpu::Buffer,
    logits: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
}

struct Dims {
    n: usize,
    di: usize,
    qh: usize,
    row: usize,
    half: usize,
    max_ql: usize,
    max_kda_rank: usize,
    max_dense: usize,
    max_ff: usize,
    max_sff: usize,
    max_tokens: usize,
    has_kda: bool,
    has_mla: bool,
}

pub(crate) struct Glm5GpuDecoder {
    desc: Glm5Desc,
    dims: Dims,
    base: Pipes,
    gp: Glm5Pipes,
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
        bail!("GLM-5 GPU scratch {what} ({bytes} B) exceeds the adapter's max buffer ({limit} B)");
    }
    Ok(())
}

fn rope_tables(half: usize, n_rot: usize, base: f64, cap: usize) -> (Vec<f32>, Vec<f32>) {
    if half == 0 || n_rot == 0 {
        return (vec![0.0f32; 4], vec![0.0f32; 4]);
    }
    let mut c = vec![0.0f32; cap * half];
    let mut s = vec![0.0f32; cap * half];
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

fn head_mix_data(m: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; m.max(1) * 24];
    for t in 0..m.max(1) {
        for s in 0..4 {
            v[t * 24 + s] = 0.25;
        }
    }
    v
}

impl Scratch {
    fn allocate(device: &wgpu::Device, d: &Glm5Desc, dm: &Dims, m: usize, wave_cap: usize) -> Self {
        let n = dm.n;
        let b = |label: &str, floats: usize| rd_buf(device, label, floats);
        let top_k = d.n_used.max(1);
        let kda_di = if dm.has_kda { dm.di } else { 1 };
        let kda_nh = if dm.has_kda { d.n_head } else { 1 };
        let mla_nh = if dm.has_mla { d.n_head } else { 1 };
        let mla_qh = if dm.has_mla { dm.qh } else { 1 };
        let mla_row = if dm.has_mla { dm.row } else { 1 };
        let mla_lat = if dm.has_mla { d.kv_lora } else { 1 };
        let mla_vh = if dm.has_mla { d.v_head } else { 1 };
        Self {
            m_cap: m,
            emb: b("g5_emb", m * n),
            res: b("g5_res", m * 4 * n),
            xnf: b("g5_xnf", m * 4 * n),
            mm: b("g5_mm", m * 24),
            mix_attn: b("g5_mix_attn", m * 24),
            mix_ffn: b("g5_mix_ffn", m * 24),
            cur: b("g5_cur", m * n),
            xn: b("g5_xn", m * n),
            blk: b("g5_blk", m * n),
            head_mix: f32_buf(device, "g5_head_mix", &head_mix_data(m)),
            qp: b("g5_qp", m * kda_di),
            kp: b("g5_kp", m * kda_di),
            vp: b("g5_vp", m * kda_di),
            cqkv: b("g5_cqkv", 3 * m * kda_di),
            kda_lora: b("g5_kda_lora", m * dm.max_kda_rank),
            fp: b("g5_fp", m * kda_di),
            gp: b("g5_gp", m * kda_di),
            bp: b("g5_bp", m * kda_nh),
            y: b("g5_y", m * kda_di),
            ql: b("g5_ql", m * dm.max_ql),
            qln: b("g5_qln", m * dm.max_ql),
            qfull: b("g5_qfull", m * mla_nh * mla_qh),
            kva: b("g5_kva", m * mla_row),
            gts: b("g5_gts", m * mla_nh),
            qabs: b("g5_qabs", m * mla_nh * mla_row),
            olat: b("g5_olat", m * mla_nh * mla_lat),
            ctx: b("g5_ctx", m * mla_nh * mla_vh),
            dg: b("g5_dg", m * dm.max_dense),
            du: b("g5_du", m * dm.max_dense),
            dmid: b("g5_dmid", m * dm.max_dense),
            moe_logits: b("g5_moe_logits", m * d.n_experts),
            moe_route: b("g5_moe_route", m * top_k * 2),
            moe_jobs: b("g5_moe_jobs", m * top_k * MOE_JOB_STRIDE),
            moe_jobs_dn: b("g5_moe_jobs_dn", m * top_k * MOE_JOB_STRIDE),
            moe_args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("g5_moe_args"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            moe_hist: b("g5_moe_hist", d.layers.len().max(1) * top_k),
            moe_g: b("g5_moe_g", m * top_k * dm.max_ff),
            moe_u: b("g5_moe_u", m * top_k * dm.max_ff),
            moe_mid: b("g5_moe_mid", m * top_k * dm.max_ff),
            moe_fd: b("g5_moe_fd", m * top_k * n),
            moe_out: b("g5_moe_out", m * n),
            sh_g: b("g5_sh_g", m * dm.max_sff),
            sh_u: b("g5_sh_u", m * dm.max_sff),
            sh_mid: b("g5_sh_mid", m * dm.max_sff),
            sh_out: b("g5_sh_out", m * n),
            xf: b("g5_xf", wave_cap.max(1) * n),
            logits_one: b("g5_logits_one", d.vocab),
            logits: b("g5_logits", wave_cap.max(1) * d.vocab),
            staging_logits: staging_buf(device, "g5_staging_logits", wave_cap.max(1) * d.vocab),
        }
    }
}

fn read_staging(device: &wgpu::Device, buf: &wgpu::Buffer, floats: usize) -> Result<Vec<f32>> {
    if floats == 0 {
        return Ok(Vec::new());
    }
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..(floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    crate::profile::wait(device);
    rx.recv().context("wgpu map channel closed")?.context("mapping glm5 logits readback")?;
    let v: Vec<f32> = bytemuck::cast_slice(&buf.slice(..(floats * 4) as u64).get_mapped_range()).to_vec();
    buf.unmap();
    Ok(v)
}

impl Glm5GpuDecoder {
    /// Build the 100% GPU-resident graph when every required weight and expert bank lives in VRAM.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some()
            || std::env::var_os("TLLM_WGPU_NO_GLM5_GRAPH").is_some()
        {
            return None;
        }
        let desc = inner.glm5_desc()?;
        let device = &accel.device;
        let n = desc.hidden;
        let reject = |why: &str| {
            if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                eprintln!("[glm5] disabled: {why}");
            }
            tracing::info!("GLM-5 GPU graph disabled: {why}");
        };
        let has_kda = desc.layers.iter().any(|l| matches!(l.mix, Glm5MixDesc::Kda { .. }));
        let has_mla = desc.layers.iter().any(|l| matches!(l.mix, Glm5MixDesc::Mla { .. }));
        if desc.layers.is_empty() || desc.hc != 4 || desc.n_head == 0 {
            reject("unsupported layer count / hc / n_head");
            return None;
        }
        if has_kda && (desc.kda_dim == 0 || desc.kda_dim > 128 || desc.d_conv < 2) {
            reject("unsupported KDA geometry (requires 0 < kda_dim <= 128, d_conv >= 2)");
            return None;
        }
        if has_mla
            && (desc.kv_lora == 0
                || desc.kv_lora > 1024
                || desc.qk_nope == 0
                || desc.qk_nope > 512
                || desc.kv_lora + desc.qk_rope > 1280
                || desc.v_head == 0
                || !desc.qk_rope.is_multiple_of(2))
        {
            reject("unsupported MLA geometry");
            return None;
        }
        if !matches!(desc.gating_func, 1 | 2 | 4) {
            reject("unsupported expert_gating_func");
            return None;
        }
        let check_w = |w: &InkWRef, is_head: bool| -> bool {
            let Some(gw) = accel.weights.get(&w.name) else {
                if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                    eprintln!("[glm5] not resident: {}", w.name);
                }
                return false;
            };
            if !is_head && gw.chunks.len() != 1 {
                g5dbg!(tensor = %w.name, "GLM-5 GPU graph disabled: chunked weight");
                return false;
            }
            accel.pipelines.matvec_pipeline_for(gw.ty, w.n_in).is_some() && check_kquant_align(gw.ty, w.n_in)
        };
        if desc.lm_head.n_in != n || desc.lm_head.n_out != desc.vocab || !check_w(&desc.lm_head, true) {
            reject("LM head");
            return None;
        }
        let di = desc.n_head * desc.kda_dim;
        let qh = desc.qk_nope + desc.qk_rope;
        let row = desc.kv_lora + desc.qk_rope;
        let mut max_ql = 1usize;
        let mut max_kda_rank = 1usize;
        let mut max_dense = 1usize;
        let mut max_ff = 1usize;
        let mut max_sff = 1usize;

        for (il, l) in desc.layers.iter().enumerate() {
            let mut ok = l.attn_norm.len() == n
                && l.ffn_norm.len() == n
                && l.hc_attn.hcw.len() == 27
                && l.hc_ffn.hcw.len() == 27
                && l.hc_attn.fn_w.n_in == 4 * n
                && l.hc_attn.fn_w.n_out == 24
                && l.hc_ffn.fn_w.n_in == 4 * n
                && l.hc_ffn.fn_w.n_out == 24
                && check_w(&l.hc_attn.fn_w, false)
                && check_w(&l.hc_ffn.fn_w, false);
            match &l.mix {
                Glm5MixDesc::Kda { q, k, v, f_a, f_b, g_a, g_b, beta, out, conv, adt, o_norm } => {
                    ok &= [q, k, v, f_a, g_a, beta, out].iter().all(|w| check_w(w, false))
                        && f_b.as_ref().is_none_or(|w| check_w(w, false))
                        && g_b.as_ref().is_none_or(|w| check_w(w, false))
                        && conv.len() == 3 * di * desc.d_conv
                        && adt.len() == desc.n_head + di
                        && o_norm.len() == desc.kda_dim;
                    if let Some(fb) = f_b {
                        max_kda_rank = max_kda_rank.max(fb.n_in);
                    }
                    if let Some(gb) = g_b {
                        max_kda_rank = max_kda_rank.max(gb.n_in);
                    }
                }
                Glm5MixDesc::Mla { q, kv_a, kv_norm, k_b, v_b, gate, out } => {
                    match q {
                        Glm5QDesc::Plain(wq) => ok &= check_w(wq, false),
                        Glm5QDesc::Lora { a, norm, b } => {
                            ok &= check_w(a, false) && check_w(b, false) && norm.len() == a.n_out;
                            max_ql = max_ql.max(a.n_out);
                        }
                    }
                    ok &= check_w(kv_a, false)
                        && check_w(out, false)
                        && gate.as_ref().is_none_or(|w| check_w(w, false))
                        && kv_norm.len() == desc.kv_lora
                        && k_b.len() == desc.n_head * desc.kv_lora * desc.qk_nope
                        && v_b.len() == desc.n_head * desc.kv_lora * desc.v_head;
                }
            }
            match &l.ffn {
                Glm5FfnDesc::Dense { gate, up, down } => {
                    ok &= [gate, up, down].iter().all(|w| check_w(w, false))
                        && gate.n_in == n
                        && up.n_in == n
                        && gate.n_out == up.n_out
                        && down.n_in == gate.n_out
                        && down.n_out == n;
                    max_dense = max_dense.max(gate.n_out);
                }
                Glm5FfnDesc::Moe { router, bias, gate, up, down, n_ff, shared, .. } => {
                    ok &= check_w(router, false)
                        && router.n_in == n
                        && router.n_out == desc.n_experts
                        && bias.len() == desc.n_experts
                        && desc.n_used > 0
                        && desc.n_used <= desc.n_experts
                        && desc.n_experts <= 1024
                        && desc.groups <= 64;
                    for name in [gate, up, down] {
                        match accel.expert_banks.get(name) {
                            Some(b)
                                if b.chunks.len() == 1
                                    && b.n_vram_experts >= desc.n_experts
                                    && accel.pipelines.moe.mul_mat_id_pipeline_for(b.ty, b.n_in).is_some()
                                    && check_kquant_align(b.ty, b.n_in) => {}
                            _ => {
                                g5dbg!(layer = il, bank = %name, "GLM-5 GPU graph disabled: expert bank not 100% resident or unsupported");
                                return None;
                            }
                        }
                    }
                    let (g, u, dn) = (&accel.expert_banks[gate], &accel.expert_banks[up], &accel.expert_banks[down]);
                    ok &= g.n_in == n
                        && u.n_in == n
                        && g.n_out == *n_ff
                        && u.n_out == *n_ff
                        && dn.n_in == *n_ff
                        && dn.n_out == n;
                    max_ff = max_ff.max(*n_ff);
                    if let Some((sg, su, sd)) = shared {
                        ok &= [sg, su, sd].iter().all(|w| check_w(w, false))
                            && sg.n_in == n
                            && su.n_in == n
                            && sg.n_out == su.n_out
                            && sd.n_in == sg.n_out
                            && sd.n_out == n;
                        max_sff = max_sff.max(sg.n_out);
                    }
                }
            }
            if !ok {
                g5dbg!(layer = il, "GLM-5 GPU graph disabled: layer checks failed");
                return None;
            }
        }

        let lim = accel.max_single_buf as usize;
        let max_tokens = if has_mla {
            let by_buf = lim / (row * 4).max(1);
            desc.max_context.max(1).min(by_buf).min(1 << 20)
        } else {
            desc.max_context.clamp(1, 1 << 20)
        };
        if max_tokens < 64 || desc.vocab * 4 > lim {
            reject("KV or vocab buffer limit");
            return None;
        }
        let dims = Dims {
            n,
            di,
            qh,
            row,
            half: desc.qk_rope / 2,
            max_ql,
            max_kda_rank,
            max_dense,
            max_ff,
            max_sff,
            max_tokens,
            has_kda,
            has_mla,
        };
        let top_k = desc.n_used.max(1);
        let per_tok = [
            4 * n * 4,
            if has_kda { 3 * di * 4 } else { 4 },
            if has_mla { desc.n_head * row * 4 } else { 4 },
            top_k * n * 4,
            top_k * max_ff * 4,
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
            .map(|l| {
                let mix = match &l.mix {
                    Glm5MixDesc::Kda { conv, adt, o_norm, .. } => MixBuf::Kda {
                        conv: fb("g5_conv", conv),
                        adt: fb("g5_adt", adt),
                        o_norm: fb("g5_onorm", o_norm),
                    },
                    Glm5MixDesc::Mla { q, kv_norm, k_b, v_b, .. } => MixBuf::Mla {
                        kv_norm: fb("g5_kvnorm", kv_norm),
                        k_b: fb("g5_kb", k_b),
                        v_b: fb("g5_vb", v_b),
                        q_norm: match q {
                            Glm5QDesc::Lora { norm, .. } => Some(fb("g5_qnorm", norm)),
                            Glm5QDesc::Plain(_) => None,
                        },
                    },
                };
                LayerBufs {
                    attn_norm: fb("g5_attn_norm", &l.attn_norm),
                    hcw_attn: fb("g5_hcw_attn", &l.hc_attn.hcw),
                    mix,
                    ffn_norm: fb("g5_ffn_norm", &l.ffn_norm),
                    hcw_ffn: fb("g5_hcw_ffn", &l.hc_ffn.hcw),
                    bias: match &l.ffn {
                        Glm5FfnDesc::Moe { bias, .. } => Some(fb("g5_route_bias", bias)),
                        Glm5FfnDesc::Dense { .. } => None,
                    },
                }
            })
            .collect();
        let out_norm = fb("g5_out_norm", &desc.output_norm);
        let dummy = fb("g5_dummy", &[0.0; 4]);
        let s = Scratch::allocate(device, &desc, &dims, 1, wave_cap);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g5_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (c0, s0) = rope_tables(dims.half, desc.qk_rope, desc.rope_base, 64);
        Some(Self {
            dims,
            base: Pipes::new(device),
            gp: Glm5Pipes::new(device),
            layers,
            out_norm,
            dummy,
            s,
            params,
            seqs: HashMap::new(),
            chunk_cap,
            wave_cap,
            cos_tbl: f32_buf(device, "g5_cos", &c0),
            sin_tbl: f32_buf(device, "g5_sin", &s0),
            rope_cap: 64,
            sampler: GpuSampler::supports(desc.vocab_unpadded, accel.max_single_buf)
                .then(|| GpuSampler::new(device, desc.vocab_unpadded)),
            sample_req: None,
            sample_out: None,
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
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g5_logits_row") });
        enc.copy_buffer_to_buffer(&self.s.logits, 0, &self.s.staging_logits, 0, (n * 4) as u64);
        accel.queue.submit(Some(enc.finish()));
        read_staging(&accel.device, &self.s.staging_logits, n)
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    pub(crate) fn truncate_seq(&mut self, accel: &WgpuAccel, seq: SeqId, new_len: usize) {
        let Some(gs) = self.seqs.get_mut(&seq) else { return };
        if new_len >= gs.len {
            return;
        }
        if new_len == 0 {
            let mut enc =
                accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g5_reset") });
            for b in gs.conv.iter().chain(&gs.s).flatten() {
                enc.clear_buffer(b, 0, None);
            }
            crate::profile::submit(&accel.queue, enc.finish());
            for sn in &mut gs.snaps {
                sn.pos = usize::MAX;
            }
            gs.len = 0;
            gs.lost = None;
            return;
        }
        if !self.dims.has_kda {
            gs.len = new_len;
            return;
        }
        if let Some(sn) = gs.snaps.iter().find(|sn| sn.pos == new_len) {
            let mut enc =
                accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g5_restore") });
            for (dst, src) in gs.conv.iter().zip(&sn.conv).chain(gs.s.iter().zip(&sn.s)) {
                if let (Some(d), Some(s)) = (dst, src) {
                    enc.copy_buffer_to_buffer(s, 0, d, 0, d.size());
                }
            }
            crate::profile::submit(&accel.queue, enc.finish());
            gs.len = new_len;
            gs.lost = None;
        } else {
            gs.lost = Some(new_len);
        }
    }

    fn ensure_scratch(&mut self, accel: &WgpuAccel, m: usize) -> Result<()> {
        if self.s.m_cap >= m {
            return Ok(());
        }
        let new_m = m.next_power_of_two().min(self.chunk_cap.max(m));
        let lim = accel.max_single_buf;
        let d = &self.desc;
        let dm = &self.dims;
        check_buf_limit(new_m * 4 * dm.n * 4, lim, "HC residual")?;
        check_buf_limit(new_m * d.n_used.max(1) * dm.max_ff * 4, lim, "MoE intermediate")?;
        check_buf_limit(new_m * d.n_used.max(1) * dm.n * 4, lim, "MoE down")?;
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
        let mk_zero = |label: &str, floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let entry = self.seqs.entry(seq).or_insert_with(|| {
            let conv_len = 3 * (desc.d_conv.saturating_sub(1)) * dm.di;
            let s_len = desc.n_head * desc.kda_dim * desc.kda_dim;
            let mut conv = Vec::with_capacity(desc.layers.len());
            let mut s = Vec::with_capacity(desc.layers.len());
            for l in &desc.layers {
                if matches!(l.mix, Glm5MixDesc::Kda { .. }) {
                    conv.push(Some(mk_zero("g5_conv_st", conv_len)));
                    s.push(Some(mk_zero("g5_delta_st", s_len)));
                } else {
                    conv.push(None);
                    s.push(None);
                }
            }
            let n_snaps = if dm.has_kda { snap_slots() } else { 0 };
            let snaps: Vec<SnapSlot> = (0..n_snaps)
                .map(|_| SnapSlot {
                    pos: usize::MAX,
                    conv: desc
                        .layers
                        .iter()
                        .map(|l| matches!(l.mix, Glm5MixDesc::Kda { .. }).then(|| mk_zero("g5_sn_conv", conv_len)))
                        .collect(),
                    s: desc
                        .layers
                        .iter()
                        .map(|l| matches!(l.mix, Glm5MixDesc::Kda { .. }).then(|| mk_zero("g5_sn_s", s_len)))
                        .collect(),
                })
                .collect();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g5_init") });
            for b in conv.iter().chain(&s).flatten() {
                enc.clear_buffer(b, 0, None);
            }
            if dm.has_kda {
                crate::profile::submit(&accel.queue, enc.finish());
            }
            GpuSeq { conv, s, kv: vec![None; desc.layers.len()], snaps, snap_next: 0, cap: 0, len: 0, lost: None }
        });
        if dm.has_mla && entry.cap < need {
            let new_cap = need.next_power_of_two().max(64).min(dm.max_tokens.max(need));
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g5_kv_grow") });
            let mut copied = false;
            let mut new_kv = Vec::with_capacity(desc.layers.len());
            for (il, l) in desc.layers.iter().enumerate() {
                if matches!(l.mix, Glm5MixDesc::Mla { .. }) {
                    let nb = mk_zero("g5_kv", new_cap * dm.row);
                    if entry.len > 0 {
                        if let Some(old) = &entry.kv[il] {
                            enc.copy_buffer_to_buffer(old, 0, &nb, 0, (entry.len * dm.row * 4) as u64);
                            copied = true;
                        }
                    }
                    new_kv.push(Some(nb));
                } else {
                    new_kv.push(None);
                }
            }
            if copied {
                crate::profile::submit(&accel.queue, enc.finish());
            }
            entry.kv = new_kv;
            entry.cap = new_cap;
            if dm.half > 0 && self.rope_cap < new_cap {
                let (c, s) = rope_tables(dm.half, desc.qk_rope, desc.rope_base, new_cap);
                self.cos_tbl = f32_buf(device, "g5_cos", &c);
                self.sin_tbl = f32_buf(device, "g5_sin", &s);
                self.rope_cap = new_cap;
            }
        }
        Ok(())
    }

    fn snapshot(&self, enc: &mut wgpu::CommandEncoder, gs: &mut GpuSeq, pos: usize) {
        if pos == 0 || gs.snaps.is_empty() || gs.snaps.iter().any(|s| s.pos == pos) {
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
        let emb = inner.glm5_prepare(tokens, overrides)?;
        self.ensure_scratch(accel, n)?;
        self.ensure_seq(accel, seq, start_pos + n)?;
        let queue = &accel.queue;
        let device = &accel.device;
        {
            let gs = self.seqs.get(&seq).unwrap();
            if gs.len != start_pos {
                bail!("GLM-5 GPU state is at {} but the batch starts at {start_pos} (missing truncate_seq)", gs.len);
            }
            if let Some(l) = gs.lost {
                bail!("GLM-5 recurrent state was lost by a truncate to {l}; the sequence must be re-prefilled");
            }
        }
        queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
        drop(book);

        let vocab = self.desc.vocab;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g5_forward") });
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
                };
                let _ = self.record_graph(accel, &mut enc, 0, &gs, &args, &mut timer)?;
            }
            Ok(())
        })();
        if let Err(e) = res {
            self.seqs.insert(seq, gs);
            return Err(e);
        }
        let s = &self.s;
        let n_rows = if need_logits {
            if per_token {
                consumed
            } else {
                1
            }
        } else {
            0
        };
        if let (Some(req), Some(sampler)) = (&sample_req, &self.sampler) {
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("g5_sample"), timestamp_writes: None })
                .forget_lifetime();
            sampler.encode(device, queue, &mut pass, &s.logits, req);
        }
        let copy_rows = if sample_req.is_some() { 0 } else { n_rows };
        if copy_rows > 0 {
            enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (copy_rows * vocab * 4) as u64);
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
        let out = if let Some(sampler) = &self.sampler {
            if sample_req.is_some() {
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                srx.recv().context("wgpu sample channel closed")?.context("mapping glm5 sample out")?;
                self.sample_out = Some(sampler.finish_read());
                Vec::new()
            } else if copy_rows > 0 {
                let flat = read_staging(device, &s.staging_logits, copy_rows * vocab)?;
                flat.chunks_exact(vocab).map(|c| c[..self.desc.vocab_unpadded].to_vec()).collect()
            } else {
                Vec::new()
            }
        } else if copy_rows > 0 {
            let flat = read_staging(device, &s.staging_logits, copy_rows * vocab)?;
            flat.chunks_exact(vocab).map(|c| c[..self.desc.vocab_unpadded].to_vec()).collect()
        } else {
            Vec::new()
        };
        if let (Some(t), Some(pb)) = (timer.take(), prof_buf) {
            t.collect(device, &pb);
        }
        gs.len = start_pos + consumed;
        self.seqs.insert(seq, gs);
        Ok((out, consumed))
    }

    fn kernel_names(&self, accel: &WgpuAccel) -> HashMap<usize, String> {
        let mut out = HashMap::new();
        self.base.names(&mut out);
        crate::gpu_decode::base_kernel_names(&accel.pipelines, &mut out);
        let gp = &self.gp;
        for (p, n) in [
            (&gp.expand.pipe, "glm5/expand"),
            (&gp.rms.pipe, "glm5/rms"),
            (&gp.hc_split.pipe, "glm5/hc_split"),
            (&gp.pre_norm.pipe, "glm5/pre_norm"),
            (&gp.hc_post.pipe, "glm5/hc_post"),
            (&gp.swiglu_clamp.pipe, "glm5/swiglu_clamp"),
            (&gp.kda_conv.pipe, "glm5/kda_conv"),
            (&gp.kda_step.pipe, "glm5/kda_step"),
            (&gp.mla_kv.pipe, "glm5/mla_kv"),
            (&gp.mla_q.pipe, "glm5/mla_q"),
            (&gp.mla_attn.pipe, "glm5/mla_attn"),
            (&gp.mla_vb.pipe, "glm5/mla_vb"),
            (&gp.route.pipe, "glm5/route"),
            (&gp.group_jobs.pipe, "glm5/group_jobs"),
        ] {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        }
        out
    }

    fn record_graph(
        &self,
        accel: &WgpuAccel,
        enc: &mut wgpu::CommandEncoder,
        slot0: usize,
        gs: &GpuSeq,
        args: &GraphArgs,
        timer: &mut Option<crate::profile::GpuTimer>,
    ) -> Result<usize> {
        let _rec = crate::profile::scope(crate::profile::Bucket::Record);
        let pass = enc
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("g5_graph"), timestamp_writes: None })
            .forget_lifetime();
        let mut r = Rec {
            device: &accel.device,
            queue: &accel.queue,
            params: &self.params,
            pass: Some(pass),
            slot: slot0,
            max_wg: accel.pipelines.max_workgroups_per_dim,
            enc: None,
            timer: None,
        };
        if let Some(t) = timer.take() {
            let fresh = accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g5_idle") });
            r.enc = Some(std::mem::replace(enc, fresh));
            r.timer = Some(t);
        }
        let mut g = GraphRec { d: self, accel, r, m: args.m, pos0: args.pos0 };
        let run = g.run(gs, args);
        let slot = g.r.slot;
        g.r.pass = None;
        let back = g.r.enc.take();
        *timer = g.r.timer.take();
        if let Some(e) = back {
            *enc = e;
        }
        run?;
        crate::profile::note_dispatches(slot.saturating_sub(slot0));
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

struct GraphRec<'a> {
    d: &'a Glm5GpuDecoder,
    accel: &'a WgpuAccel,
    r: Rec<'a>,
    m: usize,
    pos0: usize,
}

impl GraphRec<'_> {
    fn k(&mut self, kern: &Kern, bufs: &[&wgpu::Buffer], prm: &[u32], grid: (u32, u32, u32)) -> Result<()> {
        let dyn_bufs: Vec<&dyn crate::wview::AsWeight> =
            bufs.iter().map(|&b| b as &dyn crate::wview::AsWeight).collect();
        self.r.dispatch(&kern.pipe, &kern.layout, &dyn_bufs, bytemuck::cast_slice(prm), grid)
    }

    fn copy(&mut self, src: &wgpu::Buffer, dst: &wgpu::Buffer, len: usize, s_off: usize, d_off: usize) -> Result<()> {
        let g = self.r.elem_groups(len);
        let prm = CopyParams { len: len as u32, src_off: s_off as u32, dst_off: d_off as u32, wg_x: g.0 };
        self.r.dispatch(&self.d.base.copy, &self.d.base.l_ro_rw, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    fn rms(
        &mut self,
        x: &wgpu::Buffer,
        w: Option<&wgpu::Buffer>,
        out: &wgpu::Buffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let prm = [dim as u32, self.d.desc.eps.to_bits(), u32::from(w.is_some()), dim as u32, dim as u32, 0, 0, 0];
        self.k(&self.d.gp.rms, &[x, w.unwrap_or(&self.d.dummy), out], &prm, (rows as u32, 1, 1))
    }

    fn rms_packed(
        &mut self,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let pl = &self.accel.pipelines;
        let (gx, gy) = crate::shaders::tiled_workgroups(rows as u32, self.r.max_wg);
        let prm = RmsNormParams { n_rows: rows as u32, dim: dim as u32, eps: self.d.desc.eps, wg_x: gx };
        self.r.dispatch(&pl.rms_norm, &pl.layout_ro_ro_rw, &[x, w, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    fn add(&mut self, a: &wgpu::Buffer, b: &wgpu::Buffer, len: usize) -> Result<()> {
        let g = self.r.elem_groups(len);
        let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
        self.r.dispatch(&self.d.base.add, &self.d.base.l_rw_ro, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    fn swiglu(&mut self, g: &wgpu::Buffer, u: &wgpu::Buffer, out: &wgpu::Buffer, len: usize, clamp: f32) -> Result<()> {
        let eg = self.r.elem_groups(len);
        if clamp > 0.0 {
            let prm = [len as u32, eg.0, clamp.to_bits(), 0];
            self.k(&self.d.gp.swiglu_clamp, &[g, u, out], &prm, (eg.0, eg.1, 1))
        } else {
            let pl = &self.accel.pipelines;
            let prm = ElemParams { len: len as u32, wg_x: eg.0, _p1: 0, _p2: 0 };
            self.r.dispatch(&pl.silu_mul, &pl.layout_ro_ro_rw, &[g, u, out], bytemuck::bytes_of(&prm), (eg.0, eg.1, 1))
        }
    }

    fn hc_mix(&mut self, fn_w: &InkWRef, hcw: &wgpu::Buffer, mix: &wgpu::Buffer) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let (n, m) = (d.dims.n, self.m);
        self.rms(&s.res, None, &s.xnf, m, 4 * n)?;
        self.matmul(fn_w, &s.xnf, &s.mm, m)?;
        let prm = [m as u32, d.desc.sinkhorn as u32, d.desc.hc_eps.to_bits(), 0];
        self.k(&d.gp.hc_split, &[&s.mm, hcw, mix], &prm, ((m as u32).div_ceil(64), 1, 1))
    }

    fn pre_norm(
        &mut self,
        mix: &wgpu::Buffer,
        w: &wgpu::Buffer,
        out: &wgpu::Buffer,
        row0: usize,
        rows: usize,
    ) -> Result<()> {
        let d = self.d;
        let prm = [d.dims.n as u32, 4, d.desc.eps.to_bits(), 1, row0 as u32, 0, 0, 0];
        self.k(&d.gp.pre_norm, &[&d.s.res, mix, w, out], &prm, (rows as u32, 1, 1))
    }

    fn hc_post(&mut self, x: &wgpu::Buffer, mix: &wgpu::Buffer) -> Result<()> {
        let d = self.d;
        let (n, m) = (d.dims.n, self.m);
        let g = self.r.elem_groups(m * n);
        let prm = [m as u32, n as u32, g.0, 0];
        self.k(&d.gp.hc_post, &[x, mix, &d.s.res], &prm, (g.0, g.1, 1))
    }

    fn matmul(&mut self, w: &InkWRef, x: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize) -> Result<()> {
        let pl = &self.accel.pipelines;
        let max_wg = self.r.max_wg;
        let gw = self.accel.weights.get(&w.name).context("resident weight missing")?;
        let (n_in, n_out) = (w.n_in, w.n_out);
        if rows >= crate::shaders::GEMM_MIN_ROWS {
            if let Some(gemm) = pl.gemm_pipeline_for(gw.ty, n_in, n_out, rows) {
                let n_tiles = (n_out as u32).div_ceil(pl.gemm_bn_for(gw.ty, n_out, rows));
                let (gx, gy) = crate::shaders::tiled_workgroups(n_tiles, max_wg);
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

    #[allow(clippy::too_many_arguments)]
    fn kda(
        &mut self,
        gs: &GpuSeq,
        il: usize,
        lb: &LayerBufs,
        q: &InkWRef,
        k: &InkWRef,
        v: &InkWRef,
        f_a: &InkWRef,
        f_b: Option<&InkWRef>,
        g_a: &InkWRef,
        g_b: Option<&InkWRef>,
        beta: &InkWRef,
        out: &InkWRef,
    ) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let m = self.m;
        let di = d.dims.di;
        let MixBuf::Kda { conv, adt, o_norm } = &lb.mix else { bail!("layer {il} is not KDA") };
        let cs = gs.conv[il].as_ref().context("missing KDA conv state")?;
        let st = gs.s[il].as_ref().context("missing KDA delta state")?;
        self.matmul(q, &s.xn, &s.qp, m)?;
        self.matmul(k, &s.xn, &s.kp, m)?;
        self.matmul(v, &s.xn, &s.vp, m)?;
        if let Some(fb) = f_b {
            self.matmul(f_a, &s.xn, &s.kda_lora, m)?;
            self.matmul(fb, &s.kda_lora, &s.fp, m)?;
        } else {
            self.matmul(f_a, &s.xn, &s.fp, m)?;
        }
        if let Some(gb) = g_b {
            self.matmul(g_a, &s.xn, &s.kda_lora, m)?;
            self.matmul(gb, &s.kda_lora, &s.gp, m)?;
        } else {
            self.matmul(g_a, &s.xn, &s.gp, m)?;
        }
        self.matmul(beta, &s.xn, &s.bp, m)?;
        let hist = desc.d_conv - 1;
        for (part, inp) in [&s.qp, &s.kp, &s.vp].iter().enumerate() {
            let prm = [
                di as u32,
                desc.d_conv as u32,
                m as u32,
                (part * di * desc.d_conv) as u32,
                (part * hist * di) as u32,
                (part * m * di) as u32,
                0,
                0,
            ];
            self.k(&d.gp.kda_conv, &[inp, conv, cs, &s.cqkv], &prm, ((di as u32).div_ceil(256), 1, 1))?;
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
        self.k(
            &d.gp.kda_step,
            &[&s.cqkv, &s.fp, &s.gp, &s.bp, adt, o_norm, st, &s.y],
            &prm,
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
        q: &Glm5QDesc,
        kv_a: &InkWRef,
        gate: Option<&InkWRef>,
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
        match q {
            Glm5QDesc::Plain(wq) => self.matmul(wq, &s.xn, &s.qfull, m)?,
            Glm5QDesc::Lora { a, b, .. } => {
                self.matmul(a, &s.xn, &s.ql, m)?;
                let qn = q_norm.as_ref().context("missing q norm")?;
                self.rms_packed(&s.ql, qn, &s.qln, m, a.n_out)?;
                self.matmul(b, &s.qln, &s.qfull, m)?;
            }
        }
        self.matmul(kv_a, &s.xn, &s.kva, m)?;
        let (gate_buf, no_gate) = if let Some(gw) = gate {
            self.matmul(gw, &s.xn, &s.gts, m)?;
            (&s.gts, 0u32)
        } else {
            (&d.dummy, 1u32)
        };
        let prm = [lat as u32, rope as u32, dm.row as u32, self.pos0 as u32, desc.eps.to_bits(), dm.half as u32, 0, 0];
        self.k(&d.gp.mla_kv, &[&s.kva, kv_norm, &d.cos_tbl, &d.sin_tbl, kv], &prm, (m as u32, 1, 1))?;
        let prm = [nh as u32, nope as u32, rope as u32, lat as u32, self.pos0 as u32, dm.half as u32, 0, 0];
        self.k(&d.gp.mla_q, &[&s.qfull, k_b, &d.cos_tbl, &d.sin_tbl, &s.qabs], &prm, ((m * nh) as u32, 1, 1))?;
        let scale = (1.0 / (dm.qh as f32).sqrt()).to_bits();
        let prm = [nh as u32, lat as u32, rope as u32, self.pos0 as u32, scale, 0, 0, 0];
        self.k(&d.gp.mla_attn, &[&s.qabs, kv, &s.olat], &prm, ((m * nh) as u32, 1, 1))?;
        let prm = [nh as u32, lat as u32, vh as u32, no_gate];
        self.k(&d.gp.mla_vb, &[&s.olat, v_b, gate_buf, &s.ctx], &prm, ((m * nh) as u32, 1, 1))?;
        self.matmul(out, &s.ctx, &s.blk, m)
    }

    fn moe(&mut self, il: usize, lb: &LayerBufs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let l = &desc.layers[il];
        let Glm5FfnDesc::Moe { router, has_bias, gate: gname, up: uname, down: dname, n_ff, shared, .. } = &l.ffn
        else {
            bail!("layer {il} is not MoE")
        };
        let (n, m) = (d.dims.n, self.m);
        let top_k = desc.n_used;
        let n_slots = m * top_k;
        let pl = &self.accel.pipelines;
        let bias = lb.bias.as_ref().unwrap_or(&d.dummy);
        let use_sigmoid: u32 = match desc.gating_func {
            1 => 0,
            4 => 2,
            _ => 1,
        };

        self.matmul(router, &s.xn, &s.moe_logits, m)?;
        let rprm: [u32; 12] = [
            m as u32,
            desc.n_experts as u32,
            top_k as u32,
            use_sigmoid,
            u32::from(desc.norm_weights),
            u32::from(*has_bias),
            desc.weights_scale.to_bits(),
            (il * top_k) as u32,
            desc.groups as u32,
            desc.groups_used as u32,
            0,
            0,
        ];
        self.k(
            &d.gp.route,
            &[&s.moe_logits, bias, &s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.moe_hist],
            &rprm,
            (m as u32, 1, 1),
        )?;

        let gate = &self.accel.expert_banks[gname];
        let up = &self.accel.expert_banks[uname];
        let down = &self.accel.expert_banks[dname];
        let (gx_gu, gy_gu) = pl.moe.mul_mat_id_groups_for(gate.ty, gate.n_out, gate.n_in, self.r.max_wg);
        let (gx_u, gy_u) = pl.moe.mul_mat_id_groups_for(up.ty, up.n_out, up.n_in, self.r.max_wg);
        let (gx_dn, gy_dn) = pl.moe.mul_mat_id_groups_for(down.ty, down.n_out, down.n_in, self.r.max_wg);
        // `ling_route_wgsl` already writes direct job tables for `m == 1`.
        let grouped = m > 1
            && n_slots as u32 <= self.r.max_wg
            && (gx_gu, gy_gu) == (gx_u, gy_u)
            && std::env::var_os("TLLM_WGPU_NO_MOE_GROUPING").is_none();
        if grouped {
            let prm = [n_slots as u32, top_k as u32, desc.n_experts as u32, gx_gu, gy_gu, gx_dn, gy_dn, 0u32];
            self.k(&d.gp.group_jobs, &[&s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.moe_args], &prm, (1, 1, 1))?;
        }

        // Two `mul_mat_id` calls (`gate`, `up`) + `DS_SWIGLU_WGSL` (handles `Q2_K_S` / `IQ*` mixed quants).
        self.mul_mat_id(gate, &s.xn, &s.moe_jobs, &s.moe_g, n_slots, grouped.then_some(0))?;
        self.mul_mat_id(up, &s.xn, &s.moe_jobs, &s.moe_u, n_slots, grouped.then_some(0))?;
        self.swiglu(&s.moe_g, &s.moe_u, &s.moe_mid, n_slots * n_ff, l.clamp_exp)?;
        self.mul_mat_id(down, &s.moe_mid, &s.moe_jobs_dn, &s.moe_fd, n_slots, grouped.then_some(16))?;

        let g = self.r.elem_groups(m * n);
        let cprm = MoeCombineParams { n_tokens: m as u32, hidden: n as u32, top_k: top_k as u32, wg_x: g.0 };
        self.r.dispatch(
            &pl.moe.combine,
            &pl.layout_ro_ro_rw,
            &[&s.moe_fd, &s.moe_route, &s.moe_out],
            bytemuck::bytes_of(&cprm),
            (g.0, g.1, 1),
        )?;

        if let Some((sg, su, sd)) = shared {
            self.matmul(sg, &s.xn, &s.sh_g, m)?;
            self.matmul(su, &s.xn, &s.sh_u, m)?;
            self.swiglu(&s.sh_g, &s.sh_u, &s.sh_mid, m * sg.n_out, l.clamp_shared)?;
            self.matmul(sd, &s.sh_mid, &s.sh_out, m)?;
            self.add(&s.moe_out, &s.sh_out, m * n)?;
        }
        Ok(())
    }

    fn run(&mut self, gs: &GpuSeq, a: &GraphArgs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let dm = &d.dims;
        let (n, m) = (dm.n, self.m);
        if m as u32 > self.r.max_wg || desc.n_head as u32 > self.r.max_wg {
            bail!("batch or head count exceeds workgroup limit");
        }
        let emb_off = if a.from_row { a.tok_off * n } else { 0 };
        if emb_off == 0 {
            let g = self.r.elem_groups(m * 4 * n);
            let prm = [m as u32, n as u32, 4, g.0];
            self.k(&d.gp.expand, &[&s.emb, &s.res], &prm, (g.0, g.1, 1))?;
        } else {
            self.copy(&s.emb, &s.xn, n, emb_off, 0)?;
            let g = self.r.elem_groups(m * 4 * n);
            let prm = [m as u32, n as u32, 4, g.0];
            self.k(&d.gp.expand, &[&s.xn, &s.res], &prm, (g.0, g.1, 1))?;
        }
        for (il, l) in desc.layers.iter().enumerate() {
            let lb = &d.layers[il];
            // Attention / KDA sublayer (HcMode::Immediate).
            self.hc_mix(&l.hc_attn.fn_w, &lb.hcw_attn, &s.mix_attn)?;
            self.pre_norm(&s.mix_attn, &lb.attn_norm, &s.xn, 0, m)?;
            match &l.mix {
                Glm5MixDesc::Kda { q, k, v, f_a, f_b, g_a, g_b, beta, out, .. } => {
                    self.kda(gs, il, lb, q, k, v, f_a, f_b.as_ref(), g_a, g_b.as_ref(), beta, out)?;
                }
                Glm5MixDesc::Mla { q, kv_a, gate, out, .. } => {
                    self.mla(gs, il, lb, q, kv_a, gate.as_ref(), out)?;
                }
            }
            self.hc_post(&s.blk, &s.mix_attn)?;

            // FFN / MoE sublayer (HcMode::Immediate).
            self.hc_mix(&l.hc_ffn.fn_w, &lb.hcw_ffn, &s.mix_ffn)?;
            self.pre_norm(&s.mix_ffn, &lb.ffn_norm, &s.xn, 0, m)?;
            match &l.ffn {
                Glm5FfnDesc::Dense { gate, up, down } => {
                    self.matmul(gate, &s.xn, &s.dg, m)?;
                    self.matmul(up, &s.xn, &s.du, m)?;
                    self.swiglu(&s.dg, &s.du, &s.dmid, m * gate.n_out, l.clamp_shared)?;
                    self.matmul(down, &s.dmid, &s.cur, m)?;
                    self.hc_post(&s.cur, &s.mix_ffn)?;
                }
                Glm5FfnDesc::Moe { .. } => {
                    self.moe(il, lb)?;
                    self.hc_post(&s.moe_out, &s.mix_ffn)?;
                }
            }
        }
        if let Some(row) = a.logits_row {
            // HcHeadMode::Mean fused with `output_norm`.
            self.pre_norm(&s.head_mix, &d.out_norm, &s.xf, m - 1, 1)?;
            if row == 0 {
                self.lm_head(&s.xf, &s.logits)?;
            } else {
                self.lm_head(&s.xf, &s.logits_one)?;
                self.copy(&s.logits_one, &s.logits, desc.vocab, 0, row * desc.vocab)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::WgpuBackend;
    use crate::cpu::glm5_test::build_synthetic_glm5_gguf;
    use crate::cpu::TieredBudget;
    use tllm_core::engine::{Backend, ForwardItem};

    #[test]
    fn glm5_wgsl_modules_validate_with_naga() {
        let route = ling_route_wgsl();
        let modules = [
            ("Q4_EXPAND_WGSL", Q4_EXPAND_WGSL),
            ("DS_RMS_WGSL", DS_RMS_WGSL),
            ("DS_HC_SPLIT_WGSL", DS_HC_SPLIT_WGSL),
            ("DS_PRE_NORM_WGSL", DS_PRE_NORM_WGSL),
            ("DS_HC_POST_WGSL", DS_HC_POST_WGSL),
            ("DS_SWIGLU_WGSL", DS_SWIGLU_WGSL),
            ("LING_KDA_CONV_WGSL", LING_KDA_CONV_WGSL),
            ("LING_KDA_STEP_WGSL", LING_KDA_STEP_WGSL),
            ("LING_MLA_KV_WGSL", LING_MLA_KV_WGSL),
            ("LING_MLA_Q_WGSL", LING_MLA_Q_WGSL),
            ("LING_MLA_ATTN_WGSL", LING_MLA_ATTN_WGSL),
            ("LING_MLA_VB_WGSL", LING_MLA_VB_WGSL),
            ("ling_route_wgsl", route.as_str()),
            ("INK_GROUP_JOBS_WGSL", INK_GROUP_JOBS_WGSL),
        ];
        for (name, src) in modules {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {e}"));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{name} invalid: {e}"));
        }
        // Verify NoPE (`p.half != 0u`) and optional gate (`p.no_gate == 0u`) guards are present.
        assert!(LING_MLA_KV_WGSL.contains("p.half != 0u"));
        assert!(LING_MLA_Q_WGSL.contains("p.half != 0u"));
        assert!(LING_MLA_VB_WGSL.contains("no_gate: u32") && LING_MLA_VB_WGSL.contains("p.no_gate == 0u"));
        assert!(route.contains("n_groups: u32") && route.contains("groups_used: u32"));
    }

    #[test]
    fn glm5_gpu_matches_cpu_when_adapter_present() {
        let Some(adapter) = crate::device::select_best_adapter(&crate::device::probe_adapters(), None) else {
            eprintln!("no GPU adapter; skipping GLM-5 GPU-vs-CPU parity test");
            return;
        };
        for (tag, low_rank, attn_gate, gating_func, rope) in
            [("nope-nogate-sig", true, false, 2u32, 0usize), ("rope-gate-sp", false, true, 4u32, 4usize)]
        {
            let path = build_synthetic_glm5_gguf(tag, low_rank, attn_gate, true, gating_func, rope);
            let mut cpu = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
            let budget = TieredBudget { vram_bytes: 256 << 20, ram_bytes: 256 << 20, allow_mmap_stream: true };
            let mut gpu = WgpuBackend::load(&path, budget, Some(adapter)).unwrap();
            assert!(gpu.glm5_decode_active(), "expected GLM-5 GPU graph active for {tag}");

            // Prefill + decode + truncate rollback parity.
            let prefill = ForwardItem {
                seq: 1,
                tokens: vec![1, 3, 5],
                start_pos: 0,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            };
            let c1 = cpu.forward(std::slice::from_ref(&prefill)).unwrap();
            let g1 = gpu.forward(&[prefill]).unwrap();
            let diff1 = c1[0].iter().zip(&g1[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff1 < 1e-2, "{tag} prefill max abs diff {diff1}");

            let dec = ForwardItem {
                seq: 1,
                tokens: vec![7],
                start_pos: 3,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            };
            let c2 = cpu.forward(std::slice::from_ref(&dec)).unwrap();
            let g2 = gpu.forward(&[dec]).unwrap();
            let diff2 = c2[0].iter().zip(&g2[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff2 < 1e-2, "{tag} decode max abs diff {diff2}");

            cpu.truncate_seq(1, 3);
            gpu.truncate_seq(1, 3);
            let dec2 = ForwardItem {
                seq: 1,
                tokens: vec![7],
                start_pos: 3,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            };
            let g3 = gpu.forward(&[dec2]).unwrap();
            let diff3 = g2[0].iter().zip(&g3[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff3 < 1e-4, "{tag} truncate rollback max abs diff {diff3}");

            std::fs::remove_dir_all(path.parent().unwrap()).ok();
        }
    }
}
