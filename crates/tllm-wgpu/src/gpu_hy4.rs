//! GPU-resident single-command-buffer forward pass for Tencent Hy4.1-Flash (`hy_v4_flash` / `hy-v4-flash`).
//!
//! On Apple Silicon M2 Ultra (192 GB UMA), Hy4.1-Flash (~160 GB) fits 100% resident (dense + all
//! 512 routed experts/layer on GPU). Optional external `ple.file` Engram GGUF mmap is host-gathered
//! once per token batch and uploaded via `queue.write_buffer` (mirroring `gpu_dsv4.rs`).
//!
//! Composes verified existing WGSL kernels:
//! - `Q4_EXPAND_WGSL`, `DS_RMS_WGSL`, `DS_HC_SPLIT_WGSL`, `DS_PRE_NORM_WGSL`, `DS_HC_POST_WGSL`,
//!   `DS_SWIGLU_WGSL`, `DS_ENGRAM_WGSL`
//! - `LING_MLA_{KV,Q,VB}_WGSL` (`neox = 0u` preserves exact interleaved-pair RoPE dot products,
//!   identical to `interleaved_to_neox` + NeoX half-split; `no_gate = 1u` so per-element `attn_gate`
//!   applies cleanly via `base.sigmoid_mul`)
//! - `ling_route_wgsl()` (supports `expert_gating_func` `4` = sqrt-softplus and `2` = sigmoid,
//!   `exp_probs_b.bias`, groups, `expert_weights_norm`, `expert_weights_scale`, up to 1024 experts)
//! - `INK_GROUP_JOBS_WGSL`
//!
//! Plus the 5 new Hy4.1 kernels from `gpu_hy4_shaders`:
//! - `HY4_HC_ID_WGSL`, `HY4_HC_READ_WGSL`, `HY4_ENGRAM_NORM_ROWS_WGSL`, `HY4_ENGRAM_APPLY_WGSL`,
//!   `HY4_MLA_ATTN_SINKS_WGSL` (tiled online softmax with `sinks[h]` and `window`, no `sc[1024]`).

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;

use crate::backend::WgpuAccel;
use crate::cpu::{
    hy4_rope_freqs, CpuGgufBackend, Hy4AttnOutDesc, Hy4Desc, Hy4FfnDesc, Hy4GroupedOutADesc, Hy4HcDesc, Hy4HcHeadDesc,
    Hy4HcKind, InkWRef, HY_V4_FLASH_ENGRAM_EPS,
};
use crate::gpu_decode::{
    check_kquant_align, f32_buf, scratch_buf, staging_buf, CopyParams, Pipes, Rec, PARAM_SLOT, PARAM_SLOTS,
    SIGMOID_MUL_WGSL,
};
use crate::gpu_dsv4_shaders::{
    DS_ENGRAM_WGSL, DS_HC_POST_WGSL, DS_HC_SPLIT_WGSL, DS_PRE_NORM_WGSL, DS_RMS_WGSL, DS_SWIGLU_WGSL,
};
use crate::gpu_hy4_shaders::{
    HY4_ENGRAM_APPLY_WGSL, HY4_ENGRAM_NORM_ROWS_WGSL, HY4_HC_ID_WGSL, HY4_HC_READ_WGSL, HY4_MLA_ATTN_SINKS_WGSL,
};
use crate::gpu_inkling::INK_GROUP_JOBS_WGSL;
use crate::gpu_ling_shaders::{ling_route_wgsl, LING_MLA_KV_WGSL, LING_MLA_Q_WGSL, LING_MLA_VB_WGSL};
use crate::gpu_qwen4_shaders::Q4_EXPAND_WGSL;
use crate::gpu_sample::{GpuSampler, SampleReq};
use crate::moe_shaders::{MoeCombineParams, MulMatIdParams, MOE_JOB_STRIDE};
use crate::shaders::{ElemParams, MatvecParams, RmsNormParams};

const MAX_WAVE_TOKENS: usize = 8;

/// Gather group `gi` out of `[m, groups, in_g]` into `[m, in_g]`.
const HY4_GROUP_SLICE_WGSL: &str = r#"
struct P { m: u32, groups: u32, in_g: u32, gi: u32, wg_x: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (idx >= p.m * p.in_g) { return; }
    let t = idx / p.in_g;
    let d = idx % p.in_g;
    dst[idx] = src[(t * p.groups + p.gi) * p.in_g + d];
}
"#;

/// Scatter `[m, o_lora]` into group `gi` of `[m, groups, o_lora]`.
const HY4_GROUP_SCATTER_WGSL: &str = r#"
struct P { m: u32, groups: u32, o_lora: u32, gi: u32, wg_x: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (idx >= p.m * p.o_lora) { return; }
    let t = idx / p.o_lora;
    let d = idx % p.o_lora;
    dst[(t * p.groups + p.gi) * p.o_lora + d] = src[idx];
}
"#;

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

struct Hy4Pipes {
    expand: Kern,
    rms: Kern,
    hc_split: Kern,
    hc_id: Kern,
    hc_read: Kern,
    pre_norm: Kern,
    hc_post: Kern,
    engram_norm_rows: Kern,
    engram_apply_hy4: Kern,
    engram_apply_ds: Kern,
    swiglu_clamp: Kern,
    mla_kv: Kern,
    mla_q: Kern,
    mla_attn_sinks: Kern,
    mla_vb: Kern,
    sigmoid_mul: Kern,
    group_slice: Kern,
    group_scatter: Kern,
    route: Kern,
    group_jobs: Kern,
}

impl Hy4Pipes {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            expand: kern(device, "hy4-expand", Q4_EXPAND_WGSL, "rw"),
            rms: kern(device, "hy4-rms", DS_RMS_WGSL, "rrw"),
            hc_split: kern(device, "hy4-hc-split", DS_HC_SPLIT_WGSL, "rrw"),
            hc_id: kern(device, "hy4-hc-id", HY4_HC_ID_WGSL, "rrw"),
            hc_read: kern(device, "hy4-hc-read", HY4_HC_READ_WGSL, "rrw"),
            pre_norm: kern(device, "hy4-pre-norm", DS_PRE_NORM_WGSL, "rrrw"),
            hc_post: kern(device, "hy4-hc-post", DS_HC_POST_WGSL, "rrw"),
            engram_norm_rows: kern(device, "hy4-engram-norm", HY4_ENGRAM_NORM_ROWS_WGSL, "rrw"),
            engram_apply_hy4: kern(device, "hy4-engram-apply", HY4_ENGRAM_APPLY_WGSL, "rrrrrrw"),
            engram_apply_ds: kern(device, "hy4-engram-ds", DS_ENGRAM_WGSL, "rrw"),
            swiglu_clamp: kern(device, "hy4-swiglu-clamp", DS_SWIGLU_WGSL, "rrw"),
            mla_kv: kern(device, "hy4-mla-kv", LING_MLA_KV_WGSL, "rrrrw"),
            mla_q: kern(device, "hy4-mla-q", LING_MLA_Q_WGSL, "rrrrw"),
            mla_attn_sinks: kern(device, "hy4-mla-attn-sinks", HY4_MLA_ATTN_SINKS_WGSL, "rrrw"),
            mla_vb: kern(device, "hy4-mla-vb", LING_MLA_VB_WGSL, "rrrw"),
            sigmoid_mul: kern(device, "hy4-sigmoid-mul", SIGMOID_MUL_WGSL, "wr"),
            group_slice: kern(device, "hy4-grp-slice", HY4_GROUP_SLICE_WGSL, "rw"),
            group_scatter: kern(device, "hy4-grp-scatter", HY4_GROUP_SCATTER_WGSL, "rw"),
            route: kern(device, "hy4-route", &ling_route_wgsl(), "rrwwww"),
            group_jobs: kern(device, "hy4-group-jobs", INK_GROUP_JOBS_WGSL, "rwww"),
        }
    }
}

struct EngramBufs {
    kv_b: Option<wgpu::Buffer>,
    gate: wgpu::Buffer,
    hc_scale: Option<wgpu::Buffer>,
    lookup_norm: Option<wgpu::Buffer>,
    pre_gamma: Option<wgpu::Buffer>,
}

struct LayerBufs {
    attn_norm: wgpu::Buffer,
    post_attn_norm: Option<wgpu::Buffer>,
    hcw_attn: wgpu::Buffer,
    hcw_ffn: wgpu::Buffer,
    sinks: wgpu::Buffer,
    q_a_norm: wgpu::Buffer,
    kv_norm: wgpu::Buffer,
    k_b: wgpu::Buffer,
    v_b: wgpu::Buffer,
    engram: Option<EngramBufs>,
    ffn_norm: wgpu::Buffer,
    post_ffn_norm: Option<wgpu::Buffer>,
    routed_norm: Option<wgpu::Buffer>,
    bias: Option<wgpu::Buffer>,
}

enum HeadBuf {
    Mixer(wgpu::Buffer),
    ReadMix(wgpu::Buffer),
    LastLayerMix,
}

struct GpuSeq {
    kv: Vec<wgpu::Buffer>,
    cap: usize,
    len: usize,
}

struct Scratch {
    m_cap: usize,
    emb: wgpu::Buffer,
    res: wgpu::Buffer,
    xnf: wgpu::Buffer,
    mm: wgpu::Buffer,
    mix_attn: wgpu::Buffer,
    mix_ffn: wgpu::Buffer,
    mix_head: wgpu::Buffer,
    xn: wgpu::Buffer,
    blk: wgpu::Buffer,
    cur: wgpu::Buffer,
    // Engram
    eng_emb: Vec<wgpu::Buffer>,
    eng_valid: wgpu::Buffer,
    eng_kv: wgpu::Buffer,
    // MLA
    ql: wgpu::Buffer,
    qln: wgpu::Buffer,
    qfull: wgpu::Buffer,
    kva: wgpu::Buffer,
    qabs: wgpu::Buffer,
    olat: wgpu::Buffer,
    ap: wgpu::Buffer,
    agate: wgpu::Buffer,
    grp_in: wgpu::Buffer,
    grp_y: wgpu::Buffer,
    grp_oa: wgpu::Buffer,
    // Dense / LatentMoE / shared
    dg: wgpu::Buffer,
    du: wgpu::Buffer,
    dmid: wgpu::Buffer,
    moe_logits: wgpu::Buffer,
    moe_route: wgpu::Buffer,
    moe_jobs: wgpu::Buffer,
    moe_jobs_dn: wgpu::Buffer,
    moe_args: wgpu::Buffer,
    moe_hist: wgpu::Buffer,
    moe_in: wgpu::Buffer,
    moe_g: wgpu::Buffer,
    moe_u: wgpu::Buffer,
    moe_mid: wgpu::Buffer,
    moe_fd: wgpu::Buffer,
    moe_lat_out: wgpu::Buffer,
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
    qh: usize,
    row: usize,
    half: usize,
    max_ql: usize,
    max_in_g: usize,
    max_o_lora: usize,
    max_oa: usize,
    max_dense: usize,
    max_exp_in: usize,
    max_exp_out: usize,
    max_ff: usize,
    max_sff: usize,
    max_tokens: usize,
    has_swa: bool,
    has_yarn: bool,
}

pub(crate) struct Hy4GpuDecoder {
    desc: Hy4Desc,
    dims: Dims,
    base: Pipes,
    hp: Hy4Pipes,
    layers: Vec<LayerBufs>,
    head_buf: HeadBuf,
    out_norm: wgpu::Buffer,
    dummy: wgpu::Buffer,
    s: Scratch,
    params: wgpu::Buffer,
    seqs: HashMap<SeqId, GpuSeq>,
    chunk_cap: usize,
    wave_cap: usize,
    cos_plain: wgpu::Buffer,
    sin_plain: wgpu::Buffer,
    cos_swa: wgpu::Buffer,
    sin_swa: wgpu::Buffer,
    cos_yarn: wgpu::Buffer,
    sin_yarn: wgpu::Buffer,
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
        bail!("Hy4.1 GPU scratch {what} ({bytes} B) exceeds the adapter's max buffer ({limit} B)");
    }
    Ok(())
}

type RopeTable = (Vec<f32>, Vec<f32>);

fn rope_tables_from_freqs(freqs: &[f64], cap: usize) -> RopeTable {
    let half = freqs.len();
    if half == 0 {
        return (vec![0.0f32; 4], vec![0.0f32; 4]);
    }
    let mut c = vec![0.0f32; cap * half];
    let mut s = vec![0.0f32; cap * half];
    for pos in 0..cap {
        for (i, &f) in freqs.iter().enumerate() {
            let ang = pos as f64 * f;
            c[pos * half + i] = ang.cos() as f32;
            s[pos * half + i] = ang.sin() as f32;
        }
    }
    (c, s)
}

fn build_rope_set(d: &Hy4Desc, cap: usize) -> (RopeTable, RopeTable, RopeTable) {
    let fp = hy4_rope_freqs(d.qk_rope, d.rope_base, None);
    let fs = hy4_rope_freqs(d.qk_rope, d.swa_base, None);
    let fy = if d.yarn_factor != 1.0 {
        hy4_rope_freqs(d.qk_rope, d.rope_base, Some((d.yarn_factor, d.orig_ctx, d.beta_fast, d.beta_slow)))
    } else {
        fp.clone()
    };
    (rope_tables_from_freqs(&fp, cap), rope_tables_from_freqs(&fs, cap), rope_tables_from_freqs(&fy, cap))
}

impl Scratch {
    fn allocate(device: &wgpu::Device, d: &Hy4Desc, dm: &Dims, m: usize, wave_cap: usize) -> Self {
        let n = dm.n;
        let b = |label: &str, floats: usize| rd_buf(device, label, floats);
        let top_k = d.n_used.max(1);
        let nh = d.max_n_head;
        let eng_floats = (d.engram_n_cols * d.engram_head_dim).max(1);
        let eng_emb = (0..d.engram_n_modules).map(|_| b("hy4_eng_emb", m * eng_floats)).collect();
        let eng_valid = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hy4_eng_valid"),
            size: ((m.max(4)) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            m_cap: m,
            emb: b("hy4_emb", m * n),
            res: b("hy4_res", m * 4 * n),
            xnf: b("hy4_xnf", m * 4 * n),
            mm: b("hy4_mm", m * 24),
            mix_attn: b("hy4_mix_attn", m * 24),
            mix_ffn: b("hy4_mix_ffn", m * 24),
            mix_head: b("hy4_mix_head", m * 24),
            xn: b("hy4_xn", m * n),
            blk: b("hy4_blk", m * n),
            cur: b("hy4_cur", m * n.max(dm.max_exp_in)),
            eng_emb,
            eng_valid,
            eng_kv: b("hy4_eng_kv", if d.engram_n_modules > 0 { m * 5 * n } else { 4 }),
            ql: b("hy4_ql", m * dm.max_ql),
            qln: b("hy4_qln", m * dm.max_ql),
            qfull: b("hy4_qfull", m * nh * dm.qh),
            kva: b("hy4_kva", m * dm.row),
            qabs: b("hy4_qabs", m * nh * dm.row),
            olat: b("hy4_olat", m * nh * d.kv_lora),
            ap: b("hy4_ap", m * nh * d.v_dim),
            agate: b("hy4_agate", m * nh * d.v_dim),
            grp_in: b("hy4_grp_in", m * dm.max_in_g.max(eng_floats)),
            grp_y: b("hy4_grp_y", m * dm.max_o_lora),
            grp_oa: b("hy4_grp_oa", m * dm.max_oa),
            dg: b("hy4_dg", m * dm.max_dense),
            du: b("hy4_du", m * dm.max_dense),
            dmid: b("hy4_dmid", m * dm.max_dense),
            moe_logits: b("hy4_moe_logits", m * d.n_experts),
            moe_route: b("hy4_moe_route", m * top_k * 2),
            moe_jobs: b("hy4_moe_jobs", m * top_k * MOE_JOB_STRIDE),
            moe_jobs_dn: b("hy4_moe_jobs_dn", m * top_k * MOE_JOB_STRIDE),
            moe_args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hy4_moe_args"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            moe_hist: b("hy4_moe_hist", d.layers.len().max(1) * top_k),
            moe_in: b("hy4_moe_in", m * dm.max_exp_in),
            moe_g: b("hy4_moe_g", m * top_k * dm.max_ff),
            moe_u: b("hy4_moe_u", m * top_k * dm.max_ff),
            moe_mid: b("hy4_moe_mid", m * top_k * dm.max_ff),
            moe_fd: b("hy4_moe_fd", m * top_k * dm.max_exp_out),
            moe_lat_out: b("hy4_moe_lat_out", m * dm.max_exp_out),
            moe_out: b("hy4_moe_out", m * n),
            sh_g: b("hy4_sh_g", m * dm.max_sff),
            sh_u: b("hy4_sh_u", m * dm.max_sff),
            sh_mid: b("hy4_sh_mid", m * dm.max_sff),
            sh_out: b("hy4_sh_out", m * n),
            xf: b("hy4_xf", wave_cap.max(1) * n),
            logits_one: b("hy4_logits_one", d.vocab),
            logits: b("hy4_logits", wave_cap.max(1) * d.vocab),
            staging_logits: staging_buf(device, "hy4_staging_logits", wave_cap.max(1) * d.vocab),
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
    rx.recv().context("wgpu map channel closed")?.context("mapping hy4 logits readback")?;
    let v: Vec<f32> = bytemuck::cast_slice(&buf.slice(..(floats * 4) as u64).get_mapped_range()).to_vec();
    buf.unmap();
    Ok(v)
}

impl Hy4GpuDecoder {
    /// Build the GPU-resident Hy4.1-Flash graph when every backbone weight and expert bank lives in VRAM.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some()
            || std::env::var_os("TLLM_WGPU_NO_HY4_GRAPH").is_some()
        {
            return None;
        }
        let desc = inner.hy4_desc()?;
        let device = &accel.device;
        let n = desc.hidden;
        let reject = |why: &str| {
            if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                eprintln!("[hy4] disabled: {why}");
            }
            tracing::info!("Hy4.1 GPU graph disabled: {why}");
        };
        if desc.layers.is_empty() || desc.hc != 4 || desc.max_n_head == 0 {
            reject("unsupported layer count / hc / n_head");
            return None;
        }
        if desc.kv_lora == 0
            || desc.kv_lora > 1024
            || desc.qk_nope == 0
            || desc.qk_nope > 512
            || desc.kv_lora + desc.qk_rope > 1280
            || desc.v_dim == 0
            || !desc.qk_rope.is_multiple_of(2)
        {
            reject("unsupported MLA geometry");
            return None;
        }
        if !matches!(desc.gating_func, 2 | 4) {
            reject("unsupported expert_gating_func");
            return None;
        }
        let check_w = |w: &InkWRef, is_head: bool| -> bool {
            let Some(gw) = accel.weights.get(&w.name) else {
                if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                    eprintln!("[hy4] not resident: {}", w.name);
                }
                return false;
            };
            if !is_head && gw.chunks.len() != 1 {
                return false;
            }
            accel.pipelines.matvec_pipeline_for(gw.ty, w.n_in).is_some() && check_kquant_align(gw.ty, w.n_in)
        };
        let check_hc = |h: &Hy4HcDesc| -> bool {
            h.fn_w.n_in == 4 * n
                && check_w(&h.fn_w, false)
                && match h.kind {
                    Hy4HcKind::Sinkhorn24 => h.fn_w.n_out == 24 && h.hcw.len() == 27,
                    Hy4HcKind::IdentityPrePost => h.fn_w.n_out == 8 && h.hcw.len() == 10,
                    Hy4HcKind::ReadOnly => h.fn_w.n_out == 4 && h.hcw.len() == 5,
                }
        };
        if desc.lm_head.n_in != n || desc.lm_head.n_out != desc.vocab || !check_w(&desc.lm_head, true) {
            reject("LM head");
            return None;
        }
        if let Hy4HcHeadDesc::Mixer(h) = &desc.hc_head {
            if !check_hc(h) {
                reject("hc_head mixer");
                return None;
            }
        }
        let qh = desc.qk_nope + desc.qk_rope;
        let row = desc.kv_lora + desc.qk_rope;
        let mut max_ql = 1usize;
        let mut max_in_g = 1usize;
        let mut max_o_lora = 1usize;
        let mut max_oa = 1usize;
        let mut max_dense = 1usize;
        let mut max_exp_in = 1usize;
        let mut max_exp_out = 1usize;
        let mut max_ff = 1usize;
        let mut max_sff = 1usize;
        let mut has_swa = false;
        let mut has_yarn = false;

        for (il, l) in desc.layers.iter().enumerate() {
            has_swa |= l.is_swa;
            has_yarn |= l.is_yarn;
            let mut ok = l.attn_norm.len() == n
                && l.ffn_norm.len() == n
                && check_hc(&l.hc_attn)
                && check_hc(&l.hc_ffn)
                && l.sinks.len() == l.n_head
                && check_w(&l.wq_a, false)
                && l.q_a_norm.len() == l.wq_a.n_out
                && check_w(&l.wq_b, false)
                && check_w(&l.wkv, false)
                && l.kv_norm.len() == desc.kv_lora
                && l.k_b.len() == l.n_head * desc.kv_lora * desc.qk_nope
                && l.v_b.len() == l.n_head * desc.kv_lora * desc.v_dim
                && l.attn_gate.as_ref().is_none_or(|w| check_w(w, false));
            max_ql = max_ql.max(l.wq_a.n_out);
            match &l.attn_out {
                Hy4AttnOutDesc::Grouped { a, b } => {
                    let Some(gw) = accel.weights.get(&a.name) else {
                        reject(&format!("layer {il} attn_output_a not resident"));
                        return None;
                    };
                    ok &= gw.chunks.len() == 1
                        && a.group_bytes.is_multiple_of(4)
                        && accel.pipelines.matvec_pipeline_for(gw.ty, a.in_g).is_some()
                        && check_kquant_align(gw.ty, a.in_g)
                        && check_w(b, false);
                    max_in_g = max_in_g.max(a.in_g);
                    max_o_lora = max_o_lora.max(a.o_lora);
                    max_oa = max_oa.max(a.groups * a.o_lora);
                }
                Hy4AttnOutDesc::Direct(wo) => {
                    ok &= check_w(wo, false);
                }
            }
            if let Some(eng) = &l.engram {
                ok &= check_w(&eng.kv, false);
            }
            match &l.ffn {
                Hy4FfnDesc::Dense { gate, up, down } => {
                    ok &= [gate, up, down].iter().all(|w| check_w(w, false))
                        && gate.n_in == n
                        && up.n_in == n
                        && gate.n_out == up.n_out
                        && down.n_in == gate.n_out
                        && down.n_out == n;
                    max_dense = max_dense.max(gate.n_out);
                }
                Hy4FfnDesc::Moe {
                    router,
                    bias,
                    routed_down,
                    routed_norm,
                    routed_up,
                    gate,
                    up,
                    down,
                    exp_in,
                    exp_out,
                    n_ff,
                    shared,
                    ..
                } => {
                    ok &= check_w(router, false)
                        && router.n_in == n
                        && router.n_out == desc.n_experts
                        && bias.len() == desc.n_experts
                        && desc.n_used > 0
                        && desc.n_used <= desc.n_experts
                        && desc.n_experts <= 1024
                        && desc.groups <= 64
                        && routed_down.as_ref().is_none_or(|w| check_w(w, false))
                        && routed_norm.as_ref().is_none_or(|v| v.len() == *exp_in)
                        && routed_up.as_ref().is_none_or(|w| check_w(w, false));
                    for name in [gate, up, down] {
                        match accel.expert_banks.get(name) {
                            Some(b)
                                if b.chunks.len() == 1
                                    && b.n_vram_experts >= desc.n_experts
                                    && accel.pipelines.moe.mul_mat_id_pipeline_for(b.ty, b.n_in).is_some()
                                    && check_kquant_align(b.ty, b.n_in) => {}
                            _ => {
                                reject(&format!("layer {il} expert bank {name} not 100% resident"));
                                return None;
                            }
                        }
                    }
                    let (g, u, dn) = (&accel.expert_banks[gate], &accel.expert_banks[up], &accel.expert_banks[down]);
                    ok &= g.n_in == *exp_in
                        && u.n_in == *exp_in
                        && g.n_out == *n_ff
                        && u.n_out == *n_ff
                        && dn.n_in == *n_ff
                        && dn.n_out == *exp_out;
                    max_exp_in = max_exp_in.max(*exp_in);
                    max_exp_out = max_exp_out.max(*exp_out);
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
                reject(&format!("layer {il} checks failed"));
                return None;
            }
        }

        let lim = accel.max_single_buf as usize;
        let max_tokens = desc.max_context.max(1).min(lim / (row * 4).max(1)).min(1 << 20);
        if max_tokens < 64 || desc.vocab * 4 > lim {
            reject("KV or vocab buffer limit");
            return None;
        }
        let dims = Dims {
            n,
            qh,
            row,
            half: desc.qk_rope / 2,
            max_ql,
            max_in_g,
            max_o_lora,
            max_oa,
            max_dense,
            max_exp_in,
            max_exp_out,
            max_ff,
            max_sff,
            max_tokens,
            has_swa,
            has_yarn,
        };
        let top_k = desc.n_used.max(1);
        let per_tok = [
            4 * n * 4,
            desc.max_n_head * row * 4,
            top_k * max_exp_out * 4,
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
            .map(|l| LayerBufs {
                attn_norm: fb("hy4_anorm", &l.attn_norm),
                post_attn_norm: l.post_attn_norm.as_deref().map(|v| fb("hy4_pan", v)),
                hcw_attn: fb("hy4_hcw_a", &l.hc_attn.hcw),
                hcw_ffn: fb("hy4_hcw_f", &l.hc_ffn.hcw),
                sinks: fb("hy4_sinks", &l.sinks),
                q_a_norm: fb("hy4_qan", &l.q_a_norm),
                kv_norm: fb("hy4_kvn", &l.kv_norm),
                k_b: fb("hy4_kb", &l.k_b),
                v_b: fb("hy4_vb", &l.v_b),
                engram: l.engram.as_ref().map(|e| EngramBufs {
                    kv_b: e.kv_b.as_deref().map(|v| fb("hy4_ekvb", v)),
                    gate: fb("hy4_egate", &e.gate),
                    hc_scale: e.hc_scale.as_deref().map(|v| fb("hy4_ehcs", v)),
                    lookup_norm: e.lookup_norm.as_deref().map(|v| fb("hy4_elnorm", v)),
                    pre_gamma: e.pre_gamma.as_deref().map(|v| fb("hy4_epg", v)),
                }),
                ffn_norm: fb("hy4_fnorm", &l.ffn_norm),
                post_ffn_norm: l.post_ffn_norm.as_deref().map(|v| fb("hy4_pfn", v)),
                routed_norm: match &l.ffn {
                    Hy4FfnDesc::Moe { routed_norm, .. } => routed_norm.as_deref().map(|v| fb("hy4_rnorm", v)),
                    Hy4FfnDesc::Dense { .. } => None,
                },
                bias: match &l.ffn {
                    Hy4FfnDesc::Moe { bias, .. } => Some(fb("hy4_rbias", bias)),
                    Hy4FfnDesc::Dense { .. } => None,
                },
            })
            .collect();
        let head_buf = match &desc.hc_head {
            Hy4HcHeadDesc::Mixer(h) => HeadBuf::Mixer(fb("hy4_hcw_h", &h.hcw)),
            Hy4HcHeadDesc::ReadMix(v) => HeadBuf::ReadMix(fb("hy4_head_rmix", v)),
            Hy4HcHeadDesc::LastLayerMix => HeadBuf::LastLayerMix,
        };
        let out_norm = fb("hy4_out_norm", &desc.output_norm);
        let dummy = fb("hy4_dummy", &[0.0; 4]);
        let s = Scratch::allocate(device, &desc, &dims, 1, wave_cap);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hy4_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ((cp, sp), (cs, ss), (cy, sy)) = build_rope_set(&desc, 64);
        Some(Self {
            dims,
            base: Pipes::new(device),
            hp: Hy4Pipes::new(device),
            layers,
            head_buf,
            out_norm,
            dummy,
            s,
            params,
            seqs: HashMap::new(),
            chunk_cap,
            wave_cap,
            cos_plain: fb("hy4_cp", &cp),
            sin_plain: fb("hy4_sp", &sp),
            cos_swa: fb("hy4_cs", &cs),
            sin_swa: fb("hy4_ss", &ss),
            cos_yarn: fb("hy4_cy", &cy),
            sin_yarn: fb("hy4_sy", &sy),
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
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hy4_logits_row") });
        enc.copy_buffer_to_buffer(&self.s.logits, 0, &self.s.staging_logits, 0, (n * 4) as u64);
        accel.queue.submit(Some(enc.finish()));
        read_staging(&accel.device, &self.s.staging_logits, n)
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    pub(crate) fn truncate_seq(&mut self, seq: SeqId, new_len: usize) {
        if let Some(gs) = self.seqs.get_mut(&seq) {
            if new_len < gs.len {
                gs.len = new_len;
            }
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
        check_buf_limit(new_m * d.n_used.max(1) * dm.max_exp_out * 4, lim, "MoE down")?;
        self.s = Scratch::allocate(&accel.device, &self.desc, &self.dims, new_m, self.wave_cap);
        Ok(())
    }

    fn ensure_seq(&mut self, accel: &WgpuAccel, seq: SeqId, need: usize) -> Result<()> {
        if need > self.dims.max_tokens {
            bail!("context {need} exceeds the GPU KV buffer limit ({} tokens)", self.dims.max_tokens);
        }
        let device = &accel.device;
        let dm = &self.dims;
        let mk_zero = |label: &str, floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        if !self.seqs.contains_key(&seq) {
            let cap = need.next_power_of_two().max(64).min(dm.max_tokens.max(need));
            let kv = (0..self.desc.layers.len()).map(|_| mk_zero("hy4_kv", cap * dm.row)).collect();
            self.seqs.insert(seq, GpuSeq { kv, cap, len: 0 });
        }
        let entry = self.seqs.get_mut(&seq).unwrap();
        if entry.cap < need {
            let new_cap = need.next_power_of_two().max(64).min(dm.max_tokens.max(need));
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hy4_kv_grow") });
            let mut new_kv = Vec::with_capacity(self.desc.layers.len());
            for old in &entry.kv {
                let nb = mk_zero("hy4_kv", new_cap * dm.row);
                if entry.len > 0 {
                    enc.copy_buffer_to_buffer(old, 0, &nb, 0, (entry.len * dm.row * 4) as u64);
                }
                new_kv.push(nb);
            }
            if entry.len > 0 {
                crate::profile::submit(&accel.queue, enc.finish());
            }
            entry.kv = new_kv;
            entry.cap = new_cap;
        }
        if dm.half > 0 && self.rope_cap < entry.cap {
            let ((cp, sp), (cs, ss), (cy, sy)) = build_rope_set(&self.desc, entry.cap);
            self.cos_plain = f32_buf(device, "hy4_cp", &cp);
            self.sin_plain = f32_buf(device, "hy4_sp", &sp);
            if dm.has_swa {
                self.cos_swa = f32_buf(device, "hy4_cs", &cs);
                self.sin_swa = f32_buf(device, "hy4_ss", &ss);
            }
            if dm.has_yarn {
                self.cos_yarn = f32_buf(device, "hy4_cy", &cy);
                self.sin_yarn = f32_buf(device, "hy4_sy", &sy);
            }
            self.rope_cap = entry.cap;
        }
        Ok(())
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
        let (emb, eng_emb, eng_valid) = inner.hy4_prepare(seq, tokens, start_pos, overrides)?;
        self.ensure_scratch(accel, n)?;
        self.ensure_seq(accel, seq, start_pos + n)?;
        let queue = &accel.queue;
        let device = &accel.device;
        {
            let gs = self.seqs.get(&seq).unwrap();
            if gs.len != start_pos {
                bail!("Hy4.1 GPU state is at {} but the batch starts at {start_pos} (missing truncate_seq)", gs.len);
            }
        }
        queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
        for (e, rows) in eng_emb.iter().enumerate() {
            queue.write_buffer(&self.s.eng_emb[e], 0, bytemuck::cast_slice(rows));
        }
        if !eng_valid.is_empty() {
            queue.write_buffer(&self.s.eng_valid, 0, bytemuck::cast_slice(&eng_valid));
        }
        drop(book);

        let vocab = self.desc.vocab;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hy4_forward") });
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
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hy4_sample"), timestamp_writes: None })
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
                srx.recv().context("wgpu sample channel closed")?.context("mapping hy4 sample out")?;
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
        let hp = &self.hp;
        for (p, n) in [
            (&hp.expand.pipe, "hy4/expand"),
            (&hp.rms.pipe, "hy4/rms"),
            (&hp.hc_split.pipe, "hy4/hc_split"),
            (&hp.hc_id.pipe, "hy4/hc_id"),
            (&hp.hc_read.pipe, "hy4/hc_read"),
            (&hp.pre_norm.pipe, "hy4/pre_norm"),
            (&hp.hc_post.pipe, "hy4/hc_post"),
            (&hp.engram_norm_rows.pipe, "hy4/engram_norm_rows"),
            (&hp.engram_apply_hy4.pipe, "hy4/engram_apply"),
            (&hp.engram_apply_ds.pipe, "hy4/engram_ds"),
            (&hp.swiglu_clamp.pipe, "hy4/swiglu_clamp"),
            (&hp.mla_kv.pipe, "hy4/mla_kv"),
            (&hp.mla_q.pipe, "hy4/mla_q"),
            (&hp.mla_attn_sinks.pipe, "hy4/mla_attn_sinks"),
            (&hp.mla_vb.pipe, "hy4/mla_vb"),
            (&hp.sigmoid_mul.pipe, "hy4/sigmoid_mul"),
            (&hp.group_slice.pipe, "hy4/group_slice"),
            (&hp.group_scatter.pipe, "hy4/group_scatter"),
            (&hp.route.pipe, "hy4/route"),
            (&hp.group_jobs.pipe, "hy4/group_jobs"),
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
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hy4_graph"), timestamp_writes: None })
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
            let fresh =
                accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hy4_idle") });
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
    d: &'a Hy4GpuDecoder,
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
        self.k(&self.d.hp.rms, &[x, w.unwrap_or(&self.d.dummy), out], &prm, (rows as u32, 1, 1))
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

    fn sigmoid_mul_inplace(&mut self, x: &wgpu::Buffer, g: &wgpu::Buffer, len: usize) -> Result<()> {
        let eg = self.r.elem_groups(len);
        let prm = [len as u32, eg.0, 0, 0];
        self.k(&self.d.hp.sigmoid_mul, &[x, g], &prm, (eg.0, eg.1, 1))
    }

    fn swiglu(&mut self, g: &wgpu::Buffer, u: &wgpu::Buffer, out: &wgpu::Buffer, len: usize, clamp: f32) -> Result<()> {
        let eg = self.r.elem_groups(len);
        if clamp > 0.0 {
            let prm = [len as u32, eg.0, clamp.to_bits(), 0];
            self.k(&self.d.hp.swiglu_clamp, &[g, u, out], &prm, (eg.0, eg.1, 1))
        } else {
            let pl = &self.accel.pipelines;
            let prm = ElemParams { len: len as u32, wg_x: eg.0, _p1: 0, _p2: 0 };
            self.r.dispatch(&pl.silu_mul, &pl.layout_ro_ro_rw, &[g, u, out], bytemuck::bytes_of(&prm), (eg.0, eg.1, 1))
        }
    }

    fn hc_mix(&mut self, hc: &Hy4HcDesc, hcw: &wgpu::Buffer, mix: &wgpu::Buffer) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let (n, m) = (d.dims.n, self.m);
        self.rms(&s.res, None, &s.xnf, m, 4 * n)?;
        self.matmul(&hc.fn_w, &s.xnf, &s.mm, m)?;
        match hc.kind {
            Hy4HcKind::Sinkhorn24 => {
                let prm = [m as u32, d.desc.sinkhorn as u32, d.desc.hc_eps.to_bits(), 0];
                self.k(&d.hp.hc_split, &[&s.mm, hcw, mix], &prm, ((m as u32).div_ceil(64), 1, 1))
            }
            Hy4HcKind::IdentityPrePost => {
                let prm = [m as u32, d.desc.hc_eps.to_bits(), d.desc.hc_magnitude.to_bits(), 0];
                self.k(&d.hp.hc_id, &[&s.mm, hcw, mix], &prm, ((m as u32).div_ceil(64), 1, 1))
            }
            Hy4HcKind::ReadOnly => {
                let prm = [m as u32, d.desc.hc_eps.to_bits(), 0, 0];
                self.k(&d.hp.hc_read, &[&s.mm, hcw, mix], &prm, ((m as u32).div_ceil(64), 1, 1))
            }
        }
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
        self.k(&d.hp.pre_norm, &[&d.s.res, mix, w, out], &prm, (rows as u32, 1, 1))
    }

    fn hc_post(&mut self, x: &wgpu::Buffer, mix: &wgpu::Buffer) -> Result<()> {
        let d = self.d;
        let (n, m) = (d.dims.n, self.m);
        let g = self.r.elem_groups(m * n);
        let prm = [m as u32, n as u32, g.0, 0];
        self.k(&d.hp.hc_post, &[x, mix, &d.s.res], &prm, (g.0, g.1, 1))
    }

    fn matmul(&mut self, w: &InkWRef, x: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize) -> Result<()> {
        self.matmul_w_off(&w.name, w.n_in, w.n_out, 0, x, out, rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_w_off(
        &mut self,
        name: &str,
        n_in: usize,
        n_out: usize,
        extra_w_off: u32,
        x: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rows: usize,
    ) -> Result<()> {
        let pl = &self.accel.pipelines;
        let max_wg = self.r.max_wg;
        let gw = self.accel.weights.get(name).context("resident weight missing")?;
        let w_off = gw.chunks[0].buf.w_off() + extra_w_off;
        if rows >= crate::shaders::GEMM_MIN_ROWS {
            if let Some(gemm) = pl.gemm_pipeline_for(gw.ty, n_in, n_out, rows) {
                let n_tiles = (n_out as u32).div_ceil(pl.gemm_bn_for(gw.ty, n_out, rows));
                let (gx, gy) = crate::shaders::tiled_workgroups(n_tiles, max_wg);
                let gz = (rows as u32).div_ceil(pl.gemm_bm_for(gw.ty, n_out, rows));
                let prm =
                    MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: rows as u32, out_tile_x: gx, w_off };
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
        let prm = MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: rows as u32, out_tile_x: gx, w_off };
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

    fn engram(&mut self, il: usize, lb: &LayerBufs, tok_off: usize, from_row: bool) -> Result<()> {
        let d = self.d;
        let desc = &d.desc;
        let s = &d.s;
        let Some(ec) = &desc.layers[il].engram else { return Ok(()) };
        let Some(eb) = &lb.engram else { return Ok(()) };
        let m = self.m;
        let n = d.dims.n;
        let (nc, hd) = (desc.engram_n_cols, desc.engram_head_dim);
        let src_emb = &s.eng_emb[ec.module_idx];
        // For per-token wave decode (`from_row == true`), copy the single row's Engram embedding
        // and pass `row_off = tok_off` so `valid[row_off + row]` selects the matching token flag.
        let (emb_use, row_off) = if from_row && tok_off > 0 {
            self.copy(src_emb, &s.grp_in, nc * hd, tok_off * nc * hd, 0)?;
            (&s.grp_in, tok_off as u32)
        } else {
            (src_emb, 0u32)
        };
        if ec.is_hy4_layout {
            let eps = HY_V4_FLASH_ENGRAM_EPS.to_bits();
            let lnorm = eb.lookup_norm.as_ref().context("missing engram lookup_norm")?;
            let kv_b = eb.kv_b.as_ref().context("missing engram kv_b")?;
            let hc_scale = eb.hc_scale.as_ref().context("missing engram hc_scale")?;
            let pre_gamma = eb.pre_gamma.as_ref().context("missing engram pre_gamma")?;
            let prm = [hd as u32, nc as u32, eps, row_off];
            self.k(&d.hp.engram_norm_rows, &[lnorm, &s.eng_valid, emb_use], &prm, ((m * nc) as u32, 1, 1))?;
            self.matmul(&ec.kv, emb_use, &s.eng_kv, m)?;
            let prm = [n as u32, 4, eps, row_off];
            self.k(
                &d.hp.engram_apply_hy4,
                &[&s.eng_kv, kv_b, &eb.gate, hc_scale, pre_gamma, &s.eng_valid, &s.res],
                &prm,
                (m as u32, 4, 1),
            )?;
        } else {
            self.matmul(&ec.kv, emb_use, &s.eng_kv, m)?;
            let prm = [n as u32, 4, desc.eps.to_bits(), 0];
            self.k(&d.hp.engram_apply_ds, &[&s.eng_kv, &eb.gate, &s.res], &prm, ((m * 4) as u32, 1, 1))?;
        }
        Ok(())
    }

    fn attn(&mut self, gs: &GpuSeq, il: usize, lb: &LayerBufs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let desc = &d.desc;
        let l = &desc.layers[il];
        let m = self.m;
        let kv = &gs.kv[il];
        let (nh, nope, rope, lat, vh) = (l.n_head, desc.qk_nope, desc.qk_rope, desc.kv_lora, desc.v_dim);
        let (cos, sin) = if l.is_yarn {
            (&d.cos_yarn, &d.sin_yarn)
        } else if l.is_swa {
            (&d.cos_swa, &d.sin_swa)
        } else {
            (&d.cos_plain, &d.sin_plain)
        };
        self.matmul(&l.wq_a, &s.xn, &s.ql, m)?;
        self.rms_packed(&s.ql, &lb.q_a_norm, &s.qln, m, l.wq_a.n_out)?;
        self.matmul(&l.wq_b, &s.qln, &s.qfull, m)?;
        self.matmul(&l.wkv, &s.xn, &s.kva, m)?;

        // `neox = 0u` rotates interleaved pairs `(2i, 2i+1)` directly; dot-product identical to
        // `interleaved_to_neox` + NeoX half-split `(i, i + half)`.
        let prm = [lat as u32, rope as u32, dm.row as u32, self.pos0 as u32, desc.eps.to_bits(), dm.half as u32, 0, 0];
        self.k(&d.hp.mla_kv, &[&s.kva, &lb.kv_norm, cos, sin, kv], &prm, (m as u32, 1, 1))?;
        let prm = [nh as u32, nope as u32, rope as u32, lat as u32, self.pos0 as u32, dm.half as u32, 0, 0];
        self.k(&d.hp.mla_q, &[&s.qfull, &lb.k_b, cos, sin, &s.qabs], &prm, ((m * nh) as u32, 1, 1))?;
        let scale = (1.0 / (dm.qh as f32).sqrt()).to_bits();
        let prm = [nh as u32, lat as u32, rope as u32, self.pos0 as u32, scale, l.window as u32, 0, 0];
        self.k(&d.hp.mla_attn_sinks, &[&s.qabs, kv, &lb.sinks, &s.olat], &prm, ((m * nh) as u32, 1, 1))?;
        // Per-element `attn_gate` applied below via `sigmoid_mul_inplace`; keep `mla_vb` ungated (`no_gate = 1u`).
        let prm = [nh as u32, lat as u32, vh as u32, 1];
        self.k(&d.hp.mla_vb, &[&s.olat, &lb.v_b, &d.dummy, &s.ap], &prm, ((m * nh) as u32, 1, 1))?;
        if let Some(ag) = &l.attn_gate {
            self.matmul(ag, &s.xn, &s.agate, m)?;
            self.sigmoid_mul_inplace(&s.ap, &s.agate, m * nh * vh)?;
        }
        match &l.attn_out {
            Hy4AttnOutDesc::Grouped { a: Hy4GroupedOutADesc { name, in_g, o_lora, groups, group_bytes }, b } => {
                for gi in 0..*groups {
                    let g = self.r.elem_groups(m * *in_g);
                    let prm = [m as u32, *groups as u32, *in_g as u32, gi as u32, g.0, 0, 0, 0];
                    self.k(&d.hp.group_slice, &[&s.ap, &s.grp_in], &prm, (g.0, g.1, 1))?;
                    let extra_w_off = ((gi * *group_bytes) / 4) as u32;
                    self.matmul_w_off(name, *in_g, *o_lora, extra_w_off, &s.grp_in, &s.grp_y, m)?;
                    let g2 = self.r.elem_groups(m * *o_lora);
                    let prm2 = [m as u32, *groups as u32, *o_lora as u32, gi as u32, g2.0, 0, 0, 0];
                    self.k(&d.hp.group_scatter, &[&s.grp_y, &s.grp_oa], &prm2, (g2.0, g2.1, 1))?;
                }
                self.matmul(b, &s.grp_oa, &s.blk, m)?;
            }
            Hy4AttnOutDesc::Direct(wo) => {
                self.matmul(wo, &s.ap, &s.blk, m)?;
            }
        }
        if let Some(pan) = &lb.post_attn_norm {
            self.rms_packed(&s.blk, pan, &s.cur, m, dm.n)?;
            self.copy(&s.cur, &s.blk, m * dm.n, 0, 0)?;
        }
        Ok(())
    }

    fn moe(&mut self, il: usize, lb: &LayerBufs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let l = &desc.layers[il];
        let Hy4FfnDesc::Moe {
            router,
            has_bias,
            routed_down,
            routed_up,
            gate: gname,
            up: uname,
            down: dname,
            exp_in,
            exp_out,
            n_ff,
            shared,
            ..
        } = &l.ffn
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
            &d.hp.route,
            &[&s.moe_logits, bias, &s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.moe_hist],
            &rprm,
            (m as u32, 1, 1),
        )?;

        // Optional LatentMoE down-projection + RMS norm (`hidden -> exp_in`).
        let exp_x = if let Some(rd) = routed_down {
            self.matmul(rd, &s.xn, &s.moe_in, m)?;
            if let Some(rn) = &lb.routed_norm {
                self.rms_packed(&s.moe_in, rn, &s.cur, m, *exp_in)?;
                &s.cur
            } else {
                &s.moe_in
            }
        } else {
            &s.xn
        };

        let gate = &self.accel.expert_banks[gname];
        let up = &self.accel.expert_banks[uname];
        let down = &self.accel.expert_banks[dname];
        let (gx_gu, gy_gu) = pl.moe.mul_mat_id_groups_for(gate.ty, gate.n_out, gate.n_in, self.r.max_wg);
        let (gx_u, gy_u) = pl.moe.mul_mat_id_groups_for(up.ty, up.n_out, up.n_in, self.r.max_wg);
        let (gx_dn, gy_dn) = pl.moe.mul_mat_id_groups_for(down.ty, down.n_out, down.n_in, self.r.max_wg);
        let grouped = m > 1
            && n_slots as u32 <= self.r.max_wg
            && (gx_gu, gy_gu) == (gx_u, gy_u)
            && std::env::var_os("TLLM_WGPU_NO_MOE_GROUPING").is_none();
        if grouped {
            let prm = [n_slots as u32, top_k as u32, desc.n_experts as u32, gx_gu, gy_gu, gx_dn, gy_dn, 0u32];
            self.k(&d.hp.group_jobs, &[&s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.moe_args], &prm, (1, 1, 1))?;
        }

        self.mul_mat_id(gate, exp_x, &s.moe_jobs, &s.moe_g, n_slots, grouped.then_some(0))?;
        self.mul_mat_id(up, exp_x, &s.moe_jobs, &s.moe_u, n_slots, grouped.then_some(0))?;
        // PR #32517: `swiglu_clamp_exp` applies to routed experts only.
        self.swiglu(&s.moe_g, &s.moe_u, &s.moe_mid, n_slots * *n_ff, l.clamp_exp)?;
        self.mul_mat_id(down, &s.moe_mid, &s.moe_jobs_dn, &s.moe_fd, n_slots, grouped.then_some(16))?;

        let comb_dst = if routed_up.is_some() { &s.moe_lat_out } else { &s.moe_out };
        let g = self.r.elem_groups(m * *exp_out);
        let cprm = MoeCombineParams { n_tokens: m as u32, hidden: *exp_out as u32, top_k: top_k as u32, wg_x: g.0 };
        self.r.dispatch(
            &pl.moe.combine,
            &pl.layout_ro_ro_rw,
            &[&s.moe_fd, &s.moe_route, comb_dst],
            bytemuck::bytes_of(&cprm),
            (g.0, g.1, 1),
        )?;

        if let Some(ru) = routed_up {
            self.matmul(ru, &s.moe_lat_out, &s.moe_out, m)?;
        }

        if let Some((sg, su, sd)) = shared {
            self.matmul(sg, &s.xn, &s.sh_g, m)?;
            self.matmul(su, &s.xn, &s.sh_u, m)?;
            // PR #32517: shared expert is unclamped.
            self.swiglu(&s.sh_g, &s.sh_u, &s.sh_mid, m * sg.n_out, 0.0)?;
            self.matmul(sd, &s.sh_mid, &s.sh_out, m)?;
            self.add(&s.moe_out, &s.sh_out, m * n)?;
        }
        if let Some(pfn) = &lb.post_ffn_norm {
            self.rms_packed(&s.moe_out, pfn, &s.cur, m, n)?;
            self.copy(&s.cur, &s.moe_out, m * n, 0, 0)?;
        }
        Ok(())
    }

    fn run(&mut self, gs: &GpuSeq, a: &GraphArgs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let dm = &d.dims;
        let (n, m) = (dm.n, self.m);
        if m as u32 > self.r.max_wg || desc.max_n_head as u32 > self.r.max_wg {
            bail!("batch or head count exceeds workgroup limit");
        }
        let emb_off = if a.from_row { a.tok_off * n } else { 0 };
        if emb_off == 0 {
            let g = self.r.elem_groups(m * 4 * n);
            let prm = [m as u32, n as u32, 4, g.0];
            self.k(&d.hp.expand, &[&s.emb, &s.res], &prm, (g.0, g.1, 1))?;
        } else {
            self.copy(&s.emb, &s.xn, n, emb_off, 0)?;
            let g = self.r.elem_groups(m * 4 * n);
            let prm = [m as u32, n as u32, 4, g.0];
            self.k(&d.hp.expand, &[&s.xn, &s.res], &prm, (g.0, g.1, 1))?;
        }
        for (il, l) in desc.layers.iter().enumerate() {
            let lb = &d.layers[il];
            if l.engram.is_some() {
                self.engram(il, lb, a.tok_off, a.from_row)?;
            }
            self.hc_mix(&l.hc_attn, &lb.hcw_attn, &s.mix_attn)?;
            self.pre_norm(&s.mix_attn, &lb.attn_norm, &s.xn, 0, m)?;
            self.attn(gs, il, lb)?;
            self.hc_post(&s.blk, &s.mix_attn)?;

            self.hc_mix(&l.hc_ffn, &lb.hcw_ffn, &s.mix_ffn)?;
            self.pre_norm(&s.mix_ffn, &lb.ffn_norm, &s.xn, 0, m)?;
            match &l.ffn {
                Hy4FfnDesc::Dense { gate, up, down } => {
                    self.matmul(gate, &s.xn, &s.dg, m)?;
                    self.matmul(up, &s.xn, &s.du, m)?;
                    // PR #32517: dense FFN is unclamped.
                    self.swiglu(&s.dg, &s.du, &s.dmid, m * gate.n_out, 0.0)?;
                    self.matmul(down, &s.dmid, &s.cur, m)?;
                    if let Some(pfn) = &lb.post_ffn_norm {
                        self.rms_packed(&s.cur, pfn, &s.blk, m, n)?;
                        self.hc_post(&s.blk, &s.mix_ffn)?;
                    } else {
                        self.hc_post(&s.cur, &s.mix_ffn)?;
                    }
                }
                Hy4FfnDesc::Moe { .. } => {
                    self.moe(il, lb)?;
                    self.hc_post(&s.moe_out, &s.mix_ffn)?;
                }
            }
        }
        if let Some(row) = a.logits_row {
            match (&desc.hc_head, &d.head_buf) {
                (Hy4HcHeadDesc::Mixer(h), HeadBuf::Mixer(hcw)) => {
                    self.hc_mix(h, hcw, &s.mix_head)?;
                    self.pre_norm(&s.mix_head, &d.out_norm, &s.xf, m - 1, 1)?;
                }
                (Hy4HcHeadDesc::ReadMix(_), HeadBuf::ReadMix(tbl)) => {
                    self.pre_norm(tbl, &d.out_norm, &s.xf, 0, 1)?;
                }
                _ => {
                    self.pre_norm(&s.mix_ffn, &d.out_norm, &s.xf, m - 1, 1)?;
                }
            }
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
    use crate::cpu::hy4_test::build_synthetic_hy4_gguf;
    use crate::cpu::TieredBudget;
    use tllm_core::engine::{Backend, ForwardItem};

    #[test]
    fn hy4_all_wgsl_modules_validate_with_naga() {
        let route = ling_route_wgsl();
        let modules = [
            ("Q4_EXPAND_WGSL", Q4_EXPAND_WGSL),
            ("DS_RMS_WGSL", DS_RMS_WGSL),
            ("DS_HC_SPLIT_WGSL", DS_HC_SPLIT_WGSL),
            ("DS_PRE_NORM_WGSL", DS_PRE_NORM_WGSL),
            ("DS_HC_POST_WGSL", DS_HC_POST_WGSL),
            ("DS_SWIGLU_WGSL", DS_SWIGLU_WGSL),
            ("DS_ENGRAM_WGSL", DS_ENGRAM_WGSL),
            ("HY4_HC_ID_WGSL", HY4_HC_ID_WGSL),
            ("HY4_HC_READ_WGSL", HY4_HC_READ_WGSL),
            ("HY4_ENGRAM_NORM_ROWS_WGSL", HY4_ENGRAM_NORM_ROWS_WGSL),
            ("HY4_ENGRAM_APPLY_WGSL", HY4_ENGRAM_APPLY_WGSL),
            ("HY4_MLA_ATTN_SINKS_WGSL", HY4_MLA_ATTN_SINKS_WGSL),
            ("HY4_GROUP_SLICE_WGSL", HY4_GROUP_SLICE_WGSL),
            ("HY4_GROUP_SCATTER_WGSL", HY4_GROUP_SCATTER_WGSL),
            ("LING_MLA_KV_WGSL", LING_MLA_KV_WGSL),
            ("LING_MLA_Q_WGSL", LING_MLA_Q_WGSL),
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
    }

    #[test]
    fn hy4_gpu_matches_cpu_when_adapter_present() {
        let Some(adapter) = crate::device::select_best_adapter(&crate::device::probe_adapters(), None) else {
            eprintln!("no GPU adapter; skipping Hy4.1 GPU-vs-CPU parity test");
            return;
        };
        for (tag, ext_ple, latent, gate, grouped, post_n, gf) in
            [("full-sp", true, true, true, true, true, 4u32), ("emb-sig", false, false, false, false, false, 2u32)]
        {
            let path = build_synthetic_hy4_gguf(tag, ext_ple, latent, gate, grouped, post_n, gf);
            let mut cpu = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
            let budget = TieredBudget { vram_bytes: 256 << 20, ram_bytes: 256 << 20, allow_mmap_stream: true };
            let mut gpu = WgpuBackend::load(&path, budget, Some(adapter)).unwrap();
            assert!(gpu.hy4_decode_active(), "expected Hy4.1 GPU graph active for {tag}");

            let prefill = ForwardItem {
                seq: 1,
                tokens: vec![1, 3, 5, 7],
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
                tokens: vec![9],
                start_pos: 4,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            };
            let c2 = cpu.forward(std::slice::from_ref(&dec)).unwrap();
            let g2 = gpu.forward(&[dec]).unwrap();
            let diff2 = c2[0].iter().zip(&g2[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff2 < 1e-2, "{tag} decode max abs diff {diff2}");

            std::fs::remove_dir_all(path.parent().unwrap()).ok();
        }
    }
}
