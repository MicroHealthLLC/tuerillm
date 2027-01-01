//! GPU-resident single-command-buffer forward pass for MiniMax-M3.1-Flash (`minimax-m3`).
//!
//! Phase 1 (100% resident on M2 Ultra 192 GB UMA):
//! - Dense causal GQA (`head_count` / per-layer `head_count_kv`, `head_dim`) with optional
//!   per-head QK-norm (`attn_{q,k}_norm.weight`) and partial RoPE (NEOX by default).
//!   Exact for `seq_len <= idx_top_k` (typically 2048).
//!   Phase 2 TODO: sparse indexer scoring & top-k selection for `seq_len > idx_top_k`.
//! - Leading dense FFN layers using `MM_SWIGLU_OAI_WGSL`.
//! - MoE layers with `MOE_ROUTE_WGSL` (softmax or sigmoid, optional score-space bias,
//!   normalization & scaling), two `mul_mat_id` calls (`gate`, `up`) followed by
//!   `MM_SWIGLU_OAI_WGSL` (supports mixed-quant `IQ1_M`/`IQ2_XXS`/`IQ3_XXS` and exact SwiGLU-OAI
//!   alpha / +1 up bias, so `FusedPipes::glu_moe` is intentionally not used), `mul_mat_id` (`down`),
//!   weighted combine, and optional shared expert using `MM_SWIGLU_OAI_WGSL`.
//! - Output RMSNorm, LM head (supports chunked rows), and optional GPU sampling.
//!
//! The GPU copy of the KV cache is **authoritative** (no per-step readback).

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;

use crate::backend::WgpuAccel;
use crate::cpu::{CpuGgufBackend, InkWRef, MmDesc, MmFfnDesc};
use crate::gpu_decode::{
    check_kquant_align, f32_buf, scratch_buf, staging_buf, CopyParams, Pipes, Rec, PARAM_SLOT, PARAM_SLOTS,
};
use crate::gpu_inkling::INK_GROUP_JOBS_WGSL;
use crate::gpu_minimax_m3_shaders::*;
use crate::gpu_sample::{GpuSampler, SampleReq};
use crate::moe_shaders::{
    MoeCombineParams, MoePackJobsParams, MoeRouteParams, MulMatIdParams, MOE_JOB_STRIDE, MOE_ROUTE_WGSL,
};
use crate::shaders::{tiled_workgroups, ElemParams, MatvecParams, RmsNormParams};

macro_rules! mmdbg {
    ($($t:tt)*) => {{
        if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
            eprintln!("[minimax-m3] {}", stringify!($($t)*));
        }
        tracing::info!($($t)*);
    }};
}

/// Verify tokens per submission (the parameter ring bounds it further).
const MAX_WAVE_TOKENS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SwigluOaiParams {
    len: u32,
    wg_x: u32,
    alpha: f32,
    limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopePartialParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    pos0: u32,
    neox: u32,
    wg_x: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvAppendParams {
    len: u32,
    dst_off: u32,
    wg_x: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GqaAttnParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    pos0: u32,
    scale: f32,
    n_tokens: u32,
    _p0: u32,
    _p1: u32,
}

struct MmPipes {
    swiglu_oai: wgpu::ComputePipeline,
    rope_partial: wgpu::ComputePipeline,
    kv_append: wgpu::ComputePipeline,
    gqa_attn: wgpu::ComputePipeline,
    route: wgpu::ComputePipeline,
    group_jobs: wgpu::ComputePipeline,
    l_swiglu_oai: wgpu::BindGroupLayout,
    l_rope_partial: wgpu::BindGroupLayout,
    l_kv_append: wgpu::BindGroupLayout,
    l_gqa_attn: wgpu::BindGroupLayout,
    l_route: wgpu::BindGroupLayout,
    l_group_jobs: wgpu::BindGroupLayout,
}

impl MmPipes {
    fn new(device: &wgpu::Device) -> Self {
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
        let l_swiglu_oai = layout("mm-swiglu-oai", &[t, t, f]);
        let l_rope_partial = layout("mm-rope-partial", &[f, t, t]);
        let l_kv_append = layout("mm-kv-append", &[t, f]);
        let l_gqa_attn = layout("mm-gqa-attn", &[t, t, t, f]);
        let l_route = layout("mm-route", &[t, t, f]);
        let l_group_jobs = layout("mm-group-jobs", &[t, f, f, f]);
        Self {
            swiglu_oai: make("mm-swiglu-oai", MM_SWIGLU_OAI_WGSL, &l_swiglu_oai),
            rope_partial: make("mm-rope-partial", MM_ROPE_PARTIAL_WGSL, &l_rope_partial),
            kv_append: make("mm-kv-append", MM_KV_APPEND_WGSL, &l_kv_append),
            gqa_attn: make("mm-gqa-attn", MM_GQA_ATTN_WGSL, &l_gqa_attn),
            route: make("mm-route", MOE_ROUTE_WGSL, &l_route),
            group_jobs: make("mm-group-jobs", INK_GROUP_JOBS_WGSL, &l_group_jobs),
            l_swiglu_oai,
            l_rope_partial,
            l_kv_append,
            l_gqa_attn,
            l_route,
            l_group_jobs,
        }
    }
}

struct LayerBufs {
    attn_norm: wgpu::Buffer,
    ffn_norm: wgpu::Buffer,
    q_norm: Option<wgpu::Buffer>,
    k_norm: Option<wgpu::Buffer>,
    bias: Option<wgpu::Buffer>,
}

struct GpuSeq {
    k: Vec<wgpu::Buffer>,
    v: Vec<wgpu::Buffer>,
    cap: usize,
    len: usize,
}

struct Scratch {
    m_cap: usize,
    emb: wgpu::Buffer,
    emb1: wgpu::Buffer,
    x: wgpu::Buffer,
    xn: wgpu::Buffer,
    blk: wgpu::Buffer,
    q_raw: wgpu::Buffer,
    q: wgpu::Buffer,
    k_raw: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    dg: wgpu::Buffer,
    du: wgpu::Buffer,
    dmid: wgpu::Buffer,
    moe_logits: wgpu::Buffer,
    moe_route: wgpu::Buffer,
    moe_jobs: wgpu::Buffer,
    moe_jobs_dn: wgpu::Buffer,
    moe_args: wgpu::Buffer,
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

struct Dims {
    n: usize,
    q_dim: usize,
    max_kv_dim: usize,
    max_dense: usize,
    max_ff: usize,
    max_sff: usize,
    half: usize,
    max_tokens: usize,
}

pub(crate) struct MiniMaxM3GpuDecoder {
    desc: MmDesc,
    dims: Dims,
    base: Pipes,
    mp: MmPipes,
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
        bail!("MiniMax-M3 GPU scratch {what} ({bytes} B) exceeds the adapter's max buffer ({limit} B)");
    }
    Ok(())
}

impl Scratch {
    fn allocate(device: &wgpu::Device, d: &MmDesc, dm: &Dims, m: usize, wave_cap: usize) -> Self {
        let n = dm.n;
        let b = |label: &str, floats: usize| rd_buf(device, label, floats);
        let top_k = d.top_k.max(1);
        Self {
            m_cap: m,
            emb: b("mm3_emb", m * n),
            emb1: b("mm3_emb1", n),
            x: b("mm3_x", m * n),
            xn: b("mm3_xn", m * n),
            blk: b("mm3_blk", m * n),
            q_raw: b("mm3_q_raw", m * dm.q_dim),
            q: b("mm3_q", m * dm.q_dim),
            k_raw: b("mm3_k_raw", m * dm.max_kv_dim),
            k: b("mm3_k", m * dm.max_kv_dim),
            v: b("mm3_v", m * dm.max_kv_dim),
            attn_out: b("mm3_attn_out", m * dm.q_dim),
            dg: b("mm3_dg", m * dm.max_dense),
            du: b("mm3_du", m * dm.max_dense),
            dmid: b("mm3_dmid", m * dm.max_dense),
            moe_logits: b("mm3_moe_logits", m * d.n_experts),
            moe_route: b("mm3_moe_route", m * top_k * 2),
            moe_jobs: b("mm3_moe_jobs", m * top_k * MOE_JOB_STRIDE),
            moe_jobs_dn: b("mm3_moe_jobs_dn", m * top_k * MOE_JOB_STRIDE),
            moe_args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mm3_moe_args"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            moe_g: b("mm3_moe_g", m * top_k * dm.max_ff),
            moe_u: b("mm3_moe_u", m * top_k * dm.max_ff),
            moe_mid: b("mm3_moe_mid", m * top_k * dm.max_ff),
            moe_fd: b("mm3_moe_fd", m * top_k * n),
            moe_out: b("mm3_moe_out", m * n),
            sh_g: b("mm3_sh_g", m * dm.max_sff),
            sh_u: b("mm3_sh_u", m * dm.max_sff),
            sh_mid: b("mm3_sh_mid", m * dm.max_sff),
            sh_out: b("mm3_sh_out", m * n),
            logits_one: b("mm3_logits_one", d.vocab),
            logits: b("mm3_logits", wave_cap * d.vocab),
            staging_logits: staging_buf(device, "mm3_staging_logits", wave_cap * d.vocab),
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
    rx.recv().context("wgpu map channel closed")?.context("mapping minimax-m3 logits readback")?;
    let v: Vec<f32> = bytemuck::cast_slice(&buf.slice(..(floats * 4) as u64).get_mapped_range()).to_vec();
    buf.unmap();
    Ok(v)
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

impl MiniMaxM3GpuDecoder {
    /// Build the 100% GPU-resident graph when every required weight and expert bank lives in VRAM
    /// (single-chunk dense weights, optionally chunked LM head, full single-chunk expert banks).
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some()
            || std::env::var_os("TLLM_WGPU_NO_MINIMAX_M3_GRAPH").is_some()
        {
            return None;
        }
        let desc = inner.minimax_m3_desc()?;
        let device = &accel.device;
        let n = desc.hidden;
        let reject = |why: &str| {
            if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                eprintln!("[minimax-m3] disabled: {why}");
            }
            tracing::info!("MiniMax-M3 GPU graph disabled: {why}");
        };
        let (nh, hd) = (desc.n_heads, desc.head_dim);
        if desc.layers.is_empty()
            || nh == 0
            || hd == 0
            || hd > 256
            || desc.rope_dim == 0
            || desc.rope_dim > hd
            || !desc.rope_dim.is_multiple_of(2)
        {
            reject("unsupported head/RoPE geometry");
            return None;
        }
        let check_w = |w: &InkWRef, is_head: bool| -> bool {
            let Some(gw) = accel.weights.get(&w.name) else {
                if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                    eprintln!("[minimax-m3] not resident: {}", w.name);
                }
                return false;
            };
            if !is_head && gw.chunks.len() != 1 {
                mmdbg!(tensor = %w.name, "MiniMax-M3 GPU graph disabled: chunked weight");
                return false;
            }
            accel.pipelines.matvec_pipeline_for(gw.ty, w.n_in).is_some() && check_kquant_align(gw.ty, w.n_in)
        };
        if desc.lm_head.n_in != n || desc.lm_head.n_out != desc.vocab || !check_w(&desc.lm_head, true) {
            reject("LM head");
            return None;
        }
        let q_dim = nh * hd;
        let max_kv_dim = desc.max_kv_heads * hd;
        let mut max_dense = 1usize;
        let mut max_ff = 1usize;
        let mut max_sff = 1usize;
        for (il, l) in desc.layers.iter().enumerate() {
            let kv_dim = l.kv_heads * hd;
            let mut ok = l.attn_norm.len() == n
                && l.ffn_norm.len() == n
                && l.wq.n_in == n
                && l.wq.n_out == q_dim
                && l.wk.n_in == n
                && l.wk.n_out == kv_dim
                && l.wv.n_in == n
                && l.wv.n_out == kv_dim
                && l.wo.n_in == q_dim
                && l.wo.n_out == n
                && l.q_norm.as_ref().is_none_or(|q| q.len() == hd)
                && l.k_norm.as_ref().is_none_or(|k| k.len() == hd)
                && [&l.wq, &l.wk, &l.wv, &l.wo].iter().all(|w| check_w(w, false));
            match &l.ffn {
                MmFfnDesc::Dense { gate, up, down } => {
                    ok &= gate.n_in == n
                        && up.n_in == n
                        && gate.n_out == up.n_out
                        && down.n_in == gate.n_out
                        && down.n_out == n
                        && [gate, up, down].iter().all(|w| check_w(w, false));
                    max_dense = max_dense.max(gate.n_out);
                }
                MmFfnDesc::Moe { router, bias, gate, up, down, n_ff, shared, .. } => {
                    ok &= router.n_in == n
                        && router.n_out == desc.n_experts
                        && bias.len() == desc.n_experts
                        && check_w(router, false)
                        && desc.top_k > 0
                        && desc.top_k <= desc.n_experts
                        && desc.n_experts <= 1024;
                    // Phase 1 requires 100% resident expert banks (single chunk, full n_experts).
                    for name in [gate, up, down] {
                        match accel.expert_banks.get(name) {
                            Some(b)
                                if b.chunks.len() == 1
                                    && b.n_vram_experts >= desc.n_experts
                                    && accel.pipelines.moe.mul_mat_id_pipeline_for(b.ty, b.n_in).is_some()
                                    && check_kquant_align(b.ty, b.n_in) => {}
                            _ => {
                                mmdbg!(layer = il, bank = %name, "MiniMax-M3 GPU graph disabled: expert bank not 100% resident or unsupported");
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
                mmdbg!(layer = il, "MiniMax-M3 GPU graph disabled: layer checks failed");
                return None;
            }
        }

        let max_tokens = {
            let by_buf = accel.max_single_buf as usize / (max_kv_dim * 4).max(1);
            desc.max_context.max(1).min(by_buf).min(1 << 20)
        };
        if max_tokens < 64 {
            reject("KV buffer limit");
            return None;
        }
        let lim = accel.max_single_buf as usize;
        if desc.vocab * 4 > lim {
            reject("vocab buffer limit");
            return None;
        }
        let dims = Dims { n, q_dim, max_kv_dim, max_dense, max_ff, max_sff, half: desc.rope_dim / 2, max_tokens };
        let top_k = desc.top_k.max(1);
        let per_tok = [q_dim * 4, max_kv_dim * 4, top_k * n * 4, top_k * max_ff * 4, desc.n_experts * 4, max_dense * 4]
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
                attn_norm: fb("mm3_attn_norm", &l.attn_norm),
                ffn_norm: fb("mm3_ffn_norm", &l.ffn_norm),
                q_norm: l.q_norm.as_ref().map(|q| fb("mm3_q_norm", q)),
                k_norm: l.k_norm.as_ref().map(|k| fb("mm3_k_norm", k)),
                bias: match &l.ffn {
                    MmFfnDesc::Moe { bias, .. } => Some(fb("mm3_route_bias", bias)),
                    MmFfnDesc::Dense { .. } => None,
                },
            })
            .collect();
        let out_norm = fb("mm3_out_norm", &desc.output_norm);
        let dummy = fb("mm3_dummy", &[0.0; 4]);
        let s = Scratch::allocate(device, &desc, &dims, 1, 1);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mm3_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (c0, s0) = rope_tables(dims.half, desc.rope_dim, desc.rope_base, 64);
        Some(Self {
            dims,
            base: Pipes::new(device),
            mp: MmPipes::new(device),
            layers,
            out_norm,
            dummy,
            s,
            params,
            seqs: HashMap::new(),
            chunk_cap,
            wave_cap,
            cos_tbl: f32_buf(device, "mm3_cos", &c0),
            sin_tbl: f32_buf(device, "mm3_sin", &s0),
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
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mm3_logits_row") });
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
        check_buf_limit(new_m * dm.q_dim * 4, lim, "Q buffer")?;
        check_buf_limit(new_m * dm.max_kv_dim * 4, lim, "KV scratch")?;
        check_buf_limit(new_m * d.top_k.max(1) * dm.max_ff * 4, lim, "MoE intermediate")?;
        check_buf_limit(new_m * d.top_k.max(1) * dm.n * 4, lim, "MoE down")?;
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
        let entry = self.seqs.entry(seq).or_insert_with(|| GpuSeq { k: Vec::new(), v: Vec::new(), cap: 0, len: 0 });
        if entry.cap >= need {
            return Ok(());
        }
        let new_cap = need.next_power_of_two().max(64).min(dm.max_tokens.max(need));
        let mkbuf = |floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mm3_kv"),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mm3_kv_grow") });
        let mut copied = false;
        let mut new_k = Vec::with_capacity(desc.layers.len());
        let mut new_v = Vec::with_capacity(desc.layers.len());
        for (il, l) in desc.layers.iter().enumerate() {
            let kvd = l.kv_heads * desc.head_dim;
            let nk = mkbuf(new_cap * kvd);
            let nv = mkbuf(new_cap * kvd);
            if entry.len > 0 && il < entry.k.len() {
                let bytes = (entry.len * kvd * 4) as u64;
                enc.copy_buffer_to_buffer(&entry.k[il], 0, &nk, 0, bytes);
                enc.copy_buffer_to_buffer(&entry.v[il], 0, &nv, 0, bytes);
                copied = true;
            }
            new_k.push(nk);
            new_v.push(nv);
        }
        if copied {
            crate::profile::submit(&accel.queue, enc.finish());
        }
        entry.k = new_k;
        entry.v = new_v;
        entry.cap = new_cap;
        if self.rope_cap < new_cap {
            let (c, s) = rope_tables(dm.half, desc.rope_dim, desc.rope_base, new_cap);
            self.cos_tbl = f32_buf(device, "mm3_cos", &c);
            self.sin_tbl = f32_buf(device, "mm3_sin", &s);
            self.rope_cap = new_cap;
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
        let emb = inner.minimax_m3_prepare(tokens, overrides)?;
        self.ensure_scratch(accel, n)?;
        self.ensure_seq(accel, seq, start_pos + n)?;
        let queue = &accel.queue;
        let device = &accel.device;
        {
            let gs = self.seqs.get(&seq).unwrap();
            if gs.len != start_pos {
                bail!(
                    "MiniMax-M3 GPU state is at {} but the batch starts at {start_pos} (missing truncate_seq)",
                    gs.len
                );
            }
        }
        queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
        drop(book);

        let vocab = self.desc.vocab;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mm3_forward") });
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
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("mm3_sample"), timestamp_writes: None })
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
        let logits = if copy_rows > 0 {
            match read_staging(device, &s.staging_logits, copy_rows * vocab) {
                Ok(v) => Some(v),
                Err(e) => {
                    gs.len = start_pos + consumed;
                    self.seqs.insert(seq, gs);
                    return Err(e);
                }
            }
        } else {
            None
        };
        if let (Some(t), Some(buf)) = (timer.take(), prof_buf) {
            t.collect(device, &buf);
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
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
        let mp = &self.mp;
        for (p, n) in [
            (&mp.swiglu_oai, "mm3/swiglu_oai"),
            (&mp.rope_partial, "mm3/rope_partial"),
            (&mp.kv_append, "mm3/kv_append"),
            (&mp.gqa_attn, "mm3/gqa_attn"),
            (&mp.route, "mm3/route"),
            (&mp.group_jobs, "mm3/group_jobs"),
        ] {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        }
        out
    }

    fn record_graph(
        &self,
        accel: &WgpuAccel,
        enc: &mut wgpu::CommandEncoder,
        slot_start: usize,
        gs: &GpuSeq,
        a: &GraphArgs,
        timer: &mut Option<crate::profile::GpuTimer>,
    ) -> Result<usize> {
        let _rec = crate::profile::scope(crate::profile::Bucket::Record);
        let pass = enc
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("mm3_graph"), timestamp_writes: None })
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
                accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mm3_idle") });
            r.enc = Some(std::mem::replace(enc, fresh));
            r.timer = Some(t);
        }
        let mut gb = Gb { d: self, accel, r, m: a.m, pos0: a.pos0 };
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

struct Gb<'a, 'r> {
    d: &'a MiniMaxM3GpuDecoder,
    accel: &'a WgpuAccel,
    r: Rec<'r>,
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

    fn swiglu_oai(&mut self, g: &wgpu::Buffer, u: &wgpu::Buffer, out: &wgpu::Buffer, len: usize) -> Result<()> {
        let d = self.d;
        let eg = self.r.elem_groups(len);
        let prm = SwigluOaiParams {
            len: len as u32,
            wg_x: eg.0,
            alpha: d.desc.swiglu_alpha,
            limit: d.desc.swiglu_clamp.max(0.0),
        };
        self.r.dispatch(&d.mp.swiglu_oai, &d.mp.l_swiglu_oai, &[g, u, out], bytemuck::bytes_of(&prm), (eg.0, eg.1, 1))
    }

    fn rope_partial(&mut self, data: &wgpu::Buffer, n_heads: usize) -> Result<()> {
        let d = self.d;
        let desc = &d.desc;
        let total = self.m * n_heads * d.dims.half;
        let g = self.r.elem_groups(total);
        let prm = RopePartialParams {
            n_tokens: self.m as u32,
            n_heads: n_heads as u32,
            head_dim: desc.head_dim as u32,
            rope_dim: desc.rope_dim as u32,
            pos0: self.pos0 as u32,
            neox: u32::from(desc.rope_neox),
            wg_x: g.0,
            _p: 0,
        };
        self.r.dispatch(
            &d.mp.rope_partial,
            &d.mp.l_rope_partial,
            &[data, &d.cos_tbl, &d.sin_tbl],
            bytemuck::bytes_of(&prm),
            (g.0, g.1, 1),
        )
    }

    fn kv_append(&mut self, src: &wgpu::Buffer, dst: &wgpu::Buffer, kvd: usize) -> Result<()> {
        let d = self.d;
        let len = self.m * kvd;
        let g = self.r.elem_groups(len);
        let prm = KvAppendParams { len: len as u32, dst_off: (self.pos0 * kvd) as u32, wg_x: g.0, _p: 0 };
        self.r.dispatch(&d.mp.kv_append, &d.mp.l_kv_append, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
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

    fn run(&mut self, gs: &GpuSeq, a: &GraphArgs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let dm = &d.dims;
        let (n, m) = (dm.n, self.m);
        if m as u32 > self.r.max_wg || desc.n_heads as u32 > self.r.max_wg {
            bail!("batch or head count exceeds workgroup limit");
        }
        if a.from_row {
            self.copy(&s.emb, &s.x, n, a.tok_off * n, 0)?;
        } else {
            self.copy(&s.emb, &s.x, m * n, 0, 0)?;
        }
        let scale = 1.0 / (desc.head_dim as f32).sqrt();
        for (il, l) in desc.layers.iter().enumerate() {
            let lb = &d.layers[il];
            let kvh = l.kv_heads;
            let kvd = kvh * desc.head_dim;

            self.rms(&s.x, &lb.attn_norm, &s.xn, m, n)?;
            let q_buf = if let Some(qn) = &lb.q_norm {
                self.matmul(&l.wq, &s.xn, &s.q_raw, m)?;
                self.rms(&s.q_raw, qn, &s.q, m * desc.n_heads, desc.head_dim)?;
                &s.q
            } else {
                self.matmul(&l.wq, &s.xn, &s.q, m)?;
                &s.q
            };
            let k_buf = if let Some(kn) = &lb.k_norm {
                self.matmul(&l.wk, &s.xn, &s.k_raw, m)?;
                self.rms(&s.k_raw, kn, &s.k, m * kvh, desc.head_dim)?;
                &s.k
            } else {
                self.matmul(&l.wk, &s.xn, &s.k, m)?;
                &s.k
            };
            self.matmul(&l.wv, &s.xn, &s.v, m)?;
            self.rope_partial(q_buf, desc.n_heads)?;
            self.rope_partial(k_buf, kvh)?;
            self.kv_append(k_buf, &gs.k[il], kvd)?;
            self.kv_append(&s.v, &gs.v[il], kvd)?;

            let aprm = GqaAttnParams {
                n_qh: desc.n_heads as u32,
                n_kvh: kvh as u32,
                hd: desc.head_dim as u32,
                pos0: self.pos0 as u32,
                scale,
                n_tokens: m as u32,
                _p0: 0,
                _p1: 0,
            };
            self.r.dispatch(
                &d.mp.gqa_attn,
                &d.mp.l_gqa_attn,
                &[q_buf, &gs.k[il], &gs.v[il], &s.attn_out],
                bytemuck::bytes_of(&aprm),
                (desc.n_heads as u32, m as u32, 1),
            )?;
            self.matmul(&l.wo, &s.attn_out, &s.blk, m)?;
            self.add(&s.x, &s.blk, m * n)?;

            self.rms(&s.x, &lb.ffn_norm, &s.xn, m, n)?;
            match &l.ffn {
                MmFfnDesc::Dense { gate, up, down } => {
                    self.matmul(gate, &s.xn, &s.dg, m)?;
                    self.matmul(up, &s.xn, &s.du, m)?;
                    self.swiglu_oai(&s.dg, &s.du, &s.dmid, m * gate.n_out)?;
                    self.matmul(down, &s.dmid, &s.blk, m)?;
                    self.add(&s.x, &s.blk, m * n)?;
                }
                MmFfnDesc::Moe { .. } => {
                    self.moe(il, lb)?;
                    self.add(&s.x, &s.moe_out, m * n)?;
                }
            }
        }
        if let Some(row) = a.logits_row {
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

    fn moe(&mut self, il: usize, lb: &LayerBufs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let MmFfnDesc::Moe { router, has_bias, gate: gname, up: uname, down: dname, n_ff, shared, .. } =
            &desc.layers[il].ffn
        else {
            bail!("layer {il} is not MoE")
        };
        let (n, m) = (d.dims.n, self.m);
        let top_k = desc.top_k;
        let n_slots = m * top_k;
        let pl = &self.accel.pipelines;
        let bias = lb.bias.as_ref().unwrap_or(&d.dummy);

        self.matmul(router, &s.xn, &s.moe_logits, m)?;
        let rprm = MoeRouteParams {
            n_tokens: m as u32,
            n_experts: desc.n_experts as u32,
            top_k: top_k as u32,
            use_sigmoid: u32::from(desc.use_sigmoid),
            norm_weights: u32::from(desc.norm_weights),
            has_bias: u32::from(*has_bias),
            weights_scale: desc.weights_scale,
            _p: 0,
        };
        self.r.dispatch(
            &d.mp.route,
            &d.mp.l_route,
            &[&s.moe_logits, bias, &s.moe_route],
            bytemuck::bytes_of(&rprm),
            (m as u32, 1, 1),
        )?;

        let gate = &self.accel.expert_banks[gname];
        let up = &self.accel.expert_banks[uname];
        let down = &self.accel.expert_banks[dname];
        let (gx_gu, gy_gu) = pl.moe.mul_mat_id_groups_for(gate.ty, gate.n_out, gate.n_in, self.r.max_wg);
        let (gx_u, gy_u) = pl.moe.mul_mat_id_groups_for(up.ty, up.n_out, up.n_in, self.r.max_wg);
        let (gx_dn, gy_dn) = pl.moe.mul_mat_id_groups_for(down.ty, down.n_out, down.n_in, self.r.max_wg);
        // Mixed-quant gate/up banks (e.g. IQ1_M + IQ2_XXS) may require different grids; pack_jobs handles all cases.
        let grouped = m > 1
            && n_slots as u32 <= self.r.max_wg
            && (gx_gu, gy_gu) == (gx_u, gy_u)
            && std::env::var_os("TLLM_WGPU_NO_MOE_GROUPING").is_none();

        if grouped {
            let prm = [n_slots as u32, top_k as u32, desc.n_experts as u32, gx_gu, gy_gu, gx_dn, gy_dn, 0u32];
            self.r.dispatch(
                &d.mp.group_jobs,
                &d.mp.l_group_jobs,
                &[&s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.moe_args],
                bytemuck::bytes_of(&prm),
                (1, 1, 1),
            )?;
        } else {
            for mode in 0..2u32 {
                let prm = MoePackJobsParams { n_tokens: m as u32, top_k: top_k as u32, mode, _p: 0 };
                let dst = if mode == 0 { &s.moe_jobs } else { &s.moe_jobs_dn };
                self.r.dispatch(
                    &pl.moe.pack_jobs,
                    &pl.moe.layout_ro_rw,
                    &[&s.moe_route, dst],
                    bytemuck::bytes_of(&prm),
                    ((n_slots as u32).div_ceil(64), 1, 1),
                )?;
            }
        }

        // Two mul_mat_id calls (`gate`, `up`) followed by `MM_SWIGLU_OAI_WGSL` (handles IQ1_M/IQ2_XXS/IQ3_XXS
        // and exact SwiGLU-OAI alpha / +1 up bias; FusedPipes::glu_moe does not match).
        self.mul_mat_id(gate, &s.xn, &s.moe_jobs, &s.moe_g, n_slots, grouped.then_some(0))?;
        self.mul_mat_id(up, &s.xn, &s.moe_jobs, &s.moe_u, n_slots, grouped.then_some(0))?;
        self.swiglu_oai(&s.moe_g, &s.moe_u, &s.moe_mid, n_slots * n_ff)?;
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
            self.swiglu_oai(&s.sh_g, &s.sh_u, &s.sh_mid, m * sg.n_out)?;
            self.matmul(sd, &s.sh_mid, &s.sh_out, m)?;
            self.add(&s.moe_out, &s.sh_out, m * n)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::WgpuBackend;
    use crate::cpu::minimax_m3_test::{build_synthetic_minimax_m3_gguf, item};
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

    fn run_parity(tag: &str, use_sigmoid: bool, with_shared: bool) {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("minimax-m3 resident graph test SKIPPED: no wgpu adapter");
            return;
        }
        let path = build_synthetic_minimax_m3_gguf(tag, use_sigmoid, with_shared);
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = crate::cpu::CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.minimax_m3_decode_active(), "MiniMax-M3 GPU graph must be active");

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

        gpu.forward(&[item(9, prompt[..9].to_vec(), 0)]).unwrap();
        let g2 = gpu.forward(&[item(9, prompt[9..].to_vec(), 9)]).unwrap();
        let c9 = cpu.forward(&[item(9, prompt.clone(), 0)]).unwrap();
        agree(&c9[0], &g2[0], "chunked prefill");

        gpu.truncate_seq(seq, 0);
        cpu.truncate_seq(seq, 0);
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &g[0], "re-prefill after truncate(0)");

        let want = gpu.forward(&[item(seq, vec![6], 14)]).unwrap().remove(0);
        gpu.truncate_seq(seq, 14);
        let top = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let out = gpu.forward_step(&[item(seq, vec![6], 14)], &[true]).unwrap();
        let tllm_core::engine::StepLogits::GreedyToken(t) = &out[0] else { panic!("greedy: {out:?}") };
        assert!(want[*t as usize] >= top - 1e-4, "GPU argmax {t} is not the full-logits argmax");

        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn minimax_m3_sigmoid_shared_gpu_matches_cpu() {
        run_parity("gpu-sig-sh", true, true);
    }

    #[test]
    fn minimax_m3_softmax_no_shared_gpu_matches_cpu() {
        run_parity("gpu-sm-nosh", false, false);
    }
}
