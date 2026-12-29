//! GPU-resident single-command-buffer forward pass for decode, prompt prefill, and speculative
//! verification (`m >= 1` tokens, dense or MoE GQA attention models).
//!
//! Records every layer (norms, tiled prefill GEMM / vectorized matvec, QK-norm, RoPE, KV append,
//! causal Flash-Attention, optional attention sigmoid gate, dense or single-dispatch grouped MoE
//! FFN, residual adds, final norm, LM head, logit scale / softcap, and optional DFlash-2 hidden
//! taps) into **one** command buffer with a single readback.
//!
//! The host KV cache stays authoritative (new K/V rows are read back with the logits) and the GPU
//! keeps a per-sequence mirror lazily synchronized after any CPU fallback or `truncate_seq`.

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use tllm_core::kv::SeqId;
use tllm_gguf::GgmlType;
use wgpu::util::DeviceExt;

use crate::backend::WgpuAccel;
use crate::cpu::{CpuGgufBackend, DecodeDesc, DecodeFfn, DecodeMixer, ForwardOut};
use crate::moe_shaders::{
    MoeCombineParams, MoePackJobsParams, MoeRouteParams, MulMatIdParams, MOE_JOB_STRIDE,
};
use crate::shaders::{
    tiled_workgroups, ElemParams, MatvecParams, PrefillAttnParams, RmsNormParams, RopeParams, GEMM_BM, GEMM_BN,
    GEMM_MIN_ROWS,
};

const PARAM_SLOT: u64 = 256;
const PARAM_SLOTS: usize = 8192;
/// Maximum prompt tokens executed in one GPU command buffer (caps scratch VRAM to ~32 MiB).
pub(crate) const GPU_PREFILL_CHUNK: usize = 128;

pub const ATTN_DECODE_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    len: u32,
    k_start: u32,
    scale: f32,
    softcap: f32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<f32, 256>;
var<workgroup> sc: array<f32, 128>;

// One workgroup per query head. Online (flash-style) softmax over blocks of 128 cached positions so
// shared memory is independent of the context length. Thread `t` owns output dims `t` and `t + 128`.
@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let t = lid.x;
    let hd = params.hd;
    let group = max(params.n_qh / params.n_kvh, 1u);
    let kvh = min(h / group, params.n_kvh - 1u);
    let kvd = params.n_kvh * hd;

    for (var d: u32 = t; d < hd; d = d + 128u) {
        qs[d] = q[h * hd + d];
    }
    workgroupBarrier();

    var m: f32 = -3.0e38;
    var l: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var start: u32 = params.k_start;
    loop {
        if (start >= params.len) {
            break;
        }
        let n = min(128u, params.len - start);
        var s: f32 = -3.0e38;
        if (t < n) {
            let base = (start + t) * kvd + kvh * hd;
            var dot_acc: f32 = 0.0;
            for (var d: u32 = 0u; d < hd; d = d + 1u) {
                dot_acc = dot_acc + qs[d] * kc[base + d];
            }
            s = dot_acc * params.scale;
            if (params.softcap > 0.0) {
                s = params.softcap * tanh(s / params.softcap);
            }
        }
        sc[t] = s;
        workgroupBarrier();

        var bm: f32 = m;
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            bm = max(bm, sc[j]);
        }
        let corr = exp(m - bm);
        l = l * corr;
        acc0 = acc0 * corr;
        acc1 = acc1 * corr;
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            let p = exp(sc[j] - bm);
            l = l + p;
            let vb = (start + j) * kvd + kvh * hd;
            if (t < hd) {
                acc0 = acc0 + p * vc[vb + t];
            }
            if (t + 128u < hd) {
                acc1 = acc1 + p * vc[vb + t + 128u];
            }
        }
        m = bm;
        workgroupBarrier();
        start = start + 128u;
    }

    let inv = 1.0 / max(l, 1.0e-30);
    if (t < hd) {
        out[h * hd + t] = acc0 * inv;
    }
    if (t + 128u < hd) {
        out[h * hd + t + 128u] = acc1 * inv;
    }
}
"#;

pub const COPY_WGSL: &str = r#"
struct Params {
    len: u32,
    src_off: u32,
    dst_off: u32,
    wg_x: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i >= params.len) {
        return;
    }
    dst[params.dst_off + i] = src[params.src_off + i];
}
"#;

pub const ADD_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i >= params.len) {
        return;
    }
    a[i] = a[i] + b[i];
}
"#;

pub const SIGMOID_MUL_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i >= params.len) {
        return;
    }
    a[i] = a[i] / (1.0 + exp(-g[i]));
}
"#;

pub const SCALE_SOFTCAP_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    scale: f32,
    cap: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i >= params.len) {
        return;
    }
    var v = a[i] * params.scale;
    if (params.cap > 0.0) {
        v = params.cap * tanh(v / params.cap);
    }
    a[i] = v;
}
"#;

pub const SHORTCONV_WGSL: &str = r#"
struct Params {
    hidden: u32,
    n_tokens: u32,
    l_cache: u32,
    has_bias: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bcx: array<f32>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read> conv_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let d = wg.x * 256u + lid.x;
    let h = params.hidden;
    if (d >= h) {
        return;
    }
    let lc = params.l_cache;
    let hist = select(0u, lc - 1u, lc > 1u);
    let w_base = d * lc;
    let bias = select(0.0, conv_b[d], params.has_bias != 0u);

    for (var ti: u32 = 0u; ti < params.n_tokens; ti = ti + 1u) {
        let base = ti * 3u * h;
        let b = bcx[base + d];
        let c = bcx[base + h + d];
        let x = bcx[base + 2u * h + d];
        let bx = b * x;

        var acc: f32 = bias;
        for (var k: u32 = 0u; k < hist; k = k + 1u) {
            acc = acc + conv_w[w_base + k] * state[k * h + d];
        }
        acc = acc + conv_w[w_base + hist] * bx;
        out[ti * h + d] = c * acc;

        if (hist > 0u) {
            for (var k: u32 = 0u; k + 1u < hist; k = k + 1u) {
                state[k * h + d] = state[(k + 1u) * h + d];
            }
            state[(hist - 1u) * h + d] = bx;
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShortConvParams {
    hidden: u32,
    n_tokens: u32,
    l_cache: u32,
    has_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    len: u32,
    k_start: u32,
    scale: f32,
    softcap: f32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopyParams {
    len: u32,
    src_off: u32,
    dst_off: u32,
    wg_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScaleParams {
    len: u32,
    wg_x: u32,
    scale: f32,
    cap: f32,
}

struct Pipes {
    attn: wgpu::ComputePipeline,
    shortconv: wgpu::ComputePipeline,
    copy: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    sigmoid_mul: wgpu::ComputePipeline,
    scale_softcap: wgpu::ComputePipeline,
    l_attn: wgpu::BindGroupLayout,
    l_shortconv: wgpu::BindGroupLayout,
    l_ro_rw: wgpu::BindGroupLayout,
    l_rw_ro: wgpu::BindGroupLayout,
    l_rw: wgpu::BindGroupLayout,
}

impl Pipes {
    fn new(device: &wgpu::Device) -> Self {
        let uni = |b| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let sto = |b, ro| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: ro },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let l_attn = layout("dec-attn", &[uni(0), sto(1, true), sto(2, true), sto(3, true), sto(4, false)]);
        let l_shortconv =
            layout("dec-shortconv", &[uni(0), sto(1, true), sto(2, true), sto(3, true), sto(4, false), sto(5, false)]);
        let l_ro_rw = layout("dec-ro-rw", &[uni(0), sto(1, true), sto(2, false)]);
        let l_rw_ro = layout("dec-rw-ro", &[uni(0), sto(1, false), sto(2, true)]);
        let l_rw = layout("dec-rw", &[uni(0), sto(1, false)]);
        let make = |label: &str, wgsl: &str, l: &wgpu::BindGroupLayout| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[l],
                push_constant_ranges: &[],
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
        Self {
            attn: make("dec-attn", ATTN_DECODE_WGSL, &l_attn),
            shortconv: make("dec-shortconv", SHORTCONV_WGSL, &l_shortconv),
            copy: make("dec-copy", COPY_WGSL, &l_ro_rw),
            add: make("dec-add", ADD_WGSL, &l_rw_ro),
            sigmoid_mul: make("dec-sigmoid-mul", SIGMOID_MUL_WGSL, &l_rw_ro),
            scale_softcap: make("dec-scale-softcap", SCALE_SOFTCAP_WGSL, &l_rw),
            l_attn,
            l_shortconv,
            l_ro_rw,
            l_rw_ro,
            l_rw,
        }
    }
}

struct LayerBufs {
    attn_norm: wgpu::Buffer,
    post_attn_norm: Option<wgpu::Buffer>,
    ffn_norm: wgpu::Buffer,
    post_ffn_norm: Option<wgpu::Buffer>,
    q_norm: Option<wgpu::Buffer>,
    k_norm: Option<wgpu::Buffer>,
    conv_w: Option<wgpu::Buffer>,
    conv_b: Option<wgpu::Buffer>,
    router_bias: Option<wgpu::Buffer>,
}

struct GpuSeq {
    k: Vec<wgpu::Buffer>,
    v: Vec<wgpu::Buffer>,
    conv: Vec<Option<wgpu::Buffer>>,
    conv_dirty: bool,
    cap: usize,
    len: usize,
}

struct Scratch {
    batch_cap: usize,
    logits_rows_cap: usize,
    tap_floats_cap: usize,
    x: wgpu::Buffer,
    xn: wgpu::Buffer,
    q: wgpu::Buffer,
    qn: wgpu::Buffer,
    k: wgpu::Buffer,
    kn: wgpu::Buffer,
    v: wgpu::Buffer,
    g: wgpu::Buffer,
    attn: wgpu::Buffer,
    sc_bcx: wgpu::Buffer,
    sc_y: wgpu::Buffer,
    o: wgpu::Buffer,
    on: wgpu::Buffer,
    fg: wgpu::Buffer,
    fu: wgpu::Buffer,
    fm: wgpu::Buffer,
    fo: wgpu::Buffer,
    fon: wgpu::Buffer,
    // MoE scratch (only sized > 4 floats when `max_experts > 0`)
    moe_logits: wgpu::Buffer,
    moe_route: wgpu::Buffer,
    moe_jobs: wgpu::Buffer,
    moe_fg: wgpu::Buffer,
    moe_fu: wgpu::Buffer,
    moe_fm: wgpu::Buffer,
    moe_fd: wgpu::Buffer,
    moe_shared_fo: wgpu::Buffer,
    // Final norm / LM head scratch
    xf_in: wgpu::Buffer,
    xf: wgpu::Buffer,
    xf_one: wgpu::Buffer,
    logits_one: wgpu::Buffer,
    logits: wgpu::Buffer,
    kv_out: wgpu::Buffer,
    conv_out: wgpu::Buffer,
    cos_g: wgpu::Buffer,
    sin_g: wgpu::Buffer,
    cos_s: wgpu::Buffer,
    sin_s: wgpu::Buffer,
    tap_out: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
    staging_kv: wgpu::Buffer,
    staging_conv: wgpu::Buffer,
    staging_tap: wgpu::Buffer,
}

impl Scratch {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        device: &wgpu::Device,
        d: &DecodeDesc,
        max_kv: usize,
        kv_out_per_tok: usize,
        conv_total_floats: usize,
        has_shortconv: bool,
        batch_cap: usize,
        logits_rows_cap: usize,
        tap_floats_cap: usize,
    ) -> Self {
        let m = batch_cap.max(1);
        let lr = logits_rows_cap.max(1);
        let h = d.hidden;
        let q_dim = d.n_q_heads * d.head_dim;
        let half = (d.rope_dim / 2).max(1);
        let dense_inter = d.max_dense_inter.max(1);
        let moe_slots = (m * d.max_top_k).max(1);
        let moe_inter = d.max_expert_inter.max(1);
        let moe_exp = d.max_experts.max(1);
        let has_moe = d.max_experts > 0;
        let moe_sz = |n: usize| if has_moe { n } else { 4 };
        let sc_sz = |n: usize| if has_shortconv { n } else { 4 };
        Self {
            batch_cap: m,
            logits_rows_cap: lr,
            tap_floats_cap,
            x: scratch_buf(device, "x", m * h),
            xn: scratch_buf(device, "xn", m * h),
            q: scratch_buf(device, "q", m * q_dim),
            qn: scratch_buf(device, "qn", m * q_dim),
            k: scratch_buf(device, "k", m * max_kv),
            kn: scratch_buf(device, "kn", m * max_kv),
            v: scratch_buf(device, "v", m * max_kv),
            g: scratch_buf(device, "g", m * q_dim),
            attn: scratch_buf(device, "attn", m * q_dim),
            sc_bcx: scratch_buf(device, "sc_bcx", sc_sz(m * 3 * h)),
            sc_y: scratch_buf(device, "sc_y", sc_sz(m * h)),
            o: scratch_buf(device, "o", m * h),
            on: scratch_buf(device, "on", m * h),
            fg: scratch_buf(device, "fg", m * dense_inter),
            fu: scratch_buf(device, "fu", m * dense_inter),
            fm: scratch_buf(device, "fm", m * dense_inter),
            fo: scratch_buf(device, "fo", m * h),
            fon: scratch_buf(device, "fon", m * h),
            moe_logits: scratch_buf(device, "moe_logits", moe_sz(m * moe_exp)),
            moe_route: scratch_buf(device, "moe_route", moe_sz(moe_slots * 2)),
            moe_jobs: scratch_buf(device, "moe_jobs", moe_sz(moe_slots * MOE_JOB_STRIDE)),
            moe_fg: scratch_buf(device, "moe_fg", moe_sz(moe_slots * moe_inter)),
            moe_fu: scratch_buf(device, "moe_fu", moe_sz(moe_slots * moe_inter)),
            moe_fm: scratch_buf(device, "moe_fm", moe_sz(moe_slots * moe_inter)),
            moe_fd: scratch_buf(device, "moe_fd", moe_sz(moe_slots * h)),
            moe_shared_fo: scratch_buf(device, "moe_shared_fo", moe_sz(m * h)),
            xf_in: scratch_buf(device, "xf_in", lr * h),
            xf: scratch_buf(device, "xf", lr * h),
            xf_one: scratch_buf(device, "xf_one", h),
            logits_one: scratch_buf(device, "logits_one", d.vocab),
            logits: scratch_buf(device, "logits", lr * d.vocab),
            kv_out: scratch_buf(device, "kv_out", (m * kv_out_per_tok).max(4)),
            conv_out: scratch_buf(device, "conv_out", conv_total_floats.max(4)),
            cos_g: scratch_buf(device, "cos_g", m * half),
            sin_g: scratch_buf(device, "sin_g", m * half),
            cos_s: scratch_buf(device, "cos_s", m * half),
            sin_s: scratch_buf(device, "sin_s", m * half),
            tap_out: scratch_buf(device, "tap_out", tap_floats_cap.max(4)),
            staging_logits: staging_buf(device, "staging_logits", lr * d.vocab),
            staging_kv: staging_buf(device, "staging_kv", (m * kv_out_per_tok).max(4)),
            staging_conv: staging_buf(device, "staging_conv", conv_total_floats.max(4)),
            staging_tap: staging_buf(device, "staging_tap", tap_floats_cap.max(4)),
        }
    }
}

pub(crate) struct GpuDecoder {
    desc: DecodeDesc,
    pipes: Pipes,
    layers: Vec<LayerBufs>,
    dummy_bias: wgpu::Buffer,
    out_norm: wgpu::Buffer,
    s: Scratch,
    params: wgpu::Buffer,
    seqs: HashMap<SeqId, GpuSeq>,
    kv_dims: Vec<usize>,
    conv_dims: Vec<usize>,
    conv_total_floats: usize,
    has_shortconv: bool,
    max_kv: usize,
    kv_out_per_tok: usize,
    max_tokens: usize,
}

fn f32_buf(device: &wgpu::Device, label: &str, data: &[f32]) -> wgpu::Buffer {
    let mut v = data.to_vec();
    v.resize(v.len().div_ceil(4) * 4, 0.0);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(&v),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn scratch_buf(device: &wgpu::Device, label: &str, floats: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: ((floats.div_ceil(4) * 4) * 4).max(16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn staging_buf(device: &wgpu::Device, label: &str, floats: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: ((floats * 4).max(4)) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Records all dispatches of one forward batch into a single compute pass.
struct Rec<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    params: &'a wgpu::Buffer,
    pass: wgpu::ComputePass<'a>,
    slot: usize,
    max_wg: u32,
}

impl<'a> Rec<'a> {
    fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: &[&wgpu::Buffer],
        param: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        let res: Vec<wgpu::BindingResource> = bufs.iter().map(|b| b.as_entire_binding()).collect();
        self.dispatch_res(pipeline, layout, res, param, groups)
    }

    fn dispatch_res(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: Vec<wgpu::BindingResource<'_>>,
        param: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        if self.slot >= PARAM_SLOTS {
            bail!("decode graph exceeds the parameter ring ({PARAM_SLOTS} dispatches)");
        }
        let offset = self.slot as u64 * PARAM_SLOT;
        self.slot += 1;
        self.queue.write_buffer(self.params, offset, param);
        let mut entries = Vec::with_capacity(bufs.len() + 1);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: self.params,
                offset,
                size: NonZeroU64::new(param.len() as u64),
            }),
        });
        for (i, b) in bufs.into_iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b });
        }
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries });
        self.pass.set_pipeline(pipeline);
        self.pass.set_bind_group(0, &bg, &[]);
        self.pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        Ok(())
    }

    fn elem_groups(&self, len: usize) -> (u32, u32) {
        tiled_workgroups((len as u32).div_ceil(256), self.max_wg)
    }
}

fn check_kquant_align(ty: GgmlType, n_in: usize) -> bool {
    match ty {
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ3S => n_in.is_multiple_of(256),
        GgmlType::Q2_0 => n_in.is_multiple_of(64),
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::MXFP4 => n_in.is_multiple_of(32),
        _ => true,
    }
}

impl GpuDecoder {
    /// Build the GPU-resident decoder/prefiller when every layer weight (and, for MoE models,
    /// every routed expert bank in a single contiguous GPU buffer) is resident in VRAM.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some() {
            return None;
        }
        let desc = inner.decode_desc()?;
        let device = &accel.device;
        let mut dense_names: Vec<&str> = vec![desc.lm_head.as_str()];
        let mut moe_banks: Vec<(&str, usize)> = Vec::new();
        for l in &desc.layers {
            match &l.mixer {
                DecodeMixer::Attention { wq, wk, wv, wo, w_attn_gate, .. } => {
                    dense_names.extend([wq.as_str(), wk.as_str(), wv.as_str(), wo.as_str()]);
                    if let Some(g) = w_attn_gate {
                        dense_names.push(g.as_str());
                    }
                }
                DecodeMixer::ShortConv { in_proj, out_proj, .. } => {
                    dense_names.extend([in_proj.as_str(), out_proj.as_str()]);
                }
            }
            match &l.ffn {
                DecodeFfn::Dense { gate, up, down, .. } => {
                    dense_names.extend([gate.as_str(), up.as_str(), down.as_str()]);
                }
                DecodeFfn::Moe { router, n_experts, gate_exps, up_exps, down_exps, shared, .. } => {
                    dense_names.push(router.as_str());
                    moe_banks.push((gate_exps.as_str(), *n_experts));
                    moe_banks.push((up_exps.as_str(), *n_experts));
                    moe_banks.push((down_exps.as_str(), *n_experts));
                    if let Some((sg, su, sd, _)) = shared {
                        dense_names.extend([sg.as_str(), su.as_str(), sd.as_str()]);
                    }
                }
            }
        }
        for n in &dense_names {
            let Some(w) = accel.weights.get(*n) else {
                tracing::info!(tensor = %n, "resident GPU graph disabled: weight not resident in VRAM");
                return None;
            };
            accel.pipelines.matvec_pipeline(w.ty)?;
            let t = inner.gguf.tensor(n).ok()?;
            let n_in = *t.dims.first()? as usize;
            if !check_kquant_align(w.ty, n_in) {
                return None;
            }
        }
        for (bank_name, n_exp) in &moe_banks {
            let Some(bank) = accel.expert_banks.get(*bank_name) else {
                tracing::info!(tensor = %bank_name, "resident GPU MoE graph disabled: expert bank not in VRAM");
                return None;
            };
            // Resident single-command-buffer MoE requires all experts in one contiguous GPU buffer.
            if bank.n_vram_experts < *n_exp || bank.chunks.len() != 1 {
                tracing::info!(
                    tensor = %bank_name,
                    vram_exps = bank.n_vram_experts,
                    total_exps = *n_exp,
                    chunks = bank.chunks.len(),
                    "resident GPU MoE graph disabled: using grouped per-op GPU/CPU path"
                );
                return None;
            }
            accel.pipelines.moe.mul_mat_id_pipeline(bank.ty)?;
            if !check_kquant_align(bank.ty, bank.n_in) {
                return None;
            }
        }
        let hd = desc.head_dim;
        let kv_dims: Vec<usize> = inner.decode_kv_dims().to_vec();
        let conv_dims: Vec<usize> = inner.decode_conv_dims();
        let conv_total_floats: usize = conv_dims.iter().sum();
        let has_shortconv = desc.layers.iter().any(|l| matches!(l.mixer, DecodeMixer::ShortConv { .. }));
        let max_kv = kv_dims.iter().copied().max().unwrap_or(hd).max(1);
        let kv_out_per_tok: usize = kv_dims.iter().map(|d| 2 * d).sum();
        let layers = desc
            .layers
            .iter()
            .map(|l| {
                let router_bias = match &l.ffn {
                    DecodeFfn::Moe { router_bias: Some(b), .. } => Some(f32_buf(device, "router_bias", b)),
                    _ => None,
                };
                let (q_norm, k_norm, conv_w, conv_b) = match &l.mixer {
                    DecodeMixer::Attention { q_norm, k_norm, .. } => (
                        q_norm.as_ref().map(|w| f32_buf(device, "q_norm", w)),
                        k_norm.as_ref().map(|w| f32_buf(device, "k_norm", w)),
                        None,
                        None,
                    ),
                    DecodeMixer::ShortConv { conv_w, conv_b, .. } => (
                        None,
                        None,
                        Some(f32_buf(device, "shortconv_w", conv_w)),
                        conv_b.as_ref().map(|b| f32_buf(device, "shortconv_b", b)),
                    ),
                };
                LayerBufs {
                    attn_norm: f32_buf(device, "attn_norm", &l.attn_norm),
                    post_attn_norm: l.post_attn_norm.as_ref().map(|w| f32_buf(device, "post_attn_norm", w)),
                    ffn_norm: f32_buf(device, "ffn_norm", &l.ffn_norm),
                    post_ffn_norm: l.post_ffn_norm.as_ref().map(|w| f32_buf(device, "post_ffn_norm", w)),
                    q_norm,
                    k_norm,
                    conv_w,
                    conv_b,
                    router_bias,
                }
            })
            .collect();
        let s = Scratch::allocate(device, &desc, max_kv, kv_out_per_tok, conv_total_floats, has_shortconv, 1, 1, 0);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let widest_kv = max_kv.max(1);
        let max_tokens = (accel.max_single_buf as usize / (widest_kv * 4)).max(1);
        let out_norm = f32_buf(device, "output_norm", &desc.output_norm);
        let dummy_bias = f32_buf(device, "dummy_bias", &[0.0; 4]);
        Some(Self {
            desc,
            pipes: Pipes::new(device),
            layers,
            dummy_bias,
            out_norm,
            s,
            params,
            seqs: HashMap::new(),
            kv_dims,
            conv_dims,
            conv_total_floats,
            has_shortconv,
            max_kv,
            kv_out_per_tok,
            max_tokens,
        })
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    pub(crate) fn truncate_seq(&mut self, seq: SeqId, new_len: usize) {
        if let Some(s) = self.seqs.get_mut(&seq) {
            if new_len < s.len {
                s.len = new_len;
                s.conv_dirty = true;
            }
        }
    }

    fn ensure_scratch(&mut self, accel: &WgpuAccel, m: usize, logits_rows: usize, tap_floats: usize) -> Result<()> {
        let need_m = m.max(1);
        let need_lr = logits_rows.max(1);
        if self.s.batch_cap >= need_m
            && self.s.logits_rows_cap >= need_lr
            && self.s.tap_floats_cap >= tap_floats
        {
            return Ok(());
        }
        let new_m = self.s.batch_cap.max(need_m);
        let new_lr = self.s.logits_rows_cap.max(need_lr);
        let new_tap = self.s.tap_floats_cap.max(tap_floats);
        // Verify largest scratch buffers fit `max_single_buf`.
        let max_bytes = [
            (new_lr * self.desc.vocab * 4) as u64,
            (new_m * self.desc.max_dense_inter.max(1) * 4) as u64,
            (new_m * self.desc.max_top_k.max(1) * self.desc.max_expert_inter.max(1) * 4) as u64,
            (new_m * self.kv_out_per_tok * 4) as u64,
            if self.has_shortconv { (new_m * 3 * self.desc.hidden * 4) as u64 } else { 0 },
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        if max_bytes > accel.max_single_buf {
            bail!("GPU-resident scratch ({max_bytes} B) exceeds adapter max buffer ({})", accel.max_single_buf);
        }
        self.s = Scratch::allocate(
            &accel.device,
            &self.desc,
            self.max_kv,
            self.kv_out_per_tok,
            self.conv_total_floats,
            self.has_shortconv,
            new_m,
            new_lr,
            new_tap,
        );
        Ok(())
    }

    fn ensure_seq(&mut self, accel: &WgpuAccel, seq: SeqId, need: usize) -> Result<()> {
        if need > self.max_tokens {
            bail!("context {need} exceeds the GPU KV buffer limit ({} tokens)", self.max_tokens);
        }
        let device = &accel.device;
        let conv_dims = &self.conv_dims;
        let entry = self.seqs.entry(seq).or_insert_with(|| {
            let conv = conv_dims
                .iter()
                .map(|&cd| (cd > 0).then(|| scratch_buf(device, "shortconv_state", cd)))
                .collect();
            GpuSeq { k: vec![], v: vec![], conv, conv_dirty: true, cap: 0, len: 0 }
        });
        if entry.cap >= need {
            return Ok(());
        }
        let new_cap = need.next_power_of_two().max(512).min(self.max_tokens);
        let mk = |d: usize, label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((new_cap * d * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let nk: Vec<wgpu::Buffer> = self.kv_dims.iter().map(|&d| mk(d, "kcache")).collect();
        let nv: Vec<wgpu::Buffer> = self.kv_dims.iter().map(|&d| mk(d, "vcache")).collect();
        if entry.len > 0 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("kv_grow") });
            let mut any_copy = false;
            for (il, &d) in self.kv_dims.iter().enumerate() {
                if d == 0 {
                    continue;
                }
                let bytes = (entry.len * d * 4) as u64;
                enc.copy_buffer_to_buffer(&entry.k[il], 0, &nk[il], 0, bytes);
                enc.copy_buffer_to_buffer(&entry.v[il], 0, &nv[il], 0, bytes);
                any_copy = true;
            }
            if any_copy {
                accel.queue.submit(Some(enc.finish()));
            }
        }
        entry.k = nk;
        entry.v = nv;
        entry.cap = new_cap;
        Ok(())
    }

    /// Forward `tokens` (`m >= 1`, chunked to [`GPU_PREFILL_CHUNK`]) on the GPU in one command
    /// buffer per chunk.
    ///
    /// - When `need_logits && !all_logits`, returns a 1-element `Vec` with the final token's logits.
    /// - When `need_logits && all_logits`, returns all `m` logit rows in order (for `verify_draft`).
    /// - When `tap_layers` is non-empty, also returns `[m, tap_layers.len() * hidden]` fused hidden
    ///   states captured at the input of each layer in `tap_layers` (for DFlash-2 drafting).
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
        tap_layers: &[usize],
    ) -> Result<ForwardOut> {
        if tokens.is_empty() {
            return Ok((vec![], None));
        }
        // Check that all non-lm_head weights are single-chunk when running multi-token `m > 1`.
        if tokens.len() > 1 {
            for l in &self.desc.layers {
                let mut check: Vec<&String> = match &l.mixer {
                    DecodeMixer::Attention { wq, wk, wv, wo, w_attn_gate, .. } => {
                        let mut v = vec![wq, wk, wv, wo];
                        if let Some(g) = w_attn_gate {
                            v.push(g);
                        }
                        v
                    }
                    DecodeMixer::ShortConv { in_proj, out_proj, .. } => vec![in_proj, out_proj],
                };
                if let DecodeFfn::Dense { gate, up, down, .. } = &l.ffn {
                    check.extend([gate, up, down]);
                }
                for name in check {
                    if accel.weights.get(name).is_none_or(|w| w.chunks.len() != 1) {
                        bail!("chunked layer weight {name} requires per-op prefill path");
                    }
                }
            }
        }
        // When verifying draft tokens (`all_logits`) on recurrent ShortConv models, step 1 token
        // per chunk so the host recurrent snapshot table records every intermediate rollback point.
        let max_chunk = if all_logits && self.has_shortconv { 1 } else { GPU_PREFILL_CHUNK };
        let n_taps = tap_layers.len();
        let h = self.desc.hidden;
        let mut all_taps = if n_taps > 0 { Some(vec![0.0f32; tokens.len() * n_taps * h]) } else { None };
        let mut out_logits = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk_len = (tokens.len() - off).min(max_chunk);
            let is_last = off + chunk_len == tokens.len();
            let chunk_need_logits = need_logits && (all_logits || is_last);
            let (chunk_logits, chunk_taps) = self.run_chunk(
                inner,
                accel,
                seq,
                &tokens[off..off + chunk_len],
                start_pos + off,
                chunk_need_logits,
                all_logits,
                tap_layers,
            )?;
            if chunk_need_logits {
                out_logits.extend(chunk_logits);
            }
            if let (Some(dst), Some(src)) = (all_taps.as_mut(), chunk_taps) {
                let row_w = n_taps * h;
                dst[off * row_w..(off + chunk_len) * row_w].copy_from_slice(&src);
            }
            off += chunk_len;
        }
        Ok((out_logits, all_taps))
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
        all_logits: bool,
        tap_layers: &[usize],
    ) -> Result<ForwardOut> {
        let begin = inner.decode_begin_batch(seq, tokens, start_pos)?;
        let m = begin.n_tokens;
        let pos = begin.start_pos;
        let logits_rows = if !need_logits {
            0
        } else if all_logits {
            m
        } else {
            1
        };
        let n_taps = tap_layers.len();
        let tap_floats = m * n_taps * self.desc.hidden;
        self.ensure_scratch(accel, m, logits_rows.max(1), tap_floats)?;
        self.ensure_seq(accel, seq, pos + m)?;

        let queue = &accel.queue;
        let device = &accel.device;
        {
            let gs = self.seqs.get_mut(&seq).unwrap();
            let need_conv_sync = gs.conv_dirty || gs.len != pos;
            gs.len = gs.len.min(pos);
            if gs.len < pos {
                for (il, &d) in self.kv_dims.iter().enumerate() {
                    if d == 0 {
                        continue;
                    }
                    let (k, v) = inner
                        .decode_kv_range(seq, il, gs.len, pos)
                        .context("host KV cache missing for GPU mirror")?;
                    queue.write_buffer(&gs.k[il], (gs.len * d * 4) as u64, bytemuck::cast_slice(k));
                    queue.write_buffer(&gs.v[il], (gs.len * d * 4) as u64, bytemuck::cast_slice(v));
                }
                gs.len = pos;
            }
            if need_conv_sync && self.conv_total_floats > 0 {
                for (il, &cd) in self.conv_dims.iter().enumerate() {
                    if cd == 0 {
                        continue;
                    }
                    if let (Some(buf), Some(host)) = (&gs.conv[il], inner.decode_conv_state(seq, il)) {
                        queue.write_buffer(buf, 0, bytemuck::cast_slice(host));
                    }
                }
                gs.conv_dirty = false;
            }
        }
        queue.write_buffer(&self.s.x, 0, bytemuck::cast_slice(&begin.x));
        queue.write_buffer(&self.s.cos_g, 0, bytemuck::cast_slice(&begin.cos_g));
        queue.write_buffer(&self.s.sin_g, 0, bytemuck::cast_slice(&begin.sin_g));
        queue.write_buffer(&self.s.cos_s, 0, bytemuck::cast_slice(&begin.cos_s));
        queue.write_buffer(&self.s.sin_s, 0, bytemuck::cast_slice(&begin.sin_s));

        let d = &self.desc;
        let s = &self.s;
        let p = &self.pipes;
        let gs = self.seqs.get(&seq).unwrap();
        let hd = d.head_dim;
        let n_qh = d.n_q_heads;
        let q_dim = n_qh * hd;
        let hidden = d.hidden;
        let max_wg = accel.pipelines.max_workgroups_per_dim;
        let kv_total_floats = m * self.kv_out_per_tok;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_forward") });
        {
            let pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_forward"),
                timestamp_writes: None,
            });
            let mut r = Rec { device, queue, params: &self.params, pass, slot: 0, max_wg };
            let pl = &accel.pipelines;

            let rms = |r: &mut Rec,
                       x: &wgpu::Buffer,
                       w: &wgpu::Buffer,
                       out: &wgpu::Buffer,
                       rows: usize,
                       dim: usize,
                       eps: f32| {
                let (gx, gy) = tiled_workgroups(rows as u32, max_wg);
                let prm = RmsNormParams { n_rows: rows as u32, dim: dim as u32, eps, wg_x: gx };
                r.dispatch(&pl.rms_norm, &pl.layout_ro_ro_rw, &[x, w, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
            };
            let copy = |r: &mut Rec,
                        src: &wgpu::Buffer,
                        dst: &wgpu::Buffer,
                        len: usize,
                        src_off: usize,
                        dst_off: usize| {
                let g = r.elem_groups(len);
                let prm =
                    CopyParams { len: len as u32, src_off: src_off as u32, dst_off: dst_off as u32, wg_x: g.0 };
                r.dispatch(&p.copy, &p.l_ro_rw, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
            };
            let matmul = |r: &mut Rec,
                          name: &str,
                          x: &wgpu::Buffer,
                          out: &wgpu::Buffer,
                          n_in: usize,
                          n_out: usize,
                          rows: usize|
             -> Result<()> {
                let w = accel.weights.get(name).context("resident weight missing")?;
                if rows >= GEMM_MIN_ROWS && w.chunks.len() == 1 {
                    if let Some(gemm) = pl.gemm_pipeline(w.ty, n_in) {
                        let n_tiles = (n_out as u32).div_ceil(GEMM_BN);
                        let (gx, gy) = tiled_workgroups(n_tiles, max_wg);
                        let gz = (rows as u32).div_ceil(GEMM_BM);
                        let prm = MatvecParams {
                            n_in: n_in as u32,
                            n_out: n_out as u32,
                            n_rows: rows as u32,
                            out_tile_x: gx,
                        };
                        return r.dispatch(
                            gemm,
                            &pl.layout_ro_ro_rw,
                            &[x, &w.chunks[0].buf, out],
                            bytemuck::bytes_of(&prm),
                            (gx, gy, gz),
                        );
                    }
                }
                let (pipe, rpw) = pl.matvec_pipeline(w.ty).context("no matvec kernel")?;
                if w.chunks.len() == 1 {
                    let (gx, gy) = tiled_workgroups(n_out as u32, max_wg);
                    let prm = MatvecParams {
                        n_in: n_in as u32,
                        n_out: n_out as u32,
                        n_rows: rows as u32,
                        out_tile_x: gx,
                    };
                    return r.dispatch(
                        pipe,
                        &pl.layout_ro_ro_rw,
                        &[x, &w.chunks[0].buf, out],
                        bytemuck::bytes_of(&prm),
                        (gx, gy, (rows as u32).div_ceil(rpw)),
                    );
                }
                // Multi-chunk weight (e.g. LM head exceeding a 128 MiB binding limit).
                if rows == 1 {
                    let mut row_start = 0usize;
                    for c in &w.chunks {
                        let (gx, gy) = tiled_workgroups(c.rows as u32, max_wg);
                        let prm =
                            MatvecParams { n_in: n_in as u32, n_out: c.rows as u32, n_rows: 1, out_tile_x: gx };
                        let out_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: out,
                            offset: (row_start * 4) as u64,
                            size: NonZeroU64::new((c.rows * 4) as u64),
                        });
                        r.dispatch_res(
                            pipe,
                            &pl.layout_ro_ro_rw,
                            vec![x.as_entire_binding(), c.buf.as_entire_binding(), out_res],
                            bytemuck::bytes_of(&prm),
                            (gx, gy, 1),
                        )?;
                        row_start += c.rows;
                    }
                    debug_assert_eq!(row_start, n_out);
                    return Ok(());
                }
                // Multi-row + multi-chunk: evaluate one row at a time via `xf_one` -> `logits_one` -> `out`.
                for ri in 0..rows {
                    copy(r, x, &s.xf_one, n_in, ri * n_in, 0)?;
                    let mut row_start = 0usize;
                    for c in &w.chunks {
                        let (gx, gy) = tiled_workgroups(c.rows as u32, max_wg);
                        let prm =
                            MatvecParams { n_in: n_in as u32, n_out: c.rows as u32, n_rows: 1, out_tile_x: gx };
                        let out_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &s.logits_one,
                            offset: (row_start * 4) as u64,
                            size: NonZeroU64::new((c.rows * 4) as u64),
                        });
                        r.dispatch_res(
                            pipe,
                            &pl.layout_ro_ro_rw,
                            vec![s.xf_one.as_entire_binding(), c.buf.as_entire_binding(), out_res],
                            bytemuck::bytes_of(&prm),
                            (gx, gy, 1),
                        )?;
                        row_start += c.rows;
                    }
                    copy(r, &s.logits_one, out, n_out, 0, ri * n_out)?;
                }
                Ok(())
            };
            let add = |r: &mut Rec, a: &wgpu::Buffer, b: &wgpu::Buffer, len: usize| {
                let g = r.elem_groups(len);
                let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                r.dispatch(&p.add, &p.l_rw_ro, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
            };
            let mul_mat_id = |r: &mut Rec,
                              bank_name: &str,
                              x: &wgpu::Buffer,
                              jobs: &wgpu::Buffer,
                              out: &wgpu::Buffer,
                              n_groups: usize|
             -> Result<()> {
                let bank = accel.expert_banks.get(bank_name).context("resident expert bank missing")?;
                let pipe = pl.moe.mul_mat_id_pipeline(bank.ty).context("no mul_mat_id pipeline")?;
                let (gx, gy) = tiled_workgroups(bank.n_out as u32, max_wg);
                let prm = MulMatIdParams {
                    n_in: bank.n_in as u32,
                    n_out: bank.n_out as u32,
                    n_groups: n_groups as u32,
                    out_tile_x: gx,
                    exp_stride_bytes: bank.exp_stride_bytes as u32,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                r.dispatch(
                    pipe,
                    &pl.layout_ro3_rw,
                    &[x, &bank.chunks[0], jobs, out],
                    bytemuck::bytes_of(&prm),
                    (gx, gy, n_groups as u32),
                )
            };

            let mut kv_off = 0usize;
            for (il, l) in d.layers.iter().enumerate() {
                // Capture DFlash-2 hidden taps at layer input (`[m, n_taps, hidden]` layout).
                for (ti_idx, &tl) in tap_layers.iter().enumerate() {
                    if tl == il {
                        for ri in 0..m {
                            copy(&mut r, &s.x, &s.tap_out, hidden, ri * hidden, (ri * n_taps + ti_idx) * hidden)?;
                        }
                    }
                }

                let lb = &self.layers[il];
                rms(&mut r, &s.x, &lb.attn_norm, &s.xn, m, hidden, d.eps)?;
                match &l.mixer {
                    DecodeMixer::Attention {
                        wq,
                        wk,
                        wv,
                        wo,
                        w_attn_gate,
                        n_kv_heads,
                        use_rope,
                        swa,
                        window,
                        ..
                    } => {
                        let kv_dim = *n_kv_heads * hd;
                        matmul(&mut r, wq, &s.xn, &s.q, hidden, q_dim, m)?;
                        matmul(&mut r, wk, &s.xn, &s.k, hidden, kv_dim, m)?;
                        matmul(&mut r, wv, &s.xn, &s.v, hidden, kv_dim, m)?;
                        if let Some(wg) = w_attn_gate {
                            matmul(&mut r, wg, &s.xn, &s.g, hidden, q_dim, m)?;
                        }
                        let cur_q = if let Some(w) = &lb.q_norm {
                            rms(&mut r, &s.q, w, &s.qn, m * n_qh, hd, d.eps)?;
                            &s.qn
                        } else {
                            &s.q
                        };
                        let cur_k = if let Some(w) = &lb.k_norm {
                            rms(&mut r, &s.k, w, &s.kn, m * *n_kv_heads, hd, d.eps)?;
                            &s.kn
                        } else {
                            &s.k
                        };
                        if *use_rope {
                            let (cos, sin) = if *swa { (&s.cos_s, &s.sin_s) } else { (&s.cos_g, &s.sin_g) };
                            let half = d.rope_dim / 2;
                            for (buf, heads) in [(cur_q, n_qh), (cur_k, *n_kv_heads)] {
                                let total = m * heads * half;
                                let g = r.elem_groups(total);
                                let prm = RopeParams {
                                    n_tokens: m as u32,
                                    n_heads: heads as u32,
                                    head_dim: hd as u32,
                                    rope_dim: d.rope_dim as u32,
                                    neox: d.rope_neox as u32,
                                    wg_x: g.0,
                                    _p1: 0,
                                    _p2: 0,
                                };
                                r.dispatch(
                                    &pl.rope,
                                    &pl.layout_rw_ro_ro,
                                    &[buf, cos, sin],
                                    bytemuck::bytes_of(&prm),
                                    (g.0, g.1, 1),
                                )?;
                            }
                        }
                        let kv_span = m * kv_dim;
                        copy(&mut r, cur_k, &gs.k[il], kv_span, 0, pos * kv_dim)?;
                        copy(&mut r, &s.v, &gs.v[il], kv_span, 0, pos * kv_dim)?;
                        copy(&mut r, cur_k, &s.kv_out, kv_span, 0, kv_off)?;
                        copy(&mut r, &s.v, &s.kv_out, kv_span, 0, kv_off + kv_span)?;
                        kv_off += 2 * kv_span;

                        if m == 1 {
                            let len = pos + 1;
                            let k_start = window.map_or(0, |w| pos.saturating_sub(w.saturating_sub(1)));
                            let prm = AttnParams {
                                n_qh: n_qh as u32,
                                n_kvh: *n_kv_heads as u32,
                                hd: hd as u32,
                                len: len as u32,
                                k_start: k_start as u32,
                                scale: d.attn_scale,
                                softcap: d.attn_softcap,
                                _p: 0,
                            };
                            r.dispatch(
                                &p.attn,
                                &p.l_attn,
                                &[cur_q, &gs.k[il], &gs.v[il], &s.attn],
                                bytemuck::bytes_of(&prm),
                                (n_qh as u32, 1, 1),
                            )?;
                        } else {
                            let prm = PrefillAttnParams {
                                n_qh: n_qh as u32,
                                n_kvh: *n_kv_heads as u32,
                                hd: hd as u32,
                                n_tokens: m as u32,
                                start_pos: pos as u32,
                                window: window.unwrap_or(0) as u32,
                                scale: d.attn_scale,
                                softcap: d.attn_softcap,
                            };
                            r.dispatch(
                                &pl.attn_prefill,
                                &pl.layout_ro3_rw,
                                &[cur_q, &gs.k[il], &gs.v[il], &s.attn],
                                bytemuck::bytes_of(&prm),
                                (n_qh as u32, m as u32, 1),
                            )?;
                        }
                        if w_attn_gate.is_some() {
                            let len = m * q_dim;
                            let g = r.elem_groups(len);
                            let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                            r.dispatch(
                                &p.sigmoid_mul,
                                &p.l_rw_ro,
                                &[&s.attn, &s.g],
                                bytemuck::bytes_of(&prm),
                                (g.0, g.1, 1),
                            )?;
                        }
                        matmul(&mut r, wo, &s.attn, &s.o, q_dim, hidden, m)?;
                    }
                    DecodeMixer::ShortConv { in_proj, out_proj, l_cache, .. } => {
                        matmul(&mut r, in_proj, &s.xn, &s.sc_bcx, hidden, 3 * hidden, m)?;
                        let conv_w = lb.conv_w.as_ref().context("missing shortconv_w buffer")?;
                        let conv_b = lb.conv_b.as_ref().unwrap_or(&self.dummy_bias);
                        let state_buf = gs.conv[il].as_ref().unwrap_or(&self.dummy_bias);
                        let sc_prm = ShortConvParams {
                            hidden: hidden as u32,
                            n_tokens: m as u32,
                            l_cache: *l_cache as u32,
                            has_bias: u32::from(lb.conv_b.is_some()),
                        };
                        r.dispatch(
                            &p.shortconv,
                            &p.l_shortconv,
                            &[&s.sc_bcx, conv_w, conv_b, state_buf, &s.sc_y],
                            bytemuck::bytes_of(&sc_prm),
                            ((hidden as u32).div_ceil(256), 1, 1),
                        )?;
                        matmul(&mut r, out_proj, &s.sc_y, &s.o, hidden, hidden, m)?;
                    }
                }
                if let Some(w) = &lb.post_attn_norm {
                    rms(&mut r, &s.o, w, &s.on, m, hidden, d.post_norm_eps)?;
                    add(&mut r, &s.x, &s.on, m * hidden)?;
                } else {
                    add(&mut r, &s.x, &s.o, m * hidden)?;
                }

                rms(&mut r, &s.x, &lb.ffn_norm, &s.xn, m, hidden, d.eps)?;
                match &l.ffn {
                    DecodeFfn::Dense { gate, up, down, inter } => {
                        matmul(&mut r, gate, &s.xn, &s.fg, hidden, *inter, m)?;
                        matmul(&mut r, up, &s.xn, &s.fu, hidden, *inter, m)?;
                        let act_len = m * *inter;
                        let g = r.elem_groups(act_len);
                        let prm = ElemParams { len: act_len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                        let pipe = if d.gelu { &pl.gelu_mul } else { &pl.silu_mul };
                        r.dispatch(
                            pipe,
                            &pl.layout_ro_ro_rw,
                            &[&s.fg, &s.fu, &s.fm],
                            bytemuck::bytes_of(&prm),
                            (g.0, g.1, 1),
                        )?;
                        matmul(&mut r, down, &s.fm, &s.fo, *inter, hidden, m)?;
                    }
                    DecodeFfn::Moe {
                        router,
                        n_experts,
                        top_k,
                        gate_exps,
                        up_exps,
                        down_exps,
                        expert_inter,
                        shared,
                        ..
                    } => {
                        let n_slots = m * *top_k;
                        // 1. Router matmul -> [m, n_experts]
                        matmul(&mut r, router, &s.xn, &s.moe_logits, hidden, *n_experts, m)?;
                        // 2. GPU top-k routing -> route_out[m * top_k * 2]
                        let r_prm = MoeRouteParams {
                            n_tokens: m as u32,
                            n_experts: *n_experts as u32,
                            top_k: *top_k as u32,
                            use_sigmoid: u32::from(d.moe_use_sigmoid),
                            norm_weights: u32::from(d.moe_norm_weights),
                            has_bias: u32::from(lb.router_bias.is_some()),
                            weights_scale: d.expert_weights_scale,
                            _p: 0,
                        };
                        let bias_buf = lb.router_bias.as_ref().unwrap_or(&self.dummy_bias);
                        r.dispatch(
                            &pl.moe.route,
                            &pl.layout_ro_ro_rw,
                            &[&s.moe_logits, bias_buf, &s.moe_route],
                            bytemuck::bytes_of(&r_prm),
                            (m as u32, 1, 1),
                        )?;
                        // 3. Pack gate/up job table on GPU & run single-dispatch MUL_MAT_ID for gate + up
                        let pj0 = MoePackJobsParams { n_tokens: m as u32, top_k: *top_k as u32, mode: 0, _p: 0 };
                        r.dispatch(
                            &pl.moe.pack_jobs,
                            &pl.moe.layout_ro_rw,
                            &[&s.moe_route, &s.moe_jobs],
                            bytemuck::bytes_of(&pj0),
                            ((n_slots as u32).div_ceil(64), 1, 1),
                        )?;
                        mul_mat_id(&mut r, gate_exps, &s.xn, &s.moe_jobs, &s.moe_fg, n_slots)?;
                        mul_mat_id(&mut r, up_exps, &s.xn, &s.moe_jobs, &s.moe_fu, n_slots)?;
                        // 4. Fused gated activation over all n_slots * expert_inter elements
                        let act_len = n_slots * *expert_inter;
                        let g = r.elem_groups(act_len);
                        let aprm = ElemParams { len: act_len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                        let pipe = if d.gelu { &pl.gelu_mul } else { &pl.silu_mul };
                        r.dispatch(
                            pipe,
                            &pl.layout_ro_ro_rw,
                            &[&s.moe_fg, &s.moe_fu, &s.moe_fm],
                            bytemuck::bytes_of(&aprm),
                            (g.0, g.1, 1),
                        )?;
                        // 5. Pack down job table & run single-dispatch MUL_MAT_ID for down
                        let pj1 = MoePackJobsParams { n_tokens: m as u32, top_k: *top_k as u32, mode: 1, _p: 0 };
                        r.dispatch(
                            &pl.moe.pack_jobs,
                            &pl.moe.layout_ro_rw,
                            &[&s.moe_route, &s.moe_jobs],
                            bytemuck::bytes_of(&pj1),
                            ((n_slots as u32).div_ceil(64), 1, 1),
                        )?;
                        mul_mat_id(&mut r, down_exps, &s.moe_fm, &s.moe_jobs, &s.moe_fd, n_slots)?;
                        // 6. Weighted combine over top_k into `s.fo`
                        let comb_len = m * hidden;
                        let cg = r.elem_groups(comb_len);
                        let cprm = MoeCombineParams {
                            n_tokens: m as u32,
                            hidden: hidden as u32,
                            top_k: *top_k as u32,
                            wg_x: cg.0,
                        };
                        r.dispatch(
                            &pl.moe.combine,
                            &pl.layout_ro_ro_rw,
                            &[&s.moe_fd, &s.moe_route, &s.fo],
                            bytemuck::bytes_of(&cprm),
                            (cg.0, cg.1, 1),
                        )?;
                        // 7. Optional shared expert added into `s.fo`
                        if let Some((sg, su, sd, s_inter)) = shared {
                            matmul(&mut r, sg, &s.xn, &s.fg, hidden, *s_inter, m)?;
                            matmul(&mut r, su, &s.xn, &s.fu, hidden, *s_inter, m)?;
                            let slen = m * *s_inter;
                            let sg_wg = r.elem_groups(slen);
                            let sprm = ElemParams { len: slen as u32, wg_x: sg_wg.0, _p1: 0, _p2: 0 };
                            r.dispatch(
                                pipe,
                                &pl.layout_ro_ro_rw,
                                &[&s.fg, &s.fu, &s.fm],
                                bytemuck::bytes_of(&sprm),
                                (sg_wg.0, sg_wg.1, 1),
                            )?;
                            matmul(&mut r, sd, &s.fm, &s.moe_shared_fo, *s_inter, hidden, m)?;
                            add(&mut r, &s.fo, &s.moe_shared_fo, m * hidden)?;
                        }
                    }
                }
                if let Some(w) = &lb.post_ffn_norm {
                    rms(&mut r, &s.fo, w, &s.fon, m, hidden, d.post_norm_eps)?;
                    add(&mut r, &s.x, &s.fon, m * hidden)?;
                } else {
                    add(&mut r, &s.x, &s.fo, m * hidden)?;
                }
            }

            // Optional tap after the final layer (if `tap_layers` includes `n_layers`).
            for (ti_idx, &tl) in tap_layers.iter().enumerate() {
                if tl == d.layers.len() {
                    for ri in 0..m {
                        copy(&mut r, &s.x, &s.tap_out, hidden, ri * hidden, (ri * n_taps + ti_idx) * hidden)?;
                    }
                }
            }

            if logits_rows > 0 {
                if all_logits {
                    rms(&mut r, &s.x, &self.out_norm, &s.xf, m, hidden, d.eps)?;
                } else if m == 1 {
                    rms(&mut r, &s.x, &self.out_norm, &s.xf, 1, hidden, d.eps)?;
                } else {
                    copy(&mut r, &s.x, &s.xf_in, hidden, (m - 1) * hidden, 0)?;
                    rms(&mut r, &s.xf_in, &self.out_norm, &s.xf, 1, hidden, d.eps)?;
                }
                matmul(&mut r, &d.lm_head, &s.xf, &s.logits, hidden, d.vocab, logits_rows)?;
                if (d.logit_scale - 1.0).abs() > f32::EPSILON || d.final_softcap > 0.0 {
                    let len = logits_rows * d.vocab;
                    let g = r.elem_groups(len);
                    let prm = ScaleParams { len: len as u32, wg_x: g.0, scale: d.logit_scale, cap: d.final_softcap };
                    r.dispatch(&p.scale_softcap, &p.l_rw, &[&s.logits], bytemuck::bytes_of(&prm), (g.0, g.1, 1))?;
                }
            }
        }

        let logits_floats = logits_rows * d.vocab;
        let conv_total_floats = self.conv_total_floats;
        if logits_floats > 0 {
            enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (logits_floats * 4) as u64);
        }
        if kv_total_floats > 0 {
            enc.copy_buffer_to_buffer(&s.kv_out, 0, &s.staging_kv, 0, (kv_total_floats * 4) as u64);
        }
        if conv_total_floats > 0 {
            let mut coff = 0u64;
            for (il, &cd) in self.conv_dims.iter().enumerate() {
                if cd == 0 {
                    continue;
                }
                if let Some(buf) = &gs.conv[il] {
                    let bytes = (cd * 4) as u64;
                    enc.copy_buffer_to_buffer(buf, 0, &s.conv_out, coff, bytes);
                    coff += bytes;
                }
            }
            enc.copy_buffer_to_buffer(&s.conv_out, 0, &s.staging_conv, 0, (conv_total_floats * 4) as u64);
        }
        if tap_floats > 0 {
            enc.copy_buffer_to_buffer(&s.tap_out, 0, &s.staging_tap, 0, (tap_floats * 4) as u64);
        }
        queue.submit(Some(enc.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        let mut pending = 0usize;
        if logits_floats > 0 {
            let tx = tx.clone();
            s.staging_logits.slice(..(logits_floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(("logits", res));
            });
            pending += 1;
        }
        if kv_total_floats > 0 {
            let tx = tx.clone();
            s.staging_kv.slice(..(kv_total_floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(("kv", res));
            });
            pending += 1;
        }
        if conv_total_floats > 0 {
            let tx = tx.clone();
            s.staging_conv.slice(..(conv_total_floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(("conv", res));
            });
            pending += 1;
        }
        if tap_floats > 0 {
            let tx = tx.clone();
            s.staging_tap.slice(..(tap_floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(("tap", res));
            });
            pending += 1;
        }
        device.poll(wgpu::Maintain::Wait);
        for _ in 0..pending {
            let (name, res) = rx.recv().context("wgpu map channel closed")?;
            res.with_context(|| format!("mapping {name} readback"))?;
        }
        let logits_vec = if logits_floats > 0 {
            let raw: Vec<f32> = bytemuck::cast_slice(
                &s.staging_logits.slice(..(logits_floats * 4) as u64).get_mapped_range(),
            )
            .to_vec();
            s.staging_logits.unmap();
            raw.chunks_exact(d.vocab).map(|c| c.to_vec()).collect()
        } else {
            vec![]
        };
        let kv_rows = if kv_total_floats > 0 {
            let v: Vec<f32> = bytemuck::cast_slice(
                &s.staging_kv.slice(..(kv_total_floats * 4) as u64).get_mapped_range(),
            )
            .to_vec();
            s.staging_kv.unmap();
            v
        } else {
            vec![]
        };
        let conv_rows = if conv_total_floats > 0 {
            let v: Vec<f32> = bytemuck::cast_slice(
                &s.staging_conv.slice(..(conv_total_floats * 4) as u64).get_mapped_range(),
            )
            .to_vec();
            s.staging_conv.unmap();
            v
        } else {
            vec![]
        };
        if kv_total_floats > 0 || conv_total_floats > 0 {
            inner.decode_finish_batch(seq, pos, m, &kv_rows, &conv_rows);
        }
        let tap_vec = if tap_floats > 0 {
            let raw: Vec<f32> = bytemuck::cast_slice(
                &s.staging_tap.slice(..(tap_floats * 4) as u64).get_mapped_range(),
            )
            .to_vec();
            s.staging_tap.unmap();
            Some(raw)
        } else {
            None
        };
        self.seqs.get_mut(&seq).unwrap().len = pos + m;
        Ok((logits_vec, tap_vec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_kernels_parse_and_validate_with_naga() {
        for (name, src) in [
            ("ATTN_DECODE_WGSL", ATTN_DECODE_WGSL),
            ("SHORTCONV_WGSL", SHORTCONV_WGSL),
            ("COPY_WGSL", COPY_WGSL),
            ("ADD_WGSL", ADD_WGSL),
            ("SIGMOID_MUL_WGSL", SIGMOID_MUL_WGSL),
            ("SCALE_SOFTCAP_WGSL", SCALE_SOFTCAP_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));
        }
    }
}
