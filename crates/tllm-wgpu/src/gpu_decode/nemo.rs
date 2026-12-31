//! GPU-resident single-command-buffer forward pass for NemoChonk (`nemochonk`; CPU reference: `cpu/nemochonk.rs`).
//!
//! One decode token, prefill chunk or verify batch is recorded into one compute pass:
//!
//! * three-stream hyper-connections: one fused kernel ([`NEMO_HC_WGSL`]) applies the *previous* block's write
//!   (`stream_j <- sum_i mix[j][i] * stream_i + write[j] * update`) and the next block's read
//!   (`rms_norm(sum_i w[i] * stream_i)`), optionally two reads at once (the attention read plus the MoE
//!   "shortcut" read), so a block boundary costs one dispatch instead of four,
//! * Gated DeltaProduct layers on Dory2.0's fused conv / Gram / scan kernels (or its generic DeltaNet chain when the
//!   fused kernels do not cover the geometry, e.g. `dk = 128`),
//! * NoPE MQA attention on the MiMo sink / window kernel (no sink, no window),
//! * the squared-ReLU dense FFN and the latent MoE (router + job tables from the Nemotron-H fusions, expert-grouped
//!   `mul_mat_id` for batches, latent down / up projections around the routed experts, shared expert),
//! * the hyper-connection head read, LM head and optional GPU sampling.
//!
//! Like the Qwen4 graph the GPU copy of the KV / recurrent state is authoritative (no per-step readback);
//! `truncate_seq` restores a per-token verify checkpoint when one covers the point, else replays the recorded tokens.

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;

use super::dory::{DoryPipes, GdpGeom, GdpScales};
use super::mimo::MimoPipes;
use super::nemh::NemhPipes;
use super::{
    check_kquant_align, f32_buf, prefill_chunk, scratch_buf, staging_buf, CopyParams, DnConvParams, DnL2Params,
    DnNormParams, DnStepParams, Pipes, Rec, ScaleParams, PARAM_SLOT, PARAM_SLOTS,
};
use crate::backend::WgpuAccel;
use crate::cpu::{CpuGgufBackend, InkWRef, NemoDesc, NemoFfnDesc, NemoMixDesc, HC_FLOATS};
use crate::expert_arena::{arena_route, arena_wave_load, read_seg, ExpertArenaStats, MoeCache};
use crate::gpu_sample::{GpuSampler, SampleReq};
use crate::moe_shaders::{MoePackJobsParams, MoeRouteParams, MulMatIdParams};
use crate::shaders::{tiled_workgroups, ElemParams, MatvecParams, RmsNormParams, GEMM_BM, GEMM_MIN_ROWS};

const N_STREAM: usize = 3;
/// Floats per layer in the packed hyper-connection table: attention HC, FFN HC, `hc_moe_read`.
const LAYER_HC: usize = 2 * HC_FLOATS + N_STREAM;
const RELU_CLAMP: f32 = 16.0;

/// Expand the embedding `x[t][h]` into the three streams `streams[t][s][h]`.
pub const NEMO_EXPAND_WGSL: &str = r#"
struct Params {
    len: u32,
    h: u32,
    wg_x: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> streams: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.len) {
        return;
    }
    let t = i / p.h;
    let d = i % p.h;
    let v = x[i];
    let b = t * 3u * p.h + d;
    streams[b] = v;
    streams[b + p.h] = v;
    streams[b + 2u * p.h] = v;
}
"#;

/// Hyper-connection write + read, one workgroup per token. `hcw` holds `[read (3) | write (3) | mix (3x3)]` blocks.
///   flags bit 0: apply the write of the block at `w_off` with the update `upd` first (in place on `streams`),
///   bit 1: `out1 = rms_norm(sum_s hcw[r1_off + s] * stream_s) * nw1`, bit 2: the same into `out2` for `r2_off`.
pub const NEMO_HC_WGSL: &str = r#"
struct Params {
    h: u32,
    eps: f32,
    flags: u32,
    w_off: u32,
    r1_off: u32,
    r2_off: u32,
    n_tok: u32,
    tok0: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> streams: array<f32>;
@group(0) @binding(2) var<storage, read> upd: array<f32>;
@group(0) @binding(3) var<storage, read> hcw: array<f32>;
@group(0) @binding(4) var<storage, read> nw1: array<f32>;
@group(0) @binding(5) var<storage, read_write> out1: array<f32>;
@group(0) @binding(6) var<storage, read> nw2: array<f32>;
@group(0) @binding(7) var<storage, read_write> out2: array<f32>;

var<workgroup> red1: array<f32, 256>;
var<workgroup> red2: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tok = wg.x + p.tok0;
    if (tok >= p.n_tok) {
        return;
    }
    let tid = lid.x;
    let h = p.h;
    let base = tok * 3u * h;
    let do_w = (p.flags & 1u) != 0u;
    let do1 = (p.flags & 2u) != 0u;
    let do2 = (p.flags & 4u) != 0u;
    let w0 = hcw[p.w_off + 3u];
    let w1 = hcw[p.w_off + 4u];
    let w2 = hcw[p.w_off + 5u];
    let m00 = hcw[p.w_off + 6u];
    let m01 = hcw[p.w_off + 7u];
    let m02 = hcw[p.w_off + 8u];
    let m10 = hcw[p.w_off + 9u];
    let m11 = hcw[p.w_off + 10u];
    let m12 = hcw[p.w_off + 11u];
    let m20 = hcw[p.w_off + 12u];
    let m21 = hcw[p.w_off + 13u];
    let m22 = hcw[p.w_off + 14u];
    let a0w = hcw[p.r1_off];
    let a1w = hcw[p.r1_off + 1u];
    let a2w = hcw[p.r1_off + 2u];
    let b0w = hcw[p.r2_off];
    let b1w = hcw[p.r2_off + 1u];
    let b2w = hcw[p.r2_off + 2u];

    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    for (var i: u32 = tid; i < h; i = i + 256u) {
        var a0 = streams[base + i];
        var a1 = streams[base + h + i];
        var a2 = streams[base + 2u * h + i];
        if (do_w) {
            let u = upd[tok * h + i];
            let n0 = w0 * u + m00 * a0 + m01 * a1 + m02 * a2;
            let n1 = w1 * u + m10 * a0 + m11 * a1 + m12 * a2;
            let n2 = w2 * u + m20 * a0 + m21 * a1 + m22 * a2;
            streams[base + i] = n0;
            streams[base + h + i] = n1;
            streams[base + 2u * h + i] = n2;
            a0 = n0;
            a1 = n1;
            a2 = n2;
        }
        if (do1) {
            let r = a0w * a0 + a1w * a1 + a2w * a2;
            s1 = s1 + r * r;
        }
        if (do2) {
            let r = b0w * a0 + b1w * a1 + b2w * a2;
            s2 = s2 + r * r;
        }
    }
    red1[tid] = s1;
    red2[tid] = s2;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (tid < off) {
            red1[tid] = red1[tid] + red1[tid + off];
            red2[tid] = red2[tid] + red2[tid + off];
        }
        workgroupBarrier();
    }
    let inv1 = inverseSqrt(red1[0] / f32(h) + p.eps);
    let inv2 = inverseSqrt(red2[0] / f32(h) + p.eps);
    for (var i: u32 = tid; i < h; i = i + 256u) {
        let a0 = streams[base + i];
        let a1 = streams[base + h + i];
        let a2 = streams[base + 2u * h + i];
        if (do1) {
            out1[tok * h + i] = (a0w * a0 + a1w * a1 + a2w * a2) * inv1 * nw1[i];
        }
        if (do2) {
            out2[tok * h + i] = (b0w * a0 + b1w * a1 + b2w * a2) * inv2 * nw2[i];
        }
    }
}
"#;

/// Clamped squared ReLU `relu(c * tanh(x / c))^2` over two buffers at once (`a[0..len_a]`, `b[0..len_b]`).
pub const NEMO_RELU2C_WGSL: &str = r#"
struct Params {
    len_a: u32,
    len_b: u32,
    wg_x: u32,
    clamp: f32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> b: array<f32>;

fn act(x: f32, c: f32) -> f32 {
    let t = max(c * tanh(x / c), 0.0);
    return t * t;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i < p.len_a) {
        a[i] = act(a[i], p.clamp);
    } else if (i - p.len_a < p.len_b) {
        let j = i - p.len_a;
        b[j] = act(b[j], p.clamp);
    }
}
"#;

/// LayerNorm with weight and bias, one workgroup per row.
pub const NEMO_LN_WGSL: &str = r#"
struct Params {
    dim: u32,
    eps: f32,
    n_rows: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    if (row >= p.n_rows) {
        return;
    }
    let tid = lid.x;
    let base = row * p.dim;
    var s: f32 = 0.0;
    for (var i: u32 = tid; i < p.dim; i = i + 128u) {
        s = s + x[base + i];
    }
    red[tid] = s;
    workgroupBarrier();
    for (var off: u32 = 64u; off > 0u; off = off >> 1u) {
        if (tid < off) {
            red[tid] = red[tid] + red[tid + off];
        }
        workgroupBarrier();
    }
    let mean = red[0] / f32(p.dim);
    workgroupBarrier();
    var v: f32 = 0.0;
    for (var i: u32 = tid; i < p.dim; i = i + 128u) {
        let d = x[base + i] - mean;
        v = v + d * d;
    }
    red[tid] = v;
    workgroupBarrier();
    for (var off: u32 = 64u; off > 0u; off = off >> 1u) {
        if (tid < off) {
            red[tid] = red[tid] + red[tid + off];
        }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(p.dim) + p.eps);
    for (var i: u32 = tid; i < p.dim; i = i + 128u) {
        out[base + i] = (x[base + i] - mean) * inv * w[i] + b[i];
    }
}
"#;

/// Lightning indexer scores `s[t][j] = sum_h w[t][h] * relu(q[t][h] . key[j])` for `j <= pos0 + t` (the `w` row is
/// pre-scaled). One workgroup per (128 keys, token); the token's queries are staged in shared memory.
pub const NEMO_IDX_SCORE_WGSL: &str = r#"
struct Params {
    heads: u32,
    dim: u32,
    pos0: u32,
    stride: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> iq: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> iw: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
var<workgroup> qs: array<f32, 4096>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tok = wg.y;
    let tid = lid.x;
    let hd = p.heads * p.dim;
    for (var i: u32 = tid; i < hd; i = i + 128u) {
        qs[i] = iq[tok * hd + i];
    }
    workgroupBarrier();
    let j = wg.x * 128u + tid;
    let len = p.pos0 + tok + 1u;
    if (j >= len) {
        return;
    }
    let kb = j * p.dim;
    var sc: f32 = 0.0;
    for (var h: u32 = 0u; h < p.heads; h = h + 1u) {
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < p.dim; d = d + 1u) {
            dot = dot + qs[h * p.dim + d] * keys[kb + d];
        }
        sc = sc + max(dot, 0.0) * iw[tok * p.heads + h];
    }
    scores[tok * p.stride + j] = sc;
}
"#;

/// Top-k selection per token by bisection on the order-preserving integer image of the scores (exact K-th value),
/// then a gather of the strictly larger entries plus enough ties. Tokens with `len <= k` select every position.
pub const NEMO_IDX_SELECT_WGSL: &str = r#"
struct Params {
    k: u32,
    stride: u32,
    pos0: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read_write> sel: array<u32>;
var<workgroup> red: array<u32, 256>;
var<workgroup> cnt_gt: atomic<u32>;
var<workgroup> cnt_eq: atomic<u32>;

fn okey(f: f32) -> u32 {
    let b = bitcast<u32>(f);
    return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tok = wg.x;
    let tid = lid.x;
    let len = p.pos0 + tok + 1u;
    let sb = tok * p.stride;
    let ob = tok * p.k;
    if (len <= p.k) {
        for (var j: u32 = tid; j < len; j = j + 256u) {
            sel[ob + j] = j;
        }
        return;
    }
    var t: u32 = 0u;
    for (var bit: i32 = 31; bit >= 0; bit = bit - 1) {
        let cand = t | (1u << u32(bit));
        var c: u32 = 0u;
        for (var j: u32 = tid; j < len; j = j + 256u) {
            if (okey(scores[sb + j]) >= cand) {
                c = c + 1u;
            }
        }
        red[tid] = c;
        workgroupBarrier();
        for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
            if (tid < off) {
                red[tid] = red[tid] + red[tid + off];
            }
            workgroupBarrier();
        }
        if (red[0] >= p.k) {
            t = cand;
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        atomicStore(&cnt_gt, 0u);
        atomicStore(&cnt_eq, 0u);
    }
    workgroupBarrier();
    for (var j: u32 = tid; j < len; j = j + 256u) {
        if (okey(scores[sb + j]) > t) {
            let at = atomicAdd(&cnt_gt, 1u);
            sel[ob + at] = j;
        }
    }
    workgroupBarrier();
    let n_gt = atomicLoad(&cnt_gt);
    for (var j: u32 = tid; j < len; j = j + 256u) {
        if (okey(scores[sb + j]) == t) {
            let at = n_gt + atomicAdd(&cnt_eq, 1u);
            if (at < p.k) {
                sel[ob + at] = j;
            }
        }
    }
}
"#;

/// MQA attention over the positions selected by the indexer (`sel[tok][0..min(len, k)]`), NoPE, one KV head.
pub const NEMO_SPARSE_ATTN_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    hd: u32,
    pos0: u32,
    k_sel: u32,
    scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read> sel: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
var<workgroup> qs: array<f32, 256>;
var<workgroup> sc: array<f32, 128>;
var<workgroup> sp: array<u32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let tok = wg.y;
    let t = lid.x;
    let hd = p.hd;
    let len = p.pos0 + tok + 1u;
    let n_sel = min(len, p.k_sel);
    for (var d: u32 = t; d < hd; d = d + 128u) {
        qs[d] = q[(tok * p.n_qh + h) * hd + d];
    }
    workgroupBarrier();
    var m: f32 = -3.0e38;
    var l: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var start: u32 = 0u;
    loop {
        if (start >= n_sel) {
            break;
        }
        let n = min(128u, n_sel - start);
        var s: f32 = -3.0e38;
        if (t < n) {
            let pos = sel[tok * p.k_sel + start + t];
            sp[t] = pos;
            var dot_acc: f32 = 0.0;
            for (var d: u32 = 0u; d < hd; d = d + 1u) {
                dot_acc = dot_acc + qs[d] * kc[pos * hd + d];
            }
            s = dot_acc * p.scale;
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
            let pw = exp(sc[j] - bm);
            l = l + pw;
            let vb = sp[j] * hd;
            if (t < hd) {
                acc0 = acc0 + pw * vc[vb + t];
            }
            if (t + 128u < hd) {
                acc1 = acc1 + pw * vc[vb + t + 128u];
            }
        }
        m = bm;
        workgroupBarrier();
        start = start + 128u;
    }
    let inv = 1.0 / max(l, 1.0e-30);
    let ob = (tok * p.n_qh + h) * hd;
    if (t < hd) {
        out[ob + t] = acc0 * inv;
    }
    if (t + 128u < hd) {
        out[ob + t + 128u] = acc1 * inv;
    }
}
"#;

fn layout(device: &wgpu::Device, label: &str, spec: &str) -> wgpu::BindGroupLayout {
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
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
}

fn make_pipe(device: &wgpu::Device, label: &str, wgsl: &str, l: &wgpu::BindGroupLayout) -> wgpu::ComputePipeline {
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
}

struct NemoPipes {
    expand: wgpu::ComputePipeline,
    hc: wgpu::ComputePipeline,
    relu2c: wgpu::ComputePipeline,
    ln: wgpu::ComputePipeline,
    idx_score: wgpu::ComputePipeline,
    idx_select: wgpu::ComputePipeline,
    sparse: wgpu::ComputePipeline,
    l_ln: wgpu::BindGroupLayout,
    l_idx_score: wgpu::BindGroupLayout,
    l_idx_select: wgpu::BindGroupLayout,
    l_sparse: wgpu::BindGroupLayout,
    l_expand: wgpu::BindGroupLayout,
    l_hc: wgpu::BindGroupLayout,
    l_relu2c: wgpu::BindGroupLayout,
}

impl NemoPipes {
    fn names(&self, out: &mut HashMap<usize, String>) {
        let mut add = |p: &wgpu::ComputePipeline, n: &str| {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        };
        add(&self.expand, "nemo/expand");
        add(&self.hc, "nemo/hyper_conn");
        add(&self.relu2c, "nemo/relu2");
        add(&self.ln, "nemo/layernorm");
        add(&self.idx_score, "nemo/idx_score");
        add(&self.idx_select, "nemo/idx_select");
        add(&self.sparse, "nemo/sparse_attn");
    }

    fn new(device: &wgpu::Device) -> Self {
        let l_expand = layout(device, "nemo-expand", "rw");
        let l_hc = layout(device, "nemo-hc", "wrrrwrw");
        let l_relu2c = layout(device, "nemo-relu2c", "ww");
        let l_ln = layout(device, "nemo-ln", "rrrw");
        let l_idx_score = layout(device, "nemo-idx-score", "rrrw");
        let l_idx_select = layout(device, "nemo-idx-select", "rw");
        let l_sparse = layout(device, "nemo-sparse", "rrrrw");
        Self {
            ln: make_pipe(device, "nemo-ln", NEMO_LN_WGSL, &l_ln),
            idx_score: make_pipe(device, "nemo-idx-score", NEMO_IDX_SCORE_WGSL, &l_idx_score),
            idx_select: make_pipe(device, "nemo-idx-select", NEMO_IDX_SELECT_WGSL, &l_idx_select),
            sparse: make_pipe(device, "nemo-sparse", NEMO_SPARSE_ATTN_WGSL, &l_sparse),
            l_ln,
            l_idx_score,
            l_idx_select,
            l_sparse,
            expand: make_pipe(device, "nemo-expand", NEMO_EXPAND_WGSL, &l_expand),
            hc: make_pipe(device, "nemo-hc", NEMO_HC_WGSL, &l_hc),
            relu2c: make_pipe(device, "nemo-relu2c", NEMO_RELU2C_WGSL, &l_relu2c),
            l_expand,
            l_hc,
            l_relu2c,
        }
    }
}

/// Kernel sources for the Naga validation test.
#[cfg(test)]
pub(super) fn all_sources() -> Vec<(&'static str, String)> {
    vec![
        ("NEMO_EXPAND_WGSL", NEMO_EXPAND_WGSL.to_owned()),
        ("NEMO_HC_WGSL", NEMO_HC_WGSL.to_owned()),
        ("NEMO_RELU2C_WGSL", NEMO_RELU2C_WGSL.to_owned()),
        ("NEMO_LN_WGSL", NEMO_LN_WGSL.to_owned()),
        ("NEMO_IDX_SCORE_WGSL", NEMO_IDX_SCORE_WGSL.to_owned()),
        ("NEMO_IDX_SELECT_WGSL", NEMO_IDX_SELECT_WGSL.to_owned()),
        ("NEMO_SPARSE_ATTN_WGSL", NEMO_SPARSE_ATTN_WGSL.to_owned()),
    ]
}

struct LayerBufs {
    attn_norm: wgpu::Buffer,
    ffn_norm: Option<wgpu::Buffer>,
    pre_exp_norm: Option<wgpu::Buffer>,
    routed_norm: Option<wgpu::Buffer>,
    router_bias: Option<wgpu::Buffer>,
    conv_w: Option<wgpu::Buffer>,
    adt: Option<wgpu::Buffer>,
    gdp_norm: Option<wgpu::Buffer>,
    /// Indexer LayerNorm weights / biases: `[q_w, q_b, k_w, k_b]`.
    idx_norms: Option<[wgpu::Buffer; 4]>,
}

/// Recurrent-state geometry of a Gated DeltaProduct layer.
#[derive(Clone, Copy)]
struct GdpDims {
    conv_floats: usize,
    state_floats: usize,
}

struct GpuSeq {
    k: Vec<Option<wgpu::Buffer>>,
    v: Vec<Option<wgpu::Buffer>>,
    /// Indexer keys `[cap][idx_dim]` of the attention layers.
    ik: Vec<Option<wgpu::Buffer>>,
    conv: Vec<Option<wgpu::Buffer>>,
    s: Vec<Option<wgpu::Buffer>>,
    ck_s: Vec<Option<wgpu::Buffer>>,
    ck_conv: Vec<Option<wgpu::Buffer>>,
    /// Checkpoint slots allocated per layer (slot `i` = state after `i` tokens of the verify chunk).
    ck_cap: usize,
    /// `(chunk_start, n_slots)` of the checkpoints written by the last verify chunk.
    ck: Option<(usize, usize)>,
    /// Checkpoint slot to copy back into the live state before the next chunk.
    restore: Option<usize>,
    /// Zero the live recurrent state before the next chunk (replay from position 0).
    reset: bool,
    cap: usize,
    /// Tokens whose effect is in the KV cache (attention layers).
    len: usize,
    /// Tokens whose effect is in the recurrent state.
    rec_len: usize,
    /// Every token fed to this sequence, for replay after a rollback no checkpoint covers.
    hist: Vec<u32>,
}

struct Scratch {
    m_cap: usize,
    x: wgpu::Buffer,
    streams: wgpu::Buffer,
    xn: wgpu::Buffer,
    sc: wgpu::Buffer,
    cur: wgpu::Buffer,
    o: wgpu::Buffer,
    fo: wgpu::Buffer,
    xf: wgpu::Buffer,
    xf_one: wgpu::Buffer,
    // attention
    q: wgpu::Buffer,
    kn: wgpu::Buffer,
    vn: wgpu::Buffer,
    ao: wgpu::Buffer,
    // indexer
    iq_in: wgpu::Buffer,
    ik_ln: wgpu::Buffer,
    iq: wgpu::Buffer,
    iw: wgpu::Buffer,
    ik_new: wgpu::Buffer,
    sel: wgpu::Buffer,
    // Gated DeltaProduct
    dp_v: wgpu::Buffer,
    dp_k: wgpu::Buffer,
    dp_q: wgpu::Buffer,
    dn_qkv: wgpu::Buffer,
    dn_c: wgpu::Buffer,
    dn_z: wgpu::Buffer,
    dn_a: wgpu::Buffer,
    dn_b: wgpu::Buffer,
    dn_o: wgpu::Buffer,
    dn_y: wgpu::Buffer,
    gram: wgpu::Buffer,
    // FFN / MoE
    fu: wgpu::Buffer,
    moe_logits: wgpu::Buffer,
    moe_route: wgpu::Buffer,
    moe_jobs: wgpu::Buffer,
    moe_jobs_dn: wgpu::Buffer,
    moe_args: wgpu::Buffer,
    lat: wgpu::Buffer,
    lat_out: wgpu::Buffer,
    lat_n: wgpu::Buffer,
    moe_fm: wgpu::Buffer,
    moe_fd: wgpu::Buffer,
    sh_fm: wgpu::Buffer,
    sh_out: wgpu::Buffer,
    lat_acc: wgpu::Buffer,
    staging_seg: wgpu::Buffer,
    logits_one: wgpu::Buffer,
    logits: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
}

/// Maxima over the layers that size the scratch buffers.
#[derive(Default, Clone, Copy)]
struct Dims {
    max_dense: usize,
    max_top_k: usize,
    max_experts: usize,
    max_latent: usize,
    max_inter: usize,
    max_sh_inter: usize,
    dp_v: usize,
    dp_k: usize,
    dp_q: usize,
    dn_cd: usize,
    dn_v: usize,
    dn_nv3: usize,
    dn_gram: usize,
}

impl Scratch {
    fn allocate(device: &wgpu::Device, d: &NemoDesc, dm: &Dims, m: usize, logit_rows: usize) -> Self {
        let h = d.hidden;
        let b = |label: &str, floats: usize| scratch_buf(device, label, floats.max(4));
        let slots = m * dm.max_top_k;
        Self {
            m_cap: m,
            x: b("nemo_x", m * h),
            streams: b("nemo_streams", m * N_STREAM * h),
            xn: b("nemo_xn", m * h),
            sc: b("nemo_sc", m * h),
            cur: b("nemo_cur", m * h),
            o: b("nemo_o", m * h),
            fo: b("nemo_fo", m * h),
            xf: b("nemo_xf", m * h),
            xf_one: b("nemo_xf_one", h),
            q: b("nemo_q", m * d.n_q * d.head_dim),
            kn: b("nemo_kn", m * d.head_dim),
            vn: b("nemo_vn", m * d.head_dim),
            ao: b("nemo_ao", m * d.n_q * d.head_dim),
            iq_in: b("nemo_iq_in", m * h),
            ik_ln: b("nemo_ik_ln", m * d.idx_dim),
            iq: b("nemo_iq", m * d.idx_heads * d.idx_dim),
            iw: b("nemo_iw", m * d.idx_heads),
            ik_new: b("nemo_ik_new", m * d.idx_dim),
            sel: b("nemo_sel", m * d.idx_top_k),
            dp_v: b("nemo_dp_v", m * dm.dp_v),
            dp_k: b("nemo_dp_k", m * dm.dp_k),
            dp_q: b("nemo_dp_q", m * dm.dp_q),
            dn_qkv: b("nemo_dn_qkv", m * dm.dn_cd),
            dn_c: b("nemo_dn_c", m * dm.dn_cd),
            dn_z: b("nemo_dn_z", m * dm.dn_v),
            dn_a: b("nemo_dn_a", m * dm.dn_nv3),
            dn_b: b("nemo_dn_b", m * dm.dn_nv3),
            dn_o: b("nemo_dn_o", m * dm.dn_v),
            dn_y: b("nemo_dn_y", m * dm.dn_v),
            gram: b("nemo_gram", m * dm.dn_gram),
            fu: b("nemo_fu", m * dm.max_dense),
            moe_logits: b("nemo_moe_logits", m * dm.max_experts),
            moe_route: b("nemo_moe_route", slots * 2),
            moe_jobs: b("nemo_moe_jobs", slots * crate::moe_shaders::MOE_JOB_STRIDE),
            moe_jobs_dn: b("nemo_moe_jobs_dn", slots * crate::moe_shaders::MOE_JOB_STRIDE),
            moe_args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nemo_moe_args"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            lat: b("nemo_lat", m * dm.max_latent),
            lat_out: b("nemo_lat_out", m * dm.max_latent),
            lat_n: b("nemo_lat_n", m * dm.max_latent),
            moe_fm: b("nemo_moe_fm", slots * dm.max_inter),
            moe_fd: b("nemo_moe_fd", slots * dm.max_latent),
            sh_fm: b("nemo_sh_fm", m * dm.max_sh_inter),
            sh_out: b("nemo_sh_out", m * h),
            lat_acc: b("nemo_lat_acc", m * dm.max_latent),
            staging_seg: staging_buf(device, "nemo_staging_seg", (slots * 2).max(4)),
            logits_one: b("nemo_logits_one", d.vocab),
            logits: b("nemo_logits", logit_rows * d.vocab),
            staging_logits: staging_buf(device, "nemo_staging_logits", logit_rows * d.vocab),
        }
    }
}

fn read_staging(device: &wgpu::Device, buf: &wgpu::Buffer, floats: usize) -> Result<Vec<f32>> {
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..(floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    crate::profile::wait(device);
    rx.recv().context("wgpu map channel closed")?.context("mapping nemochonk readback")?;
    let v: Vec<f32> = bytemuck::cast_slice(&buf.slice(..(floats * 4) as u64).get_mapped_range()).to_vec();
    buf.unmap();
    Ok(v)
}

pub(crate) struct NemoGpuDecoder {
    desc: NemoDesc,
    dm: Dims,
    base: Pipes,
    np: NemoPipes,
    dory: DoryPipes,
    nemh: NemhPipes,
    mimo: MimoPipes,
    layers: Vec<LayerBufs>,
    /// `[LAYER_HC floats per layer | head read (3)]`.
    hcw: wgpu::Buffer,
    head_off: usize,
    out_norm: wgpu::Buffer,
    dummy: wgpu::Buffer,
    dummy_rw: wgpu::Buffer,
    dummy_rw2: wgpu::Buffer,
    s: Scratch,
    params: wgpu::Buffer,
    seqs: HashMap<SeqId, GpuSeq>,
    gdp_dims: Vec<Option<GdpDims>>,
    max_tokens: usize,
    chunk_cap: usize,
    logit_cap: usize,
    use_fused_gdp: bool,
    /// Per layer: VRAM-resident expert slots when the layer splits (`usize::MAX`: every expert resident).
    moe_hot: Vec<usize>,
    moe_cache: std::sync::Mutex<MoeCache>,
    /// Indexer score scratch `[tokens][stride]` and its stride (grown on demand for long contexts).
    scores: wgpu::Buffer,
    score_stride: usize,
    sampler: Option<GpuSampler>,
    sample_req: Option<SampleReq>,
    sample_out: Option<SampleCandidates>,
}

impl NemoGpuDecoder {
    /// Build the graph when every weight it needs is resident in VRAM (dense weights and all routed experts in
    /// single-chunk banks). Returns `None` (per-op path) otherwise.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some()
            || std::env::var_os("TLLM_WGPU_NO_NEMO_GRAPH").is_some()
        {
            return None;
        }
        let desc = inner.nemo_desc()?;
        let reject = |why: &str| {
            tracing::info!("NemoChonk GPU graph disabled: {why}");
            super::set_reject_reason(why);
        };
        let device = &accel.device;
        let h = desc.hidden;
        let hd = desc.head_dim;
        if hd > 256 || desc.n_q == 0 {
            reject("head dim above 256");
            return None;
        }
        let check_w = |w: &InkWRef, single: bool| -> bool {
            let Some(gw) = accel.gpu_weight(&w.name) else {
                reject(&format!("{} is not resident in VRAM", w.name));
                return false;
            };
            if (single && gw.chunks.len() != 1)
                || accel.pipelines.matvec_pipeline_for(gw.ty, w.n_in).is_none()
                || !check_kquant_align(gw.ty, w.n_in)
            {
                reject(&format!("{} has no usable GPU kernel", w.name));
                return false;
            }
            true
        };
        let mut dm = Dims::default();
        let mut moe_hot = vec![usize::MAX; desc.layers.len()];
        let mut gdp_dims = Vec::with_capacity(desc.layers.len());
        for (il, l) in desc.layers.iter().enumerate() {
            match &l.mix {
                NemoMixDesc::Gdp(g) => {
                    let (kd, vd) = (g.nk * g.dk, g.nv * g.dv);
                    let r = 3usize;
                    let ok = [&g.wq, &g.wk, &g.wv, &g.wz, &g.alpha, &g.beta, &g.out].iter().all(|w| check_w(w, true))
                        && g.wk.n_out == r * kd
                        && g.wv.n_out == r * vd
                        && g.wq.n_out == kd
                        && g.d_conv >= 2;
                    if !ok {
                        return None;
                    }
                    let cd = r * vd + (r + 1) * kd;
                    dm.dp_v = dm.dp_v.max(r * vd);
                    dm.dp_k = dm.dp_k.max(r * kd);
                    dm.dp_q = dm.dp_q.max(kd);
                    dm.dn_cd = dm.dn_cd.max(cd);
                    dm.dn_v = dm.dn_v.max(vd);
                    dm.dn_nv3 = dm.dn_nv3.max(r * g.nv);
                    dm.dn_gram = dm.dn_gram.max(g.nk * 16);
                    gdp_dims.push(Some(GdpDims { conv_floats: (g.d_conv - 1) * cd, state_floats: g.nv * g.dk * g.dv }));
                }
                NemoMixDesc::Attn { wq, wk, wv, wo, idx } => {
                    let idx_ok = match idx {
                        Some(i) => {
                            [&i.q_b, &i.attn_k, &i.proj].iter().all(|w| check_w(w, true))
                                && i.q_b.n_out == desc.idx_heads * desc.idx_dim
                                && i.attn_k.n_out == desc.idx_dim
                                && i.proj.n_out == desc.idx_heads
                                && desc.idx_heads * desc.idx_dim <= 4096
                        }
                        None => desc.idx_top_k == 0,
                    };
                    if !idx_ok {
                        reject(&format!("layer {il}: missing or unsupported lightning indexer"));
                        return None;
                    }
                    if !([wq, wk, wv, wo].iter().all(|w| check_w(w, true)))
                        || wq.n_out != desc.n_q * hd
                        || wk.n_out != hd
                        || wv.n_out != hd
                        || wo.n_in != desc.n_q * hd
                    {
                        reject(&format!("layer {il}: unexpected attention shapes"));
                        return None;
                    }
                    gdp_dims.push(None);
                }
            }
            match &l.ffn {
                NemoFfnDesc::None => {}
                NemoFfnDesc::Dense { up, down } => {
                    if !check_w(up, true) || !check_w(down, true) {
                        return None;
                    }
                    dm.max_dense = dm.max_dense.max(up.n_out);
                }
                NemoFfnDesc::Moe(mx) => {
                    let mut ok = check_w(&mx.router, true)
                        && check_w(&mx.latent_down, true)
                        && check_w(&mx.latent_up, true)
                        && check_w(&mx.sh_up, true)
                        && check_w(&mx.sh_down, true)
                        && mx.router.n_out == mx.n_experts
                        && mx.top_k > 0
                        && mx.top_k <= mx.n_experts
                        && mx.n_experts <= 1024;
                    let mut hot = mx.n_experts;
                    for name in [&mx.up_exps, &mx.down_exps] {
                        match accel.expert_banks.get(name) {
                            Some(b)
                                if b.chunks.len() == 1
                                    && b.n_vram_experts >= 1
                                    && accel.pipelines.moe.mul_mat_id_pipeline_for(b.ty, b.n_in).is_some()
                                    && check_kquant_align(b.ty, b.n_in) =>
                            {
                                hot = hot.min(b.n_vram_experts);
                            }
                            _ => {
                                ok = false;
                                reject(&format!("expert bank {name} has no resident slots"));
                            }
                        }
                    }
                    if !ok {
                        return None;
                    }
                    if hot < mx.n_experts {
                        tracing::info!(layer = il, resident = hot, total = mx.n_experts, "NemoChonk MoE layer split");
                        moe_hot[il] = hot;
                    }
                    dm.max_top_k = dm.max_top_k.max(mx.top_k);
                    dm.max_experts = dm.max_experts.max(mx.n_experts);
                    dm.max_latent = dm.max_latent.max(mx.latent);
                    dm.max_inter = dm.max_inter.max(mx.inter);
                    dm.max_sh_inter = dm.max_sh_inter.max(mx.sh_up.n_out);
                }
            }
        }
        if !check_w(&desc.lm_head, false) {
            return None;
        }
        let kv_row = hd;
        let max_tokens =
            (accel.max_single_buf as usize / (kv_row * 4).max(1)).min(desc.max_context.max(1)).min(1 << 20);
        let lim = accel.max_single_buf as usize;
        if desc.vocab * 4 > lim || max_tokens < 64 {
            reject("buffer limits");
            return None;
        }
        let per_tok = [
            N_STREAM * h * 4,
            dm.max_top_k * dm.max_inter * 4,
            dm.max_top_k * dm.max_latent * 4,
            dm.dn_cd * 4,
            dm.max_experts * 4,
        ]
        .into_iter()
        .max()
        .unwrap_or(4);
        let chunk_cap = prefill_chunk().min((lim / per_tok.max(1)).max(1)).min(512);
        let logit_cap = 32usize.min(chunk_cap).min((lim / (desc.vocab * 4)).max(1));

        let mut hcw = Vec::with_capacity(desc.layers.len() * LAYER_HC + N_STREAM);
        for l in &desc.layers {
            hcw.extend_from_slice(&l.hc_attn);
            match &l.hc_ffn {
                Some(f) => hcw.extend_from_slice(f),
                None => hcw.extend(std::iter::repeat_n(0.0, HC_FLOATS)),
            }
            match &l.ffn {
                NemoFfnDesc::Moe(mx) => hcw.extend_from_slice(&mx.hc_moe_read),
                _ => hcw.extend(std::iter::repeat_n(0.0, N_STREAM)),
            }
        }
        let head_off = hcw.len();
        hcw.extend_from_slice(&desc.hc_head_read);
        let fb = |label: &str, v: &[f32]| f32_buf(device, label, v);
        let layers: Vec<LayerBufs> = desc
            .layers
            .iter()
            .map(|l| {
                let moe = match &l.ffn {
                    NemoFfnDesc::Moe(mx) => Some(mx),
                    _ => None,
                };
                let gdp = match &l.mix {
                    NemoMixDesc::Gdp(g) => Some(g),
                    _ => None,
                };
                LayerBufs {
                    attn_norm: fb("nemo_attn_norm", &l.attn_norm),
                    ffn_norm: l.ffn_norm.as_ref().map(|w| fb("nemo_ffn_norm", w)),
                    pre_exp_norm: moe.map(|m| fb("nemo_pre_exp_norm", &m.pre_exp_norm)),
                    routed_norm: moe.map(|m| fb("nemo_routed_norm", &m.routed_norm)),
                    router_bias: moe.map(|m| fb("nemo_router_bias", &m.router_bias)),
                    conv_w: gdp.map(|g| fb("nemo_conv_w", &g.conv_w)),
                    adt: gdp.map(|g| fb("nemo_adt", &g.adt)),
                    gdp_norm: gdp.map(|g| fb("nemo_gdp_norm", &g.norm_w)),
                    idx_norms: match &l.mix {
                        NemoMixDesc::Attn { idx: Some(i), .. } => Some([
                            fb("nemo_idx_qw", &i.q_norm_w),
                            fb("nemo_idx_qb", &i.q_norm_b),
                            fb("nemo_idx_kw", &i.k_norm_w),
                            fb("nemo_idx_kb", &i.k_norm_b),
                        ]),
                        _ => None,
                    },
                }
            })
            .collect();
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nemo_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let moe_cache =
            std::sync::Mutex::new(MoeCache::new(desc.layers.iter().zip(&moe_hot).map(|(l, &hot)| match &l.ffn {
                NemoFfnDesc::Moe(mx) if hot != usize::MAX => Some((mx.n_experts, hot, mx.top_k)),
                _ => None,
            })));
        let mirror: Vec<(usize, Vec<String>)> = desc
            .layers
            .iter()
            .zip(&moe_hot)
            .filter_map(|(l, &hot)| match &l.ffn {
                NemoFfnDesc::Moe(mx) if hot != usize::MAX => {
                    Some((mx.n_experts, vec![mx.up_exps.clone(), mx.down_exps.clone()]))
                }
                _ => None,
            })
            .collect();
        let n_mirrored = crate::host_tier::mirror_banks(inner, accel, &mirror);
        if n_mirrored > 0 {
            tracing::info!(banks = n_mirrored, "NemoChonk split layers: demand copies read host RAM mirrors (GPU DMA)");
        }
        let base = Pipes::new(device);
        let dory = DoryPipes::new(device, &base);
        let s = Scratch::allocate(device, &desc, &dm, 1, 1);
        let vocab = desc.vocab;
        Some(Self {
            dm,
            np: NemoPipes::new(device),
            dory,
            nemh: NemhPipes::new(device),
            mimo: MimoPipes::new(device, Vec::new()),
            base,
            layers,
            hcw: fb("nemo_hcw", &hcw),
            head_off,
            out_norm: fb("nemo_out_norm", &desc.out_norm),
            dummy: fb("nemo_dummy", &[0.0; 4]),
            dummy_rw: scratch_buf(device, "nemo_dummy_rw", 4),
            dummy_rw2: scratch_buf(device, "nemo_dummy_rw2", 4),
            s,
            params,
            seqs: HashMap::new(),
            gdp_dims,
            max_tokens,
            chunk_cap,
            logit_cap,
            moe_hot,
            moe_cache,
            use_fused_gdp: std::env::var_os("TLLM_WGPU_NO_GDP_FUSE").is_none(),
            scores: scratch_buf(device, "nemo_scores", 4),
            score_stride: 0,
            sampler: GpuSampler::supports(vocab, accel.max_single_buf).then(|| GpuSampler::new(device, vocab)),
            sample_req: None,
            sample_out: None,
            desc,
        })
    }

    /// Test hook: force the generic DeltaNet kernel chain instead of the fused DeltaProduct kernels.
    #[cfg(test)]
    pub(crate) fn set_fused_gdp(&mut self, on: bool) {
        self.use_fused_gdp = on;
    }

    /// Expert arena counters of the split MoE layers since load.
    pub(crate) fn expert_arena_stats(&self) -> ExpertArenaStats {
        self.moe_cache.lock().map(|g| g.stats).unwrap_or_default()
    }

    /// `(split MoE layers, smallest resident expert count among them)`.
    pub(crate) fn moe_split_stats(&self) -> (usize, usize) {
        let split: Vec<usize> = self.moe_hot.iter().copied().filter(|&h| h != usize::MAX).collect();
        (split.len(), split.iter().copied().min().unwrap_or(usize::MAX))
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
        let n = self.desc.vocab;
        let mut enc =
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nemo_logits_row") });
        enc.copy_buffer_to_buffer(&self.s.logits, 0, &self.s.staging_logits, 0, (n * 4) as u64);
        crate::profile::submit(&accel.queue, enc.finish());
        read_staging(&accel.device, &self.s.staging_logits, n)
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    /// Roll the sequence back to `new_len` tokens: attention caches only need the length; the recurrent state comes
    /// from the verify checkpoint at that point when one exists, otherwise it is rebuilt by replaying the history.
    pub(crate) fn truncate_seq(&mut self, seq: SeqId, new_len: usize) {
        let Some(gs) = self.seqs.get_mut(&seq) else { return };
        if new_len >= gs.len.max(gs.rec_len) && gs.hist.len() <= new_len {
            return;
        }
        gs.len = gs.len.min(new_len);
        gs.hist.truncate(new_len);
        if new_len < gs.rec_len {
            match gs.ck {
                Some((start, n)) if new_len >= start && new_len - start < n => {
                    gs.restore = Some(new_len - start);
                    gs.ck = Some((start, new_len - start + 1));
                    gs.rec_len = new_len;
                }
                _ => {
                    gs.restore = None;
                    gs.ck = None;
                    gs.reset = true;
                    gs.rec_len = 0;
                }
            }
        }
    }

    fn ensure_scratch(&mut self, accel: &WgpuAccel, m: usize, logit_rows: usize) {
        let need_rows = logit_rows.max(1);
        if self.s.m_cap >= m && self.s.logits.size() as usize >= need_rows * self.desc.vocab * 4 {
            return;
        }
        let new_m = if self.s.m_cap >= m { self.s.m_cap } else { m.next_power_of_two().min(self.chunk_cap.max(m)) };
        let rows = (self.s.logits.size() as usize / (self.desc.vocab * 4)).max(need_rows);
        self.s = Scratch::allocate(&accel.device, &self.desc, &self.dm, new_m, rows);
    }

    /// Verify checkpoints: `slots` copies of every recurrent layer's state. `false` when they would be too large.
    fn ensure_ck(&mut self, accel: &WgpuAccel, seq: SeqId, slots: usize) -> bool {
        let per_slot: usize = self.gdp_dims.iter().flatten().map(|d| d.state_floats + d.conv_floats).sum();
        let widest = self.gdp_dims.iter().flatten().map(|d| d.state_floats.max(d.conv_floats)).max().unwrap_or(0);
        if (slots * per_slot * 4) as u64 > (1u64 << 30) || (slots * widest * 4) as u64 > accel.max_single_buf {
            return false;
        }
        let device = &accel.device;
        let dims = &self.gdp_dims;
        let Some(gs) = self.seqs.get_mut(&seq) else { return false };
        if gs.ck_cap >= slots {
            return true;
        }
        gs.ck_s = dims.iter().map(|d| d.map(|d| scratch_buf(device, "nemo_ck_s", slots * d.state_floats))).collect();
        gs.ck_conv =
            dims.iter().map(|d| d.map(|d| scratch_buf(device, "nemo_ck_conv", slots * d.conv_floats))).collect();
        gs.ck_cap = slots;
        gs.ck = None;
        true
    }

    fn ensure_seq(&mut self, accel: &WgpuAccel, seq: SeqId, need: usize) -> Result<()> {
        if need > self.max_tokens {
            bail!("context {need} exceeds the GPU KV buffer limit ({} tokens)", self.max_tokens);
        }
        let device = &accel.device;
        let gdp = &self.gdp_dims;
        let hd = self.desc.head_dim;
        let idx_dim = if self.desc.idx_top_k > 0 { self.desc.idx_dim } else { 0 };
        let entry = self.seqs.entry(seq).or_insert_with(|| GpuSeq {
            k: vec![None; gdp.len()],
            v: vec![None; gdp.len()],
            ik: vec![None; gdp.len()],
            conv: gdp.iter().map(|d| d.map(|d| scratch_buf(device, "nemo_conv", d.conv_floats))).collect(),
            s: gdp.iter().map(|d| d.map(|d| scratch_buf(device, "nemo_state", d.state_floats))).collect(),
            ck_s: vec![],
            ck_conv: vec![],
            ck_cap: 0,
            ck: None,
            restore: None,
            reset: false,
            cap: 0,
            len: 0,
            rec_len: 0,
            hist: Vec::new(),
        });
        if entry.cap >= need {
            return Ok(());
        }
        let new_cap = need.next_power_of_two().max(512).min(self.max_tokens.max(need));
        let mkbuf = |floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nemo_kv"),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nemo_kv_grow") });
        let mut copied = false;
        for il in 0..gdp.len() {
            if gdp[il].is_some() {
                continue;
            }
            let (nk, nv) = (mkbuf(new_cap * hd), mkbuf(new_cap * hd));
            if entry.len > 0 {
                for (old, new) in [(&entry.k[il], &nk), (&entry.v[il], &nv)] {
                    if let Some(old) = old {
                        enc.copy_buffer_to_buffer(old, 0, new, 0, (entry.len * hd * 4) as u64);
                        copied = true;
                    }
                }
            }
            if idx_dim > 0 {
                let ni = mkbuf(new_cap * idx_dim);
                if let (true, Some(old)) = (entry.len > 0, &entry.ik[il]) {
                    enc.copy_buffer_to_buffer(old, 0, &ni, 0, (entry.len * idx_dim * 4) as u64);
                    copied = true;
                }
                entry.ik[il] = Some(ni);
            }
            entry.k[il] = Some(nk);
            entry.v[il] = Some(nv);
        }
        if copied {
            crate::profile::submit(&accel.queue, enc.finish());
        }
        entry.cap = new_cap;
        Ok(())
    }

    /// Forward `tokens` on the GPU. Returns the last token's logit row for `need_logits && !all_logits`, or one row
    /// per token for `all_logits` (verify).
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
        // Bring the state to `start_pos`: replay the recorded tokens after a rollback no checkpoint covered.
        if let Some(gs) = self.seqs.get(&seq) {
            if start_pos < gs.rec_len {
                self.truncate_seq(seq, start_pos);
            }
        }
        let (rec_len, replay) = match self.seqs.get(&seq) {
            Some(gs) if gs.rec_len < start_pos => {
                if gs.hist.len() < start_pos {
                    bail!("NemoChonk state for seq {seq} cannot be rebuilt at position {start_pos}");
                }
                (gs.rec_len, gs.hist[gs.rec_len..start_pos].to_vec())
            }
            Some(_) => (0, Vec::new()),
            None if start_pos == 0 => (0, Vec::new()),
            None => bail!("NemoChonk seq {seq} starts at {start_pos} without GPU state"),
        };
        let mut off = 0usize;
        while off < replay.len() {
            let n = (replay.len() - off).min(self.chunk_cap);
            self.run_chunk(inner, accel, seq, &replay[off..off + n], rec_len + off, false, false, &[])?;
            off += n;
        }
        let per_token = all_logits && need_logits;
        let n_dim = self.desc.hidden;
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let cap = if per_token { self.logit_cap } else { self.chunk_cap };
            // The indexer score scratch is `n * (start + n)` floats: shrink chunks on long contexts.
            let score_budget = (accel.max_single_buf as usize / 4).clamp(1, 1 << 26);
            let cap = if self.desc.idx_top_k > 0 {
                cap.min((score_budget / (start_pos + off + cap).max(1)).max(1))
            } else {
                cap
            };
            let n = (tokens.len() - off).min(cap);
            let is_last = off + n == tokens.len();
            let mut ov: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
            for (o, flat) in overrides {
                for r in 0..flat.len() / n_dim.max(1) {
                    let at = o + r;
                    if at >= off && at < off + n {
                        ov.push((at - off, std::sync::Arc::new(flat[r * n_dim..(r + 1) * n_dim].to_vec())));
                    }
                }
            }
            let rows = self.run_chunk(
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
            off += n;
        }
        Ok(out)
    }
}

mod graph;
