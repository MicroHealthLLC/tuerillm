//! GPU-resident single-token decode: the whole forward pass of one token (all layers, final norm,
//! LM head, logit scale / softcap) is recorded into **one** command buffer with a single
//! readback, instead of one upload + dispatch + blocking readback per operator (which is
//! ~800 synchronous GPU round trips per token for a 52-layer model and was the dominant cost of
//! Desktop Mode decoding on Metal).
//!
//! Prefill keeps using the per-op accelerated path (it is compute bound and batches rows), the host
//! KV cache stays authoritative (the K/V rows of every decoded token are read back with the logits,
//! a few hundred KB), and the GPU keeps a mirror per sequence that is lazily re-synchronized after
//! prefill / `truncate_seq`.

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use tllm_core::engine::ForwardItem;
use tllm_core::kv::SeqId;
use tllm_gguf::GgmlType;
use wgpu::util::DeviceExt;

use crate::backend::WgpuAccel;
use crate::cpu::{CpuGgufBackend, DecodeDesc};
use crate::shaders::{tiled_workgroups, ElemParams, MatvecParams, RmsNormParams, RopeParams};

const PARAM_SLOT: u64 = 256;
const PARAM_SLOTS: usize = 6144;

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
    copy: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    sigmoid_mul: wgpu::ComputePipeline,
    scale_softcap: wgpu::ComputePipeline,
    l_attn: wgpu::BindGroupLayout,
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
            copy: make("dec-copy", COPY_WGSL, &l_ro_rw),
            add: make("dec-add", ADD_WGSL, &l_rw_ro),
            sigmoid_mul: make("dec-sigmoid-mul", SIGMOID_MUL_WGSL, &l_rw_ro),
            scale_softcap: make("dec-scale-softcap", SCALE_SOFTCAP_WGSL, &l_rw),
            l_attn,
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
}

struct GpuSeq {
    k: Vec<wgpu::Buffer>,
    v: Vec<wgpu::Buffer>,
    cap: usize,
    len: usize,
}

struct Scratch {
    x: wgpu::Buffer,
    xn: wgpu::Buffer,
    q: wgpu::Buffer,
    qn: wgpu::Buffer,
    k: wgpu::Buffer,
    kn: wgpu::Buffer,
    v: wgpu::Buffer,
    g: wgpu::Buffer,
    attn: wgpu::Buffer,
    o: wgpu::Buffer,
    on: wgpu::Buffer,
    fg: wgpu::Buffer,
    fu: wgpu::Buffer,
    fm: wgpu::Buffer,
    fo: wgpu::Buffer,
    fon: wgpu::Buffer,
    xf: wgpu::Buffer,
    logits: wgpu::Buffer,
    kv_out: wgpu::Buffer,
    cos_g: wgpu::Buffer,
    sin_g: wgpu::Buffer,
    cos_s: wgpu::Buffer,
    sin_s: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
    staging_kv: wgpu::Buffer,
}

pub(crate) struct GpuDecoder {
    desc: DecodeDesc,
    pipes: Pipes,
    layers: Vec<LayerBufs>,
    out_norm: wgpu::Buffer,
    s: Scratch,
    params: wgpu::Buffer,
    seqs: HashMap<SeqId, GpuSeq>,
    kv_dims: Vec<usize>,
    kv_out_len: usize,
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

/// Records dispatches of one token into a single compute pass.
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

impl GpuDecoder {
    /// Build the decoder when the model is a plain dense-attention model whose every matmul weight is
    /// resident on the GPU. Returns `None` (with the reason logged) otherwise.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some() {
            return None;
        }
        let desc = inner.decode_desc()?;
        let device = &accel.device;
        let mut names: Vec<&str> = vec![desc.lm_head.as_str()];
        for l in &desc.layers {
            names.extend([l.wq.as_str(), l.wk.as_str(), l.wv.as_str(), l.wo.as_str()]);
            names.extend([l.ffn_gate.as_str(), l.ffn_up.as_str(), l.ffn_down.as_str()]);
            if let Some(g) = &l.w_attn_gate {
                names.push(g.as_str());
            }
        }
        for n in &names {
            let Some(w) = accel.weights.get(*n) else {
                tracing::info!(tensor = %n, "resident GPU decode disabled: weight not resident in VRAM");
                return None;
            };
            accel.pipelines.matvec_pipeline(w.ty)?;
            let t = inner.gguf.tensor(n).ok()?;
            let n_in = *t.dims.first()? as usize;
            if w.ty == GgmlType::Q4K && !n_in.is_multiple_of(256) {
                return None;
            }
        }
        let hidden = desc.hidden;
        let hd = desc.head_dim;
        let q_dim = desc.n_q_heads * hd;
        let kv_dims: Vec<usize> = inner.decode_kv_dims().to_vec();
        let max_kv = kv_dims.iter().copied().max().unwrap_or(hd);
        let kv_out_len: usize = kv_dims.iter().map(|d| 2 * d).sum();
        let half = (desc.rope_dim / 2).max(1);
        let layers = desc
            .layers
            .iter()
            .map(|l| LayerBufs {
                attn_norm: f32_buf(device, "attn_norm", &l.attn_norm),
                post_attn_norm: l.post_attn_norm.as_ref().map(|w| f32_buf(device, "post_attn_norm", w)),
                ffn_norm: f32_buf(device, "ffn_norm", &l.ffn_norm),
                post_ffn_norm: l.post_ffn_norm.as_ref().map(|w| f32_buf(device, "post_ffn_norm", w)),
                q_norm: l.q_norm.as_ref().map(|w| f32_buf(device, "q_norm", w)),
                k_norm: l.k_norm.as_ref().map(|w| f32_buf(device, "k_norm", w)),
            })
            .collect();
        let s = Scratch {
            x: scratch_buf(device, "x", hidden),
            xn: scratch_buf(device, "xn", hidden),
            q: scratch_buf(device, "q", q_dim),
            qn: scratch_buf(device, "qn", q_dim),
            k: scratch_buf(device, "k", max_kv),
            kn: scratch_buf(device, "kn", max_kv),
            v: scratch_buf(device, "v", max_kv),
            g: scratch_buf(device, "g", q_dim),
            attn: scratch_buf(device, "attn", q_dim),
            o: scratch_buf(device, "o", hidden),
            on: scratch_buf(device, "on", hidden),
            fg: scratch_buf(device, "fg", desc.inter),
            fu: scratch_buf(device, "fu", desc.inter),
            fm: scratch_buf(device, "fm", desc.inter),
            fo: scratch_buf(device, "fo", hidden),
            fon: scratch_buf(device, "fon", hidden),
            xf: scratch_buf(device, "xf", hidden),
            logits: scratch_buf(device, "logits", desc.vocab),
            kv_out: scratch_buf(device, "kv_out", kv_out_len),
            cos_g: scratch_buf(device, "cos_g", half),
            sin_g: scratch_buf(device, "sin_g", half),
            cos_s: scratch_buf(device, "cos_s", half),
            sin_s: scratch_buf(device, "sin_s", half),
            staging_logits: staging_buf(device, "staging_logits", desc.vocab),
            staging_kv: staging_buf(device, "staging_kv", kv_out_len),
        };
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let widest_kv = max_kv.max(1);
        let max_tokens = (accel.max_single_buf as usize / (widest_kv * 4)).max(1);
        let out_norm = f32_buf(device, "output_norm", &desc.output_norm);
        Some(Self {
            desc,
            pipes: Pipes::new(device),
            layers,
            out_norm,
            s,
            params,
            seqs: HashMap::new(),
            kv_dims,
            kv_out_len,
            max_tokens,
        })
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    pub(crate) fn truncate_seq(&mut self, seq: SeqId, new_len: usize) {
        if let Some(s) = self.seqs.get_mut(&seq) {
            s.len = s.len.min(new_len);
        }
    }

    fn ensure_seq(&mut self, accel: &WgpuAccel, seq: SeqId, need: usize) -> Result<()> {
        if need > self.max_tokens {
            bail!("context {need} exceeds the GPU KV buffer limit ({} tokens)", self.max_tokens);
        }
        let device = &accel.device;
        let entry = self.seqs.entry(seq).or_insert_with(|| GpuSeq { k: vec![], v: vec![], cap: 0, len: 0 });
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
            for (il, &d) in self.kv_dims.iter().enumerate() {
                let bytes = (entry.len * d * 4) as u64;
                enc.copy_buffer_to_buffer(&entry.k[il], 0, &nk[il], 0, bytes);
                enc.copy_buffer_to_buffer(&entry.v[il], 0, &nv[il], 0, bytes);
            }
            accel.queue.submit(Some(enc.finish()));
        }
        entry.k = nk;
        entry.v = nv;
        entry.cap = new_cap;
        Ok(())
    }

    /// Decode one token (`it.tokens.len() == 1`) fully on the GPU and return its logits.
    pub(crate) fn step(&mut self, inner: &mut CpuGgufBackend, accel: &WgpuAccel, it: &ForwardItem) -> Result<Vec<f32>> {
        let begin = inner.decode_begin(it)?;
        let pos = begin.pos;
        self.ensure_seq(accel, it.seq, pos + 1)?;
        let queue = &accel.queue;
        let device = &accel.device;
        {
            let gs = self.seqs.get_mut(&it.seq).unwrap();
            gs.len = gs.len.min(pos);
            if gs.len < pos {
                // Mirror host KV rows produced by prefill (or a rollback) onto the GPU.
                for (il, &d) in self.kv_dims.iter().enumerate() {
                    let (k, v) = inner
                        .decode_kv_range(it.seq, il, gs.len, pos)
                        .context("host KV cache missing for GPU mirror")?;
                    queue.write_buffer(&gs.k[il], (gs.len * d * 4) as u64, bytemuck::cast_slice(k));
                    queue.write_buffer(&gs.v[il], (gs.len * d * 4) as u64, bytemuck::cast_slice(v));
                }
                gs.len = pos;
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
        let gs = self.seqs.get(&it.seq).unwrap();
        let hd = d.head_dim;
        let n_qh = d.n_q_heads;
        let q_dim = n_qh * hd;
        let hidden = d.hidden;
        let max_wg = accel.pipelines.max_workgroups_per_dim;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("decode") });
        {
            let pass =
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("decode"), timestamp_writes: None });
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
            let matvec = |r: &mut Rec,
                          name: &str,
                          x: &wgpu::Buffer,
                          out: &wgpu::Buffer,
                          n_in: usize,
                          n_out: usize|
             -> Result<()> {
                let w = accel.weights.get(name).context("resident weight missing")?;
                let (pipe, rpw) = pl.matvec_pipeline(w.ty).context("no matvec kernel")?;
                let mut row_start = 0usize;
                for c in &w.chunks {
                    let (gx, gy) = tiled_workgroups(c.rows as u32, max_wg);
                    let prm = MatvecParams { n_in: n_in as u32, n_out: c.rows as u32, n_rows: 1, out_tile_x: gx };
                    // Each chunk writes its own slice of `out` (offset is a multiple of the binding alignment).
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
                        (gx, gy, 1u32.div_ceil(rpw)),
                    )?;
                    row_start += c.rows;
                }
                debug_assert_eq!(row_start, n_out);
                Ok(())
            };
            let add = |r: &mut Rec, a: &wgpu::Buffer, b: &wgpu::Buffer, len: usize| {
                let g = r.elem_groups(len);
                let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                r.dispatch(&p.add, &p.l_rw_ro, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
            };
            let copy = |r: &mut Rec, src: &wgpu::Buffer, dst: &wgpu::Buffer, len: usize, dst_off: usize| {
                let g = r.elem_groups(len);
                let prm = CopyParams { len: len as u32, src_off: 0, dst_off: dst_off as u32, wg_x: g.0 };
                r.dispatch(&p.copy, &p.l_ro_rw, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
            };

            let mut kv_off = 0usize;
            for (il, l) in d.layers.iter().enumerate() {
                let lb = &self.layers[il];
                let kv_dim = l.n_kv_heads * hd;
                rms(&mut r, &s.x, &lb.attn_norm, &s.xn, 1, hidden, d.eps)?;
                matvec(&mut r, &l.wq, &s.xn, &s.q, hidden, q_dim)?;
                matvec(&mut r, &l.wk, &s.xn, &s.k, hidden, kv_dim)?;
                matvec(&mut r, &l.wv, &s.xn, &s.v, hidden, kv_dim)?;
                if let Some(wg) = &l.w_attn_gate {
                    matvec(&mut r, wg, &s.xn, &s.g, hidden, q_dim)?;
                }
                let cur_q = if let Some(w) = &lb.q_norm {
                    rms(&mut r, &s.q, w, &s.qn, n_qh, hd, d.eps)?;
                    &s.qn
                } else {
                    &s.q
                };
                let cur_k = if let Some(w) = &lb.k_norm {
                    rms(&mut r, &s.k, w, &s.kn, l.n_kv_heads, hd, d.eps)?;
                    &s.kn
                } else {
                    &s.k
                };
                if l.use_rope {
                    let (cos, sin) = if l.swa { (&s.cos_s, &s.sin_s) } else { (&s.cos_g, &s.sin_g) };
                    let half = d.rope_dim / 2;
                    for (buf, heads) in [(cur_q, n_qh), (cur_k, l.n_kv_heads)] {
                        let total = heads * half;
                        let g = r.elem_groups(total);
                        let prm = RopeParams {
                            n_tokens: 1,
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
                copy(&mut r, cur_k, &gs.k[il], kv_dim, pos * kv_dim)?;
                copy(&mut r, &s.v, &gs.v[il], kv_dim, pos * kv_dim)?;
                copy(&mut r, cur_k, &s.kv_out, kv_dim, kv_off)?;
                copy(&mut r, &s.v, &s.kv_out, kv_dim, kv_off + kv_dim)?;
                kv_off += 2 * kv_dim;

                let len = pos + 1;
                let k_start = l.window.map_or(0, |w| pos.saturating_sub(w.saturating_sub(1)));
                let prm = AttnParams {
                    n_qh: n_qh as u32,
                    n_kvh: l.n_kv_heads as u32,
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
                if l.w_attn_gate.is_some() {
                    let g = r.elem_groups(q_dim);
                    let prm = ElemParams { len: q_dim as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                    r.dispatch(&p.sigmoid_mul, &p.l_rw_ro, &[&s.attn, &s.g], bytemuck::bytes_of(&prm), (g.0, g.1, 1))?;
                }
                matvec(&mut r, &l.wo, &s.attn, &s.o, q_dim, hidden)?;
                if let Some(w) = &lb.post_attn_norm {
                    rms(&mut r, &s.o, w, &s.on, 1, hidden, d.post_norm_eps)?;
                    add(&mut r, &s.x, &s.on, hidden)?;
                } else {
                    add(&mut r, &s.x, &s.o, hidden)?;
                }

                rms(&mut r, &s.x, &lb.ffn_norm, &s.xn, 1, hidden, d.eps)?;
                matvec(&mut r, &l.ffn_gate, &s.xn, &s.fg, hidden, d.inter)?;
                matvec(&mut r, &l.ffn_up, &s.xn, &s.fu, hidden, d.inter)?;
                {
                    let g = r.elem_groups(d.inter);
                    let prm = ElemParams { len: d.inter as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                    let pipe = if d.gelu { &pl.gelu_mul } else { &pl.silu_mul };
                    r.dispatch(
                        pipe,
                        &pl.layout_ro_ro_rw,
                        &[&s.fg, &s.fu, &s.fm],
                        bytemuck::bytes_of(&prm),
                        (g.0, g.1, 1),
                    )?;
                }
                matvec(&mut r, &l.ffn_down, &s.fm, &s.fo, d.inter, hidden)?;
                if let Some(w) = &lb.post_ffn_norm {
                    rms(&mut r, &s.fo, w, &s.fon, 1, hidden, d.post_norm_eps)?;
                    add(&mut r, &s.x, &s.fon, hidden)?;
                } else {
                    add(&mut r, &s.x, &s.fo, hidden)?;
                }
            }

            rms(&mut r, &s.x, &self.out_norm, &s.xf, 1, hidden, d.eps)?;
            matvec(&mut r, &d.lm_head, &s.xf, &s.logits, hidden, d.vocab)?;
            if (d.logit_scale - 1.0).abs() > f32::EPSILON || d.final_softcap > 0.0 {
                let g = r.elem_groups(d.vocab);
                let prm = ScaleParams { len: d.vocab as u32, wg_x: g.0, scale: d.logit_scale, cap: d.final_softcap };
                r.dispatch(&p.scale_softcap, &p.l_rw, &[&s.logits], bytemuck::bytes_of(&prm), (g.0, g.1, 1))?;
            }
        }
        enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (d.vocab * 4) as u64);
        enc.copy_buffer_to_buffer(&s.kv_out, 0, &s.staging_kv, 0, (self.kv_out_len * 4) as u64);
        queue.submit(Some(enc.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        for (name, buf) in [("logits", &s.staging_logits), ("kv", &s.staging_kv)] {
            let tx = tx.clone();
            buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send((name, res));
            });
        }
        device.poll(wgpu::Maintain::Wait);
        for _ in 0..2 {
            let (name, res) = rx.recv().context("wgpu map channel closed")?;
            res.with_context(|| format!("mapping {name} readback"))?;
        }
        let logits: Vec<f32> =
            bytemuck::cast_slice(&s.staging_logits.slice(..).get_mapped_range()[..d.vocab * 4]).to_vec();
        let kv_rows: Vec<f32> =
            bytemuck::cast_slice(&s.staging_kv.slice(..).get_mapped_range()[..self.kv_out_len * 4]).to_vec();
        s.staging_logits.unmap();
        s.staging_kv.unmap();

        inner.decode_finish(it.seq, pos, &kv_rows);
        self.seqs.get_mut(&it.seq).unwrap().len = pos + 1;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_kernels_parse_and_validate_with_naga() {
        for (name, src) in [
            ("ATTN_DECODE_WGSL", ATTN_DECODE_WGSL),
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
