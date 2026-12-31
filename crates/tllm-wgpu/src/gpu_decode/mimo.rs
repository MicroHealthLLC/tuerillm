//! MiMo-V2 (`mimo2`) kernels for the resident graph (CPU reference: `cpu/mimo2.rs`).
//!
//! * The fused `attn_qkv` tensor is registered as three row-range weights (`<name>#q`, `#k`, `#v`) so the generic
//!   attention path multiplies them like separate projections ([`upload_split_qkv`]).
//! * V comes out of its projection `hd_v` wide and is zero-padded to `hd_k` per head ([`MIMO_PAD_V_WGSL`]) so the KV cache
//!   keeps the generic `n_kv * head_dim` width.
//! * [`MIMO_ATTN_WGSL`] is causal sliding-window / global attention with a per-head sink (an initial softmax state
//!   `(m = sink, l = 1)` with a zero value) that writes the output compact (`hd_v` per head) and pre-multiplied by
//!   `attention.value_scale` (linear, so it commutes with the bias-free `attn_output`).
//!
//! Sink and window semantics follow llama.cpp `build_attn` for `mimo2` (`attn_sinks`, `LLAMA_SWA_TYPE_STANDARD`).

use std::collections::HashMap;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use tllm_gguf::{Gguf, TensorInfo};

use super::Rec;
use crate::backend::GpuWeightBuffer;
use crate::config::DesktopModelConfig;
use crate::file_views::FileViews;
use crate::metal_mem::{upload_weight, Backing};
use crate::wview::WeightView;

pub const MIMO_PAD_V_WGSL: &str = r#"
struct Params {
    rows: u32,
    vd: u32,
    hd: u32,
    wg_x: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.rows * p.hd) {
        return;
    }
    let r = i / p.hd;
    let d = i % p.hd;
    dst[i] = select(0.0, src[r * p.vd + d], d < p.vd);
}
"#;

pub const MIMO_ATTN_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    vd: u32,
    start_pos: u32,
    window: u32,
    has_sink: u32,
    scale: f32,
    vscale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read> sinks: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<f32, 256>;
var<workgroup> sc: array<f32, 128>;

// One workgroup per (query head, token). Online softmax over blocks of 128 cached positions; thread `t` owns output
// dims `t` and `t + 128` (value dim <= 256). The sink seeds the softmax state with (m = sink, l = 1), value 0.
@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let tok = wg.y;
    let t = lid.x;
    let hd = params.hd;
    let vd = params.vd;
    let group = max(params.n_qh / params.n_kvh, 1u);
    let kvh = min(h / group, params.n_kvh - 1u);
    let kvd = params.n_kvh * hd;
    let abs_pos = params.start_pos + tok;
    let len = abs_pos + 1u;
    var k_start: u32 = 0u;
    if (params.window > 0u && len > params.window) {
        k_start = len - params.window;
    }

    for (var d: u32 = t; d < hd; d = d + 128u) {
        qs[d] = q[(tok * params.n_qh + h) * hd + d];
    }
    workgroupBarrier();

    var m: f32 = -3.0e38;
    var l: f32 = 0.0;
    if (params.has_sink != 0u) {
        m = sinks[h];
        l = 1.0;
    }
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var start: u32 = k_start;
    loop {
        if (start >= len) {
            break;
        }
        let n = min(128u, len - start);
        var s: f32 = -3.0e38;
        if (t < n) {
            let base = (start + t) * kvd + kvh * hd;
            var dot_acc: f32 = 0.0;
            for (var d: u32 = 0u; d < hd; d = d + 1u) {
                dot_acc = dot_acc + qs[d] * kc[base + d];
            }
            s = dot_acc * params.scale;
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
            if (t < vd) {
                acc0 = acc0 + p * vc[vb + t];
            }
            if (t + 128u < vd) {
                acc1 = acc1 + p * vc[vb + t + 128u];
            }
        }
        m = bm;
        workgroupBarrier();
        start = start + 128u;
    }

    let inv = params.vscale / max(l, 1.0e-30);
    let ob = (tok * params.n_qh + h) * vd;
    if (t < vd) {
        out[ob + t] = acc0 * inv;
    }
    if (t + 128u < vd) {
        out[ob + t + 128u] = acc1 * inv;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PadParams {
    rows: u32,
    vd: u32,
    hd: u32,
    wg_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    vd: u32,
    start_pos: u32,
    window: u32,
    has_sink: u32,
    scale: f32,
    vscale: f32,
    _p: [u32; 3],
}

pub(crate) struct MimoPipes {
    pad_v: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
    l_pad: wgpu::BindGroupLayout,
    l_attn: wgpu::BindGroupLayout,
    /// Per physical layer: `attn_sinks` as an F32 buffer (`None`: no sink, or not a MiMo layer).
    pub(crate) sinks: Vec<Option<wgpu::Buffer>>,
}

impl MimoPipes {
    pub(crate) fn new(device: &wgpu::Device, sinks: Vec<Option<wgpu::Buffer>>) -> Self {
        let entry = |b, ty| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let uni = |b| entry(b, wgpu::BufferBindingType::Uniform);
        let sto = |b, ro| entry(b, wgpu::BufferBindingType::Storage { read_only: ro });
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let l_pad = layout("mimo-pad-v", &[uni(0), sto(1, true), sto(2, false)]);
        let l_attn =
            layout("mimo-attn", &[uni(0), sto(1, true), sto(2, true), sto(3, true), sto(4, true), sto(5, false)]);
        let make = |label: &str, src: &str, l: &wgpu::BindGroupLayout| {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) },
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
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            pad_v: make("mimo-pad-v", MIMO_PAD_V_WGSL, &l_pad),
            attn: make("mimo-attn", MIMO_ATTN_WGSL, &l_attn),
            l_pad,
            l_attn,
            sinks,
        }
    }

    pub(crate) fn names(&self, out: &mut HashMap<usize, String>) {
        out.insert(&self.pad_v as *const wgpu::ComputePipeline as usize, "mimo/pad_v".to_owned());
        out.insert(&self.attn as *const wgpu::ComputePipeline as usize, "mimo/attn".to_owned());
    }

    /// `dst[rows, hd] = pad(src[rows, vd])`.
    pub(crate) fn pad_v(
        &self,
        r: &mut Rec,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        rows: usize,
        vd: usize,
        hd: usize,
    ) -> Result<()> {
        let len = rows * hd;
        let g = r.elem_groups(len);
        let prm = PadParams { rows: rows as u32, vd: vd as u32, hd: hd as u32, wg_x: g.0 };
        r.dispatch(&self.pad_v, &self.l_pad, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// Attention for `m` tokens at `start_pos..`: `out[m, n_qh * vd]` (scaled by `vscale`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention(
        &self,
        r: &mut Rec,
        (q, kc, vc): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        sinks: Option<&wgpu::Buffer>,
        dummy: &wgpu::Buffer,
        out: &wgpu::Buffer,
        (n_qh, n_kvh, hd, vd): (usize, usize, usize, usize),
        (m, start_pos, window): (usize, usize, usize),
        (scale, vscale): (f32, f32),
    ) -> Result<()> {
        let prm = AttnParams {
            n_qh: n_qh as u32,
            n_kvh: n_kvh as u32,
            hd: hd as u32,
            vd: vd as u32,
            start_pos: start_pos as u32,
            window: window as u32,
            has_sink: u32::from(sinks.is_some()),
            scale,
            vscale,
            _p: [0; 3],
        };
        r.dispatch(
            &self.attn,
            &self.l_attn,
            &[q, kc, vc, sinks.unwrap_or(dummy), out],
            bytemuck::bytes_of(&prm),
            (n_qh as u32, m as u32, 1),
        )
    }
}

/// Register the fused `attn_qkv` tensor `t` as the three row-range weights `<name>#q`, `#k`, `#v`.
pub(crate) fn upload_split_qkv(
    device: &wgpu::Device,
    gguf: &Gguf,
    t: &TensorInfo,
    cfg: &DesktopModelConfig,
    layer: usize,
    file_views: Option<&FileViews>,
    weights: &mut HashMap<String, GpuWeightBuffer>,
) -> Result<()> {
    let bytes = gguf.tensor_bytes(t)?;
    let n_kv = cfg.n_kv_heads_per_layer.get(layer).copied().unwrap_or(cfg.n_kv_heads).max(1);
    let rows = [cfg.n_q_heads * cfg.head_dim, n_kv * cfg.head_dim, n_kv * cfg.v_head_dim];
    anyhow::ensure!(
        rows.iter().sum::<usize>() == t.dims[1] as usize,
        "{}: {} rows != q+k+v rows {}",
        t.name,
        t.dims[1],
        rows.iter().sum::<usize>()
    );
    let row_bytes = t.ty.bytes_for(t.dims[0]);
    let mut start = 0usize;
    for (suffix, n) in ["q", "k", "v"].into_iter().zip(rows) {
        let (off, len) = (start * row_bytes, n * row_bytes);
        let name = format!("{}#{suffix}", t.name);
        let buf: WeightView = match file_views.and_then(|f| f.view(t, off, len)) {
            Some(v) => v,
            None => upload_weight(device, &name, &bytes[off..off + len], Backing::Mmap).into(),
        };
        let mut gw = GpuWeightBuffer::single(t.ty, buf, n);
        gw.scale = crate::cpu::dense_weight_scale(gguf, &t.name, t.ty);
        weights.insert(name, gw);
        start += n;
    }
    Ok(())
}
