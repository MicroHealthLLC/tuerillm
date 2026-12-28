//! Pure-WGSL compute shaders compiled at runtime by `wgpu`/`naga` (zero external shader compilers).
//!
//! Covers the hot inner-loop LLM operators directly over packed GGUF storage buffers so 4–16 GB
//! GPUs and Apple Silicon unified-memory systems never suffer F32 weight bloat:
//! - `RMS_NORM_WGSL`: parallel `workgroup_size(256)` RMSNorm.
//! - `MATVEC_F32_WGSL` & `MATVEC_F16_WGSL`: FP32 and packed FP16 matrix-vector / small-batch matmul.
//! - `MATVEC_Q8_0_WGSL` & `MATVEC_Q4_K_WGSL`: in-register quantized GGUF matmul directly on raw
//!   packed GGUF bytes (`34 B / 32 weights` and `144 B / 256 weights`).
//! - `SILU_MUL_WGSL` & `GELU_MUL_WGSL`: fused SwiGLU / GeGLU elementwise activations.
//! - `ROPE_WGSL`: interleaved (`neox == 0`) and NEOX (`neox == 1`) rotary position embeddings.

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Parallel workgroup RMSNorm (`workgroup_size(256)`): one workgroup per row.
pub const RMS_NORM_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    if (row >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let dim = params.dim;
    let base = row * dim;

    var sum_sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) {
        let v = x[base + i];
        sum_sq = sum_sq + v * v;
        i = i + 256u;
    }
    smem[tid] = sum_sq;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_rms = inverseSqrt(smem[0] / f32(dim) + params.eps);
    var j: u32 = tid;
    while (j < dim) {
        out[base + j] = x[base + j] * inv_rms * w[j];
        j = j + 256u;
    }
}
"#;

/// FP32 matrix-vector / small-batch matmul: `y[r, o] = sum_k x[r, k] * w[o, k]`.
pub const MATVEC_F32_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.x;
    let r = wg.y;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let x_base = r * n_in;
    let w_base = o * n_in;

    var acc: f32 = 0.0;
    var k: u32 = tid;
    while (k < n_in) {
        acc = acc + x[x_base + k] * w[w_base + k];
        k = k + 64u;
    }
    smem[tid] = acc;
    workgroupBarrier();

    var s: u32 = 32u;
    while (s > 0u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        out[r * params.n_out + o] = smem[0];
    }
}
"#;

/// Packed FP16 matrix-vector / small-batch matmul directly on raw GGUF F16 weight bytes.
pub const MATVEC_F16_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<f32, 64>;

fn load_u16(byte_off: u32) -> u32 {
    let word_idx = byte_off >> 2u;
    let shift = (byte_off & 3u) * 8u;
    let lo = w_u32[word_idx];
    if (shift <= 16u) {
        return (lo >> shift) & 0xffffu;
    }
    let hi = w_u32[word_idx + 1u];
    return ((lo >> 24u) | ((hi & 0xffu) << 8u)) & 0xffffu;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.x;
    let r = wg.y;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let x_base = r * n_in;
    let row_byte_base = o * n_in * 2u;

    var acc: f32 = 0.0;
    var pair: u32 = tid;
    let n_pairs = n_in >> 1u;
    while (pair < n_pairs) {
        let b_off = row_byte_base + pair * 4u;
        var word: u32;
        if ((b_off & 3u) == 0u) {
            word = w_u32[b_off >> 2u];
        } else {
            word = load_u16(b_off) | (load_u16(b_off + 2u) << 16u);
        }
        let vals = unpack2x16float(word);
        let k = pair * 2u;
        acc = acc + x[x_base + k] * vals.x + x[x_base + k + 1u] * vals.y;
        pair = pair + 64u;
    }
    if (tid == 0u && (n_in & 1u) != 0u) {
        let last = n_in - 1u;
        let h = load_u16(row_byte_base + last * 2u);
        let val = unpack2x16float(h).x;
        acc = acc + x[x_base + last] * val;
    }

    smem[tid] = acc;
    workgroupBarrier();

    var s: u32 = 32u;
    while (s > 0u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        out[r * params.n_out + o] = smem[0];
    }
}
"#;

/// Packed GGUF `Q8_0` matrix-vector / small-batch matmul directly on raw 34-byte blocks
/// (`f16 d` + `32 x i8`). Zero F32 expansion in VRAM.
pub const MATVEC_Q8_0_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<f32, 64>;

fn load_u8(byte_off: u32) -> u32 {
    let word = w_u32[byte_off >> 2u];
    return (word >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn load_u16(byte_off: u32) -> u32 {
    return load_u8(byte_off) | (load_u8(byte_off + 1u) << 8u);
}

fn sign_ext_i8(b: u32) -> f32 {
    let s = select(i32(b), i32(b) - 256, b >= 128u);
    return f32(s);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.x;
    let r = wg.y;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_blocks = n_in / 32u;
    let row_bytes = n_blocks * 34u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var blk: u32 = tid;
    while (blk < n_blocks) {
        let b_off = row_base + blk * 34u;
        let d = unpack2x16float(load_u16(b_off)).x;
        let x_off = x_base + blk * 32u;
        var bsum: f32 = 0.0;
        for (var j: u32 = 0u; j < 32u; j = j + 1u) {
            let q = sign_ext_i8(load_u8(b_off + 2u + j));
            bsum = bsum + x[x_off + j] * q;
        }
        acc = acc + d * bsum;
        blk = blk + 64u;
    }

    smem[tid] = acc;
    workgroupBarrier();

    var s: u32 = 32u;
    while (s > 0u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        out[r * params.n_out + o] = smem[0];
    }
}
"#;

/// Packed GGUF `Q4_K` matrix-vector / small-batch matmul directly on raw 144-byte super-blocks
/// (`f16 d`, `f16 dmin`, `scales[12]`, `qs[128]` -> 256 weights). Exact match to `tllm_core::ops::dequant_q4_k`.
pub const MATVEC_Q4_K_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<f32, 64>;

fn load_u8(byte_off: u32) -> u32 {
    let word = w_u32[byte_off >> 2u];
    return (word >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn load_u16(byte_off: u32) -> u32 {
    return load_u8(byte_off) | (load_u8(byte_off + 1u) << 8u);
}

fn get_scale_min_k4(j: u32, sc_off: u32) -> vec2<u32> {
    if (j < 4u) {
        let sc = load_u8(sc_off + j) & 63u;
        let mn = load_u8(sc_off + j + 4u) & 63u;
        return vec2<u32>(sc, mn);
    } else {
        let q_j4 = load_u8(sc_off + j + 4u);
        let q_jm4 = load_u8(sc_off + j - 4u);
        let q_j = load_u8(sc_off + j);
        let sc = (q_j4 & 0x0fu) | ((q_jm4 >> 6u) << 4u);
        let mn = (q_j4 >> 4u) | ((q_j >> 6u) << 4u);
        return vec2<u32>(sc, mn);
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.x;
    let r = wg.y;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_sb = n_in / 256u;
    let row_bytes = n_sb * 144u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var sb: u32 = tid;
    while (sb < n_sb) {
        let b_off = row_base + sb * 144u;
        let d = unpack2x16float(load_u16(b_off)).x;
        let dmin = unpack2x16float(load_u16(b_off + 2u)).x;
        let sc_off = b_off + 4u;
        let qs_off = b_off + 16u;
        let x_sb = x_base + sb * 256u;

        for (var chunk: u32 = 0u; chunk < 4u; chunk = chunk + 1u) {
            let sm1 = get_scale_min_k4(2u * chunk, sc_off);
            let sm2 = get_scale_min_k4(2u * chunk + 1u, sc_off);
            let d1 = d * f32(sm1.x);
            let min1 = dmin * f32(sm1.y);
            let d2 = d * f32(sm2.x);
            let min2 = dmin * f32(sm2.y);

            let q_chunk = qs_off + chunk * 32u;
            let x_chunk = x_sb + chunk * 64u;
            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let qb = load_u8(q_chunk + l);
                let w0 = d1 * f32(qb & 0x0fu) - min1;
                let w1 = d2 * f32(qb >> 4u) - min2;
                acc = acc + x[x_chunk + l] * w0 + x[x_chunk + 32u + l] * w1;
            }
        }
        sb = sb + 64u;
    }

    smem[tid] = acc;
    workgroupBarrier();

    var s: u32 = 32u;
    while (s > 0u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        out[r * params.n_out + o] = smem[0];
    }
}
"#;

/// Fused SwiGLU elementwise activation: `out[i] = silu(gate[i]) * up[i]`.
pub const SILU_MUL_WGSL: &str = r#"
struct Params {
    len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    let g = gate[i];
    let s = g / (1.0 + exp(-g));
    out[i] = s * up[i];
}
"#;

/// Fused GeGLU elementwise activation (tanh approximation): `out[i] = gelu_tanh(gate[i]) * up[i]`.
pub const GELU_MUL_WGSL: &str = r#"
struct Params {
    len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    let g = gate[i];
    // sqrt(2 / pi) = 0.7978845608
    let inner = 0.7978845608 * (g + 0.044715 * g * g * g);
    let gelu = 0.5 * g * (1.0 + tanh(inner));
    out[i] = gelu * up[i];
}
"#;

/// Rotary position embeddings supporting both interleaved (`neox == 0`) and NEOX (`neox == 1`).
/// `cos_sin` stores interleaved `[cos_t0_0..half, sin_t0_0..half]` or split via `cos` and `sin` buffers.
pub const ROPE_WGSL: &str = r#"
struct Params {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    neox: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;
@group(0) @binding(2) var<storage, read> cos_tbl: array<f32>;
@group(0) @binding(3) var<storage, read> sin_tbl: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = params.rope_dim >> 1u;
    let total = params.n_tokens * params.n_heads * half;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let k = idx % half;
    let tmp = idx / half;
    let h = tmp % params.n_heads;
    let t = tmp / params.n_heads;

    let c = cos_tbl[t * half + k];
    let s = sin_tbl[t * half + k];
    let head_base = (t * params.n_heads + h) * params.head_dim;

    var i0: u32;
    var i1: u32;
    if (params.neox != 0u) {
        i0 = head_base + k;
        i1 = head_base + half + k;
    } else {
        i0 = head_base + 2u * k;
        i1 = head_base + 2u * k + 1u;
    }

    let x0 = data[i0];
    let x1 = data[i1];
    data[i0] = x0 * c - x1 * s;
    data[i1] = x0 * s + x1 * c;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormParams {
    n_rows: u32,
    dim: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatvecParams {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemParams {
    len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    neox: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// Compiled `wgpu` compute pipelines for all core WGSL kernels.
pub struct WgpuComputePipelines {
    rms_norm: wgpu::ComputePipeline,
    matvec_f32: wgpu::ComputePipeline,
    matvec_f16: wgpu::ComputePipeline,
    matvec_q8_0: wgpu::ComputePipeline,
    matvec_q4_k: wgpu::ComputePipeline,
    silu_mul: wgpu::ComputePipeline,
    gelu_mul: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    /// Shared 4-binding layout: `(uniform, storage read, storage read, storage read_write)`.
    layout_ro_ro_rw: wgpu::BindGroupLayout,
    /// RoPE 4-binding layout: `(uniform, storage read_write, storage read, storage read)`.
    layout_rw_ro_ro: wgpu::BindGroupLayout,
}

impl WgpuComputePipelines {
    pub fn compile(device: &wgpu::Device) -> Self {
        let uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let layout_ro_ro_rw = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tllm-layout-ro-ro-rw"),
            entries: &[uniform_entry(0), storage_entry(1, true), storage_entry(2, true), storage_entry(3, false)],
        });
        let layout_rw_ro_ro = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tllm-layout-rw-ro-ro"),
            entries: &[uniform_entry(0), storage_entry(1, false), storage_entry(2, true), storage_entry(3, true)],
        });

        let make = |label: &str, wgsl: &str, layout: &wgpu::BindGroupLayout| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Self {
            rms_norm: make("rms_norm", RMS_NORM_WGSL, &layout_ro_ro_rw),
            matvec_f32: make("matvec_f32", MATVEC_F32_WGSL, &layout_ro_ro_rw),
            matvec_f16: make("matvec_f16", MATVEC_F16_WGSL, &layout_ro_ro_rw),
            matvec_q8_0: make("matvec_q8_0", MATVEC_Q8_0_WGSL, &layout_ro_ro_rw),
            matvec_q4_k: make("matvec_q4_k", MATVEC_Q4_K_WGSL, &layout_ro_ro_rw),
            silu_mul: make("silu_mul", SILU_MUL_WGSL, &layout_ro_ro_rw),
            gelu_mul: make("gelu_mul", GELU_MUL_WGSL, &layout_ro_ro_rw),
            rope: make("rope", ROPE_WGSL, &layout_rw_ro_ro),
            layout_ro_ro_rw,
            layout_rw_ro_ro,
        }
    }

    /// Execute a GPU matmul against a pre-uploaded packed weight buffer (`F32`, `F16`, `Q8_0`, or `Q4_K`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_packed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ty: tllm_gguf::GgmlType,
        w_buf: &wgpu::Buffer,
        x: &[f32],
        n_in: usize,
        n_out: usize,
        n_rows: usize,
    ) -> Result<Vec<f32>> {
        let pipeline = match ty {
            tllm_gguf::GgmlType::F32 => &self.matvec_f32,
            tllm_gguf::GgmlType::F16 => &self.matvec_f16,
            tllm_gguf::GgmlType::Q8_0 => &self.matvec_q8_0,
            tllm_gguf::GgmlType::Q4K => &self.matvec_q4_k,
            other => anyhow::bail!("no WGSL matvec kernel for {:?}", other),
        };
        let params = MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: n_rows as u32, _pad: 0 };
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("matvec_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("matvec_x"),
            contents: bytemuck::cast_slice(x),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (n_rows * n_out * std::mem::size_of::<f32>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("matvec_out"),
            size: out_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matvec_bg"),
            layout: &self.layout_ro_ro_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("matvec") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n_out as u32, n_rows as u32, 1);
        }
        readback_f32(device, queue, enc, &out_buf, n_rows * n_out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        x: &[f32],
        w: &[f32],
        n_rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let params = RmsNormParams { n_rows: n_rows as u32, dim: dim as u32, eps, _pad: 0 };
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rms_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rms_x"),
            contents: bytemuck::cast_slice(x),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rms_w"),
            contents: bytemuck::cast_slice(w),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rms_out"),
            size: ((n_rows * dim * 4) as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rms_bg"),
            layout: &self.layout_ro_ro_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rms") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.rms_norm);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n_rows as u32, 1, 1);
        }
        readback_f32(device, queue, enc, &out_buf, n_rows * dim)
    }

    pub fn gated_act_mul(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gate: &[f32],
        up: &[f32],
        use_gelu: bool,
    ) -> Result<Vec<f32>> {
        let len = gate.len().min(up.len());
        let params = ElemParams { len: len as u32, _p0: 0, _p1: 0, _p2: 0 };
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("act_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let g_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("act_gate"),
            contents: bytemuck::cast_slice(&gate[..len]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("act_up"),
            contents: bytemuck::cast_slice(&up[..len]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("act_out"),
            size: ((len * 4) as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("act_bg"),
            layout: &self.layout_ro_ro_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: g_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("act") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(if use_gelu { &self.gelu_mul } else { &self.silu_mul });
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((len as u32).div_ceil(256), 1, 1);
        }
        readback_f32(device, queue, enc, &out_buf, len)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[f32],
        cos_tbl: &[f32],
        sin_tbl: &[f32],
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        neox: bool,
    ) -> Result<Vec<f32>> {
        let params = RopeParams {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
            neox: u32::from(neox),
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rope_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let d_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rope_data"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let c_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rope_cos"),
            contents: bytemuck::cast_slice(cos_tbl),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let s_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rope_sin"),
            contents: bytemuck::cast_slice(sin_tbl),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rope_bg"),
            layout: &self.layout_rw_ro_ro,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: d_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: c_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: s_buf.as_entire_binding() },
            ],
        });
        let total = (n_tokens * n_heads * (rope_dim / 2)) as u32;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rope") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.rope);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(total.div_ceil(256).max(1), 1, 1);
        }
        readback_f32(device, queue, enc, &d_buf, data.len())
    }
}

/// Upload raw GGUF weight bytes padded to a 4-byte boundary so `array<u32>` WGSL storage access is valid.
pub fn upload_packed_weight(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let padded_len = bytes.len().div_ceil(4) * 4;
    if padded_len == bytes.len() && !bytes.is_empty() {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE,
        })
    } else {
        let mut padded = Vec::with_capacity(padded_len.max(4));
        padded.extend_from_slice(bytes);
        padded.resize(padded_len.max(4), 0);
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &padded,
            usage: wgpu::BufferUsages::STORAGE,
        })
    }
}

/// True if this `GgmlType` has a direct native WGSL storage-buffer kernel.
pub fn has_wgsl_matvec(ty: tllm_gguf::GgmlType) -> bool {
    matches!(
        ty,
        tllm_gguf::GgmlType::F32 | tllm_gguf::GgmlType::F16 | tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::Q4K
    )
}

fn readback_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut enc: wgpu::CommandEncoder,
    src: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<f32>> {
    let byte_len = (count * std::mem::size_of::<f32>()) as u64;
    if byte_len == 0 {
        queue.submit(Some(enc.finish()));
        return Ok(vec![]);
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tllm_readback"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
    queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().context("wgpu map_async channel closed")?.context("wgpu buffer map failed")?;

    let data = slice.get_mapped_range();
    let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_wgsl_shaders_parse_and_validate_with_naga() {
        let shaders = [
            ("RMS_NORM_WGSL", RMS_NORM_WGSL),
            ("MATVEC_F32_WGSL", MATVEC_F32_WGSL),
            ("MATVEC_F16_WGSL", MATVEC_F16_WGSL),
            ("MATVEC_Q8_0_WGSL", MATVEC_Q8_0_WGSL),
            ("MATVEC_Q4_K_WGSL", MATVEC_Q4_K_WGSL),
            ("SILU_MUL_WGSL", SILU_MUL_WGSL),
            ("GELU_MUL_WGSL", GELU_MUL_WGSL),
            ("ROPE_WGSL", ROPE_WGSL),
        ];
        for (name, src) in shaders {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            let mut validator =
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
            validator.validate(&module).unwrap_or_else(|e| panic!("WGSL validation failed for {name}:\n{e:#?}"));
        }
    }

    #[test]
    fn gpu_kernels_match_cpu_golden_when_adapter_present() {
        let Ok((_info, device, queue)) = crate::device::open_device(None) else {
            // Headless environment without Vulkan/Metal/DX12 hardware adapter: skip live GPU dispatch.
            return;
        };
        let pipes = WgpuComputePipelines::compile(&device);

        // 1. RMSNorm
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.05).collect();
        let w: Vec<f32> = (0..64).map(|i| 0.8 + (i % 7) as f32 * 0.1).collect();
        let gpu_rms = pipes.rms_norm(&device, &queue, &x, &w, 1, 64, 1e-5).unwrap();
        let mut cpu_rms = x.clone();
        tllm_core::ops::rms_norm(&mut cpu_rms, &w, 1e-5);
        for (g, c) in gpu_rms.iter().zip(&cpu_rms) {
            assert!((g - c).abs() < 1e-4, "rms mismatch: gpu={g} cpu={c}");
        }

        // 2. Q8_0 matvec
        let n_in = 256usize;
        let n_out = 8usize;
        let x_vec: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.03).sin()).collect();
        let w_f32: Vec<f32> = (0..n_out * n_in).map(|i| ((i as f32) * 0.07).cos() * 0.5).collect();
        let mut q8_bytes = Vec::new();
        tllm_core::ops::quantize_q8_0(&w_f32, &mut q8_bytes);
        let q8_buf = upload_packed_weight(&device, "test_q8", &q8_bytes);
        let gpu_q8 =
            pipes.matmul_packed(&device, &queue, tllm_gguf::GgmlType::Q8_0, &q8_buf, &x_vec, n_in, n_out, 1).unwrap();
        let mut row_deq = vec![0.0f32; n_in];
        for o in 0..n_out {
            let row_bytes = n_in / 32 * 34;
            tllm_core::ops::dequant_q8_0(&q8_bytes[o * row_bytes..(o + 1) * row_bytes], &mut row_deq);
            let cpu_dot: f32 = row_deq.iter().zip(&x_vec).map(|(a, b)| a * b).sum();
            assert!((gpu_q8[o] - cpu_dot).abs() < 1e-3, "q8_0 mismatch row {o}: gpu={} cpu={cpu_dot}", gpu_q8[o]);
        }

        // 3. Q4_K matvec
        let mut q4k_bytes = Vec::new();
        tllm_core::ops::quantize_q4_k(&w_f32, &mut q4k_bytes);
        let q4k_buf = upload_packed_weight(&device, "test_q4k", &q4k_bytes);
        let gpu_q4k =
            pipes.matmul_packed(&device, &queue, tllm_gguf::GgmlType::Q4K, &q4k_buf, &x_vec, n_in, n_out, 1).unwrap();
        for o in 0..n_out {
            let row_bytes = n_in / 256 * 144;
            tllm_core::ops::dequant_q4_k(&q4k_bytes[o * row_bytes..(o + 1) * row_bytes], &mut row_deq);
            let cpu_dot: f32 = row_deq.iter().zip(&x_vec).map(|(a, b)| a * b).sum();
            assert!((gpu_q4k[o] - cpu_dot).abs() < 1e-3, "q4_k mismatch row {o}: gpu={} cpu={cpu_dot}", gpu_q4k[o]);
        }

        // 4. SiLU mul
        let gpu_silu = pipes.gated_act_mul(&device, &queue, &x, &w, false).unwrap();
        for i in 0..64 {
            let c = tllm_core::ops::silu(x[i]) * w[i];
            assert!((gpu_silu[i] - c).abs() < 1e-4);
        }
    }
}
