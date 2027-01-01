//! Pure-WGSL compute shaders compiled at runtime by `wgpu`/`naga` (zero external shader compilers).
//!
//! Covers the hot inner-loop LLM operators directly over packed GGUF storage buffers so 4–16 GB
//! GPUs and Apple Silicon unified-memory systems never suffer F32 weight bloat:
//! - `RMS_NORM_WGSL`: parallel `workgroup_size(256)` RMSNorm.
//! - `MATVEC_F32_WGSL`, `MATVEC_F16_WGSL`, & `MATVEC_BF16_WGSL`: FP32, FP16, and BF16 matmul.
//! - `MATVEC_Q4_0_WGSL`, `MATVEC_Q4_1_WGSL`, `MATVEC_Q5_0_WGSL`, `MATVEC_Q5_1_WGSL`,
//!   `MATVEC_Q8_0_WGSL`, `MATVEC_Q4_K_WGSL`, `MATVEC_Q5_K_WGSL`, `MATVEC_Q6_K_WGSL`,
//!   `MATVEC_IQ4_NL_WGSL`, `MATVEC_IQ4_XS_WGSL`, & `MATVEC_MXFP4_WGSL`:
//!   in-register quantized GGUF matmul directly on raw packed GGUF bytes.
//! - `Q2_K` / `Q3_K` matvec + prefill GEMM and the subgroup (`subgroupAdd`) decode matvec kernels for
//!   Q2_K..Q6_K / Q8_0 are generated in [`crate::kquant_shaders`]; [`WgpuComputePipelines::compile`] picks
//!   the subgroup kernels when the device was opened with `Features::SUBGROUP`.
//! - `SILU_MUL_WGSL` & `GELU_MUL_WGSL`: fused SwiGLU / GeGLU elementwise activations.
//! - `ROPE_WGSL`: interleaved (`neox == 0`) and NEOX (`neox == 1`) rotary position embeddings.
//!
//! All dispatches use 2D workgroup tiling whenever workgroup count exceeds
//! `max_compute_workgroups_per_dimension` (65,535), supporting huge vocab projections (128k–262k+).

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Parallel workgroup RMSNorm (`workgroup_size(256)`): one workgroup per row.
pub const RMS_NORM_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    wg_x: u32,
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
    let row = wg.y * params.wg_x + wg.x;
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
    out_tile_x: u32,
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
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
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
    out_tile_x: u32,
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
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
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

/// Packed BF16 matrix-vector / small-batch matmul directly on raw GGUF BF16 weight bytes.
/// Exact match to `tllm_core::ops::bf16_to_f32`.
pub const MATVEC_BF16_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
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
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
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
        let v0 = bitcast<f32>((word & 0xffffu) << 16u);
        let v1 = bitcast<f32>(word & 0xffff0000u);
        let k = pair * 2u;
        acc = acc + x[x_base + k] * v0 + x[x_base + k + 1u] * v1;
        pair = pair + 64u;
    }
    if (tid == 0u && (n_in & 1u) != 0u) {
        let last = n_in - 1u;
        let h = load_u16(row_byte_base + last * 2u);
        let val = bitcast<f32>(h << 16u);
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

/// Packed GGUF `Q4_0` matrix-vector / small-batch matmul directly on raw 18-byte blocks
/// (`f16 d` + `16 x u8` nibbles, `-8` offset -> 32 weights). Exact match to `tllm_core::ops::dequant_q4_0`.
pub const MATVEC_Q4_0_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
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

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_blocks = n_in / 32u;
    let row_bytes = n_blocks * 18u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var blk: u32 = tid;
    while (blk < n_blocks) {
        let b_off = row_base + blk * 18u;
        let d = unpack2x16float(load_u16(b_off)).x;
        let x_off = x_base + blk * 32u;
        var bsum: f32 = 0.0;
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qb = load_u8(b_off + 2u + j);
            let w0 = f32(i32(qb & 0x0fu) - 8);
            let w1 = f32(i32(qb >> 4u) - 8);
            bsum = bsum + x[x_off + j] * w0 + x[x_off + 16u + j] * w1;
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

/// Packed GGUF `Q4_1` matrix-vector / small-batch matmul directly on raw 20-byte blocks
/// (`f16 d`, `f16 m`, `16 x u8` nibbles -> 32 weights). Exact match to `tllm_core::ops::dequant_q4_1`.
pub const MATVEC_Q4_1_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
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

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_blocks = n_in / 32u;
    let row_bytes = n_blocks * 20u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var blk: u32 = tid;
    while (blk < n_blocks) {
        let b_off = row_base + blk * 20u;
        let d = unpack2x16float(load_u16(b_off)).x;
        let m = unpack2x16float(load_u16(b_off + 2u)).x;
        let x_off = x_base + blk * 32u;
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qb = load_u8(b_off + 4u + j);
            let w0 = d * f32(qb & 0x0fu) + m;
            let w1 = d * f32(qb >> 4u) + m;
            acc = acc + x[x_off + j] * w0 + x[x_off + 16u + j] * w1;
        }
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

/// Packed GGUF `Q5_0` matrix-vector / small-batch matmul directly on raw 22-byte blocks
/// (`f16 d`, `u32 qh`, `16 x u8` nibbles, `-16` offset -> 32 weights). Exact match to `tllm_core::ops::dequant_q5_0`.
pub const MATVEC_Q5_0_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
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

fn load_u32(byte_off: u32) -> u32 {
    return load_u8(byte_off)
        | (load_u8(byte_off + 1u) << 8u)
        | (load_u8(byte_off + 2u) << 16u)
        | (load_u8(byte_off + 3u) << 24u);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_blocks = n_in / 32u;
    let row_bytes = n_blocks * 22u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var blk: u32 = tid;
    while (blk < n_blocks) {
        let b_off = row_base + blk * 22u;
        let d = unpack2x16float(load_u16(b_off)).x;
        let qh = load_u32(b_off + 2u);
        let x_off = x_base + blk * 32u;
        var bsum: f32 = 0.0;
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qb = load_u8(b_off + 6u + j);
            let xh0 = ((qh >> j) << 4u) & 0x10u;
            let xh1 = (qh >> (j + 12u)) & 0x10u;
            let q0 = i32((qb & 0x0fu) | xh0) - 16;
            let q1 = i32((qb >> 4u) | xh1) - 16;
            bsum = bsum + x[x_off + j] * f32(q0) + x[x_off + 16u + j] * f32(q1);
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

/// Packed GGUF `Q5_1` matrix-vector / small-batch matmul directly on raw 24-byte blocks
/// (`f16 d`, `f16 m`, `u32 qh`, `16 x u8` nibbles -> 32 weights). Exact match to `tllm_core::ops::dequant_q5_1`.
pub const MATVEC_Q5_1_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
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

fn load_u32(byte_off: u32) -> u32 {
    return load_u8(byte_off)
        | (load_u8(byte_off + 1u) << 8u)
        | (load_u8(byte_off + 2u) << 16u)
        | (load_u8(byte_off + 3u) << 24u);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_blocks = n_in / 32u;
    let row_bytes = n_blocks * 24u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var blk: u32 = tid;
    while (blk < n_blocks) {
        let b_off = row_base + blk * 24u;
        let d = unpack2x16float(load_u16(b_off)).x;
        let m = unpack2x16float(load_u16(b_off + 2u)).x;
        let qh = load_u32(b_off + 4u);
        let x_off = x_base + blk * 32u;
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qb = load_u8(b_off + 8u + j);
            let xh0 = ((qh >> j) << 4u) & 0x10u;
            let xh1 = (qh >> (j + 12u)) & 0x10u;
            let q0 = (qb & 0x0fu) | xh0;
            let q1 = (qb >> 4u) | xh1;
            let w0 = d * f32(q0) + m;
            let w1 = d * f32(q1) + m;
            acc = acc + x[x_off + j] * w0 + x[x_off + 16u + j] * w1;
        }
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

/// Packed GGUF `Q8_0` matrix-vector / small-batch matmul directly on raw 34-byte blocks
/// (`f16 d` + `32 x i8`). Zero F32 expansion in VRAM.
pub const MATVEC_Q8_0_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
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
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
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

/// Activation rows handled per workgroup by the Q4_K matmul kernel.
pub const Q4K_ROWS_PER_WG: u32 = 4;

/// Packed GGUF `Q4_K` matrix-vector / batched matmul directly on raw 144-byte super-blocks
/// (`f16 d`, `f16 dmin`, `scales[12]`, `qs[128]` -> 256 weights). Exact match to `tllm_core::ops::dequant_q4_k`.
///
/// Layout of the work: one workgroup (64 threads) per output row and per group of up to
/// [`Q4K_ROWS_PER_WG`] activation rows, so each packed weight word is fetched **once** and applied to
/// all rows of the group (prefill streams the weights `n_rows / 4` times instead of `n_rows` times).
/// Threads split a row into 32-value sub-blocks (`superblock * 8 + j`) and read the weights as aligned
/// `u32` words and the activations as `vec4<f32>` (the previous kernel issued one `u32` load per byte).
pub const MATVEC_Q4_K_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

fn sc_byte(k: u32, s0: u32, s1: u32, s2: u32) -> u32 {
    let w = select(select(s2, s1, k < 8u), s0, k < 4u);
    return (w >> ((k & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r0 = wg.z * 4u;
    if (o >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let nr = min(4u, params.n_rows - r0);
    let tid = lid.x;
    let n_sb = params.n_in / 256u;
    let row_w = o * n_sb * 36u;
    let xs4 = params.n_in / 4u;
    let total = n_sb * 8u;

    var acc = vec4<f32>(0.0);
    var item = tid;
    while (item < total) {
        let sb = item >> 3u;
        let j = item & 7u;
        let c = j >> 1u;
        let hi = j & 1u;
        let bw = row_w + sb * 36u;
        let dd = unpack2x16float(w_u32[bw]);
        let s0 = w_u32[bw + 1u];
        let s1 = w_u32[bw + 2u];
        let s2 = w_u32[bw + 3u];
        var sc: u32;
        var mn: u32;
        if (j < 4u) {
            sc = sc_byte(j, s0, s1, s2) & 63u;
            mn = sc_byte(j + 4u, s0, s1, s2) & 63u;
        } else {
            let q_j4 = sc_byte(j + 4u, s0, s1, s2);
            let q_jm4 = sc_byte(j - 4u, s0, s1, s2);
            let q_j = sc_byte(j, s0, s1, s2);
            sc = (q_j4 & 0x0fu) | ((q_jm4 >> 6u) << 4u);
            mn = (q_j4 >> 4u) | ((q_j >> 6u) << 4u);
        }
        let qbase = bw + 4u + c * 8u;
        let xi0 = (sb * 256u + c * 64u + hi * 32u) / 4u;
        var dq = vec4<f32>(0.0);
        var sx = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let wv = w_u32[qbase + i];
            let nib = select(wv, wv >> 4u, hi == 1u) & 0x0f0f0f0fu;
            let qv = vec4<f32>(
                f32(nib & 0xffu),
                f32((nib >> 8u) & 0xffu),
                f32((nib >> 16u) & 0xffu),
                f32(nib >> 24u),
            );
            let xv0 = x4[r0 * xs4 + xi0 + i];
            dq.x = dq.x + dot(qv, xv0);
            sx.x = sx.x + dot(xv0, vec4<f32>(1.0));
            if (nr > 1u) {
                let xv1 = x4[(r0 + 1u) * xs4 + xi0 + i];
                dq.y = dq.y + dot(qv, xv1);
                sx.y = sx.y + dot(xv1, vec4<f32>(1.0));
            }
            if (nr > 2u) {
                let xv2 = x4[(r0 + 2u) * xs4 + xi0 + i];
                dq.z = dq.z + dot(qv, xv2);
                sx.z = sx.z + dot(xv2, vec4<f32>(1.0));
            }
            if (nr > 3u) {
                let xv3 = x4[(r0 + 3u) * xs4 + xi0 + i];
                dq.w = dq.w + dot(qv, xv3);
                sx.w = sx.w + dot(xv3, vec4<f32>(1.0));
            }
        }
        acc = acc + (dd.x * f32(sc)) * dq - (dd.y * f32(mn)) * sx;
        item = item + 64u;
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
        let r = smem[0];
        out[r0 * params.n_out + o] = r.x;
        if (nr > 1u) { out[(r0 + 1u) * params.n_out + o] = r.y; }
        if (nr > 2u) { out[(r0 + 2u) * params.n_out + o] = r.z; }
        if (nr > 3u) { out[(r0 + 3u) * params.n_out + o] = r.w; }
    }
}
"#;

/// Activation rows handled per workgroup by the Q5_K matmul kernel.
pub const Q5K_ROWS_PER_WG: u32 = 4;

/// Packed GGUF `Q5_K` matrix-vector / batched matmul directly on raw 176-byte super-blocks
/// (`f16 d`, `f16 dmin`, `scales[12]`, `qh[32]`, `qs[128]` -> 256 weights = 44 aligned `u32` words).
/// Exact match to `tllm_core::ops::dequant_q5_k`.
///
/// Uses aligned `u32` weight word loads, `vec4<f32>` activation loads, and processes up to
/// [`Q5K_ROWS_PER_WG`] activation rows per workgroup so each weight word is loaded once for 4 rows.
pub const MATVEC_Q5_K_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

fn sc_byte(k: u32, s0: u32, s1: u32, s2: u32) -> u32 {
    let w = select(select(s2, s1, k < 8u), s0, k < 4u);
    return (w >> ((k & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r0 = wg.z * 4u;
    if (o >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let nr = min(4u, params.n_rows - r0);
    let tid = lid.x;
    let n_sb = params.n_in / 256u;
    let row_w = o * n_sb * 44u;
    let xs4 = params.n_in / 4u;
    let total = n_sb * 8u;

    var acc = vec4<f32>(0.0);
    var item = tid;
    while (item < total) {
        let sb = item >> 3u;
        let j = item & 7u;
        let c = j >> 1u;
        let hi = j & 1u;
        let bw = row_w + sb * 44u;
        let dd = unpack2x16float(w_u32[bw]);
        let s0 = w_u32[bw + 1u];
        let s1 = w_u32[bw + 2u];
        let s2 = w_u32[bw + 3u];
        var sc: u32;
        var mn: u32;
        if (j < 4u) {
            sc = sc_byte(j, s0, s1, s2) & 63u;
            mn = sc_byte(j + 4u, s0, s1, s2) & 63u;
        } else {
            let q_j4 = sc_byte(j + 4u, s0, s1, s2);
            let q_jm4 = sc_byte(j - 4u, s0, s1, s2);
            let q_j = sc_byte(j, s0, s1, s2);
            sc = (q_j4 & 0x0fu) | ((q_jm4 >> 6u) << 4u);
            mn = (q_j4 >> 4u) | ((q_j >> 6u) << 4u);
        }
        let qhbase = bw + 4u;
        let qbase = bw + 12u + c * 8u;
        let xi0 = (sb * 256u + c * 64u + hi * 32u) / 4u;
        var dq = vec4<f32>(0.0);
        var sx = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let wv = w_u32[qbase + i];
            let hv = w_u32[qhbase + i];
            let nib = select(wv, wv >> 4u, hi == 1u) & 0x0f0f0f0fu;
            let hb = ((hv >> j) & 0x01010101u) << 4u;
            let q5 = nib | hb;
            let qv = vec4<f32>(
                f32(q5 & 0xffu),
                f32((q5 >> 8u) & 0xffu),
                f32((q5 >> 16u) & 0xffu),
                f32(q5 >> 24u),
            );
            let xv0 = x4[r0 * xs4 + xi0 + i];
            dq.x = dq.x + dot(qv, xv0);
            sx.x = sx.x + dot(xv0, vec4<f32>(1.0));
            if (nr > 1u) {
                let xv1 = x4[(r0 + 1u) * xs4 + xi0 + i];
                dq.y = dq.y + dot(qv, xv1);
                sx.y = sx.y + dot(xv1, vec4<f32>(1.0));
            }
            if (nr > 2u) {
                let xv2 = x4[(r0 + 2u) * xs4 + xi0 + i];
                dq.z = dq.z + dot(qv, xv2);
                sx.z = sx.z + dot(xv2, vec4<f32>(1.0));
            }
            if (nr > 3u) {
                let xv3 = x4[(r0 + 3u) * xs4 + xi0 + i];
                dq.w = dq.w + dot(qv, xv3);
                sx.w = sx.w + dot(xv3, vec4<f32>(1.0));
            }
        }
        acc = acc + (dd.x * f32(sc)) * dq - (dd.y * f32(mn)) * sx;
        item = item + 64u;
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
        let r = smem[0];
        out[r0 * params.n_out + o] = r.x;
        if (nr > 1u) { out[(r0 + 1u) * params.n_out + o] = r.y; }
        if (nr > 2u) { out[(r0 + 2u) * params.n_out + o] = r.z; }
        if (nr > 3u) { out[(r0 + 3u) * params.n_out + o] = r.w; }
    }
}
"#;

/// Activation rows handled per workgroup by the Q6_K matmul kernel.
pub const Q6K_ROWS_PER_WG: u32 = 4;

/// Packed GGUF `Q6_K` matrix-vector / batched matmul directly on raw 210-byte super-blocks
/// (`ql[128]`, `qh[64]`, `scales[16] i8`, `f16 d` -> 256 weights). Exact match to `tllm_core::ops::dequant_q6_k`.
///
/// Splits each row into 64-weight `(superblock, half, is_idx)` slices across 64 threads, loads
/// packed weights as 32-bit words (handling 2-byte alignment of odd 210-byte blocks), loads
/// activations as `vec4<f32>`, and shares weight loads across up to [`Q6K_ROWS_PER_WG`] rows.
pub const MATVEC_Q6_K_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

fn load_u32_2b(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    if ((byte_off & 2u) == 0u) {
        return w_u32[w];
    }
    return (w_u32[w] >> 16u) | (w_u32[w + 1u] << 16u);
}

fn load_f16_2b(byte_off: u32) -> f32 {
    let w = w_u32[byte_off >> 2u];
    let bits = select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(bits).x;
}

fn sext_i8(b: u32) -> f32 {
    return f32(bitcast<i32>((b & 0xffu) << 24u) >> 24u);
}

fn unpack_q6_vec4(u: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(u & 0xffu) - 32.0,
        f32((u >> 8u) & 0xffu) - 32.0,
        f32((u >> 16u) & 0xffu) - 32.0,
        f32(u >> 24u) - 32.0,
    );
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r0 = wg.z * 4u;
    if (o >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let nr = min(4u, params.n_rows - r0);
    let tid = lid.x;
    let n_sb = params.n_in / 256u;
    let row_base = o * n_sb * 210u;
    let xs4 = params.n_in / 4u;
    let total = n_sb * 4u;

    var acc = vec4<f32>(0.0);
    var item = tid;
    while (item < total) {
        let sb = item >> 2u;
        let half_idx = (item >> 1u) & 1u;
        let is_idx = item & 1u;
        let b_off = row_base + sb * 210u;
        let d = load_f16_2b(b_off + 208u);

        let sc_base = b_off + 192u + half_idx * 8u;
        let sc_lo = load_u32_2b(sc_base);
        let sc_hi = load_u32_2b(sc_base + 4u);
        let sh = is_idx * 8u;
        let ds0 = d * sext_i8(sc_lo >> sh);
        let ds2 = d * sext_i8(sc_lo >> (16u + sh));
        let ds4 = d * sext_i8(sc_hi >> sh);
        let ds6 = d * sext_i8(sc_hi >> (16u + sh));

        let ql_base = b_off + half_idx * 64u + is_idx * 16u;
        let qh_base = b_off + 128u + half_idx * 32u + is_idx * 16u;
        let xi0 = (sb * 256u + half_idx * 128u + is_idx * 16u) / 4u;

        var p0 = vec4<f32>(0.0);
        var p2 = vec4<f32>(0.0);
        var p4 = vec4<f32>(0.0);
        var p6 = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let ql0 = load_u32_2b(ql_base + i * 4u);
            let ql32 = load_u32_2b(ql_base + 32u + i * 4u);
            let qhw = load_u32_2b(qh_base + i * 4u);

            let q1 = unpack_q6_vec4((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u));
            let q2 = unpack_q6_vec4((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u));
            let q3 = unpack_q6_vec4(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u));
            let q4 = unpack_q6_vec4(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u));

            let xi = xi0 + i;
            let xb0 = r0 * xs4 + xi;
            p0.x = p0.x + dot(q1, x4[xb0]);
            p2.x = p2.x + dot(q2, x4[xb0 + 8u]);
            p4.x = p4.x + dot(q3, x4[xb0 + 16u]);
            p6.x = p6.x + dot(q4, x4[xb0 + 24u]);
            if (nr > 1u) {
                let xb1 = (r0 + 1u) * xs4 + xi;
                p0.y = p0.y + dot(q1, x4[xb1]);
                p2.y = p2.y + dot(q2, x4[xb1 + 8u]);
                p4.y = p4.y + dot(q3, x4[xb1 + 16u]);
                p6.y = p6.y + dot(q4, x4[xb1 + 24u]);
            }
            if (nr > 2u) {
                let xb2 = (r0 + 2u) * xs4 + xi;
                p0.z = p0.z + dot(q1, x4[xb2]);
                p2.z = p2.z + dot(q2, x4[xb2 + 8u]);
                p4.z = p4.z + dot(q3, x4[xb2 + 16u]);
                p6.z = p6.z + dot(q4, x4[xb2 + 24u]);
            }
            if (nr > 3u) {
                let xb3 = (r0 + 3u) * xs4 + xi;
                p0.w = p0.w + dot(q1, x4[xb3]);
                p2.w = p2.w + dot(q2, x4[xb3 + 8u]);
                p4.w = p4.w + dot(q3, x4[xb3 + 16u]);
                p6.w = p6.w + dot(q4, x4[xb3 + 24u]);
            }
        }
        acc = acc + ds0 * p0 + ds2 * p2 + ds4 * p4 + ds6 * p6;
        item = item + 64u;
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
        let r = smem[0];
        out[r0 * params.n_out + o] = r.x;
        if (nr > 1u) { out[(r0 + 1u) * params.n_out + o] = r.y; }
        if (nr > 2u) { out[(r0 + 2u) * params.n_out + o] = r.z; }
        if (nr > 3u) { out[(r0 + 3u) * params.n_out + o] = r.w; }
    }
}
"#;

/// Packed GGUF `IQ4_NL` matrix-vector / small-batch matmul directly on raw 18-byte blocks
/// (`f16 d` + `16 x u8` non-linear 4-bit nibbles -> 32 weights). Exact match to `tllm_core::ops::dequant_iq4_nl`.
pub const MATVEC_IQ4_NL_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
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

fn kvalues_iq4nl(idx: u32) -> f32 {
    switch (idx & 0x0fu) {
        case 0u:  { return -127.0; }
        case 1u:  { return -104.0; }
        case 2u:  { return -83.0; }
        case 3u:  { return -65.0; }
        case 4u:  { return -49.0; }
        case 5u:  { return -35.0; }
        case 6u:  { return -22.0; }
        case 7u:  { return -10.0; }
        case 8u:  { return 1.0; }
        case 9u:  { return 13.0; }
        case 10u: { return 25.0; }
        case 11u: { return 38.0; }
        case 12u: { return 53.0; }
        case 13u: { return 69.0; }
        case 14u: { return 89.0; }
        default:  { return 113.0; }
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_blocks = n_in / 32u;
    let row_bytes = n_blocks * 18u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var blk: u32 = tid;
    while (blk < n_blocks) {
        let b_off = row_base + blk * 18u;
        let d = unpack2x16float(load_u16(b_off)).x;
        let x_off = x_base + blk * 32u;
        var bsum: f32 = 0.0;
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qb = load_u8(b_off + 2u + j);
            bsum = bsum
                + x[x_off + j] * kvalues_iq4nl(qb & 0x0fu)
                + x[x_off + 16u + j] * kvalues_iq4nl(qb >> 4u);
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

/// Packed GGUF `IQ4_XS` matrix-vector / small-batch matmul directly on raw 136-byte super-blocks
/// (`f16 d`, `u16 scales_h`, `scales_l[4]`, `qs[128]` -> 256 weights). Exact match to `tllm_core::ops::dequant_iq4_xs`.
pub const MATVEC_IQ4_XS_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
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

fn kvalues_iq4nl(idx: u32) -> f32 {
    switch (idx & 0x0fu) {
        case 0u:  { return -127.0; }
        case 1u:  { return -104.0; }
        case 2u:  { return -83.0; }
        case 3u:  { return -65.0; }
        case 4u:  { return -49.0; }
        case 5u:  { return -35.0; }
        case 6u:  { return -22.0; }
        case 7u:  { return -10.0; }
        case 8u:  { return 1.0; }
        case 9u:  { return 13.0; }
        case 10u: { return 25.0; }
        case 11u: { return 38.0; }
        case 12u: { return 53.0; }
        case 13u: { return 69.0; }
        case 14u: { return 89.0; }
        default:  { return 113.0; }
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_sb = n_in / 256u;
    let row_bytes = n_sb * 136u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var sb: u32 = tid;
    while (sb < n_sb) {
        let b_off = row_base + sb * 136u;
        let d = unpack2x16float(load_u16(b_off)).x;
        let scales_h = load_u16(b_off + 2u);
        let sc_l_off = b_off + 4u;
        let qs_off = b_off + 8u;
        let x_sb = x_base + sb * 256u;

        for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {
            let sc_l_byte = load_u8(sc_l_off + (ib >> 1u));
            let ls_lo = (sc_l_byte >> (4u * (ib & 1u))) & 0x0fu;
            let ls_hi = ((scales_h >> (2u * ib)) & 3u) << 4u;
            let dl = d * f32(i32(ls_lo | ls_hi) - 32);

            let q_ib = qs_off + ib * 16u;
            let x_ib = x_sb + ib * 32u;
            var bsum: f32 = 0.0;
            for (var j: u32 = 0u; j < 16u; j = j + 1u) {
                let qb = load_u8(q_ib + j);
                bsum = bsum
                    + x[x_ib + j] * kvalues_iq4nl(qb & 0x0fu)
                    + x[x_ib + 16u + j] * kvalues_iq4nl(qb >> 4u);
            }
            acc = acc + dl * bsum;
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

/// Packed GGUF `MXFP4` (OCP microscaling) matrix-vector / small-batch matmul directly on raw
/// 17-byte blocks (`u8 e8m0_scale` + `16 x u8` packed E2M1 nibbles -> 32 weights).
/// Exact match to `tllm_core::ops::dequant_mxfp4`.
pub const MATVEC_MXFP4_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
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

fn e8m0_to_f32(e: u32) -> f32 {
    if (e == 0u) {
        return bitcast<f32>(0x00400000u);
    }
    return bitcast<f32>(e << 23u);
}

fn e2m1_to_f32(nib: u32) -> f32 {
    let mag_idx = nib & 7u;
    var mag: f32 = 0.0;
    switch mag_idx {
        case 1u: { mag = 0.5; }
        case 2u: { mag = 1.0; }
        case 3u: { mag = 1.5; }
        case 4u: { mag = 2.0; }
        case 5u: { mag = 3.0; }
        case 6u: { mag = 4.0; }
        case 7u: { mag = 6.0; }
        default: { mag = 0.0; }
    }
    return select(mag, -mag, (nib & 8u) != 0u);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_blocks = n_in / 32u;
    let row_bytes = n_blocks * 17u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var blk: u32 = tid;
    while (blk < n_blocks) {
        let b_off = row_base + blk * 17u;
        let d = e8m0_to_f32(load_u8(b_off));
        let x_off = x_base + blk * 32u;
        var bsum: f32 = 0.0;
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qb = load_u8(b_off + 1u + j);
            let w0 = e2m1_to_f32(qb & 0x0fu);
            let w1 = e2m1_to_f32(qb >> 4u);
            bsum = bsum + x[x_off + j] * w0 + x[x_off + j + 16u] * w1;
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

/// Fused SwiGLU elementwise activation: `out[i] = silu(gate[i]) * up[i]`.
pub const SILU_MUL_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i >= params.len) {
        return;
    }
    let g = gate[i];
    let s = g / (1.0 + exp(-g));
    out[i] = s * up[i];
}
"#;

/// Inkling-2 SiTU-GLU over a fused `gate_up` row layout `[slot][gate(n_ff) | up(n_ff)]`:
/// `out[s, j] = beta * tanh(g / beta) * sigmoid(g) * (lb > 0 ? lb * tanh(u / lb) : u)`.
/// `tanh` arguments are clamped to +-15 (exact in f32) so fast-math backends never overflow.
pub const SITU_GLU_FUSED_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    n_ff: u32,
    _p1: u32,
    beta: f32,
    lb: f32,
    _p2: f32,
    _p3: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gu: array<f32>;
@group(0) @binding(2) var<storage, read> unused_ro: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i >= params.len) {
        return;
    }
    let s = i / params.n_ff;
    let j = i % params.n_ff;
    let base = s * 2u * params.n_ff;
    let g = gu[base + j];
    let u = gu[base + params.n_ff + j];
    let act = params.beta * tanh(clamp(g / params.beta, -15.0, 15.0)) / (1.0 + exp(-g));
    var uv = u;
    if (params.lb > 0.0) {
        uv = params.lb * tanh(clamp(u / params.lb, -15.0, 15.0));
    }
    out[i] = act * uv;
}
"#;

/// Uniform parameters of [`SITU_GLU_FUSED_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct SituParams {
    pub len: u32,
    pub wg_x: u32,
    pub n_ff: u32,
    pub _p1: u32,
    pub beta: f32,
    pub lb: f32,
    pub _p2: f32,
    pub _p3: f32,
}

/// Fused GeGLU elementwise activation (tanh approximation): `out[i] = gelu_tanh(gate[i]) * up[i]`.
pub const GELU_MUL_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i >= params.len) {
        return;
    }
    let g = gate[i];
    // sqrt(2 / pi) = 0.7978845608
    let inner = clamp(0.7978845608 * (g + 0.044715 * g * g * g), -15.0, 15.0);
    let gelu = 0.5 * g * (1.0 + tanh(inner));
    out[i] = gelu * up[i];
}
"#;

/// Activation rows handled per workgroup by the Q2_0 matmul kernel.
pub const Q2_0_ROWS_PER_WG: u32 = 4;

/// Packed GGUF `Q2_0` (ggml type 42) matrix-vector / batched matmul directly on raw 18-byte blocks
/// (`f16 d`, `qs[16]` -> 64 2-bit weights, `(q - 1) * d`). Exact match to `tllm_core::ops::dequant_q2_0`.
pub const MATVEC_Q2_0_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

fn load_u32_2b(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    if ((byte_off & 2u) == 0u) {
        return w_u32[w];
    }
    return (w_u32[w] >> 16u) | (w_u32[w + 1u] << 16u);
}

fn load_f16_2b(byte_off: u32) -> f32 {
    let w = w_u32[byte_off >> 2u];
    let bits = select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(bits).x;
}

fn unpack_q2_byte(qb: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(i32(qb & 3u) - 1),
        f32(i32((qb >> 2u) & 3u) - 1),
        f32(i32((qb >> 4u) & 3u) - 1),
        f32(i32((qb >> 6u) & 3u) - 1),
    );
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let r0 = wg.z * 4u;
    if (o >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let nr = min(4u, params.n_rows - r0);
    let tid = lid.x;
    let n_blk = params.n_in / 64u;
    let row_base = o * n_blk * 18u;
    let xs4 = params.n_in / 4u;

    var acc = vec4<f32>(0.0);
    var blk = tid;
    while (blk < n_blk) {
        let b_off = row_base + blk * 18u;
        let d = load_f16_2b(b_off);
        let xi0 = blk * 16u;
        var bs = vec4<f32>(0.0);
        for (var wi: u32 = 0u; wi < 4u; wi = wi + 1u) {
            let word = load_u32_2b(b_off + 2u + wi * 4u);
            for (var bi: u32 = 0u; bi < 4u; bi = bi + 1u) {
                let qv = unpack_q2_byte((word >> (bi * 8u)) & 0xffu);
                let xi = xi0 + wi * 4u + bi;
                bs.x = bs.x + dot(qv, x4[r0 * xs4 + xi]);
                if (nr > 1u) { bs.y = bs.y + dot(qv, x4[(r0 + 1u) * xs4 + xi]); }
                if (nr > 2u) { bs.z = bs.z + dot(qv, x4[(r0 + 2u) * xs4 + xi]); }
                if (nr > 3u) { bs.w = bs.w + dot(qv, x4[(r0 + 3u) * xs4 + xi]); }
            }
        }
        acc = acc + d * bs;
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
        let r = smem[0];
        out[r0 * params.n_out + o] = r.x;
        if (nr > 1u) { out[(r0 + 1u) * params.n_out + o] = r.y; }
        if (nr > 2u) { out[(r0 + 2u) * params.n_out + o] = r.z; }
        if (nr > 3u) { out[(r0 + 3u) * params.n_out + o] = r.w; }
    }
}
"#;

/// Build WGSL source for `IQ3_S` matvec (embedding `tllm_core::iq_grids::IQ3S_GRID` directly).
pub fn matvec_iq3_s_wgsl() -> String {
    let mut grid = String::with_capacity(6200);
    grid.push_str("const iq3s_grid = array<u32, 512>(\n");
    for (i, &v) in tllm_core::iq_grids::IQ3S_GRID.iter().enumerate() {
        if i % 8 == 0 {
            grid.push_str("    ");
        }
        grid.push_str(&format!("0x{v:08x}u"));
        if i + 1 < 512 {
            grid.push_str(if i % 8 == 7 { ",\n" } else { ", " });
        } else {
            grid.push_str("\n);\n");
        }
    }
    format!(
        r#"
struct Params {{
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
}};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

{grid}
fn load_u8(byte_off: u32) -> u32 {{
    let w = w_u32[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xffu;
}}

fn load_f16_2b(byte_off: u32) -> f32 {{
    let w = w_u32[byte_off >> 2u];
    let bits = select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(bits).x;
}}

fn unpack_g4(g: u32, signs: u32, sh: u32) -> vec4<f32> {{
    let s0 = select(1.0, -1.0, ((signs >> sh) & 1u) != 0u);
    let s1 = select(1.0, -1.0, ((signs >> (sh + 1u)) & 1u) != 0u);
    let s2 = select(1.0, -1.0, ((signs >> (sh + 2u)) & 1u) != 0u);
    let s3 = select(1.0, -1.0, ((signs >> (sh + 3u)) & 1u) != 0u);
    return vec4<f32>(
        f32(g & 0xffu) * s0,
        f32((g >> 8u) & 0xffu) * s1,
        f32((g >> 16u) & 0xffu) * s2,
        f32(g >> 24u) * s3,
    );
}}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let o = wg.y * params.out_tile_x + wg.x;
    let r0 = wg.z * 4u;
    if (o >= params.n_out || r0 >= params.n_rows) {{
        return;
    }}
    let nr = min(4u, params.n_rows - r0);
    let tid = lid.x;
    let n_sb = params.n_in / 256u;
    let row_base = o * n_sb * 110u;
    let xs4 = params.n_in / 4u;
    let total = n_sb * 8u;

    var acc = vec4<f32>(0.0);
    var item = tid;
    while (item < total) {{
        let sb = item >> 3u;
        let ib32 = item & 7u;
        let b_off = row_base + sb * 110u;
        let d = load_f16_2b(b_off);
        let sc_b = load_u8(b_off + 106u + (ib32 >> 1u));
        let sc = select(sc_b & 0x0fu, sc_b >> 4u, (ib32 & 1u) != 0u);
        let db = d * f32(1u + 2u * sc);
        let qh = load_u8(b_off + 66u + ib32);
        let xi0 = (sb * 256u + ib32 * 32u) / 4u;
        var bs = vec4<f32>(0.0);
        for (var l: u32 = 0u; l < 4u; l = l + 1u) {{
            let qs0 = load_u8(b_off + 2u + ib32 * 8u + 2u * l);
            let qs1 = load_u8(b_off + 2u + ib32 * 8u + 2u * l + 1u);
            let signs = load_u8(b_off + 74u + ib32 * 4u + l);
            let g1 = iq3s_grid[qs0 | ((qh << (8u - 2u * l)) & 256u)];
            let g2 = iq3s_grid[qs1 | ((qh << (7u - 2u * l)) & 256u)];
            let qv0 = unpack_g4(g1, signs, 0u);
            let qv1 = unpack_g4(g2, signs, 4u);
            let xi = xi0 + 2u * l;
            bs.x = bs.x + dot(qv0, x4[r0 * xs4 + xi]) + dot(qv1, x4[r0 * xs4 + xi + 1u]);
            if (nr > 1u) {{ bs.y = bs.y + dot(qv0, x4[(r0 + 1u) * xs4 + xi]) + dot(qv1, x4[(r0 + 1u) * xs4 + xi + 1u]); }}
            if (nr > 2u) {{ bs.z = bs.z + dot(qv0, x4[(r0 + 2u) * xs4 + xi]) + dot(qv1, x4[(r0 + 2u) * xs4 + xi + 1u]); }}
            if (nr > 3u) {{ bs.w = bs.w + dot(qv0, x4[(r0 + 3u) * xs4 + xi]) + dot(qv1, x4[(r0 + 3u) * xs4 + xi + 1u]); }}
        }}
        acc = acc + db * bs;
        item = item + 64u;
    }}

    smem[tid] = acc;
    workgroupBarrier();
    var s: u32 = 32u;
    while (s > 0u) {{
        if (tid < s) {{
            smem[tid] = smem[tid] + smem[tid + s];
        }}
        workgroupBarrier();
        s = s >> 1u;
    }}
    if (tid == 0u) {{
        let r = smem[0];
        out[r0 * params.n_out + o] = r.x;
        if (nr > 1u) {{ out[(r0 + 1u) * params.n_out + o] = r.y; }}
        if (nr > 2u) {{ out[(r0 + 2u) * params.n_out + o] = r.z; }}
        if (nr > 3u) {{ out[(r0 + 3u) * params.n_out + o] = r.w; }}
    }}
}}
"#
    )
}

/// i-quant kernel families generated from one shared WGSL skeleton (dense matvec and grouped
/// `MUL_MAT_ID`). Block layouts and decode formulas are ported from llama.cpp (`ggml-common.h`,
/// `dequant_funcs.glsl`) and mirror `tllm_core::ops::dequant_iq*` exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IqKind {
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq1S,
    Iq1M,
    Iq4Nl,
    Iq4Xs,
}

/// Append a `const NAME = array<u32, N>(...)` WGSL table built from a Rust `u32` table.
pub(crate) fn wgsl_u32_table(dst: &mut String, name: &str, table: &[u32]) {
    // Module-scope `const` arrays indexed dynamically are materialised per invocation by naga (local memory;
    // 7 GB/s for the 8 KiB IQ2_S grid). The table lives in workgroup memory instead and is filled once per
    // workgroup by `<name>_init`, which [`inject_table_init`] calls at the top of `main`.
    let n = table.len();
    dst.push_str(&format!("const {name}_c = array<u32, {n}>(\n"));
    for (i, &v) in table.iter().enumerate() {
        if i % 8 == 0 {
            dst.push_str("    ");
        }
        dst.push_str(&format!("0x{v:08x}u"));
        if i + 1 < n {
            dst.push_str(if i % 8 == 7 { ",\n" } else { ", " });
        } else {
            dst.push_str("\n);\n");
        }
    }
    dst.push_str(&format!(
        "var<workgroup> {name}: array<u32, {n}>;\nfn {name}_init(tid: u32, nt: u32) {{\n    for (var i: u32 = tid; i < {n}u; i = i + nt) {{\n        {name}[i] = {name}_c[i];\n    }}\n}}\n"
    ));
}

/// Insert the `<table>_init` calls + one `workgroupBarrier()` at the top of `fn main` for every table emitted by
/// [`wgsl_u32_table`] (no-op for sources without tables). The thread id comes from whichever local-invocation builtin
/// the entry point already declares.
/// Name the entry point gives `@builtin(<builtin>)` in its signature `sig`.
fn name_of_builtin(sig: &str, builtin: &str) -> Option<String> {
    let i = sig.find(builtin)?;
    let rest = sig[i + builtin.len()..].trim_start_matches(')').trim_start();
    Some(rest.split(':').next()?.trim().to_string())
}

pub(crate) fn inject_table_init(src: String) -> String {
    let names: Vec<String> = src
        .match_indices("_init(tid: u32, nt: u32)")
        .filter_map(|(i, _)| {
            let head = &src[..i];
            let start = head.rfind("fn ")? + 3;
            Some(head[start..].to_string())
        })
        .collect();
    if names.is_empty() {
        return src;
    }
    let Some(m) = src.find("fn main(") else { return src };
    let Some(open) = src[m..].find(") {").map(|i| i + m + 3) else { return src };
    let sig = &src[m..open];
    // Literal `@workgroup_size(x[, y[, z]])` of this entry point, when it is all integer literals.
    let wg_dims: Option<Vec<u32>> = src[..m].rfind("@workgroup_size(").and_then(|c| {
        let args = &src[c + "@workgroup_size(".len()..m];
        let args = &args[..args.find(')')?];
        args.split(',').map(|a| a.trim().trim_end_matches('u').parse::<u32>().ok()).collect()
    });
    if let Some(d) = wg_dims.as_deref().filter(|d| !d.is_empty() && d.len() <= 3) {
        let (x, y, z) = (d[0], d.get(1).copied().unwrap_or(1), d.get(2).copied().unwrap_or(1));
        let nt = x * y * z;
        let tid = if let Some(n) = name_of_builtin(sig, "local_invocation_index") {
            Some(n)
        } else {
            name_of_builtin(sig, "local_invocation_id").map(|n| match (y, z) {
                (1, 1) => format!("{n}.x"),
                (_, 1) => format!("({n}.y * {x}u + {n}.x)"),
                _ => format!("(({n}.z * {y}u + {n}.y) * {x}u + {n}.x)"),
            })
        };
        if let Some(tid) = tid {
            let mut ins = String::new();
            for n in &names {
                ins.push_str(&format!("\n    {n}_init({tid}, {nt}u);"));
            }
            ins.push_str("\n    workgroupBarrier();");
            return format!("{}{}{}", &src[..open], ins, &src[open..]);
        }
    }
    let wg_128 = src[..m].rfind("@compute").is_some_and(|c| src[c..m].contains("workgroup_size(16, 8"));
    let name_of = |builtin: &str| -> Option<String> {
        let i = sig.find(builtin)?;
        let rest = &sig[i + builtin.len()..];
        let rest = rest.trim_start_matches(')').trim_start();
        Some(rest.split(':').next()?.trim().to_string())
    };
    let (tid, nt) = if let Some(n) = name_of("local_invocation_index") {
        (n, if wg_128 { 128 } else { 64 })
    } else if let Some(n) = name_of("local_invocation_id") {
        if wg_128 {
            (format!("({n}.y * 16u + {n}.x)"), 128)
        } else {
            (format!("{n}.x"), 64)
        }
    } else {
        return src;
    };
    let mut ins = String::new();
    for n in names {
        ins.push_str(&format!("\n    {n}_init({tid}, {nt}u);"));
    }
    ins.push_str("\n    workgroupBarrier();");
    format!("{}{}{}", &src[..open], ins, &src[open..])
}

/// Two output rows' 8-weight entry against up to four activation rows, loading each activation vector once.
const ENTRY_XDOT_PAIR: &str = r#"
fn pair(a: vec4<f32>, b: vec4<f32>) -> array<vec4<f32>, 2> {
    return array<vec4<f32>, 2>(a, b);
}

fn xdot_pair(q0a: vec4<f32>, q0b: vec4<f32>, q1a: vec4<f32>, q1b: vec4<f32>, xi: u32) -> array<vec4<f32>, 2> {
    var r0 = vec4<f32>(0.0);
    var r1 = vec4<f32>(0.0);
    let xa = x4[g_xb.x + xi];
    let xb = x4[g_xb.x + xi + 1u];
    r0.x = dot(q0a, xa) + dot(q0b, xb);
    r1.x = dot(q1a, xa) + dot(q1b, xb);
    if (g_nr > 1u) {
        let ya = x4[g_xb.y + xi];
        let yb = x4[g_xb.y + xi + 1u];
        r0.y = dot(q0a, ya) + dot(q0b, yb);
        r1.y = dot(q1a, ya) + dot(q1b, yb);
    }
    if (g_nr > 2u) {
        let za = x4[g_xb.z + xi];
        let zb = x4[g_xb.z + xi + 1u];
        r0.z = dot(q0a, za) + dot(q0b, zb);
        r1.z = dot(q1a, za) + dot(q1b, zb);
    }
    if (g_nr > 3u) {
        let wa = x4[g_xb.w + xi];
        let wb = x4[g_xb.w + xi + 1u];
        r0.w = dot(q0a, wa) + dot(q0b, wb);
        r1.w = dot(q1a, wa) + dot(q1b, wb);
    }
    return array<vec4<f32>, 2>(r0, r1);
}
"#;

const IQ_COMMON_WGSL: &str = r#"
var<private> g_xb: vec4<u32>;
var<private> g_nr: u32;

fn load_u8(byte_off: u32) -> u32 {
    let w = w_u32[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn load_u32_2b(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    if ((byte_off & 2u) == 0u) {
        return w_u32[w];
    }
    return (w_u32[w] >> 16u) | (w_u32[w + 1u] << 16u);
}

fn load_u16(byte_off: u32) -> u32 {
    let w = w_u32[byte_off >> 2u];
    return select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
}

fn load_f16_2b(byte_off: u32) -> f32 {
    return unpack2x16float(load_u16(byte_off)).x;
}

fn unpack_g4(g: u32, signs: u32, sh: u32) -> vec4<f32> {
    let s0 = select(1.0, -1.0, ((signs >> sh) & 1u) != 0u);
    let s1 = select(1.0, -1.0, ((signs >> (sh + 1u)) & 1u) != 0u);
    let s2 = select(1.0, -1.0, ((signs >> (sh + 2u)) & 1u) != 0u);
    let s3 = select(1.0, -1.0, ((signs >> (sh + 3u)) & 1u) != 0u);
    return vec4<f32>(
        f32(g & 0xffu) * s0,
        f32((g >> 8u) & 0xffu) * s1,
        f32((g >> 16u) & 0xffu) * s2,
        f32(g >> 24u) * s3,
    );
}

// Per-row dot of one 4-weight vector against activation vec4 `xi` of up to four rows.
fn xdot(q: vec4<f32>, xi: u32) -> vec4<f32> {
    var r = vec4<f32>(0.0);
    r.x = dot(q, x4[g_xb.x + xi]);
    if (g_nr > 1u) { r.y = dot(q, x4[g_xb.y + xi]); }
    if (g_nr > 2u) { r.z = dot(q, x4[g_xb.z + xi]); }
    if (g_nr > 3u) { r.w = dot(q, x4[g_xb.w + xi]); }
    return r;
}
"#;

const IQ_KSIGNS_WGSL: &str = r#"
fn ksign(i: u32) -> u32 {
    return (ksigns_iq2xs[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}
"#;

const IQ_IQ1_WGSL: &str = r#"
// Four grid values (2-bit sign-extended, 8 per entry) of IQ1 grid entry `idx`, half 0 or 4.
fn iq1_vals(idx: u32, half: u32) -> vec4<f32> {
    let word = iq1_grid[idx >> 1u];
    let sh = (idx & 1u) * 16u + half * 2u;
    return vec4<f32>(
        f32(i32((word >> sh) << 30u) >> 30u),
        f32(i32((word >> (sh + 2u)) << 30u) >> 30u),
        f32(i32((word >> (sh + 4u)) << 30u) >> 30u),
        f32(i32((word >> (sh + 6u)) << 30u) >> 30u),
    );
}

fn iq1_part(idx: u32, neg: bool, xi: u32) -> vec4<f32> {
    let delta = select(0.125, -0.125, neg);
    return xdot(iq1_vals(idx, 0u) + vec4<f32>(delta), xi) + xdot(iq1_vals(idx, 4u) + vec4<f32>(delta), xi + 1u);
}
"#;

const IQ_IQ4_WGSL: &str = r#"
fn kvq(n: u32) -> f32 {
    let hi = (n & 8u) != 0u;
    let w = select(select(0xbfad9881u, 0xf6eaddcfu, (n & 4u) != 0u), select(0x26190d01u, 0x71594535u, (n & 4u) != 0u), hi);
    return f32(bitcast<i32>(w << (24u - (n & 3u) * 8u)) >> 24u);
}

fn kv4(word: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(
        kvq((word >> sh) & 15u),
        kvq((word >> (sh + 8u)) & 15u),
        kvq((word >> (sh + 16u)) & 15u),
        kvq((word >> (sh + 24u)) & 15u),
    );
}

// 32 weights: 16 nibble-bytes at `qoff`; low nibbles are weights 0..16, high nibbles 16..32.
fn iq4_group(qoff: u32, xi0: u32) -> vec4<f32> {
    var s = vec4<f32>(0.0);
    for (var w: u32 = 0u; w < 4u; w = w + 1u) {
        let word = load_u32_2b(qoff + w * 4u);
        s = s + xdot(kv4(word, 0u), xi0 + w) + xdot(kv4(word, 4u), xi0 + 4u + w);
    }
    return s;
}
"#;

impl IqKind {
    /// `(block bytes, weights per block, 32-weight items per block, per-item WGSL body)`.
    fn spec(self) -> (u32, u32, u32, &'static str) {
        match self {
            IqKind::Iq2Xxs => (
                66,
                256,
                8,
                r#"
        let d = load_f16_2b(b_off);
        let off = b_off + 2u + it * 8u;
        let qw = load_u32_2b(off);
        let aux = load_u32_2b(off + 4u);
        let db = d * (0.5 + f32(aux >> 28u)) * 0.25;
        var bs = vec4<f32>(0.0);
        for (var l: u32 = 0u; l < 4u; l = l + 1u) {
            let gi = ((qw >> (8u * l)) & 0xffu) * 2u;
            let signs = ksign((aux >> (7u * l)) & 127u);
            let xi = xi0 + 2u * l;
            bs = bs + xdot(unpack_g4(iq2xxs_grid[gi], signs, 0u), xi)
                + xdot(unpack_g4(iq2xxs_grid[gi + 1u], signs, 4u), xi + 1u);
        }
        acc = acc + db * bs;
"#,
            ),
            IqKind::Iq2Xs => (
                74,
                256,
                8,
                r#"
        let d = load_f16_2b(b_off);
        let off = b_off + 2u + it * 8u;
        let q0 = load_u32_2b(off);
        let q1 = load_u32_2b(off + 4u);
        let sc = load_u8(b_off + 66u + it);
        let db0 = d * (0.5 + f32(sc & 15u)) * 0.25;
        let db1 = d * (0.5 + f32(sc >> 4u)) * 0.25;
        for (var l: u32 = 0u; l < 4u; l = l + 1u) {
            let qw = select(q0, q1, l >= 2u);
            let q = (qw >> (16u * (l & 1u))) & 0xffffu;
            let gi = (q & 511u) * 2u;
            let signs = ksign(q >> 9u);
            let dl = select(db0, db1, l >= 2u);
            let xi = xi0 + 2u * l;
            acc = acc + dl * (xdot(unpack_g4(iq2xs_grid[gi], signs, 0u), xi)
                + xdot(unpack_g4(iq2xs_grid[gi + 1u], signs, 4u), xi + 1u));
        }
"#,
            ),
            IqKind::Iq2S => (
                82,
                256,
                8,
                r#"
        let d = load_f16_2b(b_off);
        let qsw = load_u32_2b(b_off + 2u + it * 4u);
        let sgw = load_u32_2b(b_off + 34u + it * 4u);
        let qh = load_u8(b_off + 66u + it);
        let sc = load_u8(b_off + 74u + it);
        let db0 = d * (0.5 + f32(sc & 15u)) * 0.25;
        let db1 = d * (0.5 + f32(sc >> 4u)) * 0.25;
        for (var l: u32 = 0u; l < 4u; l = l + 1u) {
            let gi = (((qsw >> (8u * l)) & 0xffu) | ((qh << (8u - 2u * l)) & 0x300u)) * 2u;
            let signs = (sgw >> (8u * l)) & 0xffu;
            let dl = select(db0, db1, l >= 2u);
            let xi = xi0 + 2u * l;
            acc = acc + dl * (xdot(unpack_g4(iq2s_grid[gi], signs, 0u), xi)
                + xdot(unpack_g4(iq2s_grid[gi + 1u], signs, 4u), xi + 1u));
        }
"#,
            ),
            IqKind::Iq3Xxs => (
                98,
                256,
                8,
                r#"
        let d = load_f16_2b(b_off);
        let off = b_off + 2u + it * 8u;
        let qa = load_u32_2b(off);
        let qb = load_u32_2b(off + 4u);
        let aux = load_u32_2b(b_off + 66u + it * 4u);
        let db = d * (0.5 + f32(aux >> 28u)) * 0.5;
        var bs = vec4<f32>(0.0);
        for (var l: u32 = 0u; l < 4u; l = l + 1u) {
            let qw = select(qa, qb, l >= 2u);
            let sh = 16u * (l & 1u);
            let i1 = (qw >> sh) & 0xffu;
            let i2 = (qw >> (sh + 8u)) & 0xffu;
            let signs = ksign((aux >> (7u * l)) & 127u);
            let xi = xi0 + 2u * l;
            bs = bs + xdot(unpack_g4(iq3xxs_grid[i1], signs, 0u), xi)
                + xdot(unpack_g4(iq3xxs_grid[i2], signs, 4u), xi + 1u);
        }
        acc = acc + db * bs;
"#,
            ),
            IqKind::Iq1S => (
                50,
                256,
                8,
                r#"
        let d = load_f16_2b(b_off);
        let qh = load_u16(b_off + 34u + it * 2u);
        let qsw = load_u32_2b(b_off + 2u + it * 4u);
        let dl = d * f32(2u * ((qh >> 12u) & 7u) + 1u);
        let neg = (qh & 0x8000u) != 0u;
        var bs = vec4<f32>(0.0);
        for (var l: u32 = 0u; l < 4u; l = l + 1u) {
            let idx = ((qsw >> (8u * l)) & 0xffu) | (((qh >> (3u * l)) & 7u) << 8u);
            bs = bs + iq1_part(idx, neg, xi0 + 2u * l);
        }
        acc = acc + dl * bs;
"#,
            ),
            IqKind::Iq1M => (
                56,
                256,
                8,
                r#"
        let s0 = load_u16(b_off + 48u);
        let s1 = load_u16(b_off + 50u);
        let s2 = load_u16(b_off + 52u);
        let s3 = load_u16(b_off + 54u);
        let scale_bits = (s0 >> 12u) | ((s1 >> 8u) & 0x00f0u) | ((s2 >> 4u) & 0x0f00u) | (s3 & 0xf000u);
        let d = unpack2x16float(scale_bits).x;
        let sw = select(select(s0, s1, it >= 2u), select(s2, s3, it >= 6u), it >= 4u);
        let sh = 6u * (it & 1u);
        let dl1 = d * f32(2u * ((sw >> sh) & 7u) + 1u);
        let dl2 = d * f32(2u * ((sw >> (sh + 3u)) & 7u) + 1u);
        let qsw = load_u32_2b(b_off + it * 4u);
        let qh = load_u16(b_off + 32u + it * 2u);
        let qh0 = qh & 0xffu;
        let qh1 = qh >> 8u;
        let i0 = (qsw & 0xffu) | ((qh0 << 8u) & 0x700u);
        let i1 = ((qsw >> 8u) & 0xffu) | ((qh0 << 4u) & 0x700u);
        let i2 = ((qsw >> 16u) & 0xffu) | ((qh1 << 8u) & 0x700u);
        let i3 = (qsw >> 24u) | ((qh1 << 4u) & 0x700u);
        acc = acc + dl1 * (iq1_part(i0, (qh0 & 0x08u) != 0u, xi0) + iq1_part(i1, (qh0 & 0x80u) != 0u, xi0 + 2u))
            + dl2 * (iq1_part(i2, (qh1 & 0x08u) != 0u, xi0 + 4u) + iq1_part(i3, (qh1 & 0x80u) != 0u, xi0 + 6u));
"#,
            ),
            IqKind::Iq4Nl => (
                18,
                32,
                1,
                r#"
        let d = load_f16_2b(b_off);
        acc = acc + d * iq4_group(b_off + 2u, xi0);
"#,
            ),
            IqKind::Iq4Xs => (
                136,
                256,
                8,
                r#"
        let d = load_f16_2b(b_off);
        let sh = load_u16(b_off + 2u);
        let sl = load_u8(b_off + 4u + (it >> 1u));
        let ls = ((sl >> (4u * (it & 1u))) & 15u) | (((sh >> (2u * it)) & 3u) << 4u);
        let dl = d * f32(i32(ls) - 32);
        acc = acc + dl * iq4_group(b_off + 8u + it * 16u, xi0);
"#,
            ),
        }
    }

    /// Lane-per-8-weights decode (consecutive lanes -> consecutive 8-weight grid entries, so a subgroup's weight and
    /// activation loads are contiguous). Uses the same `dq8(row_b, k0, lane)` decoders as the tiled GEMM
    /// ([`crate::gemm_shaders`]); `None` -> the 32-weight item kernel is used.
    fn entry_type(self) -> Option<tllm_gguf::GgmlType> {
        use tllm_gguf::GgmlType as T;
        match self {
            IqKind::Iq2Xxs => Some(T::IQ2XXS),
            IqKind::Iq2Xs => Some(T::IQ2XS),
            IqKind::Iq2S => Some(T::IQ2S),
            IqKind::Iq3Xxs => Some(T::IQ3XXS),
            IqKind::Iq1S => Some(T::IQ1S),
            _ => None,
        }
    }

    pub(crate) fn tables(self, dst: &mut String) {
        use tllm_core::iq_grids as g;
        match self {
            IqKind::Iq2Xxs => wgsl_u32_table(dst, "iq2xxs_grid", &g::IQ2XXS_GRID),
            IqKind::Iq2Xs => wgsl_u32_table(dst, "iq2xs_grid", &g::IQ2XS_GRID),
            IqKind::Iq2S => wgsl_u32_table(dst, "iq2s_grid", &g::IQ2S_GRID),
            IqKind::Iq3Xxs => wgsl_u32_table(dst, "iq3xxs_grid", &g::IQ3XXS_GRID),
            IqKind::Iq1S | IqKind::Iq1M => wgsl_u32_table(dst, "iq1_grid", &g::IQ1_GRID),
            IqKind::Iq4Nl | IqKind::Iq4Xs => {}
        }
        if matches!(self, IqKind::Iq2Xxs | IqKind::Iq2Xs | IqKind::Iq3Xxs) {
            wgsl_u32_table(dst, "ksigns_iq2xs", &g::KSIGNS_IQ2XS);
            dst.push_str(IQ_KSIGNS_WGSL);
        }
        match self {
            IqKind::Iq1S | IqKind::Iq1M => dst.push_str(IQ_IQ1_WGSL),
            IqKind::Iq4Nl | IqKind::Iq4Xs => dst.push_str(IQ_IQ4_WGSL),
            _ => {}
        }
    }
}

/// Build the WGSL for an i-quant kernel: dense matvec (`moe == false`, 4 bindings, 4 activation
/// rows per workgroup) or single-dispatch grouped `MUL_MAT_ID` (`moe == true`, 5 bindings).
/// Uses the portable 1-row/64-thread shared-memory tree reduction.
pub(crate) fn iq_kernel_wgsl(kind: IqKind, moe: bool) -> String {
    iq_kernel_wgsl_mode(kind, moe, false)
}

/// Subgroup (`subgroupAdd`, 2 output rows per subgroup, 4 per 64-thread WG, zero barriers / zero
/// shared memory) variant of [`iq_kernel_wgsl`]. Requires `wgpu::Features::SUBGROUP`.
pub(crate) fn iq_kernel_sg_wgsl(kind: IqKind, moe: bool) -> String {
    iq_kernel_wgsl_mode(kind, moe, true)
}

fn iq_kernel_wgsl_mode(kind: IqKind, moe: bool, subgroup: bool) -> String {
    inject_table_init(iq_kernel_wgsl_mode_raw(kind, moe, subgroup))
}

fn iq_kernel_wgsl_mode_raw(kind: IqKind, moe: bool, subgroup: bool) -> String {
    let (block_bytes, block_w, items, body) = kind.spec();
    let o_unit = if subgroup { crate::kquant_shaders::SG_OUT_PER_WG } else { 1 };
    let mut s = String::with_capacity(16 * 1024);
    if moe {
        s.push_str(
            r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_groups: u32,
    out_tile_x: u32,
    exp_stride_bytes: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
"#,
        );
    } else {
        s.push_str(
            r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
"#,
        );
    }
    if !subgroup {
        s.push_str("\nvar<workgroup> smem: array<vec4<f32>, 64>;\n");
    }
    s.push_str(IQ_COMMON_WGSL);
    kind.tables(&mut s);
    let entry = if subgroup { kind.entry_type() } else { None };
    if let Some(ty) = entry {
        s.push_str(&crate::gemm_shaders::dq8_fn(ty));
        s.push_str(ENTRY_XDOT_PAIR);
    } else if subgroup {
        s.push_str(&format!(
            "\nfn iq_item_dot(b_off: u32, it: u32, xi0: u32) -> vec4<f32> {{\n    var acc = vec4<f32>(0.0);\n{body}\n    return acc;\n}}\n"
        ));
    }
    if subgroup {
        s.push_str(
            r#"
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let o_lin = (wg.y * params.out_tile_x + wg.x) * @O_UNIT@u;
    let xs4 = params.n_in / 4u;
"#,
        );
    } else {
        s.push_str(
            r#"
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o_lin = wg.y * params.out_tile_x + wg.x;
    let xs4 = params.n_in / 4u;
"#,
        );
    }
    if moe {
        s.push_str(
            r#"
    let g = wg.z;
    if (o_lin >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    g_nr = jobs[jb + 1u];
    g_xb = vec4<u32>(jobs[jb + 2u] * xs4, jobs[jb + 3u] * xs4, jobs[jb + 4u] * xs4, jobs[jb + 5u] * xs4);
    let base_off = exp_id * params.exp_stride_bytes;
"#,
        );
    } else {
        s.push_str(
            r#"
    let r0 = wg.z * 4u;
    if (o_lin >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    g_nr = min(4u, params.n_rows - r0);
    g_xb = vec4<u32>(r0 * xs4, (r0 + 1u) * xs4, (r0 + 2u) * xs4, (r0 + 3u) * xs4);
    let base_off = 0u;
"#,
        );
    }
    let store_stmt = |o_expr: &str, r_expr: &str| -> String {
        if moe {
            format!(
                "out[jobs[jb + 6u] * params.n_out + {o_expr}] = {r_expr}.x;\n\
                 if (g_nr > 1u) {{ out[jobs[jb + 7u] * params.n_out + {o_expr}] = {r_expr}.y; }}\n\
                 if (g_nr > 2u) {{ out[jobs[jb + 8u] * params.n_out + {o_expr}] = {r_expr}.z; }}\n\
                 if (g_nr > 3u) {{ out[jobs[jb + 9u] * params.n_out + {o_expr}] = {r_expr}.w; }}\n"
            )
        } else {
            format!(
                "out[r0 * params.n_out + {o_expr}] = {r_expr}.x;\n\
                 if (g_nr > 1u) {{ out[(r0 + 1u) * params.n_out + {o_expr}] = {r_expr}.y; }}\n\
                 if (g_nr > 2u) {{ out[(r0 + 2u) * params.n_out + {o_expr}] = {r_expr}.z; }}\n\
                 if (g_nr > 3u) {{ out[(r0 + 3u) * params.n_out + {o_expr}] = {r_expr}.w; }}\n"
            )
        }
    };
    if subgroup {
        let pairs = crate::kquant_shaders::SG_OUT_PER_WG / crate::kquant_shaders::SG_ROWS;
        let lp = if entry.is_some() {
            r#"            // One 8-weight grid entry per lane: consecutive lanes touch consecutive weights and activations.
            var ent = lane;
            let total_e = params.n_in / 8u;
            while (ent < total_e) {
                let k0 = (ent >> 2u) * 32u;
                let l = ent & 3u;
                let xi = ent * 2u;
                let q0 = dq8(rb0, k0, l);
                let q1 = dq8(rb1, k0, l);
                let r = xdot_pair(q0[0], q0[1], q1[0], q1[1], xi);
                a0 = a0 + r[0];
                a1 = a1 + r[1];
                ent = ent + lanes;
            }
"#
        } else {
            r#"            var item = lane;
            while (item < total) {
                let sb = item / @ITEMS@u;
                let it = item % @ITEMS@u;
                let xi0 = (sb * @BW@u + it * 32u) / 4u;
                let sb_off = sb * @BB@u;
                a0 = a0 + iq_item_dot(rb0 + sb_off, it, xi0);
                a1 = a1 + iq_item_dot(rb1 + sb_off, it, xi0);
                item = item + lanes;
            }
"#
        };

        let sgr = crate::kquant_shaders::SG_ROWS;
        s.push_str(&format!(
            r#"
    let lanes = min(sg_size, 64u);
    let sgi = lidx / lanes;
    let nsg = 64u / lanes;
    let row_bytes = (params.n_in / @BW@u) * @BB@u;
    let total = (params.n_in / @BW@u) * @ITEMS@u;
    for (var pr = sgi; pr < {pairs}u; pr = pr + nsg) {{
        let o = o_lin + pr * {sgr}u;
        if (o < params.n_out) {{
            let o1 = min(o + 1u, params.n_out - 1u);
            let rb0 = base_off + o * row_bytes;
            let rb1 = base_off + o1 * row_bytes;
            var a0 = vec4<f32>(0.0);
            var a1 = vec4<f32>(0.0);
{lp}            let s0 = subgroupAdd(a0);
            let s1 = subgroupAdd(a1);
            if (lane == 0u) {{
                {st0}
                if (o + 1u < params.n_out) {{
                    {st1}
                }}
            }}
        }}
    }}
}}
"#,
            st0 = store_stmt("o", "s0"),
            st1 = store_stmt("o + 1u", "s1"),
            lp = lp,
        ));
    } else {
        s.push_str(&format!(
            r#"
    let o = o_lin;
    let row_base = base_off + o * (params.n_in / @BW@u) * @BB@u;
    let tid = lid.x;
    let total = (params.n_in / @BW@u) * @ITEMS@u;

    var acc = vec4<f32>(0.0);
    var item = tid;
    while (item < total) {{
        let sb = item / @ITEMS@u;
        let it = item % @ITEMS@u;
        let b_off = row_base + sb * @BB@u;
        let xi0 = (sb * @BW@u + it * 32u) / 4u;
        {body}
        item = item + 64u;
    }}

    smem[tid] = acc;
    workgroupBarrier();
    var s: u32 = 32u;
    while (s > 0u) {{
        if (tid < s) {{
            smem[tid] = smem[tid] + smem[tid + s];
        }}
        workgroupBarrier();
        s = s >> 1u;
    }}
    if (tid == 0u) {{
        let r = smem[0];
        {st}
    }}
}}
"#,
            st = store_stmt("o", "r"),
        ));
    }
    s.replace("@BB@", &block_bytes.to_string())
        .replace("@BW@", &block_w.to_string())
        .replace("@ITEMS@", &items.to_string())
        .replace("@O_UNIT@", &o_unit.to_string())
}

/// Dense matvec WGSL for `IQ2_XXS`.
pub fn matvec_iq2_xxs_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq2Xxs, false)
}
/// Dense matvec WGSL for `IQ2_XS`.
pub fn matvec_iq2_xs_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq2Xs, false)
}
/// Dense matvec WGSL for `IQ2_S`.
pub fn matvec_iq2_s_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq2S, false)
}
/// Dense matvec WGSL for `IQ3_XXS`.
pub fn matvec_iq3_xxs_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq3Xxs, false)
}
/// Dense matvec WGSL for `IQ1_S`.
pub fn matvec_iq1_s_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq1S, false)
}
/// Dense matvec WGSL for `IQ1_M`.
pub fn matvec_iq1_m_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq1M, false)
}

/// True when `ty` has a WGSL matvec kernel AND `n_in` is a whole number of its blocks
/// (the kernels read whole blocks, so a misaligned row would read out of bounds / the wrong data).
/// Use this where tensors are uploaded so misaligned tensors fall back to the CPU.
pub fn has_wgsl_matvec_for(ty: tllm_gguf::GgmlType, n_in: usize) -> bool {
    // FP8 is 1 weight / block on disk but the kernels walk 32-weight (32-byte) groups.
    let be = if ty == tllm_gguf::GgmlType::FP8E4M3 { 32 } else { ty.block().0 };
    has_wgsl_matvec(ty) && (n_in as u64).is_multiple_of(be)
}

/// Minimum activation rows to switch from matvec to the tiled shared-memory prefill GEMM.
pub const GEMM_MIN_ROWS: usize = 8;
/// Prompt/activation rows per tiled GEMM workgroup.
pub const GEMM_BM: u32 = 64;
/// Output rows per tiled GEMM workgroup.
pub const GEMM_BN: u32 = 64;

/// Tiled shared-memory prefill GEMM for `Q4_K` (`BM=64, BN=32, BK=32`, 128 threads, 4x4 register tile).
/// Reads each packed weight word once per 64 prompt tokens (16x less weight traffic than 4-row matvec).
pub const GEMM_Q4_K_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> sa: array<f32, 2112>;
var<workgroup> sb: array<f32, 1056>;

fn sc_byte(k: u32, s0: u32, s1: u32, s2: u32) -> u32 {
    let w = select(select(s2, s1, k < 8u), s0, k < 4u);
    return (w >> ((k & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o0 = (wg.y * params.out_tile_x + wg.x) * 32u;
    let r0 = wg.z * 64u;
    if (o0 >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let tid = lid.y * 16u + lid.x;
    let a_r_base = tid >> 2u;
    let a_k4 = (tid & 3u) * 2u;
    let o_local = tid >> 2u;
    let lane = tid & 3u;
    let og = o0 + o_local;
    let xs4 = params.n_in >> 2u;
    let n_sb = params.n_in >> 8u;
    let row_w = og * n_sb * 36u;
    let bdst = o_local * 33u + lane * 8u;
    let rm = lid.x * 4u;
    let rn = lid.y * 4u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < params.n_in; k0 = k0 + 32u) {
        let k0_4 = k0 >> 2u;
        for (var p: u32 = 0u; p < 2u; p = p + 1u) {
            let rl = a_r_base + p * 32u;
            let rg = r0 + rl;
            let dst = rl * 33u + a_k4 * 4u;
            if (rg < params.n_rows) {
                let v0 = x4[rg * xs4 + k0_4 + a_k4];
                let v1 = x4[rg * xs4 + k0_4 + a_k4 + 1u];
                sa[dst] = v0.x; sa[dst + 1u] = v0.y; sa[dst + 2u] = v0.z; sa[dst + 3u] = v0.w;
                sa[dst + 4u] = v1.x; sa[dst + 5u] = v1.y; sa[dst + 6u] = v1.z; sa[dst + 7u] = v1.w;
            } else {
                sa[dst] = 0.0; sa[dst + 1u] = 0.0; sa[dst + 2u] = 0.0; sa[dst + 3u] = 0.0;
                sa[dst + 4u] = 0.0; sa[dst + 5u] = 0.0; sa[dst + 6u] = 0.0; sa[dst + 7u] = 0.0;
            }
        }
        if (og < params.n_out) {
            let sb_i = k0 >> 8u;
            let j = (k0 >> 5u) & 7u;
            let c = j >> 1u;
            let hi = j & 1u;
            let bw = row_w + sb_i * 36u;
            let dd = unpack2x16float(w_u32[bw]);
            let s0 = w_u32[bw + 1u];
            let s1 = w_u32[bw + 2u];
            let s2 = w_u32[bw + 3u];
            var sc: u32;
            var mn: u32;
            if (j < 4u) {
                sc = sc_byte(j, s0, s1, s2) & 63u;
                mn = sc_byte(j + 4u, s0, s1, s2) & 63u;
            } else {
                let q_j4 = sc_byte(j + 4u, s0, s1, s2);
                let q_jm4 = sc_byte(j - 4u, s0, s1, s2);
                let q_j = sc_byte(j, s0, s1, s2);
                sc = (q_j4 & 0x0fu) | ((q_jm4 >> 6u) << 4u);
                mn = (q_j4 >> 4u) | ((q_j >> 6u) << 4u);
            }
            let d_sc = dd.x * f32(sc);
            let d_mn = dd.y * f32(mn);
            let qb = bw + 4u + c * 8u + lane * 2u;
            let w0 = w_u32[qb];
            let w1 = w_u32[qb + 1u];
            let n0 = select(w0, w0 >> 4u, hi == 1u) & 0x0f0f0f0fu;
            let n1 = select(w1, w1 >> 4u, hi == 1u) & 0x0f0f0f0fu;
            sb[bdst] = d_sc * f32(n0 & 0xffu) - d_mn;
            sb[bdst + 1u] = d_sc * f32((n0 >> 8u) & 0xffu) - d_mn;
            sb[bdst + 2u] = d_sc * f32((n0 >> 16u) & 0xffu) - d_mn;
            sb[bdst + 3u] = d_sc * f32(n0 >> 24u) - d_mn;
            sb[bdst + 4u] = d_sc * f32(n1 & 0xffu) - d_mn;
            sb[bdst + 5u] = d_sc * f32((n1 >> 8u) & 0xffu) - d_mn;
            sb[bdst + 6u] = d_sc * f32((n1 >> 16u) & 0xffu) - d_mn;
            sb[bdst + 7u] = d_sc * f32(n1 >> 24u) - d_mn;
        } else {
            sb[bdst] = 0.0; sb[bdst + 1u] = 0.0; sb[bdst + 2u] = 0.0; sb[bdst + 3u] = 0.0;
            sb[bdst + 4u] = 0.0; sb[bdst + 5u] = 0.0; sb[bdst + 6u] = 0.0; sb[bdst + 7u] = 0.0;
        }
        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bv = vec4<f32>(
                sb[rn * 33u + k],
                sb[(rn + 1u) * 33u + k],
                sb[(rn + 2u) * 33u + k],
                sb[(rn + 3u) * 33u + k],
            );
            c0 = c0 + sa[rm * 33u + k] * bv;
            c1 = c1 + sa[(rm + 1u) * 33u + k] * bv;
            c2 = c2 + sa[(rm + 2u) * 33u + k] * bv;
            c3 = c3 + sa[(rm + 3u) * 33u + k] * bv;
        }
        workgroupBarrier();
    }

    let oc = o0 + rn;
    let rr0 = r0 + rm;
    if (rr0 < params.n_rows) {
        if (oc < params.n_out) { out[rr0 * params.n_out + oc] = c0.x; }
        if (oc + 1u < params.n_out) { out[rr0 * params.n_out + oc + 1u] = c0.y; }
        if (oc + 2u < params.n_out) { out[rr0 * params.n_out + oc + 2u] = c0.z; }
        if (oc + 3u < params.n_out) { out[rr0 * params.n_out + oc + 3u] = c0.w; }
    }
    if (rr0 + 1u < params.n_rows) {
        let base = (rr0 + 1u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c1.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c1.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c1.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c1.w; }
    }
    if (rr0 + 2u < params.n_rows) {
        let base = (rr0 + 2u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c2.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c2.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c2.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c2.w; }
    }
    if (rr0 + 3u < params.n_rows) {
        let base = (rr0 + 3u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c3.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c3.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c3.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c3.w; }
    }
}
"#;

/// Tiled shared-memory prefill GEMM for `Q5_K` (`BM=64, BN=32, BK=32`).
pub const GEMM_Q5_K_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> sa: array<f32, 2112>;
var<workgroup> sb: array<f32, 1056>;

fn sc_byte(k: u32, s0: u32, s1: u32, s2: u32) -> u32 {
    let w = select(select(s2, s1, k < 8u), s0, k < 4u);
    return (w >> ((k & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o0 = (wg.y * params.out_tile_x + wg.x) * 32u;
    let r0 = wg.z * 64u;
    if (o0 >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let tid = lid.y * 16u + lid.x;
    let a_r_base = tid >> 2u;
    let a_k4 = (tid & 3u) * 2u;
    let o_local = tid >> 2u;
    let lane = tid & 3u;
    let og = o0 + o_local;
    let xs4 = params.n_in >> 2u;
    let n_sb = params.n_in >> 8u;
    let row_w = og * n_sb * 44u;
    let bdst = o_local * 33u + lane * 8u;
    let rm = lid.x * 4u;
    let rn = lid.y * 4u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < params.n_in; k0 = k0 + 32u) {
        let k0_4 = k0 >> 2u;
        for (var p: u32 = 0u; p < 2u; p = p + 1u) {
            let rl = a_r_base + p * 32u;
            let rg = r0 + rl;
            let dst = rl * 33u + a_k4 * 4u;
            if (rg < params.n_rows) {
                let v0 = x4[rg * xs4 + k0_4 + a_k4];
                let v1 = x4[rg * xs4 + k0_4 + a_k4 + 1u];
                sa[dst] = v0.x; sa[dst + 1u] = v0.y; sa[dst + 2u] = v0.z; sa[dst + 3u] = v0.w;
                sa[dst + 4u] = v1.x; sa[dst + 5u] = v1.y; sa[dst + 6u] = v1.z; sa[dst + 7u] = v1.w;
            } else {
                sa[dst] = 0.0; sa[dst + 1u] = 0.0; sa[dst + 2u] = 0.0; sa[dst + 3u] = 0.0;
                sa[dst + 4u] = 0.0; sa[dst + 5u] = 0.0; sa[dst + 6u] = 0.0; sa[dst + 7u] = 0.0;
            }
        }
        if (og < params.n_out) {
            let sb_i = k0 >> 8u;
            let j = (k0 >> 5u) & 7u;
            let c = j >> 1u;
            let hi = j & 1u;
            let bw = row_w + sb_i * 44u;
            let dd = unpack2x16float(w_u32[bw]);
            let s0 = w_u32[bw + 1u];
            let s1 = w_u32[bw + 2u];
            let s2 = w_u32[bw + 3u];
            var sc: u32;
            var mn: u32;
            if (j < 4u) {
                sc = sc_byte(j, s0, s1, s2) & 63u;
                mn = sc_byte(j + 4u, s0, s1, s2) & 63u;
            } else {
                let q_j4 = sc_byte(j + 4u, s0, s1, s2);
                let q_jm4 = sc_byte(j - 4u, s0, s1, s2);
                let q_j = sc_byte(j, s0, s1, s2);
                sc = (q_j4 & 0x0fu) | ((q_jm4 >> 6u) << 4u);
                mn = (q_j4 >> 4u) | ((q_j >> 6u) << 4u);
            }
            let d_sc = dd.x * f32(sc);
            let d_mn = dd.y * f32(mn);
            let qhb = bw + 4u + lane * 2u;
            let qb = bw + 12u + c * 8u + lane * 2u;
            let w0 = w_u32[qb];
            let w1 = w_u32[qb + 1u];
            let h0 = w_u32[qhb];
            let h1 = w_u32[qhb + 1u];
            let q0 = (select(w0, w0 >> 4u, hi == 1u) & 0x0f0f0f0fu) | (((h0 >> j) & 0x01010101u) << 4u);
            let q1 = (select(w1, w1 >> 4u, hi == 1u) & 0x0f0f0f0fu) | (((h1 >> j) & 0x01010101u) << 4u);
            sb[bdst] = d_sc * f32(q0 & 0xffu) - d_mn;
            sb[bdst + 1u] = d_sc * f32((q0 >> 8u) & 0xffu) - d_mn;
            sb[bdst + 2u] = d_sc * f32((q0 >> 16u) & 0xffu) - d_mn;
            sb[bdst + 3u] = d_sc * f32(q0 >> 24u) - d_mn;
            sb[bdst + 4u] = d_sc * f32(q1 & 0xffu) - d_mn;
            sb[bdst + 5u] = d_sc * f32((q1 >> 8u) & 0xffu) - d_mn;
            sb[bdst + 6u] = d_sc * f32((q1 >> 16u) & 0xffu) - d_mn;
            sb[bdst + 7u] = d_sc * f32(q1 >> 24u) - d_mn;
        } else {
            sb[bdst] = 0.0; sb[bdst + 1u] = 0.0; sb[bdst + 2u] = 0.0; sb[bdst + 3u] = 0.0;
            sb[bdst + 4u] = 0.0; sb[bdst + 5u] = 0.0; sb[bdst + 6u] = 0.0; sb[bdst + 7u] = 0.0;
        }
        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bv = vec4<f32>(
                sb[rn * 33u + k],
                sb[(rn + 1u) * 33u + k],
                sb[(rn + 2u) * 33u + k],
                sb[(rn + 3u) * 33u + k],
            );
            c0 = c0 + sa[rm * 33u + k] * bv;
            c1 = c1 + sa[(rm + 1u) * 33u + k] * bv;
            c2 = c2 + sa[(rm + 2u) * 33u + k] * bv;
            c3 = c3 + sa[(rm + 3u) * 33u + k] * bv;
        }
        workgroupBarrier();
    }

    let oc = o0 + rn;
    let rr0 = r0 + rm;
    if (rr0 < params.n_rows) {
        if (oc < params.n_out) { out[rr0 * params.n_out + oc] = c0.x; }
        if (oc + 1u < params.n_out) { out[rr0 * params.n_out + oc + 1u] = c0.y; }
        if (oc + 2u < params.n_out) { out[rr0 * params.n_out + oc + 2u] = c0.z; }
        if (oc + 3u < params.n_out) { out[rr0 * params.n_out + oc + 3u] = c0.w; }
    }
    if (rr0 + 1u < params.n_rows) {
        let base = (rr0 + 1u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c1.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c1.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c1.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c1.w; }
    }
    if (rr0 + 2u < params.n_rows) {
        let base = (rr0 + 2u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c2.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c2.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c2.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c2.w; }
    }
    if (rr0 + 3u < params.n_rows) {
        let base = (rr0 + 3u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c3.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c3.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c3.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c3.w; }
    }
}
"#;

/// Tiled shared-memory prefill GEMM for `Q6_K` (`BM=64, BN=32, BK=32`).
pub const GEMM_Q6_K_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> sa: array<f32, 2112>;
var<workgroup> sb: array<f32, 1056>;

fn load_u32_2b(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    if ((byte_off & 2u) == 0u) {
        return w_u32[w];
    }
    return (w_u32[w] >> 16u) | (w_u32[w + 1u] << 16u);
}

fn load_u8(byte_off: u32) -> u32 {
    let w = w_u32[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn load_f16_2b(byte_off: u32) -> f32 {
    let w = w_u32[byte_off >> 2u];
    let bits = select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(bits).x;
}

fn sext_i8(b: u32) -> f32 {
    return f32(bitcast<i32>((b & 0xffu) << 24u) >> 24u);
}

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o0 = (wg.y * params.out_tile_x + wg.x) * 32u;
    let r0 = wg.z * 64u;
    if (o0 >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let tid = lid.y * 16u + lid.x;
    let a_r_base = tid >> 2u;
    let a_k4 = (tid & 3u) * 2u;
    let o_local = tid >> 2u;
    let lane = tid & 3u;
    let og = o0 + o_local;
    let xs4 = params.n_in >> 2u;
    let n_sb = params.n_in >> 8u;
    let row_b = og * n_sb * 210u;
    let bdst = o_local * 33u + lane * 8u;
    let rm = lid.x * 4u;
    let rn = lid.y * 4u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < params.n_in; k0 = k0 + 32u) {
        let k0_4 = k0 >> 2u;
        for (var p: u32 = 0u; p < 2u; p = p + 1u) {
            let rl = a_r_base + p * 32u;
            let rg = r0 + rl;
            let dst = rl * 33u + a_k4 * 4u;
            if (rg < params.n_rows) {
                let v0 = x4[rg * xs4 + k0_4 + a_k4];
                let v1 = x4[rg * xs4 + k0_4 + a_k4 + 1u];
                sa[dst] = v0.x; sa[dst + 1u] = v0.y; sa[dst + 2u] = v0.z; sa[dst + 3u] = v0.w;
                sa[dst + 4u] = v1.x; sa[dst + 5u] = v1.y; sa[dst + 6u] = v1.z; sa[dst + 7u] = v1.w;
            } else {
                sa[dst] = 0.0; sa[dst + 1u] = 0.0; sa[dst + 2u] = 0.0; sa[dst + 3u] = 0.0;
                sa[dst + 4u] = 0.0; sa[dst + 5u] = 0.0; sa[dst + 6u] = 0.0; sa[dst + 7u] = 0.0;
            }
        }
        if (og < params.n_out) {
            let sb_i = k0 >> 8u;
            let j = (k0 >> 5u) & 7u;
            let half_idx = j >> 2u;
            let quad = j & 3u;
            let b_off = row_b + sb_i * 210u;
            let d = load_f16_2b(b_off + 208u);
            let is_idx = lane >> 1u;
            let ds = d * sext_i8(load_u8(b_off + 192u + half_idx * 8u + quad * 2u + is_idx));
            let ql_off = b_off + half_idx * 64u + (quad & 1u) * 32u + lane * 8u;
            let qh_off = b_off + 128u + half_idx * 32u + lane * 8u;
            let ql_sh = (quad >> 1u) * 4u;
            let qh_sh = quad * 2u;
            let ql0 = load_u32_2b(ql_off);
            let ql1 = load_u32_2b(ql_off + 4u);
            let qh0 = load_u32_2b(qh_off);
            let qh1 = load_u32_2b(qh_off + 4u);
            let u0 = ((ql0 >> ql_sh) & 0x0f0f0f0fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4u);
            let u1 = ((ql1 >> ql_sh) & 0x0f0f0f0fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4u);
            sb[bdst] = ds * (f32(u0 & 0xffu) - 32.0);
            sb[bdst + 1u] = ds * (f32((u0 >> 8u) & 0xffu) - 32.0);
            sb[bdst + 2u] = ds * (f32((u0 >> 16u) & 0xffu) - 32.0);
            sb[bdst + 3u] = ds * (f32(u0 >> 24u) - 32.0);
            sb[bdst + 4u] = ds * (f32(u1 & 0xffu) - 32.0);
            sb[bdst + 5u] = ds * (f32((u1 >> 8u) & 0xffu) - 32.0);
            sb[bdst + 6u] = ds * (f32((u1 >> 16u) & 0xffu) - 32.0);
            sb[bdst + 7u] = ds * (f32(u1 >> 24u) - 32.0);
        } else {
            sb[bdst] = 0.0; sb[bdst + 1u] = 0.0; sb[bdst + 2u] = 0.0; sb[bdst + 3u] = 0.0;
            sb[bdst + 4u] = 0.0; sb[bdst + 5u] = 0.0; sb[bdst + 6u] = 0.0; sb[bdst + 7u] = 0.0;
        }
        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bv = vec4<f32>(
                sb[rn * 33u + k],
                sb[(rn + 1u) * 33u + k],
                sb[(rn + 2u) * 33u + k],
                sb[(rn + 3u) * 33u + k],
            );
            c0 = c0 + sa[rm * 33u + k] * bv;
            c1 = c1 + sa[(rm + 1u) * 33u + k] * bv;
            c2 = c2 + sa[(rm + 2u) * 33u + k] * bv;
            c3 = c3 + sa[(rm + 3u) * 33u + k] * bv;
        }
        workgroupBarrier();
    }

    let oc = o0 + rn;
    let rr0 = r0 + rm;
    if (rr0 < params.n_rows) {
        if (oc < params.n_out) { out[rr0 * params.n_out + oc] = c0.x; }
        if (oc + 1u < params.n_out) { out[rr0 * params.n_out + oc + 1u] = c0.y; }
        if (oc + 2u < params.n_out) { out[rr0 * params.n_out + oc + 2u] = c0.z; }
        if (oc + 3u < params.n_out) { out[rr0 * params.n_out + oc + 3u] = c0.w; }
    }
    if (rr0 + 1u < params.n_rows) {
        let base = (rr0 + 1u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c1.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c1.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c1.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c1.w; }
    }
    if (rr0 + 2u < params.n_rows) {
        let base = (rr0 + 2u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c2.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c2.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c2.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c2.w; }
    }
    if (rr0 + 3u < params.n_rows) {
        let base = (rr0 + 3u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c3.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c3.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c3.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c3.w; }
    }
}
"#;

/// Tiled shared-memory prefill GEMM for `Q8_0` (`BM=64, BN=32, BK=32`).
pub const GEMM_Q8_0_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> sa: array<f32, 2112>;
var<workgroup> sb: array<f32, 1056>;

fn load_u32_2b(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    if ((byte_off & 2u) == 0u) {
        return w_u32[w];
    }
    return (w_u32[w] >> 16u) | (w_u32[w + 1u] << 16u);
}

fn load_f16_2b(byte_off: u32) -> f32 {
    let w = w_u32[byte_off >> 2u];
    let bits = select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(bits).x;
}

fn sext_i8(b: u32) -> f32 {
    return f32(bitcast<i32>((b & 0xffu) << 24u) >> 24u);
}

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o0 = (wg.y * params.out_tile_x + wg.x) * 32u;
    let r0 = wg.z * 64u;
    if (o0 >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let tid = lid.y * 16u + lid.x;
    let a_r_base = tid >> 2u;
    let a_k4 = (tid & 3u) * 2u;
    let o_local = tid >> 2u;
    let lane = tid & 3u;
    let og = o0 + o_local;
    let xs4 = params.n_in >> 2u;
    let n_blk = params.n_in >> 5u;
    let row_b = og * n_blk * 34u;
    let bdst = o_local * 33u + lane * 8u;
    let rm = lid.x * 4u;
    let rn = lid.y * 4u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < params.n_in; k0 = k0 + 32u) {
        let k0_4 = k0 >> 2u;
        for (var p: u32 = 0u; p < 2u; p = p + 1u) {
            let rl = a_r_base + p * 32u;
            let rg = r0 + rl;
            let dst = rl * 33u + a_k4 * 4u;
            if (rg < params.n_rows) {
                let v0 = x4[rg * xs4 + k0_4 + a_k4];
                let v1 = x4[rg * xs4 + k0_4 + a_k4 + 1u];
                sa[dst] = v0.x; sa[dst + 1u] = v0.y; sa[dst + 2u] = v0.z; sa[dst + 3u] = v0.w;
                sa[dst + 4u] = v1.x; sa[dst + 5u] = v1.y; sa[dst + 6u] = v1.z; sa[dst + 7u] = v1.w;
            } else {
                sa[dst] = 0.0; sa[dst + 1u] = 0.0; sa[dst + 2u] = 0.0; sa[dst + 3u] = 0.0;
                sa[dst + 4u] = 0.0; sa[dst + 5u] = 0.0; sa[dst + 6u] = 0.0; sa[dst + 7u] = 0.0;
            }
        }
        if (og < params.n_out) {
            let b_off = row_b + (k0 >> 5u) * 34u;
            let d = load_f16_2b(b_off);
            let q0 = load_u32_2b(b_off + 2u + lane * 8u);
            let q1 = load_u32_2b(b_off + 6u + lane * 8u);
            sb[bdst] = d * sext_i8(q0);
            sb[bdst + 1u] = d * sext_i8(q0 >> 8u);
            sb[bdst + 2u] = d * sext_i8(q0 >> 16u);
            sb[bdst + 3u] = d * sext_i8(q0 >> 24u);
            sb[bdst + 4u] = d * sext_i8(q1);
            sb[bdst + 5u] = d * sext_i8(q1 >> 8u);
            sb[bdst + 6u] = d * sext_i8(q1 >> 16u);
            sb[bdst + 7u] = d * sext_i8(q1 >> 24u);
        } else {
            sb[bdst] = 0.0; sb[bdst + 1u] = 0.0; sb[bdst + 2u] = 0.0; sb[bdst + 3u] = 0.0;
            sb[bdst + 4u] = 0.0; sb[bdst + 5u] = 0.0; sb[bdst + 6u] = 0.0; sb[bdst + 7u] = 0.0;
        }
        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bv = vec4<f32>(
                sb[rn * 33u + k],
                sb[(rn + 1u) * 33u + k],
                sb[(rn + 2u) * 33u + k],
                sb[(rn + 3u) * 33u + k],
            );
            c0 = c0 + sa[rm * 33u + k] * bv;
            c1 = c1 + sa[(rm + 1u) * 33u + k] * bv;
            c2 = c2 + sa[(rm + 2u) * 33u + k] * bv;
            c3 = c3 + sa[(rm + 3u) * 33u + k] * bv;
        }
        workgroupBarrier();
    }

    let oc = o0 + rn;
    let rr0 = r0 + rm;
    if (rr0 < params.n_rows) {
        if (oc < params.n_out) { out[rr0 * params.n_out + oc] = c0.x; }
        if (oc + 1u < params.n_out) { out[rr0 * params.n_out + oc + 1u] = c0.y; }
        if (oc + 2u < params.n_out) { out[rr0 * params.n_out + oc + 2u] = c0.z; }
        if (oc + 3u < params.n_out) { out[rr0 * params.n_out + oc + 3u] = c0.w; }
    }
    if (rr0 + 1u < params.n_rows) {
        let base = (rr0 + 1u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c1.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c1.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c1.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c1.w; }
    }
    if (rr0 + 2u < params.n_rows) {
        let base = (rr0 + 2u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c2.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c2.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c2.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c2.w; }
    }
    if (rr0 + 3u < params.n_rows) {
        let base = (rr0 + 3u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c3.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c3.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c3.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c3.w; }
    }
}
"#;

/// Tiled shared-memory prefill GEMM for `F16` (`BM=64, BN=32, BK=32`).
pub const GEMM_F16_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> sa: array<f32, 2112>;
var<workgroup> sb: array<f32, 1056>;

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o0 = (wg.y * params.out_tile_x + wg.x) * 32u;
    let r0 = wg.z * 64u;
    if (o0 >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let tid = lid.y * 16u + lid.x;
    let a_r_base = tid >> 2u;
    let a_k4 = (tid & 3u) * 2u;
    let o_local = tid >> 2u;
    let lane = tid & 3u;
    let og = o0 + o_local;
    let xs4 = params.n_in >> 2u;
    let row_w = og * (params.n_in >> 1u);
    let bdst = o_local * 33u + lane * 8u;
    let rm = lid.x * 4u;
    let rn = lid.y * 4u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < params.n_in; k0 = k0 + 32u) {
        let k0_4 = k0 >> 2u;
        for (var p: u32 = 0u; p < 2u; p = p + 1u) {
            let rl = a_r_base + p * 32u;
            let rg = r0 + rl;
            let dst = rl * 33u + a_k4 * 4u;
            if (rg < params.n_rows) {
                let v0 = x4[rg * xs4 + k0_4 + a_k4];
                let v1 = x4[rg * xs4 + k0_4 + a_k4 + 1u];
                sa[dst] = v0.x; sa[dst + 1u] = v0.y; sa[dst + 2u] = v0.z; sa[dst + 3u] = v0.w;
                sa[dst + 4u] = v1.x; sa[dst + 5u] = v1.y; sa[dst + 6u] = v1.z; sa[dst + 7u] = v1.w;
            } else {
                sa[dst] = 0.0; sa[dst + 1u] = 0.0; sa[dst + 2u] = 0.0; sa[dst + 3u] = 0.0;
                sa[dst + 4u] = 0.0; sa[dst + 5u] = 0.0; sa[dst + 6u] = 0.0; sa[dst + 7u] = 0.0;
            }
        }
        if (og < params.n_out) {
            let wb = row_w + (k0 >> 1u) + lane * 4u;
            let p0 = unpack2x16float(w_u32[wb]);
            let p1 = unpack2x16float(w_u32[wb + 1u]);
            let p2 = unpack2x16float(w_u32[wb + 2u]);
            let p3 = unpack2x16float(w_u32[wb + 3u]);
            sb[bdst] = p0.x; sb[bdst + 1u] = p0.y; sb[bdst + 2u] = p1.x; sb[bdst + 3u] = p1.y;
            sb[bdst + 4u] = p2.x; sb[bdst + 5u] = p2.y; sb[bdst + 6u] = p3.x; sb[bdst + 7u] = p3.y;
        } else {
            sb[bdst] = 0.0; sb[bdst + 1u] = 0.0; sb[bdst + 2u] = 0.0; sb[bdst + 3u] = 0.0;
            sb[bdst + 4u] = 0.0; sb[bdst + 5u] = 0.0; sb[bdst + 6u] = 0.0; sb[bdst + 7u] = 0.0;
        }
        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bv = vec4<f32>(
                sb[rn * 33u + k],
                sb[(rn + 1u) * 33u + k],
                sb[(rn + 2u) * 33u + k],
                sb[(rn + 3u) * 33u + k],
            );
            c0 = c0 + sa[rm * 33u + k] * bv;
            c1 = c1 + sa[(rm + 1u) * 33u + k] * bv;
            c2 = c2 + sa[(rm + 2u) * 33u + k] * bv;
            c3 = c3 + sa[(rm + 3u) * 33u + k] * bv;
        }
        workgroupBarrier();
    }

    let oc = o0 + rn;
    let rr0 = r0 + rm;
    if (rr0 < params.n_rows) {
        if (oc < params.n_out) { out[rr0 * params.n_out + oc] = c0.x; }
        if (oc + 1u < params.n_out) { out[rr0 * params.n_out + oc + 1u] = c0.y; }
        if (oc + 2u < params.n_out) { out[rr0 * params.n_out + oc + 2u] = c0.z; }
        if (oc + 3u < params.n_out) { out[rr0 * params.n_out + oc + 3u] = c0.w; }
    }
    if (rr0 + 1u < params.n_rows) {
        let base = (rr0 + 1u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c1.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c1.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c1.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c1.w; }
    }
    if (rr0 + 2u < params.n_rows) {
        let base = (rr0 + 2u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c2.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c2.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c2.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c2.w; }
    }
    if (rr0 + 3u < params.n_rows) {
        let base = (rr0 + 3u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c3.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c3.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c3.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c3.w; }
    }
}
"#;

/// Tiled shared-memory prefill GEMM for `F32` (`BM=64, BN=32, BK=32`).
pub const GEMM_F32_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> sa: array<f32, 2112>;
var<workgroup> sb: array<f32, 1056>;

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o0 = (wg.y * params.out_tile_x + wg.x) * 32u;
    let r0 = wg.z * 64u;
    if (o0 >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let tid = lid.y * 16u + lid.x;
    let a_r_base = tid >> 2u;
    let a_k4 = (tid & 3u) * 2u;
    let o_local = tid >> 2u;
    let lane = tid & 3u;
    let og = o0 + o_local;
    let xs4 = params.n_in >> 2u;
    let bdst = o_local * 33u + lane * 8u;
    let rm = lid.x * 4u;
    let rn = lid.y * 4u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < params.n_in; k0 = k0 + 32u) {
        let k0_4 = k0 >> 2u;
        for (var p: u32 = 0u; p < 2u; p = p + 1u) {
            let rl = a_r_base + p * 32u;
            let rg = r0 + rl;
            let dst = rl * 33u + a_k4 * 4u;
            if (rg < params.n_rows) {
                let v0 = x4[rg * xs4 + k0_4 + a_k4];
                let v1 = x4[rg * xs4 + k0_4 + a_k4 + 1u];
                sa[dst] = v0.x; sa[dst + 1u] = v0.y; sa[dst + 2u] = v0.z; sa[dst + 3u] = v0.w;
                sa[dst + 4u] = v1.x; sa[dst + 5u] = v1.y; sa[dst + 6u] = v1.z; sa[dst + 7u] = v1.w;
            } else {
                sa[dst] = 0.0; sa[dst + 1u] = 0.0; sa[dst + 2u] = 0.0; sa[dst + 3u] = 0.0;
                sa[dst + 4u] = 0.0; sa[dst + 5u] = 0.0; sa[dst + 6u] = 0.0; sa[dst + 7u] = 0.0;
            }
        }
        if (og < params.n_out) {
            let wb = og * xs4 + k0_4 + lane * 2u;
            let v0 = w4[wb];
            let v1 = w4[wb + 1u];
            sb[bdst] = v0.x; sb[bdst + 1u] = v0.y; sb[bdst + 2u] = v0.z; sb[bdst + 3u] = v0.w;
            sb[bdst + 4u] = v1.x; sb[bdst + 5u] = v1.y; sb[bdst + 6u] = v1.z; sb[bdst + 7u] = v1.w;
        } else {
            sb[bdst] = 0.0; sb[bdst + 1u] = 0.0; sb[bdst + 2u] = 0.0; sb[bdst + 3u] = 0.0;
            sb[bdst + 4u] = 0.0; sb[bdst + 5u] = 0.0; sb[bdst + 6u] = 0.0; sb[bdst + 7u] = 0.0;
        }
        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bv = vec4<f32>(
                sb[rn * 33u + k],
                sb[(rn + 1u) * 33u + k],
                sb[(rn + 2u) * 33u + k],
                sb[(rn + 3u) * 33u + k],
            );
            c0 = c0 + sa[rm * 33u + k] * bv;
            c1 = c1 + sa[(rm + 1u) * 33u + k] * bv;
            c2 = c2 + sa[(rm + 2u) * 33u + k] * bv;
            c3 = c3 + sa[(rm + 3u) * 33u + k] * bv;
        }
        workgroupBarrier();
    }

    let oc = o0 + rn;
    let rr0 = r0 + rm;
    if (rr0 < params.n_rows) {
        if (oc < params.n_out) { out[rr0 * params.n_out + oc] = c0.x; }
        if (oc + 1u < params.n_out) { out[rr0 * params.n_out + oc + 1u] = c0.y; }
        if (oc + 2u < params.n_out) { out[rr0 * params.n_out + oc + 2u] = c0.z; }
        if (oc + 3u < params.n_out) { out[rr0 * params.n_out + oc + 3u] = c0.w; }
    }
    if (rr0 + 1u < params.n_rows) {
        let base = (rr0 + 1u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c1.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c1.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c1.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c1.w; }
    }
    if (rr0 + 2u < params.n_rows) {
        let base = (rr0 + 2u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c2.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c2.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c2.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c2.w; }
    }
    if (rr0 + 3u < params.n_rows) {
        let base = (rr0 + 3u) * params.n_out + oc;
        if (oc < params.n_out) { out[base] = c3.x; }
        if (oc + 1u < params.n_out) { out[base + 1u] = c3.y; }
        if (oc + 2u < params.n_out) { out[base + 2u] = c3.z; }
        if (oc + 3u < params.n_out) { out[base + 3u] = c3.w; }
    }
}
"#;

/// GPU Causal Flash-Attention for multi-token prefill & speculative verification.
/// One workgroup (128 threads) per `(query_head = wg.x, token_idx = wg.y)`.
/// Online softmax over blocks of 128 cached KV positions; supports GQA, sliding window, and softcap.
pub const ATTN_PREFILL_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_tokens: u32,
    start_pos: u32,
    window: u32,
    scale: f32,
    softcap: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<f32, 256>;
var<workgroup> sc: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let ti = wg.y;
    if (h >= params.n_qh || ti >= params.n_tokens) {
        return;
    }
    let t = lid.x;
    let hd = params.hd;
    let group = max(params.n_qh / params.n_kvh, 1u);
    let kvh = min(h / group, params.n_kvh - 1u);
    let kvd = params.n_kvh * hd;
    let q_base = (ti * params.n_qh + h) * hd;

    for (var d: u32 = t; d < hd; d = d + 128u) {
        qs[d] = q[q_base + d];
    }
    workgroupBarrier();

    let abs_pos = params.start_pos + ti;
    let len = abs_pos + 1u;
    var start: u32 = 0u;
    if (params.window > 0u && abs_pos >= params.window) {
        start = abs_pos - params.window + 1u;
    }

    var m: f32 = -3.0e38;
    var l: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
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
        out[q_base + t] = acc0 * inv;
    }
    if (t + 128u < hd) {
        out[q_base + t + 128u] = acc1 * inv;
    }
}
"#;

/// Rotary position embeddings supporting both interleaved (`neox == 0`) and NEOX (`neox == 1`).
pub const ROPE_WGSL: &str = r#"
struct Params {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    neox: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;
@group(0) @binding(2) var<storage, read> cos_tbl: array<f32>;
@group(0) @binding(3) var<storage, read> sin_tbl: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let half = params.rope_dim >> 1u;
    let total = params.n_tokens * params.n_heads * half;
    let idx = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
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

/// Compute a 2D workgroup grid `(grid_x, grid_y)` so neither dimension exceeds `max_wg`.
/// Guarantees `grid_x * grid_y >= total` whenever `total > 0`.
pub(crate) fn tiled_workgroups(total: u32, max_wg: u32) -> (u32, u32) {
    let limit = max_wg.max(1);
    if total == 0 {
        return (0, 0);
    }
    let gx = total.min(limit);
    let gy = total.div_ceil(gx);
    (gx, gy)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct RmsNormParams {
    pub(crate) n_rows: u32,
    pub(crate) dim: u32,
    pub(crate) eps: f32,
    pub(crate) wg_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MatvecParams {
    pub(crate) n_in: u32,
    pub(crate) n_out: u32,
    pub(crate) n_rows: u32,
    pub(crate) out_tile_x: u32,
    /// `u32` words from the bound start of the weight binding to the weight (see `wview`).
    pub(crate) w_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ElemParams {
    pub(crate) len: u32,
    pub(crate) wg_x: u32,
    pub(crate) _p1: u32,
    pub(crate) _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct RopeParams {
    pub(crate) n_tokens: u32,
    pub(crate) n_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) rope_dim: u32,
    pub(crate) neox: u32,
    pub(crate) wg_x: u32,
    pub(crate) _p1: u32,
    pub(crate) _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PrefillAttnParams {
    pub(crate) n_qh: u32,
    pub(crate) n_kvh: u32,
    pub(crate) hd: u32,
    pub(crate) n_tokens: u32,
    pub(crate) start_pos: u32,
    pub(crate) window: u32,
    pub(crate) scale: f32,
    pub(crate) softcap: f32,
}

/// Types served by the generated kernels beyond the hand-listed set (kept in a table so adding a type
/// is one line): `Q8_K`, ternary `TQ1_0` / `TQ2_0`, `Q1_0` and OCP `FP8` (E4M3).
pub(crate) const XQ_TYPES: [tllm_gguf::GgmlType; 5] = [
    tllm_gguf::GgmlType::Q8K,
    tllm_gguf::GgmlType::TQ1_0,
    tllm_gguf::GgmlType::TQ2_0,
    tllm_gguf::GgmlType::Q1_0,
    tllm_gguf::GgmlType::FP8E4M3,
];

/// Subgroup-reduction decode matvec pipelines (see [`crate::kquant_shaders`]).
pub(crate) struct SubgroupMatvecPipelines {
    pub(crate) q2_k: wgpu::ComputePipeline,
    pub(crate) q3_k: wgpu::ComputePipeline,
    pub(crate) q2_0: wgpu::ComputePipeline,
    pub(crate) q4_0: wgpu::ComputePipeline,
    pub(crate) q4_1: wgpu::ComputePipeline,
    pub(crate) q5_0: wgpu::ComputePipeline,
    pub(crate) q5_1: wgpu::ComputePipeline,
    pub(crate) mxfp4: wgpu::ComputePipeline,
    pub(crate) q4_k: wgpu::ComputePipeline,
    pub(crate) q5_k: wgpu::ComputePipeline,
    pub(crate) q6_k: wgpu::ComputePipeline,
    pub(crate) q8_0: wgpu::ComputePipeline,
    pub(crate) iq3_s: wgpu::ComputePipeline,
    pub(crate) iq2_xxs: wgpu::ComputePipeline,
    pub(crate) iq2_xs: wgpu::ComputePipeline,
    pub(crate) iq2_s: wgpu::ComputePipeline,
    pub(crate) iq3_xxs: wgpu::ComputePipeline,
    pub(crate) iq1_s: wgpu::ComputePipeline,
    pub(crate) iq1_m: wgpu::ComputePipeline,
    pub(crate) iq4_nl: wgpu::ComputePipeline,
    pub(crate) iq4_xs: wgpu::ComputePipeline,
    pub(crate) bf16: wgpu::ComputePipeline,
    pub(crate) f16: wgpu::ComputePipeline,
    pub(crate) f32: wgpu::ComputePipeline,
    pub(crate) nvfp4: wgpu::ComputePipeline,
}

/// True when subgroup kernels should be used on `device`: it was opened with `Features::SUBGROUP`
/// and `TLLM_WGPU_NO_SUBGROUP` is not set (escape hatch for driver problems).
pub fn device_uses_subgroups(device: &wgpu::Device) -> bool {
    device.features().contains(wgpu::Features::SUBGROUP)
        && !std::env::var_os("TLLM_WGPU_NO_SUBGROUP").is_some_and(|v| v != "0")
}

/// Compiled `wgpu` compute pipelines for all core WGSL kernels.
pub struct WgpuComputePipelines {
    pub(crate) rms_norm: wgpu::ComputePipeline,
    pub(crate) matvec_f32: wgpu::ComputePipeline,
    pub(crate) matvec_f16: wgpu::ComputePipeline,
    pub(crate) matvec_f16_4r: wgpu::ComputePipeline,
    pub(crate) matvec_bf16: wgpu::ComputePipeline,
    pub(crate) matvec_bf16_4r: wgpu::ComputePipeline,
    pub(crate) matvec_q2_0: wgpu::ComputePipeline,
    pub(crate) matvec_q4_0: wgpu::ComputePipeline,
    pub(crate) matvec_q4_1: wgpu::ComputePipeline,
    pub(crate) matvec_q5_0: wgpu::ComputePipeline,
    pub(crate) matvec_q5_1: wgpu::ComputePipeline,
    pub(crate) matvec_q8_0: wgpu::ComputePipeline,
    pub(crate) matvec_q4_k: wgpu::ComputePipeline,
    pub(crate) matvec_q5_k: wgpu::ComputePipeline,
    pub(crate) matvec_q6_k: wgpu::ComputePipeline,
    pub(crate) matvec_q2_k: wgpu::ComputePipeline,
    pub(crate) matvec_q3_k: wgpu::ComputePipeline,
    pub(crate) matvec_iq4_nl: wgpu::ComputePipeline,
    pub(crate) matvec_iq4_xs: wgpu::ComputePipeline,
    pub(crate) matvec_iq3_s: wgpu::ComputePipeline,
    pub(crate) matvec_iq2_xxs: wgpu::ComputePipeline,
    pub(crate) matvec_iq2_xs: wgpu::ComputePipeline,
    pub(crate) matvec_iq2_s: wgpu::ComputePipeline,
    pub(crate) matvec_iq3_xxs: wgpu::ComputePipeline,
    pub(crate) matvec_iq1_s: wgpu::ComputePipeline,
    pub(crate) matvec_iq1_m: wgpu::ComputePipeline,
    pub(crate) matvec_mxfp4: wgpu::ComputePipeline,
    pub(crate) matvec_nvfp4: wgpu::ComputePipeline,
    /// Decode matvec for the extra generated types in [`XQ_TYPES`] (subgroup flavour when the
    /// device has `SUBGROUP`, tree otherwise; only the active flavour is compiled).
    pub(crate) xq: Vec<(tllm_gguf::GgmlType, wgpu::ComputePipeline)>,
    /// Lazily compiled `BN=32` tiled GEMMs for the [`crate::gemm_shaders::GEMM_TYPES`] the 64x64 tile kernel
    /// (`crate::tile_gemm`) does not cover (Q2_0, Q1_0, Q8_K, TQ1_0, TQ2_0, FP8, IQ1_S, IQ1_M).
    gemm_x: Vec<(tllm_gguf::GgmlType, std::sync::OnceLock<wgpu::ComputePipeline>)>,
    pub(crate) attn_prefill: wgpu::ComputePipeline,
    /// Tiled flash-style prefill attention for head sizes up to 128 / 256 (see `attn_tiled`).
    pub(crate) attn_prefill_t128: wgpu::ComputePipeline,
    pub(crate) attn_prefill_t256: wgpu::ComputePipeline,
    pub(crate) silu_mul: wgpu::ComputePipeline,
    pub(crate) gelu_mul: wgpu::ComputePipeline,
    pub(crate) situ_glu: wgpu::ComputePipeline,
    pub(crate) rope: wgpu::ComputePipeline,
    pub(crate) moe: crate::moe_shaders::MoePipelines,
    /// Subgroup (`subgroupAdd`, multi-row) decode matvec kernels; `None` when the device lacks
    /// `Features::SUBGROUP` (or `TLLM_WGPU_NO_SUBGROUP` is set), in which case the tree-reduction
    /// kernels above are used.
    pub(crate) sg: Option<SubgroupMatvecPipelines>,
    /// Shared 4-binding layout: `(uniform, storage read, storage read, storage read_write)`.
    pub(crate) layout_ro_ro_rw: wgpu::BindGroupLayout,
    /// RoPE 4-binding layout: `(uniform, storage read_write, storage read, storage read)`.
    pub(crate) layout_rw_ro_ro: wgpu::BindGroupLayout,
    /// 5-binding layout: `(uniform, ro, ro, ro, rw)` (used by causal prefill attention).
    pub(crate) layout_ro3_rw: wgpu::BindGroupLayout,
    /// Maximum workgroups per dispatch dimension (clamped to `<= 65535`).
    pub(crate) max_workgroups_per_dim: u32,
    /// Dense tiled prefill GEMMs, compiled on first use (one slot per `moe_shaders::TILED_TYPES` entry).
    dense_tiled: Vec<std::sync::OnceLock<wgpu::ComputePipeline>>,
    /// Tensor-core dense GEMMs (one slot per `TILED_TYPES` entry, one per [`crate::coop_gemm::CoopCfg::dense_variants`]).
    dense_coop: Vec<[std::sync::OnceLock<wgpu::ComputePipeline>; 3]>,
    device: wgpu::Device,
}

impl WgpuComputePipelines {
    pub fn compile(device: &wgpu::Device) -> Self {
        Self::compile_with(device, device_uses_subgroups(device))
    }

    /// Like [`Self::compile`] but with an explicit choice of the subgroup decode kernels
    /// (`use_subgroups` requires a device opened with `Features::SUBGROUP`).
    pub fn compile_with(device: &wgpu::Device, use_subgroups: bool) -> Self {
        use crate::kquant_shaders::{matvec_wgsl, Layout, QKind, Reduce};
        let max_workgroups_per_dim = device.limits().max_compute_workgroups_per_dimension.clamp(1, 65_535);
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
        let layout_ro3_rw = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tllm-layout-ro3-rw"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });

        let make = |label: &str, wgsl: &str, layout: &wgpu::BindGroupLayout| {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(crate::wview::patch_weight_wgsl(label, wgsl).into_owned().into()),
                },
            );
            let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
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
            matvec_f16_4r: make(
                "matvec_f16_4r",
                &matvec_wgsl(QKind::F16, Layout::Dense, Reduce::Tree),
                &layout_ro_ro_rw,
            ),
            matvec_bf16: make("matvec_bf16", MATVEC_BF16_WGSL, &layout_ro_ro_rw),
            matvec_bf16_4r: make(
                "matvec_bf16_4r",
                &matvec_wgsl(QKind::BF16, Layout::Dense, Reduce::Tree),
                &layout_ro_ro_rw,
            ),
            matvec_q2_0: make("matvec_q2_0", MATVEC_Q2_0_WGSL, &layout_ro_ro_rw),
            // Generated multi-row (4 activation rows per workgroup) tree kernels; the subgroup flavours live in `sg`.
            matvec_q4_0: make("matvec_q4_0", &matvec_wgsl(QKind::Q4_0, Layout::Dense, Reduce::Tree), &layout_ro_ro_rw),
            matvec_q4_1: make("matvec_q4_1", &matvec_wgsl(QKind::Q4_1, Layout::Dense, Reduce::Tree), &layout_ro_ro_rw),
            matvec_q5_0: make("matvec_q5_0", &matvec_wgsl(QKind::Q5_0, Layout::Dense, Reduce::Tree), &layout_ro_ro_rw),
            matvec_q5_1: make("matvec_q5_1", &matvec_wgsl(QKind::Q5_1, Layout::Dense, Reduce::Tree), &layout_ro_ro_rw),
            matvec_q8_0: make("matvec_q8_0", &matvec_wgsl(QKind::Q8_0, Layout::Dense, Reduce::Tree), &layout_ro_ro_rw),
            matvec_q4_k: make("matvec_q4_k", MATVEC_Q4_K_WGSL, &layout_ro_ro_rw),
            matvec_q5_k: make("matvec_q5_k", MATVEC_Q5_K_WGSL, &layout_ro_ro_rw),
            matvec_q6_k: make("matvec_q6_k", MATVEC_Q6_K_WGSL, &layout_ro_ro_rw),
            matvec_q2_k: make("matvec_q2_k", &matvec_wgsl(QKind::Q2K, Layout::Dense, Reduce::Tree), &layout_ro_ro_rw),
            matvec_q3_k: make("matvec_q3_k", &matvec_wgsl(QKind::Q3K, Layout::Dense, Reduce::Tree), &layout_ro_ro_rw),
            matvec_iq4_nl: make("matvec_iq4_nl", &iq_kernel_wgsl(IqKind::Iq4Nl, false), &layout_ro_ro_rw),
            matvec_iq4_xs: make("matvec_iq4_xs", &iq_kernel_wgsl(IqKind::Iq4Xs, false), &layout_ro_ro_rw),
            matvec_iq3_s: make("matvec_iq3_s", &matvec_iq3_s_wgsl(), &layout_ro_ro_rw),
            matvec_iq2_xxs: make("matvec_iq2_xxs", &matvec_iq2_xxs_wgsl(), &layout_ro_ro_rw),
            matvec_iq2_xs: make("matvec_iq2_xs", &matvec_iq2_xs_wgsl(), &layout_ro_ro_rw),
            matvec_iq2_s: make("matvec_iq2_s", &matvec_iq2_s_wgsl(), &layout_ro_ro_rw),
            matvec_iq3_xxs: make("matvec_iq3_xxs", &matvec_iq3_xxs_wgsl(), &layout_ro_ro_rw),
            matvec_iq1_s: make("matvec_iq1_s", &matvec_iq1_s_wgsl(), &layout_ro_ro_rw),
            matvec_iq1_m: make("matvec_iq1_m", &matvec_iq1_m_wgsl(), &layout_ro_ro_rw),
            matvec_mxfp4: make(
                "matvec_mxfp4",
                &matvec_wgsl(QKind::MXFP4, Layout::Dense, Reduce::Tree),
                &layout_ro_ro_rw,
            ),
            matvec_nvfp4: make(
                "matvec_nvfp4",
                &matvec_wgsl(QKind::NVFP4, Layout::Dense, Reduce::Tree),
                &layout_ro_ro_rw,
            ),
            xq: XQ_TYPES
                .iter()
                .map(|&t| {
                    let k = QKind::from_ggml(t, 1 << 12).expect("XQ type has a generated kernel");
                    let red = if use_subgroups { Reduce::Subgroup } else { Reduce::Tree };
                    (t, make("matvec_xq", &matvec_wgsl(k, Layout::Dense, red), &layout_ro_ro_rw))
                })
                .collect(),
            attn_prefill: make("attn_prefill", ATTN_PREFILL_WGSL, &layout_ro3_rw),
            attn_prefill_t128: make(
                "attn_prefill_t128",
                &crate::attn_tiled::attn_prefill_tiled_wgsl(128),
                &layout_ro3_rw,
            ),
            attn_prefill_t256: make(
                "attn_prefill_t256",
                &crate::attn_tiled::attn_prefill_tiled_wgsl(256),
                &layout_ro3_rw,
            ),
            silu_mul: make("silu_mul", SILU_MUL_WGSL, &layout_ro_ro_rw),
            gelu_mul: make("gelu_mul", GELU_MUL_WGSL, &layout_ro_ro_rw),
            situ_glu: make("situ_glu", SITU_GLU_FUSED_WGSL, &layout_ro_ro_rw),
            rope: make("rope", ROPE_WGSL, &layout_rw_ro_ro),
            moe: crate::moe_shaders::MoePipelines::compile(device, &layout_ro_ro_rw, &layout_ro3_rw, use_subgroups),
            sg: use_subgroups.then(|| {
                let sg = |k| make("matvec_sg", &matvec_wgsl(k, Layout::Dense, Reduce::Subgroup), &layout_ro_ro_rw);
                let iq_sg = |k| make("matvec_iq_sg", &iq_kernel_sg_wgsl(k, false), &layout_ro_ro_rw);
                SubgroupMatvecPipelines {
                    q2_0: sg(QKind::Q2_0),
                    q4_0: sg(QKind::Q4_0),
                    q4_1: sg(QKind::Q4_1),
                    q5_0: sg(QKind::Q5_0),
                    q5_1: sg(QKind::Q5_1),
                    mxfp4: sg(QKind::MXFP4),
                    q2_k: sg(QKind::Q2K),
                    q3_k: sg(QKind::Q3K),
                    q4_k: sg(QKind::Q4K),
                    q5_k: sg(QKind::Q5K),
                    q6_k: sg(QKind::Q6K),
                    q8_0: sg(QKind::Q8_0),
                    iq3_s: sg(QKind::IQ3S),
                    iq2_xxs: iq_sg(IqKind::Iq2Xxs),
                    iq2_xs: iq_sg(IqKind::Iq2Xs),
                    iq2_s: iq_sg(IqKind::Iq2S),
                    iq3_xxs: iq_sg(IqKind::Iq3Xxs),
                    iq1_s: iq_sg(IqKind::Iq1S),
                    iq1_m: iq_sg(IqKind::Iq1M),
                    iq4_nl: iq_sg(IqKind::Iq4Nl),
                    iq4_xs: iq_sg(IqKind::Iq4Xs),
                    bf16: sg(QKind::BF16),
                    f16: sg(QKind::F16),
                    f32: sg(QKind::F32),
                    nvfp4: sg(QKind::NVFP4),
                }
            }),
            layout_ro_ro_rw,
            layout_rw_ro_ro,
            layout_ro3_rw,
            max_workgroups_per_dim,
            dense_tiled: crate::moe_shaders::TILED_TYPES.iter().map(|_| std::sync::OnceLock::new()).collect(),
            dense_coop: crate::moe_shaders::TILED_TYPES.iter().map(|_| Default::default()).collect(),
            gemm_x: crate::gemm_shaders::GEMM_TYPES
                .iter()
                .filter(|t| !crate::moe_shaders::TILED_TYPES.contains(t))
                .map(|&t| (t, std::sync::OnceLock::new()))
                .collect(),
            device: device.clone(),
        }
    }

    /// Generated tiled GEMM for `ty` (see [`crate::gemm_shaders`]), compiled on first use.
    pub(crate) fn gemm_x_pipeline(&self, ty: tllm_gguf::GgmlType) -> Option<&wgpu::ComputePipeline> {
        let (_, cell) = self.gemm_x.iter().find(|(t, _)| *t == ty)?;
        Some(cell.get_or_init(|| {
            let label = "gemm_x";
            let src = crate::gemm_shaders::gemm_wgsl_for(ty);
            let module = crate::device::create_module(
                &self.device,
                wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(crate::wview::patch_weight_wgsl(label, &src).into_owned().into()),
                },
            );
            let pl_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&self.layout_ro_ro_rw)],
                immediate_size: 0,
            });
            self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_matvec_chunk(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &wgpu::ComputePipeline,
        ty: tllm_gguf::GgmlType,
        w_buf: &impl crate::wview::AsWeight,
        x: &[f32],
        n_in: usize,
        n_out: usize,
        n_rows: usize,
        rows_per_wg: u32,
    ) -> Result<Vec<f32>> {
        let (gx, gy) = self.matvec_groups_for(ty, n_out, n_in);
        let params = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: n_rows as u32,
            out_tile_x: gx,
            w_off: w_buf.w_off(),
        };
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
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("matvec") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, (n_rows as u32).div_ceil(rows_per_wg));
        }
        readback_f32(device, queue, enc, &out_buf, n_rows * n_out)
    }

    /// Micro-benchmark: `reps` back-to-back decode matvecs (`n_rows` activation rows) in one compute pass over the same
    /// weights; returns mean GPU+launch milliseconds per dispatch. The weights should exceed the L2 cache.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_matvec(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ty: tllm_gguf::GgmlType,
        w_buf: &impl crate::wview::AsWeight,
        n_in: usize,
        n_out: usize,
        n_rows: usize,
        reps: usize,
    ) -> Result<f64> {
        let Some((pipeline, rows_per_wg)) = self.matvec_pipeline_for(ty, n_in) else {
            anyhow::bail!("no WGSL matvec kernel for {:?}", ty);
        };
        let (gx, gy) = self.matvec_groups_for(ty, n_out, n_in);
        let params = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: n_rows as u32,
            out_tile_x: gx,
            w_off: w_buf.w_off(),
        };
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_x"),
            contents: bytemuck::cast_slice(&vec![0.01f32; n_in * n_rows]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_out"),
            size: ((n_rows * n_out * 4) as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bench_bg"),
            layout: &self.layout_ro_ro_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let run = |n: usize| {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bg, &[]);
                for _ in 0..n {
                    pass.dispatch_workgroups(gx, gy, (n_rows as u32).div_ceil(rows_per_wg));
                }
            }
            queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        };
        run(2);
        let t = std::time::Instant::now();
        run(reps);
        Ok(t.elapsed().as_secs_f64() * 1e3 / reps as f64)
    }

    /// Micro-benchmark of the fused `silu(gate(x)) * up(x)` decode matvec (see [`Self::bench_matvec`]); mean ms / dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_glu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ty: tllm_gguf::GgmlType,
        gate: &impl crate::wview::AsWeight,
        up: &impl crate::wview::AsWeight,
        n_in: usize,
        n_out: usize,
        reps: usize,
    ) -> Result<f64> {
        use crate::kquant_shaders::{glu_matvec_wgsl, QKind, Reduce, SG_OUT_PER_WG};
        let kind = QKind::from_ggml(ty, n_in).ok_or_else(|| anyhow::anyhow!("no GLU kernel for {ty:?}"))?;
        let use_sg = self.sg.is_some();
        let module = crate::device::create_module(
            device,
            wgpu::ShaderModuleDescriptor {
                label: Some("bench-glu"),
                source: wgpu::ShaderSource::Wgsl(
                    glu_matvec_wgsl(kind, if use_sg { Reduce::Subgroup } else { Reduce::Tree }).into(),
                ),
            },
        );
        let pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bench-glu"),
            bind_group_layouts: &[Some(&self.layout_ro3_rw)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bench-glu"),
            layout: Some(&pll),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let (gx, gy) = tiled_workgroups(
            (n_out as u32).div_ceil(if use_sg { SG_OUT_PER_WG } else { 1 }),
            self.max_workgroups_per_dim,
        );
        // n_in, n_out, n_rows, out_tile_x, w_off, w2_off, act, clamp
        let prm: [u32; 8] = [n_in as u32, n_out as u32, 1, gx, gate.w_off(), up.w_off(), 0, 0];
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_params"),
            contents: bytemuck::cast_slice(&prm),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_x"),
            contents: bytemuck::cast_slice(&vec![0.01f32; n_in]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_out"),
            size: (n_out * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bench_bg"),
            layout: &self.layout_ro3_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: gate.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: up.binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });
        let run = |n: usize| {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                for _ in 0..n {
                    pass.dispatch_workgroups(gx, gy, 1);
                }
            }
            queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        };
        run(2);
        let t = std::time::Instant::now();
        run(reps);
        Ok(t.elapsed().as_secs_f64() * 1e3 / reps as f64)
    }

    /// Pipeline and activation-rows-per-workgroup of the packed matmul kernel for `ty`.
    pub(crate) fn matvec_pipeline(&self, ty: tllm_gguf::GgmlType) -> Option<(&wgpu::ComputePipeline, u32)> {
        use tllm_gguf::GgmlType as T;
        if let Some(sg) = &self.sg {
            let p = match ty {
                T::Q2_0 => Some(&sg.q2_0),
                T::Q4_0 => Some(&sg.q4_0),
                T::Q4_1 => Some(&sg.q4_1),
                T::Q5_0 => Some(&sg.q5_0),
                T::Q5_1 => Some(&sg.q5_1),
                T::MXFP4 => Some(&sg.mxfp4),
                T::Q2K => Some(&sg.q2_k),
                T::Q3K => Some(&sg.q3_k),
                T::Q4K => Some(&sg.q4_k),
                T::Q5K => Some(&sg.q5_k),
                T::Q6K => Some(&sg.q6_k),
                T::Q8_0 => Some(&sg.q8_0),
                T::IQ3S => Some(&sg.iq3_s),
                T::IQ2XXS => Some(&sg.iq2_xxs),
                T::IQ2XS => Some(&sg.iq2_xs),
                T::IQ2S => Some(&sg.iq2_s),
                T::IQ3XXS => Some(&sg.iq3_xxs),
                T::IQ1S => Some(&sg.iq1_s),
                T::IQ1M => Some(&sg.iq1_m),
                T::IQ4NL => Some(&sg.iq4_nl),
                T::IQ4XS => Some(&sg.iq4_xs),
                T::NVFP4 => Some(&sg.nvfp4),
                _ => None,
            };
            if let Some(p) = p {
                return Some((p, 4));
            }
        }
        if let Some((_, p)) = self.xq.iter().find(|(t, _)| *t == ty) {
            return Some((p, 4));
        }
        let p = match ty {
            T::F32 => &self.matvec_f32,
            T::F16 => &self.matvec_f16,
            T::BF16 => &self.matvec_bf16,
            T::Q2_0 => return Some((&self.matvec_q2_0, Q2_0_ROWS_PER_WG)),
            T::Q4_0 => return Some((&self.matvec_q4_0, 4)),
            T::Q4_1 => return Some((&self.matvec_q4_1, 4)),
            T::Q5_0 => return Some((&self.matvec_q5_0, 4)),
            T::Q5_1 => return Some((&self.matvec_q5_1, 4)),
            T::Q8_0 => return Some((&self.matvec_q8_0, 4)),
            T::Q4K => return Some((&self.matvec_q4_k, Q4K_ROWS_PER_WG)),
            T::Q5K => return Some((&self.matvec_q5_k, Q5K_ROWS_PER_WG)),
            T::Q6K => return Some((&self.matvec_q6_k, Q6K_ROWS_PER_WG)),
            T::Q2K => return Some((&self.matvec_q2_k, 4)),
            T::Q3K => return Some((&self.matvec_q3_k, 4)),
            T::IQ4NL => return Some((&self.matvec_iq4_nl, 4)),
            T::IQ4XS => return Some((&self.matvec_iq4_xs, 4)),
            T::IQ3S => return Some((&self.matvec_iq3_s, 4)),
            T::IQ2XXS => return Some((&self.matvec_iq2_xxs, 4)),
            T::IQ2XS => return Some((&self.matvec_iq2_xs, 4)),
            T::IQ2S => return Some((&self.matvec_iq2_s, 4)),
            T::IQ3XXS => return Some((&self.matvec_iq3_xxs, 4)),
            T::IQ1S => return Some((&self.matvec_iq1_s, 4)),
            T::IQ1M => return Some((&self.matvec_iq1_m, 4)),
            T::MXFP4 => return Some((&self.matvec_mxfp4, 4)),
            T::NVFP4 => return Some((&self.matvec_nvfp4, 4)),
            _ => return None,
        };
        Some((p, 1))
    }

    /// Pipeline and activation-rows-per-workgroup of the packed matmul kernel for `ty` and `n_in`.
    /// `BF16`, `F16`, and `F32` use the coalesced 4-row (and subgroup when available) kernels when
    /// `n_in % 32 == 0`, falling back to the portable 1-row kernels for smaller/unaligned widths.
    pub(crate) fn matvec_pipeline_for(
        &self,
        ty: tllm_gguf::GgmlType,
        n_in: usize,
    ) -> Option<(&wgpu::ComputePipeline, u32)> {
        use tllm_gguf::GgmlType as T;
        let dense_32 = matches!(ty, T::BF16 | T::F16 | T::F32) && n_in.is_multiple_of(32);
        if let Some(sg) = &self.sg {
            if dense_32 {
                let p = match ty {
                    T::BF16 => &sg.bf16,
                    T::F16 => &sg.f16,
                    T::F32 => &sg.f32,
                    _ => unreachable!(),
                };
                return Some((p, 4));
            }
        }
        if matches!(ty, T::BF16 | T::F16) && dense_32 {
            return Some((if ty == T::BF16 { &self.matvec_bf16_4r } else { &self.matvec_f16_4r }, 4));
        }
        self.matvec_pipeline(ty)
    }

    /// `(gx, gy)` workgroup grid covering `n_out` output rows for [`Self::matvec_pipeline_for`].
    pub(crate) fn matvec_groups_for(&self, ty: tllm_gguf::GgmlType, n_out: usize, n_in: usize) -> (u32, u32) {
        use tllm_gguf::GgmlType as T;
        let per_wg = if self.sg.is_some()
            && (matches!(
                ty,
                T::Q2_0
                    | T::Q4_0
                    | T::Q4_1
                    | T::Q5_0
                    | T::Q5_1
                    | T::MXFP4
                    | T::Q2K
                    | T::Q3K
                    | T::Q4K
                    | T::Q5K
                    | T::Q6K
                    | T::Q8_0
                    | T::IQ3S
                    | T::IQ2XXS
                    | T::IQ2XS
                    | T::IQ2S
                    | T::IQ3XXS
                    | T::IQ1S
                    | T::IQ1M
                    | T::IQ4NL
                    | T::IQ4XS
                    | T::NVFP4
                    | T::Q8K
                    | T::TQ1_0
                    | T::TQ2_0
                    | T::Q1_0
                    | T::FP8E4M3
            ) || (matches!(ty, T::BF16 | T::F16 | T::F32) && n_in.is_multiple_of(32)))
        {
            crate::kquant_shaders::SG_OUT_PER_WG
        } else {
            1
        };
        tiled_workgroups((n_out as u32).div_ceil(per_wg), self.max_workgroups_per_dim)
    }

    /// Prefill attention pipeline for head size `hd` and its dispatch grid for `n_tokens` queries over `n_qh` heads:
    /// the tiled kernel (16 queries per workgroup) when supported, else the per-token fallback.
    pub(crate) fn attn_prefill_for(
        &self,
        hd: usize,
        n_qh: usize,
        n_tokens: usize,
    ) -> (&wgpu::ComputePipeline, (u32, u32, u32)) {
        use crate::attn_tiled::{attn_tiled_supported, ATTN_BQ};
        let tiled = attn_tiled_supported(hd) && std::env::var_os("TLLM_WGPU_NO_ATTN_TILE").is_none();
        if !tiled {
            return (&self.attn_prefill, (n_qh as u32, n_tokens as u32, 1));
        }
        let pipe = if hd <= 128 { &self.attn_prefill_t128 } else { &self.attn_prefill_t256 };
        (pipe, (n_qh as u32, (n_tokens as u32).div_ceil(ATTN_BQ), 1))
    }

    /// Tiled shared-memory GEMM pipeline when `ty` and `n_in` support it (the large-shape variant; use
    /// [`Self::gemm_pipeline_for`] with the real shape to dispatch).
    #[cfg(test)]
    pub(crate) fn gemm_pipeline(&self, ty: tllm_gguf::GgmlType, n_in: usize) -> Option<&wgpu::ComputePipeline> {
        self.gemm_pipeline_for(ty, n_in, usize::MAX >> 4, usize::MAX >> 4)
    }

    /// Tensor-core tile variant (index into [`crate::coop_gemm::CoopCfg::dense_variants`]) for a `rows x n_out`
    /// GEMM of `ty`: the largest tile that still yields enough workgroups to fill the GPU, so skinny shapes (the
    /// FFN down-projection of a 512-token prompt) do not leave most SMs idle. `None`: the FMA tile GEMM runs.
    fn coop_variant(&self, ty: tllm_gguf::GgmlType, n_out: usize, rows: usize) -> Option<usize> {
        if !crate::moe_shaders::TILED_TYPES.contains(&ty) || !crate::device::coopmat_enabled(&self.device) {
            return None;
        }
        let vars = crate::coop_gemm::CoopCfg::dense_variants();
        let last = vars.len() - 1;
        let fills = |c: &crate::coop_gemm::CoopCfg| rows.div_ceil(c.bm as usize) * n_out.div_ceil(c.bn as usize) >= 160;
        Some(vars.iter().position(fills).unwrap_or(last))
    }

    /// Test hook: the tensor-core variant `coop_variant` picks.
    #[cfg(test)]
    pub(crate) fn coop_variant_for_test(&self, ty: tllm_gguf::GgmlType, n_out: usize, rows: usize) -> Option<usize> {
        self.coop_variant(ty, n_out, rows)
    }

    /// [`Self::gemm_pipeline`] for the actual `n_out x rows` shape.
    pub(crate) fn gemm_pipeline_for(
        &self,
        ty: tllm_gguf::GgmlType,
        n_in: usize,
        n_out: usize,
        rows: usize,
    ) -> Option<&wgpu::ComputePipeline> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("TLLM_WGPU_NO_GEMM").is_some()) {
            return None;
        }
        if !crate::moe_shaders::TILED_TYPES.contains(&ty) {
            let be = crate::gemm_shaders::gemm_block_elems(ty)?;
            return if n_in.is_multiple_of(be) && n_in.is_multiple_of(32) { self.gemm_x_pipeline(ty) } else { None };
        }
        if !crate::tile_gemm::has_tiled_moe(ty, n_in) {
            return None;
        }
        let idx = crate::moe_shaders::TILED_TYPES.iter().position(|t| *t == ty)?;
        if let Some(v) = self.coop_variant(ty, n_out, rows) {
            let cfg = crate::coop_gemm::CoopCfg::dense_variants()[v];
            return Some(self.dense_coop[idx][v].get_or_init(|| {
                let wgsl = crate::coop_gemm::gen(ty, true, cfg).expect("coop kernel");
                self.build_dense_gemm(&format!("gemm_coop_{ty:?}_{}x{}", cfg.bm, cfg.bn), &wgsl)
            }));
        }
        Some(self.dense_tiled[idx].get_or_init(|| {
            let wgsl = crate::tile_gemm::dense_tile_gemm_wgsl(ty, crate::tile_gemm::dense_cfg()).expect("dense kernel");
            self.build_dense_gemm(&format!("gemm_tile_{ty:?}"), &wgsl)
        }))
    }

    fn build_dense_gemm(&self, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
        let module = crate::device::create_module(
            &self.device,
            wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(crate::wview::patch_weight_wgsl(label, wgsl).into_owned().into()),
            },
        );
        let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&self.layout_ro_ro_rw)],
            immediate_size: 0,
        });
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    }

    /// Output columns per workgroup of the GEMM [`Self::gemm_pipeline_for`] returns for this shape.
    pub(crate) fn gemm_bn_for(&self, ty: tllm_gguf::GgmlType, n_out: usize, rows: usize) -> u32 {
        if !crate::moe_shaders::TILED_TYPES.contains(&ty) {
            return crate::gemm_shaders::GEMM_X_BN;
        }
        match self.coop_variant(ty, n_out, rows) {
            Some(v) => crate::coop_gemm::CoopCfg::dense_variants()[v].bn,
            None => GEMM_BN,
        }
    }

    /// Output rows per workgroup of the GEMM [`Self::gemm_pipeline_for`] returns for this shape.
    pub(crate) fn gemm_bm_for(&self, ty: tllm_gguf::GgmlType, n_out: usize, rows: usize) -> u32 {
        match self.coop_variant(ty, n_out, rows) {
            Some(v) => crate::coop_gemm::CoopCfg::dense_variants()[v].bm,
            None => GEMM_BM,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm_chunk(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &wgpu::ComputePipeline,
        bn: u32,
        bm: u32,
        w_buf: &impl crate::wview::AsWeight,
        x: &[f32],
        n_in: usize,
        n_out: usize,
        n_rows: usize,
    ) -> Result<Vec<f32>> {
        let n_out_tiles = (n_out as u32).div_ceil(bn);
        let (gx, gy) = tiled_workgroups(n_out_tiles, self.max_workgroups_per_dim);
        let gz = (n_rows as u32).div_ceil(bm);
        let params = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: n_rows as u32,
            out_tile_x: gx,
            w_off: w_buf.w_off(),
        };
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gemm_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gemm_x"),
            contents: bytemuck::cast_slice(x),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (n_rows * n_out * std::mem::size_of::<f32>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gemm_out"),
            size: out_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gemm_bg"),
            layout: &self.layout_ro_ro_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gemm") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        readback_f32(device, queue, enc, &out_buf, n_rows * n_out)
    }

    /// Record one matmul (`x_buf` already on the GPU) into `pass`, writing `[n_rows][n_out]` into
    /// `out_buf`. Returns `false` (nothing recorded) when the shape needs row chunking or `ty`
    /// has no kernel, so the caller can fall back to [`Self::matmul_packed`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_matmul(
        &self,
        device: &wgpu::Device,
        pass: &mut wgpu::ComputePass<'_>,
        keep: &mut Vec<wgpu::BindGroup>,
        ty: tllm_gguf::GgmlType,
        w_buf: &impl crate::wview::AsWeight,
        x_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        n_in: usize,
        n_out: usize,
        n_rows: usize,
    ) -> bool {
        if n_out == 0 || n_rows == 0 || !has_wgsl_matvec_for(ty, n_in) {
            return false;
        }
        let gemm = if n_rows >= GEMM_MIN_ROWS { self.gemm_pipeline_for(ty, n_in, n_out, n_rows) } else { None };
        let (pipeline, gx, gy, gz) = if let Some(g) = gemm {
            let gz = (n_rows as u32).div_ceil(self.gemm_bm_for(ty, n_out, n_rows));
            if gz > self.max_workgroups_per_dim {
                return false;
            }
            let (gx, gy) = tiled_workgroups(
                (n_out as u32).div_ceil(self.gemm_bn_for(ty, n_out, n_rows)),
                self.max_workgroups_per_dim,
            );
            (g, gx, gy, gz)
        } else {
            let Some((p, rows_per_wg)) = self.matvec_pipeline_for(ty, n_in) else {
                return false;
            };
            if n_rows > self.max_workgroups_per_dim as usize {
                return false;
            }
            let (gx, gy) = self.matvec_groups_for(ty, n_out, n_in);
            (p, gx, gy, (n_rows as u32).div_ceil(rows_per_wg))
        };
        let params = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: n_rows as u32,
            out_tile_x: gx,
            w_off: w_buf.w_off(),
        };
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mm_multi_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mm_multi_bg"),
            layout: &self.layout_ro_ro_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gx, gy, gz);
        keep.push(bg);
        true
    }

    /// Execute a GPU matmul against a pre-uploaded packed weight buffer.
    /// Automatically selects the tiled shared-memory GEMM (`BM=64, BN=32, BK=32`) for prompt
    /// prefill (`n_rows >= GEMM_MIN_ROWS`) and vectorized matvec kernels for small batches/decode.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_packed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ty: tllm_gguf::GgmlType,
        w_buf: &impl crate::wview::AsWeight,
        x: &[f32],
        n_in: usize,
        n_out: usize,
        n_rows: usize,
    ) -> Result<Vec<f32>> {
        if n_out == 0 || n_rows == 0 {
            return Ok(vec![]);
        }
        anyhow::ensure!(
            has_wgsl_matvec_for(ty, n_in),
            "WGSL matvec for {ty:?} requires n_in ({n_in}) to be a multiple of its block size"
        );
        if n_rows >= GEMM_MIN_ROWS {
            if let Some(gemm) = self.gemm_pipeline_for(ty, n_in, n_out, n_rows) {
                let row_chunk = (self.max_workgroups_per_dim as usize) * (self.gemm_bm_for(ty, n_out, n_rows) as usize);
                if n_rows <= row_chunk {
                    return self.dispatch_gemm_chunk(
                        device,
                        queue,
                        gemm,
                        self.gemm_bn_for(ty, n_out, n_rows),
                        self.gemm_bm_for(ty, n_out, n_rows),
                        w_buf,
                        x,
                        n_in,
                        n_out,
                        n_rows,
                    );
                }
                let mut out = Vec::with_capacity(n_rows * n_out);
                for row_start in (0..n_rows).step_by(row_chunk) {
                    let chunk_rows = (n_rows - row_start).min(row_chunk);
                    let x_slice = &x[row_start * n_in..(row_start + chunk_rows) * n_in];
                    let part = self.dispatch_gemm_chunk(
                        device,
                        queue,
                        gemm,
                        self.gemm_bn_for(ty, n_out, n_rows),
                        self.gemm_bm_for(ty, n_out, n_rows),
                        w_buf,
                        x_slice,
                        n_in,
                        n_out,
                        chunk_rows,
                    )?;
                    out.extend_from_slice(&part);
                }
                return Ok(out);
            }
        }
        let Some((pipeline, rows_per_wg)) = self.matvec_pipeline_for(ty, n_in) else {
            anyhow::bail!("no WGSL matvec kernel for {:?}", ty);
        };
        let row_chunk = self.max_workgroups_per_dim as usize;
        if n_rows <= row_chunk {
            return self.dispatch_matvec_chunk(device, queue, pipeline, ty, w_buf, x, n_in, n_out, n_rows, rows_per_wg);
        }
        let mut out = Vec::with_capacity(n_rows * n_out);
        for row_start in (0..n_rows).step_by(row_chunk) {
            let chunk_rows = (n_rows - row_start).min(row_chunk);
            let x_slice = &x[row_start * n_in..(row_start + chunk_rows) * n_in];
            let part = self.dispatch_matvec_chunk(
                device,
                queue,
                pipeline,
                ty,
                w_buf,
                x_slice,
                n_in,
                n_out,
                chunk_rows,
                rows_per_wg,
            )?;
            out.extend_from_slice(&part);
        }
        Ok(out)
    }

    /// Execute causal GQA Flash-Attention on GPU for `n_tokens` query rows attending over `k_hist`/`v_hist`.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_attention(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        q: &[f32],
        k_hist: &[f32],
        v_hist: &[f32],
        n_tokens: usize,
        start_pos: usize,
        n_qh: usize,
        n_kvh: usize,
        hd: usize,
        window: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<Vec<f32>> {
        if n_tokens == 0 {
            return Ok(vec![]);
        }
        let params = PrefillAttnParams {
            n_qh: n_qh as u32,
            n_kvh: n_kvh as u32,
            hd: hd as u32,
            n_tokens: n_tokens as u32,
            start_pos: start_pos as u32,
            window: window as u32,
            scale,
            softcap,
        };
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("attn_prefill_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let q_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("attn_prefill_q"),
            contents: bytemuck::cast_slice(q),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let kv_need = (start_pos + n_tokens) * n_kvh * hd;
        let k_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("attn_prefill_k"),
            contents: bytemuck::cast_slice(&k_hist[..kv_need]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let v_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("attn_prefill_v"),
            contents: bytemuck::cast_slice(&v_hist[..kv_need]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_len = n_tokens * n_qh * hd;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("attn_prefill_out"),
            size: ((out_len * 4) as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("attn_prefill_bg"),
            layout: &self.layout_ro3_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: q_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: k_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: v_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("attn_prefill") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let (pipe, g) = self.attn_prefill_for(hd, n_qh, n_tokens);
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(g.0, g.1, g.2);
        }
        readback_f32(device, queue, enc, &out_buf, out_len)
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
        if n_rows == 0 || dim == 0 {
            return Ok(vec![]);
        }
        let (gx, gy) = tiled_workgroups(n_rows as u32, self.max_workgroups_per_dim);
        let params = RmsNormParams { n_rows: n_rows as u32, dim: dim as u32, eps, wg_x: gx };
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
            pass.dispatch_workgroups(gx, gy, 1);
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
        if len == 0 {
            return Ok(vec![]);
        }
        let n_wg = (len as u32).div_ceil(256);
        let (gx, gy) = tiled_workgroups(n_wg, self.max_workgroups_per_dim);
        let params = ElemParams { len: len as u32, wg_x: gx, _p1: 0, _p2: 0 };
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
            pass.dispatch_workgroups(gx, gy, 1);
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
        let total = (n_tokens * n_heads * (rope_dim / 2)) as u32;
        if total == 0 {
            return Ok(data.to_vec());
        }
        let n_wg = total.div_ceil(256).max(1);
        let (gx, gy) = tiled_workgroups(n_wg, self.max_workgroups_per_dim);
        let params = RopeParams {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
            neox: u32::from(neox),
            wg_x: gx,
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
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rope") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.rope);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        readback_f32(device, queue, enc, &d_buf, data.len())
    }
}

/// Upload raw GGUF weight bytes padded to a 4-byte boundary so `array<u32>` WGSL storage access is valid.
pub fn upload_packed_weight(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let t0 = std::time::Instant::now();
    let b = upload_packed_weight_inner(device, label, bytes);
    UPLOAD_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    UPLOAD_BYTES.fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
    b
}

/// Total time and bytes spent in [`upload_packed_weight`] (load-phase tracing, `TLLM_TIER_TRACE`).
pub(crate) static UPLOAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static UPLOAD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn upload_packed_weight_inner(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    if let Some(b) = crate::host_import::staged::upload(device, label, bytes) {
        return b;
    }
    let padded_len = bytes.len().div_ceil(4) * 4;
    if padded_len == bytes.len() && !bytes.is_empty() {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        })
    } else {
        let mut padded = Vec::with_capacity(padded_len.max(4));
        padded.extend_from_slice(bytes);
        padded.resize(padded_len.max(4), 0);
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &padded,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        })
    }
}

/// True if this `GgmlType` has a direct native WGSL storage-buffer kernel.
pub fn has_wgsl_matvec(ty: tllm_gguf::GgmlType) -> bool {
    matches!(
        ty,
        tllm_gguf::GgmlType::F32
            | tllm_gguf::GgmlType::F16
            | tllm_gguf::GgmlType::BF16
            | tllm_gguf::GgmlType::Q2_0
            | tllm_gguf::GgmlType::Q4_0
            | tllm_gguf::GgmlType::Q4_1
            | tllm_gguf::GgmlType::Q5_0
            | tllm_gguf::GgmlType::Q5_1
            | tllm_gguf::GgmlType::Q8_0
            | tllm_gguf::GgmlType::Q4K
            | tllm_gguf::GgmlType::Q5K
            | tllm_gguf::GgmlType::Q6K
            | tllm_gguf::GgmlType::Q2K
            | tllm_gguf::GgmlType::Q3K
            | tllm_gguf::GgmlType::IQ3S
            | tllm_gguf::GgmlType::IQ2XXS
            | tllm_gguf::GgmlType::IQ2XS
            | tllm_gguf::GgmlType::IQ2S
            | tllm_gguf::GgmlType::IQ3XXS
            | tllm_gguf::GgmlType::IQ1S
            | tllm_gguf::GgmlType::IQ1M
            | tllm_gguf::GgmlType::IQ4NL
            | tllm_gguf::GgmlType::IQ4XS
            | tllm_gguf::GgmlType::MXFP4
            | tllm_gguf::GgmlType::NVFP4
            | tllm_gguf::GgmlType::Q8K
            | tllm_gguf::GgmlType::TQ1_0
            | tllm_gguf::GgmlType::TQ2_0
            | tllm_gguf::GgmlType::Q1_0
            | tllm_gguf::GgmlType::FP8E4M3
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
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().context("wgpu map_async channel closed")?.context("wgpu buffer map failed")?;

    let data = slice.get_mapped_range();
    let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    Ok(out)
}

#[cfg(test)]
pub(crate) const ALL_IQ_KINDS: [IqKind; 8] = [
    IqKind::Iq2Xxs,
    IqKind::Iq2Xs,
    IqKind::Iq2S,
    IqKind::Iq3Xxs,
    IqKind::Iq1S,
    IqKind::Iq1M,
    IqKind::Iq4Nl,
    IqKind::Iq4Xs,
];

#[cfg(test)]
mod tests {
    use super::*;
    use tllm_gguf::GgmlType;

    #[test]
    fn has_wgsl_matvec_covers_all_colibri_desktop_quants() {
        for ty in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q2_0,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ3S,
            GgmlType::IQ4NL,
            GgmlType::IQ4XS,
            GgmlType::MXFP4,
        ] {
            assert!(has_wgsl_matvec(ty), "expected WGSL kernel support for {ty:?}");
        }
        for ty in [GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ1S, GgmlType::IQ1M]
        {
            assert!(has_wgsl_matvec(ty), "expected WGSL kernel support for {ty:?}");
        }
        assert!(has_wgsl_matvec(GgmlType::TQ1_0) && !has_wgsl_matvec(GgmlType::Q8_1));
    }

    #[test]
    fn tiled_workgroups_never_exceeds_65535_for_huge_vocabs() {
        assert_eq!(tiled_workgroups(0, 65_535), (0, 0));
        assert_eq!(tiled_workgroups(32_000, 65_535), (32_000, 1));
        assert_eq!(tiled_workgroups(65_535, 65_535), (65_535, 1));
        for n_out in [128_256u32, 151_936, 200_064, 262_144] {
            let (gx, gy) = tiled_workgroups(n_out, 65_535);
            assert!(gx <= 65_535 && gy <= 65_535, "n_out={n_out} exceeded 65535: ({gx}, {gy})");
            assert!(gx * gy >= n_out, "n_out={n_out} under-covered: ({gx}, {gy})");
        }
        // Tighter hypothetical driver limit.
        let (gx, gy) = tiled_workgroups(131_072, 16_384);
        assert!(gx <= 16_384 && gy <= 16_384 && gx * gy >= 131_072);
    }

    #[test]
    fn all_wgsl_shaders_parse_and_validate_with_naga() {
        let shaders = [
            ("RMS_NORM_WGSL", RMS_NORM_WGSL),
            ("MATVEC_F32_WGSL", MATVEC_F32_WGSL),
            ("MATVEC_F16_WGSL", MATVEC_F16_WGSL),
            ("MATVEC_BF16_WGSL", MATVEC_BF16_WGSL),
            ("MATVEC_Q2_0_WGSL", MATVEC_Q2_0_WGSL),
            ("MATVEC_Q4_0_WGSL", MATVEC_Q4_0_WGSL),
            ("MATVEC_Q4_1_WGSL", MATVEC_Q4_1_WGSL),
            ("MATVEC_Q5_0_WGSL", MATVEC_Q5_0_WGSL),
            ("MATVEC_Q5_1_WGSL", MATVEC_Q5_1_WGSL),
            ("MATVEC_Q8_0_WGSL", MATVEC_Q8_0_WGSL),
            ("MATVEC_Q4_K_WGSL", MATVEC_Q4_K_WGSL),
            ("MATVEC_Q5_K_WGSL", MATVEC_Q5_K_WGSL),
            ("MATVEC_Q6_K_WGSL", MATVEC_Q6_K_WGSL),
            ("MATVEC_IQ4_NL_WGSL", MATVEC_IQ4_NL_WGSL),
            ("MATVEC_IQ4_XS_WGSL", MATVEC_IQ4_XS_WGSL),
            ("MATVEC_MXFP4_WGSL", MATVEC_MXFP4_WGSL),
            ("GEMM_Q4_K_WGSL", GEMM_Q4_K_WGSL),
            ("GEMM_Q5_K_WGSL", GEMM_Q5_K_WGSL),
            ("GEMM_Q6_K_WGSL", GEMM_Q6_K_WGSL),
            ("GEMM_Q8_0_WGSL", GEMM_Q8_0_WGSL),
            ("GEMM_F16_WGSL", GEMM_F16_WGSL),
            ("GEMM_F32_WGSL", GEMM_F32_WGSL),
            ("ATTN_PREFILL_WGSL", ATTN_PREFILL_WGSL),
            ("SILU_MUL_WGSL", SILU_MUL_WGSL),
            ("SITU_GLU_FUSED_WGSL", SITU_GLU_FUSED_WGSL),
            ("GELU_MUL_WGSL", GELU_MUL_WGSL),
            ("ROPE_WGSL", ROPE_WGSL),
        ];
        for (name, src) in shaders {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            );
            validator.validate(&module).unwrap_or_else(|e| panic!("WGSL validation failed for {name}:\n{e:#?}"));
        }
        let mut generated = vec![("MATVEC_IQ3_S".to_string(), matvec_iq3_s_wgsl())];
        for kind in ALL_IQ_KINDS {
            generated.push((format!("MATVEC_{kind:?}"), iq_kernel_wgsl(kind, false)));
        }
        for (name, src) in &generated {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}:\n{e:#?}"));
        }
    }

    /// Build deterministic synthetic packed buffers for every newly-added WGSL quant type and
    /// verify the exact WGSL bit-unpacking formulas match `tllm_core::ops::dequant_gguf_row`.
    fn make_quant_fixtures(n_in: usize, n_out: usize) -> Vec<(GgmlType, usize, Vec<u8>)> {
        let mut out = Vec::new();
        let w_f32: Vec<f32> = (0..n_out * n_in).map(|i| ((i as f32) * 0.07).cos() * 0.5).collect();

        // BF16
        let bf16_bytes: Vec<u8> = w_f32.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        out.push((GgmlType::BF16, n_in * 2, bf16_bytes));

        // Q4_0 (18 B / 32 elems)
        let mut q4_0_bytes = Vec::new();
        tllm_core::ops::quantize_q4_0(&w_f32, &mut q4_0_bytes);
        out.push((GgmlType::Q4_0, (n_in / 32) * 18, q4_0_bytes));

        // Q4_1 (20 B / 32 elems)
        let mut q4_1_bytes = vec![0u8; n_out * (n_in / 32) * 20];
        for o in 0..n_out {
            for blk in 0..(n_in / 32) {
                let off = (o * (n_in / 32) + blk) * 20;
                let d = half::f16::from_f32(0.06 + (o as f32) * 0.01).to_le_bytes();
                let m = half::f16::from_f32(-0.4 + (blk as f32) * 0.05).to_le_bytes();
                q4_1_bytes[off..off + 2].copy_from_slice(&d);
                q4_1_bytes[off + 2..off + 4].copy_from_slice(&m);
                for j in 0..16 {
                    q4_1_bytes[off + 4 + j] = ((o * 17 + blk * 11 + j * 23) & 0xff) as u8;
                }
            }
        }
        out.push((GgmlType::Q4_1, (n_in / 32) * 20, q4_1_bytes));

        // Q5_0 (22 B / 32 elems)
        let mut q5_0_bytes = vec![0u8; n_out * (n_in / 32) * 22];
        for o in 0..n_out {
            for blk in 0..(n_in / 32) {
                let off = (o * (n_in / 32) + blk) * 22;
                let d = half::f16::from_f32(0.04 + (o as f32) * 0.008).to_le_bytes();
                let qh = ((o as u32).wrapping_mul(0x9e37_79b9) ^ (blk as u32).wrapping_mul(0x85eb_ca6b)).to_le_bytes();
                q5_0_bytes[off..off + 2].copy_from_slice(&d);
                q5_0_bytes[off + 2..off + 6].copy_from_slice(&qh);
                for j in 0..16 {
                    q5_0_bytes[off + 6 + j] = ((o * 29 + blk * 13 + j * 7) & 0xff) as u8;
                }
            }
        }
        out.push((GgmlType::Q5_0, (n_in / 32) * 22, q5_0_bytes));

        // Q5_1 (24 B / 32 elems)
        let mut q5_1_bytes = vec![0u8; n_out * (n_in / 32) * 24];
        for o in 0..n_out {
            for blk in 0..(n_in / 32) {
                let off = (o * (n_in / 32) + blk) * 24;
                let d = half::f16::from_f32(0.03 + (o as f32) * 0.007).to_le_bytes();
                let m = half::f16::from_f32(-0.5 + (blk as f32) * 0.08).to_le_bytes();
                let qh = ((o as u32).wrapping_mul(0x27d4_eb2d) ^ (blk as u32).wrapping_mul(0x1656_67b1)).to_le_bytes();
                q5_1_bytes[off..off + 2].copy_from_slice(&d);
                q5_1_bytes[off + 2..off + 4].copy_from_slice(&m);
                q5_1_bytes[off + 4..off + 8].copy_from_slice(&qh);
                for j in 0..16 {
                    q5_1_bytes[off + 8 + j] = ((o * 31 + blk * 5 + j * 19) & 0xff) as u8;
                }
            }
        }
        out.push((GgmlType::Q5_1, (n_in / 32) * 24, q5_1_bytes));

        // Q5_K (176 B / 256 elems)
        let mut q5k_bytes = vec![0u8; n_out * (n_in / 256) * 176];
        for o in 0..n_out {
            for sb in 0..(n_in / 256) {
                let off = (o * (n_in / 256) + sb) * 176;
                let d = half::f16::from_f32(0.025 + (o as f32) * 0.005).to_le_bytes();
                let dmin = half::f16::from_f32(0.015 + (sb as f32) * 0.003).to_le_bytes();
                q5k_bytes[off..off + 2].copy_from_slice(&d);
                q5k_bytes[off + 2..off + 4].copy_from_slice(&dmin);
                for j in 0..12 {
                    q5k_bytes[off + 4 + j] = ((o * 41 + sb * 17 + j * 53) & 0xff) as u8;
                }
                for j in 0..32 {
                    q5k_bytes[off + 16 + j] = ((o * 23 + sb * 11 + j * 37) & 0xff) as u8;
                }
                for j in 0..128 {
                    q5k_bytes[off + 48 + j] = ((o * 13 + sb * 29 + j * 19) & 0xff) as u8;
                }
            }
        }
        out.push((GgmlType::Q5K, (n_in / 256) * 176, q5k_bytes));

        // IQ4_NL (18 B / 32 elems)
        let mut iq4nl_bytes = vec![0u8; n_out * (n_in / 32) * 18];
        for o in 0..n_out {
            for blk in 0..(n_in / 32) {
                let off = (o * (n_in / 32) + blk) * 18;
                let d = half::f16::from_f32(0.005 + (o as f32) * 0.001).to_le_bytes();
                iq4nl_bytes[off..off + 2].copy_from_slice(&d);
                for j in 0..16 {
                    iq4nl_bytes[off + 2 + j] = ((o * 43 + blk * 7 + j * 17) & 0xff) as u8;
                }
            }
        }
        out.push((GgmlType::IQ4NL, (n_in / 32) * 18, iq4nl_bytes));

        // IQ4_XS (136 B / 256 elems)
        let mut iq4xs_bytes = vec![0u8; n_out * (n_in / 256) * 136];
        for o in 0..n_out {
            for sb in 0..(n_in / 256) {
                let off = (o * (n_in / 256) + sb) * 136;
                let d = half::f16::from_f32(0.002 + (o as f32) * 0.0005).to_le_bytes();
                let sh = (((o * 0x1357) ^ (sb * 0x2468)) & 0xffff) as u16;
                iq4xs_bytes[off..off + 2].copy_from_slice(&d);
                iq4xs_bytes[off + 2..off + 4].copy_from_slice(&sh.to_le_bytes());
                for j in 0..4 {
                    iq4xs_bytes[off + 4 + j] = ((o * 19 + sb * 23 + j * 47) & 0xff) as u8;
                }
                for j in 0..128 {
                    iq4xs_bytes[off + 8 + j] = ((o * 11 + sb * 31 + j * 29) & 0xff) as u8;
                }
            }
        }
        out.push((GgmlType::IQ4XS, (n_in / 256) * 136, iq4xs_bytes));

        out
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
        let gpu_q8 = pipes.matmul_packed(&device, &queue, GgmlType::Q8_0, &q8_buf, &x_vec, n_in, n_out, 1).unwrap();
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
        let gpu_q4k = pipes.matmul_packed(&device, &queue, GgmlType::Q4K, &q4k_buf, &x_vec, n_in, n_out, 1).unwrap();
        for o in 0..n_out {
            let row_bytes = n_in / 256 * 144;
            tllm_core::ops::dequant_q4_k(&q4k_bytes[o * row_bytes..(o + 1) * row_bytes], &mut row_deq);
            let cpu_dot: f32 = row_deq.iter().zip(&x_vec).map(|(a, b)| a * b).sum();
            assert!((gpu_q4k[o] - cpu_dot).abs() < 1e-3, "q4_k mismatch row {o}: gpu={} cpu={cpu_dot}", gpu_q4k[o]);
        }

        // 4. Q6_K matvec
        let mut q6k_bytes = vec![0u8; n_out * (n_in / 256) * 210];
        for o in 0..n_out {
            let b_off = o * 210;
            for j in 0..128 {
                q6k_bytes[b_off + j] = ((o * 37 + j * 13) & 0xff) as u8;
            }
            for j in 0..64 {
                q6k_bytes[b_off + 128 + j] = ((o * 19 + j * 29) & 0xff) as u8;
            }
            for j in 0..16 {
                q6k_bytes[b_off + 192 + j] = (((o * 7 + j * 5) % 15) as i8 - 7) as u8;
            }
            let d = half::f16::from_f32(0.05 + o as f32 * 0.01).to_le_bytes();
            q6k_bytes[b_off + 208] = d[0];
            q6k_bytes[b_off + 209] = d[1];
        }
        let q6k_buf = upload_packed_weight(&device, "test_q6k", &q6k_bytes);
        let gpu_q6k = pipes.matmul_packed(&device, &queue, GgmlType::Q6K, &q6k_buf, &x_vec, n_in, n_out, 1).unwrap();
        for o in 0..n_out {
            let row_bytes = n_in / 256 * 210;
            tllm_core::ops::dequant_q6_k(&q6k_bytes[o * row_bytes..(o + 1) * row_bytes], &mut row_deq);
            let cpu_dot: f32 = row_deq.iter().zip(&x_vec).map(|(a, b)| a * b).sum();
            assert!((gpu_q6k[o] - cpu_dot).abs() < 1e-3, "q6_k mismatch row {o}: gpu={} cpu={cpu_dot}", gpu_q6k[o]);
        }

        // 5. MXFP4 matvec
        let mut mx_bytes = vec![0u8; n_out * (n_in / 32) * 17];
        for o in 0..n_out {
            for blk in 0..(n_in / 32) {
                let b_off = (o * (n_in / 32) + blk) * 17;
                mx_bytes[b_off] = (124 + (o + blk) % 6) as u8;
                for j in 0..16 {
                    mx_bytes[b_off + 1 + j] = (((o * 11 + blk * 7 + j * 3) & 0xff) ^ 0x5a) as u8;
                }
            }
        }
        let mx_buf = upload_packed_weight(&device, "test_mxfp4", &mx_bytes);
        let gpu_mx = pipes.matmul_packed(&device, &queue, GgmlType::MXFP4, &mx_buf, &x_vec, n_in, n_out, 1).unwrap();
        for o in 0..n_out {
            let row_bytes = n_in / 32 * 17;
            tllm_core::ops::dequant_mxfp4(&mx_bytes[o * row_bytes..(o + 1) * row_bytes], &mut row_deq);
            let cpu_dot: f32 = row_deq.iter().zip(&x_vec).map(|(a, b)| a * b).sum();
            assert!((gpu_mx[o] - cpu_dot).abs() < 1e-3, "mxfp4 mismatch row {o}: gpu={} cpu={cpu_dot}", gpu_mx[o]);
        }

        // 6. All 8 new Colibri Desktop quant kernels: BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, IQ4_NL, IQ4_XS.
        for (ty, row_bytes, raw) in make_quant_fixtures(n_in, n_out) {
            let buf = upload_packed_weight(&device, &format!("test_{ty:?}"), &raw);
            let gpu_out = pipes.matmul_packed(&device, &queue, ty, &buf, &x_vec, n_in, n_out, 1).unwrap();
            for o in 0..n_out {
                tllm_core::ops::dequant_gguf_row(ty, &raw[o * row_bytes..(o + 1) * row_bytes], &mut row_deq).unwrap();
                let cpu_dot: f32 = row_deq.iter().zip(&x_vec).map(|(a, b)| a * b).sum();
                assert!(
                    (gpu_out[o] - cpu_dot).abs() < 1e-3 * cpu_dot.abs().max(1.0),
                    "{ty:?} mismatch row {o}: gpu={} cpu={cpu_dot}",
                    gpu_out[o]
                );
            }
        }

        // 7. SiLU mul
        let gpu_silu = pipes.gated_act_mul(&device, &queue, &x, &w, false).unwrap();
        for i in 0..64 {
            let c = tllm_core::ops::silu(x[i]) * w[i];
            assert!((gpu_silu[i] - c).abs() < 1e-4);
        }
    }

    /// Reference bit-exact test for the 8 new quant fixture decoders even on headless CI hosts.
    /// The batched Q4_K kernel (4 activation rows per workgroup) must match `dequant -> f32 dot`
    /// for every row count, including partial row groups.
    #[test]
    fn q4k_batched_kernel_matches_cpu_for_any_row_count() {
        use crate::qdot::test_util::{random_blocks, rnd};
        let Ok((_info, device, queue)) = crate::device::open_device(None) else {
            return;
        };
        let pipes = WgpuComputePipelines::compile(&device);
        let mut seed = 7u64;
        let (n_in, n_out) = (1024usize, 37usize);
        let mut w = Vec::new();
        for _ in 0..n_out {
            w.extend_from_slice(&random_blocks(GgmlType::Q4K, n_in, &mut seed));
        }
        let buf = upload_packed_weight(&device, "q4k_batched", &w);
        let row_bytes = n_in / 256 * 144;
        for n_rows in [1usize, 2, 3, 4, 5, 9] {
            let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
            let gpu = pipes.matmul_packed(&device, &queue, GgmlType::Q4K, &buf, &x, n_in, n_out, n_rows).unwrap();
            assert_eq!(gpu.len(), n_rows * n_out);
            let mut deq = vec![0.0f32; n_in];
            for o in 0..n_out {
                tllm_core::ops::dequant_gguf_row(GgmlType::Q4K, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq)
                    .unwrap();
                for r in 0..n_rows {
                    let xr = &x[r * n_in..(r + 1) * n_in];
                    let cpu: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                    let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                    let g = gpu[r * n_out + o];
                    assert!((g - cpu).abs() <= 1e-4 * scale.max(1.0), "rows={n_rows} r={r} o={o}: gpu={g} cpu={cpu}");
                }
            }
        }
    }

    /// Exact CPU-side mirror test of the aligned `u32`/`vec4` bit-unpacking equations used in
    /// `MATVEC_Q5_K_WGSL`, `MATVEC_Q6_K_WGSL`, `GEMM_Q4_K_WGSL`, `GEMM_Q5_K_WGSL`, `GEMM_Q6_K_WGSL`,
    /// and `GEMM_Q8_0_WGSL` across multi-superblock rows (incl. odd 210-byte Q6_K and 34-byte Q8_0
    /// offsets). Runs even on headless CI hosts without a GPU adapter.
    #[test]
    fn wgsl_q5k_q6k_and_gemm_bit_unpack_formulas_match_dequant_cpu() {
        use crate::qdot::test_util::{random_blocks, rnd};
        let mut seed = 1337u64;
        let (n_in, n_out) = (1024usize, 7usize);
        let x: Vec<f32> = (0..n_in).map(|_| rnd(&mut seed) * 2.0).collect();

        let to_u32 = |raw: &[u8]| -> Vec<u32> {
            let mut pad = raw.to_vec();
            pad.resize(pad.len().div_ceil(4) * 4, 0);
            bytemuck::cast_slice(&pad).to_vec()
        };
        let load_u32_2b = |w: &[u32], byte_off: usize| -> u32 {
            let wi = byte_off >> 2;
            if (byte_off & 2) == 0 {
                w[wi]
            } else {
                (w[wi] >> 16) | (w[wi + 1] << 16)
            }
        };
        let load_f16_2b = |w: &[u32], byte_off: usize| -> f32 {
            let word = w[byte_off >> 2];
            let bits = if (byte_off & 2) != 0 { word >> 16 } else { word & 0xffff } as u16;
            half::f16::from_bits(bits).to_f32()
        };
        let sext_i8 = |b: u32| -> f32 { (((b & 0xff) << 24) as i32 >> 24) as f32 };
        let sc_byte = |k: u32, s0: u32, s1: u32, s2: u32| -> u32 {
            let w = if k < 4 {
                s0
            } else if k < 8 {
                s1
            } else {
                s2
            };
            (w >> ((k & 3) * 8)) & 0xff
        };

        // 1. Q5_K word-vectorized MATVEC / GEMM unpack vs `dequant_gguf_row`.
        let mut q5k_raw = Vec::new();
        for _ in 0..n_out {
            q5k_raw.extend_from_slice(&random_blocks(GgmlType::Q5K, n_in, &mut seed));
        }
        let q5k_u32 = to_u32(&q5k_raw);
        let mut deq = vec![0.0f32; n_in];
        let n_sb = n_in / 256;
        for o in 0..n_out {
            tllm_core::ops::dequant_gguf_row(GgmlType::Q5K, &q5k_raw[o * n_sb * 176..(o + 1) * n_sb * 176], &mut deq)
                .unwrap();
            let cpu: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
            let mut wgsl_acc = 0.0f32;
            for item in 0..(n_sb * 8) {
                let sb = item >> 3;
                let j = (item & 7) as u32;
                let c = (j >> 1) as usize;
                let hi = j & 1;
                let bw = o * n_sb * 44 + sb * 44;
                let d = half::f16::from_bits((q5k_u32[bw] & 0xffff) as u16).to_f32();
                let dmin = half::f16::from_bits((q5k_u32[bw] >> 16) as u16).to_f32();
                let (s0, s1, s2) = (q5k_u32[bw + 1], q5k_u32[bw + 2], q5k_u32[bw + 3]);
                let (sc, mn) = if j < 4 {
                    (sc_byte(j, s0, s1, s2) & 63, sc_byte(j + 4, s0, s1, s2) & 63)
                } else {
                    let qj4 = sc_byte(j + 4, s0, s1, s2);
                    (
                        (qj4 & 0x0f) | ((sc_byte(j - 4, s0, s1, s2) >> 6) << 4),
                        (qj4 >> 4) | ((sc_byte(j, s0, s1, s2) >> 6) << 4),
                    )
                };
                let (mut dq, mut sx) = (0.0f32, 0.0f32);
                for i in 0..8usize {
                    let wv = q5k_u32[bw + 12 + c * 8 + i];
                    let hv = q5k_u32[bw + 4 + i];
                    let q5 = ((if hi == 1 { wv >> 4 } else { wv }) & 0x0f0f_0f0f) | (((hv >> j) & 0x0101_0101) << 4);
                    let xb = sb * 256 + c * 64 + (hi as usize) * 32 + i * 4;
                    for b in 0..4 {
                        let qf = ((q5 >> (b * 8)) & 0xff) as f32;
                        dq += qf * x[xb + b];
                        sx += x[xb + b];
                    }
                }
                wgsl_acc += (d * sc as f32) * dq - (dmin * mn as f32) * sx;
            }
            assert!((wgsl_acc - cpu).abs() < 1e-3, "Q5_K row {o}: wgsl={wgsl_acc} cpu={cpu}");
        }

        // 2. Q6_K MATVEC (n_sb * 4 quarters) AND GEMM (k0 step 32, quad/lane unpack) vs `dequant_gguf_row`.
        let mut q6k_raw = Vec::new();
        for _ in 0..n_out {
            q6k_raw.extend_from_slice(&random_blocks(GgmlType::Q6K, n_in, &mut seed));
        }
        let q6k_u32 = to_u32(&q6k_raw);
        for o in 0..n_out {
            tllm_core::ops::dequant_gguf_row(GgmlType::Q6K, &q6k_raw[o * n_sb * 210..(o + 1) * n_sb * 210], &mut deq)
                .unwrap();
            let cpu: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
            let row_b = o * n_sb * 210;
            // Verify MATVEC_Q6_K_WGSL formula
            let mut mv_acc = 0.0f32;
            for item in 0..(n_sb * 4) {
                let sb = item >> 2;
                let half_idx = (item >> 1) & 1;
                let is_idx = item & 1;
                let b_off = row_b + sb * 210;
                let d = load_f16_2b(&q6k_u32, b_off + 208);
                let sc_base = b_off + 192 + half_idx * 8;
                let sc_lo = load_u32_2b(&q6k_u32, sc_base);
                let sc_hi = load_u32_2b(&q6k_u32, sc_base + 4);
                let sh = (is_idx * 8) as u32;
                let ds0 = d * sext_i8(sc_lo >> sh);
                let ds2 = d * sext_i8(sc_lo >> (16 + sh));
                let ds4 = d * sext_i8(sc_hi >> sh);
                let ds6 = d * sext_i8(sc_hi >> (16 + sh));
                let ql_base = b_off + half_idx * 64 + is_idx * 16;
                let qh_base = b_off + 128 + half_idx * 32 + is_idx * 16;
                let x0 = sb * 256 + half_idx * 128 + is_idx * 16;
                for i in 0..4usize {
                    let ql0 = load_u32_2b(&q6k_u32, ql_base + i * 4);
                    let ql32 = load_u32_2b(&q6k_u32, ql_base + 32 + i * 4);
                    let qhw = load_u32_2b(&q6k_u32, qh_base + i * 4);
                    let u1 = (ql0 & 0x0f0f_0f0f) | ((qhw & 0x0303_0303) << 4);
                    let u2 = (ql32 & 0x0f0f_0f0f) | (((qhw >> 2) & 0x0303_0303) << 4);
                    let u3 = ((ql0 >> 4) & 0x0f0f_0f0f) | (((qhw >> 4) & 0x0303_0303) << 4);
                    let u4 = ((ql32 >> 4) & 0x0f0f_0f0f) | (((qhw >> 6) & 0x0303_0303) << 4);
                    for b in 0..4 {
                        mv_acc += ds0 * (((u1 >> (b * 8)) & 0xff) as f32 - 32.0) * x[x0 + i * 4 + b]
                            + ds2 * (((u2 >> (b * 8)) & 0xff) as f32 - 32.0) * x[x0 + 32 + i * 4 + b]
                            + ds4 * (((u3 >> (b * 8)) & 0xff) as f32 - 32.0) * x[x0 + 64 + i * 4 + b]
                            + ds6 * (((u4 >> (b * 8)) & 0xff) as f32 - 32.0) * x[x0 + 96 + i * 4 + b];
                    }
                }
            }
            assert!((mv_acc - cpu).abs() < 1e-3, "MATVEC Q6_K row {o}: wgsl={mv_acc} cpu={cpu}");

            // Verify GEMM_Q6_K_WGSL quad/lane unpack formula
            let mut gemm_acc = 0.0f32;
            for k0 in (0..n_in).step_by(32) {
                let sb_i = k0 >> 8;
                let j = (k0 >> 5) & 7;
                let half_idx = j >> 2;
                let quad = j & 3;
                let b_off = row_b + sb_i * 210;
                let d = load_f16_2b(&q6k_u32, b_off + 208);
                let ql_sh = ((quad >> 1) * 4) as u32;
                let qh_sh = (quad * 2) as u32;
                for lane in 0..4usize {
                    let is_idx = lane >> 1;
                    let sc_b = q6k_raw[b_off + 192 + half_idx * 8 + quad * 2 + is_idx] as u32;
                    let ds = d * sext_i8(sc_b);
                    let ql_off = b_off + half_idx * 64 + (quad & 1) * 32 + lane * 8;
                    let qh_off = b_off + 128 + half_idx * 32 + lane * 8;
                    for wi in 0..2usize {
                        let qlw = load_u32_2b(&q6k_u32, ql_off + wi * 4);
                        let qhw = load_u32_2b(&q6k_u32, qh_off + wi * 4);
                        let u = ((qlw >> ql_sh) & 0x0f0f_0f0f) | (((qhw >> qh_sh) & 0x0303_0303) << 4);
                        for b in 0..4 {
                            let wv = ds * (((u >> (b * 8)) & 0xff) as f32 - 32.0);
                            gemm_acc += wv * x[k0 + lane * 8 + wi * 4 + b];
                        }
                    }
                }
            }
            assert!((gemm_acc - cpu).abs() < 1e-3, "GEMM Q6_K row {o}: wgsl={gemm_acc} cpu={cpu}");
        }
    }

    /// Tiled prefill GEMM (`BM=64, BN=32, BK=32`) and 4-row vectorized matvec for Q4_K / Q5_K / Q6_K /
    /// Q8_0 plus GPU causal Flash-Attention must match the CPU reference across odd tile sizes.
    #[test]
    fn q5k_q6k_and_tiled_gemm_kernels_match_cpu_when_adapter_present() {
        use crate::qdot::test_util::{random_blocks, rnd};
        let Ok((_info, device, queue)) = crate::device::open_device(None) else {
            return;
        };
        let pipes = WgpuComputePipelines::compile(&device);
        let mut seed = 42u64;
        let (n_in, n_out) = (512usize, 37usize);
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
            let mut w = Vec::new();
            for _ in 0..n_out {
                w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
            }
            let buf = upload_packed_weight(&device, &format!("gemm_{ty:?}"), &w);
            let row_bytes = ty.bytes_for(n_in as u64);
            for n_rows in [1usize, 3, 5, 8, 17, 65] {
                let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
                let gpu = pipes.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, n_rows).unwrap();
                let mut deq = vec![0.0f32; n_in];
                for o in 0..n_out {
                    tllm_core::ops::dequant_gguf_row(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq).unwrap();
                    for r in 0..n_rows {
                        let xr = &x[r * n_in..(r + 1) * n_in];
                        let cpu: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                        let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                        let g = gpu[r * n_out + o];
                        assert!(
                            (g - cpu).abs() <= 1e-3 * scale.max(1.0),
                            "{ty:?} rows={n_rows} r={r} o={o}: gpu={g} cpu={cpu}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn new_quant_fixtures_decode_cleanly_via_dequant_gguf_row() {
        let n_in = 256usize;
        let n_out = 4usize;
        let x_vec: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.03).sin()).collect();
        let mut row_deq = vec![0.0f32; n_in];
        for (ty, row_bytes, raw) in make_quant_fixtures(n_in, n_out) {
            assert_eq!(raw.len(), n_out * row_bytes, "{ty:?} byte length mismatch");
            for o in 0..n_out {
                tllm_core::ops::dequant_gguf_row(ty, &raw[o * row_bytes..(o + 1) * row_bytes], &mut row_deq).unwrap();
                assert!(row_deq.iter().all(|v| v.is_finite()), "{ty:?} produced non-finite value");
                let dot: f32 = row_deq.iter().zip(&x_vec).map(|(a, b)| a * b).sum();
                assert!(dot.is_finite(), "{ty:?} dot product non-finite");
            }
        }
    }
}

/// Shared helpers for the i-quant GPU-vs-CPU parity tests (dense matvec here, `MUL_MAT_ID` in
/// `moe_shaders`).
#[cfg(test)]
pub(crate) mod iq_test_util {
    use half::f16;
    use tllm_gguf::GgmlType;

    /// Every type that gained a dense WGSL matvec kernel in the i-quant port.
    pub(crate) const NEW_DENSE_TYPES: [GgmlType; 6] =
        [GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ1S, GgmlType::IQ1M];

    /// Every type that has a grouped `MUL_MAT_ID` kernel because of the i-quant port.
    pub(crate) const NEW_MOE_TYPES: [GgmlType; 13] = [
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::IQ2XXS,
        GgmlType::IQ2XS,
        GgmlType::IQ2S,
        GgmlType::IQ3XXS,
        GgmlType::IQ1S,
        GgmlType::IQ1M,
        GgmlType::IQ3S,
        GgmlType::IQ4NL,
        GgmlType::IQ4XS,
        GgmlType::BF16,
    ];

    /// K-quant / Q8_0 / BF16 / F16 types with generated decode matvec / `MUL_MAT_ID` kernels.
    pub(crate) const KQUANT_TYPES: [GgmlType; 30] = [
        GgmlType::Q2_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::MXFP4,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::IQ3S,
        GgmlType::BF16,
        GgmlType::F16,
        GgmlType::F32,
        GgmlType::NVFP4,
        GgmlType::Q8K,
        GgmlType::TQ1_0,
        GgmlType::TQ2_0,
        GgmlType::Q1_0,
        GgmlType::FP8E4M3,
        GgmlType::IQ2XXS,
        GgmlType::IQ2XS,
        GgmlType::IQ2S,
        GgmlType::IQ3XXS,
        GgmlType::IQ1S,
        GgmlType::IQ1M,
        GgmlType::IQ4NL,
        GgmlType::IQ4XS,
    ];

    /// `bytes` placed `prefix` bytes into a larger buffer (garbage before and after), as a [`WeightView`]: the
    /// kernels must start at `w_off` words past the 256-aligned binding start (file-view layout).
    pub(crate) fn upload_at_offset(
        device: &wgpu::Device,
        label: &str,
        bytes: &[u8],
        prefix: usize,
    ) -> crate::wview::WeightView {
        let mut v = vec![0xA5u8; prefix];
        v.extend_from_slice(bytes);
        v.resize(v.len().div_ceil(4) * 4 + 64, 0x5A);
        let buf = super::upload_packed_weight(device, label, &v);
        crate::wview::WeightView::at(buf, prefix as u64, bytes.len() as u64, 256)
    }

    pub(crate) fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn rnd_byte(seed: &mut u64) -> u8 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 40) as u8
    }

    /// Random-but-valid blocks: uniformly random payload bytes (every bit pattern is a valid
    /// i-quant code) with a sane f16 super-scale so dequantized magnitudes stay O(1).
    pub(crate) fn random_blocks(ty: GgmlType, n_in: usize, seed: &mut u64) -> Vec<u8> {
        let (bw, bb) = {
            let (e, b) = ty.block();
            (e as usize, b as usize)
        };
        let mut out = Vec::new();
        let bw = if ty == GgmlType::FP8E4M3 { 1 } else { bw };
        for _ in 0..n_in / bw {
            if ty == GgmlType::FP8E4M3 {
                // E4M3FN: avoid the NaN encodings (0x7f / 0xff); sign + exp + mantissa otherwise random.
                let b = rnd_byte(seed);
                out.push(if b & 0x7f == 0x7f { b & 0xfe } else { b });
                continue;
            }
            if ty == GgmlType::BF16 {
                out.extend_from_slice(&half::bf16::from_f32(rnd(seed)).to_le_bytes());
                continue;
            }
            if ty == GgmlType::F16 {
                out.extend_from_slice(&f16::from_f32(rnd(seed)).to_le_bytes());
                continue;
            }
            let mut blk: Vec<u8> = (0..bb).map(|_| rnd_byte(seed)).collect();
            let scale = f16::from_f32(0.01 * (1.0 + rnd(seed).abs()));
            match ty {
                GgmlType::IQ1M => {
                    // The f16 super-scale is spread over the top nibbles of the four u16 scales.
                    let bits = scale.to_bits();
                    for k in 0..4 {
                        let lo = blk[49 + 2 * k] & 0x0f;
                        blk[49 + 2 * k] = lo | ((((bits >> (4 * k)) & 0xf) as u8) << 4);
                    }
                }
                GgmlType::Q4_1 | GgmlType::Q5_1 => {
                    blk[0..2].copy_from_slice(&scale.to_le_bytes());
                    blk[2..4].copy_from_slice(&f16::from_f32(rnd(seed) * 0.1).to_le_bytes());
                }
                GgmlType::Q2K => {
                    blk[80..82].copy_from_slice(&scale.to_le_bytes());
                    blk[82..84].copy_from_slice(&f16::from_f32(0.01 * (1.0 + rnd(seed).abs())).to_le_bytes());
                }
                GgmlType::Q3K => blk[108..110].copy_from_slice(&scale.to_le_bytes()),
                GgmlType::Q8K => blk[0..4].copy_from_slice(&scale.to_f32().to_le_bytes()),
                GgmlType::TQ1_0 => blk[52..54].copy_from_slice(&scale.to_le_bytes()),
                GgmlType::TQ2_0 => blk[64..66].copy_from_slice(&scale.to_le_bytes()),
                GgmlType::Q4K | GgmlType::Q5K => {
                    blk[0..2].copy_from_slice(&scale.to_le_bytes());
                    blk[2..4].copy_from_slice(&f16::from_f32(0.01 * (1.0 + rnd(seed).abs())).to_le_bytes());
                }
                GgmlType::Q6K => blk[208..210].copy_from_slice(&scale.to_le_bytes()),
                GgmlType::NVFP4 => {
                    // UE4M3 sub-block scales around 2^-6 .. 2^-4 (valid, finite, never 0x7f).
                    for b in &mut blk[0..4] {
                        *b = 0x10 + (*b & 0x0f);
                    }
                }
                GgmlType::MXFP4 => {
                    // E8M0 exponent around 2^-7 .. 2^0 (valid, finite).
                    blk[0] = 120 + (blk[0] & 0x07);
                }
                GgmlType::F32 => {
                    for ch in blk.as_chunks_mut::<4>().0 {
                        *ch = (rnd(seed) * 0.5).to_le_bytes();
                    }
                }
                _ => blk[0..2].copy_from_slice(&scale.to_le_bytes()),
            }
            out.extend_from_slice(&blk);
        }
        out
    }

    /// Open the test device, honouring `TLLM_WGPU_ALLOW_SOFTWARE`. Returns `None` (test skipped)
    /// when no adapter exists, unless `TLLM_REQUIRE_GPU_TESTS` is set, in which case it panics so
    /// a silently-skipped GPU test cannot hide broken kernels.
    pub(crate) fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        match crate::device::open_device(None) {
            Ok((info, device, queue)) => {
                eprintln!("GPU test adapter: {info:?}");
                Some((device, queue))
            }
            Err(e) => {
                assert!(
                    std::env::var_os("TLLM_REQUIRE_GPU_TESTS").is_none(),
                    "TLLM_REQUIRE_GPU_TESTS set but no wgpu adapter available: {e:#}"
                );
                None
            }
        }
    }

    /// `|gpu - cpu|` relative to the sum of absolute dot-product terms (the natural f32 scale).
    pub(crate) fn rel_err(gpu: f32, cpu: f32, scale: f32) -> f32 {
        (gpu - cpu).abs() / scale.max(1e-3)
    }
}

#[cfg(test)]
mod iq_gpu_tests {
    use super::iq_test_util::*;
    use super::*;
    use tllm_gguf::GgmlType;

    /// Dense GPU matvec for each new i-quant type vs CPU dequant + dot, n_in = 512, several output
    /// rows, 1 and 3 activation rows (partial row group).
    #[test]
    fn iq_dense_matvec_matches_cpu_dequant_dot() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pipes = WgpuComputePipelines::compile(&device);
        let (n_in, n_out) = (512usize, 13usize);
        let mut seed = 0x1234_5678u64;
        for ty in NEW_DENSE_TYPES {
            assert!(has_wgsl_matvec_for(ty, n_in));
            let row_bytes = ty.bytes_for(n_in as u64);
            let mut w = Vec::new();
            for _ in 0..n_out {
                w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
            }
            let buf = upload_at_offset(&device, &format!("iq_dense_{ty:?}"), &w, 352);
            let mut max_rel = 0.0f32;
            for n_rows in [1usize, 3] {
                let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
                let gpu = pipes.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, n_rows).unwrap();
                assert_eq!(gpu.len(), n_rows * n_out);
                let mut deq = vec![0.0f32; n_in];
                for o in 0..n_out {
                    tllm_core::ops::dequant_gguf_row(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq).unwrap();
                    for r in 0..n_rows {
                        let xr = &x[r * n_in..(r + 1) * n_in];
                        let cpu: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                        let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                        let g = gpu[r * n_out + o];
                        let e = rel_err(g, cpu, scale);
                        max_rel = max_rel.max(e);
                        assert!(e <= 1e-3, "{ty:?} rows={n_rows} r={r} o={o}: gpu={g} cpu={cpu} rel={e}");
                        assert!(scale > 0.0, "{ty:?}: degenerate all-zero reference");
                    }
                }
            }
            eprintln!("iq dense matvec {ty:?}: max rel err {max_rel:e}");
        }
    }

    /// Nemotron Cascade-3 has `hidden = 2688`, routed `ffn = 1856`, shared `ffn = 3712`: none a multiple of
    /// 256, so llama.cpp stores those tensors of Q3_K / IQ2_XXS / IQ3_S (and Q4_K / Q5_K / Q6_K) files in the
    /// 32-wide fallback types (IQ4_NL, Q5_0, Q5_1, Q8_0). They must run at those widths, with both the
    /// tree-reduction and the subgroup kernels, for decode (1 row), a partial row group (3) and prefill rows.
    #[test]
    fn nemotron_fallback_quant_types_match_cpu_at_non_256_widths() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let has_sg = device.features().contains(wgpu::Features::SUBGROUP);
        let n_out = 70usize;
        let mut seed = 0x0c45_cade3u64;
        for use_sg in [false, true] {
            if use_sg && !has_sg {
                continue;
            }
            let pipes = WgpuComputePipelines::compile_with(&device, use_sg);
            for ty in [GgmlType::IQ4NL, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_1]
            {
                for n_in in [2688usize, 1856, 3712] {
                    assert!(has_wgsl_matvec_for(ty, n_in), "{ty:?} n_in={n_in}");
                    assert!(crate::gpu_decode::check_kquant_align(ty, n_in), "{ty:?} n_in={n_in}");
                    let row_bytes = ty.bytes_for(n_in as u64);
                    let mut w = Vec::new();
                    for _ in 0..n_out {
                        w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
                    }
                    let buf = upload_packed_weight(&device, "fallback_dense", &w);
                    for n_rows in [1usize, 3, 40] {
                        let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
                        let gpu = pipes.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, n_rows).unwrap();
                        let mut deq = vec![0.0f32; n_in];
                        for o in 0..n_out {
                            tllm_core::ops::dequant_gguf_row(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq)
                                .unwrap();
                            for r in 0..n_rows {
                                let xr = &x[r * n_in..(r + 1) * n_in];
                                let cpu: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                                let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                                let g = gpu[r * n_out + o];
                                let e = rel_err(g, cpu, scale);
                                assert!(
                                    e <= 1e-3,
                                    "{ty:?} sg={use_sg} n_in={n_in} rows={n_rows} r={r} o={o}: gpu={g} cpu={cpu} rel={e}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Desktop (GPU-only) coverage contract: every GGUF type of 8 bits and below (plus MXFP4 / NVFP4 / FP8) has a
    /// decode matvec, a prefill GEMM, a grouped `MUL_MAT_ID` kernel and passes the resident-graph alignment gate,
    /// in both the tree and the subgroup flavour. A type missing here would push a model off the GPU graph.
    #[test]
    fn every_desktop_quant_has_matvec_gemm_and_mul_mat_id() {
        let Some((device, _queue)) = test_device() else {
            return;
        };
        let has_sg = device.features().contains(wgpu::Features::SUBGROUP);
        let in_scope = [
            GgmlType::Q8_0,
            GgmlType::Q8K,
            GgmlType::Q6K,
            GgmlType::Q5K,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q4K,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::IQ4XS,
            GgmlType::IQ4NL,
            GgmlType::Q3K,
            GgmlType::IQ3S,
            GgmlType::IQ3XXS,
            GgmlType::Q2K,
            GgmlType::IQ2S,
            GgmlType::IQ2XS,
            GgmlType::IQ2XXS,
            GgmlType::IQ1S,
            GgmlType::IQ1M,
            GgmlType::TQ1_0,
            GgmlType::TQ2_0,
            GgmlType::Q1_0,
            GgmlType::Q2_0,
            GgmlType::MXFP4,
            GgmlType::NVFP4,
            GgmlType::FP8E4M3,
        ];
        for use_sg in [false, true] {
            if use_sg && !has_sg {
                continue;
            }
            let pl = WgpuComputePipelines::compile_with(&device, use_sg);
            for ty in in_scope {
                let n_in = 768;
                assert!(has_wgsl_matvec_for(ty, n_in), "{ty:?}: matvec gate");
                assert!(crate::gpu_decode::check_kquant_align(ty, n_in), "{ty:?}: resident-graph align gate");
                assert!(pl.matvec_pipeline_for(ty, n_in).is_some(), "{ty:?} sg={use_sg}: matvec pipeline");
                assert!(pl.gemm_pipeline(ty, n_in).is_some(), "{ty:?} sg={use_sg}: GEMM pipeline");
                assert!(crate::moe_shaders::has_wgsl_mul_mat_id(ty), "{ty:?}: mul_mat_id gate");
                assert!(pl.moe.mul_mat_id_pipeline_for(ty, n_in).is_some(), "{ty:?} sg={use_sg}: mul_mat_id pipeline");
            }
        }
    }

    #[test]
    fn matvec_alignment_gate_rejects_partial_blocks() {
        assert!(has_wgsl_matvec_for(GgmlType::IQ2XXS, 512));
        assert!(!has_wgsl_matvec_for(GgmlType::IQ2XXS, 288));
        assert!(has_wgsl_matvec_for(GgmlType::IQ4NL, 96));
        assert!(!has_wgsl_matvec_for(GgmlType::IQ4XS, 96));
        assert!(!has_wgsl_matvec_for(GgmlType::IQ1M, 100));
    }
}
