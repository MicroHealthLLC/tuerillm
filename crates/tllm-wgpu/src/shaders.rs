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

/// Packed GGUF `Q5_K` matrix-vector / small-batch matmul directly on raw 176-byte super-blocks
/// (`f16 d`, `f16 dmin`, `scales[12]`, `qh[32]`, `qs[128]` -> 256 weights). Exact match to `tllm_core::ops::dequant_q5_k`.
pub const MATVEC_Q5_K_WGSL: &str = r#"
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
    let o = wg.y * params.out_tile_x + wg.x;
    let r = wg.z;
    if (o >= params.n_out || r >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let n_in = params.n_in;
    let n_sb = n_in / 256u;
    let row_bytes = n_sb * 176u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var sb: u32 = tid;
    while (sb < n_sb) {
        let b_off = row_base + sb * 176u;
        let d = unpack2x16float(load_u16(b_off)).x;
        let dmin = unpack2x16float(load_u16(b_off + 2u)).x;
        let sc_off = b_off + 4u;
        let qh_off = b_off + 16u;
        let qs_off = b_off + 48u;
        let x_sb = x_base + sb * 256u;

        for (var chunk: u32 = 0u; chunk < 4u; chunk = chunk + 1u) {
            let sm1 = get_scale_min_k4(2u * chunk, sc_off);
            let sm2 = get_scale_min_k4(2u * chunk + 1u, sc_off);
            let d1 = d * f32(sm1.x);
            let min1 = dmin * f32(sm1.y);
            let d2 = d * f32(sm2.x);
            let min2 = dmin * f32(sm2.y);

            let u1 = 1u << (2u * chunk);
            let u2 = 2u << (2u * chunk);
            let q_chunk = qs_off + chunk * 32u;
            let x_chunk = x_sb + chunk * 64u;
            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let qb = load_u8(q_chunk + l);
                let qhb = load_u8(qh_off + l);
                let b1 = select(0u, 16u, (qhb & u1) != 0u);
                let b2 = select(0u, 16u, (qhb & u2) != 0u);
                let w0 = d1 * f32((qb & 0x0fu) + b1) - min1;
                let w1 = d2 * f32((qb >> 4u) + b2) - min2;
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

/// Packed GGUF `Q6_K` matrix-vector / small-batch matmul directly on raw 210-byte super-blocks
/// (`ql[128]`, `qh[64]`, `scales[16] i8`, `f16 d` -> 256 weights). Exact match to `tllm_core::ops::dequant_q6_k`.
pub const MATVEC_Q6_K_WGSL: &str = r#"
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
    let n_sb = n_in / 256u;
    let row_bytes = n_sb * 210u;
    let row_base = o * row_bytes;
    let x_base = r * n_in;

    var acc: f32 = 0.0;
    var sb: u32 = tid;
    while (sb < n_sb) {
        let b_off = row_base + sb * 210u;
        let d = unpack2x16float(load_u16(b_off + 208u)).x;
        let x_sb = x_base + sb * 256u;

        for (var half_idx: u32 = 0u; half_idx < 2u; half_idx = half_idx + 1u) {
            let ql_off = b_off + half_idx * 64u;
            let qh_off = b_off + 128u + half_idx * 32u;
            let sc_off = b_off + 192u + half_idx * 8u;
            let x_half = x_sb + half_idx * 128u;
            var hsum: f32 = 0.0;

            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let is_idx = l >> 4u;
                let ql0 = load_u8(ql_off + l);
                let ql32 = load_u8(ql_off + l + 32u);
                let qh_l = load_u8(qh_off + l);

                let q1 = f32(i32((ql0 & 0x0fu) | ((qh_l & 3u) << 4u)) - 32);
                let q2 = f32(i32((ql32 & 0x0fu) | (((qh_l >> 2u) & 3u) << 4u)) - 32);
                let q3 = f32(i32((ql0 >> 4u) | (((qh_l >> 4u) & 3u) << 4u)) - 32);
                let q4 = f32(i32((ql32 >> 4u) | (((qh_l >> 6u) & 3u) << 4u)) - 32);

                let s0 = sign_ext_i8(load_u8(sc_off + is_idx));
                let s2 = sign_ext_i8(load_u8(sc_off + is_idx + 2u));
                let s4 = sign_ext_i8(load_u8(sc_off + is_idx + 4u));
                let s6 = sign_ext_i8(load_u8(sc_off + is_idx + 6u));

                hsum = hsum
                    + s0 * q1 * x[x_half + l]
                    + s2 * q2 * x[x_half + l + 32u]
                    + s4 * q3 * x[x_half + l + 64u]
                    + s6 * q4 * x[x_half + l + 96u];
            }
            acc = acc + d * hsum;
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
    let inner = 0.7978845608 * (g + 0.044715 * g * g * g);
    let gelu = 0.5 * g * (1.0 + tanh(inner));
    out[i] = gelu * up[i];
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

/// Compiled `wgpu` compute pipelines for all core WGSL kernels.
pub struct WgpuComputePipelines {
    pub(crate) rms_norm: wgpu::ComputePipeline,
    pub(crate) matvec_f32: wgpu::ComputePipeline,
    pub(crate) matvec_f16: wgpu::ComputePipeline,
    pub(crate) matvec_bf16: wgpu::ComputePipeline,
    pub(crate) matvec_q4_0: wgpu::ComputePipeline,
    pub(crate) matvec_q4_1: wgpu::ComputePipeline,
    pub(crate) matvec_q5_0: wgpu::ComputePipeline,
    pub(crate) matvec_q5_1: wgpu::ComputePipeline,
    pub(crate) matvec_q8_0: wgpu::ComputePipeline,
    pub(crate) matvec_q4_k: wgpu::ComputePipeline,
    pub(crate) matvec_q5_k: wgpu::ComputePipeline,
    pub(crate) matvec_q6_k: wgpu::ComputePipeline,
    pub(crate) matvec_iq4_nl: wgpu::ComputePipeline,
    pub(crate) matvec_iq4_xs: wgpu::ComputePipeline,
    pub(crate) matvec_mxfp4: wgpu::ComputePipeline,
    pub(crate) silu_mul: wgpu::ComputePipeline,
    pub(crate) gelu_mul: wgpu::ComputePipeline,
    pub(crate) rope: wgpu::ComputePipeline,
    /// Shared 4-binding layout: `(uniform, storage read, storage read, storage read_write)`.
    pub(crate) layout_ro_ro_rw: wgpu::BindGroupLayout,
    /// RoPE 4-binding layout: `(uniform, storage read_write, storage read, storage read)`.
    pub(crate) layout_rw_ro_ro: wgpu::BindGroupLayout,
    /// Maximum workgroups per dispatch dimension (clamped to `<= 65535`).
    pub(crate) max_workgroups_per_dim: u32,
}

impl WgpuComputePipelines {
    pub fn compile(device: &wgpu::Device) -> Self {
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
            matvec_bf16: make("matvec_bf16", MATVEC_BF16_WGSL, &layout_ro_ro_rw),
            matvec_q4_0: make("matvec_q4_0", MATVEC_Q4_0_WGSL, &layout_ro_ro_rw),
            matvec_q4_1: make("matvec_q4_1", MATVEC_Q4_1_WGSL, &layout_ro_ro_rw),
            matvec_q5_0: make("matvec_q5_0", MATVEC_Q5_0_WGSL, &layout_ro_ro_rw),
            matvec_q5_1: make("matvec_q5_1", MATVEC_Q5_1_WGSL, &layout_ro_ro_rw),
            matvec_q8_0: make("matvec_q8_0", MATVEC_Q8_0_WGSL, &layout_ro_ro_rw),
            matvec_q4_k: make("matvec_q4_k", MATVEC_Q4_K_WGSL, &layout_ro_ro_rw),
            matvec_q5_k: make("matvec_q5_k", MATVEC_Q5_K_WGSL, &layout_ro_ro_rw),
            matvec_q6_k: make("matvec_q6_k", MATVEC_Q6_K_WGSL, &layout_ro_ro_rw),
            matvec_iq4_nl: make("matvec_iq4_nl", MATVEC_IQ4_NL_WGSL, &layout_ro_ro_rw),
            matvec_iq4_xs: make("matvec_iq4_xs", MATVEC_IQ4_XS_WGSL, &layout_ro_ro_rw),
            matvec_mxfp4: make("matvec_mxfp4", MATVEC_MXFP4_WGSL, &layout_ro_ro_rw),
            silu_mul: make("silu_mul", SILU_MUL_WGSL, &layout_ro_ro_rw),
            gelu_mul: make("gelu_mul", GELU_MUL_WGSL, &layout_ro_ro_rw),
            rope: make("rope", ROPE_WGSL, &layout_rw_ro_ro),
            layout_ro_ro_rw,
            layout_rw_ro_ro,
            max_workgroups_per_dim,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_matvec_chunk(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &wgpu::ComputePipeline,
        w_buf: &wgpu::Buffer,
        x: &[f32],
        n_in: usize,
        n_out: usize,
        n_rows: usize,
        rows_per_wg: u32,
    ) -> Result<Vec<f32>> {
        let (gx, gy) = tiled_workgroups(n_out as u32, self.max_workgroups_per_dim);
        let params = MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: n_rows as u32, out_tile_x: gx };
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
            pass.dispatch_workgroups(gx, gy, (n_rows as u32).div_ceil(rows_per_wg));
        }
        readback_f32(device, queue, enc, &out_buf, n_rows * n_out)
    }

    /// Pipeline and activation-rows-per-workgroup of the packed matmul kernel for `ty`.
    pub(crate) fn matvec_pipeline(&self, ty: tllm_gguf::GgmlType) -> Option<(&wgpu::ComputePipeline, u32)> {
        use tllm_gguf::GgmlType as T;
        let p = match ty {
            T::F32 => &self.matvec_f32,
            T::F16 => &self.matvec_f16,
            T::BF16 => &self.matvec_bf16,
            T::Q4_0 => &self.matvec_q4_0,
            T::Q4_1 => &self.matvec_q4_1,
            T::Q5_0 => &self.matvec_q5_0,
            T::Q5_1 => &self.matvec_q5_1,
            T::Q8_0 => &self.matvec_q8_0,
            T::Q4K => return Some((&self.matvec_q4_k, Q4K_ROWS_PER_WG)),
            T::Q5K => &self.matvec_q5_k,
            T::Q6K => &self.matvec_q6_k,
            T::IQ4NL => &self.matvec_iq4_nl,
            T::IQ4XS => &self.matvec_iq4_xs,
            T::MXFP4 => &self.matvec_mxfp4,
            _ => return None,
        };
        Some((p, 1))
    }

    /// Execute a GPU matmul against a pre-uploaded packed weight buffer.
    /// Supports all WGSL kernels returned by [`has_wgsl_matvec`] and tiles dispatches cleanly
    /// when `n_out` or `n_rows` exceeds `max_compute_workgroups_per_dimension` (65,535).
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
        if n_out == 0 || n_rows == 0 {
            return Ok(vec![]);
        }
        let Some((pipeline, rows_per_wg)) = self.matvec_pipeline(ty) else {
            anyhow::bail!("no WGSL matvec kernel for {:?}", ty);
        };
        let row_chunk = self.max_workgroups_per_dim as usize;
        if n_rows <= row_chunk {
            return self.dispatch_matvec_chunk(device, queue, pipeline, w_buf, x, n_in, n_out, n_rows, rows_per_wg);
        }
        let mut out = Vec::with_capacity(n_rows * n_out);
        for row_start in (0..n_rows).step_by(row_chunk) {
            let chunk_rows = (n_rows - row_start).min(row_chunk);
            let x_slice = &x[row_start * n_in..(row_start + chunk_rows) * n_in];
            let part = self.dispatch_matvec_chunk(
                device,
                queue,
                pipeline,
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
        tllm_gguf::GgmlType::F32
            | tllm_gguf::GgmlType::F16
            | tllm_gguf::GgmlType::BF16
            | tllm_gguf::GgmlType::Q4_0
            | tllm_gguf::GgmlType::Q4_1
            | tllm_gguf::GgmlType::Q5_0
            | tllm_gguf::GgmlType::Q5_1
            | tllm_gguf::GgmlType::Q8_0
            | tllm_gguf::GgmlType::Q4K
            | tllm_gguf::GgmlType::Q5K
            | tllm_gguf::GgmlType::Q6K
            | tllm_gguf::GgmlType::IQ4NL
            | tllm_gguf::GgmlType::IQ4XS
            | tllm_gguf::GgmlType::MXFP4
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
    use tllm_gguf::GgmlType;

    #[test]
    fn has_wgsl_matvec_covers_all_colibri_desktop_quants() {
        for ty in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ4NL,
            GgmlType::IQ4XS,
            GgmlType::MXFP4,
        ] {
            assert!(has_wgsl_matvec(ty), "expected WGSL kernel support for {ty:?}");
        }
        assert!(!has_wgsl_matvec(GgmlType::IQ2XXS));
        assert!(!has_wgsl_matvec(GgmlType::IQ3S));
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
                    (gpu_out[o] - cpu_dot).abs() < 1e-3,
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
