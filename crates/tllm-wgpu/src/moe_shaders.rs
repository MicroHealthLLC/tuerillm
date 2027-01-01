//! Single-dispatch grouped MoE GPU kernels (`mul_mat_id`, router, job packer, weighted combine).
//!
//! Eliminates the per-expert blocking GPU submission bottleneck (previously `m * top_k * 3`
//! separate submits per MoE layer) by storing resident experts contiguously in a [`GpuExpertBank`]
//! and dispatching all active `(expert, token_group)` jobs for `gate`, `up`, and `down` in one
//! compute dispatch each (and inside one single command buffer for the whole layer or whole token).

use crate::shaders::{iq_kernel_wgsl, IqKind};
use bytemuck::{Pod, Zeroable};
use tllm_gguf::GgmlType;

/// Number of `u32` words per grouped job record in the `jobs` storage buffer:
/// `[expert_id, count (1..=4), x_row0, x_row1, x_row2, x_row3, out_slot0, out_slot1, out_slot2, out_slot3]`.
pub const MOE_JOB_STRIDE: usize = 10;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MulMatIdParams {
    pub(crate) n_in: u32,
    pub(crate) n_out: u32,
    pub(crate) n_groups: u32,
    pub(crate) out_tile_x: u32,
    /// Byte stride between consecutive experts in `w_u32` (always a multiple of 4).
    pub(crate) exp_stride_bytes: u32,
    /// `u32` words from the bound start of the bank binding to the bank (see `wview`).
    pub(crate) w_off: u32,
    pub(crate) _p2: u32,
    pub(crate) _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoeRouteParams {
    pub(crate) n_tokens: u32,
    pub(crate) n_experts: u32,
    pub(crate) top_k: u32,
    pub(crate) use_sigmoid: u32,
    pub(crate) norm_weights: u32,
    pub(crate) has_bias: u32,
    pub(crate) weights_scale: f32,
    pub(crate) _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoePackJobsParams {
    pub(crate) n_tokens: u32,
    pub(crate) top_k: u32,
    /// `0` = gate/up (`x_row = token_idx`, `out_slot = slot`), `1` = down (`x_row = slot`, `out_slot = slot`).
    pub(crate) mode: u32,
    pub(crate) _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoeCombineParams {
    pub(crate) n_tokens: u32,
    pub(crate) hidden: u32,
    pub(crate) top_k: u32,
    pub(crate) wg_x: u32,
}

/// GPU MoE top-k router matching `cpu::route_experts` (softmax/sigmoid, optional bias, top-k,
/// weight renormalization, optional scaling). Writes `(exp_id, bitcast<u32>(weight))` pairs to
/// `route_out` (`[n_tokens * top_k * 2]`). Supports up to 1024 experts.
pub const MOE_ROUTE_WGSL: &str = r#"
struct Params {
    n_tokens: u32,
    n_experts: u32,
    top_k: u32,
    use_sigmoid: u32,
    norm_weights: u32,
    has_bias: u32,
    weights_scale: f32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> route_out: array<u32>;

var<workgroup> probs: array<f32, 1024>;
var<workgroup> ranks: array<f32, 1024>;
var<workgroup> used: array<u32, 1024>;
var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg.x;
    if (r >= params.n_tokens) {
        return;
    }
    let tid = lid.x;
    let n_exp = min(params.n_experts, 1024u);
    let base = r * params.n_experts;

    if (params.use_sigmoid != 0u) {
        for (var i: u32 = tid; i < n_exp; i = i + 64u) {
            let lg = logits[base + i];
            // `use_sigmoid == 2`: DeepSeek-V4 sqrt(softplus) gating.
            var p = 1.0 / (1.0 + exp(-lg));
            if (params.use_sigmoid == 2u) {
                p = sqrt(select(log(1.0 + exp(lg)), lg, lg > 20.0));
            }
            probs[i] = p;
            let b = select(0.0, bias[i], params.has_bias != 0u);
            ranks[i] = p + b;
            used[i] = 0u;
        }
        workgroupBarrier();
    } else {
        var mx: f32 = -3.0e38;
        for (var i: u32 = tid; i < n_exp; i = i + 64u) {
            mx = max(mx, logits[base + i]);
        }
        smem[tid] = mx;
        workgroupBarrier();
        var s: u32 = 32u;
        while (s > 0u) {
            if (tid < s) {
                smem[tid] = max(smem[tid], smem[tid + s]);
            }
            workgroupBarrier();
            s = s >> 1u;
        }
        let gmax = smem[0];
        workgroupBarrier();

        var sum_e: f32 = 0.0;
        for (var i: u32 = tid; i < n_exp; i = i + 64u) {
            let e = exp(logits[base + i] - gmax);
            probs[i] = e;
            sum_e = sum_e + e;
        }
        smem[tid] = sum_e;
        workgroupBarrier();
        s = 32u;
        while (s > 0u) {
            if (tid < s) {
                smem[tid] = smem[tid] + smem[tid + s];
            }
            workgroupBarrier();
            s = s >> 1u;
        }
        let inv = 1.0 / max(smem[0], 1.0e-12);
        for (var i: u32 = tid; i < n_exp; i = i + 64u) {
            let p = probs[i] * inv;
            probs[i] = p;
            let b = select(0.0, bias[i], params.has_bias != 0u);
            ranks[i] = p + b;
            used[i] = 0u;
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let top_k = min(params.top_k, n_exp);
        var w_sum: f32 = 0.0;
        let out_base = r * params.top_k * 2u;
        for (var k: u32 = 0u; k < top_k; k = k + 1u) {
            var best_i: u32 = 0u;
            var best_r: f32 = -3.0e38;
            for (var i: u32 = 0u; i < n_exp; i = i + 1u) {
                if (used[i] == 0u && ranks[i] > best_r) {
                    best_r = ranks[i];
                    best_i = i;
                }
            }
            used[best_i] = 1u;
            let w = probs[best_i];
            w_sum = w_sum + w;
            route_out[out_base + k * 2u] = best_i;
            route_out[out_base + k * 2u + 1u] = bitcast<u32>(w);
        }
        let norm_inv = select(1.0, 1.0 / max(w_sum, 1.0e-12), params.norm_weights != 0u);
        let scale = select(1.0, params.weights_scale, params.weights_scale != 0.0);
        let factor = norm_inv * scale;
        if (factor != 1.0) {
            for (var k: u32 = 0u; k < top_k; k = k + 1u) {
                let w = bitcast<f32>(route_out[out_base + k * 2u + 1u]) * factor;
                route_out[out_base + k * 2u + 1u] = bitcast<u32>(w);
            }
        }
    }
}
"#;

/// Parallel-top-k variant of [`MOE_ROUTE_WGSL`] (same bindings and output): a workgroup arg-max per round instead of one
/// thread scanning `top_k x n_experts`. The Inkling graph text-patches the serial source, so that one is kept as is.
pub const MOE_ROUTE_PAR_WGSL: &str = r#"
struct Params {
    n_tokens: u32,
    n_experts: u32,
    top_k: u32,
    use_sigmoid: u32,
    norm_weights: u32,
    has_bias: u32,
    weights_scale: f32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> route_out: array<u32>;

var<workgroup> probs: array<f32, 1024>;
var<workgroup> ranks: array<f32, 1024>;
var<workgroup> used: array<u32, 1024>;
var<workgroup> smem: array<f32, 64>;
var<workgroup> smem_i: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg.x;
    if (r >= params.n_tokens) {
        return;
    }
    let tid = lid.x;
    let n_exp = min(params.n_experts, 1024u);
    let base = r * params.n_experts;

    if (params.use_sigmoid != 0u) {
        for (var i: u32 = tid; i < n_exp; i = i + 64u) {
            let lg = logits[base + i];
            // `use_sigmoid == 2`: DeepSeek-V4 sqrt(softplus) gating.
            var p = 1.0 / (1.0 + exp(-lg));
            if (params.use_sigmoid == 2u) {
                p = sqrt(select(log(1.0 + exp(lg)), lg, lg > 20.0));
            }
            probs[i] = p;
            let b = select(0.0, bias[i], params.has_bias != 0u);
            ranks[i] = p + b;
            used[i] = 0u;
        }
        workgroupBarrier();
    } else {
        var mx: f32 = -3.0e38;
        for (var i: u32 = tid; i < n_exp; i = i + 64u) {
            mx = max(mx, logits[base + i]);
        }
        smem[tid] = mx;
        workgroupBarrier();
        var s: u32 = 32u;
        while (s > 0u) {
            if (tid < s) {
                smem[tid] = max(smem[tid], smem[tid + s]);
            }
            workgroupBarrier();
            s = s >> 1u;
        }
        let gmax = smem[0];
        workgroupBarrier();

        var sum_e: f32 = 0.0;
        for (var i: u32 = tid; i < n_exp; i = i + 64u) {
            let e = exp(logits[base + i] - gmax);
            probs[i] = e;
            sum_e = sum_e + e;
        }
        smem[tid] = sum_e;
        workgroupBarrier();
        s = 32u;
        while (s > 0u) {
            if (tid < s) {
                smem[tid] = smem[tid] + smem[tid + s];
            }
            workgroupBarrier();
            s = s >> 1u;
        }
        let inv = 1.0 / max(smem[0], 1.0e-12);
        for (var i: u32 = tid; i < n_exp; i = i + 64u) {
            let p = probs[i] * inv;
            probs[i] = p;
            let b = select(0.0, bias[i], params.has_bias != 0u);
            ranks[i] = p + b;
            used[i] = 0u;
        }
        workgroupBarrier();
    }

    // Top-k: `top_k` rounds of a workgroup arg-max (each thread scans its strided slice, then a tree reduce).
    // Ties resolve to the lowest expert index, like the serial scan this replaced (one thread looping
    // `top_k x n_experts`, ~230 us for 512 experts).
    let top_k = min(params.top_k, n_exp);
    let out_base = r * params.top_k * 2u;
    var w_sum: f32 = 0.0;
    for (var k: u32 = 0u; k < top_k; k = k + 1u) {
        var best_i: u32 = 0u;
        var best_r: f32 = -3.0e38;
        for (var i: u32 = tid; i < n_exp; i = i + 64u) {
            if (used[i] == 0u && ranks[i] > best_r) {
                best_r = ranks[i];
                best_i = i;
            }
        }
        smem[tid] = best_r;
        smem_i[tid] = best_i;
        workgroupBarrier();
        var st: u32 = 32u;
        while (st > 0u) {
            if (tid < st) {
                let ov = smem[tid + st];
                let oi = smem_i[tid + st];
                if (ov > smem[tid] || (ov == smem[tid] && oi < smem_i[tid])) {
                    smem[tid] = ov;
                    smem_i[tid] = oi;
                }
            }
            workgroupBarrier();
            st = st >> 1u;
        }
        let sel = smem_i[0];
        workgroupBarrier();
        if (tid == 0u) {
            used[sel] = 1u;
            let w = probs[sel];
            w_sum = w_sum + w;
            route_out[out_base + k * 2u] = sel;
            route_out[out_base + k * 2u + 1u] = bitcast<u32>(w);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let norm_inv = select(1.0, 1.0 / max(w_sum, 1.0e-12), params.norm_weights != 0u);
        let scale = select(1.0, params.weights_scale, params.weights_scale != 0.0);
        let factor = norm_inv * scale;
        if (factor != 1.0) {
            for (var k: u32 = 0u; k < top_k; k = k + 1u) {
                let w = bitcast<f32>(route_out[out_base + k * 2u + 1u]) * factor;
                route_out[out_base + k * 2u + 1u] = bitcast<u32>(w);
            }
        }
    }
}
"#;

/// Convert `route_out` `(exp_id, weight)` pairs into a `MUL_MAT_ID` job table on GPU (zero CPU sync).
pub const MOE_PACK_JOBS_WGSL: &str = r#"
struct Params {
    n_tokens: u32,
    top_k: u32,
    mode: u32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> route_out: array<u32>;
@group(0) @binding(2) var<storage, read_write> jobs: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    let total = params.n_tokens * params.top_k;
    if (slot >= total) {
        return;
    }
    let exp_id = route_out[slot * 2u];
    let x_row = select(slot / params.top_k, slot, params.mode != 0u);
    let jb = slot * 10u;
    jobs[jb] = exp_id;
    jobs[jb + 1u] = 1u;
    jobs[jb + 2u] = x_row;
    jobs[jb + 3u] = 0u;
    jobs[jb + 4u] = 0u;
    jobs[jb + 5u] = 0u;
    jobs[jb + 6u] = slot;
    jobs[jb + 7u] = 0u;
    jobs[jb + 8u] = 0u;
    jobs[jb + 9u] = 0u;
}
"#;

/// Weighted reduction across `top_k` expert outputs for each token:
/// `out[r * hidden + d] = sum_{k=0..top_k} weight[r, k] * expert_out[(r * top_k + k) * hidden + d]`.
pub const MOE_COMBINE_WGSL: &str = r#"
struct Params {
    n_tokens: u32,
    hidden: u32,
    top_k: u32,
    wg_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> expert_out: array<f32>;
@group(0) @binding(2) var<storage, read> route_out: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    let total = params.n_tokens * params.hidden;
    if (idx >= total) {
        return;
    }
    let r = idx / params.hidden;
    let d = idx % params.hidden;
    var acc: f32 = 0.0;
    let slot_base = r * params.top_k;
    for (var k: u32 = 0u; k < params.top_k; k = k + 1u) {
        let slot = slot_base + k;
        let w = bitcast<f32>(route_out[slot * 2u + 1u]);
        acc = acc + w * expert_out[slot * params.hidden + d];
    }
    out[idx] = acc;
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `Q4_K` (aligned `u32` weights, `vec4<f32>` activations,
/// up to 4 activation rows sharing each expert load per workgroup).
pub const MUL_MAT_ID_Q4_K_WGSL: &str = r#"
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
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u];
    let xr1 = jobs[jb + 3u];
    let xr2 = jobs[jb + 4u];
    let xr3 = jobs[jb + 5u];
    let tid = lid.x;
    let n_sb = params.n_in / 256u;
    let exp_w = exp_id * (params.exp_stride_bytes >> 2u);
    let row_w = exp_w + o * n_sb * 36u;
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
            let xv0 = x4[xr0 * xs4 + xi0 + i];
            dq.x = dq.x + dot(qv, xv0);
            sx.x = sx.x + dot(xv0, vec4<f32>(1.0));
            if (nr > 1u) {
                let xv1 = x4[xr1 * xs4 + xi0 + i];
                dq.y = dq.y + dot(qv, xv1);
                sx.y = sx.y + dot(xv1, vec4<f32>(1.0));
            }
            if (nr > 2u) {
                let xv2 = x4[xr2 * xs4 + xi0 + i];
                dq.z = dq.z + dot(qv, xv2);
                sx.z = sx.z + dot(xv2, vec4<f32>(1.0));
            }
            if (nr > 3u) {
                let xv3 = x4[xr3 * xs4 + xi0 + i];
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `Q5_K`.
pub const MUL_MAT_ID_Q5_K_WGSL: &str = r#"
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
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u];
    let xr1 = jobs[jb + 3u];
    let xr2 = jobs[jb + 4u];
    let xr3 = jobs[jb + 5u];
    let tid = lid.x;
    let n_sb = params.n_in / 256u;
    let exp_w = exp_id * (params.exp_stride_bytes >> 2u);
    let row_w = exp_w + o * n_sb * 44u;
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
            let q5 = (select(wv, wv >> 4u, hi == 1u) & 0x0f0f0f0fu) | (((hv >> j) & 0x01010101u) << 4u);
            let qv = vec4<f32>(
                f32(q5 & 0xffu),
                f32((q5 >> 8u) & 0xffu),
                f32((q5 >> 16u) & 0xffu),
                f32(q5 >> 24u),
            );
            let xv0 = x4[xr0 * xs4 + xi0 + i];
            dq.x = dq.x + dot(qv, xv0);
            sx.x = sx.x + dot(xv0, vec4<f32>(1.0));
            if (nr > 1u) {
                let xv1 = x4[xr1 * xs4 + xi0 + i];
                dq.y = dq.y + dot(qv, xv1);
                sx.y = sx.y + dot(xv1, vec4<f32>(1.0));
            }
            if (nr > 2u) {
                let xv2 = x4[xr2 * xs4 + xi0 + i];
                dq.z = dq.z + dot(qv, xv2);
                sx.z = sx.z + dot(xv2, vec4<f32>(1.0));
            }
            if (nr > 3u) {
                let xv3 = x4[xr3 * xs4 + xi0 + i];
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `Q6_K`.
pub const MUL_MAT_ID_Q6_K_WGSL: &str = r#"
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
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u];
    let xr1 = jobs[jb + 3u];
    let xr2 = jobs[jb + 4u];
    let xr3 = jobs[jb + 5u];
    let tid = lid.x;
    let n_sb = params.n_in / 256u;
    let row_base = exp_id * params.exp_stride_bytes + o * n_sb * 210u;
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
            let xb0 = xr0 * xs4 + xi;
            p0.x = p0.x + dot(q1, x4[xb0]);
            p2.x = p2.x + dot(q2, x4[xb0 + 8u]);
            p4.x = p4.x + dot(q3, x4[xb0 + 16u]);
            p6.x = p6.x + dot(q4, x4[xb0 + 24u]);
            if (nr > 1u) {
                let xb1 = xr1 * xs4 + xi;
                p0.y = p0.y + dot(q1, x4[xb1]);
                p2.y = p2.y + dot(q2, x4[xb1 + 8u]);
                p4.y = p4.y + dot(q3, x4[xb1 + 16u]);
                p6.y = p6.y + dot(q4, x4[xb1 + 24u]);
            }
            if (nr > 2u) {
                let xb2 = xr2 * xs4 + xi;
                p0.z = p0.z + dot(q1, x4[xb2]);
                p2.z = p2.z + dot(q2, x4[xb2 + 8u]);
                p4.z = p4.z + dot(q3, x4[xb2 + 16u]);
                p6.z = p6.z + dot(q4, x4[xb2 + 24u]);
            }
            if (nr > 3u) {
                let xb3 = xr3 * xs4 + xi;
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `Q8_0`.
pub const MUL_MAT_ID_Q8_0_WGSL: &str = r#"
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

fn unpack_i8_vec4(u: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(bitcast<i32>((u & 0xffu) << 24u) >> 24u),
        f32(bitcast<i32>(((u >> 8u) & 0xffu) << 24u) >> 24u),
        f32(bitcast<i32>(((u >> 16u) & 0xffu) << 24u) >> 24u),
        f32(bitcast<i32>((u >> 24u) << 24u) >> 24u),
    );
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u];
    let xr1 = jobs[jb + 3u];
    let xr2 = jobs[jb + 4u];
    let xr3 = jobs[jb + 5u];
    let tid = lid.x;
    let n_blk = params.n_in / 32u;
    let row_base = exp_id * params.exp_stride_bytes + o * n_blk * 34u;
    let xs4 = params.n_in / 4u;

    var acc = vec4<f32>(0.0);
    var blk = tid;
    while (blk < n_blk) {
        let b_off = row_base + blk * 34u;
        let d = load_f16_2b(b_off);
        let xi0 = blk * 8u;
        var bs = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let qv = unpack_i8_vec4(load_u32_2b(b_off + 2u + i * 4u));
            bs.x = bs.x + dot(qv, x4[xr0 * xs4 + xi0 + i]);
            if (nr > 1u) { bs.y = bs.y + dot(qv, x4[xr1 * xs4 + xi0 + i]); }
            if (nr > 2u) { bs.z = bs.z + dot(qv, x4[xr2 * xs4 + xi0 + i]); }
            if (nr > 3u) { bs.w = bs.w + dot(qv, x4[xr3 * xs4 + xi0 + i]); }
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `F16`.
pub const MUL_MAT_ID_F16_WGSL: &str = r#"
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
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u] * params.n_in;
    let xr1 = jobs[jb + 3u] * params.n_in;
    let xr2 = jobs[jb + 4u] * params.n_in;
    let xr3 = jobs[jb + 5u] * params.n_in;
    let tid = lid.x;
    let exp_h = exp_id * (params.exp_stride_bytes >> 1u);
    let row_h = exp_h + o * params.n_in;

    var acc = vec4<f32>(0.0);
    var k: u32 = tid * 2u;
    while (k + 1u < params.n_in) {
        let h_idx = row_h + k;
        let pair = unpack2x16float(w_u32[h_idx >> 1u]);
        acc.x = acc.x + x[xr0 + k] * pair.x + x[xr0 + k + 1u] * pair.y;
        if (nr > 1u) { acc.y = acc.y + x[xr1 + k] * pair.x + x[xr1 + k + 1u] * pair.y; }
        if (nr > 2u) { acc.z = acc.z + x[xr2 + k] * pair.x + x[xr2 + k + 1u] * pair.y; }
        if (nr > 3u) { acc.w = acc.w + x[xr3 + k] * pair.x + x[xr3 + k + 1u] * pair.y; }
        k = k + 128u;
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `F32`.
pub const MUL_MAT_ID_F32_WGSL: &str = r#"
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
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u] * params.n_in;
    let xr1 = jobs[jb + 3u] * params.n_in;
    let xr2 = jobs[jb + 4u] * params.n_in;
    let xr3 = jobs[jb + 5u] * params.n_in;
    let tid = lid.x;
    let row_base = exp_id * (params.exp_stride_bytes >> 2u) + o * params.n_in;

    var acc = vec4<f32>(0.0);
    var k: u32 = tid;
    while (k < params.n_in) {
        let wv = w[row_base + k];
        acc.x = acc.x + x[xr0 + k] * wv;
        if (nr > 1u) { acc.y = acc.y + x[xr1 + k] * wv; }
        if (nr > 2u) { acc.z = acc.z + x[xr2 + k] * wv; }
        if (nr > 3u) { acc.w = acc.w + x[xr3 + k] * wv; }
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
        let r = smem[0];
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `MXFP4` (17-byte blocks -> 32 weights).
pub const MUL_MAT_ID_MXFP4_WGSL: &str = r#"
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
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

fn load_u8(byte_off: u32) -> u32 {
    let word = w_u32[byte_off >> 2u];
    return (word >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn fp4_val(nib: u32) -> f32 {
    switch (nib & 0x0fu) {
        case 0u:  { return 0.0; }
        case 1u:  { return 0.5; }
        case 2u:  { return 1.0; }
        case 3u:  { return 1.5; }
        case 4u:  { return 2.0; }
        case 5u:  { return 3.0; }
        case 6u:  { return 4.0; }
        case 7u:  { return 6.0; }
        case 8u:  { return -0.0; }
        case 9u:  { return -0.5; }
        case 10u: { return -1.0; }
        case 11u: { return -1.5; }
        case 12u: { return -2.0; }
        case 13u: { return -3.0; }
        case 14u: { return -4.0; }
        default:  { return -6.0; }
    }
}

fn e8m0_to_f32(e: u32) -> f32 {
    if (e == 0u) {
        return 0.0;
    }
    return bitcast<f32>(e << 23u);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u] * params.n_in;
    let xr1 = jobs[jb + 3u] * params.n_in;
    let xr2 = jobs[jb + 4u] * params.n_in;
    let xr3 = jobs[jb + 5u] * params.n_in;
    let tid = lid.x;
    let n_blk = params.n_in / 32u;
    let row_base = exp_id * params.exp_stride_bytes + o * n_blk * 17u;

    var acc = vec4<f32>(0.0);
    var blk = tid;
    while (blk < n_blk) {
        let b_off = row_base + blk * 17u;
        let sc = e8m0_to_f32(load_u8(b_off));
        let xb = blk * 32u;
        var bs = vec4<f32>(0.0);
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qb = load_u8(b_off + 1u + j);
            let w0 = fp4_val(qb & 0x0fu);
            let w1 = fp4_val(qb >> 4u);
            bs.x = bs.x + x[xr0 + xb + j] * w0 + x[xr0 + xb + 16u + j] * w1;
            if (nr > 1u) { bs.y = bs.y + x[xr1 + xb + j] * w0 + x[xr1 + xb + 16u + j] * w1; }
            if (nr > 2u) { bs.z = bs.z + x[xr2 + xb + j] * w0 + x[xr2 + xb + 16u + j] * w1; }
            if (nr > 3u) { bs.w = bs.w + x[xr3 + xb + j] * w0 + x[xr3 + xb + 16u + j] * w1; }
        }
        acc = acc + sc * bs;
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `Q4_0` (18-byte blocks -> 32 weights).
pub const MUL_MAT_ID_Q4_0_WGSL: &str = r#"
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
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

fn load_u8(byte_off: u32) -> u32 {
    let word = w_u32[byte_off >> 2u];
    return (word >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn load_f16_2b(byte_off: u32) -> f32 {
    let w = w_u32[byte_off >> 2u];
    let bits = select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(bits).x;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u] * params.n_in;
    let xr1 = jobs[jb + 3u] * params.n_in;
    let xr2 = jobs[jb + 4u] * params.n_in;
    let xr3 = jobs[jb + 5u] * params.n_in;
    let tid = lid.x;
    let n_blk = params.n_in / 32u;
    let row_base = exp_id * params.exp_stride_bytes + o * n_blk * 18u;

    var acc = vec4<f32>(0.0);
    var blk = tid;
    while (blk < n_blk) {
        let b_off = row_base + blk * 18u;
        let d = load_f16_2b(b_off);
        let xb = blk * 32u;
        var bs = vec4<f32>(0.0);
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qb = load_u8(b_off + 2u + j);
            let w0 = f32(i32(qb & 0x0fu) - 8);
            let w1 = f32(i32(qb >> 4u) - 8);
            bs.x = bs.x + x[xr0 + xb + j] * w0 + x[xr0 + xb + 16u + j] * w1;
            if (nr > 1u) { bs.y = bs.y + x[xr1 + xb + j] * w0 + x[xr1 + xb + 16u + j] * w1; }
            if (nr > 2u) { bs.z = bs.z + x[xr2 + xb + j] * w0 + x[xr2 + xb + 16u + j] * w1; }
            if (nr > 3u) { bs.w = bs.w + x[xr3 + xb + j] * w0 + x[xr3 + xb + 16u + j] * w1; }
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `Q2_0` (ggml type 42, 18-byte blocks -> 64 weights).
pub const MUL_MAT_ID_Q2_0_WGSL: &str = r#"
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
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u];
    let xr1 = jobs[jb + 3u];
    let xr2 = jobs[jb + 4u];
    let xr3 = jobs[jb + 5u];
    let tid = lid.x;
    let n_blk = params.n_in / 64u;
    let row_base = exp_id * params.exp_stride_bytes + o * n_blk * 18u;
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
                bs.x = bs.x + dot(qv, x4[xr0 * xs4 + xi]);
                if (nr > 1u) { bs.y = bs.y + dot(qv, x4[xr1 * xs4 + xi]); }
                if (nr > 2u) { bs.z = bs.z + dot(qv, x4[xr2 * xs4 + xi]); }
                if (nr > 3u) { bs.w = bs.w + dot(qv, x4[xr3 * xs4 + xi]); }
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Single-dispatch grouped `MUL_MAT_ID` for `BF16` (two bf16 per `u32` word).
pub const MUL_MAT_ID_BF16_WGSL: &str = r#"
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
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u] * params.n_in;
    let xr1 = jobs[jb + 3u] * params.n_in;
    let xr2 = jobs[jb + 4u] * params.n_in;
    let xr3 = jobs[jb + 5u] * params.n_in;
    let tid = lid.x;
    let exp_h = exp_id * (params.exp_stride_bytes >> 1u);
    let row_h = exp_h + o * params.n_in;

    var acc = vec4<f32>(0.0);
    var k: u32 = tid * 2u;
    while (k + 1u < params.n_in) {
        let h_idx = row_h + k;
        let word = w_u32[h_idx >> 1u];
        let w0 = bitcast<f32>(word << 16u);
        let w1 = bitcast<f32>(word & 0xffff0000u);
        acc.x = acc.x + x[xr0 + k] * w0 + x[xr0 + k + 1u] * w1;
        if (nr > 1u) { acc.y = acc.y + x[xr1 + k] * w0 + x[xr1 + k + 1u] * w1; }
        if (nr > 2u) { acc.z = acc.z + x[xr2 + k] * w0 + x[xr2 + k + 1u] * w1; }
        if (nr > 3u) { acc.w = acc.w + x[xr3 + k] * w0 + x[xr3 + k + 1u] * w1; }
        k = k + 128u;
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

/// Build WGSL source for single-dispatch grouped `MUL_MAT_ID` on `IQ2_XXS`.
pub fn mul_mat_id_iq2_xxs_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq2Xxs, true)
}

/// Build WGSL source for single-dispatch grouped `MUL_MAT_ID` on `IQ2_XS`.
pub fn mul_mat_id_iq2_xs_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq2Xs, true)
}

/// Build WGSL source for single-dispatch grouped `MUL_MAT_ID` on `IQ2_S`.
pub fn mul_mat_id_iq2_s_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq2S, true)
}

/// Build WGSL source for single-dispatch grouped `MUL_MAT_ID` on `IQ3_XXS`.
pub fn mul_mat_id_iq3_xxs_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq3Xxs, true)
}

/// Build WGSL source for single-dispatch grouped `MUL_MAT_ID` on `IQ1_S`.
pub fn mul_mat_id_iq1_s_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq1S, true)
}

/// Build WGSL source for single-dispatch grouped `MUL_MAT_ID` on `IQ1_M`.
pub fn mul_mat_id_iq1_m_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq1M, true)
}

/// Build WGSL source for single-dispatch grouped `MUL_MAT_ID` on `IQ4_NL`.
pub fn mul_mat_id_iq4_nl_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq4Nl, true)
}

/// Build WGSL source for single-dispatch grouped `MUL_MAT_ID` on `IQ4_XS`.
pub fn mul_mat_id_iq4_xs_wgsl() -> String {
    iq_kernel_wgsl(IqKind::Iq4Xs, true)
}

/// Build WGSL source for single-dispatch grouped `MUL_MAT_ID` on `IQ3_S`.
pub fn mul_mat_id_iq3_s_wgsl() -> String {
    let mut grid = String::with_capacity(6200);
    grid.push_str("var<private> iq3s_grid: array<u32, 512> = array<u32, 512>(\n");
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
    n_groups: u32,
    out_tile_x: u32,
    exp_stride_bytes: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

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
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {{
        return;
    }}
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u];
    let xr1 = jobs[jb + 3u];
    let xr2 = jobs[jb + 4u];
    let xr3 = jobs[jb + 5u];
    let tid = lid.x;
    let n_sb = params.n_in / 256u;
    let row_base = exp_id * params.exp_stride_bytes + o * n_sb * 110u;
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
            bs.x = bs.x + dot(qv0, x4[xr0 * xs4 + xi]) + dot(qv1, x4[xr0 * xs4 + xi + 1u]);
            if (nr > 1u) {{ bs.y = bs.y + dot(qv0, x4[xr1 * xs4 + xi]) + dot(qv1, x4[xr1 * xs4 + xi + 1u]); }}
            if (nr > 2u) {{ bs.z = bs.z + dot(qv0, x4[xr2 * xs4 + xi]) + dot(qv1, x4[xr2 * xs4 + xi + 1u]); }}
            if (nr > 3u) {{ bs.w = bs.w + dot(qv0, x4[xr3 * xs4 + xi]) + dot(qv1, x4[xr3 * xs4 + xi + 1u]); }}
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
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) {{ out[jobs[jb + 7u] * params.n_out + o] = r.y; }}
        if (nr > 2u) {{ out[jobs[jb + 8u] * params.n_out + o] = r.z; }}
        if (nr > 3u) {{ out[jobs[jb + 9u] * params.n_out + o] = r.w; }}
    }}
}}
"#
    )
}

/// Decode-specialized NVFP4 `MUL_MAT_ID` (one activation row per job, subgroup reduction; `n_in % 64 == 0`).
///
/// The generic grouped kernel is ALU bound on the A5000 (a branchy select-LUT per nibble and four activation
/// rows of accumulators: ~90 us for 24 MB where the bandwidth floor is ~31 us). Here an E2M1 nibble is turned
/// into a float by bit placement alone: `(n & 7) << 9 | (n & 8) << 12` is exactly the fp16 pattern of the code
/// point times `2^-14` (the e=0 denormal case lands on the fp16 denormal `0.5 * 2^-14`), so one
/// `unpack2x16float` converts two nibbles and the constant `2^15` (code points are doubled integers) is folded
/// into the sub-block scale. Two output rows per subgroup share the activation loads; the weights stream
/// through plain 32-bit loads that are contiguous across the lanes.
pub(crate) fn nvfp4_decode_mul_mat_id_wgsl() -> String {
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

fn e2m1x4(w: u32) -> vec4<f32> {
    let ta = w & 0x000f000fu;
    let tb = (w >> 8u) & 0x000f000fu;
    let ha = ((ta & 0x00070007u) << 9u) | ((ta & 0x00080008u) << 12u);
    let hb = ((tb & 0x00070007u) << 9u) | ((tb & 0x00080008u) << 12u);
    let a = unpack2x16float(ha);
    let b = unpack2x16float(hb);
    return vec4<f32>(a.x, b.x, a.y, b.y);
}

fn ue4m3_half(x: u32) -> f32 {
    let e = (x >> 3u) & 0xfu;
    let man = x & 7u;
    let normal = bitcast<f32>(((e + 120u) << 23u) | (man << 20u)) * 0.5;
    let sub = f32(man) * (0.5 / 512.0);
    let v = select(normal, sub, e == 0u);
    return select(v, 0.0, x == 0u || x == 0x7fu);
}

fn item(bw: u32, j: u32, xb: u32) -> f32 {
    let d = ue4m3_half((w_u32[bw] >> (j * 8u)) & 0xffu) * 32768.0;
    let q0 = w_u32[bw + 1u + j * 2u];
    let q1 = w_u32[bw + 2u + j * 2u];
    let s = dot(e2m1x4(q0), x4[xb]) + dot(e2m1x4(q1), x4[xb + 1u])
        + dot(e2m1x4(q0 >> 4u), x4[xb + 2u]) + dot(e2m1x4(q1 >> 4u), x4[xb + 3u]);
    return d * s;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let o_lin = (wg.y * params.out_tile_x + wg.x) * 4u;
    let g = wg.z;
    if (o_lin >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_off = jobs[jb] * params.exp_stride_bytes;
    let xo = jobs[jb + 2u] * (params.n_in / 4u);
    let ob = jobs[jb + 6u] * params.n_out;
    let n_blk = params.n_in / 64u;
    let esc = bitcast<f32>(w_u32[(exp_off + params.n_out * n_blk * 36u) >> 2u]);
    let lanes = min(sg_size, 64u);
    let sgi = lidx / lanes;
    let nsg = 64u / lanes;
    let total = n_blk * 4u;
    for (var pr = sgi; pr < 2u; pr = pr + nsg) {
        let o = o_lin + pr * 2u;
        if (o < params.n_out) {
            let o1 = min(o + 1u, params.n_out - 1u);
            let r0 = (exp_off + o * n_blk * 36u) >> 2u;
            let r1 = (exp_off + o1 * n_blk * 36u) >> 2u;
            var a0: f32 = 0.0;
            var a1: f32 = 0.0;
            for (var it = lane; it < total; it = it + lanes) {
                let sb = it >> 2u;
                let j = it & 3u;
                let xb = xo + sb * 16u + j * 4u;
                a0 = a0 + item(r0 + sb * 9u, j, xb);
                a1 = a1 + item(r1 + sb * 9u, j, xb);
            }
            let s0 = subgroupAdd(a0);
            let s1 = subgroupAdd(a1);
            if (lane == 0u) {
                out[ob + o] = s0 * esc;
                if (o + 1u < params.n_out) {
                    out[ob + o + 1u] = s1 * esc;
                }
            }
        }
    }
}
"#
    .to_string()
}

/// Byte stride between consecutive experts of a bank: the experts' rows padded to 4 bytes, and for
/// `NVFP4` plus a 4-byte tail holding the expert's F32 `.scale` multiplier (read by the grouped kernel,
/// 1.0 when the GGUF has no `.scale` tensor).
pub(crate) fn moe_expert_stride(ty: GgmlType, exp_bytes: usize) -> usize {
    let tail = if ty == GgmlType::NVFP4 { 4 } else { 0 };
    (exp_bytes + tail).div_ceil(4) * 4
}

/// True when `ty` has a single-dispatch grouped `MUL_MAT_ID` WGSL kernel.
pub fn has_wgsl_mul_mat_id(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Q2_0
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::IQ3S
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ1S
            | GgmlType::IQ1M
            | GgmlType::IQ4NL
            | GgmlType::IQ4XS
            | GgmlType::BF16
            | GgmlType::MXFP4
            | GgmlType::NVFP4
            | GgmlType::Q8K
            | GgmlType::TQ1_0
            | GgmlType::TQ2_0
            | GgmlType::Q1_0
            | GgmlType::FP8E4M3
    )
}

/// Group `(expert_id, x_row, out_slot)` assignments by `expert_id` into chunks of up to 4 rows
/// sharing the same expert weight load, formatted for `MUL_MAT_ID_*_WGSL` (`MOE_JOB_STRIDE` u32s/group).
pub fn pack_grouped_moe_jobs(assignments: &[(usize, usize, usize)]) -> (Vec<u32>, usize) {
    let mut by_exp: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = std::collections::BTreeMap::new();
    for &(exp_id, x_row, out_slot) in assignments {
        by_exp.entry(exp_id).or_default().push((x_row, out_slot));
    }
    let mut jobs = Vec::new();
    let mut n_groups = 0usize;
    for (exp_id, items) in by_exp {
        for chunk in items.chunks(4) {
            let mut rec = [0u32; MOE_JOB_STRIDE];
            rec[0] = exp_id as u32;
            rec[1] = chunk.len() as u32;
            for (i, &(xr, os)) in chunk.iter().enumerate() {
                rec[2 + i] = xr as u32;
                rec[6 + i] = os as u32;
            }
            jobs.extend_from_slice(&rec);
            n_groups += 1;
        }
    }
    (jobs, n_groups)
}

/// Subgroup grouped `MUL_MAT_ID` pipelines (see [`crate::kquant_shaders`] and `iq_kernel_sg_wgsl`).
pub(crate) struct SubgroupMulMatId {
    pub(crate) q2_0: wgpu::ComputePipeline,
    pub(crate) q4_0: wgpu::ComputePipeline,
    pub(crate) q4_1: wgpu::ComputePipeline,
    pub(crate) q5_0: wgpu::ComputePipeline,
    pub(crate) q5_1: wgpu::ComputePipeline,
    pub(crate) mxfp4: wgpu::ComputePipeline,
    pub(crate) q2_k: wgpu::ComputePipeline,
    pub(crate) q3_k: wgpu::ComputePipeline,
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

/// Compiled `wgpu` compute pipelines for grouped single-dispatch MoE execution.
pub(crate) struct MoePipelines {
    pub(crate) route: wgpu::ComputePipeline,
    pub(crate) pack_jobs: wgpu::ComputePipeline,
    pub(crate) combine: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q4_k: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q5_k: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q6_k: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q8_0: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_f16: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_f32: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_mxfp4: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q2_0: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q4_0: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q4_1: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q5_0: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q5_1: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_iq3_s: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_iq2_xxs: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_iq2_xs: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_iq2_s: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_iq3_xxs: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_iq1_s: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_iq1_m: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_iq4_nl: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_iq4_xs: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_bf16: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q2_k: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_q3_k: wgpu::ComputePipeline,
    pub(crate) mul_mat_id_nvfp4: wgpu::ComputePipeline,
    /// Decode (one row per job) NVFP4 kernel, subgroup devices only.
    pub(crate) nvfp4_decode: Option<wgpu::ComputePipeline>,
    /// Subgroup-reduction variants (device opened with `Features::SUBGROUP`), preferred when present.
    pub(crate) sg: Option<SubgroupMulMatId>,
    /// Grouped kernels for [`crate::shaders::XQ_TYPES`] (subgroup flavour iff `sg` is `Some`).
    pub(crate) xq: Vec<(GgmlType, wgpu::ComputePipeline)>,
    /// `(uniform, ro, rw)` layout for `pack_jobs`.
    pub(crate) layout_ro_rw: wgpu::BindGroupLayout,
    /// Expert sort + tile table kernel of the tiled prefill GEMM (`(uniform, ro, rw, rw)` layout).
    pub(crate) tile_jobs: wgpu::ComputePipeline,
    pub(crate) layout_tile_jobs: wgpu::BindGroupLayout,
    /// Tiled expert GEMMs, compiled on first use: `[variant][TILED_TYPES slot]` (variant 0: small `BM` for few slots
    /// per expert, variant 1: large `BM` for long prompts).
    tiled: [Vec<std::sync::OnceLock<wgpu::ComputePipeline>>; 2],
    tile_cfgs: [crate::tile_gemm::TileCfg; 2],
    device: wgpu::Device,
    layout_ro3_rw: wgpu::BindGroupLayout,
}

/// Quant types the tiled expert GEMM is generated for (order = slot in `MoePipelines::tiled`).
pub(crate) const TILED_TYPES: [GgmlType; 22] = [
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Q8_0,
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::NVFP4,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::F32,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::MXFP4,
    GgmlType::IQ4NL,
    GgmlType::IQ4XS,
    GgmlType::IQ2XXS,
    GgmlType::IQ2XS,
    GgmlType::IQ2S,
    GgmlType::IQ3XXS,
    GgmlType::IQ3S,
];

impl MoePipelines {
    pub(crate) fn compile(
        device: &wgpu::Device,
        layout_ro_ro_rw: &wgpu::BindGroupLayout,
        layout_ro3_rw: &wgpu::BindGroupLayout,
        use_subgroups: bool,
    ) -> Self {
        use crate::kquant_shaders::{matvec_wgsl, Layout, QKind, Reduce};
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
        let layout_ro_rw = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tllm-moe-ro-rw"),
            entries: &[uni(0), sto(1, true), sto(2, false)],
        });
        let layout_tile_jobs = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tllm-moe-tile-jobs"),
            entries: &[uni(0), sto(1, true), sto(2, false), sto(3, false)],
        });
        let make = |label: &str, wgsl: &str, layout: &wgpu::BindGroupLayout| {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(crate::wview::patch_weight_wgsl(label, wgsl).into_owned().into()),
                },
            );
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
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
        Self {
            route: make("moe_route", MOE_ROUTE_PAR_WGSL, layout_ro_ro_rw),
            pack_jobs: make("moe_pack_jobs", MOE_PACK_JOBS_WGSL, &layout_ro_rw),
            combine: make("moe_combine", MOE_COMBINE_WGSL, layout_ro_ro_rw),
            mul_mat_id_q4_k: make("mul_mat_id_q4_k", MUL_MAT_ID_Q4_K_WGSL, layout_ro3_rw),
            mul_mat_id_q5_k: make("mul_mat_id_q5_k", MUL_MAT_ID_Q5_K_WGSL, layout_ro3_rw),
            mul_mat_id_q6_k: make("mul_mat_id_q6_k", MUL_MAT_ID_Q6_K_WGSL, layout_ro3_rw),
            mul_mat_id_q8_0: make("mul_mat_id_q8_0", MUL_MAT_ID_Q8_0_WGSL, layout_ro3_rw),
            mul_mat_id_f16: make("mul_mat_id_f16", MUL_MAT_ID_F16_WGSL, layout_ro3_rw),
            mul_mat_id_f32: make("mul_mat_id_f32", MUL_MAT_ID_F32_WGSL, layout_ro3_rw),
            mul_mat_id_mxfp4: make("mul_mat_id_mxfp4", MUL_MAT_ID_MXFP4_WGSL, layout_ro3_rw),
            mul_mat_id_q2_0: make("mul_mat_id_q2_0", MUL_MAT_ID_Q2_0_WGSL, layout_ro3_rw),
            mul_mat_id_q4_0: make("mul_mat_id_q4_0", MUL_MAT_ID_Q4_0_WGSL, layout_ro3_rw),
            mul_mat_id_q4_1: make("mul_mat_id_q4_1", &crate::moe_legacy_shaders::mul_mat_id_q4_1_wgsl(), layout_ro3_rw),
            mul_mat_id_q5_0: make("mul_mat_id_q5_0", &crate::moe_legacy_shaders::mul_mat_id_q5_0_wgsl(), layout_ro3_rw),
            mul_mat_id_q5_1: make("mul_mat_id_q5_1", &crate::moe_legacy_shaders::mul_mat_id_q5_1_wgsl(), layout_ro3_rw),
            mul_mat_id_iq3_s: make("mul_mat_id_iq3_s", &mul_mat_id_iq3_s_wgsl(), layout_ro3_rw),
            mul_mat_id_iq2_xxs: make("mul_mat_id_iq2_xxs", &mul_mat_id_iq2_xxs_wgsl(), layout_ro3_rw),
            mul_mat_id_iq2_xs: make("mul_mat_id_iq2_xs", &mul_mat_id_iq2_xs_wgsl(), layout_ro3_rw),
            mul_mat_id_iq2_s: make("mul_mat_id_iq2_s", &mul_mat_id_iq2_s_wgsl(), layout_ro3_rw),
            mul_mat_id_iq3_xxs: make("mul_mat_id_iq3_xxs", &mul_mat_id_iq3_xxs_wgsl(), layout_ro3_rw),
            mul_mat_id_iq1_s: make("mul_mat_id_iq1_s", &mul_mat_id_iq1_s_wgsl(), layout_ro3_rw),
            mul_mat_id_iq1_m: make("mul_mat_id_iq1_m", &mul_mat_id_iq1_m_wgsl(), layout_ro3_rw),
            mul_mat_id_iq4_nl: make("mul_mat_id_iq4_nl", &mul_mat_id_iq4_nl_wgsl(), layout_ro3_rw),
            mul_mat_id_iq4_xs: make("mul_mat_id_iq4_xs", &mul_mat_id_iq4_xs_wgsl(), layout_ro3_rw),
            mul_mat_id_bf16: make("mul_mat_id_bf16", MUL_MAT_ID_BF16_WGSL, layout_ro3_rw),
            mul_mat_id_q2_k: make(
                "mul_mat_id_q2_k",
                &matvec_wgsl(QKind::Q2K, Layout::Moe, Reduce::Tree),
                layout_ro3_rw,
            ),
            mul_mat_id_q3_k: make(
                "mul_mat_id_q3_k",
                &matvec_wgsl(QKind::Q3K, Layout::Moe, Reduce::Tree),
                layout_ro3_rw,
            ),
            mul_mat_id_nvfp4: make(
                "mul_mat_id_nvfp4",
                &matvec_wgsl(QKind::NVFP4, Layout::Moe, Reduce::Tree),
                layout_ro3_rw,
            ),
            xq: crate::shaders::XQ_TYPES
                .iter()
                .map(|&t| {
                    let k = QKind::from_ggml(t, 1 << 12).expect("XQ type has a generated kernel");
                    let red = if use_subgroups { Reduce::Subgroup } else { Reduce::Tree };
                    (t, make("mul_mat_id_xq", &matvec_wgsl(k, Layout::Moe, red), layout_ro3_rw))
                })
                .collect(),
            nvfp4_decode: use_subgroups
                .then(|| make("mul_mat_id_nvfp4_dec", &nvfp4_decode_mul_mat_id_wgsl(), layout_ro3_rw)),
            sg: use_subgroups.then(|| {
                let sg = |k| make("mul_mat_id_sg", &matvec_wgsl(k, Layout::Moe, Reduce::Subgroup), layout_ro3_rw);
                let iq_sg = |k| make("mul_mat_id_iq_sg", &crate::shaders::iq_kernel_sg_wgsl(k, true), layout_ro3_rw);
                SubgroupMulMatId {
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
            tile_jobs: make("moe_tile_jobs", crate::tile_gemm::MOE_TILE_JOBS_WGSL, &layout_tile_jobs),
            layout_tile_jobs,
            tiled: [0, 1].map(|_| TILED_TYPES.iter().map(|_| std::sync::OnceLock::new()).collect()),
            tile_cfgs: {
                let mut c = crate::tile_gemm::TileCfg::variants();
                if crate::device::coopmat_enabled(device) {
                    // The tensor-core kernel (variant 1) tiles by its own `BM x BN`.
                    let cc = crate::coop_gemm::CoopCfg::moe();
                    c[1] = crate::tile_gemm::TileCfg { bm: cc.bm, bn: cc.bn, tm: 8, tn: 4 };
                }
                c
            },
            device: device.clone(),
            layout_ro3_rw: layout_ro3_rw.clone(),
            layout_ro_rw,
        }
    }

    /// Tile variant for a batch of `n_slots` routed slots over `n_exp` experts: variant 1 (larger `BM`) once the
    /// average expert has enough slots to fill it (`TLLM_WGPU_MOE_TILE_V` forces one).
    pub(crate) fn tile_variant(&self, n_slots: usize, n_exp: usize) -> usize {
        static FORCE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        if let Some(v) = *FORCE.get_or_init(|| std::env::var("TLLM_WGPU_MOE_TILE_V").ok().and_then(|v| v.parse().ok()))
        {
            return v.min(1);
        }
        // The tensor-core kernel only exists for the 64-slot tile and wins even on half-empty tiles.
        usize::from(self.coop_moe() || n_slots >= 56 * n_exp.max(1))
    }

    /// True when the expert GEMMs run on tensor cores (device opened with cooperative matrices; `TLLM_WGPU_NO_COOP_MOE=1`
    /// keeps the FMA tiles for experts while dense GEMMs still use tensor cores).
    pub(crate) fn coop_moe(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*OFF.get_or_init(|| std::env::var_os("TLLM_WGPU_NO_COOP_MOE").is_some())
            && crate::device::coopmat_enabled(&self.device)
    }

    /// Tiled (expert-sorted, shared-memory GEMM) `mul_mat_id` pipeline for `ty` at width `n_in`, compiled on first
    /// use; `None` when the type has no tiled kernel or `TLLM_WGPU_NO_MOE_TILE` is set.
    pub(crate) fn tiled_pipeline(&self, ty: GgmlType, n_in: usize, variant: usize) -> Option<&wgpu::ComputePipeline> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("TLLM_WGPU_NO_MOE_TILE").is_some()) {
            return None;
        }
        if !crate::tile_gemm::has_tiled_moe(ty, n_in) {
            return None;
        }
        let idx = TILED_TYPES.iter().position(|t| *t == ty)?;
        Some(self.tiled[variant][idx].get_or_init(|| {
            let label = format!("mul_mat_id_tile_{ty:?}");
            let coop = (variant == 1 && self.coop_moe()).then(|| crate::coop_gemm::coop_moe_gemm_wgsl(ty)).flatten();
            let wgsl = coop.unwrap_or_else(|| {
                crate::tile_gemm::moe_tile_gemm_wgsl(ty, self.tile_cfgs[variant]).expect("tiled kernel")
            });
            let module = crate::device::create_module(
                &self.device,
                wgpu::ShaderModuleDescriptor {
                    label: Some(&label),
                    source: wgpu::ShaderSource::Wgsl(
                        crate::wview::patch_weight_wgsl(&label, &wgsl).into_owned().into(),
                    ),
                },
            );
            let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&label),
                bind_group_layouts: &[Some(&self.layout_ro3_rw)],
                immediate_size: 0,
            });
            self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        }))
    }

    /// Slots per tile of the tiled kernels of `variant`.
    pub(crate) fn tile_bm(&self, variant: usize) -> u32 {
        self.tile_cfgs[variant].bm
    }

    /// `(gx, gy)` output-tile grid (`BN` outputs per workgroup) of the tiled kernels of `variant`.
    pub(crate) fn tile_groups(&self, n_out: usize, max_wg: u32, variant: usize) -> (u32, u32) {
        crate::shaders::tiled_workgroups(self.tile_cfgs[variant].out_tiles(n_out), max_wg)
    }

    /// `(gx, gy)` workgroup grid covering `n_out` output rows for [`Self::mul_mat_id_pipeline_for`]
    /// (subgroup kernels cover [`crate::kquant_shaders::SG_OUT_PER_WG`] rows per workgroup).
    pub(crate) fn mul_mat_id_groups_for(&self, ty: GgmlType, n_out: usize, n_in: usize, max_wg: u32) -> (u32, u32) {
        let per_wg = if self.sg_pipeline_for(ty, n_in).is_some() { crate::kquant_shaders::SG_OUT_PER_WG } else { 1 };
        crate::shaders::tiled_workgroups((n_out as u32).div_ceil(per_wg), max_wg)
    }

    fn sg_pipeline(&self, ty: GgmlType) -> Option<&wgpu::ComputePipeline> {
        let sg = self.sg.as_ref()?;
        match ty {
            GgmlType::Q2_0 => Some(&sg.q2_0),
            GgmlType::Q4_0 => Some(&sg.q4_0),
            GgmlType::Q4_1 => Some(&sg.q4_1),
            GgmlType::Q5_0 => Some(&sg.q5_0),
            GgmlType::Q5_1 => Some(&sg.q5_1),
            GgmlType::MXFP4 => Some(&sg.mxfp4),
            GgmlType::Q2K => Some(&sg.q2_k),
            GgmlType::Q3K => Some(&sg.q3_k),
            GgmlType::Q4K => Some(&sg.q4_k),
            GgmlType::Q5K => Some(&sg.q5_k),
            GgmlType::Q6K => Some(&sg.q6_k),
            GgmlType::Q8_0 => Some(&sg.q8_0),
            GgmlType::IQ3S => Some(&sg.iq3_s),
            GgmlType::IQ2XXS => Some(&sg.iq2_xxs),
            GgmlType::IQ2XS => Some(&sg.iq2_xs),
            GgmlType::IQ2S => Some(&sg.iq2_s),
            GgmlType::IQ3XXS => Some(&sg.iq3_xxs),
            GgmlType::IQ1S => Some(&sg.iq1_s),
            GgmlType::IQ1M => Some(&sg.iq1_m),
            GgmlType::IQ4NL => Some(&sg.iq4_nl),
            GgmlType::IQ4XS => Some(&sg.iq4_xs),
            GgmlType::NVFP4 => Some(&sg.nvfp4),
            _ => self.xq_pipeline(ty),
        }
    }

    /// Generated grouped kernel (active reduction flavour) for the extra types in
    /// [`crate::shaders::XQ_TYPES`].
    fn xq_pipeline(&self, ty: GgmlType) -> Option<&wgpu::ComputePipeline> {
        self.xq.iter().find(|(t, _)| *t == ty).map(|(_, p)| p)
    }

    fn sg_pipeline_for(&self, ty: GgmlType, n_in: usize) -> Option<&wgpu::ComputePipeline> {
        if let Some(sg) = self.sg.as_ref() {
            if n_in.is_multiple_of(32) {
                match ty {
                    GgmlType::BF16 => return Some(&sg.bf16),
                    GgmlType::F16 => return Some(&sg.f16),
                    GgmlType::F32 => return Some(&sg.f32),
                    _ => {}
                }
            }
        }
        self.sg_pipeline(ty)
    }

    /// Faster single-row-per-job kernel for decode (`None` when the type has none or the shape does not fit);
    /// same workgroup grid as [`Self::mul_mat_id_groups_for`].
    pub(crate) fn mul_mat_id_decode_pipeline(&self, ty: GgmlType, n_in: usize) -> Option<&wgpu::ComputePipeline> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var_os("TLLM_WGPU_NO_NVFP4_DECODE").is_some());
        if ty == GgmlType::NVFP4 && n_in.is_multiple_of(64) && !off {
            return self.nvfp4_decode.as_ref();
        }
        None
    }

    pub(crate) fn mul_mat_id_pipeline_for(&self, ty: GgmlType, n_in: usize) -> Option<&wgpu::ComputePipeline> {
        if let Some(p) = self.sg_pipeline_for(ty, n_in) {
            return Some(p);
        }
        self.mul_mat_id_pipeline(ty)
    }

    pub(crate) fn mul_mat_id_pipeline(&self, ty: GgmlType) -> Option<&wgpu::ComputePipeline> {
        if let Some(p) = self.sg_pipeline(ty) {
            return Some(p);
        }
        match ty {
            GgmlType::Q2K => Some(&self.mul_mat_id_q2_k),
            GgmlType::Q3K => Some(&self.mul_mat_id_q3_k),
            GgmlType::NVFP4 => Some(&self.mul_mat_id_nvfp4),
            GgmlType::Q4K => Some(&self.mul_mat_id_q4_k),
            GgmlType::Q5K => Some(&self.mul_mat_id_q5_k),
            GgmlType::Q6K => Some(&self.mul_mat_id_q6_k),
            GgmlType::Q8_0 => Some(&self.mul_mat_id_q8_0),
            GgmlType::F16 => Some(&self.mul_mat_id_f16),
            GgmlType::F32 => Some(&self.mul_mat_id_f32),
            GgmlType::MXFP4 => Some(&self.mul_mat_id_mxfp4),
            GgmlType::Q2_0 => Some(&self.mul_mat_id_q2_0),
            GgmlType::Q4_0 => Some(&self.mul_mat_id_q4_0),
            GgmlType::Q4_1 => Some(&self.mul_mat_id_q4_1),
            GgmlType::Q5_0 => Some(&self.mul_mat_id_q5_0),
            GgmlType::Q5_1 => Some(&self.mul_mat_id_q5_1),
            GgmlType::IQ3S => Some(&self.mul_mat_id_iq3_s),
            GgmlType::IQ2XXS => Some(&self.mul_mat_id_iq2_xxs),
            GgmlType::IQ2XS => Some(&self.mul_mat_id_iq2_xs),
            GgmlType::IQ2S => Some(&self.mul_mat_id_iq2_s),
            GgmlType::IQ3XXS => Some(&self.mul_mat_id_iq3_xxs),
            GgmlType::IQ1S => Some(&self.mul_mat_id_iq1_s),
            GgmlType::IQ1M => Some(&self.mul_mat_id_iq1_m),
            GgmlType::IQ4NL => Some(&self.mul_mat_id_iq4_nl),
            GgmlType::IQ4XS => Some(&self.mul_mat_id_iq4_xs),
            GgmlType::BF16 => Some(&self.mul_mat_id_bf16),
            _ => self.xq_pipeline(ty),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_wgsl_shaders_parse_and_validate_with_naga() {
        let shaders = [
            ("MOE_ROUTE_WGSL", MOE_ROUTE_WGSL),
            ("MOE_ROUTE_PAR_WGSL", MOE_ROUTE_PAR_WGSL),
            ("MOE_PACK_JOBS_WGSL", MOE_PACK_JOBS_WGSL),
            ("MOE_COMBINE_WGSL", MOE_COMBINE_WGSL),
            ("MUL_MAT_ID_Q4_K_WGSL", MUL_MAT_ID_Q4_K_WGSL),
            ("MUL_MAT_ID_Q5_K_WGSL", MUL_MAT_ID_Q5_K_WGSL),
            ("MUL_MAT_ID_Q6_K_WGSL", MUL_MAT_ID_Q6_K_WGSL),
            ("MUL_MAT_ID_Q8_0_WGSL", MUL_MAT_ID_Q8_0_WGSL),
            ("MUL_MAT_ID_F16_WGSL", MUL_MAT_ID_F16_WGSL),
            ("MUL_MAT_ID_F32_WGSL", MUL_MAT_ID_F32_WGSL),
            ("MUL_MAT_ID_MXFP4_WGSL", MUL_MAT_ID_MXFP4_WGSL),
            ("MUL_MAT_ID_Q2_0_WGSL", MUL_MAT_ID_Q2_0_WGSL),
            ("MUL_MAT_ID_Q4_0_WGSL", MUL_MAT_ID_Q4_0_WGSL),
        ];
        for (name, src) in shaders {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}:\n{e:#?}"));
        }
        let mut generated = vec![
            ("MUL_MAT_ID_IQ3_S".to_string(), mul_mat_id_iq3_s_wgsl()),
            ("MUL_MAT_ID_BF16".to_string(), MUL_MAT_ID_BF16_WGSL.to_string()),
        ];
        for kind in crate::shaders::ALL_IQ_KINDS {
            generated.push((format!("MUL_MAT_ID_{kind:?}"), iq_kernel_wgsl(kind, true)));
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

    #[test]
    fn pack_grouped_moe_jobs_groups_by_expert_up_to_4() {
        // 6 tokens routed to expert 2, 1 token routed to expert 5 -> 3 groups (4 + 2 for exp 2, 1 for exp 5).
        let assigns = vec![(5, 0, 0), (2, 0, 1), (2, 1, 2), (2, 2, 3), (2, 3, 4), (2, 4, 5), (2, 5, 6)];
        let (jobs, ng) = pack_grouped_moe_jobs(&assigns);
        assert_eq!(ng, 3);
        assert_eq!(jobs.len(), 3 * MOE_JOB_STRIDE);
        // Expert 2 first chunk: 4 items
        assert_eq!(jobs[0], 2);
        assert_eq!(jobs[1], 4);
        assert_eq!(&jobs[2..6], &[0, 1, 2, 3]);
        assert_eq!(&jobs[6..10], &[1, 2, 3, 4]);
        // Expert 2 second chunk: 2 items
        assert_eq!(jobs[10], 2);
        assert_eq!(jobs[11], 2);
        assert_eq!(&jobs[12..14], &[4, 5]);
        assert_eq!(&jobs[16..18], &[5, 6]);
        // Expert 5: 1 item
        assert_eq!(jobs[20], 5);
        assert_eq!(jobs[21], 1);
        assert_eq!(jobs[22], 0);
        assert_eq!(jobs[26], 0);
    }
}

#[cfg(test)]
mod iq_moe_gpu_tests {
    use super::*;
    use crate::shaders::iq_test_util::*;
    use crate::shaders::WgpuComputePipelines;
    use wgpu::util::DeviceExt;

    /// Run the grouped `MUL_MAT_ID` kernel for `ty` over a 2-expert bank and compare every output
    /// slot against CPU `dequant_gguf_row` + dot of the routed expert.
    fn run_case(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipes: &WgpuComputePipelines,
        ty: GgmlType,
        assigns: &[(usize, usize, usize)],
        n_x_rows: usize,
        seed: &mut u64,
    ) -> f32 {
        run_case_dims(device, queue, pipes, ty, assigns, n_x_rows, seed, 512)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_case_dims(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipes: &WgpuComputePipelines,
        ty: GgmlType,
        assigns: &[(usize, usize, usize)],
        n_x_rows: usize,
        seed: &mut u64,
        n_in: usize,
    ) -> f32 {
        run_case_full(device, queue, pipes, ty, assigns, n_x_rows, seed, n_in, false)
    }

    /// `decode`: one job per assignment (`nr == 1`) through the decode-specialized pipeline.
    #[allow(clippy::too_many_arguments)]
    fn run_case_full(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipes: &WgpuComputePipelines,
        ty: GgmlType,
        assigns: &[(usize, usize, usize)],
        n_x_rows: usize,
        seed: &mut u64,
        n_in: usize,
        decode: bool,
    ) -> f32 {
        let n_out = 9usize;
        let row_bytes = ty.bytes_for(n_in as u64);
        let exp_bytes = row_bytes * n_out;
        let exp_stride = moe_expert_stride(ty, exp_bytes); // same layout as `upload_expert_bank`
        let ex_scale = |e: usize| if ty == GgmlType::NVFP4 { 0.5 + 1.25 * e as f32 } else { 1.0 };
        let mut experts = Vec::new();
        let mut bank = vec![0u8; 2 * exp_stride];
        for e in 0..2 {
            let mut w = Vec::new();
            for _ in 0..n_out {
                w.extend_from_slice(&random_blocks(ty, n_in, seed));
            }
            bank[e * exp_stride..e * exp_stride + exp_bytes].copy_from_slice(&w);
            if ty == GgmlType::NVFP4 {
                bank[e * exp_stride + exp_bytes..e * exp_stride + exp_bytes + 4]
                    .copy_from_slice(&ex_scale(e).to_le_bytes());
            }
            experts.push(w);
        }
        let w_buf = crate::shaders::iq_test_util::upload_at_offset(device, "iq_moe_bank", &bank, 352);
        let x: Vec<f32> = (0..n_x_rows * n_in).map(|_| rnd(seed) * 2.0).collect();
        let n_slots = assigns.iter().map(|a| a.2).max().unwrap() + 1;

        let (jobs, n_groups) = if decode {
            let mut j = Vec::new();
            for &(e, xr, slot) in assigns {
                j.extend_from_slice(&[e as u32, 1, xr as u32, 0, 0, 0, slot as u32, 0, 0, 0]);
            }
            (j, assigns.len())
        } else {
            pack_grouped_moe_jobs(assigns)
        };
        let pipe = if decode {
            pipes.moe.mul_mat_id_decode_pipeline(ty, n_in).expect("decode pipeline")
        } else {
            pipes.moe.mul_mat_id_pipeline_for(ty, n_in).expect("mul_mat_id pipeline")
        };
        let (gx, gy) = pipes.moe.mul_mat_id_groups_for(ty, n_out, n_in, pipes.max_workgroups_per_dim);
        let prm = MulMatIdParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_groups: n_groups as u32,
            out_tile_x: gx,
            exp_stride_bytes: exp_stride as u32,
            w_off: w_buf.w_off(),
            _p2: 0,
            _p3: 0,
        };
        let mk = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let p_buf = mk("p", bytemuck::bytes_of(&prm), wgpu::BufferUsages::UNIFORM);
        let x_buf = mk("x", bytemuck::cast_slice(&x), wgpu::BufferUsages::STORAGE);
        let j_buf = mk("j", bytemuck::cast_slice(&jobs), wgpu::BufferUsages::STORAGE);
        let out_bytes = (n_slots * n_out * 4) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stg = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipes.layout_ro3_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: j_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, n_groups as u32);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stg, 0, out_bytes);
        queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        stg.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let gpu: Vec<f32> = bytemuck::cast_slice(&stg.slice(..).get_mapped_range()).to_vec();
        stg.unmap();

        let mut max_rel = 0.0f32;
        let mut deq = vec![0.0f32; n_in];
        for &(e, xr, slot) in assigns {
            let xrow = &x[xr * n_in..(xr + 1) * n_in];
            for o in 0..n_out {
                tllm_core::ops::dequant_gguf_row(ty, &experts[e][o * row_bytes..(o + 1) * row_bytes], &mut deq)
                    .unwrap();
                let cpu: f32 = deq.iter().zip(xrow).map(|(a, b)| a * b).sum::<f32>() * ex_scale(e);
                let scale: f32 = deq.iter().zip(xrow).map(|(a, b)| (a * b).abs()).sum::<f32>() * ex_scale(e).abs();
                let g = gpu[slot * n_out + o];
                let err = rel_err(g, cpu, scale);
                max_rel = max_rel.max(err);
                assert!(err <= 1e-3, "{ty:?} exp={e} xr={xr} slot={slot} o={o}: gpu={g} cpu={cpu} rel={err}");
                assert!(scale > 0.0);
            }
        }
        max_rel
    }

    /// Grouped `MUL_MAT_ID` for every i-quant/BF16 type: 1 job row, 3 job rows, and a mixed grouped
    /// case (2 experts, 7 assignments -> groups of 4+1 and 2).
    #[test]
    fn iq_mul_mat_id_matches_cpu_dequant_dot() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pipes = WgpuComputePipelines::compile(&device);
        let mut seed = 0xfeed_f00du64;
        for ty in NEW_MOE_TYPES {
            assert!(has_wgsl_mul_mat_id(ty), "{ty:?}");
            let one = run_case(&device, &queue, &pipes, ty, &[(1, 0, 0)], 1, &mut seed);
            let three = run_case(&device, &queue, &pipes, ty, &[(0, 0, 0), (0, 1, 1), (0, 2, 2)], 3, &mut seed);
            let mixed = [(0, 0, 0), (1, 1, 1), (0, 2, 2), (0, 3, 3), (1, 4, 4), (0, 5, 5), (0, 6, 6)];
            let grouped = run_case(&device, &queue, &pipes, ty, &mixed, 7, &mut seed);
            eprintln!("iq mul_mat_id {ty:?}: max rel err n1={one:e} n3={three:e} grouped={grouped:e}");
        }
    }

    /// Cascade-3 routed / shared expert widths (2688, 1856, 3712: not multiples of 256) in the 32-wide
    /// fallback types llama.cpp picks for them in Q3_K / IQ2_XXS / IQ3_S / Q4_K..Q6_K files.
    #[test]
    fn fallback_quant_mul_mat_id_matches_cpu_at_nemotron_widths() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let has_sg = device.features().contains(wgpu::Features::SUBGROUP);
        let mut seed = 0x5eed_0c45u64;
        for use_sg in [false, true] {
            if use_sg && !has_sg {
                continue;
            }
            let pipes = WgpuComputePipelines::compile_with(&device, use_sg);
            for ty in [GgmlType::IQ4NL, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_1]
            {
                for n_in in [2688usize, 1856, 3712] {
                    let mixed = [(0, 0, 0), (1, 1, 1), (0, 2, 2), (0, 3, 3), (1, 4, 4), (0, 5, 5), (0, 6, 6)];
                    let one = run_case_dims(&device, &queue, &pipes, ty, &[(1, 0, 0)], 1, &mut seed, n_in);
                    let grouped = run_case_dims(&device, &queue, &pipes, ty, &mixed, 7, &mut seed, n_in);
                    eprintln!("fallback mul_mat_id {ty:?} sg={use_sg} n_in={n_in}: n1={one:e} grouped={grouped:e}");
                }
            }
        }
    }

    /// Grouped `MUL_MAT_ID` for the K-quants / Q8_0 (incl. the new Q2_K / Q3_K), with both the
    /// tree-reduction kernels and (when the device has `SUBGROUP`) the subgroup kernels, over the
    /// same job shapes as the i-quant test (1 row, 3 rows, grouped 4+1 / 2, partial group).
    #[test]
    fn kquant_mul_mat_id_matches_cpu_dequant_dot_tree_and_subgroup() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let has_sg = device.features().contains(wgpu::Features::SUBGROUP);
        eprintln!("device has SUBGROUP: {has_sg}");
        let mut seed = 0xabcd_1234u64;
        for use_sg in [false, true] {
            if use_sg && !has_sg {
                continue;
            }
            let pipes = WgpuComputePipelines::compile_with(&device, use_sg);
            for ty in KQUANT_TYPES {
                assert!(has_wgsl_mul_mat_id(ty), "{ty:?}");
                let one = run_case(&device, &queue, &pipes, ty, &[(1, 0, 0)], 1, &mut seed);
                let three = run_case(&device, &queue, &pipes, ty, &[(0, 0, 0), (0, 1, 1), (0, 2, 2)], 3, &mut seed);
                let mixed = [(0, 0, 0), (1, 1, 1), (0, 2, 2), (0, 3, 3), (1, 4, 4), (0, 5, 5), (0, 6, 6)];
                let grouped = run_case(&device, &queue, &pipes, ty, &mixed, 7, &mut seed);
                eprintln!(
                    "kquant mul_mat_id {ty:?} sg={use_sg}: max rel err n1={one:e} n3={three:e} grouped={grouped:e}"
                );
            }
        }
    }

    /// The decode-specialized NVFP4 kernel (fp16-bit-trick decode, 2 rows per subgroup) against the CPU
    /// dequant, with per-expert tail scales, odd `n_out` and several `n_in`.
    #[test]
    fn nvfp4_decode_mul_mat_id_matches_cpu() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        if !device.features().contains(wgpu::Features::SUBGROUP) {
            eprintln!("no SUBGROUP: decode kernel not built");
            return;
        }
        let pipes = WgpuComputePipelines::compile_with(&device, true);
        let mut seed = 0x1234_5678u64;
        for n_in in [64usize, 576, 2304] {
            let a = [(1, 0, 0), (0, 1, 1), (0, 2, 2), (1, 3, 3), (0, 0, 4)];
            let e = run_case_full(&device, &queue, &pipes, GgmlType::NVFP4, &a, 4, &mut seed, n_in, true);
            eprintln!("nvfp4 decode n_in={n_in}: max rel err {e:e}");
        }
    }

    /// Throughput bench of the decode `MUL_MAT_ID` kernels on a real GPU (`--ignored`): 8 random experts of a
    /// 64-expert NVFP4 bank, 2304 x 2304 (gate/up) and 1152 -> 2304 (down).
    #[test]
    #[ignore]
    fn bench_nvfp4_decode_mul_mat_id() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pipes = WgpuComputePipelines::compile_with(&device, device.features().contains(wgpu::Features::SUBGROUP));
        let mut seed = 77u64;
        for (n_in, n_out) in [(2304usize, 2304usize), (1152, 2304)] {
            let ty = GgmlType::NVFP4;
            let exp_bytes = ty.bytes_for(n_in as u64) * n_out;
            let stride = moe_expert_stride(ty, exp_bytes);
            let n_exp = 64usize;
            let mut bank = vec![0u8; stride * n_exp];
            for b in bank.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (seed >> 40) as u8;
            }
            for e in 0..n_exp {
                bank[e * stride + exp_bytes..e * stride + exp_bytes + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
            let w_buf = crate::shaders::iq_test_util::upload_at_offset(&device, "bank", &bank, 256);
            let x: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.37).sin()).collect();
            let mut jobs = Vec::new();
            for s in 0..8u32 {
                jobs.extend_from_slice(&[(s * 7 + 3) % n_exp as u32, 1, 0, 0, 0, 0, s, 0, 0, 0]);
            }
            let (gx, gy) = pipes.moe.mul_mat_id_groups_for(ty, n_out, n_in, pipes.max_workgroups_per_dim);
            let prm = MulMatIdParams {
                n_in: n_in as u32,
                n_out: n_out as u32,
                n_groups: 8,
                out_tile_x: gx,
                exp_stride_bytes: stride as u32,
                w_off: w_buf.w_off(),
                _p2: 0,
                _p3: 0,
            };
            use wgpu::util::DeviceExt;
            let mk = |label, contents: &[u8], usage| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
            };
            let p_buf = mk("p", bytemuck::bytes_of(&prm), wgpu::BufferUsages::UNIFORM);
            let x_buf = mk("x", bytemuck::cast_slice(&x), wgpu::BufferUsages::STORAGE);
            let j_buf = mk("j", bytemuck::cast_slice(&jobs), wgpu::BufferUsages::STORAGE);
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out"),
                size: (8 * n_out * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipes.layout_ro3_rw,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: w_buf.binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: j_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
                ],
            });
            let cands: Vec<(&str, Option<&wgpu::ComputePipeline>)> = vec![
                ("generic", pipes.moe.mul_mat_id_pipeline_for(ty, n_in)),
                ("decode", pipes.moe.mul_mat_id_decode_pipeline(ty, n_in)),
            ];
            for (name, pipe) in cands {
                let Some(pipe) = pipe else { continue };
                let run = |iters: usize| {
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, &bg, &[]);
                        for _ in 0..iters {
                            pass.dispatch_workgroups(gx, gy, 8);
                        }
                    }
                    queue.submit(Some(enc.finish()));
                    let _ = device.poll(wgpu::PollType::wait_indefinitely());
                };
                run(4);
                let t = std::time::Instant::now();
                run(200);
                let us = t.elapsed().as_secs_f64() * 1e6 / 200.0;
                let gb = (8 * exp_bytes) as f64 / 1e9;
                eprintln!(
                    "BENCH nvfp4 mul_mat_id {name} n_in={n_in} n_out={n_out}: {us:.1} us  {:.0} GB/s",
                    gb / us * 1e6
                );
            }
        }
    }
}
