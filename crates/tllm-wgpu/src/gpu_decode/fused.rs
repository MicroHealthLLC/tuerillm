//! Fused kernels of the generic dense-attention decode graph (Gemma / Muse-Glimmer / Ripple / Qwen3.5 / LFM2 /
//! llama-style): fewer dispatches per layer and a split-KV decode attention. Ports of the techniques the server
//! (`tllm-cuda`) uses, expressed in WGSL:
//!
//! * [`ADD_RMS_WGSL`]: `x += [post_norm](o)` and the next pre-norm `xn = rms(x)` in one dispatch (the server's
//!   fused residual-add + RMSNorm; llama.cpp `ggml_rms_norm` + `ggml_add` fusion).
//! * [`QKV_POST_WGSL`]: Q / K per-head RMSNorm + (NEOX or interleaved) RoPE + the K / V write straight into the KV
//!   cache, one workgroup per (token, head) (server `0234100` fused decode QKV epilogue).
//! * [`ATTN_SPLIT_WGSL`] + [`ATTN_COMBINE_WGSL`]: FlashInfer-style split-KV decode attention (server `b7b3c78`)
//!   with coalesced K reads, one `exp` per position, and the sigmoid attention gate fused in (Muse-Glimmer /
//!   Qwen3.5 / Ripple).
//! * [`crate::kquant_shaders::glu_matvec_wgsl`] via [`FusedPipes::glu`]: `act(gate(x)) * up(x)` in one matvec
//!   (server `59d6feb` GeGLU-in-the-gate_up-epilogue; llama.cpp fused gate/up `mul_mv`).
//! * [`VLERP_WGSL`], [`SILU_MUL_CLAMP_WGSL`]: Ripple's value residual and clamped SwiGLU.

use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};

use super::Rec;
use crate::kquant_shaders::{
    glu_matvec_wgsl, glu_moe_wgsl, QKind, Reduce, GLU_GELU, GLU_SILU, GLU_SILU_CLAMP, SG_OUT_PER_WG,
};
use crate::shaders::{tiled_workgroups, WgpuComputePipelines};

/// Maximum split-KV partitions of one decode attention.
pub(crate) const MAX_SPLITS: usize = 16;
/// Shortest attended span (positions) that is split across workgroups.
const SPLIT_MIN_LEN: usize = 512;

/// `x[row] += [rms(o[row]) * w_post]` then `xn[row] = rms(x[row]) * w_next`, one workgroup per row.
pub const ADD_RMS_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    has_post: u32,
    has_next: u32,
    wg_x: u32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> o: array<f32>;
@group(0) @binding(3) var<storage, read> w_post: array<f32>;
@group(0) @binding(4) var<storage, read> w_next: array<f32>;
@group(0) @binding(5) var<storage, read_write> xn: array<f32>;

var<workgroup> smem: array<f32, 256>;

fn wg_sum(tid: u32, v: f32) -> f32 {
    smem[tid] = v;
    workgroupBarrier();
    var s: u32 = 128u;
    while (s > 0u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let r = smem[0];
    workgroupBarrier();
    return r;
}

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

    var inv_o: f32 = 1.0;
    if (params.has_post != 0u) {
        var ss: f32 = 0.0;
        for (var i: u32 = tid; i < dim; i = i + 256u) {
            let v = o[base + i];
            ss = ss + v * v;
        }
        inv_o = inverseSqrt(wg_sum(tid, ss) / f32(dim) + params.post_eps);
    }
    var ssx: f32 = 0.0;
    for (var i: u32 = tid; i < dim; i = i + 256u) {
        var add = o[base + i];
        if (params.has_post != 0u) {
            add = add * inv_o * w_post[i];
        }
        let nx = x[base + i] + add;
        x[base + i] = nx;
        ssx = ssx + nx * nx;
    }
    if (params.has_next != 0u) {
        let inv = inverseSqrt(wg_sum(tid, ssx) / f32(dim) + params.eps);
        for (var i: u32 = tid; i < dim; i = i + 256u) {
            xn[base + i] = x[base + i] * inv * w_next[i];
        }
    }
}
"#;

/// [`ADD_RMS_WGSL`] for `dim % 4 == 0 && dim <= 8192`: every thread issues all of its `vec4` loads of `x` and `o` up
/// front (independent, so they overlap) and keeps the new residual in registers for the normalisation pass.
/// The scalar kernel walks `dim / 256` strided elements with a dependent load -> add -> store per iteration and then
/// re-reads `x`; at m = 1 the whole thing is one workgroup, so it is latency-bound (27 us at dim 5120).
pub const ADD_RMS4_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    has_post: u32,
    has_next: u32,
    wg_x: u32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> o: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> w_post: array<f32>;
@group(0) @binding(4) var<storage, read> w_next: array<f32>;
@group(0) @binding(5) var<storage, read_write> xn: array<vec4<f32>>;

var<workgroup> smem: array<f32, 256>;

fn wg_sum(tid: u32, v: f32) -> f32 {
    smem[tid] = v;
    workgroupBarrier();
    var s: u32 = 128u;
    while (s > 0u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let r = smem[0];
    workgroupBarrier();
    return r;
}

fn wvp(i: u32) -> vec4<f32> {
    return vec4<f32>(w_post[i], w_post[i + 1u], w_post[i + 2u], w_post[i + 3u]);
}

fn wvn(i: u32) -> vec4<f32> {
    return vec4<f32>(w_next[i], w_next[i + 1u], w_next[i + 2u], w_next[i + 3u]);
}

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
    let d4 = params.dim / 4u;
    let b4 = row * d4;
    var xv: array<vec4<f32>, 8>;
    var ov: array<vec4<f32>, 8>;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let idx = tid + k * 256u;
        if (idx < d4) {
            xv[k] = x[b4 + idx];
            ov[k] = o[b4 + idx];
        } else {
            xv[k] = vec4<f32>(0.0);
            ov[k] = vec4<f32>(0.0);
        }
    }
    var inv_o: f32 = 1.0;
    if (params.has_post != 0u) {
        var ss: f32 = 0.0;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            ss = ss + dot(ov[k], ov[k]);
        }
        inv_o = inverseSqrt(wg_sum(tid, ss) / f32(params.dim) + params.post_eps);
    }
    var ssx: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let idx = tid + k * 256u;
        if (idx < d4) {
            var add = ov[k];
            if (params.has_post != 0u) {
                add = add * inv_o * wvp(idx * 4u);
            }
            let nx = xv[k] + add;
            xv[k] = nx;
            x[b4 + idx] = nx;
            ssx = ssx + dot(nx, nx);
        }
    }
    if (params.has_next != 0u) {
        let inv = inverseSqrt(wg_sum(tid, ssx) / f32(params.dim) + params.eps);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let idx = tid + k * 256u;
            if (idx < d4) {
                xn[b4 + idx] = xv[k] * inv * wvn(idx * 4u);
            }
        }
    }
}
"#;

/// Per (token, head) workgroup: optional per-head RMSNorm, optional RoPE, then write `q` in place and `k` / `v` into
/// the KV cache at position `pos + token`.
pub const QKV_POST_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    rope_dim: u32,
    neox: u32,
    use_rope: u32,
    has_qn: u32,
    has_kn: u32,
    pos: u32,
    eps: f32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> qkw: array<f32>;
@group(0) @binding(5) var<storage, read> cos_tbl: array<f32>;
@group(0) @binding(6) var<storage, read> sin_tbl: array<f32>;
@group(0) @binding(7) var<storage, read_write> kc: array<f32>;
@group(0) @binding(8) var<storage, read_write> vc: array<f32>;

var<workgroup> hs: array<f32, 256>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let slot = wg.x;
    let t = wg.y;
    let tid = lid.x;
    let hd = params.hd;
    let nq = params.n_qh;
    let nk = params.n_kvh;
    let kvd = nk * hd;
    let q_dim = nq * hd;
    var kind: u32 = 0u;
    var h: u32 = slot;
    if (slot >= nq + nk) {
        kind = 2u;
        h = slot - nq - nk;
    } else if (slot >= nq) {
        kind = 1u;
        h = slot - nq;
    }

    var ss: f32 = 0.0;
    for (var d: u32 = tid; d < hd; d = d + 128u) {
        var val: f32;
        if (kind == 0u) {
            val = q[t * q_dim + h * hd + d];
        } else if (kind == 1u) {
            val = k[t * kvd + h * hd + d];
        } else {
            val = v[t * kvd + h * hd + d];
        }
        hs[d] = val;
        ss = ss + val * val;
    }
    let do_norm = (kind == 0u && params.has_qn != 0u) || (kind == 1u && params.has_kn != 0u);
    if (do_norm) {
        red[tid] = ss;
        workgroupBarrier();
        var s: u32 = 64u;
        while (s > 0u) {
            if (tid < s) {
                red[tid] = red[tid] + red[tid + s];
            }
            workgroupBarrier();
            s = s >> 1u;
        }
        let inv = inverseSqrt(red[0] / f32(hd) + params.eps);
        for (var d: u32 = tid; d < hd; d = d + 128u) {
            hs[d] = hs[d] * inv * qkw[kind * hd + d];
        }
    }
    workgroupBarrier();
    if (params.use_rope != 0u && kind != 2u) {
        let half = params.rope_dim >> 1u;
        for (var i: u32 = tid; i < half; i = i + 128u) {
            let c = cos_tbl[t * half + i];
            let sn = sin_tbl[t * half + i];
            var i0: u32 = 2u * i;
            var i1: u32 = 2u * i + 1u;
            if (params.neox != 0u) {
                i0 = i;
                i1 = half + i;
            }
            let x0 = hs[i0];
            let x1 = hs[i1];
            hs[i0] = x0 * c - x1 * sn;
            hs[i1] = x0 * sn + x1 * c;
        }
        workgroupBarrier();
    }
    for (var d: u32 = tid; d < hd; d = d + 128u) {
        if (kind == 0u) {
            q[t * q_dim + h * hd + d] = hs[d];
        } else if (kind == 1u) {
            kc[(params.pos + t) * kvd + h * hd + d] = hs[d];
        } else {
            vc[(params.pos + t) * kvd + h * hd + d] = hs[d];
        }
    }
}
"#;

/// Split-KV decode attention. One workgroup per (query head, split): online softmax over its slice of the attended
/// span. With `direct != 0` (one split) it writes the final, optionally sigmoid-gated, output; otherwise it writes
/// `[acc (hd) | m | l]` partials for [`ATTN_COMBINE_WGSL`]. Scores use 8 lanes per cached position (coalesced K
/// reads) and each position's `exp` is evaluated once.
pub const ATTN_SPLIT_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    len: u32,
    k_start: u32,
    scale: f32,
    softcap: f32,
    n_splits: u32,
    chunk: u32,
    gated: u32,
    direct: u32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read> gate: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<storage, read_write> part: array<f32>;

var<workgroup> qs: array<f32, 256>;
var<workgroup> pbuf: array<f32, 1024>;
var<workgroup> pr: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let sp = wg.y;
    let t = lid.x;
    let hd = params.hd;
    let group = max(params.n_qh / params.n_kvh, 1u);
    let kvh = min(h / group, params.n_kvh - 1u);
    let kvd = params.n_kvh * hd;
    let lo = params.k_start + sp * params.chunk;
    let hi = min(lo + params.chunk, params.len);

    for (var d: u32 = t; d < hd; d = d + 128u) {
        qs[d] = q[h * hd + d];
    }
    workgroupBarrier();

    let ps = t >> 3u;
    let lane = t & 7u;
    var m: f32 = -3.0e38;
    var l: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var start: u32 = lo;
    loop {
        if (start >= hi) {
            break;
        }
        let n = min(128u, hi - start);
        for (var pb: u32 = 0u; pb < 8u; pb = pb + 1u) {
            let pl = pb * 16u + ps;
            var partial: f32 = 0.0;
            if (pl < n) {
                let base = (start + pl) * kvd + kvh * hd;
                for (var d: u32 = lane; d < hd; d = d + 8u) {
                    partial = partial + qs[d] * kc[base + d];
                }
            }
            pbuf[pb * 128u + t] = partial;
        }
        workgroupBarrier();
        var s: f32 = -3.0e38;
        if (t < n) {
            let b0 = (t >> 4u) * 128u + (t & 15u) * 8u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                sum = sum + pbuf[b0 + i];
            }
            s = sum * params.scale;
            if (params.softcap > 0.0) {
                s = params.softcap * tanh(s / params.softcap);
            }
        }
        // Block max via a second shared array pass: `pr` doubles as the score buffer first.
        pr[t] = s;
        workgroupBarrier();
        var bm: f32 = m;
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            bm = max(bm, pr[j]);
        }
        workgroupBarrier();
        let corr = exp(m - bm);
        var p: f32 = 0.0;
        if (t < n) {
            p = exp(s - bm);
        }
        pr[t] = p;
        workgroupBarrier();
        l = l * corr;
        acc0 = acc0 * corr;
        acc1 = acc1 * corr;
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            let pj = pr[j];
            l = l + pj;
            let vb = (start + j) * kvd + kvh * hd;
            if (t < hd) {
                acc0 = acc0 + pj * vc[vb + t];
            }
            if (t + 128u < hd) {
                acc1 = acc1 + pj * vc[vb + t + 128u];
            }
        }
        m = bm;
        workgroupBarrier();
        start = start + 128u;
    }

    if (params.direct != 0u) {
        let inv = 1.0 / max(l, 1.0e-30);
        if (t < hd) {
            var r0 = acc0 * inv;
            if (params.gated != 0u) {
                r0 = r0 / (1.0 + exp(-gate[h * hd + t]));
            }
            out[h * hd + t] = r0;
        }
        if (t + 128u < hd) {
            var r1 = acc1 * inv;
            if (params.gated != 0u) {
                r1 = r1 / (1.0 + exp(-gate[h * hd + t + 128u]));
            }
            out[h * hd + t + 128u] = r1;
        }
    } else {
        let pb0 = (h * params.n_splits + sp) * (hd + 2u);
        if (t < hd) {
            part[pb0 + t] = acc0;
        }
        if (t + 128u < hd) {
            part[pb0 + t + 128u] = acc1;
        }
        if (t == 0u) {
            part[pb0 + hd] = m;
            part[pb0 + hd + 1u] = l;
        }
    }
}
"#;

/// Merge the split-KV partials of one query head (log-sum-exp) and apply the optional sigmoid gate.
pub const ATTN_COMBINE_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    hd: u32,
    n_splits: u32,
    gated: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let t = lid.x;
    let hd = params.hd;
    let ns = params.n_splits;
    var mx: f32 = -3.0e38;
    for (var s: u32 = 0u; s < ns; s = s + 1u) {
        mx = max(mx, part[(h * ns + s) * (hd + 2u) + hd]);
    }
    var ltot: f32 = 0.0;
    for (var s: u32 = 0u; s < ns; s = s + 1u) {
        let b = (h * ns + s) * (hd + 2u);
        ltot = ltot + part[b + hd + 1u] * exp(part[b + hd] - mx);
    }
    let inv = 1.0 / max(ltot, 1.0e-30);
    for (var d: u32 = t; d < hd; d = d + 128u) {
        var a: f32 = 0.0;
        for (var s: u32 = 0u; s < ns; s = s + 1u) {
            let b = (h * ns + s) * (hd + 2u);
            a = a + part[b + d] * exp(part[b + hd] - mx);
        }
        var r = a * inv;
        if (params.gated != 0u) {
            r = r / (1.0 + exp(-gate[h * hd + d]));
        }
        out[h * hd + d] = r;
    }
}
"#;

/// Ripple value residual: `out = x0 + w * (xn - x0)` (`torch.lerp`).
pub const VLERP_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    w: f32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x0: array<f32>;
@group(0) @binding(2) var<storage, read> xn: array<f32>;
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
    let a = x0[i];
    out[i] = a + params.w * (xn[i] - a);
}
"#;

/// Ripple clamped SwiGLU: `out = silu(min(g, c)) * clamp(u, -c, c)`.
pub const SILU_MUL_CLAMP_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    c: f32,
    _p: u32,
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
    let g = min(gate[i], params.c);
    out[i] = g / (1.0 + exp(-g)) * clamp(up[i], -params.c, params.c);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GluMoeParams {
    n_in: u32,
    n_out: u32,
    n_groups: u32,
    out_tile_x: u32,
    exp_stride_bytes: u32,
    w_off: u32,
    w2_off: u32,
    act: u32,
    clamp_c: f32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddRmsParams {
    n_rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    has_post: u32,
    has_next: u32,
    wg_x: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkvPostParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    rope_dim: u32,
    neox: u32,
    use_rope: u32,
    has_qn: u32,
    has_kn: u32,
    pos: u32,
    eps: f32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnSplitParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    len: u32,
    k_start: u32,
    scale: f32,
    softcap: f32,
    n_splits: u32,
    chunk: u32,
    gated: u32,
    direct: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnCombineParams {
    n_qh: u32,
    hd: u32,
    n_splits: u32,
    gated: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GluParams {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
    w_off: u32,
    w2_off: u32,
    act: u32,
    clamp_c: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScalarElemParams {
    len: u32,
    wg_x: u32,
    v: f32,
    _p: u32,
}

/// Activation of a fused gate/up product.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum GluAct {
    Silu,
    Gelu,
    /// Ripple clamped SwiGLU with the clamp bound.
    SiluClamp(f32),
}

/// Split-KV partition plan of one decode attention: `(n_splits, chunk)` over `span` attended positions.
pub(crate) fn split_plan(span: usize, min_len: usize) -> (usize, usize) {
    if span < min_len.max(2) {
        return (1, span.max(1));
    }
    let chunk = span.div_ceil(MAX_SPLITS).max(128).next_multiple_of(128);
    (span.div_ceil(chunk), chunk)
}

/// Compiled fused kernels plus lazily compiled fused gate/up matvec pipelines (one per quant type).
pub(crate) struct FusedPipes {
    device: wgpu::Device,
    add_rms: wgpu::ComputePipeline,
    add_rms4: wgpu::ComputePipeline,
    qkv_post: wgpu::ComputePipeline,
    attn_split: wgpu::ComputePipeline,
    attn_combine: wgpu::ComputePipeline,
    vlerp: wgpu::ComputePipeline,
    silu_clamp: wgpu::ComputePipeline,
    l_add_rms: wgpu::BindGroupLayout,
    l_qkv: wgpu::BindGroupLayout,
    l_attn: wgpu::BindGroupLayout,
    glu: Mutex<HashMap<QKind, wgpu::ComputePipeline>>,
    /// Fused gate/up kernels over expert banks (`mul_mat_id` jobs), keyed by quant type.
    glu_moe: Mutex<HashMap<QKind, wgpu::ComputePipeline>>,
    l_glu_moe: wgpu::BindGroupLayout,
    /// `TLLM_WGPU_NO_GLU` / `TLLM_WGPU_NO_FUSE`: keep gate, up and the activation as separate dispatches.
    no_glu: bool,
    /// `TLLM_WGPU_NO_FUSE`: keep the unfused norm / residual / QKV-epilogue / attention-gate dispatches (A/B escape).
    pub(crate) no_fuse: bool,
    split_min: usize,
}

fn env_on(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0")
}

impl FusedPipes {
    pub(crate) fn new(device: &wgpu::Device, pl: &WgpuComputePipelines) -> Self {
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
        let l_glu_moe =
            layout("fused-glu-moe", &[uni(0), sto(1, true), sto(2, true), sto(3, true), sto(4, true), sto(5, false)]);
        let l_add_rms =
            layout("fused-add-rms", &[uni(0), sto(1, false), sto(2, true), sto(3, true), sto(4, true), sto(5, false)]);
        let l_qkv = layout(
            "fused-qkv",
            &[
                uni(0),
                sto(1, false),
                sto(2, true),
                sto(3, true),
                sto(4, true),
                sto(5, true),
                sto(6, true),
                sto(7, false),
                sto(8, false),
            ],
        );
        let l_attn = layout(
            "fused-attn",
            &[uni(0), sto(1, true), sto(2, true), sto(3, true), sto(4, true), sto(5, false), sto(6, false)],
        );
        let make = |label: &str, wgsl: &str, l: &wgpu::BindGroupLayout| {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) },
            );
            let pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(l)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pll),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let no_fuse = env_on("TLLM_WGPU_NO_FUSE");
        Self {
            device: device.clone(),
            add_rms: make("fused-add-rms", ADD_RMS_WGSL, &l_add_rms),
            add_rms4: make("fused-add-rms4", ADD_RMS4_WGSL, &l_add_rms),
            qkv_post: make("fused-qkv-post", QKV_POST_WGSL, &l_qkv),
            attn_split: make("fused-attn-split", ATTN_SPLIT_WGSL, &l_attn),
            attn_combine: make("fused-attn-combine", ATTN_COMBINE_WGSL, &pl.layout_ro_ro_rw),
            vlerp: make("fused-vlerp", VLERP_WGSL, &pl.layout_ro_ro_rw),
            silu_clamp: make("fused-silu-clamp", SILU_MUL_CLAMP_WGSL, &pl.layout_ro_ro_rw),
            l_add_rms,
            l_qkv,
            l_attn,
            glu: Mutex::new(HashMap::new()),
            glu_moe: Mutex::new(HashMap::new()),
            l_glu_moe,
            no_glu: no_fuse || env_on("TLLM_WGPU_NO_GLU"),
            no_fuse,
            split_min: std::env::var("TLLM_WGPU_ATTN_SPLIT_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(SPLIT_MIN_LEN),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_fusion(&mut self, on: bool) {
        self.no_fuse = !on;
        self.no_glu = !on;
    }

    pub(crate) fn names(&self, out: &mut HashMap<usize, String>) {
        let mut add = |p: &wgpu::ComputePipeline, n: &str| {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        };
        add(&self.add_rms, "fused/add_rms");
        add(&self.add_rms4, "fused/add_rms");
        add(&self.qkv_post, "fused/qkv_post");
        add(&self.attn_split, "attn/split_kv");
        add(&self.attn_combine, "attn/split_combine");
        add(&self.vlerp, "fused/value_residual");
        add(&self.silu_clamp, "elem/silu_mul_clamp");
        if let Ok(g) = self.glu.lock() {
            for (k, p) in g.iter() {
                out.insert(p as *const wgpu::ComputePipeline as usize, format!("fused/glu_matvec_{k:?}"));
            }
        }
    }

    /// `x += [rms(o) * w_post]; xn = rms(x) * w_next` per row. `w_post` / `w_next` `None` skip that part (`dummy` /
    /// `dummy_rw` fill the unused bindings).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_rms(
        &self,
        r: &mut Rec,
        x: &wgpu::Buffer,
        o: &wgpu::Buffer,
        post: Option<(&wgpu::Buffer, f32)>,
        next: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
        rows: usize,
        dim: usize,
        eps: f32,
        dummy: &wgpu::Buffer,
        dummy_rw: &wgpu::Buffer,
    ) -> Result<()> {
        let (gx, gy) = tiled_workgroups(rows as u32, r.max_wg);
        let prm = AddRmsParams {
            n_rows: rows as u32,
            dim: dim as u32,
            eps,
            post_eps: post.map_or(0.0, |p| p.1),
            has_post: u32::from(post.is_some()),
            has_next: u32::from(next.is_some()),
            wg_x: gx,
            _p: 0,
        };
        let wp = post.map_or(dummy, |p| p.0);
        let (wn, xn) = next.unwrap_or((dummy, dummy_rw));
        let pipe = if dim.is_multiple_of(4) && dim <= 8192 { &self.add_rms4 } else { &self.add_rms };
        r.dispatch(pipe, &self.l_add_rms, &[x, o, wp, wn, xn], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    /// Fused Q/K norm + RoPE + KV-cache write for `m` tokens at cache position `pos`. `q` is updated in place.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qkv_post(
        &self,
        r: &mut Rec,
        bufs: [&wgpu::Buffer; 8],
        n_qh: usize,
        n_kvh: usize,
        hd: usize,
        rope: Option<(usize, bool)>,
        norms: (bool, bool),
        pos: usize,
        m: usize,
        eps: f32,
    ) -> Result<()> {
        let prm = QkvPostParams {
            n_qh: n_qh as u32,
            n_kvh: n_kvh as u32,
            hd: hd as u32,
            rope_dim: rope.map_or(0, |r| r.0 as u32),
            neox: rope.is_some_and(|r| r.1) as u32,
            use_rope: u32::from(rope.is_some()),
            has_qn: u32::from(norms.0),
            has_kn: u32::from(norms.1),
            pos: pos as u32,
            eps,
            _p1: 0,
            _p2: 0,
        };
        r.dispatch(
            &self.qkv_post,
            &self.l_qkv,
            &bufs.map(|b| b as &dyn crate::wview::AsWeight),
            bytemuck::bytes_of(&prm),
            ((n_qh + 2 * n_kvh) as u32, m as u32, 1),
        )
    }

    /// Split-KV decode attention for one token over `[k_start, len)`, with an optional sigmoid gate `g` (`[n_qh * hd]`).
    /// `part` needs `n_qh * MAX_SPLITS * (hd + 2)` floats. `force_splits` overrides the length policy (tests).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_decode(
        &self,
        r: &mut Rec,
        pl: &WgpuComputePipelines,
        (q, kc, vc): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        gate: Option<&wgpu::Buffer>,
        out: &wgpu::Buffer,
        part: &wgpu::Buffer,
        dummy: &wgpu::Buffer,
        (n_qh, n_kvh, hd): (usize, usize, usize),
        (len, k_start): (usize, usize),
        (scale, softcap): (f32, f32),
        force_splits: Option<usize>,
    ) -> Result<()> {
        let span = len - k_start;
        let (n_splits, chunk) = match force_splits {
            Some(s) => {
                let s = s.clamp(1, MAX_SPLITS);
                (s, span.div_ceil(s).max(1))
            }
            None => split_plan(span, self.split_min),
        };
        let g = gate.unwrap_or(dummy);
        let prm = AttnSplitParams {
            n_qh: n_qh as u32,
            n_kvh: n_kvh as u32,
            hd: hd as u32,
            len: len as u32,
            k_start: k_start as u32,
            scale,
            softcap,
            n_splits: n_splits as u32,
            chunk: chunk as u32,
            gated: u32::from(gate.is_some()),
            direct: u32::from(n_splits == 1),
            _p: 0,
        };
        r.dispatch(
            &self.attn_split,
            &self.l_attn,
            &[q, kc, vc, g, out, part],
            bytemuck::bytes_of(&prm),
            (n_qh as u32, n_splits as u32, 1),
        )?;
        if n_splits > 1 {
            let cp = AttnCombineParams {
                n_qh: n_qh as u32,
                hd: hd as u32,
                n_splits: n_splits as u32,
                gated: u32::from(gate.is_some()),
            };
            r.dispatch(
                &self.attn_combine,
                &pl.layout_ro_ro_rw,
                &[part, g, out],
                bytemuck::bytes_of(&cp),
                (n_qh as u32, 1, 1),
            )?;
        }
        Ok(())
    }

    /// `out = lerp(x0, xn, w)` over `len` floats.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vlerp(
        &self,
        r: &mut Rec,
        pl: &WgpuComputePipelines,
        x0: &wgpu::Buffer,
        xn: &wgpu::Buffer,
        out: &wgpu::Buffer,
        len: usize,
        w: f32,
    ) -> Result<()> {
        let g = r.elem_groups(len);
        let prm = ScalarElemParams { len: len as u32, wg_x: g.0, v: w, _p: 0 };
        r.dispatch(&self.vlerp, &pl.layout_ro_ro_rw, &[x0, xn, out], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// Standalone clamped SwiGLU over `len` floats (`gate`, `up` -> `out`).
    pub(crate) fn silu_clamp(
        &self,
        r: &mut Rec,
        pl: &WgpuComputePipelines,
        bufs: [&wgpu::Buffer; 3],
        len: usize,
        c: f32,
    ) -> Result<()> {
        let g = r.elem_groups(len);
        let prm = ScalarElemParams { len: len as u32, wg_x: g.0, v: c, _p: 0 };
        r.dispatch(
            &self.silu_clamp,
            &pl.layout_ro_ro_rw,
            &bufs.map(|b| b as &dyn crate::wview::AsWeight),
            bytemuck::bytes_of(&prm),
            (g.0, g.1, 1),
        )
    }

    /// Fused `act(gate(x)) * up(x)` over the expert banks for `n_groups` `mul_mat_id` jobs (one dispatch instead of
    /// gate + up + activation). Returns `Ok(false)` (nothing recorded) when the pair cannot be fused: no subgroup
    /// kernels, different types / shapes / strides, chunked banks, or `TLLM_WGPU_NO_GLU`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glu_moe(
        &self,
        r: &mut Rec,
        pl: &WgpuComputePipelines,
        (gate, up): (&crate::backend::GpuExpertBank, &crate::backend::GpuExpertBank),
        x: &wgpu::Buffer,
        jobs: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_groups: usize,
        act: GluAct,
    ) -> Result<bool> {
        if self.no_glu
            || pl.sg.is_none()
            || gate.ty != up.ty
            || gate.n_in != up.n_in
            || gate.n_out != up.n_out
            || gate.exp_stride_bytes != up.exp_stride_bytes
            || gate.chunks.len() != 1
            || up.chunks.len() != 1
            || gate.exp_stride_bytes % 16 != 0
            || crate::kquant_shaders::QKind::from_ggml(gate.ty, gate.n_in).is_none_or(|k| k == QKind::NVFP4)
        {
            return Ok(false);
        }
        let Some(kind) = QKind::from_ggml(gate.ty, gate.n_in) else { return Ok(false) };
        let pipe = {
            let mut g = self.glu_moe.lock().unwrap_or_else(|e| e.into_inner());
            g.entry(kind)
                .or_insert_with(|| {
                    let module = crate::device::create_module(
                        &self.device,
                        wgpu::ShaderModuleDescriptor {
                            label: Some("fused-glu-moe"),
                            source: wgpu::ShaderSource::Wgsl(glu_moe_wgsl(kind).into()),
                        },
                    );
                    let pll = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("fused-glu-moe"),
                        bind_group_layouts: &[Some(&self.l_glu_moe)],
                        immediate_size: 0,
                    });
                    self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("fused-glu-moe"),
                        layout: Some(&pll),
                        module: &module,
                        entry_point: Some("main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    })
                })
                .clone()
        };
        let (gx, gy) = pl.moe.mul_mat_id_groups_for(gate.ty, gate.n_out, gate.n_in, r.max_wg);
        let (code, c) = match act {
            GluAct::Silu => (GLU_SILU, 0.0),
            GluAct::Gelu => (GLU_GELU, 0.0),
            GluAct::SiluClamp(c) => (GLU_SILU_CLAMP, c),
        };
        let prm = GluMoeParams {
            n_in: gate.n_in as u32,
            n_out: gate.n_out as u32,
            n_groups: n_groups as u32,
            out_tile_x: gx,
            exp_stride_bytes: gate.exp_stride_bytes as u32,
            w_off: gate.chunks[0].w_off(),
            w2_off: up.chunks[0].w_off(),
            act: code,
            clamp_c: c,
            _p1: 0,
            _p2: 0,
            _p3: 0,
        };
        r.dispatch(
            &pipe,
            &self.l_glu_moe,
            &[x, &gate.chunks[0], &up.chunks[0], jobs, out],
            bytemuck::bytes_of(&prm),
            (gx, gy, n_groups as u32),
        )?;
        Ok(true)
    }

    /// Fused `act(gate(x)) * up(x)` for `rows < GEMM_MIN_ROWS` activation rows. Returns `Ok(false)` (nothing recorded)
    /// when the pair cannot be fused (different types, chunked or per-tensor-scaled weights, no generated kernel).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glu(
        &self,
        r: &mut Rec,
        pl: &WgpuComputePipelines,
        (gate, up): (&crate::backend::GpuWeightBuffer, &crate::backend::GpuWeightBuffer),
        x: &wgpu::Buffer,
        out: &wgpu::Buffer,
        (n_in, n_out, rows): (usize, usize, usize),
        act: GluAct,
    ) -> Result<bool> {
        if self.no_glu
            || gate.ty != up.ty
            || gate.chunks.len() != 1
            || up.chunks.len() != 1
            || gate.scale != 1.0
            || up.scale != 1.0
            || rows >= crate::shaders::GEMM_MIN_ROWS
            || gate.chunks[0].rows != n_out
            || up.chunks[0].rows != n_out
        {
            return Ok(false);
        }
        let Some(kind) = QKind::from_ggml(gate.ty, n_in) else { return Ok(false) };
        let use_sg = pl.sg.is_some();
        let pipe = {
            let mut g = self.glu.lock().unwrap_or_else(|e| e.into_inner());
            g.entry(kind)
                .or_insert_with(|| {
                    let src = glu_matvec_wgsl(kind, if use_sg { Reduce::Subgroup } else { Reduce::Tree });
                    let module = crate::device::create_module(
                        &self.device,
                        wgpu::ShaderModuleDescriptor {
                            label: Some("fused-glu"),
                            source: wgpu::ShaderSource::Wgsl(src.into()),
                        },
                    );
                    let pll = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("fused-glu"),
                        bind_group_layouts: &[Some(&pl.layout_ro3_rw)],
                        immediate_size: 0,
                    });
                    self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("fused-glu"),
                        layout: Some(&pll),
                        module: &module,
                        entry_point: Some("main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    })
                })
                .clone()
        };
        let per_wg = if use_sg { SG_OUT_PER_WG } else { 1 };
        let (gx, gy) = tiled_workgroups((n_out as u32).div_ceil(per_wg), pl.max_workgroups_per_dim);
        let (code, c) = match act {
            GluAct::Silu => (GLU_SILU, 0.0),
            GluAct::Gelu => (GLU_GELU, 0.0),
            GluAct::SiluClamp(c) => (GLU_SILU_CLAMP, c),
        };
        let prm = GluParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: rows as u32,
            out_tile_x: gx,
            w_off: gate.chunks[0].buf.w_off(),
            w2_off: up.chunks[0].buf.w_off(),
            act: code,
            clamp_c: c,
        };
        r.dispatch(
            &pipe,
            &pl.layout_ro3_rw,
            &[x, &gate.chunks[0].buf, &up.chunks[0].buf, out],
            bytemuck::bytes_of(&prm),
            (gx, gy, (rows as u32).div_ceil(4)),
        )?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_kernels_parse_and_validate_with_naga() {
        for (name, src) in [
            ("ADD_RMS_WGSL", ADD_RMS_WGSL),
            ("QKV_POST_WGSL", QKV_POST_WGSL),
            ("ATTN_SPLIT_WGSL", ATTN_SPLIT_WGSL),
            ("ATTN_COMBINE_WGSL", ATTN_COMBINE_WGSL),
            ("VLERP_WGSL", VLERP_WGSL),
            ("SILU_MUL_CLAMP_WGSL", SILU_MUL_CLAMP_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));
        }
    }

    use crate::backend::{GpuWeightBuffer, WeightChunk};
    use crate::shaders::iq_test_util::{random_blocks, rel_err, rnd, test_device, upload_at_offset, KQUANT_TYPES};
    use wgpu::util::DeviceExt;

    fn fbuf(device: &wgpu::Device, data: &[f32]) -> wgpu::Buffer {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("t"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        })
    }

    fn read(device: &wgpu::Device, queue: &wgpu::Queue, buf: &wgpu::Buffer, n: usize) -> Vec<f32> {
        let stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(buf, 0, &stage, 0, (n * 4) as u64);
        queue.submit(Some(enc.finish()));
        stage.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let v = bytemuck::cast_slice(&stage.slice(..).get_mapped_range()).to_vec();
        stage.unmap();
        v
    }

    /// Record `f` into one compute pass and wait for it.
    fn record(device: &wgpu::Device, queue: &wgpu::Queue, f: impl FnOnce(&mut Rec) -> Result<()>) {
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: super::super::PARAM_SLOT * 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default()).forget_lifetime();
        let mut r =
            Rec { device, queue, params: &params, pass: Some(pass), slot: 0, max_wg: 65535, enc: None, timer: None };
        f(&mut r).unwrap();
        drop(r.pass.take());
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Fused `act(gate(x)) * up(x)` for every quant type, activation and 1..5 rows, tree and subgroup kernels,
    /// weights placed at a non-zero file-view offset, vs CPU dequant + dot.
    #[test]
    fn fused_gate_up_matvec_matches_cpu() {
        let Some((device, queue)) = test_device() else { return };
        let has_sg = device.features().contains(wgpu::Features::SUBGROUP);
        let (n_in, n_out) = (768usize, 37usize);
        let mut seed = 0x61u64 << 20 | 7;
        for use_sg in [false, true] {
            if use_sg && !has_sg {
                continue;
            }
            let pl = WgpuComputePipelines::compile_with(&device, use_sg);
            let fused = FusedPipes::new(&device, &pl);
            for ty in KQUANT_TYPES {
                // i-quant / IQ4 types have no fused GLU kernel (they take two separate matvecs).
                if crate::kquant_shaders::QKind::from_ggml(ty, n_in).is_none() {
                    continue;
                }
                let row_bytes = ty.bytes_for(n_in as u64);
                let mut ws = vec![];
                for _ in 0..2 {
                    let mut w = Vec::new();
                    for _ in 0..n_out {
                        w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
                    }
                    ws.push(w);
                }
                let mk = |w: &[u8], off: usize| GpuWeightBuffer {
                    ty,
                    chunks: vec![WeightChunk { buf: upload_at_offset(&device, "glu_w", w, off), rows: n_out }],
                    scale: 1.0,
                };
                let (gate, up) = (mk(&ws[0], 352), mk(&ws[1], 96));
                let mut deq = [vec![0.0f32; n_in], vec![0.0f32; n_in]];
                for (act, label) in [(GluAct::Silu, "silu"), (GluAct::Gelu, "gelu"), (GluAct::SiluClamp(0.7), "clamp")]
                {
                    for rows in [1usize, 2, 4, 5] {
                        let x: Vec<f32> = (0..rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
                        let xb = fbuf(&device, &x);
                        let ob = fbuf(&device, &vec![0.0; rows * n_out]);
                        let mut done = false;
                        record(&device, &queue, |r| {
                            done = fused.glu(r, &pl, (&gate, &up), &xb, &ob, (n_in, n_out, rows), act)?;
                            Ok(())
                        });
                        assert!(done, "{ty:?}: fusable pair was not fused");
                        let gpu = read(&device, &queue, &ob, rows * n_out);
                        for o in 0..n_out {
                            for (k, d) in deq.iter_mut().enumerate() {
                                tllm_core::ops::dequant_gguf_row(ty, &ws[k][o * row_bytes..(o + 1) * row_bytes], d)
                                    .unwrap();
                            }
                            for r in 0..rows {
                                let xr = &x[r * n_in..(r + 1) * n_in];
                                let dotp = |d: &[f32]| d.iter().zip(xr).map(|(a, b)| a * b).sum::<f32>();
                                let (g, u) = (dotp(&deq[0]), dotp(&deq[1]));
                                let cpu = match act {
                                    GluAct::Silu => g / (1.0 + (-g).exp()) * u,
                                    GluAct::Gelu => {
                                        0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044715 * g * g * g)).tanh()) * u
                                    }
                                    GluAct::SiluClamp(c) => {
                                        let gc = g.min(c);
                                        gc / (1.0 + (-gc).exp()) * u.clamp(-c, c)
                                    }
                                };
                                let scale: f32 = deq[0]
                                    .iter()
                                    .zip(xr)
                                    .map(|(a, b)| (a * b).abs())
                                    .sum::<f32>()
                                    .max(deq[1].iter().zip(xr).map(|(a, b)| (a * b).abs()).sum::<f32>())
                                    * 0.5
                                    + cpu.abs();
                                let e = rel_err(gpu[r * n_out + o], cpu, scale);
                                assert!(
                                    e <= 2e-3,
                                    "{ty:?} sg={use_sg} {label} rows={rows} r={r} o={o}: gpu={} cpu={cpu} rel={e}",
                                    gpu[r * n_out + o]
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Split-KV decode attention (forced 1 / 2 / 5 / 16 splits and the automatic plan) vs a CPU softmax attention,
    /// with and without sigmoid gate, softcap and a sliding-window start.
    #[test]
    fn split_kv_decode_attention_matches_cpu() {
        let Some((device, queue)) = test_device() else { return };
        let pl = WgpuComputePipelines::compile_with(&device, false);
        let fused = FusedPipes::new(&device, &pl);
        let mut seed = 0xa77eu64;
        let (n_qh, n_kvh, hd, len) = (6usize, 2usize, 80usize, 1300usize);
        let kvd = n_kvh * hd;
        let q: Vec<f32> = (0..n_qh * hd).map(|_| rnd(&mut seed)).collect();
        let k: Vec<f32> = (0..len * kvd).map(|_| rnd(&mut seed)).collect();
        let v: Vec<f32> = (0..len * kvd).map(|_| rnd(&mut seed)).collect();
        let g: Vec<f32> = (0..n_qh * hd).map(|_| rnd(&mut seed) * 3.0).collect();
        let (qb, kb, vb, gb) = (fbuf(&device, &q), fbuf(&device, &k), fbuf(&device, &v), fbuf(&device, &g));
        let dummy = fbuf(&device, &[0.0; 4]);
        let part = fbuf(&device, &vec![0.0; n_qh * MAX_SPLITS * (hd + 2)]);
        for (k_start, gated, softcap, splits) in [
            (0usize, false, 0.0f32, Some(1usize)),
            (0, false, 0.0, Some(2)),
            (0, true, 0.0, Some(5)),
            (0, true, 30.0, Some(16)),
            (1000, true, 0.0, Some(3)),
            (0, true, 0.0, None),
            (700, false, 20.0, None),
            (len - 5, true, 0.0, None),
        ] {
            let scale = 1.0 / (hd as f32).sqrt();
            let ob = fbuf(&device, &vec![0.0; n_qh * hd]);
            record(&device, &queue, |r| {
                fused.attn_decode(
                    r,
                    &pl,
                    (&qb, &kb, &vb),
                    gated.then_some(&gb),
                    &ob,
                    &part,
                    &dummy,
                    (n_qh, n_kvh, hd),
                    (len, k_start),
                    (scale, softcap),
                    splits,
                )
            });
            let gpu = read(&device, &queue, &ob, n_qh * hd);
            let group = n_qh / n_kvh;
            for h in 0..n_qh {
                let kvh = h / group;
                let mut sc: Vec<f64> = (k_start..len)
                    .map(|p| {
                        let dot: f64 = (0..hd).map(|d| q[h * hd + d] as f64 * k[p * kvd + kvh * hd + d] as f64).sum();
                        let mut s = dot * scale as f64;
                        if softcap > 0.0 {
                            s = softcap as f64 * (s / softcap as f64).tanh();
                        }
                        s
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f64::MIN, f64::max);
                sc.iter_mut().for_each(|s| *s = (*s - m).exp());
                let l: f64 = sc.iter().sum();
                for d in 0..hd {
                    let mut o: f64 =
                        (k_start..len).zip(&sc).map(|(p, w)| w * v[p * kvd + kvh * hd + d] as f64).sum::<f64>() / l;
                    if gated {
                        o /= 1.0 + (-(g[h * hd + d] as f64)).exp();
                    }
                    let got = gpu[h * hd + d] as f64;
                    assert!(
                        (got - o).abs() <= 1e-4 + 1e-4 * o.abs(),
                        "k_start={k_start} gated={gated} cap={softcap} splits={splits:?} h={h} d={d}: gpu={got} cpu={o}"
                    );
                }
            }
        }
    }

    /// Fused Q/K norm + RoPE (NEOX and interleaved, partial rotary) + K/V cache write vs a CPU reference.
    #[test]
    fn fused_qkv_epilogue_matches_cpu() {
        let Some((device, queue)) = test_device() else { return };
        let pl = WgpuComputePipelines::compile_with(&device, false);
        let fused = FusedPipes::new(&device, &pl);
        let mut seed = 0x9c4u64;
        let (n_qh, n_kvh, hd, m, pos) = (4usize, 2usize, 64usize, 3usize, 5usize);
        for (rope_dim, neox, norms) in
            [(64usize, true, (true, true)), (32, false, (true, false)), (0, false, (false, false))]
        {
            let half = rope_dim / 2;
            let kvd = n_kvh * hd;
            let q: Vec<f32> = (0..m * n_qh * hd).map(|_| rnd(&mut seed)).collect();
            let k: Vec<f32> = (0..m * kvd).map(|_| rnd(&mut seed)).collect();
            let v: Vec<f32> = (0..m * kvd).map(|_| rnd(&mut seed)).collect();
            let qkw: Vec<f32> = (0..2 * hd).map(|_| 1.0 + rnd(&mut seed) * 0.3).collect();
            let cos: Vec<f32> = (0..m * half.max(1)).map(|i| (i as f32 * 0.37).cos()).collect();
            let sin: Vec<f32> = (0..m * half.max(1)).map(|i| (i as f32 * 0.37).sin()).collect();
            let cap = (pos + m) * kvd;
            let (qb, kb, vb, wb) = (fbuf(&device, &q), fbuf(&device, &k), fbuf(&device, &v), fbuf(&device, &qkw));
            let (cb, sb) = (fbuf(&device, &cos), fbuf(&device, &sin));
            let (kc, vc) = (fbuf(&device, &vec![7.0; cap]), fbuf(&device, &vec![7.0; cap]));
            record(&device, &queue, |r| {
                fused.qkv_post(
                    r,
                    [&qb, &kb, &vb, &wb, &cb, &sb, &kc, &vc],
                    n_qh,
                    n_kvh,
                    hd,
                    (rope_dim > 0).then_some((rope_dim, neox)),
                    norms,
                    pos,
                    m,
                    1e-6,
                )
            });
            let (gq, gk, gv) =
                (read(&device, &queue, &qb, q.len()), read(&device, &queue, &kc, cap), read(&device, &queue, &vc, cap));
            let prep = |src: &[f32], t: usize, h: usize, heads: usize, w: Option<&[f32]>| -> Vec<f32> {
                let mut x = src[(t * heads + h) * hd..(t * heads + h + 1) * hd].to_vec();
                if let Some(w) = w {
                    let ms = x.iter().map(|a| a * a).sum::<f32>() / hd as f32;
                    let inv = 1.0 / (ms + 1e-6).sqrt();
                    x.iter_mut().zip(w).for_each(|(a, b)| *a *= inv * b);
                }
                if rope_dim > 0 {
                    let y = x.clone();
                    for i in 0..half {
                        let (c, s) = (cos[t * half + i], sin[t * half + i]);
                        let (i0, i1) = if neox { (i, half + i) } else { (2 * i, 2 * i + 1) };
                        x[i0] = y[i0] * c - y[i1] * s;
                        x[i1] = y[i0] * s + y[i1] * c;
                    }
                }
                x
            };
            let close = |a: &[f32], b: &[f32], what: &str| {
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() < 2e-5, "rope_dim={rope_dim} neox={neox} {what}: gpu={x} cpu={y}");
                }
            };
            for t in 0..m {
                for h in 0..n_qh {
                    close(
                        &gq[(t * n_qh + h) * hd..(t * n_qh + h + 1) * hd],
                        &prep(&q, t, h, n_qh, norms.0.then(|| &qkw[..hd])),
                        "q",
                    );
                }
                for h in 0..n_kvh {
                    let off = (pos + t) * kvd + h * hd;
                    close(&gk[off..off + hd], &prep(&k, t, h, n_kvh, norms.1.then(|| &qkw[hd..])), "k");
                    close(&gv[off..off + hd], &v[(t * n_kvh + h) * hd..(t * n_kvh + h + 1) * hd], "v");
                }
            }
            assert!(gk[..pos * kvd].iter().all(|&x| x == 7.0), "rows before `pos` must be untouched");
        }
    }

    /// `x += [rms(o) * wp]; xn = rms(x) * wn` over several rows, all four on/off combinations.
    #[test]
    fn fused_add_rms_matches_cpu() {
        let Some((device, queue)) = test_device() else { return };
        let pl = WgpuComputePipelines::compile_with(&device, false);
        let fused = FusedPipes::new(&device, &pl);
        let mut seed = 0xadd5u64;
        let (rows, dim) = (3usize, 600usize);
        let rn = |seed: &mut u64, n: usize| -> Vec<f32> { (0..n).map(|_| rnd(seed)).collect() };
        let (x0, o, wp, wn) =
            (rn(&mut seed, rows * dim), rn(&mut seed, rows * dim), rn(&mut seed, dim), rn(&mut seed, dim));
        let dummy = fbuf(&device, &[0.0; 4]);
        let dummy_rw = fbuf(&device, &[0.0; 4]);
        for (post, next) in [(true, true), (true, false), (false, true)] {
            let (xb, ob, wpb, wnb) = (fbuf(&device, &x0), fbuf(&device, &o), fbuf(&device, &wp), fbuf(&device, &wn));
            let xnb = fbuf(&device, &vec![0.0; rows * dim]);
            record(&device, &queue, |r| {
                fused.add_rms(
                    r,
                    &xb,
                    &ob,
                    post.then_some((&wpb, 1e-5)),
                    next.then_some((&wnb, &xnb)),
                    rows,
                    dim,
                    1e-6,
                    &dummy,
                    &dummy_rw,
                )
            });
            let (gx, gn) = (read(&device, &queue, &xb, rows * dim), read(&device, &queue, &xnb, rows * dim));
            for r in 0..rows {
                let orow = &o[r * dim..(r + 1) * dim];
                let add: Vec<f32> = if post {
                    let inv = 1.0 / (orow.iter().map(|a| a * a).sum::<f32>() / dim as f32 + 1e-5).sqrt();
                    orow.iter().zip(&wp).map(|(a, w)| a * inv * w).collect()
                } else {
                    orow.to_vec()
                };
                let x: Vec<f32> = x0[r * dim..(r + 1) * dim].iter().zip(&add).map(|(a, b)| a + b).collect();
                let inv = 1.0 / (x.iter().map(|a| a * a).sum::<f32>() / dim as f32 + 1e-6).sqrt();
                for i in 0..dim {
                    assert!((gx[r * dim + i] - x[i]).abs() < 2e-5, "post={post} next={next} x[{r}][{i}]");
                    if next {
                        assert!((gn[r * dim + i] - x[i] * inv * wn[i]).abs() < 2e-5, "post={post} xn[{r}][{i}]");
                    }
                }
            }
        }
    }

    #[test]
    fn split_plan_covers_the_span() {
        assert_eq!(split_plan(100, 512), (1, 100));
        assert_eq!(split_plan(511, 512).0, 1);
        for span in [512usize, 513, 1000, 4096, 100_000] {
            let (n, chunk) = split_plan(span, 512);
            assert!((1..=MAX_SPLITS).contains(&n), "span {span}: {n} splits");
            assert!(n * chunk >= span && (n - 1) * chunk < span, "span {span}: {n} x {chunk}");
            assert_eq!(chunk % 128, 0);
        }
    }
}
