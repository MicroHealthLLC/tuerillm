//! WGSL kernels of the Gemma 4 GPU graph (`gpu_gemma4.rs`): head sizes up to 512 (the shared decode / prefill kernels stop
//! at 256), the V-norm, the per-layer-embedding gate and the sandwich-norm residual with the per-layer output scale.

use crate::attn_tiled::attn_prefill_tiled_wgsl;

/// Largest head size of the Gemma 4 kernels.
pub(crate) const G4_MAX_HD: usize = 512;

/// Per `(head, token)` workgroup: weighted RMS norm of Q and K, unweighted RMS norm of V, NEOX RoPE over the first
/// `n_rot` dims of Q and K (`cos` / `sin` are `[token][n_rot / 2]`), `q` updated in place and K / V written into the
/// cache at `pos + token`. `qkw` is `[q_norm | k_norm]`. Dispatch `(n_qh + 2 * n_kvh, m)`, or `(n_qh, m)` for layers
/// that read a shared cache.
pub(crate) const G4_QKV_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_rot: u32,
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

var<workgroup> hs: array<f32, 512>;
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
        var w: f32 = 1.0;
        if (kind < 2u) {
            w = qkw[kind * hd + d];
        }
        hs[d] = hs[d] * inv * w;
    }
    workgroupBarrier();
    if (kind != 2u) {
        let half = params.n_rot >> 1u;
        for (var i: u32 = tid; i < half; i = i + 128u) {
            let c = cos_tbl[t * half + i];
            let sn = sin_tbl[t * half + i];
            let x0 = hs[i];
            let x1 = hs[half + i];
            hs[i] = x0 * c - x1 * sn;
            hs[half + i] = x1 * c + x0 * sn;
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

pub(crate) fn g4_qkv_sg_wgsl() -> String {
    let mut s = G4_QKV_WGSL.to_string();
    for (from, to) in [
        ("var<workgroup> red: array<f32, 128>;", "var<workgroup> red: array<f32, 32>;"),
        (
            "    @builtin(local_invocation_id) lid: vec3<u32>,\n)",
            "    @builtin(local_invocation_id) lid: vec3<u32>,\n    @builtin(subgroup_size) sg_size: u32,\n    @builtin(subgroup_invocation_id) lane: u32,\n)",
        ),
        (
            "    red[tid] = ss;\n    workgroupBarrier();\n    var s: u32 = 64u;\n    while (s > 0u) {\n        if (tid < s) {\n            red[tid] = red[tid] + red[tid + s];\n        }\n        workgroupBarrier();\n        s = s >> 1u;\n    }\n    let inv = inverseSqrt(red[0] / f32(hd) + params.eps);",
            "    let sg_sum = subgroupAdd(ss);\n    if (lane == 0u) {\n        red[tid / sg_size] = sg_sum;\n    }\n    workgroupBarrier();\n    var tot: f32 = 0.0;\n    let n_sg = (128u + sg_size - 1u) / sg_size;\n    for (var k: u32 = 0u; k < n_sg; k = k + 1u) {\n        tot = tot + red[k];\n    }\n    let inv = inverseSqrt(tot / f32(hd) + params.eps);",
        ),
    ] {
        assert!(s.contains(from), "G4_QKV_WGSL template changed: {from}");
        s = s.replace(from, to);
    }
    s
}

/// Split-KV decode attention for head sizes up to 512 (one workgroup per `(query head, split)`; online softmax over
/// blocks of 128 positions). `K` is read as `vec4`s (8 lanes per cached position), thread `t < hd / 4` owns the four
/// output dims `4t..4t+4` (one `vec4` load of `V` per position). With `direct != 0` it writes the final output,
/// otherwise `[acc (hd) | m | l]` partials for [`G4_ATTN_COMBINE_WGSL`].
pub(crate) const G4_ATTN_SPLIT_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    len: u32,
    k_start: u32,
    scale: f32,
    n_splits: u32,
    chunk: u32,
    direct: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<storage, read_write> part: array<f32>;

var<workgroup> qs: array<vec4<f32>, 128>;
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
    let hd4 = hd / 4u;
    let group = max(params.n_qh / params.n_kvh, 1u);
    let kvh = min(h / group, params.n_kvh - 1u);
    let kvd4 = params.n_kvh * hd4;
    let lo = params.k_start + sp * params.chunk;
    let hi = min(lo + params.chunk, params.len);

    if (t < hd4) {
        qs[t] = q[h * hd4 + t];
    }
    workgroupBarrier();

    let ps = t >> 3u;
    let lane = t & 7u;
    var m: f32 = -3.0e38;
    var l: f32 = 0.0;
    var acc = vec4<f32>(0.0);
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
                let base = (start + pl) * kvd4 + kvh * hd4;
                var d: u32 = lane;
                // Two independent loads per step so their latency overlaps.
                for (; d + 8u < hd4; d = d + 16u) {
                    let k0 = kc[base + d];
                    let k1 = kc[base + d + 8u];
                    partial = partial + dot(qs[d], k0) + dot(qs[d + 8u], k1);
                }
                if (d < hd4) {
                    partial = partial + dot(qs[d], kc[base + d]);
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
        }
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
        acc = acc * corr;
        if (t < hd4) {
            // Four positions per step: the V loads are independent, so their latency overlaps.
            var j: u32 = 0u;
            for (; j + 4u <= n; j = j + 4u) {
                let vb = (start + j) * kvd4 + kvh * hd4 + t;
                let v0 = vc[vb];
                let v1 = vc[vb + kvd4];
                let v2 = vc[vb + 2u * kvd4];
                let v3 = vc[vb + 3u * kvd4];
                acc = acc + (pr[j] * v0 + pr[j + 1u] * v1) + (pr[j + 2u] * v2 + pr[j + 3u] * v3);
            }
            for (; j < n; j = j + 1u) {
                acc = acc + pr[j] * vc[(start + j) * kvd4 + kvh * hd4 + t];
            }
        }
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            l = l + pr[j];
        }
        m = bm;
        workgroupBarrier();
        start = start + 128u;
    }

    if (params.direct != 0u) {
        let inv = 1.0 / max(l, 1.0e-30);
        if (t < hd4) {
            let r = acc * inv;
            let o = h * hd + 4u * t;
            out[o] = r.x;
            out[o + 1u] = r.y;
            out[o + 2u] = r.z;
            out[o + 3u] = r.w;
        }
    } else {
        let pb0 = (h * params.n_splits + sp) * (hd + 2u);
        if (t < hd4) {
            part[pb0 + 4u * t] = acc.x;
            part[pb0 + 4u * t + 1u] = acc.y;
            part[pb0 + 4u * t + 2u] = acc.z;
            part[pb0 + 4u * t + 3u] = acc.w;
        }
        if (t == 0u) {
            part[pb0 + hd] = m;
            part[pb0 + hd + 1u] = l;
        }
    }
}
"#;

/// Log-sum-exp merge of the split-KV partials of one query head.
pub(crate) const G4_ATTN_COMBINE_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    hd: u32,
    n_splits: u32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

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
        out[h * hd + d] = a * inv;
    }
}
"#;

/// `out[t][j] = gelu_tanh(gate[t][j]) * ple[t][il * n_ple + j]`: the per-layer-embedding gate of layer `il`.
pub(crate) const G4_PLE_GATE_WGSL: &str = r#"
struct Params {
    n_ple: u32,
    len: u32,
    row: u32,
    off: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gt: array<f32>;
@group(0) @binding(2) var<storage, read> ple: array<f32>;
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
    let t = i / params.n_ple;
    let j = i - t * params.n_ple;
    let g = gt[i];
    let inner = clamp(0.7978846 * (g + 0.044715 * g * g * g), -15.0, 15.0);
    let gelu = 0.5 * g * (1.0 + tanh(inner));
    out[i] = gelu * ple[t * params.row + params.off + j];
}
"#;

/// Sandwich-norm residual: `x = (x + rms(o) * w_post) * scale`, then `xn = rms(x) * w_next` when `has_next != 0`.
/// One workgroup per row.
pub(crate) const G4_ADD_RMS_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    scale: f32,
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
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < dim; i = i + 256u) {
        let v = o[base + i];
        ss = ss + v * v;
    }
    let inv_o = inverseSqrt(wg_sum(tid, ss) / f32(dim) + params.post_eps);
    var ssx: f32 = 0.0;
    for (var i: u32 = tid; i < dim; i = i + 256u) {
        let nx = (x[base + i] + o[base + i] * inv_o * w_post[i]) * params.scale;
        x[base + i] = nx;
        ssx = ssx + nx * nx;
    }
    if (params.has_next != 0u) {
        let inv = inverseSqrt(wg_sum(tid, ssx) / f32(dim) + params.eps);
        // Every thread re-reads only the elements it wrote itself, so no barrier is needed before this pass.
        for (var i: u32 = tid; i < dim; i = i + 256u) {
            xn[base + i] = x[base + i] * inv * w_next[i];
        }
    }
}
"#;

/// [`G4_ADD_RMS_WGSL`] for `dim % 4 == 0 && dim <= 8192`: every thread issues all of its `vec4` loads up front and keeps
/// the new residual in registers for the normalisation pass (a decode row is one workgroup, so latency dominates).
pub(crate) const G4_ADD_RMS4_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    scale: f32,
    has_next: u32,
    wg_x: u32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> o: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> w_post: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> w_next: array<vec4<f32>>;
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
    var ss: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let idx = tid + k * 256u;
        if (idx < d4) {
            xv[k] = x[b4 + idx];
            ov[k] = o[b4 + idx];
            ss = ss + dot(ov[k], ov[k]);
        } else {
            xv[k] = vec4<f32>(0.0);
            ov[k] = vec4<f32>(0.0);
        }
    }
    let inv_o = inverseSqrt(wg_sum(tid, ss) / f32(params.dim) + params.post_eps);
    var ssx: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let idx = tid + k * 256u;
        if (idx < d4) {
            let nx = (xv[k] + ov[k] * inv_o * w_post[idx]) * params.scale;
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
                xn[b4 + idx] = xv[k] * inv * w_next[idx];
            }
        }
    }
}
"#;

/// Decode-time per-layer-embedding gate (`rows < 8`): recomputes the post-FFN residual `x1 = x + rms(f) * w1` in every
/// workgroup (the residual itself is written by [`G4_ADD_RMS2_WGSL`]) and evaluates four rows of the F32 `inp_gate`
/// weight against it: `out[t][j] = gelu_tanh(x1 . gate[j]) * ple[t][off + j]`. Dispatch `(n_ple / 4, rows)`.
pub(crate) const G4_PLE_IN_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    n_ple: u32,
    eps: f32,
    w_off: u32,
    ple_row: u32,
    ple_off: u32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> f: array<f32>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> w: array<f32>;
@group(0) @binding(5) var<storage, read> ple: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

var<workgroup> red: array<f32, 128>;
var<workgroup> part: array<f32, 512>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = wg.y;
    let j0 = wg.x * 4u;
    let tid = lid.x;
    let dim = params.dim;
    let base = t * dim;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < dim; i = i + 128u) {
        let v = f[base + i];
        ss = ss + v * v;
    }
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
    let inv = inverseSqrt(red[0] / f32(dim) + params.eps);
    var a0: f32 = 0.0;
    var a1: f32 = 0.0;
    var a2: f32 = 0.0;
    var a3: f32 = 0.0;
    for (var i: u32 = tid; i < dim; i = i + 128u) {
        let x1 = x[base + i] + f[base + i] * inv * w1[i];
        a0 = a0 + w[params.w_off + (j0 + 0u) * dim + i] * x1;
        a1 = a1 + w[params.w_off + (j0 + 1u) * dim + i] * x1;
        a2 = a2 + w[params.w_off + (j0 + 2u) * dim + i] * x1;
        a3 = a3 + w[params.w_off + (j0 + 3u) * dim + i] * x1;
    }
    part[tid] = a0;
    part[128u + tid] = a1;
    part[256u + tid] = a2;
    part[384u + tid] = a3;
    workgroupBarrier();
    s = 64u;
    while (s > 0u) {
        if (tid < s) {
            for (var o: u32 = 0u; o < 4u; o = o + 1u) {
                part[o * 128u + tid] = part[o * 128u + tid] + part[o * 128u + tid + s];
            }
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid < 4u) {
        let g = part[tid * 128u];
        let inner = clamp(0.7978846 * (g + 0.044715 * g * g * g), -15.0, 15.0);
        let gelu = 0.5 * g * (1.0 + tanh(inner));
        out[t * params.n_ple + j0 + tid] = gelu * ple[t * params.ple_row + params.ple_off + j0 + tid];
    }
}
"#;

/// Two-sandwich residual of a layer with per-layer embeddings (`dim % 4 == 0`, `dim <= 8192`):
/// `x1 = x + rms(f) * w1; x = (x1 + rms(p) * w2) * scale`, then `xn = rms(x) * w_next` when `has_next != 0`.
pub(crate) const G4_ADD_RMS2_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    scale: f32,
    has_next: u32,
    wg_x: u32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> f: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> w1: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> p: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> w2: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> w_next: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> xn: array<vec4<f32>>;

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
    let d4 = params.dim / 4u;
    let b4 = row * d4;
    var xv: array<vec4<f32>, 8>;
    var fv: array<vec4<f32>, 8>;
    var pv: array<vec4<f32>, 8>;
    var ssf: f32 = 0.0;
    var ssp: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let idx = tid + k * 256u;
        if (idx < d4) {
            xv[k] = x[b4 + idx];
            fv[k] = f[b4 + idx];
            pv[k] = p[b4 + idx];
            ssf = ssf + dot(fv[k], fv[k]);
            ssp = ssp + dot(pv[k], pv[k]);
        } else {
            xv[k] = vec4<f32>(0.0);
            fv[k] = vec4<f32>(0.0);
            pv[k] = vec4<f32>(0.0);
        }
    }
    let inv_f = inverseSqrt(wg_sum(tid, ssf) / f32(params.dim) + params.post_eps);
    let inv_p = inverseSqrt(wg_sum(tid, ssp) / f32(params.dim) + params.post_eps);
    var ssx: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let idx = tid + k * 256u;
        if (idx < d4) {
            let x1 = xv[k] + fv[k] * inv_f * w1[idx];
            let nx = (x1 + pv[k] * inv_p * w2[idx]) * params.scale;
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
                xn[b4 + idx] = xv[k] * inv * w_next[idx];
            }
        }
    }
}
"#;

/// Tiled prefill attention for head sizes up to 512. The V tile is staged 8 keys at a time (instead of 16) so the
/// workgroup memory (about 31 KB) fits the 32 KB limit of Apple and Intel GPUs.
pub(crate) fn g4_attn_prefill_512_wgsl() -> String {
    let mut s = attn_prefill_tiled_wgsl(512);
    for (from, to) in [
        ("array<f32, 8192>", "array<f32, 4096>"),
        ("jc < 64u; jc = jc + 16u", "jc < 64u; jc = jc + 8u"),
        ("idx < 16u * hd", "idx < 8u * hd"),
        ("jj < 16u; jj = jj + 1u", "jj < 8u; jj = jj + 1u"),
    ] {
        assert!(s.contains(from), "attn_tiled template changed: {from}");
        s = s.replace(from, to);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(name: &str, src: &str, subgroups: bool) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        let mut v = if subgroups {
            let mut v =
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::SUBGROUP);
            v.subgroup_stages(naga::valid::ShaderStages::COMPUTE)
                .subgroup_operations(naga::valid::SubgroupOperationSet::all());
            v
        } else {
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        };
        v.validate(&m).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }

    #[test]
    fn g4_qkv_variants_validate() {
        validate("g4-qkv", G4_QKV_WGSL, false);
        validate("g4-qkv-sg", &g4_qkv_sg_wgsl(), true);
    }
}
