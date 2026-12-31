//! Dory2.0 GPU kernels for the resident decode/prefill/verify graph: loop-conditioning FiLM / gate application, the
//! loop-seam state blend and the Gated DeltaProduct input gather. The delta-rule recurrence itself, its conv, L2 norm
//! and gated norm are the extended Gated DeltaNet kernels of `gpu_decode.rs` (`DN_*_WGSL`).
//!
//! The CPU reference is `cpu/dory2.rs`; conditioning vectors (`scale | shift | gate | adapter_gate` per layer and loop,
//! the loop seam vectors, `state_update` bias and `softplus(state_alpha)`) come from the same per-`K` table, uploaded
//! as one storage buffer that the kernels index by float offset.

use anyhow::Result;
use bytemuck::{Pod, Zeroable};

use tllm_gguf::GgmlType;

use super::{Pipes, Rec};
use crate::kquant_shaders::{small_matvec_wgsl, QKind};

/// Pack the three Gated DeltaProduct projections `v [t][m*vd]`, `k [t][m*kd]`, `q [t][kd]` into the conv input
/// `[t][v | k | q]` (`cd = m*vd + m*kd + kd` floats per token).
pub const DP_GATHER_WGSL: &str = r#"
struct Params {
    n_tok: u32,
    nv: u32,
    nk: u32,
    nq: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let cd = p.nv + p.nk + p.nq;
    let t = wg.y;
    let c = wg.x * 256u + lid.x;
    if (c >= cd || t >= p.n_tok) {
        return;
    }
    var x: f32;
    if (c < p.nv) {
        x = v[t * p.nv + c];
    } else if (c < p.nv + p.nk) {
        x = k[t * p.nk + (c - p.nv)];
    } else {
        x = q[t * p.nq + (c - p.nv - p.nk)];
    }
    o[t * cd + c] = x;
}
"#;

/// `y[t][i] = y[t][i] * tab[os + i] + tab[ob + i]` (either term skipped when its offset is `0xffffffff`): the FiLM
/// modulation, the adapter gate and the branch gate of the loop conditioning.
pub const FILM_WGSL: &str = r#"
struct Params {
    len: u32,
    dim: u32,
    os: u32,
    ob: u32,
    wg_x: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> tab: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.len) {
        return;
    }
    let c = i % p.dim;
    var v = y[i];
    if (p.os != 0xffffffffu) {
        v = v * tab[p.os + c];
    }
    if (p.ob != 0xffffffffu) {
        v = v + tab[p.ob + c];
    }
    y[i] = v;
}
"#;

/// Loop-exit state blend: `beta = sigmoid(lin + bias) * alpha_sp;  new = state + beta * (cur - state);
/// state += (new - state) * gate`, i.e. `state += gate * beta * (cur - state)`. `bias` / `alpha_sp` / `gate` are read
/// at `ob` / `oa` / `og` of `tab`; `lin` is first multiplied by `scale` (its projection's NVFP4 tensor scale) and, with
/// `write_x`, the new state is also written back to `cur` (the loop output becomes the next stage's input).
pub const STATE_UPDATE_WGSL: &str = r#"
struct Params {
    len: u32,
    dim: u32,
    ob: u32,
    oa: u32,
    og: u32,
    wg_x: u32,
    scale: f32,
    write_x: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<storage, read_write> cur: array<f32>;
@group(0) @binding(3) var<storage, read> lin: array<f32>;
@group(0) @binding(4) var<storage, read> tab: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.len) {
        return;
    }
    let c = i % p.dim;
    let beta = (1.0 / (1.0 + exp(-(lin[i] * p.scale + tab[p.ob + c])))) * tab[p.oa + c];
    let s = state[i];
    let ns = s + beta * (cur[i] - s);
    let out = s + (ns - s) * tab[p.og + c];
    state[i] = out;
    if (p.write_x != 0u) {
        cur[i] = out;
    }
}
"#;

/// Loop-conditioned pre-norm: `out = rms_norm(x) * w * tab[os + c] + tab[ob + c]` (FiLM folded into the RMSNorm,
/// one workgroup per row; either FiLM term is skipped when its offset is `0xffffffff`).
pub const NORM_FILM_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    wg_x: u32,
    os: u32,
    ob: u32,
    _p0: u32,
    _p1: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> tab: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * p.wg_x + wg.x;
    if (row >= p.n_rows) {
        return;
    }
    let tid = lid.x;
    let base = row * p.dim;
    var ss = 0.0;
    for (var i: u32 = tid; i < p.dim; i = i + 256u) {
        let v = x[base + i];
        ss = ss + v * v;
    }
    red[tid] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            red[tid] = red[tid] + red[tid + s];
        }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(p.dim) + p.eps);
    for (var i: u32 = tid; i < p.dim; i = i + 256u) {
        var v = x[base + i] * inv * w[i];
        if (p.os != 0xffffffffu) {
            v = v * tab[p.os + i];
        }
        if (p.ob != 0xffffffffu) {
            v = v + tab[p.ob + i];
        }
        out[base + i] = v;
    }
}
"#;

/// Gated residual add: `x[i] += o[i] * scale * tab[og + c]` (the branch gate is skipped when `og` is `0xffffffff`;
/// `scale` carries the NVFP4 per-tensor scale of the projection that produced `o`).
pub const GATE_ADD_WGSL: &str = r#"
struct Params {
    len: u32,
    dim: u32,
    og: u32,
    wg_x: u32,
    scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> o: array<f32>;
@group(0) @binding(3) var<storage, read> tab: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.len) {
        return;
    }
    var v = o[i] * p.scale;
    if (p.og != 0xffffffffu) {
        v = v * tab[p.og + (i % p.dim)];
    }
    x[i] = x[i] + v;
}
"#;

/// In-place `a = max(scale * a, 0)^2` (the ungated squared-ReLU MLP, with the up projection's NVFP4 tensor scale).
pub const RELU2_SCALE_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    scale: f32,
    _p0: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.len) {
        return;
    }
    let v = max(a[i] * p.scale, 0.0);
    a[i] = v * v;
}
"#;

/// Loop entry in one dispatch (one workgroup per row). Mode 0 (first loop, fused with the capture of the input block's
/// output): `state = input = x; li = x = 2 x`. Mode 1 (later loops): `li = state + input;
/// x = rms_norm(li) * en * tab[os + c] + tab[ob + c] + input * tab[om + c]` (`om` skipped when `0xffffffff`).
pub const ENTRY_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    os: u32,
    ob: u32,
    om: u32,
    wg_x: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> input: array<f32>;
@group(0) @binding(4) var<storage, read_write> li: array<f32>;
@group(0) @binding(5) var<storage, read> en: array<f32>;
@group(0) @binding(6) var<storage, read> tab: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * p.wg_x + wg.x;
    if (row >= p.n_rows) {
        return;
    }
    let tid = lid.x;
    let base = row * p.dim;
    if (p.mode == 0u) {
        for (var i: u32 = tid; i < p.dim; i = i + 256u) {
            let v = x[base + i];
            state[base + i] = v;
            input[base + i] = v;
            li[base + i] = v + v;
            x[base + i] = v + v;
        }
        return;
    }
    var ss = 0.0;
    for (var i: u32 = tid; i < p.dim; i = i + 256u) {
        let v = state[base + i] + input[base + i];
        li[base + i] = v;
        ss = ss + v * v;
    }
    red[tid] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            red[tid] = red[tid] + red[tid + s];
        }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(p.dim) + p.eps);
    for (var i: u32 = tid; i < p.dim; i = i + 256u) {
        let v = state[base + i] + input[base + i];
        var o = v * inv * en[i] * tab[p.os + i] + tab[p.ob + i];
        if (p.om != 0xffffffffu) {
            o = o + input[base + i] * tab[p.om + i];
        }
        x[base + i] = o;
    }
}
"#;

/// Fused causal conv (+ SiLU), key / query L2 normalization and key Gram matrix of the Gated DeltaProduct mixer.
/// Reads the raw projections `pv [t][m*vd]`, `pk [t][m*kd]`, `pq [t][kd]` (each times its NVFP4 tensor scale) and
/// writes `y [t][v | k_0..k_{m-1} | q]` (normalized keys, query scaled by `dk^-0.5`) plus `gram [t][nk][16]`
/// (`k_a . k_b` at `b (b - 1) / 2 + a`, `k_a . q` at `m (m - 1) / 2 + a`). The conv history lives in registers; the
/// raw inputs of the last `k - 1` tokens go back to `st` (and, with `ck_on`, to checkpoint slot `t + 1`).
/// Workgroups `0..nvwg` convolve 256 value channels each; the next `nk` ones own one key head: `(m + 1) * dk`
/// lanes (`dk` a power of two) convolve its `m` key blocks and the query block and reduce / dot them in shared memory.
pub const GDP_PREP_WGSL: &str = r#"
struct Params {
    ch: u32,
    k: u32,
    n_tok: u32,
    m: u32,
    nk: u32,
    dk: u32,
    vall: u32,
    ck_on: u32,
    nvwg: u32,
    sv: f32,
    sk: f32,
    sq: f32,
    q_scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pv: array<f32>;
@group(0) @binding(2) var<storage, read> pk: array<f32>;
@group(0) @binding(3) var<storage, read> pq: array<f32>;
@group(0) @binding(4) var<storage, read> cw: array<f32>;
@group(0) @binding(5) var<storage, read_write> st: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(7) var<storage, read_write> gram: array<f32>;
@group(0) @binding(8) var<storage, read_write> ck: array<f32>;
var<workgroup> red: array<f32, 256>;
var<workgroup> nrm: array<f32, 256>;

fn conv_tok(c: u32, cur: f32, hs: ptr<function, array<f32, 8>>) -> f32 {
    let hist = p.k - 1u;
    var acc = 0.0;
    for (var j: u32 = 0u; j < hist; j = j + 1u) {
        acc = acc + cw[c * p.k + j] * (*hs)[j];
    }
    acc = acc + cw[c * p.k + hist] * cur;
    for (var j: u32 = 0u; j + 1u < hist; j = j + 1u) {
        (*hs)[j] = (*hs)[j + 1u];
    }
    (*hs)[hist - 1u] = cur;
    return acc / (1.0 + exp(-acc));
}

fn save_ck(c: u32, t: u32, hs: ptr<function, array<f32, 8>>) {
    let hist = p.k - 1u;
    for (var j: u32 = 0u; j < hist; j = j + 1u) {
        ck[(t + 1u) * hist * p.ch + j * p.ch + c] = (*hs)[j];
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let tid = lidv.x;
    let hist = p.k - 1u;
    var hs: array<f32, 8>;
    if (wg.x < p.nvwg) {
        let c = wg.x * 256u + tid;
        if (c >= p.m * p.vall) {
            return;
        }
        for (var j: u32 = 0u; j < hist; j = j + 1u) {
            hs[j] = st[j * p.ch + c];
        }
        for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
            let cur = pv[t * p.m * p.vall + c] * p.sv;
            y[t * p.ch + c] = conv_tok(c, cur, &hs);
            if (p.ck_on != 0u) {
                save_ck(c, t, &hs);
            }
        }
        for (var j: u32 = 0u; j < hist; j = j + 1u) {
            st[j * p.ch + c] = hs[j];
        }
        return;
    }
    let g = wg.x - p.nvwg;
    let dk = p.dk;
    let kd = p.nk * dk;
    let nb = p.m + 1u;
    let is_act = tid < nb * dk;
    let b = tid / dk;
    let l = tid % dk;
    let c = p.m * p.vall + b * kd + g * dk + l;
    if (is_act) {
        for (var j: u32 = 0u; j < hist; j = j + 1u) {
            hs[j] = st[j * p.ch + c];
        }
    }
    let npairs = p.m * (p.m - 1u) / 2u + p.m;
    for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
        var val = 0.0;
        if (is_act) {
            var cur: f32;
            if (b < p.m) {
                cur = pk[t * p.m * kd + b * kd + g * dk + l] * p.sk;
            } else {
                cur = pq[t * kd + g * dk + l] * p.sq;
            }
            val = conv_tok(c, cur, &hs);
            if (p.ck_on != 0u) {
                save_ck(c, t, &hs);
            }
        }
        red[tid] = val * val;
        workgroupBarrier();
        for (var s: u32 = dk >> 1u; s > 0u; s = s >> 1u) {
            if (is_act && l < s) {
                red[tid] = red[tid] + red[tid + s];
            }
            workgroupBarrier();
        }
        if (is_act) {
            var inv = 1.0 / max(sqrt(red[b * dk]), 1e-6);
            if (b == p.m) {
                inv = inv * p.q_scale;
            }
            let nv = val * inv;
            nrm[tid] = nv;
            y[t * p.ch + c] = nv;
        }
        workgroupBarrier();
        if (tid < npairs) {
            var a = 0u;
            var bb = 0u;
            var idx = 0u;
            for (var i: u32 = 1u; i < p.m; i = i + 1u) {
                for (var j: u32 = 0u; j < i; j = j + 1u) {
                    if (idx == tid) {
                        a = j;
                        bb = i;
                    }
                    idx = idx + 1u;
                }
            }
            for (var j: u32 = 0u; j < p.m; j = j + 1u) {
                if (idx == tid) {
                    a = j;
                    bb = p.m;
                }
                idx = idx + 1u;
            }
            var d = 0.0;
            for (var i: u32 = 0u; i < dk; i = i + 1u) {
                d = d + nrm[a * dk + i] * nrm[bb * dk + i];
            }
            gram[(t * p.nk + g) * 16u + tid] = d;
        }
        workgroupBarrier();
    }
    if (is_act) {
        for (var j: u32 = 0u; j < hist; j = j + 1u) {
            st[j * p.ch + c] = hs[j];
        }
    }
}
"#;

/// Gated DeltaProduct recurrence with the Householder steps folded through the key Gram matrix (the server's
/// `dory_gdp_scan`): with `S0 = decay * S`, `kv_a = decay * (S^T k_a) + sum_{b<a} d_b (k_b . k_a)`,
/// `d_a = beta_a (v_a - kv_a)`, `o = decay * (S^T q) + sum_a d_a (k_a . q)` and `S = S0 + sum_a k_a d_a^T`, so one
/// pass over the state yields all `m + 1` dot products and one more applies the update. One workgroup per
/// `(value head, 32-column tile)`: 4 row groups of `dk / 4` state rows live in registers; the tokens' keys / query
/// are staged through a 3-deep shared ring one token ahead and the partial dots through a double-buffered
/// reduction buffer, so the token loop needs one barrier per token. Requires `dk <= 128`, `dk % 4 == 0`,
/// `dv % 32 == 0`, `m <= 4`. Gates read the raw `alpha` / `beta` projections (times their NVFP4 scales `sa` / `sb`).
pub const GDP_SCAN_WGSL: &str = r#"
struct Params {
    dk: u32,
    dv: u32,
    nk: u32,
    nv: u32,
    n_tok: u32,
    m: u32,
    cd: u32,
    ck_on: u32,
    sa: f32,
    sb: f32,
    _p0: u32,
    _p1: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cv: array<f32>;
@group(0) @binding(2) var<storage, read> gram: array<f32>;
@group(0) @binding(3) var<storage, read> alpha: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read> adt: array<f32>;
@group(0) @binding(6) var<storage, read_write> state: array<f32>;
@group(0) @binding(7) var<storage, read_write> o: array<f32>;
@group(0) @binding(8) var<storage, read_write> ck: array<f32>;

// Ring slot = 5 blocks of up to 128 floats: key blocks 0..3 and the query at block 4.
var<workgroup> kq: array<f32, 1920>;
var<workgroup> red: array<f32, 1280>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let lid = lidv.x;
    let dk = p.dk;
    let dv = p.dv;
    let m = p.m;
    let tiles = dv / 32u;
    let n = wg.x / tiles;
    let lc = lid & 31u;
    let rg = lid >> 5u;
    let j = (wg.x % tiles) * 32u + lc;
    let group = max(p.nv / p.nk, 1u);
    let kh = min(n / group, p.nk - 1u);
    let rows = dk / 4u;
    let r0 = rg * rows;
    let sbase = n * dk * dv;
    let total = p.nv * dk * dv;
    let vall = p.nv * dv;
    let kd = p.nk * dk;
    let an = adt[n];
    let dtb = adt[p.nv + n];
    var st: array<f32, 32>;
    for (var i: u32 = 0u; i < rows; i = i + 1u) {
        st[i] = state[sbase + (r0 + i) * dv + j];
    }
    let nblk = m + 1u;
    for (var i: u32 = lid; i < nblk * dk; i = i + 128u) {
        let b = i / dk;
        let l = i % dk;
        let sb = select(b, 4u, b == m);
        kq[sb * 128u + l] = cv[m * vall + b * kd + kh * dk + l];
    }
    var vn = vec4<f32>(0.0);
    for (var s: u32 = 0u; s < m; s = s + 1u) {
        vn[s] = cv[s * vall + n * dv + j];
    }
    workgroupBarrier();
    let np = m * (m - 1u) / 2u;
    for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
        let vc = vn;
        if (t + 1u < p.n_tok) {
            let nb = ((t + 1u) % 3u) * 640u;
            let rb = (t + 1u) * p.cd;
            for (var i: u32 = lid; i < nblk * dk; i = i + 128u) {
                let b = i / dk;
                let l = i % dk;
                let sb = select(b, 4u, b == m);
                kq[nb + sb * 128u + l] = cv[rb + m * vall + b * kd + kh * dk + l];
            }
            for (var s: u32 = 0u; s < m; s = s + 1u) {
                vn[s] = cv[rb + s * vall + n * dv + j];
            }
        }
        let xa = alpha[t * p.nv + n] * p.sa + dtb;
        let sp = select(log(1.0 + exp(xa)), xa, xa > 20.0);
        let decay = exp(an * sp);
        var bt = vec4<f32>(0.0);
        for (var s: u32 = 0u; s < m; s = s + 1u) {
            bt[s] = 1.0 / (1.0 + exp(-(beta[t * m * p.nv + s * p.nv + n] * p.sb)));
        }
        let gb = (t * p.nk + kh) * 16u;
        var acc4 = vec4<f32>(0.0);
        var accq = 0.0;
        let cb = (t % 3u) * 640u;
        for (var i: u32 = 0u; i < rows; i = i + 1u) {
            let sv = st[i];
            let r = r0 + i;
            acc4 = acc4 + sv * vec4<f32>(kq[cb + r], kq[cb + 128u + r], kq[cb + 256u + r], kq[cb + 384u + r]);
            accq = accq + sv * kq[cb + 512u + r];
        }
        let rb2 = (t & 1u) * 640u;
        let ro = rb2 + lid * 5u;
        red[ro] = acc4.x;
        red[ro + 1u] = acc4.y;
        red[ro + 2u] = acc4.z;
        red[ro + 3u] = acc4.w;
        red[ro + 4u] = accq;
        workgroupBarrier();
        var dots = vec4<f32>(0.0);
        var dq = 0.0;
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            let q0 = rb2 + (lc + 32u * r) * 5u;
            dots = dots + vec4<f32>(red[q0], red[q0 + 1u], red[q0 + 2u], red[q0 + 3u]);
            dq = dq + red[q0 + 4u];
        }
        var d = vec4<f32>(0.0);
        for (var a: u32 = 0u; a < m; a = a + 1u) {
            var kv = decay * dots[a];
            for (var b: u32 = 0u; b < a; b = b + 1u) {
                kv = kv + d[b] * gram[gb + a * (a - 1u) / 2u + b];
            }
            d[a] = bt[a] * (vc[a] - kv);
        }
        var oo = decay * dq;
        for (var a: u32 = 0u; a < m; a = a + 1u) {
            oo = oo + d[a] * gram[gb + np + a];
        }
        for (var i: u32 = 0u; i < rows; i = i + 1u) {
            let r = r0 + i;
            st[i] = decay * st[i] + dot(d, vec4<f32>(kq[cb + r], kq[cb + 128u + r], kq[cb + 256u + r], kq[cb + 384u + r]));
        }
        if (rg == 0u) {
            o[t * vall + n * dv + j] = oo;
        }
        if (p.ck_on != 0u) {
            for (var i: u32 = 0u; i < rows; i = i + 1u) {
                ck[(t + 1u) * total + sbase + (r0 + i) * dv + j] = st[i];
            }
        }
    }
    for (var i: u32 = 0u; i < rows; i = i + 1u) {
        state[sbase + (r0 + i) * dv + j] = st[i];
    }
}
"#;

/// Gated group RMSNorm of the Gated DeltaProduct mixer (`DN_GATED_NORM_WGSL` mode 1 with the NVFP4 tensor scale `zs`
/// of the gate projection folded in): `y = w[group * d + i] * rms_norm(o * silu(zs * z))` per `(token, key-head group)`.
pub const GDP_GNORM_WGSL: &str = r#"
struct Params {
    d: u32,
    ng: u32,
    eps: f32,
    zs: f32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> o: array<f32>;
@group(0) @binding(2) var<storage, read> z: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = wg.x * p.d;
    let wo = (wg.x % p.ng) * p.d;
    var ss = 0.0;
    for (var i: u32 = lid.x; i < p.d; i = i + 128u) {
        let zv = z[base + i] * p.zs;
        let v = o[base + i] * (zv / (1.0 + exp(-zv)));
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            red[lid.x] = red[lid.x] + red[lid.x + s];
        }
        workgroupBarrier();
    }
    let r = 1.0 / sqrt(red[0] / f32(p.d) + p.eps);
    for (var i: u32 = lid.x; i < p.d; i = i + 128u) {
        let zv = z[base + i] * p.zs;
        y[base + i] = w[wo + i] * (o[base + i] * (zv / (1.0 + exp(-zv)))) * r;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GatherParams {
    n_tok: u32,
    nv: u32,
    nk: u32,
    nq: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FilmParams {
    len: u32,
    dim: u32,
    os: u32,
    ob: u32,
    wg_x: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StateParams {
    len: u32,
    dim: u32,
    ob: u32,
    oa: u32,
    og: u32,
    wg_x: u32,
    scale: f32,
    write_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormFilmParams {
    n_rows: u32,
    dim: u32,
    eps: f32,
    wg_x: u32,
    os: u32,
    ob: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GateAddParams {
    len: u32,
    dim: u32,
    og: u32,
    wg_x: u32,
    scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Relu2Params {
    len: u32,
    wg_x: u32,
    scale: f32,
    _p0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EntryParams {
    n_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    os: u32,
    ob: u32,
    om: u32,
    wg_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrepParams {
    ch: u32,
    k: u32,
    n_tok: u32,
    m: u32,
    nk: u32,
    dk: u32,
    vall: u32,
    ck_on: u32,
    nvwg: u32,
    sv: f32,
    sk: f32,
    sq: f32,
    q_scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScanParams {
    dk: u32,
    dv: u32,
    nk: u32,
    nv: u32,
    n_tok: u32,
    m: u32,
    cd: u32,
    ck_on: u32,
    sa: f32,
    sb: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AdapterParams {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    w_off: u32,
    og: u32,
    add: u32,
    scale: f32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GnormParams {
    d: u32,
    ng: u32,
    eps: f32,
    zs: f32,
}

/// Geometry of one Gated DeltaProduct mixer for the fused conv / scan kernels.
#[derive(Clone, Copy)]
pub(super) struct GdpGeom {
    pub nk: usize,
    pub nv: usize,
    pub dk: usize,
    pub dv: usize,
    pub m: usize,
    pub d_conv: usize,
}

impl GdpGeom {
    pub(super) fn conv_dim(&self) -> usize {
        self.m * self.nv * self.dv + (self.m + 1) * self.nk * self.dk
    }

    /// Whether the fused prep / scan kernels cover this shape (otherwise the generic DeltaNet kernels run).
    pub(super) fn fused_ok(&self, has_conv_bias: bool) -> bool {
        !has_conv_bias
            && (1..=4).contains(&self.m)
            && self.dk.is_power_of_two()
            && (4..=128).contains(&self.dk)
            && (self.m + 1) * self.dk <= 256
            && self.dv.is_multiple_of(32)
            && (2..=8).contains(&self.d_conv)
            && self.nk > 0
            && self.nv > 0
    }
}

/// NVFP4 per-tensor output scales of the six Gated DeltaProduct projections.
#[derive(Clone, Copy)]
pub(super) struct GdpScales {
    pub v: f32,
    pub k: f32,
    pub q: f32,
    pub z: f32,
    pub a: f32,
    pub b: f32,
}

/// "No term" offset of [`FILM_WGSL`].
pub(super) const NONE: u32 = u32::MAX;

/// Quant types the fused small-matrix projection (`small_matvec_wgsl`) is built for.
const ADAPTER_KINDS: [(GgmlType, QKind); 7] = [
    (GgmlType::NVFP4, QKind::NVFP4),
    (GgmlType::BF16, QKind::BF16),
    (GgmlType::F16, QKind::F16),
    (GgmlType::Q8_0, QKind::Q8_0),
    (GgmlType::Q4K, QKind::Q4K),
    (GgmlType::Q5K, QKind::Q5K),
    (GgmlType::Q6K, QKind::Q6K),
];

pub(super) struct DoryPipes {
    gather: wgpu::ComputePipeline,
    film: wgpu::ComputePipeline,
    state: wgpu::ComputePipeline,
    norm_film: wgpu::ComputePipeline,
    gate_add: wgpu::ComputePipeline,
    relu2s: wgpu::ComputePipeline,
    entry: wgpu::ComputePipeline,
    prep: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    gnorm: wgpu::ComputePipeline,
    adapter: Vec<(GgmlType, wgpu::ComputePipeline)>,
    l_adapter: wgpu::BindGroupLayout,
    l_norm_film: wgpu::BindGroupLayout,
    l_gate_add: wgpu::BindGroupLayout,
    l_relu2s: wgpu::BindGroupLayout,
    l_entry: wgpu::BindGroupLayout,
    l_prep: wgpu::BindGroupLayout,
    l_scan: wgpu::BindGroupLayout,
    l_gnorm: wgpu::BindGroupLayout,
    l_gather: wgpu::BindGroupLayout,
    l_film: wgpu::BindGroupLayout,
    l_state: wgpu::BindGroupLayout,
}

impl DoryPipes {
    /// Register the kernel names the profiler reports (`group/kernel`, keyed by pipeline address).
    pub(super) fn names(&self, out: &mut std::collections::HashMap<usize, String>) {
        let mut add = |p: &wgpu::ComputePipeline, n: &str| {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        };
        add(&self.gather, "gdp/gather");
        add(&self.film, "loop/film");
        add(&self.state, "loop/state_update");
        add(&self.norm_film, "loop/norm_film");
        add(&self.gate_add, "loop/gate_add");
        add(&self.relu2s, "mlp/relu2_scale");
        add(&self.entry, "loop/entry");
        add(&self.prep, "gdp/conv_l2_gram");
        add(&self.scan, "gdp/scan");
        add(&self.gnorm, "gdp/gnorm");
        for (ty, p) in &self.adapter {
            add(p, &format!("loop/adapter_{ty:?}"));
        }
    }

    pub(super) fn new(device: &wgpu::Device, p: &Pipes) -> Self {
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
        let uni = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let make = |label: &str, wgsl: &str, l: &wgpu::BindGroupLayout| {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) },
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
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let _ = p;
        let l_gather = layout("dory-gather", &[uni, sto(1, true), sto(2, true), sto(3, true), sto(4, false)]);
        let l_film = layout("dory-film", &[uni, sto(1, false), sto(2, true)]);
        let l_state = layout("dory-state", &[uni, sto(1, false), sto(2, false), sto(3, true), sto(4, true)]);
        let l_norm_film = layout("dory-norm-film", &[uni, sto(1, true), sto(2, true), sto(3, true), sto(4, false)]);
        let l_gate_add = layout("dory-gate-add", &[uni, sto(1, false), sto(2, true), sto(3, true)]);
        let l_relu2s = layout("dory-relu2s", &[uni, sto(1, false)]);
        let l_entry = layout(
            "dory-entry",
            &[uni, sto(1, false), sto(2, false), sto(3, false), sto(4, false), sto(5, true), sto(6, true)],
        );
        let l_prep = layout(
            "dory-prep",
            &[
                uni,
                sto(1, true),
                sto(2, true),
                sto(3, true),
                sto(4, true),
                sto(5, false),
                sto(6, false),
                sto(7, false),
                sto(8, false),
            ],
        );
        let l_scan = layout(
            "dory-scan",
            &[
                uni,
                sto(1, true),
                sto(2, true),
                sto(3, true),
                sto(4, true),
                sto(5, true),
                sto(6, false),
                sto(7, false),
                sto(8, false),
            ],
        );
        let l_adapter = layout("dory-adapter", &[uni, sto(1, true), sto(2, true), sto(3, true), sto(4, false)]);
        let l_gnorm = layout("dory-gnorm", &[uni, sto(1, true), sto(2, true), sto(3, true), sto(4, false)]);
        Self {
            norm_film: make("dory-norm-film", NORM_FILM_WGSL, &l_norm_film),
            gate_add: make("dory-gate-add", GATE_ADD_WGSL, &l_gate_add),
            relu2s: make("dory-relu2s", RELU2_SCALE_WGSL, &l_relu2s),
            entry: make("dory-entry", ENTRY_WGSL, &l_entry),
            prep: make("dory-prep", GDP_PREP_WGSL, &l_prep),
            scan: make("dory-scan", GDP_SCAN_WGSL, &l_scan),
            gnorm: make("dory-gnorm", GDP_GNORM_WGSL, &l_gnorm),
            adapter: ADAPTER_KINDS
                .iter()
                .map(|&(ty, kind)| (ty, make("dory-adapter", &small_matvec_wgsl(kind), &l_adapter)))
                .collect(),
            l_adapter,
            l_norm_film,
            l_gate_add,
            l_relu2s,
            l_entry,
            l_prep,
            l_scan,
            l_gnorm,
            gather: make("dory-gather", DP_GATHER_WGSL, &l_gather),
            film: make("dory-film", FILM_WGSL, &l_film),
            state: make("dory-state", STATE_UPDATE_WGSL, &l_state),
            l_gather,
            l_film,
            l_state,
        }
    }

    /// `[v | k | q]` gather for `n_tok` tokens (`nv`, `nk`, `nq` floats per token of each part).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gather(
        &self,
        r: &mut Rec,
        v: &wgpu::Buffer,
        k: &wgpu::Buffer,
        q: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_tok: usize,
        dims: (usize, usize, usize),
    ) -> Result<()> {
        let (nv, nk, nq) = dims;
        let prm = GatherParams { n_tok: n_tok as u32, nv: nv as u32, nk: nk as u32, nq: nq as u32 };
        let cd = (nv + nk + nq) as u32;
        r.dispatch(
            &self.gather,
            &self.l_gather,
            &[v, k, q, out],
            bytemuck::bytes_of(&prm),
            (cd.div_ceil(256), n_tok as u32, 1),
        )
    }

    /// `y = y * tab[os..] + tab[ob..]` over `rows` rows of `dim` floats.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn film(
        &self,
        r: &mut Rec,
        y: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        os: Option<usize>,
        ob: Option<usize>,
    ) -> Result<()> {
        let len = rows * dim;
        let g = r.elem_groups(len);
        let prm = FilmParams {
            len: len as u32,
            dim: dim as u32,
            os: os.map_or(NONE, |o| o as u32),
            ob: ob.map_or(NONE, |o| o as u32),
            wg_x: g.0,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        r.dispatch(&self.film, &self.l_film, &[y, tab], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// The loop-exit blend (see [`STATE_UPDATE_WGSL`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn state_update(
        &self,
        r: &mut Rec,
        state: &wgpu::Buffer,
        cur: &wgpu::Buffer,
        lin: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        offs: (usize, usize, usize),
        scale: f32,
        write_x: bool,
    ) -> Result<()> {
        let len = rows * dim;
        let g = r.elem_groups(len);
        let prm = StateParams {
            len: len as u32,
            dim: dim as u32,
            ob: offs.0 as u32,
            oa: offs.1 as u32,
            og: offs.2 as u32,
            wg_x: g.0,
            scale,
            write_x: u32::from(write_x),
        };
        r.dispatch(&self.state, &self.l_state, &[state, cur, lin, tab], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// `out = rms_norm(x) * w * tab[os..] + tab[ob..]` over `rows` rows (loop-conditioned pre-norm in one dispatch).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn norm_film(
        &self,
        r: &mut Rec,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        offs: (usize, usize),
    ) -> Result<()> {
        let (gx, gy) = super::tiled_workgroups(rows as u32, r.max_wg);
        let prm = NormFilmParams {
            n_rows: rows as u32,
            dim: dim as u32,
            eps,
            wg_x: gx,
            os: offs.0 as u32,
            ob: offs.1 as u32,
            _p0: 0,
            _p1: 0,
        };
        r.dispatch(&self.norm_film, &self.l_norm_film, &[x, w, tab, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    /// `x += o * scale * tab[og..]` (`og = None`: no branch gate).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gate_add(
        &self,
        r: &mut Rec,
        x: &wgpu::Buffer,
        o: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        og: Option<usize>,
        scale: f32,
    ) -> Result<()> {
        let len = rows * dim;
        let g = r.elem_groups(len);
        let prm = GateAddParams {
            len: len as u32,
            dim: dim as u32,
            og: og.map_or(NONE, |o| o as u32),
            wg_x: g.0,
            scale,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        r.dispatch(&self.gate_add, &self.l_gate_add, &[x, o, tab], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// In-place `a = max(scale * a, 0)^2`.
    pub(super) fn relu2_scale(&self, r: &mut Rec, a: &wgpu::Buffer, len: usize, scale: f32) -> Result<()> {
        let g = r.elem_groups(len);
        let prm = Relu2Params { len: len as u32, wg_x: g.0, scale, _p0: 0 };
        r.dispatch(&self.relu2s, &self.l_relu2s, &[a], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// Loop entry. `first`: capture `x` as state and input and start loop 0 (`x = li = 2x`); otherwise build the
    /// loop input `state + input` into `li` and the FiLM-conditioned, input-mixed `x` of loop `k > 0`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn entry(
        &self,
        r: &mut Rec,
        bufs: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        en: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        first: bool,
        offs: (usize, usize, Option<usize>),
    ) -> Result<()> {
        let (gx, gy) = super::tiled_workgroups(rows as u32, r.max_wg);
        let prm = EntryParams {
            n_rows: rows as u32,
            dim: dim as u32,
            eps,
            mode: u32::from(!first),
            os: offs.0 as u32,
            ob: offs.1 as u32,
            om: offs.2.map_or(NONE, |o| o as u32),
            wg_x: gx,
        };
        let (x, state, input, li) = bufs;
        r.dispatch(&self.entry, &self.l_entry, &[x, state, input, li, en, tab], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    /// Fused conv + L2 + Gram of the Gated DeltaProduct mixer (see [`GDP_PREP_WGSL`]); `proj` = raw `(v, k, q)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdp_prep(
        &self,
        r: &mut Rec,
        g: &GdpGeom,
        proj: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        conv_w: &wgpu::Buffer,
        st_conv: &wgpu::Buffer,
        out: &wgpu::Buffer,
        gram: &wgpu::Buffer,
        ck: Option<&wgpu::Buffer>,
        dummy: &wgpu::Buffer,
        n_tok: usize,
        scales: &GdpScales,
    ) -> Result<()> {
        let vall = g.nv * g.dv;
        let nvwg = (g.m * vall).div_ceil(256);
        let prm = PrepParams {
            ch: g.conv_dim() as u32,
            k: g.d_conv as u32,
            n_tok: n_tok as u32,
            m: g.m as u32,
            nk: g.nk as u32,
            dk: g.dk as u32,
            vall: vall as u32,
            ck_on: u32::from(ck.is_some()),
            nvwg: nvwg as u32,
            sv: scales.v,
            sk: scales.k,
            sq: scales.q,
            q_scale: 1.0 / (g.dk as f32).sqrt(),
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        r.dispatch(
            &self.prep,
            &self.l_prep,
            &[proj.0, proj.1, proj.2, conv_w, st_conv, out, gram, ck.unwrap_or(dummy)],
            bytemuck::bytes_of(&prm),
            ((nvwg + g.nk) as u32, 1, 1),
        )
    }

    /// Gram-folded recurrence (see [`GDP_SCAN_WGSL`]); `bufs` = `(cv, gram, alpha, beta, a/dt, state, out)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdp_scan(
        &self,
        r: &mut Rec,
        g: &GdpGeom,
        bufs: [&wgpu::Buffer; 7],
        ck: Option<&wgpu::Buffer>,
        dummy: &wgpu::Buffer,
        n_tok: usize,
        scales: &GdpScales,
    ) -> Result<()> {
        let prm = ScanParams {
            dk: g.dk as u32,
            dv: g.dv as u32,
            nk: g.nk as u32,
            nv: g.nv as u32,
            n_tok: n_tok as u32,
            m: g.m as u32,
            cd: g.conv_dim() as u32,
            ck_on: u32::from(ck.is_some()),
            sa: scales.a,
            sb: scales.b,
            _p0: 0,
            _p1: 0,
        };
        let [cv, gram, alpha, beta, adt, state, o] = bufs;
        r.dispatch(
            &self.scan,
            &self.l_scan,
            &[cv, gram, alpha, beta, adt, state, o, ck.unwrap_or(dummy)],
            bytemuck::bytes_of(&prm),
            ((g.nv * (g.dv / 32)) as u32, 1, 1),
        )
    }

    /// Gated group RMSNorm with the gate projection's NVFP4 scale folded in.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdp_gnorm(
        &self,
        r: &mut Rec,
        o: &wgpu::Buffer,
        z: &wgpu::Buffer,
        w: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: usize,
        groups: usize,
        d: usize,
        eps: f32,
        zs: f32,
    ) -> Result<()> {
        let prm = GnormParams { d: d as u32, ng: groups as u32, eps, zs };
        r.dispatch(&self.gnorm, &self.l_gnorm, &[o, z, w, y], bytemuck::bytes_of(&prm), ((rows * groups) as u32, 1, 1))
    }

    /// Whether [`Self::adapter_mv`] has a kernel for `ty`.
    pub(super) fn has_adapter(&self, ty: GgmlType) -> bool {
        self.adapter.iter().any(|(t, _)| *t == ty)
    }

    /// Fused small-batch (`rows <= 4`) projection with epilogue (see [`small_matvec_wgsl`]); `w` is the weight's
    /// single chunk of type `ty`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn adapter_mv(
        &self,
        r: &mut Rec,
        ty: GgmlType,
        w: &crate::wview::WeightView,
        x: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        out: &wgpu::Buffer,
        dims: (usize, usize, usize),
        og: Option<usize>,
        add: bool,
        scale: f32,
    ) -> Result<()> {
        let Some((_, pipe)) = self.adapter.iter().find(|(t, _)| *t == ty) else {
            anyhow::bail!("no adapter kernel for {ty:?}");
        };
        let (n_in, n_out, rows) = dims;
        let prm = AdapterParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: rows as u32,
            w_off: crate::wview::AsWeight::w_off(w),
            og: og.map_or(NONE, |o| o as u32),
            add: u32::from(add),
            scale,
            _p1: 0,
        };
        r.dispatch(
            pipe,
            &self.l_adapter,
            &[x, w, tab, out],
            bytemuck::bytes_of(&prm),
            ((n_out as u32).div_ceil(2), 1, 1),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dory_kernels_parse_and_validate_with_naga() {
        for (name, src) in [
            ("DP_GATHER_WGSL", DP_GATHER_WGSL),
            ("FILM_WGSL", FILM_WGSL),
            ("STATE_UPDATE_WGSL", STATE_UPDATE_WGSL),
            ("NORM_FILM_WGSL", NORM_FILM_WGSL),
            ("GATE_ADD_WGSL", GATE_ADD_WGSL),
            ("RELU2_SCALE_WGSL", RELU2_SCALE_WGSL),
            ("ENTRY_WGSL", ENTRY_WGSL),
            ("GDP_PREP_WGSL", GDP_PREP_WGSL),
            ("GDP_SCAN_WGSL", GDP_SCAN_WGSL),
            ("GDP_GNORM_WGSL", GDP_GNORM_WGSL),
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

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn readback(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, n: usize) -> Vec<f32> {
        let st = super::super::staging_buf(device, "rb", n);
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(b, 0, &st, 0, (n * 4) as u64);
        queue.submit([enc.finish()]);
        let sl = st.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let v: Vec<f32> = bytemuck::cast_slice(&sl.get_mapped_range()).to_vec();
        v
    }

    /// The fused small-matrix projection (adapter kernels) equals the generic matvec plus its epilogue for every
    /// supported quant type, with and without the gate / accumulate terms.
    #[test]
    fn adapter_small_matvec_matches_generic_matvec() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let (_, device, queue) = crate::device::open_device(None).unwrap();
        let p = Pipes::new(&device);
        let dp = DoryPipes::new(&device, &p);
        let generic = crate::shaders::WgpuComputePipelines::compile_with(&device, false);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("p"),
            size: super::super::PARAM_SLOT * 8,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut rng = Lcg(5);
        for (ty, row_bytes_fn) in [
            (GgmlType::NVFP4, (|n: usize| n / 64 * 36) as fn(usize) -> usize),
            (GgmlType::BF16, |n| n * 2),
            (GgmlType::Q8_0, |n| n / 32 * 34),
        ] {
            for &(n_in, n_out) in &[(256usize, 96usize), (3072, 33), (256, 3072)] {
                for rows in 1..=4usize {
                    let rb = row_bytes_fn(n_in);
                    let mut w = vec![0u8; rb * n_out];
                    for b in w.iter_mut() {
                        *b = (rng.next().to_bits() >> 8) as u8;
                    }
                    // Keep every block scale finite: NVFP4 UE4M3 bytes at each block's first 4 bytes, f16 / bf16 exponents.
                    match ty {
                        GgmlType::NVFP4 => {
                            for blk in w.chunks_mut(36) {
                                for s in &mut blk[..4] {
                                    *s = 0x20 + (*s & 7);
                                }
                            }
                        }
                        GgmlType::BF16 => {
                            for pair in w.chunks_mut(2) {
                                pair[1] = (pair[1] & 0x3f) | 0x20 & 0x7f;
                                pair[1] &= 0x7f;
                            }
                        }
                        GgmlType::Q8_0 => {
                            for blk in w.chunks_mut(34) {
                                let d = half::f16::from_f32(0.01 + 0.001 * (blk[3] & 7) as f32).to_bits().to_le_bytes();
                                blk[0] = d[0];
                                blk[1] = d[1];
                            }
                        }
                        _ => {}
                    }
                    let wbuf = crate::shaders::upload_packed_weight(&device, "w", &w);
                    let x: Vec<f32> = (0..rows * n_in).map(|_| rng.next()).collect();
                    let tab: Vec<f32> = (0..n_out + 8).map(|_| rng.next()).collect();
                    let base: Vec<f32> = (0..rows * n_out).map(|_| rng.next()).collect();
                    let want = generic.matmul_packed(&device, &queue, ty, &wbuf, &x, n_in, n_out, rows).unwrap();
                    let mk = |d: &[f32]| {
                        let b = super::super::scratch_buf(&device, "t", d.len().max(4));
                        queue.write_buffer(&b, 0, bytemuck::cast_slice(d));
                        b
                    };
                    let view = crate::wview::WeightView::whole(wbuf.clone());
                    for (og, add, scale) in [(None, false, 1.0f32), (Some(3usize), true, 0.37)] {
                        let (bx, btab, bout) = (mk(&x), mk(&tab), mk(&base));
                        let mut enc = device.create_command_encoder(&Default::default());
                        {
                            let pass = enc.begin_compute_pass(&Default::default()).forget_lifetime();
                            let mut r = Rec {
                                device: &device,
                                queue: &queue,
                                params: &params,
                                pass: Some(pass),
                                slot: 0,
                                max_wg: 65535,
                                enc: None,
                                timer: None,
                            };
                            dp.adapter_mv(&mut r, ty, &view, &bx, &btab, &bout, (n_in, n_out, rows), og, add, scale)
                                .unwrap();
                        }
                        queue.submit([enc.finish()]);
                        let got = readback(&device, &queue, &bout, rows * n_out);
                        for r in 0..rows {
                            for o in 0..n_out {
                                let g = og.map_or(1.0, |c| tab[c + o]);
                                let e = want[r * n_out + o] * scale * g + if add { base[r * n_out + o] } else { 0.0 };
                                let v = got[r * n_out + o];
                                assert!(
                                    (e - v).abs() <= 2e-3 * (1.0 + e.abs()),
                                    "{ty:?} n_in={n_in} n_out={n_out} rows={rows} og={og:?} [{r}][{o}]: want {e} got {v}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The fused conv + L2 + Gram prep and Gram-folded scan equal the generic gather -> conv -> L2 -> step chain
    /// (outputs, carried conv / delta state and per-token checkpoints) over several geometries and token counts.
    #[test]
    fn fused_gdp_prep_scan_matches_generic_deltanet_chain() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let (_, device, queue) = crate::device::open_device(None).unwrap();
        let p = Pipes::new(&device);
        let dp = DoryPipes::new(&device, &p);
        let mk = |d: &[f32]| {
            let b = super::super::scratch_buf(&device, "t", d.len().max(4));
            queue.write_buffer(&b, 0, bytemuck::cast_slice(d));
            b
        };
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("p"),
            size: super::super::PARAM_SLOT * 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let worst = std::cell::Cell::new(0f32);
        // (nk, nv, dk, dv, m)
        for &(nk, nv, dk, dv, mh) in &[
            (2usize, 4usize, 16usize, 32usize, 3usize),
            (2, 8, 64, 32, 3),
            (4, 8, 32, 64, 2),
            (1, 2, 16, 32, 1),
            (2, 4, 32, 32, 4),
        ] {
            for n_tok in [1usize, 2, 5, 13] {
                for ck_on in [false, true] {
                    let mut rng = Lcg(77 + (nk * 31 + dk + n_tok) as u64);
                    let (vd, kd) = (nv * dv, nk * dk);
                    let cd = mh * vd + (mh + 1) * kd;
                    let hist = 3usize;
                    let kk = hist + 1;
                    let sc = GdpScales { v: 0.7, k: 1.3, q: 0.9, z: 1.0, a: 1.1, b: 0.8 };
                    let pv: Vec<f32> = (0..n_tok * mh * vd).map(|_| rng.next()).collect();
                    let pk: Vec<f32> = (0..n_tok * mh * kd).map(|_| rng.next()).collect();
                    let pq: Vec<f32> = (0..n_tok * kd).map(|_| rng.next()).collect();
                    let cw: Vec<f32> = (0..cd * kk).map(|_| rng.next() * 0.5).collect();
                    let conv0: Vec<f32> = (0..hist * cd).map(|_| rng.next()).collect();
                    let s0: Vec<f32> = (0..nv * dk * dv).map(|_| rng.next() * 0.3).collect();
                    let alpha: Vec<f32> = (0..n_tok * nv).map(|_| rng.next()).collect();
                    let beta: Vec<f32> = (0..n_tok * mh * nv).map(|_| rng.next() * 2.0).collect();
                    let mut adt = vec![0f32; 2 * nv];
                    for h in 0..nv {
                        adt[h] = -(0.1 + (rng.next() * 0.5 + 0.5));
                        adt[nv + h] = rng.next();
                    }
                    let ck_floats_s = (n_tok + 1) * nv * dk * dv;
                    let ck_floats_c = (n_tok + 1) * hist * cd;
                    let run = |fused: bool| {
                        let (bv, bk, bq) = (mk(&pv), mk(&pk), mk(&pq));
                        let (bcw, bst, bs, badt) = (mk(&cw), mk(&conv0), mk(&s0), mk(&adt));
                        let (ba, bb) = (mk(&alpha), mk(&beta));
                        let bc = mk(&vec![0f32; n_tok * cd]);
                        let bo = mk(&vec![0f32; n_tok * vd]);
                        let bgram = mk(&vec![0f32; n_tok * nk * 16]);
                        let bckc = mk(&vec![0f32; ck_floats_c]);
                        let bcks = mk(&vec![0f32; ck_floats_s]);
                        let bdummy = mk(&[0f32; 4]);
                        let mut enc = device.create_command_encoder(&Default::default());
                        {
                            let pass = enc.begin_compute_pass(&Default::default()).forget_lifetime();
                            let mut r = Rec {
                                device: &device,
                                queue: &queue,
                                params: &params,
                                pass: Some(pass),
                                slot: 0,
                                max_wg: 65535,
                                enc: None,
                                timer: None,
                            };
                            let geom = GdpGeom { nk, nv, dk, dv, m: mh, d_conv: kk };
                            if fused {
                                dp.gdp_prep(
                                    &mut r,
                                    &geom,
                                    (&bv, &bk, &bq),
                                    &bcw,
                                    &bst,
                                    &bc,
                                    &bgram,
                                    ck_on.then_some(&bckc),
                                    &bdummy,
                                    n_tok,
                                    &sc,
                                )
                                .unwrap();
                                dp.gdp_scan(
                                    &mut r,
                                    &geom,
                                    [&bc, &bgram, &ba, &bb, &badt, &bs, &bo],
                                    ck_on.then_some(&bcks),
                                    &bdummy,
                                    n_tok,
                                    &sc,
                                )
                                .unwrap();
                            } else {
                                // Reference chain on pre-scaled projections.
                                let sv = |d: &[f32], s: f32| d.iter().map(|x| x * s).collect::<Vec<f32>>();
                                let (rv, rk, rq) = (mk(&sv(&pv, sc.v)), mk(&sv(&pk, sc.k)), mk(&sv(&pq, sc.q)));
                                let (ra, rb) = (mk(&sv(&alpha, sc.a)), mk(&sv(&beta, sc.b)));
                                let qkv = mk(&vec![0f32; n_tok * cd]);
                                dp.gather(&mut r, &rv, &rk, &rq, &qkv, n_tok, (mh * vd, mh * kd, kd)).unwrap();
                                let cprm = super::super::DnConvParams {
                                    ch: cd as u32,
                                    k: kk as u32,
                                    n_tok: n_tok as u32,
                                    has_bias: 0,
                                    ck_on: u32::from(ck_on),
                                    _p1: 0,
                                    _p2: 0,
                                    _p3: 0,
                                };
                                r.dispatch(
                                    &p.dn_conv,
                                    &p.l_dn_conv,
                                    &[&qkv, &bcw, &bdummy, &bst, &bc, &bckc],
                                    bytemuck::bytes_of(&cprm),
                                    ((cd as u32).div_ceil(256), 1, 1),
                                )
                                .unwrap();
                                let lprm = super::super::DnL2Params {
                                    d: dk as u32,
                                    nk: nk as u32,
                                    stride: cd as u32,
                                    q_scale: 1.0 / (dk as f32).sqrt(),
                                    off: (mh * vd) as u32,
                                    heads: ((mh + 1) * nk) as u32,
                                    q_lo: (mh * nk) as u32,
                                    _p: 0,
                                };
                                r.dispatch(
                                    &p.dn_l2,
                                    &p.l_rw,
                                    &[&bc],
                                    bytemuck::bytes_of(&lprm),
                                    ((n_tok * (mh + 1) * nk) as u32, 1, 1),
                                )
                                .unwrap();
                                let sprm = super::super::DnStepParams {
                                    dk: dk as u32,
                                    dv: dv as u32,
                                    nk: nk as u32,
                                    nv: nv as u32,
                                    n_tok: n_tok as u32,
                                    qkv_stride: cd as u32,
                                    ck_on: u32::from(ck_on),
                                    m: mh as u32,
                                    q_off: (mh * vd + mh * kd) as u32,
                                    k_off: (mh * vd) as u32,
                                    v_off: 0,
                                    beta_stride: (mh * nv) as u32,
                                };
                                r.dispatch(
                                    &p.dn_step,
                                    &p.l_dn_step,
                                    &[&bc, &ra, &rb, &badt, &bs, &bo, &bcks],
                                    bytemuck::bytes_of(&sprm),
                                    ((nv * (dv / 32)) as u32, 1, 1),
                                )
                                .unwrap();
                            }
                        }
                        queue.submit([enc.finish()]);
                        (
                            readback(&device, &queue, &bo, n_tok * vd),
                            readback(&device, &queue, &bs, nv * dk * dv),
                            readback(&device, &queue, &bst, hist * cd),
                            readback(&device, &queue, &bcks, ck_floats_s),
                            readback(&device, &queue, &bckc, ck_floats_c),
                        )
                    };
                    let a = run(false);
                    let b = run(true);
                    let cmp = |x: &[f32], y: &[f32], what: &str| {
                        let scale = x.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
                        for (i, (u, v)) in x.iter().zip(y).enumerate() {
                            let e = (u - v).abs() / scale;
                            worst.set(worst.get().max(e));
                            assert!(
                                e <= 3e-4,
                                "{what}[{i}] geom=({nk},{nv},{dk},{dv},{mh}) n_tok={n_tok} ck={ck_on}: ref={u} fused={v}"
                            );
                        }
                    };
                    cmp(&a.0, &b.0, "o");
                    cmp(&a.1, &b.1, "state");
                    cmp(&a.2, &b.2, "conv state");
                    if ck_on {
                        cmp(&a.3, &b.3, "ck state");
                        cmp(&a.4, &b.4, "ck conv");
                    }
                }
            }
        }
        eprintln!("fused GDP prep+scan: worst relative error vs generic chain {:.3e}", worst.get());
    }
}
