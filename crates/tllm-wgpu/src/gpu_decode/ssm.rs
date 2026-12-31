//! Nemotron-H GPU kernels for the resident decode/prefill/verify graph: the Mamba-2 selective-scan
//! mixer (causal conv1d + SiLU, selective scan, gated grouped RMS-norm) and the squared-ReLU activation.
//!
//! Math: `src/models/mamba-base.cpp::build_mamba2_layer` and `ggml_compute_forward_ssm_scan_f32`
//! (llama.cpp, MIT; see `THIRD_PARTY.md`); parallelization follows ggml-vulkan `ssm_scan.comp` /
//! ggml-metal `kernel_ssm_scan_f32_group` (one lane group per state row, reduction over `d_state`).
//! The CPU reference is `cpu/nemotron_h.rs`; the two share the state layout:
//! conv `[(d_conv - 1), conv_dim]` oldest row first, SSM `[n_head, head_dim, d_state]` with `d_state` fastest.
//!
//! The recurrent state lives only on the GPU ([`super::DnSeq`]); per-token checkpoints written during
//! verify chunks (`ck_on`) make speculative rollback a single buffer copy, exactly as for Gated DeltaNet.

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};

use super::{LayerBufs, Pipes, Rec, Scratch};

/// Causal depthwise conv1d + SiLU over the `xBC` slice of the `in_proj` output `[t][in_stride]`
/// (`in_off` = start of `xBC` in a row). Same state/checkpoint protocol as `DN_CONV_WGSL`.
pub const MAMBA_CONV_WGSL: &str = r#"
struct Params {
    ch: u32,
    k: u32,
    n_tok: u32,
    has_bias: u32,
    ck_on: u32,
    in_stride: u32,
    in_off: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> ck: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = wg.x * 256u + lid.x;
    if (c >= p.ch) {
        return;
    }
    let hist = p.k - 1u;
    let st = hist * p.ch;
    for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
        let cur = inp[t * p.in_stride + p.in_off + c];
        var acc = select(0.0, b[c], p.has_bias != 0u);
        for (var j: u32 = 0u; j < hist; j = j + 1u) {
            acc = acc + w[c * p.k + j] * state[j * p.ch + c];
        }
        acc = acc + w[c * p.k + hist] * cur;
        for (var j: u32 = 0u; j + 1u < hist; j = j + 1u) {
            state[j * p.ch + c] = state[(j + 1u) * p.ch + c];
        }
        state[(hist - 1u) * p.ch + c] = cur;
        y[t * p.ch + c] = acc / (1.0 + exp(-acc));
        if (p.ck_on != 0u) {
            for (var j: u32 = 0u; j < hist; j = j + 1u) {
                ck[(t + 1u) * st + j * p.ch + c] = state[j * p.ch + c];
            }
        }
    }
}
"#;

/// Mamba-2 selective scan. One workgroup = 4 state rows `(head h, row i)` of one head, 32 lanes per row,
/// each lane owning `d_state / 32` state elements; the `C . s` contraction is reduced across the lanes.
///   dt = softplus(dt_raw + dt_bias[h]);  dA = exp(dt * A[h]);  s <- s * dA + B_g * (x * dt)
///   y = sum_n s[n] * C_g[n] + D[h] * x            (g = h / (n_head / n_group))
/// `zx` is the `in_proj` output (`dt` at `dt_off` of each `zx_stride` row); `cv` the conv output
/// `[t][x (d_inner) | B (G*N) | C (G*N)]`; `adt = [A (H) | dt_bias (H) | D (H)]`. With `ck_on` the state after
/// token `t` is also written to checkpoint slot `t + 1`.
pub const MAMBA_SCAN_WGSL: &str = r#"
struct Params {
    n_head: u32,
    head_dim: u32,
    d_state: u32,
    n_group: u32,
    n_tok: u32,
    d_inner: u32,
    conv_dim: u32,
    zx_stride: u32,
    dt_off: u32,
    ck_on: u32,
    _p0: u32,
    _p1: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> zx: array<f32>;
@group(0) @binding(2) var<storage, read> cv: array<f32>;
@group(0) @binding(3) var<storage, read> adt: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> ck: array<f32>;

var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let lid = lidv.x;
    let lane = lid & 31u;
    let row = wg.x * 4u + (lid >> 5u);
    let h = row / p.head_dim;
    let g = h / max(p.n_head / p.n_group, 1u);
    let ds = p.d_state;
    let npt = ds / 32u;
    let total = p.n_head * p.head_dim * ds;
    let a_h = adt[h];
    let dtb = adt[p.n_head + h];
    let d_h = adt[2u * p.n_head + h];
    var st: array<f32, 8>;
    for (var q: u32 = 0u; q < npt; q = q + 1u) {
        st[q] = state[row * ds + lane + 32u * q];
    }
    for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
        let dt_raw = zx[t * p.zx_stride + p.dt_off + h] + dtb;
        let dt = select(log(1.0 + exp(dt_raw)), dt_raw, dt_raw > 20.0);
        let da = exp(dt * a_h);
        let cb = t * p.conv_dim;
        let xv = cv[cb + row];
        let xdt = xv * dt;
        let bb = cb + p.d_inner + g * ds;
        let cc = cb + p.d_inner + p.n_group * ds + g * ds;
        var sum = 0.0;
        for (var q: u32 = 0u; q < npt; q = q + 1u) {
            let n = lane + 32u * q;
            let s = st[q] * da + cv[bb + n] * xdt;
            st[q] = s;
            sum = sum + s * cv[cc + n];
        }
        red[lid] = sum;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) {
                red[lid] = red[lid] + red[lid + off];
            }
            workgroupBarrier();
        }
        if (lane == 0u) {
            y[t * p.d_inner + row] = red[lid] + d_h * xv;
        }
        if (p.ck_on != 0u) {
            for (var q: u32 = 0u; q < npt; q = q + 1u) {
                ck[(t + 1u) * total + row * ds + lane + 32u * q] = st[q];
            }
        }
    }
    for (var q: u32 = 0u; q < npt; q = q + 1u) {
        state[row * ds + lane + 32u * q] = st[q];
    }
}
"#;

/// Chunked SSD scan (Mamba-2 "state space duality", `mamba_ssm` `ssd_chunk_scan` / `ssd_state_passing`; the
/// per-token form above is `ggml_compute_forward_ssm_scan_f32`). The prompt is cut into chunks of `CHUNK_L`
/// tokens. With `a_t = dt_t * A`, `S_t = sum_{u <= t} a_u` (inclusive, per chunk), `xdt = x * dt`:
///   y_t = exp(S_t) * (C_t . s_0) + sum_{u <= t} exp(S_t - S_u) (C_t . B_u) xdt_u + D x_t
///   s_L = exp(S_last) * s_0 + sum_u exp(S_last - S_u) B_u xdt_u
/// Three dispatches: `SSD_PREP_WGSL` (dt and the per-chunk cumulative sum), `SSD_INTRA_WGSL` (the
/// state-independent intra-chunk term plus `D x`, parallel over chunks), `SSD_STATE_WGSL` (inter-chunk state
/// passing and the `C . s_0` term, sequential over chunks, parallel over state rows). Same buffers/state
/// layout as `MAMBA_SCAN_WGSL`; `dt`/`S` are `[t][n_head]` scratch. Only used without per-token checkpoints.
pub const SSD_PREP_WGSL: &str = r#"
struct Params {
    n_head: u32,
    head_dim: u32,
    d_state: u32,
    n_group: u32,
    n_tok: u32,
    d_inner: u32,
    conv_dim: u32,
    zx_stride: u32,
    dt_off: u32,
    ck_on: u32,
    _p0: u32,
    _p1: u32,
};
const L: u32 = CHUNK_Lu;
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> zx: array<f32>;
@group(0) @binding(2) var<storage, read> adt: array<f32>;
@group(0) @binding(3) var<storage, read_write> dtv: array<f32>;
@group(0) @binding(4) var<storage, read_write> sv: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nchunk = (p.n_tok + L - 1u) / L;
    let idx = gid.x;
    if (idx >= nchunk * p.n_head) {
        return;
    }
    let c = idx / p.n_head;
    let h = idx % p.n_head;
    let a_h = adt[h];
    let dtb = adt[p.n_head + h];
    var cum = 0.0;
    for (var j: u32 = 0u; j < L; j = j + 1u) {
        let t = c * L + j;
        if (t >= p.n_tok) {
            break;
        }
        let dt_raw = zx[t * p.zx_stride + p.dt_off + h] + dtb;
        let dt = select(log(1.0 + exp(dt_raw)), dt_raw, dt_raw > 20.0);
        cum = cum + dt * a_h;
        dtv[t * p.n_head + h] = dt;
        sv[t * p.n_head + h] = cum;
    }
}
"#;

/// Intra-chunk term. One workgroup = `TT` tokens of one chunk for one B/C group, looping over the heads of
/// the group (so `C . B` is computed once per group and reused). `y_diag[t][i] = sum_{u<=t} M[t][u] xdt_u[i] + D x`.
pub const SSD_INTRA_WGSL: &str = r#"
struct Params {
    n_head: u32,
    head_dim: u32,
    d_state: u32,
    n_group: u32,
    n_tok: u32,
    d_inner: u32,
    conv_dim: u32,
    zx_stride: u32,
    dt_off: u32,
    ck_on: u32,
    _p0: u32,
    _p1: u32,
};
const L: u32 = CHUNK_Lu;
const TT: u32 = 16u;
const NT: u32 = 32u;
const NG: u32 = 128u / L;
const TPG: u32 = TT / NG;
const NG2: u32 = 2u;
const TPG2: u32 = TT / NG2;
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cv: array<f32>;
@group(0) @binding(2) var<storage, read> dtv: array<f32>;
@group(0) @binding(3) var<storage, read> sv: array<f32>;
@group(0) @binding(4) var<storage, read> adt: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> g_sh: array<f32, TT * L>;
var<workgroup> tile: array<f32, TT * NT + L * (NT + 1u)>;
var<workgroup> s_sh: array<f32, L>;
var<workgroup> dt_sh: array<f32, L>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let lid = lidv.x;
    let ttile = wg.x;
    let g = wg.y;
    let c = wg.z;
    let c0 = c * L;
    let len = min(L, p.n_tok - c0);
    let t0 = ttile * TT;
    if (t0 >= len) {
        return;
    }
    let ds = p.d_state;
    let hd = p.head_dim;
    let hpg = max(p.n_head / p.n_group, 1u);
    let b_off = p.d_inner + g * ds;
    let c_off = p.d_inner + p.n_group * ds + g * ds;
    let u_max = min(t0 + TT, len);

    // G[t][u] = C_t . B_u for the tile's tokens (all u of the chunk).
    let u = lid % L;
    let tg = lid / L;
    var acc: array<f32, TPG>;
    for (var j: u32 = 0u; j < TPG; j = j + 1u) {
        acc[j] = 0.0;
    }
    for (var n0: u32 = 0u; n0 < ds; n0 = n0 + NT) {
        for (var k: u32 = 0u; k < (TT * NT) / 128u; k = k + 1u) {
            let e = lid + 128u * k;
            let tl = e / NT;
            let nn = e % NT;
            let t = t0 + tl;
            let n = n0 + nn;
            tile[e] = select(0.0, cv[(c0 + t) * p.conv_dim + c_off + n], t < len && n < ds);
        }
        for (var k: u32 = 0u; k < (L * NT) / 128u; k = k + 1u) {
            let e = lid + 128u * k;
            let uu = e / NT;
            let nn = e % NT;
            let n = n0 + nn;
            tile[TT * NT + uu * (NT + 1u) + nn] =
                select(0.0, cv[(c0 + uu) * p.conv_dim + b_off + n], uu < len && n < ds);
        }
        workgroupBarrier();
        for (var nn: u32 = 0u; nn < NT; nn = nn + 1u) {
            let b = tile[TT * NT + u * (NT + 1u) + nn];
            for (var j: u32 = 0u; j < TPG; j = j + 1u) {
                acc[j] = acc[j] + tile[(tg * TPG + j) * NT + nn] * b;
            }
        }
        workgroupBarrier();
    }
    for (var j: u32 = 0u; j < TPG; j = j + 1u) {
        g_sh[(tg * TPG + j) * L + u] = acc[j];
    }
    workgroupBarrier();

    let i_l = lid % 64u;
    let tg2 = lid / 64u;
    for (var hh: u32 = 0u; hh < hpg; hh = hh + 1u) {
        let h = g * hpg + hh;
        if (lid < L) {
            let ok = lid < len;
            s_sh[lid] = select(0.0, sv[(c0 + lid) * p.n_head + h], ok);
            dt_sh[lid] = select(0.0, dtv[(c0 + lid) * p.n_head + h], ok);
        }
        workgroupBarrier();
        // M[t][u] = exp(S_t - S_u) * G[t][u] for u <= t (reuses `tile`).
        for (var e: u32 = lid; e < TT * L; e = e + 128u) {
            let tl = e / L;
            let uu = e % L;
            let t = t0 + tl;
            var m = 0.0;
            if (uu <= t && t < len) {
                m = g_sh[e] * exp(s_sh[t] - s_sh[uu]);
            }
            tile[e] = m;
        }
        workgroupBarrier();
        let d_h = adt[2u * p.n_head + h];
        for (var i0: u32 = 0u; i0 < hd; i0 = i0 + 64u) {
            let i = i0 + i_l;
            if (i < hd) {
                var a2: array<f32, TPG2>;
                for (var j: u32 = 0u; j < TPG2; j = j + 1u) {
                    a2[j] = 0.0;
                }
                let row = h * hd + i;
                for (var uu: u32 = 0u; uu < u_max; uu = uu + 1u) {
                    let xv = cv[(c0 + uu) * p.conv_dim + row] * dt_sh[uu];
                    for (var j: u32 = 0u; j < TPG2; j = j + 1u) {
                        a2[j] = a2[j] + tile[(tg2 * TPG2 + j) * L + uu] * xv;
                    }
                }
                for (var j: u32 = 0u; j < TPG2; j = j + 1u) {
                    let t = t0 + tg2 * TPG2 + j;
                    if (t < len) {
                        y[(c0 + t) * p.d_inner + row] = a2[j] + d_h * cv[(c0 + t) * p.conv_dim + row];
                    }
                }
            }
        }
        workgroupBarrier();
    }
}
"#;

/// Inter-chunk state passing. One workgroup = `R` state rows of one head, looping over the chunks in order.
/// Adds `exp(S_t) * (C_t . s_0)` to `y` and advances the state by the chunk.
pub const SSD_STATE_WGSL: &str = r#"
struct Params {
    n_head: u32,
    head_dim: u32,
    d_state: u32,
    n_group: u32,
    n_tok: u32,
    d_inner: u32,
    conv_dim: u32,
    zx_stride: u32,
    dt_off: u32,
    ck_on: u32,
    _p0: u32,
    _p1: u32,
};
const L: u32 = CHUNK_Lu;
const R: u32 = 8u;
const NG: u32 = 128u / L;
const RPT: u32 = R / NG;
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cv: array<f32>;
@group(0) @binding(2) var<storage, read> dtv: array<f32>;
@group(0) @binding(3) var<storage, read> sv: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> s_sh: array<f32, R * 256>;
var<workgroup> xw_sh: array<f32, L * R>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let lid = lidv.x;
    let h = wg.y;
    let ds = p.d_state;
    let hd = p.head_dim;
    let g = h / max(p.n_head / p.n_group, 1u);
    let r0 = wg.x * R;
    let row0 = h * hd + r0;
    let b_off = p.d_inner + g * ds;
    let c_off = p.d_inner + p.n_group * ds + g * ds;
    let nchunk = (p.n_tok + L - 1u) / L;

    for (var e: u32 = lid; e < R * ds; e = e + 128u) {
        let r = e / ds;
        s_sh[e] = select(0.0, state[(row0 + r) * ds + (e % ds)], r0 + r < hd);
    }
    workgroupBarrier();
    let t = lid % L;
    let rg = lid / L;
    for (var c: u32 = 0u; c < nchunk; c = c + 1u) {
        let c0 = c * L;
        let len = min(L, p.n_tok - c0);
        let s_last = sv[(c0 + len - 1u) * p.n_head + h];
        // xw[u][r] = x_u[r] * dt_u * exp(S_last - S_u)
        for (var e: u32 = lid; e < L * R; e = e + 128u) {
            let uu = e / R;
            let r = e % R;
            var v = 0.0;
            if (uu < len && r0 + r < hd) {
                let dtu = dtv[(c0 + uu) * p.n_head + h];
                let su = sv[(c0 + uu) * p.n_head + h];
                v = cv[(c0 + uu) * p.conv_dim + row0 + r] * dtu * exp(s_last - su);
            }
            xw_sh[e] = v;
        }
        workgroupBarrier();
        // y += exp(S_t) * (C_t . s_0)
        if (t < len) {
            var a: array<f32, RPT>;
            for (var j: u32 = 0u; j < RPT; j = j + 1u) {
                a[j] = 0.0;
            }
            let cb = (c0 + t) * p.conv_dim + c_off;
            for (var n: u32 = 0u; n < ds; n = n + 1u) {
                let cc = cv[cb + n];
                for (var j: u32 = 0u; j < RPT; j = j + 1u) {
                    a[j] = a[j] + cc * s_sh[(rg * RPT + j) * ds + n];
                }
            }
            let ex = exp(sv[(c0 + t) * p.n_head + h]);
            for (var j: u32 = 0u; j < RPT; j = j + 1u) {
                let r = rg * RPT + j;
                if (r0 + r < hd) {
                    let yi = (c0 + t) * p.d_inner + row0 + r;
                    y[yi] = y[yi] + ex * a[j];
                }
            }
        }
        workgroupBarrier();
        // s <- exp(S_last) * s + sum_u B_u (x) xw_u
        let dec = exp(s_last);
        for (var n: u32 = lid; n < ds; n = n + 128u) {
            var a: array<f32, R>;
            for (var r: u32 = 0u; r < R; r = r + 1u) {
                a[r] = 0.0;
            }
            for (var uu: u32 = 0u; uu < len; uu = uu + 1u) {
                let b = cv[(c0 + uu) * p.conv_dim + b_off + n];
                for (var r: u32 = 0u; r < R; r = r + 1u) {
                    a[r] = a[r] + b * xw_sh[uu * R + r];
                }
            }
            for (var r: u32 = 0u; r < R; r = r + 1u) {
                s_sh[r * ds + n] = s_sh[r * ds + n] * dec + a[r];
            }
        }
        workgroupBarrier();
    }
    for (var e: u32 = lid; e < R * ds; e = e + 128u) {
        let r = e / ds;
        if (r0 + r < hd) {
            state[(row0 + r) * ds + (e % ds)] = s_sh[e];
        }
    }
}
"#;

/// `out = rms_norm_group(y * silu(z)) * w` per `(token, group)` of `gsz = d_inner / n_group` channels
/// (`z` = first `d_inner` columns of each `zx_stride` row of the `in_proj` output). One workgroup per
/// `(token, group)`.
pub const MAMBA_GNORM_WGSL: &str = r#"
struct Params {
    gsz: u32,
    ng: u32,
    d_inner: u32,
    zx_stride: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> zx: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.ng;
    let g = wg.x % p.ng;
    let by = t * p.d_inner + g * p.gsz;
    let bz = t * p.zx_stride + g * p.gsz;
    var ss = 0.0;
    for (var i: u32 = lid.x; i < p.gsz; i = i + 128u) {
        let zv = zx[bz + i];
        let v = y[by + i] * (zv / (1.0 + exp(-zv)));
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var off: u32 = 64u; off > 0u; off = off >> 1u) {
        if (lid.x < off) {
            red[lid.x] = red[lid.x] + red[lid.x + off];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.gsz) + p.eps);
    for (var i: u32 = lid.x; i < p.gsz; i = i + 128u) {
        let zv = zx[bz + i];
        let v = y[by + i] * (zv / (1.0 + exp(-zv)));
        out[by + i] = v * inv * w[g * p.gsz + i];
    }
}
"#;

/// In-place squared ReLU: `a = max(a, 0)^2` (Nemotron-H routed and shared experts).
pub const RELU2_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i >= params.len) {
        return;
    }
    let v = max(a[i], 0.0);
    a[i] = v * v;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvParams {
    ch: u32,
    k: u32,
    n_tok: u32,
    has_bias: u32,
    ck_on: u32,
    in_stride: u32,
    in_off: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct ScanParams {
    n_head: u32,
    head_dim: u32,
    d_state: u32,
    n_group: u32,
    n_tok: u32,
    d_inner: u32,
    conv_dim: u32,
    zx_stride: u32,
    dt_off: u32,
    ck_on: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GnormParams {
    gsz: u32,
    ng: u32,
    d_inner: u32,
    zx_stride: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemParams1 {
    len: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
}

/// Compiled Nemotron-H pipelines (bind-group layouts are shared with the DeltaNet kernels).
pub(super) struct SsmPipes {
    conv: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    gnorm: wgpu::ComputePipeline,
    relu2: wgpu::ComputePipeline,
    ssd: Option<SsdPipes>,
}

/// Chunked SSD scan pipelines (see [`SSD_PREP_WGSL`]) with their own bind-group layouts.
pub(super) struct SsdPipes {
    chunk: usize,
    prep: wgpu::ComputePipeline,
    intra: wgpu::ComputePipeline,
    state: wgpu::ComputePipeline,
    l_prep: wgpu::BindGroupLayout,
    l_intra: wgpu::BindGroupLayout,
    l_state: wgpu::BindGroupLayout,
}

/// Prompts shorter than this many tokens keep the per-token scan (decode, small verify chunks).
const SSD_MIN_TOKENS: usize = 24;
/// Default SSD chunk length; `TLLM_WGPU_SSD_CHUNK` overrides it (`0` disables the chunked scan).
const SSD_DEFAULT_CHUNK: usize = 64;

fn ssd_chunk_from_env() -> usize {
    match std::env::var("TLLM_WGPU_SSD_CHUNK").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) if matches!(n, 16 | 32 | 64) => n,
        Some(0) => 0,
        _ => SSD_DEFAULT_CHUNK,
    }
}

fn ssd_src(wgsl: &str, chunk: usize) -> String {
    wgsl.replace("CHUNK_L", &chunk.to_string())
}

impl SsdPipes {
    pub(super) fn new(device: &wgpu::Device, chunk: usize) -> Self {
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
        // prep: uni, zx, adt, dt (rw), S (rw); intra: uni, cv, dt, S, adt, y (rw); state: uni, cv, dt, S, state, y.
        let l_prep = layout("ssd-prep", &[uni(0), sto(1, true), sto(2, true), sto(3, false), sto(4, false)]);
        let l_intra =
            layout("ssd-intra", &[uni(0), sto(1, true), sto(2, true), sto(3, true), sto(4, true), sto(5, false)]);
        let l_state =
            layout("ssd-state", &[uni(0), sto(1, true), sto(2, true), sto(3, true), sto(4, false), sto(5, false)]);
        let make = |label: &str, wgsl: &str, l: &wgpu::BindGroupLayout| {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(ssd_src(wgsl, chunk).into()),
                },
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
        Self {
            chunk,
            prep: make("ssd-prep", SSD_PREP_WGSL, &l_prep),
            intra: make("ssd-intra", SSD_INTRA_WGSL, &l_intra),
            state: make("ssd-state", SSD_STATE_WGSL, &l_state),
            l_prep,
            l_intra,
            l_state,
        }
    }

    /// Record the chunked scan: `zx` = in_proj output, `cv` = conv output, `adt = [A | dt_bias | D]`,
    /// `dt`/`cum` = `[m, n_head]` scratch; reads and advances `state`, writes `y` (`[m, d_inner]`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &self,
        r: &mut Rec,
        prm: &ScanParams,
        zx: &wgpu::Buffer,
        cv: &wgpu::Buffer,
        adt: &wgpu::Buffer,
        dt: &wgpu::Buffer,
        cum: &wgpu::Buffer,
        state: &wgpu::Buffer,
        y: &wgpu::Buffer,
    ) -> Result<()> {
        let pb = bytemuck::bytes_of(prm);
        let (m, nh) = (prm.n_tok as usize, prm.n_head as usize);
        let nchunk = m.div_ceil(self.chunk);
        r.dispatch(&self.prep, &self.l_prep, &[zx, adt, dt, cum], pb, ((nchunk * nh).div_ceil(64) as u32, 1, 1))?;
        r.dispatch(
            &self.intra,
            &self.l_intra,
            &[cv, dt, cum, adt, y],
            pb,
            ((self.chunk / 16) as u32, prm.n_group, nchunk as u32),
        )?;
        r.dispatch(
            &self.state,
            &self.l_state,
            &[cv, dt, cum, state, y],
            pb,
            ((prm.head_dim as usize).div_ceil(8) as u32, prm.n_head, 1),
        )
    }
}

impl SsmPipes {
    /// Register the kernel names the profiler reports (`group/kernel`, keyed by pipeline address).
    pub(super) fn names(&self, out: &mut std::collections::HashMap<usize, String>) {
        let mut add = |p: &wgpu::ComputePipeline, n: &str| {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        };
        add(&self.conv, "conv/ssm_conv");
        add(&self.scan, "ssm/scan");
        add(&self.gnorm, "norm/ssm_gated");
        add(&self.relu2, "elem/relu2");
        if let Some(s) = &self.ssd {
            add(&s.prep, "ssm/ssd_prep");
            add(&s.intra, "ssm/ssd_intra");
            add(&s.state, "ssm/ssd_state");
        }
    }

    pub(super) fn new(device: &wgpu::Device, p: &Pipes) -> Self {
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
        Self {
            // `uni, ro, ro, ro, rw, rw, rw` (shared with the DeltaNet conv layout).
            conv: make("dec-mamba-conv", MAMBA_CONV_WGSL, &p.l_dn_conv),
            scan: make("dec-mamba-scan", MAMBA_SCAN_WGSL, &p.l_dn_conv),
            // `uni, ro, ro, ro, rw`.
            gnorm: make("dec-mamba-gnorm", MAMBA_GNORM_WGSL, &p.l_attn),
            relu2: make("dec-relu2", RELU2_WGSL, &p.l_rw),
            ssd: Self::ssd_for(device, ssd_chunk_from_env()),
        }
    }

    /// Chunked-scan pipelines for chunk length `chunk` (`None` for `0`).
    fn ssd_for(device: &wgpu::Device, chunk: usize) -> Option<SsdPipes> {
        (chunk != 0).then(|| SsdPipes::new(device, chunk))
    }

    /// In-place squared ReLU over `len` floats of `buf`.
    pub(super) fn relu2(&self, r: &mut Rec, p: &Pipes, buf: &wgpu::Buffer, len: usize) -> Result<()> {
        let g = r.elem_groups(len);
        let prm = ElemParams1 { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
        r.dispatch(&self.relu2, &p.l_rw, &[buf], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }
}

/// Geometry and weights of one Mamba-2 layer for [`encode_mamba2`].
pub(super) struct MambaGeom<'a> {
    pub in_proj: &'a str,
    pub out_proj: &'a str,
    pub d_conv: usize,
    pub d_inner: usize,
    pub d_state: usize,
    pub n_group: usize,
    pub n_head: usize,
}

/// The `matmul` closure of `run_chunk`: `(rec, weight name, x, out, n_in, n_out, rows)`.
pub(super) type MatmulFn<'f> =
    dyn Fn(&mut Rec<'_>, &str, &wgpu::Buffer, &wgpu::Buffer, usize, usize, usize) -> Result<()> + 'f;

/// Record one Mamba-2 mixer for `m` tokens: `s.xn -> s.o` (the caller adds `s.o` to the residual).
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_mamba2(
    r: &mut Rec,
    p: &Pipes,
    ssm: &SsmPipes,
    s: &Scratch,
    lb: &LayerBufs,
    g: &MambaGeom,
    st_conv: &wgpu::Buffer,
    st_ssm: &wgpu::Buffer,
    ck_conv: Option<&wgpu::Buffer>,
    ck_ssm: Option<&wgpu::Buffer>,
    dummy_bias: &wgpu::Buffer,
    dummy_rw: &wgpu::Buffer,
    hidden: usize,
    eps: f32,
    m: usize,
    matmul: &MatmulFn,
) -> Result<()> {
    let (di, ds, ng, nh) = (g.d_inner, g.d_state, g.n_group, g.n_head);
    let conv_dim = di + 2 * ng * ds;
    let d_in_proj = 2 * di + 2 * ng * ds + nh;
    let hd = di / nh;
    // zxbcdt = in_proj(xn)  ->  s.dn_qkv [m, d_in_proj]
    matmul(r, g.in_proj, &s.xn, &s.dn_qkv, hidden, d_in_proj, m)?;
    let conv_w = lb.conv_w.as_ref().context("missing Mamba-2 conv weight buffer")?;
    let conv_b = lb.conv_b.as_ref().unwrap_or(dummy_bias);
    let cprm = ConvParams {
        ch: conv_dim as u32,
        k: g.d_conv as u32,
        n_tok: m as u32,
        has_bias: u32::from(lb.conv_b.is_some()),
        ck_on: u32::from(ck_conv.is_some()),
        in_stride: d_in_proj as u32,
        in_off: di as u32,
        _p: 0,
    };
    r.dispatch(
        &ssm.conv,
        &p.l_dn_conv,
        &[&s.dn_qkv, conv_w, conv_b, st_conv, &s.dn_c, ck_conv.unwrap_or(dummy_rw)],
        bytemuck::bytes_of(&cprm),
        ((conv_dim as u32).div_ceil(256), 1, 1),
    )?;
    let adt = lb.dn_adt.as_ref().context("missing Mamba-2 A/dt/D buffer")?;
    let sprm = ScanParams {
        n_head: nh as u32,
        head_dim: hd as u32,
        d_state: ds as u32,
        n_group: ng as u32,
        n_tok: m as u32,
        d_inner: di as u32,
        conv_dim: conv_dim as u32,
        zx_stride: d_in_proj as u32,
        dt_off: (2 * di + 2 * ng * ds) as u32,
        ck_on: u32::from(ck_ssm.is_some()),
        _p0: 0,
        _p1: 0,
    };
    let ssd = ssm.ssd.as_ref().filter(|_| ck_ssm.is_none() && m >= SSD_MIN_TOKENS && ds % 32 == 0 && ds <= 256);
    if let Some(ssd) = ssd {
        ssd.encode(r, &sprm, &s.dn_qkv, &s.dn_c, adt, &s.dn_a, &s.dn_b, st_ssm, &s.dn_o)?;
    } else {
        r.dispatch(
            &ssm.scan,
            &p.l_dn_conv,
            &[&s.dn_qkv, &s.dn_c, adt, st_ssm, &s.dn_o, ck_ssm.unwrap_or(dummy_rw)],
            bytemuck::bytes_of(&sprm),
            ((nh * hd / 4) as u32, 1, 1),
        )?;
    }
    let norm_w = lb.dn_norm_w.as_ref().context("missing Mamba-2 norm weight")?;
    let nprm = GnormParams {
        gsz: (di / ng) as u32,
        ng: ng as u32,
        d_inner: di as u32,
        zx_stride: d_in_proj as u32,
        eps,
        _p0: 0,
        _p1: 0,
        _p2: 0,
    };
    r.dispatch(
        &ssm.gnorm,
        &p.l_attn,
        &[&s.dn_o, &s.dn_qkv, norm_w, &s.dn_y],
        bytemuck::bytes_of(&nprm),
        ((m * ng) as u32, 1, 1),
    )?;
    matmul(r, g.out_proj, &s.dn_y, &s.o, di, hidden, m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nemotron_kernels_parse_and_validate_with_naga() {
        let mut srcs: Vec<(String, String)> = [
            ("MAMBA_CONV_WGSL", MAMBA_CONV_WGSL),
            ("MAMBA_SCAN_WGSL", MAMBA_SCAN_WGSL),
            ("MAMBA_GNORM_WGSL", MAMBA_GNORM_WGSL),
            ("RELU2_WGSL", RELU2_WGSL),
        ]
        .map(|(n, s)| (n.to_string(), s.to_string()))
        .into();
        for chunk in [16usize, 32, 64] {
            for (n, s) in [
                ("SSD_PREP_WGSL", SSD_PREP_WGSL),
                ("SSD_INTRA_WGSL", SSD_INTRA_WGSL),
                ("SSD_STATE_WGSL", SSD_STATE_WGSL),
            ] {
                srcs.push((format!("{n}/{chunk}"), ssd_src(s, chunk)));
            }
        }
        srcs.extend(crate::gpu_decode::nemh::all_sources().into_iter().map(|(n, s)| (n.to_string(), s)));
        for (name, src) in &srcs {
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

    fn sbuf(device: &wgpu::Device, data: &[f32]) -> wgpu::Buffer {
        super::super::scratch_buf(device, "t", data.len())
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

    /// Chunked SSD scan == per-token scan (`MAMBA_SCAN_WGSL`) for several chunk lengths, prompt lengths
    /// (partial and multiple chunks) and head geometries, including the carried-in state.
    #[test]
    fn chunked_ssd_scan_matches_per_token_scan() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let (_, device, queue) = crate::device::open_device(None).unwrap();
        let pipes = Pipes::new(&device);
        let tok = SsmPipes::new(&device, &pipes);
        // (n_head, head_dim, d_state, n_group)
        let worst_rel = std::cell::Cell::new(0f32);
        let geoms = [(4usize, 16usize, 32usize, 2usize), (8, 64, 128, 2), (6, 12, 64, 3), (4, 64, 256, 1)];
        for chunk in [16usize, 32, 64] {
            let ssd = SsdPipes::new(&device, chunk);
            for &(nh, hd, ds, ng) in &geoms {
                for m in [1usize, 5, 16, 17, 31, 64, 65, 129, 200] {
                    let mut rng = Lcg(0x1234 + (nh * 7 + m) as u64);
                    let di = nh * hd;
                    let conv_dim = di + 2 * ng * ds;
                    let zx_stride = 2 * di + 2 * ng * ds + nh;
                    let dt_off = 2 * di + 2 * ng * ds;
                    let zx: Vec<f32> = (0..m * zx_stride).map(|_| rng.next() * 2.0).collect();
                    let cv: Vec<f32> = (0..m * conv_dim).map(|_| rng.next()).collect();
                    let mut adt = vec![0f32; 3 * nh];
                    for h in 0..nh {
                        adt[h] = -(0.05 + 1.5 * (rng.next() * 0.5 + 0.5)); // A < 0
                        adt[nh + h] = rng.next();
                        adt[2 * nh + h] = rng.next();
                    }
                    let st0: Vec<f32> = (0..di * ds).map(|_| rng.next() * 0.5).collect();
                    let prm = ScanParams {
                        n_head: nh as u32,
                        head_dim: hd as u32,
                        d_state: ds as u32,
                        n_group: ng as u32,
                        n_tok: m as u32,
                        d_inner: di as u32,
                        conv_dim: conv_dim as u32,
                        zx_stride: zx_stride as u32,
                        dt_off: dt_off as u32,
                        ck_on: 0,
                        _p0: 0,
                        _p1: 0,
                    };
                    let mk = |d: &[f32]| {
                        let b = sbuf(&device, d);
                        queue.write_buffer(&b, 0, bytemuck::cast_slice(d));
                        b
                    };
                    let run = |chunked: bool| {
                        let (bzx, bcv, badt) = (mk(&zx), mk(&cv), mk(&adt));
                        let bst = mk(&st0);
                        let by = mk(&vec![0f32; m * di]);
                        let bdt = mk(&vec![0f32; m * nh]);
                        let bcum = mk(&vec![0f32; m * nh]);
                        let bck = mk(&[0f32; 4]);
                        let params = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("p"),
                            size: super::super::PARAM_SLOT * 64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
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
                            if chunked {
                                ssd.encode(&mut r, &prm, &bzx, &bcv, &badt, &bdt, &bcum, &bst, &by).unwrap();
                            } else {
                                r.dispatch(
                                    &tok.scan,
                                    &pipes.l_dn_conv,
                                    &[&bzx, &bcv, &badt, &bst, &by, &bck],
                                    bytemuck::bytes_of(&prm),
                                    ((nh * hd / 4) as u32, 1, 1),
                                )
                                .unwrap();
                            }
                        }
                        queue.submit([enc.finish()]);
                        (readback(&device, &queue, &by, m * di), readback(&device, &queue, &bst, di * ds))
                    };
                    let (y_ref, s_ref) = run(false);
                    let (y_new, s_new) = run(true);
                    let cmp = |a: &[f32], b: &[f32], what: &str| {
                        let scale = a.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
                        let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale;
                        worst_rel.set(worst_rel.get().max(worst));
                        for (i, (x, y)) in a.iter().zip(b).enumerate() {
                            assert!(
                                (x - y).abs() <= 2e-4 * scale,
                                "{what}[{i}] chunk={chunk} geom={nh}x{hd}x{ds}x{ng} m={m}: tok={x} ssd={y} (scale {scale})"
                            );
                        }
                    };
                    cmp(&y_ref, &y_new, "y");
                    cmp(&s_ref, &s_new, "state");
                }
            }
        }
        eprintln!("chunked SSD scan: worst relative error vs per-token scan {:.3e}", worst_rel.get());
    }

    /// Scan-only throughput at Cascade-3 dims (64 heads x 64, d_state 128, 8 groups), one prefill chunk of
    /// 128 tokens per submission: `cargo test --release -p tllm-wgpu bench_ssd_scan -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_ssd_scan() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let (_, device, queue) = crate::device::open_device(None).unwrap();
        let pipes = Pipes::new(&device);
        let tok = SsmPipes::new(&device, &pipes);
        let (nh, hd, ds, ng) = (64usize, 64usize, 128usize, 8usize);
        for m in [128usize, 512, 4096] {
            let di = nh * hd;
            let conv_dim = di + 2 * ng * ds;
            let zx_stride = 2 * di + 2 * ng * ds + nh;
            let mut rng = Lcg(7);
            let mk = |n: usize, scale: f32, rng: &mut Lcg| {
                let d: Vec<f32> = (0..n).map(|_| rng.next() * scale).collect();
                let b = super::super::scratch_buf(&device, "b", n);
                queue.write_buffer(&b, 0, bytemuck::cast_slice(&d));
                b
            };
            let (bzx, bcv) = (mk(m * zx_stride, 1.0, &mut rng), mk(m * conv_dim, 1.0, &mut rng));
            let mut adt = vec![0f32; 3 * nh];
            adt[..nh].fill(-0.5);
            let badt = super::super::scratch_buf(&device, "adt", adt.len());
            queue.write_buffer(&badt, 0, bytemuck::cast_slice(&adt));
            let (bst, by) = (mk(di * ds, 0.1, &mut rng), mk(m * di, 0.0, &mut rng));
            let (bdt, bcum, bck) = (mk(m * nh, 0.0, &mut rng), mk(m * nh, 0.0, &mut rng), mk(4, 0.0, &mut rng));
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("p"),
                size: super::super::PARAM_SLOT * 64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let prm = ScanParams {
                n_head: nh as u32,
                head_dim: hd as u32,
                d_state: ds as u32,
                n_group: ng as u32,
                n_tok: m as u32,
                d_inner: di as u32,
                conv_dim: conv_dim as u32,
                zx_stride: zx_stride as u32,
                dt_off: (2 * di + 2 * ng * ds) as u32,
                ck_on: 0,
                _p0: 0,
                _p1: 0,
            };
            for chunk in [0usize, 16, 32, 64] {
                let ssd = (chunk != 0).then(|| SsdPipes::new(&device, chunk));
                let run = |reps: usize| {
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
                        for _ in 0..reps {
                            r.slot = 0;
                            match &ssd {
                                Some(s) => s.encode(&mut r, &prm, &bzx, &bcv, &badt, &bdt, &bcum, &bst, &by).unwrap(),
                                None => r
                                    .dispatch(
                                        &tok.scan,
                                        &pipes.l_dn_conv,
                                        &[&bzx, &bcv, &badt, &bst, &by, &bck],
                                        bytemuck::bytes_of(&prm),
                                        ((nh * hd / 4) as u32, 1, 1),
                                    )
                                    .unwrap(),
                            }
                        }
                    }
                    queue.submit([enc.finish()]);
                    let _ = device.poll(wgpu::PollType::wait_indefinitely());
                };
                run(2);
                let t = std::time::Instant::now();
                let reps = 20;
                run(reps);
                let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
                let label = if chunk == 0 { "per-token".to_string() } else { format!("chunk {chunk}") };
                eprintln!("SSDBENCH m={m} {label}: {ms:.3} ms/scan = {:.0} tok/s per layer", m as f64 / ms * 1e3);
            }
        }
    }
}
