//! GPU-resident single-command-buffer forward pass for decode, prompt prefill, and speculative
//! verification (`m >= 1` tokens, dense or MoE GQA attention models).
//!
//! Records every layer (norms, tiled prefill GEMM / vectorized matvec, QK-norm, RoPE, KV append,
//! causal Flash-Attention, optional attention sigmoid gate, dense or single-dispatch grouped MoE
//! FFN, residual adds, final norm, LM head, logit scale / softcap, and optional DFlash-2 hidden
//! taps) into **one** command buffer with a single readback.
//!
//! The host KV cache stays authoritative (new K/V rows are read back with the logits) and the GPU
//! keeps a per-sequence mirror lazily synchronized after any CPU fallback or `truncate_seq`.

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use tllm_core::kv::SeqId;
use tllm_gguf::GgmlType;
use wgpu::util::DeviceExt;

use crate::backend::WgpuAccel;
use crate::cpu::{CpuGgufBackend, DecodeDesc, DecodeFfn, DecodeMixer, ForwardOut};
use crate::expert_arena::{
    arena_ahead_copy, arena_ahead_plan, arena_wave_load, pred_cands, read_seg, Ahead, PredTarget, PRED_ROWS,
};
pub(crate) use crate::expert_arena::{arena_route, ExpertArenaStats, MoeCache};
use crate::expert_predict::MAX_LEAD;
use crate::gpu_sample::{GpuSampler, SampleReq};
use crate::moe_shaders::{MoeCombineParams, MoePackJobsParams, MoeRouteParams, MulMatIdParams, MOE_JOB_STRIDE};
use crate::shaders::{
    tiled_workgroups, ElemParams, MatvecParams, PrefillAttnParams, RmsNormParams, RopeParams, GEMM_MIN_ROWS,
};
use crate::tile_gemm::TileRec;
use fused::{FusedPipes, GluAct};
use tllm_core::device_sample::SampleCandidates;

mod dory;
pub(crate) mod fused;
mod mimo;
mod nemh;
mod nemo;
pub(crate) use mimo::upload_split_qkv;
pub(crate) use nemo::NemoGpuDecoder;
#[cfg(test)]
mod mimo_test;
#[cfg(test)]
mod nemo_test;
mod ssm;

pub(crate) const PARAM_SLOT: u64 = 256;
pub(crate) const PARAM_SLOTS: usize = 8192;
/// Layers recorded between intermediate submits of a single-token decode graph (`TLLM_WGPU_SUBMIT_EVERY`, 0 = one
/// submit per token). Defaults to 0 on Metal UMA (one command buffer per token) and 4 elsewhere to overlap host
/// recording with GPU execution.
pub(crate) fn submit_every(device: &wgpu::Device) -> usize {
    static E: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(v) = *E.get_or_init(|| std::env::var("TLLM_WGPU_SUBMIT_EVERY").ok().and_then(|v| v.parse().ok())) {
        return v;
    }
    if crate::metal_mem::recommended_working_set(device).is_some() {
        0
    } else {
        4
    }
}

/// Maximum prompt tokens executed in one GPU command buffer (caps scratch VRAM to ~32 MiB).
const DEFAULT_PREFILL_CHUNK: usize = 512;

/// Prompt tokens per GPU command buffer: `TLLM_WGPU_PREFILL_CHUNK` (Strata's microbatch is 256 on 16 GB Macs),
/// default 512 (Qwen3.6-35B-A3B pp1024 on a 4090D: 693 t/s at 128, 836 at 512: MoE experts see 4x more rows per weight read). Scratch grows with it; the Inkling graph additionally caps it by its block-arena budget.
pub(crate) fn prefill_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("TLLM_WGPU_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(DEFAULT_PREFILL_CHUNK, |v| v.clamp(1, 4096))
    })
}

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
        v = params.cap * tanh(clamp(v / params.cap, -15.0, 15.0));
    }
    a[i] = v;
}
"#;

pub const SHORTCONV_WGSL: &str = r#"
struct Params {
    hidden: u32,
    n_tokens: u32,
    l_cache: u32,
    has_bias: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bcx: array<f32>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read> conv_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let d = wg.x * 256u + lid.x;
    let h = params.hidden;
    if (d >= h) {
        return;
    }
    let lc = params.l_cache;
    let hist = select(0u, lc - 1u, lc > 1u);
    let w_base = d * lc;
    let bias = select(0.0, conv_b[d], params.has_bias != 0u);

    for (var ti: u32 = 0u; ti < params.n_tokens; ti = ti + 1u) {
        let base = ti * 3u * h;
        let b = bcx[base + d];
        let c = bcx[base + h + d];
        let x = bcx[base + 2u * h + d];
        let bx = b * x;

        var acc: f32 = bias;
        for (var k: u32 = 0u; k < hist; k = k + 1u) {
            acc = acc + conv_w[w_base + k] * state[k * h + d];
        }
        acc = acc + conv_w[w_base + hist] * bx;
        out[ti * h + d] = c * acc;

        if (hist > 0u) {
            for (var k: u32 = 0u; k + 1u < hist; k = k + 1u) {
                state[k * h + d] = state[(k + 1u) * h + d];
            }
            state[(hist - 1u) * h + d] = bx;
        }
    }
}
"#;

/// Gated DeltaNet causal depthwise conv1d + SiLU over `qkv_dim` channels (port of LocalMaxxer
/// `conv_silu.comp`). `state` holds the previous `d_conv - 1` raw inputs `[j][ch]` (oldest
/// first, the CPU `LayerRecurrentState::conv` layout). With `ck_on`, the rolling state after
/// token `t` is also written to checkpoint slot `t + 1` (slot 0 = state before the chunk) so a
/// speculative rollback restores it with one buffer copy.
pub const DN_CONV_WGSL: &str = r#"
struct Params {
    ch: u32,
    k: u32,
    n_tok: u32,
    has_bias: u32,
    ck_on: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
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
        let cur = inp[t * p.ch + c];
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

/// In-place per-head L2 normalization of the DeltaNet Q and K blocks of the conv output
/// `[t][q (nk*d) | k (nk*d) | v]`; Q is also scaled by `q_scale` (`x / max(|x|, 1e-6)`, as the
/// CPU reference). One workgroup per `(token, head)` with head in `0..heads` over the blocks starting at `off` of each
/// token row; heads `q_lo..q_lo + nk` are the query heads (Qwen3.5: `off 0, heads 2*nk, q_lo 0`; Dory2.0 Gated
/// DeltaProduct `[v (m*vd) | k_0..k_{m-1} | q]`: `off m*vd, heads (m+1)*nk, q_lo m*nk`).
pub const DN_L2NORM_WGSL: &str = r#"
struct Params {
    d: u32,
    nk: u32,
    stride: u32,
    q_scale: f32,
    off: u32,
    heads: u32,
    q_lo: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.heads;
    let hh = wg.x % p.heads;
    let base = t * p.stride + p.off + hh * p.d;
    var ss = 0.0;
    for (var i: u32 = lid.x; i < p.d; i = i + 64u) {
        let v = x[base + i];
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var off: u32 = 32u; off > 0u; off = off >> 1u) {
        if (lid.x < off) {
            red[lid.x] = red[lid.x] + red[lid.x + off];
        }
        workgroupBarrier();
    }
    let scale = select(1.0, p.q_scale, hh >= p.q_lo && hh < p.q_lo + p.nk);
    let r = scale / max(sqrt(red[0]), 1e-6);
    for (var i: u32 = lid.x; i < p.d; i = i + 64u) {
        x[base + i] = x[base + i] * r;
    }
}
"#;

/// Gated DeltaNet / DeltaProduct recurrence (port of LocalMaxxer `gdn_step.comp`, generalized to `dk != dv` and `m`
/// delta-rule steps per token): one workgroup per `(value head, 32-column tile)`; 4 row-groups of `dk / 4` state rows each
/// live in registers.
///   decay = exp(a_neg * softplus(alpha + dt_bias)), beta_s = sigmoid(beta_raw_s)
///   S <- decay * S (first step only);  per step s:  S <- S + k_s (beta_s * (v_s - S^T k_s))^T;   o = S^T q
/// `qkv` is the conv output with the (L2-normalized) blocks at `q_off`, `k_off` (+ `s * nk * dk`) and `v_off`
/// (+ `s * nv * dv`) of each `qkv_stride` row (Qwen3.5: `[q | k | v]`, `m = 1`; Dory2.0: `[v_0..v_{m-1} | k_0.. | q]`).
/// `beta` rows are `beta_stride` apart with step `s` at `s * nv`. Value head `n` reads key head
/// `min(n / (nv / nk), nk - 1)` (grouped; Dory2.0) or, with `ck_on` bit 1, `n % nk` (tiled; Qwen3.5/3.6, as llama.cpp). With `ck_on`, the state after token `t` is written to
/// checkpoint slot `t + 1`.
pub const DN_STEP_WGSL: &str = r#"
struct Params {
    dk: u32,
    dv: u32,
    nk: u32,
    nv: u32,
    n_tok: u32,
    qkv_stride: u32,
    ck_on: u32,
    m: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    beta_stride: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> alpha: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read> adt: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: array<f32>;
@group(0) @binding(6) var<storage, read_write> o: array<f32>;
@group(0) @binding(7) var<storage, read_write> ck: array<f32>;

var<workgroup> qs: array<f32, 256>;
var<workgroup> ks: array<f32, 256>;
var<workgroup> rkv: array<f32, 128>;
var<workgroup> ro: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let lid = lidv.x;
    let dk = p.dk;
    let dv = p.dv;
    let tiles = dv / 32u;
    let n = wg.x / tiles;
    let lc = lid & 31u;
    let rg = lid >> 5u;
    let j = (wg.x % tiles) * 32u + lc;
    let group = max(p.nv / p.nk, 1u);
    let kh = select(min(n / group, p.nk - 1u), n % p.nk, (p.ck_on & 2u) != 0u);
    let rows = dk / 4u;
    let r0 = rg * rows;
    let sbase = n * dk * dv;
    let total = p.nv * dk * dv;
    let an = adt[n];
    let dtb = adt[p.nv + n];
    var st: array<f32, 64>;
    for (var i: u32 = 0u; i < rows; i = i + 1u) {
        st[i] = state[sbase + (r0 + i) * dv + j];
    }
    for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
        let qb = t * p.qkv_stride;
        workgroupBarrier();
        for (var i: u32 = lid; i < dk; i = i + 128u) {
            qs[i] = qkv[qb + p.q_off + kh * dk + i];
        }
        let xa = alpha[t * p.nv + n] + dtb;
        let sp = select(log(1.0 + exp(xa)), xa, xa > 20.0);
        let decay = exp(an * sp);
        for (var s: u32 = 0u; s < p.m; s = s + 1u) {
            workgroupBarrier();
            for (var i: u32 = lid; i < dk; i = i + 128u) {
                ks[i] = qkv[qb + p.k_off + s * p.nk * dk + kh * dk + i];
            }
            workgroupBarrier();
            let bt = 1.0 / (1.0 + exp(-beta[t * p.beta_stride + s * p.nv + n]));
            let dec = select(1.0, decay, s == 0u);
            var kv = 0.0;
            for (var i: u32 = 0u; i < rows; i = i + 1u) {
                kv = kv + st[i] * dec * ks[r0 + i];
            }
            rkv[lid] = kv;
            workgroupBarrier();
            kv = rkv[lc] + rkv[32u + lc] + rkv[64u + lc] + rkv[96u + lc];
            let vj = qkv[qb + p.v_off + s * p.nv * dv + n * dv + j];
            let delta = bt * (vj - kv);
            for (var i: u32 = 0u; i < rows; i = i + 1u) {
                st[i] = st[i] * dec + ks[r0 + i] * delta;
            }
        }
        var acc = 0.0;
        for (var i: u32 = 0u; i < rows; i = i + 1u) {
            acc = acc + st[i] * qs[r0 + i];
        }
        ro[lid] = acc;
        workgroupBarrier();
        if (rg == 0u) {
            o[t * p.nv * dv + n * dv + j] = ro[lc] + ro[32u + lc] + ro[64u + lc] + ro[96u + lc];
        }
        if ((p.ck_on & 1u) != 0u) {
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

/// DeltaNet output gate. Mode 0 (Qwen3.5, port of LocalMaxxer `gated_norm.comp` with `silu = 1`): `y = w * rms_norm(o_head) *
/// silu(z)` per `(token, value head)`. Mode 1 (Dory2.0): `y = w[group * wstride + i] * rms_norm(o * silu(z))` per
/// `(token, key-head group)` of `d` channels.
pub const DN_GATED_NORM_WGSL: &str = r#"
struct Params {
    d: u32,
    nv: u32,
    eps: f32,
    mode: u32,
    wstride: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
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
    let wo = select(0u, (wg.x % p.nv) * p.wstride, p.mode != 0u);
    var ss = 0.0;
    for (var i: u32 = lid.x; i < p.d; i = i + 128u) {
        var v = o[base + i];
        if (p.mode != 0u) {
            let zv = z[base + i];
            v = v * (zv / (1.0 + exp(-zv)));
        }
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
    let r = 1.0 / sqrt(red[0] / f32(p.d) + p.eps);
    for (var i: u32 = lid.x; i < p.d; i = i + 128u) {
        let zv = z[base + i];
        let sz = zv / (1.0 + exp(-zv));
        if (p.mode != 0u) {
            y[base + i] = w[wo + i] * o[base + i] * sz * r;
        } else {
            y[base + i] = w[i] * o[base + i] * r * sz;
        }
    }
}
"#;

/// Split a packed Qwen3.5 gated-attention Q projection `[t][head][q (hd) | gate (hd)]` into
/// `q [t][head][hd]` and `g [t][head][hd]`.
pub const SPLIT_QGATE_WGSL: &str = r#"
struct Params {
    len: u32,
    hd: u32,
    wg_x: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> g: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.len) {
        return;
    }
    let row = i / p.hd;
    let c = i % p.hd;
    q[i] = src[row * 2u * p.hd + c];
    g[i] = src[row * 2u * p.hd + p.hd + c];
}
"#;

/// Shared expert with a scalar sigmoid gate (Qwen3.5 MoE `ffn_gate_inp_shexp`):
/// `fo[r] += sigmoid(dot(x[r], w)) * sh[r]`, one workgroup per token row.
pub const SHARED_GATE_ADD_WGSL: &str = r#"
struct Params {
    hidden: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> sh: array<f32>;
@group(0) @binding(4) var<storage, read_write> fo: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = wg.x * p.hidden;
    var acc = 0.0;
    for (var i: u32 = lid.x; i < p.hidden; i = i + 256u) {
        acc = acc + x[base + i] * w[i];
    }
    red[lid.x] = acc;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lid.x < off) {
            red[lid.x] = red[lid.x] + red[lid.x + off];
        }
        workgroupBarrier();
    }
    let a = 1.0 / (1.0 + exp(-red[0]));
    for (var i: u32 = lid.x; i < p.hidden; i = i + 256u) {
        fo[base + i] = fo[base + i] + a * sh[base + i];
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DnConvParams {
    ch: u32,
    k: u32,
    n_tok: u32,
    has_bias: u32,
    ck_on: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DnL2Params {
    d: u32,
    nk: u32,
    stride: u32,
    q_scale: f32,
    off: u32,
    heads: u32,
    q_lo: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DnStepParams {
    dk: u32,
    dv: u32,
    nk: u32,
    nv: u32,
    n_tok: u32,
    qkv_stride: u32,
    ck_on: u32,
    m: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    beta_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DnNormParams {
    d: u32,
    nv: u32,
    eps: f32,
    mode: u32,
    wstride: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SplitQGateParams {
    len: u32,
    hd: u32,
    wg_x: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SharedGateParams {
    hidden: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShortConvParams {
    hidden: u32,
    n_tokens: u32,
    l_cache: u32,
    has_bias: u32,
}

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
pub(crate) struct CopyParams {
    pub(crate) len: u32,
    pub(crate) src_off: u32,
    pub(crate) dst_off: u32,
    pub(crate) wg_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ScaleParams {
    pub(crate) len: u32,
    pub(crate) wg_x: u32,
    pub(crate) scale: f32,
    pub(crate) cap: f32,
}

pub(crate) struct Pipes {
    attn: wgpu::ComputePipeline,
    shortconv: wgpu::ComputePipeline,
    pub(crate) copy: wgpu::ComputePipeline,
    pub(crate) add: wgpu::ComputePipeline,
    sigmoid_mul: wgpu::ComputePipeline,
    pub(crate) scale_softcap: wgpu::ComputePipeline,
    dn_conv: wgpu::ComputePipeline,
    dn_l2: wgpu::ComputePipeline,
    dn_step: wgpu::ComputePipeline,
    dn_norm: wgpu::ComputePipeline,
    split_qgate: wgpu::ComputePipeline,
    shared_gate: wgpu::ComputePipeline,
    l_attn: wgpu::BindGroupLayout,
    l_dn_conv: wgpu::BindGroupLayout,
    l_dn_step: wgpu::BindGroupLayout,
    l_ro_rw_rw: wgpu::BindGroupLayout,
    l_shortconv: wgpu::BindGroupLayout,
    pub(crate) l_ro_rw: wgpu::BindGroupLayout,
    pub(crate) l_rw_ro: wgpu::BindGroupLayout,
    pub(crate) l_rw: wgpu::BindGroupLayout,
}

impl Pipes {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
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
        let l_shortconv =
            layout("dec-shortconv", &[uni(0), sto(1, true), sto(2, true), sto(3, true), sto(4, false), sto(5, false)]);
        let l_ro_rw = layout("dec-ro-rw", &[uni(0), sto(1, true), sto(2, false)]);
        let l_rw_ro = layout("dec-rw-ro", &[uni(0), sto(1, false), sto(2, true)]);
        let l_rw = layout("dec-rw", &[uni(0), sto(1, false)]);
        let l_dn_conv = layout(
            "dec-dn-conv",
            &[uni(0), sto(1, true), sto(2, true), sto(3, true), sto(4, false), sto(5, false), sto(6, false)],
        );
        let l_dn_step = layout(
            "dec-dn-step",
            &[
                uni(0),
                sto(1, true),
                sto(2, true),
                sto(3, true),
                sto(4, true),
                sto(5, false),
                sto(6, false),
                sto(7, false),
            ],
        );
        let l_ro_rw_rw = layout("dec-ro-rw-rw", &[uni(0), sto(1, true), sto(2, false), sto(3, false)]);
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
            attn: make("dec-attn", ATTN_DECODE_WGSL, &l_attn),
            shortconv: make("dec-shortconv", SHORTCONV_WGSL, &l_shortconv),
            copy: make("dec-copy", COPY_WGSL, &l_ro_rw),
            add: make("dec-add", ADD_WGSL, &l_rw_ro),
            sigmoid_mul: make("dec-sigmoid-mul", SIGMOID_MUL_WGSL, &l_rw_ro),
            scale_softcap: make("dec-scale-softcap", SCALE_SOFTCAP_WGSL, &l_rw),
            dn_conv: make("dec-dn-conv", DN_CONV_WGSL, &l_dn_conv),
            dn_l2: make("dec-dn-l2", DN_L2NORM_WGSL, &l_rw),
            dn_step: make("dec-dn-step", DN_STEP_WGSL, &l_dn_step),
            dn_norm: make("dec-dn-norm", DN_GATED_NORM_WGSL, &l_attn),
            split_qgate: make("dec-split-qgate", SPLIT_QGATE_WGSL, &l_ro_rw_rw),
            shared_gate: make("dec-shared-gate", SHARED_GATE_ADD_WGSL, &l_attn),
            l_attn,
            l_dn_conv,
            l_dn_step,
            l_ro_rw_rw,
            l_shortconv,
            l_ro_rw,
            l_rw_ro,
            l_rw,
        }
    }
}

/// Ripple value-residual scratch: the scaled embeddings `x0` and `lerp(x0, attn_norm(x), blend)`, `[cap, hidden]` each.
struct VresBufs {
    cap: usize,
    x0: wgpu::Buffer,
    vin: wgpu::Buffer,
}

struct LayerBufs {
    attn_norm: wgpu::Buffer,
    post_attn_norm: Option<wgpu::Buffer>,
    ffn_norm: wgpu::Buffer,
    post_ffn_norm: Option<wgpu::Buffer>,
    q_norm: Option<wgpu::Buffer>,
    k_norm: Option<wgpu::Buffer>,
    conv_w: Option<wgpu::Buffer>,
    conv_b: Option<wgpu::Buffer>,
    router_bias: Option<wgpu::Buffer>,
    /// DeltaNet: `[a_neg (nv) | dt_bias (nv)]` and the gated-norm weight.
    dn_adt: Option<wgpu::Buffer>,
    dn_norm_w: Option<wgpu::Buffer>,
    /// Qwen3.5 MoE shared-expert scalar gate weight `[hidden]`.
    shared_gate: Option<wgpu::Buffer>,
}

/// Per-layer DeltaNet geometry (`None` for attention / ShortConv layers).
#[derive(Clone, Copy)]
struct DnDims {
    qkv_dim: usize,
    d_conv: usize,
    /// Recurrent state floats (DeltaNet `nv * dk * dv`, Mamba-2 `n_head * head_dim * d_state`).
    state: usize,
}

impl DnDims {
    fn conv_floats(&self) -> usize {
        (self.d_conv - 1) * self.qkv_dim
    }
    fn state_floats(&self) -> usize {
        self.state
    }
}

/// GPU-resident Gated DeltaNet state of one sequence. The GPU copy is authoritative (the
/// per-token state is megabytes, so it is never mirrored to the host). Rollback uses
/// per-token checkpoints written during verify chunks (LocalMaxxer `gdn_step` `ck`), and
/// otherwise replays the sequence's own tokens from the last valid state.
struct DnSeq {
    s: Vec<Option<wgpu::Buffer>>,
    conv: Vec<Option<wgpu::Buffer>>,
    ck_s: Vec<Option<wgpu::Buffer>>,
    ck_conv: Vec<Option<wgpu::Buffer>>,
    /// Checkpoint slots allocated per layer (slot `i` = state after `i` tokens of the chunk).
    ck_cap: usize,
    /// `(chunk_start, n_slots)` of the checkpoints written by the last verify chunk.
    ck: Option<(usize, usize)>,
    /// Checkpoint slot to copy back into the live state before the next chunk.
    restore: Option<usize>,
    /// Zero the live state before the next chunk (replay from position 0).
    reset: bool,
    /// Tokens whose effect is in the live state.
    len: usize,
    /// Every token fed to this sequence, for replay after an uncovered rollback.
    hist: Vec<u32>,
    /// A copy of the live state taken by [`GpuDecoder::save_dn_state`] (loop-draft rollback).
    saved: Option<DnSaved>,
}

/// State copy of a [`DnSeq`] at `len` tokens.
struct DnSaved {
    s: Vec<Option<wgpu::Buffer>>,
    conv: Vec<Option<wgpu::Buffer>>,
    len: usize,
}

struct GpuSeq {
    k: Vec<wgpu::Buffer>,
    v: Vec<wgpu::Buffer>,
    /// Per virtual layer KV width of the layers this sequence runs (`0` for skipped / aliased / non-attention layers).
    kv_eff: Vec<usize>,
    conv: Vec<Option<wgpu::Buffer>>,
    dn: Option<DnSeq>,
    conv_dirty: bool,
    cap: usize,
    len: usize,
}

struct Scratch {
    batch_cap: usize,
    logits_rows_cap: usize,
    tap_floats_cap: usize,
    x: wgpu::Buffer,
    xn: wgpu::Buffer,
    q: wgpu::Buffer,
    qn: wgpu::Buffer,
    k: wgpu::Buffer,
    kn: wgpu::Buffer,
    v: wgpu::Buffer,
    g: wgpu::Buffer,
    attn: wgpu::Buffer,
    sc_bcx: wgpu::Buffer,
    sc_y: wgpu::Buffer,
    q_packed: wgpu::Buffer,
    dn_qkv: wgpu::Buffer,
    dn_c: wgpu::Buffer,
    dn_z: wgpu::Buffer,
    dn_a: wgpu::Buffer,
    dn_b: wgpu::Buffer,
    dn_o: wgpu::Buffer,
    dn_y: wgpu::Buffer,
    /// Dory2.0 Gated DeltaProduct raw value / key / query projections (gathered into `dn_qkv`).
    dp_v: wgpu::Buffer,
    dp_k: wgpu::Buffer,
    dp_q: wgpu::Buffer,
    /// Dory2.0 key Gram entries `[m, n_k_heads, 16]` of the fused conv / scan kernels.
    d_gram: wgpu::Buffer,
    /// Dory2.0 loop state, input-block output and `state + input` (`[m, hidden]` each).
    d_state: wgpu::Buffer,
    d_input: wgpu::Buffer,
    d_li: wgpu::Buffer,
    o: wgpu::Buffer,
    on: wgpu::Buffer,
    fg: wgpu::Buffer,
    fu: wgpu::Buffer,
    fm: wgpu::Buffer,
    fo: wgpu::Buffer,
    fon: wgpu::Buffer,
    // MoE scratch (only sized > 4 floats when `max_experts > 0`)
    moe_logits: wgpu::Buffer,
    moe_route: wgpu::Buffer,
    moe_jobs: wgpu::Buffer,
    /// Second (down-bank) job table and the indirect dispatch records of the Nemotron-H expert-grouped path.
    moe_jobs_dn: wgpu::Buffer,
    moe_args: wgpu::Buffer,
    moe_fg: wgpu::Buffer,
    moe_fu: wgpu::Buffer,
    moe_fm: wgpu::Buffer,
    moe_fd: wgpu::Buffer,
    moe_shared_fo: wgpu::Buffer,
    /// CPU-computed non-resident expert output `[m, hidden]` of a split MoE layer.
    moe_cold: wgpu::Buffer,
    /// Next layer's router logits applied to this layer's FFN input, and the predicted route.
    moe_pred: wgpu::Buffer,
    /// Residual passed through a target layer's pre-FFN norm (`[PRED_ROWS, hidden]`).
    moe_pred_xn: wgpu::Buffer,
    /// Gate candidates per lead (`MAX_LEAD` buffers of `[PRED_ROWS, cands, 2]` words).
    moe_pred_route: Vec<wgpu::Buffer>,
    /// Split-MoE readback: route `[m * top_k * 2]` then layer input `[m, hidden]`.
    staging_seg: wgpu::Buffer,
    // Final norm / LM head scratch
    xf_in: wgpu::Buffer,
    xf: wgpu::Buffer,
    xf_one: wgpu::Buffer,
    logits_one: wgpu::Buffer,
    logits: wgpu::Buffer,
    kv_out: wgpu::Buffer,
    conv_out: wgpu::Buffer,
    cos_g: wgpu::Buffer,
    sin_g: wgpu::Buffer,
    cos_s: wgpu::Buffer,
    sin_s: wgpu::Buffer,
    tap_out: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
    staging_kv: wgpu::Buffer,
    staging_conv: wgpu::Buffer,
    staging_tap: wgpu::Buffer,
}

impl Scratch {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        device: &wgpu::Device,
        d: &DecodeDesc,
        max_kv: usize,
        kv_out_per_tok: usize,
        conv_total_floats: usize,
        has_shortconv: bool,
        batch_cap: usize,
        logits_rows_cap: usize,
        tap_floats_cap: usize,
    ) -> Self {
        let m = batch_cap.max(1);
        let lr = logits_rows_cap.max(1);
        let h = d.hidden;
        let q_dim = d.n_q_heads * d.head_dim;
        let half = (d.rope_dim / 2).max(1);
        let dense_inter = d.max_dense_inter.max(1);
        let moe_slots = (m * d.max_top_k).max(1);
        let moe_inter = d.max_expert_inter.max(1);
        let moe_exp = d.max_experts.max(1);
        let pred_cand_cap = pred_cands(d.max_top_k.max(1), moe_exp).max(1);
        let has_moe = d.max_experts > 0;
        let moe_sz = |n: usize| if has_moe { n } else { 4 };
        let sc_sz = |n: usize| if has_shortconv { n } else { 4 };
        let (mut dn_qkv, mut dn_v, mut dn_nv, mut packed) = (0usize, 0usize, 0usize, false);
        let (mut dp_v, mut dp_k, mut dp_q, mut dp_gram) = (0usize, 0usize, 0usize, 0usize);
        for l in &d.layers {
            match &l.mixer {
                DecodeMixer::DeltaNet { n_k_heads, n_v_heads, head_k_dim, head_v_dim, householder, dp, .. } => {
                    let (kd, vd) = (n_k_heads * head_k_dim, n_v_heads * head_v_dim);
                    if dp.is_some() {
                        dn_qkv = dn_qkv.max(householder * vd + (householder + 1) * kd);
                        dn_nv = dn_nv.max(householder * n_v_heads);
                        dp_v = dp_v.max(householder * vd);
                        dp_k = dp_k.max(householder * kd);
                        dp_q = dp_q.max(kd);
                        dp_gram = dp_gram.max(n_k_heads * 16);
                    } else {
                        dn_qkv = dn_qkv.max(2 * kd + vd);
                    }
                    dn_v = dn_v.max(vd);
                    dn_nv = dn_nv.max(*n_v_heads);
                }
                // Mamba-2 reuses the DeltaNet scratch: `dn_qkv` = in_proj output, `dn_c` = conv output,
                // `dn_o` / `dn_y` = scan / gated-norm output.
                DecodeMixer::Mamba2 { d_inner, d_state, n_group, n_head, .. } => {
                    dn_qkv = dn_qkv.max(2 * d_inner + 2 * n_group * d_state + n_head);
                    dn_v = dn_v.max(*d_inner);
                    dn_nv = dn_nv.max(*n_head); // chunked SSD scan: dt / cumulative-decay scratch
                }
                DecodeMixer::Attention { gate_packed: true, .. } => packed = true,
                _ => {}
            }
        }
        Self {
            batch_cap: m,
            logits_rows_cap: lr,
            tap_floats_cap,
            x: scratch_buf(device, "x", m * h),
            xn: scratch_buf(device, "xn", m * h),
            q: scratch_buf(device, "q", m * q_dim),
            qn: scratch_buf(device, "qn", m * q_dim),
            k: scratch_buf(device, "k", m * max_kv),
            kn: scratch_buf(device, "kn", m * max_kv),
            v: scratch_buf(device, "v", m * max_kv),
            g: scratch_buf(device, "g", m * q_dim),
            attn: scratch_buf(device, "attn", m * q_dim),
            sc_bcx: scratch_buf(device, "sc_bcx", sc_sz(m * 3 * h)),
            sc_y: scratch_buf(device, "sc_y", sc_sz(m * h)),
            q_packed: scratch_buf(device, "q_packed", if packed { m * 2 * q_dim } else { 4 }),
            dn_qkv: scratch_buf(device, "dn_qkv", (m * dn_qkv).max(4)),
            dn_c: scratch_buf(device, "dn_c", (m * dn_qkv).max(4)),
            dn_z: scratch_buf(device, "dn_z", (m * dn_v).max(4)),
            dn_a: scratch_buf(device, "dn_a", (m * dn_nv).max(4)),
            dn_b: scratch_buf(device, "dn_b", (m * dn_nv).max(4)),
            dn_o: scratch_buf(device, "dn_o", (m * dn_v).max(4)),
            dn_y: scratch_buf(device, "dn_y", (m * dn_v).max(4)),
            dp_v: scratch_buf(device, "dp_v", (m * dp_v).max(4)),
            dp_k: scratch_buf(device, "dp_k", (m * dp_k).max(4)),
            dp_q: scratch_buf(device, "dp_q", (m * dp_q).max(4)),
            d_gram: scratch_buf(device, "d_gram", (m * dp_gram).max(4)),
            d_state: scratch_buf(device, "d_state", if d.dory.is_some() { m * h } else { 4 }),
            d_input: scratch_buf(device, "d_input", if d.dory.is_some() { m * h } else { 4 }),
            d_li: scratch_buf(device, "d_li", if d.dory.is_some() { m * h } else { 4 }),
            o: scratch_buf(device, "o", m * h),
            on: scratch_buf(device, "on", m * h),
            fg: scratch_buf(device, "fg", m * dense_inter),
            fu: scratch_buf(device, "fu", m * dense_inter),
            fm: scratch_buf(device, "fm", m * dense_inter),
            fo: scratch_buf(device, "fo", m * h),
            fon: scratch_buf(device, "fon", m * h),
            moe_logits: scratch_buf(device, "moe_logits", moe_sz(m * moe_exp)),
            moe_route: scratch_buf(device, "moe_route", moe_sz(moe_slots * 2)),
            moe_jobs: scratch_buf(device, "moe_jobs", moe_sz(moe_slots * MOE_JOB_STRIDE)),
            moe_jobs_dn: scratch_buf(device, "moe_jobs_dn", moe_sz(moe_slots * MOE_JOB_STRIDE)),
            moe_args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("moe_args"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            moe_fg: scratch_buf(device, "moe_fg", moe_sz(moe_slots * moe_inter)),
            moe_fu: scratch_buf(device, "moe_fu", moe_sz(moe_slots * moe_inter)),
            moe_fm: scratch_buf(device, "moe_fm", moe_sz(moe_slots * moe_inter)),
            moe_fd: scratch_buf(device, "moe_fd", moe_sz(moe_slots * h)),
            moe_shared_fo: scratch_buf(device, "moe_shared_fo", moe_sz(m * h)),
            moe_cold: scratch_buf(device, "moe_cold", moe_sz(m * h)),
            moe_pred: scratch_buf(device, "moe_pred", moe_sz(PRED_ROWS * moe_exp)),
            moe_pred_xn: scratch_buf(device, "moe_pred_xn", moe_sz(PRED_ROWS * h)),
            moe_pred_route: (0..MAX_LEAD)
                .map(|_| scratch_buf(device, "moe_pred_route", moe_sz(PRED_ROWS * 2 * pred_cand_cap)))
                .collect(),
            staging_seg: staging_buf(
                device,
                "staging_seg",
                moe_sz(moe_slots * 2 + m * h + MAX_LEAD * PRED_ROWS * 2 * pred_cand_cap),
            ),
            xf_in: scratch_buf(device, "xf_in", lr * h),
            xf: scratch_buf(device, "xf", lr * h),
            xf_one: scratch_buf(device, "xf_one", h),
            logits_one: scratch_buf(device, "logits_one", d.vocab),
            logits: scratch_buf(device, "logits", lr * d.vocab),
            kv_out: scratch_buf(device, "kv_out", (m * kv_out_per_tok).max(4)),
            conv_out: scratch_buf(device, "conv_out", conv_total_floats.max(4)),
            cos_g: scratch_buf(device, "cos_g", m * half),
            sin_g: scratch_buf(device, "sin_g", m * half),
            cos_s: scratch_buf(device, "cos_s", m * half),
            sin_s: scratch_buf(device, "sin_s", m * half),
            tap_out: scratch_buf(device, "tap_out", tap_floats_cap.max(4)),
            staging_logits: staging_buf(device, "staging_logits", lr * d.vocab),
            staging_kv: staging_buf(device, "staging_kv", (m * kv_out_per_tok).max(4)),
            staging_conv: staging_buf(device, "staging_conv", conv_total_floats.max(4)),
            staging_tap: staging_buf(device, "staging_tap", tap_floats_cap.max(4)),
        }
    }
}

/// One step of the resident graph's layer program: a layer (`ph` physical weights, `v` virtual cache / state index,
/// `cond` = float offset of its Dory2.0 conditioning row) or one of the Dory2.0 loop-seam operations.
enum Step {
    Layer {
        ph: usize,
        v: usize,
        cond: Option<usize>,
    },
    /// Input block done: `state = input_h = x`.
    Capture,
    /// Loop `k` entry: `x = entry(state + input_h)`.
    Enter(usize),
    /// Loop `k` exit: blend the loop output `x` into `state`.
    Exit(usize),
    /// Recurrent block done: `x = state`.
    Final,
}

pub(crate) struct GpuDecoder {
    desc: DecodeDesc,
    pipes: Pipes,
    /// Fused norm / QKV-epilogue / split-KV attention / gate-up kernels.
    fused: FusedPipes,
    /// Per physical layer: `[q_norm | k_norm]` (`2 * head_dim` floats) read by the fused QKV epilogue.
    fused_qkw: Vec<Option<wgpu::Buffer>>,
    /// Split-KV partials `[n_q_heads * MAX_SPLITS * (head_dim + 2)]`.
    attn_part: wgpu::Buffer,
    /// Ripple value-residual scratch (`x0` and the lerped V input), grown with the batch.
    vres: Option<VresBufs>,
    /// MiMo-V2 attention kernels (V pad, sink attention) and per-layer sink buffers.
    mimo: mimo::MimoPipes,
    /// Nemotron-H Mamba-2 / squared-ReLU kernels.
    ssm: ssm::SsmPipes,
    /// Nemotron-H fusions (add+RMSNorm, fused router+jobs, expert-grouped jobs, relu2/combine fusions).
    nemh: nemh::NemhPipes,
    /// Dispatches recorded by the latest forward (tests and `TLLM_WGPU_DEBUG`).
    pub(crate) last_dispatches: std::sync::atomic::AtomicUsize,
    /// Dory2.0 loop-conditioning / DeltaProduct kernels.
    dory: dory::DoryPipes,
    /// Per-`K` Dory2.0 conditioning tables (layer rows, loop seam rows, `state_update` bias, `softplus(state_alpha)`).
    dory_tabs: HashMap<usize, wgpu::Buffer>,
    dory_entry_norm: Option<wgpu::Buffer>,
    /// Virtual layer -> KV cache slot (identity unless Dory2.0 last-loop KV mode).
    kv_slot: Vec<usize>,
    /// Float offset (per token) of each KV slot in `kv_out`: `sum(2 * kv_dim)` of the slots before it.
    kv_prefix: Vec<usize>,
    layers: Vec<LayerBufs>,
    dummy_bias: wgpu::Buffer,
    /// Writable placeholder for unused read-write bindings (never aliases `dummy_bias`).
    dummy_rw: wgpu::Buffer,
    out_norm: wgpu::Buffer,
    s: Scratch,
    params: wgpu::Buffer,
    seqs: HashMap<SeqId, GpuSeq>,
    kv_dims: Vec<usize>,
    conv_dims: Vec<usize>,
    conv_total_floats: usize,
    has_shortconv: bool,
    /// Per-layer DeltaNet geometry (empty when the model has no DeltaNet layers).
    dn_dims: Vec<Option<DnDims>>,
    /// Per layer: number of VRAM-resident routed experts when the layer splits, else `usize::MAX`.
    moe_hot: Vec<usize>,
    /// Which expert sits in which VRAM slot of each split MoE layer (see [`ExpertSlots`]).
    moe_cache: std::sync::Mutex<MoeCache>,
    /// Host-memory expert tier of the split layers (discrete GPUs), see [`crate::host_tier`].
    tier: Option<crate::host_tier::TierState>,
    max_kv: usize,
    kv_out_per_tok: usize,
    max_tokens: usize,
    /// Two-stage GPU argmax / top-k over the logits row (`None` when the vocabulary is too wide).
    sampler: Option<GpuSampler>,
    /// Sampling the next single-row chunk should do on the GPU instead of reading the logits.
    sample_req: Option<SampleReq>,
    /// Result of the last chunk that ran with a [`SampleReq`].
    sample_out: Option<SampleCandidates>,
}

static REJECT_REASON: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn set_reject_reason(why: &str) {
    if !why.is_empty() {
        tracing::warn!(reason = why, "GPU graph disabled; tokens take the slower per-op path");
    }
    if let Ok(mut g) = REJECT_REASON.lock() {
        *g = why.to_owned();
    }
}

/// Why the last [`GpuDecoder::new`] returned `None` (empty when it did not, or gave no reason).
pub(crate) fn reject_reason() -> String {
    REJECT_REASON.lock().map(|g| g.clone()).unwrap_or_default()
}

pub(crate) fn f32_buf(device: &wgpu::Device, label: &str, data: &[f32]) -> wgpu::Buffer {
    let mut v = data.to_vec();
    v.resize(v.len().div_ceil(4) * 4, 0.0);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(&v),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

pub(crate) fn scratch_buf(device: &wgpu::Device, label: &str, floats: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: ((floats.div_ceil(4) * 4) * 4).max(16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(crate) fn staging_buf(device: &wgpu::Device, label: &str, floats: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: ((floats * 4).max(4)) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Records all dispatches of one forward batch into a single compute pass.
pub(crate) struct Rec<'a> {
    pub(crate) device: &'a wgpu::Device,
    pub(crate) queue: &'a wgpu::Queue,
    pub(crate) params: &'a wgpu::Buffer,
    /// `None` only while a split MoE segment is being read back.
    pub(crate) pass: Option<wgpu::ComputePass<'static>>,
    pub(crate) slot: usize,
    pub(crate) max_wg: u32,
    /// The encoder the pass was begun on; only kept (`Some`) by the decode graph so a kernel-profiling
    /// [`profile::GpuTimer`] can open one timestamped pass per dispatch. Split points take it with [`Rec::enc`].
    pub(crate) enc: Option<wgpu::CommandEncoder>,
    pub(crate) timer: Option<crate::profile::GpuTimer>,
}

impl Pipes {
    pub(crate) fn names(&self, out: &mut HashMap<usize, String>) {
        let mut add = |p: &wgpu::ComputePipeline, n: &str| {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        };
        add(&self.attn, "attn/decode");
        add(&self.shortconv, "conv/shortconv");
        add(&self.copy, "elem/copy");
        add(&self.add, "elem/add");
        add(&self.sigmoid_mul, "elem/sigmoid_mul");
        add(&self.scale_softcap, "elem/scale_softcap");
        add(&self.dn_conv, "conv/dn_conv");
        add(&self.dn_l2, "gdp/l2norm");
        add(&self.dn_step, "gdp/delta_step");
        add(&self.dn_norm, "gdp/gated_norm");
        add(&self.split_qgate, "elem/split_qgate");
        add(&self.shared_gate, "elem/shared_gate");
    }
}

impl GpuDecoder {
    /// Pipeline-address -> `group/kernel` names for the kernel profiler (`TLLM_WGPU_PROFILE=kernels`).
    fn kernel_names(&self, accel: &WgpuAccel) -> HashMap<usize, String> {
        let mut out = HashMap::new();
        self.pipes.names(&mut out);
        self.fused.names(&mut out);
        self.mimo.names(&mut out);
        self.ssm.names(&mut out);
        self.nemh.names(&mut out);
        self.dory.names(&mut out);
        base_kernel_names(&accel.pipelines, &mut out);
        out
    }
}

/// Names the shared engine pipelines (norms, matvec / GEMM / `mul_mat_id` per quant) for the kernel profiler.
pub(crate) fn base_kernel_names(pl: &crate::shaders::WgpuComputePipelines, out: &mut HashMap<usize, String>) {
    {
        use GgmlType as T;
        let mut add = |p: &wgpu::ComputePipeline, n: String| {
            out.insert(p as *const wgpu::ComputePipeline as usize, n);
        };
        add(&pl.rms_norm, "norm/rms".into());
        add(&pl.rope, "elem/rope".into());
        add(&pl.silu_mul, "elem/silu_mul".into());
        add(&pl.gelu_mul, "elem/gelu_mul".into());
        add(&pl.attn_prefill, "attn/prefill".into());
        add(&pl.attn_prefill_t128, "attn/prefill".into());
        add(&pl.attn_prefill_t256, "attn/prefill".into());
        add(&pl.moe.route, "moe/route".into());
        add(&pl.moe.pack_jobs, "moe/pack_jobs".into());
        add(&pl.moe.tile_jobs, "moe/tile_jobs".into());
        add(&pl.moe.combine, "moe/combine".into());
        for ty in [
            T::F32,
            T::F16,
            T::BF16,
            T::Q2_0,
            T::Q4_0,
            T::Q4_1,
            T::Q5_0,
            T::Q5_1,
            T::Q8_0,
            T::Q2K,
            T::Q3K,
            T::Q4K,
            T::Q5K,
            T::Q6K,
            T::IQ4NL,
            T::IQ4XS,
            T::IQ1S,
            T::IQ1M,
            T::IQ2XXS,
            T::IQ2XS,
            T::IQ2S,
            T::IQ3XXS,
            T::IQ3S,
            T::Q1_0,
            T::MXFP4,
            T::NVFP4,
        ] {
            if let Some((p, _)) = pl.matvec_pipeline(ty) {
                add(p, format!("matvec/{ty:?}"));
            }
            if let Some((p, _)) = pl.matvec_pipeline_for(ty, 3072) {
                add(p, format!("matvec/{ty:?}"));
            }
            // Every tile variant of the dense GEMM carries the same profiler label.
            for (n_out, rows) in [(usize::MAX >> 4, usize::MAX >> 4), (2560, 512), (64, 64)] {
                if let Some(p) = pl.gemm_pipeline_for(ty, 3072, n_out, rows) {
                    add(p, format!("gemm/{ty:?}"));
                }
            }
            if let Some(p) = pl.moe.mul_mat_id_pipeline(ty) {
                add(p, format!("moe/mul_mat_id_{ty:?}"));
            }
            if let Some(p) = pl.moe.mul_mat_id_pipeline_for(ty, 3072) {
                add(p, format!("moe/mul_mat_id_{ty:?}"));
            }
            for v in 0..2 {
                if let Some(p) = pl.moe.tiled_pipeline(ty, 3072, v) {
                    add(p, format!("moe/tile_{ty:?}"));
                }
            }
        }
        add(&pl.matvec_bf16_4r, "matvec/BF16".into());
        add(&pl.matvec_f16_4r, "matvec/F16".into());
    }
}

/// One cached dispatch of the parameter ring (see [`Rec::dispatch_any`]).
struct SlotCache {
    layout: usize,
    key: Vec<(wgpu::Buffer, u64, u64)>,
    params: Vec<u8>,
    bg: wgpu::BindGroup,
}

/// Bumped for every opened device: wgpu object ids are only unique per instance, so a bind group cached for a
/// previous device could otherwise compare equal to a new device's buffers.
pub(crate) static BG_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    static BG_CACHE_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Per parameter ring, per slot: the last bind group and parameter bytes recorded there.
    static BG_CACHE: std::cell::RefCell<HashMap<wgpu::Buffer, Vec<Option<SlotCache>>>> =
        std::cell::RefCell::new(HashMap::new());
}

enum Dispatch<'a> {
    Direct((u32, u32, u32)),
    Indirect(&'a wgpu::Buffer, u64),
}

impl<'a> Rec<'a> {
    /// The encoder (decode graph only; valid while no compute pass is open on it).
    pub(crate) fn enc(&mut self) -> &mut wgpu::CommandEncoder {
        self.enc.as_mut().expect("Rec has no encoder")
    }

    /// With kernel profiling on: end the current pass and open a fresh one timestamped around the next dispatch.
    fn begin_timed_pass(&mut self, pipeline: &wgpu::ComputePipeline) {
        let (Some(timer), Some(enc)) = (self.timer.as_mut(), self.enc.as_mut()) else { return };
        if self.pass.is_none() {
            return;
        }
        self.pass = None;
        let (set, slot) = timer.next(self.device, pipeline);
        self.pass = Some(
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_forward_timed"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: timer.set(set),
                    beginning_of_pass_write_index: Some(slot),
                    end_of_pass_write_index: Some(slot + 1),
                }),
            })
            .forget_lifetime(),
        );
    }

    /// Submit everything recorded so far and keep recording into a fresh encoder / pass, so the GPU executes finished
    /// layers while the host records the rest (record time is otherwise dead GPU time before the single submit).
    /// Parameter slots are distinct per dispatch and `write_buffer`s apply in queue order, so later writes cannot touch
    /// in-flight work. No-op while kernel timing (one timestamped pass per dispatch) is active.
    pub(crate) fn flush_submit(&mut self) {
        if self.timer.is_some() || self.pass.is_none() || self.enc.is_none() {
            return;
        }
        self.pass = None;
        let fresh = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_forward") });
        let old = self.enc.replace(fresh).expect("checked above");
        crate::profile::submit(self.queue, old.finish());
        if let Some(enc) = self.enc.as_mut() {
            self.pass = Some(
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu_forward"),
                    timestamp_writes: None,
                })
                .forget_lifetime(),
            );
        }
    }

    pub(crate) fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: &[&dyn crate::wview::AsWeight],
        param: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        let res: Vec<wgpu::BindingResource> = bufs.iter().map(|b| b.binding()).collect();
        self.dispatch_res(pipeline, layout, res, param, groups)
    }

    pub(crate) fn dispatch_res(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: Vec<wgpu::BindingResource<'_>>,
        param: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        self.dispatch_any(pipeline, layout, bufs, param, Dispatch::Direct(groups))
    }

    /// Like [`Self::dispatch`] with the workgroup counts read by the GPU from `args` at byte `offset`
    /// (3 x `u32`; the buffer needs `INDIRECT` usage).
    pub(crate) fn dispatch_indirect(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: &[&dyn crate::wview::AsWeight],
        param: &[u8],
        args: &wgpu::Buffer,
        offset: u64,
    ) -> Result<()> {
        let res: Vec<wgpu::BindingResource> = bufs.iter().map(|b| b.binding()).collect();
        self.dispatch_any(pipeline, layout, res, param, Dispatch::Indirect(args, offset))
    }

    fn dispatch_any(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: Vec<wgpu::BindingResource<'_>>,
        param: &[u8],
        how: Dispatch<'_>,
    ) -> Result<()> {
        if self.slot >= PARAM_SLOTS {
            bail!("decode graph exceeds the parameter ring ({PARAM_SLOTS} dispatches)");
        }
        let offset = self.slot as u64 * PARAM_SLOT;
        let slot = self.slot;
        self.slot += 1;
        // Per-slot cache (keyed by the parameter ring, so every graph sharing `Rec` benefits): the same slot of the
        // next token almost always binds the same buffers with the same parameters, so reuse its bind group and skip
        // the parameter upload when the bytes did not change. Both are measurable host time at ~1000 dispatches/token.
        let mut key: Vec<(wgpu::Buffer, u64, u64)> = Vec::with_capacity(bufs.len());
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mut cacheable = *ON.get_or_init(|| std::env::var_os("TLLM_WGPU_NO_BG_CACHE").is_none());
        for b in &bufs {
            match b {
                wgpu::BindingResource::Buffer(bb) => {
                    key.push((bb.buffer.clone(), bb.offset, bb.size.map_or(0, |n| n.get())));
                }
                _ => cacheable = false,
            }
        }
        let layout_id = layout as *const wgpu::BindGroupLayout as usize;
        let ring_id = self.params.clone();
        let generation = BG_GENERATION.load(std::sync::atomic::Ordering::Relaxed);
        if BG_CACHE_GEN.with(|g| g.replace(generation)) != generation {
            BG_CACHE.with(|c| c.borrow_mut().clear());
        }
        let hit = cacheable
            && BG_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                let ring = c.entry(ring_id.clone()).or_default();
                if ring.len() <= slot {
                    ring.resize_with(slot + 1, || None);
                }
                match &mut ring[slot] {
                    Some(e) if e.layout == layout_id && e.key == key => {
                        if e.params != param {
                            e.params.clear();
                            e.params.extend_from_slice(param);
                            self.queue.write_buffer(self.params, offset, param);
                        }
                        true
                    }
                    _ => false,
                }
            });
        if !hit {
            self.queue.write_buffer(self.params, offset, param);
        }
        let make_bg = |bufs: Vec<wgpu::BindingResource<'_>>| {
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
            self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
        };
        let bg = if hit {
            BG_CACHE.with(|c| c.borrow()[&ring_id][slot].as_ref().map(|e| e.bg.clone())).expect("cache hit")
        } else {
            let bg = make_bg(bufs);
            if cacheable {
                let entry = SlotCache { layout: layout_id, key, params: param.to_vec(), bg: bg.clone() };
                BG_CACHE.with(|c| {
                    let mut c = c.borrow_mut();
                    let ring = c.entry(ring_id.clone()).or_default();
                    if ring.len() <= slot {
                        ring.resize_with(slot + 1, || None);
                    }
                    ring[slot] = Some(entry);
                });
            }
            bg
        };
        if self.timer.is_some() {
            self.begin_timed_pass(pipeline);
        }
        let pass = self.pass.as_mut().context("compute pass closed")?;
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        match how {
            Dispatch::Direct(g) => pass.dispatch_workgroups(g.0, g.1, g.2),
            Dispatch::Indirect(buf, off) => pass.dispatch_workgroups_indirect(buf, off),
        }
        Ok(())
    }

    pub(crate) fn elem_groups(&self, len: usize) -> (u32, u32) {
        tiled_workgroups((len as u32).div_ceil(256), self.max_wg)
    }
}

pub(crate) fn check_kquant_align(ty: GgmlType, n_in: usize) -> bool {
    match ty {
        GgmlType::Q2K
        | GgmlType::Q3K
        | GgmlType::Q4K
        | GgmlType::Q5K
        | GgmlType::Q6K
        | GgmlType::IQ3S
        | GgmlType::IQ3XXS
        | GgmlType::IQ2XXS
        | GgmlType::IQ2XS
        | GgmlType::IQ2S
        | GgmlType::IQ1S
        | GgmlType::IQ1M
        | GgmlType::IQ4XS
        | GgmlType::Q8K
        | GgmlType::TQ1_0
        | GgmlType::TQ2_0 => n_in.is_multiple_of(256),
        GgmlType::IQ4NL | GgmlType::FP8E4M3 => n_in.is_multiple_of(32),
        GgmlType::Q1_0 => n_in.is_multiple_of(128),
        GgmlType::Q2_0 | GgmlType::NVFP4 => n_in.is_multiple_of(64),
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::MXFP4 => {
            n_in.is_multiple_of(32)
        }
        _ => true,
    }
}

/// Dense weights of one physical layer the GPU graph multiplies by (mixer + FFN, shared experts included).
pub(crate) fn layer_dense_names(l: &crate::cpu::DecodeLayer) -> Vec<&str> {
    let mut dense_names: Vec<&str> = Vec::new();
    {
        match &l.mixer {
            DecodeMixer::Attention { wq, wk, wv, wo, w_attn_gate, .. } => {
                dense_names.extend([wq.as_str(), wk.as_str(), wv.as_str(), wo.as_str()]);
                if let Some(g) = w_attn_gate {
                    dense_names.push(g.as_str());
                }
            }
            DecodeMixer::ShortConv { in_proj, out_proj, .. } => {
                dense_names.extend([in_proj.as_str(), out_proj.as_str()]);
            }
            DecodeMixer::DeltaNet { qkv, z, alpha, beta, out, dp, .. } => {
                dense_names.extend([qkv.as_str(), z.as_str(), alpha.as_str(), beta.as_str(), out.as_str()]);
                if let Some(dp) = dp {
                    dense_names.extend([dp.wk.as_str(), dp.wq.as_str()]);
                }
            }
            DecodeMixer::Mamba2 { in_proj, out_proj, .. } => {
                dense_names.extend([in_proj.as_str(), out_proj.as_str()]);
            }
            DecodeMixer::None => {}
        }
        match &l.ffn {
            DecodeFfn::Dense { gate, up, down, .. } => {
                // The Dory2.0 MLP is ungated (empty gate name).
                dense_names.extend([gate.as_str(), up.as_str(), down.as_str()].into_iter().filter(|n| !n.is_empty()));
            }
            DecodeFfn::None => {}
            DecodeFfn::Moe { router, shared, .. } => {
                dense_names.push(router.as_str());
                if let Some((sg, su, sd, _)) = shared {
                    // The Nemotron-H shared expert is ungated (empty gate name).
                    dense_names.extend([sg.as_str(), su.as_str(), sd.as_str()].into_iter().filter(|n| !n.is_empty()));
                }
            }
        }
    }
    dense_names
}

/// Every dense weight the resident graph needs: the LM head, each layer's and the Dory2.0 extras.
pub(crate) fn dense_weight_names(desc: &DecodeDesc) -> Vec<&str> {
    let mut dense_names: Vec<&str> = vec![desc.lm_head.as_str()];
    for l in &desc.layers {
        dense_names.extend(layer_dense_names(l));
    }
    if let Some(dy) = &desc.dory {
        dense_names.push(dy.state_update.as_str());
        for (down, up) in dy.adapters.iter().flatten() {
            dense_names.extend([down.as_str(), up.as_str()]);
        }
    }
    dense_names
}

impl GpuDecoder {
    /// Build the GPU-resident decoder/prefiller when every layer weight (and, for MoE models,
    /// every routed expert bank in a single contiguous GPU buffer) is resident in VRAM.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        set_reject_reason("");
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some() {
            set_reject_reason("TLLM_WGPU_NO_RESIDENT_DECODE is set");
            return None;
        }
        let Some(desc) = inner.decode_desc() else {
            // Not a warning: Inkling-2 has its own graph, checked next by the caller.
            if let Ok(mut g) = REJECT_REASON.lock() {
                *g = "this model's layer layout has no GPU graph yet".to_owned();
            }
            return None;
        };
        let device = &accel.device;
        let dense_names = dense_weight_names(&desc);
        for n in &dense_names {
            // `<fused>#q|k|v` (MiMo split QKV) are row ranges of the fused tensor.
            let full = *n;
            let n = full.split('#').next().unwrap_or(full);
            let ty = inner.gguf.tensor(n).map(|t| format!("{:?}", t.ty)).unwrap_or_default();
            let Some(w) = accel.gpu_weight(full) else {
                let why = if inner
                    .gguf
                    .tensor(n)
                    .is_ok_and(|t| !crate::shaders::has_wgsl_matvec_for(t.ty, t.dims[0] as usize))
                {
                    format!("{n} ({ty}) has no GPU kernel for its quant type")
                } else {
                    format!("{n} ({ty}) did not fit the GPU budget")
                };
                set_reject_reason(&why);
                return None;
            };
            if accel.pipelines.matvec_pipeline(w.ty).is_none() {
                set_reject_reason(&format!("{n} ({ty}) has no GPU matvec pipeline"));
                return None;
            }
            let t = inner.gguf.tensor(n).ok()?;
            let n_in = *t.dims.first()? as usize;
            if !check_kquant_align(w.ty, n_in) {
                set_reject_reason(&format!("{n} ({ty}) row length {n_in} is not a whole number of quant blocks"));
                return None;
            }
        }
        // Experts `0..moe_hot[il]` of each MoE layer run inside the GPU graph; when a layer's
        // banks do not hold every expert (model larger than VRAM), the graph splits there
        // (Strata stream mode / LocalMaxxer macOS relay): it reads back only the routing and the
        // layer input, the CPU computes the non-resident experts, and the GPU continues.
        let moe_hot: Vec<usize> = desc
            .layers
            .iter()
            .map(|l| {
                let DecodeFfn::Moe { gate_exps, up_exps, down_exps, n_experts, .. } = &l.ffn else {
                    return usize::MAX;
                };
                let mut hot = *n_experts;
                for name in [gate_exps, up_exps, down_exps].into_iter().filter(|n| !n.is_empty()) {
                    hot = match accel.expert_banks.get(name.as_str()) {
                        Some(b)
                            if b.chunks.len() == 1
                                && accel.pipelines.moe.mul_mat_id_pipeline(b.ty).is_some()
                                && check_kquant_align(b.ty, b.n_in) =>
                        {
                            hot.min(b.n_vram_experts)
                        }
                        _ => 0,
                    };
                }
                if hot >= *n_experts {
                    usize::MAX
                } else {
                    tracing::info!(resident = hot, total = n_experts, "MoE layer split: non-resident experts on CPU");
                    hot
                }
            })
            .collect();
        let hd = desc.head_dim;
        let kv_dims: Vec<usize> = inner.decode_kv_dims().to_vec();
        // Dory2.0 runs `n_input + n_loops * n_recurrent + n_output` virtual layers over the physical ones; every
        // per-layer cache / state array below is virtual, the weights stay physical (`vmap`).
        let vmap: Vec<usize> = match &desc.dory {
            Some(dy) => (0..dy.cfg.n_virtual()).map(|v| dy.cfg.physical(v)).collect(),
            None => (0..desc.layers.len()).collect(),
        };
        let kv_slot: Vec<usize> = match &desc.dory {
            Some(dy) => (0..vmap.len()).map(|v| dy.cfg.cache_slot(v)).collect(),
            None => (0..vmap.len()).collect(),
        };
        if kv_dims.len() != vmap.len() {
            set_reject_reason("KV layout does not match the layer layout");
            return None;
        }
        let mut kv_prefix = Vec::with_capacity(kv_dims.len());
        let mut acc = 0usize;
        for &d in &kv_dims {
            kv_prefix.push(acc);
            acc += 2 * d;
        }
        let dn_dims: Vec<Option<DnDims>> = vmap
            .iter()
            .map(|&ph| match &desc.layers[ph].mixer {
                DecodeMixer::DeltaNet {
                    n_k_heads, n_v_heads, head_k_dim, head_v_dim, d_conv, householder, dp, ..
                } => {
                    let (kd, vd) = (n_k_heads * head_k_dim, n_v_heads * head_v_dim);
                    Some(DnDims {
                        qkv_dim: if dp.is_some() { householder * vd + (householder + 1) * kd } else { 2 * kd + vd },
                        d_conv: *d_conv,
                        state: n_v_heads * head_k_dim * head_v_dim,
                    })
                }
                DecodeMixer::Mamba2 { d_inner, d_state, n_group, d_conv, .. } => {
                    Some(DnDims { qkv_dim: d_inner + 2 * n_group * d_state, d_conv: *d_conv, state: d_inner * d_state })
                }
                _ => None,
            })
            .collect();
        let has_deltanet = dn_dims.iter().any(Option::is_some);
        let has_shortconv = desc.layers.iter().any(|l| matches!(l.mixer, DecodeMixer::ShortConv { .. }));
        if has_deltanet && has_shortconv {
            return None;
        }
        // DeltaNet conv/state live only on the GPU (see `DnSeq`), so they are not host-mirrored.
        let conv_dims: Vec<usize> = inner
            .decode_conv_dims()
            .into_iter()
            .zip(&dn_dims)
            .map(|(c, dn)| if dn.is_some() { 0 } else { c })
            .collect();
        let conv_total_floats: usize = conv_dims.iter().sum();
        let max_kv = kv_dims.iter().copied().max().unwrap_or(hd).max(1);
        let kv_out_per_tok: usize = kv_dims.iter().map(|d| 2 * d).sum();
        let layers = desc
            .layers
            .iter()
            .map(|l| {
                let router_bias = match &l.ffn {
                    DecodeFfn::Moe { router_bias: Some(b), .. } => Some(f32_buf(device, "router_bias", b)),
                    _ => None,
                };
                let (q_norm, k_norm, conv_w, conv_b) = match &l.mixer {
                    DecodeMixer::Attention { q_norm, k_norm, .. } => (
                        q_norm.as_ref().map(|w| f32_buf(device, "q_norm", w)),
                        k_norm.as_ref().map(|w| f32_buf(device, "k_norm", w)),
                        None,
                        None,
                    ),
                    DecodeMixer::ShortConv { conv_w, conv_b, .. } => (
                        None,
                        None,
                        Some(f32_buf(device, "shortconv_w", conv_w)),
                        conv_b.as_ref().map(|b| f32_buf(device, "shortconv_b", b)),
                    ),
                    DecodeMixer::DeltaNet { conv_w, conv_b, .. } | DecodeMixer::Mamba2 { conv_w, conv_b, .. } => (
                        None,
                        None,
                        Some(f32_buf(device, "dn_conv_w", conv_w)),
                        conv_b.as_ref().map(|b| f32_buf(device, "dn_conv_b", b)),
                    ),
                    DecodeMixer::None => (None, None, None, None),
                };
                let (dn_adt, dn_norm_w) = match &l.mixer {
                    DecodeMixer::DeltaNet { a_neg, dt_bias, norm_w, n_v_heads, .. } => {
                        let mut adt = a_neg.clone();
                        adt.resize(*n_v_heads, 0.0);
                        match dt_bias {
                            Some(b) => adt.extend(b.iter().copied().chain(std::iter::repeat(0.0)).take(*n_v_heads)),
                            None => adt.extend(std::iter::repeat_n(0.0, *n_v_heads)),
                        }
                        (Some(f32_buf(device, "dn_adt", &adt)), Some(f32_buf(device, "dn_norm_w", norm_w)))
                    }
                    // Mamba-2: `[A | dt_bias | D]` per head.
                    DecodeMixer::Mamba2 { a, dt_bias, d, norm_w, .. } => {
                        let adt: Vec<f32> = a.iter().chain(dt_bias).chain(d).copied().collect();
                        (Some(f32_buf(device, "mamba_adt", &adt)), Some(f32_buf(device, "mamba_norm_w", norm_w)))
                    }
                    _ => (None, None),
                };
                let shared_gate = match &l.ffn {
                    DecodeFfn::Moe { shared_gate: Some(w), .. } => Some(f32_buf(device, "shared_gate", w)),
                    _ => None,
                };
                LayerBufs {
                    attn_norm: f32_buf(device, "attn_norm", &l.attn_norm),
                    post_attn_norm: l.post_attn_norm.as_ref().map(|w| f32_buf(device, "post_attn_norm", w)),
                    ffn_norm: f32_buf(device, "ffn_norm", &l.ffn_norm),
                    post_ffn_norm: l.post_ffn_norm.as_ref().map(|w| f32_buf(device, "post_ffn_norm", w)),
                    q_norm,
                    k_norm,
                    conv_w,
                    conv_b,
                    router_bias,
                    dn_adt,
                    dn_norm_w,
                    shared_gate,
                }
            })
            .collect();
        let s = Scratch::allocate(device, &desc, max_kv, kv_out_per_tok, conv_total_floats, has_shortconv, 1, 1, 0);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let widest_kv = max_kv.max(1);
        let max_tokens = (accel.max_single_buf as usize / (widest_kv * 4)).max(1);
        let out_norm = f32_buf(device, "output_norm", &desc.output_norm);
        let dummy_bias = f32_buf(device, "dummy_bias", &[0.0; 4]);
        let dummy_rw = scratch_buf(device, "dummy_rw", 4);
        let moe_cache =
            std::sync::Mutex::new(MoeCache::new(desc.layers.iter().zip(&moe_hot).map(|(l, &hot)| match &l.ffn {
                DecodeFfn::Moe { n_experts, top_k, .. } if hot != usize::MAX => Some((*n_experts, hot, *top_k)),
                _ => None,
            })));
        inner.set_gpu_recurrent_state(has_deltanet);
        let tier = crate::host_tier::TierState::build(inner, accel, &desc, &moe_hot);
        let pipes = Pipes::new(device);
        let fused = FusedPipes::new(device, &accel.pipelines);
        let fused_qkw = desc
            .layers
            .iter()
            .map(|l| match &l.mixer {
                DecodeMixer::Attention { q_norm, k_norm, .. } if q_norm.is_some() || k_norm.is_some() => {
                    let mut v = vec![1.0f32; 2 * desc.head_dim];
                    for (i, w) in [q_norm, k_norm].into_iter().enumerate() {
                        if let Some(w) = w {
                            let n = w.len().min(desc.head_dim);
                            v[i * desc.head_dim..i * desc.head_dim + n].copy_from_slice(&w[..n]);
                        }
                    }
                    Some(f32_buf(device, "qk_norm", &v))
                }
                _ => None,
            })
            .collect();
        let attn_part = scratch_buf(device, "attn_part", desc.n_q_heads * fused::MAX_SPLITS * (desc.head_dim + 2));
        let mimo = mimo::MimoPipes::new(
            device,
            desc.layers
                .iter()
                .map(|l| match &l.mixer {
                    DecodeMixer::Attention { mimo: Some(mx), .. } => {
                        mx.sinks.as_ref().map(|w| f32_buf(device, "mimo_sinks", w))
                    }
                    _ => None,
                })
                .collect(),
        );
        let ssm = ssm::SsmPipes::new(device, &pipes);
        let nemh = nemh::NemhPipes::new(device);
        let dory = dory::DoryPipes::new(device, &pipes);
        let dory_entry_norm = desc.dory.as_ref().map(|dy| f32_buf(device, "dory_entry_norm", &dy.entry_norm));
        let desc_vocab = desc.vocab;
        Some(Self {
            desc,
            pipes,
            fused,
            fused_qkw,
            attn_part,
            vres: None,
            mimo,
            ssm,
            nemh,
            last_dispatches: std::sync::atomic::AtomicUsize::new(0),
            dory,
            dory_tabs: HashMap::new(),
            dory_entry_norm,
            kv_slot,
            kv_prefix,
            layers,
            dummy_bias,
            dummy_rw,
            out_norm,
            s,
            params,
            seqs: HashMap::new(),
            kv_dims,
            conv_dims,
            conv_total_floats,
            has_shortconv,
            dn_dims: if has_deltanet { dn_dims } else { Vec::new() },
            moe_cache,
            tier,
            moe_hot,
            max_kv,
            kv_out_per_tok,
            max_tokens,
            sampler: GpuSampler::supports(desc_vocab, accel.max_single_buf)
                .then(|| GpuSampler::new(device, desc_vocab)),
            sample_req: None,
            sample_out: None,
        })
    }

    /// Make every host-tier layer's device slot table equal the host policy's (the old path and the previous token's
    /// promotions changed it). Tables are 2 KiB per layer, written only when they differ.
    fn tier_sync(&self, queue: &wgpu::Queue) {
        let Some(t) = &self.tier else { return };
        let mc = self.moe_cache.lock().unwrap_or_else(|e| e.into_inner());
        for (il, tl) in t.layers.iter().enumerate() {
            let (Some(tl), Some(tab)) = (tl, mc.slot_table(il)) else { continue };
            let mut shadow = tl.shadow.lock().unwrap_or_else(|e| e.into_inner());
            if shadow.as_slice() != tab {
                queue.write_buffer(&tl.slot_tab, 0, bytemuck::cast_slice(tab));
                shadow.clear();
                shadow.extend_from_slice(tab);
            }
        }
    }

    /// After a host-tier decode token: read the pick log, count hits and misses, and promote the missed experts
    /// into VRAM slots with GPU copies from the host bank. The copies are submitted now, so they run while the host
    /// samples and embeds the next token; the next token finds them resident.
    fn tier_finish(&self, accel: &WgpuAccel) {
        let Some(t) = &self.tier else { return };
        let words: Vec<u32> = {
            let n = t.n_tiered * t.log_stride * 4;
            let slice = t.log_staging.slice(..n as u64);
            let v = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
            t.log_staging.unmap();
            v
        };
        let mut enc = None;
        let mut mc = self.moe_cache.lock().unwrap_or_else(|e| e.into_inner());
        crate::expert_arena::dump_tier_picks(t.n_tiered, t.log_stride, &words, &|ord| {
            t.layers.iter().flatten().find(|l| l.ord == ord).map_or(0, |l| l.top_k)
        });
        for (il, tl) in t.layers.iter().enumerate() {
            let Some(tl) = tl else { continue };
            let base = tl.ord * t.log_stride;
            let picks: Vec<usize> = words[base..base + tl.top_k].iter().map(|&e| e as usize).collect();
            let loads = mc.tier_observe(il, &picks);
            if loads.is_empty() {
                continue;
            }
            let DecodeFfn::Moe { gate_exps, up_exps, down_exps, .. } = &self.desc.layers[il].ffn else { continue };
            let enc = enc.get_or_insert_with(|| {
                accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tier_promote") })
            });
            for (name, host) in [(gate_exps, &tl.gate), (up_exps, &tl.up), (down_exps, &tl.down)] {
                let Some(bank) = accel.expert_banks.get(name.as_str()) else { continue };
                let (dst, base_off) = (&bank.chunks[0].buf, bank.chunks[0].off);
                let stride = host.stride as u64;
                for &(e, slot) in &loads {
                    enc.copy_buffer_to_buffer(
                        &host.buf,
                        e as u64 * stride,
                        dst,
                        base_off + slot as u64 * stride,
                        stride,
                    );
                }
                mc.stats.bytes_loaded += stride * loads.len() as u64;
            }
        }
        drop(mc);
        if let Some(enc) = enc {
            accel.queue.submit(Some(enc.finish()));
        }
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    pub(crate) fn truncate_seq(&mut self, seq: SeqId, new_len: usize) {
        if let Some(s) = self.seqs.get_mut(&seq) {
            if new_len < s.len {
                s.len = new_len;
                s.conv_dirty = true;
            }
            if let Some(dn) = s.dn.as_mut() {
                dn.hist.truncate(new_len);
                if new_len < dn.len {
                    match dn.ck {
                        // A verify chunk checkpointed this position: one buffer copy restores it.
                        Some((start, n)) if new_len >= start && new_len - start < n => {
                            dn.restore = Some(new_len - start);
                            dn.ck = Some((start, new_len - start + 1));
                            dn.len = new_len;
                        }
                        // Otherwise restart from zero and replay `hist` on the next forward.
                        _ => {
                            dn.restore = None;
                            dn.ck = None;
                            dn.reset = true;
                            dn.len = 0;
                        }
                    }
                }
            }
        }
    }

    /// Whether the resident graph can continue `seq` at `start_pos`. DeltaNet state exists
    /// only on the GPU, so a sequence must have started here (or be replayable from its
    /// recorded tokens); sequences prefilled elsewhere (e.g. with image embeddings) stay on the
    /// per-op path, whose host state is the one that is up to date.
    pub(crate) fn can_continue(&self, seq: SeqId, start_pos: usize) -> bool {
        if self.dn_dims.is_empty() {
            return true;
        }
        match self.seqs.get(&seq).and_then(|s| s.dn.as_ref()) {
            Some(dn) => dn.hist.len() >= start_pos,
            None => start_pos == 0,
        }
    }

    /// Copy the recurrent state of `seq` (at its current length) so [`Self::restore_dn_state`] can return to it
    /// without replaying tokens (the Dory2.0 loop-draft rolls its draft sequence back this way after speculating).
    pub(crate) fn save_dn_state(&mut self, accel: &WgpuAccel, seq: SeqId) -> bool {
        let dims = &self.dn_dims;
        let Some(dn) = self.seqs.get_mut(&seq).and_then(|g| g.dn.as_mut()) else {
            return false;
        };
        let device = &accel.device;
        let mut saved = dn.saved.take().unwrap_or_else(|| DnSaved {
            s: dn
                .s
                .iter()
                .zip(dims)
                .map(|(b, d)| b.as_ref().zip(*d).map(|(_, d)| scratch_buf(device, "dn_saved_s", d.state_floats())))
                .collect(),
            conv: dn
                .conv
                .iter()
                .zip(dims)
                .map(|(b, d)| b.as_ref().zip(*d).map(|(_, d)| scratch_buf(device, "dn_saved_conv", d.conv_floats())))
                .collect(),
            len: 0,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dn_save") });
        for (il, d) in dims.iter().enumerate() {
            let Some(d) = d else { continue };
            if let (Some(sb), Some(cb), Some(ss), Some(sc)) = (&dn.s[il], &dn.conv[il], &saved.s[il], &saved.conv[il]) {
                enc.copy_buffer_to_buffer(sb, 0, ss, 0, (d.state_floats() * 4) as u64);
                enc.copy_buffer_to_buffer(cb, 0, sc, 0, (d.conv_floats() * 4) as u64);
            }
        }
        crate::profile::submit(&accel.queue, enc.finish());
        saved.len = dn.len;
        dn.saved = Some(saved);
        true
    }

    /// Return `seq`'s recurrent state to the copy taken by [`Self::save_dn_state`] (call after the KV length was
    /// truncated to the same position with [`Self::truncate_seq`], which this supersedes for the recurrent state).
    pub(crate) fn restore_dn_state(&mut self, accel: &WgpuAccel, seq: SeqId) -> bool {
        let dims = &self.dn_dims;
        let Some(dn) = self.seqs.get_mut(&seq).and_then(|g| g.dn.as_mut()) else {
            return false;
        };
        let Some(saved) = dn.saved.as_ref() else {
            return false;
        };
        let device = &accel.device;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dn_restore") });
        for (il, d) in dims.iter().enumerate() {
            let Some(d) = d else { continue };
            if let (Some(sb), Some(cb), Some(ss), Some(sc)) = (&dn.s[il], &dn.conv[il], &saved.s[il], &saved.conv[il]) {
                enc.copy_buffer_to_buffer(ss, 0, sb, 0, (d.state_floats() * 4) as u64);
                enc.copy_buffer_to_buffer(sc, 0, cb, 0, (d.conv_floats() * 4) as u64);
            }
        }
        crate::profile::submit(&accel.queue, enc.finish());
        dn.len = saved.len;
        dn.hist.truncate(saved.len);
        dn.reset = false;
        dn.restore = None;
        dn.ck = None;
        true
    }

    /// Expert arena counters of the split MoE layers since load.
    /// Dispatches the last forward chunk recorded.
    #[cfg(test)]
    pub(crate) fn last_dispatches(&self) -> usize {
        self.last_dispatches.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Switch every fused kernel on or off (A/B tests of the unfused reference graph).
    #[cfg(test)]
    pub(crate) fn set_fusion(&mut self, on: bool) {
        self.fused.set_fusion(on);
    }

    pub(crate) fn expert_arena_stats(&self) -> ExpertArenaStats {
        self.moe_cache.lock().map(|g| g.stats).unwrap_or_default()
    }

    /// `(split MoE layers, smallest resident expert count among them)`.
    /// Decode tokens run through the host expert tier (see [`crate::host_tier`]).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn tier_active(&self) -> bool {
        self.tier.is_some()
    }

    pub(crate) fn moe_split_stats(&self) -> (usize, usize) {
        let split: Vec<usize> = self.moe_hot.iter().copied().filter(|&h| h != usize::MAX).collect();
        (split.len(), split.iter().copied().min().unwrap_or(usize::MAX))
    }

    /// Whether this graph keeps recurrent state the host cannot reproduce (DeltaNet).
    /// Whether single-row decode steps can be reduced on the GPU.
    pub(crate) fn can_sample(&self) -> bool {
        self.sampler.is_some()
    }

    /// Ask the next single-row chunk to sample on the GPU: its logits row stays on the device and
    /// [`Self::take_sample_result`] returns the reduction instead.
    pub(crate) fn set_sample_request(&mut self, req: Option<SampleReq>) {
        self.sample_req = req;
        self.sample_out = None;
    }

    pub(crate) fn take_sample_result(&mut self) -> Option<SampleCandidates> {
        self.sample_req = None;
        self.sample_out.take()
    }

    /// The last chunk's logits row (still on the device after a GPU-sampled step): the fallback
    /// for requests whose candidates are not enough.
    pub(crate) fn read_logits_row(&self, accel: &WgpuAccel) -> Result<Vec<f32>> {
        let bytes = (self.desc.vocab * 4) as u64;
        let mut enc =
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("logits_row") });
        enc.copy_buffer_to_buffer(&self.s.logits, 0, &self.s.staging_logits, 0, bytes);
        crate::profile::submit(&accel.queue, enc.finish());
        let slice = self.s.staging_logits.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        crate::profile::wait(&accel.device);
        rx.recv().context("wgpu map channel closed")?.context("mapping logits row")?;
        let row: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        self.s.staging_logits.unmap();
        Ok(row)
    }

    pub(crate) fn has_gpu_only_state(&self) -> bool {
        !self.dn_dims.is_empty()
    }

    fn ensure_scratch(&mut self, accel: &WgpuAccel, m: usize, logits_rows: usize, tap_floats: usize) -> Result<()> {
        let need_m = m.max(1);
        let need_lr = logits_rows.max(1);
        if self.s.batch_cap >= need_m && self.s.logits_rows_cap >= need_lr && self.s.tap_floats_cap >= tap_floats {
            return Ok(());
        }
        let new_m = self.s.batch_cap.max(need_m);
        let new_lr = self.s.logits_rows_cap.max(need_lr);
        let new_tap = self.s.tap_floats_cap.max(tap_floats);
        // Verify largest scratch buffers fit `max_single_buf`.
        let max_bytes = [
            (new_lr * self.desc.vocab * 4) as u64,
            (new_m * self.desc.max_dense_inter.max(1) * 4) as u64,
            (new_m * self.desc.max_top_k.max(1) * self.desc.max_expert_inter.max(1) * 4) as u64,
            (new_m * self.kv_out_per_tok * 4) as u64,
            if self.has_shortconv { (new_m * 3 * self.desc.hidden * 4) as u64 } else { 0 },
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        if max_bytes > accel.max_single_buf {
            bail!("GPU-resident scratch ({max_bytes} B) exceeds adapter max buffer ({})", accel.max_single_buf);
        }
        self.s = Scratch::allocate(
            &accel.device,
            &self.desc,
            self.max_kv,
            self.kv_out_per_tok,
            self.conv_total_floats,
            self.has_shortconv,
            new_m,
            new_lr,
            new_tap,
        );
        Ok(())
    }

    /// Grow the Ripple value-residual scratch to `m` rows (no-op for models without a value residual).
    fn ensure_vres(&mut self, device: &wgpu::Device, m: usize) {
        let has =
            self.desc.layers.iter().any(|l| matches!(l.mixer, DecodeMixer::Attention { vres_blend: Some(_), .. }));
        if !has || self.vres.as_ref().is_some_and(|v| v.cap >= m) {
            return;
        }
        let cap = m.max(self.vres.as_ref().map_or(0, |v| v.cap));
        let n = cap * self.desc.hidden;
        self.vres =
            Some(VresBufs { cap, x0: scratch_buf(device, "vres_x0", n), vin: scratch_buf(device, "vres_in", n) });
    }

    /// Allocate `slots` DeltaNet checkpoint slots per layer for `seq`. Returns `false` (rollback
    /// then replays tokens instead) when they would exceed 1 GiB or a single GPU buffer.
    fn ensure_dn_ck(&mut self, accel: &WgpuAccel, seq: SeqId, slots: usize) -> bool {
        // Layers that do not run for this sequence's loop count have no live state (`DnSeq::s[il]` is `None`).
        let live: Vec<Option<DnDims>> = match self.seqs.get(&seq).and_then(|g| g.dn.as_ref()) {
            Some(dn) => self.dn_dims.iter().zip(&dn.s).map(|(d, b)| d.filter(|_| b.is_some())).collect(),
            None => return false,
        };
        let per_slot: usize = live.iter().flatten().map(|d| d.state_floats() + d.conv_floats()).sum();
        let widest = live.iter().flatten().map(|d| d.state_floats().max(d.conv_floats())).max().unwrap_or(0);
        if (slots * per_slot * 4) as u64 > (1u64 << 30) || (slots * widest * 4) as u64 > accel.max_single_buf {
            return false;
        }
        let device = &accel.device;
        let dims = &live;
        let Some(dn) = self.seqs.get_mut(&seq).and_then(|g| g.dn.as_mut()) else {
            return false;
        };
        if dn.ck_cap >= slots {
            return true;
        }
        dn.ck_s = dims.iter().map(|d| d.map(|d| scratch_buf(device, "dn_ck_s", slots * d.state_floats()))).collect();
        dn.ck_conv =
            dims.iter().map(|d| d.map(|d| scratch_buf(device, "dn_ck_conv", slots * d.conv_floats()))).collect();
        dn.ck_cap = slots;
        dn.ck = None;
        true
    }

    /// Upload the Dory2.0 conditioning table for `k` loops (once per `k`): layer rows, loop seam rows, then
    /// `[state_update bias | softplus(state_alpha)]`.
    fn ensure_dory_table(&mut self, inner: &CpuGgufBackend, accel: &WgpuAccel, k: usize) -> Result<()> {
        let Some(dy) = self.desc.dory.as_ref() else { return Ok(()) };
        if self.dory_tabs.contains_key(&k) {
            return Ok(());
        }
        let t = inner.dory_table(k)?;
        let mut flat = Vec::with_capacity(t.layer_rows.len() + t.seam.len() + 2 * self.desc.hidden);
        flat.extend_from_slice(&t.layer_rows);
        flat.extend_from_slice(&t.seam);
        flat.extend_from_slice(&dy.state_update_bias);
        flat.extend_from_slice(&dy.alpha_sp);
        self.dory_tabs.insert(k, f32_buf(&accel.device, "dory_table", &flat));
        Ok(())
    }

    /// Allocate / grow the GPU state of `seq`. `loops` is the Dory2.0 loop count of the sequence (`0` otherwise):
    /// virtual layers of the loops it does not run get no state and a minimal KV buffer.
    fn ensure_seq(&mut self, accel: &WgpuAccel, seq: SeqId, need: usize, loops: usize) -> Result<()> {
        if need > self.max_tokens {
            bail!("context {need} exceeds the GPU KV buffer limit ({} tokens)", self.max_tokens);
        }
        let device = &accel.device;
        let conv_dims = &self.conv_dims;
        let dn_dims = &self.dn_dims;
        let dory_cfg = self.desc.dory.as_ref().map(|d| &d.cfg);
        let live = |v: usize| dory_cfg.is_none_or(|c| c.is_active(v, loops));
        let kv_eff: Vec<usize> = self.kv_dims.iter().enumerate().map(|(v, &d)| if live(v) { d } else { 0 }).collect();
        let entry = self.seqs.entry(seq).or_insert_with(|| {
            let conv =
                conv_dims.iter().map(|&cd| (cd > 0).then(|| scratch_buf(device, "shortconv_state", cd))).collect();
            // wgpu zero-initializes buffers: a fresh DeltaNet state is all zeros, as on the CPU.
            let dn = (!dn_dims.is_empty()).then(|| DnSeq {
                s: dn_dims
                    .iter()
                    .enumerate()
                    .map(|(v, d)| d.filter(|_| live(v)).map(|d| scratch_buf(device, "dn_state", d.state_floats())))
                    .collect(),
                conv: dn_dims
                    .iter()
                    .enumerate()
                    .map(|(v, d)| d.filter(|_| live(v)).map(|d| scratch_buf(device, "dn_conv", d.conv_floats())))
                    .collect(),
                ck_s: vec![],
                ck_conv: vec![],
                ck_cap: 0,
                ck: None,
                restore: None,
                reset: false,
                len: 0,
                hist: Vec::new(),
                saved: None,
            });
            GpuSeq { k: vec![], v: vec![], kv_eff: kv_eff.clone(), conv, dn, conv_dirty: true, cap: 0, len: 0 }
        });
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
        let nk: Vec<wgpu::Buffer> = kv_eff.iter().map(|&d| mk(d, "kcache")).collect();
        let nv: Vec<wgpu::Buffer> = kv_eff.iter().map(|&d| mk(d, "vcache")).collect();
        if entry.len > 0 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("kv_grow") });
            let mut any_copy = false;
            for (il, &d) in kv_eff.iter().enumerate() {
                if d == 0 {
                    continue;
                }
                let bytes = (entry.len * d * 4) as u64;
                enc.copy_buffer_to_buffer(&entry.k[il], 0, &nk[il], 0, bytes);
                enc.copy_buffer_to_buffer(&entry.v[il], 0, &nv[il], 0, bytes);
                any_copy = true;
            }
            if any_copy {
                crate::profile::submit(&accel.queue, enc.finish());
            }
        }
        entry.k = nk;
        entry.v = nv;
        entry.cap = new_cap;
        Ok(())
    }

    /// Forward `tokens` (`m >= 1`, chunked to [`prefill_chunk`]) on the GPU in one command
    /// buffer per chunk.
    ///
    /// - When `need_logits && !all_logits`, returns a 1-element `Vec` with the final token's logits.
    /// - When `need_logits && all_logits`, returns all `m` logit rows in order (for `verify_draft`).
    /// - When `tap_layers` is non-empty, also returns `[m, tap_layers.len() * hidden]` fused hidden
    ///   states captured at the input of each layer in `tap_layers` (for DFlash-2 drafting).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tokens(
        &mut self,
        inner: &mut CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_logits: bool,
        tap_layers: &[usize],
    ) -> Result<ForwardOut> {
        if tokens.is_empty() {
            return Ok((vec![], None));
        }
        // Check that all non-lm_head weights are single-chunk when running multi-token `m > 1`.
        if tokens.len() > 1 {
            for l in &self.desc.layers {
                let mut check: Vec<&String> = match &l.mixer {
                    DecodeMixer::Attention { wq, wk, wv, wo, w_attn_gate, .. } => {
                        let mut v = vec![wq, wk, wv, wo];
                        if let Some(g) = w_attn_gate {
                            v.push(g);
                        }
                        v
                    }
                    DecodeMixer::ShortConv { in_proj, out_proj, .. } => vec![in_proj, out_proj],
                    DecodeMixer::DeltaNet { qkv, z, alpha, beta, out, dp, .. } => {
                        let mut v = vec![qkv, z, alpha, beta, out];
                        if let Some(dp) = dp {
                            v.extend([&dp.wk, &dp.wq]);
                        }
                        v
                    }
                    DecodeMixer::Mamba2 { in_proj, out_proj, .. } => vec![in_proj, out_proj],
                    DecodeMixer::None => vec![],
                };
                if let DecodeFfn::Dense { gate, up, down, .. } = &l.ffn {
                    check.extend([gate, up, down].into_iter().filter(|n| !n.is_empty()));
                }
                for name in check {
                    if accel.gpu_weight(name).is_none_or(|w| w.chunks.len() != 1) {
                        bail!("chunked layer weight {name} requires per-op prefill path");
                    }
                }
            }
        }
        // DeltaNet: bring the GPU state to `start_pos` first (re-feed after a rewind, or replay
        // the recorded tokens after a rollback no checkpoint covers).
        if !self.dn_dims.is_empty() {
            let dn_len = self.seqs.get(&seq).and_then(|s| s.dn.as_ref()).map_or(0, |d| d.len);
            if start_pos < dn_len {
                self.truncate_seq(seq, start_pos);
            }
            let (dn_len, replay) = match self.seqs.get(&seq).and_then(|s| s.dn.as_ref()) {
                Some(d) if d.len < start_pos => {
                    if d.hist.len() < start_pos {
                        bail!("DeltaNet state for seq {seq} cannot be rebuilt at position {start_pos}");
                    }
                    (d.len, d.hist[d.len..start_pos].to_vec())
                }
                Some(d) => (d.len, Vec::new()),
                None if start_pos == 0 => (0, Vec::new()),
                None => bail!("DeltaNet seq {seq} starts at {start_pos} without GPU state"),
            };
            let mut off = 0usize;
            while off < replay.len() {
                let n = (replay.len() - off).min(prefill_chunk());
                self.run_chunk(inner, accel, seq, &replay[off..off + n], dn_len + off, false, false, &[])?;
                off += n;
            }
        }
        // When verifying draft tokens (`all_logits`) on recurrent ShortConv models, step 1 token
        // per chunk so the host recurrent snapshot table records every intermediate rollback point.
        let max_chunk = if all_logits && self.has_shortconv { 1 } else { prefill_chunk() };
        let n_taps = tap_layers.len();
        let h = self.desc.hidden;
        let mut all_taps = if n_taps > 0 { Some(vec![0.0f32; tokens.len() * n_taps * h]) } else { None };
        let mut out_logits = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk_len = (tokens.len() - off).min(max_chunk);
            let is_last = off + chunk_len == tokens.len();
            let chunk_need_logits = need_logits && (all_logits || is_last);
            let (chunk_logits, chunk_taps) = self.run_chunk(
                inner,
                accel,
                seq,
                &tokens[off..off + chunk_len],
                start_pos + off,
                chunk_need_logits,
                all_logits,
                tap_layers,
            )?;
            if chunk_need_logits {
                out_logits.extend(chunk_logits);
            }
            if let (Some(dst), Some(src)) = (all_taps.as_mut(), chunk_taps) {
                let row_w = n_taps * h;
                dst[off * row_w..(off + chunk_len) * row_w].copy_from_slice(&src);
            }
            off += chunk_len;
        }
        Ok((out_logits, all_taps))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &mut self,
        inner: &mut CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_logits: bool,
        tap_layers: &[usize],
    ) -> Result<ForwardOut> {
        let t_chunk = std::time::Instant::now();
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        let t_b = std::time::Instant::now();
        let begin = inner.decode_begin_batch(seq, tokens, start_pos)?;
        let ms_begin = t_b.elapsed().as_secs_f64() * 1e3;
        let m = begin.n_tokens;
        let pos = begin.start_pos;
        let logits_rows = if !need_logits {
            0
        } else if all_logits {
            m
        } else {
            1
        };
        let n_taps = tap_layers.len();
        let tap_floats = m * n_taps * self.desc.hidden;
        let sample_req =
            if logits_rows == 1 && !all_logits && self.sampler.is_some() { self.sample_req.take() } else { None };
        self.ensure_scratch(accel, m, logits_rows.max(1), tap_floats)?;
        self.ensure_vres(&accel.device, m);
        let k_loops = if self.desc.dory.is_some() { inner.dory_seq_loops(seq) } else { 0 };
        self.ensure_seq(accel, seq, pos + m, k_loops)?;
        self.ensure_dory_table(inner, accel, k_loops)?;
        // DeltaNet: checkpoint every token of a verify chunk so a rejected draft rolls back with
        // one copy; consume any pending reset / restore recorded by `truncate_seq`.
        let ck_on = all_logits && !self.dn_dims.is_empty() && self.ensure_dn_ck(accel, seq, m + 1);
        let (dn_reset, dn_restore) = match self.seqs.get_mut(&seq).and_then(|g| g.dn.as_mut()) {
            Some(dn) => {
                let r = (dn.reset, dn.restore);
                dn.reset = false;
                dn.restore = None;
                r
            }
            None => (false, None),
        };

        let queue = &accel.queue;
        self.moe_cache.lock().unwrap_or_else(|e| e.into_inner()).stats.tokens += m as u64;
        let use_tier = m == 1 && self.tier.is_some();
        if use_tier {
            self.tier_sync(queue);
        }
        let device = &accel.device;
        {
            let gs = self.seqs.get_mut(&seq).unwrap();
            let need_conv_sync = gs.conv_dirty || gs.len != pos;
            gs.len = gs.len.min(pos);
            if gs.len < pos {
                for (il, &d) in gs.kv_eff.iter().enumerate() {
                    if d == 0 {
                        continue;
                    }
                    let (k, v) =
                        inner.decode_kv_range(seq, il, gs.len, pos).context("host KV cache missing for GPU mirror")?;
                    queue.write_buffer(&gs.k[il], (gs.len * d * 4) as u64, bytemuck::cast_slice(k));
                    queue.write_buffer(&gs.v[il], (gs.len * d * 4) as u64, bytemuck::cast_slice(v));
                }
                gs.len = pos;
            }
            if need_conv_sync && self.conv_total_floats > 0 {
                for (il, &cd) in self.conv_dims.iter().enumerate() {
                    if cd == 0 {
                        continue;
                    }
                    if let (Some(buf), Some(host)) = (&gs.conv[il], inner.decode_conv_state(seq, il)) {
                        queue.write_buffer(buf, 0, bytemuck::cast_slice(host));
                    }
                }
                gs.conv_dirty = false;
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
        let gs = self.seqs.get(&seq).unwrap();
        let hd = d.head_dim;
        let n_qh = d.n_q_heads;
        let q_dim = n_qh * hd;
        let hidden = d.hidden;
        let max_wg = accel.pipelines.max_workgroups_per_dim;
        let kv_total_floats = m * self.kv_out_per_tok;
        let dory_cfg_on = self.desc.dory.is_some();

        drop(book);
        let rec = crate::profile::scope(crate::profile::Bucket::Record);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_forward") });
        if let Some(dn) = gs.dn.as_ref() {
            for (il, dd) in self.dn_dims.iter().enumerate() {
                let (Some(dd), Some(sb), Some(cb)) = (dd, dn.s[il].as_ref(), dn.conv[il].as_ref()) else {
                    continue;
                };
                let sbytes = (dd.state_floats() * 4) as u64;
                let cbytes = (dd.conv_floats() * 4) as u64;
                if dn_reset {
                    enc.clear_buffer(sb, 0, None);
                    enc.clear_buffer(cb, 0, None);
                }
                if let (Some(slot), Some(cks), Some(ckc)) =
                    (dn_restore, dn.ck_s.get(il).and_then(Option::as_ref), dn.ck_conv.get(il).and_then(Option::as_ref))
                {
                    enc.copy_buffer_to_buffer(cks, slot as u64 * sbytes, sb, 0, sbytes);
                    enc.copy_buffer_to_buffer(ckc, slot as u64 * cbytes, cb, 0, cbytes);
                }
                if ck_on {
                    if let (Some(cks), Some(ckc)) = (&dn.ck_s[il], &dn.ck_conv[il]) {
                        enc.copy_buffer_to_buffer(sb, 0, cks, 0, sbytes);
                        enc.copy_buffer_to_buffer(cb, 0, ckc, 0, cbytes);
                    }
                }
            }
        }
        let timer = if crate::profile::kernels_enabled() {
            crate::profile::GpuTimer::new(device, queue, self.kernel_names(accel))
        } else {
            None
        };
        let (mut enc, mut gpu_timer) = {
            let pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gpu_forward"), timestamp_writes: None })
                .forget_lifetime();
            let mut r =
                Rec { device, queue, params: &self.params, pass: Some(pass), slot: 0, max_wg, enc: Some(enc), timer };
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
            let copy =
                |r: &mut Rec, src: &wgpu::Buffer, dst: &wgpu::Buffer, len: usize, src_off: usize, dst_off: usize| {
                    let g = r.elem_groups(len);
                    let prm =
                        CopyParams { len: len as u32, src_off: src_off as u32, dst_off: dst_off as u32, wg_x: g.0 };
                    r.dispatch(&p.copy, &p.l_ro_rw, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
                };
            // Escape hatch for drivers whose tiled GEMM kernels misbehave: take the matvec kernels for every row count.
            let no_gemm = std::env::var_os("TLLM_WGPU_NO_GEMM").is_some_and(|v| v != "0");
            let matmul_raw = |r: &mut Rec,
                              name: &str,
                              x: &wgpu::Buffer,
                              out: &wgpu::Buffer,
                              n_in: usize,
                              n_out: usize,
                              rows: usize|
             -> Result<()> {
                let w = accel.gpu_weight(name).context("resident weight missing")?;
                if rows >= GEMM_MIN_ROWS && w.chunks.len() == 1 && !no_gemm {
                    if let Some(gemm) = pl.gemm_pipeline_for(w.ty, n_in, n_out, rows) {
                        let n_tiles = (n_out as u32).div_ceil(pl.gemm_bn_for(w.ty, n_out, rows));
                        let (gx, gy) = tiled_workgroups(n_tiles, max_wg);
                        let gz = (rows as u32).div_ceil(pl.gemm_bm_for(w.ty, n_out, rows));
                        let prm = MatvecParams {
                            n_in: n_in as u32,
                            n_out: n_out as u32,
                            n_rows: rows as u32,
                            out_tile_x: gx,
                            w_off: w.chunks[0].buf.w_off(),
                        };
                        return r.dispatch(
                            gemm,
                            &pl.layout_ro_ro_rw,
                            &[x, &w.chunks[0].buf, out],
                            bytemuck::bytes_of(&prm),
                            (gx, gy, gz),
                        );
                    }
                }
                let (pipe, rpw) = pl.matvec_pipeline_for(w.ty, n_in).context("no matvec kernel")?;
                if w.chunks.len() == 1 {
                    let (gx, gy) = pl.matvec_groups_for(w.ty, n_out, n_in);
                    let prm = MatvecParams {
                        n_in: n_in as u32,
                        n_out: n_out as u32,
                        n_rows: rows as u32,
                        out_tile_x: gx,
                        w_off: w.chunks[0].buf.w_off(),
                    };
                    return r.dispatch(
                        pipe,
                        &pl.layout_ro_ro_rw,
                        &[x, &w.chunks[0].buf, out],
                        bytemuck::bytes_of(&prm),
                        (gx, gy, (rows as u32).div_ceil(rpw)),
                    );
                }
                // Multi-chunk weight (e.g. LM head exceeding a 128 MiB binding limit).
                if rows == 1 {
                    let mut row_start = 0usize;
                    for c in &w.chunks {
                        let (gx, gy) = pl.matvec_groups_for(w.ty, c.rows, n_in);
                        let prm = MatvecParams {
                            n_in: n_in as u32,
                            n_out: c.rows as u32,
                            n_rows: 1,
                            out_tile_x: gx,
                            w_off: c.buf.w_off(),
                        };
                        let out_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: out,
                            offset: (row_start * 4) as u64,
                            size: NonZeroU64::new((c.rows * 4) as u64),
                        });
                        r.dispatch_res(
                            pipe,
                            &pl.layout_ro_ro_rw,
                            vec![x.as_entire_binding(), c.buf.binding(), out_res],
                            bytemuck::bytes_of(&prm),
                            (gx, gy, 1),
                        )?;
                        row_start += c.rows;
                    }
                    debug_assert_eq!(row_start, n_out);
                    return Ok(());
                }
                // Multi-row + multi-chunk: evaluate one row at a time via `xf_one` -> `logits_one` -> `out`.
                for ri in 0..rows {
                    copy(r, x, &s.xf_one, n_in, ri * n_in, 0)?;
                    let mut row_start = 0usize;
                    for c in &w.chunks {
                        let (gx, gy) = pl.matvec_groups_for(w.ty, c.rows, n_in);
                        let prm = MatvecParams {
                            n_in: n_in as u32,
                            n_out: c.rows as u32,
                            n_rows: 1,
                            out_tile_x: gx,
                            w_off: c.buf.w_off(),
                        };
                        let out_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &s.logits_one,
                            offset: (row_start * 4) as u64,
                            size: NonZeroU64::new((c.rows * 4) as u64),
                        });
                        r.dispatch_res(
                            pipe,
                            &pl.layout_ro_ro_rw,
                            vec![s.xf_one.as_entire_binding(), c.buf.binding(), out_res],
                            bytemuck::bytes_of(&prm),
                            (gx, gy, 1),
                        )?;
                        row_start += c.rows;
                    }
                    copy(r, &s.logits_one, out, n_out, 0, ri * n_out)?;
                }
                Ok(())
            };
            // `matmul_raw` plus the weight's per-tensor output multiplier (NVFP4 `<name>.scale`).
            let matmul = |r: &mut Rec,
                          name: &str,
                          x: &wgpu::Buffer,
                          out: &wgpu::Buffer,
                          n_in: usize,
                          n_out: usize,
                          rows: usize|
             -> Result<()> {
                matmul_raw(r, name, x, out, n_in, n_out, rows)?;
                let scale = accel.gpu_weight(name).map_or(1.0, |w| w.scale);
                if scale != 1.0 {
                    let len = rows * n_out;
                    let g = r.elem_groups(len);
                    let prm = ScaleParams { len: len as u32, wg_x: g.0, scale, cap: 0.0 };
                    r.dispatch(&p.scale_softcap, &p.l_rw, &[out], bytemuck::bytes_of(&prm), (g.0, g.1, 1))?;
                }
                Ok(())
            };
            let add = |r: &mut Rec, a: &wgpu::Buffer, b: &wgpu::Buffer, len: usize| {
                let g = r.elem_groups(len);
                let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                r.dispatch(&p.add, &p.l_rw_ro, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
            };
            let mul_mat_id = |r: &mut Rec,
                              bank_name: &str,
                              x: &wgpu::Buffer,
                              jobs: &wgpu::Buffer,
                              out: &wgpu::Buffer,
                              n_groups: usize|
             -> Result<()> {
                let bank = accel.expert_banks.get(bank_name).context("resident expert bank missing")?;
                let pipe = pl.moe.mul_mat_id_pipeline_for(bank.ty, bank.n_in).context("no mul_mat_id pipeline")?;
                let (gx, gy) = pl.moe.mul_mat_id_groups_for(bank.ty, bank.n_out, bank.n_in, max_wg);
                let prm = MulMatIdParams {
                    n_in: bank.n_in as u32,
                    n_out: bank.n_out as u32,
                    n_groups: n_groups as u32,
                    out_tile_x: gx,
                    exp_stride_bytes: bank.exp_stride_bytes as u32,
                    w_off: bank.chunks[0].w_off(),
                    _p2: 0,
                    _p3: 0,
                };
                r.dispatch(
                    pipe,
                    &pl.layout_ro3_rw,
                    &[x, &bank.chunks[0], jobs, out],
                    bytemuck::bytes_of(&prm),
                    (gx, gy, n_groups as u32),
                )
            };

            // `mul_mat_id` with the group count optionally read from `moe_args` at byte `indirect` (expert-grouped jobs).
            let nemh_mul_mat_id = |r: &mut Rec,
                                   bank_name: &str,
                                   x: &wgpu::Buffer,
                                   jobs: &wgpu::Buffer,
                                   out: &wgpu::Buffer,
                                   n_groups: usize,
                                   indirect: Option<u64>|
             -> Result<()> {
                let Some(at) = indirect else {
                    return mul_mat_id(r, bank_name, x, jobs, out, n_groups);
                };
                let bank = accel.expert_banks.get(bank_name).context("resident expert bank missing")?;
                let pipe = pl.moe.mul_mat_id_pipeline_for(bank.ty, bank.n_in).context("no mul_mat_id pipeline")?;
                let (gx, _) = pl.moe.mul_mat_id_groups_for(bank.ty, bank.n_out, bank.n_in, max_wg);
                let prm = MulMatIdParams {
                    n_in: bank.n_in as u32,
                    n_out: bank.n_out as u32,
                    n_groups: n_groups as u32,
                    out_tile_x: gx,
                    exp_stride_bytes: bank.exp_stride_bytes as u32,
                    w_off: bank.chunks[0].w_off(),
                    _p2: 0,
                    _p3: 0,
                };
                r.dispatch_indirect(
                    pipe,
                    &pl.layout_ro3_rw,
                    &[x, &bank.chunks[0], jobs, out],
                    bytemuck::bytes_of(&prm),
                    &s.moe_args,
                    at,
                )
            };

            let dory_cfg = d.dory.as_ref().map(|dy| &dy.cfg);
            let tab = self.dory_tabs.get(&k_loops).unwrap_or(&self.dummy_bias);
            let row_len = dory_cfg.map_or(0, |c| 3 * hidden + c.adapter_rank);
            let seam_base = dory_cfg.map_or(0, |c| (k_loops * c.n_recurrent + c.n_output) * row_len);
            let lin_base = seam_base + k_loops * 4 * hidden;
            let steps: Vec<Step> = match dory_cfg {
                None => (0..d.layers.len()).map(|il| Step::Layer { ph: il, v: il, cond: None }).collect(),
                Some(c) => {
                    let mut st: Vec<Step> = (0..c.n_input).map(|v| Step::Layer { ph: v, v, cond: None }).collect();
                    st.push(Step::Capture);
                    for k in 0..k_loops {
                        st.push(Step::Enter(k));
                        for i in 0..c.n_recurrent {
                            st.push(Step::Layer {
                                ph: c.n_input + i,
                                v: c.n_input + k * c.n_recurrent + i,
                                cond: Some((k * c.n_recurrent + i) * row_len),
                            });
                        }
                        st.push(Step::Exit(k));
                    }
                    st.push(Step::Final);
                    for j in 0..c.n_output {
                        st.push(Step::Layer {
                            ph: c.n_input + c.n_recurrent + j,
                            v: c.n_input + c.n_loops * c.n_recurrent + j,
                            cond: Some((k_loops * c.n_recurrent + j) * row_len),
                        });
                    }
                    st
                }
            };
            // Loop-conditioning hook after the pre-norm: FiLM, then the low-rank adapter (`xn += up(gate * down(xn))`).
            let cond_pre = |r: &mut Rec, row: usize, ph: usize| -> Result<()> {
                if let (Some(dy), Some(c)) = (d.dory.as_ref(), dory_cfg) {
                    if let Some(Some((down, up))) = dy.adapters.get(ph) {
                        let rank = c.adapter_rank;
                        // Two fused dispatches (projection + epilogue each) when both are single-chunk weights of a
                        // supported quant type: decode / small verify batches.
                        let fast = |n: &str, n_in: usize| {
                            accel.gpu_weight(n).filter(|w| {
                                w.chunks.len() == 1 && self.dory.has_adapter(w.ty) && check_kquant_align(w.ty, n_in)
                            })
                        };
                        if let (true, Some(wd), Some(wu)) = (m <= 4, fast(down, hidden), fast(up, rank)) {
                            let (dd, du) = ((hidden, rank, m), (rank, hidden, m));
                            let ag = Some(row + 3 * hidden);
                            self.dory.adapter_mv(
                                r,
                                wd.ty,
                                &wd.chunks[0].buf,
                                &s.xn,
                                tab,
                                &s.fg,
                                dd,
                                ag,
                                false,
                                wd.scale,
                            )?;
                            self.dory.adapter_mv(
                                r,
                                wu.ty,
                                &wu.chunks[0].buf,
                                &s.fg,
                                tab,
                                &s.xn,
                                du,
                                None,
                                true,
                                wu.scale,
                            )?;
                            return Ok(());
                        }
                        matmul(r, down, &s.xn, &s.fg, hidden, rank, m)?;
                        self.dory.film(r, &s.fg, tab, m, rank, Some(row + 3 * hidden), None)?;
                        matmul(r, up, &s.fg, &s.on, rank, hidden, m)?;
                        add(r, &s.xn, &s.on, m * hidden)?;
                    }
                }
                Ok(())
            };
            // Nemotron-H graph fusions: every layer is exactly one block (Mamba-2 / attention / MoE), so the
            // residual add of a block folds into the next block's RMSNorm, and MoE layers use fused routing,
            // expert-grouped batches and fused epilogues. `TLLM_WGPU_NO_NEMH_FUSE` restores the plain graph.
            let nemh_model = d.dory.is_none()
                && std::env::var_os("TLLM_WGPU_NO_NEMH_FUSE").is_none()
                && d.layers.iter().any(|l| matches!(l.mixer, DecodeMixer::Mamba2 { .. }))
                && d.layers.iter().zip(&self.layers).all(|(l, lb)| {
                    matches!(l.mixer, DecodeMixer::None) != matches!(l.ffn, DecodeFfn::None)
                        && lb.post_attn_norm.is_none()
                        && lb.post_ffn_norm.is_none()
                });
            let nemh_fuse = nemh_model && tap_layers.is_empty();
            let mut res_pending: Option<&wgpu::Buffer> = None;
            // Block-input norm: `x += pending; xn = rms(x) * w` when the previous block's add is still owed.
            let norm_in = |r: &mut Rec, pending: &mut Option<&wgpu::Buffer>, w: &wgpu::Buffer| -> Result<()> {
                match pending.take() {
                    Some(o) => self.nemh.add_rms(r, &s.x, o, w, &s.xn, m, hidden, d.eps),
                    None => rms(r, &s.x, w, &s.xn, m, hidden, d.eps),
                }
            };
            let mut seg_t0 = std::time::Instant::now();
            if let Some(vr) = &self.vres {
                // Ripple value residual source: the scaled embeddings, shared by every layer.
                copy(&mut r, &s.x, &vr.x0, m * hidden, 0, 0)?;
            }
            // The previous layer's fused residual epilogue already produced this layer's pre-attention norm.
            let mut attn_norm_done = false;
            let mut final_norm_done = false;
            let fuse_norms = !self.fused.no_fuse;
            let flush_every = if m == 1 && d.dory.is_none() && self.moe_hot.iter().all(|&h| h == usize::MAX) {
                submit_every(r.device)
            } else {
                0
            };
            let mut n_layers_done = 0usize;
            for (si, step) in steps.iter().enumerate() {
                let xn_ready = std::mem::take(&mut attn_norm_done);
                let (ph, il, cond) = match *step {
                    Step::Layer { ph, v, cond } => (ph, v, cond),
                    // The capture of the input block's output is folded into the loop-0 entry below.
                    Step::Capture => continue,
                    Step::Enter(k) => {
                        let seam = seam_base + k * 4 * hidden;
                        let en = self.dory_entry_norm.as_ref().context("missing loop entry norm")?;
                        let mix = dory_cfg.is_some_and(|c| c.input_mixing).then_some(seam + 2 * hidden);
                        self.dory.entry(
                            &mut r,
                            (&s.x, &s.d_state, &s.d_input, &s.d_li),
                            en,
                            tab,
                            m,
                            hidden,
                            d.eps,
                            k == 0,
                            (seam, seam + hidden, mix),
                        )?;
                        continue;
                    }
                    Step::Exit(k) => {
                        let dy = d.dory.as_ref().context("missing Dory2 loop description")?;
                        let seam = seam_base + k * 4 * hidden;
                        matmul_raw(&mut r, &dy.state_update, &s.d_li, &s.fo, hidden, hidden, m)?;
                        let su_scale = accel.gpu_weight(&dy.state_update).map_or(1.0, |w| w.scale);
                        // The last loop's new state is also the input of the output block (written to `x`).
                        self.dory.state_update(
                            &mut r,
                            &s.d_state,
                            &s.x,
                            &s.fo,
                            tab,
                            m,
                            hidden,
                            (lin_base, lin_base + hidden, seam + 3 * hidden),
                            su_scale,
                            k + 1 == k_loops,
                        )?;
                        continue;
                    }
                    Step::Final => continue,
                };
                let l = &d.layers[ph];
                // Dense layer that does not fit VRAM: copy its weights (and the next layers') into
                // the staging ring. The submit first, so every layer that read the slots to be
                // overwritten is queued ahead of the copies; the GPU runs them while the CPU copies.
                if let Some(ring) = accel.stream.as_ref().filter(|rg| rg.contains(ph)) {
                    let todo = ring.plan(ph);
                    if !todo.is_empty() {
                        r.pass = None;
                        let done = std::mem::replace(
                            r.enc(),
                            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("gpu_forward_seg"),
                            }),
                        );
                        queue.submit(Some(done.finish()));
                        ring.upload(queue, &inner.gguf, &todo)?;
                        ring.read_ahead(&inner.gguf, ph);
                        r.pass = Some(
                            r.enc()
                                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("gpu_forward_seg"),
                                    timestamp_writes: None,
                                })
                                .forget_lifetime(),
                        );
                    }
                }
                // Capture DFlash-2 hidden taps at layer input (`[m, n_taps, hidden]` layout).
                for (ti_idx, &tl) in tap_layers.iter().enumerate() {
                    if tl == il {
                        for ri in 0..m {
                            copy(&mut r, &s.x, &s.tap_out, hidden, ri * hidden, (ri * n_taps + ti_idx) * hidden)?;
                        }
                    }
                }

                let lb = &self.layers[ph];
                let has_mixer = !matches!(l.mixer, DecodeMixer::None);
                if has_mixer && !xn_ready {
                    // `xn_ready`: the generic fused epilogue already normalized; a Nemotron-H block's owed
                    // residual add folds into `norm_in`; Dory2.0 loop-conditioned layers fuse norm+FiLM.
                    if let Some(row) = cond {
                        self.dory.norm_film(
                            &mut r,
                            &s.x,
                            &lb.attn_norm,
                            tab,
                            &s.xn,
                            m,
                            hidden,
                            d.eps,
                            (row, row + hidden),
                        )?;
                        cond_pre(&mut r, row, ph)?;
                    } else {
                        norm_in(&mut r, &mut res_pending, &lb.attn_norm)?;
                    }
                }
                // NVFP4 tensor scale of the projection that produced `s.o` when it is folded into the Dory2.0
                // gated residual add (1.0 when `s.o` is already scaled).
                let mut o_scale = 1.0f32;
                let dory_resid = dory_cfg.is_some() && lb.post_attn_norm.is_none();
                match &l.mixer {
                    DecodeMixer::None => {}
                    DecodeMixer::Mamba2 { in_proj, out_proj, d_conv, d_inner, d_state, n_group, n_head, .. } => {
                        let dn = gs.dn.as_ref().context("missing Mamba-2 sequence state")?;
                        let geom = ssm::MambaGeom {
                            in_proj,
                            out_proj,
                            d_conv: *d_conv,
                            d_inner: *d_inner,
                            d_state: *d_state,
                            n_group: *n_group,
                            n_head: *n_head,
                        };
                        ssm::encode_mamba2(
                            &mut r,
                            p,
                            &self.ssm,
                            s,
                            lb,
                            &geom,
                            dn.conv[il].as_ref().context("missing Mamba-2 conv state")?,
                            dn.s[il].as_ref().context("missing Mamba-2 state")?,
                            if ck_on { dn.ck_conv[il].as_ref() } else { None },
                            if ck_on { dn.ck_s[il].as_ref() } else { None },
                            &self.dummy_bias,
                            &self.dummy_rw,
                            hidden,
                            d.eps,
                            m,
                            &matmul,
                        )?;
                    }
                    DecodeMixer::Attention {
                        wq,
                        wk,
                        wv,
                        wo,
                        w_attn_gate,
                        gate_packed,
                        n_kv_heads,
                        use_rope,
                        swa,
                        window,
                        vres_blend,
                        mimo,
                        ..
                    } => {
                        let kv_dim = *n_kv_heads * hd;
                        // MiMo-V2: `attn_output` reads `n_q_heads * v_dim` (compact) attention output.
                        let wo_in = mimo.as_ref().map_or(q_dim, |mx| n_qh * mx.v_dim);
                        if *gate_packed {
                            matmul(&mut r, wq, &s.xn, &s.q_packed, hidden, 2 * q_dim, m)?;
                            let len = m * q_dim;
                            let g = r.elem_groups(len);
                            let prm = SplitQGateParams { len: len as u32, hd: hd as u32, wg_x: g.0, _p: 0 };
                            r.dispatch(
                                &p.split_qgate,
                                &p.l_ro_rw_rw,
                                &[&s.q_packed, &s.q, &s.g],
                                bytemuck::bytes_of(&prm),
                                (g.0, g.1, 1),
                            )?;
                        } else {
                            matmul(&mut r, wq, &s.xn, &s.q, hidden, q_dim, m)?;
                        }
                        matmul(&mut r, wk, &s.xn, &s.k, hidden, kv_dim, m)?;
                        match (vres_blend, &self.vres) {
                            (Some(w), Some(vr)) => {
                                // Ripple value residual: V reads `lerp(x0, attn_norm(x), blend)`.
                                self.fused.vlerp(&mut r, pl, &vr.x0, &s.xn, &vr.vin, m * hidden, *w)?;
                                matmul(&mut r, wv, &vr.vin, &s.v, hidden, kv_dim, m)?;
                            }
                            (Some(_), None) => bail!("value residual scratch missing"),
                            _ if mimo.is_some() => {
                                // V projects `v_dim` wide; zero-pad to `head_dim` per head into the cache-width scratch.
                                let vd = mimo.as_ref().map_or(hd, |mx| mx.v_dim);
                                matmul(&mut r, wv, &s.xn, &s.kn, hidden, *n_kv_heads * vd, m)?;
                                self.mimo.pad_v(&mut r, &s.kn, &s.v, m * *n_kv_heads, vd, hd)?;
                            }
                            _ => matmul(&mut r, wv, &s.xn, &s.v, hidden, kv_dim, m)?,
                        }
                        if let Some(wg) = w_attn_gate {
                            matmul(&mut r, wg, &s.xn, &s.g, hidden, q_dim, m)?;
                        }
                        let slot = self.kv_slot[il];
                        let kv_span = m * kv_dim;
                        let kv_off = m * self.kv_prefix[slot];
                        let gated = w_attn_gate.is_some() || *gate_packed;
                        let no_fuse = self.fused.no_fuse;
                        let cur_q: &wgpu::Buffer;
                        if no_fuse {
                            // Unfused reference path (`TLLM_WGPU_NO_FUSE`): norm, RoPE and KV writes as separate dispatches.
                            let cq = if let Some(w) = &lb.q_norm {
                                rms(&mut r, &s.q, w, &s.qn, m * n_qh, hd, d.eps)?;
                                &s.qn
                            } else {
                                &s.q
                            };
                            let ck = if let Some(w) = &lb.k_norm {
                                rms(&mut r, &s.k, w, &s.kn, m * *n_kv_heads, hd, d.eps)?;
                                &s.kn
                            } else {
                                &s.k
                            };
                            if *use_rope {
                                let (cos, sin) = if *swa { (&s.cos_s, &s.sin_s) } else { (&s.cos_g, &s.sin_g) };
                                let half = d.rope_dim / 2;
                                for (buf, heads) in [(cq, n_qh), (ck, *n_kv_heads)] {
                                    let total = m * heads * half;
                                    let g = r.elem_groups(total);
                                    let prm = RopeParams {
                                        n_tokens: m as u32,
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
                            copy(&mut r, ck, &gs.k[slot], kv_span, 0, pos * kv_dim)?;
                            copy(&mut r, &s.v, &gs.v[slot], kv_span, 0, pos * kv_dim)?;
                            copy(&mut r, ck, &s.kv_out, kv_span, 0, kv_off)?;
                            copy(&mut r, &s.v, &s.kv_out, kv_span, 0, kv_off + kv_span)?;
                            cur_q = cq;
                        } else {
                            // Fused epilogue: per-head QK-norm + RoPE + K/V cache write in one dispatch.
                            let rope = (*use_rope).then_some((d.rope_dim, d.rope_neox));
                            let (cos, sin) = if *swa { (&s.cos_s, &s.sin_s) } else { (&s.cos_g, &s.sin_g) };
                            let qkw = self.fused_qkw[ph].as_ref().unwrap_or(&self.dummy_bias);
                            self.fused.qkv_post(
                                &mut r,
                                [&s.q, &s.k, &s.v, qkw, cos, sin, &gs.k[slot], &gs.v[slot]],
                                n_qh,
                                *n_kv_heads,
                                hd,
                                rope,
                                (lb.q_norm.is_some(), lb.k_norm.is_some()),
                                pos,
                                m,
                                d.eps,
                            )?;
                            cur_q = &s.q;
                            if dory_cfg.is_some() {
                                // Dory2.0 virtual layers share cache slots; mirror each write into `kv_out` in-graph
                                // (other models copy the new rows from the KV cache after the pass).
                                copy(&mut r, &gs.k[slot], &s.kv_out, kv_span, pos * kv_dim, kv_off)?;
                                copy(&mut r, &gs.v[slot], &s.kv_out, kv_span, pos * kv_dim, kv_off + kv_span)?;
                            }
                        }

                        if let Some(mx) = mimo {
                            self.mimo.attention(
                                &mut r,
                                (cur_q, &gs.k[slot], &gs.v[slot]),
                                self.mimo.sinks[ph].as_ref(),
                                &self.dummy_bias,
                                &s.attn,
                                (n_qh, *n_kv_heads, hd, mx.v_dim),
                                (m, pos, window.unwrap_or(0)),
                                (d.attn_scale, mx.value_scale),
                            )?;
                        } else if m == 1 {
                            let len = pos + 1;
                            let k_start = window.map_or(0, |w| pos.saturating_sub(w.saturating_sub(1)));
                            if no_fuse {
                                let prm = AttnParams {
                                    n_qh: n_qh as u32,
                                    n_kvh: *n_kv_heads as u32,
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
                                    &[cur_q, &gs.k[slot], &gs.v[slot], &s.attn],
                                    bytemuck::bytes_of(&prm),
                                    (n_qh as u32, 1, 1),
                                )?;
                            } else {
                                // Split-KV attention with the sigmoid gate fused into its (combine) epilogue.
                                self.fused.attn_decode(
                                    &mut r,
                                    pl,
                                    (cur_q, &gs.k[slot], &gs.v[slot]),
                                    gated.then_some(&s.g),
                                    &s.attn,
                                    &self.attn_part,
                                    &self.dummy_bias,
                                    (n_qh, *n_kv_heads, hd),
                                    (len, k_start),
                                    (d.attn_scale, d.attn_softcap),
                                    None,
                                )?;
                            }
                        } else {
                            let prm = PrefillAttnParams {
                                n_qh: n_qh as u32,
                                n_kvh: *n_kv_heads as u32,
                                hd: hd as u32,
                                n_tokens: m as u32,
                                start_pos: pos as u32,
                                window: window.unwrap_or(0) as u32,
                                scale: d.attn_scale,
                                softcap: d.attn_softcap,
                            };
                            let (ap, ag) = pl.attn_prefill_for(hd, n_qh, m);
                            r.dispatch(
                                ap,
                                &pl.layout_ro3_rw,
                                &[cur_q, &gs.k[slot], &gs.v[slot], &s.attn],
                                bytemuck::bytes_of(&prm),
                                ag,
                            )?;
                        }
                        if gated && (m > 1 || no_fuse) {
                            let len = m * q_dim;
                            let g = r.elem_groups(len);
                            let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                            r.dispatch(
                                &p.sigmoid_mul,
                                &p.l_rw_ro,
                                &[&s.attn, &s.g],
                                bytemuck::bytes_of(&prm),
                                (g.0, g.1, 1),
                            )?;
                        }
                        if dory_resid {
                            matmul_raw(&mut r, wo, &s.attn, &s.o, q_dim, hidden, m)?;
                            o_scale = accel.gpu_weight(wo).map_or(1.0, |w| w.scale);
                        } else {
                            matmul(&mut r, wo, &s.attn, &s.o, wo_in, hidden, m)?;
                        }
                    }
                    DecodeMixer::ShortConv { in_proj, out_proj, l_cache, .. } => {
                        matmul(&mut r, in_proj, &s.xn, &s.sc_bcx, hidden, 3 * hidden, m)?;
                        let conv_w = lb.conv_w.as_ref().context("missing shortconv_w buffer")?;
                        let conv_b = lb.conv_b.as_ref().unwrap_or(&self.dummy_bias);
                        let state_buf = gs.conv[il].as_ref().unwrap_or(&self.dummy_bias);
                        let sc_prm = ShortConvParams {
                            hidden: hidden as u32,
                            n_tokens: m as u32,
                            l_cache: *l_cache as u32,
                            has_bias: u32::from(lb.conv_b.is_some()),
                        };
                        r.dispatch(
                            &p.shortconv,
                            &p.l_shortconv,
                            &[&s.sc_bcx, conv_w, conv_b, state_buf, &s.sc_y],
                            bytemuck::bytes_of(&sc_prm),
                            ((hidden as u32).div_ceil(256), 1, 1),
                        )?;
                        matmul(&mut r, out_proj, &s.sc_y, &s.o, hidden, hidden, m)?;
                    }
                    DecodeMixer::DeltaNet {
                        qkv,
                        z,
                        alpha,
                        beta,
                        out,
                        n_k_heads,
                        n_v_heads,
                        head_k_dim,
                        head_v_dim,
                        d_conv,
                        householder,
                        dp,
                        ..
                    } => {
                        let dn = gs.dn.as_ref().context("missing DeltaNet sequence state")?;
                        let (nk, nv, dk, dv, mh) = (*n_k_heads, *n_v_heads, *head_k_dim, *head_v_dim, *householder);
                        let (kd, v_dim) = (nk * dk, nv * dv);
                        // Conv channels: Qwen3.5 `[q | k | v]`; Dory2.0 Gated DeltaProduct `[v_0.. | k_0.. | q]`.
                        let qkv_dim = if dp.is_some() { mh * v_dim + (mh + 1) * kd } else { 2 * kd + v_dim };
                        let beta_n = if dp.is_some() { mh * nv } else { nv };
                        let geom = dory::GdpGeom { nk, nv, dk, dv, m: mh, d_conv: *d_conv };
                        if let (Some(dpw), true) = (dp, geom.fused_ok(lb.conv_b.is_some())) {
                            // Fused Gated DeltaProduct: raw projections -> conv + L2 + Gram -> Gram-folded scan ->
                            // gated norm -> out projection (NVFP4 tensor scales folded into the consumers).
                            let sc = |n: &str| accel.gpu_weight(n).map_or(1.0, |w| w.scale);
                            let scales = dory::GdpScales {
                                v: sc(qkv),
                                k: sc(&dpw.wk),
                                q: sc(&dpw.wq),
                                z: sc(z),
                                a: sc(alpha),
                                b: sc(beta),
                            };
                            matmul_raw(&mut r, qkv, &s.xn, &s.dp_v, hidden, mh * v_dim, m)?;
                            matmul_raw(&mut r, &dpw.wk, &s.xn, &s.dp_k, hidden, mh * kd, m)?;
                            matmul_raw(&mut r, &dpw.wq, &s.xn, &s.dp_q, hidden, kd, m)?;
                            matmul_raw(&mut r, z, &s.xn, &s.dn_z, hidden, v_dim, m)?;
                            matmul_raw(&mut r, alpha, &s.xn, &s.dn_a, hidden, nv, m)?;
                            matmul_raw(&mut r, beta, &s.xn, &s.dn_b, hidden, beta_n, m)?;
                            let conv_w = lb.conv_w.as_ref().context("missing DeltaNet conv weight")?;
                            let st_conv = dn.conv[il].as_ref().context("missing DeltaNet conv state")?;
                            let st_s = dn.s[il].as_ref().context("missing DeltaNet state")?;
                            let ck_conv = if ck_on { dn.ck_conv[il].as_ref() } else { None };
                            let ck_s = if ck_on { dn.ck_s[il].as_ref() } else { None };
                            let adt = lb.dn_adt.as_ref().context("missing DeltaNet a/dt buffer")?;
                            let norm_w = lb.dn_norm_w.as_ref().context("missing DeltaNet norm weight")?;
                            self.dory.gdp_prep(
                                &mut r,
                                &geom,
                                (&s.dp_v, &s.dp_k, &s.dp_q),
                                conv_w,
                                st_conv,
                                &s.dn_c,
                                &s.d_gram,
                                ck_conv,
                                &self.dummy_rw,
                                m,
                                &scales,
                            )?;
                            self.dory.gdp_scan(
                                &mut r,
                                &geom,
                                [&s.dn_c, &s.d_gram, &s.dn_a, &s.dn_b, adt, st_s, &s.dn_o],
                                ck_s,
                                &self.dummy_rw,
                                m,
                                &scales,
                            )?;
                            self.dory.gdp_gnorm(
                                &mut r,
                                &s.dn_o,
                                &s.dn_z,
                                norm_w,
                                &s.dn_y,
                                m,
                                nk,
                                v_dim / nk,
                                d.eps,
                                scales.z,
                            )?;
                            matmul_raw(&mut r, out, &s.dn_y, &s.o, v_dim, hidden, m)?;
                            o_scale = sc(out);
                        } else {
                            if let Some(dpw) = dp {
                                matmul(&mut r, qkv, &s.xn, &s.dp_v, hidden, mh * v_dim, m)?;
                                matmul(&mut r, &dpw.wk, &s.xn, &s.dp_k, hidden, mh * kd, m)?;
                                matmul(&mut r, &dpw.wq, &s.xn, &s.dp_q, hidden, kd, m)?;
                                self.dory.gather(
                                    &mut r,
                                    &s.dp_v,
                                    &s.dp_k,
                                    &s.dp_q,
                                    &s.dn_qkv,
                                    m,
                                    (mh * v_dim, mh * kd, kd),
                                )?;
                            } else {
                                matmul(&mut r, qkv, &s.xn, &s.dn_qkv, hidden, qkv_dim, m)?;
                            }
                            matmul(&mut r, z, &s.xn, &s.dn_z, hidden, v_dim, m)?;
                            matmul(&mut r, alpha, &s.xn, &s.dn_a, hidden, nv, m)?;
                            matmul(&mut r, beta, &s.xn, &s.dn_b, hidden, beta_n, m)?;
                            let conv_w = lb.conv_w.as_ref().context("missing DeltaNet conv weight")?;
                            let conv_b = lb.conv_b.as_ref().unwrap_or(&self.dummy_bias);
                            let st_conv = dn.conv[il].as_ref().context("missing DeltaNet conv state")?;
                            let st_s = dn.s[il].as_ref().context("missing DeltaNet state")?;
                            let ck_conv = if ck_on { dn.ck_conv[il].as_ref() } else { None };
                            let ck_s = if ck_on { dn.ck_s[il].as_ref() } else { None };
                            let cprm = DnConvParams {
                                ch: qkv_dim as u32,
                                k: *d_conv as u32,
                                n_tok: m as u32,
                                has_bias: u32::from(lb.conv_b.is_some()),
                                ck_on: u32::from(ck_conv.is_some()),
                                _p1: 0,
                                _p2: 0,
                                _p3: 0,
                            };
                            r.dispatch(
                                &p.dn_conv,
                                &p.l_dn_conv,
                                &[&s.dn_qkv, conv_w, conv_b, st_conv, &s.dn_c, ck_conv.unwrap_or(&self.dummy_rw)],
                                bytemuck::bytes_of(&cprm),
                                ((qkv_dim as u32).div_ceil(256), 1, 1),
                            )?;
                            // L2-normalize the key blocks and the query: Qwen `[q | k]` at 0; Dory2.0 `k_0.. | q` at `mh * v_dim`.
                            let (l2_off, l2_heads, q_lo) =
                                if dp.is_some() { (mh * v_dim, (mh + 1) * nk, mh * nk) } else { (0, 2 * nk, 0) };
                            let lprm = DnL2Params {
                                d: dk as u32,
                                nk: nk as u32,
                                stride: qkv_dim as u32,
                                q_scale: 1.0 / (dk as f32).sqrt(),
                                off: l2_off as u32,
                                heads: l2_heads as u32,
                                q_lo: q_lo as u32,
                                _p: 0,
                            };
                            r.dispatch(
                                &p.dn_l2,
                                &p.l_rw,
                                &[&s.dn_c],
                                bytemuck::bytes_of(&lprm),
                                ((m * l2_heads) as u32, 1, 1),
                            )?;
                            let adt = lb.dn_adt.as_ref().context("missing DeltaNet a/dt buffer")?;
                            let (q_off, k_off, v_off) =
                                if dp.is_some() { (mh * v_dim + mh * kd, mh * v_dim, 0) } else { (0, kd, 2 * kd) };
                            let sprm = DnStepParams {
                                dk: dk as u32,
                                dv: dv as u32,
                                nk: nk as u32,
                                nv: nv as u32,
                                n_tok: m as u32,
                                qkv_stride: qkv_dim as u32,
                                // bit 0: write checkpoints; bit 1: tiled value-head order (Qwen3.5/3.6 GGUF), else grouped (Dory2.0).
                                ck_on: u32::from(ck_s.is_some()) | if dp.is_none() && d.dn_tiled { 2 } else { 0 },
                                m: mh as u32,
                                q_off: q_off as u32,
                                k_off: k_off as u32,
                                v_off: v_off as u32,
                                beta_stride: beta_n as u32,
                            };
                            r.dispatch(
                                &p.dn_step,
                                &p.l_dn_step,
                                &[&s.dn_c, &s.dn_a, &s.dn_b, adt, st_s, &s.dn_o, ck_s.unwrap_or(&self.dummy_rw)],
                                bytemuck::bytes_of(&sprm),
                                ((nv * (dv / 32)) as u32, 1, 1),
                            )?;
                            let norm_w = lb.dn_norm_w.as_ref().context("missing DeltaNet norm weight")?;
                            // Qwen: per value head over `dv`; Dory2.0: per key-head group of `v_dim / nk` channels.
                            let (n_groups, group_d, mode) =
                                if dp.is_some() { (nk, v_dim / nk, 1u32) } else { (nv, dv, 0u32) };
                            let nprm = DnNormParams {
                                d: group_d as u32,
                                nv: n_groups as u32,
                                eps: d.eps,
                                mode,
                                wstride: group_d as u32,
                                _p0: 0,
                                _p1: 0,
                                _p2: 0,
                            };
                            r.dispatch(
                                &p.dn_norm,
                                &p.l_attn,
                                &[&s.dn_o, &s.dn_z, norm_w, &s.dn_y],
                                bytemuck::bytes_of(&nprm),
                                ((m * n_groups) as u32, 1, 1),
                            )?;
                            matmul(&mut r, out, &s.dn_y, &s.o, v_dim, hidden, m)?;
                        }
                    }
                }
                if has_mixer && dory_resid {
                    // Loop-conditioned branch gate `(1 + gate(c))` and the residual add in one dispatch.
                    let og = cond.map(|row| row + 2 * hidden);
                    self.dory.gate_add(&mut r, &s.x, &s.o, tab, m, hidden, og, o_scale)?;
                } else if let (true, Some(row)) = (has_mixer, cond) {
                    // Loop-conditioned branch gate `(1 + gate(c))`.
                    self.dory.film(&mut r, &s.o, tab, m, hidden, Some(row + 2 * hidden), None)?;
                }
                // Residual add (+ post-norm) and the FFN pre-norm in one dispatch (not for Dory2.0's gated add).
                let fuse_ffn_norm =
                    fuse_norms && has_mixer && cond.is_none() && !dory_resid && !matches!(l.ffn, DecodeFfn::None);
                if has_mixer && dory_resid {
                    // Done above by the Dory2.0 fused gate + residual add.
                } else if !has_mixer {
                    // Nemotron-H FFN block: no mixer, so nothing to add to the residual stream here.
                } else if fuse_ffn_norm {
                    self.fused.add_rms(
                        &mut r,
                        &s.x,
                        &s.o,
                        lb.post_attn_norm.as_ref().map(|w| (w, d.post_norm_eps)),
                        Some((&lb.ffn_norm, &s.xn)),
                        m,
                        hidden,
                        d.eps,
                        &self.dummy_bias,
                        &self.dummy_rw,
                    )?;
                } else if let Some(w) = &lb.post_attn_norm {
                    rms(&mut r, &s.o, w, &s.on, m, hidden, d.post_norm_eps)?;
                    add(&mut r, &s.x, &s.on, m * hidden)?;
                } else if nemh_fuse {
                    res_pending = Some(&s.o);
                } else {
                    add(&mut r, &s.x, &s.o, m * hidden)?;
                }

                if matches!(l.ffn, DecodeFfn::None) {
                    continue;
                }
                if !fuse_ffn_norm {
                    if let Some(row) = cond {
                        self.dory.norm_film(
                            &mut r,
                            &s.x,
                            &lb.ffn_norm,
                            tab,
                            &s.xn,
                            m,
                            hidden,
                            d.eps,
                            (row, row + hidden),
                        )?;
                        cond_pre(&mut r, row, ph)?;
                    } else {
                        norm_in(&mut r, &mut res_pending, &lb.ffn_norm)?;
                    }
                }
                let mut f_scale = 1.0f32;
                match &l.ffn {
                    DecodeFfn::None => {}
                    DecodeFfn::Dense { gate, up, down, inter } if gate.is_empty() => {
                        // Ungated squared-ReLU MLP (Dory2.0): `down(relu2(up(x)))`.
                        if dory_cfg.is_some() && lb.post_ffn_norm.is_none() {
                            // Tensor scales ride along: `relu2(su * up)`, `sd * down` folded into the gated add.
                            matmul_raw(&mut r, up, &s.xn, &s.fu, hidden, *inter, m)?;
                            self.dory.relu2_scale(
                                &mut r,
                                &s.fu,
                                m * *inter,
                                accel.gpu_weight(up).map_or(1.0, |w| w.scale),
                            )?;
                            matmul_raw(&mut r, down, &s.fu, &s.fo, *inter, hidden, m)?;
                            f_scale = accel.gpu_weight(down).map_or(1.0, |w| w.scale);
                        } else {
                            matmul(&mut r, up, &s.xn, &s.fu, hidden, *inter, m)?;
                            self.ssm.relu2(&mut r, p, &s.fu, m * *inter)?;
                            matmul(&mut r, down, &s.fu, &s.fo, *inter, hidden, m)?;
                        }
                    }
                    DecodeFfn::Dense { gate, up, down, inter } => {
                        let act = if d.swiglu_clamp > 0.0 {
                            GluAct::SiluClamp(d.swiglu_clamp)
                        } else if d.gelu {
                            GluAct::Gelu
                        } else {
                            GluAct::Silu
                        };
                        // Decode / small verify: gate, up and the activation in one matvec.
                        let fused_glu = match (accel.gpu_weight(gate), accel.gpu_weight(up)) {
                            (Some(g), Some(u)) => {
                                self.fused.glu(&mut r, pl, (g, u), &s.xn, &s.fm, (hidden, *inter, m), act)?
                            }
                            _ => false,
                        };
                        if !fused_glu {
                            matmul(&mut r, gate, &s.xn, &s.fg, hidden, *inter, m)?;
                            matmul(&mut r, up, &s.xn, &s.fu, hidden, *inter, m)?;
                            let act_len = m * *inter;
                            if let GluAct::SiluClamp(c) = act {
                                self.fused.silu_clamp(&mut r, pl, [&s.fg, &s.fu, &s.fm], act_len, c)?;
                            } else {
                                let g = r.elem_groups(act_len);
                                let prm = ElemParams { len: act_len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                                let pipe = if d.gelu { &pl.gelu_mul } else { &pl.silu_mul };
                                r.dispatch(
                                    pipe,
                                    &pl.layout_ro_ro_rw,
                                    &[&s.fg, &s.fu, &s.fm],
                                    bytemuck::bytes_of(&prm),
                                    (g.0, g.1, 1),
                                )?;
                            }
                        }
                        matmul(&mut r, down, &s.fm, &s.fo, *inter, hidden, m)?;
                    }
                    DecodeFfn::Moe {
                        router,
                        n_experts,
                        top_k,
                        gate_exps,
                        up_exps,
                        down_exps,
                        expert_inter,
                        shared,
                        ..
                    } => {
                        let n_slots = m * *top_k;
                        // Nemotron-H resident MoE layer: fused router + job tables, expert-grouped batches
                        // (indirect dispatch), shared + routed activation in one pass, fused epilogue.
                        let nemh_moe = nemh_model
                            && gate_exps.is_empty()
                            && self.moe_hot[il] == usize::MAX
                            && lb.shared_gate.is_none()
                            && shared.as_ref().is_none_or(|(sg, ..)| sg.is_empty());
                        let grouped = nemh_moe
                            && m > 1
                            && n_slots as u32 <= max_wg
                            && std::env::var_os("TLLM_WGPU_NO_MOE_GROUPING").is_none();
                        // 1. Router matmul -> [m, n_experts]
                        matmul(&mut r, router, &s.xn, &s.moe_logits, hidden, *n_experts, m)?;
                        // 2. GPU top-k routing -> route_out[m * top_k * 2]
                        let r_prm = MoeRouteParams {
                            n_tokens: m as u32,
                            n_experts: *n_experts as u32,
                            top_k: *top_k as u32,
                            use_sigmoid: u32::from(d.moe_use_sigmoid),
                            norm_weights: u32::from(d.moe_norm_weights),
                            has_bias: u32::from(lb.router_bias.is_some()),
                            weights_scale: d.expert_weights_scale,
                            _p: 0,
                        };
                        let bias_buf = lb.router_bias.as_ref().unwrap_or(&self.dummy_bias);
                        if nemh_moe {
                            self.nemh.route_jobs(
                                &mut r,
                                &r_prm,
                                &s.moe_logits,
                                bias_buf,
                                &s.moe_route,
                                &s.moe_jobs,
                                &s.moe_jobs_dn,
                                m,
                            )?;
                            if grouped {
                                let ub = accel.expert_banks.get(up_exps).context("resident expert bank missing")?;
                                let db = accel.expert_banks.get(down_exps).context("resident expert bank missing")?;
                                self.nemh.group_jobs(
                                    &mut r,
                                    &s.moe_route,
                                    &s.moe_jobs,
                                    &s.moe_jobs_dn,
                                    &s.moe_args,
                                    n_slots,
                                    *top_k,
                                    *n_experts,
                                    pl.moe.mul_mat_id_groups_for(ub.ty, ub.n_out, ub.n_in, max_wg),
                                    pl.moe.mul_mat_id_groups_for(db.ty, db.n_out, db.n_in, max_wg),
                                )?;
                            }
                        } else {
                            r.dispatch(
                                &pl.moe.route,
                                &pl.layout_ro_ro_rw,
                                &[&s.moe_logits, bias_buf, &s.moe_route],
                                bytemuck::bytes_of(&r_prm),
                                (m as u32, 1, 1),
                            )?;
                        }
                        let hot = self.moe_hot[il];
                        // Host-tier layer on a decode token: one command buffer, no host turn (see `host_tier`).
                        let tiered: Option<&crate::host_tier::TierLayer> =
                            if m == 1 { self.tier.as_ref().and_then(|t| t.layers[il].as_ref()) } else { None };
                        let pipe = if d.gelu { &pl.gelu_mul } else { &pl.silu_mul };
                        // The resident experts' work (gate/up, gated activation, down, weighted
                        // combine into `fo`) and the shared expert.
                        let routed = |r: &mut Rec, with_shared: bool| -> Result<()> {
                            if nemh_moe {
                                let sh = shared.as_ref().filter(|_| with_shared);
                                if let Some((_, su, _, s_inter)) = sh {
                                    matmul(r, su, &s.xn, &s.fm, hidden, *s_inter, m)?;
                                }
                                nemh_mul_mat_id(
                                    r,
                                    up_exps,
                                    &s.xn,
                                    &s.moe_jobs,
                                    &s.moe_fm,
                                    n_slots,
                                    grouped.then_some(0),
                                )?;
                                let act_len = n_slots * *expert_inter;
                                match sh {
                                    Some((_, _, _, s_inter)) => {
                                        self.nemh.relu2_dual(r, &s.fm, m * *s_inter, &s.moe_fm, act_len)?
                                    }
                                    None => self.ssm.relu2(r, p, &s.moe_fm, act_len)?,
                                }
                                if let Some((_, _, sd, s_inter)) = sh {
                                    matmul(r, sd, &s.fm, &s.moe_shared_fo, *s_inter, hidden, m)?;
                                }
                                nemh_mul_mat_id(
                                    r,
                                    down_exps,
                                    &s.moe_fm,
                                    &s.moe_jobs_dn,
                                    &s.moe_fd,
                                    n_slots,
                                    grouped.then_some(16),
                                )?;
                                return self.nemh.finish(
                                    r,
                                    &s.moe_fd,
                                    &s.moe_route,
                                    sh.map(|_| &s.moe_shared_fo),
                                    &self.dummy_bias,
                                    &s.fo,
                                    m,
                                    hidden,
                                    *top_k,
                                );
                            }
                            // Prefill batches: sort the slots by expert and run the tiled expert GEMM.
                            let tiled = 'tiled: {
                                if tiered.is_some()
                                    || hot == 0
                                    || gate_exps.is_empty()
                                    || std::env::var_os("TLLM_WGPU_NO_MOE_TILE").is_some()
                                {
                                    break 'tiled None;
                                }
                                let banks = [gate_exps, up_exps, down_exps].map(|n| accel.expert_banks.get(n));
                                match banks {
                                    [Some(g), Some(u), Some(dn)]
                                        if crate::tile_gemm::tiled_usable(
                                            &pl.moe,
                                            &[g, u, dn],
                                            m,
                                            n_slots,
                                            *n_experts,
                                        ) =>
                                    {
                                        Some((g, u, dn))
                                    }
                                    _ => None,
                                }
                            };
                            if let (Some(tl), Some(tier)) = (tiered, self.tier.as_ref()) {
                                let gb = accel.expert_banks.get(gate_exps).context("resident expert bank missing")?;
                                let db = accel.expert_banks.get(down_exps).context("resident expert bank missing")?;
                                let (gx_gu, gy_gu) = pl.moe.mul_mat_id_groups_for(gb.ty, gb.n_out, gb.n_in, max_wg);
                                let (gx_dn, gy_dn) = pl.moe.mul_mat_id_groups_for(db.ty, db.n_out, db.n_in, max_wg);
                                let tp = crate::host_tier::TranslateParams {
                                    top_k: *top_k as u32,
                                    log_off: (tl.ord * tier.log_stride) as u32,
                                    gx_gu,
                                    gy_gu,
                                    gx_dn,
                                    gy_dn,
                                    table_words: (crate::host_tier::TABLE_BYTES / 4) as u32,
                                    _p: 0,
                                };
                                r.dispatch(
                                    &tier.pipes.translate,
                                    &tier.pipes.layout,
                                    &[&s.moe_route, &tl.slot_tab, &tier.jobs, &tier.args, &tier.log],
                                    bytemuck::bytes_of(&tp),
                                    (1, 1, 1),
                                )?;
                                // One indirect MUL_MAT_ID per tier: resident jobs on the arena, missing jobs on the host bank.
                                let tmm = |r: &mut Rec,
                                           bank: &crate::backend::GpuExpertBank,
                                           w: &crate::wview::WeightView,
                                           jobs: &crate::wview::WeightView,
                                           x: &wgpu::Buffer,
                                           out: &wgpu::Buffer,
                                           gx: u32,
                                           args_at: u64|
                                 -> Result<()> {
                                    let pipe = pl
                                        .moe
                                        .mul_mat_id_pipeline_for(bank.ty, bank.n_in)
                                        .context("no mul_mat_id pipeline")?;
                                    let prm = MulMatIdParams {
                                        n_in: bank.n_in as u32,
                                        n_out: bank.n_out as u32,
                                        n_groups: *top_k as u32,
                                        out_tile_x: gx,
                                        exp_stride_bytes: bank.exp_stride_bytes as u32,
                                        w_off: w.w_off(),
                                        _p2: 0,
                                        _p3: 0,
                                    };
                                    r.dispatch_indirect(
                                        pipe,
                                        &pl.layout_ro3_rw,
                                        &[x, w, jobs, out],
                                        bytemuck::bytes_of(&prm),
                                        &tier.args,
                                        args_at,
                                    )
                                };
                                let ub = accel.expert_banks.get(up_exps).context("resident expert bank missing")?;
                                let t = &tier.tables;
                                tmm(r, gb, &gb.chunks[0], &t[0], &s.xn, &s.moe_fg, gx_gu, 0)?;
                                tmm(r, gb, &tl.gate.view, &t[2], &s.xn, &s.moe_fg, gx_gu, 24)?;
                                tmm(r, ub, &ub.chunks[0], &t[0], &s.xn, &s.moe_fu, gx_gu, 0)?;
                                tmm(r, ub, &tl.up.view, &t[2], &s.xn, &s.moe_fu, gx_gu, 24)?;
                                let act_len = n_slots * *expert_inter;
                                let g = r.elem_groups(act_len);
                                let aprm = ElemParams { len: act_len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                                r.dispatch(
                                    pipe,
                                    &pl.layout_ro_ro_rw,
                                    &[&s.moe_fg, &s.moe_fu, &s.moe_fm],
                                    bytemuck::bytes_of(&aprm),
                                    (g.0, g.1, 1),
                                )?;
                                tmm(r, db, &db.chunks[0], &t[1], &s.moe_fm, &s.moe_fd, gx_dn, 12)?;
                                tmm(r, db, &tl.down.view, &t[3], &s.moe_fm, &s.moe_fd, gx_dn, 36)?;
                                let comb_len = m * hidden;
                                let cg = r.elem_groups(comb_len);
                                let cprm = MoeCombineParams {
                                    n_tokens: m as u32,
                                    hidden: hidden as u32,
                                    top_k: *top_k as u32,
                                    wg_x: cg.0,
                                };
                                r.dispatch(
                                    &pl.moe.combine,
                                    &pl.layout_ro_ro_rw,
                                    &[&s.moe_fd, &s.moe_route, &s.fo],
                                    bytemuck::bytes_of(&cprm),
                                    (cg.0, cg.1, 1),
                                )?;
                            } else if let Some((gb, ub, db)) = tiled {
                                let (moe, ne) = (&pl.moe, *n_experts);
                                r.tile_jobs(moe, &s.moe_route, &s.moe_jobs, &s.moe_args, gb, db, n_slots, ne)?;
                                let l3 = &pl.layout_ro3_rw;
                                let tk = *top_k;
                                r.tiled_mul_mat_id(
                                    moe,
                                    l3,
                                    gb,
                                    &s.xn,
                                    &s.moe_jobs,
                                    &s.moe_fg,
                                    &s.moe_args,
                                    tk,
                                    n_slots,
                                    ne,
                                    0,
                                )?;
                                r.tiled_mul_mat_id(
                                    moe,
                                    l3,
                                    ub,
                                    &s.xn,
                                    &s.moe_jobs,
                                    &s.moe_fu,
                                    &s.moe_args,
                                    tk,
                                    n_slots,
                                    ne,
                                    0,
                                )?;
                                let act_len = n_slots * *expert_inter;
                                let g = r.elem_groups(act_len);
                                let aprm = ElemParams { len: act_len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                                r.dispatch(
                                    pipe,
                                    &pl.layout_ro_ro_rw,
                                    &[&s.moe_fg, &s.moe_fu, &s.moe_fm],
                                    bytemuck::bytes_of(&aprm),
                                    (g.0, g.1, 1),
                                )?;
                                r.tiled_mul_mat_id(
                                    moe,
                                    l3,
                                    db,
                                    &s.moe_fm,
                                    &s.moe_jobs,
                                    &s.moe_fd,
                                    &s.moe_args,
                                    1,
                                    n_slots,
                                    ne,
                                    16,
                                )?;
                                let comb_len = m * hidden;
                                let cg = r.elem_groups(comb_len);
                                let cprm = MoeCombineParams {
                                    n_tokens: m as u32,
                                    hidden: hidden as u32,
                                    top_k: *top_k as u32,
                                    wg_x: cg.0,
                                };
                                r.dispatch(
                                    &pl.moe.combine,
                                    &pl.layout_ro_ro_rw,
                                    &[&s.moe_fd, &s.moe_route, &s.fo],
                                    bytemuck::bytes_of(&cprm),
                                    (cg.0, cg.1, 1),
                                )?;
                            } else if hot != 0 {
                                // 3. Pack gate/up job table on GPU & run single-dispatch MUL_MAT_ID for gate + up
                                let pj0 =
                                    MoePackJobsParams { n_tokens: m as u32, top_k: *top_k as u32, mode: 0, _p: 0 };
                                r.dispatch(
                                    &pl.moe.pack_jobs,
                                    &pl.moe.layout_ro_rw,
                                    &[&s.moe_route, &s.moe_jobs],
                                    bytemuck::bytes_of(&pj0),
                                    ((n_slots as u32).div_ceil(64), 1, 1),
                                )?;
                                let act_len = n_slots * *expert_inter;
                                if gate_exps.is_empty() {
                                    // Ungated squared-ReLU experts (Nemotron-H): `down(relu2(up(x)))`.
                                    mul_mat_id(r, up_exps, &s.xn, &s.moe_jobs, &s.moe_fm, n_slots)?;
                                    self.ssm.relu2(r, p, &s.moe_fm, act_len)?;
                                } else {
                                    let (gb, ub) = (accel.expert_banks.get(gate_exps), accel.expert_banks.get(up_exps));
                                    let fused = match (gb, ub) {
                                        (Some(gb), Some(ub)) => self.fused.glu_moe(
                                            r,
                                            pl,
                                            (gb, ub),
                                            &s.xn,
                                            &s.moe_jobs,
                                            &s.moe_fm,
                                            n_slots,
                                            if d.gelu { GluAct::Gelu } else { GluAct::Silu },
                                        )?,
                                        _ => false,
                                    };
                                    if !fused {
                                        mul_mat_id(r, gate_exps, &s.xn, &s.moe_jobs, &s.moe_fg, n_slots)?;
                                        mul_mat_id(r, up_exps, &s.xn, &s.moe_jobs, &s.moe_fu, n_slots)?;
                                        // 4. Fused gated activation over all n_slots * expert_inter elements
                                        let g = r.elem_groups(act_len);
                                        let aprm = ElemParams { len: act_len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
                                        r.dispatch(
                                            pipe,
                                            &pl.layout_ro_ro_rw,
                                            &[&s.moe_fg, &s.moe_fu, &s.moe_fm],
                                            bytemuck::bytes_of(&aprm),
                                            (g.0, g.1, 1),
                                        )?;
                                    }
                                }
                                // 5. Pack down job table & run single-dispatch MUL_MAT_ID for down
                                let pj1 =
                                    MoePackJobsParams { n_tokens: m as u32, top_k: *top_k as u32, mode: 1, _p: 0 };
                                r.dispatch(
                                    &pl.moe.pack_jobs,
                                    &pl.moe.layout_ro_rw,
                                    &[&s.moe_route, &s.moe_jobs],
                                    bytemuck::bytes_of(&pj1),
                                    ((n_slots as u32).div_ceil(64), 1, 1),
                                )?;
                                mul_mat_id(r, down_exps, &s.moe_fm, &s.moe_jobs, &s.moe_fd, n_slots)?;
                                // 6. Weighted combine over top_k into `s.fo`
                                let comb_len = m * hidden;
                                let cg = r.elem_groups(comb_len);
                                let cprm = MoeCombineParams {
                                    n_tokens: m as u32,
                                    hidden: hidden as u32,
                                    top_k: *top_k as u32,
                                    wg_x: cg.0,
                                };
                                r.dispatch(
                                    &pl.moe.combine,
                                    &pl.layout_ro_ro_rw,
                                    &[&s.moe_fd, &s.moe_route, &s.fo],
                                    bytemuck::bytes_of(&cprm),
                                    (cg.0, cg.1, 1),
                                )?;
                            }
                            // 7. Optional shared expert added into `s.fo`
                            if let (true, Some((sg, su, sd, s_inter))) = (with_shared, shared) {
                                let slen = m * *s_inter;
                                if sg.is_empty() {
                                    matmul(r, su, &s.xn, &s.fm, hidden, *s_inter, m)?;
                                    self.ssm.relu2(r, p, &s.fm, slen)?;
                                } else {
                                    matmul(r, sg, &s.xn, &s.fg, hidden, *s_inter, m)?;
                                    matmul(r, su, &s.xn, &s.fu, hidden, *s_inter, m)?;
                                    let sg_wg = r.elem_groups(slen);
                                    let sprm = ElemParams { len: slen as u32, wg_x: sg_wg.0, _p1: 0, _p2: 0 };
                                    r.dispatch(
                                        pipe,
                                        &pl.layout_ro_ro_rw,
                                        &[&s.fg, &s.fu, &s.fm],
                                        bytemuck::bytes_of(&sprm),
                                        (sg_wg.0, sg_wg.1, 1),
                                    )?;
                                }
                                matmul(r, sd, &s.fm, &s.moe_shared_fo, *s_inter, hidden, m)?;
                                if let Some(gw) = &lb.shared_gate {
                                    let gprm = SharedGateParams { hidden: hidden as u32, _p1: 0, _p2: 0, _p3: 0 };
                                    r.dispatch(
                                        &p.shared_gate,
                                        &p.l_attn,
                                        &[&s.xn, gw, &s.moe_shared_fo, &s.fo],
                                        bytemuck::bytes_of(&gprm),
                                        (m as u32, 1, 1),
                                    )?;
                                } else {
                                    add(r, &s.fo, &s.moe_shared_fo, m * hidden)?;
                                }
                            }
                            Ok(())
                        };
                        let begin_pass = |enc: &mut wgpu::CommandEncoder| {
                            enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("gpu_forward_seg"),
                                timestamp_writes: None,
                            })
                            .forget_lifetime()
                        };
                        if hot == usize::MAX || tiered.is_some() {
                            routed(&mut r, true)?;
                        } else {
                            // Split layer. GPU-only policy (default): experts outside the VRAM arena are
                            // copied into a slot the GPU then waits for (or run in waves); with
                            // `TLLM_EXPERT_CPU_OVERLAP` they are computed on the CPU instead.
                            // Predict the next split layers' routing on the GPU (their routers
                            // applied to this layer's residual through their own pre-FFN norm,
                            // Pre-gated MoE / Strata `ahead()` generalized to several MoE layers),
                            // end this segment and read back routing, layer input and the gate
                            // candidates; the host fuses them with its priors.
                            let mut pred_meta: Vec<(usize, usize, usize, Vec<&String>)> = Vec::new();
                            let pm = m.min(PRED_ROWS);
                            let pred_targets = if m == 1 && crate::expert_arena::skip_decode_lookahead() {
                                Vec::new()
                            } else {
                                self.moe_cache.lock().unwrap_or_else(|e| e.into_inner()).lookahead(il)
                            };
                            for (il2, lead) in pred_targets {
                                let DecodeFfn::Moe {
                                    router: router2,
                                    n_experts: ne2,
                                    top_k: tk2,
                                    gate_exps: g2,
                                    up_exps: u2,
                                    down_exps: d2,
                                    ..
                                } = &d.layers[il2].ffn
                                else {
                                    continue;
                                };
                                let kc = pred_cands(*tk2, *ne2);
                                if kc == 0 {
                                    continue;
                                }
                                let src = if crate::expert_predict::pred_from_residual() {
                                    rms(&mut r, &s.x, &self.layers[il2].ffn_norm, &s.moe_pred_xn, pm, hidden, d.eps)?;
                                    &s.moe_pred_xn
                                } else {
                                    &s.xn
                                };
                                matmul(&mut r, router2, src, &s.moe_pred, hidden, *ne2, pm)?;
                                let p_prm = MoeRouteParams {
                                    n_tokens: pm as u32,
                                    n_experts: *ne2 as u32,
                                    top_k: kc as u32,
                                    use_sigmoid: u32::from(d.moe_use_sigmoid),
                                    // Raw gate probabilities: the host fuses and normalizes.
                                    norm_weights: 0,
                                    has_bias: u32::from(self.layers[il2].router_bias.is_some()),
                                    weights_scale: 0.0,
                                    _p: 0,
                                };
                                let bias2 = self.layers[il2].router_bias.as_ref().unwrap_or(&self.dummy_bias);
                                r.dispatch(
                                    &pl.moe.route,
                                    &pl.layout_ro_ro_rw,
                                    &[&s.moe_pred, bias2, &s.moe_pred_route[lead - 1]],
                                    bytemuck::bytes_of(&p_prm),
                                    (pm as u32, 1, 1),
                                )?;
                                let nb = [g2, u2, d2].into_iter().filter(|n| !n.is_empty()).collect();
                                pred_meta.push((il2, lead, pm * kc * 2, nb));
                            }
                            r.pass = None;
                            let route_words = n_slots * 2;
                            let xn_words = m * hidden;
                            let pred_words: usize = pred_meta.iter().map(|p| p.2).sum();
                            r.enc().copy_buffer_to_buffer(&s.moe_route, 0, &s.staging_seg, 0, (route_words * 4) as u64);
                            r.enc().copy_buffer_to_buffer(
                                &s.xn,
                                0,
                                &s.staging_seg,
                                (route_words * 4) as u64,
                                (xn_words * 4) as u64,
                            );
                            let mut pred_off = route_words + xn_words;
                            for (_, lead, words, _) in &pred_meta {
                                r.enc().copy_buffer_to_buffer(
                                    &s.moe_pred_route[lead - 1],
                                    0,
                                    &s.staging_seg,
                                    (pred_off * 4) as u64,
                                    (words * 4) as u64,
                                );
                                pred_off += words;
                            }
                            let done = std::mem::replace(
                                r.enc(),
                                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("gpu_forward_seg"),
                                }),
                            );
                            crate::profile::submit(queue, done.finish());
                            let host_turn = crate::profile::scope(crate::profile::Bucket::HostTurn);
                            let t_ph = std::time::Instant::now();
                            let seg = read_seg(device, &s.staging_seg, route_words, xn_words, pred_words)?;
                            crate::expert_arena::phase_add(0, t_ph);
                            let t_ph = std::time::Instant::now();
                            let (xn_host, mut route) = (seg.xn, seg.route);
                            // Bring the routed experts into this layer's VRAM arena (decayed-count
                            // slot policy), then point the routing at slots; whatever still has no
                            // slot runs on the CPU.
                            let banks: Vec<&String> =
                                [gate_exps, up_exps, down_exps].into_iter().filter(|n| !n.is_empty()).collect();
                            let t_seg = seg_t0.elapsed().as_nanos() as u64;
                            let ro = arena_route(&self.moe_cache, il, hot, &mut route, *top_k, &banks, inner, accel)?;
                            crate::expert_arena::phase_add(1, t_ph);
                            let t_ph = std::time::Instant::now();
                            self.moe_cache
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .note_timing(ro.copies, ro.copy_ns, t_seg);
                            let (cold, waves) = (ro.cold, ro.waves);
                            queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&route));
                            // Read-ahead for the next split layer's predicted experts.
                            let ahead = if pred_meta.is_empty() {
                                Ahead::none()
                            } else {
                                let mut at = 0;
                                let mut targets = Vec::with_capacity(pred_meta.len());
                                for (il2, lead, words, nb) in &pred_meta {
                                    targets.push(PredTarget {
                                        il: *il2,
                                        lead: *lead,
                                        hot: self.moe_hot[*il2],
                                        banks: nb.clone(),
                                        words: &seg.pred[at..at + words],
                                    });
                                    at += words;
                                }
                                arena_ahead_plan(&self.moe_cache, &targets, m.min(PRED_ROWS), inner, accel)
                            };
                            crate::expert_arena::phase_add(2, t_ph);
                            // Submit the resident experts' work now so the GPU runs it while the
                            // CPU computes the cold experts (colibri / LocalMaxxer relay).
                            let mut has_cold = false;
                            if hot != 0 {
                                r.pass = Some(begin_pass(r.enc()));
                                routed(&mut r, true)?;
                                if !waves.is_empty() {
                                    // More distinct experts than slots: save this wave's output, then
                                    // copy the next group in (the GPU waits for it) and run it.
                                    copy(&mut r, &s.fo, &s.moe_cold, m * hidden, 0, 0)?;
                                    for wave in &waves {
                                        r.pass = None;
                                        let done = std::mem::replace(
                                            r.enc(),
                                            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                                label: Some("gpu_forward_seg"),
                                            }),
                                        );
                                        queue.submit(Some(done.finish()));
                                        let t_ph = std::time::Instant::now();
                                        arena_wave_load(&self.moe_cache, wave, &banks, inner, accel)?;
                                        crate::expert_arena::phase_add(4, t_ph);
                                        queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&wave.route));
                                        r.pass = Some(begin_pass(r.enc()));
                                        routed(&mut r, false)?;
                                        add(&mut r, &s.moe_cold, &s.fo, m * hidden)?;
                                    }
                                    copy(&mut r, &s.moe_cold, &s.fo, m * hidden, 0, 0)?;
                                }
                                r.pass = None;
                                if !cold.is_empty() || !ahead.is_empty() {
                                    let done = std::mem::replace(
                                        r.enc(),
                                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                            label: Some("gpu_forward_seg"),
                                        }),
                                    );
                                    crate::profile::submit(queue, done.finish());
                                    if !cold.is_empty() {
                                        self.moe_cache.lock().unwrap_or_else(|e| e.into_inner()).count_overlap();
                                    }
                                }
                            }
                            if !cold.is_empty() {
                                let _cpu = crate::profile::scope(crate::profile::Bucket::CpuExperts);
                                let cold_out = inner.decode_moe_cold_experts(il, &xn_host, m, &cold)?;
                                if hot == 0 {
                                    queue.write_buffer(&s.fo, 0, bytemuck::cast_slice(&cold_out));
                                } else {
                                    queue.write_buffer(&s.moe_cold, 0, bytemuck::cast_slice(&cold_out));
                                    has_cold = true;
                                }
                            }
                            let t_ph = std::time::Instant::now();
                            arena_ahead_copy(&self.moe_cache, &ahead, inner, accel)?;
                            crate::expert_arena::phase_add(3, t_ph);
                            drop(host_turn);
                            seg_t0 = std::time::Instant::now();
                            r.pass = Some(begin_pass(r.enc()));
                            if has_cold {
                                add(&mut r, &s.fo, &s.moe_cold, m * hidden)?;
                            }
                            if hot == 0 {
                                routed(&mut r, true)?;
                            }
                        }
                    }
                }
                // Residual add (+ post-norm), fused with the next pre-norm (the next layer's attention norm, or the
                // final norm feeding the LM head) when that norm follows directly.
                let next_norm: Option<(&wgpu::Buffer, &wgpu::Buffer, bool)> = if !fuse_norms || dory_cfg.is_some() {
                    None
                } else {
                    match steps.get(si + 1) {
                        Some(Step::Layer { ph: nph, cond: None, .. })
                            if !matches!(d.layers[*nph].mixer, DecodeMixer::None) =>
                        {
                            Some((&self.layers[*nph].attn_norm, &s.xn, false))
                        }
                        None if logits_rows > 0 && (m == 1 || all_logits) => Some((&self.out_norm, &s.xf, true)),
                        _ => None,
                    }
                };
                if dory_cfg.is_some() && lb.post_ffn_norm.is_none() {
                    // Dory2.0: loop gate + residual add with the folded NVFP4 `down` scale, one dispatch.
                    let og = cond.map(|row| row + 2 * hidden);
                    self.dory.gate_add(&mut r, &s.x, &s.fo, tab, m, hidden, og, f_scale)?;
                } else if next_norm.is_some() || (fuse_norms && lb.post_ffn_norm.is_some()) {
                    if let Some(row) = cond {
                        self.dory.film(&mut r, &s.fo, tab, m, hidden, Some(row + 2 * hidden), None)?;
                    }
                    self.fused.add_rms(
                        &mut r,
                        &s.x,
                        &s.fo,
                        lb.post_ffn_norm.as_ref().map(|w| (w, d.post_norm_eps)),
                        next_norm.map(|(w, out, _)| (w, out)),
                        m,
                        hidden,
                        d.eps,
                        &self.dummy_bias,
                        &self.dummy_rw,
                    )?;
                    match next_norm {
                        Some((_, _, true)) => final_norm_done = true,
                        Some(_) => attn_norm_done = true,
                        None => {}
                    }
                } else if let Some(w) = &lb.post_ffn_norm {
                    if let Some(row) = cond {
                        self.dory.film(&mut r, &s.fo, tab, m, hidden, Some(row + 2 * hidden), None)?;
                    }
                    rms(&mut r, &s.fo, w, &s.fon, m, hidden, d.post_norm_eps)?;
                    add(&mut r, &s.x, &s.fon, m * hidden)?;
                } else if nemh_fuse {
                    res_pending = Some(&s.fo);
                } else {
                    add(&mut r, &s.x, &s.fo, m * hidden)?;
                }
                n_layers_done += 1;
                if flush_every > 0 && n_layers_done.is_multiple_of(flush_every) {
                    r.flush_submit();
                }
            }

            // The last block's residual add: folded into the output norm when that norm runs on every row.
            let mut fused_final = false;
            if let Some(o) = res_pending.take() {
                if logits_rows > 0 && (all_logits || m == 1) {
                    self.nemh.add_rms(&mut r, &s.x, o, &self.out_norm, &s.xf, m, hidden, d.eps)?;
                    fused_final = true;
                } else {
                    add(&mut r, &s.x, o, m * hidden)?;
                }
            }

            // Optional tap after the final layer (if `tap_layers` includes `n_layers`).
            for (ti_idx, &tl) in tap_layers.iter().enumerate() {
                if tl == d.layers.len() {
                    for ri in 0..m {
                        copy(&mut r, &s.x, &s.tap_out, hidden, ri * hidden, (ri * n_taps + ti_idx) * hidden)?;
                    }
                }
            }

            if logits_rows > 0 {
                if fused_final || final_norm_done {
                    // `xf` already holds the normalized rows (Nemotron-H owed add or the generic fused epilogue).
                } else if all_logits {
                    rms(&mut r, &s.x, &self.out_norm, &s.xf, m, hidden, d.eps)?;
                } else if m == 1 {
                    rms(&mut r, &s.x, &self.out_norm, &s.xf, 1, hidden, d.eps)?;
                } else {
                    copy(&mut r, &s.x, &s.xf_in, hidden, (m - 1) * hidden, 0)?;
                    rms(&mut r, &s.xf_in, &self.out_norm, &s.xf, 1, hidden, d.eps)?;
                }
                matmul(&mut r, &d.lm_head, &s.xf, &s.logits, hidden, d.vocab, logits_rows)?;
                if (d.logit_scale - 1.0).abs() > f32::EPSILON || d.final_softcap > 0.0 {
                    let len = logits_rows * d.vocab;
                    let g = r.elem_groups(len);
                    let prm = ScaleParams { len: len as u32, wg_x: g.0, scale: d.logit_scale, cap: d.final_softcap };
                    r.dispatch(&p.scale_softcap, &p.l_rw, &[&s.logits], bytemuck::bytes_of(&prm), (g.0, g.1, 1))?;
                }
                if let (Some(req), Some(sampler)) = (&sample_req, &self.sampler) {
                    let pass = r.pass.as_mut().context("compute pass closed")?;
                    sampler.encode(device, queue, pass, &s.logits, req);
                }
            }
            if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                eprintln!("[tllm-wgpu] resident chunk m={m} recorded {} dispatches (ring {PARAM_SLOTS})", r.slot);
            }
            crate::profile::note_dispatches(r.slot);
            self.last_dispatches.store(r.slot, std::sync::atomic::Ordering::Relaxed);
            r.pass = None;
            (r.enc.take().context("decode encoder lost")?, r.timer.take())
        };
        drop(rec);
        let prof_buf = gpu_timer.as_ref().and_then(|t| t.resolve(device, &mut enc));

        let logits_floats = if sample_req.is_some() { 0 } else { logits_rows * d.vocab };
        let conv_total_floats = self.conv_total_floats;
        if logits_floats > 0 {
            enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (logits_floats * 4) as u64);
        }
        if kv_total_floats > 0 {
            if dory_cfg_on || self.fused.no_fuse {
                enc.copy_buffer_to_buffer(&s.kv_out, 0, &s.staging_kv, 0, (kv_total_floats * 4) as u64);
            } else {
                // The fused QKV epilogue wrote the new rows straight into the KV cache: mirror them to the host.
                for (il, &dd) in gs.kv_eff.iter().enumerate() {
                    if dd == 0 {
                        continue;
                    }
                    let bytes = (m * dd * 4) as u64;
                    let off = (m * self.kv_prefix[il] * 4) as u64;
                    enc.copy_buffer_to_buffer(&gs.k[il], (pos * dd * 4) as u64, &s.staging_kv, off, bytes);
                    enc.copy_buffer_to_buffer(&gs.v[il], (pos * dd * 4) as u64, &s.staging_kv, off + bytes, bytes);
                }
            }
        }
        if conv_total_floats > 0 {
            let mut coff = 0u64;
            for (il, &cd) in self.conv_dims.iter().enumerate() {
                if cd == 0 {
                    continue;
                }
                if let Some(buf) = &gs.conv[il] {
                    let bytes = (cd * 4) as u64;
                    enc.copy_buffer_to_buffer(buf, 0, &s.conv_out, coff, bytes);
                    coff += bytes;
                }
            }
            enc.copy_buffer_to_buffer(&s.conv_out, 0, &s.staging_conv, 0, (conv_total_floats * 4) as u64);
        }
        if tap_floats > 0 {
            enc.copy_buffer_to_buffer(&s.tap_out, 0, &s.staging_tap, 0, (tap_floats * 4) as u64);
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            sampler.copy_out(&mut enc);
        }
        if let (true, Some(t)) = (use_tier, self.tier.as_ref()) {
            enc.copy_buffer_to_buffer(&t.log, 0, &t.log_staging, 0, (t.n_tiered * t.log_stride * 4) as u64);
        }
        crate::profile::submit(queue, enc.finish());

        let (tx, rx) = std::sync::mpsc::channel();
        let mut pending = 0usize;
        if logits_floats > 0 {
            let tx = tx.clone();
            s.staging_logits.slice(..(logits_floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(("logits", res));
            });
            pending += 1;
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            let tx = tx.clone();
            sampler.map_async(move |res| {
                let _ = tx.send(("sample", res));
            });
            pending += 1;
        }
        if kv_total_floats > 0 {
            let tx = tx.clone();
            s.staging_kv.slice(..(kv_total_floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(("kv", res));
            });
            pending += 1;
        }
        if conv_total_floats > 0 {
            let tx = tx.clone();
            s.staging_conv.slice(..(conv_total_floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(("conv", res));
            });
            pending += 1;
        }
        if tap_floats > 0 {
            let tx = tx.clone();
            s.staging_tap.slice(..(tap_floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(("tap", res));
            });
            pending += 1;
        }
        if let (true, Some(t)) = (use_tier, self.tier.as_ref()) {
            let tx = tx.clone();
            t.log_staging.slice(..(t.n_tiered * t.log_stride * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(("tier log", res));
            });
            pending += 1;
        }
        crate::profile::wait(device);
        let _book2 = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        for _ in 0..pending {
            let (name, res) = rx.recv().context("wgpu map channel closed")?;
            res.with_context(|| format!("mapping {name} readback"))?;
        }
        if let (Some(t), Some(buf)) = (gpu_timer.take(), prof_buf) {
            t.collect(device, &buf);
        }
        let t_f = std::time::Instant::now();
        if use_tier {
            self.tier_finish(accel);
        }
        let ms_tier = t_f.elapsed().as_secs_f64() * 1e3;
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            self.sample_out = Some(sampler.finish_read());
        }
        let logits_vec = if logits_floats > 0 {
            let raw: Vec<f32> =
                bytemuck::cast_slice(&s.staging_logits.slice(..(logits_floats * 4) as u64).get_mapped_range()).to_vec();
            s.staging_logits.unmap();
            raw.chunks_exact(d.vocab).map(|c| c.to_vec()).collect()
        } else {
            vec![]
        };
        let kv_rows = if kv_total_floats > 0 {
            let v: Vec<f32> =
                bytemuck::cast_slice(&s.staging_kv.slice(..(kv_total_floats * 4) as u64).get_mapped_range()).to_vec();
            s.staging_kv.unmap();
            v
        } else {
            vec![]
        };
        let conv_rows = if conv_total_floats > 0 {
            let v: Vec<f32> =
                bytemuck::cast_slice(&s.staging_conv.slice(..(conv_total_floats * 4) as u64).get_mapped_range())
                    .to_vec();
            s.staging_conv.unmap();
            v
        } else {
            vec![]
        };
        let t_d = std::time::Instant::now();
        if kv_total_floats > 0 || conv_total_floats > 0 {
            inner.decode_finish_batch(seq, pos, m, &kv_rows, &conv_rows);
        }
        if crate::profile::enabled() && m == 1 {
            eprintln!(
                "tllm-profile-bk begin={ms_begin:.2}ms tier_finish={ms_tier:.2}ms finish_batch={:.2}ms",
                t_d.elapsed().as_secs_f64() * 1e3
            );
        }
        if let Some(dn) = self.seqs.get_mut(&seq).and_then(|g| g.dn.as_mut()) {
            dn.hist.truncate(pos);
            dn.hist.extend_from_slice(tokens);
            dn.len = pos + m;
            dn.ck = ck_on.then_some((pos, m + 1));
        }
        let tap_vec = if tap_floats > 0 {
            let raw: Vec<f32> =
                bytemuck::cast_slice(&s.staging_tap.slice(..(tap_floats * 4) as u64).get_mapped_range()).to_vec();
            s.staging_tap.unmap();
            Some(raw)
        } else {
            None
        };
        self.seqs.get_mut(&seq).unwrap().len = pos + m;
        if let Some(ring) = &accel.stream {
            ring.note_step(t_chunk.elapsed().as_nanos() as u64);
        }
        Ok((logits_vec, tap_vec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_kernels_parse_and_validate_with_naga() {
        for (name, src) in [
            ("ATTN_DECODE_WGSL", ATTN_DECODE_WGSL),
            ("SHORTCONV_WGSL", SHORTCONV_WGSL),
            ("COPY_WGSL", COPY_WGSL),
            ("ADD_WGSL", ADD_WGSL),
            ("SIGMOID_MUL_WGSL", SIGMOID_MUL_WGSL),
            ("SCALE_SOFTCAP_WGSL", SCALE_SOFTCAP_WGSL),
            ("DN_CONV_WGSL", DN_CONV_WGSL),
            ("DN_L2NORM_WGSL", DN_L2NORM_WGSL),
            ("DN_STEP_WGSL", DN_STEP_WGSL),
            ("DN_GATED_NORM_WGSL", DN_GATED_NORM_WGSL),
            ("SPLIT_QGATE_WGSL", SPLIT_QGATE_WGSL),
            ("SHARED_GATE_ADD_WGSL", SHARED_GATE_ADD_WGSL),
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
}
