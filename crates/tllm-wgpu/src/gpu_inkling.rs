//! GPU-resident single-command-buffer forward pass for Inkling-2 / Inkling-2-Mini
//! (`inkling2` / `inkling2_loop` GGUF architectures).
//!
//! One decode token, one prefill chunk (up to a memory-bounded number of tokens) or a whole
//! speculative-verify batch is recorded into **one** command buffer and submitted once:
//!
//! - token embedding RMSNorm, depth-attention mixes over the block history (`ink_mix`),
//! - looped-core control gates (`ink_ctrl_cat` + low-rank matmuls + `ink_ctrl_apply_rms`),
//! - Q/K/V/R/sink/gate projections (the engine's packed-quant matvec / tiled GEMM kernels),
//! - causal short convolutions with per-slot rolling history and dynamic per-head taps (`ink_conv`),
//! - L2 clip / RMS head norms (`ink_headnorm`), KV append,
//! - relative-position-bias + sink attention fused with the sigmoid output gate (`ink_attn`),
//! - sigmoid top-k routing, grouped `mul_mat_id` on the fused gate_up bank, SiTU-GLU, down,
//!   weighted combine (the shared MoE kernels), FFN post-conv, residuals,
//! - output depth mix, output norm, LM head (chunked weights supported) and logit scale / softcap.
//!
//! Only the logits and the new K/V rows plus the final conv histories are read back. The host
//! [`CpuGgufBackend`] cache stays authoritative (same structures the CPU path uses), so
//! `truncate_seq`, speculative rollback and CPU fallback keep working: after `truncate_seq` the GPU
//! mirror is marked dirty and re-seeded from the host KV rows / conv snapshot on the next step.
//!
//! Rolling conv state cannot be wound back on the GPU, so a verify batch (`all_logits`, `m > 1`)
//! records `m` single-token graphs back to back in one submission and copies the conv state after
//! every token into a staging buffer; the host then stores one rollback snapshot per position
//! (identical to what the CPU path now records), so `truncate_seq` into the middle of a verified
//! draft is exact.

use crate::expert_arena::{
    arena_ahead_copy, arena_ahead_plan, arena_route, arena_wave_load, pred_cands, read_seg, Ahead, PredTarget,
    PRED_ROWS,
};
use crate::expert_predict::MAX_LEAD;
use crate::tile_gemm::TileRec;
use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;
use tllm_gguf::GgmlType;

use crate::backend::{GpuExpertBank, WgpuAccel};
use crate::cpu::{CpuGgufBackend, InkDesc, InkWRef};
use crate::gpu_decode::{
    check_kquant_align, f32_buf, scratch_buf, staging_buf, CopyParams, Pipes, Rec, ScaleParams, PARAM_SLOT, PARAM_SLOTS,
};
use crate::gpu_sample::{GpuSampler, SampleReq};
use crate::moe_shaders::{MoeCombineParams, MoePackJobsParams, MoeRouteParams, MulMatIdParams};
use crate::shaders::{tiled_workgroups, ElemParams, MatvecParams, RmsNormParams, SituParams, GEMM_BM};
use crate::wview::{AsWeight, WeightView};

/// Maximum number of states (`blocks + 1`) the depth-mix kernel keeps in workgroup memory.
const MAX_MIX_STATES: usize = 128;
/// Maximum relative-bias vector length / head dim supported by the attention kernel.
const MAX_REL: usize = 128;
const MAX_HEAD_DIM: usize = 256;
/// Memory budget for the block / bank arenas (they scale with the prefill chunk length).
const ARENA_BUDGET_BYTES: u64 = 96 << 20;
/// Upper bound on tokens recorded into one verify submission.
/// Most KV splits of the decode attention.
const ATTN_MAX_SPLITS: usize = 32;

/// Keys per GQA attention workgroup (`TLLM_WGPU_INK_ATTN_CHUNK`, multiple of 32).
fn attn_gqa_chunk() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TLLM_WGPU_INK_ATTN_CHUNK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64usize).max(32)
            / 32
            * 32
    })
}
/// Layers recorded between intermediate submits of a decode graph (`TLLM_WGPU_INK_SUBMIT_EVERY`, 0 = one submit).
fn submit_every() -> usize {
    static E: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("TLLM_WGPU_INK_SUBMIT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

/// Shortest attended range that is worth splitting (`TLLM_WGPU_INK_ATTN_SPLIT_MIN` overrides; tests force `1`).
fn attn_split_min_len() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TLLM_WGPU_INK_ATTN_SPLIT_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(129)
    })
}
const MAX_WAVE_TOKENS: usize = 16;

fn rms_sg_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("TLLM_WGPU_INK_NO_RMS_SG").is_none())
}

/// Opt-in (`TLLM_WGPU_INK_HEADNORM4=1`): measured neutral-to-slower on the A5000.
fn headnorm4_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("TLLM_WGPU_INK_HEADNORM4").is_some_and(|v| v != "0"))
}

/// Opt-in (`TLLM_WGPU_INK_ATTN_GQA=1`): on the A5000 at 512-640 context it measured slower than the per-head split
/// kernel (51 vs 48 tok/s), see the commit notes.
fn attn_gqa_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("TLLM_WGPU_INK_ATTN_GQA").is_some_and(|v| v != "0"))
}

/// Split multi-workgroup decode depth mix (`TLLM_WGPU_INK_NO_MIX_SPLIT` disables it).
fn mix_split_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("TLLM_WGPU_INK_NO_MIX_SPLIT").is_none())
}

/// Depth-attention residual mix (`inkling2.cpp::mix`): RMS-normalizes every state (block history
/// `[n_blocks][..][h]` plus `cur`), scores it against `nq <= 4` learned queries, softmaxes over the
/// states with `1/sqrt(h)` and writes the `nq` convex combinations of the normalized states.
/// One workgroup per output row; reads input row `row0 + r`.
pub const INK_MIX_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    h: u32,
    n_blocks: u32,
    nq: u32,
    blk_stride: u32,
    row0: u32,
    inv_sqrt_h: f32,
    eps: f32,
    norm: u32,
    neps: f32,
    _a: u32,
    _b: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> blocks: array<f32>;
@group(0) @binding(2) var<storage, read> cur: array<f32>;
@group(0) @binding(3) var<storage, read> query: array<f32>;
@group(0) @binding(4) var<storage, read> norm_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> out0: array<f32>;
@group(0) @binding(6) var<storage, read_write> out1: array<f32>;
@group(0) @binding(7) var<storage, read_write> out2: array<f32>;
@group(0) @binding(8) var<storage, read_write> out3: array<f32>;

var<workgroup> red: array<f32, 1280>;
var<workgroup> sc: array<f32, 512>;
var<workgroup> invs: array<f32, 128>;

fn load_state(s: u32, row: u32, d: u32) -> f32 {
    if (s < p.n_blocks) {
        return blocks[s * p.blk_stride + row * p.h + d];
    }
    return cur[row * p.h + d];
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg.x;
    let tid = lid.x;
    let row = p.row0 + r;
    let h = p.h;
    let ns = p.n_blocks + 1u;
    let nq = p.nq;

    // Eight 32-lane groups score eight states at a time (each reduction runs within its group), so the
    // barrier chain is ceil(ns / 8) * 5 instead of ns * 8.
    let grp = tid / 32u;
    let lane = tid % 32u;
    for (var it: u32 = 0u; it < ns; it = it + 8u) {
        let s = it + grp;
        var ss: f32 = 0.0;
        var a0: f32 = 0.0;
        var a1: f32 = 0.0;
        var a2: f32 = 0.0;
        var a3: f32 = 0.0;
        if (s < ns) {
            // Four independent loads in flight per lane (the loop is latency bound, not bandwidth bound).
            for (var d0: u32 = lane; d0 < h; d0 = d0 + 128u) {
                var xv: array<f32, 4>;
                for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                    let d = d0 + u * 32u;
                    xv[u] = select(0.0, load_state(s, row, min(d, h - 1u)), d < h);
                }
                for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                    let d = min(d0 + u * 32u, h - 1u);
                    let x = xv[u];
                    ss = ss + x * x;
                    a0 = a0 + x * query[d];
                    if (nq > 1u) { a1 = a1 + x * query[h + d]; }
                    if (nq > 2u) { a2 = a2 + x * query[2u * h + d]; }
                    if (nq > 3u) { a3 = a3 + x * query[3u * h + d]; }
                }
            }
        }
        red[tid] = ss;
        red[256u + tid] = a0;
        red[512u + tid] = a1;
        red[768u + tid] = a2;
        red[1024u + tid] = a3;
        workgroupBarrier();
        var st: u32 = 16u;
        loop {
            if (st == 0u) { break; }
            if (lane < st) {
                for (var j: u32 = 0u; j < 5u; j = j + 1u) {
                    red[j * 256u + tid] = red[j * 256u + tid] + red[j * 256u + tid + st];
                }
            }
            workgroupBarrier();
            st = st >> 1u;
        }
        if (lane == 0u && s < ns) {
            let iv = inverseSqrt(red[grp * 32u] / f32(h) + p.eps);
            invs[s] = iv;
            sc[s] = red[256u + grp * 32u] * iv * p.inv_sqrt_h;
            sc[128u + s] = red[512u + grp * 32u] * iv * p.inv_sqrt_h;
            sc[256u + s] = red[768u + grp * 32u] * iv * p.inv_sqrt_h;
            sc[384u + s] = red[1024u + grp * 32u] * iv * p.inv_sqrt_h;
        }
        workgroupBarrier();
    }

    if (tid < nq) {
        let b = tid * 128u;
        var mx: f32 = -3.0e38;
        for (var s: u32 = 0u; s < ns; s = s + 1u) {
            mx = max(mx, sc[b + s]);
        }
        var sum: f32 = 0.0;
        for (var s: u32 = 0u; s < ns; s = s + 1u) {
            let e = exp(sc[b + s] - mx);
            sc[b + s] = e;
            sum = sum + e;
        }
        let inv = 1.0 / max(sum, 1.0e-12);
        for (var s: u32 = 0u; s < ns; s = s + 1u) {
            sc[b + s] = sc[b + s] * inv;
        }
    }
    workgroupBarrier();

    var n0: f32 = 0.0;
    var n1: f32 = 0.0;
    var n2: f32 = 0.0;
    for (var d: u32 = tid; d < h; d = d + 256u) {
        var o0: f32 = 0.0;
        var o1: f32 = 0.0;
        var o2: f32 = 0.0;
        var o3: f32 = 0.0;
        for (var s0: u32 = 0u; s0 < ns; s0 = s0 + 8u) {
            var xv: array<f32, 8>;
            for (var u: u32 = 0u; u < 8u; u = u + 1u) {
                let s = min(s0 + u, ns - 1u);
                xv[u] = select(0.0, load_state(s, row, d) * invs[s], s0 + u < ns);
            }
            for (var u: u32 = 0u; u < 8u; u = u + 1u) {
                let s = min(s0 + u, ns - 1u);
                let x = xv[u];
                o0 = o0 + sc[s] * x;
                if (nq > 1u) { o1 = o1 + sc[128u + s] * x; }
                if (nq > 2u) { o2 = o2 + sc[256u + s] * x; }
                if (nq > 3u) { o3 = o3 + sc[384u + s] * x; }
            }
        }
        out0[r * h + d] = o0;
        if (nq > 1u) { out1[r * h + d] = o1; }
        if (nq > 2u) { out2[r * h + d] = o2; }
        if (nq > 3u) { out3[r * h + d] = o3; }
        n0 = n0 + o0 * o0;
        n1 = n1 + o1 * o1;
        n2 = n2 + o2 * o2;
    }
    if (p.norm != 0u) {
        // Fused RMSNorm of outputs 0..2 with `norm_w[q * h + d]` (each thread rescales the elements it wrote).
        red[tid] = n0;
        red[256u + tid] = n1;
        red[512u + tid] = n2;
        workgroupBarrier();
        var st: u32 = 128u;
        loop {
            if (st == 0u) { break; }
            if (tid < st) {
                for (var j: u32 = 0u; j < 3u; j = j + 1u) {
                    red[j * 256u + tid] = red[j * 256u + tid] + red[j * 256u + tid + st];
                }
            }
            workgroupBarrier();
            st = st >> 1u;
        }
        let i0 = inverseSqrt(red[0] / f32(h) + p.neps);
        let i1 = inverseSqrt(red[256] / f32(h) + p.neps);
        let i2 = inverseSqrt(red[512] / f32(h) + p.neps);
        for (var d: u32 = tid; d < h; d = d + 256u) {
            out0[r * h + d] = out0[r * h + d] * i0 * norm_w[d];
            if (nq > 1u) { out1[r * h + d] = out1[r * h + d] * i1 * norm_w[h + d]; }
            if (nq > 2u) { out2[r * h + d] = out2[r * h + d] * i2 * norm_w[2u * h + d]; }
        }
    }
}
"#;

/// Decode (`m == 1`) depth mix, three small multi-workgroup kernels instead of one 256-thread workgroup walking
/// every state in sequence (that single workgroup left 63 of the A5000's 64 SMs idle and was latency bound at
/// ~33 us per call).
///
/// 1. [`INK_MIX_SCORE_BODY_WGSL`]: one workgroup per state; `sum x^2` and `x . query[k]` into `sp[s * 8 ..]`.
/// 2. [`INK_MIX_OUT_BODY_WGSL`]: one 64-thread workgroup per 64 elements; every workgroup redoes the (tiny) softmax
///    over the states from the scores, then writes its slice of the `nq` convex combinations plus, when the output
///    RMSNorm is fused, the slice's partial `sum o^2` into `sp[MIX_PART_OFF + wg * 4 ..]`.
/// 3. [`INK_MIX_NORM_BODY_WGSL`]: sums the partials and applies the RMSNorm weights (only when `norm != 0`).
pub const INK_MIX_PARAMS_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    h: u32,
    n_blocks: u32,
    nq: u32,
    blk_stride: u32,
    row0: u32,
    inv_sqrt_h: f32,
    eps: f32,
    norm: u32,
    neps: f32,
    _a: u32,
    _b: u32,
};
"#;

/// Offset (floats) of the per-workgroup `sum o^2` partials in the mix score/partial buffer.
pub const MIX_PART_OFF: usize = 1024;

pub const INK_MIX_SCORE_BODY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> blocks: array<f32>;
@group(0) @binding(2) var<storage, read> cur: array<f32>;
@group(0) @binding(3) var<storage, read> query: array<f32>;
@group(0) @binding(4) var<storage, read_write> sp: array<f32>;

var<workgroup> red: array<f32, 1280>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let s = wg.x;
    let tid = lid.x;
    let h = p.h;
    let nq = p.nq;
    var ss: f32 = 0.0;
    var a0: f32 = 0.0;
    var a1: f32 = 0.0;
    var a2: f32 = 0.0;
    var a3: f32 = 0.0;
    let use_blk = s < p.n_blocks;
    let base = p.row0 * h;
    for (var d0: u32 = tid; d0 < h; d0 = d0 + 1024u) {
        var xv: array<f32, 4>;
        for (var u: u32 = 0u; u < 4u; u = u + 1u) {
            let d = d0 + u * 256u;
            let dd = min(d, h - 1u);
            let v = select(cur[base + dd], blocks[s * p.blk_stride + base + dd], use_blk);
            xv[u] = select(0.0, v, d < h);
        }
        for (var u: u32 = 0u; u < 4u; u = u + 1u) {
            let d = min(d0 + u * 256u, h - 1u);
            let x = xv[u];
            ss = ss + x * x;
            a0 = a0 + x * query[d];
            if (nq > 1u) { a1 = a1 + x * query[h + d]; }
            if (nq > 2u) { a2 = a2 + x * query[2u * h + d]; }
            if (nq > 3u) { a3 = a3 + x * query[3u * h + d]; }
        }
    }
    red[tid] = ss;
    red[256u + tid] = a0;
    red[512u + tid] = a1;
    red[768u + tid] = a2;
    red[1024u + tid] = a3;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st) {
            for (var j: u32 = 0u; j < 5u; j = j + 1u) {
                red[j * 256u + tid] = red[j * 256u + tid] + red[j * 256u + tid + st];
            }
        }
        workgroupBarrier();
    }
    if (tid < 5u) {
        sp[s * 8u + tid] = red[tid * 256u];
    }
}
"#;

pub const INK_MIX_OUT_BODY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> blocks: array<f32>;
@group(0) @binding(2) var<storage, read> cur: array<f32>;
@group(0) @binding(3) var<storage, read_write> sp: array<f32>;
@group(0) @binding(4) var<storage, read_write> out0: array<f32>;
@group(0) @binding(5) var<storage, read_write> out1: array<f32>;
@group(0) @binding(6) var<storage, read_write> out2: array<f32>;
@group(0) @binding(7) var<storage, read_write> out3: array<f32>;

var<workgroup> wsc: array<f32, 512>;
var<workgroup> winv: array<f32, 128>;
var<workgroup> pr: array<f32, 192>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let h = p.h;
    let ns = p.n_blocks + 1u;
    let nq = p.nq;
    for (var s: u32 = tid; s < ns; s = s + 64u) {
        let iv = inverseSqrt(sp[s * 8u] / f32(h) + p.eps);
        winv[s] = iv;
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            wsc[k * 128u + s] = sp[s * 8u + 1u + k] * iv * p.inv_sqrt_h;
        }
    }
    workgroupBarrier();
    if (tid < nq) {
        let b = tid * 128u;
        var mx: f32 = -3.0e38;
        for (var s: u32 = 0u; s < ns; s = s + 1u) {
            mx = max(mx, wsc[b + s]);
        }
        var sum: f32 = 0.0;
        for (var s: u32 = 0u; s < ns; s = s + 1u) {
            let e = exp(wsc[b + s] - mx);
            wsc[b + s] = e;
            sum = sum + e;
        }
        let inv = 1.0 / max(sum, 1.0e-12);
        for (var s: u32 = 0u; s < ns; s = s + 1u) {
            wsc[b + s] = wsc[b + s] * inv * winv[s];
        }
    }
    workgroupBarrier();
    let d = wg.x * 64u + tid;
    var o0: f32 = 0.0;
    var o1: f32 = 0.0;
    var o2: f32 = 0.0;
    var o3: f32 = 0.0;
    let base = p.row0 * h;
    let dd = min(d, h - 1u);
    for (var s0: u32 = 0u; s0 < ns; s0 = s0 + 8u) {
        var xv: array<f32, 8>;
        for (var u: u32 = 0u; u < 8u; u = u + 1u) {
            let s = min(s0 + u, ns - 1u);
            let v = select(cur[base + dd], blocks[s * p.blk_stride + base + dd], s < p.n_blocks);
            xv[u] = select(0.0, v, s0 + u < ns);
        }
        for (var u: u32 = 0u; u < 8u; u = u + 1u) {
            let s = min(s0 + u, ns - 1u);
            let x = xv[u];
            o0 = o0 + wsc[s] * x;
            if (nq > 1u) { o1 = o1 + wsc[128u + s] * x; }
            if (nq > 2u) { o2 = o2 + wsc[256u + s] * x; }
            if (nq > 3u) { o3 = o3 + wsc[384u + s] * x; }
        }
    }
    let ok = d < h;
    if (ok) {
        out0[d] = o0;
        if (nq > 1u) { out1[d] = o1; }
        if (nq > 2u) { out2[d] = o2; }
        if (nq > 3u) { out3[d] = o3; }
    }
    if (p.norm != 0u) {
        pr[tid] = select(0.0, o0 * o0, ok);
        pr[64u + tid] = select(0.0, o1 * o1, ok);
        pr[128u + tid] = select(0.0, o2 * o2, ok);
        workgroupBarrier();
        for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
            if (tid < st) {
                for (var j: u32 = 0u; j < 3u; j = j + 1u) {
                    pr[j * 64u + tid] = pr[j * 64u + tid] + pr[j * 64u + tid + st];
                }
            }
            workgroupBarrier();
        }
        if (tid < 3u) {
            sp[1024u + wg.x * 4u + tid] = pr[tid * 64u];
        }
    }
}
"#;

pub const INK_MIX_NORM_BODY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> sp: array<f32>;
@group(0) @binding(2) var<storage, read> norm_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out0: array<f32>;
@group(0) @binding(4) var<storage, read_write> out1: array<f32>;
@group(0) @binding(5) var<storage, read_write> out2: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = p.h;
    let d = wg.x * 64u + lid.x;
    if (d >= h) {
        return;
    }
    let nch = (h + 63u) / 64u;
    var t0: f32 = 0.0;
    var t1: f32 = 0.0;
    var t2: f32 = 0.0;
    for (var c: u32 = 0u; c < nch; c = c + 1u) {
        t0 = t0 + sp[1024u + c * 4u];
        t1 = t1 + sp[1024u + c * 4u + 1u];
        t2 = t2 + sp[1024u + c * 4u + 2u];
    }
    out0[d] = out0[d] * inverseSqrt(t0 / f32(h) + p.neps) * norm_w[d];
    if (p.nq > 1u) { out1[d] = out1[d] * inverseSqrt(t1 / f32(h) + p.neps) * norm_w[h + d]; }
    if (p.nq > 2u) { out2[d] = out2[d] * inverseSqrt(t2 / f32(h) + p.neps) * norm_w[2u * h + d]; }
}
"#;

fn mix_split_wgsl(body: &str) -> String {
    format!("{INK_MIX_PARAMS_WGSL}{body}")
}

/// Causal short convolution with residual (`inkling2.cpp::convolve`) over a rolling history.
/// History layout `[c * (n_conv - 1) + lag_oldest_first]` starting at `hist_off`. Mode 0 computes
/// `out = (cur + sum_k w[c,k] x[t+k] + dyn taps) * scale` (all `(t, c)` in parallel, history
/// read-only); mode 1 then shifts the history forward by `m` tokens.
pub const INK_CONV_WGSL: &str = r#"
struct Params {
    m: u32,
    n_ch: u32,
    n_conv: u32,
    n_heads: u32,
    hist_off: u32,
    mode: u32,
    wg_x: u32,
    scale: f32,
    accum: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cur: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> dynt: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

fn get_x(c: u32, j: u32) -> f32 {
    let past = p.n_conv - 1u;
    if (j < past) {
        return state[p.hist_off + c * past + j];
    }
    return cur[(j - past) * p.n_ch + c];
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    let past = p.n_conv - 1u;
    if (p.mode == 2u) {
        // Fused single-token step (`m == 1`): every channel owns its own history, so the output and the
        // history shift of channel `idx` are computed by the same thread (one dispatch instead of two).
        if (idx >= p.n_ch) {
            return;
        }
        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k < p.n_conv; k = k + 1u) {
            acc = acc + w[idx * p.n_conv + k] * get_x(idx, k);
        }
        if (p.n_heads > 0u) {
            let head = idx / (p.n_ch / p.n_heads);
            let db = head * p.n_conv;
            for (var lag: u32 = 0u; lag < p.n_conv; lag = lag + 1u) {
                acc = acc + dynt[db + lag] * get_x(idx, p.n_conv - 1u - lag);
            }
        }
        let r = (cur[idx] + acc) * p.scale;
        if (p.accum != 0u) {
            out[idx] = out[idx] + r;
        } else {
            out[idx] = r;
        }
        for (var i: u32 = 0u; i < past; i = i + 1u) {
            state[p.hist_off + idx * past + i] = get_x(idx, 1u + i);
        }
        return;
    }
    if (p.mode == 0u) {
        if (idx >= p.m * p.n_ch) {
            return;
        }
        let t = idx / p.n_ch;
        let c = idx % p.n_ch;
        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k < p.n_conv; k = k + 1u) {
            acc = acc + w[c * p.n_conv + k] * get_x(c, t + k);
        }
        if (p.n_heads > 0u) {
            let head = c / (p.n_ch / p.n_heads);
            let db = (t * p.n_heads + head) * p.n_conv;
            for (var lag: u32 = 0u; lag < p.n_conv; lag = lag + 1u) {
                acc = acc + dynt[db + lag] * get_x(c, t + p.n_conv - 1u - lag);
            }
        }
        let r = (cur[idx] + acc) * p.scale;
        if (p.accum != 0u) {
            out[idx] = out[idx] + r;
        } else {
            out[idx] = r;
        }
    } else {
        if (idx >= p.n_ch) {
            return;
        }
        for (var i: u32 = 0u; i < past; i = i + 1u) {
            let v = get_x(idx, p.m + i);
            state[p.hist_off + idx * past + i] = v;
        }
    }
}
"#;

/// Per-head row norms. Mode 0: optional per-element `scale`, then L2 clip to `thr`. Mode 1: plain
/// RMSNorm (`eps`). Optional multiplication by the per-token `tau`. Writes `out[out_off + ..]`.
pub const INK_HEADNORM_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    vec_dim: u32,
    heads: u32,
    has_scale: u32,
    use_tau: u32,
    tau_off: u32,
    out_off: u32,
    mode: u32,
    thr: f32,
    eps: f32,
    wg_x: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> scale: array<f32>;
@group(0) @binding(3) var<storage, read> tau: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> sm: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * p.wg_x + wg.x;
    if (row >= p.n_rows) {
        return;
    }
    let tid = lid.x;
    let vd = p.vec_dim;
    let hh = row % p.heads;
    let tok = row / p.heads;
    var ss: f32 = 0.0;
    for (var d: u32 = tid; d < vd; d = d + 64u) {
        var x = inp[row * vd + d];
        if (p.has_scale != 0u) {
            x = x * scale[hh * vd + d];
        }
        ss = ss + x * x;
    }
    sm[tid] = ss;
    workgroupBarrier();
    var st: u32 = 32u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sm[tid] = sm[tid] + sm[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let tot = sm[0];
    var f: f32 = 1.0;
    if (p.mode == 0u) {
        let nrm = sqrt(tot);
        if (nrm > p.thr) {
            f = p.thr / nrm;
        }
    } else {
        f = inverseSqrt(tot / f32(vd) + p.eps);
    }
    if (p.use_tau != 0u) {
        f = f * tau[p.tau_off + tok];
    }
    for (var d: u32 = tid; d < vd; d = d + 64u) {
        var x = inp[row * vd + d];
        if (p.has_scale != 0u) {
            x = x * scale[hh * vd + d];
        }
        out[p.out_off + row * vd + d] = x * f;
    }
}
"#;

/// Relative-position-bias attention with a per-query sink logit and the sigmoid output gate fused in.
/// `score = q.k * scale + r . rel_bias[dist] - sink` (bias only for `dist < n_extent`), an extra
/// logit 0 enters the softmax (initial `m = 0`, `l = 1`). One workgroup per `(token, q head)`;
/// online softmax over blocks of 128 cached positions.
pub const INK_ATTN_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_rel: u32,
    start_pos: u32,
    window: u32,
    use_window: u32,
    n_extent: u32,
    scale: f32,
    chunk: u32,
    nsplit: u32,
    _c: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> rr: array<f32>;
@group(0) @binding(3) var<storage, read> sinks: array<f32>;
@group(0) @binding(4) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vc: array<f32>;
@group(0) @binding(6) var<storage, read> relb: array<f32>;
@group(0) @binding(7) var<storage, read> gate: array<f32>;
@group(0) @binding(8) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<f32, 256>;
var<workgroup> rs: array<f32, 128>;
var<workgroup> sc: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = wg.x;
    let ti = idx / p.n_qh;
    let qh = idx % p.n_qh;
    let tid = lid.x;
    let hd = p.hd;
    let abs_pos = p.start_pos + ti;
    let k_end = abs_pos + 1u;
    var k_start: u32 = 0u;
    if (p.use_window != 0u) {
        let back = p.window - min(p.window, 1u);
        k_start = abs_pos - min(abs_pos, back);
    }
    let group = max(p.n_qh / p.n_kvh, 1u);
    let kvh = min(qh / group, p.n_kvh - 1u);
    let kvd = p.n_kvh * hd;
    let qbase = (ti * p.n_qh + qh) * hd;
    let rbase = (ti * p.n_qh + qh) * p.n_rel;
    let sink = sinks[ti * p.n_qh + qh];

    for (var d: u32 = tid; d < hd; d = d + 128u) {
        qs[d] = q[qbase + d];
    }
    for (var j: u32 = tid; j < p.n_rel; j = j + 128u) {
        rs[j] = rr[rbase + j];
    }
    workgroupBarrier();

    var m: f32 = 0.0;
    var l: f32 = 1.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var start: u32 = k_start;
    loop {
        if (start >= k_end) {
            break;
        }
        let n = min(128u, k_end - start);
        var s: f32 = -3.0e38;
        if (tid < n) {
            let kp = start + tid;
            let base = kp * kvd + kvh * hd;
            var dot_acc: f32 = 0.0;
            if ((hd & 15u) == 0u && (base & 3u) == 0u) {
                // 128-bit loads, four in flight per thread.
                let b4 = base >> 2u;
                for (var d4: u32 = 0u; d4 < (hd >> 2u); d4 = d4 + 4u) {
                    let k0 = kc[b4 + d4];
                    let k1 = kc[b4 + d4 + 1u];
                    let k2 = kc[b4 + d4 + 2u];
                    let k3 = kc[b4 + d4 + 3u];
                    let d = d4 * 4u;
                    dot_acc = dot_acc + dot(vec4<f32>(qs[d], qs[d + 1u], qs[d + 2u], qs[d + 3u]), k0)
                        + dot(vec4<f32>(qs[d + 4u], qs[d + 5u], qs[d + 6u], qs[d + 7u]), k1)
                        + dot(vec4<f32>(qs[d + 8u], qs[d + 9u], qs[d + 10u], qs[d + 11u]), k2)
                        + dot(vec4<f32>(qs[d + 12u], qs[d + 13u], qs[d + 14u], qs[d + 15u]), k3);
                }
            } else {
                for (var d: u32 = 0u; d < hd; d = d + 1u) {
                    dot_acc = dot_acc + qs[d] * kc[(base + d) >> 2u][(base + d) & 3u];
                }
            }
            let dist = abs_pos - kp;
            var rb: f32 = 0.0;
            if (dist < p.n_extent) {
                let rb0 = dist * p.n_rel;
                for (var j: u32 = 0u; j < p.n_rel; j = j + 1u) {
                    rb = rb + relb[rb0 + j] * rs[j];
                }
            }
            s = dot_acc * p.scale + rb - sink;
        }
        sc[tid] = s;
        workgroupBarrier();

        var bm: f32 = m;
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            bm = max(bm, sc[j]);
        }
        let corr = exp(m - bm);
        workgroupBarrier();
        if (tid < n) {
            sc[tid] = exp(sc[tid] - bm);
        }
        workgroupBarrier();
        l = l * corr;
        acc0 = acc0 * corr;
        acc1 = acc1 * corr;
        let t0 = min(tid, hd - 1u);
        let t1 = min(tid + 128u, hd - 1u);
        for (var j0: u32 = 0u; j0 < n; j0 = j0 + 4u) {
            // Four independent V loads in flight; `exp` was evaluated once per key above.
            var pr: array<f32, 4>;
            var va: array<f32, 4>;
            var vbv: array<f32, 4>;
            for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                let j = min(j0 + u, n - 1u);
                let vb = (start + j) * kvd + kvh * hd;
                pr[u] = select(0.0, sc[j], j0 + u < n);
                va[u] = vc[vb + t0];
                vbv[u] = vc[vb + t1];
            }
            for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                l = l + pr[u];
                acc0 = acc0 + pr[u] * va[u];
                acc1 = acc1 + pr[u] * vbv[u];
            }
        }
        m = bm;
        workgroupBarrier();
        start = start + 128u;
    }

    let inv = 1.0 / max(l, 1.0e-30);
    if (tid < hd) {
        let g = clamp(gate[qbase + tid], -30.0, 30.0);
        out[qbase + tid] = acc0 * inv / (1.0 + exp(-g));
    }
    if (tid + 128u < hd) {
        let g = clamp(gate[qbase + tid + 128u], -30.0, 30.0);
        out[qbase + tid + 128u] = acc1 * inv / (1.0 + exp(-g));
    }
}
"#;

/// Split-KV decode attention (`m == 1`, flash-decoding style): grid `(q head, split)`; each workgroup runs the
/// online softmax over its slice of the cached positions and writes `(m, l, acc[hd])` partials, so a long
/// context spreads over many workgroups instead of one per head. Same score as [`INK_ATTN_WGSL`].
pub const INK_ATTN_SPLIT_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_rel: u32,
    start_pos: u32,
    window: u32,
    use_window: u32,
    n_extent: u32,
    scale: f32,
    chunk: u32,
    nsplit: u32,
    _c: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> rr: array<f32>;
@group(0) @binding(3) var<storage, read> sinks: array<f32>;
@group(0) @binding(4) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vc: array<f32>;
@group(0) @binding(6) var<storage, read> relb: array<f32>;
@group(0) @binding(7) var<storage, read_write> part: array<f32>;

var<workgroup> qs: array<f32, 256>;
var<workgroup> rs: array<f32, 128>;
var<workgroup> sc: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let qh = wg.x;
    let sp = wg.y;
    let tid = lid.x;
    let hd = p.hd;
    let abs_pos = p.start_pos;
    let k_end_all = abs_pos + 1u;
    var k_start_all: u32 = 0u;
    if (p.use_window != 0u) {
        let back = p.window - min(p.window, 1u);
        k_start_all = abs_pos - min(abs_pos, back);
    }
    let k_begin = k_start_all + sp * p.chunk;
    let k_end = min(k_end_all, k_begin + p.chunk);
    let group = max(p.n_qh / p.n_kvh, 1u);
    let kvh = min(qh / group, p.n_kvh - 1u);
    let kvd = p.n_kvh * hd;
    let qbase = qh * hd;
    let rbase = qh * p.n_rel;
    let sink = sinks[qh];

    for (var d: u32 = tid; d < hd; d = d + 128u) {
        qs[d] = q[qbase + d];
    }
    for (var j: u32 = tid; j < p.n_rel; j = j + 128u) {
        rs[j] = rr[rbase + j];
    }
    workgroupBarrier();

    var m: f32 = -3.0e38;
    var l: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var start: u32 = k_begin;
    loop {
        if (start >= k_end) {
            break;
        }
        let n = min(128u, k_end - start);
        var s: f32 = -3.0e38;
        if (tid < n) {
            let kp = start + tid;
            let base = kp * kvd + kvh * hd;
            var dot_acc: f32 = 0.0;
            if ((hd & 15u) == 0u && (base & 3u) == 0u) {
                // 128-bit loads, four in flight per thread.
                let b4 = base >> 2u;
                for (var d4: u32 = 0u; d4 < (hd >> 2u); d4 = d4 + 4u) {
                    let k0 = kc[b4 + d4];
                    let k1 = kc[b4 + d4 + 1u];
                    let k2 = kc[b4 + d4 + 2u];
                    let k3 = kc[b4 + d4 + 3u];
                    let d = d4 * 4u;
                    dot_acc = dot_acc + dot(vec4<f32>(qs[d], qs[d + 1u], qs[d + 2u], qs[d + 3u]), k0)
                        + dot(vec4<f32>(qs[d + 4u], qs[d + 5u], qs[d + 6u], qs[d + 7u]), k1)
                        + dot(vec4<f32>(qs[d + 8u], qs[d + 9u], qs[d + 10u], qs[d + 11u]), k2)
                        + dot(vec4<f32>(qs[d + 12u], qs[d + 13u], qs[d + 14u], qs[d + 15u]), k3);
                }
            } else {
                for (var d: u32 = 0u; d < hd; d = d + 1u) {
                    dot_acc = dot_acc + qs[d] * kc[(base + d) >> 2u][(base + d) & 3u];
                }
            }
            let dist = abs_pos - kp;
            var rb: f32 = 0.0;
            if (dist < p.n_extent) {
                let rb0 = dist * p.n_rel;
                for (var j: u32 = 0u; j < p.n_rel; j = j + 1u) {
                    rb = rb + relb[rb0 + j] * rs[j];
                }
            }
            s = dot_acc * p.scale + rb - sink;
        }
        sc[tid] = s;
        workgroupBarrier();

        var bm: f32 = m;
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            bm = max(bm, sc[j]);
        }
        let corr = exp(m - bm);
        workgroupBarrier();
        if (tid < n) {
            sc[tid] = exp(sc[tid] - bm);
        }
        workgroupBarrier();
        l = l * corr;
        acc0 = acc0 * corr;
        acc1 = acc1 * corr;
        let t0 = min(tid, hd - 1u);
        let t1 = min(tid + 128u, hd - 1u);
        for (var j0: u32 = 0u; j0 < n; j0 = j0 + 4u) {
            // Four independent V loads in flight; `exp` was evaluated once per key above.
            var pr: array<f32, 4>;
            var va: array<f32, 4>;
            var vbv: array<f32, 4>;
            for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                let j = min(j0 + u, n - 1u);
                let vb = (start + j) * kvd + kvh * hd;
                pr[u] = select(0.0, sc[j], j0 + u < n);
                va[u] = vc[vb + t0];
                vbv[u] = vc[vb + t1];
            }
            for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                l = l + pr[u];
                acc0 = acc0 + pr[u] * va[u];
                acc1 = acc1 + pr[u] * vbv[u];
            }
        }
        m = bm;
        workgroupBarrier();
        start = start + 128u;
    }

    let pb = (qh * p.nsplit + sp) * (hd + 2u);
    if (tid == 0u) {
        part[pb] = m;
        part[pb + 1u] = l;
    }
    if (tid < hd) {
        part[pb + 2u + tid] = acc0;
    }
    if (tid + 128u < hd) {
        part[pb + 2u + tid + 128u] = acc1;
    }
}
"#;

/// GQA-shared split-KV decode attention (`m == 1`, `n_qh / n_kvh <= 4`, `head_dim <= 128`, `n_rel % 4 == 0`): grid
/// `(kv head, split)`, one 128-thread workgroup serves *all* q heads of the kv head, so every K row and V row is
/// loaded once instead of once per q head (3x fewer global loads for Inkling's 24 q / 8 kv heads), and the V
/// pass is coalesced: lane `dv` of each 32-lane group reads 16 contiguous bytes of the key's row, four key groups
/// run in parallel. Scores use a thread per key (vec4 K loads, eight in flight, q in broadcast shared memory), the
/// block max is a shared-memory tree, and `exp` runs once per key and head. Writes the same `(m, l, acc[hd])`
/// partials as [`INK_ATTN_SPLIT_WGSL`] (heads `kvh * G + g`), consumed by [`INK_ATTN_COMBINE_WGSL`].
pub const INK_ATTN_GQA_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_rel: u32,
    start_pos: u32,
    window: u32,
    use_window: u32,
    n_extent: u32,
    scale: f32,
    chunk: u32,
    nsplit: u32,
    _c: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rr4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> sinks: array<f32>;
@group(0) @binding(4) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vc: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> relb: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> part: array<f32>;

var<workgroup> qs: array<vec4<f32>, 128>;
var<workgroup> rs: array<vec4<f32>, 128>;
var<workgroup> sc: array<f32, 512>;
var<workgroup> red: array<f32, 512>;
var<workgroup> accr: array<vec4<f32>, 384>;
var<workgroup> lred: array<f32, 16>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let kvh = wg.x;
    let sp = wg.y;
    let tid = lid.x;
    let hd = p.hd;
    let hd4 = hd >> 2u;
    let nr4 = p.n_rel >> 2u;
    let G = max(p.n_qh / p.n_kvh, 1u);
    let abs_pos = p.start_pos;
    let k_end_all = abs_pos + 1u;
    var k_start_all: u32 = 0u;
    if (p.use_window != 0u) {
        let back = p.window - min(p.window, 1u);
        k_start_all = abs_pos - min(abs_pos, back);
    }
    let k_begin = k_start_all + sp * p.chunk;
    let k_end = min(k_end_all, k_begin + p.chunk);
    let kvd = p.n_kvh * hd;
    let qh0 = kvh * G;

    for (var i: u32 = tid; i < G * hd4; i = i + 128u) {
        let g = i / hd4;
        let j = i % hd4;
        qs[g * 32u + j] = q4[(qh0 + g) * hd4 + j];
    }
    for (var i: u32 = tid; i < G * nr4; i = i + 128u) {
        let g = i / nr4;
        let j = i % nr4;
        rs[g * 32u + j] = rr4[(qh0 + g) * nr4 + j];
    }
    workgroupBarrier();

    var m = array<f32, 4>(-3.0e38, -3.0e38, -3.0e38, -3.0e38);
    var l = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var acc = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let kg = tid >> 5u;
    let dv = tid & 31u;
    var start: u32 = k_begin;
    loop {
        if (start >= k_end) {
            break;
        }
        let n = min(128u, k_end - start);
        let valid = tid < n;
        var s = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        if (valid) {
            let kp = start + tid;
            let base4 = (kp * kvd + kvh * hd) >> 2u;
            var dt = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
            for (var d0: u32 = 0u; d0 < hd4; d0 = d0 + 8u) {
                var kv: array<vec4<f32>, 8>;
                for (var u: u32 = 0u; u < 8u; u = u + 1u) {
                    kv[u] = kc[base4 + min(d0 + u, hd4 - 1u)];
                }
                for (var u: u32 = 0u; u < 8u; u = u + 1u) {
                    if (d0 + u < hd4) {
                        for (var g: u32 = 0u; g < 4u; g = g + 1u) {
                            if (g < G) {
                                dt[g] = dt[g] + dot(qs[g * 32u + d0 + u], kv[u]);
                            }
                        }
                    }
                }
            }
            let dist = abs_pos - kp;
            var rb = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
            if (dist < p.n_extent) {
                for (var j: u32 = 0u; j < nr4; j = j + 1u) {
                    let r = relb[dist * nr4 + j];
                    for (var g: u32 = 0u; g < 4u; g = g + 1u) {
                        if (g < G) {
                            rb[g] = rb[g] + dot(rs[g * 32u + j], r);
                        }
                    }
                }
            }
            for (var g: u32 = 0u; g < 4u; g = g + 1u) {
                if (g < G) {
                    s[g] = dt[g] * p.scale + rb[g] - sinks[qh0 + g];
                }
            }
        }
        for (var g: u32 = 0u; g < 4u; g = g + 1u) {
            if (g < G) {
                let v = select(-3.0e38, s[g], valid);
                sc[g * 128u + tid] = v;
                red[g * 128u + tid] = v;
            }
        }
        workgroupBarrier();
        for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
            if (tid < st) {
                for (var g: u32 = 0u; g < 4u; g = g + 1u) {
                    if (g < G) {
                        red[g * 128u + tid] = max(red[g * 128u + tid], red[g * 128u + tid + st]);
                    }
                }
            }
            workgroupBarrier();
        }
        var bm = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        for (var g: u32 = 0u; g < 4u; g = g + 1u) {
            if (g < G) {
                bm[g] = max(m[g], red[g * 128u]);
                sc[g * 128u + tid] = select(0.0, exp(sc[g * 128u + tid] - bm[g]), valid);
            }
        }
        workgroupBarrier();
        for (var g: u32 = 0u; g < 4u; g = g + 1u) {
            if (g < G) {
                let corr = exp(m[g] - bm[g]);
                l[g] = l[g] * corr;
                acc[g] = acc[g] * corr;
                m[g] = bm[g];
            }
        }
        if (dv < hd4) {
            for (var j0: u32 = kg; j0 < n; j0 = j0 + 16u) {
                var vv: array<vec4<f32>, 4>;
                for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                    let j = j0 + u * 4u;
                    vv[u] = vc[((start + min(j, n - 1u)) * kvd + kvh * hd) / 4u + dv];
                }
                for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                    let j = j0 + u * 4u;
                    for (var g: u32 = 0u; g < 4u; g = g + 1u) {
                        if (g < G) {
                            let pj = select(0.0, sc[g * 128u + j], j < n);
                            acc[g] = acc[g] + pj * vv[u];
                            l[g] = l[g] + pj;
                        }
                    }
                }
            }
        }
        workgroupBarrier();
        start = start + 128u;
    }

    if (kg > 0u) {
        for (var g: u32 = 0u; g < 4u; g = g + 1u) {
            if (g < G) {
                accr[((kg - 1u) * 4u + g) * 32u + dv] = acc[g];
            }
        }
        if (dv == 0u) {
            for (var g: u32 = 0u; g < 4u; g = g + 1u) {
                lred[kg * 4u + g] = l[g];
            }
        }
    }
    workgroupBarrier();
    if (kg == 0u) {
        for (var g: u32 = 0u; g < 4u; g = g + 1u) {
            if (g < G) {
                var a = acc[g];
                for (var k: u32 = 0u; k < 3u; k = k + 1u) {
                    a = a + accr[(k * 4u + g) * 32u + dv];
                }
                let pb = ((qh0 + g) * p.nsplit + sp) * (hd + 2u);
                if (dv < hd4) {
                    part[pb + 2u + dv * 4u] = a.x;
                    part[pb + 3u + dv * 4u] = a.y;
                    part[pb + 4u + dv * 4u] = a.z;
                    part[pb + 5u + dv * 4u] = a.w;
                }
                if (dv == 0u) {
                    part[pb] = m[g];
                    part[pb + 1u] = l[g] + lred[4u + g] + lred[8u + g] + lred[12u + g];
                }
            }
        }
    }
}
"#;

/// Single-row (decode) `Q8_0` matvec, subgroup reduction, two output rows per subgroup, four per 64-thread workgroup
/// (`n_in % 64 == 0`).
///
/// A row is read as *block pairs* of 17 words (68 B = two 34 B blocks), so every pair is word aligned: block A's
/// 32 int8 weights sit at a 16-bit shift of words `0..8`, block B's at words `9..16`, the two f16 scales are
/// the low half of word 0 and the high half of word 8. One lane takes one pair: 17 independent word loads per row
/// (34 in flight with two rows) instead of the generic kernel's per-block misaligned `load_u32_2b` pairs and
/// branches. The generic Q8_0 matvec reached ~200 GB/s of the A5000's ~700; this layout is bandwidth shaped.
pub const INK_Q8_MV_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
    w_off: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn sext4(u: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(bitcast<i32>(u << 24u) >> 24u),
        f32(bitcast<i32>(u << 16u) >> 24u),
        f32(bitcast<i32>(u << 8u) >> 24u),
        f32(bitcast<i32>(u) >> 24u),
    );
}

fn pair_dot(wb: u32, xb: u32) -> f32 {
    var v: array<u32, 17>;
    for (var i: u32 = 0u; i < 17u; i = i + 1u) {
        v[i] = w[params.w_off + wb + i];
    }
    let sa = unpack2x16float(v[0]).x;
    let sb = unpack2x16float(v[8]).y;
    var da: f32 = 0.0;
    var db: f32 = 0.0;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        da = da + dot(sext4((v[i] >> 16u) | (v[i + 1u] << 16u)), x4[xb + i]);
        db = db + dot(sext4(v[9u + i]), x4[xb + 8u + i]);
    }
    return sa * da + sb * db;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let o_lin = (wg.y * params.out_tile_x + wg.x) * 4u;
    if (o_lin >= params.n_out) {
        return;
    }
    let lanes = min(sg_size, 64u);
    let sgi = lidx / lanes;
    let nsg = 64u / lanes;
    let n_pairs = params.n_in / 64u;
    let row_words = n_pairs * 17u;
    for (var pr = sgi; pr < 2u; pr = pr + nsg) {
        let o = o_lin + pr * 2u;
        if (o < params.n_out) {
            let o1 = min(o + 1u, params.n_out - 1u);
            var a0: f32 = 0.0;
            var a1: f32 = 0.0;
            for (var pp = lane; pp < n_pairs; pp = pp + lanes) {
                let xb = pp * 16u;
                a0 = a0 + pair_dot(o * row_words + pp * 17u, xb);
                a1 = a1 + pair_dot(o1 * row_words + pp * 17u, xb);
            }
            let s0 = subgroupAdd(a0);
            let s1 = subgroupAdd(a1);
            if (lane == 0u) {
                out[o] = s0;
                if (o + 1u < params.n_out) {
                    out[o + 1u] = s1;
                }
            }
        }
    }
}
"#;

/// Single-row (decode) `BF16` matvec, subgroup reduction, two output rows per subgroup, four per 64-thread
/// workgroup (`n_in % 16 == 0`). One lane takes a 16-element chunk of a row as eight consecutive words (two bf16
/// per word, widened with a shift / mask), consecutive lanes take consecutive chunks, so a subgroup reads
/// contiguous 32 B pieces of both rows with 16 loads in flight per lane. The generic BF16 matvec is latency bound.
pub const INK_BF16_MV_WGSL: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
    w_off: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn bf4(a: u32, b: u32) -> vec4<f32> {
    return vec4<f32>(
        bitcast<f32>(a << 16u),
        bitcast<f32>(a & 0xffff0000u),
        bitcast<f32>(b << 16u),
        bitcast<f32>(b & 0xffff0000u),
    );
}

fn chunk_dot(wb: u32, xb: u32) -> f32 {
    var v: array<u32, 8>;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        v[i] = w[params.w_off + wb + i];
    }
    var d: f32 = 0.0;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        d = d + dot(bf4(v[2u * i], v[2u * i + 1u]), x4[xb + i]);
    }
    return d;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let o_lin = (wg.y * params.out_tile_x + wg.x) * 4u;
    if (o_lin >= params.n_out) {
        return;
    }
    let lanes = min(sg_size, 64u);
    let sgi = lidx / lanes;
    let nsg = 64u / lanes;
    let n_chunks = params.n_in / 16u;
    let row_words = params.n_in / 2u;
    for (var pr = sgi; pr < 2u; pr = pr + nsg) {
        let o = o_lin + pr * 2u;
        if (o < params.n_out) {
            let o1 = min(o + 1u, params.n_out - 1u);
            var a0: f32 = 0.0;
            var a1: f32 = 0.0;
            for (var c = lane; c < n_chunks; c = c + lanes) {
                let xb = c * 4u;
                a0 = a0 + chunk_dot(o * row_words + c * 8u, xb);
                a1 = a1 + chunk_dot(o1 * row_words + c * 8u, xb);
            }
            let s0 = subgroupAdd(a0);
            let s1 = subgroupAdd(a1);
            if (lane == 0u) {
                out[o] = s0;
                if (o + 1u < params.n_out) {
                    out[o + 1u] = s1;
                }
            }
        }
    }
}
"#;

/// The four per-layer head norms (Q L2 clip x tau, K L2 clip, V RMSNorm, relative-bias clip x tau) in one dispatch:
/// workgroup `row` of the concatenated row space belongs to segment `s` (cumulative `row_end`), and otherwise runs
/// [`INK_HEADNORM_WGSL`]'s per-row math. Four dispatches (~7 us each, launch + drain dominated) become one.
pub const INK_HEADNORM4_WGSL: &str = r#"
struct Seg {
    row_end: u32,
    vec_dim: u32,
    heads: u32,
    flags: u32,
    out_off: u32,
    thr: f32,
    _a: u32,
    _b: u32,
};
struct Params {
    wg_x: u32,
    tau_off: u32,
    eps: f32,
    _p: u32,
    seg: array<Seg, 4>,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> in0: array<f32>;
@group(0) @binding(2) var<storage, read> in1: array<f32>;
@group(0) @binding(3) var<storage, read> in2: array<f32>;
@group(0) @binding(4) var<storage, read> in3: array<f32>;
@group(0) @binding(5) var<storage, read> sc0: array<f32>;
@group(0) @binding(6) var<storage, read> sc3: array<f32>;
@group(0) @binding(7) var<storage, read> tau: array<f32>;
@group(0) @binding(8) var<storage, read_write> out0: array<f32>;
@group(0) @binding(9) var<storage, read_write> out1: array<f32>;
@group(0) @binding(10) var<storage, read_write> out2: array<f32>;
@group(0) @binding(11) var<storage, read_write> out3: array<f32>;

var<workgroup> sm: array<f32, 64>;

fn load_in(s: u32, i: u32) -> f32 {
    if (s == 0u) { return in0[i]; }
    if (s == 1u) { return in1[i]; }
    if (s == 2u) { return in2[i]; }
    return in3[i];
}

fn load_sc(s: u32, i: u32) -> f32 {
    if (s == 0u) { return sc0[i]; }
    return sc3[i];
}

fn store_out(s: u32, i: u32, v: f32) {
    if (s == 0u) { out0[i] = v; return; }
    if (s == 1u) { out1[i] = v; return; }
    if (s == 2u) { out2[i] = v; return; }
    out3[i] = v;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let grow = wg.y * p.wg_x + wg.x;
    if (grow >= p.seg[3].row_end) {
        return;
    }
    var s: u32 = 0u;
    var first: u32 = 0u;
    if (grow >= p.seg[0].row_end) { s = 1u; first = p.seg[0].row_end; }
    if (grow >= p.seg[1].row_end) { s = 2u; first = p.seg[1].row_end; }
    if (grow >= p.seg[2].row_end) { s = 3u; first = p.seg[2].row_end; }
    let row = grow - first;
    let tid = lid.x;
    let vd = p.seg[s].vec_dim;
    let has_scale = (p.seg[s].flags & 1u) != 0u;
    let use_tau = (p.seg[s].flags & 2u) != 0u;
    let mode = (p.seg[s].flags >> 2u) & 1u;
    let hh = row % p.seg[s].heads;
    let tok = row / p.seg[s].heads;
    var ss: f32 = 0.0;
    for (var d: u32 = tid; d < vd; d = d + 64u) {
        var x = load_in(s, row * vd + d);
        if (has_scale) {
            x = x * load_sc(s, hh * vd + d);
        }
        ss = ss + x * x;
    }
    sm[tid] = ss;
    workgroupBarrier();
    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) {
            sm[tid] = sm[tid] + sm[tid + st];
        }
        workgroupBarrier();
    }
    let tot = sm[0];
    var f: f32 = 1.0;
    if (mode == 0u) {
        let nrm = sqrt(tot);
        if (nrm > p.seg[s].thr) {
            f = p.seg[s].thr / nrm;
        }
    } else {
        f = inverseSqrt(tot / f32(vd) + p.eps);
    }
    if (use_tau) {
        f = f * tau[p.tau_off + tok];
    }
    for (var d: u32 = tid; d < vd; d = d + 64u) {
        var x = load_in(s, row * vd + d);
        if (has_scale) {
            x = x * load_sc(s, hh * vd + d);
        }
        store_out(s, p.seg[s].out_off + row * vd + d, x * f);
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HnSeg {
    row_end: u32,
    vec_dim: u32,
    heads: u32,
    flags: u32,
    out_off: u32,
    thr: f32,
    _a: u32,
    _b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Headnorm4Params {
    wg_x: u32,
    tau_off: u32,
    eps: f32,
    _p: u32,
    seg: [HnSeg; 4],
}

/// RMSNorm with a single workgroup barrier: each subgroup reduces its lanes with `subgroupAdd`, the per-subgroup
/// partials meet once in shared memory, and every thread sums the (few) partials itself. The shared tree kernel
/// needs 9 barriers for 256 threads.
pub const INK_RMS_SG_WGSL: &str = r#"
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

var<workgroup> part: array<f32, 64>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let row = wg.y * params.wg_x + wg.x;
    if (row >= params.n_rows) {
        return;
    }
    let dim = params.dim;
    let base = row * dim;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < dim; i = i + 256u) {
        let v = x[base + i];
        ss = ss + v * v;
    }
    let sg_sum = subgroupAdd(ss);
    if (lane == 0u) {
        part[tid / sg_size] = sg_sum;
    }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var k: u32 = 0u; k < 256u / sg_size; k = k + 1u) {
        tot = tot + part[k];
    }
    let inv_rms = inverseSqrt(tot / f32(dim) + params.eps);
    for (var j: u32 = tid; j < dim; j = j + 256u) {
        out[base + j] = x[base + j] * inv_rms * w[j];
    }
}
"#;

/// Merge of the [`INK_ATTN_SPLIT_WGSL`] partials: the sink enters as the extra logit 0 (`m = 0`, `l = 1`),
/// then the sigmoid output gate. One workgroup per q head.
pub const INK_ATTN_COMBINE_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_rel: u32,
    start_pos: u32,
    window: u32,
    use_window: u32,
    n_extent: u32,
    scale: f32,
    chunk: u32,
    nsplit: u32,
    _c: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let qh = wg.x;
    let hd = p.hd;
    let stride = hd + 2u;
    var mx: f32 = 0.0;
    for (var s: u32 = 0u; s < p.nsplit; s = s + 1u) {
        mx = max(mx, part[(qh * p.nsplit + s) * stride]);
    }
    var l: f32 = exp(-mx);
    for (var s: u32 = 0u; s < p.nsplit; s = s + 1u) {
        let b = (qh * p.nsplit + s) * stride;
        l = l + part[b + 1u] * exp(part[b] - mx);
    }
    let inv = 1.0 / max(l, 1.0e-30);
    for (var d: u32 = lid.x; d < hd; d = d + 128u) {
        var a: f32 = 0.0;
        for (var s: u32 = 0u; s < p.nsplit; s = s + 1u) {
            let b = (qh * p.nsplit + s) * stride;
            a = a + part[b + 2u + d] * exp(part[b] - mx);
        }
        let g = clamp(gate[qh * hd + d], -30.0, 30.0);
        out[qh * hd + d] = a * inv / (1.0 + exp(-g));
    }
}
"#;

/// Expert-grouped `MUL_MAT_ID` job tables for batches (prefill / verify): slots are counted per expert and packed
/// up to 4 rows per job, so each expert's weights are read once per 4 rows instead of once per slot. Also writes the
/// two indirect dispatch records (`[gx, gy, groups]` for the gate/up and the down bank). One workgroup.
pub const INK_GROUP_JOBS_WGSL: &str = r#"
struct Params {
    n_slots: u32,
    top_k: u32,
    n_exp: u32,
    gx_gu: u32,
    gy_gu: u32,
    gx_dn: u32,
    gy_dn: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<storage, read_write> jobs_gu: array<u32>;
@group(0) @binding(3) var<storage, read_write> jobs_dn: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: array<u32>;

var<workgroup> cnt: array<atomic<u32>, 1024>;
var<workgroup> fill: array<atomic<u32>, 1024>;
var<workgroup> goff: array<u32, 1024>;
var<workgroup> total: u32;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_exp = min(p.n_exp, 1024u);
    for (var e: u32 = tid; e < n_exp; e = e + 256u) {
        atomicStore(&cnt[e], 0u);
        atomicStore(&fill[e], 0u);
    }
    workgroupBarrier();
    for (var s: u32 = tid; s < p.n_slots; s = s + 256u) {
        atomicAdd(&cnt[min(route[s * 2u], 1023u)], 1u);
    }
    workgroupBarrier();
    if (tid == 0u) {
        var g: u32 = 0u;
        for (var e: u32 = 0u; e < n_exp; e = e + 1u) {
            goff[e] = g;
            g = g + (atomicLoad(&cnt[e]) + 3u) / 4u;
        }
        total = g;
        args[0] = p.gx_gu;
        args[1] = p.gy_gu;
        args[2] = g;
        args[3] = 0u;
        args[4] = p.gx_dn;
        args[5] = p.gy_dn;
        args[6] = g;
        args[7] = 0u;
    }
    workgroupBarrier();
    let g_total = total;
    for (var j: u32 = tid; j < g_total; j = j + 256u) {
        for (var z: u32 = 0u; z < 10u; z = z + 1u) {
            jobs_gu[j * 10u + z] = 0u;
            jobs_dn[j * 10u + z] = 0u;
        }
    }
    storageBarrier();
    workgroupBarrier();
    for (var s: u32 = tid; s < p.n_slots; s = s + 256u) {
        let e = min(route[s * 2u], 1023u);
        let k = atomicAdd(&fill[e], 1u);
        let jb = (goff[e] + k / 4u) * 10u;
        let lane = k % 4u;
        let nr = min(4u, atomicLoad(&cnt[e]) - (k / 4u) * 4u);
        jobs_gu[jb] = e;
        jobs_gu[jb + 1u] = nr;
        jobs_gu[jb + 2u + lane] = s / p.top_k;
        jobs_gu[jb + 6u + lane] = s;
        jobs_dn[jb] = e;
        jobs_dn[jb + 1u] = nr;
        jobs_dn[jb + 2u + lane] = s;
        jobs_dn[jb + 6u + lane] = s;
    }
}
"#;

/// Loop-control input: `[rmsnorm(cur) | rmsnorm(msg)]` per row (`[rows, 2h]`), unit weights.
pub const INK_CTRL_CAT_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    h: u32,
    eps: f32,
    wg_x: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cur: array<f32>;
@group(0) @binding(2) var<storage, read> msg: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> sm: array<f32, 512>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * p.wg_x + wg.x;
    if (row >= p.n_rows) {
        return;
    }
    let tid = lid.x;
    let h = p.h;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    for (var d: u32 = tid; d < h; d = d + 256u) {
        let a = cur[row * h + d];
        let b = msg[row * h + d];
        s0 = s0 + a * a;
        s1 = s1 + b * b;
    }
    sm[tid] = s0;
    sm[256u + tid] = s1;
    workgroupBarrier();
    var st: u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sm[tid] = sm[tid] + sm[tid + st];
            sm[256u + tid] = sm[256u + tid] + sm[256u + tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let i0 = inverseSqrt(sm[0] / f32(h) + p.eps);
    let i1 = inverseSqrt(sm[256] / f32(h) + p.eps);
    for (var d: u32 = tid; d < h; d = d + 256u) {
        out[row * 2u * h + d] = cur[row * h + d] * i0;
        out[row * 2u * h + h + d] = msg[row * h + d] * i1;
    }
}
"#;

/// Decode (`m == 1`) loop-control stage 1: `down = W_down . [rmsnorm(cur) | rmsnorm(msg)]` for the `rank` rows of an
/// F32 weight; one workgroup per output row recomputes both (tiny) inverse RMS values itself, so the `cat` pass
/// and its barrier disappear.
pub const INK_CTRL_DOWN_WGSL: &str = r#"
struct Params {
    h: u32,
    rank: u32,
    eps: f32,
    w_off: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cur: array<f32>;
@group(0) @binding(2) var<storage, read> msg: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> sm: array<f32, 512>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    let tid = lid.x;
    let h = p.h;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    for (var d: u32 = tid; d < h; d = d + 256u) {
        let a = cur[d];
        let b = msg[d];
        s0 = s0 + a * a;
        s1 = s1 + b * b;
    }
    sm[tid] = s0;
    sm[256u + tid] = s1;
    workgroupBarrier();
    var st: u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sm[tid] = sm[tid] + sm[tid + st];
            sm[256u + tid] = sm[256u + tid] + sm[256u + tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let i0 = inverseSqrt(sm[0] / f32(h) + p.eps);
    let i1 = inverseSqrt(sm[256] / f32(h) + p.eps);
    workgroupBarrier();
    let wb = p.w_off + row * 2u * h;
    var acc: f32 = 0.0;
    for (var d: u32 = tid; d < h; d = d + 256u) {
        acc = acc + w[wb + d] * cur[d] * i0 + w[wb + h + d] * msg[d] * i1;
    }
    sm[tid] = acc;
    workgroupBarrier();
    st = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sm[tid] = sm[tid] + sm[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    if (tid == 0u) {
        out[row] = sm[0];
    }
}
"#;

/// Decode loop-control stage 2: `gn = W_gain . g`, `fg = W_forget . g` (rank <= 256) for the whole row range in one
/// dispatch (rows `0..h` read the gain weight, `h..2h` the forget weight), one thread per output row.
pub const INK_CTRL_GF_WGSL: &str = r#"
struct Params {
    h: u32,
    rank: u32,
    off_g: u32,
    off_f: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read> wg_: array<f32>;
@group(0) @binding(3) var<storage, read> wf_: array<f32>;
@group(0) @binding(4) var<storage, read_write> gn: array<f32>;
@group(0) @binding(5) var<storage, read_write> fg: array<f32>;

var<workgroup> gs: array<f32, 256>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    for (var k: u32 = tid; k < p.rank; k = k + 64u) {
        gs[k] = g[k];
    }
    workgroupBarrier();
    let row = wg.x * 64u + tid;
    if (row >= 2u * p.h) {
        return;
    }
    var acc: f32 = 0.0;
    if (row < p.h) {
        let b = p.off_g + row * p.rank;
        for (var k: u32 = 0u; k < p.rank; k = k + 1u) {
            acc = acc + wg_[b + k] * gs[k];
        }
        gn[row] = acc;
    } else {
        let r = row - p.h;
        let b = p.off_f + r * p.rank;
        for (var k: u32 = 0u; k < p.rank; k = k + 1u) {
            acc = acc + wf_[b + k] * gs[k];
        }
        fg[r] = acc;
    }
}
"#;

/// Loop-control gate fused with the RMSNorm that follows it: `co = cur - tanh(forget) cur + tanh(gain) msg`
/// is written (the FFN path and the expert predictor read it) and `out = co * rsqrt(mean(co^2) + eps) * w`.
/// One workgroup per row.
pub const INK_CTRL_APPLY_RMS_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    h: u32,
    eps: f32,
    wg_x: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cur: array<f32>;
@group(0) @binding(2) var<storage, read> msg: array<f32>;
@group(0) @binding(3) var<storage, read> gn: array<f32>;
@group(0) @binding(4) var<storage, read> fg: array<f32>;
@group(0) @binding(5) var<storage, read> w: array<f32>;
@group(0) @binding(6) var<storage, read_write> co: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;

var<workgroup> sm: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * p.wg_x + wg.x;
    if (row >= p.n_rows) {
        return;
    }
    let tid = lid.x;
    let h = p.h;
    let base = row * h;
    var ss: f32 = 0.0;
    for (var d: u32 = tid; d < h; d = d + 256u) {
        let i = base + d;
        let g = tanh(clamp(gn[i], -20.0, 20.0));
        let f = tanh(clamp(fg[i], -20.0, 20.0));
        let c = cur[i];
        let v = c - f * c + g * msg[i];
        co[i] = v;
        ss = ss + v * v;
    }
    sm[tid] = ss;
    workgroupBarrier();
    var st: u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sm[tid] = sm[tid] + sm[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let inv = inverseSqrt(sm[0] / f32(h) + p.eps);
    // `co` was written by this very thread for the same indices (strided identically), no barrier needed.
    for (var d: u32 = tid; d < h; d = d + 256u) {
        out[base + d] = co[base + d] * inv * w[d];
    }
}
"#;

/// The shared MoE router with the two `MUL_MAT_ID` job tables (gate/up: `x_row = token`, down:
/// `x_row = slot`) written by the same workgroup right after the top-k pick, so a resident layer needs
/// no separate `pack_jobs` dispatches (3 dispatches and barriers saved per MoE layer).
pub(crate) fn ink_route_fused_wgsl() -> String {
    let src = crate::moe_shaders::MOE_ROUTE_PAR_WGSL;
    let src = src.replace(
        "@group(0) @binding(3) var<storage, read_write> route_out: array<u32>;",
        "@group(0) @binding(3) var<storage, read_write> route_out: array<u32>;\n\
         @group(0) @binding(4) var<storage, read_write> jobs_gu: array<u32>;\n\
         @group(0) @binding(5) var<storage, read_write> jobs_dn: array<u32>;\n\
         @group(0) @binding(6) var<storage, read_write> hist: array<u32>;",
    );
    let anchor = "            route_out[out_base + k * 2u] = sel;\n";
    assert!(src.contains(anchor), "route shader anchor moved");
    src.replace(
        anchor,
        &format!(
            "{anchor}            {{\n\
             \x20               let slot = r * params.top_k + k;\n\
             \x20               let jb = slot * 10u;\n\
             \x20               jobs_gu[jb] = sel; jobs_gu[jb + 1u] = 1u; jobs_gu[jb + 2u] = r;\n\
             \x20               jobs_dn[jb] = sel; jobs_dn[jb + 1u] = 1u; jobs_dn[jb + 2u] = slot;\n\
             \x20               for (var z: u32 = 3u; z < 10u; z = z + 1u) {{ jobs_gu[jb + z] = 0u; jobs_dn[jb + z] = 0u; }}\n\
             \x20               jobs_gu[jb + 6u] = slot; jobs_dn[jb + 6u] = slot;\n\
             \x20               if (r + 1u == params.n_tokens) {{ hist[params._p + k] = sel; }}\n\
             \x20           }}\n"
        ),
    )
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MixParams {
    n_rows: u32,
    h: u32,
    n_blocks: u32,
    nq: u32,
    blk_stride: u32,
    row0: u32,
    inv_sqrt_h: f32,
    eps: f32,
    norm: u32,
    neps: f32,
    _a: u32,
    _b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvParams {
    m: u32,
    n_ch: u32,
    n_conv: u32,
    n_heads: u32,
    hist_off: u32,
    mode: u32,
    wg_x: u32,
    scale: f32,
    accum: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HeadnormParams {
    n_rows: u32,
    vec_dim: u32,
    heads: u32,
    has_scale: u32,
    use_tau: u32,
    tau_off: u32,
    out_off: u32,
    mode: u32,
    thr: f32,
    eps: f32,
    wg_x: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_rel: u32,
    start_pos: u32,
    window: u32,
    use_window: u32,
    n_extent: u32,
    scale: f32,
    chunk: u32,
    nsplit: u32,
    _c: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CtrlCatParams {
    n_rows: u32,
    h: u32,
    eps: f32,
    wg_x: u32,
}

struct InkPipes {
    mix: wgpu::ComputePipeline,
    /// The four head norms of a layer in one dispatch (needs 11 storage bindings).
    headnorm4: Option<wgpu::ComputePipeline>,
    l_headnorm4: wgpu::BindGroupLayout,
    /// Single-barrier subgroup RMSNorm (subgroup devices; every real GPU has subgroups of >= 4 lanes, the shared partials hold 64).
    rms_sg: Option<wgpu::ComputePipeline>,
    /// Decode Q8_0 matvec (subgroup devices only).
    q8: Option<wgpu::ComputePipeline>,
    bf16: Option<wgpu::ComputePipeline>,
    mix_score: wgpu::ComputePipeline,
    mix_out: wgpu::ComputePipeline,
    mix_norm: wgpu::ComputePipeline,
    l_mix_score: wgpu::BindGroupLayout,
    l_mix_out: wgpu::BindGroupLayout,
    l_mix_norm: wgpu::BindGroupLayout,
    conv: wgpu::ComputePipeline,
    headnorm: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
    attn_split: wgpu::ComputePipeline,
    attn_gqa: wgpu::ComputePipeline,
    attn_combine: wgpu::ComputePipeline,
    ctrl_cat: wgpu::ComputePipeline,
    ctrl_apply_rms: wgpu::ComputePipeline,
    ctrl_down: wgpu::ComputePipeline,
    ctrl_gf: wgpu::ComputePipeline,
    l_ctrl_gf: wgpu::BindGroupLayout,
    l_apply_rms: wgpu::BindGroupLayout,
    route: wgpu::ComputePipeline,
    group_jobs: wgpu::ComputePipeline,
    l_group_jobs: wgpu::BindGroupLayout,
    l_route: wgpu::BindGroupLayout,
    l_mix: wgpu::BindGroupLayout,
    l_conv: wgpu::BindGroupLayout,
    l_attn: wgpu::BindGroupLayout,
    l_attn_split: wgpu::BindGroupLayout,
    l_attn_combine: wgpu::BindGroupLayout,
}

impl InkPipes {
    fn new(device: &wgpu::Device, base: &crate::shaders::WgpuComputePipelines) -> Self {
        let use_sg = base.sg.is_some();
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
        // `spec`: one bool per storage binding (`true` = read-only).
        let layout = |label: &str, spec: &[bool]| {
            let mut entries = vec![uni];
            for (i, &ro) in spec.iter().enumerate() {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: i as u32 + 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: ro },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
            }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
        };
        let make = |label: &str, wgsl: &str, l: &wgpu::BindGroupLayout| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[l],
                push_constant_ranges: &[],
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
        let l_mix = layout("ink-mix", &[true, true, true, true, false, false, false, false]);
        let l_mix_score = layout("ink-mix-score", &[true, true, true, false]);
        let l_mix_out = layout("ink-mix-out", &[true, true, false, false, false, false, false]);
        let l_mix_norm = layout("ink-mix-norm", &[true, true, false, false, false]);
        let l_headnorm4 =
            layout("ink-headnorm4", &[true, true, true, true, true, true, true, false, false, false, false]);
        let l_conv = layout("ink-conv", &[true, true, true, false, false]);
        let l_attn = layout("ink-attn", &[true, true, true, true, true, true, true, false]);
        let l_attn_split = layout("ink-attn-split", &[true, true, true, true, true, true, false]);
        let l_attn_combine = layout("ink-attn-combine", &[true, true, false]);
        let l_apply_rms = layout("ink-apply-rms", &[true, true, true, true, true, false, false]);
        let l_ctrl_gf = layout("ink-ctrl-gf", &[true, true, true, false, false]);
        let l_group_jobs = layout("ink-group-jobs", &[true, false, false, false]);
        let l_route = layout("ink-route", &[true, true, false, false, false, false]);
        Self {
            mix: make("ink-mix", INK_MIX_WGSL, &l_mix),
            headnorm4: (device.limits().max_storage_buffers_per_shader_stage >= 11)
                .then(|| make("ink-headnorm4", INK_HEADNORM4_WGSL, &l_headnorm4)),
            l_headnorm4,
            rms_sg: use_sg.then(|| make("ink-rms-sg", INK_RMS_SG_WGSL, &base.layout_ro_ro_rw)),
            q8: use_sg.then(|| make("ink-q8-mv", INK_Q8_MV_WGSL, &base.layout_ro_ro_rw)),
            bf16: use_sg.then(|| make("ink-bf16-mv", INK_BF16_MV_WGSL, &base.layout_ro_ro_rw)),
            mix_score: make("ink-mix-score", &mix_split_wgsl(INK_MIX_SCORE_BODY_WGSL), &l_mix_score),
            mix_out: make("ink-mix-out", &mix_split_wgsl(INK_MIX_OUT_BODY_WGSL), &l_mix_out),
            mix_norm: make("ink-mix-norm", &mix_split_wgsl(INK_MIX_NORM_BODY_WGSL), &l_mix_norm),
            l_mix_score,
            l_mix_out,
            l_mix_norm,
            conv: make("ink-conv", INK_CONV_WGSL, &l_conv),
            headnorm: make("ink-headnorm", INK_HEADNORM_WGSL, &base.layout_ro3_rw),
            attn: make("ink-attn", INK_ATTN_WGSL, &l_attn),
            attn_split: make("ink-attn-split", INK_ATTN_SPLIT_WGSL, &l_attn_split),
            attn_gqa: make("ink-attn-gqa", INK_ATTN_GQA_WGSL, &l_attn_split),
            attn_combine: make("ink-attn-combine", INK_ATTN_COMBINE_WGSL, &l_attn_combine),
            ctrl_cat: make("ink-ctrl-cat", INK_CTRL_CAT_WGSL, &base.layout_ro_ro_rw),
            ctrl_apply_rms: make("ink-ctrl-apply-rms", INK_CTRL_APPLY_RMS_WGSL, &l_apply_rms),
            ctrl_down: make("ink-ctrl-down", INK_CTRL_DOWN_WGSL, &base.layout_ro3_rw),
            ctrl_gf: make("ink-ctrl-gf", INK_CTRL_GF_WGSL, &l_ctrl_gf),
            l_ctrl_gf,
            l_apply_rms,
            group_jobs: make("ink-group-jobs", INK_GROUP_JOBS_WGSL, &l_group_jobs),
            l_group_jobs,
            route: make("ink-route", &ink_route_fused_wgsl(), &l_route),
            l_route,
            l_mix,
            l_conv,
            l_attn,
            l_attn_split,
            l_attn_combine,
        }
    }
}

/// One step of the static layer schedule (mirrors `CpuGgufBackend::forward_inkling2`).
#[derive(Clone, Copy, Debug)]
enum Step {
    Layer {
        slot: usize,
        ip: usize,
        loop_idx: Option<usize>,
    },
    /// Start of looped-core pass `p` (pass 0: remember the prelude; later passes: bank + restart).
    PassStart(usize),
}

fn schedule(d: &InkDesc) -> Vec<Step> {
    let mut steps = Vec::new();
    if d.loops.is_empty() {
        for il in 0..d.n_phys {
            steps.push(Step::Layer { slot: il, ip: il, loop_idx: None });
        }
        return steps;
    }
    for il in 0..d.core_start {
        steps.push(Step::Layer { slot: il, ip: il, loop_idx: None });
    }
    let core_len = d.core_end - d.core_start;
    for pass in 0..d.n_passes {
        steps.push(Step::PassStart(pass));
        for ip in d.core_start..d.core_end {
            let slot = if pass == 0 { ip } else { d.n_phys + (pass - 1) * core_len + (ip - d.core_start) };
            steps.push(Step::Layer { slot, ip, loop_idx: (pass > 0).then_some(ip - d.core_start) });
        }
    }
    for il in d.core_end..d.n_phys {
        steps.push(Step::Layer { slot: il, ip: il, loop_idx: None });
    }
    steps
}

/// Largest `(blocks, bank)` history sizes reached by the schedule (`None` when the CPU reference
/// would itself fail, i.e. a looped core that pushes no blocks).
fn plan_blocks(d: &InkDesc, steps: &[Step]) -> Option<(usize, usize)> {
    let (mut nb, mut max_nb, mut max_bank, mut prelude_n) = (0usize, 0usize, 0usize, 0usize);
    for st in steps {
        match *st {
            Step::PassStart(0) => prelude_n = nb,
            Step::PassStart(_) => {
                if nb < prelude_n + 1 {
                    return None;
                }
                max_bank = max_bank.max(nb - prelude_n - 1);
                nb = prelude_n;
            }
            Step::Layer { ip, .. } => {
                if ip.is_multiple_of(d.attn_res_block_size) {
                    nb += 1;
                    max_nb = max_nb.max(nb);
                }
            }
        }
    }
    Some((max_nb, max_bank))
}

struct LayerBufs {
    q_clip: wgpu::Buffer,
    rel_bias: wgpu::Buffer,
    rel_clip: wgpu::Buffer,
    k_conv: wgpu::Buffer,
    v_conv: wgpu::Buffer,
    attn_post_conv: wgpu::Buffer,
    ffn_post_conv: wgpu::Buffer,
    attn_norm: Option<wgpu::Buffer>,
    /// `[q_inp_norm | k_inp_norm | v_inp_norm]` (first `hidden` of each) for the fused mix + RMSNorm.
    qkv_norm: Option<wgpu::Buffer>,
    q_inp_norm: Option<wgpu::Buffer>,
    k_inp_norm: Option<wgpu::Buffer>,
    v_inp_norm: Option<wgpu::Buffer>,
    attn_res_query: Option<wgpu::Buffer>,
    ffn_res_query: wgpu::Buffer,
    ffn_norm: wgpu::Buffer,
    router_bias: Option<wgpu::Buffer>,
}

/// Decode projection segments that can share one packed matvec.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seg {
    Q,
    K,
    V,
    Rel,
    Sink,
    Gate,
    KDyn,
    VDyn,
}

/// One packed matvec: the listed projections of a layer concatenated row-wise (each padded to a binding-aligned
/// output offset) so a single dispatch reads them all against the same activation. The decode projections are
/// tiny (a few MB each): as separate dispatches each paid a full launch + ramp + tail (~30 us for ~1 MB-5 MB of
/// weights); packed, one dispatch streams ~21 MB and keeps every SM busy.
struct PackGroup {
    /// Which of the three normalized inputs (`ins[..]`) feeds the group.
    input: usize,
    ty: GgmlType,
    n_in: usize,
    /// Total (padded) output rows.
    n_out: usize,
    wbuf: wgpu::Buffer,
    /// `(segment, output offset in floats, rows)`.
    segs: Vec<(Seg, usize, usize)>,
}

struct LayerPack {
    groups: Vec<PackGroup>,
}

/// Bytes of `w` as `n_out` rows of `target`: the raw tensor when it already is `target`, else (small BF16 / F16
/// projections next to F32 ones) an exact widening to `F32`; anything lossy returns `None` (group left unpacked).
fn pack_seg_bytes(inner: &CpuGgufBackend, w: &InkWRef, target: GgmlType) -> Option<Vec<u8>> {
    let t = inner.gguf.tensor(&w.name).ok()?;
    let bytes = inner.gguf.tensor_bytes(t).ok()?;
    convert_rows(t.ty, bytes, w.n_in, w.n_out, target)
}

/// `n_out` rows of `n_in` elements of type `src` as rows of `target` (see [`pack_seg_bytes`]).
fn convert_rows(src: GgmlType, bytes: &[u8], n_in: usize, n_out: usize, target: GgmlType) -> Option<Vec<u8>> {
    let src_row = src.bytes_for(n_in as u64);
    if bytes.len() != src_row * n_out {
        return None;
    }
    if src == target {
        return Some(bytes.to_vec());
    }
    // Only exact conversions: widening to F32. Requantizing a BF16 / F16 projection to Q8_0 would change the
    // model's numerics for no measured gain, so such a group is left unpacked.
    if target != GgmlType::F32 {
        return None;
    }
    let mut f = vec![0.0f32; n_in];
    let mut out = Vec::with_capacity(target.bytes_for(n_in as u64) * n_out);
    for r in 0..n_out {
        tllm_core::ops::dequant_gguf_row(src, &bytes[r * src_row..(r + 1) * src_row], &mut f).ok()?;
        if target == GgmlType::Q8_0 {
            tllm_core::ops::quantize_q8_0(&f, &mut out);
        } else {
            out.extend(f.iter().flat_map(|v| v.to_le_bytes()));
        }
    }
    Some(out)
}

/// F32 copies of the BF16 loop-controller weights (`down`, `gain`, `forget`; each a few hundred KB). The Q8_K_XL
/// file stores them as BF16, which keeps the fused two-dispatch decode controller (F32 weights only) off and
/// leaves four dispatches (cat + three generic matvecs) per controller.
fn build_ctrl_wide(inner: &CpuGgufBackend, accel: &WgpuAccel, desc: &InkDesc) -> HashMap<String, wgpu::Buffer> {
    let mut out = HashMap::new();
    for lp in &desc.loops {
        for w in lp.down.iter().chain(&lp.gain).chain(&lp.forget) {
            let Some(gw) = accel.weights.get(&w.name) else { continue };
            if gw.ty != GgmlType::BF16 || gw.chunks.len() != 1 || gw.scale != 1.0 || out.contains_key(&w.name) {
                continue;
            }
            let Some(b) = pack_seg_bytes(inner, w, GgmlType::F32) else { continue };
            out.insert(w.name.clone(), crate::shaders::upload_packed_weight(&accel.device, "ink_ctrl_f32", &b));
        }
    }
    out
}

fn pack_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("TLLM_WGPU_INK_NO_PACK").is_none())
}

/// Build the per-layer packed decode projections; `pk_floats[g]` is the largest output of group `g`.
fn build_packs(inner: &CpuGgufBackend, accel: &WgpuAccel, desc: &InkDesc) -> (Vec<Option<LayerPack>>, [usize; 3], u64) {
    let device = &accel.device;
    let align_b = u64::from(device.limits().min_storage_buffer_offset_alignment).max(256);
    let align_f = (align_b / 4) as usize;
    let mut pk_floats = [4usize; 3];
    let mut out = Vec::with_capacity(desc.layers.len());
    for l in &desc.layers {
        if !pack_enabled() {
            out.push(None);
            continue;
        }
        let kdyn = l.k_conv_proj.as_ref();
        let vdyn = l.v_conv_proj.as_ref();
        let specs: Vec<(usize, Vec<(Seg, &InkWRef)>)> = if l.is_swa {
            vec![(
                0,
                vec![
                    (Seg::Q, &l.wq),
                    (Seg::K, &l.wk),
                    (Seg::V, &l.wv),
                    (Seg::Rel, &l.rel),
                    (Seg::Sink, &l.sink_proj),
                    (Seg::Gate, &l.w_gate),
                ],
            )]
        } else {
            let mut k = vec![(Seg::K, &l.wk)];
            let mut v = vec![(Seg::V, &l.wv)];
            k.extend(kdyn.map(|w| (Seg::KDyn, w)));
            v.extend(vdyn.map(|w| (Seg::VDyn, w)));
            vec![
                (0, vec![(Seg::Q, &l.wq), (Seg::Rel, &l.rel), (Seg::Sink, &l.sink_proj), (Seg::Gate, &l.w_gate)]),
                (1, k),
                (2, v),
            ]
        };
        let mut groups = Vec::new();
        for (input, segs) in specs {
            let Some(first) = accel.weights.get(&segs[0].1.name) else { continue };
            let (ty, n_in) = (first.ty, segs[0].1.n_in);
            let row_bytes = ty.bytes_for(n_in as u64);
            if !matches!(ty, GgmlType::Q8_0 | GgmlType::F32 | GgmlType::BF16)
                || !row_bytes.is_multiple_of(4)
                || !check_kquant_align(ty, n_in)
                || accel.pipelines.matvec_pipeline_for(ty, n_in).is_none()
            {
                continue;
            }
            let mut bytes: Vec<u8> = Vec::new();
            let mut rows = 0usize;
            let mut placed = Vec::new();
            for (seg, w) in segs {
                let ok_w = w.n_in == n_in && accel.weights.get(&w.name).is_some_and(|g| g.scale == 1.0);
                let Some(b) = ok_w.then(|| pack_seg_bytes(inner, w, ty)).flatten() else { continue };
                bytes.extend_from_slice(&b);
                let padded = w.n_out.div_ceil(align_f) * align_f;
                bytes.resize(bytes.len() + (padded - w.n_out) * row_bytes, 0);
                placed.push((seg, rows, w.n_out));
                rows += padded;
            }
            if placed.len() < 2 || bytes.len() as u64 > accel.max_single_buf {
                continue;
            }
            pk_floats[input] = pk_floats[input].max(rows);
            groups.push(PackGroup {
                input,
                ty,
                n_in,
                n_out: rows,
                wbuf: crate::shaders::upload_packed_weight(device, "ink_pack", &bytes),
                segs: placed,
            });
        }
        out.push((!groups.is_empty()).then_some(LayerPack { groups }));
    }
    (out, pk_floats, align_b)
}

struct GpuSeq {
    k: Vec<wgpu::Buffer>,
    v: Vec<wgpu::Buffer>,
    conv: Vec<wgpu::Buffer>,
    conv_dirty: bool,
    cap: usize,
    len: usize,
    /// GPU-side ring of conv-state snapshots (`CONV_RING` entries of `conv_total` floats) written by single-token
    /// decode steps instead of reading the 3.8 MB conv state back to the host every token; `ring_tag[i]` is the
    /// sequence length the snapshot in entry `i` belongs to. Used to roll back (`truncate_seq`) without the host copy.
    ring: Vec<wgpu::Buffer>,
    ring_tag: Vec<Option<usize>>,
    /// Sparse conv-state checkpoints (`(sequence length, snapshot)`, one every `CKPT_EVERY` tokens, at most
    /// `CKPT_MAX`) so a deep rollback replays a bounded number of tokens instead of the whole sequence.
    ckpt: Vec<(usize, wgpu::Buffer)>,
    /// Token ids of positions `0..tokens.len()` as run through this graph: a rollback to a position whose conv
    /// state is neither in the ring/checkpoints nor in a valid host snapshot replays them from the nearest
    /// earlier state, so a deep `truncate_seq` is never restored from stale state.
    tokens: Vec<u32>,
}

/// Conv-state checkpoint spacing / pool size (see `GpuSeq::ckpt`).
const CKPT_EVERY: usize = 64;
const CKPT_MAX: usize = 8;

/// Conv-state snapshots kept on the GPU per sequence for rollback after plain decode steps.
const CONV_RING: usize = 16;

/// Activation scratch sized for `m_cap` tokens.
struct Scratch {
    m_cap: usize,
    t: Vec<wgpu::Buffer>,
    a: Vec<wgpu::Buffer>,
    mo: Vec<wgpu::Buffer>,
    mg: Vec<wgpu::Buffer>,
    co: wgpu::Buffer,
    cat: wgpu::Buffer,
    ctl_gate: wgpu::Buffer,
    gn: wgpu::Buffer,
    fg: wgpu::Buffer,
    q: wgpu::Buffer,
    qc: wgpu::Buffer,
    gate: wgpu::Buffer,
    attn: wgpu::Buffer,
    kraw: wgpu::Buffer,
    kconv: wgpu::Buffer,
    vraw: wgpu::Buffer,
    vconv: wgpu::Buffer,
    rrel: wgpu::Buffer,
    rc: wgpu::Buffer,
    sinks: wgpu::Buffer,
    kdyn: wgpu::Buffer,
    vdyn: wgpu::Buffer,
    wo_out: wgpu::Buffer,
    moe_logits: wgpu::Buffer,
    moe_route: wgpu::Buffer,
    moe_jobs: wgpu::Buffer,
    moe_jobs_dn: wgpu::Buffer,
    /// Last token's routed expert ids per layer (`[layer][max_topk]`), for next-token page-cache read-ahead.
    route_hist: wgpu::Buffer,
    staging_hist: wgpu::Buffer,
    /// Indirect dispatch records of the grouped `mul_mat_id` (gate/up at 0, down at 16).
    moe_args: wgpu::Buffer,
    attn_part: wgpu::Buffer,
    /// Split depth-mix scores (`[state][8]`) and per-workgroup norm partials (at [`MIX_PART_OFF`]).
    mixsp: wgpu::Buffer,
    /// Outputs of the packed decode projections, one per input group.
    pk: Vec<wgpu::Buffer>,
    moe_gu: wgpu::Buffer,
    moe_mid: wgpu::Buffer,
    moe_fd: wgpu::Buffer,
    moe_out: wgpu::Buffer,
    moe_cold: wgpu::Buffer,
    /// Next layer's router logits on this layer's FFN input, and the predicted route.
    moe_pred: wgpu::Buffer,
    moe_pred_xn: wgpu::Buffer,
    moe_pred_route: Vec<wgpu::Buffer>,
    staging_seg: wgpu::Buffer,
    blocks: wgpu::Buffer,
    bank: wgpu::Buffer,
    emb: wgpu::Buffer,
    emb1: wgpu::Buffer,
    tau: wgpu::Buffer,
    xf: wgpu::Buffer,
    logits_one: wgpu::Buffer,
    logits: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
    staging_kv: wgpu::Buffer,
    staging_conv: wgpu::Buffer,
}

/// Static sizes derived from the model description.
struct Dims {
    max_q: usize,
    max_kv: usize,
    max_rel: usize,
    max_nh: usize,
    max_dyn: usize,
    max_topk: usize,
    max_ff: usize,
    rank: usize,
    max_blocks: usize,
    max_bank: usize,
    kv_sum2: usize,
    conv_total: usize,
    /// Largest packed-projection output (floats) per input group.
    pk_floats: [usize; 3],
}

pub(crate) struct InklingGpuDecoder {
    desc: InkDesc,
    steps: Vec<Step>,
    /// Per layer: experts `0..hot` run on the GPU (`usize::MAX` = all of them).
    moe_hot: Vec<usize>,
    /// VRAM expert arenas of the split layers (which expert sits in which slot follows use).
    moe_cache: std::sync::Mutex<crate::gpu_decode::MoeCache>,
    dims: Dims,
    base: Pipes,
    ip: InkPipes,
    layers: Vec<LayerBufs>,
    packs: Vec<Option<LayerPack>>,
    pk_align: u64,
    /// Loop-controller weights stored as BF16 in the file, widened (exactly) to F32 once so the fused decode
    /// controller kernels, which read F32, apply to them too.
    ctrl_wide: HashMap<String, wgpu::Buffer>,
    loop_queries: Vec<wgpu::Buffer>,
    tok_norm: wgpu::Buffer,
    out_res_query: wgpu::Buffer,
    out_norm: wgpu::Buffer,
    dummy: Vec<wgpu::Buffer>,
    s: Scratch,
    params: wgpu::Buffer,
    seqs: HashMap<SeqId, GpuSeq>,
    conv_dims: Vec<usize>,
    chunk_cap: usize,
    wave_cap: usize,
    max_tokens: usize,
    /// GPU reduction of the last logits row (greedy argmax / sampling candidates); `None` when the
    /// vocabulary does not fit the sampler.
    sampler: Option<GpuSampler>,
    sample_req: Option<SampleReq>,
    sample_out: Option<SampleCandidates>,
}

fn rd_buf(device: &wgpu::Device, label: &str, floats: usize) -> wgpu::Buffer {
    scratch_buf(device, label, floats.max(4))
}

impl Scratch {
    fn allocate(device: &wgpu::Device, d: &InkDesc, dm: &Dims, m: usize, wave_cap: usize) -> Self {
        let h = d.hidden;
        let mh = m * h;
        let b = |label: &str, floats: usize| rd_buf(device, label, floats);
        Self {
            m_cap: m,
            t: (0..5).map(|_| b("ink_t", mh)).collect(),
            a: (0..3).map(|_| b("ink_a", mh)).collect(),
            mo: (0..4).map(|_| b("ink_mo", mh)).collect(),
            mg: (0..4).map(|_| b("ink_mg", if dm.rank > 0 { mh } else { 4 })).collect(),
            co: b("ink_co", mh),
            cat: b("ink_cat", if dm.rank > 0 { 2 * mh } else { 4 }),
            ctl_gate: b("ink_ctl_gate", m * dm.rank),
            gn: b("ink_gn", if dm.rank > 0 { mh } else { 4 }),
            fg: b("ink_fg", if dm.rank > 0 { mh } else { 4 }),
            q: b("ink_q", m * dm.max_q),
            qc: b("ink_qc", m * dm.max_q),
            gate: b("ink_gate", m * dm.max_q),
            attn: b("ink_attn", m * dm.max_q),
            kraw: b("ink_kraw", m * dm.max_kv),
            kconv: b("ink_kconv", m * dm.max_kv),
            vraw: b("ink_vraw", m * dm.max_kv),
            vconv: b("ink_vconv", m * dm.max_kv),
            rrel: b("ink_rrel", m * dm.max_rel),
            rc: b("ink_rc", m * dm.max_rel),
            sinks: b("ink_sinks", m * dm.max_nh),
            kdyn: b("ink_kdyn", m * dm.max_dyn),
            vdyn: b("ink_vdyn", m * dm.max_dyn),
            wo_out: b("ink_wo_out", mh),
            moe_logits: b("ink_moe_logits", m * d.n_experts),
            moe_route: b("ink_moe_route", m * dm.max_topk * 2),
            moe_jobs: b("ink_moe_jobs", m * dm.max_topk * crate::moe_shaders::MOE_JOB_STRIDE),
            mixsp: b("ink_mixsp", 2048),
            pk: dm.pk_floats.iter().map(|&n| b("ink_pk", n)).collect(),
            attn_part: b("ink_attn_part", dm.max_nh * ATTN_MAX_SPLITS * (d.head_dim + 2)),
            route_hist: b("ink_route_hist", d.layers.len() * dm.max_topk),
            staging_hist: staging_buf(device, "ink_staging_hist", d.layers.len() * dm.max_topk),
            moe_args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ink_moe_args"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            moe_jobs_dn: b("ink_moe_jobs_dn", m * dm.max_topk * crate::moe_shaders::MOE_JOB_STRIDE),
            moe_gu: b("ink_moe_gu", m * dm.max_topk * 2 * dm.max_ff),
            moe_mid: b("ink_moe_mid", m * dm.max_topk * dm.max_ff),
            moe_fd: b("ink_moe_fd", m * dm.max_topk * h),
            moe_out: b("ink_moe_out", mh),
            moe_cold: b("ink_moe_cold", mh),
            moe_pred: b("ink_moe_pred", PRED_ROWS * d.n_experts),
            moe_pred_xn: b("ink_moe_pred_xn", PRED_ROWS * h),
            moe_pred_route: (0..MAX_LEAD)
                .map(|_| b("ink_moe_pred_route", PRED_ROWS * 2 * pred_cands(dm.max_topk, d.n_experts).max(1)))
                .collect(),
            staging_seg: staging_buf(
                device,
                "ink_staging_seg",
                m * dm.max_topk * 2 + mh + MAX_LEAD * PRED_ROWS * 2 * pred_cands(dm.max_topk, d.n_experts).max(1),
            ),
            blocks: b("ink_blocks", dm.max_blocks.max(1) * mh),
            bank: b("ink_bank", dm.max_bank.max(1) * mh),
            emb: b("ink_emb", mh),
            emb1: b("ink_emb1", h),
            tau: b("ink_tau", m),
            xf: b("ink_xf", h),
            logits_one: b("ink_logits_one", d.vocab),
            logits: b("ink_logits", wave_cap * d.vocab),
            staging_logits: staging_buf(device, "ink_staging_logits", wave_cap * d.vocab),
            staging_kv: staging_buf(device, "ink_staging_kv", m * dm.kv_sum2),
            staging_conv: staging_buf(device, "ink_staging_conv", wave_cap * dm.conv_total),
        }
    }
}

fn check_buf_limit(bytes: usize, limit: u64, what: &str) -> Result<()> {
    if bytes as u64 > limit {
        bail!("Inkling GPU scratch {what} ({bytes} B) exceeds the adapter's max buffer ({limit} B)");
    }
    Ok(())
}

impl InklingGpuDecoder {
    /// Build the GPU-resident Inkling-2 graph when every weight it needs is resident in VRAM
    /// (all dense weights in `accel.weights`, every expert of every layer in a single-chunk bank).
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some()
            || std::env::var_os("TLLM_WGPU_NO_INKLING_GRAPH").is_some()
        {
            return None;
        }
        let desc = inner.ink_desc()?;
        let device = &accel.device;
        let h = desc.hidden;
        let hd = desc.head_dim;
        let past = desc.n_conv - 1;
        if hd > MAX_HEAD_DIM || desc.n_rel > MAX_REL || desc.n_experts > 1024 || h == 0 || past == 0 {
            tracing::info!("Inkling GPU graph disabled: unsupported head/relative/expert dimensions");
            return None;
        }
        let steps = schedule(&desc);
        let Some((max_blocks, max_bank)) = plan_blocks(&desc, &steps) else {
            tracing::info!("Inkling GPU graph disabled: looped core pushes no depth blocks");
            return None;
        };
        if max_blocks + 1 > MAX_MIX_STATES || max_bank + 1 > MAX_MIX_STATES {
            tracing::info!(max_blocks, "Inkling GPU graph disabled: too many depth-attention blocks");
            return None;
        }

        // Every dense weight must be resident, single-chunk (except the LM head) and kernel-aligned.
        let mut dense: Vec<(&InkWRef, bool)> = vec![(&desc.lm_head, true)];
        for l in &desc.layers {
            dense.extend([&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.sink_proj, &l.rel, &l.router].map(|w| (w, false)));
            dense.extend(l.k_conv_proj.iter().chain(l.v_conv_proj.iter()).map(|w| (w, false)));
        }
        for lp in &desc.loops {
            for w in lp.down.iter().chain(lp.gain.iter()).chain(lp.forget.iter()) {
                dense.push((w, false));
            }
        }
        for (w, is_head) in &dense {
            let Some(gw) = accel.weights.get(&w.name) else {
                tracing::info!(tensor = %w.name, "Inkling GPU graph disabled: weight not resident in VRAM");
                return None;
            };
            if !*is_head && gw.chunks.len() != 1 {
                tracing::info!(tensor = %w.name, "Inkling GPU graph disabled: chunked weight");
                return None;
            }
            accel.pipelines.matvec_pipeline(gw.ty)?;
            if !check_kquant_align(gw.ty, w.n_in) {
                return None;
            }
        }
        if desc.lm_head.n_in != h || desc.lm_head.n_out != desc.vocab {
            return None;
        }
        let mut moe_hot: Vec<usize> = Vec::with_capacity(desc.layers.len());
        for l in &desc.layers {
            let (n_qh, n_kvh) = (l.n_head, l.n_head_kv);
            let (q_dim, kv_dim) = (n_qh * hd, n_kvh * hd);
            let dyn_ok = l.is_swa
                || (l.k_conv_proj.as_ref().is_some_and(|w| w.n_out == desc.n_conv * n_kvh)
                    && l.v_conv_proj.as_ref().is_some_and(|w| w.n_out == desc.n_conv * n_kvh));
            let norms_ok = if l.is_swa {
                l.attn_norm.as_ref().is_some_and(|n| n.len() >= h)
            } else {
                [&l.q_inp_norm, &l.k_inp_norm, &l.v_inp_norm].iter().all(|n| n.as_ref().is_some_and(|n| n.len() >= h))
            };
            let shapes_ok = n_kvh > 0
                && n_qh > 0
                && l.wq.n_out == q_dim
                && l.wk.n_out == kv_dim
                && l.wv.n_out == kv_dim
                && l.wo.n_in == q_dim
                && l.wo.n_out == h
                && l.w_gate.n_out == q_dim
                && l.sink_proj.n_out == n_qh
                && l.rel.n_out == n_qh * desc.n_rel
                && l.q_clip.len() >= q_dim
                && l.rel_clip.len() >= n_qh * desc.n_rel
                && l.rel_bias.len() >= l.n_extent * desc.n_rel
                && l.k_conv.len() >= kv_dim * desc.n_conv
                && l.v_conv.len() >= kv_dim * desc.n_conv
                && l.attn_post_conv.len() >= h * desc.n_conv
                && l.ffn_post_conv.len() >= h * desc.n_conv
                && l.ffn_res_query.len() >= h
                && l.ffn_norm.len() >= h
                && l.attn_res_query.as_ref().is_none_or(|q| q.len() >= if l.is_swa { h } else { 3 * h })
                && l.router.n_out == desc.n_experts
                && l.router_bias.as_ref().is_none_or(|b| b.len() >= desc.n_experts)
                && l.top_k <= desc.n_experts;
            if !(dyn_ok && norms_ok && shapes_ok) {
                tracing::info!("Inkling GPU graph disabled: unexpected tensor shapes");
                return None;
            }
            // Experts `0..hot` run in the GPU graph; the rest are computed on the CPU (split layer).
            let mut hot = desc.n_experts;
            for name in [&l.gate_up, &l.down] {
                hot = match accel.expert_banks.get(name) {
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
            if hot > 0 {
                let (gu, dn) = (&accel.expert_banks[&l.gate_up], &accel.expert_banks[&l.down]);
                if gu.n_out != 2 * l.n_ff || dn.n_in != l.n_ff || dn.n_out != h || gu.n_in != h {
                    hot = 0;
                }
            }
            if hot >= desc.n_experts {
                moe_hot.push(usize::MAX);
            } else {
                tracing::info!(
                    resident = hot,
                    total = desc.n_experts,
                    "Inkling MoE layer split: non-resident experts on CPU"
                );
                moe_hot.push(hot);
            }
        }
        for lp in &desc.loops {
            if lp.msg_query.len() < 4 * h {
                return None;
            }
            for j in 0..4 {
                if lp.down[j].n_in != 2 * h || lp.gain[j].n_out != h || lp.forget[j].n_out != h {
                    return None;
                }
            }
        }
        if desc.slot_kv_dims.len() != desc.n_slots || desc.output_res_query.len() < h || desc.tok_norm.len() < h {
            return None;
        }

        let max_of = |f: &dyn Fn(&crate::cpu::InkLayerDesc) -> usize| desc.layers.iter().map(f).max().unwrap_or(0);
        let rank = desc.loops.first().map_or(0, |l| l.down[0].n_out);
        let rank = desc.loops.iter().flat_map(|l| l.down.iter()).map(|w| w.n_out).max().unwrap_or(rank);
        let conv_dims: Vec<usize> = desc.slot_kv_dims.iter().map(|&kv| past * (2 * kv + 2 * h)).collect();
        let (packs, pk_floats, pk_align) = build_packs(inner, accel, &desc);
        let ctrl_wide = build_ctrl_wide(inner, accel, &desc);
        tracing::info!(
            packed = packs.iter().flatten().count(),
            layers = packs.len(),
            "Inkling packed decode projections"
        );
        #[cfg(test)]
        eprintln!("INK_PACKED_LAYERS {}/{}", packs.iter().flatten().count(), packs.len());
        let dims = Dims {
            pk_floats,
            max_q: max_of(&|l| l.n_head * hd).max(1),
            max_kv: max_of(&|l| l.n_head_kv * hd).max(1),
            max_rel: max_of(&|l| l.n_head * desc.n_rel).max(1),
            max_nh: max_of(&|l| l.n_head).max(1),
            max_dyn: max_of(&|l| desc.n_conv * l.n_head_kv).max(1),
            max_topk: max_of(&|l| l.top_k).max(1),
            max_ff: max_of(&|l| l.n_ff).max(1),
            rank,
            max_blocks,
            max_bank,
            kv_sum2: desc.slot_kv_dims.iter().map(|d| 2 * d).sum(),
            conv_total: conv_dims.iter().sum(),
        };
        if conv_dims.iter().any(|&c| (c * 4) as u64 > accel.max_single_buf) {
            return None;
        }
        // Chunk length: bounded by the depth-block arenas, the K/V readback staging and the MoE scratch.
        let arena_per_tok = ((dims.max_blocks + dims.max_bank).max(1) * h * 4) as u64;
        let mut chunk_cap =
            ((ARENA_BUDGET_BYTES / arena_per_tok) as usize).clamp(1, crate::gpu_decode::prefill_chunk());
        let lim = accel.max_single_buf as usize;
        let per_tok_max = [
            dims.max_blocks.max(1) * h * 4,
            dims.max_bank.max(1) * h * 4,
            dims.kv_sum2 * 4,
            dims.max_topk * 2 * dims.max_ff * 4,
            dims.max_topk * h * 4,
            desc.n_experts * 4,
        ]
        .into_iter()
        .max()
        .unwrap_or(4);
        chunk_cap = chunk_cap.min((lim / per_tok_max.max(1)).max(1));
        if (desc.vocab * 4) > lim {
            return None;
        }
        let wave_cap = (((64usize << 20) / (dims.conv_total.max(1) * 4)).clamp(1, MAX_WAVE_TOKENS))
            .min(chunk_cap)
            .min((lim / (desc.vocab * 4)).max(1))
            .min((lim / (dims.conv_total.max(1) * 4)).max(1));

        let widest_kv = dims.max_kv.max(1);
        let max_tokens = (accel.max_single_buf as usize / (widest_kv * 4)).max(1);

        let fb = |label: &str, v: &[f32]| f32_buf(device, label, v);
        let layers = desc
            .layers
            .iter()
            .map(|l| LayerBufs {
                q_clip: fb("ink_q_clip", &l.q_clip),
                rel_bias: fb("ink_rel_bias", &l.rel_bias),
                rel_clip: fb("ink_rel_clip", &l.rel_clip),
                k_conv: fb("ink_k_conv", &l.k_conv),
                v_conv: fb("ink_v_conv", &l.v_conv),
                attn_post_conv: fb("ink_attn_post_conv", &l.attn_post_conv),
                ffn_post_conv: fb("ink_ffn_post_conv", &l.ffn_post_conv),
                attn_norm: l.attn_norm.as_ref().map(|v| fb("ink_attn_norm", v)),
                qkv_norm: match (&l.q_inp_norm, &l.k_inp_norm, &l.v_inp_norm) {
                    (Some(q), Some(k), Some(v)) => {
                        let cat: Vec<f32> = [q, k, v].iter().flat_map(|n| n[..h].iter().copied()).collect();
                        Some(fb("ink_qkv_norm", &cat))
                    }
                    _ => None,
                },
                q_inp_norm: l.q_inp_norm.as_ref().map(|v| fb("ink_q_inp_norm", v)),
                k_inp_norm: l.k_inp_norm.as_ref().map(|v| fb("ink_k_inp_norm", v)),
                v_inp_norm: l.v_inp_norm.as_ref().map(|v| fb("ink_v_inp_norm", v)),
                attn_res_query: l.attn_res_query.as_ref().map(|v| fb("ink_attn_res_query", v)),
                ffn_res_query: fb("ink_ffn_res_query", &l.ffn_res_query),
                ffn_norm: fb("ink_ffn_norm", &l.ffn_norm),
                router_bias: l.router_bias.as_ref().map(|v| fb("ink_router_bias", v)),
            })
            .collect();
        let loop_queries = desc.loops.iter().map(|l| fb("ink_msg_query", &l.msg_query)).collect();
        let tok_norm = fb("ink_tok_norm", &desc.tok_norm);
        let out_res_query = fb("ink_out_res_query", &desc.output_res_query);
        let out_norm = fb("ink_out_norm", &desc.output_norm);
        let dummy = (0..4).map(|_| fb("ink_dummy", &[0.0; 4])).collect();
        let s = Scratch::allocate(device, &desc, &dims, 1, 1);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ink_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let moe_cache = std::sync::Mutex::new(crate::gpu_decode::MoeCache::new(
            moe_hot
                .iter()
                .enumerate()
                .map(|(il, &h)| (h != usize::MAX).then(|| (desc.n_experts, h, desc.layers[il].top_k))),
        ));
        Some(Self {
            steps,
            moe_cache,
            moe_hot,
            dims,
            base: Pipes::new(device),
            ip: InkPipes::new(device, &accel.pipelines),
            layers,
            packs,
            pk_align,
            ctrl_wide,
            loop_queries,
            tok_norm,
            out_res_query,
            out_norm,
            dummy,
            s,
            params,
            seqs: HashMap::new(),
            conv_dims,
            chunk_cap,
            wave_cap,
            max_tokens,
            sampler: GpuSampler::supports(desc.vocab_unpadded, accel.max_single_buf)
                .then(|| GpuSampler::new(device, desc.vocab_unpadded)),
            sample_req: None,
            sample_out: None,
            desc,
        })
    }

    /// Number of MoE layers whose non-resident experts run on the CPU.
    pub(crate) fn expert_arena_stats(&self) -> crate::gpu_decode::ExpertArenaStats {
        self.moe_cache.lock().map(|g| g.stats).unwrap_or_default()
    }

    /// Whether single-row decode steps can be reduced on the GPU.
    pub(crate) fn can_sample(&self) -> bool {
        self.sampler.is_some()
    }

    /// Ask the next single-row chunk to reduce its logits row on the GPU; [`Self::take_sample_result`]
    /// returns the reduction (the row stays on the device for [`Self::read_logits_row`]).
    pub(crate) fn set_sample_request(&mut self, req: Option<SampleReq>) {
        self.sample_req = req;
        self.sample_out = None;
    }

    pub(crate) fn take_sample_result(&mut self) -> Option<SampleCandidates> {
        self.sample_req = None;
        self.sample_out.take()
    }

    /// The last chunk's logits row (still on the device after a GPU-sampled step): the fallback for
    /// requests whose candidates are not enough. `vocab_unpadded` wide, like the full path.
    pub(crate) fn read_logits_row(&self, accel: &WgpuAccel) -> Result<Vec<f32>> {
        let n = self.desc.vocab_unpadded;
        let mut enc =
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ink_logits_row") });
        enc.copy_buffer_to_buffer(&self.s.logits, 0, &self.s.staging_logits, 0, (n * 4) as u64);
        accel.queue.submit(Some(enc.finish()));
        Ok(read_staging(&accel.device, &[(&self.s.staging_logits, n)])?.remove(0))
    }

    pub(crate) fn split_layers(&self) -> usize {
        self.moe_hot.iter().filter(|&&h| h != usize::MAX).count()
    }

    /// Fewest resident expert slots among the split layers (0 when nothing is split).
    pub(crate) fn arena_slots(&self) -> usize {
        self.moe_hot.iter().copied().filter(|&h| h != usize::MAX).min().unwrap_or(0)
    }

    /// `(split layers, fewest resident experts among them)`.
    #[cfg(test)]
    pub(crate) fn moe_split_stats(&self) -> (usize, usize) {
        let hot: Vec<usize> = self.moe_hot.iter().copied().filter(|&h| h != usize::MAX).collect();
        (hot.len(), hot.iter().copied().min().unwrap_or(0))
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
        }
    }

    fn ensure_scratch(&mut self, accel: &WgpuAccel, m: usize) -> Result<()> {
        if self.s.m_cap >= m {
            return Ok(());
        }
        let new_m = m.next_power_of_two().min(self.chunk_cap.max(m));
        let d = &self.desc;
        let dm = &self.dims;
        let lim = accel.max_single_buf;
        check_buf_limit(new_m * dm.kv_sum2 * 4, lim, "kv staging")?;
        check_buf_limit(dm.max_blocks.max(1) * new_m * d.hidden * 4, lim, "block arena")?;
        check_buf_limit(dm.max_bank.max(1) * new_m * d.hidden * 4, lim, "bank arena")?;
        check_buf_limit(new_m * dm.max_topk * 2 * dm.max_ff * 4, lim, "moe gate_up")?;
        self.s = Scratch::allocate(&accel.device, &self.desc, &self.dims, new_m, self.wave_cap);
        Ok(())
    }

    fn ensure_seq(&mut self, accel: &WgpuAccel, seq: SeqId, need: usize) -> Result<()> {
        if need > self.max_tokens {
            bail!("context {need} exceeds the GPU KV buffer limit ({} tokens)", self.max_tokens);
        }
        let device = &accel.device;
        let conv_dims = &self.conv_dims;
        let entry = self.seqs.entry(seq).or_insert_with(|| GpuSeq {
            k: vec![],
            v: vec![],
            conv: conv_dims.iter().map(|&cd| scratch_buf(device, "ink_conv_state", cd)).collect(),
            conv_dirty: true,
            cap: 0,
            len: 0,
            ring: vec![],
            ring_tag: vec![None; CONV_RING],
            ckpt: vec![],
            tokens: vec![],
        });
        if entry.cap >= need {
            return Ok(());
        }
        let kv_dims = &self.desc.slot_kv_dims;
        let new_cap = need.next_power_of_two().max(512).min(self.max_tokens);
        let mk = |d: usize, label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((new_cap * d * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let nk: Vec<wgpu::Buffer> = kv_dims.iter().map(|&d| mk(d, "ink_kcache")).collect();
        let nv: Vec<wgpu::Buffer> = kv_dims.iter().map(|&d| mk(d, "ink_vcache")).collect();
        if entry.len > 0 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ink_kv_grow") });
            for (slot, &d) in kv_dims.iter().enumerate() {
                let bytes = (entry.len * d * 4) as u64;
                enc.copy_buffer_to_buffer(&entry.k[slot], 0, &nk[slot], 0, bytes);
                enc.copy_buffer_to_buffer(&entry.v[slot], 0, &nv[slot], 0, bytes);
            }
            crate::profile::submit(&accel.queue, enc.finish());
        }
        entry.k = nk;
        entry.v = nv;
        entry.cap = new_cap;
        Ok(())
    }

    /// Forward `tokens` on the GPU. Returns the logit rows (`vocab_unpadded` wide): the last token's
    /// row for `need_logits && !all_logits`, or one row per token for `all_logits` (verify).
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
    ) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        let per_token = all_logits && need_logits && tokens.len() > 1;
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let cap = if per_token { self.wave_cap } else { self.chunk_cap };
            let n = (tokens.len() - off).min(cap);
            let is_last = off + n == tokens.len();
            let (rows, consumed) = self.run_chunk(
                inner,
                accel,
                seq,
                &tokens[off..off + n],
                start_pos + off,
                need_logits && (per_token || is_last),
                per_token,
            )?;
            out.extend(rows);
            off += consumed;
        }
        Ok(out)
    }

    /// Records and runs one submission; returns `(logit rows, tokens consumed)` (a verify wave may
    /// consume fewer than offered tokens when the parameter ring is exhausted).
    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &mut self,
        inner: &mut CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        per_token: bool,
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        let n = tokens.len();
        self.moe_cache.lock().unwrap_or_else(|e| e.into_inner()).stats.tokens += n as u64;
        let sample_req =
            if need_logits && !per_token && n == 1 && self.sampler.is_some() { self.sample_req.take() } else { None };
        // A plain decode step: the host conv mirror is not refreshed (3.8 MB readback + snapshot clone per token was
        // ~3 ms of the ~19 ms step); a GPU ring of snapshots serves rollback instead.
        let decode_fast = n == 1 && !per_token;
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        let mut emb = inner.ink_begin_batch(seq, tokens, start_pos)?;
        self.ensure_scratch(accel, n)?;
        self.ensure_seq(accel, seq, start_pos + n)?;
        let queue = &accel.queue;
        let device = &accel.device;
        let mut ring_restored = false;
        let mut replay_from: Option<usize> = None;
        {
            let host_valid = inner.ink_host_recurrent_valid(seq);
            let gs = self.seqs.get_mut(&seq).unwrap();
            let need_conv_sync = gs.conv_dirty || gs.len != start_pos;
            gs.len = gs.len.min(start_pos);
            if need_conv_sync {
                // Rolling back to a position whose conv state is still in the GPU ring / checkpoints: restore it
                // GPU-side. Otherwise use the host copy if it is valid at this position; otherwise replay the stored
                // tokens from the nearest earlier state (never a stale host copy).
                let find = |gs: &GpuSeq, pos: usize| -> Option<usize> {
                    if pos == 0 {
                        return None;
                    }
                    gs.ring_tag.iter().position(|&t| t == Some(pos))
                };
                let restore = |gs: &GpuSeq, src: &wgpu::Buffer| {
                    let mut enc0 = device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ink_conv_restore") });
                    let mut coff = 0usize;
                    for (sl, &cd) in self.conv_dims.iter().enumerate() {
                        enc0.copy_buffer_to_buffer(src, (coff * 4) as u64, &gs.conv[sl], 0, (cd * 4) as u64);
                        coff += cd;
                    }
                    queue.submit(Some(enc0.finish()));
                };
                if let Some(i) = find(gs, start_pos) {
                    restore(gs, &gs.ring[i]);
                    ring_restored = true;
                } else if let Some((_, b)) = gs.ckpt.iter().find(|(t, _)| *t == start_pos && start_pos > 0) {
                    restore(gs, b);
                    ring_restored = true;
                } else if !host_valid && start_pos > 0 {
                    // Nearest earlier state: the newest ring/checkpoint entry below `start_pos`, else position 0.
                    let ring_best = gs.ring_tag.iter().flatten().copied().filter(|&t| t < start_pos).max();
                    let ck_best = gs.ckpt.iter().map(|(t, _)| *t).filter(|&t| t < start_pos).max();
                    let base = ring_best.max(ck_best).unwrap_or(0);
                    if gs.tokens.len() < start_pos {
                        bail!("Inkling rollback to {start_pos} has no valid conv state and no token history to replay");
                    }
                    if base > 0 {
                        if let Some(i) = find(gs, base) {
                            restore(gs, &gs.ring[i]);
                        } else if let Some((_, b)) = gs.ckpt.iter().find(|(t, _)| *t == base) {
                            restore(gs, b);
                        }
                        gs.conv_dirty = false;
                    }
                    replay_from = Some(base);
                }
                if ring_restored {
                    gs.conv_dirty = false;
                }
                gs.ring_tag.iter_mut().for_each(|t| {
                    if t.is_some_and(|t| t > start_pos) {
                        *t = None;
                    }
                });
                gs.ckpt.retain(|(t, _)| *t <= start_pos);
            }
            if decode_fast
                && (start_pos + 1).is_multiple_of(CKPT_EVERY)
                && !gs.ckpt.iter().any(|(t, _)| *t == start_pos + 1)
            {
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ink_conv_ckpt"),
                    size: (self.dims.conv_total * 4) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                if gs.ckpt.len() >= CKPT_MAX {
                    let oldest = gs.ckpt.iter().enumerate().min_by_key(|(_, (t, _))| *t).map(|(i, _)| i).unwrap();
                    gs.ckpt.remove(oldest);
                }
                gs.ckpt.push((start_pos + 1, buf));
            }
            if decode_fast && gs.ring.is_empty() {
                gs.ring = (0..CONV_RING)
                    .map(|_| {
                        device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("ink_conv_ring"),
                            size: (self.dims.conv_total * 4) as u64,
                            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                            mapped_at_creation: false,
                        })
                    })
                    .collect();
            }
            if gs.len < start_pos {
                for (slot, &d) in self.desc.slot_kv_dims.iter().enumerate() {
                    let (k, v) = inner
                        .ink_kv_range(seq, slot, gs.len, start_pos)
                        .context("host KV cache missing for GPU mirror")?;
                    queue.write_buffer(&gs.k[slot], (gs.len * d * 4) as u64, bytemuck::cast_slice(k));
                    queue.write_buffer(&gs.v[slot], (gs.len * d * 4) as u64, bytemuck::cast_slice(v));
                }
                gs.len = start_pos;
            }
            if need_conv_sync && !ring_restored && replay_from.is_none_or(|b| b == 0) {
                for (slot, buf) in gs.conv.iter().enumerate() {
                    if let Some(host) = inner.ink_conv_state(seq, slot) {
                        queue.write_buffer(buf, 0, bytemuck::cast_slice(host));
                    }
                }
                gs.conv_dirty = false;
            }
        }
        if let Some(base) = replay_from {
            // Deep rollback: re-run the stored tokens `base..start_pos` from the restored state at `base`
            // (rewrites identical K/V rows and the conv state of `start_pos`), then continue.
            let toks: Vec<u32> = self.seqs[&seq].tokens[base..start_pos].to_vec();
            {
                let gs = self.seqs.get_mut(&seq).unwrap();
                gs.len = base;
                gs.conv_dirty = false;
            }
            let mut p = base;
            for chunk in toks.chunks(self.chunk_cap.max(1)) {
                self.run_chunk(inner, accel, seq, chunk, p, false, false)?;
                p += chunk.len();
            }
            // The replay left the host cache at `start_pos` with shrunk K/V vectors: size them for this step again.
            emb = inner.ink_begin_batch(seq, tokens, start_pos)?;
        }
        let tau: Vec<f32> = (0..n)
            .map(|ti| {
                let p = (start_pos + ti + 1) as f32;
                let ratio = (p / self.desc.log_scale_floor.max(1e-6)).max(1.0);
                1.0 + self.desc.log_scale_alpha * ratio.ln()
            })
            .collect();
        queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
        queue.write_buffer(&self.s.tau, 0, bytemuck::cast_slice(&tau));
        drop(book);

        let s = &self.s;
        let gs = self.seqs.get(&seq).unwrap();
        let max_wg = accel.pipelines.max_workgroups_per_dim;
        let conv_total = self.dims.conv_total;
        let vocab = self.desc.vocab;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ink_forward") });
        // `TLLM_WGPU_PROFILE=kernels`: one timestamped pass per dispatch (only for graphs without host turns).
        let mut timer = if self.moe_hot.iter().all(|&h| h == usize::MAX) {
            crate::profile::GpuTimer::new(device, queue, self.kernel_names(accel))
        } else {
            None
        };
        let mut slot_used = 0usize;
        let mut consumed = n;
        let mut graph_slots = 0usize;
        if per_token {
            consumed = 0;
            for j in 0..n {
                if j > 0 && slot_used + graph_slots + 8 > PARAM_SLOTS {
                    break;
                }
                let before = slot_used;
                {
                    let args = GraphArgs {
                        m: 1,
                        tok_off: j,
                        pos0: start_pos + j,
                        logits_row: need_logits.then_some(j),
                        from_row: true,
                    };
                    slot_used = self.record_graph(accel, inner, &mut enc, slot_used, gs, &args, &mut timer)?;
                }
                graph_slots = slot_used - before;
                for (sl, &cd) in self.conv_dims.iter().enumerate() {
                    let coff: usize = self.conv_dims[..sl].iter().sum();
                    enc.copy_buffer_to_buffer(
                        &gs.conv[sl],
                        0,
                        &s.staging_conv,
                        ((j * conv_total + coff) * 4) as u64,
                        (cd * 4) as u64,
                    );
                }
                consumed = j + 1;
            }
        } else {
            {
                let args = GraphArgs {
                    m: n,
                    tok_off: 0,
                    pos0: start_pos,
                    logits_row: need_logits.then_some(0),
                    from_row: false,
                };
                slot_used = self.record_graph(accel, inner, &mut enc, 0, gs, &args, &mut timer)?;
            }
            let mut coff = 0usize;
            let ring_i = (start_pos + 1) % CONV_RING;
            for (sl, &cd) in self.conv_dims.iter().enumerate() {
                if decode_fast {
                    enc.copy_buffer_to_buffer(&gs.conv[sl], 0, &gs.ring[ring_i], (coff * 4) as u64, (cd * 4) as u64);
                    if let Some((_, ck)) = gs.ckpt.iter().find(|(t, _)| *t == start_pos + 1) {
                        enc.copy_buffer_to_buffer(&gs.conv[sl], 0, ck, (coff * 4) as u64, (cd * 4) as u64);
                    }
                } else {
                    enc.copy_buffer_to_buffer(&gs.conv[sl], 0, &s.staging_conv, (coff * 4) as u64, (cd * 4) as u64);
                }
                coff += cd;
            }
        }
        let n_rows = if need_logits {
            if per_token {
                consumed
            } else {
                1
            }
        } else {
            0
        };
        if n_rows > 0 && ((self.desc.logit_scale - 1.0).abs() > f32::EPSILON || self.desc.final_softcap > 0.0) {
            // Separate tiny pass for the logit scale / softcap over all produced rows.
            let pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ink_logit_fix"),
                    timestamp_writes: None,
                })
                .forget_lifetime();
            let mut r = Rec {
                device,
                queue,
                params: &self.params,
                pass: Some(pass),
                slot: slot_used,
                max_wg,
                enc: None,
                timer: None,
            };
            let len = n_rows * vocab;
            let g = r.elem_groups(len);
            let prm =
                ScaleParams { len: len as u32, wg_x: g.0, scale: self.desc.logit_scale, cap: self.desc.final_softcap };
            r.dispatch(
                &self.base.scale_softcap,
                &self.base.l_rw,
                &[&s.logits],
                bytemuck::bytes_of(&prm),
                (g.0, g.1, 1),
            )?;
        }
        if let (Some(req), Some(sampler)) = (&sample_req, &self.sampler) {
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ink_sample"), timestamp_writes: None })
                .forget_lifetime();
            sampler.encode(device, queue, &mut pass, &s.logits, req);
        }
        let kv_floats = consumed * self.dims.kv_sum2;
        let mut off = 0u64;
        for (slot, &d) in self.desc.slot_kv_dims.iter().enumerate() {
            let bytes = (consumed * d * 4) as u64;
            let src = (start_pos * d * 4) as u64;
            enc.copy_buffer_to_buffer(&gs.k[slot], src, &s.staging_kv, off, bytes);
            enc.copy_buffer_to_buffer(&gs.v[slot], src, &s.staging_kv, off + bytes, bytes);
            off += 2 * bytes;
        }
        let n_rows = if sample_req.is_some() { 0 } else { n_rows };
        if n_rows > 0 {
            enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (n_rows * vocab * 4) as u64);
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            sampler.copy_out(&mut enc);
        }
        // Decode on a mapped (no-copy) GGUF: bring back which experts each layer used so their pages can be read
        // ahead for the next token (the GPU pages them in from the SSD as it touches them otherwise).
        let want_hist = n == 1
            && !per_token
            && (accel.file_views.as_ref().is_some_and(|f| f.no_copy)
                || std::env::var_os("TLLM_WGPU_INK_PREFETCH").is_some_and(|v| v != "0"));
        if want_hist {
            let bytes = (self.desc.layers.len() * self.dims.max_topk * 4) as u64;
            enc.copy_buffer_to_buffer(&s.route_hist, 0, &s.staging_hist, 0, bytes);
        }
        let prof_buf = timer.as_ref().and_then(|t| t.resolve(device, &mut enc));
        crate::profile::submit(queue, enc.finish());
        let (stx, srx) = std::sync::mpsc::channel();
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            sampler.map_async(move |res| {
                let _ = stx.send(res);
            });
        }

        let n_snaps = if decode_fast {
            0
        } else if per_token {
            consumed
        } else {
            1
        };
        let mut reads: Vec<(&wgpu::Buffer, usize)> =
            vec![(&s.staging_kv, kv_floats), (&s.staging_conv, n_snaps * conv_total)];
        if n_rows > 0 {
            reads.push((&s.staging_logits, n_rows * vocab));
        }
        if want_hist {
            reads.push((&s.staging_hist, self.desc.layers.len() * self.dims.max_topk));
        }
        let mut res = read_staging(device, &reads)?.into_iter();
        if let (Some(t), Some(buf)) = (timer.take(), prof_buf) {
            t.collect(device, &buf);
        }
        let kv_rows = res.next().unwrap();
        let conv_rows = res.next().unwrap();
        let logits = if n_rows > 0 { res.next() } else { None };
        if want_hist {
            if let Some(hist) = res.next() {
                self.prefetch_routed(inner, accel, &hist);
            }
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            srx.recv().context("wgpu map channel closed")?.context("mapping sample record")?;
            self.sample_out = Some(sampler.finish_read());
        }

        let _book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        inner.ink_store_kv(seq, start_pos, consumed, &kv_rows);
        if decode_fast {
            inner.ink_advance_gpu_only(seq, start_pos + 1);
            let gs = self.seqs.get_mut(&seq).unwrap();
            gs.ring_tag[(start_pos + 1) % CONV_RING] = Some(start_pos + 1);
        }
        for j in 0..n_snaps {
            let len = if per_token { start_pos + j + 1 } else { start_pos + consumed };
            inner.ink_commit_conv(seq, len, &conv_rows[j * conv_total..(j + 1) * conv_total]);
        }
        {
            let gs = self.seqs.get_mut(&seq).unwrap();
            gs.len = start_pos + consumed;
            if gs.tokens.len() >= start_pos {
                gs.tokens.truncate(start_pos);
                gs.tokens.extend_from_slice(&tokens[..consumed]);
            }
        }
        let rows = logits
            .map(|raw| raw.chunks_exact(vocab).map(|c| c[..self.desc.vocab_unpadded].to_vec()).collect())
            .unwrap_or_default();
        Ok((rows, consumed))
    }

    /// Start OS read-ahead of the experts the last token routed to, layer by layer in execution order: consecutive
    /// tokens reuse many experts, so the next token's pages are (mostly) already in flight when its GPU graph
    /// reaches them (Strata / LocalMaxxer style temporal prediction; llama.cpp relies on plain mmap faults here).
    fn prefetch_routed(&self, inner: &CpuGgufBackend, accel: &WgpuAccel, hist: &[f32]) {
        let max_topk = self.dims.max_topk;
        for (il, l) in self.desc.layers.iter().enumerate() {
            if self.moe_hot[il] != usize::MAX {
                continue;
            }
            for name in [&l.gate_up, &l.down] {
                let (Some(bank), Ok(t)) = (accel.expert_banks.get(name), inner.gguf.tensor(name)) else {
                    continue;
                };
                let eb = bank.ty.bytes_for(bank.n_in as u64) * bank.n_out;
                for k in 0..l.top_k.min(max_topk) {
                    let e = hist[il * max_topk + k].to_bits() as usize;
                    if e < self.desc.n_experts {
                        inner.gguf.prefetch(t, e * eb, eb);
                    }
                }
            }
        }
    }

    /// Pipeline-address -> `group/kernel` names for `TLLM_WGPU_PROFILE=kernels`.
    fn kernel_names(&self, accel: &WgpuAccel) -> HashMap<usize, String> {
        let mut out = HashMap::new();
        self.base.names(&mut out);
        crate::gpu_decode::base_kernel_names(&accel.pipelines, &mut out);
        let ip = &self.ip;
        if let Some(p) = &ip.headnorm4 {
            out.insert(p as *const wgpu::ComputePipeline as usize, "norm/headnorm4".to_owned());
        }
        if let Some(p) = &ip.q8 {
            out.insert(p as *const wgpu::ComputePipeline as usize, "matvec/Q8_0_pair".to_owned());
        }
        for (p, n) in [
            (&ip.mix, "depth/mix"),
            (&ip.mix_score, "depth/mix_score"),
            (&ip.mix_out, "depth/mix_out"),
            (&ip.mix_norm, "depth/mix_norm"),
            (&ip.conv, "conv/ink_conv"),
            (&ip.headnorm, "norm/headnorm"),
            (&ip.attn, "attn/ink_attn"),
            (&ip.attn_split, "attn/split_kv"),
            (&ip.attn_gqa, "attn/gqa_split"),
            (&ip.attn_combine, "attn/split_combine"),
            (&ip.ctrl_cat, "ctrl/cat"),
            (&ip.ctrl_apply_rms, "ctrl/apply_rms"),
            (&ip.ctrl_down, "ctrl/down_fused"),
            (&ip.ctrl_gf, "ctrl/gain_forget"),
            (&ip.route, "moe/route_fused"),
            (&ip.group_jobs, "moe/group_jobs"),
        ] {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        }
        if let Some(p) = accel.pipelines.moe.mul_mat_id_decode_pipeline(GgmlType::NVFP4, 64) {
            out.insert(p as *const wgpu::ComputePipeline as usize, "moe/mul_mat_id_NVFP4_decode".to_owned());
        }
        out
    }

    /// Record the whole graph of `a.m` tokens into `r`'s compute pass; returns the parameter slots used.
    #[allow(clippy::too_many_arguments)]
    fn record_graph(
        &self,
        accel: &WgpuAccel,
        inner: &mut CpuGgufBackend,
        enc: &mut wgpu::CommandEncoder,
        slot_start: usize,
        gs: &GpuSeq,
        a: &GraphArgs,
        timer: &mut Option<crate::profile::GpuTimer>,
    ) -> Result<usize> {
        let _rec = crate::profile::scope(crate::profile::Bucket::Record);
        let pass = enc
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ink_graph"), timestamp_writes: None })
            .forget_lifetime();
        let mut r = Rec {
            device: &accel.device,
            queue: &accel.queue,
            params: &self.params,
            pass: Some(pass),
            slot: slot_start,
            max_wg: accel.pipelines.max_workgroups_per_dim,
            enc: None,
            timer: None,
        };
        if let Some(t) = timer.take() {
            // The timer opens a fresh timestamped pass per dispatch, so the recorder owns the encoder.
            let fresh =
                accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ink_idle") });
            r.enc = Some(std::mem::replace(enc, fresh));
            r.timer = Some(t);
        }
        let mut gb = Gb { d: self, accel, r, enc, inner, m: a.m, pos0: a.pos0, tok_off: a.tok_off };
        gb.run(gs, a)?;
        let slot = gb.r.slot;
        gb.r.pass = None;
        let back = gb.r.enc.take();
        *timer = gb.r.timer.take();
        if let Some(e) = back {
            *gb.enc = e;
        }
        crate::profile::note_dispatches(slot.saturating_sub(slot_start));
        Ok(slot)
    }
}

struct GraphArgs {
    m: usize,
    tok_off: usize,
    pos0: usize,
    /// Output row in `logits` when this graph produces logits (the last token's row).
    logits_row: Option<usize>,
    /// Embedding input is row `tok_off` of `emb` (per-token graph) rather than all `m` rows.
    from_row: bool,
}

fn read_staging(device: &wgpu::Device, bufs: &[(&wgpu::Buffer, usize)]) -> Result<Vec<Vec<f32>>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut pending = 0usize;
    for (i, (b, floats)) in bufs.iter().enumerate() {
        if *floats == 0 {
            continue;
        }
        let tx = tx.clone();
        b.slice(..(*floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send((i, res));
        });
        pending += 1;
    }
    crate::profile::wait(device);
    for _ in 0..pending {
        let (i, res) = rx.recv().context("wgpu map channel closed")?;
        res.with_context(|| format!("mapping inkling readback {i}"))?;
    }
    let mut out = Vec::with_capacity(bufs.len());
    for (b, floats) in bufs {
        if *floats == 0 {
            out.push(Vec::new());
            continue;
        }
        let v: Vec<f32> = bytemuck::cast_slice(&b.slice(..(*floats * 4) as u64).get_mapped_range()).to_vec();
        b.unmap();
        out.push(v);
    }
    Ok(out)
}

/// Mutable per-graph bookkeeping that mirrors the CPU control flow (block history, looped passes).
struct GState {
    nblocks: usize,
    prelude: usize,
    prelude_n: usize,
    bank_n: usize,
    bank_out: usize,
}

/// Graph builder: owns the dispatch recorder and the per-graph token count.
struct Gb<'a, 'r> {
    d: &'a InklingGpuDecoder,
    accel: &'a WgpuAccel,
    r: Rec<'r>,
    enc: &'r mut wgpu::CommandEncoder,
    inner: &'r mut CpuGgufBackend,
    m: usize,
    pos0: usize,
    tok_off: usize,
}

impl<'a, 'r> Gb<'a, 'r> {
    fn rms(
        &mut self,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let pl = &self.accel.pipelines;
        let (gx, gy) = tiled_workgroups(rows as u32, self.r.max_wg);
        let prm = RmsNormParams { n_rows: rows as u32, dim: dim as u32, eps, wg_x: gx };
        let pipe = self.d.ip.rms_sg.as_ref().filter(|_| rms_sg_enabled()).unwrap_or(&pl.rms_norm);
        self.r.dispatch(pipe, &pl.layout_ro_ro_rw, &[x, w, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    fn copy(
        &mut self,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        src_off: usize,
        dst_off: usize,
    ) -> Result<()> {
        let d = self.d;
        let g = self.r.elem_groups(len);
        let prm = CopyParams { len: len as u32, src_off: src_off as u32, dst_off: dst_off as u32, wg_x: g.0 };
        self.r.dispatch(&d.base.copy, &d.base.l_ro_rw, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    fn add(&mut self, a: &wgpu::Buffer, b: &wgpu::Buffer, len: usize) -> Result<()> {
        let d = self.d;
        let g = self.r.elem_groups(len);
        let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
        self.r.dispatch(&d.base.add, &d.base.l_rw_ro, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// `out[rows, n_out] = x[rows, n_in] * W^T` for a resident single-chunk weight.
    fn matmul(&mut self, w: &InkWRef, x: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize) -> Result<()> {
        let pl = &self.accel.pipelines;
        let max_wg = self.r.max_wg;
        let gw = self.accel.weights.get(&w.name).context("resident weight missing")?;
        let (n_in, n_out) = (w.n_in, w.n_out);
        if rows == 1 && self.q8_ok(gw.ty, n_in) {
            return self.q8_dispatch(gw.ty, &gw.chunks[0].buf, x, out.as_entire_binding(), n_in, n_out);
        }
        if rows >= crate::shaders::GEMM_MIN_ROWS {
            if let Some(gemm) = pl.gemm_pipeline(gw.ty, n_in) {
                let n_tiles = (n_out as u32).div_ceil(pl.gemm_bn(gw.ty));
                let (gx, gy) = tiled_workgroups(n_tiles, max_wg);
                let gz = (rows as u32).div_ceil(GEMM_BM);
                let prm = MatvecParams {
                    n_in: n_in as u32,
                    n_out: n_out as u32,
                    n_rows: rows as u32,
                    out_tile_x: gx,
                    w_off: gw.chunks[0].buf.w_off(),
                };
                return self.r.dispatch(
                    gemm,
                    &pl.layout_ro_ro_rw,
                    &[x, &gw.chunks[0].buf, out],
                    bytemuck::bytes_of(&prm),
                    (gx, gy, gz),
                );
            }
        }
        let (pipe, rpw) = pl.matvec_pipeline_for(gw.ty, n_in).context("no matvec kernel")?;
        let (gx, gy) = pl.matvec_groups_for(gw.ty, n_out, n_in);
        let prm = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: rows as u32,
            out_tile_x: gx,
            w_off: gw.chunks[0].buf.w_off(),
        };
        self.r.dispatch(
            pipe,
            &pl.layout_ro_ro_rw,
            &[x, &gw.chunks[0].buf, out],
            bytemuck::bytes_of(&prm),
            (gx, gy, (rows as u32).div_ceil(rpw)),
        )
    }

    /// Decode Q8_0 matvec on the block-pair kernel when it applies.
    fn q8_ok(&self, ty: GgmlType, n_in: usize) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var_os("TLLM_WGPU_INK_NO_Q8").is_some());
        !off && match ty {
            GgmlType::Q8_0 => n_in.is_multiple_of(64) && self.d.ip.q8.is_some(),
            // Measured slower than the generic BF16 matvec on the A5000 (384 vs 548 GB/s): opt-in only.
            GgmlType::BF16 => {
                std::env::var_os("TLLM_WGPU_INK_BF16_MV").is_some()
                    && n_in.is_multiple_of(16)
                    && self.d.ip.bf16.is_some()
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn q8_dispatch(
        &mut self,
        ty: GgmlType,
        w: &dyn AsWeight,
        x: &wgpu::Buffer,
        out: wgpu::BindingResource<'_>,
        n_in: usize,
        n_out: usize,
    ) -> Result<()> {
        let d = self.d;
        let pipe = if ty == GgmlType::BF16 { d.ip.bf16.as_ref() } else { d.ip.q8.as_ref() }.context("q8 kernel")?;
        let (gx, gy) = tiled_workgroups((n_out as u32).div_ceil(4), self.r.max_wg);
        let prm = MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: 1, out_tile_x: gx, w_off: w.w_off() };
        self.r.dispatch_res(
            pipe,
            &self.accel.pipelines.layout_ro_ro_rw,
            vec![x.as_entire_binding(), w.binding(), out],
            bytemuck::bytes_of(&prm),
            (gx, gy, 1),
        )
    }

    /// One packed projection group (single activation row).
    fn packed_matvec(&mut self, g: &PackGroup, x: &wgpu::Buffer, out: &wgpu::Buffer) -> Result<()> {
        if self.q8_ok(g.ty, g.n_in) {
            return self.q8_dispatch(g.ty, &g.wbuf, x, out.as_entire_binding(), g.n_in, g.n_out);
        }
        let pl = &self.accel.pipelines;
        let (pipe, _) = pl.matvec_pipeline_for(g.ty, g.n_in).context("no matvec kernel")?;
        let (gx, gy) = pl.matvec_groups_for(g.ty, g.n_out, g.n_in);
        let prm = MatvecParams {
            n_in: g.n_in as u32,
            n_out: g.n_out as u32,
            n_rows: 1,
            out_tile_x: gx,
            w_off: g.wbuf.w_off(),
        };
        self.r.dispatch(pipe, &pl.layout_ro_ro_rw, &[x, &g.wbuf, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    /// Single-row LM head over a possibly row-chunked weight into `logits_one`.
    fn lm_head(&mut self, x: &wgpu::Buffer, out: &wgpu::Buffer) -> Result<()> {
        let pl = &self.accel.pipelines;
        let w = &self.d.desc.lm_head;
        let gw = self.accel.weights.get(&w.name).context("resident LM head missing")?;
        let (pipe, _) = pl.matvec_pipeline_for(gw.ty, w.n_in).context("no matvec kernel")?;
        let q8 = self.q8_ok(gw.ty, w.n_in);
        let mut row_start = 0usize;
        for c in &gw.chunks {
            if q8 {
                let out_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: out,
                    offset: (row_start * 4) as u64,
                    size: NonZeroU64::new((c.rows * 4) as u64),
                });
                self.q8_dispatch(gw.ty, &c.buf, x, out_res, w.n_in, c.rows)?;
                row_start += c.rows;
                continue;
            }
            let (gx, gy) = pl.matvec_groups_for(gw.ty, c.rows, w.n_in);
            let prm = MatvecParams {
                n_in: w.n_in as u32,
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
            self.r.dispatch_res(
                pipe,
                &pl.layout_ro_ro_rw,
                vec![x.as_entire_binding(), c.buf.binding(), out_res],
                bytemuck::bytes_of(&prm),
                (gx, gy, 1),
            )?;
            row_start += c.rows;
        }
        Ok(())
    }

    fn mul_mat_id(
        &mut self,
        bank: &GpuExpertBank,
        x: &wgpu::Buffer,
        jobs: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_groups: usize,
        indirect_at: Option<u64>,
    ) -> Result<()> {
        let pl = &self.accel.pipelines;
        let pipe = match pl.moe.mul_mat_id_decode_pipeline(bank.ty, bank.n_in).filter(|_| indirect_at.is_none()) {
            Some(p) => p,
            None => pl.moe.mul_mat_id_pipeline_for(bank.ty, bank.n_in).context("no mul_mat_id pipeline")?,
        };
        let (gx, gy) = pl.moe.mul_mat_id_groups_for(bank.ty, bank.n_out, bank.n_in, self.r.max_wg);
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
        if let Some(at) = indirect_at {
            // Expert-grouped jobs: the group count is data dependent, the grouping kernel wrote it.
            return self.r.dispatch_indirect(
                pipe,
                &pl.layout_ro3_rw,
                &[x, &bank.chunks[0], jobs, out],
                bytemuck::bytes_of(&prm),
                &self.d.s.moe_args,
                at,
            );
        }
        self.r.dispatch(
            pipe,
            &pl.layout_ro3_rw,
            &[x, &bank.chunks[0], jobs, out],
            bytemuck::bytes_of(&prm),
            (gx, gy, n_groups as u32),
        )
    }

    /// Expert-grouped job tables + indirect dispatch records for a batch (`m > 1`).
    fn group_jobs(&mut self, gu: &GpuExpertBank, dn: &GpuExpertBank, n_slots: usize, top_k: usize) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let pl = &self.accel.pipelines;
        let (gx_gu, gy_gu) = pl.moe.mul_mat_id_groups_for(gu.ty, gu.n_out, gu.n_in, self.r.max_wg);
        let (gx_dn, gy_dn) = pl.moe.mul_mat_id_groups_for(dn.ty, dn.n_out, dn.n_in, self.r.max_wg);
        let prm = [n_slots as u32, top_k as u32, d.desc.n_experts as u32, gx_gu, gy_gu, gx_dn, gy_dn, 0u32];
        self.r.dispatch(
            &d.ip.group_jobs,
            &d.ip.l_group_jobs,
            &[&s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.moe_args],
            bytemuck::bytes_of(&prm),
            (1, 1, 1),
        )
    }

    /// Depth-attention mix over `nb` history blocks in `blocks` plus `cur`.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &mut self,
        blocks: &wgpu::Buffer,
        nb: usize,
        cur: &wgpu::Buffer,
        query: &wgpu::Buffer,
        nq: usize,
        outs: [&wgpu::Buffer; 4],
        row0: usize,
        n_rows: usize,
        norm: Option<&wgpu::Buffer>,
    ) -> Result<()> {
        let d = self.d;
        let h = d.desc.hidden;
        let prm = MixParams {
            n_rows: n_rows as u32,
            h: h as u32,
            n_blocks: nb as u32,
            nq: nq as u32,
            blk_stride: (self.m * h) as u32,
            row0: row0 as u32,
            inv_sqrt_h: 1.0 / (h as f32).sqrt(),
            eps: 1e-6,
            norm: u32::from(norm.is_some()),
            neps: d.desc.eps,
            _a: 0,
            _b: 0,
        };
        if n_rows == 1 && nb < MAX_MIX_STATES && h.div_ceil(64) * 4 + MIX_PART_OFF <= 2048 && mix_split_enabled() {
            let sp = &d.s.mixsp;
            self.r.dispatch(
                &d.ip.mix_score,
                &d.ip.l_mix_score,
                &[blocks, cur, query, sp],
                bytemuck::bytes_of(&prm),
                (nb as u32 + 1, 1, 1),
            )?;
            let nch = h.div_ceil(64) as u32;
            self.r.dispatch(
                &d.ip.mix_out,
                &d.ip.l_mix_out,
                &[blocks, cur, sp, outs[0], outs[1], outs[2], outs[3]],
                bytemuck::bytes_of(&prm),
                (nch, 1, 1),
            )?;
            if let Some(nw) = norm {
                self.r.dispatch(
                    &d.ip.mix_norm,
                    &d.ip.l_mix_norm,
                    &[sp, nw, outs[0], outs[1], outs[2]],
                    bytemuck::bytes_of(&prm),
                    (nch, 1, 1),
                )?;
            }
            return Ok(());
        }
        self.r.dispatch(
            &d.ip.mix,
            &d.ip.l_mix,
            &[blocks, cur, query, norm.unwrap_or(&d.dummy[0]), outs[0], outs[1], outs[2], outs[3]],
            bytemuck::bytes_of(&prm),
            (n_rows as u32, 1, 1),
        )
    }

    /// Causal short conv over `n_ch` channels with history at `hist_off` of `state`.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        cur: &dyn AsWeight,
        w: &wgpu::Buffer,
        dynt: Option<&dyn AsWeight>,
        state: &wgpu::Buffer,
        hist_off: usize,
        out: &wgpu::Buffer,
        n_ch: usize,
        n_heads: usize,
        accum: bool,
    ) -> Result<()> {
        let d = self.d;
        let n_conv = d.desc.n_conv;
        let scale = 1.0 / (((if dynt.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
        let dyn_buf = dynt.unwrap_or(&d.dummy[0]);
        // One thread per channel does output + history shift at m == 1; otherwise two dispatches.
        let modes: &[u32] = if self.m == 1 { &[2] } else { &[0, 1] };
        for &mode in modes {
            let work = if mode == 0 { self.m * n_ch } else { n_ch };
            let g = self.r.elem_groups(work);
            let prm = ConvParams {
                m: self.m as u32,
                n_ch: n_ch as u32,
                n_conv: n_conv as u32,
                n_heads: if dynt.is_some() { n_heads as u32 } else { 0 },
                hist_off: hist_off as u32,
                mode,
                wg_x: g.0,
                scale,
                accum: u32::from(accum),
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            self.r.dispatch(
                &d.ip.conv,
                &d.ip.l_conv,
                &[cur, w, dyn_buf, state, out],
                bytemuck::bytes_of(&prm),
                (g.0, g.1, 1),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn headnorm(
        &mut self,
        inp: &dyn AsWeight,
        scale: Option<&wgpu::Buffer>,
        out: &wgpu::Buffer,
        rows: usize,
        vec_dim: usize,
        heads: usize,
        mode: u32,
        thr: f32,
        use_tau: bool,
        out_off: usize,
    ) -> Result<()> {
        let d = self.d;
        let (gx, gy) = tiled_workgroups(rows as u32, self.r.max_wg);
        let prm = HeadnormParams {
            n_rows: rows as u32,
            vec_dim: vec_dim as u32,
            heads: heads as u32,
            has_scale: u32::from(scale.is_some()),
            use_tau: u32::from(use_tau),
            tau_off: self.tok_off as u32,
            out_off: out_off as u32,
            mode,
            thr,
            eps: d.desc.eps,
            wg_x: gx,
            _p: 0,
        };
        self.r.dispatch(
            &d.ip.headnorm,
            &self.accel.pipelines.layout_ro3_rw,
            &[inp, scale.unwrap_or(&d.dummy[0]), &d.s.tau, out],
            bytemuck::bytes_of(&prm),
            (gx, gy, 1),
        )
    }

    /// Loop controller `j` of core layer `li`: `co = cur - tanh(forget) cur + tanh(gain) msg`, then
    /// `normed = rmsnorm(co) * norm_w` in the same dispatch.
    #[allow(clippy::too_many_arguments)]
    /// The fused decode loop-control kernels need single-chunk F32 weights with `rank <= 256`.
    fn fused_ctrl_ok(&self, lp: &crate::cpu::InkLoopDesc, j: usize) -> bool {
        if std::env::var_os("TLLM_WGPU_INK_NO_FUSED_CTRL").is_some() {
            return false;
        }
        let ok = |w: &InkWRef| {
            self.d.ctrl_wide.contains_key(&w.name)
                || self
                    .accel
                    .weights
                    .get(&w.name)
                    .is_some_and(|g| g.ty == tllm_gguf::GgmlType::F32 && g.chunks.len() == 1 && g.scale == 1.0)
        };
        lp.down[j].n_out <= 256
            && lp.gain[j].n_in == lp.down[j].n_out
            && lp.forget[j].n_in == lp.down[j].n_out
            && ok(&lp.down[j])
            && ok(&lp.gain[j])
            && ok(&lp.forget[j])
    }

    fn control(
        &mut self,
        cur: &wgpu::Buffer,
        msg: &wgpu::Buffer,
        li: usize,
        j: usize,
        norm_w: &wgpu::Buffer,
        normed: &wgpu::Buffer,
    ) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let h = d.desc.hidden;
        let m = self.m;
        let lp = &d.desc.loops[li];
        if m == 1 && self.fused_ctrl_ok(lp, j) {
            // Decode: two dispatches (down incl. the cat RMSNorms, gain+forget) instead of cat + three matvecs.
            let wbuf = |n: &str| -> &dyn AsWeight {
                match d.ctrl_wide.get(n) {
                    Some(b) => b,
                    None => &self.accel.weights[n].chunks[0].buf,
                }
            };
            let wd = wbuf(&lp.down[j].name);
            let wg = wbuf(&lp.gain[j].name);
            let wf = wbuf(&lp.forget[j].name);
            let rank = lp.down[j].n_out;
            let prm = [h as u32, rank as u32, 1e-6f32.to_bits(), wd.w_off()];
            self.r.dispatch(
                &d.ip.ctrl_down,
                &self.accel.pipelines.layout_ro3_rw,
                &[cur, msg, wd, &s.ctl_gate],
                bytemuck::bytes_of(&prm),
                (rank as u32, 1, 1),
            )?;
            let prm = [h as u32, rank as u32, wg.w_off(), wf.w_off()];
            self.r.dispatch(
                &d.ip.ctrl_gf,
                &d.ip.l_ctrl_gf,
                &[&s.ctl_gate, wg, wf, &s.gn, &s.fg],
                bytemuck::bytes_of(&prm),
                ((2 * h as u32).div_ceil(64), 1, 1),
            )?;
        } else {
            let (gx, gy) = tiled_workgroups(m as u32, self.r.max_wg);
            let prm = CtrlCatParams { n_rows: m as u32, h: h as u32, eps: 1e-6, wg_x: gx };
            self.r.dispatch(
                &d.ip.ctrl_cat,
                &self.accel.pipelines.layout_ro_ro_rw,
                &[cur, msg, &s.cat],
                bytemuck::bytes_of(&prm),
                (gx, gy, 1),
            )?;
            self.matmul(&lp.down[j], &s.cat, &s.ctl_gate, m)?;
            self.matmul(&lp.gain[j], &s.ctl_gate, &s.gn, m)?;
            self.matmul(&lp.forget[j], &s.ctl_gate, &s.fg, m)?;
        }
        let (gx, gy) = tiled_workgroups(m as u32, self.r.max_wg);
        let prm = CtrlCatParams { n_rows: m as u32, h: h as u32, eps: d.desc.eps, wg_x: gx };
        self.r.dispatch(
            &d.ip.ctrl_apply_rms,
            &d.ip.l_apply_rms,
            &[cur, msg, &s.gn, &s.fg, norm_w, &s.co, normed],
            bytemuck::bytes_of(&prm),
            (gx, gy, 1),
        )
    }

    /// Submit everything recorded so far and continue recording into a fresh encoder / pass. Dispatch parameter
    /// slots are distinct per dispatch, so the writes queued for later dispatches do not touch in-flight work.
    fn flush_submit(&mut self) {
        if self.r.timer.is_some() || self.r.pass.is_none() {
            return;
        }
        self.r.pass = None;
        let fresh =
            self.accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ink_forward") });
        let old = std::mem::replace(self.enc, fresh);
        crate::profile::submit(self.r.queue, old.finish());
        self.r.pass = Some(
            self.enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ink_graph"), timestamp_writes: None })
                .forget_lifetime(),
        );
    }

    fn pick(excl: &[usize]) -> usize {
        (0..5).find(|i| !excl.contains(i)).expect("five stream buffers")
    }

    /// Whole forward graph: embedding, scheduled layers, output mix / norm / LM head.
    fn run(&mut self, gs: &GpuSeq, a: &GraphArgs) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let (h, m) = (desc.hidden, self.m);
        let dm_unused = [&d.dummy[1], &d.dummy[2], &d.dummy[3]];

        // Token embedding RMSNorm into stream buffer 0.
        if a.from_row {
            self.copy(&s.emb, &s.emb1, h, a.tok_off * h, 0)?;
            self.rms(&s.emb1, &d.tok_norm, &s.t[0], 1, h, desc.eps)?;
        } else {
            self.rms(&s.emb, &d.tok_norm, &s.t[0], m, h, desc.eps)?;
        }
        let mut cur = 0usize;
        let mut st = GState { nblocks: 0, prelude: 0, prelude_n: 0, bank_n: 0, bank_out: usize::MAX };
        // Decode: hand finished layers to the GPU while the host keeps recording the rest (record time is
        // otherwise dead time before the single submit).
        let flush_every = if m == 1 && d.moe_hot.iter().all(|&h| h == usize::MAX) { submit_every() } else { 0 };
        let mut n_layers = 0usize;
        for (si, step) in d.steps.clone().into_iter().enumerate() {
            match step {
                Step::PassStart(0) => {
                    st.prelude = cur;
                    st.prelude_n = st.nblocks;
                }
                Step::PassStart(_) => {
                    if st.nblocks < st.prelude_n + 1 {
                        bail!("looped core produced no depth blocks");
                    }
                    st.bank_n = st.nblocks - (st.prelude_n + 1);
                    if st.bank_n > 0 {
                        self.copy(&s.blocks, &s.bank, st.bank_n * m * h, (st.prelude_n + 1) * m * h, 0)?;
                    }
                    st.bank_out = cur;
                    cur = st.prelude;
                    st.nblocks = st.prelude_n;
                }
                Step::Layer { slot, ip, loop_idx } => {
                    let out = Self::pick(&[cur, st.prelude, st.bank_out]);
                    // The next scheduled split layers (up to the lookahead): their experts are
                    // predicted from this layer's residual.
                    let la = crate::expert_predict::params().lookahead.min(MAX_LEAD);
                    let next_ips: Vec<usize> = d.steps[si + 1..]
                        .iter()
                        .map_while(|n| match n {
                            Step::Layer { ip, .. } => Some(*ip),
                            Step::PassStart(_) => None,
                        })
                        .filter(|&np| d.moe_hot[np] != usize::MAX)
                        .take(la)
                        .collect();
                    self.layer(gs, slot, ip, cur, out, loop_idx, &next_ips, &mut st)?;
                    cur = out;
                    n_layers += 1;
                    if flush_every > 0 && n_layers.is_multiple_of(flush_every) {
                        self.flush_submit();
                    }
                }
            }
        }

        if let Some(row) = a.logits_row {
            // Last token's depth-mixed output row -> output norm -> LM head.
            let outs = [&s.xf, dm_unused[0], dm_unused[1], dm_unused[2]];
            self.mix(&s.blocks, st.nblocks, &s.t[cur], &d.out_res_query, 1, outs, m - 1, 1, Some(&d.out_norm))?;
            if row == 0 {
                // Row 0 of `logits` starts at offset 0 (always aligned): skip the `logits_one` bounce copy.
                self.lm_head(&s.xf, &s.logits)?;
            } else {
                self.lm_head(&s.xf, &s.logits_one)?;
                self.copy(&s.logits_one, &s.logits, desc.vocab, 0, row * desc.vocab)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &mut self,
        gs: &GpuSeq,
        slot: usize,
        ip: usize,
        x: usize,
        out: usize,
        loop_idx: Option<usize>,
        next_ips: &[usize],
        st: &mut GState,
    ) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let l = &desc.layers[ip];
        let lb = &d.layers[ip];
        let (m, h, hd) = (self.m, desc.hidden, desc.head_dim);
        let eps = desc.eps;
        let swa = l.is_swa;
        let (n_qh, n_kvh) = (l.n_head, l.n_head_kv);
        let kv_dim = n_kvh * hd;
        let past = desc.n_conv - 1;
        let xb = &s.t[x];
        let ob = &s.t[out];
        let dm = [&d.dummy[1], &d.dummy[2], &d.dummy[3]];

        // 1. Attention inputs: depth mix, optional loop control, RMSNorm.
        if let Some(li) = loop_idx {
            let outs = [&s.mg[0], &s.mg[1], &s.mg[2], &s.mg[3]];
            self.mix(&s.bank, st.bank_n, &s.t[st.bank_out], &d.loop_queries[li], 4, outs, 0, m, None)?;
        }
        // Without loop control the mix output only feeds the input RMSNorm: normalize inside the mix kernel.
        let fused_in: Option<[&wgpu::Buffer; 3]> = match (&lb.attn_res_query, loop_idx) {
            (Some(qb), None) if swa => {
                let w = lb.attn_norm.as_ref().context("attn_norm")?;
                self.mix(&s.blocks, st.nblocks, xb, qb, 1, [&s.a[0], dm[0], dm[1], dm[2]], 0, m, Some(w))?;
                Some([&s.a[0], &s.a[0], &s.a[0]])
            }
            (Some(qb), None) => {
                let w = lb.qkv_norm.as_ref().context("qkv_norm")?;
                self.mix(&s.blocks, st.nblocks, xb, qb, 3, [&s.a[0], &s.a[1], &s.a[2], dm[2]], 0, m, Some(w))?;
                Some([&s.a[0], &s.a[1], &s.a[2]])
            }
            _ => None,
        };
        let srcs: [&wgpu::Buffer; 3] = if fused_in.is_some() {
            [xb, xb, xb]
        } else if let Some(qb) = &lb.attn_res_query {
            if swa {
                self.mix(&s.blocks, st.nblocks, xb, qb, 1, [&s.mo[0], dm[0], dm[1], dm[2]], 0, m, None)?;
                [&s.mo[0], &s.mo[0], &s.mo[0]]
            } else {
                self.mix(&s.blocks, st.nblocks, xb, qb, 3, [&s.mo[0], &s.mo[1], &s.mo[2], dm[2]], 0, m, None)?;
                [&s.mo[0], &s.mo[1], &s.mo[2]]
            }
        } else {
            [xb, xb, xb]
        };
        let norms: [&wgpu::Buffer; 3] = if swa {
            let w = lb.attn_norm.as_ref().context("attn_norm")?;
            [w, w, w]
        } else {
            [
                lb.q_inp_norm.as_ref().context("q_inp_norm")?,
                lb.k_inp_norm.as_ref().context("k_inp_norm")?,
                lb.v_inp_norm.as_ref().context("v_inp_norm")?,
            ]
        };
        let ins: [&wgpu::Buffer; 3] = if let Some(f) = fused_in {
            f
        } else if let Some(li) = loop_idx {
            for j in 0..3 {
                self.control(srcs[j], &s.mg[j], li, j, norms[j], &s.a[j])?;
            }
            [&s.a[0], &s.a[1], &s.a[2]]
        } else if swa {
            self.rms(srcs[0], norms[0], &s.a[0], m, h, eps)?;
            [&s.a[0], &s.a[0], &s.a[0]]
        } else {
            for j in 0..3 {
                self.rms(srcs[j], norms[j], &s.a[j], m, h, eps)?;
            }
            [&s.a[0], &s.a[1], &s.a[2]]
        };

        // 2. Projections. Decode packs a layer's projections into 1-3 matvecs (`PackGroup`); their outputs are
        // bound as aligned sub-ranges of the group buffers. Anything not packed runs as its own matvec.
        let pack = if m == 1 { d.packs[ip].as_ref() } else { None };
        let whole = |b: &wgpu::Buffer| WeightView::whole(b.clone());
        let (mut qv, mut kraw_v, mut vraw_v, mut relv) = (whole(&s.q), whole(&s.kraw), whole(&s.vraw), whole(&s.rrel));
        let (mut sinkv, mut gatev, mut kdynv, mut vdynv) =
            (whole(&s.sinks), whole(&s.gate), whole(&s.kdyn), whole(&s.vdyn));
        let mut packed: Vec<Seg> = Vec::new();
        if let Some(pk) = pack {
            for (gi, g) in pk.groups.iter().enumerate() {
                self.packed_matvec(g, ins[g.input], &s.pk[gi])?;
                for &(seg, off, n) in &g.segs {
                    let v = WeightView::at(s.pk[gi].clone(), (off * 4) as u64, (n * 4) as u64, d.pk_align);
                    match seg {
                        Seg::Q => qv = v,
                        Seg::K => kraw_v = v,
                        Seg::V => vraw_v = v,
                        Seg::Rel => relv = v,
                        Seg::Sink => sinkv = v,
                        Seg::Gate => gatev = v,
                        Seg::KDyn => kdynv = v,
                        Seg::VDyn => vdynv = v,
                    }
                    packed.push(seg);
                }
            }
        }
        let todo = |seg: Seg| !packed.contains(&seg);
        if todo(Seg::Q) {
            self.matmul(&l.wq, ins[0], &s.q, m)?;
        }
        if todo(Seg::K) {
            self.matmul(&l.wk, ins[1], &s.kraw, m)?;
        }
        if todo(Seg::V) {
            self.matmul(&l.wv, ins[2], &s.vraw, m)?;
        }
        if todo(Seg::Rel) {
            self.matmul(&l.rel, ins[0], &s.rrel, m)?;
        }
        if todo(Seg::Sink) {
            self.matmul(&l.sink_proj, ins[0], &s.sinks, m)?;
        }
        if todo(Seg::Gate) {
            self.matmul(&l.w_gate, ins[0], &s.gate, m)?;
        }
        if !swa {
            if todo(Seg::KDyn) {
                self.matmul(l.k_conv_proj.as_ref().context("k_conv_proj")?, ins[1], &s.kdyn, m)?;
            }
            if todo(Seg::VDyn) {
                self.matmul(l.v_conv_proj.as_ref().context("v_conv_proj")?, ins[2], &s.vdyn, m)?;
            }
        }
        let conv_state = &gs.conv[slot];
        let dyn_heads = if swa { 0 } else { n_kvh };
        self.conv(
            &kraw_v,
            &lb.k_conv,
            (!swa).then_some(&kdynv as &dyn AsWeight),
            conv_state,
            0,
            &s.kconv,
            kv_dim,
            dyn_heads,
            false,
        )?;
        self.conv(
            &vraw_v,
            &lb.v_conv,
            (!swa).then_some(&vdynv as &dyn AsWeight),
            conv_state,
            kv_dim * past,
            &s.vconv,
            kv_dim,
            dyn_heads,
            false,
        )?;

        // 3. L2 clips / V RMSNorm / tau; K and V land directly in the slot's cache rows.
        if let Some(pipe) = d.ip.headnorm4.as_ref().filter(|_| headnorm4_enabled()) {
            let hs =
                |rows: usize, vd: usize, heads: usize, scaled: bool, tau: bool, mode: u32, thr: f32, off: usize| {
                    HnSeg {
                        row_end: rows as u32,
                        vec_dim: vd as u32,
                        heads: heads as u32,
                        flags: u32::from(scaled) | (u32::from(tau) << 1) | (mode << 2),
                        out_off: off as u32,
                        thr,
                        _a: 0,
                        _b: 0,
                    }
                };
            let mut seg = [
                hs(m * n_qh, hd, n_qh, true, !swa, 0, desc.qk_clip, 0),
                hs(m * n_kvh, hd, n_kvh, false, false, 0, desc.qk_clip, self.pos0 * kv_dim),
                hs(m * n_kvh, hd, n_kvh, false, false, 1, 0.0, self.pos0 * kv_dim),
                hs(m * n_qh, desc.n_rel, n_qh, true, !swa, 0, desc.rel_clip, 0),
            ];
            let mut acc = 0u32;
            for sg in &mut seg {
                acc += sg.row_end;
                sg.row_end = acc;
            }
            let (gx, gy) = tiled_workgroups(acc, self.r.max_wg);
            let prm = Headnorm4Params { wg_x: gx, tau_off: self.tok_off as u32, eps: desc.eps, _p: 0, seg };
            self.r.dispatch(
                pipe,
                &d.ip.l_headnorm4,
                &[
                    &qv,
                    &s.kconv,
                    &s.vconv,
                    &relv,
                    &lb.q_clip,
                    &lb.rel_clip,
                    &s.tau,
                    &s.qc,
                    &gs.k[slot],
                    &gs.v[slot],
                    &s.rc,
                ],
                bytemuck::bytes_of(&prm),
                (gx, gy, 1),
            )?;
        } else {
            self.headnorm(&qv, Some(&lb.q_clip), &s.qc, m * n_qh, hd, n_qh, 0, desc.qk_clip, !swa, 0)?;
            self.headnorm(
                &s.kconv,
                None,
                &gs.k[slot],
                m * n_kvh,
                hd,
                n_kvh,
                0,
                desc.qk_clip,
                false,
                self.pos0 * kv_dim,
            )?;
            self.headnorm(&s.vconv, None, &gs.v[slot], m * n_kvh, hd, n_kvh, 1, 0.0, false, self.pos0 * kv_dim)?;
            self.headnorm(&relv, Some(&lb.rel_clip), &s.rc, m * n_qh, desc.n_rel, n_qh, 0, desc.rel_clip, !swa, 0)?;
        }

        // 4. Relative-bias sink attention with the sigmoid output gate.
        {
            let prm = AttnParams {
                n_qh: n_qh as u32,
                n_kvh: n_kvh as u32,
                hd: hd as u32,
                n_rel: desc.n_rel as u32,
                start_pos: self.pos0 as u32,
                window: desc.sliding_window as u32,
                use_window: u32::from(swa),
                n_extent: l.n_extent as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                chunk: 0,
                nsplit: 0,
                _c: 0,
            };
            let groups = (m * n_qh) as u32;
            if groups > self.r.max_wg {
                bail!("attention dispatch exceeds the workgroup limit");
            }
            // Decode: split the cached range over several workgroups per head (split-KV) once it is long.
            let k_end = self.pos0 + 1;
            let k_start =
                if swa { self.pos0 - self.pos0.min(desc.sliding_window - desc.sliding_window.min(1)) } else { 0 };
            let len = k_end - k_start;
            if m == 1 && len >= attn_split_min_len() {
                let gqa = n_qh.is_multiple_of(n_kvh)
                    && n_qh / n_kvh <= 4
                    && hd <= 128
                    && hd.is_multiple_of(4)
                    && desc.n_rel.is_multiple_of(4)
                    && desc.n_rel <= 128
                    && attn_gqa_enabled();
                let chunk = if gqa {
                    len.div_ceil(ATTN_MAX_SPLITS).div_ceil(32).max(1).max(attn_gqa_chunk() / 32) * 32
                } else {
                    len.div_ceil(16).div_ceil(128).max(1) * 128
                };
                let nsplit = len.div_ceil(chunk);
                let prm = AttnParams { chunk: chunk as u32, nsplit: nsplit as u32, ..prm };
                if gqa {
                    self.r.dispatch(
                        &d.ip.attn_gqa,
                        &d.ip.l_attn_split,
                        &[&s.qc, &s.rc, &sinkv, &gs.k[slot], &gs.v[slot], &lb.rel_bias, &s.attn_part],
                        bytemuck::bytes_of(&prm),
                        (n_kvh as u32, nsplit as u32, 1),
                    )?;
                } else {
                    self.r.dispatch(
                        &d.ip.attn_split,
                        &d.ip.l_attn_split,
                        &[&s.qc, &s.rc, &sinkv, &gs.k[slot], &gs.v[slot], &lb.rel_bias, &s.attn_part],
                        bytemuck::bytes_of(&prm),
                        (n_qh as u32, nsplit as u32, 1),
                    )?;
                }
                self.r.dispatch(
                    &d.ip.attn_combine,
                    &d.ip.l_attn_combine,
                    &[&s.attn_part, &gatev, &s.attn],
                    bytemuck::bytes_of(&prm),
                    (n_qh as u32, 1, 1),
                )?;
            } else {
                self.r.dispatch(
                    &d.ip.attn,
                    &d.ip.l_attn,
                    &[&s.qc, &s.rc, &sinkv, &gs.k[slot], &gs.v[slot], &lb.rel_bias, &gatev, &s.attn],
                    bytemuck::bytes_of(&prm),
                    (groups, 1, 1),
                )?;
            }
        }
        self.matmul(&l.wo, &s.attn, &s.wo_out, m)?;
        self.conv(&s.wo_out, &lb.attn_post_conv, None, conv_state, 2 * kv_dim * past, ob, h, 0, false)?;

        // 5. Block residual boundary.
        if ip.is_multiple_of(desc.attn_res_block_size) {
            self.copy(xb, &s.blocks, m * h, 0, st.nblocks * m * h)?;
            st.nblocks += 1;
        } else {
            self.add(ob, xb, m * h)?;
        }

        // 6. MoE FFN.
        let fx = if let Some(li) = loop_idx {
            self.mix(&s.blocks, st.nblocks, ob, &lb.ffn_res_query, 1, [&s.mo[0], dm[0], dm[1], dm[2]], 0, m, None)?;
            self.control(&s.mo[0], &s.mg[3], li, 3, &lb.ffn_norm, &s.a[0])?;
            &s.co
        } else if d.moe_hot[ip] == usize::MAX {
            // Resident layer: the mix kernel also applies the FFN RMSNorm (nothing reads the raw mix).
            let outs = [&s.a[0], dm[0], dm[1], dm[2]];
            self.mix(&s.blocks, st.nblocks, ob, &lb.ffn_res_query, 1, outs, 0, m, Some(&lb.ffn_norm))?;
            &s.mo[0]
        } else {
            self.mix(&s.blocks, st.nblocks, ob, &lb.ffn_res_query, 1, [&s.mo[0], dm[0], dm[1], dm[2]], 0, m, None)?;
            self.rms(&s.mo[0], &lb.ffn_norm, &s.a[0], m, h, eps)?;
            &s.mo[0]
        };
        let xn = &s.a[0];
        let top_k = l.top_k;
        let n_slots = m * top_k;
        self.matmul(&l.router, xn, &s.moe_logits, m)?;
        let split = d.moe_hot[ip] != usize::MAX;
        // Batches read every expert once per 4 rows (GPU grouping + indirect dispatch); decode keeps one job per slot.
        let grouped =
            m > 1 && n_slots as u32 <= self.r.max_wg && std::env::var_os("TLLM_WGPU_NO_MOE_GROUPING").is_none();
        {
            // Router top-k; resident layers also get both job tables from the same dispatch. Split layers
            // re-route through the arena on the host, so they re-pack the tables from the final route.
            let prm = MoeRouteParams {
                n_tokens: m as u32,
                n_experts: desc.n_experts as u32,
                top_k: top_k as u32,
                use_sigmoid: 1,
                norm_weights: 1,
                has_bias: u32::from(lb.router_bias.is_some()),
                weights_scale: desc.weights_scale,
                _p: (ip * d.dims.max_topk) as u32,
            };
            let bias = lb.router_bias.as_ref().unwrap_or(&d.dummy[0]);
            self.r.dispatch(
                &d.ip.route,
                &d.ip.l_route,
                &[&s.moe_logits, bias, &s.moe_route, &s.moe_jobs, &s.moe_jobs_dn, &s.route_hist],
                bytemuck::bytes_of(&prm),
                (m as u32, 1, 1),
            )?;
        }
        let pack = |gb: &mut Self, mode: u32| -> Result<()> {
            let pl = &gb.accel.pipelines;
            let prm = MoePackJobsParams { n_tokens: m as u32, top_k: top_k as u32, mode, _p: 0 };
            let dst = if mode == 0 { &s.moe_jobs } else { &s.moe_jobs_dn };
            gb.r.dispatch(
                &pl.moe.pack_jobs,
                &pl.moe.layout_ro_rw,
                &[&s.moe_route, dst],
                bytemuck::bytes_of(&prm),
                ((n_slots as u32).div_ceil(64), 1, 1),
            )
        };
        let accel = self.accel;
        let hot = d.moe_hot[ip];
        // The resident experts' work: gate/up, SiTU, down, weighted combine into `moe_out`.
        let routed = |gb: &mut Self| -> Result<()> {
            let gu_bank = &accel.expert_banks[&l.gate_up];
            let dn_bank = &accel.expert_banks[&l.down];
            // Prefill batches take the expert-sorted tiled GEMM (`tile_gemm`) when the bank types have a kernel.
            let tiled = grouped
                && std::env::var_os("TLLM_WGPU_NO_MOE_TILE").is_none()
                && crate::tile_gemm::tiled_usable(
                    &gb.accel.pipelines.moe,
                    &[gu_bank, dn_bank],
                    m,
                    n_slots,
                    desc.n_experts,
                );
            if tiled {
                let moe = &gb.accel.pipelines.moe;
                gb.r.tile_jobs(moe, &s.moe_route, &s.moe_jobs, &s.moe_args, gu_bank, dn_bank, n_slots, desc.n_experts)?;
                let l3 = &gb.accel.pipelines.layout_ro3_rw;
                gb.r.tiled_mul_mat_id(
                    moe,
                    l3,
                    gu_bank,
                    xn,
                    &s.moe_jobs,
                    &s.moe_gu,
                    &s.moe_args,
                    top_k,
                    n_slots,
                    desc.n_experts,
                    0,
                )?;
            } else {
                if grouped {
                    gb.group_jobs(gu_bank, dn_bank, n_slots, top_k)?;
                } else if split {
                    pack(gb, 0)?;
                    pack(gb, 1)?;
                }
                gb.mul_mat_id(gu_bank, xn, &s.moe_jobs, &s.moe_gu, n_slots, grouped.then_some(0))?;
            }
            {
                let pl = &gb.accel.pipelines;
                let len = n_slots * l.n_ff;
                let g = gb.r.elem_groups(len);
                let prm = SituParams {
                    len: len as u32,
                    wg_x: g.0,
                    n_ff: l.n_ff as u32,
                    _p1: 0,
                    beta: desc.situ_beta,
                    lb: desc.situ_linear_beta,
                    _p2: 0.0,
                    _p3: 0.0,
                };
                gb.r.dispatch(
                    &pl.situ_glu,
                    &pl.layout_ro_ro_rw,
                    &[&s.moe_gu, &s.moe_gu, &s.moe_mid],
                    bytemuck::bytes_of(&prm),
                    (g.0, g.1, 1),
                )?;
            }
            if tiled {
                let moe = &gb.accel.pipelines.moe;
                let l3 = &gb.accel.pipelines.layout_ro3_rw;
                gb.r.tiled_mul_mat_id(
                    moe,
                    l3,
                    dn_bank,
                    &s.moe_mid,
                    &s.moe_jobs,
                    &s.moe_fd,
                    &s.moe_args,
                    1,
                    n_slots,
                    desc.n_experts,
                    16,
                )?;
            } else {
                gb.mul_mat_id(dn_bank, &s.moe_mid, &s.moe_jobs_dn, &s.moe_fd, n_slots, grouped.then_some(16))?;
            }
            {
                let pl = &gb.accel.pipelines;
                let len = m * h;
                let g = gb.r.elem_groups(len);
                let prm = MoeCombineParams { n_tokens: m as u32, hidden: h as u32, top_k: top_k as u32, wg_x: g.0 };
                gb.r.dispatch(
                    &pl.moe.combine,
                    &pl.layout_ro_ro_rw,
                    &[&s.moe_fd, &s.moe_route, &s.moe_out],
                    bytemuck::bytes_of(&prm),
                    (g.0, g.1, 1),
                )?;
            }
            Ok(())
        };
        if hot == usize::MAX {
            routed(self)?;
        } else {
            // Split layer: experts outside the VRAM arena are computed on the CPU. Predict the next
            // layer's routing on the GPU (its router applied to this FFN input; Strata `ahead()`),
            // end this segment and read back routing, the normed FFN input and the prediction.
            let device = &accel.device;
            let queue = &accel.queue;
            let mut pred_meta: Vec<(usize, usize, usize)> = Vec::new();
            let pm = m.min(PRED_ROWS);
            {
                for (lead0, &np) in next_ips.iter().enumerate() {
                    let l2 = &desc.layers[np];
                    let kc = pred_cands(l2.top_k, desc.n_experts);
                    if kc == 0 {
                        continue;
                    }
                    let src = if crate::expert_predict::pred_from_residual() {
                        self.rms(fx, &d.layers[np].ffn_norm, &s.moe_pred_xn, pm, h, eps)?;
                        &s.moe_pred_xn
                    } else {
                        xn
                    };
                    self.matmul(&l2.router, src, &s.moe_pred, pm)?;
                    let pl = &self.accel.pipelines;
                    let prm = MoeRouteParams {
                        n_tokens: pm as u32,
                        n_experts: desc.n_experts as u32,
                        top_k: kc as u32,
                        use_sigmoid: 1,
                        // Raw gate probabilities: the host fuses and normalizes.
                        norm_weights: 0,
                        has_bias: u32::from(d.layers[np].router_bias.is_some()),
                        weights_scale: 0.0,
                        _p: 0,
                    };
                    let bias2 = d.layers[np].router_bias.as_ref().unwrap_or(&d.dummy[0]);
                    self.r.dispatch(
                        &pl.moe.route,
                        &pl.layout_ro_ro_rw,
                        &[&s.moe_pred, bias2, &s.moe_pred_route[lead0]],
                        bytemuck::bytes_of(&prm),
                        (pm as u32, 1, 1),
                    )?;
                    pred_meta.push((np, lead0 + 1, pm * kc * 2));
                }
            }
            self.r.pass = None;
            let route_words = n_slots * 2;
            let xn_words = m * h;
            let pred_words: usize = pred_meta.iter().map(|p| p.2).sum();
            self.enc.copy_buffer_to_buffer(&s.moe_route, 0, &s.staging_seg, 0, (route_words * 4) as u64);
            self.enc.copy_buffer_to_buffer(xn, 0, &s.staging_seg, (route_words * 4) as u64, (xn_words * 4) as u64);
            let mut pred_off = route_words + xn_words;
            for &(_, lead, words) in &pred_meta {
                self.enc.copy_buffer_to_buffer(
                    &s.moe_pred_route[lead - 1],
                    0,
                    &s.staging_seg,
                    (pred_off * 4) as u64,
                    (words * 4) as u64,
                );
                pred_off += words;
            }
            let done = std::mem::replace(
                &mut *self.enc,
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ink_forward_seg") }),
            );
            crate::profile::submit(queue, done.finish());
            let host_turn = crate::profile::scope(crate::profile::Bucket::HostTurn);
            let seg = read_seg(device, &s.staging_seg, route_words, xn_words, pred_words)?;
            let (xn_host, mut route) = (seg.xn, seg.route);
            // Route onto this layer's VRAM expert arena (copying in what the slot policy admits);
            // the rest runs on the CPU.
            let banks = [&l.gate_up, &l.down];
            let ro = arena_route(&d.moe_cache, ip, hot, &mut route, top_k, &banks, self.inner, accel)?;
            let (cold, waves) = (ro.cold, ro.waves);
            queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&route));
            let ahead = if pred_meta.is_empty() {
                Ahead::none()
            } else {
                let mut at = 0;
                let mut targets = Vec::with_capacity(pred_meta.len());
                for &(np, lead, words) in &pred_meta {
                    targets.push(PredTarget {
                        il: np,
                        lead,
                        hot: d.moe_hot[np],
                        banks: vec![&desc.layers[np].gate_up, &desc.layers[np].down],
                        words: &seg.pred[at..at + words],
                    });
                    at += words;
                }
                arena_ahead_plan(&d.moe_cache, &targets, m.min(PRED_ROWS), self.inner, accel)
            };
            let mut has_cold = false;
            let begin = |enc: &mut wgpu::CommandEncoder| {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ink_forward_seg"),
                    timestamp_writes: None,
                })
                .forget_lifetime()
            };
            // Submit the resident experts' work now so the GPU runs it while the CPU computes the
            // cold experts (colibri / LocalMaxxer relay).
            if hot != 0 {
                self.r.pass = Some(begin(&mut *self.enc));
                routed(self)?;
                if !waves.is_empty() {
                    // More distinct experts than slots: accumulate the waves in `moe_cold`.
                    self.copy(&s.moe_out, &s.moe_cold, m * h, 0, 0)?;
                    for wave in &waves {
                        self.r.pass = None;
                        let done = std::mem::replace(
                            &mut *self.enc,
                            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("ink_forward_seg"),
                            }),
                        );
                        queue.submit(Some(done.finish()));
                        arena_wave_load(&d.moe_cache, wave, &banks, self.inner, accel)?;
                        queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&wave.route));
                        self.r.pass = Some(begin(&mut *self.enc));
                        routed(self)?;
                        self.add(&s.moe_cold, &s.moe_out, m * h)?;
                    }
                    self.copy(&s.moe_cold, &s.moe_out, m * h, 0, 0)?;
                }
                self.r.pass = None;
                if !cold.is_empty() || !ahead.is_empty() {
                    let done = std::mem::replace(
                        &mut *self.enc,
                        device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ink_forward_seg") }),
                    );
                    crate::profile::submit(queue, done.finish());
                    if !cold.is_empty() {
                        d.moe_cache.lock().unwrap_or_else(|e| e.into_inner()).count_overlap();
                    }
                }
            }
            let cold_out = if cold.is_empty() {
                None
            } else {
                let _cpu = crate::profile::scope(crate::profile::Bucket::CpuExperts);
                Some(self.inner.ink_moe_cold_experts(ip, &xn_host, m, &cold)?)
            };
            if hot == 0 {
                let out_host = cold_out.unwrap_or_else(|| vec![0.0; m * h]);
                queue.write_buffer(&s.moe_out, 0, bytemuck::cast_slice(&out_host));
            } else if let Some(c) = cold_out {
                queue.write_buffer(&s.moe_cold, 0, bytemuck::cast_slice(&c));
                has_cold = true;
            }
            arena_ahead_copy(&d.moe_cache, &ahead, self.inner, accel)?;
            drop(host_turn);
            self.r.pass = Some(begin(&mut *self.enc));
            if has_cold {
                self.add(&s.moe_out, &s.moe_cold, m * h)?;
            }
        }
        // Post-FFN conv accumulated straight into the residual stream (`ob += conv(moe_out)`).
        self.conv(&s.moe_out, &lb.ffn_post_conv, None, conv_state, (2 * kv_dim + h) * past, ob, h, 0, true)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_kernels_parse_and_validate_with_naga() {
        let route = ink_route_fused_wgsl();
        for (name, src) in [
            ("INK_ROUTE_FUSED_WGSL", route.as_str()),
            ("INK_GROUP_JOBS_WGSL", INK_GROUP_JOBS_WGSL),
            ("INK_MIX_WGSL", INK_MIX_WGSL),
            ("INK_MIX_SCORE", mix_split_wgsl(INK_MIX_SCORE_BODY_WGSL).as_str()),
            ("INK_MIX_OUT", mix_split_wgsl(INK_MIX_OUT_BODY_WGSL).as_str()),
            ("INK_MIX_NORM", mix_split_wgsl(INK_MIX_NORM_BODY_WGSL).as_str()),
            ("INK_CONV_WGSL", INK_CONV_WGSL),
            ("INK_HEADNORM_WGSL", INK_HEADNORM_WGSL),
            ("INK_HEADNORM4_WGSL", INK_HEADNORM4_WGSL),
            ("INK_ATTN_WGSL", INK_ATTN_WGSL),
            ("INK_CTRL_CAT_WGSL", INK_CTRL_CAT_WGSL),
            ("INK_CTRL_APPLY_RMS_WGSL", INK_CTRL_APPLY_RMS_WGSL),
            ("INK_CTRL_DOWN_WGSL", INK_CTRL_DOWN_WGSL),
            ("INK_CTRL_GF_WGSL", INK_CTRL_GF_WGSL),
            ("INK_ATTN_SPLIT_WGSL", INK_ATTN_SPLIT_WGSL),
            ("INK_ATTN_GQA_WGSL", INK_ATTN_GQA_WGSL),
            ("INK_ATTN_COMBINE_WGSL", INK_ATTN_COMBINE_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));
        }
    }

    /// The packed-projection row converter: identity, BF16 -> F32 (exact) and BF16 -> Q8_0 (requantized).
    #[test]
    fn pack_rows_convert_only_exactly() {
        let (n_in, n_out) = (64usize, 3usize);
        let vals: Vec<f32> = (0..n_in * n_out).map(|i| ((i as f32) * 0.173).sin() * 2.5).collect();
        let bf: Vec<u8> = vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let want: Vec<f32> = vals.iter().map(|v| f32::from_bits(v.to_bits() & 0xffff_0000)).collect();
        assert_eq!(convert_rows(GgmlType::BF16, &bf, n_in, n_out, GgmlType::BF16).unwrap(), bf);
        let f32b = convert_rows(GgmlType::BF16, &bf, n_in, n_out, GgmlType::F32).unwrap();
        let got: Vec<f32> = f32b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert_eq!(got, want);
        // Lossy requantization is refused: the segment stays out of the pack.
        assert!(convert_rows(GgmlType::BF16, &bf, n_in, n_out, GgmlType::Q8_0).is_none());
        assert!(convert_rows(GgmlType::BF16, &bf, n_in, n_out, GgmlType::Q4_0).is_none());
    }

    /// The GQA-shared split attention writes the same `(m, l, acc)` partials as the per-q-head split kernel
    /// (several head counts / head dims / windows, ragged chunk edges).
    #[test]
    fn gqa_split_attention_matches_per_head_split_kernel() {
        use wgpu::util::DeviceExt;
        let Ok((_, device, queue)) = crate::device::open_device(None) else {
            assert!(std::env::var_os("TLLM_REQUIRE_GPU_TESTS").is_none(), "no adapter");
            return;
        };
        let base = crate::shaders::WgpuComputePipelines::compile(&device);
        let ip = InkPipes::new(&device, &base);
        let mut seed = 0x9e37_79b9u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        // (n_qh, n_kvh, hd, n_rel, len, window?, chunk)
        for &(n_qh, n_kvh, hd, n_rel, len, swa, chunk) in &[
            (6usize, 2usize, 128usize, 16usize, 300usize, false, 64usize),
            (24, 8, 128, 16, 777, false, 96),
            (4, 4, 64, 8, 129, false, 32),
            (8, 2, 32, 4, 200, true, 64),
            (6, 2, 128, 16, 31, false, 32),
        ] {
            let kvd = n_kvh * hd;
            let n_extent = 100usize;
            let pos = len - 1;
            let window = 150usize;
            let mut mk = |n: usize, sc: f32| -> Vec<f32> { (0..n).map(|_| rnd() * sc).collect() };
            let (qv, rrv, sinkv) = (mk(n_qh * hd, 1.0), mk(n_qh * n_rel, 1.0), mk(n_qh, 0.5));
            let (kv, vv, relv) = (mk(len * kvd, 1.0), mk(len * kvd, 1.0), mk(n_extent * n_rel, 0.5));
            let fb = |v: &[f32]| crate::gpu_decode::f32_buf(&device, "t", v);
            let (qb, rb, sb, kb, vb, relb) = (fb(&qv), fb(&rrv), fb(&sinkv), fb(&kv), fb(&vv), fb(&relv));
            let k_start = if swa { pos - pos.min(window - 1) } else { 0 };
            let span = pos + 1 - k_start;
            let nsplit = span.div_ceil(chunk);
            let part_len = n_qh * nsplit * (hd + 2);
            let mk_part = || {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("part"),
                    size: (part_len * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            };
            let prm = AttnParams {
                n_qh: n_qh as u32,
                n_kvh: n_kvh as u32,
                hd: hd as u32,
                n_rel: n_rel as u32,
                start_pos: pos as u32,
                window: window as u32,
                use_window: u32::from(swa),
                n_extent: n_extent as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                chunk: chunk as u32,
                nsplit: nsplit as u32,
                _c: 0,
            };
            let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("p"),
                contents: bytemuck::bytes_of(&prm),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let run = |pipe: &wgpu::ComputePipeline, grid: (u32, u32, u32)| -> Vec<f32> {
                let part = mk_part();
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &ip.l_attn_split,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: qb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: rb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: sb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: kb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: vb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: relb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: part.as_entire_binding() },
                    ],
                });
                let stg = staging_buf(&device, "stg", part_len);
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(grid.0, grid.1, grid.2);
                }
                enc.copy_buffer_to_buffer(&part, 0, &stg, 0, (part_len * 4) as u64);
                queue.submit(Some(enc.finish()));
                read_staging(&device, &[(&stg, part_len)]).unwrap().remove(0)
            };
            let want = run(&ip.attn_split, (n_qh as u32, nsplit as u32, 1));
            let got = run(&ip.attn_gqa, (n_kvh as u32, nsplit as u32, 1));
            let st = hd + 2;
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                let tol = if i % st == 0 { 1e-4 } else { 1e-3 * b.abs().max(1.0) };
                assert!(
                    (a - b).abs() <= tol,
                    "case {n_qh}/{n_kvh}/{hd} len {len}: idx {i} (stat {}) {a} vs {b}",
                    i % st
                );
            }
        }
    }

    /// Run the pair Q8_0 matvec (and the generic Q8_0 matvec) over random weights; returns `(pair, generic, cpu)`.
    #[allow(clippy::too_many_arguments)]
    fn q8_pair_case(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base: &crate::shaders::WgpuComputePipelines,
        ip: &InkPipes,
        ty: GgmlType,
        n_in: usize,
        n_out: usize,
        bench: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        use wgpu::util::DeviceExt;
        let mut seed = 0x51_7cc1u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let wf: Vec<f32> = (0..n_in * n_out).map(|_| rnd()).collect();
        let mut wq = Vec::new();
        for row in wf.chunks(n_in) {
            if ty == GgmlType::BF16 {
                wq.extend(row.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()));
            } else {
                tllm_core::ops::quantize_q8_0(row, &mut wq);
            }
        }
        let x: Vec<f32> = (0..n_in).map(|_| rnd()).collect();
        let rb = ty.bytes_for(n_in as u64);
        let mut cpu = vec![0.0f32; n_out];
        let mut deq = vec![0.0f32; n_in];
        for (o, c) in cpu.iter_mut().enumerate() {
            tllm_core::ops::dequant_gguf_row(ty, &wq[o * rb..(o + 1) * rb], &mut deq).unwrap();
            *c = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        }
        let wbuf = crate::shaders::upload_packed_weight(device, "w", &wq);
        let xb = crate::gpu_decode::f32_buf(device, "x", &x);
        let mut res = Vec::new();
        for pair in [true, false] {
            let out = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("o"),
                size: (n_out * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let (pipe, per_wg) = if pair {
                (if ty == GgmlType::BF16 { ip.bf16.as_ref() } else { ip.q8.as_ref() }.unwrap(), 4u32)
            } else {
                let (pp, _) = base.matvec_pipeline_for(ty, n_in).unwrap();
                (pp, if base.sg.is_some() { 4 } else { 1 })
            };
            let (gx, gy) = crate::shaders::tiled_workgroups((n_out as u32).div_ceil(per_wg), 65535);
            let prm = MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: 1, out_tile_x: gx, w_off: 0 };
            let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("p"),
                contents: bytemuck::bytes_of(&prm),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &base.layout_ro_ro_rw,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: xb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
                ],
            });
            let iters = if bench { 200 } else { 1 };
            let t = std::time::Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                for _ in 0..iters {
                    pass.dispatch_workgroups(gx, gy, 1);
                }
            }
            let stg = staging_buf(device, "stg", n_out);
            enc.copy_buffer_to_buffer(&out, 0, &stg, 0, (n_out * 4) as u64);
            queue.submit(Some(enc.finish()));
            let v = read_staging(device, &[(&stg, n_out)]).unwrap().remove(0);
            if bench {
                let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let gb = (wq.len() as f64) / 1e9;
                eprintln!(
                    "BENCH {ty:?} {} n_in={n_in} n_out={n_out}: {us:.1} us  {:.0} GB/s",
                    if pair { "pair" } else { "generic" },
                    gb / us * 1e6
                );
            }
            res.push(v);
        }
        let generic = res.pop().unwrap();
        (res.pop().unwrap(), generic, cpu)
    }

    #[test]
    fn q8_pair_matvec_validates_with_subgroup_caps_and_matches_cpu() {
        let mut v =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::SUBGROUP);
        v.subgroup_stages(naga::valid::ShaderStages::COMPUTE)
            .subgroup_operations(naga::valid::SubgroupOperationSet::all());
        let module = naga::front::wgsl::parse_str(INK_Q8_MV_WGSL).expect("parse");
        v.validate(&module).expect("validate");
        let Ok((_, device, queue)) = crate::device::open_device(None) else {
            assert!(std::env::var_os("TLLM_REQUIRE_GPU_TESTS").is_none(), "no adapter");
            return;
        };
        let base = crate::shaders::WgpuComputePipelines::compile(&device);
        let ip = InkPipes::new(&device, &base);
        if ip.q8.is_none() {
            eprintln!("no SUBGROUP: pair Q8_0 kernel not built");
            return;
        }
        for ty in [GgmlType::Q8_0, GgmlType::BF16] {
            for (n_in, n_out) in [(64usize, 5usize), (2304, 37), (3072, 130), (128, 1)] {
                let (pair, _generic, cpu) = q8_pair_case(&device, &queue, &base, &ip, ty, n_in, n_out, false);
                for (o, (a, b)) in pair.iter().zip(&cpu).enumerate() {
                    assert!((a - b).abs() <= 1e-3 * (n_in as f32).sqrt(), "{ty:?} n_in {n_in} row {o}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_q8_pair_matvec() {
        let Ok((_, device, queue)) = crate::device::open_device(None) else { return };
        let base = crate::shaders::WgpuComputePipelines::compile(&device);
        let ip = InkPipes::new(&device, &base);
        for ty in [GgmlType::Q8_0, GgmlType::BF16] {
            for (n_in, n_out) in [(2304usize, 8192usize), (3072, 2304), (2304, 3072), (2304, 100000)] {
                let _ = q8_pair_case(&device, &queue, &base, &ip, ty, n_in, n_out, true);
            }
        }
    }

    /// The single-barrier subgroup RMSNorm against the shared tree kernel (ragged dims, several rows).
    #[test]
    fn rms_sg_matches_tree_rmsnorm() {
        use wgpu::util::DeviceExt;
        let mut v =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::SUBGROUP);
        v.subgroup_stages(naga::valid::ShaderStages::COMPUTE)
            .subgroup_operations(naga::valid::SubgroupOperationSet::all());
        v.validate(&naga::front::wgsl::parse_str(INK_RMS_SG_WGSL).expect("parse")).expect("validate");
        let Ok((_, device, queue)) = crate::device::open_device(None) else {
            assert!(std::env::var_os("TLLM_REQUIRE_GPU_TESTS").is_none(), "no adapter");
            return;
        };
        let base = crate::shaders::WgpuComputePipelines::compile(&device);
        let ip = InkPipes::new(&device, &base);
        let Some(sg) = ip.rms_sg.as_ref() else {
            eprintln!("no SUBGROUP: rms_sg not built");
            return;
        };
        let mut seed = 5u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        for (rows, dim) in [(1usize, 2304usize), (3, 100), (2, 4096)] {
            let x: Vec<f32> = (0..rows * dim).map(|_| rnd() * 3.0).collect();
            let w: Vec<f32> = (0..dim).map(|_| 1.0 + rnd() * 0.2).collect();
            let xb = crate::gpu_decode::f32_buf(&device, "x", &x);
            let wb = crate::gpu_decode::f32_buf(&device, "w", &w);
            let mut outs = Vec::new();
            for pipe in [sg, &base.rms_norm] {
                let ob = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("o"),
                    size: (rows * dim * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let prm = RmsNormParams { n_rows: rows as u32, dim: dim as u32, eps: 1e-6, wg_x: rows as u32 };
                let pb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("p"),
                    contents: bytemuck::bytes_of(&prm),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &base.layout_ro_ro_rw,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: pb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: xb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: wb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: ob.as_entire_binding() },
                    ],
                });
                let stg = staging_buf(&device, "stg", rows * dim);
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(rows as u32, 1, 1);
                }
                enc.copy_buffer_to_buffer(&ob, 0, &stg, 0, (rows * dim * 4) as u64);
                queue.submit(Some(enc.finish()));
                outs.push(read_staging(&device, &[(&stg, rows * dim)]).unwrap().remove(0));
            }
            for (a, b) in outs[0].iter().zip(&outs[1]) {
                assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{a} vs {b}");
            }
        }
    }

    /// The fused 4-way head norm against four runs of the per-segment head norm kernel.
    #[test]
    fn headnorm4_matches_four_headnorms() {
        use wgpu::util::DeviceExt;
        let Ok((_, device, queue)) = crate::device::open_device(None) else {
            assert!(std::env::var_os("TLLM_REQUIRE_GPU_TESTS").is_none(), "no adapter");
            return;
        };
        let base = crate::shaders::WgpuComputePipelines::compile(&device);
        let ip = InkPipes::new(&device, &base);
        let Some(h4) = ip.headnorm4.as_ref() else { return };
        let mut seed = 11u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let (m, n_qh, n_kvh, hd, n_rel) = (2usize, 6usize, 2usize, 64usize, 16usize);
        let mut mk = |n: usize| -> Vec<f32> { (0..n).map(|_| rnd() * 3.0).collect() };
        let (qi, ki, vi, ri) = (mk(m * n_qh * hd), mk(m * n_kvh * hd), mk(m * n_kvh * hd), mk(m * n_qh * n_rel));
        let (qs, rs, tau) = (mk(n_qh * hd), mk(n_qh * n_rel), vec![1.1f32, 0.9]);
        let fb = |v: &[f32]| crate::gpu_decode::f32_buf(&device, "t", v);
        let (qb, kb, vb, rb, qsb, rsb, tb) = (fb(&qi), fb(&ki), fb(&vi), fb(&ri), fb(&qs), fb(&rs), fb(&tau));
        let out = |n: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("o"),
                size: (n * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let kv_off = 3 * n_kvh * hd; // exercise a non-zero out_off for K and V
        let (nq, nk, nr) = (m * n_qh * hd, kv_off + m * n_kvh * hd, m * n_qh * n_rel);
        let run = |fused: bool| -> Vec<Vec<f32>> {
            let (oq, ok, ov, orl) = (out(nq), out(nk), out(nk), out(nr));
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                let mut go = |pipe: &wgpu::ComputePipeline,
                              layout: &wgpu::BindGroupLayout,
                              bufs: &[&wgpu::Buffer],
                              prm: &[u8],
                              g: u32| {
                    let pb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("p"),
                        contents: prm,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: pb.as_entire_binding() }];
                    for (i, b) in bufs.iter().enumerate() {
                        entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.as_entire_binding() });
                    }
                    let bg =
                        device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(g, 1, 1);
                };
                let eps = 1e-6f32;
                let segs = [
                    (m * n_qh, hd, n_qh, true, true, 0u32, 22.6f32, 0usize),
                    (m * n_kvh, hd, n_kvh, false, false, 0, 22.6, kv_off),
                    (m * n_kvh, hd, n_kvh, false, false, 1, 0.0, kv_off),
                    (m * n_qh, n_rel, n_qh, true, true, 0, 8.0, 0),
                ];
                if fused {
                    let mut seg = [HnSeg::zeroed(); 4];
                    let mut acc = 0u32;
                    for (i, &(rows, vd, heads, sc, tu, mode, thr, off)) in segs.iter().enumerate() {
                        acc += rows as u32;
                        seg[i] = HnSeg {
                            row_end: acc,
                            vec_dim: vd as u32,
                            heads: heads as u32,
                            flags: u32::from(sc) | (u32::from(tu) << 1) | (mode << 2),
                            out_off: off as u32,
                            thr,
                            _a: 0,
                            _b: 0,
                        };
                    }
                    let prm = Headnorm4Params { wg_x: acc, tau_off: 0, eps, _p: 0, seg };
                    go(
                        h4,
                        &ip.l_headnorm4,
                        &[&qb, &kb, &vb, &rb, &qsb, &rsb, &tb, &oq, &ok, &ov, &orl],
                        bytemuck::bytes_of(&prm),
                        acc,
                    );
                } else {
                    let ins = [&qb, &kb, &vb, &rb];
                    let scs = [Some(&qsb), None, None, Some(&rsb)];
                    let outs = [&oq, &ok, &ov, &orl];
                    for (i, &(rows, vd, heads, sc, tu, mode, thr, off)) in segs.iter().enumerate() {
                        let prm = HeadnormParams {
                            n_rows: rows as u32,
                            vec_dim: vd as u32,
                            heads: heads as u32,
                            has_scale: u32::from(sc),
                            use_tau: u32::from(tu),
                            tau_off: 0,
                            out_off: off as u32,
                            mode,
                            thr,
                            eps,
                            wg_x: rows as u32,
                            _p: 0,
                        };
                        let dummy = &qb;
                        go(
                            &ip.headnorm,
                            &base.layout_ro3_rw,
                            &[ins[i], scs[i].unwrap_or(dummy), &tb, outs[i]],
                            bytemuck::bytes_of(&prm),
                            rows as u32,
                        );
                    }
                }
            }
            let sizes = [nq, nk, nk, nr];
            let stgs: Vec<_> = sizes.iter().map(|&n| staging_buf(&device, "s", n)).collect();
            for ((o, st), &n) in [&oq, &ok, &ov, &orl].iter().zip(&stgs).zip(&sizes) {
                enc.copy_buffer_to_buffer(o, 0, st, 0, (n * 4) as u64);
            }
            queue.submit(Some(enc.finish()));
            let reads: Vec<(&wgpu::Buffer, usize)> = stgs.iter().zip(&sizes).map(|(b, &n)| (b, n)).collect();
            read_staging(&device, &reads).unwrap()
        };
        let (a, b) = (run(true), run(false));
        for (x, y) in a.iter().zip(&b) {
            for (p, q) in x.iter().zip(y) {
                assert!((p - q).abs() <= 1e-5 * q.abs().max(1.0), "{p} vs {q}");
            }
        }
    }
}
