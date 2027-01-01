//! Private WGSL kernels for the MiniMax-M3.1-Flash (`minimax-m3`) GPU-resident graph.
//!
//! All shaders avoid subgroup extensions so they validate cleanly under portable WebGPU/naga
//! capabilities and run on Metal, Vulkan, and DX12.

/// `ggml_swiglu_oai(gate, up, alpha, limit)` (`LLM_FFN_SWIGLU_OAI` / `minimax_swiglu_oai_f32`
/// in `crates/tllm-cuda/src/minimax_m3.rs:349-415`):
/// ```text
/// g   = (limit > 0) ? min(gate, limit) : gate
/// u   = (limit > 0) ? clamp(up, -limit, limit) : up
/// out = (g * sigmoid(alpha * g)) * (u + 1.0)
/// ```
/// Strictly elementwise (`out` may alias `gate` in-place when bound distinctly or read-write,
/// though we bind `gate`, `up`, and `out` separately to satisfy WGSL aliasing rules).
pub const MM_SWIGLU_OAI_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    alpha: f32,
    limit: f32,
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
    var g = gate[i];
    var u = up[i];
    if (params.limit > 0.0) {
        g = min(g, params.limit);
        u = clamp(u, -params.limit, params.limit);
    }
    let neg_ag = -params.alpha * g;
    let sig = select(1.0 / (1.0 + exp(neg_ag)), 0.0, neg_ag > 88.0);
    out[i] = (g * sig) * (u + 1.0);
}
"#;

/// Partial rotary position embeddings with a `pos0` table offset so cached cos/sin tables
/// never need slicing per forward step. Supports both half-split NEOX (`neox != 0`) and
/// interleaved consecutive pairs (`neox == 0`).
pub const MM_ROPE_PARTIAL_WGSL: &str = r#"
struct Params {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    pos0: u32,
    neox: u32,
    wg_x: u32,
    _p: u32,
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
    let pos = params.pos0 + t;

    let c = cos_tbl[pos * half + k];
    let s = sin_tbl[pos * half + k];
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

/// Append `m` projected rows of width `row_dim` (`n_kvh * head_dim`) into a per-layer KV cache
/// starting at token offset `pos0`.
pub const MM_KV_APPEND_WGSL: &str = r#"
struct Params {
    len: u32,
    dst_off: u32,
    wg_x: u32,
    _p: u32,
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
    dst[params.dst_off + i] = src[i];
}
"#;

/// Dense causal GQA online-softmax Flash-Attention over `[cap][n_kvh * head_dim]` KV caches
/// (phase 1: exact for `seq_len <= idx_top_k`; phase 2 TODO: sparse indexer gating).
/// Dispatch grid: `(n_qh, n_tokens, 1)`. Supports `head_dim <= 256`.
pub const MM_GQA_ATTN_WGSL: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    pos0: u32,
    scale: f32,
    n_tokens: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<f32, 256>;
var<workgroup> sc: array<f32, 128>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let tok = wg.y;
    let tid = lid.x;
    if (h >= params.n_qh || tok >= params.n_tokens) {
        return;
    }
    let hd = params.hd;
    let group = max(params.n_qh / params.n_kvh, 1u);
    let kvh = min(h / group, params.n_kvh - 1u);
    let kvd = params.n_kvh * hd;
    let qbase = (tok * params.n_qh + h) * hd;
    let len = params.pos0 + tok + 1u;

    for (var d: u32 = tid; d < hd; d = d + 128u) {
        qs[d] = q[qbase + d];
    }
    workgroupBarrier();

    var mx: f32 = -3.0e38;
    var l: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;

    var start: u32 = 0u;
    loop {
        if (start >= len) {
            break;
        }
        let n = min(128u, len - start);
        var s: f32 = -3.0e38;
        if (tid < n) {
            let kb = (start + tid) * kvd + kvh * hd;
            var dot_acc: f32 = 0.0;
            for (var d: u32 = 0u; d < hd; d = d + 1u) {
                dot_acc = dot_acc + qs[d] * kc[kb + d];
            }
            s = dot_acc * params.scale;
        }
        red[tid] = s;
        workgroupBarrier();
        for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
            if (tid < st) {
                red[tid] = max(red[tid], red[tid + st]);
            }
            workgroupBarrier();
        }
        let bm = max(mx, red[0]);
        workgroupBarrier();
        var corr: f32 = 0.0;
        if (mx > -1.0e38) {
            corr = exp(mx - bm);
        }
        var p: f32 = 0.0;
        if (tid < n) {
            p = exp(s - bm);
        }
        sc[tid] = p;
        workgroupBarrier();

        l = l * corr;
        acc0 = acc0 * corr;
        acc1 = acc1 * corr;
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            let w = sc[j];
            l = l + w;
            let vb = (start + j) * kvd + kvh * hd;
            if (tid < hd) {
                acc0 = acc0 + w * vc[vb + tid];
            }
            if (tid + 128u < hd) {
                acc1 = acc1 + w * vc[vb + tid + 128u];
            }
        }
        mx = bm;
        workgroupBarrier();
        start = start + 128u;
    }

    let inv = 1.0 / max(l, 1.0e-30);
    if (tid < hd) {
        out[qbase + tid] = acc0 * inv;
    }
    if (tid + 128u < hd) {
        out[qbase + tid + 128u] = acc1 * inv;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("WGSL validation failed for {name}:\n{e:#?}"));
    }

    #[test]
    fn minimax_m3_shaders_parse_and_validate_with_naga() {
        for (name, src) in [
            ("MM_SWIGLU_OAI_WGSL", MM_SWIGLU_OAI_WGSL),
            ("MM_ROPE_PARTIAL_WGSL", MM_ROPE_PARTIAL_WGSL),
            ("MM_KV_APPEND_WGSL", MM_KV_APPEND_WGSL),
            ("MM_GQA_ATTN_WGSL", MM_GQA_ATTN_WGSL),
        ] {
            validate(name, src);
        }
    }
}
