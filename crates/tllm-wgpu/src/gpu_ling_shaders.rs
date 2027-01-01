//! Private WGSL kernels of the Ling-3.2-Air (`bailingmoe3`) GPU-resident graph (see `gpu_ling.rs`).
//!
//! Every kernel takes a uniform block of `u32` words (floats travel as `bitcast<f32>`); storage bindings start at 1.
//! At most 8 storage buffers per kernel (the portable limit).

/// KDA depthwise causal conv + SiLU of one of the `q` / `k` / `v` projections. `state` holds the previous `k - 1` raw
/// inputs `[j][ch]` (oldest first) at `s_off`; the conv taps of channel `c` sit at `w[w_off + c * k ..]`; the output
/// rows `[t][ch]` go to `y[y_off ..]`.
pub const LING_KDA_CONV_WGSL: &str = r#"
struct P { ch: u32, k: u32, n_tok: u32, w_off: u32, s_off: u32, y_off: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = wg.x * 256u + lid.x;
    if (c >= p.ch) { return; }
    let hist = p.k - 1u;
    for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
        let cur = inp[t * p.ch + c];
        var acc = 0.0;
        for (var j: u32 = 0u; j < hist; j = j + 1u) {
            acc = acc + w[p.w_off + c * p.k + j] * state[p.s_off + j * p.ch + c];
        }
        acc = acc + w[p.w_off + c * p.k + hist] * cur;
        y[p.y_off + t * p.ch + c] = acc / (1.0 + exp(-acc));
        for (var j: u32 = 0u; j + 1u < hist; j = j + 1u) {
            state[p.s_off + j * p.ch + c] = state[p.s_off + (j + 1u) * p.ch + c];
        }
        state[p.s_off + (hist - 1u) * p.ch + c] = cur;
    }
}
"#;

/// KDA delta-rule step (one workgroup per head, one thread per value row `j`, tokens sequential): l2-normalises `q` /
/// `k`, builds the per-channel decay `exp(lower * sigmoid((f + dt_b) * a))`, runs
/// `S[j][i] *= decay[i]; d = beta (v[j] - S[j].k); S[j][i] += k[i] d; o[j] = S[j].q / sqrt(hd)`, RMS-normalises the head
/// output (`onorm`) and gates it with `sigmoid(g)`.
/// `cqkv` = `[q | k | v]` blocks of `m * di` conv outputs; `adt` = `[a (nh) | dt_b (di)]`.
pub const LING_KDA_STEP_WGSL: &str = r#"
struct P { hd: u32, nh: u32, m: u32, eps: u32, lower: u32, scale: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> cqkv: array<f32>;
@group(0) @binding(2) var<storage, read> f: array<f32>;
@group(0) @binding(3) var<storage, read> gg: array<f32>;
@group(0) @binding(4) var<storage, read> braw: array<f32>;
@group(0) @binding(5) var<storage, read> adt: array<f32>;
@group(0) @binding(6) var<storage, read> onorm: array<f32>;
@group(0) @binding(7) var<storage, read_write> st: array<f32>;
@group(0) @binding(8) var<storage, read_write> y: array<f32>;

var<workgroup> sq: array<f32, 128>;
var<workgroup> sk: array<f32, 128>;
var<workgroup> sdec: array<f32, 128>;
var<workgroup> red: array<f32, 128>;

fn reduce_sum(j: u32, v: f32) -> f32 {
    red[j] = v;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
        if (j < s) { red[j] = red[j] + red[j + s]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let j = lid.x;
    let hd = p.hd;
    let di = p.nh * hd;
    let on = j < hd;
    let eps = bitcast<f32>(p.eps);
    let lower = bitcast<f32>(p.lower);
    let scale = bitcast<f32>(p.scale);
    let a_h = adt[h];
    let base = (h * hd + j) * hd;
    for (var t: u32 = 0u; t < p.m; t = t + 1u) {
        let off = t * di + h * hd + j;
        var qv = 0.0;
        var kv = 0.0;
        var vv = 0.0;
        if (on) {
            qv = cqkv[off];
            kv = cqkv[p.m * di + off];
            vv = cqkv[2u * p.m * di + off];
        }
        let qs = 1.0 / sqrt(reduce_sum(j, qv * qv) + eps);
        let ks = 1.0 / sqrt(reduce_sum(j, kv * kv) + eps);
        sq[j] = qv * qs;
        sk[j] = kv * ks;
        var dec = 0.0;
        if (on) {
            let gpre = f[off] + adt[p.nh + h * hd + j];
            dec = exp(lower / (1.0 + exp(-(gpre * a_h))));
        }
        sdec[j] = dec;
        workgroupBarrier();
        let beta = 1.0 / (1.0 + exp(-braw[t * p.nh + h]));
        var o = 0.0;
        if (on) {
            var kvm = 0.0;
            for (var i: u32 = 0u; i < hd; i = i + 1u) {
                let s = st[base + i] * sdec[i];
                st[base + i] = s;
                kvm = kvm + s * sk[i];
            }
            let d = (vv - kvm) * beta;
            var acc = 0.0;
            for (var i: u32 = 0u; i < hd; i = i + 1u) {
                let s = st[base + i] + sk[i] * d;
                st[base + i] = s;
                acc = acc + s * sq[i];
            }
            o = acc * scale;
        }
        let inv = 1.0 / sqrt(reduce_sum(j, o * o) / f32(hd) + eps);
        if (on) {
            let g = gg[off];
            y[off] = o * inv * onorm[j] / (1.0 + exp(-g));
        }
        workgroupBarrier();
    }
}
"#;

/// MLA latent K row: `cache[pos0 + t] = [rms_norm(kva[..lat]) * w | rope(kva[lat..])]`. One workgroup per token.
/// `rope_mode`: 0 = consecutive pairs, 1 = half-split (NEOX).
pub const LING_MLA_KV_WGSL: &str = r#"
struct P { lat: u32, rope: u32, row: u32, pos0: u32, eps: u32, half: u32, neox: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> kva: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> cs: array<f32>;
@group(0) @binding(4) var<storage, read> sn: array<f32>;
@group(0) @binding(5) var<storage, read_write> cache: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x;
    let tid = lid.x;
    let src = t * p.row;
    let dst = (p.pos0 + t) * p.row;
    var ss = 0.0;
    for (var r: u32 = tid; r < p.lat; r = r + 256u) {
        let v = kva[src + r];
        ss = ss + v * v;
    }
    red[tid] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.lat) + bitcast<f32>(p.eps));
    for (var r: u32 = tid; r < p.lat; r = r + 256u) {
        cache[dst + r] = kva[src + r] * inv * w[r];
    }
    if (p.half != 0u) {
        for (var i: u32 = tid; i < p.half; i = i + 256u) {
            var a = 2u * i;
            var b = 2u * i + 1u;
            if (p.neox != 0u) { a = i; b = i + p.half; }
            let c = cs[(p.pos0 + t) * p.half + i];
            let s = sn[(p.pos0 + t) * p.half + i];
            let x0 = kva[src + p.lat + a];
            let x1 = kva[src + p.lat + b];
            cache[dst + p.lat + a] = x0 * c - x1 * s;
            cache[dst + p.lat + b] = x0 * s + x1 * c;
        }
    }
}
"#;

/// MLA query: `qabs[t][h] = [k_b[h] . q_nope (lat) | rope(q_pe) (rope)]`. One workgroup per `(token, head)`.
/// `k_b` is `[head][lat][nope]`.
pub const LING_MLA_Q_WGSL: &str = r#"
struct P { nh: u32, nope: u32, rope: u32, lat: u32, pos0: u32, half: u32, neox: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kb: array<f32>;
@group(0) @binding(3) var<storage, read> cs: array<f32>;
@group(0) @binding(4) var<storage, read> sn: array<f32>;
@group(0) @binding(5) var<storage, read_write> qabs: array<f32>;
var<workgroup> qn: array<f32, 512>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.nh;
    let h = wg.x % p.nh;
    let tid = lid.x;
    let qh = p.nope + p.rope;
    let src = (t * p.nh + h) * qh;
    let dst = (t * p.nh + h) * (p.lat + p.rope);
    for (var d: u32 = tid; d < p.nope; d = d + 256u) {
        qn[d] = q[src + d];
    }
    workgroupBarrier();
    for (var r: u32 = tid; r < p.lat; r = r + 256u) {
        let row = (h * p.lat + r) * p.nope;
        var acc = 0.0;
        for (var d: u32 = 0u; d < p.nope; d = d + 1u) {
            acc = acc + kb[row + d] * qn[d];
        }
        qabs[dst + r] = acc;
    }
    if (p.half != 0u) {
        for (var i: u32 = tid; i < p.half; i = i + 256u) {
            var a = 2u * i;
            var b = 2u * i + 1u;
            if (p.neox != 0u) { a = i; b = i + p.half; }
            let c = cs[(p.pos0 + t) * p.half + i];
            let s = sn[(p.pos0 + t) * p.half + i];
            let x0 = q[src + p.nope + a];
            let x1 = q[src + p.nope + b];
            qabs[dst + p.lat + a] = x0 * c - x1 * s;
            qabs[dst + p.lat + b] = x0 * s + x1 * c;
        }
    }
}
"#;

/// MLA attention over the latent cache rows `[lat | k_pe]` (single shared KV head): online-softmax flash loop, one
/// workgroup per `(token, head)`, positions in blocks of 256. Output `olat[t][h][lat]` (`lat <= 1024`).
pub const LING_MLA_ATTN_WGSL: &str = r#"
struct P { nh: u32, lat: u32, rope: u32, pos0: u32, scale: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> qabs: array<f32>;
@group(0) @binding(2) var<storage, read> cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> olat: array<f32>;
var<workgroup> sq: array<f32, 1280>;
var<workgroup> sc: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.nh;
    let h = wg.x % p.nh;
    let tid = lid.x;
    let row = p.lat + p.rope;
    let qbase = (t * p.nh + h) * row;
    let pos = p.pos0 + t;
    let scale = bitcast<f32>(p.scale);
    for (var d: u32 = tid; d < row; d = d + 256u) {
        sq[d] = qabs[qbase + d];
    }
    workgroupBarrier();
    var mx = -3.0e38;
    var l = 0.0;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    let n_blk = (pos + 256u) / 256u;
    for (var blk: u32 = 0u; blk < n_blk; blk = blk + 1u) {
        let j = blk * 256u + tid;
        var s = -3.0e38;
        if (j <= pos) {
            var dot = 0.0;
            let cb = j * row;
            for (var d: u32 = 0u; d < row; d = d + 1u) {
                dot = dot + sq[d] * cache[cb + d];
            }
            s = dot * scale;
        }
        red[tid] = s;
        workgroupBarrier();
        for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
            if (tid < st) { red[tid] = max(red[tid], red[tid + st]); }
            workgroupBarrier();
        }
        let bm = red[0];
        workgroupBarrier();
        let nmx = max(mx, bm);
        var corr = 0.0;
        if (mx > -1.0e38) { corr = exp(mx - nmx); }
        var pj = 0.0;
        if (j <= pos) { pj = exp(s - nmx); }
        sc[tid] = pj;
        workgroupBarrier();
        let cnt = min(256u, pos + 1u - blk * 256u);
        var lsum = 0.0;
        var a0 = acc0 * corr;
        var a1 = acc1 * corr;
        var a2 = acc2 * corr;
        var a3 = acc3 * corr;
        for (var jj: u32 = 0u; jj < cnt; jj = jj + 1u) {
            let w = sc[jj];
            lsum = lsum + w;
            let cb = (blk * 256u + jj) * row;
            if (tid < p.lat) { a0 = a0 + w * cache[cb + tid]; }
            if (tid + 256u < p.lat) { a1 = a1 + w * cache[cb + tid + 256u]; }
            if (tid + 512u < p.lat) { a2 = a2 + w * cache[cb + tid + 512u]; }
            if (tid + 768u < p.lat) { a3 = a3 + w * cache[cb + tid + 768u]; }
        }
        acc0 = a0; acc1 = a1; acc2 = a2; acc3 = a3;
        l = l * corr + lsum;
        mx = nmx;
        workgroupBarrier();
    }
    let inv = 1.0 / max(l, 1.0e-30);
    let ob = (t * p.nh + h) * p.lat;
    if (tid < p.lat) { olat[ob + tid] = acc0 * inv; }
    if (tid + 256u < p.lat) { olat[ob + tid + 256u] = acc1 * inv; }
    if (tid + 512u < p.lat) { olat[ob + tid + 512u] = acc2 * inv; }
    if (tid + 768u < p.lat) { olat[ob + tid + 768u] = acc3 * inv; }
}
"#;

/// MLA value expansion + optional head gate:
/// - `p.no_gate == 0u` (Ling default): `ctx[t][h][d] = sigmoid(gate[t][h]) * sum_r v_b[h][d][r] * olat[t][h][r]`.
/// - `p.no_gate != 0u` (No-gate MLA): `ctx[t][h][d] = sum_r v_b[h][d][r] * olat[t][h][r]` without reading `gate`.
///
/// One workgroup per `(token, head)`; `v_b` is `[head][v][lat]`.
pub const LING_MLA_VB_WGSL: &str = r#"
struct P { nh: u32, lat: u32, vh: u32, no_gate: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> olat: array<f32>;
@group(0) @binding(2) var<storage, read> vb: array<f32>;
@group(0) @binding(3) var<storage, read> gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> ctx: array<f32>;
var<workgroup> so: array<f32, 1024>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.nh;
    let h = wg.x % p.nh;
    let tid = lid.x;
    let ob = (t * p.nh + h) * p.lat;
    for (var r: u32 = tid; r < p.lat; r = r + 256u) {
        so[r] = olat[ob + r];
    }
    workgroupBarrier();
    var g = 1.0;
    if (p.no_gate == 0u) {
        g = 1.0 / (1.0 + exp(-gate[t * p.nh + h]));
    }
    for (var d: u32 = tid; d < p.vh; d = d + 256u) {
        let row = (h * p.vh + d) * p.lat;
        var acc = 0.0;
        for (var r: u32 = 0u; r < p.lat; r = r + 1u) {
            acc = acc + vb[row + r] * so[r];
        }
        ctx[(t * p.nh + h) * p.vh + d] = acc * g;
    }
}
"#;

/// The MoE router (sigmoid gate + selection bias) with DeepSeek-V3 group-limited selection and the two
/// `MUL_MAT_ID` job tables written right after the top-k pick (see `ink_route_fused_wgsl`).
/// The two extra uniform words carry `n_groups` and `groups_used`.
pub fn ling_route_wgsl() -> String {
    let src = crate::moe_shaders::MOE_ROUTE_WGSL;
    let src = src.replace(
        "    weights_scale: f32,\n    _p: u32,\n};",
        "    weights_scale: f32,\n    _p: u32,\n    n_groups: u32,\n    groups_used: u32,\n    _q0: u32,\n    _q1: u32,\n};",
    );
    assert!(src.contains("n_groups: u32"), "route shader params anchor moved");
    let src = src.replace(
        "@group(0) @binding(3) var<storage, read_write> route_out: array<u32>;",
        "@group(0) @binding(3) var<storage, read_write> route_out: array<u32>;\n\
         @group(0) @binding(4) var<storage, read_write> jobs_gu: array<u32>;\n\
         @group(0) @binding(5) var<storage, read_write> jobs_dn: array<u32>;\n\
         @group(0) @binding(6) var<storage, read_write> hist: array<u32>;",
    );
    let pick = "        let top_k = min(params.top_k, n_exp);\n";
    assert!(src.contains(pick), "route shader top-k anchor moved");
    let src = src.replace(
        pick,
        &format!(
            "{pick}        if (params.n_groups > 1u) {{\n\
             \x20           let per = n_exp / params.n_groups;\n\
             \x20           var gsel: array<u32, 64>;\n\
             \x20           var gsc: array<f32, 64>;\n\
             \x20           let ng = min(params.n_groups, 64u);\n\
             \x20           for (var g: u32 = 0u; g < ng; g = g + 1u) {{\n\
             \x20               var t1: f32 = -3.0e38;\n\
             \x20               var t2: f32 = -3.0e38;\n\
             \x20               for (var i: u32 = g * per; i < (g + 1u) * per; i = i + 1u) {{\n\
             \x20                   let rk = ranks[i];\n\
             \x20                   if (rk > t1) {{ t2 = t1; t1 = rk; }} else if (rk > t2) {{ t2 = rk; }}\n\
             \x20               }}\n\
             \x20               gsc[g] = t1 + t2;\n\
             \x20               gsel[g] = 0u;\n\
             \x20           }}\n\
             \x20           for (var k: u32 = 0u; k < params.groups_used; k = k + 1u) {{\n\
             \x20               var bg: u32 = 0u;\n\
             \x20               var bs: f32 = -3.0e38;\n\
             \x20               for (var g: u32 = 0u; g < ng; g = g + 1u) {{\n\
             \x20                   if (gsel[g] == 0u && gsc[g] > bs) {{ bs = gsc[g]; bg = g; }}\n\
             \x20               }}\n\
             \x20               gsel[bg] = 1u;\n\
             \x20           }}\n\
             \x20           for (var i: u32 = 0u; i < n_exp; i = i + 1u) {{\n\
             \x20               if (gsel[min(i / per, 63u)] == 0u) {{ used[i] = 1u; }}\n\
             \x20           }}\n\
             \x20       }}\n"
        ),
    );
    let anchor = "            route_out[out_base + k * 2u] = best_i;\n";
    assert!(src.contains(anchor), "route shader anchor moved");
    src.replace(
        anchor,
        &format!(
            "{anchor}            {{\n\
             \x20               let slot = r * params.top_k + k;\n\
             \x20               let jb = slot * 10u;\n\
             \x20               jobs_gu[jb] = best_i; jobs_gu[jb + 1u] = 1u; jobs_gu[jb + 2u] = r;\n\
             \x20               jobs_dn[jb] = best_i; jobs_dn[jb + 1u] = 1u; jobs_dn[jb + 2u] = slot;\n\
             \x20               for (var z: u32 = 3u; z < 10u; z = z + 1u) {{ jobs_gu[jb + z] = 0u; jobs_dn[jb + z] = 0u; }}\n\
             \x20               jobs_gu[jb + 6u] = slot; jobs_dn[jb + 6u] = slot;\n\
             \x20               if (r + 1u == params.n_tokens) {{ hist[params._p + k] = best_i; }}\n\
             \x20           }}\n"
        ),
    )
}
