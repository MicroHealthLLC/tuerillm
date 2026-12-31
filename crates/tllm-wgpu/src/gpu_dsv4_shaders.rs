//! Private WGSL kernels of the DeepSeek-V4.1 (`deepseek41`) GPU graph (see `gpu_dsv4.rs`).
//!
//! Every kernel takes a uniform block of `u32` words (floats travel as `bitcast<f32>`); storage bindings start at 1
//! (at most 8 per kernel). Element-wise kernels index `(wg.y * wg_x + wg.x) * 256 + lid.x`.

/// Row RMS norm with optional weight: `y[out_row0 + r] = x[in_row0 + r] * rsqrt(mean(x^2) + eps) * w`.
/// One workgroup per row.
pub const DS_RMS_WGSL: &str = r#"
struct P { dim: u32, eps: u32, has_w: u32, in_stride: u32, out_stride: u32, in_row0: u32, out_row0: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg.x;
    let ib = (p.in_row0 + r) * p.in_stride;
    let ob = (p.out_row0 + r) * p.out_stride;
    var ss = 0.0;
    for (var d: u32 = lid.x; d < p.dim; d = d + 256u) {
        let v = x[ib + d];
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { red[lid.x] = red[lid.x] + red[lid.x + st]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.dim) + bitcast<f32>(p.eps));
    for (var d: u32 = lid.x; d < p.dim; d = d + 256u) {
        var o = x[ib + d] * inv;
        if (p.has_w != 0u) { o = o * w[d]; }
        y[ob + d] = o;
    }
}
"#;

/// Hyper-connection mix split (`hc_split` + Sinkhorn) per token: `mm[t][24]` (raw mixes) -> `mix[t][24]` =
/// `pre[4] | post[4] | comb[16]` (`comb[dst + 4 * src]`). `hcw` = `base[24] | scale[3]`. One thread per token.
pub const DS_HC_SPLIT_WGSL: &str = r#"
struct P { m: u32, iters: u32, eps: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> mm: array<f32>;
@group(0) @binding(2) var<storage, read> hcw: array<f32>;
@group(0) @binding(3) var<storage, read_write> mix: array<f32>;

fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x * 64u + lid.x;
    if (t >= p.m) { return; }
    let eps = bitcast<f32>(p.eps);
    let b = t * 24u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        mix[b + i] = sig(mm[b + i] * hcw[24] + hcw[i]) + eps;
        mix[b + 4u + i] = 2.0 * sig(mm[b + 4u + i] * hcw[25] + hcw[4u + i]);
    }
    var c: array<f32, 16>;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        c[i] = mm[b + 8u + i] * hcw[26] + hcw[8u + i];
    }
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        var mx = c[s * 4u];
        for (var d: u32 = 1u; d < 4u; d = d + 1u) { mx = max(mx, c[s * 4u + d]); }
        var sum = 0.0;
        for (var d: u32 = 0u; d < 4u; d = d + 1u) {
            let e = exp(c[s * 4u + d] - mx);
            c[s * 4u + d] = e;
            sum = sum + e;
        }
        for (var d: u32 = 0u; d < 4u; d = d + 1u) { c[s * 4u + d] = c[s * 4u + d] / sum + eps; }
    }
    for (var it: u32 = 0u; it < p.iters; it = it + 1u) {
        if (it > 0u) {
            for (var s: u32 = 0u; s < 4u; s = s + 1u) {
                var sm = eps;
                for (var d: u32 = 0u; d < 4u; d = d + 1u) { sm = sm + c[d + 4u * s]; }
                for (var d: u32 = 0u; d < 4u; d = d + 1u) { c[d + 4u * s] = c[d + 4u * s] / sm; }
            }
        }
        for (var d: u32 = 0u; d < 4u; d = d + 1u) {
            var sm = eps;
            for (var s: u32 = 0u; s < 4u; s = s + 1u) { sm = sm + c[d + 4u * s]; }
            for (var s: u32 = 0u; s < 4u; s = s + 1u) { c[d + 4u * s] = c[d + 4u * s] / sm; }
        }
    }
    for (var i: u32 = 0u; i < 16u; i = i + 1u) { mix[b + 8u + i] = c[i]; }
}
"#;

/// `out[t] = rms(sum_s pre_s * res[t][s]) * w` where `pre` is `mix[t][0..4]` (`mode 1`) or one-hot stream 0 (`mode 0`).
/// Rows `row0 + t` of `res` / `mix` feed output row `t`.
pub const DS_PRE_NORM_WGSL: &str = r#"
struct P { n: u32, hc: u32, eps: u32, mode: u32, row0: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> res: array<f32>;
@group(0) @binding(2) var<storage, read> mix: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> outb: array<f32>;
var<workgroup> red: array<f32, 256>;

fn comb(src: u32, d: u32) -> f32 {
    var acc = 0.0;
    for (var s: u32 = 0u; s < p.hc; s = s + 1u) {
        var pr = 0.0;
        if (p.mode == 1u) { pr = mix[src * 24u + s]; } else if (s == 0u) { pr = 1.0; }
        acc = acc + res[(src * p.hc + s) * p.n + d] * pr;
    }
    return acc;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x;
    let src = p.row0 + t;
    var ss = 0.0;
    for (var d: u32 = lid.x; d < p.n; d = d + 256u) {
        let v = comb(src, d);
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { red[lid.x] = red[lid.x] + red[lid.x + st]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.n) + bitcast<f32>(p.eps));
    for (var d: u32 = lid.x; d < p.n; d = d + 256u) {
        outb[t * p.n + d] = comb(src, d) * inv * w[d];
    }
}
"#;

/// `res[t][dst] = post[dst] * x[t] + sum_src comb[dst + 4 * src] * res[t][src]` (in place; one thread per `(t, d)`).
pub const DS_HC_POST_WGSL: &str = r#"
struct P { m: u32, n: u32, wg_x: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> mix: array<f32>;
@group(0) @binding(3) var<storage, read_write> res: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (idx >= p.m * p.n) { return; }
    let t = idx / p.n;
    let d = idx % p.n;
    var r: array<f32, 4>;
    for (var s: u32 = 0u; s < 4u; s = s + 1u) { r[s] = res[(t * 4u + s) * p.n + d]; }
    let xv = x[idx];
    for (var dst: u32 = 0u; dst < 4u; dst = dst + 1u) {
        var acc = xv * mix[t * 24u + 4u + dst];
        for (var s: u32 = 0u; s < 4u; s = s + 1u) { acc = acc + r[s] * mix[t * 24u + 8u + dst + 4u * s]; }
        res[(t * 4u + dst) * p.n + d] = acc;
    }
}
"#;

/// Engram gate: per `(t, stream)`, `key = rms(kv[s])`, `xs = rms(res[s])`,
/// `dot = sum(xs * key * gate[s]) / sqrt(n)`, `res[s] += value * sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))`.
pub const DS_ENGRAM_WGSL: &str = r#"
struct P { n: u32, hc: u32, eps: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> kv: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read_write> res: array<f32>;
var<workgroup> a: array<f32, 256>;
var<workgroup> b: array<f32, 256>;
var<workgroup> c: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.hc;
    let s = wg.x % p.hc;
    let n = p.n;
    let kb = t * (p.hc + 1u) * n;
    let rb = (t * p.hc + s) * n;
    var sk = 0.0;
    var sx = 0.0;
    var dk = 0.0;
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        let k = kv[kb + s * n + d];
        let x = res[rb + d];
        sk = sk + k * k;
        sx = sx + x * x;
        dk = dk + x * k * gate[s * n + d];
    }
    a[lid.x] = sk; b[lid.x] = sx; c[lid.x] = dk;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) {
            a[lid.x] = a[lid.x] + a[lid.x + st];
            b[lid.x] = b[lid.x] + b[lid.x + st];
            c[lid.x] = c[lid.x] + c[lid.x + st];
        }
        workgroupBarrier();
    }
    let eps = bitcast<f32>(p.eps);
    let ik = 1.0 / sqrt(a[0] / f32(n) + eps);
    let ix = 1.0 / sqrt(b[0] / f32(n) + eps);
    let dot = c[0] * ik * ix / sqrt(f32(n));
    let mag = sqrt(max(abs(dot), 1e-6));
    let sg = select(-1.0, 1.0, dot >= 0.0);
    let g = 1.0 / (1.0 + exp(-(mag * sg)));
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        res[rb + d] = res[rb + d] + kv[kb + p.hc * n + d] * g;
    }
}
"#;

/// In-place NORM-pair RoPE on `buf[(vec0 + v) * vec_len + rot_off ..]` for `v < n_vec`; token `v / heads` sits at
/// position `pos0 + (v / heads) * pos_step`. `inverse != 0` rotates by the negative angle. Tables `[pos][half]`.
pub const DS_ROPE_WGSL: &str = r#"
struct P { n_vec: u32, vec_len: u32, rot_off: u32, half: u32, heads: u32, pos0: u32, pos_step: u32, inverse: u32,
           vec0: u32, wg_x: u32, p10: u32, p11: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> cs: array<f32>;
@group(0) @binding(2) var<storage, read> sn: array<f32>;
@group(0) @binding(3) var<storage, read_write> buf: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (idx >= p.n_vec * p.half) { return; }
    let v = idx / p.half;
    let i = idx % p.half;
    let tok = v / p.heads;
    let pos = p.pos0 + tok * p.pos_step;
    let c = cs[pos * p.half + i];
    var s = sn[pos * p.half + i];
    if (p.inverse != 0u) { s = -s; }
    let o = (p.vec0 + v) * p.vec_len + p.rot_off + 2u * i;
    let x0 = buf[o];
    let x1 = buf[o + 1u];
    buf[o] = x0 * c - x1 * s;
    buf[o + 1u] = x0 * s + x1 * c;
}
"#;

/// Compressor block pooling: block `b0 + j` (tokens `2b`, `2b + 1`): `rms(sum_t ckv_t * softmax_t(csc_t)) * w`.
/// One workgroup per block; output row `j` of `out`.
pub const DS_COMP_POOL_WGSL: &str = r#"
struct P { hd: u32, eps: u32, b0: u32, ratio: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> ckv: array<f32>;
@group(0) @binding(2) var<storage, read> csc: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> outb: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = wg.x;
    let t0 = p.ratio * (p.b0 + j);
    var ss = 0.0;
    for (var d: u32 = lid.x; d < p.hd; d = d + 256u) {
        var v = ckv[t0 * p.hd + d];
        if (p.ratio > 1u) {
            let s0 = csc[t0 * p.hd + d];
            let s1 = csc[(t0 + 1u) * p.hd + d];
            let mx = max(s0, s1);
            let e0 = exp(s0 - mx);
            let e1 = exp(s1 - mx);
            let den = e0 + e1;
            v = v * e0 / den + ckv[(t0 + 1u) * p.hd + d] * e1 / den;
        }
        outb[j * p.hd + d] = v;
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { red[lid.x] = red[lid.x] + red[lid.x + st]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.hd) + bitcast<f32>(p.eps));
    storageBarrier();
    for (var d: u32 = lid.x; d < p.hd; d = d + 256u) {
        outb[j * p.hd + d] = outb[j * p.hd + d] * inv * w[d];
    }
}
"#;

/// Lightning indexer top-k. Per token `t` (position `pos0 + t`, `nv = (pos + 1) / 2` visible compressed rows):
/// score `j` = `sum_h relu(iq_h . ik_j) * iw_h * wscale`; `sel[t][0]` = count, `sel[t][1..]` = selected rows (all
/// rows while `nv <= top_k`, else the top-k by `(score desc, index asc)`). `iq` is already RoPE'd.
pub const DS_IDX_TOPK_WGSL: &str = r#"
struct P { top_k: u32, heads: u32, dim: u32, pos0: u32, max_vis: u32, wscale: u32, ratio: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> iq: array<f32>;
@group(0) @binding(2) var<storage, read> iw: array<f32>;
@group(0) @binding(3) var<storage, read> ik: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<storage, read_write> sel: array<u32>;
var<workgroup> iqs: array<f32, 4096>;
var<workgroup> cnt_a: array<u32, 256>;
var<workgroup> cnt_b: array<u32, 256>;
var<workgroup> bc: array<u32, 2>;

fn key_of(x: f32) -> u32 {
    let b = bitcast<u32>(x);
    return select(b | 0x80000000u, ~b, (b >> 31u) != 0u);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x;
    let tid = lid.x;
    let pos = p.pos0 + t;
    let nv = (pos + 1u) / p.ratio;
    let k = p.top_k;
    let sb = t * (k + 1u);
    if (nv <= k) {
        for (var i: u32 = tid; i < nv; i = i + 256u) { sel[sb + 1u + i] = i; }
        if (tid == 0u) { sel[sb] = nv; }
        return;
    }
    let hd = p.heads * p.dim;
    for (var i: u32 = tid; i < hd; i = i + 256u) { iqs[i] = iq[t * hd + i]; }
    workgroupBarrier();
    let wsc = bitcast<f32>(p.wscale);
    let rb = t * p.max_vis;
    for (var j: u32 = tid; j < nv; j = j + 256u) {
        var acc = 0.0;
        for (var h: u32 = 0u; h < p.heads; h = h + 1u) {
            var dot = 0.0;
            for (var d: u32 = 0u; d < p.dim; d = d + 1u) { dot = dot + iqs[h * p.dim + d] * ik[j * p.dim + d]; }
            acc = acc + max(dot, 0.0) * iw[t * p.heads + h] * wsc;
        }
        scores[rb + j] = acc;
    }
    storageBarrier();
    workgroupBarrier();
    // Largest threshold T with count(key >= T) >= k.
    var thr = 0u;
    for (var bit: i32 = 31; bit >= 0; bit = bit - 1) {
        let cand = thr | (1u << u32(bit));
        var c = 0u;
        for (var j: u32 = tid; j < nv; j = j + 256u) {
            if (key_of(scores[rb + j]) >= cand) { c = c + 1u; }
        }
        cnt_a[tid] = c;
        workgroupBarrier();
        for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
            if (tid < st) { cnt_a[tid] = cnt_a[tid] + cnt_a[tid + st]; }
            workgroupBarrier();
        }
        if (cnt_a[0] >= k) { thr = cand; }
        workgroupBarrier();
    }
    // Per-thread contiguous chunks: counts of > thr and == thr, then exclusive prefixes.
    let chunk = (nv + 255u) / 256u;
    let lo = min(tid * chunk, nv);
    let hi = min(lo + chunk, nv);
    var g = 0u;
    var e = 0u;
    for (var j: u32 = lo; j < hi; j = j + 1u) {
        let kk = key_of(scores[rb + j]);
        if (kk > thr) { g = g + 1u; } else if (kk == thr) { e = e + 1u; }
    }
    cnt_a[tid] = g;
    cnt_b[tid] = e;
    workgroupBarrier();
    if (tid == 0u) {
        var sg = 0u;
        var se = 0u;
        for (var i: u32 = 0u; i < 256u; i = i + 1u) {
            let a = cnt_a[i];
            let b = cnt_b[i];
            cnt_a[i] = sg;
            cnt_b[i] = se;
            sg = sg + a;
            se = se + b;
        }
        bc[0] = sg;
        bc[1] = se;
    }
    workgroupBarrier();
    let n_gt = bc[0];
    var gp = cnt_a[tid];
    var ep = cnt_b[tid];
    for (var j: u32 = lo; j < hi; j = j + 1u) {
        let kk = key_of(scores[rb + j]);
        if (kk > thr) {
            sel[sb + 1u + gp] = j;
            gp = gp + 1u;
        } else if (kk == thr) {
            if (n_gt + ep < k) { sel[sb + 1u + n_gt + ep] = j; }
            ep = ep + 1u;
        }
    }
    if (tid == 0u) { sel[sb] = k; }
}
"#;

/// MQA attention with per-head sinks over the sliding window (raw rows) plus selected compressed rows, then the
/// inverse RoPE of the head output. Output layout `[group][t][head-in-group][hd]` with `gstride` floats per group.
/// One workgroup per `(token, head)`.
pub const DS_ATTN_WGSL: &str = r#"
struct P { hd: u32, rd: u32, window: u32, top_k: u32, pos0: u32, scale: u32, has_comp: u32, hpg: u32,
           nh: u32, m: u32, gstride: u32, half: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> raw: array<f32>;
@group(0) @binding(3) var<storage, read> comp: array<f32>;
@group(0) @binding(4) var<storage, read> sel: array<u32>;
@group(0) @binding(5) var<storage, read> sinks: array<f32>;
@group(0) @binding(6) var<storage, read> cs: array<f32>;
@group(0) @binding(7) var<storage, read> sn: array<f32>;
@group(0) @binding(8) var<storage, read_write> ao: array<f32>;
var<workgroup> qs: array<f32, 512>;
var<workgroup> sc: array<f32, 1024>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.nh;
    let h = wg.x % p.nh;
    let tid = lid.x;
    let pos = p.pos0 + t;
    let hd = p.hd;
    for (var d: u32 = tid; d < hd; d = d + 256u) { qs[d] = q[(t * p.nh + h) * hd + d]; }
    workgroupBarrier();
    let lo = select(0u, pos + 1u - p.window, pos + 1u > p.window);
    let nwin = pos + 1u - lo;
    var ncomp = 0u;
    if (p.has_comp != 0u) { ncomp = sel[t * (p.top_k + 1u)]; }
    let nk = nwin + ncomp;
    let scale = bitcast<f32>(p.scale);
    var mx = sinks[h];
    for (var kk: u32 = tid; kk < nk; kk = kk + 256u) {
        var base = 0u;
        var isw = kk < nwin;
        var dot = 0.0;
        if (isw) {
            base = (lo + kk) * hd;
            for (var d: u32 = 0u; d < hd; d = d + 1u) { dot = dot + qs[d] * raw[base + d]; }
        } else {
            base = sel[t * (p.top_k + 1u) + 1u + (kk - nwin)] * hd;
            for (var d: u32 = 0u; d < hd; d = d + 1u) { dot = dot + qs[d] * comp[base + d]; }
        }
        let s = dot * scale;
        sc[kk] = s;
        mx = max(mx, s);
    }
    red[tid] = mx;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st) { red[tid] = max(red[tid], red[tid + st]); }
        workgroupBarrier();
    }
    let gmax = red[0];
    workgroupBarrier();
    var den = 0.0;
    for (var kk: u32 = tid; kk < nk; kk = kk + 256u) {
        let e = exp(sc[kk] - gmax);
        sc[kk] = e;
        den = den + e;
    }
    red[tid] = den;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st) { red[tid] = red[tid] + red[tid + st]; }
        workgroupBarrier();
    }
    let total = red[0] + exp(sinks[h] - gmax);
    workgroupBarrier();
    let nope = hd - p.rd;
    let g = h / p.hpg;
    let hi = h % p.hpg;
    let ob = g * p.gstride + t * p.hpg * hd + hi * hd;
    for (var pr: u32 = tid; pr < hd / 2u; pr = pr + 256u) {
        var o0 = 0.0;
        var o1 = 0.0;
        for (var kk: u32 = 0u; kk < nk; kk = kk + 1u) {
            let w = sc[kk] / total;
            var base = 0u;
            if (kk < nwin) {
                base = (lo + kk) * hd + 2u * pr;
                o0 = o0 + w * raw[base];
                o1 = o1 + w * raw[base + 1u];
            } else {
                base = sel[t * (p.top_k + 1u) + 1u + (kk - nwin)] * hd + 2u * pr;
                o0 = o0 + w * comp[base];
                o1 = o1 + w * comp[base + 1u];
            }
        }
        let e = 2u * pr;
        if (e >= nope) {
            let i = (e - nope) / 2u;
            let c = cs[pos * p.half + i];
            let s = -sn[pos * p.half + i];
            let r0 = o0 * c - o1 * s;
            let r1 = o0 * s + o1 * c;
            o0 = r0;
            o1 = r1;
        }
        ao[ob + e] = o0;
        ao[ob + e + 1u] = o1;
    }
}
"#;

/// `out[t][g * lora + j] = oa[g * gstride + t * lora + j]`.
pub const DS_REGROUP_WGSL: &str = r#"
struct P { m: u32, g: u32, lora: u32, gstride: u32, wg_x: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> oa: array<f32>;
@group(0) @binding(2) var<storage, read_write> outb: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    let w = p.g * p.lora;
    if (idx >= p.m * w) { return; }
    let t = idx / w;
    let c = idx % w;
    let g = c / p.lora;
    let j = c % p.lora;
    outb[idx] = oa[g * p.gstride + t * p.lora + j];
}
"#;

/// Clamped SwiGLU: `out = silu(min(g, c)) * clamp(u, -c, c)`.
pub const DS_SWIGLU_WGSL: &str = r#"
struct P { len: u32, wg_x: u32, c: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read> u: array<f32>;
@group(0) @binding(3) var<storage, read_write> outb: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (idx >= p.len) { return; }
    let c = bitcast<f32>(p.c);
    let gv = min(g[idx], c);
    outb[idx] = gv / (1.0 + exp(-gv)) * clamp(u[idx], -c, c);
}
"#;
