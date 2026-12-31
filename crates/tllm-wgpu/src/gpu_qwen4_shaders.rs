//! Private WGSL kernels of the Qwen4-35B-A3B (`qwen4exp`) GPU-resident graph (see `gpu_qwen4.rs`).
//!
//! Every kernel takes a uniform block of `u32` words (floats travel as `bitcast<f32>`); storage bindings start at 1.
//! At most 8 storage buffers per kernel (the portable limit).

/// Replicate the embedding row over the `hc` residual streams: `res[t][s][d] = emb[t][d]`.
pub const Q4_EXPAND_WGSL: &str = r#"
struct P { m: u32, n: u32, hc: u32, wg_x: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> emb: array<f32>;
@group(0) @binding(2) var<storage, read_write> res: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    let hcn = p.hc * p.n;
    if (idx >= p.m * hcn) { return; }
    let t = idx / hcn;
    let d = (idx % hcn) % p.n;
    res[idx] = emb[t * p.n + d];
}
"#;

/// MTP (NextN) input stage: row `t` of the `eh_proj` input, once per hyper-connection stream `s`:
/// `eh[t][s] = [ rms(emb[emb_row0 + t]) * enorm | h[h_row0 + t][s] * rsqrt(mean_{hc*n}(h^2) + eps) * hnorm[s] ]`
/// (the trunk residual is normed as one `hc * n` vector, the embedding per `n`). One workgroup per row.
pub const Q4_MTP_IN_WGSL: &str = r#"
struct P { n: u32, hc: u32, eps: u32, emb_row0: u32, h_row0: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> emb: array<f32>;
@group(0) @binding(2) var<storage, read> hh: array<f32>;
@group(0) @binding(3) var<storage, read> enorm: array<f32>;
@group(0) @binding(4) var<storage, read> hnorm: array<f32>;
@group(0) @binding(5) var<storage, read_write> eh: array<f32>;
var<workgroup> red_e: array<f32, 256>;
var<workgroup> red_h: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x;
    let n = p.n;
    let hcn = p.hc * n;
    let ebase = (p.emb_row0 + t) * n;
    let hbase = (p.h_row0 + t) * hcn;
    var se = 0.0;
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        let v = emb[ebase + d];
        se = se + v * v;
    }
    var sh = 0.0;
    for (var d: u32 = lid.x; d < hcn; d = d + 256u) {
        let v = hh[hbase + d];
        sh = sh + v * v;
    }
    red_e[lid.x] = se;
    red_h[lid.x] = sh;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) {
            red_e[lid.x] = red_e[lid.x] + red_e[lid.x + st];
            red_h[lid.x] = red_h[lid.x] + red_h[lid.x + st];
        }
        workgroupBarrier();
    }
    let eps = bitcast<f32>(p.eps);
    let inv_e = 1.0 / sqrt(red_e[0] / f32(n) + eps);
    let inv_h = 1.0 / sqrt(red_h[0] / f32(hcn) + eps);
    for (var s: u32 = 0u; s < p.hc; s = s + 1u) {
        let ob = (t * p.hc + s) * 2u * n;
        for (var d: u32 = lid.x; d < n; d = d + 256u) {
            eh[ob + d] = emb[ebase + d] * inv_e * enorm[d];
            eh[ob + n + d] = hh[hbase + s * n + d] * inv_h * hnorm[s * n + d];
        }
    }
}
"#;

/// Hyper-connection input stage: optionally folds the previous block into the streams
/// (`res[s] += blk * 2 * sigmoid(inj[s])`), then the per-stream RMS norm `xn = res * rsqrt(mean(res^2) + eps) * w`.
/// One workgroup per `(row, stream)`; reads residual / block / inject row `row0 + row`, writes `xn` row `row`.
pub const Q4_HC_IN_WGSL: &str = r#"
struct P { n: u32, hc: u32, eps: u32, combine: u32, row0: u32, rows: u32, istride: u32, ioff: u32, iscale: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> res: array<f32>;
@group(0) @binding(2) var<storage, read> nw: array<f32>;
@group(0) @binding(3) var<storage, read> blk: array<f32>;
@group(0) @binding(4) var<storage, read> inj: array<f32>;
@group(0) @binding(5) var<storage, read_write> xn: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let t = row / p.hc;
    let s = row % p.hc;
    let src_t = p.row0 + t;
    let n = p.n;
    let base = (src_t * p.hc + s) * n;
    let xbase = (t * p.hc + s) * n;
    var w = 0.0;
    if (p.combine != 0u) {
        w = 2.0 / (1.0 + exp(-inj[src_t * p.istride + p.ioff + s] * bitcast<f32>(p.iscale)));
    }
    var ss = 0.0;
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        var v = res[base + d];
        if (p.combine != 0u) {
            v = v + blk[src_t * n + d] * w;
            res[base + d] = v;
        }
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { red[lid.x] = red[lid.x] + red[lid.x + st]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(n) + bitcast<f32>(p.eps));
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        xn[xbase + d] = res[base + d] * inv * nw[s * n + d];
    }
}
"#;

/// `lo = silu(li[..lr] / hc)`, `inj = li[lr..] / hc` per row.
pub const Q4_HC_ACT_WGSL: &str = r#"
struct P { m: u32, lr: u32, ni: u32, inv_hc: u32, wg_x: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> li: array<f32>;
@group(0) @binding(2) var<storage, read_write> lo: array<f32>;
@group(0) @binding(3) var<storage, read_write> inj: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    let stride = p.lr + p.ni;
    if (idx >= p.m * stride) { return; }
    let t = idx / stride;
    let j = idx % stride;
    let v = li[idx] * bitcast<f32>(p.inv_hc);
    if (j < p.lr) {
        lo[t * p.lr + j] = v / (1.0 + exp(-v));
    } else {
        inj[t * p.ni + (j - p.lr)] = v;
    }
}
"#;

/// `mixed[t][d] = mean_s(xn[t][s][d] * sigmoid(gate[t][s][d]))`.
pub const Q4_HC_MIX_WGSL: &str = r#"
struct P { m: u32, n: u32, hc: u32, inv_hc: u32, wg_x: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> xn: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read_write> mixed: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (idx >= p.m * p.n) { return; }
    let t = idx / p.n;
    let d = idx % p.n;
    var acc = 0.0;
    for (var s: u32 = 0u; s < p.hc; s = s + 1u) {
        let k = (t * p.hc + s) * p.n + d;
        acc = acc + xn[k] / (1.0 + exp(-gate[k]));
    }
    mixed[idx] = acc * bitcast<f32>(p.inv_hc);
}
"#;

/// Gated-DeltaNet depthwise causal conv + SiLU over the `x` columns (`[0, ch)`) of the merged `[x | z]` rows (`zstride`).
/// `state` holds the previous `k - 1` raw inputs `[j][ch]` (oldest first).
pub const Q4_DN_CONV_WGSL: &str = r#"
struct P { ch: u32, k: u32, n_tok: u32, zstride: u32 };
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
        let cur = inp[t * p.zstride + c];
        var acc = 0.0;
        for (var j: u32 = 0u; j < hist; j = j + 1u) {
            acc = acc + w[c * p.k + j] * state[j * p.ch + c];
        }
        acc = acc + w[c * p.k + hist] * cur;
        for (var j: u32 = 0u; j + 1u < hist; j = j + 1u) {
            state[j * p.ch + c] = state[(j + 1u) * p.ch + c];
        }
        state[(hist - 1u) * p.ch + c] = cur;
        y[t * p.ch + c] = acc / (1.0 + exp(-acc));
    }
}
"#;

/// Gated DeltaNet recurrence with the Qwen4 conventions: value head `n` reads key head `n % nk` (tiled order), q / k are
/// L2-normalised in-kernel (`q * q_scale`), `beta` / `alpha` come from one merged `[beta (nv) | alpha (nv)]` row.
/// One workgroup per `(value head, 32-column tile)`; 4 row groups of `dk / 4` state rows live in registers.
pub const Q4_DN_STEP_WGSL: &str = r#"
struct P { dk: u32, dv: u32, nk: u32, nv: u32, n_tok: u32, qkv_stride: u32, q_scale: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> ba: array<f32>;
@group(0) @binding(3) var<storage, read> adt: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;

var<workgroup> qs: array<f32, 256>;
var<workgroup> ks: array<f32, 256>;
var<workgroup> rkv: array<f32, 128>;
var<workgroup> ro: array<f32, 128>;
var<workgroup> rq: array<f32, 128>;
var<workgroup> rk: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let lid = lidv.x;
    let dk = p.dk;
    let dv = p.dv;
    let tiles = (dv + 31u) / 32u;
    let n = wg.x / tiles;
    let lc = lid & 31u;
    let rg = lid >> 5u;
    let j = (wg.x % tiles) * 32u + lc;
    let live = j < dv;
    let kh = n % p.nk;
    let rows = dk / 4u;
    let r0 = rg * rows;
    let sbase = n * dk * dv;
    let an = adt[n];
    let dtb = adt[p.nv + n];
    let qsc = bitcast<f32>(p.q_scale);
    var st: array<f32, 64>;
    for (var i: u32 = 0u; i < rows; i = i + 1u) {
        st[i] = select(0.0, state[sbase + (r0 + i) * dv + j], live);
    }
    for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
        let qb = t * p.qkv_stride;
        workgroupBarrier();
        var sq = 0.0;
        var sk = 0.0;
        for (var i: u32 = lid; i < dk; i = i + 128u) {
            let qv = qkv[qb + kh * dk + i];
            let kv = qkv[qb + p.nk * dk + kh * dk + i];
            qs[i] = qv;
            ks[i] = kv;
            sq = sq + qv * qv;
            sk = sk + kv * kv;
        }
        rq[lid] = sq;
        rk[lid] = sk;
        workgroupBarrier();
        for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
            if (lid < s) {
                rq[lid] = rq[lid] + rq[lid + s];
                rk[lid] = rk[lid] + rk[lid + s];
            }
            workgroupBarrier();
        }
        let qn = qsc / max(sqrt(rq[0]), 1e-6);
        let kn = 1.0 / max(sqrt(rk[0]), 1e-6);
        workgroupBarrier();
        for (var i: u32 = lid; i < dk; i = i + 128u) {
            qs[i] = qs[i] * qn;
            ks[i] = ks[i] * kn;
        }
        workgroupBarrier();
        let xa = ba[t * 2u * p.nv + p.nv + n] + dtb;
        let sp = select(log(1.0 + exp(xa)), xa, xa > 20.0);
        let decay = exp(an * sp);
        let bt = 1.0 / (1.0 + exp(-ba[t * 2u * p.nv + n]));
        var kv = 0.0;
        for (var i: u32 = 0u; i < rows; i = i + 1u) {
            kv = kv + st[i] * decay * ks[r0 + i];
        }
        rkv[lid] = kv;
        workgroupBarrier();
        kv = rkv[lc] + rkv[32u + lc] + rkv[64u + lc] + rkv[96u + lc];
        let vj = select(0.0, qkv[qb + 2u * p.nk * dk + n * dv + j], live);
        let delta = bt * (vj - kv);
        var acc = 0.0;
        for (var i: u32 = 0u; i < rows; i = i + 1u) {
            st[i] = st[i] * decay + ks[r0 + i] * delta;
            acc = acc + st[i] * qs[r0 + i];
        }
        ro[lid] = acc;
        workgroupBarrier();
        if (rg == 0u && live) {
            o[t * p.nv * dv + n * dv + j] = ro[lc] + ro[32u + lc] + ro[64u + lc] + ro[96u + lc];
        }
    }
    for (var i: u32 = 0u; i < rows; i = i + 1u) {
        if (live) {
            state[sbase + (r0 + i) * dv + j] = st[i];
        }
    }
}
"#;

/// `y = w * rms_norm(o_head) * sigmoid(z)` per `(token, value head)`; `z` is read from the merged `[x | z]` row.
pub const Q4_DN_GNORM_WGSL: &str = r#"
struct P { dv: u32, nv: u32, eps: u32, zoff: u32, zstride: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> o: array<f32>;
@group(0) @binding(2) var<storage, read> z: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.nv;
    let vh = wg.x % p.nv;
    let base = wg.x * p.dv;
    let zb = t * p.zstride + p.zoff + vh * p.dv;
    var ss = 0.0;
    for (var i: u32 = lid.x; i < p.dv; i = i + 128u) {
        let v = o[base + i];
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { red[lid.x] = red[lid.x] + red[lid.x + s]; }
        workgroupBarrier();
    }
    let r = 1.0 / sqrt(red[0] / f32(p.dv) + bitcast<f32>(p.eps));
    for (var i: u32 = lid.x; i < p.dv; i = i + 128u) {
        let zv = z[zb + i];
        y[base + i] = w[i] * o[base + i] * r / (1.0 + exp(-zv));
    }
}
"#;

/// PLE gate: per `(token, stream)` the sqrt-sigmoid gate of the key / query dot, the gated value, and the conv-norm row
/// written at `padded[hist + t]`.
pub const Q4_PLE_GATE_WGSL: &str = r#"
struct P { n: u32, hc: u32, eps: u32, hist: u32, p4: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> key: array<f32>;
@group(0) @binding(2) var<storage, read> res: array<f32>;
@group(0) @binding(3) var<storage, read> value: array<f32>;
@group(0) @binding(4) var<storage, read> nk: array<f32>;
@group(0) @binding(5) var<storage, read> nq: array<f32>;
@group(0) @binding(6) var<storage, read> nc: array<f32>;
@group(0) @binding(7) var<storage, read_write> gated: array<f32>;
@group(0) @binding(8) var<storage, read_write> padded: array<f32>;
var<workgroup> r0: array<f32, 256>;
var<workgroup> r1: array<f32, 256>;
var<workgroup> r2: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.hc;
    let s = wg.x % p.hc;
    let n = p.n;
    let base = (t * p.hc + s) * n;
    var sk = 0.0;
    var sq = 0.0;
    var dp = 0.0;
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        let kk = key[base + d];
        let rr = res[base + d];
        sk = sk + kk * kk;
        sq = sq + rr * rr;
        dp = dp + kk * nk[s * n + d] * rr * nq[s * n + d];
    }
    r0[lid.x] = sk;
    r1[lid.x] = sq;
    r2[lid.x] = dp;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) {
            r0[lid.x] = r0[lid.x] + r0[lid.x + st];
            r1[lid.x] = r1[lid.x] + r1[lid.x + st];
            r2[lid.x] = r2[lid.x] + r2[lid.x + st];
        }
        workgroupBarrier();
    }
    let eps = bitcast<f32>(p.eps);
    let ik = 1.0 / sqrt(r0[0] / f32(n) + eps);
    let iq = 1.0 / sqrt(r1[0] / f32(n) + eps);
    let dot = r2[0] * ik * iq / sqrt(f32(n));
    let mag = sqrt(max(abs(dot), 1e-6));
    var sgn = 0.0;
    if (dot > 0.0) { sgn = 1.0; } else if (dot < 0.0) { sgn = -1.0; }
    let gate = 1.0 / (1.0 + exp(-(sgn * mag)));
    workgroupBarrier();
    var sg = 0.0;
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        let g = value[t * n + d] * gate;
        gated[base + d] = g;
        sg = sg + g * g;
    }
    r0[lid.x] = sg;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { r0[lid.x] = r0[lid.x] + r0[lid.x + st]; }
        workgroupBarrier();
    }
    let ig = 1.0 / sqrt(r0[0] / f32(n) + eps);
    let pb = ((p.hist + t) * p.hc + s) * n;
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        padded[pb + d] = gated[base + d] * ig * nc[s * n + d];
    }
}
"#;

/// PLE dilated depthwise conv: `res += gated + silu(sum_k w[c][k] * padded[hist + t - (K-1-k) * dil][c])`.
pub const Q4_PLE_CONV_WGSL: &str = r#"
struct P { hcn: u32, kk: u32, dil: u32, hist: u32, m: u32, wg_x: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> gated: array<f32>;
@group(0) @binding(2) var<storage, read> padded: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> res: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (idx >= p.m * p.hcn) { return; }
    let t = idx / p.hcn;
    let c = idx % p.hcn;
    var acc = 0.0;
    for (var k: u32 = 0u; k < p.kk; k = k + 1u) {
        let src = p.hist + t - (p.kk - 1u - k) * p.dil;
        acc = acc + w[c * p.kk + k] * padded[src * p.hcn + c];
    }
    res[idx] = res[idx] + gated[idx] + acc / (1.0 + exp(-acc));
}
"#;

/// Attention Q prep: per `(token, head)` RMS-norm (`q_norm`) + neox RoPE of the `q` half of the packed `[q | gate]` row.
pub const Q4_Q_PREP_WGSL: &str = r#"
struct P { nq: u32, hd: u32, n_rot: u32, eps: u32, start: u32, p5: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> qfull: array<f32>;
@group(0) @binding(2) var<storage, read> qn: array<f32>;
@group(0) @binding(3) var<storage, read> cs: array<f32>;
@group(0) @binding(4) var<storage, read> sn: array<f32>;
@group(0) @binding(5) var<storage, read_write> qout: array<f32>;
var<workgroup> sh: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.nq;
    let h = wg.x % p.nq;
    let hd = p.hd;
    let src = (t * p.nq + h) * 2u * hd;
    var ss = 0.0;
    if (lid.x < hd) {
        let v = qfull[src + lid.x];
        ss = v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { red[lid.x] = red[lid.x] + red[lid.x + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(hd) + bitcast<f32>(p.eps));
    if (lid.x < hd) { sh[lid.x] = qfull[src + lid.x] * inv * qn[lid.x]; }
    workgroupBarrier();
    if (lid.x < hd) {
        let d = lid.x;
        var o = sh[d];
        let half = p.n_rot / 2u;
        if (d < p.n_rot) {
            let i = d % half;
            let pos = p.start + t;
            let c = cs[pos * half + i];
            let s = sn[pos * half + i];
            if (d < half) { o = sh[i] * c - sh[i + half] * s; } else { o = sh[i] * s + sh[i + half] * c; }
        }
        qout[(t * p.nq + h) * hd + d] = o;
    }
}
"#;

/// Attention K / V (and raw indexer key) append: `kv[pos] = [k (rms + rope) | v | raw indexer key]`.
/// One workgroup per `(token, kv head)`.
pub const Q4_K_PREP_WGSL: &str = r#"
struct P { nkv: u32, hd: u32, n_rot: u32, eps: u32, start: u32, row: u32, idx_dim: u32, has_idx: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> kall: array<f32>;
@group(0) @binding(2) var<storage, read> vall: array<f32>;
@group(0) @binding(3) var<storage, read> ik: array<f32>;
@group(0) @binding(4) var<storage, read> kn: array<f32>;
@group(0) @binding(5) var<storage, read> cs: array<f32>;
@group(0) @binding(6) var<storage, read> sn: array<f32>;
@group(0) @binding(7) var<storage, read_write> kv: array<f32>;
var<workgroup> sh: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.nkv;
    let h = wg.x % p.nkv;
    let hd = p.hd;
    let kv_part = p.nkv * hd;
    let src = (t * p.nkv + h) * hd;
    let pos = p.start + t;
    let dst = pos * p.row;
    var ss = 0.0;
    if (lid.x < hd) {
        let v = kall[src + lid.x];
        ss = v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { red[lid.x] = red[lid.x] + red[lid.x + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(hd) + bitcast<f32>(p.eps));
    if (lid.x < hd) { sh[lid.x] = kall[src + lid.x] * inv * kn[lid.x]; }
    workgroupBarrier();
    if (lid.x < hd) {
        let d = lid.x;
        var o = sh[d];
        let half = p.n_rot / 2u;
        if (d < p.n_rot) {
            let i = d % half;
            let c = cs[pos * half + i];
            let s = sn[pos * half + i];
            if (d < half) { o = sh[i] * c - sh[i + half] * s; } else { o = sh[i] * s + sh[i + half] * c; }
        }
        kv[dst + h * hd + lid.x] = o;
        kv[dst + kv_part + h * hd + lid.x] = vall[src + lid.x];
    }
    if (h == 0u && p.has_idx != 0u) {
        for (var i: u32 = lid.x; i < p.idx_dim; i = i + 256u) {
            kv[dst + 2u * kv_part + i] = ik[t * p.idx_dim + i];
        }
    }
}
"#;

/// Pooled indexer keys: block `b0 + wg` = mean of its `kp` raw keys, RMS-normed (`k_norm`) and RoPE'd at the block start.
pub const Q4_POOL_WGSL: &str = r#"
struct P { b0: u32, kp: u32, idx_dim: u32, n_rot: u32, eps: u32, row: u32, kv_part: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> kv: array<f32>;
@group(0) @binding(2) var<storage, read> kn: array<f32>;
@group(0) @binding(3) var<storage, read> cs: array<f32>;
@group(0) @binding(4) var<storage, read> sn: array<f32>;
@group(0) @binding(5) var<storage, read_write> pool: array<f32>;
var<workgroup> sh: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = p.b0 + wg.x;
    let dim = p.idx_dim;
    var mean = 0.0;
    if (lid.x < dim) {
        for (var j: u32 = 0u; j < p.kp; j = j + 1u) {
            mean = mean + kv[(b * p.kp + j) * p.row + 2u * p.kv_part + lid.x];
        }
        mean = mean / f32(p.kp);
    }
    red[lid.x] = mean * mean;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { red[lid.x] = red[lid.x] + red[lid.x + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(dim) + bitcast<f32>(p.eps));
    if (lid.x < dim) { sh[lid.x] = mean * inv * kn[lid.x]; }
    workgroupBarrier();
    if (lid.x < dim) {
        let d = lid.x;
        var o = sh[d];
        let half = p.n_rot / 2u;
        if (d < p.n_rot) {
            let i = d % half;
            let pos = b * p.kp;
            let c = cs[pos * half + i];
            let s = sn[pos * half + i];
            if (d < half) { o = sh[i] * c - sh[i + half] * s; } else { o = sh[i] * s + sh[i + half] * c; }
        }
        pool[b * dim + d] = o;
    }
}
"#;

/// Indexer top-k: per token scores every complete block (`sum_h relu(q_h . pooled_b) / sqrt(d)`), and writes the ids of
/// the `n_top` best blocks (ties: lower block id first, as the reference) to `sel[t][..]`. Tokens that see no more than
/// `n_top` blocks attend densely and write nothing.
pub const Q4_SELECT_WGSL: &str = r#"
struct P { kp: u32, n_top: u32, ih: u32, id: u32, n_rot: u32, eps: u32, start: u32, sc_stride: u32, inv_sqrt: u32, p9: u32, p10: u32, p11: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> iq: array<f32>;
@group(0) @binding(2) var<storage, read> qn: array<f32>;
@group(0) @binding(3) var<storage, read> cs: array<f32>;
@group(0) @binding(4) var<storage, read> sn: array<f32>;
@group(0) @binding(5) var<storage, read> pool: array<f32>;
@group(0) @binding(6) var<storage, read_write> scores: array<f32>;
@group(0) @binding(7) var<storage, read_write> sel: array<u32>;
var<workgroup> qh: array<f32, 1024>;
var<workgroup> qr: array<f32, 1024>;
var<workgroup> red: array<f32, 256>;
var<workgroup> scan: array<u32, 256>;
var<workgroup> cnt: atomic<u32>;
var<workgroup> taken: u32;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x;
    let tid = lid.x;
    let pos = p.start + t;
    let nb = (pos + 1u) / p.kp;
    let ntop = min(p.n_top, nb);
    if (nb <= ntop) { return; }
    let id = p.id;
    let half = p.n_rot / 2u;
    // Normalised + rotated indexer queries.
    for (var h: u32 = 0u; h < p.ih; h = h + 1u) {
        let src = (t * p.ih + h) * id;
        var v = 0.0;
        if (tid < id) { v = iq[src + tid]; }
        red[tid] = v * v;
        workgroupBarrier();
        for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
            workgroupBarrier();
        }
        let inv = 1.0 / sqrt(red[0] / f32(id) + bitcast<f32>(p.eps));
        if (tid < id) { qh[h * id + tid] = v * inv * qn[tid]; }
        workgroupBarrier();
    }
    for (var i: u32 = tid; i < p.ih * id; i = i + 256u) {
        let h = i / id;
        let d = i % id;
        var o = qh[i];
        if (d < p.n_rot) {
            let k = d % half;
            let c = cs[pos * half + k];
            let s = sn[pos * half + k];
            if (d < half) { o = qh[h * id + k] * c - qh[h * id + k + half] * s; } else { o = qh[h * id + k] * s + qh[h * id + k + half] * c; }
        }
        qr[i] = o;
    }
    workgroupBarrier();
    let inv_sqrt = bitcast<f32>(p.inv_sqrt);
    for (var b: u32 = tid; b < nb; b = b + 256u) {
        var sc = 0.0;
        for (var h: u32 = 0u; h < p.ih; h = h + 1u) {
            var dt = 0.0;
            for (var d: u32 = 0u; d < id; d = d + 1u) {
                dt = dt + qr[h * id + d] * pool[b * id + d];
            }
            if (dt > 0.0) { sc = sc + dt; }
        }
        sc = sc * inv_sqrt;
        scores[t * p.sc_stride + b] = select(sc, 0.0, sc <= 0.0);
    }
    storageBarrier();
    workgroupBarrier();
    // Largest threshold T (as float bits of non-negative scores) with at least `ntop` scores >= T.
    var lo = 0u;
    var hi = 0x7f800000u;
    for (var it: u32 = 0u; it < 32u; it = it + 1u) {
        let mid = lo + (hi - lo + 1u) / 2u;
        if (tid == 0u) { atomicStore(&cnt, 0u); }
        workgroupBarrier();
        var c = 0u;
        for (var b: u32 = tid; b < nb; b = b + 256u) {
            if (bitcast<u32>(scores[t * p.sc_stride + b]) >= mid) { c = c + 1u; }
        }
        atomicAdd(&cnt, c);
        workgroupBarrier();
        let total = atomicLoad(&cnt);
        workgroupBarrier();
        if (total >= ntop) { lo = mid; } else { hi = mid - 1u; }
    }
    let thr = lo;
    // Everything above the threshold, then the lowest-id blocks equal to it.
    if (tid == 0u) { atomicStore(&cnt, 0u); }
    workgroupBarrier();
    for (var b: u32 = tid; b < nb; b = b + 256u) {
        if (bitcast<u32>(scores[t * p.sc_stride + b]) > thr) {
            let k = atomicAdd(&cnt, 1u);
            sel[t * p.n_top + k] = b;
        }
    }
    workgroupBarrier();
    let gt = atomicLoad(&cnt);
    let need = ntop - gt;
    if (tid == 0u) { taken = 0u; }
    workgroupBarrier();
    for (var base: u32 = 0u; base < nb; base = base + 256u) {
        let b = base + tid;
        var flag = 0u;
        if (b < nb && bitcast<u32>(scores[t * p.sc_stride + b]) == thr) { flag = 1u; }
        scan[tid] = flag;
        workgroupBarrier();
        for (var off: u32 = 1u; off < 256u; off = off << 1u) {
            var add = 0u;
            if (tid >= off) { add = scan[tid - off]; }
            workgroupBarrier();
            scan[tid] = scan[tid] + add;
            workgroupBarrier();
        }
        let before = taken;
        if (flag == 1u) {
            let rank = before + scan[tid] - 1u;
            if (rank < need) { sel[t * p.n_top + gt + rank] = b; }
        }
        workgroupBarrier();
        if (tid == 255u) { taken = before + scan[255]; }
        workgroupBarrier();
    }
}
"#;

/// Selected / dense GQA attention fused with the sigmoid output gate. One workgroup per `(token, q head)`.
/// Dense (no more than `n_top` complete blocks): positions `0..=p`; sparse: the `n_top` selected blocks plus the tokens
/// of the unfinished block.
pub const Q4_ATTN_WGSL: &str = r#"
struct P { nq: u32, nkv: u32, hd: u32, row: u32, kv_part: u32, kp: u32, n_top: u32, start: u32, scale: u32, p9: u32, p10: u32, p11: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> qfull: array<f32>;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kv: array<f32>;
@group(0) @binding(4) var<storage, read> sel: array<u32>;
@group(0) @binding(5) var<storage, read_write> outp: array<f32>;
var<workgroup> qs: array<f32, 256>;
var<workgroup> red: array<f32, 256>;
var<workgroup> sc: array<f32, 2560>;

fn pos_of(i: u32, t: u32, full: bool, nb: u32, ntop: u32) -> u32 {
    if (full) { return i; }
    if (i < ntop * p.kp) {
        return sel[t * p.n_top + i / p.kp] * p.kp + (i % p.kp);
    }
    return nb * p.kp + (i - ntop * p.kp);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.nq;
    let h = wg.x % p.nq;
    let tid = lid.x;
    let hd = p.hd;
    let kvh = h / (p.nq / p.nkv);
    let pos = p.start + t;
    let nb = (pos + 1u) / p.kp;
    let ntop = min(p.n_top, nb);
    let full = nb <= ntop;
    var len = pos + 1u;
    if (!full) { len = ntop * p.kp + (pos + 1u - nb * p.kp); }
    if (tid < hd) { qs[tid] = q[(t * p.nq + h) * hd + tid]; }
    workgroupBarrier();
    let scale = bitcast<f32>(p.scale);
    var mx = -3.0e38;
    for (var i: u32 = tid; i < len; i = i + 256u) {
        let ps = pos_of(i, t, full, nb, ntop);
        let kb = ps * p.row + kvh * hd;
        var dt = 0.0;
        for (var d: u32 = 0u; d < hd; d = d + 1u) {
            dt = dt + qs[d] * kv[kb + d];
        }
        dt = dt * scale;
        sc[i] = dt;
        mx = max(mx, dt);
    }
    red[tid] = mx;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { red[tid] = max(red[tid], red[tid + s]); }
        workgroupBarrier();
    }
    let gmax = red[0];
    workgroupBarrier();
    var sum = 0.0;
    for (var i: u32 = tid; i < len; i = i + 256u) {
        let e = exp(sc[i] - gmax);
        sc[i] = e;
        sum = sum + e;
    }
    red[tid] = sum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / max(red[0], 1e-30);
    if (tid < hd) {
        var acc = 0.0;
        for (var i: u32 = 0u; i < len; i = i + 1u) {
            let ps = pos_of(i, t, full, nb, ntop);
            acc = acc + sc[i] * kv[ps * p.row + p.kv_part + kvh * hd + tid];
        }
        let g = qfull[(t * p.nq + h) * 2u * hd + hd + tid];
        outp[(t * p.nq + h) * hd + tid] = acc * inv / (1.0 + exp(-g));
    }
}
"#;

/// Parallel MoE router (`<= 256` experts, `top_k <= 16`): one 256-thread workgroup per token. Softmax / sigmoid and the
/// top-k selection (k rounds of a tree arg-max, ties to the lower index like the serial reference) run across the
/// workgroup instead of on thread 0, and the same pass writes the two `mul_mat_id` job tables and the `hist` row.
/// Bindings match `ink_route_fused_wgsl` (binding 2, the unused bias, is simply not declared).
pub const Q4_ROUTE_WGSL: &str = r#"
struct Params {
    n_tokens: u32,
    n_experts: u32,
    top_k: u32,
    use_sigmoid: u32,
    norm_weights: u32,
    has_bias: u32,
    weights_scale: f32,
    hist_off: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(3) var<storage, read_write> route_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> jobs_gu: array<u32>;
@group(0) @binding(5) var<storage, read_write> jobs_dn: array<u32>;
@group(0) @binding(6) var<storage, read_write> hist: array<u32>;

var<workgroup> rk: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;
var<workgroup> wsel: array<f32, 16>;
var<workgroup> isel: array<u32, 16>;

fn reduce_max(tid: u32) {
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            let b = rk[tid + s];
            if (b > rk[tid] || (b == rk[tid] && ri[tid + s] < ri[tid])) {
                rk[tid] = b;
                ri[tid] = ri[tid + s];
            }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg.x;
    let tid = lid.x;
    let n_exp = min(params.n_experts, 256u);
    let valid = tid < n_exp;
    var l = -3.0e38;
    if (valid) { l = logits[r * params.n_experts + tid]; }
    var p = 0.0;
    if (params.use_sigmoid != 0u) {
        if (valid) { p = 1.0 / (1.0 + exp(-l)); }
    } else {
        rk[tid] = l;
        ri[tid] = tid;
        workgroupBarrier();
        reduce_max(tid);
        let gmax = rk[0];
        workgroupBarrier();
        var e = 0.0;
        if (valid) { e = exp(l - gmax); }
        rk[tid] = e;
        workgroupBarrier();
        for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) { rk[tid] = rk[tid] + rk[tid + s]; }
            workgroupBarrier();
        }
        p = e / max(rk[0], 1.0e-12);
        workgroupBarrier();
    }
    let top_k = min(params.top_k, min(n_exp, 16u));
    var taken = false;
    for (var k: u32 = 0u; k < top_k; k = k + 1u) {
        rk[tid] = select(-3.0e38, p, valid && !taken);
        ri[tid] = tid;
        workgroupBarrier();
        reduce_max(tid);
        let best_i = ri[0];
        let w = rk[0];
        if (tid == best_i) { taken = true; }
        if (tid == 0u) { wsel[k] = w; isel[k] = best_i; }
        workgroupBarrier();
    }
    if (tid < top_k) {
        var w_sum = 0.0;
        for (var j: u32 = 0u; j < top_k; j = j + 1u) { w_sum = w_sum + wsel[j]; }
        let norm_inv = select(1.0, 1.0 / max(w_sum, 1.0e-12), params.norm_weights != 0u);
        let scale = select(1.0, params.weights_scale, params.weights_scale != 0.0);
        let k = tid;
        let eid = isel[k];
        let slot = r * params.top_k + k;
        route_out[slot * 2u] = eid;
        route_out[slot * 2u + 1u] = bitcast<u32>(wsel[k] * norm_inv * scale);
        let jb = slot * 10u;
        jobs_gu[jb] = eid; jobs_gu[jb + 1u] = 1u; jobs_gu[jb + 2u] = r;
        jobs_dn[jb] = eid; jobs_dn[jb + 1u] = 1u; jobs_dn[jb + 2u] = slot;
        for (var z: u32 = 3u; z < 10u; z = z + 1u) { jobs_gu[jb + z] = 0u; jobs_dn[jb + z] = 0u; }
        jobs_gu[jb + 6u] = slot; jobs_dn[jb + 6u] = slot;
        if (r + 1u == params.n_tokens) { hist[params.hist_off + k] = eid; }
    }
}
"#;

/// Decode (one activation row) `Q8_0` matvec for the Qwen4 projections (`n_in % 64 == 0`, 2-byte-aligned 34-byte
/// blocks). `T` threads cooperate on one output row (a workgroup of 256 threads covers `256 / T` rows), four threads per
/// 32-weight block (each loads 8 int8 = 2 words from a funnel-shifted 3-word window), so a row's threads read
/// consecutive bytes (coalesced) and a long row (`K = 8192`, only 260 outputs) is spread over up to 256 threads instead
/// of one 32-lane subgroup walking 256 blocks serially. Bindings and `Params` match `MatvecParams`
/// (`x4`, `w`, `out`; `w_off` in words).
///
/// `act`: the input is a hyper-connection `li` row and the kernel reads `silu(li * inv_hc)` (`inv_hc` bits travel in
/// `n_rows`). `q4_q8_glu_wgsl`: two weights (`w`, `w2`; extra `w2_off` after `w_off`) and `out = silu(w.x) * (w2.x)`
/// (bindings `x4, w, w2, out`).
pub fn q4_q8_matvec_wgsl(t: u32, unroll: u32, act: bool) -> String {
    q4_q8_kernel(t, unroll, act, false)
}

pub fn q4_q8_glu_wgsl(t: u32) -> String {
    q4_q8_kernel(t, 1, false, true)
}

fn q4_q8_kernel(t: u32, unroll: u32, act: bool, glu: bool) -> String {
    let block = |w: &str, rb: &str, acc: &str| {
        format!(
            r#"
                    let bo_{w} = {rb} + bb * 34u;
                    let wd_{w} = {w}[bo_{w} >> 2u];
                    let d_{w} = unpack2x16float(select(wd_{w} & 0xffffu, wd_{w} >> 16u, (bo_{w} & 2u) != 0u)).x;
                    let qo_{w} = bo_{w} + 2u + part * 8u;
                    let wi_{w} = qo_{w} >> 2u;
                    let a0_{w} = {w}[wi_{w}];
                    let a1_{w} = {w}[wi_{w} + 1u];
                    var q0_{w} = a0_{w};
                    var q1_{w} = a1_{w};
                    if ((qo_{w} & 2u) != 0u) {{
                        let a2_{w} = {w}[wi_{w} + 2u];
                        q0_{w} = (a0_{w} >> 16u) | (a1_{w} << 16u);
                        q1_{w} = (a1_{w} >> 16u) | (a2_{w} << 16u);
                    }}
                    {acc} = {acc} + d_{w} * (dot(sext4(q0_{w}), xa) + dot(sext4(q1_{w}), xb));"#
        )
    };
    let mut src = String::from(
        r#"
struct P { n_in: u32, n_out: u32, n_rows: u32, out_tile_x: u32, w_off: u32@P2@ };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
"#,
    );
    if glu {
        src.push_str("@group(0) @binding(3) var<storage, read> w2: array<u32>;\n@group(0) @binding(4) var<storage, read_write> out: array<f32>;\n");
    } else {
        src.push_str("@group(0) @binding(3) var<storage, read_write> out: array<f32>;\n");
    }
    src.push_str(
        r#"var<workgroup> red: array<f32, 256>;
var<workgroup> red2: array<f32, 256>;

fn sext4(u: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(bitcast<i32>(u << 24u) >> 24u),
        f32(bitcast<i32>(u << 16u) >> 24u),
        f32(bitcast<i32>(u << 8u) >> 24u),
        f32(bitcast<i32>(u) >> 24u),
    );
}

fn xin(i: u32) -> vec4<f32> {
    if (@ACT@) {
        let v = x4[i] * bitcast<f32>(p.n_rows);
        return v / (vec4<f32>(1.0) + exp(-v));
    }
    return x4[i];
}

const T: u32 = @T@u;
const ROWS: u32 = 256u / T;
const BPI: u32 = T / 4u;
const UNROLL: u32 = @UNROLL@u;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = lid.x / T;
    let t = lid.x % T;
    let o = (wg.y * p.out_tile_x + wg.x) * ROWS + r;
    let n_blk = p.n_in / 32u;
    let part = t & 3u;
    let b0 = t >> 2u;
    var acc = 0.0;
    var acc2 = 0.0;
    if (o < p.n_out) {
        let rb = (p.w_off << 2u) + o * n_blk * 34u;
@RB2@        for (var b = b0; b < n_blk; b = b + BPI * UNROLL) {
            for (var u: u32 = 0u; u < UNROLL; u = u + 1u) {
                let bb = b + u * BPI;
                if (bb < n_blk) {
                    let xi = bb * 8u + part * 2u;
                    let xa = xin(xi);
                    let xb = xin(xi + 1u);
"#,
    );
    src.push_str(&block("w", "rb", "acc"));
    if glu {
        src.push_str(&block("w2", "rb2", "acc2"));
    }
    src.push_str(
        r#"
                }
            }
        }
    }
    red[lid.x] = acc;
    red2[lid.x] = acc2;
    workgroupBarrier();
    for (var s: u32 = T / 2u; s > 0u; s = s >> 1u) {
        if (t < s) {
            red[lid.x] = red[lid.x] + red[lid.x + s];
            red2[lid.x] = red2[lid.x] + red2[lid.x + s];
        }
        workgroupBarrier();
    }
    if (t == 0u && o < p.n_out) {
        let g = red[lid.x];
        out[o] = @EPI@;
    }
}
"#,
    );
    if !glu {
        src = src.lines().filter(|l| !l.contains("red2")).collect::<Vec<_>>().join("\n");
    }
    src.replace("@T@", &t.to_string())
        .replace("@UNROLL@", &unroll.to_string())
        .replace("@ACT@", if act { "true" } else { "false" })
        .replace("@P2@", if glu { ", w2_off: u32" } else { "" })
        .replace("@RB2@", if glu { "        let rb2 = (p.w2_off << 2u) + o * n_blk * 34u;\n" } else { "" })
        .replace("@EPI@", if glu { "g / (1.0 + exp(-g)) * red2[lid.x]" } else { "g" })
}

/// Routed-expert combine fused with the sigmoid-gated shared expert: per token (one workgroup),
/// `out = sum_k route_w[k] * expert_out[slot k] + sigmoid(mixed . gate_w) * shared_out`.
pub const Q4_MOE_FINAL_WGSL: &str = r#"
struct P { hidden: u32, top_k: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gw: array<f32>;
@group(0) @binding(3) var<storage, read> sh: array<f32>;
@group(0) @binding(4) var<storage, read> fd: array<f32>;
@group(0) @binding(5) var<storage, read> route: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = wg.x * p.hidden;
    var acc = 0.0;
    for (var i: u32 = lid.x; i < p.hidden; i = i + 256u) {
        acc = acc + x[base + i] * gw[i];
    }
    red[lid.x] = acc;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lid.x < off) { red[lid.x] = red[lid.x] + red[lid.x + off]; }
        workgroupBarrier();
    }
    let a = 1.0 / (1.0 + exp(-red[0]));
    let sb = wg.x * p.top_k;
    for (var i: u32 = lid.x; i < p.hidden; i = i + 256u) {
        var v = a * sh[base + i];
        for (var k: u32 = 0u; k < p.top_k; k = k + 1u) {
            v = v + bitcast<f32>(route[(sb + k) * 2u + 1u]) * fd[(sb + k) * p.hidden + i];
        }
        out[base + i] = v;
    }
}
"#;
