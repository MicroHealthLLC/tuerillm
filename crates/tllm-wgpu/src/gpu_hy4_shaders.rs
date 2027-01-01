//! Private WGSL kernels of the Tencent Hy4.1-Flash (`hy_v4_flash` / `hy-v4-flash`) GPU graph
//! (see `gpu_hy4.rs`).
//!
//! Matches `crates/tllm-cuda/src/hy4.rs` (including PR #32517 fixes):
//! - `HY4_HC_ID_WGSL`: matches `hy4_hc_id_f32` (`fn_out = 2*hc = 8`, `base[8] | scale[2]`,
//!   `H_res = I_4`, `post = mag * sigmoid(...) + hc_eps`).
//! - `HY4_HC_READ_WGSL`: matches `hy4_hc_read_f32` (read-only head, `fn_out = hc = 4`,
//!   `base[4] | scale[1]`, `pre = sigmoid(...) + hc_eps`, rest zeroed).
//! - `HY4_ENGRAM_NORM_ROWS_WGSL`: matches `hy4_engram_norm_rows_f32` (per `(row, col)` RMS-norm
//!   with `HY_V4_FLASH_ENGRAM_EPS` times `lookup_norm[col, d]`, zeroed when `valid[row] == 0`).
//! - `HY4_ENGRAM_APPLY_WGSL`: matches `hy4_engram_apply_f32` (PR #32517 `build_engram` with
//!   `kv_b`, `gate`, `hc_scale`, `pre_gamma`, and `valid[row]` mask).
//! - `HY4_MLA_ATTN_SINKS_WGSL`: matches `hy4_mla_attn_sinks_f32` with tiled online softmax over
//!   arbitrary `pos` / `window` (no fixed `sc[1024]`, so `window + top_k = 2560` works) and
//!   per-head `sinks[h]` folded into the softmax max and denominator.
//!
//! Every kernel takes a uniform block of `u32` words (floats travel as `bitcast<f32>`); storage
//! bindings start at 1 (at most 8 per kernel).

/// Hy4.1 identity hyper-connection mixer (`fn_out = 2*hc = 8`, `hcw = base[8] | scale[2]`).
/// Emits packed `[rows, 24]` rows with `H_res = I_4` so `DS_PRE_NORM_WGSL` and `DS_HC_POST_WGSL`
/// reuse verbatim. Matches `hy4_hc_id_f32` (`crates/tllm-cuda/src/hy4.rs:676`) including
/// `post = mag * sigmoid(...) + hc_eps`. One thread per token row.
pub const HY4_HC_ID_WGSL: &str = r#"
struct P { m: u32, eps: u32, mag: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> raw: array<f32>;
@group(0) @binding(2) var<storage, read> hcw: array<f32>;
@group(0) @binding(3) var<storage, read_write> mix: array<f32>;

fn sig(x: f32) -> f32 {
    let c = clamp(x, -88.0, 88.0);
    return 1.0 / (1.0 + exp(-c));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg.x * 64u + lid.x;
    if (r >= p.m) { return; }
    let eps = bitcast<f32>(p.eps);
    let mag = bitcast<f32>(p.mag);
    let rb = r * 8u;
    let ob = r * 24u;
    let s0 = hcw[8];
    let s1 = hcw[9];
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        mix[ob + i] = sig(raw[rb + i] * s0 + hcw[i]) + eps;
        mix[ob + 4u + i] = mag * sig(raw[rb + 4u + i] * s1 + hcw[4u + i]) + eps;
    }
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        mix[ob + 8u + i] = 0.0;
    }
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        mix[ob + 8u + i + 4u * i] = 1.0;
    }
}
"#;

/// Hy4.1 read-only output head HC mixer (`fn_out = hc = 4`, `hcw = base[4] | scale[1]`).
/// Emits packed `[rows, 24]` rows consumed by `DS_PRE_NORM_WGSL`. Matches `hy4_hc_read_f32`
/// (`crates/tllm-cuda/src/hy4.rs:777`). One thread per token row.
pub const HY4_HC_READ_WGSL: &str = r#"
struct P { m: u32, eps: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> raw: array<f32>;
@group(0) @binding(2) var<storage, read> hcw: array<f32>;
@group(0) @binding(3) var<storage, read_write> mix: array<f32>;

fn sig(x: f32) -> f32 {
    let c = clamp(x, -88.0, 88.0);
    return 1.0 / (1.0 + exp(-c));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg.x * 64u + lid.x;
    if (r >= p.m) { return; }
    let eps = bitcast<f32>(p.eps);
    let rb = r * 4u;
    let ob = r * 24u;
    let s0 = hcw[4];
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        mix[ob + i] = sig(raw[rb + i] * s0 + hcw[i]) + eps;
    }
    for (var i: u32 = 4u; i < 24u; i = i + 1u) {
        mix[ob + i] = 0.0;
    }
}
"#;

/// Per-`(row, col)` Engram embedding RMS-norm in place:
/// `emb[row, col] = rms(emb[row, col], eps) * lookup_norm[col] * valid[row]`.
/// Grid: `(rows * nc, 1, 1)`, workgroup size 128. Matches `hy4_engram_norm_rows_f32` (`hy4.rs:910`).
pub const HY4_ENGRAM_NORM_ROWS_WGSL: &str = r#"
struct P { hd: u32, nc: u32, eps: u32, row_off: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> lnorm: array<f32>;
@group(0) @binding(2) var<storage, read> valid: array<u32>;
@group(0) @binding(3) var<storage, read_write> emb: array<f32>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = wg.x;
    let row = idx / p.nc;
    let col = idx % p.nc;
    let base = idx * p.hd;
    if (valid[p.row_off + row] == 0u) {
        for (var d: u32 = lid.x; d < p.hd; d = d + 128u) {
            emb[base + d] = 0.0;
        }
        return;
    }
    var ss = 0.0;
    for (var d: u32 = lid.x; d < p.hd; d = d + 128u) {
        let v = emb[base + d];
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { red[lid.x] = red[lid.x] + red[lid.x + st]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.hd) + bitcast<f32>(p.eps));
    let nb = col * p.hd;
    for (var d: u32 = lid.x; d < p.hd; d = d + 128u) {
        emb[base + d] = emb[base + d] * inv * lnorm[nb + d];
    }
}
"#;

/// Hy4.1 Engram apply (PR #32517 `build_engram`, matches `hy4_engram_apply_f32` at `hy4.rs:1039`):
/// - `key = kv[row, s] + kv_b[s]`, `value = kv[row, 4] + kv_b[4]`
/// - `dot = sum(rms(res[row, s], eps) * rms(key, eps) * gate[s]) / sqrt(n)`
/// - `g = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`
/// - `res[row, s] += (rms(value, eps) * pre_gamma) * (g + hc_scale[s])` (skipped if `valid[row] == 0`)
///
/// Grid: `(rows, 4, 1)`, workgroup size 256.
pub const HY4_ENGRAM_APPLY_WGSL: &str = r#"
struct P { n: u32, hc: u32, eps: u32, row_off: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> kv: array<f32>;
@group(0) @binding(2) var<storage, read> kv_b: array<f32>;
@group(0) @binding(3) var<storage, read> gate: array<f32>;
@group(0) @binding(4) var<storage, read> hc_scale: array<f32>;
@group(0) @binding(5) var<storage, read> pre_gamma: array<f32>;
@group(0) @binding(6) var<storage, read> valid: array<u32>;
@group(0) @binding(7) var<storage, read_write> res: array<f32>;
var<workgroup> rx: array<f32, 256>;
var<workgroup> rk: array<f32, 256>;
var<workgroup> rv: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let s = wg.y;
    if (valid[p.row_off + row] == 0u) { return; }
    let n = p.n;
    let eps = bitcast<f32>(p.eps);
    let rb = (row * p.hc + s) * n;
    let kb = (row * (p.hc + 1u) + s) * n;
    let vb = (row * (p.hc + 1u) + p.hc) * n;
    let sb = s * n;
    let kvb_v = p.hc * n;

    var sx = 0.0;
    var sk = 0.0;
    var sv = 0.0;
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        let xv = res[rb + d];
        let kvv = kv[kb + d] + kv_b[sb + d];
        let vvv = kv[vb + d] + kv_b[kvb_v + d];
        sx = sx + xv * xv;
        sk = sk + kvv * kvv;
        sv = sv + vvv * vvv;
    }
    rx[lid.x] = sx;
    rk[lid.x] = sk;
    rv[lid.x] = sv;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) {
            rx[lid.x] = rx[lid.x] + rx[lid.x + st];
            rk[lid.x] = rk[lid.x] + rk[lid.x + st];
            rv[lid.x] = rv[lid.x] + rv[lid.x + st];
        }
        workgroupBarrier();
    }
    let fn_v = f32(n);
    let ix = 1.0 / sqrt(rx[0] / fn_v + eps);
    let ik = 1.0 / sqrt(rk[0] / fn_v + eps);
    let iv = 1.0 / sqrt(rv[0] / fn_v + eps);
    // Ensure all threads have read rx[0] before rx is reused for the dot reduction.
    workgroupBarrier();

    var dot = 0.0;
    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        let xn = res[rb + d] * ix;
        let kn = (kv[kb + d] + kv_b[sb + d]) * ik;
        dot = dot + xn * kn * gate[sb + d];
    }
    rx[lid.x] = dot;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { rx[lid.x] = rx[lid.x] + rx[lid.x + st]; }
        workgroupBarrier();
    }
    let ds = rx[0] / sqrt(fn_v);
    let mag = sqrt(max(abs(ds), 1e-6));
    let sg = select(-1.0, 1.0, ds >= 0.0);
    let gv = clamp(mag * sg, -88.0, 88.0);
    let g = 1.0 / (1.0 + exp(-gv));

    for (var d: u32 = lid.x; d < n; d = d + 256u) {
        let vvv = (kv[vb + d] + kv_b[kvb_v + d]) * iv * pre_gamma[d];
        res[rb + d] = res[rb + d] + vvv * (g + hc_scale[sb + d]);
    }
}
"#;

/// Absorbed MLA attention over the latent KV cache (`[lat | k_pe]`) with per-head attention sinks
/// and optional sliding window (`window == 0u` = full causal).
///
/// Uses tiled online softmax (blocks of 256 keys; no fixed `sc[1024]`) so arbitrary context lengths
/// (`window + top_k = 2560` and beyond) work without truncation. Matches `hy4_mla_attn_sinks_f32`
/// (`crates/tllm-cuda/src/hy4.rs:1339`). Supports `lat <= 1024` and `lat + rope <= 1280`.
/// Grid: `(m * nh, 1, 1)`, workgroup size 256.
pub const HY4_MLA_ATTN_SINKS_WGSL: &str = r#"
struct P { nh: u32, lat: u32, rope: u32, pos0: u32, scale: u32, window: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> qabs: array<f32>;
@group(0) @binding(2) var<storage, read> cache: array<f32>;
@group(0) @binding(3) var<storage, read> sinks: array<f32>;
@group(0) @binding(4) var<storage, read_write> olat: array<f32>;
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
    let lo = select(0u, pos + 1u - p.window, p.window > 0u && pos + 1u > p.window);
    for (var d: u32 = tid; d < row; d = d + 256u) {
        sq[d] = qabs[qbase + d];
    }
    workgroupBarrier();

    // Seed online softmax with the head sink logit (if finite; absent sinks are `-inf`).
    let sink = sinks[h];
    var mx = -3.0e38;
    var l = 0.0;
    if (sink > -1.0e30) {
        mx = sink;
        l = 1.0;
    }
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    let n_keys = pos + 1u - lo;
    let n_blk = (n_keys + 255u) / 256u;
    for (var blk: u32 = 0u; blk < n_blk; blk = blk + 1u) {
        let j = lo + blk * 256u + tid;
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
        if (l > 0.0) { corr = exp(mx - nmx); }
        var pj = 0.0;
        if (j <= pos) { pj = exp(s - nmx); }
        sc[tid] = pj;
        workgroupBarrier();
        let base_j = lo + blk * 256u;
        let cnt = min(256u, pos + 1u - base_j);
        var lsum = 0.0;
        var a0 = acc0 * corr;
        var a1 = acc1 * corr;
        var a2 = acc2 * corr;
        var a3 = acc3 * corr;
        for (var jj: u32 = 0u; jj < cnt; jj = jj + 1u) {
            let w = sc[jj];
            lsum = lsum + w;
            let cb = (base_j + jj) * row;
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
    let inv = select(0.0, 1.0 / l, l > 0.0);
    let ob = (t * p.nh + h) * p.lat;
    if (tid < p.lat) { olat[ob + tid] = acc0 * inv; }
    if (tid + 256u < p.lat) { olat[ob + tid + 256u] = acc1 * inv; }
    if (tid + 512u < p.lat) { olat[ob + tid + 512u] = acc2 * inv; }
    if (tid + 768u < p.lat) { olat[ob + tid + 768u] = acc3 * inv; }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hy4_wgsl_modules_validate_with_naga() {
        let modules = [
            ("HY4_HC_ID_WGSL", HY4_HC_ID_WGSL),
            ("HY4_HC_READ_WGSL", HY4_HC_READ_WGSL),
            ("HY4_ENGRAM_NORM_ROWS_WGSL", HY4_ENGRAM_NORM_ROWS_WGSL),
            ("HY4_ENGRAM_APPLY_WGSL", HY4_ENGRAM_APPLY_WGSL),
            ("HY4_MLA_ATTN_SINKS_WGSL", HY4_MLA_ATTN_SINKS_WGSL),
        ];
        for (name, src) in modules {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {e}"));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{name} invalid: {e}"));
        }
        // Online softmax must not carry a fixed `sc[1024]` array.
        assert!(!HY4_MLA_ATTN_SINKS_WGSL.contains("sc: array<f32, 1024>"));
        assert!(HY4_MLA_ATTN_SINKS_WGSL.contains("window"));
        assert!(HY4_MLA_ATTN_SINKS_WGSL.contains("sinks"));
    }
}
