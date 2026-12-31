//! Tiled (flash-attention style) causal prefill attention: 16 queries x 64 keys per step with the K / V tiles staged
//! in shared memory, online softmax, 2x4 register blocking for `QK^T`. Replaces the one-workgroup-per-(head, token)
//! kernel (`ATTN_PREFILL_WGSL`, kept as the fallback for head sizes above 256), which re-read every key / value row
//! with uncoalesced loads once per query.
//!
//! Same bindings and params as `ATTN_PREFILL_WGSL`; dispatch `(n_qh, ceil(n_tokens / 16), 1)`.

/// Queries per workgroup.
pub(crate) const ATTN_BQ: u32 = 16;

/// Largest head size the tiled kernel handles (accumulators / V tile are sized for it).
pub(crate) const ATTN_TILED_MAX_HD: usize = 256;

/// True when the tiled kernel supports `hd`.
pub(crate) fn attn_tiled_supported(hd: usize) -> bool {
    hd.is_multiple_of(8) && (8..=ATTN_TILED_MAX_HD).contains(&hd)
}

const TEMPLATE: &str = r#"
struct Params {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_tokens: u32,
    start_pos: u32,
    window: u32,
    scale: f32,
    softcap: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<f32, 528>;     // [16][33]
var<workgroup> ks: array<f32, 2112>;    // [64][33]
var<workgroup> ss: array<f32, 1040>;    // [16][65]
var<workgroup> vs: array<f32, @VS_LEN@>; // [16][hd]
var<workgroup> red: array<f32, 128>;    // [16][8]

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let q0 = wg.y * 16u;
    if (h >= params.n_qh || q0 >= params.n_tokens) {
        return;
    }
    let tid = lid.x;
    let hd = params.hd;
    let group = max(params.n_qh / params.n_kvh, 1u);
    let kvh = min(h / group, params.n_kvh - 1u);
    let kvd = params.n_kvh * hd;
    // Phase-1 mapping: 2 query rows x 4 key columns per thread.
    let qp = tid >> 4u;
    let cg = tid & 15u;
    // Phase-2/3 mapping: one query row per 8 lanes; lane8 owns output columns lane8 + 8c.
    let qi = tid >> 3u;
    let lane8 = tid & 7u;

    let abs_first = params.start_pos + q0;
    let last_row = min(q0 + 15u, params.n_tokens - 1u);
    let kv_hi = params.start_pos + last_row + 1u;
    var kv_lo: u32 = 0u;
    if (params.window > 0u && abs_first >= params.window) {
        kv_lo = abs_first - params.window + 1u;
    }
    kv_lo = (kv_lo / 64u) * 64u;

    var m_run: f32 = -3.0e38;
    var l_run: f32 = 0.0;
    var acc: array<f32, @ACC@>;
    for (var c: u32 = 0u; c < @ACC@u; c = c + 1u) {
        acc[c] = 0.0;
    }

    for (var kv0: u32 = kv_lo; kv0 < kv_hi; kv0 = kv0 + 64u) {
        // ---- S = Q K^T (2 x 4 per thread), hd processed in chunks of 32.
        var s00: f32 = 0.0; var s01: f32 = 0.0; var s02: f32 = 0.0; var s03: f32 = 0.0;
        var s10: f32 = 0.0; var s11: f32 = 0.0; var s12: f32 = 0.0; var s13: f32 = 0.0;
        for (var d0: u32 = 0u; d0 < hd; d0 = d0 + 32u) {
            for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                let idx = tid + 128u * u;
                let r = idx >> 5u;
                let dd = idx & 31u;
                var v: f32 = 0.0;
                if (q0 + r < params.n_tokens && d0 + dd < hd) {
                    v = q[((q0 + r) * params.n_qh + h) * hd + d0 + dd];
                }
                qs[r * 33u + dd] = v;
            }
            for (var u: u32 = 0u; u < 16u; u = u + 1u) {
                let idx = tid + 128u * u;
                let j = idx >> 5u;
                let dd = idx & 31u;
                var v: f32 = 0.0;
                if (kv0 + j < kv_hi && d0 + dd < hd) {
                    v = kc[(kv0 + j) * kvd + kvh * hd + d0 + dd];
                }
                ks[j * 33u + dd] = v;
            }
            workgroupBarrier();
            for (var dd: u32 = 0u; dd < 32u; dd = dd + 1u) {
                let qa = qs[(2u * qp) * 33u + dd];
                let qb = qs[(2u * qp + 1u) * 33u + dd];
                let k0 = ks[cg * 33u + dd];
                let k1 = ks[(cg + 16u) * 33u + dd];
                let k2 = ks[(cg + 32u) * 33u + dd];
                let k3 = ks[(cg + 48u) * 33u + dd];
                s00 = fma(qa, k0, s00); s01 = fma(qa, k1, s01); s02 = fma(qa, k2, s02); s03 = fma(qa, k3, s03);
                s10 = fma(qb, k0, s10); s11 = fma(qb, k1, s11); s12 = fma(qb, k2, s12); s13 = fma(qb, k3, s13);
            }
            workgroupBarrier();
        }
        // ---- scale, softcap, causal / window mask; scatter to ss.
        for (var r: u32 = 0u; r < 2u; r = r + 1u) {
            let row = 2u * qp + r;
            let abs_pos = params.start_pos + q0 + row;
            var w_lo: u32 = 0u;
            if (params.window > 0u && abs_pos >= params.window) {
                w_lo = abs_pos - params.window + 1u;
            }
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let col = cg + 16u * c;
                var sv = select(select(s10, s11, c == 1u), select(s12, s13, c == 3u), c >= 2u);
                if (r == 0u) {
                    sv = select(select(s00, s01, c == 1u), select(s02, s03, c == 3u), c >= 2u);
                }
                sv = sv * params.scale;
                if (params.softcap > 0.0) {
                    sv = params.softcap * tanh(sv / params.softcap);
                }
                let j_abs = kv0 + col;
                let ok = j_abs <= abs_pos && j_abs >= w_lo && q0 + row < params.n_tokens;
                ss[row * 65u + col] = select(-3.0e38, sv, ok);
            }
        }
        workgroupBarrier();
        // ---- online softmax: lane8 handles columns lane8 + 8c of row qi.
        var mx: f32 = -3.0e38;
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            mx = max(mx, ss[qi * 65u + lane8 + 8u * c]);
        }
        red[qi * 8u + lane8] = mx;
        workgroupBarrier();
        var row_max: f32 = -3.0e38;
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            row_max = max(row_max, red[qi * 8u + c]);
        }
        let m_new = max(m_run, row_max);
        let corr = exp(m_run - m_new);
        var psum: f32 = 0.0;
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            let sv = ss[qi * 65u + lane8 + 8u * c];
            let p = select(0.0, exp(sv - m_new), sv > -1.0e30);
            ss[qi * 65u + lane8 + 8u * c] = p;
            psum = psum + p;
        }
        workgroupBarrier();
        red[qi * 8u + lane8] = psum;
        workgroupBarrier();
        var row_sum: f32 = 0.0;
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            row_sum = row_sum + red[qi * 8u + c];
        }
        l_run = l_run * corr + row_sum;
        m_run = m_new;
        for (var c: u32 = 0u; c < @ACC@u; c = c + 1u) {
            acc[c] = acc[c] * corr;
        }
        // ---- O += P V in chunks of 16 keys.
        for (var jc: u32 = 0u; jc < 64u; jc = jc + 16u) {
            for (var idx: u32 = tid; idx < 16u * hd; idx = idx + 128u) {
                let jj = idx / hd;
                let d = idx - jj * hd;
                var v: f32 = 0.0;
                if (kv0 + jc + jj < kv_hi) {
                    v = vc[(kv0 + jc + jj) * kvd + kvh * hd + d];
                }
                vs[idx] = v;
            }
            workgroupBarrier();
            for (var jj: u32 = 0u; jj < 16u; jj = jj + 1u) {
                let p = ss[qi * 65u + jc + jj];
                for (var c: u32 = 0u; c < @ACC@u; c = c + 1u) {
                    if (lane8 + 8u * c < hd) {
                        acc[c] = fma(p, vs[jj * hd + lane8 + 8u * c], acc[c]);
                    }
                }
            }
            workgroupBarrier();
        }
    }

    if (q0 + qi < params.n_tokens) {
        let inv = 1.0 / max(l_run, 1.0e-30);
        let ob = ((q0 + qi) * params.n_qh + h) * hd;
        for (var c: u32 = 0u; c < @ACC@u; c = c + 1u) {
            if (lane8 + 8u * c < hd) {
                out[ob + lane8 + 8u * c] = acc[c] * inv;
            }
        }
    }
}
"#;

/// WGSL of the tiled prefill attention for head sizes up to `max_hd` (128 or 256).
pub(crate) fn attn_prefill_tiled_wgsl(max_hd: usize) -> String {
    TEMPLATE.replace("@VS_LEN@", &(16 * max_hd).to_string()).replace("@ACC@", &(max_hd / 8).to_string())
}

#[cfg(test)]
mod tests;
