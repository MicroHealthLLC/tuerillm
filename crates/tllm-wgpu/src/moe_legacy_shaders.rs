//! Grouped single-dispatch `MUL_MAT_ID` kernels for the legacy 32-weight block types `Q4_1`,
//! `Q5_0` and `Q5_1`.
//!
//! Needed for Nemotron-H GGUFs: hidden 2688 / expert ff 1856 are not multiples of 256, so the
//! K-quant files fall back to these legacy types for the routed expert banks. Same job layout,
//! bindings and reduction as `MUL_MAT_ID_Q4_0_WGSL`.

const TEMPLATE: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_groups: u32,
    out_tile_x: u32,
    exp_stride_bytes: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<vec4<f32>, 64>;

fn load_u8(byte_off: u32) -> u32 {
    let word = w_u32[byte_off >> 2u];
    return (word >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn load_f16_2b(byte_off: u32) -> f32 {
    let w = w_u32[byte_off >> 2u];
    let bits = select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(bits).x;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg.y * params.out_tile_x + wg.x;
    let g = wg.z;
    if (o >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_id = jobs[jb];
    let nr = jobs[jb + 1u];
    let xr0 = jobs[jb + 2u] * params.n_in;
    let xr1 = jobs[jb + 3u] * params.n_in;
    let xr2 = jobs[jb + 4u] * params.n_in;
    let xr3 = jobs[jb + 5u] * params.n_in;
    let tid = lid.x;
    let n_blk = params.n_in / 32u;
    let row_base = exp_id * params.exp_stride_bytes + o * n_blk * @BLK@u;

    var acc = vec4<f32>(0.0);
    var blk = tid;
    while (blk < n_blk) {
        let b_off = row_base + blk * @BLK@u;
        let d = load_f16_2b(b_off);
        @HEAD@
        let xb = blk * 32u;
        var bs = vec4<f32>(0.0);
        var xs = vec4<f32>(0.0);
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qb = load_u8(b_off + @QS@u + j);
            @UNPACK@
            let xa0 = x[xr0 + xb + j];
            let xb0 = x[xr0 + xb + 16u + j];
            bs.x = bs.x + xa0 * w0 + xb0 * w1;
            xs.x = xs.x + xa0 + xb0;
            if (nr > 1u) {
                let xa = x[xr1 + xb + j];
                let xc = x[xr1 + xb + 16u + j];
                bs.y = bs.y + xa * w0 + xc * w1;
                xs.y = xs.y + xa + xc;
            }
            if (nr > 2u) {
                let xa = x[xr2 + xb + j];
                let xc = x[xr2 + xb + 16u + j];
                bs.z = bs.z + xa * w0 + xc * w1;
                xs.z = xs.z + xa + xc;
            }
            if (nr > 3u) {
                let xa = x[xr3 + xb + j];
                let xc = x[xr3 + xb + 16u + j];
                bs.w = bs.w + xa * w0 + xc * w1;
                xs.w = xs.w + xa + xc;
            }
        }
        acc = acc + d * bs @MIN@;
        blk = blk + 64u;
    }

    smem[tid] = acc;
    workgroupBarrier();
    var s: u32 = 32u;
    while (s > 0u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        let r = smem[0];
        out[jobs[jb + 6u] * params.n_out + o] = r.x;
        if (nr > 1u) { out[jobs[jb + 7u] * params.n_out + o] = r.y; }
        if (nr > 2u) { out[jobs[jb + 8u] * params.n_out + o] = r.z; }
        if (nr > 3u) { out[jobs[jb + 9u] * params.n_out + o] = r.w; }
    }
}
"#;

const QH_LOAD: &str = "load_u8(b_off + QHOFF) | (load_u8(b_off + QHOFF + 1u) << 8u) | (load_u8(b_off + QHOFF + 2u) << 16u) | (load_u8(b_off + QHOFF + 3u) << 24u)";

fn build(blk: u32, head: &str, qs: u32, unpack: &str, min: &str) -> String {
    TEMPLATE
        .replace("@BLK@", &blk.to_string())
        .replace("@HEAD@", head)
        .replace("@QS@", &qs.to_string())
        .replace("@UNPACK@", unpack)
        .replace("@MIN@", min)
}

/// `Q4_1`: 20-byte block `{f16 d, f16 m, qs[16]}`; `w = d*q + m`.
pub fn mul_mat_id_q4_1_wgsl() -> String {
    build(
        20,
        "let mn = load_f16_2b(b_off + 2u);",
        4,
        "let w0 = f32(qb & 0x0fu);\n            let w1 = f32(qb >> 4u);",
        "+ mn * xs",
    )
}

/// `Q5_0`: 22-byte block `{f16 d, u32 qh, qs[16]}`; `w = d*(q5 - 16)`.
pub fn mul_mat_id_q5_0_wgsl() -> String {
    let qh = QH_LOAD.replace("QHOFF", "2u");
    build(
        22,
        &format!("let qh = {qh};"),
        6,
        "let w0 = f32(i32((qb & 0x0fu) | (((qh >> j) & 1u) << 4u)) - 16);\n            \
         let w1 = f32(i32((qb >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u)) - 16);",
        "",
    )
}

/// `Q5_1`: 24-byte block `{f16 d, f16 m, u32 qh, qs[16]}`; `w = d*q5 + m`.
pub fn mul_mat_id_q5_1_wgsl() -> String {
    let qh = QH_LOAD.replace("QHOFF", "4u");
    build(
        24,
        &format!("let mn = load_f16_2b(b_off + 2u);\n        let qh = {qh};"),
        8,
        "let w0 = f32((qb & 0x0fu) | (((qh >> j) & 1u) << 4u));\n            \
         let w1 = f32((qb >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u));",
        "+ mn * xs",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_moe_kernels_validate_with_naga() {
        for (name, src) in
            [("Q4_1", mul_mat_id_q4_1_wgsl()), ("Q5_0", mul_mat_id_q5_0_wgsl()), ("Q5_1", mul_mat_id_q5_1_wgsl())]
        {
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("parse {name}:\n{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("validate {name}:\n{e:#?}"));
        }
    }
}
