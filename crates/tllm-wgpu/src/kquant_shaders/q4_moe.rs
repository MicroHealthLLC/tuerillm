//! Decode (one token) routed-expert matvecs of the Qwen4 graph, generated from the shared per-type `item_dot` routines.
//!
//! A workgroup is 256 threads; `T` threads cooperate on one output row (`256 / T` rows per workgroup), threads stride
//! over the row's work items so neighbours read neighbouring bytes, and the partial sums meet in shared memory. The
//! grid is `(row tiles, 1, n_slots)`; slot `g` reads its job `[expert, 1, x_row, 0, 0, 0, out_row, ..]` (10 words, same
//! table as `mul_mat_id`). The matvec is split over many threads per row so a 512-row expert matrix still fills the
//! GPU with eight experts in flight (the shared kernel gives one 32-lane subgroup per row pair).
//!
//! `gate_up`: `out[slot][o] = silu(gate_e(x)[o]) * up_e(x)[o]` from two banks (any two kinds) in one dispatch.
//! `single`: `out[slot][o] = w_e(x)[o]`.

use super::{patch_weight_index, rename_fns, QKind, HELPERS};

const HEAD: &str = r#"
struct P {
    n_in: u32,
    n_out: u32,
    n_groups: u32,
    out_tile_x: u32,
    stride_g: u32,
    w_off_g: u32,
    w_off_u: u32,
    stride_u: u32,
};
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
"#;

/// Generate the decode kernel with the portable tree-reduction fallback (safe on adapters without
/// `wgpu::Features::SUBGROUP`). Use [`q4_moe_decode_wgsl_with`] to opt into the subgroup-accelerated kernel.
#[cfg(test)]
pub(crate) fn q4_moe_decode_wgsl(kg: QKind, ku: Option<QKind>, t: u32) -> String {
    q4_moe_decode_wgsl_with(kg, ku, t, false)
}

/// Generate the decode kernel. `ku = Some(kind)` makes it the fused gate/up (+ SiLU * up) kernel with a second weight
/// binding; bindings are `(params, x4, w[, w2], jobs, out)`.
///
/// When `use_subgroups` is `true` (requires `wgpu::Features::SUBGROUP`; naga enables subgroup builtins from the device
/// feature alone and rejects `enable subgroups;`), rows that fit within one subgroup (`T <= sg_size && sg_size % T == 0`)
/// reduce with `subgroupAdd` (`T == sg_size`) or `subgroupShuffleDown` (`T < sg_size`) with **zero** barriers and no
/// shared memory. Wider `T` splits across subgroups using `subgroupAdd` + a single `workgroupBarrier()`.
pub(crate) fn q4_moe_decode_wgsl_with(kg: QKind, ku: Option<QKind>, t: u32, use_subgroups: bool) -> String {
    let (be, bb, ipb) = kg.geom();
    let mut s = String::from(HEAD);
    if ku.is_some() {
        s.push_str("@group(0) @binding(3) var<storage, read> w2_u32: array<u32>;\n");
    }
    let jb = if ku.is_some() { 4 } else { 3 };
    s.push_str(&format!(
        "@group(0) @binding({jb}) var<storage, read> jobs: array<u32>;\n\
         @group(0) @binding({}) var<storage, read_write> out: array<f32>;\n",
        jb + 1
    ));
    // For the subgroup path, `T <= sg_size` uses registers only; `red_g`/`red_u` are only touched when `T > sg_size`
    // (or non-power-of-2 `sg_size`).
    s.push_str("var<workgroup> red_g: array<f32, 256>;\n");
    if ku.is_some() {
        s.push_str("var<workgroup> red_u: array<f32, 256>;\n");
    }
    let wdep = format!("{HELPERS}{}", kg.item_src_u32());
    s.push_str(&patch_weight_index(&wdep, "w_u32", "w_u32", "params.w_off_g"));
    let (bu, ipbu) = match ku {
        Some(k) => {
            let (beu, bbu, ipbu) = k.geom();
            let wdep_u = format!("{HELPERS}{}", k.item_src_u32());
            // The up bank's own routines (`item_dot_b`, ...) reading `w2_u32`.
            s.push_str(&patch_weight_index(&rename_fns(&wdep_u), "w_u32", "w2_u32", "params.w_off_u"));
            assert_eq!(beu, be, "gate / up kinds must share the activation block width");
            (bbu, ipbu)
        }
        None => (0, 0),
    };
    if use_subgroups {
        s.push_str(
            r#"
const T: u32 = @T@u;
const ROWS: u32 = 256u / T;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let r = lidx / T;
    let t = lidx % T;
    let o = wg.x * ROWS + r;
    let g = wg.z;
    let jb = g * 10u;
    let eid = jobs[jb];
    let xs4 = params.n_in / 4u;
    let xo = jobs[jb + 2u] * xs4;
    let n_blk = params.n_in / @BE@u;
    var ag = 0.0;
"#,
        );
    } else {
        s.push_str(
            r#"
const T: u32 = @T@u;
const ROWS: u32 = 256u / T;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lidx = lid.x;
    let r = lidx / T;
    let t = lidx % T;
    let o = wg.x * ROWS + r;
    let g = wg.z;
    let jb = g * 10u;
    let eid = jobs[jb];
    let xs4 = params.n_in / 4u;
    let xo = jobs[jb + 2u] * xs4;
    let n_blk = params.n_in / @BE@u;
    var ag = 0.0;
"#,
        );
    }
    if ku.is_some() {
        s.push_str("    var au = 0.0;\n");
    }
    s.push_str(
        r#"    if (o < params.n_out) {
        let rbg = eid * params.stride_g + o * n_blk * @BB@u;
        let total = n_blk * @IPB@u;
        var item = t;
        while (item < total) {
            let sb = item / @IPB@u;
            let j = item % @IPB@u;
            let xi = vec4<u32>(xo + sb * @BE4@u);
            ag = ag + item_dot(rbg + sb * @BB@u, j, xi, 1u).x;
            item = item + T;
        }
"#,
    );
    if ku.is_some() {
        s.push_str(
            r#"        let rbu = eid * params.stride_u + o * n_blk * @BBU@u;
        let totalu = n_blk * @IPBU@u;
        var itemu = t;
        while (itemu < totalu) {
            let sb = itemu / @IPBU@u;
            let j = itemu % @IPBU@u;
            let xi = vec4<u32>(xo + sb * @BE4@u);
            au = au + item_dot_b(rbu + sb * @BBU@u, j, xi, 1u).x;
            itemu = itemu + T;
        }
"#,
        );
    }
    s.push_str("    }\n");
    let write_out = |g_var: &str, u_var: &str, indent: &str| {
        if ku.is_some() {
            format!("{indent}out[jobs[jb + 6u] * params.n_out + o] = {g_var} / (1.0 + exp(-{g_var})) * {u_var};\n")
        } else {
            format!("{indent}out[jobs[jb + 6u] * params.n_out + o] = {g_var};\n")
        }
    };
    if use_subgroups {
        s.push_str("    let lanes = min(sg_size, 256u);\n");
        s.push_str("    if (T <= lanes && (lanes % T) == 0u) {\n");
        s.push_str("        if (T == lanes) {\n");
        s.push_str("            ag = subgroupAdd(ag);\n");
        if ku.is_some() {
            s.push_str("            au = subgroupAdd(au);\n");
        }
        s.push_str("        } else {\n");
        s.push_str("            var delta: u32 = T / 2u;\n");
        s.push_str("            while (delta > 0u) {\n");
        s.push_str("                ag = ag + subgroupShuffleDown(ag, delta);\n");
        if ku.is_some() {
            s.push_str("                au = au + subgroupShuffleDown(au, delta);\n");
        }
        s.push_str("                delta = delta >> 1u;\n");
        s.push_str("            }\n");
        s.push_str("        }\n");
        s.push_str("        if (t == 0u && o < params.n_out) {\n");
        s.push_str(&write_out("ag", "au", "            "));
        s.push_str("        }\n");
        s.push_str("    } else if (T > lanes && (T % lanes) == 0u) {\n");
        s.push_str("        let sg_ag = subgroupAdd(ag);\n");
        if ku.is_some() {
            s.push_str("        let sg_au = subgroupAdd(au);\n");
        }
        s.push_str("        let sgi = lidx / lanes;\n");
        s.push_str("        if (lane == 0u) {\n");
        s.push_str("            red_g[sgi] = sg_ag;\n");
        if ku.is_some() {
            s.push_str("            red_u[sgi] = sg_au;\n");
        }
        s.push_str("        }\n");
        s.push_str("        workgroupBarrier();\n");
        s.push_str("        if (t == 0u && o < params.n_out) {\n");
        s.push_str("            let n_sg = T / lanes;\n");
        s.push_str("            let base_sg = r * n_sg;\n");
        s.push_str("            var sum_g = 0.0;\n");
        if ku.is_some() {
            s.push_str("            var sum_u = 0.0;\n");
        }
        s.push_str("            for (var k: u32 = 0u; k < n_sg; k = k + 1u) {\n");
        s.push_str("                sum_g = sum_g + red_g[base_sg + k];\n");
        if ku.is_some() {
            s.push_str("                sum_u = sum_u + red_u[base_sg + k];\n");
        }
        s.push_str("            }\n");
        s.push_str(&write_out("sum_g", "sum_u", "            "));
        s.push_str("        }\n");
        s.push_str("    } else {\n");
        s.push_str("        red_g[lidx] = ag;\n");
        if ku.is_some() {
            s.push_str("        red_u[lidx] = au;\n");
        }
        s.push_str("        workgroupBarrier();\n");
        s.push_str("        if (t == 0u && o < params.n_out) {\n");
        s.push_str("            var sum_g = 0.0;\n");
        if ku.is_some() {
            s.push_str("            var sum_u = 0.0;\n");
        }
        s.push_str("            for (var k: u32 = 0u; k < T; k = k + 1u) {\n");
        s.push_str("                sum_g = sum_g + red_g[lidx + k];\n");
        if ku.is_some() {
            s.push_str("                sum_u = sum_u + red_u[lidx + k];\n");
        }
        s.push_str("            }\n");
        s.push_str(&write_out("sum_g", "sum_u", "            "));
        s.push_str("        }\n");
        s.push_str("    }\n}\n");
    } else {
        s.push_str("    red_g[lidx] = ag;\n");
        if ku.is_some() {
            s.push_str("    red_u[lidx] = au;\n");
        }
        s.push_str("    workgroupBarrier();\n    for (var s: u32 = T / 2u; s > 0u; s = s >> 1u) {\n        if (t < s) {\n            red_g[lidx] = red_g[lidx] + red_g[lidx + s];\n");
        if ku.is_some() {
            s.push_str("            red_u[lidx] = red_u[lidx] + red_u[lidx + s];\n");
        }
        s.push_str("        }\n        workgroupBarrier();\n    }\n    if (t == 0u && o < params.n_out) {\n");
        if ku.is_some() {
            s.push_str("        let gv = red_g[lidx];\n        out[jobs[jb + 6u] * params.n_out + o] = gv / (1.0 + exp(-gv)) * red_u[lidx];\n");
        } else {
            s.push_str("        out[jobs[jb + 6u] * params.n_out + o] = red_g[lidx];\n");
        }
        s.push_str("    }\n}\n");
    }
    s.replace("@T@", &t.to_string())
        .replace("@BE4@", &(be / 4).to_string())
        .replace("@BE@", &be.to_string())
        .replace("@BBU@", &bu.to_string())
        .replace("@IPBU@", &ipbu.to_string())
        .replace("@BB@", &bb.to_string())
        .replace("@IPB@", &ipb.to_string())
}

impl QKind {
    /// Kinds the Qwen4 decode expert kernels cover (no lookup tables / per-expert scales).
    pub(crate) fn q4_moe_ok(self) -> bool {
        matches!(
            self,
            QKind::Q2K | QKind::Q3K | QKind::Q4K | QKind::Q5K | QKind::Q6K | QKind::Q8_0 | QKind::Q4_0 | QKind::Q4_1
        )
    }
}
