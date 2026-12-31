//! Tensor-core (cooperative matrix) dense prefill GEMM.
//!
//! Same contract as the FMA tile GEMM it replaces ([`crate::tile_gemm::dense_tile_gemm_wgsl`]): bindings
//! `(params, x: vec4<f32>, w: u32 (quantised weights), out: f32)`, params `{n_in, n_out, n_rows, out_tile_x, w_off}`,
//! grid `(out tiles of 64 [x/y], 1, row tiles of 64)`, `out[row * n_out + o] = x[row] . w[o]`. Only the inner loop
//! changes, after llama.cpp's Vulkan `mul_mm` coopmat path: a workgroup of four subgroups owns a 64x64 output tile
//! (each subgroup a 32x32 quadrant = 2x2 `coop_mat16x16<f32, C>` accumulators), each K step of 64 stages
//!
//! * the activation slab as f16 `sa[m][k]` (row-major), and
//! * the weight slab as f16 `sb[n][k]` (k contiguous = column-major `B`), dequantised by the *same* per-type `dq8`
//!   routine as the FMA kernel ([`crate::tile_gemm::dq_spec`]), so every quant type with a tile kernel is covered,
//!
//! then every subgroup runs `K/16` f16 x f16 -> f32 `coopMultiplyAdd` steps from shared memory (Vulkan
//! `VK_KHR_cooperative_matrix`, i.e. NVIDIA tensor cores / AMD WMMA). The epilogue stages each accumulator through
//! per-subgroup shared scratch so partial row / output tiles are bounds-checked.
//!
//! Enabled when the device was opened with cooperative-matrix + f16 + subgroup support
//! ([`crate::device::coopmat_enabled`]); otherwise the FMA tile GEMM stays in use. `TLLM_WGPU_NO_COOPMAT=1` opts out.

use tllm_gguf::GgmlType;

use crate::tile_gemm::{dq_spec, DENSE_HEADER, DENSE_SETUP, MOE_HEADER, MOE_SETUP};

/// Output rows per workgroup.
pub(crate) const COOP_BM: u32 = 64;
/// Outputs per workgroup.
pub(crate) const COOP_BN: u32 = 64;
/// K per staged step.
const BK: u32 = 64;
/// Shared-memory row stride in f16 elements (BK + 8: 16-byte aligned rows, fewer bank conflicts).
const SS: u32 = BK + 8;
/// Threads per workgroup (4 subgroups of 32).
const WG: u32 = 128;

const TEMPLATE: &str = r#"enable f16;
enable wgpu_cooperative_matrix;

@HEADER@

var<workgroup> sa: array<f16, @SA_LEN@>;
var<workgroup> sb: array<f16, @SB_LEN@>;
var<workgroup> sc: array<f32, 1024>;
@HELPERS@
fn dq8(row_b: u32, k0: u32, lane: u32) -> array<f32, 8> {
    let row_w = row_b >> 2u;
    var t: array<f32, 8>;
@BODY@
    return t;
}

@compute @workgroup_size(@WG@, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_id) sgid: u32,
    @builtin(subgroup_invocation_id) lane_id: u32,
) {
    let o0 = (wg.y * params.out_tile_x + wg.x) * @BN@u;
    if (o0 >= params.n_out) {
        return;
    }
@SETUP@
    let tid = lid.x;
    let xs4 = params.n_in >> 2u;
    let row_bytes = @ROW_BYTES@;

    // Weight loader: this thread owns output row `bn` and the 8-wide k groups `bg0 + 2 * p` of every K step.
    let bn = tid & 63u;
    let bg0 = tid >> 6u;
    var b_row = 0xffffffffu;
    if (o0 + bn < params.n_out) {
        b_row = exp_base + (o0 + bn) * row_bytes;
    }
    // Activation loader: row `(tid >> 4) + 8 * p`, k-quad `tid & 15`.
    let a_kq = tid & 15u;
    let a_r0 = tid >> 4u;
    var a_off: array<u32, 8>;
    for (var p: u32 = 0u; p < 8u; p = p + 1u) {
        a_off[p] = 0xffffffffu;
        let r = a_r0 + p * 8u;
        if (r < cnt) {
            a_off[p] = (@A_ROW@) * xs4;
        }
    }

    let wm = (sgid >> 1u) * 32u;
    let wn = (sgid & 1u) * 32u;
    var c00 = coop_mat16x16<f32, C>();
    var c01 = coop_mat16x16<f32, C>();
    var c10 = coop_mat16x16<f32, C>();
    var c11 = coop_mat16x16<f32, C>();

    for (var kb: u32 = 0u; kb < params.n_in; kb = kb + @BK@u) {
        for (var p: u32 = 0u; p < 8u; p = p + 1u) {
            let r = a_r0 + p * 8u;
            var v = vec4<f32>(0.0);
            if (a_off[p] != 0xffffffffu) {
                v = x4[a_off[p] + (kb >> 2u) + a_kq];
            }
            let d = r * @SS@u + a_kq * 4u;
            sa[d] = f16(v.x);
            sa[d + 1u] = f16(v.y);
            sa[d + 2u] = f16(v.z);
            sa[d + 3u] = f16(v.w);
        }
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            let g = bg0 + p * 2u;
            let k0 = kb + (g >> 2u) * 32u;
            var t = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            if (b_row != 0xffffffffu) {
                t = dq8(b_row, k0, g & 3u);
            }
            let d = bn * @SS@u + g * 8u;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                sb[d + i] = f16(t[i]);
            }
        }
        workgroupBarrier();
        for (var kk: u32 = 0u; kk < @BK@u; kk = kk + 16u) {
            let a0 = coopLoadT<coop_mat16x16<f16, A>>(&sa[wm * @SS@u + kk], @SS@u);
            let a1 = coopLoadT<coop_mat16x16<f16, A>>(&sa[(wm + 16u) * @SS@u + kk], @SS@u);
            let b0 = coopLoad<coop_mat16x16<f16, B>>(&sb[wn * @SS@u + kk], @SS@u);
            let b1 = coopLoad<coop_mat16x16<f16, B>>(&sb[(wn + 16u) * @SS@u + kk], @SS@u);
            c00 = coopMultiplyAdd(a0, b0, c00);
            c01 = coopMultiplyAdd(a0, b1, c01);
            c10 = coopMultiplyAdd(a1, b0, c10);
            c11 = coopMultiplyAdd(a1, b1, c11);
        }
        workgroupBarrier();
    }

    // Epilogue: stage each 16x16 accumulator through this subgroup's shared scratch, then bounds-checked stores.
    let sbase = sgid * 256u;
@ESC@
@EPILOGUE@
}
"#;

fn epilogue() -> String {
    let mut s = String::new();
    for (i, j, c) in [(0u32, 0u32, "c00"), (0, 1, "c01"), (1, 0, "c10"), (1, 1, "c11")] {
        s.push_str(&format!(
            "    coopStoreT({c}, &sc[sbase], 16u);
    workgroupBarrier();
    for (var e: u32 = 0u; e < 8u; e = e + 1u) {{
        let idx = lane_id + e * 32u;
        let lr = wm + {i}u * 16u + (idx >> 4u);
        let oc = o0 + wn + {j}u * 16u + (idx & 15u);
        if (lr < cnt && oc < params.n_out) {{
            out[(@OUT_ROW@) * params.n_out + oc] = sc[sbase + idx] * esc;
        }}
    }}
    workgroupBarrier();
"
        ));
    }
    s
}

/// WGSL of the cooperative-matrix dense GEMM for `ty`, or `None` when `ty` has no tile dequant routine.
pub(crate) fn coop_gemm_wgsl(ty: GgmlType) -> Option<String> {
    gen(ty, true)
}

/// WGSL of the cooperative-matrix expert-sorted `mul_mat_id` GEMM (the `BM = 64` MoE tile variant, same bindings,
/// params and tile table as [`crate::tile_gemm::moe_tile_gemm_wgsl`]).
pub(crate) fn coop_moe_gemm_wgsl(ty: GgmlType) -> Option<String> {
    gen(ty, false)
}

fn gen(ty: GgmlType, dense: bool) -> Option<String> {
    let spec = dq_spec(ty)?;
    let (header, setup, a_row, out_row) = if dense {
        (
            DENSE_HEADER.to_string(),
            DENSE_SETUP.replace("@BM@", &COOP_BM.to_string()),
            "start + r".to_string(),
            "start + lr".to_string(),
        )
    } else {
        (
            MOE_HEADER.to_string(),
            MOE_SETUP.to_string(),
            "jobs[params.sorted_off + start + r] / params.x_div".to_string(),
            "jobs[params.sorted_off + start + lr]".to_string(),
        )
    };
    let esc = if spec.expert_scale && !dense {
        "    let esc = bitcast<f32>(w_u32[(exp_base + params.exp_stride_bytes - 4u) >> 2u]);"
    } else {
        "    let esc = 1.0;"
    };
    let src = TEMPLATE
        .replace("@EPILOGUE@", &epilogue())
        .replace("@HEADER@", &header)
        .replace("@SETUP@", &setup)
        .replace("@A_ROW@", &a_row)
        .replace("@OUT_ROW@", &out_row)
        .replace("@ESC@", esc)
        .replace("@SA_LEN@", &(COOP_BM * SS).to_string())
        .replace("@SB_LEN@", &(COOP_BN * SS).to_string())
        .replace("@HELPERS@", &spec.helpers)
        .replace("@BODY@", &spec.body)
        .replace("@WG@", &WG.to_string())
        .replace("@BN@", &COOP_BN.to_string())
        .replace("@BM@", &COOP_BM.to_string())
        .replace("@BK@", &BK.to_string())
        .replace("@SS@", &SS.to_string())
        .replace("@ROW_BYTES@", &spec.row_bytes);
    Some(crate::shaders::inject_table_init(src))
}

#[cfg(test)]
mod tests;
