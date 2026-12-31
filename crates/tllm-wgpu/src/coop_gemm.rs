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

/// K per staged step (the per-type `dq8` routines decode 8 consecutive weights; 8 groups cover one step).
const BK: u32 = 64;
/// Shared-memory row stride in f16 elements (BK + 8: 16-byte aligned rows, fewer bank conflicts).
const SS: u32 = BK + 8;

/// Tile shape: `bm x bn` outputs per workgroup, `sgm x sgn` subgroups (32 invocations each), every subgroup owning a
/// `(bm / sgm) x (bn / sgn)` block of 16x16 accumulators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CoopCfg {
    pub(crate) bm: u32,
    pub(crate) bn: u32,
    pub(crate) sgm: u32,
    pub(crate) sgn: u32,
}

impl CoopCfg {
    /// Threads per workgroup.
    pub(crate) fn wg(&self) -> u32 {
        self.sgm * self.sgn * 32
    }

    fn check(&self) {
        let wg = self.wg();
        assert!(self.bm.is_multiple_of(self.sgm * 16) && self.bn.is_multiple_of(self.sgn * 16));
        assert!(wg.is_multiple_of(self.bn) && (self.bn * 8).is_multiple_of(wg), "weight loader mapping");
        assert!((self.bm * 16).is_multiple_of(wg), "activation loader mapping");
        let smem = (self.bm + self.bn) * SS * 2 + (wg / 32) * 1024;
        assert!(smem <= 48 * 1024, "coop tile needs {smem} B of workgroup memory");
    }

    /// Dense prefill tiles, largest first; a call uses the first one that gives the GPU enough workgroups (see
    /// `WgpuComputePipelines::coop_variant`). The 128x128 / 8-subgroup tile is the best measured shape (RTX A5000,
    /// 512 x 2560 x 10240 Q8_0: 32 TFLOPS vs 26 for 128x64 and 18 for 64x64). `TLLM_WGPU_COOP_CFG=BMxBNxSGMxSGN`
    /// pins a single tile.
    pub(crate) fn dense_variants() -> &'static [CoopCfg] {
        static C: std::sync::OnceLock<Vec<CoopCfg>> = std::sync::OnceLock::new();
        C.get_or_init(|| {
            if let Some(c) = std::env::var("TLLM_WGPU_COOP_CFG").ok().and_then(|v| Self::parse(&v)) {
                return vec![c];
            }
            vec![
                Self { bm: 128, bn: 128, sgm: 4, sgn: 2 },
                Self { bm: 128, bn: 64, sgm: 4, sgn: 2 },
                Self { bm: 64, bn: 64, sgm: 2, sgn: 2 },
            ]
        })
    }

    /// Tile of the expert-sorted `mul_mat_id` GEMM (`TLLM_WGPU_COOP_MOE_CFG`): a smaller `BM`, because a typical
    /// expert only receives a few dozen slots per prompt batch and a mostly-empty tile wastes tensor-core issue slots.
    pub(crate) fn moe() -> Self {
        static C: std::sync::OnceLock<CoopCfg> = std::sync::OnceLock::new();
        *C.get_or_init(|| Self::from_env("TLLM_WGPU_COOP_MOE_CFG", Self { bm: 64, bn: 64, sgm: 2, sgn: 2 }))
    }

    fn from_env(var: &str, default: Self) -> Self {
        let c = std::env::var(var).ok().and_then(|v| Self::parse(&v)).unwrap_or(default);
        c.check();
        c
    }

    pub(crate) fn parse(v: &str) -> Option<Self> {
        let p: Vec<u32> = v.split('x').filter_map(|s| s.parse().ok()).collect();
        let [bm, bn, sgm, sgn] = p[..] else { return None };
        let c = Self { bm, bn, sgm, sgn };
        c.check();
        Some(c)
    }
}

const TEMPLATE: &str = r#"enable f16;
enable wgpu_cooperative_matrix;

@HEADER@

var<workgroup> sa: array<f16, @SA_LEN@>;
var<workgroup> sb: array<f16, @SB_LEN@>;
var<workgroup> sc: array<f32, @SC_LEN@>;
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

    // Weight loader: this thread owns output row `bn` and the 8-wide k groups `bg0 + @B_STEP@ * p` of every K step.
    let bn = tid % @BN@u;
    let bg0 = tid / @BN@u;
    var b_row = 0xffffffffu;
    if (o0 + bn < params.n_out) {
        b_row = exp_base + (o0 + bn) * row_bytes;
    }
    // Activation loader: row `a_r0 + @A_STEP@ * p`, k-quad `a_kq`.
    let a_kq = tid & 15u;
    let a_r0 = tid >> 4u;
@A_SETUP@
    let wm = (sgid / @SGN@u) * @TM@u;
    let wn = (sgid % @SGN@u) * @TN@u;
@ACC_DECL@
@A_PRE@
    for (var kb: u32 = 0u; kb < params.n_in; kb = kb + @BK@u) {
@A_STAGE@
@B_STAGE@
        workgroupBarrier();
@A_PREFETCH@
        for (var kk: u32 = 0u; kk < @BK@u; kk = kk + 16u) {
@MMA@
        }
        workgroupBarrier();
    }

    // Epilogue: stage each 16x16 accumulator through this subgroup's shared scratch, then bounds-checked stores.
    let sbase = sgid * 256u;
@ESC@
@EPILOGUE@
}
"#;

/// Unrolled activation-loader code: `(setup, pre-loop, per-step staging, post-barrier prefetch)`. `prefetch` keeps the
/// next K step's slab in registers while the current one is multiplied (`TLLM_WGPU_COOP_PF=1`); `noa` replaces the
/// global loads with constants (bench ablation).
fn a_loader(iters: u32, step: u32, a_row: &str, prefetch: bool, noa: bool) -> (String, String, String, String) {
    let (mut setup, mut pre, mut stage, mut pf) = (String::new(), String::new(), String::new(), String::new());
    let load = |dst: &str, kb: &str| {
        if noa {
            format!("{dst} = vec4<f32>(1.0, 0.5, 0.25, 1.0);")
        } else {
            format!("{dst} = x4[a_off + ({kb} >> 2u) + a_kq];")
        }
    };
    for p in 0..iters {
        let r = format!("(a_r0 + {}u)", p * step);
        setup.push_str(&format!(
            "    var a_off{p} = 0xffffffffu;\n    if ({r} < cnt) {{\n        a_off{p} = ({}) * xs4;\n    }}\n",
            a_row.replace("{R}", &r)
        ));
        let store = |v: &str| {
            format!(
                "        {{\n            let d = {r} * {SS}u + a_kq * 4u;\n            sa[d] = f16({v}.x);\n            sa[d + 1u] = f16({v}.y);\n            sa[d + 2u] = f16({v}.z);\n            sa[d + 3u] = f16({v}.w);\n        }}\n"
            )
        };
        let ld = |dst: String, kb: &str| load(&dst, kb).replace("a_off +", &format!("a_off{p} +"));
        if prefetch {
            pre.push_str(&format!(
                "    var va{p} = vec4<f32>(0.0);\n    if (a_off{p} != 0xffffffffu) {{ {} }}\n",
                ld(format!("va{p}"), "0u")
            ));
            stage.push_str(&store(&format!("va{p}")));
            pf.push_str(&format!("            if (a_off{p} != 0xffffffffu) {{ {} }}\n", ld(format!("va{p}"), "kn")));
        } else {
            stage.push_str(&format!(
                "        var v{p} = vec4<f32>(0.0);\n        if (a_off{p} != 0xffffffffu) {{ {} }}\n",
                ld(format!("v{p}"), "kb")
            ));
            stage.push_str(&store(&format!("v{p}")));
        }
    }
    let pf = if prefetch {
        format!("        let kn = kb + {BK}u;\n        if (kn < params.n_in) {{\n{pf}        }}\n")
    } else {
        String::new()
    };
    (setup, pre, stage, pf)
}

/// Unrolled weight-loader code: this thread dequantises the 8-wide k groups `bg0 + step * p` of its output row.
fn b_loader(iters: u32, step: u32, nodq: bool) -> String {
    let mut s = String::new();
    for p in 0..iters {
        let call = if nodq {
            "t = array<f32, 8>(1.0, 0.5, 0.25, 1.0, 1.0, 0.5, 0.25, 1.0);".to_string()
        } else {
            format!("t = dq8(b_row, kb + ((bg0 + {0}u) >> 2u) * 32u, (bg0 + {0}u) & 3u);", p * step)
        };
        s.push_str(&format!(
            "        {{
            var t = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            if (b_row != 0xffffffffu) {{
                {call}
            }}
            let d = bn * {SS}u + (bg0 + {}u) * 8u;
",
            p * step
        ));
        for i in 0..8 {
            s.push_str(&format!("            sb[d + {i}u] = f16(t[{i}]);\n"));
        }
        s.push_str("        }\n");
    }
    s
}

fn acc_decl(fm: u32, fn_: u32) -> String {
    let mut s = String::new();
    for i in 0..fm {
        for j in 0..fn_ {
            s.push_str(&format!("    var c{i}_{j} = coop_mat16x16<f32, C>();\n"));
        }
    }
    s
}

fn mma(fm: u32, fn_: u32) -> String {
    let mut s = String::new();
    for i in 0..fm {
        s.push_str(&format!(
            "            let a{i} = coopLoadT<coop_mat16x16<f16, A>>(&sa[(wm + {}u) * {SS}u + kk], {SS}u);\n",
            i * 16
        ));
    }
    for j in 0..fn_ {
        s.push_str(&format!(
            "            let b{j} = coopLoad<coop_mat16x16<f16, B>>(&sb[(wn + {}u) * {SS}u + kk], {SS}u);\n",
            j * 16
        ));
    }
    for i in 0..fm {
        for j in 0..fn_ {
            s.push_str(&format!("            c{i}_{j} = coopMultiplyAdd(a{i}, b{j}, c{i}_{j});\n"));
        }
    }
    s
}

fn epilogue(fm: u32, fn_: u32) -> String {
    let mut s = String::new();
    for i in 0..fm {
        for j in 0..fn_ {
            s.push_str(&format!(
                "    coopStoreT(c{i}_{j}, &sc[sbase], 16u);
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
    }
    s
}

/// WGSL of the cooperative-matrix dense GEMM for `ty` (tile [`CoopCfg::dense`]), or `None` when `ty` has no tile
/// dequant routine.
#[cfg(test)]
pub(crate) fn coop_gemm_wgsl(ty: GgmlType) -> Option<String> {
    gen(ty, true, CoopCfg::dense_variants()[0])
}

/// WGSL of the cooperative-matrix expert-sorted `mul_mat_id` GEMM: same bindings, params and tile table as
/// [`crate::tile_gemm::moe_tile_gemm_wgsl`], with `BM = CoopCfg::moe().bm` slots per tile.
pub(crate) fn coop_moe_gemm_wgsl(ty: GgmlType) -> Option<String> {
    gen(ty, false, CoopCfg::moe())
}

pub(crate) fn gen(ty: GgmlType, dense: bool, cfg: CoopCfg) -> Option<String> {
    cfg.check();
    let spec = dq_spec(ty)?;
    let wg = cfg.wg();
    let (tm, tn) = (cfg.bm / cfg.sgm, cfg.bn / cfg.sgn);
    let (fm, fn_) = (tm / 16, tn / 16);
    let (header, setup, a_row, out_row) = if dense {
        (
            DENSE_HEADER.to_string(),
            DENSE_SETUP.replace("@BM@", &cfg.bm.to_string()),
            "start + {R}".to_string(),
            "start + lr".to_string(),
        )
    } else {
        (
            MOE_HEADER.to_string(),
            MOE_SETUP.to_string(),
            "jobs[params.sorted_off + start + {R}] / params.x_div".to_string(),
            "jobs[params.sorted_off + start + lr]".to_string(),
        )
    };
    let esc = if spec.expert_scale && !dense {
        "    let esc = bitcast<f32>(w_u32[(exp_base + params.exp_stride_bytes - 4u) >> 2u]);"
    } else {
        "    let esc = 1.0;"
    };
    let prefetch = std::env::var("TLLM_WGPU_COOP_PF").is_ok_and(|v| v != "0");
    let noa = std::env::var("TLLM_WGPU_COOP_DEBUG").is_ok_and(|v| v.contains("noa"));
    let (a_setup, a_pre, a_stage, a_pf) = a_loader(cfg.bm * 16 / wg, wg / 16, &a_row, prefetch, noa);
    let nodq = std::env::var("TLLM_WGPU_COOP_DEBUG").is_ok_and(|v| v.contains("nodq"));
    let src = TEMPLATE
        .replace("@B_STAGE@", &b_loader(cfg.bn * 8 / wg, wg / cfg.bn, nodq))
        .replace("@A_SETUP@", &a_setup)
        .replace("@A_PRE@", &a_pre)
        .replace("@A_STAGE@", &a_stage)
        .replace("@A_PREFETCH@", &a_pf)
        .replace("@EPILOGUE@", &epilogue(fm, fn_))
        .replace("@MMA@", &mma(fm, fn_))
        .replace("@ACC_DECL@", &acc_decl(fm, fn_))
        .replace("@HEADER@", &header)
        .replace("@SETUP@", &setup)
        .replace("@A_ROW@", &a_row)
        .replace("@OUT_ROW@", &out_row)
        .replace("@ESC@", esc)
        .replace("@SA_LEN@", &(cfg.bm * SS).to_string())
        .replace("@SB_LEN@", &(cfg.bn * SS).to_string())
        .replace("@SC_LEN@", &((wg / 32) * 256).to_string())
        .replace("@HELPERS@", &spec.helpers)
        .replace("@BODY@", &spec.body)
        .replace("@WG@", &wg.to_string())
        .replace("@BN@", &cfg.bn.to_string())
        .replace("@BM@", &cfg.bm.to_string())
        .replace("@SGN@", &cfg.sgn.to_string())
        .replace("@TM@", &tm.to_string())
        .replace("@TN@", &tn.to_string())
        .replace("@A_ITERS@", &(cfg.bm * 16 / wg).to_string())
        .replace("@A_STEP@", &(wg / 16).to_string())
        .replace("@B_ITERS@", &(cfg.bn * 8 / wg).to_string())
        .replace("@B_STEP@", &(wg / cfg.bn).to_string())
        .replace("@BK@", &BK.to_string())
        .replace("@SS@", &SS.to_string())
        .replace("@ROW_BYTES@", &spec.row_bytes);
    // Bench-only ablations (`TLLM_WGPU_COOP_DEBUG=nodq,noa,nomma`): isolate which stage limits throughput.
    let dbg = std::env::var("TLLM_WGPU_COOP_DEBUG").unwrap_or_default();
    let mut src = src;
    if dbg.contains("nomma") {
        for l in src.clone().lines() {
            if l.contains("coopMultiplyAdd(") {
                src = src.replace(l, "");
            }
        }
    }
    Some(crate::shaders::inject_table_init(src))
}

#[cfg(test)]
mod tests;
