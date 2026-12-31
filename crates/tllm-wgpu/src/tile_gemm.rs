//! Expert-sorted, tiled `MUL_MAT_ID` GEMM for prefill (vLLM `moe_align_block_size` / llama.cpp `mul_mm_id` style).
//!
//! The 4-token `mul_mat_id` kernels re-read an expert's weights once per 4 routed rows and run one dot product
//! per output, so a 512-token prefill is bound by dequantisation and weight traffic, not arithmetic. Here the
//! `(token, expert)` slots are first sorted by expert ([`MOE_TILE_JOBS_WGSL`], one workgroup), cut into tiles of
//! `BM` slots, and each workgroup runs a real shared-memory GEMM tile: a `BM x BK` slab of activations and a
//! `BN x BK` slab of weights (dequantised once, into shared memory, by a per-type `dq8` routine) feed a
//! `TM x TN` register tile per thread. One weight dequant is shared by `BM` slots instead of 4.
//!
//! The kernels are generated from one template ([`moe_tile_gemm_wgsl`]) plus a per-quant dequant routine
//! ([`dq_spec`]) that decodes 8 consecutive weights of a row. Output rows are slot-indexed (`out[slot * n_out + o]`),
//! the same layout the 4-token kernels write, so the activation / combine kernels are unchanged.

use tllm_gguf::GgmlType;

/// Minimum batch (tokens) that takes the tiled expert GEMM instead of the 4-token kernels.
pub(crate) fn tile_min_tokens() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_WGPU_MOE_TILE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(16))
}

/// `[expert, start, count, 0]` records of the tile table (u32 words per tile).
pub(crate) const TILE_REC: usize = 4;

/// Tile shape of the generated GEMM: `BM` slots x `BN` outputs per workgroup, `TM x TN` outputs per thread.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TileCfg {
    pub(crate) bm: u32,
    pub(crate) bn: u32,
    pub(crate) tm: u32,
    pub(crate) tn: u32,
}

impl TileCfg {
    pub(crate) const BK: u32 = 64;

    pub(crate) fn wg(&self) -> u32 {
        (self.bm / self.tm) * (self.bn / self.tn)
    }

    /// The two MoE tile variants: small-`BM` (few slots per expert) and large-`BM` (long prompts). Variant 0 is
    /// overridable for tuning with `TLLM_WGPU_MOE_TILE=BMxBNxTMxTN`.
    pub(crate) fn variants() -> [Self; 2] {
        let mut v0 = Self { bm: 32, bn: 64, tm: 4, tn: 4 };
        if let Ok(v) = std::env::var("TLLM_WGPU_MOE_TILE") {
            let p: Vec<u32> = v.split('x').filter_map(|s| s.parse().ok()).collect();
            if let [bm, bn, tm, tn] = p[..] {
                v0 = Self { bm, bn, tm, tn };
            }
        }
        let v1 = Self { bm: 64, bn: 64, tm: 8, tn: 4 };
        v0.check();
        v1.check();
        [v0, v1]
    }

    fn check(&self) {
        let wg = self.wg();
        assert!(self.tm.is_multiple_of(4) && self.tn.is_multiple_of(4), "TM/TN must be multiples of 4");
        assert!(self.bm.is_multiple_of(self.tm) && self.bn.is_multiple_of(self.tn));
        assert!(wg.is_multiple_of(self.bm / 4) && wg.is_multiple_of(self.bn / 4), "workgroup must cover a tile row");
        assert!(wg <= 256);
    }

    /// Workgroup grid covering `n_out` outputs (`BN` per workgroup).
    pub(crate) fn out_tiles(&self, n_out: usize) -> u32 {
        (n_out as u32).div_ceil(self.bn)
    }
}

/// Tile of the dense prefill GEMM (`GEMM_BM` x `GEMM_BN` in `shaders.rs` must match).
pub(crate) fn dense_cfg() -> TileCfg {
    let c = TileCfg { bm: 64, bn: 64, tm: 8, tn: 4 };
    debug_assert!(c.bm == crate::shaders::GEMM_BM && c.bn == crate::shaders::GEMM_BN);
    c
}

/// Per-type dequant routine: WGSL helpers, the WGSL expression of one weight row's byte size, whether the expert
/// carries a trailing F32 scale, and the weights' block width in elements.
pub(crate) struct DqSpec {
    pub(crate) helpers: String,
    pub(crate) row_bytes: String,
    /// Body of `fn dq8(row_b, k0, lane) -> array<f32, 8>` (has `row_b`, `row_w`, `k0`, `lane`, and `var t`).
    pub(crate) body: String,
    pub(crate) expert_scale: bool,
    /// `n_in` must be a multiple of this (it is always also a multiple of `BK`).
    k_align: usize,
}

const BYTE_HELPERS: &str = r#"
fn load_u32_2b(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    if ((byte_off & 2u) == 0u) {
        return w_u32[w];
    }
    return (w_u32[w] >> 16u) | (w_u32[w + 1u] << 16u);
}

fn load_u32_1b(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let s = (byte_off & 3u) * 8u;
    if (s == 0u) {
        return w_u32[w];
    }
    return (w_u32[w] >> s) | (w_u32[w + 1u] << (32u - s));
}

fn load_u8(byte_off: u32) -> u32 {
    let w = w_u32[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn load_f16_2b(byte_off: u32) -> f32 {
    let w = w_u32[byte_off >> 2u];
    let bits = select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(bits).x;
}

fn sext_i8(b: u32) -> f32 {
    return f32(bitcast<i32>((b & 0xffu) << 24u) >> 24u);
}

fn sc_byte(k: u32, s0: u32, s1: u32, s2: u32) -> u32 {
    let w = select(select(s2, s1, k < 8u), s0, k < 4u);
    return (w >> ((k & 3u) * 8u)) & 0xffu;
}
"#;

/// Text between the dequant markers of a dense GEMM template, with `sb[bdst + N] =` rewritten to `t[N] =`.
fn grab_dequant(src: &str) -> String {
    let start = "        if (og < params.n_out) {\n";
    let end = "        } else {\n            sb[bdst] = 0.0;";
    let a = src.find(start).expect("GEMM dequant start") + start.len();
    let b = src[a..].find(end).expect("GEMM dequant end") + a;
    to_t(&src[a..b])
}

fn to_t(s: &str) -> String {
    let mut s = s.to_string();
    for n in (1..8).rev() {
        s = s.replace(&format!("sb[bdst + {n}u] ="), &format!("t[{n}] ="));
    }
    s.replace("sb[bdst] =", "t[0] =")
}

/// 4 / 8 lane nibble decode shared by the 32-weight legacy blocks: `n0`, `n1` = the 8 nibbles of this lane
/// (low nibbles for lanes 0/1, high nibbles for lanes 2/3) as 4 bytes each.
const NIB32: &str = r#"
    let hq = (lane & 1u) * 8u;
    let sh = (lane >> 1u) * 4u;
"#;

fn pairs(f: &str) -> String {
    // t[i] = f(byte i of n0/n1)
    let mut s = String::new();
    for (i, v) in ["n0", "n1"].iter().enumerate() {
        for j in 0..4 {
            let b = if j == 0 { format!("({v} & 0xffu)") } else { format!("(({v} >> {}u) & 0xffu)", j * 8) };
            s.push_str(&format!(
                "    t[{}] = {};\n",
                i * 4 + j,
                f.replace("@B@", &b).replace("@I@", &format!("{}", i * 4 + j))
            ));
        }
    }
    s
}

/// Dequant routine of `ty` (`None`: no tiled kernel, keep the 4-token path).
pub(crate) fn dq_spec(ty: GgmlType) -> Option<DqSpec> {
    use crate::kquant_shaders::{gemm_dequant, QKind, NVFP4_HELPERS};
    use crate::shaders as sh;
    let mk = |row_bytes: &str, body: String, k_align: usize, helpers: &str| DqSpec {
        helpers: format!("{BYTE_HELPERS}{helpers}"),
        row_bytes: row_bytes.to_string(),
        body,
        expert_scale: false,
        k_align,
    };
    Some(match ty {
        GgmlType::Q4K => mk("(params.n_in >> 8u) * 144u", grab_dequant(sh::GEMM_Q4_K_WGSL), 256, ""),
        GgmlType::Q5K => mk("(params.n_in >> 8u) * 176u", grab_dequant(sh::GEMM_Q5_K_WGSL), 256, ""),
        GgmlType::Q6K => mk("(params.n_in >> 8u) * 210u", grab_dequant(sh::GEMM_Q6_K_WGSL), 256, ""),
        GgmlType::Q8_0 => mk("(params.n_in >> 5u) * 34u", grab_dequant(sh::GEMM_Q8_0_WGSL), 64, ""),
        GgmlType::Q2K => mk("(params.n_in >> 8u) * 84u", to_t(gemm_dequant(QKind::Q2K).1), 256, ""),
        GgmlType::Q3K => mk("(params.n_in >> 8u) * 110u", to_t(gemm_dequant(QKind::Q3K).1), 256, ""),
        GgmlType::NVFP4 => {
            let mut s = mk("(params.n_in >> 6u) * 36u", to_t(gemm_dequant(QKind::NVFP4).1), 64, NVFP4_HELPERS);
            s.expert_scale = true;
            s
        }
        GgmlType::F16 => mk(
            "params.n_in * 2u",
            r#"    let wb = row_w + (k0 >> 1u) + lane * 4u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let p = unpack2x16float(w_u32[wb + i]);
        t[i * 2u] = p.x;
        t[i * 2u + 1u] = p.y;
    }
"#
            .into(),
            64,
            "",
        ),
        GgmlType::BF16 => mk(
            "params.n_in * 2u",
            r#"    let wb = row_w + (k0 >> 1u) + lane * 4u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let u = w_u32[wb + i];
        t[i * 2u] = bitcast<f32>((u & 0xffffu) << 16u);
        t[i * 2u + 1u] = bitcast<f32>(u & 0xffff0000u);
    }
"#
            .into(),
            64,
            "",
        ),
        GgmlType::F32 => mk(
            "params.n_in * 4u",
            r#"    let wb = row_w + k0 + lane * 8u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        t[i] = bitcast<f32>(w_u32[wb + i]);
    }
"#
            .into(),
            64,
            "",
        ),
        GgmlType::Q4_0 | GgmlType::IQ4NL => {
            let nl = ty == GgmlType::IQ4NL;
            let conv = if nl { "kv_iq4nl[@B@]" } else { "(f32(@B@) - 8.0)" };
            let body = format!(
                "    let b = row_b + (k0 >> 5u) * 18u;\n    let d = load_f16_2b(b);\n{NIB32}    let n0 = (load_u32_2b(b + 2u + hq) >> sh) & 0x0f0f0f0fu;\n    let n1 = (load_u32_2b(b + 6u + hq) >> sh) & 0x0f0f0f0fu;\n{}    for (var i: u32 = 0u; i < 8u; i = i + 1u) {{ t[i] = t[i] * d; }}\n",
                pairs(conv)
            );
            mk("(params.n_in >> 5u) * 18u", body, 64, KV_IQ4NL)
        }
        GgmlType::Q4_1 => {
            let body = format!(
                "    let b = row_b + (k0 >> 5u) * 20u;\n    let d = load_f16_2b(b);\n    let m = load_f16_2b(b + 2u);\n{NIB32}    let n0 = (load_u32_2b(b + 4u + hq) >> sh) & 0x0f0f0f0fu;\n    let n1 = (load_u32_2b(b + 8u + hq) >> sh) & 0x0f0f0f0fu;\n{}",
                pairs("f32(@B@) * d + m")
            );
            mk("(params.n_in >> 5u) * 20u", body, 64, "")
        }
        GgmlType::Q5_0 => {
            let body = format!(
                "    let b = row_b + (k0 >> 5u) * 22u;\n    let d = load_f16_2b(b);\n    let qh = load_u32_2b(b + 2u) >> (lane * 8u);\n{NIB32}    var n0 = (load_u32_2b(b + 6u + hq) >> sh) & 0x0f0f0f0fu;\n    var n1 = (load_u32_2b(b + 10u + hq) >> sh) & 0x0f0f0f0fu;\n    n0 = n0 | ((((qh & 0x0fu) * 0x00204081u) & 0x01010101u) << 4u);\n    n1 = n1 | (((((qh >> 4u) & 0x0fu) * 0x00204081u) & 0x01010101u) << 4u);\n{}",
                pairs("(f32(@B@) - 16.0) * d")
            );
            mk("(params.n_in >> 5u) * 22u", body, 64, "")
        }
        GgmlType::Q5_1 => {
            let body = format!(
                "    let b = row_b + (k0 >> 5u) * 24u;\n    let d = load_f16_2b(b);\n    let m = load_f16_2b(b + 2u);\n    let qh = load_u32_2b(b + 4u) >> (lane * 8u);\n{NIB32}    var n0 = (load_u32_2b(b + 8u + hq) >> sh) & 0x0f0f0f0fu;\n    var n1 = (load_u32_2b(b + 12u + hq) >> sh) & 0x0f0f0f0fu;\n    n0 = n0 | ((((qh & 0x0fu) * 0x00204081u) & 0x01010101u) << 4u);\n    n1 = n1 | (((((qh >> 4u) & 0x0fu) * 0x00204081u) & 0x01010101u) << 4u);\n{}",
                pairs("f32(@B@) * d + m")
            );
            mk("(params.n_in >> 5u) * 24u", body, 64, "")
        }
        GgmlType::MXFP4 => {
            let body = format!(
                "    let b = row_b + (k0 >> 5u) * 17u;\n    let e = load_u8(b);\n    let d = select(bitcast<f32>(e << 23u), 0.0, e == 0u);\n{NIB32}    let n0 = (load_u32_1b(b + 1u + hq) >> sh) & 0x0f0f0f0fu;\n    let n1 = (load_u32_1b(b + 5u + hq) >> sh) & 0x0f0f0f0fu;\n{}    for (var i: u32 = 0u; i < 8u; i = i + 1u) {{ t[i] = t[i] * d; }}\n",
                pairs("kv_fp4[@B@]")
            );
            mk("(params.n_in >> 5u) * 17u", body, 64, KV_FP4)
        }
        GgmlType::IQ4XS => {
            let body = r#"    let b = row_b + (k0 >> 8u) * 136u;
    let ib = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b);
    let sh_ = load_u32_2b(b) >> 16u;
    let sl = load_u8(b + 4u + (ib >> 1u));
    let ls = ((sl >> ((ib & 1u) * 4u)) & 0x0fu) | (((sh_ >> (2u * ib)) & 3u) << 4u);
    let dl = d * (f32(ls) - 32.0);
    let hq = (lane & 1u) * 8u;
    let sh = (lane >> 1u) * 4u;
    let qo = b + 8u + ib * 16u + hq;
    let n0 = (load_u32_1b(qo) >> sh) & 0x0f0f0f0fu;
    let n1 = (load_u32_1b(qo + 4u) >> sh) & 0x0f0f0f0fu;
"#
            .to_string()
                + &pairs("kv_iq4nl[@B@]")
                + "    for (var i: u32 = 0u; i < 8u; i = i + 1u) { t[i] = t[i] * dl; }\n";
            mk("(params.n_in >> 8u) * 136u", body, 256, KV_IQ4NL)
        }
        GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3XXS | GgmlType::IQ3S => {
            use tllm_core::iq_grids as g;
            let mut tab = String::from(IQ_GRID_HELPERS);
            let (row, body, table) = match ty {
                GgmlType::IQ2XXS => ("66u", IQ2XXS_DQ, ("iq2xxs_grid", &g::IQ2XXS_GRID[..])),
                GgmlType::IQ2XS => ("74u", IQ2XS_DQ, ("iq2xs_grid", &g::IQ2XS_GRID[..])),
                GgmlType::IQ2S => ("82u", IQ2S_DQ, ("iq2s_grid", &g::IQ2S_GRID[..])),
                GgmlType::IQ3XXS => ("98u", IQ3XXS_DQ, ("iq3xxs_grid", &g::IQ3XXS_GRID[..])),
                _ => ("110u", IQ3S_DQ, ("iq3s_grid", &g::IQ3S_GRID[..])),
            };
            crate::shaders::wgsl_u32_table(&mut tab, table.0, table.1);
            if matches!(ty, GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ3XXS) {
                crate::shaders::wgsl_u32_table(&mut tab, "ksigns_iq2xs", &g::KSIGNS_IQ2XS);
                tab.push_str(
                    "fn ksign(i: u32) -> u32 {\n    return (ksigns_iq2xs[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;\n}\n",
                );
            }
            mk(&format!("(params.n_in >> 8u) * {row}"), body.to_string(), 256, &tab)
        }
        _ => return None,
    })
}

/// `unpack_g4` of the i-quant kernels: 4 grid bytes with 4 sign bits starting at `sh`.
const IQ_GRID_HELPERS: &str = r#"
fn unpack_g4(g: u32, signs: u32, sh: u32) -> vec4<f32> {
    let s0 = select(1.0, -1.0, ((signs >> sh) & 1u) != 0u);
    let s1 = select(1.0, -1.0, ((signs >> (sh + 1u)) & 1u) != 0u);
    let s2 = select(1.0, -1.0, ((signs >> (sh + 2u)) & 1u) != 0u);
    let s3 = select(1.0, -1.0, ((signs >> (sh + 3u)) & 1u) != 0u);
    return vec4<f32>(
        f32(g & 0xffu) * s0,
        f32((g >> 8u) & 0xffu) * s1,
        f32((g >> 16u) & 0xffu) * s2,
        f32(g >> 24u) * s3,
    );
}
"#;

const IQ2XXS_DQ: &str = concat!(
    r#"    let b = row_b + (k0 >> 8u) * 66u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b);
    let off = b + 2u + it * 8u;
    let qw = load_u32_2b(off);
    let aux = load_u32_2b(off + 4u);
    let dl = d * (0.5 + f32(aux >> 28u)) * 0.25;
    let gi = ((qw >> (8u * lane)) & 0xffu) * 2u;
    let sg = ksign((aux >> (7u * lane)) & 127u);
    let ga = iq2xxs_grid[gi];
    let gb = iq2xxs_grid[gi + 1u];
"#,
    r#"    let va = unpack_g4(ga, sg, 0u) * dl;
    let vb = unpack_g4(gb, sg, 4u) * dl;
    t[0] = va.x; t[1] = va.y; t[2] = va.z; t[3] = va.w;
    t[4] = vb.x; t[5] = vb.y; t[6] = vb.z; t[7] = vb.w;
"#
);

const IQ2XS_DQ: &str = concat!(
    r#"    let b = row_b + (k0 >> 8u) * 74u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b);
    let off = b + 2u + it * 8u;
    let qw = select(load_u32_2b(off), load_u32_2b(off + 4u), lane >= 2u);
    let q = (qw >> (16u * (lane & 1u))) & 0xffffu;
    let sc = load_u8(b + 66u + it);
    let dl = d * (0.5 + f32(select(sc & 15u, sc >> 4u, lane >= 2u))) * 0.25;
    let gi = (q & 511u) * 2u;
    let sg = ksign(q >> 9u);
    let ga = iq2xs_grid[gi];
    let gb = iq2xs_grid[gi + 1u];
"#,
    r#"    let va = unpack_g4(ga, sg, 0u) * dl;
    let vb = unpack_g4(gb, sg, 4u) * dl;
    t[0] = va.x; t[1] = va.y; t[2] = va.z; t[3] = va.w;
    t[4] = vb.x; t[5] = vb.y; t[6] = vb.z; t[7] = vb.w;
"#
);

const IQ2S_DQ: &str = concat!(
    r#"    let b = row_b + (k0 >> 8u) * 82u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b);
    let qsw = load_u32_2b(b + 2u + it * 4u);
    let sgw = load_u32_2b(b + 34u + it * 4u);
    let qh = load_u8(b + 66u + it);
    let sc = load_u8(b + 74u + it);
    let dl = d * (0.5 + f32(select(sc & 15u, sc >> 4u, lane >= 2u))) * 0.25;
    let gi = (((qsw >> (8u * lane)) & 0xffu) | ((qh << (8u - 2u * lane)) & 0x300u)) * 2u;
    let sg = (sgw >> (8u * lane)) & 0xffu;
    let ga = iq2s_grid[gi];
    let gb = iq2s_grid[gi + 1u];
"#,
    r#"    let va = unpack_g4(ga, sg, 0u) * dl;
    let vb = unpack_g4(gb, sg, 4u) * dl;
    t[0] = va.x; t[1] = va.y; t[2] = va.z; t[3] = va.w;
    t[4] = vb.x; t[5] = vb.y; t[6] = vb.z; t[7] = vb.w;
"#
);

const IQ3XXS_DQ: &str = concat!(
    r#"    let b = row_b + (k0 >> 8u) * 98u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b);
    let off = b + 2u + it * 8u;
    let qw = select(load_u32_2b(off), load_u32_2b(off + 4u), lane >= 2u);
    let sh = 16u * (lane & 1u);
    let aux = load_u32_2b(b + 66u + it * 4u);
    let dl = d * (0.5 + f32(aux >> 28u)) * 0.5;
    let sg = ksign((aux >> (7u * lane)) & 127u);
    let ga = iq3xxs_grid[(qw >> sh) & 0xffu];
    let gb = iq3xxs_grid[(qw >> (sh + 8u)) & 0xffu];
"#,
    r#"    let va = unpack_g4(ga, sg, 0u) * dl;
    let vb = unpack_g4(gb, sg, 4u) * dl;
    t[0] = va.x; t[1] = va.y; t[2] = va.z; t[3] = va.w;
    t[4] = vb.x; t[5] = vb.y; t[6] = vb.z; t[7] = vb.w;
"#
);

const IQ3S_DQ: &str = concat!(
    r#"    let b = row_b + (k0 >> 8u) * 110u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b);
    let sc_b = load_u8(b + 106u + (it >> 1u));
    let sc = select(sc_b & 0x0fu, sc_b >> 4u, (it & 1u) != 0u);
    let dl = d * f32(1u + 2u * sc);
    let qh = load_u8(b + 66u + it);
    let qs0 = load_u8(b + 2u + it * 8u + 2u * lane);
    let qs1 = load_u8(b + 2u + it * 8u + 2u * lane + 1u);
    let sg = load_u8(b + 74u + it * 4u + lane);
    let ga = iq3s_grid[qs0 | ((qh << (8u - 2u * lane)) & 256u)];
    let gb = iq3s_grid[qs1 | ((qh << (7u - 2u * lane)) & 256u)];
"#,
    r#"    let va = unpack_g4(ga, sg, 0u) * dl;
    let vb = unpack_g4(gb, sg, 4u) * dl;
    t[0] = va.x; t[1] = va.y; t[2] = va.z; t[3] = va.w;
    t[4] = vb.x; t[5] = vb.y; t[6] = vb.z; t[7] = vb.w;
"#
);

const KV_IQ4NL: &str = r#"
const kv_iq4nl = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
"#;
const KV_FP4: &str = r#"
const kv_fp4 = array<f32, 16>(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0);
"#;

/// True when [`moe_tile_gemm_wgsl`] has a kernel for `ty` at this input width.
pub(crate) fn has_tiled_moe(ty: GgmlType, n_in: usize) -> bool {
    dq_spec(ty).is_some_and(|s| n_in.is_multiple_of(s.k_align.max(TileCfg::BK as usize)))
}

pub(crate) const MOE_HEADER: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_groups: u32,
    out_tile_x: u32,
    exp_stride_bytes: u32,
    _p1: u32,
    x_div: u32,
    sorted_off: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
"#;

pub(crate) const MOE_SETUP: &str = r#"    let tile = wg.z * 4u;
    let exp_id = jobs[tile];
    let start = jobs[tile + 1u];
    let cnt = jobs[tile + 2u];
    let exp_base = exp_id * params.exp_stride_bytes;"#;

pub(crate) const DENSE_HEADER: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
"#;

pub(crate) const DENSE_SETUP: &str = r#"    let start = wg.z * @BM@u;
    if (start >= params.n_rows) {
        return;
    }
    let cnt = min(@BM@u, params.n_rows - start);
    let exp_base = 0u;"#;

const TILE_TEMPLATE: &str = r#"
@HEADER@
var<workgroup> sa: array<vec4<f32>, @SA_LEN@>;
var<workgroup> sb: array<vec4<f32>, @SB_LEN@>;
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
) {
    let o0 = (wg.y * params.out_tile_x + wg.x) * @BN@u;
    if (o0 >= params.n_out) {
        return;
    }
@SETUP@
    let tid = lid.x;
    let xs4 = params.n_in >> 2u;
    let row_bytes = @ROW_BYTES@;

    // A (activation) loader: one thread owns 4 slot rows (`m4`) x one k-quad.
    let a_m4 = tid % @BM4@u;
@A_OFFS@
    // B (weight) loader: one thread owns 4 output rows (`n4`) x one 8-wide k-group.
    let b_n4 = tid % @BN4@u;
    var b_row: array<u32, 4>;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        let og = o0 + b_n4 * 4u + r;
        b_row[r] = 0xffffffffu;
        if (og < params.n_out) {
            b_row[r] = exp_base + og * row_bytes;
        }
    }

    let tx = tid % @TXN@u;
    let ty = tid / @TXN@u;
@ACC_DECL@
    var sink = 0u;
@A_DECL@
@A_LOAD_0@
    for (var kb: u32 = 0u; kb < params.n_in; kb = kb + 64u) {
@A_STORE@
        for (var p: u32 = 0u; p < @B_ITERS@u; p = p + 1u) {
            let kl = tid / @BN4@u + p * (@WG@u / @BN4@u);
            if (kl < 8u) {
            let k0 = kb + (kl >> 2u) * 32u;
            let lane = kl & 3u;
            var tt: array<array<f32, 8>, 4>;
            for (var r: u32 = 0u; r < 4u; r = r + 1u) {
                if (b_row[r] != 0xffffffffu) {
                    tt[r] = dq8(b_row[r], k0, lane);
                } else {
                    tt[r] = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                }
            }
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                sb[(kl * 8u + i) * @BN4@u + b_n4] = vec4<f32>(tt[0][i], tt[1][i], tt[2][i], tt[3][i]);
            }
            }
        }
        workgroupBarrier();
        let kn = kb + 64u;
        if (kn < params.n_in) {
@A_LOAD_N@
            for (var r: u32 = 0u; r < 4u; r = r + 1u) {
                if (b_row[r] != 0xffffffffu) {
                    sink = sink ^ w_u32[(b_row[r] + (kn * row_bytes) / params.n_in) >> 2u];
                }
            }
        }
        for (var k: u32 = 0u; k < 64u; k = k + 1u) {
@COMPUTE@
        }
        workgroupBarrier();
    }
    if (sink == 0x9e3779b9u && tid == 0x7fffffffu) {
        out[0] = 0.0;
    }

@EPILOGUE@
}
"#;

/// WGSL of the tiled expert GEMM for `ty` (see the module docs), or `None` when `ty` has no dequant routine.
pub(crate) fn moe_tile_gemm_wgsl(ty: GgmlType, cfg: TileCfg) -> Option<String> {
    gen_tile_gemm(ty, cfg, false)
}

/// WGSL of the dense (`out[row][o] = x[row] . w[o]`, no expert routing) tiled prefill GEMM for `ty`: the same
/// kernel as [`moe_tile_gemm_wgsl`] with identity row routing and one weight matrix. Bindings
/// `(params, x, w, out)`, params `{n_in, n_out, n_rows, out_tile_x}` (+ `w_off`), grid `(out tiles, 1, row tiles)`.
pub(crate) fn dense_tile_gemm_wgsl(ty: GgmlType, cfg: TileCfg) -> Option<String> {
    gen_tile_gemm(ty, cfg, true)
}

fn gen_tile_gemm(ty: GgmlType, cfg: TileCfg, dense: bool) -> Option<String> {
    cfg.check();
    let spec = dq_spec(ty)?;
    let (bm, bn, tm, tn, bk) = (cfg.bm, cfg.bn, cfg.tm, cfg.tn, TileCfg::BK);
    let wg = cfg.wg();
    let (tm4, tn4) = (tm / 4, tn / 4);
    let mut acc_decl = String::new();
    for r in 0..tm {
        for j in 0..tn4 {
            acc_decl.push_str(&format!("    var c{r}_{j} = vec4<f32>(0.0);\n"));
        }
    }
    let mut compute = String::new();
    for i in 0..tm4 {
        compute.push_str(&format!("            let a{i} = sa[k * {}u + ty * {tm4}u + {i}u];\n", bm / 4));
    }
    for j in 0..tn4 {
        compute.push_str(&format!("            let b{j} = sb[k * {}u + tx * {tn4}u + {j}u];\n", bn / 4));
    }
    for i in 0..tm4 {
        for (ii, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            for j in 0..tn4 {
                let r = i * 4 + ii as u32;
                compute.push_str(&format!("            c{r}_{j} = fma(vec4<f32>(a{i}.{comp}), b{j}, c{r}_{j});\n"));
            }
        }
    }
    let mut epi = String::new();
    if spec.expert_scale && !dense {
        epi.push_str("    let esc = bitcast<f32>(w_u32[(exp_base + params.exp_stride_bytes - 4u) >> 2u]);\n");
    } else {
        epi.push_str("    let esc = 1.0;\n");
    }
    epi.push_str(&format!("    let on = o0 + tx * {tn}u;\n"));
    for r in 0..tm {
        epi.push_str(&format!(
            "    if (ty * {tm}u + {r}u < cnt) {{\n        let ob = ({}) * params.n_out + on;\n",
            if dense {
                format!("start + ty * {tm}u + {r}u")
            } else {
                format!("jobs[params.sorted_off + start + ty * {tm}u + {r}u]")
            }
        ));
        for j in 0..tn4 {
            for (c, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                let n = j * 4 + c as u32;
                epi.push_str(&format!(
                    "        if (on + {n}u < params.n_out) {{ out[ob + {n}u] = c{r}_{j}.{comp} * esc; }}\n"
                ));
            }
        }
        epi.push_str("    }\n");
    }
    let dbg = std::env::var("TLLM_WGPU_TILE_DEBUG").unwrap_or_default();
    let src_fix = |t: String| -> String {
        let t = if dbg.contains("nodq") {
            t.replace(
                "tt[r] = dq8(b_row[r], k0, lane);",
                "tt[r] = array<f32, 8>(1.0, 0.5, 0.25, 1.0, 1.0, 0.5, 0.25, 1.0);",
            )
        } else {
            t
        };
        if dbg.contains("noa") {
            t.replace("v[c] = x4[a_off[c] + (kb >> 2u) + kq];", "v[c] = vec4<f32>(1.0, 0.5, 0.25, 1.0);")
        } else {
            t
        }
    };
    let a_items = bm / 4 * (bk / 4);
    let _ = a_items;
    let a_iters = (bk / 4).div_ceil(wg / (bm / 4));
    let b_iters = (bk / 8).div_ceil(wg / (bn / 4));
    let mut a_offs = String::new();
    for c in 0..4 {
        a_offs.push_str(&format!(
            "    var a_off{c} = 0xffffffffu;\n    if (a_m4 * 4u + {c}u < cnt) {{\n        a_off{c} = ({}) * xs4;\n    }}\n",
            if dense {
                format!("start + a_m4 * 4u + {c}u")
            } else {
                format!("jobs[params.sorted_off + start + a_m4 * 4u + {c}u] / params.x_div")
            }
        ));
    }
    let (mut a_decl, mut a_load0, mut a_loadn, mut a_store) =
        (String::new(), String::new(), String::new(), String::new());
    for p in 0..a_iters {
        a_decl.push_str(&format!("    let a_kq{p} = tid / {}u + {}u;\n", bm / 4, p * (wg / (bm / 4))));
        for c in 0..4 {
            a_decl.push_str(&format!("    var va{p}_{c} = vec4<f32>(0.0);\n"));
            for (dst, kb) in [(&mut a_load0, "0u"), (&mut a_loadn, "kn")] {
                dst.push_str(&format!(
                    "    if (a_off{c} != 0xffffffffu && a_kq{p} < 16u) {{ va{p}_{c} = x4[a_off{c} + ({kb} >> 2u) + a_kq{p}]; }}\n"
                ));
            }
        }
        for (i, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            a_store.push_str(&format!(
                "        if (a_kq{p} < 16u) {{ sa[(a_kq{p} * 4u + {i}u) * {}u + a_m4] = vec4<f32>(va{p}_0.{comp}, va{p}_1.{comp}, va{p}_2.{comp}, va{p}_3.{comp}); }}\n",
                bm / 4
            ));
        }
    }
    let (header, setup) = if dense {
        (DENSE_HEADER.to_string(), DENSE_SETUP.replace("@BM@", &bm.to_string()))
    } else {
        (MOE_HEADER.to_string(), MOE_SETUP.to_string())
    };
    let src = TILE_TEMPLATE
        .replace("@HEADER@", &header)
        .replace("@SETUP@", &setup)
        .replace("@A_OFFS@", &a_offs)
        .replace("@A_DECL@", &a_decl)
        .replace("@A_LOAD_0@", &a_load0)
        .replace("@A_LOAD_N@", &a_loadn)
        .replace("@A_STORE@", &a_store)
        .replace("@SA_LEN@", &(bk * bm / 4).to_string())
        .replace("@SB_LEN@", &(bk * bn / 4).to_string())
        .replace("@HELPERS@", &spec.helpers)
        .replace("@BODY@", &spec.body)
        .replace("@WG@", &wg.to_string())
        .replace("@BN4@", &(bn / 4).to_string())
        .replace("@BM4@", &(bm / 4).to_string())
        .replace("@BN@", &bn.to_string())
        .replace("@ROW_BYTES@", &spec.row_bytes)
        .replace("@TXN@", &(bn / tn).to_string())
        .replace("@ACC_DECL@", &acc_decl)
        .replace("@B_ITERS@", &b_iters.to_string())
        .replace("@COMPUTE@", &compute)
        .replace("@EPILOGUE@", &epi);
    // IQ grids live in workgroup memory (`wgsl_u32_table`) and need their fill call at the top of `main`.
    Some(crate::shaders::inject_table_init(src_fix(src)))
}

/// Sorts routed `(token, expert)` slots by expert and emits the tile table + indirect dispatch records. One
/// workgroup of 256. `route` is `[n_slots * 2]` (`expert, weight bits`). `jobs` receives, from word 0, up to
/// `max_tiles` records `[expert, start, count, 0]` and, from word `max_tiles * 4`, the slot ids in expert-sorted
/// order. `args` gets `[gx_gu, gy_gu, n_tiles, 0, gx_dn, gy_dn, n_tiles, 0]`.
pub const MOE_TILE_JOBS_WGSL: &str = r#"
struct Params {
    n_slots: u32,
    n_exp: u32,
    bm: u32,
    max_tiles: u32,
    gx_gu: u32,
    gy_gu: u32,
    gx_dn: u32,
    gy_dn: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<storage, read_write> jobs: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: array<u32>;

var<workgroup> cnt: array<atomic<u32>, 1024>;
var<workgroup> fill: array<atomic<u32>, 1024>;
var<workgroup> st: array<u32, 1024>;
var<workgroup> toff: array<u32, 1024>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_exp = min(p.n_exp, 1024u);
    for (var e: u32 = tid; e < n_exp; e = e + 256u) {
        atomicStore(&cnt[e], 0u);
        atomicStore(&fill[e], 0u);
    }
    workgroupBarrier();
    for (var s: u32 = tid; s < p.n_slots; s = s + 256u) {
        atomicAdd(&cnt[min(route[s * 2u], 1023u)], 1u);
    }
    workgroupBarrier();
    if (tid == 0u) {
        var pos: u32 = 0u;
        var tiles: u32 = 0u;
        for (var e: u32 = 0u; e < n_exp; e = e + 1u) {
            let c = atomicLoad(&cnt[e]);
            st[e] = pos;
            toff[e] = tiles;
            pos = pos + c;
            tiles = tiles + (c + p.bm - 1u) / p.bm;
        }
        args[0] = p.gx_gu;
        args[1] = p.gy_gu;
        args[2] = tiles;
        args[3] = 0u;
        args[4] = p.gx_dn;
        args[5] = p.gy_dn;
        args[6] = tiles;
        args[7] = 0u;
    }
    workgroupBarrier();
    let sorted_off = p.max_tiles * 4u;
    for (var s: u32 = tid; s < p.n_slots; s = s + 256u) {
        let e = min(route[s * 2u], 1023u);
        let q = atomicAdd(&fill[e], 1u);
        jobs[sorted_off + st[e] + q] = s;
    }
    for (var e: u32 = tid; e < n_exp; e = e + 256u) {
        let c = atomicLoad(&cnt[e]);
        let nt = (c + p.bm - 1u) / p.bm;
        for (var t: u32 = 0u; t < nt; t = t + 1u) {
            let r = (toff[e] + t) * 4u;
            jobs[r] = e;
            jobs[r + 1u] = st[e] + t * p.bm;
            jobs[r + 2u] = min(p.bm, c - t * p.bm);
            jobs[r + 3u] = 0u;
        }
    }
}
"#;

use crate::backend::GpuExpertBank;
use crate::gpu_decode::Rec;
use crate::moe_shaders::{MoePipelines, MulMatIdParams, MOE_JOB_STRIDE};
use anyhow::{Context, Result};

/// True when a batch of `m` tokens (`n_slots` routed slots over `n_exp` experts) can take the tiled expert GEMM
/// for all of `banks`: every bank type has a kernel, the batch is big enough to fill tiles, and the job table
/// fits in the `n_slots * MOE_JOB_STRIDE` words the callers' job buffers always have.
pub(crate) fn tiled_usable(
    moe: &MoePipelines,
    banks: &[&GpuExpertBank],
    m: usize,
    n_slots: usize,
    n_exp: usize,
) -> bool {
    m >= tile_min_tokens()
        && n_exp <= 1024
        && banks.iter().all(|b| moe.tiled_pipeline(b.ty, b.n_in, 0).is_some())
        && tile_jobs_words(n_slots, n_exp, moe.tile_bm(moe.tile_variant(n_slots, n_exp))) <= n_slots * MOE_JOB_STRIDE
}

/// The dispatch surface the tiled expert GEMM needs; implemented by the shared graph recorder ([`Rec`]) and the
/// Qwen4 recorder ([`crate::gpu_qwen4_rec::Q4Rec`]) so both record the same tile table and GEMM dispatches.
pub(crate) trait TileRec {
    fn tile_max_wg(&self) -> u32;
    fn tile_dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: &[&dyn crate::wview::AsWeight],
        param: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn tile_dispatch_indirect(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: &[&dyn crate::wview::AsWeight],
        param: &[u8],
        args: &wgpu::Buffer,
        offset: u64,
    ) -> Result<()>;

    /// Sort the routed slots by expert and write the tile table into `jobs` and the indirect records (byte 0:
    /// gate/up bank `gu`, byte 16: down bank `dn`) into `args`.
    #[allow(clippy::too_many_arguments)]
    fn tile_jobs(
        &mut self,
        moe: &MoePipelines,
        route: &wgpu::Buffer,
        jobs: &wgpu::Buffer,
        args: &wgpu::Buffer,
        gu: &GpuExpertBank,
        dn: &GpuExpertBank,
        n_slots: usize,
        n_exp: usize,
    ) -> Result<()> {
        let v = moe.tile_variant(n_slots, n_exp);
        let (gx_gu, gy_gu) = moe.tile_groups(gu.n_out, self.tile_max_wg(), v);
        let (gx_dn, gy_dn) = moe.tile_groups(dn.n_out, self.tile_max_wg(), v);
        let bm = moe.tile_bm(v);
        let mt = max_tiles(n_slots, n_exp, bm) as u32;
        let prm = [n_slots as u32, n_exp as u32, bm, mt, gx_gu, gy_gu, gx_dn, gy_dn];
        self.tile_dispatch(
            &moe.tile_jobs,
            &moe.layout_tile_jobs,
            &[route, jobs, args],
            bytemuck::bytes_of(&prm),
            (1, 1, 1),
        )
    }

    /// Tiled `mul_mat_id` of `bank` over the table made by [`Self::tile_jobs`]; the tile count comes from `args`
    /// at byte `indirect`. `x_div` maps a slot to its activation row (`top_k` for gate/up, 1 for down).
    #[allow(clippy::too_many_arguments)]
    fn tiled_mul_mat_id(
        &mut self,
        moe: &MoePipelines,
        layout: &wgpu::BindGroupLayout,
        bank: &GpuExpertBank,
        x: &wgpu::Buffer,
        jobs: &wgpu::Buffer,
        out: &wgpu::Buffer,
        args: &wgpu::Buffer,
        x_div: usize,
        n_slots: usize,
        n_exp: usize,
        indirect: u64,
    ) -> Result<()> {
        let v = moe.tile_variant(n_slots, n_exp);
        let pipe = moe.tiled_pipeline(bank.ty, bank.n_in, v).context("no tiled mul_mat_id pipeline")?;
        let (gx, _) = moe.tile_groups(bank.n_out, self.tile_max_wg(), v);
        let prm = MulMatIdParams {
            n_in: bank.n_in as u32,
            n_out: bank.n_out as u32,
            n_groups: 0,
            out_tile_x: gx,
            exp_stride_bytes: bank.exp_stride_bytes as u32,
            w_off: bank.chunks[0].w_off(),
            _p2: x_div as u32,
            _p3: (max_tiles(n_slots, n_exp, moe.tile_bm(v)) * TILE_REC) as u32,
        };
        self.tile_dispatch_indirect(
            pipe,
            layout,
            &[x, &bank.chunks[0], jobs, out],
            bytemuck::bytes_of(&prm),
            args,
            indirect,
        )
    }
}

macro_rules! impl_tile_rec {
    ($t:ty) => {
        impl TileRec for $t {
            fn tile_max_wg(&self) -> u32 {
                self.max_wg
            }
            fn tile_dispatch(
                &mut self,
                pipeline: &wgpu::ComputePipeline,
                layout: &wgpu::BindGroupLayout,
                bufs: &[&dyn crate::wview::AsWeight],
                param: &[u8],
                groups: (u32, u32, u32),
            ) -> Result<()> {
                self.dispatch(pipeline, layout, bufs, param, groups)
            }
            fn tile_dispatch_indirect(
                &mut self,
                pipeline: &wgpu::ComputePipeline,
                layout: &wgpu::BindGroupLayout,
                bufs: &[&dyn crate::wview::AsWeight],
                param: &[u8],
                args: &wgpu::Buffer,
                offset: u64,
            ) -> Result<()> {
                self.dispatch_indirect(pipeline, layout, bufs, param, args, offset)
            }
        }
    };
}
impl_tile_rec!(Rec<'_>);
impl_tile_rec!(crate::gpu_qwen4_rec::Q4Rec<'_>);

/// Upper bound on the tile count for `n_slots` slots over `n_exp` experts.
pub(crate) fn max_tiles(n_slots: usize, n_exp: usize, bm: u32) -> usize {
    n_slots / bm as usize + n_exp
}

/// `u32` words the `jobs` buffer needs for [`MOE_TILE_JOBS_WGSL`].
pub(crate) fn tile_jobs_words(n_slots: usize, n_exp: usize, bm: u32) -> usize {
    max_tiles(n_slots, n_exp, bm) * TILE_REC + n_slots
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bench;
