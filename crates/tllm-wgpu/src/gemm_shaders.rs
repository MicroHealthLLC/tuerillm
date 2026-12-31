//! Tiled prefill GEMMs (`BM=64, BN=32, BK=32`, 128 threads, 4x4 register tile) for every quant type that has
//! no hand-written GEMM: the `Q4_0` / `Q4_1` / `Q5_0` / `Q5_1` / `IQ4_NL` / `MXFP4` 32-weight types, `Q2_0`,
//! `Q1_0`, `Q8_K`, `TQ1_0`, `TQ2_0`, `FP8` and all i-quants.
//!
//! The kernel is the [`crate::shaders::GEMM_Q8_0_WGSL`] tiling / shared-memory layout / epilogue verbatim; only
//! the weight stage differs. Each of the 4 lanes that share an output row dequantises 8 consecutive weights
//! (`k0 + lane * 8 ..`) of the current 32-wide K slice through a per-type `dq8(row_b, k0, lane)` function.
//! Like llama.cpp's `mul_mm` (`load_a_to_shmem` + `dequantize4`) the dequantisation happens in the tile load, so
//! weights are read from DRAM exactly once per 64 activation rows and never materialised in f16/f32.
//!
//! The arithmetic of every `dq8` mirrors the corresponding decode `item_dot` in [`crate::kquant_shaders`] /
//! [`crate::shaders`] (and `tllm_core::ops::dequant_*`), which the GEMM tests compare against.

use crate::shaders::IqKind;
use tllm_gguf::GgmlType;

/// Output columns per workgroup of these kernels (the `GEMM_Q8_0_WGSL` tiling: `o0 = tile * 32`).
pub(crate) const GEMM_X_BN: u32 = 32;

/// Types with a generated GEMM from this module.
pub(crate) const GEMM_TYPES: [GgmlType; 20] = [
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::MXFP4,
    GgmlType::IQ4NL,
    GgmlType::Q2_0,
    GgmlType::Q1_0,
    GgmlType::Q8K,
    GgmlType::TQ1_0,
    GgmlType::TQ2_0,
    GgmlType::FP8E4M3,
    GgmlType::IQ2XXS,
    GgmlType::IQ2XS,
    GgmlType::IQ2S,
    GgmlType::IQ3XXS,
    GgmlType::IQ3S,
    GgmlType::IQ1S,
    GgmlType::IQ1M,
    GgmlType::IQ4XS,
];

/// Weights per block (the K granularity the GEMM needs `n_in` to be a multiple of).
pub(crate) fn gemm_block_elems(ty: GgmlType) -> Option<usize> {
    GEMM_TYPES.contains(&ty).then(|| match ty {
        GgmlType::FP8E4M3 => 32,
        t => t.block().0 as usize,
    })
}

const EXTRA_HELPERS: &str = r#"
var<private> g_xb: vec4<u32>;
var<private> g_nr: u32;

fn load_u16(byte_off: u32) -> u32 {
    let w = w_u32[byte_off >> 2u];
    return select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
}

fn unpack_g4(g: u32, signs: u32, sh: u32) -> vec4<f32> {
    let v = vec4<f32>(f32(g & 0xffu), f32((g >> 8u) & 0xffu), f32((g >> 16u) & 0xffu), f32(g >> 24u));
    let sg = ((vec4<u32>(signs >> sh) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u)) << vec4<u32>(31u);
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(v) ^ sg);
}

// Referenced by the shared i-quant table snippets (`iq1_part` / `iq4_group`); unused by the GEMM.
fn xdot(q: vec4<f32>, xi: u32) -> vec4<f32> {
    return q * 0.0 + vec4<f32>(f32(xi) * 0.0);
}

fn qh_spread(t: u32) -> u32 {
    return ((t & 1u) | ((t & 2u) << 7u) | ((t & 4u) << 14u) | ((t & 8u) << 21u)) << 4u;
}

fn e8m0_half(e: u32) -> f32 {
    if (e == 0u) {
        return bitcast<f32>(0x00400000u) * 0.5;
    }
    return bitcast<f32>(e << 23u) * 0.5;
}

fn e4m3(b: u32) -> f32 {
    let e = (b >> 3u) & 15u;
    let m = b & 7u;
    let mag = select(bitcast<f32>(((e + 120u) << 23u) | (m << 20u)), f32(m) * (1.0 / 512.0), e == 0u);
    return select(mag, -mag, (b & 0x80u) != 0u);
}

fn e4m3x4(w: u32) -> vec4<f32> {
    return vec4<f32>(e4m3(w & 0xffu), e4m3((w >> 8u) & 0xffu), e4m3((w >> 16u) & 0xffu), e4m3(w >> 24u));
}

fn pow3(m: u32) -> u32 {
    return select(select(select(select(1u, 3u, m == 1u), 9u, m == 2u), 27u, m == 3u), 81u, m == 4u);
}

fn tq1_t4(w: u32, p: u32) -> vec4<f32> {
    let a = vec4<u32>(w & 0xffu, (w >> 8u) & 0xffu, (w >> 16u) & 0xffu, w >> 24u);
    let t = (((a * vec4<u32>(p)) & vec4<u32>(0xffu)) * vec4<u32>(3u)) >> vec4<u32>(8u);
    return vec4<f32>(t) - vec4<f32>(1.0);
}

fn kvq_g(n: u32) -> f32 {
    let hi = (n & 8u) != 0u;
    let w = select(select(0xbfad9881u, 0xf6eaddcfu, (n & 4u) != 0u), select(0x26190d01u, 0x71594535u, (n & 4u) != 0u), hi);
    return f32(bitcast<i32>(w << (24u - (n & 3u) * 8u)) >> 24u);
}

fn kvg4(word: u32) -> vec4<f32> {
    return vec4<f32>(
        kvq_g(word & 15u),
        kvq_g((word >> 8u) & 15u),
        kvq_g((word >> 16u) & 15u),
        kvq_g((word >> 24u) & 15u),
    );
}

fn pair(a: vec4<f32>, b: vec4<f32>) -> array<vec4<f32>, 2> {
    return array<vec4<f32>, 2>(a, b);
}
"#;

/// Row stride (bytes) expression and `dq8` body for `ty`.
fn spec(ty: GgmlType) -> (&'static str, &'static str) {
    match ty {
        GgmlType::Q4_0 => (
            "(params.n_in >> 5u) * 18u",
            r#"
    let bo = row_b + (k0 >> 5u) * 18u;
    let d = load_f16_2b(bo);
    let qo = bo + 2u + (lane & 1u) * 8u;
    let sh = (lane >> 1u) * 4u;
    let n0 = (load_u32_2b(qo) >> sh) & 0x0f0f0f0fu;
    let n1 = (load_u32_2b(qo + 4u) >> sh) & 0x0f0f0f0fu;
    return pair((u8x4(n0) - vec4<f32>(8.0)) * d, (u8x4(n1) - vec4<f32>(8.0)) * d);
"#,
        ),
        GgmlType::Q4_1 => (
            "(params.n_in >> 5u) * 20u",
            r#"
    let bo = row_b + (k0 >> 5u) * 20u;
    let dm = unpack2x16float(load_u32_2b(bo));
    let qo = bo + 4u + (lane & 1u) * 8u;
    let sh = (lane >> 1u) * 4u;
    let n0 = (load_u32_2b(qo) >> sh) & 0x0f0f0f0fu;
    let n1 = (load_u32_2b(qo + 4u) >> sh) & 0x0f0f0f0fu;
    return pair(u8x4(n0) * dm.x + vec4<f32>(dm.y), u8x4(n1) * dm.x + vec4<f32>(dm.y));
"#,
        ),
        GgmlType::Q5_0 => (
            "(params.n_in >> 5u) * 22u",
            r#"
    let bo = row_b + (k0 >> 5u) * 22u;
    let d = load_f16_2b(bo);
    let qh = load_u32_2b(bo + 2u);
    let qo = bo + 6u + (lane & 1u) * 8u;
    let sh = (lane >> 1u) * 4u;
    let n0 = ((load_u32_2b(qo) >> sh) & 0x0f0f0f0fu) | qh_spread((qh >> (lane * 8u)) & 0xfu);
    let n1 = ((load_u32_2b(qo + 4u) >> sh) & 0x0f0f0f0fu) | qh_spread((qh >> (lane * 8u + 4u)) & 0xfu);
    return pair((u8x4(n0) - vec4<f32>(16.0)) * d, (u8x4(n1) - vec4<f32>(16.0)) * d);
"#,
        ),
        GgmlType::Q5_1 => (
            "(params.n_in >> 5u) * 24u",
            r#"
    let bo = row_b + (k0 >> 5u) * 24u;
    let dm = unpack2x16float(load_u32_2b(bo));
    let qh = load_u32_2b(bo + 4u);
    let qo = bo + 8u + (lane & 1u) * 8u;
    let sh = (lane >> 1u) * 4u;
    let n0 = ((load_u32_2b(qo) >> sh) & 0x0f0f0f0fu) | qh_spread((qh >> (lane * 8u)) & 0xfu);
    let n1 = ((load_u32_2b(qo + 4u) >> sh) & 0x0f0f0f0fu) | qh_spread((qh >> (lane * 8u + 4u)) & 0xfu);
    return pair(u8x4(n0) * dm.x + vec4<f32>(dm.y), u8x4(n1) * dm.x + vec4<f32>(dm.y));
"#,
        ),
        GgmlType::MXFP4 => (
            "(params.n_in >> 5u) * 17u",
            r#"
    let bo = row_b + (k0 >> 5u) * 17u;
    let d = e8m0_half(load_u8(bo));
    let qo = bo + 1u + (lane & 1u) * 8u;
    let sh = (lane >> 1u) * 4u;
    let n0 = (load_u32_1b(qo) >> sh) & 0x0f0f0f0fu;
    let n1 = (load_u32_1b(qo + 4u) >> sh) & 0x0f0f0f0fu;
    return pair(nvfp4_kv4(n0) * d, nvfp4_kv4(n1) * d);
"#,
        ),
        GgmlType::IQ4NL => (
            "(params.n_in >> 5u) * 18u",
            r#"
    let bo = row_b + (k0 >> 5u) * 18u;
    let d = load_f16_2b(bo);
    let qo = bo + 2u + (lane & 1u) * 8u;
    let sh = (lane >> 1u) * 4u;
    let n0 = (load_u32_2b(qo) >> sh) & 0x0f0f0f0fu;
    let n1 = (load_u32_2b(qo + 4u) >> sh) & 0x0f0f0f0fu;
    return pair(kvg4(n0) * d, kvg4(n1) * d);
"#,
        ),
        GgmlType::IQ4XS => (
            "(params.n_in >> 8u) * 136u",
            r#"
    let bo = row_b + (k0 >> 8u) * 136u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(bo);
    let sh16 = load_u16(bo + 2u);
    let sl = load_u8(bo + 4u + (it >> 1u));
    let ls = ((sl >> (4u * (it & 1u))) & 15u) | (((sh16 >> (2u * it)) & 3u) << 4u);
    let dl = d * f32(i32(ls) - 32);
    let qo = bo + 8u + it * 16u + (lane & 1u) * 8u;
    let sh = (lane >> 1u) * 4u;
    let n0 = (load_u32_2b(qo) >> sh) & 0x0f0f0f0fu;
    let n1 = (load_u32_2b(qo + 4u) >> sh) & 0x0f0f0f0fu;
    return pair(kvg4(n0) * dl, kvg4(n1) * dl);
"#,
        ),
        GgmlType::Q2_0 => (
            "(params.n_in >> 6u) * 18u",
            r#"
    let bo = row_b + (k0 >> 6u) * 18u;
    let d = load_f16_2b(bo);
    let w = load_u32_2b(bo + 2u + (((k0 & 63u) + lane * 8u) >> 2u));
    let q0 = vec4<f32>(vec4<u32>(w, w >> 2u, w >> 4u, w >> 6u) & vec4<u32>(3u)) - vec4<f32>(1.0);
    let q1 = vec4<f32>(vec4<u32>(w >> 8u, w >> 10u, w >> 12u, w >> 14u) & vec4<u32>(3u)) - vec4<f32>(1.0);
    return pair(q0 * d, q1 * d);
"#,
        ),
        GgmlType::Q1_0 => (
            "(params.n_in >> 7u) * 18u",
            r#"
    let bo = row_b + (k0 >> 7u) * 18u;
    let d = load_f16_2b(bo);
    let w = load_u8(bo + 2u + (((k0 & 127u) + lane * 8u) >> 3u));
    let q0 = vec4<f32>(vec4<u32>(w, w >> 1u, w >> 2u, w >> 3u) & vec4<u32>(1u)) * 2.0 - vec4<f32>(1.0);
    let q1 = vec4<f32>(vec4<u32>(w >> 4u, w >> 5u, w >> 6u, w >> 7u) & vec4<u32>(1u)) * 2.0 - vec4<f32>(1.0);
    return pair(q0 * d, q1 * d);
"#,
        ),
        GgmlType::Q8K => (
            "(params.n_in >> 8u) * 292u",
            r#"
    let bo = row_b + (k0 >> 8u) * 292u;
    let d = bitcast<f32>(w_u32[bo >> 2u]);
    let qw = (bo + 4u + (k0 & 255u) + lane * 8u) >> 2u;
    return pair(sext4(w_u32[qw]) * d, sext4(w_u32[qw + 1u]) * d);
"#,
        ),
        GgmlType::TQ2_0 => (
            "(params.n_in >> 8u) * 66u",
            r#"
    let bo = row_b + (k0 >> 8u) * 66u;
    let j = (k0 >> 5u) & 7u;
    let d = load_f16_2b(bo + 64u);
    let qo = bo + (j >> 2u) * 32u + lane * 8u;
    let sh = (j & 3u) * 2u;
    let n0 = (load_u32_2b(qo) >> sh) & 0x03030303u;
    let n1 = (load_u32_2b(qo + 4u) >> sh) & 0x03030303u;
    return pair((u8x4(n0) - vec4<f32>(1.0)) * d, (u8x4(n1) - vec4<f32>(1.0)) * d);
"#,
        ),
        GgmlType::TQ1_0 => (
            "(params.n_in >> 8u) * 54u",
            r#"
    let bo = row_b + (k0 >> 8u) * 54u;
    let j = (k0 >> 5u) & 7u;
    let d = load_f16_2b(bo + 52u);
    var v0 = vec4<f32>(0.0);
    var v1 = vec4<f32>(0.0);
    if (j < 5u) {
        let p = pow3(j);
        v0 = tq1_t4(load_u32_2b(bo + lane * 8u), p);
        v1 = tq1_t4(load_u32_2b(bo + lane * 8u + 4u), p);
    } else if (j < 7u || lane < 2u) {
        // 16-wide planes of qs[32..48]: lanes 0,1 = plane m0, lanes 2,3 = plane m0 + 1 (plane 4 for j = 7).
        let m = select((j - 5u) * 2u + (lane >> 1u), 4u, j == 7u);
        let p = pow3(m);
        v0 = tq1_t4(load_u32_2b(bo + 32u + (lane & 1u) * 8u), p);
        v1 = tq1_t4(load_u32_2b(bo + 36u + (lane & 1u) * 8u), p);
    } else {
        // j == 7, lanes 2,3: the 16 weights 240..256 = 4 planes of the 4-byte `qh`; lane 2 = planes 0,1.
        let w = load_u32_2b(bo + 48u);
        let m0 = (lane - 2u) * 2u;
        v0 = tq1_t4(w, pow3(m0));
        v1 = tq1_t4(w, pow3(m0 + 1u));
    }
    return pair(v0 * d, v1 * d);
"#,
        ),
        GgmlType::FP8E4M3 => (
            "params.n_in",
            r#"
    let bw = (row_b + k0 + lane * 8u) >> 2u;
    return pair(e4m3x4(w_u32[bw]), e4m3x4(w_u32[bw + 1u]));
"#,
        ),
        GgmlType::IQ2XXS => (
            "(params.n_in >> 8u) * 66u",
            r#"
    let b_off = row_b + (k0 >> 8u) * 66u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b_off);
    let off = b_off + 2u + it * 8u;
    let qw = load_u32_2b(off);
    let aux = load_u32_2b(off + 4u);
    let db = d * (0.5 + f32(aux >> 28u)) * 0.25;
    let gi = ((qw >> (8u * lane)) & 0xffu) * 2u;
    let signs = ksign((aux >> (7u * lane)) & 127u);
    return pair(unpack_g4(iq2xxs_grid[gi], signs, 0u) * db, unpack_g4(iq2xxs_grid[gi + 1u], signs, 4u) * db);
"#,
        ),
        GgmlType::IQ2XS => (
            "(params.n_in >> 8u) * 74u",
            r#"
    let b_off = row_b + (k0 >> 8u) * 74u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b_off);
    let off = b_off + 2u + it * 8u;
    let qw = load_u32_2b(off + select(0u, 4u, lane >= 2u));
    let sc = load_u8(b_off + 66u + it);
    let db = d * (0.5 + f32(select(sc & 15u, sc >> 4u, lane >= 2u))) * 0.25;
    let q = (qw >> (16u * (lane & 1u))) & 0xffffu;
    let gi = (q & 511u) * 2u;
    let signs = ksign(q >> 9u);
    return pair(unpack_g4(iq2xs_grid[gi], signs, 0u) * db, unpack_g4(iq2xs_grid[gi + 1u], signs, 4u) * db);
"#,
        ),
        GgmlType::IQ2S => (
            "(params.n_in >> 8u) * 82u",
            r#"
    let b_off = row_b + (k0 >> 8u) * 82u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b_off);
    let qsw = load_u32_2b(b_off + 2u + it * 4u);
    let sgw = load_u32_2b(b_off + 34u + it * 4u);
    let qh = load_u8(b_off + 66u + it);
    let sc = load_u8(b_off + 74u + it);
    let db = d * (0.5 + f32(select(sc & 15u, sc >> 4u, lane >= 2u))) * 0.25;
    let gi = (((qsw >> (8u * lane)) & 0xffu) | ((qh << (8u - 2u * lane)) & 0x300u)) * 2u;
    let signs = (sgw >> (8u * lane)) & 0xffu;
    return pair(unpack_g4(iq2s_grid[gi], signs, 0u) * db, unpack_g4(iq2s_grid[gi + 1u], signs, 4u) * db);
"#,
        ),
        GgmlType::IQ3XXS => (
            "(params.n_in >> 8u) * 98u",
            r#"
    let b_off = row_b + (k0 >> 8u) * 98u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b_off);
    let off = b_off + 2u + it * 8u;
    let qw = load_u32_2b(off + select(0u, 4u, lane >= 2u));
    let aux = load_u32_2b(b_off + 66u + it * 4u);
    let db = d * (0.5 + f32(aux >> 28u)) * 0.5;
    let sh = 16u * (lane & 1u);
    let i1 = (qw >> sh) & 0xffu;
    let i2 = (qw >> (sh + 8u)) & 0xffu;
    let signs = ksign((aux >> (7u * lane)) & 127u);
    return pair(unpack_g4(iq3xxs_grid[i1], signs, 0u) * db, unpack_g4(iq3xxs_grid[i2], signs, 4u) * db);
"#,
        ),
        GgmlType::IQ3S => (
            "(params.n_in >> 8u) * 110u",
            r#"
    let b = row_b + (k0 >> 8u) * 110u;
    let j = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b);
    let sc_b = load_u8(b + 106u + (j >> 1u));
    let sc = select(sc_b & 0x0fu, sc_b >> 4u, (j & 1u) != 0u);
    let db = d * f32(1u + 2u * sc);
    let qh = load_u8(b + 66u + j);
    let qsw = load_u32_2b(b + 2u + j * 8u + select(0u, 4u, lane >= 2u));
    let sg_w = load_u32_2b(b + 74u + j * 4u);
    let qsh = (lane & 1u) * 16u;
    let qs0 = (qsw >> qsh) & 0xffu;
    let qs1 = (qsw >> (qsh + 8u)) & 0xffu;
    let signs = (sg_w >> (lane * 8u)) & 0xffu;
    let g1 = iq3s_grid[qs0 | ((qh << (8u - 2u * lane)) & 256u)];
    let g2 = iq3s_grid[qs1 | ((qh << (7u - 2u * lane)) & 256u)];
    return pair(unpack_g4(g1, signs, 0u) * db, unpack_g4(g2, signs, 4u) * db);
"#,
        ),
        GgmlType::IQ1S => (
            "(params.n_in >> 8u) * 50u",
            r#"
    let b_off = row_b + (k0 >> 8u) * 50u;
    let it = (k0 >> 5u) & 7u;
    let d = load_f16_2b(b_off);
    let qh = load_u16(b_off + 34u + it * 2u);
    let qsw = load_u32_2b(b_off + 2u + it * 4u);
    let dl = d * f32(2u * ((qh >> 12u) & 7u) + 1u);
    let delta = select(0.125, -0.125, (qh & 0x8000u) != 0u);
    let idx = ((qsw >> (8u * lane)) & 0xffu) | (((qh >> (3u * lane)) & 7u) << 8u);
    return pair((iq1_vals(idx, 0u) + vec4<f32>(delta)) * dl, (iq1_vals(idx, 4u) + vec4<f32>(delta)) * dl);
"#,
        ),
        GgmlType::IQ1M => (
            "(params.n_in >> 8u) * 56u",
            r#"
    let b_off = row_b + (k0 >> 8u) * 56u;
    let it = (k0 >> 5u) & 7u;
    let s0 = load_u16(b_off + 48u);
    let s1 = load_u16(b_off + 50u);
    let s2 = load_u16(b_off + 52u);
    let s3 = load_u16(b_off + 54u);
    let scale_bits = (s0 >> 12u) | ((s1 >> 8u) & 0x00f0u) | ((s2 >> 4u) & 0x0f00u) | (s3 & 0xf000u);
    let d = unpack2x16float(scale_bits).x;
    let sw = select(select(s0, s1, it >= 2u), select(s2, s3, it >= 6u), it >= 4u);
    let sh = 6u * (it & 1u);
    let dl = d * f32(2u * ((sw >> (sh + 3u * (lane >> 1u))) & 7u) + 1u);
    let qsw = load_u32_2b(b_off + it * 4u);
    let qh = load_u16(b_off + 32u + it * 2u);
    let qhb = (qh >> (8u * (lane >> 1u))) & 0xffu;
    let qlo = (qsw >> (8u * lane)) & 0xffu;
    let idx = qlo | select((qhb << 8u) & 0x700u, (qhb << 4u) & 0x700u, (lane & 1u) == 1u);
    let neg = (qhb & select(0x08u, 0x80u, (lane & 1u) == 1u)) != 0u;
    let delta = select(0.125, -0.125, neg);
    return pair((iq1_vals(idx, 0u) + vec4<f32>(delta)) * dl, (iq1_vals(idx, 4u) + vec4<f32>(delta)) * dl);
"#,
        ),
        _ => unreachable!("no generated GEMM for {ty:?}"),
    }
}

fn iq_kind(ty: GgmlType) -> Option<IqKind> {
    Some(match ty {
        GgmlType::IQ2XXS => IqKind::Iq2Xxs,
        GgmlType::IQ2XS => IqKind::Iq2Xs,
        GgmlType::IQ2S => IqKind::Iq2S,
        GgmlType::IQ3XXS => IqKind::Iq3Xxs,
        GgmlType::IQ1S => IqKind::Iq1S,
        GgmlType::IQ1M => IqKind::Iq1M,
        GgmlType::IQ4XS => IqKind::Iq4Xs,
        _ => return None,
    })
}

/// `dq8(row_b, k0, lane)` WGSL for `ty` (8 weights at `k0 + lane * 8` of the row starting at byte `row_b`), for kernels
/// that already define the shared i-quant helpers (`load_*`, `unpack_g4`, `ksign`, grids) and `pair`.
pub(crate) fn dq8_fn(ty: GgmlType) -> String {
    format!("\nfn dq8(row_b: u32, k0: u32, lane: u32) -> array<vec4<f32>, 2> {{{}}}\n", spec(ty).1)
}

/// WGSL of the tiled GEMM for `ty` (one of [`GEMM_TYPES`]).
pub(crate) fn gemm_wgsl_for(ty: GgmlType) -> String {
    let (row_stride, dq8) = spec(ty);
    let tpl = crate::shaders::GEMM_Q8_0_WGSL;
    let head_end = tpl.find("fn load_u32_2b").expect("Q8_0 GEMM header marker");
    let main_start = tpl.find("@compute @workgroup_size(16, 8, 1)").expect("Q8_0 GEMM main marker");
    let mut s = String::with_capacity(32 * 1024);
    s.push_str(&tpl[..head_end]);
    s.push_str(crate::kquant_shaders::HELPERS);
    s.push_str(crate::kquant_shaders::NVFP4_HELPERS);
    s.push_str(EXTRA_HELPERS);
    if let Some(k) = iq_kind(ty) {
        k.tables(&mut s);
    }
    if ty == GgmlType::IQ3S {
        crate::shaders::wgsl_u32_table(&mut s, "iq3s_grid", &tllm_core::iq_grids::IQ3S_GRID);
    }
    s.push_str("\nfn dq8(row_b: u32, k0: u32, lane: u32) -> array<vec4<f32>, 2> {");
    s.push_str(dq8);
    s.push_str("}\n\n");
    let mut main = tpl[main_start..].to_string();
    main = main.replace(
        "    let n_blk = params.n_in >> 5u;\n    let row_b = og * n_blk * 34u;",
        &format!("    let row_b = og * ({row_stride});"),
    );
    let a = main.find("            let b_off = row_b + (k0 >> 5u) * 34u;").expect("Q8_0 GEMM dequant start");
    let end_marker = "        } else {\n            sb[bdst] = 0.0;";
    let b = main.find(end_marker).expect("Q8_0 GEMM dequant end");
    main.replace_range(
        a..b,
        "            let v = dq8(row_b, k0, lane);\n\
         \x20           sb[bdst] = v[0].x; sb[bdst + 1u] = v[0].y; sb[bdst + 2u] = v[0].z; sb[bdst + 3u] = v[0].w;\n\
         \x20           sb[bdst + 4u] = v[1].x; sb[bdst + 5u] = v[1].y; sb[bdst + 6u] = v[1].z; sb[bdst + 7u] = v[1].w;\n",
    );
    s.push_str(&main);
    crate::shaders::inject_table_init(s)
}
