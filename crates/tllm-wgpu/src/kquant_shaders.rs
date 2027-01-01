//! Generated WGSL for the K-quant / Q8_0 decode matvec and grouped `MUL_MAT_ID` kernels, in two
//! reduction flavours, plus the `Q2_K` / `Q3_K` tiled prefill GEMMs.
//!
//! * [`Reduce::Subgroup`] ports llama.cpp's approach (`ggml-metal` `kernel_mul_mv_*` simdgroup
//!   kernels / `ggml-vulkan` `mul_mat_vecq*.comp` with `USE_SUBGROUP_ADD`): each *subgroup* owns
//!   [`SG_ROWS`] output rows, its lanes stride over the row's quant blocks, and the partial sums are
//!   combined with `subgroupAdd` -- no workgroup barriers, no shared memory. A 64-thread workgroup
//!   covers [`SG_OUT_PER_WG`] output rows. The kernels are subgroup-size agnostic: the number of
//!   subgroups per workgroup comes from `@builtin(subgroup_size)`; any subgroup beyond the
//!   workgroup's row budget idles. Requires `wgpu::Features::SUBGROUP`.
//!   (naga 24 enables subgroup builtins through the device feature alone; it rejects an
//!   `enable subgroups;` directive, so none is emitted.)
//! * [`Reduce::Tree`] is the portable fallback: one output row per 64-thread workgroup and the
//!   shared-memory tree reduction used by the older hand-written kernels.
//!
//! Every kernel computes the same per-block arithmetic through one `item_dot` function per quant
//! type, so the dense (`matvec`) and grouped (`mul_mat_id`) variants cannot drift apart.

mod q4_moe;
#[cfg(test)]
pub(crate) use q4_moe::q4_moe_decode_wgsl;
pub(crate) use q4_moe::q4_moe_decode_wgsl_with;

/// Quant types with generated kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum QKind {
    Q2_0,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    MXFP4,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    IQ3S,
    BF16,
    F16,
    F32,
    /// NVIDIA NVFP4 (ggml id 40): 64 weights / 36 B. Expert banks carry the per-expert F32 `.scale`
    /// multiplier in a 4-byte tail after each expert's rows (see [`QKind::has_expert_scale`]).
    NVFP4,
    /// ggml `Q8_K` (`f32 d`, `qs[256]`, `bsums[16]`; 292 B / 256 weights).
    Q8K,
    /// ggml `TQ1_0` (ternary, base-3 packed: `qs[48]`, `qh[4]`, `f16 d`; 54 B / 256 weights).
    TQ1_0,
    /// ggml `TQ2_0` (ternary, 2-bit: `qs[64]`, `f16 d`; 66 B / 256 weights).
    TQ2_0,
    /// Repo `Q1_0` (`f16 d`, 128 sign bits; 18 B / 128 weights).
    Q1_0,
    /// OCP FP8 E4M3 (1 B / weight, no scale). Processed in 32-weight / 32-byte groups.
    FP8,
}

/// Dense `matvec` (`x4, w, out`) or grouped `mul_mat_id` (`x4, w, jobs, out`) binding layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    Dense,
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reduce {
    Tree,
    Subgroup,
}

/// Output rows per subgroup in the subgroup kernels.
pub(crate) const SG_ROWS: u32 = 2;
/// Output rows per 64-thread workgroup in the subgroup kernels (host dispatches `ceil(n_out / this)`).
pub(crate) const SG_OUT_PER_WG: u32 = 4;

impl QKind {
    /// `(elements per block, bytes per block, work items per block)`.
    fn geom(self) -> (u32, u32, u32) {
        match self {
            QKind::Q2_0 => (64, 18, 4),
            QKind::Q4_0 => (32, 18, 2),
            QKind::Q4_1 => (32, 20, 2),
            QKind::Q5_0 => (32, 22, 2),
            QKind::Q5_1 => (32, 24, 2),
            QKind::MXFP4 => (32, 17, 2),
            QKind::Q2K => (256, 84, 8),
            QKind::Q3K => (256, 110, 8),
            QKind::Q4K => (256, 144, 8),
            QKind::Q5K => (256, 176, 8),
            QKind::Q6K => (256, 210, 4),
            QKind::Q8_0 => (32, 34, 1),
            QKind::IQ3S => (256, 110, 8),
            QKind::BF16 | QKind::F16 => (32, 64, 4),
            QKind::F32 => (32, 128, 4),
            QKind::NVFP4 => (64, 36, 4),
            QKind::Q8K => (256, 292, 8),
            QKind::TQ1_0 => (256, 54, 8),
            QKind::TQ2_0 => (256, 66, 8),
            QKind::Q1_0 => (128, 18, 4),
            QKind::FP8 => (32, 32, 4),
        }
    }

    /// Kernels of this kind read weights as `array<vec4<u32>>` (`w4`, 16-byte loads) instead of `array<u32>`.
    /// Only kinds whose block byte size is a multiple of 16 bytes (Q4_K=144, Q5_K=176, BF16=64, F16=64, F32=128)
    /// are safe here: WGSL rounds `array<vec4<u32>>` length down to a multiple of 16 bytes, and every block,
    /// row stride, and expert stride stays 16-byte aligned.
    fn vec4_weights(self) -> bool {
        matches!(self, QKind::Q4K | QKind::Q5K | QKind::BF16 | QKind::F16 | QKind::F32)
    }

    /// Item source for kernels that bind weights as `array<u32>` (`w_u32`) rather than the `vec4` layout.
    fn item_src_u32(self) -> &'static str {
        match self {
            QKind::Q4K => Q4K_ITEM_U32,
            QKind::Q5K => Q5K_ITEM_U32,
            QKind::BF16 => BF16_ITEM_U32,
            QKind::F16 => F16_ITEM_U32,
            QKind::F32 => F32_ITEM_U32,
            _ => self.item_src(),
        }
    }

    fn item_src(self) -> &'static str {
        match self {
            QKind::Q2_0 => Q2_0_ITEM,
            QKind::Q4_0 => Q4_0_ITEM,
            QKind::Q4_1 => Q4_1_ITEM,
            QKind::Q5_0 => Q5_0_ITEM,
            QKind::Q5_1 => Q5_1_ITEM,
            QKind::MXFP4 => MXFP4_ITEM,
            QKind::Q2K => Q2K_ITEM,
            QKind::Q3K => Q3K_ITEM,
            QKind::Q4K => Q4K_ITEM,
            QKind::Q5K => Q5K_ITEM,
            QKind::Q6K => Q6K_ITEM,
            QKind::Q8_0 => Q8_0_ITEM,
            QKind::IQ3S => IQ3S_ITEM,
            QKind::BF16 => BF16_ITEM,
            QKind::F16 => F16_ITEM,
            QKind::F32 => F32_ITEM,
            QKind::NVFP4 => NVFP4_ITEM,
            QKind::Q8K => Q8K_ITEM,
            QKind::TQ1_0 => TQ1_0_ITEM,
            QKind::TQ2_0 => TQ2_0_ITEM,
            QKind::Q1_0 => Q1_0_ITEM,
            QKind::FP8 => FP8_ITEM,
        }
    }

    /// Grouped (`Layout::Moe`) kernels of this kind multiply each expert's output by the F32 scale
    /// stored right after the expert's weight rows (`exp_stride_bytes >= rows + 4`).
    fn has_expert_scale(self) -> bool {
        self == QKind::NVFP4
    }
}

pub(crate) const HELPERS: &str = r#"
fn load_u8(byte_off: u32) -> u32 {
    let w = w_u32[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn load_u32_1b(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let sh = (byte_off & 3u) * 8u;
    if (sh == 0u) {
        return w_u32[w];
    }
    return (w_u32[w] >> sh) | (w_u32[w + 1u] << (32u - sh));
}

fn load_u32_2b(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    if ((byte_off & 2u) == 0u) {
        return w_u32[w];
    }
    return (w_u32[w] >> 16u) | (w_u32[w + 1u] << 16u);
}

fn load_f16_2b(byte_off: u32) -> f32 {
    let w = w_u32[byte_off >> 2u];
    let bits = select(w & 0xffffu, w >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(bits).x;
}

fn sext_i8(b: u32) -> f32 {
    return f32(bitcast<i32>((b & 0xffu) << 24u) >> 24u);
}

fn sext4(u: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(bitcast<i32>(u << 24u) >> 24u),
        f32(bitcast<i32>(u << 16u) >> 24u),
        f32(bitcast<i32>(u << 8u) >> 24u),
        f32(bitcast<i32>(u) >> 24u),
    );
}

fn u8x4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xffu), f32((u >> 8u) & 0xffu), f32((u >> 16u) & 0xffu), f32(u >> 24u));
}

fn sc_byte(k: u32, s0: u32, s1: u32, s2: u32) -> u32 {
    let w = select(select(s2, s1, k < 8u), s0, k < 4u);
    return (w >> ((k & 3u) * 8u)) & 0xffu;
}
"#;

// `item_dot(b, j, xi, nr)`: contribution of work item `j` of the block at byte offset `b` to the
// dot products against `nr` activation rows. `xi[k]` is the `vec4` index of the block's first
// activation for row `k`. Returns one partial sum per activation row.

/// Q2_0 (64 weights / 18 B: `f16 d`, `qs[16]`): 4 items per block (16 weights = one `load_u32_2b`
/// per lane, keeping all 32 SIMD lanes busy even at hidden=1536).
const Q2_0_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = load_f16_2b(b);
    let word = load_u32_2b(b + 2u + j * 4u);
    let xo = j * 4u;
    var s = vec4<f32>(0.0);
    for (var bi: u32 = 0u; bi < 4u; bi = bi + 1u) {
        let qb = (word >> (bi * 8u)) & 0xffu;
        let qv = vec4<f32>(
            f32(i32(qb & 3u) - 1),
            f32(i32((qb >> 2u) & 3u) - 1),
            f32(i32((qb >> 4u) & 3u) - 1),
            f32(i32((qb >> 6u) & 3u) - 1),
        );
        s.x = s.x + dot(qv, x4[xi.x + xo + bi]);
        if (nr > 1u) { s.y = s.y + dot(qv, x4[xi.y + xo + bi]); }
        if (nr > 2u) { s.z = s.z + dot(qv, x4[xi.z + xo + bi]); }
        if (nr > 3u) { s.w = s.w + dot(qv, x4[xi.w + xo + bi]); }
    }
    return d * s;
}
"#;

/// Q4_0 (32 weights / 18 B: `f16 d`, `qs[16]`): 2 items per block (16 weights = 2 `load_u32_2b`).
const Q4_0_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = load_f16_2b(b);
    let qoff = b + 2u + j * 8u;
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        let wv = load_u32_2b(qoff + i * 4u);
        let q0 = u8x4(wv & 0x0f0f0f0fu) - vec4<f32>(8.0);
        let q1 = u8x4((wv >> 4u) & 0x0f0f0f0fu) - vec4<f32>(8.0);
        s.x = s.x + dot(q0, x4[xi.x + xo + i]) + dot(q1, x4[xi.x + xo + 4u + i]);
        if (nr > 1u) { s.y = s.y + dot(q0, x4[xi.y + xo + i]) + dot(q1, x4[xi.y + xo + 4u + i]); }
        if (nr > 2u) { s.z = s.z + dot(q0, x4[xi.z + xo + i]) + dot(q1, x4[xi.z + xo + 4u + i]); }
        if (nr > 3u) { s.w = s.w + dot(q0, x4[xi.w + xo + i]) + dot(q1, x4[xi.w + xo + 4u + i]); }
    }
    return d * s;
}
"#;

/// Q4_1 (32 weights / 20 B: `f16 d`, `f16 m`, `qs[16]`): `w = d * q + m`, 2 items per block.
const Q4_1_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = load_f16_2b(b);
    let mn = load_f16_2b(b + 2u);
    let qoff = b + 4u + j * 8u;
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    var sx = vec4<f32>(0.0);
    let one = vec4<f32>(1.0);
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        let wv = load_u32_2b(qoff + i * 4u);
        let q0 = u8x4(wv & 0x0f0f0f0fu);
        let q1 = u8x4((wv >> 4u) & 0x0f0f0f0fu);
        let a0 = x4[xi.x + xo + i];
        let a1 = x4[xi.x + xo + 4u + i];
        s.x = s.x + dot(q0, a0) + dot(q1, a1);
        sx.x = sx.x + dot(one, a0) + dot(one, a1);
        if (nr > 1u) {
            let c0 = x4[xi.y + xo + i];
            let c1 = x4[xi.y + xo + 4u + i];
            s.y = s.y + dot(q0, c0) + dot(q1, c1);
            sx.y = sx.y + dot(one, c0) + dot(one, c1);
        }
        if (nr > 2u) {
            let c0 = x4[xi.z + xo + i];
            let c1 = x4[xi.z + xo + 4u + i];
            s.z = s.z + dot(q0, c0) + dot(q1, c1);
            sx.z = sx.z + dot(one, c0) + dot(one, c1);
        }
        if (nr > 3u) {
            let c0 = x4[xi.w + xo + i];
            let c1 = x4[xi.w + xo + 4u + i];
            s.w = s.w + dot(q0, c0) + dot(q1, c1);
            sx.w = sx.w + dot(one, c0) + dot(one, c1);
        }
    }
    return d * s + mn * sx;
}
"#;

/// Q5_0 (32 weights / 22 B: `f16 d`, `u32 qh`, `qs[16]`): `w = d * ((q | hb << 4) - 16)`, 2 items per block.
const Q5_0_ITEM: &str = r#"
fn qh_spread(t: u32) -> u32 {
    return ((t & 1u) | ((t & 2u) << 7u) | ((t & 4u) << 14u) | ((t & 8u) << 21u)) << 4u;
}

fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = load_f16_2b(b);
    let qh = load_u32_2b(b + 2u);
    let qoff = b + 6u + j * 8u;
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        let wv = load_u32_2b(qoff + i * 4u);
        let e = j * 8u + i * 4u;
        let q0 = u8x4((wv & 0x0f0f0f0fu) | qh_spread((qh >> e) & 0xfu)) - vec4<f32>(16.0);
        let q1 = u8x4(((wv >> 4u) & 0x0f0f0f0fu) | qh_spread((qh >> (e + 16u)) & 0xfu)) - vec4<f32>(16.0);
        s.x = s.x + dot(q0, x4[xi.x + xo + i]) + dot(q1, x4[xi.x + xo + 4u + i]);
        if (nr > 1u) { s.y = s.y + dot(q0, x4[xi.y + xo + i]) + dot(q1, x4[xi.y + xo + 4u + i]); }
        if (nr > 2u) { s.z = s.z + dot(q0, x4[xi.z + xo + i]) + dot(q1, x4[xi.z + xo + 4u + i]); }
        if (nr > 3u) { s.w = s.w + dot(q0, x4[xi.w + xo + i]) + dot(q1, x4[xi.w + xo + 4u + i]); }
    }
    return d * s;
}
"#;

/// Q5_1 (32 weights / 24 B: `f16 d`, `f16 m`, `u32 qh`, `qs[16]`): `w = d * (q | hb << 4) + m`.
const Q5_1_ITEM: &str = r#"
fn qh_spread(t: u32) -> u32 {
    return ((t & 1u) | ((t & 2u) << 7u) | ((t & 4u) << 14u) | ((t & 8u) << 21u)) << 4u;
}

fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = load_f16_2b(b);
    let mn = load_f16_2b(b + 2u);
    let qh = load_u32_2b(b + 4u);
    let qoff = b + 8u + j * 8u;
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    var sx = vec4<f32>(0.0);
    let one = vec4<f32>(1.0);
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        let wv = load_u32_2b(qoff + i * 4u);
        let e = j * 8u + i * 4u;
        let q0 = u8x4((wv & 0x0f0f0f0fu) | qh_spread((qh >> e) & 0xfu));
        let q1 = u8x4(((wv >> 4u) & 0x0f0f0f0fu) | qh_spread((qh >> (e + 16u)) & 0xfu));
        let a0 = x4[xi.x + xo + i];
        let a1 = x4[xi.x + xo + 4u + i];
        s.x = s.x + dot(q0, a0) + dot(q1, a1);
        sx.x = sx.x + dot(one, a0) + dot(one, a1);
        if (nr > 1u) {
            let c0 = x4[xi.y + xo + i];
            let c1 = x4[xi.y + xo + 4u + i];
            s.y = s.y + dot(q0, c0) + dot(q1, c1);
            sx.y = sx.y + dot(one, c0) + dot(one, c1);
        }
        if (nr > 2u) {
            let c0 = x4[xi.z + xo + i];
            let c1 = x4[xi.z + xo + 4u + i];
            s.z = s.z + dot(q0, c0) + dot(q1, c1);
            sx.z = sx.z + dot(one, c0) + dot(one, c1);
        }
        if (nr > 3u) {
            let c0 = x4[xi.w + xo + i];
            let c1 = x4[xi.w + xo + 4u + i];
            s.w = s.w + dot(q0, c0) + dot(q1, c1);
            sx.w = sx.w + dot(one, c0) + dot(one, c1);
        }
    }
    return d * s + mn * sx;
}
"#;

/// MXFP4 (32 weights / 17 B: `u8 e8m0`, `qs[16]`): 2 items per block (16 weights = 2 byte-aligned
/// `load_u32_1b` words). Reuses the branchless `nvfp4_kv4` LUT (doubled ints, so `d * 0.5`).
const MXFP4_ITEM: &str = r#"
fn e8m0_half(e: u32) -> f32 {
    if (e == 0u) {
        return bitcast<f32>(0x00400000u) * 0.5;
    }
    return bitcast<f32>(e << 23u) * 0.5;
}

fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = e8m0_half(load_u8(b));
    let qoff = b + 1u + j * 8u;
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        let wv = load_u32_1b(qoff + i * 4u);
        let q0 = nvfp4_kv4(wv & 0x0f0f0f0fu);
        let q1 = nvfp4_kv4((wv >> 4u) & 0x0f0f0f0fu);
        s.x = s.x + dot(q0, x4[xi.x + xo + i]) + dot(q1, x4[xi.x + xo + 4u + i]);
        if (nr > 1u) { s.y = s.y + dot(q0, x4[xi.y + xo + i]) + dot(q1, x4[xi.y + xo + 4u + i]); }
        if (nr > 2u) { s.z = s.z + dot(q0, x4[xi.z + xo + i]) + dot(q1, x4[xi.z + xo + 4u + i]); }
        if (nr > 3u) { s.w = s.w + dot(q0, x4[xi.w + xo + i]) + dot(q1, x4[xi.w + xo + 4u + i]); }
    }
    return d * s;
}
"#;

/// F32: 8 weights = 2 `vec4<u32>` loads (32 contiguous bytes) per item, 4 items per 128-byte block.
const F32_ITEM_U32: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let bw = (b >> 2u) + j * 8u;
    let q0 = vec4<f32>(
        bitcast<f32>(w_u32[bw]),
        bitcast<f32>(w_u32[bw + 1u]),
        bitcast<f32>(w_u32[bw + 2u]),
        bitcast<f32>(w_u32[bw + 3u]),
    );
    let q1 = vec4<f32>(
        bitcast<f32>(w_u32[bw + 4u]),
        bitcast<f32>(w_u32[bw + 5u]),
        bitcast<f32>(w_u32[bw + 6u]),
        bitcast<f32>(w_u32[bw + 7u]),
    );
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    s.x = dot(q0, x4[xi.x + xo]) + dot(q1, x4[xi.x + xo + 1u]);
    if (nr > 1u) { s.y = dot(q0, x4[xi.y + xo]) + dot(q1, x4[xi.y + xo + 1u]); }
    if (nr > 2u) { s.z = dot(q0, x4[xi.z + xo]) + dot(q1, x4[xi.z + xo + 1u]); }
    if (nr > 3u) { s.w = dot(q0, x4[xi.w + xo]) + dot(q1, x4[xi.w + xo + 1u]); }
    return s;
}
"#;

const F32_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let v0 = (b >> 4u) + j * 2u;
    let q0 = bitcast<vec4<f32>>(w4[v0]);
    let q1 = bitcast<vec4<f32>>(w4[v0 + 1u]);
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    s.x = dot(q0, x4[xi.x + xo]) + dot(q1, x4[xi.x + xo + 1u]);
    if (nr > 1u) { s.y = dot(q0, x4[xi.y + xo]) + dot(q1, x4[xi.y + xo + 1u]); }
    if (nr > 2u) { s.z = dot(q0, x4[xi.z + xo]) + dot(q1, x4[xi.z + xo + 1u]); }
    if (nr > 3u) { s.w = dot(q0, x4[xi.w + xo]) + dot(q1, x4[xi.w + xo + 1u]); }
    return s;
}
"#;

/// IQ3_S (256 weights / 110 B): 8 items per super-block (one 32-weight sub-block each), reading
/// `qs[8]` and `signs[4]` as 3 `load_u32_2b` words instead of 12 byte loads.
const IQ3S_ITEM: &str = r#"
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

fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = load_f16_2b(b);
    let sc_b = load_u8(b + 106u + (j >> 1u));
    let sc = select(sc_b & 0x0fu, sc_b >> 4u, (j & 1u) != 0u);
    let db = d * f32(1u + 2u * sc);
    let qh = load_u8(b + 66u + j);
    let qs_lo = load_u32_2b(b + 2u + j * 8u);
    let qs_hi = load_u32_2b(b + 6u + j * 8u);
    let sg_w = load_u32_2b(b + 74u + j * 4u);
    let xo = j * 8u;
    var bs = vec4<f32>(0.0);
    for (var l: u32 = 0u; l < 4u; l = l + 1u) {
        let qsw = select(qs_lo, qs_hi, l >= 2u);
        let qsh = (l & 1u) * 16u;
        let qs0 = (qsw >> qsh) & 0xffu;
        let qs1 = (qsw >> (qsh + 8u)) & 0xffu;
        let signs = (sg_w >> (l * 8u)) & 0xffu;
        let g1 = iq3s_grid[qs0 | ((qh << (8u - 2u * l)) & 256u)];
        let g2 = iq3s_grid[qs1 | ((qh << (7u - 2u * l)) & 256u)];
        let qv0 = unpack_g4(g1, signs, 0u);
        let qv1 = unpack_g4(g2, signs, 4u);
        let idx = xo + 2u * l;
        bs.x = bs.x + dot(qv0, x4[xi.x + idx]) + dot(qv1, x4[xi.x + idx + 1u]);
        if (nr > 1u) { bs.y = bs.y + dot(qv0, x4[xi.y + idx]) + dot(qv1, x4[xi.y + idx + 1u]); }
        if (nr > 2u) { bs.z = bs.z + dot(qv0, x4[xi.z + idx]) + dot(qv1, x4[xi.z + idx + 1u]); }
        if (nr > 3u) { bs.w = bs.w + dot(qv0, x4[xi.w + idx]) + dot(qv1, x4[xi.w + idx + 1u]); }
    }
    return db * bs;
}
"#;

/// Q4_K: 8 items per super-block, one 32-value sub-block each (same maths as `MATVEC_Q4_K_WGSL`).
/// `u32`-weight Q4_K item (used where the kernel binds `w_u32`, e.g. the small-matvec / Dory adapter kernels).
const Q4K_ITEM_U32: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let bw = b >> 2u;
    let c = j >> 1u;
    let hi = j & 1u;
    let dd = unpack2x16float(w_u32[bw]);
    let s0 = w_u32[bw + 1u];
    let s1 = w_u32[bw + 2u];
    let s2 = w_u32[bw + 3u];
    var sc: u32;
    var mn: u32;
    if (j < 4u) {
        sc = sc_byte(j, s0, s1, s2) & 63u;
        mn = sc_byte(j + 4u, s0, s1, s2) & 63u;
    } else {
        let q_j4 = sc_byte(j + 4u, s0, s1, s2);
        let q_jm4 = sc_byte(j - 4u, s0, s1, s2);
        let q_j = sc_byte(j, s0, s1, s2);
        sc = (q_j4 & 0x0fu) | ((q_jm4 >> 6u) << 4u);
        mn = (q_j4 >> 4u) | ((q_j >> 6u) << 4u);
    }
    let qbase = bw + 4u + c * 8u;
    let xo = c * 16u + hi * 8u;
    var dq = vec4<f32>(0.0);
    var sx = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let wv = w_u32[qbase + i];
        let nib = select(wv, wv >> 4u, hi == 1u) & 0x0f0f0f0fu;
        let qv = u8x4(nib);
        let xv0 = x4[xi.x + xo + i];
        dq.x = dq.x + dot(qv, xv0);
        sx.x = sx.x + dot(xv0, vec4<f32>(1.0));
        if (nr > 1u) {
            let xv1 = x4[xi.y + xo + i];
            dq.y = dq.y + dot(qv, xv1);
            sx.y = sx.y + dot(xv1, vec4<f32>(1.0));
        }
        if (nr > 2u) {
            let xv2 = x4[xi.z + xo + i];
            dq.z = dq.z + dot(qv, xv2);
            sx.z = sx.z + dot(xv2, vec4<f32>(1.0));
        }
        if (nr > 3u) {
            let xv3 = x4[xi.w + xo + i];
            dq.w = dq.w + dot(qv, xv3);
            sx.w = sx.w + dot(xv3, vec4<f32>(1.0));
        }
    }
    return (dd.x * f32(sc)) * dq - (dd.y * f32(mn)) * sx;
}
"#;

const Q4K_ITEM: &str = r#"
// One work item = one 16-byte `vec4<u32>` of the block's `qs` (32 weights: 16 low + 16 high nibbles), so a
// subgroup issues 128-bit, contiguous loads (llama.cpp `mul_mat_vec_q4_k` reads uvec4s the same way).
fn q4k_sc_mn(k: u32, s0: u32, s1: u32, s2: u32) -> vec2<u32> {
    let q4 = sc_byte(k + 4u, s0, s1, s2);
    let qm = sc_byte(k - 4u, s0, s1, s2);
    let q0 = sc_byte(k, s0, s1, s2);
    let lo = vec2<u32>(q0 & 63u, q4 & 63u);
    let hi = vec2<u32>((q4 & 0x0fu) | ((qm >> 6u) << 4u), (q4 >> 4u) | ((q0 >> 6u) << 4u));
    return select(hi, lo, k < 4u);
}

fn q4k_row(xb: u32, q0: u32, q1: u32, q2: u32, q3: u32) -> vec4<f32> {
    let m = 0x0f0f0f0fu;
    let one = vec4<f32>(1.0);
    let xl0 = x4[xb];
    let xl1 = x4[xb + 1u];
    let xl2 = x4[xb + 2u];
    let xl3 = x4[xb + 3u];
    let xh0 = x4[xb + 8u];
    let xh1 = x4[xb + 9u];
    let xh2 = x4[xb + 10u];
    let xh3 = x4[xb + 11u];
    let dql = dot(vec4<f32>(unpack4xU8(q0 & m)), xl0) + dot(vec4<f32>(unpack4xU8(q1 & m)), xl1)
        + dot(vec4<f32>(unpack4xU8(q2 & m)), xl2) + dot(vec4<f32>(unpack4xU8(q3 & m)), xl3);
    let dqh = dot(vec4<f32>(unpack4xU8((q0 >> 4u) & m)), xh0) + dot(vec4<f32>(unpack4xU8((q1 >> 4u) & m)), xh1)
        + dot(vec4<f32>(unpack4xU8((q2 >> 4u) & m)), xh2) + dot(vec4<f32>(unpack4xU8((q3 >> 4u) & m)), xh3);
    let sxl = dot(xl0 + xl1 + xl2 + xl3, one);
    let sxh = dot(xh0 + xh1 + xh2 + xh3, one);
    return vec4<f32>(dql, sxl, dqh, sxh);
}

fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let v0 = b >> 4u;
    let hdr = w4[v0];
    let qv = w4[v0 + 1u + j];
    let dd = unpack2x16float(hdr.x);
    let c = j >> 1u;
    let a = q4k_sc_mn(2u * c, hdr.y, hdr.z, hdr.w);
    let bb = q4k_sc_mn(2u * c + 1u, hdr.y, hdr.z, hdr.w);
    let ka = vec4<f32>(dd.x * f32(a.x), dd.y * f32(a.y), dd.x * f32(bb.x), dd.y * f32(bb.y));
    let xo = c * 16u + (j & 1u) * 4u;
    // qv packs 4 words; the x offsets for word i are xo + i (low) and xo + 8 + i (high).
    var r = vec4<f32>(0.0);
    let t0 = q4k_row(xi.x + xo, qv.x, qv.y, qv.z, qv.w);
    r.x = ka.x * t0.x - ka.y * t0.y + ka.z * t0.z - ka.w * t0.w;
    if (nr > 1u) {
        let t1 = q4k_row(xi.y + xo, qv.x, qv.y, qv.z, qv.w);
        r.y = ka.x * t1.x - ka.y * t1.y + ka.z * t1.z - ka.w * t1.w;
    }
    if (nr > 2u) {
        let t2 = q4k_row(xi.z + xo, qv.x, qv.y, qv.z, qv.w);
        r.z = ka.x * t2.x - ka.y * t2.y + ka.z * t2.z - ka.w * t2.w;
    }
    if (nr > 3u) {
        let t3 = q4k_row(xi.w + xo, qv.x, qv.y, qv.z, qv.w);
        r.w = ka.x * t3.x - ka.y * t3.y + ka.z * t3.z - ka.w * t3.w;
    }
    return r;
}
"#;

/// Q5_K: like Q4_K plus the high bit from `qh` (same maths as `MATVEC_Q5_K_WGSL`).
/// `u32`-weight Q5_K item (used where the kernel binds `w_u32`, e.g. `small_matvec_wgsl` / `q4_moe`).
const Q5K_ITEM_U32: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let bw = b >> 2u;
    let c = j >> 1u;
    let hi = j & 1u;
    let dd = unpack2x16float(w_u32[bw]);
    let s0 = w_u32[bw + 1u];
    let s1 = w_u32[bw + 2u];
    let s2 = w_u32[bw + 3u];
    var sc: u32;
    var mn: u32;
    if (j < 4u) {
        sc = sc_byte(j, s0, s1, s2) & 63u;
        mn = sc_byte(j + 4u, s0, s1, s2) & 63u;
    } else {
        let q_j4 = sc_byte(j + 4u, s0, s1, s2);
        let q_jm4 = sc_byte(j - 4u, s0, s1, s2);
        let q_j = sc_byte(j, s0, s1, s2);
        sc = (q_j4 & 0x0fu) | ((q_jm4 >> 6u) << 4u);
        mn = (q_j4 >> 4u) | ((q_j >> 6u) << 4u);
    }
    let qhbase = bw + 4u;
    let qbase = bw + 12u + c * 8u;
    let xo = c * 16u + hi * 8u;
    var dq = vec4<f32>(0.0);
    var sx = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let wv = w_u32[qbase + i];
        let hv = w_u32[qhbase + i];
        let nib = select(wv, wv >> 4u, hi == 1u) & 0x0f0f0f0fu;
        let hb = ((hv >> j) & 0x01010101u) << 4u;
        let qv = u8x4(nib | hb);
        let xv0 = x4[xi.x + xo + i];
        dq.x = dq.x + dot(qv, xv0);
        sx.x = sx.x + dot(xv0, vec4<f32>(1.0));
        if (nr > 1u) {
            let xv1 = x4[xi.y + xo + i];
            dq.y = dq.y + dot(qv, xv1);
            sx.y = sx.y + dot(xv1, vec4<f32>(1.0));
        }
        if (nr > 2u) {
            let xv2 = x4[xi.z + xo + i];
            dq.z = dq.z + dot(qv, xv2);
            sx.z = sx.z + dot(xv2, vec4<f32>(1.0));
        }
        if (nr > 3u) {
            let xv3 = x4[xi.w + xo + i];
            dq.w = dq.w + dot(qv, xv3);
            sx.w = sx.w + dot(xv3, vec4<f32>(1.0));
        }
    }
    return (dd.x * f32(sc)) * dq - (dd.y * f32(mn)) * sx;
}
"#;

const Q5K_ITEM: &str = r#"
// 176-byte Q5_K blocks (11 x vec4<u32>): hdr(16 B) + qh(32 B = 2 vec4) + qs(128 B = 8 vec4).
// One work item = one 16-byte `vec4<u32>` of `qs` (16 low + 16 high nibbles) plus the matching `vec4<u32>` of `qh`.
fn q5k_sc_mn(k: u32, s0: u32, s1: u32, s2: u32) -> vec2<u32> {
    let q4 = sc_byte(k + 4u, s0, s1, s2);
    let qm = sc_byte(k - 4u, s0, s1, s2);
    let q0 = sc_byte(k, s0, s1, s2);
    let lo = vec2<u32>(q0 & 63u, q4 & 63u);
    let hi = vec2<u32>((q4 & 0x0fu) | ((qm >> 6u) << 4u), (q4 >> 4u) | ((q0 >> 6u) << 4u));
    return select(hi, lo, k < 4u);
}

fn q5k_row(xb: u32, qv: vec4<u32>, hv: vec4<u32>, sh: u32) -> vec4<f32> {
    let m = 0x0f0f0f0fu;
    let hm = 0x01010101u;
    let one = vec4<f32>(1.0);
    let xl0 = x4[xb];
    let xl1 = x4[xb + 1u];
    let xl2 = x4[xb + 2u];
    let xl3 = x4[xb + 3u];
    let xh0 = x4[xb + 8u];
    let xh1 = x4[xb + 9u];
    let xh2 = x4[xb + 10u];
    let xh3 = x4[xb + 11u];
    let dql = dot(vec4<f32>(unpack4xU8((qv.x & m) | (((hv.x >> sh) & hm) << 4u))), xl0)
        + dot(vec4<f32>(unpack4xU8((qv.y & m) | (((hv.y >> sh) & hm) << 4u))), xl1)
        + dot(vec4<f32>(unpack4xU8((qv.z & m) | (((hv.z >> sh) & hm) << 4u))), xl2)
        + dot(vec4<f32>(unpack4xU8((qv.w & m) | (((hv.w >> sh) & hm) << 4u))), xl3);
    let shh = sh + 1u;
    let dqh = dot(vec4<f32>(unpack4xU8(((qv.x >> 4u) & m) | (((hv.x >> shh) & hm) << 4u))), xh0)
        + dot(vec4<f32>(unpack4xU8(((qv.y >> 4u) & m) | (((hv.y >> shh) & hm) << 4u))), xh1)
        + dot(vec4<f32>(unpack4xU8(((qv.z >> 4u) & m) | (((hv.z >> shh) & hm) << 4u))), xh2)
        + dot(vec4<f32>(unpack4xU8(((qv.w >> 4u) & m) | (((hv.w >> shh) & hm) << 4u))), xh3);
    let sxl = dot(xl0 + xl1 + xl2 + xl3, one);
    let sxh = dot(xh0 + xh1 + xh2 + xh3, one);
    return vec4<f32>(dql, sxl, dqh, sxh);
}

fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let v0 = b >> 4u;
    let hdr = w4[v0];
    let hv = w4[v0 + 1u + (j & 1u)];
    let qv = w4[v0 + 3u + j];
    let dd = unpack2x16float(hdr.x);
    let c = j >> 1u;
    let sh = 2u * c;
    let a = q5k_sc_mn(sh, hdr.y, hdr.z, hdr.w);
    let bb = q5k_sc_mn(sh + 1u, hdr.y, hdr.z, hdr.w);
    let ka = vec4<f32>(dd.x * f32(a.x), dd.y * f32(a.y), dd.x * f32(bb.x), dd.y * f32(bb.y));
    let xo = c * 16u + (j & 1u) * 4u;
    var r = vec4<f32>(0.0);
    let t0 = q5k_row(xi.x + xo, qv, hv, sh);
    r.x = ka.x * t0.x - ka.y * t0.y + ka.z * t0.z - ka.w * t0.w;
    if (nr > 1u) {
        let t1 = q5k_row(xi.y + xo, qv, hv, sh);
        r.y = ka.x * t1.x - ka.y * t1.y + ka.z * t1.z - ka.w * t1.w;
    }
    if (nr > 2u) {
        let t2 = q5k_row(xi.z + xo, qv, hv, sh);
        r.z = ka.x * t2.x - ka.y * t2.y + ka.z * t2.z - ka.w * t2.w;
    }
    if (nr > 3u) {
        let t3 = q5k_row(xi.w + xo, qv, hv, sh);
        r.w = ka.x * t3.x - ka.y * t3.y + ka.z * t3.z - ka.w * t3.w;
    }
    return r;
}
"#;

/// Q6_K: 4 items per super-block `(half, is)`, 210-byte blocks (2-byte aligned loads).
const Q6K_ITEM: &str = r#"
fn unpack_q6_vec4(u: u32) -> vec4<f32> {
    return u8x4(u) - vec4<f32>(32.0);
}

fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let half_idx = j >> 1u;
    let is_idx = j & 1u;
    let d = load_f16_2b(b + 208u);
    let sc_base = b + 192u + half_idx * 8u;
    let sc_lo = load_u32_2b(sc_base);
    let sc_hi = load_u32_2b(sc_base + 4u);
    let sh = is_idx * 8u;
    let ds0 = d * sext_i8(sc_lo >> sh);
    let ds2 = d * sext_i8(sc_lo >> (16u + sh));
    let ds4 = d * sext_i8(sc_hi >> sh);
    let ds6 = d * sext_i8(sc_hi >> (16u + sh));
    let ql_base = b + half_idx * 64u + is_idx * 16u;
    let qh_base = b + 128u + half_idx * 32u + is_idx * 16u;
    let xo = half_idx * 32u + is_idx * 4u;
    var p0 = vec4<f32>(0.0);
    var p2 = vec4<f32>(0.0);
    var p4 = vec4<f32>(0.0);
    var p6 = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let ql0 = load_u32_2b(ql_base + i * 4u);
        let ql32 = load_u32_2b(ql_base + 32u + i * 4u);
        let qhw = load_u32_2b(qh_base + i * 4u);
        let q1 = unpack_q6_vec4((ql0 & 0x0f0f0f0fu) | ((qhw & 0x03030303u) << 4u));
        let q2 = unpack_q6_vec4((ql32 & 0x0f0f0f0fu) | (((qhw >> 2u) & 0x03030303u) << 4u));
        let q3 = unpack_q6_vec4(((ql0 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 4u) & 0x03030303u) << 4u));
        let q4 = unpack_q6_vec4(((ql32 >> 4u) & 0x0f0f0f0fu) | (((qhw >> 6u) & 0x03030303u) << 4u));
        let xb0 = xi.x + xo + i;
        p0.x = p0.x + dot(q1, x4[xb0]);
        p2.x = p2.x + dot(q2, x4[xb0 + 8u]);
        p4.x = p4.x + dot(q3, x4[xb0 + 16u]);
        p6.x = p6.x + dot(q4, x4[xb0 + 24u]);
        if (nr > 1u) {
            let xb1 = xi.y + xo + i;
            p0.y = p0.y + dot(q1, x4[xb1]);
            p2.y = p2.y + dot(q2, x4[xb1 + 8u]);
            p4.y = p4.y + dot(q3, x4[xb1 + 16u]);
            p6.y = p6.y + dot(q4, x4[xb1 + 24u]);
        }
        if (nr > 2u) {
            let xb2 = xi.z + xo + i;
            p0.z = p0.z + dot(q1, x4[xb2]);
            p2.z = p2.z + dot(q2, x4[xb2 + 8u]);
            p4.z = p4.z + dot(q3, x4[xb2 + 16u]);
            p6.z = p6.z + dot(q4, x4[xb2 + 24u]);
        }
        if (nr > 3u) {
            let xb3 = xi.w + xo + i;
            p0.w = p0.w + dot(q1, x4[xb3]);
            p2.w = p2.w + dot(q2, x4[xb3 + 8u]);
            p4.w = p4.w + dot(q3, x4[xb3 + 16u]);
            p6.w = p6.w + dot(q4, x4[xb3 + 24u]);
        }
    }
    return ds0 * p0 + ds2 * p2 + ds4 * p4 + ds6 * p6;
}
"#;

/// Q8_0: one 32-value block per item, 34-byte blocks (2-byte aligned loads).
const Q8_0_ITEM: &str = r#"
// 34-byte blocks are only 2-byte aligned: read the 9 covering words once (contiguous, independent loads) and
// funnel-shift instead of one straddling `load_u32_2b` (two loads + a branch) per quant word.
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let wb = b >> 2u;
    let odd = (b & 2u) != 0u;
    let w0 = w_u32[wb + 0u];
    let w1 = w_u32[wb + 1u];
    let w2 = w_u32[wb + 2u];
    let w3 = w_u32[wb + 3u];
    let w4 = w_u32[wb + 4u];
    let w5 = w_u32[wb + 5u];
    let w6 = w_u32[wb + 6u];
    let w7 = w_u32[wb + 7u];
    let w8 = w_u32[wb + 8u];
    let d = unpack2x16float(select(w0 & 0xffffu, w0 >> 16u, odd)).x;
    var s = vec4<f32>(0.0);
    let q0 = sext4(select((w0 >> 16u) | (w1 << 16u), w1, odd));
    let q1 = sext4(select((w1 >> 16u) | (w2 << 16u), w2, odd));
    let q2 = sext4(select((w2 >> 16u) | (w3 << 16u), w3, odd));
    let q3 = sext4(select((w3 >> 16u) | (w4 << 16u), w4, odd));
    let q4 = sext4(select((w4 >> 16u) | (w5 << 16u), w5, odd));
    let q5 = sext4(select((w5 >> 16u) | (w6 << 16u), w6, odd));
    let q6 = sext4(select((w6 >> 16u) | (w7 << 16u), w7, odd));
    let q7 = sext4(select((w7 >> 16u) | (w8 << 16u), w8, odd));
    s.x = s.x + dot(q0, x4[xi.x + 0u]);
    if (nr > 1u) { s.y = s.y + dot(q0, x4[xi.y + 0u]); }
    if (nr > 2u) { s.z = s.z + dot(q0, x4[xi.z + 0u]); }
    if (nr > 3u) { s.w = s.w + dot(q0, x4[xi.w + 0u]); }
    s.x = s.x + dot(q1, x4[xi.x + 1u]);
    if (nr > 1u) { s.y = s.y + dot(q1, x4[xi.y + 1u]); }
    if (nr > 2u) { s.z = s.z + dot(q1, x4[xi.z + 1u]); }
    if (nr > 3u) { s.w = s.w + dot(q1, x4[xi.w + 1u]); }
    s.x = s.x + dot(q2, x4[xi.x + 2u]);
    if (nr > 1u) { s.y = s.y + dot(q2, x4[xi.y + 2u]); }
    if (nr > 2u) { s.z = s.z + dot(q2, x4[xi.z + 2u]); }
    if (nr > 3u) { s.w = s.w + dot(q2, x4[xi.w + 2u]); }
    s.x = s.x + dot(q3, x4[xi.x + 3u]);
    if (nr > 1u) { s.y = s.y + dot(q3, x4[xi.y + 3u]); }
    if (nr > 2u) { s.z = s.z + dot(q3, x4[xi.z + 3u]); }
    if (nr > 3u) { s.w = s.w + dot(q3, x4[xi.w + 3u]); }
    s.x = s.x + dot(q4, x4[xi.x + 4u]);
    if (nr > 1u) { s.y = s.y + dot(q4, x4[xi.y + 4u]); }
    if (nr > 2u) { s.z = s.z + dot(q4, x4[xi.z + 4u]); }
    if (nr > 3u) { s.w = s.w + dot(q4, x4[xi.w + 4u]); }
    s.x = s.x + dot(q5, x4[xi.x + 5u]);
    if (nr > 1u) { s.y = s.y + dot(q5, x4[xi.y + 5u]); }
    if (nr > 2u) { s.z = s.z + dot(q5, x4[xi.z + 5u]); }
    if (nr > 3u) { s.w = s.w + dot(q5, x4[xi.w + 5u]); }
    s.x = s.x + dot(q6, x4[xi.x + 6u]);
    if (nr > 1u) { s.y = s.y + dot(q6, x4[xi.y + 6u]); }
    if (nr > 2u) { s.z = s.z + dot(q6, x4[xi.z + 6u]); }
    if (nr > 3u) { s.w = s.w + dot(q6, x4[xi.w + 6u]); }
    s.x = s.x + dot(q7, x4[xi.x + 7u]);
    if (nr > 1u) { s.y = s.y + dot(q7, x4[xi.y + 7u]); }
    if (nr > 2u) { s.z = s.z + dot(q7, x4[xi.z + 7u]); }
    if (nr > 3u) { s.w = s.w + dot(q7, x4[xi.w + 7u]); }
    return d * s;
}
"#;

/// BF16: 8 weights = 1 `vec4<u32>` load (16 contiguous bytes) per item, 4 items per 64-byte block.
const BF16_ITEM_U32: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let bw = (b >> 2u) + j * 4u;
    let w0 = w_u32[bw];
    let w1 = w_u32[bw + 1u];
    let w2 = w_u32[bw + 2u];
    let w3 = w_u32[bw + 3u];
    let q0 = vec4<f32>(
        bitcast<f32>((w0 & 0xffffu) << 16u),
        bitcast<f32>(w0 & 0xffff0000u),
        bitcast<f32>((w1 & 0xffffu) << 16u),
        bitcast<f32>(w1 & 0xffff0000u),
    );
    let q1 = vec4<f32>(
        bitcast<f32>((w2 & 0xffffu) << 16u),
        bitcast<f32>(w2 & 0xffff0000u),
        bitcast<f32>((w3 & 0xffffu) << 16u),
        bitcast<f32>(w3 & 0xffff0000u),
    );
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    s.x = dot(q0, x4[xi.x + xo]) + dot(q1, x4[xi.x + xo + 1u]);
    if (nr > 1u) { s.y = dot(q0, x4[xi.y + xo]) + dot(q1, x4[xi.y + xo + 1u]); }
    if (nr > 2u) { s.z = dot(q0, x4[xi.z + xo]) + dot(q1, x4[xi.z + xo + 1u]); }
    if (nr > 3u) { s.w = dot(q0, x4[xi.w + xo]) + dot(q1, x4[xi.w + xo + 1u]); }
    return s;
}
"#;

const BF16_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let wv = w4[(b >> 4u) + j];
    let q0 = vec4<f32>(
        bitcast<f32>((wv.x & 0xffffu) << 16u),
        bitcast<f32>(wv.x & 0xffff0000u),
        bitcast<f32>((wv.y & 0xffffu) << 16u),
        bitcast<f32>(wv.y & 0xffff0000u),
    );
    let q1 = vec4<f32>(
        bitcast<f32>((wv.z & 0xffffu) << 16u),
        bitcast<f32>(wv.z & 0xffff0000u),
        bitcast<f32>((wv.w & 0xffffu) << 16u),
        bitcast<f32>(wv.w & 0xffff0000u),
    );
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    s.x = dot(q0, x4[xi.x + xo]) + dot(q1, x4[xi.x + xo + 1u]);
    if (nr > 1u) { s.y = dot(q0, x4[xi.y + xo]) + dot(q1, x4[xi.y + xo + 1u]); }
    if (nr > 2u) { s.z = dot(q0, x4[xi.z + xo]) + dot(q1, x4[xi.z + xo + 1u]); }
    if (nr > 3u) { s.w = dot(q0, x4[xi.w + xo]) + dot(q1, x4[xi.w + xo + 1u]); }
    return s;
}
"#;

/// F16: 8 weights = 1 `vec4<u32>` load (16 contiguous bytes) per item, 4 items per 64-byte block.
const F16_ITEM_U32: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let bw = (b >> 2u) + j * 4u;
    let q0 = vec4<f32>(unpack2x16float(w_u32[bw]), unpack2x16float(w_u32[bw + 1u]));
    let q1 = vec4<f32>(unpack2x16float(w_u32[bw + 2u]), unpack2x16float(w_u32[bw + 3u]));
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    s.x = dot(q0, x4[xi.x + xo]) + dot(q1, x4[xi.x + xo + 1u]);
    if (nr > 1u) { s.y = dot(q0, x4[xi.y + xo]) + dot(q1, x4[xi.y + xo + 1u]); }
    if (nr > 2u) { s.z = dot(q0, x4[xi.z + xo]) + dot(q1, x4[xi.z + xo + 1u]); }
    if (nr > 3u) { s.w = dot(q0, x4[xi.w + xo]) + dot(q1, x4[xi.w + xo + 1u]); }
    return s;
}
"#;

const F16_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let wv = w4[(b >> 4u) + j];
    let q0 = vec4<f32>(unpack2x16float(wv.x), unpack2x16float(wv.y));
    let q1 = vec4<f32>(unpack2x16float(wv.z), unpack2x16float(wv.w));
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    s.x = dot(q0, x4[xi.x + xo]) + dot(q1, x4[xi.x + xo + 1u]);
    if (nr > 1u) { s.y = dot(q0, x4[xi.y + xo]) + dot(q1, x4[xi.y + xo + 1u]); }
    if (nr > 2u) { s.z = dot(q0, x4[xi.z + xo]) + dot(q1, x4[xi.z + xo + 1u]); }
    if (nr > 3u) { s.w = dot(q0, x4[xi.w + xo]) + dot(q1, x4[xi.w + xo + 1u]); }
    return s;
}
"#;

/// NVFP4 decode helpers (ggml `ggml_ue4m3_to_fp32` and `kvalues_mxfp4`): the E2M1 code points are
/// doubled integers (`0 1 2 3 4 6 8 12`, sign in bit 3) and the UE4M3 sub-block scale is halved.
/// Uses a branchless packed-`u32` byte lookup (`0x03020100` / `0x0c080604`) so the inner loop has
/// zero branches and zero private-array spills.
pub(crate) const NVFP4_HELPERS: &str = r#"
fn nvfp4_kv(n: u32) -> f32 {
    let m = n & 7u;
    let w = select(0x03020100u, 0x0c080604u, (m & 4u) != 0u);
    let v = f32((w >> ((m & 3u) * 8u)) & 0xffu);
    return select(v, -v, (n & 8u) != 0u);
}

fn nvfp4_kv4(w: u32) -> vec4<f32> {
    return vec4<f32>(nvfp4_kv(w), nvfp4_kv(w >> 8u), nvfp4_kv(w >> 16u), nvfp4_kv(w >> 24u));
}

fn nvfp4_scale(x: u32) -> f32 {
    if (x == 0u || x == 0x7fu) {
        return 0.0;
    }
    let e = (x >> 3u) & 0xfu;
    let man = x & 7u;
    if (e == 0u) {
        return f32(man) * (0.5 / 512.0);
    }
    return bitcast<f32>(((e + 120u) << 23u) | (man << 20u)) * 0.5;
}
"#;

/// NVFP4: one 16-weight sub-block per item (4 per 36-byte block, all word aligned). Sub-block `j`
/// has UE4M3 scale byte `j` and 8 bytes of nibbles: byte `i` holds weight `i` (low) and `i + 8` (high).
const NVFP4_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let bw = b >> 2u;
    let d = nvfp4_scale((w_u32[bw] >> (j * 8u)) & 0xffu);
    let q0 = w_u32[bw + 1u + j * 2u];
    let q1 = w_u32[bw + 2u + j * 2u];
    let lo0 = nvfp4_kv4(q0 & 0x0f0f0f0fu);
    let lo1 = nvfp4_kv4(q1 & 0x0f0f0f0fu);
    let hi0 = nvfp4_kv4((q0 >> 4u) & 0x0f0f0f0fu);
    let hi1 = nvfp4_kv4((q1 >> 4u) & 0x0f0f0f0fu);
    let xb = j * 4u;
    var s = vec4<f32>(0.0);
    s.x = dot(lo0, x4[xi.x + xb]) + dot(lo1, x4[xi.x + xb + 1u]) + dot(hi0, x4[xi.x + xb + 2u]) + dot(hi1, x4[xi.x + xb + 3u]);
    if (nr > 1u) { s.y = dot(lo0, x4[xi.y + xb]) + dot(lo1, x4[xi.y + xb + 1u]) + dot(hi0, x4[xi.y + xb + 2u]) + dot(hi1, x4[xi.y + xb + 3u]); }
    if (nr > 2u) { s.z = dot(lo0, x4[xi.z + xb]) + dot(lo1, x4[xi.z + xb + 1u]) + dot(hi0, x4[xi.z + xb + 2u]) + dot(hi1, x4[xi.z + xb + 3u]); }
    if (nr > 3u) { s.w = dot(lo0, x4[xi.w + xb]) + dot(lo1, x4[xi.w + xb + 1u]) + dot(hi0, x4[xi.w + xb + 2u]) + dot(hi1, x4[xi.w + xb + 3u]); }
    return d * s;
}
"#;

/// Q8_K (292 B: `f32 d`, `qs[256]` i8, `bsums[16]` unused here): 8 items per block, each 32 weights
/// = 8 contiguous words. The block is 4-byte aligned (292 = 73 words).
const Q8K_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = bitcast<f32>(w_u32[b >> 2u]);
    let qo = (b >> 2u) + 1u + j * 8u;
    let xo = j * 8u;
    var s = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let q = sext4(w_u32[qo + i]);
        s.x = s.x + dot(q, x4[xi.x + xo + i]);
        if (nr > 1u) { s.y = s.y + dot(q, x4[xi.y + xo + i]); }
        if (nr > 2u) { s.z = s.z + dot(q, x4[xi.z + xo + i]); }
        if (nr > 3u) { s.w = s.w + dot(q, x4[xi.w + xo + i]); }
    }
    return d * s;
}
"#;

/// TQ2_0 (66 B: `qs[64]`, `f16 d` at 64): item `j = half * 4 + m` covers weights `32 j .. 32 j + 32` =
/// 2-bit field `m` of the 32 bytes `qs[half * 32 ..]`. 66 is only 2-byte aligned -> `load_u32_2b`.
const TQ2_0_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = load_f16_2b(b + 64u);
    let qo = b + (j >> 2u) * 32u;
    let sh = (j & 3u) * 2u;
    let xo = j * 8u;
    var s = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let q = u8x4((load_u32_2b(qo + i * 4u) >> sh) & 0x03030303u) - vec4<f32>(1.0);
        s.x = s.x + dot(q, x4[xi.x + xo + i]);
        if (nr > 1u) { s.y = s.y + dot(q, x4[xi.y + xo + i]); }
        if (nr > 2u) { s.z = s.z + dot(q, x4[xi.z + xo + i]); }
        if (nr > 3u) { s.w = s.w + dot(q, x4[xi.w + xo + i]); }
    }
    return d * s;
}
"#;

/// Base-3 digit extraction for TQ1_0: `trit = (((byte * 3^m) & 255) * 3) >> 8` in `{0,1,2}`, minus 1.
const TQ1_HELPERS: &str = r#"
fn pow3(m: u32) -> u32 {
    return select(select(select(select(1u, 3u, m == 1u), 9u, m == 2u), 27u, m == 3u), 81u, m == 4u);
}

fn tq1_t4(w: u32, p: u32) -> vec4<f32> {
    let a = vec4<u32>(w & 0xffu, (w >> 8u) & 0xffu, (w >> 16u) & 0xffu, w >> 24u);
    let t = (((a * vec4<u32>(p)) & vec4<u32>(0xffu)) * vec4<u32>(3u)) >> vec4<u32>(8u);
    return vec4<f32>(t) - vec4<f32>(1.0);
}
"#;

/// TQ1_0 (54 B: `qs[48]`, `qh[4]`, `f16 d` at 52). Weights 0..160 = 5 trit planes of `qs[0..32]`;
/// 160..240 = 5 planes of `qs[32..48]` (16 wide); 240..256 = 4 planes of `qh` (4 wide). Items 0..5 are
/// the first 5 planes; item 5 = planes (0,1) of the 16-wide set, 6 = (2,3), 7 = plane 4 + the `qh` tail.
const TQ1_0_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = load_f16_2b(b + 52u);
    var s = vec4<f32>(0.0);
    if (j < 5u) {
        let p = pow3(j);
        let xo = j * 8u;
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let q = tq1_t4(load_u32_2b(b + i * 4u), p);
            s.x = s.x + dot(q, x4[xi.x + xo + i]);
            if (nr > 1u) { s.y = s.y + dot(q, x4[xi.y + xo + i]); }
            if (nr > 2u) { s.z = s.z + dot(q, x4[xi.z + xo + i]); }
            if (nr > 3u) { s.w = s.w + dot(q, x4[xi.w + xo + i]); }
        }
    } else {
        let m0 = (j - 5u) * 2u;
        for (var g: u32 = 0u; g < 2u; g = g + 1u) {
            let m = m0 + g;
            if (m < 5u) {
                let p = pow3(m);
                let xo = 40u + m * 4u;
                for (var i: u32 = 0u; i < 4u; i = i + 1u) {
                    let q = tq1_t4(load_u32_2b(b + 32u + i * 4u), p);
                    s.x = s.x + dot(q, x4[xi.x + xo + i]);
                    if (nr > 1u) { s.y = s.y + dot(q, x4[xi.y + xo + i]); }
                    if (nr > 2u) { s.z = s.z + dot(q, x4[xi.z + xo + i]); }
                    if (nr > 3u) { s.w = s.w + dot(q, x4[xi.w + xo + i]); }
                }
            }
        }
        if (j == 7u) {
            let w = load_u32_2b(b + 48u);
            for (var m: u32 = 0u; m < 4u; m = m + 1u) {
                let q = tq1_t4(w, pow3(m));
                let xo = 60u + m;
                s.x = s.x + dot(q, x4[xi.x + xo]);
                if (nr > 1u) { s.y = s.y + dot(q, x4[xi.y + xo]); }
                if (nr > 2u) { s.z = s.z + dot(q, x4[xi.z + xo]); }
                if (nr > 3u) { s.w = s.w + dot(q, x4[xi.w + xo]); }
            }
        }
    }
    return d * s;
}
"#;

/// Q1_0 (128 weights / 18 B: `f16 d`, 128 sign bits, bit set = `+d`): 4 items per block, each 32 weights
/// = one 32-bit word of signs (weight `k` is bit `k` of the little-endian word).
const Q1_0_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let d = load_f16_2b(b);
    let word = load_u32_2b(b + 2u + j * 4u);
    let xo = j * 8u;
    var s = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let nib = (word >> (i * 4u)) & 15u;
        let q = vec4<f32>(
            f32(nib & 1u) * 2.0 - 1.0,
            f32((nib >> 1u) & 1u) * 2.0 - 1.0,
            f32((nib >> 2u) & 1u) * 2.0 - 1.0,
            f32(nib >> 3u) * 2.0 - 1.0,
        );
        s.x = s.x + dot(q, x4[xi.x + xo + i]);
        if (nr > 1u) { s.y = s.y + dot(q, x4[xi.y + xo + i]); }
        if (nr > 2u) { s.z = s.z + dot(q, x4[xi.z + xo + i]); }
        if (nr > 3u) { s.w = s.w + dot(q, x4[xi.w + xo + i]); }
    }
    return d * s;
}
"#;

/// E4M3FN byte -> f32 (exp bias 7, subnormals `m / 512`). The NaN encoding (`0x7f` / `0xff`) is not
/// produced by quantisers for weights and decodes to a finite +-480 here.
const FP8_HELPERS: &str = r#"
fn e4m3(b: u32) -> f32 {
    let e = (b >> 3u) & 15u;
    let m = b & 7u;
    let mag = select(bitcast<f32>(((e + 120u) << 23u) | (m << 20u)), f32(m) * (1.0 / 512.0), e == 0u);
    return select(mag, -mag, (b & 0x80u) != 0u);
}

fn e4m3x4(w: u32) -> vec4<f32> {
    return vec4<f32>(e4m3(w & 0xffu), e4m3((w >> 8u) & 0xffu), e4m3((w >> 16u) & 0xffu), e4m3(w >> 24u));
}
"#;

/// FP8 E4M3 (1 B per weight): 32-weight / 32-byte groups, 4 items each (8 weights = 2 words).
const FP8_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let bw = (b >> 2u) + j * 2u;
    let q0 = e4m3x4(w_u32[bw]);
    let q1 = e4m3x4(w_u32[bw + 1u]);
    let xo = j * 2u;
    var s = vec4<f32>(0.0);
    s.x = dot(q0, x4[xi.x + xo]) + dot(q1, x4[xi.x + xo + 1u]);
    if (nr > 1u) { s.y = dot(q0, x4[xi.y + xo]) + dot(q1, x4[xi.y + xo + 1u]); }
    if (nr > 2u) { s.z = dot(q0, x4[xi.z + xo]) + dot(q1, x4[xi.z + xo + 1u]); }
    if (nr > 3u) { s.w = dot(q0, x4[xi.w + xo]) + dot(q1, x4[xi.w + xo + 1u]); }
    return s;
}
"#;

/// Q2_K (84-byte blocks: `scales[16]`, `qs[64]`, `f16 d`, `f16 dmin`): item `j = half * 4 + shift`
/// covers 32 values = two 16-value groups, each with its own `(scale, min)` nibble pair.
/// 84 is a multiple of 4, so every block is word aligned.
const Q2K_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let bw = b >> 2u;
    let h = j >> 2u;
    let jj = j & 3u;
    let dm = unpack2x16float(w_u32[bw + 20u]);
    let is0 = h * 8u + jj * 2u;
    let sw = w_u32[bw + (is0 >> 2u)] >> ((is0 & 3u) * 8u);
    let qbase = bw + 4u + h * 8u;
    let xo = h * 32u + jj * 8u;
    let sh = jj * 2u;
    var acc = vec4<f32>(0.0);
    for (var g: u32 = 0u; g < 2u; g = g + 1u) {
        let sc = (sw >> (g * 8u)) & 0xffu;
        let dl = dm.x * f32(sc & 15u);
        let ml = dm.y * f32(sc >> 4u);
        var dq = vec4<f32>(0.0);
        var sx = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let wv = w_u32[qbase + g * 4u + i];
            let qv = u8x4((wv >> sh) & 0x03030303u);
            let xv0 = x4[xi.x + xo + g * 4u + i];
            dq.x = dq.x + dot(qv, xv0);
            sx.x = sx.x + dot(xv0, vec4<f32>(1.0));
            if (nr > 1u) {
                let xv1 = x4[xi.y + xo + g * 4u + i];
                dq.y = dq.y + dot(qv, xv1);
                sx.y = sx.y + dot(xv1, vec4<f32>(1.0));
            }
            if (nr > 2u) {
                let xv2 = x4[xi.z + xo + g * 4u + i];
                dq.z = dq.z + dot(qv, xv2);
                sx.z = sx.z + dot(xv2, vec4<f32>(1.0));
            }
            if (nr > 3u) {
                let xv3 = x4[xi.w + xo + g * 4u + i];
                dq.w = dq.w + dot(qv, xv3);
                sx.w = sx.w + dot(xv3, vec4<f32>(1.0));
            }
        }
        acc = acc + dl * dq - ml * sx;
    }
    return acc;
}
"#;

/// Q3_K (110-byte blocks: `hmask[32]`, `qs[64]`, `scales[12]`, `f16 d`; 2-byte aligned loads): item
/// `j = half * 4 + shift` covers 32 values = two 16-value groups with 6-bit signed scales.
const Q3K_ITEM: &str = r#"
fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {
    let h = j >> 2u;
    let jj = j & 3u;
    let d = load_f16_2b(b + 108u);
    let a0 = load_u32_2b(b + 96u);
    let a1 = load_u32_2b(b + 100u);
    let tmp = load_u32_2b(b + 104u);
    let is0 = h * 8u + jj * 2u;
    let kw = is0 >> 2u;
    let uw = ((select(a0, a1, (kw & 1u) == 1u) >> ((kw >> 1u) * 4u)) & 0x0f0f0f0fu)
        | (((tmp >> (kw * 2u)) & 0x03030303u) << 4u);
    let sw = uw >> ((is0 & 3u) * 8u);
    let qbase = b + 32u + h * 32u;
    let sh = jj * 2u;
    let bi = h * 4u + jj;
    let xo = h * 32u + jj * 8u;
    var acc = vec4<f32>(0.0);
    for (var g: u32 = 0u; g < 2u; g = g + 1u) {
        let dl = d * (f32((sw >> (g * 8u)) & 0xffu) - 32.0);
        var dq = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let wi = g * 4u + i;
            let qw = load_u32_2b(qbase + wi * 4u);
            let hw = load_u32_2b(b + wi * 4u);
            let t = ((qw >> sh) & 0x03030303u) | (((hw >> bi) & 0x01010101u) << 2u);
            let qv = u8x4(t) - vec4<f32>(4.0);
            dq.x = dq.x + dot(qv, x4[xi.x + xo + wi]);
            if (nr > 1u) { dq.y = dq.y + dot(qv, x4[xi.y + xo + wi]); }
            if (nr > 2u) { dq.z = dq.z + dot(qv, x4[xi.z + xo + wi]); }
            if (nr > 3u) { dq.w = dq.w + dot(qv, x4[xi.w + xo + wi]); }
        }
        acc = acc + dl * dq;
    }
    return acc;
}
"#;

const DENSE_HEAD: &str = r#"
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

const MOE_HEAD: &str = r#"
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
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
"#;

const STORE_FN: &str = r#"
fn store4(ob: vec4<u32>, o: u32, nr: u32, r: vec4<f32>) {
    out[ob.x + o] = r.x;
    if (nr > 1u) { out[ob.y + o] = r.y; }
    if (nr > 2u) { out[ob.z + o] = r.z; }
    if (nr > 3u) { out[ob.w + o] = r.w; }
}
"#;

/// Entry-point signature + the shared setup. `@O_UNIT@` is the number of output rows covered by one
/// workgroup index (`1` for tree, [`SG_OUT_PER_WG`] for subgroup kernels).
const DENSE_SETUP: &str = r#"
    let o_lin = (wg.y * params.out_tile_x + wg.x) * @O_UNIT@u;
    let r0 = wg.z * 4u;
    if (o_lin >= params.n_out || r0 >= params.n_rows) {
        return;
    }
    let nr = min(4u, params.n_rows - r0);
    let xs4 = params.n_in / 4u;
    let xo = vec4<u32>(r0 * xs4, (r0 + 1u) * xs4, (r0 + 2u) * xs4, (r0 + 3u) * xs4);
    let ob = vec4<u32>(r0, r0 + 1u, r0 + 2u, r0 + 3u) * params.n_out;
    let exp_off = 0u;
"#;

const MOE_SETUP: &str = r#"
    let o_lin = (wg.y * params.out_tile_x + wg.x) * @O_UNIT@u;
    let g = wg.z;
    if (o_lin >= params.n_out || g >= params.n_groups) {
        return;
    }
    let jb = g * 10u;
    let exp_off = jobs[jb] * params.exp_stride_bytes;
    let nr = jobs[jb + 1u];
    let xs4 = params.n_in / 4u;
    let xo = vec4<u32>(jobs[jb + 2u], jobs[jb + 3u], jobs[jb + 4u], jobs[jb + 5u]) * xs4;
    let ob = vec4<u32>(jobs[jb + 6u], jobs[jb + 7u], jobs[jb + 8u], jobs[jb + 9u]) * params.n_out;
"#;

const TREE_BODY: &str = r#"
    let o = o_lin;
    let tid = lid.x;
    let rb = exp_off + o * n_blk * @BB@u;
    let total = n_blk * @IPB@u;
    var acc = vec4<f32>(0.0);
    var item = tid;
    while (item < total) {
        let sb = item / @IPB@u;
        let j = item % @IPB@u;
        acc = acc + item_dot(rb + sb * @BB@u, j, xo + vec4<u32>(sb * @BE4@u), nr);
        item = item + 64u;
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
        store4(ob, o, nr, smem[0]@ESC@);
    }
}
"#;

/// Zero-barrier subgroup-reduction body shared by the dense / `mul_mat_id` and fused-GLU kernels. One 64-thread
/// workgroup covers [`SG_OUT_PER_WG`] output rows (`@PAIRS@` row pairs of [`SG_ROWS`] rows each); each subgroup owns
/// its own row pair(s) independently (`pr = sgi; pr < @PAIRS@; pr += nsg`), reduces with `subgroupAdd`, and lane 0
/// writes directly -- zero `workgroupBarrier()` and zero workgroup shared memory. Subgroup-size agnostic via
/// `@builtin(subgroup_size)` (SIMD32: 2 subgroups x 1 pair each; wave64: 1 subgroup x 2 pairs; SIMD16: 2 of 4 subgroups
/// active, 1 pair each). `streams` is 1 for a plain matvec and 2 for gate+up.
///
/// Activation rows (`nr <= 4`) are processed one after another with the *single-row* `item_dot1`, never as a
/// 4-wide inlined variant: the multi-row item inlined 8x (4 weight rows x gate/up) made the compiler budget
/// registers for the worst case and cut occupancy 4-5x on NVIDIA (fused gate/up Q4_K 116 -> 620 GB/s once removed).
/// A multi-row call re-streams the same weights from L2 per activation row, which is cheap next to the occupancy loss.
fn sg_body(streams: usize) -> String {
    let sgr = SG_ROWS as usize;
    let mut b = String::new();
    b.push_str(
        "
    let lanes = min(sg_size, 64u);
    let sgi = lidx / lanes;
    let nsg = 64u / lanes;
    let row_bytes = n_blk * @BB@u;
    let total = n_blk * @IPB@u;
    for (var pr = sgi; pr < @PAIRS@u; pr = pr + nsg) {
        let o = o_lin + pr * @SGR@u;
        if (o < params.n_out) {
",
    );
    for r in 0..sgr {
        if r == 0 {
            b.push_str("            let rb0 = @RBBASE@ + o * row_bytes;\n");
        } else {
            b.push_str(&format!(
                "            let o{r} = min(o + {r}u, params.n_out - 1u);\n            let rb{r} = @RBBASE@ + o{r} * row_bytes;\n"
            ));
        }
    }
    b.push_str("            for (var rr = 0u; rr < nr; rr = rr + 1u) {\n                let xr = xo[rr];\n                let obr = ob[rr];\n");
    for r in 0..sgr {
        b.push_str(&format!("                var a{r} = 0.0;\n"));
        if streams == 2 {
            b.push_str(&format!("                var c{r} = 0.0;\n"));
        }
    }
    b.push_str(
        "                var item = lane;
                while (item < total) {
                    let sb = item / @IPB@u;
                    let j = item % @IPB@u;
                    let xi = vec4<u32>(xr + sb * @BE4@u);
                    let sb_off = sb * @BB@u;
",
    );
    for r in 0..sgr {
        b.push_str(&format!("                    a{r} = a{r} + item_dot1(rb{r} + sb_off, j, xi).x;\n"));
        if streams == 2 {
            b.push_str(&format!("                    c{r} = c{r} + item_dot1_b(rb{r} + sb_off, j, xi).x;\n"));
        }
    }
    b.push_str("                    item = item + lanes;\n                }\n");
    for r in 0..sgr {
        b.push_str(&format!("                let t{r} = subgroupAdd(a{r});\n"));
        if streams == 2 {
            b.push_str(&format!("                let u{r} = subgroupAdd(c{r});\n"));
        }
    }
    b.push_str("                if (lane == 0u) {\n");
    for r in 0..sgr {
        let v =
            if streams == 2 { format!("glu_act(vec4<f32>(t{r}), vec4<f32>(u{r})).x") } else { format!("t{r}@ESC@") };
        if r == 0 {
            b.push_str(&format!("                    out[obr + o] = {v};\n"));
        } else {
            b.push_str(&format!("                    if (o + {r}u < params.n_out) {{ out[obr + o + {r}u] = {v}; }}\n"));
        }
    }
    b.push_str("                }\n            }\n        }\n    }\n}\n");
    b
}

const ITEM_DOT_SIG: &str = "fn item_dot(b: u32, j: u32, xi: vec4<u32>, nr: u32) -> vec4<f32> {";

/// Append `item_dot1`: a copy of `item_dot` with the activation-row count fixed to 1 (`let nr = 1u;`). The compiler
/// folds every `nr > k` branch, so the decode (single-row) loop carries no row-count predication and fewer live
/// registers; the multi-row loop keeps the generic function.
fn with_nr1(src: &str) -> String {
    let Some(a) = src.find(ITEM_DOT_SIG) else { return src.to_owned() };
    let Some(end) = src[a..].find("\n}\n").map(|e| a + e + 3) else { return src.to_owned() };
    let one = src[a..end]
        .replace(ITEM_DOT_SIG, "fn item_dot1(b: u32, j: u32, xi: vec4<u32>) -> vec4<f32> {\n    let nr = 1u;");
    format!("{}{}{}", &src[..end], one, &src[end..])
}

/// Shared helper functions; `vec4`-weight kinds skip the `w_u32` byte loaders (that binding does not exist).
fn helpers_for(kind: QKind) -> &'static str {
    if kind.vec4_weights() {
        &HELPERS[HELPERS.find("fn sext_i8").unwrap_or(0)..]
    } else {
        HELPERS
    }
}

/// Generate a dense `matvec` or grouped `mul_mat_id` kernel (entry point `main`).
pub(crate) fn matvec_wgsl(kind: QKind, layout: Layout, reduce: Reduce) -> String {
    crate::shaders::inject_table_init(dev_override(
        &format!("{kind:?}_{layout:?}_{reduce:?}"),
        matvec_wgsl_gen(kind, layout, reduce),
    ))
}

/// Kernel-tuning hook: `TLLM_WGSL_DUMP_DIR` writes every generated kernel as `<name>.wgsl`; `TLLM_WGSL_OVERRIDE_DIR`
/// substitutes a hand-edited `<name>.wgsl` so a variant can be timed without rebuilding.
fn dev_override(name: &str, generated: String) -> String {
    if let Some(dir) = std::env::var_os("TLLM_WGSL_DUMP_DIR") {
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{name}.wgsl")), &generated);
    }
    if let Some(dir) = std::env::var_os("TLLM_WGSL_OVERRIDE_DIR") {
        if let Ok(src) = std::fs::read_to_string(std::path::Path::new(&dir).join(format!("{name}.wgsl"))) {
            return src;
        }
    }
    generated
}

fn matvec_wgsl_gen(kind: QKind, layout: Layout, reduce: Reduce) -> String {
    let (be, bb, ipb) = kind.geom();
    let mut s = String::new();
    let head = match layout {
        Layout::Dense => DENSE_HEAD,
        Layout::Moe => MOE_HEAD,
    };
    if kind.vec4_weights() {
        s.push_str(&head.replace("w_u32: array<u32>", "w4: array<vec4<u32>>"));
    } else {
        s.push_str(head);
    }
    if reduce == Reduce::Tree {
        s.push_str("\nvar<workgroup> smem: array<vec4<f32>, 64>;\n");
    }
    s.push_str(helpers_for(kind));
    if matches!(kind, QKind::NVFP4 | QKind::MXFP4) {
        s.push_str(NVFP4_HELPERS);
    }
    if kind == QKind::FP8 {
        s.push_str(FP8_HELPERS);
    }
    if kind == QKind::TQ1_0 {
        s.push_str(TQ1_HELPERS);
    }
    if kind == QKind::IQ3S {
        crate::shaders::wgsl_u32_table(&mut s, "iq3s_grid", &tllm_core::iq_grids::IQ3S_GRID);
    }
    s.push_str(STORE_FN);
    s.push_str(&with_nr1(kind.item_src()));
    // Per-expert output multiplier: an F32 right after the expert's `n_out` rows.
    let (esc_def, esc_use) = if kind.has_expert_scale() && layout == Layout::Moe {
        ("    let esc = bitcast<f32>(w_u32[(exp_off + params.n_out * n_blk * @BB@u) >> 2u]);\n", " * esc")
    } else {
        ("", "")
    };
    let setup = match layout {
        Layout::Dense => DENSE_SETUP,
        Layout::Moe => MOE_SETUP,
    };
    match reduce {
        Reduce::Tree => {
            s.push_str(
                "\n@compute @workgroup_size(64, 1, 1)\nfn main(\n    @builtin(workgroup_id) wg: vec3<u32>,\n    \
                 @builtin(local_invocation_id) lid: vec3<u32>,\n) {",
            );
            s.push_str(&setup.replace("@O_UNIT@", "1"));
            s.push_str("    let n_blk = params.n_in / @BE@u;\n");
            s.push_str(esc_def);
            s.push_str(TREE_BODY);
        }
        Reduce::Subgroup => {
            s.push_str(
                "\n@compute @workgroup_size(64, 1, 1)\nfn main(\n    @builtin(workgroup_id) wg: vec3<u32>,\n    \
                 @builtin(local_invocation_index) lidx: u32,\n    @builtin(subgroup_size) sg_size: u32,\n    \
                 @builtin(subgroup_invocation_id) lane: u32,\n) {",
            );
            s.push_str(&setup.replace("@O_UNIT@", &SG_OUT_PER_WG.to_string()));
            s.push_str("    let n_blk = params.n_in / @BE@u;\n");
            s.push_str(esc_def);
            s.push_str(&sg_body(1).replace("@RBBASE@", "exp_off"));
        }
    }
    s.replace("@ESC@", esc_use)
        .replace("@BE4@", &(be / 4).to_string())
        .replace("@BE@", &be.to_string())
        .replace("@BB@", &bb.to_string())
        .replace("@IPB@", &ipb.to_string())
        .replace("@PAIRS@", &(SG_OUT_PER_WG / SG_ROWS).to_string())
        .replace("@SGR@", &SG_ROWS.to_string())
}
const SMALL_MV_HEAD: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    w_off: u32,
    og: u32,
    add: u32,
    scale: f32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> tab: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> red: array<vec4<f32>, 64>;
"#;

const SMALL_MV_BODY: &str = r#"
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x & 31u;
    let o = wg.x * 2u + (lid.x >> 5u);
    let valid = o < params.n_out;
    let nr = min(4u, params.n_rows);
    let n_blk = params.n_in / @BE@u;
    let total = n_blk * @IPB@u;
    let xs4 = params.n_in / 4u;
    let xo = vec4<u32>(0u, xs4, 2u * xs4, 3u * xs4);
    var acc = vec4<f32>(0.0);
    if (valid) {
        let rb = (params.w_off << 2u) + o * n_blk * @BB@u;
        var item = lane;
        while (item < total) {
            let sb = item / @IPB@u;
            let j = item % @IPB@u;
            acc = acc + item_dot(rb + sb * @BB@u, j, xo + vec4<u32>(sb * @BE4@u), nr);
            item = item + 32u;
        }
    }
    red[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            red[lid.x] = red[lid.x] + red[lid.x + s];
        }
        workgroupBarrier();
    }
    if (lane == 0u && valid) {
        var g = params.scale;
        if (params.og != 0xffffffffu) {
            g = g * tab[params.og + o];
        }
        let r = red[lid.x] * g;
        for (var i: u32 = 0u; i < nr; i = i + 1u) {
            var v = r[i];
            if (params.add != 0u) {
                v = v + out[i * params.n_out + o];
            }
            out[i * params.n_out + o] = v;
        }
    }
}
"#;

/// Decode-sized (`rows <= 4`) matvec for the small, latency-bound projections of Dory2.0 (loop adapters): two output
/// rows per 64-thread workgroup (32 lanes each) so even a 256-row matrix fills the GPU, with the elementwise epilogue
/// `out = (add ? out : 0) + scale * dot * (og == NONE ? 1 : tab[og + o])` fused in. Generated from the same
/// per-type `item_dot` routines as [`matvec_wgsl`], so it covers every quant type those cover.
pub(crate) fn small_matvec_wgsl(kind: QKind) -> String {
    crate::shaders::inject_table_init(small_matvec_wgsl_raw(kind))
}

fn small_matvec_wgsl_raw(kind: QKind) -> String {
    let (be, bb, ipb) = kind.geom();
    let mut s = String::from(SMALL_MV_HEAD);
    s.push_str(HELPERS);
    if matches!(kind, QKind::NVFP4 | QKind::MXFP4) {
        s.push_str(NVFP4_HELPERS);
    }
    if kind == QKind::FP8 {
        s.push_str(FP8_HELPERS);
    }
    if kind == QKind::TQ1_0 {
        s.push_str(TQ1_HELPERS);
    }
    if kind == QKind::IQ3S {
        crate::shaders::wgsl_u32_table(&mut s, "iq3s_grid", &tllm_core::iq_grids::IQ3S_GRID);
    }
    s.push_str(kind.item_src_u32());
    s.push_str(SMALL_MV_BODY);
    s.replace("@BE4@", &(be / 4).to_string())
        .replace("@BE@", &be.to_string())
        .replace("@BB@", &bb.to_string())
        .replace("@IPB@", &ipb.to_string())
}

impl QKind {
    /// Generated-kernel kind for `ty` when a row of `n_in` weights is a whole number of blocks and
    /// (for the dense float types) the coalesced 32-wide kernels apply.
    pub(crate) fn from_ggml(ty: tllm_gguf::GgmlType, n_in: usize) -> Option<Self> {
        use tllm_gguf::GgmlType as T;
        let k = match ty {
            T::Q2_0 => QKind::Q2_0,
            T::Q4_0 => QKind::Q4_0,
            T::Q4_1 => QKind::Q4_1,
            T::Q5_0 => QKind::Q5_0,
            T::Q5_1 => QKind::Q5_1,
            T::MXFP4 => QKind::MXFP4,
            T::Q2K => QKind::Q2K,
            T::Q3K => QKind::Q3K,
            T::Q4K => QKind::Q4K,
            T::Q5K => QKind::Q5K,
            T::Q6K => QKind::Q6K,
            T::Q8_0 => QKind::Q8_0,
            T::IQ3S => QKind::IQ3S,
            T::BF16 => QKind::BF16,
            T::F16 => QKind::F16,
            T::F32 => QKind::F32,
            T::NVFP4 => QKind::NVFP4,
            T::Q8K => QKind::Q8K,
            T::TQ1_0 => QKind::TQ1_0,
            T::TQ2_0 => QKind::TQ2_0,
            T::Q1_0 => QKind::Q1_0,
            T::FP8E4M3 => QKind::FP8,
            _ => return None,
        };
        let (be, _, _) = k.geom();
        n_in.is_multiple_of(be as usize).then_some(k)
    }
}

/// Gated activation of the fused gate/up matvec (`Params::act`).
pub(crate) const GLU_SILU: u32 = 0;
pub(crate) const GLU_GELU: u32 = 1;
/// Ripple clamped SwiGLU: `silu(min(g, c)) * clamp(u, -c, c)` with `c = Params::clamp`.
pub(crate) const GLU_SILU_CLAMP: u32 = 2;

/// Replace every `arr[idx]` in `src` with `new_arr[off + (idx)]`.
fn patch_weight_index(src: &str, arr: &str, new_arr: &str, off: &str) -> String {
    let b = src.as_bytes();
    let pat = format!("{arr}[");
    let mut out = String::with_capacity(src.len() + 64);
    let mut i = 0;
    while i < src.len() {
        let boundary = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        if boundary && src[i..].starts_with(&pat) {
            let open = i + arr.len();
            let mut depth = 0usize;
            let mut close = open;
            for (k, &c) in b.iter().enumerate().skip(open) {
                match c {
                    b'[' => depth += 1,
                    b']' => {
                        depth -= 1;
                        if depth == 0 {
                            close = k;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            out.push_str(&format!("{new_arr}[{off} + ({})]", &src[open + 1..close]));
            i = close + 1;
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

/// Rename every function defined in `src` (`fn name(`) to `name_b` at all of its uses.
fn rename_fns(src: &str) -> String {
    let mut names = std::collections::HashSet::new();
    let mut rest = src;
    while let Some(p) = rest.find("fn ") {
        let tail = &rest[p + 3..];
        let end = tail.find('(').unwrap_or(0);
        names.insert(tail[..end].trim().to_owned());
        rest = &tail[end..];
    }
    let mut out = String::with_capacity(src.len() + 256);
    let mut ident = String::new();
    let flush = |ident: &mut String, out: &mut String| {
        if names.contains(ident.as_str()) {
            out.push_str(ident);
            out.push_str("_b");
        } else {
            out.push_str(ident);
        }
        ident.clear();
    };
    for c in src.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            ident.push(c);
        } else {
            flush(&mut ident, &mut out);
            out.push(c);
        }
    }
    flush(&mut ident, &mut out);
    out
}

const GLU_HEAD: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    out_tile_x: u32,
    w_off: u32,
    w2_off: u32,
    act: u32,
    clamp_c: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> w2_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
"#;

const GLU_ACT_FN: &str = r#"
fn glu_act(g: vec4<f32>, u: vec4<f32>) -> vec4<f32> {
    if (params.act == 1u) {
        let inner = clamp(0.7978845608 * (g + 0.044715 * g * g * g), vec4<f32>(-15.0), vec4<f32>(15.0));
        return 0.5 * g * (1.0 + tanh(inner)) * u;
    }
    if (params.act == 2u) {
        let c = params.clamp_c;
        let gc = min(g, vec4<f32>(c));
        return gc / (1.0 + exp(-gc)) * clamp(u, vec4<f32>(-c), vec4<f32>(c));
    }
    return g / (1.0 + exp(-g)) * u;
}
"#;

const GLU_TREE_BODY: &str = r#"
    let o = o_lin;
    let tid = lid.x;
    let rb = o * n_blk * @BB@u;
    let total = n_blk * @IPB@u;
    var ag = vec4<f32>(0.0);
    var au = vec4<f32>(0.0);
    var item = tid;
    while (item < total) {
        let sb = item / @IPB@u;
        let j = item % @IPB@u;
        let xi = xo + vec4<u32>(sb * @BE4@u);
        ag = ag + item_dot(rb + sb * @BB@u, j, xi, nr);
        au = au + item_dot_b(rb + sb * @BB@u, j, xi, nr);
        item = item + 64u;
    }
    smem_g[tid] = ag;
    smem_u[tid] = au;
    workgroupBarrier();
    var s: u32 = 32u;
    while (s > 0u) {
        if (tid < s) {
            smem_g[tid] = smem_g[tid] + smem_g[tid + s];
            smem_u[tid] = smem_u[tid] + smem_u[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        store4(ob, o, nr, glu_act(smem_g[0], smem_u[0]));
    }
}
"#;

/// Fused `act(gate(x)) * up(x)` decode matvec (llama.cpp's fused gate/up `mul_mv`; the server's GeGLU
/// epilogue): two weight bindings of the same quant type read in one pass, one output. Bindings:
/// `(params, x4, gate_w, up_w, out)`. The weight offsets are applied by this generator (`w_off` /
/// `w2_off`), so it must not go through [`crate::wview::patch_weight_wgsl`].
pub(crate) fn glu_matvec_wgsl(kind: QKind, reduce: Reduce) -> String {
    crate::shaders::inject_table_init(dev_override(
        &format!("{kind:?}_Glu_{reduce:?}"),
        glu_matvec_wgsl_gen(kind, reduce, Layout::Dense),
    ))
}

/// Grouped (`mul_mat_id`) flavour of [`glu_matvec_wgsl`]: gate and up expert banks of the same shape and type are read
/// in one pass per job, writing `act(gate(x)) * up(x)` (subgroup reduction only). Bindings:
/// `(params, x4, gate_bank, up_bank, jobs, out)`.
pub(crate) fn glu_moe_wgsl(kind: QKind) -> String {
    crate::shaders::inject_table_init(dev_override(
        &format!("{kind:?}_GluMoe"),
        glu_matvec_wgsl_gen(kind, Reduce::Subgroup, Layout::Moe),
    ))
}

const GLU_MOE_HEAD: &str = r#"
struct Params {
    n_in: u32,
    n_out: u32,
    n_groups: u32,
    out_tile_x: u32,
    exp_stride_bytes: u32,
    w_off: u32,
    w2_off: u32,
    act: u32,
    clamp_c: f32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> w2_u32: array<u32>;
@group(0) @binding(4) var<storage, read> jobs: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
"#;

fn glu_matvec_wgsl_gen(kind: QKind, reduce: Reduce, layout: Layout) -> String {
    let (be, bb, ipb) = kind.geom();
    let mut s = String::new();
    let glu_head = if layout == Layout::Moe { GLU_MOE_HEAD } else { GLU_HEAD };
    if kind.vec4_weights() {
        s.push_str(
            &glu_head
                .replace("w_u32: array<u32>", "w4: array<vec4<u32>>")
                .replace("w2_u32: array<u32>", "w24: array<vec4<u32>>"),
        );
    } else {
        s.push_str(glu_head);
    }
    if reduce == Reduce::Tree {
        s.push_str("\nvar<workgroup> smem_g: array<vec4<f32>, 64>;\nvar<workgroup> smem_u: array<vec4<f32>, 64>;\n");
    }
    if matches!(kind, QKind::NVFP4 | QKind::MXFP4) {
        s.push_str(NVFP4_HELPERS);
    }
    if kind == QKind::FP8 {
        s.push_str(FP8_HELPERS);
    }
    if kind == QKind::TQ1_0 {
        s.push_str(TQ1_HELPERS);
    }
    if kind == QKind::IQ3S {
        crate::shaders::wgsl_u32_table(&mut s, "iq3s_grid", &tllm_core::iq_grids::IQ3S_GRID);
    }
    s.push_str(STORE_FN);
    s.push_str(GLU_ACT_FN);
    let wdep = format!("{}{}", helpers_for(kind), with_nr1(kind.item_src()));
    if kind.vec4_weights() {
        s.push_str(&patch_weight_index(&wdep, "w4", "w4", "(params.w_off >> 2u)"));
        s.push_str(&patch_weight_index(&rename_fns(&wdep), "w4", "w24", "(params.w2_off >> 2u)"));
    } else {
        s.push_str(&patch_weight_index(&wdep, "w_u32", "w_u32", "params.w_off"));
        s.push_str(&patch_weight_index(&rename_fns(&wdep), "w_u32", "w2_u32", "params.w2_off"));
    }
    let setup = if layout == Layout::Moe { MOE_SETUP } else { DENSE_SETUP };
    match reduce {
        Reduce::Tree => {
            assert!(layout == Layout::Dense, "grouped GLU is subgroup-only");
            s.push_str(
                "\n@compute @workgroup_size(64, 1, 1)\nfn main(\n    @builtin(workgroup_id) wg: vec3<u32>,\n    \
                 @builtin(local_invocation_id) lid: vec3<u32>,\n) {",
            );
            s.push_str(&setup.replace("@O_UNIT@", "1"));
            s.push_str("    let n_blk = params.n_in / @BE@u;\n");
            s.push_str(GLU_TREE_BODY);
        }
        Reduce::Subgroup => {
            s.push_str(
                "\n@compute @workgroup_size(64, 1, 1)\nfn main(\n    @builtin(workgroup_id) wg: vec3<u32>,\n    \
                 @builtin(local_invocation_index) lidx: u32,\n    @builtin(subgroup_size) sg_size: u32,\n    \
                 @builtin(subgroup_invocation_id) lane: u32,\n) {",
            );
            s.push_str(&setup.replace("@O_UNIT@", &SG_OUT_PER_WG.to_string()));
            s.push_str("    let n_blk = params.n_in / @BE@u;\n");
            s.push_str(&sg_body(2).replace("@RBBASE@", if layout == Layout::Moe { "exp_off" } else { "0u" }));
        }
    }
    s.replace("@BE4@", &(be / 4).to_string())
        .replace("@BE@", &be.to_string())
        .replace("@BB@", &bb.to_string())
        .replace("@IPB@", &ipb.to_string())
        .replace("@PAIRS@", &(SG_OUT_PER_WG / SG_ROWS).to_string())
        .replace("@SGR@", &SG_ROWS.to_string())
}

/// `(row bytes per block, dequant snippet)` of the K-quant / NVFP4 GEMM: the snippet decodes the 8 weights at
/// `k0 + lane * 8` of the row at `row_b` (bytes) into `sb[bdst .. bdst + 8]`.
pub(crate) fn gemm_dequant(kind: QKind) -> (u32, &'static str) {
    match kind {
        QKind::Q2K => (
            84u32,
            r#"            let sb_i = k0 >> 8u;
            let j = (k0 >> 5u) & 7u;
            let h = j >> 2u;
            let jj = j & 3u;
            let bw = (row_b + sb_i * 84u) >> 2u;
            let dm = unpack2x16float(w_u32[bw + 20u]);
            let is_ = h * 8u + jj * 2u + (lane >> 1u);
            let sc = (w_u32[bw + (is_ >> 2u)] >> ((is_ & 3u) * 8u)) & 0xffu;
            let dl = dm.x * f32(sc & 15u);
            let ml = dm.y * f32(sc >> 4u);
            let qb = bw + 4u + h * 8u + lane * 2u;
            let n0 = (w_u32[qb] >> (jj * 2u)) & 0x03030303u;
            let n1 = (w_u32[qb + 1u] >> (jj * 2u)) & 0x03030303u;
            sb[bdst] = dl * f32(n0 & 0xffu) - ml;
            sb[bdst + 1u] = dl * f32((n0 >> 8u) & 0xffu) - ml;
            sb[bdst + 2u] = dl * f32((n0 >> 16u) & 0xffu) - ml;
            sb[bdst + 3u] = dl * f32(n0 >> 24u) - ml;
            sb[bdst + 4u] = dl * f32(n1 & 0xffu) - ml;
            sb[bdst + 5u] = dl * f32((n1 >> 8u) & 0xffu) - ml;
            sb[bdst + 6u] = dl * f32((n1 >> 16u) & 0xffu) - ml;
            sb[bdst + 7u] = dl * f32(n1 >> 24u) - ml;
"#,
        ),
        QKind::Q3K => (
            110u32,
            r#"            let sb_i = k0 >> 8u;
            let j = (k0 >> 5u) & 7u;
            let h = j >> 2u;
            let jj = j & 3u;
            let b_off = row_b + sb_i * 110u;
            let d = load_f16_2b(b_off + 108u);
            let a0 = load_u32_2b(b_off + 96u);
            let a1 = load_u32_2b(b_off + 100u);
            let tmp = load_u32_2b(b_off + 104u);
            let is_ = h * 8u + jj * 2u + (lane >> 1u);
            let kw = is_ >> 2u;
            let uw = ((select(a0, a1, (kw & 1u) == 1u) >> ((kw >> 1u) * 4u)) & 0x0f0f0f0fu)
                | (((tmp >> (kw * 2u)) & 0x03030303u) << 4u);
            let dl = d * (f32((uw >> ((is_ & 3u) * 8u)) & 0xffu) - 32.0);
            let qo = b_off + 32u + h * 32u + lane * 8u;
            let ho = b_off + lane * 8u;
            let bi = h * 4u + jj;
            let t0 = ((load_u32_2b(qo) >> (jj * 2u)) & 0x03030303u) | (((load_u32_2b(ho) >> bi) & 0x01010101u) << 2u);
            let t1 = ((load_u32_2b(qo + 4u) >> (jj * 2u)) & 0x03030303u)
                | (((load_u32_2b(ho + 4u) >> bi) & 0x01010101u) << 2u);
            sb[bdst] = dl * (f32(t0 & 0xffu) - 4.0);
            sb[bdst + 1u] = dl * (f32((t0 >> 8u) & 0xffu) - 4.0);
            sb[bdst + 2u] = dl * (f32((t0 >> 16u) & 0xffu) - 4.0);
            sb[bdst + 3u] = dl * (f32(t0 >> 24u) - 4.0);
            sb[bdst + 4u] = dl * (f32(t1 & 0xffu) - 4.0);
            sb[bdst + 5u] = dl * (f32((t1 >> 8u) & 0xffu) - 4.0);
            sb[bdst + 6u] = dl * (f32((t1 >> 16u) & 0xffu) - 4.0);
            sb[bdst + 7u] = dl * (f32(t1 >> 24u) - 4.0);
"#,
        ),
        QKind::NVFP4 => (
            36u32,
            // `k0` is a multiple of 32: half a 64-weight block = two 16-weight sub-blocks; lane `l` covers
            // 8 weights = the low (even lane) or high (odd lane) nibbles of one sub-block's 8 bytes.
            r#"            let sb_i = k0 >> 6u;
            let hf = (k0 >> 5u) & 1u;
            let bw = (row_b + sb_i * 36u) >> 2u;
            let sidx = hf * 2u + (lane >> 1u);
            let dl = nvfp4_scale((w_u32[bw] >> (sidx * 8u)) & 0xffu);
            let qw = bw + 1u + sidx * 2u;
            let nsh = (lane & 1u) * 4u;
            let n0 = (w_u32[qw] >> nsh) & 0x0f0f0f0fu;
            let n1 = (w_u32[qw + 1u] >> nsh) & 0x0f0f0f0fu;
            let v0 = nvfp4_kv4(n0) * dl;
            let v1 = nvfp4_kv4(n1) * dl;
            sb[bdst] = v0.x; sb[bdst + 1u] = v0.y; sb[bdst + 2u] = v0.z; sb[bdst + 3u] = v0.w;
            sb[bdst + 4u] = v1.x; sb[bdst + 5u] = v1.y; sb[bdst + 6u] = v1.z; sb[bdst + 7u] = v1.w;
"#,
        ),
        _ => unreachable!("gemm_wgsl only generates Q2_K / Q3_K / NVFP4"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::iq_test_util::*;
    use crate::shaders::{has_wgsl_matvec_for, upload_packed_weight, WgpuComputePipelines, GEMM_MIN_ROWS};
    use tllm_gguf::GgmlType;

    const ALL: [QKind; 17] = [
        QKind::Q2_0,
        QKind::Q4_0,
        QKind::Q4_1,
        QKind::Q5_0,
        QKind::Q5_1,
        QKind::MXFP4,
        QKind::Q2K,
        QKind::Q3K,
        QKind::Q4K,
        QKind::Q5K,
        QKind::Q6K,
        QKind::Q8_0,
        QKind::IQ3S,
        QKind::BF16,
        QKind::F16,
        QKind::F32,
        QKind::NVFP4,
    ];

    fn validate(name: &str, src: &str, subgroups: bool) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
        let mut v = if subgroups {
            let mut v = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SUBGROUP | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            );
            v.subgroup_stages(naga::valid::ShaderStages::COMPUTE)
                .subgroup_operations(naga::valid::SubgroupOperationSet::all());
            v
        } else {
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
        };
        v.validate(&module).unwrap_or_else(|e| panic!("WGSL validation failed for {name}:\n{e:#?}"));
    }

    #[test]
    fn generated_kquant_kernels_parse_and_validate_with_naga() {
        for kind in ALL {
            for layout in [Layout::Dense, Layout::Moe] {
                let tree = matvec_wgsl(kind, layout, Reduce::Tree);
                validate(&format!("{kind:?}/{layout:?}/tree"), &tree, false);
                let sg = matvec_wgsl(kind, layout, Reduce::Subgroup);
                validate(&format!("{kind:?}/{layout:?}/subgroup"), &sg, true);
                assert!(sg.contains("subgroupAdd") && !tree.contains("subgroupAdd"));
                assert!(!sg.contains("sg_part"), "{kind:?}/{layout:?}/subgroup must not allocate sg_part");
                // Zero workgroup barriers in the subgroup reduction; only a one-time shared-table fill may barrier.
                let init_barriers = usize::from(sg.contains("_init(tid"));
                assert_eq!(sg.matches("workgroupBarrier").count(), init_barriers);
            }
        }
        // GLU subgroup kernels are also zero-barrier and free of sg_part / sg_part_u.
        for kind in ALL {
            let glu = glu_matvec_wgsl(kind, Reduce::Subgroup);
            validate(&format!("{kind:?}/glu/subgroup"), &glu, true);
            assert!(glu.contains("subgroupAdd"));
            assert!(!glu.contains("sg_part"));
            let init_barriers = usize::from(glu.contains("_init(tid"));
            assert_eq!(glu.matches("workgroupBarrier").count(), init_barriers);
        }
        // q4_moe subgroup and tree fallback kernels both validate cleanly with naga.
        for t in [4u32, 8, 16, 32, 64] {
            for (kg, ku) in [(QKind::Q3K, Some(QKind::Q3K)), (QKind::Q2K, Some(QKind::Q3K)), (QKind::Q4K, None)] {
                let fb = q4_moe_decode_wgsl(kg, ku, t);
                validate(&format!("q4_moe/{kg:?}/{ku:?}/T{t}/tree"), &fb, false);
                assert!(!fb.contains("subgroupAdd") && !fb.contains("subgroupShuffleDown"));
                let sg = q4_moe_decode_wgsl_with(kg, ku, t, true);
                validate(&format!("q4_moe/{kg:?}/{ku:?}/T{t}/sg"), &sg, true);
                assert!(sg.contains("subgroupAdd"));
            }
        }
        for ty in crate::gemm_shaders::GEMM_TYPES {
            validate(&format!("GEMM {ty:?}"), &crate::gemm_shaders::gemm_wgsl_for(ty), false);
        }
        use crate::shaders::IqKind;
        for kind in [
            IqKind::Iq2Xxs,
            IqKind::Iq2Xs,
            IqKind::Iq2S,
            IqKind::Iq3Xxs,
            IqKind::Iq1S,
            IqKind::Iq1M,
            IqKind::Iq4Nl,
            IqKind::Iq4Xs,
        ] {
            for moe in [false, true] {
                let sg = crate::shaders::iq_kernel_sg_wgsl(kind, moe);
                validate(&format!("{kind:?}/moe={moe}/subgroup"), &sg, true);
                assert!(sg.contains("subgroupAdd"));
                assert!(
                    !sg.contains("workgroupBarrier") || sg.contains("_init(tid"),
                    "only the one-time shared-table fill may barrier"
                );
            }
        }
    }

    /// Dense decode matvec (1..=17 activation rows -> matvec and tiled GEMM paths) for every
    /// K-quant / Q8_0 type, with the tree kernels and the subgroup kernels, vs CPU dequant + dot.
    #[test]
    fn kquant_dense_matmul_matches_cpu_tree_and_subgroup() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let has_sg = device.features().contains(wgpu::Features::SUBGROUP);
        eprintln!("device has SUBGROUP: {has_sg}");
        let (n_in, n_out) = (768usize, 37usize);
        let mut seed = 0x5eed_0001u64;
        for use_sg in [false, true] {
            if use_sg && !has_sg {
                continue;
            }
            let pipes = WgpuComputePipelines::compile_with(&device, use_sg);
            assert_eq!(pipes.sg.is_some(), use_sg);
            for ty in KQUANT_TYPES {
                assert!(has_wgsl_matvec_for(ty, n_in));
                let row_bytes = ty.bytes_for(n_in as u64);
                let mut w = Vec::new();
                for _ in 0..n_out {
                    w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
                }
                let buf = upload_at_offset(&device, &format!("kq_{ty:?}"), &w, 352);
                let mut max_rel = 0.0f32;
                for n_rows in [1usize, 2, 3, 4, 5, GEMM_MIN_ROWS, 17] {
                    let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
                    let gpu = pipes.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, n_rows).unwrap();
                    assert_eq!(gpu.len(), n_rows * n_out);
                    let mut deq = vec![0.0f32; n_in];
                    for o in 0..n_out {
                        tllm_core::ops::dequant_gguf_row(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq).unwrap();
                        for r in 0..n_rows {
                            let xr = &x[r * n_in..(r + 1) * n_in];
                            let cpu: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                            let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                            let g = gpu[r * n_out + o];
                            let e = rel_err(g, cpu, scale);
                            max_rel = max_rel.max(e);
                            assert!(
                                e <= 1e-3,
                                "{ty:?} sg={use_sg} rows={n_rows} r={r} o={o}: gpu={g} cpu={cpu} rel={e}"
                            );
                        }
                    }
                }
                eprintln!("kquant dense {ty:?} sg={use_sg}: max rel err {max_rel:e}");
            }
        }
    }

    /// NVFP4 GEMM at real model widths (Dory2.0: 3072 / 12288 inputs, 21 rows) vs CPU dequant + dot.
    #[test]
    fn nvfp4_gemm_real_widths_match_cpu() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pipes = WgpuComputePipelines::compile_with(&device, false);
        let mut seed = 0x5eed_0002u64;
        let ty = GgmlType::NVFP4;
        for (n_in, n_out, n_rows) in [(3072usize, 96usize, 21usize), (3072, 3072, 21), (12288, 256, 9), (256, 3072, 21)]
        {
            let row_bytes = ty.bytes_for(n_in as u64);
            let mut w = Vec::new();
            for _ in 0..n_out {
                w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
            }
            let buf = upload_packed_weight(&device, "nvfp4_real", &w);
            let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
            let gpu = pipes.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, n_rows).unwrap();
            let mut deq = vec![0.0f32; n_in];
            for o in (0..n_out).step_by(7) {
                tllm_core::ops::dequant_gguf_row(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq).unwrap();
                for r in 0..n_rows {
                    let xr = &x[r * n_in..(r + 1) * n_in];
                    let cpu: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                    let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                    let e = rel_err(gpu[r * n_out + o], cpu, scale);
                    assert!(e <= 1e-3, "n_in={n_in} n_out={n_out} rows={n_rows} r={r} o={o}: rel={e}");
                }
            }
        }
    }

    #[test]
    fn nvfp4_alignment_gate() {
        assert!(has_wgsl_matvec_for(GgmlType::NVFP4, 2304));
        assert!(has_wgsl_matvec_for(GgmlType::NVFP4, 1152));
        assert!(!has_wgsl_matvec_for(GgmlType::NVFP4, 96));
        assert!(crate::gpu_decode::check_kquant_align(GgmlType::NVFP4, 1152));
        assert!(!crate::gpu_decode::check_kquant_align(GgmlType::NVFP4, 96));
    }

    #[test]
    fn q2k_q3k_alignment_gate() {
        assert!(has_wgsl_matvec_for(GgmlType::Q2K, 512));
        assert!(has_wgsl_matvec_for(GgmlType::Q3K, 256));
        assert!(!has_wgsl_matvec_for(GgmlType::Q2K, 288));
        assert!(!has_wgsl_matvec_for(GgmlType::Q3K, 128));
    }
}
