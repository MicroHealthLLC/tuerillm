//! Multi-token (`nt = 1..=8`) `Q8_K` AVX2+FMA+F16C(+BMI2) CPU MoE kernels over compact
//! native GGUF bytes, with safe scalar fallback on non-x86_64 or pre-AVX2 hosts.
//!
//! Ported from upstream MIT-licensed `tandem.cpp` (`src/llama-moe-iq.h`, `src/llama-moe-kq.h`)
//! and `basalt` (`src/kernels/cpu/{iq1_avx2_rows.inc, iq_avx2.cpp, kq_avx2_kquants.inc}`):
//! - Each 32-value weight chunk is decoded **once** and applied across all `nt` active tokens
//!   via `_mm256_maddubs_epi16` + `_mm256_madd_epi16`.
//! - Covers `IQ1_S` (50 B/256), `IQ1_M` (56 B/256), `IQ2_XXS` (66 B/256), `IQ2_XS` (74 B/256),
//!   `IQ2_S` (82 B/256), `Q2_K` (84 B/256), and `Q4_K` (144 B/256).
//! - Fused row-tiled `cpu_moe_expert_native` & multi-rank `cpu_moe_batch_native` compute
//!   `gate` + `up` + activation + `Q8_K` quantization of `mid` in 256-row L1-resident tiles,
//!   followed by lock-free `down` projection + weighted accumulation into rank output partials.

use anyhow::{bail, Result};
use tllm_gguf::GgmlType;

use crate::unified_moe::{cpu_swiglu_inplace, moe_cpu_threads, CpuMoePool};

/// Super-block element count shared by `Q8_K` and all K-quant / I-quant formats.
pub const QK_K: usize = 256;

/// Maximum tokens per SIMD weight-decode pass (`nt = 1..=8`).
pub const MAX_TILE_TOKENS: usize = 8;

const IQ1S_DELTA: f32 = 0.125;
const IQ1M_DELTA: f32 = 0.125;
const IQ2_FACTOR: f32 = 0.125;
const IQ3_XXS_FACTOR: f32 = 0.25;
const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// `block_q8_K` matching `ggml` bit-for-bit (`292` bytes for `256` activations).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

impl Default for BlockQ8K {
    #[inline]
    fn default() -> Self {
        Self { d: 0.0, qs: [0i8; QK_K], bsums: [0i16; QK_K / 16] }
    }
}

/// FFN activation applied between `(gate, up)` and `down` on CPU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CpuActivation {
    /// Standard SwiGLU (`cpu_swiglu_inplace`: pre-SiLU clamp when `limit != 0`).
    Silu { limit: f32 },
    /// Ling-3.3 SwiGLU (`ling_swiglu_f32`: post-SiLU `.min(limit)` when `limit > 1e-6`).
    LingSilu { limit: f32 },
    /// MiniMax-M3.1 SwiGLU-OAI (`minimax_swiglu_oai_f32`: `alpha=1.702, limit=7.0, up + 1.0`).
    SwigluOai { alpha: f32, limit: f32 },
    /// Squared ReLU (`relu(g)^2 * u`, or `relu(u)^2` when `gate` is absent).
    Relu2,
    /// Tanh-approx GeGLU (`gelu_tanh(g) * u`).
    Geglu,
}

impl CpuActivation {
    /// Apply this activation in-place into `gate` (reading `up`).
    #[inline]
    pub fn apply_inplace(self, gate: &mut [f32], up: &[f32]) {
        debug_assert_eq!(gate.len(), up.len());
        match self {
            Self::Silu { limit } => cpu_swiglu_inplace(gate, up, limit),
            Self::LingSilu { limit } => {
                if limit > 1e-6 {
                    let lo = -limit;
                    for (g, &u) in gate.iter_mut().zip(up.iter()) {
                        let a = (*g / (1.0 + (-*g).exp())).min(limit);
                        let uv = u.clamp(lo, limit);
                        *g = a * uv;
                    }
                } else {
                    cpu_swiglu_inplace(gate, up, limit);
                }
            }
            Self::SwigluOai { alpha, limit } => {
                let clamp = limit > 0.0;
                let lo = -limit;
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    let gv = if clamp { (*g).min(limit) } else { *g };
                    let uv = if clamp { u.clamp(lo, limit) } else { u };
                    let sig = 1.0 / (1.0 + (-alpha * gv).exp());
                    *g = (gv * sig) * (uv + 1.0);
                }
            }
            Self::Relu2 => {
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    let r = (*g).max(0.0);
                    *g = (r * r) * u;
                }
            }
            Self::Geglu => {
                const SQRT_2_OVER_PI: f32 = 0.797_884_6;
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    let x = *g;
                    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
                    let gelu = 0.5 * x * (1.0 + inner.tanh());
                    *g = gelu * u;
                }
            }
        }
    }

    /// Apply un-gated activation in-place into `up` when a model has no separate `gate` matrix.
    #[inline]
    pub fn apply_ungated_inplace(self, up: &mut [f32]) {
        match self {
            Self::Relu2 => {
                for u in up.iter_mut() {
                    let r = (*u).max(0.0);
                    *u = r * r;
                }
            }
            Self::Silu { .. } | Self::LingSilu { .. } => {
                for u in up.iter_mut() {
                    let x = *u;
                    *u = x / (1.0 + (-x).exp());
                }
            }
            Self::SwigluOai { alpha, limit } => {
                let clamp = limit > 0.0;
                for u in up.iter_mut() {
                    let gv = if clamp { (*u).min(limit) } else { *u };
                    *u = gv / (1.0 + (-alpha * gv).exp());
                }
            }
            Self::Geglu => {
                const SQRT_2_OVER_PI: f32 = 0.797_884_6;
                for u in up.iter_mut() {
                    let x = *u;
                    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
                    *u = 0.5 * x * (1.0 + inner.tanh());
                }
            }
        }
    }
}

/// Returns `true` iff `ty` has a native compact-byte `Q8_K` CPU kernel in this module.
#[inline]
pub fn native_cpu_supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::IQ1S
            | GgmlType::IQ1M
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S
            | GgmlType::IQ4XS
            | GgmlType::Q2K
            | GgmlType::Q4K
    )
}

#[inline]
fn block_bytes_for(ty: GgmlType) -> Result<usize> {
    match ty {
        GgmlType::IQ1S => Ok(50),
        GgmlType::IQ1M => Ok(56),
        GgmlType::IQ2XXS => Ok(66),
        GgmlType::IQ2XS => Ok(74),
        GgmlType::IQ2S => Ok(82),
        GgmlType::IQ3XXS => Ok(98),
        GgmlType::IQ3S => Ok(110),
        GgmlType::IQ4XS => Ok(136),
        GgmlType::Q2K => Ok(84),
        GgmlType::Q4K => Ok(144),
        _ => bail!("moe_cpu_avx2: unsupported GgmlType {ty:?}"),
    }
}

// ============================================================================================
// Compile-time grid tables derived directly from `tllm_core::iq_grids` (zero duplicated data)
// ============================================================================================

const fn build_iq1s_grid_u64() -> [u64; 2048] {
    let mut out = [0u64; 2048];
    let mut idx = 0usize;
    while idx < 2048 {
        let mut word = 0u64;
        let mut j = 0usize;
        while j < 8 {
            let bit_pos = idx * 8 + j;
            let gw = tllm_core::iq_grids::IQ1_GRID[bit_pos >> 4];
            let g = (gw >> ((bit_pos & 15) * 2)) & 3;
            let val = (((g << 30) as i32) >> 30) as i8;
            word |= ((val as u8) as u64) << (j * 8);
            j += 1;
        }
        out[idx] = word;
        idx += 1;
    }
    out
}

const fn build_iq2xxs_grid_u64() -> [u64; 256] {
    let mut out = [0u64; 256];
    let mut i = 0usize;
    while i < 256 {
        let lo = tllm_core::iq_grids::IQ2XXS_GRID[i * 2] as u64;
        let hi = tllm_core::iq_grids::IQ2XXS_GRID[i * 2 + 1] as u64;
        out[i] = lo | (hi << 32);
        i += 1;
    }
    out
}

const fn build_iq2xs_grid_u64() -> [u64; 512] {
    let mut out = [0u64; 512];
    let mut i = 0usize;
    while i < 512 {
        let lo = tllm_core::iq_grids::IQ2XS_GRID[i * 2] as u64;
        let hi = tllm_core::iq_grids::IQ2XS_GRID[i * 2 + 1] as u64;
        out[i] = lo | (hi << 32);
        i += 1;
    }
    out
}

const fn build_iq2s_grid_u64() -> [u64; 1024] {
    let mut out = [0u64; 1024];
    let mut i = 0usize;
    while i < 1024 {
        let lo = tllm_core::iq_grids::IQ2S_GRID[i * 2] as u64;
        let hi = tllm_core::iq_grids::IQ2S_GRID[i * 2 + 1] as u64;
        out[i] = lo | (hi << 32);
        i += 1;
    }
    out
}

const fn build_even_signs_u64() -> [u64; 128] {
    let mut out = [0u64; 128];
    let mut k = 0usize;
    while k < 128 {
        let mut par = 0usize;
        let mut b = 0usize;
        while b < 7 {
            par ^= (k >> b) & 1;
            b += 1;
        }
        let m = k | (par << 7);
        let mut w = 0u64;
        let mut j = 0usize;
        while j < 8 {
            let byte: u64 = if ((m >> j) & 1) != 0 { 0xFF } else { 0x01 };
            w |= byte << (8 * j);
            j += 1;
        }
        out[k] = w;
        k += 1;
    }
    out
}

static IQ1S_GRID_U64: [u64; 2048] = build_iq1s_grid_u64();
static IQ2XXS_GRID_U64: [u64; 256] = build_iq2xxs_grid_u64();
static IQ2XS_GRID_U64: [u64; 512] = build_iq2xs_grid_u64();
static IQ2S_GRID_U64: [u64; 1024] = build_iq2s_grid_u64();
static IQ3XXS_GRID_U32: [u32; 256] = tllm_core::iq_grids::IQ3XXS_GRID;
static IQ3S_GRID_U32: [u32; 512] = tllm_core::iq_grids::IQ3S_GRID;
static EVEN_SIGNS_U64: [u64; 128] = build_even_signs_u64();

#[inline]
fn ld_f16(b: &[u8], off: usize) -> f32 {
    half::f16::from_le_bytes([b[off], b[off + 1]]).to_f32()
}

#[inline]
fn ld_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn ld_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn ld_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6], b[off + 7]])
}

// ============================================================================================
// Q8_K activation quantization (AVX2 fast path + bit-exact scalar fallback)
// ============================================================================================

/// Quantize `x` (`x.len() % 256 == 0`) into `BlockQ8K` blocks (`out.len() >= x.len() / 256`).
pub fn act_quant_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    debug_assert!(x.len().is_multiple_of(QK_K));
    let nb = x.len() / QK_K;
    debug_assert!(out.len() >= nb);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            // SAFETY: runtime feature check confirmed AVX2+FMA+F16C; lengths checked above.
            unsafe {
                act_quant_q8_k_avx2(x, &mut out[..nb]);
            }
            return;
        }
    }
    act_quant_q8_k_scalar(x, &mut out[..nb]);
}

/// Scalar `Q8_K` quantizer matching `ggml`'s `quantize_row_q8_K`.
pub fn act_quant_q8_k_scalar(x: &[f32], out: &mut [BlockQ8K]) {
    let nb = x.len() / QK_K;
    for (i, blk) in out.iter_mut().take(nb).enumerate() {
        let src = &x[i * QK_K..(i + 1) * QK_K];
        let mut max_abs = 0.0f32;
        let mut mx = 0.0f32;
        let mut has_nan = false;
        for &v in src {
            if v.is_nan() {
                has_nan = true;
                break;
            }
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
                mx = v;
            }
        }
        if has_nan {
            blk.d = f32::NAN;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        if max_abs == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        let iscale = -127.0f32 / mx;
        let d = 1.0f32 / iscale;
        let is_bits = iscale.to_bits() & 0x7FFF_FFFF;
        if is_bits.wrapping_sub(1) >= 0x7F7F_FFFF {
            blk.d = d;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        blk.d = d;
        for g in 0..(QK_K / 16) {
            let mut sum = 0i16;
            let base = g * 16;
            for l in 0..16 {
                let q = (src[base + l] * iscale).round_ties_even().clamp(-128.0, 127.0) as i8;
                blk.qs[base + l] = q;
                sum += q as i16;
            }
            blk.bsums[g] = sum;
        }
    }
}

// ============================================================================================
// Scalar fallback multi-token Q8_K row-dot kernels (all 7 formats)
// ============================================================================================

fn dot_iq1_s_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    let mut acc_delta = [0.0f32; MAX_TILE_TOKENS];
    for i in 0..nb {
        let b = &row[i * 50..(i + 1) * 50];
        let xd = ld_f16(b, 0);
        let qs = &b[2..34];
        let mut qh = [0u16; 8];
        let mut ls = [0i32; 8];
        let mut dls = [0i32; 8];
        for ib in 0..8 {
            let h = ld_u16(b, 34 + ib * 2);
            qh[ib] = h;
            let l = (2 * ((h >> 12) & 7) + 1) as i32;
            ls[ib] = l;
            dls[ib] = if (h & 0x8000) != 0 { -l } else { l };
        }
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut sumi = 0i32;
            for ib in 0..8 {
                let h = qh[ib];
                let q4 = &qs[ib * 4..ib * 4 + 4];
                let idxs = [
                    (q4[0] as usize) | (((h as usize) << 8) & 0x700),
                    (q4[1] as usize) | (((h as usize) << 5) & 0x700),
                    (q4[2] as usize) | (((h as usize) << 2) & 0x700),
                    (q4[3] as usize) | (((h as usize) >> 1) & 0x700),
                ];
                let mut sub = 0i32;
                for (l, &idx) in idxs.iter().enumerate() {
                    let g = IQ1S_GRID_U64[idx].to_le_bytes();
                    let ybase = ib * 32 + l * 8;
                    for k in 0..8 {
                        sub += (g[k] as i8 as i32) * (y.qs[ybase + k] as i32);
                    }
                }
                sumi += ls[ib] * sub;
            }
            let mut bsum = 0i32;
            for ib in 0..8 {
                bsum += dls[ib] * (y.bsums[2 * ib] as i32 + y.bsums[2 * ib + 1] as i32);
            }
            let d = y.d * xd;
            out[t] += d * (sumi as f32);
            acc_delta[t] += d * (bsum as f32);
        }
    }
    for t in 0..nt {
        out[t] += IQ1S_DELTA * acc_delta[t];
    }
}

fn dot_iq1_m_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    let mut acc_delta = [0.0f32; MAX_TILE_TOKENS];
    for i in 0..nb {
        let b = &row[i * 56..(i + 1) * 56];
        let qs = &b[0..32];
        let qh = &b[32..48];
        let sc64 = ld_u64(b, 48);
        let scale_u16 =
            (((sc64 >> 12) & 0x000F) | ((sc64 >> 24) & 0x00F0) | ((sc64 >> 36) & 0x0F00) | ((sc64 >> 48) & 0xF000))
                as u16;
        let xd = half::f16::from_bits(scale_u16).to_f32();
        let sc = [ld_u16(b, 48), ld_u16(b, 50), ld_u16(b, 52), ld_u16(b, 54)];
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut sum1 = 0i32;
            let mut sum2 = 0i32;
            for ib in 0..8 {
                let s0 = (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1) as i32;
                let s1 = (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1) as i32;
                let qh0 = qh[ib * 2] as usize;
                let qh1 = qh[ib * 2 + 1] as usize;
                let idxs = [
                    (qs[ib * 4] as usize) | ((qh0 << 8) & 0x700),
                    (qs[ib * 4 + 1] as usize) | ((qh0 << 4) & 0x700),
                    (qs[ib * 4 + 2] as usize) | ((qh1 << 8) & 0x700),
                    (qs[ib * 4 + 3] as usize) | ((qh1 << 4) & 0x700),
                ];
                let deltas = [
                    if (qh0 & 0x08) != 0 { -1i32 } else { 1i32 },
                    if (qh0 & 0x80) != 0 { -1i32 } else { 1i32 },
                    if (qh1 & 0x08) != 0 { -1i32 } else { 1i32 },
                    if (qh1 & 0x80) != 0 { -1i32 } else { 1i32 },
                ];
                for l in 0..4 {
                    let dl = if l < 2 { s0 } else { s1 };
                    let g = IQ1S_GRID_U64[idxs[l]].to_le_bytes();
                    let ybase = ib * 32 + l * 8;
                    let mut p1 = 0i32;
                    let mut p2 = 0i32;
                    for k in 0..8 {
                        let yv = y.qs[ybase + k] as i32;
                        p1 += (g[k] as i8 as i32) * yv;
                        p2 += yv;
                    }
                    sum1 += dl * p1;
                    sum2 += dl * deltas[l] * p2;
                }
            }
            let d = y.d * xd;
            out[t] += d * (sum1 as f32);
            acc_delta[t] += d * (sum2 as f32);
        }
    }
    for t in 0..nt {
        out[t] += IQ1M_DELTA * acc_delta[t];
    }
}

fn dot_iq2_xxs_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    for i in 0..nb {
        let b = &row[i * 66..(i + 1) * 66];
        let xd = ld_f16(b, 0);
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut sumi = 0i32;
            for ib in 0..8 {
                let off = 2 + ib * 8;
                let aux1 = ld_u32(b, off + 4);
                let sc = (2 * (aux1 >> 28) + 1) as i32;
                let mut sub = 0i32;
                for l in 0..4 {
                    let g = IQ2XXS_GRID_U64[b[off + l] as usize].to_le_bytes();
                    let s = EVEN_SIGNS_U64[((aux1 >> (7 * l)) & 127) as usize].to_le_bytes();
                    let ybase = ib * 32 + l * 8;
                    for k in 0..8 {
                        sub += (g[k] as i32) * (s[k] as i8 as i32) * (y.qs[ybase + k] as i32);
                    }
                }
                sumi += sc * sub;
            }
            out[t] += (xd * y.d) * (sumi as f32);
        }
    }
    for v in out.iter_mut().take(nt) {
        *v *= IQ2_FACTOR;
    }
}

fn dot_iq2_xs_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    for i in 0..nb {
        let b = &row[i * 74..(i + 1) * 74];
        let xd = ld_f16(b, 0);
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut sumi = 0i32;
            for ib in 0..8 {
                let sc_byte = b[66 + ib];
                let sc = [(2 * (sc_byte & 0xF) + 1) as i32, (2 * (sc_byte >> 4) + 1) as i32];
                for l in 0..4 {
                    let q = ld_u16(b, 2 + (ib * 4 + l) * 2);
                    let g = IQ2XS_GRID_U64[(q & 511) as usize].to_le_bytes();
                    let s = EVEN_SIGNS_U64[(q >> 9) as usize].to_le_bytes();
                    let ybase = ib * 32 + l * 8;
                    let mut sub = 0i32;
                    for k in 0..8 {
                        sub += (g[k] as i32) * (s[k] as i8 as i32) * (y.qs[ybase + k] as i32);
                    }
                    sumi += sc[l / 2] * sub;
                }
            }
            out[t] += (xd * y.d) * (sumi as f32);
        }
    }
    for v in out.iter_mut().take(nt) {
        *v *= IQ2_FACTOR;
    }
}

fn dot_iq2_s_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    for i in 0..nb {
        let b = &row[i * 82..(i + 1) * 82];
        let xd = ld_f16(b, 0);
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut sumi = 0i32;
            for ib in 0..8 {
                let sc_byte = b[74 + ib];
                let sc = [(2 * (sc_byte & 0xF) + 1) as i32, (2 * (sc_byte >> 4) + 1) as i32];
                let qh = b[66 + ib] as usize;
                for l in 0..4 {
                    let grid_idx = (b[2 + ib * 4 + l] as usize) | ((qh << (8 - 2 * l)) & 0x300);
                    let g = IQ2S_GRID_U64[grid_idx].to_le_bytes();
                    let sb = b[34 + ib * 4 + l];
                    let ybase = ib * 32 + l * 8;
                    let mut sub = 0i32;
                    for k in 0..8 {
                        let sgn = if ((sb >> k) & 1) != 0 { -1i32 } else { 1i32 };
                        sub += (g[k] as i32) * sgn * (y.qs[ybase + k] as i32);
                    }
                    sumi += sc[l / 2] * sub;
                }
            }
            out[t] += (xd * y.d) * (sumi as f32);
        }
    }
    for v in out.iter_mut().take(nt) {
        *v *= IQ2_FACTOR;
    }
}

fn dot_iq3_xxs_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    for i in 0..nb {
        let b = &row[i * 98..(i + 1) * 98];
        let xd = ld_f16(b, 0);
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut sumi = 0i32;
            for ib in 0..8 {
                let aux = ld_u32(b, 66 + ib * 4);
                let sc = (2 * (aux >> 28) + 1) as i32;
                let mut sub = 0i32;
                for l in 0..4 {
                    let s = EVEN_SIGNS_U64[((aux >> (7 * l)) & 127) as usize].to_le_bytes();
                    let g0 = IQ3XXS_GRID_U32[b[2 + ib * 8 + 2 * l] as usize].to_le_bytes();
                    let g1 = IQ3XXS_GRID_U32[b[2 + ib * 8 + 2 * l + 1] as usize].to_le_bytes();
                    let ybase = ib * 32 + l * 8;
                    for k in 0..4 {
                        sub += (g0[k] as i32) * (s[k] as i8 as i32) * (y.qs[ybase + k] as i32);
                        sub += (g1[k] as i32) * (s[4 + k] as i8 as i32) * (y.qs[ybase + 4 + k] as i32);
                    }
                }
                sumi += sc * sub;
            }
            out[t] += (xd * y.d) * (sumi as f32);
        }
    }
    for v in out.iter_mut().take(nt) {
        *v *= IQ3_XXS_FACTOR;
    }
}

fn dot_iq3_s_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    for i in 0..nb {
        let b = &row[i * 110..(i + 1) * 110];
        let xd = ld_f16(b, 0);
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut sumi = 0i32;
            for ib in 0..8 {
                let sc_byte = b[106 + ib / 2];
                let sc = (2 * ((sc_byte >> (4 * (ib & 1))) & 0xF) + 1) as i32;
                let qh = b[66 + ib] as usize;
                let mut sub = 0i32;
                for l in 0..4 {
                    let g0 =
                        IQ3S_GRID_U32[(b[2 + ib * 8 + 2 * l] as usize) | ((qh << (8 - 2 * l)) & 0x100)].to_le_bytes();
                    let g1 = IQ3S_GRID_U32[(b[2 + ib * 8 + 2 * l + 1] as usize) | ((qh << (7 - 2 * l)) & 0x100)]
                        .to_le_bytes();
                    let sb = b[74 + ib * 4 + l];
                    let ybase = ib * 32 + l * 8;
                    for k in 0..4 {
                        let s0 = if ((sb >> k) & 1) != 0 { -1i32 } else { 1i32 };
                        let s1 = if ((sb >> (4 + k)) & 1) != 0 { -1i32 } else { 1i32 };
                        sub += (g0[k] as i32) * s0 * (y.qs[ybase + k] as i32);
                        sub += (g1[k] as i32) * s1 * (y.qs[ybase + 4 + k] as i32);
                    }
                }
                sumi += sc * sub;
            }
            out[t] += (xd * y.d) * (sumi as f32);
        }
    }
}

fn dot_iq4_xs_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    for i in 0..nb {
        let b = &row[i * 136..(i + 1) * 136];
        let xd = ld_f16(b, 0);
        let scales_h = ld_u16(b, 2);
        let scales_l = &b[4..8];
        let qs = &b[8..136];
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut sumi = 0i32;
            for ib in 0..8 {
                let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0xF) as i32)
                    | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                let sc = ls - 32;
                let q = &qs[ib * 16..ib * 16 + 16];
                let ybase = ib * 32;
                let mut sub = 0i32;
                for j in 0..16 {
                    sub += (KVALUES_IQ4NL[(q[j] & 0xF) as usize] as i32) * (y.qs[ybase + j] as i32);
                    sub += (KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32) * (y.qs[ybase + 16 + j] as i32);
                }
                sumi += sc * sub;
            }
            out[t] += (xd * y.d) * (sumi as f32);
        }
    }
}

fn dot_q2_k_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    for i in 0..nb {
        let b = &row[i * 84..(i + 1) * 84];
        let scales = &b[0..16];
        let qs = &b[16..80];
        let xd = ld_f16(b, 80);
        let xdmin = ld_f16(b, 82);
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut summs = 0i32;
            for g in 0..16 {
                summs += ((scales[g] >> 4) as i32) * (y.bsums[g] as i32);
            }
            let mut sumi = 0i32;
            let mut is = 0usize;
            for half_idx in 0..2 {
                let q = &qs[half_idx * 32..half_idx * 32 + 32];
                for j in 0..4 {
                    let shift = 2 * j;
                    let s0 = (scales[is] & 0xF) as i32;
                    is += 1;
                    let mut p0 = 0i32;
                    let ybase = half_idx * 128 + j * 32;
                    for l in 0..16 {
                        p0 += (((q[l] >> shift) & 3) as i32) * (y.qs[ybase + l] as i32);
                    }
                    let s1 = (scales[is] & 0xF) as i32;
                    is += 1;
                    let mut p1 = 0i32;
                    for l in 16..32 {
                        p1 += (((q[l] >> shift) & 3) as i32) * (y.qs[ybase + l] as i32);
                    }
                    sumi += s0 * p0 + s1 * p1;
                }
            }
            out[t] += (y.d * xd) * (sumi as f32) - (y.d * xdmin) * (summs as f32);
        }
    }
}

fn dot_q4_k_scalar(row: &[u8], nb: usize, acts: &[&[BlockQ8K]], out: &mut [f32]) {
    let nt = acts.len();
    for v in out.iter_mut().take(nt) {
        *v = 0.0;
    }
    for i in 0..nb {
        let b = &row[i * 144..(i + 1) * 144];
        let xd = ld_f16(b, 0);
        let xdmin = ld_f16(b, 2);
        let scales = &b[4..16];
        let qs = &b[16..144];
        let mut sc = [0i32; 8];
        let mut mn = [0i32; 8];
        for j in 0..8 {
            if j < 4 {
                sc[j] = (scales[j] & 63) as i32;
                mn[j] = (scales[j + 4] & 63) as i32;
            } else {
                sc[j] = ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)) as i32;
                mn[j] = ((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)) as i32;
            }
        }
        for (t, act_t) in acts.iter().enumerate() {
            let y = &act_t[i];
            let mut summs = 0i32;
            for j in 0..8 {
                summs += mn[j] * (y.bsums[2 * j] as i32 + y.bsums[2 * j + 1] as i32);
            }
            let mut sumi = 0i32;
            for chunk in 0..4 {
                let q = &qs[chunk * 32..chunk * 32 + 32];
                let ybase = chunk * 64;
                let mut p0 = 0i32;
                let mut p1 = 0i32;
                for l in 0..32 {
                    p0 += ((q[l] & 0xF) as i32) * (y.qs[ybase + l] as i32);
                    p1 += ((q[l] >> 4) as i32) * (y.qs[ybase + 32 + l] as i32);
                }
                sumi += sc[2 * chunk] * p0 + sc[2 * chunk + 1] * p1;
            }
            out[t] += (y.d * xd) * (sumi as f32) - (y.d * xdmin) * (summs as f32);
        }
    }
}

fn rows_dot_q8_k_scalar(
    ty: GgmlType,
    w: &[u8],
    row_bytes: usize,
    nb: usize,
    acts: &[&[BlockQ8K]],
    outs: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) {
    let mut tmp = [0.0f32; MAX_TILE_TOKENS];
    for t0 in (0..acts.len()).step_by(MAX_TILE_TOKENS) {
        let m = (acts.len() - t0).min(MAX_TILE_TOKENS);
        let a_slice = &acts[t0..t0 + m];
        for r in r0..r1 {
            let row = &w[r * row_bytes..(r + 1) * row_bytes];
            match ty {
                GgmlType::IQ1S => dot_iq1_s_scalar(row, nb, a_slice, &mut tmp[..m]),
                GgmlType::IQ1M => dot_iq1_m_scalar(row, nb, a_slice, &mut tmp[..m]),
                GgmlType::IQ2XXS => dot_iq2_xxs_scalar(row, nb, a_slice, &mut tmp[..m]),
                GgmlType::IQ2XS => dot_iq2_xs_scalar(row, nb, a_slice, &mut tmp[..m]),
                GgmlType::IQ2S => dot_iq2_s_scalar(row, nb, a_slice, &mut tmp[..m]),
                GgmlType::IQ3XXS => dot_iq3_xxs_scalar(row, nb, a_slice, &mut tmp[..m]),
                GgmlType::IQ3S => dot_iq3_s_scalar(row, nb, a_slice, &mut tmp[..m]),
                GgmlType::IQ4XS => dot_iq4_xs_scalar(row, nb, a_slice, &mut tmp[..m]),
                GgmlType::Q2K => dot_q2_k_scalar(row, nb, a_slice, &mut tmp[..m]),
                GgmlType::Q4K => dot_q4_k_scalar(row, nb, a_slice, &mut tmp[..m]),
                _ => unreachable!("validated native_cpu_supported"),
            }
            for t in 0..m {
                outs[t0 + t][r] = tmp[t];
            }
        }
    }
}

// ============================================================================================
// x86_64 AVX2 + FMA + F16C (+ optional BMI2) multi-token Q8_K kernels
// ============================================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma_f16c() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_bmi2() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| std::is_x86_feature_detected!("bmi2"))
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct Align32<const N: usize>([u8; N]);

#[cfg(target_arch = "x86_64")]
const fn build_iq1s_scale_idx() -> [[u8; 32]; 8] {
    let mut v = [[0u8; 32]; 8];
    let mut ib = 0usize;
    while ib < 8 {
        let idx = (2 * ib) as u8;
        let mut k = 0usize;
        while k < 32 {
            v[ib][k] = idx;
            k += 1;
        }
        ib += 1;
    }
    v
}

#[cfg(target_arch = "x86_64")]
const fn build_iq1m_scale_idx() -> [[u8; 32]; 8] {
    let mut v = [[0u8; 32]; 8];
    let mut ib = 0usize;
    while ib < 8 {
        let idx = ((ib & 1) * 8 + (ib & 6)) as u8;
        let mut k = 0usize;
        while k < 32 {
            v[ib][k] = idx;
            k += 1;
        }
        ib += 1;
    }
    v
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct Align32Idx([[u8; 32]; 8]);

#[cfg(target_arch = "x86_64")]
static IQ1S_SCALE_IDX: Align32Idx = Align32Idx(build_iq1s_scale_idx());

#[cfg(target_arch = "x86_64")]
static IQ1M_SCALE_IDX: Align32Idx = Align32Idx(build_iq1m_scale_idx());

#[cfg(target_arch = "x86_64")]
static SHUFFLE_K4: Align32<256> = Align32([
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10,
    11, 10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
    12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14,
    15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
]);

#[cfg(target_arch = "x86_64")]
static SHUFFLE_Q2K: Align32<128> = Align32([
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
    12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
]);

#[cfg(target_arch = "x86_64")]
static SIGN_MASK1: Align32<32> =
    Align32([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3]);

#[cfg(target_arch = "x86_64")]
static SIGN_MASK2: Align32<32> = Align32([
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn h2f_avx(h: u16) -> f32 {
    use std::arch::x86_64::*;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn half_pair_avx(ptr: *const u8) -> (f32, f32) {
    use std::arch::x86_64::*;
    let u = (ptr as *const u32).read_unaligned();
    let f = _mm_cvtph_ps(_mm_cvtsi32_si128(u as i32));
    (_mm_cvtss_f32(f), _mm_cvtss_f32(_mm_movehdup_ps(f)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn hsum8_ps(x: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(x);
    let lo = _mm256_castps256_ps128(x);
    let r = _mm_add_ps(lo, hi);
    let r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    let r = _mm_add_ss(r, _mm_movehdup_ps(r));
    _mm_cvtss_f32(r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn signs_from_bits_avx(p: *const u8) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let w = (p as *const u32).read_unaligned();
    let m1 = _mm256_load_si256(SIGN_MASK1.0.as_ptr() as *const __m256i);
    let m2 = _mm256_load_si256(SIGN_MASK2.0.as_ptr() as *const __m256i);
    let a = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(w as i32), m1), m2);
    _mm256_or_si256(_mm256_cmpeq_epi8(a, m2), _mm256_set1_epi8(1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn act_quant_q8_k_avx2(x: &[f32], out: &mut [BlockQ8K]) {
    use std::arch::x86_64::*;
    let signbit = _mm256_set1_epi32(0x8000_0000u32 as i32);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();

    for (i, blk) in out.iter_mut().enumerate() {
        let xp = x.as_ptr().add(i * QK_K);
        let mut ms0 = zero;
        let mut ms1 = zero;
        let mut mu0 = signbit;
        let mut mu1 = signbit;
        let mut j = 0usize;
        while j < QK_K {
            let v0 = _mm256_castps_si256(_mm256_loadu_ps(xp.add(j)));
            let v1 = _mm256_castps_si256(_mm256_loadu_ps(xp.add(j + 8)));
            ms0 = _mm256_max_epi32(ms0, v0);
            mu0 = _mm256_max_epu32(mu0, v0);
            ms1 = _mm256_max_epi32(ms1, v1);
            mu1 = _mm256_max_epu32(mu1, v1);
            let v2 = _mm256_castps_si256(_mm256_loadu_ps(xp.add(j + 16)));
            let v3 = _mm256_castps_si256(_mm256_loadu_ps(xp.add(j + 24)));
            ms0 = _mm256_max_epi32(ms0, v2);
            mu0 = _mm256_max_epu32(mu0, v2);
            ms1 = _mm256_max_epi32(ms1, v3);
            mu1 = _mm256_max_epu32(mu1, v3);
            j += 32;
        }
        let ms = _mm256_max_epi32(ms0, ms1);
        let mu = _mm256_max_epu32(mu0, mu1);
        let mut hs = _mm_max_epi32(_mm256_castsi256_si128(ms), _mm256_extracti128_si256::<1>(ms));
        let mut hu = _mm_max_epu32(_mm256_castsi256_si128(mu), _mm256_extracti128_si256::<1>(mu));
        hs = _mm_max_epi32(hs, _mm_shuffle_epi32::<0x4E>(hs));
        hu = _mm_max_epu32(hu, _mm_shuffle_epi32::<0x4E>(hu));
        hs = _mm_max_epi32(hs, _mm_shuffle_epi32::<0xB1>(hs));
        hu = _mm_max_epu32(hu, _mm_shuffle_epi32::<0xB1>(hu));
        let pos_mag = _mm_cvtsi128_si32(hs) as u32;
        let max_u = _mm_cvtsi128_si32(hu) as u32;
        let neg_mag = max_u & 0x7FFF_FFFFu32;
        let pos_wins = pos_mag > neg_mag;
        let amax_u = if pos_wins { pos_mag } else { neg_mag };
        if amax_u > 0x7F80_0000u32 {
            blk.d = f32::NAN;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        if amax_u == 0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        let mut mx = f32::from_bits(if pos_wins { pos_mag } else { max_u });
        if pos_mag == neg_mag {
            let absmask = _mm256_set1_epi32(0x7FFF_FFFF);
            let amv = _mm256_set1_epi32(amax_u as i32);
            let mut jj = 0usize;
            while jj < QK_K {
                let c0 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(absmask, _mm256_castps_si256(_mm256_loadu_ps(xp.add(jj)))),
                    amv,
                );
                let c1 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(absmask, _mm256_castps_si256(_mm256_loadu_ps(xp.add(jj + 8)))),
                    amv,
                );
                let c2 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(absmask, _mm256_castps_si256(_mm256_loadu_ps(xp.add(jj + 16)))),
                    amv,
                );
                let c3 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(absmask, _mm256_castps_si256(_mm256_loadu_ps(xp.add(jj + 24)))),
                    amv,
                );
                let any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
                if _mm256_movemask_ps(_mm256_castsi256_ps(any)) != 0 {
                    let mask = (_mm256_movemask_ps(_mm256_castsi256_ps(c0)) as u32)
                        | ((_mm256_movemask_ps(_mm256_castsi256_ps(c1)) as u32) << 8)
                        | ((_mm256_movemask_ps(_mm256_castsi256_ps(c2)) as u32) << 16)
                        | ((_mm256_movemask_ps(_mm256_castsi256_ps(c3)) as u32) << 24);
                    mx = *xp.add(jj + mask.trailing_zeros() as usize);
                    break;
                }
                jj += 32;
            }
        }

        let iscale = -127.0f32 / mx;
        let d_val = 1.0f32 / iscale;
        let is_bits = iscale.to_bits() & 0x7FFF_FFFFu32;
        if is_bits.wrapping_sub(1) >= 0x7F7F_FFFFu32 {
            blk.d = d_val;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        blk.d = d_val;

        let is = _mm256_set1_ps(iscale);
        let qsp = blk.qs.as_mut_ptr();
        let bsp = blk.bsums.as_mut_ptr();
        for half in 0..2 {
            let j0 = half * 128;
            let mut h = [zero; 2];
            for k in 0..2 {
                let off = j0 + k * 64;
                let q0 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(xp.add(off))));
                let q1 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(xp.add(off + 8))));
                let q2 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(xp.add(off + 16))));
                let q3 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(xp.add(off + 24))));
                let b01 = _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
                _mm256_storeu_si256(qsp.add(off) as *mut __m256i, _mm256_permutevar8x32_epi32(b01, perm));
                let d01 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, b01), ones16);

                let q4 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(xp.add(off + 32))));
                let q5 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(xp.add(off + 40))));
                let q6 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(xp.add(off + 48))));
                let q7 = _mm256_cvtps_epi32(_mm256_mul_ps(is, _mm256_loadu_ps(xp.add(off + 56))));
                let b23 = _mm256_packs_epi16(_mm256_packs_epi32(q4, q5), _mm256_packs_epi32(q6, q7));
                _mm256_storeu_si256(qsp.add(off + 32) as *mut __m256i, _mm256_permutevar8x32_epi32(b23, perm));
                let d23 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, b23), ones16);

                h[k] = _mm256_madd_epi16(_mm256_packs_epi32(d01, d23), ones16);
            }
            let p = _mm256_packs_epi32(h[0], h[1]);
            let bs = _mm_add_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
            _mm_storeu_si128(bsp.add(j0 >> 4) as *mut __m128i, bs);
        }
    }
}

// ---- IQ1_S x Q8_K (AVX2+FMA+F16C, optional BMI2 pdep) ----

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1s_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let one16 = _mm_set1_epi16(1);
    let ones16_256 = _mm256_set1_epi16(1);
    let mask14_128 = _mm_set1_epi16(14);
    let grid = IQ1S_GRID_U64.as_ptr();
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut accum = [_mm256_setzero_ps(); NT];
        let mut accum1 = [0.0f32; NT];
        let mut xi = w_row;

        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let xd = h2f_avx((xi as *const u16).read_unaligned());
            let qs_base = xi.add(2);
            let qh_ptr = xi.add(34);
            let qh16 = _mm_loadu_si128(qh_ptr as *const __m128i);
            let ls16 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<11>(qh16), mask14_128), one16);
            let ls_vec = _mm256_broadcastsi128_si256(ls16);

            let mut sumi = [_mm256_setzero_si256(); NT];
            if NT <= 2 {
                let mut sumi1 = [_mm256_setzero_si256(); NT];
                for ib in (0..8).step_by(2) {
                    let h0 = (qh_ptr.add(ib * 2) as *const u16).read_unaligned() as usize;
                    let qs0 = qs_base.add(ib * 4);
                    let q1b0 = _mm256_set_epi64x(
                        *grid.add(*qs0.add(3) as usize | ((h0 >> 1) & 0x700)) as i64,
                        *grid.add(*qs0.add(2) as usize | ((h0 << 2) & 0x700)) as i64,
                        *grid.add(*qs0.add(1) as usize | ((h0 << 5) & 0x700)) as i64,
                        *grid.add(*qs0 as usize | ((h0 << 8) & 0x700)) as i64,
                    );
                    let vls0 =
                        _mm256_shuffle_epi8(ls_vec, _mm256_load_si256(IQ1S_SCALE_IDX.0[ib].as_ptr() as *const __m256i));
                    let h1 = (qh_ptr.add((ib + 1) * 2) as *const u16).read_unaligned() as usize;
                    let qs1 = qs_base.add((ib + 1) * 4);
                    let q1b1 = _mm256_set_epi64x(
                        *grid.add(*qs1.add(3) as usize | ((h1 >> 1) & 0x700)) as i64,
                        *grid.add(*qs1.add(2) as usize | ((h1 << 2) & 0x700)) as i64,
                        *grid.add(*qs1.add(1) as usize | ((h1 << 5) & 0x700)) as i64,
                        *grid.add(*qs1 as usize | ((h1 << 8) & 0x700)) as i64,
                    );
                    let vls1 = _mm256_shuffle_epi8(
                        ls_vec,
                        _mm256_load_si256(IQ1S_SCALE_IDX.0[ib + 1].as_ptr() as *const __m256i),
                    );
                    let q8_off = ib * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let q8b0 = _mm256_loadu_si256(yq as *const __m256i);
                        let q8b1 = _mm256_loadu_si256(yq.add(32) as *const __m256i);
                        sumi[t] = _mm256_add_epi16(sumi[t], _mm256_maddubs_epi16(vls0, _mm256_sign_epi8(q8b0, q1b0)));
                        sumi1[t] = _mm256_add_epi16(sumi1[t], _mm256_maddubs_epi16(vls1, _mm256_sign_epi8(q8b1, q1b1)));
                    }
                }
                for t in 0..NT {
                    sumi[t] = _mm256_add_epi16(sumi[t], sumi1[t]);
                }
            } else {
                for ib in 0..8 {
                    let h = (qh_ptr.add(ib * 2) as *const u16).read_unaligned() as usize;
                    let qs = qs_base.add(ib * 4);
                    let q0 = *qs as usize | ((h << 8) & 0x700);
                    let q1 = *qs.add(1) as usize | ((h << 5) & 0x700);
                    let q2 = *qs.add(2) as usize | ((h << 2) & 0x700);
                    let q3 = *qs.add(3) as usize | ((h >> 1) & 0x700);
                    let q1b = _mm256_set_epi64x(
                        *grid.add(q3) as i64,
                        *grid.add(q2) as i64,
                        *grid.add(q1) as i64,
                        *grid.add(q0) as i64,
                    );
                    let vls =
                        _mm256_shuffle_epi8(ls_vec, _mm256_load_si256(IQ1S_SCALE_IDX.0[ib].as_ptr() as *const __m256i));
                    let q8_off = ib * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let q8b = _mm256_loadu_si256(yq as *const __m256i);
                        sumi[t] = _mm256_add_epi16(sumi[t], _mm256_maddubs_epi16(vls, _mm256_sign_epi8(q8b, q1b)));
                    }
                }
            }

            let dls16 = _mm_sign_epi16(ls16, _mm_or_si128(qh16, one16));
            let dls_pairs = _mm256_set_m128i(_mm_unpackhi_epi16(dls16, dls16), _mm_unpacklo_epi16(dls16, dls16));
            for t in 0..NT {
                let yt = &*acts[t].add(i);
                let d = yt.d * xd;
                let s32 = _mm256_madd_epi16(sumi[t], ones16_256);
                accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s32), accum[t]);
                let bprod = _mm256_madd_epi16(_mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i), dls_pairs);
                let mut s4 = _mm_add_epi32(_mm256_castsi256_si128(bprod), _mm256_extracti128_si256::<1>(bprod));
                s4 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32::<1>(s4));
                accum1[t] = d.mul_add(_mm_cvtsi128_si32(s4) as f32, accum1[t]);
            }
            xi = xi.add(50);
        }

        for t in 0..NT {
            *outs[t].add(r) = hsum8_ps(accum[t]) + IQ1S_DELTA * accum1[t];
        }
        w_row = w_row.add(row_bytes);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
unsafe fn iq1s_rows_nt_bmi2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let one16 = _mm_set1_epi16(1);
    let ones16_256 = _mm256_set1_epi16(1);
    let mask14_128 = _mm_set1_epi16(14);
    let grid = IQ1S_GRID_U64.as_ptr();
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut accum = [_mm256_setzero_ps(); NT];
        let mut accum1 = [0.0f32; NT];
        let mut xi = w_row;

        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let xd = h2f_avx((xi as *const u16).read_unaligned());
            let qs_base = xi.add(2);
            let qh_ptr = xi.add(34);
            let qh16 = _mm_loadu_si128(qh_ptr as *const __m128i);
            let ls16 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<11>(qh16), mask14_128), one16);
            let ls_vec = _mm256_broadcastsi128_si256(ls16);

            let mut sumi = [_mm256_setzero_si256(); NT];
            if NT <= 2 {
                let mut sumi1 = [_mm256_setzero_si256(); NT];
                for ib in (0..8).step_by(2) {
                    let h0 = (qh_ptr.add(ib * 2) as *const u16).read_unaligned() as u64;
                    let qs4_0 = (qs_base.add(ib * 4) as *const u32).read_unaligned() as u64;
                    let idx0 = _pdep_u64(qs4_0, 0x00FF_00FF_00FF_00FFu64) | _pdep_u64(h0, 0x0700_0700_0700_0700u64);
                    let q1b0 = _mm256_set_epi64x(
                        *grid.add((idx0 >> 48) as usize) as i64,
                        *grid.add(((idx0 >> 32) & 0xFFFF) as usize) as i64,
                        *grid.add(((idx0 >> 16) & 0xFFFF) as usize) as i64,
                        *grid.add((idx0 & 0xFFFF) as usize) as i64,
                    );
                    let vls0 =
                        _mm256_shuffle_epi8(ls_vec, _mm256_load_si256(IQ1S_SCALE_IDX.0[ib].as_ptr() as *const __m256i));
                    let h1 = (qh_ptr.add((ib + 1) * 2) as *const u16).read_unaligned() as u64;
                    let qs4_1 = (qs_base.add((ib + 1) * 4) as *const u32).read_unaligned() as u64;
                    let idx1 = _pdep_u64(qs4_1, 0x00FF_00FF_00FF_00FFu64) | _pdep_u64(h1, 0x0700_0700_0700_0700u64);
                    let q1b1 = _mm256_set_epi64x(
                        *grid.add((idx1 >> 48) as usize) as i64,
                        *grid.add(((idx1 >> 32) & 0xFFFF) as usize) as i64,
                        *grid.add(((idx1 >> 16) & 0xFFFF) as usize) as i64,
                        *grid.add((idx1 & 0xFFFF) as usize) as i64,
                    );
                    let vls1 = _mm256_shuffle_epi8(
                        ls_vec,
                        _mm256_load_si256(IQ1S_SCALE_IDX.0[ib + 1].as_ptr() as *const __m256i),
                    );
                    let q8_off = ib * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let q8b0 = _mm256_loadu_si256(yq as *const __m256i);
                        let q8b1 = _mm256_loadu_si256(yq.add(32) as *const __m256i);
                        sumi[t] = _mm256_add_epi16(sumi[t], _mm256_maddubs_epi16(vls0, _mm256_sign_epi8(q8b0, q1b0)));
                        sumi1[t] = _mm256_add_epi16(sumi1[t], _mm256_maddubs_epi16(vls1, _mm256_sign_epi8(q8b1, q1b1)));
                    }
                }
                for t in 0..NT {
                    sumi[t] = _mm256_add_epi16(sumi[t], sumi1[t]);
                }
            } else {
                for ib in 0..8 {
                    let h = (qh_ptr.add(ib * 2) as *const u16).read_unaligned() as u64;
                    let qs4 = (qs_base.add(ib * 4) as *const u32).read_unaligned() as u64;
                    let idx = _pdep_u64(qs4, 0x00FF_00FF_00FF_00FFu64) | _pdep_u64(h, 0x0700_0700_0700_0700u64);
                    let q1b = _mm256_set_epi64x(
                        *grid.add((idx >> 48) as usize) as i64,
                        *grid.add(((idx >> 32) & 0xFFFF) as usize) as i64,
                        *grid.add(((idx >> 16) & 0xFFFF) as usize) as i64,
                        *grid.add((idx & 0xFFFF) as usize) as i64,
                    );
                    let vls =
                        _mm256_shuffle_epi8(ls_vec, _mm256_load_si256(IQ1S_SCALE_IDX.0[ib].as_ptr() as *const __m256i));
                    let q8_off = ib * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let q8b = _mm256_loadu_si256(yq as *const __m256i);
                        sumi[t] = _mm256_add_epi16(sumi[t], _mm256_maddubs_epi16(vls, _mm256_sign_epi8(q8b, q1b)));
                    }
                }
            }

            let dls16 = _mm_sign_epi16(ls16, _mm_or_si128(qh16, one16));
            let dls_pairs = _mm256_set_m128i(_mm_unpackhi_epi16(dls16, dls16), _mm_unpacklo_epi16(dls16, dls16));
            for t in 0..NT {
                let yt = &*acts[t].add(i);
                let d = yt.d * xd;
                let s32 = _mm256_madd_epi16(sumi[t], ones16_256);
                accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s32), accum[t]);
                let bprod = _mm256_madd_epi16(_mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i), dls_pairs);
                let mut s4 = _mm_add_epi32(_mm256_castsi256_si128(bprod), _mm256_extracti128_si256::<1>(bprod));
                s4 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32::<1>(s4));
                accum1[t] = d.mul_add(_mm_cvtsi128_si32(s4) as f32, accum1[t]);
            }
            xi = xi.add(50);
        }

        for t in 0..NT {
            *outs[t].add(r) = hsum8_ps(accum[t]) + IQ1S_DELTA * accum1[t];
        }
        w_row = w_row.add(row_bytes);
    }
}

// ---- IQ1_M x Q8_K (AVX2+FMA+F16C, optional BMI2 pdep/pext) ----

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1m_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let mone8 = _mm256_set1_epi8(1);
    let mask14 = _mm256_set1_epi8(14);
    let ones16 = _mm256_set1_epi16(1);
    let sc_shift = _mm256_set_epi64x(9, 3, 6, 0);
    let dsh = _mm_set_epi32(16, 20, 24, 28);
    let grid = IQ1S_GRID_U64.as_ptr();
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut accum1 = [[0.0f32; 8]; NT];
        let mut accum2 = [[0.0f32; 8]; NT];
        let mut xi = w_row;

        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let sc64 = (xi.add(48) as *const u64).read_unaligned();
            let scale_u16 =
                (((sc64 >> 12) & 0x000F) | ((sc64 >> 24) & 0x00F0) | ((sc64 >> 36) & 0x0F00) | ((sc64 >> 48) & 0xF000))
                    as u16;
            let xd = h2f_avx(scale_u16);
            let mut scv = _mm256_srlv_epi64(_mm256_set1_epi64x(sc64 as i64), sc_shift);
            scv = _mm256_or_si256(_mm256_and_si256(_mm256_add_epi8(scv, scv), mask14), mone8);

            let qs_base = xi;
            let qh_base = xi.add(32);

            if NT <= 4 {
                let mut sumi1 = [_mm256_setzero_si256(); NT];
                let mut sumi2 = [_mm256_setzero_si256(); NT];
                for ib in 0..8 {
                    let qs = qs_base.add(ib * 4);
                    let qh = qh_base.add(ib * 2);
                    let qh0 = *qh as usize;
                    let qh1 = *qh.add(1) as usize;
                    let q1b = _mm256_set_epi64x(
                        *grid.add(*qs.add(3) as usize | ((qh1 << 4) & 0x700)) as i64,
                        *grid.add(*qs.add(2) as usize | ((qh1 << 8) & 0x700)) as i64,
                        *grid.add(*qs.add(1) as usize | ((qh0 << 4) & 0x700)) as i64,
                        *grid.add(*qs as usize | ((qh0 << 8) & 0x700)) as i64,
                    );
                    let qh2 = (qh as *const u16).read_unaligned() as i32;
                    let dbits = _mm_srai_epi32::<31>(_mm_sllv_epi32(_mm_set1_epi32(qh2), dsh));
                    let delta = _mm256_or_si256(mone8, _mm256_cvtepi32_epi64(dbits));
                    let vsc8 =
                        _mm256_shuffle_epi8(scv, _mm256_load_si256(IQ1M_SCALE_IDX.0[ib].as_ptr() as *const __m256i));
                    let q8_off = ib * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let q8b = _mm256_loadu_si256(yq as *const __m256i);
                        sumi1[t] = _mm256_add_epi16(sumi1[t], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, q1b)));
                        sumi2[t] = _mm256_add_epi16(sumi2[t], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, delta)));
                    }
                }
                for t in 0..NT {
                    let d = _mm256_set1_ps((*acts[t].add(i)).d * xd);
                    let a1 = _mm256_fmadd_ps(
                        d,
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi1[t], ones16)),
                        _mm256_loadu_ps(accum1[t].as_ptr()),
                    );
                    let a2 = _mm256_fmadd_ps(
                        d,
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi2[t], ones16)),
                        _mm256_loadu_ps(accum2[t].as_ptr()),
                    );
                    _mm256_storeu_ps(accum1[t].as_mut_ptr(), a1);
                    _mm256_storeu_ps(accum2[t].as_mut_ptr(), a2);
                }
            } else {
                // Split NT > 4 into two spill-free groups (0..4 and 4..NT), caching decoded (q1b, delta) in L1.
                let mut dec_q1b = [_mm256_setzero_si256(); 8];
                let mut dec_delta = [_mm256_setzero_si256(); 8];
                {
                    let mut sumi1 = [_mm256_setzero_si256(); 4];
                    let mut sumi2 = [_mm256_setzero_si256(); 4];
                    for ib in 0..8 {
                        let qs = qs_base.add(ib * 4);
                        let qh = qh_base.add(ib * 2);
                        let qh0 = *qh as usize;
                        let qh1 = *qh.add(1) as usize;
                        let q1b = _mm256_set_epi64x(
                            *grid.add(*qs.add(3) as usize | ((qh1 << 4) & 0x700)) as i64,
                            *grid.add(*qs.add(2) as usize | ((qh1 << 8) & 0x700)) as i64,
                            *grid.add(*qs.add(1) as usize | ((qh0 << 4) & 0x700)) as i64,
                            *grid.add(*qs as usize | ((qh0 << 8) & 0x700)) as i64,
                        );
                        let qh2 = (qh as *const u16).read_unaligned() as i32;
                        let dbits = _mm_srai_epi32::<31>(_mm_sllv_epi32(_mm_set1_epi32(qh2), dsh));
                        let delta = _mm256_or_si256(mone8, _mm256_cvtepi32_epi64(dbits));
                        dec_q1b[ib] = q1b;
                        dec_delta[ib] = delta;
                        let vsc8 = _mm256_shuffle_epi8(
                            scv,
                            _mm256_load_si256(IQ1M_SCALE_IDX.0[ib].as_ptr() as *const __m256i),
                        );
                        let q8_off = ib * 32;
                        for t in 0..4 {
                            let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                            let q8b = _mm256_loadu_si256(yq as *const __m256i);
                            sumi1[t] =
                                _mm256_add_epi16(sumi1[t], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, q1b)));
                            sumi2[t] =
                                _mm256_add_epi16(sumi2[t], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, delta)));
                        }
                    }
                    for t in 0..4 {
                        let d = _mm256_set1_ps((*acts[t].add(i)).d * xd);
                        let a1 = _mm256_fmadd_ps(
                            d,
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi1[t], ones16)),
                            _mm256_loadu_ps(accum1[t].as_ptr()),
                        );
                        let a2 = _mm256_fmadd_ps(
                            d,
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi2[t], ones16)),
                            _mm256_loadu_ps(accum2[t].as_ptr()),
                        );
                        _mm256_storeu_ps(accum1[t].as_mut_ptr(), a1);
                        _mm256_storeu_ps(accum2[t].as_mut_ptr(), a2);
                    }
                }
                {
                    let mut sumi1 = [_mm256_setzero_si256(); 4];
                    let mut sumi2 = [_mm256_setzero_si256(); 4];
                    for ib in 0..8 {
                        let q1b = dec_q1b[ib];
                        let delta = dec_delta[ib];
                        let vsc8 = _mm256_shuffle_epi8(
                            scv,
                            _mm256_load_si256(IQ1M_SCALE_IDX.0[ib].as_ptr() as *const __m256i),
                        );
                        let q8_off = ib * 32;
                        for g in 0..(NT - 4) {
                            let yq = (*acts[4 + g].add(i)).qs.as_ptr().add(q8_off);
                            let q8b = _mm256_loadu_si256(yq as *const __m256i);
                            sumi1[g] =
                                _mm256_add_epi16(sumi1[g], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, q1b)));
                            sumi2[g] =
                                _mm256_add_epi16(sumi2[g], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, delta)));
                        }
                    }
                    for g in 0..(NT - 4) {
                        let t = 4 + g;
                        let d = _mm256_set1_ps((*acts[t].add(i)).d * xd);
                        let a1 = _mm256_fmadd_ps(
                            d,
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi1[g], ones16)),
                            _mm256_loadu_ps(accum1[t].as_ptr()),
                        );
                        let a2 = _mm256_fmadd_ps(
                            d,
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi2[g], ones16)),
                            _mm256_loadu_ps(accum2[t].as_ptr()),
                        );
                        _mm256_storeu_ps(accum1[t].as_mut_ptr(), a1);
                        _mm256_storeu_ps(accum2[t].as_mut_ptr(), a2);
                    }
                }
            }
            xi = xi.add(56);
        }

        for t in 0..NT {
            let v1 = hsum8_ps(_mm256_loadu_ps(accum1[t].as_ptr()));
            let v2 = hsum8_ps(_mm256_loadu_ps(accum2[t].as_ptr()));
            *outs[t].add(r) = v1 + IQ1M_DELTA * v2;
        }
        w_row = w_row.add(row_bytes);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
unsafe fn iq1m_rows_nt_bmi2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let mone8 = _mm256_set1_epi8(1);
    let mask14 = _mm256_set1_epi8(14);
    let ones16 = _mm256_set1_epi16(1);
    let sc_shift = _mm256_set_epi64x(9, 3, 6, 0);
    let grid = IQ1S_GRID_U64.as_ptr();
    let mut w_row = w.add(r0 * row_bytes);

    if NT == 1 {
        for r in r0..r1 {
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut xi = w_row;
            for i in 0..nb {
                _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
                let sc64 = (xi.add(48) as *const u64).read_unaligned();
                let scale_u16 = _pext_u64(sc64, 0xF000_F000_F000_F000u64) as u16;
                let xd = h2f_avx(scale_u16);
                let mut scv = _mm256_srlv_epi64(_mm256_set1_epi64x(sc64 as i64), sc_shift);
                scv = _mm256_or_si256(_mm256_and_si256(_mm256_add_epi8(scv, scv), mask14), mone8);
                let qs_base = xi;
                let qh_base = xi.add(32);
                let yt = &*acts[0].add(i);
                let yq_base = yt.qs.as_ptr();
                let mut s1a = _mm256_setzero_si256();
                let mut s1b = _mm256_setzero_si256();
                let mut s2a = _mm256_setzero_si256();
                let mut s2b = _mm256_setzero_si256();
                for ib in (0..8).step_by(2) {
                    let qs0 = (qs_base.add(ib * 4) as *const u32).read_unaligned() as u64;
                    let qs1 = (qs_base.add((ib + 1) * 4) as *const u32).read_unaligned() as u64;
                    let qh4 = (qh_base.add(ib * 2) as *const u32).read_unaligned() as u64;
                    let idx0 =
                        _pdep_u64(qs0, 0x00FF_00FF_00FF_00FFu64) | _pdep_u64(qh4 & 0x7777u64, 0x0F00_0F00_0F00_0F00u64);
                    let idx1 = _pdep_u64(qs1, 0x00FF_00FF_00FF_00FFu64)
                        | _pdep_u64((qh4 >> 16) & 0x7777u64, 0x0F00_0F00_0F00_0F00u64);
                    let q1b0 = _mm256_set_epi64x(
                        *grid.add((idx0 >> 48) as usize) as i64,
                        *grid.add(((idx0 >> 32) & 0xFFFF) as usize) as i64,
                        *grid.add(((idx0 >> 16) & 0xFFFF) as usize) as i64,
                        *grid.add((idx0 & 0xFFFF) as usize) as i64,
                    );
                    let q1b1 = _mm256_set_epi64x(
                        *grid.add((idx1 >> 48) as usize) as i64,
                        *grid.add(((idx1 >> 32) & 0xFFFF) as usize) as i64,
                        *grid.add(((idx1 >> 16) & 0xFFFF) as usize) as i64,
                        *grid.add((idx1 & 0xFFFF) as usize) as i64,
                    );
                    let dsign = _pdep_u64(qh4 & 0x8888_8888u64, 0xF0F0_F0F0_F0F0_F0F0u64);
                    let delta0 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_cvtsi32_si128(dsign as u32 as i32)));
                    let delta1 =
                        _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_cvtsi32_si128((dsign >> 32) as u32 as i32)));
                    let vsc0 =
                        _mm256_shuffle_epi8(scv, _mm256_load_si256(IQ1M_SCALE_IDX.0[ib].as_ptr() as *const __m256i));
                    let vsc1 = _mm256_shuffle_epi8(
                        scv,
                        _mm256_load_si256(IQ1M_SCALE_IDX.0[ib + 1].as_ptr() as *const __m256i),
                    );
                    let q8a = _mm256_loadu_si256(yq_base.add(ib * 32) as *const __m256i);
                    let q8b = _mm256_loadu_si256(yq_base.add(ib * 32 + 32) as *const __m256i);
                    s1a = _mm256_add_epi16(s1a, _mm256_maddubs_epi16(vsc0, _mm256_sign_epi8(q8a, q1b0)));
                    s2a = _mm256_add_epi16(s2a, _mm256_maddubs_epi16(vsc0, _mm256_sign_epi8(q8a, delta0)));
                    s1b = _mm256_add_epi16(s1b, _mm256_maddubs_epi16(vsc1, _mm256_sign_epi8(q8b, q1b1)));
                    s2b = _mm256_add_epi16(s2b, _mm256_maddubs_epi16(vsc1, _mm256_sign_epi8(q8b, delta1)));
                }
                let d = _mm256_set1_ps(yt.d * xd);
                acc1 =
                    _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_add_epi16(s1a, s1b), ones16)), acc1);
                acc2 =
                    _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_add_epi16(s2a, s2b), ones16)), acc2);
                xi = xi.add(56);
            }
            *outs[0].add(r) = hsum8_ps(acc1) + IQ1M_DELTA * hsum8_ps(acc2);
            w_row = w_row.add(row_bytes);
        }
        return;
    }

    for r in r0..r1 {
        let mut accum1 = [[0.0f32; 8]; NT];
        let mut accum2 = [[0.0f32; 8]; NT];
        let mut xi = w_row;

        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let sc64 = (xi.add(48) as *const u64).read_unaligned();
            let scale_u16 = _pext_u64(sc64, 0xF000_F000_F000_F000u64) as u16;
            let xd = h2f_avx(scale_u16);
            let mut scv = _mm256_srlv_epi64(_mm256_set1_epi64x(sc64 as i64), sc_shift);
            scv = _mm256_or_si256(_mm256_and_si256(_mm256_add_epi8(scv, scv), mask14), mone8);

            let qs_base = xi;
            let qh_base = xi.add(32);

            if NT <= 4 {
                let mut sumi1 = [_mm256_setzero_si256(); NT];
                let mut sumi2 = [_mm256_setzero_si256(); NT];
                for ib in 0..8 {
                    let qs4 = (qs_base.add(ib * 4) as *const u32).read_unaligned() as u64;
                    let qh2 = (qh_base.add(ib * 2) as *const u16).read_unaligned() as u64;
                    let idx =
                        _pdep_u64(qs4, 0x00FF_00FF_00FF_00FFu64) | _pdep_u64(qh2 & 0x7777u64, 0x0F00_0F00_0F00_0F00u64);
                    let q1b = _mm256_set_epi64x(
                        *grid.add((idx >> 48) as usize) as i64,
                        *grid.add(((idx >> 32) & 0xFFFF) as usize) as i64,
                        *grid.add(((idx >> 16) & 0xFFFF) as usize) as i64,
                        *grid.add((idx & 0xFFFF) as usize) as i64,
                    );
                    let dsign = _pdep_u64(qh2 & 0x8888u64, 0xF0F0_F0F0u64) as i32;
                    let delta = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_cvtsi32_si128(dsign)));
                    let vsc8 =
                        _mm256_shuffle_epi8(scv, _mm256_load_si256(IQ1M_SCALE_IDX.0[ib].as_ptr() as *const __m256i));
                    let q8_off = ib * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let q8b = _mm256_loadu_si256(yq as *const __m256i);
                        sumi1[t] = _mm256_add_epi16(sumi1[t], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, q1b)));
                        sumi2[t] = _mm256_add_epi16(sumi2[t], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, delta)));
                    }
                }
                for t in 0..NT {
                    let d = _mm256_set1_ps((*acts[t].add(i)).d * xd);
                    let a1 = _mm256_fmadd_ps(
                        d,
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi1[t], ones16)),
                        _mm256_loadu_ps(accum1[t].as_ptr()),
                    );
                    let a2 = _mm256_fmadd_ps(
                        d,
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi2[t], ones16)),
                        _mm256_loadu_ps(accum2[t].as_ptr()),
                    );
                    _mm256_storeu_ps(accum1[t].as_mut_ptr(), a1);
                    _mm256_storeu_ps(accum2[t].as_mut_ptr(), a2);
                }
            } else {
                let mut dec_q1b = [_mm256_setzero_si256(); 8];
                let mut dec_delta = [_mm256_setzero_si256(); 8];
                {
                    let mut sumi1 = [_mm256_setzero_si256(); 4];
                    let mut sumi2 = [_mm256_setzero_si256(); 4];
                    for ib in 0..8 {
                        let qs4 = (qs_base.add(ib * 4) as *const u32).read_unaligned() as u64;
                        let qh2 = (qh_base.add(ib * 2) as *const u16).read_unaligned() as u64;
                        let idx = _pdep_u64(qs4, 0x00FF_00FF_00FF_00FFu64)
                            | _pdep_u64(qh2 & 0x7777u64, 0x0F00_0F00_0F00_0F00u64);
                        let q1b = _mm256_set_epi64x(
                            *grid.add((idx >> 48) as usize) as i64,
                            *grid.add(((idx >> 32) & 0xFFFF) as usize) as i64,
                            *grid.add(((idx >> 16) & 0xFFFF) as usize) as i64,
                            *grid.add((idx & 0xFFFF) as usize) as i64,
                        );
                        let dsign = _pdep_u64(qh2 & 0x8888u64, 0xF0F0_F0F0u64) as i32;
                        let delta = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_cvtsi32_si128(dsign)));
                        dec_q1b[ib] = q1b;
                        dec_delta[ib] = delta;
                        let vsc8 = _mm256_shuffle_epi8(
                            scv,
                            _mm256_load_si256(IQ1M_SCALE_IDX.0[ib].as_ptr() as *const __m256i),
                        );
                        let q8_off = ib * 32;
                        for t in 0..4 {
                            let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                            let q8b = _mm256_loadu_si256(yq as *const __m256i);
                            sumi1[t] =
                                _mm256_add_epi16(sumi1[t], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, q1b)));
                            sumi2[t] =
                                _mm256_add_epi16(sumi2[t], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, delta)));
                        }
                    }
                    for t in 0..4 {
                        let d = _mm256_set1_ps((*acts[t].add(i)).d * xd);
                        let a1 = _mm256_fmadd_ps(
                            d,
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi1[t], ones16)),
                            _mm256_loadu_ps(accum1[t].as_ptr()),
                        );
                        let a2 = _mm256_fmadd_ps(
                            d,
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi2[t], ones16)),
                            _mm256_loadu_ps(accum2[t].as_ptr()),
                        );
                        _mm256_storeu_ps(accum1[t].as_mut_ptr(), a1);
                        _mm256_storeu_ps(accum2[t].as_mut_ptr(), a2);
                    }
                }
                {
                    let mut sumi1 = [_mm256_setzero_si256(); 4];
                    let mut sumi2 = [_mm256_setzero_si256(); 4];
                    for ib in 0..8 {
                        let q1b = dec_q1b[ib];
                        let delta = dec_delta[ib];
                        let vsc8 = _mm256_shuffle_epi8(
                            scv,
                            _mm256_load_si256(IQ1M_SCALE_IDX.0[ib].as_ptr() as *const __m256i),
                        );
                        let q8_off = ib * 32;
                        for g in 0..(NT - 4) {
                            let yq = (*acts[4 + g].add(i)).qs.as_ptr().add(q8_off);
                            let q8b = _mm256_loadu_si256(yq as *const __m256i);
                            sumi1[g] =
                                _mm256_add_epi16(sumi1[g], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, q1b)));
                            sumi2[g] =
                                _mm256_add_epi16(sumi2[g], _mm256_maddubs_epi16(vsc8, _mm256_sign_epi8(q8b, delta)));
                        }
                    }
                    for g in 0..(NT - 4) {
                        let t = 4 + g;
                        let d = _mm256_set1_ps((*acts[t].add(i)).d * xd);
                        let a1 = _mm256_fmadd_ps(
                            d,
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi1[g], ones16)),
                            _mm256_loadu_ps(accum1[t].as_ptr()),
                        );
                        let a2 = _mm256_fmadd_ps(
                            d,
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(sumi2[g], ones16)),
                            _mm256_loadu_ps(accum2[t].as_ptr()),
                        );
                        _mm256_storeu_ps(accum1[t].as_mut_ptr(), a1);
                        _mm256_storeu_ps(accum2[t].as_mut_ptr(), a2);
                    }
                }
            }
            xi = xi.add(56);
        }

        for t in 0..NT {
            let v1 = hsum8_ps(_mm256_loadu_ps(accum1[t].as_ptr()));
            let v2 = hsum8_ps(_mm256_loadu_ps(accum2[t].as_ptr()));
            *outs[t].add(r) = v1 + IQ1M_DELTA * v2;
        }
        w_row = w_row.add(row_bytes);
    }
}

// ---- IQ2_XXS / IQ2_XS / IQ2_S x Q8_K (AVX2+FMA+F16C, tandem.cpp decode-once) ----

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq2xxs_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let grid = IQ2XXS_GRID_U64.as_ptr();
    let s64 = EVEN_SIGNS_U64.as_ptr();
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut acc = [_mm256_setzero_ps(); NT];
        let mut xi = w_row;
        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let xd = h2f_avx((xi as *const u16).read_unaligned());
            let mut isum = [_mm256_setzero_si256(); NT];
            if NT <= 2 {
                let mut isum1 = [_mm256_setzero_si256(); NT];
                for j in (0..8).step_by(2) {
                    let p0 = xi.add(2 + j * 8);
                    let a1_0 = (p0.add(4) as *const u32).read_unaligned();
                    let cq0 = _mm256_set_epi64x(
                        *grid.add(*p0.add(3) as usize) as i64,
                        *grid.add(*p0.add(2) as usize) as i64,
                        *grid.add(*p0.add(1) as usize) as i64,
                        *grid.add(*p0 as usize) as i64,
                    );
                    let cs0 = _mm256_set_epi64x(
                        *s64.add(((a1_0 >> 21) & 127) as usize) as i64,
                        *s64.add(((a1_0 >> 14) & 127) as usize) as i64,
                        *s64.add(((a1_0 >> 7) & 127) as usize) as i64,
                        *s64.add((a1_0 & 127) as usize) as i64,
                    );
                    let csc0 = _mm256_set1_epi16((2 * (a1_0 >> 28) + 1) as i16);
                    let p1 = xi.add(2 + (j + 1) * 8);
                    let a1_1 = (p1.add(4) as *const u32).read_unaligned();
                    let cq1 = _mm256_set_epi64x(
                        *grid.add(*p1.add(3) as usize) as i64,
                        *grid.add(*p1.add(2) as usize) as i64,
                        *grid.add(*p1.add(1) as usize) as i64,
                        *grid.add(*p1 as usize) as i64,
                    );
                    let cs1 = _mm256_set_epi64x(
                        *s64.add(((a1_1 >> 21) & 127) as usize) as i64,
                        *s64.add(((a1_1 >> 14) & 127) as usize) as i64,
                        *s64.add(((a1_1 >> 7) & 127) as usize) as i64,
                        *s64.add((a1_1 & 127) as usize) as i64,
                    );
                    let csc1 = _mm256_set1_epi16((2 * (a1_1 >> 28) + 1) as i16);
                    let q8_off = j * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let a0 = _mm256_loadu_si256(yq as *const __m256i);
                        let a1 = _mm256_loadu_si256(yq.add(32) as *const __m256i);
                        isum[t] = _mm256_add_epi32(
                            isum[t],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(cq0, _mm256_sign_epi8(a0, cs0)), csc0),
                        );
                        isum1[t] = _mm256_add_epi32(
                            isum1[t],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(cq1, _mm256_sign_epi8(a1, cs1)), csc1),
                        );
                    }
                }
                for t in 0..NT {
                    isum[t] = _mm256_add_epi32(isum[t], isum1[t]);
                }
            } else {
                for j in 0..8 {
                    let p = xi.add(2 + j * 8);
                    let g0 = *p as usize;
                    let g1 = *p.add(1) as usize;
                    let g2 = *p.add(2) as usize;
                    let g3 = *p.add(3) as usize;
                    let a1 = (p.add(4) as *const u32).read_unaligned();
                    let cq = _mm256_set_epi64x(
                        *grid.add(g3) as i64,
                        *grid.add(g2) as i64,
                        *grid.add(g1) as i64,
                        *grid.add(g0) as i64,
                    );
                    let cs = _mm256_set_epi64x(
                        *s64.add(((a1 >> 21) & 127) as usize) as i64,
                        *s64.add(((a1 >> 14) & 127) as usize) as i64,
                        *s64.add(((a1 >> 7) & 127) as usize) as i64,
                        *s64.add((a1 & 127) as usize) as i64,
                    );
                    let csc = _mm256_set1_epi16((2 * (a1 >> 28) + 1) as i16);
                    let q8_off = j * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let a = _mm256_loadu_si256(yq as *const __m256i);
                        let p16 = _mm256_maddubs_epi16(cq, _mm256_sign_epi8(a, cs));
                        isum[t] = _mm256_add_epi32(isum[t], _mm256_madd_epi16(p16, csc));
                    }
                }
            }
            for t in 0..NT {
                let d = xd * (*acts[t].add(i)).d;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(isum[t]), acc[t]);
            }
            xi = xi.add(66);
        }
        for t in 0..NT {
            *outs[t].add(r) = IQ2_FACTOR * hsum8_ps(acc[t]);
        }
        w_row = w_row.add(row_bytes);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq2xs_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let grid = IQ2XS_GRID_U64.as_ptr();
    let s64 = EVEN_SIGNS_U64.as_ptr();
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut acc = [_mm256_setzero_ps(); NT];
        let mut xi = w_row;
        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let xd = h2f_avx((xi as *const u16).read_unaligned());
            let mut isum = [_mm256_setzero_si256(); NT];
            for j in 0..8 {
                let qp = xi.add(2 + j * 8) as *const u16;
                let q0 = qp.read_unaligned() as usize;
                let q1 = qp.add(1).read_unaligned() as usize;
                let q2 = qp.add(2).read_unaligned() as usize;
                let q3 = qp.add(3).read_unaligned() as usize;
                let cq = _mm256_set_epi64x(
                    *grid.add(q3 & 511) as i64,
                    *grid.add(q2 & 511) as i64,
                    *grid.add(q1 & 511) as i64,
                    *grid.add(q0 & 511) as i64,
                );
                let cs = _mm256_set_epi64x(
                    *s64.add(q3 >> 9) as i64,
                    *s64.add(q2 >> 9) as i64,
                    *s64.add(q1 >> 9) as i64,
                    *s64.add(q0 >> 9) as i64,
                );
                let scb = *xi.add(66 + j);
                let csc = _mm256_setr_m128i(
                    _mm_set1_epi16((2 * (scb & 15) + 1) as i16),
                    _mm_set1_epi16((2 * (scb >> 4) + 1) as i16),
                );
                let q8_off = j * 32;
                for t in 0..NT {
                    let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                    let a = _mm256_loadu_si256(yq as *const __m256i);
                    let p16 = _mm256_maddubs_epi16(cq, _mm256_sign_epi8(a, cs));
                    isum[t] = _mm256_add_epi32(isum[t], _mm256_madd_epi16(p16, csc));
                }
            }
            for t in 0..NT {
                let d = xd * (*acts[t].add(i)).d;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(isum[t]), acc[t]);
            }
            xi = xi.add(74);
        }
        for t in 0..NT {
            *outs[t].add(r) = IQ2_FACTOR * hsum8_ps(acc[t]);
        }
        w_row = w_row.add(row_bytes);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq2s_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let grid = IQ2S_GRID_U64.as_ptr();
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut acc = [_mm256_setzero_ps(); NT];
        let mut xi = w_row;
        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let xd = h2f_avx((xi as *const u16).read_unaligned());
            let mut isum = [_mm256_setzero_si256(); NT];
            for j in 0..8 {
                let qs = xi.add(2 + j * 4);
                let qh = *xi.add(66 + j) as usize;
                let cq = _mm256_set_epi64x(
                    *grid.add(*qs.add(3) as usize | ((qh << 2) & 0x300)) as i64,
                    *grid.add(*qs.add(2) as usize | ((qh << 4) & 0x300)) as i64,
                    *grid.add(*qs.add(1) as usize | ((qh << 6) & 0x300)) as i64,
                    *grid.add(*qs as usize | ((qh << 8) & 0x300)) as i64,
                );
                let cs = signs_from_bits_avx(xi.add(34 + j * 4));
                let scb = *xi.add(74 + j);
                let csc = _mm256_setr_m128i(
                    _mm_set1_epi16((2 * (scb & 15) + 1) as i16),
                    _mm_set1_epi16((2 * (scb >> 4) + 1) as i16),
                );
                let q8_off = j * 32;
                for t in 0..NT {
                    let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                    let a = _mm256_loadu_si256(yq as *const __m256i);
                    let p16 = _mm256_maddubs_epi16(cq, _mm256_sign_epi8(a, cs));
                    isum[t] = _mm256_add_epi32(isum[t], _mm256_madd_epi16(p16, csc));
                }
            }
            for t in 0..NT {
                let d = xd * (*acts[t].add(i)).d;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(isum[t]), acc[t]);
            }
            xi = xi.add(82);
        }
        for t in 0..NT {
            *outs[t].add(r) = IQ2_FACTOR * hsum8_ps(acc[t]);
        }
        w_row = w_row.add(row_bytes);
    }
}

// ---- IQ3_XXS / IQ3_S / IQ4_XS x Q8_K (AVX2+FMA+F16C, basalt + tandem.cpp decode-once) ----

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq3xxs_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let grid = IQ3XXS_GRID_U32.as_ptr();
    let s64 = EVEN_SIGNS_U64.as_ptr();
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut acc = [_mm256_setzero_ps(); NT];
        let mut xi = w_row;
        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let xd = h2f_avx((xi as *const u16).read_unaligned());
            let mut isum = [_mm256_setzero_si256(); NT];
            if NT <= 2 {
                let mut isum1 = [_mm256_setzero_si256(); NT];
                for j in (0..8).step_by(2) {
                    let q0 = xi.add(2 + j * 8);
                    let w0 = (xi.add(66 + j * 4) as *const u32).read_unaligned();
                    let cq0 = _mm256_set_epi32(
                        *grid.add(*q0.add(7) as usize) as i32,
                        *grid.add(*q0.add(6) as usize) as i32,
                        *grid.add(*q0.add(5) as usize) as i32,
                        *grid.add(*q0.add(4) as usize) as i32,
                        *grid.add(*q0.add(3) as usize) as i32,
                        *grid.add(*q0.add(2) as usize) as i32,
                        *grid.add(*q0.add(1) as usize) as i32,
                        *grid.add(*q0 as usize) as i32,
                    );
                    let cs0 = _mm256_set_epi64x(
                        *s64.add(((w0 >> 21) & 127) as usize) as i64,
                        *s64.add(((w0 >> 14) & 127) as usize) as i64,
                        *s64.add(((w0 >> 7) & 127) as usize) as i64,
                        *s64.add((w0 & 127) as usize) as i64,
                    );
                    let csc0 = _mm256_set1_epi16((2 * (w0 >> 28) + 1) as i16);

                    let q1 = xi.add(2 + (j + 1) * 8);
                    let w1 = (xi.add(66 + (j + 1) * 4) as *const u32).read_unaligned();
                    let cq1 = _mm256_set_epi32(
                        *grid.add(*q1.add(7) as usize) as i32,
                        *grid.add(*q1.add(6) as usize) as i32,
                        *grid.add(*q1.add(5) as usize) as i32,
                        *grid.add(*q1.add(4) as usize) as i32,
                        *grid.add(*q1.add(3) as usize) as i32,
                        *grid.add(*q1.add(2) as usize) as i32,
                        *grid.add(*q1.add(1) as usize) as i32,
                        *grid.add(*q1 as usize) as i32,
                    );
                    let cs1 = _mm256_set_epi64x(
                        *s64.add(((w1 >> 21) & 127) as usize) as i64,
                        *s64.add(((w1 >> 14) & 127) as usize) as i64,
                        *s64.add(((w1 >> 7) & 127) as usize) as i64,
                        *s64.add((w1 & 127) as usize) as i64,
                    );
                    let csc1 = _mm256_set1_epi16((2 * (w1 >> 28) + 1) as i16);
                    let q8_off = j * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let a0 = _mm256_loadu_si256(yq as *const __m256i);
                        let a1 = _mm256_loadu_si256(yq.add(32) as *const __m256i);
                        isum[t] = _mm256_add_epi32(
                            isum[t],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(cq0, _mm256_sign_epi8(a0, cs0)), csc0),
                        );
                        isum1[t] = _mm256_add_epi32(
                            isum1[t],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(cq1, _mm256_sign_epi8(a1, cs1)), csc1),
                        );
                    }
                }
                for t in 0..NT {
                    isum[t] = _mm256_add_epi32(isum[t], isum1[t]);
                }
            } else {
                for j in 0..8 {
                    let q = xi.add(2 + j * 8);
                    let w0 = (xi.add(66 + j * 4) as *const u32).read_unaligned();
                    let cq = _mm256_set_epi32(
                        *grid.add(*q.add(7) as usize) as i32,
                        *grid.add(*q.add(6) as usize) as i32,
                        *grid.add(*q.add(5) as usize) as i32,
                        *grid.add(*q.add(4) as usize) as i32,
                        *grid.add(*q.add(3) as usize) as i32,
                        *grid.add(*q.add(2) as usize) as i32,
                        *grid.add(*q.add(1) as usize) as i32,
                        *grid.add(*q as usize) as i32,
                    );
                    let cs = _mm256_set_epi64x(
                        *s64.add(((w0 >> 21) & 127) as usize) as i64,
                        *s64.add(((w0 >> 14) & 127) as usize) as i64,
                        *s64.add(((w0 >> 7) & 127) as usize) as i64,
                        *s64.add((w0 & 127) as usize) as i64,
                    );
                    let csc = _mm256_set1_epi16((2 * (w0 >> 28) + 1) as i16);
                    let q8_off = j * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let a = _mm256_loadu_si256(yq as *const __m256i);
                        isum[t] = _mm256_add_epi32(
                            isum[t],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(cq, _mm256_sign_epi8(a, cs)), csc),
                        );
                    }
                }
            }
            for t in 0..NT {
                let d = xd * (*acts[t].add(i)).d;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(isum[t]), acc[t]);
            }
            xi = xi.add(98);
        }
        for t in 0..NT {
            *outs[t].add(r) = IQ3_XXS_FACTOR * hsum8_ps(acc[t]);
        }
        w_row = w_row.add(row_bytes);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq3s_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let grid = IQ3S_GRID_U32.as_ptr();
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut acc = [_mm256_setzero_ps(); NT];
        let mut xi = w_row;
        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let xd = h2f_avx((xi as *const u16).read_unaligned());
            let mut isum = [_mm256_setzero_si256(); NT];
            for j in 0..8 {
                let qs = xi.add(2 + j * 8);
                let qh = *xi.add(66 + j) as usize;
                let cq = _mm256_set_epi32(
                    *grid.add(*qs.add(7) as usize | ((qh << 1) & 0x100)) as i32,
                    *grid.add(*qs.add(6) as usize | ((qh << 2) & 0x100)) as i32,
                    *grid.add(*qs.add(5) as usize | ((qh << 3) & 0x100)) as i32,
                    *grid.add(*qs.add(4) as usize | ((qh << 4) & 0x100)) as i32,
                    *grid.add(*qs.add(3) as usize | ((qh << 5) & 0x100)) as i32,
                    *grid.add(*qs.add(2) as usize | ((qh << 6) & 0x100)) as i32,
                    *grid.add(*qs.add(1) as usize | ((qh << 7) & 0x100)) as i32,
                    *grid.add(*qs as usize | ((qh << 8) & 0x100)) as i32,
                );
                let cs = signs_from_bits_avx(xi.add(74 + j * 4));
                let scb = *xi.add(106 + (j >> 1));
                let csc = _mm256_set1_epi16((2 * ((scb >> (4 * (j & 1))) & 15) + 1) as i16);
                let q8_off = j * 32;
                for t in 0..NT {
                    let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                    let a = _mm256_loadu_si256(yq as *const __m256i);
                    isum[t] = _mm256_add_epi32(
                        isum[t],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(cq, _mm256_sign_epi8(a, cs)), csc),
                    );
                }
            }
            for t in 0..NT {
                let d = xd * (*acts[t].add(i)).d;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(isum[t]), acc[t]);
            }
            xi = xi.add(110);
        }
        for t in 0..NT {
            *outs[t].add(r) = hsum8_ps(acc[t]);
        }
        w_row = w_row.add(row_bytes);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4xs_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let values = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let m4 = _mm256_set1_epi8(0x0F);
    let nibble = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut acc = [_mm256_setzero_ps(); NT];
        let mut xi = w_row;
        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let xd = h2f_avx((xi as *const u16).read_unaligned());
            let sh = (xi.add(2) as *const u16).read_unaligned() as i32;
            let mut isum = [_mm256_setzero_si256(); NT];
            if NT <= 2 {
                let mut isum1 = [_mm256_setzero_si256(); NT];
                for j in (0..8).step_by(2) {
                    let bits0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(xi.add(8 + 16 * j) as *const __m128i));
                    let q4_0 = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits0, nibble), m4));
                    let g0 = _mm256_abs_epi8(q4_0);
                    let ls0 = ((*xi.add(4 + (j >> 1)) & 0x0F) as i32) | (((sh >> (2 * j)) & 3) << 4);
                    let sc0 = _mm256_set1_epi16((ls0 - 32) as i16);

                    let j1 = j + 1;
                    let bits1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(xi.add(8 + 16 * j1) as *const __m128i));
                    let q4_1 = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits1, nibble), m4));
                    let g1 = _mm256_abs_epi8(q4_1);
                    let ls1 = ((*xi.add(4 + (j1 >> 1)) >> 4) as i32) | (((sh >> (2 * j1)) & 3) << 4);
                    let sc1 = _mm256_set1_epi16((ls1 - 32) as i16);

                    let q8_off = j * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let a0 = _mm256_loadu_si256(yq as *const __m256i);
                        let a1 = _mm256_loadu_si256(yq.add(32) as *const __m256i);
                        isum[t] = _mm256_add_epi32(
                            isum[t],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(g0, _mm256_sign_epi8(a0, q4_0)), sc0),
                        );
                        isum1[t] = _mm256_add_epi32(
                            isum1[t],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(g1, _mm256_sign_epi8(a1, q4_1)), sc1),
                        );
                    }
                }
                for t in 0..NT {
                    isum[t] = _mm256_add_epi32(isum[t], isum1[t]);
                }
            } else {
                for j in 0..8 {
                    let bits = _mm256_broadcastsi128_si256(_mm_loadu_si128(xi.add(8 + 16 * j) as *const __m128i));
                    let q4 = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4));
                    let g = _mm256_abs_epi8(q4);
                    let ls = (((*xi.add(4 + (j >> 1)) >> (4 * (j & 1))) & 0x0F) as i32) | (((sh >> (2 * j)) & 3) << 4);
                    let sc = _mm256_set1_epi16((ls - 32) as i16);
                    let q8_off = j * 32;
                    for t in 0..NT {
                        let yq = (*acts[t].add(i)).qs.as_ptr().add(q8_off);
                        let a = _mm256_loadu_si256(yq as *const __m256i);
                        isum[t] = _mm256_add_epi32(
                            isum[t],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(a, q4)), sc),
                        );
                    }
                }
            }
            for t in 0..NT {
                let d = xd * (*acts[t].add(i)).d;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(isum[t]), acc[t]);
            }
            xi = xi.add(136);
        }
        for t in 0..NT {
            *outs[t].add(r) = hsum8_ps(acc[t]);
        }
        w_row = w_row.add(row_bytes);
    }
}

// ---- Q2_K x Q8_K (AVX2+FMA+F16C, scale-folded multi-token LUT from basalt) ----

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q2k_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    let m4 = _mm_set1_epi8(0xF);
    let mut w_row = w.add(r0 * row_bytes);

    if NT == 1 {
        let sh0 = _mm256_load_si256(SHUFFLE_Q2K.0.as_ptr() as *const __m256i);
        let sh1 = _mm256_load_si256(SHUFFLE_Q2K.0.as_ptr().add(32) as *const __m256i);
        let sh2 = _mm256_load_si256(SHUFFLE_Q2K.0.as_ptr().add(64) as *const __m256i);
        let sh3 = _mm256_load_si256(SHUFFLE_Q2K.0.as_ptr().add(96) as *const __m256i);
        for r in r0..r1 {
            let mut acc = _mm256_setzero_ps();
            let mut xi = w_row;
            for i in 0..nb {
                _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
                let (xd, xdmin) = half_pair_avx(xi.add(80));
                let ms = _mm_loadu_si128(xi as *const __m128i);
                let scales8 = _mm_and_si128(ms, m4);
                let mins8 = _mm_and_si128(_mm_srli_epi16::<4>(ms), m4);
                let mins = _mm256_cvtepi8_epi16(mins8);
                let yt = &*acts[0].add(i);
                let prod = _mm256_madd_epi16(mins, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(-yt.d * xdmin), _mm256_cvtepi32_ps(prod), acc);

                let all_scales = _mm256_cvtepi8_epi16(scales8);
                let l_sc = _mm256_extracti128_si256::<0>(all_scales);
                let h_sc = _mm256_extracti128_si256::<1>(all_scales);
                let sc = [_mm256_set_m128i(l_sc, l_sc), _mm256_set_m128i(h_sc, h_sc)];
                let yq = yt.qs.as_ptr();
                let mut sumi = _mm256_setzero_si256();
                for j in 0..2 {
                    let q2b = _mm256_loadu_si256(xi.add(16 + j * 32) as *const __m256i);
                    let p0 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(q2b, m3),
                            _mm256_loadu_si256(yq.add(j * 128) as *const __m256i),
                        ),
                        _mm256_shuffle_epi8(sc[j], sh0),
                    );
                    let p1 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16::<2>(q2b), m3),
                            _mm256_loadu_si256(yq.add(j * 128 + 32) as *const __m256i),
                        ),
                        _mm256_shuffle_epi8(sc[j], sh1),
                    );
                    let p2 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(q2b), m3),
                            _mm256_loadu_si256(yq.add(j * 128 + 64) as *const __m256i),
                        ),
                        _mm256_shuffle_epi8(sc[j], sh2),
                    );
                    let p3 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16::<6>(q2b), m3),
                            _mm256_loadu_si256(yq.add(j * 128 + 96) as *const __m256i),
                        ),
                        _mm256_shuffle_epi8(sc[j], sh3),
                    );
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
                }
                acc = _mm256_fmadd_ps(_mm256_set1_ps(yt.d * xd), _mm256_cvtepi32_ps(sumi), acc);
                xi = xi.add(84);
            }
            *outs[0].add(r) = hsum8_ps(acc);
            w_row = w_row.add(row_bytes);
        }
        return;
    }

    let ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    let od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    let ones = _mm256_set1_epi16(1);

    for r in r0..r1 {
        let mut acc = [[0.0f32; 8]; NT];
        let mut xi = w_row;
        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let (xd, xdmin) = half_pair_avx(xi.add(80));
            let ms = _mm_loadu_si128(xi as *const __m128i);
            let scales8 = _mm_and_si128(ms, m4);
            let mins8 = _mm_and_si128(_mm_srli_epi16::<4>(ms), m4);
            let mins = _mm256_cvtepi8_epi16(mins8);
            for t in 0..NT {
                let yt = &*acts[t].add(i);
                let prod = _mm256_madd_epi16(mins, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                let a = _mm256_fmadd_ps(
                    _mm256_set1_ps(-yt.d * xdmin),
                    _mm256_cvtepi32_ps(prod),
                    _mm256_loadu_ps(acc[t].as_ptr()),
                );
                _mm256_storeu_ps(acc[t].as_mut_ptr(), a);
            }

            let ev = _mm_shuffle_epi8(scales8, ev_idx);
            let od = _mm_shuffle_epi8(scales8, od_idx);
            let s1 = _mm256_set_m128i(od, ev);
            let s2 = _mm256_add_epi8(s1, s1);
            let s3 = _mm256_add_epi8(s2, s1);
            let p01 = _mm256_unpacklo_epi8(_mm256_setzero_si256(), s1);
            let p23 = _mm256_unpacklo_epi8(s2, s3);
            let lut0 = _mm256_unpacklo_epi16(p01, p23);
            let lut1 = _mm256_unpackhi_epi16(p01, p23);

            let q2_0 = _mm256_loadu_si256(xi.add(16) as *const __m256i);
            let q2s0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(q2_0, m3));
            let q2s1 =
                _mm256_shuffle_epi8(_mm256_srli_si256::<4>(lut0), _mm256_and_si256(_mm256_srli_epi16::<2>(q2_0), m3));
            let q2s2 =
                _mm256_shuffle_epi8(_mm256_srli_si256::<8>(lut0), _mm256_and_si256(_mm256_srli_epi16::<4>(q2_0), m3));
            let q2s3 =
                _mm256_shuffle_epi8(_mm256_srli_si256::<12>(lut0), _mm256_and_si256(_mm256_srli_epi16::<6>(q2_0), m3));

            let q2_1 = _mm256_loadu_si256(xi.add(48) as *const __m256i);
            let q2s4 = _mm256_shuffle_epi8(lut1, _mm256_and_si256(q2_1, m3));
            let q2s5 =
                _mm256_shuffle_epi8(_mm256_srli_si256::<4>(lut1), _mm256_and_si256(_mm256_srli_epi16::<2>(q2_1), m3));
            let q2s6 =
                _mm256_shuffle_epi8(_mm256_srli_si256::<8>(lut1), _mm256_and_si256(_mm256_srli_epi16::<4>(q2_1), m3));
            let q2s7 =
                _mm256_shuffle_epi8(_mm256_srli_si256::<12>(lut1), _mm256_and_si256(_mm256_srli_epi16::<6>(q2_1), m3));

            for t in 0..NT {
                let yt = &*acts[t].add(i);
                let yq = yt.qs.as_ptr();
                let p0 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(q2s0, _mm256_loadu_si256(yq as *const __m256i)),
                    _mm256_maddubs_epi16(q2s1, _mm256_loadu_si256(yq.add(32) as *const __m256i)),
                );
                let p1 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(q2s2, _mm256_loadu_si256(yq.add(64) as *const __m256i)),
                    _mm256_maddubs_epi16(q2s3, _mm256_loadu_si256(yq.add(96) as *const __m256i)),
                );
                let p2 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(q2s4, _mm256_loadu_si256(yq.add(128) as *const __m256i)),
                    _mm256_maddubs_epi16(q2s5, _mm256_loadu_si256(yq.add(160) as *const __m256i)),
                );
                let p3 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(q2s6, _mm256_loadu_si256(yq.add(192) as *const __m256i)),
                    _mm256_maddubs_epi16(q2s7, _mm256_loadu_si256(yq.add(224) as *const __m256i)),
                );
                let sumi = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(ones, p0), _mm256_madd_epi16(ones, p1)),
                    _mm256_add_epi32(_mm256_madd_epi16(ones, p2), _mm256_madd_epi16(ones, p3)),
                );
                let a = _mm256_fmadd_ps(
                    _mm256_set1_ps(yt.d * xd),
                    _mm256_cvtepi32_ps(sumi),
                    _mm256_loadu_ps(acc[t].as_ptr()),
                );
                _mm256_storeu_ps(acc[t].as_mut_ptr(), a);
            }
            xi = xi.add(84);
        }
        for t in 0..NT {
            *outs[t].add(r) = hsum8_ps(_mm256_loadu_ps(acc[t].as_ptr()));
        }
        w_row = w_row.add(row_bytes);
    }
}

// ---- Q4_K x Q8_K (AVX2+FMA+F16C, basalt half-block decode-once) ----

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4k_rows_nt_avx2<const NT: usize>(
    w: *const u8,
    row_bytes: usize,
    nb: usize,
    acts: &[*const BlockQ8K; NT],
    outs: &[*mut f32; NT],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    const KMASK1: u32 = 0x3F3F_3F3F;
    const KMASK2: u32 = 0x0F0F_0F0F;
    const KMASK3: u32 = 0x0303_0303;
    let m4 = _mm256_set1_epi8(0xF);
    let sh = |k: usize| _mm256_load_si256(SHUFFLE_K4.0.as_ptr().add(k * 32) as *const __m256i);
    let mut w_row = w.add(r0 * row_bytes);

    for r in r0..r1 {
        let mut acc = [[0.0f32; 8]; NT];
        let mut acc_m = [[0.0f32; 4]; NT];
        let mut xi = w_row;
        for i in 0..nb {
            _mm_prefetch(xi.add(2048) as *const i8, _MM_HINT_T0);
            let (xd, xdmin) = half_pair_avx(xi);
            let sc_ptr = xi.add(4) as *const u32;
            let u0 = sc_ptr.read_unaligned();
            let u1 = sc_ptr.add(1).read_unaligned();
            let u2 = sc_ptr.add(2).read_unaligned();
            let ut3 = ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4);
            let ut2 = u1 & KMASK1;
            let ut1 = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4);
            let ut0 = u0 & KMASK1;
            let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(ut3 as i32, ut2 as i32, ut1 as i32, ut0 as i32));
            let mins = _mm256_extracti128_si256::<1>(mins_and_scales);
            let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
            let scales = _mm256_set_m128i(sc128, sc128);

            for t in 0..NT {
                let yt = &*acts[t].add(i);
                let q8sums = _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i);
                let q8s = _mm_hadd_epi16(_mm256_extracti128_si256::<0>(q8sums), _mm256_extracti128_si256::<1>(q8sums));
                let prod = _mm_madd_epi16(mins, q8s);
                let am =
                    _mm_fmadd_ps(_mm_set1_ps(-yt.d * xdmin), _mm_cvtepi32_ps(prod), _mm_loadu_ps(acc_m[t].as_ptr()));
                _mm_storeu_ps(acc_m[t].as_mut_ptr(), am);
            }

            let mut sumi_buf = [[0i32; 8]; NT];
            // First half (sub-blocks 0..3)
            {
                let qb0 = _mm256_loadu_si256(xi.add(16) as *const __m256i);
                let qb1 = _mm256_loadu_si256(xi.add(48) as *const __m256i);
                let q0 = _mm256_and_si256(qb0, m4);
                let q1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qb0), m4);
                let q2 = _mm256_and_si256(qb1, m4);
                let q3 = _mm256_and_si256(_mm256_srli_epi16::<4>(qb1), m4);
                let s0 = _mm256_shuffle_epi8(scales, sh(0));
                let s1 = _mm256_shuffle_epi8(scales, sh(1));
                let s2 = _mm256_shuffle_epi8(scales, sh(2));
                let s3 = _mm256_shuffle_epi8(scales, sh(3));
                for t in 0..NT {
                    let yq = (*acts[t].add(i)).qs.as_ptr();
                    let a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(yq as *const __m256i)), s0);
                    let a1 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q1, _mm256_loadu_si256(yq.add(32) as *const __m256i)),
                        s1,
                    );
                    let a0 = _mm256_add_epi32(
                        a0,
                        _mm256_madd_epi16(
                            _mm256_maddubs_epi16(q2, _mm256_loadu_si256(yq.add(64) as *const __m256i)),
                            s2,
                        ),
                    );
                    let a1 = _mm256_add_epi32(
                        a1,
                        _mm256_madd_epi16(
                            _mm256_maddubs_epi16(q3, _mm256_loadu_si256(yq.add(96) as *const __m256i)),
                            s3,
                        ),
                    );
                    _mm256_storeu_si256(sumi_buf[t].as_mut_ptr() as *mut __m256i, _mm256_add_epi32(a0, a1));
                }
            }
            // Second half (sub-blocks 4..7)
            {
                let qb2 = _mm256_loadu_si256(xi.add(80) as *const __m256i);
                let qb3 = _mm256_loadu_si256(xi.add(112) as *const __m256i);
                let q4 = _mm256_and_si256(qb2, m4);
                let q5 = _mm256_and_si256(_mm256_srli_epi16::<4>(qb2), m4);
                let q6 = _mm256_and_si256(qb3, m4);
                let q7 = _mm256_and_si256(_mm256_srli_epi16::<4>(qb3), m4);
                let s4 = _mm256_shuffle_epi8(scales, sh(4));
                let s5 = _mm256_shuffle_epi8(scales, sh(5));
                let s6 = _mm256_shuffle_epi8(scales, sh(6));
                let s7 = _mm256_shuffle_epi8(scales, sh(7));
                for t in 0..NT {
                    let yt = &*acts[t].add(i);
                    let yq = yt.qs.as_ptr();
                    let a0 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q4, _mm256_loadu_si256(yq.add(128) as *const __m256i)),
                        s4,
                    );
                    let a1 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q5, _mm256_loadu_si256(yq.add(160) as *const __m256i)),
                        s5,
                    );
                    let a0 = _mm256_add_epi32(
                        a0,
                        _mm256_madd_epi16(
                            _mm256_maddubs_epi16(q6, _mm256_loadu_si256(yq.add(192) as *const __m256i)),
                            s6,
                        ),
                    );
                    let a1 = _mm256_add_epi32(
                        a1,
                        _mm256_madd_epi16(
                            _mm256_maddubs_epi16(q7, _mm256_loadu_si256(yq.add(224) as *const __m256i)),
                            s7,
                        ),
                    );
                    let sumi = _mm256_add_epi32(
                        _mm256_loadu_si256(sumi_buf[t].as_ptr() as *const __m256i),
                        _mm256_add_epi32(a0, a1),
                    );
                    let a = _mm256_fmadd_ps(
                        _mm256_set1_ps(yt.d * xd),
                        _mm256_cvtepi32_ps(sumi),
                        _mm256_loadu_ps(acc[t].as_ptr()),
                    );
                    _mm256_storeu_ps(acc[t].as_mut_ptr(), a);
                }
            }
            xi = xi.add(144);
        }

        for t in 0..NT {
            let mut m = _mm_loadu_ps(acc_m[t].as_ptr());
            m = _mm_add_ps(m, _mm_movehl_ps(m, m));
            m = _mm_add_ss(m, _mm_movehdup_ps(m));
            *outs[t].add(r) = hsum8_ps(_mm256_loadu_ps(acc[t].as_ptr())) + _mm_cvtss_f32(m);
        }
        w_row = w_row.add(row_bytes);
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_nt {
    ($fn_name:ident, $m:expr, $w:expr, $rb:expr, $nb:expr, $acts:expr, $outs:expr, $r0:expr, $r1:expr) => {
        match $m {
            1 => {
                let a = [$acts[0].as_ptr()];
                let o = [$outs[0].as_mut_ptr()];
                $fn_name::<1>($w, $rb, $nb, &a, &o, $r0, $r1);
            }
            2 => {
                let a = [$acts[0].as_ptr(), $acts[1].as_ptr()];
                let o = [$outs[0].as_mut_ptr(), $outs[1].as_mut_ptr()];
                $fn_name::<2>($w, $rb, $nb, &a, &o, $r0, $r1);
            }
            3 => {
                let a = [$acts[0].as_ptr(), $acts[1].as_ptr(), $acts[2].as_ptr()];
                let o = [$outs[0].as_mut_ptr(), $outs[1].as_mut_ptr(), $outs[2].as_mut_ptr()];
                $fn_name::<3>($w, $rb, $nb, &a, &o, $r0, $r1);
            }
            4 => {
                let a = [$acts[0].as_ptr(), $acts[1].as_ptr(), $acts[2].as_ptr(), $acts[3].as_ptr()];
                let o = [$outs[0].as_mut_ptr(), $outs[1].as_mut_ptr(), $outs[2].as_mut_ptr(), $outs[3].as_mut_ptr()];
                $fn_name::<4>($w, $rb, $nb, &a, &o, $r0, $r1);
            }
            5 => {
                let a = [$acts[0].as_ptr(), $acts[1].as_ptr(), $acts[2].as_ptr(), $acts[3].as_ptr(), $acts[4].as_ptr()];
                let o = [
                    $outs[0].as_mut_ptr(),
                    $outs[1].as_mut_ptr(),
                    $outs[2].as_mut_ptr(),
                    $outs[3].as_mut_ptr(),
                    $outs[4].as_mut_ptr(),
                ];
                $fn_name::<5>($w, $rb, $nb, &a, &o, $r0, $r1);
            }
            6 => {
                let a = [
                    $acts[0].as_ptr(),
                    $acts[1].as_ptr(),
                    $acts[2].as_ptr(),
                    $acts[3].as_ptr(),
                    $acts[4].as_ptr(),
                    $acts[5].as_ptr(),
                ];
                let o = [
                    $outs[0].as_mut_ptr(),
                    $outs[1].as_mut_ptr(),
                    $outs[2].as_mut_ptr(),
                    $outs[3].as_mut_ptr(),
                    $outs[4].as_mut_ptr(),
                    $outs[5].as_mut_ptr(),
                ];
                $fn_name::<6>($w, $rb, $nb, &a, &o, $r0, $r1);
            }
            7 => {
                let a = [
                    $acts[0].as_ptr(),
                    $acts[1].as_ptr(),
                    $acts[2].as_ptr(),
                    $acts[3].as_ptr(),
                    $acts[4].as_ptr(),
                    $acts[5].as_ptr(),
                    $acts[6].as_ptr(),
                ];
                let o = [
                    $outs[0].as_mut_ptr(),
                    $outs[1].as_mut_ptr(),
                    $outs[2].as_mut_ptr(),
                    $outs[3].as_mut_ptr(),
                    $outs[4].as_mut_ptr(),
                    $outs[5].as_mut_ptr(),
                    $outs[6].as_mut_ptr(),
                ];
                $fn_name::<7>($w, $rb, $nb, &a, &o, $r0, $r1);
            }
            8 => {
                let a = [
                    $acts[0].as_ptr(),
                    $acts[1].as_ptr(),
                    $acts[2].as_ptr(),
                    $acts[3].as_ptr(),
                    $acts[4].as_ptr(),
                    $acts[5].as_ptr(),
                    $acts[6].as_ptr(),
                    $acts[7].as_ptr(),
                ];
                let o = [
                    $outs[0].as_mut_ptr(),
                    $outs[1].as_mut_ptr(),
                    $outs[2].as_mut_ptr(),
                    $outs[3].as_mut_ptr(),
                    $outs[4].as_mut_ptr(),
                    $outs[5].as_mut_ptr(),
                    $outs[6].as_mut_ptr(),
                    $outs[7].as_mut_ptr(),
                ];
                $fn_name::<8>($w, $rb, $nb, &a, &o, $r0, $r1);
            }
            _ => unreachable!(),
        }
    };
}

/// Compute `outs[t][r] = dot(W[r, 0..n_in], acts[t])` for `r in r0..r1` and all tokens `t`.
#[allow(clippy::too_many_arguments)]
pub fn rows_dot_q8_k_multi(
    ty: GgmlType,
    w: &[u8],
    n_in: usize,
    acts: &[&[BlockQ8K]],
    outs: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) -> Result<()> {
    if acts.is_empty() || r0 >= r1 {
        return Ok(());
    }
    if acts.len() != outs.len() {
        bail!("rows_dot_q8_k_multi: acts/outs len mismatch ({} vs {})", acts.len(), outs.len());
    }
    if !n_in.is_multiple_of(QK_K) {
        bail!("rows_dot_q8_k_multi: n_in={n_in} must be a multiple of {QK_K}");
    }
    let nb = n_in / QK_K;
    let row_bytes = nb * block_bytes_for(ty)?;
    if r1 * row_bytes > w.len() {
        bail!("rows_dot_q8_k_multi: w len {} < r1*row_bytes {}", w.len(), r1 * row_bytes);
    }
    for (t, a) in acts.iter().enumerate() {
        if a.len() < nb {
            bail!("rows_dot_q8_k_multi: acts[{t}] len {} < nb {nb}", a.len());
        }
    }
    for (t, o) in outs.iter().enumerate() {
        if o.len() < r1 {
            bail!("rows_dot_q8_k_multi: outs[{t}] len {} < r1 {r1}", o.len());
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            let bmi2 = has_bmi2();
            let wp = w.as_ptr();
            for t0 in (0..acts.len()).step_by(MAX_TILE_TOKENS) {
                let m = (acts.len() - t0).min(MAX_TILE_TOKENS);
                let a = &acts[t0..t0 + m];
                let o = &mut outs[t0..t0 + m];
                // SAFETY: AVX2+FMA+F16C (+BMI2 when gated) verified at runtime; all bounds checked above.
                unsafe {
                    match ty {
                        GgmlType::IQ1S if bmi2 => dispatch_nt!(iq1s_rows_nt_bmi2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::IQ1S => dispatch_nt!(iq1s_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::IQ1M if bmi2 => dispatch_nt!(iq1m_rows_nt_bmi2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::IQ1M => dispatch_nt!(iq1m_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::IQ2XXS => dispatch_nt!(iq2xxs_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::IQ2XS => dispatch_nt!(iq2xs_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::IQ2S => dispatch_nt!(iq2s_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::IQ3XXS => dispatch_nt!(iq3xxs_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::IQ3S => dispatch_nt!(iq3s_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::IQ4XS => dispatch_nt!(iq4xs_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::Q2K => dispatch_nt!(q2k_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        GgmlType::Q4K => dispatch_nt!(q4k_rows_nt_avx2, m, wp, row_bytes, nb, a, o, r0, r1),
                        _ => unreachable!(),
                    }
                }
            }
            return Ok(());
        }
    }

    rows_dot_q8_k_scalar(ty, w, row_bytes, nb, acts, outs, r0, r1);
    Ok(())
}

/// Low-level helper executing `rows_dot_q8_k_multi` on a slice `r0..r1` writing into `outs_local[t][0..(r1 - r0)]`.
/// Used by the L1-resident fused 256-row gate+up+act+quant pipeline.
#[allow(clippy::too_many_arguments)]
fn rows_dot_q8_k_tile(
    ty: GgmlType,
    w: &[u8],
    n_in: usize,
    acts: &[&[BlockQ8K]],
    outs_local: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) -> Result<()> {
    let n_rows = r1 - r0;
    if n_rows == 0 || acts.is_empty() {
        return Ok(());
    }
    let nb = n_in / QK_K;
    let row_bytes = nb * block_bytes_for(ty)?;
    let w_sub = &w[r0 * row_bytes..r1 * row_bytes];
    rows_dot_q8_k_multi(ty, w_sub, n_in, acts, outs_local, 0, n_rows)
}

// ============================================================================================
// Fused row-tiled single-expert & merged multi-rank batch CPU MoE execution
// ============================================================================================

/// One expert job in a merged multi-rank CPU MoE batch ([`cpu_moe_batch_native`]).
pub struct CpuMoeNativeJob<'a> {
    /// Target rank index into `rank_partials` (`0..rank_partials.len()`).
    pub rank: usize,
    pub gate_raw: Option<(GgmlType, &'a [u8])>,
    pub up_raw: (GgmlType, &'a [u8]),
    pub down_raw: (GgmlType, &'a [u8]),
    pub hidden: usize,
    pub n_ff: usize,
    pub act_kind: CpuActivation,
    /// Active tokens' `(row_idx_in_rank, router_weight, quantized_x_q8_k)` sharing this expert.
    pub tokens: Vec<(usize, f32, &'a [BlockQ8K])>,
}

/// Execute a merged multi-rank batch of native-byte CPU MoE experts across all physical cores
/// of [`CpuMoePool::global`] with zero lock contention and L1-resident fused gate+up+act+quant.
///
/// Each `rank_partials[rank]` must have length `>= rows * hidden` and is **accumulated into**
/// (`+= wt * down(act(gate(x), up(x)))`), so callers should zero it before calling.
pub fn cpu_moe_batch_native(jobs: &[CpuMoeNativeJob<'_>], rank_partials: &mut [&mut [f32]]) -> Result<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    // Validate dimensions & allocate compact per-job `mid_q8` buffers (`tokens * (n_ff / 256)`).
    let mut mid_q8_storage: Vec<Vec<BlockQ8K>> = Vec::with_capacity(jobs.len());
    let mut gu_tasks: Vec<(usize, usize)> = Vec::new(); // (job_idx, superblock_idx of n_ff)
    for (ji, job) in jobs.iter().enumerate() {
        if job.rank >= rank_partials.len() {
            bail!("cpu_moe_batch_native: job {ji} rank {} >= {}", job.rank, rank_partials.len());
        }
        if !job.hidden.is_multiple_of(QK_K) || !job.n_ff.is_multiple_of(QK_K) {
            bail!("cpu_moe_batch_native: hidden={} and n_ff={} must be multiples of {QK_K}", job.hidden, job.n_ff);
        }
        if let Some((gt, _)) = job.gate_raw {
            if !native_cpu_supported(gt) {
                bail!("cpu_moe_batch_native: unsupported gate type {gt:?}");
            }
        }
        if !native_cpu_supported(job.up_raw.0) || !native_cpu_supported(job.down_raw.0) {
            bail!("cpu_moe_batch_native: unsupported up/down types ({:?}, {:?})", job.up_raw.0, job.down_raw.0);
        }
        let n_sb = job.n_ff / QK_K;
        mid_q8_storage.push(vec![BlockQ8K::default(); job.tokens.len() * n_sb]);
        if !job.tokens.is_empty() {
            for sb in 0..n_sb {
                gu_tasks.push((ji, sb));
            }
        }
    }
    if gu_tasks.is_empty() {
        return Ok(());
    }

    // Phase 1: Fused 256-row tiled Gate + Up + Activation + Q8_K quant of `mid` across all jobs.
    let mid_ptrs: Vec<usize> = mid_q8_storage.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let run_gu_range = |start: usize, end: usize| {
        let mut g_buf = Vec::<f32>::new();
        let mut u_buf = Vec::<f32>::new();
        let mut act_refs = Vec::<&[BlockQ8K]>::new();
        for &(ji, sb) in &gu_tasks[start..end] {
            let job = &jobs[ji];
            let nt = job.tokens.len();
            let n_sb = job.n_ff / QK_K;
            let r0 = sb * QK_K;
            let r1 = r0 + QK_K;
            u_buf.resize(nt * QK_K, 0.0);
            act_refs.clear();
            act_refs.extend(job.tokens.iter().map(|&(_, _, a)| a));

            if let Some((g_ty, g_w)) = job.gate_raw {
                g_buf.resize(nt * QK_K, 0.0);
                {
                    let mut g_slices: Vec<&mut [f32]> =
                        g_buf.as_chunks_mut::<QK_K>().0.iter_mut().map(|c| c.as_mut_slice()).collect();
                    let _ = rows_dot_q8_k_tile(g_ty, g_w, job.hidden, &act_refs, &mut g_slices, r0, r1);
                }
                {
                    let mut u_slices: Vec<&mut [f32]> =
                        u_buf.as_chunks_mut::<QK_K>().0.iter_mut().map(|c| c.as_mut_slice()).collect();
                    let _ =
                        rows_dot_q8_k_tile(job.up_raw.0, job.up_raw.1, job.hidden, &act_refs, &mut u_slices, r0, r1);
                }
                job.act_kind.apply_inplace(&mut g_buf[..nt * QK_K], &u_buf[..nt * QK_K]);
                let base_ptr = mid_ptrs[ji] as *mut BlockQ8K;
                for t in 0..nt {
                    // SAFETY: each `(ji, sb)` task owns the unique slot `t * n_sb + sb` in `mid_q8_storage[ji]`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(base_ptr.add(t * n_sb + sb), 1) };
                    act_quant_q8_k(&g_buf[t * QK_K..(t + 1) * QK_K], dst);
                }
            } else {
                {
                    let mut u_slices: Vec<&mut [f32]> =
                        u_buf.as_chunks_mut::<QK_K>().0.iter_mut().map(|c| c.as_mut_slice()).collect();
                    let _ =
                        rows_dot_q8_k_tile(job.up_raw.0, job.up_raw.1, job.hidden, &act_refs, &mut u_slices, r0, r1);
                }
                job.act_kind.apply_ungated_inplace(&mut u_buf[..nt * QK_K]);
                let base_ptr = mid_ptrs[ji] as *mut BlockQ8K;
                for t in 0..nt {
                    // SAFETY: each `(ji, sb)` task owns the unique slot `t * n_sb + sb` in `mid_q8_storage[ji]`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(base_ptr.add(t * n_sb + sb), 1) };
                    act_quant_q8_k(&u_buf[t * QK_K..(t + 1) * QK_K], dst);
                }
            }
        }
    };

    if moe_cpu_threads() <= 1 || gu_tasks.len() <= 1 {
        run_gu_range(0, gu_tasks.len());
    } else {
        CpuMoePool::global().parallel_for(gu_tasks.len(), run_gu_range);
    }

    // Phase 2: Down projection + weighted accumulate into disjoint `(rank, hidden_tile)` slices.
    const DOWN_TILE: usize = 64;
    let n_ranks = rank_partials.len();
    let mut rank_jobs: Vec<Vec<usize>> = vec![Vec::new(); n_ranks];
    let mut rank_hidden: Vec<usize> = vec![0; n_ranks];
    for (ji, job) in jobs.iter().enumerate() {
        if !job.tokens.is_empty() {
            rank_jobs[job.rank].push(ji);
            rank_hidden[job.rank] = job.hidden;
        }
    }
    let mut down_tasks: Vec<(usize, usize, usize)> = Vec::new(); // (rank, r0, r1)
    for rank in 0..n_ranks {
        if rank_jobs[rank].is_empty() {
            continue;
        }
        let h = rank_hidden[rank];
        let mut r0 = 0usize;
        while r0 < h {
            let r1 = (r0 + DOWN_TILE).min(h);
            down_tasks.push((rank, r0, r1));
            r0 = r1;
        }
    }
    let out_ptrs: Vec<usize> = rank_partials.iter_mut().map(|s| s.as_mut_ptr() as usize).collect();
    let run_down_range = |start: usize, end: usize| {
        let mut d_buf = Vec::<f32>::new();
        let mut mid_refs = Vec::<&[BlockQ8K]>::new();
        for &(rank, r0, r1) in &down_tasks[start..end] {
            let tile_rows = r1 - r0;
            let hidden = rank_hidden[rank];
            let rank_out_ptr = out_ptrs[rank] as *mut f32;
            for &ji in &rank_jobs[rank] {
                let job = &jobs[ji];
                let nt = job.tokens.len();
                let n_sb = job.n_ff / QK_K;
                d_buf.resize(nt * tile_rows, 0.0);
                mid_refs.clear();
                let mq = &mid_q8_storage[ji];
                for t in 0..nt {
                    mid_refs.push(&mq[t * n_sb..(t + 1) * n_sb]);
                }
                {
                    let mut d_slices: Vec<&mut [f32]> = d_buf.chunks_exact_mut(tile_rows).collect();
                    let _ =
                        rows_dot_q8_k_tile(job.down_raw.0, job.down_raw.1, job.n_ff, &mid_refs, &mut d_slices, r0, r1);
                }
                for (t, &(row_idx, wt, _)) in job.tokens.iter().enumerate() {
                    let src = &d_buf[t * tile_rows..(t + 1) * tile_rows];
                    // SAFETY: each `(rank, r0..r1)` task owns strictly disjoint output elements
                    // `[row_idx * hidden + r0 .. row_idx * hidden + r1]` in `rank_partials[rank]`.
                    let dst =
                        unsafe { std::slice::from_raw_parts_mut(rank_out_ptr.add(row_idx * hidden + r0), tile_rows) };
                    for (o, &dv) in dst.iter_mut().zip(src.iter()) {
                        *o += wt * dv;
                    }
                }
            }
        }
    };

    if moe_cpu_threads() <= 1 || down_tasks.len() <= 1 {
        run_down_range(0, down_tasks.len());
    } else {
        CpuMoePool::global().parallel_for(down_tasks.len(), run_down_range);
    }

    Ok(())
}

/// Fused row-tiled single-expert native CPU MoE execution:
/// accumulates `wt * down(act(gate(x), up(x)))` directly into `out_partial[row * hidden .. (row + 1) * hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_moe_expert_native(
    gate_raw: Option<(GgmlType, &[u8])>,
    up_raw: (GgmlType, &[u8]),
    down_raw: (GgmlType, &[u8]),
    hidden: usize,
    n_ff: usize,
    act_kind: CpuActivation,
    tokens: &[(usize, f32, &[BlockQ8K])],
    out_partial: &mut [f32],
) -> Result<()> {
    let job = CpuMoeNativeJob { rank: 0, gate_raw, up_raw, down_raw, hidden, n_ff, act_kind, tokens: tokens.to_vec() };
    let mut outs = [out_partial];
    cpu_moe_batch_native(&[job], &mut outs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state
    }

    fn make_random_weights(ty: GgmlType, n_rows: usize, n_in: usize, seed: u64) -> Vec<u8> {
        let nb = n_in / QK_K;
        let bb = block_bytes_for(ty).unwrap();
        let mut buf = vec![0u8; n_rows * nb * bb];
        let mut st = seed;
        for row in 0..n_rows {
            for b in 0..nb {
                let blk = &mut buf[(row * nb + b) * bb..(row * nb + b + 1) * bb];
                for byte in blk.iter_mut() {
                    *byte = (lcg_next(&mut st) >> 32) as u8;
                }
                // Set clean finite small f16 scales so dequant values are well-conditioned (no NaN/Inf/subnormal).
                let d_val = half::f16::from_f32(((lcg_next(&mut st) % 15) as f32 - 7.0) * 0.015625 + 0.03125);
                let dm_val = half::f16::from_f32(((lcg_next(&mut st) % 11) as f32 - 5.0) * 0.015625);
                match ty {
                    GgmlType::IQ1S
                    | GgmlType::IQ2XXS
                    | GgmlType::IQ2XS
                    | GgmlType::IQ2S
                    | GgmlType::IQ3XXS
                    | GgmlType::IQ3S
                    | GgmlType::IQ4XS => {
                        blk[0..2].copy_from_slice(&d_val.to_le_bytes());
                    }
                    GgmlType::IQ1M => {
                        // Pack d_val into the top 4 bits of each of the four u16 scales at bytes 48..56.
                        let bits = d_val.to_bits();
                        for s in 0..4 {
                            let cur = u16::from_le_bytes([blk[48 + s * 2], blk[49 + s * 2]]);
                            let nib = (bits >> (s * 4)) & 0xF;
                            let upd = (cur & 0x0FFF) | (nib << 12);
                            blk[48 + s * 2..50 + s * 2].copy_from_slice(&upd.to_le_bytes());
                        }
                    }
                    GgmlType::Q2K => {
                        blk[80..82].copy_from_slice(&d_val.to_le_bytes());
                        blk[82..84].copy_from_slice(&dm_val.to_le_bytes());
                    }
                    GgmlType::Q4K => {
                        blk[0..2].copy_from_slice(&d_val.to_le_bytes());
                        blk[2..4].copy_from_slice(&dm_val.to_le_bytes());
                    }
                    _ => unreachable!(),
                }
            }
        }
        buf
    }

    fn make_random_acts(nt: usize, n_in: usize, seed: u64) -> (Vec<Vec<f32>>, Vec<Vec<BlockQ8K>>) {
        let mut st = seed;
        let mut xs = Vec::with_capacity(nt);
        let mut qs = Vec::with_capacity(nt);
        for _ in 0..nt {
            let mut x = vec![0.0f32; n_in];
            for v in &mut x {
                let u = ((lcg_next(&mut st) >> 32) as u32) as f64 / (u32::MAX as f64);
                *v = ((u * 2.0 - 1.0) * 2.5) as f32;
            }
            let mut q = vec![BlockQ8K::default(); n_in / QK_K];
            act_quant_q8_k(&x, &mut q);
            xs.push(x);
            qs.push(q);
        }
        (xs, qs)
    }

    #[test]
    fn act_quant_q8_k_avx2_matches_scalar_exact() {
        let n = 1024;
        let mut x = vec![0.0f32; n];
        let mut st = 0xCAFE_BABE_1234_5678u64;
        for (i, v) in x.iter_mut().enumerate() {
            if (256..512).contains(&i) {
                *v = 0.0; // all-zero block
            } else {
                let u = ((lcg_next(&mut st) >> 32) as u32) as f64 / (u32::MAX as f64);
                *v = ((u * 2.0 - 1.0) * 3.0) as f32;
            }
        }
        // Force an exact +/- tie in block 2 (512..768) to verify tie-breaker parity.
        x[520] = -4.0;
        x[600] = 4.0;

        let mut q_scalar = vec![BlockQ8K::default(); n / QK_K];
        let mut q_fast = vec![BlockQ8K::default(); n / QK_K];
        act_quant_q8_k_scalar(&x, &mut q_scalar);
        act_quant_q8_k(&x, &mut q_fast);

        for b in 0..(n / QK_K) {
            assert_eq!(q_scalar[b].d.to_bits(), q_fast[b].d.to_bits(), "block {b} d mismatch");
            assert_eq!(q_scalar[b].qs, q_fast[b].qs, "block {b} qs mismatch");
            assert_eq!(q_scalar[b].bsums, q_fast[b].bsums, "block {b} bsums mismatch");
        }
    }

    #[test]
    fn all_formats_avx2_and_scalar_match_f32_dequant_reference() {
        let formats = [
            GgmlType::IQ1S,
            GgmlType::IQ1M,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ3XXS,
            GgmlType::IQ3S,
            GgmlType::IQ4XS,
            GgmlType::Q2K,
            GgmlType::Q4K,
        ];
        let n_in = 512;
        let n_rows = 16;

        for (fi, &ty) in formats.iter().enumerate() {
            let w = make_random_weights(ty, n_rows, n_in, 0x1000 + fi as u64 * 97);
            let bb = block_bytes_for(ty).unwrap();
            let row_bytes = (n_in / QK_K) * bb;

            // Dequantize full weight matrix via `tllm_core::ops::dequant_gguf_row` as ground truth.
            let mut w_f32 = vec![0.0f32; n_rows * n_in];
            for r in 0..n_rows {
                tllm_core::ops::dequant_gguf_row(
                    ty,
                    &w[r * row_bytes..(r + 1) * row_bytes],
                    &mut w_f32[r * n_in..(r + 1) * n_in],
                )
                .unwrap();
            }

            for nt in [1usize, 2, 4, 8] {
                let (xs, qs) = make_random_acts(nt, n_in, 0x9000 + (fi as u64) * 31 + nt as u64);
                let act_refs: Vec<&[BlockQ8K]> = qs.iter().map(Vec::as_slice).collect();

                let mut outs_fast = vec![vec![0.0f32; n_rows]; nt];
                {
                    let mut out_refs: Vec<&mut [f32]> = outs_fast.iter_mut().map(Vec::as_mut_slice).collect();
                    rows_dot_q8_k_multi(ty, &w, n_in, &act_refs, &mut out_refs, 0, n_rows).unwrap();
                }

                let mut outs_scalar = vec![vec![0.0f32; n_rows]; nt];
                {
                    let mut out_refs: Vec<&mut [f32]> = outs_scalar.iter_mut().map(Vec::as_mut_slice).collect();
                    rows_dot_q8_k_scalar(ty, &w, row_bytes, n_in / QK_K, &act_refs, &mut out_refs, 0, n_rows);
                }

                for t in 0..nt {
                    // Reconstruct exact dequantized Q8_K activation to verify bit-exact kernel math.
                    let mut x_q8_f32 = vec![0.0f32; n_in];
                    for (bi, blk) in qs[t].iter().enumerate() {
                        for k in 0..QK_K {
                            x_q8_f32[bi * QK_K + k] = blk.d * (blk.qs[k] as f32);
                        }
                    }
                    let x_l2 = xs[t].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                    for r in 0..n_rows {
                        // 1. AVX2 vs Q8_K scalar kernel must agree tightly (< 1e-4 relative).
                        let sc_val = outs_scalar[t][r];
                        let avx_val = outs_fast[t][r];
                        let diff_sc = (avx_val - sc_val).abs();
                        assert!(
                            diff_sc <= 1e-4 * sc_val.abs().max(1.0),
                            "{ty:?} nt={nt} t={t} r={r}: avx={avx_val} vs q8k_scalar={sc_val} (diff={diff_sc})"
                        );

                        // 2. Exact check against f64 dot(dequant_gguf_row(w), dequant_q8_k(q)):
                        //    verifies zero decoding/scaling bugs in every format kernel.
                        let mut ref_q8_dot = 0.0f64;
                        let mut ref_dot = 0.0f64;
                        let mut w_sq = 0.0f64;
                        for k in 0..n_in {
                            let wv = w_f32[r * n_in + k] as f64;
                            w_sq += wv * wv;
                            ref_q8_dot += wv * (x_q8_f32[k] as f64);
                            ref_dot += wv * (xs[t][k] as f64);
                        }
                        let q8_err = (avx_val - ref_q8_dot as f32).abs();
                        assert!(
                            q8_err <= 1e-3 * (ref_q8_dot.abs() as f32).max(1.0),
                            "{ty:?} nt={nt} t={t} r={r}: avx={avx_val} vs ref_q8={ref_q8_dot} (err={q8_err})"
                        );

                        // 3. End-to-end check against unquantized f32 activation (Cauchy-Schwarz L2 scale).
                        let ref_f = ref_dot as f32;
                        let cs_scale = (w_sq.sqrt() * x_l2) as f32;
                        let denom = ref_f.abs().max(cs_scale * 0.25).max(1.0);
                        let rel = (avx_val - ref_f).abs() / denom;
                        assert!(
                            rel < 1e-2,
                            "{ty:?} nt={nt} t={t} r={r}: avx={avx_val} vs ref={ref_f} (rel={rel}, cs={cs_scale})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fused_cpu_moe_expert_and_batch_match_reference_all_activations() {
        let hidden = 256;
        let n_ff = 512;
        let ty = GgmlType::IQ1S;
        let g_w = make_random_weights(ty, n_ff, hidden, 101);
        let u_w = make_random_weights(ty, n_ff, hidden, 202);
        let d_w = make_random_weights(ty, hidden, n_ff, 303);

        let dequant_mat = |raw: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let rb = (cols / QK_K) * block_bytes_for(ty).unwrap();
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                tllm_core::ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            out
        };
        let g_f = dequant_mat(&g_w, n_ff, hidden);
        let u_f = dequant_mat(&u_w, n_ff, hidden);
        let d_f = dequant_mat(&d_w, hidden, n_ff);

        let (xs, qs) = make_random_acts(3, hidden, 404);
        let wts = [0.6f32, 0.25, 0.15];

        let activations = [
            CpuActivation::Silu { limit: 0.0 },
            CpuActivation::Silu { limit: -5.0 },
            CpuActivation::LingSilu { limit: 6.0 },
            CpuActivation::SwigluOai { alpha: 1.702, limit: 7.0 },
            CpuActivation::Relu2,
            CpuActivation::Geglu,
        ];

        for act_kind in activations {
            let mut got = vec![0.0f32; 3 * hidden];
            let tokens: Vec<(usize, f32, &[BlockQ8K])> = (0..3).map(|t| (t, wts[t], qs[t].as_slice())).collect();
            cpu_moe_expert_native(Some((ty, &g_w)), (ty, &u_w), (ty, &d_w), hidden, n_ff, act_kind, &tokens, &mut got)
                .unwrap();

            // Reference f32 forward pass.
            let mut expected = vec![0.0f32; 3 * hidden];
            for t in 0..3 {
                let mut gv = vec![0.0f32; n_ff];
                let mut uv = vec![0.0f32; n_ff];
                for r in 0..n_ff {
                    let mut sg = 0.0f64;
                    let mut su = 0.0f64;
                    for k in 0..hidden {
                        sg += (g_f[r * hidden + k] as f64) * (xs[t][k] as f64);
                        su += (u_f[r * hidden + k] as f64) * (xs[t][k] as f64);
                    }
                    gv[r] = sg as f32;
                    uv[r] = su as f32;
                }
                act_kind.apply_inplace(&mut gv, &uv);
                for r in 0..hidden {
                    let mut sd = 0.0f64;
                    for k in 0..n_ff {
                        sd += (d_f[r * n_ff + k] as f64) * (gv[k] as f64);
                    }
                    expected[t * hidden + r] = wts[t] * (sd as f32);
                }
            }

            let max_ref = expected.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1.0);
            let max_err = got.iter().zip(expected.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_err / max_ref < 2e-2,
                "act={act_kind:?}: max_err={max_err} max_ref={max_ref} rel={}",
                max_err / max_ref
            );
        }

        // Also test merged multi-rank batch (`cpu_moe_batch_native`) across 2 ranks.
        let mut p0 = vec![0.0f32; 2 * hidden];
        let mut p1 = vec![0.0f32; 2 * hidden];
        let jobs = vec![
            CpuMoeNativeJob {
                rank: 0,
                gate_raw: Some((ty, &g_w)),
                up_raw: (ty, &u_w),
                down_raw: (ty, &d_w),
                hidden,
                n_ff,
                act_kind: CpuActivation::Silu { limit: 0.0 },
                tokens: vec![(0, 0.5, qs[0].as_slice()), (1, 0.5, qs[1].as_slice())],
            },
            CpuMoeNativeJob {
                rank: 1,
                gate_raw: Some((ty, &g_w)),
                up_raw: (ty, &u_w),
                down_raw: (ty, &d_w),
                hidden,
                n_ff,
                act_kind: CpuActivation::Silu { limit: 0.0 },
                tokens: vec![(0, 0.5, qs[0].as_slice()), (1, 0.5, qs[1].as_slice())],
            },
        ];
        {
            let mut partials: [&mut [f32]; 2] = [&mut p0, &mut p1];
            cpu_moe_batch_native(&jobs, &mut partials).unwrap();
        }
        assert_eq!(p0, p1);
    }
}
