//! Shared canonical `TLLM-W4` / `TLLM-W8` compute contract for all hardware backends
//! (NVIDIA CUDA C++, Apple Silicon Metal, AMD ROCm/HIP, Intel/AMD Vulkan Cooperative Matrix).
//!
//! Matches `kernels/common/w4_w8_spec.h`. Decouples GGUF/safetensors storage formats from
//! compute layouts so every model family shares one optimized kernel suite per GPU vendor.

use tllm_gguf::GgmlType;

/// Exact 4-bit -> `f16` codebook selector matching `enum TllmW4LutKind` in `kernels/common/w4_w8_spec.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum W4LutKind {
    /// `IQ3_S`: `w = (2 * q4 - 15) * s` (exact linear, zero LUT).
    LinearIq3s = 0,
    /// `Q4_0`: `w = (q4 - 8) * s` (exact linear, zero LUT).
    LinearQ4_0 = 1,
    /// `Q4_K` / `Q4_1`: `w = q4 * s + mn` where `mn = -min` (exact affine, zero LUT).
    LinearAffine = 2,
    /// `IQ3_XXS`: 16 exact signed integer values `{-62, -52, ..., 62}`.
    Iq3Xxs = 3,
    /// `IQ4_NL` / `IQ4_XS`: 16 exact signed integer values `{-127, ..., 113}`.
    Iq4Nl = 4,
    /// `IQ2_XXS` / `IQ2_XS` / `IQ2_S`: 6 exact signed integer values `{-43, -25, -8, 8, 25, 43}`.
    Iq2 = 5,
    /// `MXFP4`: `2 * E2M1` exact integers `{-12..12}` (scale pre-halved by `0.5`).
    Mxfp4 = 6,
}

impl W4LutKind {
    /// Map a GGUF storage type to its canonical `TLLM-W4` compute representation, if applicable.
    pub const fn for_gguf(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::IQ3S => Some(Self::LinearIq3s),
            GgmlType::Q4_0 => Some(Self::LinearQ4_0),
            GgmlType::Q4K | GgmlType::Q4_1 => Some(Self::LinearAffine),
            GgmlType::IQ3XXS => Some(Self::Iq3Xxs),
            GgmlType::IQ4NL | GgmlType::IQ4XS => Some(Self::Iq4Nl),
            GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S => Some(Self::Iq2),
            GgmlType::MXFP4 => Some(Self::Mxfp4),
            _ => None,
        }
    }

    pub const fn has_min_plane(self) -> bool {
        matches!(self, Self::LinearAffine)
    }

    /// Unmangled CUDA C++ kernel family prefix in `kernels/cuda/tllm_w4_marlin.cu`.
    pub const fn cuda_family(self) -> &'static str {
        match self {
            Self::LinearIq3s => "tllm_w4_iq3s",
            Self::LinearQ4_0 => "tllm_w4_q4_0",
            Self::LinearAffine => "tllm_w4_aff",
            Self::Iq3Xxs => "tllm_w4_iq3xxs",
            Self::Iq4Nl => "tllm_w4_iq4nl",
            Self::Iq2 => "tllm_w4_iq2",
            Self::Mxfp4 => "tllm_w4_mxfp4",
        }
    }
}

/// Canonical tensor descriptor for a repacked `TLLM-W4` matrix (`[n_out, n_in]`, group size = 32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct W4Shape {
    pub lut: W4LutKind,
    pub n_in: usize,
    pub n_out: usize,
    pub n_pad: usize,
    pub q4_bytes: usize,
    pub scales_bytes: usize,
    pub mins_bytes: usize,
}

impl W4Shape {
    /// Compute canonical Marlin `TLLM-W4` plane sizes (`n_in % 32 == 0`).
    /// `IQ2_*` uses `group = 16` scales (`2x` scale rows) for exact bit-fidelity with dual-half sub-blocks.
    pub const fn new(lut: W4LutKind, n_in: usize, n_out: usize) -> Self {
        let n_pad = n_out.div_ceil(64) * 64;
        let q4_bytes = (n_in / 16) * (n_pad / 64) * 32 * 16;
        let s_groups = if matches!(lut, W4LutKind::Iq2) { n_in / 16 } else { n_in / 32 };
        let scales_bytes = s_groups * (n_pad / 64) * 8 * 16;
        let mins_bytes = if lut.has_min_plane() { scales_bytes } else { 0 };
        Self { lut, n_in, n_out, n_pad, q4_bytes, scales_bytes, mins_bytes }
    }

    pub const fn total_bytes(self) -> usize {
        self.q4_bytes + self.scales_bytes + self.mins_bytes
    }
}

/// Canonical compute format chosen for a storage weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonicalWeightFormat {
    W4(W4LutKind),
    W8,
}

impl CanonicalWeightFormat {
    pub const fn for_gguf(ty: GgmlType) -> Option<Self> {
        if let Some(lut) = W4LutKind::for_gguf(ty) {
            return Some(Self::W4(lut));
        }
        match ty {
            GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Q5_0 | GgmlType::Q5_1 => Some(Self::W8),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_mapping_covers_core_quants() {
        assert_eq!(W4LutKind::for_gguf(GgmlType::IQ3S), Some(W4LutKind::LinearIq3s));
        assert_eq!(W4LutKind::for_gguf(GgmlType::IQ2S), Some(W4LutKind::Iq2));
        assert_eq!(W4LutKind::for_gguf(GgmlType::Q4K), Some(W4LutKind::LinearAffine));
        assert_eq!(W4LutKind::for_gguf(GgmlType::MXFP4), Some(W4LutKind::Mxfp4));
        assert_eq!(CanonicalWeightFormat::for_gguf(GgmlType::Q8_0), Some(CanonicalWeightFormat::W8));
        assert_eq!(CanonicalWeightFormat::for_gguf(GgmlType::Q6K), Some(CanonicalWeightFormat::W8));
        let s = W4Shape::new(W4LutKind::LinearIq3s, 6656, 4096);
        assert_eq!(s.mins_bytes, 0);
        assert_eq!(s.q4_bytes, 6656 * 4096 / 2);
        assert_eq!(s.scales_bytes, (6656 / 32) * 4096 * 2);
    }
}
