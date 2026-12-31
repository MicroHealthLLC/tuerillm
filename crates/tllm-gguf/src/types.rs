//! ggml tensor types (ids match `ggml.h`).

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    /// OCP microscaling FP4 (E2M1 + shared E8M0 scale per 32). NemoChonk's routed experts
    /// ship in this format natively, so running it is lossless versus the release weights.
    MXFP4 = 39,
    /// OCP 8-bit floating point E4M3FN (1 byte per element). Discriminant 40 is the internal kernel id;
    /// on disk this repo reads it from id 43 (upstream id 40 is NVFP4).
    FP8E4M3 = 40,
    /// 1-bit per weight block quant (`QK1_0 = 128`, 18 B = `f16 d` + `qs[16]`, ggml id 41).
    Q1_0 = 41,
    /// 2-bit per weight block quant (`QK2_0 = 64`, 18 B = `f16 d` + `qs[16]`, ggml id 42).
    Q2_0 = 42,
    /// NVIDIA NVFP4 (`GGML_TYPE_NVFP4` = 40 upstream): 64 weights / 36 B = 4 x UE4M3 sub-block scales
    /// (16 weights each) and 32 B of E2M1 nibbles. The discriminant (44) is this repo's internal kernel
    /// id; on disk the type is id 40 (see [`GgmlType::from_u32`] / [`GgmlType::wire_id`]). A tensor-wide
    /// (per-expert for `*_exps`) F32 multiplier may ride in a sibling `<name>.scale` tensor.
    NVFP4 = 44,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        use GgmlType::*;
        Some(match v {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            16 => IQ2XXS,
            17 => IQ2XS,
            18 => IQ3XXS,
            19 => IQ1S,
            20 => IQ4NL,
            21 => IQ3S,
            22 => IQ2S,
            23 => IQ4XS,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            29 => IQ1M,
            30 => BF16,
            34 => TQ1_0,
            35 => TQ2_0,
            39 => MXFP4,
            40 => NVFP4,
            43 => FP8E4M3,
            41 => Q1_0,
            42 => Q2_0,
            _ => return None,
        })
    }

    /// The id this type has in a GGUF file (differs from the discriminant for `NVFP4` / `FP8E4M3`).
    pub fn wire_id(self) -> u32 {
        match self {
            GgmlType::NVFP4 => 40,
            GgmlType::FP8E4M3 => 43,
            t => t as u32,
        }
    }

    /// (elements per block, bytes per block)
    pub fn block(self) -> (u64, u64) {
        use GgmlType::*;
        match self {
            F32 | I32 => (1, 4),
            F16 | BF16 | I16 => (1, 2),
            I8 | FP8E4M3 => (1, 1),
            F64 | I64 => (1, 8),
            Q4_0 | IQ4NL => (32, 18),
            Q1_0 => (128, 18),
            Q2_0 => (64, 18),
            NVFP4 => (64, 36),
            Q4_1 => (32, 20),
            Q5_0 => (32, 22),
            Q5_1 => (32, 24),
            Q8_0 => (32, 34),
            Q8_1 => (32, 36),
            MXFP4 => (32, 17),
            Q2K => (256, 84),
            Q3K => (256, 110),
            Q4K => (256, 144),
            Q5K => (256, 176),
            Q6K => (256, 210),
            Q8K => (256, 292),
            IQ2XXS => (256, 66),
            IQ2XS => (256, 74),
            IQ3XXS => (256, 98),
            IQ1S => (256, 50),
            IQ3S => (256, 110),
            IQ2S => (256, 82),
            IQ4XS => (256, 136),
            IQ1M => (256, 56),
            TQ1_0 => (256, 54),
            TQ2_0 => (256, 66),
        }
    }

    pub fn bytes_for(self, n_elements: u64) -> usize {
        let (be, bb) = self.block();
        (n_elements.div_ceil(be) * bb) as usize
    }

    pub fn bits_per_weight(self) -> f64 {
        let (be, bb) = self.block();
        bb as f64 * 8.0 / be as f64
    }

    /// TueriLLM's quality floor (~4.0+ bpw): formats at or above 4-bit (plus native MXFP4/FP8)
    /// meet the quality floor without warning. Sub-4-bit formats (Q3_K, Q2_K, IQ1-3, TQ1-2)
    /// trigger a quality warning under `quant_policy = "warn"` or require opt-in under `"strict"`.
    pub fn meets_quality_floor(self) -> bool {
        use GgmlType::*;
        matches!(
            self,
            F32 | F16
                | BF16
                | F64
                | I8
                | I16
                | I32
                | I64
                | FP8E4M3
                | Q8_0
                | Q8_1
                | Q8K
                | Q6K
                | Q5K
                | Q5_0
                | Q5_1
                | Q4K
                | Q4_0
                | Q4_1
                | IQ4NL
                | IQ4XS
                | IQ2XXS
                | IQ2S
                | IQ3XXS
                | IQ3S
                | MXFP4
                | NVFP4
        )
    }

    /// True if the GPU multi-bit kernel suite natively executes this weight type in-register.
    pub fn has_gpu_kernel(self) -> bool {
        use GgmlType::*;
        matches!(
            self,
            F32 | F16
                | BF16
                | FP8E4M3
                | Q8_0
                | Q8_1
                | Q8K
                | Q6K
                | Q5K
                | Q5_0
                | Q5_1
                | Q4K
                | Q4_0
                | Q4_1
                | IQ4NL
                | IQ4XS
                | Q3K
                | Q2K
                | TQ1_0
                | TQ2_0
                | MXFP4
                | NVFP4
                | IQ1S
                | IQ1M
                | IQ2XXS
                | IQ2XS
                | IQ2S
                | IQ3XXS
                | IQ3S
                | Q1_0
                | Q2_0
        )
    }

    /// True if the dense (non-MoE) GPU path runs this IQ1/IQ2/IQ3 type natively: decode `mmvq` (`dp4a`) GEMV
    /// for `m <= 8`, `dequant_iq_bf16` + `gemm_pipe` tensor cores for prefill.
    pub fn has_native_iq_kernel(self) -> bool {
        use GgmlType::*;
        matches!(self, IQ2XXS | IQ2XS | IQ2S | IQ3XXS | IQ3S | IQ1S | IQ1M)
    }

    pub fn name(self) -> &'static str {
        use GgmlType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            BF16 => "BF16",
            F64 => "F64",
            I8 => "I8",
            I16 => "I16",
            I32 => "I32",
            I64 => "I64",
            Q4_0 => "Q4_0",
            Q4_1 => "Q4_1",
            Q5_0 => "Q5_0",
            Q5_1 => "Q5_1",
            Q8_0 => "Q8_0",
            Q8_1 => "Q8_1",
            Q2K => "Q2_K",
            Q3K => "Q3_K",
            Q4K => "Q4_K",
            Q5K => "Q5_K",
            Q6K => "Q6_K",
            Q8K => "Q8_K",
            IQ2XXS => "IQ2_XXS",
            IQ2XS => "IQ2_XS",
            IQ3XXS => "IQ3_XXS",
            IQ1S => "IQ1_S",
            IQ4NL => "IQ4_NL",
            IQ3S => "IQ3_S",
            IQ2S => "IQ2_S",
            IQ4XS => "IQ4_XS",
            IQ1M => "IQ1_M",
            TQ1_0 => "TQ1_0",
            TQ2_0 => "TQ2_0",
            MXFP4 => "MXFP4",
            FP8E4M3 => "FP8_E4M3",
            Q1_0 => "Q1_0",
            Q2_0 => "Q2_0",
            NVFP4 => "NVFP4",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_ids_match_ggml_and_round_trip() {
        // ggml.h: MXFP4 = 39, NVFP4 = 40, Q1_0 = 41, Q2_0 = 42; FP8 E4M3 keeps its own id 43 here.
        assert_eq!(GgmlType::from_u32(40), Some(GgmlType::NVFP4));
        assert_eq!(GgmlType::from_u32(43), Some(GgmlType::FP8E4M3));
        for id in 0..64u32 {
            if let Some(t) = GgmlType::from_u32(id) {
                assert_eq!(t.wire_id(), id, "{t:?}");
            }
        }
        assert_eq!(GgmlType::NVFP4.block(), (64, 36));
    }
}
