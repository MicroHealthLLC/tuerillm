//! NVIDIA GPU capability matrix, Turing (sm_75) through Blackwell (sm_100 / sm_120).
//!
//! The point of TueriLLM is that models whose reference kernels assume Hopper/Blackwell
//! features (FP8, FP4, wgmma) still run at full quality on Turing, Ampere and Ada. Each
//! weight format gets a compute path per architecture:
//!
//! | weights        | Turing sm_75          | Ampere sm_80/86        | Ada sm_89        | Blackwell sm_100/120 |
//! |----------------|-----------------------|------------------------|------------------|----------------------|
//! | BF16           | load as FP16 (range-checked) | BF16 mma        | BF16 mma         | BF16 mma             |
//! | FP16           | FP16 mma m16n8k8      | FP16 mma m16n8k16      | same             | same                 |
//! | FP8 e4m3       | dequant in regs → FP16| dequant → BF16         | native FP8 mma   | native FP8 mma       |
//! | MXFP4 experts  | dequant in regs → FP16| dequant → BF16         | dequant → BF16/FP8 | native FP4 mma     |
//! | Q8_0           | INT8 mma (IMMA) / dp4a| INT8 mma               | INT8 mma         | INT8 mma             |
//! | Q6_K / Q5_K / Q4_K | dequant → FP16    | dequant → BF16         | same             | same                 |
//!
//! "Dequant in registers" (the Marlin approach) keeps the weights at their stored size in
//! VRAM and in memory traffic, which is what decode speed depends on, and gives results
//! identical to the reference dequantization. No quality is lost versus native support;
//! only peak prefill FLOPs differ.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ComputeCap {
    pub major: u32,
    pub minor: u32,
}

impl ComputeCap {
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }
    pub fn sm(self) -> u32 {
        self.major * 10 + self.minor
    }
}

impl std::fmt::Display for ComputeCap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sm_{}{}", self.major, self.minor)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Family {
    Turing,
    Ampere,
    Ada,
    Hopper,
    Blackwell,
}

/// What an architecture can do natively. Kernels pick tile shapes and paths from this.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Features {
    pub family: Family,
    pub fp16_mma: bool,
    pub bf16: bool,
    pub int8_mma: bool,
    pub fp8: bool,
    pub fp4: bool,
    /// cp.async global→shared copies (Ampere+): enables multi-stage pipelines.
    pub cp_async: bool,
    /// Tensor Memory Accelerator + wgmma (Hopper, datacenter Blackwell).
    pub tma: bool,
    /// Max opt-in shared memory per block, bytes.
    pub smem_per_block: u32,
    /// Native compute dtype for "16-bit" paths.
    pub half_dtype: HalfType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HalfType {
    F16,
    BF16,
}

pub fn features(cc: ComputeCap) -> Option<Features> {
    let sm = cc.sm();
    let f = match sm {
        75 => Features {
            family: Family::Turing,
            fp16_mma: true,
            bf16: false,
            int8_mma: true,
            fp8: false,
            fp4: false,
            cp_async: false,
            tma: false,
            smem_per_block: 64 * 1024,
            half_dtype: HalfType::F16,
        },
        80 | 86 | 87 => Features {
            family: Family::Ampere,
            fp16_mma: true,
            bf16: true,
            int8_mma: true,
            fp8: false,
            fp4: false,
            cp_async: true,
            tma: false,
            smem_per_block: if sm == 80 || sm == 87 { 163 * 1024 } else { 99 * 1024 },
            half_dtype: HalfType::BF16,
        },
        89 => Features {
            family: Family::Ada,
            fp16_mma: true,
            bf16: true,
            int8_mma: true,
            fp8: true,
            fp4: false,
            cp_async: true,
            tma: false,
            smem_per_block: 99 * 1024,
            half_dtype: HalfType::BF16,
        },
        90 => Features {
            family: Family::Hopper,
            fp16_mma: true,
            bf16: true,
            int8_mma: true,
            fp8: true,
            fp4: false,
            cp_async: true,
            tma: true,
            smem_per_block: 227 * 1024,
            half_dtype: HalfType::BF16,
        },
        100 | 101 | 103 | 110 | 120 | 121 => Features {
            family: Family::Blackwell,
            fp16_mma: true,
            bf16: true,
            int8_mma: true,
            fp8: true,
            fp4: true,
            cp_async: true,
            tma: sm < 120,
            smem_per_block: if sm >= 120 { 99 * 1024 } else { 227 * 1024 },
            half_dtype: HalfType::BF16,
        },
        _ => return None,
    };
    Some(f)
}

/// One detected GPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub ordinal: u32,
    pub name: String,
    pub cc: ComputeCap,
    pub total_bytes: u64,
    pub free_bytes: u64,
    /// Peak memory bandwidth, GB/s (from the table below, or measured).
    pub mem_bw_gbs: f64,
    pub pcie_gen: u32,
    pub pcie_width: u32,
}

impl GpuInfo {
    pub fn supported(&self) -> bool {
        features(self.cc).is_some()
    }
}

/// Peak DRAM bandwidth for common cards (GB/s). Decode speed is ~bandwidth-bound.
pub fn bandwidth_gbs(name: &str, cc: ComputeCap) -> f64 {
    let n = name.to_ascii_lowercase();
    let table: &[(&str, f64)] = &[
        ("b200", 8000.0),
        ("b100", 8000.0),
        ("gb200", 8000.0),
        ("rtx pro 6000", 1792.0),
        ("5090", 1792.0),
        ("5080", 960.0),
        ("h200", 4800.0),
        ("h100 nvl", 3900.0),
        ("h100 pcie", 2000.0),
        ("h100", 3350.0),
        ("gh200", 4000.0),
        ("l40s", 864.0),
        ("l40", 864.0),
        ("l4", 300.0),
        ("rtx 6000 ada", 960.0),
        ("4090", 1008.0),
        ("4080", 717.0),
        ("a100-sxm4-80gb", 2039.0),
        ("a100 80gb pcie", 1935.0),
        ("a100", 1555.0),
        ("a40", 696.0),
        ("a30", 933.0),
        ("a10g", 600.0),
        ("a10", 600.0),
        ("rtx a6000", 768.0),
        ("3090", 936.0),
        ("t4", 320.0),
        ("quadro rtx 8000", 672.0),
        ("quadro rtx 6000", 672.0),
        ("titan rtx", 672.0),
        ("2080 ti", 616.0),
    ];
    for (k, bw) in table {
        if n.contains(k) {
            return *bw;
        }
    }
    match cc.sm() {
        75 => 320.0,
        80 => 1555.0,
        86 => 600.0,
        89 => 500.0,
        90 => 3350.0,
        100..=110 => 8000.0,
        _ => 900.0,
    }
}

/// Visible-device filtering. CUDA_VISIBLE_DEVICES is applied by the driver itself, so
/// ordinals here are post-filter (what Kubernetes' device plugin hands us).
pub fn select(gpus: &[GpuInfo], spec: &str) -> Vec<GpuInfo> {
    if spec.trim().is_empty() || spec == "all" {
        return gpus.to_vec();
    }
    match crate::config::parse_gpu_list(spec) {
        Some(ids) => gpus.iter().filter(|g| ids.contains(&g.ordinal)).cloned().collect(),
        None => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix() {
        let t = features(ComputeCap::new(7, 5)).unwrap();
        assert!(!t.bf16 && !t.fp8 && t.int8_mma && t.half_dtype == HalfType::F16);
        let a = features(ComputeCap::new(8, 9)).unwrap();
        assert!(a.fp8 && !a.fp4);
        let b = features(ComputeCap::new(12, 0)).unwrap();
        assert!(b.fp4 && !b.tma);
        assert!(features(ComputeCap::new(7, 0)).is_none(), "Volta is out of scope");
        assert!(features(ComputeCap::new(6, 1)).is_none());
    }

    #[test]
    fn bandwidth_lookup() {
        assert_eq!(bandwidth_gbs("NVIDIA L40S", ComputeCap::new(8, 9)), 864.0);
        assert_eq!(bandwidth_gbs("NVIDIA L4", ComputeCap::new(8, 9)), 300.0);
        assert_eq!(bandwidth_gbs("Tesla T4", ComputeCap::new(7, 5)), 320.0);
    }
}
