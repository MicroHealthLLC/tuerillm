//! TueriLLM Desktop Mode: Strata, LocalMaxxer & Colibri curated model catalog, strict download
//! allowlist, cross-platform hardware/RAM/GPU/storage auto-detector, and tiered fit planner.
//!
//! Desktop Mode is designed for local TueriDev integration and consumer
//! workstations/laptops (Linux, macOS Apple Silicon, Windows):
//!
//! - **Curated allowlist**: Only verified Strata (`Niko1221/Strata`), LocalMaxxer
//!   (`LocalMaxxer/LocalMaxxer`), and Colibri (`JustVugg/colibri`) MoE/hybrid GGUF packs
//!   are permitted for download in Desktop Mode. Arbitrary Hugging Face repos remain
//!   available in `--mode server`.
//! - **Cross-platform detection**: Probes CPU cores, total/available RAM, free storage at
//!   the model cache directory, and NVIDIA/Apple/AMD/Intel GPUs (deduplicated with any
//!   explicitly probed CUDA/WGPU devices).
//! - **Tiered fit scoring**: Classifies every model into [`FitTier::OptimalVram`],
//!   [`FitTier::TieredRamVram`], [`FitTier::SsdStreaming`], [`FitTier::InsufficientStorage`],
//!   or [`FitTier::Incompatible`] and selects the highest-quality pack that fits.

use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::gpu::GpuInfo;

pub const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const DISCRETE_VRAM_HEADROOM_GB: f64 = 1.5;
const UNIFIED_OS_HEADROOM_GB: f64 = 4.0;
const TIERED_OS_MARGIN_GB: f64 = 6.0;
const STORAGE_MARGIN_GB: f64 = 4.0;
/// 10% slack on reported VRAM/RAM minimums (e.g., an "8 GB" GPU often reports 7.8–7.99 GiB).
const MIN_SPEC_SLACK: f64 = 0.90;

/// Origin catalog(s) that curated a desktop model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogOrigin {
    Strata,
    LocalMaxxer,
    StrataAndLocalMaxxer,
    Colibri,
    StrataAndColibri,
    LocalMaxxerAndColibri,
    StrataLocalMaxxerAndColibri,
    /// Vetted community GGUF repack outside the Strata/LocalMaxxer/Colibri catalogs (e.g. bartowski quants).
    Community,
}

impl fmt::Display for CatalogOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Strata => f.write_str("Strata"),
            Self::LocalMaxxer => f.write_str("LocalMaxxer"),
            Self::StrataAndLocalMaxxer => f.write_str("Strata + LocalMaxxer"),
            Self::Colibri => f.write_str("Colibri"),
            Self::StrataAndColibri => f.write_str("Strata + Colibri"),
            Self::LocalMaxxerAndColibri => f.write_str("LocalMaxxer + Colibri"),
            Self::StrataLocalMaxxerAndColibri => f.write_str("Strata + LocalMaxxer + Colibri"),
            Self::Community => f.write_str("Community"),
        }
    }
}

/// A concrete downloadable quantization / pack of a curated desktop model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ModelPack {
    /// Human-readable pack or quant label (e.g. `"IQ3_S"`, `"UD-Q4_K_XL"`, `"KLX-IQ1_S"`).
    pub name: &'static str,
    /// Exact allowlisted Hugging Face repository (`owner/repo`).
    pub repo: &'static str,
    /// Quant tag selector passed after `:` in the Hugging Face ref.
    pub quant: &'static str,
    /// Approximate download and on-disk weight size in GiB.
    pub size_gb: f32,
    /// Minimum VRAM (or Apple Silicon unified memory) in GiB.
    pub min_vram_gb: u32,
    /// Minimum total system RAM in GiB.
    pub min_ram_gb: u32,
    /// Relative quality ranking (`1..=100`) used when picking among packs in the same tier.
    pub quality: u8,
    /// Exact files this pack downloads (empty for legacy packs that rely on the hub's own resolution). Names and
    /// byte sizes are verified against the Hugging Face API; `pull` prints them before downloading.
    pub files: &'static [PackFile],
    /// VRAM taken by the speculative drafter (GiB), counted in the fit when the pack ships one.
    pub drafter_gb: f32,
    /// Host RAM taken by a memory-mapped side table (GiB), e.g. the Qwen4 n-gram table; excluded from VRAM.
    pub ram_extra_gb: f32,
}

/// One file of a [`ModelPack`] download.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PackFile {
    /// File name inside the repo.
    pub name: &'static str,
    /// Exact size in bytes (Hugging Face LFS size).
    pub bytes: u64,
    pub role: PackFileRole,
}

/// What a [`PackFile`] is used for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PackFileRole {
    /// The model weights (a split model's first shard, which the loader opens).
    Weights,
    /// A split shard that holds the n-gram table (stays in system RAM, one lookup per token).
    NgramTable,
    /// Speculative-decoding drafter (DFlash-2 / dspark).
    Drafter,
}

impl PackFileRole {
    pub fn label(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::NgramTable => "n-gram table (system RAM)",
            Self::Drafter => "drafter",
        }
    }
}

impl ModelPack {
    /// Full Hugging Face source ref (`owner/repo:quant`).
    pub fn source_ref(&self) -> String {
        format!("{}:{}", self.repo, self.quant)
    }

    /// Total bytes this pack downloads (exact when `files` is set, otherwise the approximate `size_gb`).
    pub fn download_bytes(&self) -> u64 {
        if self.files.is_empty() {
            (self.size_gb as f64 * GIB) as u64
        } else {
            self.files.iter().map(|f| f.bytes).sum()
        }
    }

    /// Total download in GiB.
    pub fn download_gb(&self) -> f64 {
        self.download_bytes() as f64 / GIB
    }

    /// GiB that must fit in VRAM: weights plus the drafter.
    pub fn vram_weights_gb(&self) -> f64 {
        self.size_gb as f64 + self.drafter_gb as f64
    }
}

/// One curated model family in the Desktop Mode allowlist.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct DesktopModel {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub label: &'static str,
    pub family: &'static str,
    pub origin: CatalogOrigin,
    pub params_label: &'static str,
    pub active_params_b: f32,
    pub min_vram_gb: u32,
    pub min_ram_gb: u32,
    /// Reference decode throughput (tok/s) on a mid-tier consumer GPU in [`FitTier::OptimalVram`].
    pub base_tps: f32,
    pub has_vision: bool,
    pub has_speculative: bool,
    pub macos_supported: bool,
    /// Every Hugging Face `owner/repo` permitted for this model in Desktop Mode.
    pub allowlisted_repos: &'static [&'static str],
    /// Curated downloadable packs/quants ordered from smallest to largest.
    pub packs: &'static [ModelPack],
    pub summary: &'static str,
}

/// Strict Strata, LocalMaxxer & Colibri curated Desktop Mode model catalog.
pub const DESKTOP_MODELS: &[DesktopModel] = &[
    // 1. LFM2.5-8B-A1B (LocalMaxxer 8 GB RAM / 4 GB VRAM entry tier)
    DesktopModel {
        id: "lfm2.5-8b-a1b",
        aliases: &["lfm2.5", "lfm-8b", "lfm2.5-8b"],
        label: "LFM2.5-8B-A1B (Fast 1B-Active MoE)",
        family: "lfm2",
        origin: CatalogOrigin::LocalMaxxer,
        params_label: "8B (1B active)",
        active_params_b: 1.0,
        min_vram_gb: 4,
        min_ram_gb: 8,
        base_tps: 150.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["LiquidAI/LFM2.5-8B-A1B-GGUF", "unsloth/LFM2.5-8B-A1B-GGUF"],
        packs: &[
            ModelPack {
                name: "Q4_K_M",
                repo: "LiquidAI/LFM2.5-8B-A1B-GGUF",
                quant: "Q4_K_M",
                size_gb: 5.2,
                min_vram_gb: 4,
                min_ram_gb: 8,
                quality: 78,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q4_K_XL",
                repo: "unsloth/LFM2.5-8B-A1B-GGUF",
                quant: "UD-Q4_K_XL",
                size_gb: 5.4,
                min_vram_gb: 4,
                min_ram_gb: 8,
                quality: 82,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q8_0",
                repo: "LiquidAI/LFM2.5-8B-A1B-GGUF",
                quant: "Q8_0",
                size_gb: 8.5,
                min_vram_gb: 8,
                min_ram_gb: 12,
                quality: 96,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "LocalMaxxer 8 GB RAM / 4 GB VRAM entry tier — ultra-fast ~150 tok/s coding and chat",
    },
    // 2. Inkling 2 Mini (Strata & Colibri 4–24 GiB GPU — verified GGUF packs)
    DesktopModel {
        id: "inkling-2-mini",
        aliases: &["inkling2-mini", "inkling-2", "inkling"],
        label: "Inkling 2 Mini (Strata & Colibri MoE)",
        family: "inkling",
        origin: CatalogOrigin::StrataAndColibri,
        params_label: "Mini MoE",
        active_params_b: 2.5,
        min_vram_gb: 4,
        min_ram_gb: 12,
        base_tps: 110.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &[
            "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
            "unsloth/Inkling-2-Mini-GGUF",
            "oracomputing/Inkling-2-Mini-Ora-GGUF",
        ],
        packs: &[
            ModelPack {
                name: "2.4bpw",
                repo: "oracomputing/Inkling-2-Mini-Ora-GGUF",
                quant: "2.4bpw",
                size_gb: 7.23,
                min_vram_gb: 6,
                min_ram_gb: 12,
                quality: 77,
                files: &[
                    PackFile { name: "Inkling-2-Mini-Ora-2.4bpw.gguf", bytes: 7764270688, role: PackFileRole::Weights },
                ],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "2.6bpw",
                repo: "oracomputing/Inkling-2-Mini-Ora-GGUF",
                quant: "2.6bpw",
                size_gb: 7.87,
                min_vram_gb: 6,
                min_ram_gb: 12,
                quality: 80,
                files: &[
                    PackFile { name: "Inkling-2-Mini-Ora-2.6bpw.gguf", bytes: 8449059776, role: PackFileRole::Weights },
                ],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q2_K_XL",
                repo: "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
                quant: "Q2_K_XL",
                size_gb: 9.1,
                min_vram_gb: 4,
                min_ram_gb: 12,
                quality: 74,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ3_S",
                repo: "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
                quant: "IQ3_S",
                size_gb: 10.6,
                min_vram_gb: 4,
                min_ram_gb: 12,
                quality: 78,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ4_XS",
                repo: "unsloth/Inkling-2-Mini-GGUF",
                quant: "UD-IQ4_XS",
                size_gb: 14.7,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 86,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q4_K_XL",
                repo: "unsloth/Inkling-2-Mini-GGUF",
                quant: "UD-Q4_K_XL",
                size_gb: 16.4,
                min_vram_gb: 8,
                min_ram_gb: 20,
                quality: 92,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q8_K_XL",
                repo: "unsloth/Inkling-2-Mini-GGUF",
                quant: "UD-Q8_K_XL",
                size_gb: 21.3,
                min_vram_gb: 12,
                min_ram_gb: 28,
                quality: 98,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "4–24 GiB GPU sweet-spot assistant with GSQ-RCO Q2_K_XL/IQ3_S and Unsloth UD-IQ4_XS/UD-Q4_K_XL/UD-Q8_K_XL GGUF packs",
    },
    // 3. Qwen4-35B-A3B (Strata, LocalMaxxer & Colibri flagship — verified GGUF packs)
    DesktopModel {
        id: "qwen4-35b-a3b",
        aliases: &["qwen4-35b", "qwen4"],
        label: "Qwen4-35B-A3B (Strata, LocalMaxxer & Colibri Flagship)",
        family: "qwen4",
        origin: CatalogOrigin::StrataLocalMaxxerAndColibri,
        params_label: "35B (3B active)",
        active_params_b: 3.0,
        min_vram_gb: 6,
        min_ram_gb: 16,
        base_tps: 100.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "oracomputing/Qwen4-35B-A3B-Ora-GGUF"],
        packs: &[
            ModelPack {
                name: "2.6bpw",
                repo: "oracomputing/Qwen4-35B-A3B-Ora-GGUF",
                quant: "2.6bpw",
                size_gb: 11.05,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 80,
                files: &[
                    PackFile { name: "Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf", bytes: 11868602656, role: PackFileRole::Weights },
                    PackFile { name: "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf", bytes: 11520258240, role: PackFileRole::NgramTable },
                ],
                drafter_gb: 0.0,
                ram_extra_gb: 10.73,
            },
            ModelPack {
                name: "3.5bpw",
                repo: "oracomputing/Qwen4-35B-A3B-Ora-GGUF",
                quant: "3.5bpw",
                size_gb: 14.42,
                min_vram_gb: 10,
                min_ram_gb: 20,
                quality: 90,
                files: &[
                    PackFile { name: "Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf", bytes: 15487172896, role: PackFileRole::Weights },
                    PackFile { name: "Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf", bytes: 11520258240, role: PackFileRole::NgramTable },
                ],
                drafter_gb: 0.0,
                ram_extra_gb: 10.73,
            },
            ModelPack {
                name: "IQ2_S",
                repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                quant: "IQ2_S",
                size_gb: 12.5,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 72,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q2_K_XL",
                repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                quant: "Q2_K_XL",
                size_gb: 13.5,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 76,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ3_XXS",
                repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                quant: "IQ3_XXS",
                size_gb: 14.5,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 80,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q3_K_XXS",
                repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                quant: "Q3_K_XXS",
                size_gb: 13.5,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 78,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ3_S",
                repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                quant: "IQ3_S",
                size_gb: 15.5,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 84,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q3_K",
                repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                quant: "Q3_K",
                size_gb: 15.5,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 86,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q3_K_XL",
                repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                quant: "Q3_K_XL",
                size_gb: 17.5,
                min_vram_gb: 8,
                min_ram_gb: 20,
                quality: 90,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q4_K_S",
                repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                quant: "Q4_K_S",
                size_gb: 19.5,
                min_vram_gb: 8,
                min_ram_gb: 24,
                quality: 94,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Strata & LocalMaxxer flagship — coding, tool calling & reasoning via the eight ISTA-DASLab GSQ-RCO GGUF builds (IQ2_S..Q4_K_S; Q3_K recommended) plus the shared n-gram table (BF16, or Q8_0 when disk is short)",
    },
    // 4. Meta Muse-Glimmer 1.5 30B (Strata, + DFlash-2 & Vision sidecars)
    DesktopModel {
        id: "muse-glimmer-1.5-30b",
        aliases: &["glimmer-30b", "muse-glimmer", "glimmer-1.5", "glimmer"],
        label: "Meta Muse-Glimmer 1.5 30B (+ DFlash-2 & Vision)",
        family: "glimmer",
        origin: CatalogOrigin::Strata,
        params_label: "28B dense",
        // Dense (no experts; docs/GLIMMER.md): every token reads all weights, so speed is bandwidth / model size.
        active_params_b: 28.0,
        min_vram_gb: 6,
        min_ram_gb: 16,
        base_tps: 16.0,
        has_vision: true,
        has_speculative: true,
        macos_supported: true,
        allowlisted_repos: &[
            "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
            "unsloth/Muse-Glimmer-1.5-30B-GGUF",
            "meta-models/Muse-Glimmer-1.5-30B-GGUF",
            "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF",
        ],
        packs: &[
            ModelPack {
                name: "2.5bpw",
                repo: "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF",
                quant: "2.5bpw",
                size_gb: 8.27,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 80,
                files: &[
                    PackFile { name: "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf", bytes: 8878616000, role: PackFileRole::Weights },
                ],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "3.1bpw",
                repo: "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF",
                quant: "3.1bpw",
                size_gb: 10.0,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 86,
                files: &[
                    PackFile { name: "Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf", bytes: 10740545472, role: PackFileRole::Weights },
                ],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ2_XS",
                repo: "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
                quant: "IQ2_XS",
                size_gb: 10.2,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 74,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ2_S",
                repo: "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
                quant: "IQ2_S",
                size_gb: 11.0,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 77,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ3_XXS",
                repo: "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
                quant: "IQ3_XXS",
                size_gb: 11.8,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 80,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ3_S",
                repo: "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
                quant: "IQ3_S",
                size_gb: 12.5,
                min_vram_gb: 6,
                min_ram_gb: 16,
                quality: 83,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q4_K_XL",
                repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
                quant: "UD-Q4_K_XL",
                size_gb: 14.6,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 90,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "INT4-Q4_K",
                repo: "meta-models/Muse-Glimmer-1.5-30B-GGUF",
                quant: "Q4_K",
                size_gb: 14.6,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 91,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q8_0",
                repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
                quant: "Q8_0",
                size_gb: 27.6,
                min_vram_gb: 16,
                min_ram_gb: 32,
                quality: 99,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "1M-context multimodal reasoning flagship with lossless DFlash-2 speculative & Vision sidecars",
    },
    // 5a. Qwen3.6-35B-A3B (Strata & Colibri)
    DesktopModel {
        id: "qwen3.6-35b-a3b",
        aliases: &["qwen3.6-35b", "qwen3.6"],
        label: "Qwen3.6-35B-A3B (Strata & Colibri Coding/Agent MoE)",
        family: "qwen3",
        origin: CatalogOrigin::StrataAndColibri,
        params_label: "35B (3B active)",
        active_params_b: 3.0,
        min_vram_gb: 8,
        min_ram_gb: 16,
        base_tps: 92.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["unsloth/Qwen3.6-35B-A3B-GGUF"],
        packs: &[
            ModelPack {
                name: "UD-Q4_K_XL",
                repo: "unsloth/Qwen3.6-35B-A3B-GGUF",
                quant: "UD-Q4_K_XL",
                size_gb: 21.5,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 88,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q6_K_XL",
                repo: "unsloth/Qwen3.6-35B-A3B-GGUF",
                quant: "UD-Q6_K_XL",
                size_gb: 29.5,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 95,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q8_0",
                repo: "unsloth/Qwen3.6-35B-A3B-GGUF",
                quant: "Q8_0",
                size_gb: 37.5,
                min_vram_gb: 16,
                min_ram_gb: 48,
                quality: 99,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Strata 35B-A3B sparse MoE in Unsloth Dynamic Q4/Q6/Q8 precision",
    },
    // 5b. Ornith-1.5-35B-A3B (Strata)
    DesktopModel {
        id: "ornith-1.5-35b-a3b",
        aliases: &["ornith-1.5", "ornith-35b", "ornith"],
        label: "Ornith-1.5-35B-A3B (Strata Reasoning MoE)",
        family: "ornith",
        origin: CatalogOrigin::Strata,
        params_label: "35B (3B active)",
        active_params_b: 3.0,
        min_vram_gb: 8,
        min_ram_gb: 16,
        base_tps: 92.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["ornith-ai/Ornith-1.5-35B-A3B-GGUF"],
        packs: &[
            ModelPack {
                name: "Q4_K_M",
                repo: "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
                quant: "Q4_K_M",
                size_gb: 21.0,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 87,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q5_K_M",
                repo: "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
                quant: "Q5_K_M",
                size_gb: 25.0,
                min_vram_gb: 8,
                min_ram_gb: 24,
                quality: 92,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q6_K",
                repo: "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
                quant: "Q6_K",
                size_gb: 29.0,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 96,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q8_0",
                repo: "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
                quant: "Q8_0",
                size_gb: 37.0,
                min_vram_gb: 16,
                min_ram_gb: 48,
                quality: 99,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Strata Ornith 1.5 35B-A3B MoE tuned for coding and structured problem solving",
    },
    // 5c. Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA Nemotron-H hybrid: Mamba-2 + NoPE attention + sigmoid MoE)
    DesktopModel {
        id: "nemotron-cascade-3-30b-a3b",
        aliases: &["nemotron-cascade-3", "cascade-3-30b", "nemotron-labs-cascade-3", "nemotron-3-nano"],
        label: "Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA Mamba-2 + MoE Agentic Coding)",
        family: "nemotron",
        origin: CatalogOrigin::Community,
        params_label: "30B (3.5B active)",
        active_params_b: 3.5,
        min_vram_gb: 8,
        min_ram_gb: 16,
        base_tps: 85.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"],
        packs: &[
            // The 2688-wide hidden / 1856-wide expert dims are not multiples of 256, so llama.cpp's
            // quantizer falls back to legacy Q4_0/Q4_1/Q5_0/Q8_0 blocks for most tensors even in the "K" files.
            ModelPack {
                name: "Q4_0",
                repo: "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
                quant: "Q4_0",
                size_gb: 17.0,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 86,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q4_K_M",
                repo: "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
                quant: "Q4_K_M",
                size_gb: 23.0,
                min_vram_gb: 12,
                min_ram_gb: 24,
                quality: 91,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q5_K_M",
                repo: "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
                quant: "Q5_K_M",
                size_gb: 24.4,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 94,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q8_0",
                repo: "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
                quant: "Q8_0",
                size_gb: 31.3,
                min_vram_gb: 16,
                min_ram_gb: 48,
                quality: 99,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "NVIDIA Nemotron-3-Nano hybrid (23 Mamba-2 + 23 MoE + 6 attention layers), OpenMDW-1.1 licensed, strong agentic coding; bartowski GGUF quants",
    },
    // 5d. Nemotron-Labs-Dory2.0-4B (NVIDIA looped Gated DeltaProduct + attention + squared-ReLU MLP, 4 recurrent loops)
    DesktopModel {
        id: "nemotron-dory2-4b",
        aliases: &["dory2", "dory-2", "dory2.0", "nemotron-dory2", "nemotron-labs-dory2", "dory2-4b"],
        label: "Nemotron-Labs-Dory2.0-4B (NVIDIA Looped Reasoning, 4 recurrent loops)",
        family: "nemotron",
        origin: CatalogOrigin::Community,
        params_label: "4B dense (looped 4x)",
        active_params_b: 4.0,
        min_vram_gb: 6,
        min_ram_gb: 8,
        base_tps: 70.0,
        has_vision: false,
        has_speculative: true,
        macos_supported: true,
        allowlisted_repos: &["nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4-GGUF", "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF"],
        packs: &[
            // Official NVIDIA GGUFs. NVFP4 carries per-tensor `.scale` multipliers (applied by the GPU graph).
            ModelPack {
                name: "NVFP4",
                repo: "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4-GGUF",
                quant: "NVFP4",
                size_gb: 4.32,
                min_vram_gb: 6,
                min_ram_gb: 8,
                quality: 95,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "BF16",
                repo: "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF",
                quant: "BF16",
                size_gb: 7.68,
                min_vram_gb: 10,
                min_ram_gb: 16,
                quality: 100,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "NVIDIA Dory2.0 4B looped reasoning model (14 input + 24 recurrent x4 loops + 14 output layers: Gated DeltaProduct, attention, relu^2 MLP), OpenMDW-1.1 licensed; loop count 1-4 per request (`loops`, `TLLM_LOOPS`, default 4), optional loop self-speculation",
    },
    // 6. Qwen3.8-Flash-Next (+ Coder) (Strata & Colibri)
    DesktopModel {
        id: "qwen3.8-flash-next",
        aliases: &["qwen3.8-flash", "qwen3.8-coder", "qwen3.8"],
        label: "Qwen3.8-Flash-Next (+ Coder)",
        family: "qwen3",
        origin: CatalogOrigin::StrataAndColibri,
        params_label: "Flash-Next MoE",
        active_params_b: 4.0,
        min_vram_gb: 8,
        min_ram_gb: 16,
        base_tps: 72.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &[
            "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
            "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF",
            "unsloth/Qwen3.8-Flash-Next-GGUF",
        ],
        packs: &[
            ModelPack {
                name: "Coder-IQ1_M",
                repo: "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF",
                quant: "IQ1_M",
                size_gb: 54.4,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 74,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q2_0",
                repo: "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                quant: "Q2_0",
                size_gb: 61.9,
                min_vram_gb: 8,
                min_ram_gb: 24,
                quality: 79,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ2_XS",
                repo: "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                quant: "IQ2_XS",
                size_gb: 63.4,
                min_vram_gb: 8,
                min_ram_gb: 24,
                quality: 81,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ3_XXS",
                repo: "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                quant: "IQ3_XXS",
                size_gb: 70.6,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 88,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q2_K_XL",
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
                quant: "UD-Q2_K_XL",
                size_gb: 74.1,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 85,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ3_S",
                repo: "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                quant: "IQ3_S",
                size_gb: 77.9,
                min_vram_gb: 16,
                min_ram_gb: 48,
                quality: 94,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q4_K_XL",
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
                quant: "UD-Q4_K_XL",
                size_gb: 103.7,
                min_vram_gb: 16,
                min_ram_gb: 48,
                quality: 96,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Strata Qwen3.8-Flash-Next & Coder specialist with verified GSQ-RCO and Unsloth GGUF packs",
    },
    // 7. Mistral 5 NemoChonk Nano 95B-A7B (Strata, + MTP & Vision sidecars — verified GGUF packs)
    DesktopModel {
        id: "nemochonk-nano-95b",
        aliases: &["nemochonk-95b", "nemochonk", "nano-95b"],
        label: "Mistral 5 NemoChonk Nano 95B-A7B (+ MTP & Vision)",
        family: "nemochonk",
        origin: CatalogOrigin::Strata,
        params_label: "95B (7B active)",
        active_params_b: 7.0,
        min_vram_gb: 8,
        min_ram_gb: 16,
        base_tps: 65.0,
        has_vision: true,
        has_speculative: true,
        macos_supported: true,
        allowlisted_repos: &["unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"],
        packs: &[
            ModelPack {
                name: "UD-IQ2_XXS",
                repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                quant: "UD-IQ2_XXS",
                size_gb: 24.9,
                min_vram_gb: 8,
                min_ram_gb: 16,
                quality: 80,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q2_K_XL",
                repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                quant: "UD-Q2_K_XL",
                size_gb: 35.7,
                min_vram_gb: 8,
                min_ram_gb: 24,
                quality: 84,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ3_XXS",
                repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                quant: "UD-IQ3_XXS",
                size_gb: 38.6,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 88,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q4_K_XL",
                repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                quant: "UD-Q4_K_XL",
                size_gb: 49.7,
                min_vram_gb: 16,
                min_ram_gb: 48,
                quality: 94,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q8_K_XL",
                repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                quant: "UD-Q8_K_XL",
                size_gb: 54.0,
                min_vram_gb: 24,
                min_ram_gb: 64,
                quality: 99,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Hybrid Gated-DeltaNet + DSA sparse attention + 512-expert MoE with MTP & Vision sidecars",
    },
    // 8. Tencent Hy4-Flash (Strata — verified GGUF packs)
    DesktopModel {
        id: "hy4-flash",
        aliases: &["tencent-hy4-flash", "hy4"],
        label: "Tencent Hy4-Flash (Strata MoE)",
        family: "hy4",
        origin: CatalogOrigin::Strata,
        params_label: "Large Flash MoE",
        active_params_b: 8.0,
        min_vram_gb: 12,
        min_ram_gb: 32,
        base_tps: 55.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF", "AngelSlim/Hy4-flash-GGUF"],
        packs: &[
            ModelPack {
                name: "IQ2_XXS",
                repo: "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF",
                quant: "IQ2_XXS",
                size_gb: 41.4,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 80,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ2_S",
                repo: "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF",
                quant: "IQ2_S",
                size_gb: 50.4,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 84,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q2_K_XL",
                repo: "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF",
                quant: "Q2_K_XL",
                size_gb: 54.9,
                min_vram_gb: 16,
                min_ram_gb: 48,
                quality: 88,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q3_K_S",
                repo: "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF",
                quant: "Q3_K_S",
                size_gb: 64.0,
                min_vram_gb: 16,
                min_ram_gb: 48,
                quality: 92,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q4_K_M",
                repo: "AngelSlim/Hy4-flash-GGUF",
                quant: "Q4_K_M",
                size_gb: 156.8,
                min_vram_gb: 24,
                min_ram_gb: 64,
                quality: 97,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Tencent Hy4-Flash high-capacity workstation MoE via verified GSQ-RCO and AngelSlim GGUF packs",
    },
    // 9. Ling 3.2 Air (Strata — verified GGUF packs)
    DesktopModel {
        id: "ling-3.2-air",
        aliases: &["ling-3.2", "ling"],
        label: "Ling 3.2 Air (Air MoE)",
        family: "ling",
        origin: CatalogOrigin::Strata,
        params_label: "Air MoE",
        active_params_b: 9.0,
        min_vram_gb: 12,
        min_ram_gb: 32,
        base_tps: 50.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["bartowski/Ling-3.2-air-GGUF"],
        packs: &[
            ModelPack {
                name: "IQ2_XXS",
                repo: "bartowski/Ling-3.2-air-GGUF",
                quant: "IQ2_XXS",
                size_gb: 35.8,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 80,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ3_XXS",
                repo: "bartowski/Ling-3.2-air-GGUF",
                quant: "IQ3_XXS",
                size_gb: 51.9,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 86,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q4_K_M",
                repo: "bartowski/Ling-3.2-air-GGUF",
                quant: "Q4_K_M",
                size_gb: 74.9,
                min_vram_gb: 16,
                min_ram_gb: 48,
                quality: 94,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q5_K_M",
                repo: "bartowski/Ling-3.2-air-GGUF",
                quant: "Q5_K_M",
                size_gb: 90.9,
                min_vram_gb: 24,
                min_ram_gb: 64,
                quality: 98,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Ling 3.2 Air long-horizon coding and reasoning MoE via verified bartowski GGUF packs",
    },
    // 9b. Ling 3.3 Flash (bailingmoe3 with the q-lora / DSA-indexer MLA layers; ~270 GB in FP8)
    DesktopModel {
        id: "ling-3.3-flash",
        aliases: &["ling-3.3", "ling3.3"],
        label: "Ling 3.3 Flash (270B MoE, 1M context)",
        family: "ling",
        origin: CatalogOrigin::Community,
        params_label: "270B MoE",
        active_params_b: 13.0,
        min_vram_gb: 12,
        min_ram_gb: 48,
        base_tps: 20.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["Xylolabs/Ling-3.3-flash-GGUF"],
        packs: &[
            ModelPack {
                name: "IQ1_M",
                repo: "Xylolabs/Ling-3.3-flash-GGUF",
                quant: "IQ1_M",
                size_gb: 139.1,
                min_vram_gb: 12,
                min_ram_gb: 48,
                quality: 78,
            },
            ModelPack {
                name: "IQ2_S",
                repo: "Xylolabs/Ling-3.3-flash-GGUF",
                quant: "IQ2_S",
                size_gb: 171.0,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 84,
            },
            ModelPack {
                name: "IQ2_M",
                repo: "Xylolabs/Ling-3.3-flash-GGUF",
                quant: "IQ2_M",
                size_gb: 194.5,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 88,
            },
            ModelPack {
                name: "Q4_K_M",
                repo: "Xylolabs/Ling-3.3-flash-GGUF",
                quant: "Q4_K_M",
                size_gb: 336.9,
                min_vram_gb: 24,
                min_ram_gb: 96,
                quality: 96,
            },
        ],
        summary: "Ling 3.3 Flash long-context agentic MoE (72 layers: Kimi-delta-attention + MLA, 512 experts) via Xylolabs GGUF packs; text only, experts stream through VRAM",
    },
    // 10. DeepSeek-V4.1-Flash-1214 (Strata, LocalMaxxer & Colibri 700B+ MoE)
    DesktopModel {
        id: "deepseek-v4.1-flash",
        aliases: &["deepseek-v4.1-flash-1214", "deepseek-v4.1", "deepseek-v4"],
        label: "DeepSeek-V4.1-Flash-1214 (700B+ Frontier MoE)",
        family: "deepseek",
        origin: CatalogOrigin::StrataLocalMaxxerAndColibri,
        params_label: "700B+ MoE",
        active_params_b: 14.0,
        min_vram_gb: 8,
        min_ram_gb: 32,
        base_tps: 38.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: false,
        allowlisted_repos: &[
            "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
            "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
        ],
        packs: &[
            ModelPack {
                name: "IQ1_S",
                repo: "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
                quant: "IQ1_S",
                size_gb: 96.7,
                min_vram_gb: 8,
                min_ram_gb: 32,
                quality: 80,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ1_M",
                repo: "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
                quant: "IQ1_M",
                size_gb: 112.7,
                min_vram_gb: 12,
                min_ram_gb: 48,
                quality: 88,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "IQ2_XXS",
                repo: "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
                quant: "IQ2_XXS",
                size_gb: 129.3,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 95,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ1_S",
                repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
                quant: "UD-IQ1_S",
                size_gb: 217.0,
                min_vram_gb: 12,
                min_ram_gb: 64,
                quality: 84,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ1_M",
                repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
                quant: "UD-IQ1_M",
                size_gb: 233.2,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 90,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary:
            "Strata, LocalMaxxer & Colibri 700B+ MoE via GSQ-RCO & Unsloth Dynamic (incl. Engram) with NVMe streaming",
    },
    // 11. Qwen3-Coder-30B-A3B-Instruct (Colibri coding MoE)
    DesktopModel {
        id: "qwen3-coder-30b-a3b",
        aliases: &["qwen3-coder-30b", "qwen3-coder"],
        label: "Qwen3-Coder-30B-A3B-Instruct (Colibri Coding MoE)",
        family: "qwen3",
        origin: CatalogOrigin::Colibri,
        params_label: "30B (3B active)",
        active_params_b: 3.0,
        min_vram_gb: 8,
        min_ram_gb: 24,
        base_tps: 96.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"],
        packs: &[
            ModelPack {
                name: "UD-Q4_K_XL",
                repo: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
                quant: "UD-Q4_K_XL",
                size_gb: 16.5,
                min_vram_gb: 8,
                min_ram_gb: 24,
                quality: 88,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q4_K_M",
                repo: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
                quant: "Q4_K_M",
                size_gb: 17.3,
                min_vram_gb: 8,
                min_ram_gb: 24,
                quality: 90,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q8_0",
                repo: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
                quant: "Q8_0",
                size_gb: 30.3,
                min_vram_gb: 16,
                min_ram_gb: 40,
                quality: 98,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Colibri 30B-A3B agentic coding MoE (256K native context) via Unsloth GGUF",
    },
    // 12. Qwen3-Coder-Next (Colibri 80B-A3B coding MoE)
    DesktopModel {
        id: "qwen3-coder-next",
        aliases: &["qwen3-coder-80b"],
        label: "Qwen3-Coder-Next 80B-A3B (Colibri Coding MoE)",
        family: "qwen3",
        origin: CatalogOrigin::Colibri,
        params_label: "80B (3B active)",
        active_params_b: 3.0,
        min_vram_gb: 8,
        min_ram_gb: 24,
        base_tps: 84.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["unsloth/Qwen3-Coder-Next-GGUF"],
        packs: &[
            ModelPack {
                name: "UD-IQ3_XXS",
                repo: "unsloth/Qwen3-Coder-Next-GGUF",
                quant: "UD-IQ3_XXS",
                size_gb: 26.5,
                min_vram_gb: 8,
                min_ram_gb: 24,
                quality: 78,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ4_XS",
                repo: "unsloth/Qwen3-Coder-Next-GGUF",
                quant: "UD-IQ4_XS",
                size_gb: 35.8,
                min_vram_gb: 8,
                min_ram_gb: 32,
                quality: 86,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "Q4_K_M",
                repo: "unsloth/Qwen3-Coder-Next-GGUF",
                quant: "Q4_K_M",
                size_gb: 45.2,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 92,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q4_K_XL",
                repo: "unsloth/Qwen3-Coder-Next-GGUF",
                quant: "UD-Q4_K_XL",
                size_gb: 46.2,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 95,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Colibri 80B-A3B 512-expert coding MoE (256K native context) via Unsloth Dynamic GGUF",
    },
    // 13. GLM-5.3-Flash (Colibri 320B-A18B multimodal MoE)
    DesktopModel {
        id: "glm-5.3-flash",
        aliases: &["glm5.3-flash", "glm-5.3f"],
        label: "GLM-5.3-Flash (Colibri 320B-A18B Multimodal MoE)",
        family: "glm5",
        origin: CatalogOrigin::Colibri,
        params_label: "320B (18B active)",
        active_params_b: 18.0,
        min_vram_gb: 8,
        min_ram_gb: 32,
        base_tps: 32.0,
        has_vision: true,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["unsloth/GLM-5.3-Flash-GGUF", "ggml-org/GLM-5.3-Flash-GGUF"],
        packs: &[
            ModelPack {
                name: "UD-IQ1_S",
                repo: "unsloth/GLM-5.3-Flash-GGUF",
                quant: "UD-IQ1_S",
                size_gb: 86.7,
                min_vram_gb: 8,
                min_ram_gb: 32,
                quality: 76,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ2_XXS",
                repo: "unsloth/GLM-5.3-Flash-GGUF",
                quant: "UD-IQ2_XXS",
                size_gb: 94.8,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 82,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q2_K_XL",
                repo: "unsloth/GLM-5.3-Flash-GGUF",
                quant: "UD-Q2_K_XL",
                size_gb: 101.2,
                min_vram_gb: 12,
                min_ram_gb: 48,
                quality: 86,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q4_K_XL",
                repo: "unsloth/GLM-5.3-Flash-GGUF",
                quant: "UD-Q4_K_XL",
                size_gb: 186.0,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 94,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Colibri hybrid sparse/linear-attention multimodal MoE (mmproj vision sidecar) with NVMe streaming",
    },
    // 14. MiMo-V2.6-Flash (Colibri 309B-A15B omnimodal MoE)
    DesktopModel {
        id: "mimo-v2.6-flash",
        aliases: &["mimo-v2.6", "mimo-flash"],
        label: "MiMo-V2.6-Flash (Colibri 309B-A15B Omnimodal MoE)",
        family: "mimo",
        origin: CatalogOrigin::Colibri,
        params_label: "309B (15B active)",
        active_params_b: 15.0,
        min_vram_gb: 12,
        min_ram_gb: 32,
        base_tps: 34.0,
        has_vision: true,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["ggml-org/MiMo-V2.6-Flash-RL-GGUF", "ggml-org/MiMo-V2.6-Flash-MOPD-GGUF"],
        packs: &[
            ModelPack {
                name: "Q2_K",
                repo: "ggml-org/MiMo-V2.6-Flash-RL-GGUF",
                quant: "Q2_K",
                size_gb: 117.3,
                min_vram_gb: 12,
                min_ram_gb: 32,
                quality: 80,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "MXFP4",
                repo: "ggml-org/MiMo-V2.6-Flash-RL-GGUF",
                quant: "MXFP4",
                size_gb: 155.9,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 92,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Colibri Xiaomi MiMo-V2.6-Flash omnimodal MoE (RL & MOPD GGUF) with NVMe expert streaming",
    },
    // 15. GLM-5.2 (Colibri 744B-A40B reasoning/coding MoE)
    DesktopModel {
        id: "glm-5.2",
        aliases: &["glm5.2"],
        label: "GLM-5.2 (Colibri 744B-A40B Frontier MoE)",
        family: "glm5",
        origin: CatalogOrigin::Colibri,
        params_label: "744B (40B active)",
        active_params_b: 40.0,
        min_vram_gb: 12,
        min_ram_gb: 48,
        base_tps: 20.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["unsloth/GLM-5.2-GGUF"],
        packs: &[
            ModelPack {
                name: "UD-IQ1_S",
                repo: "unsloth/GLM-5.2-GGUF",
                quant: "UD-IQ1_S",
                size_gb: 202.1,
                min_vram_gb: 12,
                min_ram_gb: 48,
                quality: 78,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ1_M",
                repo: "unsloth/GLM-5.2-GGUF",
                quant: "UD-IQ1_M",
                size_gb: 212.3,
                min_vram_gb: 12,
                min_ram_gb: 48,
                quality: 82,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ2_XXS",
                repo: "unsloth/GLM-5.2-GGUF",
                quant: "UD-IQ2_XXS",
                size_gb: 221.7,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 86,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ2_M",
                repo: "unsloth/GLM-5.2-GGUF",
                quant: "UD-IQ2_M",
                size_gb: 222.6,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 89,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Colibri 744B-A40B DSA sparse-attention MoE (1M context) via Unsloth Dynamic GGUF",
    },
    // 16. GLM-5.3 (Colibri 744B-A40B agentic MoE)
    DesktopModel {
        id: "glm-5.3",
        aliases: &["glm5.3"],
        label: "GLM-5.3 (Colibri 744B-A40B Agentic MoE)",
        family: "glm5",
        origin: CatalogOrigin::Colibri,
        params_label: "744B (40B active)",
        active_params_b: 40.0,
        min_vram_gb: 12,
        min_ram_gb: 48,
        base_tps: 20.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["unsloth/GLM-5.3-GGUF"],
        packs: &[
            ModelPack {
                name: "UD-IQ1_S",
                repo: "unsloth/GLM-5.3-GGUF",
                quant: "UD-IQ1_S",
                size_gb: 202.1,
                min_vram_gb: 12,
                min_ram_gb: 48,
                quality: 80,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ1_M",
                repo: "unsloth/GLM-5.3-GGUF",
                quant: "UD-IQ1_M",
                size_gb: 212.3,
                min_vram_gb: 12,
                min_ram_gb: 48,
                quality: 84,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q2_K_XL",
                repo: "unsloth/GLM-5.3-GGUF",
                quant: "UD-Q2_K_XL",
                size_gb: 236.4,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 91,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ2_M",
                repo: "unsloth/GLM-5.3-GGUF",
                quant: "UD-IQ2_M",
                size_gb: 222.2,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 88,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Colibri 744B-A40B agentic & terminal-coding MoE (1M context) via Unsloth Dynamic GGUF",
    },
    // 17. Mistral Large 4 1T-A52B (Colibri frontier MoE)
    DesktopModel {
        id: "mistral-large-4-1t",
        aliases: &["mistral-large-4", "le-chonk"],
        label: "Mistral Large 4 1T-A52B (Colibri Frontier MoE)",
        family: "mistral",
        origin: CatalogOrigin::Colibri,
        params_label: "1T (52B active)",
        active_params_b: 52.0,
        min_vram_gb: 16,
        min_ram_gb: 64,
        base_tps: 16.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["unsloth/Mistral-Large-4-1T-A52B-GGUF"],
        packs: &[
            ModelPack {
                name: "UD-IQ1_S",
                repo: "unsloth/Mistral-Large-4-1T-A52B-GGUF",
                quant: "UD-IQ1_S",
                size_gb: 217.0,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 78,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ1_M",
                repo: "unsloth/Mistral-Large-4-1T-A52B-GGUF",
                quant: "UD-IQ1_M",
                size_gb: 242.1,
                min_vram_gb: 16,
                min_ram_gb: 64,
                quality: 82,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ2_XXS",
                repo: "unsloth/Mistral-Large-4-1T-A52B-GGUF",
                quant: "UD-IQ2_XXS",
                size_gb: 281.3,
                min_vram_gb: 16,
                min_ram_gb: 96,
                quality: 88,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q2_K_XL",
                repo: "unsloth/Mistral-Large-4-1T-A52B-GGUF",
                quant: "UD-Q2_K_XL",
                size_gb: 352.0,
                min_vram_gb: 24,
                min_ram_gb: 128,
                quality: 94,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Colibri 1T-A52B frontier MoE via Unsloth Dynamic GGUF with hierarchical NVMe expert streaming",
    },
    // 18. MiMo-V2.6-Pro (Colibri 1.02T-A42B flagship MoE)
    DesktopModel {
        id: "mimo-v2.6-pro",
        aliases: &["mimo-pro"],
        label: "MiMo-V2.6-Pro (Colibri 1.02T-A42B MoE)",
        family: "mimo",
        origin: CatalogOrigin::Colibri,
        params_label: "1.02T (42B active)",
        active_params_b: 42.0,
        min_vram_gb: 16,
        min_ram_gb: 96,
        base_tps: 16.0,
        has_vision: false,
        has_speculative: false,
        macos_supported: true,
        allowlisted_repos: &["ggml-org/MiMo-V2.6-Pro-RL-GGUF", "ggml-org/MiMo-V2.6-Pro-MOPD-GGUF"],
        packs: &[ModelPack {
            name: "Q2_K",
            repo: "ggml-org/MiMo-V2.6-Pro-RL-GGUF",
            quant: "Q2_K",
            size_gb: 390.2,
            min_vram_gb: 16,
            min_ram_gb: 96,
            quality: 88,
            files: &[],
            drafter_gb: 0.0,
            ram_extra_gb: 0.0,
        }],
        summary: "Colibri Xiaomi MiMo-V2.6-Pro 1.02T-A42B frontier MoE (RL & MOPD GGUF) with NVMe streaming",
    },
    // 19. Kimi-K3 (Colibri 2.8T-A104B multimodal frontier MoE)
    DesktopModel {
        id: "kimi-k3",
        aliases: &["kimi3"],
        label: "Kimi-K3 (Colibri 2.8T-A104B Multimodal MoE)",
        family: "kimi",
        origin: CatalogOrigin::Colibri,
        params_label: "2.8T (104B active)",
        active_params_b: 104.0,
        min_vram_gb: 24,
        min_ram_gb: 128,
        base_tps: 9.0,
        has_vision: true,
        has_speculative: false,
        macos_supported: false,
        allowlisted_repos: &["unsloth/Kimi-K3-GGUF"],
        packs: &[
            ModelPack {
                name: "UD-IQ1_S",
                repo: "unsloth/Kimi-K3-GGUF",
                quant: "UD-IQ1_S",
                size_gb: 553.2,
                min_vram_gb: 24,
                min_ram_gb: 128,
                quality: 78,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ1_M",
                repo: "unsloth/Kimi-K3-GGUF",
                quant: "UD-IQ1_M",
                size_gb: 604.3,
                min_vram_gb: 24,
                min_ram_gb: 128,
                quality: 83,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-IQ2_XXS",
                repo: "unsloth/Kimi-K3-GGUF",
                quant: "UD-IQ2_XXS",
                size_gb: 662.3,
                min_vram_gb: 24,
                min_ram_gb: 192,
                quality: 88,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "UD-Q2_K_XL",
                repo: "unsloth/Kimi-K3-GGUF",
                quant: "UD-Q2_K_XL",
                size_gb: 802.1,
                min_vram_gb: 32,
                min_ram_gb: 256,
                quality: 94,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Colibri Moonshot Kimi-K3 2.8T-A104B sparse-attention multimodal MoE via Unsloth Dynamic GGUF",
    },
    // 20. Kimi-K3.1-Pro (Colibri 2.8T-A104B multimodal frontier MoE)
    DesktopModel {
        id: "kimi-k3.1-pro",
        aliases: &["kimi-k3.1", "kimi3.1-pro"],
        label: "Kimi-K3.1-Pro (Colibri 2.8T-A104B Multimodal MoE)",
        family: "kimi",
        origin: CatalogOrigin::Colibri,
        params_label: "2.8T (104B active)",
        active_params_b: 104.0,
        min_vram_gb: 24,
        min_ram_gb: 128,
        base_tps: 9.0,
        has_vision: true,
        has_speculative: false,
        macos_supported: false,
        allowlisted_repos: &["KarLexAI/Kimi-K3.1-Pro-GGUF"],
        packs: &[
            ModelPack {
                name: "KLX-IQ1_S",
                repo: "KarLexAI/Kimi-K3.1-Pro-GGUF",
                quant: "IQ1_S",
                size_gb: 552.0,
                min_vram_gb: 24,
                min_ram_gb: 128,
                quality: 80,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "KLX-IQ1_M",
                repo: "KarLexAI/Kimi-K3.1-Pro-GGUF",
                quant: "IQ1_M",
                size_gb: 603.4,
                min_vram_gb: 24,
                min_ram_gb: 128,
                quality: 85,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
            ModelPack {
                name: "KLX-IQ2_XXS",
                repo: "KarLexAI/Kimi-K3.1-Pro-GGUF",
                quant: "IQ2_XXS",
                size_gb: 661.1,
                min_vram_gb: 24,
                min_ram_gb: 192,
                quality: 90,
                files: &[],
                drafter_gb: 0.0,
                ram_extra_gb: 0.0,
            },
        ],
        summary: "Colibri Moonshot Kimi-K3.1-Pro 2.8T-A104B multimodal MoE (KLX ultra-low-bit GGUF) for NVMe streaming",
    },
];

/// Return all curated Desktop Mode models.
pub fn desktop_models() -> &'static [DesktopModel] {
    DESKTOP_MODELS
}

/// Find a curated Desktop Mode model by exact ID or alias (case-insensitive).
pub fn find_desktop_model(id_or_alias: &str) -> Option<&'static DesktopModel> {
    let q = id_or_alias.trim();
    if q.is_empty() {
        return None;
    }
    DESKTOP_MODELS.iter().find(|m| m.id.eq_ignore_ascii_case(q) || m.aliases.iter().any(|a| a.eq_ignore_ascii_case(q)))
}

/// Find the curated model and pack a resolved `owner/repo:quant` source ref points at.
pub fn find_pack_by_ref(source_ref: &str) -> Option<(&'static DesktopModel, &'static ModelPack)> {
    let (repo, quant) = source_ref.trim().split_once(':')?;
    DESKTOP_MODELS.iter().find_map(|m| {
        m.packs
            .iter()
            .find(|p| p.repo.eq_ignore_ascii_case(repo) && p.quant.eq_ignore_ascii_case(quant))
            .map(|p| (m, p))
    })
}

/// Decimal gigabytes, matching the sizes Hugging Face and the model cards print.
pub fn fmt_gb(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

impl ModelPack {
    /// One line per downloaded file plus a total, e.g.
    /// `  Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf   10.74 GB  weights`. Empty for legacy packs without a file list.
    pub fn download_lines(&self) -> Vec<String> {
        let w = self.files.iter().map(|f| f.name.len()).max().unwrap_or(0);
        let mut out: Vec<String> =
            self.files.iter().map(|f| format!("{:<w$}  {:>9}  {}", f.name, fmt_gb(f.bytes), f.role.label())).collect();
        if !self.files.is_empty() {
            out.push(format!("{:<w$}  {:>9}  total download", "", fmt_gb(self.download_bytes())));
        }
        out
    }

    /// Compact one-line summary: `3.1bpw  2 files  11.6 GB (weights 10.74 GB + drafter 1.88 GB)`.
    pub fn download_summary(&self) -> String {
        if self.files.is_empty() {
            return format!("{}  ~{:.1} GiB", self.name, self.size_gb);
        }
        let parts: Vec<String> = self
            .files
            .iter()
            .map(|f| format!("{} {}", f.role.label().split(' ').next().unwrap_or(""), fmt_gb(f.bytes)))
            .collect();
        format!(
            "{}  {} file{}  {}  ({})",
            self.name,
            self.files.len(),
            if self.files.len() == 1 { "" } else { "s" },
            fmt_gb(self.download_bytes()),
            parts.join(" + ")
        )
    }
}

/// Extract the `<owner>/<repo>` pair from a Hugging Face reference such as
/// `owner/repo`, `owner/repo:Q4_K_M`, `owner/repo@rev:quant`, `hf.co/owner/repo:quant`,
/// or `https://huggingface.co/owner/repo/resolve/main/file.gguf`.
fn extract_hf_repo(source: &str) -> Option<String> {
    let mut s = source.trim();
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://hf.co/",
        "http://hf.co/",
        "huggingface.co/",
        "hf.co/",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    let s = s.split(':').next().unwrap_or(s);
    let s = s.split('@').next().unwrap_or(s);
    let mut parts = s.split('/').filter(|p| !p.is_empty());
    let owner = parts.next()?;
    let repo = parts.next()?;
    Some(format!("{owner}/{repo}"))
}

/// Strict Desktop Mode download guard.
///
/// Accepts either:
/// - A curated catalog ID or alias (optionally with `:pack` / `:quant`, e.g. `qwen4-35b-a3b:Compact`), OR
/// - A Hugging Face repo reference `<owner>/<repo>[@rev][:quant]` whose `<owner>/<repo>`
///   matches (case-insensitively) one of the allowlisted Strata, LocalMaxxer, or Colibri repositories.
///
/// Rejects any non-allowlisted Hugging Face repo with an actionable error.
pub fn validate_desktop_source(source: &str) -> Result<&'static DesktopModel> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        bail!(
            "Desktop Mode requires a model ID or allowlisted Strata/LocalMaxxer/Colibri Hugging Face repo \
             (run `tuerillm desktop models` to list curated models)"
        );
    }

    // 1. Catalog ID / alias (with optional `:pack` suffix, e.g. `qwen4-35b-a3b:Balanced`).
    if !trimmed.contains('/') {
        let base = trimmed.split(':').next().unwrap_or(trimmed).trim();
        if let Some(m) = find_desktop_model(base) {
            return Ok(m);
        }
    }

    // 2. Hugging Face `<owner>/<repo>[@rev][:quant]` allowlist match.
    if let Some(repo) = extract_hf_repo(trimmed) {
        if let Some(m) =
            DESKTOP_MODELS.iter().find(|m| m.allowlisted_repos.iter().any(|r| r.eq_ignore_ascii_case(&repo)))
        {
            return Ok(m);
        }
    }

    let ids: Vec<&str> = DESKTOP_MODELS.iter().map(|m| m.id).collect();
    bail!(
        "Desktop Mode download blocked: {trimmed:?} is not in the curated Strata, LocalMaxxer & Colibri allowlist. \
         Desktop Mode only downloads verified Strata/LocalMaxxer/Colibri models ({}). \
         Run `tuerillm desktop models` to inspect allowed models and fit tiers, or switch to Server Mode \
         (`--mode server` or `TLLM_MODE=server`) to pull arbitrary Hugging Face repositories.",
        ids.join(", ")
    );
}

/// Validate a Desktop Mode source and resolve it to a concrete `<owner>/<repo>:<quant>` HF ref,
/// automatically picking the highest-quality pack that fits `hw` when a short catalog ID or
/// bare allowlisted repo is supplied.
pub fn resolve_desktop_source(id_or_repo: &str, hw: &DesktopHardware) -> Result<String> {
    let model = validate_desktop_source(id_or_repo)?;
    let trimmed = id_or_repo.trim();

    // Case A: Explicit Hugging Face repo ref (`owner/repo...`).
    if trimmed.contains('/') {
        // Normalize URL prefixes while preserving `@rev`, `:quant`, or explicit file path.
        let mut normalized = trimmed;
        for prefix in [
            "https://huggingface.co/",
            "http://huggingface.co/",
            "https://hf.co/",
            "http://hf.co/",
            "huggingface.co/",
            "hf.co/",
        ] {
            if let Some(rest) = normalized.strip_prefix(prefix) {
                normalized = rest;
                break;
            }
        }
        // If the caller already specified `:quant` or an explicit file path (3+ segments), keep it.
        let has_quant = normalized.contains(':');
        let has_file = normalized.split('@').next().unwrap_or(normalized).split('/').count() >= 3;
        if has_quant || has_file {
            return Ok(normalized.to_string());
        }
        // Bare `owner/repo[@rev]`: pick the best-fitting pack from that exact repo.
        let repo = extract_hf_repo(normalized).unwrap_or_else(|| normalized.to_string());
        let matching: Vec<ModelPack> =
            model.packs.iter().copied().filter(|p| p.repo.eq_ignore_ascii_case(&repo)).collect();
        if let Some(pack) = pick_best_pack(hw, model, &matching) {
            return Ok(format!("{normalized}:{}", pack.quant));
        }
        return Ok(normalized.to_string());
    }

    // Case B: Catalog ID or alias, optionally with `:pack` / `:quant`.
    if let Some((_base, req_pack)) = trimmed.split_once(':') {
        let req_pack = req_pack.trim();
        if !req_pack.is_empty() {
            let as_bpw = req_pack.parse::<f32>().is_ok().then(|| format!("{req_pack}bpw"));
            if let Some(pack) = model.packs.iter().find(|p| {
                p.name.eq_ignore_ascii_case(req_pack)
                    || p.quant.eq_ignore_ascii_case(req_pack)
                    || as_bpw.as_deref().is_some_and(|b| p.name.eq_ignore_ascii_case(b))
            }) {
                return Ok(pack.source_ref());
            }
            let avail: Vec<&str> = model.packs.iter().map(|p| p.name).collect();
            bail!(
                "unknown pack/quant {req_pack:?} for desktop model {:?}; available packs: {}",
                model.id,
                avail.join(", ")
            );
        }
    }

    let fit = assess_fit(hw, model);
    if let Some(pack) = fit.best_pack {
        return Ok(pack.source_ref());
    }
    let fallback = model.packs.first().expect("every desktop model has at least one pack");
    Ok(fallback.source_ref())
}

// ---------------------------------------------------------------------------
// Cross-platform Hardware, RAM, GPU/iGPU & Free Storage Detector
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuVendor {
    Nvidia,
    Apple,
    Amd,
    Intel,
    Other,
}

impl fmt::Display for GpuVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvidia => f.write_str("NVIDIA"),
            Self::Apple => f.write_str("Apple"),
            Self::Amd => f.write_str("AMD"),
            Self::Intel => f.write_str("Intel"),
            Self::Other => f.write_str("Other"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComputeBackend {
    Cuda,
    Metal,
    Vulkan,
    Dx12,
    Cpu,
}

impl fmt::Display for ComputeBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda => f.write_str("CUDA"),
            Self::Metal => f.write_str("Metal"),
            Self::Vulkan => f.write_str("Vulkan"),
            Self::Dx12 => f.write_str("DX12"),
            Self::Cpu => f.write_str("CPU"),
        }
    }
}

/// One detected GPU or integrated graphics accelerator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesktopGpu {
    pub name: String,
    pub vendor: GpuVendor,
    pub backend: ComputeBackend,
    pub vram_bytes: u64,
    pub unified_memory: bool,
    pub integrated: bool,
    pub est_bw_gbs: f64,
}

impl From<&GpuInfo> for DesktopGpu {
    fn from(g: &GpuInfo) -> Self {
        Self {
            name: g.name.clone(),
            vendor: GpuVendor::Nvidia,
            backend: ComputeBackend::Cuda,
            vram_bytes: g.total_bytes,
            unified_memory: false,
            integrated: false,
            est_bw_gbs: g.mem_bw_gbs,
        }
    }
}

/// Snapshot of local machine capabilities for Desktop Mode fit planning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopHardware {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub total_ram_bytes: u64,
    pub avail_ram_bytes: u64,
    pub storage_free_bytes: u64,
    pub storage_total_bytes: u64,
    pub cache_dir: PathBuf,
    pub gpus: Vec<DesktopGpu>,
}

impl DesktopHardware {
    /// Detect local OS, CPU cores, system RAM, free storage at `cache_dir`, and GPUs/iGPUs,
    /// merging and deduplicating any caller-supplied `extra_gpus` (e.g. from `tllm-cuda` / `tllm-wgpu`).
    pub fn detect(cache_dir: &Path, extra_gpus: Vec<DesktopGpu>) -> Self {
        let os = normalize_os(std::env::consts::OS).to_string();
        let arch = std::env::consts::ARCH.to_string();
        let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let (total_ram_bytes, avail_ram_bytes) = detect_ram_bytes();
        let (storage_free_bytes, storage_total_bytes) = detect_storage_bytes(cache_dir);

        let mut gpus = Vec::new();
        for g in extra_gpus {
            push_dedup_gpu(&mut gpus, g);
        }
        for g in probe_os_gpus(total_ram_bytes) {
            push_dedup_gpu(&mut gpus, g);
        }

        Self {
            os,
            arch,
            cpu_cores,
            total_ram_bytes,
            avail_ram_bytes,
            storage_free_bytes,
            storage_total_bytes,
            cache_dir: cache_dir.to_path_buf(),
            gpus,
        }
    }

    /// Best primary GPU (prefers CUDA/Metal discrete or largest-VRAM accelerator).
    pub fn primary_gpu(&self) -> Option<&DesktopGpu> {
        self.gpus.iter().max_by_key(|g| {
            let backend_rank: u64 = match g.backend {
                ComputeBackend::Cuda => 4,
                ComputeBackend::Metal => 3,
                ComputeBackend::Vulkan => 2,
                ComputeBackend::Dx12 => 2,
                ComputeBackend::Cpu => 0,
            };
            let discrete_bonus: u64 = if !g.integrated || g.unified_memory { 1 } else { 0 };
            (backend_rank, discrete_bonus, g.vram_bytes)
        })
    }

    /// True if the primary accelerator uses unified system/GPU memory (e.g. Apple Silicon).
    pub fn has_unified_memory(&self) -> bool {
        !self.gpus.is_empty() && self.gpus.iter().all(|g| g.unified_memory)
    }

    /// Total GPU VRAM across detected GPUs (for unified-memory systems, capped at `total_ram_bytes`
    /// so memory is never double-counted).
    pub fn total_vram_bytes(&self) -> u64 {
        if self.has_unified_memory() {
            self.gpus.iter().map(|g| g.vram_bytes).max().unwrap_or(0).min(self.total_ram_bytes.max(1))
        } else {
            self.gpus.iter().filter(|g| !g.unified_memory).map(|g| g.vram_bytes).sum()
        }
    }

    pub fn total_vram_gb(&self) -> f64 {
        self.total_vram_bytes() as f64 / GIB
    }

    pub fn total_ram_gb(&self) -> f64 {
        self.total_ram_bytes as f64 / GIB
    }

    pub fn avail_ram_gb(&self) -> f64 {
        let avail = if self.avail_ram_bytes > 0 { self.avail_ram_bytes } else { (self.total_ram_bytes * 3) / 4 };
        avail as f64 / GIB
    }

    pub fn free_storage_gb(&self) -> f64 {
        self.storage_free_bytes as f64 / GIB
    }

    /// Best memory bandwidth estimate (GB/s) across detected accelerators.
    pub fn best_bandwidth_gbs(&self) -> f64 {
        self.primary_gpu().map(|g| g.est_bw_gbs).filter(|&bw| bw > 0.0).unwrap_or(50.0)
    }
}

fn normalize_os(os: &str) -> &'static str {
    match os {
        "linux" => "linux",
        "macos" => "macos",
        "windows" => "windows",
        _ => "other",
    }
}

fn push_dedup_gpu(list: &mut Vec<DesktopGpu>, cand: DesktopGpu) {
    let norm = |s: &str| s.trim().to_ascii_lowercase();
    let cand_name = norm(&cand.name);
    let dup = list.iter().any(|existing| {
        let ex_name = norm(&existing.name);
        if ex_name == cand_name && existing.vendor == cand.vendor {
            return true;
        }
        // Avoid duplicating an NVIDIA card already passed via `tllm-cuda` when `/sys/class/drm`
        // reports a generic vendor/device string.
        if existing.vendor == GpuVendor::Nvidia
            && cand.vendor == GpuVendor::Nvidia
            && (ex_name.contains(&cand_name)
                || cand_name.contains(&ex_name)
                || (existing.vram_bytes > 0 && existing.vram_bytes.abs_diff(cand.vram_bytes) < 512 * 1024 * 1024))
        {
            return true;
        }
        false
    });
    if !dup {
        list.push(cand);
    }
}

/// Estimated Apple Silicon unified memory bandwidth (GB/s) for M1 through M5 (Base / Pro / Max / Ultra).
pub fn apple_silicon_bandwidth_gbs(brand: &str) -> f64 {
    let b = brand.to_ascii_lowercase();
    if b.contains("m5") {
        if b.contains("ultra") {
            return 1100.0;
        }
        if b.contains("max") {
            return 600.0;
        }
        if b.contains("pro") {
            return 300.0;
        }
        return 153.0;
    }
    if b.contains("m4") {
        if b.contains("ultra") {
            return 1000.0;
        }
        if b.contains("max") {
            return 546.0;
        }
        if b.contains("pro") {
            return 273.0;
        }
        return 120.0;
    }
    if b.contains("m3") {
        if b.contains("ultra") {
            return 819.0;
        }
        if b.contains("max") {
            return 400.0;
        }
        if b.contains("pro") {
            return 150.0;
        }
        return 100.0;
    }
    if b.contains("m2") {
        if b.contains("ultra") {
            return 800.0;
        }
        if b.contains("max") {
            return 400.0;
        }
        if b.contains("pro") {
            return 200.0;
        }
        return 100.0;
    }
    if b.contains("m1") {
        if b.contains("ultra") {
            return 800.0;
        }
        if b.contains("max") {
            return 400.0;
        }
        if b.contains("pro") {
            return 200.0;
        }
        return 68.0;
    }
    100.0
}

fn estimate_nvidia_bw(name: &str) -> f64 {
    let n = name.to_ascii_lowercase();
    for (needle, bw) in [
        ("5090", 1792.0),
        ("5080", 960.0),
        ("5070 ti", 896.0),
        ("5070", 672.0),
        ("4090", 1008.0),
        ("4080", 717.0),
        ("4070 ti", 504.0),
        ("4070", 504.0),
        ("4060 ti", 288.0),
        ("4060", 272.0),
        ("3090", 936.0),
        ("3080", 760.0),
        ("3070", 448.0),
        ("3060 ti", 448.0),
        ("3060", 360.0),
        ("2080 ti", 616.0),
        ("2060", 336.0),
        ("l40", 864.0),
        ("l4", 300.0),
        ("t4", 320.0),
        ("a100", 1555.0),
        ("h100", 3350.0),
        ("a6000", 768.0),
    ] {
        if n.contains(needle) {
            return bw;
        }
    }
    360.0
}

fn estimate_amd_bw(name: &str, integrated: bool) -> f64 {
    if integrated {
        return 100.0;
    }
    let n = name.to_ascii_lowercase();
    for (needle, bw) in [
        ("7900 xtx", 960.0),
        ("7900 xt", 800.0),
        ("7900 gre", 576.0),
        ("7800 xt", 624.0),
        ("7700 xt", 432.0),
        ("9070 xt", 640.0),
        ("9070", 640.0),
        ("6950", 576.0),
        ("6900", 512.0),
        ("6800", 512.0),
        ("mi300", 5300.0),
        ("strix halo", 256.0),
        ("8060s", 256.0),
    ] {
        if n.contains(needle) {
            return bw;
        }
    }
    320.0
}

fn estimate_intel_bw(name: &str, integrated: bool) -> f64 {
    if integrated {
        return 85.0;
    }
    let n = name.to_ascii_lowercase();
    if n.contains("a770") || n.contains("b580") {
        return 456.0;
    }
    if n.contains("a750") || n.contains("b570") {
        return 380.0;
    }
    256.0
}

/// `(total, available)` RAM in bytes, cheap enough to sample every second (the TUI monitor).
pub fn detect_ram_bytes() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let (total, avail) = parse_proc_meminfo(&text);
            if total > 0 {
                return (total, if avail > 0 { avail } else { (total * 3) / 4 });
            }
        }
        (0, 0)
    }
    #[cfg(target_os = "macos")]
    {
        let total = run_stdout("sysctl", &["-n", "hw.memsize"]).and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0);
        let avail = run_stdout("vm_stat", &[])
            .and_then(|s| parse_macos_vm_stat(&s))
            .filter(|&a| a > 0 && (total == 0 || a <= total))
            .unwrap_or((total * 3) / 4);
        (total, avail)
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(out) = run_stdout(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "$o = Get-CimInstance Win32_OperatingSystem; Write-Output \"$($o.TotalVisibleMemorySize) $($o.FreePhysicalMemory)\"",
            ],
        ) {
            let mut it = out.split_whitespace();
            if let (Some(t), Some(a)) = (it.next().and_then(|x| x.parse::<u64>().ok()), it.next().and_then(|x| x.parse::<u64>().ok())) {
                return (t.saturating_mul(1024), a.saturating_mul(1024));
            }
        }
        (0, 0)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        (0, 0)
    }
}

/// Parse `/proc/meminfo` for `(MemTotal, MemAvailable)` in bytes.
pub(crate) fn parse_proc_meminfo(text: &str) -> (u64, u64) {
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    let mut free_kb = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            free_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        }
    }
    let avail = if avail_kb > 0 { avail_kb } else { free_kb };
    (total_kb.saturating_mul(1024), avail.saturating_mul(1024))
}

#[cfg(any(target_os = "macos", test))]
fn parse_macos_vm_stat(text: &str) -> Option<u64> {
    let page_size = text
        .lines()
        .next()
        .and_then(|l| l.split("page size of ").nth(1))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(16384);
    let mut pages = 0u64;
    for line in text.lines() {
        for key in ["Pages free:", "Pages inactive:", "Pages speculative:"] {
            if let Some(rest) = line.strip_prefix(key) {
                if let Ok(n) = rest.trim().trim_end_matches('.').parse::<u64>() {
                    pages = pages.saturating_add(n);
                }
            }
        }
    }
    (pages > 0).then(|| pages.saturating_mul(page_size))
}

fn nearest_existing_dir(path: &Path) -> PathBuf {
    let mut cur = path.to_path_buf();
    loop {
        if cur.exists() {
            return cur;
        }
        if !cur.pop() {
            return PathBuf::from(".");
        }
    }
}

fn detect_storage_bytes(cache_dir: &Path) -> (u64, u64) {
    let probe = nearest_existing_dir(cache_dir);
    #[cfg(unix)]
    {
        if let Some(out) = run_stdout("df", &["-Pk", &probe.to_string_lossy()]) {
            if let Some(pair) = parse_df_pk(&out) {
                return pair;
            }
        }
        (0, 0)
    }
    #[cfg(windows)]
    {
        let drive = probe.to_string_lossy();
        let letter = drive.chars().next().filter(|c| c.is_ascii_alphabetic()).unwrap_or('C');
        if let Some(out) = run_stdout(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                &format!("$d = Get-PSDrive -Name {letter}; Write-Output \"$($d.Free) $($d.Free + $d.Used)\""),
            ],
        ) {
            let mut it = out.split_whitespace();
            if let (Some(free), Some(total)) =
                (it.next().and_then(|x| x.parse::<u64>().ok()), it.next().and_then(|x| x.parse::<u64>().ok()))
            {
                return (free, total);
            }
        }
        (0, 0)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = probe;
        (0, 0)
    }
}

/// Parse POSIX `df -Pk <path>` output into `(free_bytes, total_bytes)`.
pub(crate) fn parse_df_pk(out: &str) -> Option<(u64, u64)> {
    // Skip header line; the data line has: Filesystem 1024-blocks Used Available Capacity Mounted-on
    // (Filesystem may contain spaces in rare cases, so parse numeric fields from the right before Capacity%).
    let line = out.lines().skip(1).find(|l| !l.trim().is_empty())?;
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let pct_idx = tokens.iter().rposition(|t| t.ends_with('%'))?;
    if pct_idx < 3 {
        return None;
    }
    let avail_kb: u64 = tokens[pct_idx - 1].parse().ok()?;
    let total_kb: u64 = tokens[pct_idx - 3].parse().ok()?;
    Some((avail_kb.saturating_mul(1024), total_kb.saturating_mul(1024)))
}

fn run_stdout(program: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

fn probe_nvidia_smi() -> Vec<DesktopGpu> {
    let Some(out) = run_stdout("nvidia-smi", &["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    else {
        return vec![];
    };
    let mut gpus = Vec::new();
    for line in out.lines() {
        let Some((name, mib_str)) = line.rsplit_once(',') else { continue };
        let name = name.trim();
        let Ok(mib) = mib_str.trim().parse::<u64>() else { continue };
        if name.is_empty() || mib == 0 {
            continue;
        }
        gpus.push(DesktopGpu {
            name: name.to_string(),
            vendor: GpuVendor::Nvidia,
            backend: ComputeBackend::Cuda,
            vram_bytes: mib.saturating_mul(1024 * 1024),
            unified_memory: false,
            integrated: false,
            est_bw_gbs: estimate_nvidia_bw(name),
        });
    }
    gpus
}

fn probe_os_gpus(total_ram_bytes: u64) -> Vec<DesktopGpu> {
    let mut gpus = Vec::new();

    #[cfg(target_os = "linux")]
    {
        for g in probe_nvidia_smi() {
            push_dedup_gpu(&mut gpus, g);
        }
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for ent in entries.flatten() {
                let fname = ent.file_name();
                let fname_s = fname.to_string_lossy();
                if !fname_s.starts_with("card") || fname_s.contains('-') {
                    continue;
                }
                let dev = ent.path().join("device");
                let Ok(vendor_raw) = std::fs::read_to_string(dev.join("vendor")) else { continue };
                let vendor = match vendor_raw.trim().to_ascii_lowercase().as_str() {
                    "0x10de" => GpuVendor::Nvidia,
                    "0x1002" => GpuVendor::Amd,
                    "0x8086" => GpuVendor::Intel,
                    _ => continue,
                };
                if vendor == GpuVendor::Nvidia && gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia) {
                    continue;
                }
                let vram = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                let prod_name = std::fs::read_to_string(dev.join("product_name"))
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| {
                        let dev_id = std::fs::read_to_string(dev.join("device"))
                            .ok()
                            .map(|s| s.trim().to_string())
                            .unwrap_or_default();
                        format!("{vendor} GPU ({dev_id})")
                    });
                let (vram_bytes, integrated, unified) = if vram >= 512 * 1024 * 1024 {
                    (vram, vram <= 2 * 1024 * 1024 * 1024 && vendor != GpuVendor::Nvidia, false)
                } else if vendor == GpuVendor::Intel || vendor == GpuVendor::Amd {
                    // Integrated GPU sharing system RAM.
                    (total_ram_bytes / 2, true, true)
                } else {
                    (0, false, false)
                };
                let (backend, bw) = match vendor {
                    GpuVendor::Nvidia => (ComputeBackend::Cuda, estimate_nvidia_bw(&prod_name)),
                    GpuVendor::Amd => (ComputeBackend::Vulkan, estimate_amd_bw(&prod_name, integrated)),
                    GpuVendor::Intel => (ComputeBackend::Vulkan, estimate_intel_bw(&prod_name, integrated)),
                    _ => (ComputeBackend::Vulkan, 100.0),
                };
                push_dedup_gpu(
                    &mut gpus,
                    DesktopGpu {
                        name: prod_name,
                        vendor,
                        backend,
                        vram_bytes,
                        unified_memory: unified,
                        integrated,
                        est_bw_gbs: bw,
                    },
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Some(brand) = run_stdout("sysctl", &["-n", "machdep.cpu.brand_string"]) {
            let brand = brand.trim();
            if brand.to_ascii_lowercase().contains("apple") {
                gpus.push(DesktopGpu {
                    name: format!("{brand} GPU"),
                    vendor: GpuVendor::Apple,
                    backend: ComputeBackend::Metal,
                    vram_bytes: total_ram_bytes,
                    unified_memory: true,
                    integrated: true,
                    est_bw_gbs: apple_silicon_bandwidth_gbs(brand),
                });
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        for g in probe_nvidia_smi() {
            push_dedup_gpu(&mut gpus, g);
        }
        if let Some(out) = run_stdout(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }",
            ],
        ) {
            for line in out.lines() {
                let Some((name, ram_s)) = line.split_once('|') else { continue };
                let name = name.trim();
                if name.is_empty() {
                    continue;
                }
                let raw_ram = ram_s.trim().parse::<u64>().unwrap_or(0);
                let lower = name.to_ascii_lowercase();
                let vendor = if lower.contains("nvidia") {
                    GpuVendor::Nvidia
                } else if lower.contains("amd") || lower.contains("radeon") {
                    GpuVendor::Amd
                } else if lower.contains("intel") {
                    GpuVendor::Intel
                } else {
                    GpuVendor::Other
                };
                if vendor == GpuVendor::Nvidia && gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia) {
                    continue;
                }
                let integrated = (vendor == GpuVendor::Intel && !lower.contains("arc"))
                    || (vendor == GpuVendor::Amd && (lower.contains("graphics") || raw_ram < 2 * 1024 * 1024 * 1024));
                let vram_bytes =
                    if integrated && raw_ram < 2 * 1024 * 1024 * 1024 { total_ram_bytes / 2 } else { raw_ram };
                let (backend, bw) = match vendor {
                    GpuVendor::Nvidia => (ComputeBackend::Cuda, estimate_nvidia_bw(name)),
                    GpuVendor::Amd => (ComputeBackend::Dx12, estimate_amd_bw(name, integrated)),
                    GpuVendor::Intel => (ComputeBackend::Dx12, estimate_intel_bw(name, integrated)),
                    _ => (ComputeBackend::Dx12, 100.0),
                };
                push_dedup_gpu(
                    &mut gpus,
                    DesktopGpu {
                        name: name.to_string(),
                        vendor,
                        backend,
                        vram_bytes,
                        unified_memory: integrated,
                        integrated,
                        est_bw_gbs: bw,
                    },
                );
            }
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = total_ram_bytes;
    }

    gpus
}

// ---------------------------------------------------------------------------
// Model Fit & Tiering Classifier
// ---------------------------------------------------------------------------

/// Hardware execution tier for a curated Desktop Mode model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitTier {
    /// Fits wholly in GPU VRAM / Apple Silicon unified memory (leaving OS + KV headroom).
    OptimalVram,
    /// Hot layers/experts in VRAM + overflow experts in System RAM (Strata tiered approach).
    TieredRamVram,
    /// Fits with VRAM + RAM + NVMe/SSD mmap streaming (Colibri / LocalMaxxer Turbo / Strata low-RAM mode).
    SsdStreaming,
    /// Hardware could run the model, but there is not enough free disk space at `cache_dir`.
    InsufficientStorage,
    /// Below minimum VRAM/RAM or unsupported OS for this model.
    Incompatible,
}

impl FitTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OptimalVram => "optimal_vram",
            Self::TieredRamVram => "tiered_ram_vram",
            Self::SsdStreaming => "ssd_streaming",
            Self::InsufficientStorage => "insufficient_storage",
            Self::Incompatible => "incompatible",
        }
    }

    pub fn is_runnable(self) -> bool {
        matches!(self, Self::OptimalVram | Self::TieredRamVram | Self::SsdStreaming)
    }
}

impl fmt::Display for FitTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Complete fit and performance estimate for one [`DesktopModel`] on a [`DesktopHardware`].
#[derive(Debug, Clone, Serialize)]
pub struct FitAssessment {
    pub model_id: &'static str,
    pub model_label: &'static str,
    pub tier: FitTier,
    pub best_pack: Option<ModelPack>,
    pub download_gb: f32,
    pub needed_ram_vram_gb: f32,
    pub free_storage_gb: f32,
    pub recommended_offload: &'static str,
    pub est_tps: f32,
    pub reason: String,
}

fn classify_pack(hw: &DesktopHardware, model: &DesktopModel, pack: &ModelPack) -> (FitTier, f32, String) {
    let unified = hw.has_unified_memory();
    let vram_gb = hw.total_vram_gb();
    let total_ram_gb = hw.total_ram_gb();
    let avail_ram_gb = hw.avail_ram_gb();
    let free_storage_gb = hw.free_storage_gb();
    let size_gb = pack.vram_weights_gb();
    let download_gb = pack.download_gb();

    if hw.os == "macos" && !model.macos_supported {
        return (
            FitTier::Incompatible,
            (size_gb + TIERED_OS_MARGIN_GB) as f32,
            format!(
                "{} is not supported on macOS unified memory (requires discrete >= {} GiB GPU + {} GiB RAM)",
                model.label, pack.min_vram_gb, pack.min_ram_gb
            ),
        );
    }

    let gpu_mem_for_min = if unified { total_ram_gb } else { vram_gb };
    if gpu_mem_for_min < pack.min_vram_gb as f64 * MIN_SPEC_SLACK {
        return (
            FitTier::Incompatible,
            (pack.min_vram_gb as f64 + pack.min_ram_gb as f64) as f32,
            format!("requires at least {} GiB GPU VRAM (detected {:.1} GiB)", pack.min_vram_gb, gpu_mem_for_min),
        );
    }

    if total_ram_gb < pack.min_ram_gb as f64 * MIN_SPEC_SLACK {
        return (
            FitTier::Incompatible,
            pack.min_ram_gb as f32,
            format!("requires at least {} GiB system RAM (detected {:.1} GiB)", pack.min_ram_gb, total_ram_gb),
        );
    }

    if free_storage_gb < download_gb + STORAGE_MARGIN_GB {
        return (
            FitTier::InsufficientStorage,
            (size_gb + DISCRETE_VRAM_HEADROOM_GB) as f32,
            format!(
                "needs {:.1} GiB free disk space ({:.1} GiB pack + {:.0} GiB margin), only {:.1} GiB free at {}",
                download_gb + STORAGE_MARGIN_GB,
                download_gb,
                STORAGE_MARGIN_GB,
                free_storage_gb,
                hw.cache_dir.display()
            ),
        );
    }

    // 1. OptimalVram: fits wholly inside GPU VRAM or Apple Silicon unified memory.
    let optimal_fit = if unified {
        total_ram_gb >= size_gb + pack.ram_extra_gb as f64 + UNIFIED_OS_HEADROOM_GB
    } else {
        vram_gb >= size_gb + DISCRETE_VRAM_HEADROOM_GB
    };
    if optimal_fit {
        let needed = if unified { size_gb + UNIFIED_OS_HEADROOM_GB } else { size_gb + DISCRETE_VRAM_HEADROOM_GB };
        let reason = if unified {
            format!(
                "fits wholly in {:.1} GiB unified memory ({} {:.1} GiB + {:.0} GiB OS/KV headroom)",
                total_ram_gb, pack.name, size_gb, UNIFIED_OS_HEADROOM_GB
            )
        } else {
            format!(
                "fits wholly in {:.1} GiB GPU VRAM ({} {:.1} GiB + {:.1} GiB KV headroom)",
                vram_gb, pack.name, size_gb, DISCRETE_VRAM_HEADROOM_GB
            )
        };
        return (FitTier::OptimalVram, needed as f32, reason);
    }

    // 2. TieredRamVram: hot layers/experts in VRAM + overflow experts in System RAM.
    let ram_side_gb = pack.ram_extra_gb as f64;
    let tiered_pool_gb = if unified { avail_ram_gb } else { vram_gb + avail_ram_gb } - ram_side_gb;
    if tiered_pool_gb >= size_gb + TIERED_OS_MARGIN_GB {
        let needed = size_gb + TIERED_OS_MARGIN_GB;
        return (
            FitTier::TieredRamVram,
            needed as f32,
            format!(
                "Strata tiered VRAM ({:.1} GiB) + available RAM ({:.1} GiB) holds {} ({:.1} GiB) with {:.0} GiB OS margin",
                vram_gb, avail_ram_gb, pack.name, size_gb, TIERED_OS_MARGIN_GB
            ),
        );
    }

    // 3. SsdStreaming: Colibri / LocalMaxxer Turbo / Strata low-RAM NVMe/SSD expert streaming.
    let overflow_gb = (size_gb - (vram_gb + avail_ram_gb).min(size_gb)).max(0.0);
    let ram_budget_gb = (avail_ram_gb - TIERED_OS_MARGIN_GB).max(0.0);
    (
        FitTier::SsdStreaming,
        (size_gb + TIERED_OS_MARGIN_GB) as f32,
        format!(
            "runs via Colibri-style SSD/NVMe mmap streaming + {:.1} GiB GPU hot cache ({} {:.1} GiB, {:.1} GiB free disk; keep dense layers in {:.1} GiB RAM & stream ~{:.1} GiB cold experts from NVMe)",
            vram_gb, pack.name, size_gb, free_storage_gb, ram_budget_gb, overflow_gb
        ),
    )
}

/// Fit tier of one specific pack on `hw` (public wrapper for listings).
pub fn classify_pack_for(hw: &DesktopHardware, model: &DesktopModel, pack: &ModelPack) -> (FitTier, f32, String) {
    classify_pack(hw, model, pack)
}

fn pick_best_pack(hw: &DesktopHardware, model: &DesktopModel, packs: &[ModelPack]) -> Option<ModelPack> {
    let mut best: Option<(FitTier, ModelPack)> = None;
    for &pack in packs {
        let (tier, _, _) = classify_pack(hw, model, &pack);
        let replace = match best {
            None => true,
            Some((bt, bp)) => {
                if tier != bt {
                    tier < bt
                } else if tier.is_runnable() {
                    pack.quality > bp.quality
                } else {
                    // For non-runnable tiers, report the smallest pack so the gap shown to the user is minimal.
                    pack.size_gb < bp.size_gb
                }
            }
        };
        if replace {
            best = Some((tier, pack));
        }
    }
    best.map(|(_, p)| p)
}

fn estimate_tps(hw: &DesktopHardware, model: &DesktopModel, tier: FitTier) -> f32 {
    if !tier.is_runnable() {
        return 0.0;
    }
    let bw = hw.best_bandwidth_gbs();
    let bw_scale = (bw / 360.0).clamp(0.35, 3.0) as f32;
    let tier_factor = match tier {
        FitTier::OptimalVram => 1.0,
        FitTier::TieredRamVram => 0.45,
        FitTier::SsdStreaming => 0.18,
        FitTier::InsufficientStorage | FitTier::Incompatible => 0.0,
    };
    let spec_bonus = if model.has_speculative && tier == FitTier::OptimalVram { 1.35 } else { 1.0 };
    ((model.base_tps * bw_scale * tier_factor * spec_bonus) * 10.0).round() / 10.0
}

/// Assess how well `model` fits `hw`, choosing the best-fitting pack/quant automatically.
pub fn assess_fit(hw: &DesktopHardware, model: &DesktopModel) -> FitAssessment {
    let chosen = pick_best_pack(hw, model, model.packs).unwrap_or(model.packs[0]);
    let (tier, needed_ram_vram_gb, reason) = classify_pack(hw, model, &chosen);
    let recommended_offload = match tier {
        FitTier::OptimalVram => "off",
        FitTier::TieredRamVram => "auto",
        FitTier::SsdStreaming => "on",
        FitTier::InsufficientStorage | FitTier::Incompatible => "none",
    };
    let est_tps = estimate_tps(hw, model, tier);
    FitAssessment {
        model_id: model.id,
        model_label: model.label,
        tier,
        best_pack: Some(chosen),
        download_gb: chosen.download_gb() as f32,
        needed_ram_vram_gb,
        free_storage_gb: hw.free_storage_gb() as f32,
        recommended_offload,
        est_tps,
        reason,
    }
}

/// Assess every curated Desktop Mode model and return recommendations sorted best-first
/// (by [`FitTier`], then highest estimated decode tok/s).
pub fn recommend_models(hw: &DesktopHardware) -> Vec<FitAssessment> {
    let mut out: Vec<FitAssessment> = DESKTOP_MODELS.iter().map(|m| assess_fit(hw, m)).collect();
    out.sort_by(|a, b| {
        a.tier
            .cmp(&b.tier)
            .then_with(|| b.est_tps.partial_cmp(&a.est_tps).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.model_id.cmp(b.model_id))
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gib(n: u64) -> u64 {
        n * 1024 * 1024 * 1024
    }

    fn hw_8gb_gpu_16gb_ram() -> DesktopHardware {
        DesktopHardware {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_cores: 8,
            total_ram_bytes: gib(16),
            avail_ram_bytes: gib(13),
            storage_free_bytes: gib(200),
            storage_total_bytes: gib(500),
            cache_dir: PathBuf::from("/tmp/tuerillm-test"),
            gpus: vec![DesktopGpu {
                name: "NVIDIA GeForce RTX 4060".into(),
                vendor: GpuVendor::Nvidia,
                backend: ComputeBackend::Cuda,
                vram_bytes: gib(8),
                unified_memory: false,
                integrated: false,
                est_bw_gbs: 272.0,
            }],
        }
    }

    fn hw_24gb_gpu_64gb_ram() -> DesktopHardware {
        DesktopHardware {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_cores: 16,
            total_ram_bytes: gib(64),
            avail_ram_bytes: gib(56),
            storage_free_bytes: gib(500),
            storage_total_bytes: gib(1000),
            cache_dir: PathBuf::from("/tmp/tuerillm-test"),
            gpus: vec![DesktopGpu {
                name: "NVIDIA GeForce RTX 4090".into(),
                vendor: GpuVendor::Nvidia,
                backend: ComputeBackend::Cuda,
                vram_bytes: gib(24),
                unified_memory: false,
                integrated: false,
                est_bw_gbs: 1008.0,
            }],
        }
    }

    fn hw_m4_mac_16gb() -> DesktopHardware {
        DesktopHardware {
            os: "macos".into(),
            arch: "aarch64".into(),
            cpu_cores: 10,
            total_ram_bytes: gib(16),
            avail_ram_bytes: gib(12),
            storage_free_bytes: gib(200),
            storage_total_bytes: gib(512),
            cache_dir: PathBuf::from("/tmp/tuerillm-test"),
            gpus: vec![DesktopGpu {
                name: "Apple M4 GPU".into(),
                vendor: GpuVendor::Apple,
                backend: ComputeBackend::Metal,
                vram_bytes: gib(16),
                unified_memory: true,
                integrated: true,
                est_bw_gbs: apple_silicon_bandwidth_gbs("Apple M4"),
            }],
        }
    }

    #[test]
    fn allowlist_accepts_all_curated_ids_and_repos_and_rejects_arbitrary_hf() {
        // Every model's ID and allowlisted repos must pass.
        for m in DESKTOP_MODELS {
            assert_eq!(validate_desktop_source(m.id).unwrap().id, m.id);
            for &repo in m.allowlisted_repos {
                assert_eq!(validate_desktop_source(repo).unwrap().id, m.id);
                assert_eq!(validate_desktop_source(&format!("{repo}:Q4_K_M")).unwrap().id, m.id);
                assert_eq!(
                    validate_desktop_source(&format!("https://huggingface.co/{repo}@main:IQ3_S")).unwrap().id,
                    m.id
                );
            }
        }
        // Case-insensitive match & short aliases.
        assert_eq!(validate_desktop_source("ista-daslab/qwen4-35b-a3b-gsq-rco-gguf:Q3_K").unwrap().id, "qwen4-35b-a3b");
        assert_eq!(validate_desktop_source("glimmer-30b").unwrap().id, "muse-glimmer-1.5-30b");
        assert_eq!(validate_desktop_source("deepseek-v4.1-flash").unwrap().id, "deepseek-v4.1-flash");

        // Arbitrary non-allowlisted HF repos MUST be rejected with actionable message.
        for bad in [
            "meta-llama/Llama-3.3-70B-Instruct",
            "unsloth/Qwen3-8B-GGUF:Q4_K_M",
            "someuser/random-model-GGUF",
            "gpt-4o",
            "",
        ] {
            let err = validate_desktop_source(bad).unwrap_err().to_string();
            assert!(
                err.contains("Desktop Mode") && (err.contains("--mode server") || err.contains("desktop models")),
                "unexpected error for {bad:?}: {err}"
            );
        }
    }

    #[test]
    fn resolve_desktop_source_picks_best_pack_for_hardware() {
        let hw8 = hw_8gb_gpu_16gb_ram();
        let hw24 = hw_24gb_gpu_64gb_ram();

        // Short ID resolves to a concrete `owner/repo:quant` suited to the machine.
        let r8 = resolve_desktop_source("qwen4-35b-a3b", &hw8).unwrap();
        assert!(
            r8.starts_with("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:") || r8.starts_with("unsloth/Qwen4-35B-A3B-GGUF:")
        );
        let r24 = resolve_desktop_source("qwen4-35b-a3b", &hw24).unwrap();
        assert_eq!(r24, "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:Q4_K_S");

        // Explicit pack selector on catalog ID works.
        assert_eq!(
            resolve_desktop_source("qwen4-35b-a3b:IQ3_S", &hw24).unwrap(),
            "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_S"
        );
        // Explicit HF repo with quant is preserved.
        assert_eq!(
            resolve_desktop_source("ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_S", &hw8).unwrap(),
            "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_S"
        );
        // Bare allowlisted repo picks a quant from that repo.
        let bare = resolve_desktop_source("unsloth/Inkling-2-Mini-GGUF", &hw24).unwrap();
        assert_eq!(bare, "unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL");
    }

    #[test]
    fn fit_scoring_8gb_gpu_16gb_ram() {
        let hw = hw_8gb_gpu_16gb_ram();
        let lfm = assess_fit(&hw, find_desktop_model("lfm2.5-8b-a1b").unwrap());
        assert_eq!(lfm.tier, FitTier::OptimalVram);
        assert_eq!(lfm.recommended_offload, "off");
        assert!(lfm.est_tps > 50.0);

        let qwen4 = assess_fit(&hw, find_desktop_model("qwen4-35b-a3b").unwrap());
        assert_eq!(qwen4.tier, FitTier::TieredRamVram);
        assert_eq!(qwen4.recommended_offload, "auto");

        let nano = assess_fit(&hw, find_desktop_model("nemochonk-nano-95b").unwrap());
        assert_eq!(nano.tier, FitTier::SsdStreaming);
        assert_eq!(nano.recommended_offload, "on");

        // DeepSeek-V4.1 requires >= 32 GiB RAM -> Incompatible on 16 GiB RAM.
        let ds = assess_fit(&hw, find_desktop_model("deepseek-v4.1-flash").unwrap());
        assert_eq!(ds.tier, FitTier::Incompatible);
        assert_eq!(ds.est_tps, 0.0);
    }

    #[test]
    fn fit_scoring_24gb_gpu_64gb_ram() {
        let hw = hw_24gb_gpu_64gb_ram();
        let qwen4 = assess_fit(&hw, find_desktop_model("qwen4-35b-a3b").unwrap());
        assert_eq!(qwen4.tier, FitTier::OptimalVram);
        assert_eq!(qwen4.best_pack.unwrap().name, "Q4_K_S");

        let nano = assess_fit(&hw, find_desktop_model("nemochonk-nano-95b").unwrap());
        assert_eq!(nano.tier, FitTier::TieredRamVram);
        assert_eq!(nano.best_pack.unwrap().name, "UD-Q8_K_XL");

        let ds = assess_fit(&hw, find_desktop_model("deepseek-v4.1-flash").unwrap());
        assert_eq!(ds.tier, FitTier::SsdStreaming);
        assert_eq!(ds.recommended_offload, "on");

        let recs = recommend_models(&hw);
        assert_eq!(recs.len(), DESKTOP_MODELS.len());
        assert_eq!(recs[0].tier, FitTier::OptimalVram);
    }

    #[test]
    fn fit_scoring_m4_mac_16gb_unified() {
        let hw = hw_m4_mac_16gb();
        assert!(hw.has_unified_memory());
        assert_eq!(hw.total_vram_bytes(), gib(16));

        let lfm = assess_fit(&hw, find_desktop_model("lfm2.5-8b-a1b").unwrap());
        assert_eq!(lfm.tier, FitTier::OptimalVram);

        let qwen4 = assess_fit(&hw, find_desktop_model("qwen4-35b-a3b").unwrap());
        assert_eq!(qwen4.tier, FitTier::SsdStreaming);
        assert_eq!(qwen4.best_pack.unwrap().name, "Q3_K");

        // DeepSeek-V4.1 is unsupported on macOS unified 16 GB.
        let ds = assess_fit(&hw, find_desktop_model("deepseek-v4.1-flash").unwrap());
        assert_eq!(ds.tier, FitTier::Incompatible);
    }

    #[test]
    fn ora_variants_are_named_sized_and_resolvable() {
        let hw = hw_24gb_gpu_64gb_ram();
        // Explicit variant selection in `-hf repo:tag` style, with or without the `bpw` suffix.
        assert_eq!(
            resolve_desktop_source("glimmer:3.1bpw", &hw).unwrap(),
            "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF:3.1bpw"
        );
        assert_eq!(
            resolve_desktop_source("muse-glimmer-1.5-30b:2.5", &hw).unwrap(),
            "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF:2.5bpw"
        );
        assert_eq!(resolve_desktop_source("qwen4:2.6bpw", &hw).unwrap(), "oracomputing/Qwen4-35B-A3B-Ora-GGUF:2.6bpw");
        assert_eq!(
            resolve_desktop_source("oracomputing/Inkling-2-Mini-Ora-GGUF:2.4bpw", &hw).unwrap(),
            "oracomputing/Inkling-2-Mini-Ora-GGUF:2.4bpw"
        );
        assert_eq!(validate_desktop_source("oracomputing/Qwen4-35B-A3B-Ora-GGUF").unwrap().id, "qwen4-35b-a3b");
        assert_eq!(validate_desktop_source("oracomputing/Inkling-2-Mini-Ora-GGUF").unwrap().id, "inkling-2-mini");

        // Exact file names/sizes (verified against the Hugging Face API) and totals.
        let (m, p) = find_pack_by_ref("oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw").unwrap();
        assert_eq!(m.id, "qwen4-35b-a3b");
        assert_eq!(p.files.len(), 2);
        assert_eq!(p.files[0].name, "Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf");
        assert_eq!(p.files[1].role, PackFileRole::NgramTable);
        assert_eq!(p.download_bytes(), 15_487_172_896 + 11_520_258_240);
        assert!(p.ram_extra_gb > 10.0);
        let (_, g) = find_pack_by_ref("oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF:2.5bpw").unwrap();
        // No drafter download: the DFlash-2 drafter runs on the CPU today (0% acceptance), so it is not shipped.
        assert_eq!(g.download_bytes(), 8_878_616_000);
        assert_eq!(g.files.len(), 1);
        assert_eq!(g.drafter_gb, 0.0);
        let (_, i) = find_pack_by_ref("oracomputing/Inkling-2-Mini-Ora-GGUF:2.6bpw").unwrap();
        assert_eq!(i.download_bytes(), 8_449_059_776);
        assert!(i.download_summary().starts_with("2.6bpw  1 file"), "{}", i.download_summary());
    }

    #[test]
    fn ora_auto_pick_counts_drafter_vram_and_ram_table() {
        let glim = find_desktop_model("glimmer").unwrap();
        let ora: Vec<ModelPack> = glim.packs.iter().copied().filter(|p| p.repo.starts_with("oracomputing/")).collect();
        // 10 GiB GPU: 3.1bpw (10.0) + headroom does not fit, 2.5bpw (8.27) does.
        let mut hw = hw_8gb_gpu_16gb_ram();
        hw.gpus[0].vram_bytes = gib(10);
        assert_eq!(classify_pack(&hw, glim, &ora[0]).0, FitTier::OptimalVram);
        assert_eq!(pick_best_pack(&hw, glim, &ora).unwrap().name, "2.5bpw");
        // 24 GiB GPU: the larger variant fits.
        assert_eq!(pick_best_pack(&hw_24gb_gpu_64gb_ram(), glim, &ora).unwrap().name, "3.1bpw");

        // Qwen4: the n-gram table is in RAM, not VRAM, but still counts against the tiered pool and the disk.
        let q = find_desktop_model("qwen4").unwrap();
        let qora: Vec<ModelPack> = q.packs.iter().copied().filter(|p| p.repo.starts_with("oracomputing/")).collect();
        assert_eq!(pick_best_pack(&hw_24gb_gpu_64gb_ram(), q, &qora).unwrap().name, "3.5bpw");
        let a = assess_fit(&hw_24gb_gpu_64gb_ram(), q);
        assert!(a.download_gb > 0.0);
        let p35 = qora.iter().find(|p| p.name == "3.5bpw").unwrap();
        assert!((p35.download_gb() - 25.1).abs() < 0.2, "{}", p35.download_gb());
    }

    #[test]
    fn fit_scoring_low_storage_rejection() {
        let mut hw = hw_24gb_gpu_64gb_ram();
        hw.storage_free_bytes = gib(3);
        let lfm = assess_fit(&hw, find_desktop_model("lfm2.5-8b-a1b").unwrap());
        assert_eq!(lfm.tier, FitTier::InsufficientStorage);
        assert_eq!(lfm.est_tps, 0.0);
        assert!(lfm.reason.contains("free disk space"));
    }

    #[test]
    fn parsers_and_apple_bandwidth_table() {
        let mem = "MemTotal:       32864000 kB\nMemFree:         2000000 kB\nMemAvailable:   24000000 kB\n";
        assert_eq!(parse_proc_meminfo(mem), (32864000 * 1024, 24000000 * 1024));

        let df = "Filesystem     1024-blocks      Used Available Capacity Mounted on\n/dev/nvme0n1p2   500000000 100000000 400000000      20% /\n";
        assert_eq!(parse_df_pk(df), Some((400000000 * 1024, 500000000 * 1024)));

        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                               1000.\nPages inactive:                           2000.\nPages speculative:                         500.\n";
        assert_eq!(parse_macos_vm_stat(vm), Some(3500 * 16384));

        assert_eq!(apple_silicon_bandwidth_gbs("Apple M4 Max"), 546.0);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M5 Pro"), 300.0);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M1"), 68.0);
    }

    #[test]
    fn detect_live_host_does_not_panic_and_dedups_gpus() {
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let tmp = std::env::temp_dir();
        let extra = vec![
            DesktopGpu {
                name: "Test GPU".into(),
                vendor: GpuVendor::Nvidia,
                backend: ComputeBackend::Cuda,
                vram_bytes: gib(8),
                unified_memory: false,
                integrated: false,
                est_bw_gbs: 320.0,
            },
            DesktopGpu {
                name: "test gpu".into(),
                vendor: GpuVendor::Nvidia,
                backend: ComputeBackend::Cuda,
                vram_bytes: gib(8),
                unified_memory: false,
                integrated: false,
                est_bw_gbs: 320.0,
            },
        ];
        let hw = DesktopHardware::detect(&tmp, extra);
        assert!(hw.cpu_cores >= 1);
        assert_eq!(hw.gpus.iter().filter(|g| g.name.eq_ignore_ascii_case("test gpu")).count(), 1);
    }

    #[test]
    fn colibri_origins_serde_and_unique_ids() {
        let mut ids = std::collections::HashSet::new();
        for m in DESKTOP_MODELS {
            assert!(ids.insert(m.id), "duplicate desktop model id: {}", m.id);
        }

        // Backwards-compatible snake_case serde for existing variants + new Colibri variants.
        for (variant, expected_json, expected_display) in [
            (CatalogOrigin::Strata, "\"strata\"", "Strata"),
            (CatalogOrigin::LocalMaxxer, "\"local_maxxer\"", "LocalMaxxer"),
            (CatalogOrigin::StrataAndLocalMaxxer, "\"strata_and_local_maxxer\"", "Strata + LocalMaxxer"),
            (CatalogOrigin::Colibri, "\"colibri\"", "Colibri"),
            (CatalogOrigin::Community, "\"community\"", "Community"),
            (CatalogOrigin::StrataAndColibri, "\"strata_and_colibri\"", "Strata + Colibri"),
            (CatalogOrigin::LocalMaxxerAndColibri, "\"local_maxxer_and_colibri\"", "LocalMaxxer + Colibri"),
            (
                CatalogOrigin::StrataLocalMaxxerAndColibri,
                "\"strata_local_maxxer_and_colibri\"",
                "Strata + LocalMaxxer + Colibri",
            ),
        ] {
            assert_eq!(serde_json::to_string(&variant).unwrap(), expected_json);
            assert_eq!(serde_json::from_str::<CatalogOrigin>(expected_json).unwrap(), variant);
            assert_eq!(variant.to_string(), expected_display);
        }

        // Verify shared models and newly added Colibri frontier models are registered.
        assert_eq!(find_desktop_model("qwen4-35b-a3b").unwrap().origin, CatalogOrigin::StrataLocalMaxxerAndColibri);
        assert_eq!(
            find_desktop_model("deepseek-v4.1-flash").unwrap().origin,
            CatalogOrigin::StrataLocalMaxxerAndColibri
        );
        assert_eq!(find_desktop_model("glm-5.3-flash").unwrap().origin, CatalogOrigin::Colibri);
        assert_eq!(find_desktop_model("mimo-v2.6-flash").unwrap().origin, CatalogOrigin::Colibri);
        assert_eq!(find_desktop_model("kimi-k3").unwrap().origin, CatalogOrigin::Colibri);
        assert_eq!(find_desktop_model("qwen3-coder-next").unwrap().origin, CatalogOrigin::Colibri);
    }

    #[test]
    fn ssd_streaming_reason_includes_colibri_guidance() {
        let hw = hw_24gb_gpu_64gb_ram();
        let ds = assess_fit(&hw, find_desktop_model("deepseek-v4.1-flash").unwrap());
        assert_eq!(ds.tier, FitTier::SsdStreaming);
        assert!(ds.reason.contains("Colibri-style SSD/NVMe mmap streaming"));
        assert!(ds.reason.contains("cold experts from NVMe"));
    }
}
