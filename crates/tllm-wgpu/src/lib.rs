//! `tllm-wgpu`: Cross-platform pure-Rust GPU/iGPU (`Metal`, `Vulkan`, `DX12`) and tiered CPU
//! GGUF backend for TueriLLM Desktop Mode.
//!
//! Zero C++, zero Python, and zero vendor SDK build requirements — compiles cleanly on
//! Linux (`x86_64`/`aarch64`), macOS (Apple Silicon `aarch64`), and Windows (`x86_64`).
// wgpu 29's `Buffer -> Dispatch -> CoreBuffer -> ContextWgpuCore -> Global -> hub` chain is deeper than the default
// 128 for the `Send`/`Sync` auto-trait proofs of the backend types (`future_incompatible` lint on nightly).
#![recursion_limit = "256"]

mod arch_fix;
pub(crate) mod attn_tiled;
pub mod backend;
pub mod bench;
pub mod config;
pub(crate) mod coop_gemm;
pub mod cpu;
pub mod device;
#[doc(hidden)]
pub mod expert_arena;
#[doc(hidden)]
pub mod expert_predict;
pub(crate) mod file_views;
pub(crate) mod gemm_shaders;
pub(crate) mod gpu_decode;
pub(crate) mod gpu_dsv4;
mod gpu_dsv4_shaders;
pub(crate) mod gpu_gemma4;
#[cfg(target_os = "macos")]
pub(crate) mod gpu_gemma4_metal;
mod gpu_gemma4_shaders;
pub(crate) mod gpu_glm5;
pub(crate) mod gpu_hy4;
mod gpu_hy4_shaders;
pub(crate) mod gpu_inkling;
pub(crate) mod gpu_ling;
mod gpu_ling_shaders;
pub(crate) mod gpu_minimax_m3;
mod gpu_minimax_m3_shaders;
#[cfg(target_os = "macos")]
pub(crate) mod gpu_nemh_metal;
pub(crate) mod gpu_qwen4;
#[cfg(test)]
mod gpu_qwen4_bench;
mod gpu_qwen4_rec;
mod gpu_qwen4_shaders;
pub(crate) mod gpu_sample;
#[doc(hidden)]
pub mod host_import;
pub(crate) mod host_tier;
pub(crate) mod kquant_shaders;
#[cfg(target_os = "macos")]
pub mod metal_concurrent;
// Compiled on macOS and in unit tests so pure-Rust MSL/geometry checks run on Linux too.
#[cfg(any(target_os = "macos", test))]
pub(crate) mod metal_matvec;
pub mod metal_mem;
pub(crate) mod moe_legacy_shaders;
pub(crate) mod moe_shaders;
pub mod pool;
pub(crate) mod profile;
pub mod qdot;
pub mod shaders;
pub mod spec;
pub(crate) mod stream;
pub(crate) mod tile_gemm;
pub(crate) mod uma_mem;
pub mod wview;

use std::path::Path;

use anyhow::Result;
use tllm_core::engine::Backend;

pub use backend::WgpuBackend;
pub use config::{is_supported_architecture, ActKind, DesktopModelConfig, Family, MoeGating, NormKind, RopeKind};
pub use cpu::{
    build_synthetic_deepseek41_gguf, build_synthetic_inkling2_loop_gguf, plan_tiered_placement, CpuGgufBackend,
    ExpertCacheKey, ExpertCacheStats, ExpertLruCache, MoeTraceRec, TensorPlacement, Tier, TieredBudget, TieredPlan,
};
pub use device::{
    apple_silicon_bandwidth_gbs, estimate_bandwidth_gbs, estimate_vram_bytes, open_bench_device, probe_adapters,
    select_best_adapter, GpuVendor, WgpuAdapterInfo, WgpuBackendKind, WgpuDeviceKind,
};

/// Load the best available Desktop Mode backend for a GGUF model:
///
/// 1. When `budget.vram_bytes > 0` and a real Metal / Vulkan / DX12 hardware GPU or iGPU adapter
///    is detected (honoring `prefer_gpu_idx`), loads [`WgpuBackend`] with Strata/LocalMaxxer
///    tiered VRAM → RAM → zero-copy mmap placement.
/// 2. Otherwise seamlessly falls back to the multi-threaded pure-Rust [`CpuGgufBackend`].
pub fn load_desktop_backend(
    path: &Path,
    budget: TieredBudget,
    prefer_gpu_idx: Option<usize>,
) -> Result<Box<dyn Backend>> {
    load_desktop_backend_with_draft(path, budget, prefer_gpu_idx, None)
}

/// Load the best available Desktop Mode backend for a GGUF model, optionally attaching a
/// speculative drafter GGUF (`DFlash-2` / `DFlash-1` or a smaller standalone draft model).
pub fn load_desktop_backend_with_draft(
    path: &Path,
    budget: TieredBudget,
    prefer_gpu_idx: Option<usize>,
    draft_path: Option<&Path>,
) -> Result<Box<dyn Backend>> {
    load_desktop_backend_with_spec(path, budget, prefer_gpu_idx, draft_path, "auto")
}

/// Whether the Qwen4 in-file MTP head drafts by default in speculative mode `auto` (see `docs/ORA_MODELS.md` for the
/// measurements behind the value). `speculative = "mtp"` always enables it; `TLLM_WGPU_MTP=0|1` overrides both.
pub const QWEN4_MTP_AUTO: bool = false;

/// Whether speculative `mode` (`auto`, `on`, `mtp`, `off`, ...) arms the Qwen4 MTP head.
pub fn qwen4_mtp_wanted(mode: &str) -> bool {
    match std::env::var("TLLM_WGPU_MTP").ok().as_deref() {
        Some("1") => return true,
        Some("0") => return false,
        _ => {}
    }
    match mode {
        "mtp" => true,
        "auto" | "on" => QWEN4_MTP_AUTO,
        _ => false,
    }
}

/// [`load_desktop_backend_with_draft`] that also takes the speculative mode (`auto`, `mtp`, `off`, `ngram`, ...):
/// on a Qwen4 GGUF whose MTP head is resident on the GPU graph, `mtp` (and `auto` when [`QWEN4_MTP_AUTO`]) arms it.
pub fn load_desktop_backend_with_spec(
    path: &Path,
    budget: TieredBudget,
    prefer_gpu_idx: Option<usize>,
    draft_path: Option<&Path>,
    spec_mode: &str,
) -> Result<Box<dyn Backend>> {
    let mut gpu_error = String::new();
    if budget.vram_bytes > 0 {
        let adapters = probe_adapters();
        if let Some(chosen) = select_best_adapter(&adapters, prefer_gpu_idx) {
            match WgpuBackend::load(path, budget, Some(chosen)) {
                Ok(mut wgpu_backend) => {
                    if qwen4_mtp_wanted(spec_mode) && wgpu_backend.qwen4_mtp_available() {
                        let on = wgpu_backend.set_qwen4_mtp(true);
                        tracing::info!(armed = on, mode = spec_mode, "Qwen4 MTP drafting");
                    } else if spec_mode == "mtp" {
                        tracing::warn!(
                            "speculative = \"mtp\" but this model has no resident MTP head; falling back to n-gram"
                        );
                    }
                    if let Some(dp) = draft_path {
                        if let Err(err) = wgpu_backend.attach_drafter(dp, budget) {
                            tracing::warn!(
                                error = %err,
                                draft = %dp.display(),
                                "desktop speculative drafter failed to load; continuing without neural draft"
                            );
                        }
                    }
                    return Ok(Box::new(wgpu_backend));
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "wgpu GPU initialization failed; falling back to multi-threaded CpuGgufBackend"
                    );
                    gpu_error = format!("{err:#}");
                }
            }
        }
    }
    let why = if budget.vram_bytes == 0 {
        "GPU budget is 0 (backend=cpu or no GPU memory detected)".to_owned()
    } else if gpu_error.is_empty() {
        "no hardware Metal/Vulkan/DX12 GPU adapter found".to_owned()
    } else {
        format!("GPU initialization failed: {gpu_error}")
    };
    tracing::warn!(reason = %why, "using multi-threaded pure-Rust CpuGgufBackend (CPU only)");
    let mut cpu = CpuGgufBackend::load(path, budget)?;
    let p = cpu.placement();
    tllm_core::engine::set_engine_report(
        &path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default(),
        serde_json::json!({"backend": "cpu", "device": "CPU", "gpu_bytes": 0, "ram_bytes": p.ram_used,
                           "ssd_bytes": p.mmap_bytes, "path": "CPU only", "note": why}),
    );
    if let Some(dp) = draft_path {
        if let Err(err) = cpu.attach_drafter(dp, budget) {
            tracing::warn!(
                error = %err,
                draft = %dp.display(),
                "desktop speculative drafter failed to load on CPU tier; continuing without neural draft"
            );
        }
    }
    Ok(Box::new(cpu))
}

/// Process + thread unique tag for test fixture directories (the file-view suites re-run the same fixtures in parallel).
#[allow(dead_code)]
pub(crate) fn test_uid() -> String {
    format!("{}-{:?}", std::process::id(), std::thread::current().id()).replace(['(', ')'], "")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::build_synthetic_llama_gguf;
    use tllm_core::engine::ForwardItem;

    #[test]
    fn load_desktop_backend_works_with_and_without_vram_budget() {
        let path = build_synthetic_llama_gguf("lib-entry");

        // 1. CPU-only budget (`vram_bytes = 0`) always succeeds via `CpuGgufBackend`.
        let mut cpu = load_desktop_backend(&path, TieredBudget::default(), None).unwrap();
        let out_cpu = cpu
            .forward(&[ForwardItem {
                seq: 7,
                tokens: vec![0, 2, 4],
                start_pos: 0,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        assert_eq!(out_cpu.len(), 1);
        assert_eq!(out_cpu[0].len(), 16);
        assert!(out_cpu[0].iter().all(|v| v.is_finite()));

        // 2. GPU-enabled budget picks `WgpuBackend` when an adapter is present or falls back to CPU cleanly.
        let gpu_budget =
            TieredBudget { vram_bytes: 256 * 1024 * 1024, ram_bytes: 256 * 1024 * 1024, allow_mmap_stream: true };
        let mut auto = load_desktop_backend(&path, gpu_budget, None).unwrap();
        let out_auto = auto
            .forward(&[ForwardItem {
                seq: 7,
                tokens: vec![0, 2, 4],
                start_pos: 0,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        for (a, b) in out_cpu[0].iter().zip(&out_auto[0]) {
            assert!((a - b).abs() < 1e-3, "auto vs cpu logits mismatch: {a} vs {b}");
        }

        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}
