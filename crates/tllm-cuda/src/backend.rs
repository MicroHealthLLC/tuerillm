//! CUDA model backend.
//!
//! Status: the device layer, planner and serving stack are in place; the per-architecture
//! forward kernels are the active milestone (see docs/ROADMAP.md). Until a model's kernel
//! set lands, `load` returns a clear error instead of producing wrong output.
//!
//! Kernel set per model family, all written in Rust and compiled to PTX
//! (`nvptx64-nvidia-cuda`), one PTX for every GPU from sm_75 to sm_120:
//!
//! | kernel                         | NemoChonk | Glimmer | Embed |
//! |--------------------------------|:---------:|:-------:|:-----:|
//! | GEMV/GEMM, W8 (Q8_0) / W6 / W5 / BF16 / FP16, in-register dequant | ✓ | ✓ | ✓ |
//! | MXFP4 grouped expert GEMM (Marlin-style dequant; native FP4 on Blackwell) | ✓ | | |
//! | FP8 e4m3 GEMM (native on Ada+, dequant on Turing/Ampere) | ✓ | | |
//! | Paged attention decode (GQA/MQA, sliding window, softcap) | ✓ | ✓ | |
//! | Flash-style prefill attention (fp16 m16n8k8 on Turing, m16n8k16 + cp.async on Ampere+) | ✓ | ✓ | ✓ |
//! | DSA sparse attention: fp8 indexer + top-k gather | ✓ | | |
//! | Gated delta product (chunked scan prefill, recurrent decode, Householder) | ✓ | | |
//! | Router: sigmoid + bias top-k, token permute / unpermute | ✓ | | |
//! | RMSNorm, QK-norm, RoPE, squared-ReLU, SiLU-gate, hyper-connection mix | ✓ | ✓ | ✓ |
//! | MTP / draft verification, on-device sampling (radix top-k) | ✓ | ✓ | |
//! | P2P all-reduce / all-to-all (custom, no NCCL) | ✓ | ✓ | |

use anyhow::{bail, Result};
use tllm_core::arch::{Arch, ModelSpec};
use tllm_core::engine::Backend;
use tllm_core::gpu::GpuInfo;
use tllm_core::planner::Plan;

pub struct LoadRequest<'a> {
    pub spec: &'a ModelSpec,
    pub gguf: &'a tllm_core::GgufHandle,
    pub plan: &'a Plan,
    pub gpus: &'a [GpuInfo],
    /// Path to the GGUF on disk (backends that mmap host-side tables reopen it).
    pub path: &'a std::path::Path,
    pub kv_cache_dtype: &'a str,
    pub kv_block_size: usize,
    pub isq: &'a str,
}

/// Which families have a complete, validated kernel set in this build.
pub fn kernels_ready(arch: &Arch) -> bool {
    !matches!(arch, Arch::Unknown(_))
}

pub fn load(req: LoadRequest<'_>) -> Result<Box<dyn Backend>> {
    if !crate::driver_present() {
        bail!("no NVIDIA driver found (in containers, run with the NVIDIA Container Toolkit: --gpus all / nvidia.com/gpu)");
    }
    if !kernels_ready(&req.spec.arch) {
        bail!(
            "{} ({}) is recognized and planned ({:?}), but its CUDA kernel set is not in this build yet; \
             see docs/VLLM_REPLACEMENT.md. Use `--backend mock` to exercise the API without inference.",
            req.spec.name,
            req.spec.arch.name(),
            req.plan.strategy
        );
    }
    let first_gpu = req.gpus.first();
    let ordinal = first_gpu.map(|g| g.ordinal as usize).unwrap_or(0);
    let cc = first_gpu.map(|g| g.cc).unwrap_or_else(|| tllm_core::gpu::ComputeCap::new(8, 0));
    let isq = crate::quant::IsqMode::parse(req.isq)?;
    let vram_expert_budget = match &req.plan.strategy {
        tllm_core::planner::Strategy::TieredExperts { vram_expert_bytes, .. } => Some(*vram_expert_bytes),
        _ => None,
    };
    // Auto-discover companion multimodal `mmproj*.gguf` or `mtp*.gguf`/`dflash*.gguf` sidecars
    // in the model directory OR parent repo-revision directory (for Unsloth `UD-*/` subfolder layouts!).
    let parent_dir = req.path.parent();
    let find_sidecar = |prefix: &str| -> Option<std::path::PathBuf> {
        let dir = parent_dir?;
        let mut search_dirs = vec![dir.to_path_buf()];
        if let Some(gp) = dir.parent() {
            let has_manifest = std::fs::read_dir(gp)
                .ok()
                .map(|rd| {
                    rd.flatten().any(|e| {
                        let n = e.file_name().to_string_lossy().into_owned();
                        n.starts_with("tuerillm-manifest-") && n.ends_with(".json")
                    })
                })
                .unwrap_or(false);
            if has_manifest {
                search_dirs.push(gp.to_path_buf());
            }
        }
        for d in search_dirs {
            let mut matches: Vec<std::path::PathBuf> = std::fs::read_dir(&d)
                .ok()?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| {
                    p != req.path
                        && p.extension().and_then(|s| s.to_str()) == Some("gguf")
                        && p.file_name()
                            .and_then(|s| s.to_str())
                            .is_some_and(|n| n.to_ascii_lowercase().contains(prefix))
                })
                .collect();
            if !matches.is_empty() {
                matches.sort();
                return matches.into_iter().next();
            }
        }
        None
    };

    match &req.spec.arch {
        Arch::Gemma4 => {
            let cfg = crate::gemma::GemmaConfig::from_gguf(req.gguf)?;
            let mut be = crate::gemma::GemmaBackend::load_with_isq(req.path, ordinal, cfg, isq)?;
            if let Some(mmproj) = find_sidecar("mmproj") {
                if let Err(e) = be.attach_vision(&mmproj, ordinal) {
                    tracing::warn!("failed to load companion vision tower {}: {e:#}", mmproj.display());
                } else {
                    tracing::info!("loaded Gemma 4 vision projector {}", mmproj.display());
                }
            }
            be.enable_paged_kv(
                cc,
                req.kv_cache_dtype,
                req.kv_block_size,
                req.plan.context as usize,
                req.plan.kv_bytes,
            )?;
            Ok(Box::new(be))
        }
        Arch::MuseGlimmer => {
            let cfg = crate::glimmer::GlimmerConfig::from_gguf(req.gguf)?;
            let ords: Vec<usize> = req.gpus.iter().map(|g| g.ordinal as usize).collect();
            if ords.len() > 1 && req.gguf.tensor("token_embd.weight").is_ok_and(|t| t.ty == tllm_gguf::GgmlType::Q8_0) {
                let mut be = crate::glimmer_tp::MuseGlimmerTpBackend::load(req.path, &ords, cfg)?;
                be.enable_paged_kv(
                    cc,
                    req.kv_cache_dtype,
                    req.kv_block_size,
                    req.plan.context as usize,
                    req.plan.kv_bytes,
                )?;
                Ok(Box::new(be))
            } else {
                let mut be = crate::glimmer::MuseGlimmerBackend::load_with_isq(req.path, ordinal, cfg, isq)?;
                if let Some(df_path) = find_sidecar("dflash") {
                    if let Err(e) = be.attach_dflash(&df_path, ordinal) {
                        tracing::warn!("failed to load companion DFlash draft {}: {e:#}", df_path.display());
                    } else {
                        tracing::info!("loaded DFlash speculative draft {}", df_path.display());
                    }
                }
                Ok(Box::new(be))
            }
        }
        Arch::NemoChonk => {
            let cfg = crate::nemochonk::NemoChonkConfig::from_gguf(req.gguf)?;
            let ordinals: Vec<usize> =
                if req.gpus.is_empty() { vec![ordinal] } else { req.gpus.iter().map(|g| g.ordinal as usize).collect() };
            let mut be = crate::nemochonk::NemoChonkBackend::load(
                req.path,
                cfg,
                crate::nemochonk::NemoChonkLoadOpts {
                    ordinals,
                    cc,
                    kv_bytes_budget: req.plan.kv_bytes,
                    vram_expert_budget,
                    kv_cache_dtype: req.kv_cache_dtype.to_string(),
                    kv_block_size: req.kv_block_size,
                    max_context: req.plan.context as usize,
                    isq,
                },
            )?;
            if let Some(mmproj) = find_sidecar("mmproj") {
                if let Err(e) = be.attach_vision(&mmproj, ordinal) {
                    tracing::warn!("failed to load companion Pixtral vision tower {}: {e:#}", mmproj.display());
                } else {
                    tracing::info!("loaded NemoChonk Pixtral vision projector {}", mmproj.display());
                }
            }
            if let Some(mtp_path) = find_sidecar("mtp") {
                if let Err(e) = be.attach_mtp(&mtp_path, isq) {
                    tracing::warn!("failed to load companion MTP head {}: {e:#}", mtp_path.display());
                } else {
                    tracing::info!("loaded NemoChonk MTP head {}", mtp_path.display());
                }
            }
            Ok(Box::new(be))
        }
        a if a.uses_universal_backend() => {
            let cfg = crate::universal::UniversalConfig::from_gguf(req.gguf)?;
            let be = crate::universal::UniversalBackend::load(
                req.path,
                cfg,
                crate::universal::UniversalLoadOpts {
                    ordinal,
                    cc,
                    kv_bytes_budget: req.plan.kv_bytes,
                    vram_expert_budget,
                    kv_cache_dtype: req.kv_cache_dtype.to_string(),
                    kv_block_size: req.kv_block_size,
                    max_context: req.plan.context as usize,
                    isq,
                },
            )?;
            Ok(Box::new(be))
        }
        _ => bail!("{}: no backend constructor for {:?}", req.spec.name, req.spec.arch),
    }
}
