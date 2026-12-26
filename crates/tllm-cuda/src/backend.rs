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
}

/// Which families have a complete, validated kernel set in this build.
pub fn kernels_ready(arch: &Arch) -> bool {
    match arch {
        // Gemma 4: forward validated vs the llama.cpp oracle; served via GemmaBackend.
        Arch::Gemma4 => true,
        // Muse Glimmer: dense GQA forward via MuseGlimmerBackend (docs/GLIMMER.md).
        Arch::MuseGlimmer => true,
        Arch::NemoChonk | Arch::MistralContrastive => false,
        Arch::Unknown(_) => false,
    }
}

pub fn load(req: LoadRequest<'_>) -> Result<Box<dyn Backend>> {
    if !crate::driver_present() {
        bail!("no NVIDIA driver found (in containers, run with the NVIDIA Container Toolkit: --gpus all / nvidia.com/gpu)");
    }
    if !kernels_ready(&req.spec.arch) {
        bail!(
            "{} ({}) is recognized and planned ({:?}), but its CUDA kernel set is not in this build yet; \
             see docs/ROADMAP.md. Use `--backend mock` to exercise the API without inference.",
            req.spec.name,
            req.spec.arch.name(),
            req.plan.strategy
        );
    }
    let ordinal = req.gpus.first().map(|g| g.ordinal as usize).unwrap_or(0);
    match req.spec.arch {
        Arch::Gemma4 => {
            let cfg = crate::gemma::GemmaConfig::from_gguf(req.gguf)?;
            let be = crate::gemma::GemmaBackend::load(req.path, ordinal, cfg)?;
            Ok(Box::new(be))
        }
        Arch::MuseGlimmer => {
            let cfg = crate::glimmer::GlimmerConfig::from_gguf(req.gguf)?;
            let ords: Vec<usize> = req.gpus.iter().map(|g| g.ordinal as usize).collect();
            if ords.len() > 1 {
                // Tensor-parallel across the assigned GPUs (30 GB Q8 on 2×24 GB origin cards).
                let be = crate::glimmer_tp::MuseGlimmerTpBackend::load(req.path, &ords, cfg)?;
                Ok(Box::new(be))
            } else {
                let be = crate::glimmer::MuseGlimmerBackend::load(req.path, ordinal, cfg)?;
                Ok(Box::new(be))
            }
        }
        _ => bail!("{}: no backend constructor for {:?}", req.spec.name, req.spec.arch),
    }
}
