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
    pub mmproj_override: Option<std::path::PathBuf>,
    pub draft_override: Option<std::path::PathBuf>,
    pub speculative: String,
    pub gpu_memory_fraction: f32,
    pub cuda_graphs: bool,
    pub cuda_graph_max_bs: usize,
    /// Explicit decode batch sizes to capture into CUDA graphs (`--cuda-graph-sizes`; sorted,
    /// deduplicated; empty = backend default buckets up to `cuda_graph_max_bs`). Backends that
    /// bucket decode graphs should capture exactly these sizes and pad a batch up to the next one.
    pub cuda_graph_batch_sizes: Vec<usize>,
    pub chunked_prefill_size: usize,
    pub allreduce_strategy: String,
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
    // in the model directory, parent repo-revision directory, and 1-level child folders (`mtp/`, `dflash/`, `mmproj/`).
    let parent_dir = req.path.parent();
    let find_sidecar = |prefix: &str| -> Option<std::path::PathBuf> {
        let dir = parent_dir?;
        let mut base_dirs = vec![dir.to_path_buf()];
        if let Some(gp) = dir.parent() {
            let has_manifest_or_sub = std::fs::read_dir(gp)
                .ok()
                .map(|rd| {
                    rd.flatten().any(|e| {
                        let n = e.file_name().to_string_lossy().into_owned();
                        (n.starts_with("tuerillm-manifest-") && n.ends_with(".json")) || n.eq_ignore_ascii_case(prefix)
                    })
                })
                .unwrap_or(false);
            if has_manifest_or_sub {
                base_dirs.push(gp.to_path_buf());
            }
        }
        let mut search_dirs = Vec::new();
        for b in &base_dirs {
            if !search_dirs.contains(b) {
                search_dirs.push(b.clone());
            }
            if let Ok(rd) = std::fs::read_dir(b) {
                let mut child_dirs: Vec<std::path::PathBuf> = rd
                    .flatten()
                    .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
                    .map(|e| e.path())
                    .collect();
                child_dirs.sort();
                for cd in child_dirs {
                    if !search_dirs.contains(&cd) {
                        search_dirs.push(cd);
                    }
                }
            }
        }
        for d in search_dirs {
            let Ok(rd) = std::fs::read_dir(&d) else {
                continue;
            };
            let mut matches: Vec<std::path::PathBuf> = rd
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| {
                    p != req.path
                        && p.is_file()
                        && p.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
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

    let spec_lower = req.speculative.trim().to_ascii_lowercase();
    let allow_spec = !matches!(spec_lower.as_str(), "off" | "none" | "false" | "ngram");
    let resolve_mmproj = || req.mmproj_override.clone().filter(|p| p.is_file()).or_else(|| find_sidecar("mmproj"));

    match &req.spec.arch {
        Arch::Gemma4 => {
            let cfg = crate::gemma::GemmaConfig::from_gguf(req.gguf)?;
            let mut be = crate::gemma::GemmaBackend::load_with_isq(req.path, ordinal, cfg, isq)?;
            be.configure_runtime(req.cuda_graphs, req.cuda_graph_max_bs, req.chunked_prefill_size)?;
            if let Some(mmproj) = resolve_mmproj() {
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
        Arch::MuseGlimmer | Arch::Ripple => {
            let cfg = crate::glimmer::GlimmerConfig::from_gguf(req.gguf)?;
            let is_ripple = req.spec.arch == Arch::Ripple;
            let mut ords: Vec<usize> = req.gpus.iter().map(|g| g.ordinal as usize).collect();
            if is_ripple {
                // Ripple-65B always runs the paged TP backend (it does not fit one GPU in any usable quant, and the
                // value-residual / NoPE / clamp support lives there). Use the largest GPU count the model shards on.
                if ords.is_empty() {
                    ords.push(ordinal);
                }
                let shardable = |w: usize| {
                    cfg.n_q_heads.is_multiple_of(w)
                        && (cfg.n_kv_heads.is_multiple_of(w) || w.is_multiple_of(cfg.n_kv_heads))
                        && cfg.n_ff.is_multiple_of(w)
                        && cfg.vocab.is_multiple_of(w)
                };
                let usable = (1..=ords.len()).rev().find(|&w| shardable(w)).unwrap_or(1);
                if usable < ords.len() {
                    tracing::warn!(
                        "{}: {} GPUs visible but the model shards on {usable} (heads {}/{}, ff {}); using the first {usable}",
                        req.spec.name,
                        ords.len(),
                        cfg.n_q_heads,
                        cfg.n_kv_heads,
                        cfg.n_ff
                    );
                    ords.truncate(usable);
                }
            }
            // `TLLM_GLIMMER_TP=1` runs the paged TP backend even on one GPU (same code path as
            // multi-GPU production; useful for single-card profiling). `TLLM_GLIMMER_TP=N` (N >= 2)
            // on a single GPU runs N TP ranks on that one device (test hook for the all-reduce and
            // decode-graph paths; the KV budget is split across the ranks). Known gap: weight loading
            // for co-located ranks currently fails with OOM on a 24 GB card; tp_ar_seg_bench covers
            // the all-reduce paths with ranks sharing a GPU.
            // Unset: one GPU (`--parallel dp*` replicas, single-card serve) also takes the paged TP backend (CUDA graphs,
            // paged FP8 KV, the native IQ / multi-column kernels): the legacy single-GPU backend measured ~1.3 tok/s on
            // Glimmer Ora 3.1bpw against 46-49 on the paged one (A5000, DFlash-2). `TLLM_GLIMMER_TP=0` keeps the legacy
            // backend; ISQ re-quantization still uses it (the paged backend has no ISQ path).
            let tp_var = std::env::var("TLLM_GLIMMER_TP").ok().and_then(|v| v.parse::<usize>().ok());
            let tp_env: usize = tp_var.unwrap_or(0);
            if tp_env >= 2 && ords.len() == 1 {
                ords = vec![ords[0]; tp_env];
            }
            if ords.is_empty() {
                ords.push(ordinal);
            }
            let force_tp = tp_env >= 1 || is_ripple || (tp_var.is_none() && isq == crate::quant::IsqMode::None);
            if ords.len() > 1 || (force_tp && !ords.is_empty()) {
                let same_gpu_ranks = if tp_env >= 2 && req.gpus.len() == 1 { tp_env as u64 } else { 1 };
                let mut be = crate::glimmer_tp::MuseGlimmerTpBackend::load(req.path, &ords, cfg)?;
                be.configure_runtime(
                    req.cuda_graphs,
                    req.cuda_graph_max_bs,
                    req.chunked_prefill_size,
                    &req.allreduce_strategy,
                );
                // The DFlash drafter lives on GPU 0 and must load before the KV pool is sized from
                // the free memory, so the pool shrinks around it instead of OOMing later.
                if allow_spec {
                    let df_cand = req.draft_override.clone().filter(|p| p.is_file()).or_else(|| find_sidecar("dflash"));
                    if let Some(df_path) = df_cand {
                        match be.attach_dflash(&df_path) {
                            Ok(()) => tracing::info!("loaded DFlash speculative draft {}", df_path.display()),
                            Err(e) => {
                                tracing::warn!("failed to load companion DFlash draft {}: {e:#}", df_path.display())
                            }
                        }
                    }
                }
                be.enable_paged_kv(
                    cc,
                    req.kv_cache_dtype,
                    req.kv_block_size,
                    req.plan.context as usize,
                    req.plan.kv_bytes / same_gpu_ranks,
                )?;
                Ok(Box::new(be))
            } else {
                let mut be = crate::glimmer::MuseGlimmerBackend::load_with_isq(req.path, ordinal, cfg, isq)?;
                if allow_spec {
                    let df_cand = req.draft_override.clone().filter(|p| p.is_file()).or_else(|| find_sidecar("dflash"));
                    if let Some(df_path) = df_cand {
                        if let Err(e) = be.attach_dflash(&df_path, ordinal) {
                            tracing::warn!("failed to load companion DFlash draft {}: {e:#}", df_path.display());
                        } else {
                            tracing::info!("loaded DFlash speculative draft {}", df_path.display());
                        }
                    }
                }
                Ok(Box::new(be))
            }
        }
        Arch::NemoChonk => {
            let cfg = crate::nemochonk::NemoChonkConfig::from_gguf(req.gguf)?;
            let n_layers = cfg.n_layers;
            let ordinals: Vec<usize> =
                if req.gpus.is_empty() { vec![ordinal] } else { req.gpus.iter().map(|g| g.ordinal as usize).collect() };
            let opts = crate::nemochonk::NemoChonkLoadOpts {
                ordinals,
                cc,
                kv_bytes_budget: req.plan.kv_bytes,
                vram_expert_budget,
                kv_cache_dtype: req.kv_cache_dtype.to_string(),
                kv_block_size: req.kv_block_size,
                max_context: req.plan.context as usize,
                isq,
                gpu_memory_fraction: req.gpu_memory_fraction,
            };
            let mut be = crate::nemochonk::NemoChonkBackend::load(req.path, cfg, opts.clone())?;
            be.configure_runtime(req.cuda_graphs, &req.allreduce_strategy)?;
            if let Some(mmproj) = resolve_mmproj() {
                if let Err(e) = be.attach_vision(&mmproj, ordinal) {
                    tracing::warn!("failed to load companion Pixtral vision tower {}: {e:#}", mmproj.display());
                } else {
                    tracing::info!("loaded NemoChonk Pixtral vision projector {}", mmproj.display());
                }
            }
            if allow_spec {
                let mtp_cand =
                    req.draft_override.clone().filter(|p| p.is_file()).or_else(|| find_sidecar("mtp")).or_else(|| {
                        req.gguf
                            .has_tensor(&format!("blk.{n_layers}.nextn.eh_proj.weight"))
                            .then(|| req.path.to_path_buf())
                    });
                if let Some(mtp_path) = mtp_cand {
                    if let Err(e) = be.attach_mtp(&mtp_path, isq) {
                        tracing::warn!("failed to load companion MTP head {}: {e:#}", mtp_path.display());
                    } else {
                        tracing::info!("loaded NemoChonk MTP head {}", mtp_path.display());
                    }
                }
            }
            be.allocate_kv_pools(&opts)?;
            Ok(Box::new(be))
        }
        Arch::NemotronH => {
            let cfg = crate::nemotron_h::NhConfig::from_gguf(req.gguf)?;
            let ordinals: Vec<usize> =
                if req.gpus.is_empty() { vec![ordinal] } else { req.gpus.iter().map(|g| g.ordinal as usize).collect() };
            if req.cuda_graphs {
                tracing::info!(
                    world = ordinals.len(),
                    "Nemotron-H: CUDA-graph decode replay enabled (TLLM_NH_GRAPH=0 disables)"
                );
            }
            let mut be = crate::nemotron_h::NemotronHBackend::load_gguf(
                req.path,
                cfg,
                crate::nemotron_h::NhLoadOpts {
                    ordinal,
                    ordinals,
                    cc,
                    kv_bytes_budget: req.plan.kv_bytes,
                    kv_cache_dtype: req.kv_cache_dtype.to_string(),
                    kv_block_size: req.kv_block_size,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 2048 },
                    max_seqs: crate::nemotron_h::default_max_seqs(),
                    allreduce_strategy: req.allreduce_strategy.clone(),
                },
            )?;
            if allow_spec {
                let df_cand = req.draft_override.clone().filter(|p| p.is_file()).or_else(|| find_sidecar("dflash"));
                if let Some(df_path) = df_cand {
                    match be.attach_dflash(&df_path) {
                        Ok(()) => tracing::info!("loaded DFlash speculative draft {}", df_path.display()),
                        Err(e) => {
                            tracing::warn!("failed to load companion DFlash draft {}: {e:#}", df_path.display())
                        }
                    }
                }
            }
            Ok(Box::new(be))
        }
        Arch::Dory2 => {
            let cfg = crate::dory2::Dory2Config::from_gguf(req.gguf)?;
            if req.gpus.len() > 1 {
                tracing::warn!(
                    "Dory2: tensor parallelism is not implemented; using GPU {ordinal} only ({} GPUs visible)",
                    req.gpus.len()
                );
            }
            let be = crate::dory2::Dory2Backend::load_gguf(
                req.path,
                cfg,
                crate::dory2::Dory2LoadOpts {
                    ordinal,
                    cc,
                    kv_bytes_budget: req.plan.kv_bytes,
                    kv_cache_dtype: req.kv_cache_dtype.to_string(),
                    kv_block_size: req.kv_block_size,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 2048 },
                    max_seqs: crate::dory2::default_max_seqs(),
                    draft_loops: crate::dory2::draft_loops_for(&spec_lower),
                },
            )?;
            Ok(Box::new(be))
        }
        Arch::Qwen4 => {
            let cfg = crate::qwen4::Q4Config::from_gguf(req.gguf)?;
            if req.gpus.len() > 1 {
                tracing::warn!(
                    "Qwen4: tensor parallelism is not implemented; using GPU {ordinal} only ({} GPUs visible)",
                    req.gpus.len()
                );
            }
            let draft_path = if allow_spec {
                req.draft_override.clone().filter(|p| p.is_file()).or_else(|| find_sidecar("dflash"))
            } else {
                None
            };
            let be = crate::qwen4::Qwen4Backend::load(
                req.path,
                cfg,
                crate::qwen4::Q4LoadOpts {
                    ordinal,
                    cc,
                    kv_bytes_budget: req.plan.kv_bytes,
                    kv_cache_dtype: req.kv_cache_dtype.to_string(),
                    kv_block_size: req.kv_block_size,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 2048 },
                    draft_path,
                },
            )?;
            Ok(Box::new(be))
        }
        Arch::Ling => {
            let cfg = crate::ling::LingConfig::from_gguf(req.gguf)?;
            // more than one GPU: layer split (pipeline) across them, in the order given
            let peers: Vec<usize> = req.gpus.iter().skip(1).map(|g| g.ordinal as usize).collect();
            let be = crate::ling::LingBackend::load(
                req.path,
                cfg,
                crate::ling::LingLoadOpts {
                    ordinal,
                    cc,
                    kv_bytes_budget: req.plan.kv_bytes,
                    kv_cache_dtype: req.kv_cache_dtype.to_string(),
                    kv_block_size: req.kv_block_size,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 2048 },
                    peers,
                },
            )?;
            Ok(Box::new(be))
        }
        Arch::Inkling2 => {
            let cfg = crate::inkling::InkConfig::from_gguf(req.gguf)?;
            if req.cuda_graphs {
                tracing::info!(
                    "Inkling-2: Inkling-2 decode graphs are captured inside the backend (TLLM_INK_NO_GRAPH=1 disables)"
                );
            }
            if req.gpus.len() > 1 {
                tracing::warn!(
                    "Inkling-2: tensor parallelism is not implemented; using GPU {ordinal} only ({} GPUs visible)",
                    req.gpus.len()
                );
            }
            let be = crate::inkling::InklingBackend::load(
                req.path,
                cfg,
                crate::inkling::InkLoadOpts {
                    ordinal,
                    cc,
                    kv_bytes_budget: req.plan.kv_bytes,
                    kv_cache_dtype: req.kv_cache_dtype.to_string(),
                    kv_block_size: req.kv_block_size,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 2048 },
                },
            )?;
            Ok(Box::new(be))
        }
        Arch::DeepSeek41 => {
            let ordinals: Vec<usize> = req.gpus.iter().map(|g| g.ordinal as usize).collect();
            let be = crate::dsv4::Dsv4Backend::load(
                req.path,
                crate::dsv4::DsLoadOpts {
                    ordinals,
                    cc,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 512 },
                },
            )?;
            Ok(Box::new(be))
        }
        Arch::Glm5 => {
            let ordinals: Vec<usize> = req.gpus.iter().map(|g| g.ordinal as usize).collect();
            let be = crate::glm5::Glm5Backend::load(
                req.path,
                crate::glm5::Glm5LoadOpts {
                    ordinals,
                    cc,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 512 },
                    block_size: req.kv_block_size,
                },
            )?;
            Ok(Box::new(be))
        }
        Arch::Hy4 => {
            let ordinals: Vec<usize> = req.gpus.iter().map(|g| g.ordinal as usize).collect();
            let be = crate::hy4::Hy4Backend::load(
                req.path,
                crate::hy4::Hy4LoadOpts {
                    ordinals,
                    cc,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 512 },
                },
            )?;
            Ok(Box::new(be))
        }
        Arch::MiniMaxM3 => {
            let ordinals: Vec<usize> = req.gpus.iter().map(|g| g.ordinal as usize).collect();
            let be = crate::minimax_m3::MiniMaxM3Backend::load(
                req.path,
                crate::minimax_m3::MiniMaxM3LoadOpts {
                    ordinals,
                    cc,
                    kv_cache_dtype: req.kv_cache_dtype.to_string(),
                    kv_block_size: req.kv_block_size,
                    kv_bytes_budget: req.plan.kv_bytes,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 512 },
                },
            )?;
            Ok(Box::new(be))
        }
        Arch::Mimo2 => {
            let cfg = tllm_core::mimo2::Mimo2Config::from_gguf(req.gguf)?;
            let ordinals: Vec<usize> = req.gpus.iter().map(|g| g.ordinal as usize).collect();
            let per_gpu_kv = req.plan.kv_bytes / ordinals.len().max(1) as u64;
            let be = crate::mimo::MimoBackend::load(
                req.path,
                cfg,
                crate::mimo::MimoLoadOpts {
                    ordinals,
                    cc,
                    kv_bytes_budget: per_gpu_kv,
                    kv_cache_dtype: req.kv_cache_dtype.to_string(),
                    kv_block_size: req.kv_block_size,
                    max_context: req.plan.context as usize,
                    max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 2048 },
                    allreduce_strategy: req.allreduce_strategy.clone(),
                },
            )?;
            Ok(Box::new(be))
        }
        Arch::Qwen35 | Arch::Lfm2 => load_q35_family(&req, ordinal, cc),
        Arch::Qwen
            if req.gguf.architecture() == Some("qwen3moe") && std::env::var_os("TLLM_QWEN3MOE_UNIVERSAL").is_none() =>
        {
            load_q35_family(&req, ordinal, cc)
        }
        a if a.uses_universal_backend() => {
            let cfg = crate::universal::UniversalConfig::from_gguf(req.gguf)?;
            let mut be = crate::universal::UniversalBackend::load(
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
            be.configure_runtime(req.cuda_graphs, req.cuda_graph_max_bs, &req.cuda_graph_batch_sizes);
            Ok(Box::new(be))
        }
        _ => bail!("{}: no backend constructor for {:?}", req.spec.name, req.spec.arch),
    }
}

/// The hybrid / plain-attention MoE backend (`qwen35.rs`): Qwen3.5/3.6, LFM2 and Qwen3-MoE GGUFs.
fn load_q35_family(req: &LoadRequest<'_>, ordinal: usize, cc: tllm_core::gpu::ComputeCap) -> Result<Box<dyn Backend>> {
    let cfg = crate::qwen35::Q35Config::from_gguf(req.gguf)?;
    if req.gpus.len() > 1 {
        tracing::warn!(
            "Qwen3.5: tensor parallelism is not implemented; using GPU {ordinal} only ({} GPUs visible)",
            req.gpus.len()
        );
    }
    let be = crate::qwen35::Qwen35Backend::load(
        req.path,
        cfg,
        crate::qwen35::Q35LoadOpts {
            ordinal,
            cc,
            kv_bytes_budget: req.plan.kv_bytes,
            kv_cache_dtype: req.kv_cache_dtype.to_string(),
            kv_block_size: req.kv_block_size,
            max_context: req.plan.context as usize,
            max_rows: if req.chunked_prefill_size > 0 { req.chunked_prefill_size } else { 2048 },
        },
    )?;
    Ok(Box::new(be))
}
