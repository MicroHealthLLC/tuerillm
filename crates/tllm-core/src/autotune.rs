//! Hardware + Model Detect-and-AutoTune Engine (`tllm_core::autotune`).
//!
//! Inspects the machine's visible NVIDIA GPUs (VRAM, Compute Capability, bandwidth, FP8/BF16
//! support), host CPU & available RAM, and the selected [`ModelSpec`], then solves for the
//! engine configuration that maximizes **inference speed**, **context window**, and
//! **simultaneous multi-user concurrency** with zero manual knob-turning.

use serde::{Deserialize, Serialize};

use crate::arch::{ModelKind, ModelSpec};
use crate::config::Config;
use crate::gpu::GpuInfo;
use crate::planner::{self, PlanInput, Strategy};

const GIB: u64 = 1 << 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TuneProfile {
    /// Maximize simultaneous users AND context window while maintaining fast interactive tok/s.
    #[default]
    Balanced,
    /// Prioritize maximum simultaneous users (`fp8` KV, large batch, DP replicas).
    MaxUsers,
    /// Prioritize the largest possible per-user context window (`max_context`).
    MaxContext,
    /// Prioritize lowest single-user TTFT & decode latency (speculative + CUDA graphs).
    Latency,
}

impl TuneProfile {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "max_users" | "throughput" | "users" => Self::MaxUsers,
            "max_context" | "context" | "long_context" => Self::MaxContext,
            "latency" | "low_latency" | "fast" => Self::Latency,
            _ => Self::Balanced,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct HostHardware {
    pub cpu_cores: usize,
    pub total_ram_bytes: u64,
    pub avail_ram_bytes: u64,
    pub gpus: Vec<GpuInfo>,
}

impl HostHardware {
    /// Detect host CPU cores and Linux `/proc/meminfo` RAM alongside caller-discovered `gpus`.
    pub fn detect(gpus: Vec<GpuInfo>) -> Self {
        let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let (total_ram_bytes, avail_ram_bytes) = read_linux_ram().unwrap_or((32 * GIB, 24 * GIB));
        Self { cpu_cores, total_ram_bytes, avail_ram_bytes, gpus }
    }
}

fn read_linux_ram() -> Option<(u64, u64)> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next()?.parse().ok()?;
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next()?.parse().ok()?;
        }
    }
    if total_kb == 0 {
        return None;
    }
    Some((total_kb * 1024, if avail_kb > 0 { avail_kb * 1024 } else { total_kb * 700 }))
}

#[derive(Debug, Clone, Serialize)]
pub struct AutoTuneRecommendation {
    pub profile: TuneProfile,
    pub model_name: String,
    pub model_kind: String,
    pub gpus_selected: String,
    pub gpu_memory_fraction: f64,
    pub parallel: String,
    pub kv_cache_dtype: String,
    pub kv_block_size: u32,
    pub isq: String,
    pub recommended_context: u32,
    pub max_simultaneous_users: u32,
    pub max_batch_tokens: u32,
    pub prefix_cache: bool,
    pub cuda_graphs: bool,
    pub speculative: String,
    pub spec_tokens: u32,
    pub expert_offload: String,
    pub host_memory_gb: u32,
    pub replicas: usize,
    pub est_single_stream_tps: f64,
    pub est_aggregate_tps: f64,
    pub rationale: Vec<String>,
}

impl AutoTuneRecommendation {
    /// Apply every tuned setting cleanly onto a TueriLLM [`Config`].
    pub fn apply_to(&self, cfg: &mut Config) {
        cfg.engine.gpus = self.gpus_selected.clone();
        cfg.engine.gpu_memory_fraction = self.gpu_memory_fraction;
        cfg.engine.parallel = self.parallel.clone();
        cfg.engine.kv_cache_dtype = self.kv_cache_dtype.clone();
        cfg.engine.kv_block_size = self.kv_block_size;
        cfg.engine.isq = self.isq.clone();
        cfg.engine.default_context = self.recommended_context;
        cfg.engine.max_seqs = self.max_simultaneous_users;
        cfg.engine.max_batch_tokens = self.max_batch_tokens;
        cfg.engine.prefix_cache = self.prefix_cache;
        cfg.engine.cuda_graphs = self.cuda_graphs;
        cfg.engine.speculative = self.speculative.clone();
        cfg.engine.spec_tokens = self.spec_tokens;
        cfg.engine.expert_offload = self.expert_offload.clone();
        cfg.engine.host_memory_gb = self.host_memory_gb;
    }
}

/// Compute the optimal hardware-aware configuration for `spec` on `hw` under `profile`.
pub fn autotune(hw: &HostHardware, spec: &ModelSpec, profile: TuneProfile) -> AutoTuneRecommendation {
    let mut rationale = Vec::new();
    let total_vram: u64 = hw.gpus.iter().map(|g| g.free_bytes.max(g.total_bytes / 2)).sum();
    let max_card_vram = hw.gpus.iter().map(|g| g.total_bytes).max().unwrap_or(0);
    let best_cc = hw.gpus.iter().map(|g| g.cc).max();

    // 1. GPU memory utilization: higher on >=24 GiB dedicated cards, safer headroom on <=16 GiB cards.
    let gpu_memory_fraction = if max_card_vram >= 40 * GIB {
        0.94
    } else if max_card_vram >= 22 * GIB {
        0.92
    } else {
        0.88
    };
    rationale.push(format!(
        "Detected {} GPU(s) ({:.1} GiB usable VRAM) and {} CPU cores ({:.1} GiB free host RAM); set gpu_memory_fraction={gpu_memory_fraction:.2}.",
        hw.gpus.len(),
        total_vram as f64 / GIB as f64,
        hw.cpu_cores,
        hw.avail_ram_bytes as f64 / GIB as f64
    ));

    // Non-autoregressive media / encoder models (STT, TTS, Music, Video, BERT Embed/Rerank/Classify):
    if !spec.kind.is_chat_compatible() {
        let users = match spec.kind {
            ModelKind::Embedding | ModelKind::Reranker | ModelKind::Classifier => 256,
            ModelKind::Stt | ModelKind::Tts => 64,
            ModelKind::Music => 16,
            ModelKind::Video => 4,
            _ => 64,
        };
        let reps = if hw.gpus.len() > 1 && spec.weight_bytes * 2 < max_card_vram { hw.gpus.len() } else { 1 };
        rationale.push(format!(
            "Model modality is `{}`: configured {} data-parallel worker(s) and concurrency={} for non-KV media/encoder batching.",
            spec.kind.as_str(),
            reps,
            users * (reps as u32)
        ));
        return AutoTuneRecommendation {
            profile,
            model_name: spec.name.clone(),
            model_kind: spec.kind.as_str().into(),
            gpus_selected: "all".into(),
            gpu_memory_fraction,
            parallel: if reps > 1 { "dp".into() } else { "auto".into() },
            kv_cache_dtype: "auto".into(),
            kv_block_size: 16,
            isq: "none".into(),
            recommended_context: (spec.max_context.clamp(512, 32768)) as u32,
            max_simultaneous_users: users * (reps as u32),
            max_batch_tokens: 8192,
            prefix_cache: false,
            cuda_graphs: true,
            speculative: "off".into(),
            spec_tokens: 0,
            expert_offload: "off".into(),
            host_memory_gb: 0,
            replicas: reps,
            est_single_stream_tps: 0.0,
            est_aggregate_tps: 0.0,
            rationale,
        };
    }

    // 2. Check if unquantized BF16/F16/F32 weights need In-Situ Quantization (`--isq`) to fit or free KV space!
    let only_fp16_or_fp32 = !spec.weight_types.is_empty()
        && spec.weight_types.iter().all(|t| matches!(t.as_str(), "BF16" | "F16" | "F32" | "SAFETENSORS"));
    let mut effective_spec = spec.clone();
    let isq = if only_fp16_or_fp32 && total_vram > 0 {
        if spec.weight_bytes as f64 > (total_vram as f64) * 0.80 {
            effective_spec.weight_bytes /= 3; // ~Q4_K compression from BF16
            effective_spec.active_bytes_per_token /= 3;
            rationale.push(
                "Unquantized FP16/BF16 weights exceed 80% of VRAM: enabled `--isq q4_k` (~3.5x smaller weights) so model fits with generous KV cache.".into(),
            );
            "q4_k".to_string()
        } else if spec.weight_bytes as f64 > (total_vram as f64) * 0.55 && profile != TuneProfile::Latency {
            effective_spec.weight_bytes /= 2;
            effective_spec.active_bytes_per_token /= 2;
            rationale.push(
                "Unquantized FP16/BF16 weights take >55% of VRAM: enabled `--isq q8_0` (near-lossless 8-bit) to double KV cache for more users & context.".into(),
            );
            "q8_0".to_string()
        } else {
            "none".to_string()
        }
    } else {
        "none".to_string()
    };

    // 3. Optimal KV Cache Dtype: Ada (sm_89) / Hopper (sm_90) / Blackwell (sm_100+) or tight VRAM / MaxUsers/MaxContext -> FP8 (1 byte/elem = 2x KV capacity!).
    let has_ada_plus = best_cc.is_some_and(|cc| (cc.major, cc.minor) >= (8, 9));
    let vram_tight = total_vram > 0 && (effective_spec.weight_bytes as f64) > (total_vram as f64) * 0.65;
    let (kv_cache_dtype, kv_bytes_per_elem) = if matches!(profile, TuneProfile::MaxUsers | TuneProfile::MaxContext)
        || has_ada_plus
        || vram_tight
    {
        rationale.push(
            "Selected `kv_cache_dtype = fp8` (FP8 E4M3 paged KV): cuts KV memory 2x vs BF16, doubling simultaneous users & max context window.".into(),
        );
        ("fp8".to_string(), 1u64)
    } else if best_cc.is_some_and(|cc| cc.major >= 8) {
        rationale.push("Selected `kv_cache_dtype = bf16` on Ampere+ GPU with ample VRAM headroom.".into());
        ("bf16".to_string(), 2u64)
    } else {
        ("f16".to_string(), 2u64)
    };

    let host_mem_budget = ((hw.avail_ram_bytes as f64 * 0.70) as u64).max(4 * GIB);
    let host_memory_gb = (host_mem_budget / GIB) as u32;

    // 4. Sweep candidate context lengths (from native `max_context` down to 4096) with `planner::plan`!
    let native_ctx = effective_spec.max_context.clamp(2048, 262_144);
    let candidates: Vec<u64> =
        [native_ctx, 131_072, 65_536, 32_768, 16_384, 8_192, 4_096].into_iter().filter(|&c| c <= native_ctx).collect();

    let mut chosen_plan = None;
    let mut chosen_ctx = 8192u64;

    if !hw.gpus.is_empty() {
        for &cand_ctx in &candidates {
            if let Ok(p) = planner::plan(&PlanInput {
                spec: &effective_spec,
                gpus: &hw.gpus,
                memory_fraction: gpu_memory_fraction,
                parallel: "auto",
                expert_offload: "auto",
                host_memory_bytes: host_mem_budget,
                context: cand_ctx,
                kv_dtype_bytes: kv_bytes_per_elem,
                max_seqs: 256,
            }) {
                let min_desired_seqs = match profile {
                    TuneProfile::MaxContext => 1,
                    TuneProfile::Latency => 2,
                    TuneProfile::Balanced => 4,
                    TuneProfile::MaxUsers => 12,
                };
                if p.max_full_context_seqs >= min_desired_seqs || cand_ctx == *candidates.last().unwrap_or(&4096) {
                    chosen_ctx = cand_ctx;
                    chosen_plan = Some(p);
                    break;
                }
            }
        }
    }

    let (parallel, expert_offload, replicas, max_users, single_tps, agg_tps) = if let Some(plan) = chosen_plan {
        let (par, offload) = match &plan.strategy {
            Strategy::DataParallel { .. } => ("dp".to_string(), "off".to_string()),
            Strategy::TensorParallel { .. } => ("tp".to_string(), "off".to_string()),
            Strategy::ExpertParallel { .. } => ("ep".to_string(), "off".to_string()),
            Strategy::PipelineParallel { .. } => ("pp".to_string(), "off".to_string()),
            Strategy::TieredExperts { .. } => ("auto".to_string(), "on".to_string()),
        };
        // Typical concurrent users mix 4k-working-set requests with full-context requests:
        let per_rep_users = match profile {
            TuneProfile::MaxUsers => plan.seqs_at_4k.clamp(16, 1024),
            TuneProfile::MaxContext => plan.max_full_context_seqs.max(plan.seqs_at_4k / 2).clamp(4, 256),
            TuneProfile::Latency => plan.seqs_at_4k.clamp(8, 128),
            TuneProfile::Balanced => {
                ((plan.seqs_at_4k + plan.max_full_context_seqs) / 2).max(plan.max_full_context_seqs * 2).clamp(8, 512)
            }
        };
        let total_users = (per_rep_users as usize * plan.replicas.max(1)).clamp(4, 2048) as u32;
        let single = if profile == TuneProfile::Latency { plan.est_decode_tps_spec } else { plan.est_decode_tps };
        // Continuous batching (`m=B`) + DP replicas scales aggregate throughput ~4-7x over single stream:
        let batch_gain = (per_rep_users.min(16) as f64).sqrt() * 1.65;
        let agg = single * (plan.replicas.max(1) as f64) * batch_gain.max(1.0);
        rationale.push(format!(
            "Placement `{:?}` across {} replica(s): tuned context={} tokens and max_seqs={} simultaneous users (~{:.0} tok/s single, ~{:.0} tok/s aggregate).",
            plan.strategy, plan.replicas, chosen_ctx, total_users, single, agg
        ));
        (par, offload, plan.replicas.max(1), total_users, single, agg)
    } else {
        rationale.push(
            "No local NVIDIA GPU detected (dry-run / CPU host): tuned balanced defaults ready for GPU deployment."
                .into(),
        );
        ("auto".into(), "auto".into(), 1, 64, 0.0, 0.0)
    };

    let prefix_cache = !matches!(
        spec.arch,
        crate::arch::Arch::NemoChonk
            | crate::arch::Arch::Inkling2
            | crate::arch::Arch::NemotronH
            | crate::arch::Arch::Dory2
            | crate::arch::Arch::Qwen4
            | crate::arch::Arch::Qwen35
            | crate::arch::Arch::Lfm2
            | crate::arch::Arch::Ling
            | crate::arch::Arch::DeepSeek41
            | crate::arch::Arch::Glm5
            | crate::arch::Arch::Hy4
            | crate::arch::Arch::MiniMaxM3
    );
    let (speculative, spec_tokens) = match profile {
        TuneProfile::Latency => ("ngram".into(), 4),
        TuneProfile::MaxUsers => ("auto".into(), 2),
        _ => ("auto".into(), 3),
    };
    let max_batch_tokens = match profile {
        TuneProfile::Latency => 4096,
        TuneProfile::MaxUsers | TuneProfile::MaxContext => 16384,
        TuneProfile::Balanced => 8192,
    };

    AutoTuneRecommendation {
        profile,
        model_name: spec.name.clone(),
        model_kind: spec.kind.as_str().into(),
        gpus_selected: "all".into(),
        gpu_memory_fraction,
        parallel,
        kv_cache_dtype,
        kv_block_size: 16,
        isq,
        recommended_context: chosen_ctx as u32,
        max_simultaneous_users: max_users,
        max_batch_tokens,
        prefix_cache,
        cuda_graphs: true,
        speculative,
        spec_tokens,
        expert_offload,
        host_memory_gb,
        replicas,
        est_single_stream_tps: single_tps,
        est_aggregate_tps: agg_tps,
        rationale,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{Arch, Ffn, Layer, Mixer};
    use crate::gpu::ComputeCap;

    #[test]
    fn autotunes_context_fp8_and_dp_replicas_on_multi_gpu() {
        let gpu0 = GpuInfo {
            ordinal: 0,
            name: "NVIDIA L40S".into(),
            cc: ComputeCap::new(8, 9),
            total_bytes: 48 * GIB,
            free_bytes: 46 * GIB,
            mem_bw_gbs: 864.0,
            pcie_gen: 4,
            pcie_width: 16,
        };
        let mut gpu1 = gpu0.clone();
        gpu1.ordinal = 1;
        let hw = HostHardware {
            cpu_cores: 32,
            total_ram_bytes: 128 * GIB,
            avail_ram_bytes: 96 * GIB,
            gpus: vec![gpu0, gpu1],
        };
        let spec = ModelSpec {
            arch: Arch::Qwen,
            kind: ModelKind::Chat,
            name: "Qwen3-8B-Q4_K_M".into(),
            hidden: 4096,
            vocab: 151936,
            n_heads: 32,
            max_context: 32768,
            layers: vec![
                Layer {
                    mixer: Mixer::Attention {
                        kv_heads: 8,
                        head_dim: 128,
                        window: None,
                        sparse_topk: None,
                        indexer_dim: 0,
                        shares_kv: false,
                    },
                    ffn: Ffn::Dense,
                };
                36
            ],
            moe: None,
            final_logit_softcap: None,
            weight_bytes: 5 * GIB,
            routed_expert_bytes: 0,
            host_table_bytes: 0,
            repack_extra_bytes: 0,
            active_bytes_per_token: 5 * GIB,
            weight_types: vec!["Q4_K".into()],
            below_quality_floor: vec![],
        };

        let rec = autotune(&hw, &spec, TuneProfile::Balanced);
        assert_eq!(rec.replicas, 2, "8B Q4_K fits on each 48GB L40S -> 2 DP replicas!");
        assert_eq!(rec.kv_cache_dtype, "fp8", "Ada sm_89 selects FP8 KV cache");
        assert_eq!(rec.recommended_context, 32768, "unlocks full 32K context window");
        assert!(rec.max_simultaneous_users >= 32);

        let mut cfg = Config::default();
        rec.apply_to(&mut cfg);
        assert!(cfg.validate().iter().all(|w| w.starts_with("warning")));
    }
}
