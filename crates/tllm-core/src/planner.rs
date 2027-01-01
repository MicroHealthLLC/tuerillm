//! Placement planner: decides how a model spreads over the GPUs it was given, how much
//! KV cache is left for users, and roughly how fast it will decode.
//!
//! Policy (auto), tuned for PCIe-only cards (L4, L40S, T4, RTX) where NVLink is absent
//! and all-reduce traffic is expensive:
//! 1. Fits on one GPU with room for KV → data-parallel replicas on every GPU. Best
//!    multi-user throughput, zero inter-GPU traffic.
//! 2. MoE that fits across k GPUs → expert parallel: attention/dense weights replicated,
//!    routed experts sharded. Only token activations cross PCIe (all-to-all), which is
//!    far cheaper than tensor-parallel all-reduce on every layer.
//! 3. Dense that fits across k GPUs → tensor parallel over the smallest k that fits.
//! 4. MoE that doesn't fit in VRAM at all → Strata-style tiered experts: attention, dense
//!    layers, shared experts and the hottest routed experts stay in VRAM, the rest live in
//!    pinned host RAM and are prefetched over PCIe ahead of need.

use serde::Serialize;

use crate::arch::ModelSpec;
use crate::gpu::GpuInfo;

const GIB: u64 = 1 << 30;
/// Usable host DRAM bandwidth for expert streaming (dual-channel DDR5 desktop ~60,
/// servers more; stay conservative).
const HOST_DRAM_GBS: f64 = 60.0;
/// One small all-reduce / all-to-all across PCIe GPUs during decode.
const PCIE_COLLECTIVE_SECS: f64 = 10e-6;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub enum Strategy {
    /// `replicas` full copies, one per GPU.
    DataParallel {
        replicas: usize,
    },
    TensorParallel {
        degree: usize,
    },
    ExpertParallel {
        degree: usize,
    },
    PipelineParallel {
        stages: usize,
    },
    /// Experts split between VRAM (hot) and pinned host RAM (cold).
    TieredExperts {
        gpus: usize,
        vram_expert_bytes: u64,
        host_expert_bytes: u64,
    },
}

#[derive(Debug, Clone)]
pub struct PlanInput<'a> {
    pub spec: &'a ModelSpec,
    pub gpus: &'a [GpuInfo],
    pub memory_fraction: f64,
    /// auto | tp | dp | ep | pp
    pub parallel: &'a str,
    /// auto | on | off
    pub expert_offload: &'a str,
    pub host_memory_bytes: u64,
    pub context: u64,
    pub kv_dtype_bytes: u64,
    pub max_seqs: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub strategy: Strategy,
    pub gpus_used: Vec<u32>,
    /// Independent copies of the GPU group (leftover GPUs become extra replicas).
    pub replicas: usize,
    /// Weight bytes resident on each used GPU.
    pub weights_per_gpu: Vec<u64>,
    /// KV/state bytes available per replica.
    pub kv_bytes: u64,
    pub context: u64,
    /// Sequences of full `context` length that fit at once (per replica for DP).
    pub max_full_context_seqs: u64,
    /// Sequences that fit at a typical 4k-token working length.
    pub seqs_at_4k: u64,
    /// Single-stream decode estimate, tokens/s, without speculative decoding.
    pub est_decode_tps: f64,
    /// Same with MTP / draft speculation (typical acceptance).
    pub est_decode_tps_spec: f64,
    pub notes: Vec<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error("no supported NVIDIA GPU (Turing sm_75 or newer) available")]
    NoGpu,
    #[error("model needs {need_gib:.1} GiB but the selected GPUs offer {have_gib:.1} GiB and expert offload can't help ({why})")]
    DoesNotFit { need_gib: f64, have_gib: f64, why: String },
    #[error("parallel = {0:?} is not possible here: {1}")]
    Forced(String, String),
}

fn reserve_bytes(spec: &ModelSpec) -> u64 {
    // Activations, CUDA graphs, workspace, sampler buffers. Scales with hidden size.
    let vram_weights = spec.weight_bytes.saturating_sub(spec.host_table_bytes);
    let base = if vram_weights > 40 * GIB { 3 * GIB } else { (3 * GIB) / 2 };
    base + spec.vocab as u64 * 4 * 256 // fp32 logits for a 256-seq batch
}

/// Per-GPU KV + recurrent state bytes required for one sequence of `tokens` across TP/EP degree `k`.
/// For `Arch::NemoChonk` MQA (`kv_heads <= 1`), the single KV head and FP8 DSA Lightning Indexer
/// keys are replicated on every GPU rather than divided by `k`.
fn per_gpu_seq_kv(spec: &ModelSpec, tokens: u64, kv_dtype_bytes: u64, k: usize) -> u64 {
    if k <= 1 {
        return spec.seq_cache_bytes(tokens, kv_dtype_bytes).max(1);
    }
    if spec.arch == crate::arch::Arch::NemoChonk {
        return spec
            .layers
            .iter()
            .map(|l| match &l.mixer {
                crate::arch::Mixer::Attention { shares_kv: true, .. } => 0,
                crate::arch::Mixer::Attention { kv_heads, head_dim, window, indexer_dim, .. } => {
                    let t = window.map_or(tokens, |w| tokens.min(w as u64));
                    let kv = 2 * *kv_heads as u64 * *head_dim as u64 * kv_dtype_bytes;
                    let idx = *indexer_dim as u64;
                    if *kv_heads <= 1 {
                        t * (kv + idx)
                    } else {
                        t * (kv / k as u64 + idx)
                    }
                }
                crate::arch::Mixer::Linear { state_bytes } => *state_bytes / k as u64,
            })
            .sum::<u64>()
            .max(1);
    }
    (spec.seq_cache_bytes(tokens, kv_dtype_bytes) / k as u64).max(1)
}

pub fn plan(inp: &PlanInput) -> Result<Plan, PlanError> {
    let gpus: Vec<&GpuInfo> = inp.gpus.iter().filter(|g| g.supported()).collect();
    if gpus.is_empty() {
        return Err(PlanError::NoGpu);
    }
    let spec = inp.spec;
    let reserve = reserve_bytes(spec);
    let budget = |g: &GpuInfo| ((g.free_bytes as f64 * inp.memory_fraction) as u64).saturating_sub(reserve);
    let min_budget = gpus.iter().map(|g| budget(g)).min().unwrap();
    let one_seq = spec.seq_cache_bytes(inp.context, inp.kv_dtype_bytes).max(1);
    let vram_weights = spec.weight_bytes.saturating_sub(spec.host_table_bytes).saturating_add(spec.repack_extra_bytes);
    let dense_bytes = vram_weights.saturating_sub(spec.routed_expert_bytes.saturating_add(spec.repack_extra_bytes));
    let is_moe = spec.moe.is_some() && spec.routed_expert_bytes > 0;
    let replicated_mqa = spec.arch == crate::arch::Arch::NemoChonk
        && spec.layers.iter().all(
            |l| !matches!(l.mixer, crate::arch::Mixer::Attention { kv_heads, shares_kv: false, .. } if kv_heads > 1),
        );
    let mut notes = vec![];
    if spec.host_table_bytes > 0 {
        notes.push(format!(
            "host-resident tables ({:.1} GiB) stay in RAM and are excluded from VRAM",
            spec.host_table_bytes as f64 / GIB as f64
        ));
    }
    if spec.repack_extra_bytes > 0 {
        notes.push(format!("TLLM-INT8 expert repack adds {:.1} GiB VRAM", spec.repack_extra_bytes as f64 / GIB as f64));
    }

    let n = gpus.len();
    let fits_one = vram_weights + one_seq <= min_budget;
    let fits_k =
        |k: usize, per_gpu: u64| per_gpu + per_gpu_seq_kv(spec, inp.context, inp.kv_dtype_bytes, k) <= min_budget;
    // Group sizes are powers of two so heads, KV heads and experts split evenly.
    let smallest = |f: &dyn Fn(usize) -> bool| [1usize, 2, 4, 8, 16].into_iter().filter(|&k| k <= n).find(|&k| f(k));

    // `tp`/`pp`/`ep`/`dp` may carry an explicit degree: `tp4` or `tp:4` pins TensorParallel to
    // exactly 4 GPUs (the deployment maps Glimmer onto its 4 origin cards even though the Q8
    // weights would fit on TP2). An explicit degree must be a power of two, divide the GPU
    // count available, and still fit; otherwise it's a hard error.
    let (forced, forced_deg): (&str, Option<usize>) = {
        let s = inp.parallel;
        let base = s.trim_end_matches(|ch: char| ch.is_ascii_digit() || ch == ':');
        let digits: String = s.chars().skip(base.len()).filter(|ch| ch.is_ascii_digit()).collect();
        (base, digits.parse::<usize>().ok().filter(|&d| d > 0))
    };
    let pinned = |label: &str| -> Result<usize, PlanError> {
        match forced_deg {
            None => Ok(0),
            Some(d) => {
                if d > n {
                    return Err(PlanError::Forced(
                        format!("{label}{d}"),
                        format!("needs {d} GPUs but only {n} available"),
                    ));
                }
                if !d.is_power_of_two() {
                    return Err(PlanError::Forced(format!("{label}{d}"), "degree must be a power of two".into()));
                }
                if !fits_k(d, vram_weights / d as u64) {
                    return Err(PlanError::Forced(format!("{label}{d}"), "model does not fit at that degree".into()));
                }
                Ok(d)
            }
        }
    };
    let strategy = match forced {
        "dp" => {
            if !fits_one {
                return Err(PlanError::Forced("dp".into(), "model does not fit on one GPU".into()));
            }
            Strategy::DataParallel { replicas: forced_deg.filter(|&d| d <= n).unwrap_or(n) }
        }
        "tp" => {
            let k = match pinned("tp")? {
                0 => smallest(&|k| fits_k(k, vram_weights / k as u64))
                    .ok_or_else(|| PlanError::Forced("tp".into(), "does not fit even across all GPUs".into()))?,
                d => d,
            };
            Strategy::TensorParallel { degree: k }
        }
        "pp" => {
            let k = match pinned("pp")? {
                0 => smallest(&|k| fits_k(k, vram_weights / k as u64))
                    .ok_or_else(|| PlanError::Forced("pp".into(), "does not fit even across all GPUs".into()))?,
                d => d,
            };
            Strategy::PipelineParallel { stages: k }
        }
        "ep" if !is_moe => return Err(PlanError::Forced("ep".into(), "model is not MoE".into())),
        "ep" => match pinned("ep")? {
            0 => match smallest(&|k| fits_k(k, vram_weights / k as u64)) {
                Some(k) => Strategy::ExpertParallel { degree: k.max(2.min(n)) },
                None => tiered(inp, &gpus, budget, vram_weights, dense_bytes, one_seq, &mut notes)?,
            },
            d => Strategy::ExpertParallel { degree: d },
        },
        _ => {
            if !spec.kind.is_chat_compatible() || fits_one {
                Strategy::DataParallel { replicas: n }
            } else if is_moe {
                match smallest(&|k| fits_k(k, vram_weights / k as u64)) {
                    Some(k) => Strategy::ExpertParallel { degree: k },
                    None => tiered(inp, &gpus, budget, vram_weights, dense_bytes, one_seq, &mut notes)?,
                }
            } else {
                match smallest(&|k| fits_k(k, vram_weights / k as u64)) {
                    Some(k) => Strategy::TensorParallel { degree: k },
                    None => {
                        return Err(PlanError::DoesNotFit {
                            need_gib: (vram_weights + one_seq) as f64 / GIB as f64,
                            have_gib: gpus.iter().map(|g| budget(g)).sum::<u64>() as f64 / GIB as f64,
                            why: "dense model; offload would be too slow to call fast".into(),
                        })
                    }
                }
            }
        }
    };

    let (used, weights_per_gpu): (usize, Vec<u64>) = match &strategy {
        Strategy::DataParallel { replicas } => (*replicas, vec![vram_weights; *replicas]),
        Strategy::TensorParallel { degree } | Strategy::PipelineParallel { stages: degree } => {
            (*degree, vec![vram_weights / *degree as u64; *degree])
        }
        Strategy::ExpertParallel { degree } => (*degree, vec![vram_weights / *degree as u64; *degree]),
        Strategy::TieredExperts { gpus, vram_expert_bytes, .. } => {
            (*gpus, vec![dense_bytes + vram_expert_bytes / *gpus as u64; *gpus])
        }
    };
    let replicas = match &strategy {
        Strategy::DataParallel { replicas } => *replicas,
        Strategy::TieredExperts { .. } => 1,
        _ => (n / used).max(1),
    };
    let all_used = if matches!(strategy, Strategy::DataParallel { .. }) { used } else { used * replicas };
    let used_gpus = &gpus[..used];
    let per_gpu_room: u64 = match strategy {
        Strategy::DataParallel { .. } => budget(used_gpus[0]).saturating_sub(vram_weights),
        _ => used_gpus.iter().zip(&weights_per_gpu).map(|(g, w)| budget(g).saturating_sub(*w)).min().unwrap_or(0),
    };
    let kv_degree = if matches!(strategy, Strategy::DataParallel { .. }) { 1 } else { used };
    let kv_bytes: u64 = match strategy {
        Strategy::DataParallel { .. } => per_gpu_room,
        _ if replicated_mqa => per_gpu_room,
        _ => used_gpus.iter().zip(&weights_per_gpu).map(|(g, w)| budget(g).saturating_sub(*w)).sum(),
    };
    let seq_full = (per_gpu_room / per_gpu_seq_kv(spec, inp.context, inp.kv_dtype_bytes, kv_degree)).min(inp.max_seqs);
    let seq_4k =
        (per_gpu_room / per_gpu_seq_kv(spec, 4096.min(inp.context), inp.kv_dtype_bytes, kv_degree)).min(inp.max_seqs);

    // Decode speed model: bytes per token / effective bandwidth (~75% of peak).
    let bw = used_gpus.iter().map(|g| g.mem_bw_gbs).fold(f64::INFINITY, f64::min) * 1e9 * 0.75;
    let active = spec.active_bytes_per_token.max(1) as f64;
    let mut tps = match &strategy {
        Strategy::DataParallel { .. } => bw / active,
        Strategy::TensorParallel { degree } => bw * *degree as f64 / active * 0.80,
        Strategy::ExpertParallel { degree } => bw * *degree as f64 / active * 0.80,
        Strategy::PipelineParallel { .. } => bw / active * 0.95,
        Strategy::TieredExperts { gpus: k, vram_expert_bytes, host_expert_bytes } => {
            let hot = *vram_expert_bytes as f64 / (*vram_expert_bytes + *host_expert_bytes).max(1) as f64;
            // Expert popularity is skewed and predictive prefetch (Strata) lifts the hit
            // rate above the VRAM share. Conservative model: hit = sqrt(hot share).
            let hit = hot.powf(0.5).min(0.97);
            // Each GPU has its own link, but all of them pull from the same host DRAM.
            let pcie = (used_gpus.iter().map(|g| pcie_gbs(g)).fold(f64::INFINITY, f64::min) * *k as f64)
                .min(HOST_DRAM_GBS)
                * 1e9;
            let miss_bytes = routed_active(spec) * (1.0 - hit);
            let gpu_t = active / (bw * *k as f64) / 0.85;
            let pcie_t = miss_bytes / pcie * 0.6; // ~40% hidden behind compute by prefetch
            notes.push(format!(
                "tiered experts: {:.0}% of expert bytes in VRAM, est. hit rate {:.0}% with prefetch",
                hot * 100.0,
                hit * 100.0
            ));
            1.0 / (gpu_t + pcie_t)
        }
    };
    // Inter-GPU latency per decode step: ~2 collectives per layer over PCIe (no NVLink on
    // L4/L40S/T4/RTX). This, not bandwidth, caps multi-GPU single-stream speed.
    let group = match &strategy {
        Strategy::TensorParallel { degree } | Strategy::ExpertParallel { degree } => *degree,
        Strategy::TieredExperts { gpus, .. } => *gpus,
        _ => 1,
    };
    if group > 1 && tps > 0.0 {
        // One-shot P2P collective: latency grows ~log2(group); older links are slower.
        let gen = used_gpus.iter().map(|g| g.pcie_gen).min().unwrap_or(4);
        let base = match gen {
            0..=3 => 15e-6,
            4 => PCIE_COLLECTIVE_SECS,
            _ => 7e-6,
        };
        let per = base * (1.0 + (group as f64).log2());
        tps = 1.0 / (1.0 / tps + 2.0 * spec.layers.len() as f64 * per);
    }
    if !tps.is_finite() {
        tps = 0.0;
    }
    let spec_gain = if spec.arch == crate::arch::Arch::NemoChonk { 1.8 } else { 1.6 };
    if all_used < gpus.len() {
        notes.push(format!("{} GPU(s) left free for other models", gpus.len() - all_used));
    }
    if gpus.iter().any(|g| g.cc.major == 7) {
        notes.push("Turing: BF16 weights load as FP16 and FP8/MXFP4 dequantize in registers (same results, lower prefill peak)".into());
    }
    Ok(Plan {
        strategy,
        gpus_used: gpus[..all_used].iter().map(|g| g.ordinal).collect(),
        replicas,
        weights_per_gpu,
        kv_bytes,
        context: inp.context,
        max_full_context_seqs: seq_full,
        seqs_at_4k: seq_4k,
        est_decode_tps: tps,
        est_decode_tps_spec: tps * spec_gain,
        notes,
    })
}

fn routed_active(spec: &ModelSpec) -> f64 {
    spec.moe.as_ref().map_or(0.0, |m| spec.routed_expert_bytes as f64 * m.used as f64 / m.experts.max(1) as f64)
}

fn pcie_gbs(g: &GpuInfo) -> f64 {
    let per_lane = match g.pcie_gen {
        0..=3 => 0.985,
        4 => 1.97,
        _ => 3.94,
    };
    per_lane * g.pcie_width.max(1) as f64 * 0.8
}

fn tiered(
    inp: &PlanInput,
    gpus: &[&GpuInfo],
    budget: impl Fn(&GpuInfo) -> u64,
    vram_weights: u64,
    dense: u64,
    one_seq: u64,
    notes: &mut Vec<String>,
) -> Result<Strategy, PlanError> {
    let spec = inp.spec;
    let have: u64 = gpus.iter().map(|g| budget(g)).sum();
    let fail = |why: &str| PlanError::DoesNotFit {
        need_gib: (vram_weights + one_seq) as f64 / GIB as f64,
        have_gib: have as f64 / GIB as f64,
        why: why.into(),
    };
    if inp.expert_offload == "off" {
        return Err(fail("engine.expert_offload = off"));
    }
    let k = gpus.len() as u64;
    // Prefer room for 4 full-context sequences so multi-user still works; fall back to 1 when VRAM is tight.
    let seq_kv = per_gpu_seq_kv(spec, inp.context, inp.kv_dtype_bytes, gpus.len());
    let per_gpu_4 = gpus.iter().map(|g| budget(g).saturating_sub(dense + seq_kv * 4)).min().unwrap_or(0);
    let per_gpu_experts = if per_gpu_4 > 0 {
        per_gpu_4
    } else {
        let per_gpu_1 = gpus.iter().map(|g| budget(g).saturating_sub(dense + seq_kv)).min().unwrap_or(0);
        if per_gpu_1 > 0 {
            notes.push("tight VRAM: reserving KV cache for 1 full-context sequence in tiered mode".into());
        }
        per_gpu_1
    };
    if per_gpu_experts == 0 {
        return Err(fail("attention + dense layers alone don't fit each GPU"));
    }
    let vram = (per_gpu_experts * k).min(spec.routed_expert_bytes);
    let host = spec.routed_expert_bytes - vram;
    if host > inp.host_memory_bytes {
        return Err(fail(&format!(
            "needs {:.1} GiB pinned host RAM for cold experts, {:.1} GiB allowed (engine.host_memory_gb)",
            host as f64 / GIB as f64,
            inp.host_memory_bytes as f64 / GIB as f64
        )));
    }
    notes.push("weights exceed VRAM: using tiered expert offload (Strata-style)".into());
    Ok(Strategy::TieredExperts { gpus: gpus.len(), vram_expert_bytes: vram, host_expert_bytes: host })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::*;
    use crate::gpu::ComputeCap;

    fn gpu(i: u32, name: &str, gib: u64, cc: (u32, u32), bw: f64) -> GpuInfo {
        GpuInfo {
            ordinal: i,
            name: name.into(),
            cc: ComputeCap::new(cc.0, cc.1),
            total_bytes: gib * GIB,
            free_bytes: gib * GIB - GIB / 2,
            mem_bw_gbs: bw,
            pcie_gen: 4,
            pcie_width: 16,
        }
    }

    /// NemoChonk Nano at UD-Q8_K_XL: ~58 GB, ~40 GB of it MXFP4 routed experts.
    fn nano() -> ModelSpec {
        let mut layers = vec![];
        for i in 0..40 {
            let attn = i % 5 == 3;
            layers.push(Layer {
                mixer: if attn {
                    Mixer::Attention {
                        kv_heads: 1,
                        head_dim: 256,
                        window: None,
                        sparse_topk: Some(2048),
                        indexer_dim: 128,
                        shares_kv: false,
                    }
                } else {
                    Mixer::Linear { state_bytes: 900_000 }
                },
                ffn: if i % 2 == 1 { Ffn::Moe } else { Ffn::Dense },
            });
        }
        ModelSpec {
            arch: Arch::NemoChonk,
            kind: ModelKind::Chat,
            name: "nano".into(),
            hidden: 3072,
            vocab: 262144,
            n_heads: 16,
            max_context: 1 << 20,
            layers,
            moe: Some(MoeSpec { experts: 512, used: 10, shared: 1 }),
            final_logit_softcap: None,
            weight_bytes: 58 * GIB,
            routed_expert_bytes: 40 * GIB,
            host_table_bytes: 0,
            repack_extra_bytes: 0,
            active_bytes_per_token: 18 * GIB + 40 * GIB * 10 / 512,
            weight_types: vec![],
            below_quality_floor: vec![],
        }
    }

    fn glimmer_q8() -> ModelSpec {
        let layers = (0..52)
            .map(|i| Layer {
                mixer: Mixer::Attention {
                    kv_heads: 2,
                    head_dim: 128,
                    window: if i % 4 != 3 { Some(2048) } else { None },
                    sparse_topk: None,
                    indexer_dim: 0,
                    shares_kv: false,
                },
                ffn: Ffn::Dense,
            })
            .collect();
        ModelSpec {
            arch: Arch::MuseGlimmer,
            kind: ModelKind::Chat,
            name: "glimmer".into(),
            hidden: 6656,
            vocab: 202048,
            n_heads: 32,
            max_context: 1 << 20,
            layers,
            moe: None,
            final_logit_softcap: Some(20.0),
            weight_bytes: 30 * GIB,
            routed_expert_bytes: 0,
            host_table_bytes: 0,
            repack_extra_bytes: 0,
            active_bytes_per_token: 30 * GIB,
            weight_types: vec![],
            below_quality_floor: vec![],
        }
    }

    fn input<'a>(spec: &'a ModelSpec, gpus: &'a [GpuInfo]) -> PlanInput<'a> {
        PlanInput {
            spec,
            gpus,
            memory_fraction: 0.92,
            parallel: "auto",
            expert_offload: "auto",
            host_memory_bytes: 128 * GIB,
            context: 131072,
            kv_dtype_bytes: 2,
            max_seqs: 256,
        }
    }

    #[test]
    fn glimmer_single_l40s_is_dp() {
        let g = vec![gpu(0, "NVIDIA L40S", 48, (8, 9), 864.0), gpu(1, "NVIDIA L40S", 48, (8, 9), 864.0)];
        let s = glimmer_q8();
        let p = plan(&input(&s, &g)).unwrap();
        assert_eq!(p.strategy, Strategy::DataParallel { replicas: 2 });
        assert!(p.est_decode_tps > 15.0 && p.est_decode_tps < 30.0, "{}", p.est_decode_tps);
        assert!(p.seqs_at_4k > 16);
    }

    #[test]
    fn glimmer_on_l4s_needs_tp2() {
        let g: Vec<_> = (0..4).map(|i| gpu(i, "NVIDIA L4", 24, (8, 9), 300.0)).collect();
        let s = glimmer_q8();
        let p = plan(&input(&s, &g)).unwrap();
        assert_eq!(p.strategy, Strategy::TensorParallel { degree: 2 });
    }

    #[test]
    fn glimmer_on_t4s() {
        let g: Vec<_> = (0..4).map(|i| gpu(i, "Tesla T4", 16, (7, 5), 320.0)).collect();
        let s = glimmer_q8();
        let p = plan(&input(&s, &g)).unwrap();
        assert!(matches!(p.strategy, Strategy::TensorParallel { degree: 3 | 4 }), "{:?}", p.strategy);
        assert!(p.notes.iter().any(|n| n.contains("Turing")));
    }

    #[test]
    fn nano_expert_parallel_on_two_l40s() {
        let g = vec![gpu(0, "NVIDIA L40S", 48, (8, 9), 864.0), gpu(1, "NVIDIA L40S", 48, (8, 9), 864.0)];
        let s = nano();
        let p = plan(&input(&s, &g)).unwrap();
        assert_eq!(p.strategy, Strategy::ExpertParallel { degree: 2 });
        // Replicated MQA (kv_heads == 1) + DSA indexer must NOT be divided by TP/EP degree!
        let g8: Vec<_> = (0..8).map(|i| gpu(i, "NVIDIA L40S", 48, (8, 9), 864.0)).collect();
        let mut inp_1m = input(&s, &g8);
        inp_1m.parallel = "tp8";
        inp_1m.context = 1_048_576;
        inp_1m.kv_dtype_bytes = 1;
        let p8 = plan(&inp_1m).unwrap();
        assert_eq!(p8.strategy, Strategy::TensorParallel { degree: 8 });
        let mqa_1m = 8 * 1_048_576 * (2 * 256 + 128);
        assert!(per_gpu_seq_kv(&s, 1_048_576, 1, 8) >= mqa_1m);
        assert!(p8.max_full_context_seqs <= p8.kv_bytes / mqa_1m);
    }

    #[test]
    fn nano_tiered_on_one_l40s() {
        let g = vec![gpu(0, "NVIDIA L40S", 48, (8, 9), 864.0)];
        let s = nano();
        let p = plan(&input(&s, &g)).unwrap();
        assert!(matches!(p.strategy, Strategy::TieredExperts { .. }), "{:?}", p.strategy);
        let mut inp = input(&s, &g);
        inp.expert_offload = "off";
        assert!(plan(&inp).is_err());
    }

    /// Qwen4-35B-A3B-GSQ-RCO-Q3_K: 38.3 GiB on disk, ~22.5 GiB host-resident PLE n-gram + token_embd,
    /// ~13.5 GiB routed experts, ~2.3 GiB dense/attn, 3:1 GDN:QSA over 40 layers.
    fn qwen4_35b_q3k() -> ModelSpec {
        let layers = (0..40)
            .map(|i| Layer {
                mixer: if (i + 1) % 4 == 0 {
                    Mixer::Attention {
                        kv_heads: 2,
                        head_dim: 256,
                        window: None,
                        sparse_topk: Some(2048),
                        indexer_dim: 640,
                        shares_kv: false,
                    }
                } else {
                    Mixer::Linear { state_bytes: 2_195_456 }
                },
                ffn: Ffn::Moe,
            })
            .collect();
        ModelSpec {
            arch: Arch::Qwen4,
            kind: ModelKind::Chat,
            name: "qwen4-35b-a3b-gsq-rco-q3_k".into(),
            hidden: 2048,
            vocab: 248320,
            n_heads: 16,
            max_context: 262_144,
            layers,
            moe: Some(MoeSpec { experts: 256, used: 8, shared: 1 }),
            final_logit_softcap: None,
            weight_bytes: 383 * GIB / 10,
            routed_expert_bytes: 135 * GIB / 10,
            host_table_bytes: 225 * GIB / 10,
            repack_extra_bytes: 0,
            active_bytes_per_token: 23 * GIB / 10 + 135 * GIB / 10 * 8 / 256,
            weight_types: vec!["Q3_K".into(), "BF16".into()],
            below_quality_floor: vec!["Q3_K".into()],
        }
    }

    #[test]
    fn qwen4_35b_q3k_fits_single_24g_and_tiers_on_smaller_gpus() {
        let s = qwen4_35b_q3k();
        // 1x 24 GB A5000: previously rejected with "needs 38.3 GiB but ... offer 19.7 GiB".
        let a5000 = vec![gpu(0, "NVIDIA RTX A5000", 24, (8, 6), 768.0)];
        let mut inp_32k = input(&s, &a5000);
        inp_32k.context = 32_768;
        let p = plan(&inp_32k).unwrap();
        assert_eq!(p.strategy, Strategy::DataParallel { replicas: 1 });
        assert!(p.notes.iter().any(|n| n.contains("host-resident tables")));

        // 1x 24 GB A5000 at full 256k context: tiers cleanly with 1-seq KV fallback.
        let mut inp_256k = input(&s, &a5000);
        inp_256k.context = 262_144;
        let p256 = plan(&inp_256k).unwrap();
        assert!(matches!(p256.strategy, Strategy::TieredExperts { gpus: 1, .. }), "{:?}", p256.strategy);

        // 1x 16 GB and 1x 8 GB GPU at 32k context: TieredExperts, zero env vars.
        let g16 = vec![gpu(0, "NVIDIA RTX 4060 Ti", 16, (8, 9), 288.0)];
        let mut inp16 = input(&s, &g16);
        inp16.context = 32_768;
        let p16 = plan(&inp16).unwrap();
        assert!(matches!(p16.strategy, Strategy::TieredExperts { gpus: 1, .. }), "{:?}", p16.strategy);

        let g8 = vec![gpu(0, "NVIDIA RTX 4060", 8, (8, 9), 272.0)];
        let mut inp8 = input(&s, &g8);
        inp8.context = 32_768;
        let p8 = plan(&inp8).unwrap();
        assert!(matches!(p8.strategy, Strategy::TieredExperts { gpus: 1, .. }), "{:?}", p8.strategy);
    }

    #[test]
    fn frontier_moes_tier_on_constrained_gpus_and_fit_when_large() {
        // MiniMax-M3: 60 MSA sparse attention layers, 3 dense + 57 MoE (128 experts, top-4 + 1 shared).
        let minimax = ModelSpec {
            arch: Arch::MiniMaxM3,
            kind: ModelKind::Chat,
            name: "minimax-m3".into(),
            hidden: 4096,
            vocab: 200_000,
            n_heads: 64,
            max_context: 1_048_576,
            layers: (0..60)
                .map(|i| Layer {
                    mixer: Mixer::Attention {
                        kv_heads: 8,
                        head_dim: 128,
                        window: None,
                        sparse_topk: Some(2048),
                        indexer_dim: 128,
                        shares_kv: false,
                    },
                    ffn: if i < 3 { Ffn::Dense } else { Ffn::Moe },
                })
                .collect(),
            moe: Some(MoeSpec { experts: 128, used: 4, shared: 1 }),
            final_logit_softcap: None,
            weight_bytes: 214 * GIB,
            routed_expert_bytes: 202 * GIB,
            host_table_bytes: 0,
            repack_extra_bytes: 0,
            active_bytes_per_token: 12 * GIB + 202 * GIB * 4 / 128,
            weight_types: vec!["Q4_K".into()],
            below_quality_floor: vec![],
        };
        let a5000_x4: Vec<_> = (0..4).map(|i| gpu(i, "NVIDIA RTX A5000", 24, (8, 6), 768.0)).collect();
        let mut inp = input(&minimax, &a5000_x4);
        inp.context = 32_768;
        inp.host_memory_bytes = 256 * GIB;
        let p = plan(&inp).unwrap();
        assert!(matches!(p.strategy, Strategy::TieredExperts { gpus: 4, .. }), "{:?}", p.strategy);

        // When it fits on a single large GPU -> DataParallel.
        let big = vec![gpu(0, "BIG-320G", 320, (9, 0), 3000.0)];
        let mut inp_big = input(&minimax, &big);
        inp_big.context = 32_768;
        assert_eq!(plan(&inp_big).unwrap().strategy, Strategy::DataParallel { replicas: 1 });

        // GLM-5: 45 layers (34 KDA + 11 DSA MLA), 3 dense + 42 MoE (288 experts, top-8 + 1 shared).
        let glm5 = ModelSpec {
            arch: Arch::Glm5,
            kind: ModelKind::Chat,
            name: "glm5-next".into(),
            hidden: 4096,
            vocab: 151_552,
            n_heads: 32,
            max_context: 1_048_576,
            layers: (0..45)
                .map(|i| Layer {
                    mixer: if (i + 1) % 4 == 0 {
                        Mixer::Attention {
                            kv_heads: 1,
                            head_dim: 288,
                            window: None,
                            sparse_topk: Some(2048),
                            indexer_dim: 128,
                            shares_kv: false,
                        }
                    } else {
                        Mixer::Linear { state_bytes: 2_539_520 }
                    },
                    ffn: if i < 3 { Ffn::Dense } else { Ffn::Moe },
                })
                .collect(),
            moe: Some(MoeSpec { experts: 288, used: 8, shared: 1 }),
            final_logit_softcap: None,
            weight_bytes: 160 * GIB,
            routed_expert_bytes: 146 * GIB,
            host_table_bytes: 0,
            repack_extra_bytes: 0,
            active_bytes_per_token: 14 * GIB + 146 * GIB * 8 / 288,
            weight_types: vec!["Q4_K".into()],
            below_quality_floor: vec![],
        };
        let mut inp = input(&glm5, &a5000_x4);
        inp.context = 32_768;
        inp.host_memory_bytes = 256 * GIB;
        let p = plan(&inp).unwrap();
        assert!(matches!(p.strategy, Strategy::TieredExperts { gpus: 4, .. }), "{:?}", p.strategy);
        let mut inp_big = input(&glm5, &big);
        inp_big.context = 32_768;
        assert_eq!(plan(&inp_big).unwrap().strategy, Strategy::DataParallel { replicas: 1 });
        // Forced TP works cleanly when fitting across GPUs.
        let h200_x2 = [gpu(0, "H200", 141, (9, 0), 4800.0), gpu(1, "H200", 141, (9, 0), 4800.0)];
        let mut inp_tp = input(&glm5, &h200_x2);
        inp_tp.context = 32_768;
        inp_tp.parallel = "tp";
        assert_eq!(plan(&inp_tp).unwrap().strategy, Strategy::TensorParallel { degree: 2 });

        // Hy4-Flash: 42 MLA layers (12 IndexPool + 30 SWA-512), 1 dense + 41 MoE, 63.5B Engram table on host.
        let hy4 = ModelSpec {
            arch: Arch::Hy4,
            kind: ModelKind::Chat,
            name: "hy_v4_flash".into(),
            hidden: 4096,
            vocab: 128_000,
            n_heads: 64,
            max_context: 1_048_576,
            layers: (0..42)
                .map(|i| Layer {
                    mixer: Mixer::Attention {
                        kv_heads: 1,
                        head_dim: 288,
                        window: if i < 12 { None } else { Some(512) },
                        sparse_topk: if i < 12 { Some(2048) } else { None },
                        indexer_dim: if i < 12 { 128 } else { 0 },
                        shares_kv: false,
                    },
                    ffn: if i == 0 { Ffn::Dense } else { Ffn::Moe },
                })
                .collect(),
            moe: Some(MoeSpec { experts: 512, used: 16, shared: 1 }),
            final_logit_softcap: None,
            weight_bytes: 140 * GIB,
            routed_expert_bytes: 70 * GIB,
            host_table_bytes: 60 * GIB,
            repack_extra_bytes: 0,
            active_bytes_per_token: 10 * GIB + 70 * GIB * 16 / 512,
            weight_types: vec!["Q4_K".into()],
            below_quality_floor: vec![],
        };
        let a5000_x2 =
            vec![gpu(0, "NVIDIA RTX A5000", 24, (8, 6), 768.0), gpu(1, "NVIDIA RTX A5000", 24, (8, 6), 768.0)];
        let mut inp = input(&hy4, &a5000_x2);
        inp.context = 32_768;
        let p = plan(&inp).unwrap();
        assert!(matches!(p.strategy, Strategy::TieredExperts { gpus: 2, .. }), "{:?}", p.strategy);
        assert!(p.notes.iter().any(|n| n.contains("host-resident tables")));
        // With Engram excluded from VRAM (80 GiB VRAM weights), fits on a single 96 GiB card as DataParallel.
        let g96 = vec![gpu(0, "RTX PRO 6000", 96, (12, 0), 1800.0)];
        let mut inp_fit = input(&hy4, &g96);
        inp_fit.context = 32_768;
        assert_eq!(plan(&inp_fit).unwrap().strategy, Strategy::DataParallel { replicas: 1 });
    }

    #[test]
    fn deepseek41_flash_1214_auto_places_on_4x_a5000() {
        // Live dsc-llmnode3 case: 202.2 GiB total, 103 GiB host-resident Engram table (`per_layer_token_embd.weight`).
        let dsv41 = ModelSpec {
            arch: Arch::DeepSeek41,
            kind: ModelKind::Chat,
            name: "deepseek-v4.1-flash-1214".into(),
            hidden: 4096,
            vocab: 129_280,
            n_heads: 32,
            max_context: 131_072,
            layers: (0..40)
                .map(|i| Layer {
                    mixer: Mixer::Attention {
                        kv_heads: 1,
                        head_dim: 512,
                        window: None,
                        sparse_topk: None,
                        indexer_dim: 0,
                        shares_kv: false,
                    },
                    ffn: if i < 2 { Ffn::Dense } else { Ffn::Moe },
                })
                .collect(),
            moe: Some(MoeSpec { experts: 256, used: 8, shared: 1 }),
            final_logit_softcap: None,
            weight_bytes: 2022 * GIB / 10,
            routed_expert_bytes: 85 * GIB,
            host_table_bytes: 103 * GIB,
            repack_extra_bytes: 0,
            active_bytes_per_token: 142 * GIB / 10 + 85 * GIB * 8 / 256,
            weight_types: vec!["Q4_K".into()],
            below_quality_floor: vec![],
        };
        let a5000_x4: Vec<_> = (0..4).map(|i| gpu(i, "NVIDIA RTX A5000", 24, (8, 6), 768.0)).collect();
        let mut inp = input(&dsv41, &a5000_x4);
        inp.context = 32_768;
        inp.host_memory_bytes = 224 * GIB;
        let p = plan(&inp).unwrap();
        assert!(matches!(p.strategy, Strategy::TieredExperts { gpus: 4, .. }), "{:?}", p.strategy);
        assert!(p.notes.iter().any(|n| n.contains("host-resident tables")));
    }

    #[test]
    fn ling32_iq2xxs_repack_expansion_auto_picks_ep4_on_4x_a5000() {
        // Without repack_extra_bytes, ~45 GiB raw weights might look like it fits 2× EP=2 replicas.
        // With IQ2_XXS -> IQ2P3 repack (+~15 GiB), planner must pick single EP=4 replica for full VRAM residency.
        let ling = ModelSpec {
            arch: Arch::Ling,
            kind: ModelKind::Chat,
            name: "ling-3.2-air-iq2_xxs".into(),
            hidden: 4096,
            vocab: 157_184,
            n_heads: 32,
            max_context: 131_072,
            layers: (0..40)
                .map(|i| Layer {
                    mixer: if (i + 1) % 4 == 0 {
                        Mixer::Attention {
                            kv_heads: 1,
                            head_dim: 512,
                            window: None,
                            sparse_topk: None,
                            indexer_dim: 0,
                            shares_kv: false,
                        }
                    } else {
                        Mixer::Linear { state_bytes: 4 * 1024 * 1024 }
                    },
                    ffn: if i < 2 { Ffn::Dense } else { Ffn::Moe },
                })
                .collect(),
            moe: Some(MoeSpec { experts: 256, used: 8, shared: 1 }),
            final_logit_softcap: None,
            weight_bytes: 36 * GIB,
            routed_expert_bytes: 25 * GIB,
            host_table_bytes: 0,
            repack_extra_bytes: crate::w4w8::i8tc_repack_bytes(tllm_gguf::GgmlType::IQ2XXS, 25 * GIB) - 25 * GIB,
            active_bytes_per_token: 11 * GIB + 25 * GIB * 8 / 256,
            weight_types: vec!["IQ2_XXS".into()],
            below_quality_floor: vec!["IQ2_XXS".into()],
        };
        let a5000_x4: Vec<_> = (0..4).map(|i| gpu(i, "NVIDIA RTX A5000", 24, (8, 6), 768.0)).collect();
        let mut inp = input(&ling, &a5000_x4);
        inp.context = 32_768;
        let p = plan(&inp).unwrap();
        assert_eq!(p.strategy, Strategy::ExpertParallel { degree: 4 }, "{:?} notes={:?}", p.strategy, p.notes);
        assert!(p.notes.iter().any(|n| n.contains("repack")), "notes={:?}", p.notes);
    }

    #[test]
    fn no_gpu() {
        let s = nano();
        assert!(matches!(plan(&input(&s, &[])), Err(PlanError::NoGpu)));
        let volta = vec![gpu(0, "V100", 32, (7, 0), 900.0)];
        assert!(matches!(plan(&input(&s, &volta)), Err(PlanError::NoGpu)));
    }
}
