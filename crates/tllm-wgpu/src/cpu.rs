//! Multi-threaded pure-Rust GGUF CPU backend + Strata/LocalMaxxer tiered memory planner.
//!
//! Reuses `tllm_core::ops` and zero-copy `tllm_gguf::Gguf` mmaps so consumer desktops
//! (4–16 GB VRAM, 8–64 GB RAM) can run dense and MoE GGUF models without ever OOMing.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use half::f16;
use serde::{Deserialize, Serialize};
use tllm_core::arch::{Arch, ModelKind};
use tllm_core::engine::{Backend, BackendInfo, ForwardItem};
use tllm_core::kv::SeqId;
use tllm_core::ops::{dequant_gguf_row, rms_norm, silu, softcap, squared_relu_clamped};
use tllm_gguf::{GgmlType, Gguf, Value};

/// Strata / LocalMaxxer tiered memory budget for Desktop Mode.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TieredBudget {
    /// Maximum bytes of weights placed into GPU `wgpu::Buffer` storage memory (`0` = CPU only).
    pub vram_bytes: u64,
    /// Maximum bytes of weights copied into owned host RAM (faster than cold page-faulted mmap).
    pub ram_bytes: u64,
    /// Allow cold layers & cold MoE experts to stream directly from zero-copy `memmap2` GGUF slices.
    pub allow_mmap_stream: bool,
}

impl Default for TieredBudget {
    fn default() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self { vram_bytes: 0, ram_bytes: 16 * GIB, allow_mmap_stream: true }
    }
}

/// Memory residency tier assigned to each tensor (or expert slice).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    GpuVram,
    HostRam,
    MmapStream,
}

/// Placement record for one tensor in a [`TieredPlan`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorPlacement {
    pub name: String,
    pub tier: Tier,
    pub bytes: u64,
    pub priority: u8,
}

/// Output of [`plan_tiered_placement`]: describes where every tensor & MoE expert slice lives.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TieredPlan {
    pub vram_used: u64,
    pub ram_used: u64,
    pub mmap_bytes: u64,
    pub placements: HashMap<String, Tier>,
    /// Number of leading routed experts per MoE layer placed in GPU VRAM.
    pub vram_experts_per_layer: HashMap<usize, usize>,
    /// Number of additional routed experts per MoE layer cached in host RAM (rest stream via mmap).
    pub ram_experts_per_layer: HashMap<usize, usize>,
    pub summary: Vec<TensorPlacement>,
}

impl TieredPlan {
    pub fn tier_of(&self, name: &str) -> Tier {
        self.placements.get(name).copied().unwrap_or(Tier::MmapStream)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    RmsNorm,
    LayerNorm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActKind {
    Silu,
    GeluTanh,
    SqRelu,
}

/// Architecture metadata extracted from GGUF headers (supports dense, MoE, MLA, and encoder GGUFs).
#[derive(Debug, Clone)]
pub struct DesktopModelConfig {
    pub arch_raw: String,
    pub arch: Arch,
    pub kind: ModelKind,
    pub hidden: usize,
    pub n_layers: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub v_head_dim: usize,
    pub rope_dim: usize,
    pub rope_neox: bool,
    pub rope_base: f64,
    pub rope_base_swa: f64,
    pub n_ff: usize,
    pub vocab: usize,
    pub max_context: usize,
    pub eps: f32,
    pub norm_kind: NormKind,
    pub act_kind: ActKind,
    pub scale_embd_sqrt: bool,
    pub attn_scale: f32,
    pub attn_softcap: f32,
    pub final_softcap: f32,
    pub logit_scale: f32,
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_norm_weights: bool,
    pub moe_sigmoid: bool,
    pub pooling_type: u32,
    pub eos_token_id: u32,
}

impl DesktopModelConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch_str = g.architecture().unwrap_or("llama");
        let arch = Arch::from_name(arch_str);
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let b = |k: &str| g.arch_key(k).and_then(Value::as_bool);

        let n_layers = u("block_count").context("missing block_count")? as usize;
        let hidden = u("embedding_length").context("missing embedding_length")? as usize;
        let n_q_heads = u("attention.head_count").context("missing attention.head_count")? as usize;
        let mut n_kv_heads = g
            .arch_key("attention.head_count_kv")
            .and_then(|v| match v {
                Value::Array(a) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0),
                o => o.as_u64(),
            })
            .unwrap_or(n_q_heads as u64) as usize;
        if n_kv_heads == 0 {
            n_kv_heads = n_q_heads.max(1);
        }
        let head_dim = u("attention.key_length").map(|x| x as usize).unwrap_or_else(|| hidden / n_q_heads.max(1));
        let v_head_dim = u("attention.value_length").map(|x| x as usize).unwrap_or(head_dim);
        let rope_dim = u("rope.dimension_count").map(|x| x as usize).unwrap_or(head_dim).min(head_dim);
        if arch == Arch::DeepSeek2 && g.has_tensor("blk.0.attn_kv_a_mqa.weight") {
            n_kv_heads = n_q_heads;
        }

        let rope_neox = matches!(
            arch_str,
            "qwen"
                | "qwen2"
                | "qwen3"
                | "qwen2moe"
                | "qwen3moe"
                | "phi2"
                | "phi3"
                | "phi4"
                | "gemma"
                | "gemma2"
                | "gemma3"
                | "gemma4"
                | "starcoder2"
                | "falcon3"
                | "olmo2"
                | "lfm2"
                | "nomic-bert"
        );
        let default_rope_base = match arch_str {
            "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "lfm2" | "mistral-contrastive" | "mistral_contrastive" => {
                1_000_000.0
            }
            _ => 10_000.0,
        };
        let rope_base = f("rope.freq_base").unwrap_or(default_rope_base);
        let rope_base_swa = f("rope.freq_base_swa").unwrap_or(rope_base);

        let n_ff = g
            .arch_key("feed_forward_length")
            .and_then(|v| match v {
                Value::Array(a) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0),
                o => o.as_u64(),
            })
            .unwrap_or((hidden * 4) as u64) as usize;

        let vocab = u("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64))
            .context("missing vocab_size")? as usize;

        let max_context = u("context_length").unwrap_or(8192) as usize;
        let is_layernorm = g.arch_key("attention.layer_norm_epsilon").is_some()
            && g.arch_key("attention.layer_norm_rms_epsilon").is_none();
        let norm_kind = if is_layernorm { NormKind::LayerNorm } else { NormKind::RmsNorm };
        let eps =
            f("attention.layer_norm_rms_epsilon").or_else(|| f("attention.layer_norm_epsilon")).unwrap_or(1e-5) as f32;

        let act_kind = match arch_str {
            "gemma" | "gemma2" | "gemma3" | "gemma4" | "starcoder2" | "bert" | "jina-bert-v2" | "bge" | "phi2" => {
                ActKind::GeluTanh
            }
            "nemochonk" => ActKind::SqRelu,
            _ => ActKind::Silu,
        };

        let scale_embd_sqrt = matches!(arch, Arch::Gemma | Arch::Gemma4);
        let attn_scale = f("attention.scale").map(|x| x as f32).unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
        let attn_softcap = f("attn_logit_softcapping").unwrap_or(0.0) as f32;
        let final_softcap = f("final_logit_softcapping").unwrap_or(0.0) as f32;
        let logit_scale = f("logit_scale").unwrap_or(1.0) as f32;

        let sliding_window = u("attention.sliding_window").unwrap_or(0) as usize;
        let is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => (0..n_layers)
                .map(|il| {
                    if sliding_window == 0 {
                        false
                    } else if arch_str == "gemma2" {
                        il % 2 == 0
                    } else if arch_str == "gemma3" {
                        (il + 1) % 6 != 0
                    } else {
                        true
                    }
                })
                .collect(),
        };

        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let n_experts_used = u("expert_used_count").unwrap_or(0) as usize;
        let moe_norm_weights = b("expert_weights_norm").unwrap_or(true);
        let moe_sigmoid = u("expert_gating_func").unwrap_or(1) == 2 || arch == Arch::NemoChonk;
        let pooling_type = u("pooling_type").unwrap_or(1) as u32;
        let eos_token_id = g.get_u64("tokenizer.ggml.eos_token_id").unwrap_or(2) as u32;
        let kind = if matches!(arch, Arch::GgufEmbed | Arch::MistralContrastive) {
            ModelKind::Embedding
        } else {
            ModelKind::Chat
        };

        Ok(Self {
            arch_raw: arch_str.to_string(),
            arch,
            kind,
            hidden,
            n_layers,
            n_q_heads,
            n_kv_heads,
            head_dim,
            v_head_dim,
            rope_dim,
            rope_neox,
            rope_base,
            rope_base_swa,
            n_ff,
            vocab,
            max_context,
            eps,
            norm_kind,
            act_kind,
            scale_embd_sqrt,
            attn_scale,
            attn_softcap,
            final_softcap,
            logit_scale,
            sliding_window,
            is_swa,
            n_experts,
            n_experts_used,
            moe_norm_weights,
            moe_sigmoid,
            pooling_type,
            eos_token_id,
        })
    }
}

fn parse_block_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

/// Assign a Strata/LocalMaxxer placement priority (`0` = hottest, `4` = coldest).
fn tensor_priority(name: &str) -> u8 {
    if name.contains("norm")
        || name.ends_with(".bias")
        || name == "output.weight"
        || name == "text_projection.weight"
        || name.contains("ffn_gate_inp")
        || name.contains("shexp")
    {
        0
    } else if name.contains("attn_") {
        1
    } else if name.contains("_exps") {
        4
    } else if name.contains("ffn_") {
        2
    } else {
        // Embeddings (`token_embd.weight`, `position_embd.weight`, etc.): cheap row gather from RAM/mmap.
        3
    }
}

/// Plan Strata/LocalMaxxer tiered residency across GPU VRAM, host RAM, and zero-copy GGUF mmap.
///
/// Guarantees hot dense projections (`norms`, `lm_head`, `routers`, `shared experts`, `attention`)
/// get GPU VRAM first, followed by dense FFN layers in order, followed by as many routed MoE experts
/// per layer as fit — overflowing cold layers/experts into host RAM and zero-copy mmap without OOM.
pub fn plan_tiered_placement(
    g: &Gguf,
    cfg: &DesktopModelConfig,
    budget: TieredBudget,
    max_single_gpu_buffer: u64,
) -> Result<TieredPlan> {
    let mut vram_used = 0u64;
    let mut ram_used = 0u64;
    let mut mmap_bytes = 0u64;
    let mut placements = HashMap::with_capacity(g.tensors.len());
    let mut summary = Vec::with_capacity(g.tensors.len());

    // Separate non-MoE-expert tensors from 3D routed expert banks (`*_exps.weight`).
    let mut regular: Vec<(u8, usize, String, u64, GgmlType)> = Vec::new();
    let mut moe_layers: HashMap<usize, Vec<(String, u64, usize)>> = HashMap::new();

    for t in &g.tensors {
        let bytes = t.n_bytes() as u64;
        if t.name.contains("_exps") && t.dims.len() >= 3 {
            let layer = parse_block_index(&t.name).unwrap_or(0);
            let n_exp = t.dims[2] as usize;
            moe_layers.entry(layer).or_default().push((t.name.clone(), bytes, n_exp));
        } else {
            let prio = tensor_priority(&t.name);
            let layer = parse_block_index(&t.name).unwrap_or(usize::MAX);
            regular.push((prio, layer, t.name.clone(), bytes, t.ty));
        }
    }

    // Sort by (priority, layer_index, name) so hot layers & shared structures always win VRAM.
    regular.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    for (prio, _layer, name, bytes, ty) in regular {
        let gpu_eligible =
            budget.vram_bytes > 0 && bytes <= max_single_gpu_buffer && crate::shaders::has_wgsl_matvec(ty) && prio <= 2; // Keep token embeddings in RAM/mmap unless small; hot matmuls get VRAM first.
        let tier = if gpu_eligible && vram_used.saturating_add(bytes) <= budget.vram_bytes {
            vram_used += bytes;
            Tier::GpuVram
        } else if ram_used.saturating_add(bytes) <= budget.ram_bytes {
            ram_used += bytes;
            Tier::HostRam
        } else if budget.allow_mmap_stream {
            mmap_bytes += bytes;
            Tier::MmapStream
        } else {
            bail!(
                "tensor '{name}' ({bytes} B) exceeds VRAM ({}) + RAM ({}) budget and mmap streaming is disabled",
                budget.vram_bytes,
                budget.ram_bytes
            );
        };
        placements.insert(name.clone(), tier);
        summary.push(TensorPlacement { name, tier, bytes, priority: prio });
    }

    // Now allocate remaining VRAM -> RAM -> mmap evenly across MoE layers (expert-level slicing!).
    let mut vram_experts_per_layer = HashMap::new();
    let mut ram_experts_per_layer = HashMap::new();
    if !moe_layers.is_empty() {
        let mut layer_ids: Vec<usize> = moe_layers.keys().copied().collect();
        layer_ids.sort_unstable();
        let n_moe_layers = layer_ids.len() as u64;
        let rem_vram = budget.vram_bytes.saturating_sub(vram_used);
        let rem_ram = budget.ram_bytes.saturating_sub(ram_used);
        let per_layer_vram = rem_vram / n_moe_layers.max(1);
        let per_layer_ram = rem_ram / n_moe_layers.max(1);

        for lid in layer_ids {
            let tensors = &moe_layers[&lid];
            let n_exp = tensors.first().map(|x| x.2).unwrap_or(cfg.n_experts.max(1)).max(1);
            let total_layer_exp_bytes: u64 = tensors.iter().map(|x| x.1).sum();
            let bytes_per_exp = (total_layer_exp_bytes / n_exp as u64).max(1);

            let vram_exps = if budget.vram_bytes > 0 {
                let all_gpu_ok = tensors.iter().all(|(nm, b, ne)| {
                    let per = b / (*ne as u64).max(1);
                    g.tensor(nm).is_ok_and(|ti| crate::shaders::has_wgsl_matvec(ti.ty)) && per <= max_single_gpu_buffer
                });
                if all_gpu_ok {
                    ((per_layer_vram / bytes_per_exp) as usize).min(n_exp)
                } else {
                    0
                }
            } else {
                0
            };
            let after_vram = n_exp - vram_exps;
            let ram_exps = ((per_layer_ram / bytes_per_exp) as usize).min(after_vram);
            let mmap_exps = after_vram - ram_exps;
            if mmap_exps > 0 && !budget.allow_mmap_stream {
                bail!(
                    "MoE layer {lid} needs {mmap_exps} cold experts streamed from mmap, but mmap streaming is disabled"
                );
            }

            vram_used += (vram_exps as u64) * bytes_per_exp;
            ram_used += (ram_exps as u64) * bytes_per_exp;
            mmap_bytes += (mmap_exps as u64) * bytes_per_exp;

            vram_experts_per_layer.insert(lid, vram_exps);
            ram_experts_per_layer.insert(lid, ram_exps);

            let dominant_tier = if vram_exps == n_exp {
                Tier::GpuVram
            } else if vram_exps + ram_exps == n_exp {
                Tier::HostRam
            } else {
                Tier::MmapStream
            };
            for (nm, bytes, _) in tensors {
                placements.insert(nm.clone(), dominant_tier);
                summary.push(TensorPlacement { name: nm.clone(), tier: dominant_tier, bytes: *bytes, priority: 4 });
            }
        }
    }

    Ok(TieredPlan {
        vram_used,
        ram_used,
        mmap_bytes,
        placements,
        vram_experts_per_layer,
        ram_experts_per_layer,
        summary,
    })
}

/// Optional compute accelerator hook implemented by `WgpuBackend` to offload hot ops to Metal/Vulkan/DX12.
pub(crate) trait ComputeAccel {
    /// Attempt a GPU matmul for tensor `name`. Returns `Ok(Some(out))` when executed on GPU,
    /// or `Ok(None)` to seamlessly fall back to multi-threaded CPU execution.
    fn try_matmul(
        &self,
        _name: &str,
        _x: &[f32],
        _n_in: usize,
        _n_out: usize,
        _n_rows: usize,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Attempt a GPU matmul for a single hot MoE expert `(tensor_name, expert_idx)`.
    fn try_expert_matmul(
        &self,
        _name: &str,
        _expert_idx: usize,
        _x: &[f32],
        _n_in: usize,
        _n_out: usize,
        _n_rows: usize,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    fn try_rms_norm(&self, _x: &[f32], _w: &[f32], _n_rows: usize, _dim: usize, _eps: f32) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    fn try_gated_act_mul(&self, _gate: &[f32], _up: &[f32], _use_gelu: bool) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_rope(
        &self,
        _data: &[f32],
        _cos: &[f32],
        _sin: &[f32],
        _n_tokens: usize,
        _n_heads: usize,
        _head_dim: usize,
        _rope_dim: usize,
        _neox: bool,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
}

struct CpuOnlyAccel;
impl ComputeAccel for CpuOnlyAccel {}

/// 2D GGUF weight stored either in owned host RAM or borrowed zero-copy from the `Gguf` mmap.
#[derive(Debug)]
pub(crate) struct HostWeight {
    pub name: String,
    pub ty: GgmlType,
    pub n_in: usize,
    pub n_out: usize,
    pub row_bytes: usize,
    pub ram: Option<Vec<u8>>,
}

impl HostWeight {
    fn load(g: &Gguf, name: &str, plan: &TieredPlan) -> Result<Self> {
        let t = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
        let n_in = *t.dims.first().context("0-d weight")? as usize;
        let n_out = t.dims.get(1).copied().unwrap_or(1) as usize;
        let row_bytes = t.ty.bytes_for(n_in as u64);
        let ram = match plan.tier_of(name) {
            Tier::HostRam => Some(g.tensor_bytes(t)?.to_vec()),
            Tier::GpuVram | Tier::MmapStream => None,
        };
        Ok(Self { name: name.to_string(), ty: t.ty, n_in, n_out, row_bytes, ram })
    }

    fn bytes<'a>(&'a self, g: &'a Gguf) -> Result<&'a [u8]> {
        if let Some(buf) = &self.ram {
            Ok(buf.as_slice())
        } else {
            let t = g.tensor(&self.name)?;
            Ok(g.tensor_bytes(t)?)
        }
    }

    fn gather_row(&self, g: &Gguf, row_idx: usize, out: &mut [f32]) -> Result<()> {
        let data = self.bytes(g)?;
        let start = row_idx * self.row_bytes;
        let end = start + self.row_bytes;
        if end > data.len() {
            bail!("row {row_idx} out of bounds for {}", self.name);
        }
        dequant_gguf_row(self.ty, &data[start..end], out)
    }

    fn matmul(
        &self,
        g: &Gguf,
        accel: &dyn ComputeAccel,
        x: &[f32],
        n_rows: usize,
        n_threads: usize,
    ) -> Result<Vec<f32>> {
        if let Some(gpu_out) = accel.try_matmul(&self.name, x, self.n_in, self.n_out, n_rows)? {
            return Ok(gpu_out);
        }
        let data = self.bytes(g)?;
        matmul_cpu_mt(self.ty, data, self.n_in, self.n_out, self.row_bytes, x, n_rows, n_threads)
    }
}

/// 3D MoE expert bank `[n_in, n_out, n_experts]` with partial host-RAM caching + zero-copy mmap overflow.
#[derive(Debug)]
struct HostExpertBank {
    name: String,
    ty: GgmlType,
    n_in: usize,
    n_out: usize,
    n_experts: usize,
    row_bytes: usize,
    expert_bytes: usize,
    /// Optional RAM-cached experts keyed by expert index.
    ram_experts: HashMap<usize, Vec<u8>>,
}

impl HostExpertBank {
    fn load(g: &Gguf, name: &str, vram_exps: usize, ram_exps: usize) -> Result<Self> {
        let t = g.tensor(name).with_context(|| format!("missing expert tensor {name}"))?;
        let n_in = *t.dims.first().context("0-d expert")? as usize;
        let n_out = *t.dims.get(1).context("1-d expert")? as usize;
        let n_experts = t.dims.get(2).copied().unwrap_or(1) as usize;
        let row_bytes = t.ty.bytes_for(n_in as u64);
        let expert_bytes = row_bytes * n_out;
        let full = g.tensor_bytes(t)?;
        let mut ram_experts = HashMap::new();
        let ram_end = (vram_exps + ram_exps).min(n_experts);
        for e in vram_exps..ram_end {
            let s = e * expert_bytes;
            ram_experts.insert(e, full[s..s + expert_bytes].to_vec());
        }
        Ok(Self { name: name.to_string(), ty: t.ty, n_in, n_out, n_experts, row_bytes, expert_bytes, ram_experts })
    }

    fn matmul_expert(
        &self,
        g: &Gguf,
        accel: &dyn ComputeAccel,
        expert_idx: usize,
        x: &[f32],
        n_rows: usize,
        n_threads: usize,
    ) -> Result<Vec<f32>> {
        if expert_idx >= self.n_experts {
            bail!("expert index {expert_idx} >= {} for {}", self.n_experts, self.name);
        }
        if let Some(gpu_out) = accel.try_expert_matmul(&self.name, expert_idx, x, self.n_in, self.n_out, n_rows)? {
            return Ok(gpu_out);
        }
        let slice = if let Some(buf) = self.ram_experts.get(&expert_idx) {
            buf.as_slice()
        } else {
            let t = g.tensor(&self.name)?;
            let full = g.tensor_bytes(t)?;
            let s = expert_idx * self.expert_bytes;
            &full[s..s + self.expert_bytes]
        };
        matmul_cpu_mt(self.ty, slice, self.n_in, self.n_out, self.row_bytes, x, n_rows, n_threads)
    }
}

/// Fast SIMD-friendly single-row dot product for common GGUF types, with universal fallback via `dequant_gguf_row`.
#[inline]
fn dot_gguf_row(ty: GgmlType, row_bytes: &[u8], x: &[f32], scratch: &mut [f32]) -> Result<f32> {
    match ty {
        GgmlType::F32 => {
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let (chunks, rem) = row_bytes.as_chunks::<16>();
            for (i, c) in chunks.iter().enumerate() {
                let base = i * 4;
                acc0 += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * x[base];
                acc1 += f32::from_le_bytes([c[4], c[5], c[6], c[7]]) * x[base + 1];
                acc2 += f32::from_le_bytes([c[8], c[9], c[10], c[11]]) * x[base + 2];
                acc3 += f32::from_le_bytes([c[12], c[13], c[14], c[15]]) * x[base + 3];
            }
            let tail_base = chunks.len() * 4;
            let mut tail = 0.0f32;
            for (j, c) in rem.as_chunks::<4>().0.iter().enumerate() {
                tail += f32::from_le_bytes(*c) * x[tail_base + j];
            }
            Ok((acc0 + acc1) + (acc2 + acc3) + tail)
        }
        GgmlType::F16 => {
            let mut acc = 0.0f32;
            for (c, &xv) in row_bytes.as_chunks::<2>().0.iter().zip(x) {
                acc += f16::from_le_bytes(*c).to_f32() * xv;
            }
            Ok(acc)
        }
        GgmlType::Q8_0 => {
            let mut acc = 0.0f32;
            for (b, xc) in row_bytes.as_chunks::<34>().0.iter().zip(x.as_chunks::<32>().0) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let mut bsum = 0.0f32;
                for j in 0..32 {
                    bsum += (b[2 + j] as i8 as f32) * xc[j];
                }
                acc += d * bsum;
            }
            Ok(acc)
        }
        _ => {
            dequant_gguf_row(ty, row_bytes, scratch)?;
            let mut acc = 0.0f32;
            for (&w, &xv) in scratch.iter().zip(x) {
                acc += w * xv;
            }
            Ok(acc)
        }
    }
}

/// Multi-threaded pure-Rust matrix multiply `out[r, o] = dot(w[o, :], x[r, :])` using `std::thread::scope`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_cpu_mt(
    ty: GgmlType,
    w_bytes: &[u8],
    n_in: usize,
    n_out: usize,
    row_bytes: usize,
    x: &[f32],
    n_rows: usize,
    n_threads: usize,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n_rows * n_out];
    let threads = n_threads.max(1).min(n_out.max(1));
    // Avoid thread-spawn overhead on tiny matrices.
    if threads == 1 || n_out * n_in < 16_384 {
        let mut scratch = vec![0.0f32; n_in];
        for r in 0..n_rows {
            let xr = &x[r * n_in..(r + 1) * n_in];
            let or = &mut out[r * n_out..(r + 1) * n_out];
            for o in 0..n_out {
                let wb = &w_bytes[o * row_bytes..(o + 1) * row_bytes];
                or[o] = dot_gguf_row(ty, wb, xr, &mut scratch)?;
            }
        }
        return Ok(out);
    }

    // Parallelize output rows per token row (or split across n_out chunks for single-row decode).
    let chunk_out = n_out.div_ceil(threads);
    let mut err: Option<anyhow::Error> = None;
    for r in 0..n_rows {
        let xr = &x[r * n_in..(r + 1) * n_in];
        let or = &mut out[r * n_out..(r + 1) * n_out];
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (ci, out_chunk) in or.chunks_mut(chunk_out).enumerate() {
                let o_start = ci * chunk_out;
                handles.push(s.spawn(move || -> Result<()> {
                    let mut scratch = vec![0.0f32; n_in];
                    for (local_o, dst) in out_chunk.iter_mut().enumerate() {
                        let o = o_start + local_o;
                        let wb = &w_bytes[o * row_bytes..(o + 1) * row_bytes];
                        *dst = dot_gguf_row(ty, wb, xr, &mut scratch)?;
                    }
                    Ok(())
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("worker panicked")))).collect()
        });
        for res in results {
            if let Err(e) = res {
                err = Some(e);
                break;
            }
        }
        if let Some(e) = err {
            return Err(e);
        }
    }
    Ok(out)
}

fn load_f32_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    let n = t.n_elements() as usize;
    let mut out = vec![0.0f32; n];
    dequant_gguf_row(t.ty, g.tensor_bytes(t)?, &mut out)?;
    Ok(out)
}

fn load_opt_f32_vec(g: &Gguf, name: &str) -> Result<Option<Vec<f32>>> {
    if !g.has_tensor(name) {
        return Ok(None);
    }
    Ok(Some(load_f32_vec(g, name)?))
}

enum QkvProj {
    Separate {
        wq: HostWeight,
        wk: HostWeight,
        wv: HostWeight,
        bq: Option<Vec<f32>>,
        bk: Option<Vec<f32>>,
        bv: Option<Vec<f32>>,
    },
    Fused {
        wqkv: HostWeight,
        bqkv: Option<Vec<f32>>,
    },
    Mla {
        q_direct: Option<HostWeight>,
        q_lora: Option<(HostWeight, Vec<f32>, HostWeight)>,
        wkv_a_mqa: HostWeight,
        kv_a_norm: Vec<f32>,
        wkv_b: HostWeight,
        kv_lora_rank: usize,
        qk_nope_dim: usize,
    },
}

#[allow(clippy::large_enum_variant)]
enum FfnProj {
    Dense {
        gate: Option<HostWeight>,
        up: HostWeight,
        down: HostWeight,
        b_up: Option<Vec<f32>>,
        b_down: Option<Vec<f32>>,
        fused_gate_up: bool,
    },
    Moe {
        router: HostWeight,
        router_bias: Option<Vec<f32>>,
        n_experts: usize,
        gate_exps: Option<HostExpertBank>,
        up_exps: HostExpertBank,
        down_exps: HostExpertBank,
        shared: Option<(HostWeight, HostWeight, HostWeight, Option<HostWeight>)>,
    },
}

struct DesktopLayer {
    has_pre_attn_norm: bool,
    attn_norm_w: Vec<f32>,
    attn_norm_b: Option<Vec<f32>>,
    qkv: QkvProj,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wo: HostWeight,
    bo: Option<Vec<f32>>,
    post_attn_norm_w: Option<Vec<f32>>,
    post_attn_norm_b: Option<Vec<f32>>,
    ffn_norm_w: Option<Vec<f32>>,
    ffn_norm_b: Option<Vec<f32>>,
    ffn: FfnProj,
    post_ffn_norm_w: Option<Vec<f32>>,
    post_ffn_norm_b: Option<Vec<f32>>,
}

/// Per-sequence KV cache stored as contiguous per-layer `[seq_len * kv_dim]` f32 vectors.
#[derive(Debug, Default)]
struct SeqKvCache {
    /// `k[layer]` and `v[layer]` hold `len * kv_dim` floats.
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl SeqKvCache {
    fn new(n_layers: usize) -> Self {
        Self { k: vec![Vec::new(); n_layers], v: vec![Vec::new(); n_layers], len: 0 }
    }

    fn truncate(&mut self, new_len: usize, kv_dim: usize) {
        if new_len < self.len {
            self.len = new_len;
            let keep = new_len * kv_dim;
            for lk in &mut self.k {
                lk.truncate(keep);
            }
            for lv in &mut self.v {
                lv.truncate(keep);
            }
        }
    }
}

/// Multi-threaded pure-Rust GGUF CPU backend with Strata/LocalMaxxer tiered RAM + mmap support.
pub struct CpuGgufBackend {
    pub(crate) gguf: Arc<Gguf>,
    pub(crate) cfg: DesktopModelConfig,
    pub(crate) plan: TieredPlan,
    token_embd: HostWeight,
    pos_embd: Option<HostWeight>,
    embd_norm_w: Option<Vec<f32>>,
    embd_norm_b: Option<Vec<f32>>,
    layers: Vec<DesktopLayer>,
    output_norm_w: Option<Vec<f32>>,
    output_norm_b: Option<Vec<f32>>,
    output: Option<HostWeight>,
    rope_freqs: Option<Vec<f32>>,
    kv_caches: HashMap<SeqId, SeqKvCache>,
    n_threads: usize,
    num_kv_blocks: usize,
    block_size: usize,
}

impl CpuGgufBackend {
    /// Load a GGUF model for pure-Rust multi-threaded CPU execution under `budget`.
    pub fn load(path: &Path, budget: TieredBudget) -> Result<Self> {
        let gguf = Arc::new(Gguf::open(path).with_context(|| format!("open GGUF {}", path.display()))?);
        let cfg = DesktopModelConfig::from_gguf(&gguf)?;
        // CPU-only backend places 0 bytes in GPU VRAM.
        let cpu_budget =
            TieredBudget { vram_bytes: 0, ram_bytes: budget.ram_bytes, allow_mmap_stream: budget.allow_mmap_stream };
        let plan = plan_tiered_placement(&gguf, &cfg, cpu_budget, 0)?;
        Self::from_parts(gguf, cfg, plan)
    }

    pub(crate) fn from_parts(gguf: Arc<Gguf>, cfg: DesktopModelConfig, plan: TieredPlan) -> Result<Self> {
        let token_embd = HostWeight::load(&gguf, "token_embd.weight", &plan)?;
        let pos_embd = gguf
            .has_tensor("position_embd.weight")
            .then(|| HostWeight::load(&gguf, "position_embd.weight", &plan))
            .transpose()?;
        let embd_norm_w = load_opt_f32_vec(&gguf, "token_embd_norm.weight")?;
        let embd_norm_b = load_opt_f32_vec(&gguf, "token_embd_norm.bias")?;
        let rope_freqs = load_opt_f32_vec(&gguf, "rope_freqs.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let has_pre_attn_norm = gguf.has_tensor(&format!("{p}.attn_norm.weight"));
            let attn_norm_w = load_opt_f32_vec(&gguf, &format!("{p}.attn_norm.weight"))?
                .or(load_opt_f32_vec(&gguf, &format!("{p}.attn_output_norm.weight"))?)
                .with_context(|| format!("missing attn norm weight on layer {i}"))?;
            let attn_norm_b = load_opt_f32_vec(&gguf, &format!("{p}.attn_norm.bias"))?;

            let qkv = if gguf.has_tensor(&format!("{p}.attn_kv_a_mqa.weight")) {
                let wkv_a_mqa = HostWeight::load(&gguf, &format!("{p}.attn_kv_a_mqa.weight"), &plan)?;
                let kv_a_norm = load_f32_vec(&gguf, &format!("{p}.attn_kv_a_norm.weight"))?;
                let wkv_b = HostWeight::load(&gguf, &format!("{p}.attn_kv_b.weight"), &plan)?;
                let kv_lora_rank = wkv_b.n_in;
                let qk_nope_dim = cfg.head_dim.saturating_sub(cfg.rope_dim);
                let (q_direct, q_lora) = if gguf.has_tensor(&format!("{p}.attn_q_a.weight")) {
                    let qa = HostWeight::load(&gguf, &format!("{p}.attn_q_a.weight"), &plan)?;
                    let qan = load_f32_vec(&gguf, &format!("{p}.attn_q_a_norm.weight"))?;
                    let qb = HostWeight::load(&gguf, &format!("{p}.attn_q_b.weight"), &plan)?;
                    (None, Some((qa, qan, qb)))
                } else {
                    (Some(HostWeight::load(&gguf, &format!("{p}.attn_q.weight"), &plan)?), None)
                };
                QkvProj::Mla { q_direct, q_lora, wkv_a_mqa, kv_a_norm, wkv_b, kv_lora_rank, qk_nope_dim }
            } else if gguf.has_tensor(&format!("{p}.attn_qkv.weight")) {
                QkvProj::Fused {
                    wqkv: HostWeight::load(&gguf, &format!("{p}.attn_qkv.weight"), &plan)?,
                    bqkv: load_opt_f32_vec(&gguf, &format!("{p}.attn_qkv.bias"))?,
                }
            } else {
                QkvProj::Separate {
                    wq: HostWeight::load(&gguf, &format!("{p}.attn_q.weight"), &plan)?,
                    wk: HostWeight::load(&gguf, &format!("{p}.attn_k.weight"), &plan)?,
                    wv: HostWeight::load(&gguf, &format!("{p}.attn_v.weight"), &plan)?,
                    bq: load_opt_f32_vec(&gguf, &format!("{p}.attn_q.bias"))?,
                    bk: load_opt_f32_vec(&gguf, &format!("{p}.attn_k.bias"))?,
                    bv: load_opt_f32_vec(&gguf, &format!("{p}.attn_v.bias"))?,
                }
            };

            let q_norm = load_opt_f32_vec(&gguf, &format!("{p}.attn_q_norm.weight"))?;
            let k_norm = load_opt_f32_vec(&gguf, &format!("{p}.attn_k_norm.weight"))?;
            let wo = HostWeight::load(&gguf, &format!("{p}.attn_output.weight"), &plan)?;
            let bo = load_opt_f32_vec(&gguf, &format!("{p}.attn_output.bias"))?;

            let post_attn_norm_w = load_opt_f32_vec(&gguf, &format!("{p}.post_attention_norm.weight"))?
                .or(load_opt_f32_vec(&gguf, &format!("{p}.attn_post_norm.weight"))?)
                .or(load_opt_f32_vec(&gguf, &format!("{p}.attn_output_norm.weight"))?);
            let post_attn_norm_b = load_opt_f32_vec(&gguf, &format!("{p}.attn_output_norm.bias"))?;
            let ffn_norm_w = load_opt_f32_vec(&gguf, &format!("{p}.ffn_norm.weight"))?;
            let ffn_norm_b = load_opt_f32_vec(&gguf, &format!("{p}.ffn_norm.bias"))?;

            let ffn = if gguf.has_tensor(&format!("{p}.ffn_gate_inp.weight"))
                && gguf.has_tensor(&format!("{p}.ffn_up_exps.weight"))
            {
                let router = HostWeight::load(&gguf, &format!("{p}.ffn_gate_inp.weight"), &plan)?;
                let router_bias = load_opt_f32_vec(&gguf, &format!("{p}.exp_probs_b.bias"))?;
                let vram_exps = plan.vram_experts_per_layer.get(&i).copied().unwrap_or(0);
                let ram_exps = plan.ram_experts_per_layer.get(&i).copied().unwrap_or(0);
                let gate_exps = gguf
                    .has_tensor(&format!("{p}.ffn_gate_exps.weight"))
                    .then(|| HostExpertBank::load(&gguf, &format!("{p}.ffn_gate_exps.weight"), vram_exps, ram_exps))
                    .transpose()?;
                let up_exps = HostExpertBank::load(&gguf, &format!("{p}.ffn_up_exps.weight"), vram_exps, ram_exps)?;
                let down_exps = HostExpertBank::load(&gguf, &format!("{p}.ffn_down_exps.weight"), vram_exps, ram_exps)?;
                let n_experts = up_exps.n_experts;
                let shared = if gguf.has_tensor(&format!("{p}.ffn_up_shexp.weight")) {
                    let sg = HostWeight::load(&gguf, &format!("{p}.ffn_gate_shexp.weight"), &plan)?;
                    let su = HostWeight::load(&gguf, &format!("{p}.ffn_up_shexp.weight"), &plan)?;
                    let sd = HostWeight::load(&gguf, &format!("{p}.ffn_down_shexp.weight"), &plan)?;
                    let s_inp = gguf
                        .has_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"))
                        .then(|| HostWeight::load(&gguf, &format!("{p}.ffn_gate_inp_shexp.weight"), &plan))
                        .transpose()?;
                    Some((sg, su, sd, s_inp))
                } else {
                    None
                };
                FfnProj::Moe { router, router_bias, n_experts, gate_exps, up_exps, down_exps, shared }
            } else {
                let gate = gguf
                    .has_tensor(&format!("{p}.ffn_gate.weight"))
                    .then(|| HostWeight::load(&gguf, &format!("{p}.ffn_gate.weight"), &plan))
                    .transpose()?;
                let up = HostWeight::load(&gguf, &format!("{p}.ffn_up.weight"), &plan)?;
                let down = HostWeight::load(&gguf, &format!("{p}.ffn_down.weight"), &plan)?;
                let fused_gate_up = gate.is_none() && up.n_out == down.n_in * 2;
                let b_up = load_opt_f32_vec(&gguf, &format!("{p}.ffn_up.bias"))?;
                let b_down = load_opt_f32_vec(&gguf, &format!("{p}.ffn_down.bias"))?;
                FfnProj::Dense { gate, up, down, b_up, b_down, fused_gate_up }
            };

            let post_ffn_norm_w = load_opt_f32_vec(&gguf, &format!("{p}.post_ffw_norm.weight"))?
                .or(load_opt_f32_vec(&gguf, &format!("{p}.ffn_post_norm.weight"))?)
                .or(load_opt_f32_vec(&gguf, &format!("{p}.layer_output_norm.weight"))?);
            let post_ffn_norm_b = load_opt_f32_vec(&gguf, &format!("{p}.layer_output_norm.bias"))?;

            layers.push(DesktopLayer {
                has_pre_attn_norm,
                attn_norm_w,
                attn_norm_b,
                qkv,
                q_norm,
                k_norm,
                wo,
                bo,
                post_attn_norm_w,
                post_attn_norm_b,
                ffn_norm_w,
                ffn_norm_b,
                ffn,
                post_ffn_norm_w,
                post_ffn_norm_b,
            });
        }

        let output_norm_w = load_opt_f32_vec(&gguf, "output_norm.weight")?;
        let output_norm_b = load_opt_f32_vec(&gguf, "output_norm.bias")?;
        let output = if gguf.has_tensor("output.weight") {
            Some(HostWeight::load(&gguf, "output.weight", &plan)?)
        } else if gguf.has_tensor("text_projection.weight") {
            Some(HostWeight::load(&gguf, "text_projection.weight", &plan)?)
        } else {
            None
        };

        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let block_size = 16usize;
        let num_kv_blocks = ((cfg.max_context / block_size + 1) * 4).clamp(64, 4096);

        Ok(Self {
            gguf,
            cfg,
            plan,
            token_embd,
            pos_embd,
            embd_norm_w,
            embd_norm_b,
            layers,
            output_norm_w,
            output_norm_b,
            output,
            rope_freqs,
            kv_caches: HashMap::new(),
            n_threads,
            num_kv_blocks,
            block_size,
        })
    }

    pub fn config(&self) -> &DesktopModelConfig {
        &self.cfg
    }

    pub fn placement(&self) -> &TieredPlan {
        &self.plan
    }

    /// Release per-sequence KV cache (alias of [`Backend::release`]).
    pub fn free_seq(&mut self, seq: SeqId) {
        self.kv_caches.remove(&seq);
    }

    fn apply_norm(
        &self,
        accel: &dyn ComputeAccel,
        x: &[f32],
        w: &[f32],
        b: Option<&[f32]>,
        n_rows: usize,
        dim: usize,
    ) -> Result<Vec<f32>> {
        match self.cfg.norm_kind {
            NormKind::RmsNorm => {
                let mut out = if let Some(gpu) = accel.try_rms_norm(x, w, n_rows, dim, self.cfg.eps)? {
                    gpu
                } else {
                    let mut v = x.to_vec();
                    for r in 0..n_rows {
                        rms_norm(&mut v[r * dim..(r + 1) * dim], w, self.cfg.eps);
                    }
                    v
                };
                if let Some(bias) = b {
                    add_bias_rows(&mut out, bias, n_rows, dim);
                }
                Ok(out)
            }
            NormKind::LayerNorm => {
                let mut out = vec![0.0f32; n_rows * dim];
                for r in 0..n_rows {
                    let xr = &x[r * dim..(r + 1) * dim];
                    let mean = xr.iter().sum::<f32>() / dim as f32;
                    let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
                    let inv = 1.0 / (var + self.cfg.eps).sqrt();
                    let dst = &mut out[r * dim..(r + 1) * dim];
                    for d in 0..dim {
                        let bias = b.map_or(0.0, |bv| bv[d]);
                        dst[d] = (xr[d] - mean) * inv * w[d] + bias;
                    }
                }
                Ok(out)
            }
        }
    }

    fn build_rope_tables(&self, positions: &[usize], swa: bool) -> (Vec<f32>, Vec<f32>) {
        let base = if swa { self.cfg.rope_base_swa } else { self.cfg.rope_base };
        let half = self.cfg.rope_dim / 2;
        let mut cos = vec![0.0f32; positions.len() * half];
        let mut sin = vec![0.0f32; positions.len() * half];
        for (ti, &pos) in positions.iter().enumerate() {
            for k in 0..half {
                let mut inv = 1.0 / base.powf((2 * k) as f64 / self.cfg.rope_dim as f64);
                if !swa {
                    if let Some(ff) = &self.rope_freqs {
                        if let Some(&factor) = ff.get(k) {
                            if factor != 0.0 {
                                inv /= factor as f64;
                            }
                        }
                    }
                }
                let ang = (pos as f64) * inv;
                cos[ti * half + k] = ang.cos() as f32;
                sin[ti * half + k] = ang.sin() as f32;
            }
        }
        (cos, sin)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_rope(
        &self,
        accel: &dyn ComputeAccel,
        data: &mut Vec<f32>,
        cos: &[f32],
        sin: &[f32],
        n_tokens: usize,
        n_heads: usize,
    ) -> Result<()> {
        let hd = self.cfg.head_dim;
        let rdim = self.cfg.rope_dim;
        if rdim == 0 {
            return Ok(());
        }
        if let Some(gpu) = accel.try_rope(data, cos, sin, n_tokens, n_heads, hd, rdim, self.cfg.rope_neox)? {
            *data = gpu;
            return Ok(());
        }
        let half = rdim / 2;
        for t in 0..n_tokens {
            let c_row = &cos[t * half..(t + 1) * half];
            let s_row = &sin[t * half..(t + 1) * half];
            for h in 0..n_heads {
                let base = (t * n_heads + h) * hd;
                for k in 0..half {
                    let (i0, i1) =
                        if self.cfg.rope_neox { (base + k, base + half + k) } else { (base + 2 * k, base + 2 * k + 1) };
                    let x0 = data[i0];
                    let x1 = data[i1];
                    data[i0] = x0 * c_row[k] - x1 * s_row[k];
                    data[i1] = x0 * s_row[k] + x1 * c_row[k];
                }
            }
        }
        Ok(())
    }

    fn project_qkv(
        &self,
        lw: &DesktopLayer,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        m: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let (mut q, mut k, v) = match &lw.qkv {
            QkvProj::Separate { wq, wk, wv, bq, bk, bv } => {
                let mut q = wq.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                let mut k = wk.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                let mut v = wv.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                if let Some(b) = bq {
                    add_bias_rows(&mut q, b, m, q_dim);
                }
                if let Some(b) = bk {
                    add_bias_rows(&mut k, b, m, kv_dim);
                }
                if let Some(b) = bv {
                    add_bias_rows(&mut v, b, m, kv_dim);
                }
                (q, k, v)
            }
            QkvProj::Fused { wqkv, bqkv } => {
                let stride = q_dim + 2 * kv_dim;
                let mut qkv = wqkv.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                if let Some(b) = bqkv {
                    add_bias_rows(&mut qkv, b, m, stride);
                }
                let mut q = vec![0.0f32; m * q_dim];
                let mut k = vec![0.0f32; m * kv_dim];
                let mut v = vec![0.0f32; m * kv_dim];
                for r in 0..m {
                    let base = r * stride;
                    q[r * q_dim..(r + 1) * q_dim].copy_from_slice(&qkv[base..base + q_dim]);
                    k[r * kv_dim..(r + 1) * kv_dim].copy_from_slice(&qkv[base + q_dim..base + q_dim + kv_dim]);
                    v[r * kv_dim..(r + 1) * kv_dim].copy_from_slice(&qkv[base + q_dim + kv_dim..base + stride]);
                }
                (q, k, v)
            }
            QkvProj::Mla { q_direct, q_lora, wkv_a_mqa, kv_a_norm, wkv_b, kv_lora_rank, qk_nope_dim } => {
                let hd = self.cfg.head_dim;
                let rdim = self.cfg.rope_dim;
                let vhd = self.cfg.v_head_dim;
                let nqh = self.cfg.n_q_heads;
                let q_raw = if let Some(wq) = q_direct {
                    wq.matmul(&self.gguf, accel, inp, m, self.n_threads)?
                } else if let Some((qa, qan, qb)) = q_lora {
                    let mut c_q = qa.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                    for r in 0..m {
                        rms_norm(&mut c_q[r * qa.n_out..(r + 1) * qa.n_out], qan, self.cfg.eps);
                    }
                    qb.matmul(&self.gguf, accel, &c_q, m, self.n_threads)?
                } else {
                    bail!("MLA layer missing Q projection");
                };
                let mqa_dim = kv_lora_rank + rdim;
                let kv_a = wkv_a_mqa.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                let mut c_kv = vec![0.0f32; m * *kv_lora_rank];
                let mut k_pe_all = vec![0.0f32; m * rdim];
                for r in 0..m {
                    c_kv[r * *kv_lora_rank..(r + 1) * *kv_lora_rank]
                        .copy_from_slice(&kv_a[r * mqa_dim..r * mqa_dim + *kv_lora_rank]);
                    rms_norm(&mut c_kv[r * *kv_lora_rank..(r + 1) * *kv_lora_rank], kv_a_norm, self.cfg.eps);
                    k_pe_all[r * rdim..(r + 1) * rdim]
                        .copy_from_slice(&kv_a[r * mqa_dim + *kv_lora_rank..(r + 1) * mqa_dim]);
                }
                let kv_b = wkv_b.matmul(&self.gguf, accel, &c_kv, m, self.n_threads)?;
                let kv_b_stride = nqh * (*qk_nope_dim + vhd);
                let mut q_perm = vec![0.0f32; m * q_dim];
                let mut k_perm = vec![0.0f32; m * kv_dim];
                let mut v_pad = vec![0.0f32; m * kv_dim];
                for r in 0..m {
                    let k_pe = &k_pe_all[r * rdim..(r + 1) * rdim];
                    for hi in 0..nqh {
                        let q_src = &q_raw[(r * nqh + hi) * hd..(r * nqh + hi + 1) * hd];
                        let q_dst = &mut q_perm[(r * nqh + hi) * hd..(r * nqh + hi + 1) * hd];
                        q_dst[..rdim].copy_from_slice(&q_src[*qk_nope_dim..*qk_nope_dim + rdim]);
                        q_dst[rdim..hd].copy_from_slice(&q_src[..*qk_nope_dim]);

                        let b_src = &kv_b[r * kv_b_stride + hi * (*qk_nope_dim + vhd)
                            ..r * kv_b_stride + (hi + 1) * (*qk_nope_dim + vhd)];
                        let k_dst = &mut k_perm[(r * nqh + hi) * hd..(r * nqh + hi + 1) * hd];
                        k_dst[..rdim].copy_from_slice(k_pe);
                        k_dst[rdim..hd].copy_from_slice(&b_src[..*qk_nope_dim]);

                        let v_dst = &mut v_pad[(r * nqh + hi) * hd..(r * nqh + hi + 1) * hd];
                        let take = vhd.min(hd);
                        v_dst[..take].copy_from_slice(&b_src[*qk_nope_dim..*qk_nope_dim + take]);
                    }
                }
                (q_perm, k_perm, v_pad)
            }
        };

        if let Some(qn) = &lw.q_norm {
            for row in q.chunks_exact_mut(self.cfg.head_dim) {
                rms_norm(row, qn, self.cfg.eps);
            }
        }
        if let Some(kn) = &lw.k_norm {
            for row in k.chunks_exact_mut(self.cfg.head_dim) {
                rms_norm(row, kn, self.cfg.eps);
            }
        }
        Ok((q, k, v))
    }

    fn apply_gated_act(&self, accel: &dyn ComputeAccel, gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
        match self.cfg.act_kind {
            ActKind::Silu => {
                if let Some(gpu) = accel.try_gated_act_mul(gate, up, false)? {
                    return Ok(gpu);
                }
                Ok(gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect())
            }
            ActKind::GeluTanh => {
                if let Some(gpu) = accel.try_gated_act_mul(gate, up, true)? {
                    return Ok(gpu);
                }
                Ok(gate.iter().zip(up).map(|(&g, &u)| gelu_tanh(g) * u).collect())
            }
            ActKind::SqRelu => {
                let mut g = gate.to_vec();
                squared_relu_clamped(&mut g, 0.0);
                for (v, &u) in g.iter_mut().zip(up) {
                    *v *= u;
                }
                Ok(g)
            }
        }
    }

    fn apply_act_inplace(&self, x: &mut [f32]) {
        match self.cfg.act_kind {
            ActKind::Silu => {
                for v in x {
                    *v = silu(*v);
                }
            }
            ActKind::GeluTanh => {
                for v in x {
                    *v = gelu_tanh(*v);
                }
            }
            ActKind::SqRelu => squared_relu_clamped(x, 0.0),
        }
    }

    fn run_ffn(&self, lw: &DesktopLayer, accel: &dyn ComputeAccel, inp: &[f32], m: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        match &lw.ffn {
            FfnProj::Dense { gate, up, down, b_up, b_down, fused_gate_up } => {
                let inter = down.n_in;
                let mid = if let Some(wg) = gate {
                    let g = wg.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                    let mut u = up.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                    if let Some(bu) = b_up {
                        add_bias_rows(&mut u, bu, m, inter);
                    }
                    self.apply_gated_act(accel, &g, &u)?
                } else if *fused_gate_up {
                    let mut gu = up.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                    if let Some(bu) = b_up {
                        add_bias_rows(&mut gu, bu, m, inter * 2);
                    }
                    let mut g = vec![0.0f32; m * inter];
                    let mut u = vec![0.0f32; m * inter];
                    for r in 0..m {
                        let base = r * inter * 2;
                        g[r * inter..(r + 1) * inter].copy_from_slice(&gu[base..base + inter]);
                        u[r * inter..(r + 1) * inter].copy_from_slice(&gu[base + inter..base + 2 * inter]);
                    }
                    self.apply_gated_act(accel, &g, &u)?
                } else {
                    let mut u = up.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                    if let Some(bu) = b_up {
                        add_bias_rows(&mut u, bu, m, inter);
                    }
                    self.apply_act_inplace(&mut u);
                    u
                };
                let mut out = down.matmul(&self.gguf, accel, &mid, m, self.n_threads)?;
                if let Some(bd) = b_down {
                    add_bias_rows(&mut out, bd, m, h);
                }
                Ok(out)
            }
            FfnProj::Moe { router, router_bias, n_experts, gate_exps, up_exps, down_exps, shared } => {
                let n_exp = (*n_experts).max(1);
                let top_k = self.cfg.n_experts_used.clamp(1, n_exp);
                let r_logits = router.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                let mut out = vec![0.0f32; m * h];

                for r in 0..m {
                    let row_x = &inp[r * h..(r + 1) * h];
                    let selected = route_experts(
                        &r_logits[r * n_exp..(r + 1) * n_exp],
                        router_bias.as_deref(),
                        top_k,
                        self.cfg.moe_sigmoid,
                        self.cfg.moe_norm_weights,
                    );
                    let dst = &mut out[r * h..(r + 1) * h];
                    for (exp_id, weight) in selected {
                        let u = up_exps.matmul_expert(&self.gguf, accel, exp_id, row_x, 1, self.n_threads)?;
                        let mid = if let Some(ge) = gate_exps {
                            let g = ge.matmul_expert(&self.gguf, accel, exp_id, row_x, 1, self.n_threads)?;
                            self.apply_gated_act(accel, &g, &u)?
                        } else {
                            let mut v = u;
                            self.apply_act_inplace(&mut v);
                            v
                        };
                        let d = down_exps.matmul_expert(&self.gguf, accel, exp_id, &mid, 1, self.n_threads)?;
                        for (o, &dv) in dst.iter_mut().zip(&d) {
                            *o += weight * dv;
                        }
                    }
                }

                if let Some((sg, su, sd, s_inp)) = shared {
                    let g = sg.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                    let u = su.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                    let mid = self.apply_gated_act(accel, &g, &u)?;
                    let sh_out = sd.matmul(&self.gguf, accel, &mid, m, self.n_threads)?;
                    if let Some(gate_w) = s_inp {
                        let sg_logits = gate_w.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                        for r in 0..m {
                            let alpha = 1.0 / (1.0 + (-sg_logits[r]).exp());
                            for d in 0..h {
                                out[r * h + d] += alpha * sh_out[r * h + d];
                            }
                        }
                    } else {
                        for (o, &s) in out.iter_mut().zip(&sh_out) {
                            *o += s;
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    pub(crate) fn forward_with_accel(
        &mut self,
        items: &[ForwardItem],
        accel: &dyn ComputeAccel,
    ) -> Result<Vec<Vec<f32>>> {
        if self.cfg.kind.is_bert_family() {
            bail!("encoder/BERT model: use embed() instead of forward()");
        }
        let mut results = Vec::new();
        for it in items {
            if let Some(row) = self.forward_one(it, accel)? {
                results.push(row);
            }
        }
        Ok(results)
    }

    fn forward_one(&mut self, it: &ForwardItem, accel: &dyn ComputeAccel) -> Result<Option<Vec<f32>>> {
        if it.tokens.is_empty() {
            return Ok(None);
        }
        let t_n = it.tokens.len();
        let h = self.cfg.hidden;
        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let hd = self.cfg.head_dim;
        let n_qh = self.cfg.n_q_heads;
        let n_kvh = self.cfg.n_kv_heads;
        let gqa_group = (n_qh / n_kvh.max(1)).max(1);

        // Gather token embeddings + apply multimodal overrides if any.
        let mut x = vec![0.0f32; t_n * h];
        for (ti, &tok) in it.tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        for (off, flat) in &it.embed_overrides {
            let n_soft = flat.len() / h.max(1);
            for s in 0..n_soft {
                let dst_t = off + s;
                if dst_t < t_n {
                    x[dst_t * h..(dst_t + 1) * h].copy_from_slice(&flat[s * h..(s + 1) * h]);
                }
            }
        }
        if self.cfg.scale_embd_sqrt {
            let sc = (h as f32).sqrt();
            for v in &mut x {
                *v *= sc;
            }
        }
        if let Some(pe) = &self.pos_embd {
            let mut prow = vec![0.0f32; h];
            for ti in 0..t_n {
                pe.gather_row(&self.gguf, it.start_pos + ti, &mut prow)?;
                for d in 0..h {
                    x[ti * h + d] += prow[d];
                }
            }
        }
        if let Some(enw) = &self.embd_norm_w {
            x = self.apply_norm(accel, &x, enw, self.embd_norm_b.as_deref(), t_n, h)?;
        }

        let positions: Vec<usize> = (0..t_n).map(|i| it.start_pos + i).collect();
        let (cos_global, sin_global) = self.build_rope_tables(&positions, false);
        let (cos_swa, sin_swa) = if (self.cfg.rope_base_swa - self.cfg.rope_base).abs() > 1e-6 {
            self.build_rope_tables(&positions, true)
        } else {
            (cos_global.clone(), sin_global.clone())
        };

        // Ensure per-sequence KV cache exists and matches `start_pos`.
        let n_layers = self.cfg.n_layers;
        let cache = self.kv_caches.entry(it.seq).or_insert_with(|| SeqKvCache::new(n_layers));
        if cache.len > it.start_pos {
            cache.truncate(it.start_pos, kv_dim);
        }
        let target_len = it.start_pos + t_n;
        for il in 0..n_layers {
            if cache.k[il].len() < target_len * kv_dim {
                cache.k[il].resize(target_len * kv_dim, 0.0);
                cache.v[il].resize(target_len * kv_dim, 0.0);
            }
        }

        for il in 0..n_layers {
            let lw = &self.layers[il];
            let qkv_in = if lw.has_pre_attn_norm {
                self.apply_norm(accel, &x, &lw.attn_norm_w, lw.attn_norm_b.as_deref(), t_n, h)?
            } else {
                x.clone()
            };
            let (mut q, mut k, v) = self.project_qkv(lw, accel, &qkv_in, t_n)?;

            let swa = self.cfg.is_swa.get(il).copied().unwrap_or(false);
            let (cos, sin) = if swa { (&cos_swa, &sin_swa) } else { (&cos_global, &sin_global) };
            if self.pos_embd.is_none() && self.cfg.rope_dim > 0 {
                self.apply_rope(accel, &mut q, cos, sin, t_n, n_qh)?;
                self.apply_rope(accel, &mut k, cos, sin, t_n, n_kvh)?;
            }

            // Write new K/V rows into sequence KV cache.
            let cache = self.kv_caches.get_mut(&it.seq).unwrap();
            let dst_off = it.start_pos * kv_dim;
            cache.k[il][dst_off..dst_off + t_n * kv_dim].copy_from_slice(&k);
            cache.v[il][dst_off..dst_off + t_n * kv_dim].copy_from_slice(&v);

            // Causal GQA attention (with optional sliding window + attention logit softcap).
            let k_hist = &cache.k[il];
            let v_hist = &cache.v[il];
            let window = if swa && self.cfg.sliding_window > 0 { Some(self.cfg.sliding_window) } else { None };
            let mut attn_out = vec![0.0f32; t_n * q_dim];

            for ti in 0..t_n {
                let abs_pos = it.start_pos + ti;
                let k_start = window.map_or(0, |w| abs_pos.saturating_sub(w.saturating_sub(1)));
                let k_end = abs_pos + 1;
                let span = k_end - k_start;
                let mut scores = vec![0.0f32; span];

                for qh in 0..n_qh {
                    let kvh = (qh / gqa_group).min(n_kvh - 1);
                    let q_vec = &q[(ti * n_qh + qh) * hd..(ti * n_qh + qh + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for (si, kp) in (k_start..k_end).enumerate() {
                        let k_vec = &k_hist[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_vec[d] * k_vec[d];
                        }
                        let mut sc = dot * self.cfg.attn_scale;
                        if self.cfg.attn_softcap > 0.0 {
                            sc = self.cfg.attn_softcap * (sc / self.cfg.attn_softcap).tanh();
                        }
                        scores[si] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let inv = 1.0 / sum_exp.max(1e-12);
                    let dst = &mut attn_out[(ti * n_qh + qh) * hd..(ti * n_qh + qh + 1) * hd];
                    for (si, kp) in (k_start..k_end).enumerate() {
                        let p = scores[si] * inv;
                        let v_vec = &v_hist[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                        for d in 0..hd {
                            dst[d] += p * v_vec[d];
                        }
                    }
                }
            }

            let mut o = lw.wo.matmul(&self.gguf, accel, &attn_out, t_n, self.n_threads)?;
            if let Some(bo) = &lw.bo {
                add_bias_rows(&mut o, bo, t_n, h);
            }
            if lw.has_pre_attn_norm {
                if let Some(pan) = &lw.post_attn_norm_w {
                    o = self.apply_norm(accel, &o, pan, lw.post_attn_norm_b.as_deref(), t_n, h)?;
                }
                add_assign(&mut x, &o);
            } else {
                add_assign(&mut x, &o);
                if let Some(pan) = &lw.post_attn_norm_w {
                    x = self.apply_norm(accel, &x, pan, lw.post_attn_norm_b.as_deref(), t_n, h)?;
                }
            }

            let has_pre_ffn = lw.ffn_norm_w.is_some();
            let ffn_in = if let Some(fnw) = &lw.ffn_norm_w {
                self.apply_norm(accel, &x, fnw, lw.ffn_norm_b.as_deref(), t_n, h)?
            } else {
                x.clone()
            };
            let mut ffn_out = self.run_ffn(lw, accel, &ffn_in, t_n)?;
            if has_pre_ffn {
                if let Some(pfn) = &lw.post_ffn_norm_w {
                    ffn_out = self.apply_norm(accel, &ffn_out, pfn, lw.post_ffn_norm_b.as_deref(), t_n, h)?;
                }
                add_assign(&mut x, &ffn_out);
            } else {
                add_assign(&mut x, &ffn_out);
                if let Some(pfn) = &lw.post_ffn_norm_w {
                    x = self.apply_norm(accel, &x, pfn, lw.post_ffn_norm_b.as_deref(), t_n, h)?;
                }
            }
        }

        if let Some(cache) = self.kv_caches.get_mut(&it.seq) {
            cache.len = target_len;
        }

        if !it.need_logits {
            return Ok(None);
        }

        // Compute logits for the final token of this forward item.
        let last_x = &x[(t_n - 1) * h..t_n * h];
        let last_normed = if let Some(onw) = &self.output_norm_w {
            self.apply_norm(accel, last_x, onw, self.output_norm_b.as_deref(), 1, h)?
        } else {
            last_x.to_vec()
        };
        let lm_head = self.output.as_ref().unwrap_or(&self.token_embd);
        let mut logits = lm_head.matmul(&self.gguf, accel, &last_normed, 1, self.n_threads)?;
        if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            for v in &mut logits {
                *v *= self.cfg.logit_scale;
            }
        }
        if self.cfg.final_softcap > 0.0 {
            softcap(&mut logits, self.cfg.final_softcap);
        }
        Ok(Some(logits))
    }

    pub(crate) fn embed_with_accel(&mut self, inputs: &[Vec<u32>], accel: &dyn ComputeAccel) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(inputs.len());
        for toks in inputs {
            out.push(self.embed_one(toks, accel)?);
        }
        Ok(out)
    }

    fn embed_one(&mut self, tokens: &[u32], accel: &dyn ComputeAccel) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("empty embedding input");
        }
        let t_n = tokens.len().min(self.cfg.max_context.max(1));
        let toks = &tokens[..t_n];
        let h = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let n_qh = self.cfg.n_q_heads;
        let n_kvh = self.cfg.n_kv_heads;
        let q_dim = n_qh * hd;
        let gqa_group = (n_qh / n_kvh.max(1)).max(1);
        let is_causal = self.cfg.arch == Arch::MistralContrastive;

        let mut x = vec![0.0f32; t_n * h];
        for (ti, &tok) in toks.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        if let Some(pe) = &self.pos_embd {
            let mut prow = vec![0.0f32; h];
            for ti in 0..t_n {
                pe.gather_row(&self.gguf, ti, &mut prow)?;
                for d in 0..h {
                    x[ti * h + d] += prow[d];
                }
            }
        }
        if let Some(enw) = &self.embd_norm_w {
            x = self.apply_norm(accel, &x, enw, self.embd_norm_b.as_deref(), t_n, h)?;
        }

        let positions: Vec<usize> = (0..t_n).collect();
        let (cos, sin) = self.build_rope_tables(&positions, false);

        for il in 0..self.cfg.n_layers {
            let lw = &self.layers[il];
            let qkv_in = if lw.has_pre_attn_norm {
                self.apply_norm(accel, &x, &lw.attn_norm_w, lw.attn_norm_b.as_deref(), t_n, h)?
            } else {
                x.clone()
            };
            let (mut q, mut k, v) = self.project_qkv(lw, accel, &qkv_in, t_n)?;
            if self.pos_embd.is_none() && self.cfg.rope_dim > 0 {
                self.apply_rope(accel, &mut q, &cos, &sin, t_n, n_qh)?;
                self.apply_rope(accel, &mut k, &cos, &sin, t_n, n_kvh)?;
            }

            let mut attn_out = vec![0.0f32; t_n * q_dim];
            for ti in 0..t_n {
                let k_end = if is_causal { ti + 1 } else { t_n };
                let mut scores = vec![0.0f32; k_end];
                for qh in 0..n_qh {
                    let kvh = (qh / gqa_group).min(n_kvh - 1);
                    let q_vec = &q[(ti * n_qh + qh) * hd..(ti * n_qh + qh + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for (kp, sc_slot) in scores.iter_mut().enumerate().take(k_end) {
                        let k_vec = &k[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                        let dot: f32 = q_vec.iter().zip(k_vec).map(|(a, b)| a * b).sum();
                        let sc = dot * self.cfg.attn_scale;
                        *sc_slot = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let inv = 1.0 / sum_exp.max(1e-12);
                    let dst = &mut attn_out[(ti * n_qh + qh) * hd..(ti * n_qh + qh + 1) * hd];
                    for (kp, &s) in scores.iter().enumerate() {
                        let p = s * inv;
                        let v_vec = &v[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                        for d in 0..hd {
                            dst[d] += p * v_vec[d];
                        }
                    }
                }
            }
            let mut o = lw.wo.matmul(&self.gguf, accel, &attn_out, t_n, self.n_threads)?;
            if let Some(bo) = &lw.bo {
                add_bias_rows(&mut o, bo, t_n, h);
            }
            add_assign(&mut x, &o);
            if !lw.has_pre_attn_norm {
                if let Some(pan) = &lw.post_attn_norm_w {
                    x = self.apply_norm(accel, &x, pan, lw.post_attn_norm_b.as_deref(), t_n, h)?;
                }
            }
            let ffn_in = if let Some(fnw) = &lw.ffn_norm_w {
                self.apply_norm(accel, &x, fnw, lw.ffn_norm_b.as_deref(), t_n, h)?
            } else {
                x.clone()
            };
            let ffn_out = self.run_ffn(lw, accel, &ffn_in, t_n)?;
            add_assign(&mut x, &ffn_out);
            if lw.ffn_norm_w.is_none() {
                if let Some(pfn) = &lw.post_ffn_norm_w {
                    x = self.apply_norm(accel, &x, pfn, lw.post_ffn_norm_b.as_deref(), t_n, h)?;
                }
            }
        }

        if let Some(onw) = &self.output_norm_w {
            x = self.apply_norm(accel, &x, onw, self.output_norm_b.as_deref(), t_n, h)?;
        }
        let mut pooled = vec![0.0f32; h];
        match self.cfg.pooling_type {
            2 => pooled.copy_from_slice(&x[..h]),
            3 => pooled.copy_from_slice(&x[(t_n - 1) * h..t_n * h]),
            _ => {
                for ti in 0..t_n {
                    for d in 0..h {
                        pooled[d] += x[ti * h + d];
                    }
                }
                let inv = 1.0 / t_n as f32;
                for v in &mut pooled {
                    *v *= inv;
                }
            }
        }
        if let Some(proj) = &self.output {
            if proj.n_out != self.cfg.vocab && proj.n_in == h {
                pooled = proj.matmul(&self.gguf, accel, &pooled, 1, self.n_threads)?;
            }
        }
        let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        for v in &mut pooled {
            *v /= norm;
        }
        Ok(pooled)
    }
}

impl Backend for CpuGgufBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            num_kv_blocks: self.num_kv_blocks,
            block_size: self.block_size,
            vocab: self.cfg.vocab,
            max_context: self.cfg.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let accel = CpuOnlyAccel;
        self.forward_with_accel(items, &accel)
    }

    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let accel = CpuOnlyAccel;
        self.embed_with_accel(inputs, &accel)
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        if let Some(cache) = self.kv_caches.get_mut(&seq) {
            cache.truncate(new_computed_len, kv_dim);
        }
    }

    fn release(&mut self, seq: SeqId) {
        self.free_seq(seq);
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

fn add_bias_rows(buf: &mut [f32], bias: &[f32], n_rows: usize, dim: usize) {
    for r in 0..n_rows {
        let row = &mut buf[r * dim..(r + 1) * dim];
        for (v, &b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    }
}

fn add_assign(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

fn route_experts(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    use_sigmoid: bool,
    norm_weights: bool,
) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let p = if use_sigmoid { 1.0 / (1.0 + (-l).exp()) } else { l };
            let rank = p + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0);
            (i, rank, l)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    if use_sigmoid {
        let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, l)| (i, 1.0 / (1.0 + (-l).exp()))).collect();
        if norm_weights {
            let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
            for (_, w) in &mut out {
                *w /= sum;
            }
        }
        out
    } else {
        let mx = scored.iter().map(|x| x.2).fold(f32::NEG_INFINITY, f32::max);
        let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, l)| (i, (l - mx).exp())).collect();
        let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        for (_, w) in &mut out {
            *w /= sum;
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tllm_gguf::write::Builder;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn q8_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        tllm_core::ops::quantize_q8_0(vals, &mut out);
        out
    }

    /// Build a deterministic synthetic Llama-style GGUF file on disk for end-to-end tests.
    pub(crate) fn build_synthetic_llama_gguf(tag: &str) -> std::path::PathBuf {
        let hidden = 32usize;
        let n_ff = 64usize;
        let vocab = 16usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let head_dim = hidden / n_heads; // 8
        let kv_dim = n_kv * head_dim; // 16

        let pat = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.13).sin()) * 0.25).collect()
        };
        let ones = vec![1.0f32; hidden];

        let mut b = Builder::new()
            .kv("general.architecture", Value::String("llama".into()))
            .kv("llama.block_count", Value::U32(2))
            .kv("llama.embedding_length", Value::U32(hidden as u32))
            .kv("llama.attention.head_count", Value::U32(n_heads as u32))
            .kv("llama.attention.head_count_kv", Value::U32(n_kv as u32))
            .kv("llama.feed_forward_length", Value::U32(n_ff as u32))
            .kv("llama.vocab_size", Value::U32(vocab as u32))
            .kv("llama.context_length", Value::U32(128))
            .kv("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
            .tensor(
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * vocab, 1.0)),
            );

        for il in 0..2 {
            let p = format!("blk.{il}");
            let s = (il + 1) as f32 * 3.0;
            b = b
                .tensor(&format!("{p}.attn_norm.weight"), &[hidden as u64], GgmlType::F32, f32_bytes(&ones))
                .tensor(
                    &format!("{p}.attn_q.weight"),
                    &[hidden as u64, hidden as u64],
                    GgmlType::Q8_0,
                    q8_bytes(&pat(hidden * hidden, s + 1.0)),
                )
                .tensor(
                    &format!("{p}.attn_k.weight"),
                    &[hidden as u64, kv_dim as u64],
                    GgmlType::Q8_0,
                    q8_bytes(&pat(hidden * kv_dim, s + 2.0)),
                )
                .tensor(
                    &format!("{p}.attn_v.weight"),
                    &[hidden as u64, kv_dim as u64],
                    GgmlType::Q8_0,
                    q8_bytes(&pat(hidden * kv_dim, s + 3.0)),
                )
                .tensor(
                    &format!("{p}.attn_output.weight"),
                    &[hidden as u64, hidden as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(hidden * hidden, s + 4.0)),
                )
                .tensor(&format!("{p}.ffn_norm.weight"), &[hidden as u64], GgmlType::F32, f32_bytes(&ones))
                .tensor(
                    &format!("{p}.ffn_gate.weight"),
                    &[hidden as u64, n_ff as u64],
                    GgmlType::Q8_0,
                    q8_bytes(&pat(hidden * n_ff, s + 5.0)),
                )
                .tensor(
                    &format!("{p}.ffn_up.weight"),
                    &[hidden as u64, n_ff as u64],
                    GgmlType::Q8_0,
                    q8_bytes(&pat(hidden * n_ff, s + 6.0)),
                )
                .tensor(
                    &format!("{p}.ffn_down.weight"),
                    &[n_ff as u64, hidden as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(n_ff * hidden, s + 7.0)),
                );
        }

        let bytes = b
            .tensor("output_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones))
            .tensor(
                "output.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * vocab, 20.0)),
            )
            .build();

        let dir = std::env::temp_dir().join(format!("tllm-wgpu-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn tiered_budget_splits_hot_vram_warm_ram_and_cold_mmap_without_oom() {
        // Build a synthetic MoE header (~30 GB scale metadata using weightless `from_header_bytes`)
        // to prove an 8 GiB GPU + 16 GiB RAM budget places hot dense layers in VRAM, warm experts
        // in RAM, and cold experts in mmap streaming without OOM!
        const GIB: u64 = 1024 * 1024 * 1024;
        let hidden = 4096u64;
        let n_ff = 2048u64;
        let n_experts = 64u64;
        let n_layers = 8usize;

        // Build header-only GGUF via raw header writer (no multi-GB allocation needed!).
        let mut o = Vec::new();
        o.extend_from_slice(b"GGUF");
        o.extend_from_slice(&3u32.to_le_bytes());
        // Tensors: token_embd + output_norm + output + 8 * (attn_norm, attn_q, attn_k, attn_v, attn_output, ffn_norm, ffn_gate_inp, ffn_up_exps, ffn_down_exps)
        let n_tensors = 3 + n_layers * 9;
        o.extend_from_slice(&(n_tensors as u64).to_le_bytes());
        let kvs: Vec<(&str, Value)> = vec![
            ("general.architecture", Value::String("qwen3moe".into())),
            ("qwen3moe.block_count", Value::U32(n_layers as u32)),
            ("qwen3moe.embedding_length", Value::U32(hidden as u32)),
            ("qwen3moe.attention.head_count", Value::U32(32)),
            ("qwen3moe.attention.head_count_kv", Value::U32(8)),
            ("qwen3moe.feed_forward_length", Value::U32(n_ff as u32)),
            ("qwen3moe.expert_count", Value::U32(n_experts as u32)),
            ("qwen3moe.expert_used_count", Value::U32(4)),
            ("qwen3moe.vocab_size", Value::U32(32768)),
        ];
        o.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        let put_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        for (k, v) in &kvs {
            put_str(&mut o, k);
            match v {
                Value::String(s) => {
                    o.extend_from_slice(&8u32.to_le_bytes());
                    put_str(&mut o, s);
                }
                Value::U32(x) => {
                    o.extend_from_slice(&4u32.to_le_bytes());
                    o.extend_from_slice(&x.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        let mut off = 0u64;
        let mut add_t = |name: &str, dims: &[u64], ty: GgmlType| {
            put_str(&mut o, name);
            o.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                o.extend_from_slice(&d.to_le_bytes());
            }
            o.extend_from_slice(&(ty as u32).to_le_bytes());
            o.extend_from_slice(&off.to_le_bytes());
            let sz = ty.bytes_for(dims.iter().product::<u64>()) as u64;
            off += sz.div_ceil(32) * 32;
        };
        add_t("token_embd.weight", &[hidden, 32768], GgmlType::Q8_0);
        add_t("output_norm.weight", &[hidden], GgmlType::F32);
        add_t("output.weight", &[hidden, 32768], GgmlType::Q8_0);
        for il in 0..n_layers {
            let p = format!("blk.{il}");
            add_t(&format!("{p}.attn_norm.weight"), &[hidden], GgmlType::F32);
            add_t(&format!("{p}.attn_q.weight"), &[hidden, hidden], GgmlType::Q8_0);
            add_t(&format!("{p}.attn_k.weight"), &[hidden, 1024], GgmlType::Q8_0);
            add_t(&format!("{p}.attn_v.weight"), &[hidden, 1024], GgmlType::Q8_0);
            add_t(&format!("{p}.attn_output.weight"), &[hidden, hidden], GgmlType::Q8_0);
            add_t(&format!("{p}.ffn_norm.weight"), &[hidden], GgmlType::F32);
            add_t(&format!("{p}.ffn_gate_inp.weight"), &[hidden, n_experts], GgmlType::F32);
            // Each layer's up+down MoE banks in Q8_0: 2 * 4096 * 2048 * 64 * (34/32) ≈ 1.14 GiB/layer -> ~9.1 GiB total.
            // Use F16 to make total ~34 GiB so 8 GiB VRAM + 16 GiB RAM MUST spill cold experts to mmap!
            add_t(&format!("{p}.ffn_up_exps.weight"), &[hidden, n_ff * 2, n_experts], GgmlType::F16);
            add_t(&format!("{p}.ffn_down_exps.weight"), &[n_ff * 2, hidden, n_experts], GgmlType::F16);
        }
        while o.len() % 32 != 0 {
            o.push(0);
        }

        let g = Gguf::from_header_bytes(&[("synthetic-moe.gguf".to_string(), o)]).unwrap();
        let cfg = DesktopModelConfig::from_gguf(&g).unwrap();
        let budget = TieredBudget { vram_bytes: 8 * GIB, ram_bytes: 16 * GIB, allow_mmap_stream: true };
        let plan = plan_tiered_placement(&g, &cfg, budget, 2 * GIB).unwrap();

        assert!(plan.vram_used <= budget.vram_bytes);
        assert!(plan.ram_used <= budget.ram_bytes);
        assert!(plan.vram_used > 0, "hot dense layers + experts should fill GPU VRAM");
        assert!(plan.ram_used > 0, "warm experts should fill host RAM");
        assert!(plan.mmap_bytes > 0, "cold experts should overflow cleanly to mmap");

        // Hot dense weights (`output.weight`, `attn_q`, `ffn_gate_inp`) must reside in VRAM!
        assert_eq!(plan.tier_of("output.weight"), Tier::GpuVram);
        assert_eq!(plan.tier_of("blk.0.attn_q.weight"), Tier::GpuVram);
        assert_eq!(plan.tier_of("blk.0.ffn_gate_inp.weight"), Tier::GpuVram);
        assert!(*plan.vram_experts_per_layer.get(&0).unwrap() > 0);
        assert!(*plan.ram_experts_per_layer.get(&0).unwrap() > 0);
    }

    #[test]
    fn synthetic_gguf_prefill_decode_parity_and_kv_lifecycle() {
        let path = build_synthetic_llama_gguf("cpu-parity");
        let mut backend = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        let info = backend.info();
        assert_eq!(info.vocab, 16);
        assert_eq!(info.max_context, 128);

        let prompt = vec![1u32, 3, 5, 7];

        // Sequence 1: full 4-token prefill in one shot.
        let full = backend
            .forward(&[ForwardItem {
                seq: 1,
                tokens: prompt.clone(),
                start_pos: 0,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        assert_eq!(full.len(), 1);
        assert_eq!(full[0].len(), 16);
        assert!(full[0].iter().all(|v| v.is_finite()));

        // Sequence 2: 2-token prefill followed by two 1-token decodes -> must match Seq 1 logits!
        let _ = backend
            .forward(&[ForwardItem {
                seq: 2,
                tokens: prompt[..2].to_vec(),
                start_pos: 0,
                block_table: vec![0],
                need_logits: false,
                embed_overrides: vec![],
            }])
            .unwrap();
        let _ = backend
            .forward(&[ForwardItem {
                seq: 2,
                tokens: vec![prompt[2]],
                start_pos: 2,
                block_table: vec![0],
                need_logits: false,
                embed_overrides: vec![],
            }])
            .unwrap();
        let step = backend
            .forward(&[ForwardItem {
                seq: 2,
                tokens: vec![prompt[3]],
                start_pos: 3,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        for (a, b) in full[0].iter().zip(&step[0]) {
            assert!((a - b).abs() < 1e-4, "prefill vs decode logits mismatch: {a} vs {b}");
        }

        // Test `truncate_seq`: roll seq 2 back to length 2 and re-run token 2 & 3 -> identical logits!
        backend.truncate_seq(2, 2);
        let rerun = backend
            .forward(&[ForwardItem {
                seq: 2,
                tokens: prompt[2..].to_vec(),
                start_pos: 2,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        for (a, b) in full[0].iter().zip(&rerun[0]) {
            assert!((a - b).abs() < 1e-4, "post-truncate logits mismatch: {a} vs {b}");
        }

        // Test `free_seq` / `release`.
        backend.free_seq(1);
        backend.release(2);
        assert!(backend.kv_caches.is_empty());

        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn synthetic_moe_gguf_forward_with_mmap_overflow_and_embed() {
        let hidden = 32usize;
        let n_ff = 32usize;
        let n_experts = 4usize;
        let vocab = 16usize;
        let n_heads = 4usize;
        let head_dim = hidden / n_heads;

        let pat = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.17).cos()) * 0.2).collect()
        };
        let ones = vec![1.0f32; hidden];

        let bytes = Builder::new()
            .kv("general.architecture", Value::String("qwen3moe".into()))
            .kv("qwen3moe.block_count", Value::U32(1))
            .kv("qwen3moe.embedding_length", Value::U32(hidden as u32))
            .kv("qwen3moe.attention.head_count", Value::U32(n_heads as u32))
            .kv("qwen3moe.attention.head_count_kv", Value::U32(n_heads as u32))
            .kv("qwen3moe.feed_forward_length", Value::U32(n_ff as u32))
            .kv("qwen3moe.expert_count", Value::U32(n_experts as u32))
            .kv("qwen3moe.expert_used_count", Value::U32(2))
            .kv("qwen3moe.vocab_size", Value::U32(vocab as u32))
            .kv("qwen3moe.context_length", Value::U32(64))
            .tensor(
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * vocab, 1.0)),
            )
            .tensor("blk.0.attn_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones))
            .tensor(
                "blk.0.attn_q.weight",
                &[hidden as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * hidden, 2.0)),
            )
            .tensor(
                "blk.0.attn_k.weight",
                &[hidden as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * hidden, 3.0)),
            )
            .tensor(
                "blk.0.attn_v.weight",
                &[hidden as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * hidden, 4.0)),
            )
            .tensor(
                "blk.0.attn_output.weight",
                &[hidden as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * hidden, 5.0)),
            )
            .tensor("blk.0.attn_q_norm.weight", &[head_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; head_dim]))
            .tensor("blk.0.attn_k_norm.weight", &[head_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; head_dim]))
            .tensor("blk.0.ffn_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones))
            .tensor(
                "blk.0.ffn_gate_inp.weight",
                &[hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_experts, 6.0)),
            )
            .tensor(
                "blk.0.ffn_gate_exps.weight",
                &[hidden as u64, n_ff as u64, n_experts as u64],
                GgmlType::Q8_0,
                q8_bytes(&pat(hidden * n_ff * n_experts, 7.0)),
            )
            .tensor(
                "blk.0.ffn_up_exps.weight",
                &[hidden as u64, n_ff as u64, n_experts as u64],
                GgmlType::Q8_0,
                q8_bytes(&pat(hidden * n_ff * n_experts, 8.0)),
            )
            .tensor(
                "blk.0.ffn_down_exps.weight",
                &[n_ff as u64, hidden as u64, n_experts as u64],
                GgmlType::Q8_0,
                q8_bytes(&pat(n_ff * hidden * n_experts, 9.0)),
            )
            .tensor("output_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones))
            .tensor(
                "output.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * vocab, 10.0)),
            )
            .build();

        let dir = std::env::temp_dir().join(format!("tllm-wgpu-moe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("moe.gguf");
        std::fs::write(&path, bytes).unwrap();

        // Force tiny RAM budget so cold MoE experts stream straight from zero-copy mmap!
        let tiny_budget = TieredBudget { vram_bytes: 0, ram_bytes: 4096, allow_mmap_stream: true };
        let mut backend = CpuGgufBackend::load(&path, tiny_budget).unwrap();
        assert!(backend.placement().mmap_bytes > 0, "cold experts must stream from mmap");

        let logits = backend
            .forward(&[ForwardItem {
                seq: 9,
                tokens: vec![1, 2, 3],
                start_pos: 0,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        assert_eq!(logits.len(), 1);
        assert_eq!(logits[0].len(), vocab);
        assert!(logits[0].iter().all(|v| v.is_finite()));

        // Verify `embed()` produces L2-normalized vectors.
        let embs = backend.embed(&[vec![1, 2, 3]]).unwrap();
        assert_eq!(embs.len(), 1);
        assert_eq!(embs[0].len(), hidden);
        let norm: f32 = embs[0].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit L2 norm, got {norm}");

        std::fs::remove_dir_all(dir).ok();
    }
}
