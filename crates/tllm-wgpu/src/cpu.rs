//! Multi-threaded pure-Rust GGUF CPU backend + Strata/LocalMaxxer tiered memory planner.
//!
//! Reuses `tllm_core::ops` and zero-copy `tllm_gguf::Gguf` mmaps so consumer desktops
//! (4–16 GB VRAM, 8–64 GB RAM) can run dense and MoE GGUF models without ever OOMing.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context, Result};
use half::f16;
use serde::{Deserialize, Serialize};
use tllm_core::arch::Arch;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem};
use tllm_core::kv::SeqId;
use tllm_core::ops::{dequant_gguf_row, rms_norm, silu, softcap, squared_relu_clamped};
use tllm_gguf::{GgmlType, Gguf};

mod decode_api;
mod deepseek41;
pub mod deepseek41_synth;
#[cfg(test)]
pub(crate) mod deepseek41_test;
mod dory2;
#[cfg(test)]
pub(crate) mod dory2_test;
mod gemma4;
#[cfg(test)]
pub(crate) mod gemma4_test;
mod glm5;
#[cfg(test)]
pub(crate) use glm5::tests as glm5_test;
mod hy4;
#[cfg(test)]
pub(crate) use hy4::tests as hy4_test;
mod inkling2;
mod ling;
#[cfg(test)]
pub(crate) mod ling_test;
mod minimax_m3;
#[cfg(test)]
pub(crate) use minimax_m3::tests as minimax_m3_test;
pub(crate) mod mimo2;
#[cfg(test)]
pub(crate) mod mimo2_test;
mod nemo_desc;
mod nemochonk;
#[cfg(test)]
pub(crate) mod nemochonk_test;
pub(crate) mod nemotron_h;
#[cfg(test)]
pub(crate) mod nemotron_h_test;
mod qwen4;
#[cfg(test)]
pub(crate) mod qwen4_test;
pub(crate) use decode_api::{DecodeDesc, DecodeFfn, DecodeLayer, DecodeMixer};
pub(crate) use deepseek41::{ds_rope_freqs, DsDesc};
#[doc(hidden)]
pub use deepseek41_synth::build_synthetic_deepseek41_gguf;
pub(crate) use dory2::Dory2Model;
pub(crate) use gemma4::{G4PleDesc, Gemma4Desc};
pub(crate) use glm5::{Glm5Desc, Glm5FfnDesc, Glm5MixDesc, Glm5QDesc};
pub(crate) use hy4::{
    hy4_rope_freqs, Hy4AttnOutDesc, Hy4Desc, Hy4FfnDesc, Hy4GroupedOutADesc, Hy4HcDesc, Hy4HcHeadDesc, Hy4HcKind,
    HY_V4_FLASH_ENGRAM_EPS,
};
pub use inkling2::{build_synthetic_inkling2_loop_gguf, build_synthetic_inkling2_nvfp4_gguf};
pub(crate) use inkling2::{InkDesc, InkLayerDesc, InkLoopDesc, InkWRef};
pub(crate) use ling::{LingDesc, LingFfnDesc, LingMixDesc, LingQDesc};
pub(crate) use minimax_m3::{MmDesc, MmFfnDesc};
pub(crate) use nemo_desc::{NemoDesc, NemoFfnDesc, NemoGdpDesc, NemoIdxDesc, NemoMixDesc, NemoMoeDesc, HC_FLOATS};
pub(crate) use qwen4::{Q4Desc, Q4Hc, Q4Layer, Q4Mix, Q4Moe, Q4Ple};

pub use crate::config::{
    is_supported_architecture, ActKind, DesktopModelConfig, Family, MoeGating, NormKind, RopeKind,
};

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
    /// Number of leading routed experts per MoE layer placed in GPU VRAM (max across tensors in the layer;
    /// use [`Self::vram_experts_for`] for exact per-tensor placement on mixed-quant MoE layers).
    pub vram_experts_per_layer: HashMap<usize, usize>,
    /// Number of additional routed experts per MoE layer cached in host RAM (max across tensors in the layer;
    /// use [`Self::ram_experts_for`] for exact per-tensor placement on mixed-quant MoE layers).
    pub ram_experts_per_layer: HashMap<usize, usize>,
    /// Exact number of leading routed experts placed in GPU VRAM for each MoE expert tensor name.
    #[serde(default)]
    pub vram_experts_per_tensor: HashMap<String, usize>,
    /// Exact number of additional routed experts cached in host RAM for each MoE expert tensor name.
    #[serde(default)]
    pub ram_experts_per_tensor: HashMap<String, usize>,
    pub summary: Vec<TensorPlacement>,
}

impl TieredPlan {
    pub fn tier_of(&self, name: &str) -> Tier {
        self.placements.get(name).copied().unwrap_or(Tier::MmapStream)
    }

    /// Exact leading expert count placed in GPU VRAM for `tensor_name`, falling back to `layer_id`.
    pub fn vram_experts_for(&self, tensor_name: &str, layer_id: usize) -> usize {
        self.vram_experts_per_tensor
            .get(tensor_name)
            .copied()
            .or_else(|| self.vram_experts_per_layer.get(&layer_id).copied())
            .unwrap_or(0)
    }

    /// Exact additional expert count cached in host RAM for `tensor_name`, falling back to `layer_id`.
    pub fn ram_experts_for(&self, tensor_name: &str, layer_id: usize) -> usize {
        self.ram_experts_per_tensor
            .get(tensor_name)
            .copied()
            .or_else(|| self.ram_experts_per_layer.get(&layer_id).copied())
            .unwrap_or(0)
    }
}

/// Key identifying a single routed MoE expert slice across all banks: `(bank_id, expert_idx)`.
pub type ExpertCacheKey = (usize, usize);

/// Runtime telemetry snapshot from [`ExpertLruCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub entry_count: usize,
}

/// Colibri-style bounded byte-budgeted LRU cache for cold MoE expert slices streamed from `Tier::MmapStream`.
///
/// Keeps recently activated routed experts resident in owned host RAM (`Arc<[u8]>`) so repeated
/// token-to-token routing hits avoid cold mmap page faults. 100% safe pure Rust with zero extra deps.
#[derive(Debug)]
pub struct ExpertLruCache {
    max_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: HashMap<ExpertCacheKey, (u64, Arc<[u8]>)>,
    order: BTreeSet<(u64, ExpertCacheKey)>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl ExpertLruCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            order: BTreeSet::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn stats(&self) -> ExpertCacheStats {
        ExpertCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            used_bytes: self.used_bytes,
            max_bytes: self.max_bytes,
            entry_count: self.entries.len(),
        }
    }

    /// Look up a cached expert slice, promoting it to most-recently-used on hit.
    pub fn get(&mut self, key: ExpertCacheKey) -> Option<Arc<[u8]>> {
        if let Some((old_tick, data)) = self.entries.get_mut(&key) {
            self.order.remove(&(*old_tick, key));
            self.tick = self.tick.wrapping_add(1);
            *old_tick = self.tick;
            self.order.insert((self.tick, key));
            self.hits += 1;
            Some(Arc::clone(data))
        } else {
            self.misses += 1;
            None
        }
    }

    /// Insert an expert slice into the LRU cache, evicting least-recently-used entries until it fits.
    /// Returns `None` if `bytes.len() > max_bytes` (or caching is disabled).
    pub fn insert(&mut self, key: ExpertCacheKey, bytes: &[u8]) -> Option<Arc<[u8]>> {
        let len = bytes.len();
        if self.max_bytes == 0 || len == 0 || len > self.max_bytes {
            return None;
        }
        if let Some((old_tick, old_data)) = self.entries.remove(&key) {
            self.order.remove(&(old_tick, key));
            self.used_bytes = self.used_bytes.saturating_sub(old_data.len());
        }
        while self.used_bytes.saturating_add(len) > self.max_bytes {
            let Some(&victim) = self.order.iter().next() else {
                break;
            };
            self.order.remove(&victim);
            if let Some((_, evicted)) = self.entries.remove(&victim.1) {
                self.used_bytes = self.used_bytes.saturating_sub(evicted.len());
                self.evictions += 1;
            }
        }
        let arc: Arc<[u8]> = Arc::from(bytes);
        self.tick = self.tick.wrapping_add(1);
        self.order.insert((self.tick, key));
        self.entries.insert(key, (self.tick, Arc::clone(&arc)));
        self.used_bytes += len;
        Some(arc)
    }

    /// Best-effort cache warm/prefetch for a raw expert slice without perturbing hit/miss counters.
    pub fn prefetch(&mut self, key: ExpertCacheKey, bytes: &[u8]) {
        if !self.entries.contains_key(&key) {
            let _ = self.insert(key, bytes);
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.used_bytes = 0;
    }
}

fn parse_block_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

/// Assign a Strata/LocalMaxxer placement priority (`0` = hottest, `4` = coldest).
fn tensor_priority(name: &str, has_separate_output: bool) -> u8 {
    if name.contains("norm")
        || name.ends_with(".bias")
        || name == "output.weight"
        || (!has_separate_output && name == "token_embd.weight")
        || name == "text_projection.weight"
        || name.contains("ffn_gate_inp")
        || name.contains("shexp")
    {
        0
    } else if name.contains("attn_")
        || name.contains("shortconv")
        || name.contains("short_conv")
        || name.contains("ssm_")
        || name.contains("control_")
        // Inkling-2 looped-core control gates (`loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`): small, hot every pass.
        || name.contains("loop_")
        // Qwen4 hyper-connection mixers (`hc_*`, `output_hc_*`) and PLE projections (`ple_*`): tiny, hot every layer.
        || name.contains("hc_")
        || name.contains(".ple_")
        // Gemma 4 PLE: the per-token table is a cold row gather, the model projection and the per-layer gates are hot.
        || name == "per_layer_model_proj.weight"
        || name.ends_with(".inp_gate.weight")
        || name.ends_with(".proj.weight")
        || name.contains(".indexer.")
        // Qwen4 in-file MTP head (`blk.N.nextn.eh_proj` / output mixer): hot on every draft step.
        || name.contains(".nextn.")
        || name.contains("engram_")
        // Dory2.0 loop-seam state update (`state_update.weight`): applied once per loop.
        || name.starts_with("state_update")
    {
        1
    } else if name.contains("_exps") {
        4
    } else if name.contains("ffn_") {
        2
    } else {
        // Untied embeddings (`token_embd.weight`, `position_embd.weight`, etc.): cheap row gather from RAM/mmap.
        3
    }
}

/// Plan Strata/LocalMaxxer tiered residency across GPU VRAM, host RAM, and zero-copy GGUF mmap.
///
/// Guarantees hot dense projections (`norms`, `lm_head`, `routers`, `shared experts`, `attention`,
/// `shortconv`/`ssm` mixers) get GPU VRAM first, followed by dense FFN layers in order, followed by
/// as many routed MoE experts per layer as fit — overflowing cold layers/experts into host RAM and
/// zero-copy mmap without OOM.
pub fn plan_tiered_placement(
    g: &Gguf,
    _cfg: &DesktopModelConfig,
    budget: TieredBudget,
    max_single_gpu_buffer: u64,
) -> Result<TieredPlan> {
    let mut vram_used = 0u64;
    let mut ram_used = 0u64;
    let mut mmap_bytes = 0u64;
    let mut placements = HashMap::with_capacity(g.tensors.len());
    let mut summary = Vec::with_capacity(g.tensors.len());
    let has_separate_output = g.has_tensor("output.weight");

    // Separate non-MoE-expert tensors from 3D routed expert banks (`*_exps.weight`).
    let mut regular: Vec<(u8, usize, String, u64, GgmlType, bool)> = Vec::new();
    let mut moe_layers: HashMap<usize, Vec<(String, u64, usize, GgmlType)>> = HashMap::new();

    for t in &g.tensors {
        let bytes = t.n_bytes() as u64;
        if t.name.contains("_exps") && t.dims.len() >= 3 {
            let layer = parse_block_index(&t.name).unwrap_or(0);
            let n_exp = t.dims[2] as usize;
            moe_layers.entry(layer).or_default().push((t.name.clone(), bytes, n_exp, t.ty));
        } else {
            let prio = tensor_priority(&t.name, has_separate_output);
            let layer = parse_block_index(&t.name).unwrap_or(usize::MAX);
            // A 2-D weight larger than the storage-binding limit is uploaded as row chunks
            // (`backend::CHUNK_ROW_ALIGN` rows each) as long as one such chunk fits.
            let chunkable =
                t.dims.len() == 2 && (t.ty.bytes_for(t.dims[0]) as u64).saturating_mul(256) <= max_single_gpu_buffer;
            regular.push((prio, layer, t.name.clone(), bytes, t.ty, chunkable));
        }
    }

    // Sort by (priority, layer_index, name) so hot layers & shared structures always win VRAM.
    // Tensors outside any block (`blk.N`: LM head, loop-seam / conditioning weights) rank before the
    // blocks of the same priority: every layer needs them, so they never end up streamed or on the CPU.
    regular.sort_by(|a, b| {
        a.0.cmp(&b.0).then_with(|| a.1.wrapping_add(1).cmp(&b.1.wrapping_add(1))).then_with(|| a.2.cmp(&b.2))
    });

    for (prio, _layer, name, bytes, ty, chunkable) in regular {
        let gpu_eligible = budget.vram_bytes > 0
            && (bytes <= max_single_gpu_buffer || chunkable)
            && crate::shaders::has_wgsl_matvec(ty)
            && prio <= 2; // Keep token embeddings in RAM/mmap unless small; hot matmuls get VRAM first.
                          // The Qwen4 n-gram PLE table (20+ GB, one row gathered per token) is never copied into RAM.
        let row_gather_only = name.contains("per_layer_token_embd") && budget.allow_mmap_stream;
        let tier = if gpu_eligible && vram_used.saturating_add(bytes) <= budget.vram_bytes {
            vram_used += bytes;
            Tier::GpuVram
        } else if row_gather_only {
            mmap_bytes += bytes;
            Tier::MmapStream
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

    // Allocate remaining VRAM -> RAM -> mmap evenly across MoE layers with **per-tensor** GPU
    // eligibility so mixed-quant models (e.g., Unsloth UD-Q4_K_XL combining Q4_K / Q5_K / Q6_K /
    // IQ4_XS / Q8_0 / IQ2_*) keep every WGSL-supported expert tensor hot on GPU instead of
    // kicking the whole layer off Metal/Vulkan/DX12 when one tensor uses an exotic quant.
    let mut vram_experts_per_layer = HashMap::new();
    let mut ram_experts_per_layer = HashMap::new();
    let mut vram_experts_per_tensor = HashMap::new();
    let mut ram_experts_per_tensor = HashMap::new();
    if !moe_layers.is_empty() {
        let mut layer_ids: Vec<usize> = moe_layers.keys().copied().collect();
        layer_ids.sort_unstable();
        let n_moe_layers = layer_ids.len() as u64;
        let rem_vram = budget.vram_bytes.saturating_sub(vram_used);
        let rem_ram = budget.ram_bytes.saturating_sub(ram_used);
        // Every GPU-eligible expert byte of every layer: when that fits the remaining VRAM the even per-layer split
        // below must not strand the headroom of light layers while a heavy mixed-quant layer (Q5_K/Q6_K down banks) is
        // cut short and then streams through the arena (Qwen3.6-35B-A3B-UD-Q4_K_XL in 23 GiB lost half its decode speed).
        let gpu_need: u64 = moe_layers
            .values()
            .flat_map(|ts| ts.iter())
            .filter(|(_, bytes, ne, ty)| {
                budget.vram_bytes > 0
                    && crate::shaders::has_wgsl_matvec(*ty)
                    && bytes / (*ne).max(1) as u64 <= max_single_gpu_buffer
            })
            .map(|(_, bytes, _, _)| *bytes)
            .sum();
        let per_layer_vram = if gpu_need <= rem_vram { u64::MAX } else { rem_vram / n_moe_layers.max(1) };
        let per_layer_ram = rem_ram / n_moe_layers.max(1);

        for lid in layer_ids {
            let tensors = &moe_layers[&lid];
            let mut gpu_ok_bytes_per_exp = 0u64;
            let mut per_tensor_meta: Vec<(usize, u64, bool)> = Vec::with_capacity(tensors.len());
            for (_nm, bytes, ne, ty) in tensors {
                let n_exp = (*ne).max(1);
                let per_exp = (bytes / n_exp as u64).max(1);
                let ok =
                    budget.vram_bytes > 0 && crate::shaders::has_wgsl_matvec(*ty) && per_exp <= max_single_gpu_buffer;
                if ok {
                    gpu_ok_bytes_per_exp = gpu_ok_bytes_per_exp.saturating_add(per_exp);
                }
                per_tensor_meta.push((n_exp, per_exp, ok));
            }

            // 1. Per-tensor GPU VRAM allocation (uniform expert prefix across all GPU-eligible tensors).
            let mut vram_counts = vec![0usize; tensors.len()];
            let mut layer_vram_spent = 0u64;
            if let Some(shared_vram_exps) = per_layer_vram.checked_div(gpu_ok_bytes_per_exp) {
                let shared_vram_exps = shared_vram_exps as usize;
                for (idx, &(n_exp, per_exp, ok)) in per_tensor_meta.iter().enumerate() {
                    if ok {
                        let take = shared_vram_exps.min(n_exp);
                        vram_counts[idx] = take;
                        layer_vram_spent += (take as u64) * per_exp;
                    }
                }
                // Spend any leftover per-layer VRAM on GPU-eligible tensors that still have room.
                let mut vram_left = per_layer_vram.saturating_sub(layer_vram_spent);
                for (idx, &(n_exp, per_exp, ok)) in per_tensor_meta.iter().enumerate() {
                    if ok && vram_counts[idx] < n_exp && vram_left >= per_exp {
                        let extra = ((vram_left / per_exp) as usize).min(n_exp - vram_counts[idx]);
                        vram_counts[idx] += extra;
                        let cost = (extra as u64) * per_exp;
                        vram_left -= cost;
                    }
                }
            }

            // 2. Per-tensor Host RAM allocation for remaining experts.
            let mut ram_counts = vec![0usize; tensors.len()];
            let mut rem_bytes_per_exp = 0u64;
            for (idx, &(n_exp, per_exp, _)) in per_tensor_meta.iter().enumerate() {
                if vram_counts[idx] < n_exp {
                    rem_bytes_per_exp = rem_bytes_per_exp.saturating_add(per_exp);
                }
            }
            let mut layer_ram_spent = 0u64;
            if let Some(shared_ram_exps) = per_layer_ram.checked_div(rem_bytes_per_exp) {
                let shared_ram_exps = shared_ram_exps as usize;
                for (idx, &(n_exp, per_exp, _)) in per_tensor_meta.iter().enumerate() {
                    let after_vram = n_exp - vram_counts[idx];
                    let take = shared_ram_exps.min(after_vram);
                    ram_counts[idx] = take;
                    layer_ram_spent += (take as u64) * per_exp;
                }
                // Top up remaining per-layer RAM across any tensor that still has cold experts.
                let mut ram_left = per_layer_ram.saturating_sub(layer_ram_spent);
                for (idx, &(n_exp, per_exp, _)) in per_tensor_meta.iter().enumerate() {
                    let after = n_exp - vram_counts[idx] - ram_counts[idx];
                    if after > 0 && ram_left >= per_exp {
                        let extra = ((ram_left / per_exp) as usize).min(after);
                        ram_counts[idx] += extra;
                        let cost = (extra as u64) * per_exp;
                        ram_left -= cost;
                    }
                }
            }

            // 3. Record per-tensor & per-layer summaries + enforce `allow_mmap_stream`.
            let mut max_vram_exps = 0usize;
            let mut max_ram_exps = 0usize;
            for (idx, (nm, bytes, _, _)) in tensors.iter().enumerate() {
                let (n_exp, per_exp, _) = per_tensor_meta[idx];
                let v = vram_counts[idx];
                let r = ram_counts[idx];
                let mm = n_exp - v - r;
                if mm > 0 && !budget.allow_mmap_stream {
                    bail!(
                        "MoE tensor '{nm}' (layer {lid}) needs {mm} cold experts streamed from mmap, \
                         but mmap streaming is disabled"
                    );
                }
                vram_used += (v as u64) * per_exp;
                ram_used += (r as u64) * per_exp;
                mmap_bytes += (mm as u64) * per_exp;
                vram_experts_per_tensor.insert(nm.clone(), v);
                ram_experts_per_tensor.insert(nm.clone(), r);
                max_vram_exps = max_vram_exps.max(v);
                max_ram_exps = max_ram_exps.max(r);

                let tier = if v == n_exp {
                    Tier::GpuVram
                } else if v + r == n_exp {
                    Tier::HostRam
                } else {
                    Tier::MmapStream
                };
                placements.insert(nm.clone(), tier);
                summary.push(TensorPlacement { name: nm.clone(), tier, bytes: *bytes, priority: 4 });
            }

            vram_experts_per_layer.insert(lid, max_vram_exps);
            ram_experts_per_layer.insert(lid, max_ram_exps);
        }
    }

    Ok(TieredPlan {
        vram_used,
        ram_used,
        mmap_bytes,
        placements,
        vram_experts_per_layer,
        ram_experts_per_layer,
        vram_experts_per_tensor,
        ram_experts_per_tensor,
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

    #[allow(clippy::too_many_arguments)]
    fn try_causal_attention(
        &self,
        _q: &[f32],
        _k_hist: &[f32],
        _v_hist: &[f32],
        _n_tokens: usize,
        _start_pos: usize,
        _n_qh: usize,
        _n_kvh: usize,
        _hd: usize,
        _window: usize,
        _scale: f32,
        _softcap: f32,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    fn has_gpu_expert(&self, _name: &str, _expert_idx: usize) -> bool {
        false
    }

    /// Run several matmuls that share `n_rows` in ONE GPU command buffer with one readback.
    /// `jobs[i] = (tensor_name, index into xs, n_in, n_out)`. Returns one entry per job:
    /// `Some(out)` when it ran on the GPU, `None` for jobs the caller must run itself.
    fn try_matmul_multi(
        &self,
        jobs: &[(&str, usize, usize, usize)],
        _xs: &[&[f32]],
        _n_rows: usize,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        Ok(vec![None; jobs.len()])
    }

    /// Inkling-2 MoE in ONE command buffer: fused `gate_up` bank, SiTU-GLU, `down` bank, then
    /// weighted accumulation of `(token_row, expert_id, weight)` results into `out`.
    #[allow(clippy::too_many_arguments)]
    fn try_moe_situ_batch(
        &self,
        _gate_up_name: &str,
        _down_name: &str,
        _inp: &[f32],
        _hidden: usize,
        _n_ff: usize,
        _beta: f32,
        _linear_beta: f32,
        _assignments: &[(usize, usize, f32)],
        _out: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }

    /// Execute a batch of `(token_row, expert_id, weight)` MoE FFN assignments on GPU in ONE
    /// command buffer (`gate` + `up` + gated activation + `down`), adding weighted results into `out`.
    #[allow(clippy::too_many_arguments)]
    fn try_moe_ffn_batch(
        &self,
        _gate_name: &str,
        _up_name: &str,
        _down_name: &str,
        _inp: &[f32],
        _hidden: usize,
        _inter: usize,
        _use_gelu: bool,
        _assignments: &[(usize, usize, f32)],
        _out: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }
}

pub(crate) struct CpuOnlyAccel;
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
    /// Per-tensor F32 output multiplier of an NVFP4 weight (its `<name>.scale` sibling, llama.cpp `*_s`); `1.0` otherwise.
    pub scale: f32,
}

/// The `<name>.scale` multiplier of an NVFP4 dense weight (`1.0` when the GGUF has none or the type is not NVFP4).
pub(crate) fn dense_weight_scale(g: &Gguf, name: &str, ty: GgmlType) -> f32 {
    if ty != GgmlType::NVFP4 {
        return 1.0;
    }
    let Some(base) = name.strip_suffix(".weight") else { return 1.0 };
    let Ok(t) = g.tensor(&format!("{base}.scale")) else { return 1.0 };
    let mut v = [0.0f32; 1];
    match g.tensor_bytes(t).ok().and_then(|b| dequant_gguf_row(t.ty, b, &mut v).ok()) {
        Some(()) => v[0],
        None => 1.0,
    }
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
        Ok(Self {
            name: name.to_string(),
            ty: t.ty,
            n_in,
            n_out,
            row_bytes,
            ram,
            scale: dense_weight_scale(g, name, t.ty),
        })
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
        let mut out = if let Some(gpu_out) = accel.try_matmul(&self.name, x, self.n_in, self.n_out, n_rows)? {
            gpu_out
        } else {
            let data = self.bytes(g)?;
            matmul_cpu_mt(self.ty, data, self.n_in, self.n_out, self.row_bytes, x, n_rows, n_threads)?
        };
        if self.scale != 1.0 {
            out.iter_mut().for_each(|v| *v *= self.scale);
        }
        Ok(out)
    }

    /// Several matmuls over `n_rows` inputs in one GPU submit where possible (one sync instead
    /// of one per weight); anything the GPU cannot take runs through [`Self::matmul`].
    pub(crate) fn matmul_multi(
        g: &Gguf,
        accel: &dyn ComputeAccel,
        jobs: &[(&HostWeight, &[f32])],
        n_rows: usize,
        n_threads: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let mut xs: Vec<&[f32]> = Vec::new();
        let mut spec = Vec::with_capacity(jobs.len());
        for (w, x) in jobs {
            let xi = match xs.iter().position(|e| std::ptr::eq(e.as_ptr(), x.as_ptr()) && e.len() == x.len()) {
                Some(i) => i,
                None => {
                    xs.push(x);
                    xs.len() - 1
                }
            };
            spec.push((w.name.as_str(), xi, w.n_in, w.n_out));
        }
        let gpu = accel.try_matmul_multi(&spec, &xs, n_rows)?;
        jobs.iter()
            .zip(gpu)
            .map(|((w, x), out)| match out {
                Some(mut o) => {
                    if w.scale != 1.0 {
                        o.iter_mut().for_each(|v| *v *= w.scale);
                    }
                    Ok(o)
                }
                None => w.matmul(g, accel, x, n_rows, n_threads),
            })
            .collect()
    }
}

/// 3D MoE expert bank `[n_in, n_out, n_experts]` with partial host-RAM caching + zero-copy mmap overflow.
#[derive(Debug)]
struct HostExpertBank {
    bank_id: usize,
    name: String,
    ty: GgmlType,
    n_in: usize,
    n_out: usize,
    n_experts: usize,
    row_bytes: usize,
    expert_bytes: usize,
    /// Optional RAM-cached experts keyed by expert index.
    ram_experts: HashMap<usize, Vec<u8>>,
    /// Experts `start..end` the plan keeps in RAM that are not copied yet ([`CpuGgufBackend::fill_ram_experts`]).
    ram_pending: Option<(usize, usize)>,
    /// Per-expert output multipliers (`.scale` tensor), applied to every CPU result.
    scales: Option<Vec<f32>>,
}

/// The per-expert F32 output multipliers of expert tensor `name` (`blk.N.ffn_down_exps.weight` ->
/// sibling `blk.N.ffn_down_exps.scale`, llama.cpp's `ffn_*_exps_s`): `Ok(None)` when the GGUF has none.
pub(crate) fn expert_scales(g: &Gguf, name: &str, n_experts: usize) -> Result<Option<Vec<f32>>> {
    let Some(base) = name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let Ok(t) = g.tensor(&format!("{base}.scale")) else {
        return Ok(None);
    };
    let n = t.dims.iter().product::<u64>() as usize;
    anyhow::ensure!(n == n_experts, "{base}.scale has {n} entries, expected one per expert ({n_experts})");
    let mut out = vec![0.0f32; n];
    dequant_gguf_row(t.ty, g.tensor_bytes(t)?, &mut out)?;
    Ok(Some(out))
}

impl HostExpertBank {
    fn load(g: &Gguf, name: &str, bank_id: usize, vram_exps: usize, ram_exps: usize) -> Result<Self> {
        Self::load_opt(g, name, bank_id, vram_exps, ram_exps, false)
    }

    /// `defer_ram`: leave the RAM-tier experts to [`Self::fill_ram`] (the GPU graph never reads them).
    fn load_opt(
        g: &Gguf,
        name: &str,
        bank_id: usize,
        vram_exps: usize,
        ram_exps: usize,
        defer_ram: bool,
    ) -> Result<Self> {
        let t = g.tensor(name).with_context(|| format!("missing expert tensor {name}"))?;
        let n_in = *t.dims.first().context("0-d expert")? as usize;
        let n_out = *t.dims.get(1).context("1-d expert")? as usize;
        let n_experts = t.dims.get(2).copied().unwrap_or(1) as usize;
        let row_bytes = t.ty.bytes_for(n_in as u64);
        let expert_bytes = row_bytes * n_out;
        let ram_end = (vram_exps + ram_exps).min(n_experts);
        let mut bank = Self {
            bank_id,
            name: name.to_string(),
            ty: t.ty,
            n_in,
            n_out,
            n_experts,
            row_bytes,
            expert_bytes,
            ram_experts: HashMap::new(),
            ram_pending: (vram_exps < ram_end).then_some((vram_exps, ram_end)),
            scales: expert_scales(g, name, n_experts)?,
        };
        if !defer_ram {
            bank.fill_ram(g)?;
        }
        Ok(bank)
    }

    /// Copy the planned RAM-tier experts out of the mapped file.
    fn fill_ram(&mut self, g: &Gguf) -> Result<()> {
        let Some((start, end)) = self.ram_pending.take() else { return Ok(()) };
        let full = g.tensor_bytes(g.tensor(&self.name)?)?;
        for e in start..end {
            let s = e * self.expert_bytes;
            self.ram_experts.insert(e, full[s..s + self.expert_bytes].to_vec());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_expert(
        &self,
        g: &Gguf,
        accel: &dyn ComputeAccel,
        lru: &Mutex<ExpertLruCache>,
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
        let mut out = self.matmul_expert_cpu(g, lru, expert_idx, x, n_rows, n_threads)?;
        if let Some(s) = self.scales.as_ref().map(|v| v[expert_idx]).filter(|&s| s != 1.0) {
            out.iter_mut().for_each(|v| *v *= s);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_expert_cpu(
        &self,
        g: &Gguf,
        lru: &Mutex<ExpertLruCache>,
        expert_idx: usize,
        x: &[f32],
        n_rows: usize,
        n_threads: usize,
    ) -> Result<Vec<f32>> {
        if let Some(buf) = self.ram_experts.get(&expert_idx) {
            return matmul_cpu_mt(self.ty, buf.as_slice(), self.n_in, self.n_out, self.row_bytes, x, n_rows, n_threads);
        }
        // Cold `Tier::MmapStream` expert: check Colibri bounded LRU cache before touching mmap.
        let key = (self.bank_id, expert_idx);
        if let Ok(mut guard) = lru.lock() {
            if guard.max_bytes() > 0 {
                if let Some(cached) = guard.get(key) {
                    drop(guard);
                    return matmul_cpu_mt(
                        self.ty,
                        &cached,
                        self.n_in,
                        self.n_out,
                        self.row_bytes,
                        x,
                        n_rows,
                        n_threads,
                    );
                }
            }
        }
        let t = g.tensor(&self.name)?;
        let full = g.tensor_bytes(t)?;
        let s = expert_idx * self.expert_bytes;
        let slice = &full[s..s + self.expert_bytes];
        let cached = lru.lock().ok().and_then(|mut guard| guard.insert(key, slice));
        if let Some(buf) = cached {
            matmul_cpu_mt(self.ty, &buf, self.n_in, self.n_out, self.row_bytes, x, n_rows, n_threads)
        } else {
            matmul_cpu_mt(self.ty, slice, self.n_in, self.n_out, self.row_bytes, x, n_rows, n_threads)
        }
    }
}

#[allow(dead_code)]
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

/// Multi-threaded pure-Rust matrix multiply `out[r, o] = dot(w[o, :], x[r, :])`.
///
/// Work is split into small groups of output rows that are pulled dynamically from the shared
/// [`crate::pool`] (no per-call thread spawns, balanced across heterogeneous cores). Each weight
/// row is read from memory **once** and applied to every prompt row, and `Q4_K` / `Q5_K` / `Q6_K` /
/// `Q8_0` use the fused integer kernels in [`crate::qdot`] (activation quantized once to `Q8_K` /
/// `Q8_0`, exactly like llama.cpp). Other quant types dequantize one weight row to `f32` once per
/// row group and reuse it for all activation rows.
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
    use crate::pool::{global_pool, SyncMutPtr};
    let mut out = vec![0.0f32; n_rows * n_out];
    if n_rows == 0 || n_out == 0 {
        return Ok(out);
    }
    if w_bytes.len() < n_out * row_bytes {
        bail!("weight buffer too small: {} < {}", w_bytes.len(), n_out * row_bytes);
    }
    let fused = crate::qdot::has_fused_kernel(ty, n_in);
    let acts = fused.then(|| crate::qdot::QuantActs::new(ty, x, n_in, n_rows));
    // Group size: a few weight rows per task keeps tasks ~50-100 us while staying L1/L2 resident.
    let group = if n_in * n_out >= (1 << 24) { 8 } else { 4 }.min(n_out);
    let n_tasks = n_out.div_ceil(group);
    let optr = SyncMutPtr(out.as_mut_ptr());
    let err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let body = |task: usize| {
        let o0 = task * group;
        let o1 = (o0 + group).min(n_out);
        let mut scratch: Vec<f32> = if acts.is_some() { Vec::new() } else { vec![0.0f32; n_in] };
        for o in o0..o1 {
            let wb = &w_bytes[o * row_bytes..(o + 1) * row_bytes];
            if let Some(a) = &acts {
                for r in 0..n_rows {
                    // SAFETY: each `(r, o)` cell is written by exactly one task (`o` ranges are disjoint).
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — disjoint per-row worker write in parallel CPU matvec thread pool
                    unsafe { *optr.ptr().add(r * n_out + o) = a.dot(ty, wb, r) };
                }
            } else {
                if let Err(e) = dequant_gguf_row(ty, wb, &mut scratch) {
                    *err.lock().unwrap() = Some(e);
                    return;
                }
                for r in 0..n_rows {
                    let xr = &x[r * n_in..(r + 1) * n_in];
                    let mut acc = [0.0f32; 8];
                    let (sc, xc) = (scratch.as_chunks::<8>(), xr.as_chunks::<8>());
                    for (s8, x8) in sc.0.iter().zip(xc.0) {
                        for k in 0..8 {
                            acc[k] += s8[k] * x8[k];
                        }
                    }
                    let mut tail = 0.0f32;
                    for (s, xv) in sc.1.iter().zip(xc.1) {
                        tail += s * xv;
                    }
                    let v = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail;
                    // SAFETY: as above.
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — disjoint per-row worker write in parallel CPU matvec thread pool
                    unsafe { *optr.ptr().add(r * n_out + o) = v };
                }
            }
        }
    };
    if n_threads <= 1 || n_tasks == 1 || n_in * n_out < 16_384 {
        (0..n_tasks).for_each(body);
    } else {
        global_pool().run(n_tasks, body);
    }
    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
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

/// One MoE layer's FFN input rows as seen by the CPU reference forward pass.
pub struct MoeTraceRec {
    pub layer: usize,
    pub rows: usize,
    /// Residual stream before the pre-FFN norm (`rows x hidden`).
    pub resid: Vec<f32>,
    /// Normed FFN input the router saw (`rows x hidden`).
    pub xn: Vec<f32>,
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
        /// `(gate, up, down, scalar_gate)`; Nemotron-H's shared expert has no `gate` (squared-ReLU on `up`).
        shared: Option<(Option<HostWeight>, HostWeight, HostWeight, Option<HostWeight>)>,
    },
    /// Attention / SSM blocks of a Nemotron-H model carry no FFN.
    None,
}

enum AttnGateProj {
    /// Muse-Glimmer: separate `attn_gate.weight` applied to pre-attn normed input.
    Separate(HostWeight),
    /// Qwen3.5 full-attention: `attn_q.weight` outputs `[q_h, gate_h]` interleaved per head.
    PackedInQ,
}

struct AttentionMixer {
    n_kv_heads: usize,
    qkv: QkvProj,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    attn_gate: Option<AttnGateProj>,
    wo: HostWeight,
    bo: Option<Vec<f32>>,
    /// Ripple value residual: V is projected from `lerp(x0, attn_norm(x), blend)` instead of `attn_norm(x)`,
    /// where `x0` is the (scaled) token embedding and `blend = sigmoid(attn_vres_lambda)`.
    vres_blend: Option<f32>,
    /// MiMo-V2 attention extras (sinks, `v_dim != head_dim`, output scale); `None` for every other family.
    mimo: Option<mimo2::MimoAttn>,
}

struct ShortConvMixer {
    in_proj: HostWeight,
    /// Depthwise conv kernel `[hidden, l_cache]` row-major.
    conv_w: Vec<f32>,
    conv_b: Option<Vec<f32>>,
    out_proj: HostWeight,
    l_cache: usize,
}

struct DeltaNetMixer {
    attn_qkv: HostWeight,
    attn_gate: HostWeight,
    ssm_alpha: HostWeight,
    ssm_beta: HostWeight,
    /// `-exp(A_log)` per value head (`[n_v_heads]`).
    ssm_a: Vec<f32>,
    ssm_dt_bias: Option<Vec<f32>>,
    /// Depthwise causal conv1d kernel `[qkv_dim, d_conv]` row-major.
    ssm_conv1d_w: Vec<f32>,
    ssm_conv1d_b: Option<Vec<f32>>,
    ssm_norm_w: Vec<f32>,
    ssm_out: HostWeight,
    d_conv: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
}

#[allow(clippy::large_enum_variant)]
enum MixerProj {
    Attention(AttentionMixer),
    ShortConv(ShortConvMixer),
    DeltaNet(DeltaNetMixer),
    /// Nemotron-H Mamba-2 selective state-space mixer.
    Mamba2(nemotron_h::Mamba2Mixer),
    /// Dory2.0 Gated DeltaProduct (multi-Householder delta rule) mixer.
    DeltaProduct(dory2::DeltaProductMixer),
    /// Nemotron-H FFN/MoE blocks carry no sequence mixer.
    None,
}

struct DesktopLayer {
    has_pre_attn_norm: bool,
    attn_norm_w: Vec<f32>,
    attn_norm_b: Option<Vec<f32>>,
    mixer: MixerProj,
    post_attn_norm_w: Option<Vec<f32>>,
    post_attn_norm_b: Option<Vec<f32>>,
    ffn_norm_w: Option<Vec<f32>>,
    ffn_norm_b: Option<Vec<f32>>,
    ffn: FfnProj,
    post_ffn_norm_w: Option<Vec<f32>>,
    post_ffn_norm_b: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct LayerRecurrentState {
    /// Rolling causal conv buffer (oldest first):
    /// - LFM2 short-conv: `[(l_cache - 1) * hidden]`
    /// - Qwen3.5 DeltaNet: `[(d_conv - 1) * qkv_dim]`
    conv: Vec<f32>,
    /// Qwen3.5 DeltaNet state matrix `[n_v_heads * head_k_dim * head_v_dim]`.
    delta_s: Vec<f32>,
}

/// Per-sequence KV cache + recurrent mixer state with snapshot-backed `truncate_seq` rollback.
#[derive(Debug, Default)]
struct SeqState {
    /// `k[layer]` and `v[layer]` hold `len * kv_dims[layer]` floats (`0` for recurrent layers).
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    recurrent: Vec<Option<LayerRecurrentState>>,
    /// Bounded history of `(pos, recurrent_state_snapshot)` for exact rollback.
    snapshots: Vec<(usize, Vec<Option<LayerRecurrentState>>)>,
    len: usize,
    /// `recurrent` is behind the GPU's copy (plain GPU decode steps do not read the recurrent state back; the GPU
    /// keeps its own snapshot ring for rollback). Cleared by the next host commit.
    recurrent_gpu_ahead: bool,
}

impl SeqState {
    fn new(n_layers: usize, initial_recurrent: &[Option<LayerRecurrentState>]) -> Self {
        Self {
            k: vec![Vec::new(); n_layers],
            v: vec![Vec::new(); n_layers],
            recurrent: initial_recurrent.to_vec(),
            snapshots: Vec::new(),
            len: 0,
            recurrent_gpu_ahead: false,
        }
    }

    fn truncate(
        &mut self,
        new_len: usize,
        kv_dims: &[usize],
        has_recurrent: bool,
        initial_recurrent: &[Option<LayerRecurrentState>],
    ) {
        if new_len >= self.len {
            return;
        }
        self.len = new_len;
        for (il, &kvd) in kv_dims.iter().enumerate() {
            if kvd > 0 {
                let keep = new_len * kvd;
                self.k[il].truncate(keep);
                self.v[il].truncate(keep);
            }
        }
        if has_recurrent {
            if new_len == 0 {
                self.recurrent = initial_recurrent.to_vec();
                self.snapshots.clear();
            } else if let Some(pos_idx) = self.snapshots.iter().rposition(|(pos, _)| *pos == new_len) {
                self.recurrent = self.snapshots[pos_idx].1.clone();
                self.snapshots.truncate(pos_idx + 1);
                self.recurrent_gpu_ahead = false;
            } else if self.recurrent_gpu_ahead {
                // The GPU restores this position from its own snapshot ring; the host copy is not used.
                self.recurrent = initial_recurrent.to_vec();
                self.snapshots.retain(|(pos, _)| *pos < new_len);
            } else {
                tracing::warn!(
                    new_len,
                    "no exact recurrent state snapshot available for truncate_seq; resetting recurrent state to zero"
                );
                self.recurrent = initial_recurrent.to_vec();
                self.snapshots.retain(|(pos, _)| *pos < new_len);
            }
        }
    }

    fn save_snapshot(&mut self, pos: usize, max_snapshots: usize) {
        if max_snapshots == 0 {
            return;
        }
        self.snapshots.retain(|(p, _)| *p < pos);
        self.snapshots.push((pos, self.recurrent.clone()));
        if self.snapshots.len() > max_snapshots {
            let drop_n = self.snapshots.len() - max_snapshots;
            self.snapshots.drain(0..drop_n);
        }
    }
}

pub(crate) type ForwardOut = (Vec<Vec<f32>>, Option<Vec<f32>>);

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
    inkling2: Option<inkling2::Inkling2Model>,
    /// Qwen4-35B-A3B (`qwen4exp`): hyper-connections + Gated DeltaNet + QSA attention + PLE + MoE.
    qwen4: Option<qwen4::Qwen4Model>,
    /// Gemma 4 (`gemma4`): PLE + per-layer head dim + shared KV layer program.
    gemma4: Option<gemma4::Gemma4Model>,
    dsv41: Option<deepseek41::Dsv41Model>,
    /// NemoChonk hyper-connection / latent-MoE extras (`nemochonk`).
    nemochonk: Option<nemochonk::NemoModel>,
    /// Ling-3.2-Air (`bailingmoe3`): Kimi-Delta-Attention + absorbed MLA + group-limited MoE.
    ling: Option<ling::LingModel>,
    /// MiniMax-M3.1-Flash (`minimax-m3`): dense GQA (phase 1) + SwiGLU-OAI + dense/MoE FFN.
    minimax_m3: Option<minimax_m3::MiniMaxM3Model>,
    glm5: Option<glm5::Glm5Model>,
    hy4: Option<hy4::Hy4Model>,
    /// Dory2.0 loop machinery; `layers` stay physical while `kv_dims` / `initial_recurrent` / `SeqState` are per *virtual* layer.
    dory2: Option<Dory2Model>,
    /// Per-sequence Dory2 loop count `K`.
    seq_loops: HashMap<SeqId, usize>,
    /// Some layer reads a value residual (Ripple): the forward keeps the scaled embeddings as `x0`.
    has_vres: bool,
    output_norm_w: Option<Vec<f32>>,
    output_norm_b: Option<Vec<f32>>,
    output: Option<HostWeight>,
    rope_freqs: Option<Vec<f32>>,
    kv_dims: Vec<usize>,
    has_recurrent: bool,
    initial_recurrent: Vec<Option<LayerRecurrentState>>,
    max_recurrent_snapshots: usize,
    /// The GPU graph owns the recurrent (DeltaNet / Mamba) state, so the host copy never advances and a per-token
    /// host snapshot of it (19 ms per token on Qwen3-Coder-Next) is pure cost.
    gpu_recurrent_state: std::sync::atomic::AtomicBool,
    kv_caches: HashMap<SeqId, SeqState>,
    expert_lru: Mutex<ExpertLruCache>,
    moe_trace: Mutex<Option<Vec<MoeTraceRec>>>,
    drafter: Option<crate::spec::DesktopDrafter>,
    n_threads: usize,
    num_kv_blocks: usize,
    block_size: usize,
}

impl CpuGgufBackend {
    /// Load a GGUF model for pure-Rust multi-threaded CPU execution under `budget`.
    pub fn load(path: &Path, budget: TieredBudget) -> Result<Self> {
        let gguf = Arc::new(crate::arch_fix::open_gguf(path)?);
        let cfg = DesktopModelConfig::from_gguf(&gguf)?;
        cfg.ensure_supported()?;
        // CPU-only backend places 0 bytes in GPU VRAM.
        let cpu_budget =
            TieredBudget { vram_bytes: 0, ram_bytes: budget.ram_bytes, allow_mmap_stream: budget.allow_mmap_stream };
        let plan = plan_tiered_placement(&gguf, &cfg, cpu_budget, 0)?;
        Self::from_parts(gguf, cfg, plan)
    }

    pub(crate) fn from_parts(gguf: Arc<Gguf>, cfg: DesktopModelConfig, plan: TieredPlan) -> Result<Self> {
        Self::from_parts_opts(gguf, cfg, plan, false)
    }

    /// [`Self::from_parts`] for the GPU path: the CPU-only RAM copies of the planned RAM-tier experts (tens of GB,
    /// minutes of copying) are skipped. Call [`Self::fill_ram_experts`] if no GPU graph takes the model.
    pub(crate) fn from_parts_gpu(gguf: Arc<Gguf>, cfg: DesktopModelConfig, plan: TieredPlan) -> Result<Self> {
        Self::from_parts_opts(gguf, cfg, plan, true)
    }

    /// Copy the RAM-tier experts that [`Self::from_parts_gpu`] left out.
    pub(crate) fn fill_ram_experts(&mut self) -> Result<()> {
        let gguf = self.gguf.clone();
        for l in &mut self.layers {
            if let FfnProj::Moe { gate_exps, up_exps, down_exps, .. } = &mut l.ffn {
                for b in gate_exps.iter_mut().chain([up_exps, down_exps]) {
                    b.fill_ram(&gguf)?;
                }
            }
        }
        Ok(())
    }

    fn from_parts_opts(gguf: Arc<Gguf>, cfg: DesktopModelConfig, plan: TieredPlan, defer_ram: bool) -> Result<Self> {
        cfg.ensure_supported()?;
        let token_embd = HostWeight::load(&gguf, "token_embd.weight", &plan)?;
        let pos_embd = gguf
            .has_tensor("position_embd.weight")
            .then(|| HostWeight::load(&gguf, "position_embd.weight", &plan))
            .transpose()?;
        // LiquidAI's LFM2 GGUFs name the final norm `token_embd_norm` (llama.cpp `tok_norm`, applied
        // to the last hidden state as `result_norm`); there is no `output_norm` tensor.
        let lfm2_final_norm = cfg.family == Family::Lfm2
            && gguf.has_tensor("token_embd_norm.weight")
            && !gguf.has_tensor("output_norm.weight");
        let embd_norm_w = if lfm2_final_norm { None } else { load_opt_f32_vec(&gguf, "token_embd_norm.weight")? }
            .or_else(|| cfg.embd_rms_norm.then(|| vec![1.0f32; cfg.hidden]));
        let embd_norm_b = load_opt_f32_vec(&gguf, "token_embd_norm.bias")?;
        let rope_freqs = load_opt_f32_vec(&gguf, "rope_freqs.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut kv_dims = Vec::with_capacity(cfg.n_layers);
        let mut initial_recurrent = Vec::with_capacity(cfg.n_layers);
        let mut has_recurrent = false;
        let mut snapshot_bytes = 0usize;
        let mut next_bank_id = 0usize;
        let mut inkling2_model = None;
        let mut has_vres = false;

        let mut dory2_model = None;
        if cfg.family == Family::Dory2 {
            let (l, m, kvd, init, snap) = dory2::load(&gguf, &cfg, &plan)?;
            layers = l;
            kv_dims = kvd;
            initial_recurrent = init;
            snapshot_bytes = snap;
            has_recurrent = true;
            dory2_model = Some(m);
        }
        if cfg.family == Family::Inkling2 {
            let m = inkling2::Inkling2Model::load(&gguf, &cfg, &plan)?;
            kv_dims = m.slot_kv_dims().to_vec();
            initial_recurrent = m.initial_recurrent().to_vec();
            has_recurrent = true;
            snapshot_bytes = m.snapshot_bytes();
            inkling2_model = Some(m);
        }

        let mut qwen4_model = None;
        if cfg.family == Family::Qwen4 {
            let m = qwen4::Qwen4Model::load(&gguf, &cfg, &plan, &mut next_bank_id)?;
            kv_dims = m.kv_dims.clone();
            initial_recurrent = m.initial.clone();
            has_recurrent = true;
            snapshot_bytes = m.snapshot_bytes;
            qwen4_model = Some(m);
        }

        let mut gemma4_model = None;
        if cfg.family == Family::Gemma4 {
            let m = gemma4::Gemma4Model::load(&gguf, &cfg, &plan)?;
            kv_dims = m.kv_dims.clone();
            initial_recurrent = (0..cfg.n_layers).map(|_| None).collect();
            gemma4_model = Some(m);
        }
        let mut dsv41_model = None;
        if cfg.family == Family::DeepSeek41 {
            let m = deepseek41::Dsv41Model::load(&gguf, &cfg, &plan, &mut next_bank_id)?;
            kv_dims = m.kv_dims.clone();
            dsv41_model = Some(m);
        }

        let mut nemo_model = None;
        if cfg.family == Family::NemoChonk {
            let (l, m, kvd, init, snap) = nemochonk::load(&gguf, &cfg, &plan, &mut next_bank_id)?;
            layers = l;
            kv_dims = kvd;
            initial_recurrent = init;
            snapshot_bytes = snap;
            has_recurrent = true;
            nemo_model = Some(m);
        }

        let mut ling_model = None;
        if cfg.family == Family::Ling {
            let m = ling::LingModel::load(&gguf, &cfg, &plan, &mut next_bank_id)?;
            kv_dims = m.kv_dims.clone();
            initial_recurrent = m.initial.clone();
            has_recurrent = true;
            snapshot_bytes = m.snapshot_bytes;
            ling_model = Some(m);
        }

        let mut minimax_m3_model = None;
        if cfg.family == Family::MiniMaxM3 {
            let m = minimax_m3::MiniMaxM3Model::load(&gguf, &cfg, &plan, &mut next_bank_id, defer_ram)?;
            kv_dims = m.kv_dims.clone();
            initial_recurrent = vec![None; cfg.n_layers];
            minimax_m3_model = Some(m);
        }

        let mut glm5_model = None;
        if cfg.family == Family::Glm5 {
            let m = glm5::Glm5Model::load(&gguf, &cfg, &plan, &mut next_bank_id, defer_ram)?;
            kv_dims = m.kv_dims.clone();
            initial_recurrent = m.initial.clone();
            has_recurrent = true;
            snapshot_bytes = m.snapshot_bytes;
            glm5_model = Some(m);
        }

        let mut hy4_model = None;
        if cfg.family == Family::Hy4 {
            let m = hy4::Hy4Model::load(&gguf, &cfg, &plan, &mut next_bank_id, defer_ram)?;
            kv_dims = m.kv_dims.clone();
            initial_recurrent = vec![None; cfg.n_layers];
            hy4_model = Some(m);
        }

        for i in 0..if inkling2_model.is_some()
            || dory2_model.is_some()
            || qwen4_model.is_some()
            || dsv41_model.is_some()
            || nemo_model.is_some()
            || ling_model.is_some()
            || gemma4_model.is_some()
            || minimax_m3_model.is_some()
            || glm5_model.is_some()
            || hy4_model.is_some()
        {
            0
        } else {
            cfg.n_layers
        } {
            if cfg.family == Family::NemotronH {
                let (layer, kv_dim, rec, snap) = nemotron_h::load_layer(&gguf, &cfg, &plan, i, &mut next_bank_id)?;
                has_recurrent |= rec.is_some();
                snapshot_bytes += snap;
                kv_dims.push(kv_dim);
                initial_recurrent.push(rec);
                layers.push(layer);
                continue;
            }
            let p = format!("blk.{i}");
            let has_pre_attn_norm = gguf.has_tensor(&format!("{p}.attn_norm.weight"));
            let attn_norm_w = load_opt_f32_vec(&gguf, &format!("{p}.attn_norm.weight"))?
                .or(load_opt_f32_vec(&gguf, &format!("{p}.attn_output_norm.weight"))?)
                .with_context(|| format!("missing attn norm weight on layer {i}"))?;
            let attn_norm_b = load_opt_f32_vec(&gguf, &format!("{p}.attn_norm.bias"))?;

            let is_rec = cfg.is_recurrent.get(i).copied().unwrap_or(false);
            let (mixer, layer_kv_dim, layer_rec) = if is_rec && cfg.family == Family::Lfm2 {
                let in_proj = HostWeight::load(&gguf, &format!("{p}.shortconv.in_proj.weight"), &plan)?;
                if in_proj.n_out != 3 * cfg.hidden {
                    bail!(
                        "layer {i} shortconv.in_proj.weight n_out={} != 3 * hidden ({})",
                        in_proj.n_out,
                        3 * cfg.hidden
                    );
                }
                let conv_w = load_f32_vec(&gguf, &format!("{p}.shortconv.conv.weight"))?;
                let l_cache = cfg.shortconv_l_cache.max(1);
                if conv_w.len() != cfg.hidden * l_cache {
                    bail!(
                        "layer {i} shortconv.conv.weight len={} != hidden * l_cache ({})",
                        conv_w.len(),
                        cfg.hidden * l_cache
                    );
                }
                let conv_b = load_opt_f32_vec(&gguf, &format!("{p}.shortconv.conv.bias"))?;
                let out_proj = HostWeight::load(&gguf, &format!("{p}.shortconv.out_proj.weight"), &plan)?;
                let conv_state_len = l_cache.saturating_sub(1) * cfg.hidden;
                has_recurrent = true;
                snapshot_bytes += conv_state_len * std::mem::size_of::<f32>();
                (
                    MixerProj::ShortConv(ShortConvMixer { in_proj, conv_w, conv_b, out_proj, l_cache }),
                    0,
                    Some(LayerRecurrentState { conv: vec![0.0; conv_state_len], delta_s: Vec::new() }),
                )
            } else if is_rec && cfg.family == Family::Qwen35 {
                let attn_qkv = HostWeight::load(&gguf, &format!("{p}.attn_qkv.weight"), &plan)?;
                let attn_gate = HostWeight::load(&gguf, &format!("{p}.attn_gate.weight"), &plan)?;
                let ssm_alpha = HostWeight::load(&gguf, &format!("{p}.ssm_alpha.weight"), &plan)?;
                let ssm_beta = HostWeight::load(&gguf, &format!("{p}.ssm_beta.weight"), &plan)?;
                let ssm_a = load_f32_vec(&gguf, &format!("{p}.ssm_a"))?;
                let ssm_dt_bias = load_opt_f32_vec(&gguf, &format!("{p}.ssm_dt.bias"))?;
                let ssm_conv1d_w = load_f32_vec(&gguf, &format!("{p}.ssm_conv1d.weight"))?;
                let ssm_conv1d_b = load_opt_f32_vec(&gguf, &format!("{p}.ssm_conv1d.bias"))?;
                let ssm_norm_w = load_f32_vec(&gguf, &format!("{p}.ssm_norm.weight"))?;
                let ssm_out = HostWeight::load(&gguf, &format!("{p}.ssm_out.weight"), &plan)?;

                let d_conv = cfg.ssm_d_conv.max(1);
                let n_k_heads = cfg.ssm_n_group.max(1);
                let n_v_heads = cfg.ssm_dt_rank.max(1);
                let head_k_dim = cfg.ssm_d_state.max(1);
                let head_v_dim = cfg.ssm_d_inner / n_v_heads;
                let qkv_dim = 2 * n_k_heads * head_k_dim + n_v_heads * head_v_dim;
                if attn_qkv.n_out != qkv_dim {
                    bail!("layer {i} DeltaNet attn_qkv n_out={} != expected qkv_dim={qkv_dim}", attn_qkv.n_out);
                }
                if attn_gate.n_out != n_v_heads * head_v_dim {
                    bail!(
                        "layer {i} DeltaNet attn_gate n_out={} != expected v_dim={}",
                        attn_gate.n_out,
                        n_v_heads * head_v_dim
                    );
                }
                if ssm_conv1d_w.len() != qkv_dim * d_conv {
                    bail!(
                        "layer {i} DeltaNet ssm_conv1d.weight len={} != qkv_dim * d_conv ({})",
                        ssm_conv1d_w.len(),
                        qkv_dim * d_conv
                    );
                }
                if ssm_a.len() != n_v_heads {
                    bail!("layer {i} DeltaNet ssm_a len={} != n_v_heads={n_v_heads}", ssm_a.len());
                }
                if ssm_norm_w.len() != head_v_dim {
                    bail!("layer {i} DeltaNet ssm_norm len={} != head_v_dim={head_v_dim}", ssm_norm_w.len());
                }

                let conv_state_len = d_conv.saturating_sub(1) * qkv_dim;
                let delta_s_len = n_v_heads * head_k_dim * head_v_dim;
                has_recurrent = true;
                snapshot_bytes += (conv_state_len + delta_s_len) * std::mem::size_of::<f32>();
                (
                    MixerProj::DeltaNet(DeltaNetMixer {
                        attn_qkv,
                        attn_gate,
                        ssm_alpha,
                        ssm_beta,
                        ssm_a,
                        ssm_dt_bias,
                        ssm_conv1d_w,
                        ssm_conv1d_b,
                        ssm_norm_w,
                        ssm_out,
                        d_conv,
                        n_k_heads,
                        n_v_heads,
                        head_k_dim,
                        head_v_dim,
                    }),
                    0,
                    Some(LayerRecurrentState { conv: vec![0.0; conv_state_len], delta_s: vec![0.0; delta_s_len] }),
                )
            } else {
                let n_kv = cfg.n_kv_heads_per_layer.get(i).copied().unwrap_or(cfg.n_kv_heads).max(1);
                let q_dim = cfg.n_q_heads * cfg.head_dim;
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
                let packed_q_gate = matches!(&qkv, QkvProj::Separate { wq, .. } if wq.n_out == 2 * q_dim);
                let attn_gate = if packed_q_gate {
                    Some(AttnGateProj::PackedInQ)
                } else if gguf.has_tensor(&format!("{p}.attn_gate.weight")) {
                    Some(AttnGateProj::Separate(HostWeight::load(&gguf, &format!("{p}.attn_gate.weight"), &plan)?))
                } else {
                    None
                };
                let wo = HostWeight::load(&gguf, &format!("{p}.attn_output.weight"), &plan)?;
                let bo = load_opt_f32_vec(&gguf, &format!("{p}.attn_output.bias"))?;
                // Ripple value residual: `sigmoid(lambda)` from the per-layer scalar tensor, else the
                // pre-computed `attention.value_residual_blend[il]` metadata (negative = disabled).
                let vres_blend = match load_opt_f32_vec(&gguf, &format!("{p}.attn_vres_lambda.weight"))? {
                    Some(l) if !l.is_empty() => Some(1.0 / (1.0 + (-l[0]).exp())),
                    _ => cfg.vres_blend.get(i).copied().filter(|&b| b >= 0.0),
                };
                has_vres |= vres_blend.is_some();
                let mimo = mimo2::MimoAttn::load(&gguf, &cfg, &p)?;
                (
                    MixerProj::Attention(AttentionMixer {
                        n_kv_heads: n_kv,
                        qkv,
                        q_norm,
                        k_norm,
                        attn_gate,
                        wo,
                        bo,
                        vres_blend,
                        mimo,
                    }),
                    n_kv * cfg.head_dim,
                    None,
                )
            };

            // Norm placement follows llama.cpp per family:
            // - Qwen3.5 uses `post_attention_norm.weight` as the pre-FFN norm (no sandwich norms).
            // - LFM2 has no sandwich norms (only `attn_norm` and `ffn_norm`).
            // - Muse-Glimmer has full sandwich norms (`post_attention_norm` and `post_ffw_norm`, eps 1e-8).
            let (post_attn_norm_w, post_attn_norm_b, ffn_norm_w, ffn_norm_b) = match cfg.family {
                Family::Qwen35 => {
                    let ffn_nw = load_opt_f32_vec(&gguf, &format!("{p}.ffn_norm.weight"))?
                        .or(load_opt_f32_vec(&gguf, &format!("{p}.post_attention_norm.weight"))?);
                    let ffn_nb = load_opt_f32_vec(&gguf, &format!("{p}.ffn_norm.bias"))?
                        .or(load_opt_f32_vec(&gguf, &format!("{p}.post_attention_norm.bias"))?);
                    (None, None, ffn_nw, ffn_nb)
                }
                Family::Lfm2
                | Family::Inkling2
                | Family::NemotronH
                | Family::Dory2
                | Family::Qwen4
                | Family::NemoChonk
                | Family::Ling
                | Family::DeepSeek41
                | Family::Gemma4
                | Family::MiniMaxM3
                | Family::Glm5
                | Family::Hy4 => (
                    None,
                    None,
                    load_opt_f32_vec(&gguf, &format!("{p}.ffn_norm.weight"))?,
                    load_opt_f32_vec(&gguf, &format!("{p}.ffn_norm.bias"))?,
                ),
                Family::MuseGlimmer | Family::Ripple | Family::Generic | Family::Mimo2 => {
                    let pan_w = load_opt_f32_vec(&gguf, &format!("{p}.post_attention_norm.weight"))?
                        .or(load_opt_f32_vec(&gguf, &format!("{p}.attn_post_norm.weight"))?)
                        .or(load_opt_f32_vec(&gguf, &format!("{p}.attn_output_norm.weight"))?);
                    let pan_b = load_opt_f32_vec(&gguf, &format!("{p}.post_attention_norm.bias"))?
                        .or(load_opt_f32_vec(&gguf, &format!("{p}.attn_output_norm.bias"))?);
                    let ffn_nw = load_opt_f32_vec(&gguf, &format!("{p}.ffn_norm.weight"))?;
                    let ffn_nb = load_opt_f32_vec(&gguf, &format!("{p}.ffn_norm.bias"))?;
                    (pan_w, pan_b, ffn_nw, ffn_nb)
                }
            };

            let ffn = if gguf.has_tensor(&format!("{p}.ffn_gate_inp.weight"))
                && gguf.has_tensor(&format!("{p}.ffn_up_exps.weight"))
            {
                let router = HostWeight::load(&gguf, &format!("{p}.ffn_gate_inp.weight"), &plan)?;
                let router_bias = load_opt_f32_vec(&gguf, &format!("{p}.exp_probs_b.bias"))?;
                let gate_name = format!("{p}.ffn_gate_exps.weight");
                let up_name = format!("{p}.ffn_up_exps.weight");
                let down_name = format!("{p}.ffn_down_exps.weight");
                let gate_exps = if gguf.has_tensor(&gate_name) {
                    let bid = next_bank_id;
                    next_bank_id += 1;
                    Some(HostExpertBank::load_opt(
                        &gguf,
                        &gate_name,
                        bid,
                        plan.vram_experts_for(&gate_name, i),
                        plan.ram_experts_for(&gate_name, i),
                        defer_ram,
                    )?)
                } else {
                    None
                };
                let up_bid = next_bank_id;
                next_bank_id += 1;
                let up_exps = HostExpertBank::load_opt(
                    &gguf,
                    &up_name,
                    up_bid,
                    plan.vram_experts_for(&up_name, i),
                    plan.ram_experts_for(&up_name, i),
                    defer_ram,
                )?;
                let down_bid = next_bank_id;
                next_bank_id += 1;
                let down_exps = HostExpertBank::load_opt(
                    &gguf,
                    &down_name,
                    down_bid,
                    plan.vram_experts_for(&down_name, i),
                    plan.ram_experts_for(&down_name, i),
                    defer_ram,
                )?;
                let n_experts = up_exps.n_experts;
                let shared = if gguf.has_tensor(&format!("{p}.ffn_up_shexp.weight")) {
                    let sg = gguf
                        .has_tensor(&format!("{p}.ffn_gate_shexp.weight"))
                        .then(|| HostWeight::load(&gguf, &format!("{p}.ffn_gate_shexp.weight"), &plan))
                        .transpose()?;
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

            let (post_ffn_norm_w, post_ffn_norm_b) = match cfg.family {
                Family::Qwen35
                | Family::Lfm2
                | Family::Inkling2
                | Family::NemotronH
                | Family::Dory2
                | Family::Qwen4
                | Family::NemoChonk
                | Family::Ling
                | Family::DeepSeek41
                | Family::Gemma4
                | Family::MiniMaxM3
                | Family::Glm5
                | Family::Hy4 => (None, None),
                Family::MuseGlimmer | Family::Ripple | Family::Generic | Family::Mimo2 => {
                    let w = load_opt_f32_vec(&gguf, &format!("{p}.post_ffw_norm.weight"))?
                        .or(load_opt_f32_vec(&gguf, &format!("{p}.ffn_post_norm.weight"))?)
                        .or(load_opt_f32_vec(&gguf, &format!("{p}.layer_output_norm.weight"))?);
                    let b = load_opt_f32_vec(&gguf, &format!("{p}.post_ffw_norm.bias"))?
                        .or(load_opt_f32_vec(&gguf, &format!("{p}.layer_output_norm.bias"))?);
                    (w, b)
                }
            };

            kv_dims.push(layer_kv_dim);
            initial_recurrent.push(layer_rec);
            layers.push(DesktopLayer {
                has_pre_attn_norm,
                attn_norm_w,
                attn_norm_b,
                mixer,
                post_attn_norm_w,
                post_attn_norm_b,
                ffn_norm_w,
                ffn_norm_b,
                ffn,
                post_ffn_norm_w,
                post_ffn_norm_b,
            });
        }

        let output_norm_w = if lfm2_final_norm {
            load_opt_f32_vec(&gguf, "token_embd_norm.weight")?
        } else {
            load_opt_f32_vec(&gguf, "output_norm.weight")?
        };
        let output_norm_b = load_opt_f32_vec(&gguf, "output_norm.bias")?;
        let output = if gguf.has_tensor("output.weight") {
            Some(HostWeight::load(&gguf, "output.weight", &plan)?)
        } else if gguf.has_tensor("text_projection.weight") {
            Some(HostWeight::load(&gguf, "text_projection.weight", &plan)?)
        } else {
            None
        };

        let max_recurrent_snapshots =
            if has_recurrent { ((256 * 1024 * 1024) / snapshot_bytes.max(1)).clamp(2, 64) } else { 0 };
        let expert_lru_bytes = if plan.mmap_bytes > 0 { (plan.mmap_bytes as usize).min(128 * 1024 * 1024) } else { 0 };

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
            inkling2: inkling2_model,
            qwen4: qwen4_model,
            gemma4: gemma4_model,
            dsv41: dsv41_model,
            nemochonk: nemo_model,
            ling: ling_model,
            minimax_m3: minimax_m3_model,
            glm5: glm5_model,
            hy4: hy4_model,
            dory2: dory2_model,
            seq_loops: HashMap::new(),
            has_vres,
            output_norm_w,
            output_norm_b,
            output,
            rope_freqs,
            kv_dims,
            has_recurrent,
            initial_recurrent,
            max_recurrent_snapshots,
            gpu_recurrent_state: std::sync::atomic::AtomicBool::new(false),
            kv_caches: HashMap::new(),
            expert_lru: Mutex::new(ExpertLruCache::new(expert_lru_bytes)),
            moe_trace: Mutex::new(None),
            drafter: None,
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

    /// Start (or stop with `false`) recording the MoE routing inputs of every forward pass, for
    /// offline expert-predictor evaluation (`examples/expert_trace.rs`).
    pub fn set_moe_trace(&self, on: bool) {
        *self.moe_trace.lock().unwrap_or_else(|e| e.into_inner()) = on.then(Vec::new);
    }

    /// Take the records gathered since [`Self::set_moe_trace`] (one per MoE layer per forward call).
    pub fn take_moe_trace(&self) -> Vec<MoeTraceRec> {
        self.moe_trace.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// `(n_experts, top_k)` of every layer; `None` for layers without routed experts.
    pub fn moe_layer_shapes(&self) -> Vec<Option<(usize, usize)>> {
        self.layers
            .iter()
            .map(|l| match &l.ffn {
                FfnProj::Moe { n_experts, .. } => Some((*n_experts, self.cfg.n_experts_used.clamp(1, *n_experts))),
                _ => None,
            })
            .collect()
    }

    /// Router outputs MoE layer `layer` computes for the already-normed FFN inputs `xn`
    /// (`rows x hidden`): `(ranks, probs)`, `n_experts` per row each. `ranks` (probability plus
    /// selection bias) is what the top-k is taken over; `probs` is the gate weight.
    pub fn moe_router_scores(&self, layer: usize, xn: &[f32], rows: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let FfnProj::Moe { router, router_bias, n_experts, .. } = &self.layers[layer].ffn else {
            bail!("layer {layer} is not a MoE layer");
        };
        let logits = router.matmul(&self.gguf, &CpuOnlyAccel, xn, rows, self.n_threads)?;
        let gating = self.cfg.moe_gating;
        let mut ranks = Vec::with_capacity(rows * n_experts);
        let mut probs = Vec::with_capacity(rows * n_experts);
        for r in 0..rows {
            let l = &logits[r * n_experts..(r + 1) * n_experts];
            let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = l.iter().map(|&v| (v - mx).exp()).sum::<f32>().max(1e-12);
            for (i, &v) in l.iter().enumerate() {
                let p = match gating {
                    MoeGating::Sigmoid => sigmoid_f32(v),
                    MoeGating::SqrtSoftplus => deepseek41::softplus(v).sqrt(),
                    _ => (v - mx).exp() / sum,
                };
                probs.push(p);
                ranks.push(p + router_bias.as_ref().and_then(|b| b.get(i).copied()).unwrap_or(0.0));
            }
        }
        Ok((ranks, probs))
    }

    /// `layer`'s pre-FFN norm applied to residual rows `x` (`rows x hidden`).
    pub fn moe_ffn_norm(&self, layer: usize, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let lw = &self.layers[layer];
        let h = self.cfg.hidden;
        match &lw.ffn_norm_w {
            Some(w) => self.apply_norm(&CpuOnlyAccel, x, w, lw.ffn_norm_b.as_deref(), rows, h, self.cfg.eps),
            None => Ok(x.to_vec()),
        }
    }

    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.expert_lru.lock().map(|g| g.stats()).unwrap_or_default()
    }

    /// Release per-sequence KV cache (alias of [`Backend::release`]).
    pub fn free_seq(&mut self, seq: SeqId) {
        if let Some(dr) = self.drafter.as_mut() {
            dr.release(seq);
        }
        self.kv_caches.remove(&seq);
        self.seq_loops.remove(&seq);
        if let Some(m) = self.hy4.as_mut() {
            m.free_hist(seq);
        }
        if let Some(q) = self.qwen4.as_mut() {
            q.free_seq(seq);
        }
        if let Some(q) = self.dsv41.as_mut() {
            q.free_seq(seq);
        }
        if let Some(n) = self.nemochonk.as_ref() {
            n.idx_keys.lock().unwrap_or_else(|e| e.into_inner()).remove(&seq);
        }
    }

    /// Attach a desktop speculative drafter (DFlash-2 or standalone draft GGUF) for CPU-tier runs.
    pub fn attach_drafter(&mut self, draft_path: &Path, budget: TieredBudget) -> Result<()> {
        let d = crate::spec::DesktopDrafter::load(draft_path, &self.cfg, budget, None)?;
        tracing::info!(kind = d.kind_name(), path = %draft_path.display(), "attached CPU desktop speculative drafter");
        self.drafter = Some(d);
        Ok(())
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_norm(
        &self,
        accel: &dyn ComputeAccel,
        x: &[f32],
        w: &[f32],
        b: Option<&[f32]>,
        n_rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        match self.cfg.norm_kind {
            NormKind::RmsNorm => {
                let mut out = if let Some(gpu) = accel.try_rms_norm(x, w, n_rows, dim, eps)? {
                    gpu
                } else {
                    let mut v = x.to_vec();
                    for r in 0..n_rows {
                        rms_norm(&mut v[r * dim..(r + 1) * dim], w, eps);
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
                    let inv = 1.0 / (var + eps).sqrt();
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

    #[allow(clippy::type_complexity)]
    /// Causal GQA attention of `t_n` new tokens (positions `start_pos..`) over the full K/V history `[len, n_kvh, hd]`:
    /// the GPU Flash-Attention kernel when the accelerator takes it, else the parallel CPU pool.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn causal_attention(
        cfg: &DesktopModelConfig,
        accel: &dyn ComputeAccel,
        q: &[f32],
        k_hist: &[f32],
        v_hist: &[f32],
        t_n: usize,
        start_pos: usize,
        n_qh: usize,
        n_kvh: usize,
        window: Option<usize>,
    ) -> Result<Vec<f32>> {
        let hd = cfg.head_dim;
        let q_dim = n_qh * hd;
        let gqa_group = (n_qh / n_kvh.max(1)).max(1);
        if let Some(gpu_a) = accel.try_causal_attention(
            q,
            k_hist,
            v_hist,
            t_n,
            start_pos,
            n_qh,
            n_kvh,
            hd,
            window.unwrap_or(0),
            cfg.attn_scale,
            cfg.attn_softcap,
        )? {
            Ok(gpu_a)
        } else {
            let mut cpu_out = vec![0.0f32; t_n * q_dim];
            // One pool task per (token, query head); each writes its own `hd` slice.
            let out_ptr = crate::pool::SyncMutPtr(cpu_out.as_mut_ptr());
            let (attn_scale, attn_softcap) = (cfg.attn_scale, cfg.attn_softcap);
            let q_ref = q;
            let task = |idx: usize| {
                let (ti, qh) = (idx / n_qh, idx % n_qh);
                let abs_pos = start_pos + ti;
                let k_start = window.map_or(0, |w| abs_pos.saturating_sub(w.saturating_sub(1)));
                let k_end = abs_pos + 1;
                let span = k_end - k_start;
                let kvh = (qh / gqa_group).min(n_kvh - 1);
                let q_vec = &q_ref[(ti * n_qh + qh) * hd..(ti * n_qh + qh + 1) * hd];
                let mut scores = vec![0.0f32; span];
                let mut max_s = f32::NEG_INFINITY;
                for (si, kp) in (k_start..k_end).enumerate() {
                    let k_vec = &k_hist[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                    let mut acc = [0.0f32; 8];
                    for (qc, kc) in q_vec.as_chunks::<8>().0.iter().zip(k_vec.as_chunks::<8>().0) {
                        for l in 0..8 {
                            acc[l] += qc[l] * kc[l];
                        }
                    }
                    let dot = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
                    let mut sc = dot * attn_scale;
                    if attn_softcap > 0.0 {
                        sc = attn_softcap * (sc / attn_softcap).tanh();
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
                // SAFETY: tasks write disjoint `hd`-sized slices of `cpu_out`.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — disjoint per-row worker write in parallel CPU matvec thread pool
                let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(idx * hd), hd) };
                for (si, kp) in (k_start..k_end).enumerate() {
                    let p = scores[si] * inv;
                    let v_vec = &v_hist[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                    for d in 0..hd {
                        dst[d] += p * v_vec[d];
                    }
                }
            };
            let n_tasks = t_n * n_qh;
            if n_tasks * hd * (start_pos + t_n) < 200_000 {
                (0..n_tasks).for_each(task);
            } else {
                crate::pool::global_pool().run(n_tasks, task);
            }
            Ok(cpu_out)
        }
    }

    #[allow(clippy::type_complexity)]
    fn project_qkv(
        &self,
        attn: &AttentionMixer,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        m: usize,
        x0: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>, Vec<f32>, Vec<f32>)> {
        let hd = self.cfg.head_dim;
        let n_qh = self.cfg.n_q_heads;
        let q_dim = n_qh * hd;
        let kv_dim = attn.n_kv_heads * hd;
        let packed_gate = matches!(attn.attn_gate, Some(AttnGateProj::PackedInQ));
        let (mut q, mut gate_opt, mut k, v) = match &attn.qkv {
            QkvProj::Separate { wq, wk, wv, bq, bk, bv } => {
                let q_raw = wq.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                let (mut q, gate_opt) = if packed_gate {
                    let mut q_split = vec![0.0f32; m * q_dim];
                    let mut g_split = vec![0.0f32; m * q_dim];
                    for r in 0..m {
                        for h in 0..n_qh {
                            let src = (r * n_qh + h) * (2 * hd);
                            let dst = (r * n_qh + h) * hd;
                            q_split[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
                            g_split[dst..dst + hd].copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
                        }
                    }
                    (q_split, Some(g_split))
                } else {
                    (q_raw, None)
                };
                let mut k = wk.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                // `torch.lerp(x0, a, w) = x0 + w * (a - x0)` (value residual).
                let v_in: std::borrow::Cow<[f32]> = match (attn.vres_blend, x0) {
                    (Some(w), Some(x0)) => {
                        std::borrow::Cow::Owned(inp.iter().zip(x0).map(|(&a, &z)| z + w * (a - z)).collect())
                    }
                    _ => std::borrow::Cow::Borrowed(inp),
                };
                let mut v = wv.matmul(&self.gguf, accel, &v_in, m, self.n_threads)?;
                if let Some(b) = bq {
                    if !packed_gate {
                        add_bias_rows(&mut q, b, m, q_dim);
                    }
                }
                if let Some(b) = bk {
                    add_bias_rows(&mut k, b, m, kv_dim);
                }
                if let Some(b) = bv {
                    add_bias_rows(&mut v, b, m, kv_dim);
                }
                (q, gate_opt, k, v)
            }
            QkvProj::Fused { wqkv, bqkv } if attn.mimo.is_some() => {
                // MiMo-V2: `[q (hd) | k (hd) | v (v_dim)]`; V is zero-padded to `hd` per head so the KV cache keeps one width.
                let vd = attn.mimo.as_ref().map_or(hd, |m| m.v_dim);
                let v_raw = attn.n_kv_heads * vd;
                let stride = q_dim + kv_dim + v_raw;
                let qkv = wqkv.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                anyhow::ensure!(bqkv.is_none(), "MiMo fused QKV bias is not supported");
                let mut q = vec![0.0f32; m * q_dim];
                let mut k = vec![0.0f32; m * kv_dim];
                let mut v = vec![0.0f32; m * kv_dim];
                for r in 0..m {
                    let base = r * stride;
                    q[r * q_dim..(r + 1) * q_dim].copy_from_slice(&qkv[base..base + q_dim]);
                    k[r * kv_dim..(r + 1) * kv_dim].copy_from_slice(&qkv[base + q_dim..base + q_dim + kv_dim]);
                    for h in 0..attn.n_kv_heads {
                        let src = base + q_dim + kv_dim + h * vd;
                        v[r * kv_dim + h * hd..r * kv_dim + h * hd + vd].copy_from_slice(&qkv[src..src + vd]);
                    }
                }
                (q, None, k, v)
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
                (q, None, k, v)
            }
            QkvProj::Mla { q_direct, q_lora, wkv_a_mqa, kv_a_norm, wkv_b, kv_lora_rank, qk_nope_dim } => {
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
                (q_perm, None, k_perm, v_pad)
            }
        };

        if gate_opt.is_none() {
            if let Some(AttnGateProj::Separate(wg)) = &attn.attn_gate {
                gate_opt = Some(wg.matmul(&self.gguf, accel, inp, m, self.n_threads)?);
            }
        }
        if let Some(qn) = &attn.q_norm {
            for row in q.chunks_exact_mut(hd) {
                rms_norm(row, qn, self.cfg.eps);
            }
        }
        if let Some(kn) = &attn.k_norm {
            for row in k.chunks_exact_mut(hd) {
                rms_norm(row, kn, self.cfg.eps);
            }
        }
        Ok((q, gate_opt, k, v))
    }

    fn run_shortconv(
        &self,
        sc: &ShortConvMixer,
        state: &mut LayerRecurrentState,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
    ) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let l_cache = sc.l_cache;
        let hist_len = l_cache.saturating_sub(1);
        let bcx = sc.in_proj.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let mut y_all = vec![0.0f32; t_n * h];

        for ti in 0..t_n {
            let base = ti * 3 * h;
            let b_vec = &bcx[base..base + h];
            let c_vec = &bcx[base + h..base + 2 * h];
            let x_vec = &bcx[base + 2 * h..base + 3 * h];
            let y_dst = &mut y_all[ti * h..(ti + 1) * h];

            for d in 0..h {
                let bx = b_vec[d] * x_vec[d];
                let w_row = &sc.conv_w[d * l_cache..(d + 1) * l_cache];
                let mut acc = sc.conv_b.as_ref().map_or(0.0, |bv| bv[d]);
                for k in 0..hist_len {
                    acc += w_row[k] * state.conv[k * h + d];
                }
                acc += w_row[hist_len] * bx;
                y_dst[d] = c_vec[d] * acc;

                if hist_len > 0 {
                    for k in 0..hist_len - 1 {
                        state.conv[k * h + d] = state.conv[(k + 1) * h + d];
                    }
                    state.conv[(hist_len - 1) * h + d] = bx;
                }
            }
        }
        sc.out_proj.matmul(&self.gguf, accel, &y_all, t_n, self.n_threads)
    }

    fn run_delta_net(
        &self,
        dn: &DeltaNetMixer,
        state: &mut LayerRecurrentState,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
    ) -> Result<Vec<f32>> {
        let d_conv = dn.d_conv;
        let hist_len = d_conv.saturating_sub(1);
        let nk = dn.n_k_heads;
        let nv = dn.n_v_heads;
        let hk = dn.head_k_dim;
        let hv = dn.head_v_dim;
        let k_dim = nk * hk;
        let v_dim = nv * hv;
        let qkv_dim = 2 * k_dim + v_dim;
        let q_scale = 1.0 / (hk as f32).sqrt();

        let mixed_qkv = dn.attn_qkv.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let z_all = dn.attn_gate.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let alpha_all = dn.ssm_alpha.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let beta_all = dn.ssm_beta.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;

        let mut y_all = vec![0.0f32; t_n * v_dim];
        let mut conv_out = vec![0.0f32; qkv_dim];
        let mut q_norm_buf = vec![0.0f32; k_dim];
        let mut k_norm_buf = vec![0.0f32; k_dim];
        let mut kv_mem = vec![0.0f32; hv];
        let mut y_head = vec![0.0f32; hv];

        for ti in 0..t_n {
            let x_raw = &mixed_qkv[ti * qkv_dim..(ti + 1) * qkv_dim];
            // 1. Causal depthwise conv1d + SiLU on `mixed_qkv` (state stores pre-conv inputs).
            for c in 0..qkv_dim {
                let w_row = &dn.ssm_conv1d_w[c * d_conv..(c + 1) * d_conv];
                let mut acc = dn.ssm_conv1d_b.as_ref().map_or(0.0, |bv| bv[c]);
                for j in 0..hist_len {
                    acc += w_row[j] * state.conv[j * qkv_dim + c];
                }
                acc += w_row[hist_len] * x_raw[c];
                conv_out[c] = silu(acc);

                if hist_len > 0 {
                    for j in 0..hist_len - 1 {
                        state.conv[j * qkv_dim + c] = state.conv[(j + 1) * qkv_dim + c];
                    }
                    state.conv[(hist_len - 1) * qkv_dim + c] = x_raw[c];
                }
            }

            // 2. Split Q, K, V and L2-normalize Q, K per head (eps=1e-6), scaling Q by 1/sqrt(hk).
            let q_raw = &conv_out[..k_dim];
            let k_raw = &conv_out[k_dim..2 * k_dim];
            let v_raw = &conv_out[2 * k_dim..qkv_dim];
            for kh in 0..nk {
                let off = kh * hk;
                let qs = &q_raw[off..off + hk];
                let ks = &k_raw[off..off + hk];
                let qn = qs.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                let kn = ks.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                let q_inv = q_scale / qn;
                let k_inv = 1.0 / kn;
                for d in 0..hk {
                    q_norm_buf[off + d] = qs[d] * q_inv;
                    k_norm_buf[off + d] = ks[d] * k_inv;
                }
            }

            // 3. Per-value-head Gated DeltaNet recurrence:
            //    g = ssm_a * softplus(alpha + dt_bias), decay = exp(g), beta = sigmoid(beta_raw)
            //    S <- decay * S; delta = beta * (v - S^T k); S <- S + outer(k, delta); y = S^T q
            //    out = rms_norm(y, ssm_norm, eps) * silu(z)
            let alpha_row = &alpha_all[ti * nv..(ti + 1) * nv];
            let beta_row = &beta_all[ti * nv..(ti + 1) * nv];
            let z_row = &z_all[ti * v_dim..(ti + 1) * v_dim];
            let y_row = &mut y_all[ti * v_dim..(ti + 1) * v_dim];

            for vh in 0..nv {
                // llama.cpp GGUF layout (qwen35/qwen35moe; `qwen3next` repeat-interleaves, i.e. grouped): value heads are stored *tiled* (the converter reorders them), so value head
                // `vh` pairs with key head `vh % nk` (`ggml_gated_delta_net`: `ik1 = iv1 % nek1`), not `vh / (nv / nk)`.
                let kh =
                    if self.cfg.arch_raw == "qwen3next" { (vh / (nv / nk.max(1)).max(1)).min(nk - 1) } else { vh % nk };
                let q_h = &q_norm_buf[kh * hk..(kh + 1) * hk];
                let k_h = &k_norm_buf[kh * hk..(kh + 1) * hk];
                let v_h = &v_raw[vh * hv..(vh + 1) * hv];

                let dt_in = alpha_row[vh] + dn.ssm_dt_bias.as_ref().map_or(0.0, |b| b[vh]);
                let g = dn.ssm_a[vh] * softplus_f32(dt_in);
                let decay = g.exp();
                let beta = sigmoid_f32(beta_row[vh]);

                let s_mat = &mut state.delta_s[vh * hk * hv..(vh + 1) * hk * hv];
                for val in s_mat.iter_mut() {
                    *val *= decay;
                }
                kv_mem.fill(0.0);
                for ik in 0..hk {
                    let kv = k_h[ik];
                    let row = &s_mat[ik * hv..(ik + 1) * hv];
                    for iv in 0..hv {
                        kv_mem[iv] += row[iv] * kv;
                    }
                }
                for ik in 0..hk {
                    let kv = k_h[ik];
                    let row = &mut s_mat[ik * hv..(ik + 1) * hv];
                    for iv in 0..hv {
                        let delta = beta * (v_h[iv] - kv_mem[iv]);
                        row[iv] += kv * delta;
                    }
                }
                y_head.fill(0.0);
                for ik in 0..hk {
                    let qv = q_h[ik];
                    let row = &s_mat[ik * hv..(ik + 1) * hv];
                    for iv in 0..hv {
                        y_head[iv] += row[iv] * qv;
                    }
                }
                rms_norm(&mut y_head, &dn.ssm_norm_w, self.cfg.eps);
                let z_h = &z_row[vh * hv..(vh + 1) * hv];
                let dst = &mut y_row[vh * hv..(vh + 1) * hv];
                for iv in 0..hv {
                    dst[iv] = y_head[iv] * silu(z_h[iv]);
                }
            }
        }
        dn.ssm_out.matmul(&self.gguf, accel, &y_all, t_n, self.n_threads)
    }

    fn apply_gated_act(&self, accel: &dyn ComputeAccel, gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
        let clamp = self.cfg.swiglu_clamp;
        if clamp > 0.0 && self.cfg.act_kind == ActKind::Silu {
            // Ripple clamped SwiGLU: `silu(min(gate, c)) * clamp(up, -c, c)`.
            return Ok(gate.iter().zip(up).map(|(&g, &u)| silu(g.min(clamp)) * u.clamp(-clamp, clamp)).collect());
        }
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
            FfnProj::None => Ok(Vec::new()),
            FfnProj::Moe { router, router_bias, n_experts, gate_exps, up_exps, down_exps, shared } => {
                let n_exp = (*n_experts).max(1);
                let top_k = self.cfg.n_experts_used.clamp(1, n_exp);
                let r_logits = router.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                let mut out = vec![0.0f32; m * h];

                let can_gpu_batch = gate_exps.is_some()
                    && matches!(self.cfg.act_kind, ActKind::Silu | ActKind::GeluTanh)
                    && self.cfg.swiglu_clamp == 0.0;
                let mut gpu_assigns: Vec<(usize, usize, f32)> = Vec::new();
                let mut cpu_by_exp: std::collections::BTreeMap<usize, Vec<(usize, f32)>> =
                    std::collections::BTreeMap::new();

                for r in 0..m {
                    let selected = if self.cfg.expert_groups > 1 {
                        ling::route_experts_grouped(
                            &r_logits[r * n_exp..(r + 1) * n_exp],
                            router_bias.as_deref(),
                            top_k,
                            self.cfg.expert_groups,
                            self.cfg.expert_groups_used,
                            self.cfg.moe_norm_weights,
                            self.cfg.expert_weights_scale,
                        )
                    } else {
                        route_experts_g(
                            &r_logits[r * n_exp..(r + 1) * n_exp],
                            router_bias.as_deref(),
                            top_k,
                            self.cfg.moe_gating,
                            self.cfg.moe_norm_weights,
                            self.cfg.expert_weights_scale,
                        )
                    };
                    for (exp_id, weight) in selected {
                        let on_gpu = can_gpu_batch
                            && gate_exps.as_ref().is_some_and(|ge| accel.has_gpu_expert(&ge.name, exp_id))
                            && accel.has_gpu_expert(&up_exps.name, exp_id)
                            && accel.has_gpu_expert(&down_exps.name, exp_id);
                        if on_gpu {
                            gpu_assigns.push((r, exp_id, weight));
                        } else {
                            cpu_by_exp.entry(exp_id).or_default().push((r, weight));
                        }
                    }
                }

                // Single-command-buffer grouped GPU dispatch for all VRAM-resident expert assignments.
                if !gpu_assigns.is_empty() {
                    let ge = gate_exps.as_ref().unwrap();
                    let handled = accel.try_moe_ffn_batch(
                        &ge.name,
                        &up_exps.name,
                        &down_exps.name,
                        inp,
                        h,
                        down_exps.n_in,
                        self.cfg.act_kind == ActKind::GeluTanh,
                        &gpu_assigns,
                        &mut out,
                    )?;
                    if !handled {
                        for (r, exp_id, weight) in gpu_assigns {
                            cpu_by_exp.entry(exp_id).or_default().push((r, weight));
                        }
                    }
                }

                // Grouped CPU/RAM/mmap execution: each cold expert is loaded & multiplied ONCE across
                // all prompt rows routed to it, instead of once per token.
                for (exp_id, rows) in cpu_by_exp {
                    let g_m = rows.len();
                    let mut gx = Vec::with_capacity(g_m * h);
                    for &(r, _) in &rows {
                        gx.extend_from_slice(&inp[r * h..(r + 1) * h]);
                    }
                    let u =
                        up_exps.matmul_expert(&self.gguf, accel, &self.expert_lru, exp_id, &gx, g_m, self.n_threads)?;
                    let mid = if let Some(ge) = gate_exps {
                        let g =
                            ge.matmul_expert(&self.gguf, accel, &self.expert_lru, exp_id, &gx, g_m, self.n_threads)?;
                        self.apply_gated_act(accel, &g, &u)?
                    } else {
                        let mut v = u;
                        self.apply_act_inplace(&mut v);
                        v
                    };
                    let d = down_exps.matmul_expert(
                        &self.gguf,
                        accel,
                        &self.expert_lru,
                        exp_id,
                        &mid,
                        g_m,
                        self.n_threads,
                    )?;
                    for (gi, &(r, weight)) in rows.iter().enumerate() {
                        let dst = &mut out[r * h..(r + 1) * h];
                        let src = &d[gi * h..(gi + 1) * h];
                        for (o, &dv) in dst.iter_mut().zip(src) {
                            *o += weight * dv;
                        }
                    }
                }

                if let Some((sg, su, sd, s_inp)) = shared {
                    let mut u = su.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                    let mid = if let Some(sg) = sg {
                        let g = sg.matmul(&self.gguf, accel, inp, m, self.n_threads)?;
                        self.apply_gated_act(accel, &g, &u)?
                    } else {
                        self.apply_act_inplace(&mut u);
                        u
                    };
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
        let (mut rows, _) = self.forward_one_with_opts(it, accel, false, &[])?;
        Ok(rows.pop())
    }

    /// Batched forward over `it.tokens` returning either the last token's logits (`all_logits = false`)
    /// or all `t_n` logit rows (`all_logits = true`, for single-pass speculative verification), plus
    /// optional `[t_n, tap_layers.len() * hidden]` layer-input hidden taps (for DFlash-2 drafting).
    pub(crate) fn forward_one_with_opts(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
        tap_layers: &[usize],
    ) -> Result<ForwardOut> {
        if it.tokens.is_empty() {
            return Ok((vec![], None));
        }
        // Recurrent models keep one state snapshot per forward call, so a speculative verify
        // batch must step one token at a time: `truncate_seq` to any accepted length then finds
        // an exact snapshot instead of resetting the recurrent state to zero (garbage output).
        if all_logits
            && it.tokens.len() > 1
            && it.embed_overrides.is_empty()
            && (self.has_recurrent || self.inkling2.is_some() || self.dory2.is_some())
        {
            let mut rows = Vec::with_capacity(it.tokens.len());
            let mut taps: Option<Vec<f32>> = None;
            for (i, &tok) in it.tokens.iter().enumerate() {
                let sub = ForwardItem {
                    seq: it.seq,
                    tokens: vec![tok],
                    start_pos: it.start_pos + i,
                    block_table: it.block_table.clone(),
                    need_logits: it.need_logits,
                    embed_overrides: vec![],
                };
                let (r, t) = self.forward_one_with_opts(&sub, accel, true, tap_layers)?;
                rows.extend(r);
                if let Some(t) = t {
                    taps.get_or_insert_with(Vec::new).extend(t);
                }
            }
            return Ok((rows, taps));
        }
        if self.inkling2.is_some() {
            return self.forward_inkling2(it, accel, all_logits);
        }
        if self.dory2.is_some() {
            return self.forward_dory2(it, accel, all_logits);
        }
        if self.qwen4.is_some() {
            return self.forward_qwen4(it, accel, all_logits);
        }
        if self.dsv41.is_some() {
            return self.forward_deepseek41(it, accel, all_logits);
        }
        if self.nemochonk.is_some() {
            return self.forward_nemochonk(it, accel, all_logits);
        }
        if self.ling.is_some() {
            return self.forward_ling(it, accel, all_logits);
        }
        if self.minimax_m3.is_some() {
            return self.forward_minimax_m3(it, accel, all_logits);
        }
        if self.glm5.is_some() {
            return self.forward_glm5(it, accel, all_logits);
        }
        if self.hy4.is_some() {
            return self.forward_hy4(it, accel, all_logits);
        }
        if self.gemma4.is_some() {
            return self.forward_gemma4(it, accel, all_logits);
        }
        let t_n = it.tokens.len();
        let h = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let n_qh = self.cfg.n_q_heads;
        let n_taps = tap_layers.len();
        let mut taps = if n_taps > 0 { Some(vec![0.0f32; t_n * n_taps * h]) } else { None };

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
        if self.cfg.embd_scale != 1.0 {
            for v in &mut x {
                *v *= self.cfg.embd_scale;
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
            x = self.apply_norm(accel, &x, enw, self.embd_norm_b.as_deref(), t_n, h, self.cfg.eps)?;
        }

        // Value-residual source: the scaled embeddings, shared by all layers (modeling_ricursive.py).
        let x0: Option<Vec<f32>> = self.has_vres.then(|| x.clone());

        let positions: Vec<usize> = (0..t_n).map(|i| it.start_pos + i).collect();
        let (cos_global, sin_global) = self.build_rope_tables(&positions, false);
        let (cos_swa, sin_swa) = if (self.cfg.rope_base_swa - self.cfg.rope_base).abs() > 1e-6 {
            self.build_rope_tables(&positions, true)
        } else {
            (cos_global.clone(), sin_global.clone())
        };

        // Ensure per-sequence KV cache / recurrent state exists and matches `start_pos`.
        let n_layers = self.cfg.n_layers;
        let cache = self.kv_caches.entry(it.seq).or_insert_with(|| SeqState::new(n_layers, &self.initial_recurrent));
        if cache.len > it.start_pos {
            cache.truncate(it.start_pos, &self.kv_dims, self.has_recurrent, &self.initial_recurrent);
        }
        let target_len = it.start_pos + t_n;
        for (il, &kv_dim) in self.kv_dims.iter().enumerate() {
            if kv_dim > 0 && cache.k[il].len() < target_len * kv_dim {
                cache.k[il].resize(target_len * kv_dim, 0.0);
                cache.v[il].resize(target_len * kv_dim, 0.0);
            }
        }

        for il in 0..n_layers {
            if let Some(tbuf) = taps.as_mut() {
                for (ti_idx, &tl) in tap_layers.iter().enumerate() {
                    if tl == il {
                        for ri in 0..t_n {
                            let dst_off = (ri * n_taps + ti_idx) * h;
                            tbuf[dst_off..dst_off + h].copy_from_slice(&x[ri * h..(ri + 1) * h]);
                        }
                    }
                }
            }
            let lw = &self.layers[il];
            let mixer_in = if matches!(lw.mixer, MixerProj::None) {
                Vec::new()
            } else if lw.has_pre_attn_norm {
                self.apply_norm(accel, &x, &lw.attn_norm_w, lw.attn_norm_b.as_deref(), t_n, h, self.cfg.eps)?
            } else {
                x.clone()
            };

            let mut o = match &lw.mixer {
                MixerProj::Attention(attn) => {
                    let n_kvh = attn.n_kv_heads;
                    let kv_dim = n_kvh * hd;
                    let (mut q, gate_opt, mut k, v) = self.project_qkv(attn, accel, &mixer_in, t_n, x0.as_deref())?;

                    let swa = self.cfg.is_swa.get(il).copied().unwrap_or(false);
                    let use_rope = self.cfg.has_rope.get(il).copied().unwrap_or(self.cfg.rope_dim > 0);
                    let (cos, sin) = if swa { (&cos_swa, &sin_swa) } else { (&cos_global, &sin_global) };
                    if self.pos_embd.is_none() && use_rope {
                        self.apply_rope(accel, &mut q, cos, sin, t_n, n_qh)?;
                        self.apply_rope(accel, &mut k, cos, sin, t_n, n_kvh)?;
                    }

                    // Write new K/V rows into sequence KV cache.
                    let cache = self.kv_caches.get_mut(&it.seq).unwrap();
                    let dst_off = it.start_pos * kv_dim;
                    cache.k[il][dst_off..dst_off + t_n * kv_dim].copy_from_slice(&k);
                    cache.v[il][dst_off..dst_off + t_n * kv_dim].copy_from_slice(&v);

                    // Causal GQA attention (GPU Flash-Attention when available, else parallel CPU pool).
                    let k_hist = &cache.k[il];
                    let v_hist = &cache.v[il];
                    let window = if swa && self.cfg.sliding_window > 0 { Some(self.cfg.sliding_window) } else { None };
                    let mut attn_out = if let Some(mx) = &attn.mimo {
                        mx.attention(&self.cfg, &q, k_hist, v_hist, t_n, it.start_pos, n_qh, n_kvh, window)
                    } else {
                        Self::causal_attention(
                            &self.cfg,
                            accel,
                            &q,
                            k_hist,
                            v_hist,
                            t_n,
                            it.start_pos,
                            n_qh,
                            n_kvh,
                            window,
                        )?
                    };

                    if let Some(gate) = gate_opt {
                        for (a, &g) in attn_out.iter_mut().zip(&gate) {
                            *a *= sigmoid_f32(g);
                        }
                    }

                    if let Some(mx) = &attn.mimo {
                        attn_out = mx.compact(&attn_out, t_n, n_qh, hd);
                    }
                    let mut proj = attn.wo.matmul(&self.gguf, accel, &attn_out, t_n, self.n_threads)?;
                    if let Some(bo) = &attn.bo {
                        add_bias_rows(&mut proj, bo, t_n, h);
                    }
                    if let Some(mx) = &attn.mimo {
                        proj.iter_mut().for_each(|x| *x *= mx.value_scale);
                    }
                    proj
                }
                MixerProj::ShortConv(sc) => {
                    let mut rec = self.kv_caches.get_mut(&it.seq).unwrap().recurrent[il]
                        .take()
                        .context("missing shortconv state")?;
                    let res = self.run_shortconv(sc, &mut rec, accel, &mixer_in, t_n);
                    self.kv_caches.get_mut(&it.seq).unwrap().recurrent[il] = Some(rec);
                    res?
                }
                MixerProj::DeltaNet(dn) => {
                    let mut rec = self.kv_caches.get_mut(&it.seq).unwrap().recurrent[il]
                        .take()
                        .context("missing DeltaNet state")?;
                    let res = self.run_delta_net(dn, &mut rec, accel, &mixer_in, t_n);
                    self.kv_caches.get_mut(&it.seq).unwrap().recurrent[il] = Some(rec);
                    res?
                }
                MixerProj::Mamba2(mx) => {
                    let mut rec = self.kv_caches.get_mut(&it.seq).unwrap().recurrent[il]
                        .take()
                        .context("missing Mamba-2 state")?;
                    let res = self.run_mamba2(mx, &mut rec, accel, &mixer_in, t_n);
                    self.kv_caches.get_mut(&it.seq).unwrap().recurrent[il] = Some(rec);
                    res?
                }
                MixerProj::DeltaProduct(_) => bail!("Dory2 layers run through forward_dory2"),
                MixerProj::None => Vec::new(),
            };

            let q35_trace = std::env::var_os("TLLM_Q35_TRACE").is_some();
            if q35_trace {
                eprintln!("TRACE mixer_out-{il} {:.6}", o.iter().map(|&v| v as f64).sum::<f64>());
            }
            if lw.has_pre_attn_norm {
                if let Some(pan) = &lw.post_attn_norm_w {
                    o = self.apply_norm(
                        accel,
                        &o,
                        pan,
                        lw.post_attn_norm_b.as_deref(),
                        t_n,
                        h,
                        self.cfg.post_norm_eps,
                    )?;
                }
                add_assign(&mut x, &o);
            } else {
                add_assign(&mut x, &o);
                if let Some(pan) = &lw.post_attn_norm_w {
                    x = self.apply_norm(
                        accel,
                        &x,
                        pan,
                        lw.post_attn_norm_b.as_deref(),
                        t_n,
                        h,
                        self.cfg.post_norm_eps,
                    )?;
                }
            }

            if q35_trace {
                eprintln!("TRACE attn_residual-{il} {:.6}", x.iter().map(|&v| v as f64).sum::<f64>());
            }
            if matches!(lw.ffn, FfnProj::None) {
                continue;
            }
            let has_pre_ffn = lw.ffn_norm_w.is_some();
            let ffn_in = if let Some(fnw) = &lw.ffn_norm_w {
                self.apply_norm(accel, &x, fnw, lw.ffn_norm_b.as_deref(), t_n, h, self.cfg.eps)?
            } else {
                x.clone()
            };
            if matches!(lw.ffn, FfnProj::Moe { .. }) {
                if let Some(tr) = self.moe_trace.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    tr.push(MoeTraceRec { layer: il, rows: t_n, resid: x.clone(), xn: ffn_in.clone() });
                }
            }
            let mut ffn_out = self.run_ffn(lw, accel, &ffn_in, t_n)?;
            if has_pre_ffn {
                if let Some(pfn) = &lw.post_ffn_norm_w {
                    ffn_out = self.apply_norm(
                        accel,
                        &ffn_out,
                        pfn,
                        lw.post_ffn_norm_b.as_deref(),
                        t_n,
                        h,
                        self.cfg.post_norm_eps,
                    )?;
                }
                add_assign(&mut x, &ffn_out);
            } else {
                add_assign(&mut x, &ffn_out);
                if let Some(pfn) = &lw.post_ffn_norm_w {
                    x =
                        self.apply_norm(accel, &x, pfn, lw.post_ffn_norm_b.as_deref(), t_n, h, self.cfg.post_norm_eps)?;
                }
            }
            if q35_trace {
                eprintln!("TRACE ffn_out-{il} {:.6}", ffn_out.iter().map(|&v| v as f64).sum::<f64>());
                eprintln!("TRACE l_out-{il} {:.6}", x.iter().map(|&v| v as f64).sum::<f64>());
            }
        }

        if let Some(tbuf) = taps.as_mut() {
            for (ti_idx, &tl) in tap_layers.iter().enumerate() {
                if tl == n_layers {
                    for ri in 0..t_n {
                        let dst_off = (ri * n_taps + ti_idx) * h;
                        tbuf[dst_off..dst_off + h].copy_from_slice(&x[ri * h..(ri + 1) * h]);
                    }
                }
            }
        }

        if let Some(cache) = self.kv_caches.get_mut(&it.seq) {
            cache.len = target_len;
            if self.has_recurrent {
                cache.save_snapshot(target_len, self.max_recurrent_snapshots);
            }
        }

        if !it.need_logits {
            return Ok((vec![], taps));
        }

        let vocab = self.cfg.vocab;
        let rows_in = if all_logits { &x[..] } else { &x[(t_n - 1) * h..t_n * h] };
        let n_logit_rows = if all_logits { t_n } else { 1 };
        let flat_logits = self.score_lm_head(accel, rows_in, n_logit_rows)?;
        let out_rows = flat_logits.chunks_exact(vocab).map(|c| c.to_vec()).collect();
        Ok((out_rows, taps))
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
        let _gqa_group = (n_qh / n_kvh.max(1)).max(1);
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
            x = self.apply_norm(accel, &x, enw, self.embd_norm_b.as_deref(), t_n, h, self.cfg.eps)?;
        }

        let positions: Vec<usize> = (0..t_n).collect();
        let (cos, sin) = self.build_rope_tables(&positions, false);

        for il in 0..self.cfg.n_layers {
            let lw = &self.layers[il];
            let MixerProj::Attention(attn) = &lw.mixer else {
                bail!("embed() is only supported for attention-only models (layer {il} is recurrent)");
            };
            let n_kvh = attn.n_kv_heads;
            let gqa_group = (n_qh / n_kvh.max(1)).max(1);
            let qkv_in = if lw.has_pre_attn_norm {
                self.apply_norm(accel, &x, &lw.attn_norm_w, lw.attn_norm_b.as_deref(), t_n, h, self.cfg.eps)?
            } else {
                x.clone()
            };
            let (mut q, gate_opt, mut k, v) = self.project_qkv(attn, accel, &qkv_in, t_n, None)?;
            let use_rope = self.cfg.has_rope.get(il).copied().unwrap_or(self.cfg.rope_dim > 0);
            if self.pos_embd.is_none() && use_rope {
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
            if let Some(gate) = gate_opt {
                for (a, &g) in attn_out.iter_mut().zip(&gate) {
                    *a *= sigmoid_f32(g);
                }
            }
            let mut o = attn.wo.matmul(&self.gguf, accel, &attn_out, t_n, self.n_threads)?;
            if let Some(bo) = &attn.bo {
                add_bias_rows(&mut o, bo, t_n, h);
            }
            add_assign(&mut x, &o);
            if !lw.has_pre_attn_norm {
                if let Some(pan) = &lw.post_attn_norm_w {
                    x = self.apply_norm(
                        accel,
                        &x,
                        pan,
                        lw.post_attn_norm_b.as_deref(),
                        t_n,
                        h,
                        self.cfg.post_norm_eps,
                    )?;
                }
            }
            let ffn_in = if let Some(fnw) = &lw.ffn_norm_w {
                self.apply_norm(accel, &x, fnw, lw.ffn_norm_b.as_deref(), t_n, h, self.cfg.eps)?
            } else {
                x.clone()
            };
            let ffn_out = self.run_ffn(lw, accel, &ffn_in, t_n)?;
            add_assign(&mut x, &ffn_out);
            if lw.ffn_norm_w.is_none() {
                if let Some(pfn) = &lw.post_ffn_norm_w {
                    x =
                        self.apply_norm(accel, &x, pfn, lw.post_ffn_norm_b.as_deref(), t_n, h, self.cfg.post_norm_eps)?;
                }
            }
        }

        if let Some(onw) = &self.output_norm_w {
            x = self.apply_norm(accel, &x, onw, self.output_norm_b.as_deref(), t_n, h, self.cfg.eps)?;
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
            vocab: if self.cfg.family == Family::Inkling2 { self.cfg.vocab_unpadded } else { self.cfg.vocab },
            max_context: self.cfg.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let accel = CpuOnlyAccel;
        let tap_layers: Vec<usize> = self.drafter.as_ref().map(|d| d.target_layers().to_vec()).unwrap_or_default();
        if tap_layers.is_empty() {
            return self.forward_with_accel(items, &accel);
        }
        let mut results = Vec::new();
        for it in items {
            let (mut rows, taps) = self.forward_one_with_opts(it, &accel, false, &tap_layers)?;
            if let (Some(dr), Some(tbuf)) = (self.drafter.as_mut(), taps) {
                dr.ingest_hidden(it.seq, it.start_pos, it.tokens.len(), &tbuf)?;
            }
            if let Some(last) = rows.pop() {
                results.push(last);
            }
        }
        Ok(results)
    }

    fn propose_draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let Some(mut dr) = self.drafter.take() else {
            return Ok(vec![]);
        };
        let res = dr.propose_cpu(seq, tokens, max_draft, self);
        self.drafter = Some(dr);
        res
    }

    fn verify_draft(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let item = ForwardItem {
            seq,
            tokens: tokens.to_vec(),
            start_pos,
            block_table: block_table.to_vec(),
            need_logits: true,
            embed_overrides: vec![],
        };
        let tap_layers: Vec<usize> = self.drafter.as_ref().map(|d| d.target_layers().to_vec()).unwrap_or_default();
        let (rows, taps) = self.forward_one_with_opts(&item, &CpuOnlyAccel, true, &tap_layers)?;
        if let (Some(dr), Some(tbuf)) = (self.drafter.as_mut(), taps) {
            dr.ingest_hidden(seq, start_pos, tokens.len(), &tbuf)?;
        }
        Ok(rows)
    }

    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let accel = CpuOnlyAccel;
        self.embed_with_accel(inputs, &accel)
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        if let Some(dr) = self.drafter.as_mut() {
            dr.truncate(seq, new_computed_len);
        }
        if let Some(cache) = self.kv_caches.get_mut(&seq) {
            cache.truncate(new_computed_len, &self.kv_dims, self.has_recurrent, &self.initial_recurrent);
        }
        if let Some(m) = self.hy4.as_mut() {
            m.truncate_hist(seq, new_computed_len);
        }
    }

    fn release(&mut self, seq: SeqId) {
        self.free_seq(seq);
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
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
    weights_scale: f32,
) -> Vec<(usize, f32)> {
    let g = if use_sigmoid { MoeGating::Sigmoid } else { MoeGating::Softmax };
    route_experts_g(logits, bias, top_k, g, norm_weights, weights_scale)
}

fn route_experts_g(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    gating: MoeGating,
    norm_weights: bool,
    weights_scale: f32,
) -> Vec<(usize, f32)> {
    let base_probs: Vec<f32> = if gating == MoeGating::SqrtSoftplus {
        logits.iter().map(|&l| deepseek41::softplus(l).sqrt()).collect()
    } else if gating == MoeGating::Sigmoid {
        logits.iter().map(|&l| sigmoid_f32(l)).collect()
    } else {
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
        let sum = exps.iter().sum::<f32>().max(1e-12);
        exps.into_iter().map(|e| e / sum).collect()
    };
    let mut scored: Vec<(usize, f32, f32)> = base_probs
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let rank = p + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0);
            (i, rank, p)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, p)| (i, p)).collect();
    if norm_weights {
        let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        for (_, w) in &mut out {
            *w /= sum;
        }
    }
    if weights_scale != 0.0 {
        for (_, w) in &mut out {
            *w *= weights_scale;
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    /// `from_parts_gpu` defers the CPU-only RAM-tier expert copies; `fill_ram` restores them (the no-GPU-graph and
    /// failed-self-check path of `WgpuBackend::load`).
    #[test]
    fn deferred_ram_experts_are_filled_on_demand() {
        let mut g = Gguf::new_in_memory(std::collections::HashMap::new());
        let data: Vec<u8> = (0..4 * 2 * 4 * 4).map(|i| i as u8).collect(); // 4 experts of 2 rows x 4 f32
        g.add_owned_tensor("blk.0.ffn_up_exps.weight", vec![4, 2, 4], GgmlType::F32, &data).unwrap();
        let mut b = HostExpertBank::load_opt(&g, "blk.0.ffn_up_exps.weight", 0, 1, 2, true).unwrap();
        assert!(b.ram_experts.is_empty() && b.ram_pending == Some((1, 3)));
        b.fill_ram(&g).unwrap();
        assert_eq!(b.ram_experts.len(), 2);
        assert_eq!(b.ram_experts[&1], data[32..64]);
        assert!(b.ram_pending.is_none());
        let eager = HostExpertBank::load(&g, "blk.0.ffn_up_exps.weight", 0, 1, 2).unwrap();
        assert_eq!(eager.ram_experts.len(), 2);
    }

    use super::*;
    use tllm_gguf::write::Builder;
    use tllm_gguf::Value;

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

        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-{tag}-{}", crate::test_uid()));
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
            o.extend_from_slice(&ty.wire_id().to_le_bytes());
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

        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-moe-{}", crate::test_uid()));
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
        let cstats = backend.expert_cache_stats();
        assert!(cstats.hits + cstats.misses > 0, "cold mmap MoE routing must consult ExpertLruCache (got {cstats:?})");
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

    #[test]
    fn unsupported_architecture_is_refused_with_actionable_error() {
        let hidden = 16usize;
        let vocab = 8usize;
        let bytes = Builder::new()
            .kv("general.architecture", Value::String("mystery_arch".into()))
            .kv("mystery_arch.block_count", Value::U32(1))
            .kv("mystery_arch.embedding_length", Value::U32(hidden as u32))
            .kv("mystery_arch.attention.head_count", Value::U32(2))
            .kv("mystery_arch.vocab_size", Value::U32(vocab as u32))
            .tensor(
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&vec![0.1; hidden * vocab]),
            )
            .build();
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-unsup-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.gguf");
        std::fs::write(&path, bytes).unwrap();

        let err = CpuGgufBackend::load(&path, TieredBudget::default()).err().expect("must refuse unsupported arch");
        let msg = err.to_string();
        assert!(msg.contains("is_supported_architecture"), "error should mention is_supported_architecture: {msg}");
        assert!(msg.contains("mystery_arch"), "error should name offending arch: {msg}");
        assert!(!is_supported_architecture("mystery_arch"));
        assert!(!is_supported_architecture("bert"));

        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn route_experts_matches_llama_cpp_softmax_and_sigmoid_semantics() {
        let logits = [0.2f32, 2.0, 1.0, -0.5];
        // qwen2moe style: softmax over ALL experts, norm_weights = false -> top-2 sum < 1.0
        let r_unnorm = route_experts(&logits, None, 2, false, false, 0.0);
        let sum_unnorm: f32 = r_unnorm.iter().map(|x| x.1).sum();
        assert_eq!(r_unnorm[0].0, 1);
        assert_eq!(r_unnorm[1].0, 2);
        assert!(sum_unnorm < 0.99, "full-softmax unnormalized top-k must be < 1.0, got {sum_unnorm}");

        // qwen3moe / qwen35moe style: softmax, norm_weights = true -> sums to 1.0
        let r_norm = route_experts(&logits, None, 2, false, true, 0.0);
        let sum_norm: f32 = r_norm.iter().map(|x| x.1).sum();
        assert!((sum_norm - 1.0).abs() < 1e-5);

        // lfm2moe style: sigmoid + bias selects rank, weights come from unbiased sigmoid, scaled.
        let bias = [5.0f32, 0.0, 0.0, 0.0]; // forces expert 0 to win despite lower logit
        let r_sig = route_experts(&logits, Some(&bias), 2, true, true, 2.5);
        assert_eq!(r_sig[0].0, 0);
        assert_eq!(r_sig[1].0, 1);
        let sum_sig: f32 = r_sig.iter().map(|x| x.1).sum();
        assert!((sum_sig - 2.5).abs() < 1e-5, "expected scaled sum 2.5, got {sum_sig}");
    }

    #[test]
    fn synthetic_lfm2moe_prefill_decode_and_truncate_parity() {
        let hidden = 16usize;
        let n_ff = 16usize;
        let n_experts = 4usize;
        let vocab = 12usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let head_dim = hidden / n_heads; // 4
        let kv_dim = n_kv * head_dim; // 8
        let l_cache = 3usize;
        let pat = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.19).sin()) * 0.3).collect()
        };
        let ones_h = vec![1.0f32; hidden];

        let bytes = Builder::new()
            .kv("general.architecture", Value::String("lfm2moe".into()))
            .kv("lfm2moe.block_count", Value::U32(2))
            .kv("lfm2moe.embedding_length", Value::U32(hidden as u32))
            .kv("lfm2moe.attention.head_count", Value::U32(n_heads as u32))
            .kv("lfm2moe.attention.head_count_kv", Value::Array(vec![Value::U32(0), Value::U32(n_kv as u32)]))
            .kv("lfm2moe.shortconv.l_cache", Value::U32(l_cache as u32))
            .kv("lfm2moe.feed_forward_length", Value::U32(n_ff as u32))
            .kv("lfm2moe.expert_count", Value::U32(n_experts as u32))
            .kv("lfm2moe.expert_used_count", Value::U32(2))
            .kv("lfm2moe.expert_gating_func", Value::U32(2)) // sigmoid
            .kv("lfm2moe.expert_weights_scale", Value::F32(1.5))
            .kv("lfm2moe.vocab_size", Value::U32(vocab as u32))
            .kv("lfm2moe.context_length", Value::U32(64))
            .kv("lfm2moe.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
            .tensor(
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * vocab, 1.0)),
            )
            // Layer 0: LFM2 short-conv + MoE
            .tensor("blk.0.attn_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor(
                "blk.0.shortconv.in_proj.weight",
                &[hidden as u64, (3 * hidden) as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * 3 * hidden, 2.0)),
            )
            .tensor(
                "blk.0.shortconv.conv.weight",
                &[l_cache as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(l_cache * hidden, 3.0)),
            )
            .tensor(
                "blk.0.shortconv.out_proj.weight",
                &[hidden as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * hidden, 4.0)),
            )
            .tensor("blk.0.ffn_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor(
                "blk.0.ffn_gate_inp.weight",
                &[hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_experts, 5.0)),
            )
            .tensor("blk.0.exp_probs_b.bias", &[n_experts as u64], GgmlType::F32, f32_bytes(&[0.1, -0.2, 0.3, 0.0]))
            .tensor(
                "blk.0.ffn_gate_exps.weight",
                &[hidden as u64, n_ff as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff * n_experts, 6.0)),
            )
            .tensor(
                "blk.0.ffn_up_exps.weight",
                &[hidden as u64, n_ff as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff * n_experts, 7.0)),
            )
            .tensor(
                "blk.0.ffn_down_exps.weight",
                &[n_ff as u64, hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(&pat(n_ff * hidden * n_experts, 8.0)),
            )
            // Layer 1: GQA attention + dense SwiGLU
            .tensor("blk.1.attn_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor(
                "blk.1.attn_q.weight",
                &[hidden as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * hidden, 9.0)),
            )
            .tensor(
                "blk.1.attn_k.weight",
                &[hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * kv_dim, 10.0)),
            )
            .tensor(
                "blk.1.attn_v.weight",
                &[hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * kv_dim, 11.0)),
            )
            .tensor(
                "blk.1.attn_output.weight",
                &[hidden as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * hidden, 12.0)),
            )
            .tensor("blk.1.attn_q_norm.weight", &[head_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; head_dim]))
            .tensor("blk.1.attn_k_norm.weight", &[head_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; head_dim]))
            .tensor("blk.1.ffn_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor(
                "blk.1.ffn_gate.weight",
                &[hidden as u64, n_ff as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff, 13.0)),
            )
            .tensor(
                "blk.1.ffn_up.weight",
                &[hidden as u64, n_ff as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff, 14.0)),
            )
            .tensor(
                "blk.1.ffn_down.weight",
                &[n_ff as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(n_ff * hidden, 15.0)),
            )
            .tensor("output_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .build();

        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-lfm2-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("lfm2moe.gguf");
        std::fs::write(&path, bytes).unwrap();

        let mut backend = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        assert_eq!(backend.cfg.family, Family::Lfm2);
        assert_eq!(backend.cfg.is_recurrent, vec![true, false]);
        assert_eq!(backend.cfg.n_kv_heads_per_layer, vec![0, n_kv]);
        assert_eq!(backend.cfg.moe_gating, MoeGating::Sigmoid);
        assert!(backend.cfg.moe_norm_weights);
        assert_eq!(backend.kv_dims, vec![0, kv_dim]);

        // Tied `token_embd.weight` (no separate `output.weight`) + `shortconv` projections + MoE
        // banks must all be placed in GPU VRAM and qualify for the single-command-buffer GpuDecoder!
        let vram_plan = plan_tiered_placement(
            &backend.gguf,
            &backend.cfg,
            TieredBudget { vram_bytes: 64 * 1024 * 1024, ram_bytes: 64 * 1024 * 1024, allow_mmap_stream: false },
            64 * 1024 * 1024,
        )
        .unwrap();
        assert_eq!(vram_plan.tier_of("token_embd.weight"), Tier::GpuVram);
        assert_eq!(vram_plan.tier_of("blk.0.shortconv.in_proj.weight"), Tier::GpuVram);
        assert_eq!(vram_plan.tier_of("blk.0.shortconv.out_proj.weight"), Tier::GpuVram);
        assert_eq!(vram_plan.tier_of("blk.0.ffn_gate_exps.weight"), Tier::GpuVram);
        assert_eq!(vram_plan.tier_of("blk.1.attn_q.weight"), Tier::GpuVram);
        let desc = backend.decode_desc().expect("lfm2moe should qualify for GPU-resident GpuDecoder");
        assert!(matches!(desc.layers[0].mixer, DecodeMixer::ShortConv { .. }));
        assert!(matches!(desc.layers[1].mixer, DecodeMixer::Attention { .. }));
        assert_eq!(desc.lm_head, "token_embd.weight");

        let prompt = vec![1u32, 3, 5, 7];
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
        assert_eq!(full[0].len(), vocab);
        assert!(full[0].iter().all(|v| v.is_finite()));

        // Incremental 2 + 1 + 1 must match full prefill!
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
            assert!((a - b).abs() < 1e-4, "LFM2 prefill vs decode mismatch: {a} vs {b}");
        }

        // Snapshot rollback via `truncate_seq(2, 2)` + re-run [2, 3] must match bit-tight!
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
            assert!((a - b).abs() < 1e-4, "LFM2 post-truncate mismatch: {a} vs {b}");
        }

        // Verify shortconv layer allocated zero KV cache.
        assert!(backend.kv_caches[&2].k[0].is_empty());
        assert!(!backend.kv_caches[&2].k[1].is_empty());

        std::fs::remove_dir_all(dir).ok();
    }

    /// Synthetic 2-layer `qwen35moe` GGUF: layer 0 Gated DeltaNet (`dn_head`-wide heads) + MoE
    /// with a scalar-gated shared expert, layer 1 packed-gate full attention + dense SwiGLU.
    pub(crate) fn build_synthetic_qwen35_gguf(dn_head: usize, tag: &str) -> std::path::PathBuf {
        build_synthetic_qwen35_gguf_ex(dn_head, tag, false)
    }

    /// `expand_k`: store `n_v_heads` key heads, head `j` a copy of the 2 original heads' `j % 2` (the weights of
    /// `attn_qkv` rows and `ssm_conv1d` channels are duplicated). With `nk == nv` there is no head mapping, so this
    /// model must produce exactly the logits of the `nk = 2 < nv = 4` model iff key heads are paired with value heads
    /// in llama.cpp's *tiled* order (`k_head = v_head % nk`).
    pub(crate) fn build_synthetic_qwen35_gguf_ex(dn_head: usize, tag: &str, expand_k: bool) -> std::path::PathBuf {
        build_synthetic_qwen35_gguf_arch(dn_head, tag, expand_k, "qwen35moe")
    }

    /// Like [`build_synthetic_qwen35_gguf_ex`] for GGUF architecture `arch` (`qwen35moe` expands key heads tiled,
    /// `qwen3next` grouped, matching each architecture's llama.cpp head order).
    pub(crate) fn build_synthetic_qwen35_gguf_arch(
        dn_head: usize,
        tag: &str,
        expand_k: bool,
        arch: &str,
    ) -> std::path::PathBuf {
        let tiled = arch != "qwen3next";
        let hidden = 16usize;
        let n_ff = 16usize;
        let n_experts = 4usize;
        let vocab = 12usize;
        // Full-attention layer hyperparams
        let n_q_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 8usize;
        let q_dim = n_q_heads * head_dim; // 16
        let kv_dim = n_kv_heads * head_dim; // 8
                                            // Gated DeltaNet hyperparams (layer 0)
        let d_conv = 4usize;
        let d_state = dn_head; // head_k_dim
        let n_k_orig = 2usize;
        let n_k_heads = if expand_k { 4usize } else { n_k_orig };
        let n_v_heads = 4usize;
        let head_v_dim = dn_head;
        let d_inner = n_v_heads * head_v_dim; // 16
        let k_dim = n_k_heads * d_state; // 8
        let qkv_dim = 2 * k_dim + d_inner; // 32
                                           // Source channel (of the `n_k_orig` model) of every `qkv_dim` channel.
        let orig_k_dim = n_k_orig * d_state;
        let src_ch: Vec<usize> = (0..qkv_dim)
            .map(|c| {
                if c < 2 * k_dim {
                    let (blk, w) = (c / k_dim, c % k_dim);
                    blk * orig_k_dim
                        + (if tiled { (w / d_state) % n_k_orig } else { (w / d_state) / (n_k_heads / n_k_orig) })
                            * d_state
                        + w % d_state
                } else {
                    2 * orig_k_dim + (c - 2 * k_dim)
                }
            })
            .collect();
        let gather = |full: Vec<f32>, row: usize| -> Vec<f32> {
            src_ch.iter().flat_map(|&c| full[c * row..(c + 1) * row].to_vec()).collect()
        };
        let orig_qkv_dim = 2 * orig_k_dim + d_inner;
        let pat = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.17).cos()) * 0.25).collect()
        };
        let qkv_w = gather(pat(hidden * orig_qkv_dim, 2.0), hidden);
        let conv_w = gather(pat(d_conv * orig_qkv_dim, 6.0), d_conv);

        let ones_h = vec![1.0f32; hidden];

        let bytes = Builder::new()
            .kv("general.architecture", Value::String(arch.into()))
            .kv(&format!("{arch}.block_count"), Value::U32(2))
            .kv(&format!("{arch}.full_attention_interval"), Value::U32(2))
            .kv(&format!("{arch}.embedding_length"), Value::U32(hidden as u32))
            .kv(&format!("{arch}.attention.head_count"), Value::U32(n_q_heads as u32))
            .kv(&format!("{arch}.attention.head_count_kv"), Value::U32(n_kv_heads as u32))
            .kv(&format!("{arch}.attention.key_length"), Value::U32(head_dim as u32))
            .kv(&format!("{arch}.rope.dimension_count"), Value::U32(4))
            .kv(&format!("{arch}.feed_forward_length"), Value::U32(n_ff as u32))
            .kv(&format!("{arch}.expert_count"), Value::U32(n_experts as u32))
            .kv(&format!("{arch}.expert_used_count"), Value::U32(2))
            .kv(&format!("{arch}.ssm.conv_kernel"), Value::U32(d_conv as u32))
            .kv(&format!("{arch}.ssm.state_size"), Value::U32(d_state as u32))
            .kv(&format!("{arch}.ssm.group_count"), Value::U32(n_k_heads as u32))
            .kv(&format!("{arch}.ssm.time_step_rank"), Value::U32(n_v_heads as u32))
            .kv(&format!("{arch}.ssm.inner_size"), Value::U32(d_inner as u32))
            .kv(&format!("{arch}.vocab_size"), Value::U32(vocab as u32))
            .kv(&format!("{arch}.context_length"), Value::U32(64))
            .kv(&format!("{arch}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6))
            .tensor(
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * vocab, 1.0)),
            )
            // Layer 0: Gated DeltaNet + MoE + shared expert (uses `post_attention_norm` as pre-FFN norm!)
            .tensor("blk.0.attn_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor("blk.0.attn_qkv.weight", &[hidden as u64, qkv_dim as u64], GgmlType::F32, f32_bytes(&qkv_w))
            .tensor(
                "blk.0.attn_gate.weight",
                &[hidden as u64, d_inner as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * d_inner, 3.0)),
            )
            .tensor(
                "blk.0.ssm_alpha.weight",
                &[hidden as u64, n_v_heads as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_v_heads, 4.0)),
            )
            .tensor(
                "blk.0.ssm_beta.weight",
                &[hidden as u64, n_v_heads as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_v_heads, 5.0)),
            )
            .tensor("blk.0.ssm_a", &[n_v_heads as u64], GgmlType::F32, f32_bytes(&[-0.5, -0.8, -0.3, -1.0]))
            .tensor("blk.0.ssm_dt.bias", &[n_v_heads as u64], GgmlType::F32, f32_bytes(&[0.1, -0.1, 0.2, 0.0]))
            .tensor("blk.0.ssm_conv1d.weight", &[d_conv as u64, qkv_dim as u64], GgmlType::F32, f32_bytes(&conv_w))
            .tensor("blk.0.ssm_norm.weight", &[head_v_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; head_v_dim]))
            .tensor(
                "blk.0.ssm_out.weight",
                &[d_inner as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(d_inner * hidden, 7.0)),
            )
            .tensor("blk.0.post_attention_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor(
                "blk.0.ffn_gate_inp.weight",
                &[hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_experts, 8.0)),
            )
            .tensor(
                "blk.0.ffn_gate_exps.weight",
                &[hidden as u64, n_ff as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff * n_experts, 9.0)),
            )
            .tensor(
                "blk.0.ffn_up_exps.weight",
                &[hidden as u64, n_ff as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff * n_experts, 10.0)),
            )
            .tensor(
                "blk.0.ffn_down_exps.weight",
                &[n_ff as u64, hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(&pat(n_ff * hidden * n_experts, 11.0)),
            )
            .tensor(
                "blk.0.ffn_gate_shexp.weight",
                &[hidden as u64, n_ff as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff, 12.0)),
            )
            .tensor(
                "blk.0.ffn_up_shexp.weight",
                &[hidden as u64, n_ff as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff, 13.0)),
            )
            .tensor(
                "blk.0.ffn_down_shexp.weight",
                &[n_ff as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(n_ff * hidden, 14.0)),
            )
            .tensor(
                "blk.0.ffn_gate_inp_shexp.weight",
                &[hidden as u64, 1],
                GgmlType::F32,
                f32_bytes(&pat(hidden, 15.0)),
            )
            // Layer 1: Gated full attention (packed Q+gate in `attn_q.weight`) + dense SwiGLU
            .tensor("blk.1.attn_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor(
                "blk.1.attn_q.weight",
                &[hidden as u64, (2 * q_dim) as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * 2 * q_dim, 16.0)),
            )
            .tensor(
                "blk.1.attn_k.weight",
                &[hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * kv_dim, 17.0)),
            )
            .tensor(
                "blk.1.attn_v.weight",
                &[hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * kv_dim, 18.0)),
            )
            .tensor(
                "blk.1.attn_output.weight",
                &[q_dim as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(q_dim * hidden, 19.0)),
            )
            .tensor("blk.1.attn_q_norm.weight", &[head_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; head_dim]))
            .tensor("blk.1.attn_k_norm.weight", &[head_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; head_dim]))
            .tensor("blk.1.post_attention_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor(
                "blk.1.ffn_gate.weight",
                &[hidden as u64, n_ff as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff, 20.0)),
            )
            .tensor(
                "blk.1.ffn_up.weight",
                &[hidden as u64, n_ff as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * n_ff, 21.0)),
            )
            .tensor(
                "blk.1.ffn_down.weight",
                &[n_ff as u64, hidden as u64],
                GgmlType::F32,
                f32_bytes(&pat(n_ff * hidden, 22.0)),
            )
            .tensor("output_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor(
                "output.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * vocab, 23.0)),
            )
            .build();

        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-qwen35-{tag}-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("qwen35moe.gguf");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn synthetic_qwen35moe_prefill_decode_and_truncate_parity() {
        let vocab = 12usize;
        let kv_dim = 8usize;
        let path = build_synthetic_qwen35_gguf(4, "cpu");
        let dir = path.parent().unwrap().to_path_buf();

        let mut backend = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        assert_eq!(backend.cfg.family, Family::Qwen35);
        assert_eq!(backend.cfg.is_recurrent, vec![true, false]);
        assert_eq!(backend.cfg.rope_kind, RopeKind::Neox);
        assert!(backend.cfg.moe_norm_weights);
        assert!(backend.layers[0].post_attn_norm_w.is_none());
        assert!(backend.layers[0].ffn_norm_w.is_some());
        assert_eq!(backend.kv_dims, vec![0, kv_dim]);

        let prompt = vec![0u32, 2, 4, 6];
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
        assert_eq!(full[0].len(), vocab);
        assert!(full[0].iter().all(|v| v.is_finite()));

        // Incremental 2 + 1 + 1 must match full prefill!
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
            assert!((a - b).abs() < 1e-4, "Qwen35 prefill vs decode mismatch: {a} vs {b}");
        }

        // Snapshot rollback via `truncate_seq(2, 2)` + re-run [2, 3] must match!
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
            assert!((a - b).abs() < 1e-4, "Qwen35 post-truncate mismatch: {a} vs {b}");
        }

        backend.free_seq(1);
        backend.free_seq(2);
        assert!(backend.kv_caches.is_empty());

        std::fs::remove_dir_all(dir).ok();
    }

    /// Regression: Qwen3.5/3.6 GGUFs store value heads *tiled* (llama.cpp: `ik1 = iv1 % nek1`), so with
    /// `nk < nv` value head `v` reads key head `v % nk`. Real `qwen35moe` files (nk 16, nv 32) produced garbage
    /// with the grouped `v / (nv / nk)` mapping. A model whose key heads are explicitly repeated tiled to `nk == nv`
    /// has no mapping to get wrong and must give identical logits.
    #[test]
    fn qwen35_value_heads_pair_with_key_heads_tiled() {
        // `qwen3next` is the exception: its graph repeat-interleaves key heads (grouped, `v / (nv / nk)`).
        for arch in ["qwen35moe", "qwen3next"] {
            value_heads_pair_with_key_heads(arch);
        }
    }

    fn value_heads_pair_with_key_heads(arch: &str) {
        let item = |tokens: Vec<u32>, start_pos| ForwardItem {
            seq: 1,
            tokens,
            start_pos,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let logits = |expand: bool| {
            let tag = format!("{arch}-{}", if expand { "tiled-ref" } else { "tiled" });
            let path = build_synthetic_qwen35_gguf_arch(4, &tag, expand, arch);
            let mut b = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
            let mut out = b.forward(&[item(vec![1, 3, 5, 7], 0)]).unwrap().remove(0);
            for (pos, tok) in (4usize..).zip([2u32, 9]) {
                out.extend(b.forward(&[item(vec![tok], pos)]).unwrap().remove(0));
            }
            std::fs::remove_dir_all(path.parent().unwrap()).ok();
            out
        };
        let (a, b) = (logits(false), logits(true));
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-4, "{arch}: key-head order mismatch: {x} vs {y}");
        }
    }

    /// Synthetic Muse-Glimmer GGUF (sandwich norms, gated attention, SWA/NoPE pattern) for tests.
    pub(crate) fn build_synthetic_glimmer_gguf(
        is_swa: Vec<bool>,
        rope_base: f64,
        post_scale: f32,
    ) -> std::path::PathBuf {
        let hidden = 16usize;
        let n_ff = 24usize;
        let vocab = 12usize;
        let n_q_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 8usize;
        let q_dim = n_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let n_layers = is_swa.len();
        let pat = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.23).sin()) * 0.3).collect()
        };
        let ones_h = vec![1.0f32; hidden];
        let post_w = vec![post_scale; hidden];

        let mut b = Builder::new()
            .kv("general.architecture", Value::String("muse-glimmer".into()))
            .kv("muse-glimmer.block_count", Value::U32(n_layers as u32))
            .kv("muse-glimmer.embedding_length", Value::U32(hidden as u32))
            .kv("muse-glimmer.attention.head_count", Value::U32(n_q_heads as u32))
            .kv("muse-glimmer.attention.head_count_kv", Value::U32(n_kv_heads as u32))
            .kv("muse-glimmer.attention.key_length", Value::U32(head_dim as u32))
            .kv("muse-glimmer.feed_forward_length", Value::U32(n_ff as u32))
            .kv("muse-glimmer.vocab_size", Value::U32(vocab as u32))
            .kv("muse-glimmer.context_length", Value::U32(64))
            .kv("muse-glimmer.attention.sliding_window", Value::U32(2))
            .kv(
                "muse-glimmer.attention.sliding_window_pattern",
                Value::Array(is_swa.iter().map(|&v| Value::Bool(v)).collect()),
            )
            .kv("muse-glimmer.rope.freq_base", Value::F32(rope_base as f32))
            .kv("muse-glimmer.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
            .kv("muse-glimmer.logit_scale", Value::F32(0.5))
            .kv("muse-glimmer.final_logit_softcapping", Value::F32(20.0))
            .tensor(
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * vocab, 1.0)),
            );
        for il in 0..n_layers {
            let p = format!("blk.{il}");
            let s = (il + 1) as f32 * 5.0;
            b = b
                .tensor(&format!("{p}.attn_norm.weight"), &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
                .tensor(
                    &format!("{p}.attn_q.weight"),
                    &[hidden as u64, q_dim as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(hidden * q_dim, s + 1.0)),
                )
                .tensor(
                    &format!("{p}.attn_k.weight"),
                    &[hidden as u64, kv_dim as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(hidden * kv_dim, s + 2.0)),
                )
                .tensor(
                    &format!("{p}.attn_v.weight"),
                    &[hidden as u64, kv_dim as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(hidden * kv_dim, s + 3.0)),
                )
                .tensor(
                    &format!("{p}.attn_gate.weight"),
                    &[hidden as u64, q_dim as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(hidden * q_dim, s + 4.0)),
                )
                .tensor(
                    &format!("{p}.attn_output.weight"),
                    &[q_dim as u64, hidden as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(q_dim * hidden, s + 5.0)),
                )
                .tensor(
                    &format!("{p}.attn_q_norm.weight"),
                    &[head_dim as u64],
                    GgmlType::F32,
                    f32_bytes(&vec![1.0; head_dim]),
                )
                .tensor(
                    &format!("{p}.attn_k_norm.weight"),
                    &[head_dim as u64],
                    GgmlType::F32,
                    f32_bytes(&vec![1.0; head_dim]),
                )
                .tensor(&format!("{p}.post_attention_norm.weight"), &[hidden as u64], GgmlType::F32, f32_bytes(&post_w))
                .tensor(&format!("{p}.ffn_norm.weight"), &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
                .tensor(
                    &format!("{p}.ffn_gate.weight"),
                    &[hidden as u64, n_ff as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(hidden * n_ff, s + 6.0)),
                )
                .tensor(
                    &format!("{p}.ffn_up.weight"),
                    &[hidden as u64, n_ff as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(hidden * n_ff, s + 7.0)),
                )
                .tensor(
                    &format!("{p}.ffn_down.weight"),
                    &[n_ff as u64, hidden as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(n_ff * hidden, s + 8.0)),
                )
                .tensor(&format!("{p}.post_ffw_norm.weight"), &[hidden as u64], GgmlType::F32, f32_bytes(&post_w));
        }
        let bytes = b
            .tensor("output_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h))
            .tensor(
                "output.weight",
                &[hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(&pat(hidden * vocab, 99.0)),
            )
            .build();
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!(
            "tllm-wgpu-glimmer-{}-{}-{}-{}",
            n_layers,
            rope_base as u64,
            (post_scale * 100.0) as u32,
            crate::test_uid(),
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("glimmer.gguf");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// Ripple-65B (`ricursive`): the CPU forward must match the naive transcription of `modeling_ricursive.py`
    /// (value residual, NoPE global layers, NEOX RoPE on SWA layers, clamped SwiGLU, embedding scale), for both
    /// GGUF conventions (`attn_vres_lambda` tensor vs `value_residual_blend` metadata) and F32 / Q8_0 storage.
    #[test]
    fn synthetic_ricursive_matches_reference_forward() {
        use tllm_core::ripple_ref::{RippleDims, RippleWeights, VresStyle};
        let tokens: Vec<u32> = vec![3, 7, 1, 19, 5, 11, 2, 23, 8];
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-ripple-{}", crate::test_uid()));
        let item = |seq: u64, toks: &[u32], start: usize| ForwardItem {
            seq,
            tokens: toks.to_vec(),
            start_pos: start,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        for (style, quant, tol) in [
            (VresStyle::Tensor, GgmlType::F32, 2e-4f32),
            (VresStyle::Metadata, GgmlType::F32, 2e-4),
            (VresStyle::Tensor, GgmlType::Q8_0, 1e-1),
        ] {
            let w = RippleWeights::synthetic(RippleDims::tiny_cpu(), quant == GgmlType::Q8_0);
            let sub = dir.join(format!("{style:?}-{quant:?}"));
            let path = w.write_gguf(&sub, style, quant);
            let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
            assert_eq!(be.cfg.family, Family::Ripple);
            assert_eq!(be.cfg.rope_kind, RopeKind::Neox);
            assert_eq!(be.cfg.has_rope, vec![true, true, false, true, false]);
            assert_eq!(be.cfg.post_norm_eps, be.cfg.eps);
            assert!(be.has_vres);
            let reference = w.forward_logits(&tokens);
            // Whole-prompt prefill: last-position logits.
            let got = be.forward(&[item(1, &tokens, 0)]).unwrap();
            let want = &reference[tokens.len() - 1];
            let max_err = got[0].iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max_err < tol, "{style:?}/{quant:?}: prefill max err {max_err}");
            // Incremental decode across the sliding window (window = 3): prefill 5, then one token at a time.
            be.forward(&[ForwardItem { need_logits: false, ..item(2, &tokens[..5], 0) }]).unwrap();
            for t in 5..tokens.len() {
                let step = be.forward(&[item(2, &tokens[t..t + 1], t)]).unwrap();
                let err = step[0].iter().zip(&reference[t]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(err < tol, "{style:?}/{quant:?}: decode step {t} err {err}");
            }
            std::fs::remove_dir_all(&sub).ok();
        }

        // Each Ripple-specific mechanism must actually change the logits (the oracle is not vacuous).
        let base = RippleWeights::synthetic(RippleDims::tiny_cpu(), false);
        let ref_base = base.forward_logits(&tokens);
        let last = tokens.len() - 1;
        let differs = |d: RippleDims| {
            let w = RippleWeights::synthetic(d, false);
            w.forward_logits(&tokens)[last].iter().zip(&ref_base[last]).any(|(a, b)| (a - b).abs() > 1e-3)
        };
        assert!(differs(RippleDims { clamp: 0.0, ..RippleDims::tiny_cpu() }), "swiglu clamp must matter");
        assert!(differs(RippleDims { value_residual: false, ..RippleDims::tiny_cpu() }), "value residual must matter");
        assert!(
            differs(RippleDims { is_swa: vec![true; 5], ..RippleDims::tiny_cpu() }),
            "NoPE global layers must matter"
        );
        assert!(differs(RippleDims { window: 100, ..RippleDims::tiny_cpu() }), "sliding window must matter");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn synthetic_muse_glimmer_sandwich_norm_and_nope_global_layer() {
        let build_glimmer = build_synthetic_glimmer_gguf;

        // 1. Global-only layer (`is_swa = [false]`) MUST be NoPE: changing rope_base gives exact same logits!
        let p_nope_a = build_glimmer(vec![false], 10_000.0, 1.0);
        let p_nope_b = build_glimmer(vec![false], 500_000.0, 1.0);
        let mut b_a = CpuGgufBackend::load(&p_nope_a, TieredBudget::default()).unwrap();
        let mut b_b = CpuGgufBackend::load(&p_nope_b, TieredBudget::default()).unwrap();
        assert_eq!(b_a.cfg.family, Family::MuseGlimmer);
        assert!(b_a.cfg.embd_rms_norm);
        assert_eq!(b_a.cfg.post_norm_eps, 1e-8);
        assert_eq!(b_a.cfg.rope_kind, RopeKind::Norm);
        assert_eq!(b_a.cfg.has_rope, vec![false]);
        let item = ForwardItem {
            seq: 1,
            tokens: vec![1, 2, 3, 4],
            start_pos: 0,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let out_a = b_a.forward(std::slice::from_ref(&item)).unwrap();
        let out_b = b_b.forward(std::slice::from_ref(&item)).unwrap();
        assert_eq!(out_a[0], out_b[0], "global Muse-Glimmer layer must be NoPE");

        // 2. Hybrid 4-layer [SWA, SWA, SWA, Global]: check prefill vs decode parity and sandwich-norm effect.
        let p_hyb_1 = build_glimmer(vec![true, true, true, false], 500_000.0, 1.0);
        let p_hyb_2 = build_glimmer(vec![true, true, true, false], 500_000.0, 0.25);
        let mut h1 = CpuGgufBackend::load(&p_hyb_1, TieredBudget::default()).unwrap();
        let mut h2 = CpuGgufBackend::load(&p_hyb_2, TieredBudget::default()).unwrap();
        assert_eq!(h1.cfg.has_rope, vec![true, true, true, false]);
        let full = h1.forward(std::slice::from_ref(&item)).unwrap();
        let full_scaled = h2.forward(std::slice::from_ref(&item)).unwrap();
        assert!(
            full[0].iter().zip(&full_scaled[0]).any(|(a, b)| (a - b).abs() > 1e-3),
            "sandwich post_attention_norm / post_ffw_norm must affect logits"
        );
        let _ = h1
            .forward(&[ForwardItem {
                seq: 2,
                tokens: vec![1, 2],
                start_pos: 0,
                block_table: vec![0],
                need_logits: false,
                embed_overrides: vec![],
            }])
            .unwrap();
        let step = h1
            .forward(&[ForwardItem {
                seq: 2,
                tokens: vec![3, 4],
                start_pos: 2,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        for (a, b) in full[0].iter().zip(&step[0]) {
            assert!((a - b).abs() < 1e-4, "Muse-Glimmer prefill vs decode mismatch: {a} vs {b}");
        }

        for p in [p_nope_a, p_nope_b, p_hyb_1, p_hyb_2] {
            std::fs::remove_dir_all(p.parent().unwrap()).ok();
        }
    }

    #[test]
    fn cpu_dot_gguf_row_matches_dequant_for_q6k_and_mxfp4() {
        let n_in = 256usize;
        let x: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.05).sin()).collect();
        let mut scratch = vec![0.0f32; n_in];
        let mut deq = vec![0.0f32; n_in];

        // Q6_K
        let mut q6k = vec![0u8; 210];
        for (i, b) in q6k.iter_mut().take(192).enumerate() {
            *b = ((i * 31 + 7) & 0xff) as u8;
        }
        for i in 0..16 {
            q6k[192 + i] = ((i as i8) - 8) as u8;
        }
        let d = half::f16::from_f32(0.0625).to_le_bytes();
        q6k[208] = d[0];
        q6k[209] = d[1];
        let got_q6k = dot_gguf_row(GgmlType::Q6K, &q6k, &x, &mut scratch).unwrap();
        dequant_gguf_row(GgmlType::Q6K, &q6k, &mut deq).unwrap();
        let exp_q6k: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((got_q6k - exp_q6k).abs() < 1e-4);

        // MXFP4
        let mut mx = vec![0u8; (n_in / 32) * 17];
        for blk in 0..(n_in / 32) {
            let off = blk * 17;
            mx[off] = (125 + blk % 4) as u8;
            for j in 0..16 {
                mx[off + 1 + j] = ((blk * 17 + j * 9) & 0xff) as u8;
            }
        }
        let got_mx = dot_gguf_row(GgmlType::MXFP4, &mx, &x, &mut scratch).unwrap();
        dequant_gguf_row(GgmlType::MXFP4, &mx, &mut deq).unwrap();
        let exp_mx: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((got_mx - exp_mx).abs() < 1e-4);
    }

    #[test]
    fn ud_q4_k_xl_lfm2moe_fits_apple_m1_6gib_with_gpu_experts() {
        // Simulate real-world `unsloth/LFM2.5-8B-A1B-GGUF:UD-Q4_K_XL` (~5.1 GB total) on a
        // 6.0 GiB unified Apple M1 Metal budget! Previously, missing Q5_K/IQ4_XS kernels + the
        // all-or-nothing `all_gpu_ok` gate yielded `gpu_experts=0` and `vram_mb=158`.
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let hidden = 2048u64;
        let n_ff = 1792u64;
        let n_experts = 32u64;
        let n_layers = 24usize;
        let vocab = 65_536u64;

        let mut o = Vec::new();
        o.extend_from_slice(b"GGUF");
        o.extend_from_slice(&3u32.to_le_bytes());
        let n_tensors = 3 + n_layers * 10;
        o.extend_from_slice(&(n_tensors as u64).to_le_bytes());
        let kvs: Vec<(&str, Value)> = vec![
            ("general.architecture", Value::String("lfm2moe".into())),
            ("lfm2moe.block_count", Value::U32(n_layers as u32)),
            ("lfm2moe.embedding_length", Value::U32(hidden as u32)),
            ("lfm2moe.attention.head_count", Value::U32(16)),
            ("lfm2moe.attention.head_count_kv", Value::U32(8)),
            ("lfm2moe.feed_forward_length", Value::U32(n_ff as u32)),
            ("lfm2moe.expert_count", Value::U32(n_experts as u32)),
            ("lfm2moe.expert_used_count", Value::U32(4)),
            ("lfm2moe.vocab_size", Value::U32(vocab as u32)),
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
            o.extend_from_slice(&ty.wire_id().to_le_bytes());
            o.extend_from_slice(&off.to_le_bytes());
            let sz = ty.bytes_for(dims.iter().product::<u64>()) as u64;
            off += sz.div_ceil(32) * 32;
        };
        add_t("token_embd.weight", &[hidden, vocab], GgmlType::Q6K);
        add_t("output_norm.weight", &[hidden], GgmlType::F32);
        add_t("output.weight", &[hidden, vocab], GgmlType::Q6K);
        for il in 0..n_layers {
            let p = format!("blk.{il}");
            add_t(&format!("{p}.attn_norm.weight"), &[hidden], GgmlType::F32);
            add_t(&format!("{p}.attn_q.weight"), &[hidden, hidden], GgmlType::Q8_0);
            add_t(&format!("{p}.attn_k.weight"), &[hidden, 1024], GgmlType::Q8_0);
            add_t(&format!("{p}.attn_v.weight"), &[hidden, 1024], GgmlType::Q8_0);
            add_t(&format!("{p}.attn_output.weight"), &[hidden, hidden], GgmlType::Q8_0);
            add_t(&format!("{p}.ffn_norm.weight"), &[hidden], GgmlType::F32);
            add_t(&format!("{p}.ffn_gate_inp.weight"), &[hidden, n_experts], GgmlType::F32);
            // Mixed UD-Q4_K_XL expert quantizations (Q4_K, Q5_K, IQ4_XS, Q6_K, Q4_0, Q5_0, IQ4_NL).
            let (g_ty, u_ty, d_ty) = match il % 3 {
                0 => (GgmlType::Q4K, GgmlType::Q5K, GgmlType::IQ4XS),
                1 => (GgmlType::IQ4XS, GgmlType::Q4K, GgmlType::Q6K),
                _ => (GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::IQ4NL),
            };
            add_t(&format!("{p}.ffn_gate_exps.weight"), &[hidden, n_ff, n_experts], g_ty);
            add_t(&format!("{p}.ffn_up_exps.weight"), &[hidden, n_ff, n_experts], u_ty);
            add_t(&format!("{p}.ffn_down_exps.weight"), &[n_ff, hidden, n_experts], d_ty);
        }
        while o.len() % 32 != 0 {
            o.push(0);
        }

        let g = Gguf::from_header_bytes(&[("ud-q4-k-xl.gguf".to_string(), o)]).unwrap();
        let cfg = DesktopModelConfig::from_gguf(&g).unwrap();
        let budget = TieredBudget { vram_bytes: 6 * GIB, ram_bytes: 8 * GIB, allow_mmap_stream: true };
        let plan = plan_tiered_placement(&g, &cfg, budget, 4 * GIB).unwrap();
        let total_gpu_experts: usize = plan.vram_experts_per_tensor.values().sum();
        eprintln!(
            "UD-Q4_K_XL Apple M1 6GiB placement: gpu_experts={total_gpu_experts} vram_mb={} ram_mb={} mmap_mb={}",
            plan.vram_used / MIB,
            plan.ram_used / MIB,
            plan.mmap_bytes / MIB,
        );
        assert!(total_gpu_experts > 0, "Apple M1 6 GiB must place UD-Q4_K_XL experts in GPU VRAM");
        assert!(plan.vram_used > 2 * GIB, "expected most of UD-Q4_K_XL in VRAM, got {} MiB", plan.vram_used / MIB);
        for il in 0..n_layers {
            assert_eq!(plan.vram_experts_for(&format!("blk.{il}.ffn_gate_exps.weight"), il), n_experts as usize);
            assert_eq!(plan.vram_experts_for(&format!("blk.{il}.ffn_up_exps.weight"), il), n_experts as usize);
            assert_eq!(plan.vram_experts_for(&format!("blk.{il}.ffn_down_exps.weight"), il), n_experts as usize);
        }
        assert_eq!(plan.tier_of("blk.0.ffn_down_exps.weight"), Tier::GpuVram);
    }

    #[test]
    fn mixed_moe_layer_keeps_supported_tensors_on_gpu_even_with_iq2_sibling() {
        const MIB: u64 = 1024 * 1024;
        let hidden = 1024u64;
        let n_ff = 1024u64;
        let n_experts = 16u64;
        let mut o = Vec::new();
        o.extend_from_slice(b"GGUF");
        o.extend_from_slice(&3u32.to_le_bytes());
        o.extend_from_slice(&5u64.to_le_bytes()); // 5 tensors
        let kvs: Vec<(&str, Value)> = vec![
            ("general.architecture", Value::String("lfm2moe".into())),
            ("lfm2moe.block_count", Value::U32(1)),
            ("lfm2moe.embedding_length", Value::U32(hidden as u32)),
            ("lfm2moe.attention.head_count", Value::U32(8)),
            ("lfm2moe.expert_count", Value::U32(n_experts as u32)),
            ("lfm2moe.expert_used_count", Value::U32(2)),
            ("lfm2moe.vocab_size", Value::U32(1024)),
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
            o.extend_from_slice(&ty.wire_id().to_le_bytes());
            o.extend_from_slice(&off.to_le_bytes());
            let sz = ty.bytes_for(dims.iter().product::<u64>()) as u64;
            off += sz.div_ceil(32) * 32;
        };
        add_t("token_embd.weight", &[hidden, 1024], GgmlType::Q8_0);
        add_t("blk.0.ffn_gate_inp.weight", &[hidden, n_experts], GgmlType::F32);
        add_t("blk.0.ffn_gate_exps.weight", &[hidden, n_ff, n_experts], GgmlType::Q4K);
        add_t("blk.0.ffn_up_exps.weight", &[hidden, n_ff, n_experts], GgmlType::Q5K);
        add_t("blk.0.ffn_down_exps.weight", &[n_ff, hidden, n_experts], GgmlType::Q8_1); // unsupported exotic quant!
        while o.len() % 32 != 0 {
            o.push(0);
        }

        let g = Gguf::from_header_bytes(&[("mixed-iq2.gguf".to_string(), o)]).unwrap();
        let cfg = DesktopModelConfig::from_gguf(&g).unwrap();
        let budget = TieredBudget { vram_bytes: 512 * MIB, ram_bytes: 512 * MIB, allow_mmap_stream: true };
        let plan = plan_tiered_placement(&g, &cfg, budget, 256 * MIB).unwrap();

        // Supported tensors stay in GPU VRAM even though their sibling `down_exps` is IQ2_XXS!
        assert_eq!(plan.vram_experts_for("blk.0.ffn_gate_exps.weight", 0), n_experts as usize);
        assert_eq!(plan.vram_experts_for("blk.0.ffn_up_exps.weight", 0), n_experts as usize);
        assert_eq!(plan.vram_experts_for("blk.0.ffn_down_exps.weight", 0), 0);
        assert_eq!(plan.tier_of("blk.0.ffn_gate_exps.weight"), Tier::GpuVram);
        assert_eq!(plan.tier_of("blk.0.ffn_up_exps.weight"), Tier::GpuVram);
        assert_eq!(plan.tier_of("blk.0.ffn_down_exps.weight"), Tier::HostRam);
        assert_eq!(plan.ram_experts_for("blk.0.ffn_down_exps.weight", 0), n_experts as usize);
    }

    #[test]
    fn expert_lru_cache_hits_evicts_and_skips_oversized() {
        let mut cache = ExpertLruCache::new(10);
        assert!(cache.get((0, 0)).is_none());
        assert_eq!(cache.stats().misses, 1);

        // Insert 4 bytes (0, 0) and 4 bytes (0, 1) -> used = 8.
        assert!(cache.insert((0, 0), &[1, 2, 3, 4]).is_some());
        assert!(cache.insert((0, 1), &[5, 6, 7, 8]).is_some());
        assert_eq!(cache.stats().used_bytes, 8);

        // Touch (0, 0) so (0, 1) becomes LRU.
        assert_eq!(&*cache.get((0, 0)).unwrap(), &[1, 2, 3, 4]);
        assert_eq!(cache.stats().hits, 1);

        // Insert 4 bytes (0, 2) -> must evict (0, 1), keep (0, 0) and (0, 2).
        assert!(cache.insert((0, 2), &[9, 10, 11, 12]).is_some());
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get((0, 1)).is_none());
        assert!(cache.get((0, 0)).is_some());
        assert!(cache.get((0, 2)).is_some());

        // Oversized item is skipped safely.
        assert!(cache.insert((1, 0), &[0u8; 16]).is_none());
        // Prefetch warms without changing hit/miss counters.
        let prev_hits = cache.stats().hits;
        let prev_misses = cache.stats().misses;
        cache.prefetch((2, 0), &[42, 43]);
        assert_eq!(cache.stats().hits, prev_hits);
        assert_eq!(cache.stats().misses, prev_misses);
        assert_eq!(&*cache.get((2, 0)).unwrap(), &[42, 43]);
    }
}
