//! Tiered pure-Rust `WgpuBackend` executing hot weights & compute kernels on Metal / Vulkan / DX12
//! while seamlessly overflowing cold layers and MoE experts to host RAM and zero-copy GGUF mmap.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use tllm_core::engine::{Backend, BackendInfo, ForwardItem};
use tllm_core::kv::SeqId;
use tllm_gguf::{GgmlType, Gguf};

use crate::cpu::{
    plan_tiered_placement, ComputeAccel, CpuGgufBackend, DesktopModelConfig, ExpertCacheStats, Tier, TieredBudget,
    TieredPlan,
};
use crate::device::{open_device, WgpuAdapterInfo};
use crate::shaders::{has_wgsl_matvec, upload_packed_weight, WgpuComputePipelines};

struct GpuWeightBuffer {
    ty: GgmlType,
    buf: wgpu::Buffer,
}

struct WgpuAccel {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: WgpuComputePipelines,
    max_single_buf: u64,
    weights: HashMap<String, GpuWeightBuffer>,
    /// Hot MoE experts uploaded to GPU storage buffers, keyed by `(tensor_name, expert_idx)`.
    experts: HashMap<(String, usize), GpuWeightBuffer>,
}

impl WgpuAccel {
    fn matmul_fits_device(&self, n_in: usize, n_out: usize, n_rows: usize) -> bool {
        let x_bytes = (n_rows as u64).saturating_mul(n_in as u64).saturating_mul(4);
        let out_bytes = (n_rows as u64).saturating_mul(n_out as u64).saturating_mul(4);
        x_bytes <= self.max_single_buf && out_bytes <= self.max_single_buf
    }
}

impl ComputeAccel for WgpuAccel {
    fn try_matmul(&self, name: &str, x: &[f32], n_in: usize, n_out: usize, n_rows: usize) -> Result<Option<Vec<f32>>> {
        let Some(gw) = self.weights.get(name) else {
            return Ok(None);
        };
        if !self.matmul_fits_device(n_in, n_out, n_rows) {
            return Ok(None);
        }
        let out = self.pipelines.matmul_packed(&self.device, &self.queue, gw.ty, &gw.buf, x, n_in, n_out, n_rows)?;
        Ok(Some(out))
    }

    fn try_expert_matmul(
        &self,
        name: &str,
        expert_idx: usize,
        x: &[f32],
        n_in: usize,
        n_out: usize,
        n_rows: usize,
    ) -> Result<Option<Vec<f32>>> {
        let Some(gw) = self.experts.get(&(name.to_string(), expert_idx)) else {
            return Ok(None);
        };
        if !self.matmul_fits_device(n_in, n_out, n_rows) {
            return Ok(None);
        }
        let out = self.pipelines.matmul_packed(&self.device, &self.queue, gw.ty, &gw.buf, x, n_in, n_out, n_rows)?;
        Ok(Some(out))
    }

    fn try_rms_norm(&self, x: &[f32], w: &[f32], n_rows: usize, dim: usize, eps: f32) -> Result<Option<Vec<f32>>> {
        // Avoid PCIe/queue roundtrip overhead on tiny vectors; offload substantial norms to GPU.
        if n_rows * dim < 2048 {
            return Ok(None);
        }
        Ok(Some(self.pipelines.rms_norm(&self.device, &self.queue, x, w, n_rows, dim, eps)?))
    }

    fn try_gated_act_mul(&self, gate: &[f32], up: &[f32], use_gelu: bool) -> Result<Option<Vec<f32>>> {
        if gate.len() < 4096 {
            return Ok(None);
        }
        Ok(Some(self.pipelines.gated_act_mul(&self.device, &self.queue, gate, up, use_gelu)?))
    }

    fn try_rope(
        &self,
        data: &[f32],
        cos: &[f32],
        sin: &[f32],
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        neox: bool,
    ) -> Result<Option<Vec<f32>>> {
        if data.len() < 4096 {
            return Ok(None);
        }
        Ok(Some(self.pipelines.rope(
            &self.device,
            &self.queue,
            data,
            cos,
            sin,
            n_tokens,
            n_heads,
            head_dim,
            rope_dim,
            neox,
        )?))
    }
}

/// Cross-platform pure-Rust `wgpu` backend (Metal, Vulkan, DX12) with Strata/LocalMaxxer tiered memory.
pub struct WgpuBackend {
    adapter: WgpuAdapterInfo,
    accel: WgpuAccel,
    inner: CpuGgufBackend,
}

impl WgpuBackend {
    /// Load a GGUF model onto the selected `wgpu` GPU/iGPU adapter with tiered VRAM/RAM/mmap placement.
    pub fn load(path: &Path, budget: TieredBudget, prefer_gpu_idx: Option<usize>) -> Result<Self> {
        let (adapter, device, queue) = open_device(prefer_gpu_idx)?;
        let gguf = Arc::new(Gguf::open(path).with_context(|| format!("open GGUF {}", path.display()))?);
        let cfg = DesktopModelConfig::from_gguf(&gguf)?;
        cfg.ensure_supported()?;

        // Cap VRAM budget to the adapter's estimated VRAM when caller passes an oversized budget,
        // and cap single buffer uploads to the live device's `min(max_buffer_size, max_storage_buffer_binding_size)`.
        let dev_limits = device.limits();
        let max_single_buf = dev_limits.max_buffer_size.min(dev_limits.max_storage_buffer_binding_size as u64);
        let effective_budget = TieredBudget {
            vram_bytes: budget.vram_bytes.min(adapter.estimated_vram_bytes),
            ram_bytes: budget.ram_bytes,
            allow_mmap_stream: budget.allow_mmap_stream,
        };
        let plan = plan_tiered_placement(&gguf, &cfg, effective_budget, max_single_buf)?;
        let pipelines = WgpuComputePipelines::compile(&device);

        // Upload every tensor placed in `Tier::GpuVram` directly as packed GGUF bytes.
        let mut weights = HashMap::new();
        let mut experts = HashMap::new();

        for t in &gguf.tensors {
            if t.name.contains("_exps") && t.dims.len() >= 3 {
                let lid = t
                    .name
                    .strip_prefix("blk.")
                    .and_then(|r| r.split('.').next())
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                let vram_exps = plan.vram_experts_for(&t.name, lid);
                if vram_exps > 0 && has_wgsl_matvec(t.ty) {
                    let n_in = t.dims[0] as usize;
                    let n_out = t.dims[1] as usize;
                    let exp_bytes = t.ty.bytes_for(n_in as u64) * n_out;
                    let full = gguf.tensor_bytes(t)?;
                    for e in 0..vram_exps {
                        let s = e * exp_bytes;
                        let buf = upload_packed_weight(&device, &format!("{}#e{e}", t.name), &full[s..s + exp_bytes]);
                        experts.insert((t.name.clone(), e), GpuWeightBuffer { ty: t.ty, buf });
                    }
                }
            } else if plan.tier_of(&t.name) == Tier::GpuVram && has_wgsl_matvec(t.ty) && t.dims.len() >= 2 {
                let bytes = gguf.tensor_bytes(t)?;
                let buf = upload_packed_weight(&device, &t.name, bytes);
                weights.insert(t.name.clone(), GpuWeightBuffer { ty: t.ty, buf });
            }
        }

        tracing::info!(
            adapter = %adapter.name,
            backend = ?adapter.backend,
            vendor = ?adapter.vendor,
            gpu_tensors = weights.len(),
            gpu_experts = experts.len(),
            vram_mb = plan.vram_used / (1024 * 1024),
            ram_mb = plan.ram_used / (1024 * 1024),
            mmap_mb = plan.mmap_bytes / (1024 * 1024),
            "loaded WgpuBackend"
        );

        let inner = CpuGgufBackend::from_parts(gguf, cfg, plan)?;
        let accel = WgpuAccel { device, queue, pipelines, max_single_buf, weights, experts };
        Ok(Self { adapter, accel, inner })
    }

    pub fn adapter_info(&self) -> &WgpuAdapterInfo {
        &self.adapter
    }

    pub fn placement(&self) -> &TieredPlan {
        self.inner.placement()
    }

    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.inner.expert_cache_stats()
    }

    pub fn config(&self) -> &DesktopModelConfig {
        self.inner.config()
    }

    pub fn free_seq(&mut self, seq: SeqId) {
        self.inner.free_seq(seq);
    }
}

impl Backend for WgpuBackend {
    fn info(&self) -> BackendInfo {
        self.inner.info()
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        self.inner.forward_with_accel(items, &self.accel)
    }

    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        self.inner.embed_with_accel(inputs, &self.accel)
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        self.inner.truncate_seq(seq, new_computed_len);
    }

    fn release(&mut self, seq: SeqId) {
        self.inner.release(seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::build_synthetic_llama_gguf;

    #[test]
    fn wgpu_backend_matches_cpu_golden_when_adapter_present() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let path = build_synthetic_llama_gguf("wgpu-parity");
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();

        let item = ForwardItem {
            seq: 1,
            tokens: vec![1, 3, 5, 7],
            start_pos: 0,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let cpu_logits = cpu.forward(std::slice::from_ref(&item)).unwrap();
        let gpu_logits = gpu.forward(&[item]).unwrap();
        assert_eq!(cpu_logits[0].len(), gpu_logits[0].len());
        for (c, g) in cpu_logits[0].iter().zip(&gpu_logits[0]) {
            assert!((c - g).abs() < 1e-3, "WgpuBackend vs CPU mismatch: cpu={c} gpu={g}");
        }

        // Single-token decode parity after prefill.
        let dec = ForwardItem {
            seq: 1,
            tokens: vec![2],
            start_pos: 4,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let cpu_dec = cpu.forward(std::slice::from_ref(&dec)).unwrap();
        let gpu_dec = gpu.forward(&[dec]).unwrap();
        for (c, g) in cpu_dec[0].iter().zip(&gpu_dec[0]) {
            assert!((c - g).abs() < 1e-3, "WgpuBackend decode mismatch: cpu={c} gpu={g}");
        }

        gpu.truncate_seq(1, 2);
        gpu.free_seq(1);
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}
