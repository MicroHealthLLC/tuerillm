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
    plan_tiered_placement, ComputeAccel, CpuGgufBackend, CpuOnlyAccel, DesktopModelConfig, ExpertCacheStats, Tier,
    TieredBudget, TieredPlan,
};
use crate::device::{open_device, WgpuAdapterInfo};
use crate::gpu_decode::GpuDecoder;
use crate::shaders::{has_wgsl_matvec, upload_packed_weight, WgpuComputePipelines};

pub(crate) struct GpuWeightBuffer {
    pub(crate) ty: GgmlType,
    /// Row-chunks of the weight (one entry unless the tensor exceeds the device's storage-binding
    /// limit, e.g. a 750 MB LM head on a 128 MiB-binding adapter). Chunk row counts are multiples
    /// of [`CHUNK_ROW_ALIGN`] so each chunk's output slice is a legal storage-buffer binding offset.
    pub(crate) chunks: Vec<WeightChunk>,
}

pub(crate) struct WeightChunk {
    pub(crate) buf: wgpu::Buffer,
    pub(crate) rows: usize,
}

/// Row granularity of weight chunks (4 B * 256 rows = 1 KiB output alignment).
pub(crate) const CHUNK_ROW_ALIGN: usize = 256;

impl GpuWeightBuffer {
    fn single(ty: GgmlType, buf: wgpu::Buffer, rows: usize) -> Self {
        Self { ty, chunks: vec![WeightChunk { buf, rows }] }
    }

    /// Matmul over all chunks, interleaving the per-chunk outputs back into `[row][n_out]`.
    fn matmul(&self, accel: &WgpuAccel, x: &[f32], n_in: usize, n_out: usize, n_rows: usize) -> Result<Vec<f32>> {
        if let [only] = self.chunks.as_slice() {
            return accel.pipelines.matmul_packed(
                &accel.device,
                &accel.queue,
                self.ty,
                &only.buf,
                x,
                n_in,
                n_out,
                n_rows,
            );
        }
        let mut out = vec![0.0f32; n_rows * n_out];
        let mut row_start = 0usize;
        for c in &self.chunks {
            let part =
                accel.pipelines.matmul_packed(&accel.device, &accel.queue, self.ty, &c.buf, x, n_in, c.rows, n_rows)?;
            for r in 0..n_rows {
                out[r * n_out + row_start..r * n_out + row_start + c.rows]
                    .copy_from_slice(&part[r * c.rows..(r + 1) * c.rows]);
            }
            row_start += c.rows;
        }
        Ok(out)
    }
}

pub(crate) struct WgpuAccel {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) pipelines: WgpuComputePipelines,
    pub(crate) max_single_buf: u64,
    /// Cleared when the load-time self-check finds the adapter disagreeing with the CPU reference.
    pub(crate) enabled: bool,
    pub(crate) weights: HashMap<String, GpuWeightBuffer>,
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
        if !self.enabled {
            return Ok(None);
        }
        let Some(gw) = self.weights.get(name) else {
            return Ok(None);
        };
        if !self.matmul_fits_device(n_in, n_out, n_rows) {
            return Ok(None);
        }
        let out = gw.matmul(self, x, n_in, n_out, n_rows)?;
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
        if !self.enabled {
            return Ok(None);
        }
        let Some(gw) = self.experts.get(&(name.to_string(), expert_idx)) else {
            return Ok(None);
        };
        if !self.matmul_fits_device(n_in, n_out, n_rows) {
            return Ok(None);
        }
        let out = gw.matmul(self, x, n_in, n_out, n_rows)?;
        Ok(Some(out))
    }

    fn try_rms_norm(&self, x: &[f32], w: &[f32], n_rows: usize, dim: usize, eps: f32) -> Result<Option<Vec<f32>>> {
        // Avoid PCIe/queue roundtrip overhead on tiny vectors; offload substantial norms to GPU.
        if !self.enabled || n_rows * dim < 2048 {
            return Ok(None);
        }
        Ok(Some(self.pipelines.rms_norm(&self.device, &self.queue, x, w, n_rows, dim, eps)?))
    }

    fn try_gated_act_mul(&self, gate: &[f32], up: &[f32], use_gelu: bool) -> Result<Option<Vec<f32>>> {
        if !self.enabled || gate.len() < 4096 {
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
        if !self.enabled || data.len() < 4096 {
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
    /// GPU-resident single-token decode graph (dense attention models fully resident in VRAM).
    decoder: Option<GpuDecoder>,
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
        let mut plan = plan_tiered_placement(&gguf, &cfg, effective_budget, max_single_buf)?;
        // Unified-memory adapters (Apple Silicon, APUs, iGPUs) draw "VRAM" and host RAM from the *same*
        // physical pool, but the caller sizes both budgets from the machine's RAM independently
        // (e.g. 0.75 x RAM for the GPU plus all available RAM for host copies = 1.75x RAM). That
        // oversubscribes memory, pushes macOS into swap and turns decoding into minutes per token.
        // Re-plan with the host-RAM tier limited to what the GPU tier left over.
        if adapter.unified_memory && plan.vram_used > 0 {
            let reduced = host_budget_after_gpu(effective_budget, true, plan.vram_used);
            plan = plan_tiered_placement(&gguf, &cfg, reduced, max_single_buf)?;
        }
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
                        experts.insert((t.name.clone(), e), GpuWeightBuffer::single(t.ty, buf, n_out));
                    }
                }
            } else if plan.tier_of(&t.name) == Tier::GpuVram && has_wgsl_matvec(t.ty) && t.dims.len() >= 2 {
                let bytes = gguf.tensor_bytes(t)?;
                let n_out = t.dims[1] as usize;
                if bytes.len() as u64 <= max_single_buf {
                    let buf = upload_packed_weight(&device, &t.name, bytes);
                    weights.insert(t.name.clone(), GpuWeightBuffer::single(t.ty, buf, n_out));
                } else {
                    let row_bytes = t.ty.bytes_for(t.dims[0]);
                    let rows_per = (max_single_buf as usize / row_bytes.max(1)) / CHUNK_ROW_ALIGN * CHUNK_ROW_ALIGN;
                    let mut chunks = Vec::new();
                    let mut start = 0usize;
                    while start < n_out {
                        let rows = rows_per.min(n_out - start);
                        let slice = &bytes[start * row_bytes..(start + rows) * row_bytes];
                        chunks.push(WeightChunk { buf: upload_packed_weight(&device, &t.name, slice), rows });
                        start += rows;
                    }
                    weights.insert(t.name.clone(), GpuWeightBuffer { ty: t.ty, chunks });
                }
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

        let mut inner = CpuGgufBackend::from_parts(gguf, cfg, plan)?;
        let mut accel = WgpuAccel { device, queue, pipelines, max_single_buf, enabled: true, weights, experts };
        let mut decoder = GpuDecoder::new(&inner, &accel);
        if decoder.is_some() {
            tracing::info!("GPU-resident single-token decode enabled (one command buffer per token)");
        }
        if std::env::var_os("TLLM_WGPU_NO_SELFCHECK").is_none() && inner.placement().mmap_bytes < (2u64 << 30) {
            self_check(&mut inner, &mut accel, &mut decoder);
        }
        Ok(Self { adapter, accel, inner, decoder })
    }

    /// Whether single-token decode runs as one GPU-resident command buffer per token.
    pub fn resident_decode_active(&self) -> bool {
        self.decoder.is_some()
    }

    /// Whether GPU kernels are enabled (cleared when the load-time self-check disagreed with the CPU).
    pub fn gpu_compute_enabled(&self) -> bool {
        self.accel.enabled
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
        if let Some(dec) = self.decoder.as_mut() {
            if !items.is_empty()
                && items.iter().all(|it| it.tokens.len() == 1 && it.need_logits && it.embed_overrides.is_empty())
            {
                let mut out = Vec::with_capacity(items.len());
                let mut failure = None;
                for it in items {
                    match dec.step(&mut self.inner, &self.accel, it) {
                        Ok(l) => out.push(l),
                        Err(e) => {
                            failure = Some(e);
                            break;
                        }
                    }
                }
                match failure {
                    None => return Ok(out),
                    Some(e) => {
                        tracing::warn!(error = %e, "GPU-resident decode failed; falling back to per-op path");
                        self.decoder = None;
                    }
                }
            }
        }
        self.inner.forward_with_accel(items, &self.accel)
    }

    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        self.inner.embed_with_accel(inputs, &self.accel)
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        if let Some(d) = self.decoder.as_mut() {
            d.truncate_seq(seq, new_computed_len);
        }
        self.inner.truncate_seq(seq, new_computed_len);
    }

    fn release(&mut self, seq: SeqId) {
        if let Some(d) = self.decoder.as_mut() {
            d.free_seq(seq);
        }
        self.inner.release(seq);
    }
}

/// Host-RAM budget left once `vram_used` bytes of weights live in GPU memory. On unified-memory
/// adapters the GPU buffers come out of the same physical RAM, so they must be subtracted;
/// discrete GPUs have their own pool and keep the full host budget.
pub(crate) fn host_budget_after_gpu(budget: TieredBudget, unified_memory: bool, vram_used: u64) -> TieredBudget {
    if unified_memory {
        TieredBudget { ram_bytes: budget.ram_bytes.saturating_sub(vram_used), ..budget }
    } else {
        budget
    }
}

/// Cosine similarity and whether `reference`'s argmax is within `got`'s top-3.
fn logits_agree(reference: &[f32], got: &[f32]) -> (f32, bool) {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in reference.iter().zip(got) {
        dot += a as f64 * b as f64;
        na += a as f64 * a as f64;
        nb += b as f64 * b as f64;
    }
    let cos = if na > 0.0 && nb > 0.0 { (dot / (na.sqrt() * nb.sqrt())) as f32 } else { 0.0 };
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
    let r = argmax(reference);
    let mut idx: Vec<usize> = (0..got.len()).collect();
    idx.sort_by(|&x, &y| got[y].total_cmp(&got[x]));
    (cos, idx.iter().take(3).any(|&i| i == r) && got.iter().all(|v| v.is_finite()))
}

/// Load-time golden check of the live adapter against the verified CPU reference: a short prefill
/// (per-op GPU kernels incl. the batched matmuls) and one decode step (resident graph) on the real
/// weights. A mismatching driver/shader combination (the symptom on the user's Mac was gibberish
/// tokens) is disabled instead of silently producing garbage; the CPU tier takes over.
fn self_check(inner: &mut CpuGgufBackend, accel: &mut WgpuAccel, decoder: &mut Option<GpuDecoder>) {
    const SEQ_REF: SeqId = u64::MAX - 1;
    const SEQ_GPU: SeqId = u64::MAX - 2;
    let vocab = inner.config().vocab.max(8) as u32;
    let toks: Vec<u32> = vec![3 % vocab, 17 % vocab, 29 % vocab];
    let next: u32 = 41 % vocab;
    let item = |seq, tokens: Vec<u32>, start_pos| ForwardItem {
        seq,
        tokens,
        start_pos,
        block_table: vec![],
        need_logits: true,
        embed_overrides: vec![],
    };
    let t0 = std::time::Instant::now();
    let run = |inner: &mut CpuGgufBackend, it: ForwardItem, a: &dyn ComputeAccel| -> Option<Vec<f32>> {
        inner.forward_with_accel(&[it], a).ok().and_then(|mut v| v.pop())
    };
    let reference = run(inner, item(SEQ_REF, toks.clone(), 0), &CpuOnlyAccel);
    let gpu = run(inner, item(SEQ_GPU, toks.clone(), 0), &*accel);
    let (Some(reference), Some(gpu)) = (reference, gpu) else {
        tracing::warn!("GPU self-check could not run; disabling GPU kernels");
        accel.enabled = false;
        *decoder = None;
        inner.free_seq(SEQ_REF);
        inner.free_seq(SEQ_GPU);
        return;
    };
    let (cos, top_ok) = logits_agree(&reference, &gpu);
    tracing::info!(cosine = cos, top_ok, "GPU prefill self-check vs CPU reference");
    if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
        eprintln!("[tllm-wgpu] prefill self-check cosine={cos} top_ok={top_ok}");
    }
    if cos < 0.95 || !top_ok {
        tracing::warn!(
            cosine = cos,
            "GPU kernels disagree with the CPU reference on this adapter/driver; disabling GPU compute and using the CPU tier"
        );
        accel.enabled = false;
        *decoder = None;
    } else if let Some(dec) = decoder.as_mut() {
        let r = run(inner, item(SEQ_REF, vec![next], toks.len()), &CpuOnlyAccel);
        let g = dec.step(inner, accel, &item(SEQ_GPU, vec![next], toks.len())).ok();
        let ok = match (r, g) {
            (Some(r), Some(g)) => {
                let (cos, top_ok) = logits_agree(&r, &g);
                tracing::info!(cosine = cos, top_ok, "GPU resident-decode self-check vs CPU reference");
                if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                    eprintln!("[tllm-wgpu] decode self-check cosine={cos} top_ok={top_ok}");
                }
                cos >= 0.95 && top_ok
            }
            _ => false,
        };
        if !ok {
            tracing::warn!("GPU-resident decode disagrees with the CPU reference; using the per-op path");
            *decoder = None;
        }
    }
    if let Some(d) = decoder.as_mut() {
        d.free_seq(SEQ_GPU);
    }
    inner.free_seq(SEQ_REF);
    inner.free_seq(SEQ_GPU);
    tracing::info!(ms = t0.elapsed().as_millis() as u64, "GPU self-check finished");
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

    /// The resident single-command-buffer decode graph must reproduce the CPU reference on a gated,
    /// sandwich-normed, SWA + NoPE model, across prefill -> decode mirroring and `truncate_seq` rollback.
    #[test]
    fn resident_decode_matches_cpu_for_glimmer_prefill_decode_truncate() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let path = crate::cpu::tests::build_synthetic_glimmer_gguf(vec![true, true, true, false], 10_000.0, 1.0);
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.decoder.is_some(), "dense glimmer model must use the resident decode graph");

        let item = |tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq: 1,
            tokens,
            start_pos,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let close = |a: &[f32], b: &[f32], what: &str| {
            assert_eq!(a.len(), b.len());
            let scale = a.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() <= 2e-3 * scale, "{what}: cpu={x} gpu={y}");
            }
        };
        let c = cpu.forward(&[item(vec![1, 3, 5], 0)]).unwrap();
        let g = gpu.forward(&[item(vec![1, 3, 5], 0)]).unwrap();
        close(&c[0], &g[0], "prefill");
        for (pos, tok) in (3usize..).zip([2u32, 4, 6, 8, 10, 1]) {
            let c = cpu.forward(&[item(vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(vec![tok], pos)]).unwrap();
            close(&c[0], &g[0], &format!("decode pos {pos}"));
        }
        // Roll back (speculative-decoding style) and re-decode a different token at the same position.
        cpu.truncate_seq(1, 4);
        gpu.truncate_seq(1, 4);
        let c = cpu.forward(&[item(vec![7], 4)]).unwrap();
        let g = gpu.forward(&[item(vec![7], 4)]).unwrap();
        close(&c[0], &g[0], "decode after truncate");
        // A second prefill chunk after decoding must be mirrored onto the GPU lazily.
        let c = cpu.forward(&[item(vec![2, 9], 5)]).unwrap();
        let g = gpu.forward(&[item(vec![2, 9], 5)]).unwrap();
        close(&c[0], &g[0], "chunked prefill");
        let c = cpu.forward(&[item(vec![3], 7)]).unwrap();
        let g = gpu.forward(&[item(vec![3], 7)]).unwrap();
        close(&c[0], &g[0], "decode after chunked prefill");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// A weight split into row chunks (binding-limit overflow) must give the same result as one buffer.
    #[test]
    fn chunked_weight_matmul_matches_single_buffer() {
        let Ok((_info, device, queue)) = crate::device::open_device(None) else {
            return;
        };
        let pipelines = WgpuComputePipelines::compile(&device);
        let max_single_buf = device.limits().max_buffer_size;
        let accel = WgpuAccel {
            device,
            queue,
            pipelines,
            max_single_buf,
            enabled: true,
            weights: HashMap::new(),
            experts: HashMap::new(),
        };
        let (n_in, n_out, n_rows) = (8usize, 600usize, 3usize);
        let w: Vec<f32> = (0..n_in * n_out).map(|i| ((i as f32) * 0.37).sin()).collect();
        let x: Vec<f32> = (0..n_in * n_rows).map(|i| ((i as f32) * 0.11).cos()).collect();
        let bytes: &[u8] = bytemuck::cast_slice(&w);
        let row_bytes = n_in * 4;
        let single =
            GpuWeightBuffer::single(GgmlType::F32, upload_packed_weight(&accel.device, "single", bytes), n_out);
        let mut chunks = Vec::new();
        let mut start = 0;
        for rows in [CHUNK_ROW_ALIGN, CHUNK_ROW_ALIGN, n_out - 2 * CHUNK_ROW_ALIGN] {
            chunks.push(WeightChunk {
                buf: upload_packed_weight(
                    &accel.device,
                    "chunk",
                    &bytes[start * row_bytes..(start + rows) * row_bytes],
                ),
                rows,
            });
            start += rows;
        }
        let chunked = GpuWeightBuffer { ty: GgmlType::F32, chunks };
        let a = single.matmul(&accel, &x, n_in, n_out, n_rows).unwrap();
        let b = chunked.matmul(&accel, &x, n_in, n_out, n_rows).unwrap();
        for (p, q) in a.iter().zip(&b) {
            assert!((p - q).abs() < 1e-5, "{p} vs {q}");
        }
        for r in 0..n_rows {
            for o in [0usize, 255, 256, 511, 512, 599] {
                let cpu: f32 = (0..n_in).map(|k| w[o * n_in + k] * x[r * n_in + k]).sum();
                assert!((b[r * n_out + o] - cpu).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn unified_memory_host_budget_excludes_gpu_resident_weights() {
        const GIB: u64 = 1 << 30;
        // 16 GiB Mac: caller budgets 12 GiB "VRAM" + 14 GiB available RAM (1.75x oversubscription).
        let b = TieredBudget { vram_bytes: 12 * GIB, ram_bytes: 14 * GIB, allow_mmap_stream: true };
        let r = host_budget_after_gpu(b, true, 10 * GIB);
        assert_eq!(r.ram_bytes, 4 * GIB);
        assert_eq!(r.vram_bytes, 12 * GIB);
        assert_eq!(host_budget_after_gpu(b, true, 20 * GIB).ram_bytes, 0);
        assert_eq!(host_budget_after_gpu(b, false, 10 * GIB).ram_bytes, 14 * GIB);
    }
}
