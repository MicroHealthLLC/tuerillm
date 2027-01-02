//! Tiered pure-Rust `WgpuBackend` executing hot weights & compute kernels on Metal / Vulkan / DX12
//! while seamlessly overflowing cold layers and MoE experts to host RAM and zero-copy GGUF mmap.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use tllm_core::device_sample::{plan, DeviceSampling};
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits, StepOutput};
use tllm_core::kv::SeqId;
use tllm_gguf::GgmlType;
use wgpu::util::DeviceExt;

use crate::cpu::{
    expert_scales, plan_tiered_placement, ComputeAccel, CpuGgufBackend, CpuOnlyAccel, DesktopModelConfig,
    ExpertCacheStats, Tier, TieredBudget, TieredPlan,
};
use crate::device::{open_device, WgpuAdapterInfo};
use crate::file_views::FileViews;
use crate::gpu_decode::GpuDecoder;
use crate::gpu_decode::NemoGpuDecoder;
use crate::gpu_dsv4::DsGpuDecoder;
use crate::gpu_gemma4::Gemma4GpuDecoder;
use crate::gpu_glm5::Glm5GpuDecoder;
use crate::gpu_hy4::Hy4GpuDecoder;
use crate::gpu_inkling::InklingGpuDecoder;
use crate::gpu_ling::LingGpuDecoder;
use crate::gpu_minimax_m3::MiniMaxM3GpuDecoder;
use crate::gpu_qwen4::Qwen4GpuDecoder;
use crate::gpu_sample::SampleReq;
use crate::metal_mem::{upload_weight, Backing};
use crate::moe_shaders::{has_wgsl_mul_mat_id, pack_grouped_moe_jobs, MulMatIdParams};
use crate::shaders::{has_wgsl_matvec_for, tiled_workgroups, ElemParams, SituParams, WgpuComputePipelines};
use crate::wview::WeightView;

/// High bit marking the 1-loop draft sequence of a Dory2.0 sequence (see `WgpuBackend::set_loop_draft`).
const LOOP_DRAFT_SEQ: SeqId = 1 << 62;

pub(crate) struct GpuWeightBuffer {
    pub(crate) ty: GgmlType,
    /// Row-chunks of the weight (one entry unless the tensor exceeds the device's storage-binding
    /// limit, e.g. a 750 MB LM head on a 128 MiB-binding adapter). Chunk row counts are multiples
    /// of [`CHUNK_ROW_ALIGN`] so each chunk's output slice is a legal storage-buffer binding offset.
    pub(crate) chunks: Vec<WeightChunk>,
    /// Per-tensor F32 output multiplier (NVFP4 `<name>.scale`); `1.0` otherwise. The resident graph applies it
    /// after the matvec; the per-op path applies it in `HostWeight::matmul`, so [`Self::matmul`] is unscaled.
    pub(crate) scale: f32,
}

pub(crate) struct WeightChunk {
    pub(crate) buf: WeightView,
    pub(crate) rows: usize,
}

/// Contiguous GPU storage bank for `0..n_vram_experts` of one 3D MoE tensor (`*_exps.weight`).
/// Enables single-dispatch `MUL_MAT_ID` across all active experts instead of one GPU call per expert.
pub(crate) struct GpuExpertBank {
    pub(crate) ty: GgmlType,
    pub(crate) n_in: usize,
    pub(crate) n_out: usize,
    pub(crate) n_vram_experts: usize,
    /// Padded byte stride between consecutive experts (always a multiple of 4).
    pub(crate) exp_stride_bytes: usize,
    /// Number of experts per buffer chunk (`== n_vram_experts` when the bank fits in one buffer).
    pub(crate) experts_per_chunk: usize,
    pub(crate) chunks: Vec<WeightView>,
    /// Per-expert F32 output multipliers (`<name>.scale` tensor) of an `NVFP4` bank, indexed by expert id
    /// (all experts, not only the resident ones; empty for other types). Stored in each expert's 4-byte
    /// tail, where the grouped kernel reads them.
    pub(crate) scales: Vec<f32>,
}

impl GpuExpertBank {
    /// Bytes of expert `e` as stored in a bank slot: its rows from `src`, zero padding to the stride
    /// and, for `NVFP4`, the expert's scale in the tail. Borrows `src` when no repacking is needed.
    pub(crate) fn pack_expert<'a>(&self, e: usize, src: &'a [u8]) -> std::borrow::Cow<'a, [u8]> {
        if src.len() == self.exp_stride_bytes {
            return std::borrow::Cow::Borrowed(src);
        }
        let mut v = vec![0u8; self.exp_stride_bytes];
        v[..src.len()].copy_from_slice(src);
        if self.ty == GgmlType::NVFP4 {
            let sc = self.scales.get(e).copied().unwrap_or(1.0);
            v[src.len()..src.len() + 4].copy_from_slice(&sc.to_le_bytes());
        }
        std::borrow::Cow::Owned(v)
    }
}

/// Row granularity of weight chunks (4 B * 256 rows = 1 KiB output alignment).
pub(crate) const CHUNK_ROW_ALIGN: usize = 256;

impl GpuWeightBuffer {
    pub(crate) fn single(ty: GgmlType, buf: impl Into<WeightView>, rows: usize) -> Self {
        Self { ty, chunks: vec![WeightChunk { buf: buf.into(), rows }], scale: 1.0 }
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
    /// Contiguous GPU expert banks for `MUL_MAT_ID` single-dispatch MoE (keyed by tensor name).
    pub(crate) expert_banks: HashMap<String, GpuExpertBank>,
    /// Fallback per-expert buffers for quant formats without a `MUL_MAT_ID` kernel.
    experts_fallback: HashMap<(String, usize), GpuWeightBuffer>,
    /// Dense weights the GPU graph multiplies through the staging ring (bound to ring buffers
    /// whose contents depend on the layer being run; never valid outside the graph).
    pub(crate) streamed: HashMap<String, GpuWeightBuffer>,
    pub(crate) stream: Option<crate::stream::StreamRing>,
    /// The GGUF as a few GPU buffers (see [`crate::file_views`]); weights above are offset views into these.
    pub(crate) file_views: Option<FileViews>,
    /// Host-RAM mirrors of split expert banks (name -> buffer, stride), registered by the host tier. Demand and
    /// early copies of the per-layer path read them with GPU DMA instead of `write_buffer` from the mmap.
    pub(crate) host_src: std::sync::RwLock<HashMap<String, (wgpu::Buffer, usize)>>,
    /// Slot copies recorded by `load_expert_slot`, submitted together by `flush_slot_copies`.
    pub(crate) pending_copies: std::sync::Mutex<Vec<crate::expert_arena::SlotCopy>>,
}

impl WgpuAccel {
    /// A dense weight the resident graph can bind: resident in VRAM or bound to the staging ring.
    pub(crate) fn gpu_weight(&self, name: &str) -> Option<&GpuWeightBuffer> {
        self.weights.get(name).or_else(|| self.streamed.get(name))
    }

    fn matmul_fits_device(&self, n_in: usize, n_out: usize, n_rows: usize) -> bool {
        let x_bytes = (n_rows as u64).saturating_mul(n_in as u64).saturating_mul(4);
        let out_bytes = (n_rows as u64).saturating_mul(n_out as u64).saturating_mul(4);
        x_bytes <= self.max_single_buf && out_bytes <= self.max_single_buf
    }

    /// Upload a `GpuExpertBank` covering experts `0..vram_exps` in contiguous 4-byte-aligned chunks.
    #[allow(clippy::too_many_arguments)]
    fn upload_expert_bank(
        device: &wgpu::Device,
        name: &str,
        ty: GgmlType,
        n_in: usize,
        n_out: usize,
        vram_exps: usize,
        full: &[u8],
        scales: Option<Vec<f32>>,
        max_single_buf: u64,
        rewritable: bool,
        fv: Option<(&FileViews, &tllm_gguf::TensorInfo)>,
    ) -> GpuExpertBank {
        // Banks the VRAM arena rewrites at run time must never alias the read-only GGUF mmap.
        let direct = if rewritable { Backing::Owned } else { Backing::Mmap };
        let exp_bytes = ty.bytes_for(n_in as u64) * n_out;
        let exp_stride_bytes = crate::moe_shaders::moe_expert_stride(ty, exp_bytes);
        let scales = if ty == GgmlType::NVFP4 { scales.unwrap_or_default() } else { Vec::new() };
        let experts_per_chunk = (max_single_buf as usize / exp_stride_bytes.max(1)).max(1).min(vram_exps);
        let mut bank = GpuExpertBank {
            ty,
            n_in,
            n_out,
            n_vram_experts: vram_exps,
            exp_stride_bytes,
            experts_per_chunk,
            chunks: Vec::new(),
            scales,
        };
        let mut chunks = Vec::new();
        let mut e0 = 0usize;
        while e0 < vram_exps {
            let count = (vram_exps - e0).min(experts_per_chunk);
            // File-view path (llama.cpp style): the bank is an offset range of the mapped GGUF, no copy.
            if let Some(v) = fv
                .filter(|_| exp_stride_bytes == exp_bytes && !rewritable)
                .and_then(|(f, t)| f.view(t, e0 * exp_bytes, count * exp_bytes))
            {
                chunks.push(v);
            } else if exp_stride_bytes == exp_bytes {
                let s = e0 * exp_bytes;
                let e = (e0 + count) * exp_bytes;
                chunks.push(upload_weight(device, &format!("{name}#c{}", chunks.len()), &full[s..e], direct).into());
            } else {
                let mut buf_bytes = vec![0u8; count * exp_stride_bytes];
                for i in 0..count {
                    let src = (e0 + i) * exp_bytes;
                    let dst = i * exp_stride_bytes;
                    let packed = bank.pack_expert(e0 + i, &full[src..src + exp_bytes]);
                    buf_bytes[dst..dst + exp_stride_bytes].copy_from_slice(&packed);
                }
                chunks.push(
                    upload_weight(device, &format!("{name}#c{}", chunks.len()), &buf_bytes, Backing::Owned).into(),
                );
            }
            e0 += count;
        }
        bank.chunks = chunks;
        bank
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
        if !self.enabled || !self.matmul_fits_device(n_in, n_out, n_rows) {
            return Ok(None);
        }
        if let Some(gw) = self.experts_fallback.get(&(name.to_string(), expert_idx)) {
            return Ok(Some(gw.matmul(self, x, n_in, n_out, n_rows)?));
        }
        let Some(bank) = self.expert_banks.get(name) else {
            return Ok(None);
        };
        if expert_idx >= bank.n_vram_experts {
            return Ok(None);
        }
        let Some(pipe) = self.pipelines.moe.mul_mat_id_pipeline_for(bank.ty, n_in) else {
            return Ok(None);
        };
        let chunk_idx = expert_idx / bank.experts_per_chunk;
        let local_exp = expert_idx % bank.experts_per_chunk;
        let assigns: Vec<(usize, usize, usize)> = (0..n_rows).map(|r| (local_exp, r, r)).collect();
        let (jobs, n_groups) = pack_grouped_moe_jobs(&assigns);
        let (gx, gy) =
            self.pipelines.moe.mul_mat_id_groups_for(bank.ty, n_out, n_in, self.pipelines.max_workgroups_per_dim);
        let prm = MulMatIdParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_groups: n_groups as u32,
            out_tile_x: gx,
            exp_stride_bytes: bank.exp_stride_bytes as u32,
            w_off: bank.chunks[chunk_idx].w_off(),
            _p2: 0,
            _p3: 0,
        };
        let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("exp_mm_prm"),
            contents: bytemuck::bytes_of(&prm),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let x_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("exp_mm_x"),
            contents: bytemuck::cast_slice(x),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let j_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("exp_mm_jobs"),
            contents: bytemuck::cast_slice(&jobs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_floats = n_rows * n_out;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exp_mm_out"),
            size: ((out_floats * 4) as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("exp_mm_bg"),
            layout: &self.pipelines.layout_ro3_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bank.chunks[chunk_idx].binding() },
                wgpu::BindGroupEntry { binding: 3, resource: j_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("exp_mm") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, n_groups as u32);
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exp_mm_stg"),
            size: ((out_floats * 4) as u64).max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, (out_floats * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().context("wgpu map closed")?.context("exp_mm map failed")?;
        let out: Vec<f32> = bytemuck::cast_slice(&staging.slice(..).get_mapped_range()).to_vec();
        staging.unmap();
        Ok(Some(out))
    }

    fn has_gpu_expert(&self, name: &str, expert_idx: usize) -> bool {
        if !self.enabled {
            return false;
        }
        self.expert_banks.get(name).is_some_and(|b| expert_idx < b.n_vram_experts)
    }

    fn try_matmul_multi(
        &self,
        jobs: &[(&str, usize, usize, usize)],
        xs: &[&[f32]],
        n_rows: usize,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        let mut res: Vec<Option<Vec<f32>>> = vec![None; jobs.len()];
        if !self.enabled || jobs.is_empty() || n_rows == 0 {
            return Ok(res);
        }
        // Only single-chunk resident weights whose shapes fit one dispatch are batched.
        let eligible: Vec<usize> = (0..jobs.len())
            .filter(|&i| {
                let (name, _, n_in, n_out) = jobs[i];
                self.weights.get(name).is_some_and(|w| w.chunks.len() == 1)
                    && self.matmul_fits_device(n_in, n_out, n_rows)
            })
            .collect();
        if eligible.len() < 2 {
            return Ok(res);
        }
        let x_bufs: Vec<Option<wgpu::Buffer>> = xs
            .iter()
            .enumerate()
            .map(|(xi, x)| {
                eligible.iter().any(|&i| jobs[i].1 == xi).then(|| {
                    self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("mm_multi_x"),
                        contents: bytemuck::cast_slice(x),
                        usage: wgpu::BufferUsages::STORAGE,
                    })
                })
            })
            .collect();
        let mut outs: Vec<(usize, wgpu::Buffer, u64)> = Vec::new();
        let mut keep = Vec::new();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mm_multi") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            for &i in &eligible {
                let (name, xi, n_in, n_out) = jobs[i];
                let w = &self.weights[name];
                let bytes = (n_rows * n_out * 4) as u64;
                let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mm_multi_out"),
                    size: bytes.max(4),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let Some(x_buf) = x_bufs[xi].as_ref() else { continue };
                if self.pipelines.encode_matmul(
                    &self.device,
                    &mut pass,
                    &mut keep,
                    w.ty,
                    &w.chunks[0].buf,
                    x_buf,
                    &out_buf,
                    n_in,
                    n_out,
                    n_rows,
                ) {
                    outs.push((i, out_buf, bytes));
                }
            }
        }
        if outs.is_empty() {
            return Ok(res);
        }
        // One staging buffer, one copy per output (offsets 4-byte aligned), one map.
        let total: u64 = outs.iter().map(|o| o.2).sum();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mm_multi_stg"),
            size: total.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut off = 0u64;
        for (_, b, bytes) in &outs {
            enc.copy_buffer_to_buffer(b, 0, &staging, off, *bytes);
            off += bytes;
        }
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().context("wgpu map closed")?.context("mm_multi map failed")?;
        {
            let mapped = staging.slice(..).get_mapped_range();
            let all: &[f32] = bytemuck::cast_slice(&mapped);
            let mut f_off = 0usize;
            for (i, _, bytes) in &outs {
                let n = (*bytes / 4) as usize;
                res[*i] = Some(all[f_off..f_off + n].to_vec());
                f_off += n;
            }
        }
        staging.unmap();
        Ok(res)
    }

    fn try_moe_situ_batch(
        &self,
        gate_up_name: &str,
        down_name: &str,
        inp: &[f32],
        hidden: usize,
        n_ff: usize,
        beta: f32,
        linear_beta: f32,
        assignments: &[(usize, usize, f32)],
        out: &mut [f32],
    ) -> Result<bool> {
        if !self.enabled || assignments.is_empty() {
            return Ok(false);
        }
        let (Some(gub), Some(db)) = (self.expert_banks.get(gate_up_name), self.expert_banks.get(down_name)) else {
            return Ok(false);
        };
        if gub.n_out != 2 * n_ff || db.n_in != n_ff || db.n_out != hidden {
            return Ok(false);
        }
        if assignments.iter().any(|&(_, e, _)| e >= gub.n_vram_experts || e >= db.n_vram_experts) {
            return Ok(false);
        }
        let (Some(gup), Some(dp)) = (
            self.pipelines.moe.mul_mat_id_pipeline_for(gub.ty, gub.n_in),
            self.pipelines.moe.mul_mat_id_pipeline_for(db.ty, db.n_in),
        ) else {
            return Ok(false);
        };
        let n_slots = assignments.len();
        let max_buf = self.max_single_buf;
        if (inp.len() * 4) as u64 > max_buf
            || (n_slots * 2 * n_ff * 4) as u64 > max_buf
            || (n_slots * hidden * 4) as u64 > max_buf
        {
            return Ok(false);
        }
        let x_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("situ_x"),
            contents: bytemuck::cast_slice(inp),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mk = |label, floats: usize, copy_src: bool| {
            let mut usage = wgpu::BufferUsages::STORAGE;
            if copy_src {
                usage |= wgpu::BufferUsages::COPY_SRC;
            }
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((floats.div_ceil(4) * 4) * 4).max(16) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let gu_buf = mk("situ_gu", n_slots * 2 * n_ff, false);
        let mid_buf = mk("situ_mid", n_slots * n_ff, false);
        let dn_buf = mk("situ_dn", n_slots * hidden, true);
        let max_wg = self.pipelines.max_workgroups_per_dim;

        // Grouped `MUL_MAT_ID` dispatches per bank chunk (same packing as `try_moe_ffn_batch`).
        let dispatches = |bank: &GpuExpertBank, down: bool, in_b: &wgpu::Buffer, out_b: &wgpu::Buffer| {
            let mut per_chunk: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); bank.chunks.len()];
            for (slot, &(tok_r, exp_id, _)) in assignments.iter().enumerate() {
                per_chunk[exp_id / bank.experts_per_chunk].push((
                    exp_id % bank.experts_per_chunk,
                    if down { slot } else { tok_r },
                    slot,
                ));
            }
            let (gx, gy) = self.pipelines.moe.mul_mat_id_groups_for(bank.ty, bank.n_out, bank.n_in, max_wg);
            let mut v = Vec::new();
            for (ci, items) in per_chunk.into_iter().enumerate() {
                if items.is_empty() {
                    continue;
                }
                let (jobs, n_groups) = pack_grouped_moe_jobs(&items);
                let prm = MulMatIdParams {
                    n_in: bank.n_in as u32,
                    n_out: bank.n_out as u32,
                    n_groups: n_groups as u32,
                    out_tile_x: gx,
                    exp_stride_bytes: bank.exp_stride_bytes as u32,
                    w_off: bank.chunks[ci].w_off(),
                    _p2: 0,
                    _p3: 0,
                };
                let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("situ_prm"),
                    contents: bytemuck::bytes_of(&prm),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let j_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("situ_jobs"),
                    contents: bytemuck::cast_slice(&jobs),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipelines.layout_ro3_rw,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: in_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: bank.chunks[ci].binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: j_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: out_b.as_entire_binding() },
                    ],
                });
                v.push((bg, gx, gy, n_groups as u32));
            }
            v
        };
        let gu_d = dispatches(gub, false, &x_buf, &gu_buf);
        let dn_d = dispatches(db, true, &mid_buf, &dn_buf);

        let act_len = n_slots * n_ff;
        let (agx, agy) = tiled_workgroups((act_len as u32).div_ceil(256), max_wg);
        let prm = SituParams {
            len: act_len as u32,
            wg_x: agx,
            n_ff: n_ff as u32,
            _p1: 0,
            beta,
            lb: linear_beta,
            _p2: 0.0,
            _p3: 0.0,
        };
        let act_p = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("situ_act_prm"),
            contents: bytemuck::bytes_of(&prm),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let act_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("situ_act_bg"),
            layout: &self.pipelines.layout_ro_ro_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: act_p.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: gu_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: gu_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: mid_buf.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("situ_moe") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(gup);
            for (bg, gx, gy, gz) in &gu_d {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, *gz);
            }
            pass.set_pipeline(&self.pipelines.situ_glu);
            pass.set_bind_group(0, &act_bg, &[]);
            pass.dispatch_workgroups(agx, agy, 1);
            pass.set_pipeline(dp);
            for (bg, gx, gy, gz) in &dn_d {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, *gz);
            }
        }
        let fd = n_slots * hidden;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("situ_stg"),
            size: ((fd * 4) as u64).max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&dn_buf, 0, &staging, 0, (fd * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().context("wgpu map closed")?.context("situ_moe map failed")?;
        {
            let mapped = staging.slice(..).get_mapped_range();
            let host: &[f32] = bytemuck::cast_slice(&mapped);
            for (slot, &(tok_r, _, w)) in assignments.iter().enumerate() {
                let dst = &mut out[tok_r * hidden..(tok_r + 1) * hidden];
                for (o, &v) in dst.iter_mut().zip(&host[slot * hidden..(slot + 1) * hidden]) {
                    *o += w * v;
                }
            }
        }
        staging.unmap();
        Ok(true)
    }

    fn try_moe_ffn_batch(
        &self,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        inp: &[f32],
        hidden: usize,
        inter: usize,
        use_gelu: bool,
        assignments: &[(usize, usize, f32)],
        out: &mut [f32],
    ) -> Result<bool> {
        if !self.enabled || assignments.is_empty() {
            return Ok(false);
        }
        let (Some(gb), Some(ub), Some(db)) =
            (self.expert_banks.get(gate_name), self.expert_banks.get(up_name), self.expert_banks.get(down_name))
        else {
            return Ok(false);
        };
        let (Some(gp), Some(up_p), Some(dp)) = (
            self.pipelines.moe.mul_mat_id_pipeline_for(gb.ty, gb.n_in),
            self.pipelines.moe.mul_mat_id_pipeline_for(ub.ty, ub.n_in),
            self.pipelines.moe.mul_mat_id_pipeline_for(db.ty, db.n_in),
        ) else {
            return Ok(false);
        };
        let n_slots = assignments.len();
        let max_buf = self.max_single_buf;
        if (inp.len() * 4) as u64 > max_buf
            || (n_slots * inter * 4) as u64 > max_buf
            || (n_slots * hidden * 4) as u64 > max_buf
        {
            return Ok(false);
        }

        // Upload shared input `x` once; allocate intermediate gate/up/mid/down buffers once.
        let x_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("moe_x"),
            contents: bytemuck::cast_slice(inp),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mk_sto = |label, floats: usize, copy_src: bool| {
            let mut usage = wgpu::BufferUsages::STORAGE;
            if copy_src {
                usage |= wgpu::BufferUsages::COPY_SRC;
            }
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((floats.div_ceil(4) * 4) * 4).max(16) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let fg_buf = mk_sto("moe_fg", n_slots * inter, false);
        let fu_buf = mk_sto("moe_fu", n_slots * inter, false);
        let fm_buf = mk_sto("moe_fm", n_slots * inter, false);
        let fd_buf = mk_sto("moe_fd", n_slots * hidden, true);

        let max_wg = self.pipelines.max_workgroups_per_dim;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("moe_batch") });

        // Helper to prepare grouped job buffers per chunk for one expert bank.
        let build_chunk_dispatches =
            |bank: &GpuExpertBank, mode_down: bool| -> Vec<(usize, wgpu::Buffer, wgpu::Buffer, u32, u32, u32)> {
                let mut per_chunk: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); bank.chunks.len()];
                for (slot, &(tok_r, exp_id, _)) in assignments.iter().enumerate() {
                    let ci = exp_id / bank.experts_per_chunk;
                    let le = exp_id % bank.experts_per_chunk;
                    let xr = if mode_down { slot } else { tok_r };
                    per_chunk[ci].push((le, xr, slot));
                }
                let (gx, gy) = self.pipelines.moe.mul_mat_id_groups_for(bank.ty, bank.n_out, bank.n_in, max_wg);
                let mut out_d = Vec::new();
                for (ci, items) in per_chunk.into_iter().enumerate() {
                    if items.is_empty() {
                        continue;
                    }
                    let (jobs, n_groups) = pack_grouped_moe_jobs(&items);
                    let prm = MulMatIdParams {
                        n_in: bank.n_in as u32,
                        n_out: bank.n_out as u32,
                        n_groups: n_groups as u32,
                        out_tile_x: gx,
                        exp_stride_bytes: bank.exp_stride_bytes as u32,
                        w_off: bank.chunks[ci].w_off(),
                        _p2: 0,
                        _p3: 0,
                    };
                    let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("moe_prm"),
                        contents: bytemuck::bytes_of(&prm),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let j_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("moe_jobs"),
                        contents: bytemuck::cast_slice(&jobs),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                    out_d.push((ci, p_buf, j_buf, gx, gy, n_groups as u32));
                }
                out_d
            };

        let gate_dispatches = build_chunk_dispatches(gb, false);
        let up_dispatches = build_chunk_dispatches(ub, false);
        let down_dispatches = build_chunk_dispatches(db, true);

        let act_len = n_slots * inter;
        let (agx, agy) = tiled_workgroups((act_len as u32).div_ceil(256), max_wg);
        let act_prm = ElemParams { len: act_len as u32, wg_x: agx, _p1: 0, _p2: 0 };
        let act_pbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("moe_act_prm"),
            contents: bytemuck::bytes_of(&act_prm),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let act_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("moe_act_bg"),
            layout: &self.pipelines.layout_ro_ro_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: act_pbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: fg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: fu_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: fm_buf.as_entire_binding() },
            ],
        });

        let make_mm_bgs = |bank: &GpuExpertBank,
                           disps: &[(usize, wgpu::Buffer, wgpu::Buffer, u32, u32, u32)],
                           in_b: &wgpu::Buffer,
                           out_b: &wgpu::Buffer| {
            disps
                .iter()
                .map(|(ci, p_buf, j_buf, gx, gy, gz)| {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.pipelines.layout_ro3_rw,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: in_b.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: bank.chunks[*ci].binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: j_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: out_b.as_entire_binding() },
                        ],
                    });
                    (bg, *gx, *gy, *gz)
                })
                .collect::<Vec<_>>()
        };

        let gate_bgs = make_mm_bgs(gb, &gate_dispatches, &x_buf, &fg_buf);
        let up_bgs = make_mm_bgs(ub, &up_dispatches, &x_buf, &fu_buf);
        let down_bgs = make_mm_bgs(db, &down_dispatches, &fm_buf, &fd_buf);

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(gp);
            for (bg, gx, gy, gz) in &gate_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, *gz);
            }
            pass.set_pipeline(up_p);
            for (bg, gx, gy, gz) in &up_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, *gz);
            }
            pass.set_pipeline(if use_gelu { &self.pipelines.gelu_mul } else { &self.pipelines.silu_mul });
            pass.set_bind_group(0, &act_bg, &[]);
            pass.dispatch_workgroups(agx, agy, 1);
            pass.set_pipeline(dp);
            for (bg, gx, gy, gz) in &down_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, *gz);
            }
        }

        let fd_floats = n_slots * hidden;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("moe_fd_stg"),
            size: ((fd_floats * 4) as u64).max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&fd_buf, 0, &staging, 0, (fd_floats * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().context("wgpu map closed")?.context("moe_batch map failed")?;
        {
            let mapped = staging.slice(..).get_mapped_range();
            let fd_host: &[f32] = bytemuck::cast_slice(&mapped);
            for (slot, &(tok_r, _, weight)) in assignments.iter().enumerate() {
                let dst = &mut out[tok_r * hidden..(tok_r + 1) * hidden];
                let src = &fd_host[slot * hidden..(slot + 1) * hidden];
                for (o, &dv) in dst.iter_mut().zip(src) {
                    *o += weight * dv;
                }
            }
        }
        staging.unmap();
        Ok(true)
    }

    fn try_rms_norm(&self, x: &[f32], w: &[f32], n_rows: usize, dim: usize, eps: f32) -> Result<Option<Vec<f32>>> {
        // Avoid synchronous queue/readback roundtrip stalls on small decode/per-op vectors;
        // `GpuDecoder` executes all norms fused on GPU without stalls.
        if !self.enabled || n_rows * dim < 65_536 {
            return Ok(None);
        }
        Ok(Some(self.pipelines.rms_norm(&self.device, &self.queue, x, w, n_rows, dim, eps)?))
    }

    fn try_gated_act_mul(&self, gate: &[f32], up: &[f32], use_gelu: bool) -> Result<Option<Vec<f32>>> {
        if !self.enabled || gate.len() < 65_536 {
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
        if !self.enabled || data.len() < 65_536 {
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

    fn try_causal_attention(
        &self,
        q: &[f32],
        k_hist: &[f32],
        v_hist: &[f32],
        n_tokens: usize,
        start_pos: usize,
        n_qh: usize,
        n_kvh: usize,
        hd: usize,
        window: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<Option<Vec<f32>>> {
        if !self.enabled || n_tokens < 4 || hd > 256 || n_qh > self.pipelines.max_workgroups_per_dim as usize {
            return Ok(None);
        }
        let kv_bytes =
            ((start_pos + n_tokens) as u64).saturating_mul(n_kvh as u64).saturating_mul(hd as u64).saturating_mul(4);
        let q_bytes = (q.len() as u64).saturating_mul(4);
        if kv_bytes > self.max_single_buf || q_bytes > self.max_single_buf {
            return Ok(None);
        }
        Ok(Some(self.pipelines.causal_attention(
            &self.device,
            &self.queue,
            q,
            k_hist,
            v_hist,
            n_tokens,
            start_pos,
            n_qh,
            n_kvh,
            hd,
            window,
            scale,
            softcap,
        )?))
    }
}

/// Cross-platform pure-Rust `wgpu` backend (Metal, Vulkan, DX12) with Strata/LocalMaxxer tiered memory.
pub struct WgpuBackend {
    adapter: WgpuAdapterInfo,
    pub(crate) accel: WgpuAccel,
    pub(crate) inner: CpuGgufBackend,
    /// GPU-resident single-command-buffer forward graph (dense and MoE attention models fully in VRAM).
    pub(crate) decoder: Option<GpuDecoder>,
    /// GPU-resident single-command-buffer forward graph for Inkling-2 / Inkling-2-Mini.
    pub(crate) ink_decoder: Option<InklingGpuDecoder>,
    /// GPU-resident single-command-buffer forward graph for Qwen4-35B-A3B (`qwen4exp`).
    pub(crate) q4_decoder: Option<Qwen4GpuDecoder>,
    /// GPU graph for DeepSeek-V4.1-Flash (`deepseek41`), with expert streaming for split MoE layers.
    pub(crate) ds_decoder: Option<DsGpuDecoder>,
    /// GPU-resident single-command-buffer forward graph for NemoChonk (`nemochonk`).
    pub(crate) nemo_decoder: Option<NemoGpuDecoder>,
    /// GPU-resident single-command-buffer forward graph for Ling-3.2-Air (`bailingmoe3`).
    pub(crate) ling_decoder: Option<LingGpuDecoder>,
    /// GPU-resident single-command-buffer forward graph for MiniMax-M3.1-Flash (`minimax-m3`).
    pub(crate) mm_decoder: Option<MiniMaxM3GpuDecoder>,
    /// GPU-resident single-command-buffer forward graph for GLM-5.3-Flash (`glm5-next`).
    pub(crate) glm5_decoder: Option<Glm5GpuDecoder>,
    /// GPU-resident single-command-buffer forward graph for Tencent Hy4.1-Flash (`hy_v4_flash`).
    pub(crate) hy4_decoder: Option<Hy4GpuDecoder>,
    /// GPU-resident single-command-buffer forward graph for Gemma 4 (`gemma4`).
    pub(crate) g4_decoder: Option<Gemma4GpuDecoder>,
    /// Native Metal `ConcurrentEncoder` forward graph for Nemotron-H / Cascade-3 on macOS.
    #[cfg(target_os = "macos")]
    pub(crate) nemh_metal: Option<crate::gpu_nemh_metal::NemhMetal>,
    /// Optional desktop speculative drafter (DFlash-2 block diffusion or small draft GGUF).
    pub(crate) drafter: Option<crate::spec::DesktopDrafter>,
    /// Dory2.0 self-speculation (`loop_draft`): per sequence, how many tokens the 1-loop draft sequence has consumed.
    pub(crate) loop_draft: Option<HashMap<SeqId, usize>>,
    /// Engine report for `/v1/tuerillm/status` (model file name, bytes actually uploaded to the GPU,
    /// and why the GPU path was reduced, if it was).
    report_key: String,
    gpu_bytes: u64,
    gpu_note: String,
    /// UMA budget the residency planner used (0 off unified memory) and whether the planner streamed experts.
    uma_budget: u64,
    uma_streamed: bool,
    /// Forward calls since the report was last refreshed.
    report_age: u32,
}

/// The file ranges the weight upload loop of [`WgpuBackend::load`] will read (tensor index, start, length), started
/// on worker threads ([`tllm_gguf::Gguf::populate_ahead`]), and the counter the loop advances. The second tuple
/// element is the cumulative range bytes before each tensor. `None` when it would not help (file views map the file
/// directly, or the platform is not Linux).
type PopulatePlan = Option<(tllm_gguf::PopulateHandle, Vec<usize>)>;

fn populate_plan(
    gguf: &Arc<tllm_gguf::Gguf>,
    plan: &TieredPlan,
    cfg: &DesktopModelConfig,
    vram_budget: u64,
    owned_copies: bool,
) -> (PopulatePlan, Arc<std::sync::atomic::AtomicUsize>) {
    let consumed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    if !cfg!(target_os = "linux") || !owned_copies || std::env::var_os("TLLM_NO_POPULATE").is_some() {
        return (None, consumed);
    }
    let mut ranges = Vec::new();
    let mut prefix = Vec::with_capacity(gguf.tensors.len());
    let mut cum = 0usize;
    for (ti, t) in gguf.tensors.iter().enumerate() {
        prefix.push(cum);
        let len = if t.name.contains("_exps") && t.dims.len() >= 3 {
            let n_exp = t.dims[2] as usize;
            let mut vram_exps = plan.vram_experts_for(&t.name, layer_of_tensor(&t.name));
            if !crate::expert_arena::cpu_overlap() && vram_budget > 0 && vram_exps < n_exp {
                vram_exps = vram_exps.max(cfg.n_experts_used.clamp(1, n_exp));
            }
            t.n_bytes() / n_exp.max(1) * vram_exps.min(n_exp)
        } else if plan.tier_of(&t.name) == Tier::GpuVram && t.dims.len() >= 2 {
            t.n_bytes()
        } else {
            0
        };
        if len > 0 {
            ranges.push((ti, 0, len));
            cum += len;
        }
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(2, 12);
    let handle = gguf.populate_ahead(&ranges, threads, 6 << 30, consumed.clone());
    (Some((handle, prefix)), consumed)
}

/// Layer index of a `blk.N.*` tensor name (0 when it has none).
fn layer_of_tensor(name: &str) -> usize {
    name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0)
}

impl WgpuBackend {
    /// The compute path a decode step takes now.
    fn path_name(&self) -> String {
        let cold = |n: usize| {
            if n == 0 {
                String::new()
            } else if crate::expert_arena::cpu_overlap() {
                format!(" + CPU for experts not in VRAM ({n} layers)")
            } else {
                format!(" (experts of {n} layers copied into VRAM on demand)")
            }
        };
        // Weights are offset views of the mapped GGUF: no VRAM budget, no CPU turns (see `file_views`).
        let mapped = match &self.accel.file_views {
            _ if self.uma_streamed => " (unified memory: trunk resident, experts streamed)",
            Some(f) if f.no_copy => " (file-mapped, unified memory)",
            Some(_) if crate::uma_mem::is_uma(&self.adapter) => " (file views, unified memory)",
            Some(_) => " (file views)",
            None => "",
        };
        if let Some(d) = &self.ling_decoder {
            format!("GPU graph{mapped}{}", cold(d.split_layers()))
        } else if let Some(d) = &self.ds_decoder {
            format!("GPU graph{mapped}{}", cold(d.split_layers()))
        } else if self.nemh_metal_active() {
            format!("GPU graph (Metal concurrent){mapped}")
        } else if self.q4_decoder.is_some()
            || self.nemo_decoder.is_some()
            || self.g4_decoder.is_some()
            || self.mm_decoder.is_some()
            || self.glm5_decoder.is_some()
            || self.hy4_decoder.is_some()
        {
            format!("GPU graph{mapped}")
        } else if let Some(d) = &self.ink_decoder {
            format!("GPU graph{mapped}{}", cold(d.split_layers()))
        } else if let Some(d) = &self.decoder {
            let ring = self
                .accel
                .stream
                .as_ref()
                .map_or(String::new(), |r| format!(" ({} dense layers streamed through a GPU ring)", r.len()));
            format!("GPU graph{mapped}{}{ring}", cold(d.moe_split_stats().0))
        } else if self.accel.enabled {
            format!("GPU per-op{mapped} (one GPU submit per matmul; slower)")
        } else {
            "CPU only".to_owned()
        }
    }

    /// Prediction-driven residency counters: how often the GPU waited on an upload and what ran on
    /// the CPU (target 0). `null` when the model is not split (everything resident).
    fn residency_report(&self) -> serde_json::Value {
        let dec = self.ink_decoder.as_ref().map(|d| (d.expert_arena_stats(), d.split_layers(), d.arena_slots()));
        let dec = dec.or_else(|| {
            self.ling_decoder.as_ref().map(|d| (d.expert_arena_stats(), d.split_layers(), d.arena_slots()))
        });
        let dec = dec.or_else(|| {
            self.decoder.as_ref().map(|d| {
                let (split, min_hot) = d.moe_split_stats();
                (d.expert_arena_stats(), split, if split == 0 { 0 } else { min_hot })
            })
        });
        let dec = dec
            .or_else(|| self.ds_decoder.as_ref().map(|d| (d.expert_arena_stats(), d.split_layers(), d.arena_slots())));
        let dec = dec.or_else(|| {
            self.nemo_decoder.as_ref().map(|d| {
                let (split, min_hot) = d.moe_split_stats();
                (d.expert_arena_stats(), split, if split == 0 { 0 } else { min_hot })
            })
        });
        let (a, split, slots) = dec.unwrap_or_default();
        let ring_layers = self.accel.stream.as_ref().map_or(0, |r| r.len());
        let st = self.accel.stream.as_ref().map(|r| r.stats()).unwrap_or_default();
        let plan = if split == 0 && ring_layers == 0 {
            "all resident".to_owned()
        } else if split > 0 {
            let ring = if ring_layers > 0 { format!(" + {ring_layers} dense layers streamed") } else { String::new() };
            format!("experts streamed (arena {slots} slots, predicted){ring}")
        } else {
            format!("{ring_layers} dense layers streamed")
        };
        let served = a.hits + a.loads + a.tier_hits + a.tier_misses;
        serde_json::json!({
            "plan": plan,
            "streamed_experts": split > 0,
            "arena_slots": slots,
            "arena_layers": split,
            "uma_budget_bytes": self.uma_budget,
            "hit_rate": if served == 0 { serde_json::Value::Null } else { serde_json::json!((a.hits + a.tier_hits) as f64 / served as f64) },
            "early_margin": a.early_margin,
            "tier_hits": a.tier_hits,
            "tier_misses": a.tier_misses,
            "tier_promoted": a.tier_promoted,
            "pred_recall": a.pred_covered as f64 / a.pred_needed.max(1) as f64,
            "policy": if crate::expert_arena::cpu_overlap() { "cpu-overlap" } else { "gpu-only" },
            "tokens": a.tokens,
            "stalls": a.stalls + st.stalls,
            "stall_ms": (a.stall_ns + st.stall_ns) as f64 / 1e6,
            "phase_ms": crate::expert_arena::PHASE_NS.iter().map(|p| p.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6).collect::<Vec<_>>(),
            "expert_stalls": a.stalls,
            "waves": a.waves,
            "bytes_loaded": a.bytes_loaded,
            "demand_loads": a.loads,
            "pred_loads": a.pred_loads,
            "pred_load_hits": a.pred_load_hits,
            "cpu_experts": a.cpu,
            "cpu_layers": a.cpu_layers,
            "stream_layers": ring_layers,
            "stream_ring_bytes": self.accel.stream.as_ref().map_or(0, |r| r.bytes),
            "stream_uploads": st.uploads,
            "stream_stalls": st.stalls,
            "stream_bytes": st.bytes,
            "stream_lookahead": st.lookahead,
            "cpu_dense_layers": 0,
        })
    }

    /// MoE layers whose non-resident experts still compute on the CPU (0 on the file-view path).
    fn cpu_layers(&self) -> usize {
        if let Some(d) = &self.ink_decoder {
            d.split_layers()
        } else if let Some(d) = &self.decoder {
            d.moe_split_stats().0
        } else {
            0
        }
    }

    /// Rich diagnostics snapshot for TUI `/diag` and bug reports (adapter limits, features,
    /// per-quant kernel paths, always-on step timing, and optional per-kernel GPU timings).
    fn diagnostics_report(&self) -> serde_json::Value {
        use std::collections::BTreeMap;
        let dev = &self.accel.device;
        let feats = dev.features();
        let has_sg = feats.contains(wgpu::Features::SUBGROUP);
        let sg_active = self.accel.pipelines.sg.is_some();
        let cfg = self.inner.config();
        let gguf = &self.inner.gguf;
        let mut by_q: BTreeMap<(String, &'static str), (u64, u64)> = BTreeMap::new();
        for t in &gguf.tensors {
            if t.dims.len() < 2 {
                continue;
            }
            let n_in = t.dims[0] as usize;
            let is_exp = t.name.contains("_exps") && t.dims.len() >= 3;
            let on_gpu = self.accel.weights.contains_key(&t.name)
                || self.accel.expert_banks.contains_key(&t.name)
                || self
                    .accel
                    .file_views
                    .as_ref()
                    .is_some_and(|_| has_wgsl_matvec_for(t.ty, n_in) && (!is_exp || has_wgsl_mul_mat_id(t.ty)));
            let kernel = if !on_gpu {
                "cpu"
            } else if sg_active && has_wgsl_matvec_for(t.ty, n_in) {
                let dense_32 =
                    !matches!(t.ty, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32) || n_in.is_multiple_of(32);
                if dense_32 {
                    "subgroup"
                } else {
                    "tree"
                }
            } else {
                "tree"
            };
            let e = by_q.entry((format!("{:?}", t.ty), kernel)).or_default();
            e.0 += 1;
            e.1 += t.n_bytes() as u64;
        }
        let mut quants: Vec<serde_json::Value> = by_q
            .into_iter()
            .map(|((ty, k), (count, bytes))| {
                serde_json::json!({ "type": ty, "kernel": k, "tensors": count, "bytes": bytes })
            })
            .collect();
        quants.sort_by_key(|v| std::cmp::Reverse(v["bytes"].as_u64().unwrap_or(0)));
        serde_json::json!({
            "adapter": {
                "name": self.adapter.name,
                "backend": format!("{:?}", self.adapter.backend),
                "vendor": format!("{:?}", self.adapter.vendor),
                "device_type": format!("{:?}", self.adapter.device_type),
                "driver": self.adapter.driver,
                "driver_info": self.adapter.driver_info,
                "max_buffer_size": self.adapter.max_buffer_size,
                "max_storage_binding_size": self.adapter.max_storage_buffer_binding_size,
                "estimated_vram_bytes": self.adapter.estimated_vram_bytes,
                "estimated_bandwidth_gbs": self.adapter.estimated_bandwidth_gbs,
                "unified_memory": self.adapter.unified_memory,
            },
            "features": {
                "subgroups_supported": has_sg,
                "subgroups_active": sg_active,
                "timestamp_query": feats.contains(wgpu::Features::TIMESTAMP_QUERY),
            },
            "model": {
                "arch": cfg.arch_raw,
                "n_layers": cfg.n_layers,
                "hidden": cfg.hidden,
                "n_experts": cfg.n_experts,
                "top_k": cfg.n_experts_used,
                "n_loops": cfg.dory.as_ref().map_or(1, |d| d.n_loops),
                "ctx_len": cfg.max_context,
                "vocab": cfg.vocab,
            },
            "tuning": {
                "prefill_chunk": crate::gpu_decode::prefill_chunk(),
                "loop_draft": self.loop_draft.is_some(),
                "drafter": self.drafter.as_ref().map_or("none", |d| d.kind_name()),
                "cpu_overlap": crate::expert_arena::cpu_overlap(),
            },
            "quants": quants,
            "profile": crate::profile::step_stats_json(),
            "kernels": crate::profile::kernels_json(),
        })
    }

    /// Publish what this backend runs on to the process-wide engine report.
    fn publish_report(&self) {
        let p = self.inner.placement();
        tllm_core::engine::set_engine_report(
            &self.report_key,
            serde_json::json!({
                "backend": "wgpu",
                "device": self.adapter.name,
                "api": format!("{:?}", self.adapter.backend),
                "unified_memory": self.adapter.unified_memory,
                "gpu_budget_bytes": self.adapter.estimated_vram_bytes,
                "gpu_bytes": self.gpu_bytes,
                "ram_bytes": p.ram_used,
                "ssd_bytes": p.mmap_bytes,
                "path": self.path_name(),
                "cpu_layers": self.cpu_layers(),
                "uma": crate::uma_mem::is_uma(&self.adapter),
                "uma_budget_bytes": self.uma_budget,
                "uma_streamed": self.uma_streamed,
                "file_views": self.accel.file_views.as_ref().map(|f| {
                    serde_json::json!({"chunks": f.n_chunks(), "mapped_bytes": f.mapped_bytes, "no_copy": f.no_copy})
                }),
                "metal_mem": crate::metal_mem::stats().map(|m| {
                    serde_json::json!({"no_copy_bytes": m.no_copy_bytes, "slab_bytes": m.slab_bytes, "wired_bytes": m.wired_bytes})
                }),
                "note": self.gpu_note,
                "residency": self.residency_report(),
                "diagnostics": self.diagnostics_report(),
                "expert_cache": self
                    .ink_decoder
                    .as_ref()
                    .map(|d| d.expert_arena_stats())
                    .or_else(|| self.ling_decoder.as_ref().map(|d| d.expert_arena_stats()))
                    .or_else(|| self.decoder.as_ref().map(|d| d.expert_arena_stats()))
                    .or_else(|| self.ds_decoder.as_ref().map(|d| d.expert_arena_stats()))
                    .or_else(|| self.nemo_decoder.as_ref().map(|d| d.expert_arena_stats()))
                    .map(|a| {
                    serde_json::json!({
                        "hits": a.hits, "loads": a.loads, "cpu": a.cpu, "bytes_loaded": a.bytes_loaded,
                        "pred_needed": a.pred_needed, "pred_hits": a.pred_hits, "pred_loads": a.pred_loads,
                        "pred_load_hits": a.pred_load_hits, "pred_prefetch": a.pred_prefetch,
                        "overlapped": a.overlapped,
                        "routings": a.routings, "routings_predicted": a.routings_predicted,
                        "pred_covered": a.pred_covered, "pred_lead_sum": a.pred_lead_sum,
                        "pred_far": a.pred_far,
                        "pred_recall": a.pred_covered as f64 / a.pred_needed.max(1) as f64,
                        "pred_mean_lead": a.pred_lead_sum as f64 / a.pred_covered.max(1) as f64,
                    })
                }),
            }),
        );
    }

    /// The GPU path got smaller at run time: say why in the engine report.
    fn note_downgrade(&mut self, why: String) {
        self.gpu_note = why;
        self.publish_report();
    }

    /// Load a GGUF model onto the selected `wgpu` GPU/iGPU adapter with tiered VRAM/RAM/mmap placement.
    pub fn load(path: &Path, budget: TieredBudget, prefer_gpu_idx: Option<usize>) -> Result<Self> {
        crate::host_tier::mark("load start");
        let (adapter, device, queue) = open_device(prefer_gpu_idx)?;
        crate::host_tier::mark("device open");
        let gguf = Arc::new(crate::arch_fix::open_gguf(path)?);
        let cfg = DesktopModelConfig::from_gguf(&gguf)?;
        cfg.ensure_supported()?;

        // Cap VRAM budget to the adapter's estimated VRAM when caller passes an oversized budget,
        // and cap single buffer uploads to the live device's `min(max_buffer_size, max_storage_buffer_binding_size)`.
        let dev_limits = device.limits();
        let max_single_buf = dev_limits.max_buffer_size.min(dev_limits.max_storage_buffer_binding_size);
        let effective_budget = TieredBudget {
            // The caller's budget comes from the OS-detected VRAM (nvidia-smi, sysfs, Apple's
            // working-set formula); the adapter's own estimate only caps it when it is a real size.
            vram_bytes: budget.vram_bytes.min(
                crate::device::named_vram_bytes(adapter.vendor, &adapter.name)
                    .or_else(|| {
                        std::env::var("TLLM_WGPU_VRAM_GIB").ok().and_then(|v| v.parse::<u64>().ok()).map(|g| g << 30)
                    })
                    .unwrap_or(u64::MAX),
            ),
            ram_bytes: budget.ram_bytes,
            allow_mmap_stream: budget.allow_mmap_stream,
        };
        let mut plan_budget = effective_budget;
        // File views (llama.cpp Metal weight path): every weight is an offset range of the mapped GGUF, so
        // the Strata VRAM budget no longer decides what runs on the GPU. Default on for Metal unified memory,
        // `TLLM_WGPU_FILE_VIEWS=1/0` forces it on/off (on non-Metal it uploads the chunks instead of mapping).
        // Any unified-memory adapter qualifies (Apple, AMD APU, Intel iGPU, Snapdragon X; `TLLM_WGPU_FORCE_UMA=1`
        // for tests): see `uma_mem`.
        let is_uma = crate::uma_mem::is_uma(&adapter);
        let mut views_on = crate::file_views::enabled(is_uma);
        // A view binding starts at the aligned offset below its tensor: keep one alignment unit of headroom.
        let max_single_buf = if views_on {
            max_single_buf.saturating_sub(dev_limits.min_storage_buffer_offset_alignment as u64)
        } else {
            max_single_buf
        };
        let mut plan = plan_tiered_placement(
            &gguf,
            &cfg,
            if views_on { TieredBudget { vram_bytes: u64::MAX / 4, ..effective_budget } } else { effective_budget },
            max_single_buf,
        )?;
        // One residency planner for every adapter. Whole model inside the GPU budget (UMA: Metal working set /
        // OS shared-memory budget less KV + scratch headroom; discrete: VRAM) -> everything resident. Otherwise
        // the dense trunk + LM head stay resident and the routed experts run through the GPU expert arena fed by
        // the predictor; a trunk that still does not fit streams through the staging ring.
        let uma_budget = if is_uma { crate::uma_mem::budget_for(&device, effective_budget.vram_bytes) } else { 0 };
        let uma_usable = uma_budget.saturating_sub(crate::uma_mem::headroom_bytes(uma_budget));
        let gpu_listed = |plan: &TieredPlan, t: &tllm_gguf::TensorInfo| {
            t.dims.len() >= 2
                && has_wgsl_matvec_for(t.ty, t.dims[0] as usize)
                && ((t.name.contains("_exps") && t.dims.len() >= 3) || plan.tier_of(&t.name) == Tier::GpuVram)
        };
        let mut streaming = false;
        if views_on && is_uma {
            let all_bytes: u64 = gguf.tensors.iter().filter(|t| gpu_listed(&plan, t)).map(|t| t.n_bytes() as u64).sum();
            streaming = match std::env::var("TLLM_WGPU_UMA_STREAM").ok().as_deref() {
                Some("1") => true,
                Some("0") => false,
                _ => all_bytes > uma_usable,
            };
            if streaming {
                tracing::info!(
                    model_bytes = all_bytes,
                    uma_budget,
                    uma_usable,
                    "model exceeds the unified-memory budget: dense trunk resident, experts streamed through the GPU arena"
                );
                plan_budget = TieredBudget { vram_bytes: uma_usable, ..effective_budget };
                plan = plan_tiered_placement(&gguf, &cfg, plan_budget, max_single_buf)?;
            }
        }
        crate::metal_mem::configure(0);
        let mut file_views: Option<FileViews> = None;
        if views_on && !streaming {
            let list: Vec<&tllm_gguf::TensorInfo> = gguf.tensors.iter().filter(|t| gpu_listed(&plan, t)).collect();
            file_views = FileViews::build(&device, &gguf, &list, dev_limits.max_buffer_size);
            if file_views.is_none() {
                tracing::warn!("file views unavailable (too large or a tensor exceeds the device buffer limit); using tiered placement");
                views_on = false;
                plan = plan_tiered_placement(&gguf, &cfg, effective_budget, max_single_buf)?;
            }
        }
        // Unified-memory adapters (Apple Silicon, APUs, iGPUs) draw "VRAM" and host RAM from the *same*
        // physical pool, so subtract GPU-resident bytes from the host-RAM tier to prevent swap.
        if (!views_on || streaming) && adapter.unified_memory && plan.vram_used > 0 {
            let reduced = host_budget_after_gpu(plan_budget, true, plan.vram_used);
            plan = plan_tiered_placement(&gguf, &cfg, reduced, max_single_buf)?;
            plan_budget = reduced;
        }
        // GPU-only: dense layers the plan leaves off the GPU stream through a staging ring instead of
        // running on the CPU. Reserve the ring's VRAM and plan the rest around it.
        if (!views_on || streaming) && !crate::expert_arena::cpu_overlap() && plan_budget.vram_bytes > 0 {
            let (max_layer, any_off) =
                crate::stream::streamable_layer_bytes(&gguf, |n| plan.tier_of(n) == Tier::GpuVram, max_single_buf);
            if any_off && max_layer > 0 {
                // Never more than half the budget: the LM head and the resident layers come first.
                let ring = (crate::stream::RING_SLOTS as u64 * max_layer).min(plan_budget.vram_bytes / 2);
                let reserved = TieredBudget { vram_bytes: plan_budget.vram_bytes.saturating_sub(ring), ..plan_budget };
                plan = plan_tiered_placement(&gguf, &cfg, reserved, max_single_buf)?;
            }
        }
        if streaming {
            // The trunk (and any expert tensor that stayed fully resident) are offset views of the file; the
            // partially resident expert banks are owned arena slots filled from the mapping.
            let list: Vec<&tllm_gguf::TensorInfo> = gguf
                .tensors
                .iter()
                .filter(|t| {
                    gpu_listed(&plan, t)
                        && (!t.name.contains("_exps")
                            || plan.vram_experts_for(&t.name, layer_of_tensor(&t.name)) >= t.dims[2] as usize)
                })
                .collect();
            file_views = FileViews::build(&device, &gguf, &list, dev_limits.max_buffer_size);
        }
        let pipelines = WgpuComputePipelines::compile(&device);
        // Apple Silicon: wire/no-copy GPU-tier weights, never more than the GPU budget (no-op elsewhere).
        // File views never wire (the OS pages the file); the cap only bounds the owned-copy fallbacks.
        crate::metal_mem::set_cap(if views_on || streaming { 0 } else { effective_budget.vram_bytes });

        // Upload every tensor placed in `Tier::GpuVram` directly as packed GGUF bytes.
        let mut weights = HashMap::new();
        let mut expert_banks = HashMap::new();
        let mut experts_fallback = HashMap::new();
        let mut total_gpu_experts = 0usize;
        let mut gpu_bytes = 0u64;

        // Fault the bytes this loop reads into the page cache on worker threads, a few GiB ahead of the uploads.
        let staging = crate::host_import::staged::Guard::new(&device, &queue);
        let (populate, consumed) =
            populate_plan(&gguf, &plan, &cfg, effective_budget.vram_bytes, !views_on && !streaming);
        crate::host_tier::mark("populate started");
        for (ti, t) in gguf.tensors.iter().enumerate() {
            if let Some((_, prefix)) = &populate {
                consumed.store(prefix[ti], std::sync::atomic::Ordering::Relaxed);
            }
            if t.name.contains("_exps") && t.dims.len() >= 3 {
                let lid = t
                    .name
                    .strip_prefix("blk.")
                    .and_then(|r| r.split('.').next())
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                let n_exp_total = t.dims[2] as usize;
                // GPU-only residency: every MoE layer keeps at least `top_k` expert slots in VRAM
                // (a layer with fewer runs its experts in waves) so no expert is ever computed on
                // the CPU, whatever the VRAM budget left over after the dense weights.
                let mut vram_exps = plan.vram_experts_for(&t.name, lid);
                if !crate::expert_arena::cpu_overlap() && effective_budget.vram_bytes > 0 && vram_exps < n_exp_total {
                    vram_exps = vram_exps.max(cfg.n_experts_used.clamp(1, n_exp_total));
                }
                // Only the NVFP4 grouped kernel applies a `.scale` multiplier; a scaled expert tensor of
                // any other type stays on the CPU (which does).
                let unscaled_ok =
                    t.ty == GgmlType::NVFP4 || expert_scales(&gguf, &t.name, t.dims[2] as usize)?.is_none();
                if vram_exps > 0 && unscaled_ok && has_wgsl_matvec_for(t.ty, t.dims[0] as usize) {
                    let n_in = t.dims[0] as usize;
                    let n_out = t.dims[1] as usize;
                    let full = gguf.tensor_bytes(t)?;
                    total_gpu_experts += vram_exps;
                    gpu_bytes += (t.ty.bytes_for(n_in as u64) * n_out * vram_exps) as u64;
                    if has_wgsl_mul_mat_id(t.ty) {
                        let bank = WgpuAccel::upload_expert_bank(
                            &device,
                            &t.name,
                            t.ty,
                            n_in,
                            n_out,
                            vram_exps,
                            full,
                            expert_scales(&gguf, &t.name, t.dims[2] as usize)?,
                            max_single_buf,
                            vram_exps < t.dims[2] as usize,
                            file_views.as_ref().map(|f| (f, t)),
                        );
                        expert_banks.insert(t.name.clone(), bank);
                    } else {
                        let exp_bytes = t.ty.bytes_for(n_in as u64) * n_out;
                        for e in 0..vram_exps {
                            let s = e * exp_bytes;
                            let buf: WeightView = match file_views.as_ref().and_then(|f| f.view(t, s, exp_bytes)) {
                                Some(v) => v,
                                None => upload_weight(
                                    &device,
                                    &format!("{}#e{e}", t.name),
                                    &full[s..s + exp_bytes],
                                    Backing::Mmap,
                                )
                                .into(),
                            };
                            experts_fallback.insert((t.name.clone(), e), GpuWeightBuffer::single(t.ty, buf, n_out));
                        }
                    }
                }
            } else if plan.tier_of(&t.name) == Tier::GpuVram
                && t.dims.len() >= 2
                && has_wgsl_matvec_for(t.ty, t.dims[0] as usize)
            {
                if cfg.family == crate::config::Family::Mimo2 && t.name.ends_with(".attn_qkv.weight") {
                    // MiMo-V2 fused QKV: registered as `#q` / `#k` / `#v` row-range weights for the resident graph.
                    gpu_bytes += t.n_bytes() as u64;
                    crate::gpu_decode::upload_split_qkv(
                        &device,
                        &gguf,
                        t,
                        &cfg,
                        layer_of_tensor(&t.name),
                        file_views.as_ref(),
                        &mut weights,
                    )?;
                    continue;
                }
                let bytes = gguf.tensor_bytes(t)?;
                let n_out = t.dims[1] as usize;
                gpu_bytes += bytes.len() as u64;
                if bytes.len() as u64 <= max_single_buf {
                    let buf: WeightView = match file_views.as_ref().and_then(|f| f.tensor(t)) {
                        Some(v) => v,
                        None => upload_weight(&device, &t.name, bytes, Backing::Mmap).into(),
                    };
                    let mut gw = GpuWeightBuffer::single(t.ty, buf, n_out);
                    gw.scale = crate::cpu::dense_weight_scale(&gguf, &t.name, t.ty);
                    weights.insert(t.name.clone(), gw);
                } else {
                    let row_bytes = t.ty.bytes_for(t.dims[0]);
                    let rows_per = (max_single_buf as usize / row_bytes.max(1)) / CHUNK_ROW_ALIGN * CHUNK_ROW_ALIGN;
                    let mut chunks = Vec::new();
                    let mut start = 0usize;
                    while start < n_out {
                        let rows = rows_per.min(n_out - start);
                        let slice = &bytes[start * row_bytes..(start + rows) * row_bytes];
                        let buf: WeightView =
                            match file_views.as_ref().and_then(|f| f.view(t, start * row_bytes, rows * row_bytes)) {
                                Some(v) => v,
                                None => upload_weight(&device, &t.name, slice, Backing::Mmap).into(),
                            };
                        chunks.push(WeightChunk { buf, rows });
                        start += rows;
                    }
                    weights.insert(
                        t.name.clone(),
                        GpuWeightBuffer {
                            ty: t.ty,
                            chunks,
                            scale: crate::cpu::dense_weight_scale(&gguf, &t.name, t.ty),
                        },
                    );
                }
            }
        }

        tracing::info!(
            adapter = %adapter.name,
            backend = ?adapter.backend,
            vendor = ?adapter.vendor,
            gpu_tensors = weights.len(),
            gpu_expert_banks = expert_banks.len(),
            gpu_experts = total_gpu_experts,
            vram_mb = plan.vram_used / (1024 * 1024),
            ram_mb = plan.ram_used / (1024 * 1024),
            mmap_mb = plan.mmap_bytes / (1024 * 1024),
            "loaded WgpuBackend"
        );

        consumed.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
        crate::host_tier::mark(&format!(
            "upload loop done (in upload_packed_weight: {:.1}s for {:.1} GiB)",
            crate::shaders::UPLOAD_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
            crate::shaders::UPLOAD_BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64
        ));
        drop(staging);
        drop(populate);
        crate::host_tier::mark("weights uploaded");
        let model_bytes = gguf.total_tensor_bytes();
        // madvise(WILLNEED) the dense trunk (not the routed experts) so the first token does not page it in
        // 16 KiB at a time; the experts page in on demand, exactly like llama.cpp's mmap path.
        if let Some(fv) = file_views.as_ref().filter(|f| f.no_copy) {
            let mut left = if is_uma { uma_usable } else { 4u64 << 30 };
            for t in gguf.tensors.iter().filter(|t| !t.name.contains("_exps") && fv.tensor(t).is_some()) {
                if t.n_bytes() as u64 > left {
                    break;
                }
                left -= t.n_bytes() as u64;
                gguf.prefetch(t, 0, t.n_bytes());
            }
        }
        let mut inner = CpuGgufBackend::from_parts_gpu(gguf, cfg, plan)?;
        let mut accel = WgpuAccel {
            device,
            queue,
            pipelines,
            max_single_buf,
            enabled: true,
            weights,
            expert_banks,
            experts_fallback,
            streamed: HashMap::new(),
            stream: None,
            file_views,
            host_src: Default::default(),
            pending_copies: Default::default(),
        };
        crate::stream::build(&mut accel, &inner);
        crate::host_tier::mark("stream built");
        #[cfg(target_os = "macos")]
        let nemh_metal = crate::gpu_nemh_metal::NemhMetal::new(&inner, &accel);
        #[cfg(target_os = "macos")]
        if nemh_metal.is_some() {
            tracing::info!("Nemotron-H native Metal ConcurrentEncoder graph enabled (decode, prefill, verify, batch)");
        }
        #[cfg(target_os = "macos")]
        let nemh_metal_active = nemh_metal.is_some();
        #[cfg(not(target_os = "macos"))]
        let nemh_metal_active = false;
        let mut decoder = if nemh_metal_active { None } else { GpuDecoder::new(&inner, &accel) };
        crate::host_tier::mark("decoder built");
        if let Some(d) = &decoder {
            let (split_layers, min_resident_experts) = d.moe_split_stats();
            tracing::info!(
                split_layers,
                min_resident_experts,
                "GPU-resident graph enabled (decode, prefill, verify); split MoE layers run non-resident experts on CPU"
            );
        }
        let mut ink_decoder = InklingGpuDecoder::new(&inner, &accel);
        if let Some(d) = &ink_decoder {
            tracing::info!(
                split_layers = d.split_layers(),
                "Inkling GPU-resident graph enabled (decode, prefill, verify)"
            );
        }
        let q4_decoder = Qwen4GpuDecoder::new(&inner, &accel);
        if q4_decoder.is_some() {
            tracing::info!("Qwen4 GPU-resident graph enabled (decode, prefill, verify)");
        }
        let ds_decoder = DsGpuDecoder::new(&inner, &accel);
        if let Some(d) = &ds_decoder {
            tracing::info!(
                split_layers = d.split_layers(),
                "DeepSeek-V4.1 GPU graph enabled (decode, prefill, verify)"
            );
        }
        let nemo_decoder = NemoGpuDecoder::new(&inner, &accel);
        if nemo_decoder.is_some() {
            tracing::info!("NemoChonk GPU-resident graph enabled (decode, prefill, verify)");
        }
        let ling_decoder = LingGpuDecoder::new(&inner, &accel);
        if ling_decoder.is_some() {
            tracing::info!("Ling GPU-resident graph enabled (decode, prefill, verify)");
        }
        let g4_decoder = Gemma4GpuDecoder::new(&inner, &accel);
        if g4_decoder.is_some() {
            tracing::info!("Gemma4 GPU-resident graph enabled (decode, prefill, verify)");
        }
        let mm_decoder = MiniMaxM3GpuDecoder::new(&inner, &accel);
        if mm_decoder.is_some() {
            tracing::info!("MiniMax-M3 GPU-resident graph enabled (decode, prefill, verify)");
        }
        let glm5_decoder = Glm5GpuDecoder::new(&inner, &accel);
        if glm5_decoder.is_some() {
            tracing::info!("GLM-5 GPU-resident graph enabled (decode, prefill, verify)");
        }
        let hy4_decoder = Hy4GpuDecoder::new(&inner, &accel);
        if hy4_decoder.is_some() {
            tracing::info!("Hy4.1 GPU-resident graph enabled (decode, prefill, verify)");
        }
        let mut gpu_note = String::new();
        // The self-check runs a CPU reference forward, which would page a whole larger-than-RAM file in.
        if std::env::var_os("TLLM_WGPU_NO_SELFCHECK").is_none()
            && inner.placement().mmap_bytes < (2u64 << 30)
            && (!views_on || model_bytes < (2u64 << 30))
            && !nemh_metal_active
            && q4_decoder.is_none()
            && ds_decoder.is_none()
            && nemo_decoder.is_none()
            && ling_decoder.is_none()
            && g4_decoder.is_none()
            && mm_decoder.is_none()
            && glm5_decoder.is_none()
            && hy4_decoder.is_none()
        {
            gpu_note = self_check(&mut inner, &mut accel, &mut decoder, &mut ink_decoder);
        }
        // No GPU graph (or the self-check switched a failing one off): the CPU path keeps its RAM-tier experts.
        if !nemh_metal_active
            && decoder.is_none()
            && ink_decoder.is_none()
            && q4_decoder.is_none()
            && ds_decoder.is_none()
            && nemo_decoder.is_none()
            && ling_decoder.is_none()
            && g4_decoder.is_none()
            && mm_decoder.is_none()
            && glm5_decoder.is_none()
            && hy4_decoder.is_none()
        {
            // No GPU graph: the CPU path keeps its RAM-tier experts after all.
            inner.fill_ram_experts()?;
        }
        if !nemh_metal_active
            && decoder.is_none()
            && ink_decoder.is_none()
            && q4_decoder.is_none()
            && ds_decoder.is_none()
            && nemo_decoder.is_none()
            && ling_decoder.is_none()
            && g4_decoder.is_none()
            && mm_decoder.is_none()
            && glm5_decoder.is_none()
            && hy4_decoder.is_none()
            && gpu_note.is_empty()
        {
            let why = crate::gpu_decode::reject_reason();
            if !why.is_empty() {
                gpu_note = format!("GPU graph off: {why}");
            }
        }
        if gpu_bytes == 0 && gpu_note.is_empty() {
            gpu_note = "no weights fit the GPU budget or have a GPU kernel for their quant type".to_owned();
        }
        let report_key = path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        let mut me = Self {
            adapter,
            accel,
            inner,
            decoder,
            ink_decoder,
            q4_decoder,
            ds_decoder,
            nemo_decoder,
            ling_decoder,
            mm_decoder,
            glm5_decoder,
            hy4_decoder,
            g4_decoder,
            #[cfg(target_os = "macos")]
            nemh_metal,
            drafter: None,
            loop_draft: None,
            report_key,
            gpu_bytes,
            gpu_note,
            uma_budget,
            uma_streamed: streaming,
            report_age: 0,
        };
        if std::env::var("TLLM_LOOP_DRAFT").ok().is_none_or(|v| v != "0") {
            me.set_loop_draft(true);
        }
        me.publish_report();
        tracing::info!(path = %me.path_name(), gpu_gib = me.gpu_bytes as f64 / (1u64 << 30) as f64, "desktop engine path");
        Ok(me)
    }

    /// Attach a desktop speculative drafter (DFlash-2 or standalone small draft GGUF).
    pub fn attach_drafter(&mut self, draft_path: &Path, budget: TieredBudget) -> Result<()> {
        let d = crate::spec::DesktopDrafter::load(draft_path, self.inner.config(), budget, Some(&self.accel))?;
        tracing::info!(kind = d.kind_name(), path = %draft_path.display(), "attached desktop speculative drafter");
        self.drafter = Some(d);
        Ok(())
    }

    /// Turn Dory2.0 self-speculation (`loop_draft`) on or off: the draft runs the same weights at one loop in its own
    /// sequence (own KV and recurrent state), proposes up to [`Self::LOOP_DRAFT_TOKENS`] tokens greedily, and the
    /// engine verifies them at the sequence's full loop count in one batched pass. No effect on other models.
    /// `TLLM_LOOP_DRAFT=1` enables it at load.
    pub fn set_loop_draft(&mut self, on: bool) {
        self.loop_draft = (on && self.inner.is_dory2()).then(HashMap::new);
    }

    /// Tokens drafted per round (`TLLM_LOOP_DRAFT_TOKENS` overrides).
    pub const LOOP_DRAFT_TOKENS: usize = 3;

    /// Draft up to `max_draft` greedy tokens at one loop for `seq` (see [`Self::set_loop_draft`]).
    fn loop_draft_propose(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let cap = std::env::var("TLLM_LOOP_DRAFT_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(Self::LOOP_DRAFT_TOKENS);
        let max_draft = max_draft.min(cap);
        // A target already running one loop gains nothing from a one-loop draft.
        if tokens.is_empty()
            || max_draft == 0
            || !tllm_core::spec::loop_draft_applies(self.inner.dory_seq_loops(seq), 1)
        {
            return Ok(vec![]);
        }
        let ds = seq | LOOP_DRAFT_SEQ;
        self.inner.dory_set_seq_loops(ds, 1);
        let vocab = self.inner.config().vocab;
        let base = tokens.len();
        let mut synced = self.loop_draft.as_ref().and_then(|m| m.get(&seq).copied()).unwrap_or(0);
        if synced > base {
            Backend::truncate_seq(self, ds, base);
            synced = base;
        }
        let item = |toks: Vec<u32>, start_pos: usize| ForwardItem {
            seq: ds,
            tokens: toks,
            start_pos,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        // Catch the draft sequence up on the tokens accepted since the last round (or re-score the last token).
        let mut last = if synced < base {
            self.run_item(&item(tokens[synced..].to_vec(), synced), false)?.pop()
        } else {
            Backend::truncate_seq(self, ds, base - 1);
            self.run_item(&item(vec![tokens[base - 1]], base - 1), false)?.pop()
        };
        if let Some(m) = self.loop_draft.as_mut() {
            m.insert(seq, base);
        }
        // The GPU recurrent state cannot be rolled back by truncation alone: keep a copy at `base`.
        let saved = self.decoder.as_mut().is_some_and(|d| d.save_dn_state(&self.accel, ds));
        let mut out = Vec::with_capacity(max_draft);
        for step in 0..max_draft {
            let Some(lg) = last.take() else { break };
            let tok =
                lg.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i as u32).unwrap_or(0);
            if tok as usize >= vocab {
                break;
            }
            out.push(tok);
            if step + 1 == max_draft {
                break;
            }
            last = self.run_item(&item(vec![tok], base + step), false)?.pop();
        }
        Backend::truncate_seq(self, ds, base);
        if saved {
            if let Some(d) = self.decoder.as_mut() {
                d.restore_dn_state(&self.accel, ds);
            }
        }
        Ok(out)
    }

    fn nemh_metal_active(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.nemh_metal.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    fn nemh_metal_can_sample(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.nemh_metal.as_ref().is_some_and(|d| d.can_sample())
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// Whether the single-command-buffer GPU-resident graph is active.
    pub fn resident_decode_active(&self) -> bool {
        self.nemh_metal_active()
            || self.decoder.is_some()
            || self.ink_decoder.is_some()
            || self.q4_decoder.is_some()
            || self.nemo_decoder.is_some()
            || self.ling_decoder.is_some()
            || self.mm_decoder.is_some()
            || self.glm5_decoder.is_some()
            || self.hy4_decoder.is_some()
            || self.ds_decoder.is_some()
            || self.g4_decoder.is_some()
    }

    /// Whether decode steps may reduce the logits on the GPU (`TLLM_WGPU_GPU_SAMPLE=0` disables).
    fn gpu_sampling_ok(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*OFF.get_or_init(|| std::env::var("TLLM_WGPU_GPU_SAMPLE").is_ok_and(|v| v == "0"))
            && self.drafter.is_none()
            && (self.nemh_metal_can_sample()
                || self.decoder.as_ref().is_some_and(|d| d.can_sample())
                || self.ink_decoder.as_ref().is_some_and(|d| d.can_sample())
                || self.q4_decoder.as_ref().is_some_and(|d| d.can_sample())
                || self.nemo_decoder.as_ref().is_some_and(|d| d.can_sample())
                || self.ling_decoder.as_ref().is_some_and(|d| d.can_sample())
                || self.mm_decoder.as_ref().is_some_and(|d| d.can_sample())
                || self.glm5_decoder.as_ref().is_some_and(|d| d.can_sample())
                || self.hy4_decoder.as_ref().is_some_and(|d| d.can_sample())
                || self.g4_decoder.as_ref().is_some_and(|d| d.can_sample()))
    }

    /// Arm the active resident graph to reduce its next single-row logits row on the GPU.
    fn set_gpu_sample_request(&mut self, req: SampleReq) {
        #[cfg(target_os = "macos")]
        if let Some(d) = self.nemh_metal.as_mut() {
            d.set_sample_request(Some(req));
            return;
        }
        if let Some(d) = self.g4_decoder.as_mut() {
            d.set_sample_request(Some(req));
        } else if let Some(d) = self.nemo_decoder.as_mut() {
            d.set_sample_request(Some(req));
        } else if let Some(d) = self.ling_decoder.as_mut() {
            d.set_sample_request(Some(req));
        } else if let Some(d) = self.mm_decoder.as_mut() {
            d.set_sample_request(Some(req));
        } else if let Some(d) = self.glm5_decoder.as_mut() {
            d.set_sample_request(Some(req));
        } else if let Some(d) = self.hy4_decoder.as_mut() {
            d.set_sample_request(Some(req));
        } else if let Some(d) = self.q4_decoder.as_mut() {
            d.set_sample_request(Some(req));
        } else if let Some(d) = self.ink_decoder.as_mut() {
            d.set_sample_request(Some(req));
        } else if let Some(d) = self.decoder.as_mut() {
            d.set_sample_request(Some(req));
        }
    }

    fn take_gpu_sample_result(&mut self) -> Option<tllm_core::device_sample::SampleCandidates> {
        #[cfg(target_os = "macos")]
        if let Some(d) = self.nemh_metal.as_mut() {
            return d.take_sample_result();
        }
        if let Some(d) = self.g4_decoder.as_mut() {
            d.take_sample_result()
        } else if let Some(d) = self.nemo_decoder.as_mut() {
            d.take_sample_result()
        } else if let Some(d) = self.ling_decoder.as_mut() {
            d.take_sample_result()
        } else if let Some(d) = self.mm_decoder.as_mut() {
            d.take_sample_result()
        } else if let Some(d) = self.glm5_decoder.as_mut() {
            d.take_sample_result()
        } else if let Some(d) = self.hy4_decoder.as_mut() {
            d.take_sample_result()
        } else if let Some(d) = self.q4_decoder.as_mut() {
            d.take_sample_result()
        } else if let Some(d) = self.ink_decoder.as_mut() {
            d.take_sample_result()
        } else {
            self.decoder.as_mut().and_then(|d| d.take_sample_result())
        }
    }

    /// The last GPU-sampled step's full logits row (fallback when the candidates are not enough).
    fn read_gpu_logits_row(&self) -> Result<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(d) = self.nemh_metal.as_ref() {
            return d.read_logits_row();
        }
        if let Some(d) = self.g4_decoder.as_ref() {
            d.read_logits_row(&self.accel)
        } else if let Some(d) = self.nemo_decoder.as_ref() {
            d.read_logits_row(&self.accel)
        } else if let Some(d) = self.ling_decoder.as_ref() {
            d.read_logits_row(&self.accel)
        } else if let Some(d) = self.mm_decoder.as_ref() {
            d.read_logits_row(&self.accel)
        } else if let Some(d) = self.glm5_decoder.as_ref() {
            d.read_logits_row(&self.accel)
        } else if let Some(d) = self.hy4_decoder.as_ref() {
            d.read_logits_row(&self.accel)
        } else if let Some(d) = self.q4_decoder.as_ref() {
            d.read_logits_row(&self.accel)
        } else if let Some(d) = self.ink_decoder.as_ref() {
            d.read_logits_row(&self.accel)
        } else {
            self.decoder.as_ref().context("GPU decoder vanished after sampling")?.read_logits_row(&self.accel)
        }
    }

    /// Whether the Ling GPU-resident graph is active.
    pub fn ling_decode_active(&self) -> bool {
        self.ling_decoder.is_some()
    }

    /// Whether the MiniMax-M3 GPU-resident graph is active.
    pub fn minimax_m3_decode_active(&self) -> bool {
        self.mm_decoder.is_some()
    }

    /// Whether the GLM-5 GPU-resident graph is active.
    pub fn glm5_decode_active(&self) -> bool {
        self.glm5_decoder.is_some()
    }

    /// Whether the Hy4.1 GPU-resident graph is active.
    pub fn hy4_decode_active(&self) -> bool {
        self.hy4_decoder.is_some()
    }

    /// Whether the DeepSeek-V4.1 GPU graph is active.
    pub fn deepseek41_decode_active(&self) -> bool {
        self.ds_decoder.is_some()
    }

    /// Whether the Gemma 4 GPU-resident graph is active.
    pub fn gemma4_decode_active(&self) -> bool {
        self.g4_decoder.is_some()
    }

    /// Whether the Qwen4 GPU-resident graph is active.
    pub fn qwen4_decode_active(&self) -> bool {
        self.q4_decoder.is_some()
    }

    /// Whether the Qwen4 in-file MTP (NextN) head is resident on the GPU graph and can draft.
    pub fn qwen4_mtp_available(&self) -> bool {
        self.q4_decoder.as_ref().is_some_and(|d| d.mtp_available())
    }

    /// Whether Qwen4 MTP drafting is armed (see [`Self::set_qwen4_mtp`]).
    pub fn qwen4_mtp_active(&self) -> bool {
        self.q4_decoder.as_ref().is_some_and(|d| d.mtp_armed())
    }

    /// Arm or disarm Qwen4 MTP drafting (`propose_draft` then runs the in-file MTP head on the GPU). Returns whether
    /// it is armed afterwards (`false` when the model has no usable MTP head). Armed, the target graph exports its
    /// hidden rows, so it costs a little on plain decode steps.
    pub fn set_qwen4_mtp(&mut self, on: bool) -> bool {
        match self.q4_decoder.as_mut() {
            Some(d) => {
                d.set_mtp(on);
                d.mtp_armed()
            }
            None => false,
        }
    }

    /// Test hook: the MTP draft chain with the logits row of every step.
    #[cfg(test)]
    pub(crate) fn qwen4_mtp_draft_debug(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        k: usize,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let d = self.q4_decoder.as_mut().context("no Qwen4 graph")?;
        d.mtp_draft(&self.inner, &self.accel, seq, tokens, k, true)
    }

    /// Tokens one Qwen4 MTP round drafts (llama.cpp `--spec-draft-n-max`, default 3).
    pub fn set_qwen4_mtp_draft_tokens(&mut self, k: usize) {
        if let Some(d) = self.q4_decoder.as_mut() {
            d.set_mtp_draft_tokens(k);
        }
    }

    /// Whether the NemoChonk GPU-resident graph is active.
    pub fn nemochonk_decode_active(&self) -> bool {
        self.nemo_decoder.is_some()
    }

    /// Whether the Inkling-2 GPU-resident graph is active.
    pub fn inkling_decode_active(&self) -> bool {
        self.ink_decoder.is_some()
    }

    /// Whether GPU kernels are enabled (cleared when the load-time self-check disagreed with the CPU).
    pub fn gpu_compute_enabled(&self) -> bool {
        self.accel.enabled
    }

    /// Whether a neural speculative drafter (DFlash-2 or draft GGUF) is attached.
    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    pub fn adapter_info(&self) -> &WgpuAdapterInfo {
        &self.adapter
    }

    /// Why the GPU path is smaller than it could be (empty when everything is resident).
    pub fn gpu_note(&self) -> &str {
        &self.gpu_note
    }

    pub fn placement(&self) -> &TieredPlan {
        self.inner.placement()
    }

    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.inner.expert_cache_stats()
    }

    /// Residency counters (hit rate, stalls, CPU-computed layers, copy bytes) as JSON, for benchmarks.
    pub fn residency_snapshot(&self) -> serde_json::Value {
        self.residency_report()
    }

    pub fn config(&self) -> &DesktopModelConfig {
        self.inner.config()
    }

    pub fn free_seq(&mut self, seq: SeqId) {
        if let Some(d) = self.decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.ink_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.q4_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.ds_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.nemo_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.ling_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.mm_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.glm5_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.hy4_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.g4_decoder.as_mut() {
            d.free_seq(seq);
        }
        #[cfg(target_os = "macos")]
        if let Some(d) = self.nemh_metal.as_mut() {
            d.free_seq(seq);
        }
        if let Some(dr) = self.drafter.as_mut() {
            dr.release(seq);
        }
        self.inner.free_seq(seq);
    }

    fn run_item(&mut self, it: &ForwardItem, all_logits: bool) -> Result<Vec<Vec<f32>>> {
        self.report_age += 1;
        if self.report_age >= 8 {
            self.report_age = 0;
            self.publish_report();
        }
        let tap_layers: Vec<usize> = self.drafter.as_ref().map(|d| d.target_layers().to_vec()).unwrap_or_default();

        #[cfg(target_os = "macos")]
        if let Some(dec) = self.nemh_metal.as_mut() {
            if !it.tokens.is_empty() && it.embed_overrides.is_empty() {
                // The Metal GPU copy of the KV / Mamba-2 state is authoritative: no per-op fallback.
                return dec.forward_tokens(
                    &mut self.inner,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                );
            }
        }

        if let Some(dec) = self.ds_decoder.as_mut() {
            if !it.tokens.is_empty() {
                return dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                    &it.embed_overrides,
                );
            }
        }
        if let Some(dec) = self.nemo_decoder.as_mut() {
            if !it.tokens.is_empty() {
                // The GPU copy of the KV / recurrent state is authoritative: there is no per-op fallback.
                return dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                    &it.embed_overrides,
                );
            }
        }
        if let Some(dec) = self.g4_decoder.as_mut() {
            if !it.tokens.is_empty() {
                // The GPU K/V cache is authoritative: there is no per-op fallback.
                return dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                    &it.embed_overrides,
                );
            }
        }
        if let Some(dec) = self.ling_decoder.as_mut() {
            if !it.tokens.is_empty() {
                // The GPU copy of the KV / recurrent state is authoritative: there is no per-op fallback.
                return dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                    &it.embed_overrides,
                );
            }
        }
        if let Some(dec) = self.mm_decoder.as_mut() {
            if !it.tokens.is_empty() {
                // The GPU copy of the KV cache is authoritative: there is no per-op fallback.
                return dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                    &it.embed_overrides,
                );
            }
        }
        if let Some(dec) = self.glm5_decoder.as_mut() {
            if !it.tokens.is_empty() {
                // The GPU copy of the KV / recurrent state is authoritative: there is no per-op fallback.
                return dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                    &it.embed_overrides,
                );
            }
        }
        if let Some(dec) = self.hy4_decoder.as_mut() {
            if !it.tokens.is_empty() {
                // The GPU copy of the KV cache is authoritative: there is no per-op fallback.
                return dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                    &it.embed_overrides,
                );
            }
        }
        if let Some(dec) = self.q4_decoder.as_mut() {
            if !it.tokens.is_empty() {
                // The GPU copy of the KV / recurrent state is authoritative: there is no per-op fallback.
                return dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                    &it.embed_overrides,
                );
            }
        }
        if let Some(dec) = self.ink_decoder.as_mut() {
            if it.embed_overrides.is_empty() && !it.tokens.is_empty() {
                match dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                ) {
                    // Host KV / conv snapshots are authoritative and already updated.
                    Ok(rows) => return Ok(rows),
                    Err(e) => {
                        tracing::warn!(error = %e, "Inkling GPU-resident forward failed; falling back to per-op path");
                        self.ink_decoder = None;
                        self.note_downgrade(format!(
                            "the Inkling GPU graph failed at run time ({e:#}); now on the per-op path"
                        ));
                    }
                }
            }
        }
        let (logits, taps) = if let Some(dec) = self.decoder.as_mut() {
            if it.embed_overrides.is_empty() && !it.tokens.is_empty() && dec.can_continue(it.seq, it.start_pos) {
                match dec.forward_tokens(
                    &mut self.inner,
                    &self.accel,
                    it.seq,
                    &it.tokens,
                    it.start_pos,
                    it.need_logits,
                    all_logits,
                    &tap_layers,
                ) {
                    Ok(res) => res,
                    Err(e) => {
                        tracing::warn!(error = %e, "GPU-resident forward failed; falling back to per-op path");
                        let gpu_only_state = dec.has_gpu_only_state();
                        self.decoder = None;
                        self.note_downgrade(format!(
                            "the GPU graph failed at run time ({e:#}); now on the per-op path"
                        ));
                        if gpu_only_state && it.start_pos > 0 {
                            // DeltaNet state of this sequence lived only on the GPU: continuing on
                            // the host would produce garbage, so fail this request; new ones run
                            // on the per-op path.
                            return Err(e.context("GPU-resident DeltaNet state lost; please resend the request"));
                        }
                        self.inner.forward_one_with_opts(it, &self.accel, all_logits, &tap_layers)?
                    }
                }
            } else {
                self.inner.forward_one_with_opts(it, &self.accel, all_logits, &tap_layers)?
            }
        } else {
            self.inner.forward_one_with_opts(it, &self.accel, all_logits, &tap_layers)?
        };

        if let (Some(dr), Some(tbuf)) = (self.drafter.as_mut(), taps) {
            dr.ingest_hidden(it.seq, it.start_pos, it.tokens.len(), &tbuf)?;
        }
        Ok(logits)
    }
}

impl Backend for WgpuBackend {
    fn info(&self) -> BackendInfo {
        self.inner.info()
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let _prof = crate::profile::step("forward", items.iter().map(|i| i.tokens.len()).sum());
        if items.len() >= 2
            && self.drafter.is_none()
            && items.iter().all(|it| it.tokens.len() == 1 && it.need_logits && it.embed_overrides.is_empty())
        {
            #[cfg(target_os = "macos")]
            if let Some(dec) = self.nemh_metal.as_mut() {
                let reqs: Vec<(SeqId, u32, usize, Option<SampleReq>)> =
                    items.iter().map(|it| (it.seq, it.tokens[0], it.start_pos, None)).collect();
                if let Some(batch) = dec.forward_decode_batch(&mut self.inner, &reqs)? {
                    return batch
                        .into_iter()
                        .map(|o| match o {
                            crate::gpu_gemma4::BatchOut::Full(row) => Ok(row),
                            crate::gpu_gemma4::BatchOut::Candidates(_) => {
                                anyhow::bail!("unexpected device candidates in forward()")
                            }
                        })
                        .collect();
                }
            }
            if let Some(dec) = self.g4_decoder.as_mut() {
                let reqs: Vec<(SeqId, u32, usize, Option<SampleReq>)> =
                    items.iter().map(|it| (it.seq, it.tokens[0], it.start_pos, None)).collect();
                if let Some(batch) = dec.forward_decode_batch(&mut self.inner, &reqs)? {
                    return batch
                        .into_iter()
                        .map(|o| match o {
                            crate::gpu_gemma4::BatchOut::Full(row) => Ok(row),
                            crate::gpu_gemma4::BatchOut::Candidates(_) => {
                                anyhow::bail!("unexpected device candidates in forward()")
                            }
                        })
                        .collect();
                }
            }
        }
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            let mut rows = self.run_item(it, false)?;
            if let Some(last) = rows.pop() {
                out.push(last);
            }
        }
        Ok(out)
    }

    fn device_sampling(&self) -> bool {
        self.gpu_sampling_ok()
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let none = vec![None; items.len()];
        self.forward_step_sampled(items, fast_greedy, &none)?
            .into_iter()
            .map(|o| match o {
                StepOutput::Logits(l) => Ok(l),
                StepOutput::Candidates(_) => anyhow::bail!("device candidates were not requested"),
            })
            .collect()
    }

    /// Single-row decode steps of the resident graph reduce the logits on the GPU (argmax for
    /// greedy rows, the `tllm_core::device_sample` candidate record for sampled rows) so only a
    /// few hundred bytes cross back. Rows the reduction cannot serve exactly (penalties, logit
    /// bias, a prefix too short for the filters or logprobs) get the full logits row, read from
    /// the GPU after the step; everything else (prefill, verify, drafters) takes the full path.
    fn forward_step_sampled(
        &mut self,
        items: &[ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        let _prof = crate::profile::step("step", items.iter().map(|i| i.tokens.len()).sum());
        #[cfg(target_os = "macos")]
        if items.len() >= 2
            && self.drafter.is_none()
            && self.nemh_metal.is_some()
            && items.iter().all(|it| it.tokens.len() == 1 && it.need_logits && it.embed_overrides.is_empty())
        {
            let can_sample = self.gpu_sampling_ok();
            let reqs: Vec<(SeqId, u32, usize, Option<SampleReq>)> = items
                .iter()
                .enumerate()
                .map(|(i, it)| {
                    let greedy = fast_greedy.get(i).copied().unwrap_or(false);
                    let ds = sampling.get(i).copied().flatten();
                    let req = if can_sample && (greedy || ds.is_some()) {
                        Some(match (greedy, ds) {
                            (false, Some(d)) => SampleReq::sampled(d.inv_temperature(), d.seed),
                            _ => SampleReq::greedy(),
                        })
                    } else {
                        None
                    };
                    (it.seq, it.tokens[0], it.start_pos, req)
                })
                .collect();
            if let Some(dec) = self.nemh_metal.as_mut() {
                if let Some(batch) = dec.forward_decode_batch(&mut self.inner, &reqs)? {
                    let mut out = Vec::with_capacity(batch.len());
                    for (i, b_out) in batch.into_iter().enumerate() {
                        let greedy = fast_greedy.get(i).copied().unwrap_or(false);
                        let ds = sampling.get(i).copied().flatten();
                        match b_out {
                            crate::gpu_gemma4::BatchOut::Candidates(c) if greedy => out
                                .push(StepOutput::Logits(StepLogits::GreedyToken(c.ids.first().copied().unwrap_or(0)))),
                            crate::gpu_gemma4::BatchOut::Candidates(c) => {
                                let d = ds.context("sampled row without a request")?;
                                if plan(&c, &d).is_some() {
                                    out.push(StepOutput::Candidates(Box::new(c)));
                                } else {
                                    out.push(StepOutput::Logits(StepLogits::Full(dec.read_logits_row_at(i)?)));
                                }
                            }
                            crate::gpu_gemma4::BatchOut::Full(row) => {
                                out.push(StepOutput::Logits(StepLogits::Full(row)));
                            }
                        }
                    }
                    return Ok(out);
                }
            }
        }
        if items.len() >= 2
            && self.drafter.is_none()
            && self.g4_decoder.is_some()
            && items.iter().all(|it| it.tokens.len() == 1 && it.need_logits && it.embed_overrides.is_empty())
        {
            let can_sample = self.gpu_sampling_ok();
            let reqs: Vec<(SeqId, u32, usize, Option<SampleReq>)> = items
                .iter()
                .enumerate()
                .map(|(i, it)| {
                    let greedy = fast_greedy.get(i).copied().unwrap_or(false);
                    let ds = sampling.get(i).copied().flatten();
                    let req = if can_sample && (greedy || ds.is_some()) {
                        Some(match (greedy, ds) {
                            (false, Some(d)) => SampleReq::sampled(d.inv_temperature(), d.seed),
                            _ => SampleReq::greedy(),
                        })
                    } else {
                        None
                    };
                    (it.seq, it.tokens[0], it.start_pos, req)
                })
                .collect();
            if let Some(dec) = self.g4_decoder.as_mut() {
                if let Some(batch) = dec.forward_decode_batch(&mut self.inner, &reqs)? {
                    let mut out = Vec::with_capacity(batch.len());
                    for (i, b_out) in batch.into_iter().enumerate() {
                        let greedy = fast_greedy.get(i).copied().unwrap_or(false);
                        let ds = sampling.get(i).copied().flatten();
                        match b_out {
                            crate::gpu_gemma4::BatchOut::Candidates(c) if greedy => out
                                .push(StepOutput::Logits(StepLogits::GreedyToken(c.ids.first().copied().unwrap_or(0)))),
                            crate::gpu_gemma4::BatchOut::Candidates(c) => {
                                let d = ds.context("sampled row without a request")?;
                                if plan(&c, &d).is_some() {
                                    out.push(StepOutput::Candidates(Box::new(c)));
                                } else {
                                    out.push(StepOutput::Logits(StepLogits::Full(
                                        dec.read_logits_row_at(&self.accel, i)?,
                                    )));
                                }
                            }
                            crate::gpu_gemma4::BatchOut::Full(row) => {
                                out.push(StepOutput::Logits(StepLogits::Full(row)));
                            }
                        }
                    }
                    return Ok(out);
                }
            }
        }
        let mut out = Vec::with_capacity(items.len());
        for (i, it) in items.iter().enumerate() {
            let greedy = fast_greedy.get(i).copied().unwrap_or(false);
            let ds = sampling.get(i).copied().flatten();
            let eligible = self.gpu_sampling_ok()
                && (greedy || ds.is_some())
                && it.tokens.len() == 1
                && it.need_logits
                && it.embed_overrides.is_empty()
                && (self.nemh_metal_active()
                    || self.ink_decoder.is_some()
                    || self.q4_decoder.is_some()
                    || self.nemo_decoder.is_some()
                    || self.ling_decoder.is_some()
                    || self.mm_decoder.is_some()
                    || self.glm5_decoder.is_some()
                    || self.hy4_decoder.is_some()
                    || self.g4_decoder.is_some()
                    || self.decoder.as_ref().is_some_and(|d| d.can_continue(it.seq, it.start_pos)));
            if !eligible {
                if let Some(row) = self.run_item(it, false)?.pop() {
                    out.push(StepOutput::Logits(StepLogits::Full(row)));
                }
                continue;
            }
            let req = match (greedy, ds) {
                (false, Some(d)) => SampleReq::sampled(d.inv_temperature(), d.seed),
                _ => SampleReq::greedy(),
            };
            self.set_gpu_sample_request(req);
            let rows = self.run_item(it, false);
            let cands = self.take_gpu_sample_result();
            let mut rows = rows?;
            match cands {
                Some(c) if greedy => {
                    out.push(StepOutput::Logits(StepLogits::GreedyToken(c.ids.first().copied().unwrap_or(0))))
                }
                Some(c) => {
                    let d = ds.context("sampled row without a request")?;
                    if plan(&c, &d).is_some() {
                        out.push(StepOutput::Candidates(Box::new(c)));
                    } else {
                        out.push(StepOutput::Logits(StepLogits::Full(self.read_gpu_logits_row()?)));
                    }
                }
                None => {
                    // The step ran on another path (the GPU graph failed or declined): full logits.
                    if let Some(row) = rows.pop() {
                        out.push(StepOutput::Logits(StepLogits::Full(row)));
                    }
                }
            }
        }
        Ok(out)
    }

    fn propose_draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        if self.drafter.is_none() {
            if let Some(d) = self.q4_decoder.as_mut().filter(|d| d.mtp_armed()) {
                // Qwen4 in-file MTP head: drafted entirely on the GPU graph.
                return Ok(d.mtp_draft(&self.inner, &self.accel, seq, tokens, max_draft, false)?.0);
            }
        }
        if self.drafter.is_none() && self.loop_draft.is_some() {
            return self.loop_draft_propose(seq, tokens, max_draft);
        }
        let Some(mut dr) = self.drafter.take() else {
            return Ok(vec![]);
        };
        let res = dr.propose(seq, tokens, max_draft, &self.inner, &self.accel);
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
        self.run_item(&item, true)
    }

    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        self.inner.embed_with_accel(inputs, &self.accel)
    }

    fn set_seq_loops(&mut self, seq: SeqId, loops: u32) {
        self.inner.dory_set_seq_loops(seq, loops as usize);
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        if let Some(d) = self.decoder.as_mut() {
            d.truncate_seq(seq, new_computed_len);
        }
        if let Some(d) = self.ink_decoder.as_mut() {
            d.truncate_seq(seq, new_computed_len);
        }
        if let Some(d) = self.q4_decoder.as_mut() {
            d.truncate_seq(&self.accel, seq, new_computed_len);
        }
        if let Some(d) = self.ds_decoder.as_mut() {
            d.truncate_seq(seq, new_computed_len);
        }
        if let Some(d) = self.nemo_decoder.as_mut() {
            d.truncate_seq(seq, new_computed_len);
        }
        if let Some(d) = self.ling_decoder.as_mut() {
            d.truncate_seq(&self.accel, seq, new_computed_len);
        }
        if let Some(d) = self.mm_decoder.as_mut() {
            d.truncate_seq(seq, new_computed_len);
        }
        if let Some(d) = self.glm5_decoder.as_mut() {
            d.truncate_seq(&self.accel, seq, new_computed_len);
        }
        if let Some(d) = self.hy4_decoder.as_mut() {
            d.truncate_seq(seq, new_computed_len);
        }
        if let Some(d) = self.g4_decoder.as_mut() {
            d.truncate_seq(seq, new_computed_len);
        }
        #[cfg(target_os = "macos")]
        if let Some(d) = self.nemh_metal.as_mut() {
            d.truncate_seq(seq, new_computed_len);
        }
        if let Some(dr) = self.drafter.as_mut() {
            dr.truncate(seq, new_computed_len);
        }
        self.inner.truncate_seq(seq, new_computed_len);
    }

    fn release(&mut self, seq: SeqId) {
        if let Some(ld) = self.loop_draft.as_mut() {
            if ld.remove(&seq).is_some() {
                self.release(seq | LOOP_DRAFT_SEQ);
            }
        }
        if let Some(d) = self.decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.ink_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.q4_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.ds_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.nemo_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.ling_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.mm_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.glm5_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.hy4_decoder.as_mut() {
            d.free_seq(seq);
        }
        if let Some(d) = self.g4_decoder.as_mut() {
            d.free_seq(seq);
        }
        #[cfg(target_os = "macos")]
        if let Some(d) = self.nemh_metal.as_mut() {
            d.free_seq(seq);
        }
        if let Some(dr) = self.drafter.as_mut() {
            dr.release(seq);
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
/// (per-op GPU kernels incl. batched matmuls / MoE) and resident-graph prefill + decode on the real
/// weights. Any mismatching driver/shader combination is disabled instead of producing gibberish.
fn self_check(
    inner: &mut CpuGgufBackend,
    accel: &mut WgpuAccel,
    decoder: &mut Option<GpuDecoder>,
    ink: &mut Option<InklingGpuDecoder>,
) -> String {
    let mut note = String::new();
    const SEQ_REF: SeqId = u64::MAX - 1;
    const SEQ_GPU: SeqId = u64::MAX - 2;
    const SEQ_RES: SeqId = u64::MAX - 3;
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
    let Some(reference) = reference else {
        inner.free_seq(SEQ_REF);
        inner.free_seq(SEQ_GPU);
        return String::new();
    };
    // The per-op kernels and the resident graphs are checked separately: a fault in one must not
    // take the other (usually the fast one) down with it.
    let per_op = gpu.map(|g| logits_agree(&reference, &g));
    tracing::info!(per_op = ?per_op, "GPU per-op self-check vs CPU reference");
    if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
        eprintln!("[tllm-wgpu] per-op self-check (cosine, top_ok) = {per_op:?}");
    }
    if !matches!(per_op, Some((cos, true)) if cos >= 0.95) {
        tracing::warn!(per_op = ?per_op, "GPU per-op kernels disagree with the CPU reference; per-op GPU path disabled");
        accel.enabled = false;
        note = match per_op {
            Some((cos, _)) => format!("per-op GPU kernels failed the load check (cosine {cos:.3}); disabled"),
            None => "per-op GPU kernels failed to run at load; disabled".to_owned(),
        };
    }
    if let Some(dec) = ink.as_mut() {
        // Inkling resident graph: multi-token prefill and single-token decode vs the CPU reference.
        let r_dec = run(inner, item(SEQ_REF, vec![next], toks.len()), &CpuOnlyAccel);
        let g_pre = dec.forward_tokens(inner, accel, SEQ_RES, &toks, 0, true, false).ok().and_then(|mut v| v.pop());
        let g_dec =
            dec.forward_tokens(inner, accel, SEQ_RES, &[next], toks.len(), true, false).ok().and_then(|mut v| v.pop());
        let ok = match (g_pre, r_dec, g_dec) {
            (Some(gp), Some(rd), Some(gd)) => {
                let (c1, t1) = logits_agree(&reference, &gp);
                let (c2, t2) = logits_agree(&rd, &gd);
                tracing::info!(prefill_cos = c1, decode_cos = c2, "Inkling GPU graph self-check vs CPU reference");
                c1 >= 0.95 && t1 && c2 >= 0.95 && t2
            }
            _ => false,
        };
        if !ok {
            tracing::warn!("Inkling GPU graph disagrees with the CPU reference; using the per-op path");
            *ink = None;
            note = "the Inkling GPU graph failed the load check against the CPU reference; disabled".to_owned();
        }
        if let Some(d) = ink.as_mut() {
            d.free_seq(SEQ_RES);
        }
    } else if let Some(dec) = decoder.as_mut() {
        // Check resident multi-token prefill AND single-token decode against CPU.
        let r_dec = run(inner, item(SEQ_REF, vec![next], toks.len()), &CpuOnlyAccel);
        let dbg = std::env::var_os("TLLM_WGPU_DEBUG").is_some();
        let g_pre = dec
            .forward_tokens(inner, accel, SEQ_RES, &toks, 0, true, false, &[])
            .inspect_err(|e| {
                if dbg {
                    eprintln!("[tllm-wgpu] resident self-check prefill failed: {e:#}");
                }
            })
            .ok()
            .and_then(|(mut v, _)| v.pop());
        let g_dec = dec
            .forward_tokens(inner, accel, SEQ_RES, &[next], toks.len(), true, false, &[])
            .inspect_err(|e| {
                if dbg {
                    eprintln!("[tllm-wgpu] resident self-check decode failed: {e:#}");
                }
            })
            .ok()
            .and_then(|(mut v, _)| v.pop());
        let ok = match (g_pre, r_dec, g_dec) {
            (Some(gp), Some(rd), Some(gd)) => {
                let (c1, t1) = logits_agree(&reference, &gp);
                let (c2, t2) = logits_agree(&rd, &gd);
                tracing::info!(prefill_cos = c1, decode_cos = c2, "GPU resident-graph self-check vs CPU reference");
                if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                    eprintln!("[tllm-wgpu] resident prefill cos={c1} top={t1}, decode cos={c2} top={t2}");
                }
                c1 >= 0.95 && t1 && c2 >= 0.95 && t2
            }
            _ => false,
        };
        if !ok {
            tracing::warn!("GPU-resident graph disagrees with the CPU reference; using the per-op path");
            *decoder = None;
            note = "the GPU graph failed the load check against the CPU reference; disabled".to_owned();
        }
        if let Some(d) = decoder.as_mut() {
            d.free_seq(SEQ_RES);
        }
    }
    inner.free_seq(SEQ_REF);
    inner.free_seq(SEQ_GPU);
    inner.free_seq(SEQ_RES);
    tracing::info!(ms = t0.elapsed().as_millis() as u64, "GPU self-check finished");
    note
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::build_synthetic_llama_gguf;
    use crate::shaders::upload_packed_weight;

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

    /// The resident single-command-buffer graph must reproduce the CPU reference on a gated,
    /// sandwich-normed, SWA + NoPE model, across prefill -> decode -> verify_draft -> truncate_seq.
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
        assert!(gpu.decoder.is_some(), "dense glimmer model must use the resident GPU graph");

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
        // Roll back (speculative-decoding style) and verify a multi-token draft in one GPU pass.
        cpu.truncate_seq(1, 4);
        gpu.truncate_seq(1, 4);
        let c_ver = cpu.verify_draft(1, 4, &[7, 2, 9], &[0]).unwrap();
        let g_ver = gpu.verify_draft(1, 4, &[7, 2, 9], &[0]).unwrap();
        assert_eq!(c_ver.len(), 3);
        assert_eq!(g_ver.len(), 3);
        for i in 0..3 {
            close(&c_ver[i], &g_ver[i], &format!("verify_draft row {i}"));
        }
        let c = cpu.forward(&[item(vec![3], 7)]).unwrap();
        let g = gpu.forward(&[item(vec![3], 7)]).unwrap();
        close(&c[0], &g[0], "decode after verify_draft");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Qwen3.5 (Gated DeltaNet + packed-gate attention + MoE with a scalar-gated shared expert)
    /// must run in the resident graph and match the CPU reference across prefill, decode, a
    /// verify pass, rollback inside the verified window (checkpoint restore), and rollback past
    /// it (token replay).
    #[test]
    fn resident_decode_matches_cpu_for_qwen35_deltanet_verify_and_rollback() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let path = crate::cpu::tests::build_synthetic_qwen35_gguf(32, "gpu");
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.accel.enabled, "load-time self-check must agree with the CPU");
        assert!(gpu.decoder.is_some(), "qwen35 must use the resident GPU graph");
        assert!(gpu.decoder.as_ref().unwrap().has_gpu_only_state());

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
        let c = cpu.forward(&[item(vec![1, 3, 5, 7], 0)]).unwrap();
        let g = gpu.forward(&[item(vec![1, 3, 5, 7], 0)]).unwrap();
        close(&c[0], &g[0], "prefill");
        for (pos, tok) in (4usize..).zip([2u32, 4, 6, 8, 10, 1]) {
            let c = cpu.forward(&[item(vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(vec![tok], pos)]).unwrap();
            close(&c[0], &g[0], &format!("decode pos {pos}"));
        }
        let c_ver = cpu.verify_draft(1, 10, &[7, 2, 9], &[0]).unwrap();
        let g_ver = gpu.verify_draft(1, 10, &[7, 2, 9], &[0]).unwrap();
        for i in 0..3 {
            close(&c_ver[i], &g_ver[i], &format!("verify_draft row {i}"));
        }
        // Accept one draft token: the GPU restores the checkpoint after token 11.
        cpu.truncate_seq(1, 11);
        gpu.truncate_seq(1, 11);
        let c = cpu.forward(&[item(vec![3], 11)]).unwrap();
        let g = gpu.forward(&[item(vec![3], 11)]).unwrap();
        close(&c[0], &g[0], "decode after checkpoint rollback");
        // Roll back past the verified window: the GPU replays its recorded tokens.
        cpu.truncate_seq(1, 5);
        gpu.truncate_seq(1, 5);
        let c = cpu.forward(&[item(vec![9, 4], 5)]).unwrap();
        let g = gpu.forward(&[item(vec![9, 4], 5)]).unwrap();
        close(&c[0], &g[0], "prefill after replay rollback");
        assert!(gpu.decoder.is_some(), "resident graph must still be active");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// The resident graph pairs value heads with key heads tiled (`v % nk`), as llama.cpp's GGUF layout requires
    /// (see `cpu::tests::qwen35_value_heads_pair_with_key_heads_tiled`): the GPU on a `nk = 2 < nv = 4` model must match
    /// the CPU on the same model with key heads repeated to `nk == nv`, across prefill and decode.
    #[test]
    fn resident_qwen35_pairs_value_heads_with_key_heads_tiled() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        // `qwen3next` repeat-interleaves its key heads (grouped), `qwen35moe` tiles them.
        for arch in ["qwen35moe", "qwen3next"] {
            resident_value_heads_pair_with_key_heads(arch);
        }
    }

    fn resident_value_heads_pair_with_key_heads(arch: &str) {
        let path = crate::cpu::tests::build_synthetic_qwen35_gguf_arch(32, &format!("gpu-{arch}"), false, arch);
        let ref_path = crate::cpu::tests::build_synthetic_qwen35_gguf_arch(32, &format!("gpu-{arch}-ref"), true, arch);
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&ref_path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.decoder.is_some(), "qwen35 must use the resident GPU graph");
        let item = |tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq: 1,
            tokens,
            start_pos,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let c = cpu.forward(&[item(vec![1, 3, 5, 7], 0)]).unwrap();
        let g = gpu.forward(&[item(vec![1, 3, 5, 7], 0)]).unwrap();
        let (cos, top) = logits_agree(&c[0], &g[0]);
        assert!(cos >= 0.9999 && top, "{arch} prefill: cosine {cos}");
        for (pos, tok) in (4usize..).zip([2u32, 9, 4]) {
            let c = cpu.forward(&[item(vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(vec![tok], pos)]).unwrap();
            let (cos, top) = logits_agree(&c[0], &g[0]);
            assert!(cos >= 0.9999 && top, "{arch} decode pos {pos}: cosine {cos}");
        }
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
        std::fs::remove_dir_all(ref_path.parent().unwrap()).ok();
    }

    /// Gemma 4 (PLE, per-layer head dim, shared-KV tail, sliding window) on the per-op GPU path must match the CPU
    /// reference across prefill and decode.
    #[test]
    fn gemma4_per_op_gpu_matches_cpu() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let path = crate::cpu::gemma4_test::build_synthetic_gemma4_gguf("gpu");
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.accel.enabled, "load-time self-check must agree with the CPU");
        let item = |tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq: 1,
            tokens,
            start_pos,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let c = cpu.forward(&[item(vec![1, 4, 7, 2, 9], 0)]).unwrap();
        let g = gpu.forward(&[item(vec![1, 4, 7, 2, 9], 0)]).unwrap();
        let (cos, top) = logits_agree(&c[0], &g[0]);
        assert!(cos >= 0.9999 && top, "prefill: cosine {cos}");
        for (pos, tok) in (5usize..).zip([3u32, 8, 0, 11]) {
            let c = cpu.forward(&[item(vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(vec![tok], pos)]).unwrap();
            let (cos, top) = logits_agree(&c[0], &g[0]);
            assert!(cos >= 0.9999 && top, "decode pos {pos}: cosine {cos}");
        }
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Nemotron-H under shrinking VRAM budgets (experts spill to the CPU tier): every budget that still
    /// loads must match the CPU reference.
    #[test]
    fn nemotron_h_matches_cpu_under_small_vram_budgets() {
        if crate::device::probe_adapters().is_empty() || crate::file_views::forced_on() {
            return;
        }
        let path = crate::cpu::nemotron_h_test::build_synthetic_nemotron_h_gguf("gpu-small", false, false);
        let big = TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let item = |tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq: 1,
            tokens,
            start_pos,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let mut ran = 0;
        for kib in [260usize, 200, 150, 110, 80] {
            let small = TieredBudget { vram_bytes: (kib * 1024) as u64, ..big };
            let Ok(mut gpu) = WgpuBackend::load(&path, small, None) else { continue };
            let mut cpu = CpuGgufBackend::load(&path, big).unwrap();
            let c = cpu.forward(&[item(vec![1, 3, 5, 7], 0)]).unwrap();
            let g = gpu.forward(&[item(vec![1, 3, 5, 7], 0)]).unwrap();
            let (cos, _) = logits_agree(&c[0], &g[0]);
            assert!(cos >= 0.9999, "budget {kib} KiB prefill: cosine {cos}");
            for (pos, tok) in (4usize..).zip([2u32, 6, 9]) {
                let c = cpu.forward(&[item(vec![tok], pos)]).unwrap();
                let g = gpu.forward(&[item(vec![tok], pos)]).unwrap();
                let (cos, _) = logits_agree(&c[0], &g[0]);
                assert!(cos >= 0.9999, "budget {kib} KiB decode pos {pos}: cosine {cos}");
            }
            eprintln!("nemotron small budget {kib} KiB ok (resident graph: {})", gpu.decoder.is_some());
            ran += 1;
        }
        assert!(ran > 0, "no budget loaded");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Nemotron-H (Mamba-2 + NoPE attention + ungated relu^2 MoE with a shared expert) must run in the
    /// resident graph with GPU-only SSM state and match the CPU reference across prefill, decode,
    /// verify, checkpoint rollback and replay rollback, for f32 and legacy-quant (Q4_1/Q5_0/Q5_1) weights.
    #[test]
    fn resident_decode_matches_cpu_for_nemotron_h_mamba2_verify_and_rollback() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        for quant in [false, true] {
            let path = crate::cpu::nemotron_h_test::build_synthetic_nemotron_h_gguf("gpu", quant, false);
            let budget =
                TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
            let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
            let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
            assert!(gpu.accel.enabled, "load-time self-check must agree with the CPU (quant={quant})");
            assert!(gpu.resident_decode_active(), "nemotron_h must use the resident GPU graph (quant={quant})");
            if let Some(d) = gpu.decoder.as_ref() {
                assert!(d.has_gpu_only_state());
            }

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
                // The quantized CPU path rounds activations to Q8 (the GPU keeps them in f32; both match
                // llama.cpp at cosine >= 0.99999), which can flip a near-tied expert, so compare loosely.
                if quant {
                    let (cos, top3) = logits_agree(a, b);
                    assert!(cos >= 0.99 && top3, "{what} (quant=true): cosine {cos}");
                } else {
                    let scale = a.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
                    for (x, y) in a.iter().zip(b) {
                        assert!((x - y).abs() <= 3e-3 * scale, "{what}: cpu={x} gpu={y}");
                    }
                }
            };
            let c = cpu.forward(&[item(vec![1, 3, 5, 7], 0)]).unwrap();
            let g = gpu.forward(&[item(vec![1, 3, 5, 7], 0)]).unwrap();
            close(&c[0], &g[0], "prefill");
            let dispatches = |gpu: &WgpuBackend| {
                gpu.decoder.as_ref().map_or(0, |d| d.last_dispatches.load(std::sync::atomic::Ordering::Relaxed))
            };
            eprintln!(
                "nemotron_h synthetic (6 layers M E * E M E) quant={quant}: prefill m=4 dispatches {}",
                dispatches(&gpu)
            );
            for (pos, tok) in (4usize..).zip([2u32, 4, 6, 8, 10, 1]) {
                let c = cpu.forward(&[item(vec![tok], pos)]).unwrap();
                let g = gpu.forward(&[item(vec![tok], pos)]).unwrap();
                if pos == 4 {
                    eprintln!("nemotron_h synthetic quant={quant}: decode m=1 dispatches/token {}", dispatches(&gpu));
                }
                close(&c[0], &g[0], &format!("decode pos {pos}"));
            }
            let c_ver = cpu.verify_draft(1, 10, &[7, 2, 9], &[0]).unwrap();
            let g_ver = gpu.verify_draft(1, 10, &[7, 2, 9], &[0]).unwrap();
            for i in 0..3 {
                close(&c_ver[i], &g_ver[i], &format!("verify_draft row {i}"));
            }
            cpu.truncate_seq(1, 11);
            gpu.truncate_seq(1, 11);
            let c = cpu.forward(&[item(vec![3], 11)]).unwrap();
            let g = gpu.forward(&[item(vec![3], 11)]).unwrap();
            close(&c[0], &g[0], "decode after checkpoint rollback");
            cpu.truncate_seq(1, 5);
            gpu.truncate_seq(1, 5);
            let c = cpu.forward(&[item(vec![9, 4], 5)]).unwrap();
            let g = gpu.forward(&[item(vec![9, 4], 5)]).unwrap();
            close(&c[0], &g[0], "prefill after replay rollback");
            assert!(gpu.resident_decode_active(), "resident graph must still be active");
            std::fs::remove_dir_all(path.parent().unwrap()).ok();
        }
    }

    /// Dory2.0 (Gated DeltaProduct + NoPE attention + squared-ReLU MLP, looped recurrent block with loop
    /// conditioning) in the resident graph: GPU-only per-loop state, one submit per token over all `K` loops. Must match
    /// the CPU reference across prefill, decode, verify, checkpoint rollback and replay rollback at every loop count,
    /// for f32 and NVFP4 (+ `.scale`) / BF16 weights, with per-loop and last-loop KV caches.
    #[test]
    fn resident_decode_matches_cpu_for_dory2_all_loop_counts_verify_and_rollback() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        for (quant, last_loop) in [(false, false), (true, false), (false, true)] {
            let path = crate::cpu::dory2_test::build_synthetic_dory2_gguf("gpu", quant, last_loop);
            let budget =
                TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
            for k in 1..=4u32 {
                let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
                let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
                assert!(gpu.accel.enabled, "load-time self-check must agree with the CPU (quant={quant})");
                assert!(
                    gpu.decoder.is_some(),
                    "dory2 must use the resident GPU graph (quant={quant}, K={k}): {} / {}",
                    crate::gpu_decode::reject_reason(),
                    gpu.gpu_note
                );
                assert!(gpu.decoder.as_ref().unwrap().has_gpu_only_state());
                cpu.dory_set_seq_loops(1, k as usize);
                Backend::set_seq_loops(&mut gpu, 1, k);
                let what = |w: &str| format!("{w} (quant={quant}, last_loop={last_loop}, K={k})");
                let close = |a: &[f32], b: &[f32], w: &str| {
                    assert_eq!(a.len(), b.len());
                    if quant {
                        let (cos, top3) = logits_agree(a, b);
                        assert!(cos >= 0.99 && top3, "{}: cosine {cos}", what(w));
                    } else {
                        let scale = a.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
                        for (x, y) in a.iter().zip(b) {
                            assert!((x - y).abs() <= 3e-3 * scale, "{}: cpu={x} gpu={y}", what(w));
                        }
                    }
                };
                let item = crate::cpu::dory2_test::item;
                let c = cpu.forward(&[item(1, vec![1, 3, 5, 7], 0)]).unwrap();
                let g = gpu.forward(&[item(1, vec![1, 3, 5, 7], 0)]).unwrap();
                close(&c[0], &g[0], "prefill");
                // A longer prompt takes the GEMM (>= 8 rows) kernels of the quantized weights.
                let long: Vec<u32> = (0..13u32).map(|i| (i * 5 + 2) % 23 + 1).collect();
                let c = cpu.forward(&[item(2, long.clone(), 0)]).unwrap();
                let g = gpu.forward(&[item(2, long, 0)]).unwrap();
                close(&c[0], &g[0], "13-token prefill (GEMM rows)");
                for (pos, tok) in (4usize..).zip([2u32, 4, 6, 8, 10, 1]) {
                    let c = cpu.forward(&[item(1, vec![tok], pos)]).unwrap();
                    let g = gpu.forward(&[item(1, vec![tok], pos)]).unwrap();
                    close(&c[0], &g[0], &format!("decode pos {pos}"));
                }
                let c_ver = cpu.verify_draft(1, 10, &[7, 2, 9], &[0]).unwrap();
                let g_ver = gpu.verify_draft(1, 10, &[7, 2, 9], &[0]).unwrap();
                for i in 0..3 {
                    close(&c_ver[i], &g_ver[i], &format!("verify_draft row {i}"));
                }
                cpu.truncate_seq(1, 11);
                gpu.truncate_seq(1, 11);
                let c = cpu.forward(&[item(1, vec![3], 11)]).unwrap();
                let g = gpu.forward(&[item(1, vec![3], 11)]).unwrap();
                close(&c[0], &g[0], "decode after checkpoint rollback");
                cpu.truncate_seq(1, 5);
                gpu.truncate_seq(1, 5);
                let c = cpu.forward(&[item(1, vec![9, 4], 5)]).unwrap();
                let g = gpu.forward(&[item(1, vec![9, 4], 5)]).unwrap();
                close(&c[0], &g[0], "prefill after replay rollback");
                assert!(gpu.decoder.is_some(), "resident graph must still be active: {}", gpu.gpu_note);
            }
            std::fs::remove_dir_all(path.parent().unwrap()).ok();
        }
    }

    /// Dory2.0 `loop_draft` self-speculation on the resident graph: a 1-loop draft sequence (own state, rolled
    /// back by a GPU state copy) proposes tokens, the K-loop target verifies them in one pass, and the emitted
    /// tokens equal plain greedy decoding on the CPU reference.
    #[test]
    fn dory2_loop_draft_is_lossless_and_uses_resident_graph() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let path = crate::cpu::dory2_test::build_synthetic_dory2_gguf("loop-draft", false, false);
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let item = crate::cpu::dory2_test::item;
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
        let prompt = vec![1u32, 3, 5, 7];
        let total = 18usize;

        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        cpu.dory_set_seq_loops(1, 3);
        let mut plain = prompt.clone();
        plain.push(argmax(&cpu.forward(&[item(1, prompt.clone(), 0)]).unwrap()[0]));
        while plain.len() < total {
            let pos = plain.len() - 1;
            let last = *plain.last().unwrap();
            plain.push(argmax(&cpu.forward(&[item(1, vec![last], pos)]).unwrap()[0]));
        }

        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.decoder.is_some(), "dory2 must use the resident GPU graph: {}", gpu.gpu_note);
        Backend::set_seq_loops(&mut gpu, 1, 3);
        gpu.set_loop_draft(true);
        assert!(gpu.loop_draft.is_some());
        let mut spec = prompt.clone();
        spec.push(argmax(&gpu.forward(&[item(1, prompt.clone(), 0)]).unwrap()[0]));
        let (mut proposed, mut accepted_total) = (0usize, 0usize);
        while spec.len() < total {
            let k = 3usize.min(total - spec.len());
            let draft = gpu.propose_draft(1, &spec, k).unwrap();
            assert!(!draft.is_empty(), "loop draft must propose tokens");
            let anchor = spec.len() - 1;
            let mut verify_in = vec![*spec.last().unwrap()];
            verify_in.extend_from_slice(&draft);
            let target_ids = gpu.verify_draft_greedy(1, anchor, &verify_in, &[]).unwrap();
            let (accepted, emitted) = tllm_core::spec::greedy_verify(&draft, &target_ids);
            proposed += draft.len();
            accepted_total += accepted;
            gpu.truncate_seq(1, anchor + 1 + accepted);
            for t in emitted {
                if spec.len() < total {
                    spec.push(t);
                }
            }
        }
        assert_eq!(
            spec, plain,
            "loop_draft speculation must be lossless (proposed {proposed}, accepted {accepted_total})"
        );
        assert!(gpu.decoder.is_some(), "resident graph must still be active: {}", gpu.gpu_note);
        gpu.release(1);
        assert!(gpu.loop_draft.as_ref().is_some_and(HashMap::is_empty));
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// A prompt much longer than one prefill chunk takes the chunked SSD scan on the GPU (the
    /// per-token scan only serves short chunks and checkpointed verify); it must match the CPU.
    #[test]
    fn nemotron_h_long_prefill_matches_cpu_with_chunked_ssd_scan() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let path = crate::cpu::nemotron_h_test::build_synthetic_nemotron_h_gguf("gpu-long", false, false);
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.resident_decode_active(), "nemotron_h must use the resident GPU graph");
        let item = |tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq: 1,
            tokens,
            start_pos,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        for (n, label) in [(23usize, "below the chunked threshold"), (131, "one chunk + 3"), (300, "multi-chunk")] {
            let prompt: Vec<u32> = (0..n as u32).map(|i| (i * 7 + 3) % 11 + 1).collect();
            let c = cpu.forward(&[item(prompt.clone(), 0)]).unwrap();
            let g = gpu.forward(&[item(prompt.clone(), 0)]).unwrap();
            let scale = c[0].iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            for (x, y) in c[0].iter().zip(&g[0]) {
                assert!((x - y).abs() <= 3e-3 * scale, "{label} ({n} tokens): cpu={x} gpu={y}");
            }
            // The state carried out of the chunked scan keeps decoding right.
            let c = cpu.forward(&[item(vec![5], n)]).unwrap();
            let g = gpu.forward(&[item(vec![5], n)]).unwrap();
            let scale = c[0].iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            for (x, y) in c[0].iter().zip(&g[0]) {
                assert!((x - y).abs() <= 3e-3 * scale, "{label} decode after {n}: cpu={x} gpu={y}");
            }
            cpu.free_seq(1);
            gpu.free_seq(1);
        }
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Prefill throughput of a real Nemotron-H GGUF (`TLLM_BENCH_NEMH_GGUF`): `cargo test --release -p
    /// tllm-wgpu bench_nemotron_prefill -- --ignored --nocapture`; set `TLLM_WGPU_SSD_CHUNK=0` for the
    /// per-token scan.
    #[test]
    #[ignore]
    fn bench_nemotron_prefill() {
        let Some(path) = std::env::var_os("TLLM_BENCH_NEMH_GGUF").map(std::path::PathBuf::from) else {
            return;
        };
        let budget = TieredBudget {
            vram_bytes: 44 * 1024 * 1024 * 1024,
            ram_bytes: 32 * 1024 * 1024 * 1024,
            allow_mmap_stream: true,
        };
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        eprintln!("path: {}", gpu.path_name());
        let item = |seq: u64, tokens: Vec<u32>| ForwardItem {
            seq,
            tokens,
            start_pos: 0,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let toks =
            |n: usize| -> Vec<u32> { (0..n as u32).map(|i| (i.wrapping_mul(2654435761) >> 8) % 20000 + 10).collect() };
        gpu.forward(&[item(1, toks(256))]).unwrap();
        gpu.free_seq(1);
        let sizes: &[usize] = if std::env::var_os("TLLM_BENCH_SKIP4096").is_some() { &[512] } else { &[512, 4096] };
        for &n in sizes {
            let t = std::time::Instant::now();
            gpu.forward(&[item(2, toks(n))]).unwrap();
            let dt = t.elapsed().as_secs_f64();
            eprintln!("PREFILL {n} tokens: {dt:.3} s = {:.1} tok/s", n as f64 / dt);
            gpu.free_seq(2);
        }
    }

    /// The Inkling-2 resident graph (depth mixes, looped core with control gates, dynamic short convs,
    /// relative-bias sink attention, sigmoid-routed SiTU-GLU MoE) must reproduce the CPU reference across
    /// prefill -> decode -> verify_draft -> truncate_seq -> decode, with all experts resident and with
    /// MoE layers split between GPU and CPU experts.
    #[test]
    fn inkling_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
        inkling_graph_parity(crate::cpu::build_synthetic_inkling2_loop_gguf("gpu"), false);
    }

    /// The same parity on a (forced) unified-memory adapter whose budget is smaller than the model: the dense
    /// trunk is resident, the experts stream through the GPU arena with the predictor, nothing runs on the CPU.
    #[test]
    fn inkling_uma_over_budget_streams_experts_through_the_arena_with_cpu_parity() {
        inkling_graph_parity(crate::cpu::build_synthetic_inkling2_loop_gguf("gpu-uma"), true);
    }

    /// Deep `truncate_seq` on the Inkling graph after many plain decode steps (whose conv state lives only in the
    /// GPU snapshot ring / sparse checkpoints) must reproduce a fresh run of the same prefix: rolling back past the
    /// ring replays the stored tokens (from a checkpoint or position 0) instead of restoring stale host state.
    #[test]
    fn inkling_deep_truncate_after_long_decode_matches_fresh_run() {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("inkling deep truncate test SKIPPED: no wgpu adapter");
            return;
        }
        let path = crate::cpu::build_synthetic_inkling2_loop_gguf("gpu-deep");
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.inkling_decode_active());
        let item = |seq: u64, tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let tok = |i: usize| ((i * 7 + 3) % 14 + 1) as u32;
        let total = 150usize;
        let all: Vec<u32> = (0..total).map(tok).collect();
        gpu.forward(&[item(1, all[..6].to_vec(), 0)]).unwrap();
        for (i, &t) in all.iter().enumerate().skip(6) {
            gpu.forward(&[item(1, vec![t], i)]).unwrap();
        }
        // 30 back (outside the 16-entry ring, before the first checkpoint) and 50 back (replays from a checkpoint).
        for (case, cut) in [(0u64, total - 30), (1, total - 50)] {
            // Fresh run of the same prefix on its own sequence.
            let fresh = 100 + case;
            gpu.forward(&[item(fresh, all[..6].to_vec(), 0)]).unwrap();
            for (i, &t) in all[..cut].iter().enumerate().skip(6) {
                gpu.forward(&[item(fresh, vec![t], i)]).unwrap();
            }
            gpu.truncate_seq(1, cut);
            let next: Vec<u32> = (0..5).map(|i| tok(cut * 3 + i * 5)).collect();
            for (j, &t) in next.iter().enumerate() {
                let a = gpu.forward(&[item(1, vec![t], cut + j)]).unwrap().remove(0);
                let b = gpu.forward(&[item(fresh, vec![t], cut + j)]).unwrap().remove(0);
                let (cos, _) = logits_agree(&a, &b);
                let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
                assert!(cos >= 0.99999, "case {case} step {j}: cosine {cos}");
                assert_eq!(am(&a), am(&b), "case {case} step {j}: argmax");
                for (x, y) in a.iter().zip(&b) {
                    assert!((x - y).abs() < 1e-3, "case {case} step {j}: logit {x} vs {y}");
                }
            }
            // Rebuild the long history for the next case (the rolled-back sequence now holds the new branch).
            gpu.truncate_seq(1, cut);
            for (i, &t) in all.iter().enumerate().skip(cut) {
                gpu.forward(&[item(1, vec![t], i)]).unwrap();
            }
        }
        assert!(gpu.inkling_decode_active(), "graph must stay active (no fallback)");
    }

    #[test]
    fn inkling_nvfp4_uma_over_budget_streams_experts_through_the_arena_with_cpu_parity() {
        inkling_graph_parity(crate::cpu::build_synthetic_inkling2_nvfp4_gguf("gpu-uma-nvfp4"), true);
    }

    /// The same Inkling-2 graph parity with NVFP4 (ggml id 40) routed experts carrying per-expert `.scale`
    /// tensors, resident and split between GPU slots and CPU experts (the arena copies the scale tail).
    #[test]
    fn inkling_nvfp4_experts_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
        let path = crate::cpu::build_synthetic_inkling2_nvfp4_gguf("gpu-nvfp4");
        let g = tllm_gguf::Gguf::open(&path).unwrap();
        assert_eq!(g.tensor("blk.1.ffn_down_exps.weight").unwrap().ty, GgmlType::NVFP4);
        assert!(g.tensor("blk.1.ffn_gate_up_exps.scale").is_ok());
        drop(g);
        inkling_graph_parity(path, false);
    }

    /// Pre-select budget sizes (in KiB) that produce distinct partially resident MoE layers using
    /// CPU-only `plan_tiered_placement`, avoiding dozens of full WGSL shader recompilations during tests.
    fn split_budget_candidates(
        path: &Path,
        budget: TieredBudget,
        uma: bool,
        kibs: impl IntoIterator<Item = usize>,
    ) -> Vec<usize> {
        let gguf = tllm_gguf::Gguf::open(path).unwrap();
        let cfg = crate::config::DesktopModelConfig::from_gguf(&gguf).unwrap();
        let exp_tensors: Vec<(String, usize, usize)> = gguf
            .tensors
            .iter()
            .filter(|t| t.name.contains("_exps") && t.dims.len() >= 3 && t.name.ends_with(".weight"))
            .map(|t| (t.name.clone(), layer_of_tensor(&t.name), t.dims[2] as usize))
            .collect();
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut out = Vec::new();
        for kib in kibs {
            let raw = (kib * 1024) as u64;
            let vram_bytes = if uma { raw.saturating_sub(crate::uma_mem::headroom_bytes(raw)) } else { raw };
            let Ok(plan) = plan_tiered_placement(&gguf, &cfg, TieredBudget { vram_bytes, ..budget }, 128 << 20) else {
                continue;
            };
            let split_min = exp_tensors
                .iter()
                .filter_map(|(n, l, total)| {
                    let hot = plan.vram_experts_for(n, *l);
                    (hot < *total).then_some(hot)
                })
                .min();
            if let Some(min_hot) = split_min {
                if seen.insert(min_hot) {
                    out.push(kib);
                }
            }
        }
        out
    }

    fn inkling_graph_parity(path: std::path::PathBuf, uma: bool) {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("inkling resident graph test SKIPPED: no wgpu adapter");
            return;
        }
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let item = |seq: u64, tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let agree = |c: &[f32], g: &[f32], what: &str| {
            assert_eq!(c.len(), g.len(), "{what}: logits length");
            let (cos, _) = logits_agree(c, g);
            let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
            assert!(cos >= 0.999, "{what}: cosine {cos}");
            assert_eq!(am(c), am(g), "{what}: argmax");
        };
        let load_gpu = |gpu_budget: TieredBudget| {
            if uma {
                crate::uma_mem::with_uma(Some(gpu_budget.vram_bytes), || WgpuBackend::load(&path, gpu_budget, None))
            } else {
                WgpuBackend::load(&path, gpu_budget, None)
            }
        };
        let run_case = |gpu_budget: TieredBudget, seq: u64, label: &str| {
            let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
            let mut gpu = load_gpu(gpu_budget).unwrap();
            assert!(gpu.inkling_decode_active(), "{label}: Inkling GPU graph must be active");
            let prompt = vec![1u32, 3, 5, 7, 2, 4];
            let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
            let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
            agree(&c[0], &g[0], &format!("{label} prefill"));
            let mut pos = prompt.len();
            for tok in [6u32, 8, 10, 9, 11, 3] {
                let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
                let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
                agree(&c[0], &g[0], &format!("{label} decode pos {pos}"));
                pos += 1;
            }
            // Speculative verify of 3 tokens, then accept 1 and roll back.
            let c_ver = cpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
            let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
            assert_eq!(g_ver.len(), 3);
            for i in 0..3 {
                agree(&c_ver[i], &g_ver[i], &format!("{label} verify row {i}"));
            }
            pos += 1;
            cpu.truncate_seq(seq, pos);
            gpu.truncate_seq(seq, pos);
            for tok in [4u32, 12, 13] {
                let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
                let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
                agree(&c[0], &g[0], &format!("{label} decode after truncate pos {pos}"));
                pos += 1;
            }
            // Roll back further into earlier decode history and re-decode; also a multi-token chunk.
            cpu.truncate_seq(seq, 9);
            gpu.truncate_seq(seq, 9);
            let c = cpu.forward(&[item(seq, vec![2, 14, 1], 9)]).unwrap();
            let g = gpu.forward(&[item(seq, vec![2, 14, 1], 9)]).unwrap();
            agree(&c[0], &g[0], &format!("{label} chunk after deep truncate"));
            let c = cpu.forward(&[item(seq, vec![7], 12)]).unwrap();
            let g = gpu.forward(&[item(seq, vec![7], 12)]).unwrap();
            agree(&c[0], &g[0], &format!("{label} decode after chunk"));
            assert!(gpu.inkling_decode_active(), "{label}: graph must stay active (no fallback)");
            // GPU sampling through the Inkling graph: greedy returns 4 bytes, sampled rows return
            // candidates, and rows the reduction cannot serve return the full row (all equal to the
            // plain full-logits step of an identical sequence).
            assert!(gpu.device_sampling(), "{label}: Inkling graph must offer device sampling");
            let prompt = vec![1u32, 3, 5, 7, 2, 4];
            let (sa, sb, sc, sd, se) = (seq + 500, seq + 501, seq + 502, seq + 503, seq + 504);
            for sq in [sa, sb, sc, sd, se] {
                gpu.forward(&[item(sq, prompt.clone(), 0)]).unwrap();
            }
            let step = |sq: u64| item(sq, vec![6], prompt.len());
            let want = gpu.forward(&[step(sa)]).unwrap().remove(0);
            let top = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let out = gpu.forward_step_sampled(&[step(sb)], &[true], &[None]).unwrap();
            let StepOutput::Logits(StepLogits::GreedyToken(t)) = &out[0] else { panic!("{label} greedy: {out:?}") };
            assert!(want[*t as usize] >= top - 1e-4, "{label}: GPU argmax {t} is not the full-logits argmax");
            let sp = tllm_core::sampler::SamplingParams { temperature: 0.8, top_k: 5, ..Default::default() };
            let ds = DeviceSampling::for_params(&sp, &mut tllm_core::sampler::Rng::new(5)).unwrap();
            let out = gpu.forward_step_sampled(&[step(sc)], &[false], &[Some(ds)]).unwrap();
            let StepOutput::Candidates(c) = &out[0] else { panic!("{label} sampled: {out:?}") };
            assert_eq!(c.vocab as usize, want.len(), "{label}: candidate vocab");
            for (id, l) in c.ids.iter().zip(&c.logits) {
                assert!(
                    (want[*id as usize] - l).abs() < 1e-4,
                    "{label}: candidate {id}: {l} vs {}",
                    want[*id as usize]
                );
            }
            assert!(c.logits.windows(2).all(|w| w[0] >= w[1]), "{label}: candidates must be sorted best first");
            assert!((c.max - top).abs() < 1e-4);
            let sp = tllm_core::sampler::SamplingParams { top_logprobs: 200, logprobs: true, ..Default::default() };
            if let Some(ds_lp) = DeviceSampling::for_params(&sp, &mut tllm_core::sampler::Rng::new(6)) {
                let out = gpu.forward_step_sampled(&[step(sd)], &[false], &[Some(ds_lp)]).unwrap();
                let StepOutput::Logits(StepLogits::Full(row)) = &out[0] else { panic!("{label} logprobs: {out:?}") };
                assert_eq!(row.len(), want.len());
                for (a, b) in row.iter().zip(&want) {
                    assert!((a - b).abs() < 1e-4, "{label}: fallback logits differ: {a} vs {b}");
                }
            }
            let out = gpu.forward_step_sampled(&[step(se)], &[false], &[None]).unwrap();
            let StepOutput::Logits(StepLogits::Full(row)) = &out[0] else { panic!("{label} full: {out:?}") };
            for (a, b) in row.iter().zip(&want) {
                assert!((a - b).abs() < 1e-4, "{label}: full-path logits differ: {a} vs {b}");
            }
            for sq in [sa, sb, sc, sd, se] {
                gpu.free_seq(sq);
            }
            gpu
        };
        if !uma {
            let full = run_case(budget, 1, "resident");
            assert_eq!(full.ink_decoder.as_ref().unwrap().moe_split_stats().0, 0, "all experts should be resident");
        }

        // With file views every expert is resident whatever the budget: nothing to shrink.
        if crate::file_views::forced_on() {
            return;
        }
        // Model larger than VRAM: shrink the budget until MoE layers are only partially resident. The
        // GPU-only policy runs every expert on the GPU (copy-and-wait, waves): nothing on the CPU.
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let target = if uma { 2 } else { 3 };
        for kib in split_budget_candidates(&path, budget, uma, (100..900usize).rev().step_by(4)) {
            if seen.len() >= target {
                break;
            }
            let small = TieredBudget { vram_bytes: (kib * 1024) as u64, ..budget };
            let Ok(probe) = load_gpu(small) else { continue };
            let Some(dec) = probe.ink_decoder.as_ref() else { continue };
            let (n_split, min_hot) = dec.moe_split_stats();
            if n_split == 0 || !seen.insert(min_hot) {
                continue;
            }
            drop(probe);
            let g = run_case(small, 20 + kib as u64, &format!("split(hot={min_hot})"));
            let a = g.ink_decoder.as_ref().unwrap().expert_arena_stats();
            assert!(a.pred_needed > 0 && a.pred_hits <= a.pred_needed, "hot={min_hot}: prediction stats {a:?}");
            assert!(a.pred_prefetch > 0, "hot={min_hot}: no read-ahead started: {a:?}");
            assert_eq!((a.cpu, a.cpu_layers), (0, 0), "hot={min_hot}: GPU-only policy computed on the CPU: {a:?}");
            assert!(a.loads > 0, "hot={min_hot}: no expert was copied into VRAM: {a:?}");
            if uma {
                assert!(g.uma_streamed, "hot={min_hot}: the UMA planner must have chosen the streamed plan");
                let r = g.residency_report();
                assert!(
                    r["plan"].as_str().unwrap().starts_with("experts streamed (arena"),
                    "hot={min_hot}: report {r}"
                );
                assert_eq!(r["cpu_experts"].as_u64(), Some(0));
                assert_eq!(r["cpu_layers"].as_u64(), Some(0));
            }
        }
        assert!(!seen.is_empty(), "no budget produced a partially resident Inkling MoE layer");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// A dense model larger than the VRAM budget: the layers that do not fit stream through the GPU
    /// staging ring (no CPU matmul), the output matches the CPU reference, and the counters show
    /// uploads with zero CPU-computed layers or experts.
    #[test]
    fn dense_layers_over_the_vram_budget_stream_through_the_gpu_ring_with_cpu_parity() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let path = crate::cpu::dory2_test::build_synthetic_dory2_gguf("stream", false, false);
        let big = TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let item = crate::cpu::dory2_test::item;
        let mut tested = 0;
        for kib in [2000usize, 1200, 800, 600, 400, 300, 200, 150, 100, 75, 50, 35, 25, 15, 10, 6, 4] {
            if tested >= 2 {
                break;
            }
            let small = TieredBudget { vram_bytes: (kib * 1024) as u64, ..big };
            let Ok(mut gpu) = WgpuBackend::load(&path, small, None) else { continue };
            if gpu.accel.stream.is_none() || gpu.decoder.is_none() {
                eprintln!(
                    "stream test {kib} KiB: ring={} graph={} reason={} note={} gpu_weights={}",
                    gpu.accel.stream.is_some(),
                    gpu.decoder.is_some(),
                    crate::gpu_decode::reject_reason(),
                    gpu.gpu_note,
                    gpu.accel.weights.len()
                );
                continue;
            }
            let mut cpu = CpuGgufBackend::load(&path, big).unwrap();
            cpu.dory_set_seq_loops(1, 2);
            Backend::set_seq_loops(&mut gpu, 1, 2);
            let close = |a: &[f32], b: &[f32], w: &str| {
                let scale = a.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() <= 3e-3 * scale, "streamed ({kib} KiB) {w}: cpu={x} gpu={y}");
                }
            };
            let c = cpu.forward(&[item(1, vec![1, 3, 5, 7], 0)]).unwrap();
            let g = gpu.forward(&[item(1, vec![1, 3, 5, 7], 0)]).unwrap();
            close(&c[0], &g[0], "prefill");
            for (pos, tok) in (4..).zip([9u32, 2, 14, 6, 11]) {
                let c = cpu.forward(&[item(1, vec![tok], pos)]).unwrap();
                let g = gpu.forward(&[item(1, vec![tok], pos)]).unwrap();
                close(&c[0], &g[0], &format!("decode {pos}"));
            }
            assert!(gpu.resident_decode_active(), "streamed layers must keep the resident graph");
            let st = gpu.accel.stream.as_ref().unwrap().stats();
            assert!(st.uploads > 0 && st.bytes > 0, "no layer was streamed: {st:?}");
            let a = gpu.decoder.as_ref().unwrap().expert_arena_stats();
            assert_eq!((a.cpu, a.cpu_layers), (0, 0), "CPU computed experts/layers: {a:?}");
            let rep = gpu.residency_report();
            assert_eq!(rep["cpu_dense_layers"], 0);
            assert!(rep["stream_layers"].as_u64().unwrap() > 0, "{rep}");
            tested += 1;
        }
        assert!(tested > 0, "no budget made the dense model stream through the ring");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Ripple-65B on the resident GPU graph: value residual, clamped SwiGLU, NoPE global layers, NEOX RoPE on the
    /// SWA layers, embedding scale. Prefill and token-by-token decode (across the sliding window) must match the
    /// naive reference forward, for F32 and Q8_0 storage and with the fused kernels on and off.
    #[test]
    fn resident_decode_matches_reference_for_ripple() {
        use tllm_core::ripple_ref::{RippleDims, RippleWeights, VresStyle};
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let tokens: Vec<u32> = vec![3, 7, 1, 19, 5, 11, 2, 23, 8, 4, 17, 6];
        let item = |seq: u64, toks: &[u32], start: usize| ForwardItem {
            seq,
            tokens: toks.to_vec(),
            start_pos: start,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-ripple-gpu-{}", crate::test_uid()));
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        for (dims, quant, tol) in [
            (RippleDims::tiny_cpu(), GgmlType::F32, 2e-3f32),
            (RippleDims::tiny_gpu(), GgmlType::F32, 2e-3),
            (RippleDims::tiny_cpu(), GgmlType::Q8_0, 1.5e-1),
        ] {
            let w = RippleWeights::synthetic(dims.clone(), quant == GgmlType::Q8_0);
            let sub = dir.join(format!("{}-{quant:?}", dims.hidden));
            let path = w.write_gguf(&sub, VresStyle::Tensor, quant);
            let reference = w.forward_logits(&tokens);
            for fusion in [true, false] {
                let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
                assert!(
                    gpu.decoder.is_some(),
                    "Ripple must use the resident GPU graph ({:?})",
                    crate::gpu_decode::reject_reason()
                );
                gpu.decoder.as_mut().unwrap().set_fusion(fusion);
                let max_err = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let got = gpu.forward(&[item(1, &tokens[..7], 0)]).unwrap();
                let e = max_err(&got[0], &reference[6]);
                assert!(e < tol, "h{} {quant:?} fusion={fusion}: prefill err {e}", dims.hidden);
                for t in 7..tokens.len() {
                    let step = gpu.forward(&[item(1, &tokens[t..t + 1], t)]).unwrap();
                    let e = max_err(&step[0], &reference[t]);
                    assert!(e < tol, "h{} {quant:?} fusion={fusion}: decode step {t} err {e}", dims.hidden);
                }
                // Verify-style multi-token chunk after a rollback.
                gpu.truncate_seq(1, 8);
                let ver = gpu.verify_draft(1, 8, &tokens[8..11], &[0]).unwrap();
                for (i, row) in ver.iter().enumerate() {
                    let e = max_err(row, &reference[8 + i]);
                    assert!(e < tol, "h{} {quant:?} fusion={fusion}: verify row {i} err {e}", dims.hidden);
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Dispatches per decoded token with and without the fused graph, on Gemma-like (sandwich norms, QK-norm, SWA,
    /// gated attention) and Llama-like synthetic models; logits must agree between the two graphs.
    #[test]
    fn fused_graph_records_fewer_dispatches_per_token() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let models = [
            (
                "gemma-like (muse-glimmer, 4 layers)",
                crate::cpu::tests::build_synthetic_glimmer_gguf(vec![true, true, true, false], 10_000.0, 1.0),
            ),
            ("llama-like (2 layers)", build_synthetic_llama_gguf("dispatch-count")),
        ];
        for (name, path) in models {
            let mut counts = [0usize; 2];
            let mut logits: Vec<Vec<f32>> = vec![];
            for (i, fusion) in [false, true].into_iter().enumerate() {
                let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
                gpu.decoder.as_mut().unwrap().set_fusion(fusion);
                let item = |tokens: Vec<u32>, start_pos: usize| ForwardItem {
                    seq: 1,
                    tokens,
                    start_pos,
                    block_table: vec![0],
                    need_logits: true,
                    embed_overrides: vec![],
                };
                gpu.forward(&[item(vec![1, 3, 5], 0)]).unwrap();
                let l = gpu.forward(&[item(vec![2], 3)]).unwrap();
                counts[i] = gpu.decoder.as_ref().unwrap().last_dispatches();
                logits.push(l[0].clone());
            }
            eprintln!("DISPATCHES {name}: unfused {} -> fused {} per decoded token", counts[0], counts[1]);
            assert!(counts[1] < counts[0], "{name}: fused graph must record fewer dispatches ({counts:?})");
            let scale = logits[0].iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            for (a, b) in logits[0].iter().zip(&logits[1]) {
                assert!((a - b).abs() <= 2e-3 * scale, "{name}: fused vs unfused logits differ: {a} vs {b}");
            }
            std::fs::remove_dir_all(path.parent().unwrap()).ok();
        }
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
            expert_banks: HashMap::new(),
            experts_fallback: HashMap::new(),
            streamed: HashMap::new(),
            stream: None,
            file_views: None,
            host_src: Default::default(),
            pending_copies: Default::default(),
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
                )
                .into(),
                rows,
            });
            start += rows;
        }
        let chunked = GpuWeightBuffer { ty: GgmlType::F32, chunks, scale: 1.0 };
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

    /// Build a small synthetic Qwen3-MoE GGUF (gated MoE with 4 experts, top_k=2, F32 weights)
    /// and verify both CPU grouped MoE execution and (when an adapter is present) GPU-resident
    /// single-command-buffer MoE + `GpuExpertBank` + `verify_draft` match bit-closely.
    #[test]
    fn moe_grouped_and_resident_gpu_graph_match_cpu_reference() {
        use tllm_gguf::write::Builder;
        use tllm_gguf::Value;
        let hidden = 32usize;
        let n_ff = 16usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab = 16usize;
        let n_layers = 3usize;
        let n_q_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 16usize;
        let q_dim = n_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let pat = |len: usize, seed: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..len).map(|i| (((i as f32 + seed) * 0.17).sin()) * 0.25).collect();
            bytemuck::cast_slice(&v).to_vec()
        };
        let ones = |len: usize| -> Vec<u8> { bytemuck::cast_slice(&vec![1.0f32; len]).to_vec() };

        let b = Builder::new()
            .kv("general.architecture", Value::String("qwen3moe".into()))
            .kv("qwen3moe.block_count", Value::U32(n_layers as u32))
            .kv("qwen3moe.embedding_length", Value::U32(hidden as u32))
            .kv("qwen3moe.attention.head_count", Value::U32(n_q_heads as u32))
            .kv("qwen3moe.attention.head_count_kv", Value::U32(n_kv_heads as u32))
            .kv("qwen3moe.attention.key_length", Value::U32(head_dim as u32))
            .kv("qwen3moe.expert_feed_forward_length", Value::U32(n_ff as u32))
            .kv("qwen3moe.expert_count", Value::U32(n_experts as u32))
            .kv("qwen3moe.expert_used_count", Value::U32(top_k as u32))
            .kv("qwen3moe.vocab_size", Value::U32(vocab as u32))
            .kv("qwen3moe.context_length", Value::U32(64))
            .kv("qwen3moe.rope.freq_base", Value::F32(10_000.0))
            .kv("qwen3moe.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
            .tensor("token_embd.weight", &[hidden as u64, vocab as u64], GgmlType::F32, pat(hidden * vocab, 1.0));
        let mut b = b;
        for l in 0..n_layers {
            let sd = l as f32 * 0.37;
            b = b
                .tensor(&format!("blk.{l}.attn_norm.weight"), &[hidden as u64], GgmlType::F32, ones(hidden))
                .tensor(
                    &format!("blk.{l}.attn_q.weight"),
                    &[hidden as u64, q_dim as u64],
                    GgmlType::F32,
                    pat(hidden * q_dim, 2.0 + sd),
                )
                .tensor(
                    &format!("blk.{l}.attn_k.weight"),
                    &[hidden as u64, kv_dim as u64],
                    GgmlType::F32,
                    pat(hidden * kv_dim, 3.0 + sd),
                )
                .tensor(
                    &format!("blk.{l}.attn_v.weight"),
                    &[hidden as u64, kv_dim as u64],
                    GgmlType::F32,
                    pat(hidden * kv_dim, 4.0 + sd),
                )
                .tensor(
                    &format!("blk.{l}.attn_output.weight"),
                    &[q_dim as u64, hidden as u64],
                    GgmlType::F32,
                    pat(q_dim * hidden, 5.0 + sd),
                )
                .tensor(&format!("blk.{l}.ffn_norm.weight"), &[hidden as u64], GgmlType::F32, ones(hidden))
                .tensor(
                    &format!("blk.{l}.ffn_gate_inp.weight"),
                    &[hidden as u64, n_experts as u64],
                    GgmlType::F32,
                    pat(hidden * n_experts, 6.0 + sd),
                )
                .tensor(
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    &[hidden as u64, n_ff as u64, n_experts as u64],
                    GgmlType::F32,
                    pat(hidden * n_ff * n_experts, 7.0 + sd),
                )
                .tensor(
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    &[hidden as u64, n_ff as u64, n_experts as u64],
                    GgmlType::F32,
                    pat(hidden * n_ff * n_experts, 8.0 + sd),
                )
                .tensor(
                    &format!("blk.{l}.ffn_down_exps.weight"),
                    &[n_ff as u64, hidden as u64, n_experts as u64],
                    GgmlType::F32,
                    pat(n_ff * hidden * n_experts, 9.0 + sd),
                );
        }
        let b = b.tensor("output_norm.weight", &[hidden as u64], GgmlType::F32, ones(hidden)).tensor(
            "output.weight",
            &[hidden as u64, vocab as u64],
            GgmlType::F32,
            pat(hidden * vocab, 10.0),
        );

        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-moe-resident-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("moe.gguf");
        std::fs::write(&path, b.build()).unwrap();

        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();

        // Multi-token prefill (10 tokens -> exercises grouped CPU MoE + tiled GEMM on GPU) vs 1-by-1 decode.
        let prompt = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let full = cpu
            .forward(&[ForwardItem {
                seq: 1,
                tokens: prompt.clone(),
                start_pos: 0,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        let mut seq2_last = vec![];
        for (pos, &tok) in prompt.iter().enumerate() {
            let r = cpu
                .forward(&[ForwardItem {
                    seq: 2,
                    tokens: vec![tok],
                    start_pos: pos,
                    block_table: vec![],
                    need_logits: pos + 1 == prompt.len(),
                    embed_overrides: vec![],
                }])
                .unwrap();
            if let Some(l) = r.into_iter().next() {
                seq2_last = l;
            }
        }
        for (a, b) in full[0].iter().zip(&seq2_last) {
            assert!((a - b).abs() < 1e-4, "CPU grouped MoE prefill vs decode mismatch: {a} vs {b}");
        }

        // Verify `decode_desc` accepts this MoE model for the resident GPU graph.
        assert!(cpu.decode_desc().is_some(), "MoE model should qualify for resident GPU graph");

        // When a GPU adapter is present, verify WgpuBackend uses GpuExpertBank + resident MoE graph
        // and matches CPU across prefill, decode, and verify_draft.
        if !crate::device::probe_adapters().is_empty() {
            let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
            assert!(!gpu.accel.expert_banks.is_empty(), "MoE experts must load into contiguous GpuExpertBank");
            assert!(gpu.resident_decode_active(), "resident GPU MoE graph must be active");
            let g_full = gpu
                .forward(&[ForwardItem {
                    seq: 1,
                    tokens: prompt.clone(),
                    start_pos: 0,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }])
                .unwrap();
            for (c, g) in full[0].iter().zip(&g_full[0]) {
                assert!((c - g).abs() < 1e-3, "GPU MoE prefill mismatch: cpu={c} gpu={g}");
            }
            let c_ver = cpu.verify_draft(1, prompt.len(), &[11, 12, 13], &[]).unwrap();
            let g_ver = gpu.verify_draft(1, prompt.len(), &[11, 12, 13], &[]).unwrap();
            for i in 0..3 {
                for (c, g) in c_ver[i].iter().zip(&g_ver[i]) {
                    assert!((c - g).abs() < 1e-3, "GPU MoE verify row {i} mismatch: cpu={c} gpu={g}");
                }
            }

            // GPU sampling: argmax / candidates computed on the device equal the CPU result on the
            // same logits, and rows the reduction cannot serve fall back to the full row.
            {
                let sitem = |seq: u64, tokens: Vec<u32>, start_pos: usize| ForwardItem {
                    seq,
                    tokens,
                    start_pos,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                };
                assert!(gpu.device_sampling(), "resident graph must offer device sampling");
                let want = {
                    cpu.forward(&[sitem(70, prompt.clone(), 0)]).unwrap();
                    cpu.forward(&[sitem(70, vec![5], prompt.len())]).unwrap().remove(0)
                };
                let top = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for seq in 71..75u64 {
                    gpu.forward(&[sitem(seq, prompt.clone(), 0)]).unwrap();
                }
                let step = |seq| sitem(seq, vec![5], prompt.len());
                // Greedy row: 4 bytes of payload, the argmax of the CPU logits.
                let out = gpu.forward_step_sampled(&[step(71)], &[true], &[None]).unwrap();
                let StepOutput::Logits(StepLogits::GreedyToken(t)) = &out[0] else { panic!("greedy row: {out:?}") };
                assert!(want[*t as usize] >= top - 1e-3, "GPU argmax {t} is not the CPU argmax");
                // Sampled row: candidates (vocab 16 < 64: the complete sorted row) match the CPU logits.
                let sp = tllm_core::sampler::SamplingParams { temperature: 0.8, top_k: 5, ..Default::default() };
                let ds = DeviceSampling::for_params(&sp, &mut tllm_core::sampler::Rng::new(5)).unwrap();
                let out = gpu.forward_step_sampled(&[step(72)], &[false], &[Some(ds)]).unwrap();
                let StepOutput::Candidates(c) = &out[0] else { panic!("sampled row: {out:?}") };
                assert_eq!(c.ids.len(), vocab);
                for (id, l) in c.ids.iter().zip(&c.logits) {
                    assert!((want[*id as usize] - l).abs() < 1e-3, "candidate {id}: {l} vs {}", want[*id as usize]);
                }
                assert!(c.logits.windows(2).all(|w| w[0] >= w[1]), "candidates must be sorted best first");
                assert!((c.max - top).abs() < 1e-3);
                // The token sampled from the candidates is one the full-logits path may also draw.
                let got = tllm_core::device_sample::sample_candidates(c, &ds, &mut tllm_core::sampler::Rng::new(9));
                let top5: Vec<usize> = {
                    let mut idx: Vec<usize> = (0..vocab).collect();
                    idx.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
                    idx[..6].to_vec()
                };
                assert!(top5.contains(&(got.unwrap().token as usize)));
                // A request the candidates cannot serve (more logprobs than candidates) and a row
                // that needs penalties both come back as the full logits row.
                let sp = tllm_core::sampler::SamplingParams { top_logprobs: 20, logprobs: true, ..Default::default() };
                let ds_lp = DeviceSampling::for_params(&sp, &mut tllm_core::sampler::Rng::new(6)).unwrap();
                let out = gpu.forward_step_sampled(&[step(73)], &[false], &[Some(ds_lp)]).unwrap();
                let StepOutput::Logits(StepLogits::Full(row)) = &out[0] else { panic!("logprobs row: {out:?}") };
                for (a, b) in row.iter().zip(&want) {
                    assert!((a - b).abs() < 1e-3, "fallback logits differ: {a} vs {b}");
                }
                let sp = tllm_core::sampler::SamplingParams { repetition_penalty: 1.2, ..Default::default() };
                assert!(DeviceSampling::for_params(&sp, &mut tllm_core::sampler::Rng::new(7)).is_none());
                let out = gpu.forward_step_sampled(&[step(74)], &[false], &[None]).unwrap();
                let StepOutput::Logits(StepLogits::Full(row)) = &out[0] else { panic!("penalty row: {out:?}") };
                for (a, b) in row.iter().zip(&want) {
                    assert!((a - b).abs() < 1e-3, "full-path logits differ: {a} vs {b}");
                }
            }

            if !crate::file_views::forced_on() {
                // Discrete (VRAM budget) and forced-UMA (shared-memory budget) adapters take the same arena path.
                for uma in [false, true] {
                    // Model larger than VRAM: shrink the budget until only some experts are resident. The
                    // resident graph must stay on, split the MoE layer and run every expert on the GPU.
                    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
                    for kib in split_budget_candidates(&path, budget, uma, (8..64usize).rev()) {
                        if seen.len() >= 3 {
                            break;
                        }
                        let small = TieredBudget { vram_bytes: (kib * 1024) as u64, ..budget };
                        let loaded = if uma {
                            crate::uma_mem::with_uma(Some(small.vram_bytes), || WgpuBackend::load(&path, small, None))
                        } else {
                            WgpuBackend::load(&path, small, None)
                        };
                        let Ok(mut g2) = loaded else { continue };
                        let Some(dec) = g2.decoder.as_ref() else { continue };
                        let (n_split, min_hot) = dec.moe_split_stats();
                        if n_split == 0 || !seen.insert(min_hot) {
                            continue;
                        }
                        assert!(g2.accel.enabled, "self-check must pass with a split MoE layer");
                        let seq = 10 + kib as u64;
                        let item = |tokens: Vec<u32>, start_pos: usize| ForwardItem {
                            seq,
                            tokens,
                            start_pos,
                            block_table: vec![],
                            need_logits: true,
                            embed_overrides: vec![],
                        };
                        let c = cpu.forward(&[item(prompt.clone(), 0)]).unwrap();
                        let g = g2.forward(&[item(prompt.clone(), 0)]).unwrap();
                        for (a, b) in c[0].iter().zip(&g[0]) {
                            assert!((a - b).abs() < 1e-3, "split MoE (hot={min_hot}) prefill: cpu={a} gpu={b}");
                        }
                        for (pos, tok) in (prompt.len()..).zip([3u32, 9, 14, 5, 11, 2, 7, 13, 1, 8, 15, 6]) {
                            let c = cpu.forward(&[item(vec![tok], pos)]).unwrap();
                            let g = g2.forward(&[item(vec![tok], pos)]).unwrap();
                            for (a, b) in c[0].iter().zip(&g[0]) {
                                assert!(
                                    (a - b).abs() < 1e-3,
                                    "split MoE (hot={min_hot}) decode {pos}: cpu={a} gpu={b}"
                                );
                            }
                        }
                        assert!(g2.resident_decode_active(), "split MoE must keep the resident graph");
                        if let Some(dec) = g2.decoder.as_ref().filter(|d| d.tier_active()) {
                            // Decode ran through the host tier: GPU-side slot translation, misses read in place.
                            let a = dec.expert_arena_stats();
                            assert!(a.tier_hits + a.tier_misses > 0, "hot={min_hot}: host tier never routed: {a:?}");
                        }
                        {
                            // Routed experts outside the initial VRAM set were copied into arena slots, and
                            // none of them (nor any layer) was computed on the CPU.
                            let a = g2.decoder.as_ref().unwrap().expert_arena_stats();
                            assert!(
                                a.loads > 0 && a.bytes_loaded > 0,
                                "expert arena never swapped an expert in: {a:?}"
                            );
                            assert_eq!(
                                (a.cpu, a.cpu_layers),
                                (0, 0),
                                "hot={min_hot}: GPU-only policy computed on the CPU: {a:?}"
                            );
                        }
                        // Next-layer prediction ran (3 layers: layers 0 and 1 predict their successor), is
                        // counted, and the GPU/CPU overlap happened whenever some expert had to run on the CPU.
                        let a = g2.decoder.as_ref().unwrap().expert_arena_stats();
                        assert!(a.pred_needed > 0, "no prediction was ever settled: {a:?}");
                        assert!(a.pred_hits > 0 && a.pred_hits <= a.pred_needed, "prediction hits out of range: {a:?}");
                        assert!(a.pred_prefetch > 0, "no read-ahead was started: {a:?}");
                        assert!(a.pred_loads >= a.pred_load_hits, "{a:?}");
                        if uma {
                            assert!(g2.uma_streamed, "UMA over budget must choose the streamed plan");
                            let r = g2.residency_report();
                            assert!(r["plan"].as_str().unwrap().starts_with("experts streamed (arena"), "{r}");
                            assert_eq!((r["cpu_experts"].as_u64(), r["cpu_layers"].as_u64()), (Some(0), Some(0)));
                            assert!(r["hit_rate"].is_number(), "{r}");
                        }
                    }
                    assert!(!seen.is_empty(), "no budget produced a partially resident MoE layer (uma={uma})");
                }
            }
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    /// The same golden-vs-CPU parity suites with every weight an offset view of the GGUF (the Metal default;
    /// uploaded chunks here, so the kernels' `w_off` logic and graph coverage run on lavapipe).
    mod file_views_parity {
        use super::*;
        use crate::file_views::with_forced;

        #[test]
        fn dense_llama() {
            with_forced(true, wgpu_backend_matches_cpu_golden_when_adapter_present);
        }
        #[test]
        fn glimmer_sandwich_swa() {
            with_forced(true, resident_decode_matches_cpu_for_glimmer_prefill_decode_truncate);
        }
        #[test]
        fn qwen35_deltanet() {
            with_forced(true, resident_decode_matches_cpu_for_qwen35_deltanet_verify_and_rollback);
        }
        #[test]
        fn nemotron_h() {
            with_forced(true, resident_decode_matches_cpu_for_nemotron_h_mamba2_verify_and_rollback);
        }
        #[test]
        fn dory2_loops() {
            with_forced(true, resident_decode_matches_cpu_for_dory2_all_loop_counts_verify_and_rollback);
        }
        #[test]
        fn inkling2_looped_moe() {
            with_forced(true, inkling_resident_graph_matches_cpu_prefill_decode_verify_truncate);
        }
        #[test]
        fn inkling2_nvfp4() {
            with_forced(true, inkling_nvfp4_experts_resident_graph_matches_cpu_prefill_decode_verify_truncate);
        }
        #[test]
        fn qwen3_moe_banks() {
            with_forced(true, moe_grouped_and_resident_gpu_graph_match_cpu_reference);
        }

        /// A tiny chunk size forces several chunks; tensors still resolve to offset views (non-zero `w_off`
        /// somewhere) and the output matches the CPU.
        #[test]
        fn multi_chunk_layout_has_offsets_and_matches_cpu() {
            if crate::device::probe_adapters().is_empty() {
                return;
            }
            let path = build_synthetic_llama_gguf("fv-chunks");
            let budget =
                TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
            let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
            let mut gpu =
                with_forced(true, || crate::file_views::with_chunk_kib(32, || WgpuBackend::load(&path, budget, None)))
                    .unwrap();
            let fv = gpu.accel.file_views.as_ref().expect("file views active");
            assert!(fv.n_chunks() > 1, "expected several chunks, got {}", fv.n_chunks());
            assert!(
                gpu.accel.weights.values().flat_map(|w| &w.chunks).any(|c| c.buf.w_off() > 0),
                "no weight sits at a non-aligned offset: the w_off path is untested"
            );
            assert!(gpu.path_name().contains("file views"), "{}", gpu.path_name());
            let item = ForwardItem {
                seq: 1,
                tokens: vec![1, 3, 5, 7],
                start_pos: 0,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            };
            let c = cpu.forward(std::slice::from_ref(&item)).unwrap();
            let g = gpu.forward(&[item]).unwrap();
            for (c, g) in c[0].iter().zip(&g[0]) {
                assert!((c - g).abs() < 1e-3, "cpu={c} gpu={g}");
            }
            std::fs::remove_dir_all(path.parent().unwrap()).ok();
        }

        /// Unified-memory default (any backend): views are chosen without `TLLM_WGPU_FILE_VIEWS`, the report says
        /// so, and a model larger than the shared-memory budget falls back to tiered placement.
        #[test]
        fn uma_adapter_defaults_to_file_views_and_respects_budget() {
            if crate::device::probe_adapters().is_empty() {
                return;
            }
            let path = build_synthetic_llama_gguf("fv-uma");
            let budget =
                TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
            let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
            let mut gpu = crate::uma_mem::with_uma(Some(1 << 30), || WgpuBackend::load(&path, budget, None)).unwrap();
            assert!(gpu.accel.file_views.is_some(), "UMA adapter must use file views by default");
            // (`is_uma` is thread-scoped in tests, so ask for the name under the same override.)
            let name = crate::uma_mem::with_uma(None, || gpu.path_name());
            assert!(name.contains("unified memory"), "{name}");
            assert_eq!(gpu.cpu_layers(), 0);
            let item = ForwardItem {
                seq: 1,
                tokens: vec![1, 3, 5, 7],
                start_pos: 0,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            };
            let c = cpu.forward(std::slice::from_ref(&item)).unwrap();
            let g = gpu.forward(&[item]).unwrap();
            for (c, g) in c[0].iter().zip(&g[0]) {
                assert!((c - g).abs() < 1e-3, "cpu={c} gpu={g}");
            }
            // A 1 KiB budget cannot hold the model: tiered placement instead.
            let small = crate::uma_mem::with_uma(Some(1024), || WgpuBackend::load(&path, budget, None)).unwrap();
            assert!(small.accel.file_views.is_none());
            std::fs::remove_dir_all(path.parent().unwrap()).ok();
        }
    }
}
