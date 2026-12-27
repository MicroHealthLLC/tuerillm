//! Grouped MoE routed-expert FFN for multi-user decode (`t_n <= 64`): three launches per MoE
//! layer after routing, independent of the batch size and of how many experts are active.
//!
//! 1. `moe_mmvq_prep`: quantize the expert input to `ActQ8` and group the `(token, slot)` pairs
//!    by local expert into the compacted active-expert list (vLLM `moe_align_block_size`,
//!    csrc/moe/moe_align_sum_kernels.cu, with one 64-slot bucket per expert).
//! 2. `moe_mmvq_up_*`: every active expert's up (+gate) GEMV + activation in ONE launch
//!    (`blockIdx.y` walks the active list as llama.cpp's `mul_mat_vec_q` `ids` path does in
//!    ggml/src/ggml-cuda/mmvq.cu), quantizing the intermediate to `ActQ8` in the epilogue.
//! 3. `moe_mmvq_down_*`: every active expert's down GEMV in ONE launch, split-K when few
//!    experts are active, `out[token] += top_w · y` in the epilogue (vLLM's fused
//!    `MUL_ROUTED_WEIGHT` + `moe_sum`, vllm/model_executor/layers/fused_moe/fused_moe.py).
//!
//! The kernels live in `tllm-kernels/src/kernels/moe_grouped.rs`. They are resolved from their
//! own handle on the (driver-JIT-cached) common PTX module, one [`GroupedMoe`] per CUDA context
//! via [`GroupedMoe::for_stream`], so the existing [`Kernels`] registry stays untouched.
//! `TLLM_MOE_GROUPED=0` keeps the previous kernels.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use tllm_gguf::GgmlType;

use crate::ptx::{Kernels, KERNELS_PTX};

/// Largest token count per call (the grouping buffers hold 64 pairs per expert).
pub const MAX_TOKENS: usize = 64;

/// `TLLM_MOE_GROUPED` (default on): `0` keeps the previous per-pair / per-warp expert kernels.
pub fn grouped_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_MOE_GROUPED").map_or(true, |v| v != "0" && v != "off"))
}

/// Routed-expert shapes for one MoE layer shard.
#[derive(Clone, Copy, Debug)]
pub struct MoeShape {
    /// First local expert id and local expert count (`[exp_start, exp_start + exp_cnt)`).
    pub exp_start: u32,
    pub exp_cnt: u32,
    /// Total routed experts of the model (sizes the split-K heuristic).
    pub n_exp_total: u32,
    pub top_k: u32,
    /// Expert input / output width (latent) and intermediate width.
    pub n_in: u32,
    pub n_ff: u32,
    pub up_ty: GgmlType,
    pub gate_ty: GgmlType,
    pub down_ty: GgmlType,
    /// `2` = clamped squared ReLU (`clamp > 0` softcaps), else SiLU (gate-activated when gated).
    pub act_kind: u32,
    pub clamp: f32,
}

/// Caller-owned device buffers (the `NemoChonk` workspace already holds all of them).
pub struct MoeBufs<'a> {
    /// `ActQ8` expert input, `>= t_n * n_in / 32 * 40` bytes.
    pub z_act: &'a mut CudaSlice<u8>,
    /// `>= exp_cnt` / `>= exp_cnt * 64` / `>= exp_cnt` / `>= 1` entries.
    pub exp_counts: &'a mut CudaSlice<u32>,
    pub exp_pairs: &'a mut CudaSlice<u32>,
    pub active: &'a mut CudaSlice<u32>,
    pub n_active: &'a mut CudaSlice<u32>,
    /// `ActQ8` intermediate indexed by pair, `>= t_n * top_k * n_ff / 32 * 40` bytes.
    pub inter_act: &'a mut CudaSlice<u8>,
}

/// Resolved grouped-MoE kernels for one CUDA context.
pub struct GroupedMoe {
    prep: CudaFunction,
    up_mx: CudaFunction,
    up_q8: CudaFunction,
    up_mx_gate: CudaFunction,
    up_q8_gate: CudaFunction,
    down_mx: CudaFunction,
    down_q8: CudaFunction,
    n_sm: u32,
}

fn is_quant(t: GgmlType) -> bool {
    matches!(t, GgmlType::MXFP4 | GgmlType::Q8_0)
}

impl GroupedMoe {
    /// Resolve the kernels on `ctx` (a second handle on the common PTX module, which the driver
    /// serves from its JIT cache after [`Kernels::load`]).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(Ptx::from_src(KERNELS_PTX)).context("JIT-load common-ops PTX (grouped MoE)")?;
        let f = |n: &str| module.load_function(n).with_context(|| format!("kernel `{n}` missing from PTX"));
        let n_sm = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap_or(80)
            .max(1) as u32;
        Ok(Self {
            prep: f("moe_mmvq_prep")?,
            up_mx: f("moe_mmvq_up_mx")?,
            up_q8: f("moe_mmvq_up_q8")?,
            up_mx_gate: f("moe_mmvq_up_mx_gate")?,
            up_q8_gate: f("moe_mmvq_up_q8_gate")?,
            down_mx: f("moe_mmvq_down_mx")?,
            down_q8: f("moe_mmvq_down_q8")?,
            n_sm,
        })
    }

    /// The per-context instance for `stream` (loaded once per context, then shared).
    pub fn for_stream(stream: &Arc<CudaStream>) -> Result<Arc<Self>> {
        static REG: OnceLock<Mutex<HashMap<usize, Arc<GroupedMoe>>>> = OnceLock::new();
        let ctx = stream.context();
        let key = ctx.cu_ctx() as usize;
        let reg = REG.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(g) = reg.lock().unwrap().get(&key) {
            return Ok(g.clone());
        }
        let g = Arc::new(Self::load(ctx)?);
        reg.lock().unwrap().insert(key, g.clone());
        Ok(g)
    }

    /// Whether [`Self::forward`] serves this layer at `t_n` tokens.
    pub fn supports(shape: &MoeShape, has_gate: bool, t_n: usize) -> bool {
        (1..=MAX_TOKENS).contains(&t_n)
            && shape.n_in.is_multiple_of(32)
            && shape.n_ff.is_multiple_of(32)
            && shape.n_in > 0
            && shape.n_ff > 0
            && (1..=Kernels::MOE_ACTIVE_MAX_LOCAL).contains(&shape.exp_cnt)
            && is_quant(shape.up_ty)
            && is_quant(shape.down_ty)
            && (!has_gate || shape.gate_ty == shape.up_ty)
    }

    /// `(up rows per warp, threads per CTA)` for an up-kernel variant (mirrors `up_entry!`).
    fn up_cfg(mx: bool, gate: bool) -> (u32, u32) {
        let rw = match (mx, gate) {
            (true, false) => 8,
            (false, false) | (true, true) => 4,
            (false, true) => 2,
        };
        (rw, 32 * (32 / rw))
    }

    /// Routed experts for `t_n <= 64` tokens: `out[t, 0..n_in] += sum_k top_w[t,k] · FFN_{e(t,k)}(z[t])`
    /// over the pairs routed to local experts (`out` must be zeroed or hold a partial sum).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        z: &CudaSlice<f32>,
        top_ids: &CudaSlice<u32>,
        top_w: &CudaSlice<f32>,
        up_ptrs: &CudaSlice<u64>,
        gate_ptrs: Option<&CudaSlice<u64>>,
        down_ptrs: &CudaSlice<u64>,
        shape: &MoeShape,
        t_n: usize,
        bufs: MoeBufs<'_>,
    ) -> Result<()> {
        anyhow::ensure!(Self::supports(shape, gate_ptrs.is_some(), t_n), "grouped MoE: unsupported shape {shape:?} t_n {t_n}");
        let n_pairs = (t_n as u32) * shape.top_k;
        if n_pairs == 0 {
            return Ok(());
        }
        let null_ptr = 0u64;
        // 1. Quantize z + group pairs by local expert.
        let z_blocks = (t_n as u32) * shape.n_in / 32;
        {
            let cfg = LaunchConfig {
                grid_dim: (1 + z_blocks.div_ceil(8), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = stream.launch_builder(&self.prep);
            lb.arg(&mut *bufs.z_act)
                .arg(z)
                .arg(&z_blocks)
                .arg(&mut *bufs.exp_counts)
                .arg(&mut *bufs.exp_pairs)
                .arg(&mut *bufs.active)
                .arg(&mut *bufs.n_active)
                .arg(top_ids)
                .arg(&n_pairs)
                .arg(&shape.exp_start)
                .arg(&shape.exp_cnt);
            unsafe { lb.launch(cfg) }?;
        }
        // Expert rows of the grid: no more than pairs or local experts (the rest exit at once).
        let rows_y = n_pairs.min(shape.exp_cnt).max(1);

        // 2. Up (+gate) + activation + ActQ8 quantization of the intermediate.
        {
            let mx = shape.up_ty == GgmlType::MXFP4;
            let gate = gate_ptrs.is_some();
            let (_, threads) = Self::up_cfg(mx, gate);
            let func = match (mx, gate) {
                (true, false) => &self.up_mx,
                (false, false) => &self.up_q8,
                (true, true) => &self.up_mx_gate,
                (false, true) => &self.up_q8_gate,
            };
            let cfg = LaunchConfig {
                grid_dim: (shape.n_ff / 32, rows_y, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = stream.launch_builder(func);
            lb.arg(&mut *bufs.inter_act).arg(&*bufs.z_act).arg(up_ptrs);
            if let Some(g) = gate_ptrs {
                lb.arg(g);
            } else {
                lb.arg(&null_ptr);
            }
            lb.arg(&*bufs.exp_counts)
                .arg(&*bufs.exp_pairs)
                .arg(&*bufs.active)
                .arg(&*bufs.n_active)
                .arg(&shape.top_k)
                .arg(&shape.n_in)
                .arg(&shape.n_ff)
                .arg(&shape.act_kind)
                .arg(&shape.clamp);
            unsafe { lb.launch(cfg) }?;
        }

        // 3. Down + routed-weight multiply + per-token sum (split-K when few experts are active).
        {
            let mx = shape.down_ty == GgmlType::MXFP4;
            let rw = if mx { 8 } else { 4 };
            let threads = 32 * (32 / rw);
            let func = if mx { &self.down_mx } else { &self.down_q8 };
            let tiles = shape.n_in.div_ceil(32);
            let nchunks = (shape.n_ff / 32).div_ceil(32).max(1);
            let total = shape.n_exp_total.max(shape.exp_cnt).max(1);
            let est_active =
                ((n_pairs as u64 * shape.exp_cnt as u64).div_ceil(total as u64) as u32).clamp(1, rows_y);
            let target = 4 * self.n_sm * (128 / threads).max(1);
            let ks = target.div_ceil(tiles * est_active).clamp(1, nchunks);
            let cfg = LaunchConfig { grid_dim: (tiles, rows_y, ks), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
            let mut lb = stream.launch_builder(func);
            lb.arg(out)
                .arg(&*bufs.inter_act)
                .arg(down_ptrs)
                .arg(&*bufs.exp_counts)
                .arg(&*bufs.exp_pairs)
                .arg(top_w)
                .arg(&*bufs.active)
                .arg(&*bufs.n_active)
                .arg(&shape.top_k)
                .arg(&shape.n_ff)
                .arg(&shape.n_in);
            unsafe { lb.launch(cfg) }?;
        }
        Ok(())
    }
}
