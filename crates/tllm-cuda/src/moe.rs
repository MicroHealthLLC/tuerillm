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
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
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

/// Whether a `t_n`-token prefill should take the grouped GEMV path over the int8 tensor-core
/// expert tiles: when the expected pairs per expert stay at or under `TLLM_MOE_GROUPED_PPE`
/// (default 8). Measured crossover on a 4090D at the Flash / Nano EP8 shards (top_k 10 of
/// 512): grouped 2x faster at 128 tokens (2.5 pairs per expert), equal at 512 (~10), 2.7x
/// slower at 2048 (40), where the tensor-core tiles' compute density wins.
pub fn prefill_prefers_grouped(shape: &MoeShape, t_n: usize) -> bool {
    static PPE: OnceLock<u64> = OnceLock::new();
    let ppe = *PPE.get_or_init(|| std::env::var("TLLM_MOE_GROUPED_PPE").ok().and_then(|v| v.parse().ok()).unwrap_or(8));
    let total = shape.n_exp_total.max(shape.exp_cnt).max(1) as u64;
    (t_n as u64) * (shape.top_k as u64) <= ppe * total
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
    /// `(mxfp4, gated, lanes per row, threads per CTA, kernel)`, mirroring `up_entry!`.
    up: Vec<(bool, bool, u32, u32, CudaFunction)>,
    down_mx: CudaFunction,
    down_q8: CudaFunction,
    align: CudaFunction,
    n_sm: u32,
    scratch: Mutex<Option<PrefillScratch>>,
}

/// Up-kernel variants: `(name, mxfp4, gated, lanes per row, rows per lane)`.
const UP_VARIANTS: [(&str, bool, bool, u32, u32); 8] = [
    ("moe_mmvq_up_mx_l32", true, false, 32, 4),
    ("moe_mmvq_up_mx_l16", true, false, 16, 4),
    ("moe_mmvq_up_mx_l8", true, false, 8, 2),
    ("moe_mmvq_up_q8_l32", false, false, 32, 4),
    ("moe_mmvq_up_q8_l16", false, false, 16, 2),
    ("moe_mmvq_up_q8_l8", false, false, 8, 2),
    ("moe_mmvq_up_mx_gate_l32", true, true, 32, 4),
    ("moe_mmvq_up_q8_gate_l32", false, true, 32, 4),
];
/// Down kernels: 32 lanes per row, 4 rows per lane -> 256 threads.
const DOWN_THREADS: u32 = 256;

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
            up: UP_VARIANTS
                .iter()
                .map(|&(n, mx, g, lpr, rpl)| Ok((mx, g, lpr, 32 * lpr / rpl, f(n)?)))
                .collect::<Result<Vec<_>>>()?,
            down_mx: f("moe_mmvq_down_mx")?,
            down_q8: f("moe_mmvq_down_q8")?,
            align: f("moe_mmvq_align")?,
            n_sm,
            scratch: Mutex::new(None),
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

    /// `(kernel, registers/thread, CTAs/SM)` for the bench / diagnostics.
    pub fn info(&self) -> Vec<(&'static str, i32, u32)> {
        let one = |n: &'static str, f: &CudaFunction, thr: u32| {
            (n, f.num_regs().unwrap_or(-1), f.occupancy_max_active_blocks_per_multiprocessor(thr, 0, None).unwrap_or(0))
        };
        let mut v = vec![one("prep", &self.prep, 256)];
        for (i, (_, _, _, thr, f)) in self.up.iter().enumerate() {
            v.push(one(UP_VARIANTS[i].0, f, *thr));
        }
        v.push(one("moe_mmvq_down_mx", &self.down_mx, DOWN_THREADS));
        v.push(one("moe_mmvq_down_q8", &self.down_q8, DOWN_THREADS));
        v
    }

    /// Whether [`Self::forward`] serves this layer at `t_n` tokens (`t_n > 64` = prefill path).
    pub fn supports(shape: &MoeShape, has_gate: bool, t_n: usize) -> bool {
        t_n >= 1
            && shape.n_in.is_multiple_of(32)
            && shape.n_ff.is_multiple_of(32)
            && shape.n_in > 0
            && shape.n_ff > 0
            && (1..=Kernels::MOE_ACTIVE_MAX_LOCAL).contains(&shape.exp_cnt)
            && is_quant(shape.up_ty)
            && is_quant(shape.down_ty)
            && (!has_gate || shape.gate_ty == shape.up_ty)
    }

    /// Up-kernel variant: the widest lane group (32/16/8 lanes per row) that tiles `n_in / 32`
    /// K-blocks without idle lanes (gated layers always use 32).
    fn up_variant(&self, mx: bool, gate: bool, n_in: u32) -> (&CudaFunction, u32) {
        let nblk = n_in / 32;
        let want = if gate || nblk.is_multiple_of(32) || nblk >= 96 {
            32
        } else if nblk.is_multiple_of(16) || nblk >= 48 {
            16
        } else {
            8
        };
        let v = self
            .up
            .iter()
            .find(|(m, g, l, _, _)| *m == mx && *g == gate && *l == want)
            .or_else(|| self.up.iter().find(|(m, g, _, _, _)| *m == mx && *g == gate))
            .expect("up variant table covers every (mxfp4, gated) pair");
        (&v.4, v.3)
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
        self.forward_stages(stream, out, z, top_ids, top_w, up_ptrs, gate_ptrs, down_ptrs, shape, t_n, bufs, 3)
    }

    /// [`Self::forward`] stopping after `stages` launches (bench hook: 1 = prep, 2 = + up).
    /// `t_n > 64` runs [`Self::forward_prefill`] (own scratch; `bufs` unused, `stages` ignored).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_stages(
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
        stages: u32,
    ) -> Result<()> {
        if t_n > MAX_TOKENS {
            return self.forward_prefill(stream, out, z, top_ids, top_w, up_ptrs, gate_ptrs, down_ptrs, shape, t_n);
        }
        anyhow::ensure!(
            Self::supports(shape, gate_ptrs.is_some(), t_n),
            "grouped MoE: unsupported shape {shape:?} t_n {t_n}"
        );
        let n_pairs = (t_n as u32) * shape.top_k;
        if n_pairs == 0 {
            return Ok(());
        }
        let st = stream;
        let ptrs = Ptrs {
            out: dptr(out, st),
            z: dptr(z, st),
            top_ids: dptr(top_ids, st),
            top_w: dptr(top_w, st),
            up: dptr(up_ptrs, st),
            gate: gate_ptrs.map_or(0, |g| dptr(g, st)),
            down: dptr(down_ptrs, st),
            z_act: dptr(&*bufs.z_act, st),
            inter_act: dptr(&*bufs.inter_act, st),
            counts: dptr(&*bufs.exp_counts, st),
            pairs: dptr(&*bufs.exp_pairs, st),
            offs: 0,
            active: dptr(&*bufs.active, st),
            n_active: dptr(&*bufs.n_active, st),
        };
        // 1. Quantize z + group pairs by local expert (64-slot buckets).
        self.launch_prep(st, &ptrs, (t_n as u32) * shape.n_in / 32, n_pairs, shape.exp_start, shape.exp_cnt)?;
        if stages < 2 {
            return Ok(());
        }
        // 2. Up (+gate) + activation + ActQ8 quantization of the intermediate.
        self.launch_up(st, &ptrs, shape, n_pairs)?;
        if stages < 3 {
            return Ok(());
        }
        // 3. Down + routed-weight multiply + per-token sum.
        self.launch_down(st, &ptrs, shape, n_pairs)
    }

    /// Prefill (`t_n > 64`): per `<= PREFILL_SLICE`-token slice, quantize z, expert-sort the
    /// pairs (`moe_mmvq_align`, vLLM `moe_align_block_size`), then the same grouped up / down
    /// kernels walking each expert's sorted pair list `TP` tokens per weight pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill(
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
    ) -> Result<()> {
        anyhow::ensure!(
            Self::supports(shape, gate_ptrs.is_some(), 1),
            "grouped MoE prefill: unsupported shape {shape:?}"
        );
        anyhow::ensure!(
            out.len() >= t_n * shape.n_in as usize
                && z.len() >= t_n * shape.n_in as usize
                && top_ids.len() >= t_n * shape.top_k as usize
                && top_w.len() >= t_n * shape.top_k as usize,
            "grouped MoE prefill: buffers shorter than t_n {t_n}"
        );
        let tk = shape.top_k as usize;
        let (ni, nf) = (shape.n_in as usize, shape.n_ff as usize);
        let sl = t_n.min(PREFILL_SLICE);
        let mut guard = self.scratch.lock().unwrap();
        let fits = guard.as_ref().is_some_and(|s| s.tokens >= sl && s.top_k >= tk && s.n_in >= ni && s.n_ff >= nf);
        if !fits {
            *guard = None; // free before allocating the larger set
            let tokens = sl.next_power_of_two().min(PREFILL_SLICE).max(sl);
            *guard = Some(PrefillScratch {
                tokens,
                top_k: tk,
                n_in: ni,
                n_ff: nf,
                z_act: stream.alloc_zeros::<u8>(tokens * ni / 32 * 40)?,
                counts: stream.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?,
                offs: stream.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?,
                sorted: stream.alloc_zeros::<u32>(tokens * tk)?,
                active: stream.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?,
                n_active: stream.alloc_zeros::<u32>(1)?,
                inter_act: stream.alloc_zeros::<u8>(tokens * tk * nf / 32 * 40)?,
            });
        }
        let sc = guard.as_mut().unwrap();
        let st = stream;
        let base = Ptrs {
            out: dptr(out, st),
            z: dptr(z, st),
            top_ids: dptr(top_ids, st),
            top_w: dptr(top_w, st),
            up: dptr(up_ptrs, st),
            gate: gate_ptrs.map_or(0, |g| dptr(g, st)),
            down: dptr(down_ptrs, st),
            z_act: dptr(&sc.z_act, st),
            inter_act: dptr(&sc.inter_act, st),
            counts: dptr(&sc.counts, st),
            pairs: dptr(&sc.sorted, st),
            offs: dptr(&sc.offs, st),
            active: dptr(&sc.active, st),
            n_active: dptr(&sc.n_active, st),
        };
        let mut t0 = 0usize;
        while t0 < t_n {
            let cnt = (t_n - t0).min(PREFILL_SLICE);
            let n_pairs = (cnt * tk) as u32;
            let p = Ptrs {
                out: base.out + (t0 * ni * 4) as u64,
                z: base.z + (t0 * ni * 4) as u64,
                top_ids: base.top_ids + (t0 * tk * 4) as u64,
                top_w: base.top_w + (t0 * tk * 4) as u64,
                ..base
            };
            // Quantize only (`n_pairs = exp_count = 0`: CTA 0 touches no grouping state but
            // `n_active`, which the align kernel rewrites next).
            self.launch_prep(st, &p, (cnt * ni / 32) as u32, 0, 0, 0)?;
            {
                let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
                let mut lb = st.launch_builder(&self.align);
                lb.arg(&p.counts)
                    .arg(&p.offs)
                    .arg(&p.pairs)
                    .arg(&p.active)
                    .arg(&p.n_active)
                    .arg(&p.top_ids)
                    .arg(&n_pairs)
                    .arg(&shape.exp_start)
                    .arg(&shape.exp_cnt);
                unsafe { lb.launch(cfg) }?;
            }
            self.launch_up(st, &p, shape, n_pairs)?;
            self.launch_down(st, &p, shape, n_pairs)?;
            t0 += cnt;
        }
        Ok(())
    }

    fn launch_prep(
        &self,
        st: &Arc<CudaStream>,
        p: &Ptrs,
        z_blocks: u32,
        n_pairs: u32,
        exp_start: u32,
        exp_cnt: u32,
    ) -> Result<()> {
        let cfg =
            LaunchConfig { grid_dim: (1 + z_blocks.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = st.launch_builder(&self.prep);
        lb.arg(&p.z_act)
            .arg(&p.z)
            .arg(&z_blocks)
            .arg(&p.counts)
            .arg(&p.pairs)
            .arg(&p.active)
            .arg(&p.n_active)
            .arg(&p.top_ids)
            .arg(&n_pairs)
            .arg(&exp_start)
            .arg(&exp_cnt);
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn launch_up(&self, st: &Arc<CudaStream>, p: &Ptrs, shape: &MoeShape, n_pairs: u32) -> Result<()> {
        // Expert rows of the grid: no more than pairs or local experts (the rest exit at once).
        let rows_y = n_pairs.min(shape.exp_cnt).max(1);
        let mx = shape.up_ty == GgmlType::MXFP4;
        let (func, threads) = self.up_variant(mx, p.gate != 0, shape.n_in);
        let cfg =
            LaunchConfig { grid_dim: (shape.n_ff / 32, rows_y, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        let mut lb = st.launch_builder(func);
        lb.arg(&p.inter_act)
            .arg(&p.z_act)
            .arg(&p.up)
            .arg(&p.gate)
            .arg(&p.counts)
            .arg(&p.pairs)
            .arg(&p.offs)
            .arg(&p.active)
            .arg(&p.n_active)
            .arg(&shape.top_k)
            .arg(&shape.n_in)
            .arg(&shape.n_ff)
            .arg(&shape.act_kind)
            .arg(&shape.clamp);
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn launch_down(&self, st: &Arc<CudaStream>, p: &Ptrs, shape: &MoeShape, n_pairs: u32) -> Result<()> {
        let rows_y = n_pairs.min(shape.exp_cnt).max(1);
        let func = if shape.down_ty == GgmlType::MXFP4 { &self.down_mx } else { &self.down_q8 };
        // Split K when few experts are active so the grid still fills the GPU.
        let tiles = shape.n_in.div_ceil(32);
        let nchunks = (shape.n_ff / 32).div_ceil(32).max(1);
        let total = shape.n_exp_total.max(shape.exp_cnt).max(1);
        let est_active = ((n_pairs as u64 * shape.exp_cnt as u64).div_ceil(total as u64) as u32).clamp(1, rows_y);
        let ks = (2 * self.n_sm).div_ceil(tiles * est_active).clamp(1, nchunks);
        let cfg = LaunchConfig { grid_dim: (tiles, rows_y, ks), block_dim: (DOWN_THREADS, 1, 1), shared_mem_bytes: 0 };
        let mut lb = st.launch_builder(func);
        lb.arg(&p.out)
            .arg(&p.inter_act)
            .arg(&p.down)
            .arg(&p.counts)
            .arg(&p.pairs)
            .arg(&p.offs)
            .arg(&p.top_w)
            .arg(&p.active)
            .arg(&p.n_active)
            .arg(&shape.top_k)
            .arg(&shape.n_ff)
            .arg(&shape.n_in);
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

/// Raw device addresses of one call's buffers (`gate` / `offs` = 0 when absent). All launches
/// go to the one stream that owns every buffer, so cudarc's cross-stream tracking is not needed.
#[derive(Clone, Copy)]
struct Ptrs {
    out: u64,
    z: u64,
    top_ids: u64,
    top_w: u64,
    up: u64,
    gate: u64,
    down: u64,
    z_act: u64,
    inter_act: u64,
    counts: u64,
    pairs: u64,
    offs: u64,
    active: u64,
    n_active: u64,
}

fn dptr<T>(s: &CudaSlice<T>, st: &Arc<CudaStream>) -> u64 {
    s.device_ptr(st).0
}

/// Prefill slice length (tokens): bounds the pair-indexed `ActQ8` intermediate
/// (Flash shard: 1024 x 10 pairs x 7168 / 32 x 40 B = 92 MB).
const PREFILL_SLICE: usize = 1024;

/// Scratch owned by [`GroupedMoe::forward_prefill`].
struct PrefillScratch {
    tokens: usize,
    top_k: usize,
    n_in: usize,
    n_ff: usize,
    z_act: CudaSlice<u8>,
    counts: CudaSlice<u32>,
    offs: CudaSlice<u32>,
    sorted: CudaSlice<u32>,
    active: CudaSlice<u32>,
    n_active: CudaSlice<u32>,
    inter_act: CudaSlice<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }
    }

    fn rand_weights(rng: &mut Lcg, rows: usize, n_in: usize, ty: GgmlType) -> Vec<u8> {
        let bb = if ty == GgmlType::MXFP4 { 17 } else { 34 };
        let mut v = vec![0u8; rows * (n_in / 32) * bb];
        for blk in v.chunks_mut(bb) {
            if ty == GgmlType::MXFP4 {
                blk[0] = 120 + (rng.next() % 4) as u8;
                for b in &mut blk[1..] {
                    *b = rng.next() as u8;
                }
            } else {
                let d = half::f16::from_f32(0.002 + 0.004 * rng.f().abs()).to_bits();
                blk[..2].copy_from_slice(&d.to_le_bytes());
                for b in &mut blk[2..] {
                    *b = ((rng.next() % 255) as i32 - 127) as i8 as u8;
                }
            }
        }
        v
    }

    /// Grouped prep/up/down vs the per-pair `moe_sharded_*` kernels on random weights/routing,
    /// across lane-group variants (n_in 256 / 512 / 1024), MXFP4 / Q8_0, gated SiLU / sqrelu,
    /// and batch sizes 1..64.
    #[test]
    fn grouped_moe_matches_sharded() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip grouped_moe_matches_sharded: no NVIDIA driver on this host");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let gm = GroupedMoe::for_stream(&s)?;
        let mut rng = Lcg(0x5eed);
        let (n_exp, exp_start, exp_cnt, top_k) = (32usize, 8usize, 16usize, 4usize);
        let cases: [(usize, usize, GgmlType, bool); 6] = [
            (256, 160, GgmlType::MXFP4, false),
            (512, 256, GgmlType::MXFP4, false),
            (1024, 96, GgmlType::MXFP4, false),
            (512, 160, GgmlType::Q8_0, false),
            (256, 128, GgmlType::MXFP4, true),
            (1024, 64, GgmlType::Q8_0, true),
        ];
        for &(n_in, n_ff, ty, gated) in &cases {
            let mut keep = Vec::new();
            let mut ptrs = |rows: usize, cols: usize, rng: &mut Lcg| -> Result<CudaSlice<u64>> {
                let mut p = Vec::new();
                for _ in 0..exp_cnt {
                    let b = s.clone_htod(&rand_weights(rng, rows, cols, ty))?;
                    p.push(b.device_ptr(&s).0);
                    keep.push(b);
                }
                Ok(s.clone_htod(&p)?)
            };
            let up = ptrs(n_ff, n_in, &mut rng)?;
            let gate = if gated { Some(ptrs(n_ff, n_in, &mut rng)?) } else { None };
            let down = ptrs(n_in, n_ff, &mut rng)?;
            let act_kind = if gated { 0 } else { 2 };
            let shape = MoeShape {
                exp_start: exp_start as u32,
                exp_cnt: exp_cnt as u32,
                n_exp_total: n_exp as u32,
                top_k: top_k as u32,
                n_in: n_in as u32,
                n_ff: n_ff as u32,
                up_ty: ty,
                gate_ty: ty,
                down_ty: ty,
                act_kind,
                clamp: 16.0,
            };
            for &t_n in &[1usize, 5, 33, 64, 300] {
                let mut ids = Vec::new();
                for _ in 0..t_n {
                    let mut picked: Vec<u32> = Vec::new();
                    while picked.len() < top_k {
                        // Bias toward local experts so most pairs do work.
                        let e = if rng.next().is_multiple_of(4) {
                            rng.next() % n_exp as u32
                        } else {
                            (exp_start as u32) + rng.next() % exp_cnt as u32
                        };
                        if !picked.contains(&e) {
                            picked.push(e);
                        }
                    }
                    ids.extend_from_slice(&picked);
                }
                let ws: Vec<f32> = (0..t_n * top_k).map(|_| 0.2 + 0.5 * rng.f().abs()).collect();
                let z: Vec<f32> = (0..t_n * n_in).map(|_| rng.f()).collect();
                let ids_d = s.clone_htod(&ids)?;
                let w_d = s.clone_htod(&ws)?;
                let z_d = s.clone_htod(&z)?;
                let pairs = t_n * top_k;
                let mut z_act = s.alloc_zeros::<u8>(t_n * n_in / 32 * 40)?;
                let mut inter = s.alloc_zeros::<f32>(pairs * n_ff)?;
                let mut inter_act = s.alloc_zeros::<u8>(pairs * n_ff / 32 * 40)?;
                // Reference: per-pair sharded kernels.
                let mut want = s.alloc_zeros::<f32>(t_n * n_in)?;
                k.quantize_act_q8(&mut z_act, &z_d, (t_n * n_in / 32) as u32)?;
                k.moe_sharded_up_act(
                    &mut inter,
                    &z_d,
                    Some(&z_act),
                    &up,
                    gate.as_ref(),
                    &ids_d,
                    exp_start as u32,
                    exp_cnt as u32,
                    t_n as u32,
                    top_k as u32,
                    n_in as u32,
                    n_ff as u32,
                    ty,
                    ty,
                    act_kind,
                    16.0,
                )?;
                k.moe_quantize_inter_q8(
                    &mut inter_act,
                    &inter,
                    &ids_d,
                    exp_start as u32,
                    exp_cnt as u32,
                    pairs as u32,
                    n_ff as u32,
                )?;
                k.moe_sharded_down_accum(
                    &mut want,
                    &inter,
                    Some(&inter_act),
                    &down,
                    &ids_d,
                    &w_d,
                    exp_start as u32,
                    exp_cnt as u32,
                    t_n as u32,
                    top_k as u32,
                    n_ff as u32,
                    n_in as u32,
                    ty,
                )?;
                let want = s.clone_dtoh(&want)?;
                // Grouped path.
                let mut got = s.alloc_zeros::<f32>(t_n * n_in)?;
                let mut exp_counts = s.alloc_zeros::<u32>(exp_cnt)?;
                let mut exp_pairs = s.alloc_zeros::<u32>(exp_cnt * 64)?;
                let mut active = s.alloc_zeros::<u32>(exp_cnt)?;
                let mut n_active = s.alloc_zeros::<u32>(1)?;
                let mut inter_act2 = s.alloc_zeros::<u8>(pairs * n_ff / 32 * 40)?;
                gm.forward(
                    &s,
                    &mut got,
                    &z_d,
                    &ids_d,
                    &w_d,
                    &up,
                    gate.as_ref(),
                    &down,
                    &shape,
                    t_n,
                    MoeBufs {
                        z_act: &mut z_act,
                        exp_counts: &mut exp_counts,
                        exp_pairs: &mut exp_pairs,
                        active: &mut active,
                        n_active: &mut n_active,
                        inter_act: &mut inter_act2,
                    },
                )?;
                let got = s.clone_dtoh(&got)?;
                let mag = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(
                    mag > 0.0 && got.iter().all(|v| v.is_finite()),
                    "n_in {n_in} ty {ty:?} t_n {t_n}: degenerate output"
                );
                assert!(
                    diff <= 5e-3 * mag,
                    "grouped MoE n_in {n_in} n_ff {n_ff} {ty:?} gated {gated} t_n {t_n}: max diff {diff} vs mag {mag}"
                );
                eprintln!(
                    "grouped MoE n_in {n_in} n_ff {n_ff} {ty:?} gated {gated} t_n {t_n}: rel diff {:.2e}",
                    diff / mag
                );
            }
        }
        Ok(())
    }

    /// Achieved bandwidth of the grouped decode kernels at the Nemotron-H shape (2688 -> 1856 sqrelu,
    /// 128 experts, top-6, Q8_0 or MXFP4): `cargo test --release -p tllm-cuda --lib bench_nemotron_moe -- --ignored --nocapture`.
    #[test]
    #[ignore = "GPU micro-benchmark"]
    fn bench_nemotron_moe() -> Result<()> {
        if !crate::driver_present() {
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let gm = GroupedMoe::for_stream(&s)?;
        let (n_in, n_ff, n_exp, top_k) = (2688usize, 1856usize, 128usize, 6usize);
        let ty = if std::env::var("BENCH_TY").is_ok_and(|v| v == "mxfp4") { GgmlType::MXFP4 } else { GgmlType::Q8_0 };
        let mut rng = Lcg(7);
        let mut keep = Vec::new();
        let mut mk = |rows: usize, cols: usize, rng: &mut Lcg| -> Result<(CudaSlice<u64>, usize)> {
            let bb = if ty == GgmlType::MXFP4 { 17 } else { 34 };
            let per = rows * (cols / 32) * bb;
            let mut blob = vec![0u8; per];
            for (i, b) in blob.iter_mut().enumerate() {
                *b = (rng.next() >> 3) as u8 ^ (i as u8);
            }
            // Keep scales sane: Q8_0 f16 scale / MXFP4 e8m0 at the block start.
            for blk in blob.chunks_mut(bb) {
                if ty == GgmlType::MXFP4 {
                    blk[0] = 120;
                } else {
                    blk[..2].copy_from_slice(&half::f16::from_f32(0.003).to_bits().to_le_bytes());
                }
            }
            let mut p = Vec::new();
            for _ in 0..n_exp {
                let b = s.clone_htod(&blob)?;
                p.push(b.device_ptr(&s).0);
                keep.push(b);
            }
            Ok((s.clone_htod(&p)?, per))
        };
        let (up, up_b) = mk(n_ff, n_in, &mut rng)?;
        let (down, down_b) = mk(n_in, n_ff, &mut rng)?;
        let shape = MoeShape {
            exp_start: 0,
            exp_cnt: n_exp as u32,
            n_exp_total: n_exp as u32,
            top_k: top_k as u32,
            n_in: n_in as u32,
            n_ff: n_ff as u32,
            up_ty: ty,
            gate_ty: ty,
            down_ty: ty,
            act_kind: 2,
            clamp: 0.0,
        };
        let pool: usize = std::env::var("BENCH_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(n_exp);
        for &t_n in &[1usize, 2, 4, 8, 16, 32, 64] {
            let mut ids = Vec::new();
            for _ in 0..t_n {
                let mut picked: Vec<u32> = Vec::new();
                while picked.len() < top_k {
                    let e = rng.next() % pool.min(n_exp) as u32;
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                ids.extend_from_slice(&picked);
            }
            let touched = {
                let mut v = ids.clone();
                v.sort_unstable();
                v.dedup();
                v.len()
            };
            let ws: Vec<f32> = (0..t_n * top_k).map(|_| 0.3).collect();
            let z: Vec<f32> = (0..t_n * n_in).map(|_| rng.f()).collect();
            let (ids_d, w_d, z_d) = (s.clone_htod(&ids)?, s.clone_htod(&ws)?, s.clone_htod(&z)?);
            let mut out = s.alloc_zeros::<f32>(t_n * n_in)?;
            let mut z_act = s.alloc_zeros::<u8>(64 * n_in / 32 * 40)?;
            let mut counts = s.alloc_zeros::<u32>(1024)?;
            let mut pairs = s.alloc_zeros::<u32>(1024 * 64)?;
            let mut active = s.alloc_zeros::<u32>(1024)?;
            let mut n_active = s.alloc_zeros::<u32>(1)?;
            let mut inter_act = s.alloc_zeros::<u8>(64 * top_k * n_ff / 32 * 40)?;
            let mut time = |stages: u32| -> Result<f64> {
                let mut run = |out: &mut CudaSlice<f32>| -> Result<()> {
                    gm.forward_stages(
                        &s,
                        out,
                        &z_d,
                        &ids_d,
                        &w_d,
                        &up,
                        None,
                        &down,
                        &shape,
                        t_n,
                        MoeBufs {
                            z_act: &mut z_act,
                            exp_counts: &mut counts,
                            exp_pairs: &mut pairs,
                            active: &mut active,
                            n_active: &mut n_active,
                            inter_act: &mut inter_act,
                        },
                        stages,
                    )
                };
                for _ in 0..5 {
                    run(&mut out)?;
                }
                s.synchronize()?;
                let t0 = std::time::Instant::now();
                let n = 40;
                for _ in 0..n {
                    run(&mut out)?;
                }
                s.synchronize()?;
                Ok(t0.elapsed().as_secs_f64() * 1e3 / n as f64)
            };
            if ty == GgmlType::Q8_0 {
                let mut out2 = s.alloc_zeros::<f32>(t_n * n_in)?;
                let mut tm = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
                    for _ in 0..5 {
                        f()?;
                    }
                    s.synchronize()?;
                    let t0 = std::time::Instant::now();
                    for _ in 0..40 {
                        f()?;
                    }
                    s.synchronize()?;
                    Ok(t0.elapsed().as_secs_f64() * 1e3 / 40.0)
                };
                let ms = tm(&mut || {
                    k.moe_prefill_w8a8(
                        &mut out2,
                        &z_d,
                        &ids_d,
                        &w_d,
                        &up,
                        None,
                        &down,
                        0,
                        n_exp as u32,
                        t_n,
                        top_k,
                        n_in,
                        n_ff,
                        (ty, ty, ty),
                        2,
                        0.0,
                    )
                })?;
                eprintln!(
                    "    w8a8 tiled: {ms:.3} ms {:.0} GB/s",
                    touched as f64 * (up_b + down_b) as f64 / (ms * 1e-3) / 1e9
                );
            }
            let (t1, t2, t3) = (time(1)?, time(2)?, time(3)?);
            let (tu, td) = (t2 - t1, t3 - t2);
            let gb = |bytes: usize, ms: f64| bytes as f64 / (ms * 1e-3) / 1e9;
            eprintln!(
                "t_n {t_n:3} touched {touched:3}: prep {t1:.3} ms | up {tu:.3} ms {:.0} GB/s | down {td:.3} ms {:.0} GB/s | total {t3:.3} ms {:.0} GB/s",
                gb(touched * up_b, tu),
                gb(touched * down_b, td),
                gb(touched * (up_b + down_b), t3),
            );
        }
        Ok(())
    }
}
