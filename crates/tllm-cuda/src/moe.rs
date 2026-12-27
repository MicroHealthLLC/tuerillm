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
    /// `(mxfp4, gated, lanes per row, threads per CTA, kernel)`, mirroring `up_entry!`.
    up: Vec<(bool, bool, u32, u32, CudaFunction)>,
    down_mx: CudaFunction,
    down_q8: CudaFunction,
    n_sm: u32,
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
        anyhow::ensure!(
            Self::supports(shape, gate_ptrs.is_some(), t_n),
            "grouped MoE: unsupported shape {shape:?} t_n {t_n}"
        );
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
        if stages < 2 {
            return Ok(());
        }
        // Expert rows of the grid: no more than pairs or local experts (the rest exit at once).
        let rows_y = n_pairs.min(shape.exp_cnt).max(1);

        // 2. Up (+gate) + activation + ActQ8 quantization of the intermediate.
        {
            let mx = shape.up_ty == GgmlType::MXFP4;
            let gate = gate_ptrs.is_some();
            let (func, threads) = self.up_variant(mx, gate, shape.n_in);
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

        if stages < 3 {
            return Ok(());
        }
        // 3. Down + routed-weight multiply + per-token sum (split-K when few experts are active).
        {
            let mx = shape.down_ty == GgmlType::MXFP4;
            let threads = DOWN_THREADS;
            let func = if mx { &self.down_mx } else { &self.down_q8 };
            let tiles = shape.n_in.div_ceil(32);
            let nchunks = (shape.n_ff / 32).div_ceil(32).max(1);
            let total = shape.n_exp_total.max(shape.exp_cnt).max(1);
            let est_active = ((n_pairs as u64 * shape.exp_cnt as u64).div_ceil(total as u64) as u32).clamp(1, rows_y);
            let target = 2 * self.n_sm;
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

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::DevicePtr;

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
            for &t_n in &[1usize, 5, 33, 64] {
                let mut ids = Vec::new();
                for _ in 0..t_n {
                    let mut picked: Vec<u32> = Vec::new();
                    while picked.len() < top_k {
                        // Bias toward local experts so most pairs do work.
                        let e = if rng.next() % 4 == 0 {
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
}
