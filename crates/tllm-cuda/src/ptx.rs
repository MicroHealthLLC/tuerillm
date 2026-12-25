//! Host side of the kernels: JIT-load the embedded PTX through the CUDA **driver** API
//! (`cuModuleLoadData`, no nvrtc/toolkit at runtime) and launch the common ops.
//!
//! The PTX is built from `tllm-kernels` (`crates/tllm-kernels/build-ptx.sh`) and checked
//! in at `crates/tllm-kernels/ptx/`, so this crate builds with no nightly/nvptx toolchain
//! present. The committed PTX targets a virtual arch (sm_75); `cuModuleLoadData` JITs it
//! to the exact GPU (Turing→Blackwell) at load. GEMM/attention add per-arch PTX later.
//!
//! These kernels are correctness-first (one thread per row/block where a reduction would
//! otherwise be needed). Speed passes (block reductions, vectorized loads, CUDA graphs)
//! come after a model runs end to end — you cannot profile what does not yet produce a
//! token. Numeric equivalence to `tllm_core::ops` is proven on the CPU by
//! `tllm-kernels`' golden tests; `gpu_matches_cpu` re-checks it on real hardware.

use std::sync::Arc;

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

/// Common-ops PTX, embedded at build time. One virtual-arch module, JIT-specialized per GPU.
pub const KERNELS_PTX: &str = include_str!("../../tllm-kernels/ptx/kernels.sm_75.ptx");

const THREADS: u32 = 256;

fn grid(n: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n.div_ceil(THREADS).max(1), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 }
}

/// Loaded common-ops kernels bound to one device/stream.
pub struct Kernels {
    stream: Arc<CudaStream>,
    add: CudaFunction,
    mul: CudaFunction,
    softcap: CudaFunction,
    silu: CudaFunction,
    sqrelu: CudaFunction,
    rms_norm: CudaFunction,
    embed_gather: CudaFunction,
    dequant_q8_0: CudaFunction,
    dequant_mxfp4: CudaFunction,
    gemm_q8_0: CudaFunction,
    gemm_mxfp4: CudaFunction,
    gemm_bf16: CudaFunction,
}

impl Kernels {
    /// Load the module on `ctx` and resolve every entry point. Fails loudly if the PTX
    /// and this host code have drifted out of sync (a renamed/removed kernel).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module: Arc<CudaModule> =
            ctx.load_module(Ptx::from_src(KERNELS_PTX)).context("JIT-load common-ops PTX")?;
        let f = |name: &str| module.load_function(name).with_context(|| format!("kernel `{name}` missing from PTX"));
        Ok(Self {
            stream: ctx.default_stream(),
            add: f("add_f32")?,
            mul: f("mul_f32")?,
            softcap: f("softcap_f32")?,
            silu: f("silu_f32")?,
            sqrelu: f("sqrelu_f32")?,
            rms_norm: f("rms_norm_f32")?,
            embed_gather: f("embed_gather_f32")?,
            dequant_q8_0: f("dequant_q8_0_f32")?,
            dequant_mxfp4: f("dequant_mxfp4_f32")?,
            gemm_q8_0: f("gemm_q8_0_f32")?,
            gemm_mxfp4: f("gemm_mxfp4_f32")?,
            gemm_bf16: f("gemm_bf16_f32")?,
        })
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// `out = a + b`, elementwise.
    pub fn add(&self, out: &mut CudaSlice<f32>, a: &CudaSlice<f32>, b: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.add);
        lb.arg(out).arg(a).arg(b).arg(&n);
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `out = a * b`, elementwise.
    pub fn mul(&self, out: &mut CudaSlice<f32>, a: &CudaSlice<f32>, b: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.mul);
        lb.arg(out).arg(a).arg(b).arg(&n);
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// In-place soft-cap `cap * tanh(x / cap)`.
    pub fn softcap(&self, x: &mut CudaSlice<f32>, cap: f32, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.softcap);
        lb.arg(x).arg(&cap).arg(&n);
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `out = silu(x)`.
    pub fn silu(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.silu);
        lb.arg(out).arg(x).arg(&n);
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `out = relu(x)^2` with optional tanh clamp (`clamp <= 0` disables it).
    pub fn squared_relu(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, clamp: f32, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.sqrelu);
        lb.arg(out).arg(x).arg(&clamp).arg(&n);
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// RMSNorm each row of `x` (`n_rows × dim`) into `out`, scaled by `w` (`dim`).
    pub fn rms_norm(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.rms_norm);
        lb.arg(out).arg(x).arg(w).arg(&eps).arg(&n_rows).arg(&dim);
        unsafe { lb.launch(grid(n_rows)) }?;
        Ok(())
    }

    /// Gather `n_ids` rows of width `dim` from `table` by `ids` into `out`.
    pub fn embed_gather(
        &self,
        out: &mut CudaSlice<f32>,
        table: &CudaSlice<f32>,
        ids: &CudaSlice<u32>,
        dim: u32,
        n_ids: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.embed_gather);
        lb.arg(out).arg(table).arg(ids).arg(&dim).arg(&n_ids);
        unsafe { lb.launch(grid(n_ids * dim)) }?;
        Ok(())
    }

    /// Dequantize `n_blocks` Q8_0 blocks (34 B each) → `n_blocks*32` f32.
    pub fn dequant_q8_0(&self, out: &mut CudaSlice<f32>, blocks: &CudaSlice<u8>, n_blocks: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.dequant_q8_0);
        lb.arg(out).arg(blocks).arg(&n_blocks);
        unsafe { lb.launch(grid(n_blocks)) }?;
        Ok(())
    }

    /// Dequantize `n_blocks` MXFP4 blocks (17 B each) → `n_blocks*32` f32.
    pub fn dequant_mxfp4(&self, out: &mut CudaSlice<f32>, blocks: &CudaSlice<u8>, n_blocks: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.dequant_mxfp4);
        lb.arg(out).arg(blocks).arg(&n_blocks);
        unsafe { lb.launch(grid(n_blocks)) }?;
        Ok(())
    }

    /// `y[m, n_out] = x[m, n_in] · Wᵀ` with Q8_0 weights (`w`, row stride `(n_in/32)*34`
    /// bytes, output-major). `m == 1` is the decode GEMV.
    pub fn gemm_q8_0(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemm_q8_0);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        unsafe { lb.launch(grid(m * n_out)) }?;
        Ok(())
    }

    /// Same as [`gemm_q8_0`](Self::gemm_q8_0) with MXFP4 weights (row stride `(n_in/32)*17`).
    pub fn gemm_mxfp4(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemm_mxfp4);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        unsafe { lb.launch(grid(m * n_out)) }?;
        Ok(())
    }

    /// Same as [`gemm_q8_0`](Self::gemm_q8_0) with BF16 weights (row stride `n_in*2`).
    pub fn gemm_bf16(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemm_bf16);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        unsafe { lb.launch(grid(m * n_out)) }?;
        Ok(())
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use tllm_core::ops;

    /// On-device equivalence check. Runs only where an NVIDIA driver is present (the DSC,
    /// a GPU CI runner); a no-op on the dev box. Proves the JIT'd PTX computes what the
    /// CPU references — and the CPU-side golden tests in `tllm-kernels` — say it should.
    #[test]
    fn gpu_matches_cpu() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_matches_cpu: no NVIDIA driver on this host");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream();

        // softcap
        let host: Vec<f32> = (-200..200).map(|i| i as f32 * 0.37).collect();
        let n = host.len() as u32;
        let mut d = s.clone_htod(&host)?;
        k.softcap(&mut d, 20.0, n)?;
        s.synchronize()?;
        let got = s.clone_dtoh(&d)?;
        let mut want = host.clone();
        ops::softcap(&mut want, 20.0);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-3, "softcap gpu {g} vs cpu {w}");
        }

        // rms_norm, 3 rows × 320
        let dim = 320usize;
        let rows = 3usize;
        let x: Vec<f32> = (0..rows * dim).map(|i| (i as f32 * 0.013).sin()).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.5 + i as f32 * 0.001).collect();
        let dx = s.clone_htod(&x)?;
        let dw = s.clone_htod(&w)?;
        let mut dout = s.alloc_zeros::<f32>(rows * dim)?;
        k.rms_norm(&mut dout, &dx, &dw, 1e-6, rows as u32, dim as u32)?;
        s.synchronize()?;
        let got = s.clone_dtoh(&dout)?;
        for r in 0..rows {
            let mut row = x[r * dim..(r + 1) * dim].to_vec();
            ops::rms_norm(&mut row, &w, 1e-6);
            for (g, wv) in got[r * dim..(r + 1) * dim].iter().zip(&row) {
                assert!((g - wv).abs() < 1e-3, "rms gpu {g} vs cpu {wv}");
            }
        }

        // dequant_q8_0: build blocks, check bit-for-bit-ish (f16 scale → <1e-3)
        let mut blocks = Vec::new();
        for sidx in 0..8u32 {
            let d = half::f16::from_f32(0.02 + sidx as f32 * 0.1);
            blocks.extend_from_slice(&d.to_le_bytes());
            for j in 0..32 {
                blocks.push(((j as i32 * 5 - 64) as i8) as u8);
            }
        }
        let nb = (blocks.len() / 34) as u32;
        let db = s.clone_htod(&blocks)?;
        let mut dq = s.alloc_zeros::<f32>(nb as usize * 32)?;
        k.dequant_q8_0(&mut dq, &db, nb)?;
        s.synchronize()?;
        let got = s.clone_dtoh(&dq)?;
        let mut want = vec![0f32; nb as usize * 32];
        ops::dequant_q8_0(&blocks, &mut want);
        for (g, wv) in got.iter().zip(&want) {
            assert!((g - wv).abs() < 1e-3, "q8_0 gpu {g} vs cpu {wv}");
        }

        // GEMV decode path: y = x · Wᵀ, BF16 weights, m=1.
        let n_in = 256usize;
        let n_out = 64usize;
        let xv: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.02).cos()).collect();
        let wf: Vec<f32> = (0..n_in * n_out).map(|i| (i as f32 * 0.001).sin() - 0.3).collect();
        let wb: Vec<u8> = wf.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        let dx = s.clone_htod(&xv)?;
        let dw = s.clone_htod(&wb)?;
        let mut dy = s.alloc_zeros::<f32>(n_out)?;
        k.gemm_bf16(&mut dy, &dw, &dx, 1, n_in as u32, n_out as u32)?;
        s.synchronize()?;
        let got = s.clone_dtoh(&dy)?;
        for o in 0..n_out {
            // reference: dequant row o (bf16→f32) then dot
            let mut wrow = vec![0f32; n_in];
            ops::bf16_to_f32(&wb[o * n_in * 2..(o + 1) * n_in * 2], &mut wrow);
            let want: f32 = wrow.iter().zip(&xv).map(|(a, b)| a * b).sum();
            assert!((got[o] - want).abs() <= 1e-2 * (1.0 + want.abs()), "gemv gpu {} vs cpu {want}", got[o]);
        }
        Ok(())
    }
}
