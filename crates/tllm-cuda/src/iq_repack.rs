//! Host launcher for the lossless load-time split-plane IQ repacking kernels
//! (`crates/tllm-kernels/src/kernels/iq_repack.rs`).
//!
//! Supported formats (all 100% bit-exact, zero grid tables, 16-byte-aligned planes):
//! * `IQ3_S` -> `IQ3S4` (`qs`: 128 B/sb, `meta`: 8 B/sb, linear `2*q4 - 15`, zero LUT)
//! * `IQ3_XXS` -> `IQ3X4` (`qs`: 128 B/sb, `meta`: 8 B/sb, register `lut16`)
//! * `IQ2_{XXS,XS,S}` -> `IQ2P3` (`mag`: 64 B/sb, `sgn`: 32 B/sb, `meta`: 12 B/sb, register `prmt`)

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{sys, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use tllm_gguf::GgmlType;

const MAX_DYN_SMEM: i32 = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IqFastKind {
    S4,
    X4,
    P3,
}

impl IqFastKind {
    pub fn for_type(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::IQ3S => Some(Self::S4),
            GgmlType::IQ3XXS => Some(Self::X4),
            GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S => Some(Self::P3),
            _ => None,
        }
    }

    pub fn bytes_per_sb(self) -> usize {
        match self {
            Self::S4 | Self::X4 => 136,
            Self::P3 => 108,
        }
    }
}

pub struct RepackedWeight {
    pub kind: IqFastKind,
    pub src_ty: GgmlType,
    pub n_in: usize,
    pub n_out: usize,
    /// `qs` (128B/sb) for `S4`/`X4`, `mag` (64B/sb) for `P3`.
    pub p0: CudaSlice<u8>,
    /// `sgn` (32B/sb) for `P3`; `None` for `S4`/`X4`.
    pub p1: Option<CudaSlice<u8>>,
    /// `meta`: 8B/sb (`S4`/`X4`) or 12B/sb (`P3`).
    pub meta: CudaSlice<u8>,
}

impl RepackedWeight {
    pub fn byte_len(&self) -> usize {
        self.p0.len() + self.p1.as_ref().map_or(0, CudaSlice::len) + self.meta.len()
    }
}

pub struct IqRepackKernels {
    repack_s4: CudaFunction,
    repack_x4: CudaFunction,
    repack_p3: CudaFunction,
    m1_s4: CudaFunction,
    m1_x4: CudaFunction,
    m1_p3: CudaFunction,
    /// 1-warp-per-row `dp4a` multi-column kernels for `C = 1, 4, 8, 16`.
    mc_s4: Option<[CudaFunction; 4]>,
    mc_x4: Option<[CudaFunction; 4]>,
    mc_p3: Option<[CudaFunction; 4]>,
    mmq_s4: Option<[CudaFunction; 4]>,
    mmq_x4: Option<[CudaFunction; 4]>,
    mmq_p3: Option<[CudaFunction; 4]>,
    mmq32_s4: Option<[CudaFunction; 4]>,
    mmq32_x4: Option<[CudaFunction; 4]>,
    mmq32_p3: Option<[CudaFunction; 4]>,
}

/// Optional explicit kernel variant selector for benchmarking / tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IqRepackVariant {
    Auto,
    /// 1-warp-per-row pure `dp4a` (`m = 1..=16`).
    Mc,
    /// `ROWS=64` int8 tensor-core `mmq` (`m = 2..=64`).
    Mmq64,
    /// `ROWS=32` int8 tensor-core `mmq` with prefetched meta (`m = 2..=64`).
    Mmq32,
}

impl IqRepackKernels {
    /// Returns `None` if the embedded PTX predates the `iq_repack` kernels.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Option<Self>> {
        let (major, _) = ctx.compute_capability().unwrap_or((0, 0));
        let src = if major >= 8 { crate::ptx::KERNELS_PTX_SM80 } else { crate::ptx::KERNELS_PTX };
        if !src.contains(".entry repack_iq3s_to_s4") {
            return Ok(None);
        }
        let module = ctx.load_module(cudarc::nvrtc::Ptx::from_src(src)).context("JIT-load iq_repack PTX")?;
        let f = |n: &str| module.load_function(n).with_context(|| format!("iq_repack kernel {n}"));
        let load_opt4 = |names: [&str; 4]| -> Result<Option<[CudaFunction; 4]>> {
            if !src.contains(&format!(".entry {}", names[0])) {
                return Ok(None);
            }
            Ok(Some([f(names[0])?, f(names[1])?, f(names[2])?, f(names[3])?]))
        };
        let load_mmq = |names: [&str; 4]| -> Result<Option<[CudaFunction; 4]>> {
            if major < 8 || !src.contains(&format!(".entry {}", names[0])) {
                return Ok(None);
            }
            let fs = [f(names[0])?, f(names[1])?, f(names[2])?, f(names[3])?];
            for fun in &fs {
                fun.set_attribute(
                    sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    MAX_DYN_SMEM,
                )
                .context("iq_repack smem opt-in")?;
            }
            Ok(Some(fs))
        };
        Ok(Some(Self {
            repack_s4: f("repack_iq3s_to_s4")?,
            repack_x4: f("repack_iq3xxs_to_x4")?,
            repack_p3: f("repack_iq2_to_p3")?,
            m1_s4: f("iq3s4_m1")?,
            m1_x4: f("iq3x4_m1")?,
            m1_p3: f("iq2p3_m1")?,
            mc_s4: load_opt4(["iq3s4_w1_m1", "iq3s4_mc4", "iq3s4_mc8", "iq3s4_mc16"])?,
            mc_x4: load_opt4(["iq3x4_w1_m1", "iq3x4_mc4", "iq3x4_mc8", "iq3x4_mc16"])?,
            mc_p3: load_opt4(["iq2p3_w1_m1", "iq2p3_mc4", "iq2p3_mc8", "iq2p3_mc16"])?,
            mmq_s4: load_mmq(["iq3s4_mmq_nt1", "iq3s4_mmq_nt2", "iq3s4_mmq_nt4", "iq3s4_mmq_nt8"])?,
            mmq_x4: load_mmq(["iq3x4_mmq_nt1", "iq3x4_mmq_nt2", "iq3x4_mmq_nt4", "iq3x4_mmq_nt8"])?,
            mmq_p3: load_mmq(["iq2p3_mmq_nt1", "iq2p3_mmq_nt2", "iq2p3_mmq_nt4", "iq2p3_mmq_nt8"])?,
            mmq32_s4: load_mmq(["iq3s4_mmq32_nt1", "iq3s4_mmq32_nt2", "iq3s4_mmq32_nt4", "iq3s4_mmq32_nt8"])?,
            mmq32_x4: load_mmq(["iq3x4_mmq32_nt1", "iq3x4_mmq32_nt2", "iq3x4_mmq32_nt4", "iq3x4_mmq32_nt8"])?,
            mmq32_p3: load_mmq(["iq2p3_mmq32_nt1", "iq2p3_mmq32_nt2", "iq2p3_mmq32_nt4", "iq2p3_mmq32_nt8"])?,
        }))
    }

    /// Repack a GPU-resident raw GGUF tensor (`n_in % 256 == 0`) into a split-plane [`RepackedWeight`].
    pub fn repack(
        &self,
        s: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        src_ty: GgmlType,
        n_in: usize,
        n_out: usize,
    ) -> Result<RepackedWeight> {
        let kind = IqFastKind::for_type(src_ty).with_context(|| format!("unsupported iq_repack type {src_ty:?}"))?;
        if !n_in.is_multiple_of(256) {
            bail!("iq_repack requires n_in % 256 == 0, got {n_in}");
        }
        let total_sb = (n_out * (n_in / 256)) as u32;
        let cfg = LaunchConfig {
            grid_dim: (total_sb.div_ceil(128).max(1), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (p0, p1, meta) = match kind {
            IqFastKind::S4 => {
                let mut qs = s.alloc_zeros::<u8>(total_sb as usize * 128)?;
                let mut meta = s.alloc_zeros::<u8>(total_sb as usize * 8)?;
                let mut lb = s.launch_builder(&self.repack_s4);
                lb.arg(&mut qs).arg(&mut meta).arg(src).arg(&total_sb);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { lb.launch(cfg) }?;
                (qs, None, meta)
            }
            IqFastKind::X4 => {
                let mut qs = s.alloc_zeros::<u8>(total_sb as usize * 128)?;
                let mut meta = s.alloc_zeros::<u8>(total_sb as usize * 8)?;
                let mut lb = s.launch_builder(&self.repack_x4);
                lb.arg(&mut qs).arg(&mut meta).arg(src).arg(&total_sb);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { lb.launch(cfg) }?;
                (qs, None, meta)
            }
            IqFastKind::P3 => {
                let mut mag = s.alloc_zeros::<u8>(total_sb as usize * 64)?;
                let mut sgn = s.alloc_zeros::<u8>(total_sb as usize * 32)?;
                let mut meta = s.alloc_zeros::<u8>(total_sb as usize * 12)?;
                let tid = src_ty as u32;
                let mut lb = s.launch_builder(&self.repack_p3);
                lb.arg(&mut mag).arg(&mut sgn).arg(&mut meta).arg(src).arg(&tid).arg(&total_sb);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { lb.launch(cfg) }?;
                (mag, Some(sgn), meta)
            }
        };
        Ok(RepackedWeight { kind, src_ty, n_in, n_out, p0, p1, meta })
    }

    /// Run `y[m, n_out] = act[m, n_in] · W^T` for `m == 1` (`dp4a`) or `2 <= m <= 64` (`mc`/`mma`).
    pub fn gemm(
        &self,
        s: &Arc<CudaStream>,
        y: &mut CudaSlice<f32>,
        w: &RepackedWeight,
        act: &CudaSlice<u8>,
        m: u32,
    ) -> Result<bool> {
        self.gemm_with(s, y, w, act, m, IqRepackVariant::Auto)
    }

    /// Run `y[m, n_out] = act[m, n_in] · W^T` using an explicit [`IqRepackVariant`].
    pub fn gemm_with(
        &self,
        s: &Arc<CudaStream>,
        y: &mut CudaSlice<f32>,
        w: &RepackedWeight,
        act: &CudaSlice<u8>,
        m: u32,
        variant: IqRepackVariant,
    ) -> Result<bool> {
        let (n_in, n_out) = (w.n_in as u32, w.n_out as u32);
        let use_mc = match variant {
            IqRepackVariant::Mc => (1..=16).contains(&m),
            IqRepackVariant::Auto => (2..=16).contains(&m),
            IqRepackVariant::Mmq64 | IqRepackVariant::Mmq32 => false,
        };
        if use_mc {
            let bucket = match m {
                0..=1 => 0,
                2..=4 => 1,
                5..=8 => 2,
                _ => 3,
            };
            let cfg =
                LaunchConfig { grid_dim: (n_out.div_ceil(4).max(1), 1, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 };
            match w.kind {
                IqFastKind::S4 => {
                    let Some(fs) = &self.mc_s4 else { return Ok(false) };
                    let mut lb = s.launch_builder(&fs[bucket]);
                    lb.arg(y).arg(&w.p0).arg(&w.meta).arg(act).arg(&m).arg(&n_in).arg(&n_out);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { lb.launch(cfg) }?;
                }
                IqFastKind::X4 => {
                    let Some(fs) = &self.mc_x4 else { return Ok(false) };
                    let mut lb = s.launch_builder(&fs[bucket]);
                    lb.arg(y).arg(&w.p0).arg(&w.meta).arg(act).arg(&m).arg(&n_in).arg(&n_out);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { lb.launch(cfg) }?;
                }
                IqFastKind::P3 => {
                    let Some(fs) = &self.mc_p3 else { return Ok(false) };
                    let sgn = w.p1.as_ref().expect("P3 has sgn");
                    let mut lb = s.launch_builder(&fs[bucket]);
                    lb.arg(y).arg(&w.p0).arg(sgn).arg(&w.meta).arg(act).arg(&m).arg(&n_in).arg(&n_out);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { lb.launch(cfg) }?;
                }
            }
            return Ok(true);
        }
        if m == 1 {
            let cfg = LaunchConfig { grid_dim: (n_out.max(1), 1, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 };
            match w.kind {
                IqFastKind::S4 => {
                    let mut lb = s.launch_builder(&self.m1_s4);
                    lb.arg(y).arg(&w.p0).arg(&w.meta).arg(act).arg(&n_in).arg(&n_out);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { lb.launch(cfg) }?;
                }
                IqFastKind::X4 => {
                    let mut lb = s.launch_builder(&self.m1_x4);
                    lb.arg(y).arg(&w.p0).arg(&w.meta).arg(act).arg(&n_in).arg(&n_out);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { lb.launch(cfg) }?;
                }
                IqFastKind::P3 => {
                    let sgn = w.p1.as_ref().expect("P3 has sgn");
                    let mut lb = s.launch_builder(&self.m1_p3);
                    lb.arg(y).arg(&w.p0).arg(sgn).arg(&w.meta).arg(act).arg(&n_in).arg(&n_out);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { lb.launch(cfg) }?;
                }
            }
            return Ok(true);
        }
        if !(2..=64).contains(&m) {
            return Ok(false);
        }
        let (bucket, nt) = match m {
            0..=8 => (0, 1u32),
            9..=16 => (1, 2),
            17..=32 => (2, 4),
            _ => (3, 8),
        };
        let raw_row = match w.kind {
            IqFastKind::S4 | IqFastKind::X4 => 128u32,
            IqFastKind::P3 => 96,
        };
        let use_r32 = matches!(variant, IqRepackVariant::Mmq32 | IqRepackVariant::Auto) && self.mmq32_s4.is_some();
        let (rows, threads) = if use_r32 { (32u32, 64u32) } else { (64u32, 128u32) };
        let smem = 2 * rows * raw_row + 2 * 336 * 8 * nt;
        let cfg = LaunchConfig {
            grid_dim: (n_out.div_ceil(rows).max(1), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: smem,
        };
        match w.kind {
            IqFastKind::S4 => {
                let Some(fs) = (if use_r32 { &self.mmq32_s4 } else { &self.mmq_s4 }) else { return Ok(false) };
                let mut lb = s.launch_builder(&fs[bucket]);
                lb.arg(y).arg(&w.p0).arg(&w.meta).arg(act).arg(&m).arg(&n_in).arg(&n_out);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { lb.launch(cfg) }?;
            }
            IqFastKind::X4 => {
                let Some(fs) = (if use_r32 { &self.mmq32_x4 } else { &self.mmq_x4 }) else { return Ok(false) };
                let mut lb = s.launch_builder(&fs[bucket]);
                lb.arg(y).arg(&w.p0).arg(&w.meta).arg(act).arg(&m).arg(&n_in).arg(&n_out);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { lb.launch(cfg) }?;
            }
            IqFastKind::P3 => {
                let Some(fs) = (if use_r32 { &self.mmq32_p3 } else { &self.mmq_p3 }) else { return Ok(false) };
                let sgn = w.p1.as_ref().expect("P3 has sgn");
                let mut lb = s.launch_builder(&fs[bucket]);
                lb.arg(y).arg(&w.p0).arg(sgn).arg(&w.meta).arg(act).arg(&m).arg(&n_in).arg(&n_out);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { lb.launch(cfg) }?;
            }
        }
        Ok(true)
    }
}
