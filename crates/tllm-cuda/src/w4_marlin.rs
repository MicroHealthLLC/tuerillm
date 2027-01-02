//! Host wrapper for the `nvcc`-compiled canonical `TLLM-W4` Marlin W4A16 compute engine
//! (`kernels/cuda/tllm_w4_marlin.cu` + `kernels/cuda/tllm_w4_repack.cu`).
//!
//! Decouples GGUF/safetensors storage formats from compute layouts across all 14 priority
//! models (`docs/UNIFIED_W4_W8_ARCHITECTURE.md`): any supported 2/3/4-bit weight matrix
//! repacks directly on GPU in one pass into canonical `(q4, scales, mins)` Marlin tiles
//! and executes through a single zero-barrier `mma.m16n8k16` `f16` tensor-core kernel.

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use tllm_core::w4w8::{W4LutKind, W4Shape};
use tllm_gguf::GgmlType;

/// Embedded `nvcc`-compiled PTX (`sm_80`+ compatible; JIT-specialized per GPU at load).
pub const W4_MARLIN_PTX: &str = include_str!("../ptx/tllm_w4_marlin.sm_86.ptx");
pub const W4_REPACK_PTX: &str = include_str!("../ptx/tllm_w4_repack.sm_86.ptx");
pub const W8_PTX: &str = include_str!("../ptx/tllm_w8.sm_86.ptx");
pub const CQ4K_PTX: &str = include_str!("../ptx/tllm_compact_q4k.sm_86.ptx");
pub const I8TC_PTX: &str = include_str!("../ptx/tllm_int8_marlin.sm_86.ptx");
pub const I8MOE_PTX: &str = include_str!("../ptx/tllm_int8_moe.sm_86.ptx");
pub const IQ2XXS_MOE_PTX: &str = include_str!("../ptx/tllm_iq2xxs_moe.sm_86.ptx");
pub const FP8_SM86_PTX: &str = include_str!("../ptx/tllm_int8_fp8.sm_86.ptx");
pub const FP8_SM89_PTX: &str = include_str!("../ptx/tllm_int8_fp8.sm_89.ptx");

/// Loaded `TLLM-INT8` Grouped-by-Expert (`BM=16`) Tensor-Core MoE kernel suite.
/// Reuses the exact same `(p0, p1, p2)` weight layout as `I8tcWeight` for zero-repack
/// desktop VRAM/RAM/NVMe expert streaming across all 10 MoE priority models.
pub struct I8MoeKernels {
    sort: CudaFunction,
    grp: [CudaFunction; 21],
    grp_acc: [CudaFunction; 21],
    grp_sqrelu_q8: [CudaFunction; 21],
    m1: [CudaFunction; 21],
    m1_acc: [CudaFunction; 21],
    m1x2: [CudaFunction; 21],
    m1x2_acc: [CudaFunction; 21],
    m1x2_sqrelu_q8: [CudaFunction; 21],
    w16_sqrelu_q8: [CudaFunction; 4], // [Q8_0, Q4K, Q5_0, Q5_1]
    m1x4: [CudaFunction; 3],          // [Q4K, Q5_0, Q5_1]
    m1x4_acc: [CudaFunction; 3],      // [Q4K, Q5_0, Q5_1]
}

impl I8MoeKernels {
    /// Returns `Ok(None)` on pre-Ampere GPUs (`cc < 8.0`).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Option<Self>> {
        let (major, _) = ctx.compute_capability().unwrap_or((0, 0));
        if major < 8 {
            return Ok(None);
        }
        let m = ctx.load_module(cudarc::nvrtc::Ptx::from_src(I8MOE_PTX)).context("load tllm_int8_moe PTX")?;
        const SUFFIXES: [&str; 21] = [
            "q8_0", "q4k", "iq3s", "iq3xxs", "iq4xs", "iq2xxs", "iq2", "q2k", "q3k", "iq1s", "iq1m", "q2_0", "nvfp4",
            "q5_0", "q1_0", "q5k", "q6k", "q4_0", "iq4nl", "mxfp4", "q5_1",
        ];
        let load21 = |prefix: &str, tail: &str| -> Result<[CudaFunction; 21]> {
            let mut v = Vec::with_capacity(21);
            for sfx in SUFFIXES {
                v.push(m.load_function(&format!("{prefix}{sfx}{tail}"))?);
            }
            Ok(v.try_into().expect("21 kinds"))
        };
        Ok(Some(Self {
            sort: m.load_function("tllm_i8_moe_sort")?,
            grp: load21("tllm_i8_moe_", "")?,
            grp_acc: load21("tllm_i8_moe_", "_acc")?,
            grp_sqrelu_q8: load21("tllm_i8_moe_", "_sqrelu_q8")?,
            m1: load21("tllm_i8_moe_m1_", "")?,
            m1_acc: load21("tllm_i8_moe_m1_", "_acc")?,
            m1x2: load21("tllm_i8_moe_m1x2_", "")?,
            m1x2_acc: load21("tllm_i8_moe_m1x2_", "_acc")?,
            m1x2_sqrelu_q8: load21("tllm_i8_moe_m1x2_", "_sqrelu_q8")?,
            w16_sqrelu_q8: [
                m.load_function("tllm_i8_moe_m1x2w16_q8_0_sqrelu_q8")?,
                m.load_function("tllm_i8_moe_m1x2w16_q4k_sqrelu_q8")?,
                m.load_function("tllm_i8_moe_m1x2w16_q5_0_sqrelu_q8")?,
                m.load_function("tllm_i8_moe_m1x2w16_q5_1_sqrelu_q8")?,
            ],
            m1x4: [
                m.load_function("tllm_i8_moe_m1x4_q4k")?,
                m.load_function("tllm_i8_moe_m1x4_q5_0")?,
                m.load_function("tllm_i8_moe_m1x4_q5_1")?,
            ],
            m1x4_acc: [
                m.load_function("tllm_i8_moe_m1x4_q4k_acc")?,
                m.load_function("tllm_i8_moe_m1x4_q5_0_acc")?,
                m.load_function("tllm_i8_moe_m1x4_q5_1_acc")?,
            ],
        }))
    }

    /// Fused `relu(x)^2` + `ActQ8` epilogue toggle (`TLLM_I8_MOE_SQRELU_Q8=0` disables for A/B).
    pub fn sqrelu_q8_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("TLLM_I8_MOE_SQRELU_Q8").map_or(true, |v| v != "0"))
    }

    /// Sort `n_pairs = M * top_k` routed `(tok, slot)` pairs into `BM=16` expert tiles.
    /// `tiles` must hold `(n_experts + n_pairs.div_ceil(16) + 1) * 4` `u32`s (`uint4` per tile).
    pub fn sort_pairs(
        &self,
        s: &Arc<CudaStream>,
        perm: &mut CudaSlice<u32>,
        tiles: &mut CudaSlice<u32>,
        tmeta: &mut CudaSlice<u32>,
        eids: &CudaSlice<u32>,
        n_experts: usize,
        n_pairs: usize,
    ) -> Result<usize> {
        // Exact mathematical upper bound: at most min(n_experts, n_pairs) non-empty bins
        // contribute a partial tile, plus at most floor(n_pairs / 16) full tiles total.
        // Cuts empty CTAs by 32x-64x at m=1 (e.g. 514 -> 8 for NemoChonk-95B, 258 -> 8 for Qwen4-35B)!
        let max_tiles = n_experts.min(n_pairs) + n_pairs / 16;
        let (ne_i, np_i, tm_i) = (n_experts as i32, n_pairs as i32, 16i32);
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = s.launch_builder(&self.sort);
        lb.arg(perm).arg(tiles).arg(tmeta).arg(eids).arg(&ne_i).arg(&np_i).arg(&tm_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(max_tiles)
    }

    /// Launch grouped `BM=16` INT8 Tensor-Core MoE directly on `ActQ8` activations.
    /// When `accum_out = true`, atomically accumulates weighted outputs into `out[pair / top_k, n_out]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_grouped(
        &self,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        out: &mut CudaSlice<f32>,
        act_q8: &CudaSlice<u8>,
        tiles: &CudaSlice<u32>,
        tmeta: &CudaSlice<u32>,
        perm: &CudaSlice<u32>,
        p0_ptrs: &CudaSlice<u64>,
        p1_ptrs: &CudaSlice<u64>,
        p2_ptrs: Option<&CudaSlice<u64>>,
        weights: Option<&CudaSlice<f32>>,
        k: usize,
        n_out: usize,
        top_k: usize,
        max_tiles: usize,
        x_per_pair: bool,
        accum_out: bool,
    ) -> Result<()> {
        let idx = kind as usize;
        if idx >= self.grp.len() {
            bail!("tllm_int8_moe: unsupported kind {kind:?}");
        }
        let f = if accum_out { &self.grp_acc[idx] } else { &self.grp[idx] };
        let cfg = LaunchConfig {
            grid_dim: (n_out.div_ceil(64) as u32, max_tiles as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 3 * 1024 * 4,
        };
        let (k_i, n_i, tk_i, xpp_i) = (k as i32, n_out as i32, top_k as i32, x_per_pair as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(f);
        lb.arg(out).arg(act_q8).arg(tiles).arg(tmeta).arg(perm).arg(p0_ptrs).arg(p1_ptrs);
        if let Some(p2) = p2_ptrs {
            lb.arg(p2);
        } else {
            lb.arg(&null_ptr);
        }
        if let Some(w) = weights {
            lb.arg(w);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&k_i).arg(&n_i).arg(&tk_i).arg(&xpp_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Launch grouped `BM=16` INT8 Tensor-Core MoE with fused `relu(x)^2` + `ActQ8` epilogue,
    /// writing 40-byte `ActQ8` blocks directly to `out_act` (eliminates FP32 intermediate buffer,
    /// `sqrelu_inplace`, and `quantize_act_q8`!). Requires `n_out % 32 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_grouped_sqrelu_q8(
        &self,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        out_act: &mut CudaSlice<u8>,
        act_q8: &CudaSlice<u8>,
        tiles: &CudaSlice<u32>,
        tmeta: &CudaSlice<u32>,
        perm: &CudaSlice<u32>,
        p0_ptrs: &CudaSlice<u64>,
        p1_ptrs: &CudaSlice<u64>,
        p2_ptrs: Option<&CudaSlice<u64>>,
        k: usize,
        n_out: usize,
        top_k: usize,
        max_tiles: usize,
        x_per_pair: bool,
    ) -> Result<()> {
        let idx = kind as usize;
        if idx >= self.grp_sqrelu_q8.len() {
            bail!("tllm_int8_moe_sqrelu_q8: unsupported kind {kind:?}");
        }
        if !n_out.is_multiple_of(32) {
            bail!("tllm_int8_moe_sqrelu_q8: n_out={n_out} must be a multiple of 32");
        }
        let cfg = LaunchConfig {
            grid_dim: (n_out.div_ceil(64) as u32, max_tiles as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 3 * 1024 * 4,
        };
        let (k_i, n_i, tk_i, xpp_i) = (k as i32, n_out as i32, top_k as i32, x_per_pair as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(&self.grp_sqrelu_q8[idx]);
        lb.arg(out_act).arg(act_q8).arg(tiles).arg(tmeta).arg(perm).arg(p0_ptrs).arg(p1_ptrs);
        if let Some(p2) = p2_ptrs {
            lb.arg(p2);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&null_ptr).arg(&k_i).arg(&n_i).arg(&tk_i).arg(&xpp_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Max batch `m` for zero-sort multi-token `m1x2` MoE dispatch on sparse MoE (`n_exp >= 64`).
    /// Wave 12C live A/B showed grouped `i8m_grp_impl` + fused `sqrelu_q8` beats multi-token `m1x2`
    /// on correlated speculative/batched routing (`252.4` vs `208.4` on Cascade-3 EP2 + DF2), so
    /// default is `1` (opt-in via `TLLM_I8_MOE_M1X2_MAX_M=<m>`).
    pub fn m1x2_max_m() -> usize {
        static MAX_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MAX_M.get_or_init(|| std::env::var("TLLM_I8_MOE_M1X2_MAX_M").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
    }

    fn w16_idx(kind: I8tcKind) -> Option<usize> {
        match kind {
            I8tcKind::Q8_0 => Some(0),
            I8tcKind::Q4K => Some(1),
            I8tcKind::Q5_0 => Some(2),
            I8tcKind::Q5_1 => Some(3),
            _ => None,
        }
    }

    fn m1x4_idx(kind: I8tcKind) -> Option<usize> {
        match kind {
            I8tcKind::Q4K => Some(0),
            I8tcKind::Q5_0 => Some(1),
            I8tcKind::Q5_1 => Some(2),
            _ => None,
        }
    }

    /// 16-warp `m1x2w16_sqrelu_q8` toggle (`TLLM_I8_MOE_W16=1|all`; default `0` after live A/B
    /// showed 8-warp `m1x2` beat 16-warp on Cascade-3 EP2: `210.8` vs `204.9` tok/s).
    fn w16_mode() -> u8 {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("TLLM_I8_MOE_W16").as_deref() {
            Ok("1") => 1,
            Ok("all") | Ok("ALL") => 2,
            _ => 0,
        })
    }

    /// 16-col `m1x4` toggle for `M=1` `Q4_K`/`Q5_0`/`Q5_1` MoE `down` & `down_sh`
    /// (`TLLM_I8_MOE_M1X4=1|all`; default `0` after live A/B showed `m1x2` beat `m1x4` on Cascade-3).
    fn m1x4_mode() -> u8 {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("TLLM_I8_MOE_M1X4").as_deref() {
            Ok("1") => 1,
            Ok("all") | Ok("ALL") => 2,
            _ => 0,
        })
    }

    /// Launch 16-col `m1x4` (`256 threads, 16 cols/CTA`) for `M=1` `Q4_K`/`Q5_0`/`Q5_1` single-expert
    /// or low-CTA projections (returns `Ok(false)` if unsupported or disabled).
    #[allow(clippy::too_many_arguments)]
    pub fn try_launch_m1x4(
        &self,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        out: &mut CudaSlice<f32>,
        act_q8: &CudaSlice<u8>,
        eids: &CudaSlice<u32>,
        p0_ptrs: &CudaSlice<u64>,
        p1_ptrs: &CudaSlice<u64>,
        p2_ptrs: Option<&CudaSlice<u64>>,
        weights: Option<&CudaSlice<f32>>,
        k: usize,
        n_out: usize,
        top_k: usize,
        x_per_pair: bool,
        accum_out: bool,
        world: usize,
    ) -> Result<bool> {
        let mode = Self::m1x4_mode();
        if mode == 0 || n_out == 0 || !n_out.is_multiple_of(64) {
            return Ok(false);
        }
        let Some(m4) = Self::m1x4_idx(kind) else {
            return Ok(false);
        };
        let active_k = top_k.div_ceil(world.max(1));
        if mode != 2 && (n_out / 32) * active_k > 128 {
            return Ok(false);
        }
        let f = if accum_out { &self.m1x4_acc[m4] } else { &self.m1x4[m4] };
        let cfg = LaunchConfig {
            grid_dim: ((n_out / 16) as u32, top_k as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 7 * 16 * 4,
        };
        let (k_i, n_i, xpp_i) = (k as i32, n_out as i32, x_per_pair as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(f);
        lb.arg(out).arg(act_q8).arg(eids).arg(p0_ptrs).arg(p1_ptrs);
        if let Some(p2) = p2_ptrs {
            lb.arg(p2);
        } else {
            lb.arg(&null_ptr);
        }
        if let Some(w) = weights {
            lb.arg(w);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&k_i).arg(&n_i).arg(&xpp_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(true)
    }

    /// Launch zero-sort `m1x2` MoE `up` with fused `relu(x)^2` + `ActQ8` epilogue for `m >= 1`
    /// (`n_pairs = m * top_k` slots; `xpp_code = 0` for `m == 1`, `top_k` for `m >= 2`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_m1x2_sqrelu_q8_multi(
        &self,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        out_act: &mut CudaSlice<u8>,
        act_q8: &CudaSlice<u8>,
        eids: &CudaSlice<u32>,
        p0_ptrs: &CudaSlice<u64>,
        p1_ptrs: &CudaSlice<u64>,
        p2_ptrs: Option<&CudaSlice<u64>>,
        k: usize,
        n_out: usize,
        m: usize,
        top_k: usize,
    ) -> Result<()> {
        let idx = kind as usize;
        if idx >= self.m1x2_sqrelu_q8.len() {
            bail!("tllm_int8_moe_m1x2_sqrelu_q8: unsupported kind {kind:?}");
        }
        if n_out == 0 || !n_out.is_multiple_of(64) {
            bail!("tllm_int8_moe_m1x2_sqrelu_q8: n_out={n_out} must be a non-zero multiple of 64");
        }
        let n_pairs = m * top_k;
        let xpp_i: i32 = if m == 1 { 0 } else { top_k as i32 };
        let cfg = LaunchConfig {
            grid_dim: ((n_out / 32) as u32, n_pairs as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 8 * 32 * 4,
        };
        let (k_i, n_i) = (k as i32, n_out as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(&self.m1x2_sqrelu_q8[idx]);
        lb.arg(out_act).arg(act_q8).arg(eids).arg(p0_ptrs).arg(p1_ptrs);
        if let Some(p2) = p2_ptrs {
            lb.arg(p2);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&null_ptr).arg(&k_i).arg(&n_i).arg(&xpp_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Launch zero-sort `m1x2_acc` MoE `down` for `m >= 1` (`n_pairs = m * top_k` slots,
    /// reading `inter_act[slot]` and atomically accumulating into `out[slot / top_k, col]`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_m1x2_down_multi(
        &self,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        out: &mut CudaSlice<f32>,
        act_q8: &CudaSlice<u8>,
        eids: &CudaSlice<u32>,
        p0_ptrs: &CudaSlice<u64>,
        p1_ptrs: &CudaSlice<u64>,
        p2_ptrs: Option<&CudaSlice<u64>>,
        weights: &CudaSlice<f32>,
        k: usize,
        n_out: usize,
        m: usize,
        top_k: usize,
    ) -> Result<()> {
        let idx = kind as usize;
        if idx >= self.m1x2_acc.len() {
            bail!("tllm_int8_moe_m1x2_acc: unsupported kind {kind:?}");
        }
        if n_out == 0 || !n_out.is_multiple_of(64) {
            bail!("tllm_int8_moe_m1x2_acc: n_out={n_out} must be a non-zero multiple of 64");
        }
        let n_pairs = m * top_k;
        let xpp_i: i32 = if m == 1 { 1 } else { -(top_k as i32) };
        let cfg = LaunchConfig {
            grid_dim: ((n_out / 32) as u32, n_pairs as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 7 * 32 * 4,
        };
        let (k_i, n_i) = (k as i32, n_out as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(&self.m1x2_acc[idx]);
        lb.arg(out).arg(act_q8).arg(eids).arg(p0_ptrs).arg(p1_ptrs);
        if let Some(p2) = p2_ptrs {
            lb.arg(p2);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(weights).arg(&k_i).arg(&n_i).arg(&xpp_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Launch zero-sort `M=1` `m1x2` (`32 cols/CTA = 1 exact ActQ8 block`) MoE `up` with fused
    /// `relu(x)^2` + `ActQ8` epilogue directly into `out_act` (zero FP32 intermediate traffic,
    /// zero `sqrelu_inplace` / `quantize_act_q8` launches!). Requires `n_out % 64 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_m1_sqrelu_q8(
        &self,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        out_act: &mut CudaSlice<u8>,
        act_q8: &CudaSlice<u8>,
        eids: &CudaSlice<u32>,
        p0_ptrs: &CudaSlice<u64>,
        p1_ptrs: &CudaSlice<u64>,
        p2_ptrs: Option<&CudaSlice<u64>>,
        k: usize,
        n_out: usize,
        top_k: usize,
        x_per_pair: bool,
    ) -> Result<()> {
        let idx = kind as usize;
        if idx >= self.m1x2_sqrelu_q8.len() {
            bail!("tllm_int8_moe_m1x2_sqrelu_q8: unsupported kind {kind:?}");
        }
        if n_out == 0 || !n_out.is_multiple_of(64) {
            bail!("tllm_int8_moe_m1x2_sqrelu_q8: n_out={n_out} must be a non-zero multiple of 64");
        }
        let w16_m = Self::w16_mode();
        if w16_m != 0 {
            if let Some(wi) = Self::w16_idx(kind) {
                if w16_m == 2 || (n_out / 32) * top_k <= 128 {
                    let cfg = LaunchConfig {
                        grid_dim: ((n_out / 32) as u32, top_k as u32, 1),
                        block_dim: (512, 1, 1),
                        shared_mem_bytes: 16 * 32 * 4,
                    };
                    let (k_i, n_i, xpp_i) = (k as i32, n_out as i32, x_per_pair as i32);
                    let null_ptr: u64 = 0;
                    let mut lb = s.launch_builder(&self.w16_sqrelu_q8[wi]);
                    lb.arg(out_act).arg(act_q8).arg(eids).arg(p0_ptrs).arg(p1_ptrs);
                    if let Some(p2) = p2_ptrs {
                        lb.arg(p2);
                    } else {
                        lb.arg(&null_ptr);
                    }
                    lb.arg(&k_i).arg(&n_i).arg(&xpp_i);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { lb.launch(cfg) }?;
                    return Ok(());
                }
            }
        }
        let cfg = LaunchConfig {
            grid_dim: ((n_out / 32) as u32, top_k as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 8 * 32 * 4,
        };
        let (k_i, n_i, xpp_i) = (k as i32, n_out as i32, x_per_pair as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(&self.m1x2_sqrelu_q8[idx]);
        lb.arg(out_act).arg(act_q8).arg(eids).arg(p0_ptrs).arg(p1_ptrs);
        if let Some(p2) = p2_ptrs {
            lb.arg(p2);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&null_ptr).arg(&k_i).arg(&n_i).arg(&xpp_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
    /// - `0`: disabled (always use 64-col, 4-warp `m1`)
    /// - `1` (default): enabled when `n_out % 64 == 0 && (n_out / 64) * active_k < 256`
    ///   where `active_k = top_k.div_ceil(world.max(1))`
    /// - `2` (`all`): enabled for all `n_out % 64 == 0`
    fn m1x2_mode() -> u8 {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("TLLM_I8_MOE_M1X2").as_deref() {
            Ok("0") => 0,
            Ok("all") | Ok("ALL") => 2,
            _ => 1,
        })
    }

    /// Launch zero-sort, zero-atomic `M=1` `dp4a` MoE decode directly on `ActQ8` activations.
    /// Skips `tllm_i8_moe_sort` and `memset_zeros` for non-accumulating (`gate`/`up`) projections.
    /// Delegates to [`Self::launch_m1_with_world`] with `world = 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_m1(
        &self,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        out: &mut CudaSlice<f32>,
        act_q8: &CudaSlice<u8>,
        eids: &CudaSlice<u32>,
        p0_ptrs: &CudaSlice<u64>,
        p1_ptrs: &CudaSlice<u64>,
        p2_ptrs: Option<&CudaSlice<u64>>,
        weights: Option<&CudaSlice<f32>>,
        k: usize,
        n_out: usize,
        top_k: usize,
        x_per_pair: bool,
        accum_out: bool,
    ) -> Result<()> {
        self.launch_m1_with_world(
            s, kind, out, act_q8, eids, p0_ptrs, p1_ptrs, p2_ptrs, weights, k, n_out, top_k, x_per_pair, accum_out, 1,
        )
    }

    /// Launch zero-sort, zero-atomic `M=1` `dp4a` MoE decode directly on `ActQ8` activations,
    /// using EP-aware active expert count (`top_k.div_ceil(world.max(1))`) for the `m1x2`
    /// split-CTA threshold (`(n_out / 64) * active_k < 256`, `n_out % 64 == 0`).
    /// `TLLM_I8_MOE_M1X2=0` disables; `TLLM_I8_MOE_M1X2=all` overrides the CTA cap.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_m1_with_world(
        &self,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        out: &mut CudaSlice<f32>,
        act_q8: &CudaSlice<u8>,
        eids: &CudaSlice<u32>,
        p0_ptrs: &CudaSlice<u64>,
        p1_ptrs: &CudaSlice<u64>,
        p2_ptrs: Option<&CudaSlice<u64>>,
        weights: Option<&CudaSlice<f32>>,
        k: usize,
        n_out: usize,
        top_k: usize,
        x_per_pair: bool,
        accum_out: bool,
        world: usize,
    ) -> Result<()> {
        let idx = kind as usize;
        if idx >= self.m1.len() {
            bail!("tllm_int8_moe_m1: unsupported kind {kind:?}");
        }
        if self.try_launch_m1x4(
            s, kind, out, act_q8, eids, p0_ptrs, p1_ptrs, p2_ptrs, weights, k, n_out, top_k, x_per_pair, accum_out,
            world,
        )? {
            return Ok(());
        }
        let mode = Self::m1x2_mode();
        let active_k = top_k.div_ceil(world.max(1));
        let use_m1x2 =
            mode != 0 && n_out > 0 && n_out.is_multiple_of(64) && (mode == 2 || (n_out / 64) * active_k < 256);
        let (f, cfg) = if use_m1x2 {
            let f = if accum_out { &self.m1x2_acc[idx] } else { &self.m1x2[idx] };
            let cfg = LaunchConfig {
                grid_dim: ((n_out / 32) as u32, top_k as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 7 * 32 * 4,
            };
            (f, cfg)
        } else {
            let f = if accum_out { &self.m1_acc[idx] } else { &self.m1[idx] };
            let cfg = LaunchConfig {
                grid_dim: (n_out.div_ceil(64) as u32, top_k as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 3 * 64 * 4,
            };
            (f, cfg)
        };
        let (k_i, n_i, xpp_i) = (k as i32, n_out as i32, x_per_pair as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(f);
        lb.arg(out).arg(act_q8).arg(eids).arg(p0_ptrs).arg(p1_ptrs);
        if let Some(p2) = p2_ptrs {
            lb.arg(p2);
        } else {
            lb.arg(&null_ptr);
        }
        if let Some(w) = weights {
            lb.arg(w);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&k_i).arg(&n_i).arg(&xpp_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

/// Enable native `66 B / 256` `IQ2_XXS` MoE kernels (`TLLM_NATIVE_IQ2XXS=1` opts in).
/// Defaults OFF until Wave 11 kernel tuning beats unified `TLLM-INT8` in live A/B
/// (Wave 10C A/B on `4× A5000`: `Ling-3.2-air` PP4 was `87.4/200.0/485.1` native vs
/// `89.0/224.1/545.2` unified; `Hy4.1-Flash` EP4 was `38.0/92.4/193.7` vs `38.1/88.9/195.2`).
pub fn native_iq2xxs_enabled() -> bool {
    std::env::var("TLLM_NATIVE_IQ2XXS").is_ok_and(|v| v == "1")
}

/// True when an MoE layer's `(gate, up, down)` expert tensors qualify for native `66 B / 256`
/// `IQ2_XXS` execution (reuses `tllm_i8_moe_sort`, so `n_experts <= 512`).
pub fn is_native_iq2xxs_moe(g: GgmlType, u: GgmlType, d: GgmlType, k_gu: usize, k_d: usize, n_experts: usize) -> bool {
    n_experts <= 512
        && g == GgmlType::IQ2XXS
        && u == GgmlType::IQ2XXS
        && d == GgmlType::IQ2XXS
        && k_gu > 0
        && k_d > 0
        && k_gu.is_multiple_of(256)
        && k_d.is_multiple_of(256)
}

/// Loaded native `66 B / 256` `IQ2_XXS` MoE kernel suite (`m1`, `m1x2`, `grp`, plus `_acc`).
/// Reads raw GGUF `IQ2_XXS` expert blobs directly in VRAM (1.606× less DRAM traffic & 37.7% less VRAM).
pub struct Iq2XxsNativeKernels {
    m1: CudaFunction,
    m1_acc: CudaFunction,
    m1x2: CudaFunction,
    m1x2_acc: CudaFunction,
    grp: CudaFunction,
    grp_acc: CudaFunction,
}

impl Iq2XxsNativeKernels {
    /// Returns `Ok(None)` on pre-Ampere GPUs (`cc < 8.0`).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Option<Self>> {
        let (major, _) = ctx.compute_capability().unwrap_or((0, 0));
        if major < 8 {
            return Ok(None);
        }
        let m = ctx.load_module(cudarc::nvrtc::Ptx::from_src(IQ2XXS_MOE_PTX)).context("load tllm_iq2xxs_moe PTX")?;
        Ok(Some(Self {
            m1: m.load_function("tllm_iq2xxs_moe_m1")?,
            m1_acc: m.load_function("tllm_iq2xxs_moe_m1_acc")?,
            m1x2: m.load_function("tllm_iq2xxs_moe_m1x2")?,
            m1x2_acc: m.load_function("tllm_iq2xxs_moe_m1x2_acc")?,
            grp: m.load_function("tllm_iq2xxs_moe_grp")?,
            grp_acc: m.load_function("tllm_iq2xxs_moe_grp_acc")?,
        }))
    }

    /// Launch zero-sort native `IQ2_XXS` `M=1` `dp4a` MoE kernel directly on `ActQ8` activations.
    /// Uses EP-aware active expert count (`top_k.div_ceil(world.max(1))`) to pick `m1x2`
    /// (`16 cols/CTA, 128 threads`) vs `m1` (`32 cols/CTA, 256 threads`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_iq2xxs_m1_with_world(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        act_q8: &CudaSlice<u8>,
        eids: &CudaSlice<u32>,
        ptrs: &CudaSlice<u64>,
        weights: Option<&CudaSlice<f32>>,
        k: usize,
        n_out: usize,
        top_k: usize,
        x_per_pair: bool,
        accum_out: bool,
        world: usize,
    ) -> Result<()> {
        if n_out == 0 || top_k == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(256) {
            bail!("tllm_iq2xxs_moe_m1: k={k} must be a multiple of 256");
        }
        let mode = I8MoeKernels::m1x2_mode();
        let active_k = top_k.div_ceil(world.max(1));
        let use_m1x2 = mode != 0 && (mode == 2 || n_out.div_ceil(32) * active_k < 256);
        let (f, cfg) = if use_m1x2 {
            let f = if accum_out { &self.m1x2_acc } else { &self.m1x2 };
            let cfg = LaunchConfig {
                grid_dim: (n_out.div_ceil(16) as u32, top_k as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 2048,
            };
            (f, cfg)
        } else {
            let f = if accum_out { &self.m1_acc } else { &self.m1 };
            let cfg = LaunchConfig {
                grid_dim: (n_out.div_ceil(32) as u32, top_k as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 2048,
            };
            (f, cfg)
        };
        let (k_i, n_i, xpp_i) = (k as i32, n_out as i32, x_per_pair as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(f);
        lb.arg(out).arg(act_q8).arg(eids).arg(ptrs);
        if let Some(w) = weights {
            lb.arg(w);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&k_i).arg(&n_i).arg(&xpp_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Launch grouped `BM=16, BN=64` native `IQ2_XXS` Tensor-Core MoE kernel directly on `ActQ8`.
    /// Reuses `tllm_i8_moe_sort` (`tiles`, `tmeta`, `perm`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_iq2xxs_grp(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        act_q8: &CudaSlice<u8>,
        tiles: &CudaSlice<u32>,
        tmeta: &CudaSlice<u32>,
        perm: &CudaSlice<u32>,
        ptrs: &CudaSlice<u64>,
        weights: Option<&CudaSlice<f32>>,
        k: usize,
        n_out: usize,
        top_k: usize,
        max_tiles: usize,
        x_per_pair: bool,
        accum_out: bool,
    ) -> Result<()> {
        if n_out == 0 || max_tiles == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(256) {
            bail!("tllm_iq2xxs_moe_grp: k={k} must be a multiple of 256");
        }
        let f = if accum_out { &self.grp_acc } else { &self.grp };
        let cfg = LaunchConfig {
            grid_dim: (n_out.div_ceil(64) as u32, max_tiles as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 12288,
        };
        let (k_i, n_i, tk_i, xpp_i) = (k as i32, n_out as i32, top_k as i32, x_per_pair as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(f);
        lb.arg(out).arg(act_q8).arg(tiles).arg(tmeta).arg(perm).arg(ptrs);
        if let Some(w) = weights {
            lb.arg(w);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&k_i).arg(&n_i).arg(&tk_i).arg(&xpp_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

/// Format family inside the canonical `TLLM-INT8` Tensor-Core engine (`mma.m16n8k{32,16}.s8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum I8tcKind {
    Q8_0,
    Q4K,
    Iq3S,
    Iq3Xxs,
    Iq4Xs,
    Iq2XxsQ4,
    Iq2Q4,
    Q2K,
    Q3K,
    Iq1S,
    Iq1M,
    Q2_0,
    Nvfp4,
    Q5_0,
    Q1_0,
    Q5K,
    Q6K,
    Q4_0,
    Iq4Nl,
    Mxfp4,
    Q5_1,
}

/// GPU-resident `TLLM-INT8` weight matrix (`mma.m16n8k{32,16}.s8`, reads `ActQ8` directly!).
pub struct I8tcWeight {
    pub kind: I8tcKind,
    pub n_in: usize,
    pub n_out: usize,
    pub n_pad: usize,
    pub p0: CudaSlice<u8>,
    pub p1: CudaSlice<u8>,
    pub p2: Option<CudaSlice<u8>>,
    pub is_sb: bool,
}

impl I8tcWeight {
    pub fn byte_len(&self) -> usize {
        self.p0.len() + self.p1.len() + self.p2.as_ref().map_or(0, CudaSlice::len)
    }
}

/// GPU-resident `TLLM-Compact-U8 Q4_K` (`1.028×` raw VRAM, saves `1.24 GB` on 30B vs `TLLM-W4`).
pub struct Cu8Q4kWeight {
    pub n_in: usize,
    pub n_out: usize,
    pub n_pad: usize,
    pub q4: CudaSlice<u8>,
    pub sm8: CudaSlice<u8>,
    pub ddm: CudaSlice<u8>,
}

impl Cu8Q4kWeight {
    pub fn byte_len(&self) -> usize {
        self.q4.len() + self.sm8.len() + self.ddm.len()
    }
}

/// GPU-resident canonical `TLLM-W8` weight matrix (`[n_out, n_in]`, 1.00× `Q8_0` bytes!).
pub struct W8Weight {
    pub n_in: usize,
    pub n_out: usize,
    pub n_pad: usize,
    pub q8: CudaSlice<u8>,
    pub scales: CudaSlice<u8>,
}

impl W8Weight {
    pub fn byte_len(&self) -> usize {
        self.q8.len() + self.scales.len()
    }
}

/// GPU-resident canonical `TLLM-W4` weight matrix (`[n_out, n_in]`).
/// Writes directly into row-major `y[m, n_out]` with zero padding scratch.
pub struct W4Weight {
    pub shape: W4Shape,
    pub src_ty: GgmlType,
    pub q4: CudaSlice<u8>,
    pub scales: CudaSlice<u8>,
    pub mins: Option<CudaSlice<u8>>,
}

impl W4Weight {
    pub fn byte_len(&self) -> usize {
        self.q4.len() + self.scales.len() + self.mins.as_ref().map_or(0, CudaSlice::len)
    }
}

#[derive(Clone)]
struct FamilyFns {
    m16: CudaFunction,
    m16_at: CudaFunction,
    m32: CudaFunction,
    m32_at: CudaFunction,
}

/// Synchronize `s` and trim unused allocations from the device's async memory pool back to CUDA.
pub(crate) fn sync_and_trim_pool(s: &Arc<CudaStream>) {
    let _ = s.synchronize();
    let dev = s.context().cu_device();
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver pool trim FFI
    if let Ok(pool) = unsafe { cudarc::driver::result::device::get_mem_pool(dev) } {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver pool trim FFI
        let _ = unsafe { cudarc::driver::result::mem_pool::trim_to(pool, 0) };
    }
}

fn alloc_zeros_retrying(
    s: &Arc<CudaStream>,
    bytes: usize,
    tag: &str,
    src_ty: GgmlType,
    n_in: usize,
    n_out: usize,
) -> Result<CudaSlice<u8>> {
    if s.context().mem_get_info().is_ok_and(|(free, _)| free < bytes.saturating_add(512 << 20)) {
        sync_and_trim_pool(s);
    }
    match s.alloc_zeros::<u8>(bytes) {
        Ok(buf) => Ok(buf),
        Err(_) => {
            sync_and_trim_pool(s);
            s.alloc_zeros::<u8>(bytes).with_context(|| {
                let free = s.context().mem_get_info().map(|(f, _)| f / (1024 * 1024)).unwrap_or(0);
                format!(
                    "{tag} alloc_zeros({src_ty:?}, {n_in}x{n_out}, b0={} MiB, free={free} MiB)",
                    bytes / (1024 * 1024)
                )
            })
        }
    }
}

/// Loaded `TLLM-W4` Marlin + repack kernel bundle for one CUDA context.
#[derive(Clone)]
pub struct W4MarlinKernels {
    fams: [FamilyFns; 7],
    iq2_g16: FamilyFns,
    f32_to_f16: CudaFunction,
    actq8_to_f16: CudaFunction,
    repack_iq2xxs: CudaFunction,
    repack_iq2xs: CudaFunction,
    repack_iq2s: CudaFunction,
    repack_iq3s: CudaFunction,
    repack_iq3xxs: CudaFunction,
    repack_iq4xs: CudaFunction,
    repack_q4_0: CudaFunction,
    repack_q4_k: CudaFunction,
    repack_mxfp4: CudaFunction,
    repack_q8_0: CudaFunction,
    w8_m16: CudaFunction,
    w8_m16_at: CudaFunction,
    w8_m32: CudaFunction,
    w8_m32_at: CudaFunction,
    repack_cu8_q4k: CudaFunction,
    cu8_q4k_m16: CudaFunction,
    cu8_q4k_m16_at: CudaFunction,
    cu8_q4k_m32: CudaFunction,
    cu8_q4k_m32_at: CudaFunction,
    i8_rep_q8: CudaFunction,
    i8_rep_q4k: CudaFunction,
    i8_rep_iq3s: CudaFunction,
    i8_rep_iq3xxs: CudaFunction,
    i8_rep_iq4xs: CudaFunction,
    i8_rep_iq2xxs: CudaFunction,
    i8_rep_iq2xs: CudaFunction,
    i8_rep_iq2s: CudaFunction,
    i8_rep_q2k: CudaFunction,
    i8_rep_q3k: CudaFunction,
    i8_rep_iq1s: CudaFunction,
    i8_rep_iq1m: CudaFunction,
    i8_rep_q2_0: CudaFunction,
    i8_rep_nvfp4: CudaFunction,
    i8_rep_q5_0: CudaFunction,
    i8_rep_q1_0: CudaFunction,
    i8_rep_q5k: CudaFunction,
    i8_rep_q6k: CudaFunction,
    i8_rep_q4_0: CudaFunction,
    i8_rep_iq4nl: CudaFunction,
    i8_rep_mxfp4: CudaFunction,
    i8_rep_q5_1: CudaFunction,
    i8_m1: [CudaFunction; 21],
    i8_m1x: [Option<(CudaFunction, usize, u32)>; 21],
    i8_m1x4_k: [CudaFunction; 4],
    hc_norm_down_m1: [CudaFunction; 5],
    hc_act_up_mix_m1: [CudaFunction; 5],
    i8_m16: [CudaFunction; 21],
    i8_m32: [CudaFunction; 21],
    i8_rep_sb: [CudaFunction; 3],
    i8_sb_m1: [CudaFunction; 3],
    i8_sb_m16: [CudaFunction; 3],
    i8_sb_m32: [CudaFunction; 3],
}

impl W4MarlinKernels {
    /// Returns `Ok(None)` on pre-Ampere GPUs (`cc < 8.0`).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Option<Self>> {
        let (major, _) = ctx.compute_capability().unwrap_or((0, 0));
        if major < 8 {
            return Ok(None);
        }
        let m_gemm = ctx.load_module(cudarc::nvrtc::Ptx::from_src(W4_MARLIN_PTX)).context("load tllm_w4_marlin PTX")?;
        let m_rep = ctx.load_module(cudarc::nvrtc::Ptx::from_src(W4_REPACK_PTX)).context("load tllm_w4_repack PTX")?;
        let m_w8 = ctx.load_module(cudarc::nvrtc::Ptx::from_src(W8_PTX)).context("load tllm_w8 PTX")?;
        let m_cu8 = ctx.load_module(cudarc::nvrtc::Ptx::from_src(CQ4K_PTX)).context("load tllm_compact_q4k PTX")?;
        let m_i8 = ctx.load_module(cudarc::nvrtc::Ptx::from_src(I8TC_PTX)).context("load tllm_int8_marlin PTX")?;
        let load_fam = |p: &str| -> Result<FamilyFns> {
            Ok(FamilyFns {
                m16: m_gemm.load_function(&format!("{p}_m16"))?,
                m16_at: m_gemm.load_function(&format!("{p}_m16_at"))?,
                m32: m_gemm.load_function(&format!("{p}_m32"))?,
                m32_at: m_gemm.load_function(&format!("{p}_m32_at"))?,
            })
        };
        Ok(Some(Self {
            fams: [
                load_fam(W4LutKind::LinearIq3s.cuda_family())?,
                load_fam(W4LutKind::LinearQ4_0.cuda_family())?,
                load_fam(W4LutKind::LinearAffine.cuda_family())?,
                load_fam(W4LutKind::Iq3Xxs.cuda_family())?,
                load_fam(W4LutKind::Iq4Nl.cuda_family())?,
                load_fam(W4LutKind::Iq2.cuda_family())?,
                load_fam(W4LutKind::Mxfp4.cuda_family())?,
            ],
            iq2_g16: load_fam("tllm_w4_iq2_g16")?,
            f32_to_f16: m_gemm.load_function("tllm_f32_to_f16")?,
            actq8_to_f16: m_gemm.load_function("tllm_actq8_to_f16")?,
            repack_iq2xxs: m_rep.load_function("tllm_repack_iq2xxs_w4")?,
            repack_iq2xs: m_rep.load_function("tllm_repack_iq2xs_w4")?,
            repack_iq2s: m_rep.load_function("tllm_repack_iq2s_w4")?,
            repack_iq3s: m_rep.load_function("tllm_repack_iq3s_w4")?,
            repack_iq3xxs: m_rep.load_function("tllm_repack_iq3xxs_w4")?,
            repack_iq4xs: m_rep.load_function("tllm_repack_iq4xs_w4")?,
            repack_q4_0: m_rep.load_function("tllm_repack_q4_0_w4")?,
            repack_q4_k: m_rep.load_function("tllm_repack_q4_k_w4")?,
            repack_mxfp4: m_rep.load_function("tllm_repack_mxfp4_w4")?,
            repack_q8_0: m_w8.load_function("tllm_repack_q8_0_w8")?,
            w8_m16: m_w8.load_function("tllm_w8a16_m16")?,
            w8_m16_at: m_w8.load_function("tllm_w8a16_m16_at")?,
            w8_m32: m_w8.load_function("tllm_w8a16_m32")?,
            w8_m32_at: m_w8.load_function("tllm_w8a16_m32_at")?,
            repack_cu8_q4k: m_cu8.load_function("tllm_repack_q4_k_cu8")?,
            cu8_q4k_m16: m_cu8.load_function("tllm_cu8_q4k_m16")?,
            cu8_q4k_m16_at: m_cu8.load_function("tllm_cu8_q4k_m16_at")?,
            cu8_q4k_m32: m_cu8.load_function("tllm_cu8_q4k_m32")?,
            cu8_q4k_m32_at: m_cu8.load_function("tllm_cu8_q4k_m32_at")?,
            i8_rep_q8: m_i8.load_function("tllm_repack_q8_0_i8tc")?,
            i8_rep_q4k: m_i8.load_function("tllm_repack_q4k_i8tc")?,
            i8_rep_iq3s: m_i8.load_function("tllm_repack_iq3s_i8tc")?,
            i8_rep_iq3xxs: m_i8.load_function("tllm_repack_iq3xxs_i8tc")?,
            i8_rep_iq4xs: m_i8.load_function("tllm_repack_iq4xs_i8tc")?,
            i8_rep_iq2xxs: m_i8.load_function("tllm_repack_iq2xxs_p3_i8tc")?,
            i8_rep_iq2xs: m_i8.load_function("tllm_repack_iq2xs_p3_i8tc")?,
            i8_rep_iq2s: m_i8.load_function("tllm_repack_iq2s_p3_i8tc")?,
            i8_rep_q2k: m_i8.load_function("tllm_repack_q2k_i8tc")?,
            i8_rep_q3k: m_i8.load_function("tllm_repack_q3k_i8tc")?,
            i8_rep_iq1s: m_i8.load_function("tllm_repack_iq1s_i8tc")?,
            i8_rep_iq1m: m_i8.load_function("tllm_repack_iq1m_i8tc")?,
            i8_rep_q2_0: m_i8.load_function("tllm_repack_q2_0_i8tc")?,
            i8_rep_nvfp4: m_i8.load_function("tllm_repack_nvfp4_i8tc")?,
            i8_rep_q5_0: m_i8.load_function("tllm_repack_q5_0_i8tc")?,
            i8_rep_q1_0: m_i8.load_function("tllm_repack_q1_0_i8tc")?,
            i8_rep_q5k: m_i8.load_function("tllm_repack_q5k_i8tc")?,
            i8_rep_q6k: m_i8.load_function("tllm_repack_q6k_i8tc")?,
            i8_rep_q4_0: m_i8.load_function("tllm_repack_q4_0_i8tc")?,
            i8_rep_iq4nl: m_i8.load_function("tllm_repack_iq4nl_i8tc")?,
            i8_rep_mxfp4: m_i8.load_function("tllm_repack_mxfp4_i8tc")?,
            i8_rep_q5_1: m_i8.load_function("tllm_repack_q5_1_i8tc")?,
            i8_m1: [
                m_i8.load_function("tllm_i8_m1_q8_0")?,
                m_i8.load_function("tllm_i8_m1_q4k")?,
                m_i8.load_function("tllm_i8_m1_iq3s")?,
                m_i8.load_function("tllm_i8_m1_iq3xxs")?,
                m_i8.load_function("tllm_i8_m1_iq4xs")?,
                m_i8.load_function("tllm_i8_m1_iq2xxs_p3")?,
                m_i8.load_function("tllm_i8_m1_iq2_p3")?,
                m_i8.load_function("tllm_i8_m1_q2k")?,
                m_i8.load_function("tllm_i8_m1_q3k")?,
                m_i8.load_function("tllm_i8_m1_iq1s")?,
                m_i8.load_function("tllm_i8_m1_iq1m")?,
                m_i8.load_function("tllm_i8_m1_q2_0")?,
                m_i8.load_function("tllm_i8_m1_nvfp4")?,
                m_i8.load_function("tllm_i8_m1_q5_0")?,
                m_i8.load_function("tllm_i8_m1_q1_0")?,
                m_i8.load_function("tllm_i8_m1_q5k")?,
                m_i8.load_function("tllm_i8_m1_q6k")?,
                m_i8.load_function("tllm_i8_m1_q4_0")?,
                m_i8.load_function("tllm_i8_m1_iq4nl")?,
                m_i8.load_function("tllm_i8_m1_mxfp4")?,
                m_i8.load_function("tllm_i8_m1_q5_1")?,
            ],
            // Split-CTA zero-atomic `m=1` kernels: `(fn, cols_per_cta, shared_mem_bytes)` (21/21 coverage).
            i8_m1x: [
                Some((m_i8.load_function("tllm_i8_m1x4_q8_0")?, 16, 7 * 16 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q4k")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_iq3s")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_iq3xxs")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_iq4xs")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_iq2xxs_p3")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_iq2_p3")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q2k")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q3k")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_iq1s")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_iq1m")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q2_0")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_nvfp4")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q5_0")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q1_0")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q5k")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q6k")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q4_0")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_iq4nl")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_mxfp4")?, 32, 7 * 32 * 4)),
                Some((m_i8.load_function("tllm_i8_m1x2_q5_1")?, 32, 7 * 32 * 4)),
            ],
            i8_m1x4_k: [
                m_i8.load_function("tllm_i8_m1x4_q4k")?,
                m_i8.load_function("tllm_i8_m1x4_q5k")?,
                m_i8.load_function("tllm_i8_m1x4_q6k")?,
                m_i8.load_function("tllm_i8_m1x4_q3k")?,
            ],
            hc_norm_down_m1: [
                m_i8.load_function("tllm_hc_norm_down_m1_q8_0")?,
                m_i8.load_function("tllm_hc_norm_down_m1_q4k")?,
                m_i8.load_function("tllm_hc_norm_down_m1_q5k")?,
                m_i8.load_function("tllm_hc_norm_down_m1_q6k")?,
                m_i8.load_function("tllm_hc_norm_down_m1_q3k")?,
            ],
            hc_act_up_mix_m1: [
                m_i8.load_function("tllm_hc_act_up_mix_m1_q8_0")?,
                m_i8.load_function("tllm_hc_act_up_mix_m1_q4k")?,
                m_i8.load_function("tllm_hc_act_up_mix_m1_q5k")?,
                m_i8.load_function("tllm_hc_act_up_mix_m1_q6k")?,
                m_i8.load_function("tllm_hc_act_up_mix_m1_q3k")?,
            ],
            i8_m16: [
                m_i8.load_function("tllm_i8tc_q8_0_m16_at")?,
                m_i8.load_function("tllm_i8tc_q4k_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq3s_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq3xxs_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq4xs_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq2xxs_p3_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq2_p3_m16_at")?,
                m_i8.load_function("tllm_i8tc_q2k_m16_at")?,
                m_i8.load_function("tllm_i8tc_q3k_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq1s_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq1m_m16_at")?,
                m_i8.load_function("tllm_i8tc_q2_0_m16_at")?,
                m_i8.load_function("tllm_i8tc_nvfp4_m16_at")?,
                m_i8.load_function("tllm_i8tc_q5_0_m16_at")?,
                m_i8.load_function("tllm_i8tc_q1_0_m16_at")?,
                m_i8.load_function("tllm_i8tc_q5k_m16_at")?,
                m_i8.load_function("tllm_i8tc_q6k_m16_at")?,
                m_i8.load_function("tllm_i8tc_q4_0_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq4nl_m16_at")?,
                m_i8.load_function("tllm_i8tc_mxfp4_m16_at")?,
                m_i8.load_function("tllm_i8tc_q5_1_m16_at")?,
            ],
            i8_m32: [
                m_i8.load_function("tllm_i8tc_q8_0_m32_at")?,
                m_i8.load_function("tllm_i8tc_q4k_m32_at")?,
                m_i8.load_function("tllm_i8tc_iq3s_m32_at")?,
                m_i8.load_function("tllm_i8tc_iq3xxs_m32_at")?,
                m_i8.load_function("tllm_i8tc_iq4xs_m32_at")?,
                m_i8.load_function("tllm_i8tc_iq2xxs_p3_m32_at")?,
                m_i8.load_function("tllm_i8tc_iq2_p3_m32_at")?,
                m_i8.load_function("tllm_i8tc_q2k_m16_at")?,
                m_i8.load_function("tllm_i8tc_q3k_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq1s_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq1m_m32_at")?,
                m_i8.load_function("tllm_i8tc_q2_0_m32_at")?,
                m_i8.load_function("tllm_i8tc_nvfp4_m32_at")?,
                m_i8.load_function("tllm_i8tc_q5_0_m32_at")?,
                m_i8.load_function("tllm_i8tc_q1_0_m32_at")?,
                m_i8.load_function("tllm_i8tc_q5k_m16_at")?,
                m_i8.load_function("tllm_i8tc_q6k_m16_at")?,
                m_i8.load_function("tllm_i8tc_q4_0_m16_at")?,
                m_i8.load_function("tllm_i8tc_iq4nl_m16_at")?,
                m_i8.load_function("tllm_i8tc_mxfp4_m16_at")?,
                m_i8.load_function("tllm_i8tc_q5_1_m32_at")?,
            ],
            i8_rep_sb: [
                m_i8.load_function("tllm_repack_q4k_i8sb")?,
                m_i8.load_function("tllm_repack_q5k_i8sb")?,
                m_i8.load_function("tllm_repack_q6k_i8sb")?,
            ],
            i8_sb_m1: [
                m_i8.load_function("tllm_i8sb_m1_q4k")?,
                m_i8.load_function("tllm_i8sb_m1_q5k")?,
                m_i8.load_function("tllm_i8sb_m1_q6k")?,
            ],
            i8_sb_m16: [
                m_i8.load_function("tllm_i8sb_m16_at_q4k")?,
                m_i8.load_function("tllm_i8sb_m16_at_q5k")?,
                m_i8.load_function("tllm_i8sb_m16_at_q6k")?,
            ],
            i8_sb_m32: [
                m_i8.load_function("tllm_i8sb_m32_at_q4k")?,
                m_i8.load_function("tllm_i8sb_m32_at_q5k")?,
                m_i8.load_function("tllm_i8sb_m32_at_q6k")?,
            ],
        }))
    }

    /// True when direct single-pass GPU GGUF -> `TLLM-W4` repack is implemented for `ty`.
    pub fn supports_direct_repack(ty: GgmlType) -> bool {
        matches!(
            ty,
            GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ2S
                | GgmlType::IQ3S
                | GgmlType::IQ3XXS
                | GgmlType::IQ4XS
                | GgmlType::Q4_0
                | GgmlType::Q4K
                | GgmlType::MXFP4
        )
    }

    /// True if `TLLM-INT8` Tensor-Core direct-`ActQ8` path is enabled (`TLLM_I8TC=0` disables).
    pub fn i8tc_enabled() -> bool {
        std::env::var("TLLM_I8TC").map_or(true, |v| v != "0")
    }

    /// True if single-stream super-block `I8sb` layout is enabled for dense `Q4_K`/`Q5_K`/`Q6_K`
    /// (`TLLM_I8TC_SB=0` disables for clean A/B).
    pub fn i8sb_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("TLLM_I8TC_SB").map_or(true, |v| v != "0"))
    }

    /// True when single-stream super-block `I8sb` supports dense `(ty, n_in)`.
    pub fn supports_i8sb(ty: GgmlType, n_in: usize) -> bool {
        n_in > 0 && n_in.is_multiple_of(256) && matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
    }

    /// Exact byte size of single-stream super-block `I8sb` buffer for dense `(ty, n_in, n_out)`.
    pub fn i8sb_bytes(ty: GgmlType, n_in: usize, n_out: usize) -> usize {
        let n8_cnt = n_out.div_ceil(64) * 8;
        let n_sb = n_in / 256;
        let tile_b = match ty {
            GgmlType::Q4K => 1184,
            GgmlType::Q5K => 1440,
            GgmlType::Q6K => 1696,
            _ => return 0,
        };
        n8_cnt * n_sb * tile_b
    }

    /// True when direct single-pass GPU GGUF -> `TLLM-INT8` repack is implemented for `(ty, n_in)`.
    pub fn supports_i8tc(ty: GgmlType, n_in: usize) -> bool {
        match ty {
            GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::IQ4NL | GgmlType::MXFP4 => {
                n_in.is_multiple_of(32)
            }
            GgmlType::Q2_0 => n_in.is_multiple_of(64),
            GgmlType::Q1_0 => n_in.is_multiple_of(128),
            GgmlType::NVFP4 => n_in.is_multiple_of(64) && std::env::var("TLLM_I8TC_NVFP4").map_or(true, |v| v != "0"),
            GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::IQ3S
            | GgmlType::IQ3XXS
            | GgmlType::IQ4XS
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ1S
            | GgmlType::IQ1M => n_in.is_multiple_of(256),
            _ => false,
        }
    }

    /// True when `(ty, n_in)` is supported by [`I8MoeKernels`] (all 22/22 sub-BF16 GGUF formats including `Q5_1`).
    pub fn supports_i8_moe(ty: GgmlType, n_in: usize) -> bool {
        Self::supports_i8tc(ty, n_in)
    }

    /// Exact byte size of `TLLM-INT8` representation for `(ty, n_in, n_out)`.
    pub fn i8tc_bytes(ty: GgmlType, n_in: usize, n_out: usize) -> usize {
        let np = n_out.div_ceil(64) * 64;
        let (kg, sb, nb) = (n_in / 32, n_in / 256, np / 64);
        match ty {
            GgmlType::Q8_0 => kg * nb * (128 * 16 + 8 * 16),
            GgmlType::Q1_0 => kg * nb * (32 * 8) + (kg / 4) * nb * (8 * 16),
            GgmlType::Q2_0 => kg * nb * (32 * 16) + (kg / 2) * nb * (8 * 16),
            GgmlType::NVFP4 | GgmlType::Q4_0 | GgmlType::IQ4NL => kg * nb * (64 * 16 + 8 * 16),
            GgmlType::Q5_0 => kg * nb * (64 * 16 + 32 * 8 + 8 * 16),
            GgmlType::Q5_1 => kg * nb * (64 * 16 + 32 * 8 + 16 * 16),
            GgmlType::MXFP4 => kg * nb * (64 * 16 + 8 * 8),
            GgmlType::Q2K => kg * nb * (32 * 16 + 8 * 16) + sb * nb * (16 * 16),
            GgmlType::Q3K => kg * nb * (32 * 16 + 32 * 8 + 8 * 16) + sb * nb * (8 * 16),
            GgmlType::Q4K => kg * nb * (64 * 16 + 8 * 16) + sb * nb * (16 * 16),
            GgmlType::Q5K => kg * nb * (64 * 16 + 32 * 8 + 8 * 16) + sb * nb * (16 * 16),
            GgmlType::Q6K => kg * nb * (64 * 16 + 32 * 16 + 8 * 16) + sb * nb * (8 * 16),
            GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S | GgmlType::IQ1M => {
                kg * nb * (32 * 16 + 32 * 8 + 8 * 8) + sb * nb * (8 * 16)
            }
            _ => kg * nb * (64 * 16 + 8 * 8) + sb * nb * (8 * 16),
        }
    }

    /// Wave-balanced default split-K for `TLLM-INT8` (`sk=1` when `n_out >= 32768` already
    /// saturates the GPU with >=512 CTAs, avoiding `memset_zeros` + `atomicAdd` over huge logits;
    /// else `sk=8` for `m<=16`, `sk=4` for `m<=32`). Override via `TLLM_I8TC_SK=<n>` (`>= 1`).
    pub fn default_split_k_i8tc(m: usize, n_in: usize, n_out: usize) -> usize {
        static SK_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        if let Some(sk) = *SK_OVERRIDE.get_or_init(|| {
            std::env::var("TLLM_I8TC_SK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&sk| sk >= 1)
        }) {
            return sk;
        }
        if m > 32 || n_in < 1024 || n_out >= 32768 {
            1
        } else if m <= 16 {
            8
        } else {
            4
        }
    }

    /// Return `(kind, b0, b1, b2)` plane byte sizes for the `TLLM-INT8` representation of
    /// `(ty, n_in, n_out)`. Single source of truth matching [`Self::repack_i8tc`] and
    /// [`Self::repack_i8tc_into`].
    pub fn i8tc_plane_bytes(ty: GgmlType, n_in: usize, n_out: usize) -> Result<(I8tcKind, usize, usize, usize)> {
        if !Self::supports_i8tc(ty, n_in) {
            bail!("tllm_i8tc repack: unsupported ({ty:?}, n_in={n_in})");
        }
        let n_pad = n_out.div_ceil(64) * 64;
        let (kg, sb, nb) = (n_in / 32, n_in / 256, n_pad / 64);
        let spec = match ty {
            GgmlType::Q8_0 => (I8tcKind::Q8_0, kg * nb * 128 * 16, kg * nb * 8 * 16, 0),
            GgmlType::Q4K => (I8tcKind::Q4K, kg * nb * 64 * 16, kg * nb * 8 * 16, sb * nb * 16 * 16),
            GgmlType::IQ3S => (I8tcKind::Iq3S, kg * nb * 64 * 16, kg * nb * 8 * 8, sb * nb * 8 * 16),
            GgmlType::IQ3XXS => (I8tcKind::Iq3Xxs, kg * nb * 64 * 16, kg * nb * 8 * 8, sb * nb * 8 * 16),
            GgmlType::IQ4XS => (I8tcKind::Iq4Xs, kg * nb * 64 * 16, kg * nb * 8 * 8, sb * nb * 8 * 16),
            GgmlType::IQ2XXS => (I8tcKind::Iq2XxsQ4, kg * nb * (32 * 16 + 32 * 8), kg * nb * 8 * 8, sb * nb * 8 * 16),
            GgmlType::IQ2XS => (I8tcKind::Iq2Q4, kg * nb * (32 * 16 + 32 * 8), kg * nb * 8 * 8, sb * nb * 8 * 16),
            GgmlType::IQ2S => (I8tcKind::Iq2Q4, kg * nb * (32 * 16 + 32 * 8), kg * nb * 8 * 8, sb * nb * 8 * 16),
            GgmlType::Q2K => (I8tcKind::Q2K, kg * nb * 32 * 16, kg * nb * 8 * 16, sb * nb * 16 * 16),
            GgmlType::Q3K => (I8tcKind::Q3K, kg * nb * 32 * 16, kg * nb * 32 * 8, (kg + sb) * nb * 8 * 16),
            GgmlType::IQ1S => (I8tcKind::Iq1S, kg * nb * (32 * 16 + 32 * 8), kg * nb * 8 * 8, sb * nb * 8 * 16),
            GgmlType::IQ1M => (I8tcKind::Iq1M, kg * nb * (32 * 16 + 32 * 8), kg * nb * 8 * 8, sb * nb * 8 * 16),
            GgmlType::Q2_0 => (I8tcKind::Q2_0, kg * nb * 32 * 16, (kg / 2) * nb * 8 * 16, 0),
            GgmlType::NVFP4 => (I8tcKind::Nvfp4, kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
            GgmlType::Q5_0 => (I8tcKind::Q5_0, kg * nb * (64 * 16 + 32 * 8), kg * nb * 8 * 16, 0),
            GgmlType::Q5_1 => (I8tcKind::Q5_1, kg * nb * (64 * 16 + 32 * 8), kg * nb * 16 * 16, 0),
            GgmlType::Q1_0 => (I8tcKind::Q1_0, kg * nb * 32 * 8, (kg / 4) * nb * 8 * 16, 0),
            GgmlType::Q5K => (I8tcKind::Q5K, kg * nb * (64 * 16 + 32 * 8), kg * nb * 8 * 16, sb * nb * 16 * 16),
            GgmlType::Q6K => (I8tcKind::Q6K, kg * nb * (64 * 16 + 32 * 16), kg * nb * 8 * 16, sb * nb * 8 * 16),
            GgmlType::Q4_0 => (I8tcKind::Q4_0, kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
            GgmlType::IQ4NL => (I8tcKind::Iq4Nl, kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
            GgmlType::MXFP4 => (I8tcKind::Mxfp4, kg * nb * 64 * 16, kg * nb * 8 * 8, 0),
            other => bail!("tllm_i8tc repack: unsupported {other:?}"),
        };
        Ok(spec)
    }

    fn i8tc_repack_fn(&self, src_ty: GgmlType) -> Result<&CudaFunction> {
        let f = match src_ty {
            GgmlType::Q8_0 => &self.i8_rep_q8,
            GgmlType::Q4K => &self.i8_rep_q4k,
            GgmlType::IQ3S => &self.i8_rep_iq3s,
            GgmlType::IQ3XXS => &self.i8_rep_iq3xxs,
            GgmlType::IQ4XS => &self.i8_rep_iq4xs,
            GgmlType::IQ2XXS => &self.i8_rep_iq2xxs,
            GgmlType::IQ2XS => &self.i8_rep_iq2xs,
            GgmlType::IQ2S => &self.i8_rep_iq2s,
            GgmlType::Q2K => &self.i8_rep_q2k,
            GgmlType::Q3K => &self.i8_rep_q3k,
            GgmlType::IQ1S => &self.i8_rep_iq1s,
            GgmlType::IQ1M => &self.i8_rep_iq1m,
            GgmlType::Q2_0 => &self.i8_rep_q2_0,
            GgmlType::NVFP4 => &self.i8_rep_nvfp4,
            GgmlType::Q5_0 => &self.i8_rep_q5_0,
            GgmlType::Q5_1 => &self.i8_rep_q5_1,
            GgmlType::Q1_0 => &self.i8_rep_q1_0,
            GgmlType::Q5K => &self.i8_rep_q5k,
            GgmlType::Q6K => &self.i8_rep_q6k,
            GgmlType::Q4_0 => &self.i8_rep_q4_0,
            GgmlType::IQ4NL => &self.i8_rep_iq4nl,
            GgmlType::MXFP4 => &self.i8_rep_mxfp4,
            other => bail!("tllm_i8tc repack: unsupported {other:?}"),
        };
        Ok(f)
    }

    /// Directly repack raw GGUF weight `[n_out, n_in]` into caller-supplied device plane pointers
    /// (`dst_p0`, `dst_p1`, optional `dst_p2`) on stream `s` with zero allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn repack_i8tc_into(
        &self,
        s: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        dst_p0: u64,
        dst_p1: u64,
        dst_p2: Option<u64>,
        src_ty: GgmlType,
        n_in: usize,
        n_out: usize,
    ) -> Result<I8tcKind> {
        let (kind, b0, b1, b2) = Self::i8tc_plane_bytes(src_ty, n_in, n_out)?;
        let raw_bytes = src_ty.bytes_for((n_in * n_out) as u64);
        if src.len() < raw_bytes {
            bail!("tllm_i8tc repack_into: src len {} < raw_bytes {raw_bytes}", src.len());
        }
        if (b0 > 0 && dst_p0 == 0) || (b1 > 0 && dst_p1 == 0) {
            bail!("tllm_i8tc repack_into: {src_ty:?} requires non-null dst_p0/dst_p1");
        }
        let d2_val = dst_p2.unwrap_or(0);
        if b2 > 0 && d2_val == 0 {
            bail!("tllm_i8tc repack_into: {src_ty:?} requires non-null dst_p2");
        }
        let f = self.i8tc_repack_fn(src_ty)?;
        let n_pad = n_out.div_ceil(64) * 64;
        let (kg, nb) = (n_in / 32, n_pad / 64);
        let total_g = (kg * nb) as u32;
        let cfg =
            LaunchConfig { grid_dim: (total_g.div_ceil(4).max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let (k_i, nr_i, np_i) = (n_in as i32, n_out as i32, n_pad as i32);
        let mut lb = s.launch_builder(f);
        lb.arg(&dst_p0).arg(&dst_p1);
        if b2 > 0 {
            lb.arg(&d2_val);
        }
        lb.arg(src).arg(&k_i).arg(&nr_i).arg(&np_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(kind)
    }

    /// Directly repack raw GGUF weight `[n_out, n_in]` into canonical `TLLM-INT8`.
    pub fn repack_i8tc(
        &self,
        s: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        src_ty: GgmlType,
        n_in: usize,
        n_out: usize,
    ) -> Result<I8tcWeight> {
        let (kind, b0, b1, b2) = Self::i8tc_plane_bytes(src_ty, n_in, n_out)?;
        let f = self.i8tc_repack_fn(src_ty)?;
        let n_pad = n_out.div_ceil(64) * 64;
        let (kg, nb) = (n_in / 32, n_pad / 64);
        let mut p0 = alloc_zeros_retrying(s, b0, "tllm_i8tc", src_ty, n_in, n_out)?;
        let mut p1 = s.alloc_zeros::<u8>(b1)?;
        let mut p2 = (b2 > 0).then(|| s.alloc_zeros::<u8>(b2)).transpose()?;
        let total_g = (kg * nb) as u32;
        let cfg =
            LaunchConfig { grid_dim: (total_g.div_ceil(4).max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let (k_i, nr_i, np_i) = (n_in as i32, n_out as i32, n_pad as i32);
        let mut lb = s.launch_builder(f);
        lb.arg(&mut p0).arg(&mut p1);
        if let Some(ref mut d) = p2 {
            lb.arg(d);
        }
        lb.arg(src).arg(&k_i).arg(&nr_i).arg(&np_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(I8tcWeight { kind, n_in, n_out, n_pad, p0, p1, p2, is_sb: false })
    }

    /// Repack dense raw GGUF `Q4_K`/`Q5_K`/`Q6_K` weight `[n_out, n_in]` into single-stream `I8sb`.
    pub fn repack_i8sb_dense(
        &self,
        s: &Arc<CudaStream>,
        src_ty: GgmlType,
        src: &CudaSlice<u8>,
        n_in: usize,
        n_out: usize,
    ) -> Result<I8tcWeight> {
        if !Self::supports_i8sb(src_ty, n_in) {
            bail!("tllm_i8sb repack: unsupported ({src_ty:?}, n_in={n_in})");
        }
        let (kind, idx) = match src_ty {
            GgmlType::Q4K => (I8tcKind::Q4K, 0),
            GgmlType::Q5K => (I8tcKind::Q5K, 1),
            GgmlType::Q6K => (I8tcKind::Q6K, 2),
            other => bail!("tllm_i8sb repack: unsupported {other:?}"),
        };
        let n_pad = n_out.div_ceil(64) * 64;
        let n8_cnt = n_pad / 8;
        let n_sb = n_in / 256;
        let b0 = Self::i8sb_bytes(src_ty, n_in, n_out);
        let mut p0 = alloc_zeros_retrying(s, b0, "tllm_i8sb", src_ty, n_in, n_out)?;
        let p1 = s.null::<u8>()?;
        let total_tiles = (n8_cnt * n_sb) as u32;
        let cfg = LaunchConfig {
            grid_dim: (total_tiles.div_ceil(4).max(1), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (k_i, nr_i, np_i) = (n_in as i32, n_out as i32, n_pad as i32);
        let mut lb = s.launch_builder(&self.i8_rep_sb[idx]);
        lb.arg(&mut p0).arg(src).arg(&k_i).arg(&nr_i).arg(&np_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(I8tcWeight { kind, n_in, n_out, n_pad, p0, p1, p2: None, is_sb: true })
    }

    /// Execute `y[m, n_out] = act_q8[m, n_in] * W^T` via `TLLM-INT8` (ZERO `cast_actq8_to_f16`!).
    /// Dispatches `m == 1` to zero-atomic, zero-`memset_zeros` `dp4a` GEMV kernels (`tllm_i8_m1_*`).
    pub fn gemm_i8tc_act(
        &self,
        s: &Arc<CudaStream>,
        y: &mut CudaSlice<f32>,
        act_q8: &CudaSlice<u8>,
        w: &I8tcWeight,
        m: usize,
        split_k: usize,
    ) -> Result<()> {
        if w.is_sb {
            let idx = match w.kind {
                I8tcKind::Q4K => 0,
                I8tcKind::Q5K => 1,
                I8tcKind::Q6K => 2,
                other => bail!("tllm_i8sb: unsupported kind {other:?}"),
            };
            if m == 1 {
                let n_sb = (w.n_in / 256).max(1);
                // Wave 11C: match warp count to n_sb so warps never idle at __syncthreads()
                // (e.g. K=2560 -> n_sb=10 -> 5 warps x 2 sb, K=256 -> n_sb=1 -> 1 warp / 0 sync).
                let nw = if n_sb == 1 {
                    1
                } else if n_sb.is_multiple_of(8) {
                    8
                } else if n_sb.is_multiple_of(5) {
                    5
                } else if n_sb.is_multiple_of(4) {
                    4
                } else if n_sb < 8 {
                    n_sb
                } else {
                    4
                };
                let cfg = LaunchConfig {
                    grid_dim: ((w.n_pad / 8) as u32, 1, 1),
                    block_dim: ((nw * 32) as u32, 1, 1),
                    shared_mem_bytes: if nw > 1 { ((nw - 1) * 8 * 4) as u32 } else { 0 },
                };
                let (k_i, n_i) = (w.n_in as i32, w.n_out as i32);
                let mut lb = s.launch_builder(&self.i8_sb_m1[idx]);
                lb.arg(y).arg(act_q8).arg(&w.p0).arg(&k_i).arg(&n_i);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { lb.launch(cfg) }?;
                return Ok(());
            }
            let n_sb = w.n_in / 256;
            let sk = split_k.max(1);
            let sb_ps = n_sb.div_ceil(sk).max(1);
            let eff_sk = n_sb.div_ceil(sb_ps).max(1);
            // Shared-memory ActQ8 staging (`I8sbActSmem16`, 2,560 B/buf, ping-pong double-buffered):
            //   - `m16_at`: 2 bufs = 5,120 B smem (0-way bank conflict reads, 1x ActQ8 load/CTA).
            //   - `m32_at`: 4 bufs = 10,240 B smem (2x weight reuse/CTA, 1x ActQ8 load/CTA).
            // Default ON for `m > 16`; `TLLM_I8SB_M32=0` disables for clean A/B.
            static SB_M32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let allow_m32 = *SB_M32.get_or_init(|| std::env::var("TLLM_I8SB_M32").map_or(true, |v| v != "0"));
            let use_m16 = m <= 16 || !allow_m32;
            let f = if use_m16 { &self.i8_sb_m16[idx] } else { &self.i8_sb_m32[idx] };
            if eff_sk > 1 {
                s.memset_zeros(&mut y.slice_mut(0..m * w.n_out))?;
            }
            let gz = m.div_ceil(if use_m16 { 16 } else { 32 });
            let smem_bytes: u32 = if use_m16 { 2 * 2560 } else { 4 * 2560 };
            let cfg = LaunchConfig {
                grid_dim: ((w.n_pad / 64) as u32, eff_sk as u32, gz as u32),
                block_dim: (128, 1, 1),
                shared_mem_bytes: smem_bytes,
            };
            let (m_i, k_i, n_i, sb_i) = (m as i32, w.n_in as i32, w.n_out as i32, sb_ps as i32);
            let mut lb = s.launch_builder(f);
            lb.arg(y).arg(act_q8).arg(&w.p0).arg(&m_i).arg(&k_i).arg(&n_i).arg(&sb_i);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        if m == 1 && (w.kind as usize) < self.i8_m1x.len() {
            // Default ON for `m1x2` (`cols_per_cta == 32`, +18.6% Ripple-65B TP2 B=1, neutral on
            // Gemma 4 Q4_K_M / Dory2 NVFP4); opt-in via `TLLM_I8TC_M1X=1` for `m1x4_q8_0`
            // (Gemma 4 Q8_0: 95.4 vs 96.2 default). `TLLM_I8TC_M1X=0` disables all split-CTA m=1.
            static M1X_ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
            static M1X_ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static M1X4_K_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let env = *M1X_ENV.get_or_init(|| std::env::var("TLLM_I8TC_M1X").ok().map(|v| v != "0"));
            let m1x4_k_idx = match w.kind {
                I8tcKind::Q4K => Some(0),
                I8tcKind::Q5K => Some(1),
                I8tcKind::Q6K => Some(2),
                I8tcKind::Q3K => Some(3),
                _ => None,
            };
            if let Some(kidx) = m1x4_k_idx {
                let m1x4_k_on =
                    *M1X4_K_ENV.get_or_init(|| std::env::var("TLLM_I8TC_M1X4_K").map_or(true, |v| v != "0"));
                if m1x4_k_on && env != Some(false) && w.n_pad.is_multiple_of(64) && w.n_pad / 16 >= 64 {
                    let f = &self.i8_m1x4_k[kidx];
                    let cfg = LaunchConfig {
                        grid_dim: ((w.n_pad / 16) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 7 * 16 * 4,
                    };
                    let (k_i, n_i) = (w.n_in as i32, w.n_out as i32);
                    let mut lb = s.launch_builder(f);
                    lb.arg(y).arg(act_q8).arg(&w.p0).arg(&w.p1);
                    if let Some(ref p2) = w.p2 {
                        lb.arg(p2);
                    }
                    lb.arg(&k_i).arg(&n_i);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { lb.launch(cfg) }?;
                    return Ok(());
                }
            }
            if let Some((ref f, cols_per_cta, smem)) = self.i8_m1x[w.kind as usize] {
                // Wave 12C: also default-enable `m1x4_q8_0` (`cols_per_cta == 16`) for medium `N`
                // (`1024 <= n_pad < 5120`) where `i8_m1` is skipped and it otherwise falls back to
                // `memset_zeros` + `split_k=8` atomic MMA (+3.5% live on Cascade-3 EP2 B=1!).
                let default_on = cols_per_cta == 32 || (w.n_pad / 16 >= 64 && w.n_pad / 64 < 80);
                let enabled = env.unwrap_or(default_on);
                let gx = w.n_pad / cols_per_cta;
                if enabled
                    && (gx >= 48 || *M1X_ALL.get_or_init(|| std::env::var("TLLM_I8TC_M1X_ALL").is_ok_and(|v| v != "0")))
                {
                    let cfg =
                        LaunchConfig { grid_dim: (gx as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                    let (k_i, n_i) = (w.n_in as i32, w.n_out as i32);
                    let mut lb = s.launch_builder(f);
                    lb.arg(y).arg(act_q8).arg(&w.p0).arg(&w.p1);
                    if let Some(ref p2) = w.p2 {
                        lb.arg(p2);
                    }
                    lb.arg(&k_i).arg(&n_i);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { lb.launch(cfg) }?;
                    return Ok(());
                }
            }
        }
        if m == 1
            && (w.kind as usize) < self.i8_m1.len()
            && (w.n_pad / 64 >= 80 || std::env::var("TLLM_I8TC_M1_ALL").is_ok_and(|v| v != "0"))
        {
            let f = &self.i8_m1[w.kind as usize];
            let cfg = LaunchConfig {
                grid_dim: ((w.n_pad / 64) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 3 * 64 * 4,
            };
            let (k_i, n_i) = (w.n_in as i32, w.n_out as i32);
            let mut lb = s.launch_builder(f);
            lb.arg(y).arg(act_q8).arg(&w.p0).arg(&w.p1);
            if let Some(ref p2) = w.p2 {
                lb.arg(p2);
            }
            lb.arg(&k_i).arg(&n_i);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        let k_grps = w.n_in / 32;
        let sk = split_k.max(1);
        let kg_ps = k_grps.div_ceil(sk).div_ceil(4) * 4;
        let eff_sk = k_grps.div_ceil(kg_ps).max(1);
        let use_m16 = m <= 16
            || matches!(
                w.kind,
                I8tcKind::Q2K
                    | I8tcKind::Q3K
                    | I8tcKind::Iq1S
                    | I8tcKind::Q5K
                    | I8tcKind::Q6K
                    | I8tcKind::Q4_0
                    | I8tcKind::Iq4Nl
                    | I8tcKind::Mxfp4
            );
        let f = if use_m16 { &self.i8_m16[w.kind as usize] } else { &self.i8_m32[w.kind as usize] };
        s.memset_zeros(&mut y.slice_mut(0..m * w.n_out))?;
        let gz = m.div_ceil(if use_m16 { 16 } else { 32 });
        let cfg = LaunchConfig {
            grid_dim: ((w.n_pad / 64) as u32, eff_sk as u32, gz as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 3 * 1024 * 4,
        };
        let (m_i, k_i, n_i, kg_i) = (m as i32, w.n_in as i32, w.n_out as i32, kg_ps as i32);
        let mut lb = s.launch_builder(f);
        lb.arg(y).arg(act_q8).arg(&w.p0).arg(&w.p1);
        if let Some(ref p2) = w.p2 {
            lb.arg(p2);
        }
        lb.arg(&m_i).arg(&k_i).arg(&n_i).arg(&kg_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Returns the fused `Qwen4` Hyper-Connection kernel table index (`0..5`) when `kind` is
    /// supported by `tllm_hc_norm_down_m1_*` / `tllm_hc_act_up_mix_m1_*`.
    pub fn hc_fused_idx(kind: I8tcKind) -> Option<usize> {
        match kind {
            I8tcKind::Q8_0 => Some(0),
            I8tcKind::Q4K => Some(1),
            I8tcKind::Q5K => Some(2),
            I8tcKind::Q6K => Some(3),
            I8tcKind::Q3K => Some(4),
            _ => None,
        }
    }

    /// Launch Wave 10A/11A fused HC Launch 1 (`m >= 1`, `hc=4`, `d=2048`, `hc_lr=256`):
    /// deferred-scale per-half-stream RMS norm -> `ActQ8` in smem -> `down` dot -> `cnp[m, 8, n_out]`, `cns[m, 8]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_hc_norm_down_m1(
        &self,
        s: &Arc<CudaStream>,
        cnp: &mut CudaSlice<f32>,
        cns: &mut CudaSlice<f32>,
        res: &CudaSlice<f32>,
        w_norm: &CudaSlice<f32>,
        w_down: &I8tcWeight,
        m: usize,
    ) -> Result<()> {
        let Some(idx) = (!w_down.is_sb).then(|| Self::hc_fused_idx(w_down.kind)).flatten() else {
            bail!("tllm_hc_norm_down_m1: unsupported weight (kind={:?}, is_sb={})", w_down.kind, w_down.is_sb);
        };
        let n_out = w_down.n_out as i32;
        let cfg = LaunchConfig {
            grid_dim: (8, (w_down.n_out.div_ceil(64) * 2) as u32, m as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = s.launch_builder(&self.hc_norm_down_m1[idx]);
        lb.arg(cnp).arg(cns).arg(res).arg(w_norm).arg(&w_down.p0).arg(&w_down.p1);
        if idx != 0 {
            let p2 = w_down.p2.as_ref().context("tllm_hc_norm_down_m1: missing p2 plane")?;
            lb.arg(p2);
        }
        lb.arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Launch Wave 10A/11A fused HC Launch 2 (`m >= 1`, `hc=4`, `d=2048`, `hc_lr=256`):
    /// `rs_s` + `silu` + optional `injw` + `ActQ8(lo)` in smem -> `up` dot -> `mixed[m, 2048]` + `a_mixed[m, 64*40]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_hc_act_up_mix_m1(
        &self,
        s: &Arc<CudaStream>,
        mixed: &mut CudaSlice<f32>,
        a_mixed: &mut CudaSlice<u8>,
        injw: &mut CudaSlice<f32>,
        cnp: &CudaSlice<f32>,
        cns: &CudaSlice<f32>,
        res: &CudaSlice<f32>,
        w_norm: &CudaSlice<f32>,
        w_up: &I8tcWeight,
        cnp_stride: usize,
        inject: bool,
        eps: f32,
        m: usize,
    ) -> Result<()> {
        let Some(idx) = (!w_up.is_sb).then(|| Self::hc_fused_idx(w_up.kind)).flatten() else {
            bail!("tllm_hc_act_up_mix_m1: unsupported weight (kind={:?}, is_sb={})", w_up.kind, w_up.is_sb);
        };
        let cs = cnp_stride as i32;
        let inj = i32::from(inject);
        let cfg = LaunchConfig { grid_dim: (64, 1, m as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = s.launch_builder(&self.hc_act_up_mix_m1[idx]);
        lb.arg(mixed).arg(a_mixed).arg(injw).arg(cnp).arg(cns).arg(res).arg(w_norm).arg(&w_up.p0).arg(&w_up.p1);
        if idx != 0 {
            let p2 = w_up.p2.as_ref().context("tllm_hc_act_up_mix_m1: missing p2 plane")?;
            lb.arg(p2);
        }
        lb.arg(&cs).arg(&inj).arg(&eps);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// True if `TLLM-W4` auto-repack is enabled (`TLLM_W4=0` disables).
    pub fn enabled() -> bool {
        std::env::var("TLLM_W4").map_or(true, |v| v != "0")
    }

    /// Choose default split-K factor for `(m, n_in, n_out)`.
    /// Eliminates tail-wave quantization on 64-SM+ GPUs (measured `-4.1 ms` at m=1, `-5.0 ms` at m=16,
    /// `-15.0 ms` at m=32 on UD-Q4_K_XL vs `sk=1`!).
    pub fn default_split_k(m: usize, n_in: usize, n_out: usize) -> usize {
        if m > 32 || n_in < 1024 {
            return 1;
        }
        let n_blks = n_out.div_ceil(64);
        if n_blks >= 1024 {
            2
        } else if m <= 8 {
            8
        } else {
            4
        }
    }

    /// Cast `n` elements of `f32` -> `f16` on `s` (`out` holds `>= n * 2` bytes).
    pub fn cast_f32_to_f16(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<u8>,
        input: &CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let ni = n as i32;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(256).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = s.launch_builder(&self.f32_to_f16);
        lb.arg(out).arg(input).arg(&ni);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Dequantize `n_blocks` (`m * n_in / 32`) `ActQ8` blocks -> `f16` (`out` holds `>= n_blocks * 64` bytes).
    pub fn cast_actq8_to_f16(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<u8>,
        act: &CudaSlice<u8>,
        n_blocks: usize,
    ) -> Result<()> {
        let nb = n_blocks as i32;
        let cfg = LaunchConfig {
            grid_dim: ((n_blocks as u32).div_ceil(4).max(1), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = s.launch_builder(&self.actq8_to_f16);
        lb.arg(out).arg(act).arg(&nb);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Directly repack a GPU-resident raw GGUF weight `[n_out, n_in]` into canonical `TLLM-W4`.
    pub fn repack_gguf(
        &self,
        s: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        src_ty: GgmlType,
        n_in: usize,
        n_out: usize,
    ) -> Result<W4Weight> {
        let Some(lut) = W4LutKind::for_gguf(src_ty) else {
            bail!("tllm_w4 repack: unsupported type {src_ty:?}");
        };
        if !n_in.is_multiple_of(32) {
            bail!("tllm_w4 repack requires n_in % 32 == 0, got {n_in}");
        }
        let shape = W4Shape::new(lut, n_in, n_out);
        let mut q4 = s.alloc_zeros::<u8>(shape.q4_bytes)?;
        let mut scales = s.alloc_zeros::<u8>(shape.scales_bytes)?;
        let mut mins = (shape.mins_bytes > 0).then(|| s.alloc_zeros::<u8>(shape.mins_bytes)).transpose()?;

        let f = match src_ty {
            GgmlType::IQ2XXS => &self.repack_iq2xxs,
            GgmlType::IQ2XS => &self.repack_iq2xs,
            GgmlType::IQ2S => &self.repack_iq2s,
            GgmlType::IQ3S => &self.repack_iq3s,
            GgmlType::IQ3XXS => &self.repack_iq3xxs,
            GgmlType::IQ4XS => &self.repack_iq4xs,
            GgmlType::Q4_0 => &self.repack_q4_0,
            GgmlType::Q4K => &self.repack_q4_k,
            GgmlType::MXFP4 => &self.repack_mxfp4,
            other => bail!("tllm_w4 direct repack not yet implemented for {other:?}"),
        };
        let total_slabs = ((n_in / 16) * (shape.n_pad / 64)) as u32;
        let cfg = LaunchConfig {
            grid_dim: (total_slabs.div_ceil(4).max(1), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (k_i, nr_i, np_i) = (n_in as i32, n_out as i32, shape.n_pad as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(f);
        if let Some(mn) = mins.as_mut() {
            lb.arg(&mut q4).arg(&mut scales).arg(mn).arg(src).arg(&k_i).arg(&nr_i).arg(&np_i);
        } else {
            lb.arg(&mut q4).arg(&mut scales).arg(&null_ptr).arg(src).arg(&k_i).arg(&nr_i).arg(&np_i);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(W4Weight { shape, src_ty, q4, scales, mins })
    }

    /// Repack raw `Q4_K` (`[n_out, n_in]`) directly on GPU into `TLLM-Compact-U8` (`1.028×` raw VRAM).
    pub fn repack_cu8_q4k(
        &self,
        s: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        n_in: usize,
        n_out: usize,
    ) -> Result<Cu8Q4kWeight> {
        if !n_in.is_multiple_of(256) {
            bail!("tllm_cu8_q4k repack requires n_in % 256 == 0, got {n_in}");
        }
        let n_pad = n_out.div_ceil(64) * 64;
        let q4_b = (n_in / 16) * (n_pad / 64) * 32 * 16;
        let sm_b = (n_in / 32) * (n_pad / 64) * 8 * 16;
        let dd_b = (n_in / 256) * (n_pad / 64) * 16 * 16;
        let mut q4 = s.alloc_zeros::<u8>(q4_b)?;
        let mut sm8 = s.alloc_zeros::<u8>(sm_b)?;
        let mut ddm = s.alloc_zeros::<u8>(dd_b)?;
        let total_slabs = ((n_in / 16) * (n_pad / 64)) as u32;
        let cfg = LaunchConfig {
            grid_dim: (total_slabs.div_ceil(4).max(1), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (k_i, nr_i, np_i) = (n_in as i32, n_out as i32, n_pad as i32);
        let mut lb = s.launch_builder(&self.repack_cu8_q4k);
        lb.arg(&mut q4).arg(&mut sm8).arg(&mut ddm).arg(src).arg(&k_i).arg(&nr_i).arg(&np_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(Cu8Q4kWeight { n_in, n_out, n_pad, q4, sm8, ddm })
    }

    /// Execute `y[m, n_out] = a_f16[m, n_in] * W^T` using `TLLM-Compact-U8 Q4_K`.
    pub fn gemm_cu8_q4k_f16(
        &self,
        s: &Arc<CudaStream>,
        y: &mut CudaSlice<f32>,
        a_f16: &CudaSlice<u8>,
        w: &Cu8Q4kWeight,
        m: usize,
        split_k: usize,
    ) -> Result<()> {
        let k_grps = w.n_in / 32;
        let sk = split_k.max(1);
        let (f, kg_ps, eff_sk) = if sk == 1 {
            let f = if m <= 16 { &self.cu8_q4k_m16 } else { &self.cu8_q4k_m32 };
            (f, k_grps, 1usize)
        } else {
            let kg_ps = k_grps.div_ceil(sk).div_ceil(4) * 4;
            let eff_sk = k_grps.div_ceil(kg_ps).max(1);
            let f = if m <= 16 {
                if eff_sk == 1 {
                    &self.cu8_q4k_m16
                } else {
                    &self.cu8_q4k_m16_at
                }
            } else if eff_sk == 1 {
                &self.cu8_q4k_m32
            } else {
                &self.cu8_q4k_m32_at
            };
            (f, kg_ps, eff_sk)
        };
        if eff_sk > 1 {
            s.memset_zeros(&mut y.slice_mut(0..m * w.n_out))?;
        }
        let gz = if m <= 16 { 1 } else { m.div_ceil(32) };
        let cfg = LaunchConfig {
            grid_dim: ((w.n_pad / 64) as u32, eff_sk as u32, gz as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 16384,
        };
        let (m_i, k_i, n_i, kg_i) = (m as i32, w.n_in as i32, w.n_out as i32, kg_ps as i32);
        let mut lb = s.launch_builder(f);
        lb.arg(y).arg(a_f16).arg(&w.q4).arg(&w.sm8).arg(&w.ddm).arg(&m_i).arg(&k_i).arg(&n_i).arg(&kg_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Repack raw `Q8_0` (`[n_out, n_in]`) directly on GPU into canonical `TLLM-W8` (`1.00×` size).
    pub fn repack_q8_0(&self, s: &Arc<CudaStream>, src: &CudaSlice<u8>, n_in: usize, n_out: usize) -> Result<W8Weight> {
        if !n_in.is_multiple_of(32) {
            bail!("tllm_w8 repack requires n_in % 32 == 0, got {n_in}");
        }
        let n_pad = n_out.div_ceil(64) * 64;
        let q8_bytes = (n_in / 16) * (n_pad / 64) * 64 * 16;
        let s_bytes = (n_in / 32) * (n_pad / 64) * 8 * 16;
        let mut q8 = s.alloc_zeros::<u8>(q8_bytes)?;
        let mut scales = s.alloc_zeros::<u8>(s_bytes)?;
        let total_slabs = ((n_in / 16) * (n_pad / 64)) as u32;
        let cfg = LaunchConfig {
            grid_dim: (total_slabs.div_ceil(4).max(1), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (k_i, nr_i, np_i) = (n_in as i32, n_out as i32, n_pad as i32);
        let mut lb = s.launch_builder(&self.repack_q8_0);
        lb.arg(&mut q8).arg(&mut scales).arg(src).arg(&k_i).arg(&nr_i).arg(&np_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(W8Weight { n_in, n_out, n_pad, q8, scales })
    }

    /// Execute `y[m, n_out] = a_f16[m, n_in] * W^T` using canonical `TLLM-W8` Tensor-Core `W8A16`.
    pub fn gemm_w8_f16(
        &self,
        s: &Arc<CudaStream>,
        y: &mut CudaSlice<f32>,
        a_f16: &CudaSlice<u8>,
        w: &W8Weight,
        m: usize,
        split_k: usize,
    ) -> Result<()> {
        let k_grps = w.n_in / 32;
        let sk = split_k.max(1);
        let (f, kg_ps, eff_sk) = if sk == 1 {
            let f = if m <= 16 { &self.w8_m16 } else { &self.w8_m32 };
            (f, k_grps, 1usize)
        } else {
            let kg_ps = k_grps.div_ceil(sk).div_ceil(4) * 4;
            let eff_sk = k_grps.div_ceil(kg_ps).max(1);
            let f = if m <= 16 {
                if eff_sk == 1 {
                    &self.w8_m16
                } else {
                    &self.w8_m16_at
                }
            } else if eff_sk == 1 {
                &self.w8_m32
            } else {
                &self.w8_m32_at
            };
            (f, kg_ps, eff_sk)
        };
        if eff_sk > 1 {
            s.memset_zeros(&mut y.slice_mut(0..m * w.n_out))?;
        }
        let gz = if m <= 16 { 1 } else { m.div_ceil(32) };
        let cfg = LaunchConfig {
            grid_dim: ((w.n_pad / 64) as u32, eff_sk as u32, gz as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 16384,
        };
        let (m_i, k_i, n_i, kg_i) = (m as i32, w.n_in as i32, w.n_out as i32, kg_ps as i32);
        let mut lb = s.launch_builder(f);
        lb.arg(y).arg(a_f16).arg(&w.q8).arg(&w.scales).arg(&m_i).arg(&k_i).arg(&n_i).arg(&kg_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Execute `y[m, n_out] = a_f16[m, n_in] * W^T` using canonical `TLLM-W4` Marlin `W4A16`.
    /// Writes directly into row-major `y[m, n_out]` (no padding scratch required).
    pub fn gemm_f16(
        &self,
        s: &Arc<CudaStream>,
        y: &mut CudaSlice<f32>,
        a_f16: &CudaSlice<u8>,
        w: &W4Weight,
        m: usize,
        split_k: usize,
    ) -> Result<()> {
        let fam = if w.shape.lut == W4LutKind::Iq2 { &self.iq2_g16 } else { &self.fams[w.shape.lut as usize] };
        let k_slabs = w.shape.n_in / 16;
        let sk = split_k.max(1);
        let (f, kt, eff_sk) = if sk == 1 {
            let f = if m <= 16 { &fam.m16 } else { &fam.m32 };
            (f, k_slabs, 1usize)
        } else {
            let kt = k_slabs.div_ceil(sk).div_ceil(8) * 8;
            let eff_sk = k_slabs.div_ceil(kt).max(1);
            let f = if m <= 16 {
                if eff_sk == 1 {
                    &fam.m16
                } else {
                    &fam.m16_at
                }
            } else if eff_sk == 1 {
                &fam.m32
            } else {
                &fam.m32_at
            };
            (f, kt, eff_sk)
        };
        if eff_sk > 1 {
            s.memset_zeros(&mut y.slice_mut(0..m * w.shape.n_out))?;
        }
        let gz = if m <= 16 { 1 } else { m.div_ceil(32) };
        let cfg = LaunchConfig {
            grid_dim: ((w.shape.n_pad / 64) as u32, eff_sk as u32, gz as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 16384,
        };
        let (m_i, k_i, n_i, kt_i) = (m as i32, w.shape.n_in as i32, w.shape.n_out as i32, kt as i32);
        let mn_null: u64 = 0;
        let mut lb = s.launch_builder(f);
        if let Some(mn) = w.mins.as_ref() {
            lb.arg(y).arg(a_f16).arg(&w.q4).arg(&w.scales).arg(mn).arg(&m_i).arg(&k_i).arg(&n_i).arg(&kt_i);
        } else {
            lb.arg(y).arg(a_f16).arg(&w.q4).arg(&w.scales).arg(&mn_null).arg(&m_i).arg(&k_i).arg(&n_i).arg(&kt_i);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

/// Reusable canonical `TLLM-W4` / `TLLM-Compact-U8 Q4_K` / `TLLM-W8` linear dispatcher for any backend.
/// Holds one shared `4 MiB` graph-safe `f16` activation scratch buffer.
pub struct CanonicalLinear {
    pub k: W4MarlinKernels,
    a16: std::sync::Mutex<Option<CudaSlice<u8>>>,
}

impl CanonicalLinear {
    /// Load if enabled (`TLLM_W4 != 0`) and GPU is Ampere+ (`cc >= 8.0`).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Option<Self>> {
        if !W4MarlinKernels::enabled() {
            return Ok(None);
        }
        let Some(k) = W4MarlinKernels::load(ctx)? else {
            return Ok(None);
        };
        let a16 = ctx.default_stream().alloc_zeros::<u8>(4 * 1024 * 1024)?;
        Ok(Some(Self { k, a16: std::sync::Mutex::new(Some(a16)) }))
    }

    /// Repack a dense `QuantWeight` directly on GPU into `Compact-U8 Q4_K`, `TLLM-W8`, or `TLLM-W4`.
    #[inline]
    pub fn repack(&self, s: &Arc<CudaStream>, w: &mut crate::quant::QuantWeight) -> Result<bool> {
        w.repack_to_w4(&self.k, s)
    }

    /// Run `y[m, n_out] = x · W^T` if `w` has been repacked; returns `Ok(false)` otherwise.
    pub fn try_matmul(
        &self,
        k: &crate::ptx::Kernels,
        w: &crate::quant::QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        m: u32,
    ) -> Result<bool> {
        if w.i8tc.is_none() && w.w4.is_none() && w.w8.is_none() && w.cu8.is_none() {
            return Ok(false);
        }
        let stream = k.stream();
        let m_u = m as usize;
        if let Some(i8) = w.i8tc.as_ref() {
            let sk = W4MarlinKernels::default_split_k_i8tc(m_u, w.n_in, w.n_out);
            if let Some(act) = x_act {
                self.k.gemm_i8tc_act(stream, y, act, i8, m_u, sk)?;
            } else {
                let need = (m_u * w.n_in / 32) * 40;
                let mut guard = self.a16.lock().unwrap();
                if guard.as_ref().is_none_or(|b| b.len() < need) {
                    *guard = Some(stream.alloc_zeros::<u8>(need.next_power_of_two().max(4 * 1024 * 1024))?);
                }
                let abuf = guard.as_mut().unwrap();
                k.quantize_act_q8(abuf, x, (m_u * w.n_in / 32) as u32)?;
                self.k.gemm_i8tc_act(stream, y, abuf, i8, m_u, sk)?;
            }
            if w.out_scale != 1.0 {
                k.scale(y, w.out_scale, m * w.n_out as u32)?;
            }
            return Ok(true);
        }
        let need_bytes = m_u * w.n_in * 2;
        let mut guard = self.a16.lock().unwrap();
        if guard.as_ref().is_none_or(|b| b.len() < need_bytes) {
            *guard = Some(stream.alloc_zeros::<u8>(need_bytes.next_power_of_two().max(4 * 1024 * 1024))?);
        }
        let a16 = guard.as_mut().unwrap();
        if let Some(act) = x_act {
            self.k.cast_actq8_to_f16(stream, a16, act, (m_u * w.n_in) / 32)?;
        } else {
            self.k.cast_f32_to_f16(stream, a16, x, m_u * w.n_in)?;
        }
        let sk = W4MarlinKernels::default_split_k(m_u, w.n_in, w.n_out);
        if let Some(cu8) = w.cu8.as_ref() {
            self.k.gemm_cu8_q4k_f16(stream, y, a16, cu8, m_u, sk)?;
        } else if let Some(w4) = w.w4.as_ref() {
            self.k.gemm_f16(stream, y, a16, w4, m_u, sk)?;
        } else if let Some(w8) = w.w8.as_ref() {
            self.k.gemm_w8_f16(stream, y, a16, w8, m_u, sk)?;
        }
        if w.out_scale != 1.0 {
            k.scale(y, w.out_scale, m * w.n_out as u32)?;
        }
        Ok(true)
    }
}

/// Loaded `TLLM-FP8` (`E4M3FN`) Tensor-Core GEMM & GEMV kernel suite
/// (`kernels/cuda/tllm_int8_fp8.cu`).
///
/// Uses native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` on Ada/Hopper+ (`cc >= 8.9`),
/// and exact branchless `E4M3FN -> f16` + `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
/// on Ampere (`cc 8.0..8.6`).
pub struct Fp8Kernels {
    repack: CudaFunction,
    quant_f32_to_fp8: CudaFunction,
    m16: CudaFunction,
    m16_at: CudaFunction,
    m32: CudaFunction,
    m32_at: CudaFunction,
    m1_f32: CudaFunction,
    native_fp8_mma: bool,
}

impl Fp8Kernels {
    /// True if `TLLM-FP8` dispatch is enabled (`TLLM_FP8=0` disables).
    pub fn enabled() -> bool {
        std::env::var("TLLM_FP8").map_or(true, |v| v != "0")
    }

    /// True when `(k, n_out)` satisfies kernel alignment (`k > 0`, `k % 32 == 0`, `n_out > 0`).
    pub fn supports_shape(k: usize, n_out: usize) -> bool {
        k > 0 && k.is_multiple_of(32) && n_out > 0
    }

    /// True when `TLLM_FP8` is enabled and `(k, n_out)` satisfies kernel alignment.
    pub fn can_dispatch(k: usize, n_out: usize) -> bool {
        Self::enabled() && Self::supports_shape(k, n_out)
    }

    /// Exact byte size of canonical packed `[K/32, N_pad/64, 128] uint4` FP8 weight tiles.
    pub fn packed_bytes(k: usize, n_out: usize) -> usize {
        (k / 32) * n_out.div_ceil(64) * 128 * 16
    }

    /// Wave-balanced default split-K factor for `TLLM-FP8` (`sk=8` for `m<=16`, `sk=4` for `m<=32`).
    pub fn default_split_k(m: usize, k: usize, _n_out: usize) -> usize {
        if m > 32 || k < 1024 {
            1
        } else if m <= 16 {
            8
        } else {
            4
        }
    }

    /// True when loaded with native Ada/Hopper+ `sm_89` `e4m3` MMA PTX.
    pub fn is_native_fp8_mma(&self) -> bool {
        self.native_fp8_mma
    }

    /// Load `tllm_int8_fp8` PTX for `ctx`: selects `sm_89` PTX when `cc >= (8, 9)`, else `sm_86`.
    /// Returns `Ok(None)` on pre-Ampere GPUs (`cc < 8.0`) or when `TLLM_FP8=0`.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Option<Self>> {
        if !Self::enabled() {
            return Ok(None);
        }
        let cc = ctx.compute_capability().unwrap_or((0, 0));
        if cc.0 < 8 {
            return Ok(None);
        }
        let native_fp8_mma = cc >= (8, 9);
        let src = if native_fp8_mma { FP8_SM89_PTX } else { FP8_SM86_PTX };
        let m = ctx.load_module(cudarc::nvrtc::Ptx::from_src(src)).context("load tllm_int8_fp8 PTX")?;
        Ok(Some(Self {
            repack: m.load_function("tllm_repack_fp8_e4m3_tc")?,
            quant_f32_to_fp8: m.load_function("tllm_quant_f32_to_fp8")?,
            m16: m.load_function("tllm_fp8_m16")?,
            m16_at: m.load_function("tllm_fp8_m16_at")?,
            m32: m.load_function("tllm_fp8_m32")?,
            m32_at: m.load_function("tllm_fp8_m32_at")?,
            m1_f32: m.load_function("tllm_fp8_m1_f32")?,
            native_fp8_mma,
        }))
    }

    /// Repack row-major `E4M3FN` `[n_real, k]` bytes into canonical `[k/32, n_pad/64, 128] uint4`.
    /// Returns `n_pad` (`n_real.div_ceil(64) * 64`).
    pub fn repack_e4m3(
        &self,
        s: &Arc<CudaStream>,
        out_q: &mut CudaSlice<u8>,
        src_u8: &CudaSlice<u8>,
        k: usize,
        n_real: usize,
    ) -> Result<usize> {
        if !Self::supports_shape(k, n_real) {
            bail!("tllm_fp8 repack: requires k > 0 && k % 32 == 0 && n_real > 0, got k={k}, n_real={n_real}");
        }
        let n_pad = n_real.div_ceil(64) * 64;
        let need_src = n_real.checked_mul(k).context("tllm_fp8 repack: src size overflow")?;
        let need_dst = Self::packed_bytes(k, n_real);
        if src_u8.len() < need_src {
            bail!("tllm_fp8 repack: src_u8 len {} < {need_src}", src_u8.len());
        }
        if out_q.len() < need_dst {
            bail!("tllm_fp8 repack: out_q len {} < {need_dst}", out_q.len());
        }
        let total_g = ((k / 32) * (n_pad / 64)) as u32;
        let cfg =
            LaunchConfig { grid_dim: (total_g.div_ceil(4).max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let (k_i, nr_i, np_i) = (k as i32, n_real as i32, n_pad as i32);
        let mut lb = s.launch_builder(&self.repack);
        lb.arg(out_q).arg(src_u8).arg(&k_i).arg(&nr_i).arg(&np_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(n_pad)
    }

    /// Quantize row-major `x_f32 [m, k]` into per-row scaled `E4M3FN` (`out_u8 [m, k]`, `out_scale [m]`).
    pub fn quant_f32_to_fp8(
        &self,
        s: &Arc<CudaStream>,
        out_u8: &mut CudaSlice<u8>,
        out_scale: &mut CudaSlice<f32>,
        x_f32: &CudaSlice<f32>,
        m: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let elems = m.checked_mul(k).context("tllm_fp8 quant: size overflow")?;
        if x_f32.len() < elems {
            bail!("tllm_fp8 quant: x_f32 len {} < {elems}", x_f32.len());
        }
        if out_u8.len() < elems {
            bail!("tllm_fp8 quant: out_u8 len {} < {elems}", out_u8.len());
        }
        if out_scale.len() < m {
            bail!("tllm_fp8 quant: out_scale len {} < {m}", out_scale.len());
        }
        let cfg = LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (m_i, k_i) = (m as i32, k as i32);
        let mut lb = s.launch_builder(&self.quant_f32_to_fp8);
        lb.arg(out_u8).arg(out_scale).arg(x_f32).arg(&m_i).arg(&k_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Zero-atomic `m=1` GEMV: `out[n_real] = (W_fp8 * x_f32) * row_scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_m1(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        x_f32: &CudaSlice<f32>,
        q: &CudaSlice<u8>,
        row_scale: Option<&CudaSlice<f32>>,
        k: usize,
        n_real: usize,
    ) -> Result<()> {
        if !Self::supports_shape(k, n_real) {
            bail!("tllm_fp8 m1: requires k > 0 && k % 32 == 0 && n_real > 0, got k={k}, n_real={n_real}");
        }
        let need_q = Self::packed_bytes(k, n_real);
        if out.len() < n_real {
            bail!("tllm_fp8 m1: out len {} < {n_real}", out.len());
        }
        if x_f32.len() < k {
            bail!("tllm_fp8 m1: x_f32 len {} < {k}", x_f32.len());
        }
        if q.len() < need_q {
            bail!("tllm_fp8 m1: q len {} < {need_q}", q.len());
        }
        if let Some(rs) = row_scale {
            if rs.len() < n_real {
                bail!("tllm_fp8 m1: row_scale len {} < {n_real}", rs.len());
            }
        }
        let cfg = LaunchConfig {
            grid_dim: (n_real.div_ceil(16) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 7 * 16 * 4,
        };
        let (k_i, n_i) = (k as i32, n_real as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(&self.m1_f32);
        lb.arg(out).arg(x_f32).arg(q);
        if let Some(rs) = row_scale {
            lb.arg(rs);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&k_i).arg(&n_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Execute `out[m, n_real] = (act_fp8 * W_fp8^T) * act_scale * row_scale`.
    /// Selects `m16`/`m32` tile and single-split (zero-atomic) or split-K `atomicAdd` kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_gemm(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        act_fp8: &CudaSlice<u8>,
        act_scale: Option<&CudaSlice<f32>>,
        q: &CudaSlice<u8>,
        row_scale: Option<&CudaSlice<f32>>,
        m: usize,
        k: usize,
        n_real: usize,
        split_k: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if !Self::supports_shape(k, n_real) {
            bail!("tllm_fp8 gemm: requires k > 0 && k % 32 == 0 && n_real > 0, got k={k}, n_real={n_real}");
        }
        let need_out = m.checked_mul(n_real).context("tllm_fp8 gemm: out size overflow")?;
        let need_act = m.checked_mul(k).context("tllm_fp8 gemm: act size overflow")?;
        let need_q = Self::packed_bytes(k, n_real);
        if out.len() < need_out {
            bail!("tllm_fp8 gemm: out len {} < {need_out}", out.len());
        }
        if act_fp8.len() < need_act {
            bail!("tllm_fp8 gemm: act_fp8 len {} < {need_act}", act_fp8.len());
        }
        if q.len() < need_q {
            bail!("tllm_fp8 gemm: q len {} < {need_q}", q.len());
        }
        if let Some(asc) = act_scale {
            if asc.len() < m {
                bail!("tllm_fp8 gemm: act_scale len {} < {m}", asc.len());
            }
        }
        if let Some(rs) = row_scale {
            if rs.len() < n_real {
                bail!("tllm_fp8 gemm: row_scale len {} < {n_real}", rs.len());
            }
        }

        let k_grps = k / 32;
        let sk = split_k.max(1);
        let (f, kg_ps, eff_sk) = if sk == 1 {
            let f = if m <= 16 { &self.m16 } else { &self.m32 };
            (f, k_grps, 1usize)
        } else {
            let kg_ps = k_grps.div_ceil(sk).div_ceil(4) * 4;
            let eff_sk = k_grps.div_ceil(kg_ps).max(1);
            let f = if m <= 16 {
                if eff_sk == 1 {
                    &self.m16
                } else {
                    &self.m16_at
                }
            } else if eff_sk == 1 {
                &self.m32
            } else {
                &self.m32_at
            };
            (f, kg_ps, eff_sk)
        };
        if eff_sk > 1 {
            s.memset_zeros(&mut out.slice_mut(0..need_out))?;
        }
        let gz = if m <= 16 { 1 } else { m.div_ceil(32) };
        let cfg = LaunchConfig {
            grid_dim: (n_real.div_ceil(64) as u32, eff_sk as u32, gz as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 3 * 1024 * 4,
        };
        let (m_i, k_i, n_i, kg_i) = (m as i32, k as i32, n_real as i32, kg_ps as i32);
        let null_ptr: u64 = 0;
        let mut lb = s.launch_builder(f);
        lb.arg(out).arg(act_fp8);
        if let Some(asc) = act_scale {
            lb.arg(asc);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(q);
        if let Some(rs) = row_scale {
            lb.arg(rs);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&m_i).arg(&k_i).arg(&n_i).arg(&kg_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Safe dispatch helper checking `TLLM_FP8 != 0` and `(k, n_real)` alignment.
    /// Returns `Ok(false)` when disabled or unaligned; otherwise runs `m == 1` GEMV or
    /// `quant_f32_to_fp8` + `matmul_gemm` and returns `Ok(true)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_matmul_f32(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        x_f32: &CudaSlice<f32>,
        q: &CudaSlice<u8>,
        row_scale: Option<&CudaSlice<f32>>,
        act_fp8: &mut CudaSlice<u8>,
        act_scale: &mut CudaSlice<f32>,
        m: usize,
        k: usize,
        n_real: usize,
    ) -> Result<bool> {
        if !Self::can_dispatch(k, n_real) {
            return Ok(false);
        }
        if m == 0 {
            return Ok(true);
        }
        if m == 1 {
            self.matmul_m1(s, out, x_f32, q, row_scale, k, n_real)?;
            return Ok(true);
        }
        self.quant_f32_to_fp8(s, act_fp8, act_scale, x_f32, m, k)?;
        let sk = Self::default_split_k(m, k, n_real);
        self.matmul_gemm(s, out, act_fp8, Some(act_scale), q, row_scale, m, k, n_real, sk)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i8tc_plane_bytes_matches_i8tc_bytes_and_native_ratios() {
        let all_moe = [
            (GgmlType::Q8_0, I8tcKind::Q8_0),
            (GgmlType::Q4K, I8tcKind::Q4K),
            (GgmlType::IQ3S, I8tcKind::Iq3S),
            (GgmlType::IQ3XXS, I8tcKind::Iq3Xxs),
            (GgmlType::IQ4XS, I8tcKind::Iq4Xs),
            (GgmlType::IQ2XXS, I8tcKind::Iq2XxsQ4),
            (GgmlType::IQ2XS, I8tcKind::Iq2Q4),
            (GgmlType::IQ2S, I8tcKind::Iq2Q4),
            (GgmlType::Q2K, I8tcKind::Q2K),
            (GgmlType::Q3K, I8tcKind::Q3K),
            (GgmlType::IQ1S, I8tcKind::Iq1S),
            (GgmlType::IQ1M, I8tcKind::Iq1M),
            (GgmlType::Q2_0, I8tcKind::Q2_0),
            (GgmlType::NVFP4, I8tcKind::Nvfp4),
            (GgmlType::Q5_0, I8tcKind::Q5_0),
            (GgmlType::Q1_0, I8tcKind::Q1_0),
            (GgmlType::Q5K, I8tcKind::Q5K),
            (GgmlType::Q6K, I8tcKind::Q6K),
            (GgmlType::Q4_0, I8tcKind::Q4_0),
            (GgmlType::IQ4NL, I8tcKind::Iq4Nl),
            (GgmlType::MXFP4, I8tcKind::Mxfp4),
        ];
        let (n_in, n_out) = (2048usize, 1024usize);
        for (ty, expected_kind) in all_moe {
            let (kind, b0, b1, b2) = W4MarlinKernels::i8tc_plane_bytes(ty, n_in, n_out).unwrap();
            assert_eq!(kind, expected_kind, "kind mismatch for {ty:?}");
            let total = b0 + b1 + b2;
            assert_eq!(total, W4MarlinKernels::i8tc_bytes(ty, n_in, n_out), "byte sum mismatch for {ty:?}");
            assert!(b0 > 0 && b1 > 0, "empty p0/p1 for {ty:?}");
        }
        // Non-multiple-of-64 n_out pads identically.
        let (_, b0, b1, b2) = W4MarlinKernels::i8tc_plane_bytes(GgmlType::IQ1S, 256, 37).unwrap();
        assert_eq!(b0 + b1 + b2, W4MarlinKernels::i8tc_bytes(GgmlType::IQ1S, 256, 37));

        // Low-quant IQ1/IQ2 formats are strictly smaller native than repacked TLLM-INT8 (3.3125 bpw).
        for (ty, expected_ratio) in [
            (GgmlType::IQ1S, 2.120f64),   // 50 B / 256 elems = 1.5625 bpw
            (GgmlType::IQ1M, 1.893f64),   // 56 B / 256 elems = 1.7500 bpw
            (GgmlType::IQ2XXS, 1.606f64), // 66 B / 256 elems = 2.0625 bpw
            (GgmlType::IQ2XS, 1.432f64),  // 74 B / 256 elems = 2.3125 bpw
            (GgmlType::IQ2S, 1.293f64),   // 82 B / 256 elems = 2.5625 bpw
        ] {
            let (_, b0, b1, b2) = W4MarlinKernels::i8tc_plane_bytes(ty, n_in, n_out).unwrap();
            let raw_bytes = ty.bytes_for((n_in * n_out) as u64);
            let i8_bytes = b0 + b1 + b2;
            assert!(raw_bytes < i8_bytes, "expected raw < i8tc for {ty:?}: {raw_bytes} vs {i8_bytes}");
            let ratio = i8_bytes as f64 / raw_bytes as f64;
            assert!(
                (ratio - expected_ratio).abs() < 0.02,
                "unexpected native->i8tc ratio for {ty:?}: {ratio:.3} vs {expected_ratio:.3}"
            );
        }
    }

    #[test]
    fn i8sb_bytes_exceed_raw_superblocks() {
        assert!(W4MarlinKernels::i8sb_bytes(GgmlType::Q4K, 256, 64) > 144 * 64);
        assert!(W4MarlinKernels::i8sb_bytes(GgmlType::Q5K, 256, 64) > 176 * 64);
        assert!(W4MarlinKernels::i8sb_bytes(GgmlType::Q6K, 256, 64) > 210 * 64);
    }

    #[test]
    fn q5_1_layout_bytes_and_gating() {
        assert!(W4MarlinKernels::supports_i8tc(GgmlType::Q5_1, 32));
        assert!(W4MarlinKernels::supports_i8tc(GgmlType::Q5_1, 2048));
        assert!(!W4MarlinKernels::supports_i8tc(GgmlType::Q5_1, 16));
        assert!(W4MarlinKernels::supports_i8_moe(GgmlType::Q5_1, 2048));
        // Exact 1.000x raw GGUF VRAM: 24 B / 32 elems vs 34 B / 32 elems for Q8_0 fallback.
        let q5_1 = W4MarlinKernels::i8tc_bytes(GgmlType::Q5_1, 2048, 64);
        let q8_0 = W4MarlinKernels::i8tc_bytes(GgmlType::Q8_0, 2048, 64);
        assert_eq!(q5_1, (2048 / 32) * 64 * 24);
        assert_eq!(q8_0 - q5_1, (2048 / 32) * 64 * 10);
        // Non-multiple-of-64 N_out pads cleanly to 64.
        assert_eq!(W4MarlinKernels::i8tc_bytes(GgmlType::Q5_1, 64, 1), 2 * 64 * 24);
    }

    #[test]
    fn q5_1_repack_and_dot_bit_exact() {
        fn q5_hi_u8(h4: u32) -> u32 {
            (h4.wrapping_mul(0x0020_4081) & 0x0101_0101) << 4
        }
        fn f16_to_f32(bits: u16) -> f32 {
            let s = ((bits >> 15) & 1) as u32;
            let e = ((bits >> 10) & 0x1F) as i32;
            let f = (bits & 0x3FF) as u32;
            let out = if e == 0 {
                if f == 0 {
                    s << 31
                } else {
                    let mut mant = f;
                    let mut exp = -14i32;
                    while (mant & 0x400) == 0 {
                        mant <<= 1;
                        exp -= 1;
                    }
                    mant &= 0x3FF;
                    (s << 31) | (((exp + 127) as u32) << 23) | (mant << 13)
                }
            } else if e == 31 {
                (s << 31) | 0x7F80_0000 | (f << 13)
            } else {
                (s << 31) | (((e - 15 + 127) as u32) << 23) | (f << 13)
            };
            f32::from_bits(out)
        }
        fn dp4a_u8s8(wu: u32, a_s: u32) -> i32 {
            let mut acc = 0i32;
            for b in 0..4 {
                let w = ((wu >> (b * 8)) & 0xFF) as u8 as i32;
                let x = ((a_s >> (b * 8)) & 0xFF) as u8 as i8 as i32;
                acc += w * x;
            }
            acc
        }

        // Test 64 rows x 32 cols (1 full kg=0, nb=0 tile) with diverse d, m (incl. negative & zero),
        // qh (all 32 bits), qs (0..255), and signed int8 ActQ8 activations.
        let n_real = 53usize;
        let n_pad = 64usize;
        let mut src = vec![0u8; n_real * 24];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u32 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let d_lut: [u16; 8] = [0x0000, 0x3C00, 0xBC00, 0x3800, 0x3400, 0x2E66, 0x4000, 0x3555];
        let m_lut: [u16; 8] = [0x0000, 0xC000, 0x3E00, 0xB800, 0x4200, 0xAC00, 0x319A, 0xB400];
        for r in 0..n_real {
            let sp = &mut src[r * 24..(r + 1) * 24];
            let d = d_lut[r % d_lut.len()];
            let m = m_lut[(r * 3 + 1) % m_lut.len()];
            let qh = next_u32();
            sp[0..2].copy_from_slice(&d.to_le_bytes());
            sp[2..4].copy_from_slice(&m.to_le_bytes());
            sp[4..8].copy_from_slice(&qh.to_le_bytes());
            for i in 0..16 {
                sp[8 + i] = (next_u32() & 0xFF) as u8;
            }
        }
        let mut xq = [0i8; 32];
        for v in &mut xq {
            *v = ((next_u32() % 255) as i32 - 127) as i8;
        }
        let da = 0.03125f32;
        let sa: i32 = xq.iter().map(|&v| v as i32).sum();

        // Simulate `tllm_repack_q5_1_i8tc` into `q_plane[64][4]`, `h_plane[32][2]`, `dm_plane[16][4]`.
        let mut q_plane = [[0u32; 4]; 64];
        let mut h_plane = [[0u32; 2]; 32];
        let mut dm_plane = [[0u32; 4]; 16];
        for lane in 0..32usize {
            let grp = lane >> 2;
            let t = lane & 3;
            let mut w = [0u32; 8];
            let mut hb = [0u8; 8];
            for j in 0..8usize {
                let row = j * 8 + grp;
                if row < n_real {
                    let sp = &src[row * 24..(row + 1) * 24];
                    let qh = u32::from_le_bytes([sp[4], sp[5], sp[6], sp[7]]);
                    hb[j] = (((qh >> (t * 4)) & 0xF) | (((qh >> (16 + t * 4)) & 0xF) << 4)) as u8;
                    let mut pk = 0u32;
                    for e in 0..4usize {
                        pk |= (sp[8 + t * 4 + e] as u32) << (e * 8);
                    }
                    w[j] = pk;
                }
            }
            q_plane[lane] = [w[0], w[1], w[2], w[3]];
            q_plane[lane + 32] = [w[4], w[5], w[6], w[7]];
            h_plane[lane] =
                [u32::from_le_bytes([hb[0], hb[1], hb[2], hb[3]]), u32::from_le_bytes([hb[4], hb[5], hb[6], hb[7]])];
            if t == 0 {
                let mut dm = [0u32; 8];
                for j in 0..8usize {
                    let row = j * 8 + grp;
                    if row < n_real {
                        let sp = &src[row * 24..(row + 1) * 24];
                        dm[j] = u32::from_le_bytes([sp[0], sp[1], sp[2], sp[3]]);
                    }
                }
                dm_plane[grp * 2] = [dm[0], dm[1], dm[2], dm[3]];
                dm_plane[grp * 2 + 1] = [dm[4], dm[5], dm[6], dm[7]];
            }
        }

        // Verify `m1` / `m16` / `m32` and `m1x2` dot formulas against exact `dequant_q5_1` for all 64 cols.
        for row in 0..n_pad {
            let grp = row & 7;
            let j = row >> 3;
            let jp = j >> 2;
            let jk = j & 3;
            let dmw = dm_plane[grp * 2 + jp][jk];
            let dw = f16_to_f32((dmw & 0xFFFF) as u16);
            let mw = f16_to_f32((dmw >> 16) as u16);

            let mut d_sum = 0i32;
            let mut m1x2_sum = 0.0f32;
            for t in 0..4usize {
                let lane = grp * 4 + t;
                let u = q_plane[lane + jp * 32][jk];
                let h8 = (h_plane[lane][jp] >> (jk * 8)) & 0xFF;
                let b0 = (u & 0x0F0F_0F0F) | q5_hi_u8(h8 & 0xF);
                let b1 = ((u >> 4) & 0x0F0F_0F0F) | q5_hi_u8(h8 >> 4);
                let a0 = u32::from_le_bytes([
                    xq[t * 4] as u8,
                    xq[t * 4 + 1] as u8,
                    xq[t * 4 + 2] as u8,
                    xq[t * 4 + 3] as u8,
                ]);
                let a2 = u32::from_le_bytes([
                    xq[16 + t * 4] as u8,
                    xq[16 + t * 4 + 1] as u8,
                    xq[16 + t * 4 + 2] as u8,
                    xq[16 + t * 4 + 3] as u8,
                ]);
                let d_t = dp4a_u8s8(b1, a2) + dp4a_u8s8(b0, a0);
                d_sum += d_t;
                let mut term = (d_t as f32) * dw;
                if t == 0 {
                    term = (sa as f32).mul_add(mw, term);
                }
                m1x2_sum += term * da;
            }
            let got_m1 = ((d_sum as f32).mul_add(dw, (sa as f32) * mw)) * da;

            // Exact dequant_q5_1 reference directly from raw GGUF bytes.
            let mut ref_q_sum = 0i32;
            let mut ref_x_sum = 0i32;
            let mut ref_dot = 0.0f32;
            if row < n_real {
                let sp = &src[row * 24..(row + 1) * 24];
                let rd = f16_to_f32(u16::from_le_bytes([sp[0], sp[1]]));
                let rm = f16_to_f32(u16::from_le_bytes([sp[2], sp[3]]));
                let rqh = u32::from_le_bytes([sp[4], sp[5], sp[6], sp[7]]);
                for i in 0..32usize {
                    let q4 = if i < 16 { sp[8 + i] & 0xF } else { sp[8 + i - 16] >> 4 };
                    let q5 = (q4 as u32) | (((rqh >> i) & 1) << 4);
                    assert!(q5 < 32);
                    let w = rd * (q5 as f32) + rm;
                    let x = da * (xq[i] as f32);
                    ref_q_sum += (q5 as i32) * (xq[i] as i32);
                    ref_x_sum += xq[i] as i32;
                    ref_dot += w * x;
                }
            }
            assert_eq!(d_sum, ref_q_sum, "int32 dp4a mismatch at row {row}");
            if row < n_real {
                assert_eq!(sa, ref_x_sum);
            }
            let tol = 1e-4f32 * (1.0 + ref_dot.abs());
            assert!((got_m1 - ref_dot).abs() <= tol, "m1 mismatch row {row}: {got_m1} vs {ref_dot}");
            assert!((m1x2_sum - ref_dot).abs() <= tol, "m1x2 mismatch row {row}: {m1x2_sum} vs {ref_dot}");
        }
    }

    #[test]
    fn native_iq2xxs_gate_and_ptx_entries() {
        assert!(is_native_iq2xxs_moe(GgmlType::IQ2XXS, GgmlType::IQ2XXS, GgmlType::IQ2XXS, 2048, 512, 256));
        assert!(!is_native_iq2xxs_moe(GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2XXS, 2048, 512, 256));
        assert!(!is_native_iq2xxs_moe(GgmlType::IQ2XXS, GgmlType::IQ2XXS, GgmlType::IQ2XXS, 192, 512, 256));
        assert!(!is_native_iq2xxs_moe(GgmlType::IQ2XXS, GgmlType::IQ2XXS, GgmlType::IQ2XXS, 2048, 512, 513));
        assert!(!is_native_iq2xxs_moe(GgmlType::IQ2XXS, GgmlType::IQ2XXS, GgmlType::IQ2XXS, 0, 512, 256));
        for entry in [
            "tllm_iq2xxs_moe_m1(",
            "tllm_iq2xxs_moe_m1_acc(",
            "tllm_iq2xxs_moe_m1x2(",
            "tllm_iq2xxs_moe_m1x2_acc(",
            "tllm_iq2xxs_moe_grp(",
            "tllm_iq2xxs_moe_grp_acc(",
        ] {
            assert!(IQ2XXS_MOE_PTX.contains(entry), "missing entry {entry} in IQ2XXS_MOE_PTX");
        }
    }

    #[test]
    fn i8_moe_sqrelu_q8_and_q5_1_ptx_entries() {
        const SUFFIXES: [&str; 21] = [
            "q8_0", "q4k", "iq3s", "iq3xxs", "iq4xs", "iq2xxs", "iq2", "q2k", "q3k", "iq1s", "iq1m", "q2_0", "nvfp4",
            "q5_0", "q1_0", "q5k", "q6k", "q4_0", "iq4nl", "mxfp4", "q5_1",
        ];
        for sfx in SUFFIXES {
            for entry in [
                format!("tllm_i8_moe_{sfx}("),
                format!("tllm_i8_moe_{sfx}_acc("),
                format!("tllm_i8_moe_{sfx}_sqrelu_q8("),
                format!("tllm_i8_moe_m1_{sfx}("),
                format!("tllm_i8_moe_m1_{sfx}_acc("),
                format!("tllm_i8_moe_m1x2_{sfx}("),
                format!("tllm_i8_moe_m1x2_{sfx}_acc("),
                format!("tllm_i8_moe_m1x2_{sfx}_sqrelu_q8("),
            ] {
                assert!(I8MOE_PTX.contains(&entry), "missing entry {entry} in I8MOE_PTX");
            }
        }
        for entry in [
            "tllm_i8_moe_m1x2w16_q8_0_sqrelu_q8(",
            "tllm_i8_moe_m1x2w16_q4k_sqrelu_q8(",
            "tllm_i8_moe_m1x2w16_q5_0_sqrelu_q8(",
            "tllm_i8_moe_m1x2w16_q5_1_sqrelu_q8(",
            "tllm_i8_moe_m1x4_q4k(",
            "tllm_i8_moe_m1x4_q4k_acc(",
            "tllm_i8_moe_m1x4_q5_0(",
            "tllm_i8_moe_m1x4_q5_0_acc(",
            "tllm_i8_moe_m1x4_q5_1(",
            "tllm_i8_moe_m1x4_q5_1_acc(",
        ] {
            assert!(I8MOE_PTX.contains(entry), "missing entry {entry} in I8MOE_PTX");
        }
    }
}
