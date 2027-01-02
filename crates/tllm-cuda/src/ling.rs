//! Ling (`bailingmoe3`: Ling-3.2-Air, Ling-3.3-flash) CUDA backend.
//!
//! A port of llama.cpp's `src/models/bailingmoe3.cpp` (the desktop CPU oracle `tllm-wgpu/src/cpu/ling.rs` greedy-matches
//! it on the real IQ2_XXS file) onto the existing CUDA infrastructure:
//!
//! * layers alternate **Kimi-Delta-Attention** (per-channel gated delta rule, short q/k/v convolutions, kernels
//!   `ling_kda_*`) with **absorbed MLA** over a paged latent KV pool ([`crate::mla`], shared with GLM-5.x /
//!   DeepSeek-V4.1 / Mistral-Large-4);
//! * the FFN is dense SwiGLU for the leading layers and, after them, a DeepSeek-V3 group-limited sigmoid MoE (bias
//!   corrected selection, renormalised + scaled weights) plus one shared expert, with llama.cpp's clamped SwiGLU on the
//!   layers that carry `swiglu_clamp_*`;
//! * routed experts that do not fit in VRAM live in **pinned host memory** and are read by the expert kernels directly
//!   over PCIe through UVA (no host synchronisation, so the decode step stays capturable in a CUDA graph);
//! * continuous batching: a step is a list of *segments* (one sequence each: a prefill chunk or a single decode
//!   token), all of them run through every layer together; decode batches of any size replay one CUDA graph.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::sys as cu;
use cudarc::driver::{
    sys, CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use tllm_core::device_sample::{DeviceSampling, SampleCandidates};
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits, StepOutput};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_core::ops;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::dflash::PinnedHostD2h;
use crate::mla::{rope_rows, BlockAllocator, MlaDims, MlaKernels, MlaPool, MlaProj, MlaProjBf16, MlaStep, MlaWeights};
use crate::moe_cpu_avx2::{act_quant_q8_k, cpu_moe_batch_native, BlockQ8K, CpuActivation, CpuMoeNativeJob, QK_K};
use crate::ptx::{parse_sample_row, Kernels, KERNELS_PTX, KERNELS_PTX_SM80, SAMPLE_OUT_STRIDE};
use crate::quant::{IsqMode, QuantWeight};
use crate::unified_moe::{
    cpu_swiglu_inplace, dynamic_eviction_params, moe_cpu_threads, moe_hybrid_for_residency, moe_native_h2d_enabled,
    order_misses_for_fetch, probe_link_once, BusShareTuner, HybridShareController, MissFetchCandidate, PinnedPlane,
    SlotTracker, TieredScratchArena, TieredSlotPolicy, UnifiedI8Matrix, UnifiedMoeLayer, DEFAULT_PREFETCH_LEAD_TICKS,
};

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LingConfig {
    pub hidden: usize,
    /// trunk layers (without the NextN / MTP block)
    pub n_layers: usize,
    pub n_nextn: usize,
    pub vocab: usize,
    pub eps: f32,
    pub n_heads: usize,
    pub kda_dim: usize,
    pub d_conv: usize,
    pub safe_gate: bool,
    pub lower_bound: f32,
    pub mla: MlaDims,
    pub q_lora: usize,
    pub rope_theta: f64,
    pub rope_sections: Option<[usize; 4]>,
    /// Optional sparse-indexer metadata (`attention.indexer.*`, Ling-3.3-flash). Currently `ling.rs`
    /// runs dense absorbed MLA and does not load `indexer.*` / `indexer_compressor_*` tensors.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub idx_kpool: usize,
    pub idx_kpool_select_tail: bool,
    pub n_dense: usize,
    pub n_ff_dense: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_groups: usize,
    pub groups_used: usize,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub n_ff_exp: usize,
    pub n_ff_shared: usize,
    pub recurrent: Vec<bool>,
    pub clamp_exp: Vec<f32>,
    pub clamp_shared: Vec<f32>,
}

impl LingConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(
            matches!(arch, "bailingmoe3" | "bailing_moe_v3" | "bailing_moe_v3_vl" | "bailingmoe3_vl"),
            "not a Ling GGUF (architecture {arch:?})"
        );
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let need = |k: &str| u(k).with_context(|| format!("missing {arch}.{k}"));
        let block_count = need("block_count")? as usize;
        let n_nextn = u("nextn_predict_layers").unwrap_or(0) as usize;
        ensure!(
            block_count > n_nextn,
            "{arch}.block_count ({block_count}) must exceed nextn_predict_layers ({n_nextn})"
        );
        let n_layers = block_count - n_nextn;
        let arr_f = |k: &str| -> Vec<f32> {
            match g.arch_key(k) {
                Some(Value::Array(a)) => a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect(),
                Some(v) => vec![v.as_f64().unwrap_or(0.0) as f32; block_count],
                _ => vec![],
            }
        };
        let n_heads = match g.arch_key("attention.head_count") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0).unwrap_or(0),
            Some(v) => v.as_u64().unwrap_or(0),
            None => 0,
        } as usize;
        ensure!(n_heads > 0, "missing {arch}.attention.head_count");
        let kv_heads: Vec<u64> = match g.arch_key("attention.head_count_kv") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
            _ => bail!("{arch}.attention.head_count_kv must be a per-layer array (0 = KDA layer)"),
        };
        ensure!(kv_heads.len() >= n_layers, "head_count_kv has {} entries for {n_layers} layers", kv_heads.len());
        let qk_head = need("attention.key_length_mla")? as usize;
        let qk_rope = need("rope.dimension_count")? as usize;
        let mut clamp_exp = arr_f("swiglu_clamp_exp");
        let mut clamp_shared = arr_f("swiglu_clamp_shexp");
        clamp_exp.resize(block_count, 0.0);
        clamp_shared.resize(block_count, 0.0);
        let safe_gate = g.arch_key("kda.safe_gate").and_then(Value::as_bool).unwrap_or(true);
        ensure!(safe_gate, "KDA kernels require {arch}.kda.safe_gate = true");
        let lower_bound = g.arch_key("kda.gate_lower_bound").and_then(Value::as_f64).unwrap_or(-5.0) as f32;
        ensure!(lower_bound < 0.0, "kda.gate_lower_bound must be negative");
        let gating_func = u("expert_gating_func").unwrap_or(2);
        ensure!(gating_func == 2, "Ling router requires {arch}.expert_gating_func = 2 (sigmoid), got {gating_func}");
        let rope_sections = match g.arch_key("rope.dimension_sections") {
            Some(Value::Array(a)) if a.len() >= 4 => Some([
                a[0].as_u64().unwrap_or(0) as usize,
                a[1].as_u64().unwrap_or(0) as usize,
                a[2].as_u64().unwrap_or(0) as usize,
                a[3].as_u64().unwrap_or(0) as usize,
            ]),
            _ => None,
        };
        let n_ff_exp = need("expert_feed_forward_length")? as usize;
        let cfg = Self {
            hidden: need("embedding_length")? as usize,
            n_layers,
            n_nextn,
            vocab: g
                .tensor("token_embd.weight")
                .map(|t| t.dims[1] as usize)
                .ok()
                .or_else(|| u("vocab_size").map(|v| v as usize))
                .context("no token_embd or vocab_size")?,
            eps: g.arch_key("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            n_heads,
            kda_dim: need("kda.head_dim")? as usize,
            d_conv: need("ssm.conv_kernel")? as usize,
            safe_gate,
            lower_bound,
            mla: MlaDims {
                n_heads,
                kv_lora: need("attention.kv_lora_rank")? as usize,
                qk_nope: qk_head - qk_rope,
                qk_rope,
                v_dim: need("attention.value_length_mla")? as usize,
            },
            q_lora: u("attention.q_lora_rank").unwrap_or(0) as usize,
            rope_theta: g.arch_key("rope.freq_base").and_then(Value::as_f64).unwrap_or(1e6),
            rope_sections,
            idx_heads: u("attention.indexer.head_count").unwrap_or(0) as usize,
            idx_dim: u("attention.indexer.key_length").unwrap_or(0) as usize,
            idx_top_k: u("attention.indexer.top_k").unwrap_or(0) as usize,
            idx_kpool: u("attention.indexer.kpool").unwrap_or(1).max(1) as usize,
            idx_kpool_select_tail: g
                .arch_key("attention.indexer.kpool_select_tail")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            n_dense: u("leading_dense_block_count").unwrap_or(0) as usize,
            n_ff_dense: need("feed_forward_length")? as usize,
            n_experts: need("expert_count")? as usize,
            top_k: need("expert_used_count")? as usize,
            n_groups: u("expert_group_count").unwrap_or(1).max(1) as usize,
            groups_used: u("expert_group_used_count").unwrap_or(1).max(1) as usize,
            norm_weights: g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true),
            weights_scale: g.arch_key("expert_weights_scale").and_then(Value::as_f64).unwrap_or(1.0) as f32,
            n_ff_exp,
            n_ff_shared: u("expert_shared_feed_forward_length").map(|v| v as usize).unwrap_or(n_ff_exp),
            recurrent: kv_heads.iter().take(n_layers).map(|&h| h == 0).collect(),
            clamp_exp,
            clamp_shared,
        };
        ensure!(cfg.kda_dim == 128, "KDA kernels are specialised to head_dim 128");
        ensure!(cfg.d_conv >= 2 && cfg.d_conv <= 8, "KDA conv kernel {} out of range", cfg.d_conv);
        ensure!(cfg.mla.kernel_supported(), "absorbed-MLA kernels need kv_lora 512 / rope 64 / nope 128 / v 128");
        ensure!(cfg.n_experts.is_multiple_of(32) && cfg.n_experts <= 512 && cfg.top_k <= 32, "router shape");
        ensure!(cfg.n_experts.is_multiple_of(cfg.n_groups) && cfg.n_groups <= 32, "router groups");
        Ok(cfg)
    }

    fn d_inner(&self) -> usize {
        self.n_heads * self.kda_dim
    }

    fn n_mla_layers(&self) -> usize {
        self.recurrent.iter().filter(|&&r| !r).count()
    }

    fn n_kda_layers(&self) -> usize {
        self.recurrent.iter().filter(|&&r| r).count()
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

struct LingKernels {
    kda_conv: CudaFunction,
    kda_prep: CudaFunction,
    kda_scan: CudaFunction,
    kda_post: CudaFunction,
    route: CudaFunction,
    moe_up: CudaFunction,
    moe_down: CudaFunction,
    dequant: CudaFunction,
    gemv_f32: CudaFunction,
    moe_up_q8: CudaFunction,
    moe_down_q8: CudaFunction,
    moe_sched: CudaFunction,
    moe_combine: CudaFunction,
    /// grouped tensor-core expert GEMM (`sm_80+` PTX only)
    moe_gemm: Option<CudaFunction>,
    swiglu: CudaFunction,
    gather: CudaFunction,
    mla: MlaKernels,
}

impl LingKernels {
    fn load(s: &Arc<CudaStream>, cc: ComputeCap) -> Result<Self> {
        // `TLLM_LING_PTX=<file>` loads the Ling kernels from a freshly built PTX (kernel development).
        let src = match std::env::var("TLLM_LING_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_LING_PTX {p}"))?,
            Err(_) if cc.major >= 8 => KERNELS_PTX_SM80.to_string(),
            Err(_) => KERNELS_PTX.to_string(),
        };
        // the decode expert GEMVs are latency-bound: cap their registers so every warp of the step is resident at once
        let reg_cap: u32 = std::env::var("TLLM_LING_MAXNREG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let src = if reg_cap > 0 {
            ["ling_moe_up_f32", "ling_moe_down_f32"].iter().fold(src, |src, e| with_maxnreg(src, e, reg_cap))
        } else {
            src
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load Ling PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with `crates/tllm-kernels/build-ptx.sh`"
                )
            })
        };
        Ok(Self {
            kda_conv: f("ling_kda_conv_f32")?,
            kda_prep: f("ling_kda_prep_f32")?,
            kda_scan: f("ling_kda_scan_f32")?,
            kda_post: f("ling_kda_post_f32")?,
            route: f("ling_route_f32")?,
            moe_up: f("ling_moe_up_f32")?,
            moe_down: f("ling_moe_down_f32")?,
            dequant: f("ling_dequant_bf16_f32")?,
            gemv_f32: f("ling_gemv_f32_rows")?,
            moe_up_q8: f("ling_moe_up_q8_f32")?,
            moe_down_q8: f("ling_moe_down_q8_f32")?,
            moe_sched: f("ling_moe_sched_f32")?,
            moe_combine: f("ling_moe_combine_f32")?,
            moe_gemm: module.load_function("ling_moe_gemm_f32").ok(),
            swiglu: f("ling_swiglu_f32")?,
            gather: f("ling_gather_rows_f32")?,
            mla: MlaKernels::load_with_bf16(&module, s.context())?,
        })
    }
}

/// Add `.maxnreg n` to the PTX entry `name` (a per-kernel register cap, like `__launch_bounds__`'s min-blocks hint).
fn with_maxnreg(src: String, name: &str, n: u32) -> String {
    let pat = format!(".entry {name}(");
    let Some(at) = src.find(&pat) else { return src };
    let Some(close) = src[at..].find(')').map(|i| at + i) else { return src };
    let Some(brace) = src[close..].find('{').map(|i| close + i) else { return src };
    let mut out = String::with_capacity(src.len() + 24);
    out.push_str(&src[..brace]);
    out.push_str(&format!(".maxnreg {n}\n"));
    out.push_str(&src[brace..]);
    out
}

/// Rows from which the MoE uses the grouped tensor-core GEMM instead of the per-pair dp4a GEMVs (measured on a 4090D
/// with 16..64 concurrent decodes: per-pair is 1.3-1.5x faster up to 64 rows, so only prefill-sized batches group).
const GROUPED_MIN_ROWS: usize = 128;

/// Rows from which the dense (attention / shared-expert / dense-FFN) projections use dequant-to-bf16 + tensor cores.
const DENSE_MIN_ROWS: usize = 12;

fn cfg1(grid: (u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

// ---------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------

/// `[n_exp]` expert matrices of one GGUF `[n_exp, n_out, n_in]` tensor, resident in VRAM and addressed through a
/// device pointer table (server mode keeps every weight on the GPU: no host offload).
struct Experts {
    #[allow(dead_code)]
    dev: CudaSlice<u8>,
    ptrs: CudaSlice<u64>,
    ty: GgmlType,
}

/// True when `ling_k.rs`'s `row_dot_q8` (`ling_moe_{up,down}_q8_f32`) implements `ty`.
/// Its `raw_load` / `raw_parts` only handle types 16, 18, 21, 22 (`_ =>` assumes `IQ3_S`),
/// so passing e.g. `IQ1_M` (type 29) would misread 56-byte blocks as 110-byte `IQ3_S` blocks.
fn supports_ling_q8_moe(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::IQ2XXS | GgmlType::IQ3XXS | GgmlType::IQ3S | GgmlType::IQ2S)
}

/// True when `TLLM-INT8` MoE kernels (`launch_m1` / `launch_grouped`) support `(ty, n_in)`.
fn supports_i8_moe(ty: GgmlType, n_in: usize) -> bool {
    crate::w4_marlin::W4MarlinKernels::i8tc_enabled() && crate::w4_marlin::W4MarlinKernels::supports_i8_moe(ty, n_in)
}

fn i8_expert_bytes(ty: GgmlType, n_in: usize, n_out: usize, n_local: usize) -> usize {
    if !supports_i8_moe(ty, n_in) {
        return 0;
    }
    crate::w4_marlin::W4MarlinKernels::i8tc_bytes(ty, n_in, n_out).saturating_mul(n_local)
}

/// Repack one 3-D GGUF expert tensor straight into a single-copy `Resident` [`UnifiedI8Matrix`].
/// Peak temporary VRAM is bounded to one raw expert (`tmp`).
fn load_resident_i8_matrix(
    g: &Gguf,
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    name: &str,
    tmp: &mut CudaSlice<u8>,
) -> Result<(UnifiedI8Matrix, GgmlType)> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    ensure!(
        n_exp > 0 && n_exp <= 512 && supports_i8_moe(t.ty, n_in),
        "{name}: resident TLLM-INT8 unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})",
        t.ty
    );
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(tmp.len() >= per, "{name}: temp buffer {} < expert size {per}", tmp.len());

    let mut kind = crate::w4_marlin::I8tcKind::Q8_0;
    let mut weights = Vec::with_capacity(n_exp);
    let mut global_indices = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        s.memcpy_htod(&raw[e * per..(e + 1) * per], &mut tmp.slice_mut(0..per))?;
        let w = w4k.repack_i8tc(s, tmp, t.ty, n_in, n_out)?;
        kind = w.kind;
        weights.push(w);
        global_indices.push(e);
    }
    s.synchronize()?;
    let mat = UnifiedI8Matrix::from_resident(s, kind, n_in, n_out, n_exp, weights, &global_indices)?;
    Ok((mat, t.ty))
}

/// Repack one 3-D expert tensor expert-by-expert directly into page-locked host `(p0, p1, p2)`
/// planes (zero duplicate `Vec<u8>` copy) and wrap them in [`UnifiedI8Matrix::from_tiered_pinned_sharded`].
/// Peak VRAM is bounded to a single expert (`~tmp + 1 I8tcWeight`).
fn load_tiered_i8_matrix(
    g: &Gguf,
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    w4k: &Arc<crate::w4_marlin::W4MarlinKernels>,
    name: &str,
    n_slots: usize,
    tmp: &mut CudaSlice<u8>,
) -> Result<(UnifiedI8Matrix, GgmlType)> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    ensure!(
        n_exp > 0 && n_exp <= 512 && supports_i8_moe(t.ty, n_in),
        "{name}: tiered TLLM-INT8 fallback unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})",
        t.ty
    );
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(tmp.len() >= per, "{name}: temp buffer {} < expert size {per}", tmp.len());

    if moe_native_h2d_enabled()
        && matches!(
            t.ty,
            GgmlType::IQ1S
                | GgmlType::IQ1M
                | GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ2S
                | GgmlType::IQ3XXS
                | GgmlType::IQ3S
                | GgmlType::IQ4XS
                | GgmlType::Q2K
                | GgmlType::Q4K
        )
    {
        let (_kind, b0, b1, b2) = crate::w4_marlin::W4MarlinKernels::i8tc_plane_bytes(t.ty, n_in, n_out)?;
        let i8_per = b0 + b1 + b2;
        if per <= i8_per {
            let mut raw_host = PinnedPlane::zeros(n_exp * per);
            raw_host.slice_mut(0, n_exp * per).copy_from_slice(&raw[..n_exp * per]);
            let h2d = ctx.new_stream()?;
            let mat = UnifiedI8Matrix::from_tiered_native_pinned_sharded(
                s,
                h2d,
                Arc::clone(w4k),
                t.ty,
                n_in,
                n_out,
                n_exp,
                0,
                n_exp,
                n_slots,
                raw_host,
            )?;
            tracing::debug!(
                tensor = name,
                ty = ?t.ty,
                native_mib = format_args!("{:.1}", (n_exp * per) as f64 / (1u64 << 20) as f64),
                i8tc_mib = format_args!("{:.1}", (n_exp * i8_per) as f64 / (1u64 << 20) as f64),
                ratio = format_args!("{:.2}x", i8_per as f64 / per as f64),
                "Ling: native-bytes H2D + on-GPU repack enabled"
            );
            return Ok((mat, t.ty));
        }
    }

    let mut kind = crate::w4_marlin::I8tcKind::Q8_0;
    let mut b0 = 0usize;
    let mut b1 = 0usize;
    let mut b2 = 0usize;
    let mut p0: Option<PinnedPlane> = None;
    let mut p1: Option<PinnedPlane> = None;
    let mut p2: Option<PinnedPlane> = None;

    for e in 0..n_exp {
        s.memcpy_htod(&raw[e * per..(e + 1) * per], &mut tmp.slice_mut(0..per))?;
        let w = w4k.repack_i8tc(s, tmp, t.ty, n_in, n_out)?;
        if e == 0 {
            kind = w.kind;
            b0 = w.p0.len();
            b1 = w.p1.len();
            b2 = w.p2.as_ref().map_or(0, CudaSlice::len);
            p0 = Some(PinnedPlane::zeros(n_exp * b0));
            p1 = Some(PinnedPlane::zeros(n_exp * b1));
            p2 = (b2 > 0).then(|| PinnedPlane::zeros(n_exp * b2));
        } else {
            ensure!(
                w.p0.len() == b0 && w.p1.len() == b1 && w.p2.as_ref().map_or(0, CudaSlice::len) == b2,
                "{name}: expert {e} repacked plane size mismatch"
            );
        }
        s.memcpy_dtoh(&w.p0, p0.as_mut().context("missing p0 plane")?.slice_mut(e * b0, b0))?;
        s.memcpy_dtoh(&w.p1, p1.as_mut().context("missing p1 plane")?.slice_mut(e * b1, b1))?;
        if let (Some(wp2), Some(dst2)) = (w.p2.as_ref(), p2.as_mut()) {
            s.memcpy_dtoh(wp2, dst2.slice_mut(e * b2, b2))?;
        }
    }
    s.synchronize()?;
    let mat = UnifiedI8Matrix::from_tiered_pinned_sharded(
        ctx,
        s,
        kind,
        n_in,
        n_out,
        n_exp,
        0,
        n_exp,
        n_slots,
        p0.context("missing p0 plane")?,
        p1.context("missing p1 plane")?,
        p2,
        b0,
        b1,
        b2,
    )?;
    Ok((mat, t.ty))
}

/// Contiguous layer ranges `(lo, hi)` per GPU, proportional to each GPU's free memory (embedding on the first stage,
/// LM head on the last). `TLLM_LING_SPLIT=a,b,...` overrides the per-stage layer counts.
fn split_layers(g: &Gguf, c: &LingConfig, ords: &[usize]) -> Result<Vec<(usize, usize)>> {
    let n = c.n_layers;
    let k = ords.len();
    if let Ok(v) = std::env::var("TLLM_LING_SPLIT") {
        let cnt: Vec<usize> = v.split(',').filter_map(|t| t.trim().parse().ok()).collect();
        ensure!(
            cnt.len() == k && cnt.iter().sum::<usize>() == n,
            "TLLM_LING_SPLIT must list {k} counts summing to {n}"
        );
        let mut lo = 0;
        return Ok(cnt
            .into_iter()
            .map(|c| {
                lo += c;
                (lo - c, lo)
            })
            .collect());
    }
    let mut bytes = vec![0u64; n];
    for t in &g.tensors {
        if let Some(rest) = t.name.strip_prefix("blk.") {
            if let Some(il) = rest.split('.').next().and_then(|x| x.parse::<usize>().ok()) {
                if il < n {
                    bytes[il] += t.n_bytes() as u64;
                }
            }
        }
    }
    let embd = g.tensor("token_embd.weight").map(|t| t.n_bytes() as u64).unwrap_or(0);
    let head = g.tensor("output.weight").map(|t| t.n_bytes() as u64).unwrap_or(embd);
    let mut cap = Vec::with_capacity(k);
    for &o in ords {
        let ctx = CudaContext::new(o).with_context(|| format!("GPU {o}"))?;
        cap.push(ctx.mem_get_info()?.0 as f64);
    }
    let total: f64 = bytes.iter().sum::<u64>() as f64 + embd as f64 + head as f64;
    let cap_sum: f64 = cap.iter().sum();
    let (mut out, mut lo, mut acc, mut cum_cap) = (Vec::new(), 0usize, embd as f64, 0.0);
    for (i, cp) in cap.iter().enumerate() {
        cum_cap += cp;
        let target = total * cum_cap / cap_sum;
        let mut hi = lo;
        while hi < n && (i + 1 == k || acc + bytes[hi] as f64 / 2.0 <= target) {
            acc += bytes[hi] as f64;
            hi += 1;
        }
        if i + 1 == k {
            hi = n;
        }
        ensure!(hi > lo, "Ling: GPU {} would get no layers", ords[i]);
        out.push((lo, hi));
        lo = hi;
    }
    Ok(out)
}

fn expert_bytes(g: &Gguf, name: &str) -> Result<usize> {
    Ok(g.tensor(name)?.ty.bytes_for(g.tensor(name)?.n_elements()))
}

fn load_experts(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<Experts> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    let dev = crate::quant::upload_padded(s, raw)?;
    let base = dev.device_ptr(s).0;
    let table: Vec<u64> = (0..n_exp).map(|e| base + (e * per) as u64).collect();
    Ok(Experts { dev, ptrs: s.clone_htod(&table)?, ty: t.ty })
}

fn load_w(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    QuantWeight::load_2d(g, s, name, IsqMode::None).with_context(|| format!("loading {name}"))
}

/// Round-to-nearest-even `f32 -> bf16` raw bit conversion (matches `hy4.rs` / `tp.rs`).
#[inline(always)]
fn f32_to_bf16_u16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x0000_7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Any tensor as host `bf16` (`Vec<u16>`). Zero-conversion LE copy when already `GgmlType::BF16`;
/// otherwise dequantized row-by-row with a single row scratch buffer to avoid large host `f32` allocations.
fn host_bf16(g: &Gguf, name: &str) -> Result<Vec<u16>> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    let n = t.n_elements() as usize;
    let row = t.dims[0] as usize;
    ensure!(row > 0 && n.is_multiple_of(row), "{name}: invalid dimensions {:?}", t.dims);
    let raw = g.tensor_bytes(t)?;
    if t.ty == GgmlType::BF16 {
        ensure!(raw.len() == n * 2, "{name}: BF16 byte size {} != {}", raw.len(), n * 2);
        return Ok(raw.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect());
    }
    let rb = t.ty.bytes_for(row as u64);
    let mut row_f32 = vec![0.0f32; row];
    let mut out = Vec::with_capacity(n);
    for r in 0..n / row {
        ops::dequant_gguf_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut row_f32)?;
        out.extend(row_f32.iter().copied().map(f32_to_bf16_u16));
    }
    Ok(out)
}

/// Any tensor as host f32 (F32 / F16 / BF16 / quantized).
fn host_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    let n = t.n_elements() as usize;
    let row = t.dims[0] as usize;
    let rb = t.ty.bytes_for(row as u64);
    let raw = g.tensor_bytes(t)?;
    let mut out = vec![0.0f32; n];
    for r in 0..n / row {
        ops::dequant_gguf_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut out[r * row..(r + 1) * row])?;
    }
    Ok(out)
}

fn load_vec(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<CudaSlice<f32>> {
    Ok(s.clone_htod(&host_f32(g, name)?)?)
}

struct KdaW {
    q: QuantWeight,
    k: QuantWeight,
    v: QuantWeight,
    f_a: QuantWeight,
    g_a: QuantWeight,
    beta: QuantWeight,
    out: QuantWeight,
    /// `[q | k | v]`, each `[d_inner][d_conv]`
    conv: CudaSlice<f32>,
    a: CudaSlice<f32>,
    dt_b: CudaSlice<f32>,
    o_norm: CudaSlice<f32>,
}

/// MLA query projection: plain `wq`, or the low-rank `wq_b . rms_norm(wq_a x)` (`q_lora_rank > 0`, Ling-3.3-flash).
enum QProj {
    Plain(QuantWeight),
    Lora { a: QuantWeight, norm: CudaSlice<f32>, b: QuantWeight },
}

struct MlaW {
    q: QProj,
    kv_a: QuantWeight,
    gate: QuantWeight,
    out: QuantWeight,
    proj: MlaWeights,
}

#[allow(clippy::large_enum_variant)]
enum Mix {
    Kda(KdaW),
    Mla(MlaW),
}

#[allow(clippy::large_enum_variant)]
enum MoeExperts {
    /// Single-copy GPU-resident `TLLM-INT8` experts (`launch_m1` at `M=1`, `launch_grouped` at `M>=2`).
    ResidentUnified {
        layer: Box<UnifiedMoeLayer>,
        #[allow(dead_code)]
        gate_ty: GgmlType,
        #[allow(dead_code)]
        up_ty: GgmlType,
        #[allow(dead_code)]
        down_ty: GgmlType,
    },
    /// Tiered `TLLM-INT8` experts backed by pinned host RAM + bounded VRAM slot pool.
    Tiered {
        layer: Box<std::cell::RefCell<UnifiedMoeLayer>>,
        expert_blob_bytes: usize,
        #[allow(dead_code)]
        gate_ty: GgmlType,
        #[allow(dead_code)]
        up_ty: GgmlType,
        #[allow(dead_code)]
        down_ty: GgmlType,
    },
    /// Raw GGUF expert fallback when `canon`/`i8moe` is unavailable or `supports_i8_moe` is `false`.
    ResidentRaw { gate: Experts, up: Experts, down: Experts },
}

impl MoeExperts {
    #[allow(dead_code)]
    fn tys(&self) -> (GgmlType, GgmlType, GgmlType) {
        match self {
            Self::ResidentUnified { gate_ty, up_ty, down_ty, .. } | Self::Tiered { gate_ty, up_ty, down_ty, .. } => {
                (*gate_ty, *up_ty, *down_ty)
            }
            Self::ResidentRaw { gate, up, down } => (gate.ty, up.ty, down.ty),
        }
    }
}

struct MoeW {
    router: QuantWeight,
    bias: CudaSlice<f32>,
    experts: MoeExperts,
    sh_gate: QuantWeight,
    sh_up: QuantWeight,
    sh_down: QuantWeight,
}

#[allow(clippy::large_enum_variant)]
enum Ffn {
    /// placeholder until the experts are attached
    Pending,
    Dense {
        gate: QuantWeight,
        up: QuantWeight,
        down: QuantWeight,
    },
    Moe(Box<MoeW>),
}

struct Layer {
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    mix: Mix,
    ffn: Ffn,
    clamp_exp: f32,
    clamp_shared: f32,
}

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------

struct KdaState {
    s: CudaSlice<f32>,
    conv: CudaSlice<f32>,
}

struct SeqState {
    len: usize,
    kda: Vec<KdaState>,
    blocks: Vec<u32>,
}

/// Asynchronous H2D copy from a `PinnedPlane` into a `CudaSlice<T>` (falls back to synchronous
/// `memcpy_htod` when host memory could not be page-locked).
fn h2d_copy_async_slice<T: Copy + cudarc::driver::DeviceRepr>(
    s: &Arc<CudaStream>,
    src: &[T],
    pin: &mut PinnedPlane,
    dst: &mut CudaSlice<T>,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let bytes = std::mem::size_of_val(src);
    if pin.is_pinned() && pin.len() >= bytes {
        let dst_host = pin.slice_mut(0, bytes);
        // SAFETY: `src` is plain `Copy` data and `dst_host` holds `bytes` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst_host.as_mut_ptr(), bytes);
        }
        let _ = s.context().bind_to_thread();
        let (dst_ptr, _g) = dst.device_ptr_mut(s);
        // SAFETY: `dst_host` is page-locked and `dst` holds at least `src.len()` elements.
        let res = unsafe {
            cu::cuMemcpyHtoDAsync_v2(dst_ptr, dst_host.as_ptr() as *const core::ffi::c_void, bytes, s.cu_stream())
        };
        drop(_g);
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("ling: cuMemcpyHtoDAsync_v2({bytes} B) failed: {res:?}");
        }
        Ok(())
    } else {
        s.memcpy_htod(src, &mut dst.slice_mut(0..src.len()))?;
        Ok(())
    }
}

/// Reusable per-stage state for tiered route D2H + zero-alloc multi-wave + Wave 6E CPU cold-expert overlap.
struct RouteOverlap {
    d2h_stream: Arc<CudaStream>,
    route_done_ev: Option<CudaEvent>,
    d2h_done_ev: Option<CudaEvent>,
    ids_pin: PinnedHostD2h,
    wts_pin: PinnedHostD2h,
    wave_ids_pin: [PinnedPlane; 2],
    wave_wts_pin: [PinnedPlane; 2],
    wave_ids_dev: CudaSlice<u32>,
    wave_wts_dev: CudaSlice<f32>,
    wave_seen: Vec<u32>,
    wave_gen: u32,
    wave_counts: Vec<usize>,
    wave_ids_host: Vec<u32>,
    wave_wts_host: Vec<f32>,
    ids_host_tmp: Vec<u32>,
    wts_host_tmp: Vec<f32>,
    /// Wave 6E CPU cold-expert overlap buffers (allocated only when tiered layers exist and CPU fallback is enabled).
    cpu_x_pin: PinnedHostD2h,
    cpu_partial_pin: PinnedPlane,
    cpu_ev: Option<CudaEvent>,
    cpu_d2h_done_ev: Option<CudaEvent>,
    cpu_partial_host: Vec<f32>,
    cpu_fallback_eids: Vec<usize>,
    cpu_row_wt_tmp: Vec<(usize, f32)>,
}

impl RouteOverlap {
    fn new(s: &Arc<CudaStream>, max_pairs: usize, n_experts: usize, cpu_x_bytes: usize) -> Result<Self> {
        let ctx = s.context();
        let d2h_stream = ctx.new_stream()?;
        let ev_flags = Some(cu::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let route_done_ev = ctx.new_event(ev_flags).ok();
        let d2h_done_ev = ctx.new_event(ev_flags).ok();
        let pair_bytes = max_pairs.max(1) * 4;
        let has_cpu_buf = cpu_x_bytes > 0;
        let cpu_ev = has_cpu_buf.then(|| ctx.new_event(ev_flags).ok()).flatten();
        let cpu_d2h_done_ev = has_cpu_buf.then(|| ctx.new_event(ev_flags).ok()).flatten();
        let hidden = if has_cpu_buf { cpu_x_bytes / 4 } else { 0 };
        Ok(Self {
            d2h_stream,
            route_done_ev,
            d2h_done_ev,
            ids_pin: PinnedHostD2h::new(ctx, pair_bytes),
            wts_pin: PinnedHostD2h::new(ctx, pair_bytes),
            wave_ids_pin: [PinnedPlane::zeros(pair_bytes), PinnedPlane::zeros(pair_bytes)],
            wave_wts_pin: [PinnedPlane::zeros(pair_bytes), PinnedPlane::zeros(pair_bytes)],
            wave_ids_dev: s.alloc_zeros::<u32>(max_pairs.max(1))?,
            wave_wts_dev: s.alloc_zeros::<f32>(max_pairs.max(1))?,
            wave_seen: vec![0u32; n_experts],
            wave_gen: 0,
            wave_counts: vec![0usize; n_experts],
            wave_ids_host: Vec::with_capacity(max_pairs),
            wave_wts_host: Vec::with_capacity(max_pairs),
            ids_host_tmp: Vec::with_capacity(max_pairs),
            wts_host_tmp: Vec::with_capacity(max_pairs),
            cpu_x_pin: PinnedHostD2h::new(ctx, cpu_x_bytes),
            cpu_partial_pin: PinnedPlane::zeros(cpu_x_bytes),
            cpu_ev,
            cpu_d2h_done_ev,
            cpu_partial_host: Vec::with_capacity(hidden),
            cpu_fallback_eids: Vec::with_capacity(max_pairs),
            cpu_row_wt_tmp: Vec::with_capacity(max_pairs),
        })
    }

    #[inline]
    fn next_gen(&mut self) -> u32 {
        self.wave_gen = self.wave_gen.wrapping_add(1);
        if self.wave_gen == 0 {
            self.wave_seen.fill(0);
            self.wave_gen = 1;
        }
        self.wave_gen
    }
}

/// Order deduplicated active experts for fetch before queuing tiered H2D DMAs:
/// resident hits are kept first in first-seen order, and cold misses are ordered via
/// [`order_misses_for_fetch`] by *(token count desc, previous-step promotion earner desc,
/// expert blob bytes asc, eid asc)*.
///
/// Reuses caller-supplied `token_counts` (zero extra allocation) and leaves every touched
/// entry reset to `0` on return.
fn order_active_eids_for_fetch(
    active_eids: &[usize],
    prev_step_eids: &[usize],
    expert_blob_bytes: usize,
    is_resident: impl Fn(usize) -> bool,
    token_counts: &mut [usize],
) -> Vec<usize> {
    if active_eids.is_empty() {
        return Vec::new();
    }
    const PREV_FLAG: usize = 1 << (usize::BITS - 1);
    for &eid in prev_step_eids {
        if let Some(slot) = token_counts.get_mut(eid) {
            *slot |= PREV_FLAG;
        }
    }
    let mut unique = Vec::with_capacity(active_eids.len());
    for &eid in active_eids {
        let Some(entry) = token_counts.get_mut(eid) else {
            continue;
        };
        if (*entry & !PREV_FLAG) == 0 {
            unique.push(eid);
        }
        *entry += 1;
    }
    let mut ordered = Vec::with_capacity(unique.len());
    let mut cold_misses = Vec::with_capacity(unique.len());
    for &eid in &unique {
        let entry = token_counts[eid];
        let token_count = entry & !PREV_FLAG;
        let promotes_permanent = (entry & PREV_FLAG) != 0;
        token_counts[eid] = 0;
        if is_resident(eid) {
            ordered.push(eid);
        } else {
            cold_misses.push(MissFetchCandidate {
                eid,
                token_count,
                promotes_permanent,
                blob_bytes: expert_blob_bytes,
            });
        }
    }
    for &eid in prev_step_eids {
        if let Some(slot) = token_counts.get_mut(eid) {
            *slot = 0;
        }
    }
    order_misses_for_fetch(&mut cold_misses);
    ordered.extend(cold_misses.into_iter().map(|c| c.eid));
    ordered
}

/// CPU SwiGLU matching `ling_swiglu_f32` bit-for-bit across all `limit` modes:
/// - `limit > 1e-6`: `min(silu(gate), limit) * clamp(up, -limit, limit)` (post-SiLU clamp)
/// - `limit <= 1e-6`: delegates to [`cpu_swiglu_inplace`] (unclamped or DeepSeek pre-SiLU mode)
#[inline]
fn ling_cpu_swiglu_inplace(gate: &mut [f32], up: &[f32], limit: f32) {
    debug_assert_eq!(gate.len(), up.len());
    if limit > 1e-6 {
        let lo = -limit;
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let a = (*g / (1.0 + (-*g).exp())).min(limit);
            let uv = u.clamp(lo, limit);
            *g = a * uv;
        }
    } else {
        cpu_swiglu_inplace(gate, up, limit);
    }
}

struct Scratch {
    x: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    mix_out: CudaSlice<f32>,
    ffn_out: CudaSlice<f32>,
    // KDA
    kq: CudaSlice<f32>,
    kk: CudaSlice<f32>,
    kv: CudaSlice<f32>,
    kf: CudaSlice<f32>,
    kg: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    scan_out: CudaSlice<f32>,
    kdec: CudaSlice<f32>,
    // MLA
    q: CudaSlice<f32>,
    qa: CudaSlice<f32>,
    kva: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    qv: CudaSlice<f32>,
    ctx: CudaSlice<f32>,
    vbo: CudaSlice<f32>,
    // FFN
    logits_r: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    sh_g: CudaSlice<f32>,
    sh_u: CudaSlice<f32>,
    sh_m: CudaSlice<f32>,
    dn_g: CudaSlice<f32>,
    dn_u: CudaSlice<f32>,
    dn_m: CudaSlice<f32>,
    // activations (ActQ8) for the m == 1 dp4a paths
    a_xn: CudaSlice<u8>,
    a_di: CudaSlice<u8>,
    a_sh: CudaSlice<u8>,
    a_dn: CudaSlice<u8>,
    a_qa: CudaSlice<u8>,
    // per-step metadata
    ids_in: CudaSlice<u32>,
    /// `ActQ8` of the routed experts' mid activations (decode path)
    a_mid: CudaSlice<u8>,
    // grouped MoE prefill
    order: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    ntiles: CudaSlice<u32>,
    pair_out: CudaSlice<f32>,
    /// `TLLM-INT8` grouped-MoE scratch (`tiles` holds `uint4` per tile, `i8_up` holds `rows * top_k * n_ff_exp`)
    i8_tiles: Option<CudaSlice<u32>>,
    i8_up: Option<CudaSlice<f32>>,
    rope: CudaSlice<f32>,
    row_seg: CudaSlice<u32>,
    row_pos: CudaSlice<u32>,
    seg_row0: CudaSlice<u32>,
    seg_len: CudaSlice<u32>,
    tables: CudaSlice<u32>,
    st_s: CudaSlice<u64>,
    st_conv: CudaSlice<u64>,
    sel: CudaSlice<u32>,
    // head
    hsel: CudaSlice<f32>,
    hn: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    arg_out: CudaSlice<u32>,
    samp_out: CudaSlice<f32>,
    samp_inv_t: CudaSlice<f32>,
    samp_seed: CudaSlice<u64>,
    /// Allocated after loading experts only when this stage has tiered MoE layers.
    route_ov: Option<RouteOverlap>,
}

impl Scratch {
    fn new(
        s: &Arc<CudaStream>,
        c: &LingConfig,
        rows: usize,
        max_segs: usize,
        tstride: usize,
        vocab: usize,
    ) -> Result<Self> {
        let f = |n: usize| -> Result<CudaSlice<f32>> { Ok(s.alloc_zeros::<f32>(n.max(1))?) };
        let u = |n: usize| -> Result<CudaSlice<u32>> { Ok(s.alloc_zeros::<u32>(n.max(1))?) };
        let act = |n: usize| -> Result<CudaSlice<u8>> { Ok(s.alloc_zeros::<u8>((n / 32).max(1) * 40)?) };
        let (h, di, nh) = (c.hidden, c.d_inner(), c.n_heads);
        let m = &c.mla;
        let ff = c.n_ff_dense.max(c.n_ff_shared);
        Ok(Self {
            x: f(rows * h)?,
            xn: f(rows * h)?,
            mix_out: f(rows * h)?,
            ffn_out: f(rows * h)?,
            kq: f(rows * di)?,
            kk: f(rows * di)?,
            kv: f(rows * di)?,
            kf: f(rows * di)?,
            kg: f(rows * di)?,
            beta: f(rows * nh)?,
            conv_out: f(rows * 3 * di)?,
            scan_out: f(rows * di)?,
            kdec: f(rows * di)?,
            q: f(rows * nh * m.q_head())?,
            qa: f(rows * c.q_lora.max(1))?,
            kva: f(rows * m.row())?,
            gate: f(rows * nh)?,
            qv: f(rows * nh * m.row())?,
            ctx: f(rows * nh * m.kv_lora)?,
            vbo: f(rows * nh * m.v_dim)?,
            logits_r: f(rows * c.n_experts)?,
            ids: u(rows * c.top_k)?,
            wts: f(rows * c.top_k)?,
            mid: f(rows * c.top_k * c.n_ff_exp)?,
            sh_g: f(rows * c.n_ff_shared)?,
            sh_u: f(rows * c.n_ff_shared)?,
            sh_m: f(rows * c.n_ff_shared)?,
            dn_g: f(rows * ff)?,
            dn_u: f(rows * ff)?,
            dn_m: f(rows * ff)?,
            a_xn: act(rows * h)?,
            a_di: act(rows * (di.max(nh * m.v_dim)))?,
            a_sh: act(rows * c.n_ff_shared)?,
            a_dn: act(rows * c.n_ff_dense)?,
            a_qa: act(rows * c.q_lora.max(32))?,
            ids_in: u(rows)?,
            a_mid: act(rows * c.top_k * c.n_ff_exp)?,
            order: u(rows * c.top_k)?,
            tiles: u(3 * (rows * c.top_k / 64 + c.n_experts + 1))?,
            ntiles: u(1)?,
            pair_out: f(rows * c.top_k * h)?,
            i8_tiles: None,
            i8_up: None,
            rope: f(rows * m.qk_rope)?,
            row_seg: u(rows)?,
            row_pos: u(rows)?,
            seg_row0: u(max_segs)?,
            seg_len: u(max_segs)?,
            tables: u(max_segs * tstride)?,
            st_s: s.alloc_zeros::<u64>((c.n_kda_layers() * max_segs).max(1))?,
            st_conv: s.alloc_zeros::<u64>((c.n_kda_layers() * max_segs).max(1))?,
            sel: u(max_segs)?,
            hsel: f(max_segs * h)?,
            hn: f(max_segs * h)?,
            logits: f(max_segs * vocab)?,
            arg_out: u(max_segs)?,
            samp_out: f(max_segs * SAMPLE_OUT_STRIDE)?,
            samp_inv_t: f(max_segs)?,
            samp_seed: s.alloc_zeros::<u64>(max_segs)?,
            route_ov: None,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------------------------

pub struct LingLoadOpts {
    pub ordinal: usize,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    pub max_rows: usize,
    /// More GPUs (in pipeline order, after `ordinal`): the layers are split across them (llama.cpp `-sm layer`).
    pub peers: Vec<usize>,
}

const BLOCK_SIZE: usize = 64;

struct PeerEvent(sys::CUevent);

// SAFETY: `CUevent` handles may be sent across threads; record/wait bind the owning context, and
// `peer_handoff` is declared before `ctx` on `LingBackend` so `cuEventDestroy_v2` runs while the
// owning context is still alive.
unsafe impl Send for PeerEvent {}
unsafe impl Sync for PeerEvent {}

impl Drop for PeerEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: event was created via `cuEventCreate` and destroyed before its owning context.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for event cleanup
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.0);
            }
        }
    }
}

/// Optional peer-to-peer D2D pipeline handoff (`cuMemcpyPeerAsync` + `CUevent`) from one
/// `LingBackend` stage's `sc.x` directly into `next.sc.x`.
struct PeerHandoff {
    ev: PeerEvent,
    dst_ctx: sys::CUcontext,
    dst_ptr: sys::CUdeviceptr,
    max_elems: usize,
    enabled: std::cell::Cell<bool>,
}

// SAFETY: `dst_ctx` and `dst_ptr` refer to `next.sc.x`, allocated once for the lifetime of `next`.
unsafe impl Send for PeerHandoff {}

/// Best-effort P2P initialization between adjacent pipeline stages `src` and `dst`.
/// Returns `None` if disabled via `TLLM_LING_NO_P2P`, on the same physical GPU, when peer access
/// is unavailable, or if event creation fails (caller falls back to host-staged D2H/H2D).
fn init_peer_handoff(src: &LingBackend, dst: &LingBackend) -> Option<PeerHandoff> {
    if std::env::var_os("TLLM_LING_NO_P2P").is_some() {
        return None;
    }
    let (di, dj) = (src.ctx.cu_device(), dst.ctx.cu_device());
    if di == dj {
        return None;
    }
    let mut can_access = 0i32;
    // SAFETY: `di` and `dj` are valid CUDA device ordinals owned by `src.ctx` and `dst.ctx`.
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for P2P query
    let q = unsafe { sys::cuDeviceCanAccessPeer(&mut can_access, di, dj) };
    if q != sys::CUresult::CUDA_SUCCESS || can_access == 0 {
        return None;
    }
    src.ctx.bind_to_thread().ok()?;
    // SAFETY: `dst.ctx` is live and `src.ctx` is bound on the current thread.
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for P2P enable
    let en = unsafe { sys::cuCtxEnablePeerAccess(dst.ctx.cu_ctx(), 0) };
    if en != sys::CUresult::CUDA_SUCCESS && en != sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
        tracing::warn!(?en, src_dev = di, dst_dev = dj, "Ling: cuCtxEnablePeerAccess failed; using host PP staging");
        return None;
    }
    let mut ev: sys::CUevent = std::ptr::null_mut();
    // SAFETY: `src.ctx` is bound; creates a non-timing event wrapped immediately in `PeerEvent`.
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for event creation
    let cr = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32) };
    if cr != sys::CUresult::CUDA_SUCCESS || ev.is_null() {
        tracing::warn!(?cr, src_dev = di, dst_dev = dj, "Ling: cuEventCreate failed; using host PP staging");
        return None;
    }
    let ev = PeerEvent(ev);
    let sc_dst = dst.sc.borrow();
    let sc_dst_ref = sc_dst.as_ref()?;
    let dst_ptr = sc_dst_ref.x.device_ptr(&dst.s).0;
    let max_elems = sc_dst_ref.x.len();
    Some(PeerHandoff { ev, dst_ctx: dst.ctx.cu_ctx(), dst_ptr, max_elems, enabled: std::cell::Cell::new(true) })
}

pub struct LingBackend {
    cfg: LingConfig,
    /// Optional P2P D2D hidden-state handoff into `next.sc.x` (`cuMemcpyPeerAsync` + `CUevent`).
    /// Declared before `ctx` and `next` so `ev` is destroyed before its owning `CudaContext`.
    peer_handoff: Option<PeerHandoff>,
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    s: Arc<CudaStream>,
    k: Kernels,
    lk: LingKernels,
    canon: Option<crate::w4_marlin::CanonicalLinear>,
    fp8: Option<crate::w4_marlin::Fp8Kernels>,
    /// Canonical packed `TLLM-FP8` dense weights keyed by each repacked `QuantWeight`'s live stub device pointer.
    fp8_weights: HashMap<u64, CudaSlice<u8>>,
    /// Per-step activation scratch `(act_fp8 [max_rows * max_fp8_in], act_scale [max_rows])` for `Fp8Kernels`.
    fp8_scratch: std::cell::RefCell<Option<(CudaSlice<u8>, CudaSlice<f32>)>>,
    i8moe: Option<crate::w4_marlin::I8MoeKernels>,
    iq2xxs: Option<crate::w4_marlin::Iq2XxsNativeKernels>,
    layers: Vec<Layer>,
    token_embd: Option<QuantWeight>,
    out_norm: CudaSlice<f32>,
    lm_head: Option<QuantWeight>,
    /// `first` owns the embedding, `last` the head.
    first: bool,
    last: bool,
    /// KDA / MLA layers of this stage
    n_kda: usize,
    /// The next pipeline stage (another GPU)
    next: Option<Box<LingBackend>>,
    pools: std::cell::RefCell<Vec<MlaPool>>,
    alloc: BlockAllocator,
    seqs: HashMap<SeqId, SeqState>,
    free_states: Vec<Vec<KdaState>>,
    sc: std::cell::RefCell<Option<Scratch>>,
    max_context: usize,
    max_rows: usize,
    max_segs: usize,
    tstride: usize,
    graphs: std::cell::RefCell<HashMap<usize, SendGraph>>,
    capturing: std::cell::Cell<bool>,
    graphs_broken: std::cell::Cell<bool>,
    /// Precomputed mask: `tiered_layers[il]` is true iff `layers[il]` uses `MoeExperts::Tiered`.
    tiered_layers: Vec<bool>,
    /// Per-layer deduplicated active experts from the previous step for async H2D prefetch.
    last_active_eids: std::cell::RefCell<Vec<Vec<usize>>>,
    /// Wave 6A/6E hybrid CPU+GPU miss-share controller for tiered MoE layers.
    #[allow(dead_code)]
    hybrid: std::cell::RefCell<HybridShareController>,
    /// Closed-loop `cuEventQuery` CPU/PCIe miss split tuner (`TLLM_MOE_HYBRID != "0"`).
    bus_tuner: std::cell::RefCell<BusShareTuner>,
    /// Shared per-GPU 2-bank × `top_k.min(16)` non-evicting VRAM scratch arena.
    scratch_arena: std::cell::RefCell<TieredScratchArena>,
    /// `(resident MoE layers, tiered MoE layers)` backed by [`UnifiedMoeLayer`].
    pub expert_split: (usize, usize),
    prof: bool,
    /// `TLLM_LING_SKIP=kda,mla,moe,shared` (timing experiments only: the output is garbage)
    skip: std::cell::RefCell<String>,
    grouped_min: usize,
    dense_min: usize,
    gemm_dbg: u32,
    /// bf16 dequantisation scratch (weight, activation) of the dense prefill GEMM, grown on demand
    dense_scratch: std::cell::RefCell<DenseScratch>,
    prof_acc: std::cell::RefCell<(Option<std::time::Instant>, std::collections::BTreeMap<&'static str, f64>)>,
}

/// Visit every dense projection weight routed through [`LingBackend::mm`] (excludes `token_embd` and `router`).
fn for_each_dense_mut(
    layers: &mut [Layer],
    lm_head: Option<&mut QuantWeight>,
    mut f: impl FnMut(&mut QuantWeight) -> Result<()>,
) -> Result<()> {
    if let Some(w) = lm_head {
        f(w)?;
    }
    for l in layers {
        match &mut l.mix {
            Mix::Kda(w) => {
                for qw in [&mut w.q, &mut w.k, &mut w.v, &mut w.f_a, &mut w.g_a, &mut w.beta, &mut w.out] {
                    f(qw)?;
                }
            }
            Mix::Mla(w) => {
                for qw in [&mut w.kv_a, &mut w.gate, &mut w.out] {
                    f(qw)?;
                }
                match &mut w.q {
                    QProj::Plain(q) => f(q)?,
                    QProj::Lora { a, b, .. } => {
                        f(a)?;
                        f(b)?;
                    }
                }
            }
        }
        match &mut l.ffn {
            Ffn::Dense { gate, up, down } => {
                for qw in [gate, up, down] {
                    f(qw)?;
                }
            }
            Ffn::Moe(m) => {
                for qw in [&mut m.sh_gate, &mut m.sh_up, &mut m.sh_down] {
                    f(qw)?;
                }
            }
            Ffn::Pending => {}
        }
    }
    Ok(())
}

/// bf16 (weight, activation) scratch of the dense prefill GEMM
type DenseScratch = (Option<CudaSlice<u16>>, Option<CudaSlice<u16>>);

struct SendGraph(CudaGraph);
// SAFETY: a graph exec is only launched from the one thread that owns the backend at a time.
unsafe impl Send for SendGraph {}

/// What a step should hand back for one segment.
#[derive(Clone)]
enum Want {
    /// prefill chunk: nothing (no head, no logits)
    None,
    Logits,
    Greedy,
    Sample(DeviceSampling),
}

enum Out {
    Logits(Vec<f32>),
    Greedy(u32),
    Cand(Box<SampleCandidates>),
}

struct Seg<'a> {
    seq: SeqId,
    tokens: &'a [u32],
    start_pos: usize,
    want: Want,
}

impl LingBackend {
    pub fn load(path: impl AsRef<std::path::Path>, cfg: LingConfig, opts: LingLoadOpts) -> Result<Self> {
        crate::ptx::prefer_native_mmvq();
        let g = Gguf::open(path.as_ref())?;
        if opts.peers.is_empty() {
            let n = cfg.n_layers;
            return Self::load_stage(&g, cfg, &opts, opts.ordinal, 0, n, None);
        }
        let ords: Vec<usize> = std::iter::once(opts.ordinal).chain(opts.peers.iter().copied()).collect();
        let bounds = split_layers(&g, &cfg, &ords)?;
        tracing::info!("Ling: layer split across GPUs {ords:?}: {bounds:?}");
        let g_ref = &g;
        let opts_ref = &opts;
        let stage_results: Vec<Result<LingBackend>> = std::thread::scope(|sc| {
            let handles: Vec<_> = bounds
                .iter()
                .enumerate()
                .map(|(i, &(lo, hi))| {
                    let ord = ords[i];
                    let stage_cfg = cfg.clone();
                    sc.spawn(move || Self::load_stage(g_ref, stage_cfg, opts_ref, ord, lo, hi, None))
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(i, h)| match h.join() {
                    Ok(res) => res,
                    Err(_) => bail!("Ling: stage {i} (GPU {}) load thread panicked", ords[i]),
                })
                .collect()
        });
        let mut stages = stage_results.into_iter().collect::<Result<Vec<_>>>()?;
        // chain back to front so each stage owns its successor
        let mut next: Option<Box<LingBackend>> = None;
        while let Some(mut st) = stages.pop() {
            if let Some(ref nx) = next {
                if let Some(ph) = init_peer_handoff(&st, nx) {
                    st.peer_handoff = Some(ph);
                    tracing::info!("Ling: enabled P2P PP handoff (cuMemcpyPeerAsync + CUevent)");
                }
            }
            st.next = next;
            next = Some(Box::new(st));
        }
        let first = *next.expect("at least one stage");
        // restore stage 0's context on the caller thread (matching the former back-to-front sequential load)
        first.ctx.bind_to_thread().with_context(|| format!("bind CUDA context for GPU {}", ords[0]))?;
        Ok(first)
    }

    fn load_stage(
        g: &Gguf,
        cfg: LingConfig,
        opts: &LingLoadOpts,
        ordinal: usize,
        lo: usize,
        hi: usize,
        next: Option<Box<LingBackend>>,
    ) -> Result<Self> {
        let (first, last) = (lo == 0, hi == cfg.n_layers);
        let ctx = CudaContext::new(ordinal).context("create CUDA context")?;
        ctx.bind_to_thread().with_context(|| format!("bind CUDA context for GPU {ordinal}"))?;
        // SAFETY: single stream per backend (event tracking only adds overhead and breaks graph capture).
        unsafe { ctx.disable_event_tracking() };
        let s = match ctx.new_stream() {
            Ok(ns) => ns,
            Err(_) => ctx.default_stream(),
        };
        let mut k = Kernels::load(&ctx)?;
        k.set_stream(s.clone());
        let lk = LingKernels::load(&s, opts.cc)?;
        let canon = crate::w4_marlin::CanonicalLinear::load(&ctx).unwrap_or_else(|e| {
            tracing::warn!("Ling: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
            None
        });
        let i8moe = if crate::w4_marlin::W4MarlinKernels::i8tc_enabled() && cfg.n_experts <= 512 {
            crate::w4_marlin::I8MoeKernels::load(&ctx).unwrap_or_else(|e| {
                tracing::warn!("Ling: I8MoeKernels PTX failed to load ({e}); using legacy MoE kernels");
                None
            })
        } else {
            None
        };
        let has_iq2_exps = (cfg.n_dense.max(lo)..hi).any(|il| {
            let p = format!("blk.{il}");
            let (Ok(gt), Ok(ut), Ok(dt)) = (
                g.tensor(&format!("{p}.ffn_gate_exps.weight")),
                g.tensor(&format!("{p}.ffn_up_exps.weight")),
                g.tensor(&format!("{p}.ffn_down_exps.weight")),
            ) else {
                return false;
            };
            crate::w4_marlin::is_native_iq2xxs_moe(gt.ty, ut.ty, dt.ty, cfg.hidden, cfg.n_ff_exp, cfg.n_experts)
        });
        let iq2xxs = if has_iq2_exps && i8moe.is_some() && crate::w4_marlin::native_iq2xxs_enabled() {
            crate::w4_marlin::Iq2XxsNativeKernels::load(&ctx).unwrap_or_else(|e| {
                tracing::warn!("Ling: Iq2XxsNativeKernels PTX failed to load ({e}); using Iq2XxsQ4");
                None
            })
        } else {
            None
        };
        let c = &cfg;
        let t0 = std::time::Instant::now();

        // ---- non-expert weights -------------------------------------------------------------
        let mut layers = Vec::with_capacity(hi - lo);
        for il in lo..hi {
            let p = format!("blk.{il}");
            let mix = if c.recurrent[il] {
                let cat = |n: &str| host_f32(g, &format!("{p}.ssm_conv1d_{n}.weight"));
                let mut conv = cat("q")?;
                conv.extend(cat("k")?);
                conv.extend(cat("v")?);
                ensure!(conv.len() == 3 * c.d_inner() * c.d_conv, "layer {il}: bad conv tensor shapes");
                Mix::Kda(KdaW {
                    q: load_w(g, &s, &format!("{p}.attn_q.weight"))?,
                    k: load_w(g, &s, &format!("{p}.attn_k.weight"))?,
                    v: load_w(g, &s, &format!("{p}.attn_v.weight"))?,
                    f_a: load_w(g, &s, &format!("{p}.ssm_f_a.weight"))?,
                    g_a: load_w(g, &s, &format!("{p}.ssm_g_a.weight"))?,
                    beta: load_w(g, &s, &format!("{p}.ssm_beta.weight"))?,
                    out: load_w(g, &s, &format!("{p}.attn_output.weight"))?,
                    conv: s.clone_htod(&conv)?,
                    a: load_vec(g, &s, &format!("{p}.ssm_a"))?,
                    dt_b: load_vec(g, &s, &format!("{p}.ssm_dt.bias"))?,
                    o_norm: load_vec(g, &s, &format!("{p}.ssm_norm.weight"))?,
                })
            } else {
                let m = &c.mla;
                let kv_norm = load_vec(g, &s, &format!("{p}.attn_kv_a_norm.weight"))?;
                let proj = if m.bf16_supported() {
                    let kb = host_bf16(g, &format!("{p}.attn_k_b.weight"))?;
                    let vb = host_bf16(g, &format!("{p}.attn_v_b.weight"))?;
                    ensure!(kb.len() == m.n_heads * m.kv_lora * m.qk_nope, "layer {il}: bad attn_k_b shape");
                    ensure!(vb.len() == m.n_heads * m.kv_lora * m.v_dim, "layer {il}: bad attn_v_b shape");
                    MlaWeights::Bf16(MlaProjBf16 { k_b: s.clone_htod(&kb)?, v_b: s.clone_htod(&vb)?, kv_norm })
                } else {
                    let kb = host_f32(g, &format!("{p}.attn_k_b.weight"))?;
                    let vb = host_f32(g, &format!("{p}.attn_v_b.weight"))?;
                    ensure!(kb.len() == m.n_heads * m.kv_lora * m.qk_nope, "layer {il}: bad attn_k_b shape");
                    ensure!(vb.len() == m.n_heads * m.kv_lora * m.v_dim, "layer {il}: bad attn_v_b shape");
                    MlaWeights::F32(MlaProj { k_b: s.clone_htod(&kb)?, v_b: s.clone_htod(&vb)?, kv_norm })
                };
                Mix::Mla(MlaW {
                    q: if c.q_lora > 0 {
                        QProj::Lora {
                            a: load_w(g, &s, &format!("{p}.attn_q_a.weight"))?,
                            norm: load_vec(g, &s, &format!("{p}.attn_q_a_norm.weight"))?,
                            b: load_w(g, &s, &format!("{p}.attn_q_b.weight"))?,
                        }
                    } else {
                        QProj::Plain(load_w(g, &s, &format!("{p}.attn_q.weight"))?)
                    },
                    kv_a: load_w(g, &s, &format!("{p}.attn_kv_a_mqa.weight"))?,
                    gate: load_w(g, &s, &format!("{p}.attn_gate.weight"))?,
                    out: load_w(g, &s, &format!("{p}.attn_output.weight"))?,
                    proj,
                })
            };
            let ffn = if il < c.n_dense {
                Ffn::Dense {
                    gate: load_w(g, &s, &format!("{p}.ffn_gate.weight"))?,
                    up: load_w(g, &s, &format!("{p}.ffn_up.weight"))?,
                    down: load_w(g, &s, &format!("{p}.ffn_down.weight"))?,
                }
            } else {
                // experts are attached below once the VRAM budget is known
                Ffn::Pending
            };
            layers.push(Layer {
                attn_norm: load_vec(g, &s, &format!("{p}.attn_norm.weight"))?,
                ffn_norm: load_vec(g, &s, &format!("{p}.ffn_norm.weight"))?,
                mix,
                ffn,
                clamp_exp: c.clamp_exp[il],
                clamp_shared: c.clamp_shared[il],
            });
        }
        let token_embd = if first { Some(load_w(g, &s, "token_embd.weight")?) } else { None };
        let out_norm = load_vec(g, &s, "output_norm.weight")?;
        let mut lm_head = if !last {
            None
        } else if g.has_tensor("output.weight") {
            Some(load_w(g, &s, "output.weight")?)
        } else {
            Some(load_w(g, &s, "token_embd.weight")?)
        };
        let n_kda = (lo..hi).filter(|&i| c.recurrent[i]).count();
        let n_mla = hi - lo - n_kda;
        if first && c.idx_top_k > 0 {
            tracing::info!(
                idx_heads = c.idx_heads,
                idx_dim = c.idx_dim,
                idx_top_k = c.idx_top_k,
                idx_kpool = c.idx_kpool,
                idx_kpool_select_tail = c.idx_kpool_select_tail,
                "Ling: running dense absorbed MLA (sparse indexer / compressor tensors are not loaded)"
            );
        }
        tracing::info!("Ling: dense weights loaded in {:.1}s", t0.elapsed().as_secs_f32());

        // ---- scratch, latent KV pool ---------------------------------------------------------
        // On <= 28 GiB GPUs (e.g. 24 GiB A5000/4090), cap prefill chunk rows at 128 to trim
        // `Scratch` from several GiB down to < 1 GiB/GPU so Ling-3.2-air TP2 keeps far more
        // MoE layers resident and reserves full B=32 KDA state without OOMing.
        let total_vram = ctx.mem_get_info().map(|(_, t)| t as u64).unwrap_or(u64::MAX);
        let max_rows =
            if total_vram <= (28u64 << 30) { opts.max_rows.clamp(1, 128) } else { opts.max_rows.clamp(1, 2048) };
        let max_segs: usize =
            std::env::var("TLLM_LING_MAX_SEGS").ok().and_then(|v| v.parse().ok()).unwrap_or(64).min(max_rows);
        let tstride = opts.max_context.div_ceil(BLOCK_SIZE).max(1);
        let mut sc = Scratch::new(&s, c, max_rows, max_segs, tstride, c.vocab)?;
        let row = c.mla.row();
        let per_block = c.n_mla_layers().max(1) * MlaPool::bytes_per_block(BLOCK_SIZE, row);
        let want_blocks = tstride * 2 + max_segs;
        let budget_blocks = if opts.kv_bytes_budget > 0 {
            (opts.kv_bytes_budget as usize / per_block).max(tstride)
        } else {
            want_blocks
        };
        let n_blocks = want_blocks.min(budget_blocks);
        let mut pools = Vec::new();
        for _ in 0..n_mla {
            pools.push(MlaPool::new(&s, n_blocks, BLOCK_SIZE, row)?);
        }
        tracing::info!("Ling: latent KV pool {n_blocks} blocks x {BLOCK_SIZE} tokens x {} layers", pools.len());

        // ---- experts: resident in VRAM when they fit, else tiered via UnifiedMoeLayer --------
        let free = ctx.mem_get_info()?.0 as u64;
        let kda_layers_stage = layers.iter().filter(|l| matches!(l.mix, Mix::Kda(_))).count();
        let kda_seq_bytes = (kda_layers_stage as u64).saturating_mul(
            (c.n_heads * c.kda_dim * c.kda_dim + 3 * c.d_conv.saturating_sub(1) * c.d_inner()) as u64 * 4,
        );
        // Reserve enough KDA recurrent state for concurrent server batches (`B=32`) so `Tiered`
        // fallback never leaves < 1.1 GiB free and OOMs mid-batch.
        let kda_state_reserve = kda_seq_bytes.saturating_mul(32);
        let reserve = (std::env::var("TLLM_LING_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(3000)
            << 20)
            .max(kda_state_reserve.saturating_add(512u64 << 20));
        let mut budget = match std::env::var("TLLM_LING_EXPERT_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
            Some(mb) => mb << 20,
            None => free.saturating_sub(reserve),
        };
        let tiered_reserve =
            std::env::var("TLLM_LING_TIERED_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512) << 20;
        let tiered_slots_override = std::env::var("TLLM_LING_TIERED_SLOTS").ok().and_then(|v| v.parse::<usize>().ok());
        let tiles_u32 = (c.n_experts + (max_rows * c.top_k).div_ceil(16) + 1) * 4;
        let up_f32 = max_rows * c.top_k * c.n_ff_exp;
        let i8_scratch_bytes = (tiles_u32 * 4 + up_f32 * 4) as u64;
        let mut dense_max_w = c.hidden;
        let mut dense_max_in = c.hidden;
        let mut see_dims = |n_in: usize, n_out: usize| {
            dense_max_w = dense_max_w.max(n_in * n_out);
            dense_max_in = dense_max_in.max(n_in);
        };
        for l in &layers {
            match &l.mix {
                Mix::Kda(w) => {
                    [&w.q, &w.k, &w.v, &w.f_a, &w.g_a, &w.out].into_iter().for_each(|q| see_dims(q.n_in, q.n_out));
                }
                Mix::Mla(w) => {
                    [&w.kv_a, &w.gate, &w.out].into_iter().for_each(|q| see_dims(q.n_in, q.n_out));
                    match &w.q {
                        QProj::Plain(q) => see_dims(q.n_in, q.n_out),
                        QProj::Lora { a, b, .. } => {
                            see_dims(a.n_in, a.n_out);
                            see_dims(b.n_in, b.n_out);
                        }
                    }
                }
            }
            if let Ffn::Dense { gate, up, down } = &l.ffn {
                [gate, up, down].into_iter().for_each(|q| see_dims(q.n_in, q.n_out));
            }
        }
        see_dims(c.hidden, c.n_ff_shared);
        see_dims(c.n_ff_shared, c.hidden);
        let dense_scratch_bytes = ((dense_max_w + max_rows * dense_max_in) * std::mem::size_of::<u16>()) as u64;

        let moe_lo = c.n_dense.max(lo);
        let n_moe_stage = hi.saturating_sub(moe_lo);
        let mut layer_i8_need = vec![0u64; n_moe_stage];
        let mut layer_i8_slot_bytes = vec![0u64; n_moe_stage];
        let mut layer_native_iq2_need = vec![0u64; n_moe_stage];
        let mut peak_per_raw = 0usize;
        let mut first_skip: Option<(usize, GgmlType, GgmlType, GgmlType)> = None;
        for il in moe_lo..hi {
            let p = format!("blk.{il}");
            let g_t = g.tensor(&format!("{p}.ffn_gate_exps.weight"))?;
            let u_t = g.tensor(&format!("{p}.ffn_up_exps.weight"))?;
            let d_t = g.tensor(&format!("{p}.ffn_down_exps.weight"))?;
            peak_per_raw = peak_per_raw
                .max(g_t.ty.bytes_for((c.hidden * c.n_ff_exp) as u64))
                .max(u_t.ty.bytes_for((c.hidden * c.n_ff_exp) as u64))
                .max(d_t.ty.bytes_for((c.n_ff_exp * c.hidden) as u64));
            let idx = il - moe_lo;
            if iq2xxs.is_some()
                && i8moe.is_some()
                && crate::w4_marlin::is_native_iq2xxs_moe(g_t.ty, u_t.ty, d_t.ty, c.hidden, c.n_ff_exp, c.n_experts)
            {
                let bg = expert_bytes(g, &format!("{p}.ffn_gate_exps.weight"))?;
                let bu = expert_bytes(g, &format!("{p}.ffn_up_exps.weight"))?;
                let bd = expert_bytes(g, &format!("{p}.ffn_down_exps.weight"))?;
                layer_native_iq2_need[idx] =
                    (bg + bu + bd + 3 * c.n_experts * std::mem::size_of::<u64>() + 3 * crate::quant::WEIGHT_PAD_BYTES)
                        as u64;
            }
            let can_i8 = canon.is_some()
                && i8moe.is_some()
                && c.n_experts <= 512
                && supports_i8_moe(g_t.ty, c.hidden)
                && supports_i8_moe(u_t.ty, c.hidden)
                && supports_i8_moe(d_t.ty, c.n_ff_exp);
            if can_i8 {
                let bg = i8_expert_bytes(g_t.ty, c.hidden, c.n_ff_exp, c.n_experts);
                let bu = i8_expert_bytes(u_t.ty, c.hidden, c.n_ff_exp, c.n_experts);
                let bd = i8_expert_bytes(d_t.ty, c.n_ff_exp, c.hidden, c.n_experts);
                layer_i8_need[idx] = (bg + bu + bd + 3 * 3 * c.n_experts * std::mem::size_of::<u64>()) as u64;
                layer_i8_slot_bytes[idx] = (crate::w4_marlin::W4MarlinKernels::i8tc_bytes(g_t.ty, c.hidden, c.n_ff_exp)
                    + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(u_t.ty, c.hidden, c.n_ff_exp)
                    + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(d_t.ty, c.n_ff_exp, c.hidden))
                    as u64;
            } else if first_skip.is_none() {
                first_skip = Some((il, g_t.ty, u_t.ty, d_t.ty));
            }
        }
        if canon.is_some() && i8moe.is_some() && c.n_experts > 512 {
            tracing::warn!(
                n_experts = c.n_experts,
                "Ling: skipping TLLM-INT8 MoE (tllm_i8_moe_sort requires n_experts <= 512)"
            );
        } else if let (Some(_), Some(_), Some((il, gt, ut, dt))) = (&canon, &i8moe, first_skip) {
            tracing::info!(
                layer = il,
                gate = ?gt,
                up = ?ut,
                down = ?dt,
                "Ling: falling back to raw MoE kernels for unsupported expert quant types"
            );
        }
        let total_eff_need: u64 = (0..n_moe_stage)
            .map(|i| if layer_native_iq2_need[i] > 0 { layer_native_iq2_need[i] } else { layer_i8_need[i] })
            .sum();
        let fits_all = total_eff_need <= budget;
        let min_tiered_slots = c.top_k.clamp(1, c.n_experts) as u64;
        // Default ON when not 100% resident: equal per-layer slots cache Zipfian hot experts
        // in every MoE layer (Ling-3.3-Flash IQ1_M 4xA5000: n_slots=149..157,
        // B=1 6.0 -> 15.2 tok/s +153%, B=5 7.3 -> 25.4 tok/s +248%).
        let even_slots = std::env::var("TLLM_LING_EVEN_SLOTS").map_or(true, |v| v != "0");
        if even_slots && !fits_all {
            budget = 0;
        }
        let need_any_repack =
            (0..n_moe_stage).any(|i| layer_i8_need[i] > 0 && (layer_native_iq2_need[i] == 0 || !fits_all));
        let mut repack_tmp = if canon.is_some() && i8moe.is_some() && peak_per_raw > 0 && need_any_repack {
            Some(s.alloc_zeros::<u8>(peak_per_raw + 64)?)
        } else {
            None
        };

        let mut n_res_unified = 0usize;
        let mut n_res_raw = 0usize;
        let mut n_res_native_iq2 = 0usize;
        let mut n_tiered = 0usize;
        let mut tiered_logged = false;
        let mut native_logged = false;
        let w4k_arc = canon.as_ref().map(|c| Arc::new(c.k.clone()));
        for il in moe_lo..hi {
            let p = format!("blk.{il}");
            let g_name = format!("{p}.ffn_gate_exps.weight");
            let u_name = format!("{p}.ffn_up_exps.weight");
            let d_name = format!("{p}.ffn_down_exps.weight");
            let idx = il - moe_lo;
            let need_iq2 = layer_native_iq2_need[idx];
            let need_i8 = layer_i8_need[idx];
            let router = load_w(g, &s, &format!("{p}.ffn_gate_inp.weight"))?;
            let bias = load_vec(g, &s, &format!("{p}.exp_probs_b.bias"))?;
            let sh_gate = load_w(g, &s, &format!("{p}.ffn_gate_shexp.weight"))?;
            let sh_up = load_w(g, &s, &format!("{p}.ffn_up_shexp.weight"))?;
            let sh_down = load_w(g, &s, &format!("{p}.ffn_down_shexp.weight"))?;
            // When not all layers fit resident, keep enough budget for `top_k` slots per remaining
            // tiered layer when feasible so Resident -> Tiered transitions don't starve slots.
            let rem_min_tiered = if !fits_all {
                layer_i8_slot_bytes[idx + 1..].iter().sum::<u64>().saturating_mul(min_tiered_slots)
            } else {
                0
            };
            let experts = if need_iq2 > 0 && need_iq2 <= budget && budget.saturating_sub(need_iq2) >= rem_min_tiered {
                budget -= need_iq2;
                n_res_raw += 1;
                n_res_native_iq2 += 1;
                MoeExperts::ResidentRaw {
                    gate: load_experts(g, &s, &g_name)?,
                    up: load_experts(g, &s, &u_name)?,
                    down: load_experts(g, &s, &d_name)?,
                }
            } else if need_i8 > 0 {
                let can = canon.as_ref().context("missing CanonicalLinear for TLLM-INT8 MoE")?;
                let tmp = repack_tmp.as_mut().context("missing repack temp buffer for TLLM-INT8 MoE")?;
                if need_i8 <= budget && budget.saturating_sub(need_i8) >= rem_min_tiered {
                    budget -= need_i8;
                    let (u_gate, gate_ty) = load_resident_i8_matrix(g, &s, &can.k, &g_name, tmp)?;
                    let (u_up, up_ty) = load_resident_i8_matrix(g, &s, &can.k, &u_name, tmp)?;
                    let (u_down, down_ty) = load_resident_i8_matrix(g, &s, &can.k, &d_name, tmp)?;
                    let tracker = SlotTracker::new(c.n_experts, 0, TieredSlotPolicy::default());
                    let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                    n_res_unified += 1;
                    MoeExperts::ResidentUnified { layer: Box::new(um), gate_ty, up_ty, down_ty }
                } else {
                    // Once a layer enters Tiered, reserve all remaining VRAM for the tiered slot
                    // pool so smaller tail layers don't steal from the pool budget.
                    budget = 0;
                    let rem_tiered = layer_i8_need[idx..].iter().filter(|&&b| b > 0).count();
                    let rem_slot_sum: u64 = layer_i8_slot_bytes[idx..].iter().sum();
                    let max_rem_slot = layer_i8_slot_bytes[idx..].iter().copied().max().unwrap_or(0);
                    let mut rem_shared_router_bytes = 0u64;
                    for j in (il + 1)..hi {
                        let pj = format!("blk.{j}");
                        for suffix in [
                            "ffn_gate_inp.weight",
                            "exp_probs_b.bias",
                            "ffn_gate_shexp.weight",
                            "ffn_up_shexp.weight",
                            "ffn_down_shexp.weight",
                        ] {
                            if let Ok(t) = g.tensor(&format!("{pj}.{suffix}")) {
                                rem_shared_router_bytes = rem_shared_router_bytes.saturating_add(t.n_bytes() as u64);
                            }
                        }
                    }
                    let slot_bytes = layer_i8_slot_bytes[idx];
                    let ptr_table_bytes = (3 * c.n_experts * std::mem::size_of::<u64>() * rem_tiered.max(1)) as u64;
                    let scratch_arena_reserve = (2 * c.top_k.min(16)) as u64 * max_rem_slot.max(slot_bytes);
                    // `tmp` is already allocated in `repack_tmp`; reserve only one expert's `I8tcWeight`.
                    let align_slack = (rem_tiered.max(1) as u64).saturating_mul(8u64 << 20);
                    let headroom = tiered_reserve
                        .saturating_add(kda_state_reserve)
                        .saturating_add(dense_scratch_bytes)
                        .saturating_add(i8_scratch_bytes)
                        .saturating_add(rem_shared_router_bytes)
                        .saturating_add(ptr_table_bytes)
                        .saturating_add(scratch_arena_reserve)
                        .saturating_add(align_slack)
                        .saturating_add(slot_bytes);
                    let cur_free = ctx.mem_get_info()?.0 as u64;
                    ensure!(
                        cur_free > headroom.saturating_add(slot_bytes),
                        "Ling: layer {il} tiered experts need at least {:.1} MiB for 1 VRAM slot + {:.1} MiB headroom, \
                         but only {:.1} MiB VRAM is free",
                        slot_bytes as f64 / (1u64 << 20) as f64,
                        headroom as f64 / (1u64 << 20) as f64,
                        cur_free as f64 / (1u64 << 20) as f64
                    );
                    let pool_budget = cur_free.saturating_sub(headroom);
                    let n_slots = match tiered_slots_override {
                        Some(ov) => ov.clamp(1, c.n_experts),
                        None => ((pool_budget / rem_slot_sum.max(slot_bytes).max(1)) as usize).clamp(1, c.n_experts),
                    };
                    if n_slots >= c.n_experts && tiered_slots_override.is_none() {
                        let (u_gate, gate_ty) = load_resident_i8_matrix(g, &s, &can.k, &g_name, tmp)?;
                        let (u_up, up_ty) = load_resident_i8_matrix(g, &s, &can.k, &u_name, tmp)?;
                        let (u_down, down_ty) = load_resident_i8_matrix(g, &s, &can.k, &d_name, tmp)?;
                        let tracker = SlotTracker::new(c.n_experts, 0, TieredSlotPolicy::default());
                        let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                        n_res_unified += 1;
                        MoeExperts::ResidentUnified { layer: Box::new(um), gate_ty, up_ty, down_ty }
                    } else {
                        if !tiered_logged {
                            tiered_logged = true;
                            tracing::info!(
                                first_layer = il,
                                rem_tiered,
                                n_slots,
                                top_k = c.top_k,
                                slot_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                                free_mib = format_args!("{:.1}", cur_free as f64 / (1u64 << 20) as f64),
                                headroom_mib = format_args!("{:.1}", headroom as f64 / (1u64 << 20) as f64),
                                "Ling: falling back to UnifiedMoeLayer::Tiered (pinned host RAM + bounded VRAM slots)"
                            );
                            if n_slots < c.top_k {
                                tracing::warn!(
                                    n_slots,
                                    top_k = c.top_k,
                                    "Ling: tiered VRAM slots < top_k; single-token decode will split into multiple waves"
                                );
                            }
                        }
                        let w4k_shared = w4k_arc.as_ref().context("missing W4MarlinKernels for tiered MoE")?;
                        let (u_gate, gate_ty) = load_tiered_i8_matrix(g, &ctx, &s, w4k_shared, &g_name, n_slots, tmp)?;
                        let (u_up, up_ty) = load_tiered_i8_matrix(g, &ctx, &s, w4k_shared, &u_name, n_slots, tmp)?;
                        let (u_down, down_ty) = load_tiered_i8_matrix(g, &ctx, &s, w4k_shared, &d_name, n_slots, tmp)?;
                        let transfer_bytes =
                            u_gate.host_transfer_bytes() + u_up.host_transfer_bytes() + u_down.host_transfer_bytes();
                        if !native_logged && transfer_bytes < slot_bytes as usize {
                            native_logged = true;
                            tracing::info!(
                                first_layer = il,
                                native_mib = format_args!("{:.2}", transfer_bytes as f64 / (1u64 << 20) as f64),
                                i8tc_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                                ratio = format_args!("{:.2}x", slot_bytes as f64 / transfer_bytes.max(1) as f64),
                                "Ling: Wave 7F native-bytes PCIe H2D + on-GPU repack enabled"
                            );
                        }
                        let tracker = SlotTracker::new(c.n_experts, n_slots, TieredSlotPolicy::default());
                        let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                        n_tiered += 1;
                        MoeExperts::Tiered {
                            layer: Box::new(std::cell::RefCell::new(um)),
                            expert_blob_bytes: transfer_bytes,
                            gate_ty,
                            up_ty,
                            down_ty,
                        }
                    }
                }
            } else {
                let need_raw = (expert_bytes(g, &g_name)?
                    + expert_bytes(g, &u_name)?
                    + expert_bytes(g, &d_name)?
                    + (3 * c.n_experts * std::mem::size_of::<u64>())) as u64;
                ensure!(
                    need_raw <= budget,
                    "Ling: layer {il} raw experts ({:.2} GB) do not fit in {:.2} GB remaining VRAM, \
                     and TLLM-INT8 tiered fallback is unavailable (canon={}, i8moe={}, n_experts={})",
                    need_raw as f64 / 1e9,
                    budget as f64 / 1e9,
                    canon.is_some(),
                    i8moe.is_some(),
                    c.n_experts
                );
                budget -= need_raw;
                n_res_raw += 1;
                MoeExperts::ResidentRaw {
                    gate: load_experts(g, &s, &g_name)?,
                    up: load_experts(g, &s, &u_name)?,
                    down: load_experts(g, &s, &d_name)?,
                }
            };
            let moe = MoeW { router, bias, experts, sh_gate, sh_up, sh_down };
            layers[il - lo].ffn = Ffn::Moe(Box::new(moe));
            if (il + 1) % 8 == 0 {
                tracing::info!("Ling: loaded {}/{} layers", il + 1, c.n_layers);
            }
        }
        drop(repack_tmp);
        // bf16 scratch of the dense prefill / batched-decode GEMM: the largest dense weight and `max_rows` activations
        let mut max_w = c.hidden;
        let mut max_in = c.hidden;
        let mut see = |w: &QuantWeight| {
            max_w = max_w.max(w.n_in * w.n_out);
            max_in = max_in.max(w.n_in);
        };
        for l in &layers {
            match &l.mix {
                Mix::Kda(w) => [&w.q, &w.k, &w.v, &w.f_a, &w.g_a, &w.out].into_iter().for_each(&mut see),
                Mix::Mla(w) => {
                    [&w.kv_a, &w.gate, &w.out].into_iter().for_each(&mut see);
                    if let QProj::Plain(q) = &w.q {
                        see(q);
                    } else if let QProj::Lora { a, b, .. } = &w.q {
                        see(a);
                        see(b);
                    }
                }
            }
            match &l.ffn {
                Ffn::Dense { gate, up, down } => [gate, up, down].into_iter().for_each(&mut see),
                Ffn::Moe(m) => [&m.sh_gate, &m.sh_up, &m.sh_down].into_iter().for_each(&mut see),
                Ffn::Pending => {}
            }
        }
        let dense_scratch: DenseScratch =
            (Some(s.alloc_zeros::<u16>(max_w)?), Some(s.alloc_zeros::<u16>(max_rows * max_in)?));
        // ---- canonical W4/W8/INT8 Tensor-Core repack (non-expert, skip embeddings & router) ----
        if let Some(c) = &canon {
            let mut extra = lm_head.as_ref().map_or(0u64, |w| w.w4_extra_bytes() as u64);
            for l in &layers {
                match &l.mix {
                    Mix::Kda(w) => {
                        for qw in [&w.q, &w.k, &w.v, &w.f_a, &w.g_a, &w.beta, &w.out] {
                            extra = extra.saturating_add(qw.w4_extra_bytes() as u64);
                        }
                    }
                    Mix::Mla(w) => {
                        for qw in [&w.kv_a, &w.gate, &w.out] {
                            extra = extra.saturating_add(qw.w4_extra_bytes() as u64);
                        }
                        match &w.q {
                            QProj::Plain(q) => extra = extra.saturating_add(q.w4_extra_bytes() as u64),
                            QProj::Lora { a, b, .. } => {
                                extra = extra
                                    .saturating_add(a.w4_extra_bytes() as u64)
                                    .saturating_add(b.w4_extra_bytes() as u64);
                            }
                        }
                    }
                }
                match &l.ffn {
                    Ffn::Dense { gate, up, down } => {
                        for qw in [gate, up, down] {
                            extra = extra.saturating_add(qw.w4_extra_bytes() as u64);
                        }
                    }
                    Ffn::Moe(m) => {
                        for qw in [&m.sh_gate, &m.sh_up, &m.sh_down] {
                            extra = extra.saturating_add(qw.w4_extra_bytes() as u64);
                        }
                    }
                    Ffn::Pending => {}
                }
            }
            let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
            if free > extra.saturating_add(3u64 << 30) {
                let mut n_rep = 0usize;
                let tr = std::time::Instant::now();
                if let Some(w) = lm_head.as_mut() {
                    if c.repack(&s, w)? {
                        n_rep += 1;
                    }
                }
                for l in &mut layers {
                    match &mut l.mix {
                        Mix::Kda(w) => {
                            for qw in [&mut w.q, &mut w.k, &mut w.v, &mut w.f_a, &mut w.g_a, &mut w.beta, &mut w.out] {
                                if c.repack(&s, qw)? {
                                    n_rep += 1;
                                }
                            }
                        }
                        Mix::Mla(w) => {
                            for qw in [&mut w.kv_a, &mut w.gate, &mut w.out] {
                                if c.repack(&s, qw)? {
                                    n_rep += 1;
                                }
                            }
                            match &mut w.q {
                                QProj::Plain(q) => {
                                    if c.repack(&s, q)? {
                                        n_rep += 1;
                                    }
                                }
                                QProj::Lora { a, b, .. } => {
                                    if c.repack(&s, a)? {
                                        n_rep += 1;
                                    }
                                    if c.repack(&s, b)? {
                                        n_rep += 1;
                                    }
                                }
                            }
                        }
                    }
                    match &mut l.ffn {
                        Ffn::Dense { gate, up, down } => {
                            for qw in [gate, up, down] {
                                if c.repack(&s, qw)? {
                                    n_rep += 1;
                                }
                            }
                        }
                        Ffn::Moe(m) => {
                            for qw in [&mut m.sh_gate, &mut m.sh_up, &mut m.sh_down] {
                                if c.repack(&s, qw)? {
                                    n_rep += 1;
                                }
                            }
                        }
                        Ffn::Pending => {}
                    }
                }
                if n_rep > 0 {
                    tracing::info!(
                        repacked = n_rep,
                        extra_mib = format_args!("{:.1}", extra as f64 / (1u64 << 20) as f64),
                        ms = format_args!("{:.1}", tr.elapsed().as_secs_f64() * 1e3),
                        "Ling: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                    );
                }
            } else {
                tracing::info!(
                    free_mib = free >> 20,
                    need_mib = extra.saturating_add(3u64 << 30) >> 20,
                    "Ling: skipping canonical repack (insufficient VRAM headroom)"
                );
            }
        }
        // ---- block-FP8 (`TLLM-FP8`) dense repack (only loads PTX if FP8E4M3 dense weights exist) ----
        let mut fp8_n = 0usize;
        let mut fp8_extra = 0u64;
        let mut fp8_peak_packed = 0u64;
        let mut fp8_max_in = 0usize;
        for_each_dense_mut(&mut layers, lm_head.as_mut(), |qw| {
            if qw.ty == GgmlType::FP8E4M3 && crate::w4_marlin::Fp8Kernels::can_dispatch(qw.n_in, qw.n_out) {
                let packed = crate::w4_marlin::Fp8Kernels::packed_bytes(qw.n_in, qw.n_out) as u64;
                fp8_extra = fp8_extra.saturating_add(packed.saturating_sub(qw.bytes.len() as u64));
                fp8_peak_packed = fp8_peak_packed.max(packed);
                fp8_max_in = fp8_max_in.max(qw.n_in);
                fp8_n += 1;
            }
            Ok(())
        })?;
        let mut fp8_weights: HashMap<u64, CudaSlice<u8>> = HashMap::new();
        let fp8 = if fp8_n > 0 {
            match crate::w4_marlin::Fp8Kernels::load(&ctx) {
                Ok(Some(k)) => Some(k),
                Ok(None) => None,
                Err(e) => {
                    tracing::warn!("Ling: Fp8Kernels PTX failed to load ({e}); using fallback FP8 kernels");
                    None
                }
            }
        } else {
            None
        };
        let mut fp8_scratch = None;
        if let Some(fp8k) = &fp8 {
            let scratch_bytes =
                (max_rows.saturating_mul(fp8_max_in) + max_rows.saturating_mul(std::mem::size_of::<f32>())) as u64;
            let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
            let need =
                fp8_peak_packed.saturating_add(fp8_extra).saturating_add(scratch_bytes).saturating_add(256u64 << 20);
            if free > need {
                let tr = std::time::Instant::now();
                let mut n_rep = 0usize;
                for_each_dense_mut(&mut layers, lm_head.as_mut(), |qw| {
                    if qw.ty == GgmlType::FP8E4M3 && crate::w4_marlin::Fp8Kernels::can_dispatch(qw.n_in, qw.n_out) {
                        let packed = crate::w4_marlin::Fp8Kernels::packed_bytes(qw.n_in, qw.n_out);
                        let mut q = s.alloc_zeros::<u8>(packed)?;
                        fp8k.repack_e4m3(&s, &mut q, &qw.bytes, qw.n_in, qw.n_out)?;
                        s.synchronize()?;
                        let stub = s.alloc_zeros::<u8>(16)?;
                        let key = stub.device_ptr(&s).0;
                        qw.bytes = stub;
                        fp8_weights.insert(key, q);
                        n_rep += 1;
                    }
                    Ok(())
                })?;
                if n_rep > 0 {
                    fp8_scratch = Some((s.alloc_zeros::<u8>(max_rows * fp8_max_in)?, s.alloc_zeros::<f32>(max_rows)?));
                    tracing::info!(
                        repacked = n_rep,
                        native_fp8_mma = fp8k.is_native_fp8_mma(),
                        extra_mib = format_args!("{:.1}", fp8_extra as f64 / (1u64 << 20) as f64),
                        scratch_mib = format_args!("{:.1}", scratch_bytes as f64 / (1u64 << 20) as f64),
                        ms = format_args!("{:.1}", tr.elapsed().as_secs_f64() * 1e3),
                        "Ling: TLLM-FP8 dense repack complete"
                    );
                }
            } else {
                tracing::info!(
                    free_mib = free >> 20,
                    need_mib = need >> 20,
                    "Ling: skipping TLLM-FP8 dense repack (insufficient VRAM headroom)"
                );
            }
        }
        if (n_res_unified > 0 || n_tiered > 0 || n_res_native_iq2 > 0) && sc.i8_tiles.is_none() {
            sc.i8_tiles = Some(s.alloc_zeros::<u32>(tiles_u32)?);
            sc.i8_up = Some(s.alloc_zeros::<f32>(up_f32)?);
        }
        s.synchronize()?;
        let n_res = n_res_unified + n_res_raw;
        if n_tiered == 0 {
            tracing::info!(
                "Ling: {n_res} MoE layers resident in VRAM ({n_res_unified} unified TLLM-INT8, {n_res_native_iq2} native IQ2_XXS, {} raw) \
                 ({:.1}s total)",
                n_res_raw.saturating_sub(n_res_native_iq2),
                t0.elapsed().as_secs_f32()
            );
        } else {
            tracing::info!(
                "Ling: {n_res} MoE layers resident in VRAM ({n_res_unified} unified TLLM-INT8, {n_res_native_iq2} native IQ2_XXS, {} raw), \
                 {n_tiered} tiered via UnifiedMoeLayer ({:.1}s total)",
                n_res_raw.saturating_sub(n_res_native_iq2),
                t0.elapsed().as_secs_f32()
            );
        }
        let tiered_layers: Vec<bool> = layers
            .iter()
            .map(|l| matches!(&l.ffn, Ffn::Moe(w) if matches!(&w.experts, MoeExperts::Tiered { .. })))
            .collect();
        let last_active_eids = std::cell::RefCell::new(vec![Vec::new(); layers.len()]);
        let (hybrid, bus_tuner, hybrid_on) = if n_tiered > 0 {
            let link_gbs = probe_link_once(&ctx, &s);
            let mut slots_sum = 0usize;
            let mut local_sum = 0usize;
            let mut all_pinned = true;
            for l in &layers {
                if let Ffn::Moe(w) = &l.ffn {
                    if let MoeExperts::Tiered { layer, .. } = &w.experts {
                        let um = layer.borrow();
                        all_pinned &= !um.is_nvme();
                        slots_sum += um.tracker.n_slots();
                        local_sum += cfg.n_experts;
                    }
                }
            }
            let avg_residency = if local_sum > 0 { slots_sum as f64 / local_sum as f64 } else { 1.0 };
            let all_tiered_pinned = all_pinned && moe_hybrid_for_residency(avg_residency);
            let gpu_only = !all_tiered_pinned;
            let (fr_mg, decay) = dynamic_eviction_params(0.0, link_gbs);
            tracing::info!(
                link_gbs = format_args!("{link_gbs:.2}"),
                residency = format_args!("{:.2}", avg_residency),
                dyn_margin = fr_mg,
                dyn_decay = decay,
                hybrid_enabled = all_tiered_pinned,
                cpu_threads = if gpu_only { 0 } else { moe_cpu_threads() },
                "Ling: probed PCIe H2D link for tiered MoE BusShareTuner"
            );
            (
                HybridShareController::new(link_gbs, 1.0, gpu_only),
                BusShareTuner::new(all_tiered_pinned),
                all_tiered_pinned,
            )
        } else {
            (HybridShareController::default(), BusShareTuner::new(false), false)
        };
        let scratch_arena = TieredScratchArena::new(&ctx, cfg.top_k.min(16));
        if n_tiered > 0 {
            let cpu_x_bytes = if hybrid_on { max_rows * cfg.hidden * 4 } else { 0 };
            sc.route_ov = Some(RouteOverlap::new(&s, max_rows * cfg.top_k, cfg.n_experts, cpu_x_bytes)?);
        }
        Ok(Self {
            cfg,
            peer_handoff: None,
            ctx,
            s,
            k,
            lk,
            canon,
            fp8,
            fp8_weights,
            fp8_scratch: std::cell::RefCell::new(fp8_scratch),
            i8moe,
            iq2xxs,
            layers,
            token_embd,
            out_norm,
            lm_head,
            first,
            last,
            n_kda,
            next,
            pools: std::cell::RefCell::new(pools),
            alloc: BlockAllocator::new(n_blocks),
            seqs: HashMap::new(),
            free_states: Vec::new(),
            sc: std::cell::RefCell::new(Some(sc)),
            max_context: opts.max_context,
            max_rows,
            max_segs,
            tstride,
            graphs: Default::default(),
            capturing: std::cell::Cell::new(false),
            graphs_broken: std::cell::Cell::new(false),
            tiered_layers,
            last_active_eids,
            hybrid: std::cell::RefCell::new(hybrid),
            bus_tuner: std::cell::RefCell::new(bus_tuner),
            scratch_arena: std::cell::RefCell::new(scratch_arena),
            expert_split: (n_res, n_tiered),
            prof: std::env::var("TLLM_LING_PROF").is_ok(),
            skip: std::cell::RefCell::new(std::env::var("TLLM_LING_SKIP").unwrap_or_default()),
            dense_scratch: std::cell::RefCell::new(dense_scratch),
            gemm_dbg: std::env::var("TLLM_LING_GEMM_DBG").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            dense_min: std::env::var("TLLM_LING_DENSE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(DENSE_MIN_ROWS),
            grouped_min: std::env::var("TLLM_LING_GROUPED_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(GROUPED_MIN_ROWS),
            prof_acc: Default::default(),
        })
    }

    fn new_kda_states(&mut self) -> Result<Vec<KdaState>> {
        if let Some(mut v) = self.free_states.pop() {
            // a released sequence's recurrent state and conv tail must not leak into the next sequence
            self.reset_kda(&mut v)?;
            return Ok(v);
        }
        let c = &self.cfg;
        let di = c.d_inner();
        (0..self.n_kda)
            .map(|_| {
                Ok(KdaState {
                    s: self.s.alloc_zeros::<f32>(c.n_heads * c.kda_dim * c.kda_dim)?,
                    conv: self.s.alloc_zeros::<f32>(3 * (c.d_conv - 1) * di)?,
                })
            })
            .collect()
    }

    fn reset_kda(&self, st: &mut [KdaState]) -> Result<()> {
        for k in st {
            self.s.memset_zeros(&mut k.s)?;
            self.s.memset_zeros(&mut k.conv)?;
        }
        Ok(())
    }

    /// The sequence state for a chunk starting at `start_pos` (rebuilt from scratch at position 0).
    fn ensure_state(&mut self, seq: SeqId, start_pos: usize, tokens: usize) -> Result<SeqState> {
        let mut st = match self.seqs.remove(&seq) {
            Some(st) => st,
            None => SeqState { len: 0, kda: self.new_kda_states()?, blocks: Vec::new() },
        };
        if st.len != start_pos {
            if start_pos == 0 {
                self.reset_kda(&mut st.kda)?;
                self.alloc.release(&mut st.blocks);
                st.len = 0;
            } else {
                let at = st.len;
                self.seqs.insert(seq, st);
                bail!(
                    "Ling recurrent state of seq {seq} is at position {at} but the forward starts at {start_pos}: \
                     it cannot be rebuilt from a prefix-cache hit (run with prefix caching off)"
                );
            }
        }
        ensure!(
            start_pos + tokens <= self.max_context,
            "sequence of {} tokens exceeds the context",
            start_pos + tokens
        );
        if let Err(e) = self.alloc.ensure(&mut st.blocks, start_pos + tokens, BLOCK_SIZE) {
            self.seqs.insert(seq, st);
            return Err(e);
        }
        Ok(st)
    }

    #[inline]
    fn quant(&self, a: &mut CudaSlice<u8>, x: &CudaSlice<f32>, n: usize) -> Result<()> {
        self.k.quantize_act_q8(a, x, (n / 32) as u32)
    }

    /// `y = W x`; at `m == 1` the pre-quantized `act` of `x` feeds the dp4a GEMV paths.
    #[inline]
    fn mm(
        &self,
        w: &QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        act: &CudaSlice<u8>,
        m: usize,
    ) -> Result<()> {
        if w.ty == GgmlType::FP8E4M3 {
            if let Some(fp8k) = &self.fp8 {
                let key = w.bytes.device_ptr(&self.s).0;
                if let Some(q) = self.fp8_weights.get(&key) {
                    let mut sc_guard = self.fp8_scratch.borrow_mut();
                    if let Some((act_fp8, act_scale)) = sc_guard.as_mut() {
                        if fp8k.try_matmul_f32(&self.s, y, x, q, None, act_fp8, act_scale, m, w.n_in, w.n_out)? {
                            if w.out_scale != 1.0 {
                                self.k.scale(y, w.out_scale, (m * w.n_out) as u32)?;
                            }
                            return Ok(());
                        }
                    }
                }
            }
        }
        let a = if m == 1 && w.n_in.is_multiple_of(32) { Some(act) } else { None };
        if let Some(c) = &self.canon {
            if c.try_matmul(&self.k, w, y, x, a, m as u32)? {
                return Ok(());
            }
        }
        if m > 1 && self.dense_prefill(w, y, x, m)? {
            return Ok(());
        }
        w.matmul(&self.k, y, x, a, m as u32)
    }

    /// Prefill GEMM for the dense (non-expert) weights of any quantisation: dequantise the weight to bf16 once per call
    /// (bandwidth-cheap next to the GEMM) and run the pipelined tensor-core GEMM. `false`: not applicable.
    fn dense_prefill(&self, w: &QuantWeight, y: &mut CudaSlice<f32>, x: &CudaSlice<f32>, m: usize) -> Result<bool> {
        use tllm_gguf::GgmlType::{MXFP4, Q8_0};
        if self.k.gemm_pipe_min_m().is_none() {
            return Ok(false);
        }
        if m < self.dense_min
            || !w.n_in.is_multiple_of(32)
            || !w.n_out.is_multiple_of(8)
            || matches!(w.ty, Q8_0 | MXFP4)
            || self.skipped("nodense")
        {
            return Ok(false);
        }
        let mut guard = self.dense_scratch.borrow_mut();
        let sc = &mut *guard;
        let (nw, nx) = (w.n_in * w.n_out, m * w.n_in);
        // the scratch is sized once at load (graph-captured decode steps keep pointers into it)
        let (Some(ws), Some(xs)) = (sc.0.as_mut(), sc.1.as_mut()) else { return Ok(false) };
        if ws.len() < nw || xs.len() < nx {
            return Ok(false);
        }
        let (n_in, n_out, ty) = (w.n_in as u32, w.n_out as u32, w.ty as u32);
        {
            let mut lb = self.s.launch_builder(&self.lk.dequant);
            lb.arg(&mut *ws).arg(&w.bytes).arg(&n_in).arg(&n_out).arg(&ty);
            // SAFETY: `ws` holds `n_in * n_out` bf16; one thread per 8 elements.
            unsafe { lb.launch(cfg1(((nw as u32 / 8).div_ceil(256), 1), 256)) }?;
        }
        self.k.gemm_dense_bf16_pipe(y, ws, xs, x, m as u32, n_in, n_out)
    }

    fn swiglu(
        &self,
        out: &mut CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        n: usize,
        limit: f32,
    ) -> Result<()> {
        let n32 = n as u32;
        let mut lb = self.s.launch_builder(&self.lk.swiglu);
        lb.arg(out).arg(gate).arg(up).arg(&n32).arg(&limit);
        // SAFETY: buffers hold `n` floats.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    fn swiglu_inplace(&self, out_gate: &mut CudaSlice<f32>, up: &CudaSlice<f32>, n: usize, limit: f32) -> Result<()> {
        let g_ptr = out_gate.device_ptr(&self.s).0;
        let n32 = n as u32;
        let mut lb = self.s.launch_builder(&self.lk.swiglu);
        lb.arg(out_gate).arg(&g_ptr).arg(up).arg(&n32).arg(&limit);
        // SAFETY: `ling_swiglu_f32` is strictly elementwise, so aliasing `out` and `gate` is race-free;
        // buffers hold >= `n` floats.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    fn run_kda(&self, sc: &mut Scratch, w: &KdaW, ki: usize, rows: usize, nseg: usize) -> Result<()> {
        let c = &self.cfg;
        let di = c.d_inner();
        self.mm(&w.q, &mut sc.kq, &sc.xn, &sc.a_xn, rows)?;
        self.mm(&w.k, &mut sc.kk, &sc.xn, &sc.a_xn, rows)?;
        self.mm(&w.v, &mut sc.kv, &sc.xn, &sc.a_xn, rows)?;
        self.mm(&w.f_a, &mut sc.kf, &sc.xn, &sc.a_xn, rows)?;
        self.mm(&w.g_a, &mut sc.kg, &sc.xn, &sc.a_xn, rows)?;
        self.mm(&w.beta, &mut sc.beta, &sc.xn, &sc.a_xn, rows)?;
        self.mark("kda_proj");
        let (div, dc, nh) = (di as u32, c.d_conv as u32, c.n_heads as u32);
        let n = nseg;
        let st_conv = sc.st_conv.slice(ki * self.max_segs..ki * self.max_segs + n);
        let st_s = sc.st_s.slice(ki * self.max_segs..ki * self.max_segs + n);
        {
            let mut lb = self.s.launch_builder(&self.lk.kda_conv);
            lb.arg(&mut sc.conv_out).arg(&sc.kq).arg(&sc.kk).arg(&sc.kv).arg(&div).arg(&w.conv).arg(&st_conv);
            lb.arg(&sc.seg_row0).arg(&sc.seg_len).arg(&div).arg(&dc);
            // SAFETY: buffers sized for `rows`; one state pointer per segment.
            unsafe { lb.launch(cfg1(((3 * div).div_ceil(128), n as u32), 128)) }?;
        }
        {
            let ldf = div;
            let mut lb = self.s.launch_builder(&self.lk.kda_prep);
            lb.arg(&mut sc.conv_out).arg(&mut sc.kdec).arg(&sc.kf).arg(&w.a).arg(&w.dt_b).arg(&ldf).arg(&div);
            lb.arg(&c.lower_bound).arg(&c.eps);
            // SAFETY: one block per (head, row); buffers sized for `rows`.
            unsafe { lb.launch(cfg1((nh, rows as u32), 128)) }?;
        }
        {
            let mut lb = self.s.launch_builder(&self.lk.kda_scan);
            lb.arg(&mut sc.scan_out).arg(&sc.conv_out).arg(&sc.kdec).arg(&sc.beta).arg(&st_s);
            lb.arg(&sc.seg_row0).arg(&sc.seg_len).arg(&nh);
            // SAFETY: one state pointer per segment; 4 warps x 8 value rows per block.
            unsafe { lb.launch(cfg1((nh * 4, n as u32), 128)) }?;
        }
        {
            let ldg = div;
            let mut lb = self.s.launch_builder(&self.lk.kda_post);
            lb.arg(&mut sc.scan_out).arg(&sc.kg).arg(&w.o_norm).arg(&ldg).arg(&div).arg(&c.eps);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((nh, rows as u32), 128)) }?;
        }
        self.mark("kda_scan");
        if rows == 1 {
            self.quant(&mut sc.a_di, &sc.scan_out, di)?;
        }
        self.mm(&w.out, &mut sc.mix_out, &sc.scan_out, &sc.a_di, rows)
    }

    fn run_mla(&self, sc: &mut Scratch, w: &MlaW, pool: &mut MlaPool, rows: usize, nseg: usize) -> Result<()> {
        let _ = nseg;
        let c = &self.cfg;
        let m = &c.mla;
        match &w.q {
            QProj::Plain(wq) => self.mm(wq, &mut sc.q, &sc.xn, &sc.a_xn, rows)?,
            QProj::Lora { a, norm, b } => {
                self.mm(a, &mut sc.qa, &sc.xn, &sc.a_xn, rows)?;
                self.k.rms_norm_inplace(&mut sc.qa, norm, c.eps, rows as u32, c.q_lora as u32)?;
                if rows == 1 {
                    self.quant(&mut sc.a_qa, &sc.qa, c.q_lora)?;
                }
                self.mm(b, &mut sc.q, &sc.qa, &sc.a_qa, rows)?;
            }
        }
        self.mm(&w.kv_a, &mut sc.kva, &sc.xn, &sc.a_xn, rows)?;
        self.mm(&w.gate, &mut sc.gate, &sc.xn, &sc.a_xn, rows)?;
        self.mark("mla_proj");
        let step = MlaStep {
            rows,
            rope: &sc.rope,
            row_seg: &sc.row_seg,
            row_pos: &sc.row_pos,
            tables: &sc.tables,
            table_stride: self.tstride,
        };
        self.lk.mla.store(&self.s, m, pool, &step, &sc.kva, m.row(), w.proj.kv_norm(), c.eps)?;
        let scale = 1.0 / (m.q_head() as f32).sqrt();
        match &w.proj {
            MlaWeights::Bf16(proj) => {
                self.lk.mla.attend_bf16(&self.s, m, pool, &step, proj, &sc.q, &mut sc.qv, &mut sc.ctx, scale)?;
                self.mark("mla_attn");
                self.lk.mla.expand_v_bf16(&self.s, m, rows, proj, &sc.ctx, &sc.gate, &mut sc.vbo)?;
            }
            MlaWeights::F32(proj) => {
                self.lk.mla.attend(&self.s, m, pool, &step, proj, &sc.q, &mut sc.qv, &mut sc.ctx, scale)?;
                self.mark("mla_attn");
                self.lk.mla.expand_v(&self.s, m, rows, proj, &sc.ctx, &sc.gate, &mut sc.vbo)?;
            }
        }
        if rows == 1 {
            self.quant(&mut sc.a_di, &sc.vbo, m.n_heads * m.v_dim)?;
        }
        self.mm(&w.out, &mut sc.mix_out, &sc.vbo, &sc.a_di, rows)
    }

    fn skipped(&self, what: &str) -> bool {
        self.skip.borrow().contains(what)
    }

    /// Profiling marker (`TLLM_LING_PROF`): syncs and charges the time since the previous marker to `name`.
    fn mark(&self, name: &'static str) {
        if !self.prof {
            return;
        }
        let _ = self.s.synchronize();
        let now = std::time::Instant::now();
        let mut a = self.prof_acc.borrow_mut();
        if let Some(t) = a.0 {
            *a.1.entry(name).or_default() += now.duration_since(t).as_secs_f64() * 1e3;
        }
        a.0 = Some(now);
    }

    pub fn prof_report(&self) {
        let mut a = self.prof_acc.borrow_mut();
        let tot: f64 = a.1.values().sum();
        for (k, v) in a.1.iter() {
            eprintln!("PROF {k:12} {v:9.2} ms {:5.1}%", 100.0 * v / tot.max(1e-9));
        }
        a.1.clear();
        a.0 = None;
    }

    /// Prefill MoE: sort the `(row, k)` pairs by expert, then one tensor-core GEMM per projection over all of an
    /// expert's pairs (the quantised expert rows are decoded once per 64 pairs instead of once per pair).
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped(
        &self,
        sc: &mut Scratch,
        layer: &Layer,
        gate: &Experts,
        up: &Experts,
        down: &Experts,
        rows: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let gemm = self.lk.moe_gemm.as_ref().context("grouped MoE kernel unavailable")?;
        let (d, nff, tk, ne) = (c.hidden as u32, c.n_ff_exp as u32, c.top_k as u32, c.n_experts as u32);
        let npairs = (rows * c.top_k) as u32;
        let max_tiles = npairs / 64 + ne + 1;
        {
            let mut lb = self.s.launch_builder(&self.lk.moe_sched);
            lb.arg(&mut sc.order).arg(&mut sc.tiles).arg(&mut sc.ntiles).arg(&sc.ids).arg(&npairs).arg(&ne);
            // SAFETY: one block; `order` holds `npairs`, `tiles` `3 * max_tiles` words.
            unsafe { lb.launch(cfg1((1, 1), 512)) }?;
        }
        if self.skipped("g_sched") {
            return Ok(());
        }
        if !self.skipped("g_up") {
            let (tyg, tyu, mode) = (gate.ty as u32, up.ty as u32, self.gemm_dbg << 1);
            let mut lb = self.s.launch_builder(gemm);
            lb.arg(&mut sc.mid).arg(&sc.xn).arg(&sc.order).arg(&sc.tiles).arg(&sc.ntiles).arg(&gate.ptrs);
            lb.arg(&up.ptrs).arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&mode).arg(&layer.clamp_exp);
            // SAFETY: tile table built above; `mid` holds `npairs * n_ff_exp`.
            unsafe { lb.launch(cfg1((nff.div_ceil(64), max_tiles), 128)) }?;
        }
        if !self.skipped("g_down") {
            let (ty, mode, lim) = (down.ty as u32, 1u32 | (self.gemm_dbg << 1), 0.0f32);
            let mut lb = self.s.launch_builder(gemm);
            lb.arg(&mut sc.pair_out).arg(&sc.mid).arg(&sc.order).arg(&sc.tiles).arg(&sc.ntiles).arg(&down.ptrs);
            lb.arg(&down.ptrs).arg(&nff).arg(&d).arg(&tk).arg(&ty).arg(&ty).arg(&mode).arg(&lim);
            // SAFETY: as above; `pair_out` holds `npairs * hidden`.
            unsafe { lb.launch(cfg1((d.div_ceil(64), max_tiles), 128)) }?;
        }
        let mut lb = self.s.launch_builder(&self.lk.moe_combine);
        lb.arg(&mut sc.ffn_out).arg(&sc.pair_out).arg(&sc.wts).arg(&d).arg(&tk);
        // SAFETY: one thread per (row, channel).
        unsafe { lb.launch(cfg1((d.div_ceil(256), rows as u32), 256)) }?;
        Ok(())
    }

    /// True when the integer-dot decode kernels (`ling_moe_{up,down}_q8_f32`) apply to this layer's experts.
    fn q8_experts(&self, gate: &Experts, up: &Experts, down: &Experts) -> bool {
        let c = &self.cfg;
        !self.skipped("noq8")
            && c.hidden.is_multiple_of(256)
            && c.n_ff_exp.is_multiple_of(256)
            && [gate.ty, up.ty, down.ty].iter().all(|&t| supports_ling_q8_moe(t))
    }

    /// Run a single-copy GPU-resident [`UnifiedMoeLayer`]: `M=1` uses zero-sort `launch_m1`,
    /// `M>=2` uses grouped `BM=16` `launch_grouped`.
    fn run_unified_resident_moe(
        &self,
        sc: &mut Scratch,
        layer: &Layer,
        um: &UnifiedMoeLayer,
        rows: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let i8m = self.i8moe.as_ref().context("resident unified MoE requires I8MoeKernels")?;
        let i8_tiles = sc.i8_tiles.as_mut().context("resident unified MoE missing i8_tiles scratch")?;
        let i8_up = sc.i8_up.as_mut().context("resident unified MoE missing i8_up scratch")?;
        let gate = um.gate.as_ref().context("Ling unified MoE missing gate matrix")?;
        let n_pairs = rows * c.top_k;
        if rows > 1 || self.prof || !self.skip.borrow().is_empty() {
            self.quant(&mut sc.a_xn, &sc.xn, rows * c.hidden)?;
        }
        let max_tiles = if rows == 1 {
            0
        } else {
            i8m.sort_pairs(&self.s, &mut sc.order, i8_tiles, &mut sc.ntiles, &sc.ids, c.n_experts, n_pairs)?
        };
        gate.launch(
            i8m,
            &self.s,
            rows,
            &mut sc.mid,
            &sc.a_xn,
            &sc.ids,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            None,
            c.top_k,
            max_tiles,
            false,
            false,
        )?;
        um.up.launch(
            i8m, &self.s, rows, i8_up, &sc.a_xn, &sc.ids, i8_tiles, &sc.ntiles, &sc.order, None, c.top_k, max_tiles,
            false, false,
        )?;
        self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * c.n_ff_exp, layer.clamp_exp)?;
        self.quant(&mut sc.a_mid, &sc.mid, n_pairs * c.n_ff_exp)?;
        self.s.memset_zeros(&mut sc.ffn_out.slice_mut(0..rows * c.hidden))?;
        um.down.launch(
            i8m,
            &self.s,
            rows,
            &mut sc.ffn_out,
            &sc.a_mid,
            &sc.ids,
            i8_tiles,
            &sc.ntiles,
            &sc.order,
            Some(&sc.wts),
            c.top_k,
            max_tiles,
            true,
            true,
        )?;
        Ok(())
    }

    /// Run a tiered MoE layer via [`UnifiedMoeLayer::run_waves`]: `M=1` uses zero-sort `launch_m1`,
    /// `M>1` uses grouped `BM=16` `launch_grouped`, and steps with `active_unique > n_slots` split
    /// cleanly across slot-sized waves without double-counting experts.
    /// Return the index of the next tiered layer at or after `from`, if any.
    #[inline]
    fn next_tiered_layer_idx(&self, from: usize) -> Option<usize> {
        self.tiered_layers.iter().enumerate().skip(from).find_map(|(idx, &t)| t.then_some(idx))
    }

    /// Enqueue non-blocking async H2D prefetch for `il` (if it is `Tiered`) using the previous
    /// step's deduplicated active experts capped to `n_slots`. Default ON (`TLLM_LING_PREFETCH=0` disables).
    fn prefetch_tiered_layer(&self, il: usize) -> Result<()> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| std::env::var("TLLM_LING_PREFETCH").map_or(true, |v| v != "0"));
        if !enabled || self.capturing.get() || !self.tiered_layers.get(il).copied().unwrap_or(false) {
            return Ok(());
        }
        let last_eids = self.last_active_eids.borrow()[il].clone();
        if last_eids.is_empty() {
            return Ok(());
        }
        let Ffn::Moe(w) = &self.layers[il].ffn else {
            return Ok(());
        };
        let MoeExperts::Tiered { layer: unified, .. } = &w.experts else {
            return Ok(());
        };
        let mut um = unified.borrow_mut();
        let cap = um.tracker.n_slots();
        let predicted: Vec<usize> = last_eids.into_iter().take(cap).collect();
        if !predicted.is_empty() {
            let _ = um.prefetch_experts(&self.s, &predicted, DEFAULT_PREFETCH_LEAD_TICKS, &[])?;
        }
        Ok(())
    }

    fn run_unified_tiered_moe(
        &self,
        sc: &mut Scratch,
        layer: &Layer,
        unified: &std::cell::RefCell<UnifiedMoeLayer>,
        expert_blob_bytes: usize,
        rows: usize,
        il: usize,
    ) -> Result<()> {
        let mut route_ov = sc.route_ov.take().context("tiered MoE missing RouteOverlap")?;
        let res = self.run_unified_tiered_moe_inner(sc, &mut route_ov, layer, unified, expert_blob_bytes, rows, il);
        sc.route_ov = Some(route_ov);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_unified_tiered_moe_inner(
        &self,
        sc: &mut Scratch,
        route_ov: &mut RouteOverlap,
        layer: &Layer,
        unified: &std::cell::RefCell<UnifiedMoeLayer>,
        expert_blob_bytes: usize,
        rows: usize,
        il: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let i8m = self.i8moe.as_ref().context("tiered MoE requires I8MoeKernels")?;
        let n_pairs = rows * c.top_k;
        let n_ff = c.n_ff_exp;
        let hidden = c.hidden;
        let limit = layer.clamp_exp;

        let want_wts_async = route_ov.wts_pin.is_available();
        let ids_async = if route_ov.ids_pin.is_available() {
            if let (Some(r_ev), Some(d_ev)) = (route_ov.route_done_ev.as_ref(), route_ov.d2h_done_ev.as_ref()) {
                r_ev.record(&self.s)?;
                route_ov.d2h_stream.wait(r_ev)?;
                route_ov.ids_pin.copy_from_slice_async(&route_ov.d2h_stream, &sc.ids, 0, n_pairs, 0)?;
                if want_wts_async {
                    route_ov.wts_pin.copy_from_slice_async(&route_ov.d2h_stream, &sc.wts, 0, n_pairs, 0)?;
                }
                d_ev.record(&route_ov.d2h_stream)?;
                true
            } else {
                false
            }
        } else {
            false
        };

        if rows > 1 || self.prof || !self.skip.borrow().is_empty() {
            self.quant(&mut sc.a_xn, &sc.xn, rows * hidden)?;
        }
        self.s.memset_zeros(&mut sc.ffn_out.slice_mut(0..rows * hidden))?;

        let mut wts_loaded = want_wts_async && ids_async;
        route_ov.ids_host_tmp.clear();
        if ids_async {
            route_ov.d2h_done_ev.as_ref().unwrap().synchronize()?;
            // SAFETY: `d2h_done_ev` completed after `copy_from_slice_async` into `ids_pin`.
            let src = unsafe { route_ov.ids_pin.slice::<u32>(0, n_pairs) };
            route_ov.ids_host_tmp.extend_from_slice(src);
            if wts_loaded {
                route_ov.wts_host_tmp.clear();
                // SAFETY: `d2h_done_ev` completed after `copy_from_slice_async` into `wts_pin`.
                let wsrc = unsafe { route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                route_ov.wts_host_tmp.extend_from_slice(wsrc);
            }
        } else {
            route_ov.ids_host_tmp = self.s.clone_dtoh(&sc.ids.slice(0..n_pairs))?;
        }
        let active_eids: Vec<usize> = route_ov.ids_host_tmp[..n_pairs].iter().map(|&e| e as usize).collect();

        let mut bus_tuner = self.bus_tuner.borrow_mut();
        let mut scratch_arena = self.scratch_arena.borrow_mut();
        let mut um = unified.borrow_mut();
        let n_slots = um.tracker.n_slots();
        let scratch_cap = scratch_arena.cap();
        let ordered_unique = {
            let prev = self.last_active_eids.borrow();
            let prev_slice = prev.get(il).map(Vec::as_slice).unwrap_or(&[]);
            order_active_eids_for_fetch(
                &active_eids,
                prev_slice,
                expert_blob_bytes,
                |e| um.tracker.resident_slot(e).is_some(),
                &mut route_ov.wave_counts,
            )
        };
        self.last_active_eids.borrow_mut()[il] = if ordered_unique.len() > n_slots + scratch_cap {
            Vec::new()
        } else {
            ordered_unique.iter().copied().take(n_slots).collect()
        };

        let launch_subset = |sc: &mut Scratch,
                             route_ov: &mut RouteOverlap,
                             wts_loaded: &mut bool,
                             um_ref: &UnifiedMoeLayer,
                             wave_eids: &[usize],
                             pin_slot: usize,
                             fast_unfiltered: bool|
         -> Result<()> {
            let i8_tiles = sc.i8_tiles.as_mut().context("tiered MoE missing i8_tiles scratch")?;
            let i8_up = sc.i8_up.as_mut().context("tiered MoE missing i8_up scratch")?;
            let gate = um_ref.gate.as_ref().context("Ling tiered MoE missing gate matrix")?;
            if rows == 1 {
                if fast_unfiltered {
                    gate.launch(
                        i8m,
                        &self.s,
                        1,
                        &mut sc.mid,
                        &sc.a_xn,
                        &sc.ids,
                        i8_tiles,
                        &sc.ntiles,
                        &sc.order,
                        None,
                        c.top_k,
                        0,
                        false,
                        false,
                    )?;
                    um_ref.up.launch(
                        i8m, &self.s, 1, i8_up, &sc.a_xn, &sc.ids, i8_tiles, &sc.ntiles, &sc.order, None, c.top_k, 0,
                        false, false,
                    )?;
                    self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * n_ff, limit)?;
                    self.quant(&mut sc.a_mid, &sc.mid, n_pairs * n_ff)?;
                    um_ref.down.launch(
                        i8m,
                        &self.s,
                        1,
                        &mut sc.ffn_out,
                        &sc.a_mid,
                        &sc.ids,
                        i8_tiles,
                        &sc.ntiles,
                        &sc.order,
                        Some(&sc.wts),
                        c.top_k,
                        0,
                        true,
                        true,
                    )?;
                    return Ok(());
                }
                if !*wts_loaded {
                    route_ov.wts_host_tmp = self.s.clone_dtoh(&sc.wts.slice(0..n_pairs))?;
                    *wts_loaded = true;
                }
                let gen = route_ov.next_gen();
                for &e in wave_eids {
                    if e < route_ov.wave_seen.len() {
                        route_ov.wave_seen[e] = gen;
                    }
                }
                route_ov.wave_ids_host.clear();
                route_ov.wave_wts_host.clear();
                for (p, &eid) in route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                    let e = eid as usize;
                    if e < route_ov.wave_seen.len() && route_ov.wave_seen[e] == gen {
                        route_ov.wave_ids_host.push(eid);
                        route_ov.wave_wts_host.push(route_ov.wts_host_tmp[p]);
                    }
                }
                if route_ov.wave_ids_host.is_empty() {
                    return Ok(());
                }
                let wave_k = route_ov.wave_ids_host.len();
                h2d_copy_async_slice(
                    &self.s,
                    &route_ov.wave_ids_host,
                    &mut route_ov.wave_ids_pin[pin_slot],
                    &mut route_ov.wave_ids_dev,
                )?;
                h2d_copy_async_slice(
                    &self.s,
                    &route_ov.wave_wts_host,
                    &mut route_ov.wave_wts_pin[pin_slot],
                    &mut route_ov.wave_wts_dev,
                )?;
                gate.launch(
                    i8m,
                    &self.s,
                    1,
                    &mut sc.mid,
                    &sc.a_xn,
                    &route_ov.wave_ids_dev,
                    i8_tiles,
                    &sc.ntiles,
                    &sc.order,
                    None,
                    wave_k,
                    0,
                    false,
                    false,
                )?;
                um_ref.up.launch(
                    i8m,
                    &self.s,
                    1,
                    i8_up,
                    &sc.a_xn,
                    &route_ov.wave_ids_dev,
                    i8_tiles,
                    &sc.ntiles,
                    &sc.order,
                    None,
                    wave_k,
                    0,
                    false,
                    false,
                )?;
                self.swiglu_inplace(&mut sc.mid, i8_up, wave_k * n_ff, limit)?;
                self.quant(&mut sc.a_mid, &sc.mid, wave_k * n_ff)?;
                um_ref.down.launch(
                    i8m,
                    &self.s,
                    1,
                    &mut sc.ffn_out,
                    &sc.a_mid,
                    &route_ov.wave_ids_dev,
                    i8_tiles,
                    &sc.ntiles,
                    &sc.order,
                    Some(&route_ov.wave_wts_dev),
                    wave_k,
                    0,
                    true,
                    true,
                )?;
                return Ok(());
            }

            let gen = route_ov.next_gen();
            for &e in wave_eids {
                if e < route_ov.wave_seen.len() {
                    route_ov.wave_seen[e] = gen;
                    route_ov.wave_counts[e] = 0;
                }
            }
            route_ov.wave_ids_host.clear();
            let mut max_pair = 0usize;
            let mut any_pair = false;
            for (p, &eid) in route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                let e = eid as usize;
                if e < route_ov.wave_seen.len() && route_ov.wave_seen[e] == gen {
                    route_ov.wave_ids_host.push(eid);
                    route_ov.wave_counts[e] += 1;
                    max_pair = p;
                    any_pair = true;
                } else {
                    route_ov.wave_ids_host.push(u32::MAX);
                }
            }
            let mut exact_tiles = 0usize;
            for &e in wave_eids {
                if e < route_ov.wave_counts.len() {
                    let cnt = route_ov.wave_counts[e];
                    if cnt > 0 {
                        exact_tiles += cnt.div_ceil(16);
                        route_ov.wave_counts[e] = 0;
                    }
                }
            }
            if !any_pair || exact_tiles == 0 {
                return Ok(());
            }
            let active_span = (max_pair + 1) * n_ff;
            h2d_copy_async_slice(
                &self.s,
                &route_ov.wave_ids_host,
                &mut route_ov.wave_ids_pin[pin_slot],
                &mut route_ov.wave_ids_dev,
            )?;
            let _ = i8m.sort_pairs(
                &self.s,
                &mut sc.order,
                i8_tiles,
                &mut sc.ntiles,
                &route_ov.wave_ids_dev,
                c.n_experts,
                n_pairs,
            )?;
            gate.launch(
                i8m,
                &self.s,
                rows,
                &mut sc.mid,
                &sc.a_xn,
                &route_ov.wave_ids_dev,
                i8_tiles,
                &sc.ntiles,
                &sc.order,
                None,
                c.top_k,
                exact_tiles,
                false,
                false,
            )?;
            um_ref.up.launch(
                i8m,
                &self.s,
                rows,
                i8_up,
                &sc.a_xn,
                &route_ov.wave_ids_dev,
                i8_tiles,
                &sc.ntiles,
                &sc.order,
                None,
                c.top_k,
                exact_tiles,
                false,
                false,
            )?;
            self.swiglu_inplace(&mut sc.mid, i8_up, active_span, limit)?;
            self.quant(&mut sc.a_mid, &sc.mid, active_span)?;
            um_ref.down.launch(
                i8m,
                &self.s,
                rows,
                &mut sc.ffn_out,
                &sc.a_mid,
                &route_ov.wave_ids_dev,
                i8_tiles,
                &sc.ntiles,
                &sc.order,
                Some(&sc.wts),
                c.top_k,
                exact_tiles,
                true,
                true,
            )?;
            Ok(())
        };

        if um.is_resident() {
            launch_subset(sc, route_ov, &mut wts_loaded, &um, &ordered_unique, 0, true)?;
        } else {
            let mut total_misses = 0usize;
            let mut cpu_cap_misses = 0usize;
            for &e in &ordered_unique {
                if um.tracker.resident_slot(e).is_none() {
                    total_misses += 1;
                    if !um.is_nvme() && um.can_cpu_execute(e) {
                        cpu_cap_misses += 1;
                    }
                }
            }
            let (gpu_budget, should_obs) = bus_tuner.split(rows, total_misses, cpu_cap_misses);
            um.tracker.policy.gpu_only = gpu_budget >= total_misses;
            um.tracker.decay_step();
            {
                let UnifiedMoeLayer { ref mut tracker, ref prefetch_experts, prefetch_lead_ticks, .. } = *um;
                if let Some(hints) = prefetch_experts.as_deref() {
                    if !hints.is_empty() {
                        tracker.protect_experts(hints, prefetch_lead_ticks);
                    }
                }
            }
            let mut plan = um.tracker.plan_step_with_budget(&ordered_unique, Some(gpu_budget), scratch_cap);

            route_ov.cpu_fallback_eids.clear();
            for eid in plan.cpu_fallback.drain(..) {
                if !um.is_nvme() && um.can_cpu_execute(eid) {
                    route_ov.cpu_fallback_eids.push(eid);
                } else {
                    plan.deferred_wave.push(eid);
                }
            }
            let has_cpu_fb = !route_ov.cpu_fallback_eids.is_empty();

            // Fence any prior lookahead prefetch on `h2d` BEFORE overwriting `last_h2d_ev_idx`
            // and BEFORE launching the resident wave on `self.s` (which reads prefetched slots!).
            um.wait_loads(&self.s)?;
            // FIRST: submit async H2D (permanent + non-evicting scratch) on `h2d` stream.
            let (h2d_queued, scratch_bank) = if plan.has_gpu_misses() {
                um.stage_step_async(&plan.load, &plan.scratch_load, Some(&mut scratch_arena))?
            } else {
                (false, 0)
            };

            let x_elems = rows * hidden;
            let cpu_x_async = if has_cpu_fb && route_ov.cpu_x_pin.is_available() {
                if let (Some(cpu_ev), Some(done_ev)) = (route_ov.cpu_ev.as_ref(), route_ov.cpu_d2h_done_ev.as_ref()) {
                    cpu_ev.record(&self.s)?;
                    route_ov.d2h_stream.wait(cpu_ev)?;
                    route_ov.cpu_x_pin.copy_from_slice_async(&route_ov.d2h_stream, &sc.xn, 0, x_elems, 0)?;
                    if !wts_loaded && route_ov.wts_pin.is_available() {
                        route_ov.wts_pin.copy_from_slice_async(&route_ov.d2h_stream, &sc.wts, 0, n_pairs, 0)?;
                    }
                    done_ev.record(&route_ov.d2h_stream)?;
                    true
                } else {
                    false
                }
            } else {
                false
            };

            // IMMEDIATELY launch resident GPU wave BEFORE calling `wait_loads` (overlaps compute || H2D!).
            if !plan.active_resident.is_empty() {
                let res_eids: Vec<usize> = plan.active_resident.iter().map(|&(e, _)| e).collect();
                let fast = !h2d_queued && !has_cpu_fb && plan.deferred_wave.is_empty();
                launch_subset(sc, route_ov, &mut wts_loaded, &um, &res_eids, 0, fast)?;
            }

            if has_cpu_fb {
                let cpu_x_fallback_vec;
                let cpu_x_slice: &[f32] = if cpu_x_async {
                    route_ov.cpu_d2h_done_ev.as_ref().unwrap().synchronize()?;
                    if !wts_loaded && route_ov.wts_pin.is_available() {
                        route_ov.wts_host_tmp.clear();
                        let wsrc = unsafe { route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                        route_ov.wts_host_tmp.extend_from_slice(wsrc);
                        wts_loaded = true;
                    }
                    unsafe { route_ov.cpu_x_pin.slice::<f32>(0, x_elems) }
                } else {
                    cpu_x_fallback_vec = self.s.clone_dtoh(&sc.xn.slice(0..x_elems))?;
                    &cpu_x_fallback_vec
                };
                if !wts_loaded {
                    route_ov.wts_host_tmp = self.s.clone_dtoh(&sc.wts.slice(0..n_pairs))?;
                    wts_loaded = true;
                }

                route_ov.cpu_partial_host.clear();
                route_ov.cpu_partial_host.resize(x_elems, 0.0);

                let can_native_dims = hidden.is_multiple_of(QK_K) && n_ff.is_multiple_of(QK_K);
                let n_sb_x = hidden / QK_K;
                let mut x_q8: Vec<BlockQ8K> = Vec::new();
                let mut native_jobs: Vec<CpuMoeNativeJob<'_>> = Vec::new();
                let mut legacy_eids: Vec<usize> = Vec::new();
                if can_native_dims {
                    x_q8.resize(rows * n_sb_x, BlockQ8K::default());
                    for r in 0..rows {
                        act_quant_q8_k(
                            &cpu_x_slice[r * hidden..(r + 1) * hidden],
                            &mut x_q8[r * n_sb_x..(r + 1) * n_sb_x],
                        );
                    }
                }
                for &eid in &route_ov.cpu_fallback_eids {
                    if can_native_dims {
                        if let Some((g_raw, u_raw, d_raw)) = um.native_expert_views(eid) {
                            let mut tokens = Vec::new();
                            for (p, &id_u32) in route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                                if id_u32 as usize == eid {
                                    let row = p / c.top_k;
                                    let wt = route_ov.wts_host_tmp[p];
                                    tokens.push((row, wt, &x_q8[row * n_sb_x..(row + 1) * n_sb_x]));
                                }
                            }
                            if !tokens.is_empty() {
                                native_jobs.push(CpuMoeNativeJob {
                                    rank: 0,
                                    gate_raw: g_raw,
                                    up_raw: u_raw,
                                    down_raw: d_raw,
                                    hidden,
                                    n_ff,
                                    act_kind: CpuActivation::LingSilu { limit },
                                    tokens,
                                });
                            }
                            continue;
                        }
                    }
                    legacy_eids.push(eid);
                }
                if !native_jobs.is_empty() {
                    let mut partials = [route_ov.cpu_partial_host.as_mut_slice()];
                    cpu_moe_batch_native(&native_jobs, &mut partials)?;
                }
                if !legacy_eids.is_empty() {
                    if let (
                        Some(UnifiedI8Matrix::Tiered(g_mat)),
                        UnifiedI8Matrix::Tiered(u_mat),
                        UnifiedI8Matrix::Tiered(d_mat),
                    ) = (um.gate.as_ref(), &um.up, &um.down)
                    {
                        for eid in legacy_eids {
                            route_ov.cpu_row_wt_tmp.clear();
                            for (p, &id_u32) in route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                                if id_u32 as usize == eid {
                                    route_ov.cpu_row_wt_tmp.push((p / c.top_k, route_ov.wts_host_tmp[p]));
                                }
                            }
                            if route_ov.cpu_row_wt_tmp.is_empty() {
                                continue;
                            }
                            let r_cnt = route_ov.cpu_row_wt_tmp.len();
                            let xs: Vec<&[f32]> = route_ov
                                .cpu_row_wt_tmp
                                .iter()
                                .map(|&(row, _)| &cpu_x_slice[row * hidden..(row + 1) * hidden])
                                .collect();
                            let mut g_bufs = vec![0.0f32; r_cnt * n_ff];
                            let mut u_bufs = vec![0.0f32; r_cnt * n_ff];
                            {
                                let mut gs: Vec<&mut [f32]> = g_bufs.chunks_exact_mut(n_ff).collect();
                                g_mat.cpu_matvec_expert_batch(eid, &xs, &mut gs)?;
                            }
                            {
                                let mut us: Vec<&mut [f32]> = u_bufs.chunks_exact_mut(n_ff).collect();
                                u_mat.cpu_matvec_expert_batch(eid, &xs, &mut us)?;
                            }
                            ling_cpu_swiglu_inplace(&mut g_bufs, &u_bufs, limit);
                            let g_refs: Vec<&[f32]> = g_bufs.chunks_exact(n_ff).collect();
                            let mut d_bufs = vec![0.0f32; r_cnt * hidden];
                            {
                                let mut ds: Vec<&mut [f32]> = d_bufs.chunks_exact_mut(hidden).collect();
                                d_mat.cpu_matvec_expert_batch(eid, &g_refs, &mut ds)?;
                            }
                            for (ri, &(row, wt)) in route_ov.cpu_row_wt_tmp.iter().enumerate() {
                                let dst = &mut route_ov.cpu_partial_host[row * hidden..(row + 1) * hidden];
                                let src = &d_bufs[ri * hidden..(ri + 1) * hidden];
                                for (o, &dv) in dst.iter_mut().zip(src.iter()) {
                                    *o += wt * dv;
                                }
                            }
                        }
                    }
                }

                // Closed-loop non-blocking `cuEventQuery` probe right as CPU finishes!
                if should_obs && h2d_queued {
                    bus_tuner.observe(rows, um.h2d_is_busy());
                }
            }

            if h2d_queued {
                um.wait_loads(&self.s)?;
                um.set_staged_ptrs_active(true);
                let miss_eids: Vec<usize> = plan.load.iter().chain(&plan.scratch_load).map(|&(e, _)| e).collect();
                launch_subset(sc, route_ov, &mut wts_loaded, &um, &miss_eids, 1, false)?;
                um.finish_miss_wave(&self.s, Some(&mut scratch_arena), scratch_bank, !plan.scratch_load.is_empty())?;
            }

            while !plan.deferred_wave.is_empty() {
                ensure!(um.tracker.n_slots() > 0, "Ling: deferred tiered experts remain with n_slots == 0");
                self.s.synchronize()?;
                let next = std::mem::take(&mut plan.deferred_wave);
                plan = um.stage_deferred_wave(&self.s, &next)?;
                let eids: Vec<usize> = plan.active_resident.iter().chain(&plan.load).map(|&(e, _)| e).collect();
                if eids.is_empty() {
                    break;
                }
                launch_subset(sc, route_ov, &mut wts_loaded, &um, &eids, 0, false)?;
            }

            if has_cpu_fb {
                h2d_copy_async_slice(
                    &self.s,
                    &route_ov.cpu_partial_host[..x_elems],
                    &mut route_ov.cpu_partial_pin,
                    &mut sc.mix_out,
                )?;
                self.k.add_assign(&mut sc.ffn_out, &sc.mix_out, x_elems as u32)?;
            }
        }
        Ok(())
    }

    fn run_ffn(&self, sc: &mut Scratch, layer: &Layer, rows: usize, il: usize) -> Result<()> {
        let c = &self.cfg;
        match &layer.ffn {
            Ffn::Pending => bail!("layer experts not loaded"),
            Ffn::Dense { gate, up, down } => {
                self.mm(gate, &mut sc.dn_g, &sc.xn, &sc.a_xn, rows)?;
                self.mm(up, &mut sc.dn_u, &sc.xn, &sc.a_xn, rows)?;
                self.swiglu(&mut sc.dn_m, &sc.dn_g, &sc.dn_u, rows * c.n_ff_dense, 0.0)?;
                if rows == 1 {
                    self.quant(&mut sc.a_dn, &sc.dn_m, c.n_ff_dense)?;
                }
                self.mm(down, &mut sc.ffn_out, &sc.dn_m, &sc.a_dn, rows)
            }
            Ffn::Moe(w) => {
                let (d, nff, nsh) = (c.hidden as u32, c.n_ff_exp as u32, c.n_ff_shared);
                let (ne, tk) = (c.n_experts as u32, c.top_k as u32);
                // router + group-limited top-k
                self.mark("pre_moe");
                if !self.skipped("route") {
                    if w.router.ty == GgmlType::F32 && rows <= 16 && w.router.n_in.is_multiple_of(4) {
                        let (n_in, n_out) = (w.router.n_in as u32, w.router.n_out as u32);
                        let mut lb = self.s.launch_builder(&self.lk.gemv_f32);
                        lb.arg(&mut sc.logits_r).arg(&w.router.bytes).arg(&sc.xn).arg(&n_in).arg(&n_out);
                        // SAFETY: one warp per output row; `bytes` holds the f32 `[n_out, n_in]` matrix.
                        unsafe { lb.launch(cfg1((n_out.div_ceil(8), rows as u32), 256)) }?;
                    } else {
                        w.router.matmul(&self.k, &mut sc.logits_r, &sc.xn, None, rows as u32)?;
                    }
                }
                if !self.skipped("route") {
                    let (ng, gu, norm) = (c.n_groups as u32, c.groups_used as u32, c.norm_weights as u32);
                    let mut lb = self.s.launch_builder(&self.lk.route);
                    lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(&w.bias);
                    lb.arg(&ne).arg(&tk).arg(&ng).arg(&gu).arg(&norm).arg(&c.weights_scale);
                    // SAFETY: one warp per row; ids / wts hold `rows * top_k`.
                    unsafe { lb.launch(cfg1((rows as u32, 1), 32)) }?;
                }
                self.mark("route");
                match &w.experts {
                    MoeExperts::ResidentUnified { layer: um, .. } => {
                        if !self.skipped("moe") {
                            self.run_unified_resident_moe(sc, layer, um, rows)?;
                        }
                    }
                    MoeExperts::Tiered { layer: unified, expert_blob_bytes, .. } => {
                        if !self.skipped("moe") {
                            self.run_unified_tiered_moe(sc, layer, unified, *expert_blob_bytes, rows, il)?;
                        }
                    }
                    MoeExperts::ResidentRaw { gate, up, down } => {
                        if self.skipped("moe") {
                        } else if let Some((iq2, i8m)) = self.iq2xxs.as_ref().zip(self.i8moe.as_ref()).filter(|_| {
                            crate::w4_marlin::is_native_iq2xxs_moe(
                                gate.ty,
                                up.ty,
                                down.ty,
                                c.hidden,
                                c.n_ff_exp,
                                c.n_experts,
                            )
                        }) {
                            let i8_tiles =
                                sc.i8_tiles.as_mut().context("native IQ2_XXS MoE missing i8_tiles scratch")?;
                            let i8_up = sc.i8_up.as_mut().context("native IQ2_XXS MoE missing i8_up scratch")?;
                            let n_pairs = rows * c.top_k;
                            if rows > 1 || self.prof || !self.skip.borrow().is_empty() {
                                self.quant(&mut sc.a_xn, &sc.xn, rows * c.hidden)?;
                            }
                            if rows == 1 {
                                iq2.launch_iq2xxs_m1_with_world(
                                    &self.s,
                                    &mut sc.mid,
                                    &sc.a_xn,
                                    &sc.ids,
                                    &gate.ptrs,
                                    None,
                                    c.hidden,
                                    c.n_ff_exp,
                                    c.top_k,
                                    false,
                                    false,
                                    1,
                                )?;
                                iq2.launch_iq2xxs_m1_with_world(
                                    &self.s, i8_up, &sc.a_xn, &sc.ids, &up.ptrs, None, c.hidden, c.n_ff_exp, c.top_k,
                                    false, false, 1,
                                )?;
                            } else {
                                let max_tiles = i8m.sort_pairs(
                                    &self.s,
                                    &mut sc.order,
                                    i8_tiles,
                                    &mut sc.ntiles,
                                    &sc.ids,
                                    c.n_experts,
                                    n_pairs,
                                )?;
                                iq2.launch_iq2xxs_grp(
                                    &self.s,
                                    &mut sc.mid,
                                    &sc.a_xn,
                                    i8_tiles,
                                    &sc.ntiles,
                                    &sc.order,
                                    &gate.ptrs,
                                    None,
                                    c.hidden,
                                    c.n_ff_exp,
                                    c.top_k,
                                    max_tiles,
                                    false,
                                    false,
                                )?;
                                iq2.launch_iq2xxs_grp(
                                    &self.s, i8_up, &sc.a_xn, i8_tiles, &sc.ntiles, &sc.order, &up.ptrs, None,
                                    c.hidden, c.n_ff_exp, c.top_k, max_tiles, false, false,
                                )?;
                            }
                            self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * c.n_ff_exp, layer.clamp_exp)?;
                            self.quant(&mut sc.a_mid, &sc.mid, n_pairs * c.n_ff_exp)?;
                            self.s.memset_zeros(&mut sc.ffn_out.slice_mut(0..rows * c.hidden))?;
                            if rows == 1 {
                                iq2.launch_iq2xxs_m1_with_world(
                                    &self.s,
                                    &mut sc.ffn_out,
                                    &sc.a_mid,
                                    &sc.ids,
                                    &down.ptrs,
                                    Some(&sc.wts),
                                    c.n_ff_exp,
                                    c.hidden,
                                    c.top_k,
                                    true,
                                    true,
                                    1,
                                )?;
                            } else {
                                let max_tiles = c.n_experts.min(n_pairs) + n_pairs / 16;
                                iq2.launch_iq2xxs_grp(
                                    &self.s,
                                    &mut sc.ffn_out,
                                    &sc.a_mid,
                                    i8_tiles,
                                    &sc.ntiles,
                                    &sc.order,
                                    &down.ptrs,
                                    Some(&sc.wts),
                                    c.n_ff_exp,
                                    c.hidden,
                                    c.top_k,
                                    max_tiles,
                                    true,
                                    true,
                                )?;
                            }
                        } else if rows >= self.grouped_min
                            && self.lk.moe_gemm.is_some()
                            && c.hidden.is_multiple_of(64)
                            && c.n_ff_exp.is_multiple_of(64)
                        {
                            self.moe_grouped(sc, layer, gate, up, down, rows)?;
                        } else if self.q8_experts(gate, up, down) {
                            // decode: integer dot products against the Q8-quantised activations (as llama.cpp's mmvq)
                            if rows > 1 {
                                self.quant(&mut sc.a_xn, &sc.xn, rows * c.hidden)?;
                            }
                            {
                                let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                                let mut lb = self.s.launch_builder(&self.lk.moe_up_q8);
                                lb.arg(&mut sc.mid).arg(&sc.a_xn).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                                lb.arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&layer.clamp_exp);
                                // SAFETY: `a_xn` holds the quantised `xn` rows; expert tables hold `n_experts` device pointers.
                                unsafe { lb.launch(cfg1((nff.div_ceil(8), rows as u32 * tk), 256)) }?;
                            }
                            self.quant(&mut sc.a_mid, &sc.mid, rows * c.top_k * c.n_ff_exp)?;
                            {
                                let ty = down.ty as u32;
                                let mut lb = self.s.launch_builder(&self.lk.moe_down_q8);
                                lb.arg(&mut sc.pair_out).arg(&sc.a_mid).arg(&sc.ids).arg(&down.ptrs);
                                lb.arg(&nff).arg(&d).arg(&ty);
                                // SAFETY: as above; `pair_out` holds `rows * top_k * hidden`.
                                unsafe { lb.launch(cfg1((d.div_ceil(8), rows as u32 * tk), 256)) }?;
                            }
                            let mut lb = self.s.launch_builder(&self.lk.moe_combine);
                            lb.arg(&mut sc.ffn_out).arg(&sc.pair_out).arg(&sc.wts).arg(&d).arg(&tk);
                            // SAFETY: one thread per (row, channel).
                            unsafe { lb.launch(cfg1((d.div_ceil(256), rows as u32), 256)) }?;
                        } else {
                            if !self.skipped("p_up") {
                                let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                                let mut lb = self.s.launch_builder(&self.lk.moe_up);
                                lb.arg(&mut sc.mid).arg(&sc.xn).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                                lb.arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&layer.clamp_exp);
                                // SAFETY: expert pointer tables hold `n_experts` valid (device or UVA host) pointers.
                                unsafe { lb.launch(cfg1((nff.div_ceil(8), rows as u32 * tk), 256)) }?;
                            }
                            self.mark("moe_up");
                            if !self.skipped("p_down") {
                                let ty = down.ty as u32;
                                let mut lb = self.s.launch_builder(&self.lk.moe_down);
                                lb.arg(&mut sc.pair_out).arg(&sc.mid).arg(&sc.ids).arg(&down.ptrs);
                                lb.arg(&nff).arg(&d).arg(&ty);
                                // SAFETY: as above; `pair_out` holds `rows * top_k * hidden`.
                                unsafe { lb.launch(cfg1((d.div_ceil(8), rows as u32 * tk), 256)) }?;
                            }
                            if !self.skipped("p_comb") {
                                let mut lb = self.s.launch_builder(&self.lk.moe_combine);
                                lb.arg(&mut sc.ffn_out).arg(&sc.pair_out).arg(&sc.wts).arg(&d).arg(&tk);
                                // SAFETY: one thread per (row, channel).
                                unsafe { lb.launch(cfg1((d.div_ceil(256), rows as u32), 256)) }?;
                            }
                        }
                    }
                }
                self.mark("moe_down");
                if self.skipped("shared") {
                    return self.k.add_assign(&mut sc.ffn_out, &sc.mix_out, (rows * c.hidden) as u32);
                }
                // shared expert
                self.mm(&w.sh_gate, &mut sc.sh_g, &sc.xn, &sc.a_xn, rows)?;
                self.mm(&w.sh_up, &mut sc.sh_u, &sc.xn, &sc.a_xn, rows)?;
                self.swiglu(&mut sc.sh_m, &sc.sh_g, &sc.sh_u, rows * nsh, layer.clamp_shared)?;
                if rows == 1 {
                    self.quant(&mut sc.a_sh, &sc.sh_m, nsh)?;
                }
                self.mm(&w.sh_down, &mut sc.mix_out, &sc.sh_m, &sc.a_sh, rows)?;
                // routed + shared
                self.k.add_assign(&mut sc.ffn_out, &sc.mix_out, (rows * c.hidden) as u32)?;
                self.mark("shared");
                Ok(())
            }
        }
    }

    /// Every launch of one step (no host reads or allocations: capturable into a CUDA graph for decode batches).
    fn device_step(&self, sc: &mut Scratch, pools: &mut [MlaPool], rows: usize, nseg: usize) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        let (n_el, rows32, h32) = ((rows * h) as u32, rows as u32, h as u32);
        if self.first {
            self.token_embd.as_ref().expect("first stage").gather(&self.k, &mut sc.x, &sc.ids_in, rows32)?;
        }
        let (mut ki, mut mi) = (0usize, 0usize);
        // decode (one row): residual add + RMSNorm + activation quantisation are one kernel; the residual add of the
        // FFN output is carried into the next layer's norm (`pend`)
        let fuse = rows == 1 && h.is_multiple_of(32) && !self.prof && self.skip.borrow().is_empty();
        let mut pend = false;
        for (il, layer) in self.layers.iter().enumerate() {
            if self.skipped("layers") {
                break;
            }
            if il == 0 && self.tiered_layers.first().copied().unwrap_or(false) {
                self.prefetch_tiered_layer(0)?;
            }
            if fuse {
                if pend {
                    self.k.rms_norm_add_quantize_q8(
                        &mut sc.a_xn,
                        Some(&mut sc.xn),
                        &mut sc.x,
                        &sc.ffn_out,
                        &layer.attn_norm,
                        c.eps,
                        1,
                        h32,
                    )?;
                } else {
                    self.k.rms_norm_quantize_q8(
                        &mut sc.a_xn,
                        Some(&mut sc.xn),
                        &sc.x,
                        &layer.attn_norm,
                        c.eps,
                        1,
                        h32,
                    )?;
                }
            } else {
                if !self.skipped("norm") {
                    self.k.rms_norm(&mut sc.xn, &sc.x, &layer.attn_norm, c.eps, rows32, h32)?;
                }
                if rows == 1 {
                    self.quant(&mut sc.a_xn, &sc.xn, h)?;
                }
            }
            self.mark("norm");
            match &layer.mix {
                Mix::Kda(w) => {
                    if !self.skipped("kda") {
                        self.run_kda(sc, w, ki, rows, nseg)?;
                    }
                    self.mark("kda");
                    ki += 1;
                }
                Mix::Mla(w) => {
                    if !self.skipped("mla") {
                        self.run_mla(sc, w, &mut pools[mi], rows, nseg)?;
                    }
                    self.mark("mla");
                    mi += 1;
                }
            }
            if fuse {
                self.k.rms_norm_add_quantize_q8(
                    &mut sc.a_xn,
                    Some(&mut sc.xn),
                    &mut sc.x,
                    &sc.mix_out,
                    &layer.ffn_norm,
                    c.eps,
                    1,
                    h32,
                )?;
            } else {
                self.k.add_assign(&mut sc.x, &sc.mix_out, n_el)?;
                if !self.skipped("norm") {
                    self.k.rms_norm(&mut sc.xn, &sc.x, &layer.ffn_norm, c.eps, rows32, h32)?;
                }
                if rows == 1 {
                    self.quant(&mut sc.a_xn, &sc.xn, h)?;
                }
            }
            if !self.skipped("ffn") {
                self.run_ffn(sc, layer, rows, il)?;
                if self.next_tiered_layer_idx(il + 1) == Some(il + 1) {
                    self.prefetch_tiered_layer(il + 1)?;
                }
            }
            if fuse {
                pend = true;
            } else {
                self.k.add_assign(&mut sc.x, &sc.ffn_out, n_el)?;
            }
            self.mark("other");
        }
        if pend {
            self.k.add_assign(&mut sc.x, &sc.ffn_out, n_el)?;
        }
        Ok(())
    }

    /// LM head over the selected rows (`nsel` of them, indices in `sc.sel`).
    fn head_step(&self, sc: &mut Scratch, nsel: usize) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden as u32;
        {
            let mut lb = self.s.launch_builder(&self.lk.gather);
            lb.arg(&mut sc.hsel).arg(&sc.x).arg(&sc.sel).arg(&h);
            // SAFETY: `sel` holds `nsel` valid row indices.
            unsafe { lb.launch(cfg1((nsel as u32, 1), 256)) }?;
        }
        self.k.rms_norm(&mut sc.hn, &sc.hsel, &self.out_norm, c.eps, nsel as u32, h)?;
        if nsel == 1 {
            self.quant(&mut sc.a_xn, &sc.hn, c.hidden)?;
        }
        self.mm(self.lm_head.as_ref().expect("last stage"), &mut sc.logits, &sc.hn, &sc.a_xn, nsel)
    }

    fn upload_step(&self, sc: &mut Scratch, segs: &[Seg], states: &[SeqState]) -> Result<(usize, usize)> {
        let c = &self.cfg;
        let rows: usize = segs.iter().map(|g| g.tokens.len()).sum();
        let nseg = segs.len();
        let mut ids = Vec::with_capacity(rows);
        let mut pos = Vec::with_capacity(rows);
        let mut row_seg = Vec::with_capacity(rows);
        let (mut r0, mut l) = (Vec::with_capacity(nseg), Vec::with_capacity(nseg));
        let mut tables = vec![0u32; nseg * self.tstride];
        let mut sel = Vec::new();
        let mut row = 0u32;
        for (si, (g, st)) in segs.iter().zip(states).enumerate() {
            r0.push(row);
            l.push(g.tokens.len() as u32);
            for (i, &t) in g.tokens.iter().enumerate() {
                ensure!((t as usize) < c.vocab, "token {t} out of range");
                ids.push(t);
                pos.push(g.start_pos + i);
                row_seg.push(si as u32);
            }
            tables[si * self.tstride..si * self.tstride + st.blocks.len()].copy_from_slice(&st.blocks);
            if !matches!(g.want, Want::None) {
                sel.push(row + g.tokens.len() as u32 - 1);
            }
            row += g.tokens.len() as u32;
        }
        let pos32: Vec<u32> = pos.iter().map(|&p| p as u32).collect();
        let rope = rope_rows(&pos, c.mla.qk_rope, c.rope_theta);
        let (mut sp_s, mut sp_c) = (vec![0u64; self.n_kda * self.max_segs], vec![0u64; self.n_kda * self.max_segs]);
        for (si, st) in states.iter().enumerate() {
            for (ki, k) in st.kda.iter().enumerate() {
                sp_s[ki * self.max_segs + si] = k.s.device_ptr(&self.s).0;
                sp_c[ki * self.max_segs + si] = k.conv.device_ptr(&self.s).0;
            }
        }
        self.s.memcpy_htod(&ids, &mut sc.ids_in.slice_mut(0..rows))?;
        self.s.memcpy_htod(&rope, &mut sc.rope.slice_mut(0..rope.len()))?;
        self.s.memcpy_htod(&row_seg, &mut sc.row_seg.slice_mut(0..rows))?;
        self.s.memcpy_htod(&pos32, &mut sc.row_pos.slice_mut(0..rows))?;
        self.s.memcpy_htod(&r0, &mut sc.seg_row0.slice_mut(0..nseg))?;
        self.s.memcpy_htod(&l, &mut sc.seg_len.slice_mut(0..nseg))?;
        self.s.memcpy_htod(&tables, &mut sc.tables.slice_mut(0..tables.len()))?;
        self.s.memcpy_htod(&sp_s, &mut sc.st_s.slice_mut(0..sp_s.len()))?;
        self.s.memcpy_htod(&sp_c, &mut sc.st_conv.slice_mut(0..sp_c.len()))?;
        if !sel.is_empty() {
            self.s.memcpy_htod(&sel, &mut sc.sel.slice_mut(0..sel.len()))?;
        }
        Ok((rows, sel.len()))
    }

    /// Run one step over `segs` (distinct sequences, `sum(tokens) <= max_rows`).
    fn run_step(&mut self, segs: &[Seg]) -> Result<Vec<Out>> {
        self.run_stage(segs, None, None)
    }

    /// One pipeline stage of a step: `x_in` is the previous stage's host-staged hidden state,
    /// or `peer_ev` is a CUDA event signalling a `cuMemcpyPeerAsync` already queued into `self.sc.x`.
    fn run_stage(&mut self, segs: &[Seg], x_in: Option<&[f32]>, peer_ev: Option<sys::CUevent>) -> Result<Vec<Out>> {
        ensure!(
            !segs.is_empty() && segs.len() <= self.max_segs,
            "step of {} segments (max {})",
            segs.len(),
            self.max_segs
        );
        let mut states: Vec<SeqState> = Vec::with_capacity(segs.len());
        for g in segs {
            ensure!(!g.tokens.is_empty(), "empty chunk");
            match self.ensure_state(g.seq, g.start_pos, g.tokens.len()) {
                Ok(st) => states.push(st),
                Err(e) => {
                    for (g2, st) in segs.iter().zip(states) {
                        self.seqs.insert(g2.seq, st);
                    }
                    return Err(e);
                }
            }
        }
        let mut x_out = Vec::new();
        let mut next_peer_ev: Option<sys::CUevent> = None;
        let r = self.run_step_inner(segs, &states, x_in, peer_ev, &mut x_out, &mut next_peer_ev);
        for (g, mut st) in segs.iter().zip(states) {
            // the recurrent state is unusable after a failed pass
            st.len = if r.is_ok() { g.start_pos + g.tokens.len() } else { usize::MAX };
            self.seqs.insert(g.seq, st);
        }
        match self.next.as_mut() {
            Some(next) if r.is_ok() => {
                if next_peer_ev.is_some() {
                    next.run_stage(segs, None, next_peer_ev)
                } else {
                    next.run_stage(segs, Some(&x_out), None)
                }
            }
            _ => r,
        }
    }

    fn run_step_inner(
        &self,
        segs: &[Seg],
        states: &[SeqState],
        x_in: Option<&[f32]>,
        peer_ev: Option<sys::CUevent>,
        x_out: &mut Vec<f32>,
        next_peer_ev: &mut Option<sys::CUevent>,
    ) -> Result<Vec<Out>> {
        let c = &self.cfg;
        let mut sc = self.sc.borrow_mut().take().expect("scratch in use");
        let r = (|| -> Result<Vec<Out>> {
            let (rows, nsel) = self.upload_step(&mut sc, segs, states)?;
            ensure!(rows <= self.max_rows, "step of {rows} rows (max {})", self.max_rows);
            if let Some(ev) = peer_ev {
                self.ctx.bind_to_thread()?;
                // SAFETY: `ev` was recorded on the predecessor stage's stream after `cuMemcpyPeerAsync`
                // into `sc.x`; GPU-only wait orders subsequent compute after the peer copy with no host stall.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for P2P PP handoff
                let res = unsafe { sys::cuStreamWaitEvent(self.s.cu_stream(), ev, 0) };
                if res != sys::CUresult::CUDA_SUCCESS {
                    bail!("Ling PP handoff cuStreamWaitEvent failed: {res:?}");
                }
            } else if let Some(x) = x_in {
                ensure!(x.len() == rows * c.hidden, "pipeline hidden state of {} floats for {rows} rows", x.len());
                self.s.memcpy_htod(x, &mut sc.x.slice_mut(0..rows * c.hidden))?;
            }
            let decode = rows == segs.len() && nsel == segs.len();
            let graphed = decode
                && self.expert_split.1 == 0
                && !self.graphs_broken.get()
                && std::env::var_os("TLLM_LING_NO_GRAPH").is_none()
                && std::env::var_os("TLLM_LING_TRACE").is_none();
            {
                let mut pools = self.pools.borrow_mut();
                let replayed = if graphed { self.decode_graph(&mut sc, &mut pools, rows)? } else { false };
                if !replayed {
                    self.device_step(&mut sc, &mut pools, rows, segs.len())?;
                    if nsel > 0 && self.last {
                        self.head_step(&mut sc, nsel)?;
                    }
                }
            }
            if !self.last {
                let n_elems = rows * c.hidden;
                if let Some(ph) = self.peer_handoff.as_ref() {
                    if ph.enabled.get() && n_elems <= ph.max_elems {
                        self.ctx.bind_to_thread()?;
                        let src_ptr = sc.x.device_ptr(&self.s).0;
                        let nbytes = n_elems * std::mem::size_of::<f32>();
                        let raw_s = self.s.cu_stream();
                        // SAFETY: `sc.x` holds at least `n_elems` f32s on `self.ctx`; `ph.dst_ptr` points to
                        // `next.sc.x` with at least `ph.max_elems >= n_elems` f32s on `ph.dst_ctx`, and peer
                        // access was enabled at load time.
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for P2P PP handoff
                        let cp = unsafe {
                            sys::cuMemcpyPeerAsync(ph.dst_ptr, ph.dst_ctx, src_ptr, self.ctx.cu_ctx(), nbytes, raw_s)
                        };
                        if cp == sys::CUresult::CUDA_SUCCESS {
                            // SAFETY: `ph.ev` is a live `CU_EVENT_DISABLE_TIMING` event owned by `self.ctx`.
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI for P2P PP handoff
                            let rec = unsafe { sys::cuEventRecord(ph.ev.0, raw_s) };
                            if rec == sys::CUresult::CUDA_SUCCESS {
                                *next_peer_ev = Some(ph.ev.0);
                                return Ok(vec![]);
                            }
                            tracing::warn!(?rec, "Ling: PP handoff cuEventRecord failed; falling back to host staging");
                        } else {
                            tracing::warn!(
                                ?cp,
                                "Ling: PP handoff cuMemcpyPeerAsync failed; falling back to host staging"
                            );
                        }
                        ph.enabled.set(false);
                    }
                }
                // hand the hidden state to the next stage (host-staged fallback when peer access is unavailable)
                self.s.synchronize()?;
                *x_out = self.s.clone_dtoh(&sc.x.slice(0..n_elems))?;
                return Ok(vec![]);
            }
            if nsel == 0 {
                self.s.synchronize()?;
                return Ok(vec![]);
            }
            self.collect(&mut sc, segs, nsel, c.vocab)
        })();
        if self.prof && decode_steps_hint(segs.len()) {
            self.prof_report();
        }
        *self.sc.borrow_mut() = Some(sc);
        r
    }

    fn collect(&self, sc: &mut Scratch, segs: &[Seg], nsel: usize, v: usize) -> Result<Vec<Out>> {
        let wants: Vec<&Want> = segs.iter().map(|g| &g.want).filter(|w| !matches!(w, Want::None)).collect();
        let any_greedy = wants.iter().any(|w| matches!(w, Want::Greedy));
        let any_sample = wants.iter().any(|w| matches!(w, Want::Sample(_))) && self.k.has_sample_candidates();
        if any_greedy {
            self.k.argmax_rows(&mut sc.arg_out, &sc.logits, nsel as u32, v as u32)?;
        }
        if any_sample {
            let inv: Vec<f32> =
                wants.iter().map(|w| if let Want::Sample(rs) = w { rs.inv_temperature() } else { 1.0 }).collect();
            let seeds: Vec<u64> = wants.iter().map(|w| if let Want::Sample(rs) = w { rs.seed } else { 0 }).collect();
            self.s.memcpy_htod(&inv, &mut sc.samp_inv_t.slice_mut(0..nsel))?;
            self.s.memcpy_htod(&seeds, &mut sc.samp_seed.slice_mut(0..nsel))?;
            self.k.sample_candidates(
                &mut sc.samp_out,
                &sc.logits,
                &sc.samp_inv_t,
                &sc.samp_seed,
                nsel as u32,
                v as u32,
                v as u32,
                128,
            )?;
        }
        let mut ids = vec![0u32; nsel];
        if any_greedy {
            self.s.memcpy_dtoh(&sc.arg_out.slice(0..nsel), &mut ids)?;
        }
        let mut samp = vec![0.0f32; if any_sample { nsel * SAMPLE_OUT_STRIDE } else { 0 }];
        if any_sample {
            self.s.memcpy_dtoh(&sc.samp_out.slice(0..nsel * SAMPLE_OUT_STRIDE), &mut samp)?;
        }
        let mut out = Vec::with_capacity(nsel);
        for (i, w) in wants.iter().enumerate() {
            let full = |sc: &Scratch| -> Result<Out> {
                let mut l = vec![0.0f32; v];
                self.s.memcpy_dtoh(&sc.logits.slice(i * v..(i + 1) * v), &mut l)?;
                Ok(Out::Logits(l))
            };
            out.push(match w {
                Want::Greedy => Out::Greedy(ids[i]),
                Want::Sample(rs) if any_sample => {
                    let cand = parse_sample_row(&samp[i * SAMPLE_OUT_STRIDE..(i + 1) * SAMPLE_OUT_STRIDE], v);
                    if tllm_core::device_sample::plan(&cand, rs).is_some() {
                        Out::Cand(Box::new(cand))
                    } else {
                        full(sc)?
                    }
                }
                _ => full(sc)?,
            });
        }
        self.s.synchronize()?;
        Ok(out)
    }

    /// Replay (capturing first if needed) the decode graph for a batch of `rows` single-token segments.
    fn decode_graph(&self, sc: &mut Scratch, pools: &mut [MlaPool], rows: usize) -> Result<bool> {
        if !self.graphs.borrow().contains_key(&rows) {
            self.capturing.set(true);
            let begin = self.s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
            let (rec, cap) = match begin {
                Ok(()) => {
                    let rec = self.device_step(sc, pools, rows, rows).and_then(|()| {
                        if self.last {
                            self.head_step(sc, rows)
                        } else {
                            Ok(())
                        }
                    });
                    (rec, self.s.end_capture(sys::CUgraphInstantiate_flags(0)))
                }
                Err(e) => (Err(e.into()), Ok(None)),
            };
            self.capturing.set(false);
            let g = match (rec, cap) {
                (Ok(()), Ok(Some(g))) => {
                    g.upload()?;
                    g
                }
                (rec, cap) => {
                    tracing::warn!(
                        "Ling decode graph capture failed ({:?} / {:?}); running eagerly",
                        rec.err(),
                        cap.err()
                    );
                    self.graphs_broken.set(true);
                    return Ok(false);
                }
            };
            let mut gr = self.graphs.borrow_mut();
            if gr.len() >= 32 {
                if let Some(k) = gr.keys().next().copied() {
                    gr.remove(&k);
                }
            }
            tracing::info!("Ling decode graph captured (batch {rows})");
            gr.insert(rows, SendGraph(g));
        }
        self.graphs.borrow().get(&rows).context("graph vanished")?.0.launch()?;
        Ok(true)
    }

    fn flush(&mut self, pending: &mut Vec<Seg<'_>>, rows: &mut usize, outs: &mut Vec<Out>) -> Result<()> {
        if !pending.is_empty() {
            outs.extend(self.run_step(pending)?);
            pending.clear();
            *rows = 0;
        }
        Ok(())
    }

    fn forward_wanted<'a>(&mut self, items: &'a [ForwardItem], wants: &[Want]) -> Result<Vec<Out>> {
        let mut outs: Vec<Out> = Vec::new();
        let mut pending: Vec<Seg<'a>> = Vec::new();
        let mut rows = 0usize;
        // chunks of one item are sequential steps; distinct items share a step while rows / segments allow
        for (it, want) in items.iter().zip(wants) {
            let mut done = 0usize;
            while done < it.tokens.len() {
                let n = (it.tokens.len() - done).min(self.max_rows);
                let last = done + n == it.tokens.len();
                let w = if last && it.need_logits { want.clone() } else { Want::None };
                if pending.iter().any(|p| p.seq == it.seq) || rows + n > self.max_rows || pending.len() >= self.max_segs
                {
                    self.flush(&mut pending, &mut rows, &mut outs)?;
                }
                pending.push(Seg {
                    seq: it.seq,
                    tokens: &it.tokens[done..done + n],
                    start_pos: it.start_pos + done,
                    want: w,
                });
                rows += n;
                done += n;
            }
        }
        self.flush(&mut pending, &mut rows, &mut outs)?;
        Ok(outs)
    }
}

/// `TLLM_LING_PROF` in server mode: print the phase table every 100th decode-sized step.
fn decode_steps_hint(n: usize) -> bool {
    static STEP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    n > 1 && STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 100 == 99
}

impl Backend for LingBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo { num_kv_blocks: 1 << 20, block_size: 16, vocab: self.cfg.vocab, max_context: self.max_context }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let wants: Vec<Want> = items.iter().map(|_| Want::Logits).collect();
        Ok(self
            .forward_wanted(items, &wants)?
            .into_iter()
            .map(|o| match o {
                Out::Logits(l) => l,
                _ => unreachable!("full logits requested"),
            })
            .collect())
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let wants: Vec<Want> = (0..items.len())
            .map(|i| if fast_greedy.get(i).copied().unwrap_or(false) { Want::Greedy } else { Want::Logits })
            .collect();
        Ok(self
            .forward_wanted(items, &wants)?
            .into_iter()
            .map(|o| match o {
                Out::Logits(l) => StepLogits::Full(l),
                Out::Greedy(t) => StepLogits::GreedyToken(t),
                Out::Cand(_) => unreachable!(),
            })
            .collect())
    }

    fn device_sampling(&self) -> bool {
        self.k.has_sample_candidates() && std::env::var_os("TLLM_DEVICE_SAMPLE").is_none_or(|v| v != "0")
    }

    fn forward_step_sampled(
        &mut self,
        items: &[ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        let dev = self.device_sampling();
        let wants: Vec<Want> = (0..items.len())
            .map(|i| match (fast_greedy.get(i).copied().unwrap_or(false), sampling.get(i).copied().flatten()) {
                (true, _) => Want::Greedy,
                (false, Some(rs)) if dev => Want::Sample(rs),
                _ => Want::Logits,
            })
            .collect();
        Ok(self
            .forward_wanted(items, &wants)?
            .into_iter()
            .map(|o| match o {
                Out::Logits(l) => StepOutput::Logits(StepLogits::Full(l)),
                Out::Greedy(t) => StepOutput::Logits(StepLogits::GreedyToken(t)),
                Out::Cand(c) => StepOutput::Candidates(c),
            })
            .collect())
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Ling is a chat/completion model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: SeqId) {
        if let Some(mut st) = self.seqs.remove(&seq) {
            self.alloc.release(&mut st.blocks);
            if self.free_states.len() < 8 {
                self.free_states.push(std::mem::take(&mut st.kda));
            }
        }
        if let Some(n) = self.next.as_mut() {
            n.release(seq);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_ling_gguf(
        arch: &str,
        n_layers: usize,
        n_nextn: usize,
        n_dense: usize,
        kv_every: usize,
        n_experts: usize,
        top_k: usize,
        n_groups: usize,
        rope_theta: f64,
        hidden: usize,
        exp_ff: usize,
        vocab: usize,
        q_lora: Option<usize>,
        clamp_scalar: Option<f32>,
    ) -> Gguf {
        let n_blocks = n_layers + n_nextn;
        let kv_per_layer: Vec<Value> =
            (0..n_blocks).map(|i| Value::U32(if i < n_layers && (i + 1) % kv_every == 0 { 1 } else { 0 })).collect();
        let mut b = tllm_gguf::write::Builder::new()
            .kv("general.architecture", Value::String(arch.into()))
            .kv(&format!("{arch}.block_count"), Value::U32(n_blocks as u32))
            .kv(&format!("{arch}.nextn_predict_layers"), Value::U32(n_nextn as u32))
            .kv(&format!("{arch}.embedding_length"), Value::U32(hidden as u32))
            .kv(&format!("{arch}.attention.head_count"), Value::U32(32))
            .kv(&format!("{arch}.attention.head_count_kv"), Value::Array(kv_per_layer))
            .kv(&format!("{arch}.attention.kv_lora_rank"), Value::U32(512))
            .kv(&format!("{arch}.attention.key_length_mla"), Value::U32(192))
            .kv(&format!("{arch}.attention.value_length_mla"), Value::U32(128))
            .kv(&format!("{arch}.rope.dimension_count"), Value::U32(64))
            .kv(&format!("{arch}.rope.freq_base"), Value::F64(rope_theta))
            .kv(&format!("{arch}.kda.head_dim"), Value::U32(128))
            .kv(&format!("{arch}.ssm.conv_kernel"), Value::U32(4))
            .kv(&format!("{arch}.leading_dense_block_count"), Value::U32(n_dense as u32))
            .kv(&format!("{arch}.feed_forward_length"), Value::U32(12288))
            .kv(&format!("{arch}.expert_feed_forward_length"), Value::U32(exp_ff as u32))
            .kv(&format!("{arch}.expert_count"), Value::U32(n_experts as u32))
            .kv(&format!("{arch}.expert_used_count"), Value::U32(top_k as u32))
            .kv(&format!("{arch}.expert_group_count"), Value::U32(n_groups as u32))
            .kv(&format!("{arch}.expert_group_used_count"), Value::U32(1))
            .kv(&format!("{arch}.vocab_size"), Value::U32(vocab as u32));
        if let Some(ql) = q_lora {
            b = b.kv(&format!("{arch}.attention.q_lora_rank"), Value::U32(ql as u32));
        }
        if let Some(cl) = clamp_scalar {
            b = b.kv(&format!("{arch}.swiglu_clamp_exp"), Value::F32(cl));
        }
        let path =
            std::env::temp_dir().join(format!("tllm_ling_cfg_{}_{}_{}.gguf", std::process::id(), arch, n_blocks));
        std::fs::write(&path, b.build()).unwrap();
        let g = Gguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        g
    }

    #[test]
    fn ling_33_flash_config_and_arch_aliases() {
        for arch in ["bailingmoe3", "bailing_moe_v3", "bailing_moe_v3_vl", "bailingmoe3_vl"] {
            let g =
                build_ling_gguf(arch, 72, 1, 4, 8, 512, 8, 8, 20_000_000.0, 4096, 1280, 157184, Some(1536), Some(7.0));
            let cfg = LingConfig::from_gguf(&g).unwrap();
            assert_eq!(cfg.n_layers, 72);
            assert_eq!(cfg.n_nextn, 1);
            assert_eq!(cfg.n_dense, 4);
            assert_eq!(cfg.n_kda_layers(), 63);
            assert_eq!(cfg.n_mla_layers(), 9);
            assert_eq!(cfg.n_experts, 512);
            assert_eq!(cfg.top_k, 8);
            assert_eq!(cfg.rope_theta, 20_000_000.0);
            assert_eq!(cfg.hidden, 4096);
            assert_eq!(cfg.n_ff_exp, 1280);
            assert_eq!(cfg.vocab, 157184);
            assert_eq!(cfg.q_lora, 1536);
            assert_eq!(cfg.clamp_exp.len(), 73);
            assert_eq!(cfg.clamp_exp[71], 7.0);
        }
    }

    #[test]
    fn ling_32_air_config_compat() {
        let g = build_ling_gguf("bailingmoe3", 42, 0, 1, 6, 256, 8, 8, 6_000_000.0, 4096, 1536, 157184, None, None);
        let cfg = LingConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.n_layers, 42);
        assert_eq!(cfg.n_nextn, 0);
        assert_eq!(cfg.n_dense, 1);
        assert_eq!(cfg.n_kda_layers(), 35);
        assert_eq!(cfg.n_mla_layers(), 7);
        assert_eq!(cfg.n_experts, 256);
        assert_eq!(cfg.q_lora, 0);
    }

    #[test]
    fn ling_33_flash_real_metadata() {
        let arch = "bailingmoe3";
        let kv_per_layer: Vec<Value> = (0..72).map(|i| Value::U32(if (i + 1) % 8 == 0 { 1 } else { 0 })).collect();
        let clamp: Vec<Value> = (0..72).map(|i| Value::F32(if i < 64 { 0.0 } else { 10.0 })).collect();
        let b = tllm_gguf::write::Builder::new()
            .kv("general.architecture", Value::String(arch.into()))
            .kv("bailingmoe3.block_count", Value::U32(72))
            .kv("bailingmoe3.context_length", Value::U32(1_048_576))
            .kv("bailingmoe3.embedding_length", Value::U32(4096))
            .kv("bailingmoe3.feed_forward_length", Value::U32(10240))
            .kv("bailingmoe3.leading_dense_block_count", Value::U32(4))
            .kv("bailingmoe3.vocab_size", Value::U32(157184))
            .kv("bailingmoe3.attention.head_count", Value::U32(64))
            .kv("bailingmoe3.attention.head_count_kv", Value::Array(kv_per_layer))
            .kv("bailingmoe3.rope.freq_base", Value::F64(20_000_000.0))
            .kv("bailingmoe3.rope.dimension_count", Value::U32(64))
            .kv(
                "bailingmoe3.rope.dimension_sections",
                Value::Array([8u32, 12, 12, 0].into_iter().map(Value::U32).collect()),
            )
            .kv("bailingmoe3.attention.key_length", Value::U32(576))
            .kv("bailingmoe3.attention.value_length", Value::U32(128))
            .kv("bailingmoe3.attention.q_lora_rank", Value::U32(1536))
            .kv("bailingmoe3.attention.kv_lora_rank", Value::U32(512))
            .kv("bailingmoe3.attention.key_length_mla", Value::U32(192))
            .kv("bailingmoe3.attention.value_length_mla", Value::U32(128))
            .kv("bailingmoe3.ssm.conv_kernel", Value::U32(4))
            .kv("bailingmoe3.kda.head_dim", Value::U32(128))
            .kv("bailingmoe3.kda.safe_gate", Value::Bool(true))
            .kv("bailingmoe3.kda.gate_lower_bound", Value::F32(-5.0))
            .kv("bailingmoe3.attention.indexer.head_count", Value::U32(32))
            .kv("bailingmoe3.attention.indexer.key_length", Value::U32(128))
            .kv("bailingmoe3.attention.indexer.top_k", Value::U32(2048))
            .kv("bailingmoe3.attention.indexer.kpool", Value::U32(4))
            .kv("bailingmoe3.attention.indexer.kpool_select_tail", Value::Bool(true))
            .kv("bailingmoe3.expert_count", Value::U32(512))
            .kv("bailingmoe3.expert_used_count", Value::U32(8))
            .kv("bailingmoe3.expert_group_count", Value::U32(8))
            .kv("bailingmoe3.expert_group_used_count", Value::U32(4))
            .kv("bailingmoe3.expert_gating_func", Value::U32(2))
            .kv("bailingmoe3.expert_feed_forward_length", Value::U32(1280))
            .kv("bailingmoe3.expert_shared_feed_forward_length", Value::U32(1280))
            .kv("bailingmoe3.expert_shared_count", Value::U32(1))
            .kv("bailingmoe3.expert_weights_scale", Value::F32(2.5))
            .kv("bailingmoe3.expert_weights_norm", Value::Bool(true))
            .kv("bailingmoe3.swiglu_clamp_exp", Value::Array(clamp.clone()))
            .kv("bailingmoe3.swiglu_clamp_shexp", Value::Array(clamp));
        let path = std::env::temp_dir().join(format!("tllm_ling_33_real_{}.gguf", std::process::id()));
        std::fs::write(&path, b.build()).unwrap();
        let g = Gguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let cfg = LingConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.n_layers, 72);
        assert_eq!(cfg.n_nextn, 0);
        assert_eq!(cfg.hidden, 4096);
        assert_eq!(cfg.n_ff_dense, 10240);
        assert_eq!(cfg.n_dense, 4);
        assert_eq!(cfg.vocab, 157184);
        assert_eq!(cfg.n_heads, 64);
        assert_eq!(cfg.d_inner(), 8192);
        assert_eq!(cfg.n_kda_layers(), 63);
        assert_eq!(cfg.n_mla_layers(), 9);
        for l in 0..72 {
            assert_eq!(!cfg.recurrent[l], matches!(l, 7 | 15 | 23 | 31 | 39 | 47 | 55 | 63 | 71));
        }
        assert_eq!(cfg.kda_dim, 128);
        assert_eq!(cfg.d_conv, 4);
        assert!(cfg.safe_gate);
        assert_eq!(cfg.lower_bound, -5.0);
        assert_eq!(cfg.q_lora, 1536);
        assert_eq!(cfg.mla.kv_lora, 512);
        assert_eq!(cfg.mla.qk_nope, 128);
        assert_eq!(cfg.mla.qk_rope, 64);
        assert_eq!(cfg.mla.v_dim, 128);
        assert_eq!(cfg.mla.row(), 576);
        assert_eq!(cfg.mla.q_head(), 192);
        assert_eq!(cfg.mla.n_heads * cfg.mla.q_head(), 12288);
        assert!(cfg.mla.kernel_supported());
        assert_eq!(cfg.rope_theta, 20_000_000.0);
        assert_eq!(cfg.rope_sections, Some([8, 12, 12, 0]));
        assert_eq!(cfg.idx_heads, 32);
        assert_eq!(cfg.idx_dim, 128);
        assert_eq!(cfg.idx_top_k, 2048);
        assert_eq!(cfg.idx_kpool, 4);
        assert!(cfg.idx_kpool_select_tail);
        assert_eq!(cfg.n_experts, 512);
        assert_eq!(cfg.top_k, 8);
        assert_eq!(cfg.n_groups, 8);
        assert_eq!(cfg.groups_used, 4);
        assert_eq!(cfg.n_ff_exp, 1280);
        assert_eq!(cfg.n_ff_shared, 1280);
        assert_eq!(cfg.weights_scale, 2.5);
        assert!(cfg.norm_weights);
        assert_eq!(cfg.clamp_exp.len(), 72);
        assert_eq!(cfg.clamp_shared.len(), 72);
        assert!(cfg.clamp_exp[..64].iter().all(|&v| v == 0.0));
        assert!(cfg.clamp_exp[64..].iter().all(|&v| v == 10.0));
        assert!(cfg.clamp_shared[..64].iter().all(|&v| v == 0.0));
        assert!(cfg.clamp_shared[64..].iter().all(|&v| v == 10.0));
    }

    #[test]
    fn order_active_eids_and_ling_swiglu_and_hybrid_defaults() {
        let mut counts = vec![0usize; 16];
        // Resident hits: 2 (x1), 7 (x2).
        // Cold misses: 9 (x1, prev), 4 (x3), 5 (x1, not prev), 1 (x1, prev).
        let active = [9, 4, 2, 4, 7, 5, 4, 7, 1, 99];
        let prev = [1, 9];
        let ordered = order_active_eids_for_fetch(&active, &prev, 1024, |e| e == 2 || e == 7, &mut counts);
        assert_eq!(ordered, vec![2, 7, 4, 1, 9, 5]);
        assert!(counts.iter().all(|&c| c == 0));

        // Positive limit matches ling_swiglu_f32: min(silu(g), limit) * clamp(u, -limit, limit).
        let mut g = vec![10.0f32, -10.0, 2.0];
        let u = vec![5.0f32, -5.0, 1.5];
        let limit = 3.0f32;
        ling_cpu_swiglu_inplace(&mut g, &u, limit);
        let silu = |x: f32| x / (1.0 + (-x).exp());
        assert!((g[0] - silu(10.0).min(limit) * limit).abs() < 1e-6);
        assert!((g[1] - silu(-10.0).min(limit) * -limit).abs() < 1e-6);
        assert!((g[2] - silu(2.0).min(limit) * 1.5).abs() < 1e-6);

        // Negative limit delegates to DeepSeek pre-SiLU clamp mode.
        let mut gd = vec![10.0f32];
        ling_cpu_swiglu_inplace(&mut gd, &[5.0], -3.0);
        assert!((gd[0] - silu(3.0) * 3.0).abs() < 1e-6);

        // Unclamped mode (limit == 0).
        let mut gu = vec![2.5f32];
        ling_cpu_swiglu_inplace(&mut gu, &[-4.0], 0.0);
        assert!((gu[0] - silu(2.5) * -4.0).abs() < 1e-6);

        // While gpu_only=true, HybridShareController preserves default policy values.
        let hybrid = HybridShareController::new(24.0, 1.0, true);
        let mut policy = TieredSlotPolicy::default();
        hybrid.apply_to_policy(&mut policy);
        assert!(policy.gpu_only);
        assert_eq!(policy.decay, TieredSlotPolicy::default().decay);
        assert_eq!(policy.margin, TieredSlotPolicy::default().margin);
        assert_eq!(dynamic_eviction_params(0.0, 24.0), (0.0, 0.70));
    }

    #[test]
    fn ling_q8_moe_excludes_iq1_m() {
        assert!(supports_ling_q8_moe(GgmlType::IQ2XXS));
        assert!(supports_ling_q8_moe(GgmlType::IQ3XXS));
        assert!(supports_ling_q8_moe(GgmlType::IQ3S));
        assert!(supports_ling_q8_moe(GgmlType::IQ2S));
        assert!(!supports_ling_q8_moe(GgmlType::IQ1M));
        assert!(!supports_ling_q8_moe(GgmlType::IQ1S));
        assert!(!supports_ling_q8_moe(GgmlType::Q4K));
    }

    #[test]
    fn ling_config_rejects_bad_arch_or_nextn() {
        let bad_arch = build_ling_gguf("llama", 4, 0, 1, 2, 32, 2, 1, 10_000.0, 256, 256, 1024, None, None);
        assert!(LingConfig::from_gguf(&bad_arch).is_err());

        let bad_nextn = build_ling_gguf("bailingmoe3", 0, 2, 0, 1, 32, 2, 1, 10_000.0, 256, 256, 1024, None, None);
        assert!(LingConfig::from_gguf(&bad_nextn).is_err());
    }

    /// `TLLM_LING_PEERS=1,2`: extra GPUs for a layer split.
    fn test_peers() -> Vec<usize> {
        std::env::var("TLLM_LING_PEERS")
            .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
            .unwrap_or_default()
    }

    fn log_softmax_top(l: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = l.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln() as f32 + mx;
        let mut idx: Vec<usize> = (0..l.len()).collect();
        idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        idx.into_iter().take(k).map(|i| (i, l[i] - lse)).collect()
    }

    fn item(seq: u64, tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
        ForwardItem { seq, tokens, start_pos, block_table: vec![], need_logits: true, embed_overrides: vec![] }
    }

    /// `TLLM_LING_GGUF=<file> TLLM_LING_TOKENS=1,2,3 [TLLM_LING_GEN=16] cargo test --release -p tllm-cuda --lib
    /// ling::tests::dump_logits -- --ignored --nocapture`: prints the top-20 log-probs of the prompt's last position and
    /// then greedy-decodes `TLLM_LING_GEN` tokens (token ids), for comparison with llama.cpp.
    #[test]
    #[ignore = "needs a GPU and a Ling GGUF (TLLM_LING_GGUF)"]
    fn dump_logits() {
        let Ok(path) = std::env::var("TLLM_LING_GGUF") else { return };
        let toks: Vec<u32> = std::env::var("TLLM_LING_TOKENS")
            .expect("TLLM_LING_TOKENS")
            .split(',')
            .map(|t| t.trim().parse().unwrap())
            .collect();
        let n_gen: usize = std::env::var("TLLM_LING_GEN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let g = Gguf::open(&path).unwrap();
        let cfg = LingConfig::from_gguf(&g).unwrap();
        let mut be = LingBackend::load(
            &path,
            cfg,
            LingLoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 1 << 30,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 4096,
                max_rows: 512,
                peers: test_peers(),
            },
        )
        .unwrap();
        eprintln!("expert split (resident, host): {:?}", be.expert_split);
        let t0 = std::time::Instant::now();
        let logits = be.forward(&[item(1, toks.clone(), 0)]).unwrap().remove(0);
        eprintln!("prefill {} tokens in {:.3}s", toks.len(), t0.elapsed().as_secs_f32());
        for (i, lp) in log_softmax_top(&logits, 20) {
            eprintln!("TOP {i} {lp:.4}");
        }
        let mut cur = log_softmax_top(&logits, 1)[0].0 as u32;
        let mut gen = vec![cur];
        be.prof_report();
        let t1 = std::time::Instant::now();
        for i in 0..n_gen {
            let l = be.forward(&[item(1, vec![cur], toks.len() + i)]).unwrap().remove(0);
            cur = log_softmax_top(&l, 1)[0].0 as u32;
            gen.push(cur);
        }
        if n_gen > 0 {
            eprintln!("decode {:.2} tok/s", n_gen as f32 / t1.elapsed().as_secs_f32());
            be.prof_report();
        }
        eprintln!("GEN {gen:?}");
    }

    /// `TLLM_LING_GGUF=<file> TLLM_LING_TOKENS=1,2,3 cargo test --release -p tllm-cuda --lib
    /// ling::tests::kda_state_reuse -- --ignored --nocapture`: a recycled sequence state must behave like a fresh one.
    /// Runs prompt A, releases it, runs a different prompt B on the recycled state (A's state would leak into B), then
    /// runs A again on yet another recycled state: A's logits must be bit-identical both times.
    #[test]
    #[ignore = "needs a GPU and a Ling GGUF (TLLM_LING_GGUF)"]
    fn kda_state_reuse() {
        let Ok(path) = std::env::var("TLLM_LING_GGUF") else { return };
        let a: Vec<u32> = std::env::var("TLLM_LING_TOKENS")
            .expect("TLLM_LING_TOKENS")
            .split(',')
            .map(|t| t.trim().parse().unwrap())
            .collect();
        let b: Vec<u32> = a.iter().rev().map(|t| t.wrapping_add(7)).collect();
        let g = Gguf::open(&path).unwrap();
        let cfg = LingConfig::from_gguf(&g).unwrap();
        let mut be = LingBackend::load(
            &path,
            cfg,
            LingLoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 1 << 30,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 4096,
                max_rows: 512,
                peers: test_peers(),
            },
        )
        .unwrap();
        let first = be.forward(&[item(1, a.clone(), 0)]).unwrap().remove(0);
        be.release(1);
        let _ = be.forward(&[item(2, b, 0)]).unwrap();
        be.release(2);
        assert!(!be.free_states.is_empty(), "released KDA states must be recycled");
        let again = be.forward(&[item(3, a, 0)]).unwrap().remove(0);
        assert_eq!(first, again, "logits differ after the KDA state was recycled");
    }

    /// `TLLM_LING_GGUF=<file> TLLM_LING_TOKENS=<prompt> [TLLM_LING_BENCH_B=1] [TLLM_LING_GEN=64]
    /// [TLLM_LING_BENCH_PP=0]`: device-greedy throughput (the serving path): optional `PP`-token prefill, then `B`
    /// sequences decoded together for `GEN` steps.
    #[test]
    #[ignore = "needs a GPU and a Ling GGUF (TLLM_LING_GGUF)"]
    fn bench_greedy() {
        let Ok(path) = std::env::var("TLLM_LING_GGUF") else { return };
        let toks: Vec<u32> = std::env::var("TLLM_LING_TOKENS")
            .expect("TLLM_LING_TOKENS")
            .split(',')
            .map(|t| t.trim().parse().unwrap())
            .collect();
        let env_n = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (b, n_gen, pp) =
            (env_n("TLLM_LING_BENCH_B", 1), env_n("TLLM_LING_GEN", 64), env_n("TLLM_LING_BENCH_PP", 0));
        let g = Gguf::open(&path).unwrap();
        let cfg = LingConfig::from_gguf(&g).unwrap();
        let mut be = LingBackend::load(
            &path,
            cfg,
            LingLoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 2 << 30,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: pp.max(4096) + n_gen + 64,
                max_rows: 2048,
                peers: test_peers(),
            },
        )
        .unwrap();
        eprintln!("expert split (resident, host): {:?}", be.expert_split);
        for il in [0usize, 5, 6, 40] {
            let l = &be.layers[il];
            let mut d = String::new();
            match &l.mix {
                Mix::Kda(w) => {
                    for (n, q) in [
                        ("q", &w.q),
                        ("k", &w.k),
                        ("v", &w.v),
                        ("f_a", &w.f_a),
                        ("g_a", &w.g_a),
                        ("beta", &w.beta),
                        ("out", &w.out),
                    ] {
                        d += &format!(" {n}={:?}[{}x{}]", q.ty, q.n_out, q.n_in);
                    }
                }
                Mix::Mla(w) => {
                    for (n, q) in [("kv_a", &w.kv_a), ("gate", &w.gate), ("out", &w.out)] {
                        d += &format!(" {n}={:?}[{}x{}]", q.ty, q.n_out, q.n_in);
                    }
                }
            }
            match &l.ffn {
                Ffn::Dense { gate, up, down } => d += &format!(" ffn dense {:?}/{:?}/{:?}", gate.ty, up.ty, down.ty),
                Ffn::Moe(m) => {
                    let (gt, ut, dt) = m.experts.tys();
                    d += &format!(
                        " router={:?} sh={:?}/{:?}/{:?} exp={:?}/{:?}/{:?}",
                        m.router.ty, m.sh_gate.ty, m.sh_up.ty, m.sh_down.ty, gt, ut, dt
                    )
                }
                Ffn::Pending => {}
            }
            eprintln!("LAYER {il}:{d}");
        }
        eprintln!("HEAD lm_head={:?}", be.lm_head.as_ref().map(|h| h.ty));
        let greedy = |outs: Vec<Out>| -> Vec<u32> {
            outs.into_iter()
                .map(|o| match o {
                    Out::Greedy(i) => i,
                    _ => panic!("expected greedy"),
                })
                .collect()
        };
        if pp > 0 {
            let long: Vec<u32> = (0..pp).map(|i| toks[i % toks.len()]).collect();
            let it = [item(100, long, 0)];
            let t = std::time::Instant::now();
            be.forward_wanted(&it, &[Want::Greedy]).unwrap();
            let dt = t.elapsed().as_secs_f32();
            eprintln!("PP {pp} tokens in {dt:.3}s = {:.0} tok/s", pp as f32 / dt);
            be.release(100);
        }
        let items: Vec<ForwardItem> = (0..b as u64).map(|i| item(i + 1, toks.clone(), 0)).collect();
        let wants = vec![Want::Greedy; b];
        let t = std::time::Instant::now();
        let mut cur = greedy(be.forward_wanted(&items, &wants).unwrap());
        eprintln!("prefill {b}x{} in {:.3}s", toks.len(), t.elapsed().as_secs_f32());
        let mut first = vec![];
        let t1 = std::time::Instant::now();
        for i in 0..n_gen {
            let its: Vec<ForwardItem> =
                cur.iter().enumerate().map(|(k, &c)| item(k as u64 + 1, vec![c], toks.len() + i)).collect();
            cur = greedy(be.forward_wanted(&its, &wants).unwrap());
            if first.len() < 16 {
                first.push(cur[0]);
            }
        }
        let dt = t1.elapsed().as_secs_f32();
        eprintln!(
            "DECODE B={b}: {:.1} tok/s aggregate, {:.1} tok/s per seq",
            (b * n_gen) as f32 / dt,
            n_gen as f32 / dt
        );
        eprintln!("GEN0 {first:?}");
        be.prof_report();
    }

    /// `TLLM_LING_GGUF=<file> [TLLM_LING_MOE_ROWS=2048]`: times one MoE layer (router + experts + shared) in isolation.
    #[test]
    #[ignore = "needs a GPU and a Ling GGUF (TLLM_LING_GGUF)"]
    fn bench_moe() {
        let Ok(path) = std::env::var("TLLM_LING_GGUF") else { return };
        let rows: usize = std::env::var("TLLM_LING_MOE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
        let g = Gguf::open(&path).unwrap();
        let cfg = LingConfig::from_gguf(&g).unwrap();
        let be = LingBackend::load(
            &path,
            cfg,
            LingLoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 1 << 30,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 4096,
                max_rows: 2048,
                peers: test_peers(),
            },
        )
        .unwrap();
        let mut sc = be.sc.borrow_mut().take().unwrap();
        let h = be.cfg.hidden;
        let xs: Vec<f32> = (0..rows * h).map(|i| ((i as f32) * 0.37).sin() + ((i / h) as f32 * 0.11).cos()).collect();
        be.s.memcpy_htod(&xs, &mut sc.xn.slice_mut(0..rows * h)).unwrap();
        let layer = &be.layers[be.cfg.n_dense];
        for (name, skip) in
            [("all", ""), ("no-moe", "moe"), ("sched", "g_sched"), ("sched+down", "g_up"), ("sched+up", "g_down")]
        {
            *be.skip.borrow_mut() = skip.to_string();
            if skip.is_empty() {
                be.run_ffn(&mut sc, layer, rows, be.cfg.n_dense).unwrap();
            }
            be.s.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..5 {
                be.run_ffn(&mut sc, layer, rows, be.cfg.n_dense).unwrap();
            }
            be.s.synchronize().unwrap();
            eprintln!("MOE rows={rows} {name}: {:.3} ms/layer", t.elapsed().as_secs_f64() * 200.0);
        }
        // graph-replayed (launch overhead free): 10 layers per graph
        for (name, skip) in [
            ("all", ""),
            ("no-moe", "moe"),
            ("up-only", "p_down,p_comb"),
            ("down-only", "p_up,p_comb"),
            ("comb-only", "p_up,p_down"),
            ("route-only", "moe,shared"),
        ] {
            *be.skip.borrow_mut() = skip.to_string();
            be.s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).unwrap();
            for _ in 0..10 {
                be.run_ffn(&mut sc, layer, rows, be.cfg.n_dense).unwrap();
            }
            let g = be.s.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().unwrap();
            g.upload().unwrap();
            g.launch().unwrap();
            be.s.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..20 {
                g.launch().unwrap();
            }
            be.s.synchronize().unwrap();
            eprintln!("GMOE rows={rows} {name}: {:.1} us/layer", t.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
    }
}
