//! MiniMax-M3.1-Flash (`minimax-m3`, `minimax_m3`, `minimax_m3_flash`, `minimax-m3-flash`) CUDA backend.
//!
//! Architecture (`Arch::MiniMaxM3`, 428B total / 23B active, `unsloth/MiniMax-M3.1-Flash-GGUF`):
//! - **60 transformer layers**, all using **MSA (MiniMax Sparse Attention)**: GQA (`head_count` /
//!   `head_count_kv`, `key_length`) with sparse indexer gating via `attention.indexer.top_k`
//!   (scaled by `attention.indexer.block_size` when `> 1`), `attention.indexer.local_blocks`,
//!   `attention.indexer.key_length`, and optional `attention.indexer.types` (bool array; defaults
//!   to all layers enabled when `top_k > 0 && key_length > 0`).
//! - **3 leading dense FFN layers + 57 MoE layers** (128 routed experts, top-4 + 1 shared expert).
//! - Native GGUF quants (including 1-bit `Q1_0`/`IQ1_S`/`IQ1_M`, 2-bit `Q2_0`/`IQ2_*`, `Q3_K`,
//!   `Q4_K`, `Q5_0`, `Q8_0`, `NVFP4`, etc.) all route through
//!   [`crate::w4_marlin::W4MarlinKernels::supports_i8_moe`] + [`UnifiedMoeLayer`]:
//!   - `Resident`: single-copy GPU-resident `TLLM-INT8` directly from GGUF (`launch_m1` at `M=1`,
//!     `launch_grouped` at `M>=2`).
//!   - `Tiered`: zero-copy sharded page-locked host RAM (`PinnedPlane::zeros((hi - lo) * b)`) via
//!     [`UnifiedI8Matrix::from_tiered_pinned_sharded`] + bounded VRAM slot pool and wave splitting.
//! - Multi-GPU EP/TP via [`TpGroup`] (`std::thread::scope` parallel rank loading with
//!   `cuCtxSetCurrent`), zero env vars required for automatic `Resident` ↔ `Tiered` placement.
//! - When `world > 1` divides both `head_count` and every layer's `head_count_kv`, attention Q/K/V/O
//!   are head-sharded (column-parallel Q/K/V, row-parallel O + `all_reduce_sum`), shrinking KV
//!   cache by `1/world` per GPU. Otherwise attention runs replicated. Routed MoE experts are always
//!   EP-sharded `[e_lo, e_hi)` with the shared expert on rank 0 and one `all_reduce_sum` per MoE
//!   layer.
//!
//! Real-GGUF tensor-name assumptions to verify on first download of `unsloth/MiniMax-M3.1-Flash-GGUF`:
//! - Global: `token_embd.weight`, `output_norm.weight`, optional `output.weight` (tied fallback).
//! - Attention: `blk.{il}.attn_norm.weight`, `attn_q.weight`, `attn_k.weight`, `attn_v.weight`,
//!   `attn_output.weight`, optional `attn_q_norm.weight` / `attn_k_norm.weight` (`(head_dim,)` F32).
//! - Sparse indexer (when `attention.indexer.types[il]` is true):
//!   - `indexer.q_proj.weight` (F32, `(hidden, idx_heads * idx_dim)`)
//!     (fallback: `indexer.attn_q.weight` / `indexer.attn_q_b.weight` / `attn_indexer_q.weight`)
//!   - `indexer.k_proj.weight` (F32, `(hidden, idx_dim)`)
//!     (fallback: `indexer.attn_k.weight` / `attn_indexer_k.weight`)
//!   - optional `indexer.q_norm.weight` / `attn_indexer_q_norm.weight` (`(idx_dim,)` F32)
//!   - optional `indexer.k_norm.weight` / `attn_indexer_k_norm.weight` (`(idx_dim,)` F32)
//!   - optional `indexer.proj.weight` / `indexer.wk_proj.weight` / `attn_indexer_proj.weight`
//!     (absent on `MiniMax-M3.1-Flash-UD-IQ1_M`: defaults to uniform `1.0` head weights)
//!
//!   If a GGUF omits indexer tensors on an indexer-flagged layer, that layer logs once and runs
//!   dense paged attention.
//! - FFN/MoE: `blk.{il}.ffn_norm.weight`; dense `ffn_{gate,up,down}.weight`; MoE
//!   `ffn_gate_inp.weight`, optional `exp_probs_b.bias` / `ffn_gate_inp.bias`,
//!   `ffn_{gate,up,down}_exps.weight` (supports mixed per-matrix quants, e.g. `IQ1_M`/`IQ2_XXS`
//!   gate/up with `IQ3_XXS` down), optional `ffn_{gate,up,down}_shexp.weight`.
//! - RoPE layout: assumes NEOX (`rope_neox = true`); verify `rope.dimension_count` and
//!   `rope.freq_base` against the downloaded GGUF.
//! - Router gating: `expert_gating_func == 1` => softmax, `2` => sigmoid; if omitted, defaults to
//!   sigmoid when router bias exists else softmax (with score-space bias, `bias_on_logits = false`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::sys as cu;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::dflash::PinnedHostD2h;
use crate::moe_cpu_avx2::{act_quant_q8_k, cpu_moe_batch_native, BlockQ8K, CpuActivation, CpuMoeNativeJob, QK_K};
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{rope_neox_tables_range, rope_tables, Kernels, KERNELS_PTX, KERNELS_PTX_SM80};
use crate::quant::{load_f32_vec, load_opt_f32_vec, upload_padded, IsqMode, QuantWeight};
use crate::tp::TpGroup;
use crate::unified_moe::{
    dynamic_eviction_params, moe_cpu_threads, moe_hybrid_for_residency, moe_native_h2d_enabled, order_misses_for_fetch,
    probe_link_once, BusShareTuner, HybridShareController, MissFetchCandidate, PinnedPlane, SlotPlan, SlotTracker,
    TieredScratchArena, TieredSlotPolicy, UnifiedI8Matrix, UnifiedMoeLayer, DEFAULT_PREFETCH_LEAD_TICKS,
};
use crate::w4_marlin::{CanonicalLinear, I8MoeKernels, I8tcKind, W4MarlinKernels};

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MiniMaxM3Config {
    pub hidden: usize,
    /// Trunk layers (excludes `nextn_predict_layers`).
    pub n_layers: usize,
    pub n_nextn: usize,
    pub vocab: usize,
    pub max_context: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub rope_dim: usize,
    pub rope_neox: bool,
    // Attention (MSA)
    pub n_heads: usize,
    pub kv_heads: Vec<usize>,
    pub head_dim: usize,
    pub idx_top_k: usize,
    pub idx_block_size: usize,
    pub idx_local_blocks: usize,
    pub idx_dim: usize,
    pub idx_heads: usize,
    pub indexer_types: Vec<bool>,
    // FFN / MoE
    pub n_leading_dense: usize,
    pub ffn_dense_len: Vec<usize>,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_shared: usize,
    pub expert_ff_len: Vec<usize>,
    pub shared_ff_len: usize,
    pub is_moe_layer: Vec<bool>,
    pub use_sigmoid: bool,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub swiglu_alpha: f32,
    pub swiglu_clamp: f32,
}

fn arr_u64(g: &Gguf, k: &str, n: usize) -> Vec<u64> {
    match g.arch_key(k) {
        Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
        Some(v) => vec![v.as_u64().unwrap_or(0); n],
        None => vec![0; n],
    }
}

fn first_nonzero_u64(g: &Gguf, k: &str) -> Option<u64> {
    match g.arch_key(k) {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0),
        Some(v) => v.as_u64(),
        None => None,
    }
}

fn first_f64(g: &Gguf, k: &str) -> Option<f64> {
    match g.arch_key(k) {
        Some(Value::Array(a)) => a.first().and_then(Value::as_f64),
        Some(v) => v.as_f64(),
        None => None,
    }
}

impl MiniMaxM3Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(
            matches!(
                arch.to_ascii_lowercase().as_str(),
                "minimax-m3" | "minimax_m3" | "minimax_m3_flash" | "minimax-m3-flash"
            ),
            "not a MiniMax-M3 GGUF (architecture {arch:?})"
        );
        let gu = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let gf = |k: &str| g.arch_key(k).and_then(Value::as_f64);

        let block_count = gu("block_count").context("minimax-m3: missing block_count")? as usize;
        let n_nextn = gu("nextn_predict_layers").unwrap_or(0) as usize;
        ensure!(
            block_count > n_nextn,
            "minimax-m3: block_count ({block_count}) must exceed nextn_predict_layers ({n_nextn})"
        );
        let n_layers = block_count - n_nextn;
        let hidden = gu("embedding_length").context("minimax-m3: missing embedding_length")? as usize;
        let vocab = gu("vocab_size")
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64))
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .context("minimax-m3: missing vocab_size")? as usize;

        let n_heads =
            first_nonzero_u64(g, "attention.head_count").context("minimax-m3: missing attention.head_count")? as usize;
        let head_dim = gu("attention.key_length")
            .or_else(|| hidden.checked_div(n_heads).map(|v| v as u64))
            .context("minimax-m3: missing attention.key_length")? as usize;
        if let Some(vd) = gu("attention.value_length") {
            ensure!(vd as usize == head_dim, "minimax-m3: K/V head_dim mismatch ({head_dim} != {vd})");
        }
        let mut kv_heads: Vec<usize> = arr_u64(g, "attention.head_count_kv", n_layers)
            .into_iter()
            .take(n_layers)
            .map(|v| if v == 0 { n_heads } else { v as usize })
            .collect();
        kv_heads.resize(n_layers, n_heads);

        let max_context = gu("context_length").unwrap_or(1_048_576) as usize;
        let raw_idx_top_k = gu("attention.indexer.top_k").unwrap_or(0) as usize;
        let idx_block_size = gu("attention.indexer.block_size").unwrap_or(1).max(1) as usize;
        let idx_local_blocks = gu("attention.indexer.local_blocks").unwrap_or(0) as usize;
        // Real Unsloth MiniMax-M3.1-Flash GGUFs encode `attention.indexer.top_k` in blocks
        // (e.g. top_k=16, block_size=128 -> 2048 tokens) rather than raw tokens.
        let idx_top_k = if idx_block_size > 1 {
            let eff = raw_idx_top_k.saturating_mul(idx_block_size);
            if max_context > 0 {
                eff.min(max_context)
            } else {
                eff
            }
        } else {
            raw_idx_top_k
        };
        let idx_dim = gu("attention.indexer.key_length").unwrap_or(0) as usize;
        let idx_heads = gu("attention.indexer.head_count").unwrap_or(1).max(1) as usize;
        let indexer_types: Vec<bool> = match g.arch_key("attention.indexer.types") {
            Some(Value::Array(a)) => {
                (0..n_layers).map(|i| a.get(i).and_then(Value::as_bool).unwrap_or(false)).collect()
            }
            _ => vec![idx_top_k > 0 && idx_dim > 0; n_layers],
        };

        let rope_dim = gu("rope.dimension_count").unwrap_or(head_dim as u64) as usize;
        let rope_theta = gf("rope.freq_base").unwrap_or(1_000_000.0);
        let rope_neox = g.arch_key("rope.neox").and_then(Value::as_bool).unwrap_or(true);

        let n_leading_dense = gu("leading_dense_block_count").unwrap_or(0) as usize;
        let mut ffn_dense_len: Vec<usize> =
            arr_u64(g, "feed_forward_length", n_layers).into_iter().take(n_layers).map(|v| v as usize).collect();
        ffn_dense_len.resize(n_layers, 0);

        let n_experts = gu("expert_count").unwrap_or(0) as usize;
        let top_k = first_nonzero_u64(g, "expert_used_count").unwrap_or(0) as usize;
        let n_shared = gu("expert_shared_count").unwrap_or(0) as usize;
        let mut expert_ff_len: Vec<usize> =
            arr_u64(g, "expert_feed_forward_length", n_layers).into_iter().take(n_layers).map(|v| v as usize).collect();
        expert_ff_len.resize(n_layers, 0);
        let first_exp_ff = expert_ff_len.iter().copied().find(|&x| x > 0).unwrap_or(0);
        let shared_ff_len = gu("expert_shared_feed_forward_length").map(|v| v as usize).unwrap_or(first_exp_ff);

        let is_moe_layer: Vec<bool> =
            (0..n_layers).map(|i| i >= n_leading_dense && n_experts > 0 && expert_ff_len[i] > 0).collect();
        let has_any_moe = is_moe_layer.iter().any(|&m| m);
        let has_any_bias = (0..n_layers).any(|i| {
            g.has_tensor(&format!("blk.{i}.exp_probs_b.bias")) || g.has_tensor(&format!("blk.{i}.ffn_gate_inp.bias"))
        });
        let use_sigmoid = match gu("expert_gating_func") {
            Some(1) => false,
            Some(2) => true,
            _ => has_any_bias || has_any_moe,
        };
        let swiglu_alpha = first_f64(g, "swiglu_alpha").or_else(|| gf("ffn_swiglu_alpha")).unwrap_or(1.702) as f32;
        let swiglu_clamp = first_f64(g, "swiglu_clamp")
            .or_else(|| first_f64(g, "swiglu_limit"))
            .or_else(|| first_f64(g, "swiglu_clamp_exp"))
            .or_else(|| gf("ffn_clamp_threshold"))
            .unwrap_or(7.0) as f32;

        let cfg = Self {
            hidden,
            n_layers,
            n_nextn,
            vocab,
            max_context,
            eps: gf("attention.layer_norm_rms_epsilon").or_else(|| gf("attention.layer_norm_epsilon")).unwrap_or(1e-6)
                as f32,
            rope_theta,
            rope_dim,
            rope_neox,
            n_heads,
            kv_heads,
            head_dim,
            idx_top_k,
            idx_block_size,
            idx_local_blocks,
            idx_dim,
            idx_heads,
            indexer_types,
            n_leading_dense,
            ffn_dense_len,
            n_experts,
            top_k,
            n_shared,
            expert_ff_len,
            shared_ff_len,
            is_moe_layer,
            use_sigmoid,
            norm_weights: g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true),
            weights_scale: gf("expert_weights_scale").unwrap_or(1.0) as f32,
            swiglu_alpha,
            swiglu_clamp,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.n_layers > 0 && self.hidden > 0 && self.vocab > 0, "minimax-m3: empty config");
        ensure!(self.n_heads > 0 && self.head_dim > 0, "minimax-m3: invalid head geometry");
        ensure!(
            self.rope_dim > 0 && self.rope_dim <= self.head_dim && self.rope_dim.is_multiple_of(2),
            "minimax-m3: invalid rope_dim {} for head_dim {}",
            self.rope_dim,
            self.head_dim
        );
        for (il, &kvh) in self.kv_heads.iter().enumerate() {
            ensure!(
                kvh > 0 && self.n_heads.is_multiple_of(kvh),
                "minimax-m3: layer {il} head_count {} not divisible by head_count_kv {kvh}",
                self.n_heads
            );
        }
        if self.is_moe_layer.iter().any(|&m| m) {
            ensure!(
                self.n_experts > 0 && self.top_k > 0 && self.top_k <= self.n_experts && self.top_k <= 32,
                "minimax-m3: invalid MoE config (experts={}, top_k={})",
                self.n_experts,
                self.top_k
            );
        }
        Ok(())
    }

    #[inline]
    pub fn has_indexer(&self, il: usize) -> bool {
        self.idx_top_k > 0 && self.idx_dim > 0 && self.indexer_types.get(il).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_moe(&self, il: usize) -> bool {
        self.is_moe_layer.get(il).copied().unwrap_or(false)
    }

    #[inline]
    pub fn n_dense_layers(&self) -> usize {
        self.is_moe_layer.iter().filter(|&&m| !m).count()
    }

    #[inline]
    pub fn n_moe_layers(&self) -> usize {
        self.is_moe_layer.iter().filter(|&&m| m).count()
    }

    #[inline]
    pub fn n_indexer_layers(&self) -> usize {
        (0..self.n_layers).filter(|&i| self.has_indexer(i)).count()
    }

    #[inline]
    pub fn max_kv_heads(&self) -> usize {
        self.kv_heads.iter().copied().max().unwrap_or(1).max(1)
    }

    #[inline]
    pub fn max_dense_ff(&self) -> usize {
        self.ffn_dense_len.iter().copied().max().unwrap_or(0)
    }

    #[inline]
    pub fn max_expert_ff(&self) -> usize {
        self.expert_ff_len.iter().copied().max().unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------------------------
// Auxiliary PTX kernels (reused from ling_k.rs — zero new PTX needed)
// ---------------------------------------------------------------------------------------------

/// Inline PTX for `ggml_swiglu_oai(gate, up, alpha, limit)` (`LLM_FFN_SWIGLU_OAI` /
/// `LLM_FFN_SWIGLU_OAI_MOE` in llama.cpp PR #24523):
/// ```text
/// g   = (limit > 0) ? min(gate, limit) : gate
/// u   = (limit > 0) ? clamp(up, -limit, limit) : up
/// out = (g * sigmoid(alpha * g)) * (u + 1.0)
/// ```
/// Strictly elementwise so `out` may alias `gate` in-place.
const MINIMAX_SWIGLU_OAI_PTX: &str = r#"
.version 7.0
.target sm_75
.address_size 64

.visible .entry minimax_swiglu_oai_f32(
	.param .u64 p_out,
	.param .u64 p_gate,
	.param .u64 p_up,
	.param .u32 p_n,
	.param .f32 p_alpha,
	.param .f32 p_limit
)
{
	.reg .pred %p<2>;
	.reg .u32 %r<5>;
	.reg .u64 %rd<7>;
	.reg .f32 %f<13>;

	mov.u32 %r0, %ctaid.x;
	mov.u32 %r1, %ntid.x;
	mov.u32 %r2, %tid.x;
	mad.lo.u32 %r3, %r0, %r1, %r2;
	ld.param.u32 %r4, [p_n];
	setp.ge.u32 %p0, %r3, %r4;
	@%p0 bra DONE;

	ld.param.u64 %rd0, [p_out];
	ld.param.u64 %rd1, [p_gate];
	ld.param.u64 %rd2, [p_up];
	cvta.to.global.u64 %rd0, %rd0;
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	ld.param.f32 %f0, [p_alpha];
	ld.param.f32 %f1, [p_limit];

	mul.wide.u32 %rd3, %r3, 4;
	add.u64 %rd4, %rd0, %rd3;
	add.u64 %rd5, %rd1, %rd3;
	add.u64 %rd6, %rd2, %rd3;

	ld.global.f32 %f2, [%rd5];
	ld.global.f32 %f3, [%rd6];

	setp.gt.f32 %p1, %f1, 0f00000000;
	@!%p1 bra SKIP_CLAMP;
	min.f32 %f2, %f2, %f1;
	neg.f32 %f4, %f1;
	max.f32 %f3, %f3, %f4;
	min.f32 %f3, %f3, %f1;
SKIP_CLAMP:
	neg.f32 %f5, %f0;
	mul.f32 %f6, %f5, %f2;
	mul.f32 %f7, %f6, 0f3FB8AA3B;
	ex2.approx.ftz.f32 %f8, %f7;
	add.f32 %f9, %f8, 0f3F800000;
	rcp.rn.f32 %f10, %f9;
	mul.f32 %f11, %f2, %f10;
	add.f32 %f12, %f3, 0f3F800000;
	mul.f32 %f12, %f11, %f12;
	st.global.f32 [%rd4], %f12;
DONE:
	ret;
}
"#;

struct MmKernels {
    swiglu_oai: CudaFunction,
    moe_up: CudaFunction,
    moe_down: CudaFunction,
    moe_up_q8: CudaFunction,
    moe_down_q8: CudaFunction,
    moe_sched: CudaFunction,
    moe_combine: CudaFunction,
    moe_gemm: Option<CudaFunction>,
}

impl MmKernels {
    fn load(s: &Arc<CudaStream>, cc: ComputeCap) -> Result<Self> {
        let src = if cc.major >= 8 { KERNELS_PTX_SM80 } else { KERNELS_PTX };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load MiniMax-M3 PTX")?;
        let oai_mod = s
            .context()
            .load_module(Ptx::from_src(MINIMAX_SWIGLU_OAI_PTX))
            .context("JIT-load MiniMax-M3 swiglu_oai inline PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!("kernel `{n}` missing from embedded PTX: regenerate with `crates/tllm-kernels/build-ptx.sh`")
            })
        };
        Ok(Self {
            swiglu_oai: oai_mod.load_function("minimax_swiglu_oai_f32").context("load minimax_swiglu_oai_f32")?,
            moe_up: f("ling_moe_up_f32")?,
            moe_down: f("ling_moe_down_f32")?,
            moe_up_q8: f("ling_moe_up_q8_f32")?,
            moe_down_q8: f("ling_moe_down_q8_f32")?,
            moe_sched: f("ling_moe_sched_f32")?,
            moe_combine: f("ling_moe_combine_f32")?,
            moe_gemm: module.load_function("ling_moe_gemm_f32").ok(),
        })
    }
}

#[inline]
fn cfg1(grid: (u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

/// Rows from which raw-fallback MoE uses the grouped tensor-core GEMM instead of per-pair GEMVs.
const GROUPED_MIN_ROWS: usize = 12;

/// Bind `ctx` to the current OS thread (required before CUDA/pinned-RAM ops across multi-GPU ranks).
#[inline]
fn bind_ctx(ctx: &Arc<CudaContext>, gi: usize) -> Result<()> {
    // SAFETY: driver call binds a live CUDA context owned by `TpGroup` to the calling thread.
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver FFI, thread context binding
    let rc = unsafe { cu::cuCtxSetCurrent(ctx.cu_ctx()) };
    ensure!(rc == cu::CUresult::CUDA_SUCCESS, "minimax-m3: cuCtxSetCurrent failed for rank {gi}: {rc:?}");
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Weight helpers & UnifiedMoeLayer loaders (mirrors dsv4.rs / nemotron_h.rs)
// ---------------------------------------------------------------------------------------------

fn first_tensor_name<'a>(g: &Gguf, candidates: &[&'a str]) -> Option<&'a str> {
    candidates.iter().copied().find(|n| g.has_tensor(n))
}

fn load_w(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    QuantWeight::load_2d(g, s, name, IsqMode::None).with_context(|| format!("minimax-m3: loading {name}"))
}

fn load_vec(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<CudaSlice<f32>> {
    Ok(load_f32_vec(g, s, name).with_context(|| format!("minimax-m3: loading {name}"))?.0)
}

fn canon_repack_bytes(w: &QuantWeight) -> usize {
    if !w.n_in.is_multiple_of(32) {
        return 0;
    }
    if W4MarlinKernels::i8tc_enabled() && W4MarlinKernels::supports_i8tc(w.ty, w.n_in) {
        return W4MarlinKernels::i8tc_bytes(w.ty, w.n_in, w.n_out);
    }
    if w.ty == GgmlType::Q8_0 && std::env::var("TLLM_W8").map_or(true, |v| v != "0") {
        return w.bytes.len();
    }
    if w.ty == GgmlType::Q4K && w.n_in.is_multiple_of(256) && std::env::var("TLLM_CU8_Q4K").map_or(true, |v| v != "0") {
        let np = w.n_out.div_ceil(64) * 64;
        return (w.n_in / 16) * (np / 64) * 32 * 16
            + (w.n_in / 32) * (np / 64) * 8 * 16
            + (w.n_in / 256) * (np / 64) * 16 * 16;
    }
    if W4MarlinKernels::supports_direct_repack(w.ty) {
        let np = w.n_out.div_ceil(64) * 64;
        return (w.n_in / 16) * (np / 64) * 32 * 16
            + (w.n_in / 32) * (np / 64) * 8 * 16
            + w.n_in.div_ceil(256) * (np / 64) * 16 * 16;
    }
    0
}

#[inline]
fn supports_i8_moe(ty: GgmlType, n_in: usize) -> bool {
    W4MarlinKernels::i8tc_enabled() && W4MarlinKernels::supports_i8_moe(ty, n_in)
}

#[inline]
fn i8_expert_bytes(ty: GgmlType, n_in: usize, n_out: usize, n_local: usize) -> usize {
    if !supports_i8_moe(ty, n_in) {
        return 0;
    }
    W4MarlinKernels::i8tc_bytes(ty, n_in, n_out).saturating_mul(n_local)
}

fn expert_slice_bytes(g: &Gguf, name: &str, lo: usize, hi: usize) -> Result<usize> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    Ok(t.ty.bytes_for((n_in * n_out) as u64).saturating_mul(hi - lo))
}

struct Experts {
    #[allow(dead_code)]
    dev: CudaSlice<u8>,
    ptrs: CudaSlice<u64>,
    ty: GgmlType,
}

fn load_experts(g: &Gguf, s: &Arc<CudaStream>, name: &str, lo: usize, hi: usize) -> Result<Experts> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    let dev = upload_padded(s, &raw[lo * per..hi * per])?;
    let base = dev.device_ptr(s).0;
    let table: Vec<u64> =
        (0..n_exp).map(|e| if (lo..hi).contains(&e) { base + ((e - lo) * per) as u64 } else { base }).collect();
    Ok(Experts { dev, ptrs: s.clone_htod(&table)?, ty: t.ty })
}

/// Repack experts `[lo, hi)` of one 3-D GGUF tensor directly into a single-copy `Resident`
/// [`UnifiedI8Matrix`]. Peak temporary VRAM is bounded to one raw expert (`tmp`).
fn load_resident_i8_matrix(
    g: &Gguf,
    s: &Arc<CudaStream>,
    w4k: &W4MarlinKernels,
    name: &str,
    lo: usize,
    hi: usize,
    tmp: &mut CudaSlice<u8>,
) -> Result<UnifiedI8Matrix> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    ensure!(
        n_exp <= 512 && supports_i8_moe(t.ty, n_in),
        "{name}: resident TLLM-INT8 unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})",
        t.ty
    );
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(tmp.len() >= per, "{name}: temp buffer {} < expert size {per}", tmp.len());

    let mut kind = I8tcKind::Q8_0;
    let mut weights = Vec::with_capacity(hi - lo);
    let mut global_indices = Vec::with_capacity(hi - lo);
    for e in lo..hi {
        s.memcpy_htod(&raw[e * per..(e + 1) * per], &mut tmp.slice_mut(0..per))?;
        let w = w4k.repack_i8tc(s, tmp, t.ty, n_in, n_out)?;
        kind = w.kind;
        weights.push(w);
        global_indices.push(e);
    }
    s.synchronize()?;
    UnifiedI8Matrix::from_resident(s, kind, n_in, n_out, n_exp, weights, &global_indices)
}

/// Repack experts `[lo, hi)` of one 3-D GGUF expert tensor directly into sharded page-locked
/// host `(p0, p1, p2)` planes (`PinnedPlane::zeros((hi - lo) * b)`, zero duplicate copy) and wrap
/// them in [`UnifiedI8Matrix::from_tiered_pinned_sharded`].
#[allow(clippy::too_many_arguments)]
fn load_tiered_i8_matrix(
    g: &Gguf,
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    w4k: &Arc<W4MarlinKernels>,
    name: &str,
    lo: usize,
    hi: usize,
    n_slots: usize,
    tmp: &mut CudaSlice<u8>,
) -> Result<(UnifiedI8Matrix, GgmlType)> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    ensure!(lo < hi && hi <= n_exp, "{name}: bad expert range {lo}..{hi} of {n_exp}");
    ensure!(
        n_exp <= 512 && supports_i8_moe(t.ty, n_in),
        "{name}: tiered TLLM-INT8 unsupported for ({:?}, n_in={n_in}, n_exp={n_exp})",
        t.ty
    );
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    ensure!(tmp.len() >= per, "{name}: temp buffer {} < expert size {per}", tmp.len());

    let n_local = hi - lo;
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
        let (_kind, b0, b1, b2) = W4MarlinKernels::i8tc_plane_bytes(t.ty, n_in, n_out)?;
        let i8_per = b0 + b1 + b2;
        if per <= i8_per {
            let mut raw_host = PinnedPlane::zeros(n_local * per);
            raw_host.slice_mut(0, n_local * per).copy_from_slice(&raw[lo * per..hi * per]);
            let h2d = ctx.new_stream()?;
            let mat = UnifiedI8Matrix::from_tiered_native_pinned_sharded(
                s,
                h2d,
                Arc::clone(w4k),
                t.ty,
                n_in,
                n_out,
                n_exp,
                lo,
                hi,
                n_slots,
                raw_host,
            )?;
            tracing::debug!(
                tensor = name,
                ty = ?t.ty,
                native_mib = format_args!("{:.1}", (n_local * per) as f64 / (1u64 << 20) as f64),
                i8tc_mib = format_args!("{:.1}", (n_local * i8_per) as f64 / (1u64 << 20) as f64),
                ratio = format_args!("{:.2}x", i8_per as f64 / per as f64),
                "minimax-m3: native-bytes H2D + on-GPU repack enabled"
            );
            return Ok((mat, t.ty));
        }
    }

    let mut kind = I8tcKind::Q8_0;
    let mut b0 = 0usize;
    let mut b1 = 0usize;
    let mut b2 = 0usize;
    let mut p0: Option<PinnedPlane> = None;
    let mut p1: Option<PinnedPlane> = None;
    let mut p2: Option<PinnedPlane> = None;

    for e in lo..hi {
        s.memcpy_htod(&raw[e * per..(e + 1) * per], &mut tmp.slice_mut(0..per))?;
        let w = w4k.repack_i8tc(s, tmp, t.ty, n_in, n_out)?;
        if e == lo {
            kind = w.kind;
            b0 = w.p0.len();
            b1 = w.p1.len();
            b2 = w.p2.as_ref().map_or(0, CudaSlice::len);
            p0 = Some(PinnedPlane::zeros(n_local * b0));
            p1 = Some(PinnedPlane::zeros(n_local * b1));
            p2 = (b2 > 0).then(|| PinnedPlane::zeros(n_local * b2));
        } else {
            ensure!(
                w.p0.len() == b0 && w.p1.len() == b1 && w.p2.as_ref().map_or(0, CudaSlice::len) == b2,
                "{name}: expert {e} repacked plane size mismatch"
            );
        }
        let local_e = e - lo;
        s.memcpy_dtoh(&w.p0, p0.as_mut().context("missing p0 plane")?.slice_mut(local_e * b0, b0))?;
        s.memcpy_dtoh(&w.p1, p1.as_mut().context("missing p1 plane")?.slice_mut(local_e * b1, b1))?;
        if let (Some(wp2), Some(dst2)) = (w.p2.as_ref(), p2.as_mut()) {
            s.memcpy_dtoh(wp2, dst2.slice_mut(local_e * b2, b2))?;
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
        lo,
        hi,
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

// ---------------------------------------------------------------------------------------------
// Layer structures
// ---------------------------------------------------------------------------------------------

struct IndexerW {
    wq: QuantWeight,
    wk: QuantWeight,
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,
    proj: Option<QuantWeight>,
}

struct SharedExpertW {
    gate: QuantWeight,
    up: QuantWeight,
    down: QuantWeight,
    n_ff: usize,
}

#[allow(clippy::large_enum_variant)]
enum MoeExperts {
    Pending,
    ResidentUnified(UnifiedMoeLayer),
    Tiered {
        layer: Box<RefCell<UnifiedMoeLayer>>,
        expert_blob_bytes: usize,
        #[allow(dead_code)]
        gate_ty: GgmlType,
        #[allow(dead_code)]
        up_ty: GgmlType,
        #[allow(dead_code)]
        down_ty: GgmlType,
    },
    ResidentRaw {
        gate: Experts,
        up: Experts,
        down: Experts,
    },
}

struct MoeW {
    router: QuantWeight,
    bias: Option<CudaSlice<f32>>,
    experts: MoeExperts,
    shared: Option<SharedExpertW>,
    n_ff: usize,
}

#[allow(clippy::large_enum_variant)]
enum FfnW {
    Dense { gate: QuantWeight, up: QuantWeight, down: QuantWeight, n_ff: usize },
    Moe(Box<MoeW>),
}

struct LayerW {
    attn_norm: CudaSlice<f32>,
    wq: QuantWeight,
    wk: QuantWeight,
    wv: QuantWeight,
    wo: QuantWeight,
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,
    local_q_heads: usize,
    local_kv_heads: usize,
    indexer: Option<IndexerW>,
    ffn_norm: CudaSlice<f32>,
    ffn: FfnW,
}

/// Return the index of the next tiered layer at or after `from`, if any.
#[inline]
fn next_tiered_layer_idx(is_tiered: &[bool], from: usize) -> Option<usize> {
    is_tiered.iter().enumerate().skip(from).find_map(|(idx, &t)| t.then_some(idx))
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
            bail!("minimax-m3: cuMemcpyHtoDAsync_v2({bytes} B) failed: {res:?}");
        }
        Ok(())
    } else {
        s.memcpy_htod(src, &mut dst.slice_mut(0..src.len()))?;
        Ok(())
    }
}

/// Reusable per-rank state for LocalMaxxer (`hot.rs:1143-1240`) / Strata (`verify.cpp:5485-5640`)
/// route-D2H overlap with shared-expert + ActQ8 compute, plus zero-alloc multi-wave buffers.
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
    /// Wave 6E CPU cold-expert overlap buffers (allocated only when tiered layers exist).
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
            wave_ids_dev: alloc_u(s, max_pairs)?,
            wave_wts_dev: alloc_f(s, max_pairs)?,
            wave_seen: vec![0u32; n_experts.max(1)],
            wave_gen: 0,
            wave_counts: vec![0usize; n_experts.max(1)],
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
    fn can_overlap(&self) -> bool {
        self.route_done_ev.is_some() && self.d2h_done_ev.is_some() && self.ids_pin.is_available()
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

/// Order deduplicated local active experts for fetch before queuing tiered H2D DMAs:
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
    ordered.extend(cold_misses.into_iter().map(|m| m.eid));
    ordered
}

/// CPU SwiGLU-OAI matching `minimax_swiglu_oai_f32` bit-for-bit:
/// ```text
/// g   = (limit > 0) ? min(gate, limit) : gate
/// u   = (limit > 0) ? clamp(up, -limit, limit) : up
/// out = (g * sigmoid(alpha * g)) * (u + 1.0)
/// ```
/// Matches the GPU kernel's pre-SiLU upper-only clamp on `gate`, symmetric clamp on `up`,
/// `alpha` scaling (`1.702` for MiniMax-M3.1), and `+ 1.0` bias on `up`.
#[inline]
fn minimax_cpu_swiglu_oai_inplace(gate: &mut [f32], up: &[f32], alpha: f32, limit: f32) {
    debug_assert_eq!(gate.len(), up.len());
    let clamp = limit > 0.0;
    let lo = -limit;
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = if clamp { (*g).min(limit) } else { *g };
        let uv = if clamp { u.clamp(lo, limit) } else { u };
        let sig = 1.0 / (1.0 + (-alpha * gv).exp());
        *g = (gv * sig) * (uv + 1.0);
    }
}

/// Filter, deduplicate (preserving first-seen order), and cap predicted expert IDs
/// to `[e_lo, e_hi)` and at most `n_slots` entries so lookahead prefetch never thrashes slots.
fn cap_local_prefetch_eids(eids: &[usize], e_lo: usize, e_hi: usize, n_slots: usize) -> Vec<usize> {
    if n_slots == 0 || e_lo >= e_hi {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(eids.len().min(n_slots));
    for &e in eids {
        if (e_lo..e_hi).contains(&e) && !out.contains(&e) {
            out.push(e);
            if out.len() >= n_slots {
                break;
            }
        }
    }
    out
}

struct DevW {
    ctx: Arc<CudaContext>,
    s: Arc<CudaStream>,
    mk: MmKernels,
    canon: Option<CanonicalLinear>,
    i8moe: Option<I8MoeKernels>,
    token_embd: QuantWeight,
    lm: Option<QuantWeight>,
    lm_n_out: usize,
    output_norm: CudaSlice<f32>,
    layers: Vec<LayerW>,
    tiered_layers: Vec<bool>,
    e_lo: usize,
    e_hi: usize,
    attn_sharded: bool,
}

struct Scratch {
    ids_in: CudaSlice<u32>,
    x: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    // Attention
    q_raw: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k_raw: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    attn_proj: CudaSlice<f32>,
    q_row: CudaSlice<f32>,
    attn_row: CudaSlice<f32>,
    // RoPE + Paged KV metadata
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
    slots: CudaSlice<u32>,
    bt: CudaSlice<u32>,
    seq_lens: CudaSlice<u32>,
    // Sparse indexer
    idx_q_raw: CudaSlice<f32>,
    idx_q: CudaSlice<f32>,
    idx_k_raw: CudaSlice<f32>,
    idx_k: CudaSlice<f32>,
    idx_w: CudaSlice<f32>,
    idx_scores: CudaSlice<f32>,
    idx_sel: CudaSlice<u32>,
    dsa_part: CudaSlice<f32>,
    // Dense / shared FFN
    dn_g: CudaSlice<f32>,
    dn_u: CudaSlice<f32>,
    dn_m: CudaSlice<f32>,
    // MoE
    logits_r: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    pair_out: CudaSlice<f32>,
    order: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    ntiles: CudaSlice<u32>,
    i8_tiles: Option<CudaSlice<u32>>,
    i8_up: Option<CudaSlice<f32>>,
    route_ov: RouteOverlap,
    ffn_out: CudaSlice<f32>,
    // ActQ8 buffers
    a_xn: CudaSlice<u8>,
    a_attn: CudaSlice<u8>,
    a_dn: CudaSlice<u8>,
    a_mid: CudaSlice<u8>,
    // Head
    head: CudaSlice<f32>,
    headn: CudaSlice<f32>,
    logits: CudaSlice<f32>,
}

struct SeqState {
    len: usize,
    blocks: Vec<u32>,
}

// ---------------------------------------------------------------------------------------------
// Scratch estimation (exact match to Self::scratch + ar_attn + ar_ffn + rounding slack)
// ---------------------------------------------------------------------------------------------

/// Exact upper bound on bytes allocated by `MiniMaxM3Backend::scratch` plus `ar_attn` and `ar_ffn`
/// per rank, so zero-env-var `Resident` ↔ `Tiered` sizing never OOMs post-load.
pub fn estimate_minimax_m3_scratch_bytes(
    c: &MiniMaxM3Config,
    local_q_heads: usize,
    local_kv_heads: usize,
    max_n_ff: usize,
    max_dense_or_sh: usize,
    r: usize,
    max_context: usize,
    block_size: usize,
) -> u64 {
    let n = c.hidden;
    let hd = c.head_dim;
    let q_dim = local_q_heads * hd;
    let kv_dim = local_kv_heads * hd;
    let half = c.rope_dim / 2;
    let has_idx = c.n_indexer_layers() > 0;
    let idx_h = if has_idx { c.idx_heads } else { 1 };
    let idx_d = if has_idx { c.idx_dim } else { 1 };
    let idx_tk = if has_idx { c.idx_top_k.max(1) } else { 1 };
    let score_cap = if has_idx { max_context } else { 1 };
    let max_blocks = max_context.div_ceil(block_size.max(1)).max(1);
    let tk = c.top_k.max(1);
    let ne = c.n_experts.max(1);
    let max_tiles = r * tk / 64 + ne + 1;
    let f = |elems: usize| -> u64 { (elems.max(1) * 4) as u64 };
    let u = |elems: usize| -> u64 { (elems.max(1) * 4) as u64 };
    let act = |elems: usize| -> u64 { (elems.div_ceil(32) * 40 + 64) as u64 };

    let mut total = 0u64;
    total += u(r); // ids_in
    total += f(r * n) * 2; // x, xn
    total += f(r * q_dim) * 2; // q_raw, q
    total += f(r * kv_dim) * 3; // k_raw, k, v
    total += f(r * q_dim); // attn_out
    total += f(r * n); // attn_proj
    total += f(q_dim) * 2; // q_row, attn_row
    total += f(r * half) * 2; // cos, sin
    total += u(r); // slots
    total += u(r * max_blocks); // bt
    total += u(r); // seq_lens
    total += f(r * idx_h * idx_d) * 2; // idx_q_raw, idx_q
    total += f(r * idx_d) * 2; // idx_k_raw, idx_k
    total += f(r * idx_h); // idx_w
    total += f(r * score_cap); // idx_scores
    total += u(r * idx_tk); // idx_sel
    total += f(16); // dsa_part
    total += f(r * max_dense_or_sh) * 3; // dn_g, dn_u, dn_m
    total += f(r * ne); // logits_r
    total += u(r * tk) * 3; // ids, wts, order
    total += f(r * tk * max_n_ff); // mid
    total += f(r * tk * n); // pair_out
    total += u(3 * max_tiles); // tiles
    total += u(1); // ntiles
    total += u((ne + (r * tk).div_ceil(16) + 1) * 4); // i8_tiles
    total += f(r * tk * max_n_ff); // i8_up
    total += u(r * tk) + f(r * tk); // route_ov wave_ids_dev, wave_wts_dev
    total += f(r * n); // ffn_out
    total += act(r * n); // a_xn
    total += act(r * q_dim); // a_attn
    total += act(r * max_dense_or_sh); // a_dn
    total += act(r * tk * max_n_ff); // a_mid
    total += f(r * n) * 2; // head, headn
    total += f(r * c.vocab); // logits
    total += f(r * n) * 2; // ar_attn, ar_ffn
                           // CUDA allocation rounding slack across device slices.
    total += 128u64 << 20;
    total
}

fn alloc_f(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<f32>> {
    Ok(s.alloc_zeros::<f32>(n.max(1))?)
}
fn alloc_u(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<u32>> {
    Ok(s.alloc_zeros::<u32>(n.max(1))?)
}
fn alloc_b(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<u8>> {
    Ok(s.alloc_zeros::<u8>(n.max(1))?)
}

// ---------------------------------------------------------------------------------------------
// Load options & Backend struct
// ---------------------------------------------------------------------------------------------

pub struct MiniMaxM3LoadOpts {
    pub ordinals: Vec<usize>,
    pub cc: ComputeCap,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub kv_bytes_budget: u64,
    pub max_context: usize,
    pub max_rows: usize,
}

pub struct MiniMaxM3Backend {
    cfg: MiniMaxM3Config,
    tp: TpGroup,
    devs: Vec<DevW>,
    kv_pools: Vec<PagedKvPool>,
    idx_pools: Vec<Vec<Option<CudaSlice<u8>>>>,
    scs: Vec<Scratch>,
    ar_attn: Vec<CudaSlice<f32>>,
    ar_ffn: Vec<CudaSlice<f32>>,
    /// Per-rank, per-layer deduplicated local active experts from the previous step for async H2D prefetch.
    last_active_eids: Vec<Vec<Vec<usize>>>,
    /// Per-rank, per-layer flag: true when the previous step overflowed `n_slots` (suppresses
    /// speculative `il+1` prefetch to avoid PCIe ping-pong thrashing at `B=5`/`B=32`).
    last_overflow: Vec<Vec<bool>>,
    #[allow(dead_code)]
    hybrid: HybridShareController,
    bus_tuner: BusShareTuner,
    scratch_arenas: Vec<TieredScratchArena>,
    seqs: HashMap<SeqId, SeqState>,
    free_blocks: Vec<u32>,
    num_kv_blocks: usize,
    block_size: usize,
    max_context: usize,
    max_rows: usize,
    score_cap: usize,
    prof: bool,
}

impl MiniMaxM3Backend {
    pub fn load(path: impl AsRef<Path>, opts: MiniMaxM3LoadOpts) -> Result<Self> {
        let g = Arc::new(Gguf::open(path.as_ref())?);
        let cfg = MiniMaxM3Config::from_gguf(&g)?;
        Self::load_with_gguf(g, cfg, opts)
    }

    pub fn load_with_gguf(g: Arc<Gguf>, mut cfg: MiniMaxM3Config, opts: MiniMaxM3LoadOpts) -> Result<Self> {
        if let Some(nl) = std::env::var("TLLM_MINIMAX_LAYERS").ok().and_then(|v| v.parse::<usize>().ok()) {
            let nl = nl.clamp(1, cfg.n_layers);
            cfg.n_layers = nl;
            cfg.kv_heads.truncate(nl);
            cfg.indexer_types.truncate(nl);
            cfg.ffn_dense_len.truncate(nl);
            cfg.expert_ff_len.truncate(nl);
            cfg.is_moe_layer.truncate(nl);
        }
        let w = opts.ordinals.len();
        ensure!(w >= 1, "minimax-m3 needs at least one GPU");
        let has_any_moe = cfg.is_moe_layer.iter().any(|&m| m);
        if has_any_moe {
            ensure!(w <= cfg.n_experts, "minimax-m3: {w} GPUs > {} experts", cfg.n_experts);
        }
        let block_size = opts.kv_block_size.max(16);
        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let max_context = opts.max_context.min(cfg.max_context).max(256);

        // Head-shard attention across TP ranks when every layer's Q and KV heads divide `w`.
        let attn_sharded =
            w > 1 && cfg.n_heads.is_multiple_of(w) && cfg.kv_heads.iter().all(|&kvh| kvh.is_multiple_of(w));

        let score_cap = if cfg.n_indexer_layers() > 0 { max_context } else { 1 };
        let max_rows = if cfg.n_indexer_layers() > 0 {
            opts.max_rows.clamp(1, ((256usize << 20) / 4 / score_cap).max(1))
        } else {
            opts.max_rows.max(1)
        };

        let tp = TpGroup::new(&opts.ordinals)?;
        let min_total_vram =
            tp.ctxs.iter().filter_map(|c| c.mem_get_info().ok().map(|(_, t)| t as u64)).min().unwrap_or(u64::MAX);
        let max_rows = if min_total_vram <= (28u64 << 30) {
            max_rows.min(128)
        } else if min_total_vram <= (64u64 << 30) {
            max_rows.min(256)
        } else {
            max_rows
        };
        let t0 = std::time::Instant::now();
        let n = cfg.hidden;
        let per_e = if has_any_moe { cfg.n_experts.div_ceil(w) } else { 1 };

        // Compute KV pool block count once across all ranks (identical block ids on every rank).
        let local_kv_max = if attn_sharded { cfg.max_kv_heads() / w } else { cfg.max_kv_heads() };
        let local_q_max = if attn_sharded { cfg.n_heads / w } else { cfg.n_heads };
        let kv_bpe = kv_dtype.bytes_per_elem();
        let n_idx_meta = cfg.n_indexer_layers();
        let per_block_bytes: u64 = cfg
            .kv_heads
            .iter()
            .map(|&kvh| {
                let lk = if attn_sharded { kvh / w } else { kvh };
                (2 * block_size * lk * cfg.head_dim * kv_bpe) as u64
            })
            .sum::<u64>()
            + (n_idx_meta * block_size * cfg.idx_dim) as u64;
        let min_blocks = max_context.div_ceil(block_size).max(1);
        let budget_blocks = if let Ok(v) = std::env::var("TLLM_MINIMAX_KV_BLOCKS") {
            v.parse::<usize>().unwrap_or(min_blocks).max(1)
        } else if opts.kv_bytes_budget > 0 && per_block_bytes > 0 {
            let raw = (opts.kv_bytes_budget / per_block_bytes) as usize;
            // On tight VRAM GPUs (`<= 28 GiB`) running large MoE models, `planner.rs`'s `kv_bytes`
            // does not deduct the `UnifiedMoeLayer::Tiered` VRAM slot pool. Cap `kv_pool` so
            // `>= 10 GiB` remains free for resident/tiered experts (still covering full `max_context`).
            let min_total_vram =
                tp.ctxs.iter().map(|c| c.mem_get_info().map(|(_, tot)| tot as u64).unwrap_or(0)).min().unwrap_or(0);
            if has_any_moe && min_total_vram <= (28u64 << 30) {
                let cap_bytes = 2u64 << 30;
                raw.min((cap_bytes / per_block_bytes).max(min_blocks as u64) as usize)
            } else {
                raw
            }
        } else {
            min_blocks
        };
        let num_kv_blocks = budget_blocks.max(min_blocks);
        let kv_pool_est_bytes = ((num_kv_blocks + 1) as u64).saturating_mul(per_block_bytes);
        tracing::info!(
            num_kv_blocks,
            kv_pool_mib = format_args!("{:.1}", kv_pool_est_bytes as f64 / (1u64 << 20) as f64),
            max_context,
            "minimax-m3: sized paged KV + indexer pool"
        );

        type RankLoadOut = (DevW, PagedKvPool, Vec<Option<CudaSlice<u8>>>, usize, usize, usize);
        let (ctxs, streams) = (&tp.ctxs, &tp.streams);
        let cfg_ref = &cfg;
        let g_ref = &g;
        let load_rank = |gi: usize| -> Result<RankLoadOut> {
            bind_ctx(&ctxs[gi], gi)?;
            let s = streams[gi].clone();
            let mk = MmKernels::load(&s, opts.cc)?;
            let canon = CanonicalLinear::load(s.context()).unwrap_or_else(|e| {
                tracing::warn!("minimax-m3: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
                None
            });
            let i8moe = if has_any_moe && W4MarlinKernels::i8tc_enabled() && cfg_ref.n_experts <= 512 {
                I8MoeKernels::load(s.context()).unwrap_or_else(|e| {
                    tracing::warn!("minimax-m3: I8MoeKernels PTX failed to load ({e}); using legacy MoE kernels");
                    None
                })
            } else {
                None
            };
            let (e_lo, e_hi) = if has_any_moe {
                let lo = (gi * per_e).min(cfg_ref.n_experts - 1);
                let hi = ((gi + 1) * per_e).min(cfg_ref.n_experts);
                ensure!(lo < hi, "minimax-m3: GPU {gi} would hold no experts");
                (lo, hi)
            } else {
                (0, 0)
            };

            let token_embd = load_w(g_ref, &s, "token_embd.weight")?;
            ensure!(
                token_embd.n_in == cfg_ref.hidden,
                "minimax-m3: token_embd.weight n_in {} != hidden {}",
                token_embd.n_in,
                cfg_ref.hidden
            );
            let mut lm =
                if g_ref.has_tensor("output.weight") { Some(load_w(g_ref, &s, "output.weight")?) } else { None };
            let lm_n_out = if let Some(lm_w) = lm.as_ref() {
                ensure!(
                    lm_w.n_in == cfg_ref.hidden,
                    "minimax-m3: output.weight n_in {} != hidden {}",
                    lm_w.n_in,
                    cfg_ref.hidden
                );
                lm_w.n_out
            } else {
                token_embd.n_out
            };
            ensure!(lm_n_out >= cfg_ref.vocab, "minimax-m3: lm head n_out ({lm_n_out}) < vocab ({})", cfg_ref.vocab);
            if gi == 0 && lm_n_out != cfg_ref.vocab {
                tracing::warn!(
                    lm_n_out,
                    vocab = cfg_ref.vocab,
                    "minimax-m3: lm head n_out differs from vocab; allocating padded logits buffer and slicing to vocab"
                );
            }
            let output_norm = load_vec(g_ref, &s, "output_norm.weight")?;

            let mut layers = Vec::with_capacity(cfg_ref.n_layers);
            let mut warned_missing_idx = false;
            for il in 0..cfg_ref.n_layers {
                let p = format!("blk.{il}");
                let kvh_full = cfg_ref.kv_heads[il];
                let (local_q_heads, local_kv_heads, q_row_start, kv_row_start, q_col_start) = if attn_sharded {
                    let lq = cfg_ref.n_heads / w;
                    let lkv = kvh_full / w;
                    (lq, lkv, gi * lq * cfg_ref.head_dim, gi * lkv * cfg_ref.head_dim, gi * lq * cfg_ref.head_dim)
                } else {
                    (cfg_ref.n_heads, kvh_full, 0, 0, 0)
                };
                let (wq, wk, wv, wo) = if attn_sharded {
                    (
                        QuantWeight::load_2d_col_shard(
                            g_ref,
                            &s,
                            &format!("{p}.attn_q.weight"),
                            IsqMode::None,
                            q_row_start,
                            local_q_heads * cfg_ref.head_dim,
                        )?,
                        QuantWeight::load_2d_col_shard(
                            g_ref,
                            &s,
                            &format!("{p}.attn_k.weight"),
                            IsqMode::None,
                            kv_row_start,
                            local_kv_heads * cfg_ref.head_dim,
                        )?,
                        QuantWeight::load_2d_col_shard(
                            g_ref,
                            &s,
                            &format!("{p}.attn_v.weight"),
                            IsqMode::None,
                            kv_row_start,
                            local_kv_heads * cfg_ref.head_dim,
                        )?,
                        QuantWeight::load_2d_row_shard(
                            g_ref,
                            &s,
                            &format!("{p}.attn_output.weight"),
                            IsqMode::None,
                            q_col_start,
                            local_q_heads * cfg_ref.head_dim,
                        )?,
                    )
                } else {
                    (
                        load_w(g_ref, &s, &format!("{p}.attn_q.weight"))?,
                        load_w(g_ref, &s, &format!("{p}.attn_k.weight"))?,
                        load_w(g_ref, &s, &format!("{p}.attn_v.weight"))?,
                        load_w(g_ref, &s, &format!("{p}.attn_output.weight"))?,
                    )
                };
                let q_norm = load_opt_f32_vec(g_ref, &s, &format!("{p}.attn_q_norm.weight"))?;
                if let Some(qn) = q_norm.as_ref() {
                    ensure!(
                        qn.len() == cfg_ref.head_dim,
                        "minimax-m3: layer {il} attn_q_norm.weight len {} != head_dim {}",
                        qn.len(),
                        cfg_ref.head_dim
                    );
                }
                let k_norm = load_opt_f32_vec(g_ref, &s, &format!("{p}.attn_k_norm.weight"))?;
                if let Some(kn) = k_norm.as_ref() {
                    ensure!(
                        kn.len() == cfg_ref.head_dim,
                        "minimax-m3: layer {il} attn_k_norm.weight len {} != head_dim {}",
                        kn.len(),
                        cfg_ref.head_dim
                    );
                }

                let indexer = if cfg_ref.has_indexer(il) {
                    let q_cands = [
                        format!("{p}.indexer.q_proj.weight"),
                        format!("{p}.indexer.attn_q.weight"),
                        format!("{p}.indexer.attn_q_b.weight"),
                        format!("{p}.attn_indexer_q.weight"),
                    ];
                    let k_cands = [
                        format!("{p}.indexer.k_proj.weight"),
                        format!("{p}.indexer.attn_k.weight"),
                        format!("{p}.attn_indexer_k.weight"),
                    ];
                    let q_refs: Vec<&str> = q_cands.iter().map(String::as_str).collect();
                    let k_refs: Vec<&str> = k_cands.iter().map(String::as_str).collect();
                    match (first_tensor_name(g_ref, &q_refs), first_tensor_name(g_ref, &k_refs)) {
                        (Some(qn), Some(kn)) => {
                            let qn_cands =
                                [format!("{p}.indexer.q_norm.weight"), format!("{p}.attn_indexer_q_norm.weight")];
                            let kn_cands =
                                [format!("{p}.indexer.k_norm.weight"), format!("{p}.attn_indexer_k_norm.weight")];
                            let pr_cands = [
                                format!("{p}.indexer.proj.weight"),
                                format!("{p}.indexer.wk_proj.weight"),
                                format!("{p}.attn_indexer_proj.weight"),
                            ];
                            let qn_refs: Vec<&str> = qn_cands.iter().map(String::as_str).collect();
                            let kn_refs: Vec<&str> = kn_cands.iter().map(String::as_str).collect();
                            let pr_refs: Vec<&str> = pr_cands.iter().map(String::as_str).collect();
                            let wq_i = load_w(g_ref, &s, qn)?;
                            let wk_i = load_w(g_ref, &s, kn)?;
                            ensure!(
                                wq_i.n_out == cfg_ref.idx_heads * cfg_ref.idx_dim,
                                "minimax-m3: layer {il} {qn} n_out {} != idx_heads * idx_dim {}",
                                wq_i.n_out,
                                cfg_ref.idx_heads * cfg_ref.idx_dim
                            );
                            ensure!(
                                wk_i.n_in == cfg_ref.hidden && wk_i.n_out == cfg_ref.idx_dim,
                                "minimax-m3: layer {il} {kn} shape ({}, {}) != ({}, {})",
                                wk_i.n_in,
                                wk_i.n_out,
                                cfg_ref.hidden,
                                cfg_ref.idx_dim
                            );
                            let idx_qn = match first_tensor_name(g_ref, &qn_refs) {
                                Some(t) => {
                                    let v = load_vec(g_ref, &s, t)?;
                                    ensure!(
                                        v.len() == cfg_ref.idx_dim,
                                        "minimax-m3: layer {il} {t} len {} != idx_dim {}",
                                        v.len(),
                                        cfg_ref.idx_dim
                                    );
                                    Some(v)
                                }
                                None => None,
                            };
                            let idx_kn = match first_tensor_name(g_ref, &kn_refs) {
                                Some(t) => {
                                    let v = load_vec(g_ref, &s, t)?;
                                    ensure!(
                                        v.len() == cfg_ref.idx_dim,
                                        "minimax-m3: layer {il} {t} len {} != idx_dim {}",
                                        v.len(),
                                        cfg_ref.idx_dim
                                    );
                                    Some(v)
                                }
                                None => None,
                            };
                            let proj = match first_tensor_name(g_ref, &pr_refs) {
                                Some(t) => Some(load_w(g_ref, &s, t)?),
                                None => None,
                            };
                            Some(IndexerW { wq: wq_i, wk: wk_i, q_norm: idx_qn, k_norm: idx_kn, proj })
                        }
                        _ => {
                            if !warned_missing_idx && gi == 0 {
                                warned_missing_idx = true;
                                tracing::warn!(
                                    layer = il,
                                    "minimax-m3: indexer enabled on layer {il} but indexer tensors are missing; \
                                     falling back to dense paged attention"
                                );
                            }
                            None
                        }
                    }
                } else {
                    None
                };

                let attn_norm = load_vec(g_ref, &s, &format!("{p}.attn_norm.weight"))?;
                let ffn_norm = load_vec(g_ref, &s, &format!("{p}.ffn_norm.weight"))?;

                let ffn = if cfg_ref.is_moe(il) {
                    let router = QuantWeight::load_2d_bf16(g_ref, &s, &format!("{p}.ffn_gate_inp.weight"))?;
                    let bias_cands = [format!("{p}.exp_probs_b.bias"), format!("{p}.ffn_gate_inp.bias")];
                    let bias_refs: Vec<&str> = bias_cands.iter().map(String::as_str).collect();
                    let bias = match first_tensor_name(g_ref, &bias_refs) {
                        Some(bn) => Some(load_vec(g_ref, &s, bn)?),
                        None => None,
                    };
                    let n_ff = g_ref.tensor(&format!("{p}.ffn_down_exps.weight"))?.dims[0] as usize;
                    let sh_g_name = format!("{p}.ffn_gate_shexp.weight");
                    let shared = if g_ref.has_tensor(&sh_g_name) {
                        let gate = load_w(g_ref, &s, &sh_g_name)?;
                        let n_sh = gate.n_out;
                        Some(SharedExpertW {
                            gate,
                            up: load_w(g_ref, &s, &format!("{p}.ffn_up_shexp.weight"))?,
                            down: load_w(g_ref, &s, &format!("{p}.ffn_down_shexp.weight"))?,
                            n_ff: n_sh,
                        })
                    } else {
                        None
                    };
                    FfnW::Moe(Box::new(MoeW { router, bias, experts: MoeExperts::Pending, shared, n_ff }))
                } else {
                    let gate = load_w(g_ref, &s, &format!("{p}.ffn_gate.weight"))?;
                    let n_ff = gate.n_out;
                    FfnW::Dense {
                        gate,
                        up: load_w(g_ref, &s, &format!("{p}.ffn_up.weight"))?,
                        down: load_w(g_ref, &s, &format!("{p}.ffn_down.weight"))?,
                        n_ff,
                    }
                };

                layers.push(LayerW {
                    attn_norm,
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                    local_q_heads,
                    local_kv_heads,
                    indexer,
                    ffn_norm,
                    ffn,
                });
            }

            // Canonical repack for dense weights + LM head when VRAM headroom permits.
            if let Some(c) = &canon {
                let mut net_extra = 0usize;
                let mut peak_one = 0usize;
                let mut account = |w: &QuantWeight| {
                    if w.n_out < 64 {
                        return;
                    }
                    let est = canon_repack_bytes(w);
                    if est > 0 {
                        net_extra = net_extra.saturating_add(est.saturating_sub(w.bytes.len()));
                        peak_one = peak_one.max(est);
                    }
                };
                if let Some(w) = lm.as_ref() {
                    account(w);
                }
                for lw in &layers {
                    account(&lw.wq);
                    account(&lw.wk);
                    account(&lw.wv);
                    account(&lw.wo);
                    if let Some(ix) = lw.indexer.as_ref() {
                        account(&ix.wq);
                        account(&ix.wk);
                        if let Some(p) = ix.proj.as_ref() {
                            account(p);
                        }
                    }
                    match &lw.ffn {
                        FfnW::Dense { gate, up, down, .. } => {
                            account(gate);
                            account(up);
                            account(down);
                        }
                        FfnW::Moe(mw) => {
                            if let Some(sh) = mw.shared.as_ref() {
                                account(&sh.gate);
                                account(&sh.up);
                                account(&sh.down);
                            }
                        }
                    }
                }
                let extra = net_extra.saturating_add(peak_one);
                let fits = peak_one > 0
                    && s.context().mem_get_info().is_ok_and(|(free, _)| {
                        (free as u64) > (extra as u64).saturating_add(kv_pool_est_bytes).saturating_add(3u64 << 30)
                    });
                if fits {
                    let mut n_rep = 0usize;
                    let t0_r = std::time::Instant::now();
                    let mut try_rep = |w: &mut QuantWeight| -> Result<()> {
                        if w.n_out < 64 || !w.n_in.is_multiple_of(32) {
                            return Ok(());
                        }
                        if c.repack(&s, w)? {
                            n_rep += 1;
                        }
                        Ok(())
                    };
                    if let Some(w) = lm.as_mut() {
                        try_rep(w)?;
                    }
                    for lw in &mut layers {
                        try_rep(&mut lw.wq)?;
                        try_rep(&mut lw.wk)?;
                        try_rep(&mut lw.wv)?;
                        try_rep(&mut lw.wo)?;
                        if let Some(ix) = lw.indexer.as_mut() {
                            try_rep(&mut ix.wq)?;
                            try_rep(&mut ix.wk)?;
                            if let Some(p) = ix.proj.as_mut() {
                                try_rep(p)?;
                            }
                        }
                        match &mut lw.ffn {
                            FfnW::Dense { gate, up, down, .. } => {
                                try_rep(gate)?;
                                try_rep(up)?;
                                try_rep(down)?;
                            }
                            FfnW::Moe(mw) => {
                                if let Some(sh) = mw.shared.as_mut() {
                                    try_rep(&mut sh.gate)?;
                                    try_rep(&mut sh.up)?;
                                    try_rep(&mut sh.down)?;
                                }
                            }
                        }
                    }
                    if n_rep > 0 {
                        s.synchronize()?;
                        tracing::info!(
                            rank = gi,
                            repacked = n_rep,
                            ms = format_args!("{:.1}", t0_r.elapsed().as_secs_f64() * 1e3),
                            "minimax-m3: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                        );
                    }
                }
            }

            // Compute exact scratch + KV pool reservation BEFORE expert placement (zero post-load OOM).
            let max_n_ff = layers
                .iter()
                .filter_map(|lw| match &lw.ffn {
                    FfnW::Moe(mw) => Some(mw.n_ff),
                    FfnW::Dense { .. } => None,
                })
                .max()
                .unwrap_or(1);
            let max_dense_or_sh = layers
                .iter()
                .map(|lw| match &lw.ffn {
                    FfnW::Dense { n_ff, .. } => *n_ff,
                    FfnW::Moe(mw) => mw.shared.as_ref().map_or(0, |sh| sh.n_ff),
                })
                .max()
                .unwrap_or(1)
                .max(1);
            let scratch_est_bytes = estimate_minimax_m3_scratch_bytes(
                cfg_ref,
                local_q_max,
                local_kv_max,
                max_n_ff,
                max_dense_or_sh,
                max_rows,
                max_context,
                block_size,
            );

            // Allocate paged KV cache + sparse FP8 indexer pools.
            let kv_dims: Vec<usize> = layers.iter().map(|lw| lw.local_kv_heads * cfg_ref.head_dim).collect();
            let kv_pool = PagedKvPool::allocate(&s, num_kv_blocks, block_size, kv_dims, kv_dtype)?;
            let mut idx_pools = Vec::with_capacity(cfg_ref.n_layers);
            for lw in &layers {
                if lw.indexer.is_some() {
                    let bytes = (num_kv_blocks + 1) * block_size * cfg_ref.idx_dim;
                    idx_pools.push(Some(s.alloc_zeros::<u8>(bytes)?));
                } else {
                    idx_pools.push(None);
                }
            }

            // ---- routed experts: UnifiedMoeLayer::Resident (single copy) or Tiered ----
            let mut n_res_unified = 0usize;
            let mut n_tiered = 0usize;
            let mut n_res_raw = 0usize;
            if has_any_moe {
                let n_local = e_hi - e_lo;
                let free = s.context().mem_get_info()?.0 as u64;
                let reserve =
                    std::env::var("TLLM_MINIMAX_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(2048)
                        << 20;
                let tiered_reserve = std::env::var("TLLM_MINIMAX_TIERED_RESERVE_MB")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(1536)
                    << 20;
                let tiered_slots_override =
                    std::env::var("TLLM_MINIMAX_TIERED_SLOTS").ok().and_then(|v| v.parse::<usize>().ok());
                let effective_reserve =
                    reserve.max(tiered_reserve.saturating_add(scratch_est_bytes).saturating_add(512u64 << 20));
                let mut budget =
                    match std::env::var("TLLM_MINIMAX_EXPERT_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
                        Some(mb) => mb << 20,
                        None => free.saturating_sub(effective_reserve),
                    };

                let mut peak_per_raw = 0usize;
                let mut layer_i8_need = vec![0u64; cfg_ref.n_layers];
                let mut layer_i8_slot_bytes = vec![0u64; cfg_ref.n_layers];
                for il in 0..cfg_ref.n_layers {
                    if !cfg_ref.is_moe(il) {
                        continue;
                    }
                    let p = format!("blk.{il}");
                    let g_t = g_ref.tensor(&format!("{p}.ffn_gate_exps.weight"))?;
                    let u_t = g_ref.tensor(&format!("{p}.ffn_up_exps.weight"))?;
                    let d_t = g_ref.tensor(&format!("{p}.ffn_down_exps.weight"))?;
                    let n_ff = d_t.dims[0] as usize;
                    peak_per_raw = peak_per_raw
                        .max(g_t.ty.bytes_for((n * n_ff) as u64))
                        .max(u_t.ty.bytes_for((n * n_ff) as u64))
                        .max(d_t.ty.bytes_for((n_ff * n) as u64));
                    let can_i8 = canon.is_some()
                        && i8moe.is_some()
                        && cfg_ref.n_experts <= 512
                        && supports_i8_moe(g_t.ty, n)
                        && supports_i8_moe(u_t.ty, n)
                        && supports_i8_moe(d_t.ty, n_ff);
                    if can_i8 {
                        let bg = i8_expert_bytes(g_t.ty, n, n_ff, n_local);
                        let bu = i8_expert_bytes(u_t.ty, n, n_ff, n_local);
                        let bd = i8_expert_bytes(d_t.ty, n_ff, n, n_local);
                        layer_i8_need[il] =
                            (bg + bu + bd + 3 * 3 * cfg_ref.n_experts * std::mem::size_of::<u64>()) as u64;
                        layer_i8_slot_bytes[il] = (W4MarlinKernels::i8tc_bytes(g_t.ty, n, n_ff)
                            + W4MarlinKernels::i8tc_bytes(u_t.ty, n, n_ff)
                            + W4MarlinKernels::i8tc_bytes(d_t.ty, n_ff, n))
                            as u64;
                    }
                }
                let total_i8_need: u64 = layer_i8_need.iter().sum();
                let min_tiered_slots = cfg_ref.top_k.clamp(1, n_local) as u64;
                // Default ON: distribute VRAM slots evenly across all MoE layers when the model
                // doesn't fit 100% resident so Zipfian hot experts are cached in every layer and
                // `n_slots >= top_k` eliminates wave splitting (MiniMax-M3.1: 3 -> 9 slots/layer,
                // B=1 4.7 -> 5.6 tok/s +19%, B=5 4.4 -> 7.0 tok/s +59%).
                let even_slots = std::env::var("TLLM_MINIMAX_EVEN_SLOTS").map_or(true, |v| v != "0");
                if even_slots && total_i8_need > budget {
                    budget = 0;
                }
                let mut repack_tmp =
                    if canon.is_some() && i8moe.is_some() && peak_per_raw > 0 && layer_i8_need.iter().any(|&b| b > 0) {
                        Some(s.alloc_zeros::<u8>(peak_per_raw + 64)?)
                    } else {
                        None
                    };
                let t0_exp = std::time::Instant::now();
                let mut tiered_logged = false;
                let mut native_logged = false;
                let w4k_arc = canon.as_ref().map(|c| Arc::new(c.k.clone()));
                for il in 0..cfg_ref.n_layers {
                    if !cfg_ref.is_moe(il) {
                        continue;
                    }
                    let p = format!("blk.{il}");
                    let g_name = format!("{p}.ffn_gate_exps.weight");
                    let u_name = format!("{p}.ffn_up_exps.weight");
                    let d_name = format!("{p}.ffn_down_exps.weight");
                    let need_i8 = layer_i8_need[il];
                    let experts = if need_i8 > 0 {
                        let can = canon.as_ref().context("missing CanonicalLinear for TLLM-INT8 MoE")?;
                        let tmp = repack_tmp.as_mut().context("missing repack temp buffer for TLLM-INT8 MoE")?;
                        let rem_min_tiered = if total_i8_need > budget {
                            layer_i8_slot_bytes[il + 1..].iter().sum::<u64>().saturating_mul(min_tiered_slots)
                        } else {
                            0
                        };
                        if need_i8 <= budget && budget.saturating_sub(need_i8) >= rem_min_tiered {
                            budget -= need_i8;
                            let u_gate = load_resident_i8_matrix(g_ref, &s, &can.k, &g_name, e_lo, e_hi, tmp)?;
                            let u_up = load_resident_i8_matrix(g_ref, &s, &can.k, &u_name, e_lo, e_hi, tmp)?;
                            let u_down = load_resident_i8_matrix(g_ref, &s, &can.k, &d_name, e_lo, e_hi, tmp)?;
                            let tracker = SlotTracker::new(cfg_ref.n_experts, 0, TieredSlotPolicy::default());
                            let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                            n_res_unified += 1;
                            MoeExperts::ResidentUnified(um)
                        } else {
                            // Once a layer enters Tiered, zero budget so smaller tail layers (e.g. Q1_0)
                            // never steal from the shared tiered slot pool budget.
                            budget = 0;
                            let rem_tiered = layer_i8_need[il..].iter().filter(|&&b| b > 0).count();
                            let rem_slot_sum: u64 = layer_i8_slot_bytes[il..].iter().sum();
                            let max_rem_slot = layer_i8_slot_bytes[il..].iter().copied().max().unwrap_or(0);
                            let g_t = g_ref.tensor(&g_name)?;
                            let u_t = g_ref.tensor(&u_name)?;
                            let d_t = g_ref.tensor(&d_name)?;
                            let n_ff = d_t.dims[0] as usize;
                            let slot_bytes = (W4MarlinKernels::i8tc_bytes(g_t.ty, n, n_ff)
                                + W4MarlinKernels::i8tc_bytes(u_t.ty, n, n_ff)
                                + W4MarlinKernels::i8tc_bytes(d_t.ty, n_ff, n))
                                as u64;
                            let ptr_table_bytes =
                                (3 * cfg_ref.n_experts * std::mem::size_of::<u64>() * rem_tiered.max(1)) as u64;
                            let scratch_arena_reserve =
                                (2 * cfg_ref.top_k.min(16)) as u64 * max_rem_slot.max(slot_bytes);
                            let headroom = tiered_reserve
                                .saturating_add(scratch_est_bytes)
                                .saturating_add(ptr_table_bytes)
                                .saturating_add(scratch_arena_reserve)
                                .saturating_add(slot_bytes);
                            let cur_free = s.context().mem_get_info()?.0 as u64;
                            ensure!(
                                cur_free > headroom.saturating_add(slot_bytes),
                                "minimax-m3: rank {gi} layer {il} tiered experts need >= {:.1} MiB for 1 VRAM slot \
                                 + {:.1} MiB headroom, but only {:.1} MiB VRAM is free",
                                slot_bytes as f64 / (1u64 << 20) as f64,
                                headroom as f64 / (1u64 << 20) as f64,
                                cur_free as f64 / (1u64 << 20) as f64
                            );
                            let pool_budget = cur_free.saturating_sub(headroom);
                            let n_slots = match tiered_slots_override {
                                Some(ov) => ov.clamp(1, n_local),
                                None => (pool_budget / rem_slot_sum.max(slot_bytes).max(1)).clamp(1, n_local as u64)
                                    as usize,
                            };
                            if n_slots >= n_local && tiered_slots_override.is_none() {
                                let u_gate = load_resident_i8_matrix(g_ref, &s, &can.k, &g_name, e_lo, e_hi, tmp)?;
                                let u_up = load_resident_i8_matrix(g_ref, &s, &can.k, &u_name, e_lo, e_hi, tmp)?;
                                let u_down = load_resident_i8_matrix(g_ref, &s, &can.k, &d_name, e_lo, e_hi, tmp)?;
                                let tracker = SlotTracker::new(cfg_ref.n_experts, 0, TieredSlotPolicy::default());
                                let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                                n_res_unified += 1;
                                MoeExperts::ResidentUnified(um)
                            } else {
                                if !tiered_logged {
                                    tiered_logged = true;
                                    tracing::info!(
                                        rank = gi,
                                        first_layer = il,
                                        rem_tiered,
                                        n_slots,
                                        top_k = cfg_ref.top_k,
                                        slot_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                                        free_mib = format_args!("{:.1}", cur_free as f64 / (1u64 << 20) as f64),
                                        headroom_mib = format_args!("{:.1}", headroom as f64 / (1u64 << 20) as f64),
                                        "minimax-m3: using UnifiedMoeLayer::Tiered (sharded pinned host RAM + VRAM slots)"
                                    );
                                }
                                let w4k_shared = w4k_arc.as_ref().context("missing W4MarlinKernels for tiered MoE")?;
                                let (u_gate, gate_ty) = load_tiered_i8_matrix(
                                    g_ref,
                                    s.context(),
                                    &s,
                                    w4k_shared,
                                    &g_name,
                                    e_lo,
                                    e_hi,
                                    n_slots,
                                    tmp,
                                )?;
                                let (u_up, up_ty) = load_tiered_i8_matrix(
                                    g_ref,
                                    s.context(),
                                    &s,
                                    w4k_shared,
                                    &u_name,
                                    e_lo,
                                    e_hi,
                                    n_slots,
                                    tmp,
                                )?;
                                let (u_down, down_ty) = load_tiered_i8_matrix(
                                    g_ref,
                                    s.context(),
                                    &s,
                                    w4k_shared,
                                    &d_name,
                                    e_lo,
                                    e_hi,
                                    n_slots,
                                    tmp,
                                )?;
                                let transfer_bytes = u_gate.host_transfer_bytes()
                                    + u_up.host_transfer_bytes()
                                    + u_down.host_transfer_bytes();
                                if !native_logged && transfer_bytes < slot_bytes as usize {
                                    native_logged = true;
                                    tracing::info!(
                                        rank = gi,
                                        first_layer = il,
                                        native_mib = format_args!("{:.2}", transfer_bytes as f64 / (1u64 << 20) as f64),
                                        i8tc_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                                        ratio =
                                            format_args!("{:.2}x", slot_bytes as f64 / transfer_bytes.max(1) as f64),
                                        "minimax-m3: Wave 7F native-bytes PCIe H2D + on-GPU repack enabled"
                                    );
                                }
                                let tracker = SlotTracker::new(cfg_ref.n_experts, n_slots, TieredSlotPolicy::default());
                                let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                                n_tiered += 1;
                                MoeExperts::Tiered {
                                    layer: Box::new(RefCell::new(um)),
                                    expert_blob_bytes: transfer_bytes,
                                    gate_ty,
                                    up_ty,
                                    down_ty,
                                }
                            }
                        }
                    } else {
                        let need_raw = (expert_slice_bytes(g_ref, &g_name, e_lo, e_hi)?
                            + expert_slice_bytes(g_ref, &u_name, e_lo, e_hi)?
                            + expert_slice_bytes(g_ref, &d_name, e_lo, e_hi)?
                            + 3 * cfg_ref.n_experts * std::mem::size_of::<u64>())
                            as u64;
                        budget = budget.saturating_sub(need_raw);
                        n_res_raw += 1;
                        MoeExperts::ResidentRaw {
                            gate: load_experts(g_ref, &s, &g_name, e_lo, e_hi)?,
                            up: load_experts(g_ref, &s, &u_name, e_lo, e_hi)?,
                            down: load_experts(g_ref, &s, &d_name, e_lo, e_hi)?,
                        }
                    };
                    if let FfnW::Moe(mw) = &mut layers[il].ffn {
                        mw.experts = experts;
                    }
                }
                drop(repack_tmp);
                if n_res_raw > 0 && gi == 0 {
                    tracing::warn!(
                        raw_fallback = n_res_raw,
                        "minimax-m3: raw-fallback MoE layers use ling_k::swiglu (missing swiglu_oai alpha=1.702 and +1 up bias)"
                    );
                }
                if n_res_unified > 0 || n_tiered > 0 {
                    tracing::info!(
                        rank = gi,
                        resident_unified = n_res_unified,
                        tiered = n_tiered,
                        raw_fallback = n_res_raw,
                        ms = format_args!("{:.1}", t0_exp.elapsed().as_secs_f64() * 1e3),
                        "minimax-m3: UnifiedMoeLayer expert setup complete"
                    );
                }
            }

            let tiered_layers: Vec<bool> = layers
                .iter()
                .map(|l| matches!(&l.ffn, FfnW::Moe(mw) if matches!(&mw.experts, MoeExperts::Tiered { .. })))
                .collect();
            Ok((
                DevW {
                    ctx: ctxs[gi].clone(),
                    s,
                    mk,
                    canon,
                    i8moe,
                    token_embd,
                    lm,
                    lm_n_out,
                    output_norm,
                    layers,
                    tiered_layers,
                    e_lo,
                    e_hi,
                    attn_sharded,
                },
                kv_pool,
                idx_pools,
                n_res_unified,
                n_tiered,
                n_res_raw,
            ))
        };

        let load_rank_ref = &load_rank;
        let rank_results: Vec<Result<RankLoadOut>> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..w).map(|gi| sc.spawn(move || load_rank_ref(gi))).collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(gi, h)| match h.join() {
                    Ok(res) => res,
                    Err(_) => bail!("minimax-m3: rank {gi} load thread panicked"),
                })
                .collect()
        });

        let mut devs = Vec::with_capacity(w);
        let mut kv_pools = Vec::with_capacity(w);
        let mut idx_pools = Vec::with_capacity(w);
        let (mut total_ru, mut total_ti, mut total_rr) = (0usize, 0usize, 0usize);
        for res in rank_results {
            let (dev, kvp, ip, ru, ti, rr) = res?;
            total_ru += ru;
            total_ti += ti;
            total_rr += rr;
            devs.push(dev);
            kv_pools.push(kvp);
            idx_pools.push(ip);
        }

        let (hybrid, bus_tuner, hybrid_on) = if total_ti > 0 {
            bind_ctx(&devs[0].ctx, 0)?;
            let link_gbs = probe_link_once(&devs[0].ctx, &devs[0].s);
            let mut slots_sum = 0usize;
            let mut local_sum = 0usize;
            let mut all_pinned = true;
            for d in &devs {
                let n_local_d = d.e_hi - d.e_lo;
                for l in &d.layers {
                    if let FfnW::Moe(mw) = &l.ffn {
                        if let MoeExperts::Tiered { layer, .. } = &mw.experts {
                            let um = layer.borrow();
                            all_pinned &= !um.is_nvme();
                            slots_sum += um.tracker.n_slots();
                            local_sum += n_local_d;
                        }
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
                "minimax-m3: probed PCIe H2D link for tiered MoE BusShareTuner"
            );
            (
                HybridShareController::new(link_gbs, 1.0, gpu_only),
                BusShareTuner::new(all_tiered_pinned),
                all_tiered_pinned,
            )
        } else {
            (HybridShareController::default(), BusShareTuner::new(false), false)
        };
        let mut scs = Vec::with_capacity(w);
        let mut ar_attn = Vec::with_capacity(w);
        let mut ar_ffn = Vec::with_capacity(w);
        for (gi, d) in devs.iter().enumerate() {
            bind_ctx(&d.ctx, gi)?;
            scs.push(Self::scratch(&d.s, &cfg, &d.layers, d.lm_n_out, max_rows, max_context, block_size, hybrid_on)?);
            ar_attn.push(alloc_f(&d.s, max_rows * n)?);
            ar_ffn.push(alloc_f(&d.s, max_rows * n)?);
        }
        for d in &devs {
            d.s.synchronize()?;
        }
        let scratch_cap = cfg.top_k.min(16);
        let scratch_arenas: Vec<TieredScratchArena> =
            devs.iter().map(|d| TieredScratchArena::new(&d.ctx, scratch_cap)).collect();

        let free_blocks: Vec<u32> = (0..num_kv_blocks as u32).rev().collect();
        tracing::info!(
            "minimax-m3: loaded on {w} GPU(s) in {:.1}s ({} layers: {} dense + {} MoE, {} MSA indexer layers, \
             attn_sharded={attn_sharded}, kv_dtype={kv_dtype:?}, kv_blocks={num_kv_blocks}x{block_size}, \
             MoE: {total_ru} resident-unified, {total_ti} tiered, {total_rr} raw-fallback)",
            t0.elapsed().as_secs_f32(),
            cfg.n_layers,
            cfg.n_dense_layers(),
            cfg.n_moe_layers(),
            idx_pools[0].iter().filter(|p| p.is_some()).count(),
        );

        let last_active_eids = vec![vec![Vec::new(); cfg.n_layers]; devs.len()];
        let last_overflow = vec![vec![false; cfg.n_layers]; devs.len()];
        Ok(Self {
            cfg,
            tp,
            devs,
            kv_pools,
            idx_pools,
            scs,
            ar_attn,
            ar_ffn,
            last_active_eids,
            last_overflow,
            hybrid,
            bus_tuner,
            scratch_arenas,
            seqs: HashMap::new(),
            free_blocks,
            num_kv_blocks,
            block_size,
            max_context,
            max_rows,
            score_cap,
            prof: std::env::var_os("TLLM_MINIMAX_PROF").is_some(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn scratch(
        s: &Arc<CudaStream>,
        c: &MiniMaxM3Config,
        layers: &[LayerW],
        lm_n_out: usize,
        r: usize,
        max_context: usize,
        block_size: usize,
        hybrid_on: bool,
    ) -> Result<Scratch> {
        let n = c.hidden;
        let hd = c.head_dim;
        let local_q = layers.iter().map(|l| l.local_q_heads).max().unwrap_or(1);
        let local_kv = layers.iter().map(|l| l.local_kv_heads).max().unwrap_or(1);
        let q_dim = local_q * hd;
        let kv_dim = local_kv * hd;
        let half = c.rope_dim / 2;
        let has_idx = layers.iter().any(|l| l.indexer.is_some());
        let idx_h = if has_idx { c.idx_heads } else { 1 };
        let idx_d = if has_idx { c.idx_dim } else { 1 };
        let idx_tk = if has_idx { c.idx_top_k.max(1) } else { 1 };
        let score_cap = if has_idx { max_context } else { 1 };
        let max_blocks = max_context.div_ceil(block_size.max(1)).max(1);
        let max_n_ff = layers
            .iter()
            .filter_map(|l| match &l.ffn {
                FfnW::Moe(mw) => Some(mw.n_ff),
                FfnW::Dense { .. } => None,
            })
            .max()
            .unwrap_or(1);
        let max_dense_or_sh = layers
            .iter()
            .map(|l| match &l.ffn {
                FfnW::Dense { n_ff, .. } => *n_ff,
                FfnW::Moe(mw) => mw.shared.as_ref().map_or(0, |sh| sh.n_ff),
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let tk = c.top_k.max(1);
        let ne = c.n_experts.max(1);
        let max_tiles = r * tk / 64 + ne + 1;
        let has_i8_moe = layers.iter().any(|l| {
            matches!(&l.ffn, FfnW::Moe(mw) if matches!(mw.experts, MoeExperts::ResidentUnified(_) | MoeExperts::Tiered { .. }))
        });
        let has_tiered =
            layers.iter().any(|l| matches!(&l.ffn, FfnW::Moe(mw) if matches!(mw.experts, MoeExperts::Tiered { .. })));
        let cpu_x_bytes = if has_tiered && hybrid_on { r * n * 4 } else { 0 };
        let i8_tiles = if has_i8_moe { Some(alloc_u(s, (ne + (r * tk).div_ceil(16) + 1) * 4)?) } else { None };
        let i8_up = if has_i8_moe { Some(alloc_f(s, r * tk * max_n_ff)?) } else { None };
        let act = |elems: usize| alloc_b(s, elems.div_ceil(32) * 40 + 64);

        Ok(Scratch {
            ids_in: alloc_u(s, r)?,
            x: alloc_f(s, r * n)?,
            xn: alloc_f(s, r * n)?,
            q_raw: alloc_f(s, r * q_dim)?,
            q: alloc_f(s, r * q_dim)?,
            k_raw: alloc_f(s, r * kv_dim)?,
            k: alloc_f(s, r * kv_dim)?,
            v: alloc_f(s, r * kv_dim)?,
            attn_out: alloc_f(s, r * q_dim)?,
            attn_proj: alloc_f(s, r * n)?,
            q_row: alloc_f(s, q_dim)?,
            attn_row: alloc_f(s, q_dim)?,
            cos: alloc_f(s, r * half)?,
            sin: alloc_f(s, r * half)?,
            slots: alloc_u(s, r)?,
            bt: alloc_u(s, r * max_blocks)?,
            seq_lens: alloc_u(s, r)?,
            idx_q_raw: alloc_f(s, r * idx_h * idx_d)?,
            idx_q: alloc_f(s, r * idx_h * idx_d)?,
            idx_k_raw: alloc_f(s, r * idx_d)?,
            idx_k: alloc_f(s, r * idx_d)?,
            idx_w: alloc_f(s, r * idx_h)?,
            idx_scores: alloc_f(s, r * score_cap)?,
            idx_sel: alloc_u(s, r * idx_tk)?,
            dsa_part: alloc_f(s, 16)?,
            dn_g: alloc_f(s, r * max_dense_or_sh)?,
            dn_u: alloc_f(s, r * max_dense_or_sh)?,
            dn_m: alloc_f(s, r * max_dense_or_sh)?,
            logits_r: alloc_f(s, r * ne)?,
            ids: alloc_u(s, r * tk)?,
            wts: alloc_f(s, r * tk)?,
            mid: alloc_f(s, r * tk * max_n_ff)?,
            pair_out: alloc_f(s, r * tk * n)?,
            order: alloc_u(s, r * tk)?,
            tiles: alloc_u(s, 3 * max_tiles)?,
            ntiles: alloc_u(s, 1)?,
            i8_tiles,
            i8_up,
            route_ov: RouteOverlap::new(s, r * tk, ne, cpu_x_bytes)?,
            ffn_out: alloc_f(s, r * n)?,
            a_xn: act(r * n)?,
            a_attn: act(r * q_dim)?,
            a_dn: act(r * max_dense_or_sh)?,
            a_mid: act(r * tk * max_n_ff)?,
            head: alloc_f(s, r * n)?,
            headn: alloc_f(s, r * n)?,
            logits: alloc_f(s, r * lm_n_out.max(c.vocab))?,
        })
    }

    /// Ensure `seq` has enough physical KV blocks for `target_len` tokens and return its table snapshot.
    fn ensure_seq_blocks(&mut self, seq: SeqId, target_len: usize) -> Result<Vec<u32>> {
        let need_blocks = target_len.div_ceil(self.block_size);
        let st = self.seqs.entry(seq).or_insert_with(|| SeqState { len: 0, blocks: Vec::new() });
        while st.blocks.len() < need_blocks {
            let blk = self.free_blocks.pop().with_context(|| {
                format!("minimax-m3: out of KV cache blocks (need {need_blocks}, pool has {})", self.num_kv_blocks)
            })?;
            st.blocks.push(blk);
        }
        Ok(st.blocks.clone())
    }
}

// ---------------------------------------------------------------------------------------------
// Per-rank forward helpers
// ---------------------------------------------------------------------------------------------

enum AttnMode<'a> {
    /// Single sequence of `rows` contiguous tokens starting at `start`.
    Single { start: usize },
    /// Batched single-token decode across `rows` distinct sequences.
    /// `sc.bt` holds `[rows, max_blocks_seq]` and `sc.seq_lens` holds `[rows]`.
    DecodeBatch { seq_lens: &'a [u32], max_len: u32, max_blocks_seq: u32, bt_rows: &'a [Vec<u32>] },
}

struct RankCtx<'a> {
    c: &'a MiniMaxM3Config,
    d: &'a DevW,
    k: &'a Kernels,
    block_size: usize,
    score_cap: usize,
}

impl RankCtx<'_> {
    fn s(&self) -> &Arc<CudaStream> {
        &self.d.s
    }

    fn pre(&self, a: &mut CudaSlice<u8>, x: &CudaSlice<f32>, n: usize, rows: usize) -> Result<bool> {
        if rows == 1 && n.is_multiple_of(32) {
            self.k.quantize_act_q8(a, x, (n / 32) as u32)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn mm(
        &self,
        w: &QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        act: &CudaSlice<u8>,
        ok: bool,
        rows: usize,
    ) -> Result<()> {
        let a = if ok && w.n_in.is_multiple_of(32) { Some(act) } else { None };
        if let Some(can) = &self.d.canon {
            if can.try_matmul(self.k, w, y, x, a, rows as u32)? {
                return Ok(());
            }
        }
        w.matmul(self.k, y, x, a, rows as u32)
    }

    fn swiglu(
        &self,
        out: &mut CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        n: usize,
        limit: f32,
    ) -> Result<()> {
        let alpha = self.c.swiglu_alpha;
        let n32 = n as u32;
        let mut lb = self.s().launch_builder(&self.d.mk.swiglu_oai);
        lb.arg(out).arg(gate).arg(up).arg(&n32).arg(&alpha).arg(&limit);
        // SAFETY: buffers hold >= `n` floats.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    fn swiglu_inplace(&self, out_gate: &mut CudaSlice<f32>, up: &CudaSlice<f32>, n: usize, limit: f32) -> Result<()> {
        let alpha = self.c.swiglu_alpha;
        let g_ptr = out_gate.device_ptr(self.s()).0;
        let n32 = n as u32;
        let mut lb = self.s().launch_builder(&self.d.mk.swiglu_oai);
        lb.arg(out_gate).arg(&g_ptr).arg(up).arg(&n32).arg(&alpha).arg(&limit);
        // SAFETY: `minimax_swiglu_oai_f32` is strictly elementwise, so aliasing `out` and `gate` is race-free.
        unsafe { lb.launch(cfg1((n32.div_ceil(256), 1), 256)) }?;
        Ok(())
    }

    /// MSA attention sublayer: reads `sc.xn`, writes projected output `[rows, hidden]` to `out_opt`
    /// (or directly into `sc.attn_proj` when `out_opt` is `None`).
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        sc: &mut Scratch,
        kv_pool: &mut PagedKvPool,
        idx_pool: Option<&mut CudaSlice<u8>>,
        il: usize,
        rows: usize,
        mode: AttnMode<'_>,
        out_opt: Option<&mut CudaSlice<f32>>,
    ) -> Result<()> {
        let c = self.c;
        let l = &self.d.layers[il];
        let (hd, lq, lkv) = (c.head_dim, l.local_q_heads, l.local_kv_heads);
        let q_dim = lq * hd;
        let _kv_dim = lkv * hd;
        let ok_xn = self.pre(&mut sc.a_xn, &sc.xn, c.hidden, rows)?;

        // Q / K / V projections + optional per-head QK-norm
        if let Some(qn) = &l.q_norm {
            self.mm(&l.wq, &mut sc.q_raw, &sc.xn, &sc.a_xn, ok_xn, rows)?;
            self.k.rms_norm(&mut sc.q, &sc.q_raw, qn, c.eps, (rows * lq) as u32, hd as u32)?;
        } else {
            self.mm(&l.wq, &mut sc.q, &sc.xn, &sc.a_xn, ok_xn, rows)?;
        }
        if let Some(kn) = &l.k_norm {
            self.mm(&l.wk, &mut sc.k_raw, &sc.xn, &sc.a_xn, ok_xn, rows)?;
            self.k.rms_norm(&mut sc.k, &sc.k_raw, kn, c.eps, (rows * lkv) as u32, hd as u32)?;
        } else {
            self.mm(&l.wk, &mut sc.k, &sc.xn, &sc.a_xn, ok_xn, rows)?;
        }
        self.mm(&l.wv, &mut sc.v, &sc.xn, &sc.a_xn, ok_xn, rows)?;

        // RoPE on Q and K (per-row cos/sin `[rows, rope_dim / 2]`)
        self.k.rope_partial(
            &mut sc.q,
            &sc.cos,
            &sc.sin,
            rows as u32,
            lq as u32,
            hd as u32,
            c.rope_dim as u32,
            c.rope_neox,
        )?;
        self.k.rope_partial(
            &mut sc.k,
            &sc.cos,
            &sc.sin,
            rows as u32,
            lkv as u32,
            hd as u32,
            c.rope_dim as u32,
            c.rope_neox,
        )?;

        // Write K/V into paged pool using per-row physical slots
        kv_pool.write_layer(self.k, il, &sc.k, &sc.v, &sc.slots, rows as u32)?;

        let bs = self.block_size as u32;
        let kv_code = kv_pool.dtype.code();
        let scale = 1.0 / (hd as f32).sqrt();

        // Optional sparse indexer (write keys always, score/select when any seq_len > idx_top_k)
        let used_sparse = if let (Some(ix), Some(ipool)) = (&l.indexer, idx_pool) {
            let (ih, idim, topk) = (c.idx_heads, c.idx_dim, c.idx_top_k);
            if ix.wq.n_in == c.hidden {
                self.mm(&ix.wq, &mut sc.idx_q_raw, &sc.xn, &sc.a_xn, ok_xn, rows)?;
            } else if ix.wq.n_in == q_dim {
                let ok_q = self.pre(&mut sc.a_attn, &sc.q, q_dim, rows)?;
                self.mm(&ix.wq, &mut sc.idx_q_raw, &sc.q, &sc.a_attn, ok_q, rows)?;
            } else {
                bail!(
                    "minimax-m3: layer {il} indexer.q n_in={} matches neither hidden={} nor q_dim={q_dim}",
                    ix.wq.n_in,
                    c.hidden
                );
            }
            if let Some(iqn) = &ix.q_norm {
                self.k.rms_norm(&mut sc.idx_q, &sc.idx_q_raw, iqn, c.eps, (rows * ih) as u32, idim as u32)?;
            } else {
                self.s().memcpy_dtod(
                    &sc.idx_q_raw.slice(0..rows * ih * idim),
                    &mut sc.idx_q.slice_mut(0..rows * ih * idim),
                )?;
            }
            self.mm(&ix.wk, &mut sc.idx_k_raw, &sc.xn, &sc.a_xn, ok_xn, rows)?;
            if let Some(ikn) = &ix.k_norm {
                self.k.rms_norm(&mut sc.idx_k, &sc.idx_k_raw, ikn, c.eps, rows as u32, idim as u32)?;
            } else {
                self.s().memcpy_dtod(&sc.idx_k_raw.slice(0..rows * idim), &mut sc.idx_k.slice_mut(0..rows * idim))?;
            }
            if c.rope_dim <= idim {
                self.k.rope_partial(
                    &mut sc.idx_q,
                    &sc.cos,
                    &sc.sin,
                    rows as u32,
                    ih as u32,
                    idim as u32,
                    c.rope_dim as u32,
                    c.rope_neox,
                )?;
                self.k.rope_partial(
                    &mut sc.idx_k,
                    &sc.cos,
                    &sc.sin,
                    rows as u32,
                    1,
                    idim as u32,
                    c.rope_dim as u32,
                    c.rope_neox,
                )?;
            }
            self.k.dsa_index_write_fp8(ipool, &sc.idx_k, &sc.slots, rows as u32, idim as u32)?;

            if let Some(pw) = &ix.proj {
                self.mm(pw, &mut sc.idx_w, &sc.xn, &sc.a_xn, ok_xn, rows)?;
            } else {
                let ones = vec![1.0f32; rows * ih];
                self.s().memcpy_htod(&ones, &mut sc.idx_w.slice_mut(0..rows * ih))?;
            }

            let w_scale = 1.0 / ((idim * ih) as f32).sqrt();
            match mode {
                AttnMode::Single { start } => {
                    let max_blocks_seq = (start + rows).div_ceil(self.block_size) as u32;
                    if start + rows <= topk {
                        // Entire chunk fits inside top_k: dense paged attention is mathematically exact.
                        false
                    } else {
                        if rows == 1 {
                            let seq_len = (start + 1) as u32;
                            self.k.dsa_index_multihead_score_fp8_row(
                                &mut sc.idx_scores,
                                &sc.idx_q,
                                &sc.idx_w,
                                ipool,
                                &sc.bt,
                                seq_len,
                                bs,
                                ih as u32,
                                idim as u32,
                                w_scale,
                                0,
                                0,
                            )?;
                            self.k.dsa_topk_select(&mut sc.idx_sel, &sc.idx_scores, seq_len, topk as u32)?;
                            self.k.paged_attn_dsa_sparse(
                                &mut sc.attn_out,
                                &sc.q,
                                &kv_pool.k_pools[il],
                                &kv_pool.v_pools[il],
                                &sc.bt,
                                &sc.idx_sel,
                                topk as u32,
                                bs,
                                lq as u32,
                                lkv as u32,
                                hd as u32,
                                scale,
                                0.0,
                                kv_code,
                            )?;
                        } else if start + 1 > topk
                            && Kernels::dsa_rows_supported(ih as u32, idim as u32, lq as u32, lkv as u32, hd as u32)
                        {
                            self.k.dsa_index_score_rows_fp8(
                                &mut sc.idx_scores,
                                &sc.idx_q,
                                &sc.idx_w,
                                ipool,
                                &sc.bt,
                                rows as u32,
                                self.score_cap as u32,
                                (start + 1) as u32,
                                0,
                                bs,
                                ih as u32,
                                idim as u32,
                                w_scale,
                            )?;
                            self.k.dsa_topk_select_rows(
                                &mut sc.idx_sel,
                                &sc.idx_scores,
                                rows as u32,
                                self.score_cap as u32,
                                (start + 1) as u32,
                                topk as u32,
                                topk as u32,
                                0,
                                None,
                            )?;
                            self.k.paged_attn_dsa_sparse_rows(
                                &mut sc.attn_out,
                                &mut sc.dsa_part,
                                &sc.q,
                                &kv_pool.k_pools[il],
                                &kv_pool.v_pools[il],
                                &sc.bt,
                                &sc.idx_sel,
                                topk as u32,
                                topk as u32,
                                rows as u32,
                                0,
                                1,
                                bs,
                                lq as u32,
                                lkv as u32,
                                hd as u32,
                                scale,
                                0.0,
                                kv_code,
                                0,
                                None,
                            )?;
                        } else {
                            // Straddling chunk (some rows <= top_k, some > top_k) or non-batched shape: exact per-row loop.
                            for r in 0..rows {
                                let seq_len = (start + r + 1) as u32;
                                self.s().memcpy_dtod(&sc.q.slice(r * q_dim..(r + 1) * q_dim), &mut sc.q_row)?;
                                if seq_len as usize <= topk {
                                    self.s().memcpy_htod(&[seq_len], &mut sc.seq_lens.slice_mut(0..1))?;
                                    self.k.paged_attn_decode(
                                        &mut sc.attn_row,
                                        &sc.q_row,
                                        &kv_pool.k_pools[il],
                                        &kv_pool.v_pools[il],
                                        &sc.bt,
                                        &sc.seq_lens,
                                        1,
                                        max_blocks_seq,
                                        bs,
                                        lq as u32,
                                        lkv as u32,
                                        hd as u32,
                                        scale,
                                        0,
                                        0.0,
                                        kv_code,
                                    )?;
                                } else {
                                    self.k.dsa_index_multihead_score_fp8_row(
                                        &mut sc.idx_scores,
                                        &sc.idx_q,
                                        &sc.idx_w,
                                        ipool,
                                        &sc.bt,
                                        seq_len,
                                        bs,
                                        ih as u32,
                                        idim as u32,
                                        w_scale,
                                        0,
                                        r as u32,
                                    )?;
                                    self.k.dsa_topk_select(&mut sc.idx_sel, &sc.idx_scores, seq_len, topk as u32)?;
                                    self.k.paged_attn_dsa_sparse(
                                        &mut sc.attn_row,
                                        &sc.q_row,
                                        &kv_pool.k_pools[il],
                                        &kv_pool.v_pools[il],
                                        &sc.bt,
                                        &sc.idx_sel,
                                        topk as u32,
                                        bs,
                                        lq as u32,
                                        lkv as u32,
                                        hd as u32,
                                        scale,
                                        0.0,
                                        kv_code,
                                    )?;
                                }
                                self.s().memcpy_dtod(
                                    &sc.attn_row,
                                    &mut sc.attn_out.slice_mut(r * q_dim..(r + 1) * q_dim),
                                )?;
                            }
                        }
                        true
                    }
                }
                AttnMode::DecodeBatch { seq_lens, max_len, max_blocks_seq, bt_rows } => {
                    if max_len as usize <= topk {
                        // Every sequence in the batch fits inside top_k: single batched dense paged decode.
                        false
                    } else if Kernels::dsa_rows_supported(ih as u32, idim as u32, lq as u32, lkv as u32, hd as u32) {
                        let s_stride = max_len;
                        // Rows with seq_lens[r] <= topk are skipped by score_seqs, filled with 0..seq_len by topk_select_rows,
                        // and clamped to min(topk, seq_lens[r]) by paged_attn_dsa_sparse_rows.
                        self.k.dsa_index_score_seqs_fp8(
                            &mut sc.idx_scores,
                            &sc.idx_q,
                            &sc.idx_w,
                            ipool,
                            &sc.bt,
                            &sc.seq_lens,
                            rows as u32,
                            max_len,
                            max_blocks_seq,
                            s_stride,
                            topk as u32,
                            bs,
                            ih as u32,
                            idim as u32,
                            w_scale,
                        )?;
                        self.k.dsa_topk_select_rows(
                            &mut sc.idx_sel,
                            &sc.idx_scores,
                            rows as u32,
                            s_stride,
                            0,
                            topk as u32,
                            topk as u32,
                            0,
                            Some(&sc.seq_lens),
                        )?;
                        self.k.paged_attn_dsa_sparse_rows(
                            &mut sc.attn_out,
                            &mut sc.dsa_part,
                            &sc.q,
                            &kv_pool.k_pools[il],
                            &kv_pool.v_pools[il],
                            &sc.bt,
                            &sc.idx_sel,
                            topk as u32,
                            topk as u32,
                            rows as u32,
                            0,
                            1,
                            bs,
                            lq as u32,
                            lkv as u32,
                            hd as u32,
                            scale,
                            0.0,
                            kv_code,
                            max_blocks_seq,
                            Some(&sc.seq_lens),
                        )?;
                        true
                    } else {
                        // Non-batched shape fallback: preserve `sc.bt`/`sc.seq_lens` for subsequent layers.
                        for r in 0..rows {
                            let sl = seq_lens[r];
                            let bt_r = self.s().clone_htod(bt_rows[r].as_slice())?;
                            self.s().memcpy_dtod(&sc.q.slice(r * q_dim..(r + 1) * q_dim), &mut sc.q_row)?;
                            if sl as usize <= topk {
                                let sl_dev = self.s().clone_htod(&[sl])?;
                                self.k.paged_attn_decode(
                                    &mut sc.attn_row,
                                    &sc.q_row,
                                    &kv_pool.k_pools[il],
                                    &kv_pool.v_pools[il],
                                    &bt_r,
                                    &sl_dev,
                                    1,
                                    bt_rows[r].len() as u32,
                                    bs,
                                    lq as u32,
                                    lkv as u32,
                                    hd as u32,
                                    scale,
                                    0,
                                    0.0,
                                    kv_code,
                                )?;
                            } else {
                                self.k.dsa_index_multihead_score_fp8_row(
                                    &mut sc.idx_scores,
                                    &sc.idx_q,
                                    &sc.idx_w,
                                    ipool,
                                    &bt_r,
                                    sl,
                                    bs,
                                    ih as u32,
                                    idim as u32,
                                    w_scale,
                                    0,
                                    r as u32,
                                )?;
                                self.k.dsa_topk_select(&mut sc.idx_sel, &sc.idx_scores, sl, topk as u32)?;
                                self.k.paged_attn_dsa_sparse(
                                    &mut sc.attn_row,
                                    &sc.q_row,
                                    &kv_pool.k_pools[il],
                                    &kv_pool.v_pools[il],
                                    &bt_r,
                                    &sc.idx_sel,
                                    topk as u32,
                                    bs,
                                    lq as u32,
                                    lkv as u32,
                                    hd as u32,
                                    scale,
                                    0.0,
                                    kv_code,
                                )?;
                            }
                            self.s()
                                .memcpy_dtod(&sc.attn_row, &mut sc.attn_out.slice_mut(r * q_dim..(r + 1) * q_dim))?;
                        }
                        true
                    }
                }
            }
        } else {
            false
        };

        if !used_sparse {
            match mode {
                AttnMode::Single { start } => {
                    let max_blocks_seq = (start + rows).div_ceil(self.block_size) as u32;
                    if rows == 1 {
                        let seq_len = (start + 1) as u32;
                        self.s().memcpy_htod(&[seq_len], &mut sc.seq_lens.slice_mut(0..1))?;
                        self.k.paged_attn_decode(
                            &mut sc.attn_out,
                            &sc.q,
                            &kv_pool.k_pools[il],
                            &kv_pool.v_pools[il],
                            &sc.bt,
                            &sc.seq_lens,
                            1,
                            max_blocks_seq,
                            bs,
                            lq as u32,
                            lkv as u32,
                            hd as u32,
                            scale,
                            0,
                            0.0,
                            kv_code,
                        )?;
                    } else {
                        self.k.paged_attn_prefill(
                            &mut sc.attn_out,
                            &sc.q,
                            &kv_pool.k_pools[il],
                            &kv_pool.v_pools[il],
                            &sc.bt,
                            start as u32,
                            rows as u32,
                            bs,
                            lq as u32,
                            lkv as u32,
                            hd as u32,
                            scale,
                            0,
                            0.0,
                            kv_code,
                        )?;
                    }
                }
                AttnMode::DecodeBatch { max_blocks_seq, .. } => {
                    self.k.paged_attn_decode(
                        &mut sc.attn_out,
                        &sc.q,
                        &kv_pool.k_pools[il],
                        &kv_pool.v_pools[il],
                        &sc.bt,
                        &sc.seq_lens,
                        rows as u32,
                        max_blocks_seq,
                        bs,
                        lq as u32,
                        lkv as u32,
                        hd as u32,
                        scale,
                        0,
                        0.0,
                        kv_code,
                    )?;
                }
            }
        }

        let ok_ao = self.pre(&mut sc.a_attn, &sc.attn_out, q_dim, rows)?;
        let out = out_opt.unwrap_or(&mut sc.attn_proj);
        self.mm(&l.wo, out, &sc.attn_out, &sc.a_attn, ok_ao, rows)
    }

    fn q8_experts(&self, n_ff: usize, gate: &Experts, up: &Experts, down: &Experts) -> bool {
        self.c.hidden.is_multiple_of(256)
            && n_ff.is_multiple_of(256)
            && [gate.ty, up.ty, down.ty]
                .iter()
                .all(|t| matches!(t, GgmlType::IQ2XXS | GgmlType::IQ3XXS | GgmlType::IQ2S | GgmlType::IQ3S))
    }

    fn run_unified_resident_moe(
        &self,
        sc: &mut Scratch,
        n_ff: usize,
        um: &UnifiedMoeLayer,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        a_xn_ready: bool,
        out_seeded: bool,
    ) -> Result<()> {
        let c = self.c;
        let i8m = self.d.i8moe.as_ref().context("minimax-m3: resident unified MoE requires I8MoeKernels")?;
        let i8_tiles = sc.i8_tiles.as_mut().context("minimax-m3: missing i8_tiles scratch")?;
        let i8_up = sc.i8_up.as_mut().context("minimax-m3: missing i8_up scratch")?;
        let gate = um.gate.as_ref().context("minimax-m3: unified MoE missing gate matrix")?;
        let n_pairs = rows * c.top_k;
        if !a_xn_ready {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.xn, (rows * c.hidden / 32) as u32)?;
        }
        let max_tiles = if rows == 1 {
            0
        } else {
            i8m.sort_pairs(self.s(), &mut sc.order, i8_tiles, &mut sc.ntiles, &sc.ids, c.n_experts, n_pairs)?
        };
        let ep_world = c.n_experts.div_ceil((self.d.e_hi - self.d.e_lo).max(1));
        gate.launch_with_world(
            i8m,
            self.s(),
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
            ep_world,
        )?;
        um.up.launch_with_world(
            i8m,
            self.s(),
            rows,
            i8_up,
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
            ep_world,
        )?;
        self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * n_ff, limit)?;
        self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * n_ff / 32) as u32)?;
        if !out_seeded {
            self.s().memset_zeros(&mut out.slice_mut(0..rows * c.hidden))?;
        }
        um.down.launch_with_world(
            i8m,
            self.s(),
            rows,
            out,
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
            ep_world,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_shared_into(
        &self,
        sc: &mut Scratch,
        sh: &SharedExpertW,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        ok_xn: bool,
    ) -> Result<()> {
        self.mm(&sh.gate, &mut sc.dn_g, &sc.xn, &sc.a_xn, ok_xn, rows)?;
        self.mm(&sh.up, &mut sc.dn_u, &sc.xn, &sc.a_xn, ok_xn, rows)?;
        self.swiglu(&mut sc.dn_m, &sc.dn_g, &sc.dn_u, rows * sh.n_ff, limit)?;
        let ok2 = self.pre(&mut sc.a_dn, &sc.dn_m, sh.n_ff, rows)?;
        self.mm(&sh.down, out, &sc.dn_m, &sc.a_dn, ok2, rows)
    }

    /// Execute a tiered [`UnifiedMoeLayer`] with LocalMaxxer (`hot.rs:1143-1240`) / Strata
    /// (`verify.cpp:5485-5640`) overlap:
    /// 1. Launch async D2H of routed expert IDs (+ weights when `rows == 1`) onto `d2h_stream`.
    /// 2. Overlap `quantize_act_q8` + dense shared expert (written directly into `out` on rank 0,
    ///    or `memset_zeros(out)` otherwise) on the compute stream before waiting on `d2h_done_ev`.
    /// 3. Wait only on `d2h_done_ev` so host LRU planning + async H2D staging run while the GPU
    ///    finishes the shared expert.
    /// 4. Use reusable `wave_ids_dev`/`wave_wts_dev` buffers, mask foreign/out-of-wave experts to
    ///    `u32::MAX`, and compute exact `wave_max_tiles` (eliminating ~75-95% of empty CTAs and
    ///    per-wave `cuMemAlloc`/`cuMemFree` churn that caused `B=5`/`B=32` collapse).
    #[allow(clippy::too_many_arguments)]
    fn launch_tiered_wave_subset(
        &self,
        sc: &mut Scratch,
        n_ff: usize,
        um_ref: &UnifiedMoeLayer,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        wave_eids: &[usize],
        pin_slot: usize,
        fast_unfiltered: bool,
        wts_loaded: &mut bool,
    ) -> Result<()> {
        let c = self.c;
        let i8m = self.d.i8moe.as_ref().context("minimax-m3: tiered MoE requires I8MoeKernels")?;
        let n_pairs = rows * c.top_k;
        let (e_lo, e_hi) = (self.d.e_lo, self.d.e_hi);
        let i8_tiles = sc.i8_tiles.as_mut().context("minimax-m3: missing i8_tiles scratch")?;
        let i8_up = sc.i8_up.as_mut().context("minimax-m3: missing i8_up scratch")?;
        let gate = um_ref.gate.as_ref().context("minimax-m3: tiered MoE missing gate matrix")?;
        if rows == 1 {
            if fast_unfiltered {
                let ep_world = c.n_experts.div_ceil((e_hi - e_lo).max(1));
                gate.launch_with_world(
                    i8m,
                    self.s(),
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
                    ep_world,
                )?;
                um_ref.up.launch_with_world(
                    i8m,
                    self.s(),
                    1,
                    i8_up,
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
                    ep_world,
                )?;
                self.swiglu_inplace(&mut sc.mid, i8_up, n_pairs * n_ff, limit)?;
                self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (n_pairs * n_ff / 32) as u32)?;
                um_ref.down.launch_with_world(
                    i8m,
                    self.s(),
                    1,
                    out,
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
                    ep_world,
                )?;
                return Ok(());
            }
            if !*wts_loaded {
                sc.route_ov.wts_host_tmp = self.s().clone_dtoh(&sc.wts.slice(0..n_pairs))?;
                *wts_loaded = true;
            }
            let gen = sc.route_ov.next_gen();
            for &e in wave_eids {
                if e < sc.route_ov.wave_seen.len() {
                    sc.route_ov.wave_seen[e] = gen;
                }
            }
            sc.route_ov.wave_ids_host.clear();
            sc.route_ov.wave_wts_host.clear();
            for (p, &eid) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                let e = eid as usize;
                if (e_lo..e_hi).contains(&e) && e < sc.route_ov.wave_seen.len() && sc.route_ov.wave_seen[e] == gen {
                    sc.route_ov.wave_ids_host.push(eid);
                    sc.route_ov.wave_wts_host.push(sc.route_ov.wts_host_tmp[p]);
                }
            }
            if sc.route_ov.wave_ids_host.is_empty() {
                return Ok(());
            }
            let wave_k = sc.route_ov.wave_ids_host.len();
            h2d_copy_async_slice(
                self.s(),
                &sc.route_ov.wave_ids_host,
                &mut sc.route_ov.wave_ids_pin[pin_slot],
                &mut sc.route_ov.wave_ids_dev,
            )?;
            h2d_copy_async_slice(
                self.s(),
                &sc.route_ov.wave_wts_host,
                &mut sc.route_ov.wave_wts_pin[pin_slot],
                &mut sc.route_ov.wave_wts_dev,
            )?;
            gate.launch(
                i8m,
                self.s(),
                1,
                &mut sc.mid,
                &sc.a_xn,
                &sc.route_ov.wave_ids_dev,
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
                self.s(),
                1,
                i8_up,
                &sc.a_xn,
                &sc.route_ov.wave_ids_dev,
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
            self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (wave_k * n_ff / 32) as u32)?;
            um_ref.down.launch(
                i8m,
                self.s(),
                1,
                out,
                &sc.a_mid,
                &sc.route_ov.wave_ids_dev,
                i8_tiles,
                &sc.ntiles,
                &sc.order,
                Some(&sc.route_ov.wave_wts_dev),
                wave_k,
                0,
                true,
                true,
            )?;
            return Ok(());
        }

        let gen = sc.route_ov.next_gen();
        for &e in wave_eids {
            if e < sc.route_ov.wave_seen.len() {
                sc.route_ov.wave_seen[e] = gen;
                sc.route_ov.wave_counts[e] = 0;
            }
        }
        sc.route_ov.wave_ids_host.clear();
        let mut max_pair = 0usize;
        let mut any_pair = false;
        for (p, &eid) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
            let e = eid as usize;
            if (e_lo..e_hi).contains(&e) && e < sc.route_ov.wave_seen.len() && sc.route_ov.wave_seen[e] == gen {
                sc.route_ov.wave_ids_host.push(eid);
                sc.route_ov.wave_counts[e] += 1;
                max_pair = p;
                any_pair = true;
            } else {
                sc.route_ov.wave_ids_host.push(u32::MAX);
            }
        }
        let mut exact_tiles = 0usize;
        for &e in wave_eids {
            if e < sc.route_ov.wave_counts.len() {
                let cnt = sc.route_ov.wave_counts[e];
                if cnt > 0 {
                    exact_tiles += cnt.div_ceil(16);
                    sc.route_ov.wave_counts[e] = 0;
                }
            }
        }
        if !any_pair || exact_tiles == 0 {
            return Ok(());
        }
        let active_span = (max_pair + 1) * n_ff;
        h2d_copy_async_slice(
            self.s(),
            &sc.route_ov.wave_ids_host,
            &mut sc.route_ov.wave_ids_pin[pin_slot],
            &mut sc.route_ov.wave_ids_dev,
        )?;
        let _ = i8m.sort_pairs(
            self.s(),
            &mut sc.order,
            i8_tiles,
            &mut sc.ntiles,
            &sc.route_ov.wave_ids_dev,
            c.n_experts,
            n_pairs,
        )?;
        gate.launch(
            i8m,
            self.s(),
            rows,
            &mut sc.mid,
            &sc.a_xn,
            &sc.route_ov.wave_ids_dev,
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
            self.s(),
            rows,
            i8_up,
            &sc.a_xn,
            &sc.route_ov.wave_ids_dev,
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
        self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (active_span / 32) as u32)?;
        um_ref.down.launch(
            i8m,
            self.s(),
            rows,
            out,
            &sc.a_mid,
            &sc.route_ov.wave_ids_dev,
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
    }

    fn launch_tiered_moe_phase_a(
        &self,
        sc: &mut Scratch,
        mw: &MoeW,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        rank0: bool,
    ) -> Result<(bool, bool)> {
        let c = self.c;
        let (tk, ne) = (c.top_k as u32, c.n_experts as u32);
        mw.router.matmul(self.k, &mut sc.logits_r, &sc.xn, None, rows as u32)?;
        self.k.moe_route_topk(
            &mut sc.ids,
            &mut sc.wts,
            &sc.logits_r,
            mw.bias.as_ref(),
            rows as u32,
            ne,
            tk,
            c.use_sigmoid,
            c.norm_weights,
            false,
            c.weights_scale,
        )?;
        let n_pairs = rows * c.top_k;
        let want_wts_async = sc.route_ov.wts_pin.is_available();
        let overlapped = if sc.route_ov.can_overlap() {
            let route_ev = sc.route_ov.route_done_ev.as_ref().unwrap();
            let d2h_ev = sc.route_ov.d2h_done_ev.as_ref().unwrap();
            route_ev.record(self.s())?;
            sc.route_ov.d2h_stream.wait(route_ev)?;
            sc.route_ov.ids_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.ids, 0, n_pairs, 0)?;
            if want_wts_async {
                sc.route_ov.wts_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.wts, 0, n_pairs, 0)?;
            }
            d2h_ev.record(&sc.route_ov.d2h_stream)?;
            true
        } else {
            false
        };
        let xn_q8_ok = c.hidden.is_multiple_of(32);
        if xn_q8_ok {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.xn, (rows * c.hidden / 32) as u32)?;
        }
        let shared = if rank0 { mw.shared.as_ref() } else { None };
        if let Some(sh) = shared {
            self.run_shared_into(sc, sh, out, rows, limit, rows == 1 && xn_q8_ok)?;
        } else {
            self.s().memset_zeros(&mut out.slice_mut(0..rows * c.hidden))?;
        }
        Ok((overlapped, want_wts_async && overlapped))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_unified_tiered_moe(
        &self,
        sc: &mut Scratch,
        n_ff: usize,
        unified: &RefCell<UnifiedMoeLayer>,
        expert_blob_bytes: usize,
        shared: Option<&SharedExpertW>,
        _hybrid: &mut HybridShareController,
        out: &mut CudaSlice<f32>,
        rows: usize,
        limit: f32,
        last_eids: &mut Vec<usize>,
        last_overflow: &mut bool,
    ) -> Result<()> {
        let c = self.c;
        let n_pairs = rows * c.top_k;
        let (e_lo, e_hi) = (self.d.e_lo, self.d.e_hi);
        let want_wts_async = sc.route_ov.wts_pin.is_available();
        let overlapped = if sc.route_ov.can_overlap() {
            let route_ev = sc.route_ov.route_done_ev.as_ref().unwrap();
            let d2h_ev = sc.route_ov.d2h_done_ev.as_ref().unwrap();
            route_ev.record(self.s())?;
            sc.route_ov.d2h_stream.wait(route_ev)?;
            sc.route_ov.ids_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.ids, 0, n_pairs, 0)?;
            if want_wts_async {
                sc.route_ov.wts_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.wts, 0, n_pairs, 0)?;
            }
            d2h_ev.record(&sc.route_ov.d2h_stream)?;
            true
        } else {
            false
        };
        let xn_q8_ok = c.hidden.is_multiple_of(32);
        if xn_q8_ok {
            self.k.quantize_act_q8(&mut sc.a_xn, &sc.xn, (rows * c.hidden / 32) as u32)?;
        }
        if let Some(sh) = shared {
            self.run_shared_into(sc, sh, out, rows, limit, rows == 1 && xn_q8_ok)?;
        } else {
            self.s().memset_zeros(&mut out.slice_mut(0..rows * c.hidden))?;
        }
        let mut wts_loaded = want_wts_async && overlapped;
        if overlapped {
            sc.route_ov.d2h_done_ev.as_ref().unwrap().synchronize()?;
            sc.route_ov.ids_host_tmp.clear();
            let src = unsafe { sc.route_ov.ids_pin.slice::<u32>(0, n_pairs) };
            sc.route_ov.ids_host_tmp.extend_from_slice(src);
            if wts_loaded {
                sc.route_ov.wts_host_tmp.clear();
                let wsrc = unsafe { sc.route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                sc.route_ov.wts_host_tmp.extend_from_slice(wsrc);
            }
        } else {
            sc.route_ov.ids_host_tmp = self.s().clone_dtoh(&sc.ids.slice(0..n_pairs))?;
        }
        let mut active_eids = Vec::with_capacity(n_pairs);
        for &eid in &sc.route_ov.ids_host_tmp[..n_pairs] {
            let e = eid as usize;
            if (e_lo..e_hi).contains(&e) {
                active_eids.push(e);
            }
        }
        if active_eids.is_empty() {
            last_eids.clear();
            *last_overflow = false;
            return Ok(());
        }
        let mut um = unified.borrow_mut();
        um.tracker.policy.gpu_only = true;
        let n_slots = um.tracker.n_slots();
        let ordered_unique = order_active_eids_for_fetch(
            &active_eids,
            last_eids,
            expert_blob_bytes,
            |e| um.tracker.resident_slot(e).is_some(),
            &mut sc.route_ov.wave_counts,
        );
        *last_overflow = ordered_unique.len() > n_slots;
        *last_eids =
            if *last_overflow { Vec::new() } else { cap_local_prefetch_eids(&ordered_unique, e_lo, e_hi, n_slots) };
        um.tracker.decay_step();
        let mut plan = um.tracker.plan_step(&ordered_unique);
        // Fence any prior lookahead prefetch before resident wave reads those slots.
        um.wait_loads(self.s())?;
        if !plan.load.is_empty() {
            let _ = um.stage_step_async(&plan.load, &[], None)?;
        }
        if !plan.active_resident.is_empty() {
            let res_eids: Vec<usize> = plan.active_resident.iter().map(|&(e, _)| e).collect();
            let fast = plan.load.is_empty() && plan.deferred_wave.is_empty();
            self.launch_tiered_wave_subset(sc, n_ff, &um, out, rows, limit, &res_eids, 0, fast, &mut wts_loaded)?;
        }
        if !plan.load.is_empty() {
            um.wait_loads(self.s())?;
            um.set_staged_ptrs_active(true);
            let miss_eids: Vec<usize> = plan.load.iter().map(|&(e, _)| e).collect();
            self.launch_tiered_wave_subset(sc, n_ff, &um, out, rows, limit, &miss_eids, 1, false, &mut wts_loaded)?;
            um.finish_miss_wave(self.s(), None, 0, false)?;
        }
        while !plan.deferred_wave.is_empty() {
            self.s().synchronize()?;
            let next = std::mem::take(&mut plan.deferred_wave);
            plan = um.stage_deferred_wave(self.s(), &next)?;
            let eids: Vec<usize> = plan.active_resident.iter().chain(&plan.load).map(|&(e, _)| e).collect();
            if eids.is_empty() {
                break;
            }
            self.launch_tiered_wave_subset(sc, n_ff, &um, out, rows, limit, &eids, 0, false, &mut wts_loaded)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moe(
        &self,
        sc: &mut Scratch,
        mw: &MoeW,
        out: &mut CudaSlice<f32>,
        rows: usize,
        rank0: bool,
        world: usize,
        hybrid: &mut HybridShareController,
        last_eids: &mut Vec<usize>,
        last_overflow: &mut bool,
    ) -> Result<()> {
        let c = self.c;
        let (d, nff, tk, ne) = (c.hidden as u32, mw.n_ff as u32, c.top_k as u32, c.n_experts as u32);
        let limit = c.swiglu_clamp.max(0.0);
        let shared = if rank0 { mw.shared.as_ref() } else { None };
        mw.router.matmul(self.k, &mut sc.logits_r, &sc.xn, None, rows as u32)?;
        self.k.moe_route_topk(
            &mut sc.ids,
            &mut sc.wts,
            &sc.logits_r,
            mw.bias.as_ref(),
            rows as u32,
            ne,
            tk,
            c.use_sigmoid,
            c.norm_weights,
            false,
            c.weights_scale,
        )?;
        match &mw.experts {
            MoeExperts::Pending => bail!("minimax-m3: MoE layer experts not initialized"),
            MoeExperts::ResidentUnified(um) => {
                let a_xn_ready = c.hidden.is_multiple_of(32);
                if a_xn_ready {
                    self.k.quantize_act_q8(&mut sc.a_xn, &sc.xn, (rows * c.hidden / 32) as u32)?;
                }
                let out_seeded = if let Some(sh) = shared {
                    self.run_shared_into(sc, sh, out, rows, limit, rows == 1 && a_xn_ready)?;
                    true
                } else {
                    false
                };
                self.run_unified_resident_moe(sc, mw.n_ff, um, out, rows, limit, a_xn_ready, out_seeded)?;
                return Ok(());
            }
            MoeExperts::Tiered { layer: unified, expert_blob_bytes, .. } => {
                self.run_unified_tiered_moe(
                    sc,
                    mw.n_ff,
                    unified,
                    *expert_blob_bytes,
                    shared,
                    hybrid,
                    out,
                    rows,
                    limit,
                    last_eids,
                    last_overflow,
                )?;
                return Ok(());
            }
            MoeExperts::ResidentRaw { gate, up, down } => {
                // In multi-GPU EP, raw fallback tables alias foreign experts to a local slot;
                // zero foreign routing weights before combine so each rank sums only its own slice.
                if world > 1 {
                    let n_pairs = rows * c.top_k;
                    self.s().synchronize()?;
                    let ids_h = self.s().clone_dtoh(&sc.ids.slice(0..n_pairs))?;
                    let mut wts_h = self.s().clone_dtoh(&sc.wts.slice(0..n_pairs))?;
                    for (p, &eid) in ids_h.iter().enumerate() {
                        let e = eid as usize;
                        if e < self.d.e_lo || e >= self.d.e_hi {
                            wts_h[p] = 0.0;
                        }
                    }
                    self.s().memcpy_htod(&wts_h, &mut sc.wts.slice_mut(0..n_pairs))?;
                }
                let grouped =
                    self.d.mk.moe_gemm.as_ref().filter(|_| {
                        rows >= GROUPED_MIN_ROWS && c.hidden.is_multiple_of(64) && mw.n_ff.is_multiple_of(64)
                    });
                if let Some(gemm) = grouped {
                    let npairs = (rows * c.top_k) as u32;
                    let max_tiles = npairs / 64 + ne + 1;
                    {
                        let mut lb = self.s().launch_builder(&self.d.mk.moe_sched);
                        lb.arg(&mut sc.order).arg(&mut sc.tiles).arg(&mut sc.ntiles).arg(&sc.ids).arg(&npairs).arg(&ne);
                        // SAFETY: one block; `order` holds `npairs`, `tiles` `3 * max_tiles` words.
                        unsafe { lb.launch(cfg1((1, 1), 512)) }?;
                    }
                    {
                        let (tyg, tyu, mode) = (gate.ty as u32, up.ty as u32, 0u32);
                        let mut lb = self.s().launch_builder(gemm);
                        lb.arg(&mut sc.mid).arg(&sc.xn).arg(&sc.order).arg(&sc.tiles).arg(&sc.ntiles).arg(&gate.ptrs);
                        lb.arg(&up.ptrs).arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&mode).arg(&limit);
                        // SAFETY: tile table built above; `mid` holds `npairs * n_ff`.
                        unsafe { lb.launch(cfg1((nff.div_ceil(64), max_tiles), 128)) }?;
                    }
                    {
                        let (ty, mode, lim) = (down.ty as u32, 1u32, 0.0f32);
                        let mut lb = self.s().launch_builder(gemm);
                        lb.arg(&mut sc.pair_out).arg(&sc.mid).arg(&sc.order).arg(&sc.tiles).arg(&sc.ntiles);
                        lb.arg(&down.ptrs).arg(&down.ptrs).arg(&nff).arg(&d).arg(&tk).arg(&ty).arg(&ty).arg(&mode);
                        lb.arg(&lim);
                        // SAFETY: `pair_out` holds `npairs * hidden`.
                        unsafe { lb.launch(cfg1((d.div_ceil(64), max_tiles), 128)) }?;
                    }
                } else if self.q8_experts(mw.n_ff, gate, up, down) {
                    self.k.quantize_act_q8(&mut sc.a_xn, &sc.xn, (rows * c.hidden / 32) as u32)?;
                    {
                        let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                        let mut lb = self.s().launch_builder(&self.d.mk.moe_up_q8);
                        lb.arg(&mut sc.mid).arg(&sc.a_xn).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                        lb.arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&limit);
                        // SAFETY: expert pointer tables hold `n_experts` valid device pointers.
                        unsafe { lb.launch(cfg1((nff.div_ceil(8), rows as u32 * tk), 256)) }?;
                    }
                    self.k.quantize_act_q8(&mut sc.a_mid, &sc.mid, (rows * c.top_k * mw.n_ff / 32) as u32)?;
                    let ty = down.ty as u32;
                    let mut lb = self.s().launch_builder(&self.d.mk.moe_down_q8);
                    lb.arg(&mut sc.pair_out).arg(&sc.a_mid).arg(&sc.ids).arg(&down.ptrs).arg(&nff).arg(&d).arg(&ty);
                    // SAFETY: `pair_out` holds `rows * top_k * hidden`.
                    unsafe { lb.launch(cfg1((d.div_ceil(8), rows as u32 * tk), 256)) }?;
                } else {
                    {
                        let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                        let mut lb = self.s().launch_builder(&self.d.mk.moe_up);
                        lb.arg(&mut sc.mid).arg(&sc.xn).arg(&sc.ids).arg(&gate.ptrs).arg(&up.ptrs);
                        lb.arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu).arg(&limit);
                        // SAFETY: expert pointer tables hold `n_experts` valid device pointers.
                        unsafe { lb.launch(cfg1((nff.div_ceil(8), rows as u32 * tk), 256)) }?;
                    }
                    let ty = down.ty as u32;
                    let mut lb = self.s().launch_builder(&self.d.mk.moe_down);
                    lb.arg(&mut sc.pair_out).arg(&sc.mid).arg(&sc.ids).arg(&down.ptrs).arg(&nff).arg(&d).arg(&ty);
                    // SAFETY: `pair_out` holds `rows * top_k * hidden`.
                    unsafe { lb.launch(cfg1((d.div_ceil(8), rows as u32 * tk), 256)) }?;
                }
                let mut lb = self.s().launch_builder(&self.d.mk.moe_combine);
                lb.arg(&mut *out).arg(&sc.pair_out).arg(&sc.wts).arg(&d).arg(&tk);
                // SAFETY: one thread per (row, channel).
                unsafe { lb.launch(cfg1((d.div_ceil(256), rows as u32), 256)) }?;
            }
        }
        if rank0 {
            if let Some(sh) = &mw.shared {
                let ok = self.pre(&mut sc.a_xn, &sc.xn, c.hidden, rows)?;
                self.mm(&sh.gate, &mut sc.dn_g, &sc.xn, &sc.a_xn, ok, rows)?;
                self.mm(&sh.up, &mut sc.dn_u, &sc.xn, &sc.a_xn, ok, rows)?;
                self.swiglu(&mut sc.dn_m, &sc.dn_g, &sc.dn_u, rows * sh.n_ff, limit)?;
                let ok2 = self.pre(&mut sc.a_dn, &sc.dn_m, sh.n_ff, rows)?;
                self.mm(&sh.down, &mut sc.ffn_out, &sc.dn_m, &sc.a_dn, ok2, rows)?;
                self.k.add_assign(out, &sc.ffn_out, (rows * c.hidden) as u32)?;
            }
        }
        Ok(())
    }

    fn dense_ffn(
        &self,
        sc: &mut Scratch,
        gate: &QuantWeight,
        up: &QuantWeight,
        down: &QuantWeight,
        n_ff: usize,
        rows: usize,
    ) -> Result<()> {
        let limit = self.c.swiglu_clamp.max(0.0);
        let ok = self.pre(&mut sc.a_xn, &sc.xn, self.c.hidden, rows)?;
        self.mm(gate, &mut sc.dn_g, &sc.xn, &sc.a_xn, ok, rows)?;
        self.mm(up, &mut sc.dn_u, &sc.xn, &sc.a_xn, ok, rows)?;
        self.swiglu(&mut sc.dn_m, &sc.dn_g, &sc.dn_u, rows * n_ff, limit)?;
        let ok2 = self.pre(&mut sc.a_dn, &sc.dn_m, n_ff, rows)?;
        self.mm(down, &mut sc.ffn_out, &sc.dn_m, &sc.a_dn, ok2, rows)
    }
}

// ---------------------------------------------------------------------------------------------
// Forward execution
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rows {
    None,
    Last,
    All,
}

impl MiniMaxM3Backend {
    fn build_rope_host(&self, start: usize, rows: usize) -> (Vec<f32>, Vec<f32>) {
        if self.cfg.rope_neox {
            rope_neox_tables_range(start, rows, self.cfg.rope_dim, self.cfg.rope_theta, None)
        } else {
            let (mut c, mut s) = rope_tables(start + rows, self.cfg.rope_dim, self.cfg.rope_theta);
            let half = self.cfg.rope_dim / 2;
            c.drain(0..start * half);
            s.drain(0..start * half);
            (c, s)
        }
    }

    fn build_rope_host_positions(&self, starts: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let half = self.cfg.rope_dim / 2;
        let mut cos = Vec::with_capacity(starts.len() * half);
        let mut sin = Vec::with_capacity(starts.len() * half);
        for &pos in starts {
            let (c, s) = self.build_rope_host(pos, 1);
            cos.extend_from_slice(&c);
            sin.extend_from_slice(&s);
        }
        (cos, sin)
    }

    fn run_chunk(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        start: usize,
        chunk_off: usize,
        overrides: &[(usize, Arc<Vec<f32>>)],
        want: Rows,
    ) -> Result<Vec<Vec<f32>>> {
        let rows = tokens.len();
        ensure!(rows >= 1 && rows <= self.max_rows, "minimax-m3: chunk of {rows} rows (max {})", self.max_rows);
        for &t in tokens {
            ensure!((t as usize) < self.cfg.vocab, "minimax-m3: token {t} >= vocab {}", self.cfg.vocab);
        }
        ensure!(
            start + rows <= self.max_context,
            "minimax-m3: context {} exceeds max_context {}",
            start + rows,
            self.max_context
        );
        let block_table = self.ensure_seq_blocks(seq, start + rows)?;
        let slots = self.kv_pools[0].build_slots(&block_table, start, rows)?;
        let (cos, sin) = self.build_rope_host(start, rows);
        let res = self.run_inner(tokens, start, chunk_off, &block_table, &slots, &cos, &sin, overrides, want)?;
        if let Some(st) = self.seqs.get_mut(&seq) {
            st.len = start + rows;
        }
        Ok(res)
    }

    #[allow(clippy::too_many_arguments)]
    /// Enqueue non-blocking async H2D prefetch for `il` (if it is `Tiered`) using the previous
    /// step's deduplicated local active experts capped to `n_slots`. Default ON (`TLLM_MINIMAX_PREFETCH=0` disables).
    fn prefetch_tiered_layer(d: &DevW, il: usize, last_eids: &[usize], last_overflow: bool) -> Result<()> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| std::env::var("TLLM_MINIMAX_PREFETCH").map_or(true, |v| v != "0"));
        if !enabled || last_overflow || last_eids.is_empty() || !d.tiered_layers.get(il).copied().unwrap_or(false) {
            return Ok(());
        }
        let FfnW::Moe(mw) = &d.layers[il].ffn else {
            return Ok(());
        };
        let MoeExperts::Tiered { layer: unified, .. } = &mw.experts else {
            return Ok(());
        };
        let mut um = unified.borrow_mut();
        let predicted = cap_local_prefetch_eids(last_eids, d.e_lo, d.e_hi, um.tracker.n_slots());
        if !predicted.is_empty() {
            let _ = um.prefetch_experts(&d.s, &predicted, DEFAULT_PREFETCH_LEAD_TICKS, &[])?;
        }
        Ok(())
    }

    /// Parallel 2-phase multi-GPU tiered MoE execution across all `w` ranks (SwiGLU-OAI activation).
    fn run_tiered_moe_layer_all_ranks(&mut self, il: usize, rows: usize) -> Result<()> {
        struct RankPlanState {
            plan: SlotPlan,
            wts_loaded: bool,
            h2d_queued: bool,
            scratch_bank: usize,
            cpu_x_async: bool,
            has_cpu_fb: bool,
            should_observe: bool,
        }

        let c = &self.cfg;
        let w = self.devs.len();
        let hidden = c.hidden;
        let n_pairs = rows * c.top_k;
        let x_elems = rows * hidden;
        let limit = c.swiglu_clamp.max(0.0);
        let alpha = c.swiglu_alpha;
        let act_kind = CpuActivation::SwigluOai { alpha, limit };

        // Phase A (all ranks, NO host sync): ffn_norm + router + async D2H (ids+wts) + quantize + shared expert.
        let mut phase_a: Vec<(bool, bool)> = Vec::with_capacity(w);
        for gi in 0..w {
            bind_ctx(&self.devs[gi].ctx, gi)?;
            let d = &self.devs[gi];
            let k = &self.tp.kernels[gi];
            let sc = &mut self.scs[gi];
            let rc = RankCtx { c, d, k, block_size: self.block_size, score_cap: self.score_cap };
            k.rms_norm(&mut sc.xn, &sc.x, &d.layers[il].ffn_norm, c.eps, rows as u32, hidden as u32)?;
            let FfnW::Moe(mw) = &d.layers[il].ffn else {
                bail!("minimax-m3: run_tiered_moe_layer_all_ranks called on dense layer {il}");
            };
            phase_a.push(rc.launch_tiered_moe_phase_a(sc, mw, &mut self.ar_ffn[gi], rows, limit, gi == 0)?);
        }

        // Phase B1: wait D2H, plan with BusShareTuner + TieredScratchArena, submit 4x parallel H2D,
        // and IMMEDIATELY launch 4x parallel resident GPU waves before calling `wait_loads`.
        let mut states: Vec<RankPlanState> = Vec::with_capacity(w);
        let mut any_cpu_fb = false;
        let mut any_observe = false;

        for gi in 0..w {
            bind_ctx(&self.devs[gi].ctx, gi)?;
            let (overlapped, mut wts_loaded) = phase_a[gi];
            let d = &self.devs[gi];
            let k = &self.tp.kernels[gi];
            let sc = &mut self.scs[gi];
            let (e_lo, e_hi) = (d.e_lo, d.e_hi);
            let rc = RankCtx { c, d, k, block_size: self.block_size, score_cap: self.score_cap };

            if overlapped {
                sc.route_ov.d2h_done_ev.as_ref().unwrap().synchronize()?;
                sc.route_ov.ids_host_tmp.clear();
                let src = unsafe { sc.route_ov.ids_pin.slice::<u32>(0, n_pairs) };
                sc.route_ov.ids_host_tmp.extend_from_slice(src);
                if wts_loaded {
                    sc.route_ov.wts_host_tmp.clear();
                    let wsrc = unsafe { sc.route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                    sc.route_ov.wts_host_tmp.extend_from_slice(wsrc);
                }
            } else {
                sc.route_ov.ids_host_tmp = d.s.clone_dtoh(&sc.ids.slice(0..n_pairs))?;
            }

            let mut active_eids = Vec::with_capacity(n_pairs);
            for &eid in &sc.route_ov.ids_host_tmp[..n_pairs] {
                let e = eid as usize;
                if (e_lo..e_hi).contains(&e) {
                    active_eids.push(e);
                }
            }
            sc.route_ov.cpu_fallback_eids.clear();
            if active_eids.is_empty() {
                self.last_active_eids[gi][il].clear();
                self.last_overflow[gi][il] = false;
                states.push(RankPlanState {
                    plan: SlotPlan::empty(),
                    wts_loaded,
                    h2d_queued: false,
                    scratch_bank: 0,
                    cpu_x_async: false,
                    has_cpu_fb: false,
                    should_observe: false,
                });
                continue;
            }
            if !hidden.is_multiple_of(32) {
                k.quantize_act_q8(&mut sc.a_xn, &sc.xn, (rows * hidden / 32) as u32)?;
            }

            let FfnW::Moe(mw) = &d.layers[il].ffn else {
                unreachable!();
            };
            let MoeExperts::Tiered { layer: unified, expert_blob_bytes, .. } = &mw.experts else {
                bail!("minimax-m3: run_tiered_moe_layer_all_ranks called on non-tiered layer {il}");
            };
            let mut um = unified.borrow_mut();
            let n_slots = um.tracker.n_slots();
            let scratch_cap = self.scratch_arenas[gi].cap();
            let ordered_unique = order_active_eids_for_fetch(
                &active_eids,
                &self.last_active_eids[gi][il],
                *expert_blob_bytes,
                |e| um.tracker.resident_slot(e).is_some(),
                &mut sc.route_ov.wave_counts,
            );
            self.last_overflow[gi][il] = ordered_unique.len() > n_slots + scratch_cap;
            self.last_active_eids[gi][il] = if self.last_overflow[gi][il] {
                Vec::new()
            } else {
                cap_local_prefetch_eids(&ordered_unique, e_lo, e_hi, n_slots)
            };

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
            let (gpu_budget, should_obs) = self.bus_tuner.split(rows, total_misses, cpu_cap_misses);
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
            for eid in plan.cpu_fallback.drain(..) {
                if !um.is_nvme() && um.can_cpu_execute(eid) {
                    sc.route_ov.cpu_fallback_eids.push(eid);
                } else {
                    plan.deferred_wave.push(eid);
                }
            }
            let has_cpu_fb = !sc.route_ov.cpu_fallback_eids.is_empty();
            any_cpu_fb |= has_cpu_fb;
            any_observe |= should_obs && has_cpu_fb && plan.has_gpu_misses();

            // Fence any prior lookahead prefetch on `h2d` BEFORE overwriting `last_h2d_ev_idx`
            // and BEFORE launching the resident wave on `d.s` (which reads prefetched slots!).
            um.wait_loads(&d.s)?;
            let (h2d_queued, scratch_bank) = if plan.has_gpu_misses() {
                um.stage_step_async(&plan.load, &plan.scratch_load, Some(&mut self.scratch_arenas[gi]))?
            } else {
                (false, 0)
            };

            let cpu_x_async = if has_cpu_fb && sc.route_ov.cpu_x_pin.is_available() {
                if let (Some(cpu_ev), Some(done_ev)) =
                    (sc.route_ov.cpu_ev.as_ref(), sc.route_ov.cpu_d2h_done_ev.as_ref())
                {
                    cpu_ev.record(&d.s)?;
                    sc.route_ov.d2h_stream.wait(cpu_ev)?;
                    sc.route_ov.cpu_x_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.xn, 0, x_elems, 0)?;
                    if !wts_loaded && sc.route_ov.wts_pin.is_available() {
                        sc.route_ov.wts_pin.copy_from_slice_async(&sc.route_ov.d2h_stream, &sc.wts, 0, n_pairs, 0)?;
                    }
                    done_ev.record(&sc.route_ov.d2h_stream)?;
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if !plan.active_resident.is_empty() {
                let res_eids: Vec<usize> = plan.active_resident.iter().map(|&(e, _)| e).collect();
                let fast_unfiltered = !h2d_queued && !has_cpu_fb && plan.deferred_wave.is_empty();
                rc.launch_tiered_wave_subset(
                    sc,
                    mw.n_ff,
                    &um,
                    &mut self.ar_ffn[gi],
                    rows,
                    limit,
                    &res_eids,
                    0,
                    fast_unfiltered,
                    &mut wts_loaded,
                )?;
            }

            states.push(RankPlanState {
                plan,
                wts_loaded,
                h2d_queued,
                scratch_bank,
                cpu_x_async,
                has_cpu_fb,
                should_observe: should_obs,
            });
        }

        // Phase B2: ONE merged 32-core AVX2 CPU batch across all ranks (SwiGLU-OAI!).
        if any_cpu_fb {
            let n_sb_x = hidden / QK_K;
            let mut rank_q8_acts: Vec<Vec<BlockQ8K>> = vec![Vec::new(); w];
            let mut rank_x_f32_fallback: Vec<Vec<f32>> = vec![Vec::new(); w];

            for gi in 0..w {
                if !states[gi].has_cpu_fb {
                    continue;
                }
                bind_ctx(&self.devs[gi].ctx, gi)?;
                let sc = &mut self.scs[gi];
                if states[gi].cpu_x_async {
                    sc.route_ov.cpu_d2h_done_ev.as_ref().unwrap().synchronize()?;
                    if !states[gi].wts_loaded && sc.route_ov.wts_pin.is_available() {
                        sc.route_ov.wts_host_tmp.clear();
                        let wsrc = unsafe { sc.route_ov.wts_pin.slice::<f32>(0, n_pairs) };
                        sc.route_ov.wts_host_tmp.extend_from_slice(wsrc);
                        states[gi].wts_loaded = true;
                    }
                    let x_slice = unsafe { sc.route_ov.cpu_x_pin.slice::<f32>(0, x_elems) };
                    if hidden.is_multiple_of(QK_K) {
                        rank_q8_acts[gi].resize(rows * n_sb_x, BlockQ8K::default());
                        for r in 0..rows {
                            act_quant_q8_k(
                                &x_slice[r * hidden..(r + 1) * hidden],
                                &mut rank_q8_acts[gi][r * n_sb_x..(r + 1) * n_sb_x],
                            );
                        }
                    } else {
                        rank_x_f32_fallback[gi].extend_from_slice(x_slice);
                    }
                } else {
                    let x_vec = self.devs[gi].s.clone_dtoh(&sc.xn.slice(0..x_elems))?;
                    if hidden.is_multiple_of(QK_K) {
                        rank_q8_acts[gi].resize(rows * n_sb_x, BlockQ8K::default());
                        for r in 0..rows {
                            act_quant_q8_k(
                                &x_vec[r * hidden..(r + 1) * hidden],
                                &mut rank_q8_acts[gi][r * n_sb_x..(r + 1) * n_sb_x],
                            );
                        }
                    } else {
                        rank_x_f32_fallback[gi] = x_vec;
                    }
                }
                if !states[gi].wts_loaded {
                    sc.route_ov.wts_host_tmp = self.devs[gi].s.clone_dtoh(&sc.wts.slice(0..n_pairs))?;
                    states[gi].wts_loaded = true;
                }
                sc.route_ov.cpu_partial_host.clear();
                sc.route_ov.cpu_partial_host.resize(x_elems, 0.0);
            }

            let um_refs: Vec<Option<(usize, std::cell::Ref<'_, UnifiedMoeLayer>)>> = (0..w)
                .map(|gi| {
                    if !states[gi].has_cpu_fb {
                        return None;
                    }
                    match &self.devs[gi].layers[il].ffn {
                        FfnW::Moe(mw) => match &mw.experts {
                            MoeExperts::Tiered { layer, .. } => Some((mw.n_ff, layer.borrow())),
                            _ => None,
                        },
                        _ => None,
                    }
                })
                .collect();

            let mut native_jobs: Vec<CpuMoeNativeJob<'_>> = Vec::new();
            let mut legacy_jobs: Vec<(usize, usize)> = Vec::new();
            for gi in 0..w {
                if !states[gi].has_cpu_fb {
                    continue;
                }
                let (n_ff, ref um) = *um_refs[gi].as_ref().expect("tiered layer");
                let sc = &self.scs[gi];
                let can_native_dims = hidden.is_multiple_of(QK_K) && n_ff.is_multiple_of(QK_K);
                for &eid in &sc.route_ov.cpu_fallback_eids {
                    if can_native_dims {
                        if let Some((g_raw, u_raw, d_raw)) = um.native_expert_views(eid) {
                            let mut tokens = Vec::new();
                            for (p, &id_u32) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                                if id_u32 as usize == eid {
                                    let row = p / c.top_k;
                                    let wt = sc.route_ov.wts_host_tmp[p];
                                    tokens.push((row, wt, &rank_q8_acts[gi][row * n_sb_x..(row + 1) * n_sb_x]));
                                }
                            }
                            if !tokens.is_empty() {
                                native_jobs.push(CpuMoeNativeJob {
                                    rank: gi,
                                    gate_raw: g_raw,
                                    up_raw: u_raw,
                                    down_raw: d_raw,
                                    hidden,
                                    n_ff,
                                    act_kind,
                                    tokens,
                                });
                            }
                            continue;
                        }
                    }
                    legacy_jobs.push((gi, eid));
                }
            }

            if !native_jobs.is_empty() {
                let mut partial_slices: Vec<&mut [f32]> =
                    self.scs.iter_mut().map(|sc| sc.route_ov.cpu_partial_host.as_mut_slice()).collect();
                cpu_moe_batch_native(&native_jobs, &mut partial_slices)?;
            }

            for (gi, eid) in legacy_jobs {
                let (n_ff, ref um) = *um_refs[gi].as_ref().expect("tiered layer");
                let sc = &mut self.scs[gi];
                let (
                    Some(UnifiedI8Matrix::Tiered(g_mat)),
                    UnifiedI8Matrix::Tiered(u_mat),
                    UnifiedI8Matrix::Tiered(d_mat),
                ) = (um.gate.as_ref(), &um.up, &um.down)
                else {
                    continue;
                };
                let x_slice: &[f32] = if !rank_x_f32_fallback[gi].is_empty() {
                    &rank_x_f32_fallback[gi]
                } else {
                    unsafe { sc.route_ov.cpu_x_pin.slice::<f32>(0, x_elems) }
                };
                sc.route_ov.cpu_row_wt_tmp.clear();
                for (p, &id_u32) in sc.route_ov.ids_host_tmp[..n_pairs].iter().enumerate() {
                    if id_u32 as usize == eid {
                        sc.route_ov.cpu_row_wt_tmp.push((p / c.top_k, sc.route_ov.wts_host_tmp[p]));
                    }
                }
                if sc.route_ov.cpu_row_wt_tmp.is_empty() {
                    continue;
                }
                let r_cnt = sc.route_ov.cpu_row_wt_tmp.len();
                let xs: Vec<&[f32]> =
                    sc.route_ov.cpu_row_wt_tmp.iter().map(|&(r, _)| &x_slice[r * hidden..(r + 1) * hidden]).collect();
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
                minimax_cpu_swiglu_oai_inplace(&mut g_bufs, &u_bufs, alpha, limit);
                let g_refs: Vec<&[f32]> = g_bufs.chunks_exact(n_ff).collect();
                let mut d_bufs = vec![0.0f32; r_cnt * hidden];
                {
                    let mut ds: Vec<&mut [f32]> = d_bufs.chunks_exact_mut(hidden).collect();
                    d_mat.cpu_matvec_expert_batch(eid, &g_refs, &mut ds)?;
                }
                for (ri, &(row, wt)) in sc.route_ov.cpu_row_wt_tmp.iter().enumerate() {
                    let dst = &mut sc.route_ov.cpu_partial_host[row * hidden..(row + 1) * hidden];
                    let src = &d_bufs[ri * hidden..(ri + 1) * hidden];
                    for (o, &dv) in dst.iter_mut().zip(src.iter()) {
                        *o += wt * dv;
                    }
                }
            }

            if any_observe {
                let any_bus_busy = (0..w).any(|gi| {
                    states[gi].should_observe
                        && states[gi].h2d_queued
                        && um_refs[gi].as_ref().is_some_and(|(_, u)| u.h2d_is_busy())
                });
                self.bus_tuner.observe(rows, any_bus_busy);
            }
            drop(um_refs);
        }

        // Phase B3: fence H2D, launch 4x parallel miss GPU waves, add CPU partials, prefetch il+1.
        for gi in 0..w {
            bind_ctx(&self.devs[gi].ctx, gi)?;
            let d = &self.devs[gi];
            let k = &self.tp.kernels[gi];
            let sc = &mut self.scs[gi];
            let rc = RankCtx { c, d, k, block_size: self.block_size, score_cap: self.score_cap };
            let st_r = &mut states[gi];

            if let FfnW::Moe(mw) = &d.layers[il].ffn {
                if let MoeExperts::Tiered { layer: unified, .. } = &mw.experts {
                    let mut um = unified.borrow_mut();
                    if st_r.h2d_queued {
                        um.wait_loads(&d.s)?;
                        um.set_staged_ptrs_active(true);
                        let miss_eids: Vec<usize> =
                            st_r.plan.load.iter().chain(&st_r.plan.scratch_load).map(|&(e, _)| e).collect();
                        rc.launch_tiered_wave_subset(
                            sc,
                            mw.n_ff,
                            &um,
                            &mut self.ar_ffn[gi],
                            rows,
                            limit,
                            &miss_eids,
                            1,
                            false,
                            &mut st_r.wts_loaded,
                        )?;
                        um.finish_miss_wave(
                            &d.s,
                            Some(&mut self.scratch_arenas[gi]),
                            st_r.scratch_bank,
                            !st_r.plan.scratch_load.is_empty(),
                        )?;
                    }
                    while !st_r.plan.deferred_wave.is_empty() {
                        ensure!(
                            um.tracker.n_slots() > 0,
                            "minimax-m3: deferred tiered experts remain with n_slots == 0"
                        );
                        d.s.synchronize()?;
                        let next = std::mem::take(&mut st_r.plan.deferred_wave);
                        st_r.plan = um.stage_deferred_wave(&d.s, &next)?;
                        let eids: Vec<usize> =
                            st_r.plan.active_resident.iter().chain(&st_r.plan.load).map(|&(e, _)| e).collect();
                        if eids.is_empty() {
                            break;
                        }
                        rc.launch_tiered_wave_subset(
                            sc,
                            mw.n_ff,
                            &um,
                            &mut self.ar_ffn[gi],
                            rows,
                            limit,
                            &eids,
                            0,
                            false,
                            &mut st_r.wts_loaded,
                        )?;
                    }
                }
            }

            if st_r.has_cpu_fb {
                h2d_copy_async_slice(
                    &d.s,
                    &sc.route_ov.cpu_partial_host[..x_elems],
                    &mut sc.route_ov.cpu_partial_pin,
                    &mut sc.ffn_out,
                )?;
                k.add_assign(&mut self.ar_ffn[gi], &sc.ffn_out, x_elems as u32)?;
            }

            if next_tiered_layer_idx(&self.devs[gi].tiered_layers, il + 1) == Some(il + 1) {
                Self::prefetch_tiered_layer(
                    &self.devs[gi],
                    il + 1,
                    &self.last_active_eids[gi][il + 1],
                    self.last_overflow[gi][il + 1],
                )?;
            }
        }
        Ok(())
    }

    fn run_inner(
        &mut self,
        tokens: &[u32],
        start: usize,
        chunk_off: usize,
        block_table: &[u32],
        slots: &[u32],
        cos: &[f32],
        sin: &[f32],
        overrides: &[(usize, Arc<Vec<f32>>)],
        want: Rows,
    ) -> Result<Vec<Vec<f32>>> {
        let w = self.devs.len();
        let rows = tokens.len();
        let n = self.cfg.hidden;
        let n_layers = self.cfg.n_layers;
        let half = self.cfg.rope_dim / 2;
        let t0 = std::time::Instant::now();
        let prof = self.prof;

        // Upload per-step inputs + embedding lookup on every rank.
        for gi in 0..w {
            bind_ctx(&self.devs[gi].ctx, gi)?;
            let d = &self.devs[gi];
            let k = &self.tp.kernels[gi];
            let sc = &mut self.scs[gi];
            let s = &d.s;
            s.memcpy_htod(tokens, &mut sc.ids_in.slice_mut(0..rows))?;
            s.memcpy_htod(slots, &mut sc.slots.slice_mut(0..rows))?;
            s.memcpy_htod(block_table, &mut sc.bt.slice_mut(0..block_table.len()))?;
            s.memcpy_htod(cos, &mut sc.cos.slice_mut(0..rows * half))?;
            s.memcpy_htod(sin, &mut sc.sin.slice_mut(0..rows * half))?;
            d.token_embd.gather(k, &mut sc.x, &sc.ids_in, rows as u32)?;
            for (off, flat) in overrides {
                for si in 0..flat.len() / n.max(1) {
                    let r = off + si;
                    if r >= chunk_off && r < chunk_off + rows {
                        let lr = r - chunk_off;
                        s.memcpy_htod(&flat[si * n..(si + 1) * n], &mut sc.x.slice_mut(lr * n..(lr + 1) * n))?;
                    }
                }
            }
        }

        let attn_sharded = self.devs[0].attn_sharded;
        for il in 0..n_layers {
            // ---- Attention sublayer (MSA) ----
            {
                let c = &self.cfg;
                for gi in 0..w {
                    bind_ctx(&self.devs[gi].ctx, gi)?;
                    let d = &self.devs[gi];
                    let k = &self.tp.kernels[gi];
                    let sc = &mut self.scs[gi];
                    let rc = RankCtx { c, d, k, block_size: self.block_size, score_cap: self.score_cap };
                    if il == 0 && d.tiered_layers.first().copied().unwrap_or(false) {
                        Self::prefetch_tiered_layer(d, 0, &self.last_active_eids[gi][0], self.last_overflow[gi][0])?;
                    }
                    k.rms_norm(&mut sc.xn, &sc.x, &d.layers[il].attn_norm, c.eps, rows as u32, n as u32)?;
                    let ipool = self.idx_pools[gi][il].as_mut();
                    let attn_dst = if attn_sharded { Some(&mut self.ar_attn[gi]) } else { None };
                    rc.attention(sc, &mut self.kv_pools[gi], ipool, il, rows, AttnMode::Single { start }, attn_dst)?;
                    if !attn_sharded {
                        k.add_assign(&mut sc.x, &sc.attn_proj, (rows * n) as u32)?;
                    }
                }
            }
            if attn_sharded {
                self.tp.all_reduce_sum(&mut self.ar_attn, (rows * n) as u32)?;
                for gi in 0..w {
                    bind_ctx(&self.devs[gi].ctx, gi)?;
                    let k = &self.tp.kernels[gi];
                    k.add_assign(&mut self.scs[gi].x, &self.ar_attn[gi], (rows * n) as u32)?;
                }
            }

            // ---- FFN / MoE sublayer ----
            let is_moe = self.cfg.is_moe(il);
            let layer_is_tiered = is_moe && self.devs.iter().all(|d| d.tiered_layers.get(il).copied().unwrap_or(false));
            if layer_is_tiered {
                self.run_tiered_moe_layer_all_ranks(il, rows)?;
            } else {
                let c = &self.cfg;
                for gi in 0..w {
                    bind_ctx(&self.devs[gi].ctx, gi)?;
                    let d = &self.devs[gi];
                    let k = &self.tp.kernels[gi];
                    let sc = &mut self.scs[gi];
                    let rc = RankCtx { c, d, k, block_size: self.block_size, score_cap: self.score_cap };
                    k.rms_norm(&mut sc.xn, &sc.x, &d.layers[il].ffn_norm, c.eps, rows as u32, n as u32)?;
                    match &d.layers[il].ffn {
                        FfnW::Dense { gate, up, down, n_ff } => {
                            rc.dense_ffn(sc, gate, up, down, *n_ff, rows)?;
                            k.add_assign(&mut sc.x, &sc.ffn_out, (rows * n) as u32)?;
                        }
                        FfnW::Moe(mw) => {
                            rc.moe(
                                sc,
                                mw,
                                &mut self.ar_ffn[gi],
                                rows,
                                gi == 0,
                                w,
                                &mut self.hybrid,
                                &mut self.last_active_eids[gi][il],
                                &mut self.last_overflow[gi][il],
                            )?;
                            if next_tiered_layer_idx(&self.devs[gi].tiered_layers, il + 1) == Some(il + 1) {
                                Self::prefetch_tiered_layer(
                                    &self.devs[gi],
                                    il + 1,
                                    &self.last_active_eids[gi][il + 1],
                                    self.last_overflow[gi][il + 1],
                                )?;
                            }
                        }
                    }
                }
            }
            if is_moe {
                self.tp.all_reduce_sum(&mut self.ar_ffn, (rows * n) as u32)?;
                for gi in 0..w {
                    bind_ctx(&self.devs[gi].ctx, gi)?;
                    let k = &self.tp.kernels[gi];
                    k.add_assign(&mut self.scs[gi].x, &self.ar_ffn[gi], (rows * n) as u32)?;
                }
            }
        }

        if want == Rows::None {
            for d in &self.devs {
                d.s.synchronize()?;
            }
            return Ok(Vec::new());
        }
        let c = &self.cfg;
        let (rows_sel, row0) = if want == Rows::All { (rows, 0) } else { (1, rows - 1) };
        bind_ctx(&self.devs[0].ctx, 0)?;
        let d = &self.devs[0];
        let k = &self.tp.kernels[0];
        let sc = &mut self.scs[0];
        d.s.memcpy_dtod(&sc.x.slice(row0 * n..(row0 + rows_sel) * n), &mut sc.head.slice_mut(0..rows_sel * n))?;
        k.rms_norm(&mut sc.headn, &sc.head, &d.output_norm, c.eps, rows_sel as u32, n as u32)?;
        let lm = d.lm.as_ref().unwrap_or(&d.token_embd);
        let lm_stride = d.lm_n_out;
        let mut lm_done = false;
        if let Some(can) = &d.canon {
            lm_done = can.try_matmul(k, lm, &mut sc.logits, &sc.headn, None, rows_sel as u32)?;
        }
        if !lm_done {
            lm.matmul(k, &mut sc.logits, &sc.headn, None, rows_sel as u32)?;
        }
        let out = d.s.clone_dtoh(&sc.logits.slice(0..rows_sel * lm_stride))?;
        d.s.synchronize()?;
        if prof {
            eprintln!("[minimax-m3] step of {rows} rows: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(out.chunks_exact(lm_stride).map(|r| r[..c.vocab].to_vec()).collect())
    }

    /// True batched single-token decode across `items.len() > 1` distinct sequences (with `items.len() <= max_rows`
    /// and no `embed_overrides`). Shares dense projections, router, shared expert, `UnifiedMoeLayer` (single PCIe H2D
    /// pass per tiered layer + `BM=16` `launch_grouped`), all-reduce, and LM head across all `B` rows.
    fn run_decode_batch(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let rows = items.len();
        ensure!(rows >= 1 && rows <= self.max_rows, "minimax-m3: decode batch of {rows} rows (max {})", self.max_rows);
        let mut tokens = Vec::with_capacity(rows);
        let mut starts = Vec::with_capacity(rows);
        let mut seq_lens = Vec::with_capacity(rows);
        for it in items {
            ensure!(it.tokens.len() == 1, "minimax-m3: decode batch expects 1 token per item, got {}", it.tokens.len());
            ensure!(it.embed_overrides.is_empty(), "minimax-m3: decode batch does not accept embed_overrides");
            let t = it.tokens[0];
            ensure!((t as usize) < self.cfg.vocab, "minimax-m3: token {t} >= vocab {}", self.cfg.vocab);
            ensure!(
                it.start_pos < self.max_context,
                "minimax-m3: context {} exceeds max_context {}",
                it.start_pos + 1,
                self.max_context
            );
            let st = self.seqs.get_mut(&it.seq).with_context(|| {
                format!("minimax-m3: sequence {} starts at {} without cached positions", it.seq, it.start_pos)
            })?;
            if it.start_pos > st.len {
                bail!(
                    "minimax-m3: sequence {} has {} cached positions, asked to continue at {}",
                    it.seq,
                    st.len,
                    it.start_pos
                );
            }
            st.len = st.len.min(it.start_pos);
            tokens.push(t);
            starts.push(it.start_pos);
            seq_lens.push((it.start_pos + 1) as u32);
        }

        let max_len = seq_lens.iter().copied().max().unwrap_or(0);
        let max_blocks_seq = max_len.div_ceil(self.block_size as u32).max(1);
        let mut bt_rows = Vec::with_capacity(rows);
        let mut bt_flat = vec![0u32; rows * max_blocks_seq as usize];
        let mut slots = Vec::with_capacity(rows);
        for (r, it) in items.iter().enumerate() {
            let bt = self.ensure_seq_blocks(it.seq, it.start_pos + 1)?;
            let row_slots = self.kv_pools[0].build_slots(&bt, it.start_pos, 1)?;
            slots.push(row_slots[0]);
            let copy_len = bt.len().min(max_blocks_seq as usize);
            let off = r * max_blocks_seq as usize;
            bt_flat[off..off + copy_len].copy_from_slice(&bt[..copy_len]);
            bt_rows.push(bt);
        }
        let (cos, sin) = self.build_rope_host_positions(&starts);
        let res = self.run_decode_batch_inner(
            items,
            &tokens,
            &seq_lens,
            max_len,
            max_blocks_seq,
            &bt_rows,
            &bt_flat,
            &slots,
            &cos,
            &sin,
        )?;
        for it in items {
            if let Some(st) = self.seqs.get_mut(&it.seq) {
                st.len = it.start_pos + 1;
            }
        }
        Ok(res)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decode_batch_inner(
        &mut self,
        items: &[ForwardItem],
        tokens: &[u32],
        seq_lens: &[u32],
        max_len: u32,
        max_blocks_seq: u32,
        bt_rows: &[Vec<u32>],
        bt_flat: &[u32],
        slots: &[u32],
        cos: &[f32],
        sin: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let w = self.devs.len();
        let rows = tokens.len();
        let n = self.cfg.hidden;
        let n_layers = self.cfg.n_layers;
        let half = self.cfg.rope_dim / 2;
        let t0 = std::time::Instant::now();
        let prof = self.prof;

        // Upload per-step batched inputs + embedding lookup on every rank.
        for gi in 0..w {
            bind_ctx(&self.devs[gi].ctx, gi)?;
            let d = &self.devs[gi];
            let k = &self.tp.kernels[gi];
            let sc = &mut self.scs[gi];
            let s = &d.s;
            s.memcpy_htod(tokens, &mut sc.ids_in.slice_mut(0..rows))?;
            s.memcpy_htod(slots, &mut sc.slots.slice_mut(0..rows))?;
            s.memcpy_htod(seq_lens, &mut sc.seq_lens.slice_mut(0..rows))?;
            s.memcpy_htod(bt_flat, &mut sc.bt.slice_mut(0..bt_flat.len()))?;
            s.memcpy_htod(cos, &mut sc.cos.slice_mut(0..rows * half))?;
            s.memcpy_htod(sin, &mut sc.sin.slice_mut(0..rows * half))?;
            d.token_embd.gather(k, &mut sc.x, &sc.ids_in, rows as u32)?;
        }

        let attn_sharded = self.devs[0].attn_sharded;
        for il in 0..n_layers {
            // ---- Attention sublayer (MSA, batched across B sequences) ----
            {
                let c = &self.cfg;
                for gi in 0..w {
                    bind_ctx(&self.devs[gi].ctx, gi)?;
                    let d = &self.devs[gi];
                    let k = &self.tp.kernels[gi];
                    let sc = &mut self.scs[gi];
                    let rc = RankCtx { c, d, k, block_size: self.block_size, score_cap: self.score_cap };
                    if il == 0 && d.tiered_layers.first().copied().unwrap_or(false) {
                        Self::prefetch_tiered_layer(d, 0, &self.last_active_eids[gi][0], self.last_overflow[gi][0])?;
                    }
                    k.rms_norm(&mut sc.xn, &sc.x, &d.layers[il].attn_norm, c.eps, rows as u32, n as u32)?;
                    let ipool = self.idx_pools[gi][il].as_mut();
                    let attn_dst = if attn_sharded { Some(&mut self.ar_attn[gi]) } else { None };
                    rc.attention(
                        sc,
                        &mut self.kv_pools[gi],
                        ipool,
                        il,
                        rows,
                        AttnMode::DecodeBatch { seq_lens, max_len, max_blocks_seq, bt_rows },
                        attn_dst,
                    )?;
                    if !attn_sharded {
                        k.add_assign(&mut sc.x, &sc.attn_proj, (rows * n) as u32)?;
                    }
                }
            }
            if attn_sharded {
                self.tp.all_reduce_sum(&mut self.ar_attn, (rows * n) as u32)?;
                for gi in 0..w {
                    bind_ctx(&self.devs[gi].ctx, gi)?;
                    let k = &self.tp.kernels[gi];
                    k.add_assign(&mut self.scs[gi].x, &self.ar_attn[gi], (rows * n) as u32)?;
                }
            }

            // ---- FFN / MoE sublayer (batched M = B) ----
            let is_moe = self.cfg.is_moe(il);
            let layer_is_tiered = is_moe && self.devs.iter().all(|d| d.tiered_layers.get(il).copied().unwrap_or(false));
            if layer_is_tiered {
                self.run_tiered_moe_layer_all_ranks(il, rows)?;
            } else {
                let c = &self.cfg;
                for gi in 0..w {
                    bind_ctx(&self.devs[gi].ctx, gi)?;
                    let d = &self.devs[gi];
                    let k = &self.tp.kernels[gi];
                    let sc = &mut self.scs[gi];
                    let rc = RankCtx { c, d, k, block_size: self.block_size, score_cap: self.score_cap };
                    k.rms_norm(&mut sc.xn, &sc.x, &d.layers[il].ffn_norm, c.eps, rows as u32, n as u32)?;
                    match &d.layers[il].ffn {
                        FfnW::Dense { gate, up, down, n_ff } => {
                            rc.dense_ffn(sc, gate, up, down, *n_ff, rows)?;
                            k.add_assign(&mut sc.x, &sc.ffn_out, (rows * n) as u32)?;
                        }
                        FfnW::Moe(mw) => {
                            rc.moe(
                                sc,
                                mw,
                                &mut self.ar_ffn[gi],
                                rows,
                                gi == 0,
                                w,
                                &mut self.hybrid,
                                &mut self.last_active_eids[gi][il],
                                &mut self.last_overflow[gi][il],
                            )?;
                            if next_tiered_layer_idx(&self.devs[gi].tiered_layers, il + 1) == Some(il + 1) {
                                Self::prefetch_tiered_layer(
                                    &self.devs[gi],
                                    il + 1,
                                    &self.last_active_eids[gi][il + 1],
                                    self.last_overflow[gi][il + 1],
                                )?;
                            }
                        }
                    }
                }
            }
            if is_moe {
                self.tp.all_reduce_sum(&mut self.ar_ffn, (rows * n) as u32)?;
                for gi in 0..w {
                    bind_ctx(&self.devs[gi].ctx, gi)?;
                    let k = &self.tp.kernels[gi];
                    k.add_assign(&mut self.scs[gi].x, &self.ar_ffn[gi], (rows * n) as u32)?;
                }
            }
        }

        if !items.iter().any(|it| it.need_logits) {
            for d in &self.devs {
                d.s.synchronize()?;
            }
            return Ok(Vec::new());
        }
        // ---- head (rank 0, batched M = B) ----
        let c = &self.cfg;
        bind_ctx(&self.devs[0].ctx, 0)?;
        let d = &self.devs[0];
        let k = &self.tp.kernels[0];
        let sc = &mut self.scs[0];
        k.rms_norm(&mut sc.headn, &sc.x, &d.output_norm, c.eps, rows as u32, n as u32)?;
        let lm = d.lm.as_ref().unwrap_or(&d.token_embd);
        let lm_stride = d.lm_n_out;
        let mut lm_done = false;
        if let Some(can) = &d.canon {
            lm_done = can.try_matmul(k, lm, &mut sc.logits, &sc.headn, None, rows as u32)?;
        }
        if !lm_done {
            lm.matmul(k, &mut sc.logits, &sc.headn, None, rows as u32)?;
        }
        let out = d.s.clone_dtoh(&sc.logits.slice(0..rows * lm_stride))?;
        d.s.synchronize()?;
        if prof {
            eprintln!("[minimax-m3] decode batch of {rows} rows: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(out
            .chunks_exact(lm_stride)
            .zip(items.iter())
            .filter(|(_, it)| it.need_logits)
            .map(|(row, _)| row[..c.vocab].to_vec())
            .collect())
    }

    fn run_item(&mut self, it: &ForwardItem, tokens: &[u32], start: usize, want: Rows) -> Result<Vec<Vec<f32>>> {
        if let Some(st) = self.seqs.get_mut(&it.seq) {
            if start > st.len {
                bail!("minimax-m3: sequence {} has {} cached positions, asked to continue at {start}", it.seq, st.len);
            }
            st.len = st.len.min(start);
        } else if start != 0 {
            bail!("minimax-m3: sequence {} starts at {start} without cached positions", it.seq);
        }
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + self.max_rows).min(tokens.len());
            let last = end == tokens.len();
            let w = match want {
                Rows::All => Rows::All,
                Rows::Last if last => Rows::Last,
                _ => Rows::None,
            };
            let rows = self.run_chunk(it.seq, &tokens[off..end], start + off, off, &it.embed_overrides, w)?;
            out.extend(rows);
            off = end;
        }
        Ok(out)
    }
}

impl Backend for MiniMaxM3Backend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            num_kv_blocks: self.num_kv_blocks,
            block_size: self.block_size,
            vocab: self.cfg.vocab,
            max_context: self.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let all_single_decode = items.len() > 1 && {
            let mut seen = std::collections::HashSet::with_capacity(items.len());
            items.iter().all(|it| {
                it.tokens.len() == 1
                    && it.embed_overrides.is_empty()
                    && seen.insert(it.seq)
                    && self.seqs.get(&it.seq).is_some_and(|st| it.start_pos <= st.len)
            })
        };
        if all_single_decode {
            let mut res = Vec::with_capacity(items.len());
            for chunk in items.chunks(self.max_rows) {
                if chunk.len() == 1 {
                    let it = &chunk[0];
                    let want = if it.need_logits { Rows::Last } else { Rows::None };
                    let mut rows = self.run_item(it, &it.tokens, it.start_pos, want)?;
                    if it.need_logits {
                        res.push(rows.pop().context("minimax-m3: no logits row")?);
                    }
                } else {
                    res.extend(self.run_decode_batch(chunk)?);
                }
            }
            return Ok(res);
        }
        let mut res = Vec::new();
        for it in items {
            ensure!(!it.tokens.is_empty(), "minimax-m3: empty chunk");
            let want = if it.need_logits { Rows::Last } else { Rows::None };
            let mut rows = self.run_item(it, &it.tokens, it.start_pos, want)?;
            if it.need_logits {
                res.push(rows.pop().context("minimax-m3: no logits row")?);
            }
        }
        Ok(res)
    }

    fn verify_draft(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let it = ForwardItem {
            seq,
            tokens: tokens.to_vec(),
            start_pos,
            block_table: block_table.to_vec(),
            need_logits: true,
            embed_overrides: vec![],
        };
        self.run_item(&it, tokens, start_pos, Rows::All)
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("MiniMax-M3 is a chat/completion model; use /v1/chat/completions")
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        if let Some(st) = self.seqs.get_mut(&seq) {
            st.len = st.len.min(new_computed_len);
            let keep = new_computed_len.div_ceil(self.block_size);
            while st.blocks.len() > keep {
                if let Some(blk) = st.blocks.pop() {
                    self.free_blocks.push(blk);
                }
            }
        }
    }

    fn release(&mut self, seq: SeqId) {
        if let Some(st) = self.seqs.remove(&seq) {
            self.free_blocks.extend(st.blocks);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use tllm_gguf::write::Builder;

    fn build_minimax_m3_meta_gguf() -> Gguf {
        let a = "minimax-m3";
        // Exact metadata dumped from `unsloth/MiniMax-M3.1-Flash-GGUF`
        // (`MiniMax-M3.1-Flash-UD-IQ1_M-00001-of-00004.gguf`). Note `attention.indexer.types`
        // is absent and `attention.indexer.top_k = 16` is in blocks of `block_size = 128`.
        let bytes = Builder::new()
            .kv("general.architecture", Value::String(a.into()))
            .kv(&format!("{a}.block_count"), Value::U32(60))
            .kv(&format!("{a}.context_length"), Value::U32(1_048_576))
            .kv(&format!("{a}.embedding_length"), Value::U32(6144))
            .kv(&format!("{a}.feed_forward_length"), Value::U32(12288))
            .kv(&format!("{a}.attention.head_count"), Value::U32(64))
            .kv(&format!("{a}.attention.head_count_kv"), Value::U32(4))
            .kv(&format!("{a}.rope.freq_base"), Value::F32(10_000_000.0))
            .kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6))
            .kv(&format!("{a}.expert_count"), Value::U32(128))
            .kv(&format!("{a}.expert_used_count"), Value::U32(4))
            .kv(&format!("{a}.expert_gating_func"), Value::U32(2))
            .kv(&format!("{a}.attention.key_length"), Value::U32(128))
            .kv(&format!("{a}.attention.value_length"), Value::U32(128))
            .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(3072))
            .kv(&format!("{a}.rope.dimension_count"), Value::U32(64))
            .kv(&format!("{a}.expert_shared_count"), Value::U32(1))
            .kv(&format!("{a}.expert_weights_scale"), Value::F32(2.0))
            .kv(&format!("{a}.expert_weights_norm"), Value::Bool(true))
            .kv(&format!("{a}.attention.indexer.head_count"), Value::U32(4))
            .kv(&format!("{a}.attention.indexer.key_length"), Value::U32(128))
            .kv(&format!("{a}.attention.indexer.top_k"), Value::U32(16))
            .kv(&format!("{a}.attention.indexer.block_size"), Value::U32(128))
            .kv(&format!("{a}.attention.indexer.local_blocks"), Value::U32(1))
            .kv(&format!("{a}.leading_dense_block_count"), Value::U32(3))
            .kv(&format!("{a}.vocab_size"), Value::U32(200_000))
            .tensor("token_embd.weight", &[6144, 1], GgmlType::BF16, vec![0; 6144 * 2])
            .build();
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test synthetic GGUF fixture
        let path = std::env::temp_dir().join(format!("tllm-minimax-m3-test-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let g = Gguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        g
    }

    #[test]
    fn minimax_m3_config_parses_real_unsloth_header_and_scratch() {
        let g = build_minimax_m3_meta_gguf();
        let c = MiniMaxM3Config::from_gguf(&g).unwrap();
        assert_eq!(c.n_layers, 60);
        assert_eq!(c.hidden, 6144);
        assert_eq!(c.vocab, 200_000);
        assert_eq!(c.max_context, 1_048_576);
        assert_eq!((c.n_heads, c.max_kv_heads(), c.head_dim), (64, 4, 128));
        assert_eq!(c.rope_dim, 64);
        assert_eq!(c.rope_theta, 10_000_000.0);
        assert!((c.eps - 1e-6).abs() < 1e-9);
        assert_eq!((c.idx_top_k, c.idx_block_size, c.idx_local_blocks, c.idx_dim, c.idx_heads), (2048, 128, 1, 128, 4));
        // Missing `attention.indexer.types` defaults all layers with `idx_top_k > 0` to enabled.
        assert_eq!(c.n_indexer_layers(), 60);
        assert!(c.has_indexer(0) && c.has_indexer(59));
        assert_eq!(c.n_leading_dense, 3);
        assert_eq!(c.n_dense_layers(), 3);
        assert_eq!(c.n_moe_layers(), 57);
        assert!(!c.is_moe(0) && !c.is_moe(2) && c.is_moe(3) && c.is_moe(59));
        assert_eq!((c.n_experts, c.top_k, c.n_shared), (128, 4, 1));
        assert_eq!(c.max_dense_ff(), 12288);
        assert_eq!(c.max_expert_ff(), 3072);
        assert_eq!(c.shared_ff_len, 3072);
        assert!(c.use_sigmoid);
        assert!(c.norm_weights);
        assert_eq!(c.weights_scale, 2.0);
        assert!((c.swiglu_alpha - 1.702).abs() < 1e-6);
        assert!((c.swiglu_clamp - 7.0).abs() < 1e-6);

        // Scratch estimate sanity for single-GPU (64Q/4KV) and TP4 (16Q/1KV) at 32k ctx, max_rows=512.
        let s1 = estimate_minimax_m3_scratch_bytes(&c, 64, 4, 3072, 12288, 512, 32_768, 64);
        let s4 = estimate_minimax_m3_scratch_bytes(&c, 16, 1, 3072, 12288, 512, 32_768, 64);
        assert!(s1 > s4, "sharded attention scratch ({s4}) must be smaller than unsharded ({s1})");
        assert!(s1 > 128u64 << 20);
        assert!(s1 < 2u64 << 30, "unexpectedly large scratch estimate: {s1} B");
    }

    #[test]
    fn minimax_m3_config_preserves_explicit_indexer_types_and_clamps_top_k() {
        let a = "minimax-m3";
        let n_layers = 60usize;
        let idx_types: Vec<Value> = (0..n_layers).map(|i| Value::Bool(i % 2 == 0)).collect();
        let bytes = Builder::new()
            .kv("general.architecture", Value::String(a.into()))
            .kv(&format!("{a}.block_count"), Value::U32(n_layers as u32))
            .kv(&format!("{a}.context_length"), Value::U32(1024))
            .kv(&format!("{a}.embedding_length"), Value::U32(6144))
            .kv(&format!("{a}.attention.head_count"), Value::U32(64))
            .kv(&format!("{a}.attention.head_count_kv"), Value::U32(4))
            .kv(&format!("{a}.attention.key_length"), Value::U32(128))
            .kv(&format!("{a}.attention.indexer.head_count"), Value::U32(4))
            .kv(&format!("{a}.attention.indexer.key_length"), Value::U32(128))
            .kv(&format!("{a}.attention.indexer.top_k"), Value::U32(16))
            .kv(&format!("{a}.attention.indexer.block_size"), Value::U32(128))
            .kv(&format!("{a}.attention.indexer.local_blocks"), Value::U32(1))
            .kv(&format!("{a}.attention.indexer.types"), Value::Array(idx_types))
            .kv(&format!("{a}.leading_dense_block_count"), Value::U32(3))
            .kv(&format!("{a}.feed_forward_length"), Value::U32(12288))
            .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(3072))
            .kv(&format!("{a}.expert_count"), Value::U32(128))
            .kv(&format!("{a}.expert_used_count"), Value::U32(4))
            .kv(&format!("{a}.vocab_size"), Value::U32(200_000))
            .build();
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test synthetic GGUF fixture
        let path = std::env::temp_dir().join(format!("tllm-minimax-m3-idx-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let g = Gguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let c = MiniMaxM3Config::from_gguf(&g).unwrap();
        assert_eq!((c.idx_top_k, c.idx_block_size, c.idx_local_blocks), (1024, 128, 1));
        assert_eq!(c.n_indexer_layers(), 30);
        assert!(c.has_indexer(0) && !c.has_indexer(1));
    }

    #[test]
    fn minimax_m3_config_accepts_all_arch_aliases() {
        for alias in ["minimax-m3", "minimax_m3", "minimax_m3_flash", "minimax-m3-flash"] {
            let bytes = Builder::new()
                .kv("general.architecture", Value::String(alias.into()))
                .kv(&format!("{alias}.block_count"), Value::U32(60))
                .kv(&format!("{alias}.embedding_length"), Value::U32(256))
                .kv(&format!("{alias}.attention.head_count"), Value::U32(8))
                .kv(&format!("{alias}.attention.head_count_kv"), Value::U32(2))
                .kv(&format!("{alias}.attention.key_length"), Value::U32(32))
                .kv(&format!("{alias}.attention.indexer.top_k"), Value::U32(128))
                .kv(&format!("{alias}.attention.indexer.key_length"), Value::U32(32))
                .kv(
                    &format!("{alias}.attention.indexer.types"),
                    Value::Array((0..60).map(|_| Value::Bool(true)).collect()),
                )
                .kv(&format!("{alias}.leading_dense_block_count"), Value::U32(3))
                .kv(&format!("{alias}.feed_forward_length"), Value::U32(512))
                .kv(&format!("{alias}.expert_feed_forward_length"), Value::U32(256))
                .kv(&format!("{alias}.expert_count"), Value::U32(128))
                .kv(&format!("{alias}.expert_used_count"), Value::U32(4))
                .kv(&format!("{alias}.expert_shared_count"), Value::U32(1))
                .kv(&format!("{alias}.vocab_size"), Value::U32(128))
                .build();
            // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test synthetic GGUF fixture
            let path = std::env::temp_dir().join(format!("tllm-mm3-alias-{alias}-{}.gguf", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            let g = Gguf::open(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            let c = MiniMaxM3Config::from_gguf(&g).unwrap();
            assert_eq!(c.n_layers, 60);
            assert_eq!((c.idx_top_k, c.idx_block_size, c.idx_local_blocks), (128, 1, 0));
            assert_eq!(c.n_indexer_layers(), 60);
            assert_eq!((c.n_dense_layers(), c.n_moe_layers()), (3, 57));
        }
    }

    #[test]
    fn order_active_eids_orders_misses_and_clears_counts() {
        let mut counts = vec![0usize; 16];
        // Resident hits: 2 (x1), 7 (x2).
        // Cold misses: 9 (x1, prev), 4 (x3), 5 (x1, not prev), 1 (x1, prev).
        let active = [9, 4, 2, 4, 7, 5, 4, 7, 1, 99];
        let prev = [1, 9];
        let ordered = order_active_eids_for_fetch(&active, &prev, 1024, |e| e == 2 || e == 7, &mut counts);
        // Hits stay first in first-seen order (2, 7); misses ordered by (count desc, prev desc, eid asc).
        assert_eq!(ordered, vec![2, 7, 4, 1, 9, 5]);
        assert!(counts.iter().all(|&c| c == 0));

        // While gpu_only=true, HybridShareController preserves LocalMaxxer default policy values.
        let hybrid = HybridShareController::new(24.0, 1.0, true);
        let mut policy = TieredSlotPolicy::default();
        hybrid.apply_to_policy(&mut policy);
        assert!(policy.gpu_only);
        assert_eq!(policy.decay, TieredSlotPolicy::default().decay);
        assert_eq!(policy.margin, TieredSlotPolicy::default().margin);
        assert_eq!(dynamic_eviction_params(0.0, 24.0), (0.0, 0.70));
    }

    #[test]
    fn minimax_cpu_swiglu_oai_matches_ptx_semantics() {
        let alpha = 1.702f32;
        let limit = 7.0f32;
        // Pre-SiLU upper-only clamp on gate (negative gate stays unclamped), symmetric clamp on up, +1 bias.
        let mut g = vec![10.0f32, -10.0, 1.5];
        let u = vec![12.0f32, -12.0, 0.5];
        minimax_cpu_swiglu_oai_inplace(&mut g, &u, alpha, limit);
        let exp0 = (7.0f32 / (1.0 + (-alpha * 7.0).exp())) * (7.0 + 1.0);
        let exp1 = (-10.0f32 / (1.0 + (-alpha * -10.0).exp())) * (-7.0 + 1.0);
        let exp2 = (1.5f32 / (1.0 + (-alpha * 1.5).exp())) * (0.5 + 1.0);
        assert!((g[0] - exp0).abs() < 1e-5, "got {} want {}", g[0], exp0);
        assert!((g[1] - exp1).abs() < 1e-5, "got {} want {}", g[1], exp1);
        assert!((g[2] - exp2).abs() < 1e-5, "got {} want {}", g[2], exp2);

        // limit == 0.0 disables clamping while preserving alpha and +1 bias.
        let mut g0 = vec![10.0f32];
        minimax_cpu_swiglu_oai_inplace(&mut g0, &[12.0], alpha, 0.0);
        let exp_unclamped = (10.0f32 / (1.0 + (-alpha * 10.0).exp())) * (12.0 + 1.0);
        assert!((g0[0] - exp_unclamped).abs() < 1e-4, "got {} want {}", g0[0], exp_unclamped);
    }
}
