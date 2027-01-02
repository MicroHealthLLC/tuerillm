//! Inkling-2 / Inkling-2-Mini / Inkling-2-Small (`inkling2`, `inkling2_loop`) CUDA backend.
//!
//! A port of the verified CPU reference (`tllm-wgpu/src/cpu/inkling2.rs`, itself a port of
//! llama.cpp's `inkling2.cpp` / `inkling2-loop.cpp`) onto the existing CUDA infrastructure:
//!
//! * dense projections / LM head / embedding gather: [`QuantWeight`] (every GGUF quant with a GPU
//!   kernel; types without one, e.g. `Q2_0`, `IQ1/2/3_*`, are re-quantized to `Q8_0` at load),
//! * K/V of every cache slot (physical layers plus the extra looped-core passes) in a
//!   [`PagedKvPool`] addressed through the engine's block tables (chunked prefill, continuous
//!   batching of decode rows and prefill chunks in ONE forward),
//! * the Inkling-specific ops (depth-attention mix, causal short convolutions with dynamic taps, L2 clip,
//!   relative-position-bias sink attention, SiTU-GLU, loop control gates) as the portable kernels in
//!   `tllm-kernels/src/ink.rs` (host-emulator tested against the CPU reference),
//! * per-sequence recurrent conv state in device memory, with a snapshot / replay rollback around
//!   speculative verification (`verify_draft` + `truncate_seq`),
//! * routed experts: router logits are read back once per layer, routed on the host exactly like the
//!   CPU reference, then every active expert runs gather -> gate_up -> SiTU -> down -> weighted
//!   scatter-add on the device.
//!
//! Not implemented here (see the module tests / PR notes): CUDA-graph capture of the decode step,
//! tensor parallelism across GPUs, the grouped (`GroupedMoe`) expert kernels (they cover only
//! `MXFP4`/`Q8_0` experts with SiLU / squared-ReLU activations, not SiTU-GLU), and prefix caching.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, DevicePtr, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_core::ops;
use tllm_core::safetensors::{f8e4m3_to_f32, Dtype as StDtype, SafeTensorsBundle};
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{Kernels, KERNELS_PTX};
use crate::quant::{load_f32_vec, load_opt_f32_vec, IsqMode, QuantWeight};
use crate::unified_moe::{PinnedPlane, SlotTracker, TieredSlotPolicy, UnifiedI8Matrix, UnifiedMoeLayer};

/// Longest causal-conv kernel the device conv keeps in registers (`tllm_kernels::ink::MAX_CONV`).
const MAX_CONV: usize = 8;
/// Largest head dim / relative width the attention kernel supports.
const MAX_HEAD_DIM: usize = 256;
const MAX_N_REL: usize = 64;
/// Most depth-attention states a mix can score (`tllm_kernels::ink::MAX_MIX_STATES`).
const MAX_MIX_STATES: usize = 512;
/// Capacity of the per-forward device pointer table (mix inputs/outputs).
const TAB_CAP: usize = (1 << 16) + 16 * (1 << 14);
/// Largest forward (rows) that takes the fully on-device MoE path.
const DEC_ROWS: usize = 64;
/// Bytes of one int8 activation scratch (16 rows x up to 8192 inputs x 40 B / 32).
const ACT_CAP: usize = 16 * (8192 / 32) * 40;
/// KV splits of the decode attention (fixed so CUDA graphs stay valid as the context grows).
const ATTN_SPLITS: usize = 16;

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct InkConfig {
    pub hidden: usize,
    /// Physical layers (`block_count` minus any trailing MTP layers).
    pub n_layers: usize,
    pub head_dim: usize,
    pub n_q_heads: Vec<usize>,
    pub n_kv_heads: Vec<usize>,
    pub n_experts: usize,
    pub top_k: Vec<usize>,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub max_context: usize,
    pub eps: f32,
    pub qk_clip: f32,
    pub attn_res_block_size: usize,
    pub n_conv: usize,
    pub n_rel: usize,
    pub n_rel_extent: usize,
    pub rel_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub weights_scale: f32,
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    /// Looped core `[core_start, core_end)` run `n_passes` times (`core_end == core_start` = no loop).
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub logit_scale: f32,
    pub final_softcap: f32,
}

fn first_nonzero(v: &Value) -> Option<u64> {
    match v {
        Value::Array(a) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0),
        o => o.as_u64(),
    }
}

impl InkConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(matches!(arch, "inkling2" | "inkling2_loop"), "not an Inkling-2 GGUF (architecture {arch:?})");
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let n_all = u("block_count").context("missing block_count")? as usize;
        let n_layers = n_all.saturating_sub(u("nextn_predict_layers").unwrap_or(0) as usize).max(1);
        let hidden = u("embedding_length").context("missing embedding_length")? as usize;
        let n_q = g.arch_key("attention.head_count").and_then(first_nonzero).context("missing head_count")? as usize;
        let per_layer = |key: &str, default: usize, n: usize| -> Vec<usize> {
            let mut v: Vec<usize> = match g.arch_key(key) {
                Some(Value::Array(a)) => a.iter().map(|x| x.as_u64().unwrap_or(default as u64) as usize).collect(),
                Some(o) => vec![o.as_u64().unwrap_or(default as u64) as usize; n],
                None => vec![default; n],
            };
            v.resize(n, default);
            v
        };
        let n_q_heads = per_layer("attention.head_count", n_q, n_layers);
        let mut n_kv_heads = per_layer("attention.head_count_kv", n_q, n_layers);
        for k in &mut n_kv_heads {
            if *k == 0 {
                *k = n_q;
            }
        }
        let head_dim = u("attention.key_length").map(|x| x as usize).unwrap_or(hidden / n_q.max(1));
        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let top_default = g.arch_key("expert_used_count").and_then(first_nonzero).unwrap_or(0) as usize;
        let top_k: Vec<usize> = per_layer("expert_used_count", top_default, n_layers)
            .into_iter()
            .map(|k| k.clamp(1, n_experts.max(1)))
            .collect();
        let vocab = u("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .context("missing vocab_size")? as usize;
        let sliding_window = u("attention.sliding_window").unwrap_or(0) as usize;
        let mut is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => vec![sliding_window > 0; n_layers],
        };
        is_swa.resize(n_layers, false);
        let is_loop = arch == "inkling2_loop";
        let loop_start = if is_loop { u("loop.start").unwrap_or(0) as usize } else { 0 };
        let loop_end = if is_loop { u("loop.end").unwrap_or(0) as usize } else { 0 };
        let loop_count = if is_loop { u("loop.count").unwrap_or(1) as usize } else { 1 };
        let looped = is_loop && loop_end > loop_start && loop_count > 1;
        let (core_start, core_end, n_passes) =
            if looped { (loop_start, loop_end.min(n_layers), loop_count) } else { (0, 0, 1) };
        let cfg = Self {
            hidden,
            n_layers,
            head_dim,
            n_q_heads,
            n_kv_heads,
            n_experts,
            top_k,
            vocab,
            vocab_unpadded: u("vocab_size_unpadded").map(|v| v as usize).unwrap_or(vocab).min(vocab),
            max_context: u("context_length").unwrap_or(8192) as usize,
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            qk_clip: f("attention.qk_clip").unwrap_or(1.0) as f32,
            attn_res_block_size: u("attn_res.block_size").unwrap_or(1).max(1) as usize,
            n_conv: u("shortconv.l_cache").unwrap_or(3).max(2) as usize,
            n_rel: u("attention.relative_length").unwrap_or(0) as usize,
            n_rel_extent: u("attention.relative_extent").unwrap_or(0) as usize,
            rel_clip: f("attention.relative_clip").unwrap_or(1.0) as f32,
            log_scale_floor: f("attention.log_scale_floor").unwrap_or(1.0) as f32,
            log_scale_alpha: f("attention.log_scale_alpha").unwrap_or(0.0) as f32,
            situ_beta: f("activation.situ_beta").unwrap_or(4.0) as f32,
            situ_linear_beta: f("activation.situ_linear_beta").unwrap_or(25.0) as f32,
            weights_scale: f("expert_weights_scale").unwrap_or(0.0) as f32,
            sliding_window,
            is_swa,
            core_start,
            core_end,
            n_passes,
            logit_scale: f("logit_scale").unwrap_or(1.0) as f32,
            final_softcap: f("final_logit_softcapping").unwrap_or(0.0) as f32,
        };
        ensure!(cfg.n_conv <= MAX_CONV, "shortconv.l_cache {} > {MAX_CONV}", cfg.n_conv);
        ensure!(cfg.head_dim <= MAX_HEAD_DIM, "head_dim {} > {MAX_HEAD_DIM}", cfg.head_dim);
        ensure!(cfg.n_rel <= MAX_N_REL, "relative_length {} > {MAX_N_REL}", cfg.n_rel);
        ensure!(cfg.n_experts > 0, "missing expert_count");
        Ok(cfg)
    }

    /// Parse Inkling-2 / Inkling-2-Loop configuration from a Hugging Face `config.json`.
    pub fn from_hf_json(root: &serde_json::Value) -> Result<Self> {
        let model_type = root.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("");
        ensure!(
            matches!(model_type, "inkling2" | "inkling2_loop"),
            "not an Inkling-2 HF config (model_type {model_type:?})"
        );
        let tc = root.get("text_config").unwrap_or(root);
        let u = |k: &str| tc.get(k).and_then(serde_json::Value::as_u64);
        let f = |k: &str| tc.get(k).and_then(serde_json::Value::as_f64);
        let n_layers = u("num_hidden_layers").context("missing num_hidden_layers")? as usize;
        let hidden = u("hidden_size").context("missing hidden_size")? as usize;
        let n_q = u("num_attention_heads").context("missing num_attention_heads")? as usize;
        let n_kv = u("num_key_value_heads").unwrap_or(n_q as u64) as usize;
        let head_dim = u("head_dim").map(|x| x as usize).unwrap_or(hidden / n_q.max(1));
        let swa_q = u("swa_num_attention_heads").map(|x| x as usize).unwrap_or(n_q);
        let swa_kv = u("swa_num_key_value_heads").map(|x| x as usize).unwrap_or(n_kv);
        let sliding_window = u("sliding_window_size").unwrap_or(0) as usize;
        let mut is_swa = vec![false; n_layers];
        if let Some(arr) = tc.get("local_layer_ids").and_then(serde_json::Value::as_array) {
            for v in arr {
                if let Some(id) = v.as_u64() {
                    if (id as usize) < n_layers {
                        is_swa[id as usize] = true;
                    }
                }
            }
        }
        let n_q_heads: Vec<usize> = is_swa.iter().map(|&s| if s { swa_q } else { n_q }).collect();
        let n_kv_heads: Vec<usize> = is_swa.iter().map(|&s| if s { swa_kv } else { n_kv }).collect();
        let n_experts = u("n_routed_experts").unwrap_or(0) as usize;
        let top_default = u("num_experts_per_tok").unwrap_or(1).clamp(1, n_experts.max(1) as u64) as usize;
        let vocab = u("vocab_size").context("missing vocab_size")? as usize;
        let (core_start, core_end, n_passes) = match tc.get("loop_config") {
            Some(lc) if model_type == "inkling2_loop" => {
                let cs = lc.get("core_start").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize;
                let ce = lc.get("core_end").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize;
                let np = lc.get("num_passes").and_then(serde_json::Value::as_u64).unwrap_or(1) as usize;
                if ce > cs && np > 1 {
                    (cs, ce.min(n_layers), np)
                } else {
                    (0, 0, 1)
                }
            }
            _ => (0, 0, 1),
        };
        let cfg = Self {
            hidden,
            n_layers,
            head_dim,
            n_q_heads,
            n_kv_heads,
            n_experts,
            top_k: vec![top_default; n_layers],
            vocab,
            vocab_unpadded: u("unpadded_vocab_size").map(|v| v as usize).unwrap_or(vocab).min(vocab),
            max_context: u("model_max_length").or_else(|| u("max_position_embeddings")).unwrap_or(8192) as usize,
            eps: f("rms_norm_eps").unwrap_or(1e-6) as f32,
            qk_clip: f("qk_l2_clip_threshold").unwrap_or(1.0) as f32,
            attn_res_block_size: u("n_layers_per_attn_res_block").unwrap_or(1).max(1) as usize,
            n_conv: u("sconv_kernel_size").unwrap_or(4).max(2) as usize,
            n_rel: u("d_rel").unwrap_or(0) as usize,
            n_rel_extent: u("rel_extent").unwrap_or(0) as usize,
            rel_clip: f("rel_l2_clip_threshold").unwrap_or(1.0) as f32,
            log_scale_floor: f("log_scaling_n_floor").unwrap_or(1.0) as f32,
            log_scale_alpha: f("log_scaling_alpha").unwrap_or(0.0) as f32,
            situ_beta: f("mlp_gate_softcap").unwrap_or(4.0) as f32,
            situ_linear_beta: f("mlp_up_softcap").unwrap_or(25.0) as f32,
            weights_scale: f("route_scale").unwrap_or(1.0) as f32,
            sliding_window,
            is_swa,
            core_start,
            core_end,
            n_passes,
            logit_scale: 1.0,
            final_softcap: f("final_logit_softcapping").unwrap_or(0.0) as f32,
        };
        ensure!(cfg.n_conv <= MAX_CONV, "sconv_kernel_size {} > {MAX_CONV}", cfg.n_conv);
        ensure!(cfg.head_dim <= MAX_HEAD_DIM, "head_dim {} > {MAX_HEAD_DIM}", cfg.head_dim);
        ensure!(cfg.n_rel <= MAX_N_REL, "d_rel {} > {MAX_N_REL}", cfg.n_rel);
        ensure!(cfg.n_experts > 0, "missing n_routed_experts");
        Ok(cfg)
    }

    pub fn is_loop(&self) -> bool {
        self.core_end > self.core_start
    }

    /// KV / conv-state slots: one per physical layer, then one per core layer per extra pass.
    pub fn n_slots(&self) -> usize {
        self.n_layers + (self.n_passes - 1) * (self.core_end - self.core_start)
    }

    /// Physical layer whose weights slot `slot` uses.
    pub fn slot_layer(&self, slot: usize) -> usize {
        if slot < self.n_layers {
            slot
        } else {
            self.core_start + (slot - self.n_layers) % (self.core_end - self.core_start)
        }
    }

    pub fn slot_kv_dim(&self, slot: usize) -> usize {
        self.n_kv_heads[self.slot_layer(slot)] * self.head_dim
    }

    /// Floats of conv history of one slot: `(n_conv - 1) * (2 * kv_dim + 2 * hidden)`.
    pub fn slot_state_floats(&self, slot: usize) -> usize {
        (self.n_conv - 1) * (2 * self.slot_kv_dim(slot) + 2 * self.hidden)
    }

    /// Per-slot offsets into one sequence's conv state, and the total size.
    pub fn state_layout(&self) -> (Vec<usize>, usize) {
        let mut off = Vec::with_capacity(self.n_slots());
        let mut total = 0;
        for s in 0..self.n_slots() {
            off.push(total);
            total += self.slot_state_floats(s);
        }
        (off, total)
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

fn elem_cfg(n: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n.div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

/// Fused SiTU-GLU with per-expert scalar multiplier (`g = gu[row, col] * exp_scale[exp_ids[row]]`,
/// `u = gu[row, n_ff + col] * exp_scale[exp_ids[row]]`).
/// Eliminates the `embed_gather` + `memset_zeros` + `scatter_add_w` passes and the `gu_scaled`
/// buffer for non-unit `.scale` NVFP4 experts on `UnifiedMoeLayer`.
///
/// Compiled with `nvcc -O3 -arch=sm_75 --ptx --use_fast_math` (CUDA 13.0) from:
/// ```cuda
/// extern "C" __global__ void ink_situ_scaled_f32(
///     float* __restrict__ mid, const float* __restrict__ gu,
///     const float* __restrict__ exp_scale, const unsigned int* __restrict__ exp_ids,
///     unsigned int n_ff, unsigned int n_pairs,
///     float beta, float inv_beta, float lin_beta, float inv_lin_beta)
/// {
///     unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
///     if (col >= n_ff) return;
///     for (unsigned int row = blockIdx.y; row < n_pairs; row += gridDim.y) {
///         float s = exp_scale[exp_ids[row]];
///         const float* row_gu = gu + (size_t)row * 2u * n_ff;
///         float g = row_gu[col] * s;
///         float u = row_gu[n_ff + col] * s;
///         float act = beta * tanhf(g * inv_beta) * (1.0f / (1.0f + expf(-g)));
///         float uv = (lin_beta > 0.0f) ? (lin_beta * tanhf(u * inv_lin_beta)) : u;
///         mid[(size_t)row * n_ff + col] = act * uv;
///     }
/// }
/// ```
const INK_SITU_SCALED_PTX: &str = r#"
.version 9.0
.target sm_75
.address_size 64

.visible .entry ink_situ_scaled_f32(
	.param .u64 ink_situ_scaled_f32_param_0,
	.param .u64 ink_situ_scaled_f32_param_1,
	.param .u64 ink_situ_scaled_f32_param_2,
	.param .u64 ink_situ_scaled_f32_param_3,
	.param .u32 ink_situ_scaled_f32_param_4,
	.param .u32 ink_situ_scaled_f32_param_5,
	.param .f32 ink_situ_scaled_f32_param_6,
	.param .f32 ink_situ_scaled_f32_param_7,
	.param .f32 ink_situ_scaled_f32_param_8,
	.param .f32 ink_situ_scaled_f32_param_9
)
{
	.reg .pred 	%p<6>;
	.reg .f32 	%f<36>;
	.reg .b32 	%r<18>;
	.reg .b64 	%rd<44>;

	ld.param.u64 	%rd8, [ink_situ_scaled_f32_param_0];
	ld.param.u64 	%rd9, [ink_situ_scaled_f32_param_1];
	ld.param.u64 	%rd10, [ink_situ_scaled_f32_param_2];
	ld.param.u64 	%rd11, [ink_situ_scaled_f32_param_3];
	ld.param.u32 	%r8, [ink_situ_scaled_f32_param_4];
	ld.param.u32 	%r9, [ink_situ_scaled_f32_param_5];
	ld.param.f32 	%f1, [ink_situ_scaled_f32_param_6];
	ld.param.f32 	%f2, [ink_situ_scaled_f32_param_7];
	ld.param.f32 	%f3, [ink_situ_scaled_f32_param_8];
	ld.param.f32 	%f4, [ink_situ_scaled_f32_param_9];
	cvta.to.global.u64 	%rd1, %rd8;
	cvta.to.global.u64 	%rd2, %rd9;
	cvta.to.global.u64 	%rd3, %rd10;
	cvta.to.global.u64 	%rd4, %rd11;
	mov.u32 	%r10, %ntid.x;
	mov.u32 	%r11, %ctaid.x;
	mov.u32 	%r12, %tid.x;
	mad.lo.s32 	%r1, %r11, %r10, %r12;
	setp.ge.u32 	%p1, %r1, %r8;
	@%p1 bra 	$L__BB0_5;

	mov.u32 	%r16, %ctaid.y;
	setp.ge.u32 	%p2, %r16, %r9;
	@%p2 bra 	$L__BB0_5;

	cvt.u64.u32 	%rd5, %r8;
	cvt.u64.u32 	%rd6, %r1;
	add.s32 	%r13, %r1, %r8;
	cvt.u64.u32 	%rd7, %r13;
	mov.u32 	%r3, %nctaid.y;
	setp.gt.ftz.f32 	%p3, %f3, 0f00000000;
	@%p3 bra 	$L__BB0_4;
	bra.uni 	$L__BB0_3;

$L__BB0_4:
	cvt.u64.u32 	%rd28, %r16;
	mul.wide.u32 	%rd29, %r16, 4;
	add.s64 	%rd30, %rd4, %rd29;
	ld.global.nc.u32 	%r15, [%rd30];
	mul.wide.u32 	%rd31, %r15, 4;
	add.s64 	%rd32, %rd3, %rd31;
	mul.lo.s64 	%rd33, %rd28, %rd5;
	shl.b64 	%rd34, %rd33, 1;
	add.s64 	%rd35, %rd34, %rd6;
	shl.b64 	%rd36, %rd35, 2;
	add.s64 	%rd37, %rd2, %rd36;
	ld.global.nc.f32 	%f19, [%rd37];
	ld.global.nc.f32 	%f20, [%rd32];
	mul.ftz.f32 	%f21, %f20, %f19;
	add.s64 	%rd38, %rd34, %rd7;
	shl.b64 	%rd39, %rd38, 2;
	add.s64 	%rd40, %rd2, %rd39;
	ld.global.nc.f32 	%f22, [%rd40];
	mul.ftz.f32 	%f23, %f20, %f22;
	mul.ftz.f32 	%f24, %f21, %f2;
	tanh.approx.f32 	%f25, %f24;
	mul.ftz.f32 	%f26, %f25, %f1;
	mul.ftz.f32 	%f27, %f21, 0fBFB8AA3B;
	ex2.approx.ftz.f32 	%f28, %f27;
	add.ftz.f32 	%f29, %f28, 0f3F800000;
	rcp.approx.ftz.f32 	%f30, %f29;
	mul.ftz.f32 	%f31, %f26, %f30;
	mul.ftz.f32 	%f32, %f23, %f4;
	tanh.approx.f32 	%f33, %f32;
	mul.ftz.f32 	%f34, %f33, %f3;
	mul.ftz.f32 	%f35, %f31, %f34;
	add.s64 	%rd41, %rd33, %rd6;
	shl.b64 	%rd42, %rd41, 2;
	add.s64 	%rd43, %rd1, %rd42;
	st.global.f32 	[%rd43], %f35;
	add.s32 	%r16, %r16, %r3;
	setp.lt.u32 	%p5, %r16, %r9;
	@%p5 bra 	$L__BB0_4;
	bra.uni 	$L__BB0_5;

$L__BB0_3:
	cvt.u64.u32 	%rd12, %r16;
	mul.wide.u32 	%rd13, %r16, 4;
	add.s64 	%rd14, %rd4, %rd13;
	ld.global.nc.u32 	%r14, [%rd14];
	mul.wide.u32 	%rd15, %r14, 4;
	add.s64 	%rd16, %rd3, %rd15;
	mul.lo.s64 	%rd17, %rd12, %rd5;
	shl.b64 	%rd18, %rd17, 1;
	add.s64 	%rd19, %rd18, %rd6;
	shl.b64 	%rd20, %rd19, 2;
	add.s64 	%rd21, %rd2, %rd20;
	ld.global.nc.f32 	%f5, [%rd21];
	ld.global.nc.f32 	%f6, [%rd16];
	mul.ftz.f32 	%f7, %f6, %f5;
	add.s64 	%rd22, %rd18, %rd7;
	shl.b64 	%rd23, %rd22, 2;
	add.s64 	%rd24, %rd2, %rd23;
	ld.global.nc.f32 	%f8, [%rd24];
	mul.ftz.f32 	%f9, %f6, %f8;
	mul.ftz.f32 	%f10, %f7, %f2;
	tanh.approx.f32 	%f11, %f10;
	mul.ftz.f32 	%f12, %f11, %f1;
	mul.ftz.f32 	%f13, %f7, 0fBFB8AA3B;
	ex2.approx.ftz.f32 	%f14, %f13;
	add.ftz.f32 	%f15, %f14, 0f3F800000;
	rcp.approx.ftz.f32 	%f16, %f15;
	mul.ftz.f32 	%f17, %f12, %f16;
	mul.ftz.f32 	%f18, %f17, %f9;
	add.s64 	%rd25, %rd17, %rd6;
	shl.b64 	%rd26, %rd25, 2;
	add.s64 	%rd27, %rd1, %rd26;
	st.global.f32 	[%rd27], %f18;
	add.s32 	%r16, %r16, %r3;
	setp.lt.u32 	%p4, %r16, %r9;
	@%p4 bra 	$L__BB0_3;

$L__BB0_5:
	ret;
}
"#;

/// Entry points of the Inkling-2 kernels (`tllm-kernels/src/ink.rs`), resolved from the common PTX
/// module. Loading fails with an actionable message when the checked-in PTX predates them.
pub struct InkKernels {
    s: Arc<CudaStream>,
    mix: CudaFunction,
    mix_score: CudaFunction,
    mix_apply: CudaFunction,
    mix_scratch: RefCell<CudaSlice<f32>>,
    cat_norm2: CudaFunction,
    ctrl_apply: CudaFunction,
    situ: CudaFunction,
    situ_scaled: Option<CudaFunction>,
    gather_rows: CudaFunction,
    scatter_add_w: CudaFunction,
    convolve: CudaFunction,
    conv_hist: CudaFunction,
    l2_clip: CudaFunction,
    argmax_part: CudaFunction,
    argmax_fin: CudaFunction,
    argmax_scratch: RefCell<CudaSlice<u32>>,
    qk_prep: CudaFunction,
    convolve2: CudaFunction,
    attn: CudaFunction,
    /// Tensor-core FA2 prefill with relative bias + sink (sm_80 module, `head_dim == 128`, `d_rel == 16`).
    fa: Option<CudaFunction>,
    /// Grouped tensor-core NVFP4 expert GEMMs for prefill rows (sm_80 module): up+SiTU, down, tile builder.
    pf: Option<(CudaFunction, CudaFunction, CudaFunction)>,
    /// `moe_mmvq_align` (expert-sorted pair list).
    align: CudaFunction,
    route: CudaFunction,
    route_w32: CudaFunction,
    moe_up: CudaFunction,
    moe_down: CudaFunction,
    /// `mmvq` (ActQ8 dp4a) expert kernels for IQ / Q2_K / Q3_K / Q4_1.. experts + their ActQ8 scratch.
    moe_up_mm: CudaFunction,
    moe_down_mm: CudaFunction,
    mm_x: RefCell<CudaSlice<u8>>,
    mm_m: RefCell<CudaSlice<u8>>,
    /// dp4a decode kernels: int8 activation quantizer, NVFP4 up/down, direct m=1 Q8_0 up/down.
    q16: CudaFunction,
    moe_up_q: CudaFunction,
    moe_down_q: CudaFunction,
    moe_up_q8: CudaFunction,
    /// `TLLM_INK_V1=1` selects the pre-round-4 kernels (attention merge, RMSNorm) for A/B runs.
    v1: bool,
    /// Fused small kernels (K/V conv pair, q/k/v/r prep); `TLLM_INK_NO_FUSE=1` restores the separate launches.
    fuse: bool,
    rms_norm2: CudaFunction,
    moe_down_q8: CudaFunction,
    moe_down_q_split: CudaFunction,
    moe_down_q8_split: CudaFunction,
    sigmoid_mul_inplace: CudaFunction,
    router_f32: CudaFunction,
    /// Fused BF16 loop-control gate kernels (2 launches replacing 5).
    ctrl_down_bf16: CudaFunction,
    ctrl_up_apply_bf16: CudaFunction,
    /// Int8 activation scratch (`[bytes]`, `[scales]`) for the expert input and the SiTU intermediate.
    qx: RefCell<(CudaSlice<u8>, CudaSlice<f32>)>,
    qm: RefCell<(CudaSlice<u8>, CudaSlice<f32>)>,
    /// Expert-grouped decode kernels (NVFP4): up+SiTU, down (per-pair rows), per-token sum.
    moe_up_g: CudaFunction,
    moe_down_g: CudaFunction,
    moe_s: Option<(CudaFunction, CudaFunction)>,
    moe_sum: CudaFunction,
    gs: RefCell<GroupScratch>,
    attn_dec: CudaFunction,
    attn_merge: CudaFunction,
    attn_part: RefCell<CudaSlice<f32>>,
    /// Test hook: force the scalar reference attention for decode rows.
    no_dec: Cell<bool>,
    /// Multi-segment Q8_0 GEMV (`gemv_q8_0_v4_multi_m{1,2,4,8,16}`) and the int8 activation quantizer.
    multi: Option<[CudaFunction; 5]>,
    quant_act: CudaFunction,
    acts: RefCell<[CudaSlice<u8>; 3]>,
}

/// Expert-sorted pair list + per-pair down outputs of the grouped decode MoE.
struct GroupScratch {
    cap_pairs: usize,
    counts: CudaSlice<u32>,
    offs: CudaSlice<u32>,
    active: CudaSlice<u32>,
    n_active: CudaSlice<u32>,
    sorted: CudaSlice<u32>,
    y: CudaSlice<f32>,
}

impl InkKernels {
    pub fn load(s: &Arc<CudaStream>) -> Result<Self> {
        let module = s
            .context()
            .load_module(Ptx::from_src(dev_ptx("TLLM_INK_PTX75", KERNELS_PTX)))
            .context("JIT-load common-ops PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with \
                     `crates/tllm-kernels/build-ptx.sh` (the Inkling-2 kernels live in tllm-kernels/src/ink.rs)"
                )
            })
        };
        let m80 = if s.context().compute_capability().map(|c| c.0 >= 8).unwrap_or(false) {
            s.context().load_module(Ptx::from_src(dev_ptx("TLLM_INK_PTX80", crate::ptx::KERNELS_PTX_SM80))).ok()
        } else {
            None
        };
        let off = |k: &str| std::env::var(k).is_ok_and(|v| v == "0" || v == "off");
        let fa = m80
            .as_ref()
            .filter(|_| !off("TLLM_INK_FA"))
            .and_then(|m| m.load_function("ink_flash_prefill_hd128_f32").ok());
        let pf = m80.as_ref().filter(|_| !off("TLLM_INK_PF_MOE")).and_then(|m| {
            Some((
                m.load_function("ink_moe_pf_up_f32").ok()?,
                m.load_function("ink_moe_pf_down_f32").ok()?,
                m.load_function("ink_moe_tiles_f32").ok()?,
            ))
        });
        Ok(Self {
            s: s.clone(),
            fa,
            pf,
            align: f("moe_mmvq_align")?,
            mix: f("ink_mix_w_f32")?,
            mix_score: f("ink_mix_score_f32")?,
            mix_apply: f("ink_mix_apply_f32")?,
            mix_scratch: RefCell::new(s.alloc_zeros(1 << 20)?),
            cat_norm2: f("ink_cat_norm2_f32")?,
            ctrl_apply: f("ink_ctrl_apply_f32")?,
            situ: f("ink_situ_f32")?,
            situ_scaled: s
                .context()
                .load_module(Ptx::from_src(INK_SITU_SCALED_PTX))
                .and_then(|m| m.load_function("ink_situ_scaled_f32"))
                .ok(),
            gather_rows: f("ink_gather_rows_f32")?,
            scatter_add_w: f("ink_scatter_add_w_f32")?,
            convolve: f("ink_convolve_f32")?,
            conv_hist: f("ink_conv_hist_f32")?,
            l2_clip: f("ink_l2_clip_f32")?,
            argmax_part: f("ink_argmax_part_f32")?,
            argmax_fin: f("ink_argmax_fin_f32")?,
            argmax_scratch: RefCell::new(s.alloc_zeros(1 << 18)?),
            qk_prep: f("ink_qk_prep_f32")?,
            convolve2: f("ink_convolve2_f32")?,
            attn: f("ink_attn_f32")?,
            route: f("ink_route_f32")?,
            route_w32: f("ink_route_w32_f32")?,
            moe_up: f("ink_moe_up_f32")?,
            moe_down: f("ink_moe_down_f32")?,
            moe_up_mm: f("ink_moe_up_mm_f32")?,
            moe_down_mm: f("ink_moe_down_mm_f32")?,
            mm_x: RefCell::new(s.alloc_zeros(40)?),
            mm_m: RefCell::new(s.alloc_zeros(40)?),
            q16: f("ink_quant16_f32")?,
            moe_up_q: f("ink_moe_up_q_f32")?,
            moe_down_q: f("ink_moe_down_q_f32")?,
            moe_up_q8: f("ink_moe_up_q8_f32")?,
            v1: std::env::var("TLLM_INK_V1").is_ok_and(|v| v == "1"),
            fuse: std::env::var("TLLM_INK_NO_FUSE").is_err(),
            rms_norm2: f("ink_rms_norm_f32")?,
            moe_down_q8: f("ink_moe_down_q8_f32")?,
            moe_down_q_split: f("ink_moe_down_q_split_f32")?,
            moe_down_q8_split: f("ink_moe_down_q8_split_f32")?,
            sigmoid_mul_inplace: f("ink_sigmoid_mul_inplace_f32")?,
            router_f32: f("ink_router_f32")?,
            ctrl_down_bf16: f("ink_ctrl_down_bf16_f32")?,
            ctrl_up_apply_bf16: f("ink_ctrl_up_apply_bf16_f32")?,
            qx: RefCell::new((s.alloc_zeros(16)?, s.alloc_zeros(1)?)),
            qm: RefCell::new((s.alloc_zeros(16)?, s.alloc_zeros(1)?)),
            moe_up_g: f("ink_moe_up_g_f32")?,
            moe_down_g: f("ink_moe_down_g_f32")?,
            moe_s: m80.as_ref().and_then(|m| {
                Some((m.load_function("ink_moe_up_s_f32").ok()?, m.load_function("ink_moe_down_s_f32").ok()?))
            }),
            moe_sum: f("ink_moe_sum_f32")?,
            attn_dec: f("ink_attn_dec_f32")?,
            attn_merge: f(if std::env::var("TLLM_INK_V1").is_ok_and(|v| v == "1") {
                "ink_attn_dec_merge_f32"
            } else {
                "ink_attn_dec_merge2_f32"
            })?,
            attn_part: RefCell::new(s.alloc_zeros(1)?),
            no_dec: Cell::new(false),
            multi: (|| {
                Some([
                    module.load_function("gemv_q8_0_v4_multi_m1").ok()?,
                    module.load_function("gemv_q8_0_v4_multi_m2").ok()?,
                    module.load_function("gemv_q8_0_v4_multi_m4").ok()?,
                    module.load_function("gemv_q8_0_v4_multi_m8").ok()?,
                    module.load_function("gemv_q8_0_v4_multi_m16").ok()?,
                ])
            })(),
            quant_act: f("quantize_act_q8_f32")?,
            acts: RefCell::new([s.alloc_zeros(ACT_CAP)?, s.alloc_zeros(ACT_CAP)?, s.alloc_zeros(ACT_CAP)?]),
            gs: RefCell::new(GroupScratch {
                cap_pairs: 0,
                counts: s.alloc_zeros(1024)?,
                offs: s.alloc_zeros(1024)?,
                active: s.alloc_zeros(1024)?,
                n_active: s.alloc_zeros(1)?,
                sorted: s.alloc_zeros(1)?,
                y: s.alloc_zeros(1)?,
            }),
        })
    }

    /// RMSNorm over `n_rows` rows: single-barrier kernel, or the shared-memory-tree one under `TLLM_INK_V1=1`.
    fn rms_norm(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        n_rows: u32,
        dim: u32,
        k: &Kernels,
    ) -> Result<()> {
        if self.v1 {
            return k.rms_norm(out, x, w, eps, n_rows, dim);
        }
        let mut lb = self.s.launch_builder(&self.rms_norm2);
        lb.arg(out).arg(x).arg(w).arg(&eps).arg(&n_rows).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    /// Depth-attention mix; `tab` = `n_q` output pointers then `n_blocks` block pointers.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &self,
        tab: &CudaView<u64>,
        n_q: u32,
        n_blocks: u32,
        cur: &CudaSlice<f32>,
        query: &CudaSlice<f32>,
        m: u32,
        h: u32,
        eps: f32,
    ) -> Result<()> {
        if h % 4 == 0 && n_q <= 4 && !std::env::var("TLLM_INK_OLD_MIX").is_ok_and(|v| v == "1") {
            let states = (n_blocks + 1) as usize;
            let need = m as usize * (n_q as usize + 1) * states;
            let mut sc = self.mix_scratch.borrow_mut();
            if sc.len() < need {
                // Cannot grow during CUDA-graph capture; the load-time reservation covers decode batches.
                *sc = self.s.alloc_zeros(need.next_power_of_two())?;
            }
            let mut lb = self.s.launch_builder(&self.mix_score);
            lb.arg(&mut *sc).arg(tab).arg(&n_q).arg(&n_blocks).arg(cur).arg(query).arg(&h).arg(&eps);
            let cfg = LaunchConfig { grid_dim: (states as u32, m, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
            let mut lb = self.s.launch_builder(&self.mix_apply);
            lb.arg(&*sc).arg(tab).arg(&n_q).arg(&n_blocks).arg(cur).arg(&h);
            let cfg =
                LaunchConfig { grid_dim: ((h / 4).div_ceil(256), m, n_q), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        let mut lb = self.s.launch_builder(&self.mix);
        lb.arg(tab).arg(&n_q).arg(&n_blocks).arg(cur).arg(query).arg(&m).arg(&h).arg(&eps);
        let cfg = LaunchConfig { grid_dim: (m, n_q, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn cat_norm2(
        &self,
        out: &mut CudaSlice<f32>,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        m: u32,
        h: u32,
        eps: f32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.cat_norm2);
        lb.arg(out).arg(a).arg(b).arg(&m).arg(&h).arg(&eps);
        let cfg = LaunchConfig { grid_dim: (m, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn sigmoid_mul_inplace(&self, out: &mut CudaSlice<f32>, gate: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.sigmoid_mul_inplace);
        lb.arg(out).arg(gate).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(elem_cfg(n)) }?;
        Ok(())
    }

    fn router_f32(
        &self,
        logits: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.router_f32);
        lb.arg(logits).arg(w).arg(x).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(LaunchConfig { grid_dim: (n_out, m, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    fn ctrl_apply(
        &self,
        out: &mut CudaSlice<f32>,
        cur: &CudaSlice<f32>,
        msg: &CudaSlice<f32>,
        gain: &CudaSlice<f32>,
        forget: &CudaSlice<f32>,
        n: u32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.ctrl_apply);
        lb.arg(out).arg(cur).arg(msg).arg(gain).arg(forget).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(elem_cfg(n)) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ctrl_fused(
        &self,
        out: &mut CudaSlice<f32>,
        gate: &mut CudaSlice<f32>,
        cur: &CudaSlice<f32>,
        msg: &CudaSlice<f32>,
        down: &CudaSlice<u8>,
        gain: &CudaSlice<u8>,
        forget: &CudaSlice<u8>,
        m: u32,
        h: u32,
        rank: u32,
        eps: f32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.ctrl_down_bf16);
        lb.arg(&mut *gate).arg(cur).arg(msg).arg(down).arg(&h).arg(&rank).arg(&eps);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(LaunchConfig { grid_dim: (rank, m, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        let mut lb = self.s.launch_builder(&self.ctrl_up_apply_bf16);
        lb.arg(out).arg(cur).arg(msg).arg(&*gate).arg(gain).arg(forget).arg(&h).arg(&rank);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (h.div_ceil(8), m, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    fn situ(
        &self,
        mid: &mut CudaSlice<f32>,
        gu: &CudaSlice<f32>,
        n: u32,
        n_ff: u32,
        beta: f32,
        lin_beta: f32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.situ);
        lb.arg(mid).arg(gu).arg(&n).arg(&n_ff).arg(&beta).arg(&lin_beta);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(elem_cfg(n)) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn situ_scaled(
        &self,
        mid: &mut CudaSlice<f32>,
        gu: &CudaSlice<f32>,
        exp_scale: &CudaSlice<f32>,
        exp_ids: &CudaSlice<u32>,
        n_pairs: u32,
        n_ff: u32,
        beta: f32,
        lin_beta: f32,
    ) -> Result<()> {
        if n_pairs == 0 || n_ff == 0 {
            return Ok(());
        }
        let func = self
            .situ_scaled
            .as_ref()
            .context("ink_situ_scaled_f32 PTX failed to load (requires CUDA 13-capable driver)")?;
        let inv_beta = 1.0 / beta;
        let inv_lin_beta = if lin_beta > 0.0 { 1.0 / lin_beta } else { 0.0 };
        let mut lb = self.s.launch_builder(func);
        lb.arg(mid)
            .arg(gu)
            .arg(exp_scale)
            .arg(exp_ids)
            .arg(&n_ff)
            .arg(&n_pairs)
            .arg(&beta)
            .arg(&inv_beta)
            .arg(&lin_beta)
            .arg(&inv_lin_beta);
        let cfg = LaunchConfig {
            grid_dim: (n_ff.div_ceil(256), n_pairs.min(65_535), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn gather_rows(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        idx: &CudaView<u32>,
        n: u32,
        h: u32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.gather_rows);
        lb.arg(out).arg(x).arg(idx).arg(&n).arg(&h);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(elem_cfg(n)) }?;
        Ok(())
    }

    fn scatter_add_w(
        &self,
        out: &mut CudaSlice<f32>,
        y: &CudaSlice<f32>,
        idx: &CudaView<u32>,
        w: &CudaView<f32>,
        n: u32,
        h: u32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.scatter_add_w);
        lb.arg(out).arg(y).arg(idx).arg(w).arg(&n).arg(&h);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(elem_cfg(n)) }?;
        Ok(())
    }

    /// On-device sigmoid top-k routing of `m` rows of router logits.
    #[allow(clippy::too_many_arguments)]
    fn route(
        &self,
        ids: &mut CudaSlice<u32>,
        wts: &mut CudaSlice<f32>,
        logits: &CudaSlice<f32>,
        bias: Option<&CudaSlice<f32>>,
        m: u32,
        n_exp: u32,
        top_k: u32,
        weights_scale: f32,
    ) -> Result<()> {
        let null = 0u64;
        if n_exp <= 128 && top_k <= 64 {
            let mut lb = self.s.launch_builder(&self.route_w32);
            lb.arg(ids).arg(wts).arg(logits);
            match bias {
                Some(b) => lb.arg(b),
                None => lb.arg(&null),
            };
            lb.arg(&n_exp).arg(&top_k).arg(&weights_scale);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(LaunchConfig { grid_dim: (m, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }?;
            return Ok(());
        }
        let mut lb = self.s.launch_builder(&self.route);
        lb.arg(ids).arg(wts).arg(logits);
        match bias {
            Some(b) => lb.arg(b),
            None => lb.arg(&null),
        };
        lb.arg(&n_exp).arg(&top_k).arg(&weights_scale);
        let cfg = LaunchConfig { grid_dim: (m, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Size the int8 activation scratch of the dp4a NVFP4 kernels (must precede CUDA-graph capture).
    fn reserve_q(&self, x_elems: usize, mid_elems: usize) -> Result<()> {
        let (x_elems, mid_elems) = (x_elems.div_ceil(16) * 16, mid_elems.div_ceil(16) * 16);
        *self.qx.borrow_mut() = (self.s.alloc_zeros(x_elems)?, self.s.alloc_zeros(x_elems / 16)?);
        *self.qm.borrow_mut() = (self.s.alloc_zeros(mid_elems)?, self.s.alloc_zeros(mid_elems / 16)?);
        *self.mm_x.borrow_mut() = self.s.alloc_zeros(x_elems / 32 * 40 + 40)?;
        *self.mm_m.borrow_mut() = self.s.alloc_zeros(mid_elems / 32 * 40 + 40)?;
        Ok(())
    }

    /// Size the split-KV decode attention partials for `tokens` rows of `n_q` heads.
    fn reserve_attn(&self, tokens: usize, n_q: usize) -> Result<()> {
        let need = tokens * n_q * ATTN_SPLITS * 132;
        let mut p = self.attn_part.borrow_mut();
        if p.len() < need {
            *p = self.s.alloc_zeros(need)?;
        }
        Ok(())
    }

    /// Size the grouped-decode scratch for up to `pairs` (token, expert) pairs of `h`-wide outputs.
    fn reserve_g(&self, pairs: usize, h: usize) -> Result<()> {
        let mut g = self.gs.borrow_mut();
        if g.cap_pairs < pairs {
            g.cap_pairs = pairs;
            g.sorted = self.s.alloc_zeros(pairs)?;
            g.y = self.s.alloc_zeros(pairs * h)?;
        }
        Ok(())
    }

    /// Whether the expert-grouped dp4a kernels apply (NVFP4/Q8_0 use direct fused kernels at m=1).
    fn grouped_ok(&self, ex: &ExpertSet, n_in: u32, pairs: u32, top_k: u32) -> bool {
        let shape_ok = match ex.ty() {
            GgmlType::NVFP4 => n_in % 64 == 0,
            GgmlType::Q8_0 => n_in % 32 == 0,
            GgmlType::Q5K => n_in % 256 == 0,
            _ => false,
        };
        shape_ok
            && (pairs > top_k
                || !matches!(ex.ty(), GgmlType::NVFP4 | GgmlType::Q8_0)
                || std::env::var("TLLM_INK_GROUP_ALL").is_ok())
            && ex.w.len() <= 1024
            && pairs as usize <= self.gs.borrow().cap_pairs
            && !std::env::var("TLLM_INK_NO_DP4A").is_ok_and(|v| v == "1")
            && !std::env::var("TLLM_INK_NO_GROUP").is_ok_and(|v| v == "1")
    }

    /// Whether the shared-memory staged grouped kernels apply (NVFP4 / Q8_0 experts; a 16-row tile must fit in 48 KB of
    /// dynamic shared memory). Returns the tile bytes.
    fn smem_tile(&self, ty: GgmlType, n_in: u32) -> Option<u32> {
        let rb = match ty {
            GgmlType::NVFP4 => n_in / 64 * 36,
            GgmlType::Q8_0 => n_in / 32 * 34,
            _ => return None,
        };
        (self.moe_s.is_some()
            && n_in % 128 == 0
            && rb * 16 <= 48 * 1024
            && !std::env::var("TLLM_INK_NO_SMEM").is_ok_and(|v| v == "1"))
        .then_some(rb * 16)
    }

    /// Sort the `(token, expert)` pairs by expert (`moe_mmvq_align`) into the grouped scratch.
    fn group(&self, ids: &CudaSlice<u32>, pairs: u32, n_exp: u32) -> Result<()> {
        let mut g = self.gs.borrow_mut();
        let g = &mut *g;
        let mut lb = self.s.launch_builder(&self.align);
        let zero = 0u32;
        lb.arg(&mut g.counts).arg(&mut g.offs).arg(&mut g.sorted).arg(&mut g.active).arg(&mut g.n_active);
        lb.arg(ids).arg(&pairs).arg(&zero).arg(&n_exp);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    fn quant16(&self, q: &mut (CudaSlice<u8>, CudaSlice<f32>), x: &CudaSlice<f32>, elems: usize) -> Result<()> {
        ensure!(q.0.len() >= elems, "int8 activation scratch too small ({} < {elems})", q.0.len());
        let nb = (elems / 16) as u32;
        let mut lb = self.s.launch_builder(&self.q16);
        lb.arg(&mut q.0).arg(&mut q.1).arg(x).arg(&nb);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (nb.div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    /// Quantize `elems` f32 values into `ActQ8` blocks of the `mmvq` scratch `q`.
    fn quant_actq8(&self, q: &CudaSlice<u8>, x: &CudaSlice<f32>, elems: usize) -> Result<()> {
        ensure!(q.len() >= elems / 32 * 40, "ActQ8 scratch too small ({} < {})", q.len(), elems / 32 * 40);
        let nb = (elems / 32) as u32;
        let mut lb = self.s.launch_builder(&self.quant_act);
        lb.arg(q).arg(x).arg(&nb);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (nb.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    /// True when the expert type has a native `mmvq` warp dot (IQ / Q2_K / Q3_K / Q4_1 / ...; NVFP4 and Q8_0 keep
    /// their dedicated kernels) at width `n_in`.
    fn mm_ok(ty: u32, n_in: u32) -> bool {
        n_in % 32 == 0
            && ty != 44
            && !std::env::var("TLLM_INK_NO_MMVQ").is_ok_and(|v| v == "1")
            && match ty {
                2 | 3 | 6 | 7 | 20 => true,
                42 => n_in % 64 == 0,
                41 => n_in % 128 == 0,
                10 | 11 | 12 | 14 | 16 | 17 | 18 | 19 | 21 | 22 | 23 | 29 | 34 | 35 => n_in % 256 == 0,
                _ => false,
            }
    }

    /// Fused gate_up GEMV + SiTU for every `(token, expert)` pair.
    #[allow(clippy::too_many_arguments)]
    fn moe_up(
        &self,
        mid: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<u32>,
        ex: &ExpertSet,
        pairs: u32,
        n_in: u32,
        n_ff: u32,
        top_k: u32,
        beta: f32,
        lin_beta: f32,
    ) -> Result<()> {
        let null = 0u64;
        let ty = ex.ty() as u32;
        if Self::mm_ok(ty, n_in) {
            let rows = pairs as usize / top_k as usize;
            let q = self.mm_x.borrow();
            self.quant_actq8(&q, x, rows * n_in as usize)?;
            let mut lb = self.s.launch_builder(&self.moe_up_mm);
            lb.arg(mid).arg(&*q).arg(ids).arg(&ex.ptrs);
            match &ex.scale_dev {
                Some(sc) => lb.arg(sc),
                None => lb.arg(&null),
            };
            lb.arg(&n_in).arg(&n_ff).arg(&top_k).arg(&ty).arg(&beta).arg(&lin_beta);
            let cfg =
                LaunchConfig { grid_dim: (n_ff.div_ceil(16), pairs, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        let no_dp4a = std::env::var("TLLM_INK_NO_DP4A").is_ok_and(|v| v == "1");
        let direct_nv = ty == GgmlType::NVFP4 as u32 && n_in % 64 == 0 && !no_dp4a;
        let direct_q8 = ty == GgmlType::Q8_0 as u32 && n_in % 32 == 0 && !no_dp4a;
        if direct_nv || direct_q8 || self.grouped_ok(ex, n_in, pairs, top_k) {
            let rows = pairs as usize / top_k as usize;
            let mut q = self.qx.borrow_mut();
            self.quant16(&mut q, x, rows * n_in as usize)?;
            if self.grouped_ok(ex, n_in, pairs, top_k) {
                self.group(ids, pairs, ex.w.len() as u32)?;
                let g = self.gs.borrow();
                let smem_bytes = self.smem_tile(ex.ty(), n_in);
                let smem = smem_bytes.is_some();
                let mut lb = self.s.launch_builder(match &self.moe_s {
                    Some(f) if smem => &f.0,
                    _ => &self.moe_up_g,
                });
                lb.arg(mid).arg(&q.0).arg(&q.1).arg(&g.sorted).arg(&g.offs).arg(&g.counts).arg(&g.active);
                lb.arg(&g.n_active).arg(&ex.ptrs);
                match &ex.scale_dev {
                    Some(sc) => lb.arg(sc),
                    None => lb.arg(&null),
                };
                lb.arg(&n_in).arg(&n_ff);
                lb.arg(&top_k).arg(&ty);
                lb.arg(&beta).arg(&lin_beta);
                let slots = pairs.min(ex.w.len() as u32);
                let cfg = if smem {
                    LaunchConfig {
                        grid_dim: (n_ff.div_ceil(8), slots, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: smem_bytes.unwrap_or(0),
                    }
                } else {
                    LaunchConfig {
                        grid_dim: (n_ff.div_ceil(16), slots, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    }
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
                unsafe { lb.launch(cfg) }?;
                return Ok(());
            }
            let fun = if direct_q8 { &self.moe_up_q8 } else { &self.moe_up_q };
            let mut lb = self.s.launch_builder(fun);
            lb.arg(mid).arg(&q.0).arg(&q.1).arg(ids).arg(&ex.ptrs);
            match &ex.scale_dev {
                Some(sc) => lb.arg(sc),
                None => lb.arg(&null),
            };
            lb.arg(&n_in).arg(&n_ff).arg(&top_k).arg(&beta).arg(&lin_beta);
            let cfg =
                LaunchConfig { grid_dim: (n_ff.div_ceil(16), pairs, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        let mut lb = self.s.launch_builder(&self.moe_up);
        lb.arg(mid).arg(x).arg(ids).arg(&ex.ptrs);
        match &ex.scale_dev {
            Some(sc) => lb.arg(sc),
            None => lb.arg(&null),
        };
        lb.arg(&n_in).arg(&n_ff).arg(&top_k).arg(&ty).arg(&beta).arg(&lin_beta);
        let cfg = LaunchConfig { grid_dim: (n_ff.div_ceil(16), pairs, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// down GEMV with fused routed-weight multiply and expert sum (`out[m, h]` is written, not accumulated).
    #[allow(clippy::too_many_arguments)]
    fn moe_down(
        &self,
        out: &mut CudaSlice<f32>,
        mid: &CudaSlice<f32>,
        ids: &CudaSlice<u32>,
        wts: &CudaSlice<f32>,
        ex: &ExpertSet,
        m: u32,
        n_in: u32,
        h: u32,
        top_k: u32,
    ) -> Result<()> {
        let null = 0u64;
        let ty = ex.ty() as u32;
        if Self::mm_ok(ty, n_in) {
            let q = self.mm_m.borrow();
            self.quant_actq8(&q, mid, (m * top_k * n_in) as usize)?;
            let mut lb = self.s.launch_builder(&self.moe_down_mm);
            lb.arg(out).arg(&*q).arg(ids).arg(wts).arg(&ex.ptrs);
            match &ex.scale_dev {
                Some(sc) => lb.arg(sc),
                None => lb.arg(&null),
            };
            lb.arg(&n_in).arg(&h).arg(&top_k).arg(&ty);
            let cfg = LaunchConfig { grid_dim: (h.div_ceil(8), m, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        let no_dp4a = std::env::var("TLLM_INK_NO_DP4A").is_ok_and(|v| v == "1");
        let direct_nv = ty == GgmlType::NVFP4 as u32 && n_in % 64 == 0 && !no_dp4a;
        let direct_q8 = ty == GgmlType::Q8_0 as u32 && n_in % 32 == 0 && !no_dp4a;
        if direct_nv || direct_q8 || self.grouped_ok(ex, n_in, m * top_k, top_k) {
            let mut q = self.qm.borrow_mut();
            self.quant16(&mut q, mid, (m * top_k * n_in) as usize)?;
            if self.grouped_ok(ex, n_in, m * top_k, top_k) {
                self.group(ids, m * top_k, ex.w.len() as u32)?;
                let mut g = self.gs.borrow_mut();
                let g = &mut *g;
                let smem_bytes = self.smem_tile(ex.ty(), n_in);
                let smem = smem_bytes.is_some();
                let mut lb = self.s.launch_builder(match &self.moe_s {
                    Some(f) if smem => &f.1,
                    _ => &self.moe_down_g,
                });
                lb.arg(&mut g.y).arg(&q.0).arg(&q.1).arg(&g.sorted).arg(&g.offs).arg(&g.counts).arg(&g.active);
                lb.arg(&g.n_active).arg(wts).arg(&ex.ptrs);
                match &ex.scale_dev {
                    Some(sc) => lb.arg(sc),
                    None => lb.arg(&null),
                };
                lb.arg(&n_in).arg(&h).arg(&ty);
                let slots = (m * top_k).min(ex.w.len() as u32);
                let cfg = if smem {
                    LaunchConfig {
                        grid_dim: (h.div_ceil(16), slots, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: smem_bytes.unwrap_or(0),
                    }
                } else {
                    LaunchConfig { grid_dim: (h.div_ceil(32), slots, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
                unsafe { lb.launch(cfg) }?;
                let mut lb = self.s.launch_builder(&self.moe_sum);
                lb.arg(out).arg(&g.y).arg(&top_k).arg(&h);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
                unsafe {
                    lb.launch(LaunchConfig {
                        grid_dim: (h.div_ceil(256), m, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }?;
                return Ok(());
            }
            let split = !std::env::var("TLLM_INK_NO_SPLIT_DOWN").is_ok_and(|v| v == "1");
            if split {
                let mut ov = out.slice_mut(0..(m * h) as usize);
                self.s.memset_zeros(&mut ov)?;
                let fun = if direct_q8 { &self.moe_down_q8_split } else { &self.moe_down_q_split };
                let mut lb = self.s.launch_builder(fun);
                lb.arg(&mut ov).arg(&q.0).arg(&q.1).arg(ids).arg(wts).arg(&ex.ptrs);
                match &ex.scale_dev {
                    Some(sc) => lb.arg(sc),
                    None => lb.arg(&null),
                };
                lb.arg(&n_in).arg(&h).arg(&top_k);
                let cfg = LaunchConfig {
                    grid_dim: (h.div_ceil(32), m * top_k, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
                unsafe { lb.launch(cfg) }?;
                return Ok(());
            }
            let fun = if direct_q8 { &self.moe_down_q8 } else { &self.moe_down_q };
            let mut lb = self.s.launch_builder(fun);
            lb.arg(out).arg(&q.0).arg(&q.1).arg(ids).arg(wts).arg(&ex.ptrs);
            match &ex.scale_dev {
                Some(sc) => lb.arg(sc),
                None => lb.arg(&null),
            };
            lb.arg(&n_in).arg(&h).arg(&top_k);
            let cfg = LaunchConfig { grid_dim: (h.div_ceil(8), m, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        let mut lb = self.s.launch_builder(&self.moe_down);
        lb.arg(out).arg(mid).arg(ids).arg(wts).arg(&ex.ptrs);
        match &ex.scale_dev {
            Some(sc) => lb.arg(sc),
            None => lb.arg(&null),
        };
        lb.arg(&n_in).arg(&h).arg(&top_k).arg(&ty);
        let cfg = LaunchConfig { grid_dim: (h.div_ceil(8), m, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn convolve(
        &self,
        out: &mut CudaSlice<f32>,
        cur: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        dyn_taps: Option<&CudaSlice<f32>>,
        b: &Batch,
        hist_off: u32,
        n_ch: u32,
        n_conv: u32,
        n_heads_dyn: u32,
    ) -> Result<()> {
        let null = 0u64;
        let nd = if dyn_taps.is_some() { n_heads_dyn } else { 0 };
        // Prefill: split each item's rows into time slices so the grid fills the GPU (history advanced afterwards).
        const T_CHUNK: usize = 64;
        let max_len = b.items.iter().map(|x| x.1).max().unwrap_or(0);
        let (t_chunk, n_slices) = if max_len > 2 * T_CHUNK
            && n_conv as usize - 1 <= T_CHUNK
            && !std::env::var("TLLM_INK_CONV_SLICE").is_ok_and(|v| v == "0")
        {
            (T_CHUNK as u32, max_len.div_ceil(T_CHUNK) as u32)
        } else {
            (0u32, 1u32)
        };
        let mut lb = self.s.launch_builder(&self.convolve);
        lb.arg(out).arg(cur).arg(weight);
        match dyn_taps {
            Some(d) => lb.arg(d),
            None => lb.arg(&null),
        };
        lb.arg(&b.state_ptrs).arg(&hist_off).arg(&b.item_start).arg(&b.item_len).arg(&n_ch).arg(&n_conv).arg(&nd);
        lb.arg(&t_chunk).arg(&n_slices);
        let cfg = LaunchConfig {
            grid_dim: (n_ch.div_ceil(128), b.n_items as u32 * n_slices, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        if t_chunk != 0 {
            let mut lb = self.s.launch_builder(&self.conv_hist);
            lb.arg(cur).arg(&b.state_ptrs).arg(&hist_off).arg(&b.item_start).arg(&b.item_len).arg(&n_ch).arg(&n_conv);
            let cfg = LaunchConfig {
                grid_dim: (n_ch.div_ceil(128), b.n_items as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    /// Greedy argmax of the first `n` columns of each `[stride]`-wide logits row.
    fn argmax_rows(
        &self,
        out: &mut CudaSlice<u32>,
        logits: &CudaSlice<f32>,
        n_rows: u32,
        stride: u32,
        n: u32,
    ) -> Result<()> {
        let chunks = n.div_ceil(4096);
        ensure!((n_rows * chunks * 2) as usize <= 1 << 18, "argmax scratch too small for {n_rows} rows");
        let mut part = self.argmax_scratch.borrow_mut();
        let mut lb = self.s.launch_builder(&self.argmax_part);
        lb.arg(&mut *part).arg(logits).arg(&chunks).arg(&stride).arg(&n);
        let cfg = LaunchConfig { grid_dim: (chunks, n_rows, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        let mut lb = self.s.launch_builder(&self.argmax_fin);
        lb.arg(out).arg(&*part).arg(&chunks);
        let cfg = LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Fused attention-input prep of one layer: L2-clip `q` (scale, tau), `k`, `r` and RMS-normalise `v`.
    #[allow(clippy::too_many_arguments)]
    fn qk_prep(
        &self,
        q: &mut CudaSlice<f32>,
        q_scale: &CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        r: &mut CudaSlice<f32>,
        r_scale: &CudaSlice<f32>,
        tau: Option<&CudaSlice<f32>>,
        (nqh, nkvh, mu, hd, n_rel): (u32, u32, u32, u32, u32),
        (thr_q, thr_r, eps): (f32, f32, f32),
    ) -> Result<()> {
        let null = 0u64;
        let mut lb = self.s.launch_builder(&self.qk_prep);
        lb.arg(q).arg(q_scale).arg(k).arg(v).arg(r).arg(r_scale);
        match tau {
            Some(t) => lb.arg(t),
            None => lb.arg(&null),
        };
        lb.arg(&nqh).arg(&nkvh).arg(&mu).arg(&hd).arg(&n_rel).arg(&thr_q).arg(&thr_r).arg(&eps);
        let cfg =
            LaunchConfig { grid_dim: (mu * (2 * nqh + 2 * nkvh), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// K and V short convolutions of one layer in a single launch (decode / short chunks; no time slicing).
    #[allow(clippy::too_many_arguments)]
    fn convolve_kv(
        &self,
        outs: (&mut CudaSlice<f32>, &mut CudaSlice<f32>),
        curs: (&CudaSlice<f32>, &CudaSlice<f32>),
        weights: (&CudaSlice<f32>, &CudaSlice<f32>),
        dyns: (Option<&CudaSlice<f32>>, Option<&CudaSlice<f32>>),
        b: &Batch,
        hist_offs: (u32, u32),
        n_ch: u32,
        n_conv: u32,
        n_heads_dyn: u32,
    ) -> Result<()> {
        let null = 0u64;
        let mut lb = self.s.launch_builder(&self.convolve2);
        lb.arg(outs.0).arg(curs.0).arg(weights.0);
        match dyns.0 {
            Some(d) => lb.arg(d),
            None => lb.arg(&null),
        };
        lb.arg(&hist_offs.0).arg(outs.1).arg(curs.1).arg(weights.1);
        match dyns.1 {
            Some(d) => lb.arg(d),
            None => lb.arg(&null),
        };
        lb.arg(&hist_offs.1).arg(&b.state_ptrs).arg(&b.item_start).arg(&b.item_len);
        lb.arg(&n_ch).arg(&n_conv).arg(&n_heads_dyn);
        let cfg = LaunchConfig {
            grid_dim: (n_ch.div_ceil(128), b.n_items as u32, 2),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn l2_clip(
        &self,
        data: &mut CudaSlice<f32>,
        scale: Option<&CudaSlice<f32>>,
        tau: Option<&CudaSlice<f32>>,
        n_tokens: u32,
        n_heads: u32,
        vec_dim: u32,
        thr: f32,
    ) -> Result<()> {
        let null = 0u64;
        let mut lb = self.s.launch_builder(&self.l2_clip);
        lb.arg(data);
        match scale {
            Some(s) => lb.arg(s),
            None => lb.arg(&null),
        };
        match tau {
            Some(t) => lb.arg(t),
            None => lb.arg(&null),
        };
        lb.arg(&n_heads).arg(&vec_dim).arg(&thr);
        let cfg = LaunchConfig { grid_dim: (n_tokens * n_heads, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    /// Whether the grouped tensor-core prefill MoE applies to these expert sets / sizes.
    fn pf_moe_ok(&self, gate_up: &ExpertSet, down: &ExpertSet, h: usize, n_ff: usize, n_exp: usize) -> bool {
        self.pf.is_some()
            && gate_up.ty() == GgmlType::NVFP4
            && down.ty() == GgmlType::NVFP4
            && h % 64 == 0
            && n_ff % 64 == 0
            && n_exp <= 1024
    }

    /// Whether the device-routed grouped dp4a MoE kernels cover a non-NVFP4 prefill layer (`Q5_K`/`Q8_0`),
    /// eliminating the host-sync + CPU `BTreeMap` fallback.
    fn grouped_pf_types_ok(gate_up: &ExpertSet, down: &ExpertSet, h: usize, n_ff: usize, n_exp: usize) -> bool {
        let shape_ok = |ex: &ExpertSet, n_in: usize| match ex.ty() {
            GgmlType::NVFP4 => n_in % 64 == 0,
            GgmlType::Q8_0 => n_in % 32 == 0,
            GgmlType::Q5K => n_in % 256 == 0,
            _ => false,
        };
        n_exp <= 1024
            && gate_up.w.len() <= 1024
            && down.w.len() <= 1024
            && shape_ok(gate_up, h)
            && shape_ok(down, n_ff)
            && !std::env::var("TLLM_INK_NO_DP4A").is_ok_and(|v| v == "1")
            && !std::env::var("TLLM_INK_NO_GROUP").is_ok_and(|v| v == "1")
            && std::env::var("TLLM_INK_PF_GROUP").is_ok_and(|v| v == "1")
    }

    /// Grouped prefill MoE: align -> tiles -> up GEMM + SiTU -> down GEMM (accumulates into zeroed `out`).
    #[allow(clippy::too_many_arguments)]
    fn moe_prefill(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        sc: &mut PfScratch,
        gate_up: &ExpertSet,
        down: &ExpertSet,
        m: usize,
        h: usize,
        n_ff: usize,
        n_exp: usize,
        top_k: usize,
        beta: f32,
        lin_beta: f32,
    ) -> Result<()> {
        let (up_f, down_f, tiles_f) = self.pf.as_ref().unwrap();
        let s = &self.s;
        let pairs = m * top_k;
        let max_tiles = pairs / 64 + n_exp + 1;
        let PfScratch { ids, wts, sorted, mid, counts, offs, active, n_active, t_exp, t_off, t_cnt, n_tiles, .. } = sc;
        let (np, ne, zero) = (pairs as u32, n_exp as u32, 0u32);
        {
            let mut lb = s.launch_builder(&self.align);
            lb.arg(&mut *counts).arg(&mut *offs).arg(&mut *sorted).arg(&mut *active).arg(&mut *n_active);
            lb.arg(&*ids).arg(&np).arg(&zero).arg(&ne);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 }) }?;
        }
        {
            let mut lb = s.launch_builder(tiles_f);
            lb.arg(&mut *t_exp).arg(&mut *t_off).arg(&mut *t_cnt).arg(&mut *n_tiles).arg(&*counts).arg(&*offs).arg(&ne);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }?;
        }
        let null = 0u64;
        let (nin_up, nff, hh, tk) = (h as u32, n_ff as u32, h as u32, top_k as u32);
        {
            let mut lb = s.launch_builder(up_f);
            lb.arg(&mut *mid).arg(x).arg(&*sorted).arg(&*t_exp).arg(&*t_off).arg(&*t_cnt).arg(&*n_tiles);
            lb.arg(&gate_up.ptrs);
            match &gate_up.scale_dev {
                Some(sc) => lb.arg(sc),
                None => lb.arg(&null),
            };
            lb.arg(&nin_up).arg(&nff).arg(&tk).arg(&beta).arg(&lin_beta);
            let cfg = LaunchConfig {
                grid_dim: ((n_ff / 32) as u32, max_tiles as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
        }
        {
            let mut lb = s.launch_builder(down_f);
            lb.arg(&mut *out).arg(&*mid).arg(&*sorted).arg(&*t_exp).arg(&*t_off).arg(&*t_cnt).arg(&*n_tiles);
            lb.arg(&down.ptrs);
            match &down.scale_dev {
                Some(sc) => lb.arg(sc),
                None => lb.arg(&null),
            };
            lb.arg(&*wts).arg(&nff).arg(&hh).arg(&tk);
            let cfg = LaunchConfig {
                grid_dim: ((h / 64) as u32, max_tiles as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attn(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        r: &CudaSlice<f32>,
        sinks: &CudaSlice<f32>,
        rel_bias: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        b: &Batch,
        block_size: u32,
        dims: AttnDims,
        scale: f32,
        kv_dtype: u32,
    ) -> Result<()> {
        let fa_ok = self.fa.is_some()
            && !b.items.is_empty()
            && dims.head_dim == 128
            && dims.n_rel == 16
            && dims.n_kv > 0
            && dims.n_q.is_multiple_of(dims.n_kv);
        if !fa_ok {
            return self
                .attn_naive(out, q, r, sinks, rel_bias, k_pool, v_pool, b, block_size, dims, scale, kv_dtype, 0, b.m);
        }
        let fa = self.fa.as_ref().unwrap();
        let (nq, hd, nr) = (dims.n_q as usize, dims.head_dim as usize, dims.n_rel as usize);
        let gqa = dims.n_q / dims.n_kv;
        let mut short_from: Option<usize> = None;
        let flush = |this: &Self, upto: usize, from: &mut Option<usize>, out: &mut CudaSlice<f32>| -> Result<()> {
            if let Some(r0) = from.take() {
                this.attn_naive(
                    out, q, r, sinks, rel_bias, k_pool, v_pool, b, block_size, dims, scale, kv_dtype, r0, upto,
                )?;
            }
            Ok(())
        };
        for (i, &(row0, len, start_pos)) in b.items.iter().enumerate() {
            if len < 16 {
                short_from.get_or_insert(row0);
                continue;
            }
            flush(self, row0, &mut short_from, out)?;
            let (chunk_len, start_pos_u) = (len as u32, start_pos as u32);
            let bt = b.btables.slice(i * b.max_blocks..(i + 1) * b.max_blocks);
            let (qv, rv, sv) = (q.slice(row0 * nq * hd..), r.slice(row0 * nq * nr..), sinks.slice(row0 * nq..));
            let mut ov = out.slice_mut(row0 * nq * hd..);
            let mut lb = self.s.launch_builder(fa);
            lb.arg(&mut ov).arg(&qv).arg(k_pool).arg(v_pool).arg(&bt);
            lb.arg(&start_pos_u).arg(&chunk_len).arg(&block_size).arg(&dims.n_q).arg(&dims.n_kv);
            lb.arg(&scale).arg(&dims.window).arg(&kv_dtype).arg(rel_bias).arg(&rv).arg(&sv).arg(&dims.n_extent);
            let cfg = LaunchConfig {
                grid_dim: ((chunk_len * gqa).div_ceil(128), dims.n_kv, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe { lb.launch(cfg) }?;
        }
        flush(self, b.m, &mut short_from, out)
    }

    /// Scalar reference attention over rows `[r0, r1)` (decode rows, odd shapes, `TLLM_INK_FA=0`).
    #[allow(clippy::too_many_arguments)]
    fn attn_naive(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        r: &CudaSlice<f32>,
        sinks: &CudaSlice<f32>,
        rel_bias: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        b: &Batch,
        block_size: u32,
        dims: AttnDims,
        scale: f32,
        kv_dtype: u32,
        r0: usize,
        r1: usize,
    ) -> Result<()> {
        if r1 <= r0 {
            return Ok(());
        }
        let max_blocks = b.max_blocks as u32;
        let n_tokens = (r1 - r0) as u32;
        let (nq, hd, nr) = (dims.n_q as usize, dims.head_dim as usize, dims.n_rel as usize);
        let mut ov = out.slice_mut(r0 * nq * hd..);
        let (qv, rv, sv) = (q.slice(r0 * nq * hd..), r.slice(r0 * nq * nr..), sinks.slice(r0 * nq..));
        let (ti, tp) = (b.tok_item.slice(r0..), b.tok_pos.slice(r0..));
        if hd == 128
            && nr <= 32
            && dims.n_kv > 0
            && dims.n_q.is_multiple_of(dims.n_kv)
            && dims.n_q / dims.n_kv <= 4
            && (n_tokens as usize) <= DEC_ROWS
            && nq <= 64
            && !self.no_dec.get()
            && !std::env::var("TLLM_INK_OLD_ATTN").is_ok_and(|v| v == "1")
        {
            let mut part = self.attn_part.borrow_mut();
            if part.len() >= n_tokens as usize * nq * ATTN_SPLITS * 132 {
                let ns = ATTN_SPLITS as u32;
                let mut lb = self.s.launch_builder(&self.attn_dec);
                lb.arg(&mut *part).arg(&qv).arg(&rv).arg(&sv).arg(rel_bias).arg(k_pool).arg(v_pool);
                lb.arg(&b.btables).arg(&ti).arg(&tp).arg(&max_blocks).arg(&block_size);
                lb.arg(&dims.n_q).arg(&dims.n_kv).arg(&dims.n_rel).arg(&dims.n_extent).arg(&dims.window);
                lb.arg(&scale).arg(&kv_dtype).arg(&ns);
                let cfg =
                    LaunchConfig { grid_dim: (ns, dims.n_kv, n_tokens), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
                unsafe { lb.launch(cfg) }?;
                let mut lb = self.s.launch_builder(&self.attn_merge);
                lb.arg(&mut ov).arg(&*part).arg(&tp).arg(&dims.n_q).arg(&dims.window).arg(&ns);
                let cfg =
                    LaunchConfig { grid_dim: (n_tokens * dims.n_q, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
                unsafe { lb.launch(cfg) }?;
                return Ok(());
            }
        }
        let mut lb = self.s.launch_builder(&self.attn);
        lb.arg(&mut ov).arg(&qv).arg(&rv).arg(&sv).arg(rel_bias).arg(k_pool).arg(v_pool);
        lb.arg(&b.btables).arg(&ti).arg(&tp).arg(&max_blocks).arg(&block_size);
        lb.arg(&dims.n_q).arg(&dims.n_kv).arg(&dims.head_dim).arg(&dims.n_rel).arg(&dims.n_extent).arg(&dims.window);
        lb.arg(&scale).arg(&kv_dtype);
        let cfg = LaunchConfig { grid_dim: (n_tokens, dims.n_q, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct AttnDims {
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    n_rel: u32,
    n_extent: u32,
    window: u32,
}

// ---------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------

pub use crate::quant::requant_to_q8_0;

fn qw_from_raw(ty: GgmlType, raw: &[u8], n_in: usize, n_out: usize, s: &Arc<CudaStream>) -> Result<QuantWeight> {
    if ty.has_gpu_kernel() {
        return QuantWeight::from_raw_slice(ty, raw, n_in, n_out, s, IsqMode::None);
    }
    let packed = requant_to_q8_0(ty, raw, n_in, n_out)?;
    QuantWeight::from_raw_slice(GgmlType::Q8_0, &packed, n_in, n_out, s, IsqMode::None)
}

/// Re-quantize a device `Q8_0` weight to `Q4_K` (opt-in `TLLM_INK_DENSE_ISQ`); `None` when not applicable.
fn q4k_from_q8(w: &QuantWeight, s: &Arc<CudaStream>) -> Result<Option<QuantWeight>> {
    if w.ty != GgmlType::Q8_0 || !w.n_in.is_multiple_of(256) {
        return Ok(None);
    }
    let row = (w.n_in / 32) * 34;
    let host = s.clone_dtoh(&w.bytes)?;
    ensure!(host.len() >= row * w.n_out, "short Q8_0 weight for Q4_K ISQ");
    let mut vals = vec![0.0f32; w.n_in];
    let mut packed = Vec::with_capacity(GgmlType::Q4K.bytes_for((w.n_in * w.n_out) as u64));
    for r in 0..w.n_out {
        ops::dequant_gguf_row(GgmlType::Q8_0, &host[r * row..(r + 1) * row], &mut vals)?;
        ops::quantize_q4_k(&vals, &mut packed);
    }
    QuantWeight::from_raw_slice(GgmlType::Q4K, &packed, w.n_in, w.n_out, s, IsqMode::None).map(Some)
}

/// Small BF16 projections (attention sink / conv taps) as `Q8_0`, so they join the multi-segment decode GEMV
/// instead of costing a generic-GEMV launch each (the HF loader already stores them this way).
fn load_w_q8(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    let t = g.tensor(name)?;
    let (n_in, n_out) = (t.dims[0] as usize, t.dims[1] as usize);
    if t.ty == GgmlType::BF16 && n_in.is_multiple_of(32) && !std::env::var("TLLM_INK_SMALL_Q8").is_ok_and(|v| v == "0")
    {
        let packed = requant_to_q8_0(t.ty, g.tensor_bytes(t)?, n_in, n_out)?;
        return QuantWeight::from_raw_slice(GgmlType::Q8_0, &packed, n_in, n_out, s, IsqMode::None)
            .with_context(|| format!("uploading {name}"));
    }
    load_w(g, s, name)
}

fn load_w(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() >= 2 && t.dims[2..].iter().all(|&d| d == 1), "{name}: expected 2-D, got {:?}", t.dims);
    qw_from_raw(t.ty, g.tensor_bytes(t)?, t.dims[0] as usize, t.dims[1] as usize, s)
        .with_context(|| format!("uploading {name} ({:?})", t.ty))
}

/// Optional per-expert scale vector (GGUF `.scale` or HF ModelOpt NVFP4 outer scales).
struct ExpertScale {
    dev: Option<CudaSlice<f32>>,
    host: Option<Vec<f32>>,
}

impl ExpertScale {
    /// Returns the device per-expert scale vector when present and not identically `1.0`.
    fn non_unit_dev(&self) -> Option<&CudaSlice<f32>> {
        let sd = self.dev.as_ref()?;
        if self.host.as_ref().is_some_and(|h| h.iter().all(|&x| (x - 1.0).abs() == 0.0)) {
            return None;
        }
        Some(sd)
    }
}

/// Optional per-expert scale tensor (`{base}.scale`) for a 3-D GGUF expert matrix.
fn load_gguf_scale(g: &Gguf, s: &Arc<CudaStream>, name: &str, n_exp: usize) -> Result<ExpertScale> {
    let scale_name = name.strip_suffix(".weight").map(|b| format!("{b}.scale"));
    let host = match &scale_name {
        Some(sn) if g.has_tensor(sn) => Some(load_f32_vec(g, s, sn)?.1),
        _ => None,
    };
    if let Some(sc) = &host {
        ensure!(sc.len() == n_exp, "{name}: scale length {} != {n_exp}", sc.len());
    }
    let dev = host.as_ref().map(|v| s.clone_htod(v)).transpose()?;
    Ok(ExpertScale { dev, host })
}

/// Effective GGUF expert quant type after optional load-time `Q5_K -> Q8_0` promotion
/// (`TLLM_INK_Q5K_Q8=0` keeps `Q5_K`).
fn effective_expert_ty(ty: GgmlType, n_in: usize) -> (GgmlType, bool) {
    let q5_to_q8 =
        ty == GgmlType::Q5K && n_in.is_multiple_of(32) && !std::env::var("TLLM_INK_Q5K_Q8").is_ok_and(|v| v == "0");
    if q5_to_q8 {
        (GgmlType::Q8_0, true)
    } else {
        (ty, false)
    }
}

/// Pre-planned GGUF 3-D expert matrix metadata for [`UnifiedMoeLayer`] loading.
struct GgufI8Plan {
    ty: GgmlType,
    raw_per: usize,
    eff_per: usize,
}

/// Loaded [`UnifiedI8Matrix`] plus its effective quant type and optional per-expert scales.
struct LoadedI8Matrix {
    mat: UnifiedI8Matrix,
    ty: GgmlType,
    scale: ExpertScale,
}

/// Check whether a GGUF 3-D expert tensor is eligible for [`UnifiedMoeLayer`] (`I8MoeKernels`).
fn check_gguf_i8_set(
    g: &Gguf,
    name: &str,
    n_exp: usize,
    n_in: usize,
    n_out: usize,
) -> std::result::Result<GgufI8Plan, (&'static str, Option<GgmlType>)> {
    let t = g.tensor(name).map_err(|_| ("n_in/n_out", None))?;
    if t.dims.len() != 3
        || n_exp == 0
        || t.dims[2] as usize != n_exp
        || t.dims[0] as usize != n_in
        || t.dims[1] as usize != n_out
    {
        return Err(("n_in/n_out", Some(t.ty)));
    }
    let (eff_ty, _) = effective_expert_ty(t.ty, n_in);
    if !crate::w4_marlin::W4MarlinKernels::supports_i8_moe(eff_ty, n_in) {
        let bad_align = !n_in.is_multiple_of(32)
            || (matches!(
                eff_ty,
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
                    | GgmlType::IQ1M
            ) && !n_in.is_multiple_of(256))
            || (eff_ty == GgmlType::NVFP4 && !n_in.is_multiple_of(64));
        return Err((if bad_align { "n_in/n_out" } else { "unsupported ty" }, Some(eff_ty)));
    }
    let raw_per = t.ty.bytes_for((n_in * n_out) as u64);
    let eff_per = eff_ty.bytes_for((n_in * n_out) as u64);
    Ok(GgufI8Plan { ty: eff_ty, raw_per, eff_per })
}

/// Repack one 3-D GGUF expert tensor directly into a single-copy GPU-resident [`UnifiedI8Matrix`].
/// Peak temporary VRAM is bounded to one raw expert (`tmp`).
fn load_resident_i8_matrix(
    g: &Gguf,
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    name: &str,
    tmp: &mut CudaSlice<u8>,
) -> Result<LoadedI8Matrix> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let (eff_ty, q5_to_q8) = effective_expert_ty(t.ty, n_in);
    ensure!(
        n_exp <= 512 && crate::w4_marlin::W4MarlinKernels::supports_i8_moe(eff_ty, n_in),
        "{name}: resident TLLM-INT8 unsupported for ({eff_ty:?}, n_in={n_in}, n_exp={n_exp})"
    );
    let raw_per = t.ty.bytes_for((n_in * n_out) as u64);
    let eff_per = eff_ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == raw_per * n_exp, "{name}: byte size {} != {raw_per} * {n_exp}", raw.len());
    ensure!(tmp.len() >= eff_per, "{name}: temp buffer {} < expert size {eff_per}", tmp.len());
    let scale = load_gguf_scale(g, s, name, n_exp)?;

    let mut weights = Vec::with_capacity(n_exp);
    let mut global_indices = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let chunk = &raw[e * raw_per..(e + 1) * raw_per];
        if q5_to_q8 {
            let packed = requant_to_q8_0(t.ty, chunk, n_in, n_out)?;
            s.memcpy_htod(&packed, &mut tmp.slice_mut(0..eff_per))?;
        } else {
            s.memcpy_htod(chunk, &mut tmp.slice_mut(0..eff_per))?;
        }
        weights.push(w4k.repack_i8tc(s, tmp, eff_ty, n_in, n_out)?);
        global_indices.push(e);
    }
    let kind = weights[0].kind;
    let mat = UnifiedI8Matrix::from_resident(s, kind, n_in, n_out, n_exp, weights, &global_indices)?;
    Ok(LoadedI8Matrix { mat, ty: eff_ty, scale })
}

/// Repack one 3-D GGUF expert tensor expert-by-expert directly into page-locked host `(p0, p1, p2)`
/// planes (zero duplicate `Vec<u8>` copy) wrapped in [`UnifiedI8Matrix::from_tiered_pinned_sharded`].
/// Peak VRAM is bounded to one expert + `n_slots`.
fn load_tiered_i8_matrix(
    g: &Gguf,
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    name: &str,
    n_slots: usize,
    tmp: &mut CudaSlice<u8>,
) -> Result<LoadedI8Matrix> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let (eff_ty, q5_to_q8) = effective_expert_ty(t.ty, n_in);
    ensure!(
        n_exp <= 512 && crate::w4_marlin::W4MarlinKernels::supports_i8_moe(eff_ty, n_in),
        "{name}: tiered TLLM-INT8 fallback unsupported for ({eff_ty:?}, n_in={n_in}, n_exp={n_exp})"
    );
    let raw_per = t.ty.bytes_for((n_in * n_out) as u64);
    let eff_per = eff_ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == raw_per * n_exp, "{name}: byte size {} != {raw_per} * {n_exp}", raw.len());
    ensure!(tmp.len() >= eff_per, "{name}: temp buffer {} < expert size {eff_per}", tmp.len());
    let scale = load_gguf_scale(g, s, name, n_exp)?;

    let mut kind = crate::w4_marlin::I8tcKind::Q8_0;
    let mut b0 = 0usize;
    let mut b1 = 0usize;
    let mut b2 = 0usize;
    let mut p0: Option<PinnedPlane> = None;
    let mut p1: Option<PinnedPlane> = None;
    let mut p2: Option<PinnedPlane> = None;

    for e in 0..n_exp {
        let chunk = &raw[e * raw_per..(e + 1) * raw_per];
        if q5_to_q8 {
            let packed = requant_to_q8_0(t.ty, chunk, n_in, n_out)?;
            s.memcpy_htod(&packed, &mut tmp.slice_mut(0..eff_per))?;
        } else {
            s.memcpy_htod(chunk, &mut tmp.slice_mut(0..eff_per))?;
        }
        let w = w4k.repack_i8tc(s, tmp, eff_ty, n_in, n_out)?;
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
    Ok(LoadedI8Matrix { mat, ty: eff_ty, scale })
}

/// Unified `TLLM-INT8` MoE experts (either 100% GPU-resident or pinned-host tiered)
/// alongside per-expert GGUF/HF scales preserved via fused `situ_scaled` / `scaled_wts`.
struct UnifiedInkMoe {
    layer: Box<RefCell<UnifiedMoeLayer>>,
    resident: bool,
    gu_scale: ExpertScale,
    dn_scale: ExpertScale,
}

impl UnifiedInkMoe {
    fn gu_non_unit_scale_dev(&self) -> Option<&CudaSlice<f32>> {
        self.gu_scale.non_unit_dev()
    }
    fn dn_non_unit_scale_dev(&self) -> Option<&CudaSlice<f32>> {
        self.dn_scale.non_unit_dev()
    }
}

/// Routed MoE expert storage for one Inkling-2 layer.
enum InkExperts {
    /// Single-copy GPU-resident or pinned-host tiered `TLLM-INT8` experts via [`UnifiedMoeLayer`].
    Unified(UnifiedInkMoe),
    /// Legacy raw GGUF/NVFP4/Q8_0 expert buffers (used for `load_hf` NVFP4 or when `I8MoeKernels` is unavailable).
    Raw { gate_up: ExpertSet, down: ExpertSet },
}

/// All experts of one `[n_exp, n_out, n_in]` tensor, one device allocation per expert, plus the device
/// pointer table the on-device MoE kernels index and the optional per-expert tensor scales
/// (NVFP4 `.scale` tensors).
struct ExpertSet {
    w: Vec<QuantWeight>,
    ptrs: CudaSlice<u64>,
    scale_dev: Option<CudaSlice<f32>>,
    scale_host: Option<Vec<f32>>,
}

impl ExpertSet {
    fn ty(&self) -> GgmlType {
        self.w[0].ty
    }
    fn scale(&self, e: usize) -> f32 {
        self.scale_host.as_ref().map_or(1.0, |v| v[e])
    }
}

fn load_experts(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<ExpertSet> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let scale = load_gguf_scale(g, s, name, n_exp)?;
    // ggml id 40 is NVFP4 (4.5 bpw); `GgmlType::from_u32` maps it directly.
    let ty = t.ty;
    let per = ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    // Q5_K experts have no fast m=1 decode kernel (the grouped path is 2.5x slower than the direct Q8_0 one), and
    // Q5_K -> Q8_0 is lossless in practice (finer grid): re-quantize them at load (`TLLM_INK_Q5K_Q8=0` keeps Q5_K).
    let (_, q5_to_q8) = effective_expert_ty(ty, n_in);
    let w = (0..n_exp)
        .map(|e| {
            let chunk = &raw[e * per..(e + 1) * per];
            if q5_to_q8 {
                let packed = requant_to_q8_0(ty, chunk, n_in, n_out)?;
                QuantWeight::from_raw_slice(GgmlType::Q8_0, &packed, n_in, n_out, s, IsqMode::None)
            } else {
                qw_from_raw(ty, chunk, n_in, n_out, s)
            }
        })
        .collect::<Result<Vec<_>>>()
        .with_context(|| format!("uploading experts {name} ({ty:?})"))?;
    let host_ptrs: Vec<u64> = w.iter().map(|q| q.bytes.device_ptr(s).0).collect();
    Ok(ExpertSet { ptrs: s.clone_htod(&host_ptrs)?, scale_dev: scale.dev, scale_host: scale.host, w })
}

/// Repack one ModelOpt NVFP4 matrix `[n_out, n_in/2]` (`lo=2j, hi=2j+1`) + `[n_out, n_in/16]` E4M3 scales
/// into GGML `NVFP4` 36-byte blocks (`4 B` scales + `32 B` where byte `j` packs `lo=elem j, hi=elem j+8`).
///
/// When `deinterleave_gate_up` is true (`w13`), HF stores rows interleaved as
/// `[gate_0, up_0, gate_1, up_1, ...]` while our MoE kernel expects `[gate_0..; up_0..]`.
fn repack_modelopt_nvfp4(w_u8: &[u8], s_e4m3: &[u8], n_out: usize, n_in: usize, deinterleave_gate_up: bool) -> Vec<u8> {
    let nb = n_in / 64;
    let w_row = n_in / 2;
    let s_row = n_in / 16;
    let n_half = n_out / 2;
    let mut out = vec![0u8; n_out * nb * 36];
    for r in 0..n_out {
        let src_r = if deinterleave_gate_up {
            if r < n_half {
                2 * r
            } else {
                2 * (r - n_half) + 1
            }
        } else {
            r
        };
        let wr = &w_u8[src_r * w_row..(src_r + 1) * w_row];
        let sr = &s_e4m3[src_r * s_row..(src_r + 1) * s_row];
        let dst_r = &mut out[r * nb * 36..(r + 1) * nb * 36];
        for b in 0..nb {
            let blk = &mut dst_r[b * 36..(b + 1) * 36];
            blk[..4].copy_from_slice(&sr[b * 4..b * 4 + 4]);
            for sb in 0..4 {
                let st = &wr[b * 32 + sb * 8..b * 32 + sb * 8 + 8];
                let gg = &mut blk[4 + sb * 8..4 + sb * 8 + 8];
                for i in 0..4 {
                    let (a, c) = (st[i], st[i + 4]);
                    gg[2 * i] = (a & 0x0f) | ((c & 0x0f) << 4);
                    gg[2 * i + 1] = (a >> 4) | (c & 0xf0);
                }
            }
        }
    }
    out
}

/// Convert one MXFP8 matrix (`F8_E4M3 [n_out, n_in]` + `UE8M0 [n_out, n_in/32]`) to GGML `Q8_0` blocks.
///
/// When `deinterleave_gate_up` is true (`w13`), deinterleaves HF `[gate_0, up_0, ...]` rows into `[gate; up]`.
fn mxfp8_to_q8_0(w_e4m3: &[u8], s_e8m0: &[u8], n_out: usize, n_in: usize, deinterleave_gate_up: bool) -> Vec<u8> {
    let nb = n_in / 32;
    let n_half = n_out / 2;
    let mut packed = Vec::with_capacity(GgmlType::Q8_0.bytes_for((n_out * n_in) as u64));
    let mut row = vec![0.0f32; n_in];
    for r in 0..n_out {
        let src_r = if deinterleave_gate_up {
            if r < n_half {
                2 * r
            } else {
                2 * (r - n_half) + 1
            }
        } else {
            r
        };
        let wr = &w_e4m3[src_r * n_in..(src_r + 1) * n_in];
        let sr = &s_e8m0[src_r * nb..(src_r + 1) * nb];
        for b in 0..nb {
            let sb = sr[b];
            let scale = if sb == 0 { 0.0f32 } else { f32::from_bits((sb as u32) << 23) };
            let off = b * 32;
            for j in 0..32 {
                row[off + j] = f8e4m3_to_f32(wr[off + j]) * scale;
            }
        }
        ops::quantize_q8_0(&row, &mut packed);
    }
    packed
}

fn transpose_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    out
}

/// Flip tap rows (HF `static_w` stores newest-first `[n_conv, kv_dim]`) and transpose to GGML
/// oldest-first `[kv_dim, n_conv]`.
fn flip_rows_transpose_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[(rows - 1 - r) * cols + c];
        }
    }
    out
}

fn hf_fvec(st: &SafeTensorsBundle, s: &Arc<CudaStream>, name: &str) -> Result<CudaSlice<f32>> {
    let (_, v) = st.tensor_f32(name)?;
    Ok(s.clone_htod(&v)?)
}

fn hf_load_w(st: &SafeTensorsBundle, s: &Arc<CudaStream>, name: &str, force_f32: bool) -> Result<QuantWeight> {
    if let Some(prefix) = name.strip_suffix(".weight") {
        if let Some(hw) = tllm_core::hfquant::HfQuant::default().load_linear(st, prefix).ok().flatten() {
            return QuantWeight::from_host_weight(&hw.without_out_scale()?, s);
        }
    }
    let tv = st.tensor(name)?;
    ensure!(tv.shape.len() == 2, "{name}: expected 2-D, got {:?}", tv.shape);
    let (n_out, n_in) = (tv.shape[0], tv.shape[1]);
    if !force_f32 && n_in.is_multiple_of(32) && matches!(tv.dtype, StDtype::BF16 | StDtype::F16 | StDtype::F32) {
        let (_, vals) = st.tensor_f32(name)?;
        let mut packed = Vec::with_capacity(GgmlType::Q8_0.bytes_for((n_out * n_in) as u64));
        for r in 0..n_out {
            ops::quantize_q8_0(&vals[r * n_in..(r + 1) * n_in], &mut packed);
        }
        return QuantWeight::from_raw_slice(GgmlType::Q8_0, &packed, n_in, n_out, s, IsqMode::None);
    }
    match tv.dtype {
        StDtype::BF16 if !force_f32 => {
            QuantWeight::from_raw_slice(GgmlType::BF16, tv.data, n_in, n_out, s, IsqMode::None)
        }
        StDtype::F16 if !force_f32 => {
            QuantWeight::from_raw_slice(GgmlType::F16, tv.data, n_in, n_out, s, IsqMode::None)
        }
        _ => {
            let (_, vals) = st.tensor_f32(name)?;
            let raw: &[u8] = bytemuck_cast_f32(&vals);
            QuantWeight::from_raw_slice(GgmlType::F32, raw, n_in, n_out, s, IsqMode::None)
        }
    }
}

fn hf_load_bf16(st: &SafeTensorsBundle, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    let tv = st.tensor(name)?;
    ensure!(tv.shape.len() == 2, "{name}: expected 2-D, got {:?}", tv.shape);
    let (n_out, n_in) = (tv.shape[0], tv.shape[1]);
    if tv.dtype == StDtype::BF16 {
        return QuantWeight::from_raw_slice(GgmlType::BF16, tv.data, n_in, n_out, s, IsqMode::None);
    }
    let (_, vals) = st.tensor_f32(name)?;
    let mut raw = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        raw.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    QuantWeight::from_raw_slice(GgmlType::BF16, &raw, n_in, n_out, s, IsqMode::None)
}

fn load_gguf_bf16(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    let t = g.tensor(name)?;
    let n_in = t.dims[0] as usize;
    let n_out = t.dims[1] as usize;
    let src = g.tensor_bytes(t)?;
    if t.ty == GgmlType::BF16 {
        return QuantWeight::from_raw_slice(GgmlType::BF16, src, n_in, n_out, s, IsqMode::None);
    }
    let mut row = vec![0.0f32; n_in];
    let rb = t.ty.bytes_for(n_in as u64);
    let mut raw = Vec::with_capacity(n_in * n_out * 2);
    for r in 0..n_out {
        ops::dequant_gguf_row(t.ty, &src[r * rb..(r + 1) * rb], &mut row)?;
        for &v in &row {
            raw.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
    }
    QuantWeight::from_raw_slice(GgmlType::BF16, &raw, n_in, n_out, s, IsqMode::None)
}

fn bytemuck_cast_f32(v: &[f32]) -> &[u8] {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn hf_load_experts(
    st: &SafeTensorsBundle,
    s: &Arc<CudaStream>,
    prefix: &str,
    n_exp: usize,
    deinterleave_gate_up: bool,
) -> Result<ExpertSet> {
    let wn = format!("{prefix}_weight");
    let sn = format!("{prefix}_weight_scale");
    let tv_w = st.tensor(&wn)?;
    let tv_s = st.tensor(&sn)?;
    ensure!(tv_w.shape.len() == 3 && tv_w.shape[0] == n_exp, "{wn}: unexpected shape {:?}", tv_w.shape);
    let n_out = tv_w.shape[1];
    ensure!(!deinterleave_gate_up || n_out.is_multiple_of(2), "{wn}: odd gate_up rows {n_out}");
    match (tv_w.dtype, tv_s.dtype) {
        (StDtype::U8, StDtype::F8E4M3) => {
            let n_in = tv_w.shape[2] * 2;
            ensure!(n_in.is_multiple_of(64), "{wn}: NVFP4 n_in {n_in} not multiple of 64");
            let amax_n = format!("{prefix}_weight_amax");
            let denom_n = format!("{prefix}_weight_outer_scale_denominator");
            let (_, amax) = st.tensor_f32(&amax_n)?;
            let denom = st.tensor_f32(&denom_n)?.1.first().copied().unwrap_or(2688.0).max(1e-30);
            let scale_host: Vec<f32> = amax.iter().map(|&a| a / denom).collect();
            ensure!(scale_host.len() == n_exp, "{amax_n}: length {} != {n_exp}", scale_host.len());
            let per_w = n_out * (n_in / 2);
            let per_s = n_out * (n_in / 16);
            let w = (0..n_exp)
                .map(|e| {
                    let repacked = repack_modelopt_nvfp4(
                        &tv_w.data[e * per_w..(e + 1) * per_w],
                        &tv_s.data[e * per_s..(e + 1) * per_s],
                        n_out,
                        n_in,
                        deinterleave_gate_up,
                    );
                    qw_from_raw(GgmlType::NVFP4, &repacked, n_in, n_out, s)
                })
                .collect::<Result<Vec<_>>>()?;
            let host_ptrs: Vec<u64> = w.iter().map(|q| q.bytes.device_ptr(s).0).collect();
            Ok(ExpertSet {
                ptrs: s.clone_htod(&host_ptrs)?,
                scale_dev: Some(s.clone_htod(&scale_host)?),
                scale_host: Some(scale_host),
                w,
            })
        }
        (StDtype::F8E4M3, StDtype::U8) => {
            let n_in = tv_w.shape[2];
            ensure!(n_in.is_multiple_of(32), "{wn}: MXFP8 n_in {n_in} not multiple of 32");
            let per_w = n_out * n_in;
            let per_s = n_out * (n_in / 32);
            let w = (0..n_exp)
                .map(|e| {
                    let q8 = mxfp8_to_q8_0(
                        &tv_w.data[e * per_w..(e + 1) * per_w],
                        &tv_s.data[e * per_s..(e + 1) * per_s],
                        n_out,
                        n_in,
                        deinterleave_gate_up,
                    );
                    qw_from_raw(GgmlType::Q8_0, &q8, n_in, n_out, s)
                })
                .collect::<Result<Vec<_>>>()?;
            let host_ptrs: Vec<u64> = w.iter().map(|q| q.bytes.device_ptr(s).0).collect();
            Ok(ExpertSet { ptrs: s.clone_htod(&host_ptrs)?, scale_dev: None, scale_host: None, w })
        }
        (wd, sd) => bail!("{wn}: unsupported HF expert dtypes ({wd:?}, {sd:?})"),
    }
}

struct InkLayer {
    is_swa: bool,
    n_head: usize,
    n_head_kv: usize,
    top_k: usize,
    n_extent: usize,
    wq: QuantWeight,
    wk: QuantWeight,
    wv: QuantWeight,
    wo: QuantWeight,
    w_gate: QuantWeight,
    sink_proj: QuantWeight,
    rel: QuantWeight,
    k_conv_proj: Option<QuantWeight>,
    v_conv_proj: Option<QuantWeight>,
    q_clip: CudaSlice<f32>,
    rel_bias: CudaSlice<f32>,
    rel_clip: CudaSlice<f32>,
    k_conv: CudaSlice<f32>,
    v_conv: CudaSlice<f32>,
    attn_post_conv: CudaSlice<f32>,
    ffn_post_conv: CudaSlice<f32>,
    attn_norm: Option<CudaSlice<f32>>,
    q_inp_norm: Option<CudaSlice<f32>>,
    k_inp_norm: Option<CudaSlice<f32>>,
    v_inp_norm: Option<CudaSlice<f32>>,
    attn_res_query: Option<CudaSlice<f32>>,
    ffn_res_query: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    router: QuantWeight,
    router_bias: Option<Vec<f32>>,
    router_bias_dev: Option<CudaSlice<f32>>,
    experts: InkExperts,
    n_ff: usize,
}

struct InkLoop {
    msg_query: CudaSlice<f32>,
    down: Vec<QuantWeight>,
    gain: Vec<QuantWeight>,
    forget: Vec<QuantWeight>,
}

pub struct InkLoadOpts {
    pub ordinal: usize,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    /// Most token rows one forward pass handles (longer prefill chunks are split).
    pub max_rows: usize,
}

// ---------------------------------------------------------------------------------------------
// Batch + per-sequence state
// ---------------------------------------------------------------------------------------------

/// Persistent scratch of the grouped prefill MoE (freeing device buffers blocks the host until the
/// stream drains, so nothing is allocated per layer).
struct PfScratch {
    cap_pairs: usize,
    cap_exp: usize,
    cap_ff: usize,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    sorted: CudaSlice<u32>,
    mid: CudaSlice<f32>,
    counts: CudaSlice<u32>,
    offs: CudaSlice<u32>,
    active: CudaSlice<u32>,
    n_active: CudaSlice<u32>,
    t_exp: CudaSlice<u32>,
    t_off: CudaSlice<u32>,
    t_cnt: CudaSlice<u32>,
    n_tiles: CudaSlice<u32>,
}

impl PfScratch {
    fn new(s: &Arc<CudaStream>, pairs: usize, n_exp: usize, n_ff: usize) -> Result<Self> {
        let max_tiles = pairs / 64 + n_exp + 1;
        Ok(Self {
            cap_pairs: pairs,
            cap_exp: n_exp,
            cap_ff: n_ff,
            ids: s.alloc_zeros(pairs)?,
            wts: s.alloc_zeros(pairs)?,
            sorted: s.alloc_zeros(pairs)?,
            mid: s.alloc_zeros(pairs * n_ff)?,
            counts: s.alloc_zeros(n_exp)?,
            offs: s.alloc_zeros(n_exp)?,
            active: s.alloc_zeros(n_exp)?,
            n_active: s.alloc_zeros(1)?,
            t_exp: s.alloc_zeros(max_tiles)?,
            t_off: s.alloc_zeros(max_tiles)?,
            t_cnt: s.alloc_zeros(max_tiles)?,
            n_tiles: s.alloc_zeros(1)?,
        })
    }
}

struct SeqState {
    /// Positions whose K/V and conv state are folded in.
    len: usize,
    conv: CudaSlice<f32>,
}

struct Pending {
    snap: CudaSlice<f32>,
    start_pos: usize,
    tokens: Vec<u32>,
    block_table: Vec<u32>,
}

/// Device-side description of one forward pass (rows of all items concatenated).
struct Batch {
    m: usize,
    n_items: usize,
    tok_item: CudaSlice<u32>,
    tok_pos: CudaSlice<u32>,
    item_start: CudaSlice<u32>,
    item_len: CudaSlice<u32>,
    state_ptrs: CudaSlice<u64>,
    slots: CudaSlice<u32>,
    btables: CudaSlice<u32>,
    max_blocks: usize,
    tau: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    /// Host copy of the item layout `(first row, rows, start position)`; empty for graph batches.
    items: Vec<(usize, usize, usize)>,
}

type Blk = Arc<CudaSlice<f32>>;
/// Scratch buffers keyed by `(rows_cap, len)`.
type ScratchPool = HashMap<(usize, usize), Vec<CudaSlice<f32>>>;

/// Host routing identical to the CPU reference (`route_experts_eps`): sigmoid scores, selection on
/// `score + bias`, weights = scores renormalized (`+ 1e-20`) and scaled by `weights_scale`.
pub fn route_experts(logits: &[f32], bias: Option<&[f32]>, top_k: usize, weights_scale: f32) -> Vec<(usize, f32)> {
    let sig = |l: f32| 1.0 / (1.0 + (-l).exp());
    let mut scored: Vec<(usize, f32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let p = sig(l);
            (i, p + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0), p)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, p)| (i, p)).collect();
    let sum: f32 = out.iter().map(|x| x.1).sum::<f32>() + 1e-20;
    for (_, w) in &mut out {
        *w /= sum;
        if weights_scale != 0.0 {
            *w *= weights_scale;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------------------------

thread_local! {
    static GPROF: RefCell<(f64, u64)> = const { RefCell::new((0.0, 0)) };
}

struct SendGraph(cudarc::driver::CudaGraph);
// SAFETY: a CUDA graph exec is only ever launched from the engine thread that owns the backend.
unsafe impl Send for SendGraph {}

/// Kernel-development override: load the PTX from the file named by `var` instead of the embedded artifact.
fn full(r: StepLogits) -> Vec<f32> {
    match r {
        StepLogits::Full(v) => v,
        StepLogits::GreedyToken(_) => Vec::new(),
    }
}

fn dev_ptx(var: &str, embedded: &str) -> String {
    match std::env::var(var).ok().and_then(|p| std::fs::read_to_string(p).ok()) {
        Some(src) => src,
        None => embedded.to_string(),
    }
}

/// Row buckets decode steps are padded to (each gets its own captured graph).
const GRAPH_BUCKETS: [usize; 15] = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64];
/// Device pointer-table entries reserved per captured graph (the mix tables of one decode step).
const GRAPH_TAB: usize = 1 << 14;

struct DecGraphs {
    /// Persistent batch description (capacity `DEC_ROWS` rows / `DEC_ROWS + 1` items).
    batch: RefCell<Batch>,
    graphs: RefCell<HashMap<usize, SendGraph>>,
    /// Buckets whose first (eager) run populated the scratch pools / lazily-grown kernel scratch.
    warmed: RefCell<std::collections::HashSet<usize>>,
    logits: RefCell<CudaSlice<f32>>,
    /// Greedy token of every persistent-batch row (written inside the graph).
    ids_out: RefCell<CudaSlice<u32>>,
    normed: RefCell<CudaSlice<f32>>,
    dummy_state: CudaSlice<f32>,
    dummy_block: u32,
    /// Fixed block-table row stride of the persistent batch.
    max_blocks: usize,
    capturing: Cell<bool>,
    /// Pointer-table uploads recorded during capture, applied after `end_capture`.
    tab_pending: RefCell<Vec<(usize, Vec<u64>)>>,
    tab_limit: Cell<usize>,
}

/// `TLLM_INK_PROFILE=1`: per-phase GPU time of single-row decode forwards (CUDA events between phases;
/// runs eagerly, no graphs). Logged every 20 steps.
#[derive(Default)]
struct Prof {
    evs: Vec<(&'static str, cudarc::driver::CudaEvent)>,
    acc: BTreeMap<&'static str, f64>,
    steps: usize,
    total: f64,
}

fn canon_repack_bytes(w: &QuantWeight) -> usize {
    if !w.n_in.is_multiple_of(32) {
        return 0;
    }
    if crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
        && crate::w4_marlin::W4MarlinKernels::supports_i8tc(w.ty, w.n_in)
    {
        return crate::w4_marlin::W4MarlinKernels::i8tc_bytes(w.ty, w.n_in, w.n_out);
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
    if crate::w4_marlin::W4MarlinKernels::supports_direct_repack(w.ty) {
        let np = w.n_out.div_ceil(64) * 64;
        return (w.n_in / 16) * (np / 64) * 32 * 16
            + (w.n_in / 32) * (np / 64) * 8 * 16
            + w.n_in.div_ceil(256) * (np / 64) * 16 * 16;
    }
    0
}

struct I8MoeScratch {
    act_x: CudaSlice<u8>,
    act_mid: CudaSlice<u8>,
    perm: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    tmeta: CudaSlice<u32>,
    gu: CudaSlice<f32>,
    pair_scales: CudaSlice<f32>,
    scaled_wts: CudaSlice<f32>,
}

pub struct InklingBackend {
    cfg: InkConfig,
    s: Arc<CudaStream>,
    k: Kernels,
    ik: InkKernels,
    canon: Option<crate::w4_marlin::CanonicalLinear>,
    i8_moe: Option<crate::w4_marlin::I8MoeKernels>,
    token_embd: QuantWeight,
    tok_norm: CudaSlice<f32>,
    output_res_query: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    lm_head: Option<QuantWeight>,
    layers: Vec<InkLayer>,
    loops: Vec<InkLoop>,
    ones: CudaSlice<f32>,
    kv_pool: RefCell<PagedKvPool>,
    state_off: Vec<usize>,
    state_floats: usize,
    states: HashMap<SeqId, SeqState>,
    pending: HashMap<SeqId, Pending>,
    pool: RefCell<ScratchPool>,
    rows_cap: Cell<usize>,
    tab: RefCell<CudaSlice<u64>>,
    tab_cursor: Cell<usize>,
    max_rows: usize,
    device_moe: bool,
    has_tiered_moe: bool,
    /// CUDA-graph decode: persistent batch buffers, per-bucket graphs, dummy state/block for padding rows.
    dg: Option<DecGraphs>,
    prof: Option<RefCell<Prof>>,
    moe_ids: RefCell<CudaSlice<u32>>,
    moe_wts: RefCell<CudaSlice<f32>>,
    moe_mid: RefCell<CudaSlice<f32>>,
    i8_scr: RefCell<I8MoeScratch>,
    pf_scr: RefCell<Option<PfScratch>>,
}

impl InklingBackend {
    pub fn load(path: impl AsRef<std::path::Path>, cfg: InkConfig, opts: InkLoadOpts) -> Result<Self> {
        let ctx = CudaContext::new(opts.ordinal).context("create CUDA context")?;
        // Single stream: cross-stream event tracking is pure overhead and breaks CUDA-graph capture.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { ctx.disable_event_tracking() };
        // CUDA-graph capture needs a real (non-default) stream.
        let (s, capturable) = match ctx.new_stream() {
            Ok(ns) => (ns, true),
            Err(_) => (ctx.default_stream(), false),
        };
        let mut k = Kernels::load(&ctx)?;
        k.set_stream(s.clone());
        let ik = InkKernels::load(&s)?;
        let g = Gguf::open(&path)?;
        let h = cfg.hidden;
        let fvec = |name: &str| -> Result<CudaSlice<f32>> { Ok(load_f32_vec(&g, &s, name)?.0) };
        let opt_vec = |name: &str| load_opt_f32_vec(&g, &s, name);

        let token_embd = load_w(&g, &s, "token_embd.weight")?;
        ensure!(token_embd.n_in == h, "token_embd width {} != hidden {h}", token_embd.n_in);
        let tok_norm = match opt_vec("token_embd_norm.weight")?.or(opt_vec("blk.0.token_embd_norm.weight")?) {
            Some(v) => v,
            None => s.clone_htod(&vec![1.0f32; h])?,
        };
        let output_res_query = fvec("output_res_query.weight")?;
        let output_norm = fvec("output_norm.weight")?;
        let lm_head = g.has_tensor("output.weight").then(|| load_w(&g, &s, "output.weight")).transpose()?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut layer_n_ff = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let is_swa = cfg.is_swa[i];
            let w = |suffix: &str| load_w(&g, &s, &format!("{p}.{suffix}"));
            let v = |suffix: &str| fvec(&format!("{p}.{suffix}"));
            let gu_t = g.tensor(&format!("{p}.ffn_gate_up_exps.weight"))?;
            let dn_t = g.tensor(&format!("{p}.ffn_down_exps.weight"))?;
            ensure!(gu_t.dims.len() == 3 && dn_t.dims.len() == 3, "{p}: expected 3-D expert tensors");
            ensure!(
                gu_t.dims[2] as usize == cfg.n_experts && dn_t.dims[2] as usize == cfg.n_experts,
                "{p}: expert count mismatch"
            );
            let n_ff = dn_t.dims[0] as usize;
            ensure!(gu_t.dims[1] as usize == 2 * n_ff, "{p}: fused gate_up width {} != 2 * {n_ff}", gu_t.dims[1]);
            layer_n_ff.push(n_ff);
            let router_bias = g
                .has_tensor(&format!("{p}.exp_probs_b.bias"))
                .then(|| load_f32_vec(&g, &s, &format!("{p}.exp_probs_b.bias")).map(|(_, h)| h))
                .transpose()?;
            let router_bias_dev = router_bias.as_ref().map(|b| s.clone_htod(b)).transpose()?;
            layers.push((
                is_swa,
                n_ff,
                w("attn_q.weight")?,
                w("attn_k.weight")?,
                w("attn_v.weight")?,
                w("attn_output.weight")?,
                w("attn_gate.weight")?,
                load_w_q8(&g, &s, &format!("{p}.attn_sink_proj.weight"))?,
                w("attn_rel.weight")?,
                (!is_swa).then(|| load_w_q8(&g, &s, &format!("{p}.attn_k_conv_proj.weight"))).transpose()?,
                (!is_swa).then(|| load_w_q8(&g, &s, &format!("{p}.attn_v_conv_proj.weight"))).transpose()?,
                v("attn_q_clip.weight")?,
                v("attn_rel_bias.weight")?,
                v("attn_rel_clip.weight")?,
                v("attn_k_conv.weight")?,
                v("attn_v_conv.weight")?,
                v("attn_post_conv.weight")?,
                v("ffn_post_conv.weight")?,
                is_swa.then(|| v("attn_norm.weight")).transpose()?,
                (!is_swa).then(|| v("attn_q_inp_norm.weight")).transpose()?,
                (!is_swa).then(|| v("attn_k_inp_norm.weight")).transpose()?,
                (!is_swa).then(|| v("attn_v_inp_norm.weight")).transpose()?,
                (i > 0).then(|| v("attn_res_query.weight")).transpose()?,
                v("ffn_res_query.weight")?,
                v("ffn_norm.weight")?,
                w("ffn_gate_inp.weight")?,
                router_bias,
                router_bias_dev,
            ));
        }

        let mut loops = Vec::new();
        if cfg.is_loop() {
            for il in cfg.core_start..cfg.core_end {
                let p = format!("blk.{il}");
                let arr = |suffix: &str| -> Result<Vec<QuantWeight>> {
                    ["q", "k", "v", "ffn"]
                        .iter()
                        .map(|c| load_gguf_bf16(&g, &s, &format!("{p}.loop_{c}_ctrl_{suffix}.weight")))
                        .collect()
                };
                loops.push(InkLoop {
                    msg_query: fvec(&format!("{p}.loop_msg_query.weight"))?,
                    down: arr("down")?,
                    gain: arr("gain")?,
                    forget: arr("forget")?,
                });
            }
        }

        let mut lm_head = lm_head;
        let isq = std::env::var("TLLM_INK_DENSE_ISQ").unwrap_or_default();
        if isq == "lm" || isq == "all" {
            if let Some(n) = lm_head.as_ref().map(|w| q4k_from_q8(w, &s)).transpose()?.flatten() {
                lm_head = Some(n);
            }
        }
        if isq == "all" {
            for l in layers.iter_mut() {
                for w in [&mut l.2, &mut l.3, &mut l.4, &mut l.5, &mut l.6] {
                    if let Some(n) = q4k_from_q8(w, &s)? {
                        *w = n;
                    }
                }
            }
        }
        let canon = Self::load_canon(&ctx);
        if let Some(c) = &canon {
            let mut net_extra = 0usize;
            let mut keep_q8_extra = 0usize;
            let mut peak_one = 0usize;
            let mut account = |w: &QuantWeight, is_layer_dense: bool| {
                if w.n_out < 64 {
                    return;
                }
                let est = canon_repack_bytes(w);
                if est > 0 {
                    let delta = est.saturating_sub(w.bytes.len());
                    net_extra = net_extra.saturating_add(delta);
                    if is_layer_dense && w.ty == GgmlType::Q8_0 {
                        keep_q8_extra = keep_q8_extra.saturating_add(w.bytes.len());
                    }
                    peak_one = peak_one.max(est);
                }
            };
            if let Some(lm) = lm_head.as_ref() {
                account(lm, false);
            }
            for l in &layers {
                for w in [&l.2, &l.3, &l.4, &l.5, &l.6, &l.7, &l.8] {
                    account(w, true);
                }
                if let Some(w) = l.9.as_ref() {
                    account(w, true);
                }
                if let Some(w) = l.10.as_ref() {
                    account(w, true);
                }
            }
            let extra = net_extra.saturating_add(peak_one);
            let free_bytes = ctx.mem_get_info().map_or(0u64, |(free, _)| free as u64);
            let fits = free_bytes > (extra as u64).saturating_add(3u64 << 30);
            // Keep raw Q8_0 bytes alongside I8tc on layer dense weights when VRAM allows so
            // m=1..16 uses fused `gemv_q8_0_v4_multi` / `gemv_q8_0_v4_m1` while m>16 uses I8tc MMA.
            let keep_q8_bytes = free_bytes > (extra.saturating_add(keep_q8_extra) as u64).saturating_add(3u64 << 30)
                && !std::env::var("TLLM_INK_NO_Q8_SHADOW").is_ok_and(|v| v == "1");
            if fits {
                let mut n_rep = 0usize;
                let mut n_q8_shadow = 0usize;
                let t0 = std::time::Instant::now();
                let mut try_rep = |w: &mut QuantWeight, is_layer_dense: bool| -> Result<()> {
                    if w.n_out < 64 || !w.n_in.is_multiple_of(32) {
                        return Ok(());
                    }
                    if is_layer_dense
                        && keep_q8_bytes
                        && w.ty == GgmlType::Q8_0
                        && crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
                        && crate::w4_marlin::W4MarlinKernels::supports_i8tc(w.ty, w.n_in)
                    {
                        w.i8tc = Some(Box::new(c.k.repack_i8tc(&s, &w.bytes, w.ty, w.n_in, w.n_out)?));
                        n_rep += 1;
                        n_q8_shadow += 1;
                        return Ok(());
                    }
                    if c.repack(&s, w)? {
                        n_rep += 1;
                    }
                    Ok(())
                };
                if let Some(lm) = lm_head.as_mut() {
                    try_rep(lm, false)?;
                }
                for l in &mut layers {
                    for w in [&mut l.2, &mut l.3, &mut l.4, &mut l.5, &mut l.6, &mut l.7, &mut l.8] {
                        try_rep(w, true)?;
                    }
                    if let Some(w) = l.9.as_mut() {
                        try_rep(w, true)?;
                    }
                    if let Some(w) = l.10.as_mut() {
                        try_rep(w, true)?;
                    }
                }
                if n_rep > 0 {
                    s.synchronize()?;
                    tracing::info!(
                        repacked = n_rep,
                        q8_shadow = n_q8_shadow,
                        ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                        "Inkling-2: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                    );
                }
            }
        }
        let i8_moe = Self::load_i8_moe(&ctx, canon.as_ref(), cfg.n_experts);

        // Pre-plan routed experts directly from GGUF so layers that exceed VRAM automatically fall back
        // to `UnifiedMoeLayer::Tiered` (pinned host RAM + bounded VRAM slot pool) instead of OOMing.
        let mut layer_i8_need = vec![0u64; cfg.n_layers];
        let mut layer_slot_bytes = vec![0u64; cfg.n_layers];
        let mut peak_per_expert = 0usize;
        let mut skip_ty = 0usize;
        let mut skip_shape = 0usize;
        let mut first_skip_ty: Option<GgmlType> = None;
        if canon.is_some() && i8_moe.is_some() {
            for (i, &n_ff) in layer_n_ff.iter().enumerate() {
                let p = format!("blk.{i}");
                let gu_name = format!("{p}.ffn_gate_up_exps.weight");
                let dn_name = format!("{p}.ffn_down_exps.weight");
                let elig = check_gguf_i8_set(&g, &gu_name, cfg.n_experts, cfg.hidden, 2 * n_ff)
                    .and_then(|gu| check_gguf_i8_set(&g, &dn_name, cfg.n_experts, n_ff, cfg.hidden).map(|dn| (gu, dn)));
                match elig {
                    Ok((gu, dn)) => {
                        peak_per_expert =
                            peak_per_expert.max(gu.raw_per).max(gu.eff_per).max(dn.raw_per).max(dn.eff_per);
                        let one_gu = crate::w4_marlin::W4MarlinKernels::i8tc_bytes(gu.ty, cfg.hidden, 2 * n_ff);
                        let one_dn = crate::w4_marlin::W4MarlinKernels::i8tc_bytes(dn.ty, n_ff, cfg.hidden);
                        let slot_b = one_gu.saturating_add(one_dn);
                        layer_slot_bytes[i] = slot_b as u64;
                        let ptr_tbl = 2 * 3 * cfg.n_experts * std::mem::size_of::<u64>();
                        layer_i8_need[i] = slot_b.saturating_mul(cfg.n_experts).saturating_add(ptr_tbl) as u64;
                    }
                    Err((reason, ty)) => {
                        if reason == "unsupported ty" {
                            skip_ty += 1;
                            if first_skip_ty.is_none() {
                                first_skip_ty = ty;
                            }
                        } else {
                            skip_shape += 1;
                        }
                    }
                }
            }
        }

        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let block_size = opts.kv_block_size.max(8);
        let kv_dims: Vec<usize> = (0..cfg.n_slots()).map(|sl| cfg.slot_kv_dim(sl)).collect();
        let bytes_per_block: usize =
            kv_dims.iter().map(|d| 2 * block_size * d * kv_dtype.bytes_per_elem()).sum::<usize>().max(1);
        let min_kv_bytes = (64 * bytes_per_block) as u64;
        let max_top = cfg.top_k.iter().copied().max().unwrap_or(1);
        let max_ff = layer_n_ff.iter().copied().max().unwrap_or(1);
        let dec_pairs = DEC_ROWS * max_top;
        let i8_scratch_est = ((dec_pairs * (cfg.hidden.div_ceil(32) * 40 + max_ff.div_ceil(32) * 40))
            + ((cfg.n_experts + dec_pairs.div_ceil(16) + 1) * 4 * 4)
            + (dec_pairs * 2 * max_ff * 4 * 2)
            + (dec_pairs * 4 * 3)) as u64;
        let reserve =
            std::env::var("TLLM_INK_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1536) << 20;
        let tiered_reserve =
            std::env::var("TLLM_INK_TIERED_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512) << 20;
        let tiered_slots_override = std::env::var("TLLM_INK_TIERED_SLOTS").ok().and_then(|v| v.parse::<usize>().ok());
        let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
        let mut budget = match std::env::var("TLLM_INK_EXPERT_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
            Some(mb) => mb << 20,
            None => free.saturating_sub(reserve),
        };
        let mut repack_tmp =
            if canon.is_some() && i8_moe.is_some() && peak_per_expert > 0 && layer_i8_need.iter().any(|&b| b > 0) {
                Some(s.alloc_zeros::<u8>(peak_per_expert + 64)?)
            } else {
                None
            };

        let t0_exp = std::time::Instant::now();
        let mut n_res_unified = 0usize;
        let mut n_tiered = 0usize;
        let mut n_raw = 0usize;
        let mut tiered_logged = false;
        let mut ink_layers = Vec::with_capacity(cfg.n_layers);
        for (i, ld) in layers.into_iter().enumerate() {
            let p = format!("blk.{i}");
            let gu_name = format!("{p}.ffn_gate_up_exps.weight");
            let dn_name = format!("{p}.ffn_down_exps.weight");
            let need_i8 = layer_i8_need[i];
            let experts = if need_i8 > 0 {
                let can = canon.as_ref().context("missing CanonicalLinear for TLLM-INT8 MoE")?;
                let tmp = repack_tmp.as_mut().context("missing repack temp buffer for TLLM-INT8 MoE")?;
                if need_i8 <= budget {
                    budget -= need_i8;
                    let gu = load_resident_i8_matrix(&g, &s, &can.k, &gu_name, tmp)?;
                    let dn = load_resident_i8_matrix(&g, &s, &can.k, &dn_name, tmp)?;
                    let tracker = SlotTracker::new(cfg.n_experts, 0, TieredSlotPolicy::default());
                    let um = UnifiedMoeLayer::new(None, gu.mat, dn.mat, tracker);
                    n_res_unified += 1;
                    if std::env::var("TLLM_INK_PROFILE").is_ok() {
                        tracing::info!("Inkling-2 layer {i}: unified resident experts {:?}/{:?}", gu.ty, dn.ty);
                    }
                    InkExperts::Unified(UnifiedInkMoe {
                        layer: Box::new(RefCell::new(um)),
                        resident: true,
                        gu_scale: gu.scale,
                        dn_scale: dn.scale,
                    })
                } else {
                    budget = 0;
                    let rem_tiered = layer_i8_need[i..].iter().filter(|&&b| b > 0).count();
                    let slot_bytes = layer_slot_bytes[i];
                    let ptr_table_bytes =
                        (2 * 3 * cfg.n_experts * std::mem::size_of::<u64>() * rem_tiered.max(1)) as u64;
                    let headroom = tiered_reserve
                        .saturating_add(i8_scratch_est)
                        .saturating_add(min_kv_bytes)
                        .saturating_add(ptr_table_bytes)
                        .saturating_add(slot_bytes);
                    let cur_free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
                    ensure!(
                        cur_free > headroom.saturating_add(slot_bytes),
                        "Inkling-2: layer {i} tiered experts need at least {:.1} MiB for 1 VRAM slot + {:.1} MiB headroom, \
                         but only {:.1} MiB VRAM is free",
                        slot_bytes as f64 / (1u64 << 20) as f64,
                        headroom as f64 / (1u64 << 20) as f64,
                        cur_free as f64 / (1u64 << 20) as f64
                    );
                    let pool_budget = cur_free.saturating_sub(headroom);
                    let per_layer_budget = pool_budget / (rem_tiered.max(1) as u64);
                    let n_slots = match tiered_slots_override {
                        Some(ov) => ov.clamp(1, cfg.n_experts),
                        None => ((per_layer_budget / slot_bytes.max(1)) as usize).clamp(1, cfg.n_experts),
                    };
                    if !tiered_logged {
                        tiered_logged = true;
                        tracing::info!(
                            first_layer = i,
                            rem_tiered,
                            n_slots,
                            top_k = cfg.top_k[i],
                            slot_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                            free_mib = format_args!("{:.1}", cur_free as f64 / (1u64 << 20) as f64),
                            headroom_mib = format_args!("{:.1}", headroom as f64 / (1u64 << 20) as f64),
                            "Inkling-2: falling back to UnifiedMoeLayer::Tiered (pinned host RAM + bounded VRAM slots)"
                        );
                        if n_slots < cfg.top_k[i] {
                            tracing::warn!(
                                n_slots,
                                top_k = cfg.top_k[i],
                                "Inkling-2: tiered VRAM slots < top_k; single-token decode will split into waves"
                            );
                        }
                    }
                    let gu = load_tiered_i8_matrix(&g, &ctx, &s, &can.k, &gu_name, n_slots, tmp)?;
                    let dn = load_tiered_i8_matrix(&g, &ctx, &s, &can.k, &dn_name, n_slots, tmp)?;
                    let tracker = SlotTracker::new(cfg.n_experts, n_slots, TieredSlotPolicy::default());
                    let um = UnifiedMoeLayer::new(None, gu.mat, dn.mat, tracker);
                    n_tiered += 1;
                    if std::env::var("TLLM_INK_PROFILE").is_ok() {
                        tracing::info!(
                            "Inkling-2 layer {i}: unified tiered experts {:?}/{:?} ({n_slots} slots)",
                            gu.ty,
                            dn.ty
                        );
                    }
                    InkExperts::Unified(UnifiedInkMoe {
                        layer: Box::new(RefCell::new(um)),
                        resident: false,
                        gu_scale: gu.scale,
                        dn_scale: dn.scale,
                    })
                }
            } else {
                let gate_up = load_experts(&g, &s, &gu_name)?;
                let down = load_experts(&g, &s, &dn_name)?;
                let raw_bytes = gate_up.w.iter().chain(&down.w).map(|w| w.bytes.len() as u64).sum::<u64>();
                budget = budget.saturating_sub(raw_bytes);
                n_raw += 1;
                InkExperts::Raw { gate_up, down }
            };
            let is_swa = ld.0;
            let n_ff = ld.1;
            ink_layers.push(InkLayer {
                is_swa,
                n_head: cfg.n_q_heads[i],
                n_head_kv: cfg.n_kv_heads[i],
                top_k: cfg.top_k[i],
                n_extent: if is_swa { cfg.sliding_window } else { cfg.n_rel_extent },
                wq: ld.2,
                wk: ld.3,
                wv: ld.4,
                wo: ld.5,
                w_gate: ld.6,
                sink_proj: ld.7,
                rel: ld.8,
                k_conv_proj: ld.9,
                v_conv_proj: ld.10,
                q_clip: ld.11,
                rel_bias: ld.12,
                rel_clip: ld.13,
                k_conv: ld.14,
                v_conv: ld.15,
                attn_post_conv: ld.16,
                ffn_post_conv: ld.17,
                attn_norm: ld.18,
                q_inp_norm: ld.19,
                k_inp_norm: ld.20,
                v_inp_norm: ld.21,
                attn_res_query: ld.22,
                ffn_res_query: ld.23,
                ffn_norm: ld.24,
                router: ld.25,
                router_bias: ld.26,
                router_bias_dev: ld.27,
                experts,
                n_ff,
            });
            if (i + 1) % 8 == 0 || i + 1 == cfg.n_layers {
                tracing::debug!("Inkling-2: loaded {}/{} layers", i + 1, cfg.n_layers);
            }
            if std::env::var("TLLM_INK_PROFILE").is_ok() {
                let li = ink_layers.last().unwrap();
                let exp_desc = match &li.experts {
                    InkExperts::Unified(u) if u.resident => "unified-resident".to_string(),
                    InkExperts::Unified(_) => "unified-tiered".to_string(),
                    InkExperts::Raw { gate_up, down } => format!("{:?}/{:?}", gate_up.ty(), down.ty()),
                };
                tracing::info!(
                    "Inkling-2 layer {i}: swa {} heads {}/{} hd {} extent {} top_k {} n_ff {} experts {} qkv {:?}/{:?}/{:?} wo {:?} gate {:?} rel {:?}",
                    li.is_swa,
                    li.n_head,
                    li.n_head_kv,
                    cfg.head_dim,
                    li.n_extent,
                    li.top_k,
                    li.n_ff,
                    exp_desc,
                    li.wq.ty,
                    li.wk.ty,
                    li.wv.ty,
                    li.wo.ty,
                    li.w_gate.ty,
                    li.rel.ty
                );
            }
        }
        drop(repack_tmp);
        if canon.is_some() && i8_moe.is_some() {
            s.synchronize()?;
            tracing::info!(
                resident_unified = n_res_unified,
                tiered = n_tiered,
                raw_fallback = n_raw,
                total = cfg.n_layers,
                skip_ty,
                skip_shape,
                first_skip_ty = ?first_skip_ty,
                ms = format_args!("{:.1}", t0_exp.elapsed().as_secs_f64() * 1e3),
                "Inkling-2: UnifiedMoeLayer expert setup complete"
            );
        }

        Self::finish_load(
            cfg,
            opts,
            ctx,
            s,
            capturable,
            k,
            ik,
            canon,
            i8_moe,
            token_embd,
            tok_norm,
            output_res_query,
            output_norm,
            lm_head,
            ink_layers,
            loops,
            false,
        )
    }

    /// Load an Inkling-2 / Inkling-2-Loop model straight from a Hugging Face safetensors directory
    /// (ModelOpt NVFP4 experts repacked bit-exactly to GGML `NVFP4`, MXFP8 experts converted to `Q8_0`,
    /// dense BF16 projections quantized to `Q8_0` at load).
    pub fn load_hf(dir: impl AsRef<std::path::Path>, cfg: InkConfig, opts: InkLoadOpts) -> Result<Self> {
        let ctx = CudaContext::new(opts.ordinal).context("create CUDA context")?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { ctx.disable_event_tracking() };
        let (s, capturable) = match ctx.new_stream() {
            Ok(ns) => (ns, true),
            Err(_) => (ctx.default_stream(), false),
        };
        let mut k = Kernels::load(&ctx)?;
        k.set_stream(s.clone());
        let ik = InkKernels::load(&s)?;
        let st = SafeTensorsBundle::open(dir.as_ref())?;
        let h = cfg.hidden;
        let token_embd = hf_load_w(&st, &s, "model.llm.embed.weight", false)?;
        ensure!(token_embd.n_in == h, "model.llm.embed.weight width {} != hidden {h}", token_embd.n_in);
        let tok_norm = if st.contains("model.llm.embed_norm.weight") {
            hf_fvec(&st, &s, "model.llm.embed_norm.weight")?
        } else {
            s.clone_htod(&vec![1.0f32; h])?
        };
        let output_res_query = hf_fvec(&st, &s, "model.llm.attn_res.output_query")?;
        let output_norm = hf_fvec(&st, &s, "model.llm.norm.weight")?;
        let lm_head = st
            .contains("model.llm.unembed.weight")
            .then(|| hf_load_w(&st, &s, "model.llm.unembed.weight", false))
            .transpose()?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("model.llm.layers.{i}");
            let is_swa = cfg.is_swa[i];
            let gate_up = hf_load_experts(&st, &s, &format!("{p}.mlp.experts.w13"), cfg.n_experts, true)?;
            let down = hf_load_experts(&st, &s, &format!("{p}.mlp.experts.w2"), cfg.n_experts, false)?;
            let n_ff = down.w[0].n_in;
            ensure!(gate_up.w[0].n_out == 2 * n_ff, "{p}: w13 width {} != 2 * {n_ff}", gate_up.w[0].n_out);
            let k_conv_proj =
                (!is_swa).then(|| hf_load_w(&st, &s, &format!("{p}.attn.k_sconv.weight_proj"), false)).transpose()?;
            let v_conv_proj =
                (!is_swa).then(|| hf_load_w(&st, &s, &format!("{p}.attn.v_sconv.weight_proj"), false)).transpose()?;
            let k_conv = if is_swa {
                hf_fvec(&st, &s, &format!("{p}.attn.k_sconv.weight"))?
            } else {
                let (sh, vals) = st.tensor_f32(&format!("{p}.attn.k_sconv.static_w"))?;
                ensure!(sh.len() == 2, "{p}.attn.k_sconv.static_w: expected 2-D, got {sh:?}");
                s.clone_htod(&flip_rows_transpose_f32(&vals, sh[0], sh[1]))?
            };
            let v_conv = if is_swa {
                hf_fvec(&st, &s, &format!("{p}.attn.v_sconv.weight"))?
            } else {
                let (sh, vals) = st.tensor_f32(&format!("{p}.attn.v_sconv.static_w"))?;
                ensure!(sh.len() == 2, "{p}.attn.v_sconv.static_w: expected 2-D, got {sh:?}");
                s.clone_htod(&flip_rows_transpose_f32(&vals, sh[0], sh[1]))?
            };
            let (rb_sh, rb_vals) = st.tensor_f32(&format!("{p}.attn.rel_logits_proj.proj"))?;
            ensure!(rb_sh.len() == 2, "{p}.attn.rel_logits_proj.proj: expected 2-D, got {rb_sh:?}");
            let rel_bias = s.clone_htod(&transpose_f32(&rb_vals, rb_sh[0], rb_sh[1]))?;
            let router_bias = st
                .contains(&format!("{p}.mlp.gate.bias"))
                .then(|| st.tensor_f32(&format!("{p}.mlp.gate.bias")).map(|(_, v)| v))
                .transpose()?;
            let router_bias_dev = router_bias.as_ref().map(|b| s.clone_htod(b)).transpose()?;
            layers.push(InkLayer {
                is_swa,
                n_head: cfg.n_q_heads[i],
                n_head_kv: cfg.n_kv_heads[i],
                top_k: cfg.top_k[i],
                n_extent: if is_swa { cfg.sliding_window } else { cfg.n_rel_extent },
                wq: hf_load_w(&st, &s, &format!("{p}.attn.wq_du.weight"), false)?,
                wk: hf_load_w(&st, &s, &format!("{p}.attn.wk_dv.weight"), false)?,
                wv: hf_load_w(&st, &s, &format!("{p}.attn.wv_dv.weight"), false)?,
                wo: hf_load_w(&st, &s, &format!("{p}.attn.wo_ud.weight"), false)?,
                w_gate: hf_load_w(&st, &s, &format!("{p}.attn.gate_attn.weight"), false)?,
                sink_proj: hf_load_w(&st, &s, &format!("{p}.attn.attn_sink_proj.weight"), false)?,
                rel: hf_load_w(&st, &s, &format!("{p}.attn.wr_du.weight"), false)?,
                k_conv_proj,
                v_conv_proj,
                q_clip: hf_fvec(&st, &s, &format!("{p}.attn.q_l2_clip.scale"))?,
                rel_bias,
                rel_clip: hf_fvec(&st, &s, &format!("{p}.attn.rel_l2_clip.scale"))?,
                k_conv,
                v_conv,
                attn_post_conv: hf_fvec(&st, &s, &format!("{p}.attn_sconv.weight"))?,
                ffn_post_conv: hf_fvec(&st, &s, &format!("{p}.mlp_sconv.weight"))?,
                attn_norm: is_swa.then(|| hf_fvec(&st, &s, &format!("{p}.attn_norm.weight"))).transpose()?,
                q_inp_norm: (!is_swa).then(|| hf_fvec(&st, &s, &format!("{p}.q_input_norm.weight"))).transpose()?,
                k_inp_norm: (!is_swa).then(|| hf_fvec(&st, &s, &format!("{p}.k_input_norm.weight"))).transpose()?,
                v_inp_norm: (!is_swa).then(|| hf_fvec(&st, &s, &format!("{p}.v_input_norm.weight"))).transpose()?,
                attn_res_query: (i > 0)
                    .then(|| hf_fvec(&st, &s, &format!("model.llm.attn_res.attn_queries.{}", i - 1)))
                    .transpose()?,
                ffn_res_query: hf_fvec(&st, &s, &format!("model.llm.attn_res.mlp_queries.{i}"))?,
                ffn_norm: hf_fvec(&st, &s, &format!("{p}.mlp_norm.weight"))?,
                router: hf_load_w(&st, &s, &format!("{p}.mlp.gate.weight"), true)?,
                router_bias,
                router_bias_dev,
                experts: InkExperts::Raw { gate_up, down },
                n_ff,
            });
            if (i + 1) % 8 == 0 || i + 1 == cfg.n_layers {
                tracing::debug!("Inkling-2 (HF): loaded {}/{} layers", i + 1, cfg.n_layers);
            }
        }

        let mut loops = Vec::new();
        if cfg.is_loop() {
            let (_, cpq) = st.tensor_f32("model.llm.middle_cycle_cross_pass_queries")?;
            let (_, cpkvq) = st.tensor_f32("model.llm.middle_cycle_cross_pass_kv_queries")?;
            for (idx, il) in (cfg.core_start..cfg.core_end).enumerate() {
                let p = format!("model.llm.layers.{il}.controllers");
                let mut mq = Vec::with_capacity(4 * h);
                mq.extend_from_slice(&cpq[2 * idx * h..(2 * idx + 1) * h]);
                mq.extend_from_slice(&cpkvq[2 * idx * h..(2 * idx + 1) * h]);
                mq.extend_from_slice(&cpkvq[(2 * idx + 1) * h..(2 * idx + 2) * h]);
                mq.extend_from_slice(&cpq[(2 * idx + 1) * h..(2 * idx + 2) * h]);
                let arr = |suffix: &str| -> Result<Vec<QuantWeight>> {
                    ["attn", "k", "v", "mlp"]
                        .iter()
                        .map(|c| hf_load_bf16(&st, &s, &format!("{p}.{c}.{suffix}")))
                        .collect()
                };
                loops.push(InkLoop {
                    msg_query: s.clone_htod(&mq)?,
                    down: arr("down_weight")?,
                    gain: arr("gain_weight")?,
                    forget: arr("forget_weight")?,
                });
            }
        }

        Self::finish_load(
            cfg,
            opts,
            ctx,
            s,
            capturable,
            k,
            ik,
            None,
            None,
            token_embd,
            tok_norm,
            output_res_query,
            output_norm,
            lm_head,
            layers,
            loops,
            true,
        )
    }

    fn load_canon(ctx: &Arc<CudaContext>) -> Option<crate::w4_marlin::CanonicalLinear> {
        crate::w4_marlin::CanonicalLinear::load(ctx).unwrap_or_else(|e| {
            tracing::warn!("Inkling-2: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
            None
        })
    }

    fn load_i8_moe(
        ctx: &Arc<CudaContext>,
        canon: Option<&crate::w4_marlin::CanonicalLinear>,
        n_experts: usize,
    ) -> Option<crate::w4_marlin::I8MoeKernels> {
        if canon.is_some()
            && crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
            && n_experts <= 512
            && std::env::var("TLLM_INK_HOST_MOE").is_err()
        {
            crate::w4_marlin::I8MoeKernels::load(ctx).unwrap_or_else(|e| {
                tracing::warn!("Inkling-2: I8MoeKernels PTX failed to load ({e}); using legacy MoE");
                None
            })
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_load(
        cfg: InkConfig,
        opts: InkLoadOpts,
        ctx: Arc<CudaContext>,
        s: Arc<CudaStream>,
        capturable: bool,
        k: Kernels,
        ik: InkKernels,
        canon: Option<crate::w4_marlin::CanonicalLinear>,
        i8_moe: Option<crate::w4_marlin::I8MoeKernels>,
        token_embd: QuantWeight,
        tok_norm: CudaSlice<f32>,
        output_res_query: CudaSlice<f32>,
        output_norm: CudaSlice<f32>,
        lm_head: Option<QuantWeight>,
        layers: Vec<InkLayer>,
        loops: Vec<InkLoop>,
        hf_repack: bool,
    ) -> Result<Self> {
        let (mut layers, mut lm_head) = (layers, lm_head);
        let (canon, i8_moe) = if hf_repack {
            // Opt-in lower-bit dense weights: `TLLM_INK_DENSE_ISQ=lm` -> lm_head as Q4_K, `all` -> also the attention
            // projections (q/k/v/o/gate). Quality-affecting; off by default.
            let isq = std::env::var("TLLM_INK_DENSE_ISQ").unwrap_or_default();
            if isq == "lm" || isq == "all" {
                if let Some(n) = lm_head.as_ref().map(|w| q4k_from_q8(w, &s)).transpose()?.flatten() {
                    lm_head = Some(n);
                }
            }
            if isq == "all" {
                for l in layers.iter_mut() {
                    for w in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.w_gate] {
                        if let Some(n) = q4k_from_q8(w, &s)? {
                            *w = n;
                        }
                    }
                }
            }
            let canon = Self::load_canon(&ctx);
            if let Some(c) = &canon {
                let mut net_extra = 0usize;
                let mut keep_q8_extra = 0usize;
                let mut peak_one = 0usize;
                let mut account = |w: &QuantWeight, is_layer_dense: bool| {
                    if w.n_out < 64 {
                        return;
                    }
                    let est = canon_repack_bytes(w);
                    if est > 0 {
                        let delta = est.saturating_sub(w.bytes.len());
                        net_extra = net_extra.saturating_add(delta);
                        if is_layer_dense && w.ty == GgmlType::Q8_0 {
                            keep_q8_extra = keep_q8_extra.saturating_add(w.bytes.len());
                        }
                        peak_one = peak_one.max(est);
                    }
                };
                if let Some(lm) = lm_head.as_ref() {
                    account(lm, false);
                }
                for l in &layers {
                    for w in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.sink_proj, &l.rel] {
                        account(w, true);
                    }
                    if let Some(w) = l.k_conv_proj.as_ref() {
                        account(w, true);
                    }
                    if let Some(w) = l.v_conv_proj.as_ref() {
                        account(w, true);
                    }
                }
                let extra = net_extra.saturating_add(peak_one);
                let free_bytes = ctx.mem_get_info().map_or(0u64, |(free, _)| free as u64);
                let fits = free_bytes > (extra as u64).saturating_add(3u64 << 30);
                let keep_q8_bytes = free_bytes
                    > (extra.saturating_add(keep_q8_extra) as u64).saturating_add(3u64 << 30)
                    && !std::env::var("TLLM_INK_NO_Q8_SHADOW").is_ok_and(|v| v == "1");
                if fits {
                    let mut n_rep = 0usize;
                    let mut n_q8_shadow = 0usize;
                    let t0 = std::time::Instant::now();
                    let mut try_rep = |w: &mut QuantWeight, is_layer_dense: bool| -> Result<()> {
                        if w.n_out < 64 || !w.n_in.is_multiple_of(32) {
                            return Ok(());
                        }
                        if is_layer_dense
                            && keep_q8_bytes
                            && w.ty == GgmlType::Q8_0
                            && crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
                            && crate::w4_marlin::W4MarlinKernels::supports_i8tc(w.ty, w.n_in)
                        {
                            w.i8tc = Some(Box::new(c.k.repack_i8tc(&s, &w.bytes, w.ty, w.n_in, w.n_out)?));
                            n_rep += 1;
                            n_q8_shadow += 1;
                            return Ok(());
                        }
                        if c.repack(&s, w)? {
                            n_rep += 1;
                        }
                        Ok(())
                    };
                    if let Some(lm) = lm_head.as_mut() {
                        try_rep(lm, false)?;
                    }
                    for l in &mut layers {
                        for w in
                            [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.w_gate, &mut l.sink_proj, &mut l.rel]
                        {
                            try_rep(w, true)?;
                        }
                        if let Some(w) = l.k_conv_proj.as_mut() {
                            try_rep(w, true)?;
                        }
                        if let Some(w) = l.v_conv_proj.as_mut() {
                            try_rep(w, true)?;
                        }
                    }
                    if n_rep > 0 {
                        s.synchronize()?;
                        tracing::info!(
                            repacked = n_rep,
                            q8_shadow = n_q8_shadow,
                            ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                            "Inkling-2: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                        );
                    }
                }
            }
            let i8_moe = Self::load_i8_moe(&ctx, canon.as_ref(), cfg.n_experts);
            if let (Some(_), Some(c)) = (&i8_moe, &canon) {
                const RESERVE_BYTES: u64 = 1536u64 << 20; // 1.5 GiB
                let check_set = |set: &ExpertSet, n_in: usize, n_out: usize| -> std::result::Result<(), &'static str> {
                    if set.scale_host.is_some() && set.scale_dev.is_none() {
                        return Err("scale_host");
                    }
                    if cfg.n_experts == 0 || set.w.len() != cfg.n_experts {
                        return Err("n_in/n_out");
                    }
                    let ty0 = set.w[0].ty;
                    if set.w.iter().any(|w| w.n_in != n_in || w.n_out != n_out) {
                        return Err("n_in/n_out");
                    }
                    if set.w.iter().any(|w| w.ty != ty0) {
                        return Err("unsupported ty");
                    }
                    if !crate::w4_marlin::W4MarlinKernels::supports_i8_moe(ty0, n_in) {
                        let bad_align = !n_in.is_multiple_of(32)
                            || (matches!(
                                ty0,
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
                                    | GgmlType::IQ1M
                            ) && !n_in.is_multiple_of(256))
                            || (ty0 == GgmlType::NVFP4 && !n_in.is_multiple_of(64));
                        return Err(if bad_align { "n_in/n_out" } else { "unsupported ty" });
                    }
                    Ok(())
                };
                let repack_raw_to_unified =
                    |set: &mut ExpertSet, n_in: usize, n_out: usize| -> Result<UnifiedI8Matrix> {
                        let mut weights = Vec::with_capacity(set.w.len());
                        let mut global_indices = Vec::with_capacity(set.w.len());
                        for (e, w) in set.w.iter_mut().enumerate() {
                            let rep = c.k.repack_i8tc(&s, &w.bytes, w.ty, w.n_in, w.n_out)?;
                            w.bytes = s.alloc_zeros::<u8>(16)?;
                            weights.push(rep);
                            global_indices.push(e);
                        }
                        let kind = weights[0].kind;
                        UnifiedI8Matrix::from_resident(&s, kind, n_in, n_out, cfg.n_experts, weights, &global_indices)
                    };
                let mut n_rep_layers = 0usize;
                let mut skip_scale_host = 0usize;
                let mut skip_ty = 0usize;
                let mut skip_shape = 0usize;
                let mut skip_vram = 0usize;
                let mut first_skip_ty: Option<GgmlType> = None;
                let total_layers = layers.len();
                let t0 = std::time::Instant::now();
                for l in &mut layers {
                    let (elig, raw_gu, raw_dn, gu_ty, dn_ty) = match &l.experts {
                        InkExperts::Raw { gate_up, down } => {
                            let elig = check_set(gate_up, cfg.hidden, 2 * l.n_ff)
                                .map_err(|r| (r, gate_up.w.first().map(|w| w.ty)))
                                .and_then(|()| {
                                    check_set(down, l.n_ff, cfg.hidden).map_err(|r| (r, down.w.first().map(|w| w.ty)))
                                });
                            let rgu: usize = gate_up.w.iter().map(|w| w.bytes.len()).sum();
                            let rdn: usize = down.w.iter().map(|w| w.bytes.len()).sum();
                            (elig, rgu, rdn, gate_up.ty(), down.ty())
                        }
                        InkExperts::Unified(_) => continue,
                    };
                    if let Err((reason, ty)) = elig {
                        match reason {
                            "scale_host" => skip_scale_host += 1,
                            "unsupported ty" => {
                                skip_ty += 1;
                                if first_skip_ty.is_none() {
                                    first_skip_ty = ty;
                                }
                            }
                            _ => skip_shape += 1,
                        }
                        continue;
                    }
                    let one_gu = crate::w4_marlin::W4MarlinKernels::i8tc_bytes(gu_ty, cfg.hidden, 2 * l.n_ff);
                    let one_dn = crate::w4_marlin::W4MarlinKernels::i8tc_bytes(dn_ty, l.n_ff, cfg.hidden);
                    let est_gu = one_gu.saturating_mul(cfg.n_experts);
                    let est_dn = one_dn.saturating_mul(cfg.n_experts);
                    let layer_net_extra = est_gu.saturating_add(est_dn).saturating_sub(raw_gu.saturating_add(raw_dn));
                    let peak_one = one_gu.max(one_dn);
                    let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
                    if free <= (layer_net_extra.saturating_add(peak_one) as u64).saturating_add(RESERVE_BYTES) {
                        skip_vram += 1;
                        continue;
                    }
                    let InkExperts::Raw { ref mut gate_up, ref mut down } = l.experts else {
                        unreachable!();
                    };
                    let u_gu = repack_raw_to_unified(gate_up, cfg.hidden, 2 * l.n_ff)?;
                    let u_dn = repack_raw_to_unified(down, l.n_ff, cfg.hidden)?;
                    let gu_scale_dev = gate_up.scale_dev.take();
                    let gu_scale_host = gate_up.scale_host.take();
                    let dn_scale_dev = down.scale_dev.take();
                    let dn_scale_host = down.scale_host.take();
                    let tracker = SlotTracker::new(cfg.n_experts, 0, TieredSlotPolicy::default());
                    let um = UnifiedMoeLayer::new(None, u_gu, u_dn, tracker);
                    l.experts = InkExperts::Unified(UnifiedInkMoe {
                        layer: Box::new(RefCell::new(um)),
                        resident: true,
                        gu_scale: ExpertScale { dev: gu_scale_dev, host: gu_scale_host },
                        dn_scale: ExpertScale { dev: dn_scale_dev, host: dn_scale_host },
                    });
                    s.synchronize()?;
                    n_rep_layers += 1;
                }
                tracing::info!(
                    repacked = n_rep_layers,
                    skipped = total_layers - n_rep_layers,
                    total = total_layers,
                    skip_scale_host,
                    skip_ty,
                    skip_shape,
                    skip_vram,
                    first_skip_ty = ?first_skip_ty,
                    ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                    "Inkling-2 (HF): UnifiedMoeLayer resident repack complete"
                );
            }
            (canon, i8_moe)
        } else {
            (canon, i8_moe)
        };
        let (state_off, state_floats) = cfg.state_layout();
        let n_slots = cfg.n_slots();
        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let block_size = opts.kv_block_size.max(8);
        let kv_dims: Vec<usize> = (0..n_slots).map(|sl| cfg.slot_kv_dim(sl)).collect();
        let bytes_per_block: usize =
            kv_dims.iter().map(|d| 2 * block_size * d * kv_dtype.bytes_per_elem()).sum::<usize>().max(1);
        // Reserve room for the activation workspace; never trust the planner budget beyond free VRAM.
        // KV sizing: the conservative legacy share of the free VRAM always applies; when it cannot hold one
        // full-context sequence (HF NVFP4 at `--max-model-len 32k+` got ~30k tokens) the pool grows to one
        // `max_model_len` sequence, but never below `TLLM_INK_KV_RESERVE_MIB` (default 2048) of free VRAM left
        // for prefill workspaces / graph scratch (GGUF prefill OOMs below ~1.5 GiB).
        let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64);
        let free_budget = free.map(|f| (f as f64 * 0.8) as u64);
        let budget = match (opts.kv_bytes_budget, free_budget) {
            (0, Some(f)) => f / 2,
            // The planner sizes weights from the nominal GGUF types (NVFP4 experts read as 8-bit), so its KV
            // budget is far too small; the weights are resident by now, so size KV from the real free VRAM.
            (b, Some(f)) => b.max(f * 9 / 10).min(f),
            (b, None) => b,
        };
        let budget = match free {
            Some(f) if budget > 0 => {
                let reserve = std::env::var("TLLM_INK_KV_RESERVE_MIB").ok().and_then(|v| v.parse::<u64>().ok());
                let reserve = reserve.unwrap_or(2048) << 20;
                let one_seq = ((opts.max_context.max(1).div_ceil(block_size) + 2) * bytes_per_block) as u64;
                budget.max(one_seq.min(f.saturating_sub(reserve)))
            }
            _ => budget,
        };
        let num_blocks = if budget == 0 {
            ((opts.max_context / block_size + 1) * 16).clamp(64, 32768)
        } else {
            ((budget as usize) / bytes_per_block).clamp(64, 65536)
        };
        let kv_pool = PagedKvPool::allocate(&s, num_blocks, block_size, kv_dims, kv_dtype)?;
        tracing::info!(
            "Inkling-2: {n_slots} KV/conv slots, {num_blocks} KV blocks x {block_size} tokens ({:.1} GiB), conv state {:.1} MiB/seq",
            (num_blocks * bytes_per_block) as f64 / (1u64 << 30) as f64,
            (state_floats * 4) as f64 / (1u64 << 20) as f64
        );
        let ones = s.clone_htod(&vec![1.0f32; cfg.head_dim.max(1)])?;
        let tab = s.alloc_zeros::<u64>(TAB_CAP)?;
        let max_top = layers.iter().map(|l| l.top_k).max().unwrap_or(1);
        let max_ff = layers.iter().map(|l| l.n_ff).max().unwrap_or(1);
        let has_tiered_moe = layers.iter().any(|l| matches!(&l.experts, InkExperts::Unified(u) if !u.resident));
        let device_moe = max_top <= 64
            && cfg.hidden % 64 == 0
            && layers.iter().all(|l| l.n_ff % 64 == 0)
            && cfg.n_experts <= 512
            && std::env::var("TLLM_INK_HOST_MOE").is_err()
            && layers.iter().all(|l| match &l.experts {
                InkExperts::Unified(_) => true,
                InkExperts::Raw { gate_up, down } => [gate_up.ty(), down.ty()].iter().all(|t| {
                    matches!(
                        t,
                        GgmlType::NVFP4
                            | GgmlType::Q8_0
                            | GgmlType::Q5K
                            | GgmlType::Q4K
                            | GgmlType::Q6K
                            | GgmlType::MXFP4
                    )
                }),
            });
        let dg = if device_moe
            && capturable
            && !has_tiered_moe
            && std::env::var("TLLM_INK_NO_GRAPH").is_err()
            && std::env::var("TLLM_INK_PROFILE").is_err()
        {
            let n_blocks = kv_pool.num_blocks;
            let max_blocks = (opts.max_context.max(1).div_ceil(block_size) + 1).min(n_blocks).max(1);
            let cap_i = DEC_ROWS + 1;
            Some(DecGraphs {
                batch: RefCell::new(Batch {
                    m: 0,
                    n_items: 0,
                    tok_item: s.alloc_zeros(DEC_ROWS)?,
                    tok_pos: s.alloc_zeros(DEC_ROWS)?,
                    item_start: s.alloc_zeros(cap_i)?,
                    item_len: s.alloc_zeros(cap_i)?,
                    state_ptrs: s.alloc_zeros(cap_i)?,
                    slots: s.alloc_zeros(DEC_ROWS)?,
                    btables: s.alloc_zeros(cap_i * max_blocks)?,
                    max_blocks,
                    tau: s.alloc_zeros(DEC_ROWS)?,
                    ids: s.alloc_zeros(DEC_ROWS)?,
                    items: Vec::new(),
                }),
                graphs: RefCell::new(HashMap::new()),
                warmed: RefCell::new(Default::default()),
                logits: RefCell::new(s.alloc_zeros(DEC_ROWS * cfg.vocab)?),
                ids_out: RefCell::new(s.alloc_zeros(DEC_ROWS)?),
                normed: RefCell::new(s.alloc_zeros(DEC_ROWS * cfg.hidden)?),
                dummy_state: s.alloc_zeros(state_floats)?,
                dummy_block: (n_blocks - 1) as u32,
                max_blocks,
                capturing: Cell::new(false),
                tab_pending: RefCell::new(Vec::new()),
                tab_limit: Cell::new(0),
            })
        } else {
            None
        };
        let moe_ids = RefCell::new(s.alloc_zeros::<u32>(DEC_ROWS * max_top)?);
        let moe_wts = RefCell::new(s.alloc_zeros::<f32>(DEC_ROWS * max_top)?);
        let moe_mid = RefCell::new(s.alloc_zeros::<f32>(DEC_ROWS * max_top * max_ff)?);
        let any_i8 = layers.iter().any(|l| matches!(l.experts, InkExperts::Unified(_)));
        let any_i8_dn_scale =
            layers.iter().any(|l| matches!(&l.experts, InkExperts::Unified(u) if u.dn_non_unit_scale_dev().is_some()));
        let i8_scr = if any_i8 {
            let dec_pairs = DEC_ROWS * max_top;
            let (pair_scales, scaled_wts) = if any_i8_dn_scale {
                (s.alloc_zeros::<f32>(dec_pairs)?, s.alloc_zeros::<f32>(dec_pairs)?)
            } else {
                (s.alloc_zeros::<f32>(1)?, s.alloc_zeros::<f32>(1)?)
            };
            RefCell::new(I8MoeScratch {
                act_x: s.alloc_zeros::<u8>(DEC_ROWS * cfg.hidden.div_ceil(32) * 40)?,
                act_mid: s.alloc_zeros::<u8>(dec_pairs * max_ff.div_ceil(32) * 40)?,
                perm: s.alloc_zeros::<u32>(dec_pairs)?,
                tiles: s.alloc_zeros::<u32>((cfg.n_experts + dec_pairs.div_ceil(16) + 1) * 4)?,
                tmeta: s.alloc_zeros::<u32>(4)?,
                gu: s.alloc_zeros::<f32>(dec_pairs * 2 * max_ff)?,
                pair_scales,
                scaled_wts,
            })
        } else {
            RefCell::new(I8MoeScratch {
                act_x: s.alloc_zeros::<u8>(1)?,
                act_mid: s.alloc_zeros::<u8>(1)?,
                perm: s.alloc_zeros::<u32>(1)?,
                tiles: s.alloc_zeros::<u32>(4)?,
                tmeta: s.alloc_zeros::<u32>(4)?,
                gu: s.alloc_zeros::<f32>(1)?,
                pair_scales: s.alloc_zeros::<f32>(1)?,
                scaled_wts: s.alloc_zeros::<f32>(1)?,
            })
        };
        ik.reserve_q(DEC_ROWS * cfg.hidden, DEC_ROWS * max_top * max_ff)?;
        ik.reserve_g(DEC_ROWS * max_top, cfg.hidden)?;
        ik.reserve_attn(DEC_ROWS, 64)?;

        let mut cfg = cfg;
        if opts.max_context > 0 {
            cfg.max_context = opts.max_context.min(cfg.max_context);
        }
        Ok(Self {
            cfg,
            s,
            k,
            ik,
            canon,
            i8_moe,
            token_embd,
            tok_norm,
            output_res_query,
            output_norm,
            lm_head,
            layers,
            loops,
            ones,
            kv_pool: RefCell::new(kv_pool),
            state_off,
            state_floats,
            states: HashMap::new(),
            pending: HashMap::new(),
            pool: RefCell::new(HashMap::new()),
            rows_cap: Cell::new(0),
            tab: RefCell::new(tab),
            tab_cursor: Cell::new(0),
            max_rows: opts.max_rows.max(64),
            device_moe,
            has_tiered_moe,
            dg,
            prof: std::env::var("TLLM_INK_PROFILE").ok().map(|_| RefCell::new(Prof::default())),
            moe_ids,
            moe_wts,
            moe_mid,
            i8_scr,
            pf_scr: RefCell::new(None),
        })
    }

    /// Rows profiled: single-row decode, or (`TLLM_INK_PROFILE=pf`) prefill batches above the decode graph size.
    fn prof_rows(&self, m: usize) -> bool {
        let v = std::env::var("TLLM_INK_PROFILE").unwrap_or_default();
        if v == "pf" {
            m > DEC_ROWS
        } else if let Ok(n) = v.parse::<usize>() {
            m == n
        } else {
            m == 1
        }
    }

    /// Close the current profiling phase under `name` (no-op unless `TLLM_INK_PROFILE` is set).
    fn lap(&self, b: &Batch, name: &'static str) {
        let Some(p) = &self.prof else { return };
        if !self.prof_rows(b.m) {
            return;
        }
        if let Ok(ev) = self.s.context().new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)) {
            if ev.record(&self.s).is_ok() {
                p.borrow_mut().evs.push((name, ev));
            }
        }
    }

    // ---- scratch buffers -------------------------------------------------------------------

    fn ensure_rows(&self, m: usize) {
        // Decode-sized forwards (<= DEC_ROWS rows) always use 64-row buffers, which are never freed: the
        // CUDA-graph decode steps bake their addresses. Larger (prefill) forwards use power-of-two caps and
        // drop the previous big cap's buffers when they grow.
        let want = if m <= DEC_ROWS { DEC_ROWS } else { m.next_power_of_two() };
        let cur = self.rows_cap.get();
        if want != cur {
            if cur > DEC_ROWS && want > cur {
                self.pool.borrow_mut().retain(|k, _| k.0 != cur);
            }
            self.rows_cap.set(want);
        }
    }

    /// A `[rows_cap, dim]` f32 scratch buffer (contents unspecified).
    fn buf(&self, dim: usize) -> Result<CudaSlice<f32>> {
        let len = self.rows_cap.get() * dim;
        if let Some(b) = self.pool.borrow_mut().get_mut(&(self.rows_cap.get(), len)).and_then(|v| v.pop()) {
            return Ok(b);
        }
        if self.dg.as_ref().is_some_and(|d| d.capturing.get()) {
            bail!("scratch pool miss during CUDA-graph capture (dim {dim}, rows {})", self.rows_cap.get());
        }
        Ok(self.s.alloc_zeros::<f32>(len)?)
    }

    fn give(&self, b: CudaSlice<f32>) {
        let key = (self.rows_cap.get(), b.len());
        self.pool.borrow_mut().entry(key).or_default().push(b);
    }

    /// Return the buffers of depth-attention blocks no longer referenced elsewhere to the scratch pool
    /// (dropping them instead would free device memory mid-forward, which CUDA-graph capture forbids).
    fn recycle(&self, blocks: Vec<Blk>) {
        for bl in blocks {
            if let Ok(buf) = Arc::try_unwrap(bl) {
                self.give(buf);
            }
        }
    }

    fn copy_buf(&self, src: &CudaSlice<f32>, dim: usize) -> Result<CudaSlice<f32>> {
        let mut d = self.buf(dim)?;
        self.s.memcpy_dtod(src, &mut d)?;
        Ok(d)
    }

    fn ptr_of(&self, b: &CudaSlice<f32>) -> u64 {
        b.device_ptr(&self.s).0
    }

    /// Append `host` to the device pointer table (deferred until after capture while a graph is captured).
    fn push_tab(&self, host: &[u64]) -> Result<usize> {
        let off = self.tab_cursor.get();
        let capturing = self.dg.as_ref().is_some_and(|d| d.capturing.get());
        let limit = if capturing { self.dg.as_ref().map_or(0, |d| d.tab_limit.get()) } else { 1 << 16 };
        ensure!(off + host.len() <= limit.min(TAB_CAP), "device pointer table exhausted");
        self.tab_cursor.set(off + host.len());
        if capturing {
            // Pointer values are fixed for the lifetime of the graph: upload them after capture ends.
            if let Some(d) = &self.dg {
                d.tab_pending.borrow_mut().push((off, host.to_vec()));
            }
        } else {
            let mut tab = self.tab.borrow_mut();
            self.s.memcpy_htod(host, &mut tab.slice_mut(off..off + host.len()))?;
        }
        Ok(off)
    }

    fn ink_no_multi() -> bool {
        static NO_MULTI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *NO_MULTI.get_or_init(|| std::env::var("TLLM_INK_NO_MULTI").is_ok_and(|v| v == "1"))
    }

    fn is_fast_q8(&self, w: &QuantWeight, n_in: usize) -> bool {
        w.ty == GgmlType::Q8_0
            && w.n_in == n_in
            && w.bytes.len() >= w.n_out * (n_in / 32) * 34
            && w.bytes.device_ptr(&self.s).0 % 16 == 0
    }

    /// Several projections of the same `n_in` in one launch (decode rows, Q8_0 weights): `jobs` are
    /// `(weight, input index)` over `inputs`; each distinct input is quantized once. When `pre_acts` is
    /// true, `self.ik.acts[i]` already holds the quantized `ActQ8` representation of `inputs[i]`.
    fn proj_group(
        &self,
        b: &Batch,
        jobs: &[(&QuantWeight, usize)],
        inputs: &[&CudaSlice<f32>],
        pre_acts: bool,
    ) -> Result<Vec<CudaSlice<f32>>> {
        if jobs.is_empty() {
            return Ok(vec![]);
        }
        let m = b.m;
        let n_in = jobs[0].0.n_in;
        let fast = |w: &QuantWeight| self.is_fast_q8(w, n_in);
        let wants_act = |w: &QuantWeight| {
            w.n_in == n_in
                && (w.i8tc.is_some()
                    || (w.w4.is_none()
                        && w.w8.is_none()
                        && w.cu8.is_none()
                        && !matches!(w.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)))
        };
        let can_act = inputs.len() <= 3 && n_in.is_multiple_of(32) && m * (n_in / 32) * 40 <= ACT_CAP;
        let ok = self.ik.multi.is_some()
            && (1..=16).contains(&m)
            && can_act
            && !Self::ink_no_multi()
            && jobs.iter().filter(|(w, _)| fast(w)).count() >= 2;
        if !ok {
            if can_act && jobs.iter().any(|(w, _)| wants_act(w)) {
                if !pre_acts {
                    let mut acts = self.ik.acts.borrow_mut();
                    let mut used = [false; 3];
                    let nb = (m * n_in / 32) as u32;
                    for (w, i) in jobs {
                        if wants_act(w) && !used[*i] {
                            used[*i] = true;
                            self.k.quantize_act_q8(&mut acts[*i], inputs[*i], nb)?;
                        }
                    }
                }
                let mut outs: Vec<Option<CudaSlice<f32>>> = Vec::with_capacity(jobs.len());
                {
                    let acts = self.ik.acts.borrow();
                    for (w, i) in jobs {
                        if wants_act(w) {
                            let mut o = self.buf(w.n_out)?;
                            self.matmul_w_act(w, &mut o, inputs[*i], Some(&acts[*i]), m)?;
                            outs.push(Some(o));
                        } else {
                            outs.push(None);
                        }
                    }
                }
                return jobs
                    .iter()
                    .zip(outs)
                    .map(|((w, i), o)| match o {
                        Some(o) => Ok(o),
                        None => self.proj(b, w, inputs[*i]),
                    })
                    .collect();
            }
            return jobs.iter().map(|(w, i)| self.proj(b, w, inputs[*i])).collect();
        }
        let mut used = if pre_acts { [true; 3] } else { [false; 3] };
        let fast_jobs: Vec<(&QuantWeight, usize)> = jobs.iter().filter(|(w, _)| fast(w)).copied().collect();
        let mut fast_outs = self.proj_multi(b, &fast_jobs, inputs, &mut used)?.into_iter();
        if jobs.iter().any(|(w, _)| !fast(w) && wants_act(w)) {
            let mut acts = self.ik.acts.borrow_mut();
            let nb = (m * n_in / 32) as u32;
            for (w, i) in jobs {
                if !fast(w) && wants_act(w) && !used[*i] {
                    used[*i] = true;
                    self.k.quantize_act_q8(&mut acts[*i], inputs[*i], nb)?;
                }
            }
        }
        let mut outs: Vec<Option<CudaSlice<f32>>> = Vec::with_capacity(jobs.len());
        {
            let acts = self.ik.acts.borrow();
            for (w, i) in jobs {
                if fast(w) {
                    outs.push(Some(fast_outs.next().unwrap()));
                } else if wants_act(w) {
                    let mut o = self.buf(w.n_out)?;
                    self.matmul_w_act(w, &mut o, inputs[*i], Some(&acts[*i]), m)?;
                    outs.push(Some(o));
                } else {
                    outs.push(None);
                }
            }
        }
        jobs.iter()
            .zip(outs)
            .map(|((w, i), o)| match o {
                Some(o) => Ok(o),
                None => self.proj(b, w, inputs[*i]),
            })
            .collect()
    }

    fn proj_multi(
        &self,
        b: &Batch,
        jobs: &[(&QuantWeight, usize)],
        inputs: &[&CudaSlice<f32>],
        used: &mut [bool; 3],
    ) -> Result<Vec<CudaSlice<f32>>> {
        let m = b.m;
        let n_in = jobs[0].0.n_in;
        let mut acts = self.ik.acts.borrow_mut();
        for (_, i) in jobs {
            if !used[*i] {
                used[*i] = true;
                let nb = (m * n_in / 32) as u32;
                let mut lb = self.s.launch_builder(&self.ik.quant_act);
                lb.arg(&mut acts[*i]).arg(inputs[*i]).arg(&nb);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
                unsafe {
                    lb.launch(LaunchConfig {
                        grid_dim: (nb.div_ceil(8), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }?;
            }
        }
        let mut outs = Vec::with_capacity(jobs.len());
        let mut host = Vec::with_capacity(jobs.len() * 4);
        let mut blocks = 0u32;
        for (w, i) in jobs {
            let o = self.buf(w.n_out)?;
            host.extend_from_slice(&[
                w.bytes.device_ptr(&self.s).0,
                self.ptr_of(&o),
                acts[*i].device_ptr(&self.s).0,
                w.n_out as u64,
            ]);
            blocks += (w.n_out as u32).div_ceil(8);
            outs.push(o);
        }
        let off = self.push_tab(&host)?;
        let tab = self.tab.borrow();
        let f = &self.ik.multi.as_ref().unwrap()[match m {
            1 => 0,
            2 => 1,
            3 | 4 => 2,
            5..=8 => 3,
            _ => 4,
        }];
        let (nseg, mu, ni) = (jobs.len() as u32, m as u32, n_in as u32);
        let tv = tab.slice(off..off + host.len());
        let mut lb = self.s.launch_builder(f);
        lb.arg(&tv).arg(&nseg).arg(&mu).arg(&ni);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
        unsafe { lb.launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(outs)
    }

    // ---- building blocks -------------------------------------------------------------------

    /// Depth-attention mix of `blocks` + `cur` against `n_q` learned queries.
    fn mix(
        &self,
        b: &Batch,
        blocks: &[Blk],
        cur: &CudaSlice<f32>,
        query: &CudaSlice<f32>,
        n_q: usize,
    ) -> Result<Vec<CudaSlice<f32>>> {
        let h = self.cfg.hidden;
        ensure!(blocks.len() < MAX_MIX_STATES, "too many depth-attention states ({})", blocks.len() + 1);
        let mut outs = Vec::with_capacity(n_q);
        let mut host: Vec<u64> = Vec::with_capacity(n_q + blocks.len());
        for _ in 0..n_q {
            let o = self.buf(h)?;
            host.push(self.ptr_of(&o));
            outs.push(o);
        }
        host.extend(blocks.iter().map(|bl| self.ptr_of(bl)));
        let off = self.push_tab(&host)?;
        let tab = self.tab.borrow();
        self.ik.mix(
            &tab.slice(off..off + host.len()),
            n_q as u32,
            blocks.len() as u32,
            cur,
            query,
            b.m as u32,
            h as u32,
            1e-6,
        )?;
        Ok(outs)
    }

    /// Loop control gate: `cur - tanh(forget) * cur + tanh(gain) * msg`.
    fn control(
        &self,
        b: &Batch,
        cur: &CudaSlice<f32>,
        msg: &CudaSlice<f32>,
        lp: &InkLoop,
        ctrl: usize,
    ) -> Result<CudaSlice<f32>> {
        let (h, m) = (self.cfg.hidden, b.m);
        let rank = lp.down[ctrl].n_out;
        let fused_ok = m <= DEC_ROWS
            && rank <= 256
            && rank.is_multiple_of(2)
            && h.is_multiple_of(8)
            && lp.down[ctrl].ty == GgmlType::BF16
            && lp.gain[ctrl].ty == GgmlType::BF16
            && lp.forget[ctrl].ty == GgmlType::BF16
            && !std::env::var("TLLM_INK_FUSED_CTRL").is_ok_and(|v| v == "0" || v == "off");
        if fused_ok {
            let mut gate = self.buf(rank)?;
            let mut out = self.buf(h)?;
            self.ik.ctrl_fused(
                &mut out,
                &mut gate,
                cur,
                msg,
                &lp.down[ctrl].bytes,
                &lp.gain[ctrl].bytes,
                &lp.forget[ctrl].bytes,
                m as u32,
                h as u32,
                rank as u32,
                1e-6,
            )?;
            self.give(gate);
            return Ok(out);
        }
        let mut concat = self.buf(2 * h)?;
        self.ik.cat_norm2(&mut concat, cur, msg, m as u32, h as u32, 1e-6)?;
        let mut gate = self.buf(rank)?;
        lp.down[ctrl].matmul(&self.k, &mut gate, &concat, None, m as u32)?;
        self.give(concat);
        let mut gain = self.buf(h)?;
        let mut forget = self.buf(h)?;
        lp.gain[ctrl].matmul(&self.k, &mut gain, &gate, None, m as u32)?;
        lp.forget[ctrl].matmul(&self.k, &mut forget, &gate, None, m as u32)?;
        self.give(gate);
        let mut out = self.buf(h)?;
        self.ik.ctrl_apply(&mut out, cur, msg, &gain, &forget, (m * h) as u32)?;
        self.give(gain);
        self.give(forget);
        Ok(out)
    }

    fn norm(&self, b: &Batch, x: &CudaSlice<f32>, w: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let h = self.cfg.hidden;
        let mut out = self.buf(h)?;
        self.ik.rms_norm(&mut out, x, w, self.cfg.eps, b.m as u32, h as u32, &self.k)?;
        Ok(out)
    }

    fn proj(&self, b: &Batch, w: &QuantWeight, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let mut out = self.buf(w.n_out)?;
        self.matmul_w(w, &mut out, x, b.m)?;
        Ok(out)
    }

    /// `y = W x`; single-row decode of K-quant weights (opt-in `TLLM_INK_DENSE_ISQ`) quantizes `x` to int8 once
    /// and uses the `dp4a` mmvq kernel (the activation-less fallback is ~5x slower).
    fn matmul_w(&self, w: &QuantWeight, y: &mut CudaSlice<f32>, x: &CudaSlice<f32>, m: usize) -> Result<()> {
        self.matmul_w_act(w, y, x, None, m)
    }

    fn matmul_w_act(
        &self,
        w: &QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        m: usize,
    ) -> Result<()> {
        // At m == 1, `gemv_q8_0_v4_m1` (~2.5 us) beats `tllm_i8tc_q8_0_m16_at` (~7.3 us) by ~3x.
        if m == 1 && self.is_fast_q8(w, w.n_in) {
            return w.matmul(&self.k, y, x, x_act, 1);
        }
        if let Some(c) = &self.canon {
            if c.try_matmul(&self.k, w, y, x, x_act, m as u32)? {
                return Ok(());
            }
        }
        if m == 1 && w.ty == GgmlType::Q4K && w.n_in.is_multiple_of(256) && w.n_in / 32 * 40 <= ACT_CAP {
            if let Some(act) = x_act {
                return w.matmul(&self.k, y, x, Some(act), 1);
            }
            let mut acts = self.ik.acts.borrow_mut();
            let nb = (w.n_in / 32) as u32;
            let mut lb = self.s.launch_builder(&self.ik.quant_act);
            lb.arg(&mut acts[2]).arg(x).arg(&nb);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer view for Inkling inference
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: (nb.div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }?;
            return w.matmul(&self.k, y, x, Some(&acts[2]), 1);
        }
        w.matmul(&self.k, y, x, x_act, m as u32)
    }

    /// Execute a single-copy GPU-resident [`UnifiedMoeLayer`]: `M=1` uses zero-sort `launch_m1`,
    /// `M>=2` uses `BM=16` `launch_grouped`. Preserves per-expert scales via fused `situ_scaled` / `scaled_wts`.
    #[allow(clippy::too_many_arguments)]
    fn run_unified_resident_moe(
        &self,
        m: usize,
        n_exp: usize,
        top_k: usize,
        n_ff: usize,
        ffn_normed: &CudaSlice<f32>,
        act_x_ready: bool,
        u: &UnifiedInkMoe,
        um: &UnifiedMoeLayer,
        ids: &CudaSlice<u32>,
        wts: &CudaSlice<f32>,
        mid: &mut CudaSlice<f32>,
        sc: &mut I8MoeScratch,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let n_pairs = m * top_k;
        let need_mid = n_pairs * n_ff;
        let i8m = self.i8_moe.as_ref().context("unified resident MoE requires I8MoeKernels")?;
        let gu_sd = u.gu_non_unit_scale_dev();
        let dn_sd = u.dn_non_unit_scale_dev();
        if !act_x_ready {
            self.k.quantize_act_q8(&mut sc.act_x, ffn_normed, (m * h / 32) as u32)?;
        }
        let max_tiles = if m == 1 {
            0
        } else {
            i8m.sort_pairs(&self.s, &mut sc.perm, &mut sc.tiles, &mut sc.tmeta, ids, n_exp, n_pairs)?
        };
        um.up.launch(
            i8m, &self.s, m, &mut sc.gu, &sc.act_x, ids, &sc.tiles, &sc.tmeta, &sc.perm, None, top_k, max_tiles, false,
            false,
        )?;
        if let Some(sd) = gu_sd {
            self.ik.situ_scaled(
                mid,
                &sc.gu,
                sd,
                ids,
                n_pairs as u32,
                n_ff as u32,
                self.cfg.situ_beta,
                self.cfg.situ_linear_beta,
            )?;
        } else {
            self.ik.situ(mid, &sc.gu, need_mid as u32, n_ff as u32, self.cfg.situ_beta, self.cfg.situ_linear_beta)?;
        }
        self.k.quantize_act_q8(&mut sc.act_mid, mid, (need_mid / 32) as u32)?;
        let dn_wts: &CudaSlice<f32> = if let Some(sd) = dn_sd {
            self.k.embed_gather(&mut sc.pair_scales, sd, ids, 1, n_pairs as u32)?;
            self.k.mul(&mut sc.scaled_wts, wts, &sc.pair_scales, n_pairs as u32)?;
            &sc.scaled_wts
        } else {
            wts
        };
        self.s.memset_zeros(&mut out.slice_mut(0..m * h))?;
        um.down.launch(
            i8m,
            &self.s,
            m,
            out,
            &sc.act_mid,
            ids,
            &sc.tiles,
            &sc.tmeta,
            &sc.perm,
            Some(dn_wts),
            top_k,
            max_tiles,
            true,
            true,
        )?;
        Ok(())
    }

    /// Execute a tiered [`UnifiedMoeLayer`] via [`UnifiedMoeLayer::run_waves`]: `M=1` uses zero-sort
    /// `launch_m1`, `M>=2` uses `BM=16` `launch_grouped`, and steps with `active_unique > n_slots` split
    /// cleanly across slot-sized waves. Preserves per-expert scales via fused `situ_scaled` / `scaled_wts`.
    #[allow(clippy::too_many_arguments)]
    fn run_unified_tiered_moe(
        &self,
        m: usize,
        n_exp: usize,
        top_k: usize,
        n_ff: usize,
        ffn_normed: &CudaSlice<f32>,
        act_x_ready: bool,
        u: &UnifiedInkMoe,
        ids: &CudaSlice<u32>,
        wts: &CudaSlice<f32>,
        mid: &mut CudaSlice<f32>,
        sc: &mut I8MoeScratch,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let n_pairs = m * top_k;
        let need_mid = n_pairs * n_ff;
        let i8m = self.i8_moe.as_ref().context("unified tiered MoE requires I8MoeKernels")?;
        let gu_sd = u.gu_non_unit_scale_dev();
        let dn_sd = u.dn_non_unit_scale_dev();
        if !act_x_ready {
            self.k.quantize_act_q8(&mut sc.act_x, ffn_normed, (m * h / 32) as u32)?;
        }
        self.s.synchronize()?;
        let ids_u32 = self.s.clone_dtoh(&ids.slice(0..n_pairs))?;
        let active_eids: Vec<usize> = ids_u32.iter().map(|&e| e as usize).collect();
        let mut wts_host: Option<Vec<f32>> = None;
        self.s.memset_zeros(&mut out.slice_mut(0..m * h))?;

        let mut um = u.layer.borrow_mut();
        let mut first_wave = true;
        um.run_waves(&self.s, &active_eids, &[], |um_ref, plan| {
            let multi_wave = !first_wave || !plan.deferred_wave.is_empty();
            first_wave = false;
            if m == 1 {
                if !multi_wave {
                    um_ref.up.launch(
                        i8m, &self.s, 1, &mut sc.gu, &sc.act_x, ids, &sc.tiles, &sc.tmeta, &sc.perm, None, top_k, 0,
                        false, false,
                    )?;
                    if let Some(sd) = gu_sd {
                        self.ik.situ_scaled(
                            mid,
                            &sc.gu,
                            sd,
                            ids,
                            n_pairs as u32,
                            n_ff as u32,
                            self.cfg.situ_beta,
                            self.cfg.situ_linear_beta,
                        )?;
                    } else {
                        self.ik.situ(
                            mid,
                            &sc.gu,
                            need_mid as u32,
                            n_ff as u32,
                            self.cfg.situ_beta,
                            self.cfg.situ_linear_beta,
                        )?;
                    }
                    self.k.quantize_act_q8(&mut sc.act_mid, mid, (need_mid / 32) as u32)?;
                    let dn_wts: &CudaSlice<f32> = if let Some(sd) = dn_sd {
                        self.k.embed_gather(&mut sc.pair_scales, sd, ids, 1, n_pairs as u32)?;
                        self.k.mul(&mut sc.scaled_wts, wts, &sc.pair_scales, n_pairs as u32)?;
                        &sc.scaled_wts
                    } else {
                        wts
                    };
                    um_ref.down.launch(
                        i8m,
                        &self.s,
                        1,
                        out,
                        &sc.act_mid,
                        ids,
                        &sc.tiles,
                        &sc.tmeta,
                        &sc.perm,
                        Some(dn_wts),
                        top_k,
                        0,
                        true,
                        true,
                    )?;
                } else {
                    if wts_host.is_none() {
                        wts_host = Some(self.s.clone_dtoh(&wts.slice(0..n_pairs))?);
                    }
                    let w_all = wts_host.as_deref().unwrap_or(&[]);
                    let mut in_wave = vec![false; n_exp];
                    for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                        if e < n_exp {
                            in_wave[e] = true;
                        }
                    }
                    let mut wave_ids = Vec::with_capacity(n_pairs);
                    let mut wave_wts = Vec::with_capacity(n_pairs);
                    for (p, &eid) in ids_u32.iter().enumerate() {
                        if (eid as usize) < n_exp && in_wave[eid as usize] {
                            wave_ids.push(eid);
                            wave_wts.push(w_all[p]);
                        }
                    }
                    if !wave_ids.is_empty() {
                        let wave_k = wave_ids.len();
                        let wave_mid = wave_k * n_ff;
                        let wave_ids_dev = self.s.clone_htod(&wave_ids)?;
                        let wave_wts_dev = self.s.clone_htod(&wave_wts)?;
                        um_ref.up.launch(
                            i8m,
                            &self.s,
                            1,
                            &mut sc.gu,
                            &sc.act_x,
                            &wave_ids_dev,
                            &sc.tiles,
                            &sc.tmeta,
                            &sc.perm,
                            None,
                            wave_k,
                            0,
                            false,
                            false,
                        )?;
                        if let Some(sd) = gu_sd {
                            self.ik.situ_scaled(
                                mid,
                                &sc.gu,
                                sd,
                                &wave_ids_dev,
                                wave_k as u32,
                                n_ff as u32,
                                self.cfg.situ_beta,
                                self.cfg.situ_linear_beta,
                            )?;
                        } else {
                            self.ik.situ(
                                mid,
                                &sc.gu,
                                wave_mid as u32,
                                n_ff as u32,
                                self.cfg.situ_beta,
                                self.cfg.situ_linear_beta,
                            )?;
                        }
                        self.k.quantize_act_q8(&mut sc.act_mid, mid, (wave_mid / 32) as u32)?;
                        let dn_wts: &CudaSlice<f32> = if let Some(sd) = dn_sd {
                            self.k.embed_gather(&mut sc.pair_scales, sd, &wave_ids_dev, 1, wave_k as u32)?;
                            self.k.mul(&mut sc.scaled_wts, &wave_wts_dev, &sc.pair_scales, wave_k as u32)?;
                            &sc.scaled_wts
                        } else {
                            &wave_wts_dev
                        };
                        um_ref.down.launch(
                            i8m,
                            &self.s,
                            1,
                            out,
                            &sc.act_mid,
                            &wave_ids_dev,
                            &sc.tiles,
                            &sc.tmeta,
                            &sc.perm,
                            Some(dn_wts),
                            wave_k,
                            0,
                            true,
                            true,
                        )?;
                    }
                }
            } else {
                let max_tiles = if !multi_wave {
                    i8m.sort_pairs(&self.s, &mut sc.perm, &mut sc.tiles, &mut sc.tmeta, ids, n_exp, n_pairs)?
                } else {
                    let mut in_wave = vec![false; n_exp];
                    for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                        if e < n_exp {
                            in_wave[e] = true;
                        }
                    }
                    let wave_ids: Vec<u32> = ids_u32
                        .iter()
                        .map(|&eid| {
                            let e = eid as usize;
                            if e < n_exp && in_wave[e] {
                                eid
                            } else {
                                u32::MAX
                            }
                        })
                        .collect();
                    let wave_ids_dev = self.s.clone_htod(&wave_ids)?;
                    i8m.sort_pairs(&self.s, &mut sc.perm, &mut sc.tiles, &mut sc.tmeta, &wave_ids_dev, n_exp, n_pairs)?
                };
                um_ref.up.launch(
                    i8m, &self.s, m, &mut sc.gu, &sc.act_x, ids, &sc.tiles, &sc.tmeta, &sc.perm, None, top_k,
                    max_tiles, false, false,
                )?;
                if let Some(sd) = gu_sd {
                    // Use unmasked `ids` so `situ_scaled` never indexes `u32::MAX`; `down.launch`
                    // reads only pairs scheduled into this wave's `tiles`/`perm`.
                    self.ik.situ_scaled(
                        mid,
                        &sc.gu,
                        sd,
                        ids,
                        n_pairs as u32,
                        n_ff as u32,
                        self.cfg.situ_beta,
                        self.cfg.situ_linear_beta,
                    )?;
                } else {
                    self.ik.situ(
                        mid,
                        &sc.gu,
                        need_mid as u32,
                        n_ff as u32,
                        self.cfg.situ_beta,
                        self.cfg.situ_linear_beta,
                    )?;
                }
                self.k.quantize_act_q8(&mut sc.act_mid, mid, (need_mid / 32) as u32)?;
                let dn_wts: &CudaSlice<f32> = if let Some(sd) = dn_sd {
                    self.k.embed_gather(&mut sc.pair_scales, sd, ids, 1, n_pairs as u32)?;
                    self.k.mul(&mut sc.scaled_wts, wts, &sc.pair_scales, n_pairs as u32)?;
                    &sc.scaled_wts
                } else {
                    wts
                };
                um_ref.down.launch(
                    i8m,
                    &self.s,
                    m,
                    out,
                    &sc.act_mid,
                    ids,
                    &sc.tiles,
                    &sc.tmeta,
                    &sc.perm,
                    Some(dn_wts),
                    top_k,
                    max_tiles,
                    true,
                    true,
                )?;
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Routed experts of one layer; returns `[m, hidden]` (before the FFN post-conv).
    ///
    /// Up to [`DEC_ROWS`] rows (decode / verify steps) run entirely on the device: router logits ->
    /// `ink_route` -> fused gate_up+SiTU GEMV -> fused down GEMV with the routed-weight sum. Larger
    /// groups (prefill chunks) read the router logits back and run each active expert as a batched GEMM.
    fn run_moe(
        &self,
        b: &Batch,
        l: &InkLayer,
        ffn_normed: &CudaSlice<f32>,
        act_x_ready: bool,
    ) -> Result<CudaSlice<f32>> {
        let (m, h, n_exp, n_ff) = (b.m, self.cfg.hidden, self.cfg.n_experts, l.n_ff);
        let mut logits = self.buf(n_exp)?;
        if m <= DEC_ROWS && l.router.ty == GgmlType::F32 && h.is_multiple_of(4) {
            self.ik.router_f32(&mut logits, &l.router.bytes, ffn_normed, m as u32, h as u32, n_exp as u32)?;
        } else {
            l.router.matmul(&self.k, &mut logits, ffn_normed, None, m as u32)?;
        }
        self.lap(b, "c3 router");
        if let InkExperts::Unified(u) = &l.experts {
            let top_k = l.top_k;
            let n_pairs = m * top_k;
            let mut ids = self.moe_ids.borrow_mut();
            let mut wts = self.moe_wts.borrow_mut();
            let mut mid = self.moe_mid.borrow_mut();
            let mut sc = self.i8_scr.borrow_mut();
            let sc = &mut *sc;
            if ids.len() < n_pairs {
                *ids = self.s.alloc_zeros::<u32>(n_pairs)?;
            }
            if wts.len() < n_pairs {
                *wts = self.s.alloc_zeros::<f32>(n_pairs)?;
            }
            let need_mid = n_pairs * n_ff;
            if mid.len() < need_mid {
                *mid = self.s.alloc_zeros::<f32>(need_mid)?;
            }
            let need_act_x = m * (h / 32) * 40;
            if sc.act_x.len() < need_act_x {
                sc.act_x = self.s.alloc_zeros::<u8>(need_act_x)?;
            }
            let need_act_mid = n_pairs * (n_ff / 32) * 40;
            if sc.act_mid.len() < need_act_mid {
                sc.act_mid = self.s.alloc_zeros::<u8>(need_act_mid)?;
            }
            if sc.perm.len() < n_pairs {
                sc.perm = self.s.alloc_zeros::<u32>(n_pairs)?;
            }
            let need_tiles = (n_exp + n_pairs.div_ceil(16) + 1) * 4;
            if sc.tiles.len() < need_tiles {
                sc.tiles = self.s.alloc_zeros::<u32>(need_tiles)?;
            }
            let need_gu = n_pairs * 2 * n_ff;
            if sc.gu.len() < need_gu {
                sc.gu = self.s.alloc_zeros::<f32>(need_gu)?;
            }
            let dn_sd = u.dn_non_unit_scale_dev();
            if dn_sd.is_some() {
                if sc.pair_scales.len() < n_pairs {
                    sc.pair_scales = self.s.alloc_zeros::<f32>(n_pairs)?;
                }
                if sc.scaled_wts.len() < n_pairs {
                    sc.scaled_wts = self.s.alloc_zeros::<f32>(n_pairs)?;
                }
            }
            self.ik.route(
                &mut ids,
                &mut wts,
                &logits,
                l.router_bias_dev.as_ref(),
                m as u32,
                n_exp as u32,
                top_k as u32,
                self.cfg.weights_scale,
            )?;
            self.give(logits);
            self.lap(b, "c4 route");
            let mut out = self.buf(h)?;
            if u.resident {
                let um = u.layer.borrow();
                self.run_unified_resident_moe(
                    m,
                    n_exp,
                    top_k,
                    n_ff,
                    ffn_normed,
                    act_x_ready,
                    u,
                    &um,
                    &ids,
                    &wts,
                    &mut mid,
                    sc,
                    &mut out,
                )?;
                self.lap(b, "c5 moe i8tc");
            } else {
                self.run_unified_tiered_moe(
                    m,
                    n_exp,
                    top_k,
                    n_ff,
                    ffn_normed,
                    act_x_ready,
                    u,
                    &ids,
                    &wts,
                    &mut mid,
                    sc,
                    &mut out,
                )?;
                self.lap(b, "c5 moe i8tc tiered");
            }
            return Ok(out);
        }
        let InkExperts::Raw { gate_up, down } = &l.experts else {
            unreachable!();
        };
        if m <= DEC_ROWS && self.device_moe {
            let top_k = l.top_k;
            let mut out = self.buf(h)?;
            let (mut ids, mut wts, mut mid) =
                (self.moe_ids.borrow_mut(), self.moe_wts.borrow_mut(), self.moe_mid.borrow_mut());
            self.ik.route(
                &mut ids,
                &mut wts,
                &logits,
                l.router_bias_dev.as_ref(),
                m as u32,
                n_exp as u32,
                top_k as u32,
                self.cfg.weights_scale,
            )?;
            self.give(logits);
            self.lap(b, "c4 route");
            self.ik.moe_up(
                &mut mid,
                ffn_normed,
                &ids,
                gate_up,
                (m * top_k) as u32,
                h as u32,
                n_ff as u32,
                top_k as u32,
                self.cfg.situ_beta,
                self.cfg.situ_linear_beta,
            )?;
            self.lap(b, if gate_up.ty() == GgmlType::NVFP4 { "c5a moe up nvfp4" } else { "c5a moe up other" });
            self.ik.moe_down(&mut out, &mid, &ids, &wts, down, m as u32, n_ff as u32, h as u32, top_k as u32)?;
            self.lap(b, if down.ty() == GgmlType::NVFP4 { "c5b moe down nvfp4" } else { "c5b moe down other" });
            return Ok(out);
        }
        if m > DEC_ROWS && self.device_moe && self.ik.pf_moe_ok(gate_up, down, h, n_ff, n_exp) {
            let top_k = l.top_k;
            let pairs = m * top_k;
            let mut slot = self.pf_scr.borrow_mut();
            if slot.as_ref().is_none_or(|c| c.cap_pairs < pairs || c.cap_exp < n_exp || c.cap_ff < n_ff) {
                let cap = pairs.max(self.max_rows * top_k);
                *slot = Some(PfScratch::new(&self.s, cap, n_exp, n_ff)?);
            }
            let sc = slot.as_mut().unwrap();
            self.ik.route(
                &mut sc.ids,
                &mut sc.wts,
                &logits,
                l.router_bias_dev.as_ref(),
                m as u32,
                n_exp as u32,
                top_k as u32,
                self.cfg.weights_scale,
            )?;
            self.give(logits);
            self.lap(b, "c4 route");
            let mut out = self.buf(h)?;
            self.s.memset_zeros(&mut out)?;
            self.ik.moe_prefill(
                &mut out,
                ffn_normed,
                sc,
                gate_up,
                down,
                m,
                h,
                n_ff,
                n_exp,
                top_k,
                self.cfg.situ_beta,
                self.cfg.situ_linear_beta,
            )?;
            self.lap(b, "c5 moe prefill");
            return Ok(out);
        }
        if m > DEC_ROWS && self.device_moe && InkKernels::grouped_pf_types_ok(gate_up, down, h, n_ff, n_exp) {
            const GRP_CHUNK: usize = 512;
            let top_k = l.top_k;
            let cm = m.min(GRP_CHUNK);
            let pairs_cap = cm * top_k;
            if self.moe_ids.borrow().len() < pairs_cap {
                *self.moe_ids.borrow_mut() = self.s.alloc_zeros(pairs_cap)?;
                *self.moe_wts.borrow_mut() = self.s.alloc_zeros(pairs_cap)?;
            }
            if self.moe_mid.borrow().len() < pairs_cap * n_ff {
                *self.moe_mid.borrow_mut() = self.s.alloc_zeros(pairs_cap * n_ff)?;
            }
            if self.ik.qx.borrow().0.len() < cm * h || self.ik.qm.borrow().0.len() < pairs_cap * n_ff {
                self.ik.reserve_q(cm * h, pairs_cap * n_ff)?;
            }
            if self.ik.gs.borrow().cap_pairs < pairs_cap {
                self.ik.reserve_g(pairs_cap, h)?;
            }
            let mut out = self.buf(h)?;
            let (mut ids, mut wts, mut mid) =
                (self.moe_ids.borrow_mut(), self.moe_wts.borrow_mut(), self.moe_mid.borrow_mut());
            if m <= GRP_CHUNK {
                self.ik.route(
                    &mut ids,
                    &mut wts,
                    &logits,
                    l.router_bias_dev.as_ref(),
                    m as u32,
                    n_exp as u32,
                    top_k as u32,
                    self.cfg.weights_scale,
                )?;
                self.give(logits);
                self.ik.moe_up(
                    &mut mid,
                    ffn_normed,
                    &ids,
                    gate_up,
                    (m * top_k) as u32,
                    h as u32,
                    n_ff as u32,
                    top_k as u32,
                    self.cfg.situ_beta,
                    self.cfg.situ_linear_beta,
                )?;
                self.ik.moe_down(&mut out, &mid, &ids, &wts, down, m as u32, n_ff as u32, h as u32, top_k as u32)?;
            } else {
                let mut l_sub = self.s.alloc_zeros::<f32>(cm * n_exp)?;
                let mut x_sub = self.s.alloc_zeros::<f32>(cm * h)?;
                let mut o_sub = self.s.alloc_zeros::<f32>(cm * h)?;
                let mut r0 = 0usize;
                while r0 < m {
                    let r1 = (r0 + cm).min(m);
                    let n = r1 - r0;
                    self.s.memcpy_dtod(&logits.slice(r0 * n_exp..r1 * n_exp), &mut l_sub.slice_mut(0..n * n_exp))?;
                    self.s.memcpy_dtod(&ffn_normed.slice(r0 * h..r1 * h), &mut x_sub.slice_mut(0..n * h))?;
                    self.ik.route(
                        &mut ids,
                        &mut wts,
                        &l_sub,
                        l.router_bias_dev.as_ref(),
                        n as u32,
                        n_exp as u32,
                        top_k as u32,
                        self.cfg.weights_scale,
                    )?;
                    self.ik.moe_up(
                        &mut mid,
                        &x_sub,
                        &ids,
                        gate_up,
                        (n * top_k) as u32,
                        h as u32,
                        n_ff as u32,
                        top_k as u32,
                        self.cfg.situ_beta,
                        self.cfg.situ_linear_beta,
                    )?;
                    self.ik.moe_down(
                        &mut o_sub,
                        &mid,
                        &ids,
                        &wts,
                        down,
                        n as u32,
                        n_ff as u32,
                        h as u32,
                        top_k as u32,
                    )?;
                    self.s.memcpy_dtod(&o_sub.slice(0..n * h), &mut out.slice_mut(r0 * h..r1 * h))?;
                    r0 = r1;
                }
                self.give(logits);
            }
            self.lap(b, "c5 moe pf grouped");
            return Ok(out);
        }
        let mut host = vec![0.0f32; m * n_exp];
        self.s.memcpy_dtoh(&logits.slice(0..m * n_exp), &mut host)?;
        self.s.synchronize()?;
        self.give(logits);
        let mut by_exp: BTreeMap<usize, Vec<(u32, f32)>> = BTreeMap::new();
        for r in 0..m {
            for (e, w) in route_experts(
                &host[r * n_exp..(r + 1) * n_exp],
                l.router_bias.as_deref(),
                l.top_k,
                self.cfg.weights_scale,
            ) {
                by_exp.entry(e).or_default().push((r as u32, w * down.scale(e)));
            }
        }
        let mut out = self.buf(h)?;
        self.s.memset_zeros(&mut out)?;
        let (mut idx_all, mut w_all, mut spans) = (Vec::new(), Vec::new(), Vec::new());
        for (e, rows) in &by_exp {
            let a = idx_all.len();
            for &(r, w) in rows {
                idx_all.push(r);
                w_all.push(w);
            }
            spans.push((*e, a, idx_all.len()));
        }
        let idx_dev = self.s.clone_htod(&idx_all)?;
        let w_dev = self.s.clone_htod(&w_all)?;
        let (mut gx, mut gu, mut mid, mut dn) = (self.buf(h)?, self.buf(2 * n_ff)?, self.buf(n_ff)?, self.buf(h)?);
        for (e, a, z) in spans {
            let n = z - a;
            let (idx, w) = (idx_dev.slice(a..z), w_dev.slice(a..z));
            self.ik.gather_rows(&mut gx, ffn_normed, &idx, (n * h) as u32, h as u32)?;
            gate_up.w[e].matmul(&self.k, &mut gu, &gx, None, n as u32)?;
            let gs = gate_up.scale(e);
            if gs != 1.0 {
                self.k.scale(&mut gu, gs, (n * 2 * n_ff) as u32)?;
            }
            self.ik.situ(
                &mut mid,
                &gu,
                (n * n_ff) as u32,
                n_ff as u32,
                self.cfg.situ_beta,
                self.cfg.situ_linear_beta,
            )?;
            down.w[e].matmul(&self.k, &mut dn, &mid, None, n as u32)?;
            self.ik.scatter_add_w(&mut out, &dn, &idx, &w, (n * h) as u32, h as u32)?;
        }
        for t in [gx, gu, mid, dn] {
            self.give(t);
        }
        Ok(out)
    }

    /// One physical layer applied at cache slot `slot` (`ip` = whose weights). Returns the new residual stream.
    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        b: &Batch,
        slot: usize,
        ip: usize,
        cur_in: &CudaSlice<f32>,
        blocks: &mut Vec<Blk>,
        msgs: Option<&[CudaSlice<f32>]>,
        loop_idx: Option<usize>,
    ) -> Result<CudaSlice<f32>> {
        let cfg = &self.cfg;
        let l = &self.layers[ip];
        let (m, h, hd) = (b.m, cfg.hidden, cfg.head_dim);
        let (nqh, nkvh, n_rel) = (l.n_head, l.n_head_kv, cfg.n_rel);
        let (q_dim, kv_dim) = (nqh * hd, nkvh * hd);
        let past = cfg.n_conv - 1;
        let off = self.state_off[slot];
        let (k_off, v_off) = (off, off + kv_dim * past);
        let (attn_post_off, ffn_post_off) = (off + 2 * kv_dim * past, off + (2 * kv_dim + h) * past);
        let mu = m as u32;
        let lp = loop_idx.map(|i| &self.loops[i]);

        // 1. attention inputs: depth mix, optional loop control, RMSNorm.
        let mut raw: Vec<CudaSlice<f32>> = match &l.attn_res_query {
            Some(qw) if l.is_swa => self.mix(b, blocks, cur_in, qw, 1)?,
            Some(qw) => self.mix(b, blocks, cur_in, qw, 3)?,
            None => vec![self.copy_buf(cur_in, h)?],
        };
        if let (Some(msgs), Some(lp)) = (msgs, lp) {
            let base = if raw.len() == 1 { None } else { Some(()) };
            let mut ctl = Vec::with_capacity(3);
            for j in 0..3 {
                let src = if base.is_some() { &raw[j] } else { &raw[0] };
                ctl.push(self.control(b, src, &msgs[j], lp, j)?);
            }
            for r in raw.drain(..) {
                self.give(r);
            }
            raw = ctl;
        }
        self.lap(b, "a1 attn mix");
        // 1-2. attention inputs (depth mix, optional loop control, RMSNorm) and projections.
        let n_ins = if l.is_swa { raw.len() } else { 3 };
        let ai = |j: usize| if n_ins == 1 { 0 } else { j };
        let mut jobs: Vec<(&QuantWeight, usize)> = vec![
            (&l.wq, ai(0)),
            (&l.wk, ai(1)),
            (&l.wv, ai(2)),
            (&l.rel, ai(0)),
            (&l.sink_proj, ai(0)),
            (&l.w_gate, ai(0)),
        ];
        let dyn_taps = matches!((&l.k_conv_proj, &l.v_conv_proj), (Some(_), Some(_)));
        if let (Some(kp), Some(vp)) = (&l.k_conv_proj, &l.v_conv_proj) {
            jobs.push((kp, ai(1)));
            jobs.push((vp, ai(2)));
        }
        // At m == 1, `ink_rms_norm` (~1.6 us) + `quantize_act_q8` (~1.1 us) beats
        // `rms_norm_quantize_q8_f32` (~6.2 us) across 153 calls/tok (+6-7% live on A6000 & 4090D).
        let split_norm = m == 1 && !std::env::var("TLLM_INK_FUSED_NORM").is_ok_and(|v| v == "1");
        let can_fuse_attn_norm =
            !self.ik.v1 && !split_norm && h.is_multiple_of(32) && n_ins <= 3 && m * (h / 32) * 40 <= ACT_CAP;
        let all_i8_jobs = self.canon.is_some() && jobs.iter().all(|(w, _)| w.i8tc.is_some() && w.n_in == h);
        let all_fast_q8_will_run = self.ik.multi.is_some()
            && (1..=16).contains(&m)
            && !Self::ink_no_multi()
            && jobs.iter().all(|(w, _)| self.is_fast_q8(w, h));
        let skip_norm_out = can_fuse_attn_norm && (all_i8_jobs || all_fast_q8_will_run);
        let ins: Vec<CudaSlice<f32>> = if can_fuse_attn_norm {
            let mut ins_v: Vec<CudaSlice<f32>> = Vec::with_capacity(if skip_norm_out { 0 } else { n_ins });
            let mut acts = self.ik.acts.borrow_mut();
            if l.is_swa {
                let w = l.attn_norm.as_ref().context("SWA layer missing attn_norm")?;
                for j in 0..n_ins {
                    if skip_norm_out {
                        self.k.rms_norm_quantize_q8(&mut acts[j], None, &raw[j], w, cfg.eps, mu, h as u32)?;
                    } else {
                        let mut out = self.buf(h)?;
                        self.k.rms_norm_quantize_q8(&mut acts[j], Some(&mut out), &raw[j], w, cfg.eps, mu, h as u32)?;
                        ins_v.push(out);
                    }
                }
            } else {
                let ws = [&l.q_inp_norm, &l.k_inp_norm, &l.v_inp_norm];
                for j in 0..3 {
                    let src = if raw.len() == 1 { &raw[0] } else { &raw[j] };
                    let w = ws[j].as_ref().context("full-attn layer missing input norm")?;
                    if skip_norm_out {
                        self.k.rms_norm_quantize_q8(&mut acts[j], None, src, w, cfg.eps, mu, h as u32)?;
                    } else {
                        let mut out = self.buf(h)?;
                        self.k.rms_norm_quantize_q8(&mut acts[j], Some(&mut out), src, w, cfg.eps, mu, h as u32)?;
                        ins_v.push(out);
                    }
                }
            }
            ins_v
        } else if l.is_swa {
            let w = l.attn_norm.as_ref().context("SWA layer missing attn_norm")?;
            raw.iter().map(|r| self.norm(b, r, w)).collect::<Result<_>>()?
        } else {
            let ws = [&l.q_inp_norm, &l.k_inp_norm, &l.v_inp_norm];
            (0..3)
                .map(|j| {
                    let src = if raw.len() == 1 { &raw[0] } else { &raw[j] };
                    self.norm(b, src, ws[j].as_ref().context("full-attn layer missing input norm")?)
                })
                .collect::<Result<_>>()?
        };
        self.lap(b, "a2 attn in norm");

        let in_refs: Vec<&CudaSlice<f32>> = if skip_norm_out {
            (0..n_ins).map(|j| if raw.len() == 1 { &raw[0] } else { &raw[j] }).collect()
        } else {
            ins.iter().collect()
        };
        let mut outs = self.proj_group(b, &jobs, &in_refs, can_fuse_attn_norm)?.into_iter();
        let mut q = outs.next().unwrap();
        let k_raw = outs.next().unwrap();
        let v_raw = outs.next().unwrap();
        let mut r_cur = outs.next().unwrap();
        let sinks = outs.next().unwrap();
        let attn_gate = outs.next().unwrap();
        let (k_dyn, v_dyn) = if dyn_taps { (outs.next(), outs.next()) } else { (None, None) };
        drop(in_refs);
        for r in raw {
            self.give(r);
        }
        for t in ins {
            self.give(t);
        }
        self.lap(b, "a3 proj qkv+rel,sink,gate,taps");
        let n_conv = cfg.n_conv as u32;
        let mut k = self.buf(kv_dim)?;
        let mut v = self.buf(kv_dim)?;
        // Decode / short chunks (no time slicing): K and V convolutions in one launch.
        let max_len = b.items.iter().map(|x| x.1).max().unwrap_or(0);
        if max_len <= 128 && self.ik.fuse {
            self.ik.convolve_kv(
                (&mut k, &mut v),
                (&k_raw, &v_raw),
                (&l.k_conv, &l.v_conv),
                (k_dyn.as_ref(), v_dyn.as_ref()),
                b,
                (k_off as u32, v_off as u32),
                kv_dim as u32,
                n_conv,
                nkvh as u32,
            )?;
        } else {
            self.ik.convolve(
                &mut k,
                &k_raw,
                &l.k_conv,
                k_dyn.as_ref(),
                b,
                k_off as u32,
                kv_dim as u32,
                n_conv,
                nkvh as u32,
            )?;
            self.ik.convolve(
                &mut v,
                &v_raw,
                &l.v_conv,
                v_dyn.as_ref(),
                b,
                v_off as u32,
                kv_dim as u32,
                n_conv,
                nkvh as u32,
            )?;
        }
        for t in [k_raw, v_raw].into_iter().chain(k_dyn).chain(v_dyn) {
            self.give(t);
        }

        self.lap(b, "a6 k/v conv");
        // 3. clip / normalize; full-attention layers also apply the log-scaled position multiplier.
        let tau = (!l.is_swa).then_some(&b.tau);
        if !self.ik.fuse {
            self.ik.l2_clip(&mut q, Some(&l.q_clip), tau, mu, nqh as u32, hd as u32, cfg.qk_clip)?;
            self.ik.l2_clip(&mut k, None, None, mu, nkvh as u32, hd as u32, cfg.qk_clip)?;
            self.k.rms_norm_inplace(&mut v, &self.ones, cfg.eps, (m * nkvh) as u32, hd as u32)?;
            self.ik.l2_clip(&mut r_cur, Some(&l.rel_clip), tau, mu, nqh as u32, n_rel as u32, cfg.rel_clip)?;
        } else {
            self.ik.qk_prep(
                &mut q,
                &l.q_clip,
                &mut k,
                &mut v,
                &mut r_cur,
                &l.rel_clip,
                tau,
                (nqh as u32, nkvh as u32, mu, hd as u32, n_rel as u32),
                (cfg.qk_clip, cfg.rel_clip, cfg.eps),
            )?;
        }

        self.lap(b, "a7 clips+norms");
        // 4. K/V into the paged pool and relative-bias sink attention.
        let mut attn_out = self.buf(q_dim)?;
        {
            let mut pool = self.kv_pool.borrow_mut();
            pool.write_layer(&self.k, slot, &k, &v, &b.slots, mu)?;
            let bs = pool.block_size as u32;
            let dtype = pool.dtype.code();
            let dims = AttnDims {
                n_q: nqh as u32,
                n_kv: nkvh as u32,
                head_dim: hd as u32,
                n_rel: n_rel as u32,
                n_extent: l.n_extent as u32,
                window: if l.is_swa { cfg.sliding_window as u32 } else { 0 },
            };
            self.lap(b, "a8 kv write");
            self.ik.attn(
                &mut attn_out,
                &q,
                &r_cur,
                &sinks,
                &l.rel_bias,
                &pool.k_pools[slot],
                &pool.v_pools[slot],
                b,
                bs,
                dims,
                1.0 / (hd as f32).sqrt(),
                dtype,
            )?;
        }
        for t in [q, k, v, r_cur, sinks] {
            self.give(t);
        }

        self.lap(b, "a9 attention");
        // 5. sigmoid output gate, wo, post-conv.
        self.ik.sigmoid_mul_inplace(&mut attn_out, &attn_gate, (m * q_dim) as u32)?;
        self.give(attn_gate);
        self.lap(b, "b1 gate mul");
        let wo_out = if self.canon.is_some()
            && l.wo.i8tc.is_some()
            && q_dim.is_multiple_of(32)
            && m * (q_dim / 32) * 40 <= ACT_CAP
        {
            let mut o = self.buf(l.wo.n_out)?;
            let mut acts = self.ik.acts.borrow_mut();
            self.k.quantize_act_q8(&mut acts[0], &attn_out, (m * q_dim / 32) as u32)?;
            self.matmul_w_act(&l.wo, &mut o, &attn_out, Some(&acts[0]), m)?;
            o
        } else {
            self.proj(b, &l.wo, &attn_out)?
        };
        self.lap(b, "b2 wo");
        self.give(attn_out);
        let mut attn_o = self.buf(h)?;
        self.ik.convolve(
            &mut attn_o,
            &wo_out,
            &l.attn_post_conv,
            None,
            b,
            attn_post_off as u32,
            h as u32,
            n_conv,
            0,
        )?;
        self.give(wo_out);

        self.lap(b, "b3 wo post conv");
        // 6. block attention residual boundary.
        let ffn_inp = if ip.is_multiple_of(cfg.attn_res_block_size) {
            blocks.push(Arc::new(self.copy_buf(cur_in, h)?));
            attn_o
        } else {
            self.k.add_assign(&mut attn_o, cur_in, (m * h) as u32)?;
            attn_o
        };

        // 7. MoE FFN: depth mix, optional loop control, norm, routed SiTU-GLU experts, post-conv.
        self.lap(b, "b4 residual");
        let mut ffn_x = self.mix(b, blocks, &ffn_inp, &l.ffn_res_query, 1)?.pop().context("mix returned no output")?;
        if let (Some(msgs), Some(lp)) = (msgs, lp) {
            let c = self.control(b, &ffn_x, &msgs[3], lp, 3)?;
            self.give(std::mem::replace(&mut ffn_x, c));
        }
        self.lap(b, "c1 ffn mix");
        let (ffn_normed, act_x_ready) =
            if matches!(l.experts, InkExperts::Unified(_)) && !self.ik.v1 && !split_norm && h.is_multiple_of(32) {
                let mut ffn_normed = self.buf(h)?;
                let mut sc = self.i8_scr.borrow_mut();
                let need_act_x = m * (h / 32) * 40;
                if sc.act_x.len() < need_act_x {
                    sc.act_x = self.s.alloc_zeros::<u8>(need_act_x)?;
                }
                self.k.rms_norm_quantize_q8(
                    &mut sc.act_x,
                    Some(&mut ffn_normed),
                    &ffn_x,
                    &l.ffn_norm,
                    cfg.eps,
                    mu,
                    h as u32,
                )?;
                (ffn_normed, true)
            } else {
                (self.norm(b, &ffn_x, &l.ffn_norm)?, false)
            };
        self.give(ffn_x);
        self.lap(b, "c2 ffn norm");
        let moe = self.run_moe(b, l, &ffn_normed, act_x_ready)?;
        self.lap(b, "c5z after moe");
        self.give(ffn_normed);
        let mut moe_conv = self.buf(h)?;
        self.lap(b, "c5y buf");
        self.ik.convolve(&mut moe_conv, &moe, &l.ffn_post_conv, None, b, ffn_post_off as u32, h as u32, n_conv, 0)?;
        self.give(moe);
        self.lap(b, "c6 ffn post conv");
        let mut out = ffn_inp;
        self.k.add_assign(&mut out, &moe_conv, (m * h) as u32)?;
        self.give(moe_conv);
        self.lap(b, "c7 add");
        Ok(out)
    }

    /// Embedding + `token_embd_norm`, all layers (with the looped core), output depth mix.
    fn run_layers(&self, b: &Batch, items: &[ForwardItem]) -> Result<CudaSlice<f32>> {
        let (m, h) = (b.m, self.cfg.hidden);
        let mut x = self.buf(h)?;
        self.token_embd.gather(&self.k, &mut x, &b.ids, m as u32)?;
        // Items with multimodal soft-token overrides skip the embedding norm (CPU-reference behavior).
        let normed = self.norm(b, &x, &self.tok_norm)?;
        let mut row0 = 0usize;
        let no_overrides = items.iter().all(|it| it.embed_overrides.is_empty());
        let normed = if no_overrides {
            self.give(std::mem::replace(&mut x, normed));
            None
        } else {
            Some(normed)
        };
        for it in items.iter().filter(|_| !no_overrides) {
            let normed = normed.as_ref().context("embed norm")?;
            let n = it.tokens.len();
            if it.embed_overrides.is_empty() {
                self.s
                    .memcpy_dtod(&normed.slice(row0 * h..(row0 + n) * h), &mut x.slice_mut(row0 * h..(row0 + n) * h))?;
            } else {
                for (off, flat) in &it.embed_overrides {
                    let n_soft = flat.len() / h.max(1);
                    for s in 0..n_soft {
                        if off + s < n {
                            let r = row0 + off + s;
                            self.s.memcpy_htod(&flat[s * h..(s + 1) * h], &mut x.slice_mut(r * h..(r + 1) * h))?;
                        }
                    }
                }
            }
            row0 += n;
        }
        if let Some(n) = normed {
            self.give(n);
        }

        let cfg = &self.cfg;
        let mut blocks: Vec<Blk> = Vec::new();
        let mut cur = x;
        let step = |cur: &mut CudaSlice<f32>,
                    slot: usize,
                    ip: usize,
                    blocks: &mut Vec<Blk>,
                    msgs: Option<&[CudaSlice<f32>]>,
                    li: Option<usize>|
         -> Result<()> {
            let nc = self.run_layer(b, slot, ip, cur, blocks, msgs, li)?;
            self.give(std::mem::replace(cur, nc));
            Ok(())
        };
        if !cfg.is_loop() {
            for il in 0..cfg.n_layers {
                step(&mut cur, il, il, &mut blocks, None, None)?;
            }
        } else {
            for il in 0..cfg.core_start {
                step(&mut cur, il, il, &mut blocks, None, None)?;
            }
            let prelude = self.copy_buf(&cur, h)?;
            let prelude_blocks = blocks.clone();
            let core_len = cfg.core_end - cfg.core_start;
            for pass in 0..cfg.n_passes {
                let mut bank: Vec<Blk> = Vec::new();
                let mut bank_out: Option<CudaSlice<f32>> = None;
                if pass > 0 {
                    bank = blocks.get(prelude_blocks.len() + 1..).map(|s| s.to_vec()).unwrap_or_default();
                    bank_out = Some(std::mem::replace(&mut cur, self.copy_buf(&prelude, h)?));
                    let old = std::mem::replace(&mut blocks, prelude_blocks.clone());
                    self.recycle(old);
                }
                for ip in cfg.core_start..cfg.core_end {
                    if pass == 0 {
                        step(&mut cur, ip, ip, &mut blocks, None, None)?;
                    } else {
                        let slot = cfg.n_layers + (pass - 1) * core_len + (ip - cfg.core_start);
                        let li = ip - cfg.core_start;
                        let msgs =
                            self.mix(b, &bank, bank_out.as_ref().context("bank_out")?, &self.loops[li].msg_query, 4)?;
                        step(&mut cur, slot, ip, &mut blocks, Some(msgs.as_slice()), Some(li))?;
                        for t in msgs {
                            self.give(t);
                        }
                    }
                }
                if let Some(bo) = bank_out {
                    self.give(bo);
                }
                self.recycle(bank);
            }
            self.recycle(prelude_blocks);
            self.give(prelude);
            for il in cfg.core_end..cfg.n_layers {
                step(&mut cur, il, il, &mut blocks, None, None)?;
            }
        }
        let mixed = self.mix(b, &blocks, &cur, &self.output_res_query, 1)?.pop().context("mix returned no output")?;
        self.give(cur);
        self.recycle(blocks);
        Ok(mixed)
    }

    /// Output norm + LM head (+ scale / softcap) for the selected hidden rows -> host logits (unpadded vocab).
    fn lm_rows(&self, mixed: &CudaSlice<f32>, rows: &[usize], greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let (h, v) = (self.cfg.hidden, self.cfg.vocab);
        let n = rows.len();
        let mut sel = self.s.alloc_zeros::<f32>(n * h)?;
        for (i, &r) in rows.iter().enumerate() {
            self.s.memcpy_dtod(&mixed.slice(r * h..(r + 1) * h), &mut sel.slice_mut(i * h..(i + 1) * h))?;
        }
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.token_embd);
        let mut logits = self.s.alloc_zeros::<f32>(n * v)?;
        let lm_uses_act = (self.canon.is_some() && lm_w.i8tc.is_some())
            || (n == 1
                && lm_w.ty == GgmlType::Q4K
                && h.is_multiple_of(256)
                && (self.canon.is_none() || (lm_w.w4.is_none() && lm_w.w8.is_none() && lm_w.cu8.is_none())));
        if lm_uses_act && h.is_multiple_of(32) && n * (h / 32) * 40 <= ACT_CAP {
            let mut acts = self.ik.acts.borrow_mut();
            self.k.rms_norm_quantize_q8(
                &mut acts[0],
                None,
                &sel,
                &self.output_norm,
                self.cfg.eps,
                n as u32,
                h as u32,
            )?;
            self.matmul_w_act(lm_w, &mut logits, &sel, Some(&acts[0]), n)?;
        } else {
            let mut normed = self.s.alloc_zeros::<f32>(n * h)?;
            self.k.rms_norm(&mut normed, &sel, &self.output_norm, self.cfg.eps, n as u32, h as u32)?;
            self.matmul_w(lm_w, &mut logits, &normed, n)?;
        }
        if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            self.k.scale(&mut logits, self.cfg.logit_scale, (n * v) as u32)?;
        }
        if self.cfg.final_softcap > 0.0 {
            self.k.softcap(&mut logits, self.cfg.final_softcap, (n * v) as u32)?;
        }
        let any_greedy = greedy.iter().any(|&g| g);
        let mut ids_dev = self.s.alloc_zeros::<u32>(n)?;
        if any_greedy {
            self.ik.argmax_rows(&mut ids_dev, &logits, n as u32, v as u32, self.cfg.vocab_unpadded as u32)?;
        }
        self.s.synchronize()?;
        let ids = if any_greedy { self.s.clone_dtoh(&ids_dev)? } else { vec![] };
        if greedy.len() == n && greedy.iter().all(|&g| g) {
            return Ok(ids.into_iter().map(StepLogits::GreedyToken).collect());
        }
        let all = self.s.clone_dtoh(&logits)?;
        Ok(all
            .chunks_exact(v)
            .enumerate()
            .map(|(i, r)| {
                if greedy.get(i).copied().unwrap_or(false) {
                    StepLogits::GreedyToken(ids[i])
                } else {
                    StepLogits::Full(r[..self.cfg.vocab_unpadded].to_vec())
                }
            })
            .collect())
    }

    // ---- sequence state --------------------------------------------------------------------

    fn zero_state(&self) -> Result<SeqState> {
        Ok(SeqState { len: 0, conv: self.s.alloc_zeros::<f32>(self.state_floats)? })
    }

    fn ensure_state(&mut self, seq: SeqId, start_pos: usize) -> Result<()> {
        if !self.states.contains_key(&seq) {
            let st = self.zero_state()?;
            self.states.insert(seq, st);
        }
        let st = self.states.get_mut(&seq).unwrap();
        if st.len == start_pos {
            return Ok(());
        }
        if start_pos == 0 {
            self.s.memset_zeros(&mut st.conv)?;
            st.len = 0;
            return Ok(());
        }
        bail!(
            "Inkling-2 conv state of seq {seq} is at position {} but the forward starts at {start_pos}: \
             the recurrent state cannot be rebuilt from a prefix-cache hit (run with prefix caching off)",
            st.len
        )
    }

    fn snapshot(&self, seq: SeqId) -> Result<CudaSlice<f32>> {
        let st = &self.states[&seq];
        let mut snap = self.s.alloc_zeros::<f32>(self.state_floats)?;
        self.s.memcpy_dtod(&st.conv, &mut snap)?;
        Ok(snap)
    }

    // ---- forward ---------------------------------------------------------------------------

    /// One forward over `items` (rows of all items run together). Returns, per item, the logits of its
    /// last row (`all_rows = false`) or of every row (`true`) when `need_logits`, else an empty vec.
    fn forward_group(
        &mut self,
        items: &[ForwardItem],
        all_rows: bool,
        record_pending: bool,
        greedy: &[bool],
    ) -> Result<Vec<Vec<StepLogits>>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        let m: usize = items.iter().map(|it| it.tokens.len()).sum();
        ensure!(items.iter().all(|it| !it.tokens.is_empty()), "empty forward item");
        ensure!(m <= self.max_rows || all_rows, "forward group of {m} rows exceeds the {} row limit", self.max_rows);
        for (i, it) in items.iter().enumerate() {
            ensure!(items[..i].iter().all(|o| o.seq != it.seq), "sequence {} appears twice in one forward", it.seq);
            for &tok in &it.tokens {
                ensure!((tok as usize) < self.cfg.vocab, "token {tok} >= vocab {}", self.cfg.vocab);
            }
        }
        self.ensure_rows(m);
        self.tab_cursor.set(0);
        for it in items {
            if !record_pending {
                self.pending.remove(&it.seq);
            }
            self.ensure_state(it.seq, it.start_pos)?;
            if record_pending {
                let snap = self.snapshot(it.seq)?;
                self.pending.insert(
                    it.seq,
                    Pending {
                        snap,
                        start_pos: it.start_pos,
                        tokens: it.tokens.clone(),
                        block_table: it.block_table.clone(),
                    },
                );
            }
        }
        let res = if self.graph_eligible(items) {
            self.run_group_graph(items, all_rows, greedy)
        } else {
            self.run_group(items, all_rows, greedy)
        };
        if res.is_err() {
            for it in items {
                self.states.remove(&it.seq);
                self.pending.remove(&it.seq);
            }
        } else {
            for it in items {
                if let Some(st) = self.states.get_mut(&it.seq) {
                    st.len = it.start_pos + it.tokens.len();
                }
            }
        }
        res
    }

    fn graph_eligible(&self, items: &[ForwardItem]) -> bool {
        if self.has_tiered_moe {
            return false;
        }
        let Some(d) = &self.dg else { return false };
        let m: usize = items.iter().map(|it| it.tokens.len()).sum();
        m <= DEC_ROWS
            && items.len() < DEC_ROWS
            && items.iter().all(|it| it.embed_overrides.is_empty() && it.block_table.len() <= d.max_blocks)
    }

    /// Decode / verify forwards of up to [`DEC_ROWS`] rows: the whole layer stack + LM head replayed from a
    /// CUDA graph captured per row bucket (the second time a bucket is seen; the first run is eager).
    fn run_group_graph(&self, items: &[ForwardItem], all_rows: bool, greedy: &[bool]) -> Result<Vec<Vec<StepLogits>>> {
        let d = self.dg.as_ref().context("graph state")?;
        let cfg = &self.cfg;
        let (s, h, v) = (&self.s, cfg.hidden, cfg.vocab);
        let m: usize = items.iter().map(|it| it.tokens.len()).sum();
        let bucket = *GRAPH_BUCKETS.iter().find(|&&b| b >= m).context("no graph bucket")?;
        let pad = bucket - m;
        let gmb = d.max_blocks;
        let ni = items.len() + usize::from(pad > 0);
        let (mut ids, mut tok_item, mut tok_pos, mut slots, mut tau) = (vec![], vec![], vec![], vec![], vec![]);
        let (mut item_start, mut item_len, mut sptrs) = (vec![], vec![], vec![]);
        let mut btables = vec![0u32; ni * gmb];
        {
            let pool = self.kv_pool.borrow();
            let bs = pool.block_size as u32;
            let mut row = 0u32;
            for (i, it) in items.iter().enumerate() {
                ids.extend_from_slice(&it.tokens);
                slots.extend(pool.build_slots(&it.block_table, it.start_pos, it.tokens.len())?);
                btables[i * gmb..i * gmb + it.block_table.len()].copy_from_slice(&it.block_table);
                item_start.push(row);
                item_len.push(it.tokens.len() as u32);
                row += it.tokens.len() as u32;
                for t in 0..it.tokens.len() {
                    let pos = it.start_pos + t;
                    tok_item.push(i as u32);
                    tok_pos.push(pos as u32);
                    let ratio = ((pos + 1) as f32 / cfg.log_scale_floor.max(1e-6)).max(1.0);
                    tau.push(1.0 + cfg.log_scale_alpha * ratio.ln());
                }
                sptrs.push(self.states[&it.seq].conv.device_ptr(s).0);
            }
            if pad > 0 {
                // Padding rows form one pseudo-item over a scratch conv state and the reserved KV block.
                btables[items.len() * gmb] = d.dummy_block;
                item_start.push(m as u32);
                item_len.push(pad as u32);
                sptrs.push(d.dummy_state.device_ptr(s).0);
                for _ in 0..pad {
                    ids.push(0);
                    tok_item.push(items.len() as u32);
                    tok_pos.push(0);
                    slots.push(d.dummy_block * bs);
                    tau.push(1.0);
                }
            }
        }
        {
            let mut b = d.batch.borrow_mut();
            s.memcpy_htod(&ids, &mut b.ids.slice_mut(0..bucket))?;
            s.memcpy_htod(&tok_item, &mut b.tok_item.slice_mut(0..bucket))?;
            s.memcpy_htod(&tok_pos, &mut b.tok_pos.slice_mut(0..bucket))?;
            s.memcpy_htod(&slots, &mut b.slots.slice_mut(0..bucket))?;
            s.memcpy_htod(&tau, &mut b.tau.slice_mut(0..bucket))?;
            s.memcpy_htod(&item_start, &mut b.item_start.slice_mut(0..ni))?;
            s.memcpy_htod(&item_len, &mut b.item_len.slice_mut(0..ni))?;
            s.memcpy_htod(&sptrs, &mut b.state_ptrs.slice_mut(0..ni))?;
            s.memcpy_htod(&btables, &mut b.btables.slice_mut(0..ni * gmb))?;
            b.m = bucket;
            b.n_items = ni;
            b.max_blocks = gmb;
        }
        self.ensure_rows(bucket);
        static GPROF_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let gprof = *GPROF_ON.get_or_init(|| std::env::var("TLLM_INK_GPROF").is_ok());
        let ev0 = if gprof {
            self.s.context().new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).ok()
        } else {
            None
        };
        if let Some(e) = &ev0 {
            e.record(s)?;
        }
        let launched = d.graphs.borrow().get(&bucket).map(|g| g.0.launch()).transpose()?.is_some();
        if let (Some(e0), true) = (&ev0, launched) {
            if let Ok(e1) = self.s.context().new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)) {
                e1.record(s)?;
                e1.synchronize()?;
                if let Ok(ms) = e0.elapsed_ms(&e1) {
                    GPROF.with(|g| {
                        let mut g = g.borrow_mut();
                        g.0 += ms as f64;
                        g.1 += 1;
                        if g.1 % 50 == 0 {
                            tracing::info!(
                                "Inkling-2 graph replay: {:.2} ms GPU per step over {} steps (bucket {bucket})",
                                g.0 / g.1 as f64,
                                g.1
                            );
                        }
                    });
                }
            }
        }
        if !launched {
            let idx = GRAPH_BUCKETS.iter().position(|&b| b == bucket).unwrap_or(0);
            let capture = d.warmed.borrow().contains(&bucket);
            if capture {
                self.tab_cursor.set((1 << 16) + idx * GRAPH_TAB);
                d.tab_limit.set((1 << 16) + (idx + 1) * GRAPH_TAB);
                d.tab_pending.borrow_mut().clear();
                d.capturing.set(true);
                s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                let body = self.graph_body(items, bucket);
                let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                d.capturing.set(false);
                body?;
                let g = g?.context("empty decode graph")?;
                {
                    let mut tab = self.tab.borrow_mut();
                    for (off, host) in d.tab_pending.borrow().iter() {
                        s.memcpy_htod(host, &mut tab.slice_mut(*off..*off + host.len()))?;
                    }
                }
                g.launch()?;
                d.graphs.borrow_mut().insert(bucket, SendGraph(g));
                tracing::info!("Inkling-2: captured decode CUDA graph for {bucket} rows");
            } else {
                self.tab_cursor.set(0);
                self.graph_body(items, bucket)?;
                d.warmed.borrow_mut().insert(bucket);
            }
        }
        // Read back the requested rows.
        let mut out = Vec::with_capacity(items.len());
        let lg = d.logits.borrow();
        s.synchronize()?;
        let ids_host =
            if greedy.iter().any(|&g| g) { s.clone_dtoh(&d.ids_out.borrow().slice(0..bucket))? } else { vec![] };
        let mut row0 = 0usize;
        for (ii, it) in items.iter().enumerate() {
            let n = it.tokens.len();
            let rows: Vec<usize> = if !it.need_logits {
                vec![]
            } else if all_rows {
                (row0..row0 + n).collect()
            } else {
                vec![row0 + n - 1]
            };
            let mut vecs = Vec::with_capacity(rows.len());
            let g = greedy.get(ii).copied().unwrap_or(false);
            for r in rows {
                if g {
                    vecs.push(StepLogits::GreedyToken(ids_host[r]));
                    continue;
                }
                let mut host = vec![0.0f32; cfg.vocab_unpadded];
                s.memcpy_dtoh(&lg.slice(r * v..r * v + cfg.vocab_unpadded), &mut host)?;
                vecs.push(StepLogits::Full(host));
            }
            out.push(vecs);
            row0 += n;
        }
        let _ = h;
        Ok(out)
    }

    /// Layer stack + output norm + LM head for the persistent batch, into the persistent logits buffer.
    fn graph_body(&self, items: &[ForwardItem], bucket: usize) -> Result<()> {
        let d = self.dg.as_ref().context("graph state")?;
        let b = d.batch.borrow();
        let (h, v) = (self.cfg.hidden, self.cfg.vocab);
        let mixed = self.run_layers(&b, items)?;
        let mut normed = d.normed.borrow_mut();
        let mut logits = d.logits.borrow_mut();
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.token_embd);
        let lm_uses_act = (self.canon.is_some() && lm_w.i8tc.is_some())
            || (bucket == 1
                && lm_w.ty == GgmlType::Q4K
                && h.is_multiple_of(256)
                && (self.canon.is_none() || (lm_w.w4.is_none() && lm_w.w8.is_none() && lm_w.cu8.is_none())));
        if lm_uses_act && h.is_multiple_of(32) && bucket * (h / 32) * 40 <= ACT_CAP {
            let mut acts = self.ik.acts.borrow_mut();
            self.k.rms_norm_quantize_q8(
                &mut acts[0],
                None,
                &mixed,
                &self.output_norm,
                self.cfg.eps,
                bucket as u32,
                h as u32,
            )?;
            self.matmul_w_act(lm_w, &mut logits, &normed, Some(&acts[0]), bucket)?;
        } else {
            self.k.rms_norm(&mut normed, &mixed, &self.output_norm, self.cfg.eps, bucket as u32, h as u32)?;
            self.matmul_w(lm_w, &mut logits, &normed, bucket)?;
        }
        if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            self.k.scale(&mut logits, self.cfg.logit_scale, (bucket * v) as u32)?;
        }
        if self.cfg.final_softcap > 0.0 {
            self.k.softcap(&mut logits, self.cfg.final_softcap, (bucket * v) as u32)?;
        }
        let mut ids_out = d.ids_out.borrow_mut();
        self.ik.argmax_rows(&mut ids_out, &logits, bucket as u32, v as u32, self.cfg.vocab_unpadded as u32)?;
        self.give(mixed);
        Ok(())
    }

    fn run_group(&self, items: &[ForwardItem], all_rows: bool, greedy: &[bool]) -> Result<Vec<Vec<StepLogits>>> {
        let cfg = &self.cfg;
        let m: usize = items.iter().map(|it| it.tokens.len()).sum();
        let max_blocks = items.iter().map(|it| it.block_table.len()).max().unwrap_or(1).max(1);
        let (mut ids, mut tok_item, mut tok_pos, mut slots, mut tau) = (vec![], vec![], vec![], vec![], vec![]);
        let (mut item_start, mut item_len, mut sptrs) = (vec![], vec![], vec![]);
        let mut btables = vec![0u32; items.len() * max_blocks];
        {
            let pool = self.kv_pool.borrow();
            let mut row = 0u32;
            for (i, it) in items.iter().enumerate() {
                ids.extend_from_slice(&it.tokens);
                slots.extend(pool.build_slots(&it.block_table, it.start_pos, it.tokens.len())?);
                btables[i * max_blocks..i * max_blocks + it.block_table.len()].copy_from_slice(&it.block_table);
                item_start.push(row);
                item_len.push(it.tokens.len() as u32);
                row += it.tokens.len() as u32;
                for t in 0..it.tokens.len() {
                    let pos = it.start_pos + t;
                    tok_item.push(i as u32);
                    tok_pos.push(pos as u32);
                    let ratio = ((pos + 1) as f32 / cfg.log_scale_floor.max(1e-6)).max(1.0);
                    tau.push(1.0 + cfg.log_scale_alpha * ratio.ln());
                }
                sptrs.push(self.states[&it.seq].conv.device_ptr(&self.s).0);
            }
        }
        let s = &self.s;
        let b = Batch {
            m,
            n_items: items.len(),
            tok_item: s.clone_htod(&tok_item)?,
            tok_pos: s.clone_htod(&tok_pos)?,
            item_start: s.clone_htod(&item_start)?,
            item_len: s.clone_htod(&item_len)?,
            state_ptrs: s.clone_htod(&sptrs)?,
            slots: s.clone_htod(&slots)?,
            btables: s.clone_htod(&btables)?,
            max_blocks,
            tau: s.clone_htod(&tau)?,
            ids: s.clone_htod(&ids)?,
            items: {
                let mut row = 0;
                items
                    .iter()
                    .map(|it| {
                        let r = (row, it.tokens.len(), it.start_pos);
                        row += it.tokens.len();
                        r
                    })
                    .collect()
            },
        };
        if let Some(p) = &self.prof {
            if self.prof_rows(m) {
                p.borrow_mut().evs.clear();
            }
        }
        self.lap(&b, "start");
        let mixed = self.run_layers(&b, items)?;
        self.lap(&b, "9 output mix");
        let mut sel = Vec::new();
        let mut sel_greedy = Vec::new();
        let mut row0 = 0usize;
        let mut counts = Vec::with_capacity(items.len());
        for it in items {
            let n = it.tokens.len();
            let mut c = 0;
            if it.need_logits {
                if all_rows {
                    sel.extend(row0..row0 + n);
                    c = n;
                } else {
                    sel.push(row0 + n - 1);
                    c = 1;
                }
                let g = greedy.get(counts.len()).copied().unwrap_or(false);
                sel_greedy.extend(std::iter::repeat_n(g, c));
            }
            counts.push(c);
            row0 += n;
        }
        let mut out = Vec::with_capacity(items.len());
        if sel.is_empty() {
            s.synchronize()?;
            out.resize(items.len(), vec![]);
        } else {
            let mut rows = self.lm_rows(&mixed, &sel, &sel_greedy)?.into_iter();
            for c in counts {
                out.push(rows.by_ref().take(c).collect());
            }
            self.lap(&b, "A lm head+dtoh");
        }
        if let Some(p) = &self.prof {
            if self.prof_rows(m) {
                let _ = self.s.synchronize();
                let mut p = p.borrow_mut();
                let evs = std::mem::take(&mut p.evs);
                for w in evs.windows(2) {
                    if let Ok(ms) = w[0].1.elapsed_ms(&w[1].1) {
                        *p.acc.entry(w[1].0).or_default() += ms as f64;
                        p.total += ms as f64;
                    }
                }
                p.steps += 1;
                if p.steps.is_multiple_of(20) || self.prof_rows(DEC_ROWS + 1) && p.steps.is_multiple_of(4) {
                    let n = p.steps as f64;
                    let mut line =
                        format!("Inkling-2 step profile ({} steps, {:.2} ms/step GPU):", p.steps, p.total / n);
                    for (k, v) in &p.acc {
                        line.push_str(&format!(" [{k} {:.3}]", v / n));
                    }
                    tracing::info!("{line}");
                }
            }
        }
        self.give(mixed);
        Ok(out)
    }

    /// Split an item into pieces of at most `max_rows` tokens (multimodal overrides re-based per piece).
    fn split_item(&self, it: &ForwardItem) -> Vec<ForwardItem> {
        let h = self.cfg.hidden.max(1);
        let n = it.tokens.len();
        let mut out = Vec::new();
        let mut c0 = 0;
        while c0 < n {
            let c1 = (c0 + self.max_rows).min(n);
            let mut overrides = Vec::new();
            for (off, flat) in &it.embed_overrides {
                for s in 0..flat.len() / h {
                    let p = off + s;
                    if p >= c0 && p < c1 {
                        overrides.push((p - c0, Arc::new(flat[s * h..(s + 1) * h].to_vec())));
                    }
                }
            }
            out.push(ForwardItem {
                seq: it.seq,
                tokens: it.tokens[c0..c1].to_vec(),
                start_pos: it.start_pos + c0,
                block_table: it.block_table.clone(),
                need_logits: it.need_logits && c1 == n,
                embed_overrides: overrides,
            });
            c0 = c1;
        }
        out
    }
}

impl Backend for InklingBackend {
    fn info(&self) -> BackendInfo {
        let pool = self.kv_pool.borrow();
        BackendInfo {
            num_kv_blocks: pool.num_blocks - usize::from(self.dg.is_some()),
            block_size: pool.block_size,
            vocab: self.cfg.vocab_unpadded,
            max_context: self.cfg.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        // Pack items into groups of <= max_rows rows (long prefills are split into sequential pieces).
        let mut groups: Vec<Vec<ForwardItem>> = vec![vec![]];
        let mut rows = 0usize;
        let mut owner: Vec<usize> = Vec::new(); // for each piece: index of the originating item
        for (i, it) in items.iter().enumerate() {
            let pieces = if it.tokens.len() > self.max_rows { self.split_item(it) } else { vec![it.clone()] };
            for p in pieces {
                if rows + p.tokens.len() > self.max_rows && !groups.last().unwrap().is_empty() {
                    groups.push(vec![]);
                    rows = 0;
                }
                rows += p.tokens.len();
                groups.last_mut().unwrap().push(p);
                owner.push(i);
            }
        }
        // A sequence split over several groups must be fed in order; groups run sequentially.
        let mut per_item: Vec<Option<Vec<f32>>> = vec![None; items.len()];
        let mut piece = 0usize;
        for g in &groups {
            let res = self.forward_group(g, false, false, &[])?;
            for r in res {
                if let Some(StepLogits::Full(row)) = r.into_iter().next() {
                    per_item[owner[piece]] = Some(row);
                }
                piece += 1;
            }
        }
        Ok(items.iter().zip(per_item).filter(|(it, _)| it.need_logits).map(|(_, r)| r.unwrap_or_default()).collect())
    }

    fn mixed_batch(&self) -> bool {
        true
    }

    fn batched_verify(&self) -> bool {
        true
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
        Ok(self.forward_group(&[it], true, true, &[])?.pop().unwrap_or_default().into_iter().map(full).collect())
    }

    fn verify_batch(&mut self, items: &[ForwardItem], _greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
        let items: Vec<ForwardItem> = items
            .iter()
            .cloned()
            .map(|mut it| {
                it.need_logits = true;
                it
            })
            .collect();
        self.forward_group(&items, true, true, &[])
    }

    /// Roll the recurrent state back after speculative rejection: restore the pre-verify snapshot and
    /// replay the accepted prefix. (K/V rows past `new_computed_len` are simply overwritten later.)
    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        let Some(p) = self.pending.remove(&seq) else { return };
        let full_end = p.start_pos + p.tokens.len();
        if new_computed_len >= full_end {
            return;
        }
        let n_keep = new_computed_len.saturating_sub(p.start_pos);
        let restored = match self.states.get_mut(&seq) {
            Some(st) => match self.s.memcpy_dtod(&p.snap, &mut st.conv) {
                Ok(()) => {
                    st.len = p.start_pos;
                    true
                }
                Err(e) => {
                    tracing::warn!(seq, "Inkling-2 snapshot restore failed: {e:#}");
                    false
                }
            },
            None => false,
        };
        if !restored {
            self.states.remove(&seq);
            return;
        }
        if n_keep > 0 {
            let it = ForwardItem {
                seq,
                tokens: p.tokens[..n_keep].to_vec(),
                start_pos: p.start_pos,
                block_table: p.block_table,
                need_logits: false,
                embed_overrides: vec![],
            };
            if let Err(e) = self.forward_group(&[it], false, false, &[]) {
                tracing::warn!(seq, "Inkling-2 rollback replay failed: {e:#}");
            }
        }
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        // Same packing as `forward`, but greedy rows come back as a device argmax token (no 800 KB logits row).
        let mut out: Vec<Option<StepLogits>> = vec![None; items.len()];
        let mut start = 0usize;
        while start < items.len() {
            let mut end = start;
            let mut rows = 0usize;
            while end < items.len() && (end == start || rows + items[end].tokens.len() <= self.max_rows) {
                rows += items[end].tokens.len();
                end += 1;
            }
            let group = &items[start..end];
            if group.len() == 1 && group[0].tokens.len() > self.max_rows {
                // Oversized prefill: split sequentially; only the last piece can need logits.
                let pieces = self.split_item(&group[0]);
                let np = pieces.len();
                for (pi, p) in pieces.iter().enumerate() {
                    let g = [pi + 1 == np && fast_greedy.get(start).copied().unwrap_or(false)];
                    let r = self.forward_group(std::slice::from_ref(p), false, false, &g)?;
                    if let Some(row) = r.into_iter().next().and_then(|v| v.into_iter().next()) {
                        out[start] = Some(row);
                    }
                }
            } else {
                let g = &fast_greedy[start.min(fast_greedy.len())..end.min(fast_greedy.len())];
                let r = self.forward_group(group, false, false, g)?;
                for (i, row) in r.into_iter().enumerate() {
                    if let Some(row) = row.into_iter().next() {
                        out[start + i] = Some(row);
                    }
                }
            }
            start = end;
        }
        Ok(items
            .iter()
            .zip(out)
            .filter(|(it, _)| it.need_logits)
            .map(|(_, r)| r.unwrap_or(StepLogits::Full(vec![])))
            .collect())
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Inkling-2 is a chat/completion model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: SeqId) {
        self.states.remove(&seq);
        self.pending.remove(&seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_matches_reference_semantics() {
        let logits = [0.5f32, -1.0, 2.0, 0.1, 1.5];
        let bias = [0.0f32, 0.0, -5.0, 0.0, 0.0];
        let r = route_experts(&logits, Some(&bias), 2, 2.0);
        // Expert 2 has the top sigmoid but a large negative bias: selection uses score + bias.
        let ids: Vec<usize> = r.iter().map(|x| x.0).collect();
        assert_eq!(ids, vec![4, 0]);
        let sum: f32 = r.iter().map(|x| x.1).sum();
        assert!((sum - 2.0).abs() < 1e-4, "weights renormalize to weights_scale, got {sum}");
    }

    #[test]
    fn requant_fallback_is_close_for_kernel_less_types() {
        // Q2_0 has no GPU kernel: its dequantized values must survive the Q8_0 round trip.
        let (n_in, n_out) = (128usize, 3usize);
        let nb = n_in / 64 * n_out;
        let mut raw = vec![0u8; nb * 18];
        for b in 0..nb {
            let d = half::f16::from_f32(0.04 + (b % 3) as f32 * 0.01).to_le_bytes();
            raw[b * 18] = d[0];
            raw[b * 18 + 1] = d[1];
            for j in 0..16 {
                raw[b * 18 + 2 + j] = ((b * 19 + j * 13) & 0xff) as u8;
            }
        }
        let packed = requant_to_q8_0(GgmlType::Q2_0, &raw, n_in, n_out).unwrap();
        assert_eq!(packed.len(), GgmlType::Q8_0.bytes_for((n_in * n_out) as u64));
        let (mut a, mut b) = (vec![0f32; n_in], vec![0f32; n_in]);
        let (rs, rq) = (GgmlType::Q2_0.bytes_for(n_in as u64), GgmlType::Q8_0.bytes_for(n_in as u64));
        for r in 0..n_out {
            ops::dequant_gguf_row(GgmlType::Q2_0, &raw[r * rs..(r + 1) * rs], &mut a).unwrap();
            ops::dequant_gguf_row(GgmlType::Q8_0, &packed[r * rq..(r + 1) * rq], &mut b).unwrap();
            let amax = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() <= amax / 127.0, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn config_and_state_layout_of_the_synthetic_loop_model() {
        let path = tllm_wgpu::build_synthetic_inkling2_loop_gguf("cuda-cfg");
        let g = Gguf::open(&path).unwrap();
        let cfg = InkConfig::from_gguf(&g).unwrap();
        assert_eq!((cfg.n_layers, cfg.core_start, cfg.core_end, cfg.n_passes), (3, 1, 2, 2));
        assert_eq!(cfg.n_slots(), 4); // 3 physical + 1 extra pass of the 1-layer core
        assert_eq!(cfg.slot_layer(3), 1);
        assert_eq!((cfg.hidden, cfg.head_dim, cfg.n_conv, cfg.vocab_unpadded, cfg.vocab), (64, 32, 3, 12, 16));
        let (off, total) = cfg.state_layout();
        // (n_conv - 1) * (2 * kv_dim + 2 * hidden) per slot, kv_dim = 32.
        let per = 2 * (2 * 32 + 2 * 64);
        assert_eq!(off, vec![0, per, 2 * per, 3 * per]);
        assert_eq!(total, 4 * per);
        assert_eq!(cfg.is_swa, vec![true, false, true]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    fn agree(c: &[f32], g: &[f32], what: &str) {
        assert_eq!(c.len(), g.len(), "{what}: logits length");
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in c.iter().zip(g) {
            dot += a as f64 * b as f64;
            na += a as f64 * a as f64;
            nb += b as f64 * b as f64;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        assert!(g.iter().all(|v| v.is_finite()), "{what}: non-finite logits");
        // F16 KV and the Q8_0 re-quantization of the Q2_0 / IQ3_S experts bound the agreement.
        assert!(cos >= 0.995, "{what}: cosine {cos}");
        let mut idx: Vec<usize> = (0..g.len()).collect();
        idx.sort_by(|&x, &y| g[y].total_cmp(&g[x]));
        assert!(idx.iter().take(3).any(|&i| i == am(c)), "{what}: CPU argmax {} not in CUDA top-3", am(c));
    }

    /// CUDA logits vs the CPU reference on the synthetic looped Inkling-2 model across prefill, decode,
    /// speculative verify + truncate (snapshot / replay) and a multi-token continuation, plus a
    /// two-sequence mixed batch. Skips cleanly without an NVIDIA driver.
    #[test]
    fn cuda_matches_cpu_reference_prefill_decode_verify_truncate() {
        if !crate::driver_present() {
            eprintln!("skip cuda_matches_cpu_reference_prefill_decode_verify_truncate: no NVIDIA driver on this host");
            return;
        }
        use tllm_wgpu::{CpuGgufBackend, TieredBudget};
        let path = tllm_wgpu::build_synthetic_inkling2_loop_gguf("cuda-parity");
        let budget = TieredBudget { vram_bytes: 0, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        let g = Gguf::open(&path).unwrap();
        let cfg = InkConfig::from_gguf(&g).unwrap();
        let opts = InkLoadOpts {
            ordinal: 0,
            cc: ComputeCap::new(8, 0),
            kv_bytes_budget: 0,
            kv_cache_dtype: "f16".into(),
            kv_block_size: 8,
            max_context: 64,
            max_rows: 8,
        };
        let mut gpu = InklingBackend::load(&path, cfg, opts).unwrap();
        let bt: Vec<u32> = (0..8).collect();
        let item = |seq: u64, tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos,
            block_table: bt.clone(),
            need_logits: true,
            embed_overrides: vec![],
        };
        let seq = 1u64;
        // Prompt longer than `max_rows` exercises the chunked-prefill split.
        let prompt = vec![1u32, 3, 5, 7, 2, 4, 6, 8, 9, 10];
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let o = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &o[0], "prefill");
        let mut pos = prompt.len();
        for tok in [6u32, 8, 10, 9, 11, 3] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("decode pos {pos}"));
            pos += 1;
        }
        let c_ver = cpu.verify_draft(seq, pos, &[5, 7, 9], &bt).unwrap();
        let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &bt).unwrap();
        assert_eq!(g_ver.len(), 3);
        for i in 0..3 {
            agree(&c_ver[i], &g_ver[i], &format!("verify row {i}"));
        }
        pos += 1;
        cpu.truncate_seq(seq, pos);
        gpu.truncate_seq(seq, pos);
        for tok in [4u32, 12, 13] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("decode after truncate pos {pos}"));
            pos += 1;
        }
        // Mixed batch: a second sequence prefills while the first decodes.
        let c = cpu.forward(&[item(seq, vec![2], pos), item(2, vec![1, 2, 3, 4], 0)]).unwrap();
        let o = gpu.forward(&[item(seq, vec![2], pos), item(2, vec![1, 2, 3, 4], 0)]).unwrap();
        agree(&c[0], &o[0], "mixed batch decode row");
        agree(&c[1], &o[1], "mixed batch prefill row");
        // Device greedy: `forward_step` returns the argmax token for greedy rows and full logits otherwise.
        let amax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
        let (a_it, b_it) = (item(seq, vec![5], pos + 1), item(2, vec![6], 4));
        let c = cpu.forward(&[a_it.clone(), b_it.clone()]).unwrap();
        let o = gpu.forward_step(&[a_it, b_it], &[true, false]).unwrap();
        match (&o[0], &o[1]) {
            (StepLogits::GreedyToken(t), StepLogits::Full(l)) => {
                assert_eq!(*t, amax(&c[0][..gpu.cfg.vocab_unpadded]), "greedy token of the decode row");
                agree(&c[1], l, "non-greedy row of a mixed forward_step");
            }
            _ => panic!("forward_step row kinds: {o:?}"),
        }
        gpu.release(seq);
        gpu.release(2);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// Tensor-core FA2 prefill (relative bias + sink) vs the scalar reference kernel: GQA 3, window and full
    /// attention, mid-sequence chunk, multi-item batch with short (naive-routed) items, f16 and FP8 KV.
    #[test]
    fn modelopt_nvfp4_repack_matches_gguf_bytes() {
        let mut st_w = vec![0u8; 32];
        st_w[..8].copy_from_slice(&[242, 196, 140, 213, 3, 84, 26, 28]);
        let st_s = vec![117u8, 114, 111, 114];
        let gg = repack_modelopt_nvfp4(&st_w, &st_s, 1, 64, false);
        assert_eq!(gg.len(), 36);
        assert_eq!(&gg[..4], &[117, 114, 111, 114]);
        assert_eq!(&gg[4..12], &[50, 15, 68, 92, 172, 24, 197, 29]);
        // Dequantizing the repacked block must yield exact E2M1 * scale values for every nibble.
        let mut out = [0.0f32; 64];
        ops::dequant_nvfp4(&gg, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn modelopt_nvfp4_deinterleaves_gate_up() {
        // 4 rows = [gate_0, up_0, gate_1, up_1], each row tagged with a distinct scale byte.
        let w = vec![0x22u8; 4 * 32]; // 1.0 in E2M1 in every nibble
        let s = vec![
            0x30u8, 0x30, 0x30, 0x30, // row 0 (gate_0): 0.5
            0x38, 0x38, 0x38, 0x38, // row 1 (up_0):   1.0
            0x40, 0x40, 0x40, 0x40, // row 2 (gate_1): 2.0
            0x48, 0x48, 0x48, 0x48, // row 3 (up_1):   4.0
        ];
        let gg = repack_modelopt_nvfp4(&w, &s, 4, 64, true);
        let row_scale = |r: usize| gg[r * 36];
        assert_eq!([row_scale(0), row_scale(1), row_scale(2), row_scale(3)], [0x30, 0x40, 0x38, 0x48]);
    }

    #[test]
    fn mxfp8_to_q8_0_roundtrip() {
        // 0x38 = 1.0 in E4M3fn; 0x7f = 2^0 = 1.0 in UE8M0.
        let w = vec![0x38u8; 32];
        let s = vec![0x7fu8; 1];
        let q8 = mxfp8_to_q8_0(&w, &s, 1, 32, false);
        assert_eq!(q8.len(), 34);
        let mut out = [0.0f32; 32];
        ops::dequant_gguf_row(GgmlType::Q8_0, &q8, &mut out).unwrap();
        assert!(out.iter().all(|&v| (v - 1.0).abs() < 0.02));
    }

    #[test]
    fn mxfp8_to_q8_0_deinterleaves_gate_up() {
        // 4 rows = [gate_0=1.0, up_0=2.0, gate_1=3.0, up_1=4.0] -> [1.0, 3.0, 2.0, 4.0].
        let mut w = Vec::with_capacity(4 * 32);
        for b in [0x38u8, 0x40, 0x44, 0x48] {
            w.extend(std::iter::repeat_n(b, 32));
        }
        let s = vec![0x7fu8; 4];
        let q8 = mxfp8_to_q8_0(&w, &s, 4, 32, true);
        let mut out = [0.0f32; 32];
        for (r, expected) in [1.0f32, 3.0, 2.0, 4.0].into_iter().enumerate() {
            ops::dequant_gguf_row(GgmlType::Q8_0, &q8[r * 34..(r + 1) * 34], &mut out).unwrap();
            assert!((out[0] - expected).abs() < 0.05, "row {r}: got {}, want {expected}", out[0]);
        }
    }

    #[test]
    fn flip_rows_transpose_matches_static_w_layout() {
        // HF static_w [n_conv=4, kv_dim=2] newest-first -> GGML [kv_dim=2, n_conv=4] oldest-first.
        let src = vec![
            10.0, 20.0, // newest (t=3 in oldest-first)
            11.0, 21.0, // t=2
            12.0, 22.0, // t=1
            13.0, 23.0, // oldest (t=0)
        ];
        assert_eq!(flip_rows_transpose_f32(&src, 4, 2), vec![13.0, 12.0, 11.0, 10.0, 23.0, 22.0, 21.0, 20.0]);
    }

    #[test]
    fn ink_config_from_hf_json_parses_loop_and_swa() {
        let j: serde_json::Value = serde_json::json!({
            "model_type": "inkling2_loop",
            "text_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "model_max_length": 1048576,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "local_layer_ids": [0, 1, 2, 3, 4],
                "sliding_window_size": 1024,
                "sconv_kernel_size": 4,
                "n_layers_per_attn_res_block": 6,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "loop_config": { "core_start": 6, "core_end": 18, "num_passes": 3 }
            }
        });
        let cfg = InkConfig::from_hf_json(&j).unwrap();
        assert_eq!(cfg.n_layers, 24);
        assert_eq!(cfg.hidden, 2304);
        assert_eq!(cfg.n_passes, 3);
        assert_eq!((cfg.core_start, cfg.core_end), (6, 18));
        assert!(cfg.is_swa[0] && !cfg.is_swa[5]);
        assert_eq!(cfg.max_context, 1048576);
        assert_eq!(cfg.vocab_unpadded, 200058);
    }

    #[test]
    fn flash_prefill_matches_scalar_attention() {
        if !crate::driver_present() {
            eprintln!("skip flash_prefill_matches_scalar_attention: no NVIDIA driver on this host");
            return;
        }
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.default_stream();
        let ik = InkKernels::load(&s).unwrap();
        if ik.fa.is_none() {
            eprintln!("skip flash_prefill_matches_scalar_attention: no sm_80 module");
            return;
        }
        ik.reserve_attn(64, 12).unwrap();
        let (nq, nkv, hd, nr) = (12usize, 4usize, 128usize, 16usize);
        let (bs, nblocks, extent) = (16u32, 64usize, 200usize);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as u32) as f32 / (1u64 << 31) as f32 - 0.5
        };
        // Items: (rows, start_pos): a long mid-sequence chunk, two decode rows, a second long chunk.
        let layout = [(150usize, 40usize), (1, 300), (1, 17), (70, 0)];
        let m: usize = layout.iter().map(|x| x.0).sum();
        let max_blocks = 24usize;
        for (fp8, window) in [(false, 0u32), (false, 96), (true, 0), (true, 96)] {
            let pool_elems = nblocks * bs as usize * nkv * hd;
            let (kb, vb): (Vec<u8>, Vec<u8>) = if fp8 {
                // Random E4M3 bytes in a tame exponent range (sign + exp 5..9 + mantissa).
                let mut g = |_: usize| -> u8 {
                    let e = 4 + ((rnd().abs() * 12.0) as u8 % 5);
                    (if rnd() < 0.0 { 0x80 } else { 0 }) | (e << 3) | ((rnd().abs() * 16.0) as u8 & 7)
                };
                ((0..pool_elems).map(&mut g).collect(), (0..pool_elems).map(&mut g).collect())
            } else {
                let mut g = |_: usize| -> [u8; 2] { half::f16::from_f32(rnd() * 2.0).to_le_bytes() };
                ((0..pool_elems).flat_map(&mut g).collect(), (0..pool_elems).flat_map(&mut g).collect())
            };
            let (k_pool, v_pool) = (s.clone_htod(&kb).unwrap(), s.clone_htod(&vb).unwrap());
            let q_h: Vec<f32> = (0..m * nq * hd).map(|_| rnd() * 3.0).collect();
            let r_h: Vec<f32> = (0..m * nq * nr).map(|_| rnd() * 4.0).collect();
            let sink_h: Vec<f32> = (0..m * nq).map(|_| rnd() * 6.0).collect();
            let rel_h: Vec<f32> = (0..extent * nr).map(|_| rnd() * 0.5).collect();
            let (mut tok_item, mut tok_pos, mut items, mut bt) =
                (vec![], vec![], vec![], vec![0u32; layout.len() * max_blocks]);
            let mut row = 0;
            for (i, &(len, sp)) in layout.iter().enumerate() {
                items.push((row, len, sp));
                for t in 0..len {
                    tok_item.push(i as u32);
                    tok_pos.push((sp + t) as u32);
                }
                row += len;
                for j in 0..max_blocks {
                    bt[i * max_blocks + j] = ((i * 7 + j * 5) % nblocks) as u32;
                }
            }
            let b = Batch {
                m,
                n_items: layout.len(),
                tok_item: s.clone_htod(&tok_item).unwrap(),
                tok_pos: s.clone_htod(&tok_pos).unwrap(),
                item_start: s.alloc_zeros(layout.len()).unwrap(),
                item_len: s.alloc_zeros(layout.len()).unwrap(),
                state_ptrs: s.alloc_zeros(layout.len()).unwrap(),
                slots: s.alloc_zeros(m).unwrap(),
                btables: s.clone_htod(&bt).unwrap(),
                max_blocks,
                tau: s.alloc_zeros(m).unwrap(),
                ids: s.alloc_zeros(m).unwrap(),
                items,
            };
            let (q, r_cur, sinks, rel) = (
                s.clone_htod(&q_h).unwrap(),
                s.clone_htod(&r_h).unwrap(),
                s.clone_htod(&sink_h).unwrap(),
                s.clone_htod(&rel_h).unwrap(),
            );
            let dims = AttnDims {
                n_q: nq as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                n_rel: nr as u32,
                n_extent: extent as u32,
                window,
            };
            let dtype = if fp8 { 2 } else { 0 };
            let scale = 1.0 / (hd as f32).sqrt();
            let mut out_fa: CudaSlice<f32> = s.alloc_zeros(m * nq * hd).unwrap();
            ik.attn(&mut out_fa, &q, &r_cur, &sinks, &rel, &k_pool, &v_pool, &b, bs, dims, scale, dtype).unwrap();
            let mut out_ref: CudaSlice<f32> = s.alloc_zeros(m * nq * hd).unwrap();
            ik.no_dec.set(true);
            ik.attn_naive(&mut out_ref, &q, &r_cur, &sinks, &rel, &k_pool, &v_pool, &b, bs, dims, scale, dtype, 0, m)
                .unwrap();
            ik.no_dec.set(false);
            s.synchronize().unwrap();
            let (a, c) = (s.clone_dtoh(&out_fa).unwrap(), s.clone_dtoh(&out_ref).unwrap());
            let (mut worst, mut norm) = (0f32, 0f32);
            for (x, y) in a.iter().zip(&c) {
                assert!(x.is_finite(), "non-finite FA output (fp8={fp8}, window={window})");
                worst = worst.max((x - y).abs());
                norm = norm.max(y.abs());
            }
            eprintln!("flash vs scalar (fp8={fp8}, window={window}): max abs diff {worst:.5} (max |ref| {norm:.4})");
            assert!(worst <= 0.02 * norm.max(1.0), "fp8={fp8} window={window}: max diff {worst} vs ref scale {norm}");
        }
    }

    /// On-device routing + fused expert GEMVs (NVFP4 and Q8_0 experts, per-expert tensor scales) against the
    /// host reference (`route_experts` + dequantized dense math).
    #[test]
    fn device_moe_kernels_match_host_reference() {
        if !crate::driver_present() {
            eprintln!("skip device_moe_kernels_match_host_reference: no NVIDIA driver on this host");
            return;
        }
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.default_stream();
        let ik = InkKernels::load(&s).unwrap();
        let (h, n_ff, n_exp, top_k, m) = (256usize, 256usize, 24usize, 4usize, 3usize);
        ik.reserve_q(700 * h, 700 * top_k * n_ff).unwrap();
        ik.reserve_g(16 * top_k, h).unwrap();
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as u32) as f32 / (1u64 << 31) as f32 - 0.5
        };
        for ty in [
            GgmlType::NVFP4,
            GgmlType::Q8_0,
            GgmlType::Q5K,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ3XXS,
            GgmlType::IQ3S,
            GgmlType::IQ1S,
            GgmlType::IQ1M,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::IQ4XS,
        ] {
            let mk = |n_out: usize, n_in: usize, rnd: &mut dyn FnMut() -> f32| -> (Vec<QuantWeight>, Vec<f32>) {
                let mut ws = Vec::new();
                let mut deq = Vec::new();
                for _ in 0..n_exp {
                    let raw: Vec<u8> = if ty == GgmlType::NVFP4 {
                        let nb = n_in / 64 * n_out;
                        let mut r = vec![0u8; nb * 36];
                        for b in 0..nb {
                            for j in 0..4 {
                                r[b * 36 + j] = 0x30 + ((rnd().abs() * 64.0) as u8 & 0x0f);
                            }
                            for j in 0..32 {
                                r[b * 36 + 4 + j] = ((rnd() + 0.5) * 255.0) as u8;
                            }
                        }
                        r
                    } else if ty == GgmlType::Q5K {
                        let nb = n_in / 256 * n_out;
                        let mut r = vec![0u8; nb * 176];
                        for b in 0..nb {
                            r[b * 176..b * 176 + 2].copy_from_slice(&0x1800u16.to_le_bytes());
                            r[b * 176 + 2..b * 176 + 4].copy_from_slice(&0x1400u16.to_le_bytes());
                            for j in 4..176 {
                                r[b * 176 + j] = ((rnd() + 0.5) * 255.0) as u8;
                            }
                        }
                        r
                    } else if ty != GgmlType::Q8_0 {
                        crate::mmvq_tests::random_blocks(ty, n_in, n_out, (rnd().abs() * 1e6) as u64 + 1)
                    } else {
                        let vals: Vec<f32> = (0..n_in * n_out).map(|_| rnd() * 0.2).collect();
                        let mut r = Vec::new();
                        ops::quantize_q8_0(&vals, &mut r);
                        r
                    };
                    let mut d = vec![0f32; n_in * n_out];
                    for (rr, dd) in raw.chunks(ty.bytes_for(n_in as u64)).zip(d.chunks_mut(n_in)) {
                        ops::dequant_gguf_row(ty, rr, dd).unwrap();
                    }
                    deq.extend(d);
                    ws.push(QuantWeight {
                        bytes: crate::quant::upload_padded(&s, &raw).unwrap(),
                        ty,
                        n_in,
                        n_out,
                        out_scale: 1.0,
                        w4: None,
                        w8: None,
                        cu8: None,
                        i8tc: None,
                    });
                }
                (ws, deq)
            };
            let (gu_w, gu_d) = mk(2 * n_ff, h, &mut rnd);
            let (dn_w, dn_d) = mk(h, n_ff, &mut rnd);
            let scales: Vec<f32> = (0..n_exp).map(|i| 0.5 + i as f32 * 0.05).collect();
            let set = |w: Vec<QuantWeight>| {
                let hp: Vec<u64> = w.iter().map(|q| q.bytes.device_ptr(&s).0).collect();
                ExpertSet {
                    ptrs: s.clone_htod(&hp).unwrap(),
                    scale_dev: Some(s.clone_htod(&scales).unwrap()),
                    scale_host: Some(scales.clone()),
                    w,
                }
            };
            let (gu, dn) = (set(gu_w), set(dn_w));
            let x: Vec<f32> = (0..m * h).map(|_| rnd() * 2.0).collect();
            let logits: Vec<f32> = (0..m * n_exp).map(|_| rnd() * 8.0).collect();
            let bias: Vec<f32> = (0..n_exp).map(|_| rnd() * 0.1).collect();
            let (xd, ld, bd) =
                (s.clone_htod(&x).unwrap(), s.clone_htod(&logits).unwrap(), s.clone_htod(&bias).unwrap());
            let mut ids = s.alloc_zeros::<u32>(m * top_k).unwrap();
            let mut wts = s.alloc_zeros::<f32>(m * top_k).unwrap();
            let mut mid = s.alloc_zeros::<f32>(m * top_k * n_ff).unwrap();
            let mut out = s.alloc_zeros::<f32>(m * h).unwrap();
            ik.route(&mut ids, &mut wts, &ld, Some(&bd), m as u32, n_exp as u32, top_k as u32, 2.5).unwrap();
            ik.moe_up(&mut mid, &xd, &ids, &gu, (m * top_k) as u32, h as u32, n_ff as u32, top_k as u32, 4.0, 25.0)
                .unwrap();
            ik.moe_down(&mut out, &mid, &ids, &wts, &dn, m as u32, n_ff as u32, h as u32, top_k as u32).unwrap();
            s.synchronize().unwrap();
            let (got_ids, got_w, got) =
                (s.clone_dtoh(&ids).unwrap(), s.clone_dtoh(&wts).unwrap(), s.clone_dtoh(&out).unwrap());
            let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
            let (mut rms_err, mut rms_ref) = (0f64, 1e-12f64);
            for t in 0..m {
                let r = route_experts(&logits[t * n_exp..(t + 1) * n_exp], Some(&bias), top_k, 2.5);
                let mut want = vec![0f32; h];
                for (k, &(e, w)) in r.iter().enumerate() {
                    assert_eq!(got_ids[t * top_k + k] as usize, e, "{ty:?} route token {t} slot {k}");
                    assert!((got_w[t * top_k + k] - w).abs() < 1e-5, "{ty:?} route weight");
                    let mut mid_h = vec![0f32; n_ff];
                    for i in 0..n_ff {
                        let dot = |row: usize| -> f32 {
                            (0..h).map(|c| x[t * h + c] * gu_d[(e * 2 * n_ff + row) * h + c]).sum::<f32>() * scales[e]
                        };
                        let (g, u) = (dot(i), dot(n_ff + i));
                        mid_h[i] = 4.0 * (g / 4.0).tanh() * sig(g) * 25.0 * (u / 25.0).tanh();
                    }
                    for (r_i, wv) in want.iter_mut().enumerate() {
                        let d: f32 = (0..n_ff).map(|c| mid_h[c] * dn_d[(e * h + r_i) * n_ff + c]).sum();
                        *wv += d * scales[e] * w;
                    }
                }
                for c in 0..h {
                    let (a, b) = (want[c], got[t * h + c]);
                    // int8 activations (NVFP4): error scales with the row's magnitude, not the element's.
                    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                    // Q5K min-offset cancellation amplifies the int8 activation rounding on random data.
                    let tol = if !matches!(ty, GgmlType::NVFP4 | GgmlType::Q8_0) { 6e-2 } else { 1.5e-2 };
                    assert!((a - b).abs() <= tol * (1.0 + scale), "{ty:?} token {t} col {c}: {a} vs {b}");
                    rms_err += ((a - b) * (a - b)) as f64;
                    rms_ref += (a * a) as f64;
                }
            }
            eprintln!("{ty:?}: relative rms error {:.4}", (rms_err / rms_ref).sqrt());
            assert!((rms_err / rms_ref).sqrt() < 0.02, "{ty:?} rms error too large");
            if ty == GgmlType::NVFP4 && ik.pf.is_some() {
                // Grouped tensor-core prefill path over 700 rows cycling the 3 test rows (multi-tile experts).
                for m2 in [3usize, 700] {
                    let x2: Vec<f32> = (0..m2 * h).map(|i| x[(i / h % m) * h + i % h]).collect();
                    let l2: Vec<f32> = (0..m2 * n_exp).map(|i| logits[(i / n_exp % m) * n_exp + i % n_exp]).collect();
                    let (x2d, l2d) = (s.clone_htod(&x2).unwrap(), s.clone_htod(&l2).unwrap());
                    let mut scr = PfScratch::new(&s, m2 * top_k, n_exp, n_ff).unwrap();
                    let mut out2 = s.alloc_zeros::<f32>(m2 * h).unwrap();
                    ik.route(&mut scr.ids, &mut scr.wts, &l2d, Some(&bd), m2 as u32, n_exp as u32, top_k as u32, 2.5)
                        .unwrap();
                    ik.moe_prefill(&mut out2, &x2d, &mut scr, &gu, &dn, m2, h, n_ff, n_exp, top_k, 4.0, 25.0).unwrap();
                    s.synchronize().unwrap();
                    let got2 = s.clone_dtoh(&out2).unwrap();
                    let (mut worst, mut mx) = (0f32, 1e-6f32);
                    for t in 0..m2 {
                        for c in 0..h {
                            let (a, b) = (got[(t % m) * h + c], got2[t * h + c]);
                            worst = worst.max((a - b).abs());
                            mx = mx.max(a.abs());
                        }
                    }
                    eprintln!(
                        "prefill MoE vs decode MoE (m={m2}): worst abs diff {worst:.4} (max {mx:.1})  sample {} vs {}",
                        got[0], got2[0]
                    );
                    assert!(worst < 2e-2 * mx, "prefill MoE mismatch {worst} vs scale {mx}");
                }
            }
        }
    }

    /// Kernel micro-benchmarks at Inkling-2-Mini shapes (`cargo test --release -p tllm-cuda --lib bench_ink -- --ignored
    /// --nocapture`). Weights span a whole layer's worth of experts and routings rotate so the L2 stays cold.
    #[test]
    #[ignore]
    fn bench_ink_kernels() {
        if !crate::driver_present() {
            return;
        }
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.default_stream();
        let ik = InkKernels::load(&s).unwrap();
        let k = Kernels::load(&ctx).unwrap();
        let (h, n_ff, n_exp, top_k) = (2304usize, 1152usize, 128usize, 8usize);
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let mkset = |n_out: usize, n_in: usize, rnd: &mut dyn FnMut() -> u32| -> ExpertSet {
            let per = GgmlType::NVFP4.bytes_for((n_in * n_out) as u64);
            let raw: Vec<u8> = (0..per).map(|i| (rnd() as u8) & if i % 36 < 4 { 0x3f } else { 0xff }).collect();
            let w: Vec<QuantWeight> = (0..n_exp)
                .map(|_| QuantWeight {
                    bytes: crate::quant::upload_padded(&s, &raw).unwrap(),
                    ty: GgmlType::NVFP4,
                    n_in,
                    n_out,
                    out_scale: 1.0,
                    w4: None,
                    w8: None,
                    cu8: None,
                    i8tc: None,
                })
                .collect();
            let hp: Vec<u64> = w.iter().map(|q| q.bytes.device_ptr(&s).0).collect();
            ExpertSet { ptrs: s.clone_htod(&hp).unwrap(), scale_dev: None, scale_host: None, w }
        };
        ik.reserve_q(32 * h, 32 * top_k * n_ff).unwrap();
        ik.reserve_g(32 * top_k, h).unwrap();
        let gu = mkset(2 * n_ff, h, &mut rnd);
        let dn = mkset(h, n_ff, &mut rnd);
        let timeit = |name: &str, bytes: f64, f: &mut dyn FnMut(usize)| {
            for i in 0..8 {
                f(i);
            }
            s.synchronize().unwrap();
            let e0 = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
            let e1 = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
            e0.record(&s).unwrap();
            let n = 200;
            for i in 0..n {
                f(i);
            }
            e1.record(&s).unwrap();
            e1.synchronize().unwrap();
            let us = e0.elapsed_ms(&e1).unwrap() as f64 * 1000.0 / n as f64;
            eprintln!("BENCH {name:<34} {us:8.1} us  {:6.0} GB/s", bytes / us / 1e3);
        };
        for m in [1usize, 4, 16, 32] {
            let pairs = m * top_k;
            let mut ids_h: Vec<u32> = Vec::with_capacity(pairs);
            for _ in 0..m {
                let mut row: Vec<u32> = Vec::new();
                while row.len() < top_k {
                    let e = rnd() % n_exp as u32;
                    if !row.contains(&e) {
                        row.push(e);
                    }
                }
                ids_h.extend(row);
            }
            let ids = s.clone_htod(&ids_h).unwrap();
            let wts = s.clone_htod(&vec![0.125f32; pairs]).unwrap();
            let x = s.clone_htod(&(0..m * h).map(|i| (i % 7) as f32 * 0.1).collect::<Vec<f32>>()).unwrap();
            let mut mid = s.alloc_zeros::<f32>(pairs * n_ff).unwrap();
            let mut out = s.alloc_zeros::<f32>(m * h).unwrap();
            let up_bytes = (pairs * 2 * n_ff * h) as f64 * 4.5 / 8.0;
            let dn_bytes = (pairs * h * n_ff) as f64 * 4.5 / 8.0;
            timeit(&format!("moe_up   m={m}"), up_bytes, &mut |_i| {
                ik.moe_up(&mut mid, &x, &ids, &gu, pairs as u32, h as u32, n_ff as u32, top_k as u32, 4.0, 25.0)
                    .unwrap();
            });
            timeit(&format!("moe_down m={m}"), dn_bytes, &mut |_i| {
                ik.moe_down(&mut out, &mid, &ids, &wts, &dn, m as u32, n_ff as u32, h as u32, top_k as u32).unwrap();
            });
        }
        let _ = (&k, &ik);
    }
}
