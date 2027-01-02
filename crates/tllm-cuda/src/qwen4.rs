//! Qwen4-35B-A3B (`qwen4exp`) CUDA backend.
//!
//! A port of llama.cpp's `qwen4exp.cpp` (ggml-org/llama.cpp#33626) and the HF `modeling_qwen4_moe.py` onto the
//! existing CUDA infrastructure:
//!
//! * 40 layers, 3 Gated-DeltaNet : 1 QSA sparse-attention, every layer a 256-expert top-8 softmax-routed MoE with one
//!   gated shared expert, wrapped in `hc = 4` hyper-connection residual streams (`[rows, hc, d]`);
//! * the n-gram PLE (layer index 1): a 160M-row hashed embedding table that stays in the (mmapped) GGUF on the host;
//!   the hash and the 16 row gathers per token run on the CPU, and only the `[rows, 2048]` result is uploaded;
//! * `token_embd` also stays on the host (one BF16 row gather per token);
//! * dense projections / LM head: [`QuantWeight`] (native GGUF types, `Q2_0` experts are read by the generic
//!   in-register dequant of the `q4_*` expert kernels);
//! * per-sequence state: GDN matrix state + conv history per linear layer, PLE conv history + token context, f16 KV
//!   cache, raw and pooled indexer keys per attention layer.
//!
//! The kernels live in `tllm-kernels/src/kernels/q4_k.rs`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{
    sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use tllm_core::device_sample::{DeviceSampling, SampleCandidates};
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits, StepOutput};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_core::ops;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::ptx::{parse_sample_row, Kernels, KERNELS_PTX, SAMPLE_OUT_STRIDE};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};
use crate::unified_moe::{PinnedPlane, SlotTracker, TieredSlotPolicy, UnifiedI8Matrix, UnifiedMoeLayer};

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Q4Config {
    pub hidden: usize,
    pub n_layers: usize,
    pub vocab: usize,
    pub eps: f32,
    pub hc: usize,
    pub hc_lr: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rot: usize,
    pub rope_theta: f64,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_ff_exp: usize,
    pub n_ff_shared: usize,
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_dim: usize,
    pub conv_k: usize,
    /// Per layer: true = Gated-DeltaNet, false = QSA attention.
    pub recurrent: Vec<bool>,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_budget: usize,
    pub idx_ratio: usize,
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_heads_per: usize,
    pub ple_conv_k: usize,
    pub ple_eos: u32,
    pub ple_image_tok: u32,
    pub ple_head_dim: usize,
    pub ple_mult: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    pub max_context: usize,
    pub has_mtp: bool,
}

impl Q4Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(
            matches!(arch, "qwen4exp" | "agnes_moe" | "agnes_pro"),
            "not a Qwen4/Agnes GGUF (architecture {arch:?})"
        );
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let need = |k: &str| u(k).with_context(|| format!("missing {arch}.{k}"));
        let arr_u64 = |k: &str| -> Vec<u64> {
            match g.arch_key(k) {
                Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
                _ => vec![],
            }
        };
        let block_count = need("block_count")? as usize;
        let nextn = u("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layers = block_count - nextn;
        let interval = u("full_attention_interval").unwrap_or(4) as usize;
        let recurrent: Vec<bool> = match g.arch_key("attention.recurrent_layers") {
            Some(Value::Array(a)) if a.len() >= n_layers => {
                a.iter().take(n_layers).map(|v| v.as_bool().unwrap_or(false)).collect()
            }
            _ => (0..n_layers).map(|i| (i + 1) % interval != 0).collect(),
        };
        let ratios = arr_u64("attention.compress_ratios");
        let idx_ratio = ratios.iter().copied().find(|&r| r > 0).unwrap_or(4) as usize;
        let ple_layers = arr_u64("ple.layers");
        ensure!(ple_layers.len() <= 1, "only one PLE layer is supported");
        let ngram = u("ple.ngram_size").unwrap_or(3) as usize;
        let heads_per = u("ple.heads_per_ngram").unwrap_or(8) as usize;
        let ple_heads = (ngram.max(1) - 1) * heads_per;
        let cfg = Self {
            hidden: need("embedding_length")? as usize,
            n_layers,
            vocab: g.tensor("token_embd.weight").map(|t| t.dims[1] as usize).context("no token_embd")?,
            eps: g.arch_key("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            hc: need("hyper_connection.count")? as usize,
            hc_lr: need("hyper_connection.low_rank")? as usize,
            n_heads: need("attention.head_count")? as usize,
            n_kv: need("attention.head_count_kv")? as usize,
            head_dim: need("attention.key_length")? as usize,
            rot: need("rope.dimension_count")? as usize,
            rope_theta: g.arch_key("rope.freq_base").and_then(Value::as_f64).unwrap_or(1e7),
            n_experts: need("expert_count")? as usize,
            top_k: need("expert_used_count")? as usize,
            n_ff_exp: need("expert_feed_forward_length")? as usize,
            n_ff_shared: need("expert_shared_feed_forward_length")? as usize,
            gdn_k_heads: need("ssm.group_count")? as usize,
            gdn_v_heads: need("ssm.time_step_rank")? as usize,
            gdn_dim: need("ssm.state_size")? as usize,
            conv_k: need("ssm.conv_kernel")? as usize,
            recurrent,
            idx_heads: need("attention.indexer.head_count")? as usize,
            idx_dim: need("attention.indexer.key_length")? as usize,
            idx_budget: need("attention.indexer.top_k")? as usize,
            idx_ratio,
            ple_layer: ple_layers.first().map(|&l| l as usize),
            ple_ngram: ngram,
            ple_heads_per: heads_per,
            ple_conv_k: u("ple.conv_kernel").unwrap_or(4) as usize,
            ple_eos: u("ple.eos_token_id").unwrap_or(0) as u32,
            ple_image_tok: u("ple.image_token_id").unwrap_or(0) as u32,
            ple_head_dim: u("embedding_length_per_layer_input").unwrap_or(128) as usize,
            ple_mult: arr_u64("ple.layer_multipliers"),
            ple_offsets: arr_u64("ple.head_offsets"),
            ple_vocab: arr_u64("ple.head_vocab_sizes"),
            max_context: u("context_length").unwrap_or(262144) as usize,
            has_mtp: nextn > 0 && g.has_tensor(&format!("blk.{n_layers}.nextn.eh_proj.weight")),
        };
        if cfg.ple_layer.is_some() {
            ensure!(
                cfg.ple_mult.len() >= ngram && cfg.ple_offsets.len() >= ple_heads && cfg.ple_vocab.len() >= ple_heads,
                "PLE hash metadata is incomplete"
            );
        }
        ensure!(cfg.head_dim == 256 && cfg.idx_dim == 128 && cfg.gdn_dim == 128, "unsupported Qwen4 head dims");
        ensure!(cfg.hc <= 8 && cfg.top_k <= 16 && cfg.n_experts <= 256, "unsupported Qwen4 routing dims");
        ensure!(
            cfg.top_k.is_multiple_of(2)
                && cfg.n_ff_exp.is_multiple_of(32)
                && cfg.hidden.is_multiple_of(256)
                && cfg.n_experts.is_multiple_of(4),
            "unsupported Qwen4 MoE dims"
        );
        ensure!(cfg.gdn_v_heads.is_multiple_of(cfg.gdn_k_heads), "value heads must be a multiple of key heads");
        ensure!(
            cfg.idx_budget.is_multiple_of(cfg.idx_ratio),
            "indexer budget must be a multiple of the compress ratio"
        );
        Ok(cfg)
    }

    fn conv_dim(&self) -> usize {
        2 * self.gdn_k_heads * self.gdn_dim + self.gdn_v_heads * self.gdn_dim
    }
    fn value_dim(&self) -> usize {
        self.gdn_v_heads * self.gdn_dim
    }
    fn hc_dim(&self) -> usize {
        self.hc * self.hidden
    }
    fn n_sel(&self) -> usize {
        self.idx_budget + self.idx_ratio - 1
    }
    fn kv_row(&self) -> usize {
        self.n_kv * self.head_dim
    }
    fn n_attn_layers(&self) -> usize {
        self.recurrent.iter().filter(|r| !**r).count()
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

/// Inline PTX kernels specific to Qwen4 (compiled directly via `cuModuleLoadData`, no nvrtc).
const QWEN4_PTX: &str = r#"
.version 7.0
.target sm_75
.address_size 64

// Fused SwiGLU + ActQ8 quantization:
//   val = (gate / (1 + exp(-gate))) * up
//   out_q8[blk] = { f32 d, i32 sum_q, i8 qs[32] }  (40 bytes per 32-element block)
// Matches `quantize_act_q8_f32` layout, rounding, zero/NaN guards, and clamping:
//   amax  = max_{j=0..31} |val[j]|
//   d     = (amax > 0) ? (amax / 127.0) : 0.0
//   id    = (amax > 0) ? (127.0 / amax) : 0.0
//   qi    = clamp(trunc(val * id +/- 0.5), -127, 127)  (NaN -> 0)
//   sum_q = sum_{j=0..31} qi[j]
// One warp (32 lanes) processes one 32-element block; CTA size may be any multiple of 32.
.visible .entry q4_silu_mul_quant_q8(
	.param .u64 p_out_q8,
	.param .u64 p_gate,
	.param .u64 p_up,
	.param .u32 p_n_elems
)
{
	.reg .pred %p<13>;
	.reg .b32 %r<48>;
	.reg .b64 %rd<10>;

	ld.param.u32 %r0, [p_n_elems];
	shr.u32 %r1, %r0, 5;

	mov.u32 %r2, %tid.x;
	shr.u32 %r3, %r2, 5;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ntid.x;
	shr.u32 %r6, %r5, 5;
	mad.lo.u32 %r7, %r4, %r6, %r3;
	setp.ge.u32 %p0, %r7, %r1;
	@%p0 bra DONE;

	and.b32 %r8, %r2, 31;
	shl.b32 %r9, %r7, 5;
	or.b32 %r10, %r9, %r8;

	ld.param.u64 %rd0, [p_out_q8];
	ld.param.u64 %rd1, [p_gate];
	ld.param.u64 %rd2, [p_up];
	cvta.to.global.u64 %rd0, %rd0;
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;

	mul.wide.u32 %rd3, %r10, 4;
	add.u64 %rd4, %rd1, %rd3;
	add.u64 %rd5, %rd2, %rd3;
	ld.global.b32 %r11, [%rd4];
	ld.global.b32 %r12, [%rd5];

	// val = (g / (1 + exp(-g))) * u
	mul.rn.f32 %r13, %r11, 0fBFB8AA3B;
	ex2.approx.ftz.f32 %r13, %r13;
	add.rn.f32 %r13, %r13, 0f3F800000;
	rcp.rn.f32 %r13, %r13;
	mul.rn.f32 %r13, %r11, %r13;
	mul.rn.f32 %r14, %r13, %r12;

	// av = (v < 0.0) ? -v : v
	setp.lt.f32 %p1, %r14, 0f00000000;
	neg.f32 %r15, %r14;
	selp.f32 %r16, %r15, %r14, %p1;

	// warp_max_f32(av)
	shfl.sync.bfly.b32 %r17, %r16, 16, 0x1f, 0xffffffff;
	setp.lt.f32 %p2, %r16, %r17;
	selp.f32 %r18, %r17, %r16, %p2;
	shfl.sync.bfly.b32 %r19, %r18, 8, 0x1f, 0xffffffff;
	setp.lt.f32 %p3, %r18, %r19;
	selp.f32 %r20, %r19, %r18, %p3;
	shfl.sync.bfly.b32 %r21, %r20, 4, 0x1f, 0xffffffff;
	setp.lt.f32 %p4, %r20, %r21;
	selp.f32 %r22, %r21, %r20, %p4;
	shfl.sync.bfly.b32 %r23, %r22, 2, 0x1f, 0xffffffff;
	setp.lt.f32 %p5, %r22, %r23;
	selp.f32 %r24, %r23, %r22, %p5;
	shfl.sync.bfly.b32 %r25, %r24, 1, 0x1f, 0xffffffff;
	setp.lt.f32 %p6, %r24, %r25;
	selp.f32 %r26, %r25, %r24, %p6;

	// id = (amax > 0.0) ? (127.0 / amax) : 0.0
	setp.gt.f32 %p7, %r26, 0f00000000;
	div.rn.f32 %r27, 0f42FE0000, %r26;
	selp.f32 %r28, %r27, 0f00000000, %p7;
	mul.rn.f32 %r29, %r14, %r28;

	// qi = clamp(trunc(sc >= 0 ? sc + 0.5 : sc - 0.5), -127, 127) (NaN -> 0)
	setp.ltu.f32 %p8, %r29, 0f00000000;
	selp.f32 %r30, 0fBF000000, 0f3F000000, %p8;
	add.rn.f32 %r31, %r29, %r30;
	setp.ltu.f32 %p9, %r31, 0fCF000000;
	cvt.rzi.s32.f32 %r32, %r31;
	selp.b32 %r33, -2147483648, %r32, %p9;
	setp.gt.f32 %p10, %r31, 0f4EFFFFFF;
	selp.b32 %r34, 2147483647, %r33, %p10;
	setp.nan.f32 %p11, %r31, %r31;
	selp.b32 %r35, 0, %r34, %p11;
	max.s32 %r36, %r35, -127;
	min.s32 %r37, %r36, 127;

	// warp_sum_i32(qi)
	shfl.sync.bfly.b32 %r38, %r37, 16, 0x1f, 0xffffffff;
	add.s32 %r39, %r37, %r38;
	shfl.sync.bfly.b32 %r40, %r39, 8, 0x1f, 0xffffffff;
	add.s32 %r41, %r39, %r40;
	shfl.sync.bfly.b32 %r42, %r41, 4, 0x1f, 0xffffffff;
	add.s32 %r43, %r41, %r42;
	shfl.sync.bfly.b32 %r44, %r43, 2, 0x1f, 0xffffffff;
	add.s32 %r45, %r43, %r44;
	shfl.sync.bfly.b32 %r46, %r45, 1, 0x1f, 0xffffffff;

	// dst = out_q8 + blk * 40
	mul.wide.u32 %rd6, %r7, 40;
	add.u64 %rd7, %rd0, %rd6;

	setp.ne.u32 %p12, %r8, 0;
	@%p12 bra WRITE_Q;
	add.s32 %r47, %r45, %r46;
	div.rn.f32 %r27, %r26, 0f42FE0000;
	selp.f32 %r27, %r27, 0f00000000, %p7;
	st.global.b32 [%rd7], %r27;
	st.global.b32 [%rd7+4], %r47;

WRITE_Q:
	cvt.u64.u32 %rd8, %r8;
	add.u64 %rd9, %rd7, %rd8;
	st.global.b8 [%rd9+8], %r37;

DONE:
	ret;
}
"#;

struct Q4Kernels {
    hc_norm: CudaFunction,
    hc_act: CudaFunction,
    hc_mix: CudaFunction,
    hc_combine: CudaFunction,
    hc_combine2: CudaFunction,
    embed_rep: CudaFunction,
    ple_pre: CudaFunction,
    ple_conv: CudaFunction,
    ple_hist: CudaFunction,
    gdn_conv: CudaFunction,
    gdn_conv_state: CudaFunction,
    gdn_scan: CudaFunction,
    route: CudaFunction,
    router: CudaFunction,
    moe_upq: CudaFunction,
    moe_down_q: CudaFunction,
    moe_sort: CudaFunction,
    moe_upq_grp: CudaFunction,
    moe_down_grp: CudaFunction,
    moe_sum: CudaFunction,
    /// int8 tensor-core grouped MoE (sm_80+): `[tile of 8 tokens, tile of 16]` x (gate/up, down)
    mma: Option<[CudaFunction; 4]>,
    sh_gu: CudaFunction,
    gemv_q8: CudaFunction,
    silu_mul: CudaFunction,
    silu_mul_quant_q8: CudaFunction,
    attn_prep: CudaFunction,
    attn: CudaFunction,
    idx_q: CudaFunction,
    idx_store: CudaFunction,
    idx_pool: CudaFunction,
    idx_select: CudaFunction,
    idx_score: Option<CudaFunction>,
}

impl Q4Kernels {
    fn load(s: &Arc<CudaStream>) -> Result<Self> {
        // `TLLM_Q4_PTX=<file>` loads the Qwen4 kernels from a freshly built PTX (kernel development).
        let ampere = s.context().compute_capability().map(|(major, _)| major >= 8).unwrap_or(false);
        let src = match std::env::var("TLLM_Q4_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_Q4_PTX {p}"))?,
            // the sm_80 module is a superset of the common one and also carries the tensor-core MoE
            Err(_) if ampere => crate::ptx::KERNELS_PTX_SM80.to_string(),
            Err(_) => KERNELS_PTX.to_string(),
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load Qwen4 PTX")?;
        let inline_mod = s.context().load_module(Ptx::from_src(QWEN4_PTX)).context("JIT-load Qwen4 inline PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with `crates/tllm-kernels/build-ptx.sh`"
                )
            })
        };
        let mma = (|| -> Option<[CudaFunction; 4]> {
            Some([
                module.load_function("q4_moe_upq_mma8_f32").ok()?,
                module.load_function("q4_moe_upq_mma16_f32").ok()?,
                module.load_function("q4_moe_down_mma8_f32").ok()?,
                module.load_function("q4_moe_down_mma16_f32").ok()?,
            ])
        })();
        Ok(Self {
            mma,
            hc_norm: f("q4_hc_norm_f32")?,
            hc_act: f("q4_hc_act_f32")?,
            hc_mix: f("q4_hc_mix_f32")?,
            hc_combine: f("q4_hc_combine_f32")?,
            hc_combine2: f("q4_hc_combine2_f32")?,
            embed_rep: f("q4_embed_rep_f32")?,
            ple_pre: f("q4_ple_pre_f32")?,
            ple_conv: f("q4_ple_conv_f32")?,
            ple_hist: f("q4_ple_hist_f32")?,
            gdn_conv: f("q4_gdn_conv_f32")?,
            gdn_conv_state: f("q4_gdn_conv_state_f32")?,
            gdn_scan: f("q4_gdn_scan2_f32")?,
            route: f("q4_route_f32")?,
            router: f("q4_router_f32")?,
            moe_upq: f("q4_moe_upq_f32")?,
            moe_down_q: f("q4_moe_down_q_f32")?,
            moe_sort: f("q4_moe_sort_f32")?,
            moe_upq_grp: f("q4_moe_upq_grp_f32")?,
            moe_down_grp: f("q4_moe_down_grp_f32")?,
            moe_sum: f("q4_moe_sum_f32")?,
            sh_gu: f("q4_sh_gu_f32")?,
            gemv_q8: f("q4_gemv_q8_0_f32")?,
            silu_mul: f("q4_silu_mul_f32")?,
            silu_mul_quant_q8: inline_mod.load_function("q4_silu_mul_quant_q8")?,
            attn_prep: f("q4_attn_prep_f32")?,
            attn: f("q4_attn_f32")?,
            idx_q: f("q4_idx_q_f32")?,
            idx_store: f("q4_idx_store_f32")?,
            idx_pool: f("q4_idx_pool_f32")?,
            idx_select: f("q4_idx_select_f32")?,
            idx_score: module.load_function("q4_idx_score_f32").ok(),
        })
    }
}

fn cfg1(grid: (u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

// ---------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------

/// `[n_exp]` raw expert matrices of one GGUF `[n_exp, n_out, n_in]` tensor, one allocation per expert + pointer table.
struct Experts {
    /// owns the per-expert device allocations `ptrs` points into
    #[allow(dead_code)]
    w: Vec<QuantWeight>,
    ptrs: CudaSlice<u64>,
    ty: GgmlType,
}

#[allow(clippy::large_enum_variant)]
enum MoeExperts {
    /// Placeholder until expert weights are attached after dense weights and canonical repack.
    Pending,
    /// Single-copy GPU-resident `TLLM-INT8` experts (`launch_m1` at `M=1`, `launch_grouped` at `M>=2`).
    ResidentUnified(UnifiedMoeLayer),
    /// Tiered `TLLM-INT8` experts backed by pinned host RAM + bounded VRAM slot pool.
    Tiered(Box<std::cell::RefCell<UnifiedMoeLayer>>),
    /// Raw GGUF expert fallback when `I8MoeKernels` / `CanonicalLinear` is absent or format is unsupported.
    ResidentRaw { gate: Experts, up: Experts, down: Experts },
}

/// True when `TLLM-INT8` MoE kernels (`launch_m1` / `launch_grouped`) support `(ty, n_in)`.
fn supports_i8_moe(ty: GgmlType, n_in: usize) -> bool {
    crate::w4_marlin::W4MarlinKernels::i8tc_enabled() && crate::w4_marlin::W4MarlinKernels::supports_i8_moe(ty, n_in)
}

fn i8_expert_bytes(ty: GgmlType, n_in: usize, n_out: usize, n_exp: usize) -> usize {
    if !supports_i8_moe(ty, n_in) {
        return 0;
    }
    crate::w4_marlin::W4MarlinKernels::i8tc_bytes(ty, n_in, n_out).saturating_mul(n_exp)
}

fn expert_bytes(g: &Gguf, name: &str) -> Result<usize> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    Ok(t.ty.bytes_for((n_in * n_out) as u64).saturating_mul(n_exp))
}

fn upload_native(raw: &[u8], ty: GgmlType, n_in: usize, n_out: usize, s: &Arc<CudaStream>) -> Result<QuantWeight> {
    if ty.has_gpu_kernel() {
        return QuantWeight::from_raw_slice(ty, raw, n_in, n_out, s, IsqMode::None);
    }
    // Types the dense GEMM has no kernel for (Q2_0): keep the bytes, only the expert kernels read them.
    let mut padded = raw.to_vec();
    padded.extend_from_slice(&[0u8; 64]);
    Ok(QuantWeight {
        bytes: s.clone_htod(&padded)?,
        ty,
        n_in,
        n_out,
        out_scale: 1.0,
        w4: None,
        w8: None,
        cu8: None,
        i8tc: None,
    })
}

fn load_experts(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<Experts> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    let w = (0..n_exp)
        .map(|e| upload_native(&raw[e * per..(e + 1) * per], t.ty, n_in, n_out, s))
        .collect::<Result<Vec<_>>>()
        .with_context(|| format!("uploading experts {name} ({:?})", t.ty))?;
    let host: Vec<u64> = w.iter().map(|q| q.bytes.device_ptr(s).0).collect();
    Ok(Experts { ptrs: s.clone_htod(&host)?, w, ty: t.ty })
}

/// Repack one 3-D GGUF expert tensor directly into a single-copy `Resident` [`UnifiedI8Matrix`].
/// Peak temporary VRAM is bounded to one raw expert (`tmp`).
fn load_resident_i8_matrix(
    g: &Gguf,
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    name: &str,
    tmp: &mut CudaSlice<u8>,
) -> Result<UnifiedI8Matrix> {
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
    UnifiedI8Matrix::from_resident(s, kind, n_in, n_out, n_exp, weights, &global_indices)
}

/// Repack one 3-D expert tensor expert-by-expert directly into page-locked host `(p0, p1, p2)`
/// planes (zero duplicate `Vec<u8>` copy) and wrap them in [`UnifiedI8Matrix::from_tiered_pinned_sharded`].
/// Peak VRAM is bounded to one expert (`tmp` + one `I8tcWeight`).
fn load_tiered_i8_matrix(
    g: &Gguf,
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    name: &str,
    n_slots: usize,
    tmp: &mut CudaSlice<u8>,
) -> Result<UnifiedI8Matrix> {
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
    UnifiedI8Matrix::from_tiered_pinned_sharded(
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
    )
}

fn load_w(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    ensure!(t.dims.len() == 2 || t.dims[2..].iter().all(|&d| d == 1), "{name}: expected 2-D, got {:?}", t.dims);
    let (n_in, n_out) = (t.dims[0] as usize, t.dims.get(1).copied().unwrap_or(1) as usize);
    upload_native(g.tensor_bytes(t)?, t.ty, n_in, n_out, s).with_context(|| format!("uploading {name} ({:?})", t.ty))
}

/// Any 1-D / small tensor as host f32 (BF16 / F16 / F32 / quantized), uploaded.
fn load_vec(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<CudaSlice<f32>> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    if t.ty == GgmlType::F32 {
        return Ok(load_f32_vec(g, s, name)?.0);
    }
    let n = t.n_elements() as usize;
    let row = t.dims[0] as usize;
    let rb = t.ty.bytes_for(row as u64);
    let raw = g.tensor_bytes(t)?;
    let mut out = vec![0.0f32; n];
    for r in 0..n / row {
        ops::dequant_gguf_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut out[r * row..(r + 1) * row])?;
    }
    Ok(s.clone_htod(&out)?)
}

struct HcW {
    norm: CudaSlice<f32>,
    /// `[hc_dim -> hc_lr (+ hc)]`
    down: QuantWeight,
    up: QuantWeight,
    inject: bool,
}

struct GdnW {
    qkvz: QuantWeight,
    ba: QuantWeight,
    conv: CudaSlice<f32>,
    a_neg: CudaSlice<f32>,
    dt: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    out: QuantWeight,
}

struct AttnW {
    q: QuantWeight,
    k: QuantWeight,
    v: QuantWeight,
    o: QuantWeight,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    iq: QuantWeight,
    ik: QuantWeight,
    iq_norm: CudaSlice<f32>,
    ik_norm: CudaSlice<f32>,
}

struct MoeW {
    router: QuantWeight,
    experts: MoeExperts,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    sh_gate: QuantWeight,
    sh_up: QuantWeight,
    sh_down: QuantWeight,
    sh_gate_inp: CudaSlice<f32>,
}

struct PleW {
    key: QuantWeight,
    value: QuantWeight,
    norm_key: CudaSlice<f32>,
    norm_query: CudaSlice<f32>,
    norm_conv: CudaSlice<f32>,
    conv: CudaSlice<f32>,
}

enum Mixer {
    Gdn(Box<GdnW>),
    Attn(Box<AttnW>),
}

struct Layer {
    hc_attn: HcW,
    hc_ffn: HcW,
    mixer: Mixer,
    moe: MoeW,
    ple: Option<PleW>,
}

fn load_hc(g: &Gguf, s: &Arc<CudaStream>, p: &str, which: &str) -> Result<HcW> {
    Ok(HcW {
        norm: load_vec(g, s, &format!("{p}.hc_{which}_norm.weight"))?,
        down: load_w(g, s, &format!("{p}.hc_{which}_down_inject.weight"))?,
        up: load_w(g, s, &format!("{p}.hc_{which}_up.weight"))?,
        inject: true,
    })
}

fn load_layer(g: &Gguf, s: &Arc<CudaStream>, cfg: &Q4Config, i: usize) -> Result<Layer> {
    let p = format!("blk.{i}");
    let w = |n: &str| load_w(g, s, &format!("{p}.{n}"));
    let v = |n: &str| load_vec(g, s, &format!("{p}.{n}"));
    let mixer = if cfg.recurrent[i] {
        Mixer::Gdn(Box::new(GdnW {
            qkvz: w("attn_qkv_gate.weight")?,
            ba: w("ssm_beta_alpha.weight")?,
            conv: v("ssm_conv1d.weight")?,
            a_neg: v("ssm_a")?,
            dt: v("ssm_dt.bias")?,
            norm: v("ssm_norm.weight")?,
            out: w("ssm_out.weight")?,
        }))
    } else {
        Mixer::Attn(Box::new(AttnW {
            q: w("attn_q.weight")?,
            k: w("attn_k.weight")?,
            v: w("attn_v.weight")?,
            o: w("attn_output.weight")?,
            q_norm: v("attn_q_norm.weight")?,
            k_norm: v("attn_k_norm.weight")?,
            iq: w("indexer.q_proj.weight")?,
            ik: w("indexer.k_proj.weight")?,
            iq_norm: v("indexer.q_norm.weight")?,
            ik_norm: v("indexer.k_norm.weight")?,
        }))
    };
    let moe = MoeW {
        router: w("ffn_gate_inp.weight")?,
        experts: MoeExperts::Pending,
        gate_ty: g.tensor(&format!("{p}.ffn_gate_exps.weight"))?.ty,
        up_ty: g.tensor(&format!("{p}.ffn_up_exps.weight"))?.ty,
        down_ty: g.tensor(&format!("{p}.ffn_down_exps.weight"))?.ty,
        sh_gate: w("ffn_gate_shexp.weight")?,
        sh_up: w("ffn_up_shexp.weight")?,
        sh_down: w("ffn_down_shexp.weight")?,
        sh_gate_inp: v("ffn_gate_inp_shexp.weight")?,
    };
    let ple = if cfg.ple_layer == Some(i) {
        Some(PleW {
            key: w("ple_key.weight")?,
            value: w("ple_value.weight")?,
            norm_key: v("ple_norm_key.weight")?,
            norm_query: v("ple_norm_query.weight")?,
            norm_conv: v("ple_norm_conv.weight")?,
            conv: v("ple_conv1d.weight")?,
        })
    } else {
        None
    };
    Ok(Layer { hc_attn: load_hc(g, s, &p, "attn")?, hc_ffn: load_hc(g, s, &p, "ffn")?, mixer, moe, ple })
}

// ---------------------------------------------------------------------------------------------
// State and scratch
// ---------------------------------------------------------------------------------------------

struct GdnState {
    s: CudaSlice<f32>,
    conv: CudaSlice<f32>,
}

struct KvLayer {
    k: CudaSlice<u16>,
    v: CudaSlice<u16>,
    raw: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
}

struct SeqState {
    len: usize,
    gdn: Vec<GdnState>,
    kv: Vec<KvLayer>,
    cap: usize,
    ple_hist: Option<CudaSlice<f32>>,
    ple_prev: Vec<u32>,
}

struct Scratch {
    res: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    lo_inj: CudaSlice<f32>,
    lo: CudaSlice<f32>,
    injw: CudaSlice<f32>,
    hc_cnp: CudaSlice<f32>,
    hc_cns: CudaSlice<f32>,
    blk: CudaSlice<f32>,
    big: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    yn: CudaSlice<f32>,
    ba: CudaSlice<f32>,
    qfull: CudaSlice<f32>,
    kproj: CudaSlice<f32>,
    vproj: CudaSlice<f32>,
    qout: CudaSlice<f32>,
    aout: CudaSlice<f32>,
    iq: CudaSlice<f32>,
    kraw: CudaSlice<f32>,
    cs: CudaSlice<f32>,
    cs_pool: CudaSlice<f32>,
    logits_r: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    /// up-projection staging buffer for `I8MoeKernels` (allocated only when `i8_moe` repacks experts)
    mid_up: CudaSlice<f32>,
    shg: CudaSlice<f32>,
    shu: CudaSlice<f32>,
    shm: CudaSlice<f32>,
    shout: CudaSlice<f32>,
    sgl: CudaSlice<f32>,
    ple_emb: CudaSlice<f32>,
    ple_key: CudaSlice<f32>,
    ple_val: CudaSlice<f32>,
    ple_gated: CudaSlice<f32>,
    ple_normed: CudaSlice<f32>,
    head_res: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    sel: CudaSlice<i32>,
    score: CudaSlice<f32>,
    score_cap: usize,
    /// query rows per sparse-selection launch
    sel_rows: usize,
    /// chunk start position (device copy, read by the position-dependent kernels)
    dpos: CudaSlice<u32>,
    /// per-sequence start positions for batched single-token decode (`[rows]`)
    dpos_batch: CudaSlice<u32>,
    /// lazily grown batched LM-head / sampling buffers (kept separate from the `m == 1` graph buffers)
    b_logits: Option<CudaSlice<f32>>,
    b_arg_out: Option<CudaSlice<u32>>,
    b_samp_out: Option<CudaSlice<f32>>,
    b_samp_inv_t: Option<CudaSlice<f32>>,
    b_samp_seed: Option<CudaSlice<u64>>,
    emb_in: CudaSlice<f32>,
    arg_out: CudaSlice<u32>,
    samp_out: CudaSlice<f32>,
    samp_inv_t: CudaSlice<f32>,
    samp_seed: CudaSlice<u64>,
    // `ActQ8` int8 activations (40 bytes per 32 floats) feeding the dp4a GEMVs
    a_xn: CudaSlice<u8>,
    a_mixed: CudaSlice<u8>,
    a_lo: CudaSlice<u8>,
    a_v: CudaSlice<u8>,
    a_shm: CudaSlice<u8>,
    a_mid: CudaSlice<u8>,
    /// expert-grouped prefill MoE: pairs sorted by expert, the tile table, the tile count and per-pair down outputs
    perm: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    tmeta: CudaSlice<u32>,
    pair_out: CudaSlice<f32>,
    /// router last-block counters (one per row, zero between launches)
    counter: CudaSlice<u32>,
    /// reusable host staging buffers for per-step RoPE tables (avoids per-token `Vec` allocations)
    h_cs: Vec<f32>,
    h_cs_pool: Vec<f32>,
}

/// most query rows whose sparse selection runs in one launch
const SEL_ROWS: usize = 256;
/// tokens per expert-grouped MoE tile (`GNT` in the kernels)
const GROUP_NT: usize = 8;

/// Max token batch `m` served by Wave 10A/11A 2-launch fused Hyper-Connections
/// (covers `m=1`, DFlash2 verify `m=2..8`, and `B=5`; `m > 8` uses Tensor Core MMA).
const HC_FUSED_MAX_M: usize = 8;

impl Scratch {
    fn new(s: &Arc<CudaStream>, cfg: &Q4Config, rows: usize, max_context: usize, has_i8_experts: bool) -> Result<Self> {
        // pooled-group capacity of the indexer score rows
        let ng_cap = max_context.max(cfg.idx_budget) / cfg.idx_ratio + 2;
        let f = |n: usize| -> Result<CudaSlice<f32>> { Ok(s.alloc_zeros::<f32>(n.max(1))?) };
        let act = |n: usize| -> Result<CudaSlice<u8>> { Ok(s.alloc_zeros::<u8>((n / 32).max(1) * 40)?) };
        let sel_rows = rows.clamp(1, SEL_ROWS);
        let hc_cap = rows.clamp(1, HC_FUSED_MAX_M);
        let (d, hcd) = (cfg.hidden, cfg.hc_dim());
        let kv = cfg.kv_row();
        Ok(Self {
            res: f(rows * hcd)?,
            xn: f(rows * hcd)?,
            gate: f(rows * hcd)?,
            mixed: f(rows * d)?,
            lo_inj: f(rows * (cfg.hc_lr + cfg.hc))?,
            lo: f(rows * cfg.hc_lr)?,
            injw: f(rows * cfg.hc)?,
            hc_cnp: f(hc_cap * 8 * (cfg.hc_lr + cfg.hc))?,
            hc_cns: f(hc_cap * 8)?,
            blk: f(rows * d)?,
            big: f(rows * (cfg.conv_dim() + cfg.value_dim()))?,
            conv_out: f(rows * cfg.conv_dim())?,
            yn: f(rows * cfg.value_dim())?,
            ba: f(rows * 2 * cfg.gdn_v_heads)?,
            qfull: f(rows * cfg.n_heads * 2 * cfg.head_dim)?,
            kproj: f(rows * kv)?,
            vproj: f(rows * kv)?,
            qout: f(rows * cfg.n_heads * cfg.head_dim)?,
            aout: f(rows * cfg.n_heads * cfg.head_dim)?,
            iq: f(rows * cfg.idx_heads * cfg.idx_dim)?,
            kraw: f(rows * cfg.idx_dim)?,
            cs: f(rows * cfg.rot)?,
            cs_pool: f(rows.max(rows / cfg.idx_ratio + 2) * cfg.rot)?,
            logits_r: f(rows * cfg.n_experts)?,
            ids: s.alloc_zeros::<u32>(rows * cfg.top_k)?,
            wts: f(rows * cfg.top_k)?,
            mid: f(rows * cfg.top_k * cfg.n_ff_exp)?,
            mid_up: f(if has_i8_experts { rows * cfg.top_k * cfg.n_ff_exp } else { 1 })?,
            shg: f(rows * cfg.n_ff_shared)?,
            shu: f(rows * cfg.n_ff_shared)?,
            shm: f(rows * cfg.n_ff_shared)?,
            shout: f(rows * d)?,
            sgl: f(rows)?,
            ple_emb: f(rows * cfg.ple_head_dim * (cfg.ple_ngram - 1) * cfg.ple_heads_per)?,
            ple_key: f(rows * hcd)?,
            ple_val: f(rows * d)?,
            ple_gated: f(rows * hcd)?,
            ple_normed: f(rows * hcd)?,
            head_res: f(hcd)?,
            logits: f(cfg.vocab)?,
            sel: s.alloc_zeros::<i32>(sel_rows * cfg.n_sel())?,
            score: f(sel_rows * ng_cap)?,
            score_cap: sel_rows * ng_cap,
            sel_rows,
            dpos: s.alloc_zeros::<u32>(1)?,
            dpos_batch: s.alloc_zeros::<u32>(rows.max(1))?,
            b_logits: None,
            b_arg_out: None,
            b_samp_out: None,
            b_samp_inv_t: None,
            b_samp_seed: None,
            emb_in: f(rows * d)?,
            arg_out: s.alloc_zeros::<u32>(1)?,
            samp_out: f(SAMPLE_OUT_STRIDE)?,
            samp_inv_t: f(1)?,
            samp_seed: s.alloc_zeros::<u64>(1)?,
            a_xn: act(rows * hcd)?,
            a_mixed: act(rows * d)?,
            a_lo: act(rows * cfg.hc_lr)?,
            a_v: act(rows * cfg.value_dim().max(cfg.n_heads * cfg.head_dim))?,
            a_shm: act(rows * cfg.n_ff_shared)?,
            a_mid: act(rows * cfg.top_k * cfg.n_ff_exp)?,
            perm: s.alloc_zeros::<u32>(rows * cfg.top_k)?,
            tiles: s.alloc_zeros::<u32>((cfg.n_experts + (rows * cfg.top_k).div_ceil(GROUP_NT) + 1) * 4)?,
            tmeta: s.alloc_zeros::<u32>(1)?,
            pair_out: f(rows * cfg.top_k * d)?,
            counter: s.alloc_zeros::<u32>(rows.max(1))?,
            h_cs: vec![0.0f32; (rows * cfg.rot).max(1)],
            h_cs_pool: vec![0.0f32; (rows.max(rows / cfg.idx_ratio + 2) * cfg.rot).max(1)],
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------------------------

pub struct Q4LoadOpts {
    pub ordinal: usize,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    pub max_rows: usize,
    pub draft_path: Option<std::path::PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Q4DflashTap {
    Mixed,
    Mean,
    Head,
}

impl Q4DflashTap {
    fn from_env() -> Self {
        match std::env::var("TLLM_Q4_DFLASH_TAP").ok().as_deref().map(str::trim) {
            Some("mean") | Some("MEAN") => Self::Mean,
            Some("head") | Some("HEAD") => Self::Head,
            Some("mixed") | Some("MIXED") | None | Some("") => Self::Mixed,
            Some(other) => {
                tracing::warn!(mode = other, "unknown TLLM_Q4_DFLASH_TAP; defaulting to 'mixed'");
                Self::Mixed
            }
        }
    }
}

#[derive(Default)]
struct Q4DflashStats {
    every: u64,
    drafts: u64,
    proposed: u64,
    scored: u64,
    accepted: u64,
    draft_ms: f64,
    verifies: u64,
    verify_rows: u64,
    verify_ms: f64,
    last: HashMap<SeqId, (usize, Vec<u32>)>,
}

impl Q4DflashStats {
    fn score(&mut self, seq: SeqId, tokens: &[u32]) {
        if let Some((at, d)) = self.last.remove(&seq) {
            if tokens.len() > at {
                let acc = d.iter().zip(&tokens[at..]).take_while(|(a, b)| a == b).count();
                self.scored += d.len() as u64;
                self.accepted += acc as u64;
            }
        }
    }

    fn maybe_log(&self) {
        if self.every == 0 || self.drafts == 0 || !self.drafts.is_multiple_of(self.every) {
            return;
        }
        let d = self.drafts as f64;
        let v = self.verifies.max(1) as f64;
        tracing::info!(
            "q4-dflash: drafts {} proposed/draft {:.2} accepted/draft {:.2} (accept rate {:.1}%) draft {:.2} ms, verify {:.2} ms (avg {:.1} rows)",
            self.drafts,
            self.proposed as f64 / d,
            self.accepted as f64 / self.scored.max(1) as f64 * (self.proposed as f64 / d),
            100.0 * self.accepted as f64 / self.scored.max(1) as f64,
            self.draft_ms / d,
            self.verify_ms / v,
            self.verify_rows as f64 / v
        );
    }
}

struct Q4DflashHead {
    split: usize,
    chunk: usize,
    lens: CudaSlice<u32>,
    idx: CudaSlice<u32>,
    flat: CudaSlice<u32>,
    vals: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    normed_act: CudaSlice<u8>,
    logits: CudaSlice<f32>,
    arg_out: CudaSlice<u32>,
    spec_k: Option<crate::dflash::SpecK>,
    pk_ids: CudaSlice<u32>,
    pk_vals: CudaSlice<f32>,
    idx_host: crate::dflash::PinnedHostD2h,
    vals_host: crate::dflash::PinnedHostD2h,
}

struct Q4DflashRollback {
    block_size: usize,
    gdn_s: Vec<CudaSlice<f32>>,
    gdn_conv: Vec<CudaSlice<f32>>,
    ple_hist: Option<CudaSlice<f32>>,
    ple_prev: Vec<u32>,
    conv_out: Vec<CudaSlice<f32>>,
    big_conv: Vec<CudaSlice<f32>>,
    ba: Vec<CudaSlice<f32>>,
    ple_normed: Option<CudaSlice<f32>>,
    verify_toks: Vec<u32>,
    pending: Option<(SeqId, usize, usize)>,
}

struct Q4Dflash {
    draft: crate::dflash::Dflash2Draft,
    token_embd_gpu: QuantWeight,
    taps: Vec<Vec<usize>>,
    tap_mode: Q4DflashTap,
    tap_acc: Option<CudaSlice<f32>>,
    tap_part: Option<CudaSlice<f32>>,
    feat_width: usize,
    feats: CudaSlice<f32>,
    feats_cap: usize,
    head: Q4DflashHead,
    rb: Q4DflashRollback,
    stats: Q4DflashStats,
}

fn supports_embed_gather(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::FP8E4M3
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q8_1
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q8K
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ3XXS
            | GgmlType::IQ1S
            | GgmlType::IQ4NL
            | GgmlType::IQ3S
            | GgmlType::IQ2S
            | GgmlType::IQ4XS
            | GgmlType::IQ1M
            | GgmlType::TQ1_0
            | GgmlType::TQ2_0
            | GgmlType::MXFP4
            | GgmlType::Q1_0
            | GgmlType::Q2_0
            | GgmlType::NVFP4
    )
}

fn q4_dflash_head_mm(
    k: &Kernels,
    canon: Option<&crate::w4_marlin::CanonicalLinear>,
    lm_head: &QuantWeight,
    out: &mut CudaSlice<f32>,
    x: &CudaSlice<f32>,
    x_act: Option<&CudaSlice<u8>>,
    m: usize,
) -> Result<()> {
    if let Some(c) = canon {
        if c.try_matmul(k, lm_head, out, x, x_act, m as u32)? {
            return Ok(());
        }
    }
    lm_head.matmul(k, out, x, x_act, m as u32)
}

#[allow(clippy::too_many_arguments)]
fn q4_dflash_head_host(
    s: &Arc<CudaStream>,
    k: &Kernels,
    canon: Option<&crate::w4_marlin::CanonicalLinear>,
    lm_head: &QuantWeight,
    hb: &mut Q4DflashHead,
    vocab: usize,
    h: usize,
    normed: &CudaSlice<f32>,
    rows: usize,
    top_k: usize,
) -> Result<Vec<Vec<(u32, f32)>>> {
    if rows <= 1 {
        return Ok(vec![Vec::new(); rows]);
    }
    let n_eff = rows - 1;
    let n_floats = n_eff * h;
    s.memcpy_dtod(&normed.slice(h..rows * h), &mut hb.normed.slice_mut(0..n_floats))?;
    q4_dflash_head_mm(k, canon, lm_head, &mut hb.logits, &hb.normed, None, n_eff)?;
    let (split, chunk) = (hb.split, hb.chunk);
    let n = n_eff * split * top_k;
    k.dsa_topk_select_rows(
        &mut hb.idx,
        &hb.logits,
        (n_eff * split) as u32,
        chunk as u32,
        0,
        top_k as u32,
        top_k as u32,
        0,
        Some(&hb.lens),
    )?;
    let idx: Vec<u32> = if hb.idx_host.is_available() {
        hb.idx_host.copy_from_slice_async(s, &hb.idx, 0, n, 0)?;
        s.synchronize()?;
        // SAFETY: `s` was synchronized above before reading the pinned staging buffer.
        unsafe { hb.idx_host.slice::<u32>(0, n) }.to_vec()
    } else {
        s.clone_dtoh(&hb.idx.slice(0..n))?
    };
    let flat: Vec<u32> = idx.iter().enumerate().map(|(i, &t)| ((i / top_k) * chunk) as u32 + t).collect();
    s.memcpy_htod(&flat, &mut hb.flat.slice_mut(0..n))?;
    k.embed_gather(&mut hb.vals, &hb.logits, &hb.flat, 1, n as u32)?;
    let vals: Vec<f32> = if hb.vals_host.is_available() {
        hb.vals_host.copy_from_slice_async(s, &hb.vals, 0, n, 0)?;
        s.synchronize()?;
        // SAFETY: `s` was synchronized above before reading the pinned staging buffer.
        unsafe { hb.vals_host.slice::<f32>(0, n) }.to_vec()
    } else {
        s.clone_dtoh(&hb.vals.slice(0..n))?
    };
    let mut cand: Vec<Vec<(u32, f32)>> = Vec::with_capacity(rows);
    cand.push(Vec::new());
    for _ in 0..n_eff {
        cand.push(Vec::with_capacity(top_k * split));
    }
    for i in 0..n {
        let cr = i / top_k;
        let tok = (cr % split) * chunk + idx[i] as usize;
        if tok < vocab {
            cand[1 + cr / split].push((tok as u32, vals[i]));
        }
    }
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    for row in cand.iter_mut().skip(1) {
        if row.len() > top_k {
            row.select_nth_unstable_by(top_k - 1, cmp);
            row.truncate(top_k);
        }
        row.sort_by(cmp);
    }
    Ok(cand)
}

#[allow(clippy::too_many_arguments)]
fn q4_dflash_head_dev(
    s: &Arc<CudaStream>,
    k: &Kernels,
    canon: Option<&crate::w4_marlin::CanonicalLinear>,
    lm_head: &QuantWeight,
    hb: &mut Q4DflashHead,
    vocab: usize,
    h: usize,
    normed: &CudaSlice<f32>,
    normed_act: Option<&CudaSlice<u8>>,
    rows: usize,
    top_k: usize,
    cand_ids: &mut CudaSlice<u32>,
    cand_vals: &mut CudaSlice<f32>,
) -> Result<Option<usize>> {
    if rows <= 1 {
        return Ok(None);
    }
    let Some(sk) = hb.spec_k.as_ref() else {
        return Ok(None);
    };
    let n_eff = rows - 1;
    let list = n_eff * top_k;
    if cand_ids.len() < list || cand_vals.len() < list {
        return Ok(None);
    }
    let act_row_bytes = (h / 32) * 40;
    let use_act = h.is_multiple_of(32) && normed_act.is_some_and(|a| a.len() >= rows * act_row_bytes);
    let canon_uses_act_only = canon.is_some()
        && (lm_head.i8tc.is_some() || lm_head.w4.is_some() || lm_head.w8.is_some() || lm_head.cu8.is_some());
    let x_act = if use_act && hb.normed_act.len() >= n_eff * act_row_bytes {
        let act = normed_act.expect("checked");
        let n_bytes = n_eff * act_row_bytes;
        s.memcpy_dtod(&act.slice(act_row_bytes..rows * act_row_bytes), &mut hb.normed_act.slice_mut(0..n_bytes))?;
        Some(&hb.normed_act)
    } else {
        None
    };
    if x_act.is_none() || !canon_uses_act_only {
        let n_floats = n_eff * h;
        s.memcpy_dtod(&normed.slice(h..rows * h), &mut hb.normed.slice_mut(0..n_floats))?;
    }
    q4_dflash_head_mm(k, canon, lm_head, &mut hb.logits, &hb.normed, x_act, n_eff)?;
    let (split, chunk) = (hb.split, hb.chunk);
    k.dsa_topk_select_rows(
        &mut hb.idx,
        &hb.logits,
        (n_eff * split) as u32,
        chunk as u32,
        0,
        top_k as u32,
        top_k as u32,
        0,
        Some(&hb.lens),
    )?;
    sk.pack_topk(
        s,
        &mut hb.pk_ids,
        &mut hb.pk_vals,
        &hb.idx,
        &hb.logits,
        n_eff as u32,
        split as u32,
        chunk as u32,
        vocab as u32,
        top_k as u32,
        0,
    )?;
    s.memcpy_dtod(&hb.pk_ids.slice(0..list), &mut cand_ids.slice_mut(0..list))?;
    s.memcpy_dtod(&hb.pk_vals.slice(0..list), &mut cand_vals.slice_mut(0..list))?;
    Ok(Some(1))
}

impl Q4Dflash {
    fn load(
        path: &std::path::Path,
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        g: &Gguf,
        cfg: &Q4Config,
        max_rows: usize,
    ) -> Result<Self> {
        let embd_t = g.tensor("token_embd.weight").context("missing token_embd.weight")?;
        ensure!(
            supports_embed_gather(embd_t.ty),
            "token_embd.weight type {:?} is not supported by embed_gather_gguf",
            embd_t.ty
        );
        let embd_bytes = embd_t.ty.bytes_for(embd_t.n_elements()) as u64;
        // Explicit reusable `CU_EVENT_DISABLE_TIMING` events in `Dflash2Graph` keep draft CUDA
        // graph capture/replay safe under Qwen4's `disable_event_tracking()` context.
        let mut draft = crate::dflash::Dflash2Draft::load_with_opts(path, ctx, s.clone(), true)?;
        let dc = draft.config().clone();
        ensure!(dc.hidden == cfg.hidden, "dflash hidden {} != target hidden {}", dc.hidden, cfg.hidden);
        let nl = cfg.n_layers;
        let mut tl = dc.target_layers.clone();
        if let Ok(v) = std::env::var("TLLM_DFLASH_TARGET_LAYERS") {
            let o: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if o.len() == tl.len() {
                tl = o;
            } else {
                bail!("TLLM_DFLASH_TARGET_LAYERS needs {} entries, got {v:?}", tl.len());
            }
        } else {
            // Verified empirically on Qwen4-35B-A3B (`dflash-Qwen4-35B-A3B-Q8_0.gguf`, header
            // `[20, 24, 28, 32, 36]`): tapping `hc_attn` input at `tl - 2` (`[18, 22, 26, 30, 34]`)
            // peaks sharply at 48.8% accept / 199.2 tok/s code vs 22% at `[20..]` and 10.8% at `[17..]`.
            for t in &mut tl {
                *t = t.saturating_sub(2);
            }
        }
        if tl.iter().any(|&t| t > nl) {
            tracing::warn!(
                "q4-dflash target_layers {tl:?} exceed the target's {nl} layers; clamping (drafts will be poor)"
            );
            tl.iter_mut().for_each(|t| *t = (*t).min(nl));
        }
        draft.set_target_layers(tl.clone());
        let mut taps = vec![Vec::new(); nl + 1];
        for (slot, &t) in tl.iter().enumerate() {
            taps[t].push(slot);
        }
        let tap_mode = Q4DflashTap::from_env();
        let feat_width = draft.feat_width();
        let feats_cap = max_rows.clamp(1, 2048);
        let blk = dc.block_size.max(2);
        let top_k = dc.selector_top_k;
        let n_gdn = cfg.recurrent.iter().filter(|&&r| r).count();
        let hcd = cfg.hc_dim();
        let cd = cfg.conv_dim();
        let extra_est = embd_bytes
            .saturating_add((feats_cap * feat_width * 4) as u64)
            .saturating_add((blk * cfg.vocab * 4) as u64)
            .saturating_add((n_gdn * cfg.gdn_v_heads * cfg.gdn_dim * cfg.gdn_dim * 4) as u64)
            .saturating_add((n_gdn * (2 * blk * cd + cd * (cfg.conv_k - 1) + blk * 2 * cfg.gdn_v_heads) * 4) as u64);
        let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
        ensure!(
            free > extra_est.saturating_add(512u64 << 20),
            "insufficient VRAM for Qwen4 DFlash ({:.1} MiB needed + 512 MiB headroom, {:.1} MiB free)",
            extra_est as f64 / (1u64 << 20) as f64,
            free as f64 / (1u64 << 20) as f64
        );
        let token_embd_gpu = load_w(g, s, "token_embd.weight")?;
        let feats = s.alloc_zeros::<f32>(feats_cap * feat_width)?;
        let (tap_acc, tap_part) = if tap_mode == Q4DflashTap::Mean {
            (Some(s.alloc_zeros::<f32>(feats_cap * cfg.hidden)?), Some(s.alloc_zeros::<f32>(feats_cap * cfg.hidden)?))
        } else {
            (None, None)
        };
        let max_split = std::env::var("TLLM_DFLASH_HEAD_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(32)
            .clamp(1, 64);
        let split =
            (1..=max_split).rev().find(|&d| cfg.vocab.is_multiple_of(d) && cfg.vocab / d >= 4 * top_k).unwrap_or(1);
        let chunk = cfg.vocab / split;
        let max_n = blk * split * top_k;
        let spec_k = if draft.has_dev_walk() && split * top_k <= 1024 { crate::dflash::SpecK::load(ctx) } else { None };
        let head = Q4DflashHead {
            split,
            chunk,
            lens: s.clone_htod(&vec![chunk as u32; blk * split])?,
            idx: s.alloc_zeros::<u32>(max_n)?,
            flat: s.alloc_zeros::<u32>(max_n)?,
            vals: s.alloc_zeros::<f32>(max_n)?,
            normed: s.alloc_zeros::<f32>(blk * cfg.hidden)?,
            normed_act: s.alloc_zeros::<u8>(blk * (cfg.hidden / 32) * 40)?,
            logits: s.alloc_zeros::<f32>(blk * cfg.vocab)?,
            arg_out: s.alloc_zeros::<u32>(blk)?,
            spec_k,
            pk_ids: s.alloc_zeros::<u32>(blk * top_k)?,
            pk_vals: s.alloc_zeros::<f32>(blk * top_k)?,
            idx_host: crate::dflash::PinnedHostD2h::new(ctx, max_n * 4),
            vals_host: crate::dflash::PinnedHostD2h::new(ctx, max_n * 4),
        };
        let mut gdn_s = Vec::with_capacity(n_gdn);
        let mut gdn_conv = Vec::with_capacity(n_gdn);
        let mut conv_out = Vec::with_capacity(n_gdn);
        let mut big_conv = Vec::with_capacity(n_gdn);
        let mut ba = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            gdn_s.push(s.alloc_zeros::<f32>(cfg.gdn_v_heads * cfg.gdn_dim * cfg.gdn_dim)?);
            gdn_conv.push(s.alloc_zeros::<f32>(cd * (cfg.conv_k - 1))?);
            conv_out.push(s.alloc_zeros::<f32>(blk * cd)?);
            big_conv.push(s.alloc_zeros::<f32>(blk * cd)?);
            ba.push(s.alloc_zeros::<f32>(blk * 2 * cfg.gdn_v_heads)?);
        }
        let (ple_hist, ple_normed) = match cfg.ple_layer {
            Some(_) => (
                Some(s.alloc_zeros::<f32>((cfg.ple_conv_k - 1) * cfg.ple_ngram * hcd)?),
                Some(s.alloc_zeros::<f32>(blk * hcd)?),
            ),
            None => (None, None),
        };
        let rb = Q4DflashRollback {
            block_size: blk,
            gdn_s,
            gdn_conv,
            ple_hist,
            ple_prev: vec![cfg.ple_eos; cfg.ple_ngram - 1],
            conv_out,
            big_conv,
            ba,
            ple_normed,
            verify_toks: Vec::with_capacity(blk),
            pending: None,
        };
        let every = std::env::var("TLLM_DFLASH_STATS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let stats = Q4DflashStats { every, ..Default::default() };
        tracing::info!(
            target_layers = ?tl,
            block_size = blk,
            causal = dc.causal,
            tap_mode = ?tap_mode,
            dev_walk = head.spec_k.is_some(),
            embd_ty = ?embd_t.ty,
            head_split = split,
            feats_cap,
            "Qwen4: DFlash2 drafter attached"
        );
        Ok(Self {
            draft,
            token_embd_gpu,
            taps,
            tap_mode,
            tap_acc,
            tap_part,
            feat_width,
            feats,
            feats_cap,
            head,
            rb,
            stats,
        })
    }
}

pub struct Qwen4Backend {
    cfg: Q4Config,
    /// keeps the CUDA context alive for the buffers below
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    s: Arc<CudaStream>,
    /// second stream (forked inside decode graphs: shared expert ‖ routed experts)
    s2: Arc<CudaStream>,
    k: Kernels,
    qk: Q4Kernels,
    canon: Option<crate::w4_marlin::CanonicalLinear>,
    i8_moe: Option<crate::w4_marlin::I8MoeKernels>,
    layers: Vec<Layer>,
    head: HcW,
    lm_head: QuantWeight,
    /// precomputed RoPE inverse frequencies (`[rot / 2]`), avoiding per-token `f64::powf`
    rope_inv_freq: Vec<f64>,
    gguf: Arc<Gguf>,
    seqs: HashMap<SeqId, SeqState>,
    sc: std::cell::RefCell<Option<Scratch>>,
    max_context: usize,
    max_rows: usize,
    /// smallest chunk that takes the expert-grouped MoE (`TLLM_Q4_GROUP_MIN`, `0` = never)
    group_min: usize,
    /// smallest chunk that uses 16-token tensor-core MoE tiles (`TLLM_Q4_MMA16_MIN`)
    mma16_min: usize,
    trace: std::cell::Cell<bool>,
    prof: Option<std::cell::RefCell<Prof>>,
    /// `TLLM_Q4_GPROF=1`: GPU-time profile of the decode graph (events recorded inside the captured graph)
    gprof: Option<std::cell::RefCell<GProf>>,
    /// decode / verify CUDA graphs keyed by `(seq, kv capacity, sparse attention regime, m, verify_mode)`
    graphs: std::cell::RefCell<HashMap<Q4GraphKey, SendGraph>>,
    /// verify graph buckets that failed capture and should stay eager
    verify_graphs_broken: std::cell::RefCell<HashSet<Q4VerifyBucket>>,
    capturing: std::cell::Cell<bool>,
    /// `true` when any layer uses tiered VRAM slot streaming (`decode_graph` disabled).
    has_tiered: bool,
    graphs_broken: std::cell::Cell<bool>,
    skip: Vec<String>,
    dflash: Option<std::cell::RefCell<Q4Dflash>>,
}

type Q4GraphKey = (SeqId, usize, bool, usize, bool);
type Q4VerifyBucket = (SeqId, usize, bool, usize);

struct SendGraph(CudaGraph);
// SAFETY: a graph exec is only launched from the one thread that owns the backend at a time.
unsafe impl Send for SendGraph {}

/// Stage-segmented decode graphs: every `mark` ends one captured graph; replaying the segments back to back with
/// events in between gives the GPU time of each stage (events inside a graph do not time).
#[derive(Default)]
struct GProf {
    segs: Vec<(&'static str, SendGraph)>,
    key: Option<(SeqId, usize)>,
    acc: Vec<(&'static str, f64)>,
    replays: u32,
}

/// `TLLM_Q4_PROF=1`: sync-after-every-stage wall-clock profile of the single-token decode step.
#[derive(Default)]
struct Prof {
    last: Option<std::time::Instant>,
    acc: Vec<(&'static str, f64, u32)>,
}

/// Touch every page of the two host-side tables (the 160M-row n-gram table and `token_embd`) on a background thread, so
/// the per-token random row gathers hit the page cache instead of the disk. Disable with `TLLM_Q4_NO_PREFAULT=1`.
fn prefault_host_tables(g: &Arc<Gguf>) {
    if std::env::var_os("TLLM_Q4_NO_PREFAULT").is_some() {
        return;
    }
    let g = g.clone();
    std::thread::spawn(move || {
        let mut sink = 0u8;
        for name in ["token_embd.weight", "per_layer_token_embd.weight"] {
            let Ok(t) = g.tensor(name) else { continue };
            let Ok(raw) = g.tensor_bytes(t) else { continue };
            for i in (0..raw.len()).step_by(4096) {
                sink = sink.wrapping_add(raw[i]);
            }
        }
        std::hint::black_box(sink);
    });
}

fn bf16_row(src: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = f32::from_bits(((src[2 * i] as u32) | ((src[2 * i + 1] as u32) << 8)) << 16);
    }
}

fn rope_inv_freq(rot: usize, theta: f64) -> Vec<f64> {
    debug_assert_eq!(rot % 2, 0, "RoPE rotary dim must be even");
    (0..rot / 2).map(|i| theta.powf(-(2.0 * i as f64) / rot as f64)).collect()
}

/// Fill `[m, rot]` rows of `cos[0..rot/2] | sin[0..rot/2]` for positions `pos0 + i * stride`.
fn fill_rope_table(inv_freq: &[f64], pos0: usize, m: usize, stride: usize, out: &mut [f32]) {
    let half = inv_freq.len();
    let rot = half * 2;
    debug_assert_eq!(out.len(), m * rot);
    for r in 0..m {
        let pos = (pos0 + r * stride) as f64;
        let row = &mut out[r * rot..(r + 1) * rot];
        for (i, &freq) in inv_freq.iter().enumerate() {
            let a = pos * freq;
            row[i] = a.cos() as f32;
            row[half + i] = a.sin() as f32;
        }
    }
}

/// `[m, rot]` rows of `cos[0..rot/2] | sin[0..rot/2]` for positions `pos0 + i * stride`.
#[cfg(test)]
fn rope_table(pos0: usize, m: usize, stride: usize, rot: usize, theta: f64) -> Vec<f32> {
    let inv_freq = rope_inv_freq(rot, theta);
    let mut out = vec![0.0f32; m * rot];
    fill_rope_table(&inv_freq, pos0, m, stride, &mut out);
    out
}

impl Qwen4Backend {
    pub fn load(path: impl AsRef<std::path::Path>, cfg: Q4Config, opts: Q4LoadOpts) -> Result<Self> {
        let ctx = CudaContext::new(opts.ordinal).context("create CUDA context")?;
        // SAFETY: single stream per backend (event tracking only adds overhead and breaks graph capture).
        unsafe { ctx.disable_event_tracking() };
        let s = match ctx.new_stream() {
            Ok(ns) => ns,
            Err(_) => ctx.default_stream(),
        };
        let s2 = ctx.new_stream()?;
        let mut k = Kernels::load(&ctx)?;
        k.set_stream(s.clone());
        let qk = Q4Kernels::load(&s)?;
        let canon = crate::w4_marlin::CanonicalLinear::load(&ctx).unwrap_or_else(|e| {
            tracing::warn!("Qwen4: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
            None
        });
        let i8_moe = if canon.is_some() && crate::w4_marlin::W4MarlinKernels::i8tc_enabled() {
            crate::w4_marlin::I8MoeKernels::load(&ctx).unwrap_or_else(|e| {
                tracing::warn!("Qwen4: I8MoeKernels PTX failed to load ({e}); using legacy MoE kernels");
                None
            })
        } else {
            None
        };
        let g = Arc::new(Gguf::open(path.as_ref())?);
        prefault_host_tables(&g);
        ensure!(
            g.has_tensor("per_layer_token_embd.weight") || cfg.ple_layer.is_none(),
            "n-gram table (file 2 of 2) missing"
        );
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(load_layer(&g, &s, &cfg, i)?);
            if std::env::var_os("TLLM_Q4_TYPES").is_some() {
                let m = &layers[i].moe;
                eprintln!("layer {i}: gate {:?} up {:?} down {:?}", m.gate_ty, m.up_ty, m.down_ty);
            }
            if (i + 1) % 8 == 0 {
                tracing::info!("Qwen4: loaded {}/{} dense layers", i + 1, cfg.n_layers);
            }
        }
        let mut head = HcW {
            norm: load_vec(&g, &s, "output_hc_norm.weight")?,
            down: load_w(&g, &s, "output_hc_down.weight")?,
            up: load_w(&g, &s, "output_hc_up.weight")?,
            inject: false,
        };
        let mut lm_head = load_w(&g, &s, "output.weight")?;
        let is_shared_q8 = |m: &MoeW| {
            m.sh_gate.ty == GgmlType::Q8_0
                && m.sh_up.ty == GgmlType::Q8_0
                && m.sh_down.ty == GgmlType::Q8_0
                && cfg.n_ff_shared.is_multiple_of(32)
                && m.sh_gate.bytes.len() > 16
                && m.sh_up.bytes.len() > 16
                && m.sh_down.bytes.len() > 16
        };
        if let Some(c) = &canon {
            let mut extra = lm_head.w4_extra_bytes() as u64;
            extra = extra.saturating_add(head.down.w4_extra_bytes() as u64);
            extra = extra.saturating_add(head.up.w4_extra_bytes() as u64);
            for lw in &layers {
                for w in [&lw.hc_attn.down, &lw.hc_attn.up, &lw.hc_ffn.down, &lw.hc_ffn.up] {
                    extra = extra.saturating_add(w.w4_extra_bytes() as u64);
                }
                match &lw.mixer {
                    Mixer::Gdn(gn) => {
                        for w in [&gn.qkvz, &gn.ba, &gn.out] {
                            extra = extra.saturating_add(w.w4_extra_bytes() as u64);
                        }
                    }
                    Mixer::Attn(a) => {
                        for w in [&a.q, &a.k, &a.v, &a.o, &a.iq, &a.ik] {
                            extra = extra.saturating_add(w.w4_extra_bytes() as u64);
                        }
                    }
                }
                // Keep Q8_0 shared experts raw so the m=1 dual-stream `q4_sh_gu` + `gemv_q8` path stays valid.
                if !is_shared_q8(&lw.moe) {
                    for w in [&lw.moe.sh_gate, &lw.moe.sh_up, &lw.moe.sh_down] {
                        extra = extra.saturating_add(w.w4_extra_bytes() as u64);
                    }
                }
                if let Some(ple) = &lw.ple {
                    extra = extra.saturating_add(ple.key.w4_extra_bytes() as u64);
                    extra = extra.saturating_add(ple.value.w4_extra_bytes() as u64);
                }
            }
            let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
            if free > extra.saturating_add(2u64 << 30) {
                let mut n_rep = 0usize;
                let t0 = std::time::Instant::now();
                if c.repack(&s, &mut lm_head)? {
                    n_rep += 1;
                }
                if c.repack(&s, &mut head.down)? {
                    n_rep += 1;
                }
                if c.repack(&s, &mut head.up)? {
                    n_rep += 1;
                }
                for lw in &mut layers {
                    if c.repack(&s, &mut lw.hc_attn.down)? {
                        n_rep += 1;
                    }
                    if c.repack(&s, &mut lw.hc_attn.up)? {
                        n_rep += 1;
                    }
                    if c.repack(&s, &mut lw.hc_ffn.down)? {
                        n_rep += 1;
                    }
                    if c.repack(&s, &mut lw.hc_ffn.up)? {
                        n_rep += 1;
                    }
                    match &mut lw.mixer {
                        Mixer::Gdn(gn) => {
                            for w in [&mut gn.qkvz, &mut gn.ba, &mut gn.out] {
                                if c.repack(&s, w)? {
                                    n_rep += 1;
                                }
                            }
                        }
                        Mixer::Attn(a) => {
                            for w in [&mut a.q, &mut a.k, &mut a.v, &mut a.o, &mut a.iq, &mut a.ik] {
                                if c.repack(&s, w)? {
                                    n_rep += 1;
                                }
                            }
                        }
                    }
                    if !is_shared_q8(&lw.moe) {
                        for w in [&mut lw.moe.sh_gate, &mut lw.moe.sh_up, &mut lw.moe.sh_down] {
                            if c.repack(&s, w)? {
                                n_rep += 1;
                            }
                        }
                    }
                    if let Some(ple) = &mut lw.ple {
                        if c.repack(&s, &mut ple.key)? {
                            n_rep += 1;
                        }
                        if c.repack(&s, &mut ple.value)? {
                            n_rep += 1;
                        }
                    }
                }
                s.synchronize()?;
                if n_rep > 0 {
                    tracing::info!(
                        repacked = n_rep,
                        extra_mb = extra >> 20,
                        free_mb = free >> 20,
                        ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                        "Qwen4: canonical TLLM-W4/Compact-U8/W8/INT8 dense repack complete"
                    );
                }
            } else {
                tracing::warn!(
                    extra_mb = extra >> 20,
                    free_mb = free >> 20,
                    "Qwen4: skipping canonical dense repack (insufficient VRAM headroom)"
                );
            }
        }
        let total_vram = ctx.mem_get_info().map(|(_, t)| t as u64).unwrap_or(u64::MAX);
        let max_rows =
            if total_vram <= (28u64 << 30) { opts.max_rows.clamp(1, 128) } else { opts.max_rows.clamp(1, 2048) };
        // Load companion DFlash2 drafter before sizing routed-expert / tiered VRAM headroom.
        let dflash = match opts.draft_path.as_deref() {
            Some(dp) => match Q4Dflash::load(dp, &ctx, &s, &g, &cfg, max_rows) {
                Ok(df) => Some(std::cell::RefCell::new(df)),
                Err(e) => {
                    tracing::warn!(
                        "Qwen4: failed to load companion DFlash draft {}: {e:#}; continuing without DFlash",
                        dp.display()
                    );
                    None
                }
            },
            None => None,
        };
        // ---- routed experts: UnifiedMoeLayer::Resident (single copy) when they fit, else Tiered ----
        let (d, nff, n_exp) = (cfg.hidden, cfg.n_ff_exp, cfg.n_experts);
        let ng_cap = opts.max_context.max(cfg.idx_budget) / cfg.idx_ratio + 2;
        let sel_rows = max_rows.clamp(1, SEL_ROWS);
        let scratch_est_bytes = {
            let f_bytes = |n: usize| (n.max(1) as u64) * 4;
            let a_bytes = |n: usize| ((n / 32).max(1) as u64) * 40;
            let hcd = cfg.hc_dim();
            let kv = cfg.kv_row();
            let tiles_len = (n_exp + (max_rows * cfg.top_k).div_ceil(GROUP_NT) + 1) * 4;
            f_bytes(max_rows * hcd) * 5
                + f_bytes(max_rows * d) * 4
                + f_bytes(max_rows * (cfg.hc_lr + cfg.hc) + max_rows * cfg.hc_lr + max_rows * cfg.hc)
                + f_bytes(max_rows.clamp(1, HC_FUSED_MAX_M) * (8 * (cfg.hc_lr + cfg.hc) + 8))
                + f_bytes(max_rows * (cfg.conv_dim() + cfg.value_dim()) + max_rows * cfg.conv_dim())
                + f_bytes(max_rows * cfg.value_dim() + max_rows * 2 * cfg.gdn_v_heads)
                + f_bytes(max_rows * cfg.n_heads * 2 * cfg.head_dim + max_rows * kv * 2)
                + f_bytes(max_rows * cfg.n_heads * cfg.head_dim * 2)
                + f_bytes(max_rows * cfg.idx_heads * cfg.idx_dim + max_rows * cfg.idx_dim)
                + f_bytes(max_rows * cfg.rot + max_rows.max(max_rows / cfg.idx_ratio + 2) * cfg.rot)
                + f_bytes(max_rows * n_exp + max_rows * cfg.top_k * 2)
                + f_bytes(max_rows * cfg.top_k * nff * 2)
                + f_bytes(max_rows * cfg.n_ff_shared * 3 + max_rows)
                + f_bytes(max_rows * cfg.ple_head_dim * (cfg.ple_ngram - 1) * cfg.ple_heads_per)
                + f_bytes(max_rows * hcd * 2 + hcd + cfg.vocab)
                + f_bytes(sel_rows * cfg.n_sel() + sel_rows * ng_cap)
                + f_bytes(max_rows * cfg.top_k * d + tiles_len + max_rows * cfg.top_k + max_rows)
                + a_bytes(max_rows * hcd)
                + a_bytes(max_rows * d)
                + a_bytes(max_rows * cfg.hc_lr)
                + a_bytes(max_rows * cfg.value_dim().max(cfg.n_heads * cfg.head_dim))
                + a_bytes(max_rows * cfg.n_ff_shared)
                + a_bytes(max_rows * cfg.top_k * nff)
        };
        let mut peak_per_raw = 0usize;
        let mut layer_i8_need = vec![0u64; cfg.n_layers];
        let mut first_skip: Option<(usize, GgmlType, GgmlType, GgmlType)> = None;
        for il in 0..cfg.n_layers {
            let p = format!("blk.{il}");
            let g_t = g.tensor(&format!("{p}.ffn_gate_exps.weight"))?;
            let u_t = g.tensor(&format!("{p}.ffn_up_exps.weight"))?;
            let d_t = g.tensor(&format!("{p}.ffn_down_exps.weight"))?;
            let (gn_in, gn_out) = (g_t.dims[0] as usize, g_t.dims[1] as usize);
            let (un_in, un_out) = (u_t.dims[0] as usize, u_t.dims[1] as usize);
            let (dn_in, dn_out) = (d_t.dims[0] as usize, d_t.dims[1] as usize);
            peak_per_raw = peak_per_raw
                .max(g_t.ty.bytes_for((gn_in * gn_out) as u64))
                .max(u_t.ty.bytes_for((un_in * un_out) as u64))
                .max(d_t.ty.bytes_for((dn_in * dn_out) as u64));
            let can_i8 = canon.is_some()
                && i8_moe.is_some()
                && n_exp <= 512
                && supports_i8_moe(g_t.ty, gn_in)
                && supports_i8_moe(u_t.ty, un_in)
                && supports_i8_moe(d_t.ty, dn_in);
            if can_i8 {
                let bg = i8_expert_bytes(g_t.ty, gn_in, gn_out, n_exp);
                let bu = i8_expert_bytes(u_t.ty, un_in, un_out, n_exp);
                let bd = i8_expert_bytes(d_t.ty, dn_in, dn_out, n_exp);
                layer_i8_need[il] = (bg + bu + bd + 3 * 3 * n_exp * std::mem::size_of::<u64>()) as u64;
            } else if first_skip.is_none() {
                first_skip = Some((il, g_t.ty, u_t.ty, d_t.ty));
            }
        }
        if canon.is_some() && i8_moe.is_some() && n_exp > 512 {
            tracing::warn!(
                n_experts = n_exp,
                "Qwen4: skipping TLLM-INT8 MoE (tllm_i8_moe_sort requires n_experts <= 512)"
            );
        } else if let (Some(_), Some(_), Some((il, gt, ut, dt))) = (&canon, &i8_moe, first_skip) {
            tracing::info!(
                layer = il,
                gate = ?gt,
                up = ?ut,
                down = ?dt,
                "Qwen4: falling back to legacy raw MoE kernels for unsupported expert quant types"
            );
        }

        let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
        let tiered_reserve =
            std::env::var("TLLM_Q4_TIERED_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512) << 20;
        let tiered_slots_override = std::env::var("TLLM_Q4_TIERED_SLOTS").ok().and_then(|v| v.parse::<usize>().ok());
        let min_reserve = tiered_reserve
            .saturating_add(scratch_est_bytes)
            .saturating_add((3 * n_exp * std::mem::size_of::<u64>() * cfg.n_layers) as u64)
            .saturating_add((peak_per_raw + 64) as u64);
        let reserve = match std::env::var("TLLM_Q4_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
            Some(mb) => mb << 20,
            None => (2048u64 << 20).max(min_reserve),
        };
        let mut budget = match std::env::var("TLLM_Q4_EXPERT_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
            Some(mb) => mb << 20,
            None => free.saturating_sub(reserve),
        };
        let mut repack_tmp =
            if canon.is_some() && i8_moe.is_some() && peak_per_raw > 0 && layer_i8_need.iter().any(|&b| b > 0) {
                Some(s.alloc_zeros::<u8>(peak_per_raw + 64)?)
            } else {
                None
            };
        let t0_exp = std::time::Instant::now();
        let mut n_res_unified = 0usize;
        let mut n_tiered = 0usize;
        let mut n_res_raw = 0usize;
        let mut tiered_logged = false;
        for (il, lw) in layers.iter_mut().enumerate() {
            let p = format!("blk.{il}");
            let g_name = format!("{p}.ffn_gate_exps.weight");
            let u_name = format!("{p}.ffn_up_exps.weight");
            let d_name = format!("{p}.ffn_down_exps.weight");
            let need_i8 = layer_i8_need[il];
            let experts = if need_i8 > 0 {
                let can = canon.as_ref().context("missing CanonicalLinear for TLLM-INT8 MoE")?;
                let tmp = repack_tmp.as_mut().context("missing repack temp buffer for TLLM-INT8 MoE")?;
                if need_i8 <= budget {
                    budget -= need_i8;
                    let u_gate = load_resident_i8_matrix(&g, &s, &can.k, &g_name, tmp)?;
                    let u_up = load_resident_i8_matrix(&g, &s, &can.k, &u_name, tmp)?;
                    let u_down = load_resident_i8_matrix(&g, &s, &can.k, &d_name, tmp)?;
                    let tracker = SlotTracker::new(n_exp, 0, TieredSlotPolicy::default());
                    let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                    n_res_unified += 1;
                    MoeExperts::ResidentUnified(um)
                } else {
                    budget = 0;
                    let rem_tiered = layer_i8_need[il..].iter().filter(|&&b| b > 0).count();
                    let g_t = g.tensor(&g_name)?;
                    let u_t = g.tensor(&u_name)?;
                    let d_t = g.tensor(&d_name)?;
                    let slot_bytes = (crate::w4_marlin::W4MarlinKernels::i8tc_bytes(g_t.ty, d, nff)
                        + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(u_t.ty, d, nff)
                        + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(d_t.ty, nff, d))
                        as u64;
                    let ptr_table_bytes = (3 * n_exp * std::mem::size_of::<u64>() * rem_tiered.max(1)) as u64;
                    let headroom = tiered_reserve
                        .saturating_add(scratch_est_bytes)
                        .saturating_add(ptr_table_bytes)
                        .saturating_add(slot_bytes);
                    let cur_free = ctx.mem_get_info()?.0 as u64;
                    ensure!(
                        cur_free > headroom.saturating_add(slot_bytes),
                        "Qwen4: layer {il} tiered experts need at least {:.1} MiB for 1 VRAM slot \
                         + {:.1} MiB headroom, but only {:.1} MiB VRAM is free",
                        slot_bytes as f64 / (1u64 << 20) as f64,
                        headroom as f64 / (1u64 << 20) as f64,
                        cur_free as f64 / (1u64 << 20) as f64
                    );
                    let pool_budget = cur_free.saturating_sub(headroom);
                    let per_layer_budget = pool_budget / (rem_tiered.max(1) as u64);
                    let n_slots = match tiered_slots_override {
                        Some(ov) => ov.clamp(1, n_exp),
                        None => ((per_layer_budget / slot_bytes.max(1)) as usize).clamp(1, n_exp),
                    };
                    if !tiered_logged {
                        tiered_logged = true;
                        tracing::info!(
                            first_layer = il,
                            rem_tiered,
                            n_slots,
                            top_k = cfg.top_k,
                            slot_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                            free_mib = format_args!("{:.1}", cur_free as f64 / (1u64 << 20) as f64),
                            headroom_mib = format_args!("{:.1}", headroom as f64 / (1u64 << 20) as f64),
                            "Qwen4: falling back to UnifiedMoeLayer::Tiered (pinned host RAM + bounded VRAM slots)"
                        );
                        if n_slots < cfg.top_k {
                            tracing::warn!(
                                n_slots,
                                top_k = cfg.top_k,
                                "Qwen4: tiered VRAM slots < top_k; single-token decode will split into waves"
                            );
                        }
                    }
                    let u_gate = load_tiered_i8_matrix(&g, &ctx, &s, &can.k, &g_name, n_slots, tmp)?;
                    let u_up = load_tiered_i8_matrix(&g, &ctx, &s, &can.k, &u_name, n_slots, tmp)?;
                    let u_down = load_tiered_i8_matrix(&g, &ctx, &s, &can.k, &d_name, n_slots, tmp)?;
                    let tracker = SlotTracker::new(n_exp, n_slots, TieredSlotPolicy::default());
                    let um = UnifiedMoeLayer::new(Some(u_gate), u_up, u_down, tracker);
                    n_tiered += 1;
                    MoeExperts::Tiered(Box::new(std::cell::RefCell::new(um)))
                }
            } else {
                let need_raw = (expert_bytes(&g, &g_name)?
                    + expert_bytes(&g, &u_name)?
                    + expert_bytes(&g, &d_name)?
                    + 3 * n_exp * std::mem::size_of::<u64>()) as u64;
                budget = budget.saturating_sub(need_raw);
                n_res_raw += 1;
                MoeExperts::ResidentRaw {
                    gate: load_experts(&g, &s, &g_name)?,
                    up: load_experts(&g, &s, &u_name)?,
                    down: load_experts(&g, &s, &d_name)?,
                }
            };
            lw.moe.experts = experts;
            if (il + 1) % 8 == 0 {
                tracing::info!("Qwen4: loaded experts {}/{} layers", il + 1, cfg.n_layers);
            }
        }
        drop(repack_tmp);
        if n_res_unified > 0 || n_tiered > 0 {
            tracing::info!(
                resident_unified = n_res_unified,
                tiered = n_tiered,
                raw_fallback = n_res_raw,
                ms = format_args!("{:.1}", t0_exp.elapsed().as_secs_f64() * 1e3),
                "Qwen4: UnifiedMoeLayer expert setup complete"
            );
        }
        let has_i8_experts = i8_moe.is_some()
            && layers.iter().any(|lw| matches!(lw.moe.experts, MoeExperts::ResidentUnified(_) | MoeExperts::Tiered(_)));
        let sc = Scratch::new(&s, &cfg, max_rows, opts.max_context, has_i8_experts)?;
        let rope_inv_freq = rope_inv_freq(cfg.rot, cfg.rope_theta);
        Ok(Self {
            cfg,
            ctx,
            s,
            s2,
            k,
            qk,
            canon,
            i8_moe,
            layers,
            head,
            lm_head,
            rope_inv_freq,
            gguf: g,
            seqs: HashMap::new(),
            sc: std::cell::RefCell::new(Some(sc)),
            max_context: opts.max_context,
            max_rows,
            group_min: match std::env::var("TLLM_Q4_GROUP_MIN").ok().and_then(|v| v.parse::<usize>().ok()) {
                Some(0) => usize::MAX,
                Some(v) => v,
                None => 16,
            },
            mma16_min: std::env::var("TLLM_Q4_MMA16_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1024),
            trace: std::cell::Cell::new(false),
            prof: std::env::var("TLLM_Q4_PROF").is_ok().then(Default::default),
            gprof: std::env::var("TLLM_Q4_GPROF").is_ok().then(Default::default),
            graphs: Default::default(),
            verify_graphs_broken: Default::default(),
            capturing: std::cell::Cell::new(false),
            has_tiered: n_tiered > 0,
            graphs_broken: std::cell::Cell::new(false),
            skip: std::env::var("TLLM_Q4_SKIP").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default(),
            dflash,
        })
    }

    fn new_state(&self) -> Result<SeqState> {
        let c = &self.cfg;
        let mut gdn = Vec::new();
        for r in &c.recurrent {
            if *r {
                gdn.push(GdnState {
                    s: self.s.alloc_zeros::<f32>(c.gdn_v_heads * c.gdn_dim * c.gdn_dim)?,
                    conv: self.s.alloc_zeros::<f32>(c.conv_dim() * (c.conv_k - 1))?,
                });
            }
        }
        let ple_hist = match c.ple_layer {
            Some(_) => Some(self.s.alloc_zeros::<f32>((c.ple_conv_k - 1) * c.ple_ngram * c.hc_dim())?),
            None => None,
        };
        Ok(SeqState { len: 0, gdn, kv: Vec::new(), cap: 0, ple_hist, ple_prev: vec![c.ple_eos; c.ple_ngram - 1] })
    }

    fn reset_state(&self, st: &mut SeqState) -> Result<()> {
        for g in &mut st.gdn {
            self.s.memset_zeros(&mut g.s)?;
            self.s.memset_zeros(&mut g.conv)?;
        }
        if let Some(h) = st.ple_hist.as_mut() {
            self.s.memset_zeros(h)?;
        }
        st.ple_prev = vec![self.cfg.ple_eos; self.cfg.ple_ngram - 1];
        st.len = 0;
        Ok(())
    }

    /// Make the per-layer KV / indexer buffers hold `need` tokens (copying the old contents).
    fn ensure_cap(&self, st: &mut SeqState, need: usize) -> Result<()> {
        if need <= st.cap {
            return Ok(());
        }
        let c = &self.cfg;
        let new_cap = need.next_multiple_of(1024).max(st.cap * 2).min(c.max_context.max(need));
        let kvr = c.kv_row();
        let groups = new_cap / c.idx_ratio + 1;
        let mut kv = Vec::with_capacity(c.n_attn_layers());
        for li in 0..c.n_attn_layers() {
            let mut nl = KvLayer {
                k: self.s.alloc_zeros::<u16>(new_cap * kvr)?,
                v: self.s.alloc_zeros::<u16>(new_cap * kvr)?,
                raw: self.s.alloc_zeros::<f32>(new_cap * c.idx_dim)?,
                pooled: self.s.alloc_zeros::<f32>(groups * c.idx_dim)?,
            };
            if let Some(old) = st.kv.get(li) {
                let n = st.cap;
                self.s.memcpy_dtod(&old.k.slice(0..n * kvr), &mut nl.k.slice_mut(0..n * kvr))?;
                self.s.memcpy_dtod(&old.v.slice(0..n * kvr), &mut nl.v.slice_mut(0..n * kvr))?;
                self.s.memcpy_dtod(&old.raw.slice(0..n * c.idx_dim), &mut nl.raw.slice_mut(0..n * c.idx_dim))?;
                let og = n / c.idx_ratio + 1;
                self.s
                    .memcpy_dtod(&old.pooled.slice(0..og * c.idx_dim), &mut nl.pooled.slice_mut(0..og * c.idx_dim))?;
            }
            kv.push(nl);
        }
        st.kv = kv;
        st.cap = new_cap;
        Ok(())
    }

    fn ensure_state(&mut self, seq: SeqId, start_pos: usize) -> Result<SeqState> {
        let mut st = match self.seqs.remove(&seq) {
            Some(st) => st,
            None => self.new_state()?,
        };
        if st.len == start_pos {
            return Ok(st);
        }
        if start_pos == 0 {
            self.reset_state(&mut st)?;
            return Ok(st);
        }
        bail!(
            "Qwen4 recurrent state of seq {seq} is at position {} but the forward starts at {start_pos}: \
             it cannot be rebuilt from a prefix-cache hit (run with prefix caching off)",
            st.len
        )
    }

    // ---- host-side input gathers ------------------------------------------------------------

    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let t = self.gguf.tensor("token_embd.weight")?;
        let raw = self.gguf.tensor_bytes(t)?;
        let d = self.cfg.hidden;
        let rb = t.ty.bytes_for(d as u64);
        let mut out = vec![0.0f32; tokens.len() * d];
        for (i, &tok) in tokens.iter().enumerate() {
            ensure!((tok as usize) < self.cfg.vocab, "token {tok} out of range");
            let src = &raw[tok as usize * rb..(tok as usize + 1) * rb];
            if t.ty == GgmlType::BF16 {
                bf16_row(src, &mut out[i * d..(i + 1) * d]);
            } else {
                ops::dequant_gguf_row(t.ty, src, &mut out[i * d..(i + 1) * d])?;
            }
        }
        Ok(out)
    }

    /// PLE rows `[tokens, n_heads * head_dim]`: the n-gram hash of every token over its window, 16 table rows each.
    fn ple_rows(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let t = self.gguf.tensor("per_layer_token_embd.weight")?;
        let raw = self.gguf.tensor_bytes(t)?;
        let hd = c.ple_head_dim;
        let rb = t.ty.bytes_for(hd as u64);
        let n_heads = (c.ple_ngram - 1) * c.ple_heads_per;
        let eos = c.ple_eos as u64;
        let n_prev = c.ple_ngram - 1;
        let mut out = vec![0.0f32; tokens.len() * n_heads * hd];
        let mut hist_stack = [0u64; 16];
        let mut hist_vec: Vec<u64>;
        let hist: &mut [u64] = if n_prev <= hist_stack.len() {
            for (d, &x) in hist_stack[..n_prev].iter_mut().zip(st.ple_prev.iter()) {
                *d = x as u64;
            }
            &mut hist_stack[..n_prev]
        } else {
            hist_vec = st.ple_prev.iter().map(|&x| x as u64).collect();
            &mut hist_vec
        };
        let mut ctx_stack = [0u64; 16];
        let mut ctx_vec = if c.ple_ngram > ctx_stack.len() { vec![0u64; c.ple_ngram] } else { Vec::new() };
        for (i, &tok) in tokens.iter().enumerate() {
            let ctx: &mut [u64] =
                if c.ple_ngram <= ctx_stack.len() { &mut ctx_stack[..c.ple_ngram] } else { &mut ctx_vec };
            ctx[0] = tok as u64;
            let mut cut = false;
            for s in 1..c.ple_ngram {
                let p = hist[n_prev - s];
                cut = cut || p == eos;
                ctx[s] = if cut { eos } else { p };
            }
            for n in 2..=c.ple_ngram {
                let mut mixed = ctx[0].wrapping_mul(c.ple_mult[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(c.ple_mult[j]);
                }
                let base = (n - 2) * c.ple_heads_per;
                for gi in 0..c.ple_heads_per {
                    let h = base + gi;
                    let row = (mixed % c.ple_vocab[h] + c.ple_offsets[h]) as usize;
                    let src = &raw[row * rb..(row + 1) * rb];
                    let dst = &mut out[(i * n_heads + h) * hd..(i * n_heads + h + 1) * hd];
                    if t.ty == GgmlType::BF16 {
                        bf16_row(src, dst);
                    } else {
                        ops::dequant_gguf_row(t.ty, src, dst)?;
                    }
                }
            }
            if n_prev > 0 {
                hist.rotate_left(1);
                hist[n_prev - 1] = tok as u64;
            }
        }
        for (d, &x) in st.ple_prev.iter_mut().zip(hist.iter()) {
            *d = x as u32;
        }
        Ok(out)
    }

    // ---- kernels ------------------------------------------------------------------------------

    /// Debug aid (`TLLM_Q4_TRACE=<layer>`): print the sum of the first `n` floats of `buf`.
    fn dbg(&self, label: &str, buf: &CudaSlice<f32>, n: usize) {
        if !self.trace.get() || self.capturing.get() {
            return;
        }
        let _ = self.s.synchronize();
        let mut h = vec![0.0f32; n];
        if self.s.memcpy_dtoh(&buf.slice(0..n), &mut h).is_ok() {
            let sum: f64 = h.iter().map(|&x| x as f64).sum();
            eprintln!("TRACE   {label} sum={sum:.4} first={:?}", &h[..3.min(n)]);
        }
    }

    /// Ablation profile (`TLLM_Q4_SKIP=gdn,moe,...`): stages named there are not launched (garbage output, but the
    /// decode time without them is the time they cost).
    fn skip(&self, stage: &str) -> bool {
        self.skip.iter().any(|s| s == stage)
    }

    /// Quantize `n` floats of `x` into `ActQ8` blocks (the int8 operand of the dp4a GEMVs).
    fn quant(&self, a: &mut CudaSlice<u8>, x: &CudaSlice<f32>, n: usize) -> Result<()> {
        self.k.quantize_act_q8(a, x, (n / 32) as u32)
    }

    /// Fused `a_mid = ActQ8(silu(mid) * mid_up)` replacing `silu_inplace + mul_assign + quant`
    /// (`-2` kernel launches and `-2` full DRAM/L2 passes per MoE layer). Falls back to the unfused
    /// sequence only when `TLLM_Q4_TRACE` is actively inspecting `sc.mid`.
    fn silu_mul_quant_q8(&self, sc: &mut Scratch, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        debug_assert!(n.is_multiple_of(32), "ActQ8 element count {n} must be a multiple of 32");
        if self.trace.get() && !self.capturing.get() {
            self.k.silu_inplace(&mut sc.mid, n as u32)?;
            self.k.mul_assign(&mut sc.mid, &sc.mid_up, n as u32)?;
            return self.quant(&mut sc.a_mid, &sc.mid, n);
        }
        let n_elems = n as u32;
        let n_blocks = n_elems >> 5;
        let mut lb = self.s.launch_builder(&self.qk.silu_mul_quant_q8);
        lb.arg(&mut sc.a_mid).arg(&sc.mid).arg(&sc.mid_up).arg(&n_elems);
        // SAFETY: `sc.a_mid` holds at least `n / 32` 40-byte ActQ8 blocks; `sc.mid` and `sc.mid_up`
        // hold at least `n` floats; CTA = 128 threads (4 warps = 4 blocks/CTA).
        unsafe { lb.launch(cfg1((n_blocks.div_ceil(4), 1), 128)) }?;
        Ok(())
    }

    /// `y = W x`; for `m <= 16` the pre-quantized `act` (`ActQ8`) of `x` feeds the dp4a / `mmvq` / `TLLM-INT8` paths.
    fn mm(
        &self,
        w: &QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        act: &CudaSlice<u8>,
        m: usize,
    ) -> Result<()> {
        let a = if (1..=16).contains(&m) && w.n_in.is_multiple_of(32) && act.len() >= m * (w.n_in / 32) * 40 {
            Some(act)
        } else {
            None
        };
        if let Some(c) = &self.canon {
            if c.try_matmul(&self.k, w, y, x, a, m as u32)? {
                return Ok(());
            }
        }
        w.matmul(&self.k, y, x, a, m as u32)
    }

    /// Profile mark: attribute the time since the previous mark to `label` (only with `TLLM_Q4_PROF`).
    fn mark(&self, label: &'static str) {
        if let Some(g) = self.gprof.as_ref() {
            if self.capturing.get() {
                if let Ok(Some(gr)) = self.s.end_capture(sys::CUgraphInstantiate_flags(0)) {
                    g.borrow_mut().segs.push((label, SendGraph(gr)));
                }
                let _ = self.s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
            }
            return;
        }
        let Some(p) = self.prof.as_ref() else { return };
        let _ = self.s.synchronize();
        let now = std::time::Instant::now();
        let mut p = p.borrow_mut();
        if let Some(l) = p.last {
            let dt = now.duration_since(l).as_secs_f64() * 1e3;
            match p.acc.iter_mut().find(|e| e.0 == label) {
                Some(e) => {
                    e.1 += dt;
                    e.2 += 1;
                }
                None => p.acc.push((label, dt, 1)),
            }
        }
        p.last = Some(std::time::Instant::now());
    }

    /// `TLLM_Q4_GPROF`: capture (once per sequence / capacity) the stage-segmented decode graphs, then replay them
    /// back to back with events in between.
    fn gprof_step(&self, sc: &mut Scratch, seq: SeqId, st: &mut SeqState, start_pos: usize) -> Result<()> {
        let Some(g) = self.gprof.as_ref() else { return Ok(()) };
        let key = (seq, st.cap);
        if g.borrow().key != Some(key) {
            g.borrow_mut().segs.clear();
            self.capturing.set(true);
            self.s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
            let r = self.device_step(sc, st, start_pos, 1, true, false);
            let last = self.s.end_capture(sys::CUgraphInstantiate_flags(0));
            self.capturing.set(false);
            r?;
            if let Some(gr) = last? {
                g.borrow_mut().segs.push(("tail", SendGraph(gr)));
            }
            g.borrow_mut().key = Some(key);
        }
        let mut gm = g.borrow_mut();
        let gm = &mut *gm;
        let n = gm.segs.len();
        let flags = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
        let evs: Vec<_> = (0..=n).map(|_| self.ctx.new_event(flags)).collect::<Result<_, _>>()?;
        evs[0].record(&self.s)?;
        for (i, (_, gr)) in gm.segs.iter().enumerate() {
            gr.0.launch()?;
            evs[i + 1].record(&self.s)?;
        }
        self.s.synchronize()?;
        gm.replays += 1;
        for (i, (label, _)) in gm.segs.iter().enumerate() {
            let ms = evs[i].elapsed_ms(&evs[i + 1])? as f64;
            match gm.acc.iter_mut().find(|e| e.0 == *label) {
                Some(e) => e.1 += ms,
                None => gm.acc.push((label, ms)),
            }
        }
        Ok(())
    }

    fn prof_report(&self) {
        if let Some(g) = self.gprof.as_ref() {
            let mut g = g.borrow_mut();
            if g.replays > 0 {
                let tot: f64 = g.acc.iter().map(|e| e.1).sum::<f64>() / g.replays as f64;
                eprintln!("GPROF {} replays, {tot:.3} ms/step on the GPU", g.replays);
                for (l, t) in &g.acc {
                    eprintln!(
                        "GPROF {l:>14} {:8.1} us/step  {:4.1}%",
                        t / g.replays as f64 * 1e3,
                        t / g.replays as f64 / tot * 100.0
                    );
                }
                g.acc.clear();
                g.replays = 0;
            }
        }
        if let Some(p) = self.prof.as_ref() {
            let mut p = p.borrow_mut();
            let tot: f64 = p.acc.iter().map(|e| e.1).sum();
            eprintln!("PROF total {tot:.2} ms");
            for (l, t, n) in &p.acc {
                eprintln!(
                    "PROF {l:>14} {t:8.2} ms  {n:5} calls  {:6.1} us/call  {:4.1}%",
                    t * 1e3 / *n as f64,
                    t / tot * 100.0
                );
            }
            p.acc.clear();
            p.last = None;
        }
    }

    fn hc_mix(&self, sc: &mut Scratch, w: &HcW, m: usize) -> Result<()> {
        let c = &self.cfg;
        static HC_FUSED_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let hc_fused = *HC_FUSED_ON.get_or_init(|| std::env::var("TLLM_Q4_HC_FUSED").map_or(true, |v| v != "0"));
        if hc_fused
            && (1..=HC_FUSED_MAX_M).contains(&m)
            && m <= self.max_rows
            && c.hc == 4
            && c.hidden == 2048
            && c.hc_lr == 256
            && !self.trace.get()
            && w.down.n_in == 8192
            && w.up.n_in == 256
            && w.up.n_out == 8192
            && w.down.n_out == c.hc_lr + if w.inject { c.hc } else { 0 }
            && w.down.out_scale == 1.0
            && w.up.out_scale == 1.0
        {
            if let (Some(can), Some(d_i8), Some(u_i8)) = (&self.canon, w.down.i8tc.as_ref(), w.up.i8tc.as_ref()) {
                if !d_i8.is_sb
                    && !u_i8.is_sb
                    && crate::w4_marlin::W4MarlinKernels::hc_fused_idx(d_i8.kind).is_some()
                    && crate::w4_marlin::W4MarlinKernels::hc_fused_idx(u_i8.kind).is_some()
                {
                    can.k.launch_hc_norm_down_m1(&self.s, &mut sc.hc_cnp, &mut sc.hc_cns, &sc.res, &w.norm, d_i8, m)?;
                    self.mark("k_hc_norm_down");
                    can.k.launch_hc_act_up_mix_m1(
                        &self.s,
                        &mut sc.mixed,
                        &mut sc.a_mixed,
                        &mut sc.injw,
                        &sc.hc_cnp,
                        &sc.hc_cns,
                        &sc.res,
                        &w.norm,
                        u_i8,
                        w.down.n_out,
                        w.inject,
                        c.eps,
                        m,
                    )?;
                    self.mark("k_hc_act_up_mix");
                    return Ok(());
                }
            }
        }
        let (d, hc) = (c.hidden as u32, c.hc as u32);
        let s = &self.s;
        let eps = c.eps;
        {
            let mut lb = s.launch_builder(&self.qk.hc_norm);
            lb.arg(&mut sc.xn).arg(&mut sc.a_xn).arg(&sc.res).arg(&w.norm).arg(&d).arg(&hc).arg(&eps);
            // SAFETY: the kernel reads/writes within [m, hc, d] buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1(((m * c.hc) as u32, 1), 256)) }?;
        }
        self.mark("k_hc_norm");
        self.dbg("hc_norm", &sc.xn, m * c.hc_dim());
        self.mm(&w.down, &mut sc.lo_inj, &sc.xn, &sc.a_xn, m)?;
        self.mark("k_hc_down");
        {
            let lo_dim = c.hc_lr as u32;
            let hc_arg = if w.inject { hc } else { 0 };
            let stride = w.down.n_out as u32;
            let inv_hc = 1.0 / c.hc as f32;
            let mut lb = s.launch_builder(&self.qk.hc_act);
            lb.arg(&mut sc.lo)
                .arg(&mut sc.a_lo)
                .arg(&mut sc.injw)
                .arg(&sc.lo_inj)
                .arg(&lo_dim)
                .arg(&hc_arg)
                .arg(&stride)
                .arg(&inv_hc);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        }
        self.mark("k_hc_act");
        self.mm(&w.up, &mut sc.gate, &sc.lo, &sc.a_lo, m)?;
        self.mark("k_hc_up");
        self.dbg("hc_gate", &sc.gate, m * c.hc_dim());
        {
            let mut lb = s.launch_builder(&self.qk.hc_mix);
            lb.arg(&mut sc.mixed).arg(&mut sc.a_mixed).arg(&sc.xn).arg(&sc.gate).arg(&d).arg(&hc);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1(((c.hidden as u32).div_ceil(256), m as u32), 256)) }?;
        }
        self.mark("k_hc_mix");
        self.dbg("hc_mixed", &sc.mixed, m * c.hidden);
        if w.inject {
            self.dbg("hc_inject_w", &sc.injw, m * c.hc);
        }
        Ok(())
    }

    /// FFN-branch combine: the routed output plus the gated shared expert, scattered into the hc streams.
    fn hc_combine_ffn(&self, sc: &mut Scratch, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, hc) = (c.hidden as u32, c.hc as u32);
        let mut lb = self.s.launch_builder(&self.qk.hc_combine2);
        lb.arg(&mut sc.res).arg(&sc.blk).arg(&sc.shout).arg(&sc.sgl).arg(&sc.injw).arg(&d).arg(&hc);
        // SAFETY: buffers sized for `rows >= m`.
        unsafe { lb.launch(cfg1(((c.hidden as u32).div_ceil(256), m as u32), 256)) }?;
        Ok(())
    }

    fn hc_combine(&self, sc: &mut Scratch, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, hc) = (c.hidden as u32, c.hc as u32);
        let mut lb = self.s.launch_builder(&self.qk.hc_combine);
        lb.arg(&mut sc.res).arg(&sc.blk).arg(&sc.injw).arg(&d).arg(&hc);
        // SAFETY: buffers sized for `rows >= m`.
        unsafe { lb.launch(cfg1(((c.hidden as u32).div_ceil(256), m as u32), 256)) }?;
        Ok(())
    }

    fn run_ple(&self, sc: &mut Scratch, w: &PleW, st: &mut SeqState, m: usize, verify_mode: bool) -> Result<()> {
        let c = &self.cfg;
        let ple_in = w.key.n_in;
        let ple_act = if w.key.n_in == w.value.n_in
            && ple_in.is_multiple_of(32)
            && ple_in <= c.hidden
            && (w.key.i8tc.is_some() || w.value.i8tc.is_some())
        {
            self.quant(&mut sc.a_mixed, &sc.ple_emb, m * ple_in)?;
            Some(&sc.a_mixed)
        } else {
            None
        };
        let ple_k_done = if let Some(can) = &self.canon {
            can.try_matmul(&self.k, &w.key, &mut sc.ple_key, &sc.ple_emb, ple_act, m as u32)?
        } else {
            false
        };
        if !ple_k_done {
            w.key.matmul(&self.k, &mut sc.ple_key, &sc.ple_emb, ple_act, m as u32)?;
        }
        let ple_v_done = if let Some(can) = &self.canon {
            can.try_matmul(&self.k, &w.value, &mut sc.ple_val, &sc.ple_emb, ple_act, m as u32)?
        } else {
            false
        };
        if !ple_v_done {
            w.value.matmul(&self.k, &mut sc.ple_val, &sc.ple_emb, ple_act, m as u32)?;
        }
        let (d, hc, eps) = (c.hidden as u32, c.hc as u32, c.eps);
        {
            let mut lb = self.s.launch_builder(&self.qk.ple_pre);
            lb.arg(&mut sc.ple_gated).arg(&mut sc.ple_normed).arg(&sc.ple_key).arg(&sc.ple_val).arg(&sc.res);
            lb.arg(&w.norm_key).arg(&w.norm_query).arg(&w.norm_conv).arg(&d).arg(&hc).arg(&eps);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        }
        if verify_mode {
            if let Some(df_cell) = self.dflash.as_ref() {
                let mut df = df_cell.borrow_mut();
                if let Some(dst) = df.rb.ple_normed.as_mut() {
                    let n = m * c.hc_dim();
                    self.s.memcpy_dtod(&sc.ple_normed.slice(0..n), &mut dst.slice_mut(0..n))?;
                }
            }
        }
        let hist = st.ple_hist.as_mut().context("PLE history missing")?;
        let (cd, k, dil) = (c.hc_dim() as u32, c.ple_conv_k as u32, c.ple_ngram as u32);
        {
            let mut lb = self.s.launch_builder(&self.qk.ple_conv);
            lb.arg(&mut sc.res)
                .arg(&sc.ple_gated)
                .arg(&sc.ple_normed)
                .arg(&*hist)
                .arg(&w.conv)
                .arg(&cd)
                .arg(&k)
                .arg(&dil);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((cd.div_ceil(256), m as u32), 256)) }?;
        }
        {
            let rows = m as u32;
            let hlen = (k - 1) * dil;
            let mut lb = self.s.launch_builder(&self.qk.ple_hist);
            lb.arg(hist).arg(&sc.ple_normed).arg(&rows).arg(&cd).arg(&hlen);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((cd.div_ceil(256), 1), 256)) }?;
        }
        Ok(())
    }

    fn run_gdn(
        &self,
        sc: &mut Scratch,
        w: &GdnW,
        gs: &mut GdnState,
        gi: usize,
        m: usize,
        verify_mode: bool,
    ) -> Result<()> {
        let c = &self.cfg;
        let (cd, vd) = (c.conv_dim() as u32, c.value_dim());
        let stride = (c.conv_dim() + vd) as u32;
        self.mm(&w.qkvz, &mut sc.big, &sc.mixed, &sc.a_mixed, m)?;
        self.mm(&w.ba, &mut sc.ba, &sc.mixed, &sc.a_mixed, m)?;
        self.mark("gdn_proj");
        self.dbg("qkvz", &sc.big, m * stride as usize);
        self.dbg("ba", &sc.ba, m * 2 * c.gdn_v_heads);
        let kk = c.conv_k as u32;
        {
            let mut lb = self.s.launch_builder(&self.qk.gdn_conv);
            let upd = u32::from(m == 1);
            lb.arg(&mut sc.conv_out)
                .arg(&sc.big)
                .arg(&w.conv)
                .arg(&mut gs.conv)
                .arg(&cd)
                .arg(&kk)
                .arg(&stride)
                .arg(&upd);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((cd.div_ceil(128), m as u32), 128)) }?;
        }
        if m > 1 {
            // (a single-row step shifts the history inside the conv kernel)
            let rows = m as u32;
            let mut lb = self.s.launch_builder(&self.qk.gdn_conv_state);
            lb.arg(&mut gs.conv).arg(&sc.big).arg(&rows).arg(&cd).arg(&kk).arg(&stride);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((cd.div_ceil(128), 1), 128)) }?;
        }
        self.mark("k_gdn_conv");
        {
            let (rows, nk, nv) = (m as u32, c.gdn_k_heads as u32, c.gdn_v_heads as u32);
            let (qs, bs, zs, zo, eps) = (cd, (2 * c.gdn_v_heads) as u32, stride, cd, c.eps);
            let mut lb = self.s.launch_builder(&self.qk.gdn_scan);
            lb.arg(&mut sc.yn).arg(&mut sc.a_v).arg(&sc.conv_out).arg(&sc.ba).arg(&w.a_neg).arg(&w.dt);
            lb.arg(&mut gs.s).arg(&sc.big).arg(&w.norm);
            lb.arg(&rows).arg(&nk).arg(&nv).arg(&qs).arg(&bs).arg(&zs).arg(&zo).arg(&eps);
            // SAFETY: as above; one block (16 warps) per value head.
            unsafe { lb.launch(cfg1((nv, 1), 512)) }?;
        }
        self.mark("k_gdn_scan");
        if verify_mode {
            if let Some(df_cell) = self.dflash.as_ref() {
                let mut df = df_cell.borrow_mut();
                let cd_u = c.conv_dim();
                let ba_u = 2 * c.gdn_v_heads;
                self.s.memcpy_dtod(&sc.conv_out.slice(0..m * cd_u), &mut df.rb.conv_out[gi].slice_mut(0..m * cd_u))?;
                self.k.strided_copy_rows(
                    &mut df.rb.big_conv[gi],
                    &sc.big,
                    m as u32,
                    cd_u as u32,
                    stride,
                    0,
                    cd_u as u32,
                    0,
                )?;
                self.s.memcpy_dtod(&sc.ba.slice(0..m * ba_u), &mut df.rb.ba[gi].slice_mut(0..m * ba_u))?;
            }
        }
        self.dbg("conv_silu", &sc.conv_out, m * cd as usize);
        self.dbg("gdn_norm", &sc.yn, m * vd);
        self.mm(&w.out, &mut sc.blk, &sc.yn, &sc.a_v, m)?;
        self.mark("gdn_out");
        self.dbg("linear_attn_out", &sc.blk, m * c.hidden);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attn(&self, sc: &mut Scratch, w: &AttnW, kv: &mut KvLayer, pos0: usize, m: usize) -> Result<()> {
        let c = &self.cfg;
        let rot = c.rot;
        self.mark("attn_pre");
        self.mm(&w.q, &mut sc.qfull, &sc.mixed, &sc.a_mixed, m)?;
        self.mm(&w.k, &mut sc.kproj, &sc.mixed, &sc.a_mixed, m)?;
        self.mm(&w.v, &mut sc.vproj, &sc.mixed, &sc.a_mixed, m)?;
        let (nh, nkv, hd, rotu, eps) = (c.n_heads as u32, c.n_kv as u32, c.head_dim as u32, rot as u32, c.eps);
        {
            let mut lb = self.s.launch_builder(&self.qk.attn_prep);
            lb.arg(&mut sc.qout).arg(&mut kv.k).arg(&mut kv.v).arg(&sc.qfull).arg(&sc.kproj).arg(&sc.vproj);
            lb.arg(&w.q_norm).arg(&w.k_norm).arg(&sc.cs).arg(&sc.dpos).arg(&nh).arg(&nkv).arg(&hd).arg(&rotu).arg(&eps);
            // SAFETY: the KV cache holds `pos0 + m` tokens (ensure_cap), scratch is sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, nh + 2 * nkv), 256)) }?;
        }
        // indexer: raw keys, pooled keys of the groups completed by this chunk, queries
        let ratio = c.idx_ratio;
        self.mm(&w.ik, &mut sc.kraw, &sc.mixed, &sc.a_mixed, m)?;
        {
            let mut lb = self.s.launch_builder(&self.qk.idx_store);
            lb.arg(&mut kv.raw).arg(&sc.kraw).arg(&sc.dpos);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((m as u32, 1), 128)) }?;
        }
        {
            // surplus blocks (no group completed at this position) exit in the kernel, so the launch is static
            let ng_max = m.div_ceil(ratio).max(1) as u32;
            let (mu, ru) = (m as u32, ratio as u32);
            let mut lb = self.s.launch_builder(&self.qk.idx_pool);
            lb.arg(&mut kv.pooled).arg(&kv.raw).arg(&w.ik_norm).arg(&sc.cs_pool).arg(&sc.dpos).arg(&mu).arg(&ru);
            lb.arg(&rotu).arg(&eps);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((ng_max, 1), 128)) }?;
        }
        self.mark("attn_prep");
        let sparse = (pos0 + m) / ratio > c.idx_budget / ratio;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        if !sparse {
            let null = 0u64;
            let (n_sel, row0) = (0u32, 0u32);
            let mut lb = self.s.launch_builder(&self.qk.attn);
            lb.arg(&mut sc.aout).arg(&sc.qout).arg(&sc.qfull).arg(&kv.k).arg(&kv.v).arg(&null).arg(&n_sel);
            lb.arg(&sc.dpos).arg(&row0).arg(&nh).arg(&nkv).arg(&scale);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((m as u32, nh), 128)) }?;
        } else {
            self.mm(&w.iq, &mut sc.iq, &sc.mixed, &sc.a_mixed, m)?;
            {
                let ih = c.idx_heads as u32;
                let mut lb = self.s.launch_builder(&self.qk.idx_q);
                lb.arg(&mut sc.iq).arg(&w.iq_norm).arg(&sc.cs).arg(&ih).arg(&rotu).arg(&eps);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((m as u32, ih), 128)) }?;
            }
            let ng_max = sc.score_cap / sc.sel_rows;
            let n_sel = c.n_sel() as u32;
            let mut r0 = 0usize;
            while r0 < m {
                let rn = sc.sel_rows.min(m - r0);
                let row0 = r0 as u32;
                let batched = m > 1
                    && c.idx_heads <= 8
                    && self.qk.idx_score.is_some()
                    && std::env::var_os("TLLM_Q4_NO_BATCHSEL").is_none();
                if let (true, Some(score_k)) = (batched, self.qk.idx_score.as_ref()) {
                    let iq_v = sc.iq.slice(r0 * c.idx_heads * c.idx_dim..(r0 + rn) * c.idx_heads * c.idx_dim);
                    let (ih, ngm, ru) = (c.idx_heads as u32, ng_max as u32, ratio as u32);
                    let active = if self.capturing.get() {
                        ((kv.k.len() / c.kv_row()) / ratio).min(ng_max).max(1).div_ceil(256) as u32
                    } else {
                        ((pos0 + r0 + rn) / ratio).max(1).div_ceil(256) as u32
                    };
                    let mut lb = self.s.launch_builder(score_k);
                    lb.arg(&mut sc.score)
                        .arg(&iq_v)
                        .arg(&kv.pooled)
                        .arg(&sc.dpos)
                        .arg(&row0)
                        .arg(&ih)
                        .arg(&ngm)
                        .arg(&ru);
                    // SAFETY: `score` holds `sel_rows * ng_max` floats; blocks past a row's group count exit.
                    unsafe { lb.launch(cfg1((active, rn as u32), 256)) }?;
                    self.mark("k_idx_score");
                }
                {
                    let iq_v = sc.iq.slice(r0 * c.idx_heads * c.idx_dim..(r0 + rn) * c.idx_heads * c.idx_dim);
                    let (ih, ru, bud, ngm) = (c.idx_heads as u32, ratio as u32, c.idx_budget as u32, ng_max as u32);
                    let pre = batched as u32;
                    let mut lb = self.s.launch_builder(&self.qk.idx_select);
                    lb.arg(&mut sc.sel)
                        .arg(&mut sc.score)
                        .arg(&iq_v)
                        .arg(&kv.pooled)
                        .arg(&sc.dpos)
                        .arg(&row0)
                        .arg(&ih)
                        .arg(&ru);
                    lb.arg(&bud).arg(&ngm).arg(&pre);
                    // SAFETY: `sel` holds `sel_rows` rows of n_sel entries, `score` `sel_rows * ng_max` floats.
                    unsafe { lb.launch(cfg1((rn as u32, 1), 256)) }?;
                }
                self.mark("k_idx_select");
                {
                    let q_v = sc.qout.slice(r0 * c.n_heads * c.head_dim..(r0 + rn) * c.n_heads * c.head_dim);
                    let qf_v = sc.qfull.slice(r0 * c.n_heads * 2 * c.head_dim..(r0 + rn) * c.n_heads * 2 * c.head_dim);
                    let mut o_v = sc.aout.slice_mut(r0 * c.n_heads * c.head_dim..(r0 + rn) * c.n_heads * c.head_dim);
                    let mut lb = self.s.launch_builder(&self.qk.attn);
                    lb.arg(&mut o_v).arg(&q_v).arg(&qf_v).arg(&kv.k).arg(&kv.v).arg(&sc.sel).arg(&n_sel);
                    lb.arg(&sc.dpos).arg(&row0).arg(&nh).arg(&nkv).arg(&scale);
                    // SAFETY: as above.
                    unsafe { lb.launch(cfg1((rn as u32, nh), 128)) }?;
                }
                r0 += rn;
            }
        }
        self.mark("attn_core");
        self.dbg("attn_gated", &sc.aout, m * c.n_heads * c.head_dim);
        if m <= 16 && w.o.n_in.is_multiple_of(32) {
            self.quant(&mut sc.a_v, &sc.aout, m * c.n_heads * c.head_dim)?;
        }
        self.mm(&w.o, &mut sc.blk, &sc.aout, &sc.a_v, m)?;
        self.dbg("attn_output", &sc.blk, m * c.hidden);
        Ok(())
    }

    /// Execute a single-copy GPU-resident [`UnifiedMoeLayer`]: `M=1` uses zero-sort `launch_m1`,
    /// `M>=2` uses `BM=16` `launch_grouped`.
    fn run_unified_resident_moe(&self, sc: &mut Scratch, um: &UnifiedMoeLayer, m: usize) -> Result<()> {
        let c = &self.cfg;
        let i8m = self.i8_moe.as_ref().context("resident unified MoE requires I8MoeKernels")?;
        let gate = um.gate.as_ref().context("Qwen4 unified MoE missing gate matrix")?;
        let n_pairs = m * c.top_k;
        let max_tiles = if m == 1 {
            0
        } else {
            let mt =
                i8m.sort_pairs(&self.s, &mut sc.perm, &mut sc.tiles, &mut sc.tmeta, &sc.ids, c.n_experts, n_pairs)?;
            self.mark("k_moe_sort");
            mt
        };
        gate.launch(
            i8m,
            &self.s,
            m,
            &mut sc.mid,
            &sc.a_mixed,
            &sc.ids,
            &sc.tiles,
            &sc.tmeta,
            &sc.perm,
            None,
            c.top_k,
            max_tiles,
            false,
            false,
        )?;
        um.up.launch(
            i8m,
            &self.s,
            m,
            &mut sc.mid_up,
            &sc.a_mixed,
            &sc.ids,
            &sc.tiles,
            &sc.tmeta,
            &sc.perm,
            None,
            c.top_k,
            max_tiles,
            false,
            false,
        )?;
        let mid_n = n_pairs * c.n_ff_exp;
        self.silu_mul_quant_q8(sc, mid_n)?;
        self.mark("k_moe_up");
        self.s.memset_zeros(&mut sc.blk.slice_mut(0..m * c.hidden))?;
        um.down.launch(
            i8m,
            &self.s,
            m,
            &mut sc.blk,
            &sc.a_mid,
            &sc.ids,
            &sc.tiles,
            &sc.tmeta,
            &sc.perm,
            Some(&sc.wts),
            c.top_k,
            max_tiles,
            true,
            true,
        )?;
        self.mark("moe_experts");
        Ok(())
    }

    /// Execute a tiered [`UnifiedMoeLayer`] via [`UnifiedMoeLayer::run_waves`]: `M=1` uses zero-sort
    /// `launch_m1`, `M>=2` uses `BM=16` `launch_grouped`, and steps with `active_unique > n_slots` split
    /// cleanly across slot-sized waves without double-counting experts.
    fn run_unified_tiered_moe(
        &self,
        sc: &mut Scratch,
        unified: &std::cell::RefCell<UnifiedMoeLayer>,
        m: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let i8m = self.i8_moe.as_ref().context("tiered MoE requires I8MoeKernels")?;
        let n_pairs = m * c.top_k;
        self.s.synchronize()?;
        let ids_u32 = self.s.clone_dtoh(&sc.ids.slice(0..n_pairs))?;
        let active_eids: Vec<usize> = ids_u32.iter().map(|&e| e as usize).collect();
        let mut wts_host: Option<Vec<f32>> = None;
        self.s.memset_zeros(&mut sc.blk.slice_mut(0..m * c.hidden))?;

        let mut um = unified.borrow_mut();
        let mut first_wave = true;
        um.run_waves(&self.s, &active_eids, &[], |um_ref, plan| {
            let multi_wave = !first_wave || !plan.deferred_wave.is_empty();
            first_wave = false;
            let gate = um_ref.gate.as_ref().context("Qwen4 tiered MoE missing gate matrix")?;
            if m == 1 {
                if !multi_wave {
                    gate.launch(
                        i8m,
                        &self.s,
                        1,
                        &mut sc.mid,
                        &sc.a_mixed,
                        &sc.ids,
                        &sc.tiles,
                        &sc.tmeta,
                        &sc.perm,
                        None,
                        c.top_k,
                        0,
                        false,
                        false,
                    )?;
                    um_ref.up.launch(
                        i8m,
                        &self.s,
                        1,
                        &mut sc.mid_up,
                        &sc.a_mixed,
                        &sc.ids,
                        &sc.tiles,
                        &sc.tmeta,
                        &sc.perm,
                        None,
                        c.top_k,
                        0,
                        false,
                        false,
                    )?;
                    let mid_n = n_pairs * c.n_ff_exp;
                    self.silu_mul_quant_q8(sc, mid_n)?;
                    self.mark("k_moe_up");
                    um_ref.down.launch(
                        i8m,
                        &self.s,
                        1,
                        &mut sc.blk,
                        &sc.a_mid,
                        &sc.ids,
                        &sc.tiles,
                        &sc.tmeta,
                        &sc.perm,
                        Some(&sc.wts),
                        c.top_k,
                        0,
                        true,
                        true,
                    )?;
                } else {
                    if wts_host.is_none() {
                        wts_host = Some(self.s.clone_dtoh(&sc.wts.slice(0..n_pairs))?);
                    }
                    let w_all = wts_host.as_deref().unwrap_or(&[]);
                    let mut in_wave = vec![false; c.n_experts];
                    for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                        if e < c.n_experts {
                            in_wave[e] = true;
                        }
                    }
                    let mut wave_ids = Vec::with_capacity(n_pairs);
                    let mut wave_wts = Vec::with_capacity(n_pairs);
                    for (p, &eid) in ids_u32.iter().enumerate() {
                        if (eid as usize) < c.n_experts && in_wave[eid as usize] {
                            wave_ids.push(eid);
                            wave_wts.push(w_all[p]);
                        }
                    }
                    if !wave_ids.is_empty() {
                        let wave_k = wave_ids.len();
                        let wave_ids_dev = self.s.clone_htod(&wave_ids)?;
                        let wave_wts_dev = self.s.clone_htod(&wave_wts)?;
                        gate.launch(
                            i8m,
                            &self.s,
                            1,
                            &mut sc.mid,
                            &sc.a_mixed,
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
                        um_ref.up.launch(
                            i8m,
                            &self.s,
                            1,
                            &mut sc.mid_up,
                            &sc.a_mixed,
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
                        let mid_n = wave_k * c.n_ff_exp;
                        self.silu_mul_quant_q8(sc, mid_n)?;
                        self.mark("k_moe_up");
                        um_ref.down.launch(
                            i8m,
                            &self.s,
                            1,
                            &mut sc.blk,
                            &sc.a_mid,
                            &wave_ids_dev,
                            &sc.tiles,
                            &sc.tmeta,
                            &sc.perm,
                            Some(&wave_wts_dev),
                            wave_k,
                            0,
                            true,
                            true,
                        )?;
                    }
                }
            } else {
                let max_tiles = if !multi_wave {
                    i8m.sort_pairs(&self.s, &mut sc.perm, &mut sc.tiles, &mut sc.tmeta, &sc.ids, c.n_experts, n_pairs)?
                } else {
                    let mut in_wave = vec![false; c.n_experts];
                    for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                        if e < c.n_experts {
                            in_wave[e] = true;
                        }
                    }
                    let wave_ids: Vec<u32> = ids_u32
                        .iter()
                        .map(|&eid| if (eid as usize) < c.n_experts && in_wave[eid as usize] { eid } else { u32::MAX })
                        .collect();
                    let wave_ids_dev = self.s.clone_htod(&wave_ids)?;
                    i8m.sort_pairs(
                        &self.s,
                        &mut sc.perm,
                        &mut sc.tiles,
                        &mut sc.tmeta,
                        &wave_ids_dev,
                        c.n_experts,
                        n_pairs,
                    )?
                };
                self.mark("k_moe_sort");
                if max_tiles > 0 {
                    gate.launch(
                        i8m,
                        &self.s,
                        m,
                        &mut sc.mid,
                        &sc.a_mixed,
                        &sc.ids,
                        &sc.tiles,
                        &sc.tmeta,
                        &sc.perm,
                        None,
                        c.top_k,
                        max_tiles,
                        false,
                        false,
                    )?;
                    um_ref.up.launch(
                        i8m,
                        &self.s,
                        m,
                        &mut sc.mid_up,
                        &sc.a_mixed,
                        &sc.ids,
                        &sc.tiles,
                        &sc.tmeta,
                        &sc.perm,
                        None,
                        c.top_k,
                        max_tiles,
                        false,
                        false,
                    )?;
                    let mid_n = n_pairs * c.n_ff_exp;
                    self.silu_mul_quant_q8(sc, mid_n)?;
                    self.mark("k_moe_up");
                    um_ref.down.launch(
                        i8m,
                        &self.s,
                        m,
                        &mut sc.blk,
                        &sc.a_mid,
                        &sc.ids,
                        &sc.tiles,
                        &sc.tmeta,
                        &sc.perm,
                        Some(&sc.wts),
                        c.top_k,
                        max_tiles,
                        true,
                        true,
                    )?;
                }
            }
            Ok(())
        })?;
        self.mark("moe_experts");
        Ok(())
    }

    fn run_moe(&self, sc: &mut Scratch, w: &MoeW, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, nff, nsh) = (c.hidden as u32, c.n_ff_exp as u32, c.n_ff_shared as u32);
        let (ne, tk) = (c.n_experts as u32, c.top_k as u32);
        // single token: the shared expert runs on a second stream, concurrently with the routed experts
        let shared_q8 = w.sh_gate.ty == GgmlType::Q8_0
            && w.sh_up.ty == GgmlType::Q8_0
            && w.sh_down.ty == GgmlType::Q8_0
            && nsh.is_multiple_of(32)
            && w.sh_gate.bytes.len() > 16
            && w.sh_up.bytes.len() > 16
            && w.sh_down.bytes.len() > 16;
        let fast_shared = m == 1 && shared_q8;
        let par = fast_shared && self.gprof.is_none() && std::env::var_os("TLLM_Q4_NO_PAR").is_none();
        let ss = if par { &self.s2 } else { &self.s };
        if fast_shared {
            if par {
                self.s2.join(&self.s)?;
            }
            {
                let mut lb = ss.launch_builder(&self.qk.sh_gu);
                lb.arg(&mut sc.a_shm).arg(&w.sh_gate.bytes).arg(&w.sh_up.bytes).arg(&sc.a_mixed).arg(&d);
                // SAFETY: buffers sized for the shared expert; one block per 32 rows.
                unsafe {
                    lb.launch(LaunchConfig { grid_dim: (nsh / 32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 })
                }?;
            }
            {
                let mut lb = ss.launch_builder(&self.qk.gemv_q8);
                lb.arg(&mut sc.shout).arg(&w.sh_down.bytes).arg(&sc.a_shm).arg(&nsh).arg(&d);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((d.div_ceil(4), 1), 128)) }?;
            }
        }
        if m == 1 && w.router.ty == GgmlType::F32 {
            let mut lb = self.s.launch_builder(&self.qk.router);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&mut sc.sgl).arg(&mut sc.logits_r).arg(&mut sc.counter);
            lb.arg(&sc.mixed).arg(&w.router.bytes).arg(&w.sh_gate_inp).arg(&ne).arg(&tk).arg(&d);
            // SAFETY: `counter` is zero between launches (the last block resets it).
            unsafe { lb.launch(cfg1((ne / 4, 1), 128)) }?;
        } else {
            w.router.matmul(&self.k, &mut sc.logits_r, &sc.mixed, None, m as u32)?;
            let mut lb = self.s.launch_builder(&self.qk.route);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(&ne).arg(&tk);
            lb.arg(&mut sc.sgl).arg(&sc.mixed).arg(&w.sh_gate_inp).arg(&d);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        }
        self.mark("k_route");
        match &w.experts {
            MoeExperts::Pending => bail!("Qwen4: layer MoE experts not initialized"),
            MoeExperts::ResidentUnified(um) => {
                self.run_unified_resident_moe(sc, um, m)?;
            }
            MoeExperts::Tiered(um) => {
                self.run_unified_tiered_moe(sc, um, m)?;
            }
            MoeExperts::ResidentRaw { gate, up, down } => {
                let k_ty = |t: GgmlType| {
                    matches!(t, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q2_0)
                };
                let grouped = m >= self.group_min
                    && k_ty(gate.ty)
                    && k_ty(up.ty)
                    && k_ty(down.ty)
                    && nff.is_multiple_of(256)
                    && d.is_multiple_of(256)
                    && ne <= 256;
                if grouped {
                    let pairs = (m * c.top_k) as u32;
                    // tensor-core tiles: 8 tokens, or 16 once experts see enough tokens to fill them
                    let mma = self.qk.mma.as_ref().filter(|_| std::env::var_os("TLLM_Q4_NO_MMA").is_none());
                    let wide = mma.is_some() && m >= self.mma16_min;
                    let nt: u32 = if wide { 2 * GROUP_NT as u32 } else { GROUP_NT as u32 };
                    let bound = ne as usize + (pairs as usize).div_ceil(nt as usize) + 1;
                    {
                        let mut lb = self.s.launch_builder(&self.qk.moe_sort);
                        lb.arg(&mut sc.perm)
                            .arg(&mut sc.tiles)
                            .arg(&mut sc.tmeta)
                            .arg(&sc.ids)
                            .arg(&ne)
                            .arg(&pairs)
                            .arg(&nt);
                        // SAFETY: `ne <= 256`; tile table sized for `ne + pairs / nt + 1` tiles.
                        unsafe { lb.launch(cfg1((1, 1), 1024)) }?;
                    }
                    self.mark("k_moe_sort");
                    {
                        let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                        let (f, block, rows) = match mma {
                            Some(f) => (&f[wide as usize], 64, 32),
                            None => (&self.qk.moe_upq_grp, 256, 32),
                        };
                        let mut lb = self.s.launch_builder(f);
                        lb.arg(&mut sc.a_mid).arg(&sc.a_mixed).arg(&sc.perm).arg(&sc.tiles).arg(&sc.tmeta);
                        lb.arg(&gate.ptrs).arg(&up.ptrs).arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu);
                        // SAFETY: tiles past `tmeta[0]` exit; activation / pointer tables sized as in the per-pair path.
                        unsafe { lb.launch(cfg1((nff / rows, bound as u32), block)) }?;
                    }
                    self.mark("k_moe_up");
                    {
                        let ty = down.ty as u32;
                        let (f, block, rows) = match mma {
                            Some(f) => (&f[2 + wide as usize], 128, 64),
                            None => (&self.qk.moe_down_grp, 256, 16),
                        };
                        let mut lb = self.s.launch_builder(f);
                        lb.arg(&mut sc.pair_out).arg(&sc.a_mid).arg(&sc.perm).arg(&sc.tiles).arg(&sc.tmeta);
                        lb.arg(&down.ptrs).arg(&nff).arg(&d).arg(&ty);
                        // SAFETY: as above.
                        unsafe { lb.launch(cfg1((d / rows, bound as u32), block)) }?;
                    }
                    {
                        let mut lb = self.s.launch_builder(&self.qk.moe_sum);
                        lb.arg(&mut sc.blk).arg(&sc.pair_out).arg(&sc.wts).arg(&d).arg(&tk);
                        // SAFETY: `pair_out` holds `m * top_k` rows of `d`.
                        unsafe { lb.launch(cfg1((d.div_ceil(256), m as u32), 256)) }?;
                    }
                    self.mark("moe_experts");
                } else {
                    {
                        let (tyg, tyu) = (gate.ty as u32, up.ty as u32);
                        let mut lb = self.s.launch_builder(&self.qk.moe_upq);
                        lb.arg(&mut sc.mid).arg(&mut sc.a_mid).arg(&sc.a_mixed).arg(&sc.mixed).arg(&sc.ids);
                        lb.arg(&gate.ptrs).arg(&up.ptrs).arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu);
                        // SAFETY: as above; expert pointer tables hold `n_experts` valid device pointers.
                        unsafe { lb.launch(cfg1((nff / 32, (m * c.top_k) as u32), 512)) }?;
                    }
                    self.mark("k_moe_up_gen");
                    {
                        let ty = down.ty as u32;
                        let mut lb = self.s.launch_builder(&self.qk.moe_down_q);
                        lb.arg(&mut sc.blk).arg(&sc.a_mid).arg(&sc.mid).arg(&sc.ids).arg(&sc.wts).arg(&down.ptrs);
                        lb.arg(&nff).arg(&d).arg(&tk).arg(&ty);
                        // SAFETY: as above.
                        unsafe { lb.launch(cfg1((d / 4, m as u32), 256)) }?;
                    }
                }
            }
        }
        self.mark("moe_experts_gen");
        self.dbg("moe_logits", &sc.logits_r, m * c.n_experts);
        self.dbg("moe_mid", &sc.mid, m * c.top_k * c.n_ff_exp);
        self.dbg("moe_out", &sc.blk, m * c.hidden);
        if !fast_shared {
            self.mm(&w.sh_gate, &mut sc.shg, &sc.mixed, &sc.a_mixed, m)?;
            self.mm(&w.sh_up, &mut sc.shu, &sc.mixed, &sc.a_mixed, m)?;
            {
                let mut lb = self.s.launch_builder(&self.qk.silu_mul);
                lb.arg(&mut sc.shm).arg(&sc.shg).arg(&sc.shu).arg(&nsh);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((nsh.div_ceil(256), m as u32), 256)) }?;
            }
            if m <= 16 && w.sh_down.n_in.is_multiple_of(32) {
                self.quant(&mut sc.a_shm, &sc.shm, m * c.n_ff_shared)?;
            }
            self.mm(&w.sh_down, &mut sc.shout, &sc.shm, &sc.a_shm, m)?;
        }
        if par {
            self.s.join(&self.s2)?;
        }
        self.mark("moe_shared");
        self.dbg("shexp", &sc.shout, m * c.hidden);
        self.dbg("shexp_gate", &sc.sgl, m);
        Ok(())
    }

    /// Upload everything a step reads from the host: embeddings, PLE rows, rope tables, the chunk start position.
    /// After this the device step touches no host memory, so a decode step can be replayed as a CUDA graph.
    fn upload_inputs(&self, sc: &mut Scratch, st: &mut SeqState, tokens: &[u32], start_pos: usize) -> Result<()> {
        let c = &self.cfg;
        let m = tokens.len();
        let emb = self.embed_rows(tokens)?;
        self.s.memcpy_htod(&emb, &mut sc.emb_in.slice_mut(0..emb.len()))?;
        if c.ple_layer.is_some() {
            let ple = self.ple_rows(st, tokens)?;
            self.s.memcpy_htod(&ple, &mut sc.ple_emb.slice_mut(0..ple.len()))?;
        }
        let cs_len = m * c.rot;
        fill_rope_table(&self.rope_inv_freq, start_pos, m, 1, &mut sc.h_cs[..cs_len]);
        self.s.memcpy_htod(&sc.h_cs[..cs_len], &mut sc.cs.slice_mut(0..cs_len))?;
        let ratio = c.idx_ratio;
        let pt_m = m.div_ceil(ratio).max(1);
        let pt_len = pt_m * c.rot;
        fill_rope_table(&self.rope_inv_freq, start_pos / ratio * ratio, pt_m, ratio, &mut sc.h_cs_pool[..pt_len]);
        self.s.memcpy_htod(&sc.h_cs_pool[..pt_len], &mut sc.cs_pool.slice_mut(0..pt_len))?;
        self.s.memcpy_htod(&[start_pos as u32], &mut sc.dpos)?;
        Ok(())
    }

    fn dflash_tap_pre_attn(&self, sc: &mut Scratch, il: usize, m: usize) -> Result<()> {
        let Some(df_cell) = self.dflash.as_ref() else { return Ok(()) };
        let (tap_mode, need) = {
            let df = df_cell.borrow();
            (df.tap_mode, m <= df.feats_cap && il < df.taps.len() && !df.taps[il].is_empty())
        };
        if !need || tap_mode == Q4DflashTap::Mixed {
            return Ok(());
        }
        let c = &self.cfg;
        let d = c.hidden;
        if tap_mode == Q4DflashTap::Head {
            self.hc_mix(sc, &self.head, m)?;
            let mut df = df_cell.borrow_mut();
            let fw = df.feat_width as u32;
            let slots = df.taps[il].clone();
            for slot in slots {
                self.k.strided_copy_rows(
                    &mut df.feats,
                    &sc.mixed,
                    m as u32,
                    d as u32,
                    d as u32,
                    0,
                    fw,
                    (slot * d) as u32,
                )?;
            }
            return Ok(());
        }
        // `Q4DflashTap::Mean`: average across `hc` hyper-connection streams of `sc.res`.
        let mut df = df_cell.borrow_mut();
        let fw = df.feat_width as u32;
        let slots = df.taps[il].clone();
        let hcd = c.hc_dim();
        let n = m * d;
        let Q4Dflash { feats, tap_acc, tap_part, .. } = &mut *df;
        let acc = tap_acc.as_mut().context("missing dflash mean tap acc scratch")?;
        let part = tap_part.as_mut().context("missing dflash mean tap part scratch")?;
        self.k.strided_copy_rows(acc, &sc.res, m as u32, d as u32, hcd as u32, 0, d as u32, 0)?;
        for s_idx in 1..c.hc {
            self.k.strided_copy_rows(part, &sc.res, m as u32, d as u32, hcd as u32, (s_idx * d) as u32, d as u32, 0)?;
            self.k.add_assign(acc, part, n as u32)?;
        }
        self.k.scale(acc, 1.0 / c.hc as f32, n as u32)?;
        for slot in slots {
            self.k.strided_copy_rows(feats, acc, m as u32, d as u32, d as u32, 0, fw, (slot * d) as u32)?;
        }
        Ok(())
    }

    fn dflash_tap_mixed(&self, sc: &Scratch, il: usize, m: usize) -> Result<()> {
        let Some(df_cell) = self.dflash.as_ref() else { return Ok(()) };
        let mut df = df_cell.borrow_mut();
        if df.tap_mode != Q4DflashTap::Mixed || m > df.feats_cap || il >= df.taps.len() || df.taps[il].is_empty() {
            return Ok(());
        }
        let d = self.cfg.hidden as u32;
        let fw = df.feat_width as u32;
        let slots = df.taps[il].clone();
        for slot in slots {
            self.k.strided_copy_rows(&mut df.feats, &sc.mixed, m as u32, d, d, 0, fw, slot as u32 * d)?;
        }
        Ok(())
    }

    fn dflash_tap_final(&self, sc: &mut Scratch, m: usize) -> Result<()> {
        let Some(df_cell) = self.dflash.as_ref() else { return Ok(()) };
        let nl = self.cfg.n_layers;
        let need = {
            let df = df_cell.borrow();
            m <= df.feats_cap && nl < df.taps.len() && !df.taps[nl].is_empty()
        };
        if !need {
            return Ok(());
        }
        self.hc_mix(sc, &self.head, m)?;
        let mut df = df_cell.borrow_mut();
        let d = self.cfg.hidden as u32;
        let fw = df.feat_width as u32;
        let slots = df.taps[nl].clone();
        for slot in slots {
            self.k.strided_copy_rows(&mut df.feats, &sc.mixed, m as u32, d, d, 0, fw, slot as u32 * d)?;
        }
        Ok(())
    }

    fn dflash_ingest(&self, seq: SeqId, start_pos: usize, m: usize) -> Result<()> {
        let Some(df_cell) = self.dflash.as_ref() else { return Ok(()) };
        if m == 0 {
            return Ok(());
        }
        let mut df = df_cell.borrow_mut();
        if m > df.feats_cap {
            return Ok(());
        }
        let seg = crate::dflash::IngestSeg { seq, pos0: start_pos, row0: 0, n: m };
        let Q4Dflash { draft, feats, .. } = &mut *df;
        draft.ingest(feats, m, &[seg])
    }

    /// Every launch of one chunk (no host reads or allocations: capturable into a CUDA graph for `m == 1`).
    fn device_step(
        &self,
        sc: &mut Scratch,
        st: &mut SeqState,
        start_pos: usize,
        m: usize,
        need_logits: bool,
        verify_mode: bool,
    ) -> Result<()> {
        let c = &self.cfg;
        let (d, hc) = (c.hidden as u32, c.hc as u32);
        let has_df = self.dflash.is_some();
        self.mark("start");
        {
            let mut lb = self.s.launch_builder(&self.qk.embed_rep);
            lb.arg(&mut sc.res).arg(&sc.emb_in).arg(&d).arg(&hc);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1(((c.hidden as u32).div_ceil(256), m as u32), 256)) }?;
        }
        self.mark("host_embed");
        let (mut gi, mut ai) = (0usize, 0usize);
        let trace_layer: Option<usize> =
            if self.capturing.get() { None } else { std::env::var("TLLM_Q4_TRACE").ok().and_then(|v| v.parse().ok()) };
        if trace_layer.is_some() {
            self.trace.set(false);
            self.dbg("hc_init", &sc.res, 0);
        }
        for (il, layer) in self.layers.iter().enumerate() {
            self.trace.set(trace_layer == Some(il));
            if self.trace.get() {
                eprintln!("TRACE layer {il} (m={m}, pos0={start_pos})");
            }
            if let Some(pw) = layer.ple.as_ref().filter(|_| !self.skip("ple")) {
                self.run_ple(sc, pw, st, m, verify_mode)?;
            }
            self.mark("ple");
            if has_df {
                self.dflash_tap_pre_attn(sc, il, m)?;
            }
            if !self.skip("hc") {
                self.hc_mix(sc, &layer.hc_attn, m)?;
            }
            self.mark("hc_mix");
            if has_df {
                self.dflash_tap_mixed(sc, il, m)?;
            }
            match &layer.mixer {
                Mixer::Gdn(w) => {
                    if !self.skip("gdn") {
                        self.run_gdn(sc, w, &mut st.gdn[gi], gi, m, verify_mode)?;
                    }
                    gi += 1;
                }
                Mixer::Attn(w) => {
                    if !self.skip("attn") {
                        self.run_attn(sc, w, &mut st.kv[ai], start_pos, m)?;
                    }
                    ai += 1;
                }
            }
            self.mark("mixer");
            if !self.skip("combine") {
                self.hc_combine(sc, m)?;
            }
            self.mark("hc_combine");
            if !self.skip("hc") {
                self.hc_mix(sc, &layer.hc_ffn, m)?;
            }
            self.mark("hc_mix");
            if !self.skip("moe") {
                self.run_moe(sc, &layer.moe, m)?;
            }
            if !self.skip("combine") {
                self.hc_combine_ffn(sc, m)?;
            }
            self.mark("hc_combine");
            if trace_layer.is_some() {
                self.s.synchronize()?;
                let n = m * c.hc_dim();
                let mut h = vec![0.0f32; n];
                self.s.memcpy_dtoh(&sc.res.slice(0..n), &mut h)?;
                let sum: f64 = h.iter().map(|&x| x as f64).sum();
                tracing::info!("layer {il} l_last sum={sum:.4} first={:?}", &h[..3]);
                eprintln!("TRACE layer {il} l_last sum={sum:.4} first={:?}", &h[..3]);
            }
        }
        if has_df {
            self.dflash_tap_final(sc, m)?;
        }
        if !need_logits {
            return Ok(());
        }
        if verify_mode {
            // Speculative verify: run head HC mix + LM head over ALL `m` rows into `df.head.logits`.
            self.hc_mix(sc, &self.head, m)?;
            self.mark("head_mix");
            let df_cell = self.dflash.as_ref().context("verify_mode requires dflash")?;
            let mut df = df_cell.borrow_mut();
            self.mm(&self.lm_head, &mut df.head.logits, &sc.mixed, &sc.a_mixed, m)?;
            self.mark("lm_head");
            return Ok(());
        }
        // final hyper-connection mixer on the last row, then the LM head
        let hcd = c.hc_dim();
        self.s.memcpy_dtod(&sc.res.slice((m - 1) * hcd..m * hcd), &mut sc.head_res.slice_mut(0..hcd))?;
        std::mem::swap(&mut sc.res, &mut sc.head_res);
        let r = self.hc_mix(sc, &self.head, 1);
        std::mem::swap(&mut sc.res, &mut sc.head_res);
        r?;
        self.mark("head_mix");
        self.mm(&self.lm_head, &mut sc.logits, &sc.mixed, &sc.a_mixed, 1)?;
        self.mark("lm_head");
        Ok(())
    }

    /// Replay (capturing first if needed) the decode or speculative-verify graph of `seq` at the current
    /// KV capacity, attention regime, and chunk width `m`.
    fn decode_graph(
        &self,
        sc: &mut Scratch,
        seq: SeqId,
        st: &mut SeqState,
        start_pos: usize,
        m: usize,
        verify_mode: bool,
    ) -> Result<bool> {
        let c = &self.cfg;
        let sparse = (start_pos + m) / c.idx_ratio > c.idx_budget / c.idx_ratio;
        if !verify_mode && m == 1 && self.gprof.is_some() {
            self.gprof_step(sc, seq, st, start_pos)?;
            return Ok(true);
        }
        if verify_mode && self.verify_graphs_broken.borrow().contains(&(seq, st.cap, sparse, m)) {
            return Ok(false);
        }
        let key = (seq, st.cap, sparse, m, verify_mode);
        if !self.graphs.borrow().contains_key(&key) {
            self.capturing.set(true);
            let begin = self.s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
            let (rec, cap) = match begin {
                Ok(()) => {
                    let rec = self.device_step(sc, st, start_pos, m, true, verify_mode);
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
                    if verify_mode {
                        tracing::warn!(
                            "Qwen4 verify graph capture failed (seq {seq}, cap {}, sparse {sparse}, m {m}: {:?} / {:?}); disabling bucket",
                            st.cap,
                            rec.err(),
                            cap.err()
                        );
                        self.verify_graphs_broken.borrow_mut().insert((seq, st.cap, sparse, m));
                    } else {
                        tracing::warn!(
                            "Qwen4 decode graph capture failed ({:?} / {:?}); running eagerly",
                            rec.err(),
                            cap.err()
                        );
                        self.graphs_broken.set(true);
                    }
                    // a failed capture leaves the stream usable but the step unexecuted
                    return Ok(false);
                }
            };
            let mut gr = self.graphs.borrow_mut();
            if gr.len() >= 32 {
                if let Some(k) = gr.keys().next().copied() {
                    gr.remove(&k);
                }
            }
            if verify_mode {
                tracing::info!("Qwen4 verify graph captured (seq {seq}, cap {}, sparse {sparse}, m {m})", st.cap);
            } else {
                tracing::info!("Qwen4 decode graph captured (seq {seq}, cap {}, sparse {sparse})", st.cap);
            }
            gr.insert(key, SendGraph(g));
        }
        self.graphs.borrow().get(&key).context("graph vanished")?.0.launch()?;
        Ok(true)
    }

    /// Upload per-sequence inputs for a batched single-token decode step (`m = items.len()`).
    fn upload_inputs_batched(
        &self,
        sc: &mut Scratch,
        states: &mut [SeqState],
        tokens: &[u32],
        positions: &[usize],
    ) -> Result<()> {
        let c = &self.cfg;
        let m = tokens.len();
        let emb = self.embed_rows(tokens)?;
        self.s.memcpy_htod(&emb, &mut sc.emb_in.slice_mut(0..emb.len()))?;
        if c.ple_layer.is_some() {
            let ple_row = c.ple_head_dim * (c.ple_ngram - 1) * c.ple_heads_per;
            let mut ple_all = Vec::with_capacity(m * ple_row);
            for (st, &tok) in states.iter_mut().zip(tokens.iter()) {
                ple_all.extend_from_slice(&self.ple_rows(st, &[tok])?);
            }
            self.s.memcpy_htod(&ple_all, &mut sc.ple_emb.slice_mut(0..ple_all.len()))?;
        }
        let ratio = c.idx_ratio;
        let rot = c.rot;
        let cs_len = m * rot;
        let mut pos32 = Vec::with_capacity(m);
        for (r, &pos) in positions.iter().enumerate() {
            fill_rope_table(&self.rope_inv_freq, pos, 1, 1, &mut sc.h_cs[r * rot..(r + 1) * rot]);
            fill_rope_table(
                &self.rope_inv_freq,
                pos / ratio * ratio,
                1,
                ratio,
                &mut sc.h_cs_pool[r * rot..(r + 1) * rot],
            );
            pos32.push(pos as u32);
        }
        self.s.memcpy_htod(&sc.h_cs[..cs_len], &mut sc.cs.slice_mut(0..cs_len))?;
        self.s.memcpy_htod(&sc.h_cs_pool[..cs_len], &mut sc.cs_pool.slice_mut(0..cs_len))?;
        self.s.memcpy_htod(&pos32, &mut sc.dpos_batch.slice_mut(0..m))?;
        Ok(())
    }

    fn run_ple_batched(&self, sc: &mut Scratch, w: &PleW, states: &mut [SeqState], m: usize) -> Result<()> {
        let c = &self.cfg;
        let ple_k_done = if let Some(c) = &self.canon {
            c.try_matmul(&self.k, &w.key, &mut sc.ple_key, &sc.ple_emb, None, m as u32)?
        } else {
            false
        };
        if !ple_k_done {
            w.key.matmul(&self.k, &mut sc.ple_key, &sc.ple_emb, None, m as u32)?;
        }
        let ple_v_done = if let Some(c) = &self.canon {
            c.try_matmul(&self.k, &w.value, &mut sc.ple_val, &sc.ple_emb, None, m as u32)?
        } else {
            false
        };
        if !ple_v_done {
            w.value.matmul(&self.k, &mut sc.ple_val, &sc.ple_emb, None, m as u32)?;
        }
        let (d, hc, eps) = (c.hidden as u32, c.hc as u32, c.eps);
        {
            let mut lb = self.s.launch_builder(&self.qk.ple_pre);
            lb.arg(&mut sc.ple_gated).arg(&mut sc.ple_normed).arg(&sc.ple_key).arg(&sc.ple_val).arg(&sc.res);
            lb.arg(&w.norm_key).arg(&w.norm_query).arg(&w.norm_conv).arg(&d).arg(&hc).arg(&eps);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        }
        let hcd = c.hc_dim();
        let (cd, k, dil) = (hcd as u32, c.ple_conv_k as u32, c.ple_ngram as u32);
        let hlen = (k - 1) * dil;
        let one = 1u32;
        for (i, st) in states.iter_mut().enumerate() {
            let hist = st.ple_hist.as_mut().context("PLE history missing")?;
            let mut res_i = sc.res.slice_mut(i * hcd..(i + 1) * hcd);
            let gated_i = sc.ple_gated.slice(i * hcd..(i + 1) * hcd);
            let normed_i = sc.ple_normed.slice(i * hcd..(i + 1) * hcd);
            {
                let mut lb = self.s.launch_builder(&self.qk.ple_conv);
                lb.arg(&mut res_i).arg(&gated_i).arg(&normed_i).arg(&*hist).arg(&w.conv).arg(&cd).arg(&k).arg(&dil);
                // SAFETY: per-sequence single-row slices within buffers sized for `rows >= m`.
                unsafe { lb.launch(cfg1((cd.div_ceil(256), 1), 256)) }?;
            }
            {
                let mut lb = self.s.launch_builder(&self.qk.ple_hist);
                lb.arg(hist).arg(&normed_i).arg(&one).arg(&cd).arg(&hlen);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((cd.div_ceil(256), 1), 256)) }?;
            }
        }
        Ok(())
    }

    fn run_gdn_batched(&self, sc: &mut Scratch, w: &GdnW, states: &mut [SeqState], gi: usize, m: usize) -> Result<()> {
        let c = &self.cfg;
        let cd_u = c.conv_dim();
        let vd = c.value_dim();
        let stride_u = cd_u + vd;
        let bs_u = 2 * c.gdn_v_heads;
        let a_v_row = (vd / 32) * 40;
        let (cd, stride) = (cd_u as u32, stride_u as u32);
        self.mm(&w.qkvz, &mut sc.big, &sc.mixed, &sc.a_mixed, m)?;
        self.mm(&w.ba, &mut sc.ba, &sc.mixed, &sc.a_mixed, m)?;
        self.mark("gdn_proj");
        self.dbg("qkvz", &sc.big, m * stride_u);
        self.dbg("ba", &sc.ba, m * bs_u);
        let (kk, upd, one) = (c.conv_k as u32, 1u32, 1u32);
        let (nk, nv, qs, bs, zs, zo, eps) =
            (c.gdn_k_heads as u32, c.gdn_v_heads as u32, cd, bs_u as u32, stride, cd, c.eps);
        for (i, st) in states.iter_mut().enumerate() {
            let gs = &mut st.gdn[gi];
            let big_i = sc.big.slice(i * stride_u..(i + 1) * stride_u);
            {
                let mut co_i = sc.conv_out.slice_mut(i * cd_u..(i + 1) * cd_u);
                let mut lb = self.s.launch_builder(&self.qk.gdn_conv);
                lb.arg(&mut co_i).arg(&big_i).arg(&w.conv).arg(&mut gs.conv).arg(&cd).arg(&kk).arg(&stride).arg(&upd);
                // SAFETY: per-sequence single-row slices within buffers sized for `rows >= m`.
                unsafe { lb.launch(cfg1((cd.div_ceil(128), 1), 128)) }?;
            }
            let co_r = sc.conv_out.slice(i * cd_u..(i + 1) * cd_u);
            let ba_i = sc.ba.slice(i * bs_u..(i + 1) * bs_u);
            let mut yn_i = sc.yn.slice_mut(i * vd..(i + 1) * vd);
            let mut av_i = sc.a_v.slice_mut(i * a_v_row..(i + 1) * a_v_row);
            {
                let mut lb = self.s.launch_builder(&self.qk.gdn_scan);
                lb.arg(&mut yn_i).arg(&mut av_i).arg(&co_r).arg(&ba_i).arg(&w.a_neg).arg(&w.dt);
                lb.arg(&mut gs.s).arg(&big_i).arg(&w.norm);
                lb.arg(&one).arg(&nk).arg(&nv).arg(&qs).arg(&bs).arg(&zs).arg(&zo).arg(&eps);
                // SAFETY: as above; one block (16 warps) per value head.
                unsafe { lb.launch(cfg1((nv, 1), 512)) }?;
            }
        }
        self.mark("k_gdn_scan");
        self.dbg("conv_silu", &sc.conv_out, m * cd_u);
        self.dbg("gdn_norm", &sc.yn, m * vd);
        self.mm(&w.out, &mut sc.blk, &sc.yn, &sc.a_v, m)?;
        self.mark("gdn_out");
        self.dbg("linear_attn_out", &sc.blk, m * c.hidden);
        Ok(())
    }

    fn run_attn_batched(
        &self,
        sc: &mut Scratch,
        w: &AttnW,
        states: &mut [SeqState],
        ai: usize,
        positions: &[usize],
    ) -> Result<()> {
        let c = &self.cfg;
        let m = positions.len();
        let rot = c.rot;
        let ratio = c.idx_ratio;
        let n_qfull = c.n_heads * 2 * c.head_dim;
        let n_qout = c.n_heads * c.head_dim;
        let kv_row = c.kv_row();
        let n_iq = c.idx_heads * c.idx_dim;
        self.mark("attn_pre");
        self.mm(&w.q, &mut sc.qfull, &sc.mixed, &sc.a_mixed, m)?;
        self.mm(&w.k, &mut sc.kproj, &sc.mixed, &sc.a_mixed, m)?;
        self.mm(&w.v, &mut sc.vproj, &sc.mixed, &sc.a_mixed, m)?;
        self.mm(&w.ik, &mut sc.kraw, &sc.mixed, &sc.a_mixed, m)?;
        let any_sparse = positions.iter().any(|&p| (p + 1) / ratio > c.idx_budget / ratio);
        if any_sparse {
            self.mm(&w.iq, &mut sc.iq, &sc.mixed, &sc.a_mixed, m)?;
        }
        self.mark("attn_prep");
        let (nh, nkv, hd, rotu, eps) = (c.n_heads as u32, c.n_kv as u32, c.head_dim as u32, rot as u32, c.eps);
        let (one, ru, ih, bud) = (1u32, ratio as u32, c.idx_heads as u32, c.idx_budget as u32);
        let ng_max = (sc.score_cap / sc.sel_rows) as u32;
        let n_sel = c.n_sel() as u32;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let null = 0u64;
        let (zero, pre) = (0u32, 0u32);
        for (i, (&pos_i, st)) in positions.iter().zip(states.iter_mut()).enumerate() {
            let kv = &mut st.kv[ai];
            let qf_i = sc.qfull.slice(i * n_qfull..(i + 1) * n_qfull);
            let kp_i = sc.kproj.slice(i * kv_row..(i + 1) * kv_row);
            let vp_i = sc.vproj.slice(i * kv_row..(i + 1) * kv_row);
            let kr_i = sc.kraw.slice(i * c.idx_dim..(i + 1) * c.idx_dim);
            let cs_i = sc.cs.slice(i * rot..(i + 1) * rot);
            let csp_i = sc.cs_pool.slice(i * rot..(i + 1) * rot);
            let dpos_i = sc.dpos_batch.slice(i..i + 1);
            {
                let mut qo_i = sc.qout.slice_mut(i * n_qout..(i + 1) * n_qout);
                let mut lb = self.s.launch_builder(&self.qk.attn_prep);
                lb.arg(&mut qo_i).arg(&mut kv.k).arg(&mut kv.v).arg(&qf_i).arg(&kp_i).arg(&vp_i);
                lb.arg(&w.q_norm)
                    .arg(&w.k_norm)
                    .arg(&cs_i)
                    .arg(&dpos_i)
                    .arg(&nh)
                    .arg(&nkv)
                    .arg(&hd)
                    .arg(&rotu)
                    .arg(&eps);
                // SAFETY: each sequence's KV cache holds `pos_i + 1` tokens (ensure_cap); slices sized for `rows >= m`.
                unsafe { lb.launch(cfg1((1, nh + 2 * nkv), 256)) }?;
            }
            {
                let mut lb = self.s.launch_builder(&self.qk.idx_store);
                lb.arg(&mut kv.raw).arg(&kr_i).arg(&dpos_i);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((1, 1), 128)) }?;
            }
            {
                let mut lb = self.s.launch_builder(&self.qk.idx_pool);
                lb.arg(&mut kv.pooled).arg(&kv.raw).arg(&w.ik_norm).arg(&csp_i).arg(&dpos_i).arg(&one).arg(&ru);
                lb.arg(&rotu).arg(&eps);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((1, 1), 128)) }?;
            }
            let sparse = (pos_i + 1) / ratio > c.idx_budget / ratio;
            let qo_r = sc.qout.slice(i * n_qout..(i + 1) * n_qout);
            let mut ao_i = sc.aout.slice_mut(i * n_qout..(i + 1) * n_qout);
            if !sparse {
                let mut lb = self.s.launch_builder(&self.qk.attn);
                lb.arg(&mut ao_i).arg(&qo_r).arg(&qf_i).arg(&kv.k).arg(&kv.v).arg(&null).arg(&zero);
                lb.arg(&dpos_i).arg(&zero).arg(&nh).arg(&nkv).arg(&scale);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((1, nh), 128)) }?;
            } else {
                {
                    let mut iq_i = sc.iq.slice_mut(i * n_iq..(i + 1) * n_iq);
                    let mut lb = self.s.launch_builder(&self.qk.idx_q);
                    lb.arg(&mut iq_i).arg(&w.iq_norm).arg(&cs_i).arg(&ih).arg(&rotu).arg(&eps);
                    // SAFETY: as above.
                    unsafe { lb.launch(cfg1((1, ih), 128)) }?;
                }
                let iq_r = sc.iq.slice(i * n_iq..(i + 1) * n_iq);
                {
                    let mut lb = self.s.launch_builder(&self.qk.idx_select);
                    lb.arg(&mut sc.sel)
                        .arg(&mut sc.score)
                        .arg(&iq_r)
                        .arg(&kv.pooled)
                        .arg(&dpos_i)
                        .arg(&zero)
                        .arg(&ih)
                        .arg(&ru);
                    lb.arg(&bud).arg(&ng_max).arg(&pre);
                    // SAFETY: `sel` holds `sel_rows >= 1` rows of `n_sel`, `score` holds `sel_rows * ng_max`; sequential on stream `self.s`.
                    unsafe { lb.launch(cfg1((1, 1), 256)) }?;
                }
                {
                    let mut lb = self.s.launch_builder(&self.qk.attn);
                    lb.arg(&mut ao_i).arg(&qo_r).arg(&qf_i).arg(&kv.k).arg(&kv.v).arg(&sc.sel).arg(&n_sel);
                    lb.arg(&dpos_i).arg(&zero).arg(&nh).arg(&nkv).arg(&scale);
                    // SAFETY: as above.
                    unsafe { lb.launch(cfg1((1, nh), 128)) }?;
                }
            }
        }
        self.mark("attn_core");
        self.dbg("attn_gated", &sc.aout, m * n_qout);
        if m <= 16 && w.o.n_in.is_multiple_of(32) {
            self.quant(&mut sc.a_v, &sc.aout, m * n_qout)?;
        }
        self.mm(&w.o, &mut sc.blk, &sc.aout, &sc.a_v, m)?;
        self.dbg("attn_output", &sc.blk, m * c.hidden);
        Ok(())
    }

    /// Batched single-token decode across `m` distinct sequences (shared dense projections + grouped MoE).
    fn device_step_batched(
        &self,
        sc: &mut Scratch,
        states: &mut [SeqState],
        positions: &[usize],
        need_logits: bool,
    ) -> Result<()> {
        let c = &self.cfg;
        let m = positions.len();
        let (d, hc) = (c.hidden as u32, c.hc as u32);
        self.mark("start");
        {
            let mut lb = self.s.launch_builder(&self.qk.embed_rep);
            lb.arg(&mut sc.res).arg(&sc.emb_in).arg(&d).arg(&hc);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1(((c.hidden as u32).div_ceil(256), m as u32), 256)) }?;
        }
        self.mark("host_embed");
        let (mut gi, mut ai) = (0usize, 0usize);
        for layer in &self.layers {
            if let Some(pw) = layer.ple.as_ref().filter(|_| !self.skip("ple")) {
                self.run_ple_batched(sc, pw, states, m)?;
            }
            self.mark("ple");
            if !self.skip("hc") {
                self.hc_mix(sc, &layer.hc_attn, m)?;
            }
            self.mark("hc_mix");
            match &layer.mixer {
                Mixer::Gdn(w) => {
                    if !self.skip("gdn") {
                        self.run_gdn_batched(sc, w, states, gi, m)?;
                    }
                    gi += 1;
                }
                Mixer::Attn(w) => {
                    if !self.skip("attn") {
                        self.run_attn_batched(sc, w, states, ai, positions)?;
                    }
                    ai += 1;
                }
            }
            self.mark("mixer");
            if !self.skip("combine") {
                self.hc_combine(sc, m)?;
            }
            self.mark("hc_combine");
            if !self.skip("hc") {
                self.hc_mix(sc, &layer.hc_ffn, m)?;
            }
            self.mark("hc_mix");
            if !self.skip("moe") {
                self.run_moe(sc, &layer.moe, m)?;
            }
            if !self.skip("combine") {
                self.hc_combine_ffn(sc, m)?;
            }
            self.mark("hc_combine");
        }
        if !need_logits {
            return Ok(());
        }
        // Final hyper-connection mixer directly on `sc.res [m, hc, d]`, then batched LM head.
        self.hc_mix(sc, &self.head, m)?;
        self.mark("head_mix");
        let v = c.vocab;
        if sc.b_logits.as_ref().is_none_or(|b| b.len() < m * v) {
            sc.b_logits = Some(self.s.alloc_zeros::<f32>(m * v)?);
        }
        let b_logits = sc.b_logits.as_mut().expect("b_logits allocated");
        self.mm(&self.lm_head, b_logits, &sc.mixed, &sc.a_mixed, m)?;
        self.mark("lm_head");
        Ok(())
    }

    fn forward_batched_decode(&mut self, items: &[ForwardItem], wants: &[Want]) -> Result<Vec<Out>> {
        let (idx_ratio, v) = (self.cfg.idx_ratio, self.cfg.vocab);
        let m = items.len();
        ensure!(m >= 1 && m <= self.max_rows, "batched decode of {m} rows (max {})", self.max_rows);
        let mut tokens = Vec::with_capacity(m);
        let mut positions = Vec::with_capacity(m);
        let mut eff_wants = Vec::with_capacity(m);
        let mut states: Vec<SeqState> = Vec::with_capacity(m);
        for (it, want) in items.iter().zip(wants) {
            ensure!(it.tokens.len() == 1, "forward_batched_decode expects 1 token per item");
            match self.ensure_state(it.seq, it.start_pos) {
                Ok(mut st) => {
                    if let Err(e) = self.ensure_cap(&mut st, it.start_pos + 1) {
                        self.seqs.insert(it.seq, st);
                        for (it2, st2) in items.iter().zip(states) {
                            self.seqs.insert(it2.seq, st2);
                        }
                        return Err(e);
                    }
                    states.push(st);
                }
                Err(e) => {
                    for (it2, st2) in items.iter().zip(states) {
                        self.seqs.insert(it2.seq, st2);
                    }
                    return Err(e);
                }
            }
            tokens.push(it.tokens[0]);
            positions.push(it.start_pos);
            eff_wants.push(if it.need_logits { want.clone() } else { Want::None });
        }
        let mut sc = self.sc_take();
        let r = (|| -> Result<Vec<Out>> {
            let max_pos = (sc.score_cap / sc.sel_rows) * idx_ratio;
            for &pos in &positions {
                ensure!(
                    pos + 1 + 2 * idx_ratio <= max_pos,
                    "sequence of {} tokens exceeds the context the indexer buffers were sized for",
                    pos + 1
                );
            }
            let any_logits = eff_wants.iter().any(|w| !matches!(w, Want::None));
            self.upload_inputs_batched(&mut sc, &mut states, &tokens, &positions)?;
            self.device_step_batched(&mut sc, &mut states, &positions, any_logits)?;
            if !any_logits {
                self.s.synchronize()?;
                return Ok(vec![]);
            }
            let any_greedy = eff_wants.iter().any(|w| matches!(w, Want::Greedy));
            let any_sample = eff_wants.iter().any(|w| matches!(w, Want::Sample(_))) && self.k.has_sample_candidates();
            if any_greedy && sc.b_arg_out.as_ref().is_none_or(|b| b.len() < m) {
                sc.b_arg_out = Some(self.s.alloc_zeros::<u32>(m)?);
            }
            if any_sample {
                if sc.b_samp_out.as_ref().is_none_or(|b| b.len() < m * SAMPLE_OUT_STRIDE) {
                    sc.b_samp_out = Some(self.s.alloc_zeros::<f32>(m * SAMPLE_OUT_STRIDE)?);
                }
                if sc.b_samp_inv_t.as_ref().is_none_or(|b| b.len() < m) {
                    sc.b_samp_inv_t = Some(self.s.alloc_zeros::<f32>(m)?);
                }
                if sc.b_samp_seed.as_ref().is_none_or(|b| b.len() < m) {
                    sc.b_samp_seed = Some(self.s.alloc_zeros::<u64>(m)?);
                }
            }
            let b_logits = sc.b_logits.as_ref().expect("b_logits allocated");
            if any_greedy {
                let b_arg_out = sc.b_arg_out.as_mut().expect("b_arg_out allocated");
                self.k.argmax_rows(b_arg_out, b_logits, m as u32, v as u32)?;
            }
            if any_sample {
                let inv: Vec<f32> = eff_wants
                    .iter()
                    .map(|w| if let Want::Sample(rs) = w { rs.inv_temperature() } else { 1.0 })
                    .collect();
                let seeds: Vec<u64> =
                    eff_wants.iter().map(|w| if let Want::Sample(rs) = w { rs.seed } else { 0 }).collect();
                let b_inv = sc.b_samp_inv_t.as_mut().expect("b_samp_inv_t allocated");
                let b_seed = sc.b_samp_seed.as_mut().expect("b_samp_seed allocated");
                let b_samp = sc.b_samp_out.as_mut().expect("b_samp_out allocated");
                self.s.memcpy_htod(&inv, &mut b_inv.slice_mut(0..m))?;
                self.s.memcpy_htod(&seeds, &mut b_seed.slice_mut(0..m))?;
                self.k.sample_candidates(b_samp, b_logits, b_inv, b_seed, m as u32, v as u32, v as u32, 128)?;
            }
            let mut ids = vec![0u32; if any_greedy { m } else { 0 }];
            if any_greedy {
                let b_arg_out = sc.b_arg_out.as_ref().expect("b_arg_out allocated");
                self.s.memcpy_dtoh(&b_arg_out.slice(0..m), &mut ids)?;
            }
            let mut samp = vec![0.0f32; if any_sample { m * SAMPLE_OUT_STRIDE } else { 0 }];
            if any_sample {
                let b_samp = sc.b_samp_out.as_ref().expect("b_samp_out allocated");
                self.s.memcpy_dtoh(&b_samp.slice(0..m * SAMPLE_OUT_STRIDE), &mut samp)?;
            }
            if any_greedy || any_sample {
                self.s.synchronize()?;
            }
            let mut out = Vec::with_capacity(m);
            let mut copied_logits = false;
            for (i, w) in eff_wants.iter().enumerate() {
                let full = |copied: &mut bool| -> Result<Out> {
                    let mut l = vec![0.0f32; v];
                    self.s.memcpy_dtoh(&b_logits.slice(i * v..(i + 1) * v), &mut l)?;
                    *copied = true;
                    Ok(Out::Logits(l))
                };
                match w {
                    Want::None => {}
                    Want::Greedy => out.push(Out::Greedy(ids[i])),
                    Want::Sample(rs) if any_sample => {
                        let cand = parse_sample_row(&samp[i * SAMPLE_OUT_STRIDE..(i + 1) * SAMPLE_OUT_STRIDE], v);
                        if tllm_core::device_sample::plan(&cand, rs).is_some() {
                            out.push(Out::Cand(Box::new(cand)));
                        } else {
                            out.push(full(&mut copied_logits)?);
                        }
                    }
                    _ => out.push(full(&mut copied_logits)?),
                }
            }
            if copied_logits {
                self.s.synchronize()?;
            }
            self.mark("logits_dtoh");
            Ok(out)
        })();
        self.sc_put(sc);
        for (it, mut st) in items.iter().zip(states) {
            st.len = if r.is_ok() { it.start_pos + 1 } else { usize::MAX };
            self.seqs.insert(it.seq, st);
        }
        r
    }

    /// One chunk of one sequence through all layers.
    fn run_chunk(&mut self, seq: SeqId, tokens: &[u32], start_pos: usize, want: &Want) -> Result<Out> {
        let m = tokens.len();
        ensure!(m >= 1 && m <= self.max_rows, "chunk of {m} rows (max {})", self.max_rows);
        let mut st = self.ensure_state(seq, start_pos)?;
        let r = self.run_chunk_inner(seq, &mut st, tokens, start_pos, want);
        if r.is_ok() {
            st.len = start_pos + m;
        } else {
            // the recurrent state is unusable after a failed pass
            st.len = usize::MAX;
        }
        self.seqs.insert(seq, st);
        r
    }

    fn run_chunk_inner(
        &self,
        seq: SeqId,
        st: &mut SeqState,
        tokens: &[u32],
        start_pos: usize,
        want: &Want,
    ) -> Result<Out> {
        let m = tokens.len();
        self.ensure_cap(st, start_pos + m)?;
        let mut sc = self.sc_take();
        let out = self.run_chunk_scratch(&mut sc, seq, st, tokens, start_pos, want);
        self.sc_put(sc);
        out
    }

    fn sc_take(&self) -> Scratch {
        self.sc.borrow_mut().take().expect("scratch in use")
    }

    fn sc_put(&self, sc: Scratch) {
        *self.sc.borrow_mut() = Some(sc);
    }

    fn run_chunk_scratch(
        &self,
        sc: &mut Scratch,
        seq: SeqId,
        st: &mut SeqState,
        tokens: &[u32],
        start_pos: usize,
        want: &Want,
    ) -> Result<Out> {
        let c = &self.cfg;
        let m = tokens.len();
        let need_logits = !matches!(want, Want::None);
        ensure!(
            start_pos + m + 2 * c.idx_ratio <= (sc.score_cap / sc.sel_rows) * c.idx_ratio,
            "sequence of {} tokens exceeds the context the indexer buffers were sized for",
            start_pos + m
        );
        self.upload_inputs(sc, st, tokens, start_pos)?;
        let graphed = m == 1
            && need_logits
            && !self.has_tiered
            && self.prof.is_none()
            && !self.graphs_broken.get()
            && std::env::var_os("TLLM_Q4_NO_GRAPH").is_none()
            && std::env::var_os("TLLM_Q4_TRACE").is_none();
        let replayed = graphed && self.decode_graph(sc, seq, st, start_pos, 1, false)?;
        if !replayed {
            self.device_step(sc, st, start_pos, m, need_logits, false)?;
        }
        // Ingest captured layer taps into DFlash2 draft context (outside the CUDA graph).
        self.dflash_ingest(seq, start_pos, m)?;
        if !need_logits {
            self.s.synchronize()?;
            return Ok(Out::None);
        }
        let v = c.vocab;
        let full = |sc: &Scratch| -> Result<Out> {
            let mut out = vec![0.0f32; v];
            self.s.memcpy_dtoh(&sc.logits, &mut out)?;
            self.s.synchronize()?;
            Ok(Out::Logits(out))
        };
        let out = match want {
            Want::Greedy => {
                self.k.argmax_rows(&mut sc.arg_out, &sc.logits, 1, v as u32)?;
                let mut id = [0u32; 1];
                self.s.memcpy_dtoh(&sc.arg_out, &mut id)?;
                self.s.synchronize()?;
                Out::Greedy(id[0])
            }
            Want::Sample(rs) if self.k.has_sample_candidates() => {
                let inv_t = [rs.inv_temperature()];
                let seed = [rs.seed];
                self.s.memcpy_htod(&inv_t, &mut sc.samp_inv_t)?;
                self.s.memcpy_htod(&seed, &mut sc.samp_seed)?;
                self.k.sample_candidates(
                    &mut sc.samp_out,
                    &sc.logits,
                    &sc.samp_inv_t,
                    &sc.samp_seed,
                    1,
                    v as u32,
                    v as u32,
                    128,
                )?;
                let mut row = vec![0.0f32; SAMPLE_OUT_STRIDE];
                self.s.memcpy_dtoh(&sc.samp_out.slice(0..SAMPLE_OUT_STRIDE), &mut row)?;
                self.s.synchronize()?;
                let cand = parse_sample_row(&row, v);
                if tllm_core::device_sample::plan(&cand, rs).is_some() {
                    Out::Cand(Box::new(cand))
                } else {
                    full(sc)?
                }
            }
            _ => full(sc)?,
        };
        self.mark("logits_dtoh");
        Ok(out)
    }
}

/// What a chunk should hand back.
#[derive(Clone)]
enum Want {
    /// prefill chunk: nothing (no head, no logits)
    None,
    Logits,
    Greedy,
    Sample(DeviceSampling),
}

enum Out {
    None,
    Logits(Vec<f32>),
    Greedy(u32),
    Cand(Box<SampleCandidates>),
}

/// Maximum sequences per batched decode LM-head call (bounds temporary `[B, vocab]` logits VRAM).
const MAX_DECODE_BATCH: usize = 64;

impl Qwen4Backend {
    fn flush_decode(
        &mut self,
        items: &[ForwardItem],
        wants: &[Want],
        start: usize,
        end: usize,
        out: &mut Vec<Out>,
    ) -> Result<()> {
        if end == start {
            return Ok(());
        }
        if end - start == 1 {
            let it = &items[start];
            let w = if it.need_logits { &wants[start] } else { &Want::None };
            let r = self.run_chunk(it.seq, &it.tokens, it.start_pos, w)?;
            if !matches!(r, Out::None) {
                out.push(r);
            }
        } else {
            out.extend(self.forward_batched_decode(&items[start..end], &wants[start..end])?);
        }
        Ok(())
    }

    fn forward_wanted(&mut self, items: &[ForwardItem], wants: &[Want]) -> Result<Vec<Out>> {
        let mut out = Vec::new();
        let cap = self.max_rows.min(MAX_DECODE_BATCH);
        let mut batch_start = 0usize;
        let mut batch_len = 0usize;
        for (idx, (it, want)) in items.iter().zip(wants).enumerate() {
            if it.tokens.len() == 1 {
                let dup = items[batch_start..batch_start + batch_len].iter().any(|p| p.seq == it.seq);
                if batch_len > 0 && (dup || batch_len >= cap) {
                    self.flush_decode(items, wants, batch_start, batch_start + batch_len, &mut out)?;
                    batch_len = 0;
                }
                if batch_len == 0 {
                    batch_start = idx;
                }
                batch_len += 1;
                continue;
            }
            if batch_len > 0 {
                self.flush_decode(items, wants, batch_start, batch_start + batch_len, &mut out)?;
                batch_len = 0;
            }
            let mut done = 0usize;
            while done < it.tokens.len() {
                let n = (it.tokens.len() - done).min(self.max_rows);
                let last = done + n == it.tokens.len();
                let w = if last && it.need_logits { want } else { &Want::None };
                let r = self.run_chunk(it.seq, &it.tokens[done..done + n], it.start_pos + done, w)?;
                if !matches!(r, Out::None) {
                    out.push(r);
                }
                done += n;
            }
        }
        if batch_len > 0 {
            self.flush_decode(items, wants, batch_start, batch_start + batch_len, &mut out)?;
        }
        Ok(out)
    }

    fn verify_draft_inner(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        greedy: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        let m = tokens.len();
        if m == 0 {
            return Ok((vec![], vec![]));
        }
        let block_size = {
            let df_cell = self.dflash.as_ref().context("verify_draft_inner requires dflash")?;
            df_cell.borrow().rb.block_size
        };
        ensure!(m <= block_size, "Qwen4 verify_draft of {m} tokens exceeds draft block_size {block_size}");
        let t0 = std::time::Instant::now();
        let mut st = self.ensure_state(seq, start_pos)?;
        let c = &self.cfg;
        self.ensure_cap(&mut st, start_pos + m)?;
        // Snapshot pre-verify recurrent state so `truncate_seq` can roll back rejected drafts.
        {
            let df_cell = self.dflash.as_ref().expect("checked");
            let mut df = df_cell.borrow_mut();
            for (gi, gs) in st.gdn.iter().enumerate() {
                self.s.memcpy_dtod(&gs.s, &mut df.rb.gdn_s[gi])?;
                self.s.memcpy_dtod(&gs.conv, &mut df.rb.gdn_conv[gi])?;
            }
            if let (Some(src), Some(dst)) = (st.ple_hist.as_ref(), df.rb.ple_hist.as_mut()) {
                self.s.memcpy_dtod(src, dst)?;
            }
            df.rb.ple_prev.clone_from(&st.ple_prev);
            df.rb.verify_toks.clear();
            df.rb.verify_toks.extend_from_slice(tokens);
            df.rb.pending = None;
        }
        let mut sc = self.sc_take();
        let step_res = (|| -> Result<()> {
            ensure!(
                start_pos + m + 2 * c.idx_ratio <= (sc.score_cap / sc.sel_rows) * c.idx_ratio,
                "sequence of {} tokens exceeds the context the indexer buffers were sized for",
                start_pos + m
            );
            self.upload_inputs(&mut sc, &mut st, tokens, start_pos)?;
            let graphed = m <= 16
                && !self.has_tiered
                && self.prof.is_none()
                && self.gprof.is_none()
                && std::env::var_os("TLLM_Q4_NO_GRAPH").is_none()
                && std::env::var_os("TLLM_Q4_TRACE").is_none()
                && std::env::var_os("TLLM_Q4_VERIFY_GRAPH").is_none_or(|v| v != "0");
            let replayed = graphed && self.decode_graph(&mut sc, seq, &mut st, start_pos, m, true)?;
            if !replayed {
                self.device_step(&mut sc, &mut st, start_pos, m, true, true)?;
            }
            Ok(())
        })();
        self.sc_put(sc);
        if let Err(e) = step_res {
            st.len = usize::MAX;
            self.seqs.insert(seq, st);
            return Err(e);
        }
        st.len = start_pos + m;
        self.seqs.insert(seq, st);
        {
            let df_cell = self.dflash.as_ref().expect("checked");
            df_cell.borrow_mut().rb.pending = Some((seq, start_pos, m));
        }
        self.dflash_ingest(seq, start_pos, m)?;
        let v = c.vocab;
        let df_cell = self.dflash.as_ref().expect("checked");
        let mut df = df_cell.borrow_mut();
        let out = if greedy {
            let head = &mut df.head;
            self.k.argmax_rows(&mut head.arg_out, &head.logits, m as u32, v as u32)?;
            let mut ids = vec![0u32; m];
            self.s.memcpy_dtoh(&head.arg_out.slice(0..m), &mut ids)?;
            self.s.synchronize()?;
            (vec![], ids)
        } else {
            let mut flat = vec![0.0f32; m * v];
            self.s.memcpy_dtoh(&df.head.logits.slice(0..m * v), &mut flat)?;
            self.s.synchronize()?;
            let rows = flat.chunks_exact(v).map(|r| r.to_vec()).collect();
            (rows, vec![])
        };
        df.stats.verifies += 1;
        df.stats.verify_rows += m as u64;
        df.stats.verify_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }
}

impl Backend for Qwen4Backend {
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
        let wants: Vec<Want> = items
            .iter()
            .enumerate()
            .map(|(i, _)| if fast_greedy.get(i).copied().unwrap_or(false) { Want::Greedy } else { Want::Logits })
            .collect();
        Ok(self
            .forward_wanted(items, &wants)?
            .into_iter()
            .map(|o| match o {
                Out::Logits(l) => StepLogits::Full(l),
                Out::Greedy(t) => StepLogits::GreedyToken(t),
                _ => unreachable!(),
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
        let wants: Vec<Want> = items
            .iter()
            .enumerate()
            .map(|(i, _)| match (fast_greedy.get(i).copied().unwrap_or(false), sampling.get(i).copied().flatten()) {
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
                Out::None => unreachable!(),
            })
            .collect())
    }

    fn propose_draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let Some(df_cell) = self.dflash.as_ref() else {
            return Ok(vec![]);
        };
        let Some(&anchor) = tokens.last() else {
            return Ok(vec![]);
        };
        if max_draft == 0 {
            return Ok(vec![]);
        }
        let mut df = df_cell.borrow_mut();
        df.stats.score(seq, tokens);
        let t0 = std::time::Instant::now();
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab);
        let (s, k, canon, lm_head) = (&self.s, &self.k, self.canon.as_ref(), &self.lm_head);
        let Q4Dflash { draft, token_embd_gpu, head: hbuf, stats, .. } = &mut *df;
        let shared = std::cell::RefCell::new(hbuf);
        let mut head = |normed: &CudaSlice<f32>, rows: usize, top_k: usize| {
            let mut hb = shared.borrow_mut();
            q4_dflash_head_host(s, k, canon, lm_head, &mut hb, vocab, h, normed, rows, top_k)
        };
        let mut head_dev = |normed: &CudaSlice<f32>,
                            normed_act: Option<&CudaSlice<u8>>,
                            rows: usize,
                            top_k: usize,
                            ci: &mut CudaSlice<u32>,
                            cv: &mut CudaSlice<f32>| {
            let mut hb = shared.borrow_mut();
            q4_dflash_head_dev(s, k, canon, lm_head, &mut hb, vocab, h, normed, normed_act, rows, top_k, ci, cv)
        };
        let (out, _steady) = draft.draft_dev_tracked_act(
            seq,
            anchor,
            tokens.len() - 1,
            max_draft,
            token_embd_gpu,
            &mut head,
            Some(&mut head_dev),
        )?;
        if !out.is_empty() {
            stats.drafts += 1;
            stats.proposed += out.len() as u64;
            stats.draft_ms += t0.elapsed().as_secs_f64() * 1e3;
            stats.last.insert(seq, (tokens.len(), out.clone()));
            stats.maybe_log();
        }
        Ok(out)
    }

    fn verify_draft(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if self.dflash.is_some() {
            return Ok(self.verify_draft_inner(seq, start_pos, tokens, false)?.0);
        }
        let mut out = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            let rows = self.forward(&[ForwardItem {
                seq,
                tokens: vec![tok],
                start_pos: start_pos + i,
                block_table: block_table.to_vec(),
                need_logits: true,
                embed_overrides: vec![],
            }])?;
            if let Some(r) = rows.into_iter().next() {
                out.push(r);
            }
        }
        Ok(out)
    }

    fn verify_draft_greedy(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<u32>> {
        if self.dflash.is_some() {
            return Ok(self.verify_draft_inner(seq, start_pos, tokens, true)?.1);
        }
        let rows = self.verify_draft(seq, start_pos, tokens, block_table)?;
        Ok(rows
            .iter()
            .map(|r| {
                r.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i as u32).unwrap_or(0)
            })
            .collect())
    }

    fn truncate_seq(&mut self, seq: SeqId, keep_len: usize) {
        let Some(df_cell) = self.dflash.as_ref() else { return };
        let mut df = df_cell.borrow_mut();
        df.draft.truncate(seq, keep_len);
        let pending = df.rb.pending.take();
        let Some(mut st) = self.seqs.remove(&seq) else { return };
        if keep_len >= st.len {
            self.seqs.insert(seq, st);
            return;
        }
        let Some((p_seq, start_pos, m)) = pending else {
            tracing::warn!(seq, keep_len, st_len = st.len, "Qwen4 truncate_seq without pending verify snapshot");
            self.seqs.insert(seq, st);
            return;
        };
        if p_seq != seq || keep_len < start_pos || keep_len > start_pos + m || st.len != start_pos + m {
            tracing::warn!(
                seq,
                keep_len,
                st_len = st.len,
                p_seq,
                start_pos,
                m,
                "Qwen4 truncate_seq mismatch against pending verify snapshot"
            );
            self.seqs.insert(seq, st);
            return;
        }
        let c = &self.cfg;
        let t_keep = keep_len - start_pos;
        let mut sc = self.sc_take();
        let res = (|| -> Result<()> {
            let cd = c.conv_dim() as u32;
            let kk = c.conv_k as u32;
            let (nk, nv, bs, eps) = (c.gdn_k_heads as u32, c.gdn_v_heads as u32, (2 * c.gdn_v_heads) as u32, c.eps);
            let mut gi = 0usize;
            for layer in &self.layers {
                if let Mixer::Gdn(w) = &layer.mixer {
                    let gs = &mut st.gdn[gi];
                    self.s.memcpy_dtod(&df.rb.gdn_s[gi], &mut gs.s)?;
                    self.s.memcpy_dtod(&df.rb.gdn_conv[gi], &mut gs.conv)?;
                    if t_keep > 0 {
                        let rows = t_keep as u32;
                        {
                            let mut lb = self.s.launch_builder(&self.qk.gdn_conv_state);
                            lb.arg(&mut gs.conv).arg(&df.rb.big_conv[gi]).arg(&rows).arg(&cd).arg(&kk).arg(&cd);
                            // SAFETY: `big_conv[gi]` holds `m >= t_keep` rows of width `cd`.
                            unsafe { lb.launch(cfg1((cd.div_ceil(128), 1), 128)) }?;
                        }
                        let zo = 0u32;
                        {
                            let mut lb = self.s.launch_builder(&self.qk.gdn_scan);
                            lb.arg(&mut sc.yn)
                                .arg(&mut sc.a_v)
                                .arg(&df.rb.conv_out[gi])
                                .arg(&df.rb.ba[gi])
                                .arg(&w.a_neg)
                                .arg(&w.dt)
                                .arg(&mut gs.s)
                                .arg(&df.rb.conv_out[gi])
                                .arg(&w.norm)
                                .arg(&rows)
                                .arg(&nk)
                                .arg(&nv)
                                .arg(&cd)
                                .arg(&bs)
                                .arg(&cd)
                                .arg(&zo)
                                .arg(&eps);
                            // SAFETY: `conv_out[gi]` has `cd >= vd` floats/row for `m >= t_keep` rows;
                            // `sc.yn`/`sc.a_v` are sized for `max_rows >= m`; `z` output is discarded.
                            unsafe { lb.launch(cfg1((nv, 1), 512)) }?;
                        }
                    }
                    gi += 1;
                }
            }
            if let (Some(hist), Some(saved_hist)) = (st.ple_hist.as_mut(), df.rb.ple_hist.as_ref()) {
                self.s.memcpy_dtod(saved_hist, hist)?;
                st.ple_prev.clone_from(&df.rb.ple_prev);
                if t_keep > 0 {
                    let ple_normed = df.rb.ple_normed.as_ref().context("missing PLE rollback buffer")?;
                    let rows = t_keep as u32;
                    let hcd = c.hc_dim() as u32;
                    let hlen = ((c.ple_conv_k - 1) * c.ple_ngram) as u32;
                    {
                        let mut lb = self.s.launch_builder(&self.qk.ple_hist);
                        lb.arg(hist).arg(ple_normed).arg(&rows).arg(&hcd).arg(&hlen);
                        // SAFETY: `ple_normed` holds `m >= t_keep` rows of width `hcd`.
                        unsafe { lb.launch(cfg1((hcd.div_ceil(256), 1), 256)) }?;
                    }
                    let n_prev = c.ple_ngram - 1;
                    if n_prev > 0 {
                        for &tok in &df.rb.verify_toks[..t_keep] {
                            st.ple_prev.rotate_left(1);
                            st.ple_prev[n_prev - 1] = tok;
                        }
                    }
                }
            }
            Ok(())
        })();
        self.sc_put(sc);
        match res {
            Ok(()) => st.len = keep_len,
            Err(e) => {
                tracing::error!(seq, keep_len, "Qwen4 truncate_seq replay failed: {e:#}");
                st.len = usize::MAX;
            }
        }
        self.seqs.insert(seq, st);
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Qwen4 is a chat/completion model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: SeqId) {
        self.prof_report();
        self.seqs.remove(&seq);
        self.graphs.borrow_mut().retain(|k, _| k.0 != seq);
        self.verify_graphs_broken.borrow_mut().retain(|k| k.0 != seq);
        if let Some(df_cell) = self.dflash.as_ref() {
            let mut df = df_cell.borrow_mut();
            df.draft.release(seq);
            df.stats.last.remove(&seq);
            if df.rb.pending.is_some_and(|(s, _, _)| s == seq) {
                df.rb.pending = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_table_matches_neox_pairs() {
        let t = rope_table(3, 2, 1, 8, 10000.0);
        assert_eq!(t.len(), 16);
        // row 0 = position 3: cos(3 * 10000^0) ... first frequency is 1
        assert!((t[0] - 3.0f64.cos() as f32).abs() < 1e-6);
        assert!((t[4] - 3.0f64.sin() as f32).abs() < 1e-6);
        let t = rope_table(0, 3, 4, 8, 10000.0);
        assert!((t[8] - 4.0f64.cos() as f32).abs() < 1e-6);
    }

    #[test]
    fn qwen4_ptx_silu_mul_quant_q8_sanity() {
        assert!(QWEN4_PTX.contains(".version 7.0"));
        assert!(QWEN4_PTX.contains(".target sm_75"));
        assert!(QWEN4_PTX.contains(".address_size 64"));
        assert!(QWEN4_PTX.contains(".visible .entry q4_silu_mul_quant_q8("));
        assert!(QWEN4_PTX.contains("shfl.sync.bfly.b32"));
        assert!(QWEN4_PTX.contains("mul.wide.u32 %rd6, %r7, 40;"));
        assert!(QWEN4_PTX.contains("st.global.b8 [%rd9+8], %r37;"));
        // verify IEEE bit-patterns embedded in PTX match exact f32 constants
        assert_eq!(f32::from_bits(0xBFB8AA3B), -std::f32::consts::LOG2_E);
        assert_eq!(f32::from_bits(0x3F800000), 1.0f32);
        assert_eq!(f32::from_bits(0x42FE0000), 127.0f32);
        assert_eq!(f32::from_bits(0x3F000000), 0.5f32);
        assert_eq!(f32::from_bits(0xBF000000), -0.5f32);
        assert_eq!(f32::from_bits(0xCF000000), -2147483648.0f32);
        assert_eq!(f32::from_bits(0x4EFFFFFF), 2147483520.0f32);
    }

    #[test]
    fn bf16_rows_widen() {
        let mut o = [0.0f32; 2];
        bf16_row(&[0x80, 0x3f, 0x00, 0xc0], &mut o);
        assert_eq!(o, [1.0, -2.0]);
    }

    /// `TLLM_Q4_MODEL=<gguf>`: decode (`tg`) and prefill (`pp512` / `pp2048`) throughput, llama-bench style.
    #[test]
    #[ignore]
    fn speed_bench() {
        let Ok(path) = std::env::var("TLLM_Q4_MODEL") else { return };
        let g = Gguf::open(&path).unwrap();
        let cfg = Q4Config::from_gguf(&g).unwrap();
        drop(g);
        let max_rows: usize = std::env::var("TLLM_Q4_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let mut be = Qwen4Backend::load(
            &path,
            cfg,
            Q4LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 0,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 16384,
                max_rows,
                draft_path: None,
            },
        )
        .unwrap();
        let mk = |seq: u64, tokens: Vec<u32>, pos: usize, logits: bool| ForwardItem {
            seq,
            tokens,
            start_pos: pos,
            block_table: vec![],
            need_logits: logits,
            embed_overrides: vec![],
        };
        // pseudo-text: varied ids from the low vocabulary
        let toks = |n: usize| -> Vec<u32> { (0..n).map(|i| 1000 + ((i * 7919 + i * i * 31) % 50000) as u32).collect() };
        let pp: Vec<usize> = std::env::var("TLLM_Q4_PP")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or(vec![512, 2048]);
        for (i, &n) in pp.iter().enumerate() {
            let seq = 10 + i as u64;
            // warm-up
            be.forward(&[mk(seq, toks(64), 0, true)]).unwrap();
            let t0 = std::time::Instant::now();
            be.forward(&[mk(seq, toks(n), 0, true)]).unwrap();
            eprintln!("BENCH pp{n} {:.1} tok/s", n as f64 / t0.elapsed().as_secs_f64());
            be.release(seq);
        }
        let seq = 50;
        let l = be.forward(&[mk(seq, toks(32), 0, true)]).unwrap().remove(0);
        let mut next = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let mut pos = 32;
        let mut t_start = std::time::Instant::now();
        for step in 0..136 {
            if step == 8 {
                t_start = std::time::Instant::now();
            }
            next = match be.forward_step(&[mk(seq, vec![next], pos, true)], &[true]).unwrap().remove(0) {
                StepLogits::GreedyToken(t) => t,
                StepLogits::Full(_) => 0,
            };
            pos += 1;
        }
        eprintln!("BENCH tg128 {:.1} tok/s", 128.0 / t_start.elapsed().as_secs_f64());
        be.prof_report();
    }

    /// Needs a GPU and `TLLM_Q4_MODEL`: on identical random inputs, the expert-grouped MoE (dp4a tiles, tensor-core tiles
    /// of 8 and 16 tokens) must reproduce the per-pair path for every layer (the layers with `Q2_0` / `Q5_K` experts read
    /// f32 activations in the per-pair path, so those get a looser bound).
    #[test]
    #[ignore]
    fn grouped_moe_matches_per_pair() {
        let Ok(path) = std::env::var("TLLM_Q4_MODEL") else { return };
        let g = Gguf::open(&path).unwrap();
        let cfg = Q4Config::from_gguf(&g).unwrap();
        drop(g);
        let mut be = Qwen4Backend::load(
            &path,
            cfg,
            Q4LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 0,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 2048,
                max_rows: 512,
                draft_path: None,
            },
        )
        .unwrap();
        let d = be.cfg.hidden;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // sum of 4 uniforms: a cheap bell shape
            (0..4).map(|i| ((seed >> (11 + 9 * i)) & 0x1ff) as f32 / 511.0 - 0.5).sum::<f32>()
        };
        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
            let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
            (num / den).sqrt()
        };
        for m in [37usize, 512] {
            let x: Vec<f32> = (0..m * d).map(|_| rnd()).collect();
            for il in 0..be.cfg.n_layers {
                let mut outs: Vec<(&str, Vec<f32>)> = Vec::new();
                for (label, group_min, no_mma, mma16_min) in [
                    ("per-pair", usize::MAX, true, usize::MAX),
                    ("dp4a grouped", 1, true, usize::MAX),
                    ("mma8", 1, false, usize::MAX),
                    ("mma16", 1, false, 1),
                ] {
                    be.group_min = group_min;
                    be.mma16_min = mma16_min;
                    if no_mma {
                        std::env::set_var("TLLM_Q4_NO_MMA", "1");
                    } else {
                        std::env::remove_var("TLLM_Q4_NO_MMA");
                    }
                    let mut sc = be.sc_take();
                    be.s.memcpy_htod(&x, &mut sc.mixed).unwrap();
                    be.quant(&mut sc.a_mixed, &sc.mixed, m * d).unwrap();
                    be.run_moe(&mut sc, &be.layers[il].moe, m).unwrap();
                    let mut out = vec![0.0f32; m * d];
                    be.s.memcpy_dtoh(&sc.blk.slice(0..m * d), &mut out).unwrap();
                    be.s.synchronize().unwrap();
                    be.sc_put(sc);
                    outs.push((label, out));
                }
                let k_only = matches!(
                    (be.layers[il].moe.gate_ty, be.layers[il].moe.down_ty),
                    (GgmlType::Q2K | GgmlType::Q3K, GgmlType::Q2K | GgmlType::Q3K)
                );
                let bound: f64 = if k_only { 5e-4 } else { 3e-2 };
                let r_dp = rel(&outs[1].1, &outs[0].1);
                let r_mma8 = rel(&outs[2].1, &outs[1].1);
                let r_mma16 = rel(&outs[3].1, &outs[1].1);
                eprintln!(
                    "m={m} layer {il} ({:?}/{:?}): dp4a vs per-pair {r_dp:.2e}, mma8 vs dp4a {r_mma8:.2e}, mma16 vs dp4a {r_mma16:.2e}",
                    be.layers[il].moe.gate_ty, be.layers[il].moe.down_ty
                );
                assert!(r_dp < bound, "layer {il}: grouped dp4a drifts from per-pair ({r_dp})");
                assert!(r_mma8 < 5e-4, "layer {il}: mma8 drifts from dp4a grouped ({r_mma8})");
                assert!(r_mma16 < 5e-4, "layer {il}: mma16 drifts from dp4a grouped ({r_mma16})");
            }
        }
    }

    /// Needs a GPU and `TLLM_Q4_MODEL`: the batched indexer scoring (sparse attention beyond the dense window) must give the
    /// same logits as the per-row scoring inside the selection kernel.
    #[test]
    #[ignore]
    fn batched_indexer_scores_match() {
        let Ok(path) = std::env::var("TLLM_Q4_MODEL") else { return };
        let run = |off: bool| -> Vec<f32> {
            if off {
                std::env::set_var("TLLM_Q4_NO_BATCHSEL", "1");
            } else {
                std::env::remove_var("TLLM_Q4_NO_BATCHSEL");
            }
            let g = Gguf::open(&path).unwrap();
            let cfg = Q4Config::from_gguf(&g).unwrap();
            drop(g);
            let mut be = Qwen4Backend::load(
                &path,
                cfg,
                Q4LoadOpts {
                    ordinal: 0,
                    cc: ComputeCap::new(8, 6),
                    kv_bytes_budget: 0,
                    kv_cache_dtype: "f16".into(),
                    kv_block_size: 16,
                    max_context: 8192,
                    max_rows: 512,
                    draft_path: None,
                },
            )
            .unwrap();
            let tokens: Vec<u32> = (0..3500).map(|i| 1000 + ((i * 7919 + i * i * 31) % 50000) as u32).collect();
            let item = ForwardItem {
                seq: 9,
                tokens,
                start_pos: 0,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            };
            be.forward(&[item]).unwrap().remove(0)
        };
        let a = run(true);
        let b = run(false);
        let num: f64 = a.iter().zip(&b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
        let rel = (num / den).sqrt();
        eprintln!("batched vs per-row indexer scoring: relative logits error {rel:.3e}");
        assert!(rel < 5e-2, "indexer scoring drift {rel}");
    }

    /// Needs a GPU and `TLLM_Q4_MODEL=<...-00001-of-00002.gguf>` (+ `TLLM_Q4_PTX` for a fresh PTX): greedy decode of a
    /// fixed prompt must reproduce the llama.cpp (PR #33626) token ids.
    #[test]
    #[ignore]
    fn greedy_matches_llama_cpp() {
        let Ok(path) = std::env::var("TLLM_Q4_MODEL") else { return };
        let g = Gguf::open(&path).unwrap();
        let cfg = Q4Config::from_gguf(&g).unwrap();
        drop(g);
        let mut be = Qwen4Backend::load(
            &path,
            cfg,
            Q4LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 0,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 8192,
                max_rows: 512,
                draft_path: None,
            },
        )
        .unwrap();
        // (prompt ids, llama.cpp greedy ids); peaked prompts, the "capital of" one is nearly flat between countries
        let cases: [(Vec<u32>, Vec<u32>); 4] = [
            (
                vec![760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 561, 3841, 13477, 37550],
                vec![
                    33075, 888, 279, 15217, 5388, 13, 561, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 561,
                    3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 561, 3841, 13477, 37550, 33075, 888, 279,
                    15217, 5388, 13, 561, 3841, 13477, 37550,
                ],
            ),
            (
                vec![727, 73111, 1393, 1590, 198, 262, 413, 307, 2564, 220, 16, 25, 198, 285, 460, 307, 198, 262, 460],
                vec![
                    73111, 1393, 12, 16, 8, 478, 73111, 1393, 12, 17, 8, 271, 1302, 925, 564, 38044, 7, 16, 15, 578,
                    198, 1302, 925, 564, 38044, 7, 16, 20, 578, 198, 1302, 925, 564, 38044, 7, 17, 15, 578, 198, 1302,
                ],
            ),
            (
                vec![
                    16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220, 21, 11, 220, 22, 11, 220, 23, 11,
                    220, 24, 11, 220, 16, 15, 11, 220, 16, 16, 11,
                ],
                vec![
                    220, 16, 17, 11, 220, 16, 18, 11, 220, 16, 19, 11, 220, 16, 20, 11, 220, 16, 21, 11, 220, 16, 22,
                    11, 220, 16, 23, 11, 220, 16, 24, 11, 220, 17, 15, 11, 220, 17, 16, 11,
                ],
            ),
            (
                vec![760, 2250, 5839, 7736, 513, 2438, 11, 6105, 11, 321],
                vec![
                    13358, 13, 93261, 2438, 321, 13358, 18082, 18016, 13, 93261, 6105, 321, 13358, 18082, 5983, 13,
                    93261, 2438, 321, 6105, 18082, 24142, 13, 271, 32, 46026, 16661, 314, 7840, 7736, 25, 2438, 11,
                    18016, 11, 13358, 11, 5983, 11, 6105,
                ],
            ),
        ];
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let mk = |seq: u64, tokens: Vec<u32>, pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos: pos,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        let mut worst = usize::MAX;
        for (ci, (prompt, want)) in cases.iter().enumerate() {
            let seq = 100 + ci as u64;
            let mut got = Vec::new();
            let l = be.forward(&[mk(seq, prompt.clone(), 0)]).unwrap().remove(0);
            if std::env::var("TLLM_Q4_TRACE").is_ok() {
                eprintln!("prefill top: {}", argmax(&l));
                return;
            }
            let mut next = argmax(&l);
            let mut pos = prompt.len();
            be.prof_report();
            let t0 = std::time::Instant::now();
            for _ in 0..want.len() {
                got.push(next);
                // the server's fast-greedy path: argmax on the GPU, one token id back
                next = match be.forward_step(&[mk(seq, vec![next], pos)], &[true]).unwrap().remove(0) {
                    StepLogits::GreedyToken(t) => t,
                    StepLogits::Full(l) => argmax(&l),
                };
                pos += 1;
            }
            eprintln!("decode {:.1} tok/s", want.len() as f64 / t0.elapsed().as_secs_f64());
            be.prof_report();
            let n = got.iter().zip(want.iter()).take_while(|(a, b)| a == b).count();
            eprintln!("case {ci}: {n}/{} leading tokens match\n got  {got:?}\n want {want:?}", want.len());
            worst = worst.min(n);
        }
        assert!(worst >= 24, "only {worst} leading tokens match llama.cpp");
    }
}
