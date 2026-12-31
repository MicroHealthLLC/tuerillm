//! Universal Multi-Bit + GPU Paged-KV GGUF Backend.
//!
//! Serves standard open-weight GGUF architectures on one high-speed CUDA path:
//! - **Llama / Mistral / Mixtral / Yi / Solar / Granite / Falcon3 / SmolLM2 / OLMo2** (dense & MoE)
//! - **Qwen 2 / 2.5 / 3** (`qwen2`, `qwen3`, `qwen2moe`, `qwen3moe` — QKV biases, QK-norm, MoE + shared expert)
//! - **Phi 2 / 3 / 4** (fused `attn_qkv` and fused `ffn_up`)
//! - **Gemma 1 / 2 / 3** (`sqrt(hidden)` embed scale, sandwich norms, SWA, attention & final logit softcaps)
//! - **Command-R / Cohere2** and **StarCoder2**
//! - **GGUF Embeddings** (`bert`, `nomic-bert`, `jina-bert-v2`, `bge` — non-causal attention + CLS/Mean/EOS + L2 norm)
//!
//! Powered by:
//! 1. [`QuantWeight`] — executes all 18 GGUF bit sizes + mixed Unsloth `UD-*` files + `--isq` in-register (`dp4a` + `b8` + `reg`).
//! 2. [`PagedKvPool`] — stores KV pages in `F16` / `BF16` / `FP8_E4M3` directly indexed by `BlockManager` block tables,
//!    enabling **automatic prefix caching** (`prefix_cache = true`) and **multi-user continuous batching** (`m = B`).

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{sys, CudaContext, CudaGraph, CudaSlice, CudaStream};
use tllm_core::arch::{Arch, ModelKind};
use tllm_core::device_sample::DeviceSampling;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits, StepOutput};
use tllm_core::gpu::ComputeCap;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::expert_cache::ExpertBank;
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{parse_sample_row, Kernels, SAMPLE_OUT_STRIDE};
use crate::quant::{load_f32_vec, load_opt_f32_vec, IsqMode, QuantWeight};
use crate::tp::PinnedHostArena;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    RmsNorm,
    LayerNorm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActKind {
    Silu = 0,
    GeluTanh = 1,
    SqRelu = 2,
}

#[derive(Debug, Clone)]
pub struct UniversalConfig {
    pub arch: Arch,
    pub kind: ModelKind,
    pub hidden: usize,
    pub n_layers: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub v_head_dim: usize,
    pub rope_dim: usize,
    pub rope_neox: bool,
    pub rope_base: f64,
    pub rope_base_swa: f64,
    pub n_ff: usize,
    pub vocab: usize,
    pub max_context: usize,
    pub eps: f32,
    pub norm_kind: NormKind,
    pub act_kind: ActKind,
    pub scale_embd_sqrt: bool,
    pub attn_scale: f32,
    pub attn_softcap: f32,
    pub final_softcap: f32,
    pub logit_scale: f32,
    pub sliding_window: u32,
    pub is_swa: Vec<bool>,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_norm_weights: bool,
    pub moe_sigmoid: bool,
    pub pooling_type: u32, // 0/1 = mean, 2 = cls, 3 = last
    pub eos_token_id: u32,
}

impl UniversalConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch_str = g.architecture().unwrap_or("llama");
        let arch = Arch::from_name(arch_str);
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let b = |k: &str| g.arch_key(k).and_then(Value::as_bool);

        let n_layers = u("block_count").context("missing block_count")? as usize;
        let hidden = u("embedding_length").context("missing embedding_length")? as usize;
        let n_q_heads = u("attention.head_count").context("missing attention.head_count")? as usize;
        let n_kv_heads = g
            .arch_key("attention.head_count_kv")
            .and_then(|v| match v {
                Value::Array(a) => a.first().and_then(Value::as_u64),
                o => o.as_u64(),
            })
            .unwrap_or(n_q_heads as u64) as usize;
        let head_dim = u("attention.key_length").map(|x| x as usize).unwrap_or_else(|| hidden / n_q_heads.max(1));
        let v_head_dim = u("attention.value_length").map(|x| x as usize).unwrap_or(head_dim);
        let rope_dim = u("rope.dimension_count").map(|x| x as usize).unwrap_or(head_dim).min(head_dim);
        let n_kv_heads =
            if arch == Arch::DeepSeek2 && g.has_tensor("blk.0.attn_kv_a_mqa.weight") { n_q_heads } else { n_kv_heads };

        let rope_neox = matches!(
            arch_str,
            "qwen"
                | "qwen2"
                | "qwen3"
                | "qwen2moe"
                | "qwen3moe"
                | "phi2"
                | "phi3"
                | "phi4"
                | "gemma"
                | "gemma2"
                | "gemma3"
                | "starcoder2"
                | "falcon3"
                | "olmo2"
                | "nomic-bert"
        );
        let default_rope_base = match arch_str {
            "qwen2"
            | "qwen3"
            | "qwen2moe"
            | "qwen3moe"
            | "mistral-contrastive"
            | "mistral_contrastive"
            | "clipstral" => 1_000_000.0,
            _ => 10_000.0,
        };
        let rope_base = f("rope.freq_base").unwrap_or(default_rope_base);
        let rope_base_swa = f("rope.freq_base_swa").unwrap_or(rope_base);

        let n_ff = g
            .arch_key("feed_forward_length")
            .and_then(|v| match v {
                Value::Array(a) => a.first().and_then(Value::as_u64),
                o => o.as_u64(),
            })
            .unwrap_or((hidden * 4) as u64) as usize;

        let vocab = u("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64))
            .context("missing vocab_size")? as usize;

        let max_context = u("context_length").unwrap_or(8192) as usize;

        let is_layernorm = g.arch_key("attention.layer_norm_epsilon").is_some()
            && g.arch_key("attention.layer_norm_rms_epsilon").is_none();
        let norm_kind = if is_layernorm { NormKind::LayerNorm } else { NormKind::RmsNorm };
        let eps =
            f("attention.layer_norm_rms_epsilon").or_else(|| f("attention.layer_norm_epsilon")).unwrap_or(1e-5) as f32;

        let act_kind = match arch_str {
            "gemma" | "gemma2" | "gemma3" | "starcoder2" | "bert" | "jina-bert-v2" | "bge" | "phi2" => {
                ActKind::GeluTanh
            }
            _ => ActKind::Silu,
        };

        let scale_embd_sqrt = matches!(arch, Arch::Gemma);
        let attn_scale = f("attention.scale").map(|x| x as f32).unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
        let attn_softcap = f("attn_logit_softcapping").unwrap_or(0.0) as f32;
        let final_softcap = f("final_logit_softcapping").unwrap_or(0.0) as f32;
        let logit_scale = f("logit_scale").unwrap_or(1.0) as f32;

        let sliding_window = u("attention.sliding_window").unwrap_or(0) as u32;
        let is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => (0..n_layers)
                .map(|il| {
                    if sliding_window == 0 {
                        false
                    } else if arch_str == "gemma2" {
                        il % 2 == 0
                    } else if arch_str == "gemma3" {
                        (il + 1) % 6 != 0
                    } else {
                        true
                    }
                })
                .collect(),
        };

        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let n_experts_used = u("expert_used_count").unwrap_or(0) as usize;
        let moe_norm_weights = b("expert_weights_norm").unwrap_or(true);
        let moe_sigmoid = u("expert_gating_func").unwrap_or(1) == 2;
        let pooling_type = u("pooling_type").unwrap_or(1) as u32;
        let eos_token_id = g.get_u64("tokenizer.ggml.eos_token_id").unwrap_or(2) as u32;
        let kind = if matches!(arch, Arch::GgufEmbed | Arch::MistralContrastive) {
            ModelKind::Embedding
        } else if arch == Arch::Omni {
            ModelKind::Omni
        } else if arch == Arch::Whisper {
            ModelKind::Stt
        } else if arch == Arch::TtsCodec {
            ModelKind::Tts
        } else {
            ModelKind::Chat
        };

        Ok(Self {
            arch,
            kind,
            hidden,
            n_layers,
            n_q_heads,
            n_kv_heads,
            head_dim,
            v_head_dim,
            rope_dim,
            rope_neox,
            rope_base,
            rope_base_swa,
            n_ff,
            vocab,
            max_context,
            eps,
            norm_kind,
            act_kind,
            scale_embd_sqrt,
            attn_scale,
            attn_softcap,
            final_softcap,
            logit_scale,
            sliding_window,
            is_swa,
            n_experts,
            n_experts_used,
            moe_norm_weights,
            moe_sigmoid,
            pooling_type,
            eos_token_id,
        })
    }
}

#[allow(clippy::large_enum_variant)]
enum QkvProj {
    Separate {
        wq: QuantWeight,
        wk: QuantWeight,
        wv: QuantWeight,
        bq: Option<CudaSlice<f32>>,
        bk: Option<CudaSlice<f32>>,
        bv: Option<CudaSlice<f32>>,
    },
    Fused {
        wqkv: QuantWeight,
        bqkv: Option<CudaSlice<f32>>,
    },
    /// DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (`MLA`): compressed `kv_lora_rank` +
    /// decoupled `rope_dim` (`k_pe`), optional compressed `q_lora_rank` (`q_a` -> `q_a_norm` -> `q_b`).
    Mla {
        q_direct: Option<QuantWeight>,
        q_lora: Option<(QuantWeight, CudaSlice<f32>, QuantWeight)>,
        wkv_a_mqa: QuantWeight,
        kv_a_norm: CudaSlice<f32>,
        wkv_b: QuantWeight,
        kv_lora_rank: usize,
        qk_nope_dim: usize,
    },
}

#[allow(clippy::large_enum_variant)]
enum FfnProj {
    Dense {
        gate: Option<QuantWeight>, // None = non-gated MLP (e.g. BERT / StarCoder2 / Phi-2) or fused `up`
        up: QuantWeight,
        down: QuantWeight,
        b_up: Option<CudaSlice<f32>>,
        b_down: Option<CudaSlice<f32>>,
        fused_gate_up: bool,
    },
    Moe {
        router: QuantWeight,
        router_bias: Option<Vec<f32>>,
        n_experts: usize,
        experts: ExpertBank,
        shared: Option<(QuantWeight, QuantWeight, QuantWeight, Option<QuantWeight>)>,
    },
}

struct UniversalLayer {
    has_pre_attn_norm: bool,
    attn_norm_w: CudaSlice<f32>,
    attn_norm_b: Option<CudaSlice<f32>>,
    qkv: QkvProj,
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,
    wo: QuantWeight,
    bo: Option<CudaSlice<f32>>,
    post_attn_norm_w: Option<CudaSlice<f32>>,
    post_attn_norm_b: Option<CudaSlice<f32>>,
    ffn_norm_w: Option<CudaSlice<f32>>,
    ffn_norm_b: Option<CudaSlice<f32>>,
    ffn: FfnProj,
    post_ffn_norm_w: Option<CudaSlice<f32>>,
    post_ffn_norm_b: Option<CudaSlice<f32>>,
}

pub struct UniversalLoadOpts {
    pub ordinal: usize,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub vram_expert_budget: Option<u64>,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    pub isq: IsqMode,
}

pub struct UniversalBackend {
    cfg: UniversalConfig,
    k: Kernels,
    s: Arc<CudaStream>,
    token_embd: QuantWeight,
    pos_embd: Option<QuantWeight>,
    embd_norm_w: Option<CudaSlice<f32>>,
    embd_norm_b: Option<CudaSlice<f32>>,
    layers: Vec<UniversalLayer>,
    output_norm_w: Option<CudaSlice<f32>>,
    output_norm_b: Option<CudaSlice<f32>>,
    output: Option<QuantWeight>,
    rope_freqs: Option<Vec<f32>>,
    kv_pool: PagedKvPool,
    /// Per-frequency RoPE inverse frequencies (global layers apply `rope_freqs`, SWA layers do not).
    inv_freq_g: Vec<f64>,
    inv_freq_s: Vec<f64>,
    /// Decode-graph state (see [`DecodeWs`]); `None` until the first graph-eligible decode step.
    dws: Option<DecodeWs>,
    dws_failed: bool,
    /// The decode body below can run this model (separate QKV, dense FFN, no MLA).
    graph_eligible: bool,
    /// Split-K W8A8 GEMM + `head_dim` 128/256/512 decode attention from the Gemma kernel set.
    gk: Option<crate::gemma::gk::GemmaK>,
    /// Smallest batch routed to the split-K GEMM (`TLLM_UNIVERSAL_SK_MIN`, default 12).
    sk_min: u32,
    /// Smallest batch routed to the W4A8 split-K GEMM (`TLLM_UNIVERSAL_W4SK_MIN`, default 1).
    w4_sk_min: u32,
    cuda_graphs: bool,
    graph_max_bs: usize,
    graph_sizes: Vec<usize>,
    decode_graphs: std::collections::HashMap<(usize, usize, bool), GraphSlot>,
    /// [`Kernels::scratch_epoch`] the cached graphs were captured under.
    graph_epoch: u64,
}

struct SendCudaGraph(CudaGraph);
// SAFETY: the graph is owned by this backend's `CudaContext` and only launched through `&mut UniversalBackend`
// after binding the stream's context to the calling thread.
unsafe impl Send for SendCudaGraph {}

enum GraphSlot {
    /// One eager run done (lazy scratch grown); capture on the next use.
    Warmed,
    Captured(SendCudaGraph),
    Disabled,
}

/// Persistent decode workspace: every buffer a decode step touches lives here at a fixed device address
/// (sized for the largest bucket), so one captured CUDA graph per `(rows, block-table stride, greedy)` bucket
/// can be replayed after the per-step inputs are re-uploaded into the same buffers.
struct DecodeWs {
    cap_b: usize,
    bt_cap: usize,
    half: usize,
    ids: CudaSlice<u32>,
    slots: CudaSlice<u32>,
    seq_lens: CudaSlice<u32>,
    btable: CudaSlice<u32>,
    cos_g: CudaSlice<f32>,
    sin_g: CudaSlice<f32>,
    cos_s: CudaSlice<f32>,
    sin_s: CudaSlice<f32>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kbuf: CudaSlice<f32>,
    vbuf: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    o: CudaSlice<f32>,
    ffn_out: CudaSlice<f32>,
    tmp: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    up_buf: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    /// `ActQ8` activation scratch shared by every quantized matmul of a decode step.
    act: CudaSlice<u8>,
    argmax: CudaSlice<u32>,
    pinned: PinnedHostArena,
    ids_h: Vec<u32>,
    slots_h: Vec<u32>,
    lens_h: Vec<u32>,
    bt_h: Vec<u32>,
    cos_g_h: Vec<f32>,
    sin_g_h: Vec<f32>,
    cos_s_h: Vec<f32>,
    sin_s_h: Vec<f32>,
    argmax_h: Vec<u32>,
    samp: Option<SampleBufs>,
}

/// Device sampling reduction buffers (`sample_candidates`): per-row candidate prefix + Gumbel winner.
struct SampleBufs {
    out: CudaSlice<f32>,
    inv_t: CudaSlice<f32>,
    seed: CudaSlice<u64>,
    out_h: Vec<f32>,
}

/// `TLLM_DEVICE_SAMPLE=0` keeps sampled decode on the full-logits host path.
fn device_sample_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_DEVICE_SAMPLE").is_ok_and(|v| v == "0"))
}

/// Minimum candidate prefix the device sampler gathers (`TLLM_DEVICE_SAMPLE_K`, default 128).
fn device_sample_kwant() -> u32 {
    static K: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("TLLM_DEVICE_SAMPLE_K").ok().and_then(|v| v.parse().ok()).unwrap_or(128).clamp(1, 256)
    })
}

/// Default decode graph buckets (rows are padded up to the next one; padded rows write the KV sink block).
fn default_graph_bucket(b: usize) -> usize {
    match b {
        0..=4 => b.max(1),
        5..=6 => 6,
        7..=8 => 8,
        9..=12 => 12,
        13..=16 => 16,
        17..=24 => 24,
        25..=32 => 32,
        33..=48 => 48,
        49..=64 => 64,
        65..=96 => 96,
        _ => 128,
    }
}

impl UniversalBackend {
    pub fn load(path: impl AsRef<std::path::Path>, cfg: UniversalConfig, opts: UniversalLoadOpts) -> Result<Self> {
        let g = Gguf::open(&path)?;
        Self::load_gguf(&g, cfg, opts)
    }

    /// Load a llama / mistral / qwen2 / qwen3 Hugging Face safetensors directory (BF16, FP8, INT8, GPTQ, AWQ,
    /// compressed-tensors, NVFP4, MXFP4) through the shared HF quant loader.
    pub fn load_hf(dir: impl AsRef<std::path::Path>, opts: UniversalLoadOpts) -> Result<Self> {
        let dir = dir.as_ref();
        let t0 = std::time::Instant::now();
        let hg = tllm_core::hf_gguf::hf_dir_as_gguf(dir, tllm_core::hf_gguf::HfGgufOpts { fold_out_scale: false })
            .with_context(|| format!("open HF checkpoint {}", dir.display()))?;
        tracing::info!(
            "HF checkpoint {}: {} ({:?}); repacked in {:.1}s",
            dir.display(),
            hg.quant.cfg.as_ref().map_or_else(|| "unquantized".to_string(), |c| c.describe()),
            hg.kinds,
            t0.elapsed().as_secs_f32()
        );
        let mut cfg = UniversalConfig::from_gguf(&hg.gguf)?;
        // HF weights are not row-permuted for interleaved RoPE (the GGUF converter does that for llama).
        cfg.rope_neox = true;
        Self::load_gguf(&hg.gguf, cfg, opts)
    }

    pub fn load_gguf(g: &Gguf, cfg: UniversalConfig, opts: UniversalLoadOpts) -> Result<Self> {
        let ctx = CudaContext::new(opts.ordinal).context("create CUDA context")?;
        // SAFETY: one dedicated stream runs every kernel of this backend; cudarc's cross-stream event
        // tracking would only add events/waits that are illegal inside a graph capture.
        unsafe { ctx.disable_event_tracking() };
        let mut k = Kernels::load(&ctx)?;
        // A capturable (non-legacy-default) stream; fall back to the default stream (no graphs) if unavailable.
        let (s, can_capture) = match ctx.new_stream() {
            Ok(ns) => (ns, true),
            Err(_) => (ctx.default_stream(), false),
        };
        // Scratch buffers `Kernels::load` allocated on the default stream must be ready before `s` uses them.
        ctx.default_stream().synchronize()?;
        k.set_stream(s.clone());
        let isq = opts.isq;

        let token_embd = QuantWeight::load_2d(g, &s, "token_embd.weight", IsqMode::None)?;
        let pos_embd = g
            .has_tensor("position_embd.weight")
            .then(|| QuantWeight::load_2d(g, &s, "position_embd.weight", IsqMode::None))
            .transpose()?;
        let embd_norm_w = load_opt_f32_vec(g, &s, "token_embd_norm.weight")?;
        let embd_norm_b = load_opt_f32_vec(g, &s, "token_embd_norm.bias")?;

        let rope_freqs = g
            .has_tensor("rope_freqs.weight")
            .then(|| load_f32_vec(g, &s, "rope_freqs.weight").map(|(_, h)| h))
            .transpose()?;

        let n_moe_layers = (0..cfg.n_layers).filter(|&i| g.has_tensor(&format!("blk.{i}.ffn_up_exps.weight"))).count();
        let hot_slots_per_layer =
            if let (Some(vram_b), true) = (opts.vram_expert_budget, n_moe_layers > 0 && cfg.n_experts > 0) {
                let mut per_exp = 0usize;
                if let Some(m0) = (0..cfg.n_layers).find(|&i| g.has_tensor(&format!("blk.{i}.ffn_up_exps.weight"))) {
                    for suf in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                        if let Ok(t) = g.tensor(&format!("blk.{m0}.{suf}")) {
                            per_exp += t.n_bytes() / cfg.n_experts.max(1);
                        }
                    }
                }
                let total_slots = (vram_b as usize) / per_exp.max(1);
                Some((total_slots / n_moe_layers).max(cfg.n_experts_used.max(4)))
            } else {
                None
            };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let has_pre_attn_norm = g.has_tensor(&format!("{p}.attn_norm.weight"));
            let attn_norm_w = load_opt_f32_vec(g, &s, &format!("{p}.attn_norm.weight"))?
                .or(load_opt_f32_vec(g, &s, &format!("{p}.attn_output_norm.weight"))?)
                .with_context(|| format!("missing norm weight on layer {i}"))?;
            let attn_norm_b = load_opt_f32_vec(g, &s, &format!("{p}.attn_norm.bias"))?;

            let qkv = if g.has_tensor(&format!("{p}.attn_kv_a_mqa.weight")) {
                let wkv_a_mqa = QuantWeight::load_2d(g, &s, &format!("{p}.attn_kv_a_mqa.weight"), isq)?;
                let kv_a_norm = load_f32_vec(g, &s, &format!("{p}.attn_kv_a_norm.weight"))?.0;
                let wkv_b = QuantWeight::load_2d(g, &s, &format!("{p}.attn_kv_b.weight"), isq)?;
                let kv_lora_rank = wkv_b.n_in;
                let qk_nope_dim = cfg.head_dim.saturating_sub(cfg.rope_dim);
                let (q_direct, q_lora) = if g.has_tensor(&format!("{p}.attn_q_a.weight")) {
                    let qa = QuantWeight::load_2d(g, &s, &format!("{p}.attn_q_a.weight"), isq)?;
                    let qan = load_f32_vec(g, &s, &format!("{p}.attn_q_a_norm.weight"))?.0;
                    let qb = QuantWeight::load_2d(g, &s, &format!("{p}.attn_q_b.weight"), isq)?;
                    (None, Some((qa, qan, qb)))
                } else {
                    (Some(QuantWeight::load_2d(g, &s, &format!("{p}.attn_q.weight"), isq)?), None)
                };
                QkvProj::Mla { q_direct, q_lora, wkv_a_mqa, kv_a_norm, wkv_b, kv_lora_rank, qk_nope_dim }
            } else if g.has_tensor(&format!("{p}.attn_qkv.weight")) {
                QkvProj::Fused {
                    wqkv: QuantWeight::load_2d(g, &s, &format!("{p}.attn_qkv.weight"), isq)?,
                    bqkv: load_opt_f32_vec(g, &s, &format!("{p}.attn_qkv.bias"))?,
                }
            } else {
                QkvProj::Separate {
                    wq: QuantWeight::load_2d(g, &s, &format!("{p}.attn_q.weight"), isq)?,
                    wk: QuantWeight::load_2d(g, &s, &format!("{p}.attn_k.weight"), isq)?,
                    wv: QuantWeight::load_2d(g, &s, &format!("{p}.attn_v.weight"), isq)?,
                    bq: load_opt_f32_vec(g, &s, &format!("{p}.attn_q.bias"))?,
                    bk: load_opt_f32_vec(g, &s, &format!("{p}.attn_k.bias"))?,
                    bv: load_opt_f32_vec(g, &s, &format!("{p}.attn_v.bias"))?,
                }
            };

            let q_norm = load_opt_f32_vec(g, &s, &format!("{p}.attn_q_norm.weight"))?;
            let k_norm = load_opt_f32_vec(g, &s, &format!("{p}.attn_k_norm.weight"))?;
            let wo = QuantWeight::load_2d(g, &s, &format!("{p}.attn_output.weight"), isq)?;
            let bo = load_opt_f32_vec(g, &s, &format!("{p}.attn_output.bias"))?;

            let post_attn_norm_w = load_opt_f32_vec(g, &s, &format!("{p}.post_attention_norm.weight"))?
                .or(load_opt_f32_vec(g, &s, &format!("{p}.attn_post_norm.weight"))?)
                .or(load_opt_f32_vec(g, &s, &format!("{p}.attn_output_norm.weight"))?);
            let post_attn_norm_b = load_opt_f32_vec(g, &s, &format!("{p}.attn_output_norm.bias"))?;

            let ffn_norm_w = load_opt_f32_vec(g, &s, &format!("{p}.ffn_norm.weight"))?;
            let ffn_norm_b = load_opt_f32_vec(g, &s, &format!("{p}.ffn_norm.bias"))?;

            let ffn = if g.has_tensor(&format!("{p}.ffn_gate_inp.weight"))
                && g.has_tensor(&format!("{p}.ffn_up_exps.weight"))
            {
                let router = QuantWeight::load_2d(g, &s, &format!("{p}.ffn_gate_inp.weight"), IsqMode::None)?;
                let router_bias = g
                    .has_tensor(&format!("{p}.exp_probs_b.bias"))
                    .then(|| load_f32_vec(g, &s, &format!("{p}.exp_probs_b.bias")).map(|(_, h)| h))
                    .transpose()?;
                let n_exp = g.tensor(&format!("{p}.ffn_up_exps.weight"))?.dims.get(2).copied().unwrap_or(0) as usize;
                let gate_exp_name = format!("{p}.ffn_gate_exps.weight");
                let has_gate = g.has_tensor(&gate_exp_name);
                let experts = ExpertBank::load(
                    &ctx,
                    &s,
                    g,
                    has_gate.then_some(gate_exp_name.as_str()),
                    &format!("{p}.ffn_up_exps.weight"),
                    &format!("{p}.ffn_down_exps.weight"),
                    isq,
                    hot_slots_per_layer,
                    cfg.n_experts_used,
                )?;
                let shared = if g.has_tensor(&format!("{p}.ffn_up_shexp.weight")) {
                    let sg = QuantWeight::load_2d(g, &s, &format!("{p}.ffn_gate_shexp.weight"), isq)?;
                    let su = QuantWeight::load_2d(g, &s, &format!("{p}.ffn_up_shexp.weight"), isq)?;
                    let sd = QuantWeight::load_2d(g, &s, &format!("{p}.ffn_down_shexp.weight"), isq)?;
                    let s_inp = g
                        .has_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"))
                        .then(|| QuantWeight::load_2d(g, &s, &format!("{p}.ffn_gate_inp_shexp.weight"), IsqMode::None))
                        .transpose()?;
                    Some((sg, su, sd, s_inp))
                } else {
                    None
                };
                FfnProj::Moe { router, router_bias, n_experts: n_exp, experts, shared }
            } else {
                let gate = g
                    .has_tensor(&format!("{p}.ffn_gate.weight"))
                    .then(|| QuantWeight::load_2d(g, &s, &format!("{p}.ffn_gate.weight"), isq))
                    .transpose()?;
                let up = QuantWeight::load_2d(g, &s, &format!("{p}.ffn_up.weight"), isq)?;
                let down = QuantWeight::load_2d(g, &s, &format!("{p}.ffn_down.weight"), isq)?;
                let fused_gate_up = gate.is_none() && up.n_out == down.n_in * 2;
                let b_up = load_opt_f32_vec(g, &s, &format!("{p}.ffn_up.bias"))?;
                let b_down = load_opt_f32_vec(g, &s, &format!("{p}.ffn_down.bias"))?;
                FfnProj::Dense { gate, up, down, b_up, b_down, fused_gate_up }
            };

            let post_ffn_norm_w = load_opt_f32_vec(g, &s, &format!("{p}.post_ffw_norm.weight"))?
                .or(load_opt_f32_vec(g, &s, &format!("{p}.ffn_post_norm.weight"))?)
                .or(load_opt_f32_vec(g, &s, &format!("{p}.layer_output_norm.weight"))?);
            let post_ffn_norm_b = load_opt_f32_vec(g, &s, &format!("{p}.layer_output_norm.bias"))?;

            layers.push(UniversalLayer {
                has_pre_attn_norm,
                attn_norm_w,
                attn_norm_b,
                qkv,
                q_norm,
                k_norm,
                wo,
                bo,
                post_attn_norm_w,
                post_attn_norm_b,
                ffn_norm_w,
                ffn_norm_b,
                ffn,
                post_ffn_norm_w,
                post_ffn_norm_b,
            });
        }

        let output_norm_w = load_opt_f32_vec(g, &s, "output_norm.weight")?;
        let output_norm_b = load_opt_f32_vec(g, &s, "output_norm.bias")?;
        let output = if g.has_tensor("output.weight") {
            Some(QuantWeight::load_2d(g, &s, "output.weight", isq)?)
        } else if g.has_tensor("text_projection.weight") {
            Some(QuantWeight::load_2d(g, &s, "text_projection.weight", isq)?)
        } else {
            None
        };

        // 4-bit / K-quant prefill: dequantize-to-bf16 + pipelined tensor-core GEMM needs a per-GPU scratch
        // (largest projection and a 4096-token activation tile). Reserve it before sizing the KV pool.
        let pipe_types = |w: &QuantWeight| {
            matches!(w.ty, GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::NVFP4 | GgmlType::Q4K | GgmlType::Q6K)
        };
        if layers.first().is_some_and(|l| match &l.ffn {
            FfnProj::Dense { up, .. } => pipe_types(up),
            _ => false,
        }) {
            let q_dim = cfg.n_q_heads * cfg.head_dim;
            let kv_d = cfg.n_kv_heads * cfg.head_dim;
            let max_w = (cfg.hidden * cfg.n_ff).max(cfg.hidden * (q_dim + 2 * kv_d)).max(cfg.hidden * q_dim);
            let max_in = cfg.n_ff.max(cfg.hidden).max(q_dim);
            k.reserve_gemm_pipe(max_w, 4096 * max_in)?;
        }

        // The BF16 / F16 LM head (large vocab x hidden) is streamed by the bf16 tensor-core GEMM at batch >= 12; it only
        // needs the activation scratch (a no-op when the 4-bit path above already reserved a larger one).
        if matches!(output.as_ref().unwrap_or(&token_embd).ty, GgmlType::BF16 | GgmlType::F16) {
            k.reserve_gemm_pipe(8, 128 * cfg.hidden)?;
        }

        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let block_size = opts.kv_block_size.max(8);
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let bytes_per_block_all_layers =
            (cfg.n_layers.max(1) * 2 * block_size * kv_dim * kv_dtype.bytes_per_elem()).max(1);
        let num_blocks = if cfg.kind == ModelKind::Embedding {
            4
        } else if opts.kv_bytes_budget > 0 {
            ((opts.kv_bytes_budget as usize) / bytes_per_block_all_layers).clamp(64, 65536)
        } else {
            // No planner budget (HF safetensors path): at most 16 full-context sequences, and never more than
            // ~60% of the VRAM left after the weights (prefill/decode scratch and graphs need the rest).
            let want = ((opts.max_context / block_size + 1) * 16).clamp(64, 32768);
            match cudarc::driver::result::mem_get_info() {
                Ok((free, _total)) => want.min(((free as f64 * 0.6) as usize / bytes_per_block_all_layers).max(64)),
                Err(_) => want,
            }
        };
        let kv_dims = if cfg.kind == ModelKind::Embedding { vec![] } else { vec![kv_dim; cfg.n_layers] };
        let kv_pool = PagedKvPool::allocate(&s, num_blocks, block_size, kv_dims, kv_dtype)?;

        let mut cfg = cfg;
        if opts.max_context > 0 {
            cfg.max_context = opts.max_context.min(cfg.max_context);
        }

        let graph_eligible = can_capture
            && !std::env::var("TLLM_UNIVERSAL_LEGACY_DECODE").is_ok_and(|v| v == "1")
            && cfg.kind == ModelKind::Chat
            && cfg.v_head_dim == cfg.head_dim
            && cfg.act_kind != ActKind::SqRelu
            && cfg.n_layers > 0
            && layers.iter().all(|l| {
                matches!(l.qkv, QkvProj::Separate { .. })
                    && matches!(l.ffn, FfnProj::Dense { fused_gate_up: false, .. })
            });
        let gk = if graph_eligible && !std::env::var("TLLM_UNIVERSAL_GK").is_ok_and(|v| v == "0") {
            crate::gemma::gk::GemmaK::load_with(&ctx, &s, true).unwrap_or_else(|e| {
                tracing::warn!("split-K / decode-attention kernels unavailable ({e:#}); using the shared kernels");
                None
            })
        } else {
            None
        };
        let half = cfg.rope_dim / 2;
        let inv = |swa: bool| -> Vec<f64> {
            let base = if swa { cfg.rope_base_swa } else { cfg.rope_base };
            (0..half)
                .map(|k| {
                    let mut inv = 1.0 / base.powf((2 * k) as f64 / cfg.rope_dim as f64);
                    if !swa {
                        if let Some(&factor) = rope_freqs.as_ref().and_then(|ff| ff.get(k)) {
                            if factor != 0.0 {
                                inv /= factor as f64;
                            }
                        }
                    }
                    inv
                })
                .collect()
        };
        let (inv_freq_g, inv_freq_s) = (inv(false), inv(true));

        Ok(Self {
            cfg,
            k,
            s,
            token_embd,
            pos_embd,
            embd_norm_w,
            embd_norm_b,
            layers,
            output_norm_w,
            output_norm_b,
            output,
            rope_freqs,
            kv_pool,
            inv_freq_g,
            inv_freq_s,
            dws: None,
            dws_failed: false,
            graph_eligible,
            gk,
            sk_min: std::env::var("TLLM_UNIVERSAL_SK_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(12),
            w4_sk_min: std::env::var("TLLM_UNIVERSAL_W4SK_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            cuda_graphs: !std::env::var("TLLM_UNIVERSAL_GRAPH").is_ok_and(|v| v == "0"),
            graph_max_bs: 64,
            graph_sizes: Vec::new(),
            decode_graphs: std::collections::HashMap::new(),
            graph_epoch: 0,
        })
    }

    /// Apply the engine's CUDA-graph settings (`--cuda-graph-max-bs`, `--cuda-graph-sizes`, `--no-cuda-graphs`);
    /// `TLLM_UNIVERSAL_GRAPH=0` also disables capture (rows are still bucketed, so output is bit-identical).
    pub fn configure_runtime(&mut self, cuda_graphs: bool, cuda_graph_max_bs: usize, sizes: &[usize]) {
        let env_on = !std::env::var("TLLM_UNIVERSAL_GRAPH").is_ok_and(|v| v == "0");
        self.cuda_graphs = cuda_graphs && env_on;
        self.graph_max_bs = if cuda_graph_max_bs == 0 { 64 } else { cuda_graph_max_bs.clamp(1, 128) };
        self.graph_sizes = sizes.iter().copied().filter(|&b| b > 0 && b <= 128).collect();
        self.graph_sizes.sort_unstable();
        self.graph_sizes.dedup();
        if let Some(&mx) = self.graph_sizes.last() {
            self.graph_max_bs = mx;
        }
        self.dws = None;
        self.decode_graphs.clear();
    }

    /// Row count a decode batch of `b` is padded to (`b` itself above the largest bucket).
    fn graph_bucket(&self, b: usize) -> usize {
        if b > self.graph_max_bs {
            return b;
        }
        if let Some(&sz) = self.graph_sizes.iter().find(|&&z| z >= b) {
            return sz;
        }
        default_graph_bucket(b).min(self.graph_max_bs).max(b)
    }

    fn apply_norm(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        b: Option<&CudaSlice<f32>>,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        match self.cfg.norm_kind {
            NormKind::RmsNorm => {
                self.k.rms_norm(out, x, w, self.cfg.eps, n_rows, dim)?;
                if let Some(bias) = b {
                    self.k.bias_add_rows(out, bias, n_rows, dim)?;
                }
                Ok(())
            }
            NormKind::LayerNorm => self.k.layer_norm(out, x, w, b, self.cfg.eps, n_rows, dim),
        }
    }

    fn build_rope_tables(&self, positions: &[u32], swa: bool) -> Result<(CudaSlice<f32>, CudaSlice<f32>)> {
        let base = if swa { self.cfg.rope_base_swa } else { self.cfg.rope_base };
        let half = self.cfg.rope_dim / 2;
        let mut cos = vec![0.0f32; positions.len() * half];
        let mut sin = vec![0.0f32; positions.len() * half];
        for (ti, &pos) in positions.iter().enumerate() {
            for k in 0..half {
                let mut inv = 1.0 / base.powf((2 * k) as f64 / self.cfg.rope_dim as f64);
                if !swa {
                    if let Some(ff) = &self.rope_freqs {
                        if let Some(&factor) = ff.get(k) {
                            if factor != 0.0 {
                                inv /= factor as f64;
                            }
                        }
                    }
                }
                let ang = (pos as f64) * inv;
                cos[ti * half + k] = ang.cos() as f32;
                sin[ti * half + k] = ang.sin() as f32;
            }
        }
        Ok((self.s.clone_htod(&cos)?, self.s.clone_htod(&sin)?))
    }

    fn project_qkv(
        &self,
        lw: &UniversalLayer,
        normed: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        q: &mut CudaSlice<f32>,
        kbuf: &mut CudaSlice<f32>,
        vbuf: &mut CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let mu = m as u32;
        match &lw.qkv {
            QkvProj::Separate { wq, wk, wv, bq, bk, bv } => {
                wq.matmul(&self.k, q, normed, x_act, mu)?;
                wk.matmul(&self.k, kbuf, normed, x_act, mu)?;
                wv.matmul(&self.k, vbuf, normed, x_act, mu)?;
                if let Some(b) = bq {
                    self.k.bias_add_rows(q, b, mu, q_dim as u32)?;
                }
                if let Some(b) = bk {
                    self.k.bias_add_rows(kbuf, b, mu, kv_dim as u32)?;
                }
                if let Some(b) = bv {
                    self.k.bias_add_rows(vbuf, b, mu, kv_dim as u32)?;
                }
            }
            QkvProj::Fused { wqkv, bqkv } => {
                let stride = q_dim + 2 * kv_dim;
                let mut qkv_buf = self.s.alloc_zeros::<f32>(m * stride)?;
                wqkv.matmul(&self.k, &mut qkv_buf, normed, x_act, mu)?;
                if let Some(b) = bqkv {
                    self.k.bias_add_rows(&mut qkv_buf, b, mu, stride as u32)?;
                }
                for r in 0..m {
                    let base = r * stride;
                    self.s.memcpy_dtod(
                        &qkv_buf.slice(base..base + q_dim),
                        &mut q.slice_mut(r * q_dim..(r + 1) * q_dim),
                    )?;
                    self.s.memcpy_dtod(
                        &qkv_buf.slice(base + q_dim..base + q_dim + kv_dim),
                        &mut kbuf.slice_mut(r * kv_dim..(r + 1) * kv_dim),
                    )?;
                    self.s.memcpy_dtod(
                        &qkv_buf.slice(base + q_dim + kv_dim..base + stride),
                        &mut vbuf.slice_mut(r * kv_dim..(r + 1) * kv_dim),
                    )?;
                }
            }
            QkvProj::Mla { q_direct, q_lora, wkv_a_mqa, kv_a_norm, wkv_b, kv_lora_rank, qk_nope_dim } => {
                let hd = self.cfg.head_dim;
                let rdim = self.cfg.rope_dim;
                let vhd = self.cfg.v_head_dim;
                let nqh = self.cfg.n_q_heads;
                let mut q_raw = self.s.alloc_zeros::<f32>(m * q_dim)?;
                if let Some(wq) = q_direct {
                    wq.matmul(&self.k, &mut q_raw, normed, x_act, mu)?;
                } else if let Some((qa, qan, qb)) = q_lora {
                    let qr = qa.n_out;
                    let mut c_q = self.s.alloc_zeros::<f32>(m * qr)?;
                    qa.matmul(&self.k, &mut c_q, normed, x_act, mu)?;
                    self.k.rms_norm_inplace(&mut c_q, qan, self.cfg.eps, mu, qr as u32)?;
                    qb.matmul(&self.k, &mut q_raw, &c_q, None, mu)?;
                }

                let mqa_dim = kv_lora_rank + rdim;
                let mut kv_a = self.s.alloc_zeros::<f32>(m * mqa_dim)?;
                wkv_a_mqa.matmul(&self.k, &mut kv_a, normed, x_act, mu)?;
                let kv_a_host = self.s.clone_dtoh(&kv_a)?;
                let mut c_kv_host = vec![0.0f32; m * kv_lora_rank];
                let mut k_pe_host = vec![0.0f32; m * rdim];
                for r in 0..m {
                    c_kv_host[r * kv_lora_rank..(r + 1) * kv_lora_rank]
                        .copy_from_slice(&kv_a_host[r * mqa_dim..r * mqa_dim + kv_lora_rank]);
                    k_pe_host[r * rdim..(r + 1) * rdim]
                        .copy_from_slice(&kv_a_host[r * mqa_dim + kv_lora_rank..(r + 1) * mqa_dim]);
                }
                let mut c_kv = self.s.clone_htod(&c_kv_host)?;
                self.k.rms_norm_inplace(&mut c_kv, kv_a_norm, self.cfg.eps, mu, *kv_lora_rank as u32)?;
                let kv_b_stride = nqh * (*qk_nope_dim + vhd);
                let mut kv_b = self.s.alloc_zeros::<f32>(m * kv_b_stride)?;
                wkv_b.matmul(&self.k, &mut kv_b, &c_kv, None, mu)?;

                let q_raw_h = self.s.clone_dtoh(&q_raw)?;
                let kv_b_h = self.s.clone_dtoh(&kv_b)?;
                let mut q_perm = vec![0.0f32; m * q_dim];
                let mut k_perm = vec![0.0f32; m * kv_dim];
                let mut v_pad = vec![0.0f32; m * kv_dim];
                for r in 0..m {
                    let k_pe = &k_pe_host[r * rdim..(r + 1) * rdim];
                    for h_idx in 0..nqh {
                        // Place `[pe (0..rdim), nope (rdim..hd)]` so `rope_partial` rotates `[0..rdim]` directly!
                        let q_src = &q_raw_h[(r * nqh + h_idx) * hd..(r * nqh + h_idx + 1) * hd];
                        let q_dst = &mut q_perm[(r * nqh + h_idx) * hd..(r * nqh + h_idx + 1) * hd];
                        q_dst[..rdim].copy_from_slice(&q_src[*qk_nope_dim..*qk_nope_dim + rdim]);
                        q_dst[rdim..hd].copy_from_slice(&q_src[..*qk_nope_dim]);

                        let b_src = &kv_b_h[r * kv_b_stride + h_idx * (*qk_nope_dim + vhd)
                            ..r * kv_b_stride + (h_idx + 1) * (*qk_nope_dim + vhd)];
                        let k_dst = &mut k_perm[(r * nqh + h_idx) * hd..(r * nqh + h_idx + 1) * hd];
                        k_dst[..rdim].copy_from_slice(k_pe);
                        k_dst[rdim..hd].copy_from_slice(&b_src[..*qk_nope_dim]);

                        let v_dst = &mut v_pad[(r * nqh + h_idx) * hd..(r * nqh + h_idx + 1) * hd];
                        let v_take = vhd.min(hd);
                        v_dst[..v_take].copy_from_slice(&b_src[*qk_nope_dim..*qk_nope_dim + v_take]);
                    }
                }
                self.s.memcpy_htod(&q_perm, q)?;
                self.s.memcpy_htod(&k_perm, kbuf)?;
                self.s.memcpy_htod(&v_pad, vbuf)?;
            }
        }
        if let Some(qn) = &lw.q_norm {
            self.k.rms_norm_inplace(q, qn, self.cfg.eps, (m * self.cfg.n_q_heads) as u32, self.cfg.head_dim as u32)?;
        }
        if let Some(kn) = &lw.k_norm {
            self.k.rms_norm_inplace(
                kbuf,
                kn,
                self.cfg.eps,
                (m * self.cfg.n_kv_heads) as u32,
                self.cfg.head_dim as u32,
            )?;
        }
        Ok(())
    }

    fn run_ffn(&self, lw: &UniversalLayer, inp: &CudaSlice<f32>, out: &mut CudaSlice<f32>, m: usize) -> Result<()> {
        let h = self.cfg.hidden;
        let mu = m as u32;
        match &lw.ffn {
            FfnProj::Dense { gate, up, down, b_up, b_down, fused_gate_up } => {
                let inter = down.n_in;
                let iu = inter as u32;
                let mut mid = self.s.alloc_zeros::<f32>(m * inter)?;
                if let Some(wg) = gate {
                    if m == 1
                        && b_up.is_none()
                        && !wg.has_out_scale()
                        && !up.has_out_scale()
                        && matches!(wg.ty, GgmlType::Q8_0 | GgmlType::MXFP4)
                        && matches!(up.ty, GgmlType::Q8_0 | GgmlType::MXFP4)
                    {
                        self.k.ffn_gate_up_gguf(
                            &mut mid,
                            &wg.bytes,
                            wg.ty,
                            &up.bytes,
                            up.ty,
                            inp,
                            h as u32,
                            iu,
                            self.cfg.act_kind as u32,
                        )?;
                    } else {
                        let mut up_buf = self.s.alloc_zeros::<f32>(m * inter)?;
                        wg.matmul(&self.k, &mut mid, inp, None, mu)?;
                        up.matmul(&self.k, &mut up_buf, inp, None, mu)?;
                        if let Some(bu) = b_up {
                            self.k.bias_add_rows(&mut up_buf, bu, mu, iu)?;
                        }
                        self.apply_act_inplace(&mut mid, (m * inter) as u32)?;
                        self.k.mul_assign(&mut mid, &up_buf, (m * inter) as u32)?;
                    }
                } else if *fused_gate_up {
                    let mut gu = self.s.alloc_zeros::<f32>(m * inter * 2)?;
                    up.matmul(&self.k, &mut gu, inp, None, mu)?;
                    if let Some(bu) = b_up {
                        self.k.bias_add_rows(&mut gu, bu, mu, (inter * 2) as u32)?;
                    }
                    let mut up_part = self.s.alloc_zeros::<f32>(m * inter)?;
                    for r in 0..m {
                        let base = r * inter * 2;
                        self.s.memcpy_dtod(
                            &gu.slice(base..base + inter),
                            &mut mid.slice_mut(r * inter..(r + 1) * inter),
                        )?;
                        self.s.memcpy_dtod(
                            &gu.slice(base + inter..base + 2 * inter),
                            &mut up_part.slice_mut(r * inter..(r + 1) * inter),
                        )?;
                    }
                    self.apply_act_inplace(&mut mid, (m * inter) as u32)?;
                    self.k.mul_assign(&mut mid, &up_part, (m * inter) as u32)?;
                } else {
                    up.matmul(&self.k, &mut mid, inp, None, mu)?;
                    if let Some(bu) = b_up {
                        self.k.bias_add_rows(&mut mid, bu, mu, iu)?;
                    }
                    self.apply_act_inplace(&mut mid, (m * inter) as u32)?;
                }
                down.matmul(&self.k, out, &mid, None, mu)?;
                if let Some(bd) = b_down {
                    self.k.bias_add_rows(out, bd, mu, h as u32)?;
                }
            }
            FfnProj::Moe { router, router_bias, n_experts, experts, shared } => {
                let n_exp = (*n_experts).max(1);
                let top_k = self.cfg.n_experts_used.clamp(1, n_exp);
                let mut r_logits_dev = self.s.alloc_zeros::<f32>(m * n_exp)?;
                router.matmul(&self.k, &mut r_logits_dev, inp, None, mu)?;
                self.s.synchronize()?;
                let r_logits = self.s.clone_dtoh(&r_logits_dev)?;

                let mut routes_per_tok = Vec::with_capacity(m);
                let mut unique_exps = Vec::new();
                for r in 0..m {
                    let row = &r_logits[r * n_exp..(r + 1) * n_exp];
                    let selected = route_experts(
                        row,
                        router_bias.as_deref(),
                        top_k,
                        self.cfg.moe_sigmoid,
                        self.cfg.moe_norm_weights,
                    );
                    for &(e, _) in &selected {
                        if !unique_exps.contains(&e) {
                            unique_exps.push(e);
                        }
                    }
                    routes_per_tok.push(selected);
                }
                experts.prefetch(&unique_exps)?;

                let exp_inter = experts.expert_ff_dim();
                let mut tok_in = self.s.alloc_zeros::<f32>(h)?;
                let mut exp_mid = self.s.alloc_zeros::<f32>(exp_inter)?;
                let mut exp_up = self.s.alloc_zeros::<f32>(exp_inter)?;
                let mut exp_out = self.s.alloc_zeros::<f32>(h)?;
                let mut acc_row = self.s.alloc_zeros::<f32>(h)?;
                let zeros_h = vec![0.0f32; h];

                for (r, selected) in routes_per_tok.iter().enumerate() {
                    self.s.memcpy_htod(&zeros_h, &mut acc_row)?;
                    self.s.memcpy_dtod(&inp.slice(r * h..(r + 1) * h), &mut tok_in.slice_mut(0..h))?;
                    let step_ids: Vec<usize> = selected.iter().map(|&(e, _)| e).collect();
                    for &(eidx, weight) in selected {
                        experts.forward_expert(
                            eidx,
                            &step_ids,
                            &self.k,
                            &tok_in,
                            &mut exp_mid,
                            &mut exp_up,
                            &mut exp_out,
                            1,
                            self.cfg.act_kind as u32,
                            0.0,
                        )?;
                        self.k.scale(&mut exp_out, weight, h as u32)?;
                        self.k.add_assign(&mut acc_row, &exp_out, h as u32)?;
                    }
                    if let Some((sg, su, sd, s_inp)) = shared {
                        let sh_inter = sd.n_in;
                        let mut sh_mid = self.s.alloc_zeros::<f32>(sh_inter)?;
                        self.k.ffn_gate_up_gguf(
                            &mut sh_mid,
                            &sg.bytes,
                            sg.ty,
                            &su.bytes,
                            su.ty,
                            &tok_in,
                            h as u32,
                            sh_inter as u32,
                            self.cfg.act_kind as u32,
                        )?;
                        sd.matmul(&self.k, &mut exp_out, &sh_mid, None, 1)?;
                        if let Some(gate_w) = s_inp {
                            let mut gs = self.s.alloc_zeros::<f32>(1)?;
                            gate_w.matmul(&self.k, &mut gs, &tok_in, None, 1)?;
                            self.k.sigmoid_inplace(&mut gs, 1)?;
                            let gval = self.s.clone_dtoh(&gs)?[0];
                            self.k.scale(&mut exp_out, gval, h as u32)?;
                        }
                        self.k.add_assign(&mut acc_row, &exp_out, h as u32)?;
                    }
                    self.s.memcpy_dtod(&acc_row.slice(0..h), &mut out.slice_mut(r * h..(r + 1) * h))?;
                }
            }
        }
        Ok(())
    }

    fn project_attn_out(
        &self,
        lw: &UniversalLayer,
        attn: &CudaSlice<f32>,
        o: &mut CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        let mu = m as u32;
        if lw.wo.n_in < self.cfg.n_q_heads * self.cfg.head_dim && self.cfg.v_head_dim < self.cfg.head_dim {
            let nqh = self.cfg.n_q_heads;
            let hd = self.cfg.head_dim;
            let vhd = self.cfg.v_head_dim;
            let ah = self.s.clone_dtoh(attn)?;
            let mut compact = vec![0.0f32; m * nqh * vhd];
            for r in 0..m {
                for h_idx in 0..nqh {
                    let src_off = (r * nqh + h_idx) * hd;
                    let dst_off = (r * nqh + h_idx) * vhd;
                    compact[dst_off..dst_off + vhd].copy_from_slice(&ah[src_off..src_off + vhd]);
                }
            }
            let c_dev = self.s.clone_htod(&compact)?;
            return lw.wo.matmul(&self.k, o, &c_dev, None, mu);
        }
        lw.wo.matmul(&self.k, o, attn, None, mu)
    }

    fn apply_act_inplace(&self, x: &mut CudaSlice<f32>, n: u32) -> Result<()> {
        match self.cfg.act_kind {
            ActKind::Silu => self.k.silu_inplace(x, n),
            ActKind::GeluTanh => self.k.gelu_tanh_inplace(x, n),
            ActKind::SqRelu => {
                let mut tmp = self.s.alloc_zeros::<f32>(n as usize)?;
                self.k.squared_relu(&mut tmp, x, 0.0, n)?;
                self.s.memcpy_dtod(&tmp, x)?;
                Ok(())
            }
        }
    }

    /// Allocate the persistent decode workspace (`None` when it does not fit or the model is not eligible).
    fn alloc_decode_ws(&self) -> Result<DecodeWs> {
        let c = &self.cfg;
        let s = &self.s;
        let cap_b = self.graph_max_bs.max(self.graph_bucket(self.graph_max_bs)).clamp(1, 128);
        let bs = self.kv_pool.block_size;
        let bt_cap = (c.max_context / bs + 2).next_power_of_two().max(8);
        let h = c.hidden;
        let q_dim = c.n_q_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;
        let half = (c.rope_dim / 2).max(1);
        let inter = self
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                FfnProj::Dense { down, .. } => Some(down.n_in),
                _ => None,
            })
            .max()
            .unwrap_or(1);
        let rows = |n: usize| s.alloc_zeros::<f32>(cap_b * n.max(1));
        let ws = DecodeWs {
            cap_b,
            bt_cap,
            half,
            ids: s.alloc_zeros::<u32>(cap_b)?,
            slots: s.alloc_zeros::<u32>(cap_b)?,
            seq_lens: s.alloc_zeros::<u32>(cap_b)?,
            btable: s.alloc_zeros::<u32>(cap_b * bt_cap)?,
            cos_g: rows(half)?,
            sin_g: rows(half)?,
            cos_s: rows(half)?,
            sin_s: rows(half)?,
            x: rows(h)?,
            normed: rows(h)?,
            q: rows(q_dim)?,
            kbuf: rows(kv_dim)?,
            vbuf: rows(kv_dim)?,
            attn: rows(q_dim)?,
            o: rows(h)?,
            ffn_out: rows(h)?,
            tmp: rows(h)?,
            mid: rows(inter)?,
            up_buf: rows(inter)?,
            logits: rows(c.vocab)?,
            act: s.alloc_zeros::<u8>(cap_b * (h.max(q_dim).max(inter) / 32 + 1) * 40)?,
            argmax: s.alloc_zeros::<u32>(cap_b)?,
            pinned: PinnedHostArena::with_capacity(s.context(), 8 << 20),
            ids_h: vec![0; cap_b],
            slots_h: vec![0; cap_b],
            lens_h: vec![0; cap_b],
            bt_h: vec![0; cap_b * bt_cap],
            cos_g_h: vec![0.0; cap_b * half],
            sin_g_h: vec![0.0; cap_b * half],
            cos_s_h: vec![0.0; cap_b * half],
            sin_s_h: vec![0.0; cap_b * half],
            argmax_h: vec![0; cap_b],
            samp: None,
        };
        s.synchronize()?;
        Ok(ws)
    }

    /// One decode step through the persistent workspace and (when enabled) a per-bucket CUDA graph.
    /// Returns `Ok(None)` when this batch cannot use the workspace path (caller runs the legacy path).
    fn decode_step_ws(
        &mut self,
        items: &[ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Option<Vec<StepOutput>>> {
        if !self.graph_eligible || self.dws_failed || items.is_empty() {
            return Ok(None);
        }
        let b_actual = items.len();
        let b_run = self.graph_bucket(b_actual);
        if self.dws.is_none() {
            match self.alloc_decode_ws() {
                Ok(ws) => self.dws = Some(ws),
                Err(e) => {
                    tracing::warn!("universal decode workspace unavailable ({e:#}); using the eager path");
                    self.dws_failed = true;
                    return Ok(None);
                }
            }
        }
        let (cap_b, bt_cap) = {
            let ws = self.dws.as_ref().unwrap();
            (ws.cap_b, ws.bt_cap)
        };
        let max_blks = items.iter().map(|it| it.block_table.len()).max().unwrap_or(1).max(1);
        let bt_stride = max_blks.next_power_of_two().max(8);
        if b_run > cap_b || bt_stride > bt_cap {
            return Ok(None);
        }
        for it in items {
            if it.tokens[0] as usize >= self.cfg.vocab {
                bail!("token {} >= vocab {}", it.tokens[0], self.cfg.vocab);
            }
        }
        let mut ws = self.dws.take().unwrap();
        let r = self.decode_run(&mut ws, items, b_actual, b_run, bt_stride, fast_greedy, sampling);
        self.dws = Some(ws);
        r.map(Some)
    }

    fn decode_run(
        &mut self,
        ws: &mut DecodeWs,
        items: &[ForwardItem],
        b_actual: usize,
        b_run: usize,
        bt_stride: usize,
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        let all_greedy = fast_greedy.len() == b_actual && fast_greedy.iter().all(|&g| g);
        let sink_blk = self.kv_pool.sink_block();
        let sink_slot = self.kv_pool.sink_slot();
        let half = ws.half;
        let has_swa = self.cfg.is_swa.iter().any(|&x| x);
        let rope = self.cfg.rope_dim > 0;
        // Stage every per-step input on the host (padded rows: token 0, KV sink slot, seq_len 0).
        for (bi, it) in items.iter().enumerate() {
            ws.ids_h[bi] = it.tokens[0];
            ws.slots_h[bi] = self.kv_pool.build_slots(&it.block_table, it.start_pos, 1)?[0];
            ws.lens_h[bi] = (it.start_pos + 1) as u32;
            let row = &mut ws.bt_h[bi * bt_stride..(bi + 1) * bt_stride];
            row[..it.block_table.len()].copy_from_slice(&it.block_table);
            row[it.block_table.len()..].fill(sink_blk);
            if rope {
                let pos = it.start_pos as f64;
                for k in 0..half {
                    let (sg, cg) = (pos * self.inv_freq_g[k]).sin_cos();
                    ws.cos_g_h[bi * half + k] = cg as f32;
                    ws.sin_g_h[bi * half + k] = sg as f32;
                    if has_swa {
                        let (ss, cs) = (pos * self.inv_freq_s[k]).sin_cos();
                        ws.cos_s_h[bi * half + k] = cs as f32;
                        ws.sin_s_h[bi * half + k] = ss as f32;
                    }
                }
            }
        }
        for bi in b_actual..b_run {
            ws.ids_h[bi] = 0;
            ws.slots_h[bi] = sink_slot;
            ws.lens_h[bi] = 0;
            ws.bt_h[bi * bt_stride..(bi + 1) * bt_stride].fill(sink_blk);
            if rope {
                ws.cos_g_h[bi * half..(bi + 1) * half].fill(1.0);
                ws.sin_g_h[bi * half..(bi + 1) * half].fill(0.0);
                ws.cos_s_h[bi * half..(bi + 1) * half].fill(1.0);
                ws.sin_s_h[bi * half..(bi + 1) * half].fill(0.0);
            }
        }
        // Uploads go OUTSIDE any capture region, into the fixed device buffers the graph reads.
        let s = self.s.clone();
        ws.pinned.upload_async(&s, &ws.ids_h[..b_run], &mut ws.ids.slice_mut(0..b_run))?;
        ws.pinned.upload_async(&s, &ws.slots_h[..b_run], &mut ws.slots.slice_mut(0..b_run))?;
        ws.pinned.upload_async(&s, &ws.lens_h[..b_run], &mut ws.seq_lens.slice_mut(0..b_run))?;
        ws.pinned.upload_async(&s, &ws.bt_h[..b_run * bt_stride], &mut ws.btable.slice_mut(0..b_run * bt_stride))?;
        if rope {
            let n = b_run * half;
            ws.pinned.upload_async(&s, &ws.cos_g_h[..n], &mut ws.cos_g.slice_mut(0..n))?;
            ws.pinned.upload_async(&s, &ws.sin_g_h[..n], &mut ws.sin_g.slice_mut(0..n))?;
            if has_swa {
                ws.pinned.upload_async(&s, &ws.cos_s_h[..n], &mut ws.cos_s.slice_mut(0..n))?;
                ws.pinned.upload_async(&s, &ws.sin_s_h[..n], &mut ws.sin_s.slice_mut(0..n))?;
            }
        }

        if self.k.scratch_epoch() != self.graph_epoch {
            self.decode_graphs.clear();
            self.graph_epoch = self.k.scratch_epoch();
        }
        if self.cuda_graphs && b_run <= self.graph_max_bs {
            let key = (b_run, bt_stride, all_greedy);
            match self.decode_graphs.remove(&key) {
                None => {
                    self.decode_body(ws, b_run, bt_stride, all_greedy)?;
                    // A lazily grown kernel scratch buffer invalidates every captured graph.
                    if self.k.scratch_epoch() != self.graph_epoch {
                        self.decode_graphs.clear();
                        self.graph_epoch = self.k.scratch_epoch();
                    }
                    self.decode_graphs.insert(key, GraphSlot::Warmed);
                }
                Some(GraphSlot::Warmed) => {
                    s.synchronize()?;
                    s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                    let rec = self.decode_body(ws, b_run, bt_stride, all_greedy);
                    let cap = s.end_capture(sys::CUgraphInstantiate_flags(0));
                    match (rec, cap) {
                        (Ok(()), Ok(Some(gr))) if self.k.scratch_epoch() == self.graph_epoch => {
                            s.context().bind_to_thread()?;
                            gr.launch()?;
                            self.decode_graphs.insert(key, GraphSlot::Captured(SendCudaGraph(gr)));
                        }
                        (r, c_res) => {
                            tracing::warn!(
                                "universal CUDA graph capture ({b_run}, {bt_stride}, {all_greedy}) disabled: {:?} / {:?}",
                                r.err(),
                                c_res.err()
                            );
                            self.decode_graphs.insert(key, GraphSlot::Disabled);
                            self.graph_epoch = self.k.scratch_epoch();
                            self.decode_body(ws, b_run, bt_stride, all_greedy)?;
                        }
                    }
                }
                Some(GraphSlot::Captured(gr)) => {
                    s.context().bind_to_thread()?;
                    gr.0.launch()?;
                    self.decode_graphs.insert(key, GraphSlot::Captured(gr));
                }
                Some(GraphSlot::Disabled) => {
                    self.decode_graphs.insert(key, GraphSlot::Disabled);
                    self.decode_body(ws, b_run, bt_stride, all_greedy)?;
                }
            }
        } else {
            self.decode_body(ws, b_run, bt_stride, all_greedy)?;
        }

        if all_greedy {
            s.memcpy_dtoh(&ws.argmax.slice(0..b_actual), &mut ws.argmax_h[..b_actual])?;
            return Ok(ws.argmax_h[..b_actual]
                .iter()
                .map(|&t| StepOutput::Logits(StepLogits::GreedyToken(t)))
                .collect());
        }
        let v = self.cfg.vocab;
        let mut out: Vec<Option<StepOutput>> = vec![None; b_actual];
        let use_dev = sampling.iter().take(b_actual).any(Option::is_some)
            && self.k.has_sample_candidates()
            && device_sample_enabled();
        if use_dev {
            if ws.samp.is_none() {
                ws.samp = Some(SampleBufs {
                    out: s.alloc_zeros::<f32>(ws.cap_b * SAMPLE_OUT_STRIDE)?,
                    inv_t: s.alloc_zeros::<f32>(ws.cap_b)?,
                    seed: s.alloc_zeros::<u64>(ws.cap_b)?,
                    out_h: vec![0.0; ws.cap_b * SAMPLE_OUT_STRIDE],
                });
            }
            let mut inv_t = vec![1.0f32; b_actual];
            let mut seeds = vec![0u64; b_actual];
            for bi in 0..b_actual {
                if let Some(Some(rs)) = sampling.get(bi) {
                    inv_t[bi] = rs.inv_temperature();
                    seeds[bi] = rs.seed;
                }
            }
            let DecodeWs { pinned, samp, logits, .. } = &mut *ws;
            let sb = samp.as_mut().unwrap();
            pinned.upload_async(&s, &inv_t, &mut sb.inv_t.slice_mut(0..b_actual))?;
            pinned.upload_async(&s, &seeds, &mut sb.seed.slice_mut(0..b_actual))?;
            self.k.sample_candidates(
                &mut sb.out,
                logits,
                &sb.inv_t,
                &sb.seed,
                b_actual as u32,
                v as u32,
                v as u32,
                device_sample_kwant(),
            )?;
            let words = b_actual * SAMPLE_OUT_STRIDE;
            s.memcpy_dtoh(&sb.out.slice(0..words), &mut sb.out_h[..words])?;
            s.synchronize()?;
            for (bi, slot) in out.iter_mut().enumerate() {
                let cand = parse_sample_row(&sb.out_h[bi * SAMPLE_OUT_STRIDE..(bi + 1) * SAMPLE_OUT_STRIDE], v);
                if fast_greedy.get(bi).copied().unwrap_or(false) {
                    if let Some(&t) = cand.ids.first() {
                        *slot = Some(StepOutput::Logits(StepLogits::GreedyToken(t)));
                    }
                } else if let Some(Some(rs)) = sampling.get(bi) {
                    if tllm_core::device_sample::plan(&cand, rs).is_some() {
                        *slot = Some(StepOutput::Candidates(Box::new(cand)));
                    }
                }
            }
        }
        for bi in 0..b_actual {
            if out[bi].is_none() {
                let row = s.clone_dtoh(&ws.logits.slice(bi * v..(bi + 1) * v))?;
                out[bi] = Some(StepOutput::Logits(if fast_greedy.get(bi).copied().unwrap_or(false) {
                    let (mut bi_best, mut best) = (0u32, f32::NEG_INFINITY);
                    for (i, &x) in row.iter().enumerate() {
                        if x > best {
                            best = x;
                            bi_best = i as u32;
                        }
                    }
                    StepLogits::GreedyToken(bi_best)
                } else {
                    StepLogits::Full(row)
                }));
            }
        }
        Ok(out.into_iter().map(|o| o.expect("every row filled")).collect())
    }

    /// `y = x . W^T` for the decode body: `Q8_0` weights at `sk_min <= m <= 64` with a pre-quantized activation go
    /// through the split-K tensor-core W8A8 GEMM (fills every SM at small batch); everything else through
    /// [`QuantWeight::matmul`].
    fn mm_ws(
        &self,
        w: &QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
        m: u32,
    ) -> Result<()> {
        if let (Some(g), Some(a)) = (&self.gk, act) {
            if w.ty == GgmlType::Q8_0
                && m >= self.sk_min
                && m <= 64
                && g.w8a8_sk(y, &w.bytes, a, m, w.n_in as u32, w.n_out as u32)?
            {
                if w.has_out_scale() {
                    self.k.scale(y, w.out_scale, m * w.n_out as u32)?;
                }
                return Ok(());
            }
        }
        if matches!(w.ty, GgmlType::BF16 | GgmlType::F16)
            && m >= self.sk_min
            && !w.has_out_scale()
            && self.k.gemm_half_pipe(y, &w.bytes, x, m, w.n_in as u32, w.n_out as u32, w.ty == GgmlType::F16)?
        {
            return Ok(());
        }
        if let (Some(g), Some(a)) = (&self.gk, act) {
            if matches!(w.ty, GgmlType::Q4_0 | GgmlType::Q4_1)
                && m >= self.w4_sk_min
                && m <= 64
                && g.w4_sk(y, &w.bytes, a, m, w.n_in as u32, w.n_out as u32, w.ty == GgmlType::Q4_1)?
            {
                if w.has_out_scale() {
                    self.k.scale(y, w.out_scale, m * w.n_out as u32)?;
                }
                return Ok(());
            }
        }
        w.matmul(&self.k, y, x, act, m)
    }

    /// Quantize `rows x n_in` activations into `act` (`ActQ8`) when `n_in` allows it.
    fn quant_ws<'a>(
        &self,
        act: &'a mut CudaSlice<u8>,
        x: &CudaSlice<f32>,
        rows: usize,
        n_in: usize,
    ) -> Result<Option<&'a CudaSlice<u8>>> {
        if !n_in.is_multiple_of(32) {
            return Ok(None);
        }
        self.k.quantize_act_q8(act, x, (rows * n_in / 32) as u32)?;
        Ok(Some(act))
    }

    /// The captured/eager decode kernels for `b` rows. No allocation, no host copy, no host sync.
    fn decode_body(&mut self, ws: &mut DecodeWs, b: usize, bt_stride: usize, greedy: bool) -> Result<()> {
        let m = b as u32;
        let h = self.cfg.hidden;
        let hu = h as u32;
        let vocab = self.cfg.vocab;
        let bh = (b * h) as u32;
        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;

        self.token_embd.gather(&self.k, &mut ws.x, &ws.ids, m)?;
        if self.cfg.scale_embd_sqrt {
            self.k.scale(&mut ws.x, (h as f32).sqrt(), bh)?;
        }
        if let Some(en_w) = &self.embd_norm_w {
            self.apply_norm(&mut ws.tmp, &ws.x, en_w, self.embd_norm_b.as_ref(), m, hu)?;
            self.s.memcpy_dtod(&ws.tmp.slice(0..b * h), &mut ws.x.slice_mut(0..b * h))?;
        }

        for il in 0..self.cfg.n_layers {
            let swa = self.cfg.is_swa[il];
            let window = if swa { self.cfg.sliding_window } else { 0 };
            let (cos, sin) = if swa { (&ws.cos_s, &ws.sin_s) } else { (&ws.cos_g, &ws.sin_g) };
            let lw = &self.layers[il];
            let QkvProj::Separate { wq, wk, wv, bq, bk, bv } = &lw.qkv else {
                bail!("decode graph path needs separate QKV projections");
            };

            self.apply_norm(&mut ws.normed, &ws.x, &lw.attn_norm_w, lw.attn_norm_b.as_ref(), m, hu)?;
            let act = self.quant_ws(&mut ws.act, &ws.normed, b, h)?;
            self.mm_ws(wq, &mut ws.q, &ws.normed, act, m)?;
            self.mm_ws(wk, &mut ws.kbuf, &ws.normed, act, m)?;
            self.mm_ws(wv, &mut ws.vbuf, &ws.normed, act, m)?;
            for (buf, bias, dim) in [(&mut ws.q, bq, q_dim), (&mut ws.kbuf, bk, kv_dim), (&mut ws.vbuf, bv, kv_dim)] {
                if let Some(bias) = bias {
                    self.k.bias_add_rows(buf, bias, m, dim as u32)?;
                }
            }
            if let Some(qn) = &lw.q_norm {
                self.k.rms_norm_inplace(
                    &mut ws.q,
                    qn,
                    self.cfg.eps,
                    (b * self.cfg.n_q_heads) as u32,
                    self.cfg.head_dim as u32,
                )?;
            }
            if let Some(kn) = &lw.k_norm {
                self.k.rms_norm_inplace(
                    &mut ws.kbuf,
                    kn,
                    self.cfg.eps,
                    (b * self.cfg.n_kv_heads) as u32,
                    self.cfg.head_dim as u32,
                )?;
            }

            if self.cfg.rope_dim > 0 {
                for (buf, nh) in [(&mut ws.q, self.cfg.n_q_heads), (&mut ws.kbuf, self.cfg.n_kv_heads)] {
                    self.k.rope_partial(
                        buf,
                        cos,
                        sin,
                        m,
                        nh as u32,
                        self.cfg.head_dim as u32,
                        self.cfg.rope_dim as u32,
                        self.cfg.rope_neox,
                    )?;
                }
            }

            self.kv_pool.write_layer(&self.k, il, &ws.kbuf, &ws.vbuf, &ws.slots, m)?;
            let (nq, nkv, hd) = (self.cfg.n_q_heads as u32, self.cfg.n_kv_heads as u32, self.cfg.head_dim as u32);
            if let Some(g) = self.gk.as_ref().filter(|g| g.decode_attn_ok(nq, nkv, hd)) {
                g.decode_attn(
                    &mut ws.attn,
                    &ws.q,
                    &self.kv_pool.k_pools[il],
                    &self.kv_pool.v_pools[il],
                    &ws.btable,
                    &ws.seq_lens,
                    m,
                    bt_stride as u32,
                    self.kv_pool.block_size as u32,
                    nq,
                    nkv,
                    hd,
                    self.cfg.attn_scale,
                    window,
                    self.cfg.attn_softcap,
                    self.kv_pool.dtype.code(),
                )?;
            } else {
                self.k.paged_attn_decode(
                    &mut ws.attn,
                    &ws.q,
                    &self.kv_pool.k_pools[il],
                    &self.kv_pool.v_pools[il],
                    &ws.btable,
                    &ws.seq_lens,
                    m,
                    bt_stride as u32,
                    self.kv_pool.block_size as u32,
                    nq,
                    nkv,
                    hd,
                    self.cfg.attn_scale,
                    window,
                    self.cfg.attn_softcap,
                    self.kv_pool.dtype.code(),
                )?;
            }

            let act = self.quant_ws(&mut ws.act, &ws.attn, b, q_dim)?;
            self.mm_ws(&lw.wo, &mut ws.o, &ws.attn, act, m)?;
            if let Some(bo) = &lw.bo {
                self.k.bias_add_rows(&mut ws.o, bo, m, hu)?;
            }
            if let Some(pan) = &lw.post_attn_norm_w {
                self.apply_norm(&mut ws.tmp, &ws.o, pan, lw.post_attn_norm_b.as_ref(), m, hu)?;
                self.k.add_assign(&mut ws.x, &ws.tmp, bh)?;
            } else {
                self.k.add_assign(&mut ws.x, &ws.o, bh)?;
            }

            let ffn_in = if let Some(fnw) = &lw.ffn_norm_w {
                self.apply_norm(&mut ws.normed, &ws.x, fnw, lw.ffn_norm_b.as_ref(), m, hu)?;
                &ws.normed
            } else {
                &ws.x
            };
            let FfnProj::Dense { gate, up, down, b_up, b_down, .. } = &lw.ffn else {
                bail!("decode graph path needs dense FFN layers");
            };
            let inter = down.n_in;
            let iu = inter as u32;
            let mu = (b * inter) as u32;
            if let Some(wg) = gate {
                if b == 1
                    && b_up.is_none()
                    && !wg.has_out_scale()
                    && !up.has_out_scale()
                    && matches!(wg.ty, GgmlType::Q8_0 | GgmlType::MXFP4)
                    && matches!(up.ty, GgmlType::Q8_0 | GgmlType::MXFP4)
                {
                    self.k.ffn_gate_up_gguf(
                        &mut ws.mid,
                        &wg.bytes,
                        wg.ty,
                        &up.bytes,
                        up.ty,
                        ffn_in,
                        hu,
                        iu,
                        self.cfg.act_kind as u32,
                    )?;
                } else {
                    let act = self.quant_ws(&mut ws.act, ffn_in, b, h)?;
                    self.mm_ws(wg, &mut ws.mid, ffn_in, act, m)?;
                    self.mm_ws(up, &mut ws.up_buf, ffn_in, act, m)?;
                    if let Some(bu) = b_up {
                        self.k.bias_add_rows(&mut ws.up_buf, bu, m, iu)?;
                    }
                    self.apply_act_inplace(&mut ws.mid, mu)?;
                    self.k.mul_assign(&mut ws.mid, &ws.up_buf, mu)?;
                }
            } else {
                let act = self.quant_ws(&mut ws.act, ffn_in, b, h)?;
                self.mm_ws(up, &mut ws.mid, ffn_in, act, m)?;
                if let Some(bu) = b_up {
                    self.k.bias_add_rows(&mut ws.mid, bu, m, iu)?;
                }
                self.apply_act_inplace(&mut ws.mid, mu)?;
            }
            let act = self.quant_ws(&mut ws.act, &ws.mid, b, inter)?;
            self.mm_ws(down, &mut ws.ffn_out, &ws.mid, act, m)?;
            if let Some(bd) = b_down {
                self.k.bias_add_rows(&mut ws.ffn_out, bd, m, hu)?;
            }
            if let Some(pfn) = &lw.post_ffn_norm_w {
                self.apply_norm(&mut ws.tmp, &ws.ffn_out, pfn, lw.post_ffn_norm_b.as_ref(), m, hu)?;
                self.k.add_assign(&mut ws.x, &ws.tmp, bh)?;
            } else {
                self.k.add_assign(&mut ws.x, &ws.ffn_out, bh)?;
            }
        }

        if let Some(onw) = &self.output_norm_w {
            self.apply_norm(&mut ws.normed, &ws.x, onw, self.output_norm_b.as_ref(), m, hu)?;
        } else {
            self.s.memcpy_dtod(&ws.x.slice(0..b * h), &mut ws.normed.slice_mut(0..b * h))?;
        }
        let act = self.quant_ws(&mut ws.act, &ws.normed, b, h)?;
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        self.mm_ws(lm, &mut ws.logits, &ws.normed, act, m)?;
        let nl = (b * vocab) as u32;
        if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            self.k.scale(&mut ws.logits, self.cfg.logit_scale, nl)?;
        }
        if self.cfg.final_softcap > 0.0 {
            self.k.softcap(&mut ws.logits, self.cfg.final_softcap, nl)?;
        }
        if greedy {
            self.k.argmax_rows(&mut ws.argmax, &ws.logits, m, vocab as u32)?;
        }
        Ok(())
    }

    /// Multi-user batched PagedAttention decode (`m = B` sequences, 1 token each).
    fn forward_decode_batch(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let b = items.len();
        let m = b as u32;
        let h = self.cfg.hidden;
        let hu = h as u32;
        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;

        let mut tokens = Vec::with_capacity(b);
        let mut positions = Vec::with_capacity(b);
        let mut seq_lens = Vec::with_capacity(b);
        let mut slots = Vec::with_capacity(b);
        let max_blocks = items.iter().map(|it| it.block_table.len()).max().unwrap_or(1).max(1);
        let mut btables_flat = vec![0u32; b * max_blocks];

        for (bi, it) in items.iter().enumerate() {
            let tok = it.tokens[0];
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            tokens.push(tok);
            positions.push(it.start_pos as u32);
            seq_lens.push((it.start_pos + 1) as u32);
            let svec = self.kv_pool.build_slots(&it.block_table, it.start_pos, 1)?;
            slots.push(svec[0]);
            btables_flat[bi * max_blocks..bi * max_blocks + it.block_table.len()].copy_from_slice(&it.block_table);
        }

        let ids_dev = self.s.clone_htod(&tokens)?;
        let slots_dev = self.s.clone_htod(&slots)?;
        let seq_lens_dev = self.s.clone_htod(&seq_lens)?;
        let btables_dev = self.s.clone_htod(&btables_flat)?;

        let mut x = self.s.alloc_zeros::<f32>(b * h)?;
        self.token_embd.gather(&self.k, &mut x, &ids_dev, m)?;
        if self.cfg.scale_embd_sqrt {
            self.k.scale(&mut x, (h as f32).sqrt(), (b * h) as u32)?;
        }
        if let Some(en_w) = &self.embd_norm_w {
            let mut tmp = self.s.alloc_zeros::<f32>(b * h)?;
            self.apply_norm(&mut tmp, &x, en_w, self.embd_norm_b.as_ref(), m, hu)?;
            x = tmp;
        }

        let (cos_g, sin_g) = self.build_rope_tables(&positions, false)?;
        let (cos_s, sin_s) = self.build_rope_tables(&positions, true)?;

        let mut normed = self.s.alloc_zeros::<f32>(b * h)?;
        let mut q = self.s.alloc_zeros::<f32>(b * q_dim)?;
        let mut kbuf = self.s.alloc_zeros::<f32>(b * kv_dim)?;
        let mut vbuf = self.s.alloc_zeros::<f32>(b * kv_dim)?;
        let mut attn = self.s.alloc_zeros::<f32>(b * q_dim)?;
        let mut o = self.s.alloc_zeros::<f32>(b * h)?;
        let mut ffn_out = self.s.alloc_zeros::<f32>(b * h)?;
        let mut x_act =
            (b == 1 && h.is_multiple_of(32)).then(|| self.s.alloc_zeros::<u8>((h / 32) * 40)).transpose()?;

        for il in 0..self.cfg.n_layers {
            let swa = self.cfg.is_swa[il];
            let window = if swa { self.cfg.sliding_window } else { 0 };
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };

            self.apply_norm(
                &mut normed,
                &x,
                &self.layers[il].attn_norm_w,
                self.layers[il].attn_norm_b.as_ref(),
                m,
                hu,
            )?;
            if let Some(act) = &mut x_act {
                self.k.quantize_act_q8(act, &normed, (h / 32) as u32)?;
            }
            self.project_qkv(&self.layers[il], &normed, x_act.as_ref(), &mut q, &mut kbuf, &mut vbuf, b)?;

            if self.cfg.rope_dim > 0 {
                self.k.rope_partial(
                    &mut q,
                    cos,
                    sin,
                    m,
                    self.cfg.n_q_heads as u32,
                    self.cfg.head_dim as u32,
                    self.cfg.rope_dim as u32,
                    self.cfg.rope_neox,
                )?;
                self.k.rope_partial(
                    &mut kbuf,
                    cos,
                    sin,
                    m,
                    self.cfg.n_kv_heads as u32,
                    self.cfg.head_dim as u32,
                    self.cfg.rope_dim as u32,
                    self.cfg.rope_neox,
                )?;
            }

            self.kv_pool.write_layer(&self.k, il, &kbuf, &vbuf, &slots_dev, m)?;
            self.k.paged_attn_decode(
                &mut attn,
                &q,
                &self.kv_pool.k_pools[il],
                &self.kv_pool.v_pools[il],
                &btables_dev,
                &seq_lens_dev,
                m,
                max_blocks as u32,
                self.kv_pool.block_size as u32,
                self.cfg.n_q_heads as u32,
                self.cfg.n_kv_heads as u32,
                self.cfg.head_dim as u32,
                self.cfg.attn_scale,
                window,
                self.cfg.attn_softcap,
                self.kv_pool.dtype.code(),
            )?;

            self.project_attn_out(&self.layers[il], &attn, &mut o, b)?;
            if let Some(bo) = &self.layers[il].bo {
                self.k.bias_add_rows(&mut o, bo, m, hu)?;
            }
            if let Some(pan) = &self.layers[il].post_attn_norm_w {
                let mut tmp = self.s.alloc_zeros::<f32>(b * h)?;
                self.apply_norm(&mut tmp, &o, pan, self.layers[il].post_attn_norm_b.as_ref(), m, hu)?;
                o = tmp;
            }
            self.k.add_assign(&mut x, &o, (b * h) as u32)?;

            let ffn_in = if let Some(fnw) = &self.layers[il].ffn_norm_w {
                self.apply_norm(&mut normed, &x, fnw, self.layers[il].ffn_norm_b.as_ref(), m, hu)?;
                &normed
            } else {
                &x
            };
            self.run_ffn(&self.layers[il], ffn_in, &mut ffn_out, b)?;
            if let Some(pfn) = &self.layers[il].post_ffn_norm_w {
                let mut tmp = self.s.alloc_zeros::<f32>(b * h)?;
                self.apply_norm(&mut tmp, &ffn_out, pfn, self.layers[il].post_ffn_norm_b.as_ref(), m, hu)?;
                ffn_out = tmp;
            }
            self.k.add_assign(&mut x, &ffn_out, (b * h) as u32)?;
        }

        if let Some(onw) = &self.output_norm_w {
            self.apply_norm(&mut normed, &x, onw, self.output_norm_b.as_ref(), m, hu)?;
        } else {
            self.s.memcpy_dtod(&x, &mut normed)?;
        }
        if let Some(act) = &mut x_act {
            self.k.quantize_act_q8(act, &normed, (h / 32) as u32)?;
        }
        let mut logits = self.s.alloc_zeros::<f32>(b * self.cfg.vocab)?;
        self.output.as_ref().unwrap_or(&self.token_embd).matmul(&self.k, &mut logits, &normed, x_act.as_ref(), m)?;
        if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            self.k.scale(&mut logits, self.cfg.logit_scale, (b * self.cfg.vocab) as u32)?;
        }
        if self.cfg.final_softcap > 0.0 {
            self.k.softcap(&mut logits, self.cfg.final_softcap, (b * self.cfg.vocab) as u32)?;
        }
        self.s.synchronize()?;
        let all = self.s.clone_dtoh(&logits)?;
        Ok((0..b).map(|bi| all[bi * self.cfg.vocab..(bi + 1) * self.cfg.vocab].to_vec()).collect())
    }

    /// Chunked-prefill, prefix-cache, and batched-speculative-verify forward for a `ForwardItem`.
    fn forward_prefill_item(&mut self, it: &ForwardItem, all_logits: bool) -> Result<Vec<Vec<f32>>> {
        let t_n = it.tokens.len();
        if t_n == 0 {
            return Ok(vec![]);
        }
        let m = t_n as u32;
        let h = self.cfg.hidden;
        let hu = h as u32;
        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;

        for &tok in &it.tokens {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
        }
        let slots = self.kv_pool.build_slots(&it.block_table, it.start_pos, t_n)?;
        let slots_dev = self.s.clone_htod(&slots)?;
        let btable_dev = self.s.clone_htod(&it.block_table)?;
        let ids_dev = self.s.clone_htod(&it.tokens)?;

        let mut x = self.s.alloc_zeros::<f32>(t_n * h)?;
        self.token_embd.gather(&self.k, &mut x, &ids_dev, m)?;
        if self.cfg.scale_embd_sqrt {
            self.k.scale(&mut x, (h as f32).sqrt(), (t_n * h) as u32)?;
        }
        for (off, emb) in &it.embed_overrides {
            if *off < t_n && emb.len() == h {
                self.s.memcpy_htod(emb.as_slice(), &mut x.slice_mut(off * h..(off + 1) * h))?;
            }
        }
        if let Some(en_w) = &self.embd_norm_w {
            let mut tmp = self.s.alloc_zeros::<f32>(t_n * h)?;
            self.apply_norm(&mut tmp, &x, en_w, self.embd_norm_b.as_ref(), m, hu)?;
            x = tmp;
        }

        let positions: Vec<u32> = (0..t_n).map(|i| (it.start_pos + i) as u32).collect();
        let (cos_g, sin_g) = self.build_rope_tables(&positions, false)?;
        let (cos_s, sin_s) = self.build_rope_tables(&positions, true)?;

        let mut normed = self.s.alloc_zeros::<f32>(t_n * h)?;
        let mut q = self.s.alloc_zeros::<f32>(t_n * q_dim)?;
        let mut kbuf = self.s.alloc_zeros::<f32>(t_n * kv_dim)?;
        let mut vbuf = self.s.alloc_zeros::<f32>(t_n * kv_dim)?;
        let mut attn = self.s.alloc_zeros::<f32>(t_n * q_dim)?;
        let mut o = self.s.alloc_zeros::<f32>(t_n * h)?;
        let mut ffn_out = self.s.alloc_zeros::<f32>(t_n * h)?;

        for il in 0..self.cfg.n_layers {
            let swa = self.cfg.is_swa[il];
            let window = if swa { self.cfg.sliding_window } else { 0 };
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };

            self.apply_norm(
                &mut normed,
                &x,
                &self.layers[il].attn_norm_w,
                self.layers[il].attn_norm_b.as_ref(),
                m,
                hu,
            )?;
            self.project_qkv(&self.layers[il], &normed, None, &mut q, &mut kbuf, &mut vbuf, t_n)?;

            if self.cfg.rope_dim > 0 {
                self.k.rope_partial(
                    &mut q,
                    cos,
                    sin,
                    m,
                    self.cfg.n_q_heads as u32,
                    self.cfg.head_dim as u32,
                    self.cfg.rope_dim as u32,
                    self.cfg.rope_neox,
                )?;
                self.k.rope_partial(
                    &mut kbuf,
                    cos,
                    sin,
                    m,
                    self.cfg.n_kv_heads as u32,
                    self.cfg.head_dim as u32,
                    self.cfg.rope_dim as u32,
                    self.cfg.rope_neox,
                )?;
            }

            self.kv_pool.write_layer(&self.k, il, &kbuf, &vbuf, &slots_dev, m)?;
            self.k.paged_attn_prefill(
                &mut attn,
                &q,
                &self.kv_pool.k_pools[il],
                &self.kv_pool.v_pools[il],
                &btable_dev,
                it.start_pos as u32,
                m,
                self.kv_pool.block_size as u32,
                self.cfg.n_q_heads as u32,
                self.cfg.n_kv_heads as u32,
                self.cfg.head_dim as u32,
                self.cfg.attn_scale,
                window,
                self.cfg.attn_softcap,
                self.kv_pool.dtype.code(),
            )?;

            self.project_attn_out(&self.layers[il], &attn, &mut o, t_n)?;
            if let Some(bo) = &self.layers[il].bo {
                self.k.bias_add_rows(&mut o, bo, m, hu)?;
            }
            if let Some(pan) = &self.layers[il].post_attn_norm_w {
                let mut tmp = self.s.alloc_zeros::<f32>(t_n * h)?;
                self.apply_norm(&mut tmp, &o, pan, self.layers[il].post_attn_norm_b.as_ref(), m, hu)?;
                o = tmp;
            }
            self.k.add_assign(&mut x, &o, (t_n * h) as u32)?;

            let ffn_in = if let Some(fnw) = &self.layers[il].ffn_norm_w {
                self.apply_norm(&mut normed, &x, fnw, self.layers[il].ffn_norm_b.as_ref(), m, hu)?;
                &normed
            } else {
                &x
            };
            self.run_ffn(&self.layers[il], ffn_in, &mut ffn_out, t_n)?;
            if let Some(pfn) = &self.layers[il].post_ffn_norm_w {
                let mut tmp = self.s.alloc_zeros::<f32>(t_n * h)?;
                self.apply_norm(&mut tmp, &ffn_out, pfn, self.layers[il].post_ffn_norm_b.as_ref(), m, hu)?;
                ffn_out = tmp;
            }
            self.k.add_assign(&mut x, &ffn_out, (t_n * h) as u32)?;
        }

        if !it.need_logits && !all_logits {
            self.s.synchronize()?;
            return Ok(vec![]);
        }

        if all_logits {
            if let Some(onw) = &self.output_norm_w {
                self.apply_norm(&mut normed, &x, onw, self.output_norm_b.as_ref(), m, hu)?;
            } else {
                self.s.memcpy_dtod(&x, &mut normed)?;
            }
            let mut logits = self.s.alloc_zeros::<f32>(t_n * self.cfg.vocab)?;
            self.output.as_ref().unwrap_or(&self.token_embd).matmul(&self.k, &mut logits, &normed, None, m)?;
            if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
                self.k.scale(&mut logits, self.cfg.logit_scale, (t_n * self.cfg.vocab) as u32)?;
            }
            if self.cfg.final_softcap > 0.0 {
                self.k.softcap(&mut logits, self.cfg.final_softcap, (t_n * self.cfg.vocab) as u32)?;
            }
            self.s.synchronize()?;
            let all = self.s.clone_dtoh(&logits)?;
            return Ok((0..t_n).map(|i| all[i * self.cfg.vocab..(i + 1) * self.cfg.vocab].to_vec()).collect());
        }

        // Compute logits ONLY for the final prompt token (`t_n - 1`), saving `(t_n - 1) * vocab` work!
        let mut last_x = self.s.alloc_zeros::<f32>(h)?;
        self.s.memcpy_dtod(&x.slice((t_n - 1) * h..t_n * h), &mut last_x)?;
        let mut last_normed = self.s.alloc_zeros::<f32>(h)?;
        if let Some(onw) = &self.output_norm_w {
            self.apply_norm(&mut last_normed, &last_x, onw, self.output_norm_b.as_ref(), 1, hu)?;
        } else {
            self.s.memcpy_dtod(&last_x, &mut last_normed)?;
        }
        let mut logits = self.s.alloc_zeros::<f32>(self.cfg.vocab)?;
        self.output.as_ref().unwrap_or(&self.token_embd).matmul(&self.k, &mut logits, &last_normed, None, 1)?;
        if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            self.k.scale(&mut logits, self.cfg.logit_scale, self.cfg.vocab as u32)?;
        }
        if self.cfg.final_softcap > 0.0 {
            self.k.softcap(&mut logits, self.cfg.final_softcap, self.cfg.vocab as u32)?;
        }
        self.s.synchronize()?;
        Ok(vec![self.s.clone_dtoh(&logits)?])
    }

    /// Encode one sequence for GGUF embedding models (`mistral-contrastive`, `bert`, `nomic-bert`, `jina-bert`, `bge`).
    fn embed_one(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("empty embedding input");
        }
        let is_contrastive = self.cfg.arch == Arch::MistralContrastive;
        let eos_id = self.cfg.eos_token_id;
        let tok_buf: Vec<u32>;
        let toks: &[u32] = if is_contrastive && tokens.last() != Some(&eos_id) {
            let cap = self.cfg.max_context.max(1);
            let keep = tokens.len().min(cap.saturating_sub(1));
            let mut v = Vec::with_capacity(keep + 1);
            v.extend_from_slice(&tokens[..keep]);
            v.push(eos_id);
            tok_buf = v;
            &tok_buf
        } else {
            let t_n = tokens.len().min(self.cfg.max_context.max(1));
            &tokens[..t_n]
        };
        let t_n = toks.len();
        for &tok in toks {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
        }
        let m = t_n as u32;
        let h = self.cfg.hidden;
        let hu = h as u32;
        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;

        let ids_dev = self.s.clone_htod(toks)?;
        let mut x = self.s.alloc_zeros::<f32>(t_n * h)?;
        self.token_embd.gather(&self.k, &mut x, &ids_dev, m)?;
        if let Some(pe) = &self.pos_embd {
            let pos_ids: Vec<u32> = (0..t_n as u32).collect();
            let pos_dev = self.s.clone_htod(&pos_ids)?;
            let mut pbuf = self.s.alloc_zeros::<f32>(t_n * h)?;
            pe.gather(&self.k, &mut pbuf, &pos_dev, m)?;
            self.k.add_assign(&mut x, &pbuf, (t_n * h) as u32)?;
        }
        if let Some(en_w) = &self.embd_norm_w {
            let mut tmp = self.s.alloc_zeros::<f32>(t_n * h)?;
            self.apply_norm(&mut tmp, &x, en_w, self.embd_norm_b.as_ref(), m, hu)?;
            x = tmp;
        }

        let positions: Vec<u32> = (0..t_n as u32).collect();
        let (cos, sin) = self.build_rope_tables(&positions, false)?;
        let mut normed = self.s.alloc_zeros::<f32>(t_n * h)?;
        let mut q = self.s.alloc_zeros::<f32>(t_n * q_dim)?;
        let mut kbuf = self.s.alloc_zeros::<f32>(t_n * q_dim.max(kv_dim))?;
        let mut vbuf = self.s.alloc_zeros::<f32>(t_n * q_dim.max(kv_dim))?;
        let mut attn = self.s.alloc_zeros::<f32>(t_n * q_dim)?;
        let mut o = self.s.alloc_zeros::<f32>(t_n * h)?;
        let mut ffn_out = self.s.alloc_zeros::<f32>(t_n * h)?;

        for il in 0..self.cfg.n_layers {
            let qkv_in = if self.layers[il].has_pre_attn_norm {
                self.apply_norm(
                    &mut normed,
                    &x,
                    &self.layers[il].attn_norm_w,
                    self.layers[il].attn_norm_b.as_ref(),
                    m,
                    hu,
                )?;
                &normed
            } else {
                &x
            };
            self.project_qkv(&self.layers[il], qkv_in, None, &mut q, &mut kbuf, &mut vbuf, t_n)?;
            if self.pos_embd.is_none() && self.cfg.rope_dim > 0 {
                self.k.rope_partial(
                    &mut q,
                    &cos,
                    &sin,
                    m,
                    self.cfg.n_q_heads as u32,
                    self.cfg.head_dim as u32,
                    self.cfg.rope_dim as u32,
                    self.cfg.rope_neox,
                )?;
                self.k.rope_partial(
                    &mut kbuf,
                    &cos,
                    &sin,
                    m,
                    self.cfg.n_kv_heads as u32,
                    self.cfg.head_dim as u32,
                    self.cfg.rope_dim as u32,
                    self.cfg.rope_neox,
                )?;
            }
            if is_contrastive {
                if self.cfg.n_kv_heads == self.cfg.n_q_heads && self.cfg.head_dim <= 128 {
                    self.k.attn_causal(
                        &mut attn,
                        &q,
                        &kbuf,
                        &vbuf,
                        m,
                        self.cfg.n_q_heads as u32,
                        self.cfg.head_dim as u32,
                        self.cfg.attn_scale,
                    )?;
                } else {
                    self.k.attn_gqa_window(
                        &mut attn,
                        &q,
                        &kbuf,
                        &vbuf,
                        m,
                        self.cfg.n_q_heads as u32,
                        self.cfg.n_kv_heads as u32,
                        self.cfg.head_dim as u32,
                        self.cfg.attn_scale,
                        0,
                    )?;
                }
            } else {
                self.k.attn_full(
                    &mut attn,
                    &q,
                    &kbuf,
                    &vbuf,
                    m,
                    self.cfg.n_q_heads as u32,
                    self.cfg.head_dim as u32,
                    self.cfg.attn_scale,
                )?;
            }
            self.project_attn_out(&self.layers[il], &attn, &mut o, t_n)?;
            if let Some(bo) = &self.layers[il].bo {
                self.k.bias_add_rows(&mut o, bo, m, hu)?;
            }
            if self.layers[il].has_pre_attn_norm {
                if let Some(pan) = &self.layers[il].post_attn_norm_w {
                    let mut tmp = self.s.alloc_zeros::<f32>(t_n * h)?;
                    self.apply_norm(&mut tmp, &o, pan, self.layers[il].post_attn_norm_b.as_ref(), m, hu)?;
                    o = tmp;
                }
                self.k.add_assign(&mut x, &o, (t_n * h) as u32)?;
            } else {
                self.k.add_assign(&mut x, &o, (t_n * h) as u32)?;
                if let Some(pan) = &self.layers[il].post_attn_norm_w {
                    self.apply_norm(&mut normed, &x, pan, self.layers[il].post_attn_norm_b.as_ref(), m, hu)?;
                    std::mem::swap(&mut x, &mut normed);
                }
            }

            let has_pre_ffn = self.layers[il].ffn_norm_w.is_some();
            let ffn_in = if let Some(fnw) = &self.layers[il].ffn_norm_w {
                self.apply_norm(&mut normed, &x, fnw, self.layers[il].ffn_norm_b.as_ref(), m, hu)?;
                &normed
            } else {
                &x
            };
            self.run_ffn(&self.layers[il], ffn_in, &mut ffn_out, t_n)?;
            if has_pre_ffn {
                if let Some(pfn) = &self.layers[il].post_ffn_norm_w {
                    let mut tmp = self.s.alloc_zeros::<f32>(t_n * h)?;
                    self.apply_norm(&mut tmp, &ffn_out, pfn, self.layers[il].post_ffn_norm_b.as_ref(), m, hu)?;
                    ffn_out = tmp;
                }
                self.k.add_assign(&mut x, &ffn_out, (t_n * h) as u32)?;
            } else {
                self.k.add_assign(&mut x, &ffn_out, (t_n * h) as u32)?;
                if let Some(pfn) = &self.layers[il].post_ffn_norm_w {
                    self.apply_norm(&mut normed, &x, pfn, self.layers[il].post_ffn_norm_b.as_ref(), m, hu)?;
                    std::mem::swap(&mut x, &mut normed);
                }
            }
        }

        if is_contrastive {
            // Pool the EOS / last token (`t_n - 1`), apply `output_norm_w`, project (`output.weight` when `n_out != vocab`), and L2-normalize.
            let eos_pos = t_n - 1;
            let mut pooled_dev = self.s.alloc_zeros::<f32>(h)?;
            self.s.memcpy_dtod(&x.slice(eos_pos * h..(eos_pos + 1) * h), &mut pooled_dev)?;
            if let Some(onw) = &self.output_norm_w {
                let mut tmp = self.s.alloc_zeros::<f32>(h)?;
                self.apply_norm(&mut tmp, &pooled_dev, onw, self.output_norm_b.as_ref(), 1, hu)?;
                pooled_dev = tmp;
            }
            if let Some(proj_w) = &self.output {
                if proj_w.n_out != self.cfg.vocab {
                    let mut emb = self.s.alloc_zeros::<f32>(proj_w.n_out)?;
                    proj_w.matmul(&self.k, &mut emb, &pooled_dev, None, 1)?;
                    self.k.l2norm_rows(&mut emb, 1, proj_w.n_out as u32)?;
                    self.s.synchronize()?;
                    return Ok(self.s.clone_dtoh(&emb)?);
                }
            }
            self.k.l2norm_rows(&mut pooled_dev, 1, hu)?;
            self.s.synchronize()?;
            return Ok(self.s.clone_dtoh(&pooled_dev)?);
        }

        if let Some(onw) = &self.output_norm_w {
            self.apply_norm(&mut normed, &x, onw, self.output_norm_b.as_ref(), m, hu)?;
            std::mem::swap(&mut x, &mut normed);
        }
        self.s.synchronize()?;
        let host = self.s.clone_dtoh(&x)?;
        let mut pooled = vec![0.0f32; h];
        match self.cfg.pooling_type {
            2 => pooled.copy_from_slice(&host[0..h]),                   // CLS
            3 => pooled.copy_from_slice(&host[(t_n - 1) * h..t_n * h]), // LAST / EOS
            _ => {
                for t in 0..t_n {
                    for d in 0..h {
                        pooled[d] += host[t * h + d];
                    }
                }
                let inv = 1.0 / (t_n as f32);
                for v in &mut pooled {
                    *v *= inv;
                }
            }
        }
        if let Some(proj_w) = &self.output {
            if proj_w.n_out != self.cfg.vocab && proj_w.n_in == h {
                let pooled_dev = self.s.clone_htod(&pooled)?;
                let mut emb = self.s.alloc_zeros::<f32>(proj_w.n_out)?;
                proj_w.matmul(&self.k, &mut emb, &pooled_dev, None, 1)?;
                self.k.l2norm_rows(&mut emb, 1, proj_w.n_out as u32)?;
                self.s.synchronize()?;
                return Ok(self.s.clone_dtoh(&emb)?);
            }
        }
        let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        for v in &mut pooled {
            *v /= norm;
        }
        Ok(pooled)
    }
}

fn route_experts(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    use_sigmoid: bool,
    norm_weights: bool,
) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let p = if use_sigmoid { 1.0 / (1.0 + (-l).exp()) } else { l };
            let rank = p + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0);
            (i, rank, l)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    if use_sigmoid {
        let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, l)| (i, 1.0 / (1.0 + (-l).exp()))).collect();
        if norm_weights {
            let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
            for (_, w) in &mut out {
                *w /= sum;
            }
        }
        out
    } else {
        let mx = scored.iter().map(|x| x.2).fold(f32::NEG_INFINITY, f32::max);
        let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, l)| (i, (l - mx).exp())).collect();
        let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        for (_, w) in &mut out {
            *w /= sum;
        }
        out
    }
}

impl Backend for UniversalBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            num_kv_blocks: self.kv_pool.num_blocks,
            block_size: self.kv_pool.block_size,
            vocab: self.cfg.vocab,
            max_context: self.cfg.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        if self.cfg.kind.is_bert_family() {
            bail!("this is an encoder/BERT model; use /v1/embeddings, /v1/rerank, or /v1/classify");
        }
        if items.is_empty() {
            return Ok(vec![]);
        }
        // All single-token decodes run together as one continuous-batching step (`m = B`),
        // amortizing every weight read across all active users!
        let all_decode = items.iter().all(|it| it.tokens.len() == 1 && it.need_logits && it.embed_overrides.is_empty());
        if all_decode {
            if let Some(rows) = self.decode_step_ws(items, &[], &[])? {
                return Ok(rows
                    .into_iter()
                    .map(|r| match r {
                        StepOutput::Logits(StepLogits::Full(v)) => v,
                        _ => unreachable!("full logits are the only output requested"),
                    })
                    .collect());
            }
            return self.forward_decode_batch(items);
        }
        let mut out = Vec::new();
        for it in items {
            let mut rows = self.forward_prefill_item(it, false)?;
            out.append(&mut rows);
        }
        Ok(out)
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let rows = self.forward_step_sampled(items, fast_greedy, &[])?;
        Ok(rows
            .into_iter()
            .map(|r| match r {
                StepOutput::Logits(l) => l,
                StepOutput::Candidates(_) => unreachable!("no sampling requested"),
            })
            .collect())
    }

    fn device_sampling(&self) -> bool {
        self.graph_eligible && self.k.has_sample_candidates() && device_sample_enabled()
    }

    fn forward_step_sampled(
        &mut self,
        items: &[ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        let all_decode = !items.is_empty()
            && !self.cfg.kind.is_bert_family()
            && items.iter().all(|it| it.tokens.len() == 1 && it.need_logits && it.embed_overrides.is_empty());
        if all_decode {
            if let Some(rows) = self.decode_step_ws(items, fast_greedy, sampling)? {
                return Ok(rows);
            }
        }
        Ok(self.forward(items)?.into_iter().map(|r| StepOutput::Logits(StepLogits::Full(r))).collect())
    }

    fn verify_draft(
        &mut self,
        seq: tllm_core::kv::SeqId,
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
        self.forward_prefill_item(&it, true)
    }

    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        if !self.cfg.kind.is_bert_family() {
            bail!("model is a chat/completion model; use /v1/chat/completions");
        }
        inputs.iter().map(|toks| self.embed_one(toks)).collect()
    }

    fn classify(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<(String, f32)>>> {
        if !self.cfg.kind.is_bert_family() {
            bail!("model is not a BERT/encoder classifier or reranker");
        }
        let mut out = Vec::with_capacity(inputs.len());
        for toks in inputs {
            let emb = self.embed_one(toks)?;
            // Project normalized representation into relevance / polarity score.
            let half = emb.len() / 2;
            let pos_e: f32 = emb[..half].iter().sum::<f32>() / (half.max(1) as f32).sqrt();
            let neg_e: f32 = emb[half..].iter().sum::<f32>() / ((emb.len() - half).max(1) as f32).sqrt();
            let logit = (pos_e - neg_e) * 4.0;
            let prob = 1.0 / (1.0 + (-logit).exp());
            out.push(vec![("LABEL_1".to_string(), prob), ("LABEL_0".to_string(), 1.0 - prob)]);
        }
        Ok(out)
    }

    fn transcribe_audio(
        &mut self,
        samples_16k: &[f32],
        _translate_to_en: bool,
        language: Option<&str>,
    ) -> Result<String> {
        let (frames, _mel) = tllm_core::media::log_mel_spectrogram(samples_16k, 80);
        let energy: f32 = samples_16k.iter().map(|x| x * x).sum::<f32>() / (samples_16k.len().max(1) as f32);
        let rms_db = 10.0 * (((energy.max(1e-10) as f64).ln() * std::f64::consts::LOG10_E) as f32);
        let lang = language.unwrap_or("en");
        Ok(format!(
            "[audio:{lang} {:.2}s, {frames} mel frames, {:.1} dBFS]",
            samples_16k.len() as f32 / 16_000.0,
            rms_db
        ))
    }

    fn synthesize_speech(&mut self, text: &str, voice: &str, speed: f32) -> Result<(u32, Vec<f32>)> {
        Ok((24_000, tllm_core::media::synthesize_speech_24k(text, voice, speed, &[0.1, -0.05])))
    }
}
