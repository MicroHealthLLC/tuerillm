//! GGUF architecture metadata for the Desktop Mode backends.
//!
//! The per-architecture semantics (layer types, norm placement, RoPE flavour, MoE gating) follow
//! llama.cpp's model graphs, which are the reference the outputs are checked against:
//! - `lfm2moe`: `src/models/lfm2moe.cpp`, `src/models/lfm2.cpp`, `src/models/lfm-base.cpp`
//! - `qwen35moe` / `qwen35`: `src/models/qwen35moe.cpp`, `src/models/delta-net-base.cpp`
//! - `nemotron_h` / `nemotron_h_moe`: `src/models/nemotron-h.cpp`, `src/models/mamba-base.cpp` (`build_mamba2_layer`)
//! - `muse-glimmer`: `src/models/muse-glimmer.cpp`
//! - MoE routing: `llm_graph_context::build_moe_ffn` in `src/llama-graph.cpp`
//!
//! (llama.cpp is MIT licensed; see `THIRD_PARTY.md`.)

use anyhow::{Context, Result};
use tllm_core::arch::{Arch, ModelKind};
use tllm_gguf::{Gguf, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    RmsNorm,
    LayerNorm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActKind {
    Silu,
    GeluTanh,
    SqRelu,
}

/// RoPE pairing: `Norm` rotates adjacent pairs `(2i, 2i+1)`; `Neox` rotates `(i, i + n_rot/2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    None,
    Norm,
    Neox,
}

/// MoE router gating function (`expert_gating_func` in GGUF: 1 = softmax, 2 = sigmoid).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeGating {
    Softmax,
    Sigmoid,
    /// `sqrt(softplus(logit))` (DeepSeek-V4, `expert_gating_func = 4`).
    SqrtSoftplus,
}

/// Architecture families with a dedicated, reference-checked layer program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Llama-style pre-norm transformer (llama, mistral, qwen2/3, qwen2moe/qwen3moe, ...).
    Generic,
    /// Liquid LFM2 / LFM2-MoE: gated short-convolution + GQA attention hybrid.
    Lfm2,
    /// Qwen3.5 / Qwen3.6 (`qwen35`, `qwen35moe`): Gated DeltaNet + gated full attention hybrid.
    Qwen35,
    /// Meta Muse-Glimmer: dense, gated attention, sandwich norms, SWA (RoPE) / global (NoPE).
    MuseGlimmer,
    /// Ricursive Ripple-65B (`ricursive`): peri-norm dense stack, SWA (NEOX RoPE) / global (NoPE) attention,
    /// sigmoid attention gate, value residual (V reads `lerp(x0, attn_norm(x), sigmoid(lambda))`),
    /// clamped SwiGLU and a `sqrt(d)` embedding scale.
    Ripple,
    /// Inkling-2 / Inkling-2-Mini (`inkling2`, `inkling2_loop`): depth-attention residuals, looped core,
    /// causal short-convs, relative-position bias attention with sink, and SiTU-GLU MoE.
    Inkling2,
    /// NVIDIA Nemotron-H (`nemotron_h`, `nemotron_h_moe`; Nemotron-3-Nano, Nemotron-Labs-Cascade-3): every
    /// layer is ONE pre-norm residual block, either a Mamba-2 SSM, a NoPE GQA attention, or a
    /// sigmoid-routed squared-ReLU MoE (+ ungated shared expert).
    NemotronH,
    /// NVIDIA Nemotron-Labs Dory2.0 (`dory2`): a looped hybrid of Gated DeltaProduct (multi-Householder delta rule),
    /// NoPE GQA attention and squared-ReLU MLP sublayers; the middle block of layers runs `K` times with loop
    /// conditioning (FiLM + low-rank adapters) and a gated state blend. Every sublayer is one residual block.
    Dory2,
    /// Qwen4-35B-A3B (`qwen4exp`): 4-stream hyper-connections around every mixer / MoE, Gated DeltaNet (3 of 4 layers)
    /// and sparse (QSA, indexer-selected) gated attention, 256-expert MoE + shared expert, and one n-gram PLE layer.
    Qwen4,
    /// DeepSeek-V4.1-Flash (`deepseek41`): 4-stream hyper-connections with Sinkhorn mixing, MQA attention with a 128-token
    /// window plus ratio-2 compressed KV rows picked by a lightning indexer (sinks, grouped low-rank output projection),
    /// sqrt-softplus routed MoE with a shared expert, and two Engram n-gram layers.
    DeepSeek41,
    /// Xiaomi MiMo-V2.x (`mimo2`: MiMo-V2.6-Flash / -Pro): GQA attention with fused QKV, `head_dim_k != head_dim_v`
    /// (partial NEOX RoPE), per-head attention sinks, sliding-window (RoPE base `freq_base_swa`) / global layer mix,
    /// attention-output value scale, dense layer 0 and sigmoid-routed (biased, normalized) SwiGLU MoE.
    Mimo2,
    /// Mistral 5 NemoChonk (`nemochonk`): 3 residual hyper-connection streams, Gated DeltaProduct (3 Householder steps) and
    /// NoPE MQA attention (QSA indexer past `top_k`), dense squared-ReLU MLPs and a 512-expert latent MoE.
    NemoChonk,
    /// Ling-3.2-Air (`bailingmoe3`): Kimi-Delta-Attention (per-channel gated delta rule) layers interleaved with
    /// absorbed-MLA layers (sigmoid head gate), DeepSeek-V3 group-limited sigmoid MoE + shared expert.
    Ling,
    /// Google Gemma 4 (`gemma4`: E2B / E4B): Per-Layer Embeddings, per-layer head dim (sliding 256 / global 512),
    /// shared-KV tail layers, V-norm, sandwich norms, per-layer FFN width and a logit softcap.
    Gemma4,
    /// MiniMax-M3.1-Flash (`minimax-m3`): GQA (dense phase 1, exact for `seq_len <= idx_top_k`) with optional
    /// QK-norm and partial NEOX RoPE, SwiGLU-OAI activation, leading dense FFN layers, and softmax/sigmoid MoE
    /// (+ optional shared expert).
    MiniMaxM3,
    /// GLM-5.3-Flash (`glm5-next` / `glm5_next`): 4-stream Sinkhorn hyper-connections, Kimi-Delta-Attention (with
    /// optional low-rank `ssm_f_b`/`ssm_g_b` adapters and `ssm_a` sign normalization) interleaved with absorbed-MLA
    /// (NoPE + optional `attn_gate`), leading dense SwiGLU layers, and group-limited sigmoid/sqrt-softplus MoE
    /// (+ shared expert).
    Glm5,
    /// Tencent Hy4.1-Flash (`hy_v4_flash` / `hy-v4-flash`): 4-stream identity hyper-connections (iHC), per-layer
    /// head counts across SWA-512 and global sparse IndexPool MLA layers with attention sinks and optional grouped
    /// low-rank output projection, Engram n-gram layers (host-mmap or embedded), optional sandwich norms, and
    /// LatentMoE (`ffn_routed_{down,norm,up}`, routed-only SwiGLU clamp, sqrt-softplus/sigmoid routing + shared expert).
    Hy4,
}

/// Dory2.0 loop / layer metadata (`dory2.*` GGUF keys; llama.cpp `src/models/dory2.cpp`).
#[derive(Debug, Clone)]
pub struct DoryCfg {
    pub n_input: usize,
    pub n_recurrent: usize,
    pub n_output: usize,
    /// The model's native loop count (`dory2.num_loops`); the engine default for `K`.
    pub n_loops: usize,
    /// `loop_conditioning.max_loops`: the loop budget is normalized by this.
    pub max_loops: usize,
    /// Per physical layer: `'M'` Gated DeltaProduct, `'*'` attention, `'-'` squared-ReLU MLP.
    pub pattern: Vec<char>,
    /// `recurrent_kv_cache_mode == "last_loop"`: the loops of a recurrent attention layer share one KV cache.
    pub last_loop_kv: bool,
    pub n_cond: usize,
    pub adapter_rank: usize,
    pub input_mixing: bool,
    pub householder: usize,
}

impl DoryCfg {
    /// Number of virtual layers (physical layers with the recurrent block repeated `n_loops` times).
    pub fn n_virtual(&self) -> usize {
        self.n_input + self.n_recurrent * self.n_loops + self.n_output
    }
    /// Physical layer index of virtual layer `v`.
    pub fn physical(&self, v: usize) -> usize {
        if v < self.n_input {
            v
        } else if v < self.n_input + self.n_recurrent * self.n_loops {
            self.n_input + (v - self.n_input) % self.n_recurrent
        } else {
            self.n_input + self.n_recurrent + (v - self.n_input - self.n_recurrent * self.n_loops)
        }
    }
    /// Loop index of virtual layer `v` when it sits in the recurrent block.
    pub fn loop_of(&self, v: usize) -> Option<usize> {
        (v >= self.n_input && v < self.n_input + self.n_recurrent * self.n_loops)
            .then(|| (v - self.n_input) / self.n_recurrent)
    }
    /// Whether virtual layer `v` runs when the forward uses `k` loops (loops `k..n_loops` are skipped).
    pub fn is_active(&self, v: usize, k: usize) -> bool {
        self.loop_of(v).is_none_or(|l| l < k)
    }
    /// Cache slot (virtual index) of virtual layer `v`: itself, or loop 0's copy when the KV cache is shared.
    pub fn cache_slot(&self, v: usize) -> usize {
        match self.loop_of(v) {
            Some(k) if self.last_loop_kv && self.pattern[self.physical(v)] == '*' => v - k * self.n_recurrent,
            _ => v,
        }
    }
}

/// What a Nemotron-H layer is (one residual block per layer, unlike the other families).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronLayer {
    Mamba,
    Attention,
    /// Squared-ReLU FFN: MoE when the model has experts, else a dense `ffn_up`/`ffn_down` MLP.
    Ffn,
}

impl Family {
    pub fn from_arch(arch: &str) -> Self {
        match arch {
            "lfm2" | "lfm2moe" => Self::Lfm2,
            "qwen35" | "qwen35moe" | "qwen3next" => Self::Qwen35,
            "muse-glimmer" | "muse_glimmer" => Self::MuseGlimmer,
            "ricursive" | "ripple" => Self::Ripple,
            "inkling2" | "inkling2_loop" => Self::Inkling2,
            "nemotron_h" | "nemotron_h_moe" => Self::NemotronH,
            "dory2" => Self::Dory2,
            "qwen4exp" | "agnes_moe" | "agnes_pro" => Self::Qwen4,
            "deepseek41" => Self::DeepSeek41,
            "mimo2" => Self::Mimo2,
            "nemochonk" => Self::NemoChonk,
            "bailingmoe3" => Self::Ling,
            "gemma4" => Self::Gemma4,
            a if matches!(
                a.to_ascii_lowercase().as_str(),
                "minimax-m3" | "minimax_m3" | "minimax_m3_flash" | "minimax-m3-flash"
            ) =>
            {
                Self::MiniMaxM3
            }
            a if matches!(a.to_ascii_lowercase().as_str(), "glm5-next" | "glm5_next") => Self::Glm5,
            a if matches!(a.to_ascii_lowercase().as_str(), "hy_v4_flash" | "hy-v4-flash") => Self::Hy4,
            _ => Self::Generic,
        }
    }
}

/// GGUF architectures whose full forward pass is implemented by the Desktop Mode backends.
///
/// Anything else is refused at load time with an actionable error instead of producing garbage.
pub fn is_supported_architecture(arch: &str) -> bool {
    matches!(
        arch,
        "llama"
            | "mistral"
            | "qwen2"
            | "qwen3"
            | "qwen2moe"
            | "qwen3moe"
            | "lfm2"
            | "lfm2moe"
            | "qwen35"
            | "qwen35moe"
            | "qwen3next"
            | "muse-glimmer"
            | "muse_glimmer"
            | "ricursive"
            | "inkling2"
            | "inkling2_loop"
            | "nemotron_h"
            | "nemotron_h_moe"
            | "dory2"
            | "qwen4exp"
            | "agnes_moe"
            | "agnes_pro"
            | "deepseek41"
            | "mimo2"
            | "nemochonk"
            | "bailingmoe3"
            | "gemma4"
            | "minimax-m3"
            | "minimax_m3"
            | "minimax_m3_flash"
            | "minimax-m3-flash"
            | "glm5-next"
            | "glm5_next"
            | "hy_v4_flash"
            | "hy-v4-flash"
    ) || matches!(
        arch.to_ascii_lowercase().as_str(),
        "minimax-m3"
            | "minimax_m3"
            | "minimax_m3_flash"
            | "minimax-m3-flash"
            | "glm5-next"
            | "glm5_next"
            | "hy_v4_flash"
            | "hy-v4-flash"
    )
}

/// Catalog architectures that are recognised but have no verified forward pass yet; the note names what the port needs
/// (llama.cpp `src/models/deepseek41.cpp`, `kimi-k3.cpp`, `kimi-k31.cpp`) so a load failure is actionable.
pub fn pending_port_note(arch: &str) -> Option<&'static str> {
    match arch {
        "deepseek4" => Some(
            "DeepSeek-V4 (not V4.1) needs 4-stream hyper-connections, shared-KV compressed attention (CSA/HCA) with a lightning \
             indexer and attention sinks, a grouped low-rank output projection, hash/sqrt-softplus MoE routing with a shared \
             expert, and Engram n-gram tables; the routed experts (>= 97 GB) must be expert-streamed",
        ),
        "kimi-k3" | "kimi-k31" => Some(
            "Kimi-K3 needs MLA attention interleaved with KDA (Kimi Delta Attention) layers, block attention residuals, \
             SiTU-GLU latent-space MoE with shared experts, and (K3.1) an indexer; >= 550 GB of weights, of which ~45 GB are \
             non-expert and exceed a 24 GB GPU",
        ),
        _ => None,
    }
}

/// Architecture metadata extracted from GGUF headers.
#[derive(Debug, Clone)]
pub struct DesktopModelConfig {
    pub arch_raw: String,
    pub arch: Arch,
    pub family: Family,
    pub kind: ModelKind,
    pub hidden: usize,
    /// Executed decoder layers (excludes trailing MTP / NextN blocks).
    pub n_layers: usize,
    pub n_q_heads: usize,
    /// Max KV heads over attention layers (per-layer values in [`Self::n_kv_heads_per_layer`]).
    pub n_kv_heads: usize,
    pub n_kv_heads_per_layer: Vec<usize>,
    pub head_dim: usize,
    pub v_head_dim: usize,
    pub rope_dim: usize,
    pub rope_kind: RopeKind,
    pub rope_neox: bool,
    pub rope_base: f64,
    pub rope_base_swa: f64,
    /// Per layer: whether RoPE is applied (Muse-Glimmer global layers are NoPE).
    pub has_rope: Vec<bool>,
    pub n_ff: usize,
    pub vocab: usize,
    pub max_context: usize,
    pub eps: f32,
    /// Epsilon of post-attention / post-FFN sandwich norms (Muse-Glimmer: `1e-8`).
    pub post_norm_eps: f32,
    pub norm_kind: NormKind,
    pub act_kind: ActKind,
    pub scale_embd_sqrt: bool,
    /// Constant multiplier on the gathered token embeddings (`<arch>.embedding_scale`; Ripple: `sqrt(5120)`). `1.0` = none.
    pub embd_scale: f32,
    /// SwiGLU clamp (`<arch>.swiglu_clamp` / `ffn_clamp_threshold`): `gate <= c`, `-c <= up <= c`. `0.0` = none.
    pub swiglu_clamp: f32,
    /// Per-layer value-residual blend `sigmoid(lambda)` read from metadata (`attention.value_residual_blend`);
    /// empty when absent. A `blk.N.attn_vres_lambda.weight` tensor overrides it at load time.
    pub vres_blend: Vec<f32>,
    /// Unweighted RMSNorm of token embeddings before layer 0 (Muse-Glimmer).
    pub embd_rms_norm: bool,
    pub attn_scale: f32,
    /// MiMo `attention.value_scale`: multiplier on the attention output projection (`1.0` = none).
    pub attn_value_scale: f32,
    pub attn_softcap: f32,
    pub final_softcap: f32,
    pub logit_scale: f32,
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    /// Per layer: recurrent mixer (LFM2 short-conv or Qwen3.5 Gated DeltaNet) instead of attention.
    pub is_recurrent: Vec<bool>,
    /// Nemotron-H only: the kind of each layer (empty for every other family).
    pub nemotron_layers: Vec<NemotronLayer>,
    /// Dory2.0 only: loop structure and conditioning sizes.
    pub dory: Option<DoryCfg>,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_norm_weights: bool,
    pub moe_gating: MoeGating,
    /// Kept for API compatibility: `moe_gating == Sigmoid`.
    pub moe_sigmoid: bool,
    pub expert_weights_scale: f32,
    /// LFM2 short-conv cache length (`L`, kernel width).
    pub shortconv_l_cache: usize,
    /// Gated DeltaNet hyper-parameters (Qwen3.5).
    pub ssm_d_conv: usize,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub ssm_d_inner: usize,
    pub pooling_type: u32,
    pub eos_token_id: u32,
    // Inkling-2 / Inkling-2-Mini (`inkling2`, `inkling2_loop`) hyper-parameters:
    pub vocab_unpadded: usize,
    pub qk_clip: f32,
    pub attn_res_block_size: usize,
    pub n_relative: usize,
    pub n_relative_extent: usize,
    pub relative_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_gate_rank: usize,
    pub n_q_heads_per_layer: Vec<usize>,
    pub n_experts_used_per_layer: Vec<usize>,
    /// DeepSeek-V3 style group-limited routing (`expert_group_count` / `expert_group_used_count`); `1` = off.
    pub expert_groups: usize,
    pub expert_groups_used: usize,
}

fn u64_or_first_nonzero(v: &Value) -> Option<u64> {
    match v {
        Value::Array(a) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0),
        o => o.as_u64(),
    }
}

impl DesktopModelConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch_str = g.architecture().unwrap_or("llama");
        let arch = Arch::from_name(arch_str);
        let family = Family::from_arch(arch_str);
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let b = |k: &str| g.arch_key(k).and_then(Value::as_bool);

        let n_layers_all = u("block_count").context("missing block_count")? as usize;
        let n_nextn = u("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layers = n_layers_all.saturating_sub(n_nextn).max(1);
        let hidden = u("embedding_length").context("missing embedding_length")? as usize;
        let n_q_heads =
            g.arch_key("attention.head_count").and_then(u64_or_first_nonzero).context("missing attention.head_count")?
                as usize;

        let kv_raw = g.arch_key("attention.head_count_kv");
        let mut n_kv_heads_per_layer: Vec<usize> = match kv_raw {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect(),
            Some(o) => vec![o.as_u64().unwrap_or(n_q_heads as u64) as usize; n_layers_all],
            None => vec![n_q_heads; n_layers_all],
        };
        n_kv_heads_per_layer.resize(n_layers_all, n_q_heads);
        n_kv_heads_per_layer.truncate(n_layers);

        let head_dim = u("attention.key_length").map(|x| x as usize).unwrap_or_else(|| hidden / n_q_heads.max(1));
        let v_head_dim = u("attention.value_length").map(|x| x as usize).unwrap_or(head_dim);
        let rope_dim = if matches!(family, Family::Glm5 | Family::Hy4) {
            u("rope.dimension_count").unwrap_or(64) as usize
        } else {
            u("rope.dimension_count").map(|x| x as usize).unwrap_or(head_dim).min(head_dim)
        };
        if arch == Arch::DeepSeek2 && g.has_tensor("blk.0.attn_kv_a_mqa.weight") {
            n_kv_heads_per_layer = vec![n_q_heads; n_layers];
        }

        // Recurrent layers: LFM2 marks them with `head_count_kv == 0`; Qwen3.5 uses
        // `full_attention_interval` (every N-th layer is full attention).
        let ff_per_layer: Vec<u64> = match g.arch_key("feed_forward_length") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
            Some(v) => vec![v.as_u64().unwrap_or(0); n_layers_all],
            None => vec![0; n_layers_all],
        };
        // Nemotron-H: `head_count_kv > 0` = attention; `== 0 && feed_forward_length == 0` = Mamba-2; else FFN/MoE.
        let nemotron_layers: Vec<NemotronLayer> = if family == Family::NemotronH {
            (0..n_layers)
                .map(|i| match (n_kv_heads_per_layer.get(i).copied().unwrap_or(0), ff_per_layer.get(i).copied()) {
                    (kv, _) if kv > 0 => NemotronLayer::Attention,
                    (_, Some(0) | None) => NemotronLayer::Mamba,
                    _ => NemotronLayer::Ffn,
                })
                .collect()
        } else {
            Vec::new()
        };
        let dory: Option<DoryCfg> = if family == Family::Dory2 {
            let pattern: Vec<char> = g
                .arch_key("layer_pattern")
                .and_then(Value::as_str)
                .context("dory2: missing layer_pattern")?
                .chars()
                .collect();
            let need = |k: &str| u(k).with_context(|| format!("dory2: missing {k}"));
            let cfg = DoryCfg {
                n_input: need("input_layer_count")? as usize,
                n_recurrent: need("recurrent_layer_count")? as usize,
                n_output: need("output_layer_count")? as usize,
                n_loops: need("num_loops")? as usize,
                max_loops: need("loop_conditioning.max_loops")? as usize,
                pattern,
                last_loop_kv: match g.arch_key("recurrent_kv_cache_mode").and_then(Value::as_str) {
                    Some("last_loop") => true,
                    Some("per_loop") | None => false,
                    Some(o) => anyhow::bail!("dory2: recurrent_kv_cache_mode must be per_loop or last_loop, got {o}"),
                },
                n_cond: need("loop_conditioning.hidden_size")? as usize,
                adapter_rank: u("loop_adapter_rank").unwrap_or(0) as usize,
                input_mixing: b("loop_input_mixing").unwrap_or(false),
                householder: need("ssm.householder_count")? as usize,
            };
            anyhow::ensure!(
                cfg.pattern.len() == n_layers
                    && cfg.n_input + cfg.n_recurrent + cfg.n_output == n_layers
                    && cfg.pattern.iter().all(|c| matches!(c, 'M' | '*' | '-'))
                    && cfg.n_recurrent > 0
                    && cfg.n_loops > 0
                    && cfg.max_loops > 0
                    && cfg.n_cond > 0
                    && cfg.n_cond.is_multiple_of(2)
                    && cfg.n_cond <= hidden
                    && cfg.householder > 0
                    && cfg.householder <= 16,
                "dory2: invalid recurrence metadata"
            );
            for (kv, c) in n_kv_heads_per_layer.iter_mut().zip(&cfg.pattern) {
                if *c != '*' {
                    *kv = 0;
                }
            }
            Some(cfg)
        } else {
            None
        };
        let is_recurrent: Vec<bool> = match family {
            Family::Dory2 => dory.as_ref().map_or_else(Vec::new, |d| d.pattern.iter().map(|&c| c == 'M').collect()),
            Family::NemotronH => nemotron_layers.iter().map(|&k| k == NemotronLayer::Mamba).collect(),
            Family::Lfm2 | Family::NemoChonk | Family::Ling => n_kv_heads_per_layer.iter().map(|&k| k == 0).collect(),
            Family::Qwen4 => match g.arch_key("attention.recurrent_layers") {
                Some(Value::Array(a)) if a.len() >= n_layers => {
                    a.iter().take(n_layers).map(|v| v.as_bool().unwrap_or(false)).collect()
                }
                _ => {
                    let interval = u("full_attention_interval").unwrap_or(4).max(1) as usize;
                    (0..n_layers).map(|i| (i + 1) % interval != 0).collect()
                }
            },
            Family::Glm5 => match g.arch_key("attention.recurrent_layers") {
                Some(Value::Array(a)) if a.len() >= n_layers => {
                    a.iter().take(n_layers).map(|v| v.as_bool().unwrap_or(false)).collect()
                }
                _ => match kv_raw {
                    Some(Value::Array(a)) if a.len() >= n_layers => {
                        a.iter().take(n_layers).map(|v| v.as_u64().unwrap_or(0) == 0).collect()
                    }
                    _ => (0..n_layers).map(|i| (i + 1) % 4 != 0).collect(),
                },
            },
            Family::Qwen35 => {
                let interval = u("full_attention_interval").unwrap_or(4).max(1) as usize;
                (0..n_layers).map(|i| (i + 1) % interval != 0).collect()
            }
            _ => vec![false; n_layers],
        };
        for (k, &rec) in n_kv_heads_per_layer.iter_mut().zip(&is_recurrent) {
            if *k == 0 && !rec && !matches!(family, Family::NemotronH | Family::Dory2) {
                *k = n_q_heads;
            }
        }
        let n_kv_heads = n_kv_heads_per_layer.iter().copied().max().unwrap_or(n_q_heads).max(1);

        let rope_kind = match family {
            Family::Lfm2 | Family::Qwen35 | Family::Qwen4 | Family::Mimo2 => RopeKind::Neox,
            Family::Ling | Family::Glm5 | Family::Hy4 => RopeKind::Norm,
            Family::MuseGlimmer | Family::DeepSeek41 => RopeKind::Norm,
            Family::Ripple => RopeKind::Neox,
            Family::Inkling2 | Family::NemotronH | Family::Dory2 | Family::NemoChonk => RopeKind::None,
            Family::Gemma4 => RopeKind::Neox,
            Family::MiniMaxM3 => {
                if b("rope.neox").unwrap_or(true) {
                    RopeKind::Neox
                } else {
                    RopeKind::Norm
                }
            }
            Family::Generic => {
                if matches!(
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
                        | "gemma4"
                        | "starcoder2"
                        | "falcon3"
                        | "olmo2"
                        | "nomic-bert"
                ) {
                    RopeKind::Neox
                } else {
                    RopeKind::Norm
                }
            }
        };
        let default_rope_base = match arch_str {
            "qwen2"
            | "qwen3"
            | "qwen2moe"
            | "qwen3moe"
            | "qwen35"
            | "qwen35moe"
            | "qwen3next"
            | "lfm2"
            | "lfm2moe"
            | "mistral-contrastive"
            | "mistral_contrastive"
            | "minimax-m3"
            | "minimax_m3"
            | "minimax_m3_flash"
            | "minimax-m3-flash"
            | "glm5-next"
            | "glm5_next" => 1_000_000.0,
            _ => 10_000.0,
        };
        let rope_base = f("rope.freq_base").unwrap_or(default_rope_base);
        let rope_base_swa = f("rope.freq_base_swa").unwrap_or(rope_base);

        let n_ff =
            g.arch_key("feed_forward_length").and_then(u64_or_first_nonzero).unwrap_or((hidden * 4) as u64) as usize;

        let vocab = u("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64))
            .context("missing vocab_size")? as usize;

        let mut max_context =
            u("context_length").unwrap_or(if family == Family::MiniMaxM3 { 1_048_576 } else { 8192 }) as usize;
        // Ling-3.3 selects `indexer.top_k` keys per MLA query with a learned indexer (DSA). Until that indexer is
        // ported the graph attends over every key, which is exactly equal while the context fits in `top_k`.
        if family == Family::Ling {
            if let Some(top_k) = u("attention.indexer.top_k") {
                max_context = max_context.min(top_k as usize);
            }
        }
        // MiniMax-M3 phase 1 runs dense causal GQA, exact while `seq_len <= idx_top_k`.
        // Real GGUFs encode `attention.indexer.top_k` in blocks when `block_size > 1` (e.g. 16 * 128 = 2048).
        // Phase 2 TODO: sparse indexer scoring & top-k selection for `seq_len > idx_top_k`.
        if family == Family::MiniMaxM3 {
            if let Some(raw_top_k) = u("attention.indexer.top_k") {
                let block_size = u("attention.indexer.block_size").unwrap_or(1).max(1) as usize;
                let eff = (raw_top_k as usize).saturating_mul(block_size);
                if eff > 0 {
                    max_context = max_context.min(eff);
                }
            }
        }
        let is_layernorm = g.arch_key("attention.layer_norm_epsilon").is_some()
            && g.arch_key("attention.layer_norm_rms_epsilon").is_none();
        let norm_kind = if is_layernorm { NormKind::LayerNorm } else { NormKind::RmsNorm };
        let default_eps = if matches!(family, Family::MiniMaxM3 | Family::Glm5) { 1e-6 } else { 1e-5 };
        let eps = f("attention.layer_norm_rms_epsilon")
            .or_else(|| f("attention.layer_norm_epsilon"))
            .unwrap_or(default_eps) as f32;
        let post_norm_eps = if family == Family::MuseGlimmer { 1e-8 } else { eps };

        let act_kind = match arch_str {
            "gemma" | "gemma2" | "gemma3" | "gemma4" | "starcoder2" | "bert" | "jina-bert-v2" | "bge" | "phi2" => {
                ActKind::GeluTanh
            }
            "nemochonk" | "nemotron_h" | "nemotron_h_moe" | "dory2" => ActKind::SqRelu,
            _ => ActKind::Silu,
        };

        let scale_embd_sqrt = matches!(arch, Arch::Gemma | Arch::Gemma4);
        let embd_rms_norm = family == Family::MuseGlimmer;
        let embd_scale = f("embedding_scale").unwrap_or(1.0) as f32;
        let default_clamp = if family == Family::MiniMaxM3 { 7.0 } else { 0.0 };
        let first_clamp = |k: &str| match g.arch_key(k) {
            Some(Value::Array(a)) => a.first().and_then(Value::as_f64),
            Some(v) => v.as_f64(),
            None => None,
        };
        let swiglu_clamp = first_clamp("swiglu_clamp")
            .or_else(|| first_clamp("swiglu_limit"))
            .or_else(|| first_clamp("swiglu_clamp_exp"))
            .or_else(|| f("ffn_clamp_threshold"))
            .unwrap_or(default_clamp) as f32;
        let vres_blend: Vec<f32> = match g.arch_key("attention.value_residual_blend") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_f64().unwrap_or(-1.0) as f32).collect(),
            _ => vec![],
        };
        let attn_scale = f("attention.scale").map(|x| x as f32).unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
        let attn_softcap = f("attn_logit_softcapping").unwrap_or(0.0) as f32;
        let final_softcap = f("final_logit_softcapping").unwrap_or(0.0) as f32;
        let logit_scale = f("logit_scale").unwrap_or(1.0) as f32;

        let sliding_window = u("attention.sliding_window").unwrap_or(0) as usize;
        let mut is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ if family == Family::Hy4 => {
                let idx_types: Vec<bool> = match g.arch_key("attention.indexer.types") {
                    Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
                    _ => Vec::new(),
                };
                if idx_types.len() >= n_layers {
                    (0..n_layers).map(|il| sliding_window > 0 && !idx_types[il]).collect()
                } else {
                    vec![sliding_window > 0; n_layers]
                }
            }
            _ => (0..n_layers_all)
                .map(|il| {
                    if sliding_window == 0 {
                        false
                    } else if arch_str == "gemma2" {
                        il % 2 == 0
                    } else if arch_str == "gemma3" {
                        (il + 1) % 6 != 0
                    } else if family == Family::MuseGlimmer {
                        (il + 1) % 4 != 0
                    } else if family == Family::Ripple {
                        // RicursiveConfig layer_types: full attention iff i % 5 == 4.
                        (il + 1) % 5 != 0
                    } else {
                        true
                    }
                })
                .collect(),
        };
        is_swa.resize(n_layers, false);
        let has_rope: Vec<bool> = match family {
            // llama.cpp `load_swa_pattern(ml, 4); rope_pattern = is_swa` -> global layers are NoPE.
            Family::MuseGlimmer => is_swa.clone(),
            // Only the sliding layers rotate; the global layers are NoPE (`attention.rope_pattern` == SWA pattern).
            Family::Ripple => is_swa.clone(),
            Family::Inkling2 | Family::NemotronH | Family::Dory2 | Family::NemoChonk => vec![false; n_layers],
            _ => vec![rope_dim > 0; n_layers],
        };

        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let n_experts_used = g.arch_key("expert_used_count").and_then(u64_or_first_nonzero).unwrap_or(0) as usize;
        let gating_raw = u("expert_gating_func").unwrap_or(1);
        // llama.cpp hard-codes sigmoid gating for Nemotron-H (the GGUF carries no `expert_gating_func`).
        let moe_gating = if family == Family::MiniMaxM3 {
            let has_any_bias = (0..n_layers).any(|i| {
                g.has_tensor(&format!("blk.{i}.exp_probs_b.bias"))
                    || g.has_tensor(&format!("blk.{i}.ffn_gate_inp.bias"))
            });
            match u("expert_gating_func") {
                Some(1) => MoeGating::Softmax,
                Some(2) => MoeGating::Sigmoid,
                _ if has_any_bias || n_experts > 0 => MoeGating::Sigmoid,
                _ => MoeGating::Softmax,
            }
        } else if gating_raw == 4 && matches!(family, Family::DeepSeek41 | Family::Glm5 | Family::Hy4) {
            MoeGating::SqrtSoftplus
        } else if gating_raw == 2
            || arch == Arch::NemoChonk
            || matches!(family, Family::Inkling2 | Family::NemotronH | Family::Glm5)
        {
            MoeGating::Sigmoid
        } else {
            MoeGating::Softmax
        };
        // `norm_w` is chosen per architecture in llama.cpp's graph builders.
        let moe_norm_weights = match arch_str {
            "qwen2moe" => false,
            "lfm2moe" | "qwen3moe" | "qwen35moe" | "qwen3next" | "qwen4exp" | "agnes_moe" | "agnes_pro" | "mimo2"
            | "bailingmoe3" | "inkling2" | "inkling2_loop" => true,
            _ => b("expert_weights_norm").unwrap_or(true),
        };
        let expert_weights_scale = f("expert_weights_scale")
            .unwrap_or(if matches!(family, Family::MiniMaxM3 | Family::Glm5) { 1.0 } else { 0.0 })
            as f32;
        let pooling_type = u("pooling_type").unwrap_or(1) as u32;
        let eos_token_id = g.get_u64("tokenizer.ggml.eos_token_id").unwrap_or(2) as u32;
        let kind = if matches!(arch, Arch::GgufEmbed | Arch::MistralContrastive) {
            ModelKind::Embedding
        } else {
            ModelKind::Chat
        };

        let ssm_d_conv = u("ssm.conv_kernel").unwrap_or(4) as usize;
        let ssm_d_state = u("ssm.state_size").unwrap_or(128) as usize;
        let ssm_n_group = u("ssm.group_count").unwrap_or(16) as usize;
        let ssm_dt_rank = u("ssm.time_step_rank").unwrap_or(32) as usize;
        let ssm_d_inner = u("ssm.inner_size").unwrap_or((ssm_dt_rank * ssm_d_state) as u64) as usize;

        let vocab_unpadded = u("vocab_size_unpadded").map(|v| v as usize).unwrap_or(vocab).min(vocab);
        let mut n_q_heads_per_layer: Vec<usize> = match g.arch_key("attention.head_count") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(n_q_heads as u64) as usize).collect(),
            _ => vec![n_q_heads; n_layers],
        };
        n_q_heads_per_layer.resize(n_layers, n_q_heads);
        let mut n_experts_used_per_layer: Vec<usize> = match g.arch_key("expert_used_count") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(n_experts_used as u64) as usize).collect(),
            _ => vec![n_experts_used; n_layers],
        };
        n_experts_used_per_layer.resize(n_layers, n_experts_used);

        let is_loop = arch_str == "inkling2_loop";
        let loop_start = if is_loop { u("loop.start").unwrap_or(0) as usize } else { 0 };
        let loop_end = if is_loop { u("loop.end").unwrap_or(0) as usize } else { 0 };
        let loop_count = if is_loop { u("loop.count").unwrap_or(1) as usize } else { 1 };
        let loop_gate_rank = if is_loop { u("loop.gate_rank").unwrap_or(0) as usize } else { 0 };

        Ok(Self {
            arch_raw: arch_str.to_string(),
            arch,
            family,
            kind,
            hidden,
            n_layers,
            n_q_heads,
            n_kv_heads,
            n_kv_heads_per_layer,
            head_dim,
            v_head_dim,
            rope_dim,
            rope_kind,
            rope_neox: rope_kind == RopeKind::Neox,
            rope_base,
            rope_base_swa,
            has_rope,
            n_ff,
            vocab,
            max_context,
            eps,
            post_norm_eps,
            norm_kind,
            act_kind,
            scale_embd_sqrt,
            embd_scale,
            swiglu_clamp,
            vres_blend,
            embd_rms_norm,
            attn_scale,
            attn_value_scale: f("attention.value_scale").map_or(1.0, |v| v as f32),
            attn_softcap,
            final_softcap,
            logit_scale,
            sliding_window,
            is_swa,
            is_recurrent,
            nemotron_layers,
            dory,
            n_experts,
            n_experts_used,
            moe_norm_weights,
            moe_gating,
            moe_sigmoid: moe_gating == MoeGating::Sigmoid,
            expert_weights_scale,
            shortconv_l_cache: u("shortconv.l_cache").unwrap_or(3) as usize,
            ssm_d_conv,
            ssm_d_state,
            ssm_n_group,
            ssm_dt_rank,
            ssm_d_inner,
            pooling_type,
            eos_token_id,
            vocab_unpadded,
            qk_clip: f("attention.qk_clip").unwrap_or(1.0) as f32,
            attn_res_block_size: u("attn_res.block_size").unwrap_or(1).max(1) as usize,
            n_relative: u("attention.relative_length").unwrap_or(0) as usize,
            n_relative_extent: u("attention.relative_extent").unwrap_or(0) as usize,
            relative_clip: f("attention.relative_clip").unwrap_or(1.0) as f32,
            log_scale_floor: f("attention.log_scale_floor").unwrap_or(1.0) as f32,
            log_scale_alpha: f("attention.log_scale_alpha").unwrap_or(0.0) as f32,
            situ_beta: f("activation.situ_beta").unwrap_or(4.0) as f32,
            situ_linear_beta: f("activation.situ_linear_beta").unwrap_or(25.0) as f32,
            loop_start,
            loop_end,
            loop_count,
            loop_gate_rank,
            n_q_heads_per_layer,
            n_experts_used_per_layer,
            expert_groups: u("expert_group_count").unwrap_or(1).max(1) as usize,
            expert_groups_used: u("expert_group_used_count").unwrap_or(1).max(1) as usize,
        })
    }

    /// Fail fast when loading a GGUF architecture without a verified Desktop Mode forward pass.
    pub fn ensure_supported(&self) -> Result<()> {
        if !is_supported_architecture(&self.arch_raw) {
            if let Some(why) = pending_port_note(&self.arch_raw) {
                anyhow::bail!(
                    "GGUF architecture '{}' is a catalog model whose Desktop Mode port is not implemented yet \
                     (rejected by tllm_wgpu::config::is_supported_architecture): {why}",
                    self.arch_raw
                );
            }
            anyhow::bail!(
                "unsupported Desktop Mode GGUF architecture '{}' (rejected by tllm_wgpu::config::is_supported_architecture). \
                 Supported architectures: llama, mistral, qwen2, qwen3, qwen2moe, qwen3moe, lfm2, lfm2moe, qwen35, qwen35moe, qwen3next, qwen4exp, agnes_moe, agnes_pro, deepseek41, muse-glimmer, ricursive, inkling2, inkling2_loop, nemotron_h, nemotron_h_moe, dory2, mimo2, nemochonk, bailingmoe3, gemma4, minimax-m3, glm5-next, hy_v4_flash.",
                self.arch_raw
            );
        }
        Ok(())
    }

    /// Maximum KV width (`n_kv_heads * head_dim`) over all attention layers.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

#[cfg(test)]
mod pending_port_tests {
    use super::*;

    #[test]
    fn deepseek_and_kimi_archs_are_recognised_but_not_claimed_supported() {
        for arch in ["deepseek4", "kimi-k3", "kimi-k31"] {
            assert!(!is_supported_architecture(arch), "{arch} must stay refused until its forward is verified");
            assert!(pending_port_note(arch).is_some(), "{arch} needs an actionable note");
        }
        assert!(pending_port_note("llama").is_none());
        assert!(pending_port_note("mystery_arch").is_none());
    }

    #[test]
    fn minimax_m3_arch_aliases_and_config_parsing() {
        for arch in ["minimax-m3", "minimax_m3", "minimax_m3_flash", "minimax-m3-flash", "MiniMax-M3"] {
            assert!(is_supported_architecture(arch), "{arch} should be supported");
            assert_eq!(Family::from_arch(arch), Family::MiniMaxM3, "{arch} family");
        }
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-mm3-cfg-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mm3.gguf");
        let a = "minimax-m3";
        let bytes = tllm_gguf::write::Builder::new()
            .kv("general.architecture", Value::String(a.into()))
            .kv(&format!("{a}.block_count"), Value::U32(5))
            .kv(&format!("{a}.nextn_predict_layers"), Value::U32(1))
            .kv(&format!("{a}.embedding_length"), Value::U32(64))
            .kv(&format!("{a}.vocab_size"), Value::U32(32))
            .kv(&format!("{a}.context_length"), Value::U32(8192))
            .kv(&format!("{a}.attention.head_count"), Value::U32(4))
            .kv(
                &format!("{a}.attention.head_count_kv"),
                Value::Array(vec![Value::U32(2), Value::U32(1), Value::U32(2), Value::U32(4), Value::U32(2)]),
            )
            .kv(&format!("{a}.attention.key_length"), Value::U32(16))
            .kv(&format!("{a}.attention.indexer.top_k"), Value::U32(16))
            .kv(&format!("{a}.attention.indexer.block_size"), Value::U32(128))
            .kv(&format!("{a}.rope.dimension_count"), Value::U32(8))
            .kv(&format!("{a}.expert_count"), Value::U32(8))
            .kv(&format!("{a}.expert_used_count"), Value::U32(2))
            .kv(&format!("{a}.expert_weights_norm"), Value::Bool(false))
            .kv(&format!("{a}.expert_weights_scale"), Value::F32(2.0))
            .kv(&format!("{a}.swiglu_limit"), Value::F32(5.5))
            .build();
        std::fs::write(&path, bytes).unwrap();
        let g = Gguf::open(&path).unwrap();
        let cfg = DesktopModelConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.family, Family::MiniMaxM3);
        assert_eq!(cfg.n_layers, 4);
        assert_eq!(cfg.n_kv_heads_per_layer, vec![2, 1, 2, 4]);
        assert_eq!(cfg.max_context, 2048);
        assert_eq!(cfg.rope_kind, RopeKind::Neox);
        assert_eq!(cfg.rope_base, 1_000_000.0);
        assert_eq!(cfg.eps, 1e-6);
        assert_eq!(cfg.moe_gating, MoeGating::Sigmoid);
        assert!(!cfg.moe_norm_weights);
        assert_eq!(cfg.expert_weights_scale, 2.0);
        assert_eq!(cfg.swiglu_clamp, 5.5);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn glm5_arch_aliases_and_config_parsing() {
        for arch in ["glm5-next", "glm5_next", "Glm5-Next"] {
            assert!(is_supported_architecture(arch), "{arch} should be supported");
            assert_eq!(Family::from_arch(arch), Family::Glm5, "{arch} family");
        }
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-glm5-cfg-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = "glm5-next";
        let make = |name: &str, mut b: tllm_gguf::write::Builder| {
            let p = dir.join(name);
            b = b
                .kv("general.architecture", Value::String(a.into()))
                .kv(&format!("{a}.block_count"), Value::U32(5))
                .kv(&format!("{a}.nextn_predict_layers"), Value::U32(1))
                .kv(&format!("{a}.embedding_length"), Value::U32(64))
                .kv(&format!("{a}.vocab_size"), Value::U32(32))
                .kv(&format!("{a}.attention.head_count"), Value::U32(4));
            std::fs::write(&p, b.build()).unwrap();
            let g = Gguf::open(&p).unwrap();
            DesktopModelConfig::from_gguf(&g).unwrap()
        };

        // 1) Explicit `attention.recurrent_layers`, NoPE, sqrt-softplus, groups.
        let cfg1 = make(
            "rec.gguf",
            tllm_gguf::write::Builder::new()
                .kv(
                    &format!("{a}.attention.recurrent_layers"),
                    Value::Array(vec![
                        Value::Bool(true),
                        Value::Bool(false),
                        Value::Bool(true),
                        Value::Bool(false),
                        Value::Bool(true),
                    ]),
                )
                .kv(&format!("{a}.rope.dimension_count"), Value::U32(0))
                .kv(&format!("{a}.expert_count"), Value::U32(288))
                .kv(&format!("{a}.expert_used_count"), Value::U32(8))
                .kv(&format!("{a}.expert_group_count"), Value::U32(8))
                .kv(&format!("{a}.expert_group_used_count"), Value::U32(4))
                .kv(&format!("{a}.expert_gating_func"), Value::U32(4)),
        );
        assert_eq!(cfg1.family, Family::Glm5);
        assert_eq!(cfg1.arch, Arch::Glm5);
        assert_eq!(cfg1.n_layers, 4);
        assert_eq!(cfg1.is_recurrent, vec![true, false, true, false]);
        assert_eq!(cfg1.rope_dim, 0);
        assert_eq!(cfg1.eps, 1e-6);
        assert_eq!(cfg1.rope_base, 1_000_000.0);
        assert_eq!(cfg1.moe_gating, MoeGating::SqrtSoftplus);
        assert_eq!(cfg1.expert_groups, 8);
        assert_eq!(cfg1.expert_groups_used, 4);
        assert!(cfg1.moe_norm_weights);
        assert_eq!(cfg1.expert_weights_scale, 1.0);

        // 2) `attention.head_count_kv` array fallback (`0` = KDA), default sigmoid gating.
        let cfg2 = make(
            "kv.gguf",
            tllm_gguf::write::Builder::new().kv(
                &format!("{a}.attention.head_count_kv"),
                Value::Array(vec![Value::U32(0), Value::U32(0), Value::U32(1), Value::U32(0), Value::U32(1)]),
            ),
        );
        assert_eq!(cfg2.is_recurrent, vec![true, true, false, true]);
        assert_eq!(cfg2.moe_gating, MoeGating::Sigmoid);

        // 3) 3:1 fallback (every 4th layer is MLA).
        let cfg3 = make("fb.gguf", tllm_gguf::write::Builder::new());
        assert_eq!(cfg3.is_recurrent, vec![true, true, true, false]);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hy4_arch_aliases_and_config_parsing() {
        for arch in ["hy_v4_flash", "hy-v4-flash", "HY_V4_FLASH"] {
            assert!(is_supported_architecture(arch), "{arch} should be supported");
            assert_eq!(Family::from_arch(arch), Family::Hy4, "{arch} family");
        }
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-hy4-cfg-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("hy4.gguf");
        let a = "hy_v4_flash";
        let bytes = tllm_gguf::write::Builder::new()
            .kv("general.architecture", Value::String(a.into()))
            .kv(&format!("{a}.block_count"), Value::U32(43))
            .kv(&format!("{a}.nextn_predict_layers"), Value::U32(1))
            .kv(&format!("{a}.embedding_length"), Value::U32(64))
            .kv(&format!("{a}.vocab_size"), Value::U32(32))
            .kv(&format!("{a}.attention.sliding_window"), Value::U32(512))
            .kv(&format!("{a}.attention.head_count"), Value::Array(vec![Value::U32(32); 43]))
            .kv(
                &format!("{a}.attention.indexer.types"),
                Value::Array((0..43).map(|i| Value::Bool(i % 4 == 3)).collect()),
            )
            .kv(&format!("{a}.rope.dimension_count"), Value::U32(64))
            .kv(&format!("{a}.expert_count"), Value::U32(512))
            .kv(&format!("{a}.expert_used_count"), Value::U32(16))
            .kv(&format!("{a}.expert_gating_func"), Value::U32(4))
            .kv(&format!("{a}.expert_weights_norm"), Value::Bool(true))
            .kv(&format!("{a}.expert_weights_scale"), Value::F32(0.0))
            .build();
        std::fs::write(&p, bytes).unwrap();
        let g = Gguf::open(&p).unwrap();
        let cfg = DesktopModelConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.family, Family::Hy4);
        assert_eq!(cfg.arch, Arch::Hy4);
        assert_eq!(cfg.n_layers, 42);
        assert_eq!(cfg.sliding_window, 512);
        assert!(cfg.is_swa[0]);
        assert!(!cfg.is_swa[3]);
        assert_eq!(cfg.rope_kind, RopeKind::Norm);
        assert_eq!(cfg.rope_dim, 64);
        assert_eq!(cfg.moe_gating, MoeGating::SqrtSoftplus);
        assert_eq!(cfg.n_experts, 512);
        assert_eq!(cfg.n_experts_used, 16);
        assert!(cfg.moe_norm_weights);
        assert_eq!(cfg.expert_weights_scale, 0.0);
        std::fs::remove_dir_all(&dir).ok();
    }
}
