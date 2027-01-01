//! Model architecture specs, read from GGUF metadata (or HF config.json for safetensors).
//!
//! Supported families (December 2026):
//! - `nemochonk` — Mistral NemoChonk Nano 95B-A7B and Flash 422B-A24B. Hybrid stack of
//!   gated-delta (linear attention, fixed per-sequence state) layers and a few DSA
//!   sparse-attention layers with a single KV head, a 512-expert MoE (top-10 + 1 shared,
//!   latent experts, sigmoid routing), hyper-connection residuals, squared-ReLU, and a
//!   depth-3 MTP head. Routed experts ship in MXFP4 (native, lossless).
//! - `muse-glimmer` — Meta Muse Glimmer 1.5 30B. Dense, 52 layers, 3:1 sliding-window
//!   (2048) to global attention, GQA with 2 KV heads, QK-norm, gated attention, final
//!   logit softcap 20, plus a vision tower (mmproj) and a dflash draft model.
//! - `ricursive` — Ricursive Ripple-65B Preview. Dense 80-layer thin-and-deep transformer (hidden
//!   5120, 80 Q / 8 KV heads, head_dim 128, FFN 40960): 4:1 sliding-window (1024, NEOX RoPE) to
//!   global-NoPE attention, peri-norm (RMSNorm before *and* after attention and FFN), per-head
//!   QK-norm, sigmoid attention-output gate, value residual (V reads
//!   `lerp(embedding, attn_norm(x), sigmoid(lambda_l))`), clamped SwiGLU (gate <= 20, |up| <= 20),
//!   `sqrt(d)` embedding scale, untied head, and a DFlash2 drafter.
//! - `mistral-contrastive` — Mistral Multimodal Embed 1B (text + vision towers → 1024-d).

use serde::{Deserialize, Serialize};
use tllm_gguf::{Gguf, Value};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Arch {
    NemoChonk,
    MuseGlimmer,
    MistralContrastive,
    /// Google Gemma 4 E2B/E4B (Per-Layer Embeddings + KV sharing + dual head dims).
    Gemma4,
    /// Ricursive Ripple-65B Preview (`ricursive`): dense peri-norm SWA/NoPE-global stack with
    /// gated attention, value residual and clamped SwiGLU. See the module docs.
    Ripple,
    /// Universal Llama/Mistral/Mixtral/Yi/Solar/Granite/Falcon3/SmolLM2/OLMo2 GGUF family
    /// (dense and Mixtral-style MoE).
    Llama,
    /// Alibaba Qwen 2 / 2.5 / 3 (dense and MoE `qwen2moe` / `qwen3moe`).
    Qwen,
    /// Microsoft Phi-2 / Phi-3 / Phi-4 (fused QKV & fused gate+up FFN).
    Phi,
    /// Google Gemma 1 / Gemma 2 / Gemma 3 (sqrt(d) embed scale, sandwich norms, SWA, attn/final softcap).
    Gemma,
    /// Cohere Command-R / Command-R+ / Cohere2.
    CommandR,
    /// BigCode StarCoder2.
    StarCoder2,
    /// DeepSeek-V2 / V3 / R1 (`deepseek2`).
    DeepSeek2,
    /// Inkling-2 / Inkling-2-Mini (`inkling2`, `inkling2_loop`: depth-attention residuals, looped core, relative-bias attention, SiTU-GLU MoE).
    Inkling2,
    /// NVIDIA Nemotron-H hybrids (`nemotron_h`, `nemotron_h_moe`: Nemotron-3-Nano / Nemotron-Labs-Cascade-3):
    /// one block per layer (Mamba-2 SSM, NoPE GQA attention, or sigmoid-routed squared-ReLU MoE).
    NemotronH,
    /// NVIDIA Nemotron-Labs Dory2.0 (`dory2`): looped hybrid of Gated DeltaProduct, NoPE attention and squared-ReLU MLP
    /// sublayers; the recurrent block of layers runs `num_loops` times with per-loop KV caches and states.
    Dory2,
    /// Alibaba Qwen4-35B-A3B (`qwen4exp` GGUF / `qwen4_moe` HF): 3:1 Gated-DeltaNet : QSA sparse-attention hybrid,
    /// 256-expert top-8 MoE + shared expert, `hc_count`=4 hyper-connection residual streams, a 20B-parameter n-gram
    /// PLE hash-embedding table (host-resident lookup) and a one-layer MTP head.
    Qwen4,
    /// Ling-3.2-Air (`bailingmoe3`): Kimi-Delta-Attention layers + absorbed-MLA layers (sigmoid head gate),
    /// group-limited sigmoid MoE + shared expert, optional M-RoPE sections and a NextN head.
    Ling,
    /// DeepSeek-V4.1-Flash (`deepseek41`): 4-stream Sinkhorn hyper-connections, MQA attention (K = V, 512-wide heads) over a
    /// sliding window plus indexer-selected compressed rows with attention sinks, grouped low-rank output projection,
    /// sqrt-softplus MoE with a shared expert and an Engram (n-gram hash table) side file.
    DeepSeek41,
    /// GLM-5.x (`glm5-next`): MLA + KDA hybrid with an attention indexer, 4-stream hyper-connections (Sinkhorn) and
    /// a sigmoid MoE (GLM-5.3-Flash, GLM-5.2, GLM-5.3).
    Glm5,
    /// Tencent Hy4-Flash (`hy_v4_flash`): MLA with sliding-window/indexer layers, hyper-connections, latent MoE and
    /// an n-gram engram PLE table.
    Hy4,
    /// MiniMax-M3 (`minimax-m3`, `minimax_m3`, `minimax_m3_flash`): 60-layer MSA sparse-attention MoE
    /// (3 dense + 57 MoE, 128 routed experts top-4 + 1 shared, 1M context).
    MiniMaxM3,
    /// Xiaomi MiMo-V2.x (`mimo2`): fused QKV with `head_dim_k != head_dim_v`, per-head attention sinks, a
    /// 5:1 sliding-window (128) to global attention pattern with per-layer KV head counts, an attention
    /// output value scale, a dense first layer and 256-expert top-8 sigmoid-routed MoE layers. See
    /// [`crate::mimo2::Mimo2Config`].
    Mimo2,
    /// Alibaba Qwen3.5 / 3.6 / Next hybrids (`qwen35`, `qwen35moe`, `qwen3next`; also Ornith-1.5): 3:1 Gated-DeltaNet :
    /// gated full-attention layers, softmax-routed MoE with a gated shared expert (or dense FFN for `qwen35`).
    Qwen35,
    /// Liquid LFM2 / LFM2.5 (`lfm2`, `lfm2moe`): gated short-convolution layers interleaved with GQA attention
    /// layers; dense FFN in the leading blocks and sigmoid-routed MoE after them.
    Lfm2,
    /// Omni multimodal models (`qwen2_5_omni`, `qwen2_audio`, `minicpmo`, `ultravox`, `phi4mm`, `glm4voice`).
    Omni,
    /// Encoder BERT family (`bert`, `roberta`, `xlm-roberta`, `modernbert`, `deberta`, `nomic-bert`, `bge`, `jina-bert`):
    /// embeddings, cross-encoder reranking, and sequence classification.
    GgufEmbed,
    /// Speech-to-Text / ASR (`whisper`, `moonshine`, `parakeet`, `wav2vec2`, `hubert`, `sensevoice`).
    Whisper,
    /// Text-to-Speech (`kokoro`, `parler_tts`, `orpheus`, `bark`, `outetts`, `vits`, `f5_tts`).
    TtsCodec,
    /// Music Generation (`musicgen`, `ace_step`, `stable_audio`).
    MusicGen,
    /// Video Generation DiT (`wan`, `ltx_video`, `cogvideox`, `hunyuan_video`, `mochi`).
    VideoDit,
    Unknown(String),
}

impl Arch {
    /// Models whose recurrent loop count K is chosen per request (Dory2.0: 1..=4).
    pub fn is_looped(&self) -> bool {
        matches!(self, Arch::Dory2)
    }

    pub fn from_name(s: &str) -> Arch {
        match s.to_ascii_lowercase().as_str() {
            "nemochonk" => Arch::NemoChonk,
            "muse-glimmer" | "muse_glimmer" => Arch::MuseGlimmer,
            "mistral-contrastive" | "mistral_contrastive" | "clipstral" => Arch::MistralContrastive,
            "gemma4" => Arch::Gemma4,
            "ricursive" | "ripple" => Arch::Ripple,
            "gemma" | "gemma2" | "gemma3" => Arch::Gemma,
            "llama" | "llama4" | "mistral" | "mixtral" | "yi" | "solar" | "granite" | "granitemoe" | "falcon3"
            | "internlm2" | "exaone" | "olmo2" | "smollm" | "smollm2" | "arctic" | "baichuan" => Arch::Llama,
            "qwen" | "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "qwen2vl" => Arch::Qwen,
            "phi2" | "phi3" | "phi4" => Arch::Phi,
            "command-r" | "cohere" | "cohere2" => Arch::CommandR,
            "starcoder" | "starcoder2" => Arch::StarCoder2,
            "deepseek" | "deepseek2" => Arch::DeepSeek2,
            "inkling2" | "inkling2_loop" => Arch::Inkling2,
            "nemotron_h" | "nemotron_h_moe" | "nemotron-h" | "nemotronh" => Arch::NemotronH,
            "dory2" | "dory-2" => Arch::Dory2,
            "qwen4exp" | "qwen4" | "qwen4_moe" | "qwen4moe" | "qwen4_exp" | "agnes_moe" | "agnes-moe" | "agnes_pro"
            | "agnes-pro" | "agnes-3.1-flash" | "agnes-3.1-pro" => Arch::Qwen4,
            "bailingmoe3" | "bailing_moe_v3" | "bailing_moe_v3_vl" | "bailingmoe3_vl" => Arch::Ling,
            "deepseek41" | "deepseek4_1" | "deepseek-v4.1" => Arch::DeepSeek41,
            "glm5-next" | "glm5_next" => Arch::Glm5,
            "hy_v4_flash" | "hy-v4-flash" => Arch::Hy4,
            "minimax-m3" | "minimax_m3" | "minimax_m3_flash" | "minimax-m3-flash" => Arch::MiniMaxM3,
            "mimo2" | "mimo_v2" | "mimov2" | "mimo-v2" => Arch::Mimo2,
            "qwen35" | "qwen35moe" | "qwen3next" => Arch::Qwen35,
            "lfm2" | "lfm2moe" => Arch::Lfm2,
            "qwen2_5_omni" | "qwen2_audio" | "qwen2-omni" | "minicpmo" | "minicpm-o" | "ultravox" | "phi4mm"
            | "phi4_multimodal" | "glm4voice" => Arch::Omni,
            "bert" | "nomic-bert" | "nomic-bert-moe" | "jina-bert-v2" | "jina-bert-v3" | "bge" | "bge-m3"
            | "roberta" | "xlm-roberta" | "xlm_roberta" | "modernbert" | "deberta" | "deberta-v2" | "deberta_v2"
            | "electra" | "albert" | "mpnet" | "distilbert" | "camembert" => Arch::GgufEmbed,
            "whisper" | "moonshine" | "parakeet" | "wav2vec2" | "hubert" | "sensevoice" => Arch::Whisper,
            "kokoro" | "parler_tts" | "parler-tts" | "orpheus" | "bark" | "outetts" | "vits" | "mms" | "f5_tts" => {
                Arch::TtsCodec
            }
            "musicgen" | "musicgen_melody" | "ace_step" | "ace-step" | "stable_audio" | "stable-audio" => {
                Arch::MusicGen
            }
            "wan" | "wan2_1" | "wan2.1" | "ltx_video" | "ltx-video" | "cogvideox" | "hunyuan_video" | "hunyuan"
            | "mochi" => Arch::VideoDit,
            _ => Arch::Unknown(s.to_string()),
        }
    }
    pub fn name(&self) -> &str {
        match self {
            Arch::NemoChonk => "nemochonk",
            Arch::MuseGlimmer => "muse-glimmer",
            Arch::MistralContrastive => "mistral-contrastive",
            Arch::Gemma4 => "gemma4",
            Arch::Ripple => "ricursive",
            Arch::Llama => "llama",
            Arch::Qwen => "qwen",
            Arch::Phi => "phi",
            Arch::Gemma => "gemma",
            Arch::CommandR => "command-r",
            Arch::StarCoder2 => "starcoder2",
            Arch::DeepSeek2 => "deepseek2",
            Arch::Inkling2 => "inkling2",
            Arch::NemotronH => "nemotron_h",
            Arch::Dory2 => "dory2",
            Arch::Qwen4 => "qwen4exp",
            Arch::Ling => "bailingmoe3",
            Arch::DeepSeek41 => "deepseek41",
            Arch::Glm5 => "glm5-next",
            Arch::Hy4 => "hy_v4_flash",
            Arch::MiniMaxM3 => "minimax-m3",
            Arch::Mimo2 => "mimo2",
            Arch::Qwen35 => "qwen35",
            Arch::Lfm2 => "lfm2",
            Arch::Omni => "omni",
            Arch::GgufEmbed => "bert",
            Arch::Whisper => "whisper",
            Arch::TtsCodec => "tts",
            Arch::MusicGen => "musicgen",
            Arch::VideoDit => "video-dit",
            Arch::Unknown(s) => s,
        }
    }

    /// True if served by `tllm-cuda::universal::UniversalBackend` (GPU Paged KV + Multi-Bit GGUF).
    pub fn uses_universal_backend(&self) -> bool {
        matches!(
            self,
            Arch::Llama
                | Arch::Qwen
                | Arch::Phi
                | Arch::Gemma
                | Arch::CommandR
                | Arch::StarCoder2
                | Arch::DeepSeek2
                | Arch::Omni
                | Arch::MistralContrastive
                | Arch::GgufEmbed
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Chat,
    Omni,
    Embedding,
    Reranker,
    Classifier,
    Stt,
    Tts,
    Music,
    Video,
}

impl ModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Omni => "omni",
            Self::Embedding => "embedding",
            Self::Reranker => "reranker",
            Self::Classifier => "classifier",
            Self::Stt => "stt",
            Self::Tts => "tts",
            Self::Music => "music",
            Self::Video => "video",
        }
    }

    pub fn from_task_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "chat" | "llm" | "text-generation" => Some(Self::Chat),
            "omni" | "multimodal" | "audio-text-to-text" => Some(Self::Omni),
            "embed" | "embedding" | "embeddings" | "feature-extraction" => Some(Self::Embedding),
            "rerank" | "reranker" => Some(Self::Reranker),
            "classify" | "classifier" | "text-classification" => Some(Self::Classifier),
            "stt" | "asr" | "speech-to-text" | "whisper" => Some(Self::Stt),
            "tts" | "speech" | "text-to-speech" => Some(Self::Tts),
            "music" | "text-to-audio" => Some(Self::Music),
            "video" | "text-to-video" => Some(Self::Video),
            _ => None,
        }
    }

    pub fn is_chat_compatible(self) -> bool {
        matches!(self, Self::Chat | Self::Omni)
    }

    pub fn is_bert_family(self) -> bool {
        matches!(self, Self::Embedding | Self::Reranker | Self::Classifier)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum Mixer {
    /// Softmax attention. `window` = sliding window size; `sparse_topk` = DSA top-k.
    /// `shares_kv` = this layer reuses an earlier layer's KV cache (Gemma 4 deep layers),
    /// so it adds no KV of its own.
    Attention {
        kv_heads: u32,
        head_dim: u32,
        window: Option<u32>,
        sparse_topk: Option<u32>,
        indexer_dim: u32,
        shares_kv: bool,
    },
    /// Gated delta / linear attention: constant per-sequence state, no KV growth.
    Linear { state_bytes: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Ffn {
    None,
    Dense,
    Moe,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Layer {
    pub mixer: Mixer,
    pub ffn: Ffn,
}

#[derive(Debug, Clone, Serialize)]
pub struct MoeSpec {
    pub experts: u32,
    pub used: u32,
    pub shared: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub arch: Arch,
    pub kind: ModelKind,
    pub name: String,
    pub hidden: u32,
    pub vocab: u32,
    pub n_heads: u32,
    pub max_context: u64,
    pub layers: Vec<Layer>,
    pub moe: Option<MoeSpec>,
    pub final_logit_softcap: Option<f32>,
    /// Bytes of all weights as stored.
    pub weight_bytes: u64,
    /// Bytes of routed-expert weights (offloadable tier).
    pub routed_expert_bytes: u64,
    /// Bytes of host-resident tables kept in RAM rather than VRAM (e.g. Qwen4's n-gram PLE table
    /// and host-gathered token embeddings).
    #[serde(default)]
    pub host_table_bytes: u64,
    /// Extra VRAM bytes required after canonical `TLLM-INT8` repack (e.g. `IQ2_XXS -> IQ2P3`
    /// expands ~1.61x so `planner.rs` picks `EP=4` full residency instead of spilling on `2x EP=2`).
    #[serde(default)]
    pub repack_extra_bytes: u64,
    /// Bytes read from memory to produce one token (dense part + active experts).
    pub active_bytes_per_token: u64,
    /// Lowest-precision weight type present, e.g. "Q8_0".
    pub weight_types: Vec<String>,
    pub below_quality_floor: Vec<String>,
}

impl ModelSpec {
    pub fn supported(&self) -> bool {
        !matches!(self.arch, Arch::Unknown(_))
    }

    /// KV cache bytes one sequence of `tokens` needs (attention layers only, sliding
    /// layers capped at their window), plus fixed linear-attention state.
    pub fn seq_cache_bytes(&self, tokens: u64, kv_dtype_bytes: u64) -> u64 {
        self.layers
            .iter()
            .map(|l| match &l.mixer {
                // KV-shared layers reuse an earlier layer's cache: no storage of their own.
                Mixer::Attention { shares_kv: true, .. } => 0,
                Mixer::Attention { kv_heads, head_dim, window, indexer_dim, .. } => {
                    let t = window.map_or(tokens, |w| tokens.min(w as u64));
                    let kv = 2 * *kv_heads as u64 * *head_dim as u64 * kv_dtype_bytes;
                    // DSA indexer keys are stored in fp8 (1 byte/elt).
                    t * (kv + *indexer_dim as u64)
                }
                Mixer::Linear { state_bytes } => *state_bytes,
            })
            .sum()
    }

    /// Marginal KV bytes per extra token for long sequences (sliding layers saturated).
    pub fn kv_bytes_per_token(&self, kv_dtype_bytes: u64) -> u64 {
        self.layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Attention { shares_kv: true, .. } => 0,
                Mixer::Attention { kv_heads, head_dim, window: None, indexer_dim, .. } => {
                    2 * *kv_heads as u64 * *head_dim as u64 * kv_dtype_bytes + *indexer_dim as u64
                }
                _ => 0,
            })
            .sum()
    }

    pub fn n_attention_layers(&self) -> usize {
        self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attention { .. })).count()
    }

    pub fn from_gguf(g: &Gguf) -> anyhow::Result<ModelSpec> {
        let arch_name = g.architecture().unwrap_or("unknown").to_string();
        let arch = Arch::from_name(&arch_name);
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let per_layer = |k: &str, n: usize| -> Vec<u64> {
            match g.arch_key(k) {
                Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
                Some(v) => vec![v.as_u64().unwrap_or(0); n],
                None => vec![0; n],
            }
        };
        let block_count = u("block_count").unwrap_or(0) as usize;
        let nextn = u("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layers = if matches!(arch, Arch::Qwen4 | Arch::Ling | Arch::Glm5 | Arch::Hy4 | Arch::MiniMaxM3) {
            block_count.saturating_sub(nextn)
        } else {
            block_count
        };
        let leading_dense = u("leading_dense_block_count").unwrap_or(0) as usize;
        let hidden = u("embedding_length").unwrap_or(0) as u32;
        let n_heads = match g.arch_key("attention.head_count") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0).unwrap_or(0),
            Some(v) => v.as_u64().unwrap_or(0),
            None => 0,
        } as u32;
        let head_dim = u("attention.key_length").unwrap_or(hidden.checked_div(n_heads).unwrap_or(0) as u64) as u32;
        let kv_heads = per_layer("attention.head_count_kv", n_layers);
        let ff = per_layer("feed_forward_length", n_layers);
        let expert_ff = per_layer("expert_feed_forward_length", n_layers);
        let experts = u("expert_count").unwrap_or(0) as u32;
        let window = u("attention.sliding_window").map(|w| w as u32);
        let swa_pattern: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => vec![],
        };
        let topk = u("attention.indexer.top_k").map(|v| v as u32);
        let indexer_dim = u("attention.indexer.key_length").unwrap_or(0) as u32;
        let indexer_types: Vec<bool> = match g.arch_key("attention.indexer.types") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => vec![],
        };
        // Gemma 4: sliding layers use a smaller head dim than global layers, and the deepest
        // `shared_kv_layers` reuse earlier layers' KV. See docs/GEMMA4.md.
        let head_dim_swa = u("attention.key_length_swa").unwrap_or(head_dim as u64) as u32;
        let own_kv_layers =
            u("attention.shared_kv_layers").map(|shared| n_layers.saturating_sub(shared as usize)).unwrap_or(n_layers);
        // Linear-attention state: heads x state x head_v, fp32, plus a small conv state.
        let ssm_heads = u("ssm.time_step_rank").or(u("ssm.group_count")).unwrap_or(0);
        let ssm_state = u("ssm.state_size").unwrap_or(0);
        let ssm_inner = u("ssm.inner_size").unwrap_or(0);
        let conv = u("ssm.conv_kernel").unwrap_or(4);
        let head_v = ssm_inner.checked_div(ssm_heads).unwrap_or(0);
        let linear_state =
            ssm_heads * ssm_state * head_v * 4 + (conv - 1) * (2 * ssm_heads * ssm_state + ssm_inner) * 2;

        // Mamba-2 (Nemotron-H): f32 SSM state `[inner, d_state]` plus the conv window `[d_conv-1, inner + 2*groups*d_state]`.
        let ssm_groups = u("ssm.group_count").unwrap_or(1);
        let mamba_state = ssm_inner * ssm_state * 4 + (conv - 1) * (ssm_inner + 2 * ssm_groups * ssm_state) * 4;

        // Dory2.0: the recurrent block of the 52 physical layers runs `num_loops` times, and every loop keeps its own
        // KV cache and recurrent state (`per_loop` mode; `last_loop` shares attention KV), so a model spec lists the
        // *virtual* layers: input block, `num_loops` x recurrent block, output block.
        let dory_virtual: Option<Vec<usize>> = (arch == Arch::Dory2).then(|| {
            let (ni, nr, no) = (
                u("input_layer_count").unwrap_or(0) as usize,
                u("recurrent_layer_count").unwrap_or(0) as usize,
                u("output_layer_count").unwrap_or(0) as usize,
            );
            let loops = u("num_loops").unwrap_or(1).max(1) as usize;
            let mut v: Vec<usize> = (0..ni).collect();
            for _ in 0..loops {
                v.extend(ni..ni + nr);
            }
            v.extend(ni + nr..ni + nr + no);
            v
        });
        let dory_pattern: Vec<char> =
            g.arch_key("layer_pattern").and_then(Value::as_str).unwrap_or("").chars().collect();
        let dory_last_loop = dory2_last_loop_kv(g.arch_key("recurrent_kv_cache_mode").and_then(Value::as_str));
        // Gated DeltaProduct state: `nv * dk * dv` f32 plus the conv window `[d_conv-1, m*value + (m+1)*key]`.
        let dory_state = {
            let m = u("ssm.householder_count").unwrap_or(1);
            let dk = ssm_state;
            let dv = ssm_inner.checked_div(ssm_heads).unwrap_or(0);
            ssm_heads * dk * dv * 4 + (conv - 1) * (m * ssm_inner + (m + 1) * ssm_groups * ssm_state) * 4
        };
        // Gated DeltaNet (Qwen3.5 family): f32 `[n_v, dk, dv]` state plus the f32 conv window
        // `[d_conv-1, 2 * n_k * dk + n_v * dv]`.
        let qwen35_interval = u("full_attention_interval").unwrap_or(4).max(1) as usize;
        let qwen35_state = {
            let n_k = u("ssm.group_count").unwrap_or(0);
            let conv_dim = 2 * n_k * ssm_state + ssm_inner;
            ssm_heads * ssm_state * head_v * 4 + (conv - 1) * conv_dim * 4
        };
        // Gated DeltaNet (Qwen4): reads `ssm.group_count`, `ssm.time_step_rank`, `ssm.state_size`,
        // `ssm.conv_kernel` directly (no `ssm.inner_size` required).
        let qwen4_recurrent: Vec<bool> = if arch == Arch::Qwen4 {
            match g.arch_key("attention.recurrent_layers") {
                Some(Value::Array(a)) if a.len() >= n_layers => {
                    a.iter().take(n_layers).map(|v| v.as_bool().unwrap_or(false)).collect()
                }
                _ => (0..n_layers).map(|i| (i + 1) % qwen35_interval != 0).collect(),
            }
        } else {
            vec![]
        };
        let glm5_recurrent: Vec<bool> = if arch == Arch::Glm5 {
            match g.arch_key("attention.recurrent_layers") {
                Some(Value::Array(a)) if a.len() >= n_layers => {
                    a.iter().take(n_layers).map(|v| v.as_bool().unwrap_or(false)).collect()
                }
                _ => vec![],
            }
        } else {
            vec![]
        };
        let qwen4_state = {
            let n_k = u("ssm.group_count").unwrap_or(0);
            let n_v = u("ssm.time_step_rank").unwrap_or(0);
            let dk = u("ssm.state_size").unwrap_or(0);
            let val_dim = n_v * dk;
            let conv_dim = 2 * n_k * dk + val_dim;
            n_v * dk * dk * 4 + conv.saturating_sub(1) * conv_dim * 4
        };
        let qwen4_idx_ratio = if arch == Arch::Qwen4 {
            per_layer("attention.compress_ratios", n_layers).into_iter().find(|&r| r > 0).unwrap_or(4)
        } else {
            4
        };
        // Qwen4 stores raw indexer keys `[cap, idx_dim]` f32 and pooled `[cap/ratio, idx_dim]` f32.
        let qwen4_idx_bytes = indexer_dim * 4 + (indexer_dim * 4) / qwen4_idx_ratio.max(1) as u32;
        // LFM2 gated short conv: f32 history `[l_cache-1, hidden]`.
        let lfm2_state = u("shortconv.l_cache").unwrap_or(3).saturating_sub(1) * hidden as u64 * 4;
        let mut layers = Vec::with_capacity(n_layers);
        if let Some(virt) = &dory_virtual {
            let (ni, nr) =
                (u("input_layer_count").unwrap_or(0) as usize, u("recurrent_layer_count").unwrap_or(0) as usize);
            let loops = u("num_loops").unwrap_or(1).max(1) as usize;
            for (vi, &p) in virt.iter().enumerate() {
                let kind = dory_pattern.get(p).copied().unwrap_or('-');
                let in_loop = vi >= ni && vi < ni + nr * loops;
                let shared_copy = dory_last_loop && kind == '*' && in_loop && vi >= ni + nr;
                let mixer = match kind {
                    'M' => Mixer::Linear { state_bytes: dory_state },
                    '*' => Mixer::Attention {
                        kv_heads: kv_heads.first().copied().unwrap_or(n_heads as u64).max(1) as u32,
                        head_dim,
                        window: None,
                        sparse_topk: None,
                        indexer_dim: 0,
                        shares_kv: shared_copy,
                    },
                    _ => Mixer::Linear { state_bytes: 0 },
                };
                let ffn = if kind == '-' { Ffn::Dense } else { Ffn::None };
                layers.push(Layer { mixer, ffn });
            }
        }
        for i in 0..if dory_virtual.is_some() { 0 } else { n_layers } {
            let is_swa = if !swa_pattern.is_empty() {
                swa_pattern.get(i).copied().unwrap_or(false)
            } else if arch == Arch::Hy4 && !indexer_types.is_empty() {
                window.is_some() && !indexer_types.get(i).copied().unwrap_or(false)
            } else if arch == Arch::Gemma {
                // Gemma 2 alternates sliding/global (even = sliding, odd = global); Gemma 3 is 5:1.
                window.is_some() && (i % 2 == 0)
            } else {
                window.is_some()
            };
            let kv_h = kv_heads.get(i).copied().unwrap_or(0);
            // Nemotron-H: one block per layer. `head_count_kv == 0` marks a non-attention block: a Mamba-2
            // SSM (`feed_forward_length == 0`, fixed state) or an FFN/MoE block (no state, no KV).
            let nemotron_h = arch == Arch::NemotronH;
            // Qwen3.5 / 3.6 / Next: every `full_attention_interval`-th layer is full attention, the rest Gated DeltaNet.
            let qwen35_linear = arch == Arch::Qwen35 && (i + 1) % qwen35_interval != 0;
            // Qwen4: 3:1 Gated DeltaNet : QSA sparse attention, per `attention.recurrent_layers`.
            let qwen4_linear = arch == Arch::Qwen4 && qwen4_recurrent.get(i).copied().unwrap_or(false);
            // LFM2: `head_count_kv == 0` marks a gated short-conv layer.
            let lfm2_conv = arch == Arch::Lfm2 && kv_h == 0;
            // Kimi-Delta-Attention: Ling (`head_count_kv == 0`) and GLM-5 (`recurrent_layers` or `head_count_kv == 0`).
            let kda_linear = match arch {
                Arch::Ling => kv_h == 0,
                Arch::Glm5 => {
                    if !glm5_recurrent.is_empty() {
                        glm5_recurrent.get(i).copied().unwrap_or(false)
                    } else {
                        kv_h == 0
                    }
                }
                _ => false,
            };
            let mixer = if qwen35_linear {
                Mixer::Linear { state_bytes: qwen35_state }
            } else if qwen4_linear {
                Mixer::Linear { state_bytes: qwen4_state }
            } else if lfm2_conv {
                Mixer::Linear { state_bytes: lfm2_state }
            } else if nemotron_h && kv_h == 0 {
                Mixer::Linear { state_bytes: if ff[i] == 0 { mamba_state } else { 0 } }
            } else if arch == Arch::NemoChonk && kv_h == 0 {
                Mixer::Linear { state_bytes: linear_state }
            } else if kda_linear {
                // Kimi-Delta-Attention: per-head `[dk, dv]` f32 state plus the q/k/v causal-conv windows.
                let kd = u("kda.head_dim").unwrap_or(128);
                let ks = u("ssm.conv_kernel").unwrap_or(4).saturating_sub(1);
                Mixer::Linear { state_bytes: n_heads as u64 * kd * kd * 4 + 3 * ks * n_heads as u64 * kd * 4 }
            } else if arch == Arch::DeepSeek41 {
                // MQA with K = V: one raw `head_dim` row per token (the compressed rows are a small fraction).
                Mixer::Attention {
                    kv_heads: 1,
                    head_dim,
                    window: None,
                    sparse_topk: None,
                    indexer_dim: 0,
                    shares_kv: false,
                }
            } else if matches!(arch, Arch::Ling | Arch::Glm5 | Arch::Hy4) {
                // Absorbed MLA: one `[latent | rope]` row (e.g. 576 values) per token shared by all heads.
                let row = u("attention.kv_lora_rank").unwrap_or(512) + u("rope.dimension_count").unwrap_or(64);
                let hy4_swa = arch == Arch::Hy4 && is_swa;
                let has_idx = !hy4_swa
                    && if !indexer_types.is_empty() {
                        indexer_types.get(i).copied().unwrap_or(false)
                    } else {
                        topk.is_some() || indexer_dim > 0
                    };
                Mixer::Attention {
                    kv_heads: 1,
                    head_dim: (row / 2) as u32,
                    window: if is_swa { window } else { None },
                    sparse_topk: if has_idx { topk } else { None },
                    indexer_dim: if has_idx { indexer_dim } else { 0 },
                    shares_kv: false,
                }
            } else {
                let minimax_idx = arch == Arch::MiniMaxM3
                    && if !indexer_types.is_empty() {
                        indexer_types.get(i).copied().unwrap_or(false)
                    } else {
                        topk.is_some() || indexer_dim > 0
                    };
                Mixer::Attention {
                    kv_heads: kv_h.max(n_heads as u64).min(if kv_h > 0 { kv_h } else { n_heads as u64 }).max(1) as u32,
                    head_dim: if arch == Arch::Gemma4 && is_swa { head_dim_swa } else { head_dim },
                    window: if is_swa { window } else { None },
                    sparse_topk: if matches!(arch, Arch::NemoChonk | Arch::Qwen4) || minimax_idx { topk } else { None },
                    indexer_dim: if arch == Arch::NemoChonk || minimax_idx {
                        indexer_dim
                    } else if arch == Arch::Qwen4 {
                        qwen4_idx_bytes
                    } else {
                        0
                    },
                    shares_kv: arch == Arch::Gemma4 && i >= own_kv_layers,
                }
            };
            let ffn = if nemotron_h && (kv_h != 0 || ff[i] == 0) {
                Ffn::None
            } else if i < leading_dense {
                Ffn::Dense
            } else if expert_ff[i] > 0 && experts > 0 {
                Ffn::Moe
            } else if ff[i] > 0 {
                Ffn::Dense
            } else {
                Ffn::None
            };
            layers.push(Layer { mixer, ffn });
        }

        let moe = (experts > 0).then(|| MoeSpec {
            experts,
            used: match g.arch_key("expert_used_count") {
                Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0).unwrap_or(0),
                Some(v) => v.as_u64().unwrap_or(0),
                None => 0,
            } as u32,
            shared: u("expert_shared_count").unwrap_or(0) as u32,
        });

        let has_output_weight = g.has_tensor("output.weight");
        let embd_on_host = matches!(arch, Arch::Qwen4 | Arch::Qwen35) && has_output_weight;
        let engram_on_host = matches!(arch, Arch::Qwen4 | Arch::Hy4 | Arch::DeepSeek41);
        let mut weight_bytes = 0u64;
        let mut routed = 0u64;
        let mut host_table = 0u64;
        let mut repack_extra = 0u64;
        let mut embd = 0u64;
        let mut types = std::collections::BTreeSet::new();
        let mut low = std::collections::BTreeSet::new();
        for t in &g.tensors {
            let b = t.n_bytes() as u64;
            weight_bytes += b;
            let mut is_host = false;
            if t.name.contains("_exps") {
                routed += b;
            } else if (engram_on_host && t.name == "per_layer_token_embd.weight")
                || (embd_on_host && t.name == "token_embd.weight")
            {
                host_table += b;
                is_host = true;
            }
            if !is_host && t.dims.len() >= 2 && t.name.contains("_exps") {
                let rep = crate::w4w8::i8tc_repack_bytes(t.ty, b);
                repack_extra = repack_extra.saturating_add(rep.saturating_sub(b));
            }
            if t.name == "token_embd.weight" {
                embd = b;
            }
            if t.dims.len() >= 2 {
                types.insert(t.ty.name().to_string());
                if !t.ty.meets_quality_floor() {
                    low.insert(t.ty.name().to_string());
                }
            }
        }
        let vocab = u("vocab_size")
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64))
            .unwrap_or(0) as u32;
        let active_experts = moe.as_ref().map_or(0.0, |m| m.used as f64 / m.experts.max(1) as f64);
        let embd_row = if vocab > 0 { embd / vocab as u64 } else { 0 };
        let vram_dense = weight_bytes.saturating_sub(routed).saturating_sub(host_table);
        let active = if embd_on_host {
            vram_dense as f64 + embd_row as f64 + routed as f64 * active_experts
        } else {
            (vram_dense.saturating_sub(embd) + embd_row) as f64 + routed as f64 * active_experts
        };

        let gname = g.get_str("general.name").unwrap_or(&arch_name).to_string();
        let lower_name = gname.to_ascii_lowercase();
        let kind = match arch {
            Arch::MistralContrastive => ModelKind::Embedding,
            Arch::GgufEmbed if lower_name.contains("rerank") => ModelKind::Reranker,
            Arch::GgufEmbed => ModelKind::Embedding,
            Arch::Omni => ModelKind::Omni,
            Arch::Whisper => ModelKind::Stt,
            Arch::TtsCodec => ModelKind::Tts,
            Arch::MusicGen => ModelKind::Music,
            Arch::VideoDit => ModelKind::Video,
            _ if lower_name.contains("omni") => ModelKind::Omni,
            _ if lower_name.contains("outetts") || lower_name.contains("orpheus") => ModelKind::Tts,
            _ if lower_name.contains("wan2") || lower_name.contains("hunyuan") => ModelKind::Video,
            _ => ModelKind::Chat,
        };
        Ok(ModelSpec {
            arch,
            kind,
            name: gname,
            hidden,
            vocab,
            n_heads,
            max_context: u("context_length").unwrap_or(4096),
            layers,
            moe,
            final_logit_softcap: g.arch_key("final_logit_softcapping").and_then(Value::as_f64).map(|v| v as f32),
            weight_bytes,
            routed_expert_bytes: routed,
            host_table_bytes: host_table,
            repack_extra_bytes: repack_extra,
            active_bytes_per_token: active as u64,
            weight_types: types.into_iter().collect(),
            below_quality_floor: low.into_iter().collect(),
        })
    }

    /// Mistral Multimodal Embed 1B from its HF `config.json` (safetensors release).
    pub fn from_contrastive_config(cfg: &serde_json::Value, weight_bytes: u64) -> anyhow::Result<ModelSpec> {
        let g = |k: &str| cfg.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
        anyhow::ensure!(
            cfg.get("model_type").and_then(|v| v.as_str()) == Some("mistral_contrastive"),
            "not a mistral_contrastive config"
        );
        let n = g("text_num_hidden_layers") as usize;
        let heads = g("text_num_attention_heads") as u32;
        let layer = Layer {
            mixer: Mixer::Attention {
                kv_heads: heads,
                head_dim: g("text_head_dim") as u32,
                window: None,
                sparse_topk: None,
                indexer_dim: 0,
                shares_kv: false,
            },
            ffn: Ffn::Dense,
        };
        Ok(ModelSpec {
            arch: Arch::MistralContrastive,
            kind: ModelKind::Embedding,
            name: "Mistral-Multimodal-Embed-1B".into(),
            hidden: g("text_dim") as u32,
            vocab: g("text_vocab_size") as u32,
            n_heads: heads,
            max_context: 8192,
            layers: vec![layer; n],
            moe: None,
            final_logit_softcap: None,
            weight_bytes,
            routed_expert_bytes: 0,
            host_table_bytes: 0,
            repack_extra_bytes: 0,
            active_bytes_per_token: weight_bytes,
            weight_types: vec!["BF16".into()],
            below_quality_floor: vec![],
        })
    }

    /// Build a [`ModelSpec`] from a pulled non-GGUF Hugging Face directory (or weight file inside it)
    /// containing `config.json` / `model_index.json` + `.safetensors` / `.onnx` / `.bin` weights.
    /// Recognizes STT (Whisper/Parakeet/Moonshine), TTS (Kokoro/Parler/Orpheus/Bark), Music (MusicGen/ACE-Step/StableAudio),
    /// Video (Wan2.1/LTX-Video/CogVideoX/HunyuanVideo), Omni (Qwen2.5-Omni/MiniCPM-o/Ultravox/Phi-4-MM), and
    /// BERT/RoBERTa/ModernBERT/DeBERTa/BGE Embeddings, Rerankers, and Classifiers!
    pub fn from_hf_dir(path: &std::path::Path, task_override: Option<&str>) -> anyhow::Result<ModelSpec> {
        let dir = if path.is_file() { path.parent().unwrap_or(path) } else { path };
        let weight_bytes = sum_dir_weights(dir);
        let dir_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|&s| s != "main")
            .or_else(|| dir.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()))
            .unwrap_or("hf-model")
            .to_string();

        let cfg: serde_json::Value = if dir.join("config.json").is_file() {
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?).unwrap_or_default()
        } else if dir.join("model_index.json").is_file() {
            serde_json::from_slice(&std::fs::read(dir.join("model_index.json"))?).unwrap_or_default()
        } else {
            serde_json::Value::Object(Default::default())
        };

        if cfg.get("model_type").and_then(|v| v.as_str()) == Some("mistral_contrastive") {
            return Self::from_contrastive_config(&cfg, weight_bytes);
        }

        let model_type = cfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| cfg.get("_class_name").and_then(|v| v.as_str()))
            .unwrap_or("")
            .to_ascii_lowercase();
        let archs_arr: Vec<String> = cfg
            .get("architectures")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_ascii_lowercase)).collect())
            .unwrap_or_default();
        let lower_hint = format!("{model_type} {} {}", archs_arr.join(" "), dir_name.to_ascii_lowercase());

        let (arch, mut kind) = if lower_hint.contains("whisper")
            || lower_hint.contains("moonshine")
            || lower_hint.contains("parakeet")
            || lower_hint.contains("wav2vec2")
            || lower_hint.contains("hubert")
        {
            (Arch::Whisper, ModelKind::Stt)
        } else if lower_hint.contains("kokoro")
            || lower_hint.contains("parler")
            || lower_hint.contains("orpheus")
            || lower_hint.contains("bark")
            || lower_hint.contains("vits")
            || lower_hint.contains("outetts")
        {
            (Arch::TtsCodec, ModelKind::Tts)
        } else if lower_hint.contains("musicgen")
            || lower_hint.contains("ace_step")
            || lower_hint.contains("ace-step")
            || lower_hint.contains("stable_audio")
            || lower_hint.contains("stable-audio")
        {
            (Arch::MusicGen, ModelKind::Music)
        } else if lower_hint.contains("wan")
            || lower_hint.contains("ltx")
            || lower_hint.contains("cogvideo")
            || lower_hint.contains("hunyuan")
            || lower_hint.contains("video")
        {
            (Arch::VideoDit, ModelKind::Video)
        } else if lower_hint.contains("omni")
            || lower_hint.contains("qwen2_audio")
            || lower_hint.contains("ultravox")
            || lower_hint.contains("minicpmo")
            || lower_hint.contains("phi4mm")
            || lower_hint.contains("multimodal")
        {
            (Arch::Omni, ModelKind::Omni)
        } else if lower_hint.contains("bert")
            || lower_hint.contains("roberta")
            || lower_hint.contains("mpnet")
            || lower_hint.contains("electra")
            || lower_hint.contains("bge")
            || lower_hint.contains("e5")
        {
            let is_seq_cls = archs_arr.iter().any(|a| a.contains("sequenceclassification"));
            let has_id2label = cfg.get("id2label").and_then(|v| v.as_object()).is_some_and(|m| m.len() > 1);
            let k = if lower_hint.contains("rerank") {
                ModelKind::Reranker
            } else if is_seq_cls && has_id2label {
                ModelKind::Classifier
            } else {
                ModelKind::Embedding
            };
            (Arch::GgufEmbed, k)
        } else {
            let a = Arch::from_name(&model_type);
            let a = if matches!(a, Arch::Unknown(_)) { Arch::Llama } else { a };
            (a, ModelKind::Chat)
        };

        if let Some(ov) = task_override.and_then(ModelKind::from_task_str) {
            kind = ov;
        }

        let tc = cfg.get("text_config").unwrap_or(&cfg);
        let u = |k: &str| tc.get(k).or_else(|| cfg.get(k)).and_then(|v| v.as_u64());
        let hidden = u("hidden_size").or_else(|| u("d_model")).unwrap_or(1024) as u32;
        let n_layers = u("num_hidden_layers").or_else(|| u("encoder_layers")).unwrap_or(12) as usize;
        let n_heads = u("num_attention_heads").or_else(|| u("encoder_attention_heads")).unwrap_or(16) as u32;
        let kv_heads = u("num_key_value_heads").unwrap_or(n_heads as u64) as u32;
        let head_dim = u("head_dim").unwrap_or_else(|| hidden.checked_div(n_heads.max(1)).unwrap_or(64) as u64) as u32;
        let vocab = u("vocab_size").unwrap_or(32000) as u32;
        let max_context = u("max_position_embeddings")
            .or_else(|| u("model_max_length"))
            .or_else(|| u("max_source_positions"))
            .unwrap_or(8192);

        let layer = Layer {
            mixer: Mixer::Attention {
                kv_heads: kv_heads.max(1),
                head_dim: head_dim.max(1),
                window: None,
                sparse_topk: None,
                indexer_dim: 0,
                shares_kv: false,
            },
            ffn: Ffn::Dense,
        };

        Ok(ModelSpec {
            arch,
            kind,
            name: dir_name,
            hidden,
            vocab,
            n_heads,
            max_context,
            layers: vec![layer; n_layers],
            moe: None,
            final_logit_softcap: None,
            weight_bytes,
            routed_expert_bytes: 0,
            host_table_bytes: 0,
            repack_extra_bytes: 0,
            active_bytes_per_token: weight_bytes,
            weight_types: vec!["SAFETENSORS".into()],
            below_quality_floor: vec![],
        })
    }
}

fn sum_dir_weights(dir: &std::path::Path) -> u64 {
    let mut total = 0u64;
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            total += sum_dir_weights(&p);
        } else if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
            if matches!(ext.to_ascii_lowercase().as_str(), "safetensors" | "onnx" | "onnx_data" | "bin" | "gguf") {
                total += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    total
}

/// Dory2 `recurrent_kv_cache_mode`: `true` for `last_loop` (one KV cache per recurrent attention layer, each loop
/// overwrites the previous loop's entries), `false` for `per_loop` (the model default). `TLLM_DORY_KV_MODE`
/// (`per_loop` | `last_loop`) overrides the GGUF / config value; anything else is ignored.
pub fn dory2_last_loop_kv(model_value: Option<&str>) -> bool {
    match std::env::var("TLLM_DORY_KV_MODE").ok().as_deref().map(str::trim) {
        Some("last_loop") => true,
        Some("per_loop") => false,
        _ => model_value == Some("last_loop"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tllm_gguf::{write::Builder, GgmlType};

    fn nano_like() -> Gguf {
        let n = 4;
        let arr = |v: Vec<i32>| Value::Array(v.into_iter().map(Value::I32).collect());
        let bytes = Builder::new()
            .kv("general.architecture", Value::String("nemochonk".into()))
            .kv("nemochonk.block_count", Value::U32(n))
            .kv("nemochonk.embedding_length", Value::U32(64))
            .kv("nemochonk.attention.head_count", Value::U32(4))
            .kv("nemochonk.attention.key_length", Value::U32(256))
            .kv("nemochonk.attention.head_count_kv", arr(vec![0, 0, 0, 1]))
            .kv("nemochonk.feed_forward_length", arr(vec![128, 128, 0, 0]))
            .kv("nemochonk.expert_feed_forward_length", arr(vec![0, 0, 0, 32]))
            .kv("nemochonk.expert_count", Value::U32(512))
            .kv("nemochonk.expert_used_count", Value::U32(10))
            .kv("nemochonk.expert_shared_count", Value::U32(1))
            .kv("nemochonk.attention.indexer.top_k", Value::U32(2048))
            .kv("nemochonk.attention.indexer.key_length", Value::U32(128))
            .kv("nemochonk.ssm.state_size", Value::U32(128))
            .kv("nemochonk.ssm.inner_size", Value::U32(1536))
            .kv("nemochonk.ssm.time_step_rank", Value::U32(24))
            .kv("nemochonk.vocab_size", Value::U32(16))
            .tensor("token_embd.weight", &[64, 16], GgmlType::BF16, vec![0; 64 * 16 * 2])
            .tensor("blk.3.ffn_up_exps.weight", &[64, 32, 512], GgmlType::MXFP4, vec![0; 64 * 32 * 512 / 32 * 17])
            .tensor("blk.0.ffn_up.weight", &[64, 128], GgmlType::BF16, vec![0; 64 * 128 * 2])
            .build();
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-arch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("n.gguf");
        std::fs::write(&p, bytes).unwrap();
        Gguf::open(&p).unwrap()
    }

    fn gemma4_like() -> Gguf {
        // 6 layers, 4:1 sliding/global pattern (global at il=4), shared_kv_layers=1 (only il=5 reuses KV).
        let n = 6u32;
        let arr = |v: Vec<i32>| Value::Array(v.into_iter().map(Value::I32).collect());
        let bytes = Builder::new()
            .kv("general.architecture", Value::String("gemma4".into()))
            .kv("gemma4.block_count", Value::U32(n))
            .kv("gemma4.embedding_length", Value::U32(1536))
            .kv("gemma4.embedding_length_per_layer_input", Value::U32(256))
            .kv("gemma4.attention.head_count", Value::U32(8))
            .kv("gemma4.attention.head_count_kv", arr(vec![1; 6]))
            .kv("gemma4.attention.key_length", Value::U32(512))
            .kv("gemma4.attention.key_length_swa", Value::U32(256))
            .kv("gemma4.attention.sliding_window", Value::U32(512))
            .kv("gemma4.attention.sliding_window_pattern", arr(vec![1, 1, 1, 1, 0, 1]))
            .kv("gemma4.attention.shared_kv_layers", Value::U32(1))
            .kv("gemma4.feed_forward_length", arr(vec![6144; 6]))
            .kv("gemma4.final_logit_softcapping", Value::F32(30.0))
            .kv("gemma4.vocab_size", Value::U32(32))
            .tensor("token_embd.weight", &[1536, 32], GgmlType::Q8_0, vec![0; 1536 * 32 / 32 * 34])
            .build();
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-arch-g4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("g.gguf");
        std::fs::write(&p, bytes).unwrap();
        Gguf::open(&p).unwrap()
    }

    fn ripple_like() -> Gguf {
        // 10 layers, 4:1 sliding/global (global at il=4, 9), GQA 8 KV heads, dense FFN.
        let n = 10u32;
        let pat: Vec<Value> = (0..n).map(|i| Value::Bool(i % 5 != 4)).collect();
        let bytes = Builder::new()
            .kv("general.architecture", Value::String("ricursive".into()))
            .kv("ricursive.block_count", Value::U32(n))
            .kv("ricursive.context_length", Value::U32(2_097_152))
            .kv("ricursive.embedding_length", Value::U32(5120))
            .kv("ricursive.attention.head_count", Value::U32(80))
            .kv("ricursive.attention.head_count_kv", Value::U32(8))
            .kv("ricursive.attention.key_length", Value::U32(128))
            .kv("ricursive.attention.sliding_window", Value::U32(1024))
            .kv("ricursive.attention.sliding_window_pattern", Value::Array(pat))
            .kv("ricursive.feed_forward_length", Value::U32(40960))
            .kv("ricursive.vocab_size", Value::U32(32))
            .tensor("token_embd.weight", &[5120, 32], GgmlType::Q8_0, vec![0; 5120 * 32 / 32 * 34])
            .build();
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-arch-ripple-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("r.gguf");
        std::fs::write(&p, bytes).unwrap();
        Gguf::open(&p).unwrap()
    }

    #[test]
    fn ripple_detection_and_hybrid_cache() {
        assert_eq!(Arch::from_name("ricursive"), Arch::Ripple);
        assert_eq!(Arch::from_name("Ripple"), Arch::Ripple);
        assert!(!Arch::Ripple.uses_universal_backend());
        let s = ModelSpec::from_gguf(&ripple_like()).unwrap();
        assert_eq!(s.arch, Arch::Ripple);
        assert_eq!(s.kind, ModelKind::Chat);
        assert!(s.supported());
        assert_eq!(s.n_attention_layers(), 10);
        for (i, l) in s.layers.iter().enumerate() {
            assert_eq!(l.ffn, Ffn::Dense);
            match l.mixer {
                Mixer::Attention { kv_heads, head_dim, window, .. } => {
                    assert_eq!((kv_heads, head_dim), (8, 128));
                    assert_eq!(window, if i % 5 == 4 { None } else { Some(1024) }, "layer {i}");
                }
                _ => panic!("expected attention"),
            }
        }
        // Only the 2 global layers grow with context: 2 * (2 * 8 heads * 128 * 2 B).
        assert_eq!(s.kv_bytes_per_token(2), 2 * 2 * 8 * 128 * 2);
        // 1M tokens: 8 SWA layers cap at the window, 2 global layers grow.
        let long = s.seq_cache_bytes(1_000_000, 2);
        let per_tok = 2 * 8 * 128 * 2u64;
        assert_eq!(long, 8 * 1024 * per_tok + 2 * 1_000_000 * per_tok);
    }

    #[test]
    fn gemma4_detection_heads_and_kv_sharing() {
        let s = ModelSpec::from_gguf(&gemma4_like()).unwrap();
        assert_eq!(s.arch, Arch::Gemma4);
        assert!(s.supported());
        assert_eq!(s.kind, ModelKind::Chat);
        assert_eq!(s.final_logit_softcap, Some(30.0));
        // Sliding layers get head_dim 256 + a window; the global layer (il=4) gets 512, no window.
        match s.layers[0].mixer {
            Mixer::Attention { head_dim, window, shares_kv, .. } => {
                assert_eq!(head_dim, 256);
                assert_eq!(window, Some(512));
                assert!(!shares_kv);
            }
            _ => panic!("expected attention"),
        }
        match s.layers[4].mixer {
            Mixer::Attention { head_dim, window, shares_kv, .. } => {
                assert_eq!(head_dim, 512);
                assert_eq!(window, None);
                assert!(!shares_kv);
            }
            _ => panic!("expected attention"),
        }
        // shared_kv_layers=1 -> only the last layer (il=5) reuses KV and adds no cache.
        assert!(matches!(s.layers[5].mixer, Mixer::Attention { shares_kv: true, .. }));
        assert!(matches!(s.layers[4].mixer, Mixer::Attention { shares_kv: false, .. }));
        // Only layers 0..5 (own KV) count toward the cache; il 5 is free.
        let own: u64 = (0..5)
            .map(|i| match s.layers[i].mixer {
                Mixer::Attention { kv_heads, head_dim, window, .. } => {
                    let t = window.map_or(100, |w| 100u64.min(w as u64));
                    t * 2 * kv_heads as u64 * head_dim as u64 * 2
                }
                _ => 0,
            })
            .sum();
        assert_eq!(s.seq_cache_bytes(100, 2), own);
    }

    #[test]
    fn nemochonk_layers_and_cache() {
        let s = ModelSpec::from_gguf(&nano_like()).unwrap();
        assert_eq!(s.arch, Arch::NemoChonk);
        assert_eq!(s.n_attention_layers(), 1);
        assert!(matches!(s.layers[0].mixer, Mixer::Linear { .. }));
        assert_eq!(s.layers[3].ffn, Ffn::Moe);
        assert_eq!(s.layers[0].ffn, Ffn::Dense);
        assert_eq!(s.layers[2].ffn, Ffn::None);
        // 1 attention layer: K+V (1 head x 256 x 2B x 2) + 128 B fp8 indexer key.
        assert_eq!(s.kv_bytes_per_token(2), 1024 + 128);
        assert!(s.below_quality_floor.is_empty(), "MXFP4 + BF16 meet the floor");
        assert!(s.active_bytes_per_token < s.weight_bytes);
    }

    #[test]
    fn universal_llama_qwen_phi_and_embed_detection() {
        for (arch_str, expected, kind) in [
            ("llama", Arch::Llama, ModelKind::Chat),
            ("qwen3moe", Arch::Qwen, ModelKind::Chat),
            ("qwen4exp", Arch::Qwen4, ModelKind::Chat),
            ("mimo2", Arch::Mimo2, ModelKind::Chat),
            ("phi3", Arch::Phi, ModelKind::Chat),
            ("gemma2", Arch::Gemma, ModelKind::Chat),
            ("nomic-bert", Arch::GgufEmbed, ModelKind::Embedding),
        ] {
            let bytes = Builder::new()
                .kv("general.architecture", Value::String(arch_str.into()))
                .kv(&format!("{arch_str}.block_count"), Value::U32(2))
                .kv(&format!("{arch_str}.embedding_length"), Value::U32(64))
                .kv(&format!("{arch_str}.attention.head_count"), Value::U32(4))
                .kv(&format!("{arch_str}.feed_forward_length"), Value::U32(128))
                .kv(&format!("{arch_str}.vocab_size"), Value::U32(32))
                .tensor("token_embd.weight", &[64, 32], GgmlType::Q4K, vec![0; GgmlType::Q4K.bytes_for(64 * 32)])
                .build();
            // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
            let dir = std::env::temp_dir().join(format!("tllm-univ-{arch_str}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let p = dir.join("u.gguf");
            std::fs::write(&p, bytes).unwrap();
            let g = Gguf::open(&p).unwrap();
            let spec = ModelSpec::from_gguf(&g).unwrap();
            assert_eq!(spec.arch, expected);
            assert_eq!(spec.kind, kind);
            assert!(spec.supported());
            assert!(spec.below_quality_floor.is_empty());
        }
    }

    fn spec_from(b: Builder) -> ModelSpec {
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir =
            std::env::temp_dir().join(format!("tllm-hyb-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("h.gguf");
        std::fs::write(&p, b.build()).unwrap();
        ModelSpec::from_gguf(&Gguf::open(&p).unwrap()).unwrap()
    }

    #[test]
    fn qwen4_host_tables_and_hybrid_layers() {
        let a = "qwen4exp";
        let n_layers = 8usize;
        let n_blocks = n_layers + 1; // +1 MTP/nextn block
        let rec: Vec<Value> = (0..n_blocks).map(|i| Value::Bool(i < n_layers && (i + 1) % 4 != 0)).collect();
        let ratios: Vec<Value> =
            (0..n_blocks).map(|i| Value::U32(if i < n_layers && (i + 1) % 4 == 0 { 4 } else { 0 })).collect();
        let s = spec_from(
            Builder::new()
                .kv("general.architecture", Value::String(a.into()))
                .kv(&format!("{a}.block_count"), Value::U32(n_blocks as u32))
                .kv(&format!("{a}.nextn_predict_layers"), Value::U32(1))
                .kv(&format!("{a}.embedding_length"), Value::U32(256))
                .kv(&format!("{a}.attention.head_count"), Value::U32(16))
                .kv(&format!("{a}.attention.head_count_kv"), Value::U32(2))
                .kv(&format!("{a}.attention.key_length"), Value::U32(256))
                .kv(&format!("{a}.attention.indexer.key_length"), Value::U32(128))
                .kv(&format!("{a}.attention.indexer.top_k"), Value::U32(2048))
                .kv(&format!("{a}.attention.compress_ratios"), Value::Array(ratios))
                .kv(&format!("{a}.attention.recurrent_layers"), Value::Array(rec))
                .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(512))
                .kv(&format!("{a}.expert_count"), Value::U32(256))
                .kv(&format!("{a}.expert_used_count"), Value::U32(8))
                .kv(&format!("{a}.ssm.conv_kernel"), Value::U32(4))
                .kv(&format!("{a}.ssm.state_size"), Value::U32(128))
                .kv(&format!("{a}.ssm.group_count"), Value::U32(16))
                .kv(&format!("{a}.ssm.time_step_rank"), Value::U32(32))
                .kv(&format!("{a}.vocab_size"), Value::U32(64))
                .tensor("token_embd.weight", &[256, 64], GgmlType::BF16, vec![0; 256 * 64 * 2])
                .tensor("output.weight", &[256, 64], GgmlType::Q8_0, vec![0; 256 * 64 / 32 * 34])
                .tensor("per_layer_token_embd.weight", &[128, 1024], GgmlType::BF16, vec![0; 128 * 1024 * 2])
                .tensor(
                    "blk.0.ffn_gate_exps.weight",
                    &[256, 512, 256],
                    GgmlType::Q4K,
                    vec![0; GgmlType::Q4K.bytes_for(256 * 512 * 256)],
                ),
        );
        assert_eq!(s.arch, Arch::Qwen4);
        assert_eq!(s.layers.len(), n_layers, "nextn block excluded from layers");
        assert_eq!(s.n_attention_layers(), 2, "3:1 GDN:QSA over 8 layers");
        for (i, l) in s.layers.iter().enumerate() {
            assert_eq!(l.ffn, Ffn::Moe);
            assert_eq!(matches!(l.mixer, Mixer::Attention { .. }), (i + 1) % 4 == 0, "layer {i}");
        }
        // GDN state works even without ssm.inner_size.
        let want_state = 32 * 128 * 128 * 4 + 3 * (2 * 16 * 128 + 32 * 128) * 4;
        assert!(matches!(s.layers[0].mixer, Mixer::Linear { state_bytes } if state_bytes == want_state));
        // 2 QSA attention layers: K+V (2*2*256*2 = 2048) + raw+pooled indexer (128*4 + 128 = 640).
        assert_eq!(s.kv_bytes_per_token(2), 2 * (2048 + 640));
        // Both per_layer_token_embd and untied token_embd stay on host.
        assert_eq!(s.host_table_bytes, (128 * 1024 * 2 + 256 * 64 * 2) as u64);
        assert!(s.routed_expert_bytes > 0);
        // active_bytes_per_token excludes the host PLE table.
        assert!(s.active_bytes_per_token < s.weight_bytes - s.host_table_bytes);
    }

    #[test]
    fn qwen35_family_maps_and_has_hybrid_layers() {
        for n in ["qwen35", "qwen35moe", "qwen3next"] {
            assert_eq!(Arch::from_name(n), Arch::Qwen35);
        }
        assert!(!Arch::Qwen35.uses_universal_backend());
        let a = "qwen35moe";
        let s = spec_from(
            Builder::new()
                .kv("general.architecture", Value::String(a.into()))
                .kv(&format!("{a}.block_count"), Value::U32(8))
                .kv(&format!("{a}.embedding_length"), Value::U32(2048))
                .kv(&format!("{a}.attention.head_count"), Value::U32(16))
                .kv(&format!("{a}.attention.head_count_kv"), Value::U32(2))
                .kv(&format!("{a}.attention.key_length"), Value::U32(256))
                .kv(&format!("{a}.full_attention_interval"), Value::U32(4))
                .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(512))
                .kv(&format!("{a}.expert_count"), Value::U32(256))
                .kv(&format!("{a}.expert_used_count"), Value::U32(8))
                .kv(&format!("{a}.ssm.conv_kernel"), Value::U32(4))
                .kv(&format!("{a}.ssm.state_size"), Value::U32(128))
                .kv(&format!("{a}.ssm.group_count"), Value::U32(16))
                .kv(&format!("{a}.ssm.time_step_rank"), Value::U32(32))
                .kv(&format!("{a}.ssm.inner_size"), Value::U32(4096))
                .kv(&format!("{a}.vocab_size"), Value::U32(16))
                .tensor("token_embd.weight", &[64, 16], GgmlType::BF16, vec![0; 64 * 16 * 2]),
        );
        assert_eq!(s.arch, Arch::Qwen35);
        assert_eq!(s.n_attention_layers(), 2);
        assert!(s.supported());
        for (i, l) in s.layers.iter().enumerate() {
            assert_eq!(l.ffn, Ffn::Moe);
            assert_eq!(matches!(l.mixer, Mixer::Attention { .. }), (i + 1) % 4 == 0, "layer {i}");
        }
        // 32 value heads x 128 x 128 f32 + (4-1) x (2*16*128 + 4096) f32 conv window.
        let want = 32 * 128 * 128 * 4 + 3 * (2 * 16 * 128 + 4096) * 4;
        assert!(matches!(s.layers[0].mixer, Mixer::Linear { state_bytes } if state_bytes == want));
        // Only the 2 attention layers hold KV: 2 layers x K+V x 2 heads x 256 x 2 B.
        assert_eq!(s.kv_bytes_per_token(2), 2 * 2 * 2 * 256 * 2);
    }

    #[test]
    fn lfm2_family_maps_and_conv_layers_are_linear() {
        assert_eq!(Arch::from_name("lfm2moe"), Arch::Lfm2);
        assert_eq!(Arch::from_name("lfm2"), Arch::Lfm2);
        let a = "lfm2moe";
        let arr = |v: Vec<u32>| Value::Array(v.into_iter().map(Value::U32).collect());
        let s = spec_from(
            Builder::new()
                .kv("general.architecture", Value::String(a.into()))
                .kv(&format!("{a}.block_count"), Value::U32(4))
                .kv(&format!("{a}.embedding_length"), Value::U32(2048))
                .kv(&format!("{a}.attention.head_count"), arr(vec![32, 32, 32, 32]))
                .kv(&format!("{a}.attention.head_count_kv"), arr(vec![0, 0, 8, 0]))
                .kv(&format!("{a}.feed_forward_length"), Value::U32(7168))
                .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(1792))
                .kv(&format!("{a}.expert_count"), Value::U32(32))
                .kv(&format!("{a}.expert_used_count"), Value::U32(4))
                .kv(&format!("{a}.shortconv.l_cache"), Value::U32(3))
                .kv(&format!("{a}.vocab_size"), Value::U32(16))
                .tensor("token_embd.weight", &[64, 16], GgmlType::BF16, vec![0; 64 * 16 * 2]),
        );
        assert_eq!(s.arch, Arch::Lfm2);
        assert_eq!(s.n_attention_layers(), 1);
        assert!(matches!(s.layers[0].mixer, Mixer::Linear { state_bytes } if state_bytes == 2 * 2048 * 4));
        assert!(matches!(s.layers[2].mixer, Mixer::Attention { kv_heads: 8, .. }));
    }

    #[test]
    fn minimax_m3_detection_msa_indexer_and_moe() {
        for n in ["minimax-m3", "minimax_m3", "minimax_m3_flash", "minimax-m3-flash"] {
            assert_eq!(Arch::from_name(n), Arch::MiniMaxM3, "{n}");
        }
        assert_eq!(Arch::MiniMaxM3.name(), "minimax-m3");
        assert!(!Arch::MiniMaxM3.uses_universal_backend());
        let a = "minimax-m3";
        let n_layers = 60usize;
        let idx_types: Vec<Value> = (0..n_layers).map(|_| Value::Bool(true)).collect();
        let s = spec_from(
            Builder::new()
                .kv("general.architecture", Value::String(a.into()))
                .kv(&format!("{a}.block_count"), Value::U32(n_layers as u32))
                .kv(&format!("{a}.context_length"), Value::U32(1_048_576))
                .kv(&format!("{a}.embedding_length"), Value::U32(4096))
                .kv(&format!("{a}.attention.head_count"), Value::U32(64))
                .kv(&format!("{a}.attention.head_count_kv"), Value::U32(8))
                .kv(&format!("{a}.attention.key_length"), Value::U32(128))
                .kv(&format!("{a}.attention.indexer.top_k"), Value::U32(2048))
                .kv(&format!("{a}.attention.indexer.key_length"), Value::U32(128))
                .kv(&format!("{a}.attention.indexer.types"), Value::Array(idx_types))
                .kv(&format!("{a}.leading_dense_block_count"), Value::U32(3))
                .kv(&format!("{a}.feed_forward_length"), Value::U32(16384))
                .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(2048))
                .kv(&format!("{a}.expert_count"), Value::U32(128))
                .kv(&format!("{a}.expert_used_count"), Value::U32(4))
                .kv(&format!("{a}.expert_shared_count"), Value::U32(1))
                .kv(&format!("{a}.vocab_size"), Value::U32(64))
                .tensor("token_embd.weight", &[64, 64], GgmlType::BF16, vec![0; 64 * 64 * 2])
                .tensor(
                    "blk.3.ffn_gate_exps.weight",
                    &[64, 64, 128],
                    GgmlType::Q4K,
                    vec![0; GgmlType::Q4K.bytes_for(64 * 64 * 128)],
                ),
        );
        assert_eq!(s.arch, Arch::MiniMaxM3);
        assert!(s.supported());
        assert_eq!(s.max_context, 1_048_576);
        assert_eq!(s.layers.len(), 60);
        assert_eq!(s.n_attention_layers(), 60);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Dense).count(), 3);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Moe).count(), 57);
        assert!(matches!(s.layers[0].mixer, Mixer::Attention { sparse_topk: Some(2048), indexer_dim: 128, .. }));
        let moe = s.moe.as_ref().unwrap();
        assert_eq!((moe.experts, moe.used, moe.shared), (128, 4, 1));
        assert!(s.routed_expert_bytes > 0);
        // 60 MSA layers: K+V (2*8*128*2 = 4096) + 128B fp8 indexer key per token.
        assert_eq!(s.kv_bytes_per_token(2), 60 * (2 * 8 * 128 * 2 + 128));
    }

    #[test]
    fn glm5_detection_kda_dsa_mla_and_mtp() {
        for n in ["glm5-next", "glm5_next"] {
            assert_eq!(Arch::from_name(n), Arch::Glm5, "{n}");
        }
        assert_eq!(Arch::Glm5.name(), "glm5-next");
        let a = "glm5-next";
        let n_layers = 45usize;
        let n_blocks = n_layers + 1; // +1 MTP/nextn block
        let kv_per_layer: Vec<Value> =
            (0..n_blocks).map(|i| Value::U32(if i < n_layers && (i + 1) % 4 == 0 { 1 } else { 0 })).collect();
        // 45 / 4 = 11 DSA sparse MLA layers (indices 3, 7, ..., 43), 34 KDA linear layers.
        let s = spec_from(
            Builder::new()
                .kv("general.architecture", Value::String(a.into()))
                .kv(&format!("{a}.block_count"), Value::U32(n_blocks as u32))
                .kv(&format!("{a}.nextn_predict_layers"), Value::U32(1))
                .kv(&format!("{a}.context_length"), Value::U32(1_048_576))
                .kv(&format!("{a}.embedding_length"), Value::U32(4096))
                .kv(&format!("{a}.attention.head_count"), Value::U32(32))
                .kv(&format!("{a}.attention.head_count_kv"), Value::Array(kv_per_layer))
                .kv(&format!("{a}.attention.kv_lora_rank"), Value::U32(512))
                .kv(&format!("{a}.rope.dimension_count"), Value::U32(64))
                .kv(&format!("{a}.attention.indexer.top_k"), Value::U32(2048))
                .kv(&format!("{a}.attention.indexer.key_length"), Value::U32(128))
                .kv(&format!("{a}.kda.head_dim"), Value::U32(128))
                .kv(&format!("{a}.ssm.conv_kernel"), Value::U32(4))
                .kv(&format!("{a}.leading_dense_block_count"), Value::U32(3))
                .kv(&format!("{a}.feed_forward_length"), Value::U32(12288))
                .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(1536))
                .kv(&format!("{a}.expert_count"), Value::U32(288))
                .kv(&format!("{a}.expert_used_count"), Value::U32(8))
                .kv(&format!("{a}.expert_shared_count"), Value::U32(1))
                .kv(&format!("{a}.vocab_size"), Value::U32(64))
                .tensor("token_embd.weight", &[64, 64], GgmlType::BF16, vec![0; 64 * 64 * 2])
                .tensor(
                    "blk.3.ffn_gate_exps.weight",
                    &[64, 64, 288],
                    GgmlType::Q4K,
                    vec![0; GgmlType::Q4K.bytes_for(64 * 64 * 288)],
                ),
        );
        assert_eq!(s.arch, Arch::Glm5);
        assert!(s.supported());
        assert_eq!(s.layers.len(), 45, "MTP/nextn block excluded");
        assert_eq!(s.n_attention_layers(), 11);
        assert_eq!(s.layers.iter().filter(|l| matches!(l.mixer, Mixer::Linear { .. })).count(), 34);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Dense).count(), 3);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Moe).count(), 42);
        let want_kda = 32 * 128 * 128 * 4 + 3 * 3 * 32 * 128 * 4;
        assert!(matches!(s.layers[0].mixer, Mixer::Linear { state_bytes } if state_bytes == want_kda));
        assert!(matches!(
            s.layers[3].mixer,
            Mixer::Attention { kv_heads: 1, head_dim: 288, sparse_topk: Some(2048), indexer_dim: 128, .. }
        ));
        // Only the 11 DSA MLA layers grow with context: 11 * (576 * 2B + 128B indexer).
        assert_eq!(s.kv_bytes_per_token(2), 11 * (576 * 2 + 128));
        let moe = s.moe.as_ref().unwrap();
        assert_eq!((moe.experts, moe.used, moe.shared), (288, 8, 1));
        assert!(s.routed_expert_bytes > 0);
    }

    #[test]
    fn hy4_detection_mla_swa_indexpool_and_engram_host_table() {
        for n in ["hy_v4_flash", "hy-v4-flash"] {
            assert_eq!(Arch::from_name(n), Arch::Hy4, "{n}");
        }
        assert_eq!(Arch::Hy4.name(), "hy_v4_flash");
        let a = "hy_v4_flash";
        let n_layers = 42usize;
        // 12 IndexPool (global sparse) + 30 SWA-512 layers.
        let swa: Vec<Value> = (0..n_layers).map(|i| Value::Bool(i >= 12)).collect();
        let s = spec_from(
            Builder::new()
                .kv("general.architecture", Value::String(a.into()))
                .kv(&format!("{a}.block_count"), Value::U32(n_layers as u32))
                .kv(&format!("{a}.context_length"), Value::U32(1_048_576))
                .kv(&format!("{a}.embedding_length"), Value::U32(4096))
                .kv(&format!("{a}.attention.head_count"), Value::U32(64))
                .kv(&format!("{a}.attention.head_count_kv"), Value::U32(1))
                .kv(&format!("{a}.attention.kv_lora_rank"), Value::U32(512))
                .kv(&format!("{a}.rope.dimension_count"), Value::U32(64))
                .kv(&format!("{a}.attention.sliding_window"), Value::U32(512))
                .kv(&format!("{a}.attention.sliding_window_pattern"), Value::Array(swa))
                .kv(&format!("{a}.attention.indexer.top_k"), Value::U32(2048))
                .kv(&format!("{a}.attention.indexer.key_length"), Value::U32(128))
                .kv(&format!("{a}.leading_dense_block_count"), Value::U32(1))
                .kv(&format!("{a}.feed_forward_length"), Value::U32(12288))
                .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(1024))
                .kv(&format!("{a}.expert_count"), Value::U32(512))
                .kv(&format!("{a}.expert_used_count"), Value::U32(16))
                .kv(&format!("{a}.expert_shared_count"), Value::U32(1))
                .kv(&format!("{a}.vocab_size"), Value::U32(64))
                .tensor("token_embd.weight", &[64, 64], GgmlType::BF16, vec![0; 64 * 64 * 2])
                .tensor("per_layer_token_embd.weight", &[128, 2048], GgmlType::BF16, vec![0; 128 * 2048 * 2])
                .tensor(
                    "blk.1.ffn_gate_exps.weight",
                    &[64, 64, 512],
                    GgmlType::Q4K,
                    vec![0; GgmlType::Q4K.bytes_for(64 * 64 * 512)],
                ),
        );
        assert_eq!(s.arch, Arch::Hy4);
        assert!(s.supported());
        assert_eq!(s.layers.len(), 42);
        assert_eq!(s.n_attention_layers(), 42);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Dense).count(), 1);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Moe).count(), 41);
        assert!(matches!(
            s.layers[0].mixer,
            Mixer::Attention {
                kv_heads: 1,
                head_dim: 288,
                window: None,
                sparse_topk: Some(2048),
                indexer_dim: 128,
                ..
            }
        ));
        assert!(matches!(
            s.layers[12].mixer,
            Mixer::Attention { kv_heads: 1, head_dim: 288, window: Some(512), sparse_topk: None, indexer_dim: 0, .. }
        ));
        // Only the 12 IndexPool layers grow with context; 30 SWA-512 layers cap at 512 tokens.
        assert_eq!(s.kv_bytes_per_token(2), 12 * (576 * 2 + 128));
        assert_eq!(s.seq_cache_bytes(1024, 2), 12 * 1024 * (576 * 2 + 128) + 30 * 512 * (576 * 2));
        // Engram N-gram table stays on host.
        assert_eq!(s.host_table_bytes, (128 * 2048 * 2) as u64);
        let moe = s.moe.as_ref().unwrap();
        assert_eq!((moe.experts, moe.used, moe.shared), (512, 16, 1));
        assert!(s.routed_expert_bytes > 0);
    }

    #[test]
    fn ling_33_flash_hybrid_layers_and_nextn() {
        assert_eq!(Arch::from_name("bailingmoe3"), Arch::Ling);
        assert_eq!(Arch::from_name("bailing_moe_v3"), Arch::Ling);
        let a = "bailingmoe3";
        let n_layers = 72usize;
        // +1 nextn head; 63 KDA + 9 CSA (every 8th layer: 7, 15, ..., 71).
        let n_blocks = n_layers + 1;
        let kv_per_layer: Vec<Value> =
            (0..n_blocks).map(|i| Value::U32(if i < n_layers && (i + 1) % 8 == 0 { 1 } else { 0 })).collect();
        let s = spec_from(
            Builder::new()
                .kv("general.architecture", Value::String(a.into()))
                .kv(&format!("{a}.block_count"), Value::U32(n_blocks as u32))
                .kv(&format!("{a}.nextn_predict_layers"), Value::U32(1))
                .kv(&format!("{a}.embedding_length"), Value::U32(4096))
                .kv(&format!("{a}.attention.head_count"), Value::U32(32))
                .kv(&format!("{a}.attention.head_count_kv"), Value::Array(kv_per_layer))
                .kv(&format!("{a}.attention.kv_lora_rank"), Value::U32(512))
                .kv(&format!("{a}.rope.dimension_count"), Value::U32(64))
                .kv(&format!("{a}.kda.head_dim"), Value::U32(128))
                .kv(&format!("{a}.ssm.conv_kernel"), Value::U32(4))
                .kv(&format!("{a}.leading_dense_block_count"), Value::U32(1))
                .kv(&format!("{a}.feed_forward_length"), Value::U32(12288))
                .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(1536))
                .kv(&format!("{a}.expert_count"), Value::U32(512))
                .kv(&format!("{a}.expert_used_count"), Value::U32(8))
                .kv(&format!("{a}.expert_shared_count"), Value::U32(1))
                .kv(&format!("{a}.vocab_size"), Value::U32(64))
                .tensor("token_embd.weight", &[64, 64], GgmlType::BF16, vec![0; 64 * 64 * 2])
                .tensor(
                    "blk.1.ffn_gate_exps.weight",
                    &[64, 64, 512],
                    GgmlType::Q4K,
                    vec![0; GgmlType::Q4K.bytes_for(64 * 64 * 512)],
                ),
        );
        assert_eq!(s.arch, Arch::Ling);
        assert_eq!(s.layers.len(), 72, "nextn block excluded");
        assert_eq!(s.n_attention_layers(), 9);
        assert_eq!(s.layers.iter().filter(|l| matches!(l.mixer, Mixer::Linear { .. })).count(), 63);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Dense).count(), 1);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Moe).count(), 71);
        let moe = s.moe.as_ref().unwrap();
        assert_eq!((moe.experts, moe.used, moe.shared), (512, 8, 1));
        assert!(s.routed_expert_bytes > 0);
    }

    #[test]
    fn deepseek41_engram_table_counts_as_host_table() {
        let a = "deepseek41";
        let s = spec_from(
            Builder::new()
                .kv("general.architecture", Value::String(a.into()))
                .kv(&format!("{a}.block_count"), Value::U32(4))
                .kv(&format!("{a}.embedding_length"), Value::U32(256))
                .kv(&format!("{a}.attention.head_count"), Value::U32(16))
                .kv(&format!("{a}.attention.key_length"), Value::U32(512))
                .kv(&format!("{a}.leading_dense_block_count"), Value::U32(1))
                .kv(&format!("{a}.feed_forward_length"), Value::U32(1024))
                .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(512))
                .kv(&format!("{a}.expert_count"), Value::U32(256))
                .kv(&format!("{a}.expert_used_count"), Value::U32(8))
                .kv(&format!("{a}.vocab_size"), Value::U32(64))
                .tensor("token_embd.weight", &[256, 64], GgmlType::BF16, vec![0; 256 * 64 * 2])
                .tensor("per_layer_token_embd.weight", &[256, 2048], GgmlType::BF16, vec![0; 256 * 2048 * 2])
                .tensor(
                    "blk.1.ffn_gate_exps.weight",
                    &[256, 512, 256],
                    GgmlType::Q4K,
                    vec![0; GgmlType::Q4K.bytes_for(256 * 512 * 256)],
                ),
        );
        assert_eq!(s.arch, Arch::DeepSeek41);
        assert_eq!(s.host_table_bytes, (256 * 2048 * 2) as u64);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Dense).count(), 1);
        assert_eq!(s.layers.iter().filter(|l| l.ffn == Ffn::Moe).count(), 3);
        assert!(s.routed_expert_bytes > 0);
    }
}
