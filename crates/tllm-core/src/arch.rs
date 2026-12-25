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
//! - `mistral-contrastive` — Mistral Multimodal Embed 1B (text + vision towers → 1024-d).

use serde::Serialize;
use tllm_gguf::{Gguf, Value};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum Arch {
    NemoChonk,
    MuseGlimmer,
    MistralContrastive,
    /// Google Gemma 4 E2B (and family): per-layer-embedding transformer with qk/v-norm,
    /// 4:1 sliding/global attention with distinct head dims (256/512), NEOX RoPE, KV
    /// sharing on the deep layers, and a final logit softcap. See docs/GEMMA4.md.
    Gemma4,
    Unknown(String),
}

impl Arch {
    pub fn from_name(s: &str) -> Arch {
        match s {
            "nemochonk" => Arch::NemoChonk,
            "muse-glimmer" | "muse_glimmer" => Arch::MuseGlimmer,
            "mistral-contrastive" | "mistral_contrastive" | "clipstral" => Arch::MistralContrastive,
            "gemma4" => Arch::Gemma4,
            o => Arch::Unknown(o.to_string()),
        }
    }
    pub fn name(&self) -> &str {
        match self {
            Arch::NemoChonk => "nemochonk",
            Arch::MuseGlimmer => "muse-glimmer",
            Arch::MistralContrastive => "mistral-contrastive",
            Arch::Gemma4 => "gemma4",
            Arch::Unknown(s) => s,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ModelKind {
    Chat,
    Embedding,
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
        let n_layers = u("block_count").unwrap_or(0) as usize;
        let hidden = u("embedding_length").unwrap_or(0) as u32;
        let n_heads = u("attention.head_count").unwrap_or(0) as u32;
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
        // Gemma 4: sliding layers use a smaller head dim than global layers, and the deepest
        // `shared_kv_layers` reuse earlier layers' KV. See docs/GEMMA4.md.
        let head_dim_swa = u("attention.key_length_swa").unwrap_or(head_dim as u64) as u32;
        let own_kv_layers = u("attention.shared_kv_layers")
            .map(|shared| n_layers.saturating_sub(shared as usize))
            .unwrap_or(n_layers);
        // Linear-attention state: heads x state x head_v, fp32, plus a small conv state.
        let ssm_heads = u("ssm.time_step_rank").or(u("ssm.group_count")).unwrap_or(0);
        let ssm_state = u("ssm.state_size").unwrap_or(0);
        let ssm_inner = u("ssm.inner_size").unwrap_or(0);
        let conv = u("ssm.conv_kernel").unwrap_or(4);
        let head_v = ssm_inner.checked_div(ssm_heads).unwrap_or(0);
        let linear_state =
            ssm_heads * ssm_state * head_v * 4 + (conv - 1) * (2 * ssm_heads * ssm_state + ssm_inner) * 2;

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let is_swa = swa_pattern.get(i).copied().unwrap_or(false);
            let mixer = if arch == Arch::NemoChonk && kv_heads[i] == 0 {
                Mixer::Linear { state_bytes: linear_state }
            } else {
                Mixer::Attention {
                    kv_heads: kv_heads[i].max(1) as u32,
                    head_dim: if arch == Arch::Gemma4 && is_swa { head_dim_swa } else { head_dim },
                    window: if is_swa { window } else { None },
                    sparse_topk: if arch == Arch::NemoChonk { topk } else { None },
                    indexer_dim: if arch == Arch::NemoChonk { indexer_dim } else { 0 },
                    shares_kv: arch == Arch::Gemma4 && i >= own_kv_layers,
                }
            };
            let ffn = if expert_ff[i] > 0 && experts > 0 {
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
            used: u("expert_used_count").unwrap_or(0) as u32,
            shared: u("expert_shared_count").unwrap_or(0) as u32,
        });

        let mut weight_bytes = 0u64;
        let mut routed = 0u64;
        let mut embd = 0u64;
        let mut types = std::collections::BTreeSet::new();
        let mut low = std::collections::BTreeSet::new();
        for t in &g.tensors {
            let b = t.n_bytes() as u64;
            weight_bytes += b;
            if t.name.contains("_exps") {
                routed += b;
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
        let active = (weight_bytes - routed - embd + embd_row) as f64 + routed as f64 * active_experts;

        let kind = if arch == Arch::MistralContrastive { ModelKind::Embedding } else { ModelKind::Chat };
        Ok(ModelSpec {
            arch,
            kind,
            name: g.get_str("general.name").unwrap_or(&arch_name).to_string(),
            hidden,
            vocab,
            n_heads,
            max_context: u("context_length").unwrap_or(4096),
            layers,
            moe,
            final_logit_softcap: g.arch_key("final_logit_softcapping").and_then(Value::as_f64).map(|v| v as f32),
            weight_bytes,
            routed_expert_bytes: routed,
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
            active_bytes_per_token: weight_bytes,
            weight_types: vec!["BF16".into()],
            below_quality_floor: vec![],
        })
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
        let dir = std::env::temp_dir().join(format!("tllm-arch-g4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("g.gguf");
        std::fs::write(&p, bytes).unwrap();
        Gguf::open(&p).unwrap()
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
}
