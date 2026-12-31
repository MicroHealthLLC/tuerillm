//! Xiaomi MiMo-V2.x (`mimo2` GGUF architecture) model definition, shared by every backend (CUDA server, wgpu desktop).
//!
//! Port of llama.cpp `src/models/mimo2.cpp` (`llama_model_mimo2::load_arch_hparams` / `load_arch_tensors` /
//! `graph`). Per layer:
//!
//! ```text
//! x -> rms(attn_norm) -> attn_qkv -> [q (n_q x hd_k) | k (n_kv x hd_k) | v (n_kv x hd_v)]
//!   -> NEOX RoPE on the first `rope_dim` dims of every q / k head (base `rope_base`, or `rope_base_swa` on SWA layers)
//!   -> causal attention, scale 1/sqrt(hd_k), per-head sink logit (`attn_sinks`, an extra softmax column with a zero
//!      value), sliding window `window` on SWA layers -> attn_output -> * value_scale -> + x
//!   -> rms(ffn_norm) -> dense SwiGLU (layer 0) | sigmoid-routed top-8 of 256 experts (selection bias
//!      `exp_probs_b`, weights = unbiased sigmoid normalised to sum 1) -> + residual
//! ```
//!
//! `hd_k = 192 != hd_v = 128`, the KV head count differs per layer (global layers 4, SWA layers 8) and the model has
//! no shared expert. Optional trailing NextN (MTP) blocks (`nextn_predict_layers`) follow the trunk.

use anyhow::{bail, Context, Result};
use tllm_gguf::{Gguf, Value};

#[derive(Debug, Clone, PartialEq)]
pub struct Mimo2Config {
    /// Trunk layer count (`block_count` minus the NextN blocks).
    pub n_layers: usize,
    /// Trailing NextN / MTP blocks stored after the trunk (`nextn_predict_layers`, usually 0).
    pub n_nextn: usize,
    pub hidden: usize,
    pub n_q_heads: usize,
    /// KV heads per layer (global layers 4, sliding-window layers 8 on MiMo-V2.6-Flash).
    pub n_kv_heads: Vec<usize>,
    pub head_dim_k: usize,
    pub head_dim_v: usize,
    pub rope_dim: usize,
    pub rope_base: f64,
    pub rope_base_swa: f64,
    pub sliding_window: usize,
    /// `true` for sliding-window layers (`attention.sliding_window_pattern`).
    pub is_swa: Vec<bool>,
    /// `attention.value_scale` (1.0 when absent): multiplies the attention output projection.
    pub value_scale: f32,
    pub eps: f32,
    /// Dense FFN width of the non-MoE layers.
    pub n_ff: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    /// Expert FFN width per layer (`expert_feed_forward_length` may be a scalar or an array).
    pub n_ff_exp: Vec<usize>,
    /// `true` = sigmoid gating (`expert_gating_func == 2`), else softmax.
    pub moe_sigmoid: bool,
    pub moe_norm_weights: bool,
    /// Extra multiplier on the normalised expert weights (`expert_weights_scale`; 1.0 = none).
    pub expert_weights_scale: f32,
    pub vocab: usize,
    pub max_context: usize,
    pub eos_token_id: u32,
}

impl Mimo2Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        if !matches!(arch, "mimo2") {
            bail!("not a mimo2 GGUF (architecture {arch:?})");
        }
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let block_count = u("block_count").context("missing block_count")? as usize;
        let n_nextn = u("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layers = block_count.saturating_sub(n_nextn);
        let hidden = u("embedding_length").context("missing embedding_length")? as usize;
        let n_q_heads = match g.arch_key("attention.head_count") {
            Some(Value::Array(a)) => a.first().and_then(Value::as_u64),
            Some(v) => v.as_u64(),
            None => None,
        }
        .context("missing attention.head_count")? as usize;
        let per_layer = |key: &str, default: Option<u64>| -> Result<Vec<usize>> {
            match g.arch_key(key) {
                Some(Value::Array(a)) => Ok(a
                    .iter()
                    .map(|v| v.as_u64().unwrap_or(0) as usize)
                    .chain(std::iter::repeat(0))
                    .take(block_count)
                    .collect()),
                Some(v) => Ok(vec![v.as_u64().unwrap_or(0) as usize; block_count]),
                None => match default {
                    Some(d) => Ok(vec![d as usize; block_count]),
                    None => bail!("missing {arch}.{key}"),
                },
            }
        };
        let n_kv_heads = per_layer("attention.head_count_kv", Some(n_q_heads as u64))?;
        let head_dim_k = u("attention.key_length").map(|x| x as usize).unwrap_or(hidden / n_q_heads.max(1));
        let head_dim_v = u("attention.value_length").map(|x| x as usize).unwrap_or(head_dim_k);
        let rope_dim = u("rope.dimension_count").map(|x| x as usize).unwrap_or(head_dim_k).min(head_dim_k);
        let rope_base = f("rope.freq_base").unwrap_or(10_000.0);
        let rope_base_swa = f("rope.freq_base_swa").unwrap_or(rope_base);
        let sliding_window = u("attention.sliding_window").unwrap_or(0) as usize;
        let is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| v.as_bool().unwrap_or(false))
                .chain(std::iter::repeat(false))
                .take(block_count)
                .collect(),
            _ => vec![sliding_window > 0; block_count],
        };
        let value_scale = f("attention.value_scale").map(|v| v as f32).filter(|&v| v != 0.0).unwrap_or(1.0);
        let eps = f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        let n_ff = per_layer("feed_forward_length", Some(0))?.first().copied().unwrap_or(0);
        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let n_experts_used = u("expert_used_count").unwrap_or(0) as usize;
        let n_ff_exp = per_layer("expert_feed_forward_length", Some(0))?;
        let moe_sigmoid = u("expert_gating_func").unwrap_or(2) == 2;
        let moe_norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true);
        let expert_weights_scale = f("expert_weights_scale").map(|v| v as f32).filter(|&v| v != 0.0).unwrap_or(1.0);
        let vocab = g
            .tensor("token_embd.weight")
            .ok()
            .and_then(|t| t.dims.get(1).copied())
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64))
            .context("missing vocab size")? as usize;
        let max_context = u("context_length").unwrap_or(8192) as usize;
        let eos_token_id = g.get_u64("tokenizer.ggml.eos_token_id").unwrap_or(2) as u32;
        Ok(Self {
            n_layers,
            n_nextn,
            hidden,
            n_q_heads,
            n_kv_heads,
            head_dim_k,
            head_dim_v,
            rope_dim,
            rope_base,
            rope_base_swa,
            sliding_window,
            is_swa,
            value_scale,
            eps,
            n_ff,
            n_experts,
            n_experts_used,
            n_ff_exp,
            moe_sigmoid,
            moe_norm_weights,
            expert_weights_scale,
            vocab,
            max_context,
            eos_token_id,
        })
    }

    /// `q` width of the fused projection.
    pub fn q_dim(&self) -> usize {
        self.n_q_heads * self.head_dim_k
    }

    /// Output width of the fused `attn_qkv` projection of layer `il`.
    pub fn qkv_dim(&self, il: usize) -> usize {
        self.q_dim() + self.n_kv_heads[il] * (self.head_dim_k + self.head_dim_v)
    }

    /// Per-token K / V row width of layer `il` in the KV cache.
    pub fn k_dim(&self, il: usize) -> usize {
        self.n_kv_heads[il] * self.head_dim_k
    }
    pub fn v_dim(&self, il: usize) -> usize {
        self.n_kv_heads[il] * self.head_dim_v
    }

    /// Attention window of layer `il` (0 = global).
    pub fn window(&self, il: usize) -> usize {
        if self.is_swa[il] {
            self.sliding_window
        } else {
            0
        }
    }

    pub fn rope_base_for(&self, il: usize) -> f64 {
        if self.is_swa[il] {
            self.rope_base_swa
        } else {
            self.rope_base
        }
    }

    /// Attention softmax scale.
    pub fn attn_scale(&self) -> f32 {
        1.0 / (self.head_dim_k as f32).sqrt()
    }
}

/// Router selection + weights for one token (llama.cpp `build_moe_ffn`): gating `sigmoid(logit)` (or softmax), the top
/// `top_k` of `gate + bias` choose the experts (ties -> lowest index), the weights are the **unbiased** gates, normalised
/// to sum 1 when `norm` (denominator clamped to the f16 minimum) and multiplied by `scale`. Reference for every backend's
/// router kernel.
pub fn route_token(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    sigmoid: bool,
    norm: bool,
    scale: f32,
) -> Vec<(usize, f32)> {
    let gates: Vec<f32> = if sigmoid {
        logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect()
    } else {
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
        let s: f32 = e.iter().sum();
        e.iter().map(|v| v / s).collect()
    };
    let mut order: Vec<usize> = (0..gates.len()).collect();
    let sel = |i: usize| gates[i] + bias.map_or(0.0, |b| b[i]);
    order.sort_by(|&a, &b| sel(b).total_cmp(&sel(a)).then(a.cmp(&b)));
    order.truncate(top_k);
    let sum: f32 = order.iter().map(|&i| gates[i]).sum();
    let denom = if norm { sum.max(6.103_515_6e-5) } else { 1.0 };
    order.into_iter().map(|i| (i, gates[i] / denom * scale)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_uses_bias_for_selection_and_unbiased_gates_for_weights() {
        // gate(0) = 0.5, gate(1) ~ 0.73, gate(2) ~ 0.27; bias lifts expert 2 above expert 1.
        let r = route_token(&[0.0, 1.0, -1.0], Some(&[0.0, 0.0, 1.0]), 2, true, true, 1.0);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 1]);
        let g = |l: f32| 1.0 / (1.0 + (-l).exp());
        let sum = g(-1.0) + g(1.0);
        assert!((r[0].1 - g(-1.0) / sum).abs() < 1e-6);
        assert!((r[1].1 - g(1.0) / sum).abs() < 1e-6);
        assert!((r[0].1 + r[1].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn route_ties_pick_lowest_index() {
        let r = route_token(&[0.0; 6], None, 3, true, true, 1.0);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1, 2]);
    }
}
