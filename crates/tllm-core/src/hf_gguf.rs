//! Present a Hugging Face llama-family safetensors directory (BF16 or quantized: FP8, INT8, GPTQ, AWQ,
//! compressed-tensors, NVFP4, MXFP4) as an in-memory [`Gguf`] with GGUF tensor names and block types, so every
//! loader written against GGUF names (`universal.rs` and friends) runs HF checkpoints unchanged.
//!
//! Quantized linears are repacked by [`crate::hfquant`] into `Q8_0` / `Q4_0` / `Q4_1` / `NVFP4` / `MXFP4` blocks.
//! A tensor-level NVFP4 scale travels as an extra `<name>.oscale` F32 tensor (see `QuantWeight::load_2d`)
//! unless [`HfGgufOpts::fold_out_scale`] folds it into `Q8_0`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde_json::Value as Json;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::hfquant::{HfQuant, LinearKind};
use crate::safetensors::{Dtype, SafeTensorsBundle};

#[derive(Debug, Clone, Copy, Default)]
pub struct HfGgufOpts {
    /// Re-quantize NVFP4 weights with a tensor-level scale to `Q8_0` instead of emitting `<name>.oscale`
    /// (for backends that do not apply `QuantWeight::out_scale`).
    pub fold_out_scale: bool,
}

pub struct HfGguf {
    pub gguf: Gguf,
    pub quant: HfQuant,
    pub model_type: String,
    /// Layout summary for logs (`{kind: n_tensors}`).
    pub kinds: Vec<(LinearKind, usize)>,
}

/// `model_type`s [`hf_dir_as_gguf`] maps (dense llama-family decoders).
pub fn supported_model_type(mt: &str) -> bool {
    matches!(mt, "llama" | "mistral" | "qwen2" | "qwen3")
}

fn gguf_arch(mt: &str) -> &'static str {
    match mt {
        "qwen2" => "qwen2",
        "qwen3" => "qwen3",
        _ => "llama",
    }
}

fn raw_dtype(d: Dtype) -> Result<GgmlType> {
    Ok(match d {
        Dtype::BF16 => GgmlType::BF16,
        Dtype::F16 => GgmlType::F16,
        Dtype::F32 => GgmlType::F32,
        o => bail!("unsupported float tensor dtype {o:?}"),
    })
}

/// llama3-style RoPE frequency factors (`rope_freqs.weight`), as llama.cpp's converter emits them.
fn llama3_rope_factors(head_dim_rot: usize, base: f64, rs: &Json) -> Option<Vec<f32>> {
    let rt = rs.get("rope_type").or_else(|| rs.get("type")).and_then(Json::as_str)?;
    let factor = rs.get("factor").and_then(Json::as_f64)?;
    match rt {
        "llama3" => {
            let low = rs.get("low_freq_factor").and_then(Json::as_f64).unwrap_or(1.0);
            let high = rs.get("high_freq_factor").and_then(Json::as_f64).unwrap_or(4.0);
            let old = rs.get("original_max_position_embeddings").and_then(Json::as_f64).unwrap_or(8192.0);
            let (low_wl, high_wl) = (old / low, old / high);
            Some(
                (0..head_dim_rot / 2)
                    .map(|i| {
                        let freq = base.powf(-(2.0 * i as f64) / head_dim_rot as f64);
                        let wl = 2.0 * std::f64::consts::PI / freq;
                        if wl < high_wl {
                            1.0
                        } else if wl > low_wl {
                            factor as f32
                        } else {
                            let smooth = (old / wl - low) / (high - low);
                            (1.0 / ((1.0 - smooth) / factor + smooth)) as f32
                        }
                    })
                    .collect(),
            )
        }
        "linear" => Some(vec![factor as f32; head_dim_rot / 2]),
        _ => None,
    }
}

/// Build the in-memory GGUF for a llama / mistral / qwen2 / qwen3 HF directory.
pub fn hf_dir_as_gguf(dir: &Path, opts: HfGgufOpts) -> Result<HfGguf> {
    let cfg: Json = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("read config.json")?)?;
    let cfg_t = cfg.get("text_config").unwrap_or(&cfg);
    let model_type =
        cfg_t.get("model_type").or_else(|| cfg.get("model_type")).and_then(Json::as_str).unwrap_or("").to_string();
    if !supported_model_type(&model_type) {
        bail!("HF model_type {model_type:?} is not supported by the shared HF loader (llama, mistral, qwen2, qwen3)");
    }
    let arch = gguf_arch(&model_type);
    let u = |k: &str| cfg_t.get(k).and_then(Json::as_u64);
    let f = |k: &str| cfg_t.get(k).and_then(Json::as_f64);
    let n_layers = u("num_hidden_layers").context("num_hidden_layers")? as usize;
    let hidden = u("hidden_size").context("hidden_size")?;
    let n_heads = u("num_attention_heads").context("num_attention_heads")?;
    let n_kv = u("num_key_value_heads").unwrap_or(n_heads);
    let head_dim = u("head_dim").unwrap_or(hidden / n_heads);
    let rot = ((head_dim as f64) * f("partial_rotary_factor").unwrap_or(1.0)) as u64;
    let base = f("rope_theta").unwrap_or(10_000.0);
    let mut md: HashMap<String, Value> = HashMap::new();
    let mut put = |k: &str, v: Value| {
        md.insert(format!("{arch}.{k}"), v);
    };
    put("block_count", Value::U32(n_layers as u32));
    put("embedding_length", Value::U32(hidden as u32));
    put("attention.head_count", Value::U32(n_heads as u32));
    put("attention.head_count_kv", Value::U32(n_kv as u32));
    put("attention.key_length", Value::U32(head_dim as u32));
    put("attention.value_length", Value::U32(head_dim as u32));
    put("rope.dimension_count", Value::U32(rot as u32));
    put("rope.freq_base", Value::F64(base));
    put("feed_forward_length", Value::U32(u("intermediate_size").context("intermediate_size")? as u32));
    put("context_length", Value::U32(u("max_position_embeddings").unwrap_or(8192) as u32));
    put("attention.layer_norm_rms_epsilon", Value::F32(f("rms_norm_eps").unwrap_or(1e-5) as f32));
    if let Some(v) = u("vocab_size") {
        put("vocab_size", Value::U32(v as u32));
    }
    md.insert("general.architecture".into(), Value::String(arch.into()));
    let eos =
        cfg.get("eos_token_id").and_then(|e| e.as_u64().or_else(|| e.as_array().and_then(|a| a.first()?.as_u64())));
    if let Some(e) = eos {
        md.insert("tokenizer.ggml.eos_token_id".into(), Value::U32(e as u32));
    }
    let mut g = Gguf::new_in_memory(md);

    let st = SafeTensorsBundle::open(dir)?;
    let quant = HfQuant::from_dir(dir)?;
    let mut kinds: HashMap<LinearKind, usize> = HashMap::new();
    let tie = cfg_t.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(false);

    let mut add_linear = |g: &mut Gguf, hf: &str, gg: &str| -> Result<()> {
        if let Some(hw) = quant.load_linear(&st, hf).with_context(|| format!("loading {hf}"))? {
            let hw = if opts.fold_out_scale { hw.without_out_scale()? } else { hw };
            *kinds.entry(hw.kind).or_default() += 1;
            g.add_owned_tensor(&format!("{gg}.weight"), vec![hw.n_in as u64, hw.n_out as u64], hw.ty, &hw.bytes)?;
            if hw.out_scale != 1.0 {
                g.add_owned_tensor(
                    &format!("{gg}.weight.oscale"),
                    vec![1],
                    GgmlType::F32,
                    &hw.out_scale.to_le_bytes(),
                )?;
            }
            return Ok(());
        }
        let name = format!("{hf}.weight");
        let tv = st.tensor(&name)?;
        let dims: Vec<u64> = tv.shape.iter().rev().map(|&d| d as u64).collect();
        g.add_owned_tensor(&format!("{gg}.weight"), dims, raw_dtype(tv.dtype).with_context(|| name.clone())?, tv.data)?;
        *kinds.entry(LinearKind::Float).or_default() += 1;
        Ok(())
    };
    let add_vec = |g: &mut Gguf, hf: &str, gg: &str| -> Result<bool> {
        if !st.contains(hf) {
            return Ok(false);
        }
        let tv = st.tensor(hf)?;
        let dims: Vec<u64> = tv.shape.iter().rev().map(|&d| d as u64).collect();
        g.add_owned_tensor(gg, dims, raw_dtype(tv.dtype).with_context(|| hf.to_string())?, tv.data)?;
        Ok(true)
    };

    add_linear(&mut g, "model.embed_tokens", "token_embd")?;
    add_vec(&mut g, "model.norm.weight", "output_norm.weight")?;
    if !tie && (st.contains("lm_head.weight") || st.contains("lm_head.qweight") || st.contains("lm_head.weight_packed"))
    {
        add_linear(&mut g, "lm_head", "output")?;
    }
    for i in 0..n_layers {
        let l = format!("model.layers.{i}");
        let b = format!("blk.{i}");
        add_vec(&mut g, &format!("{l}.input_layernorm.weight"), &format!("{b}.attn_norm.weight"))?;
        add_vec(&mut g, &format!("{l}.post_attention_layernorm.weight"), &format!("{b}.ffn_norm.weight"))?;
        for (hf, gg) in [("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")] {
            add_linear(&mut g, &format!("{l}.self_attn.{hf}"), &format!("{b}.{gg}"))?;
            add_vec(&mut g, &format!("{l}.self_attn.{hf}.bias"), &format!("{b}.{gg}.bias"))?;
        }
        add_vec(&mut g, &format!("{l}.self_attn.q_norm.weight"), &format!("{b}.attn_q_norm.weight"))?;
        add_vec(&mut g, &format!("{l}.self_attn.k_norm.weight"), &format!("{b}.attn_k_norm.weight"))?;
        for (hf, gg) in [("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")] {
            add_linear(&mut g, &format!("{l}.mlp.{hf}"), &format!("{b}.{gg}"))?;
        }
    }
    if let Some(rs) = cfg_t.get("rope_scaling").filter(|r| !r.is_null()) {
        match llama3_rope_factors(rot as usize, base, rs) {
            Some(fr) => {
                let bytes: Vec<u8> = fr.iter().flat_map(|x| x.to_le_bytes()).collect();
                g.add_owned_tensor("rope_freqs.weight", vec![fr.len() as u64], GgmlType::F32, &bytes)?;
            }
            None => tracing::warn!("rope_scaling {rs} is not supported by the HF loader; using plain RoPE"),
        }
    }
    let mut kinds: Vec<(LinearKind, usize)> = kinds.into_iter().collect();
    kinds.sort_by_key(|(k, _)| format!("{k:?}"));
    Ok(HfGguf { gguf: g, quant, model_type, kinds })
}
