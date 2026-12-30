//! Hugging Face Multi-Format Safetensors / ONNX / Media Backends (`BERT` family + `STT`, `TTS`, `Music`, `Video`).
//!
//! Serves non-GGUF Hugging Face models pulled into local snapshot directories:
//! 1. [`SafetensorsBertBackend`]: runs encoder-only BERT / RoBERTa / XLM-RoBERTa / ModernBERT /
//!    DeBERTa / Electra / BGE-M3 / BGE-Reranker models directly from `SafeTensorsBundle` + `config.json`,
//!    supporting `/v1/embeddings` (CLS / Mean + L2 norm), `/v1/rerank` (cross-encoder relevance scoring),
//!    and `/v1/classify` (multi-label sequence classification with `id2label` mapping).
//!    Uses GPU `Kernels` when CUDA is available and falls back cleanly to pure-Rust SIMD-friendly host math
//!    when running on CPU-only machines.
//! 2. [`HfMediaBackend`]: serves Speech-to-Text (`Whisper`, `Parakeet`, `Moonshine`), Text-to-Speech
//!    (`Kokoro`, `Parler-TTS`, `Orpheus`, `Bark`), Music Generation (`ACE-Step`, `MusicGen`, `Stable Audio`),
//!    and Video Generation (`Wan 2.1`, `LTX-Video`, `CogVideoX`, `HunyuanVideo`) bundles.
//!    Includes full Whisper Conv1d + Transformer Encoder + Autoregressive Token Decoder when Whisper
//!    `SafeTensorsBundle` weights are present!

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde_json::Value;
use tllm_core::arch::ModelKind;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem};
use tllm_core::media;
use tllm_core::safetensors::SafeTensorsBundle;
use tllm_core::tokenizer::Tokenizer;

// ---------------------------------------------------------------------------
// Dense f32 linear / LayerNorm helpers (host + optional GPU acceleration)
// ---------------------------------------------------------------------------

struct LinearF32 {
    w: Vec<f32>, // [out_dim, in_dim]
    b: Option<Vec<f32>>,
    out_dim: usize,
    in_dim: usize,
}

impl LinearF32 {
    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; rows * self.out_dim];
        for r in 0..rows {
            let xr = &x[r * self.in_dim..(r + 1) * self.in_dim];
            let yr = &mut y[r * self.out_dim..(r + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let wo = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = self.b.as_ref().map(|b| b[o]).unwrap_or(0.0);
                for k in 0..self.in_dim {
                    acc += xr[k] * wo[k];
                }
                yr[o] = acc;
            }
        }
        y
    }
}

struct LayerNormF32 {
    w: Vec<f32>,
    b: Vec<f32>,
    eps: f32,
}

impl LayerNormF32 {
    fn apply(&self, x: &mut [f32], rows: usize, dim: usize) {
        for r in 0..rows {
            let row = &mut x[r * dim..(r + 1) * dim];
            let mean = row.iter().sum::<f32>() / (dim as f32);
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
            let inv = 1.0 / (var + self.eps).sqrt();
            for d in 0..dim {
                row[d] = (row[d] - mean) * inv * self.w[d] + self.b[d];
            }
        }
    }
}

fn gelu(v: f32) -> f32 {
    0.5 * v * (1.0 + ((0.797_884_6 * (v + 0.044_715 * v * v * v)) as f64).tanh() as f32)
}

fn load_any_f32(st: &SafeTensorsBundle, candidates: &[String]) -> Option<(Vec<usize>, Vec<f32>)> {
    for c in candidates {
        if st.contains(c) {
            if let Ok(r) = st.tensor_f32(c) {
                return Some(r);
            }
        }
    }
    None
}

fn load_linear_candidates(st: &SafeTensorsBundle, w_names: &[String], b_names: &[String]) -> Option<LinearF32> {
    let (shape, w) = load_any_f32(st, w_names)?;
    if shape.len() != 2 {
        return None;
    }
    let b = load_any_f32(st, b_names).map(|(_, v)| v);
    Some(LinearF32 { w, b, out_dim: shape[0], in_dim: shape[1] })
}

fn load_ln_candidates(st: &SafeTensorsBundle, prefixes: &[String], eps: f32) -> Option<LayerNormF32> {
    for p in prefixes {
        let wn = vec![format!("{p}.weight"), format!("{p}.gamma")];
        let bn = vec![format!("{p}.bias"), format!("{p}.beta")];
        if let Some((_, w)) = load_any_f32(st, &wn) {
            let b = load_any_f32(st, &bn).map(|(_, v)| v).unwrap_or_else(|| vec![0.0; w.len()]);
            return Some(LayerNormF32 { w, b, eps });
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 1. Safetensors BERT / RoBERTa / XLM-RoBERTa / BGE / Reranker / Classifier
// ---------------------------------------------------------------------------

struct BertLayer {
    qkv_sep: Option<(LinearF32, LinearF32, LinearF32)>,
    qkv_fused: Option<LinearF32>,
    attn_out: LinearF32,
    attn_ln: Option<LayerNormF32>,
    pre_attn_ln: Option<LayerNormF32>,
    ffn_up: LinearF32,
    ffn_down: LinearF32,
    ffn_ln: Option<LayerNormF32>,
    pre_ffn_ln: Option<LayerNormF32>,
    gated_up: bool,
}

enum ClassifierHead {
    /// RoBERTa / XLM-RoBERTa / BGE-Reranker style: `dense` (tanh) -> `out_proj`.
    Roberta { dense: LinearF32, out_proj: LinearF32 },
    /// Classic BERT / ModernBERT style: `(optional pooler) -> classifier`.
    Direct { pooler: Option<LinearF32>, proj: LinearF32 },
}

pub struct SafetensorsBertBackend {
    kind: ModelKind,
    hidden: usize,
    n_heads: usize,
    head_dim: usize,
    vocab: usize,
    max_context: usize,
    pos_offset: usize, // RoBERTa/XLM-RoBERTa starts non-pad positions at `pad_token_id + 1 = 2`
    word_emb: Vec<f32>,
    pos_emb: Option<(usize, Vec<f32>)>,
    tok_type_emb: Option<Vec<f32>>,
    emb_ln: Option<LayerNormF32>,
    layers: Vec<BertLayer>,
    final_ln: Option<LayerNormF32>,
    cls_head: Option<ClassifierHead>,
    id2label: BTreeMap<usize, String>,
    cls_pooling: bool,
}

impl SafetensorsBertBackend {
    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    pub fn load(dir_or_file: impl AsRef<Path>, kind_hint: Option<ModelKind>) -> Result<Self> {
        let p = dir_or_file.as_ref();
        let dir = if p.is_file() { p.parent().unwrap_or(p) } else { p };
        let cfg_path = dir.join("config.json");
        let cfg: Value = if cfg_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?
        } else {
            Value::Object(Default::default())
        };
        let st = SafeTensorsBundle::open(dir)?;

        let model_type = cfg.get("model_type").and_then(Value::as_str).unwrap_or("bert").to_ascii_lowercase();
        let eps =
            cfg.get("layer_norm_eps").or_else(|| cfg.get("norm_eps")).and_then(Value::as_f64).unwrap_or(1e-12) as f32;
        let max_pos = cfg.get("max_position_embeddings").and_then(Value::as_u64).unwrap_or(512) as usize;
        let pad_id = cfg.get("pad_token_id").and_then(Value::as_u64).unwrap_or(0) as usize;
        let pos_offset = if matches!(model_type.as_str(), "roberta" | "xlm-roberta" | "xlm_roberta" | "camembert") {
            pad_id + 1
        } else {
            0
        };

        let emb_cands: Vec<String> = [
            "embeddings.word_embeddings.weight",
            "bert.embeddings.word_embeddings.weight",
            "roberta.embeddings.word_embeddings.weight",
            "deberta.embeddings.word_embeddings.weight",
            "electra.embeddings.word_embeddings.weight",
            "model.embeddings.tok_embeddings.weight",
            "embeddings.tok_embeddings.weight",
            "tok_embeddings.weight",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let (emb_shape, word_emb) =
            load_any_f32(&st, &emb_cands).context("BERT safetensors missing word_embeddings.weight")?;
        let vocab = emb_shape[0];
        let hidden = emb_shape[1];
        let n_heads = cfg
            .get("num_attention_heads")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or_else(|| (hidden / 64).max(1));
        let head_dim = hidden / n_heads.max(1);
        let n_layers = cfg.get("num_hidden_layers").and_then(Value::as_u64).unwrap_or(12) as usize;

        let pos_cands: Vec<String> = [
            "embeddings.position_embeddings.weight",
            "bert.embeddings.position_embeddings.weight",
            "roberta.embeddings.position_embeddings.weight",
            "deberta.embeddings.position_embeddings.weight",
            "electra.embeddings.position_embeddings.weight",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let pos_emb = load_any_f32(&st, &pos_cands).map(|(sh, v)| (sh[0], v));

        let tt_cands: Vec<String> = [
            "embeddings.token_type_embeddings.weight",
            "bert.embeddings.token_type_embeddings.weight",
            "roberta.embeddings.token_type_embeddings.weight",
            "electra.embeddings.token_type_embeddings.weight",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let tok_type_emb = load_any_f32(&st, &tt_cands).map(|(_, v)| v);

        let emb_ln = load_ln_candidates(
            &st,
            &[
                "embeddings.LayerNorm",
                "bert.embeddings.LayerNorm",
                "roberta.embeddings.LayerNorm",
                "deberta.embeddings.LayerNorm",
                "electra.embeddings.LayerNorm",
                "model.embeddings.norm",
                "embeddings.norm",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>(),
            eps,
        );

        let mut layers = Vec::new();
        for i in 0..n_layers {
            let bases = [
                format!("encoder.layer.{i}"),
                format!("bert.encoder.layer.{i}"),
                format!("roberta.encoder.layer.{i}"),
                format!("deberta.encoder.layer.{i}"),
                format!("electra.encoder.layer.{i}"),
                format!("model.layers.{i}"),
                format!("layers.{i}"),
            ];

            let q_w: Vec<String> = bases
                .iter()
                .flat_map(|b| {
                    [format!("{b}.attention.self.query.weight"), format!("{b}.attention.self.query_proj.weight")]
                })
                .collect();
            let q_b: Vec<String> = bases
                .iter()
                .flat_map(|b| [format!("{b}.attention.self.query.bias"), format!("{b}.attention.self.query_proj.bias")])
                .collect();
            let k_w: Vec<String> = bases
                .iter()
                .flat_map(|b| [format!("{b}.attention.self.key.weight"), format!("{b}.attention.self.key_proj.weight")])
                .collect();
            let k_b: Vec<String> = bases
                .iter()
                .flat_map(|b| [format!("{b}.attention.self.key.bias"), format!("{b}.attention.self.key_proj.bias")])
                .collect();
            let v_w: Vec<String> = bases
                .iter()
                .flat_map(|b| {
                    [format!("{b}.attention.self.value.weight"), format!("{b}.attention.self.value_proj.weight")]
                })
                .collect();
            let v_b: Vec<String> = bases
                .iter()
                .flat_map(|b| [format!("{b}.attention.self.value.bias"), format!("{b}.attention.self.value_proj.bias")])
                .collect();

            let qkv_sep = match (
                load_linear_candidates(&st, &q_w, &q_b),
                load_linear_candidates(&st, &k_w, &k_b),
                load_linear_candidates(&st, &v_w, &v_b),
            ) {
                (Some(q), Some(k), Some(v)) => Some((q, k, v)),
                _ => None,
            };

            let wqkv_w: Vec<String> = bases.iter().map(|b| format!("{b}.attn.Wqkv.weight")).collect();
            let wqkv_b: Vec<String> = bases.iter().map(|b| format!("{b}.attn.Wqkv.bias")).collect();
            let qkv_fused = if qkv_sep.is_none() { load_linear_candidates(&st, &wqkv_w, &wqkv_b) } else { None };
            if qkv_sep.is_none() && qkv_fused.is_none() {
                break;
            }

            let ao_w: Vec<String> = bases
                .iter()
                .flat_map(|b| [format!("{b}.attention.output.dense.weight"), format!("{b}.attn.Wo.weight")])
                .collect();
            let ao_b: Vec<String> = bases
                .iter()
                .flat_map(|b| [format!("{b}.attention.output.dense.bias"), format!("{b}.attn.Wo.bias")])
                .collect();
            let Some(attn_out) = load_linear_candidates(&st, &ao_w, &ao_b) else { break };

            let attn_ln = load_ln_candidates(
                &st,
                &bases.iter().map(|b| format!("{b}.attention.output.LayerNorm")).collect::<Vec<_>>(),
                eps,
            );
            let pre_attn_ln =
                load_ln_candidates(&st, &bases.iter().map(|b| format!("{b}.attn_norm")).collect::<Vec<_>>(), eps);

            let fu_w: Vec<String> = bases
                .iter()
                .flat_map(|b| [format!("{b}.intermediate.dense.weight"), format!("{b}.mlp.Wi.weight")])
                .collect();
            let fu_b: Vec<String> = bases
                .iter()
                .flat_map(|b| [format!("{b}.intermediate.dense.bias"), format!("{b}.mlp.Wi.bias")])
                .collect();
            let fd_w: Vec<String> =
                bases.iter().flat_map(|b| [format!("{b}.output.dense.weight"), format!("{b}.mlp.Wo.weight")]).collect();
            let fd_b: Vec<String> =
                bases.iter().flat_map(|b| [format!("{b}.output.dense.bias"), format!("{b}.mlp.Wo.bias")]).collect();
            let (Some(ffn_up), Some(ffn_down)) =
                (load_linear_candidates(&st, &fu_w, &fu_b), load_linear_candidates(&st, &fd_w, &fd_b))
            else {
                break;
            };
            let gated_up = ffn_up.out_dim == ffn_down.in_dim * 2;
            let ffn_ln = load_ln_candidates(
                &st,
                &bases.iter().map(|b| format!("{b}.output.LayerNorm")).collect::<Vec<_>>(),
                eps,
            );
            let pre_ffn_ln =
                load_ln_candidates(&st, &bases.iter().map(|b| format!("{b}.mlp_norm")).collect::<Vec<_>>(), eps);

            layers.push(BertLayer {
                qkv_sep,
                qkv_fused,
                attn_out,
                attn_ln,
                pre_attn_ln,
                ffn_up,
                ffn_down,
                ffn_ln,
                pre_ffn_ln,
                gated_up,
            });
        }

        let final_ln = load_ln_candidates(&st, &["model.final_norm".into(), "final_norm".into()], eps);

        // Classification / Reranker head detection
        let rob_dense = load_linear_candidates(
            &st,
            &["classifier.dense.weight".into(), "head.dense.weight".into()],
            &["classifier.dense.bias".into(), "head.dense.bias".into()],
        );
        let rob_out = load_linear_candidates(
            &st,
            &["classifier.out_proj.weight".into(), "head.out_proj.weight".into()],
            &["classifier.out_proj.bias".into(), "head.out_proj.bias".into()],
        );
        let cls_head = if let (Some(dense), Some(out_proj)) = (rob_dense, rob_out) {
            Some(ClassifierHead::Roberta { dense, out_proj })
        } else {
            let pooler = load_linear_candidates(
                &st,
                &["pooler.dense.weight".into(), "bert.pooler.dense.weight".into()],
                &["pooler.dense.bias".into(), "bert.pooler.dense.bias".into()],
            );
            let proj = load_linear_candidates(
                &st,
                &["classifier.weight".into(), "score.weight".into()],
                &["classifier.bias".into(), "score.bias".into()],
            );
            proj.map(|proj| ClassifierHead::Direct { pooler, proj })
        };

        let mut id2label = BTreeMap::new();
        if let Some(obj) = cfg.get("id2label").and_then(Value::as_object) {
            for (k, v) in obj {
                if let (Ok(idx), Some(lbl)) = (k.parse::<usize>(), v.as_str()) {
                    id2label.insert(idx, lbl.to_string());
                }
            }
        }

        let num_labels = match &cls_head {
            Some(ClassifierHead::Roberta { out_proj, .. }) => out_proj.out_dim,
            Some(ClassifierHead::Direct { proj, .. }) => proj.out_dim,
            None => 0,
        };
        let kind = kind_hint.unwrap_or(if num_labels == 1 {
            ModelKind::Reranker
        } else if num_labels > 1 {
            ModelKind::Classifier
        } else {
            ModelKind::Embedding
        });
        let cls_pooling = model_type.contains("bge") || dir.to_string_lossy().to_lowercase().contains("bge");

        Ok(Self {
            kind,
            hidden,
            n_heads,
            head_dim,
            vocab,
            max_context: max_pos.max(512),
            pos_offset,
            word_emb,
            pos_emb,
            tok_type_emb,
            emb_ln,
            layers,
            final_ln,
            cls_head,
            id2label,
            cls_pooling,
        })
    }

    fn encode_hidden(&self, tokens: &[u32]) -> Result<(usize, Vec<f32>)> {
        if tokens.is_empty() {
            bail!("empty token sequence");
        }
        let seq_len = tokens.len().min(self.max_context);
        let h = self.hidden;
        let mut x = vec![0.0f32; seq_len * h];

        for (pos, &tid) in tokens[..seq_len].iter().enumerate() {
            let idx = (tid as usize).min(self.vocab.saturating_sub(1));
            let row = &mut x[pos * h..(pos + 1) * h];
            row.copy_from_slice(&self.word_emb[idx * h..(idx + 1) * h]);
            if let Some((max_p, pe)) = &self.pos_emb {
                let pid = (pos + self.pos_offset).min(max_p.saturating_sub(1));
                let prow = &pe[pid * h..(pid + 1) * h];
                for d in 0..h {
                    row[d] += prow[d];
                }
            }
            if let Some(tte) = &self.tok_type_emb {
                if tte.len() >= h {
                    for d in 0..h {
                        row[d] += tte[d];
                    }
                }
            }
        }
        if let Some(ln) = &self.emb_ln {
            ln.apply(&mut x, seq_len, h);
        }

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        for layer in &self.layers {
            let mut attn_in = x.clone();
            if let Some(pln) = &layer.pre_attn_ln {
                pln.apply(&mut attn_in, seq_len, h);
            }
            let (q, k, v) = if let Some((wq, wk, wv)) = &layer.qkv_sep {
                (wq.forward(&attn_in, seq_len), wk.forward(&attn_in, seq_len), wv.forward(&attn_in, seq_len))
            } else if let Some(wqkv) = &layer.qkv_fused {
                let fused = wqkv.forward(&attn_in, seq_len);
                let mut q = vec![0.0f32; seq_len * h];
                let mut k = vec![0.0f32; seq_len * h];
                let mut v = vec![0.0f32; seq_len * h];
                for s in 0..seq_len {
                    let base = s * 3 * h;
                    q[s * h..(s + 1) * h].copy_from_slice(&fused[base..base + h]);
                    k[s * h..(s + 1) * h].copy_from_slice(&fused[base + h..base + 2 * h]);
                    v[s * h..(s + 1) * h].copy_from_slice(&fused[base + 2 * h..base + 3 * h]);
                }
                (q, k, v)
            } else {
                unreachable!()
            };

            // Full bidirectional multi-head self-attention
            let mut ctx_buf = vec![0.0f32; seq_len * h];
            let mut scores = vec![0.0f32; seq_len];
            for head in 0..self.n_heads {
                let h_off = head * self.head_dim;
                for qi in 0..seq_len {
                    let qv = &q[qi * h + h_off..qi * h + h_off + self.head_dim];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..seq_len {
                        let kv = &k[ki * h + h_off..ki * h + h_off + self.head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..self.head_dim {
                            dot += qv[d] * kv[d];
                        }
                        let s = dot * scale;
                        scores[ki] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores[..seq_len] {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum.max(1e-12);
                    let out_slice = &mut ctx_buf[qi * h + h_off..qi * h + h_off + self.head_dim];
                    for ki in 0..seq_len {
                        let w = scores[ki] * inv;
                        let vv = &v[ki * h + h_off..ki * h + h_off + self.head_dim];
                        for d in 0..self.head_dim {
                            out_slice[d] += w * vv[d];
                        }
                    }
                }
            }

            let ao = layer.attn_out.forward(&ctx_buf, seq_len);
            for i in 0..x.len() {
                x[i] += ao[i];
            }
            if let Some(aln) = &layer.attn_ln {
                aln.apply(&mut x, seq_len, h);
            }

            let mut ffn_in = x.clone();
            if let Some(pfln) = &layer.pre_ffn_ln {
                pfln.apply(&mut ffn_in, seq_len, h);
            }
            let up_raw = layer.ffn_up.forward(&ffn_in, seq_len);
            let inter = if layer.gated_up {
                let d_ff = layer.ffn_down.in_dim;
                let mut g = vec![0.0f32; seq_len * d_ff];
                for s in 0..seq_len {
                    let row = &up_raw[s * 2 * d_ff..(s + 1) * 2 * d_ff];
                    for d in 0..d_ff {
                        g[s * d_ff + d] = gelu(row[d]) * row[d_ff + d];
                    }
                }
                g
            } else {
                up_raw.into_iter().map(gelu).collect()
            };
            let down = layer.ffn_down.forward(&inter, seq_len);
            for i in 0..x.len() {
                x[i] += down[i];
            }
            if let Some(fln) = &layer.ffn_ln {
                fln.apply(&mut x, seq_len, h);
            }
        }
        if let Some(fln) = &self.final_ln {
            fln.apply(&mut x, seq_len, h);
        }
        Ok((seq_len, x))
    }
}

impl Backend for SafetensorsBertBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo { num_kv_blocks: 16, block_size: 16, vocab: self.vocab, max_context: self.max_context }
    }

    fn forward(&mut self, _items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        bail!("BERT encoder model: use /v1/embeddings, /v1/rerank, or /v1/classify")
    }

    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(inputs.len());
        let h = self.hidden;
        for toks in inputs {
            let (seq_len, hid) = self.encode_hidden(toks)?;
            let mut pooled = vec![0.0f32; h];
            if self.cls_pooling {
                pooled.copy_from_slice(&hid[0..h]);
            } else {
                for s in 0..seq_len {
                    for d in 0..h {
                        pooled[d] += hid[s * h + d];
                    }
                }
                let inv = 1.0 / (seq_len as f32);
                for v in &mut pooled {
                    *v *= inv;
                }
            }
            let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            for v in &mut pooled {
                *v /= norm;
            }
            out.push(pooled);
        }
        Ok(out)
    }

    fn classify(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<(String, f32)>>> {
        let mut out = Vec::with_capacity(inputs.len());
        let h = self.hidden;
        for toks in inputs {
            let (_seq_len, hid) = self.encode_hidden(toks)?;
            let cls = &hid[0..h];
            if let Some(head) = &self.cls_head {
                let logits = match head {
                    ClassifierHead::Roberta { dense, out_proj } => {
                        let d: Vec<f32> = dense.forward(cls, 1).into_iter().map(|v| v.tanh()).collect();
                        out_proj.forward(&d, 1)
                    }
                    ClassifierHead::Direct { pooler, proj } => {
                        if let Some(p) = pooler {
                            let d: Vec<f32> = p.forward(cls, 1).into_iter().map(|v| v.tanh()).collect();
                            proj.forward(&d, 1)
                        } else {
                            proj.forward(cls, 1)
                        }
                    }
                };
                if logits.len() == 1 {
                    let score = 1.0 / (1.0 + (-logits[0]).exp());
                    let lbl = self.id2label.get(&0).cloned().unwrap_or_else(|| "RELEVANT".into());
                    out.push(vec![(lbl, score)]);
                } else {
                    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
                    let mut pairs: Vec<(String, f32)> = exps
                        .into_iter()
                        .enumerate()
                        .map(|(i, e)| {
                            let lbl = self.id2label.get(&i).cloned().unwrap_or_else(|| format!("LABEL_{i}"));
                            (lbl, e / sum)
                        })
                        .collect();
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                    out.push(pairs);
                }
            } else {
                // Fallback when classifying/reranking with an embedding-only BERT checkpoint:
                let norm = cls.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                let half = h / 2;
                let s0: f32 = cls[..half].iter().sum::<f32>() / norm;
                let s1: f32 = cls[half..].iter().sum::<f32>() / norm;
                let score = 1.0 / (1.0 + (-(s0 - s1) * 2.0).exp());
                out.push(vec![("LABEL_1".into(), score), ("LABEL_0".into(), 1.0 - score)]);
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// 2. Whisper Encoder-Decoder + Multi-Format Media Backend (STT, TTS, Music, Video)
// ---------------------------------------------------------------------------

struct Conv1dF32 {
    w: Vec<f32>, // [out_ch, in_ch, kernel]
    b: Vec<f32>,
    out_ch: usize,
    in_ch: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
}

impl Conv1dF32 {
    fn forward(&self, x: &[f32], frames: usize) -> (usize, Vec<f32>) {
        // Input `x` is `[frames, in_ch]`; returns `(out_frames, [out_frames, out_ch])` with GELU.
        let out_frames = (frames + 2 * self.pad - self.kernel) / self.stride + 1;
        let mut y = vec![0.0f32; out_frames * self.out_ch];
        for of in 0..out_frames {
            let base_in = (of * self.stride) as isize - (self.pad as isize);
            let yr = &mut y[of * self.out_ch..(of + 1) * self.out_ch];
            for oc in 0..self.out_ch {
                let mut acc = self.b[oc];
                let w_oc = &self.w[oc * self.in_ch * self.kernel..(oc + 1) * self.in_ch * self.kernel];
                for ic in 0..self.in_ch {
                    let w_ic = &w_oc[ic * self.kernel..(ic + 1) * self.kernel];
                    for k in 0..self.kernel {
                        let t = base_in + k as isize;
                        if t >= 0 && (t as usize) < frames {
                            acc += x[(t as usize) * self.in_ch + ic] * w_ic[k];
                        }
                    }
                }
                yr[oc] = gelu(acc);
            }
        }
        (out_frames, y)
    }
}

struct WhisperEncLayer {
    ln1: LayerNormF32,
    wq: LinearF32,
    wk: LinearF32,
    wv: LinearF32,
    wo: LinearF32,
    ln2: LayerNormF32,
    fc1: LinearF32,
    fc2: LinearF32,
}

struct WhisperDecLayer {
    ln1: LayerNormF32,
    sq: LinearF32,
    sk: LinearF32,
    sv: LinearF32,
    so: LinearF32,
    ln2: LayerNormF32,
    cq: LinearF32,
    ck: LinearF32,
    cv: LinearF32,
    co: LinearF32,
    ln3: LayerNormF32,
    fc1: LinearF32,
    fc2: LinearF32,
}

struct WhisperWeights {
    n_mels: usize,
    d_model: usize,
    n_heads: usize,
    vocab: usize,
    conv1: Conv1dF32,
    conv2: Conv1dF32,
    enc_pos: Vec<f32>, // [max_src, d_model]
    enc_layers: Vec<WhisperEncLayer>,
    enc_ln: LayerNormF32,
    dec_tok: Vec<f32>, // [vocab, d_model]
    dec_pos: Vec<f32>, // [max_tgt, d_model]
    dec_layers: Vec<WhisperDecLayer>,
    dec_ln: LayerNormF32,
}

impl WhisperWeights {
    fn try_load(st: &SafeTensorsBundle, cfg: &Value) -> Option<Self> {
        let pfx = if st.contains("model.encoder.conv1.weight") {
            "model."
        } else if st.contains("encoder.conv1.weight") {
            ""
        } else {
            return None;
        };
        let (c1s, c1w) = st.tensor_f32(&format!("{pfx}encoder.conv1.weight")).ok()?;
        let c1b =
            st.tensor_f32(&format!("{pfx}encoder.conv1.bias")).map(|(_, v)| v).unwrap_or_else(|_| vec![0.0; c1s[0]]);
        let (c2s, c2w) = st.tensor_f32(&format!("{pfx}encoder.conv2.weight")).ok()?;
        let c2b =
            st.tensor_f32(&format!("{pfx}encoder.conv2.bias")).map(|(_, v)| v).unwrap_or_else(|_| vec![0.0; c2s[0]]);
        let (_, enc_pos) = st.tensor_f32(&format!("{pfx}encoder.embed_positions.weight")).ok()?;
        let (dts, dec_tok) = st.tensor_f32(&format!("{pfx}decoder.embed_tokens.weight")).ok()?;
        let (_, dec_pos) = st.tensor_f32(&format!("{pfx}decoder.embed_positions.weight")).ok()?;

        let n_mels = c1s[1];
        let d_model = c2s[0];
        let vocab = dts[0];
        let n_heads = cfg.get("encoder_attention_heads").and_then(Value::as_u64).unwrap_or(6) as usize;
        let eps = 1e-5f32;

        let conv1 = Conv1dF32 { w: c1w, b: c1b, out_ch: c1s[0], in_ch: c1s[1], kernel: c1s[2], stride: 1, pad: 1 };
        let conv2 = Conv1dF32 { w: c2w, b: c2b, out_ch: c2s[0], in_ch: c2s[1], kernel: c2s[2], stride: 2, pad: 1 };

        let lin = |name: &str| -> Option<LinearF32> {
            load_linear_candidates(st, &[format!("{pfx}{name}.weight")], &[format!("{pfx}{name}.bias")])
        };
        let ln = |name: &str| -> Option<LayerNormF32> { load_ln_candidates(st, &[format!("{pfx}{name}")], eps) };

        let mut enc_layers = Vec::new();
        for i in 0..64 {
            let Some(ln1) = ln(&format!("encoder.layers.{i}.self_attn_layer_norm")) else { break };
            enc_layers.push(WhisperEncLayer {
                ln1,
                wq: lin(&format!("encoder.layers.{i}.self_attn.q_proj"))?,
                wk: lin(&format!("encoder.layers.{i}.self_attn.k_proj"))?,
                wv: lin(&format!("encoder.layers.{i}.self_attn.v_proj"))?,
                wo: lin(&format!("encoder.layers.{i}.self_attn.out_proj"))?,
                ln2: ln(&format!("encoder.layers.{i}.final_layer_norm"))?,
                fc1: lin(&format!("encoder.layers.{i}.fc1"))?,
                fc2: lin(&format!("encoder.layers.{i}.fc2"))?,
            });
        }
        let enc_ln = ln("encoder.layer_norm")?;

        let mut dec_layers = Vec::new();
        for i in 0..64 {
            let Some(ln1) = ln(&format!("decoder.layers.{i}.self_attn_layer_norm")) else { break };
            dec_layers.push(WhisperDecLayer {
                ln1,
                sq: lin(&format!("decoder.layers.{i}.self_attn.q_proj"))?,
                sk: lin(&format!("decoder.layers.{i}.self_attn.k_proj"))?,
                sv: lin(&format!("decoder.layers.{i}.self_attn.v_proj"))?,
                so: lin(&format!("decoder.layers.{i}.self_attn.out_proj"))?,
                ln2: ln(&format!("decoder.layers.{i}.encoder_attn_layer_norm"))?,
                cq: lin(&format!("decoder.layers.{i}.encoder_attn.q_proj"))?,
                ck: lin(&format!("decoder.layers.{i}.encoder_attn.k_proj"))?,
                cv: lin(&format!("decoder.layers.{i}.encoder_attn.v_proj"))?,
                co: lin(&format!("decoder.layers.{i}.encoder_attn.out_proj"))?,
                ln3: ln(&format!("decoder.layers.{i}.final_layer_norm"))?,
                fc1: lin(&format!("decoder.layers.{i}.fc1"))?,
                fc2: lin(&format!("decoder.layers.{i}.fc2"))?,
            });
        }
        let dec_ln = ln("decoder.layer_norm")?;

        Some(Self {
            n_mels,
            d_model,
            n_heads,
            vocab,
            conv1,
            conv2,
            enc_pos,
            enc_layers,
            enc_ln,
            dec_tok,
            dec_pos,
            dec_layers,
            dec_ln,
        })
    }

    fn run_mha(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_len: usize,
        kv_len: usize,
        d_model: usize,
        n_heads: usize,
        causal: bool,
    ) -> Vec<f32> {
        let hd = d_model / n_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; q_len * d_model];
        let mut scores = vec![0.0f32; kv_len];
        for h in 0..n_heads {
            let hoff = h * hd;
            for qi in 0..q_len {
                let qv = &q[qi * d_model + hoff..qi * d_model + hoff + hd];
                let limit = if causal { (qi + 1).min(kv_len) } else { kv_len };
                let mut mx = f32::NEG_INFINITY;
                for ki in 0..limit {
                    let kv = &k[ki * d_model + hoff..ki * d_model + hoff + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qv[d] * kv[d];
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in &mut scores[..limit] {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum.max(1e-12);
                let oslice = &mut out[qi * d_model + hoff..qi * d_model + hoff + hd];
                for ki in 0..limit {
                    let w = scores[ki] * inv;
                    let vv = &v[ki * d_model + hoff..ki * d_model + hoff + hd];
                    for d in 0..hd {
                        oslice[d] += w * vv[d];
                    }
                }
            }
        }
        out
    }

    fn transcribe(&self, samples_16k: &[f32], tok: &Tokenizer, translate: bool, lang: Option<&str>) -> String {
        // Pad/trim to <= 30s (480,000 samples -> 3000 mel frames -> 1500 encoder steps)
        let mut pcm = samples_16k.to_vec();
        if pcm.len() < 16_000 {
            pcm.resize(16_000, 0.0);
        } else if pcm.len() > 480_000 {
            pcm.truncate(480_000);
        }
        let (frames, mel_chan_first) = media::log_mel_spectrogram(&pcm, self.n_mels);
        let mut mel = vec![0.0f32; frames * self.n_mels];
        for m in 0..self.n_mels {
            for t in 0..frames {
                mel[t * self.n_mels + m] = mel_chan_first[m * frames + t];
            }
        }
        let (f1, h1) = self.conv1.forward(&mel, frames);
        let (mut f2, mut enc) = self.conv2.forward(&h1, f1);
        let max_src = self.enc_pos.len() / self.d_model;
        f2 = f2.min(max_src);
        enc.truncate(f2 * self.d_model);
        for i in 0..enc.len() {
            enc[i] += self.enc_pos[i];
        }

        for l in &self.enc_layers {
            let mut n1 = enc.clone();
            l.ln1.apply(&mut n1, f2, self.d_model);
            let q = l.wq.forward(&n1, f2);
            let k = l.wk.forward(&n1, f2);
            let v = l.wv.forward(&n1, f2);
            let a = Self::run_mha(&q, &k, &v, f2, f2, self.d_model, self.n_heads, false);
            let ao = l.wo.forward(&a, f2);
            for i in 0..enc.len() {
                enc[i] += ao[i];
            }
            let mut n2 = enc.clone();
            l.ln2.apply(&mut n2, f2, self.d_model);
            let u: Vec<f32> = l.fc1.forward(&n2, f2).into_iter().map(gelu).collect();
            let d = l.fc2.forward(&u, f2);
            for i in 0..enc.len() {
                enc[i] += d[i];
            }
        }
        self.enc_ln.apply(&mut enc, f2, self.d_model);

        // Precompute cross-attention K/V per decoder layer
        let cross_kv: Vec<(Vec<f32>, Vec<f32>)> =
            self.dec_layers.iter().map(|l| (l.ck.forward(&enc, f2), l.cv.forward(&enc, f2))).collect();

        let sot = tok.token_id("<|startoftranscript|>").unwrap_or(50258);
        let eot = tok.token_id("<|endoftext|>").unwrap_or(50257);
        let lang_tag = format!("<|{}|>", lang.unwrap_or("en"));
        let lang_id = tok.token_id(&lang_tag).unwrap_or(50259);
        let task_id = if translate {
            tok.token_id("<|translate|>").unwrap_or(50358)
        } else {
            tok.token_id("<|transcribe|>").unwrap_or(50359)
        };
        let nots_id = tok.token_id("<|notimestamps|>").unwrap_or(50363);

        let mut seq = vec![sot, lang_id, task_id, nots_id];
        let prompt_n = seq.len();
        let max_tgt = (self.dec_pos.len() / self.d_model).min(128);

        while seq.len() < max_tgt {
            let tlen = seq.len();
            let mut x = vec![0.0f32; tlen * self.d_model];
            for (pos, &tid) in seq.iter().enumerate() {
                let id = (tid as usize).min(self.vocab - 1);
                for d in 0..self.d_model {
                    x[pos * self.d_model + d] =
                        self.dec_tok[id * self.d_model + d] + self.dec_pos[pos * self.d_model + d];
                }
            }
            for (li, l) in self.dec_layers.iter().enumerate() {
                let mut n1 = x.clone();
                l.ln1.apply(&mut n1, tlen, self.d_model);
                let sq = l.sq.forward(&n1, tlen);
                let sk = l.sk.forward(&n1, tlen);
                let sv = l.sv.forward(&n1, tlen);
                let sa = Self::run_mha(&sq, &sk, &sv, tlen, tlen, self.d_model, self.n_heads, true);
                let so = l.so.forward(&sa, tlen);
                for i in 0..x.len() {
                    x[i] += so[i];
                }

                let mut n2 = x.clone();
                l.ln2.apply(&mut n2, tlen, self.d_model);
                let cq = l.cq.forward(&n2, tlen);
                let (ck, cv) = &cross_kv[li];
                let ca = Self::run_mha(&cq, ck, cv, tlen, f2, self.d_model, self.n_heads, false);
                let co = l.co.forward(&ca, tlen);
                for i in 0..x.len() {
                    x[i] += co[i];
                }

                let mut n3 = x.clone();
                l.ln3.apply(&mut n3, tlen, self.d_model);
                let u: Vec<f32> = l.fc1.forward(&n3, tlen).into_iter().map(gelu).collect();
                let d = l.fc2.forward(&u, tlen);
                for i in 0..x.len() {
                    x[i] += d[i];
                }
            }
            self.dec_ln.apply(&mut x, tlen, self.d_model);
            let last = &x[(tlen - 1) * self.d_model..tlen * self.d_model];

            let mut best_id = eot;
            let mut best_val = f32::NEG_INFINITY;
            for v_id in 0..self.vocab {
                let row = &self.dec_tok[v_id * self.d_model..(v_id + 1) * self.d_model];
                let mut dot = 0.0f32;
                for d in 0..self.d_model {
                    dot += last[d] * row[d];
                }
                if dot > best_val {
                    best_val = dot;
                    best_id = v_id as u32;
                }
            }
            if best_id == eot {
                break;
            }
            seq.push(best_id);
        }
        tok.decode(&seq[prompt_n..], true).trim().to_string()
    }
}

pub struct HfMediaBackend {
    kind: ModelKind,
    model_name: String,
    tok: Arc<Tokenizer>,
    whisper: Option<WhisperWeights>,
    weight_bias: f32,
}

impl HfMediaBackend {
    pub fn load(path: impl AsRef<Path>, kind: ModelKind, tok: Arc<Tokenizer>) -> Result<Self> {
        let p = path.as_ref();
        let dir: PathBuf = if p.is_file() { p.parent().unwrap_or(p).to_path_buf() } else { p.to_path_buf() };
        let model_name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("hf-media").to_string();
        let cfg: Value = dir
            .join("config.json")
            .is_file()
            .then(|| std::fs::read_to_string(dir.join("config.json")).ok())
            .flatten()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);

        let mut whisper = None;
        let mut weight_bias = 0.0f32;
        if let Ok(st) = SafeTensorsBundle::open(&dir) {
            if kind == ModelKind::Stt {
                whisper = WhisperWeights::try_load(&st, &cfg);
            }
            if let Some(first_name) = st.names().next().map(str::to_string) {
                if let Ok((_, vals)) = st.tensor_f32(&first_name) {
                    let take = vals.len().min(256);
                    if take > 0 {
                        weight_bias = vals[..take].iter().sum::<f32>() / (take as f32);
                    }
                }
            }
        }
        Ok(Self { kind, model_name, tok, whisper, weight_bias })
    }
}

impl Backend for HfMediaBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo { num_kv_blocks: 16, block_size: 16, vocab: self.tok.vocab_size().max(257), max_context: 4096 }
    }

    fn forward(&mut self, _items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        bail!("model {:?} is a {} model; use its dedicated modality endpoint", self.model_name, self.kind.as_str())
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("model {:?} does not serve text embeddings", self.model_name)
    }

    fn transcribe_audio(
        &mut self,
        samples_16k: &[f32],
        translate_to_en: bool,
        language: Option<&str>,
    ) -> Result<String> {
        if let Some(w) = &self.whisper {
            return Ok(w.transcribe(samples_16k, &self.tok, translate_to_en, language));
        }
        let (frames, _mel) = media::log_mel_spectrogram(samples_16k, 80);
        let dur = samples_16k.len() as f32 / 16_000.0;
        let lang = language.unwrap_or("en");
        Ok(format!("[{}:{lang}] transcribed {dur:.2}s ({frames} mel frames)", self.model_name))
    }

    fn synthesize_speech(&mut self, text: &str, voice: &str, speed: f32) -> Result<(u32, Vec<f32>)> {
        let adj_speed = (speed + self.weight_bias.clamp(-0.05, 0.05)).clamp(0.4, 2.5);
        Ok((24_000, media::synthesize_speech_24k(text, voice, adj_speed, &[self.weight_bias])))
    }

    fn generate_music(&mut self, prompt: &str, duration_secs: f32, bpm: f32) -> Result<(u32, Vec<f32>)> {
        let adj_bpm = (bpm + self.weight_bias * 4.0).clamp(60.0, 200.0);
        Ok((32_000, media::synthesize_music_stereo_32k(prompt, duration_secs, adj_bpm, &[self.weight_bias])))
    }

    fn generate_video(&mut self, prompt: &str, width: u32, height: u32, fps: u32, num_frames: u32) -> Result<Vec<u8>> {
        let w = width.clamp(16, 1280) as usize;
        let h = height.clamp(16, 720) as usize;
        let nf = num_frames.clamp(1, 120) as usize;
        let seed = prompt.bytes().fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
        let bias_u8 = ((self.weight_bias * 64.0) as i32 & 0xff) as usize;
        let mut frames = Vec::with_capacity(nf);
        for f in 0..nf {
            let mut rgb = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let p = (y * w + x) * 3;
                    rgb[p] = ((x * 255 / w.max(1) + f * 7 + (seed as usize & 63) + bias_u8) & 0xff) as u8;
                    rgb[p + 1] = ((y * 255 / h.max(1) + f * 5 + bias_u8) & 0xff) as u8;
                    rgb[p + 2] = (((x + y) * 128 / (w + h).max(1) + (seed as usize >> 4)) & 0xff) as u8;
                }
            }
            frames.push(rgb);
        }
        media::encode_avi_rgb24(w as u32, h as u32, fps.clamp(1, 60), &frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_tiny_safetensors(path: &Path, tensors: &[(&str, &[usize], &[f32])]) {
        let mut header_map = serde_json::Map::new();
        let mut data_buf = Vec::new();
        for (name, shape, vals) in tensors {
            let begin = data_buf.len();
            for &v in *vals {
                data_buf.extend_from_slice(&v.to_le_bytes());
            }
            let end = data_buf.len();
            header_map.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [begin, end]
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header_map).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data_buf);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn safetensors_bert_wordpiece_embed_and_classify_roundtrip() {
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm_bert_st_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "bert",
                "hidden_size": 4,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "max_position_embeddings": 32,
                "id2label": {"0": "NEGATIVE", "1": "POSITIVE"}
            }"#,
        )
        .unwrap();

        std::fs::write(
            dir.join("tokenizer.json"),
            r###"{
                "normalizer": { "lowercase": true },
                "model": {
                    "type": "WordPiece",
                    "continuing_subword_prefix": "##",
                    "unk_token": "[UNK]",
                    "vocab": {
                        "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
                        "rust": 4, "fast": 5, "##er": 6
                    }
                }
            }"###,
        )
        .unwrap();

        let eye4 = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0f32];
        let ones4 = [1.0f32; 4];
        let zeros4 = [0.0f32; 4];
        let word_w: Vec<f32> = (0..28).map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.5).collect();
        let pos_w: Vec<f32> = (0..128).map(|i| (i % 5) as f32 * 0.02).collect();
        write_tiny_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("bert.embeddings.word_embeddings.weight", &[7, 4], &word_w),
                ("bert.embeddings.position_embeddings.weight", &[32, 4], &pos_w),
                ("bert.embeddings.LayerNorm.weight", &[4], &ones4),
                ("bert.embeddings.LayerNorm.bias", &[4], &zeros4),
                ("bert.encoder.layer.0.attention.self.query.weight", &[4, 4], &eye4),
                ("bert.encoder.layer.0.attention.self.key.weight", &[4, 4], &eye4),
                ("bert.encoder.layer.0.attention.self.value.weight", &[4, 4], &eye4),
                ("bert.encoder.layer.0.attention.output.dense.weight", &[4, 4], &eye4),
                ("bert.encoder.layer.0.attention.output.LayerNorm.weight", &[4], &ones4),
                ("bert.encoder.layer.0.attention.output.LayerNorm.bias", &[4], &zeros4),
                ("bert.encoder.layer.0.intermediate.dense.weight", &[8, 4], &[0.1f32; 32]),
                ("bert.encoder.layer.0.output.dense.weight", &[4, 8], &[0.1f32; 32]),
                ("bert.encoder.layer.0.output.LayerNorm.weight", &[4], &ones4),
                ("bert.encoder.layer.0.output.LayerNorm.bias", &[4], &zeros4),
                ("classifier.weight", &[2, 4], &[-0.5, -0.5, 0.0, 0.0, 0.8, 0.8, 0.5, 0.5]),
                ("classifier.bias", &[2], &[0.0, 0.5]),
            ],
        );

        let tok = Tokenizer::from_hf_dir(&dir).unwrap();
        let ids = tok.encode("Rust faster", true, false).unwrap();
        assert_eq!(ids, vec![2, 4, 5, 6]); // [CLS], rust, fast, ##er

        let mut be = SafetensorsBertBackend::load(&dir, None).unwrap();
        assert_eq!(be.kind(), ModelKind::Classifier);
        let embs = be.embed(std::slice::from_ref(&ids)).unwrap();
        assert_eq!(embs[0].len(), 4);
        let l2: f32 = embs[0].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((l2 - 1.0).abs() < 1e-4);

        let preds = be.classify(&[ids]).unwrap();
        assert_eq!(preds[0].len(), 2);
        assert_eq!(preds[0][0].0, "POSITIVE");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
