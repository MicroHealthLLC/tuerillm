//! Xiaomi MiMo-V2.x (`mimo2`) attention extras on top of the generic CPU forward.
//!
//! Port of llama.cpp `src/models/mimo2.cpp` (`llama_model_mimo2::graph`): fused `attn_qkv` laid out
//! `[q (64 heads x hd_k) | k (n_kv x hd_k) | v (n_kv x hd_v)]`, `hd_k = 192 != hd_v = 128`, partial NEOX RoPE over
//! the first `rope.dimension_count` dims of each head, per-head attention sinks (`attn_sinks.weight`, an extra softmax
//! logit with a zero value), sliding-window layers using `rope.freq_base_swa`, and a final `attention.value_scale`
//! multiplier on the attention output projection. Dense layer 0 and the sigmoid-routed MoE layers are the generic paths.
//!
//! The KV cache keeps one width: V is zero-padded from `hd_v` to `hd_k` per head (the same trick as the MLA path), and the
//! attention output is compacted back to `hd_v` per head before `attn_output`.

use anyhow::Result;
use tllm_gguf::Gguf;

use super::load_opt_f32_vec;
use crate::config::{DesktopModelConfig, Family};

pub(crate) struct MimoAttn {
    /// Per query head sink logit (`blk.N.attn_sinks.weight`); absent on the dense-global layers.
    pub sinks: Option<Vec<f32>>,
    pub v_dim: usize,
    pub value_scale: f32,
}

impl MimoAttn {
    pub(crate) fn load(g: &Gguf, cfg: &DesktopModelConfig, p: &str) -> Result<Option<Self>> {
        if cfg.family != Family::Mimo2 {
            return Ok(None);
        }
        let sinks = load_opt_f32_vec(g, &format!("{p}.attn_sinks.weight"))?;
        if let Some(s) = &sinks {
            anyhow::ensure!(
                s.len() == cfg.n_q_heads,
                "{p}.attn_sinks has {} entries, expected {}",
                s.len(),
                cfg.n_q_heads
            );
        }
        anyhow::ensure!(
            cfg.v_head_dim <= cfg.head_dim,
            "mimo2: v head dim {} > k head dim {}",
            cfg.v_head_dim,
            cfg.head_dim
        );
        Ok(Some(Self { sinks, v_dim: cfg.v_head_dim, value_scale: cfg.attn_value_scale }))
    }

    /// Causal attention with sinks over the padded caches (`[len, n_kvh, hd]`); returns `[t_n, n_qh, hd]` (V pad dims are 0).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention(
        &self,
        cfg: &DesktopModelConfig,
        q: &[f32],
        k_hist: &[f32],
        v_hist: &[f32],
        t_n: usize,
        start_pos: usize,
        n_qh: usize,
        n_kvh: usize,
        window: Option<usize>,
    ) -> Vec<f32> {
        let hd = cfg.head_dim;
        let group = (n_qh / n_kvh.max(1)).max(1);
        let mut out = vec![0.0f32; t_n * n_qh * hd];
        for ti in 0..t_n {
            let abs = start_pos + ti;
            let k_start = window.map_or(0, |w| abs.saturating_sub(w.saturating_sub(1)));
            let k_end = abs + 1;
            for qh in 0..n_qh {
                let kvh = (qh / group).min(n_kvh - 1);
                let qv = &q[(ti * n_qh + qh) * hd..(ti * n_qh + qh + 1) * hd];
                let mut scores: Vec<f32> = (k_start..k_end)
                    .map(|kp| {
                        let kv = &k_hist[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                        qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * cfg.attn_scale
                    })
                    .collect();
                let sink = self.sinks.as_ref().map(|s| s[qh]);
                let mut mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if let Some(s) = sink {
                    mx = mx.max(s);
                }
                let mut sum = sink.map_or(0.0, |s| (s - mx).exp());
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum.max(1e-30);
                let dst = &mut out[(ti * n_qh + qh) * hd..(ti * n_qh + qh + 1) * hd];
                for (si, kp) in (k_start..k_end).enumerate() {
                    let pr = scores[si] * inv;
                    let vv = &v_hist[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                    for d in 0..self.v_dim {
                        dst[d] += pr * vv[d];
                    }
                }
            }
        }
        out
    }

    /// `[t_n, n_qh, hd]` -> `[t_n, n_qh * v_dim]` (drop the V padding).
    pub(crate) fn compact(&self, o: &[f32], t_n: usize, n_qh: usize, hd: usize) -> Vec<f32> {
        let mut r = Vec::with_capacity(t_n * n_qh * self.v_dim);
        for row in o.chunks_exact(hd).take(t_n * n_qh) {
            r.extend_from_slice(&row[..self.v_dim]);
        }
        r
    }
}
