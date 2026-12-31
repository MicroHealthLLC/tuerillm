//! Synthetic tiny MiMo-V2 (`mimo2`) GGUF builder and CPU consistency tests.

use super::qwen4_test::item;
use super::*;
use tllm_gguf::write::Builder;
use tllm_gguf::Value;

pub(crate) const HIDDEN: usize = 32;
pub(crate) const VOCAB: usize = 24;
const NQ: usize = 4;
const HD_K: usize = 16;
const HD_V: usize = 8;
const ROPE: usize = 8;
const NEXP: usize = 4;
const FF: usize = 24;
const FF_EXP: usize = 16;
const WINDOW: usize = 3;
/// `[dense global (no sinks), MoE sliding-window, MoE global]`.
pub(crate) const N_LAYERS: usize = 3;
const KV: [usize; N_LAYERS] = [2, 1, 2];
const SWA: [bool; N_LAYERS] = [false, true, false];

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn build_synthetic_mimo2_gguf(tag: &str) -> std::path::PathBuf {
    let pat = |len: usize, seed: f32| -> Vec<f32> {
        (0..len).map(|i| (((i as f32 + seed) * 0.37).cos()) * 0.18 + 0.03 * ((i as f32 * seed).sin())).collect()
    };
    let mut b = Builder::new()
        .kv("general.architecture", Value::String("mimo2".into()))
        .kv("mimo2.block_count", Value::U32(N_LAYERS as u32))
        .kv("mimo2.embedding_length", Value::U32(HIDDEN as u32))
        .kv("mimo2.context_length", Value::U32(256))
        .kv("mimo2.vocab_size", Value::U32(VOCAB as u32))
        .kv("mimo2.feed_forward_length", Value::U32(FF as u32))
        .kv("mimo2.attention.head_count", Value::U32(NQ as u32))
        .kv("mimo2.attention.head_count_kv", Value::Array(KV.iter().map(|&k| Value::U32(k as u32)).collect()))
        .kv("mimo2.attention.key_length", Value::U32(HD_K as u32))
        .kv("mimo2.attention.value_length", Value::U32(HD_V as u32))
        .kv("mimo2.attention.layer_norm_rms_epsilon", Value::F32(1e-6))
        .kv("mimo2.attention.sliding_window", Value::U32(WINDOW as u32))
        .kv(
            "mimo2.attention.sliding_window_pattern",
            Value::Array(SWA.iter().map(|&s| Value::U8(u8::from(s))).collect()),
        )
        .kv("mimo2.attention.value_scale", Value::F32(0.707))
        .kv("mimo2.rope.dimension_count", Value::U32(ROPE as u32))
        .kv("mimo2.rope.freq_base", Value::F32(1.0e7))
        .kv("mimo2.rope.freq_base_swa", Value::F32(10000.0))
        .kv("mimo2.expert_count", Value::U32(NEXP as u32))
        .kv("mimo2.expert_used_count", Value::U32(2))
        .kv("mimo2.expert_feed_forward_length", Value::U32(FF_EXP as u32))
        .kv("mimo2.expert_gating_func", Value::U32(2));
    let mut seed = 1.0f32;
    let mut w = |b: Builder, name: &str, dims: &[u64]| -> Builder {
        seed += 1.0;
        let n: usize = dims.iter().map(|&d| d as usize).product();
        b.tensor(name, dims, GgmlType::F32, f32_bytes(&pat(n, seed)))
    };
    let ones = |n: usize| f32_bytes(&vec![1.0f32; n]);
    b = w(b, "token_embd.weight", &[HIDDEN as u64, VOCAB as u64]);
    b = w(b, "output.weight", &[HIDDEN as u64, VOCAB as u64]);
    b = b.tensor("output_norm.weight", &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
    #[allow(clippy::needless_range_loop)]
    for l in 0..N_LAYERS {
        let p = format!("blk.{l}");
        b = b.tensor(&format!("{p}.attn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
        b = b.tensor(&format!("{p}.ffn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
        let qkv = NQ * HD_K + KV[l] * HD_K + KV[l] * HD_V;
        b = w(b, &format!("{p}.attn_qkv.weight"), &[HIDDEN as u64, qkv as u64]);
        b = w(b, &format!("{p}.attn_output.weight"), &[(NQ * HD_V) as u64, HIDDEN as u64]);
        if l > 0 {
            let sinks: Vec<f32> = (0..NQ).map(|h| -1.0 + 0.9 * h as f32).collect();
            b = b.tensor(&format!("{p}.attn_sinks.weight"), &[NQ as u64], GgmlType::F32, f32_bytes(&sinks));
            b = w(b, &format!("{p}.ffn_gate_inp.weight"), &[HIDDEN as u64, NEXP as u64]);
            b = b.tensor(
                &format!("{p}.exp_probs_b.bias"),
                &[NEXP as u64],
                GgmlType::F32,
                f32_bytes(&[0.1, -0.2, 0.3, 0.0]),
            );
            b = w(b, &format!("{p}.ffn_gate_exps.weight"), &[HIDDEN as u64, FF_EXP as u64, NEXP as u64]);
            b = w(b, &format!("{p}.ffn_up_exps.weight"), &[HIDDEN as u64, FF_EXP as u64, NEXP as u64]);
            b = w(b, &format!("{p}.ffn_down_exps.weight"), &[FF_EXP as u64, HIDDEN as u64, NEXP as u64]);
        } else {
            b = w(b, &format!("{p}.ffn_gate.weight"), &[HIDDEN as u64, FF as u64]);
            b = w(b, &format!("{p}.ffn_up.weight"), &[HIDDEN as u64, FF as u64]);
            b = w(b, &format!("{p}.ffn_down.weight"), &[FF as u64, HIDDEN as u64]);
        }
    }
    let dir = std::env::temp_dir().join(format!("tllm-mimo2-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mimo2.gguf");
    std::fs::write(&path, b.build()).unwrap();
    path
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn mimo2_config_and_layout() {
    let path = build_synthetic_mimo2_gguf("cfg");
    let be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    assert_eq!(be.cfg.family, Family::Mimo2);
    assert_eq!(be.cfg.n_layers, N_LAYERS);
    assert_eq!((be.cfg.head_dim, be.cfg.v_head_dim, be.cfg.rope_dim), (HD_K, HD_V, ROPE));
    assert_eq!(be.cfg.is_swa, SWA.to_vec());
    assert_eq!(be.cfg.n_kv_heads_per_layer, KV.to_vec());
    assert!(be.cfg.rope_neox && be.cfg.moe_sigmoid && be.cfg.moe_norm_weights);
    assert!((be.cfg.attn_value_scale - 0.707).abs() < 1e-6);
    assert_eq!(be.kv_dims, (0..N_LAYERS).map(|l| KV[l] * HD_K).collect::<Vec<_>>());
}

/// Attention sinks: a very negative sink is plain softmax attention, a very large one silences the output,
/// and a finite sink matches the explicit `sum(p v) * Z / (Z + exp(sink - max))` identity.
#[test]
fn mimo2_sink_attention_matches_closed_form() {
    let path = build_synthetic_mimo2_gguf("sink");
    let be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    let (n_qh, n_kvh, len) = (NQ, 2usize, 5usize);
    let pat = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32 + s) * 0.41).sin() * 0.6).collect() };
    let q = pat(n_qh * HD_K, 1.0);
    let k = pat(len * n_kvh * HD_K, 2.0);
    let v = pat(len * n_kvh * HD_K, 3.0);
    let mk = |s: f32| super::mimo2::MimoAttn { sinks: Some(vec![s; n_qh]), v_dim: HD_V, value_scale: 1.0 };
    let none = super::mimo2::MimoAttn { sinks: None, v_dim: HD_V, value_scale: 1.0 };
    let base = none.attention(&be.cfg, &q, &k, &v, 1, len - 1, n_qh, n_kvh, None);
    let lo = mk(-1.0e4).attention(&be.cfg, &q, &k, &v, 1, len - 1, n_qh, n_kvh, None);
    assert!(max_diff(&base, &lo) < 1e-6);
    let hi = mk(1.0e4).attention(&be.cfg, &q, &k, &v, 1, len - 1, n_qh, n_kvh, None);
    assert!(hi.iter().all(|x| x.abs() < 1e-6));
    // Finite sink: out = base * Z / (Z + exp(sink - m)).
    let sink = 0.3f32;
    let mid = mk(sink).attention(&be.cfg, &q, &k, &v, 1, len - 1, n_qh, n_kvh, None);
    let group = n_qh / n_kvh;
    for qh in 0..n_qh {
        let kvh = qh / group;
        let sc: Vec<f32> = (0..len)
            .map(|p| {
                (0..HD_K).map(|d| q[qh * HD_K + d] * k[(p * n_kvh + kvh) * HD_K + d]).sum::<f32>() * be.cfg.attn_scale
            })
            .collect();
        let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = sc.iter().map(|s| (s - m).exp()).sum();
        let f = z / (z + (sink - m).exp());
        for d in 0..HD_V {
            let want = base[qh * HD_K + d] * f;
            assert!((mid[qh * HD_K + d] - want).abs() < 1e-5, "head {qh} dim {d}: {} vs {want}", mid[qh * HD_K + d]);
        }
        // V padding stays zero.
        assert!(mid[qh * HD_K + HD_V..(qh + 1) * HD_K].iter().all(|&x| x == 0.0));
    }
}

/// Prefill in one batch, in chunks, token by token, and with a truncate + replay must all agree (the prompt is longer
/// than the sliding window, so the window and the sink paths are both exercised).
#[test]
fn mimo2_cpu_prefill_chunked_decode_and_truncate_agree() {
    let path = build_synthetic_mimo2_gguf("inc");
    let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 21, 6, 2, 11, 13, 1, 5];
    let full = be.forward(&[item(1, prompt.clone(), 0)]).unwrap();
    assert_eq!(full[0].len(), VOCAB);
    assert!(full[0].iter().all(|v| v.is_finite()));

    let mut be2 = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    be2.forward(&[item(1, prompt[..5].to_vec(), 0)]).unwrap();
    be2.forward(&[item(1, prompt[5..9].to_vec(), 5)]).unwrap();
    let chunked = be2.forward(&[item(1, prompt[9..].to_vec(), 9)]).unwrap();
    assert!(max_diff(&full[0], &chunked[0]) < 2e-3, "chunked prefill drifted: {}", max_diff(&full[0], &chunked[0]));

    let mut be3 = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    let mut last = Vec::new();
    for (i, &t) in prompt.iter().enumerate() {
        last = be3.forward(&[item(1, vec![t], i)]).unwrap().remove(0);
    }
    assert!(max_diff(&full[0], &last) < 2e-3, "token-by-token drifted: {}", max_diff(&full[0], &last));

    be3.truncate_seq(1, 8);
    let again = be3.forward(&[item(1, prompt[8..].to_vec(), 8)]).unwrap();
    assert!(max_diff(&full[0], &again[0]) < 2e-3, "truncate+replay drifted: {}", max_diff(&full[0], &again[0]));

    be3.truncate_seq(1, 8);
    let rows = be3.verify_draft(1, 8, &prompt[8..], &[0]).unwrap();
    assert_eq!(rows.len(), prompt.len() - 8);
    assert!(max_diff(rows.last().unwrap(), &full[0]) < 2e-3);
}
