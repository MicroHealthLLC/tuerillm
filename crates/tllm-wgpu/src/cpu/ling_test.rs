//! Synthetic tiny Ling-3.2-Air (`bailingmoe3`) GGUF builder and CPU consistency tests (the GPU parity tests live in
//! `backend.rs`).

use super::*;
use tllm_gguf::write::Builder;
use tllm_gguf::Value;

pub(crate) const HIDDEN: usize = 32;
pub(crate) const VOCAB: usize = 24;
const NH: usize = 4;
const KDA_D: usize = 8;
const NOPE: usize = 8;
const ROPE: usize = 4;
const VH: usize = 8;
const LAT: usize = 16;
const NEXP: usize = 8;
const FF: usize = 16;
const DENSE_FF: usize = 24;
pub(crate) const N_LAYERS: usize = 5;
/// `true` = KDA layer, `false` = MLA layer.
pub(crate) const KDA: [bool; N_LAYERS] = [true, true, false, true, false];
const N_DENSE: usize = 1;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn build_synthetic_ling_gguf(tag: &str, q_lora: bool) -> std::path::PathBuf {
    let pat = |len: usize, seed: f32| -> Vec<f32> {
        (0..len).map(|i| (((i as f32 + seed) * 0.37).cos()) * 0.18 + 0.03 * ((i as f32 * seed).sin())).collect()
    };
    let di = NH * KDA_D;
    let qh = NOPE + ROPE;
    let mut b = Builder::new()
        .kv("general.architecture", Value::String("bailingmoe3".into()))
        .kv("bailingmoe3.block_count", Value::U32(N_LAYERS as u32))
        .kv("bailingmoe3.nextn_predict_layers", Value::U32(0))
        .kv("bailingmoe3.embedding_length", Value::U32(HIDDEN as u32))
        .kv("bailingmoe3.context_length", Value::U32(256))
        .kv("bailingmoe3.vocab_size", Value::U32(VOCAB as u32))
        .kv("bailingmoe3.feed_forward_length", Value::U32(DENSE_FF as u32))
        .kv("bailingmoe3.attention.head_count", Value::U32(NH as u32))
        .kv(
            "bailingmoe3.attention.head_count_kv",
            Value::Array(KDA.iter().map(|&k| Value::U32(if k { 0 } else { 1 })).collect()),
        )
        .kv("bailingmoe3.attention.key_length", Value::U32((LAT + ROPE) as u32))
        .kv("bailingmoe3.attention.value_length", Value::U32(LAT as u32))
        .kv("bailingmoe3.attention.key_length_mla", Value::U32(qh as u32))
        .kv("bailingmoe3.attention.value_length_mla", Value::U32(VH as u32))
        .kv("bailingmoe3.attention.kv_lora_rank", Value::U32(LAT as u32))
        .kv("bailingmoe3.attention.layer_norm_rms_epsilon", Value::F32(1e-6))
        .kv("bailingmoe3.rope.dimension_count", Value::U32(ROPE as u32))
        .kv("bailingmoe3.rope.freq_base", Value::F32(10000.0))
        .kv("bailingmoe3.ssm.conv_kernel", Value::U32(4))
        .kv("bailingmoe3.kda.head_dim", Value::U32(KDA_D as u32))
        .kv("bailingmoe3.kda.safe_gate", Value::Bool(true))
        .kv("bailingmoe3.kda.gate_lower_bound", Value::F32(-5.0))
        .kv("bailingmoe3.expert_count", Value::U32(NEXP as u32))
        .kv("bailingmoe3.expert_used_count", Value::U32(3))
        .kv("bailingmoe3.expert_group_count", Value::U32(4))
        .kv("bailingmoe3.expert_group_used_count", Value::U32(2))
        .kv("bailingmoe3.expert_gating_func", Value::U32(2))
        .kv("bailingmoe3.expert_feed_forward_length", Value::U32(FF as u32))
        .kv("bailingmoe3.expert_shared_feed_forward_length", Value::U32(FF as u32))
        .kv("bailingmoe3.expert_shared_count", Value::U32(1))
        .kv("bailingmoe3.leading_dense_block_count", Value::U32(N_DENSE as u32))
        .kv("bailingmoe3.expert_weights_scale", Value::F32(2.5))
        .kv("bailingmoe3.expert_weights_norm", Value::Bool(true));
    if q_lora {
        // The q-lora variant also exercises the M-RoPE (half-split pair) rotation.
        b = b.kv("bailingmoe3.attention.q_lora_rank", Value::U32(12)).kv(
            "bailingmoe3.rope.dimension_sections",
            Value::Array([1u32, 1, 0, 0].iter().map(|&v| Value::U32(v)).collect()),
        );
    }
    let mut seed = 1.0f32;
    let mut w = |b: Builder, name: &str, dims: &[u64]| -> Builder {
        seed += 1.0;
        let n: usize = dims.iter().map(|&d| d as usize).product();
        b.tensor(name, dims, GgmlType::F32, f32_bytes(&pat(n, seed)))
    };
    let ones = |n: usize| f32_bytes(&vec![1.0f32; n]);
    b = w(b, "token_embd.weight", &[HIDDEN as u64, VOCAB as u64]);
    b = w(b, "output.weight", &[HIDDEN as u64, VOCAB as u64]);
    b = b.tensor(
        "output_norm.weight",
        &[HIDDEN as u64],
        GgmlType::F32,
        f32_bytes(&pat(HIDDEN, 5.0).iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
    );
    #[allow(clippy::needless_range_loop)]
    for l in 0..N_LAYERS {
        let p = format!("blk.{l}");
        b = b.tensor(&format!("{p}.attn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
        b = b.tensor(&format!("{p}.ffn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
        if KDA[l] {
            for n in ["q", "k", "v"] {
                b = w(b, &format!("{p}.attn_{n}.weight"), &[HIDDEN as u64, di as u64]);
                b = b.tensor(
                    &format!("{p}.ssm_conv1d_{n}.weight"),
                    &[4, 1, di as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(4 * di, 40.0 + l as f32)),
                );
            }
            b = w(b, &format!("{p}.ssm_f_a.weight"), &[HIDDEN as u64, di as u64]);
            b = w(b, &format!("{p}.ssm_beta.weight"), &[HIDDEN as u64, NH as u64]);
            b = b.tensor(&format!("{p}.ssm_a"), &[1, NH as u64], GgmlType::F32, f32_bytes(&[0.6, 1.1, 0.8, 1.4]));
            b = b.tensor(&format!("{p}.ssm_dt.bias"), &[di as u64], GgmlType::F32, f32_bytes(&pat(di, 9.0)));
            b = w(b, &format!("{p}.ssm_g_a.weight"), &[HIDDEN as u64, di as u64]);
            b = b.tensor(&format!("{p}.ssm_norm.weight"), &[KDA_D as u64], GgmlType::F32, ones(KDA_D));
            b = w(b, &format!("{p}.attn_output.weight"), &[di as u64, HIDDEN as u64]);
        } else {
            if q_lora {
                b = w(b, &format!("{p}.attn_q_a.weight"), &[HIDDEN as u64, 12]);
                b = b.tensor(&format!("{p}.attn_q_a_norm.weight"), &[12], GgmlType::F32, ones(12));
                b = w(b, &format!("{p}.attn_q_b.weight"), &[12, (NH * qh) as u64]);
            } else {
                b = w(b, &format!("{p}.attn_q.weight"), &[HIDDEN as u64, (NH * qh) as u64]);
            }
            b = w(b, &format!("{p}.attn_kv_a_mqa.weight"), &[HIDDEN as u64, (LAT + ROPE) as u64]);
            b = b.tensor(&format!("{p}.attn_kv_a_norm.weight"), &[LAT as u64], GgmlType::F32, ones(LAT));
            b = w(b, &format!("{p}.attn_k_b.weight"), &[NOPE as u64, LAT as u64, NH as u64]);
            b = w(b, &format!("{p}.attn_v_b.weight"), &[LAT as u64, VH as u64, NH as u64]);
            b = w(b, &format!("{p}.attn_gate.weight"), &[HIDDEN as u64, NH as u64]);
            b = w(b, &format!("{p}.attn_output.weight"), &[(NH * VH) as u64, HIDDEN as u64]);
        }
        if l < N_DENSE {
            b = w(b, &format!("{p}.ffn_gate.weight"), &[HIDDEN as u64, DENSE_FF as u64]);
            b = w(b, &format!("{p}.ffn_up.weight"), &[HIDDEN as u64, DENSE_FF as u64]);
            b = w(b, &format!("{p}.ffn_down.weight"), &[DENSE_FF as u64, HIDDEN as u64]);
        } else {
            b = w(b, &format!("{p}.ffn_gate_inp.weight"), &[HIDDEN as u64, NEXP as u64]);
            b = b.tensor(&format!("{p}.exp_probs_b.bias"), &[NEXP as u64], GgmlType::F32, f32_bytes(&pat(NEXP, 3.0)));
            for n in ["gate", "up"] {
                b = w(b, &format!("{p}.ffn_{n}_exps.weight"), &[HIDDEN as u64, FF as u64, NEXP as u64]);
            }
            b = w(b, &format!("{p}.ffn_down_exps.weight"), &[FF as u64, HIDDEN as u64, NEXP as u64]);
            for n in ["gate", "up"] {
                b = w(b, &format!("{p}.ffn_{n}_shexp.weight"), &[HIDDEN as u64, FF as u64]);
            }
            b = w(b, &format!("{p}.ffn_down_shexp.weight"), &[FF as u64, HIDDEN as u64]);
        }
    }
    // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
    let dir = std::env::temp_dir().join(format!("tllm-wgpu-ling-{tag}-{}", crate::test_uid()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bailingmoe3.gguf");
    std::fs::write(&path, b.build()).unwrap();
    path
}

pub(crate) fn item(seq: u64, tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
    ForwardItem { seq, tokens, start_pos, block_table: vec![0], need_logits: true, embed_overrides: vec![] }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn ling_config_and_layout() {
    let path = build_synthetic_ling_gguf("cfg", false);
    let be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    assert_eq!(be.cfg.family, Family::Ling);
    assert_eq!(be.cfg.n_layers, N_LAYERS);
    assert_eq!(be.cfg.is_recurrent, KDA.to_vec());
    assert_eq!((be.cfg.expert_groups, be.cfg.expert_groups_used), (4, 2));
    assert_eq!(be.kv_dims[2], LAT + ROPE);
    assert_eq!(be.kv_dims[0], 0);
    assert_eq!(be.initial_recurrent[0].as_ref().unwrap().delta_s.len(), NH * KDA_D * KDA_D);
    assert_eq!(be.initial_recurrent[0].as_ref().unwrap().conv.len(), 3 * 3 * NH * KDA_D);
}

#[test]
fn ling_group_routing_limits_to_best_groups() {
    // 8 experts in 4 groups of 2; group 3 holds the two largest scores, group 0 the next pair.
    let logits = [2.0f32, 1.5, -3.0, -3.0, -3.0, -3.0, 3.0, 2.5];
    let sel = super::ling::route_experts_grouped(&logits, None, 3, 4, 2, true, 1.0);
    let ids: Vec<usize> = sel.iter().map(|s| s.0).collect();
    assert_eq!(ids, vec![6, 7, 0]);
    assert!((sel.iter().map(|s| s.1).sum::<f32>() - 1.0).abs() < 1e-5);
    // Bias can pull a whole group in: boost group 1 (experts 2, 3).
    let bias = [0.0f32, 0.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0];
    let sel = super::ling::route_experts_grouped(&logits, Some(&bias), 3, 4, 2, false, 2.0);
    let ids: Vec<usize> = sel.iter().map(|s| s.0).collect();
    assert_eq!(&ids[..2], &[2, 3]);
}

/// Prefill in one batch, in chunks, token by token, and with a truncate + replay must all agree.
#[test]
fn ling_cpu_prefill_chunked_decode_and_truncate_agree() {
    for q_lora in [false, true] {
        let path = build_synthetic_ling_gguf(if q_lora { "incq" } else { "inc" }, q_lora);
        let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 23, 6, 2, 11, 13, 1, 5];
        let full = be.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        assert_eq!(full[0].len(), VOCAB);
        assert!(full[0].iter().all(|v| v.is_finite()));
        assert!(full[0].iter().any(|v| v.abs() > 1e-4));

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
}
