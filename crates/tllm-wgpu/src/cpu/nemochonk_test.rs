//! Synthetic tiny NemoChonk (`nemochonk`) GGUF builder and CPU consistency tests (GPU parity: `gpu_decode/nemochonk_test.rs`).

use super::qwen4_test::item;
use super::*;
use tllm_gguf::write::Builder;
use tllm_gguf::Value;

pub(crate) const HIDDEN: usize = 32;
pub(crate) const VOCAB: usize = 24;
const NK: usize = 2;
const DK: usize = 8;
const DV: usize = 32;
const R: usize = 3;
const NQ: usize = 4;
const HD: usize = 16;
const NEXP: usize = 8;
const TOP_K: usize = 2;
const LAT: usize = 12;
const FF_EXP: usize = 16;
const FF: usize = 24;
/// `[GDP + dense, GDP (no FFN), GDP + MoE, attn + MoE, GDP + MoE, attn + dense]`.
pub(crate) const N_LAYERS: usize = 6;
const KV: [u32; N_LAYERS] = [0, 0, 0, 1, 0, 1];
const DENSE_FF: [u32; N_LAYERS] = [FF as u32, 0, 0, 0, 0, FF as u32];
const EXP_FF: [u32; N_LAYERS] = [0, 0, FF_EXP as u32, FF_EXP as u32, FF_EXP as u32, 0];

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn build_synthetic_nemochonk_gguf(tag: &str) -> std::path::PathBuf {
    let pat = |len: usize, seed: f32| -> Vec<f32> {
        (0..len).map(|i| (((i as f32 + seed) * 0.37).cos()) * 0.18 + 0.03 * ((i as f32 * seed).sin())).collect()
    };
    let (d_in, d_v) = (NK * DK, NK * DV);
    let conv_ch = d_in + R * (d_in + d_v);
    let arr = |a: &[u32]| Value::Array(a.iter().map(|&v| Value::U32(v)).collect());
    let mut b = Builder::new()
        .kv("general.architecture", Value::String("nemochonk".into()))
        .kv("nemochonk.block_count", Value::U32(N_LAYERS as u32))
        .kv("nemochonk.context_length", Value::U32(256))
        .kv("nemochonk.embedding_length", Value::U32(HIDDEN as u32))
        .kv("nemochonk.vocab_size", Value::U32(VOCAB as u32))
        .kv("nemochonk.feed_forward_length", arr(&DENSE_FF))
        .kv("nemochonk.attention.head_count", Value::U32(NQ as u32))
        .kv("nemochonk.attention.head_count_kv", arr(&KV))
        .kv("nemochonk.attention.key_length", Value::U32(HD as u32))
        .kv("nemochonk.attention.value_length", Value::U32(HD as u32))
        .kv("nemochonk.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
        .kv("nemochonk.attention.layer_norm_epsilon", Value::F32(1e-6))
        .kv("nemochonk.attention.indexer.head_count", Value::U32(2))
        .kv("nemochonk.attention.indexer.key_length", Value::U32(8))
        .kv("nemochonk.attention.indexer.top_k", Value::U32(8))
        .kv("nemochonk.expert_count", Value::U32(NEXP as u32))
        .kv("nemochonk.expert_used_count", Value::U32(TOP_K as u32))
        .kv("nemochonk.expert_shared_count", Value::U32(1))
        .kv("nemochonk.expert_feed_forward_length", arr(&EXP_FF))
        .kv("nemochonk.expert_weights_scale", Value::F32(1.7))
        .kv("nemochonk.expert_weights_norm", Value::Bool(true))
        .kv("nemochonk.expert_gating_func", Value::U32(2))
        .kv("nemochonk.moe_latent_size", Value::U32(LAT as u32))
        .kv("nemochonk.router_bias_space", Value::String("score".into()))
        .kv("nemochonk.ssm.conv_kernel", Value::U32(4))
        .kv("nemochonk.ssm.group_count", Value::U32(NK as u32))
        .kv("nemochonk.ssm.state_size", Value::U32(DK as u32))
        .kv("nemochonk.ssm.time_step_rank", Value::U32(NK as u32))
        .kv("nemochonk.ssm.inner_size", Value::U32(d_v as u32))
        .kv("nemochonk.hyper_connection.count", Value::U32(3));
    let mut seed = 1.0f32;
    let mut w = |b: Builder, name: &str, dims: &[u64]| -> Builder {
        seed += 1.0;
        let n: usize = dims.iter().map(|&d| d as usize).product();
        b.tensor(name, dims, GgmlType::F32, f32_bytes(&pat(n, seed)))
    };
    let ones = |n: usize| f32_bytes(&vec![1.0f32; n]);
    let hcw = |b: Builder, name: &str, vals: &[f32], dims: &[u64]| b.tensor(name, dims, GgmlType::F32, f32_bytes(vals));
    b = w(b, "token_embd.weight", &[HIDDEN as u64, VOCAB as u64]);
    b = w(b, "output.weight", &[HIDDEN as u64, VOCAB as u64]);
    b = b.tensor("output_norm.weight", &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
    b = hcw(b, "hc_head_read.weight", &[0.5, 0.3, 0.2], &[3]);
    #[allow(clippy::needless_range_loop)]
    for l in 0..N_LAYERS {
        let p = format!("blk.{l}");
        b = b.tensor(&format!("{p}.attn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
        let f = l as f32 * 0.07;
        for which in ["attn", "ffn"] {
            if which == "ffn" && DENSE_FF[l] == 0 && EXP_FF[l] == 0 {
                continue;
            }
            b = hcw(b, &format!("{p}.hc_{which}_read.weight"), &[0.6 - f, 0.3 + f, 0.2], &[3]);
            b = hcw(b, &format!("{p}.hc_{which}_write.weight"), &[0.7, 0.5 + f, 0.9 - f], &[3]);
            b = hcw(
                b,
                &format!("{p}.hc_{which}_mix.weight"),
                &[0.8, 0.1, 0.05 + f, 0.1, 0.7, 0.1, 0.05, 0.1 + f, 0.9],
                &[3, 3],
            );
        }
        if KV[l] == 0 {
            b = w(b, &format!("{p}.attn_q.weight"), &[HIDDEN as u64, d_in as u64]);
            b = w(b, &format!("{p}.attn_k.weight"), &[HIDDEN as u64, (R * d_in) as u64]);
            b = w(b, &format!("{p}.attn_v.weight"), &[HIDDEN as u64, (R * d_v) as u64]);
            b = w(b, &format!("{p}.attn_gate.weight"), &[HIDDEN as u64, d_v as u64]);
            b = w(b, &format!("{p}.attn_output.weight"), &[d_v as u64, HIDDEN as u64]);
            b = w(b, &format!("{p}.ssm_alpha.weight"), &[HIDDEN as u64, NK as u64]);
            b = w(b, &format!("{p}.ssm_beta.weight"), &[HIDDEN as u64, (R * NK) as u64]);
            b = b.tensor(&format!("{p}.ssm_a.weight"), &[NK as u64], GgmlType::F32, f32_bytes(&[-0.5, -1.1]));
            b = b.tensor(&format!("{p}.ssm_dt.bias"), &[NK as u64], GgmlType::F32, f32_bytes(&[0.1, -0.1]));
            b = b.tensor(
                &format!("{p}.ssm_conv1d.weight"),
                &[4, conv_ch as u64],
                GgmlType::F32,
                f32_bytes(&pat(4 * conv_ch, 40.0 + l as f32)),
            );
            b = b.tensor(&format!("{p}.ssm_norm.weight"), &[d_v as u64], GgmlType::F32, ones(d_v));
        } else {
            b = w(b, &format!("{p}.attn_q.weight"), &[HIDDEN as u64, (NQ * HD) as u64]);
            b = w(b, &format!("{p}.attn_k.weight"), &[HIDDEN as u64, HD as u64]);
            b = w(b, &format!("{p}.attn_v.weight"), &[HIDDEN as u64, HD as u64]);
            b = w(b, &format!("{p}.attn_output.weight"), &[(NQ * HD) as u64, HIDDEN as u64]);
            let (id, ih) = (8u64, 2u64);
            b = b.tensor(&format!("{p}.indexer.q_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            b = w(b, &format!("{p}.indexer.q_norm.bias"), &[HIDDEN as u64]);
            b = b.tensor(&format!("{p}.indexer.k_norm.weight"), &[id], GgmlType::F32, ones(id as usize));
            b = w(b, &format!("{p}.indexer.k_norm.bias"), &[id]);
            b = w(b, &format!("{p}.indexer.attn_q_b.weight"), &[HIDDEN as u64, id * ih]);
            b = w(b, &format!("{p}.indexer.attn_k.weight"), &[HIDDEN as u64, id]);
            b = w(b, &format!("{p}.indexer.proj.weight"), &[HIDDEN as u64, ih]);
        }
        if DENSE_FF[l] > 0 {
            b = b.tensor(&format!("{p}.ffn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            b = w(b, &format!("{p}.ffn_up.weight"), &[HIDDEN as u64, FF as u64]);
            b = w(b, &format!("{p}.ffn_down.weight"), &[FF as u64, HIDDEN as u64]);
        }
        if EXP_FF[l] > 0 {
            b = b.tensor(&format!("{p}.ffn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            b = hcw(b, &format!("{p}.hc_moe_read.weight"), &[0.4 + f, 0.4, 0.3], &[3]);
            b = b.tensor(&format!("{p}.ffn_pre_exp_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            b = w(b, &format!("{p}.ffn_gate_inp.weight"), &[HIDDEN as u64, NEXP as u64]);
            let bias: Vec<f32> = (0..NEXP).map(|e| 0.05 * (e as f32 - 3.0)).collect();
            b = b.tensor(&format!("{p}.exp_probs_b.bias"), &[NEXP as u64], GgmlType::F32, f32_bytes(&bias));
            b = w(b, &format!("{p}.ffn_latent_down.weight"), &[HIDDEN as u64, LAT as u64]);
            b = w(b, &format!("{p}.ffn_latent_up.weight"), &[LAT as u64, HIDDEN as u64]);
            b = b.tensor(&format!("{p}.ffn_routed_norm.weight"), &[LAT as u64], GgmlType::F32, ones(LAT));
            b = w(b, &format!("{p}.ffn_up_exps.weight"), &[LAT as u64, FF_EXP as u64, NEXP as u64]);
            b = w(b, &format!("{p}.ffn_down_exps.weight"), &[FF_EXP as u64, LAT as u64, NEXP as u64]);
            b = w(b, &format!("{p}.ffn_up_shexp.weight"), &[HIDDEN as u64, FF_EXP as u64]);
            b = w(b, &format!("{p}.ffn_down_shexp.weight"), &[FF_EXP as u64, HIDDEN as u64]);
        }
    }
    let dir = std::env::temp_dir().join(format!("tllm-nemochonk-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("nemochonk.gguf");
    std::fs::write(&path, b.build()).unwrap();
    path
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn nemochonk_config_and_layout() {
    let path = build_synthetic_nemochonk_gguf("cfg");
    let be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    assert_eq!(be.cfg.family, Family::NemoChonk);
    assert_eq!(be.cfg.n_layers, N_LAYERS);
    assert_eq!(be.cfg.is_recurrent, KV.iter().map(|&k| k == 0).collect::<Vec<_>>());
    assert_eq!(be.cfg.rope_kind, crate::config::RopeKind::None);
    assert!(be.cfg.moe_sigmoid && be.cfg.moe_norm_weights);
    assert_eq!(be.kv_dims, KV.iter().map(|&k| k as usize * HD).collect::<Vec<_>>());
    let m = be.nemochonk.as_ref().unwrap();
    assert_eq!(m.layers.iter().map(|l| l.moe.is_some()).collect::<Vec<_>>(), [false, false, true, true, true, false]);
    assert!(m.layers[1].hc_ffn.is_none());
}

/// The hyper-connection read / write match the llama.cpp matmul formulation (`mul_mat(mix, streams) + w * u`).
#[test]
fn nemochonk_hyper_connection_algebra() {
    let (t_n, h) = (2usize, 3usize);
    let streams: Vec<f32> = (0..t_n * 3 * h).map(|i| (i as f32 * 0.7).sin()).collect();
    let hc = super::nemochonk::Hc {
        read: vec![0.5, -0.25, 1.0],
        write: vec![0.3, 0.6, -0.2],
        mix: vec![0.9, 0.1, 0.2, 0.3, 0.8, 0.0, -0.1, 0.4, 0.7],
    };
    let read = CpuGgufBackend::nemo_read(&streams, &hc.read, t_n, h);
    for t in 0..t_n {
        for d in 0..h {
            let want: f32 = (0..3).map(|s| hc.read[s] * streams[(t * 3 + s) * h + d]).sum();
            assert!((read[t * h + d] - want).abs() < 1e-6);
        }
    }
    let upd: Vec<f32> = (0..t_n * h).map(|i| i as f32 * 0.1 - 0.2).collect();
    let mut s2 = streams.clone();
    CpuGgufBackend::nemo_write(&mut s2, &hc, &upd, t_n, h);
    for t in 0..t_n {
        for j in 0..3 {
            for d in 0..h {
                let want: f32 = (0..3).map(|i| hc.mix[j * 3 + i] * streams[(t * 3 + i) * h + d]).sum::<f32>()
                    + hc.write[j] * upd[t * h + d];
                assert!((s2[(t * 3 + j) * h + d] - want).abs() < 1e-6);
            }
        }
    }
}

/// Prefill in one batch, in chunks, token by token, and with a truncate + replay must all agree.
#[test]
fn nemochonk_cpu_prefill_chunked_decode_and_truncate_agree() {
    let path = build_synthetic_nemochonk_gguf("inc");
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
