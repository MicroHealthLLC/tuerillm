//! Synthetic tiny Gemma 4 (`gemma4`) GGUF builder and CPU consistency tests (the GPU parity test lives in `backend.rs`).
//!
//! 5 layers `[swa, swa, global, swa(shared), global(shared)]` with 3 KV-owning layers (so the shared layers read layers
//! 1 and 2, as llama.cpp's `n_own - (swa ? 2 : 1)`), per-layer head dim (8 / 16), MatFormer FFN width (16 / 24), PLE,
//! V-norm, sliding window 3 and the final softcap.

use super::*;
use tllm_gguf::write::Builder;
use tllm_gguf::Value;

const HIDDEN: usize = 16;
const VOCAB: usize = 12;
const N_LAYERS: usize = 5;
const N_PLE: usize = 4;
const N_HEAD: usize = 2;
const HD_SWA: usize = 8;
const HD_GLOBAL: usize = 16;
const SWA: [bool; N_LAYERS] = [true, true, false, true, false];

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn build_synthetic_gemma4_gguf(tag: &str) -> std::path::PathBuf {
    let pat = |len: usize, seed: f32| -> Vec<f32> {
        (0..len).map(|i| (((i as f32 + seed) * 0.31).cos()) * 0.22 + 0.04 * ((i as f32 * seed).sin())).collect()
    };
    let norm = |len: usize, seed: f32| -> Vec<f32> { pat(len, seed).iter().map(|v| 1.0 + v).collect() };
    let mut b = Builder::new()
        .kv("general.architecture", Value::String("gemma4".into()))
        .kv("gemma4.block_count", Value::U32(N_LAYERS as u32))
        .kv("gemma4.embedding_length", Value::U32(HIDDEN as u32))
        .kv("gemma4.feed_forward_length", Value::U32(16))
        .kv("gemma4.attention.head_count", Value::U32(N_HEAD as u32))
        .kv("gemma4.attention.head_count_kv", Value::U32(1))
        .kv("gemma4.attention.key_length", Value::U32(HD_GLOBAL as u32))
        .kv("gemma4.attention.value_length", Value::U32(HD_GLOBAL as u32))
        .kv("gemma4.attention.key_length_swa", Value::U32(HD_SWA as u32))
        .kv("gemma4.attention.value_length_swa", Value::U32(HD_SWA as u32))
        .kv("gemma4.attention.sliding_window", Value::U32(3))
        .kv("gemma4.attention.sliding_window_pattern", Value::Array(SWA.iter().map(|&v| Value::Bool(v)).collect()))
        .kv("gemma4.attention.shared_kv_layers", Value::U32(2))
        .kv("gemma4.attention.layer_norm_rms_epsilon", Value::F32(1e-6))
        .kv("gemma4.embedding_length_per_layer_input", Value::U32(N_PLE as u32))
        .kv("gemma4.rope.freq_base", Value::F32(1_000_000.0))
        .kv("gemma4.rope.freq_base_swa", Value::F32(10_000.0))
        .kv("gemma4.rope.dimension_count", Value::U32(HD_GLOBAL as u32))
        .kv("gemma4.rope.dimension_count_swa", Value::U32(HD_SWA as u32))
        .kv("gemma4.final_logit_softcapping", Value::F32(30.0))
        .kv("gemma4.vocab_size", Value::U32(VOCAB as u32))
        .kv("gemma4.context_length", Value::U32(64))
        .tensor(
            "token_embd.weight",
            &[HIDDEN as u64, VOCAB as u64],
            GgmlType::F32,
            f32_bytes(&pat(HIDDEN * VOCAB, 1.0)),
        )
        .tensor("output_norm.weight", &[HIDDEN as u64], GgmlType::F32, f32_bytes(&norm(HIDDEN, 2.0)))
        .tensor(
            "per_layer_token_embd.weight",
            &[(N_PLE * N_LAYERS) as u64, VOCAB as u64],
            GgmlType::F32,
            f32_bytes(&pat(N_PLE * N_LAYERS * VOCAB, 3.0)),
        )
        .tensor(
            "per_layer_model_proj.weight",
            &[HIDDEN as u64, (N_PLE * N_LAYERS) as u64],
            GgmlType::F32,
            f32_bytes(&pat(HIDDEN * N_PLE * N_LAYERS, 4.0)),
        )
        .tensor("per_layer_proj_norm.weight", &[N_PLE as u64], GgmlType::F32, f32_bytes(&norm(N_PLE, 5.0)))
        .tensor(
            "rope_freqs.weight",
            &[(HD_GLOBAL / 2) as u64],
            GgmlType::F32,
            f32_bytes(&[1.0, 1.0, 1.0, 1.0, 1e6, 1e6, 1e6, 1e6]),
        );
    for (il, &swa) in SWA.iter().enumerate() {
        let hd = if swa { HD_SWA } else { HD_GLOBAL };
        let ff = if il < 2 { 16 } else { 24 };
        let s = 10.0 + il as f32 * 17.0;
        let p = format!("blk.{il}");
        let (h, q, kv) = (HIDDEN as u64, (N_HEAD * hd) as u64, hd as u64);
        b = b
            .tensor(&format!("{p}.attn_norm.weight"), &[h], GgmlType::F32, f32_bytes(&norm(HIDDEN, s)))
            .tensor(
                &format!("{p}.attn_q.weight"),
                &[h, q],
                GgmlType::F32,
                f32_bytes(&pat(HIDDEN * q as usize, s + 1.0)),
            )
            .tensor(&format!("{p}.attn_k.weight"), &[h, kv], GgmlType::F32, f32_bytes(&pat(HIDDEN * hd, s + 2.0)))
            .tensor(&format!("{p}.attn_v.weight"), &[h, kv], GgmlType::F32, f32_bytes(&pat(HIDDEN * hd, s + 3.0)))
            .tensor(
                &format!("{p}.attn_output.weight"),
                &[q, h],
                GgmlType::F32,
                f32_bytes(&pat(HIDDEN * q as usize, s + 4.0)),
            )
            .tensor(&format!("{p}.attn_q_norm.weight"), &[kv], GgmlType::F32, f32_bytes(&norm(hd, s + 5.0)))
            .tensor(&format!("{p}.attn_k_norm.weight"), &[kv], GgmlType::F32, f32_bytes(&norm(hd, s + 6.0)))
            .tensor(&format!("{p}.post_attention_norm.weight"), &[h], GgmlType::F32, f32_bytes(&norm(HIDDEN, s + 7.0)))
            .tensor(&format!("{p}.ffn_norm.weight"), &[h], GgmlType::F32, f32_bytes(&norm(HIDDEN, s + 8.0)))
            .tensor(
                &format!("{p}.ffn_gate.weight"),
                &[h, ff as u64],
                GgmlType::F32,
                f32_bytes(&pat(HIDDEN * ff, s + 9.0)),
            )
            .tensor(
                &format!("{p}.ffn_up.weight"),
                &[h, ff as u64],
                GgmlType::F32,
                f32_bytes(&pat(HIDDEN * ff, s + 10.0)),
            )
            .tensor(
                &format!("{p}.ffn_down.weight"),
                &[ff as u64, h],
                GgmlType::F32,
                f32_bytes(&pat(HIDDEN * ff, s + 11.0)),
            )
            .tensor(&format!("{p}.post_ffw_norm.weight"), &[h], GgmlType::F32, f32_bytes(&norm(HIDDEN, s + 12.0)))
            .tensor(
                &format!("{p}.inp_gate.weight"),
                &[h, N_PLE as u64],
                GgmlType::F32,
                f32_bytes(&pat(HIDDEN * N_PLE, s + 13.0)),
            )
            .tensor(
                &format!("{p}.proj.weight"),
                &[N_PLE as u64, h],
                GgmlType::F32,
                f32_bytes(&pat(HIDDEN * N_PLE, s + 14.0)),
            )
            .tensor(&format!("{p}.post_norm.weight"), &[h], GgmlType::F32, f32_bytes(&norm(HIDDEN, s + 15.0)))
            .tensor(
                &format!("{p}.layer_output_scale.weight"),
                &[1],
                GgmlType::F32,
                f32_bytes(&[0.6 + 0.1 * il as f32]),
            );
    }
    let dir = std::env::temp_dir().join(format!("tllm-wgpu-gemma4-{tag}-{}", crate::test_uid()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("gemma4.gguf");
    std::fs::write(&path, b.build()).unwrap();
    path
}

fn item(seq: u64, tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
    ForwardItem { seq, tokens, start_pos, block_table: vec![0], need_logits: true, embed_overrides: vec![] }
}

#[test]
fn synthetic_gemma4_prefill_decode_and_truncate_parity() {
    let path = build_synthetic_gemma4_gguf("cpu");
    let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    assert_eq!(be.cfg.family, Family::Gemma4);
    assert_eq!(be.kv_dims, vec![HD_SWA, HD_SWA, HD_GLOBAL, 0, 0]);
    let prompt = vec![1u32, 4, 7, 2, 9, 3];
    let full = be.forward(&[item(1, prompt.clone(), 0)]).unwrap().remove(0);
    assert_eq!(full.len(), VOCAB);
    assert!(full.iter().all(|v| v.is_finite()));
    assert!(full.iter().all(|v| v.abs() <= 30.0), "final softcap bounds the logits");

    // Incremental 2 + 1 + 3 must match the full prefill (window 3 is exercised: 6 tokens > window).
    be.forward(&[item(2, prompt[..2].to_vec(), 0)]).unwrap();
    be.forward(&[item(2, vec![prompt[2]], 2)]).unwrap();
    let inc = be.forward(&[item(2, prompt[3..].to_vec(), 3)]).unwrap().remove(0);
    for (a, b) in full.iter().zip(&inc) {
        assert!((a - b).abs() < 1e-4, "prefill vs incremental: {a} vs {b}");
    }
    // Rollback to position 4 and re-run the tail.
    be.truncate_seq(2, 4);
    let re = be.forward(&[item(2, prompt[4..].to_vec(), 4)]).unwrap().remove(0);
    for (a, b) in full.iter().zip(&re) {
        assert!((a - b).abs() < 1e-4, "post-truncate: {a} vs {b}");
    }
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
}

/// The sliding layers must stop seeing keys older than the window, the global layers must not: the logits depend on a
/// token 5 positions back only through the global KV-owning layer (layer 2) and its shared reader (layer 4).
#[test]
fn synthetic_gemma4_sliding_window_and_global_layers_differ() {
    let path = build_synthetic_gemma4_gguf("window");
    let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    let a = be.forward(&[item(1, vec![1, 4, 7, 2, 9, 3], 0)]).unwrap().remove(0);
    let b = be.forward(&[item(2, vec![5, 4, 7, 2, 9, 3], 0)]).unwrap().remove(0);
    assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3), "a distant token must still reach the logits");
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
}
