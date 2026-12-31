//! DeepSeek-V4.1 (`deepseek41`) CPU consistency tests (GPU parity lives in `backend.rs`); the synthetic GGUF builder is
//! `deepseek41_synth.rs`.

use super::*;

pub(crate) use super::deepseek41_synth::build_synthetic_deepseek41_gguf;
use super::deepseek41_synth::*;

pub(crate) fn item(seq: u64, tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
    ForwardItem { seq, tokens, start_pos, block_table: vec![0], need_logits: true, embed_overrides: vec![] }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn deepseek41_config_and_layout() {
    let path = build_synthetic_deepseek41_gguf("cfg", false);
    let be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    assert_eq!(be.cfg.family, Family::DeepSeek41);
    assert_eq!(be.cfg.n_layers, N_LAYERS);
    assert_eq!(be.cfg.moe_gating, MoeGating::SqrtSoftplus);
    assert_eq!(be.cfg.head_dim, HD);
    assert_eq!(be.cfg.rope_dim, ROPE);
    assert!((be.cfg.swiglu_clamp - 1.0).abs() < 1e-6);
    let m = be.dsv41.as_ref().unwrap();
    assert_eq!(m.cfg.kv_src, vec![-1, -1, 2, 2, 2, 5, 5, 5]);
    assert_eq!(m.cfg.topk_src, vec![-1, -1, 2, 2, 4, 5, 5, 7]);
    // Source layer: raw + [ckv | csc | comp | idx key]; the others only the raw row.
    assert_eq!(be.kv_dims[2], 4 * HD + IDX_D);
    assert_eq!(be.kv_dims[3], HD);
}

/// Prefill in one batch, in chunks, token by token, and with a truncate + replay must all agree.
#[test]
fn deepseek41_cpu_prefill_chunked_decode_and_truncate_agree() {
    for bf16 in [false, true] {
        let path = build_synthetic_deepseek41_gguf(if bf16 { "incb" } else { "inc" }, bf16);
        let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        // 20 tokens: past the 4-token window, 10 compressed rows > top_k (3): the sparse path runs.
        let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 11, 6, 2, 11, 13, 1, 5, 19, 3, 8, 12, 21, 7];
        let full = be.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        assert_eq!(full[0].len(), VOCAB);
        assert!(full[0].iter().all(|v| v.is_finite()));
        assert!(full[0].iter().any(|v| v.abs() > 1e-6));

        let mut be2 = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        be2.forward(&[item(1, prompt[..5].to_vec(), 0)]).unwrap();
        be2.forward(&[item(1, prompt[5..11].to_vec(), 5)]).unwrap();
        let chunked = be2.forward(&[item(1, prompt[11..].to_vec(), 11)]).unwrap();
        assert!(max_diff(&full[0], &chunked[0]) < 2e-3, "chunked prefill drifted: {}", max_diff(&full[0], &chunked[0]));

        let mut be3 = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        let mut last = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            last = be3.forward(&[item(1, vec![t], i)]).unwrap().remove(0);
        }
        assert!(max_diff(&full[0], &last) < 2e-3, "token-by-token drifted: {}", max_diff(&full[0], &last));

        // Roll back to an ODD length (mid compression block) and replay the tail.
        be3.truncate_seq(1, 9);
        let again = be3.forward(&[item(1, prompt[9..].to_vec(), 9)]).unwrap();
        assert!(max_diff(&full[0], &again[0]) < 2e-3, "truncate+replay drifted: {}", max_diff(&full[0], &again[0]));

        be3.truncate_seq(1, 12);
        let rows = be3.verify_draft(1, 12, &prompt[12..], &[0]).unwrap();
        assert_eq!(rows.len(), prompt.len() - 12);
        assert!(max_diff(rows.last().unwrap(), &full[0]) < 2e-3);
    }
}

/// The Engram hash, history cut and pad handling match the llama.cpp host loop.
#[test]
fn deepseek41_engram_hash_matches_reference_loop() {
    let ec = super::deepseek41::EngramCfg {
        layers: ENGRAM_LAYERS.iter().map(|&l| l as usize).collect(),
        ngram: E_NGRAM,
        heads: E_HEADS,
        head_dim: E_HEAD_DIM,
        mult: E_MULT.to_vec(),
        offsets: E_OFFSETS.to_vec(),
        primes: E_VOCAB.to_vec(),
        pad_id: E_PAD as usize,
        token_map: (0..VOCAB as i64).collect(),
    };
    let h = [5u32, 7, 9, 30];
    let rows = ec.rows(0, &h, 2);
    let m2 = 9u64.wrapping_mul(E_MULT[0]) ^ 7u64.wrapping_mul(E_MULT[1]);
    let m3 = m2 ^ 5u64.wrapping_mul(E_MULT[2]);
    assert_eq!(rows[0], (m2 % 13) as usize);
    assert_eq!(rows[1], (m2 % 17 + 13) as usize);
    assert_eq!(rows[2], (m3 % 19 + 30) as usize);
    assert_eq!(rows[3], (m3 % 23 + 49) as usize);
    // Sequence start: shifts before position 0 are blocked, so they read the pad token.
    let r0 = ec.rows(0, &h, 0);
    let pad = E_PAD as u64;
    let m2 = 5u64.wrapping_mul(E_MULT[0]) ^ pad.wrapping_mul(E_MULT[1]);
    assert_eq!(r0[0], (m2 % 13) as usize);
    // A dead (out of map) token blocks itself and every longer shift.
    let r3 = ec.rows(0, &h, 3);
    let m2 = pad.wrapping_mul(E_MULT[0]) ^ pad.wrapping_mul(E_MULT[1]);
    assert_eq!(r3[0], (m2 % 13) as usize);
}

#[test]
fn deepseek41_sinkhorn_is_doubly_normalised_and_rope_inverts() {
    let raw: Vec<f32> = (0..16).map(|i| ((i * 7 % 5) as f32 - 2.0) * 0.8).collect();
    let c = super::deepseek41::sinkhorn(&raw, 4, 20, 1e-6);
    for dst in 0..4 {
        let s: f32 = (0..4).map(|src| c[dst + 4 * src]).sum();
        assert!((s - 1.0).abs() < 1e-3, "row sum {s}");
    }
    for src in 0..4 {
        let s: f32 = (0..4).map(|dst| c[dst + 4 * src]).sum();
        assert!((s - 1.0).abs() < 1e-3, "col sum {s}");
    }
    let tab = super::deepseek41::RopeTab::new(8, 160000.0, Some((4.0, 32.0, 32.0, 1.0)));
    let orig: Vec<f32> = (0..16).map(|i| i as f32 * 0.1 - 0.5).collect();
    let mut v = orig.clone();
    tab.apply(&mut v, 8, 37, false);
    assert!(max_diff(&v, &orig) > 1e-3);
    tab.apply(&mut v, 8, 37, true);
    assert!(max_diff(&v, &orig) < 1e-5);
    // Position 0 is the identity.
    let mut z = orig.clone();
    tab.apply(&mut z, 8, 0, false);
    assert!(max_diff(&z, &orig) < 1e-7);
}
