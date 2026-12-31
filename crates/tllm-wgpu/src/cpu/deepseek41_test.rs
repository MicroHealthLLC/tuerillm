//! Synthetic tiny DeepSeek-V4.1 (`deepseek41`) GGUF builder and CPU consistency tests (GPU parity lives in `backend.rs`).

use super::*;
use tllm_gguf::write::Builder;
use tllm_gguf::Value;

pub(crate) const HIDDEN: usize = 32;
pub(crate) const VOCAB: usize = 24;
const HC: usize = 4;
const NH: usize = 4;
const HD: usize = 16;
const ROPE: usize = 8;
const QL: usize = 12;
const GROUPS: usize = 2;
const OL: usize = 8;
const WINDOW: usize = 4;
const IDX_H: usize = 2;
const IDX_D: usize = 16;
/// Budget of 3 compressed rows: prompts past 8 tokens exercise the sparse selection.
const TOP_K: usize = 3;
const NEXP: usize = 4;
const FF: usize = 16;
pub(crate) const N_LAYERS: usize = 8;
/// Mirrors the real layout: ratio-2 (CSA) layers, then ratio-1 (HCA, no gate tensor) layers.
const RATIOS: [u32; N_LAYERS] = [0, 0, 2, 2, 2, 1, 1, 1];
const KV_SRC: [u32; 2] = [2, 5];
const IDX_SRC: [u32; 4] = [2, 4, 5, 7];
const ENGRAM_LAYERS: [u32; 2] = [1, 3];
const E_HEAD_DIM: usize = 8;
const E_NGRAM: usize = 3;
const E_HEADS: usize = 2;
const E_VOCAB: [u64; 8] = [13, 17, 19, 23, 29, 31, 37, 41];
const E_OFFSETS: [u64; 8] = [0, 13, 30, 49, 72, 101, 132, 169];
const E_MULT: [u64; 6] = [23703573157769, 20109073645365, 8052911324071, 9150201938251, 3317310761111, 7719377301733];
const E_PAD: u32 = 2;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes()).collect()
}

/// `bf16`: the big projections (and the token / Engram tables) are BF16 instead of F32.
pub(crate) fn build_synthetic_deepseek41_gguf(tag: &str, bf16: bool) -> std::path::PathBuf {
    let pat = |len: usize, seed: f32| -> Vec<f32> {
        (0..len).map(|i| (((i as f32 + seed) * 0.37).cos()) * 0.2 + 0.03 * ((i as f32 * seed).sin())).collect()
    };
    let e_rows = (E_OFFSETS[7] + E_VOCAB[7]) as usize;
    let e_in = E_HEAD_DIM * (E_NGRAM - 1) * E_HEADS;
    let hc_dim = HC * HIDDEN;
    let mix = (2 + HC) * HC;
    let a = "deepseek41";
    let u32s = |v: &[u32]| Value::Array(v.iter().map(|&x| Value::U32(x)).collect());
    let mut b = Builder::new()
        .kv("general.architecture", Value::String(a.into()))
        .kv(&format!("{a}.block_count"), Value::U32(N_LAYERS as u32))
        .kv(&format!("{a}.embedding_length"), Value::U32(HIDDEN as u32))
        .kv(&format!("{a}.context_length"), Value::U32(256))
        .kv(&format!("{a}.vocab_size"), Value::U32(VOCAB as u32))
        .kv(&format!("{a}.attention.head_count"), Value::U32(NH as u32))
        .kv(&format!("{a}.attention.head_count_kv"), Value::U32(1))
        .kv(&format!("{a}.attention.key_length"), Value::U32(HD as u32))
        .kv(&format!("{a}.attention.value_length"), Value::U32(HD as u32))
        .kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6))
        .kv(&format!("{a}.rope.dimension_count"), Value::U32(ROPE as u32))
        .kv(&format!("{a}.rope.freq_base"), Value::F32(10000.0))
        .kv(&format!("{a}.rope.scaling.type"), Value::String("yarn".into()))
        .kv(&format!("{a}.rope.scaling.factor"), Value::F32(4.0))
        .kv(&format!("{a}.rope.scaling.original_context_length"), Value::U32(32))
        .kv(&format!("{a}.rope.scaling.yarn_beta_fast"), Value::F32(32.0))
        .kv(&format!("{a}.rope.scaling.yarn_beta_slow"), Value::F32(1.0))
        .kv(&format!("{a}.expert_count"), Value::U32(NEXP as u32))
        .kv(&format!("{a}.expert_used_count"), Value::U32(2))
        .kv(&format!("{a}.expert_gating_func"), Value::U32(4))
        .kv(&format!("{a}.expert_feed_forward_length"), Value::U32(FF as u32))
        .kv(&format!("{a}.expert_shared_count"), Value::U32(1))
        .kv(&format!("{a}.expert_weights_scale"), Value::F32(1.5))
        .kv(&format!("{a}.expert_weights_norm"), Value::Bool(true))
        .kv(&format!("{a}.swiglu_clamp_exp"), Value::Array(vec![Value::F32(1.0); N_LAYERS]))
        .kv(&format!("{a}.swiglu_clamp_shexp"), Value::Array(vec![Value::F32(1.0); N_LAYERS]))
        .kv(&format!("{a}.attention.q_lora_rank"), Value::U32(QL as u32))
        .kv(&format!("{a}.attention.sliding_window"), Value::U32(WINDOW as u32))
        .kv(&format!("{a}.attention.indexer.head_count"), Value::U32(IDX_H as u32))
        .kv(&format!("{a}.attention.indexer.key_length"), Value::U32(IDX_D as u32))
        .kv(&format!("{a}.attention.indexer.top_k"), Value::U32(TOP_K as u32))
        .kv(&format!("{a}.attention.output_group_count"), Value::U32(GROUPS as u32))
        .kv(&format!("{a}.attention.output_lora_rank"), Value::U32(OL as u32))
        .kv(&format!("{a}.attention.compress_ratios"), u32s(&RATIOS))
        .kv(&format!("{a}.attention.compress_rope_freq_base"), Value::F32(160000.0))
        .kv(&format!("{a}.hyper_connection.count"), Value::U32(HC as u32))
        .kv(&format!("{a}.hyper_connection.sinkhorn_iterations"), Value::U32(20))
        .kv(&format!("{a}.hyper_connection.epsilon"), Value::F32(1e-6))
        .kv(&format!("{a}.attention.kv_source_layers"), u32s(&KV_SRC))
        .kv(&format!("{a}.attention.indexer.source_layers"), u32s(&IDX_SRC))
        .kv(&format!("{a}.ple.layers"), u32s(&ENGRAM_LAYERS))
        .kv(&format!("{a}.ple.ngram_size"), Value::U32(E_NGRAM as u32))
        .kv(&format!("{a}.ple.heads_per_ngram"), Value::U32(E_HEADS as u32))
        .kv(&format!("{a}.embedding_length_per_layer_input"), Value::U32(E_HEAD_DIM as u32))
        .kv(&format!("{a}.ple.layer_multipliers"), Value::Array(E_MULT.iter().map(|&v| Value::U64(v)).collect()))
        .kv(&format!("{a}.ple.head_offsets"), Value::Array(E_OFFSETS.iter().map(|&v| Value::U64(v)).collect()))
        .kv(&format!("{a}.ple.head_vocab_sizes"), Value::Array(E_VOCAB.iter().map(|&v| Value::U64(v)).collect()))
        .kv(&format!("{a}.engram.pad_token_id"), Value::U32(E_PAD))
        .kv(&format!("{a}.engram.token_map"), Value::Array((0..VOCAB as u32).map(Value::U32).collect()));
    let mut seed = 1.0f32;
    let mut w = |b: Builder, name: &str, dims: &[u64]| -> Builder {
        seed += 1.0;
        let n: usize = dims.iter().map(|&d| d as usize).product();
        if bf16 {
            b.tensor(name, dims, GgmlType::BF16, bf16_bytes(&pat(n, seed)))
        } else {
            b.tensor(name, dims, GgmlType::F32, f32_bytes(&pat(n, seed)))
        }
    };
    let ones = |n: usize| f32_bytes(&vec![1.0f32; n]);
    let (h, v) = (HIDDEN as u64, VOCAB as u64);
    b = w(b, "token_embd.weight", &[h, v]);
    b = w(b, "output.weight", &[h, v]);
    b = b.tensor("output_norm.weight", &[h], GgmlType::F32, ones(HIDDEN));
    b = w(b, "per_layer_token_embd.weight", &[E_HEAD_DIM as u64, e_rows as u64]);
    #[allow(clippy::needless_range_loop)]
    for l in 0..N_LAYERS {
        let p = format!("blk.{l}");
        b = b.tensor(&format!("{p}.attn_norm.weight"), &[h], GgmlType::F32, ones(HIDDEN));
        b = b.tensor(&format!("{p}.attn_sinks.weight"), &[NH as u64], GgmlType::F32, f32_bytes(&[0.3, -0.2, 0.1, 0.5]));
        b = w(b, &format!("{p}.attn_q_a.weight"), &[h, QL as u64]);
        b = b.tensor(&format!("{p}.attn_q_a_norm.weight"), &[QL as u64], GgmlType::F32, ones(QL));
        b = w(b, &format!("{p}.attn_q_b.weight"), &[QL as u64, (NH * HD) as u64]);
        b = w(b, &format!("{p}.attn_kv.weight"), &[h, HD as u64]);
        b = b.tensor(&format!("{p}.attn_kv_a_norm.weight"), &[HD as u64], GgmlType::F32, ones(HD));
        b = w(b, &format!("{p}.attn_output_a.weight"), &[(NH / GROUPS * HD) as u64, OL as u64, GROUPS as u64]);
        b = w(b, &format!("{p}.attn_output_b.weight"), &[(GROUPS * OL) as u64, h]);
        for k in ["attn", "ffn"] {
            b = b.tensor(
                &format!("{p}.hc_{k}_fn.weight"),
                &[hc_dim as u64, mix as u64],
                GgmlType::F32,
                f32_bytes(&pat(hc_dim * mix, 90.0 + l as f32).iter().map(|x| x * 0.3).collect::<Vec<_>>()),
            );
            b = b.tensor(
                &format!("{p}.hc_{k}_base.weight"),
                &[mix as u64],
                GgmlType::F32,
                f32_bytes(&pat(mix, 50.0 + l as f32)),
            );
            b = b.tensor(&format!("{p}.hc_{k}_scale.weight"), &[3], GgmlType::F32, f32_bytes(&[0.8, 0.6, 0.9]));
        }
        if KV_SRC.contains(&(l as u32)) {
            b = w(b, &format!("{p}.attn_compressor_kv.weight"), &[h, HD as u64]);
            if RATIOS[l] > 1 {
                b = w(b, &format!("{p}.attn_compressor_gate.weight"), &[h, HD as u64]);
            }
            b = b.tensor(&format!("{p}.attn_compressor_norm.weight"), &[HD as u64], GgmlType::F32, ones(HD));
            b = w(b, &format!("{p}.indexer.attn_k.weight"), &[HD as u64, IDX_D as u64]);
            b = b.tensor(&format!("{p}.indexer.k_norm.weight"), &[IDX_D as u64], GgmlType::F32, ones(IDX_D));
        }
        if IDX_SRC.contains(&(l as u32)) {
            b = w(b, &format!("{p}.indexer.attn_q_b.weight"), &[QL as u64, (IDX_H * IDX_D) as u64]);
            b = w(b, &format!("{p}.indexer.proj.weight"), &[h, IDX_H as u64]);
        }
        if ENGRAM_LAYERS.contains(&(l as u32)) {
            b = b.tensor(
                &format!("{p}.engram_gate.weight"),
                &[h, HC as u64],
                GgmlType::F32,
                f32_bytes(&pat(HIDDEN * HC, 17.0 + l as f32)),
            );
            b = w(b, &format!("{p}.engram_kv.weight"), &[e_in as u64, ((HC + 1) * HIDDEN) as u64]);
        }
        b = b.tensor(&format!("{p}.ffn_norm.weight"), &[h], GgmlType::F32, ones(HIDDEN));
        b = w(b, &format!("{p}.ffn_gate_inp.weight"), &[h, NEXP as u64]);
        b = b.tensor(
            &format!("{p}.exp_probs_b.bias"),
            &[NEXP as u64],
            GgmlType::F32,
            f32_bytes(&[0.05, -0.03, 0.02, 0.0]),
        );
        for n in ["gate", "up"] {
            b = w(b, &format!("{p}.ffn_{n}_exps.weight"), &[h, FF as u64, NEXP as u64]);
        }
        b = w(b, &format!("{p}.ffn_down_exps.weight"), &[FF as u64, h, NEXP as u64]);
        for n in ["gate", "up"] {
            b = w(b, &format!("{p}.ffn_{n}_shexp.weight"), &[h, FF as u64]);
        }
        b = w(b, &format!("{p}.ffn_down_shexp.weight"), &[FF as u64, h]);
    }
    // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
    let dir = std::env::temp_dir().join(format!("tllm-wgpu-dsv41-{tag}-{}", crate::test_uid()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("deepseek41.gguf");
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
