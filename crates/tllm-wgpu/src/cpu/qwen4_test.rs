//! Synthetic tiny Qwen4 (`qwen4exp`) GGUF builder and CPU consistency tests (the GPU parity tests live in `backend.rs`).

use super::*;
use tllm_gguf::write::Builder;
use tllm_gguf::Value;

pub(crate) const HIDDEN: usize = 32;
pub(crate) const VOCAB: usize = 24;
const HC: usize = 4;
const LR: usize = 16;
const NK: usize = 2;
const NV: usize = 4;
const DH: usize = 8;
const NQ: usize = 4;
const NKV: usize = 2;
const HD: usize = 16;
const IDX_H: usize = 2;
const IDX_D: usize = 8;
const KPOOL: usize = 2;
/// Budget of 4 tokens = 2 blocks, so prompts past ~6 tokens exercise the sparse selection.
const TOP_K: usize = 4;
const NEXP: usize = 4;
const FF: usize = 16;
/// Layers: `[lin, lin(PLE), lin, attn(QSA), lin, attn(QSA)]`.
pub(crate) const N_LAYERS: usize = 6;
const REC: [bool; N_LAYERS] = [true, true, true, false, true, false];
const PLE_LAYER: usize = 1;
const PLE_HEAD_DIM: usize = 8;
const PLE_NGRAM: usize = 3;
const PLE_PER_GRAM: usize = 2;
const PLE_CONV_K: usize = 3;
const PLE_EOS: u32 = 23;
const PLE_VOCAB: [u64; 4] = [13, 17, 19, 23];
const PLE_OFFSETS: [u64; 4] = [0, 13, 30, 49];
const PLE_MULT: [u64; 3] = [23703573157769, 20109073645365, 8052911324071];

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes()).collect()
}

/// `bf16`: the big projections (and the PLE / token tables) are BF16 instead of F32, like the real file.
pub(crate) fn build_synthetic_qwen4_gguf(tag: &str, bf16: bool) -> std::path::PathBuf {
    build_synthetic_qwen4_gguf_opts(tag, bf16, false)
}

/// `mtp`: also write the in-file MTP head `blk.{N_LAYERS}` (attention + MoE layer and `nextn.*`).
pub(crate) fn build_synthetic_qwen4_gguf_opts(tag: &str, bf16: bool, mtp: bool) -> std::path::PathBuf {
    let pat = |len: usize, seed: f32| -> Vec<f32> {
        (0..len).map(|i| (((i as f32 + seed) * 0.37).cos()) * 0.18 + 0.03 * ((i as f32 * seed).sin())).collect()
    };
    let ple_rows: usize = (PLE_OFFSETS[3] + PLE_VOCAB[3]) as usize;
    let ple_emb_dim = PLE_HEAD_DIM * (PLE_NGRAM - 1) * PLE_PER_GRAM;
    assert_eq!(ple_emb_dim, HIDDEN);
    let hc_dim = HC * HIDDEN;
    let qkv_dim = 2 * NK * DH + NV * DH;
    let v_dim = NV * DH;
    let n_blocks = N_LAYERS + usize::from(mtp);
    let rec_of = |i: usize| i < N_LAYERS && REC[i];
    let mut b = Builder::new()
        .kv("general.architecture", Value::String("qwen4exp".into()))
        .kv("qwen4exp.block_count", Value::U32((N_LAYERS + usize::from(mtp)) as u32))
        .kv("qwen4exp.nextn_predict_layers", Value::U32(u32::from(mtp)))
        .kv("qwen4exp.embedding_length", Value::U32(HIDDEN as u32))
        .kv("qwen4exp.context_length", Value::U32(256))
        .kv("qwen4exp.vocab_size", Value::U32(VOCAB as u32))
        .kv("qwen4exp.attention.head_count", Value::U32(NQ as u32))
        .kv("qwen4exp.attention.head_count_kv", Value::U32(NKV as u32))
        .kv("qwen4exp.attention.key_length", Value::U32(HD as u32))
        .kv("qwen4exp.attention.value_length", Value::U32(HD as u32))
        .kv("qwen4exp.attention.layer_norm_rms_epsilon", Value::F32(1e-6))
        .kv("qwen4exp.rope.dimension_count", Value::U32(8))
        .kv("qwen4exp.rope.freq_base", Value::F32(10000.0))
        .kv("qwen4exp.expert_count", Value::U32(NEXP as u32))
        .kv("qwen4exp.expert_used_count", Value::U32(2))
        .kv("qwen4exp.expert_feed_forward_length", Value::U32(FF as u32))
        .kv("qwen4exp.expert_shared_feed_forward_length", Value::U32(FF as u32))
        .kv("qwen4exp.ssm.conv_kernel", Value::U32(4))
        .kv("qwen4exp.ssm.state_size", Value::U32(DH as u32))
        .kv("qwen4exp.ssm.group_count", Value::U32(NK as u32))
        .kv("qwen4exp.ssm.time_step_rank", Value::U32(NV as u32))
        .kv("qwen4exp.ssm.inner_size", Value::U32(v_dim as u32))
        .kv("qwen4exp.hyper_connection.count", Value::U32(HC as u32))
        .kv("qwen4exp.hyper_connection.low_rank", Value::U32(LR as u32))
        .kv("qwen4exp.attention.indexer.head_count", Value::U32(IDX_H as u32))
        .kv("qwen4exp.attention.indexer.key_length", Value::U32(IDX_D as u32))
        .kv("qwen4exp.attention.indexer.top_k", Value::U32(TOP_K as u32))
        .kv(
            "qwen4exp.attention.compress_ratios",
            Value::Array((0..n_blocks).map(|i| Value::U32(if rec_of(i) { 0 } else { KPOOL as u32 })).collect()),
        )
        .kv(
            "qwen4exp.attention.recurrent_layers",
            Value::Array((0..n_blocks).map(|i| Value::Bool(rec_of(i))).collect()),
        )
        .kv("qwen4exp.ple.layers", Value::Array(vec![Value::U32(PLE_LAYER as u32)]))
        .kv("qwen4exp.ple.ngram_size", Value::U32(PLE_NGRAM as u32))
        .kv("qwen4exp.ple.heads_per_ngram", Value::U32(PLE_PER_GRAM as u32))
        .kv("qwen4exp.ple.conv_kernel", Value::U32(PLE_CONV_K as u32))
        .kv("qwen4exp.ple.eos_token_id", Value::U32(PLE_EOS))
        .kv("qwen4exp.ple.image_token_id", Value::U32(22))
        .kv("qwen4exp.embedding_length_per_layer_input", Value::U32(PLE_HEAD_DIM as u32))
        .kv("qwen4exp.ple.layer_multipliers", Value::Array(PLE_MULT.iter().map(|&v| Value::U64(v)).collect()))
        .kv("qwen4exp.ple.head_offsets", Value::Array(PLE_OFFSETS.iter().map(|&v| Value::U64(v)).collect()))
        .kv("qwen4exp.ple.head_vocab_sizes", Value::Array(PLE_VOCAB.iter().map(|&v| Value::U64(v)).collect()));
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
    b = w(b, "token_embd.weight", &[HIDDEN as u64, VOCAB as u64]);
    b = w(b, "output.weight", &[HIDDEN as u64, VOCAB as u64]);
    b = b.tensor("output_hc_norm.weight", &[hc_dim as u64], GgmlType::F32, ones(hc_dim));
    b = w(b, "output_hc_down.weight", &[hc_dim as u64, LR as u64]);
    b = w(b, "output_hc_up.weight", &[LR as u64, hc_dim as u64]);
    b = w(b, "per_layer_token_embd.weight", &[PLE_HEAD_DIM as u64, ple_rows as u64]);
    #[allow(clippy::needless_range_loop)]
    for l in 0..n_blocks {
        let p = format!("blk.{l}");
        for hcn in ["attn", "ffn"] {
            b = b.tensor(&format!("{p}.hc_{hcn}_norm.weight"), &[hc_dim as u64], GgmlType::F32, ones(hc_dim));
            b = w(b, &format!("{p}.hc_{hcn}_down_inject.weight"), &[hc_dim as u64, (LR + HC) as u64]);
            b = w(b, &format!("{p}.hc_{hcn}_up.weight"), &[LR as u64, hc_dim as u64]);
        }
        if rec_of(l) {
            b = w(b, &format!("{p}.attn_qkv_gate.weight"), &[HIDDEN as u64, (qkv_dim + v_dim) as u64]);
            b = w(b, &format!("{p}.ssm_beta_alpha.weight"), &[HIDDEN as u64, (2 * NV) as u64]);
            b = b.tensor(
                &format!("{p}.ssm_conv1d.weight"),
                &[4, qkv_dim as u64],
                GgmlType::F32,
                f32_bytes(&pat(4 * qkv_dim, 40.0 + l as f32)),
            );
            b = b.tensor(&format!("{p}.ssm_dt.bias"), &[NV as u64], GgmlType::F32, f32_bytes(&[0.1, -0.1, 0.2, 0.0]));
            b = b.tensor(&format!("{p}.ssm_a"), &[NV as u64], GgmlType::F32, f32_bytes(&[-0.5, -0.8, -0.3, -1.0]));
            b = b.tensor(&format!("{p}.ssm_norm.weight"), &[DH as u64], GgmlType::F32, ones(DH));
            b = w(b, &format!("{p}.ssm_out.weight"), &[v_dim as u64, HIDDEN as u64]);
        } else {
            b = w(b, &format!("{p}.attn_q.weight"), &[HIDDEN as u64, (NQ * HD * 2) as u64]);
            b = w(b, &format!("{p}.attn_k.weight"), &[HIDDEN as u64, (NKV * HD) as u64]);
            b = w(b, &format!("{p}.attn_v.weight"), &[HIDDEN as u64, (NKV * HD) as u64]);
            b = w(b, &format!("{p}.attn_output.weight"), &[(NQ * HD) as u64, HIDDEN as u64]);
            b = b.tensor(&format!("{p}.attn_q_norm.weight"), &[HD as u64], GgmlType::F32, ones(HD));
            b = b.tensor(&format!("{p}.attn_k_norm.weight"), &[HD as u64], GgmlType::F32, ones(HD));
            b = w(b, &format!("{p}.indexer.q_proj.weight"), &[HIDDEN as u64, (IDX_H * IDX_D) as u64]);
            b = w(b, &format!("{p}.indexer.k_proj.weight"), &[HIDDEN as u64, IDX_D as u64]);
            b = b.tensor(&format!("{p}.indexer.q_norm.weight"), &[IDX_D as u64], GgmlType::F32, ones(IDX_D));
            b = b.tensor(&format!("{p}.indexer.k_norm.weight"), &[IDX_D as u64], GgmlType::F32, ones(IDX_D));
        }
        if l == PLE_LAYER {
            b = w(b, &format!("{p}.ple_key.weight"), &[HIDDEN as u64, hc_dim as u64]);
            b = w(b, &format!("{p}.ple_value.weight"), &[HIDDEN as u64, HIDDEN as u64]);
            for n in ["norm_key", "norm_query", "norm_conv"] {
                b = b.tensor(&format!("{p}.ple_{n}.weight"), &[hc_dim as u64], GgmlType::F32, ones(hc_dim));
            }
            b = w(b, &format!("{p}.ple_conv1d.weight"), &[PLE_CONV_K as u64, hc_dim as u64]);
        }
        b = w(b, &format!("{p}.ffn_gate_inp.weight"), &[HIDDEN as u64, NEXP as u64]);
        for n in ["gate", "up"] {
            b = w(b, &format!("{p}.ffn_{n}_exps.weight"), &[HIDDEN as u64, FF as u64, NEXP as u64]);
        }
        b = w(b, &format!("{p}.ffn_down_exps.weight"), &[FF as u64, HIDDEN as u64, NEXP as u64]);
        for n in ["gate", "up"] {
            b = w(b, &format!("{p}.ffn_{n}_shexp.weight"), &[HIDDEN as u64, FF as u64]);
        }
        b = w(b, &format!("{p}.ffn_down_shexp.weight"), &[FF as u64, HIDDEN as u64]);
        b = b.tensor(
            &format!("{p}.ffn_gate_inp_shexp.weight"),
            &[HIDDEN as u64],
            GgmlType::F32,
            f32_bytes(&pat(HIDDEN, 7.0)),
        );
        if l == N_LAYERS {
            b = w(b, &format!("{p}.nextn.eh_proj.weight"), &[(2 * HIDDEN) as u64, HIDDEN as u64]);
            b = b.tensor(&format!("{p}.nextn.enorm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            b = b.tensor(&format!("{p}.nextn.hnorm.weight"), &[hc_dim as u64], GgmlType::F32, ones(hc_dim));
            b = b.tensor(&format!("{p}.nextn.hc_head_norm.weight"), &[hc_dim as u64], GgmlType::F32, ones(hc_dim));
            b = w(b, &format!("{p}.nextn.hc_head_down.weight"), &[hc_dim as u64, LR as u64]);
            b = w(b, &format!("{p}.nextn.hc_head_up.weight"), &[LR as u64, hc_dim as u64]);
        }
    }
    // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
    let dir = std::env::temp_dir().join(format!("tllm-wgpu-qwen4-{tag}-{}", crate::test_uid()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("qwen4exp.gguf");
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
fn qwen4_config_and_layout() {
    let path = build_synthetic_qwen4_gguf("cfg", false);
    let be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    assert_eq!(be.cfg.family, Family::Qwen4);
    assert_eq!(be.cfg.n_layers, N_LAYERS);
    assert_eq!(be.cfg.is_recurrent, REC.to_vec());
    assert!(be.cfg.moe_norm_weights);
    assert_eq!(be.kv_dims[3], NKV * HD + IDX_D);
    assert_eq!(be.kv_dims[0], 0);
    assert!(be.initial_recurrent[0].is_some() && be.initial_recurrent[3].is_none());
    // PLE layer carries the conv history (`(k-1) * ngram` rows of hc * hidden) after the DeltaNet state.
    let extra = (PLE_CONV_K - 1) * PLE_NGRAM * HC * HIDDEN;
    assert_eq!(be.initial_recurrent[PLE_LAYER].as_ref().unwrap().delta_s.len(), NV * DH * DH + extra);
}

/// Prefill in one batch, in chunks, token by token, and with a truncate + replay must all agree.
#[test]
fn qwen4_cpu_prefill_chunked_decode_and_truncate_agree() {
    for bf16 in [false, true] {
        let path = build_synthetic_qwen4_gguf(if bf16 { "incb" } else { "inc" }, bf16);
        let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        // Includes the PLE EOS token (23) mid-prompt: it resets the n-gram window.
        let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 23, 6, 2, 11, 13, 1, 5];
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

        // Roll back to 8 tokens and replay the tail.
        // (snapshots exist at every position of the token-by-token run)
        be3.truncate_seq(1, 8);
        let again = be3.forward(&[item(1, prompt[8..].to_vec(), 8)]).unwrap();
        assert!(max_diff(&full[0], &again[0]) < 2e-3, "truncate+replay drifted: {}", max_diff(&full[0], &again[0]));

        // Verify batch: per-position logits equal the single-token decode logits.
        be3.truncate_seq(1, 8);
        let rows = be3.verify_draft(1, 8, &prompt[8..], &[0]).unwrap();
        assert_eq!(rows.len(), prompt.len() - 8);
        assert!(max_diff(rows.last().unwrap(), &full[0]) < 2e-3);
    }
}

/// The n-gram hash and EOS window cut match the llama.cpp host loop.
#[test]
fn qwen4_ple_hash_matches_reference_loop() {
    let pc = super::qwen4::PleCfg {
        layer: 1,
        ngram: PLE_NGRAM,
        per_gram: PLE_PER_GRAM,
        conv_k: PLE_CONV_K,
        eos: PLE_EOS,
        img: 22,
        head_dim: PLE_HEAD_DIM,
        mult: PLE_MULT.to_vec(),
        offsets: PLE_OFFSETS.to_vec(),
        vocab: PLE_VOCAB.to_vec(),
    };
    let rows = pc.rows(&[5, 7, 9]);
    let m2 = 5u64.wrapping_mul(PLE_MULT[0]) ^ 7u64.wrapping_mul(PLE_MULT[1]);
    let m3 = m2 ^ 9u64.wrapping_mul(PLE_MULT[2]);
    assert_eq!(rows[0], (m2 % 13) as usize);
    assert_eq!(rows[1], (m2 % 17 + 13) as usize);
    assert_eq!(rows[2], (m3 % 19 + 30) as usize);
    assert_eq!(rows[3], (m3 % 23 + 49) as usize);
}

/// The MTP head loads from `blk.{N_LAYERS}` / `nextn.*`, does not change the target, and the oracle's incremental
/// catch-up (several propose calls over a growing history, KV rewritten from the real hidden rows) equals feeding
/// the whole history at once.
#[test]
fn qwen4_mtp_cpu_oracle_loads_and_catch_up_is_chunk_invariant() {
    for bf16 in [false, true] {
        let tag = if bf16 { "mtpb" } else { "mtp" };
        let path = build_synthetic_qwen4_gguf_opts(tag, bf16, true);
        let plain = build_synthetic_qwen4_gguf_opts(&format!("{tag}-plain"), bf16, false);
        let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        assert!(be.q4_has_mtp());
        assert_eq!(be.cfg.n_layers, N_LAYERS);
        assert!(be.q4_desc().unwrap().mtp.is_some());
        assert!(!CpuGgufBackend::load(&plain, TieredBudget::default()).unwrap().q4_has_mtp());
        be.q4_capture_hidden();
        let hist = vec![0u32, 3, 5, 7, 9, 4, 8, 23, 6, 2, 11, 13, 1, 5, 7, 3];
        // Incremental: the target runs 5 positions, propose; 4 more, propose; 3 more, propose; and so on.
        let mut pos = 0usize;
        let mut last = None;
        for step in [5usize, 4, 3, 3] {
            let rows = be.forward(&[item(1, hist[pos..pos + step].to_vec(), pos)]).unwrap();
            assert_eq!(rows[0].len(), VOCAB);
            pos += step;
            // History includes one more token that the target has not run yet.
            last = Some(be.q4_mtp_propose(1, &hist[..pos + 1], 3).unwrap());
        }
        let (drafts, rows) = last.unwrap();
        assert_eq!(drafts.len(), 3);
        assert!(rows.iter().all(|r| r.len() == VOCAB && r.iter().all(|v| v.is_finite())));
        // One shot at the final length.
        let mut be2 = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        be2.q4_capture_hidden();
        be2.forward(&[item(1, hist[..pos].to_vec(), 0)]).unwrap();
        let (drafts2, rows2) = be2.q4_mtp_propose(1, &hist[..pos + 1], 3).unwrap();
        for (i, (a, b)) in rows.iter().zip(&rows2).enumerate() {
            assert!(max_diff(a, b) < 2e-3, "draft step {i} drifted: {}", max_diff(a, b));
        }
        assert_eq!(drafts, drafts2);
        // Rolling the target back and re-proposing rewrites the KV.
        be.truncate_seq(1, 9);
        be.forward(&[item(1, hist[9..pos].to_vec(), 9)]).unwrap();
        let (d3, rows3) = be.q4_mtp_propose(1, &hist[..pos + 1], 3).unwrap();
        assert_eq!(d3, drafts2);
        for (a, b) in rows3.iter().zip(&rows2) {
            assert!(max_diff(a, b) < 2e-3);
        }
    }
}
