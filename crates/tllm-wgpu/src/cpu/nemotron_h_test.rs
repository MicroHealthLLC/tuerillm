//! Synthetic Nemotron-H GGUF builder and CPU reference tests (the GPU parity tests live in `backend.rs`).

use super::*;
use crate::config::NemotronLayer;
use tllm_gguf::write::Builder;
use tllm_gguf::Value;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Valid random blocks of `ty` (`n_elems` weights): small f16 scales, random quants. Both the CPU and the
/// GPU kernels decode them, so they exercise a quant type without needing a quantizer.
fn rand_blocks(ty: GgmlType, n_elems: usize, seed: u32) -> Vec<u8> {
    let (blk_elems, blk_bytes) = ty.block();
    let n_blocks = n_elems / blk_elems as usize;
    let mut st = seed.wrapping_mul(2654435761).wrapping_add(12345);
    let mut next = move || {
        st = st.wrapping_mul(1664525).wrapping_add(1013904223);
        (st >> 16) as u8
    };
    let mut out = Vec::with_capacity(n_blocks * blk_bytes as usize);
    for _ in 0..n_blocks {
        let mut blk = vec![0u8; blk_bytes as usize];
        for b in blk.iter_mut() {
            *b = next();
        }
        // f16 scale `d` (0.02..0.06) and, for the `_1` types, offset `m` (-0.05..0.05).
        let d = half::f16::from_f32(0.02 + 0.04 * (next() as f32 / 255.0)).to_bits().to_le_bytes();
        blk[..2].copy_from_slice(&d);
        if matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1) {
            let m = half::f16::from_f32(-0.05 + 0.1 * (next() as f32 / 255.0)).to_bits().to_le_bytes();
            blk[2..4].copy_from_slice(&m);
        }
        out.extend_from_slice(&blk);
    }
    out
}

/// Synthetic 6-layer `nemotron_h_moe` GGUF (`M E * E M E`): two Mamba-2 layers (8 heads x 4, `d_state` 32,
/// 2 groups), one NoPE GQA attention layer and three sigmoid-routed squared-ReLU MoE layers with an
/// ungated shared expert. With `quant`, the SSM / expert / shared-expert weights use the legacy block
/// types a real bartowski file uses (Q5_0, Q4_1, Q5_1, Q8_0, Q4_0). With `tokenizer`, a 12-token vocab is
/// embedded so llama.cpp can load the file for the logits cross-check.
pub(crate) fn build_synthetic_nemotron_h_gguf(tag: &str, quant: bool, tokenizer: bool) -> std::path::PathBuf {
    let hidden = 32usize;
    let vocab = 12usize;
    let n_head = 8usize;
    let head_dim = 4usize;
    let d_inner = n_head * head_dim;
    let d_state = 32usize;
    let n_group = 2usize;
    let d_conv = 4usize;
    let conv_dim = d_inner + 2 * n_group * d_state;
    let d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;
    let (n_q, n_kv, hd) = (2usize, 1usize, 8usize);
    let (q_dim, kv_dim) = (n_q * hd, n_kv * hd);
    let (n_exp, top_k, eff, sff) = (6usize, 2usize, 32usize, 64usize);
    let pat =
        |len: usize, seed: f32| -> Vec<f32> { (0..len).map(|i| (((i as f32 + seed) * 0.17).cos()) * 0.25).collect() };
    let ones_h = vec![1.0f32; hidden];
    // (kv heads, ffn) per layer: 0,0 = Mamba; kv>0 = attention; 0,ff = MoE.
    let kinds = ['M', 'E', '*', 'E', 'M', 'E'];
    let kv_arr: Vec<Value> = kinds.iter().map(|&k| Value::U32(u32::from(k == '*') * n_kv as u32)).collect();
    let ff_arr: Vec<Value> = kinds.iter().map(|&k| Value::U32(if k == 'E' { eff as u32 } else { 0 })).collect();
    let mut b = Builder::new()
        .kv("general.architecture", Value::String("nemotron_h_moe".into()))
        .kv("nemotron_h_moe.block_count", Value::U32(kinds.len() as u32))
        .kv("nemotron_h_moe.embedding_length", Value::U32(hidden as u32))
        .kv("nemotron_h_moe.attention.head_count", Value::U32(n_q as u32))
        .kv("nemotron_h_moe.attention.head_count_kv", Value::Array(kv_arr))
        .kv("nemotron_h_moe.feed_forward_length", Value::Array(ff_arr))
        .kv("nemotron_h_moe.attention.key_length", Value::U32(hd as u32))
        .kv("nemotron_h_moe.attention.value_length", Value::U32(hd as u32))
        .kv("nemotron_h_moe.rope.dimension_count", Value::U32(4))
        .kv("nemotron_h_moe.expert_count", Value::U32(n_exp as u32))
        .kv("nemotron_h_moe.expert_used_count", Value::U32(top_k as u32))
        .kv("nemotron_h_moe.expert_feed_forward_length", Value::U32(eff as u32))
        .kv("nemotron_h_moe.expert_shared_feed_forward_length", Value::U32(sff as u32))
        .kv("nemotron_h_moe.expert_shared_count", Value::U32(1))
        .kv("nemotron_h_moe.expert_weights_norm", Value::Bool(true))
        .kv("nemotron_h_moe.expert_weights_scale", Value::F32(2.5))
        .kv("nemotron_h_moe.ssm.conv_kernel", Value::U32(d_conv as u32))
        .kv("nemotron_h_moe.ssm.state_size", Value::U32(d_state as u32))
        .kv("nemotron_h_moe.ssm.group_count", Value::U32(n_group as u32))
        .kv("nemotron_h_moe.ssm.inner_size", Value::U32(d_inner as u32))
        .kv("nemotron_h_moe.ssm.time_step_rank", Value::U32(n_head as u32))
        .kv("nemotron_h_moe.vocab_size", Value::U32(vocab as u32))
        .kv("nemotron_h_moe.context_length", Value::U32(128))
        .kv("nemotron_h_moe.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
        .kv("nemotron_h_moe.attention.layer_norm_epsilon", Value::F32(1e-5));
    if tokenizer {
        let toks: Vec<Value> = ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i"]
            .iter()
            .map(|t| Value::String((*t).into()))
            .collect();
        b = b
            .kv("tokenizer.ggml.model", Value::String("gpt2".into()))
            .kv("tokenizer.ggml.pre", Value::String("default".into()))
            .kv("tokenizer.ggml.tokens", Value::Array(toks))
            .kv(
                "tokenizer.ggml.token_type",
                Value::Array((0..vocab).map(|i| Value::I32(if i < 3 { 3 } else { 1 })).collect()),
            )
            .kv("tokenizer.ggml.merges", Value::Array(vec![Value::String("a b".into())]))
            .kv("tokenizer.ggml.bos_token_id", Value::U32(1))
            .kv("tokenizer.ggml.eos_token_id", Value::U32(2))
            .kv("tokenizer.ggml.unknown_token_id", Value::U32(0));
    }
    // `w`: an f32 pattern, or (with `quant`) random blocks of `qty` when the row length allows it.
    let mut seed = 1.0f32;
    let mut w = |b: Builder, name: &str, dims: &[u64], qty: GgmlType| -> Builder {
        seed += 1.0;
        let n: usize = dims.iter().map(|&d| d as usize).product();
        if quant && n.is_multiple_of(32) && dims[0].is_multiple_of(32) {
            b.tensor(name, dims, qty, rand_blocks(qty, n, seed as u32))
        } else {
            b.tensor(name, dims, GgmlType::F32, f32_bytes(&pat(n, seed)))
        }
    };
    b = b.tensor(
        "token_embd.weight",
        &[hidden as u64, vocab as u64],
        GgmlType::F32,
        f32_bytes(&pat(hidden * vocab, 1.0)),
    );
    for (il, &k) in kinds.iter().enumerate() {
        let p = format!("blk.{il}");
        b = b.tensor(&format!("{p}.attn_norm.weight"), &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h));
        match k {
            'M' => {
                b = w(b, &format!("{p}.ssm_in.weight"), &[hidden as u64, d_in_proj as u64], GgmlType::Q5_0);
                b = b
                    .tensor(
                        &format!("{p}.ssm_conv1d.weight"),
                        &[d_conv as u64, conv_dim as u64],
                        GgmlType::F32,
                        f32_bytes(&pat(d_conv * conv_dim, 6.0 + il as f32)),
                    )
                    .tensor(
                        &format!("{p}.ssm_conv1d.bias"),
                        &[conv_dim as u64],
                        GgmlType::F32,
                        f32_bytes(&pat(conv_dim, 7.0 + il as f32)),
                    )
                    .tensor(
                        &format!("{p}.ssm_dt.bias"),
                        &[n_head as u64],
                        GgmlType::F32,
                        f32_bytes(&(0..n_head).map(|i| -1.0 + 0.3 * i as f32).collect::<Vec<_>>()),
                    )
                    .tensor(
                        &format!("{p}.ssm_a"),
                        &[1, n_head as u64],
                        GgmlType::F32,
                        f32_bytes(&(0..n_head).map(|i| -(0.3 + 0.35 * i as f32)).collect::<Vec<_>>()),
                    )
                    .tensor(
                        &format!("{p}.ssm_d"),
                        &[1, n_head as u64],
                        GgmlType::F32,
                        f32_bytes(&(0..n_head).map(|i| 0.5 + 0.1 * i as f32).collect::<Vec<_>>()),
                    )
                    .tensor(
                        &format!("{p}.ssm_norm.weight"),
                        &[(d_inner / n_group) as u64, n_group as u64],
                        GgmlType::F32,
                        f32_bytes(&(0..d_inner).map(|i| 0.8 + 0.01 * i as f32).collect::<Vec<_>>()),
                    );
                b = w(b, &format!("{p}.ssm_out.weight"), &[d_inner as u64, hidden as u64], GgmlType::Q8_0);
            }
            '*' => {
                b = w(b, &format!("{p}.attn_q.weight"), &[hidden as u64, q_dim as u64], GgmlType::Q8_0);
                b = w(b, &format!("{p}.attn_k.weight"), &[hidden as u64, kv_dim as u64], GgmlType::Q8_0);
                b = w(b, &format!("{p}.attn_v.weight"), &[hidden as u64, kv_dim as u64], GgmlType::Q8_0);
                b = w(b, &format!("{p}.attn_output.weight"), &[q_dim as u64, hidden as u64], GgmlType::Q5_0);
            }
            _ => {
                b = b
                    .tensor(
                        &format!("{p}.ffn_gate_inp.weight"),
                        &[hidden as u64, n_exp as u64],
                        GgmlType::F32,
                        f32_bytes(&pat(hidden * n_exp, 20.0 + il as f32)),
                    )
                    .tensor(
                        &format!("{p}.exp_probs_b.bias"),
                        &[n_exp as u64],
                        GgmlType::F32,
                        f32_bytes(&(0..n_exp).map(|i| 0.02 * i as f32 - 0.05).collect::<Vec<_>>()),
                    );
                // Mix the legacy block types across layers, like a real "Q4_K_M" file does.
                let (up_ty, down_ty) = match il % 3 {
                    0 => (GgmlType::Q5_0, GgmlType::Q8_0),
                    1 => (GgmlType::Q5_0, GgmlType::Q4_1),
                    _ => (GgmlType::Q5_1, GgmlType::Q5_0),
                };
                b = w(b, &format!("{p}.ffn_up_exps.weight"), &[hidden as u64, eff as u64, n_exp as u64], up_ty);
                b = w(b, &format!("{p}.ffn_down_exps.weight"), &[eff as u64, hidden as u64, n_exp as u64], down_ty);
                b = w(b, &format!("{p}.ffn_up_shexp.weight"), &[hidden as u64, sff as u64], GgmlType::Q5_1);
                b = w(b, &format!("{p}.ffn_down_shexp.weight"), &[sff as u64, hidden as u64], GgmlType::Q4_0);
            }
        }
    }
    b = b.tensor("output_norm.weight", &[hidden as u64], GgmlType::F32, f32_bytes(&ones_h));
    b = b.tensor("output.weight", &[hidden as u64, vocab as u64], GgmlType::F32, f32_bytes(&pat(hidden * vocab, 99.0)));
    // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
    let dir = std::env::temp_dir().join(format!("tllm-wgpu-nemotron-{tag}-{}", crate::test_uid()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("nemotron_h_moe.gguf");
    std::fs::write(&path, b.build()).unwrap();
    path
}

fn item(seq: u64, tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
    ForwardItem { seq, tokens, start_pos, block_table: vec![0], need_logits: true, embed_overrides: vec![] }
}

#[test]
fn synthetic_nemotron_h_config_and_placement() {
    let path = build_synthetic_nemotron_h_gguf("cfg", true, false);
    let backend = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    let cfg = &backend.cfg;
    assert_eq!(cfg.family, Family::NemotronH);
    assert_eq!(cfg.arch, tllm_core::arch::Arch::NemotronH);
    assert_eq!(
        cfg.nemotron_layers,
        vec![
            NemotronLayer::Mamba,
            NemotronLayer::Ffn,
            NemotronLayer::Attention,
            NemotronLayer::Ffn,
            NemotronLayer::Mamba,
            NemotronLayer::Ffn
        ]
    );
    assert_eq!(cfg.is_recurrent, vec![true, false, false, false, true, false]);
    assert_eq!(cfg.moe_gating, MoeGating::Sigmoid);
    assert!(cfg.moe_norm_weights);
    assert_eq!(cfg.act_kind, ActKind::SqRelu);
    assert_eq!(backend.kv_dims, vec![0, 0, 8, 0, 0, 0]);
    // The Mamba-2 weights are hot GPU-tier tensors (priority 1, like attention); experts are coldest.
    assert_eq!(tensor_priority("blk.0.ssm_in.weight", true), 1);
    assert_eq!(tensor_priority("blk.0.ssm_out.weight", true), 1);
    assert_eq!(tensor_priority("blk.0.ssm_conv1d.weight", true), 1);
    assert_eq!(tensor_priority("blk.1.ffn_up_shexp.weight", true), 0);
    assert_eq!(tensor_priority("blk.1.ffn_up_exps.weight", true), 4);
    assert!(backend.has_recurrent);
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
}

#[test]
fn synthetic_nemotron_h_prefill_decode_and_truncate_parity() {
    for quant in [false, true] {
        let path = build_synthetic_nemotron_h_gguf(if quant { "cpuq" } else { "cpu" }, quant, false);
        let mut backend = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        let prompt = vec![0u32, 3, 5, 7, 9];
        let full = backend.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        assert_eq!(full[0].len(), 12);
        assert!(full[0].iter().all(|v| v.is_finite()));
        // Incremental 2 + 2 + 1 must match the one-shot prefill.
        backend.forward(&[item(2, prompt[..2].to_vec(), 0)]).unwrap();
        backend.forward(&[item(2, prompt[2..4].to_vec(), 2)]).unwrap();
        let step = backend.forward(&[item(2, prompt[4..].to_vec(), 4)]).unwrap();
        let scale = full[0].iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        for (a, b) in full[0].iter().zip(&step[0]) {
            assert!((a - b).abs() <= 1e-3 * scale, "prefill vs incremental (quant={quant}): {a} vs {b}");
        }
        // Roll back to 2 tokens (a snapshot exists after each forward call) and replay the tail.
        backend.truncate_seq(2, 2);
        let rerun = backend.forward(&[item(2, prompt[2..].to_vec(), 2)]).unwrap();
        for (a, b) in full[0].iter().zip(&rerun[0]) {
            assert!((a - b).abs() <= 1e-3 * scale, "post-truncate (quant={quant}): {a} vs {b}");
        }
        // Mamba layers carry no KV; the attention layer does.
        assert!(backend.kv_caches[&2].k[0].is_empty());
        assert!(!backend.kv_caches[&2].k[2].is_empty());
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}

/// Cross-check against llama.cpp: `TLLM_NEMO_REF_DIR=/tmp/x cargo test -p tllm-wgpu --lib dump_nemotron_h -- --ignored`
/// writes `nemo_{f32,q}.gguf` (with a tiny tokenizer) and this backend's per-position logits `cpu_{f32,q}.txt`;
/// compare with `ref_logits nemo_f32.gguf 1 3 5 7 9 4` built from llama.cpp's `llama_get_logits_ith`.
#[test]
#[ignore]
fn dump_nemotron_h_reference_logits() {
    let Some(dir) = std::env::var_os("TLLM_NEMO_REF_DIR") else { return };
    let dir = std::path::PathBuf::from(dir);
    let prompt = [1u32, 3, 5, 7, 9, 4];
    for (quant, name) in [(false, "f32"), (true, "q")] {
        let path = build_synthetic_nemotron_h_gguf(name, quant, true);
        std::fs::copy(&path, dir.join(format!("nemo_{name}.gguf"))).unwrap();
        let mut backend = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        let mut out = String::new();
        for (pos, &t) in prompt.iter().enumerate() {
            let l = backend.forward(&[item(1, vec![t], pos)]).unwrap();
            out.push_str(&l[0].iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(" "));
            out.push('\n');
        }
        std::fs::write(dir.join(format!("cpu_{name}.txt")), out).unwrap();
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}
