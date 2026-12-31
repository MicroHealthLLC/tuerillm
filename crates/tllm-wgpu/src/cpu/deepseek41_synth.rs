//! Synthetic tiny DeepSeek-V4.1 (`deepseek41`) GGUF builder shared by the CPU / wgpu / CUDA parity tests.

use tllm_gguf::write::Builder;
use tllm_gguf::{GgmlType, Value};

pub const HIDDEN: usize = 32;
pub const VOCAB: usize = 24;
pub const HC: usize = 4;
pub const NH: usize = 4;
pub const HD: usize = 16;
pub const ROPE: usize = 8;
pub const QL: usize = 12;
pub const GROUPS: usize = 2;
pub const OL: usize = 8;
pub const WINDOW: usize = 4;
pub const IDX_H: usize = 2;
pub const IDX_D: usize = 16;
/// Budget of 3 compressed rows: prompts past 8 tokens exercise the sparse selection.
pub const TOP_K: usize = 3;
pub const NEXP: usize = 4;
pub const FF: usize = 16;
pub const N_LAYERS: usize = 8;
/// Mirrors the real layout: ratio-2 (CSA) layers, then ratio-1 (HCA, no gate tensor) layers.
pub const RATIOS: [u32; N_LAYERS] = [0, 0, 2, 2, 2, 1, 1, 1];
pub const KV_SRC: [u32; 2] = [2, 5];
pub const IDX_SRC: [u32; 4] = [2, 4, 5, 7];
pub const ENGRAM_LAYERS: [u32; 2] = [1, 3];
pub const E_HEAD_DIM: usize = 8;
pub const E_NGRAM: usize = 3;
pub const E_HEADS: usize = 2;
pub const E_VOCAB: [u64; 8] = [13, 17, 19, 23, 29, 31, 37, 41];
pub const E_OFFSETS: [u64; 8] = [0, 13, 30, 49, 72, 101, 132, 169];
pub const E_MULT: [u64; 6] =
    [23703573157769, 20109073645365, 8052911324071, 9150201938251, 3317310761111, 7719377301733];
pub const E_PAD: u32 = 2;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes()).collect()
}

/// `bf16`: the big projections (and the token / Engram tables) are BF16 instead of F32.
#[doc(hidden)]
pub fn build_synthetic_deepseek41_gguf(tag: &str, bf16: bool) -> std::path::PathBuf {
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
