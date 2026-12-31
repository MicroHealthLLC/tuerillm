//! Greedy continuation of a text prompt through `Backend::forward_step` (the path `desktop serve` uses).
//!
//! `cargo run --release -p tllm-wgpu --example greedy_text -- model.gguf "prompt" [n=24]`
//! Prints the prompt ids and the generated ids / text. Run with `TLLM_WGPU_NO_GEMMA4_GRAPH=1` (per-op reference
//! path) and without it to compare the resident graph against the reference token for token.
// wgpu 29's `Buffer -> Dispatch -> CoreBuffer -> ContextWgpuCore -> Global -> hub` chain is deeper than the default
// 128 for the `Send`/`Sync` auto-trait proofs of the backend types (`future_incompatible` lint on nightly).
#![recursion_limit = "256"]

use tllm_core::engine::{Backend, ForwardItem, StepLogits};
use tllm_wgpu::{TieredBudget, WgpuBackend};

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example tool
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let prompt = a.get(2).cloned().unwrap_or_else(|| "The capital of France is".into());
    let n: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);
    let budget = TieredBudget { vram_bytes: 22 << 30, ram_bytes: 64 << 30, allow_mmap_stream: true };
    let mut be = WgpuBackend::load(&path, budget, None)?;
    eprintln!("resident graph {}; gemma4 graph {}", be.resident_decode_active(), be.gemma4_decode_active());
    let tok = tllm_core::tokenizer::Tokenizer::from_gguf(&tllm_gguf::Gguf::open(&path)?)?;
    // BOS only when the GGUF asks for it (Qwen has none; forcing one derails greedy output vs llama.cpp).
    let ids = tok.encode_prompt(&prompt, true)?;
    println!("PROMPT {ids:?}");
    let item = |tokens: Vec<u32>, start_pos: usize| ForwardItem {
        seq: 1,
        tokens,
        start_pos,
        block_table: vec![],
        need_logits: true,
        embed_overrides: vec![],
    };
    let mut pos = ids.len();
    let pick = |l: StepLogits| -> anyhow::Result<u32> {
        match l {
            StepLogits::GreedyToken(t) => Ok(t),
            StepLogits::Full(row) => {
                Ok(row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0))
            }
        }
    };
    let mut next = pick(be.forward_step(&[item(ids, 0)], &[true])?.remove(0))?;
    let mut out = vec![next];
    while out.len() < n {
        let t = pick(be.forward_step(&[item(vec![next], pos)], &[true])?.remove(0))?;
        pos += 1;
        next = t;
        out.push(t);
    }
    println!("IDS {out:?}");
    println!("TEXT {:?}", tok.decode(&out, false));
    Ok(())
}
