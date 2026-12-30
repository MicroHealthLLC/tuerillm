//! Run Gemma 4 E2B prefill on a token-id sequence and print the last token's top logits.
//!
//!   gemma_run <model.gguf> < ids.json      # ids.json: [2, 1024, ...]
//! Prints the argmax token id and the top-k (id, logit) so it can be compared to a
//! llama.cpp greedy continuation / logit dump for the same ids.

use std::io::Read;

use anyhow::{Context, Result};
use tllm_cuda::gemma::{GemmaBackend, GemmaConfig};
use tllm_gguf::Gguf;

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).context("usage: gemma_run <model.gguf> < ids.json")?;
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);

    let g = Gguf::open(&path)?;
    let cfg = GemmaConfig::from_gguf(&g)?;
    eprintln!(
        "[gemma] layers {} hidden {} heads {}q/{}kv hd {}/{} ffn {} vocab {} own_kv {} softcap {}",
        cfg.n_layers,
        cfg.hidden,
        cfg.n_q_heads,
        cfg.n_kv_heads,
        cfg.head_dim_global,
        cfg.head_dim_swa,
        format!("{}..{}", cfg.intermediate.iter().min().unwrap(), cfg.intermediate.iter().max().unwrap()),
        cfg.vocab,
        cfg.own_kv_layers,
        cfg.final_softcap
    );
    let be = GemmaBackend::load(&path, ordinal, cfg)?;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let ids: Vec<u32> = serde_json::from_str(input.trim())?;
    eprintln!("[gemma] {} tokens", ids.len());

    let t0 = std::time::Instant::now();
    let logits = be.prefill_last_logits(&ids)?;
    eprintln!("[gemma] prefill {:?}", t0.elapsed());

    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let top: Vec<(usize, f32)> = idx.iter().take(10).map(|&i| (i, logits[i])).collect();
    println!("argmax={}", top[0].0);
    for (i, l) in &top {
        println!("  {i}\t{l:.4}");
    }
    Ok(())
}
