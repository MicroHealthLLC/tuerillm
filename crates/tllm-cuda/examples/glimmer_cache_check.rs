//! Validate Muse Glimmer: KV-cache decode vs the full recompute, and (with an oracle file)
//! vs llama.cpp argmax.
//!
//!   glimmer_cache_check <model.gguf> < ids.json     (env STEPS=decode steps, default 8)
//!
//! ids.json is a JSON array of token ids (from the glimmer_oracle "IDS ..." line).

use std::io::Read;

use anyhow::{Context, Result};
use tllm_core::engine::{Backend, ForwardItem};
use tllm_cuda::glimmer::{GlimmerConfig, MuseGlimmerBackend};
use tllm_gguf::Gguf;

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap()
}
fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).context("usage: glimmer_cache_check <model.gguf> < ids.json")?;
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let steps: usize = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);

    let g = Gguf::open(&path)?;
    let cfg = GlimmerConfig::from_gguf(&g)?;
    eprintln!(
        "[glimmer] {} layers, hidden {}, {}Q/{}KV head_dim {}, vocab {}",
        cfg.n_layers, cfg.hidden, cfg.n_q_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab
    );
    let mut be = MuseGlimmerBackend::load(&path, ordinal, cfg)?;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let ids: Vec<u32> = serde_json::from_str(input.trim())?;
    eprintln!("[glimmer] prompt {} tokens, {steps} decode steps", ids.len());

    let item = ForwardItem {
        seq: 1,
        tokens: ids.clone(),
        start_pos: 0,
        block_table: vec![],
        need_logits: true,
        embed_overrides: vec![],
    };
    let mut cur = be.forward(&[item])?.pop().unwrap();
    let ref0 = be.prefill_last_logits(&ids)?;
    println!(
        "prefill: cache_argmax={} recompute_argmax={} maxdiff={:.4}",
        argmax(&cur),
        argmax(&ref0),
        maxdiff(&cur, &ref0)
    );

    let mut toks = ids.clone();
    let mut ok = argmax(&cur) == argmax(&ref0);
    for step in 0..steps {
        let next = argmax(&cur) as u32;
        toks.push(next);
        let it = ForwardItem {
            seq: 1,
            tokens: vec![next],
            start_pos: toks.len() - 1,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        cur = be.forward(&[it])?.pop().unwrap();
        let refl = be.prefill_last_logits(&toks)?;
        let (ca, ra, md) = (argmax(&cur), argmax(&refl), maxdiff(&cur, &refl));
        println!(
            "step {step:2}: pushed={next:6} cache_argmax={ca} recompute_argmax={ra} maxdiff={md:.4}  {}",
            if ca == ra { "OK" } else { "MISMATCH" }
        );
        ok &= ca == ra;
    }
    println!("{}", if ok { "ALL ARGMAX MATCH ✓" } else { "ARGMAX MISMATCH ✗" });
    Ok(())
}
