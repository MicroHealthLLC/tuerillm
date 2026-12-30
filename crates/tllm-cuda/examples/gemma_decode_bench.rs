//! Decode-throughput benchmark: cached KV path vs full recompute.
//!
//!   gemma_decode_bench <model.gguf> < ids.json    (env N=decode steps, default 128)

use std::io::Read;
use std::time::Instant;

use anyhow::{Context, Result};
use tllm_core::engine::{Backend, ForwardItem};
use tllm_cuda::gemma::{GemmaBackend, GemmaConfig};
use tllm_gguf::Gguf;

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as u32).unwrap()
}

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).context("usage: gemma_decode_bench <model.gguf> < ids.json")?;
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(128);

    let g = Gguf::open(&path)?;
    let cfg = GemmaConfig::from_gguf(&g)?;
    let mut be = GemmaBackend::load(&path, ordinal, cfg)?;
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let ids: Vec<u32> = serde_json::from_str(input.trim())?;
    eprintln!("[bench] prompt {} tokens, {n} decode steps", ids.len());

    // --- cached path (through the Backend/KV-cache) ---
    let item = ForwardItem {
        seq: 1,
        tokens: ids.clone(),
        start_pos: 0,
        block_table: vec![],
        need_logits: true,
        embed_overrides: vec![],
    };
    let mut cur = be.forward(&[item])?.pop().unwrap();
    let mut toks = ids.clone();
    let t0 = Instant::now();
    for _ in 0..n {
        let next = argmax(&cur);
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
    }
    let cached = t0.elapsed();
    be.release(1);

    // --- recompute path (full prefix each step) ---
    let mut toks2 = ids.clone();
    let mut cur2 = be.prefill_last_logits(&ids)?;
    let t1 = Instant::now();
    for _ in 0..n {
        let next = argmax(&cur2);
        toks2.push(next);
        cur2 = be.prefill_last_logits(&toks2)?;
    }
    let recompute = t1.elapsed();

    let ctps = n as f64 / cached.as_secs_f64();
    let rtps = n as f64 / recompute.as_secs_f64();
    println!("cached:    {:>7.1} ms  = {:>6.1} tok/s", cached.as_secs_f64() * 1e3, ctps);
    println!("recompute: {:>7.1} ms  = {:>6.1} tok/s", recompute.as_secs_f64() * 1e3, rtps);
    println!("speedup:   {:.1}x  (final seq len {})", ctps / rtps, toks.len());
    Ok(())
}
