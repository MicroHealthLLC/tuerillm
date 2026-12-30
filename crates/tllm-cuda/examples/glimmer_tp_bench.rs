//! TueriLLM Glimmer tensor-parallel decode throughput on the origin cards.
//!
//!   TP_GPUS=0,1 glimmer_tp_bench <model.gguf> < ids.json   (env N=decode steps, default 64)

use std::io::Read;
use std::time::Instant;

use anyhow::{Context, Result};
use tllm_core::engine::{Backend, ForwardItem};
use tllm_cuda::glimmer::GlimmerConfig;
use tllm_cuda::glimmer_tp::MuseGlimmerTpBackend;
use tllm_gguf::Gguf;

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as u32).unwrap()
}

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).context("usage: glimmer_tp_bench <model.gguf> < ids.json")?;
    let gpus: Vec<usize> = std::env::var("TP_GPUS")
        .unwrap_or_else(|_| "0,1".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(64);

    let g = Gguf::open(&path)?;
    let cfg = GlimmerConfig::from_gguf(&g)?;
    let mut be = MuseGlimmerTpBackend::load(&path, &gpus, cfg)?;
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let ids: Vec<u32> = serde_json::from_str(input.trim())?;
    eprintln!("[tp-bench] GPUs {gpus:?}, prompt {} tokens, {n} decode steps", ids.len());

    // prefill
    let t_pf = Instant::now();
    let item = ForwardItem {
        seq: 1,
        tokens: ids.clone(),
        start_pos: 0,
        block_table: vec![],
        need_logits: true,
        embed_overrides: vec![],
    };
    let mut cur = be.forward(&[item])?.pop().unwrap();
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;

    // decode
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
    let dec = t0.elapsed().as_secs_f64();
    println!("prefill({} tok): {:.1} ms", ids.len(), prefill_ms);
    println!("decode: {:.1} ms = {:.1} tok/s", dec * 1e3, n as f64 / dec);
    Ok(())
}
