//! Validate + benchmark the CUDA-graph Gemma decode against the regular (per-launch) path.
//!
//!   TLLM_GPU=5 gemma_graph_bench <model.gguf> < ids.json   (env N = decode steps, default 64)

use std::io::Read;

use anyhow::{Context, Result};
use tllm_core::engine::{Backend, ForwardItem};
use tllm_cuda::gemma::{GemmaBackend, GemmaConfig};
use tllm_gguf::Gguf;

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as u32).unwrap()
}

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).context("usage: gemma_graph_bench <model.gguf> < ids.json")?;
    let gpu: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let g = Gguf::open(&path)?;
    let cfg = GemmaConfig::from_gguf(&g)?;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let ids: Vec<u32> = serde_json::from_str(input.trim())?;
    eprintln!("[graph-bench] prompt {} tokens, {n} decode steps", ids.len());

    // Reference: regular per-launch greedy decode.
    let mut be_ref = GemmaBackend::load(&path, gpu, cfg.clone())?;
    let mut cur = be_ref
        .forward(&[ForwardItem {
            seq: 1,
            tokens: ids.clone(),
            start_pos: 0,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        }])?
        .pop()
        .unwrap();
    let mut ref_toks = Vec::with_capacity(n);
    let mut toks = ids.clone();
    for _ in 0..n {
        let nx = argmax(&cur);
        ref_toks.push(nx);
        toks.push(nx);
        cur = be_ref
            .forward(&[ForwardItem {
                seq: 1,
                tokens: vec![nx],
                start_pos: toks.len() - 1,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])?
            .pop()
            .unwrap();
    }
    drop(be_ref);

    // Graph decode.
    let mut be = GemmaBackend::load(&path, gpu, cfg)?;
    let (graph_toks, tps) = be.graph_decode_bench(&ids, n)?;

    let matches = graph_toks == ref_toks;
    println!("graph tokens : {:?}", &graph_toks[..graph_toks.len().min(12)]);
    println!("ref   tokens : {:?}", &ref_toks[..ref_toks.len().min(12)]);
    println!(
        "match: {}  ({}/{} identical)",
        matches,
        graph_toks.iter().zip(&ref_toks).filter(|(a, b)| a == b).count(),
        n
    );
    println!("graph decode: {:.1} tok/s", tps);
    if !matches {
        anyhow::bail!("graph decode diverged from reference");
    }
    println!("GRAPH DECODE VALIDATED ✓");
    Ok(())
}
