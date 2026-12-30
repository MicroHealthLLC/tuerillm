//! Aggregate continuous-batching decode throughput for TP Glimmer: `B` sequences decode
//! concurrently at m=B so each weight read and each cross-GPU all-reduce is amortized across B
//! tokens. Reports aggregate tok/s (all B sequences) and per-GPU resident memory.
//!
//!   TP_GPUS=0,1,2,3 B=8 N=64 glimmer_tp_batch_bench <model.gguf> < ids.json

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
    let path = std::env::args().nth(1).context("usage: glimmer_tp_batch_bench <model.gguf> < ids.json")?;
    let gpus: Vec<usize> = std::env::var("TP_GPUS")
        .unwrap_or_else(|_| "0,1,2,3".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let b_n: usize = std::env::var("B").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(64);

    let g = Gguf::open(&path)?;
    let cfg = GlimmerConfig::from_gguf(&g)?;
    let mut be = MuseGlimmerTpBackend::load(&path, &gpus, cfg)?;
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let ids: Vec<u32> = serde_json::from_str(input.trim())?;
    eprintln!("[batch-bench] GPUs {gpus:?}, prompt {} tok, B={b_n}, {n} decode steps", ids.len());

    // Prefill B sequences (distinct seq ids, same prompt) on the single-stream path.
    let t_pf = Instant::now();
    let mut cur: Vec<u32> = Vec::with_capacity(b_n);
    let mut pos: Vec<usize> = Vec::with_capacity(b_n);
    for bi in 0..b_n {
        let logits = be
            .forward(&[ForwardItem {
                seq: 1 + bi as u64,
                tokens: ids.clone(),
                start_pos: 0,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])?
            .pop()
            .unwrap();
        cur.push(argmax(&logits));
        pos.push(ids.len());
    }
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;

    // Decode N steps. When b_n > 1 this dispatches to forward_batched (m=B); b_n == 1 is the
    // single-stream reference.
    let t0 = Instant::now();
    for _ in 0..n {
        let items: Vec<ForwardItem> = (0..b_n)
            .map(|bi| ForwardItem {
                seq: 1 + bi as u64,
                tokens: vec![cur[bi]],
                start_pos: pos[bi],
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            })
            .collect();
        let outs = be.forward(&items)?;
        for bi in 0..b_n {
            cur[bi] = argmax(&outs[bi]);
            pos[bi] += 1;
        }
    }
    let dec = t0.elapsed().as_secs_f64();
    let agg = (b_n * n) as f64 / dec;
    println!("prefill(B={b_n} x {} tok): {:.1} ms", ids.len(), prefill_ms);
    println!(
        "decode: {:.1} ms = {:.1} ms/step | aggregate {:.1} tok/s | {:.1} tok/s/seq",
        dec * 1e3,
        dec * 1e3 / n as f64,
        agg,
        n as f64 / dec
    );

    // Per-GPU resident memory (weights + KV + any live scratch at this instant).
    for &ord in &gpus {
        if let Ok(ctx) = cudarc::driver::CudaContext::new(ord) {
            if let Ok((free, total)) = ctx.mem_get_info() {
                println!("GPU{ord}: used {:.2} GB / {:.2} GB", (total - free) as f64 / 1e9, total as f64 / 1e9);
            }
        }
    }
    Ok(())
}
