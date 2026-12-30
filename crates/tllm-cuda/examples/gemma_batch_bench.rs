//! Continuous-batching decode benchmark + correctness check.
//!   gemma_batch_bench <model.gguf> < ids.json   (env B=batch size default 8, N=steps default 64)
//! Runs B sequences (same prompt) through batched decode and checks every sequence produces the
//! SAME greedy tokens as a B=1 single-stream run — then reports single-stream vs aggregate tok/s.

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
    let path = std::env::args().nth(1).context("usage: gemma_batch_bench <model.gguf> < ids.json")?;
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let bsz: usize = std::env::var("B").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(64);

    let g = Gguf::open(&path)?;
    let cfg = GemmaConfig::from_gguf(&g)?;
    let mut be = GemmaBackend::load(&path, ordinal, cfg)?;
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let ids: Vec<u32> = serde_json::from_str(input.trim())?;
    eprintln!("[batch] prompt {} tokens, B={bsz}, {n} decode steps", ids.len());

    // --- reference: single-stream (seq 0), N greedy tokens ---
    let it = ForwardItem {
        seq: 0,
        tokens: ids.clone(),
        start_pos: 0,
        block_table: vec![],
        need_logits: true,
        embed_overrides: vec![],
    };
    let mut cur = be.forward(&[it])?.pop().unwrap();
    let mut ref_toks = Vec::new();
    let mut len = ids.len();
    let t_ss = Instant::now();
    for _ in 0..n {
        let nx = argmax(&cur);
        ref_toks.push(nx);
        let it = ForwardItem {
            seq: 0,
            tokens: vec![nx],
            start_pos: len,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        cur = be.forward(&[it])?.pop().unwrap();
        len += 1;
    }
    let ss_tps = n as f64 / t_ss.elapsed().as_secs_f64();
    be.release(0);

    // --- batched: B sequences (seq 1..=B), same prompt, N greedy steps together ---
    let mut cur_b: Vec<Vec<f32>> = Vec::new();
    let mut lens = vec![ids.len(); bsz];
    for sidx in 0..bsz {
        let it = ForwardItem {
            seq: (sidx + 1) as u64,
            tokens: ids.clone(),
            start_pos: 0,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        cur_b.push(be.forward(&[it])?.pop().unwrap());
    }
    let mut gen: Vec<Vec<u32>> = vec![Vec::new(); bsz];
    let t_b = Instant::now();
    for _ in 0..n {
        let items: Vec<ForwardItem> = (0..bsz)
            .map(|sidx| {
                let nx = argmax(&cur_b[sidx]);
                gen[sidx].push(nx);
                ForwardItem {
                    seq: (sidx + 1) as u64,
                    tokens: vec![nx],
                    start_pos: lens[sidx],
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }
            })
            .collect();
        for l in lens.iter_mut() {
            *l += 1;
        }
        cur_b = be.forward(&items)?;
    }
    let elapsed = t_b.elapsed().as_secs_f64();
    let agg_tps = (bsz * n) as f64 / elapsed;

    // --- correctness: every batched sequence must equal the single-stream reference ---
    let mut ok = true;
    for sidx in 0..bsz {
        if gen[sidx] != ref_toks {
            ok = false;
            let first = (0..n).find(|&i| gen[sidx][i] != ref_toks[i]).unwrap();
            eprintln!("  seq {sidx}: MISMATCH at step {first}: {} != {}", gen[sidx][first], ref_toks[first]);
        }
    }
    println!("correctness: {}", if ok { "ALL BATCHED SEQS == SINGLE-STREAM ✓" } else { "MISMATCH ✗" });
    println!("single-stream (B=1): {ss_tps:.1} tok/s");
    println!(
        "batched    (B={bsz}): {agg_tps:.1} tok/s aggregate  ({:.1}x, {:.1} tok/s/user)",
        agg_tps / ss_tps,
        agg_tps / bsz as f64
    );
    Ok(())
}
