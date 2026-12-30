//! Validate TP Glimmer **continuous-batching** decode is bit-exact vs single-stream decode.
//!
//! Builds `B` sequences at staggered positions/content (seq `bi` = prompt with `bi` tokens
//! dropped from the end), decodes each ALONE (single-stream m=1) recording its logits, then
//! decodes all `B` TOGETHER (batched m=B via `forward_batched`) and checks every sequence's
//! per-step logits match its single-stream run bit-for-bit (maxdiff 0.0000, same argmax).
//!
//!   TP_GPUS=0,1,2,3 B=8 STEPS=8 glimmer_tp_batch_check <model.gguf> < ids.json

use std::io::Read;

use anyhow::{Context, Result};
use tllm_core::engine::{Backend, ForwardItem};
use tllm_cuda::glimmer::GlimmerConfig;
use tllm_cuda::glimmer_tp::MuseGlimmerTpBackend;
use tllm_gguf::Gguf;

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap()
}
fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).context("usage: glimmer_tp_batch_check <model.gguf> < ids.json")?;
    let gpus: Vec<usize> = std::env::var("TP_GPUS")
        .unwrap_or_else(|_| "0,1,2,3".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let b_n: usize = std::env::var("B").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let steps: usize = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);

    let g = Gguf::open(&path)?;
    let cfg = GlimmerConfig::from_gguf(&g)?;
    let mut be = MuseGlimmerTpBackend::load(&path, &gpus, cfg)?;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let ids: Vec<u32> = serde_json::from_str(input.trim())?;
    if ids.len() <= b_n {
        anyhow::bail!("prompt ({} tok) must be longer than B={b_n} for staggered sequences", ids.len());
    }
    eprintln!("[batch-check] GPUs {gpus:?}, prompt {} tok, B={b_n}, {steps} decode steps", ids.len());

    // Per-sequence prompts: seq bi drops bi tokens from the end (distinct positions + content).
    let prompts: Vec<Vec<u32>> = (0..b_n).map(|bi| ids[..ids.len() - bi].to_vec()).collect();

    // Full-prompt prefill argmax sanity (expect 13796 for the Muse-Glimmer validation prompt).
    let pf = be
        .forward(&[ForwardItem {
            seq: 999,
            tokens: ids.clone(),
            start_pos: 0,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        }])?
        .pop()
        .unwrap();
    be.release(999);
    println!("full-prompt prefill argmax = {}", argmax(&pf));

    // --- reference: decode each sequence ALONE (single-stream), record per-step logits + tokens ---
    let mut ref_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); b_n]; // [bi][step] -> logits_{step+1}
    let mut ref_tokens: Vec<Vec<u32>> = vec![Vec::new(); b_n]; // [bi][step] -> token fed at step
    for bi in 0..b_n {
        let seq = 100 + bi as u64;
        let p = &prompts[bi];
        let mut logits = be
            .forward(&[ForwardItem {
                seq,
                tokens: p.clone(),
                start_pos: 0,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])?
            .pop()
            .unwrap();
        let mut pos = p.len();
        for _ in 0..steps {
            let next = argmax(&logits) as u32;
            ref_tokens[bi].push(next);
            logits = be
                .forward(&[ForwardItem {
                    seq,
                    tokens: vec![next],
                    start_pos: pos,
                    block_table: vec![],
                    need_logits: true,
                    embed_overrides: vec![],
                }])?
                .pop()
                .unwrap();
            ref_logits[bi].push(logits.clone());
            pos += 1;
        }
        be.release(seq);
    }

    // --- batched: prefill each sequence, then decode all B TOGETHER, compare to reference ---
    let mut cur: Vec<Vec<f32>> = Vec::with_capacity(b_n);
    let mut pos: Vec<usize> = Vec::with_capacity(b_n);
    for bi in 0..b_n {
        let seq = 1 + bi as u64;
        let p = &prompts[bi];
        let logits = be
            .forward(&[ForwardItem {
                seq,
                tokens: p.clone(),
                start_pos: 0,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])?
            .pop()
            .unwrap();
        cur.push(logits);
        pos.push(p.len());
    }

    let mut ok = true;
    for step in 0..steps {
        // Build the batch: each seq decodes its own argmax token at its own position.
        let mut items = Vec::with_capacity(b_n);
        let mut fed = Vec::with_capacity(b_n);
        for bi in 0..b_n {
            let next = argmax(&cur[bi]) as u32;
            fed.push(next);
            items.push(ForwardItem {
                seq: 1 + bi as u64,
                tokens: vec![next],
                start_pos: pos[bi],
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            });
        }
        let outs = be.forward(&items)?; // len > 1 -> forward_batched (m=B)
        let mut worst = 0.0f32;
        let mut argmax_ok = true;
        for bi in 0..b_n {
            if fed[bi] != ref_tokens[bi][step] {
                eprintln!("  seq {bi} step {step}: fed token {} != ref {}", fed[bi], ref_tokens[bi][step]);
                argmax_ok = false;
            }
            let md = maxdiff(&outs[bi], &ref_logits[bi][step]);
            worst = worst.max(md);
            if argmax(&outs[bi]) != argmax(&ref_logits[bi][step]) {
                argmax_ok = false;
            }
            cur[bi] = outs[bi].clone();
            pos[bi] += 1;
        }
        println!(
            "step {step:2}: maxdiff={worst:.4} argmax {}  (B={b_n})",
            if argmax_ok { "MATCH" } else { "MISMATCH" }
        );
        ok &= argmax_ok && worst == 0.0;
    }

    println!(
        "{}",
        if ok {
            "BATCHED == SINGLE-STREAM, bit-exact (maxdiff 0.0000) \u{2713}"
        } else {
            "BATCHED DIVERGES FROM SINGLE-STREAM \u{2717}"
        }
    );
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
