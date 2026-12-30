//! Throughput benchmark for the embed forward pass (prefill).
//!   embed_bench <model.safetensors> [seq_len] [batch] [iters]
//! Reports ms/call, tokens/s and sequences/s after a warmup.

use std::time::Instant;

use anyhow::{Context, Result};
use tllm_cuda::embed::{EmbedBackend, EmbedConfig};

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let mut args = std::env::args().skip(1);
    let path = args.next().context("usage: embed_bench <model.safetensors> [seq_len] [batch] [iters]")?;
    let seq_len: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(128);
    let batch: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(1);
    let iters: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(50);

    let t0 = Instant::now();
    let be = EmbedBackend::load(&path, 0, EmbedConfig::default())?;
    eprintln!("load: {:.2}s", t0.elapsed().as_secs_f64());

    // Synthetic sequences: bos=1, pseudo-random content in [3, 30003), eos=2.
    let mk = |seed: u32| -> Vec<u32> {
        let mut v = Vec::with_capacity(seq_len + 2);
        v.push(1u32);
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        for _ in 0..seq_len {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            v.push(3 + (s % 30000));
        }
        v.push(2);
        v
    };
    let seqs: Vec<Vec<u32>> = (0..batch as u32).map(mk).collect();
    let tok_per_call = batch * (seq_len + 2);

    for _ in 0..3 {
        be.embed_token_ids(&seqs)?;
    }
    let t = Instant::now();
    for _ in 0..iters {
        be.embed_token_ids(&seqs)?;
    }
    let dt = t.elapsed().as_secs_f64();
    let per_call = dt / iters as f64;
    eprintln!("seq_len={seq_len} batch={batch} iters={iters}");
    eprintln!(
        "  {:.3} ms/call   {:.0} tok/s   {:.1} seq/s",
        per_call * 1e3,
        tok_per_call as f64 / per_call,
        batch as f64 / per_call,
    );
    Ok(())
}
