//! Run the Mistral Embed text tower on raw token-id sequences and print the resulting
//! L2-normalized embeddings as JSON. Token ids are read (not produced by a tokenizer) so
//! the forward pass can be validated against the reference HF model on identical input,
//! independent of tokenizer plumbing.
//!
//! Usage:
//!   embed_run <model.safetensors> [gpu_ordinal] < ids.json
//! where ids.json is `[[int,...], ...]` (each sequence should end with eos id 2).
//! Output: `[[float,...], ...]` to stdout; diagnostics to stderr.

use std::io::Read;

use anyhow::{Context, Result};
use tllm_cuda::embed::{EmbedBackend, EmbedConfig};

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let mut args = std::env::args().skip(1);
    let path = args.next().context("usage: embed_run <model.safetensors> [ordinal] < ids.json")?;
    let ordinal: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(0);

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let seqs: Vec<Vec<u32>> = serde_json::from_str(input.trim()).context("parse token-id JSON")?;
    eprintln!("[embed_run] {} sequences, loading {path} on GPU {ordinal}...", seqs.len());

    let t0 = std::time::Instant::now();
    let be = EmbedBackend::load(&path, ordinal, EmbedConfig::default())?;
    eprintln!("[embed_run] loaded in {:.2}s", t0.elapsed().as_secs_f32());

    let t1 = std::time::Instant::now();
    let embs = be.embed_token_ids(&seqs)?;
    eprintln!(
        "[embed_run] embedded {} seqs in {:.1}ms ({} dims each)",
        seqs.len(),
        t1.elapsed().as_secs_f32() * 1000.0,
        embs.first().map_or(0, |e| e.len())
    );

    // Pairwise cosine similarity, as a quick sanity signal (embeddings are unit-norm).
    for i in 0..embs.len() {
        for j in i + 1..embs.len() {
            let cos: f32 = embs[i].iter().zip(&embs[j]).map(|(a, b)| a * b).sum();
            eprintln!("[embed_run] cos(seq{i}, seq{j}) = {cos:.4}");
        }
    }

    println!("{}", serde_json::to_string(&embs)?);
    Ok(())
}
