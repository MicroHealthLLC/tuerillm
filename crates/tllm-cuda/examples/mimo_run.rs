//! MiMo-V2 (`mimo2`) bring-up / bench driver: prefill a prompt, print the top logits of the last position, then greedy
//! decode.
//!
//!   mimo_run <model.gguf> [--prompt TEXT] [--tokens a,b,c] [--gen N] [--rows N] [--bench-prompt N] [--topk K]
//!
//! Always run under the lock wrapper (`~/vk-a5000.sh <gpu> ...`) on llmnode3.

use std::time::Instant;

use anyhow::{Context, Result};
use tllm_core::engine::{Backend, ForwardItem};
use tllm_core::mimo2::Mimo2Config;
use tllm_core::tokenizer::Tokenizer;
use tllm_cuda::mimo::{MimoBackend, MimoLoadOpts};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect(); // noopengrep: CLI parsing in a bench tool
    let path = args.get(1).context("usage: mimo_run <model.gguf> [...]")?.clone();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let gen: usize = flag("--gen").and_then(|v| v.parse().ok()).unwrap_or(16);
    let rows: usize = flag("--rows").and_then(|v| v.parse().ok()).unwrap_or(2048);
    let topk: usize = flag("--topk").and_then(|v| v.parse().ok()).unwrap_or(10);
    let g = tllm_gguf::Gguf::open(&path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let cfg = Mimo2Config::from_gguf(&g)?;
    drop(g);
    let mut prompt: Vec<u32> = if let Some(t) = flag("--tokens") {
        t.split(',').map(|x| x.trim().parse().unwrap()).collect()
    } else {
        let text = flag("--prompt").unwrap_or_else(|| "The capital of France is".to_string());
        tok.encode(&text, false, false)?
    };
    if let Some(n) = flag("--bench-prompt").and_then(|v| v.parse::<usize>().ok()) {
        let base = prompt.clone();
        while prompt.len() < n {
            prompt.extend_from_slice(&base);
        }
        prompt.truncate(n);
    }
    eprintln!("[mimo_run] prompt tokens ({}): {:?}", prompt.len(), &prompt[..prompt.len().min(32)]);
    let cc = tllm_core::gpu::ComputeCap::new(8, 6);
    let max_ctx = prompt.len() + gen + 64;
    let t0 = Instant::now();
    let mut be = MimoBackend::load(
        &path,
        cfg,
        MimoLoadOpts {
            ordinal: 0,
            cc,
            kv_bytes_budget: flag("--kv-mb").and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) << 20,
            kv_cache_dtype: flag("--kv-dtype").unwrap_or_else(|| "f16".into()),
            kv_block_size: 16,
            max_context: max_ctx,
            max_rows: rows,
        },
    )?;
    eprintln!("[mimo_run] loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let info = be.info();
    let n_blocks = (max_ctx / info.block_size + 2).min(info.num_kv_blocks);
    let table: Vec<u32> = (0..n_blocks as u32).collect();
    let item = |toks: Vec<u32>, start: usize| ForwardItem {
        seq: 1,
        tokens: toks,
        start_pos: start,
        block_table: table.clone(),
        need_logits: true,
        embed_overrides: vec![],
    };
    let t1 = Instant::now();
    let logits = be.forward(&[item(prompt.clone(), 0)])?.remove(0);
    let pf = t1.elapsed().as_secs_f64();
    eprintln!("[mimo_run] prefill {} tokens in {:.2}s ({:.1} tok/s)", prompt.len(), pf, prompt.len() as f64 / pf);
    // top-k of the last position (logit, softmax prob)
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = logits.iter().map(|&l| ((l - mx) as f64).exp()).sum();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    println!("top-{topk} logits at last prompt position:");
    for &i in idx.iter().take(topk) {
        println!(
            "  id {:>7}  logit {:>9.4}  p {:.5}  {:?}",
            i,
            logits[i],
            ((logits[i] - mx) as f64).exp() / z,
            tok.decode(&[i as u32], false)
        );
    }
    let mut out = vec![idx[0] as u32];
    let mut pos = prompt.len();
    let t2 = Instant::now();
    for _ in 1..gen {
        let l = be.forward(&[item(vec![*out.last().unwrap()], pos)])?.remove(0);
        pos += 1;
        let best = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0).unwrap();
        out.push(best as u32);
    }
    let dt = t2.elapsed().as_secs_f64();
    if gen > 1 {
        eprintln!("[mimo_run] decode {} tokens in {:.2}s ({:.2} tok/s)", gen - 1, dt, (gen - 1) as f64 / dt);
    }
    println!("generated ids: {out:?}");
    println!("generated text: {:?}", tok.decode(&out, false));
    Ok(())
}
