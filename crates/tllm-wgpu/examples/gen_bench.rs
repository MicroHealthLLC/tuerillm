//! `llama-bench`-style numbers for the Desktop Mode GPU graph: prompt processing (pp) and greedy token
//! generation (tg) through `Backend::forward_step` (the path `desktop serve` uses, GPU argmax, no logits readback).
//!
//! `cargo run --release -p tllm-wgpu --example gen_bench -- model.gguf [pp=512] [tg=128] [reps=3] [depth=0]`
//! `depth` tokens of context are prefilled before the tg run (decode at depth).
// wgpu 29's `Buffer -> Dispatch -> CoreBuffer -> ContextWgpuCore -> Global -> hub` chain is deeper than the default
// 128 for the `Send`/`Sync` auto-trait proofs of the backend types (`future_incompatible` lint on nightly).
#![recursion_limit = "256"]

use std::time::Instant;

use tllm_core::engine::{Backend, ForwardItem, StepLogits};
use tllm_wgpu::{TieredBudget, WgpuBackend};

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone benchmark tool
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let num = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (pp, tg, reps, depth) = (num(2, 512), num(3, 128), num(4, 3), num(5, 0));
    let gib = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(d) << 30;
    // `TLLM_BENCH_VRAM_GIB` / `TLLM_BENCH_RAM_GIB` shrink the tiers to exercise expert streaming on a smaller model.
    let budget = TieredBudget {
        vram_bytes: gib("TLLM_BENCH_VRAM_GIB", 22),
        ram_bytes: gib("TLLM_BENCH_RAM_GIB", 64),
        allow_mmap_stream: true,
    };
    let t0 = Instant::now();
    let mut be = WgpuBackend::load(&path, budget, None)?;
    eprintln!(
        "adapter {:?}; resident graph {}; vram {} MiB; load {:.1}s",
        be.adapter_info().name,
        be.resident_decode_active(),
        be.placement().vram_used >> 20,
        t0.elapsed().as_secs_f32()
    );
    if !be.gpu_note().is_empty() {
        eprintln!("gpu note: {}", be.gpu_note());
    }
    // `TLLM_BENCH_TEXT=<file>[,<file>..]`: prefill real text (routing statistics of synthetic ids are not
    // representative). With several files, rep `r` (the warm-up is rep 0) uses file `r % n`.
    let tok = std::env::var("TLLM_BENCH_TEXT")
        .ok()
        .and_then(|_| tllm_core::tokenizer::Tokenizer::from_gguf(&tllm_gguf::Gguf::open(&path).ok()?).ok());
    let texts: Vec<(String, Vec<u32>)> = std::env::var("TLLM_BENCH_TEXT")
        .ok()
        .map(|list| {
            list.split(',')
                .filter_map(|p| {
                    let text = std::fs::read_to_string(p).ok()?;
                    let ids = tok.as_ref()?.encode_prompt(&text, true).ok().filter(|v| v.len() > 16)?;
                    Some((p.rsplit('/').next().unwrap_or(p).to_owned(), ids))
                })
                .collect()
        })
        .unwrap_or_default();
    let mut cur_text = 0usize;
    let toks = |n: usize, off: usize, cur: usize| -> Vec<u32> {
        match texts.get(cur) {
            Some((_, ids)) => (0..n).map(|i| ids[(i + off * 257) % ids.len()]).collect(),
            None => (0..n).map(|i| 1000 + ((i + off) * 7919 % 20000) as u32).collect(),
        }
    };
    let item = |seq: u64, tokens: Vec<u32>, start_pos: usize| ForwardItem {
        seq,
        tokens,
        start_pos,
        block_table: vec![],
        need_logits: true,
        embed_overrides: vec![],
    };
    let pchunk: usize = std::env::var("TLLM_BENCH_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
    let mut pp_rates = vec![];
    let mut tg_rates = vec![];
    for rep in 0..=reps {
        let seq = 10 + rep as u64;
        if !texts.is_empty() {
            cur_text = rep % texts.len();
        }
        let mut pos = 0usize;
        if depth > 0 {
            for (ci, chunk) in toks(depth, rep, cur_text).chunks(512).enumerate() {
                be.forward_step(&[item(seq, chunk.to_vec(), ci * 512)], &[true])?;
                pos += chunk.len();
            }
        }
        let t = Instant::now();
        let mut last = 0u32;
        let prompt = toks(pp, 3 + rep, cur_text);
        let mut first_chunk = 0.0f64;
        for (ci, chunk) in prompt.chunks(pchunk).enumerate() {
            let tc = Instant::now();
            match &be.forward_step(&[item(seq, chunk.to_vec(), pos)], &[true])?[0] {
                StepLogits::GreedyToken(tk) => last = *tk,
                StepLogits::Full(v) => last = argmax(v),
            }
            if ci == 0 {
                first_chunk = chunk.len() as f64 / tc.elapsed().as_secs_f64();
            }
            pos += chunk.len();
        }
        let pp_rate = pp as f64 / t.elapsed().as_secs_f64();
        let pre = be.residency_snapshot();
        eprintln!("residency_pre: {pre}");
        let t = Instant::now();
        let mut generated = vec![last];
        // `TLLM_BENCH_FORCE=1` (with `TLLM_BENCH_TEXT`): teacher-force real text during tg so greedy repetition loops
        // do not inflate the expert-cache hit rate.
        let forced = std::env::var_os("TLLM_BENCH_FORCE").is_some().then(|| toks(tg + 1, 40 + rep, cur_text));
        for i in 0..tg {
            if let Some(f) = &forced {
                last = f[i];
            }
            match &be.forward_step(&[item(seq, vec![last], pos)], &[true])?[0] {
                StepLogits::GreedyToken(tk) => last = *tk,
                StepLogits::Full(v) => last = argmax(v),
            }
            generated.push(last);
            pos += 1;
        }
        let tg_rate = tg as f64 / t.elapsed().as_secs_f64();
        eprintln!("generated ids: {generated:?}");
        be.free_seq(seq);
        if rep > 0 {
            // rep 0 is a warm-up (pipeline / expert-cache warm).
            pp_rates.push(pp_rate);
            tg_rates.push(tg_rate);
        }
        eprintln!("rep {rep}: pp{pp} {pp_rate:.1} t/s (first 512-chunk {first_chunk:.1} t/s)  tg{tg} {tg_rate:.2} t/s (depth {depth})");
        let post = be.residency_snapshot();
        eprintln!("residency: {post}");
        // Host-tier hit rate of the tg window alone (cumulative counters differenced).
        let get = |v: &serde_json::Value, k: &str| v[k].as_f64();
        if let (Some(h0), Some(m0), Some(h1), Some(m1)) =
            (get(&pre, "tier_hits"), get(&pre, "tier_misses"), get(&post, "tier_hits"), get(&post, "tier_misses"))
        {
            let (h, m) = (h1 - h0, m1 - m0);
            let name = texts.get(cur_text).map_or("synthetic", |t| t.0.as_str());
            eprintln!(
                "TGHIT rep {rep} text {name}: tg {tg_rate:.2} t/s, tier hit rate {:.4} ({h} hits, {m} misses)",
                h / (h + m).max(1.0)
            );
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    println!(
        "RESULT {} pp{pp} {:.1} tg{tg} {:.2} depth {depth}",
        path.file_name().unwrap().to_string_lossy(),
        mean(&pp_rates),
        mean(&tg_rates)
    );
    Ok(())
}
