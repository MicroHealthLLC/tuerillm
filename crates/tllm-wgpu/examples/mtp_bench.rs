//! Greedy generation tok/s with and without the Qwen4 in-file MTP (NextN) head, on the engine's speculative loop
//! (`propose_draft` -> `verify_draft_greedy` -> `truncate_seq`; plain steps through `forward_step`, GPU argmax).
//!
//! `cargo run --release -p tllm-wgpu --example mtp_bench -- model.gguf [n_tokens=256] [mtp=0|1] [k=3] [reps=2]`
//! Prompt: `TLLM_BENCH_PROMPT` (default: a creative-writing prompt, like the llama.cpp reference runs).
// wgpu 29's `Buffer -> Dispatch -> CoreBuffer -> ContextWgpuCore -> Global -> hub` chain is deeper than the default
// 128 for the `Send`/`Sync` auto-trait proofs of the backend types (`future_incompatible` lint on nightly).
#![recursion_limit = "256"]

use std::time::Instant;

use tllm_core::engine::{Backend, ForwardItem, StepLogits};
use tllm_core::spec::greedy_verify;
use tllm_wgpu::{TieredBudget, WgpuBackend};

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone benchmark tool
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let num = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (n_gen, mtp, k, reps) = (num(2, 256), num(3, 0) != 0, num(4, 3), num(5, 2));
    let gib = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(d) << 30;
    let budget = TieredBudget {
        vram_bytes: gib("TLLM_BENCH_VRAM_GIB", 22),
        ram_bytes: gib("TLLM_BENCH_RAM_GIB", 64),
        allow_mmap_stream: true,
    };
    let mut be = WgpuBackend::load(&path, budget, None)?;
    eprintln!(
        "adapter {:?}; resident graph {}; mtp available {}",
        be.adapter_info().name,
        be.resident_decode_active(),
        be.qwen4_mtp_available()
    );
    let armed = mtp && be.set_qwen4_mtp(true);
    if mtp && !armed {
        anyhow::bail!("this model has no usable MTP head");
    }
    be.set_qwen4_mtp_draft_tokens(k);
    let prompt_text = std::env::var("TLLM_BENCH_PROMPT").unwrap_or_else(|_| {
        "Write a detailed story about a lighthouse keeper who discovers a mysterious message in a bottle. Describe \
         the setting, the keeper, and what happens next in vivid detail."
            .into()
    });
    let tok = tllm_core::tokenizer::Tokenizer::from_gguf(&tllm_gguf::Gguf::open(&path)?)?;
    let prompt = tok.encode_prompt(&prompt_text, true)?;
    let item = |seq: u64, tokens: Vec<u32>, start_pos: usize| ForwardItem {
        seq,
        tokens,
        start_pos,
        block_table: vec![],
        need_logits: true,
        embed_overrides: vec![],
    };
    let mut rates = vec![];
    for rep in 0..=reps {
        let seq = 100 + rep as u64;
        let mut ids = prompt.clone();
        let t_pp = Instant::now();
        let first = match &be.forward_step(&[item(seq, ids.clone(), 0)], &[true])?[0] {
            StepLogits::GreedyToken(t) => *t,
            StepLogits::Full(r) => {
                r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0)
            }
        };
        let pp = t_pp.elapsed().as_secs_f64();
        ids.push(first);
        let t0 = Instant::now();
        let (mut drafted, mut accepted, mut rounds, mut plain) = (0usize, 0usize, 0usize, 0usize);
        let (mut t_prop, mut t_ver) = (0.0f64, 0.0f64);
        let mut generated = 1usize;
        while generated < n_gen {
            let rem = n_gen - generated;
            let mut draft = Vec::new();
            if armed {
                let t = Instant::now();
                draft = be.propose_draft(seq, &ids, k.min(rem))?;
                t_prop += t.elapsed().as_secs_f64();
            }
            if draft.is_empty() {
                let pos = ids.len() - 1;
                let StepLogits::GreedyToken(t) =
                    be.forward_step(&[item(seq, vec![*ids.last().unwrap()], pos)], &[true])?[0]
                else {
                    anyhow::bail!("expected a greedy token")
                };
                ids.push(t);
                generated += 1;
                plain += 1;
                continue;
            }
            let base = ids.len() - 1;
            let mut vin = vec![*ids.last().unwrap()];
            vin.extend_from_slice(&draft);
            let t = Instant::now();
            let tgt = be.verify_draft_greedy(seq, base, &vin, &[])?;
            t_ver += t.elapsed().as_secs_f64();
            let (acc, emitted) = greedy_verify(&draft, &tgt);
            drafted += draft.len();
            accepted += acc;
            rounds += 1;
            let take = emitted.len().min(n_gen - generated);
            ids.extend_from_slice(&emitted[..take]);
            generated += take;
            be.truncate_seq(seq, ids.len() - 1);
        }
        let dt = t0.elapsed().as_secs_f64();
        let rate = (generated - 1) as f64 / dt;
        eprintln!(
            "rep {rep}{}: pp {} tok {:.0} tok/s, tg {} tok in {:.2}s = {:.2} tok/s; rounds {rounds} drafted {drafted} \
             accepted {accepted} ({:.1}%), plain steps {plain}; propose {:.0} ms, verify {:.0} ms",
            if rep == 0 { " (warmup)" } else { "" },
            prompt.len(),
            prompt.len() as f64 / pp,
            generated - 1,
            dt,
            rate,
            100.0 * accepted as f64 / drafted.max(1) as f64,
            t_prop * 1e3,
            t_ver * 1e3
        );
        if rep > 0 {
            rates.push(rate);
        }
        if rep == reps {
            println!(
                "{}",
                tok.decode(&ids[prompt.len()..], false).replace('\n', " ").chars().take(240).collect::<String>()
            );
        }
        be.release(seq);
    }
    let mean = rates.iter().sum::<f64>() / rates.len().max(1) as f64;
    println!("mtp={} k={k} tg mean {mean:.2} tok/s over {} reps", armed, rates.len());
    Ok(())
}
