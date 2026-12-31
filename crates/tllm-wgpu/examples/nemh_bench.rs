//! llama-bench-style throughput for the Desktop Mode GPU backend: `pp<N>` prefill and `tg<M>` decode.
//!
//! `cargo run --release -p tllm-wgpu --example nemh_bench -- model.gguf [pp=512] [tg=128] [reps=3] [vram_gib=24] [ram_gib=48]`
// wgpu 29's `Buffer -> Dispatch -> CoreBuffer -> ContextWgpuCore -> Global -> hub` chain is deeper than the default
// 128 for the `Send`/`Sync` auto-trait proofs of the backend types (`future_incompatible` lint on nightly).
#![recursion_limit = "256"]

use std::time::Instant;

use tllm_core::engine::{Backend, ForwardItem};
use tllm_wgpu::{TieredBudget, WgpuBackend};

fn item(tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
    ForwardItem { seq: 1, tokens, start_pos, block_table: vec![], need_logits: true, embed_overrides: vec![] }
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = (0usize, f32::MIN);
    for (i, &v) in l.iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0 as u32
}

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone benchmark tool; not used for security decisions
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let num = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (pp, tg, reps, vram, ram) = (num(2, 512), num(3, 128), num(4, 3), num(5, 24) as u64, num(6, 48) as u64);
    let budget = TieredBudget { vram_bytes: vram << 30, ram_bytes: ram << 30, allow_mmap_stream: true };
    let t0 = Instant::now();
    let mut be = WgpuBackend::load(&path, budget, None)?;
    eprintln!(
        "adapter {:?}; resident graph {}; placement vram={}MiB ram={}MiB mmap={}MiB; load {:.1}s",
        be.adapter_info().name,
        be.resident_decode_active(),
        be.placement().vram_used >> 20,
        be.placement().ram_used >> 20,
        be.placement().mmap_bytes >> 20,
        t0.elapsed().as_secs_f32()
    );
    let (mut pps, mut tgs) = (Vec::new(), Vec::new());
    for rep in 0..=reps {
        let toks: Vec<u32> = (0..pp).map(|i| 1000 + (i as u32 * 37) % 5000).collect();
        let t = Instant::now();
        let l = be.forward(&[item(toks, 0)])?;
        let dt_pp = t.elapsed().as_secs_f64();
        let mut next = argmax(&l[0]);
        let t = Instant::now();
        for i in 0..tg {
            let l = be.forward(&[item(vec![next], pp + i)])?;
            next = argmax(&l[0]);
        }
        let dt_tg = t.elapsed().as_secs_f64();
        be.truncate_seq(1, 0);
        let (p, g) = (pp as f64 / dt_pp, tg as f64 / dt_tg);
        eprintln!("rep {rep}{}: pp{pp} {p:.1} tok/s, tg{tg} {g:.1} tok/s", if rep == 0 { " (warmup)" } else { "" });
        if rep > 0 {
            pps.push(p);
            tgs.push(g);
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    println!("RESULT pp{pp} {:.1} tok/s  tg{tg} {:.1} tok/s", mean(&pps), mean(&tgs));
    Ok(())
}
