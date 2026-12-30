//! Production-path Gemma 4 benchmark: paged KV + `forward_step` (what the server runs).
//!
//!   TLLM_GPU=5 gemma_paged_bench <model.gguf>
//! env: PROMPT (prompt tokens per sequence, default 512), N (decode steps, default 64),
//!      BS (comma list of decode batch sizes, default "1,5,32"), PREFILL (comma list of prefill
//!      lengths to time, default "8192,32768"), GREEDY (1 = fast-greedy argmax on device, default 1),
//!      KV_GB (paged KV budget in GiB, default 6), CHUNK (prefill chunk, default 8192),
//!      KV_DTYPE (auto | bf16 | f16 | fp8, default auto), BLK0 (first KV block id handed out, default 0),
//!      POST (1 = re-run each prefill length cold after the decode runs, default 0),
//!      SAMPLE (1 = sampled decode at TEMP / TOP_K / TOP_P / MIN_P, defaults 1.0 / 0 / 1.0 / 0; the
//!      timed step includes host sampling), DEVSAMPLE (with SAMPLE=1: 1 = exact device sampling via
//!      `forward_step_sampled`, 0 = full logits + `sampler::sample` on the host; default 1).
//! Reports prefill tok/s per length, per-B decode ms/step + aggregate tok/s, and checks that every
//! batched sequence emits the same greedy tokens as B=1 (all sequences share the prompt).

use std::time::Instant;

use anyhow::{Context, Result};
use tllm_core::device_sample::{sample_candidates, DeviceSampling};
use tllm_core::engine::{Backend, ForwardItem, StepLogits, StepOutput};
use tllm_core::sampler::{sample, Rng, SamplingParams};
use tllm_cuda::gemma::{GemmaBackend, GemmaConfig};
use tllm_gguf::Gguf;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn env_f32(k: &str, d: f32) -> f32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn env_list(k: &str, d: &str) -> Vec<usize> {
    std::env::var(k).unwrap_or_else(|_| d.to_string()).split(',').filter_map(|s| s.trim().parse().ok()).collect()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as u32).unwrap()
}

fn tok_of(s: &StepLogits) -> u32 {
    match s {
        StepLogits::GreedyToken(t) => *t,
        StepLogits::Full(v) => argmax(v),
    }
}

struct Alloc {
    next: u32,
    bs: usize,
}
impl Alloc {
    fn table(&mut self, len: usize) -> Vec<u32> {
        let n = len.div_ceil(self.bs);
        let t: Vec<u32> = (self.next..self.next + n as u32).collect();
        self.next += n as u32;
        t
    }
}

fn prefill(be: &mut GemmaBackend, seq: u64, toks: &[u32], bt: &[u32], chunk: usize, greedy: bool) -> Result<u32> {
    let mut off = 0;
    let mut last = 0;
    while off < toks.len() {
        let end = (off + chunk).min(toks.len());
        let it = ForwardItem {
            seq,
            tokens: toks[off..end].to_vec(),
            start_pos: off,
            block_table: bt.to_vec(),
            need_logits: end == toks.len(),
            embed_overrides: vec![],
        };
        let r = be.forward_step(&[it], &[greedy])?;
        if let Some(x) = r.last() {
            last = tok_of(x);
        }
        off = end;
    }
    Ok(last)
}

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).context("usage: gemma_paged_bench <model.gguf>")?;
    let ordinal = env_usize("TLLM_GPU", 0);
    let prompt = env_usize("PROMPT", 512);
    let n = env_usize("N", 64);
    let greedy = env_usize("GREEDY", 1) == 1;
    let kv_gb = env_usize("KV_GB", 6);
    let chunk = env_usize("CHUNK", 8192);
    let bss = env_list("BS", "1,5,32");
    let pres = env_list("PREFILL", "8192,32768");
    let kv_dtype = std::env::var("KV_DTYPE").unwrap_or_else(|_| "auto".into());
    let blk0 = env_usize("BLK0", 0) as u32;
    let sampled = env_usize("SAMPLE", 0) == 1;
    let dev_sample = env_usize("DEVSAMPLE", 1) == 1;
    let sp = SamplingParams {
        temperature: env_f32("TEMP", 1.0),
        top_k: env_usize("TOP_K", 0) as u32,
        top_p: env_f32("TOP_P", 1.0),
        min_p: env_f32("MIN_P", 0.0),
        ..Default::default()
    };
    let greedy = greedy && !sampled;
    if sampled {
        println!("[sample] {sp:?} device={dev_sample}");
    }

    let g = Gguf::open(&path)?;
    let cfg = GemmaConfig::from_gguf(&g)?;
    if std::env::var("TLLM_GEMMA_PROF").is_ok() {
        let n_swa = cfg.is_swa.iter().filter(|&&b| b).count();
        let n_glob = cfg.n_layers - n_swa;
        println!(
            "[cfg] hidden={} layers={} (swa={} hd={}, glob={} hd={}, own_kv={}) n_q={} n_kv={} ple={} inter={:?} win={}",
            cfg.hidden,
            cfg.n_layers,
            n_swa,
            cfg.head_dim_swa,
            n_glob,
            cfg.head_dim_global,
            cfg.own_kv_layers,
            cfg.n_q_heads,
            cfg.n_kv_heads,
            cfg.n_ple,
            cfg.intermediate.first(),
            cfg.sliding_window
        );
    }
    let vocab = cfg.vocab as u32;
    let mut be = GemmaBackend::load(&path, ordinal, cfg)?;
    be.configure_runtime(true, 0, chunk)?;
    let max_ctx = pres.iter().copied().max().unwrap_or(0).max(prompt + n + 16) + 64;
    be.enable_paged_kv(tllm_core::gpu::ComputeCap::new(8, 9), &kv_dtype, 16, max_ctx, (kv_gb as u64) << 30)?;
    let bs = be.info().block_size;
    println!("[kv] {kv_dtype}: {} blocks x {bs}, first block id {blk0}", be.info().num_kv_blocks);
    let mut seed = 12345u64;
    let mut rand_tok = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as u32 % (vocab - 1000)) + 100
    };

    // --- prefill throughput ---
    let mut seq_id = 1000u64;
    for &p in &pres {
        let toks: Vec<u32> = (0..p).map(|_| rand_tok()).collect();
        let mut al = Alloc { next: blk0, bs };
        let bt = al.table(p + 1);
        // warm (also captures prefill-workspace paths)
        prefill(&mut be, seq_id, &toks[..p.min(1024)], &bt, chunk, greedy)?;
        be.release(seq_id);
        seq_id += 1;
        let t0 = Instant::now();
        prefill(&mut be, seq_id, &toks, &bt, chunk, greedy)?;
        let dt = t0.elapsed().as_secs_f64();
        be.release(seq_id);
        seq_id += 1;
        println!("[prefill] {p} tokens: {:.1} ms -> {:.0} tok/s", dt * 1e3, p as f64 / dt);
    }

    // --- decode ---
    // IDS=<json file of token ids> uses a real prompt (greedy outputs then mean something).
    let ptoks: Vec<u32> = match std::env::var("IDS") {
        Ok(f) => serde_json::from_str(std::fs::read_to_string(f)?.trim())?,
        Err(_) => (0..prompt).map(|_| rand_tok()).collect(),
    };
    let prompt = ptoks.len();
    let mut ref_toks: Vec<u32> = vec![];
    for &b in &bss {
        let mut al = Alloc { next: blk0, bs };
        let mut tables = vec![];
        let mut cur = vec![];
        let seqs: Vec<u64> = (0..b as u64).map(|i| seq_id + i).collect();
        seq_id += b as u64;
        for &sq in &seqs {
            let bt = al.table(prompt + n + 1);
            cur.push(prefill(&mut be, sq, &ptoks, &bt, chunk, true)?);
            tables.push(bt);
        }
        let mut outs: Vec<Vec<u32>> = vec![vec![]; b];
        let mut rngs: Vec<Rng> = (0..b as u64).map(|i| Rng::new(777 + i)).collect();
        let (mut n_cand, mut n_full) = (0usize, 0usize);
        let warm = 4.min(n);
        let mut t0 = Instant::now();
        for step in 0..n {
            if step == warm {
                t0 = Instant::now();
            }
            let items: Vec<ForwardItem> = (0..b)
                .map(|i| ForwardItem {
                    seq: seqs[i],
                    tokens: vec![cur[i]],
                    start_pos: prompt + step,
                    block_table: tables[i].clone(),
                    need_logits: true,
                    embed_overrides: vec![],
                })
                .collect();
            let fg = vec![greedy; b];
            if !sampled {
                let r = be.forward_step(&items, &fg)?;
                for i in 0..b {
                    outs[i].push(cur[i]);
                    cur[i] = tok_of(&r[i]);
                }
                continue;
            }
            let rs: Vec<Option<DeviceSampling>> = if dev_sample {
                rngs.iter_mut().map(|r| DeviceSampling::for_params(&sp, r)).collect()
            } else {
                vec![None; b]
            };
            let r = be.forward_step_sampled(&items, &fg, &rs)?;
            for (i, row) in r.into_iter().enumerate() {
                outs[i].push(cur[i]);
                cur[i] = match row {
                    StepOutput::Candidates(c) => {
                        n_cand += 1;
                        sample_candidates(&c, rs[i].as_ref().unwrap(), &mut rngs[i])
                            .context("unusable candidates")?
                            .token
                    }
                    StepOutput::Logits(StepLogits::Full(mut v)) => {
                        n_full += 1;
                        sample(&mut v, &sp, &[], &mut rngs[i]).token
                    }
                    StepOutput::Logits(StepLogits::GreedyToken(t)) => t,
                };
            }
        }
        let dt = t0.elapsed().as_secs_f64() / (n - warm) as f64;
        let mut mism = 0;
        if ref_toks.is_empty() {
            ref_toks = outs[0].clone();
        }
        for o in &outs {
            if *o != ref_toks {
                mism += 1;
            }
        }
        let mut distinct: Vec<&Vec<u32>> = outs.iter().collect();
        distinct.sort();
        distinct.dedup();
        let first_div = outs[0].iter().zip(&ref_toks).position(|(a, b)| a != b);
        println!(
            "[decode] B={b}: {:.3} ms/step, {:.1} tok/s/seq, {:.0} tok/s aggregate, {mism}/{b} seqs differ from B=1 \
             (first divergence at step {first_div:?}), {} distinct outputs in batch",
            dt * 1e3,
            1.0 / dt,
            b as f64 / dt,
            distinct.len()
        );
        if sampled {
            println!("[sample] B={b}: {n_cand} rows from device candidates, {n_full} full-logit rows");
        }
        if b > 1 {
            println!("[decode] B={b} seq0 tokens: {:?}", &outs[0][..outs[0].len().min(16)]);
        }
        for &sq in &seqs {
            be.release(sq);
        }
    }
    println!("[decode] B=1 tokens: {:?}", &ref_toks[..ref_toks.len().min(48)]);

    // POST=1: one more cold prefill per PREFILL length after the decode runs (the live-bench order:
    // decode traffic first, then a long uncached prompt).
    if env_usize("POST", 0) == 1 {
        for &p in &pres {
            let toks: Vec<u32> = (0..p).map(|_| rand_tok()).collect();
            let bt = Alloc { next: blk0, bs }.table(p + 1);
            let t0 = Instant::now();
            prefill(&mut be, seq_id, &toks, &bt, chunk, greedy)?;
            let dt = t0.elapsed().as_secs_f64();
            be.release(seq_id);
            seq_id += 1;
            println!("[post-prefill] {p} tokens: {:.1} ms -> {:.0} tok/s", dt * 1e3, p as f64 / dt);
        }
    }
    Ok(())
}
