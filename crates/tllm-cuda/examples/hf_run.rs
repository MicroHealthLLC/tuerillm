//! Load a Hugging Face safetensors directory (BF16 / FP8 / INT8 / GPTQ / AWQ / compressed-tensors / NVFP4 / MXFP4)
//! through the shared HF quant loader on the universal backend; report load time, greedy text, teacher-forced
//! NLL on a fixed passage, prefill tok/s and decode tok/s (single stream and batched).
//!
//!   hf_run <model-dir | model.gguf> [--isq q8_0] [--prompt TEXT] [--new N] [--prefill-len N] [--no-nll]
//!
//! Pin the GPU with CUDA_VISIBLE_DEVICES (on llmnode1: `~/gpu-4090d.sh 1 ...`).

use std::time::Instant;

use anyhow::Result;
use tllm_core::engine::{Backend, ForwardItem, StepLogits};
use tllm_core::gpu::ComputeCap;
use tllm_core::tokenizer::Tokenizer;
use tllm_cuda::quant::IsqMode;
use tllm_cuda::universal::{UniversalBackend, UniversalLoadOpts};

const PASSAGE: &str = "The history of computing is a story of steadily shrinking machines and growing ambitions. \
Early electronic computers filled entire rooms, consumed enormous amounts of power, and were programmed by physically \
rewiring their circuits. The invention of the transistor, and later the integrated circuit, allowed engineers to pack \
thousands and then billions of switches onto a sliver of silicon. Each generation of hardware made new kinds of software \
practical: spreadsheets, word processors, graphical interfaces, the web, and eventually large neural networks that can \
read, write, and reason about text. Training such networks requires vast quantities of arithmetic, which graphics \
processors happen to perform very efficiently because they were designed to shade millions of pixels in parallel. \
Serving them to many users at once is a different challenge, dominated by memory bandwidth rather than raw compute, \
since every generated word requires reading all of the model's weights from memory once. That is why quantization, \
storing each weight in fewer bits, has become one of the most important techniques in practical deployment.";

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1).cloned())
}

fn log_softmax_at(logits: &[f32], tok: u32) -> f32 {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = logits.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln() + mx;
    logits[tok as usize] - lse
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0 as u32
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: hf_run <model-dir> ..."));
    let isq = IsqMode::parse(&arg(&args, "--isq").unwrap_or_default())?;
    let n_new: usize = arg(&args, "--new").and_then(|s| s.parse().ok()).unwrap_or(64);
    let prefill_len: usize = arg(&args, "--prefill-len").and_then(|s| s.parse().ok()).unwrap_or(1024);
    let prompt = arg(&args, "--prompt").unwrap_or_else(|| "Explain in two sentences why the sky is blue.".into());

    let is_gguf = dir.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let opts = UniversalLoadOpts {
        ordinal: 0,
        cc: ComputeCap::new(8, 9),
        kv_bytes_budget: 4 << 30,
        vram_expert_budget: None,
        kv_cache_dtype: "f16".into(),
        kv_block_size: 16,
        max_context: 4096,
        isq,
    };
    let t0 = Instant::now();
    let (tok, mut be) = if is_gguf {
        let g = tllm_gguf::Gguf::open(&dir)?;
        let tok = Tokenizer::from_gguf(&g)?;
        let cfg = tllm_cuda::universal::UniversalConfig::from_gguf(&g)?;
        (tok, UniversalBackend::load(&dir, cfg, opts)?)
    } else {
        (Tokenizer::from_hf_dir(&dir)?, UniversalBackend::load_hf(&dir, opts)?)
    };
    let info = be.info();
    println!("load: {:.1}s ({} KV blocks of {})", t0.elapsed().as_secs_f32(), info.num_kv_blocks, info.block_size);
    let bs = info.block_size;
    let bt = |seq: u32, n: usize| -> Vec<u32> {
        // seqs 0..9 get 80 blocks each (<= 1280 tokens); decode-bench seqs get 20 blocks each from block 800.
        let base = if seq < 10 { seq * 80 } else { 800 + (seq - 10) * 20 };
        (0..n.div_ceil(bs) as u32).map(|b| base + b).collect()
    };
    let item = |seq: u32, toks: Vec<u32>, start: usize, logits: bool, total: usize| ForwardItem {
        seq: seq as u64,
        tokens: toks,
        start_pos: start,
        block_table: bt(seq, total),
        need_logits: logits,
        embed_overrides: vec![],
    };

    // Graph on/off identity check: batched greedy decode through `forward_step` (device argmax, the engine's
    // path) over several batch sizes; the printed hashes must be identical with `TLLM_UNIVERSAL_GRAPH=0`.
    if args.iter().any(|a| a == "--greedy-check") {
        let base_ids = tok.encode(PASSAGE, true, true)?;
        let mut all_hash = 0xcbf29ce484222325u64;
        for &b in &[1usize, 2, 5, 8, 13, 32] {
            let steps = 24usize;
            let mut toks = vec![0u32; b];
            let mut hist: Vec<Vec<u32>> = vec![vec![]; b];
            for sq in 0..b {
                let pre = &base_ids[sq * 3..sq * 3 + 24 + sq];
                let l = be.forward(&[item(10 + sq as u32, pre.to_vec(), 0, true, pre.len() + steps + 2)])?;
                toks[sq] = argmax(&l[0]);
            }
            for st in 0..steps {
                let items: Vec<ForwardItem> = (0..b)
                    .map(|sq| {
                        let plen = 24 + sq;
                        item(10 + sq as u32, vec![toks[sq]], plen + st, true, plen + steps + 2)
                    })
                    .collect();
                // alternate device-argmax rows and full-logit rows (separate graphs)
                let greedy = vec![st % 4 != 3; b];
                let out = be.forward_step(&items, &greedy)?;
                for sq in 0..b {
                    toks[sq] = match &out[sq] {
                        StepLogits::GreedyToken(t) => *t,
                        StepLogits::Full(l) => argmax(l),
                    };
                    hist[sq].push(toks[sq]);
                }
            }
            let mut h = 0xcbf29ce484222325u64;
            for t in hist.iter().flatten() {
                h = (h ^ *t as u64).wrapping_mul(0x100000001b3);
            }
            all_hash = (all_hash ^ h).wrapping_mul(0x100000001b3);
            println!("greedy-check B={b:<3} hash {h:016x} seq0 {:?}", &hist[0][..12.min(steps)]);
        }
        println!("greedy-check TOTAL {all_hash:016x}");
        return Ok(());
    }

    // `--decode-only`: skip the greedy text, NLL and prefill timing (profiling the decode kernels).
    let decode_only = args.iter().any(|a| a == "--decode-only");
    let n_new = if decode_only { 0 } else { n_new };
    // Greedy continuation.
    let ids = tok.encode(&prompt, true, true)?;
    let mut out = ids.clone();
    let l = be.forward(&[item(0, ids.clone(), 0, true, ids.len() + n_new)])?;
    let mut next = argmax(&l[0]);
    let mut gen = vec![];
    for i in 0..n_new {
        gen.push(next);
        out.push(next);
        let l = be.forward(&[item(0, vec![next], ids.len() + i, true, ids.len() + n_new)])?;
        next = argmax(&l[0]);
    }
    println!("prompt: {prompt:?}\ngreedy: {:?}", tok.decode(&gen, true));

    // Teacher-forced NLL on the fixed passage (single prefill pass over all but the last token, logits for
    // every position via per-token decode would be slow; use incremental decode over the second half).
    if !decode_only && !args.iter().any(|a| a == "--no-nll") {
        let p = tok.encode(PASSAGE, true, true)?;
        let split = p.len() / 2;
        let l = be.forward(&[item(1, p[..split].to_vec(), 0, true, p.len())])?;
        let mut nll = -log_softmax_at(&l[0], p[split]) as f64;
        let mut n = 1;
        for i in split..p.len() - 1 {
            let l = be.forward(&[item(1, vec![p[i]], i, true, p.len())])?;
            nll -= log_softmax_at(&l[0], p[i + 1]) as f64;
            n += 1;
        }
        println!("NLL: {:.5} nats/token over {} tokens (ppl {:.3})", nll / n as f64, n, (nll / n as f64).exp());
    }

    // Prefill throughput.
    let long: Vec<u32> = tok.encode(&PASSAGE.repeat(8), true, true)?.into_iter().cycle().take(prefill_len).collect();
    if !decode_only {
        let _ = be.forward(&[item(2, long.clone(), 0, true, long.len() + 8)])?; // warm
        let t = Instant::now();
        let reps = 3;
        for _ in 0..reps {
            let _ = be.forward(&[item(2, long.clone(), 0, true, long.len() + 8)])?;
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        println!("prefill {} tokens: {:.1} ms = {:.0} tok/s", long.len(), dt * 1e3, long.len() as f64 / dt);
    }

    // Decode throughput: batch of B sequences at ~512 tokens of context.
    let batch_list: Vec<usize> = arg(&args, "--bs")
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 8, 32]);
    for b in batch_list {
        let ctx = 256usize;
        let base: Vec<u32> = long[..ctx].to_vec();
        for s in 0..b {
            let _ = be.forward(&[item(10 + s as u32, base.clone(), 0, false, ctx + 40)])?;
        }
        let steps = 32;
        let mut toks = vec![long[ctx]; b];
        // warm 4 steps (eager warm-up, graph capture, first replays)
        let mut pos = ctx;
        for _ in 0..4 {
            let items: Vec<ForwardItem> =
                (0..b).map(|s| item(10 + s as u32, vec![toks[s]], pos, true, ctx + 40)).collect();
            let l = be.forward_step(&items, &vec![true; b])?;
            for s in 0..b {
                toks[s] = step_tok(&l[s]);
            }
            pos += 1;
        }
        // timed run (`--prof`: bracket it for `nsys --capture-range=cudaProfilerApi`)
        let prof = args.iter().any(|a| a == "--prof");
        if prof {
            // SAFETY: driver profiler start/stop take no arguments.
            unsafe { cudarc::driver::sys::cuProfilerStart() };
        }
        let t = Instant::now();
        let mut pos2 = pos;
        for _ in 0..steps {
            let items: Vec<ForwardItem> =
                (0..b).map(|s| item(10 + s as u32, vec![toks[s]], pos2, true, ctx + 40)).collect();
            let l = be.forward_step(&items, &vec![true; b])?;
            for s in 0..b {
                toks[s] = step_tok(&l[s]);
            }
            pos2 += 1;
        }
        if prof {
            // SAFETY: see above.
            unsafe { cudarc::driver::sys::cuProfilerStop() };
        }
        let n_steps = pos2 - pos;
        let dt = t.elapsed().as_secs_f64();
        println!(
            "decode B={b:<3}: {:.2} ms/step = {:.1} tok/s/seq, {:.0} tok/s aggregate",
            dt * 1e3 / n_steps as f64,
            n_steps as f64 / dt,
            (n_steps * b) as f64 / dt
        );
    }
    Ok(())
}

fn step_tok(l: &StepLogits) -> u32 {
    match l {
        StepLogits::GreedyToken(t) => *t,
        StepLogits::Full(v) => argmax(v),
    }
}
