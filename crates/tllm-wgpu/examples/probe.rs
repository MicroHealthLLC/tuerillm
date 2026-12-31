//! Developer probe: greedy-decode a prompt through the Desktop Mode backend and report tok/s.
//!
//! `cargo run --release -p tllm-wgpu --example probe -- model.gguf "prompt" [n_tokens] [ram_gib] [cpu|auto|gpu]`
//! Optional env: `PROBE_DRAFT=/path/to/draft.gguf`, `PROBE_SPEC=ngram`, `PROBE_SPEC_K=5`.

use std::time::Instant;

use tllm_core::engine::{Backend, ForwardItem};
use tllm_core::ngram::propose_ngram;
use tllm_core::spec::greedy_verify;
use tllm_core::tokenizer::Tokenizer;
use tllm_gguf::Gguf;
use tllm_wgpu::WgpuBackend;
use tllm_wgpu::{load_desktop_backend_with_draft, TieredBudget};

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let prompt = a.get(2).cloned().unwrap_or_else(|| "The capital of France is".into());
    let n: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
    let ram_gib: u64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(40);
    let mode = a.get(5).map(String::as_str).unwrap_or("cpu");
    let draft_path = std::env::var("PROBE_DRAFT").ok().filter(|s| !s.is_empty()).map(std::path::PathBuf::from);
    let spec_ngram = std::env::var("PROBE_SPEC").ok().is_some_and(|v| v.eq_ignore_ascii_case("ngram"));
    let spec_k: usize = std::env::var("PROBE_SPEC_K").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let vram_gib: u64 = std::env::var("TLLM_BENCH_VRAM_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let vram = if mode == "cpu" { 0 } else { vram_gib << 30 };
    let t0 = Instant::now();
    let tok = Tokenizer::from_gguf(&Gguf::open(&path)?)?;
    let budget = TieredBudget { vram_bytes: vram, ram_bytes: ram_gib << 30, allow_mmap_stream: true };
    let mut be: Box<dyn Backend> = if mode == "gpu" {
        let mut b = WgpuBackend::load(&path, budget, None)?;
        if let Some(dp) = &draft_path {
            b.attach_drafter(dp, budget)?;
        }
        eprintln!(
            "adapter: {:?} max_buffer={} max_binding={}",
            b.adapter_info().name,
            b.adapter_info().max_buffer_size,
            b.adapter_info().max_storage_buffer_binding_size
        );
        eprintln!(
            "resident graph: {} gpu compute: {} drafter: {}",
            b.resident_decode_active(),
            b.gpu_compute_enabled(),
            b.has_drafter()
        );
        eprintln!(
            "placement: vram={}MiB ram={}MiB mmap={}MiB",
            b.placement().vram_used >> 20,
            b.placement().ram_used >> 20,
            b.placement().mmap_bytes >> 20
        );
        Box::new(b)
    } else {
        load_desktop_backend_with_draft(&path, budget, None, draft_path.as_deref())?
    };
    eprintln!("load {:.1}s", t0.elapsed().as_secs_f32());
    let mut ids = tok.encode(&prompt, tok.add_bos && std::env::var_os("PROBE_NO_BOS").is_none(), true)?;
    eprintln!("prompt ids: {ids:?}");
    let mut out = Vec::new();
    let mut pos = 0usize;
    let split: usize = std::env::var("PROBE_SPLIT").ok().and_then(|v| v.parse().ok()).unwrap_or(ids.len());
    let mut tail: std::collections::VecDeque<u32> = ids[split.min(ids.len())..].iter().copied().collect();
    let mut feed = ids[..split.min(ids.len())].to_vec();
    let spec_loop = std::env::var("PROBE_SPEC").ok().is_some_and(|v| v.eq_ignore_ascii_case("loop"));
    let use_spec = draft_path.is_some() || spec_ngram || spec_loop;
    let mut t_dec: Option<Instant> = None;
    let mut n_dec0 = 0usize;
    let mut spec_drafted = 0usize;
    let mut spec_accepted = 0usize;

    let mut step = 0usize;
    while out.len() < n {
        if t_dec.is_none() && !out.is_empty() {
            t_dec = Some(Instant::now());
            n_dec0 = out.len();
        }
        if use_spec && tail.is_empty() && !out.is_empty() {
            let rem = n - out.len();
            let k = spec_k.min(rem);
            let mut draft = be.propose_draft(1, &ids, k)?;
            if draft.is_empty() && spec_ngram {
                draft = propose_ngram(&ids, k);
            }
            if !draft.is_empty() {
                let t = Instant::now();
                let anchor_pos = ids.len() - 1;
                let mut verify_in = Vec::with_capacity(draft.len() + 1);
                verify_in.push(*ids.last().unwrap());
                verify_in.extend_from_slice(&draft);
                let target_ids = be.verify_draft_greedy(1, anchor_pos, &verify_in, &[])?;
                let (accepted, emitted) = greedy_verify(&draft, &target_ids);
                be.truncate_seq(1, anchor_pos + 1 + accepted);
                spec_drafted += draft.len();
                spec_accepted += accepted;
                let dt = t.elapsed().as_secs_f32();
                eprintln!(
                    "step {step} [spec]: verified {} tok in {:.2}s -> accepted {}/{} (+1 bonus = {} tok, {:.1} tok/s)",
                    verify_in.len(),
                    dt,
                    accepted,
                    draft.len(),
                    emitted.len(),
                    emitted.len() as f32 / dt.max(1e-6)
                );
                for tok_id in emitted {
                    if out.len() < n {
                        ids.push(tok_id);
                        out.push(tok_id);
                    }
                }
                pos = ids.len();
                feed = vec![*ids.last().unwrap()];
                step += 1;
                continue;
            }
        }
        let t = Instant::now();
        let logits = be.forward(&[ForwardItem {
            seq: 1,
            tokens: feed.clone(),
            start_pos: pos,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        }])?;
        let l = &logits[0];
        let mut idx: Vec<usize> = (0..l.len()).collect();
        idx.sort_by(|&x, &y| l[y].partial_cmp(&l[x]).unwrap());
        if step == 0 {
            let top: Vec<_> = idx[..5].iter().map(|&i| (i, l[i], tok.decode(&[i as u32], false))).collect();
            eprintln!("first-step top5: {top:?}");
        }
        let next = idx[0] as u32;
        if tail.is_empty() {
            let top: Vec<_> = idx[..5].iter().map(|&i| (i, l[i])).collect();
            eprintln!("step {step} top5: {top:?}");
        }
        eprintln!("step {step}: fed {} tok in {:.2}s -> {next}", feed.len(), t.elapsed().as_secs_f32());
        pos += feed.len();
        if let Some(t) = tail.pop_front() {
            feed = vec![t];
            step += 1;
            continue;
        }
        ids.push(next);
        out.push(next);
        feed = vec![next];
        step += 1;
    }
    if spec_drafted > 0 {
        eprintln!("speculative summary: accepted {spec_accepted}/{spec_drafted} draft tokens");
    }
    if let Some(t0) = t_dec {
        let dt = t0.elapsed().as_secs_f32().max(1e-6);
        eprintln!(
            "decode: {} tokens in {:.2}s = {:.2} tok/s",
            out.len() - n_dec0,
            dt,
            (out.len() - n_dec0) as f32 / dt
        );
    }
    println!("{}{}", prompt, tok.decode(&out, false));
    Ok(())
}
