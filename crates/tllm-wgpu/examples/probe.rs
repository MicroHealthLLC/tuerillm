//! Developer probe: greedy-decode a prompt through the Desktop Mode backend and report tok/s.
//!
//! `cargo run --release -p tllm-wgpu --example probe -- model.gguf "prompt" [n_tokens] [ram_gib] [cpu|auto]`

use std::time::Instant;

use tllm_core::engine::{Backend, ForwardItem};
use tllm_core::tokenizer::Tokenizer;
use tllm_gguf::Gguf;
use tllm_wgpu::WgpuBackend;
use tllm_wgpu::{load_desktop_backend, TieredBudget};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let prompt = a.get(2).cloned().unwrap_or_else(|| "The capital of France is".into());
    let n: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
    let ram_gib: u64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(40);
    let mode = a.get(5).map(String::as_str).unwrap_or("cpu");
    let vram = if mode == "cpu" { 0 } else { 24u64 << 30 };
    let t0 = Instant::now();
    let tok = Tokenizer::from_gguf(&Gguf::open(&path)?)?;
    let budget = TieredBudget { vram_bytes: vram, ram_bytes: ram_gib << 30, allow_mmap_stream: true };
    let mut be: Box<dyn Backend> = if mode == "gpu" {
        let b = WgpuBackend::load(&path, budget, None)?;
        eprintln!(
            "adapter: {:?} max_buffer={} max_binding={}",
            b.adapter_info().name,
            b.adapter_info().max_buffer_size,
            b.adapter_info().max_storage_buffer_binding_size
        );
        eprintln!("resident decode: {} gpu compute: {}", b.resident_decode_active(), b.gpu_compute_enabled());
        eprintln!(
            "placement: vram={}MiB ram={}MiB mmap={}MiB",
            b.placement().vram_used >> 20,
            b.placement().ram_used >> 20,
            b.placement().mmap_bytes >> 20
        );
        Box::new(b)
    } else {
        load_desktop_backend(&path, budget, None)?
    };
    eprintln!("load {:.1}s", t0.elapsed().as_secs_f32());
    let mut ids = tok.encode(&prompt, true, true)?;
    eprintln!("prompt ids: {ids:?}");
    let mut out = Vec::new();
    let mut pos = 0usize;
    let split: usize = std::env::var("PROBE_SPLIT").ok().and_then(|v| v.parse().ok()).unwrap_or(ids.len());
    let mut tail: std::collections::VecDeque<u32> = ids[split.min(ids.len())..].iter().copied().collect();
    let mut feed = ids[..split.min(ids.len())].to_vec();
    for step in 0..n {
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
            continue;
        }
        ids.push(next);
        out.push(next);
        feed = vec![next];
    }
    println!("{}{}", prompt, tok.decode(&out, false));
    Ok(())
}
