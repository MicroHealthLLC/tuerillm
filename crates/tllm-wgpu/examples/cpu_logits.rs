//! Correctness oracle: step-0 top-8 logits of the Desktop Mode CPU path for explicit token-id prompts.
//!
//! `cargo run --release -p tllm-wgpu --example cpu_logits -- model.gguf "1,2,3;4,5,6"`
//! Prints one `TOP <i> id:logit ...` line per prompt (same format as the CUDA `dump_logits` tests).

use tllm_core::engine::{Backend, ForwardItem};
use tllm_wgpu::{load_desktop_backend_with_draft, TieredBudget};

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example tool; not used for security decisions
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let prompts: Vec<Vec<u32>> = a[2]
        .split(';')
        .map(|p| p.split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse::<u32>()).collect::<Result<_, _>>())
        .collect::<Result<_, _>>()?;
    let budget = TieredBudget { vram_bytes: 0, ram_bytes: 40 << 30, allow_mmap_stream: true };
    let mut be: Box<dyn Backend> = load_desktop_backend_with_draft(&path, budget, None, None)?;
    for (i, ids) in prompts.iter().enumerate() {
        let item = ForwardItem {
            seq: i as u64 + 1,
            tokens: ids.clone(),
            start_pos: 0,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        let logits = be.forward(&[item])?.remove(0);
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&x, &y| logits[y].total_cmp(&logits[x]));
        let top: Vec<String> = idx.iter().take(8).map(|&t| format!("{t}:{:.3}", logits[t])).collect();
        println!("TOP {i} {}", top.join(" "));
        be.release(i as u64 + 1);
    }
    Ok(())
}
