//! Offline replay of host-tier decode routing (`TLLM_TIER_PICKS=<file>` of `gen_bench`) through the production
//! slot policy: reports the VRAM-slot hit rate of policy variants without a GPU.
//!
//! `cargo run --release -p tllm-wgpu --example tier_replay -- picks.txt [slots=225] [n_experts=512]`

use tllm_wgpu::expert_arena::{ExpertSlots, SlotPolicy};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).expect("picks file");
    let slots: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(225);
    let n_exp: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(512);
    // tokens[t][layer] = picks
    let tokens: Vec<Vec<Vec<usize>>> = text
        .lines()
        .map(|l| {
            l.split('|')
                .skip(1)
                .map(|seg| seg.split_whitespace().skip(1).filter_map(|w| w.parse().ok()).collect())
                .collect()
        })
        .collect();
    let n_layers = tokens.first().map_or(0, Vec::len);
    println!("{} tokens, {n_layers} layers, {slots}/{n_exp} slots", tokens.len());
    let base = SlotPolicy::default();
    let mut variants: Vec<(String, SlotPolicy, bool)> =
        vec![("current (promote every miss, decay .995)".to_owned(), base, false)];
    for d in [0.98f32, 0.99, 0.998, 0.9995] {
        variants.push((format!("decay {d}"), SlotPolicy { decay: d, ..base }, false));
    }
    for (h, m) in [(1.0f32, 0.0f32), (1.0, 0.5), (1.5, 0.5), (1.0, 1.0), (2.0, 1.0)] {
        for d in [0.995f32, 0.999] {
            variants.push((
                format!("admit hyst {h} margin {m} decay {d}"),
                SlotPolicy { hyst: h, margin: m, decay: d, ..base },
                true,
            ));
        }
    }
    for (name, pol, admit) in variants {
        let pol = SlotPolicy { gpu_only: !admit, ..pol };
        let mut arenas: Vec<ExpertSlots> = (0..n_layers).map(|_| ExpertSlots::with_policy(n_exp, slots, pol)).collect();
        let (mut hit, mut miss, mut promo) = (0u64, 0u64, 0u64);
        // Hit rate over the second half (warm).
        let warm = tokens.len() / 2;
        for (t, tok) in tokens.iter().enumerate() {
            for (l, picks) in tok.iter().enumerate() {
                let ar = &mut arenas[l];
                let h = picks.iter().filter(|&&e| ar.is_resident(e)).count() as u64;
                let loads = ar.plan(picks, 1, t as u64 + 1);
                if t >= warm {
                    hit += h;
                    miss += picks.len() as u64 - h;
                    promo += loads.len() as u64;
                }
            }
        }
        println!(
            "{name:48} hit {:.4}  misses/token {:.1}  promotions/token {:.1}",
            hit as f64 / (hit + miss) as f64,
            miss as f64 / (tokens.len() - warm) as f64,
            promo as f64 / (tokens.len() - warm) as f64
        );
    }
}
