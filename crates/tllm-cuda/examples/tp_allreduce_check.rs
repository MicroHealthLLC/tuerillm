//! Validate the multi-GPU P2P all-reduce primitive (no NCCL).
//!
//!   TP_GPUS=5,4 tp_allreduce_check        (two device ordinals, comma-separated)
//!
//! Fills g0 with [0,1,2,...], g1 with [0,10,20,...], all-reduces, and checks every GPU holds
//! the element-wise sum. Also times a 6656-element reduce (one Glimmer hidden state).

use std::time::Instant;

use anyhow::{bail, Result};
use tllm_cuda::tp::TpGroup;

fn main() -> Result<()> {
    let gpus: Vec<usize> = std::env::var("TP_GPUS")
        .unwrap_or_else(|_| "0,1".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    eprintln!("[tp] group over GPUs {gpus:?}");
    let g = TpGroup::new(&gpus)?;
    if g.world() != 2 {
        bail!("this check expects TP=2");
    }

    let n = 8usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (i * 10) as f32).collect();
    let mut bufs = vec![g.streams[0].clone_htod(&a)?, g.streams[1].clone_htod(&b)?];
    g.all_reduce_sum(&mut bufs, n as u32)?;
    let r0 = g.streams[0].clone_dtoh(&bufs[0])?;
    let r1 = g.streams[1].clone_dtoh(&bufs[1])?;
    let expect: Vec<f32> = (0..n).map(|i| (i + i * 10) as f32).collect();
    println!("g0 = {r0:?}");
    println!("g1 = {r1:?}");
    println!("exp= {expect:?}");
    let ok = r0 == expect && r1 == expect;
    println!("{}", if ok { "ALL-REDUCE CORRECT ✓" } else { "ALL-REDUCE WRONG ✗" });

    // latency for a hidden-state-sized reduce
    let len = 6656u32;
    let z0 = g.streams[0].clone_htod(&vec![1f32; len as usize])?;
    let z1 = g.streams[1].clone_htod(&vec![2f32; len as usize])?;
    let mut zb = vec![z0, z1];
    g.all_reduce_sum(&mut zb, len)?; // warm
    let t = Instant::now();
    let iters = 100;
    for _ in 0..iters {
        g.all_reduce_sum(&mut zb, len)?;
    }
    println!("all_reduce({len} f32): {:.3} ms/call", t.elapsed().as_secs_f64() * 1e3 / iters as f64);
    if !ok {
        bail!("all-reduce incorrect");
    }
    Ok(())
}
