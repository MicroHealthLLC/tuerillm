//! NemoChonk routed-expert FFN microbench: every MoE expert path at the real model shapes on
//! one GPU holding one EP8 shard (64 of 512 experts), with random MXFP4/Q8_0 weights.
//! Reports time per MoE layer, the active-expert weight bytes it had to stream, effective
//! GB/s, and the max abs diff of every path against the first one.
//!   moe_bench                 (TLLM_GPU=<ordinal>, default 0)
//!   MODEL=flash|nano          shapes (flash: latent 1536 / ff 7168, nano: 768 / 4096; top_k 10)
//!   B=1,8,32,2048             token counts
//!   TY=mxfp4|q8_0             expert weight format (default mxfp4, what both GGUFs ship)
//!   LOCAL=64                  local experts (exp_start 0 of 512)

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::{CudaContext, CudaSlice};
use tllm_cuda::moe::{GroupedMoe, MoeBufs, MoeShape};
use tllm_cuda::ptx::Kernels;
use tllm_gguf::GgmlType;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

/// Random but well-scaled quantized weights for `rows x n_in` (scales small enough that the
/// sqrelu activations stay finite).
fn rand_weights(rng: &mut Lcg, rows: usize, n_in: usize, ty: GgmlType) -> Vec<u8> {
    let nblk = n_in / 32;
    let bb = if ty == GgmlType::MXFP4 { 17 } else { 34 };
    let mut v = vec![0u8; rows * nblk * bb];
    for blk in v.chunks_mut(bb) {
        if ty == GgmlType::MXFP4 {
            blk[0] = 118 + (rng.next() % 4) as u8;
            for b in &mut blk[1..] {
                *b = rng.next() as u8;
            }
        } else {
            let d = half::f16::from_f32(0.0005 + 0.001 * rng.f().abs()).to_bits();
            blk[..2].copy_from_slice(&d.to_le_bytes());
            for b in &mut blk[2..] {
                *b = ((rng.next() % 255) as i32 - 127) as i8 as u8;
            }
        }
    }
    v
}

fn main() -> Result<()> {
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let gm = GroupedMoe::for_stream(&s)?;
    for (n, r, o) in gm.info() {
        println!("{n}: {r} regs, {o} CTA/SM");
    }
    let stages: u32 = std::env::var("STAGES").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let (ei, ef) = match std::env::var("MODEL").as_deref() {
        Ok("nano") => (768usize, 4096usize),
        _ => (1536, 7168),
    };
    let ty = match std::env::var("TY").as_deref() {
        Ok("q8_0") => GgmlType::Q8_0,
        _ => GgmlType::MXFP4,
    };
    let local: usize = std::env::var("LOCAL").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let n_exp = 512usize;
    let top_k = 10usize;
    let clamp = 16.0f32;
    let bs: Vec<usize> = std::env::var("B")
        .unwrap_or_else(|_| "1,5,8,16,32,64,512,2048".into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    let mut rng = Lcg(0xC0FFEE);
    let bb = if ty == GgmlType::MXFP4 { 17 } else { 34 };
    let up_bytes = ef * (ei / 32) * bb;
    let dn_bytes = ei * (ef / 32) * bb;
    println!(
        "moe_bench gpu {ordinal} ei {ei} ef {ef} {ty:?} local {local}/{n_exp} top_k {top_k}: {:.2} MB/expert",
        (up_bytes + dn_bytes) as f64 / 1e6
    );
    // One allocation per tensor; distinct random bytes per expert.
    let mut up_dev = Vec::new();
    let mut dn_dev = Vec::new();
    for _ in 0..local {
        up_dev.push(s.clone_htod(&rand_weights(&mut rng, ef, ei, ty))?);
        dn_dev.push(s.clone_htod(&rand_weights(&mut rng, ei, ef, ty))?);
    }
    let ptrs = |v: &Vec<CudaSlice<u8>>| -> Vec<u64> {
        v.iter()
            .map(|b| {
                let (p, _g) = cudarc::driver::DevicePtr::device_ptr(b, &s);
                p
            })
            .collect()
    };
    let up_ptrs = s.clone_htod(&ptrs(&up_dev))?;
    let dn_ptrs = s.clone_htod(&ptrs(&dn_dev))?;
    let maxb = *bs.iter().max().unwrap_or(&1);
    let mut exp_counts = s.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?;
    let mut exp_pairs = s.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize * 64)?;
    let mut active = s.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?;
    let mut n_active = s.alloc_zeros::<u32>(1)?;
    let gemv_pairs = maxb.min(64) * top_k;
    let mut inter = s.alloc_zeros::<f32>(gemv_pairs * ef)?;
    let mut inter_act = s.alloc_zeros::<u8>(gemv_pairs * ef / 32 * 40)?;
    let mut z_act = s.alloc_zeros::<u8>(maxb * ei / 32 * 40)?;
    let shape = MoeShape {
        exp_start: 0,
        exp_cnt: local as u32,
        n_exp_total: n_exp as u32,
        top_k: top_k as u32,
        n_in: ei as u32,
        n_ff: ef as u32,
        up_ty: ty,
        gate_ty: ty,
        down_ty: ty,
        act_kind: 2,
        clamp,
    };

    for &b in &bs {
        // Routing: `top_k` distinct experts out of 512 per token, positive weights.
        let mut ids = Vec::with_capacity(b * top_k);
        let mut ws = Vec::with_capacity(b * top_k);
        for _ in 0..b {
            let mut picked: Vec<u32> = Vec::new();
            while picked.len() < top_k {
                let e = rng.next() % n_exp as u32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            ids.extend_from_slice(&picked);
            ws.extend((0..top_k).map(|_| 0.1 + 0.3 * rng.f().abs()));
        }
        let mut act_set = std::collections::BTreeSet::new();
        let mut local_pairs = 0usize;
        for &e in &ids {
            if (e as usize) < local {
                act_set.insert(e);
                local_pairs += 1;
            }
        }
        let bytes = act_set.len() as f64 * (up_bytes + dn_bytes) as f64;
        let ids_dev = s.clone_htod(&ids)?;
        let w_dev = s.clone_htod(&ws)?;
        let z: Vec<f32> = (0..b * ei).map(|_| rng.f()).collect();
        let z_dev = s.clone_htod(&z)?;
        let mut out = s.alloc_zeros::<f32>(b * ei)?;
        let m = b as u32;
        let n_pairs = (b * top_k) as u32;
        let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
            f()?;
            s.synchronize()?;
            let iters = if b >= 512 { 10 } else { 50 };
            let t0 = Instant::now();
            for _ in 0..iters {
                f()?;
            }
            s.synchronize()?;
            Ok(t0.elapsed().as_secs_f64() * 1e3 / iters as f64)
        };
        let mut results: Vec<(&str, f64, Vec<f32>)> = Vec::new();
        let zero = |o: &mut CudaSlice<f32>| -> Result<()> {
            s.memset_zeros(o)?;
            Ok(())
        };
        if b <= 64 {
            // Legacy per-pair "sharded" kernels (the t_n == 1 path).
            let mut run = || -> Result<()> {
                zero(&mut out)?;
                k.quantize_act_q8(&mut z_act, &z_dev, (b * ei / 32) as u32)?;
                k.moe_sharded_up_act(
                    &mut inter,
                    &z_dev,
                    Some(&z_act),
                    &up_ptrs,
                    None,
                    &ids_dev,
                    0,
                    local as u32,
                    m,
                    top_k as u32,
                    ei as u32,
                    ef as u32,
                    ty,
                    ty,
                    2,
                    clamp,
                )?;
                k.moe_quantize_inter_q8(&mut inter_act, &inter, &ids_dev, 0, local as u32, n_pairs, ef as u32)?;
                k.moe_sharded_down_accum(
                    &mut out,
                    &inter,
                    Some(&inter_act),
                    &dn_ptrs,
                    &ids_dev,
                    &w_dev,
                    0,
                    local as u32,
                    m,
                    top_k as u32,
                    ef as u32,
                    ei as u32,
                    ty,
                )
            };
            let t = time(&mut run)?;
            run()?;
            results.push(("sharded", t, s.clone_dtoh(&out)?));
            // Existing grouped dp4a GEMV (active list), the 2..=64-token path.
            let mut run = || -> Result<()> {
                zero(&mut out)?;
                k.quantize_act_q8(&mut z_act, &z_dev, (b * ei / 32) as u32)?;
                k.nc_moe_group_active(
                    &mut exp_counts,
                    &mut exp_pairs,
                    &mut active,
                    &mut n_active,
                    &ids_dev,
                    n_pairs,
                    0,
                    local as u32,
                )?;
                let rows = Some((&active, &n_active, n_pairs.max(1)));
                k.moe_grouped_up_act(
                    &mut inter,
                    &z_act,
                    &up_ptrs,
                    None,
                    &exp_counts,
                    &exp_pairs,
                    local as u32,
                    top_k as u32,
                    ei as u32,
                    ef as u32,
                    ty,
                    ty,
                    2,
                    clamp,
                    rows,
                )?;
                k.moe_quantize_inter_q8(&mut inter_act, &inter, &ids_dev, 0, local as u32, n_pairs, ef as u32)?;
                k.moe_grouped_down_accum(
                    &mut out,
                    &inter_act,
                    &dn_ptrs,
                    &exp_counts,
                    &exp_pairs,
                    &w_dev,
                    local as u32,
                    top_k as u32,
                    ef as u32,
                    ei as u32,
                    ty,
                    rows,
                )
            };
            let t = time(&mut run)?;
            run()?;
            results.push(("grouped", t, s.clone_dtoh(&out)?));
        }
        if k.moe_w8a8_supports(&[ty, ty, ty], ei, ef, local) && b >= 2 {
            let mut run = || -> Result<()> {
                zero(&mut out)?;
                k.moe_prefill_w8a8(
                    &mut out,
                    &z_dev,
                    &ids_dev,
                    &w_dev,
                    &up_ptrs,
                    None,
                    &dn_ptrs,
                    0,
                    local as u32,
                    b,
                    top_k,
                    ei,
                    ef,
                    (ty, ty, ty),
                    2,
                    clamp,
                )
            };
            let t = time(&mut run)?;
            run()?;
            results.push(("w8a8", t, s.clone_dtoh(&out)?));
        }
        // New: grouped prep + up + down (moe.rs), `t_n <= 64`.
        if b <= tllm_cuda::moe::MAX_TOKENS {
            let mut run = || -> Result<()> {
                zero(&mut out)?;
                let bufs = MoeBufs {
                    z_act: &mut z_act,
                    exp_counts: &mut exp_counts,
                    exp_pairs: &mut exp_pairs,
                    active: &mut active,
                    n_active: &mut n_active,
                    inter_act: &mut inter_act,
                };
                gm.forward_stages(&s, &mut out, &z_dev, &ids_dev, &w_dev, &up_ptrs, None, &dn_ptrs, &shape, b, bufs, stages)
            };
            let t = time(&mut run)?;
            run()?;
            results.push(("new", t, s.clone_dtoh(&out)?));
        }

        let base = &results[0].2;
        let mag = base.iter().fold(0f32, |a, v| a.max(v.abs()));
        let mut line = format!(
            "B={b:<5} pairs {local_pairs:<5} active {:<3} {:7.1} MB |",
            act_set.len(),
            bytes / 1e6
        );
        for (name, t, o) in &results {
            let diff = o.iter().zip(base).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max);
            line += &format!(" {name} {t:7.3} ms {:6.0} GB/s d {:.1e} |", bytes / t / 1e6, diff / mag.max(1e-20));
        }
        println!("{line} mag {mag:.2e}");
    }
    Ok(())
}
