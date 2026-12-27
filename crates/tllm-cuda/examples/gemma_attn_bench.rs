//! Gemma decode attention: shared GQA kernel (`Kernels::paged_attn_decode`) vs the FlashInfer-style
//! `gemma::gk::GemmaK::decode_attn`, speed + max error.
//!   TLLM_GPU=5 gemma_attn_bench     B=1,8,32  CTX=512,4096,32768  KV=bf16|fp8

use std::time::Instant;

use anyhow::{Context, Result};
use cudarc::driver::CudaContext;
use tllm_cuda::gemma::gk::GemmaK;
use tllm_cuda::ptx::Kernels;

fn main() -> Result<()> {
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let g = GemmaK::load(&ctx, &s)?.context("gemma_k kernels missing from PTX")?;
    for (n, regs, local, occ) in g.jit_info() {
        println!("{n}: {regs} regs, {local} B local, {occ} CTAs/SM");
    }
    let list = |name: &str, def: &str| -> Vec<u32> {
        std::env::var(name).unwrap_or_else(|_| def.into()).split(',').filter_map(|v| v.parse().ok()).collect()
    };
    let (kv_dtype, bpe) = if std::env::var("KV").as_deref() == Ok("fp8") { (2u32, 1usize) } else { (1, 2) };
    let mut seed = 99u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let bs = 16u32;
    for &(label, nq, nkv, hd, window) in &[("swa", 8u32, 2u32, 256u32, 512u32), ("glob", 8, 2, 512, 0)] {
        for &b in &list("B", "1,8,32") {
            for &cl in &list("CTX", "512,4096,32768") {
                let bps = cl.div_ceil(bs);
                let n_blocks = (b * bps) as usize;
                let pool = n_blocks * bs as usize * (nkv * hd) as usize * bpe;
                if pool > 2_500_000_000 {
                    continue;
                }
                let bytes: Vec<u8> = (0..pool)
                    .map(|i| {
                        if bpe == 1 {
                            (rnd() & 0x77) as u8
                        } else if i % 2 == 1 {
                            0x3f
                        } else {
                            rnd() as u8
                        }
                    })
                    .collect();
                let kp = s.clone_htod(&bytes)?;
                let vp = s.clone_htod(&bytes)?;
                drop(bytes);
                let qh: Vec<f32> = (0..(b * nq * hd) as usize).map(|_| (rnd() % 1000) as f32 * 1e-4).collect();
                let q = s.clone_htod(&qh)?;
                let bt: Vec<u32> = (0..n_blocks as u32).collect();
                let bt = s.clone_htod(&bt)?;
                let sl = s.clone_htod(&vec![cl; b as usize])?;
                let mut o1 = s.alloc_zeros::<f32>((b * nq * hd) as usize)?;
                let mut o2 = s.alloc_zeros::<f32>((b * nq * hd) as usize)?;
                let iters = 50;
                let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
                    for _ in 0..3 {
                        f()?;
                    }
                    s.synchronize()?;
                    let t = Instant::now();
                    for _ in 0..iters {
                        f()?;
                    }
                    s.synchronize()?;
                    Ok(t.elapsed().as_secs_f64() * 1e3 / iters as f64)
                };
                let t_old = time(&mut || {
                    k.paged_attn_decode(
                        &mut o1, &q, &kp, &vp, &bt, &sl, b, bps, bs, nq, nkv, hd, 1.0, window, 0.0, kv_dtype,
                    )
                })?;
                let t_new = time(&mut || {
                    g.decode_attn(&mut o2, &q, &kp, &vp, &bt, &sl, b, bps, bs, nq, nkv, hd, 1.0, window, 0.0, kv_dtype)
                })?;
                let (r, n) = (s.clone_dtoh(&o1)?, s.clone_dtoh(&o2)?);
                let err = r.iter().zip(&n).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
                let eff = if window > 0 { cl.min(window) } else { cl } as f64;
                let gb = 2.0 * eff * b as f64 * (nkv * hd) as f64 * bpe as f64 / 1e9;
                println!(
                    "{label:<5} B={b:<3} ctx={cl:<6} old {t_old:7.4} ms | new {t_new:7.4} ms ({:5.0} GB/s, splits {}) | x{:5.2} | err {err:.2e}",
                    gb / (t_new * 1e-3),
                    g.decode_splits(b, bps * bs, nq, nkv, hd, window),
                    t_old / t_new
                );
            }
        }
    }
    Ok(())
}
