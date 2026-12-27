//! Small-batch Q8_0 GEMM: production dispatch (`Kernels::gemm_gguf` with a pre-quantized
//! activation: gemv_v4 / W8A8 register-direct / smem-tiled) vs the split-K
//! `gemma::gk::GemmaK::w8a8_sk`, at Gemma-4-E4B shapes. Weights rotate through enough copies to
//! exceed L2, so the numbers are DRAM-bound like the real decode step.
//!   TLLM_GPU=5 gemma_gemm_bench     MS=2,4,8,16,32,64  SHAPES=2560x20480,10240x2560,...

use std::time::Instant;

use anyhow::{Context, Result};
use cudarc::driver::CudaContext;
use tllm_cuda::gemma::gk::GemmaK;
use tllm_cuda::ptx::Kernels;
use tllm_gguf::GgmlType;

fn main() -> Result<()> {
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let g = GemmaK::load(&ctx, &s)?.context("gemma_k kernels missing")?;
    for (n, regs, local, occ) in g.jit_info() {
        println!("{n}: {regs} regs, {local} B local, {occ} CTAs/SM");
    }
    let ms: Vec<u32> = std::env::var("MS")
        .unwrap_or_else(|_| "2,4,8,16,32,64".into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    let shapes: Vec<(u32, u32)> = std::env::var("SHAPES")
        .unwrap_or_else(|_| "2560x20480,10240x2560,2048x2560,2560x3072,2560x262144,256x2560".into())
        .split(',')
        .filter_map(|v| {
            let (a, b) = v.split_once('x')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect();
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    for &(n_in, n_out) in &shapes {
        let nblk = (n_in / 32) as usize;
        let wbytes = n_out as usize * nblk * 34;
        let mut host = vec![0u8; wbytes + 16];
        for b in 0..n_out as usize * nblk {
            let p = b * 34;
            let d = half::f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4).to_bits().to_le_bytes();
            host[p] = d[0];
            host[p + 1] = d[1];
            for i in 0..32 {
                host[p + 2 + i] = (rnd() % 255) as u8;
            }
        }
        let copies = (300_000_000 / wbytes).clamp(1, 32);
        let ws: Vec<_> = (0..copies).map(|_| s.clone_htod(&host)).collect::<Result<_, _>>()?;
        for &m in &ms {
            let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
            let x = s.clone_htod(&xh)?;
            let mut act = s.alloc_zeros::<u8>((m as usize) * nblk * 40)?;
            k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
            let mut y0 = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            let mut y1 = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            let iters = 40usize;
            let mut t_old = 0.0;
            let mut t_new = 0.0;
            for pass in 0..2 {
                s.synchronize()?;
                let t = Instant::now();
                for i in 0..iters {
                    k.gemm_gguf(&mut y0, &ws[i % copies], &x, Some(&act), m, n_in, n_out, GgmlType::Q8_0)?;
                }
                s.synchronize()?;
                t_old = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let t = Instant::now();
                for i in 0..iters {
                    if !g.w8a8_sk(&mut y1, &ws[i % copies], &act, m, n_in, n_out)? {
                        anyhow::bail!("w8a8_sk not applicable");
                    }
                }
                s.synchronize()?;
                t_new = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let _ = pass;
            }
            k.gemm_gguf(&mut y0, &ws[0], &x, Some(&act), m, n_in, n_out, GgmlType::Q8_0)?;
            g.w8a8_sk(&mut y1, &ws[0], &act, m, n_in, n_out)?;
            s.synchronize()?;
            let (a, b) = (s.clone_dtoh(&y0)?, s.clone_dtoh(&y1)?);
            let scale = a.iter().fold(0.0f32, |acc, &v| acc.max(v.abs())).max(1e-6);
            let err = a.iter().zip(&b).fold(0.0f32, |acc, (p, q)| acc.max((p - q).abs())) / scale;
            let gbs = |ms: f64| wbytes as f64 / (ms * 1e-3) / 1e9;
            println!(
                "{n_in:>6}x{n_out:<7} m={m:<3} old {t_old:7.4} ms {:5.0} GB/s | sk {t_new:7.4} ms {:5.0} GB/s (splits {}) | x{:5.2} | rel err {err:.1e}",
                gbs(t_old),
                gbs(t_new),
                g.sk_splits(m, n_in, n_out),
                t_old / t_new
            );
        }
    }
    Ok(())
}
