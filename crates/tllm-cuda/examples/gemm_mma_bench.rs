//! Compare the bf16 tensor-core GEMM (`gemm_bf16_mma`, `mma.sync`) against the
//! register-blocked FP32-FMA GEMM (`gemm_bf16`) at the embed model's matmul shapes.
//!   gemm_mma_bench [seq]
//! Prints ms/launch and GFLOP/s for each path at the square (1792×1792), FFN-up
//! (1792×4864) and FFN-down (4864×1792) shapes, plus the max relative difference of
//! their outputs (a drift check — the two paths round differently, so they will not be
//! bit-identical, but should agree to a few parts in 100).

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::ptx::Kernels;

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let seq: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(256);

    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    println!("GPU: {}  CC {:?}  mma available: {}", ctx.name()?, ctx.compute_capability()?, k.has_mma());
    if !k.has_mma() {
        println!("no tensor-core GEMM on this GPU (pre-Ampere); nothing to compare.");
        return Ok(());
    }

    // Deterministic pseudo-random inputs on the host so we can check agreement.
    let mkx = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 0.0007).sin() * 0.5).collect() };
    let mkw = |n: usize| -> Vec<u8> {
        (0..n).flat_map(|i| half::bf16::from_f32(((i as f32 * 0.0011).cos()) * 0.4).to_le_bytes()).collect()
    };

    let shapes: [(&str, u32, u32); 3] =
        [("square 1792x1792", 1792, 1792), ("ffn-up 1792x4864", 1792, 4864), ("ffn-dn 4864x1792", 4864, 1792)];

    let time = |iters: u32, mut f: Box<dyn FnMut() -> Result<()> + '_>| -> Result<f64> {
        for _ in 0..5 {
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

    println!(
        "\nseq(m)={seq}\n{:<20} {:>10} {:>10} {:>8} {:>10} {:>10} {:>12}",
        "shape", "reg ms", "mma ms", "speedup", "reg GF/s", "mma GF/s", "max_rel_diff"
    );
    for (name, n_in, n_out) in shapes {
        let x = mkx((seq * n_in) as usize);
        let w = mkw((n_out * n_in) as usize);
        let dx = s.clone_htod(&x)?;
        let dw = s.clone_htod(&w)?;
        let mut dy_reg = s.alloc_zeros::<f32>((seq * n_out) as usize)?;
        let mut dy_mma = s.alloc_zeros::<f32>((seq * n_out) as usize)?;

        let ms_reg = time(30, Box::new(|| k.gemm_bf16(&mut dy_reg, &dw, &dx, seq, n_in, n_out)))?;
        let ms_mma = time(30, Box::new(|| k.gemm_bf16_mma(&mut dy_mma, &dw, &dx, seq, n_in, n_out)))?;
        s.synchronize()?;

        let flop = 2.0 * seq as f64 * n_in as f64 * n_out as f64;
        let gf = |ms: f64| flop / (ms * 1e-3) / 1e9;

        let a = s.clone_dtoh(&dy_reg)?;
        let b = s.clone_dtoh(&dy_mma)?;
        let mut max_rel = 0.0f32;
        for (p, q) in a.iter().zip(b.iter()) {
            let d = (p - q).abs() / (1.0 + p.abs());
            if d > max_rel {
                max_rel = d;
            }
        }
        println!(
            "{name:<20} {ms_reg:>10.4} {ms_mma:>10.4} {:>7.2}x {:>10.1} {:>10.1} {max_rel:>12.2e}",
            ms_reg / ms_mma,
            gf(ms_reg),
            gf(ms_mma)
        );
    }
    Ok(())
}
