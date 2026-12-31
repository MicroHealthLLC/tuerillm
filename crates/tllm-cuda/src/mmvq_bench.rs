//! DRAM-bound decode GEMV throughput per GGUF type:
//! `cargo test --release -p tllm-cuda --lib bench_gemv -- --ignored --nocapture`.
//! Weights are sized to ~`TLLM_BENCH_GB` (default 1.0) GB so they cannot sit in L2.
//! `TLLM_BENCH_M` (comma list, default `1,8`) and `TLLM_BENCH_TYPES` (comma list of type names) filter the run.

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_gguf::GgmlType;

use crate::mmvq_tests::random_blocks;
use crate::ptx::Kernels;

#[test]
#[ignore]
fn bench_gemv() -> Result<()> {
    use GgmlType::*;
    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let gb: f64 = std::env::var("TLLM_BENCH_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let n_in = 4096usize;
    let ms: Vec<u32> = std::env::var("TLLM_BENCH_M")
        .ok()
        .map(|v| v.split(',').filter_map(|t| t.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 8]);
    let only = std::env::var("TLLM_BENCH_TYPES").ok();
    let types = [
        Q4_0, Q5_0, Q8_0, MXFP4, Q4K, Q5K, Q6K, Q4_1, Q5_1, IQ4NL, IQ4XS, Q3K, Q2K, TQ1_0, TQ2_0, NVFP4, IQ3S, IQ3XXS,
        IQ2S, IQ2XS, IQ2XXS, IQ1S, IQ1M, Q1_0, Q2_0, FP8E4M3,
    ];
    for ty in types {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|t| t.eq_ignore_ascii_case(ty.name()))) {
            continue;
        }
        let rb = ty.bytes_for(n_in as u64);
        let n_out = ((gb * 1e9) as usize / rb).max(1024) / 8 * 8;
        // Tile one random 64-row slab (the content only needs finite scales, not entropy).
        let slab = if matches!(ty, Q4_0 | Q5_0 | Q8_0 | MXFP4 | Q4K | Q5K | Q6K | FP8E4M3) {
            let mut r = vec![0x21u8; rb * 64];
            if ty != FP8E4M3 {
                for (i, c) in r.chunks_mut(ty.block().1 as usize).enumerate() {
                    c[0] = 0x00;
                    c[1] = 0x2c + (i % 4) as u8;
                    if matches!(ty, Q4K | Q5K) {
                        c[2] = 0;
                        c[3] = 0x2c;
                    }
                    if ty == Q6K {
                        c[208] = 0;
                        c[209] = 0x2c;
                        c[0] = 0x21;
                        c[1] = 0x43;
                    }
                    if ty == MXFP4 {
                        c[0] = 120;
                    }
                }
            }
            r
        } else {
            random_blocks(ty, n_in, 64, 3)
        };
        let mut raw = Vec::with_capacity(rb * n_out);
        while raw.len() < rb * n_out {
            raw.extend_from_slice(&slab[..slab.len().min(rb * n_out - raw.len())]);
        }
        let bytes = raw.len() as f64;
        let w_d = crate::quant::upload_padded(&s, &raw)?;
        drop(raw);
        for &m in &ms {
            let x: Vec<f32> = (0..m as usize * n_in).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
            let x_d = s.clone_htod(&x)?;
            let mut y_d = s.alloc_zeros::<f32>(m as usize * n_out)?;
            let mut act = s.alloc_zeros::<u8>(m as usize * n_in / 32 * 40)?;
            k.quantize_act_q8(&mut act, &x_d, m * (n_in as u32 / 32))?;
            for _ in 0..3 {
                k.gemm_gguf(&mut y_d, &w_d, &x_d, Some(&act), m, n_in as u32, n_out as u32, ty)?;
            }
            s.synchronize()?;
            let iters = 40;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                k.gemm_gguf(&mut y_d, &w_d, &x_d, Some(&act), m, n_in as u32, n_out as u32, ty)?;
            }
            s.synchronize()?;
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            println!(
                "BENCH gemv {:8} m={m} n_out={n_out} weights {:.0} MB: {:.3} ms, {:.0} GB/s",
                ty.name(),
                bytes / 1e6,
                dt * 1e3,
                bytes / dt / 1e9
            );
        }
    }
    Ok(())
}
