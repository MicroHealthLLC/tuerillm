//! Isolate per-kernel cost at DECODE (m=1), Gemma-4-E2B dims, so we know whether the ~15 ms/step
//! layer time is the Q8 GEMVs (memory-bound) or the many small kernels around them.
//!   decode_kernel_bench            (uses gpu TLLM_GPU, default 0)
//! Prints ms/launch and achieved GB/s for each Q8 GEMV shape, plus the small kernels.

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::ptx::Kernels;

fn main() -> Result<()> {
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();

    let h = 2560u32;
    let nql = 8u32;
    let nkv = 4u32;
    let hd = 256u32;
    let vocab = 262144u32;

    let zeros = |n: u32| -> Result<_> { Ok(s.alloc_zeros::<f32>(n as usize)?) };
    let qbytes = |n_in: u32, n_out: u32| -> Result<_> {
        // Q8_0 row stride = (n_in/32)*34 bytes, n_out rows
        Ok(s.alloc_zeros::<u8>(((n_in / 32) * 34 * n_out) as usize)?)
    };

    let x = zeros(h)?;
    let xbig = zeros(12288)?;
    let mut y = zeros(vocab)?;

    // m=1 Q8 GEMV bandwidth at each real shape.
    let mut gemv = |label: &str, n_in: u32, n_out: u32| -> Result<()> {
        let w = qbytes(n_in, n_out)?;
        let xin = if n_in == 12288 { &xbig } else { &x };
        let bytes = ((n_in / 32) * 34 * n_out) as f64;
        let iters = 40u32;
        for _ in 0..5 {
            k.gemm_q8_0(&mut y, &w, xin, 1, n_in, n_out)?;
        }
        s.synchronize()?;
        let t = Instant::now();
        for _ in 0..iters {
            k.gemm_q8_0(&mut y, &w, xin, 1, n_in, n_out)?;
        }
        s.synchronize()?;
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let gbs = bytes / (ms * 1e-3) / 1e9;
        println!(
            "  gemv {label:<16} n_in={n_in:<6} n_out={n_out:<7} {ms:7.4} ms  {gbs:6.0} GB/s  ({:.1} MB)",
            bytes / 1e6
        );
        Ok(())
    };

    println!("DECODE (m=1) Q8 GEMV bandwidth, gpu {ordinal}:");
    gemv("wq", h, nql * hd)?;
    gemv("wk/wv", h, nkv * hd)?;
    gemv("wo", nql * hd, h)?;
    gemv("gate/up-6k", h, 6144)?;
    gemv("down-6k", 6144, h)?;
    gemv("gate/up-12k", h, 12288)?;
    gemv("down-12k", 12288, h)?;
    gemv("lm_head", h, vocab)?;

    // Batched-decode GEMM: sweep m for the big FFN shape. Weight bytes are constant in m, so GB/s
    // should stay high if the kernel amortizes the weight read across the batch. A cliff at small m
    // is the continuous-batching bottleneck.
    println!("BATCHED GEMM (h->12288) bandwidth vs m:");
    let wffn = qbytes(h, 12288)?;
    let bytes = ((h / 32) * 34 * 12288) as f64;
    for m in [1u32, 2, 4, 8, 16, 32, 64, 128] {
        let xin = zeros(m * h)?;
        let mut yo = zeros(m * 12288)?;
        for _ in 0..5 {
            k.gemm_q8_0(&mut yo, &wffn, &xin, m, h, 12288)?;
        }
        s.synchronize()?;
        let iters = 30u32;
        let t = Instant::now();
        for _ in 0..iters {
            k.gemm_q8_0(&mut yo, &wffn, &xin, m, h, 12288)?;
        }
        s.synchronize()?;
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let gbs = bytes / (ms * 1e-3) / 1e9;
        println!(
            "  m={m:<4} {ms:7.3} ms  {gbs:6.0} GB/s  ({:.1} GFLOP/s)",
            2.0 * m as f64 * h as f64 * 12288.0 / (ms * 1e-3) / 1e9
        );
    }

    // Small per-token kernels.
    let small = |label: &str, iters: u32, mut f: Box<dyn FnMut() -> Result<()> + '_>| -> Result<f64> {
        for _ in 0..5 {
            f()?;
        }
        s.synchronize()?;
        let t = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        s.synchronize()?;
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("  {label:<22} {us:8.2} us");
        Ok(us)
    };
    let mut q = zeros(nql * hd)?;
    let kc = zeros(4096 * nkv * hd)?;
    let vc = zeros(4096 * nkv * hd)?;
    let mut attn = zeros(nql * hd)?;
    let cos = zeros(hd / 2)?;
    let sin = zeros(hd / 2)?;
    let w_ln = zeros(hd)?;
    let mut normed = zeros(h)?;
    let w_h = zeros(h)?;
    println!("small kernels (us/launch):");
    small("rms_norm(h)", 100, Box::new(|| k.rms_norm(&mut normed, &x, &w_h, 1e-5, 1, h)))?;
    small("rms_norm_head(hd)", 100, Box::new(|| k.rms_norm_inplace(&mut q, &w_ln, 1e-5, nql, hd)))?;
    small("rope", 100, Box::new(|| k.rope_neox(&mut q, &cos, &sin, 1, nql, hd)))?;
    small("attn_decode@2048", 60, Box::new(|| k.attn_decode(&mut attn, &q, &kc, &vc, 2047, nql, nkv, hd, 0.062, 0)))?;
    small("add_assign(h)", 100, Box::new(|| k.add_assign(&mut normed, &x, h)))?;
    Ok(())
}
