//! W8A8 int8 tensor-core GEMM: correctness vs a CPU f64 reference, and speed vs the existing
//! `gemm_gguf` dispatch, across real model shapes and batch sizes.
//!   w8a8_bench                 (TLLM_GPU=<ordinal>, default 0)
//!   M=1,8,32,64,512,2048        batch sizes to sweep
//!   SHAPES=2560x10240,...       n_in x n_out shapes (default: Gemma-E4B + Glimmer TP4 shapes)
//!   TY=q8_0|mxfp4               weight format (default q8_0)

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::ptx::{Kernels, W8A8_TILES};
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

fn f16_bits(v: f32) -> u16 {
    half_from_f32(v)
}

fn half_from_f32(v: f32) -> u16 {
    // Round-to-nearest f32 -> f16 for normal ranges (test scales are well inside).
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    let m = (mant + 0x1000) >> 13;
    let (exp, m) = if m == 0x400 { (exp + 1, 0) } else { (exp, m) };
    sign | ((exp as u16) << 10) | (m as u16)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    if exp == 0 {
        return sign * mant * 2f32.powi(-24);
    }
    sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15)
}

const MXFP4_LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// Build random weights and their exact dequantized f32 values.
fn make_weights(rng: &mut Lcg, n_in: usize, n_out: usize, ty: GgmlType) -> (Vec<u8>, Vec<f32>) {
    let nblk = n_in / 32;
    let mut deq = vec![0f32; n_in * n_out];
    match ty {
        GgmlType::Q8_0 => {
            let mut bytes = vec![0u8; nblk * 34 * n_out];
            for r in 0..n_out {
                for b in 0..nblk {
                    let off = (r * nblk + b) * 34;
                    let h = f16_bits(0.002 + 0.01 * rng.f().abs());
                    bytes[off..off + 2].copy_from_slice(&h.to_le_bytes());
                    let d = f16_to_f32(h);
                    for j in 0..32 {
                        let q = (rng.next() % 255) as i32 - 127;
                        bytes[off + 2 + j] = q as i8 as u8;
                        deq[r * n_in + b * 32 + j] = d * q as f32;
                    }
                }
            }
            (bytes, deq)
        }
        _ => {
            let mut bytes = vec![0u8; nblk * 17 * n_out];
            for r in 0..n_out {
                for b in 0..nblk {
                    let off = (r * nblk + b) * 17;
                    let e = 120 + (rng.next() % 6) as u8;
                    bytes[off] = e;
                    let d = f32::from_bits((e as u32) << 23);
                    for j in 0..16 {
                        let lo = (rng.next() % 16) as u8;
                        let hi = (rng.next() % 16) as u8;
                        bytes[off + 1 + j] = lo | (hi << 4);
                        deq[r * n_in + b * 32 + j] = d * MXFP4_LUT[lo as usize];
                        deq[r * n_in + b * 32 + 16 + j] = d * MXFP4_LUT[hi as usize];
                    }
                }
            }
            (bytes, deq)
        }
    }
}

fn main() -> Result<()> {
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let ty = match std::env::var("TY").as_deref() {
        Ok("mxfp4") => GgmlType::MXFP4,
        _ => GgmlType::Q8_0,
    };
    let ms: Vec<u32> = std::env::var("M")
        .unwrap_or_else(|_| "1,4,8,16,32,64,256,2048".into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    let shapes: Vec<(usize, usize)> = std::env::var("SHAPES")
        .unwrap_or_else(|_| "2560x2048,2560x10240,10240x2560,6656x4992,1248x6656,2560x262144".into())
        .split(',')
        .filter_map(|v| {
            let (a, b) = v.split_once('x')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect();
    let check_rows = 96usize;
    let mut rng = Lcg(0x1234_5678);
    println!("W8A8 bench gpu {ordinal} ty {ty:?} (tiles: {})", W8A8_TILES.len());
    for &(n_in, n_out) in &shapes {
        let (wb, wdeq) = make_weights(&mut rng, n_in, n_out.min(check_rows.max(1)), ty);
        // Full-size weights for timing: replicate the checked rows' bytes.
        let row_bytes = wb.len() / n_out.min(check_rows);
        let mut full = Vec::with_capacity(row_bytes * n_out);
        while full.len() < row_bytes * n_out {
            let take = (row_bytes * n_out - full.len()).min(wb.len());
            full.extend_from_slice(&wb[..take]);
        }
        let w_dev = s.clone_htod(&full)?;
        let wbytes = full.len() as f64;
        for &m in &ms {
            let x: Vec<f32> = (0..m as usize * n_in).map(|_| rng.f()).collect();
            let x_dev = s.clone_htod(&x)?;
            let mut y_new = s.alloc_zeros::<f32>(m as usize * n_out)?;
            let mut y_old = s.alloc_zeros::<f32>(m as usize * n_out)?;
            k.gemm_w8a8(&mut y_new, &w_dev, &x_dev, m, n_in as u32, n_out as u32, ty)?;
            k.gemm_gguf(&mut y_old, &w_dev, &x_dev, None, m, n_in as u32, n_out as u32, ty)?;
            s.synchronize()?;
            let yn = s.clone_dtoh(&y_new)?;
            let yo = s.clone_dtoh(&y_old)?;
            // CPU f64 reference on the first check_rows outputs of up to 8 tokens.
            let (mut err_new, mut err_old, mut ref_mag) = (0f64, 0f64, 0f64);
            for t in 0..(m as usize).min(8) {
                for r in 0..n_out.min(check_rows) {
                    let mut acc = 0f64;
                    for kk in 0..n_in {
                        acc += wdeq[r * n_in + kk] as f64 * x[t * n_in + kk] as f64;
                    }
                    ref_mag = ref_mag.max(acc.abs());
                    err_new = err_new.max((yn[t * n_out + r] as f64 - acc).abs());
                    err_old = err_old.max((yo[t * n_out + r] as f64 - acc).abs());
                }
            }
            let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
                for _ in 0..3 {
                    f()?;
                }
                s.synchronize()?;
                let iters = if m >= 512 { 10 } else { 40 };
                let t0 = Instant::now();
                for _ in 0..iters {
                    f()?;
                }
                s.synchronize()?;
                Ok(t0.elapsed().as_secs_f64() * 1e3 / iters as f64)
            };
            let t_new = time(&mut || k.gemm_w8a8(&mut y_new, &w_dev, &x_dev, m, n_in as u32, n_out as u32, ty))?;
            let t_old = time(&mut || k.gemm_gguf(&mut y_old, &w_dev, &x_dev, None, m, n_in as u32, n_out as u32, ty))?;
            let flops = 2.0 * m as f64 * n_in as f64 * n_out as f64;
            println!(
                "{n_in:>6}x{n_out:<7} m={m:<5} w8a8 {t_new:8.4} ms {:6.0} GB/s {:6.1} TOPS err {:.2e} | old {t_old:8.4} ms {:6.0} GB/s {:6.1} TFLOPS err {:.2e} | ref {:.2e} | x{:.2}",
                wbytes / t_new / 1e6,
                flops / t_new / 1e9,
                err_new,
                wbytes / t_old / 1e6,
                flops / t_old / 1e9,
                err_old,
                ref_mag,
                t_old / t_new
            );
        }
    }
    Ok(())
}
