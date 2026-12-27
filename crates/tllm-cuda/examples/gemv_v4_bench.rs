//! Correctness + bandwidth of the coalesced `Q8_0` GEMV (`gemv_q8_0_v4`, `m <= 8`) against the
//! production paths it replaces (`m = 1` dp4a GEMV, `m = 2..8` W8A8 / dp4a-b8), through the
//! public `gemm_gguf` dispatcher.
//!   gemv_v4_bench        (CUDA_VISIBLE_DEVICES picks the GPU)
//! Correctness: CPU reference over the same `ActQ8` activation quantization; reports max error
//! relative to the row's max |y|. Bandwidth: weight bytes / time (weights dominate traffic).

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaContext;
use half::f16;
use tllm_cuda::ptx::Kernels;
use tllm_gguf::GgmlType;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
    }
}

fn make_q8(n_in: usize, n_out: usize, rng: &mut Lcg) -> Vec<u8> {
    let nblk = n_in / 32;
    let mut w = Vec::with_capacity(n_out * nblk * 34);
    for _ in 0..n_out * nblk {
        let d = 0.002 + 0.01 * (rng.f().abs());
        w.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for _ in 0..32 {
            w.push((rng.next() % 255) as u8 ^ 0x80); // any int8 except -128 bias is fine
        }
    }
    w
}

/// Same math as `quantize_act_q8_f32` (per-32 amax/127, round half away from zero).
fn quant_act(x: &[f32]) -> Vec<(f32, [i8; 32])> {
    x.chunks(32)
        .map(|b| {
            let amax = b.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let d = amax / 127.0;
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let mut q = [0i8; 32];
            for (i, &v) in b.iter().enumerate() {
                let sc = v * id;
                let r = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
                q[i] = r.clamp(-127, 127) as i8;
            }
            (d, q)
        })
        .collect()
}

fn reference(w: &[u8], xq: &[(f32, [i8; 32])], n_in: usize, rows: &[usize]) -> Vec<f32> {
    let nblk = n_in / 32;
    rows.iter()
        .map(|&o| {
            let mut acc = 0.0f32;
            for b in 0..nblk {
                let p = (o * nblk + b) * 34;
                let dw = f16::from_bits(u16::from_le_bytes([w[p], w[p + 1]])).to_f32();
                let (dx, q) = &xq[b];
                let s: i32 = (0..32).map(|i| (w[p + 2 + i] as i8) as i32 * q[i] as i32).sum();
                acc += dw * dx * s as f32;
            }
            acc
        })
        .collect()
}

fn main() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let k_new = Kernels::load(&ctx)?;
    std::env::set_var("TLLM_GEMV_V4", "0");
    let k_old = Kernels::load(&ctx)?;
    let s = k_new.stream().clone();
    let mut rng = Lcg(0x5eed);

    // (label, n_in, n_out): Gemma E4B, Glimmer TP4 shards, Nano-like.
    let shapes: &[(&str, usize, usize)] = &[
        ("gemma lm_head", 2560, 262144),
        ("gemma gate/up", 2560, 10240),
        ("gemma down", 10240, 2560),
        ("gemma wq", 2560, 2048),
        ("glimmer tp4 qkv", 6656, 2560),
        ("glimmer tp4 down", 4480, 6656),
        ("glimmer tp4 gate", 6656, 4480),
    ];
    let mut all_ok = true;
    for &(label, n_in, n_out) in shapes {
        let w_host = make_q8(n_in, n_out, &mut rng);
        let mut w_pad = w_host.clone();
        w_pad.extend_from_slice(&[0u8; 16]);
        let w = s.clone_htod(&w_pad)?;
        let wbytes = w_host.len() as f64;
        for m in [1usize, 2, 4, 8] {
            let x_host: Vec<f32> = (0..m * n_in).map(|_| rng.f()).collect();
            let x = s.clone_htod(&x_host)?;
            let mut y = s.alloc_zeros::<f32>(m * n_out)?;
            // m == 1 production passes a pre-quantized activation; quantize it the same way.
            let mut act = s.alloc_zeros::<u8>(m * (n_in / 32) * 40)?;
            let run = |k: &Kernels,
                       y: &mut cudarc::driver::CudaSlice<f32>,
                       act: &mut cudarc::driver::CudaSlice<u8>|
             -> Result<()> {
                if m == 1 {
                    k.quantize_act_q8(act, &x, (n_in / 32) as u32)?;
                    k.gemm_gguf(y, &w, &x, Some(act), 1, n_in as u32, n_out as u32, GgmlType::Q8_0)
                } else {
                    k.gemm_gguf(y, &w, &x, None, m as u32, n_in as u32, n_out as u32, GgmlType::Q8_0)
                }
            };
            // Correctness (new path) on sampled rows.
            run(&k_new, &mut y, &mut act)?;
            let got = s.clone_dtoh(&y)?;
            let rows: Vec<usize> = (0..64).map(|i| (i * 7919) % n_out).chain([n_out - 1]).collect();
            let mut worst = 0.0f32;
            for r in 0..m {
                let xq = quant_act(&x_host[r * n_in..(r + 1) * n_in]);
                let want = reference(&w_host, &xq, n_in, &rows);
                let scale = want.iter().fold(1e-6f32, |a, &v| a.max(v.abs()));
                for (i, &o) in rows.iter().enumerate() {
                    worst = worst.max((got[r * n_out + o] - want[i]).abs() / scale);
                }
            }
            let ok = worst < 1e-3;
            all_ok &= ok;
            // Timing.
            let time = |k: &Kernels,
                        y: &mut cudarc::driver::CudaSlice<f32>,
                        act: &mut cudarc::driver::CudaSlice<u8>|
             -> Result<f64> {
                for _ in 0..3 {
                    run(k, y, act)?;
                }
                s.synchronize()?;
                let iters = if wbytes > 1e8 { 20 } else { 200 };
                let t = Instant::now();
                for _ in 0..iters {
                    run(k, y, act)?;
                }
                s.synchronize()?;
                Ok(t.elapsed().as_secs_f64() * 1e3 / iters as f64)
            };
            let t_old = time(&k_old, &mut y, &mut act)?;
            let t_new = time(&k_new, &mut y, &mut act)?;
            println!(
                "{label:<18} {n_in:>6}x{n_out:<7} m={m}  old {t_old:7.4} ms {:6.0} GB/s | new {t_new:7.4} ms {:6.0} GB/s | x{:.2}  err {worst:.1e} {}",
                wbytes / t_old / 1e6,
                wbytes / t_new / 1e6,
                t_old / t_new,
                if ok { "ok" } else { "WRONG" }
            );
        }
    }
    println!("{}", if all_ok { "GEMV V4 CORRECT" } else { "GEMV V4 WRONG" });
    Ok(())
}
