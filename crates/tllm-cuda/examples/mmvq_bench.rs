//! Bandwidth of the dense decode/verify GEMV (`Kernels::gemm_gguf`, `m = 1..16`) for the Ora quant types on
//! Glimmer-class shapes. Weights rotate through a pool larger than L2 so every launch streams from DRAM.
//!   mmvq_bench [type ...]      (CUDA_VISIBLE_DEVICES picks the GPU)
//! Prints `GB/s` (weight bytes / time) per (type, shape, m); llama.cpp `mmvq` reaches ~85-90% of DRAM peak.

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::ptx::Kernels;
use tllm_gguf::GgmlType;

fn ty_of(n: &str) -> Option<GgmlType> {
    use GgmlType::*;
    Some(match n {
        "iq1_s" => IQ1S,
        "iq1_m" => IQ1M,
        "iq2_xxs" => IQ2XXS,
        "iq2_xs" => IQ2XS,
        "iq2_s" => IQ2S,
        "iq3_xxs" => IQ3XXS,
        "iq3_s" => IQ3S,
        "iq4_xs" => IQ4XS,
        "q2_k" => Q2K,
        "q3_k" => Q3K,
        "q4_k" => Q4K,
        "q5_k" => Q5K,
        "q6_k" => Q6K,
        "q8_0" => Q8_0,
        _ => return None,
    })
}

fn main() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    if std::env::var("BENCH_RESERVE").is_ok_and(|v| v == "1") {
        // enables the IQ -> Q8_0 + W8A8 path, as the server does through `reserve_gemm_pipe`
        k.reserve_gemm_pipe(6656 * 202048, 64 * 6656)?;
    }
    let s = k.stream().clone();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let names: Vec<&str> = if args.is_empty() {
        vec!["iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs", "q4_k", "q5_k", "q6_k", "q8_0"]
    } else {
        args.iter().map(String::as_str).collect()
    };
    let shapes: &[(&str, usize, usize)] = &[
        ("ffn gate/up 6656->19968", 6656, 19968),
        ("ffn down 19968->6656", 19968, 6656),
        ("attn q 6656->4096", 6656, 4096),
        ("attn o 4096->6656", 4096, 6656),
        ("lm_head 6656->202048", 6656, 202048),
    ];
    let ms: &[usize] = &[1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64];
    for n in names {
        let ty = ty_of(n).expect("type");
        let (blk, blk_b) = ty.block();
        println!("== {n}");
        for &(label, n_in, n_out) in shapes {
            let wbytes = n_out * n_in / blk as usize * blk_b as usize;
            let pool = (192usize << 20).div_ceil(wbytes).clamp(2, 8);
            let mut raw = vec![0u8; wbytes + 16];
            let mut st = 0x9e3779b97f4a7c15u64;
            for b in raw.iter_mut() {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (st >> 40) as u8;
            }
            // keep f16 scales finite: clear the top exponent bits of every byte pair start is overkill; use small bytes
            for (i, b) in raw.iter_mut().enumerate() {
                if i % 2 == 1 {
                    *b &= 0x3b;
                }
            }
            let ws: Vec<_> = (0..pool).map(|_| s.clone_htod(&raw)).collect::<Result<_, _>>()?;
            let mut line = format!("  {label:<26}");
            for &m in ms {
                let x = s.clone_htod(&vec![0.01f32; m * n_in])?;
                let mut y = s.alloc_zeros::<f32>(m * n_out)?;
                let mut act = s.alloc_zeros::<u8>(m * (n_in / 32) * 40)?;
                let mut run = |i: usize| -> Result<()> {
                    k.quantize_act_q8(&mut act, &x, (m * n_in / 32) as u32)?;
                    k.gemm_gguf(&mut y, &ws[i % pool], &x, Some(&act), m as u32, n_in as u32, n_out as u32, ty)
                };
                for i in 0..4 {
                    run(i)?;
                }
                s.synchronize()?;
                let iters = 40;
                let t0 = std::time::Instant::now();
                for i in 0..iters {
                    run(i)?;
                }
                s.synchronize()?;
                let dt = t0.elapsed().as_secs_f64() / iters as f64;
                line += &format!(" m{m}:{:6.0}", wbytes as f64 / dt / 1e9);
            }
            println!("{line}  GB/s");
        }
    }
    Ok(())
}
