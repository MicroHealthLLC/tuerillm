//! Prefill path for IQ weights: time the IQ -> Q8_0 requant kernel and the W8A8 GEMM on a Glimmer FFN shape.
//!   iq_prefill_bench [type] [m]
use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::ptx::Kernels;
use tllm_gguf::GgmlType;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let ty = match args.get(1).map(String::as_str).unwrap_or("iq3_s") {
        "iq3_s" => GgmlType::IQ3S,
        "iq3_xxs" => GgmlType::IQ3XXS,
        "iq2_xxs" => GgmlType::IQ2XXS,
        "iq2_xs" => GgmlType::IQ2XS,
        "iq2_s" => GgmlType::IQ2S,
        "iq1_m" => GgmlType::IQ1M,
        "iq4_xs" => GgmlType::IQ4XS,
        "q5_k" => GgmlType::Q5K,
        o => panic!("type {o}"),
    };
    let m: u32 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(2048);
    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let (n_in, n_out) = (6656usize, 19968usize);
    k.reserve_gemm_pipe(n_in * n_out, m as usize * n_in)?;
    let (blk, blk_b) = ty.block();
    let wbytes = n_in * n_out / blk as usize * blk_b as usize;
    let mut raw = vec![0u8; wbytes + 16];
    let mut st = 1u64;
    for (i, b) in raw.iter_mut().enumerate() {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (st >> 40) as u8;
        if i % 2 == 1 {
            *b &= 0x3b;
        }
    }
    let w = s.clone_htod(&raw)?;
    let x = s.clone_htod(&vec![0.01f32; m as usize * n_in])?;
    let mut y = s.alloc_zeros::<f32>(m as usize * n_out)?;
    assert!(k.gemm_iq_w8a8_ok(ty, m, n_in as u32, n_out as u32), "path not available");
    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        for _ in 0..3 {
            f()?;
        }
        s.synchronize()?;
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            f()?;
        }
        s.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() / 10.0 * 1e3)
    };
    let dq = time(&mut || k.iq_to_q8_scratch(&w, n_in as u32, n_out as u32, ty).map(|_| ()))?;
    let total = time(&mut || k.gemm_iq_w8a8(&mut y, &w, &x, None, m, n_in as u32, n_out as u32, ty))?;
    let flops = 2.0 * m as f64 * n_in as f64 * n_out as f64;
    println!(
        "{ty:?} m={m}: requant {dq:.3} ms ({:.0} GB/s read+write), requant+w8a8 {total:.3} ms ({:.0} TOPS incl. quantize/requant)",
        (wbytes as f64 + (n_in * n_out / 32 * 34) as f64) / dq / 1e6,
        flops / total / 1e9
    );
    Ok(())
}
