//! Paged decode attention: GQA-packed kernel vs the legacy per-q-head kernel — correctness and
//! speed over batch sizes / context lengths / head dims.
//!   attn_decode_bench          (TLLM_GPU=<ordinal>, default 0)
//!   B=1,8,32,64  CTX=256,2048,16384  KV=fp8|bf16|f16

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::ptx::Kernels;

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

fn main() -> Result<()> {
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let list = |name: &str, def: &str| -> Vec<u32> {
        std::env::var(name).unwrap_or_else(|_| def.into()).split(',').filter_map(|v| v.parse().ok()).collect()
    };
    let bs_list = list("B", "1,8,32,64");
    let ctx_list = list("CTX", "256,2048,16384");
    let kv_dtype: u32 = match std::env::var("KV").as_deref() {
        Ok("f16") => 0,
        Ok("bf16") => 1,
        _ => 2,
    };
    let bpe = if kv_dtype == 2 { 1usize } else { 2 };
    // (label, n_q, n_kv, head_dim, window, softcap)
    let shapes = [
        ("gemma-swa", 8u32, 2u32, 256u32, 512u32, 0.0f32),
        ("gemma-glob", 8, 2, 512, 0, 0.0),
        ("glimmer-tp4", 8, 1, 128, 0, 0.0),
        ("nemo-128", 32, 2, 128, 0, 0.0),
    ];
    let block_size = 16u32;
    let mut rng = Lcg(42);
    println!("decode attention bench gpu {ordinal} kv_dtype {kv_dtype}");
    for &(label, nq, nkv, hd, window, softcap) in &shapes {
        for &b in &bs_list {
            for &cl in &ctx_list {
                let blocks_per_seq = cl.div_ceil(block_size);
                let n_blocks = (b * blocks_per_seq) as usize;
                let kv_dim = (nkv * hd) as usize;
                let pool_bytes = n_blocks * block_size as usize * kv_dim * bpe;
                if pool_bytes > 3_000_000_000 {
                    continue;
                }
                // Random but valid KV bytes (FP8: avoid NaN encodings 0x7f / 0xff).
                let mut kb = vec![0u8; pool_bytes];
                let mut vb = vec![0u8; pool_bytes];
                for x in kb.iter_mut().chain(vb.iter_mut()) {
                    let r = rng.next();
                    *x = if kv_dtype == 2 {
                        let e = (r % 0x60) as u8 + 0x08; // moderate magnitudes
                        e | (((r >> 8) & 1) as u8) << 7
                    } else {
                        (r & 0xff) as u8
                    };
                }
                if kv_dtype != 2 {
                    // Make every 16-bit element a sane f16/bf16 value in [-2, 2].
                    for (i, ch) in
                        kb.as_chunks_mut::<2>().0.iter_mut().chain(vb.as_chunks_mut::<2>().0.iter_mut()).enumerate()
                    {
                        let v = ((i as u32).wrapping_mul(2654435761) >> 20) as f32 / 4096.0 * 4.0 - 2.0;
                        let bits = if kv_dtype == 1 { (v.to_bits() >> 16) as u16 } else { half(v) };
                        ch.copy_from_slice(&bits.to_le_bytes());
                    }
                }
                let k_pool = s.clone_htod(&kb)?;
                let v_pool = s.clone_htod(&vb)?;
                // Shuffled block tables.
                let mut bt: Vec<u32> = (0..n_blocks as u32).collect();
                for i in (1..bt.len()).rev() {
                    let j = rng.next() as usize % (i + 1);
                    bt.swap(i, j);
                }
                let bt_dev = s.clone_htod(&bt)?;
                // Ragged sequence lengths near `cl`.
                let lens: Vec<u32> = (0..b).map(|i| cl - (i * 7) % (cl / 4).max(1)).collect();
                let lens_dev = s.clone_htod(&lens)?;
                let qv: Vec<f32> = (0..(b * nq * hd) as usize).map(|_| rng.f()).collect();
                let q_dev = s.clone_htod(&qv)?;
                let mut out_new = s.alloc_zeros::<f32>(qv.len())?;
                let mut out_old = s.alloc_zeros::<f32>(qv.len())?;
                let scale = 1.0 / (hd as f32).sqrt();
                let run = |out: &mut cudarc::driver::CudaSlice<f32>| -> Result<()> {
                    k.paged_attn_decode(
                        out,
                        &q_dev,
                        &k_pool,
                        &v_pool,
                        &bt_dev,
                        &lens_dev,
                        b,
                        blocks_per_seq,
                        block_size,
                        nq,
                        nkv,
                        hd,
                        scale,
                        window,
                        softcap,
                        kv_dtype,
                    )
                };
                let time = |out: &mut cudarc::driver::CudaSlice<f32>| -> Result<f64> {
                    run(out)?;
                    s.synchronize()?;
                    let iters = 20;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        run(out)?;
                    }
                    s.synchronize()?;
                    Ok(t0.elapsed().as_secs_f64() * 1e3 / iters as f64)
                };
                std::env::remove_var("TLLM_DECODE_ATTN");
                let t_new = time(&mut out_new)?;
                std::env::set_var("TLLM_DECODE_ATTN", "legacy");
                let t_old = time(&mut out_old)?;
                std::env::remove_var("TLLM_DECODE_ATTN");
                let a = s.clone_dtoh(&out_new)?;
                let o = s.clone_dtoh(&out_old)?;
                let (mut err, mut mag) = (0f32, 0f32);
                for (x, y) in a.iter().zip(o.iter()) {
                    err = err.max((x - y).abs());
                    mag = mag.max(y.abs());
                }
                let eff = lens.iter().map(|&l| if window > 0 { l.min(window) } else { l } as f64).sum::<f64>();
                let kv_gb = eff * kv_dim as f64 * bpe as f64 * 2.0 / 1e9;
                println!(
                    "{label:<12} B={b:<3} ctx={cl:<6} new {t_new:8.4} ms ({:5.0} GB/s) | legacy {t_old:8.4} ms | x{:6.2} | maxdiff {err:.2e} (|ref| {mag:.2e})",
                    kv_gb / (t_new / 1e3),
                    t_old / t_new
                );
            }
        }
    }
    Ok(())
}

fn half(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    let m = ((b & 0x7f_ffff) + 0x1000) >> 13;
    let (exp, m) = if m == 0x400 { (exp + 1, 0) } else { (exp, m) };
    sign | ((exp as u16) << 10) | (m as u16)
}
