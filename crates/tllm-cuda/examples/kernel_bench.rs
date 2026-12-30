//! Isolate per-kernel cost at the embed model's dimensions, so we know where a forward's
//! time actually goes now that the GEMM is register-blocked.
//!   kernel_bench [seq]
//! Prints ms per launch for each kernel type and the per-layer / per-forward roll-up
//! (14 layers: 4 square GEMMs + gate/up/down + 2 rms_norm + 2 rope + attn + pointwise).

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::ptx::Kernels;

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let seq: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(256);
    let (h, inter, nh, hd) = (1792u32, 4864u32, 14u32, 128u32);
    let layers = 14u32;

    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();

    let zeros = |n: u32| -> Result<_> { Ok(s.alloc_zeros::<f32>(n as usize)?) };
    let bytes = |n: u32| -> Result<_> { Ok(s.alloc_zeros::<u8>(n as usize)?) };

    // Buffers.
    let x = zeros(seq * h)?;
    let mut y = zeros(seq * inter)?;
    let w_sq = bytes(h * h * 2)?; // bf16 square weight
    let w_up = bytes(h * inter * 2)?;
    let w_dn = bytes(inter * h * 2)?;
    let mut q = zeros(seq * h)?;
    let kbuf = zeros(seq * h)?;
    let vbuf = zeros(seq * h)?;
    let mut attn = zeros(seq * h)?;
    let cos = zeros(seq * hd / 2)?;
    let sin = zeros(seq * hd / 2)?;
    let w_ln = zeros(h)?;
    let mut normed = zeros(seq * h)?;

    let time = |label: &str, iters: u32, mut f: Box<dyn FnMut() -> Result<()> + '_>| -> Result<f64> {
        for _ in 0..3 {
            f()?;
        }
        s.synchronize()?;
        let t = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        s.synchronize()?;
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("  {label:<22} {ms:8.4} ms");
        Ok(ms)
    };

    println!("seq={seq}, per-launch ms:");
    let g_sq = time("gemm 1792x1792", 30, Box::new(|| k.gemm_bf16(&mut y, &w_sq, &x, seq, h, h)))?;
    let g_up = time("gemm 1792x4864", 30, Box::new(|| k.gemm_bf16(&mut y, &w_up, &x, seq, h, inter)))?;
    let g_dn = time("gemm 4864x1792", 30, Box::new(|| k.gemm_bf16(&mut y, &w_dn, &x, seq, inter, h)))?;
    let rope = time("rope", 50, Box::new(|| k.rope(&mut q, &cos, &sin, seq, nh, hd)))?;
    let attn_t = time("attn_causal", 20, Box::new(|| k.attn_causal(&mut attn, &q, &kbuf, &vbuf, seq, nh, hd, 0.088)))?;
    let rms = time("rms_norm", 50, Box::new(|| k.rms_norm(&mut normed, &x, &w_ln, 1e-5, seq, h)))?;
    let add = time("add_assign", 50, Box::new(|| k.add_assign(&mut q, &x, seq * h)))?;
    let silu = time("silu", 50, Box::new(|| k.silu(&mut y, &x, seq * inter)))?;

    // Per-layer: q,k,v,o square gemms + gate+up (1792x4864) + down (4864x1792)
    //            + 2 rms_norm + 2 rope + attn + 2 add_assign + silu + mul(~silu).
    let per_layer = 4.0 * g_sq + 2.0 * g_up + g_dn + 2.0 * rms + 2.0 * rope + attn_t + 2.0 * add + 2.0 * silu;
    let gemm_share = (4.0 * g_sq + 2.0 * g_up + g_dn) / per_layer * 100.0;
    println!(
        "per-layer ~{:.2} ms (gemm {:.0}%, attn {:.0}%, norm+rope+pointwise {:.0}%)",
        per_layer,
        gemm_share,
        attn_t / per_layer * 100.0,
        (2.0 * rms + 2.0 * rope + 2.0 * add + 2.0 * silu) / per_layer * 100.0,
    );
    println!("x{layers} layers ~{:.1} ms/forward", per_layer * layers as f64);
    Ok(())
}
