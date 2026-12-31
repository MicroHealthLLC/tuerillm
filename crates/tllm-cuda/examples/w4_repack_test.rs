//! End-to-end GPU test & repack timing for ALL 9 `TLLM-W4` formats (`IQ2*`, `IQ3*`, `IQ4XS`, `Q4_0`, `Q4K`, `MXFP4`).
//!   w4_repack_test <model.gguf>

use anyhow::{Context, Result};
use cudarc::driver::CudaContext;
use half::f16;
use tllm_core::ops;
use tllm_cuda::w4_marlin::W4MarlinKernels;
use tllm_gguf::{GgmlType, Gguf};

fn main() -> Result<()> {
    let path = std::env::args().nth(1).context("usage: w4_repack_test <model.gguf>")?;
    let ctx = CudaContext::new(0)?;
    let s = ctx.default_stream();
    let w4k = W4MarlinKernels::load(&ctx)?.context("GPU cc < 8.0")?;

    // 1. Verify direct GPU repack + Marlin W4A16 (writing directly into unaligned n_out=70!) on ALL 9 formats.
    for ty in [
        GgmlType::IQ2XXS,
        GgmlType::IQ2XS,
        GgmlType::IQ2S,
        GgmlType::IQ3S,
        GgmlType::IQ3XXS,
        GgmlType::IQ4XS,
        GgmlType::Q4_0,
        GgmlType::Q4K,
        GgmlType::MXFP4,
    ] {
        let (n_in, n_out) = (512usize, 70usize);
        let (blk_e, blk_b) = ty.block();
        let mut st = 0xfeed_0001u64 + ty as u64;
        let mut rng = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u32
        };
        let mut raw = vec![0u8; n_out * (n_in / blk_e as usize) * blk_b as usize];
        for b in raw.chunks_mut(blk_b as usize) {
            for x in b.iter_mut() {
                *x = (rng() >> 3) as u8;
            }
            if ty == GgmlType::MXFP4 {
                b[0] = (120 + (rng() % 8)) as u8;
            } else {
                b[0..2].copy_from_slice(&f16::from_f32(0.01 + (rng() % 50) as f32 * 1e-4).to_le_bytes());
                if ty == GgmlType::Q4K {
                    b[2..4].copy_from_slice(&f16::from_f32(0.005 + (rng() % 20) as f32 * 1e-4).to_le_bytes());
                }
            }
        }
        let rb = ty.bytes_for(n_in as u64);
        let mut wdq = vec![0f32; n_in * n_out];
        for r in 0..n_out {
            ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut wdq[r * n_in..(r + 1) * n_in])?;
        }
        let src_d = tllm_cuda::quant::upload_padded(&s, &raw)?;
        let w = w4k.repack_gguf(&s, &src_d, ty, n_in, n_out)?;
        for &m in &[1usize, 4, 8, 16, 32] {
            let x_f32: Vec<f32> = (0..m * n_in).map(|_| (rng() % 2001) as f32 / 1000.0 - 1.0).collect();
            let x_d = s.clone_htod(&x_f32)?;
            let mut a_d = s.alloc_zeros::<u8>(m * n_in * 2)?;
            w4k.cast_f32_to_f16(&s, &mut a_d, &x_d, m * n_in)?;
            let mut y_d = s.alloc_zeros::<f32>(m * n_out)?;
            let sk = if m == 16 { 1 } else { 4 };
            w4k.gemm_f16(&s, &mut y_d, &a_d, &w, m, sk)?;
            let y = s.clone_dtoh(&y_d)?;
            let (mut e2, mut r2) = (0f64, 0f64);
            for r in 0..m {
                for c in 0..n_out {
                    let want: f64 = (0..n_in).map(|k| x_f32[r * n_in + k] as f64 * wdq[c * n_in + k] as f64).sum();
                    let got = y[r * n_out + c] as f64;
                    e2 += (got - want).powi(2);
                    r2 += want * want;
                }
            }
            let rel = (e2 / r2.max(1e-12)).sqrt();
            assert!(rel < 3e-3, "{ty:?} m={m}: rel rms {rel:.3e}");
        }
        println!("direct GPU repack + Marlin {ty:?} (n_out=70, cast f32->f16): OK");
    }

    // 2. Verify + time direct GPU repack on real GGUF tensors (check 1st tensor of each type + lm_head).
    let g = Gguf::open(&path)?;
    let k_ptx = tllm_cuda::ptx::Kernels::load(&ctx)?;
    let mut checked_types = std::collections::BTreeSet::new();
    let (mut n_t, mut raw_b, mut w4_b, mut ms_tot) = (0usize, 0usize, 0usize, 0.0f64);
    for t in &g.tensors {
        if t.dims.len() != 2 || !(t.name.starts_with("blk.") || t.name == "output.weight") {
            continue;
        }
        if !W4MarlinKernels::supports_direct_repack(t.ty) {
            continue;
        }
        let (n_in, n_out) = (t.dims[0] as usize, t.dims[1] as usize);
        if !n_in.is_multiple_of(32) {
            continue;
        }
        let raw = g.tensor_bytes(t)?;
        let src_d = tllm_cuda::quant::upload_padded(&s, raw)?;
        s.synchronize()?;
        let t0 = std::time::Instant::now();
        let w = w4k.repack_gguf(&s, &src_d, t.ty, n_in, n_out)?;
        s.synchronize()?;
        ms_tot += t0.elapsed().as_secs_f64() * 1e3;
        n_t += 1;
        raw_b += raw.len();
        w4_b += w.byte_len();

        // Check accuracy on real weights for first tensor of each (type, n_in, n_out) or output.weight.
        let key = (format!("{:?}", t.ty), n_in, n_out);
        if checked_types.insert(key) || t.name == "output.weight" {
            let mut st = 0x1234_5678u64 + n_t as u64;
            let mut rng = || {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (st >> 33) as u32
            };
            let rb = t.ty.bytes_for(n_in as u64);
            let check_rows = n_out.min(256);
            let mut wdq = vec![0f32; n_in * check_rows];
            for r in 0..check_rows {
                ops::dequant_gguf_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut wdq[r * n_in..(r + 1) * n_in])?;
            }
            for &m in &[1usize, 4, 16, 144] {
                let x_f32: Vec<f32> = (0..m * n_in).map(|_| (rng() % 2001) as f32 / 1000.0 - 1.0).collect();
                let x_d = s.clone_htod(&x_f32)?;
                let mut act_d = s.alloc_zeros::<u8>((m * n_in / 32) * 40)?;
                k_ptx.quantize_act_q8(&mut act_d, &x_d, (m * n_in / 32) as u32)?;
                let mut a_d = s.alloc_zeros::<u8>(m * n_in * 2)?;
                w4k.cast_actq8_to_f16(&s, &mut a_d, &act_d, (m * n_in) / 32)?;
                let mut y_d = s.alloc_zeros::<f32>(m * n_out)?;
                let sk = W4MarlinKernels::default_split_k(m, n_in, n_out);
                w4k.gemm_f16(&s, &mut y_d, &a_d, &w, m, sk)?;
                let y = s.clone_dtoh(&y_d)?;
                let nan_cnt = y.iter().filter(|v| !v.is_finite()).count();
                let (mut e2, mut r2) = (0f64, 0f64);
                for r in 0..m {
                    for c in 0..check_rows {
                        let want: f64 = (0..n_in).map(|k| x_f32[r * n_in + k] as f64 * wdq[c * n_in + k] as f64).sum();
                        let got = y[r * n_out + c] as f64;
                        e2 += (got - want).powi(2);
                        r2 += want * want;
                    }
                }
                let rel = (e2 / r2.max(1e-12)).sqrt();
                if nan_cnt > 0 || rel > 0.03 {
                    println!(
                        "FAIL real {} ({:?} {}x{}) m={m} sk={sk}: nan={nan_cnt} rel={rel:.4e} y0={:?} wdq0={:?}",
                        t.name,
                        t.ty,
                        n_in,
                        n_out,
                        &y[..4.min(y.len())],
                        &wdq[..4.min(wdq.len())]
                    );
                } else if m == 1 || m == 144 {
                    println!("OK   real {} ({:?} {}x{}) m={m} sk={sk}: rel={rel:.4e}", t.name, t.ty, n_in, n_out);
                }
            }
        }
    }
    println!(
        "repacked {n_t} tensors ({:.1} MB -> {:.1} MB, {:.2}x) on GPU in {:.1} ms",
        raw_b as f64 / 1e6,
        w4_b as f64 / 1e6,
        w4_b as f64 / raw_b.max(1) as f64,
        ms_tot
    );
    Ok(())
}
