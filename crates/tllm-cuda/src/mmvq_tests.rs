//! GPU-vs-CPU-dequant tests for the native `mmvq` decode GEMV kernels (every type with a kernel in
//! `tllm-kernels/src/kernels/mmvq.rs`). Each test builds random block data with finite scales,
//! dequantizes it on the CPU with `tllm_core::ops` and compares `Kernels::gemm_gguf` (which routes
//! `m <= 8` to `mmvq`) against `dequant(W) . dequant_act(quant_act(x))` computed in f64.
//! Skips (passes) on hosts without an NVIDIA driver.

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_core::ops;
use tllm_gguf::GgmlType;

use crate::ptx::Kernels;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

/// Byte offsets of every f16 scale field per type (patched to small finite values).
fn f16_fields(ty: GgmlType) -> &'static [usize] {
    use GgmlType::*;
    match ty {
        Q2K => &[80, 82],
        Q3K => &[108],
        Q4_1 | Q5_1 => &[0, 2],
        TQ1_0 => &[52],
        TQ2_0 => &[64],
        IQ1M | NVFP4 => &[],
        Q4K | Q5K => &[0, 2],
        Q6K => &[208],
        _ => &[0],
    }
}

pub(crate) fn random_blocks(ty: GgmlType, n_in: usize, n_out: usize, seed: u64) -> Vec<u8> {
    let (blk, blk_b) = ty.block();
    let (blk, blk_b) = (blk as usize, blk_b as usize);
    let mut rng = Lcg(seed);
    let mut raw: Vec<u8> = (0..n_out * (n_in / blk) * blk_b).map(|_| (rng.next() >> 3) as u8).collect();
    if ty == GgmlType::FP8E4M3 {
        for b in raw.iter_mut() {
            *b &= 0xbf; // keep e4m3 finite (0x7f / 0xff are NaN)
        }
        return raw;
    }
    for b in raw.chunks_mut(blk_b) {
        for &o in f16_fields(ty) {
            let v = half::f16::from_f32(0.004 + (rng.next() % 100) as f32 * 1e-4);
            b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        match ty {
            GgmlType::NVFP4 => {
                for s in b[..4].iter_mut() {
                    *s = 0x20 + (*s % 0x30); // finite UE4M3 scales
                }
            }
            GgmlType::IQ1M => {
                // f16 super-scale is scattered over the top nibbles of the 4 u16 sub-scale words.
                let h = half::f16::from_f32(0.01 + (rng.next() % 50) as f32 * 1e-4).to_bits();
                for i in 0..4 {
                    let off = 48 + 2 * i;
                    let w = u16::from_le_bytes([b[off], b[off + 1]]);
                    let w = (w & 0x0fff) | (((h >> (4 * i)) & 0xf) << 12);
                    b[off..off + 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            _ => {}
        }
    }
    raw
}

/// CPU emulation of `quantize_act_q8_f32` followed by dequantization.
fn act_roundtrip(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (xb, ob) in x.chunks(32).zip(out.chunks_mut(32)) {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for (v, o) in xb.iter().zip(ob.iter_mut()) {
            let sc = v * id;
            let q = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 }.clamp(-127, 127);
            *o = q as f32 * d;
        }
    }
    out
}

/// Run `gemm_gguf` for `ty` at several `m` and compare with the f64 CPU reference.
/// `tol` is the allowed rms error relative to the rms of the reference output.
fn check_type(ty: GgmlType, tol: f64) -> Result<()> {
    check_type_with(ty, tol, true, true)
}

/// `via_mmvq`: assert the type is routed to `mmvq`. `act_q`: the kernel consumes int8-quantized activations
/// (passed as `x_act`); otherwise it reads f32 activations and the reference uses them unrounded.
fn check_type_with(ty: GgmlType, tol: f64, via_mmvq: bool, act_q: bool) -> Result<()> {
    if !crate::driver_present() {
        eprintln!("skip mmvq {ty:?}: no NVIDIA driver on this host");
        return Ok(());
    }
    crate::ptx::MMVQ_LEGACY_FORCE.store(true, std::sync::atomic::Ordering::Relaxed);
    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    for &(n_in, n_out) in &[(1024usize, 70usize), (2304, 33)] {
        if via_mmvq {
            assert!(k.mmvq_supports(ty, n_in as u32), "{ty:?}: no native mmvq kernel for n_in {n_in}");
        }
        let raw = random_blocks(ty, n_in, n_out, 0x5eed + ty as u64);
        let rb = ty.bytes_for(n_in as u64);
        let mut wdq = vec![0f32; n_in * n_out];
        for r in 0..n_out {
            ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut wdq[r * n_in..(r + 1) * n_in])?;
        }
        assert!(wdq.iter().all(|v| v.is_finite()), "{ty:?}: non-finite reference weights");
        let w_d = crate::quant::upload_padded(&s, &raw)?;
        let mut rng = Lcg(77 + ty as u64);
        let wide = matches!(
            ty,
            GgmlType::IQ1S
                | GgmlType::IQ1M
                | GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ2S
                | GgmlType::IQ3XXS
                | GgmlType::IQ3S
                | GgmlType::IQ4XS
                | GgmlType::Q5K
        );
        let ms: &[usize] = if wide { &[1, 2, 3, 5, 8, 12, 16, 17, 24, 33, 64] } else { &[1, 2, 3, 5, 8, 9, 17, 32] };
        for &m in ms {
            if m > 8 && ty == GgmlType::FP8E4M3 {
                continue; // FP8 GEMV only covers m <= 4; larger m uses the bf16 tensor-core path
            }
            let x: Vec<f32> = (0..m * n_in).map(|_| rng.f()).collect();
            let x_d = s.clone_htod(&x)?;
            let mut y_d = s.alloc_zeros::<f32>(m * n_out)?;
            let mut act = s.alloc_zeros::<u8>(m * n_in / 32 * 40)?;
            k.quantize_act_q8(&mut act, &x_d, (m * (n_in / 32)) as u32)?;
            let x_act = (act_q
                && matches!(
                    ty,
                    GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
                ))
            .then_some(&act);
            k.gemm_gguf(&mut y_d, &w_d, &x_d, x_act, m as u32, n_in as u32, n_out as u32, ty)?;
            let y = s.clone_dtoh(&y_d)?;
            let (mut e2, mut r2) = (0f64, 0f64);
            for c in 0..m {
                let xq = if act_q {
                    act_roundtrip(&x[c * n_in..(c + 1) * n_in])
                } else {
                    x[c * n_in..(c + 1) * n_in].to_vec()
                };
                for o in 0..n_out {
                    let want: f64 =
                        wdq[o * n_in..(o + 1) * n_in].iter().zip(&xq).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let got = y[c * n_out + o] as f64;
                    assert!(got.is_finite(), "{ty:?} m={m}: non-finite output");
                    e2 += (got - want).powi(2);
                    r2 += want * want;
                }
            }
            let rel = (e2 / r2).sqrt();
            eprintln!("mmvq {ty:?} n_in {n_in} n_out {n_out} m {m}: rel rms err {rel:.2e}");
            assert!(rel <= tol, "{ty:?} n_in {n_in} m {m}: rel rms error {rel:.3e} > {tol:.1e}");
        }
    }
    Ok(())
}

macro_rules! mmvq_test {
    ($name:ident, $ty:ident, $tol:expr) => {
        #[test]
        fn $name() -> Result<()> {
            check_type(GgmlType::$ty, $tol)
        }
    };
}

// Exact-integer types: only f32 summation order differs from the f64 reference.
mmvq_test!(mmvq_q4_1, Q4_1, 2e-4);
mmvq_test!(mmvq_q5_1, Q5_1, 2e-4);
mmvq_test!(mmvq_iq4_nl, IQ4NL, 2e-4);
mmvq_test!(mmvq_iq4_xs, IQ4XS, 2e-4);
mmvq_test!(mmvq_q2_k, Q2K, 2e-4);
mmvq_test!(mmvq_q3_k, Q3K, 2e-4);
mmvq_test!(mmvq_tq1_0, TQ1_0, 2e-4);
mmvq_test!(mmvq_tq2_0, TQ2_0, 2e-4);
mmvq_test!(mmvq_nvfp4, NVFP4, 2e-4);
mmvq_test!(mmvq_q1_0, Q1_0, 2e-4);
mmvq_test!(mmvq_q2_0, Q2_0, 2e-4);
mmvq_test!(mmvq_iq1_s, IQ1S, 2e-4);
mmvq_test!(mmvq_iq1_m, IQ1M, 2e-4);
// llama.cpp's IQ2/IQ3 vec_dot folds the (2*scale+1)/8 factor into an integer division, which
// truncates by <1 count per 32-weight sub-block; allow for that (still ~100x below a real bug).
mmvq_test!(mmvq_iq2_xxs, IQ2XXS, 6e-3);
mmvq_test!(mmvq_iq2_xs, IQ2XS, 6e-3);
mmvq_test!(mmvq_iq2_s, IQ2S, 6e-3);
mmvq_test!(mmvq_iq3_xxs, IQ3XXS, 6e-3);
mmvq_test!(mmvq_iq3_s, IQ3S, 6e-3);

// Ports of the older dedicated kernels (now the default route, see `Kernels::mmvq_index`).
mmvq_test!(mmvq_q4_0, Q4_0, 2e-4);
mmvq_test!(mmvq_q5_0, Q5_0, 2e-4);
mmvq_test!(mmvq_q4_k, Q4K, 2e-4);
mmvq_test!(mmvq_q5_k, Q5K, 2e-4);
mmvq_test!(mmvq_q6_k, Q6K, 2e-4);

// Types that keep their older dedicated kernels (Q8_0 dp4a with ActQ8) or read f32 activations (FP8).
#[test]
fn mmvq_q8_0_dedicated_kernel() -> Result<()> {
    check_type_with(GgmlType::Q8_0, 2e-4, false, true)
}

#[test]
fn gemv_fp8_e4m3() -> Result<()> {
    check_type_with(GgmlType::FP8E4M3, 2e-4, false, false)
}
