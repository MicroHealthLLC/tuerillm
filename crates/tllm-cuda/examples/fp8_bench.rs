//! Self-contained accuracy verifier and roofline benchmark for `tllm_cuda::w4_marlin::Fp8Kernels`.
//!
//! Automatically selects the GPU's compiled PTX path via compute capability:
//! - `sm_89+` (RTX 4090 / 4090D / Hopper+): native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
//! - `sm_80/86` (A5000 / A6000 / A100): exact E4M3FN -> FP16 decode + `mma.sync.aligned.m16n8k16.f32.f16.f16.f32`
//!
//! Zero environment variables required:
//!   cargo run --release -p tllm-cuda --example fp8_bench

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use tllm_core::gpu::{bandwidth_gbs, ComputeCap};
use tllm_core::ops::{e4m3_to_f32_one, f32_to_e4m3_one};
use tllm_cuda::w4_marlin::Fp8Kernels;

const BENCH_SHAPES: &[(usize, usize, &str)] =
    &[(4096, 4096, "attn/proj"), (4096, 1536, "moe/down"), (2048, 4096, "up/gate")];
const BENCH_MS: &[usize] = &[1, 5, 16, 32, 64];

const WARMUP_ITERS: usize = 5;
const TIMED_ITERS: usize = 30;

// Pass/fail tolerances:
// - M == 1 (`matmul_m1`) uses FP32 activations directly, so error vs FP32 ref is pure rounding.
// - M > 1 quantizes activations per-row to E4M3FN (3 mantissa bits, ~2.5% RMS quant error for
//   uniform inputs), so we check BOTH end-to-end error vs FP32 ref and exact kernel parity vs
//   the GPU-quantized E4M3FN activations (which catches repack/MMA/scale/split-K bugs cleanly
//   while allowing Ada `sm_89` FP8 MMA's ~14-bit internal accumulator tolerance).
const TOL_M1_REL_L2: f64 = 1e-4;
const TOL_GEMM_FP32_REL_L2: f64 = 5e-2;
const TOL_GEMM_QUANT_REL_L2: f64 = 5e-3;

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    fn next_f32_sym(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f32) / (1u64 << 31) as f32; // [0, 1)
        (u * 2.0 - 1.0) * scale
    }

    fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f32) / (1u64 << 31) as f32;
        lo + u * (hi - lo)
    }
}

#[derive(Clone, Copy, Debug)]
struct ErrStats {
    max_abs: f64,
    rel_l2: f64,
    non_finite: usize,
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut i = 0usize;
    let n = a.len();
    while i + 4 <= n {
        s0 += a[i] as f64 * b[i] as f64;
        s1 += a[i + 1] as f64 * b[i + 1] as f64;
        s2 += a[i + 2] as f64 * b[i + 2] as f64;
        s3 += a[i + 3] as f64 * b[i + 3] as f64;
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] as f64 * b[i] as f64;
        i += 1;
    }
    s
}

fn cpu_matmul_ref(x: &[f32], w_dq: &[f32], row_scale: Option<&[f32]>, m: usize, k: usize, n_out: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n_out];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        let or = &mut out[r * n_out..(r + 1) * n_out];
        for c in 0..n_out {
            let wr = &w_dq[c * k..(c + 1) * k];
            let mut acc = dot_f64(xr, wr);
            if let Some(rs) = row_scale {
                acc *= rs[c] as f64;
            }
            or[c] = acc as f32;
        }
    }
    out
}

fn err_stats(got: &[f32], want: &[f32]) -> ErrStats {
    debug_assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f64;
    let mut e2 = 0.0f64;
    let mut r2 = 0.0f64;
    let mut non_finite = 0usize;
    for (&g, &w) in got.iter().zip(want.iter()) {
        if !g.is_finite() || !w.is_finite() {
            non_finite += 1;
            continue;
        }
        let d = (g as f64 - w as f64).abs();
        if d > max_abs {
            max_abs = d;
        }
        e2 += d * d;
        r2 += (w as f64) * (w as f64);
    }
    let rel_l2 = if non_finite > 0 { f64::INFINITY } else { (e2 / r2.max(1e-24)).sqrt() };
    ErrStats { max_abs, rel_l2, non_finite }
}

/// Generate finite E4M3FN row-major weights `[n_out, k]`, their exact CPU-dequantized `f32`
/// values, and optional positive per-row scales `[n_out]`.
fn make_weights(k: usize, n_out: usize, seed: u64, with_row_scale: bool) -> (Vec<u8>, Vec<f32>, Option<Vec<f32>>) {
    let mut rng = Lcg(seed);
    let mut w_u8 = vec![0u8; n_out * k];
    let mut w_dq = vec![0.0f32; n_out * k];
    for i in 0..w_u8.len() {
        let q = f32_to_e4m3_one(rng.next_f32_sym(2.0));
        w_u8[i] = q;
        w_dq[i] = e4m3_to_f32_one(q);
    }
    let row_scale = with_row_scale.then(|| (0..n_out).map(|_| rng.next_f32_range(0.02, 0.5)).collect());
    (w_u8, w_dq, row_scale)
}

fn make_activations(m: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..m * k).map(|_| rng.next_f32_sym(1.5)).collect()
}

fn dequant_act_rows(act_u8: &[u8], act_scale: Option<&[f32]>, m: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * k];
    for r in 0..m {
        let sc = act_scale.map_or(1.0f32, |s| s[r]);
        let src = &act_u8[r * k..(r + 1) * k];
        let dst = &mut out[r * k..(r + 1) * k];
        for i in 0..k {
            dst[i] = e4m3_to_f32_one(src[i]) * sc;
        }
    }
    out
}

fn time_us<F: FnMut() -> Result<()>>(s: &Arc<CudaStream>, warmup: usize, iters: usize, mut f: F) -> Result<f64> {
    for _ in 0..warmup {
        f()?;
    }
    let e0 = s.record_event(Some(CU_EVENT_DEFAULT))?;
    for _ in 0..iters {
        f()?;
    }
    let e1 = s.record_event(Some(CU_EVENT_DEFAULT))?;
    e1.synchronize()?;
    let ms = e0.elapsed_ms(&e1)? as f64;
    Ok(ms * 1000.0 / iters as f64)
}

fn repack_weight(
    fp8: &Fp8Kernels,
    s: &Arc<CudaStream>,
    w_u8: &[u8],
    k: usize,
    n_out: usize,
) -> Result<(CudaSlice<u8>, usize)> {
    let src_d = s.clone_htod(w_u8)?;
    let packed = Fp8Kernels::packed_bytes(k, n_out);
    let mut q_d = s.alloc_zeros::<u8>(packed)?;
    let n_pad = fp8.repack_e4m3(s, &mut q_d, &src_d, k, n_out)?;
    Ok((q_d, n_pad))
}

fn verify_edge_cases(fp8: &Fp8Kernels, s: &Arc<CudaStream>) -> Result<usize> {
    let (k, n_out) = (256usize, 70usize); // unaligned N_real (n_pad = 128), k < 1024 (sk = 1 non-atomic)
    let mut failures = 0usize;

    println!("\n=== Edge-case verification (unaligned n_out={n_out}, k={k}, nullable scales) ===");
    for &(with_rs, with_as) in &[(true, true), (false, true), (false, false)] {
        let (w_u8, w_dq, rs_host) =
            make_weights(k, n_out, 0xE000 ^ (with_rs as u64) ^ ((with_as as u64) << 1), with_rs);
        let (q_d, n_pad) = repack_weight(fp8, s, &w_u8, k, n_out)?;
        let rs_d = rs_host.as_deref().map(|rs| s.clone_htod(rs)).transpose()?;

        for &m in &[1usize, 5, 17, 33] {
            if m == 1 && !with_as {
                continue;
            }
            let x_host = make_activations(m, k, 0xA100 + m as u64 * 17);
            let x_d = s.clone_htod(&x_host)?;
            let mut y_d = s.alloc_zeros::<f32>(m * n_out)?;
            let mut act_d = s.alloc_zeros::<u8>(m * k)?;
            let mut asc_d = s.alloc_zeros::<f32>(m)?;

            let (want_ref, err_q, tol, label) = if m == 1 {
                fp8.matmul_m1(s, &mut y_d, &x_d, &q_d, rs_d.as_ref(), k, n_out)?;
                let want = cpu_matmul_ref(&x_host, &w_dq, rs_host.as_deref(), m, k, n_out);
                let got = s.clone_dtoh(&y_d)?;
                let e = err_stats(&got, &want);
                (e, None, TOL_M1_REL_L2, "m1")
            } else if with_as {
                let ran =
                    fp8.try_matmul_f32(s, &mut y_d, &x_d, &q_d, rs_d.as_ref(), &mut act_d, &mut asc_d, m, k, n_out)?;
                if !ran {
                    bail!("Fp8Kernels::try_matmul_f32 returned false for aligned k={k}, n_out={n_out}");
                }
                let got = s.clone_dtoh(&y_d)?;
                let act_h = s.clone_dtoh(&act_d)?;
                let asc_h = s.clone_dtoh(&asc_d)?;
                let x_q = dequant_act_rows(&act_h, Some(&asc_h), m, k);
                let want_fp32 = cpu_matmul_ref(&x_host, &w_dq, rs_host.as_deref(), m, k, n_out);
                let want_q = cpu_matmul_ref(&x_q, &w_dq, rs_host.as_deref(), m, k, n_out);
                (
                    err_stats(&got, &want_fp32),
                    Some(err_stats(&got, &want_q)),
                    TOL_GEMM_FP32_REL_L2,
                    if m <= 16 { "m16" } else { "m32" },
                )
            } else {
                // Direct `matmul_gemm` with `act_scale = None` and `row_scale = None`.
                let act_raw: Vec<u8> = x_host.iter().map(|&v| f32_to_e4m3_one(v)).collect();
                act_d = s.clone_htod(&act_raw)?;
                fp8.matmul_gemm(s, &mut y_d, &act_d, None, &q_d, None, m, k, n_out, 1)?;
                let got = s.clone_dtoh(&y_d)?;
                let x_q = dequant_act_rows(&act_raw, None, m, k);
                let want_q = cpu_matmul_ref(&x_q, &w_dq, None, m, k, n_out);
                let e_q = err_stats(&got, &want_q);
                (e_q, Some(e_q), TOL_GEMM_QUANT_REL_L2, "gemm_noscale")
            };

            let pass_fp32 = want_ref.rel_l2 <= tol && want_ref.non_finite == 0;
            let pass_q = err_q.is_none_or(|e| e.rel_l2 <= TOL_GEMM_QUANT_REL_L2 && e.non_finite == 0);
            let ok = pass_fp32 && pass_q;
            if !ok {
                failures += 1;
            }
            let q_str = err_q.map_or_else(|| "     -".to_string(), |e| format!("{:.2e}", e.rel_l2));
            println!(
                "  {label:<12} M={m:2} n_pad={n_pad:3} rs={} as={}  max={:.3e} rel={:.3e} q_rel={q_str}  {}",
                if with_rs { "on " } else { "off" },
                if with_as { "on " } else { "off" },
                want_ref.max_abs,
                want_ref.rel_l2,
                if ok { "PASS" } else { "FAIL" }
            );
        }
    }
    Ok(failures)
}

fn main() -> Result<()> {
    let ordinal = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize);
    let ctx = CudaContext::new(ordinal).with_context(|| format!("create CUDA context on GPU {ordinal}"))?;
    let name = ctx.name()?;
    let (cc_major, cc_minor) = ctx.compute_capability()?;
    let cc = ComputeCap::new(cc_major as u32, cc_minor as u32);
    let peak_bw = bandwidth_gbs(&name, cc);

    let fp8 = Fp8Kernels::load(&ctx)?
        .context("Fp8Kernels unavailable (requires compute capability >= sm_80 and TLLM_FP8 != 0)")?;
    let path = if fp8.is_native_fp8_mma() { "sm_89 native mma.m16n8k32.e4m3" } else { "sm_86 FP16-MMA E4M3FN dequant" };

    println!("GPU[{ordinal}]: {name} ({cc})  peak_bw={peak_bw:.0} GB/s");
    println!("Kernel path: {path}");
    println!(
        "Thresholds : M=1 rel_l2<={TOL_M1_REL_L2:.0e} | M>1 fp32_rel_l2<={TOL_GEMM_FP32_REL_L2:.0e}, quant_rel_l2<={TOL_GEMM_QUANT_REL_L2:.0e}"
    );
    println!("Timing     : {WARMUP_ITERS} warmup + {TIMED_ITERS} timed CUDA-event iterations per case");

    let s = ctx.default_stream();
    let mut failures = verify_edge_cases(&fp8, &s)?;

    println!(
        "\n{:<18} {:>3} {:>3} {:>10} {:>10} {:>10} {:>6} {:>9} {:>9} {:>9} {:>7}",
        "shape (KxN)", "M", "sk", "max_fp32", "rel_fp32", "rel_q", "status", "gemm_us", "e2e_us", "bw_GB/s", "%peak"
    );
    println!("{}", "-".repeat(108));

    for &(k, n_out, tag) in BENCH_SHAPES {
        let seed_w = 0x5EED_0000u64 ^ ((k as u64) << 16) ^ (n_out as u64);
        let (w_u8, w_dq, rs_host) = make_weights(k, n_out, seed_w, true);
        let rs_ref = rs_host.as_deref().unwrap();
        let (q_d, _n_pad) = repack_weight(&fp8, &s, &w_u8, k, n_out)?;
        let rs_d = s.clone_htod(rs_ref)?;
        let packed_bytes = Fp8Kernels::packed_bytes(k, n_out);

        for &m in BENCH_MS {
            let x_host = make_activations(m, k, seed_w ^ (m as u64 * 0x9E37_79B9));
            let x_d = s.clone_htod(&x_host)?;
            let mut y_d = s.alloc_zeros::<f32>(m * n_out)?;
            let mut act_d = s.alloc_zeros::<u8>(m * k)?;
            let mut asc_d = s.alloc_zeros::<f32>(m)?;
            let sk = if m == 1 { 1 } else { Fp8Kernels::default_split_k(m, k, n_out) };

            // Accuracy pass (untimed).
            let ran = fp8.try_matmul_f32(&s, &mut y_d, &x_d, &q_d, Some(&rs_d), &mut act_d, &mut asc_d, m, k, n_out)?;
            if !ran {
                bail!("Fp8Kernels::try_matmul_f32 returned false for k={k}, n_out={n_out}");
            }
            let got = s.clone_dtoh(&y_d)?;
            let want_fp32 = cpu_matmul_ref(&x_host, &w_dq, Some(rs_ref), m, k, n_out);
            let e_fp32 = err_stats(&got, &want_fp32);

            let (e_q, ok) = if m == 1 {
                (None, e_fp32.rel_l2 <= TOL_M1_REL_L2 && e_fp32.non_finite == 0)
            } else {
                let act_h = s.clone_dtoh(&act_d)?;
                let asc_h = s.clone_dtoh(&asc_d)?;
                let x_q = dequant_act_rows(&act_h, Some(&asc_h), m, k);
                let want_q = cpu_matmul_ref(&x_q, &w_dq, Some(rs_ref), m, k, n_out);
                let eq = err_stats(&got, &want_q);
                let pass = e_fp32.rel_l2 <= TOL_GEMM_FP32_REL_L2
                    && e_fp32.non_finite == 0
                    && eq.rel_l2 <= TOL_GEMM_QUANT_REL_L2
                    && eq.non_finite == 0;
                (Some(eq), pass)
            };
            if !ok {
                failures += 1;
            }

            // Timing pass: kernel-only `matmul_m1` / `matmul_gemm` + end-to-end `try_matmul_f32`.
            let (gemm_us, e2e_us, bytes) = if m == 1 {
                let us = time_us(&s, WARMUP_ITERS, TIMED_ITERS, || {
                    fp8.matmul_m1(&s, &mut y_d, &x_d, &q_d, Some(&rs_d), k, n_out)
                })?;
                let bytes = packed_bytes + n_out * 4 + k * 4 + n_out * 4;
                (us, us, bytes)
            } else {
                fp8.quant_f32_to_fp8(&s, &mut act_d, &mut asc_d, &x_d, m, k)?;
                let g_us = time_us(&s, WARMUP_ITERS, TIMED_ITERS, || {
                    fp8.matmul_gemm(&s, &mut y_d, &act_d, Some(&asc_d), &q_d, Some(&rs_d), m, k, n_out, sk)
                })?;
                let e_us = time_us(&s, WARMUP_ITERS, TIMED_ITERS, || {
                    let _ =
                        fp8.try_matmul_f32(&s, &mut y_d, &x_d, &q_d, Some(&rs_d), &mut act_d, &mut asc_d, m, k, n_out)?;
                    Ok(())
                })?;
                // Minimum compulsory DRAM traffic of `matmul_gemm` (weights + row_scale + fp8 act + act_scale + out).
                let bytes = packed_bytes + n_out * 4 + m * k + m * 4 + m * n_out * 4;
                (g_us, e_us, bytes)
            };
            let bw_gbs = (bytes as f64) / (gemm_us * 1e3);
            let pct_peak = if peak_bw > 0.0 { bw_gbs / peak_bw * 100.0 } else { 0.0 };

            let shape_lbl = format!("{k}x{n_out}");
            let q_str = e_q.map_or_else(|| "-".to_string(), |e| format!("{:.2e}", e.rel_l2));
            println!(
                "{:<18} {:>3} {:>3} {:>10.3e} {:>10.3e} {:>10} {:>6} {:>9.2} {:>9.2} {:>9.1} {:>6.1}%  ({tag})",
                shape_lbl,
                m,
                sk,
                e_fp32.max_abs,
                e_fp32.rel_l2,
                q_str,
                if ok { "PASS" } else { "FAIL" },
                gemm_us,
                e2e_us,
                bw_gbs,
                pct_peak
            );
        }
    }

    if failures > 0 {
        bail!("fp8_bench FAILED: {failures} case(s) exceeded tolerance");
    }
    println!("\nALL CHECKS PASSED");
    Ok(())
}
