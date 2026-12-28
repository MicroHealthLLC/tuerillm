//! Speculative-verify GEMMs at Glimmer TP shard shapes: production `Kernels::gemm_gguf`
//! (`gemv_q8_0_v4` for `m <= 16`) vs the multi-row `GlimMmvq` variants, with a bitwise
//! equality check (the verify rows must reproduce the `m = 1` decode bits). Weights rotate
//! through enough copies to exceed L2 (DRAM-bound like the real step); each timing is the MIN
//! over `TRIALS` runs so a shared (production-loaded) GPU still gives usable numbers.
//!
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID TLLM_GPU=3 glimmer_tp_gemm_bench
//!   MS=1,2,4,8,16  TP=4 (shapes per shard; or SHAPES=6656x2304,...)  TRIALS=7

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::glimmer_tp::GlimMmvq;
use tllm_cuda::ptx::Kernels;
use tllm_gguf::GgmlType;

fn main() -> Result<()> {
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let mv = GlimMmvq::load(&ctx)?.ok_or_else(|| anyhow::anyhow!("glim_mmvq kernels not loaded"))?;
    let env = |n: &str, d: &str| std::env::var(n).unwrap_or_else(|_| d.to_string());
    let ms: Vec<u32> = env("MS", "1,2,4,8,16").split(',').filter_map(|v| v.parse().ok()).collect();
    let tp: u32 = env("TP", "4").parse().unwrap_or(4);
    let trials: usize = env("TRIALS", "7").parse().unwrap_or(7);
    // Glimmer: hidden 6656, 32 q heads x 128, 2 kv heads, n_ff 19968, vocab 202048 (52 layers).
    let (h, q, kv, ff, vocab) = (6656u32, 4096u32, 256u32, 19968u32, 202048u32);
    let kv_sh = (kv / tp).max(128);
    let default_shapes =
        format!("{h}x{},{}x{h},{h}x{},{}x{h},{h}x{}", 2 * q / tp + 2 * kv_sh, q / tp, 2 * ff / tp, ff / tp, vocab / tp);
    let shapes: Vec<(u32, u32)> = env("SHAPES", &default_shapes)
        .split(',')
        .filter_map(|v| {
            let (a, b) = v.split_once('x')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect();
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    if std::env::var("DFLASH_ATTN").is_ok_and(|v| v == "1") {
        use cudarc::driver::DevicePtr;
        let (nq, nkv, hd, win) = (32usize, 8usize, 128usize, 2048usize);
        let per = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let max_kv = win + 32;
        let kh: Vec<f32> = (0..max_kv * per).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
        let vh: Vec<f32> = (0..max_kv * per).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
        let kd = s.clone_htod(&kh)?;
        let vd = s.clone_htod(&vh)?;
        let (kp, vp) = {
            let (a, _ga) = kd.device_ptr(&s);
            let (b, _gb) = vd.device_ptr(&s);
            (a, b)
        };
        let k_base_d = s.clone_htod(&[kp])?;
        let v_base_d = s.clone_htod(&[vp])?;
        for &ctx_len in &[300usize, 2048] {
            for &blk in &[2usize, 4, 8, 16] {
                let qh: Vec<f32> = (0..blk * nq * hd).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
                let qd = s.clone_htod(&qh)?;
                let kv_n = ctx_len + blk;
                let starts: Vec<usize> = (0..blk).map(|i| (ctx_len + i).saturating_sub(win - 1)).collect();
                let pos_h: Vec<u32> = starts.iter().map(|&st| (kv_n - 1 - st) as u32).collect();
                let kptrs_h: Vec<u64> = starts.iter().map(|&st| kp + (st * per * 4) as u64).collect();
                let vptrs_h: Vec<u64> = starts.iter().map(|&st| vp + (st * per * 4) as u64).collect();
                let pos_d = s.clone_htod(&pos_h)?;
                let kptrs_d = s.clone_htod(&kptrs_h)?;
                let vptrs_d = s.clone_htod(&vptrs_h)?;
                let mut meta_h = Vec::with_capacity(blk + 1);
                meta_h.push(kv_n as u32);
                for &st in &starts {
                    meta_h.push(st as u32);
                }
                let meta_d = s.clone_htod(&meta_h)?;
                let mut out_ref = s.alloc_zeros::<f32>(blk * nq * hd)?;
                let mut out_new = s.alloc_zeros::<f32>(blk * nq * hd)?;
                let iters = 20usize;
                let mut best_old = f64::MAX;
                let mut best_new = f64::MAX;
                for _ in 0..trials {
                    s.synchronize()?;
                    let t = Instant::now();
                    for _ in 0..iters {
                        k.attn_decode_batched(
                            &mut out_ref,
                            &qd,
                            &kptrs_d,
                            &vptrs_d,
                            &pos_d,
                            blk as u32,
                            nq as u32,
                            nkv as u32,
                            hd as u32,
                            scale,
                            0,
                        )?;
                    }
                    s.synchronize()?;
                    best_old = best_old.min(t.elapsed().as_secs_f64() * 1e3 / iters as f64);

                    let t = Instant::now();
                    for _ in 0..iters {
                        mv.dflash_attn(
                            &s,
                            &mut out_new,
                            &qd,
                            &k_base_d,
                            &v_base_d,
                            &meta_d,
                            blk as u32,
                            nkv as u32,
                            scale,
                        )?;
                    }
                    s.synchronize()?;
                    best_new = best_new.min(t.elapsed().as_secs_f64() * 1e3 / iters as f64);
                }
                let r_h = s.clone_dtoh(&out_ref)?;
                let n_h = s.clone_dtoh(&out_new)?;
                let err = r_h.iter().zip(&n_h).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
                println!(
                    "dflash_attn ctx={ctx_len:<4} blk={blk:<2}: old {best_old:.4} ms (x5={:.2} ms) | new {best_new:.4} ms (x5={:.2} ms) | speedup {:.1}x | err {err:.2e}",
                    best_old * 5.0,
                    best_new * 5.0,
                    best_old / best_new.max(1e-6),
                );
            }
        }
        return Ok(());
    }

    let variants: Vec<usize> = (0..GlimMmvq::NAMES.len()).collect();
    // per m: [prod, best mmvq] summed over the layer shapes (lm head excluded)
    let mut layer_sum: Vec<(u32, f64, f64)> = ms.iter().map(|&m| (m, 0.0, 0.0)).collect();
    for (si, &(n_in, n_out)) in shapes.iter().enumerate() {
        let nblk = (n_in / 32) as usize;
        let wbytes = n_out as usize * nblk * 34;
        let mut host = vec![0u8; wbytes + 16];
        for b in 0..n_out as usize * nblk {
            let p = b * 34;
            let d = half::f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4).to_bits().to_le_bytes();
            host[p] = d[0];
            host[p + 1] = d[1];
            for i in 0..32 {
                host[p + 2 + i] = (rnd() % 255) as u8;
            }
        }
        let copies = (200_000_000 / wbytes).clamp(1, 32);
        let ws: Vec<_> = (0..copies).map(|_| s.clone_htod(&host)).collect::<Result<_, _>>()?;
        for (mi, &m) in ms.iter().enumerate() {
            let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
            let x = s.clone_htod(&xh)?;
            let mut act = s.alloc_zeros::<u8>((m as usize) * nblk * 40)?;
            k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
            let mut y0 = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            let mut y1 = s.alloc_zeros::<f32>((m * n_out) as usize)?;
            let iters = 20usize;
            let time = |f: &mut dyn FnMut(usize) -> Result<()>| -> Result<f64> {
                let mut best = f64::MAX;
                for _ in 0..trials {
                    s.synchronize()?;
                    let t = Instant::now();
                    for i in 0..iters {
                        f(i)?;
                    }
                    s.synchronize()?;
                    best = best.min(t.elapsed().as_secs_f64() * 1e3 / iters as f64);
                }
                Ok(best)
            };
            let t_prod =
                time(&mut |i| k.gemm_gguf(&mut y0, &ws[i % copies], &x, Some(&act), m, n_in, n_out, GgmlType::Q8_0))?;
            k.gemm_gguf(&mut y0, &ws[0], &x, Some(&act), m, n_in, n_out, GgmlType::Q8_0)?;
            // m = 1 reference per row: every verify row must equal its own m = 1 decode.
            let mut row_ref = vec![0f32; (m * n_out) as usize];
            for r in 0..m as usize {
                let a1 = s.clone_htod(&s.clone_dtoh(&act.slice(r * nblk * 40..(r + 1) * nblk * 40))?)?;
                let mut y_r = s.alloc_zeros::<f32>(n_out as usize)?;
                k.gemm_gguf(&mut y_r, &ws[0], &x, Some(&a1), 1, n_in, n_out, GgmlType::Q8_0)?;
                row_ref[r * n_out as usize..(r + 1) * n_out as usize].copy_from_slice(&s.clone_dtoh(&y_r)?);
            }
            let gbs = |ms: f64| wbytes as f64 / (ms * 1e-3) / 1e9;
            let mut line = format!("{n_in:>6}x{n_out:<6} m={m:<2} prod {t_prod:7.4} ms {:4.0} GB/s |", gbs(t_prod));
            let mut best = f64::MAX;
            for &v in &variants {
                if !mv.gemv_variant(&s, v, &mut y1, &ws[0], &act, m, n_in, n_out)? {
                    continue;
                }
                s.synchronize()?;
                let got = s.clone_dtoh(&y1)?;
                let same = got.iter().zip(&row_ref).all(|(a, b)| a.to_bits() == b.to_bits());
                let t =
                    time(&mut |i| mv.gemv_variant(&s, v, &mut y1, &ws[i % copies], &act, m, n_in, n_out).map(|_| ()))?;
                best = best.min(t);
                line += &format!(
                    " {} {t:7.4} ({:4.0}){}",
                    &GlimMmvq::NAMES[v][10..],
                    gbs(t),
                    if same { "" } else { " MISMATCH" }
                );
            }
            for v in 0..GlimMmvq::SK_NAMES.len() {
                if !mv.sk_variant(&s, v, None, &mut y1, &ws[0], &act, m, n_in, n_out)? {
                    continue;
                }
                s.synchronize()?;
                let got = s.clone_dtoh(&y1)?;
                let scale = row_ref.iter().fold(0.0f32, |a, &v| a.max(v.abs())).max(1e-6);
                let err = got.iter().zip(&row_ref).fold(0.0f32, |a, (p, q)| a.max((p - q).abs())) / scale;
                let t = time(&mut |i| {
                    mv.sk_variant(&s, v, None, &mut y1, &ws[i % copies], &act, m, n_in, n_out).map(|_| ())
                })?;
                best = best.min(t);
                line += &format!(
                    " {} {t:7.4} ({:4.0}){}",
                    &GlimMmvq::SK_NAMES[v][8..],
                    gbs(t),
                    if err < 1e-5 { String::new() } else { format!(" ERR {err:.1e}") }
                );
            }
            line += &format!(" [splits {}]", mv.sk_splits(m, n_in, n_out));
            println!("{line}");
            if si + 1 < shapes.len() {
                layer_sum[mi].1 += t_prod;
                layer_sum[mi].2 += best;
            }
        }
    }
    if std::env::var("SHAPES").is_err() {
        println!("per-layer GEMM sum (TP{tp} shard, lm head excluded), x52 layers:");
        for (m, a, b) in layer_sum {
            println!(
                "  m={m:<2} prod {a:.4} ms/layer ({:.2} ms/step) | mmvq best {b:.4} ({:.2} ms/step)",
                a * 52.0,
                b * 52.0
            );
        }
    }
    Ok(())
}
