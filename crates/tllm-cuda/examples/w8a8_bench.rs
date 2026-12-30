//! W8A8 int8 tensor-core GEMM: correctness vs a CPU f64 reference, and speed of the
//! register-direct tiles (`old`) vs the smem-staged prefill tiles, across model shapes and batch
//! sizes (`*` marks the tile the dispatcher picks). Activations are pre-quantized (not timed).
//!   w8a8_bench                 (TLLM_GPU=<ordinal>, default 0)
//!   M=1,8,32,64,512,2048        batch sizes to sweep
//!   SHAPES=2560x10240,...       n_in x n_out shapes (default: Gemma-E4B + Glimmer TP4 shapes)
//!   TY=q8_0|mxfp4               weight format (default q8_0)

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::ptx::{Kernels, W8A8_TILED, W8A8_TILES};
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

/// Re-JIT the sm_80 PTX with verbose logs: errors if it was rejected, else ptxas resource usage
/// (registers / spills) of the tiled W8A8 kernels.
fn jit_log(ctx: &std::sync::Arc<CudaContext>, filter: &str) -> String {
    use cudarc::driver::sys;
    let _ = ctx.bind_to_thread();
    let mut err = vec![0u8; 1 << 16];
    let mut info = vec![0u8; 1 << 22];
    let src = std::ffi::CString::new(tllm_cuda::ptx::KERNELS_PTX_SM80).unwrap();
    let mut opts = [
        sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER,
        sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        sys::CUjit_option::CU_JIT_INFO_LOG_BUFFER,
        sys::CUjit_option::CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        sys::CUjit_option::CU_JIT_LOG_VERBOSE,
    ];
    let mut vals = [
        err.as_mut_ptr() as *mut std::ffi::c_void,
        err.len() as *mut std::ffi::c_void,
        info.as_mut_ptr() as *mut std::ffi::c_void,
        info.len() as *mut std::ffi::c_void,
        std::ptr::without_provenance_mut::<std::ffi::c_void>(1),
    ];
    let mut module = std::ptr::null_mut();
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
    unsafe {
        sys::cuModuleLoadDataEx(&mut module, src.as_ptr() as *const _, 5, opts.as_mut_ptr(), vals.as_mut_ptr());
    }
    let txt = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(0)]).into_owned();
    let info = txt(&info);
    let mut out = txt(&err);
    let mut keep = false;
    for l in info.lines() {
        if l.contains("Compiling entry function") || l.contains("Function properties for") {
            keep = l.contains(filter);
        }
        if keep {
            out += l;
            out.push('\n');
        }
    }
    out
}

fn main() -> Result<()> {
    let ordinal: usize = std::env::var("TLLM_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    if let Err(e) = ctx.load_module(cudarc::nvrtc::Ptx::from_src(tllm_cuda::ptx::KERNELS_PTX_SM80)) {
        println!("sm_80 PTX failed to JIT: {e}\n{}", jit_log(&ctx, "\u{0}"));
    }
    if std::env::var("JIT_INFO").is_ok() {
        print!("{}", jit_log(&ctx, "gemm_w8a8_tiled"));
    }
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
    for (name, regs, occ) in k.w8a8_tiled_info() {
        println!("{name}: {regs} regs/thread, {occ} CTA/SM");
    }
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
        for &m in &ms {
            let x: Vec<f32> = (0..m as usize * n_in).map(|_| rng.f()).collect();
            let x_dev = s.clone_htod(&x)?;
            let n_blocks = m * (n_in as u32 / 32);
            let mut act = s.alloc_zeros::<u8>(n_blocks as usize * 40)?;
            k.quantize_act_q8(&mut act, &x_dev, n_blocks)?;
            let n_out_u = n_out as u32;
            let n_in_u = n_in as u32;
            // CPU f64 reference: first + last `check_rows` rows × first/middle/last tokens
            // (row r's weights are row r % check_rows of the generated set).
            let mut rows: Vec<usize> = (0..n_out.min(check_rows)).collect();
            rows.extend(n_out.saturating_sub(check_rows).max(check_rows)..n_out);
            let mut toks: Vec<usize> = (0..(m as usize).min(8)).collect();
            toks.extend((m as usize / 2..(m as usize / 2 + 4).min(m as usize)).filter(|t| *t >= 8));
            toks.extend((m as usize).saturating_sub(8).max(m as usize / 2 + 4).max(8)..m as usize);
            let mut refv = Vec::with_capacity(rows.len() * toks.len());
            let mut ref_mag = 0f64;
            for &t in &toks {
                for &r in &rows {
                    let wr = &wdeq[(r % check_rows) * n_in..][..n_in];
                    let acc: f64 = wr.iter().zip(&x[t * n_in..][..n_in]).map(|(a, b)| *a as f64 * *b as f64).sum();
                    ref_mag = ref_mag.max(acc.abs());
                    refv.push(acc);
                }
            }
            let err_of = |y: &[f32]| -> f64 {
                let mut e = 0f64;
                let mut i = 0;
                for &t in &toks {
                    for &r in &rows {
                        e = e.max((y[t * n_out + r] as f64 - refv[i]).abs());
                        i += 1;
                    }
                }
                e
            };
            let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
                for _ in 0..3 {
                    f()?;
                }
                s.synchronize()?;
                let iters = if m >= 512 { 20 } else { 50 };
                let t0 = Instant::now();
                for _ in 0..iters {
                    f()?;
                }
                s.synchronize()?;
                Ok(t0.elapsed().as_secs_f64() * 1e3 / iters as f64)
            };
            let flops = 2.0 * m as f64 * n_in as f64 * n_out as f64;
            // Old register-direct W8A8 tile (the pre-existing large-m path).
            let mut y_old = s.alloc_zeros::<f32>(m as usize * n_out)?;
            let old_tile = k.w8a8_pick_tile(m, n_out_u);
            k.gemm_w8a8_act(&mut y_old, &w_dev, &act, m, n_in_u, n_out_u, ty, old_tile)?;
            let yo = s.clone_dtoh(&y_old)?;
            let t_old = time(&mut || k.gemm_w8a8_act(&mut y_old, &w_dev, &act, m, n_in_u, n_out_u, ty, old_tile))?;
            let pick = k.w8a8_tiled_pick(m, n_in_u, n_out_u);
            let mut line = format!(
                "{n_in:>6}x{n_out:<7} m={m:<5} {}old[{}] {t_old:7.3} ms {:6.1} TOPS err {:.2e}",
                if pick.is_none() { "*" } else { "" },
                W8A8_TILES[old_tile].name.trim_start_matches("gemm_w8a8_"),
                flops / t_old / 1e9,
                err_of(&yo)
            );
            if k.has_w8a8_tiled() && n_in % 64 == 0 {
                for (ti, t) in W8A8_TILED.iter().enumerate() {
                    let mut y_new = s.alloc_zeros::<f32>(m as usize * n_out)?;
                    k.gemm_w8a8_tiled_act(&mut y_new, &w_dev, &act, m, n_in_u, n_out_u, ty, ti)?;
                    let yn = s.clone_dtoh(&y_new)?;
                    let diff = yn.iter().zip(&yo).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    let t_new =
                        time(&mut || k.gemm_w8a8_tiled_act(&mut y_new, &w_dev, &act, m, n_in_u, n_out_u, ty, ti))?;
                    line += &format!(
                        " | {}{} {t_new:7.3} ms {:6.1} TOPS err {:.2e} dOld {diff:.1e} x{:.2}",
                        if pick == Some(ti) { "*" } else { "" },
                        t.name.trim_start_matches("gemm_w8a8_tiled_"),
                        flops / t_new / 1e9,
                        err_of(&yn),
                        t_old / t_new
                    );
                }
            }
            println!("{line} | ref {ref_mag:.2e}");
        }
    }
    Ok(())
}
