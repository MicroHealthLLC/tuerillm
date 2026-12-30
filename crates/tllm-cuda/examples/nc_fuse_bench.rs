//! NemoChonk post-all-reduce fusion microbench: per-layer CUDA-graph cost of the hyper-connection
//! write + the readouts that consume it, unfused (`nc_hc_write` + 2x `nc_hc_read_norm`, as at a
//! MoE-shortcut layer boundary) vs the fused `nc_hc_write_read2_norm_f32` (one launch).
//!   nc_fuse_bench            (TLLM_GPU=<ordinal>, H=2688, ROWS=1,4,16, LAYERS=40, HC=3)
use std::time::Instant;

use anyhow::Result;
use cudarc::driver::{sys as cu, CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use tllm_cuda::ptx::{Kernels, NcHcRead, NcHcWrite, KERNELS_PTX};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() -> Result<()> {
    let ord: usize = env("TLLM_GPU", 0);
    let h: usize = env("H", 2688);
    let layers: usize = env("LAYERS", 40);
    let hc: usize = env("HC", 3);
    let rows_list: Vec<usize> =
        std::env::var("ROWS").unwrap_or_else(|_| "1,4,16".into()).split(',').filter_map(|v| v.parse().ok()).collect();
    let ctx = CudaContext::new(ord)?;
    // As the TP backends do: no per-slice event tracking (it would add cross-stream waits).
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
    unsafe { ctx.disable_event_tracking() };
    let mut k = Kernels::load(&ctx)?;
    let s = ctx.new_stream()?;
    k.set_stream(s.clone());
    let module = ctx.load_module(cudarc::nvrtc::Ptx::from_src(KERNELS_PTX))?;
    let fused = module.load_function("nc_hc_write_read2_norm_f32")?;
    let wc = NcHcWrite {
        mask: 0b0100_0010_0001 | 0b0010,
        wmask: 0b111,
        m: [[1.0, 0.1, 0.0, 0.0], [0.0, 0.9, 0.0, 0.0], [0.0, 0.0, 0.8, 0.0], [0.0; 4]],
        w: [1.0, 0.5, 0.25, 0.0],
    };
    let ra = NcHcRead { mask: 0b111, c: [1.0, 0.3, 0.2, 0.0] };
    let rb = NcHcRead { mask: 0b101, c: [0.7, 0.0, 0.4, 0.0] };
    let eps = 1e-5f32;
    for &rows in &rows_list {
        let n = rows * h;
        let mut streams: Vec<_> = (0..hc).map(|_| s.clone_htod(&vec![0.01f32; n])).collect::<Result<_, _>>()?;
        let branch = s.clone_htod(&vec![0.001f32; n])?;
        let w = s.clone_htod(&vec![1.0f32; h])?;
        let mut norm_a = s.alloc_zeros::<f32>(n)?;
        let mut norm_b = s.alloc_zeros::<f32>(n)?;
        let mut read = s.alloc_zeros::<f32>(n)?;
        let ptr = |x: &cudarc::driver::CudaSlice<f32>| x.device_ptr(&s).0;
        let mut time = |use_fused: bool| -> Result<f64> {
            s.begin_capture(cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
            for _ in 0..layers {
                if use_fused {
                    let mut p = [0u64; 4];
                    for (i, st) in streams.iter().enumerate() {
                        p[i] = ptr(st);
                    }
                    for i in hc..4 {
                        p[i] = p[0];
                    }
                    let (nr, d, ns) = (rows as u32, h as u32, hc as u32);
                    let (wa, na, rd, nb) = (ptr(&w), ptr(&norm_a), ptr(&read), ptr(&norm_b));
                    let mut lb = s.launch_builder(&fused);
                    lb.arg(&p[0]).arg(&p[1]).arg(&p[2]).arg(&p[3]).arg(&branch);
                    lb.arg(&nr).arg(&d).arg(&ns).arg(&wc.mask).arg(&wc.wmask);
                    for r in &wc.m {
                        for v in r {
                            lb.arg(v);
                        }
                    }
                    for v in &wc.w {
                        lb.arg(v);
                    }
                    lb.arg(&ra.mask).arg(&ra.c[0]).arg(&ra.c[1]).arg(&ra.c[2]).arg(&ra.c[3]);
                    lb.arg(&wa).arg(&na).arg(&rd);
                    lb.arg(&rb.mask).arg(&rb.c[0]).arg(&rb.c[1]).arg(&rb.c[2]).arg(&rb.c[3]);
                    lb.arg(&wa).arg(&nb).arg(&eps);
                    let bd: u32 = env("BD", 256);
                    let cfg = LaunchConfig { grid_dim: (nr, 1, 1), block_dim: (bd, 1, 1), shared_mem_bytes: 0 };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                    unsafe { lb.launch(cfg) }?;
                } else {
                    k.nc_hc_write(&mut streams, &branch, &wc, n as u32)?;
                    k.nc_hc_read_norm(&mut norm_b, &mut read, &streams, &rb, &w, eps, rows as u32, h as u32)?;
                    k.nc_hc_read_norm(&mut norm_a, &mut read, &streams, &ra, &w, eps, rows as u32, h as u32)?;
                }
            }
            let g = s.end_capture(cu::CUgraphInstantiate_flags(0))?.expect("graph");
            g.upload()?;
            for _ in 0..5 {
                g.launch()?;
            }
            s.synchronize()?;
            let iters = 200;
            let t = Instant::now();
            for _ in 0..iters {
                g.launch()?;
            }
            s.synchronize()?;
            Ok(t.elapsed().as_secs_f64() * 1e6 / iters as f64)
        };
        let unf = time(false)?;
        let fu = time(true)?;
        println!(
            "h {h} rows {rows} hc {hc} x{layers} layers: unfused {unf:.1} us/step, fused {fu:.1} us/step \
             -> saves {:.1} us/step ({:.2} us/layer)",
            unf - fu,
            (unf - fu) / layers as f64
        );
    }
    Ok(())
}
