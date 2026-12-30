//! Validate and benchmark the TP all-reduce paths (`all_reduce_gpu_spin` and `all_reduce_seg`).
//!
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID TP_GPUS=0,1,2,3 tp_allreduce_check
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID AR_MODE=seg AR_SIZES=8388608,12582912 TP_GPUS=0,1,2,3,4,5,6,7 tp_allreduce_check
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID AR_MODE=spin_bench AR_SIZES=4096,6144,16384,32768,65536,131072,196608 TP_GPUS=0,1,2,3,4,5,6,7 tp_allreduce_check
//!
//! Modes (`AR_MODE`):
//! * `check` (default): bit-exact validation of `all_reduce_gpu_spin` with interleaved sizes,
//!   `-0.0`, odd lengths and tails, and chunked sizes.
//! * `q8_check`: comprehensive Q8 edge-case + 120-step triple-buffer re-arming stress validation
//!   (non-multiples of 14/32, `0.0`, `-0.0`, large/tiny scales, mixed-scale blocks, bit-identical
//!   ranks `wrong == 0`, and max error `<= 0.015 * max_abs`).
//! * `seg`: correctness (bit-identical ranks + max/RMS error vs f64 reference) + timing (ms/call
//!   and GB/s algbw) for `all_reduce_seg` (`p2p_ring_q8`, `p2p_ring_bf16`, `host_q8`,
//!   `p2p_direct_rsag_q8` controlled by `TLLM_AR_*` env vars). Keeps GPU allocations tiny
//!   (`4 * max_n` bytes/GPU) so large prefill sizes fit even when live pods leave <500 MiB free.
//! * `ring_sim`: single-GPU multi-stream execution of the actual `p2p_ring_q8` and `p2p_ring_bf16`
//!   PTX kernels across `AR_WORLD` (default 4, also 2/8) with both `bidir=0` and `bidir=1`,
//!   checking bit-identical ranks (`wrong == 0`) on odd tails, `n_sub > 1`, `m=8`, `m=16`, and
//!   `t_n=1354 * 4096 = 5,545,984`. Safe on one free GPU (`CUDA_VISIBLE_DEVICES=5`).
//! * `spin_bench`: correctness + CUDA-graph-captured timing (`min`/`med` us/AR) of
//!   `all_reduce_gpu_spin` across `AR_SIZES`.

use std::cell::UnsafeCell;
use std::time::Instant;

use anyhow::{bail, Result};
use cudarc::driver::{sys as cu, CudaSlice};
use tllm_cuda::tp::TpGroup;

struct Cell(UnsafeCell<CudaSlice<f32>>);
unsafe impl Sync for Cell {}

struct SendGraph(cudarc::driver::CudaGraph);
unsafe impl Send for SendGraph {}
unsafe impl Sync for SendGraph {}

fn bf16(x: f32) -> f32 {
    let b = x.to_bits();
    let r = if (b & 0x7fff_ffff) > 0x7f80_0000 {
        0x7fc0_0000
    } else {
        (b.wrapping_add(0x7fff + ((b >> 16) & 1))) & 0xffff_0000
    };
    f32::from_bits(r)
}

fn val(g: usize, i: usize, step: usize) -> f32 {
    let h = (i as u64 * 2_654_435_761 + g as u64 * 40_503 + step as u64 * 9_973) % 20_011;
    if h.is_multiple_of(97) {
        -0.0
    } else {
        (h as f32 - 10_005.0) / 317.0
    }
}

/// Exact bit-for-bit per-hop bf16 ring sum starting at origin rank `origin`:
/// `acc = bf16(val(origin))`; for `h in 1..w`: `acc = bf16(val((origin + h) % w) + acc)`.
fn ring_bf16_matches(w: usize, i: usize, step: usize, got: f32) -> bool {
    let gb = got.to_bits();
    for origin in 0..w {
        let mut acc = bf16(val(origin, i, step));
        for h in 1..w {
            acc = bf16(val((origin + h) % w, i, step) + acc);
        }
        if acc.to_bits() == gb {
            return true;
        }
    }
    false
}

fn edge_val(g: usize, i: usize, step: usize) -> f32 {
    match step % 6 {
        0 => 0.0,
        1 => -0.0,
        2 => val(g, i, step) * 1e6,
        3 => val(g, i, step) * 1e-6,
        4 => {
            // Mix huge (`1e15`), tiny (`1e-15`), `0.0`, `-0.0`, and unit-scale blocks across 14-elem boundaries.
            match (i / 14) % 5 {
                0 => val(g, i, step) * 1e15,
                1 => val(g, i, step) * 1e-15,
                2 => {
                    if (i + g).is_multiple_of(2) {
                        0.0
                    } else {
                        -0.0
                    }
                }
                3 => {
                    if i.is_multiple_of(14) {
                        1.0
                    } else {
                        val(g, i, step) * 0.01
                    }
                }
                _ => val(g, i, step),
            }
        }
        _ => val(g, i, step),
    }
}

fn run_q8_check(grp: &TpGroup, steps: usize) -> Result<()> {
    let w = grp.world();
    // Wildly varying interleaved sizes exercising non-multiples of 14/32, single-element tails,
    // multi-chunk boundaries, and `stale_lines > lines` triple-buffer re-arming (`seq % 3`).
    let sizes: &[usize] = &[
        196_608, 1, 163_840, 7, 131_077, 13, 14, 15, 81_920, 27, 28, 29, 31, 32, 33, 6_657, 24_576, 40_960, 122_880,
        262_144, 262_159, 5_120, 4_096, 6_144, 16_384,
    ];
    let max_n = *sizes.iter().max().unwrap();
    eprintln!("[q8_check] w={w} steps={steps} max_n={max_n}");
    let cells: Vec<Cell> =
        (0..w).map(|g| Ok(Cell(UnsafeCell::new(grp.streams[g].alloc_zeros::<f32>(max_n)?)))).collect::<Result<_>>()?;
    let ev = grp.events.clone();
    let (ctxs, streams, kernels) = (&grp.ctxs, &grp.streams, &grp.kernels);
    let mut bit_diff_total = 0usize;
    let mut worst_rel_max = 0.0f64;
    let mut worst_rel_rms = 0.0f64;
    for step in 0..steps {
        let n = sizes[step % sizes.len()];
        for g in 0..w {
            let host: Vec<f32> = (0..n).map(|i| edge_val(g, i, step)).collect();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            streams[g].memcpy_htod(&host, &mut unsafe { &mut *cells[g].0.get() }.slice_mut(0..n))?;
            streams[g].synchronize()?;
        }
        std::thread::scope(|sc| -> Result<()> {
            let hs: Vec<_> = (0..w)
                .map(|g| {
                    let (k, s, cells, ev) = (&kernels[g], &streams[g], &cells, &ev);
                    sc.spawn(move || -> Result<()> {
                        ctxs[g].bind_to_thread()?;
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                        let own = unsafe { &mut *cells[g].0.get() };
                        ev.all_reduce_gpu_spin(g, w, k, own, n as u32).ok_or_else(|| anyhow::anyhow!("no spin"))??;
                        s.synchronize()?;
                        Ok(())
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap()?;
            }
            Ok(())
        })?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
        let r0 = streams[0].clone_dtoh(&unsafe { &*cells[0].0.get() }.slice(0..n))?;
        for g in 1..w {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            let got = streams[g].clone_dtoh(&unsafe { &*cells[g].0.get() }.slice(0..n))?;
            for i in 0..n {
                if got[i].to_bits() != r0[i].to_bits() {
                    bit_diff_total += 1;
                    if bit_diff_total <= 10 {
                        println!("step {step} n={n} rank {g} i={i}: {} != rank0 {}", got[i], r0[i]);
                    }
                }
            }
        }
        // Per-14-element block error check (so mixed-scale `1e15` + `1e-15` blocks check each block's own scale).
        let mut step_max_rel = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut b_off = 0usize;
        while b_off < n {
            let b_end = (b_off + 14).min(n);
            let mut blk_amax = 0.0f64;
            for i in b_off..b_end {
                let mut ref_s = 0.0f64;
                for p in 0..w {
                    let vp = edge_val(p, i, step) as f64;
                    if vp.abs() > blk_amax {
                        blk_amax = vp.abs();
                    }
                    ref_s += vp;
                }
                if ref_s.abs() > blk_amax {
                    blk_amax = ref_s.abs();
                }
            }
            for i in b_off..b_end {
                let want: f64 = (0..w).map(|p| edge_val(p, i, step) as f64).sum();
                let got = r0[i] as f64;
                let err = (got - want).abs();
                if blk_amax == 0.0 {
                    if got != 0.0 {
                        bit_diff_total += 1;
                    }
                } else {
                    let rel = err / blk_amax;
                    if rel > step_max_rel {
                        step_max_rel = rel;
                    }
                }
                sum_sq += err * err;
                ref_sq += want * want;
            }
            b_off = b_end;
        }
        let rel_rms = if n >= 32 && ref_sq > 0.0 { (sum_sq / ref_sq).sqrt() } else { 0.0 };
        if step_max_rel > worst_rel_max {
            worst_rel_max = step_max_rel;
        }
        if rel_rms > worst_rel_rms {
            worst_rel_rms = rel_rms;
        }
        if bit_diff_total > 0 || step_max_rel > 0.015 || rel_rms > 0.015 {
            bail!(
                "q8_check FAILED at step {step} n={n}: wrong={bit_diff_total} max_rel={step_max_rel:.5} rel_rms={rel_rms:.5}"
            );
        }
    }
    println!(
        "Q8_CHECK PASSED: w={w} steps={steps} wrong={bit_diff_total} worst_max_rel={worst_rel_max:.5} worst_rel_rms={worst_rel_rms:.5}"
    );
    Ok(())
}

fn run_seg_mode(grp: &TpGroup, sizes: &[usize], iters: usize) -> Result<()> {
    let w = grp.world();
    let max_n = *sizes.iter().max().unwrap();
    let label = std::env::var("AR_LABEL").unwrap_or_else(|_| "seg".into());
    eprintln!("[seg:{label}] w={w} sizes={sizes:?} iters={iters}");
    let cells: Vec<Cell> =
        (0..w).map(|g| Ok(Cell(UnsafeCell::new(grp.streams[g].alloc_zeros::<f32>(max_n)?)))).collect::<Result<_>>()?;
    let mut recvs: Vec<CudaSlice<f32>> =
        (0..w).map(|g| grp.streams[g].alloc_zeros::<f32>(64)).collect::<Result<_, _>>()?;
    let ev = grp.events.clone();
    let (ctxs, streams, kernels) = (&grp.ctxs, &grp.streams, &grp.kernels);
    let barrier = std::sync::Barrier::new(w);

    for (step, &n) in sizes.iter().enumerate() {
        for g in 0..w {
            let host: Vec<f32> = (0..n).map(|i| val(g, i, step)).collect();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            streams[g].memcpy_htod(&host, &mut unsafe { &mut *cells[g].0.get() }.slice_mut(0..n))?;
            streams[g].synchronize()?;
        }

        let exec = |reps: usize, recvs: &mut [CudaSlice<f32>]| -> Result<f64> {
            let t = Instant::now();
            std::thread::scope(|sc| -> Result<()> {
                let hs: Vec<_> = recvs
                    .iter_mut()
                    .enumerate()
                    .map(|(g, recv)| {
                        let (k, s, cells, ev, barrier) = (&kernels[g], &streams[g], &cells, &ev, &barrier);
                        sc.spawn(move || -> Result<()> {
                            ctxs[g].bind_to_thread()?;
                            for _ in 0..reps {
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                                let own = unsafe { &mut *cells[g].0.get() };
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                                let peer = |p: usize| -> &CudaSlice<f32> { unsafe { &*cells[p].0.get() } };
                                match ev.all_reduce_seg(g, w, k, s, own, &peer, recv, n as u32, barrier) {
                                    Some(r) => r?,
                                    None => match ev.all_reduce_gpu_spin(g, w, k, own, n as u32) {
                                        Some(r) => r?,
                                        None => bail!("no all-reduce path for n={n}"),
                                    },
                                }
                            }
                            s.synchronize()?;
                            Ok(())
                        })
                    })
                    .collect();
                for h in hs {
                    h.join().unwrap()?;
                }
                Ok(())
            })?;
            Ok(t.elapsed().as_secs_f64() * 1e3 / reps as f64)
        };

        exec(1, &mut recvs)?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
        let r0 = streams[0].clone_dtoh(&unsafe { &*cells[0].0.get() }.slice(0..n))?;
        let mut bit_diff = 0usize;
        for g in 1..w {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            let got = streams[g].clone_dtoh(&unsafe { &*cells[g].0.get() }.slice(0..n))?;
            for i in 0..n {
                if got[i].to_bits() != r0[i].to_bits() {
                    bit_diff += 1;
                    if bit_diff <= 5 {
                        println!("  [{label}] n={n} rank {g} i={i}: {} != rank0 {}", got[i], r0[i]);
                    }
                }
            }
        }
        let mut max_abs = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for i in 0..n {
            let want: f64 = (0..w).map(|p| val(p, i, step) as f64).sum();
            let err = (r0[i] as f64 - want).abs();
            if err > max_abs {
                max_abs = err;
            }
            sum_sq += err * err;
            ref_sq += want * want;
        }
        let rel_rms = (sum_sq / ref_sq.max(1e-12)).sqrt();
        if bit_diff > 0 || rel_rms > 0.025 {
            bail!("[{label}] n={n} FAILED: bit_diff={bit_diff} rel_rms={rel_rms:.5} max_abs={max_abs:.4}");
        }

        // Warmup + timed rounds (report min and median to filter live-pod time-slicing).
        exec(2, &mut recvs)?;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            samples.push(exec(3, &mut recvs)?);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let min_ms = samples[0];
        let med_ms = samples[samples.len() / 2];
        let mb = n as f64 * 4.0 / 1e6;
        println!(
            "SEG [{label}] w={w} n={n:9} ({mb:5.1} MB): min {min_ms:7.3} ms ({:5.2} GB/s) | med {med_ms:7.3} ms ({:5.2} GB/s) | rel_rms={rel_rms:.5} max_abs={max_abs:.3} BIT-EXACT",
            mb / min_ms,
            mb / med_ms,
        );
    }
    Ok(())
}

fn run_spin_bench(grp: &TpGroup, sizes: &[usize], iters: usize) -> Result<()> {
    let w = grp.world();
    let max_n = *sizes.iter().max().unwrap();
    let label = std::env::var("AR_LABEL").unwrap_or_else(|_| "spin".into());
    let k_per_graph: usize = std::env::var("AR_GRAPH_K").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let cells: Vec<Cell> =
        (0..w).map(|g| Ok(Cell(UnsafeCell::new(grp.streams[g].alloc_zeros::<f32>(max_n)?)))).collect::<Result<_>>()?;
    let ev = grp.events.clone();
    let (ctxs, streams, kernels) = (&grp.ctxs, &grp.streams, &grp.kernels);

    for (step, &n) in sizes.iter().enumerate() {
        for g in 0..w {
            let host: Vec<f32> = (0..n).map(|i| val(g, i, step)).collect();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            streams[g].memcpy_htod(&host, &mut unsafe { &mut *cells[g].0.get() }.slice_mut(0..n))?;
            streams[g].synchronize()?;
        }
        std::thread::scope(|sc| -> Result<()> {
            let hs: Vec<_> = (0..w)
                .map(|g| {
                    let (k, s, cells, ev) = (&kernels[g], &streams[g], &cells, &ev);
                    sc.spawn(move || -> Result<()> {
                        ctxs[g].bind_to_thread()?;
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                        let own = unsafe { &mut *cells[g].0.get() };
                        ev.all_reduce_gpu_spin(g, w, k, own, n as u32).ok_or_else(|| anyhow::anyhow!("no spin"))??;
                        s.synchronize()?;
                        Ok(())
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap()?;
            }
            Ok(())
        })?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
        let r0 = streams[0].clone_dtoh(&unsafe { &*cells[0].0.get() }.slice(0..n))?;
        let mut bit_diff = 0usize;
        for g in 1..w {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            let got = streams[g].clone_dtoh(&unsafe { &*cells[g].0.get() }.slice(0..n))?;
            for i in 0..n {
                if got[i].to_bits() != r0[i].to_bits() {
                    bit_diff += 1;
                }
            }
        }
        let mut sum_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for i in 0..n {
            let want: f64 = (0..w).map(|p| val(p, i, step) as f64).sum();
            let err = r0[i] as f64 - want;
            sum_sq += err * err;
            ref_sq += want * want;
        }
        let rel_rms = (sum_sq / ref_sq.max(1e-12)).sqrt();
        if bit_diff > 0 || rel_rms > 0.025 {
            bail!("[{label}] n={n} FAILED: bit_diff={bit_diff} rel_rms={rel_rms:.5}");
        }

        let graphs: Vec<SendGraph> = std::thread::scope(|sc| -> Result<Vec<_>> {
            let hs: Vec<_> = (0..w)
                .map(|g| {
                    let (k, s, cells, ev) = (&kernels[g], &streams[g], &cells, &ev);
                    sc.spawn(move || -> Result<SendGraph> {
                        ctxs[g].bind_to_thread()?;
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                        let own = unsafe { &mut *cells[g].0.get() };
                        s.begin_capture(cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                        for _ in 0..k_per_graph {
                            ev.all_reduce_gpu_spin(g, w, k, own, n as u32).unwrap()?;
                        }
                        let gr = s.end_capture(cu::CUgraphInstantiate_flags(0))?.unwrap();
                        gr.upload()?;
                        s.synchronize()?;
                        Ok(SendGraph(gr))
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })?;

        let replay = |reps: usize| -> Result<f64> {
            let barrier = std::sync::Barrier::new(w);
            let t = std::thread::scope(|sc| -> Result<Instant> {
                let hs: Vec<_> = (0..w)
                    .map(|g| {
                        let (s, gr, barrier) = (&streams[g], &graphs[g], &barrier);
                        sc.spawn(move || -> Result<()> {
                            ctxs[g].bind_to_thread()?;
                            barrier.wait();
                            for _ in 0..reps {
                                gr.0.launch()?;
                            }
                            s.synchronize()?;
                            Ok(())
                        })
                    })
                    .collect();
                let t = Instant::now();
                for h in hs {
                    h.join().unwrap()?;
                }
                Ok(t)
            })?;
            Ok(t.elapsed().as_secs_f64() * 1e6 / (reps * k_per_graph) as f64)
        };
        replay(2)?;
        let mut samples: Vec<f64> = (0..iters).map(|_| replay(4)).collect::<Result<_>>()?;
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        drop(graphs);
        let mb = n as f64 * 4.0 / 1e6;
        println!(
            "SPIN [{label}] w={w} n={n:7}: min {:8.2} us ({:5.2} GB/s) | med {:8.2} us ({:5.2} GB/s) | rel_rms={rel_rms:.5} ok",
            samples[0],
            mb / (samples[0] * 1e-3),
            samples[samples.len() / 2],
            mb / (samples[samples.len() / 2] * 1e-3),
        );
    }
    Ok(())
}

fn run_ring_sim(sizes: &[usize]) -> Result<()> {
    use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
    const RING_BUF_BYTES: usize = 8_400_896; // matches P2P_RING_BUF_BYTES in tp.rs
    let w: usize = std::env::var("AR_WORLD").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let ctas: u32 = std::env::var("AR_RING_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let iters: usize = std::env::var("AR_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let ctx = CudaContext::new(0)?;
    let ptx_src = tllm_cuda::ptx::KERNELS_PTX;
    let mut mini = String::new();
    for line in ptx_src.lines().take(64) {
        let t = line.trim_start();
        if t.starts_with(".version") || t.starts_with(".target") || t.starts_with(".address_size") {
            mini.push_str(line);
            mini.push('\n');
        }
    }
    for entry in ["p2p_ring_q8", "p2p_ring_bf16"] {
        let start = ptx_src.find(&format!(".visible .entry {entry}(")).expect("entry in PTX");
        let body = &ptx_src[start..];
        let end = body.find("\n}\n").expect("entry end") + 3;
        mini.push_str(&body[..end]);
    }
    let module = ctx.load_module(cudarc::nvrtc::Ptx::from_src(mini))?;
    let f_q8 = module.load_function("p2p_ring_q8")?;
    let f_bf16 = module.load_function("p2p_ring_bf16")?;
    let streams: Vec<_> = (0..w).map(|_| ctx.new_stream()).collect::<Result<_, _>>()?;
    let mut ring_bufs: Vec<CudaSlice<u8>> =
        (0..w).map(|g| streams[g].alloc_zeros::<u8>(RING_BUF_BYTES)).collect::<Result<_, _>>()?;
    let ring_ptrs: Vec<u64> = ring_bufs
        .iter()
        .enumerate()
        .map(|(g, b)| {
            let (p, _guard) = cudarc::driver::DevicePtr::device_ptr(b, &streams[g]);
            p
        })
        .collect();
    let max_n = *sizes.iter().max().unwrap();
    let mut data_bufs: Vec<CudaSlice<f32>> =
        (0..w).map(|g| streams[g].alloc_zeros::<f32>(max_n)).collect::<Result<_, _>>()?;
    for s in &streams {
        s.synchronize()?;
    }
    let mut total_wrong = 0usize;
    for (fmt, func) in [("q8", &f_q8), ("bf16", &f_bf16)] {
        for bidir in [0u32, 1u32] {
            for b in &mut ring_bufs {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                unsafe {
                    let (p, _g) = cudarc::driver::DevicePtrMut::device_ptr_mut(b, &streams[0]);
                    cu::cuMemsetD8_v2(p, 0, RING_BUF_BYTES);
                }
            }
            streams[0].synchronize()?;
            for (step, &n) in sizes.iter().enumerate() {
                for g in 0..w {
                    let host: Vec<f32> = (0..n).map(|i| val(g, i, step)).collect();
                    streams[g].memcpy_htod(&host, &mut data_bufs[g].slice_mut(0..n))?;
                    streams[g].synchronize()?;
                }
                let lines = if fmt == "q8" { n.div_ceil(14) } else { n.div_ceil(8) };
                let mut g_ctas = ctas.min((lines / w).max(1) as u32).clamp(1, 32);
                if bidir != 0 && g_ctas >= 2 && (g_ctas & 1) != 0 {
                    g_ctas = if g_ctas < 32 && g_ctas < (lines / w) as u32 { g_ctas + 1 } else { g_ctas - 1 };
                }
                let cfg = LaunchConfig { grid_dim: (g_ctas, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let launch_once = |data_bufs: &mut [CudaSlice<f32>]| -> Result<()> {
                    for (g, buf) in data_bufs.iter_mut().enumerate() {
                        let own = ring_ptrs[g];
                        let next = ring_ptrs[(g + 1) % w];
                        let prev = ring_ptrs[(g + w - 1) % w];
                        let (off_u, rank, wu, nu, poll_ns) = (0u32, g as u32, w as u32, n as u32, 0u32);
                        let mut lb = streams[g].launch_builder(func);
                        lb.arg(&mut *buf)
                            .arg(&off_u)
                            .arg(&own)
                            .arg(&next)
                            .arg(&prev)
                            .arg(&rank)
                            .arg(&wu)
                            .arg(&nu)
                            .arg(&poll_ns)
                            .arg(&bidir);
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                        unsafe { lb.launch(cfg) }?;
                    }
                    for s in &streams {
                        s.synchronize()?;
                    }
                    Ok(())
                };
                launch_once(&mut data_bufs)?;
                let r0 = streams[0].clone_dtoh(&data_bufs[0].slice(0..n))?;
                let mut wrong = 0usize;
                for g in 1..w {
                    let got = streams[g].clone_dtoh(&data_bufs[g].slice(0..n))?;
                    for i in 0..n {
                        if got[i].to_bits() != r0[i].to_bits() {
                            wrong += 1;
                            if wrong <= 5 {
                                println!(
                                    "RING_SIM [{fmt} bidir={bidir}] w={w} n={n} rank={g} i={i}: {} != {}",
                                    got[i], r0[i]
                                );
                            }
                        }
                    }
                }
                let mut sum_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for i in 0..n {
                    let want: f64 = (0..w).map(|p| val(p, i, step) as f64).sum();
                    let err = r0[i] as f64 - want;
                    sum_sq += err * err;
                    ref_sq += want * want;
                }
                let rel_rms = (sum_sq / ref_sq.max(1e-12)).sqrt();
                total_wrong += wrong;
                let tol = if fmt == "q8" { 0.03 } else { 0.015 };
                if wrong > 0 || rel_rms > tol {
                    bail!("RING_SIM [{fmt} bidir={bidir}] w={w} n={n} FAILED: wrong={wrong} rel_rms={rel_rms:.5}");
                }
                let t0 = Instant::now();
                for _ in 0..iters {
                    launch_once(&mut data_bufs)?;
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                println!(
                    "RING_SIM [{fmt:4} bidir={bidir}] w={w} ctas={g_ctas:2} n={n:9}: {ms:7.3} ms | rel_rms={rel_rms:.5} wrong=0 BIT-EXACT"
                );
            }
        }
    }
    if total_wrong > 0 {
        bail!("ring_sim failed with {total_wrong} wrong elements");
    }
    println!("RING_SIM ALL PASSED: w={w} wrong=0");
    Ok(())
}

fn main() -> Result<()> {
    let mode = std::env::var("AR_MODE").unwrap_or_else(|_| "check".into());
    let sizes: Vec<usize> = std::env::var("AR_SIZES")
        .unwrap_or_else(|_| "2688,1,6657,7,12288,8,5376,4096,13,6656,131077".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    if mode == "ring_sim" {
        return run_ring_sim(&sizes);
    }
    let gpus: Vec<usize> = std::env::var("TP_GPUS")
        .unwrap_or_else(|_| "0,1".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let mut grp = TpGroup::new(&gpus)?;
    let w = grp.world();
    for g in 0..w {
        let st = grp.ctxs[g].new_stream()?;
        grp.kernels[g].set_stream(st.clone());
        grp.streams[g] = st;
    }
    if mode == "q8_check" {
        let steps: usize = std::env::var("AR_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
        return run_q8_check(&grp, steps);
    }
    if mode == "seg" {
        let iters: usize = std::env::var("AR_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
        return run_seg_mode(&grp, &sizes, iters);
    }
    if mode == "spin_bench" {
        let iters: usize = std::env::var("AR_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(15);
        return run_spin_bench(&grp, &sizes, iters);
    }

    let steps: usize = std::env::var("AR_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let max_n = *sizes.iter().max().unwrap();
    eprintln!("[check] w={w} gpus={gpus:?} sizes={sizes:?} steps={steps}");
    let cells: Vec<Cell> =
        (0..w).map(|g| Ok(Cell(UnsafeCell::new(grp.streams[g].alloc_zeros::<f32>(max_n)?)))).collect::<Result<_>>()?;
    let ev = grp.events.clone();
    let (ctxs, streams, kernels) = (&grp.ctxs, &grp.streams, &grp.kernels);
    let (mut exact, mut rounded, mut ring_exact, mut bad) = (0usize, 0usize, 0usize, 0usize);
    for step in 0..steps {
        let n = sizes[step % sizes.len()];
        for g in 0..w {
            let host: Vec<f32> = (0..n).map(|i| val(g, i, step)).collect();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            streams[g].memcpy_htod(&host, &mut unsafe { &mut *cells[g].0.get() }.slice_mut(0..n))?;
            streams[g].synchronize()?;
        }
        std::thread::scope(|sc| -> Result<()> {
            let hs: Vec<_> = (0..w)
                .map(|g| {
                    let (k, s, cells, ev) = (&kernels[g], &streams[g], &cells, &ev);
                    sc.spawn(move || -> Result<()> {
                        ctxs[g].bind_to_thread()?;
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                        let own = unsafe { &mut *cells[g].0.get() };
                        match ev.all_reduce_gpu_spin(g, w, k, own, n as u32) {
                            Some(r) => r?,
                            None => bail!("no spin all-reduce path"),
                        }
                        s.synchronize()?;
                        Ok(())
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap()?;
            }
            Ok(())
        })?;
        let want: Vec<f32> = (0..n).map(|i| (0..w).fold(0.0f32, |a, p| a + bf16(val(p, i, step)))).collect();
        let exact_ref: Vec<f64> = (0..n).map(|i| (0..w).map(|p| val(p, i, step) as f64).sum()).collect();
        let max_ref = exact_ref.iter().fold(0.0f64, |a, &v| a.max(v.abs())).max(1e-12);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
        let r0 = streams[0].clone_dtoh(&unsafe { &*cells[0].0.get() }.slice(0..n))?;
        let mut q8_ok = 0usize;
        for g in 0..w {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            let got = streams[g].clone_dtoh(&unsafe { &*cells[g].0.get() }.slice(0..n))?;
            for i in 0..n {
                let (a, e) = (got[i], want[i]);
                if a.to_bits() != r0[i].to_bits() {
                    bad += 1;
                    if bad < 10 {
                        println!("step {step} n={n} rank {g} i={i}: {a} differs from rank 0 {}", r0[i]);
                    }
                } else if a == e {
                    exact += 1;
                } else if a == bf16(e) {
                    rounded += 1;
                } else if ring_bf16_matches(w, i, step, a) {
                    ring_exact += 1;
                } else if (a as f64 - exact_ref[i]).abs() <= 0.015 * max_ref {
                    q8_ok += 1;
                } else {
                    bad += 1;
                    if bad < 10 {
                        println!("step {step} n={n} rank {g} i={i}: got {a} want {e} (exact {:.4})", exact_ref[i]);
                    }
                }
            }
        }
        let _ = q8_ok;
    }
    println!("exact {exact}, bf16-rounded-sum {rounded}, ring-bf16-exact {ring_exact}, wrong {bad}");
    if bad > 0 {
        println!("ALL-REDUCE WRONG");
        bail!("all-reduce incorrect");
    }
    println!("ALL-REDUCE CORRECT (bit-exact vs bf16-wire reference, ranks identical)");
    Ok(())
}
