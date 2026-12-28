//! Validate and benchmark the TP all-reduce paths (`all_reduce_gpu_spin` and `all_reduce_seg`).
//!
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID TP_GPUS=0,1,2,3 tp_allreduce_check
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID AR_MODE=seg AR_SIZES=8388608,12582912 TP_GPUS=0,1,2,3,4,5,6,7 tp_allreduce_check
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID AR_MODE=spin_bench AR_SIZES=4096,6144,16384,32768,65536,131072,196608 TP_GPUS=0,1,2,3,4,5,6,7 tp_allreduce_check
//!
//! Modes (`AR_MODE`):
//! * `check` (default): bit-exact validation of `all_reduce_gpu_spin` with interleaved sizes,
//!   `-0.0`, odd lengths and tails, and chunked sizes.
//! * `seg`: correctness (bit-identical ranks + max/RMS error vs f64 reference) + timing (ms/call
//!   and GB/s algbw) for `all_reduce_seg` (`p2p_ring_q8`, `p2p_ring_bf16`, `host_q8`,
//!   `p2p_direct_rsag_q8` controlled by `TLLM_AR_*` env vars). Keeps GPU allocations tiny
//!   (`4 * max_n` bytes/GPU) so large prefill sizes fit even when live pods leave <500 MiB free.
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
    if h % 97 == 0 {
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
                                let own = unsafe { &mut *cells[g].0.get() };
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
        let r0 = streams[0].clone_dtoh(&unsafe { &*cells[0].0.get() }.slice(0..n))?;
        let mut bit_diff = 0usize;
        for g in 1..w {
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
            streams[g].memcpy_htod(&host, &mut unsafe { &mut *cells[g].0.get() }.slice_mut(0..n))?;
            streams[g].synchronize()?;
        }
        std::thread::scope(|sc| -> Result<()> {
            let hs: Vec<_> = (0..w)
                .map(|g| {
                    let (k, s, cells, ev) = (&kernels[g], &streams[g], &cells, &ev);
                    sc.spawn(move || -> Result<()> {
                        ctxs[g].bind_to_thread()?;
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
        let r0 = streams[0].clone_dtoh(&unsafe { &*cells[0].0.get() }.slice(0..n))?;
        let mut bit_diff = 0usize;
        for g in 1..w {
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

fn main() -> Result<()> {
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
    let sizes: Vec<usize> = std::env::var("AR_SIZES")
        .unwrap_or_else(|_| "2688,1,6657,7,12288,8,5376,4096,13,6656,131077".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let mode = std::env::var("AR_MODE").unwrap_or_else(|_| "check".into());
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
            streams[g].memcpy_htod(&host, &mut unsafe { &mut *cells[g].0.get() }.slice_mut(0..n))?;
            streams[g].synchronize()?;
        }
        std::thread::scope(|sc| -> Result<()> {
            let hs: Vec<_> = (0..w)
                .map(|g| {
                    let (k, s, cells, ev) = (&kernels[g], &streams[g], &cells, &ev);
                    sc.spawn(move || -> Result<()> {
                        ctxs[g].bind_to_thread()?;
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
        let r0 = streams[0].clone_dtoh(&unsafe { &*cells[0].0.get() }.slice(0..n))?;
        for g in 0..w {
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
                } else {
                    bad += 1;
                    if bad < 10 {
                        println!("step {step} n={n} rank {g} i={i}: got {a} want {e} (bf16 {})", bf16(e));
                    }
                }
            }
        }
    }
    println!("exact {exact}, bf16-rounded-sum {rounded}, ring-bf16-exact {ring_exact}, wrong {bad}");
    if bad > 0 {
        println!("ALL-REDUCE WRONG");
        bail!("all-reduce incorrect");
    }
    println!("ALL-REDUCE CORRECT (bit-exact vs bf16-wire reference, ranks identical)");
    Ok(())
}
