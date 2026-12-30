//! Check + time the TP all-reduce paths the sharded backends use (one worker thread per rank).
//!
//!   TP_GPUS=5,5,5,5 AR_LEN=4194304 tp_ar_seg_bench
//!
//! Ranks may repeat a device ordinal (correctness check on a single GPU). Rank `g` fills
//! `x[i] = (g + 1) * (i % 1000)`; after the all-reduce every rank must hold
//! `w (w + 1) / 2 * (i % 1000)`. Times the segmented copy-engine path (`TLLM_AR_SEG_MIN`, default)
//! and the host-pinned spin path (`TLLM_AR_SEG_MIN=0`) — run the binary once per setting.

use std::cell::UnsafeCell;
use std::time::Instant;

use anyhow::{bail, Result};
use cudarc::driver::{sys as cu, CudaSlice, DevicePtr, DevicePtrMut};
use tllm_cuda::tp::{TpEventBarrier, TpGroup};

struct Cell(UnsafeCell<CudaSlice<f32>>);
struct SendGraph(cudarc::driver::CudaGraph);
// SAFETY: each graph is launched only by its own rank's thread (handles are context-bound, not thread-bound).
unsafe impl Send for SendGraph {}
unsafe impl Sync for SendGraph {}

/// `AR_SWEEP=1`: decode-sized latency table. For every `rows x hidden` message, checks one eager
/// all-reduce (bf16-tolerance + bitwise rank agreement), then captures `AR_GRAPH_K` back-to-back
/// `all_reduce_gpu_spin` calls into one CUDA graph per rank (exactly how decode replays them) and
/// reports wall-clock microseconds per all-reduce over `iters` concurrent graph replays.
fn sweep(grp: &TpGroup, ev: &TpEventBarrier, iters: usize) -> Result<()> {
    let w = grp.world();
    let (ctxs, streams, kernels) = (&grp.ctxs, &grp.streams, &grp.kernels);
    let hiddens: Vec<usize> = std::env::var("AR_HIDDEN")
        .unwrap_or_else(|_| "2688,4096,6656".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let rows: Vec<usize> = std::env::var("AR_ROWS")
        .unwrap_or_else(|_| "1,2,4,8,16".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let k_per_graph: usize = std::env::var("AR_GRAPH_K").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let label = std::env::var("AR_LABEL").unwrap_or_else(|_| "default".into());
    let max_n = hiddens.iter().max().unwrap() * rows.iter().max().unwrap();
    let cells: Vec<Cell> =
        (0..w).map(|g| Ok(Cell(UnsafeCell::new(streams[g].alloc_zeros::<f32>(max_n)?)))).collect::<Result<_>>()?;
    let mut all_ok = true;
    for &h in &hiddens {
        for &r in &rows {
            let n = h * r;
            // Correctness: rank g holds (g + 1) * ((i * 7 + 3) % 61 - 30) / 8, exact in bf16.
            let val = |g: usize, i: usize| (g + 1) as f32 * (((i * 7 + 3) % 61) as f32 - 30.0) / 8.0;
            for g in 0..w {
                let host: Vec<f32> = (0..max_n).map(|i| val(g, i)).collect();
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                streams[g].memcpy_htod(&host, unsafe { &mut *cells[g].0.get() })?;
                streams[g].synchronize()?;
            }
            std::thread::scope(|sc| -> Result<()> {
                let hs: Vec<_> = (0..w)
                    .map(|g| {
                        let (k, s, cells) = (&kernels[g], &streams[g], &cells);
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
                for hd in hs {
                    hd.join().unwrap()?;
                }
                Ok(())
            })?;
            let mut ok = true;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            let r0 = streams[0].clone_dtoh(unsafe { &*cells[0].0.get() })?;
            for g in 0..w {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                let got = streams[g].clone_dtoh(unsafe { &*cells[g].0.get() })?;
                for i in 0..max_n {
                    let want: f32 = if i < n { (0..w).map(|p| val(p, i)).sum() } else { val(g, i) };
                    if (got[i] - want).abs() > want.abs() * 0.016 + 1e-6 || got[i].to_bits() != r0[i].to_bits() && i < n
                    {
                        println!("  [{label}] rows={r} hidden={h} rank {g} i={i}: got {} want {want}", got[i]);
                        ok = false;
                        break;
                    }
                }
            }
            all_ok &= ok;
            // Timing: one graph of `k_per_graph` all-reduces per rank, replayed `iters` times.
            let graphs: Vec<SendGraph> = std::thread::scope(|sc| -> Result<Vec<_>> {
                let hs: Vec<_> = (0..w)
                    .map(|g| {
                        let (k, s, cells) = (&kernels[g], &streams[g], &cells);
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
                hs.into_iter().map(|hd| hd.join().unwrap()).collect()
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
                    for hd in hs {
                        hd.join().unwrap()?;
                    }
                    Ok(t)
                })?;
                Ok(t.elapsed().as_secs_f64() * 1e6 / (reps * k_per_graph) as f64)
            };
            // Production pods time-slice these GPUs, so report the min and median over `iters`
            // short rounds (4 graph replays each) instead of one contaminated mean.
            replay(2)?;
            let mut t: Vec<f64> = (0..iters).map(|_| replay(4)).collect::<Result<_>>()?;
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            drop(graphs);
            println!(
                "AR [{label}] w={w} rows={r:2} hidden={h} n={n:6}: min {:8.2} med {:8.2} us/AR {}",
                t[0],
                t[t.len() / 2],
                if ok { "ok" } else { "WRONG" }
            );
        }
    }
    if !all_ok {
        bail!("all-reduce incorrect");
    }
    Ok(())
}
unsafe impl Sync for Cell {}

/// Large messages travel as bf16 when GPUs lack P2P (relative error <= ~2^-8 per rounding).
fn bad_val(got: f32, want: f32) -> bool {
    (got - want).abs() > want.abs() * 0.016 + 1e-6
}

/// Expected value at `i` (sum over ranks of `(g + 1) * (i % 1000)`).
fn want_at(tri: f32, i: usize) -> f32 {
    tri * (i % 1000) as f32
}

/// Wrong beyond bf16 rounding AND beyond the int8 wire format's block error (each partial and
/// the reduced sum are quantized per 32 elements, error <= block amax / 254 each).
fn bad_at(got: &[f32], tri: f32, i: usize, w: usize) -> bool {
    let want = want_at(tri, i);
    if !bad_val(got[i], want) {
        return false;
    }
    let b0 = i / 32 * 32;
    let amax = (b0..(b0 + 32).min(got.len())).map(|j| want_at(tri, j).abs()).fold(0.0f32, f32::max);
    (got[i] - want).abs() > amax * (w as f32 + 1.0) / 254.0 * 1.01 + 1e-6
}

fn main() -> Result<()> {
    let gpus: Vec<usize> = std::env::var("TP_GPUS")
        .unwrap_or_else(|_| "0,1".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let n: usize = std::env::var("AR_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(4 << 20);
    let iters: usize = std::env::var("AR_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let mut grp = TpGroup::new(&gpus)?;
    let w = grp.world();
    // Ranks sharing a device need their own streams (the spin kernel needs every rank resident at
    // once; on one shared stream rank 0 would wait forever for rank 1 queued behind it).
    for g in 0..w {
        let st = grp.ctxs[g].new_stream()?;
        grp.kernels[g].set_stream(st.clone());
        grp.streams[g] = st;
    }
    if std::env::var("AR_PAIRS").is_ok() {
        for i in 0..w {
            for j in 0..w {
                if i != j {
                    let mut ok = 0i32;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                    unsafe {
                        cu::cuCtxSetCurrent(grp.ctxs[i].cu_ctx());
                        cu::cuDeviceCanAccessPeer(&mut ok, grp.ctxs[i].cu_device(), grp.ctxs[j].cu_device());
                        let r = cu::cuCtxEnablePeerAccess(grp.ctxs[j].cu_ctx(), 0);
                        println!("peer {i}->{j}: can={ok} enable={r:?}");
                    }
                }
            }
        }
        // Pairwise copy-engine bandwidth: dst GPU i pulls `n` f32 from GPU j (P2P when enabled),
        // plus device->pinned-host and host->device.
        let bufs: Vec<CudaSlice<f32>> =
            (0..w).map(|g| grp.streams[g].alloc_zeros::<f32>(n)).collect::<Result<_, _>>()?;
        let mut dsts: Vec<CudaSlice<f32>> =
            (0..w).map(|g| grp.streams[g].alloc_zeros::<f32>(n)).collect::<Result<_, _>>()?;
        let mb = n as f64 * 4.0 / 1e6;
        for i in 0..w {
            let mut row = String::new();
            for j in 0..w {
                if i == j {
                    row += "     -   ";
                    continue;
                }
                grp.streams[i].memcpy_dtod(&bufs[j], &mut dsts[i])?;
                grp.streams[i].synchronize()?;
                let t = Instant::now();
                for _ in 0..iters {
                    grp.streams[i].memcpy_dtod(&bufs[j], &mut dsts[i])?;
                }
                grp.streams[i].synchronize()?;
                row += &format!(" {:7.2} ", mb * iters as f64 / t.elapsed().as_secs_f64() / 1e3);
            }
            println!("GPU{i} <- [GB/s]{row}");
        }
        // Concurrent patterns: every GPU pulls at once (ring: from g+1; a2a: from all peers in turn).
        let pulls: Vec<(&str, Vec<usize>)> = if std::env::var("AR_ONLY").is_ok() {
            Vec::new()
        } else {
            vec![("ring", vec![1usize]), ("a2a", (1..w).collect::<Vec<_>>())]
        };
        for (name, shifts) in pulls {
            let t = Instant::now();
            std::thread::scope(|sc| {
                for (g, dst) in dsts.iter_mut().enumerate() {
                    let (s, bufs, shifts) = (&grp.streams[g], &bufs, &shifts);
                    sc.spawn(move || {
                        for _ in 0..iters {
                            for &sh in shifts {
                                s.memcpy_dtod(&bufs[(g + sh) % w], dst).unwrap();
                            }
                        }
                        s.synchronize().unwrap();
                    });
                }
            });
            let per_gpu = mb * (iters * shifts.len()) as f64 / t.elapsed().as_secs_f64() / 1e3;
            println!("concurrent {name}: {per_gpu:.2} GB/s per GPU in, {:.2} GB/s aggregate", per_gpu * w as f64);
        }
        // Concurrent device->pinned host and pinned host->device, all GPUs at once.
        if std::env::var("AR_ONLY").is_err() {
            let bytes = n * 4;
            let mut host: *mut core::ffi::c_void = core::ptr::null_mut();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            unsafe {
                cu::cuCtxSetCurrent(grp.ctxs[0].cu_ctx());
                assert_eq!(cu::cuMemHostAlloc(&mut host, bytes * w, 0x01), cu::CUresult::CUDA_SUCCESS);
            }
            let hp = host as usize;
            for dir in ["DtoH", "HtoD", "both"] {
                let t = Instant::now();
                std::thread::scope(|sc| {
                    for (g, dst) in dsts.iter_mut().enumerate() {
                        let (s, src, ctx) = (&grp.streams[g], &bufs[g], &grp.ctxs[g]);
                        sc.spawn(move || {
                            ctx.bind_to_thread().unwrap();
                            let (sp, _gs) = src.device_ptr(s);
                            let (dp, _gd) = dst.device_ptr_mut(s);
                            let h = (hp + g * bytes) as *mut core::ffi::c_void;
                            for _ in 0..iters {
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                                unsafe {
                                    if dir != "HtoD" {
                                        cu::cuMemcpyDtoHAsync_v2(h, sp, bytes, s.cu_stream());
                                    }
                                    if dir != "DtoH" {
                                        cu::cuMemcpyHtoDAsync_v2(dp, h, bytes, s.cu_stream());
                                    }
                                }
                            }
                            s.synchronize().unwrap();
                        });
                    }
                });
                let k = if dir == "both" { 2.0 } else { 1.0 };
                let per_gpu = k * mb * iters as f64 / t.elapsed().as_secs_f64() / 1e3;
                println!("concurrent {dir}: {per_gpu:.2} GB/s per GPU, {:.2} GB/s aggregate", per_gpu * w as f64);
            }
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
            unsafe { cu::cuMemFreeHost(host) };
        }
        // SM-store push (NCCL-style): GPU g's kernel stores its buffer straight into a peer's
        // VRAM through the P2P mapping. ring: to g+1; a2a: to every peer in turn.
        let only = std::env::var("AR_ONLY").unwrap_or_default();
        for (name, shifts) in [("kpush-ring", vec![1usize]), ("kpush-a2a", (1..w).collect::<Vec<_>>())] {
            // Peer-mapped targets must come from cuMemAlloc: cudarc's stream-ordered pool
            // allocations are not covered by cuCtxEnablePeerAccess (peer stores fault).
            let dst_ptrs: Vec<u64> = (0..w)
                .map(|g| {
                    let mut p: cu::CUdeviceptr = 0;
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                    unsafe {
                        cu::cuCtxSetCurrent(grp.ctxs[g].cu_ctx());
                        assert_eq!(cu::cuMemAlloc_v2(&mut p, n * 4), cu::CUresult::CUDA_SUCCESS);
                    }
                    p
                })
                .collect();
            let t = Instant::now();
            std::thread::scope(|sc| {
                for g in 0..w {
                    let (k, s, src, dst_ptrs, shifts) =
                        (&grp.kernels[g], &grp.streams[g], &bufs[g], &dst_ptrs, &shifts);
                    sc.spawn(move || {
                        for _ in 0..iters {
                            for &sh in shifts {
                                k.shm_write(dst_ptrs[(g + sh) % w], src, 0, n as u32).unwrap();
                            }
                        }
                        s.synchronize().unwrap();
                    });
                }
            });
            let per_gpu = mb * (iters * shifts.len()) as f64 / t.elapsed().as_secs_f64() / 1e3;
            println!("concurrent {name}: {per_gpu:.2} GB/s per GPU out, {:.2} GB/s aggregate", per_gpu * w as f64);
            for (g, p) in dst_ptrs.iter().enumerate() {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                unsafe {
                    cu::cuCtxSetCurrent(grp.ctxs[g].cu_ctx());
                    cu::cuMemFree_v2(*p);
                }
            }
        }
        // Push variant: GPU g's stream writes its buffer into GPU (g+1)'s dst (P2P write).
        if only.is_empty() {
            let mut rot: Vec<&mut CudaSlice<f32>> = dsts.iter_mut().collect();
            rot.rotate_left(1); // rot[g] = dsts[(g+1) % w]
            let t = Instant::now();
            std::thread::scope(|sc| {
                for (g, dst) in rot.into_iter().enumerate() {
                    let (s, src, ctx) = (&grp.streams[g], &bufs[g], &grp.ctxs[g]);
                    let bytes = n * 4;
                    sc.spawn(move || {
                        ctx.bind_to_thread().unwrap();
                        let (sp, _gs) = src.device_ptr(s);
                        let (dp, _gd) = dst.device_ptr_mut(s);
                        for _ in 0..iters {
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                            let r = unsafe { cu::cuMemcpyDtoDAsync_v2(dp, sp, bytes, s.cu_stream()) };
                            assert_eq!(r, cu::CUresult::CUDA_SUCCESS, "push copy {g}: {r:?}");
                        }
                        s.synchronize().unwrap();
                    });
                }
            });
            let per_gpu = mb * iters as f64 / t.elapsed().as_secs_f64() / 1e3;
            println!("concurrent ring-push: {per_gpu:.2} GB/s per GPU, {:.2} GB/s aggregate", per_gpu * w as f64);
        }
        return Ok(());
    }
    let ev_own = TpEventBarrier::new(&grp.ctxs, &grp.streams)?;
    let ev: &TpEventBarrier = &ev_own;
    if std::env::var("AR_SWEEP").is_ok() {
        return sweep(&grp, ev, iters);
    }
    eprintln!("[ar] w={w} gpus={gpus:?} len={n} seg_min={}", TpEventBarrier::seg_min());
    let host: Vec<Vec<f32>> = (0..w).map(|g| (0..n).map(|i| ((g + 1) * (i % 1000)) as f32).collect()).collect();
    let cells: Vec<Cell> =
        (0..w).map(|g| Ok(Cell(UnsafeCell::new(grp.streams[g].clone_htod(&host[g])?)))).collect::<Result<_>>()?;
    let mut recvs: Vec<CudaSlice<f32>> =
        (0..w).map(|g| grp.streams[g].alloc_zeros::<f32>(n)).collect::<Result<_, _>>()?;
    let mut accs: Vec<CudaSlice<f32>> =
        (0..w).map(|g| grp.streams[g].alloc_zeros::<f32>(n)).collect::<Result<_, _>>()?;
    let barrier = std::sync::Barrier::new(w);

    let run = |reps: usize, recvs: &mut [CudaSlice<f32>], accs: &mut [CudaSlice<f32>]| -> Result<f64> {
        let t = Instant::now();
        std::thread::scope(|sc| -> Result<()> {
            let hs: Vec<_> = recvs
                .iter_mut()
                .zip(accs.iter_mut())
                .enumerate()
                .map(|(g, (recv, acc))| {
                    let (k, s, cells, barrier) = (&grp.kernels[g], &grp.streams[g], &cells, &barrier);
                    sc.spawn(move || -> Result<()> {
                        for _ in 0..reps {
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                            let own = unsafe { &mut *cells[g].0.get() };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
                            let peer = |p: usize| -> &CudaSlice<f32> { unsafe { &*cells[p].0.get() } };
                            if let Some(r) = ev.all_reduce_seg(g, w, k, s, own, &peer, recv, n as u32, barrier) {
                                r?;
                            } else if let Some(r) = ev.all_reduce_gpu_spin(g, w, k, own, n as u32) {
                                r?;
                            } else {
                                let _ = acc;
                                bail!("no all-reduce path available");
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

    run(1, &mut recvs, &mut accs)?;
    let tri = (w * (w + 1) / 2) as f32;
    let mut ok = true;
    for g in 0..w {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
        let got = grp.streams[g].clone_dtoh(unsafe { &*cells[g].0.get() })?;
        let bad = (0..n).filter(|&i| bad_at(&got, tri, i, w)).count();
        if bad > 0 {
            ok = false;
            let i = (0..n).find(|&i| bad_at(&got, tri, i, w)).unwrap();
            println!("rank {g}: {bad} wrong (first i={i}: got {} want {})", got[i], tri * (i % 1000) as f32);
        }
    }
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
    let r0 = grp.streams[0].clone_dtoh(unsafe { &*cells[0].0.get() })?;
    for g in 1..w {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
        let got = grp.streams[g].clone_dtoh(unsafe { &*cells[g].0.get() })?;
        if got.iter().zip(&r0).any(|(a, b)| a.to_bits() != b.to_bits()) {
            ok = false;
            println!("rank {g} differs bitwise from rank 0");
        }
    }
    println!("{}", if ok { "ALL-REDUCE CORRECT" } else { "ALL-REDUCE WRONG" });
    let ms = run(iters, &mut recvs, &mut accs)?;
    // Re-check after the timed loop (ring counters have wrapped several times by now).
    for g in 0..w {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
        grp.streams[g].memcpy_htod(&host[g], unsafe { &mut *cells[g].0.get() })?;
        grp.streams[g].synchronize()?;
    }
    run(1, &mut recvs, &mut accs)?;
    for g in 0..w {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA FFI or buffer setup in standalone example/benchmark harness
        let got = grp.streams[g].clone_dtoh(unsafe { &*cells[g].0.get() })?;
        if (0..n).any(|i| bad_at(&got, tri, i, w)) {
            ok = false;
            println!("rank {g}: wrong after {iters} calls");
        }
    }
    println!("{}", if ok { "ALL-REDUCE CORRECT (after wrap)" } else { "ALL-REDUCE WRONG (after wrap)" });
    let mb = n as f64 * 4.0 / 1e6;
    println!("all_reduce({n} f32 = {mb:.1} MB, w={w}): {ms:.3} ms/call ({:.2} GB/s algbw)", mb / ms);
    if !ok {
        bail!("all-reduce incorrect");
    }
    Ok(())
}
