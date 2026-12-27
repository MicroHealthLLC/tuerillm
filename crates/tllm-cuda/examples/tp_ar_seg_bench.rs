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
use cudarc::driver::CudaSlice;
use tllm_cuda::tp::{TpEventBarrier, TpGroup};

struct Cell(UnsafeCell<CudaSlice<f32>>);
unsafe impl Sync for Cell {}

fn main() -> Result<()> {
    let gpus: Vec<usize> = std::env::var("TP_GPUS")
        .unwrap_or_else(|_| "0,1".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let n: usize = std::env::var("AR_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(4 << 20);
    let iters: usize = std::env::var("AR_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let grp = TpGroup::new(&gpus)?;
    let w = grp.world();
    let ev: &TpEventBarrier = &grp.events;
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
                            let own = unsafe { &mut *cells[g].0.get() };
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
        let got = grp.streams[g].clone_dtoh(unsafe { &*cells[g].0.get() })?;
        let bad = (0..n).filter(|&i| got[i] != tri * (i % 1000) as f32).count();
        if bad > 0 {
            ok = false;
            let i = (0..n).find(|&i| got[i] != tri * (i % 1000) as f32).unwrap();
            println!("rank {g}: {bad} wrong (first i={i}: got {} want {})", got[i], tri * (i % 1000) as f32);
        }
    }
    println!("{}", if ok { "ALL-REDUCE CORRECT" } else { "ALL-REDUCE WRONG" });
    let ms = run(iters, &mut recvs, &mut accs)?;
    let mb = n as f64 * 4.0 / 1e6;
    println!("all_reduce({n} f32 = {mb:.1} MB, w={w}): {ms:.3} ms/call ({:.2} GB/s algbw)", mb / ms);
    if !ok {
        bail!("all-reduce incorrect");
    }
    Ok(())
}
