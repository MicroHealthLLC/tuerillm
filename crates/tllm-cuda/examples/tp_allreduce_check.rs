//! Validate the decode all-reduce path (`TpEventBarrier::all_reduce_gpu_spin`) bit-exactly.
//!
//!   TP_GPUS=0,1,2,3 tp_allreduce_check            (any world 2..=8, comma-separated ordinals)
//!   TLLM_AR_LL=1 TP_GPUS=0,1,2,3,4,5,6,7 tp_allreduce_check   (force the LL kernels)
//!
//! Every rank holds pseudo-random values (including `-0.0`, odd lengths and tails). The bf16-wire
//! one-shot kernels (`custom_allreduce_1stage_bf16`, push P2P, `ll_allreduce_bf16`) must return
//! exactly `sum_{p in 0..w} bf16(x_p)` in f32, accumulated in rank order, on every rank. Two-shot
//! kernels additionally round the sum to bf16, which is accepted too. Message sizes are interleaved
//! (large, tiny, large, ...) for many steps so the LL triple-buffer re-arm sees every length
//! pattern; ranks must agree bitwise everywhere.

use std::cell::UnsafeCell;

use anyhow::{bail, Result};
use cudarc::driver::CudaSlice;
use tllm_cuda::tp::TpGroup;

struct Cell(UnsafeCell<CudaSlice<f32>>);
unsafe impl Sync for Cell {}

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
    let steps: usize = std::env::var("AR_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let max_n = *sizes.iter().max().unwrap();
    eprintln!("[check] w={w} gpus={gpus:?} sizes={sizes:?} steps={steps}");
    let cells: Vec<Cell> =
        (0..w).map(|g| Ok(Cell(UnsafeCell::new(grp.streams[g].alloc_zeros::<f32>(max_n)?)))).collect::<Result<_>>()?;
    let ev = grp.events.clone();
    let (ctxs, streams, kernels) = (&grp.ctxs, &grp.streams, &grp.kernels);
    let (mut exact, mut rounded, mut bad) = (0usize, 0usize, 0usize);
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
                } else {
                    bad += 1;
                    if bad < 10 {
                        println!("step {step} n={n} rank {g} i={i}: got {a} want {e} (bf16 {})", bf16(e));
                    }
                }
            }
        }
    }
    println!("exact {exact}, bf16-rounded-sum {rounded}, wrong {bad}");
    if bad > 0 {
        println!("ALL-REDUCE WRONG");
        bail!("all-reduce incorrect");
    }
    println!("ALL-REDUCE CORRECT (bit-exact vs bf16-wire reference, ranks identical)");
    Ok(())
}
