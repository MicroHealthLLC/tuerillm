//! Per-quant-type effective weight bandwidth of the real tensors of a GGUF (one token's worth of GEMVs).
//!   ora_type_bench <model.gguf> [m ...]      (CUDA_VISIBLE_DEVICES picks the GPU; default m = 1 4 8 16)
//! Every 2-D quantized `blk.*` weight plus `output.weight` is uploaded, then for each type all its tensors are run once
//! back to back through `Kernels::gemm_gguf` (distinct weights, far more than L2, so DRAM-cold) and timed with CUDA
//! events. Prints GB/s per type and the summed GEMV milliseconds per token (= sum over types), which is the lower
//! bound of a decode / verify step.

use std::collections::BTreeMap;

use anyhow::Result;
use cudarc::driver::{CudaContext, CudaSlice};
use tllm_cuda::ptx::Kernels;
use tllm_gguf::{GgmlType, Gguf};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("usage: ora_type_bench <model.gguf> [m ...]").clone();
    let ms: Vec<usize> =
        if args.len() > 1 { args[1..].iter().map(|s| s.parse().unwrap()).collect() } else { vec![1, 4, 8, 16] };
    let g = Gguf::open(&path)?;
    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    k.reserve_gemm_pipe(6656 * 202048, 64 * 6656)?;
    let s = k.stream().clone();
    // type -> [(n_in, n_out, weights)]
    #[allow(clippy::type_complexity)]
    let mut by_ty: BTreeMap<String, Vec<(GgmlType, usize, usize, CudaSlice<u8>)>> = BTreeMap::new();
    for t in &g.tensors {
        if t.dims.len() != 2 || !(t.name.starts_with("blk.") || t.name == "output.weight") {
            continue;
        }
        if matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            continue;
        }
        let raw = g.tensor_bytes(t)?;
        let w = tllm_cuda::quant::upload_padded(&s, raw)?;
        by_ty.entry(format!("{:?}", t.ty)).or_default().push((t.ty, t.dims[0] as usize, t.dims[1] as usize, w));
    }
    let max_in = by_ty.values().flatten().map(|t| t.1).max().unwrap();
    let max_out = by_ty.values().flatten().map(|t| t.2).max().unwrap();
    for &m in &ms {
        println!("== m = {m}");
        let x = s.clone_htod(&vec![0.01f32; m * max_in])?;
        let mut y = s.alloc_zeros::<f32>(m * max_out)?;
        let mut act = s.alloc_zeros::<u8>(m * (max_in / 32) * 40 + 64)?;
        let (mut tot_ms, mut tot_b) = (0.0f64, 0usize);
        for (name, v) in &by_ty {
            let run = |k: &Kernels, y: &mut CudaSlice<f32>, act: &mut CudaSlice<u8>| -> Result<()> {
                for (ty, n_in, n_out, w) in v {
                    k.quantize_act_q8(act, &x, (m * n_in / 32) as u32)?;
                    k.gemm_gguf(y, w, &x, Some(act), m as u32, *n_in as u32, *n_out as u32, *ty)?;
                }
                Ok(())
            };
            run(&k, &mut y, &mut act)?;
            s.synchronize()?;
            let mut best = f64::MAX;
            for _ in 0..3 {
                let e0 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                run(&k, &mut y, &mut act)?;
                let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                e1.synchronize()?;
                best = best.min(e0.elapsed_ms(&e1)? as f64);
            }
            let bytes: usize = v.iter().map(|(ty, i, o, _)| ty.bytes_for((*i * *o) as u64)).sum();
            tot_ms += best;
            tot_b += bytes;
            println!(
                "  {name:<8} n={:<4} {:8.1} MB  {:7.2} ms  {:6.0} GB/s",
                v.len(),
                bytes as f64 / 1e6,
                best,
                bytes as f64 / best / 1e6
            );
        }
        println!(
            "  TOTAL    {:8.1} MB  {:7.2} ms  {:6.0} GB/s  => {:.1} step/s GEMV-only",
            tot_b as f64 / 1e6,
            tot_ms,
            tot_b as f64 / tot_ms / 1e6,
            1e3 / tot_ms
        );
    }
    Ok(())
}
