//! Correctness check + real-GGUF bandwidth benchmark for the lossless split-plane IQ repack kernels
//! (`IQ3_S -> IQ3S4`, `IQ3_XXS -> IQ3X4`, `IQ2_{XXS,XS,S} -> IQ2P3`).
//!   iq_repack_bench <model.gguf> [m ...]      (default m = 1 4 8 16 32)

use std::collections::BTreeMap;

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_core::ops;
use tllm_cuda::iq_repack::{IqFastKind, IqRepackKernels, IqRepackVariant, RepackedWeight};
use tllm_cuda::ptx::Kernels;
use tllm_gguf::{GgmlType, Gguf};

fn act_roundtrip(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (xb, ob) in x.chunks(32).zip(out.chunks_mut(32)) {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for (v, o) in xb.iter().zip(ob.iter_mut()) {
            let sc = v * id;
            let q = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 }.clamp(-127, 127);
            *o = q as f32 * d;
        }
    }
    out
}

fn verify_types(ctx: &std::sync::Arc<CudaContext>, k: &Kernels, rk: &IqRepackKernels) -> Result<()> {
    let s = k.stream().clone();
    let _ = ctx;
    for ty in [GgmlType::IQ3S, GgmlType::IQ3XXS, GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S] {
        let (n_in, n_out) = (1024usize, 70usize);
        let (_, blk_b) = ty.block();
        let mut st = 0x5eed_u64 + ty as u64;
        let mut rng = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u32
        };
        let mut raw: Vec<u8> = (0..n_out * (n_in / 256) * blk_b as usize).map(|_| (rng() >> 3) as u8).collect();
        for b in raw.chunks_mut(blk_b as usize) {
            let h = half::f16::from_f32(0.004 + (rng() % 100) as f32 * 1e-4).to_le_bytes();
            b[0..2].copy_from_slice(&h);
        }
        let rb = ty.bytes_for(n_in as u64);
        let mut wdq = vec![0f32; n_in * n_out];
        for r in 0..n_out {
            ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut wdq[r * n_in..(r + 1) * n_in])?;
        }
        let src_d = tllm_cuda::quant::upload_padded(&s, &raw)?;
        let rep = rk.repack(&s, &src_d, ty, n_in, n_out)?;
        for &m in &[1usize, 2, 4, 8, 12, 16, 17, 32, 64] {
            let x: Vec<f32> = (0..m * n_in).map(|_| (rng() % 20001) as f32 / 10000.0 - 1.0).collect();
            let xd = s.clone_htod(&x)?;
            let mut act = s.alloc_zeros::<u8>(m * (n_in / 32) * 40)?;
            k.quantize_act_q8(&mut act, &xd, (m * (n_in / 32)) as u32)?;
            for &var in &[IqRepackVariant::Mc, IqRepackVariant::Mmq32, IqRepackVariant::Mmq64] {
                if var == IqRepackVariant::Mc && m > 16 {
                    continue;
                }
                if var != IqRepackVariant::Mc && m == 1 {
                    continue;
                }
                let mut yd = s.alloc_zeros::<f32>(m * n_out)?;
                assert!(rk.gemm_with(&s, &mut yd, &rep, &act, m as u32, var)?);
                let y = s.clone_dtoh(&yd)?;
                let (mut e2, mut r2) = (0f64, 0f64);
                for c in 0..m {
                    let xq = act_roundtrip(&x[c * n_in..(c + 1) * n_in]);
                    for o in 0..n_out {
                        let want: f64 =
                            wdq[o * n_in..(o + 1) * n_in].iter().zip(&xq).map(|(a, b)| *a as f64 * *b as f64).sum();
                        let got = y[c * n_out + o] as f64;
                        e2 += (got - want).powi(2);
                        r2 += want * want;
                    }
                }
                let rel = (e2 / r2).sqrt();
                assert!(rel < 2e-4, "{ty:?} {var:?} m={m}: rel rms err {rel:.3e}");
            }
        }
        println!("verify {ty:?} -> {:?}: OK (rel rms < 2e-4 across m=1..64)", rep.kind);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("usage: iq_repack_bench <model.gguf> [m ...]").clone();
    let ms: Vec<usize> =
        if args.len() > 1 { args[1..].iter().map(|s| s.parse().unwrap()).collect() } else { vec![1, 4, 8, 16, 32] };
    let g = Gguf::open(&path)?;
    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let rk = IqRepackKernels::load(&ctx)?.expect("iq_repack PTX missing");
    let s = k.stream().clone();

    verify_types(&ctx, &k, &rk)?;

    let mut by_ty: BTreeMap<String, Vec<(GgmlType, RepackedWeight)>> = BTreeMap::new();
    let (mut raw_total, mut rep_total, mut repack_ms) = (0usize, 0usize, 0.0f64);
    for t in &g.tensors {
        if t.dims.len() != 2 || !(t.name.starts_with("blk.") || t.name == "output.weight") {
            continue;
        }
        if IqFastKind::for_type(t.ty).is_none() {
            continue;
        }
        let (n_in, n_out) = (t.dims[0] as usize, t.dims[1] as usize);
        if !n_in.is_multiple_of(256) {
            continue;
        }
        let raw = g.tensor_bytes(t)?;
        let src_d = tllm_cuda::quant::upload_padded(&s, raw)?;
        s.synchronize()?;
        let t0 = std::time::Instant::now();
        let rep = rk.repack(&s, &src_d, t.ty, n_in, n_out)?;
        s.synchronize()?;
        repack_ms += t0.elapsed().as_secs_f64() * 1e3;
        raw_total += t.ty.bytes_for((n_in * n_out) as u64);
        rep_total += rep.byte_len();
        by_ty.entry(format!("{:?}", t.ty)).or_default().push((t.ty, rep));
    }
    println!(
        "repacked {:.1} MB -> {:.1} MB ({:.2}x) in {:.1} ms",
        raw_total as f64 / 1e6,
        rep_total as f64 / 1e6,
        rep_total as f64 / raw_total as f64,
        repack_ms
    );

    let variant = match std::env::var("IQ_VARIANT").as_deref() {
        Ok("mc") => IqRepackVariant::Mc,
        Ok("mmq32") => IqRepackVariant::Mmq32,
        Ok("mmq64") => IqRepackVariant::Mmq64,
        _ => IqRepackVariant::Auto,
    };
    let max_in = by_ty.values().flatten().map(|(_, r)| r.n_in).max().unwrap();
    let max_out = by_ty.values().flatten().map(|(_, r)| r.n_out).max().unwrap();
    for &m in &ms {
        println!("== m = {m} (repacked, {variant:?})");
        let x = s.clone_htod(&vec![0.01f32; m * max_in])?;
        let mut y = s.alloc_zeros::<f32>(m * max_out)?;
        let mut act = s.alloc_zeros::<u8>(m * (max_in / 32) * 40 + 64)?;
        let (mut tot_ms, mut tot_raw, mut tot_rep) = (0.0f64, 0usize, 0usize);
        for (name, v) in &by_ty {
            let run = |y: &mut cudarc::driver::CudaSlice<f32>, act: &mut cudarc::driver::CudaSlice<u8>| -> Result<()> {
                for (_, r) in v {
                    k.quantize_act_q8(act, &x, (m * r.n_in / 32) as u32)?;
                    rk.gemm_with(&s, y, r, act, m as u32, variant)?;
                }
                Ok(())
            };
            run(&mut y, &mut act)?;
            s.synchronize()?;
            let mut best = f64::MAX;
            for _ in 0..3 {
                let e0 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                run(&mut y, &mut act)?;
                let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                e1.synchronize()?;
                best = best.min(e0.elapsed_ms(&e1)? as f64);
            }
            let raw_b: usize = v.iter().map(|(ty, r)| ty.bytes_for((r.n_in * r.n_out) as u64)).sum();
            let rep_b: usize = v.iter().map(|(_, r)| r.byte_len()).sum();
            tot_ms += best;
            tot_raw += raw_b;
            tot_rep += rep_b;
            println!(
                "  {name:<8} n={:<4} raw {:7.1} MB  rep {:7.1} MB  {:6.2} ms  eff {:5.0} GB/s  phys {:5.0} GB/s",
                v.len(),
                raw_b as f64 / 1e6,
                rep_b as f64 / 1e6,
                best,
                raw_b as f64 / best / 1e6,
                rep_b as f64 / best / 1e6,
            );
        }
        println!(
            "  TOTAL    raw {:7.1} MB  rep {:7.1} MB  {:6.2} ms  eff {:5.0} GB/s  phys {:5.0} GB/s",
            tot_raw as f64 / 1e6,
            tot_rep as f64 / 1e6,
            tot_ms,
            tot_raw as f64 / tot_ms / 1e6,
            tot_rep as f64 / tot_ms / 1e6,
        );
    }
    Ok(())
}
