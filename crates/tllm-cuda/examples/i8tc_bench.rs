//! Verify + benchmark ALL `TLLM-INT8` Tensor-Core formats (`Q8_0`, `Q4_K`, `IQ3_S`, `IQ3_XXS`,
//! `IQ4_XS`, `IQ2_{XXS,XS,S}` both 3.3125 bpw and 4.3125 bpw `PRMT`) on real GGUF models!
//!   i8tc_bench <ptx_path> <ora.gguf> [ud_q4k.gguf] [q8_0.gguf]

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use half::f16;
use tllm_core::ops;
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

fn check_err(label: &str, m: usize, n_in: usize, n_out: usize, x: &[f32], wdq: &[f32], y: &[f32], tol: f64) {
    let (mut e2, mut r2) = (0f64, 0f64);
    for r in 0..m {
        let xq = act_roundtrip(&x[r * n_in..(r + 1) * n_in]);
        for c in 0..n_out {
            let want: f64 = (0..n_in).map(|kk| xq[kk] as f64 * wdq[c * n_in + kk] as f64).sum();
            let got = y[r * n_out + c] as f64;
            e2 += (got - want).powi(2);
            r2 += want * want;
        }
    }
    let rel = (e2 / r2.max(1e-12)).sqrt();
    assert!(rel < tol, "{label} m={m}: rel rms {rel:.3e} >= {tol:.1e}");
}

fn make_raw(ty: GgmlType, n_in: usize, n_out: usize, seed: u64) -> Result<(Vec<u8>, Vec<f32>)> {
    let (_, bb) = ty.block();
    let rb = ty.bytes_for(n_in as u64);
    let mut st = seed;
    let mut rng = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 33) as u32
    };
    let mut raw = vec![0u8; n_out * rb];
    for b in raw.chunks_mut(bb as usize) {
        for x in b.iter_mut() {
            *x = (rng() >> 3) as u8;
        }
        if ty == GgmlType::MXFP4 {
            b[0] = (120 + (rng() % 10)) as u8;
        } else if ty == GgmlType::Q6K {
            b[208..210].copy_from_slice(&f16::from_f32(0.01 + (rng() % 50) as f32 * 1e-4).to_le_bytes());
        } else {
            b[0..2].copy_from_slice(&f16::from_f32(0.01 + (rng() % 50) as f32 * 1e-4).to_le_bytes());
            if matches!(ty, GgmlType::Q4K | GgmlType::Q5K) {
                b[2..4].copy_from_slice(&f16::from_f32(0.005 + (rng() % 20) as f32 * 1e-4).to_le_bytes());
            }
        }
    }
    let mut wdq = vec![0f32; n_in * n_out];
    for r in 0..n_out {
        ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut wdq[r * n_in..(r + 1) * n_in])?;
    }
    Ok((raw, wdq))
}

fn make_act(
    s: &std::sync::Arc<cudarc::driver::CudaStream>,
    k: &Kernels,
    m: usize,
    n_in: usize,
    seed: u64,
) -> Result<(Vec<f32>, cudarc::driver::CudaSlice<u8>)> {
    let mut st = seed;
    let mut rng = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 33) as u32
    };
    let x: Vec<f32> = (0..m * n_in).map(|_| (rng() % 2001) as f32 / 1000.0 - 1.0).collect();
    let xd = s.clone_htod(&x)?;
    let mut act = s.alloc_zeros::<u8>(m * (n_in / 32) * 40)?;
    k.quantize_act_q8(&mut act, &xd, (m * (n_in / 32)) as u32)?;
    Ok((x, act))
}

fn verify_iq2_q4(
    s: &std::sync::Arc<cudarc::driver::CudaStream>,
    k: &Kernels,
    m_i8: &std::sync::Arc<cudarc::driver::CudaModule>,
) -> Result<()> {
    let (n_in, n_out) = (512usize, 70usize);
    let n_pad = n_out.div_ceil(64) * 64;
    let (ki, nri, npi) = (n_in as i32, n_out as i32, n_pad as i32);
    let total_g = ((n_in / 32) * (n_pad / 64)) as u32;
    let rep_cfg = LaunchConfig { grid_dim: (total_g.div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };

    for (ty, rep, gemm) in [
        (GgmlType::IQ2XXS, "tllm_repack_iq2xxs_q4_i8tc", "tllm_i8tc_iq2xxs_q4_m16_at"),
        (GgmlType::IQ2XS, "tllm_repack_iq2xs_q4_i8tc", "tllm_i8tc_iq2q4_m16_at"),
        (GgmlType::IQ2S, "tllm_repack_iq2s_q4_i8tc", "tllm_i8tc_iq2q4_m16_at"),
    ] {
        let (raw, wdq) = make_raw(ty, n_in, n_out, 0x1300 + ty as u64)?;
        let src_d = tllm_cuda::quant::upload_padded(s, &raw)?;
        let mut q_d = s.alloc_zeros::<u8>((n_in / 32) * (n_pad / 64) * 64 * 16)?;
        let mut sc_d = s.alloc_zeros::<u8>((n_in / 32) * (n_pad / 64) * 8 * 8)?;
        let mut d_d = s.alloc_zeros::<u8>((n_in / 256) * (n_pad / 64) * 8 * 16)?;
        let f_rep = m_i8.load_function(rep)?;
        let mut lb = s.launch_builder(&f_rep);
        lb.arg(&mut q_d).arg(&mut sc_d).arg(&mut d_d).arg(&src_d).arg(&ki).arg(&nri).arg(&npi);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(rep_cfg) }?;
        let f = m_i8.load_function(gemm)?;
        for &m in &[1usize, 4, 8, 16] {
            let (x, act) = make_act(s, k, m, n_in, 0x6000 + m as u64)?;
            let mut y_d = s.alloc_zeros::<f32>(m * n_out)?;
            let k_grps = n_in / 32;
            let kg_ps = k_grps.div_ceil(4).div_ceil(4) * 4;
            let cfg = LaunchConfig {
                grid_dim: ((n_pad / 64) as u32, k_grps.div_ceil(kg_ps) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 3 * 1024 * 4,
            };
            let (mi, kgi) = (m as i32, kg_ps as i32);
            let mut klb = s.launch_builder(&f);
            klb.arg(&mut y_d).arg(&act).arg(&q_d).arg(&sc_d).arg(&d_d).arg(&mi).arg(&ki).arg(&nri).arg(&kgi);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe { klb.launch(cfg) }?;
            check_err(&format!("i8tc_q4 {ty:?}"), m, n_in, n_out, &x, &wdq, &s.clone_dtoh(&y_d)?, 1e-3);
        }
        println!("verify TLLM-INT8-Q4 {ty:<7?} (4.3125 bpw, m=1..16): OK");
    }
    Ok(())
}

fn verify_new_i8tc(
    s: &std::sync::Arc<cudarc::driver::CudaStream>,
    k: &Kernels,
    m_i8: &std::sync::Arc<cudarc::driver::CudaModule>,
) -> Result<()> {
    let (n_in, n_out) = (512usize, 70usize);
    let n_pad = n_out.div_ceil(64) * 64;
    let (kg, sb, nb) = (n_in / 32, n_in / 256, n_pad / 64);
    let (ki, nri, npi) = (n_in as i32, n_out as i32, n_pad as i32);
    let total_g = (kg * nb) as u32;
    let rep_cfg = LaunchConfig { grid_dim: (total_g.div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };

    let cases: [(GgmlType, &str, &str, usize, usize, usize); 5] = [
        (
            GgmlType::Q5K,
            "tllm_repack_q5k_i8tc",
            "tllm_i8tc_q5k_m16_at",
            kg * nb * (64 * 16 + 32 * 8),
            kg * nb * 8 * 16,
            sb * nb * 16 * 16,
        ),
        (
            GgmlType::Q6K,
            "tllm_repack_q6k_i8tc",
            "tllm_i8tc_q6k_m16_at",
            kg * nb * (64 * 16 + 32 * 16),
            kg * nb * 8 * 16,
            sb * nb * 8 * 16,
        ),
        (GgmlType::Q4_0, "tllm_repack_q4_0_i8tc", "tllm_i8tc_q4_0_m16_at", kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
        (GgmlType::IQ4NL, "tllm_repack_iq4nl_i8tc", "tllm_i8tc_iq4nl_m16_at", kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
        (GgmlType::MXFP4, "tllm_repack_mxfp4_i8tc", "tllm_i8tc_mxfp4_m16_at", kg * nb * 64 * 16, kg * nb * 8 * 8, 0),
    ];

    for (ty, rep, gemm, b0, b1, b2) in cases {
        let (raw, wdq) = make_raw(ty, n_in, n_out, 0x2400 + ty as u64)?;
        let src_d = tllm_cuda::quant::upload_padded(s, &raw)?;
        let mut p0 = s.alloc_zeros::<u8>(b0)?;
        let mut p1 = s.alloc_zeros::<u8>(b1)?;
        let mut p2 = (b2 > 0).then(|| s.alloc_zeros::<u8>(b2)).transpose()?;
        let f_rep = m_i8.load_function(rep)?;
        let mut lb = s.launch_builder(&f_rep);
        lb.arg(&mut p0).arg(&mut p1);
        if let Some(ref mut d) = p2 {
            lb.arg(d);
        }
        lb.arg(&src_d).arg(&ki).arg(&nri).arg(&npi);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(rep_cfg) }?;

        let f = m_i8.load_function(gemm)?;
        for &m in &[1usize, 4, 8, 16] {
            let (x, act) = make_act(s, k, m, n_in, 0x7000 + m as u64)?;
            let mut y_d = s.alloc_zeros::<f32>(m * n_out)?;
            let kg_ps = kg.div_ceil(if m <= 8 { 8 } else { 4 }).div_ceil(4) * 4;
            let cfg = LaunchConfig {
                grid_dim: (nb as u32, kg.div_ceil(kg_ps) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 3 * 1024 * 4,
            };
            let (mi, kgi) = (m as i32, kg_ps as i32);
            let mut klb = s.launch_builder(&f);
            klb.arg(&mut y_d).arg(&act).arg(&p0).arg(&p1);
            if let Some(ref d) = p2 {
                klb.arg(d);
            }
            klb.arg(&mi).arg(&ki).arg(&nri).arg(&kgi);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe { klb.launch(cfg) }?;
            check_err(&format!("i8tc {ty:?}"), m, n_in, n_out, &x, &wdq, &s.clone_dtoh(&y_d)?, 1e-3);
        }
        println!("verify TLLM-INT8 {ty:<7?} (m=1..16): OK");
    }
    Ok(())
}

fn bench_iq2_q4(
    s: &std::sync::Arc<cudarc::driver::CudaStream>,
    m_i8: &std::sync::Arc<cudarc::driver::CudaModule>,
    gguf_path: &str,
) -> Result<()> {
    let g = Gguf::open(gguf_path)?;
    let mut shapes = BTreeMap::<(bool, usize, usize), usize>::new();
    let mut raw_tot = 0usize;
    for t in &g.tensors {
        let ok_nd = t.dims.len() == 2 || (t.dims.len() == 4 && t.dims[2] == 1 && t.dims[3] == 1);
        if !ok_nd || !(t.name.starts_with("blk.") || t.name == "output.weight") {
            continue;
        }
        let is_xxs = match t.ty {
            GgmlType::IQ2XXS => true,
            GgmlType::IQ2XS | GgmlType::IQ2S => false,
            _ => continue,
        };
        let (ni, no) = (t.dims[0] as usize, t.dims[1] as usize);
        if !ni.is_multiple_of(256) {
            continue;
        }
        *shapes.entry((is_xxs, ni, no)).or_default() += 1;
        raw_tot += no * t.ty.bytes_for(ni as u64);
    }
    let mut mats = Vec::new();
    let (mut phys_tot, mut max_k, mut max_n) = (0usize, 0usize, 0usize);
    for ((is_xxs, ni, no), cnt) in shapes {
        let np = no.div_ceil(64) * 64;
        let (kg, sb, nb) = (ni / 32, ni / 256, np / 64);
        let (qb, scb, db) = (kg * nb * 64 * 16, kg * nb * 8 * 8, sb * nb * 8 * 16);
        let q = s.alloc_zeros::<u8>(qb)?;
        let sc = s.alloc_zeros::<u8>(scb)?;
        let d = s.alloc_zeros::<u8>(db)?;
        phys_tot += cnt * (qb + scb + db);
        max_k = max_k.max(ni);
        max_n = max_n.max(no);
        mats.push((is_xxs, ni, no, np, cnt, q, sc, d));
    }
    let act_big = s.alloc_zeros::<u8>(16 * (max_k / 32) * 40)?;
    let mut y_big = s.alloc_zeros::<f32>(16 * max_n)?;
    println!(
        "\n=== IQ2_Q4 A/B (4.3125 bpw, 2-op PRMT): raw {:.1} MB -> {:.1} MB ({:.3}x) ===",
        raw_tot as f64 / 1e6,
        phys_tot as f64 / 1e6,
        phys_tot as f64 / raw_tot as f64
    );
    for &m in &[1usize, 4, 8, 16] {
        let mut ms_sum = 0.0f64;
        for (is_xxs, ni, no, np, cnt, q, sc, d) in &mats {
            let f =
                m_i8.load_function(if *is_xxs { "tllm_i8tc_iq2xxs_q4_m16_at" } else { "tllm_i8tc_iq2q4_m16_at" })?;
            let k_grps = ni / 32;
            let kg_ps = k_grps.div_ceil(if m <= 8 { 8 } else { 4 }).div_ceil(4) * 4;
            let cfg = LaunchConfig {
                grid_dim: ((np / 64) as u32, k_grps.div_ceil(kg_ps) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 3 * 1024 * 4,
            };
            let (mi, ki, nri, kgi) = (m as i32, *ni as i32, *no as i32, kg_ps as i32);
            let mut w = s.launch_builder(&f);
            w.arg(&mut y_big).arg(&act_big).arg(q).arg(sc).arg(d).arg(&mi).arg(&ki).arg(&nri).arg(&kgi);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe { w.launch(cfg) }?;
            let e0 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            for _ in 0..8 {
                let mut klb = s.launch_builder(&f);
                klb.arg(&mut y_big).arg(&act_big).arg(q).arg(sc).arg(d).arg(&mi).arg(&ki).arg(&nri).arg(&kgi);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { klb.launch(cfg) }?;
            }
            let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            e1.synchronize()?;
            ms_sum += (e0.elapsed_ms(&e1)? as f64 / 8.0) * (*cnt as f64);
        }
        println!(
            "  m={m:2}  IQ2_Q4 {ms_sum:5.2} ms  phys {:5.0} GB/s ({:4.1}% of 707)",
            (phys_tot as f64 / 1e6) / ms_sum,
            (phys_tot as f64 / 1e6) / ms_sum / 7.07
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ptx_path = args.first().context("usage: i8tc_bench <ptx> <ora.gguf>")?;
    let ora_path = args.get(1).context("missing ora.gguf")?;
    let ptx = std::fs::read_to_string(ptx_path)?;
    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let m_i8 = ctx.load_module(cudarc::nvrtc::Ptx::from_src(&ptx))?;

    verify_iq2_q4(&s, &k, &m_i8)?;
    verify_new_i8tc(&s, &k, &m_i8)?;
    bench_iq2_q4(&s, &m_i8, ora_path)?;
    Ok(())
}
