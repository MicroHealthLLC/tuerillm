//! Verify + benchmark 1.028x VRAM `TLLM-Compact-U8 Q4_K` (`tllm_compact_q4k.cu`).
//!   compact_bench <ptx_path> <ud-q4k.gguf>

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use half::f16;
use tllm_core::ops;
use tllm_gguf::{GgmlType, Gguf};

fn bytemuck_f16(x: &[f16]) -> &[u8] {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — plain POD slice cast
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 2) }
}

fn main() -> Result<()> {
    let ptx_path = std::env::args().nth(1).context("usage: compact_bench <ptx> <model.gguf>")?;
    let gguf_path = std::env::args().nth(2).context("missing gguf")?;
    let ptx = std::fs::read_to_string(&ptx_path)?;

    let ctx = CudaContext::new(0)?;
    let s = ctx.default_stream();
    let m_cq = ctx.load_module(cudarc::nvrtc::Ptx::from_src(&ptx))?;
    let f_rep = m_cq.load_function("tllm_repack_q4_k_cu8")?;
    let f_m16 = m_cq.load_function("tllm_cu8_q4k_m16_at")?;
    let f_m32 = m_cq.load_function("tllm_cu8_q4k_m32_at")?;

    // 1. Verify exactness on unaligned n_out=70, m=1,4,8,16,32.
    let (n_in, n_out) = (512usize, 70usize);
    let n_pad = n_out.div_ceil(64) * 64;
    let rb = GgmlType::Q4K.bytes_for(n_in as u64);
    let mut st = 0xfeed_faceu64;
    let mut rng = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 33) as u32
    };
    let mut raw = vec![0u8; n_out * rb];
    for b in raw.chunks_mut(144) {
        for x in b.iter_mut() {
            *x = (rng() >> 3) as u8;
        }
        b[0..2].copy_from_slice(&f16::from_f32(0.01 + (rng() % 50) as f32 * 1e-4).to_le_bytes());
        b[2..4].copy_from_slice(&f16::from_f32(0.005 + (rng() % 20) as f32 * 1e-4).to_le_bytes());
    }
    let mut wdq = vec![0f32; n_in * n_out];
    for r in 0..n_out {
        ops::dequant_gguf_row(GgmlType::Q4K, &raw[r * rb..(r + 1) * rb], &mut wdq[r * n_in..(r + 1) * n_in])?;
    }
    let src_d = tllm_cuda::quant::upload_padded(&s, &raw)?;
    let mut q4_d = s.alloc_zeros::<u8>((n_in / 16) * (n_pad / 64) * 32 * 16)?;
    let mut sm_d = s.alloc_zeros::<u8>((n_in / 32) * (n_pad / 64) * 8 * 16)?;
    let mut dd_d = s.alloc_zeros::<u8>((n_in / 256) * (n_pad / 64) * 16 * 16)?;
    let total_slabs = ((n_in / 16) * (n_pad / 64)) as u32;
    let (ki, nri, npi) = (n_in as i32, n_out as i32, n_pad as i32);
    let mut lb = s.launch_builder(&f_rep);
    lb.arg(&mut q4_d).arg(&mut sm_d).arg(&mut dd_d).arg(&src_d).arg(&ki).arg(&nri).arg(&npi);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
    unsafe {
        lb.launch(LaunchConfig {
            grid_dim: (total_slabs.div_ceil(4), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        })
    }?;

    for &m in &[1usize, 4, 8, 16, 32] {
        let a_f16: Vec<f16> = (0..m * n_in).map(|_| f16::from_f32((rng() % 2001) as f32 / 1000.0 - 1.0)).collect();
        let a_d = s.clone_htod(bytemuck_f16(&a_f16))?;
        let mut y_d = s.alloc_zeros::<f32>(m * n_out)?;
        let f = if m <= 16 { &f_m16 } else { &f_m32 };
        let k_grps = n_in / 32;
        let kg_ps = k_grps.div_ceil(4).div_ceil(4) * 4;
        let eff_sk = k_grps.div_ceil(kg_ps);
        let cfg = LaunchConfig {
            grid_dim: ((n_pad / 64) as u32, eff_sk as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 16384,
        };
        let (mi, kgi) = (m as i32, kg_ps as i32);
        let mut klb = s.launch_builder(f);
        klb.arg(&mut y_d).arg(&a_d).arg(&q4_d).arg(&sm_d).arg(&dd_d).arg(&mi).arg(&ki).arg(&nri).arg(&kgi);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { klb.launch(cfg) }?;
        let y = s.clone_dtoh(&y_d)?;
        let (mut e2, mut r2) = (0f64, 0f64);
        for r in 0..m {
            for c in 0..n_out {
                let want: f64 = (0..n_in).map(|k| a_f16[r * n_in + k].to_f64() * wdq[c * n_in + k] as f64).sum();
                let got = y[r * n_out + c] as f64;
                e2 += (got - want).powi(2);
                r2 += want * want;
            }
        }
        let rel = (e2 / r2.max(1e-12)).sqrt();
        assert!(rel < 3e-3, "cu8 Q4K m={m}: rel rms {rel:.3e}");
    }
    println!("verify TLLM-Compact-U8 Q4_K (1.028x VRAM, n_out=70, m=1..32): OK");

    // 2. Benchmark real unique shapes from GGUF scaled by occurrence count.
    let g = Gguf::open(&gguf_path)?;
    let mut shapes = std::collections::BTreeMap::<(usize, usize), usize>::new();
    let mut raw_tot = 0usize;
    let mut n_t = 0usize;
    for t in &g.tensors {
        if t.dims.len() != 2 || t.ty != GgmlType::Q4K || !(t.name.starts_with("blk.") || t.name == "output.weight") {
            continue;
        }
        let (ni, no) = (t.dims[0] as usize, t.dims[1] as usize);
        if !ni.is_multiple_of(256) {
            continue;
        }
        *shapes.entry((ni, no)).or_default() += 1;
        raw_tot += no * GgmlType::Q4K.bytes_for(ni as u64);
        n_t += 1;
    }
    let mut mats = Vec::new();
    let mut cu_tot = 0usize;
    for ((ni, no), cnt) in shapes {
        let np = no.div_ceil(64) * 64;
        let q4b = (ni / 16) * (np / 64) * 32 * 16;
        let smb = (ni / 32) * (np / 64) * 8 * 16;
        let ddb = (ni / 256) * (np / 64) * 16 * 16;
        let q4 = s.alloc_zeros::<u8>(q4b)?;
        let sm = s.alloc_zeros::<u8>(smb)?;
        let dd = s.alloc_zeros::<u8>(ddb)?;
        cu_tot += cnt * (q4b + smb + ddb);
        mats.push((ni, no, np, cnt, q4, sm, dd));
    }
    println!(
        "bench {n_t} Q4_K tensors: raw {:.1} MB -> cu8 {:.1} MB ({:.3}x, saves {:.1} MB vs TLLM-W4!)",
        raw_tot as f64 / 1e6,
        cu_tot as f64 / 1e6,
        cu_tot as f64 / raw_tot as f64,
        (raw_tot as f64 * (160.0 / 144.0) - cu_tot as f64) / 1e6
    );
    let max_k = mats.iter().map(|x| x.0).max().unwrap_or(0);
    let max_n = mats.iter().map(|x| x.1).max().unwrap_or(0);
    let a_big = s.alloc_zeros::<u8>(32 * max_k * 2)?;
    let mut y_big = s.alloc_zeros::<f32>(32 * max_n)?;
    for &m in &[1usize, 4, 8, 16, 32] {
        for &sk in &[2usize, 4, 8] {
            let mut ms_sum = 0.0f64;
            for (ni, no, np, cnt, q4, sm, dd) in &mats {
                let f = if m <= 16 { &f_m16 } else { &f_m32 };
                let k_grps = ni / 32;
                let kg_ps = k_grps.div_ceil(sk).div_ceil(4) * 4;
                let eff_sk = k_grps.div_ceil(kg_ps);
                let cfg = LaunchConfig {
                    grid_dim: ((np / 64) as u32, eff_sk as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 16384,
                };
                let (mi, ki, nri, kgi) = (m as i32, *ni as i32, *no as i32, kg_ps as i32);
                let reps = 8;
                let mut wlb = s.launch_builder(f);
                wlb.arg(&mut y_big).arg(&a_big).arg(q4).arg(sm).arg(dd).arg(&mi).arg(&ki).arg(&nri).arg(&kgi);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { wlb.launch(cfg) }?;
                let e0 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                for _ in 0..reps {
                    let mut klb = s.launch_builder(f);
                    klb.arg(&mut y_big).arg(&a_big).arg(q4).arg(sm).arg(dd).arg(&mi).arg(&ki).arg(&nri).arg(&kgi);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                    unsafe { klb.launch(cfg) }?;
                }
                let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                e1.synchronize()?;
                ms_sum += (e0.elapsed_ms(&e1)? as f64 / reps as f64) * (*cnt as f64);
            }
            println!(
                "== m={m:2}  sk={sk}  TOTAL {ms_sum:5.2} ms  phys {:5.0} GB/s  eff {:5.0} GB/s",
                (cu_tot as f64 / 1e6) / ms_sum,
                (raw_tot as f64 / 1e6) / ms_sum
            );
        }
    }
    Ok(())
}
