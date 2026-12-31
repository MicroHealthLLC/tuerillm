//! Kernel-only benchmark of every desktop quant type: decode matvec GB/s (weights streamed from DRAM: a
//! ~64 MiB matrix rotated over 8 buffers, 1 activation row) for the tree and the subgroup kernels, and
//! prefill GEMM TFLOPS (`rows` activation rows, default 512) for the production kernel.
//!
//! `cargo run --release -p tllm-wgpu --example quant_bench [n_in=4096] [rows=512] [reps=200] [type,type,...]`
//! Pin the GPU with `TLLM_WGPU_GPU_INDEX` (see `device::open_device`).

use tllm_gguf::GgmlType;
use tllm_wgpu::shaders::{upload_packed_weight, WgpuComputePipelines};

const TYPES: [GgmlType; 29] = [
    GgmlType::Q8_0,
    GgmlType::Q8K,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q4K,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::IQ4XS,
    GgmlType::IQ4NL,
    GgmlType::Q3K,
    GgmlType::IQ3S,
    GgmlType::IQ3XXS,
    GgmlType::Q2K,
    GgmlType::IQ2S,
    GgmlType::IQ2XS,
    GgmlType::IQ2XXS,
    GgmlType::IQ1S,
    GgmlType::IQ1M,
    GgmlType::TQ1_0,
    GgmlType::TQ2_0,
    GgmlType::Q1_0,
    GgmlType::Q2_0,
    GgmlType::MXFP4,
    GgmlType::NVFP4,
    GgmlType::FP8E4M3,
    GgmlType::F16,
    GgmlType::BF16,
];

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone benchmark tool
    let a: Vec<String> = std::env::args().collect();
    let n_in: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let rows: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);
    let filter: Option<Vec<String>> = a.get(4).map(|s| s.split(',').map(|t| t.to_lowercase()).collect());

    let (info, device, queue) = tllm_wgpu::device::open_device(None)?;
    println!("adapter: {info:?}");
    let has_sg = device.features().contains(wgpu::Features::SUBGROUP);
    let limits = device.limits();
    let tree = WgpuComputePipelines::compile_with(&device, false);
    let sg = has_sg.then(|| WgpuComputePipelines::compile_with(&device, true));
    let target_bytes: u64 = 64 << 20;
    let max_bind = limits.max_storage_buffer_binding_size as u64;
    println!(
        "n_in={n_in} gemm_rows={rows} reps={reps} subgroup={has_sg} matrix ~{} MiB x 8 rotated",
        target_bytes >> 20
    );
    println!(
        "{:<8} {:>5} {:>9} {:>9} {:>8} {:>10} {:>10}",
        "type", "bpw", "tree GB/s", "sg GB/s", "kernel", "GEMM TF", "GEMM kern"
    );
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for ty in TYPES {
        if let Some(f) = &filter {
            if !f.iter().any(|t| format!("{ty:?}").to_lowercase() == *t) {
                continue;
            }
        }
        if !n_in.is_multiple_of(256) {
            continue;
        }
        let row_bytes = ty.bytes_for(n_in as u64) as usize;
        // QB_NOUT / QB_BUFS reproduce llama.cpp's `test-backend-ops` shapes (one L2-resident 4096-row matrix).
        let n_out = std::env::var("QB_NOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(((target_bytes.min(max_bind) as usize / row_bytes) / 32 * 32).max(32));
        let bytes = n_out * row_bytes;
        let w: Vec<u8> = (0..bytes)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 40) as u8
            })
            .collect();
        let bufs: Vec<wgpu::Buffer> = (0..std::env::var("QB_BUFS").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
            .map(|_| upload_packed_weight(&device, "qb_w", &w))
            .collect();
        let bpw = row_bytes as f64 * 8.0 / n_in as f64;
        let gbs = |p: &WgpuComputePipelines, rows: usize, kname: &mut &'static str| -> Option<f64> {
            p.bench_matmul(&device, &queue, ty, &bufs, n_in, n_out, rows, reps, kname).ok().flatten()
        };
        let mut k1: &'static str = "";
        let t_tree = gbs(&tree, 1, &mut k1).map(|s| bytes as f64 / s / 1e9);
        let t_sg = sg.as_ref().and_then(|p| gbs(p, 1, &mut k1)).map(|s| bytes as f64 / s / 1e9);
        let mut k2: &'static str = "";
        let best = sg.as_ref().unwrap_or(&tree);
        let tf = best
            .bench_matmul(&device, &queue, ty, &bufs, n_in, n_out, rows, (reps / 4).max(8), &mut k2)
            .ok()
            .flatten()
            .map(|s| 2.0 * rows as f64 * n_in as f64 * n_out as f64 / s / 1e12);
        let f = |v: Option<f64>| v.map(|x| format!("{x:.1}")).unwrap_or_else(|| "-".into());
        println!("{:<8} {bpw:>5.2} {:>9} {:>9} {k1:>8} {:>10} {k2:>10}", format!("{ty:?}"), f(t_tree), f(t_sg), f(tf));
    }
    Ok(())
}
