//! Micro-benchmark: decode matvec (1 activation row) with the portable tree-reduction kernels vs
//! the subgroup (`subgroupAdd`, multi-row) kernels, per quant type.
//!
//! `cargo run --release -p tllm-wgpu --example matvec_bench [n_in] [n_out] [iters]`
//! (defaults 4096 x 4096, 50 iterations). Each iteration includes submit + readback, so on a real
//! GPU the numbers are dominated by the kernel only for large `n_out`; on a software rasterizer
//! (lavapipe) they are only indicative. `TLLM_WGPU_ALLOW_SOFTWARE=1` to allow a CPU adapter.

use std::time::Instant;

use tllm_gguf::GgmlType;
use tllm_wgpu::shaders::{upload_packed_weight, WgpuComputePipelines};

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let a: Vec<String> = std::env::args().collect();
    let n_in: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let n_out: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let iters: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(50);

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok_or_else(|| anyhow::anyhow!("no adapter"))?;
    let has_sg = adapter.features().contains(wgpu::Features::SUBGROUP);
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("matvec_bench"),
            required_features: if has_sg { wgpu::Features::SUBGROUP } else { wgpu::Features::empty() },
            required_limits: wgpu::Limits {
                max_buffer_size: limits.max_buffer_size,
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                ..wgpu::Limits::default()
            },
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))?;
    println!(
        "adapter: {} (subgroup={has_sg}, sg size {}..{}), n_in={n_in} n_out={n_out}, {iters} iters",
        adapter.get_info().name,
        limits.min_subgroup_size,
        limits.max_subgroup_size
    );

    let tree = WgpuComputePipelines::compile_with(&device, false);
    let sg = has_sg.then(|| WgpuComputePipelines::compile_with(&device, true));

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let x: Vec<f32> = (0..n_in)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect();
    println!("{:<8} {:>12} {:>12} {:>9} {:>12}", "type", "tree ms/it", "sg ms/it", "speedup", "GB/s (best)");
    for ty in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
        let row_bytes = ty.bytes_for(n_in as u64) as usize;
        let w: Vec<u8> = (0..n_out * row_bytes)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 40) as u8
            })
            .collect();
        let buf = upload_packed_weight(&device, "bench_w", &w);
        let time = |p: &WgpuComputePipelines| -> anyhow::Result<f64> {
            p.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, 1)?; // warm-up / compile
            let t = Instant::now();
            for _ in 0..iters {
                p.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, 1)?;
            }
            Ok(t.elapsed().as_secs_f64() * 1e3 / iters as f64)
        };
        let t_tree = time(&tree)?;
        let t_sg = sg.as_ref().map(time).transpose()?;
        let best = t_sg.unwrap_or(t_tree).min(t_tree);
        let gbs = (n_out * row_bytes) as f64 / (best * 1e-3) / 1e9;
        match t_sg {
            Some(s) => println!("{ty:<8?} {t_tree:>12.3} {s:>12.3} {:>8.2}x {gbs:>12.2}", t_tree / s),
            None => println!("{ty:<8?} {t_tree:>12.3} {:>12} {:>9} {gbs:>12.2}", "-", "-"),
        }
    }
    Ok(())
}
