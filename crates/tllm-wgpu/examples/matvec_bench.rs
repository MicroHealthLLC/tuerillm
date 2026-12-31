//! Micro-benchmark: decode matvec (1..4 activation rows) with the portable tree-reduction kernels vs the subgroup
//! (`subgroupAdd`, multi-row) kernels, per quant type. `reps` dispatches run back to back in one compute pass, so the
//! figure is kernel time (not submit/readback). Uses the engine's own adapter selection (`TLLM_WGPU_GPU_INDEX`), so on
//! a shared host run it only through the GPU wrapper.
//!
//! `cargo run --release -p tllm-wgpu --example matvec_bench [n_in] [n_out] [reps] [rows] [types, e.g. Q4K,Q6K]`
//! (defaults 4096 x 4096, 200 reps, 1 row, all). `TLLM_WGPU_ALLOW_SOFTWARE=1` to allow a CPU adapter.

use tllm_gguf::GgmlType;
use tllm_wgpu::shaders::{upload_packed_weight, WgpuComputePipelines};

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let a: Vec<String> = std::env::args().collect();
    let n_in: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let n_out: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);
    let rows: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    let want = a.get(5).cloned().unwrap_or_default();

    let (info, device, queue) = tllm_wgpu::open_bench_device()?;
    let has_sg = device.features().contains(wgpu::Features::SUBGROUP);
    println!("adapter: {} (subgroup={has_sg}), n_in={n_in} n_out={n_out} rows={rows}, {reps} reps", info.name);

    let tree = WgpuComputePipelines::compile_with(&device, false);
    let sg = has_sg.then(|| WgpuComputePipelines::compile_with(&device, true));

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    println!("{:<8} {:>12} {:>12} {:>9} {:>12}", "type", "tree ms", "sg ms", "speedup", "GB/s (best)");
    for ty in [
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
    ] {
        if !want.is_empty() && !want.split(',').any(|t| t.eq_ignore_ascii_case(&format!("{ty:?}"))) {
            continue;
        }
        let row_bytes = ty.bytes_for(n_in as u64) as usize;
        let w: Vec<u8> = (0..n_out * row_bytes)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                // Small half-float scales keep the arithmetic finite; content is irrelevant for timing.
                (seed >> 40) as u8
            })
            .collect();
        let buf = upload_packed_weight(&device, "bench_w", &w);
        let t_tree = tree.bench_matvec(&device, &queue, ty, &buf, n_in, n_out, rows, reps)?;
        let t_sg =
            sg.as_ref().map(|p| p.bench_matvec(&device, &queue, ty, &buf, n_in, n_out, rows, reps)).transpose()?;
        if std::env::var_os("BENCH_GLU").is_some() {
            let buf2 = upload_packed_weight(&device, "bench_w2", &w);
            let g = sg.as_ref().unwrap_or(&tree).bench_glu(&device, &queue, ty, &buf, &buf2, n_in, n_out, reps)?;
            let gb = (2 * n_out * row_bytes) as f64 / (g * 1e-3) / 1e9;
            println!("  glu {ty:?}: {g:.4} ms, {gb:.1} GB/s");
        }
        let best = t_sg.unwrap_or(t_tree).min(t_tree);
        let gbs = (n_out * row_bytes) as f64 / (best * 1e-3) / 1e9;
        match t_sg {
            Some(s) => println!("{ty:<8?} {t_tree:>12.4} {s:>12.4} {:>8.2}x {gbs:>12.1}", t_tree / s),
            None => println!("{ty:<8?} {t_tree:>12.4} {:>12} {:>9} {gbs:>12.1}", "-", "-"),
        }
    }
    Ok(())
}
