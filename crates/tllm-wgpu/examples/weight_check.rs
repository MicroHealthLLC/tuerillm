//! Validate the GPU decode matvec against a CPU f64 reference on a *real* model's tensors: for every distinct
//! (quant type, n_in) it checks the first and the last rows of the first matching 2-D tensor (and expert 0 of the
//! first 3-D bank), at 1 and 4 activation rows. Catches kernel faults that tiny synthetic tests do not reach.
//!
//! `cargo run --release -p tllm-wgpu --example weight_check -- model.gguf [rows_per_probe=64]`
//! Run through the GPU wrapper on shared hosts (adapter selection honours `TLLM_WGPU_GPU_INDEX`).

use std::collections::HashSet;

use tllm_gguf::Gguf;
use tllm_wgpu::shaders::{upload_packed_weight, WgpuComputePipelines};

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let a: Vec<String> = std::env::args().collect();
    let g = Gguf::open(std::path::Path::new(&a[1]))?;
    let rows: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let (info, device, queue) = tllm_wgpu::open_bench_device()?;
    println!("adapter: {}", info.name);
    let pl = WgpuComputePipelines::compile_with(&device, device.features().contains(wgpu::Features::SUBGROUP));
    let mut seen = HashSet::new();
    let mut bad = 0;
    for t in &g.tensors {
        if t.dims.len() < 2 || !pl_has(t.ty) {
            continue;
        }
        let n_in = t.dims[0] as usize;
        let n_out_total = t.dims[1] as usize;
        if !seen.insert((format!("{:?}", t.ty), n_in)) {
            continue;
        }
        let row_bytes = t.ty.bytes_for(n_in as u64) as usize;
        let bytes = g.tensor_bytes(t)?;
        for (label, start) in [("head", 0usize), ("tail", n_out_total.saturating_sub(rows))] {
            let n_out = rows.min(n_out_total);
            let slice = &bytes[start * row_bytes..(start + n_out) * row_bytes];
            let buf = upload_packed_weight(&device, "wc", slice);
            for n_rows in [1usize, 4] {
                let x: Vec<f32> =
                    (0..n_in * n_rows).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
                let got = pl.matmul_packed(&device, &queue, t.ty, &buf, &x, n_in, n_out, n_rows)?;
                let mut max_rel = 0f64;
                let mut row = vec![0f32; n_in];
                for o in 0..n_out {
                    tllm_core::ops::dequant_gguf_row(t.ty, &slice[o * row_bytes..(o + 1) * row_bytes], &mut row)?;
                    for r in 0..n_rows {
                        let want: f64 = (0..n_in).map(|i| row[i] as f64 * x[r * n_in + i] as f64).sum();
                        let have = got[r * n_out + o] as f64;
                        let rel = (have - want).abs() / (want.abs() + 1.0);
                        max_rel = max_rel.max(rel);
                    }
                }
                let ok = max_rel < 2e-3;
                if !ok {
                    bad += 1;
                }
                println!(
                    "{} {:<6} {:<5} n_in={n_in:<6} n_out={n_out:<4} rows={n_rows} ({}) max_rel={max_rel:.2e}  [{}]",
                    if ok { "ok  " } else { "FAIL" },
                    format!("{:?}", t.ty),
                    label,
                    start,
                    t.name
                );
            }
        }
    }
    println!("{bad} failing probes");
    Ok(())
}

fn pl_has(ty: tllm_gguf::GgmlType) -> bool {
    tllm_wgpu::shaders::has_wgsl_matvec(ty)
}
