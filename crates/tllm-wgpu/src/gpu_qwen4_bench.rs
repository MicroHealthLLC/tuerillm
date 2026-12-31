//! Kernel micro-benchmarks for the Qwen4 graph (ignored tests; run on a real GPU only):
//! `cargo test --release -p tllm-wgpu --lib q4_bench -- --ignored --nocapture`.
//!
//! Every candidate is dispatched many times back to back in one compute pass (consecutive dispatches write the same
//! output, so they serialize exactly like dependent graph kernels) over rotating copies of the weights (larger than
//! the L2 cache), and the submit + wait time is divided by the dispatch count.

use std::time::Instant;

use wgpu::util::DeviceExt;

use crate::gpu_qwen4_shaders::*;
use crate::shaders::{MatvecParams, WgpuComputePipelines};

fn rng_bytes(n: usize, seed: &mut u64) -> Vec<u8> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*seed >> 40) as u8
        })
        .collect()
}

/// A Q8_0 weight: random int8 with a small f16 scale per block.
fn q8_weight(n_out: usize, n_in: usize, seed: &mut u64) -> Vec<u8> {
    let n_blk = n_in / 32;
    let mut v = rng_bytes(n_out * n_blk * 34, seed);
    for b in 0..n_out * n_blk {
        let d = half::f16::from_f32(0.01 + ((b * 7) % 13) as f32 * 0.001).to_bits().to_le_bytes();
        v[b * 34] = d[0];
        v[b * 34 + 1] = d[1];
    }
    v
}

struct Dev {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn open() -> Option<Dev> {
    let (info, device, queue) = crate::device::open_device(None).ok()?;
    eprintln!("bench adapter: {} ({:?})", info.name, info.device_type);
    Some(Dev { device, queue })
}

impl Dev {
    fn buf(&self, bytes: &[u8], _rw: bool) -> wgpu::Buffer {
        let mut padded = bytes.to_vec();
        padded.resize(padded.len().div_ceil(16) * 16, 0);
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench"),
            contents: &padded,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
    }

    fn read(&self, b: &wgpu::Buffer, floats: usize) -> Vec<f32> {
        let st = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (floats * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(b, 0, &st, 0, (floats * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let v: Vec<f32> = bytemuck::cast_slice(&st.slice(..).get_mapped_range()).to_vec();
        v
    }

    fn pipeline(&self, wgsl: &str, layout: &wgpu::BindGroupLayout) -> wgpu::ComputePipeline {
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bench"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[layout],
            push_constant_ranges: &[],
        });
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }
}

/// Microseconds per dispatch of `n` dispatches through `bind_groups` (cycled), all in one pass.
fn time_dispatches(
    dev: &Dev,
    pipe: &wgpu::ComputePipeline,
    bgs: &[wgpu::BindGroup],
    groups: (u32, u32, u32),
    n: usize,
) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..3 {
        let mut enc = dev.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            for i in 0..n {
                pass.set_bind_group(0, &bgs[i % bgs.len()], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, groups.2);
            }
        }
        let cb = enc.finish();
        let t = Instant::now();
        dev.queue.submit(Some(cb));
        dev.device.poll(wgpu::Maintain::Wait);
        best = best.min(t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    best
}

#[test]
#[ignore]
fn q4_bench_q8_matvec() {
    let Some(dev) = open() else { return };
    let sg = dev.device.features().contains(wgpu::Features::SUBGROUP);
    let pl = WgpuComputePipelines::compile_with(&dev.device, sg);
    let mut seed = 42u64;
    // (n_in, n_out, what, count per token)
    let shapes = [
        (8192usize, 260usize, "hc_down", 81),
        (256, 8192, "hc_up", 81),
        (2048, 12288, "qkv_gate", 30),
        (4096, 2048, "ssm_out", 30),
        (2048, 512, "shexp_gu", 80),
        (512, 2048, "shexp_dn", 40),
        (2048, 8192, "attn_q", 10),
    ];
    let mut total_old = 0.0;
    let mut total_best = 0.0;
    for (n_in, n_out, what, count) in shapes {
        let wbytes = q8_weight(n_out, n_in, &mut seed);
        let copies = ((256usize << 20) / wbytes.len()).clamp(2, 64);
        let ws: Vec<wgpu::Buffer> = (0..copies).map(|_| dev.buf(&wbytes, false)).collect();
        let x: Vec<f32> = (0..n_in).map(|i| ((i * 31 % 17) as f32 - 8.0) * 0.1).collect();
        let xb = dev.buf(bytemuck::cast_slice(&x), false);
        let ob = dev.buf(&vec![0u8; n_out * 4], true);
        let n = (copies * 4).max(64);
        let mk_bgs = |layout: &wgpu::BindGroupLayout, prm: &wgpu::Buffer| -> Vec<wgpu::BindGroup> {
            ws.iter()
                .map(|w| {
                    dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: prm.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: xb.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: w.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: ob.as_entire_binding() },
                        ],
                    })
                })
                .collect()
        };
        let mut results: Vec<(String, f64, Vec<f32>)> = Vec::new();
        // Baseline: the shared engine kernel.
        {
            let (pipe, _) = pl.matvec_pipeline_for(tllm_gguf::GgmlType::Q8_0, n_in).unwrap();
            let (gx, gy) = pl.matvec_groups_for(tllm_gguf::GgmlType::Q8_0, n_out, n_in);
            let prm = MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: 1, out_tile_x: gx, w_off: 0 };
            let pb = dev.buf(bytemuck::bytes_of(&prm), false);
            let bgs = mk_bgs(&pl.layout_ro_ro_rw, &pb);
            let us = time_dispatches(&dev, pipe, &bgs, (gx, gy, 1), n);
            results.push(("engine".into(), us, dev.read(&ob, n_out)));
        }
        for (t, unroll) in [(16u32, 1u32), (32, 1), (64, 1), (128, 1), (256, 1), (64, 2), (128, 2), (256, 2)] {
            if (t / 4) as usize > n_in / 32 * 2 {
                continue;
            }
            let pipe = dev.pipeline(&q4_q8_matvec_wgsl(t, unroll), &pl.layout_ro_ro_rw);
            let rows_per_wg = 256 / t;
            let groups = (n_out as u32).div_ceil(rows_per_wg);
            let (gx, gy) = crate::shaders::tiled_workgroups(groups, 65535);
            let prm = MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: 1, out_tile_x: gx, w_off: 0 };
            let pb = dev.buf(bytemuck::bytes_of(&prm), false);
            let bgs = mk_bgs(&pl.layout_ro_ro_rw, &pb);
            let us = time_dispatches(&dev, &pipe, &bgs, (gx, gy, 1), n);
            results.push((format!("T{t}u{unroll}"), us, dev.read(&ob, n_out)));
        }
        let base = results[0].2.clone();
        let bytes = wbytes.len() as f64;
        println!("== {what}: {n_out} x {n_in} ({:.2} MB)", bytes / 1e6);
        let mut best = f64::MAX;
        for (name, us, out) in &results {
            let err = out.iter().zip(&base).map(|(a, b)| (a - b).abs() / (b.abs() + 1.0)).fold(0.0f32, f32::max);
            println!("  {name:<8} {us:>8.2} us  {:>6.1} GB/s  maxrel {err:.1e}", bytes / (us * 1e-6) / 1e9);
            if name != "engine" {
                best = best.min(*us);
            }
        }
        total_old += results[0].1 * count as f64;
        total_best += best.min(results[0].1) * count as f64;
    }
    println!("per-token Q8_0 projections: engine {:.2} ms, best candidate {:.2} ms", total_old / 1e3, total_best / 1e3);
}
