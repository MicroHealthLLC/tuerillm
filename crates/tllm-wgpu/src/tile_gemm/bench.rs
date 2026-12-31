//! GPU throughput bench of the tiled expert GEMM (run on a real GPU:
//! `cargo test --release -p tllm-wgpu --lib tile_bench -- --ignored --nocapture`). Env: `TB_TYPE` (Q4K...),
//! `TB_CFGS` (`32x64x4x4,...`), `TB_NIN`, `TB_NOUT`, `TB_EXP`, `TB_SLOTS`.

use super::*;
use crate::moe_shaders::MulMatIdParams;
use crate::shaders::iq_test_util::*;
use crate::shaders::WgpuComputePipelines;
use wgpu::util::DeviceExt;

#[test]
#[ignore]
fn tile_bench() {
    let Some((device, queue)) = test_device() else {
        return;
    };
    let pipes = WgpuComputePipelines::compile(&device);
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n_in, n_out, n_exp, n_slots) =
        (env("TB_NIN", 2048), env("TB_NOUT", 768), env("TB_EXP", 128), env("TB_SLOTS", 4096));
    let ty = match std::env::var("TB_TYPE").unwrap_or_else(|_| "Q4K".into()).as_str() {
        "Q5K" => GgmlType::Q5K,
        "Q6K" => GgmlType::Q6K,
        "Q8_0" => GgmlType::Q8_0,
        "NVFP4" => GgmlType::NVFP4,
        "BF16" => GgmlType::BF16,
        "Q4_0" => GgmlType::Q4_0,
        "MXFP4" => GgmlType::MXFP4,
        _ => GgmlType::Q4K,
    };
    let cfgs = std::env::var("TB_CFGS").unwrap_or_else(|_| "32x64x4x4".into());
    let mut seed = 0xbe9c_0001u64;
    let row_bytes = ty.bytes_for(n_in as u64);
    let exp_bytes = row_bytes * n_out;
    let exp_stride = crate::moe_shaders::moe_expert_stride(ty, exp_bytes);
    let mut one = Vec::new();
    for _ in 0..n_out {
        one.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
    }
    let mut bank = Vec::with_capacity(n_exp * exp_stride);
    for _ in 0..n_exp {
        bank.extend_from_slice(&one);
        bank.resize(bank.len().div_ceil(exp_stride) * exp_stride, 0);
        if ty == GgmlType::NVFP4 {
            let l = bank.len();
            bank[l - 4..].copy_from_slice(&1.0f32.to_le_bytes());
        }
    }
    let w_buf = upload_at_offset(&device, "bench_bank", &bank, 0);
    let mut route = Vec::new();
    for _ in 0..n_slots {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        route.extend_from_slice(&[((seed >> 33) % n_exp as u64) as u32, 0]);
    }
    let n_tok = n_slots / 8;
    let x: Vec<f32> = (0..n_tok * n_in).map(|_| rnd(&mut seed)).collect();
    for cfg_s in cfgs.split(',') {
        let p: Vec<u32> = cfg_s.split('x').filter_map(|s| s.parse().ok()).collect();
        // `coop:BMxBNxSGMxSGN` benches the tensor-core kernel.
        let coop = cfg_s.strip_prefix("coop:").and_then(crate::coop_gemm::CoopCfg::parse);
        let p: Vec<u32> = if let Some(c) = coop { vec![c.bm, c.bn, 8, 4] } else { p };
        let cfg = TileCfg { bm: p[0], bn: p[1], tm: p[2], tn: p[3] };
        let src = match coop {
            Some(c) => crate::coop_gemm::gen(ty, false, c).unwrap(),
            None => moe_tile_gemm_wgsl(ty, cfg).unwrap(),
        };
        let label = "mul_mat_id_tile_bench";
        let module = crate::device::create_module(
            &device,
            wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(crate::wview::patch_weight_wgsl(label, &src).into_owned().into()),
            },
        );
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&pipes.layout_ro3_rw)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bm = cfg.bm;
        let mt = max_tiles(n_slots, n_exp, bm);
        let (gx, gy) = crate::shaders::tiled_workgroups(cfg.out_tiles(n_out), pipes.max_workgroups_per_dim);
        let jp = [n_slots as u32, n_exp as u32, bm, mt as u32, gx, gy, gx, gy];
        let prm = MulMatIdParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_groups: 0,
            out_tile_x: gx,
            exp_stride_bytes: exp_stride as u32,
            w_off: w_buf.w_off(),
            _p2: 8,
            _p3: (mt * TILE_REC) as u32,
        };
        let mk = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
        };
        let jp_buf = mk(bytemuck::bytes_of(&jp), wgpu::BufferUsages::UNIFORM);
        let p_buf = mk(bytemuck::bytes_of(&prm), wgpu::BufferUsages::UNIFORM);
        let x_buf = mk(bytemuck::cast_slice(&x), wgpu::BufferUsages::STORAGE);
        let route_buf = mk(bytemuck::cast_slice(&route), wgpu::BufferUsages::STORAGE);
        let mkrw = |bytes: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage, mapped_at_creation: false })
        };
        let jobs_buf = mkrw((tile_jobs_words(n_slots, n_exp, bm) * 4) as u64, wgpu::BufferUsages::STORAGE);
        let args_buf = mkrw(32, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT);
        let out_buf = mkrw((n_slots * n_out * 4) as u64, wgpu::BufferUsages::STORAGE);
        let bg_jobs = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipes.moe.layout_tile_jobs,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: jp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: route_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: args_buf.as_entire_binding() },
            ],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipes.layout_ro3_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });
        let run = |iters: usize| -> f64 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipes.moe.tile_jobs);
                pass.set_bind_group(0, &bg_jobs, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            for _ in 0..iters {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups_indirect(&args_buf, 0);
            }
            let t = std::time::Instant::now();
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            t.elapsed().as_secs_f64() / iters as f64
        };
        run(2);
        let secs = (0..env("TB_BATCHES", 7)).map(|_| run(20)).fold(f64::INFINITY, f64::min);
        let tf = 2.0 * n_slots as f64 * n_out as f64 * n_in as f64 / secs / 1e12;
        eprintln!(
            "TILE_BENCH {ty:?} {cfg_s} n_in={n_in} n_out={n_out} exp={n_exp} slots={n_slots}: {:.3} ms  {tf:.2} TFLOPS",
            secs * 1e3
        );
    }
}

/// Dense prefill GEMM bench (`TB_ROWS` rows x `TB_NIN` -> `TB_NOUT`; `TB_CFGS` as above, plus `old` = nothing).
#[test]
#[ignore]
fn dense_bench() {
    let Some((device, queue)) = test_device() else {
        return;
    };
    let pipes = WgpuComputePipelines::compile(&device);
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n_in, n_out, n_rows) = (env("TB_NIN", 2048), env("TB_NOUT", 2048), env("TB_ROWS", 512));
    let ty = match std::env::var("TB_TYPE").unwrap_or_else(|_| "Q4K".into()).as_str() {
        "Q5K" => GgmlType::Q5K,
        "Q6K" => GgmlType::Q6K,
        "Q8_0" => GgmlType::Q8_0,
        "NVFP4" => GgmlType::NVFP4,
        "BF16" => GgmlType::BF16,
        "F16" => GgmlType::F16,
        _ => GgmlType::Q4K,
    };
    let cfgs = std::env::var("TB_CFGS").unwrap_or_else(|_| "64x64x8x4".into());
    let mut seed = 0xd3a5_00beu64;
    let mut w = Vec::new();
    for _ in 0..n_out {
        w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
    }
    let w_buf = upload_at_offset(&device, "dense_bench_w", &w, 0);
    let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed)).collect();
    for cfg_s in cfgs.split(',') {
        let p: Vec<u32> = cfg_s.split('x').filter_map(|s| s.parse().ok()).collect();
        // `coop:BMxBNxSGMxSGN` benches the tensor-core kernel (cfg_s is then `coop:...`, p its numbers).
        let coop = cfg_s.strip_prefix("coop:").and_then(crate::coop_gemm::CoopCfg::parse);
        let p: Vec<u32> = if let Some(c) = coop { vec![c.bm, c.bn, 8, 4] } else { p };
        let cfg = TileCfg { bm: p[0], bn: p[1], tm: p[2], tn: p[3] };
        let src = match coop {
            Some(c) => crate::coop_gemm::gen(ty, true, c).unwrap(),
            None => dense_tile_gemm_wgsl(ty, cfg).unwrap(),
        };
        let label = "gemm_tile_bench";
        let module = crate::device::create_module(
            &device,
            wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(crate::wview::patch_weight_wgsl(label, &src).into_owned().into()),
            },
        );
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&pipes.layout_ro_ro_rw)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let (gx, gy) = crate::shaders::tiled_workgroups(cfg.out_tiles(n_out), pipes.max_workgroups_per_dim);
        let gz = (n_rows as u32).div_ceil(cfg.bm);
        let prm = [n_in as u32, n_out as u32, n_rows as u32, gx, w_buf.w_off()];
        let mk = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
        };
        let p_buf = mk(bytemuck::bytes_of(&prm), wgpu::BufferUsages::UNIFORM);
        let x_buf = mk(bytemuck::cast_slice(&x), wgpu::BufferUsages::STORAGE);
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n_rows * n_out * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipes.layout_ro_ro_rw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let run = |iters: usize| -> f64 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            for _ in 0..iters {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, gz);
            }
            let t = std::time::Instant::now();
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            t.elapsed().as_secs_f64() / iters as f64
        };
        run(2);
        // Best of several batches: the shared bench GPUs see foreign load, which only ever adds time.
        let secs = (0..env("TB_BATCHES", 7)).map(|_| run(20)).fold(f64::INFINITY, f64::min);
        let tf = 2.0 * n_rows as f64 * n_out as f64 * n_in as f64 / secs / 1e12;
        eprintln!(
            "DENSE_BENCH {ty:?} {cfg_s} n_in={n_in} n_out={n_out} rows={n_rows}: {:.3} ms  {tf:.2} TFLOPS",
            secs * 1e3
        );
    }
}
