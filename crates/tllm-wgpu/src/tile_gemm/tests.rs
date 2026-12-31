use super::*;
use crate::moe_shaders::{moe_expert_stride, MulMatIdParams, TILED_TYPES};
use crate::shaders::iq_test_util::*;
use crate::shaders::WgpuComputePipelines;
use wgpu::util::DeviceExt;

fn validate(name: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("WGSL validation failed for {name}:\n{e:#?}"));
}

#[test]
fn tiled_moe_kernels_parse_and_validate_with_naga() {
    validate("MOE_TILE_JOBS_WGSL", MOE_TILE_JOBS_WGSL);
    for cfg in [
        TileCfg { bm: 32, bn: 64, tm: 4, tn: 4 },
        TileCfg { bm: 64, bn: 128, tm: 8, tn: 8 },
        TileCfg { bm: 32, bn: 128, tm: 4, tn: 8 },
    ] {
        for ty in TILED_TYPES {
            if let Some(src) = moe_tile_gemm_wgsl(ty, cfg) {
                validate(&format!("tile {ty:?} {cfg:?}"), &src);
            }
        }
    }
}

/// Route `n_tokens * top_k` slots over 5 experts, sort + tile them on the GPU, run the tiled GEMM through the
/// indirect dispatch and compare every output slot with CPU dequant + dot (`x_div_is_topk`: gate/up style,
/// otherwise down style).
#[allow(clippy::too_many_arguments)]
fn run_tiled_case(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipes: &WgpuComputePipelines,
    ty: GgmlType,
    n_in: usize,
    n_out: usize,
    n_tokens: usize,
    top_k: usize,
    x_div_is_topk: bool,
    v: usize,
    seed: &mut u64,
) -> f32 {
    let n_exp = 5usize;
    let n_slots = n_tokens * top_k;
    let row_bytes = ty.bytes_for(n_in as u64);
    let exp_bytes = row_bytes * n_out;
    let exp_stride = moe_expert_stride(ty, exp_bytes);
    let ex_scale = |e: usize| if ty == GgmlType::NVFP4 { 0.5 + 0.75 * e as f32 } else { 1.0 };
    let mut experts = Vec::new();
    let mut bank = vec![0u8; n_exp * exp_stride];
    for e in 0..n_exp {
        let mut w = Vec::new();
        for _ in 0..n_out {
            w.extend_from_slice(&random_blocks(ty, n_in, seed));
        }
        bank[e * exp_stride..e * exp_stride + exp_bytes].copy_from_slice(&w);
        if ty == GgmlType::NVFP4 {
            bank[e * exp_stride + exp_bytes..e * exp_stride + exp_bytes + 4]
                .copy_from_slice(&ex_scale(e).to_le_bytes());
        }
        experts.push(w);
    }
    let w_buf = upload_at_offset(device, "tile_bank", &bank, 352);
    // Skewed routing: expert 0 gets many slots (several tiles), expert 4 none.
    let mut route = Vec::new();
    let mut slot_exp = Vec::new();
    for _ in 0..n_slots {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = (*seed >> 33) % 10;
        let e = [0usize, 0, 0, 0, 1, 1, 2, 2, 3, 3][r as usize];
        slot_exp.push(e);
        route.extend_from_slice(&[e as u32, 0]);
    }
    let n_x_rows = if x_div_is_topk { n_tokens } else { n_slots };
    let x_div = if x_div_is_topk { top_k } else { 1 };
    let x: Vec<f32> = (0..n_x_rows * n_in).map(|_| rnd(seed) * 2.0).collect();

    let bm = pipes.moe.tile_bm(v);
    let mt = max_tiles(n_slots, n_exp, bm);
    let jobs_words = tile_jobs_words(n_slots, n_exp, bm);
    let (gx, gy) = pipes.moe.tile_groups(n_out, pipes.max_workgroups_per_dim, v);
    let jp = [n_slots as u32, n_exp as u32, bm, mt as u32, gx, gy, gx, gy];
    let prm = MulMatIdParams {
        n_in: n_in as u32,
        n_out: n_out as u32,
        n_groups: 0,
        out_tile_x: gx,
        exp_stride_bytes: exp_stride as u32,
        w_off: w_buf.w_off(),
        _p2: x_div as u32,
        _p3: (mt * TILE_REC) as u32,
    };
    let mk = |label, contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
    };
    let jp_buf = mk("jp", bytemuck::bytes_of(&jp), wgpu::BufferUsages::UNIFORM);
    let p_buf = mk("p", bytemuck::bytes_of(&prm), wgpu::BufferUsages::UNIFORM);
    let x_buf = mk("x", bytemuck::cast_slice(&x), wgpu::BufferUsages::STORAGE);
    let route_buf = mk("route", bytemuck::cast_slice(&route), wgpu::BufferUsages::STORAGE);
    let mkrw = |label, bytes: u64, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let jobs_buf = mkrw("jobs", (jobs_words * 4) as u64, wgpu::BufferUsages::STORAGE);
    let args_buf = mkrw("args", 32, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT);
    let out_bytes = (n_slots * n_out * 4) as u64;
    let out_buf = mkrw("out", out_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let stg = mkrw("stg", out_bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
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
    let pipe = pipes.moe.tiled_pipeline(ty, n_in, v).expect("tiled pipeline");
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipes.moe.tile_jobs);
        pass.set_bind_group(0, &bg_jobs, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups_indirect(&args_buf, 0);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &stg, 0, out_bytes);
    queue.submit(Some(enc.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    stg.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let gpu: Vec<f32> = bytemuck::cast_slice(&stg.slice(..).get_mapped_range()).to_vec();
    stg.unmap();

    let mut max_rel = 0.0f32;
    let mut deq = vec![0.0f32; n_in];
    let mut deq_rows: Vec<Vec<Vec<f32>>> = vec![];
    for w in &experts {
        let mut rows = vec![];
        for o in 0..n_out {
            tllm_core::ops::dequant_gguf_row(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq).unwrap();
            rows.push(deq.clone());
        }
        deq_rows.push(rows);
    }
    for (slot, &e) in slot_exp.iter().enumerate() {
        let xr = slot / x_div;
        let xrow = &x[xr * n_in..(xr + 1) * n_in];
        for o in 0..n_out {
            let d = &deq_rows[e][o];
            let cpu: f32 = d.iter().zip(xrow).map(|(a, b)| a * b).sum::<f32>() * ex_scale(e);
            let scale: f32 = d.iter().zip(xrow).map(|(a, b)| (a * b).abs()).sum::<f32>() * ex_scale(e).abs();
            let g = gpu[slot * n_out + o];
            let err = rel_err(g, cpu, scale);
            max_rel = max_rel.max(err);
            // Tensor-core kernels stage f16 operands (variant 1 on cooperative-matrix devices).
            let tol = if v == 1 && crate::device::coopmat_enabled(device) { 3e-3 } else { 1e-3 };
            assert!(err <= tol, "{ty:?} slot={slot} e={e} o={o}: gpu={g} cpu={cpu} rel={err}");
        }
    }
    max_rel
}

#[test]
fn tiled_moe_gemm_matches_cpu_dequant_dot() {
    let Some((device, queue)) = test_device() else {
        return;
    };
    let pipes = WgpuComputePipelines::compile(&device);
    let mut seed = 0x7111_ed00u64;
    for ty in TILED_TYPES {
        if !has_tiled_moe(ty, 512) {
            continue;
        }
        let a = run_tiled_case(&device, &queue, &pipes, ty, 512, 70, 19, 2, true, 0, &mut seed);
        let b = run_tiled_case(&device, &queue, &pipes, ty, 512, 9, 5, 3, false, 0, &mut seed);
        // Large-BM variant: 150 slots over 5 experts (several partial 64-row tiles).
        let c = run_tiled_case(&device, &queue, &pipes, ty, 512, 70, 75, 2, true, 1, &mut seed);
        eprintln!("tiled mul_mat_id {ty:?}: max rel err gate/up-style={a:e} down-style={b:e} bm64={c:e}");
    }
}

#[test]
fn dense_tiled_gemm_kernels_validate_with_naga() {
    for ty in TILED_TYPES {
        if let Some(src) = dense_tile_gemm_wgsl(ty, dense_cfg()) {
            validate(&format!("dense tile {ty:?}"), &src);
        }
    }
}

/// Dense prefill GEMM (`matmul_packed` with >= GEMM_MIN_ROWS rows -> generated tiled kernel) for every type, at a
/// partial row tile (70 rows) and a partial output tile (37 outputs), vs CPU dequant + dot.
#[test]
fn dense_tiled_gemm_matches_cpu_dequant_dot() {
    let Some((device, queue)) = test_device() else {
        return;
    };
    let pipes = WgpuComputePipelines::compile(&device);
    let mut seed = 0xd3a5_0001u64;
    let (n_in, n_out, n_rows) = (512usize, 37usize, 70usize);
    for ty in TILED_TYPES {
        assert!(has_tiled_moe(ty, n_in), "{ty:?}");
        assert!(pipes.gemm_pipeline(ty, n_in).is_some(), "{ty:?}");
        let row_bytes = ty.bytes_for(n_in as u64);
        let mut w = Vec::new();
        for _ in 0..n_out {
            w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
        }
        let buf = upload_at_offset(&device, "dense_tile", &w, 352);
        let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
        let gpu = pipes.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, n_rows).unwrap();
        let mut deq = vec![0.0f32; n_in];
        let mut max_rel = 0.0f32;
        for o in 0..n_out {
            tllm_core::ops::dequant_gguf_row(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq).unwrap();
            for r in 0..n_rows {
                let xr = &x[r * n_in..(r + 1) * n_in];
                let cpu: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                let e = rel_err(gpu[r * n_out + o], cpu, scale);
                max_rel = max_rel.max(e);
                let tol = if crate::device::coopmat_enabled(&device) { 3e-3 } else { 1e-3 };
                assert!(e <= tol, "{ty:?} r={r} o={o}: gpu={} cpu={cpu} rel={e}", gpu[r * n_out + o]);
            }
        }
        eprintln!("dense tiled gemm {ty:?}: max rel err {max_rel:e}");
    }
}
