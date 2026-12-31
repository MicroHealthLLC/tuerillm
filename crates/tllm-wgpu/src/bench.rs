//! Kernel-only timing hooks for `examples/quant_bench.rs` (not part of the runtime path).

use anyhow::Result;
use wgpu::util::DeviceExt;

use crate::shaders::{tiled_workgroups, MatvecParams, WgpuComputePipelines, GEMM_MIN_ROWS};

impl WgpuComputePipelines {
    /// Seconds per dispatch of the production kernel for `ty` (decode matvec when `n_rows < GEMM_MIN_ROWS`, the
    /// tiled GEMM otherwise, exactly as `matmul_packed` selects), measured as `reps` back-to-back dispatches in one
    /// submission, rotating over `w_bufs` so the weights stream from DRAM instead of the L2. Returns `None` when
    /// `ty` has no kernel for `n_in`. `*kernel_name` receives `"matvec"` / `"gemm"`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn bench_matmul(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ty: tllm_gguf::GgmlType,
        w_bufs: &[wgpu::Buffer],
        n_in: usize,
        n_out: usize,
        n_rows: usize,
        reps: usize,
        kernel_name: &mut &'static str,
    ) -> Result<Option<f64>> {
        let gemm = if n_rows >= GEMM_MIN_ROWS { self.gemm_pipeline_for(ty, n_in, n_out, n_rows) } else { None };
        let (pipeline, grid, name) = if let Some(g) = gemm {
            let (gx, gy) = tiled_workgroups(
                (n_out as u32).div_ceil(self.gemm_bn_for(ty, n_out, n_rows)),
                self.max_workgroups_per_dim,
            );
            (g, (gx, gy, (n_rows as u32).div_ceil(self.gemm_bm_for(ty, n_out, n_rows))), "gemm")
        } else {
            let Some((p, rpw)) = self.matvec_pipeline_for(ty, n_in) else { return Ok(None) };
            let (gx, gy) = self.matvec_groups_for(ty, n_out, n_in);
            (p, (gx, gy, (n_rows as u32).div_ceil(rpw)), "matvec")
        };
        *kernel_name = name;
        let params = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: n_rows as u32,
            out_tile_x: grid.0,
            w_off: 0,
        };
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let x: Vec<f32> = (0..n_rows * n_in).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
        let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_x"),
            contents: bytemuck::cast_slice(&x),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_out"),
            size: (n_rows * n_out * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bgs: Vec<wgpu::BindGroup> = w_bufs
            .iter()
            .map(|w| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bench_bg"),
                    layout: &self.layout_ro_ro_rw,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: w.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
                    ],
                })
            })
            .collect();
        anyhow::ensure!(!bgs.is_empty(), "no weight buffers");
        let run = |n: usize| -> f64 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipeline);
                for i in 0..n {
                    pass.set_bind_group(0, &bgs[i % bgs.len()], &[]);
                    pass.dispatch_workgroups(grid.0, grid.1, grid.2);
                }
            }
            let t = std::time::Instant::now();
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            t.elapsed().as_secs_f64()
        };
        run(bgs.len().min(reps)); // warm-up / pipeline JIT
        let secs = run(reps);
        Ok(Some(secs / reps as f64))
    }
}
