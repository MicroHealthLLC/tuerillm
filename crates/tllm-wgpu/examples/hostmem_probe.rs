//! Developer probe: can a shader read host-visible (system RAM) storage buffers over PCIe fast enough to
//! serve expert-cache misses in place (zero-copy)? Prints GB/s for a streaming read of a device-local buffer
//! and of a `MAP_WRITE | STORAGE` buffer (needs `MAPPABLE_PRIMARY_BUFFERS`).
//!
//! `cargo run --release -p tllm-wgpu --example hostmem_probe [size_mib]`

use std::time::Instant;

use wgpu::util::DeviceExt;

const WGSL: &str = r#"
struct P { words4: u32, a: u32, b: u32, c: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> offs: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = offs[wg.x];
    var acc = vec4<u32>(0u);
    var i = lid.x;
    while (i < p.words4) {
        acc = acc ^ w[base + i];
        i = i + 256u;
    }
    out[wg.x * 256u + lid.x] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}
"#;

fn main() -> anyhow::Result<()> {
    let size_mib: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let want: usize = std::env::var("TLLM_WGPU_GPU_INDEX").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    for (i, a) in adapters.iter().enumerate() {
        eprintln!("adapter {i}: {:?}", a.get_info().name);
    }
    let adapter = adapters.into_iter().nth(want).expect("adapter");
    eprintln!("USING {:?} {:?}", adapter.get_info().name, adapter.get_info().device_type);
    anyhow::ensure!(
        adapter.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS),
        "no MAPPABLE_PRIMARY_BUFFERS"
    );
    let al = adapter.limits();
    let limits = wgpu::Limits {
        max_buffer_size: al.max_buffer_size,
        max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
        ..wgpu::Limits::default()
    };
    eprintln!("max_buffer_size={} max_binding={}", al.max_buffer_size, al.max_storage_buffer_binding_size);
    let (dev, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::MAPPABLE_PRIMARY_BUFFERS,
        required_limits: limits,
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        trace: wgpu::Trace::Off,
    }))?;
    let bytes = (size_mib << 20).min(al.max_storage_buffer_binding_size as u64) & !4095;
    let words4 = bytes / 16;
    let t = Instant::now();
    let host = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    {
        let mut m = host.slice(..).get_mapped_range_mut();
        let chunk = vec![0u8; 4096];
        for i in 0..(bytes as usize / 4096) {
            m.slice(i * 4096..(i + 1) * 4096).copy_from_slice(&chunk.iter().map(|_| i as u8).collect::<Vec<_>>());
        }
    }
    host.unmap();
    eprintln!("host buffer {} MiB created+filled in {:.2}s", bytes >> 20, t.elapsed().as_secs_f32());
    let vram = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    {
        let mut enc = dev.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&host, 0, &vram, 0, bytes);
        let t = Instant::now();
        q.submit([enc.finish()]);
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        eprintln!("host->vram copy {:.1} GB/s", bytes as f64 / t.elapsed().as_secs_f64() / 1e9);
    }
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bgl = pipe.get_bind_group_layout(0);
    let run = |name: &str, buf: &wgpu::Buffer, n_wg: u32, chunk_words4: u32, scatter: bool| {
        let n_chunks = (words4 / chunk_words4 as u64) as u32;
        let offs: Vec<u32> = (0..n_wg)
            .map(|i| {
                let c = if scatter { (i.wrapping_mul(2654435761) >> 3) % n_chunks } else { i % n_chunks };
                c * chunk_words4
            })
            .collect();
        let ob = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&offs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let pb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[chunk_words4, 0u32, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let outb = dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: n_wg as u64 * 256 * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ob.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: outb.as_entire_binding() },
            ],
        });
        let mut best = f64::MAX;
        for _ in 0..6 {
            let mut enc = dev.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(n_wg, 1, 1);
            }
            let t = Instant::now();
            q.submit([enc.finish()]);
            let _ = dev.poll(wgpu::PollType::wait_indefinitely());
            best = best.min(t.elapsed().as_secs_f64());
        }
        let total = n_wg as f64 * chunk_words4 as f64 * 16.0;
        println!("{name:40} {:7.1} MB in {:7.2} ms = {:6.1} GB/s", total / 1e6, best * 1e3, total / best / 1e9);
    };
    let n = 4096u32;
    let cw = (words4 / n as u64) as u32;
    run("vram stream whole buffer", &vram, n, cw, false);
    run("host stream whole buffer", &host, n, cw, false);
    let exp_w4 = (1_770_000u64 / 16) as u32;
    let sub = exp_w4 / 64;
    for (name, buf) in [("vram", &vram), ("host", &host)] {
        run(&format!("{name} 16 experts (64 wg each) scatter"), buf, 16 * 64, sub, true);
        run(&format!("{name} 64 experts (64 wg each) scatter"), buf, 64 * 64, sub, true);
    }
    Ok(())
}
