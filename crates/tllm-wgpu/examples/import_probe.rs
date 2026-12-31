//! Developer probe: does the Vulkan driver accept host memory for `VK_EXT_external_memory_host` import?
//! One import per process (some drivers refuse a second one), of anonymous memory or of the mapped model file.
//!
//! `cargo run --release -p tllm-wgpu --example import_probe -- model.gguf <size_mib> <anon|shared|private|privrw> [n]`
//! `n` imports of the same kind are attempted back to back (default 1).

use tllm_wgpu::host_import::{probe_align, probe_import};

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone probe tool
    let a: Vec<String> = std::env::args().collect();
    let size = a[2].parse::<usize>()? << 20;
    let kind = a[3].as_str();
    let n: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    let (info, dev, _q) = tllm_wgpu::open_bench_device()?;
    let align = probe_align(&dev);
    eprintln!("adapter {:?}; import alignment {align:?}", info.name);
    let Some(align) = align else { return Ok(()) };
    let file = std::fs::File::open(&a[1])?;
    let flen = file.metadata()?.len() as usize;
    let size = size.max(align);
    // The driver keeps what it imported: never unmap.
    let mut keep: Vec<Box<dyn std::any::Any>> = Vec::new();
    for i in 0..n {
        let off = ((flen / 4 + i * size) / align * align) as u64;
        let mk = || {
            let mut o = memmap2::MmapOptions::new();
            o.offset(off).len(size);
            o
        };
        // SAFETY: the model file is not modified while the probe runs.
        let (ptr, holder): (*const u8, Box<dyn std::any::Any>) = unsafe {
            match kind {
                "anon" => {
                    let mut m = memmap2::MmapMut::map_anon(size)?;
                    m.iter_mut().step_by(4096).for_each(|b| *b = 1);
                    (m.as_ptr(), Box::new(m))
                }
                "shared" => {
                    let m = mk().map(&file)?;
                    (m.as_ptr(), Box::new(m))
                }
                "private" => {
                    let m = mk().map_copy_read_only(&file)?;
                    (m.as_ptr(), Box::new(m))
                }
                _ => {
                    let m = mk().map_copy(&file)?;
                    (m.as_ptr(), Box::new(m))
                }
            }
        };
        let t = std::time::Instant::now();
        let ok = probe_import(&dev, ptr, size);
        eprintln!("{kind} {} MiB #{i}: {ok} ({:.2}s)", size >> 20, t.elapsed().as_secs_f32());
        keep.push(holder);
    }
    Ok(())
}
