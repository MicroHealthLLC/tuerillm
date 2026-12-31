//! Host-memory expert tier for split MoE layers on discrete GPUs: GPU-side expert-id -> VRAM-slot translation
//! and zero-copy serving of the experts that have no slot.
//!
//! A split layer keeps `slots` experts in a VRAM arena ([`crate::expert_arena`]). The old decode path read
//! the routing back after every split layer (one host turn per layer), copied the missing experts in and
//! waited. Here the whole token is one command buffer:
//!
//! * every routed expert bank also exists as a host-visible `STORAGE` buffer in system RAM ([`HostBank`], needs
//!   `MAPPABLE_PRIMARY_BUFFERS`; the 256 MiB BAR of a consumer NVIDIA card cannot hold it, so it lands in RAM);
//! * a per-layer device table `slot_tab[expert] -> slot | u32::MAX` mirrors the host policy ([`ExpertSlots`]);
//! * [`TIER_TRANSLATE_WGSL`] reads the router's picks and writes four job tables, resident (arena binding, slot
//!   ids) and missing (host binding, expert ids), each for gate/up and for down, plus the indirect dispatch
//!   arguments, so the single `MUL_MAT_ID` kernel family runs once over each tier with only its own jobs;
//! * the picks of every split layer are logged on the GPU; after the token the host reads the log, updates its
//!   counts, and promotes the experts that missed into VRAM slots with a GPU-side `copy_buffer_to_buffer` from the
//!   host bank (PCIe DMA, no host memcpy), submitted at once so it runs while the host samples and embeds the next
//!   token. Misses of the current token are therefore served by direct PCIe reads and resident the next token.
//!
//! Output is bit-identical to a fully resident run: the same kernels read the same bytes, only the binding
//! differs. On unified-memory GPUs (Apple, AMD APU, Intel iGPU) there is no PCIe tier to hide: banks are single
//! views of host-visible memory and the split never happens, so this module stays off there; the per-token host
//! turn costs it removes are the same ones.

use crate::backend::GpuExpertBank;

/// Words of one grouped job record, see [`crate::moe_shaders::MOE_JOB_STRIDE`].
const JOB_WORDS: u32 = 10;
/// Most routed experts per token the translate kernel handles.
pub(crate) const MAX_TOP_K: usize = 64;
/// Bytes between the four job tables inside the shared job buffer (a binding offset must be 256-aligned).
pub(crate) const TABLE_BYTES: u64 = 4096;
/// `TLLM_TIER_TRACE=1`: print `label` with the seconds since the first mark (load-phase timing).
pub(crate) fn mark(label: &str) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let t0 = *START.get_or_init(std::time::Instant::now);
    if std::env::var_os("TLLM_TIER_TRACE").is_some() {
        eprintln!("load phase: {label} at {:.1}s", t0.elapsed().as_secs_f32());
    }
}

/// `TLLM_HOST_TIER=0` turns the host tier off (old per-layer readback path).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_HOST_TIER").is_ok_and(|v| v == "0"))
}

/// One expert bank mirrored in host memory: expert `e` at byte `e * stride`.
///
/// Preferred form: anonymous (cached, pageable-looking) RAM that the driver imports as a storage buffer
/// ([`crate::host_import`]). It is filled with large parallel `pread`s straight from the model file, so the load
/// costs about one pass over the data. The fallback is a `MAP_WRITE` storage buffer filled by `memcpy`, which on
/// NVIDIA lands in pinned write-combined memory and costs minutes of system time.
pub(crate) struct HostBank {
    pub(crate) buf: wgpu::Buffer,
    pub(crate) stride: usize,
    /// The whole buffer as a kernel weight binding (offset 0).
    pub(crate) view: crate::wview::WeightView,
    /// The imported pages; declared after `buf` so the buffer goes first.
    _mem: Option<memmap2::MmapMut>,
}

/// Bytes per positioned read while filling a bank.
const FILL_CHUNK: usize = 32 << 20;

impl HostBank {
    /// The bank is imported anonymous memory (the fast path).
    pub(crate) fn imported(&self) -> bool {
        self._mem.is_some()
    }

    /// Mirror the whole bank (`n_experts` experts of the GGUF tensor `t`) packed like the arena slots.
    /// `None` when the adapter cannot map storage buffers or the bank exceeds a binding.
    pub(crate) fn build(
        device: &wgpu::Device,
        bank: &GpuExpertBank,
        gguf: &tllm_gguf::Gguf,
        t: &tllm_gguf::TensorInfo,
        n_experts: usize,
        max_binding: u64,
    ) -> Option<Self> {
        if !device.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) {
            return None;
        }
        let exp_bytes = bank.ty.bytes_for(bank.n_in as u64) * bank.n_out;
        let size = (n_experts * bank.exp_stride_bytes) as u64;
        if size == 0 || size > max_binding || t.n_bytes() < n_experts * exp_bytes {
            return None;
        }
        if let Some(b) = Self::import(device, bank, gguf, t, n_experts, exp_bytes) {
            return Some(b);
        }
        let full = gguf.tensor_bytes(t).ok()?;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("host-expert-bank"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let mut m = buf.slice(..).get_mapped_range_mut();
            for e in 0..n_experts {
                let src = &full[e * exp_bytes..(e + 1) * exp_bytes];
                let mut dst = m.slice(e * bank.exp_stride_bytes..(e + 1) * bank.exp_stride_bytes);
                dst.copy_from_slice(&bank.pack_expert(e, src));
            }
        }
        buf.unmap();
        Some(Self {
            view: crate::wview::WeightView::whole(buf.clone()),
            buf,
            stride: bank.exp_stride_bytes,
            _mem: None,
        })
    }

    /// Anonymous memory filled from the file and imported into the device, see the type docs.
    fn import(
        device: &wgpu::Device,
        bank: &GpuExpertBank,
        gguf: &tllm_gguf::Gguf,
        t: &tllm_gguf::TensorInfo,
        n_experts: usize,
        exp_bytes: usize,
    ) -> Option<Self> {
        let align = crate::host_import::align(device)?;
        let stride = bank.exp_stride_bytes;
        let size = (n_experts * stride).div_ceil(align) * align;
        if size as u64 > device.limits().max_buffer_size {
            return None;
        }
        let mut mem = memmap2::MmapMut::map_anon(size).ok()?;
        let per = (FILL_CHUNK / exp_bytes).max(1);
        let mut scratch = if stride == exp_bytes { Vec::new() } else { vec![0u8; per * exp_bytes] };
        for e0 in (0..n_experts).step_by(per) {
            let n = per.min(n_experts - e0);
            if stride == exp_bytes {
                gguf.read_into(t, e0 * exp_bytes, &mut mem[e0 * stride..(e0 + n) * stride]).ok()?;
            } else {
                gguf.read_into(t, e0 * exp_bytes, &mut scratch[..n * exp_bytes]).ok()?;
                for i in 0..n {
                    let src = &scratch[i * exp_bytes..(i + 1) * exp_bytes];
                    mem[(e0 + i) * stride..(e0 + i + 1) * stride].copy_from_slice(&bank.pack_expert(e0 + i, src));
                }
            }
        }
        let buf = crate::host_import::import(device, mem.as_ptr(), size)?;
        Some(Self { view: crate::wview::WeightView::whole(buf.clone()), buf, stride, _mem: Some(mem) })
    }
}

/// Mirror the banks of split layers in imported host RAM and register them as the copy source of
/// [`crate::expert_arena`]'s demand copies (graphs that keep the per-layer host turn, e.g. NemoChonk): the slot copies
/// become batched GPU DMA instead of `write_buffer` from the mapped file. `layers` holds `(n_experts, bank names)`.
/// Banks that cannot be imported stay on the old path. Returns the number of banks mirrored.
pub(crate) fn mirror_banks(
    inner: &crate::cpu::CpuGgufBackend,
    accel: &crate::backend::WgpuAccel,
    layers: &[(usize, Vec<String>)],
) -> usize {
    if !enabled() || crate::expert_arena::cpu_overlap() {
        return 0;
    }
    let jobs: Vec<(usize, &String)> =
        layers.iter().flat_map(|(n, names)| names.iter().map(move |nm| (*n, nm))).collect();
    let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 12).min(jobs.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::atomic::AtomicUsize::new(0);
    let keep: std::sync::Mutex<Vec<HostBank>> = std::sync::Mutex::new(Vec::new());
    let gguf = &inner.gguf;
    mark("mirror banks start");
    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(n_experts, name)) = jobs.get(i) else { break };
                let (Some(bank), Ok(t)) = (accel.expert_banks.get(name.as_str()), gguf.tensor(name)) else {
                    continue;
                };
                let exp_bytes = bank.ty.bytes_for(bank.n_in as u64) * bank.n_out;
                if t.n_bytes() < n_experts * exp_bytes {
                    continue;
                }
                if let Some(hb) = HostBank::import(&accel.device, bank, gguf, t, n_experts, exp_bytes) {
                    accel
                        .host_src
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(name.clone(), (hb.buf.clone(), hb.stride));
                    done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    // The imported pages live as long as the `HostBank`; keep it for the process lifetime.
                    keep.lock().unwrap_or_else(|e| e.into_inner()).push(hb);
                }
            });
        }
    });
    mark("mirror banks end");
    // Intentionally leaked: the registry above holds buffers whose backing pages must outlive the device.
    std::mem::forget(keep);
    done.into_inner()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct TranslateParams {
    pub(crate) top_k: u32,
    pub(crate) log_off: u32,
    pub(crate) gx_gu: u32,
    pub(crate) gy_gu: u32,
    pub(crate) gx_dn: u32,
    pub(crate) gy_dn: u32,
    /// `u32` words between the four job tables.
    pub(crate) table_words: u32,
    pub(crate) _p: u32,
}

/// Routing of one decode token (`top_k` picks) onto the two tiers. Tables inside `jobs`: 0 = resident gate/up,
/// 1 = resident down, 2 = missing gate/up, 3 = missing down. `args` holds the four indirect `(gx, gy, jobs)`
/// triples at word 0, 3, 6, 9. `log` receives each pick's expert id at `log_off + k`.
pub(crate) const TIER_TRANSLATE_WGSL: &str = r#"
struct Params {
    top_k: u32,
    log_off: u32,
    gx_gu: u32,
    gy_gu: u32,
    gx_dn: u32,
    gy_dn: u32,
    table_words: u32,
    _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<storage, read> slot_tab: array<u32>;
@group(0) @binding(3) var<storage, read_write> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: array<u32>;
@group(0) @binding(5) var<storage, read_write> log: array<u32>;

fn put(tbl: u32, idx: u32, exp: u32, x_row: u32, out_slot: u32) {
    let jb = tbl * params.table_words + idx * 10u;
    jobs[jb] = exp;
    jobs[jb + 1u] = 1u;
    jobs[jb + 2u] = x_row;
    jobs[jb + 3u] = 0u;
    jobs[jb + 4u] = 0u;
    jobs[jb + 5u] = 0u;
    jobs[jb + 6u] = out_slot;
    jobs[jb + 7u] = 0u;
    jobs[jb + 8u] = 0u;
    jobs[jb + 9u] = 0u;
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    var nh = 0u;
    var nm = 0u;
    for (var k: u32 = 0u; k < params.top_k; k = k + 1u) {
        let e = route[k * 2u];
        log[params.log_off + k] = e;
        let s = slot_tab[e];
        if (s != 0xffffffffu) {
            put(0u, nh, s, 0u, k);
            put(1u, nh, s, k, k);
            nh = nh + 1u;
        } else {
            put(2u, nm, e, 0u, k);
            put(3u, nm, e, k, k);
            nm = nm + 1u;
        }
    }
    args[0] = params.gx_gu; args[1] = params.gy_gu; args[2] = nh;
    args[3] = params.gx_dn; args[4] = params.gy_dn; args[5] = nh;
    args[6] = params.gx_gu; args[7] = params.gy_gu; args[8] = nm;
    args[9] = params.gx_dn; args[10] = params.gy_dn; args[11] = nm;
}
"#;

const _: () = assert!(MAX_TOP_K as u64 * JOB_WORDS as u64 * 4 <= TABLE_BYTES);

/// Pipeline + layout of the translate kernel.
pub(crate) struct TierPipes {
    pub(crate) translate: wgpu::ComputePipeline,
    pub(crate) layout: wgpu::BindGroupLayout,
}

impl TierPipes {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let entry = |b: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tier-translate"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, ro),
                entry(2, ro),
                entry(3, rw),
                entry(4, rw),
                entry(5, rw),
            ],
        });
        let module = crate::device::create_module(
            device,
            wgpu::ShaderModuleDescriptor {
                label: Some("tier-translate"),
                source: wgpu::ShaderSource::Wgsl(TIER_TRANSLATE_WGSL.into()),
            },
        );
        let pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tier-translate"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let translate = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tier-translate"),
            layout: Some(&pll),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { translate, layout }
    }
}

/// The host tier of one split MoE layer.
pub(crate) struct TierLayer {
    /// Position among the tiered layers (index into the pick log).
    pub(crate) ord: usize,
    pub(crate) top_k: usize,
    pub(crate) gate: HostBank,
    pub(crate) up: HostBank,
    pub(crate) down: HostBank,
    /// Device copy of the slot table: expert -> arena slot or `u32::MAX`.
    pub(crate) slot_tab: wgpu::Buffer,
    /// What `slot_tab` holds now (diffed against the host policy before every decode token).
    pub(crate) shadow: std::sync::Mutex<Vec<u32>>,
}

/// Everything the tiered decode path needs: pipelines, shared scratch and one [`TierLayer`] per tiered layer.
pub(crate) struct TierState {
    pub(crate) pipes: TierPipes,
    /// Per physical layer.
    pub(crate) layers: Vec<Option<TierLayer>>,
    /// The four job tables, `TABLE_BYTES` apart.
    pub(crate) jobs: wgpu::Buffer,
    /// Bindings of the four tables.
    pub(crate) tables: [crate::wview::WeightView; 4],
    /// Four indirect `(gx, gy, jobs)` triples.
    pub(crate) args: wgpu::Buffer,
    /// Expert id of every pick of every tiered layer for the token (`log_stride` words per layer).
    pub(crate) log: wgpu::Buffer,
    pub(crate) log_staging: wgpu::Buffer,
    pub(crate) log_stride: usize,
    pub(crate) n_tiered: usize,
}

impl TierState {
    /// Mirror every split layer's banks in host memory. `None` when no layer qualifies.
    pub(crate) fn build(
        inner: &crate::cpu::CpuGgufBackend,
        accel: &crate::backend::WgpuAccel,
        desc: &crate::cpu::DecodeDesc,
        moe_hot: &[usize],
    ) -> Option<Self> {
        use crate::cpu::DecodeFfn;
        if !enabled() || crate::expert_arena::cpu_overlap() {
            return None;
        }
        let device = &accel.device;
        let max_bind = accel.max_single_buf;
        mark("tier build start");
        let t_build = std::time::Instant::now();
        // Layers that qualify, built in parallel: every bank is a large file read plus a driver import.
        struct Job<'a> {
            il: usize,
            n_experts: usize,
            top_k: usize,
            names: [&'a String; 3],
        }
        let mut jobs: Vec<Job> = Vec::new();
        for (il, l) in desc.layers.iter().enumerate() {
            if let DecodeFfn::Moe { n_experts, top_k, gate_exps, up_exps, down_exps, .. } = &l.ffn {
                let hot = moe_hot[il];
                if hot != usize::MAX && hot > 0 && *top_k <= MAX_TOP_K && !gate_exps.is_empty() {
                    jobs.push(Job { il, n_experts: *n_experts, top_k: *top_k, names: [gate_exps, up_exps, down_exps] });
                }
            }
        }
        let gguf = &inner.gguf;
        let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 12).min(jobs.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let built: std::sync::Mutex<Vec<Option<TierLayer>>> =
            std::sync::Mutex::new((0..jobs.len()).map(|_| None).collect());
        std::thread::scope(|sc| {
            for _ in 0..n_threads {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(j) = jobs.get(i) else { break };
                    let layer = Self::build_layer(gguf, accel, device, max_bind, j.n_experts, j.top_k, j.names);
                    built.lock().unwrap_or_else(|e| e.into_inner())[i] = layer;
                });
            }
        });
        let mut layers: Vec<Option<TierLayer>> = desc.layers.iter().map(|_| None).collect();
        let mut ord = 0usize;
        let mut log_stride = 1usize;
        for (j, layer) in jobs.iter().zip(built.into_inner().unwrap_or_else(|e| e.into_inner())) {
            if let Some(mut tl) = layer {
                tl.ord = ord;
                ord += 1;
                log_stride = log_stride.max(j.top_k);
                layers[j.il] = Some(tl);
            }
        }
        if ord == 0 {
            return None;
        }
        {
            // Let the per-layer (prefill / verify) path copy experts from these mirrors with GPU DMA.
            let mut reg = accel.host_src.write().unwrap_or_else(|e| e.into_inner());
            for j in &jobs {
                if let Some(tl) = &layers[j.il] {
                    for (name, hb) in j.names.iter().zip([&tl.gate, &tl.up, &tl.down]) {
                        reg.insert((*name).clone(), (hb.buf.clone(), hb.stride));
                    }
                }
            }
        }
        let jobs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tier_jobs"),
            size: 4 * TABLE_BYTES,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let tables = std::array::from_fn(|i| {
            crate::wview::WeightView::at(jobs.clone(), i as u64 * TABLE_BYTES, TABLE_BYTES, 256)
        });
        let args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tier_args"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let log_bytes = (ord * log_stride * 4) as u64;
        let log = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tier_log"),
            size: log_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let log_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tier_log_staging"),
            size: log_bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let n_import = layers
            .iter()
            .flatten()
            .map(|l| [&l.gate, &l.up, &l.down].iter().filter(|b| b.imported()).count())
            .sum::<usize>();
        tracing::info!(layers = ord, "host expert tier: GPU-side slot translation, misses read over PCIe");
        if std::env::var_os("TLLM_TIER_TRACE").is_some() {
            eprintln!(
                "tier build: {ord} layers, {n_import}/{} banks imported as host memory, {:.1}s",
                ord * 3,
                t_build.elapsed().as_secs_f32()
            );
        }
        mark("tier build end");
        Some(Self {
            pipes: TierPipes::new(device),
            layers,
            jobs,
            tables,
            args,
            log,
            log_staging,
            log_stride,
            n_tiered: ord,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_layer(
        gguf: &tllm_gguf::Gguf,
        accel: &crate::backend::WgpuAccel,
        device: &wgpu::Device,
        max_bind: u64,
        n_experts: usize,
        top_k: usize,
        names: [&String; 3],
    ) -> Option<TierLayer> {
        let mut banks = Vec::with_capacity(3);
        for name in names {
            let bank = accel.expert_banks.get(name.as_str())?;
            let t = gguf.tensor(name).ok()?;
            banks.push(HostBank::build(device, bank, gguf, t, n_experts, max_bind)?);
        }
        let (g, u) = (accel.expert_banks.get(names[0].as_str())?, accel.expert_banks.get(names[1].as_str())?);
        if g.ty != u.ty || g.n_in != u.n_in || g.n_out != u.n_out {
            return None;
        }
        let down = banks.pop()?;
        let up = banks.pop()?;
        let gate = banks.pop()?;
        let slot_tab = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tier_slot_tab"),
            size: (n_experts * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Some(TierLayer {
            // Position among the tiered layers, assigned by the caller once all layers are built.
            ord: 0,
            top_k,
            gate,
            up,
            down,
            slot_tab,
            // Never uploaded yet: the first sync writes the whole table.
            shadow: std::sync::Mutex::new(vec![0xdead_beef; n_experts]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translate_kernel_validates() {
        let module = naga::front::wgsl::parse_str(TIER_TRANSLATE_WGSL).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .expect("validate");
    }
}
