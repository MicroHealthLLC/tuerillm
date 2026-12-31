//! Cross-platform hardware GPU & iGPU discovery via `wgpu`.
//!
//! Enumerates Apple Silicon (Metal), AMD Radeon dGPU/APU/iGPU (Vulkan/DX12),
//! Intel Arc & Iris Xe / Lunar Lake iGPU (Vulkan/DX12), and NVIDIA Vulkan/DX12
//! fallback adapters without any C++ or vendor SDK dependencies.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// PCI vendor classification for detected GPU/iGPU adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    Apple,
    Amd,
    Intel,
    Nvidia,
    Other(u32),
}

impl GpuVendor {
    pub const PCI_APPLE: u32 = 0x106B;
    pub const PCI_AMD: u32 = 0x1002;
    pub const PCI_INTEL: u32 = 0x8086;
    pub const PCI_NVIDIA: u32 = 0x10DE;

    /// Classify a vendor from its PCI vendor ID, falling back to adapter name heuristics
    /// when drivers report `0` (common on virtualized or some Metal/DX12 layers).
    pub fn classify(vendor_id: u32, name: &str) -> Self {
        match vendor_id {
            Self::PCI_APPLE => Self::Apple,
            Self::PCI_AMD => Self::Amd,
            Self::PCI_INTEL => Self::Intel,
            Self::PCI_NVIDIA => Self::Nvidia,
            other => {
                let lower = name.to_ascii_lowercase();
                if lower.contains("apple") {
                    Self::Apple
                } else if lower.contains("amd") || lower.contains("radeon") || lower.contains("ati ") {
                    Self::Amd
                } else if lower.contains("intel")
                    || lower.contains("arc ")
                    || lower.contains("iris")
                    || lower.contains("uhd graphics")
                {
                    Self::Intel
                } else if lower.contains("nvidia")
                    || lower.contains("geforce")
                    || lower.contains("rtx")
                    || lower.contains("quadro")
                {
                    Self::Nvidia
                } else {
                    Self::Other(other)
                }
            }
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Apple => "apple",
            Self::Amd => "amd",
            Self::Intel => "intel",
            Self::Nvidia => "nvidia",
            Self::Other(_) => "other",
        }
    }
}

/// Active `wgpu` graphics/compute API backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WgpuBackendKind {
    Metal,
    Vulkan,
    Dx12,
    Other,
}

impl From<wgpu::Backend> for WgpuBackendKind {
    fn from(b: wgpu::Backend) -> Self {
        match b {
            wgpu::Backend::Metal => Self::Metal,
            wgpu::Backend::Vulkan => Self::Vulkan,
            wgpu::Backend::Dx12 => Self::Dx12,
            _ => Self::Other,
        }
    }
}

/// Hardware form factor reported by `wgpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WgpuDeviceKind {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Other,
}

impl From<wgpu::DeviceType> for WgpuDeviceKind {
    fn from(dt: wgpu::DeviceType) -> Self {
        match dt {
            wgpu::DeviceType::DiscreteGpu => Self::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu => Self::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu => Self::VirtualGpu,
            wgpu::DeviceType::Cpu => Self::Cpu,
            wgpu::DeviceType::Other => Self::Other,
        }
    }
}

/// Serializable summary of one detected `wgpu` hardware adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgpuAdapterInfo {
    pub index: usize,
    pub name: String,
    pub vendor: GpuVendor,
    pub vendor_id: u32,
    pub device_id: u32,
    pub backend: WgpuBackendKind,
    pub device_type: WgpuDeviceKind,
    pub driver: String,
    pub driver_info: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u32,
    pub estimated_vram_bytes: u64,
    pub estimated_bandwidth_gbs: f64,
    pub unified_memory: bool,
}

impl WgpuAdapterInfo {
    /// True when this adapter is a real GPU/iGPU (not a software CPU rasterizer such as llvmpipe).
    ///
    /// Set `TLLM_WGPU_ALLOW_SOFTWARE=1` to also accept software rasterizers (development / CI
    /// validation of the WGSL kernels on machines without a GPU).
    pub fn is_hardware_gpu(&self) -> bool {
        if std::env::var_os("TLLM_WGPU_ALLOW_SOFTWARE").is_some_and(|v| v != "0") {
            return true;
        }
        if self.device_type == WgpuDeviceKind::Cpu {
            return false;
        }
        let lower = self.name.to_ascii_lowercase();
        !(lower.contains("llvmpipe")
            || lower.contains("lavapipe")
            || lower.contains("swiftshader")
            || lower.contains("microsoft basic render"))
    }
}

/// Peak unified memory bandwidth (GB/s) for Apple Silicon M1–M5 families.
pub fn apple_silicon_bandwidth_gbs(name: &str) -> f64 {
    let n = name.to_ascii_lowercase();
    let table: &[(&str, f64)] = &[
        // M5 family (2025/2026)
        ("m5 ultra", 1024.0),
        ("m5 max", 614.0),
        ("m5 pro", 307.0),
        ("m5", 153.6),
        // M4 family
        ("m4 ultra", 819.0),
        ("m4 max", 546.0),
        ("m4 pro", 273.0),
        ("m4", 120.0),
        // M3 family
        ("m3 ultra", 800.0),
        ("m3 max", 400.0),
        ("m3 pro", 150.0),
        ("m3", 100.0),
        // M2 family
        ("m2 ultra", 800.0),
        ("m2 max", 400.0),
        ("m2 pro", 200.0),
        ("m2", 100.0),
        // M1 family
        ("m1 ultra", 800.0),
        ("m1 max", 400.0),
        ("m1 pro", 200.0),
        ("m1", 68.25),
    ];
    for &(key, bw) in table {
        if n.contains(key) {
            return bw;
        }
    }
    120.0
}

/// Estimate peak memory bandwidth (GB/s) for non-CUDA GPUs/iGPUs.
pub fn estimate_bandwidth_gbs(vendor: GpuVendor, name: &str, device_type: WgpuDeviceKind) -> f64 {
    let n = name.to_ascii_lowercase();
    match vendor {
        GpuVendor::Apple => apple_silicon_bandwidth_gbs(name),
        GpuVendor::Amd => {
            let table: &[(&str, f64)] = &[
                ("ai pro r9700", 640.0),
                ("9070 xt", 640.0),
                ("9070", 640.0),
                ("7900 xtx", 960.0),
                ("7900 xt", 800.0),
                ("7900 gre", 576.0),
                ("7800 xt", 624.0),
                ("7700 xt", 432.0),
                ("7600", 288.0),
                ("6950 xt", 576.0),
                ("6900 xt", 512.0),
                ("6800", 512.0),
                ("6700", 384.0),
                ("8060s", 256.0), // Strix Halo Ryzen AI Max+ 395 unified 256-bit LPDDR5X
                ("8050s", 256.0),
                ("strix halo", 256.0),
                ("890m", 120.0),
                ("780m", 100.0),
            ];
            for &(k, bw) in table {
                if n.contains(k) {
                    return bw;
                }
            }
            if device_type == WgpuDeviceKind::IntegratedGpu {
                90.0
            } else {
                448.0
            }
        }
        GpuVendor::Intel => {
            let table: &[(&str, f64)] = &[
                ("b70", 512.0),
                ("b580", 456.0),
                ("b570", 380.0),
                ("a770", 560.0),
                ("a750", 512.0),
                ("a580", 512.0),
                ("a380", 186.0),
                ("arc 140v", 136.0), // Lunar Lake LPDDR5X-8533
                ("arc 130v", 136.0),
                ("lunar lake", 136.0),
                ("iris xe", 68.0),
            ];
            for &(k, bw) in table {
                if n.contains(k) {
                    return bw;
                }
            }
            if device_type == WgpuDeviceKind::IntegratedGpu {
                80.0
            } else {
                380.0
            }
        }
        GpuVendor::Nvidia => {
            let table: &[(&str, f64)] = &[
                ("5090", 1792.0),
                ("5080", 960.0),
                ("4090", 1008.0),
                ("4080", 717.0),
                ("4070", 504.0),
                ("4060", 272.0),
                ("3090", 936.0),
                ("3080", 760.0),
                ("3070", 448.0),
                ("3060", 360.0),
            ];
            for &(k, bw) in table {
                if n.contains(k) {
                    return bw;
                }
            }
            400.0
        }
        GpuVendor::Other(_) => {
            if device_type == WgpuDeviceKind::IntegratedGpu {
                64.0
            } else {
                200.0
            }
        }
    }
}

/// Conservative VRAM / unified-memory budget estimation from adapter limits and device metadata.
///
/// `wgpu` intentionally hides raw OS memory queries behind `Limits::max_buffer_size`, so we
/// combine `max_buffer_size`, vendor/model heuristics, and unified-memory detection to provide
/// a safe default VRAM budget for Strata/LocalMaxxer tiered placement.
pub fn estimate_vram_bytes(
    vendor: GpuVendor,
    name: &str,
    device_type: WgpuDeviceKind,
    max_buffer_size: u64,
) -> (u64, bool) {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let n = name.to_ascii_lowercase();
    let unified = vendor == GpuVendor::Apple
        || device_type == WgpuDeviceKind::IntegratedGpu
        || n.contains("strix halo")
        || n.contains("8060s")
        || n.contains("8050s")
        || n.contains("lunar lake")
        || n.contains("140v")
        || n.contains("130v");

    if let Some(bytes) = named_vram_bytes(vendor, name) {
        return (bytes, unified);
    }

    // Fall back to `max_buffer_size` (on Metal, macOS exposes ~66-75% of unified RAM as max buffer /
    // recommended working set for Apple Silicon, and ~1.5 GiB for Intel Mac iGPUs — preserve that
    // directly instead of over-clamping small iGPUs up to 2 GiB).
    let est =
        if unified { max_buffer_size.clamp(512 * MIB, 192 * GIB) } else { max_buffer_size.clamp(512 * MIB, 64 * GIB) };
    (est, unified)
}

/// VRAM of known discrete desktop/workstation GPUs by name. `None` when unknown: wgpu exposes no
/// memory size, and its `max_buffer_size` is a per-buffer limit (Metal `maxBufferLength`, 2 GiB on
/// Mesa, `u64::MAX` on NVIDIA), not a memory budget, so callers should prefer the OS-detected VRAM.
pub fn named_vram_bytes(vendor: GpuVendor, name: &str) -> Option<u64> {
    const GIB: u64 = 1 << 30;
    let n = name.to_ascii_lowercase();
    let named_gib: Option<u64> = if vendor == GpuVendor::Amd {
        if n.contains("ai pro r9700")
            || n.contains("w7900")
            || n.contains("w6800x")
            || n.contains("w6900x")
            || n.contains("vega ii")
        {
            Some(32)
        } else if n.contains("7900 xtx") {
            Some(24)
        } else if n.contains("7900 xt") {
            Some(20)
        } else if n.contains("9070")
            || n.contains("7900 gre")
            || n.contains("7800 xt")
            || n.contains("6950")
            || n.contains("6900")
            || n.contains("6800")
        {
            Some(16)
        } else if n.contains("7700 xt") || n.contains("6700") {
            Some(12)
        } else if n.contains("7600")
            || n.contains("6600")
            || n.contains("5700 xt")
            || n.contains("vega 64")
            || n.contains("vega 56")
            || n.contains("rx 580")
        {
            Some(8)
        } else {
            None
        }
    } else if vendor == GpuVendor::Intel {
        if n.contains("b70") {
            Some(24)
        } else if n.contains("a770") && n.contains("16") {
            Some(16)
        } else if n.contains("b580") {
            Some(12)
        } else if n.contains("b570") {
            Some(10)
        } else if n.contains("a770") || n.contains("a750") || n.contains("a580") {
            Some(8)
        } else if n.contains("a380") {
            Some(6)
        } else {
            None
        }
    } else {
        None
    };

    named_gib.map(|g| g * GIB)
}

fn hardware_backends() -> wgpu::Backends {
    wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12
}

fn adapter_to_info(index: usize, adapter: &wgpu::Adapter) -> WgpuAdapterInfo {
    let raw = adapter.get_info();
    let limits = adapter.limits();
    let vendor = GpuVendor::classify(raw.vendor, &raw.name);
    let backend = WgpuBackendKind::from(raw.backend);
    let device_type = WgpuDeviceKind::from(raw.device_type);
    let (mut estimated_vram_bytes, unified_memory) =
        estimate_vram_bytes(vendor, &raw.name, device_type, limits.max_buffer_size);
    // Development override (e.g. to exercise full GPU placement on a software rasterizer).
    if let Some(gib) = std::env::var("TLLM_WGPU_VRAM_GIB").ok().and_then(|v| v.parse::<u64>().ok()) {
        estimated_vram_bytes = gib << 30;
    }
    let estimated_bandwidth_gbs = estimate_bandwidth_gbs(vendor, &raw.name, device_type);

    WgpuAdapterInfo {
        index,
        name: raw.name,
        vendor,
        vendor_id: raw.vendor,
        device_id: raw.device,
        backend,
        device_type,
        driver: raw.driver,
        driver_info: raw.driver_info,
        max_buffer_size: limits.max_buffer_size,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size.min(u32::MAX as u64) as u32,
        estimated_vram_bytes,
        estimated_bandwidth_gbs,
        unified_memory,
    }
}

/// True when `adapter` exposes cooperative matrices with the 16x16x16 f16-in / f32-accumulate configuration (NVIDIA
/// tensor cores via `VK_KHR_cooperative_matrix`; Apple simdgroup matrices are 8x8 and not used yet).
pub(crate) fn coopmat_adapter_supported(adapter: &wgpu::Adapter) -> bool {
    let f = adapter.features();
    if !f.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) || !f.contains(wgpu::Features::SHADER_F16) {
        return false;
    }
    adapter.cooperative_matrix_properties().iter().any(|p| {
        p.m_size == 16
            && p.n_size == 16
            && p.k_size == 16
            && p.ab_type == wgpu::CooperativeScalarType::F16
            && p.cr_type == wgpu::CooperativeScalarType::F32
            && !p.saturating_accumulation
    })
}

/// Create a compute shader module. Bounds checks stay on, but wgpu 29's `force_loop_bounding` is off: it wraps every
/// loop of every shader in an iteration counter, which cost 40% of prefill (Gemma-4 Q8_0 pp512 906 -> 546 tok/s on an
/// RTX A5000) and 4% of decode against wgpu 24. All shaders here are static, in-crate WGSL whose loops are bounded by
/// construction, so the guard against infinite loops buys nothing. `TLLM_WGPU_LOOP_BOUNDING=1` turns it back on.
pub(crate) fn create_module(device: &wgpu::Device, desc: wgpu::ShaderModuleDescriptor<'_>) -> wgpu::ShaderModule {
    let mut checks = wgpu::ShaderRuntimeChecks::checked();
    static BOUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*BOUND.get_or_init(|| std::env::var_os("TLLM_WGPU_LOOP_BOUNDING").is_some_and(|v| v != "0")) {
        checks.force_loop_bounding = false;
    }
    // SAFETY: only `force_loop_bounding` is relaxed, and the caller's shaders contain no unbounded loops.
    unsafe { device.create_shader_module_trusted(desc, checks) }
}

#[cfg(test)]
thread_local! {
    static NO_COOPMAT_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test hook: run `f` (which opens devices on this thread) with the tensor-core GEMM off, without touching the
/// process-wide `TLLM_WGPU_NO_COOPMAT` that parallel tests share.
#[cfg(test)]
pub(crate) fn without_coopmat<R>(f: impl FnOnce() -> R) -> R {
    let prev = NO_COOPMAT_HERE.with(|c| c.replace(true));
    let r = f();
    NO_COOPMAT_HERE.with(|c| c.set(prev));
    r
}

#[cfg(test)]
fn coopmat_off_on_this_thread() -> bool {
    NO_COOPMAT_HERE.with(|c| c.get())
}

#[cfg(not(test))]
fn coopmat_off_on_this_thread() -> bool {
    false
}

/// Allocator block sizes for the device. wgpu-hal 29 sub-allocates Vulkan/DX12 buffers from 128-256 MiB blocks
/// (`MemoryHints::Performance`), and a ~150 MiB weight chunk that does not fit the rest of a block starts a new one,
/// wasting up to 40% of VRAM (Qwen3-Coder-Next on a 24 GB card ran out at ~15 GiB of weights). Weight buffers are
/// large and long-lived, so blocks of 4-16 MiB make everything above 16 MiB a dedicated, exactly sized allocation.
/// `TLLM_WGPU_MEMHINT=performance|usage` restores the stock hints.
fn device_memory_hints() -> wgpu::MemoryHints {
    match std::env::var("TLLM_WGPU_MEMHINT").as_deref() {
        Ok("performance") => wgpu::MemoryHints::Performance,
        Ok("usage") => wgpu::MemoryHints::MemoryUsage,
        _ => wgpu::MemoryHints::Manual { suballocated_device_memory_block_size: (4 << 20)..(16 << 20) },
    }
}

/// True when `device` was opened with cooperative-matrix + f16 support (see [`open_device`]).
pub(crate) fn coopmat_enabled(device: &wgpu::Device) -> bool {
    let f = device.features();
    f.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        && f.contains(wgpu::Features::SHADER_F16)
        && f.contains(wgpu::Features::SUBGROUP)
}

fn new_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = hardware_backends();
    wgpu::Instance::new(desc)
}

/// Enumerate all available hardware GPU/iGPU adapters across Metal, Vulkan, and DX12.
///
/// Gracefully returns an empty `Vec` on headless servers without a graphics/compute driver
/// and never panics.
pub fn probe_adapters() -> Vec<WgpuAdapterInfo> {
    let result = std::panic::catch_unwind(|| {
        let instance = new_instance();
        pollster::block_on(instance.enumerate_adapters(hardware_backends()))
            .into_iter()
            .enumerate()
            .map(|(idx, adapter)| adapter_to_info(idx, &adapter))
            .filter(WgpuAdapterInfo::is_hardware_gpu)
            .collect::<Vec<_>>()
    });
    result.unwrap_or_default()
}

/// Choose the best adapter index from a probed list, honoring `prefer_idx` when valid.
///
/// Ranking priority:
/// 1. Apple Metal unified GPU or Discrete GPU (highest estimated bandwidth / VRAM wins)
/// 2. Integrated GPU
/// 3. Virtual / Other hardware GPU
pub fn select_best_adapter(adapters: &[WgpuAdapterInfo], prefer_idx: Option<usize>) -> Option<usize> {
    if let Some(pref) = prefer_idx {
        if let Some(found) = adapters.iter().find(|a| a.index == pref && a.is_hardware_gpu()) {
            return Some(found.index);
        }
        if let Some(found) = adapters.get(pref).filter(|a| a.is_hardware_gpu()) {
            return Some(found.index);
        }
    }
    adapters
        .iter()
        .filter(|a| a.is_hardware_gpu())
        .max_by(|a, b| {
            let tier = |x: &WgpuAdapterInfo| -> u8 {
                if x.vendor == GpuVendor::Apple && x.backend == WgpuBackendKind::Metal {
                    4
                } else if x.device_type == WgpuDeviceKind::DiscreteGpu {
                    3
                } else if x.device_type == WgpuDeviceKind::IntegratedGpu {
                    2
                } else {
                    1
                }
            };
            tier(a)
                .cmp(&tier(b))
                .then_with(|| a.estimated_bandwidth_gbs.total_cmp(&b.estimated_bandwidth_gbs))
                .then_with(|| a.estimated_vram_bytes.cmp(&b.estimated_vram_bytes))
        })
        .map(|a| a.index)
}

/// Compute safe `wgpu::Limits` tailored for Apple Silicon Metal, AMD Radeon Vulkan/DX12, and
/// tighter Intel Arc / Iris Xe / Lunar Lake iGPU drivers so `request_device` never fails on
/// mismatched alignment, binding size, or workgroup limits.
pub(crate) fn compute_device_limits(adapter_limits: &wgpu::Limits) -> wgpu::Limits {
    let base = wgpu::Limits::downlevel_defaults();
    let max_binding =
        adapter_limits.max_storage_buffer_binding_size.min(adapter_limits.max_buffer_size.min(u32::MAX as u64));
    wgpu::Limits {
        max_buffer_size: adapter_limits.max_buffer_size,
        max_storage_buffer_binding_size: max_binding,
        // Resident-graph kernels bind up to 8 storage buffers (ShortConv: 5, DeltaNet: 6+).
        // Downlevel defaults allow only 4, so ask for what the adapter really has (Metal: 31).
        max_storage_buffers_per_shader_stage: adapter_limits
            .max_storage_buffers_per_shader_stage
            .min(16)
            .max(base.max_storage_buffers_per_shader_stage.min(adapter_limits.max_storage_buffers_per_shader_stage)),
        max_uniform_buffers_per_shader_stage: base
            .max_uniform_buffers_per_shader_stage
            .max(1)
            .min(adapter_limits.max_uniform_buffers_per_shader_stage),
        max_bind_groups: base.max_bind_groups.min(adapter_limits.max_bind_groups),
        max_compute_workgroup_storage_size: adapter_limits.max_compute_workgroup_storage_size,
        max_compute_invocations_per_workgroup: adapter_limits.max_compute_invocations_per_workgroup,
        max_compute_workgroup_size_x: adapter_limits.max_compute_workgroup_size_x,
        max_compute_workgroup_size_y: adapter_limits.max_compute_workgroup_size_y,
        max_compute_workgroup_size_z: adapter_limits.max_compute_workgroup_size_z,
        max_compute_workgroups_per_dimension: adapter_limits.max_compute_workgroups_per_dimension.max(1),
        min_uniform_buffer_offset_alignment: base
            .min_uniform_buffer_offset_alignment
            .max(adapter_limits.min_uniform_buffer_offset_alignment),
        min_storage_buffer_offset_alignment: base
            .min_storage_buffer_offset_alignment
            .max(adapter_limits.min_storage_buffer_offset_alignment),
        ..base
    }
}

/// Open the device the engine itself would pick (honours `TLLM_WGPU_GPU_INDEX`). For examples / benches, so they
/// never fall back to an arbitrary default adapter.
pub fn open_bench_device() -> Result<(WgpuAdapterInfo, wgpu::Device, wgpu::Queue)> {
    open_device(None)
}

/// Open a `wgpu::Device` + `wgpu::Queue` for the selected hardware adapter.
pub fn open_device(prefer_gpu_idx: Option<usize>) -> Result<(WgpuAdapterInfo, wgpu::Device, wgpu::Queue)> {
    crate::gpu_decode::BG_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let instance = new_instance();
    let raw_adapters = pollster::block_on(instance.enumerate_adapters(hardware_backends()));
    let infos: Vec<WgpuAdapterInfo> = raw_adapters
        .iter()
        .enumerate()
        .map(|(idx, a)| adapter_to_info(idx, a))
        .filter(WgpuAdapterInfo::is_hardware_gpu)
        .collect();

    // `TLLM_WGPU_GPU_INDEX` picks an adapter by enumeration index when the caller did not (several identical GPUs).
    let prefer_gpu_idx =
        prefer_gpu_idx.or_else(|| std::env::var("TLLM_WGPU_GPU_INDEX").ok().and_then(|v| v.trim().parse().ok()));
    let chosen_idx =
        select_best_adapter(&infos, prefer_gpu_idx).context("no hardware Metal/Vulkan/DX12 GPU adapter available")?;
    let adapter = raw_adapters.into_iter().nth(chosen_idx).context("selected adapter index out of range")?;
    let info = adapter_to_info(chosen_idx, &adapter);

    let adapter_limits = adapter.limits();
    let limits = compute_device_limits(&adapter_limits);

    // Subgroup reductions (`subgroupAdd`) drive the fast decode matvec kernels; optional, the
    // tree-reduction kernels are the fallback when the adapter (or the opt-out env var) lacks them.
    let mut required_features = wgpu::Features::empty();
    if adapter.features().contains(wgpu::Features::SUBGROUP)
        && !std::env::var_os("TLLM_WGPU_NO_SUBGROUP").is_some_and(|v| v != "0")
    {
        required_features |= wgpu::Features::SUBGROUP;
    }
    // Host-visible storage buffers: the host expert tier of split MoE layers on discrete GPUs (`host_tier`).
    if adapter.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) && crate::host_tier::enabled() {
        required_features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
    }
    // Per-dispatch GPU timing for `TLLM_WGPU_PROFILE=kernels` (pass-boundary timestamps; Apple GPUs support only these).
    if crate::profile::kernels_enabled() {
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        } else {
            eprintln!("tllm-profile: adapter has no TIMESTAMP_QUERY; per-kernel GPU timing unavailable");
        }
    }

    // Tensor-core GEMM (`coop_gemm`): needs cooperative matrices with f16 inputs (16x16x16) plus f16 shared memory.
    let mut experimental = wgpu::ExperimentalFeatures::disabled();
    if required_features.contains(wgpu::Features::SUBGROUP)
        && coopmat_adapter_supported(&adapter)
        && !std::env::var_os("TLLM_WGPU_NO_COOPMAT").is_some_and(|v| v != "0")
        && !coopmat_off_on_this_thread()
    {
        required_features |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX | wgpu::Features::SHADER_F16;
        // SAFETY: opting in to wgpu's experimental cooperative-matrix path; the kernels using it are parity-tested
        // against CPU dequant matmul and fall back to the FMA tile GEMM when the feature is absent.
        experimental = unsafe { wgpu::ExperimentalFeatures::enabled() };
    }
    let desc = wgpu::DeviceDescriptor {
        label: Some("tllm-wgpu-compute"),
        required_features,
        required_limits: limits,
        memory_hints: device_memory_hints(),
        experimental_features: experimental,
        trace: wgpu::Trace::Off,
    };
    // Discrete Vulkan GPUs with a host expert tier: same device (incl. the cooperative-matrix features above) plus
    // `VK_EXT_external_memory_host`, so the tier's banks can be the mapped model file itself (`host_import`).
    let tier_device = if required_features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) {
        crate::host_import::open_device(&adapter, &desc)
    } else {
        None
    };
    let (device, queue) = match tier_device {
        Some(dq) => dq,
        None => pollster::block_on(adapter.request_device(&desc))
            .with_context(|| format!("failed to open wgpu device '{}'", info.name))?,
    };

    Ok((info, device, queue))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CI's lavapipe job sets `TLLM_WGPU_REQUIRE_ADAPTER=1`: the GPU tests skip silently when no
    /// adapter is found, so there this must fail instead of reporting a green run that tested nothing.
    #[test]
    fn adapter_present_when_required() {
        if std::env::var_os("TLLM_WGPU_REQUIRE_ADAPTER").is_some_and(|v| v != "0") {
            assert!(!probe_adapters().is_empty(), "TLLM_WGPU_REQUIRE_ADAPTER is set but no GPU adapter was found");
        }
    }

    #[test]
    fn vendor_pci_classification() {
        assert_eq!(GpuVendor::classify(0x106B, "Apple M4 Max"), GpuVendor::Apple);
        assert_eq!(GpuVendor::classify(0x1002, "AMD Radeon RX 9070 XT"), GpuVendor::Amd);
        assert_eq!(GpuVendor::classify(0x8086, "Intel(R) Arc(TM) B580 Graphics"), GpuVendor::Intel);
        assert_eq!(GpuVendor::classify(0x10DE, "NVIDIA GeForce RTX 4090"), GpuVendor::Nvidia);
        // Heuristic fallback when vendor ID is 0.
        assert_eq!(GpuVendor::classify(0, "Apple M3 Pro"), GpuVendor::Apple);
        assert_eq!(GpuVendor::classify(0, "Radeon 8060S Graphics"), GpuVendor::Amd);
        assert_eq!(GpuVendor::classify(0, "Intel Arc 140V"), GpuVendor::Intel);
        assert_eq!(GpuVendor::classify(0x1234, "Mystery GPU"), GpuVendor::Other(0x1234));
    }

    #[test]
    fn apple_silicon_m1_to_m5_bandwidth_table() {
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M1"), 68.25);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M1 Max"), 400.0);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M2 Ultra"), 800.0);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M3 Pro"), 150.0);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M4 Max"), 546.0);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M4 Ultra"), 819.0);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M5"), 153.6);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M5 Max"), 614.0);
        assert_eq!(apple_silicon_bandwidth_gbs("Apple M5 Ultra"), 1024.0);
    }

    #[test]
    fn amd_and_intel_bandwidth_and_vram() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(estimate_bandwidth_gbs(GpuVendor::Amd, "AMD Radeon RX 9070 XT", WgpuDeviceKind::DiscreteGpu), 640.0);
        assert_eq!(
            estimate_bandwidth_gbs(GpuVendor::Amd, "AMD Radeon 8060S (Strix Halo)", WgpuDeviceKind::IntegratedGpu),
            256.0
        );
        assert_eq!(estimate_bandwidth_gbs(GpuVendor::Intel, "Intel Arc B580", WgpuDeviceKind::DiscreteGpu), 456.0);
        let (vram_b580, unified_b580) =
            estimate_vram_bytes(GpuVendor::Intel, "Intel Arc B580", WgpuDeviceKind::DiscreteGpu, 4 * GIB);
        assert_eq!(vram_b580, 12 * GIB);
        assert!(!unified_b580);

        let (vram_m4, unified_m4) =
            estimate_vram_bytes(GpuVendor::Apple, "Apple M4 Max", WgpuDeviceKind::IntegratedGpu, 48 * GIB);
        assert_eq!(vram_m4, 48 * GIB);
        assert!(unified_m4);

        // Intel Mac integrated GPU reporting ~1.5 GiB must not be over-clamped to 2 GiB.
        let one_half_gib = GIB + GIB / 2;
        let (vram_uhd, unified_uhd) = estimate_vram_bytes(
            GpuVendor::Intel,
            "Intel(R) UHD Graphics 630",
            WgpuDeviceKind::IntegratedGpu,
            one_half_gib,
        );
        assert_eq!(vram_uhd, one_half_gib);
        assert!(unified_uhd);

        // Intel Mac AMD Radeon Pro discrete GPU uses sane discrete VRAM budget.
        let (vram_pro, unified_pro) =
            estimate_vram_bytes(GpuVendor::Amd, "AMD Radeon Pro 5500M", WgpuDeviceKind::DiscreteGpu, 4 * GIB);
        assert_eq!(vram_pro, 4 * GIB);
        assert!(!unified_pro);
        let (vram_w6800x, unified_w6800x) =
            estimate_vram_bytes(GpuVendor::Amd, "AMD Radeon Pro W6800X", WgpuDeviceKind::DiscreteGpu, 4 * GIB);
        assert_eq!(vram_w6800x, 32 * GIB);
        assert!(!unified_w6800x);
    }

    #[test]
    fn intel_macos_selects_amd_discrete_over_intel_igpu_and_apple_metal_wins() {
        let mk = |index, name: &str, vendor, backend, device_type, bw, vram| WgpuAdapterInfo {
            index,
            name: name.to_string(),
            vendor,
            vendor_id: 0,
            device_id: 0,
            backend,
            device_type,
            driver: String::new(),
            driver_info: String::new(),
            max_buffer_size: vram,
            max_storage_buffer_binding_size: 1 << 30,
            estimated_vram_bytes: vram,
            estimated_bandwidth_gbs: bw,
            unified_memory: vendor == GpuVendor::Apple || device_type == WgpuDeviceKind::IntegratedGpu,
        };
        let intel_mac = vec![
            mk(
                0,
                "Intel(R) UHD Graphics 630",
                GpuVendor::Intel,
                WgpuBackendKind::Metal,
                WgpuDeviceKind::IntegratedGpu,
                80.0,
                1536 << 20,
            ),
            mk(
                1,
                "AMD Radeon Pro 5500M",
                GpuVendor::Amd,
                WgpuBackendKind::Metal,
                WgpuDeviceKind::DiscreteGpu,
                448.0,
                4 << 30,
            ),
        ];
        assert_eq!(select_best_adapter(&intel_mac, None), Some(1));

        let apple_mac = vec![
            mk(
                0,
                "Apple M4 Pro",
                GpuVendor::Apple,
                WgpuBackendKind::Metal,
                WgpuDeviceKind::IntegratedGpu,
                273.0,
                18 << 30,
            ),
            mk(
                1,
                "Virtual GPU",
                GpuVendor::Other(0),
                WgpuBackendKind::Metal,
                WgpuDeviceKind::VirtualGpu,
                50.0,
                2 << 30,
            ),
        ];
        assert_eq!(select_best_adapter(&apple_mac, None), Some(0));
    }

    #[test]
    fn best_adapter_selection_prefers_discrete_and_apple() {
        let mk = |index, name: &str, vendor, backend, device_type, bw, vram| WgpuAdapterInfo {
            index,
            name: name.to_string(),
            vendor,
            vendor_id: 0,
            device_id: 0,
            backend,
            device_type,
            driver: String::new(),
            driver_info: String::new(),
            max_buffer_size: vram,
            max_storage_buffer_binding_size: 1 << 30,
            estimated_vram_bytes: vram,
            estimated_bandwidth_gbs: bw,
            unified_memory: device_type == WgpuDeviceKind::IntegratedGpu,
        };
        let list = vec![
            mk(0, "llvmpipe", GpuVendor::Other(0), WgpuBackendKind::Vulkan, WgpuDeviceKind::Cpu, 10.0, 2 << 30),
            mk(
                1,
                "Intel Iris Xe",
                GpuVendor::Intel,
                WgpuBackendKind::Vulkan,
                WgpuDeviceKind::IntegratedGpu,
                68.0,
                4 << 30,
            ),
            mk(
                2,
                "AMD Radeon RX 7900 XTX",
                GpuVendor::Amd,
                WgpuBackendKind::Vulkan,
                WgpuDeviceKind::DiscreteGpu,
                960.0,
                24 << 30,
            ),
        ];
        assert_eq!(select_best_adapter(&list, None), Some(2));
        assert_eq!(select_best_adapter(&list, Some(1)), Some(1));
        // Software rasterizer is never selected even if preferred (unless a developer opted in via
        // `TLLM_WGPU_ALLOW_SOFTWARE`, which this assertion must not depend on).
        if std::env::var_os("TLLM_WGPU_ALLOW_SOFTWARE").is_none() {
            assert!(!list[0].is_hardware_gpu());
            assert_eq!(select_best_adapter(&list, Some(0)), Some(2));
        }
    }

    #[test]
    fn compute_device_limits_handles_apple_amd_and_tight_intel_igpu() {
        // 1. Apple M1 Metal (6 GiB max_buffer_size, 4 GiB-1 binding, 1024 threads/wg).
        let apple_m1 = wgpu::Limits {
            max_buffer_size: 6 * (1u64 << 30),
            max_storage_buffer_binding_size: u32::MAX as u64,
            max_compute_workgroup_size_x: 1024,
            max_compute_invocations_per_workgroup: 1024,
            max_compute_workgroups_per_dimension: 65_535,
            ..Default::default()
        };
        let req = compute_device_limits(&apple_m1);
        assert!(req.check_limits(&apple_m1), "Apple M1 limits check failed");

        // 2. Tight Intel Iris Xe / Lunar Lake iGPU (128 MiB binding limit, smaller buffer, 256 alignment).
        let mut intel_igpu = wgpu::Limits::downlevel_defaults();
        intel_igpu.max_buffer_size = 2 * (1u64 << 30);
        intel_igpu.max_storage_buffer_binding_size = 128 * (1u64 << 20);
        intel_igpu.max_compute_workgroup_size_x = 256;
        intel_igpu.max_compute_invocations_per_workgroup = 256;
        intel_igpu.max_compute_workgroups_per_dimension = 65_535;
        intel_igpu.min_storage_buffer_offset_alignment = 512;
        intel_igpu.min_uniform_buffer_offset_alignment = 512;
        let req_intel = compute_device_limits(&intel_igpu);
        assert!(req_intel.check_limits(&intel_igpu), "Intel iGPU limits check failed");
        assert_eq!(req_intel.min_storage_buffer_offset_alignment, 512);
        assert_eq!(req_intel.min_uniform_buffer_offset_alignment, 512);
        assert_eq!(req_intel.max_storage_buffer_binding_size, 128 * (1u64 << 20));

        // 3. Odd driver reporting binding size > max_buffer_size must be clamped safely.
        let mut odd_amd = wgpu::Limits::downlevel_defaults();
        odd_amd.max_buffer_size = 256 * (1u64 << 20);
        odd_amd.max_storage_buffer_binding_size = 1024 * (1u64 << 20);
        let req_amd = compute_device_limits(&odd_amd);
        assert_eq!(req_amd.max_storage_buffer_binding_size, 256 * (1u64 << 20));
        assert!(req_amd.check_limits(&odd_amd), "AMD clamped binding limits check failed");
    }

    #[test]
    fn probe_adapters_never_panics() {
        let adapters = probe_adapters();
        eprintln!("probe_adapters() found {} hardware adapter(s): {adapters:#?}", adapters.len());
        for a in &adapters {
            assert!(a.is_hardware_gpu());
            assert!(a.estimated_vram_bytes > 0);
            assert!(a.estimated_bandwidth_gbs > 0.0);
        }
    }
}
