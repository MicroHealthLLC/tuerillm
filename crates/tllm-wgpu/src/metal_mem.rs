//! Apple-Silicon unified-memory handling for GPU-tier weights (macOS only; every other OS, and any failure,
//! takes the ordinary `create_buffer_init` copy path).
//!
//! Ported from llama.cpp (`ggml_metal_buffer_map`: `newBufferWithBytesNoCopy` over the mmapped model),
//! colibri (`backend_metal.mm`: no-copy over 16 KiB-aligned slabs), Strata (`runtime.cpp`, `stream.cpp`:
//! `mlock` the expert arena so macOS cannot compress/page it while the GPU idles), and Magnitude
//! (`magnitudedev/magnitude`, Apache-2.0, `inference/seismic/backends/metal/src/device.rs`: `MTLResidencySet`
//! with a 100 ms background `requestResidency()` renewer thread to prevent macOS ~1 s mid-session re-wire stalls).
//!
//! * A tensor whose bytes start on a host page boundary inside the GGUF mmap is wrapped *in place* as a
//!   shared-storage `MTLBuffer` (no second copy of the weights). Tensors whose offset is not page aligned
//!   cannot be bound at an offset by the shared kernels, so they are copied once into a page-aligned
//!   anonymous slab that is wrapped no-copy instead (shared storage, wire-able). Models written with
//!   `general.alignment = 16384` get the true in-place path for every tensor.
//! * Everything wrapped is `mlock`ed, up to a cap of the GPU budget, so the pages stay resident.
//! * On macOS devices supporting `MTLResidencySet` (macOS 15+ Apple Silicon), wired weight buffers also
//!   join a per-device `MTLResidencySet` whose `requestResidency()` is renewed every 100 ms by a background
//!   thread so macOS does not un-wire them mid-session under WindowServer/IOGPU memory pressure. On Intel
//!   Macs (`MTLIGAccelDevice`) or older macOS without `MTLResidencySet`, residency-set tracking gracefully
//!   falls back to a no-op (`mlock` only).
//! * Expert banks that the VRAM arena rewrites at run time are never wrapped over the (read-only) mmap;
//!   they get a writable anonymous slab.
//!
//! `TLLM_WGPU_NO_METAL_NOCOPY=1` disables all of it.

use std::sync::atomic::{AtomicU64, Ordering};

/// Where the bytes handed to [`upload_weight`] live.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Backing {
    /// Borrowed from the GGUF mmap (read-only, outlives the buffer): may be wrapped in place.
    Mmap,
    /// Anything else (heap copy, or a bank the arena rewrites): always staged through an owned slab.
    Owned,
}

/// Bytes handled by the Apple path since `configure`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalMemStats {
    /// Weight bytes wrapped in place over the GGUF mmap (no copy at all).
    pub no_copy_bytes: u64,
    /// Weight bytes copied once into page-aligned shared slabs.
    pub slab_bytes: u64,
    /// Bytes `mlock`ed (counts against the GPU-budget cap).
    pub wired_bytes: u64,
}

static CAP: AtomicU64 = AtomicU64::new(0);
static NO_COPY: AtomicU64 = AtomicU64::new(0);
static SLAB: AtomicU64 = AtomicU64::new(0);
static WIRED: AtomicU64 = AtomicU64::new(0);

/// Reset the counters and set the wiring cap (the GPU memory budget). Call once per model load
/// before creating `FileViews` or uploading weights.
pub(crate) fn configure(cap_bytes: u64) {
    CAP.store(cap_bytes, Ordering::Relaxed);
    NO_COPY.store(0, Ordering::Relaxed);
    SLAB.store(0, Ordering::Relaxed);
    WIRED.store(0, Ordering::Relaxed);
    #[cfg(target_os = "macos")]
    mac::clear_residency();
}

/// Update the wiring cap without dropping already-registered `MTLBuffer` handles (e.g. `FileViews`).
pub(crate) fn set_cap(cap_bytes: u64) {
    CAP.store(cap_bytes, Ordering::Relaxed);
}

/// Counters for the engine report (`None` when this OS has no Apple path).
pub fn stats() -> Option<MetalMemStats> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    Some(MetalMemStats {
        no_copy_bytes: NO_COPY.load(Ordering::Relaxed),
        slab_bytes: SLAB.load(Ordering::Relaxed),
        wired_bytes: WIRED.load(Ordering::Relaxed),
    })
}

/// Metal's `recommendedMaxWorkingSetSize` for `device`: how many bytes the GPU may keep resident before macOS
/// starts evicting its allocations (about 2/3 of RAM below 36 GiB). `None` off Apple / on other backends.
#[cfg(not(target_os = "macos"))]
pub(crate) fn recommended_working_set(_device: &wgpu::Device) -> Option<u64> {
    None
}

/// See the non-macOS stub.
#[cfg(target_os = "macos")]
pub(crate) fn recommended_working_set(device: &wgpu::Device) -> Option<u64> {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
    let raw = mac::raw_device(device)?;
    Some(objc2_metal::MTLDevice::recommendedMaxWorkingSetSize(&*raw) as u64).filter(|&v| v > 0)
}

/// Extract the retained `MTLBuffer` created by [`wrap_mmap_range`] or [`upload_weight`] for `buf`.
///
/// Returns `None` if `buf` was created via the fallback `wgpu` copy path or another backend.
#[cfg(target_os = "macos")]
pub(crate) fn raw_buffer(
    buf: &wgpu::Buffer,
) -> Option<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>> {
    mac::lookup_raw(buf)
}

/// Allocate a unified-memory `MTLBuffer` (`MTLResourceOptions::StorageModeShared`) of at least
/// `len` bytes (clamped to 16 bytes so Metal never returns `nil`).
#[cfg(target_os = "macos")]
pub(crate) fn alloc_shared(
    device: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>,
    len: usize,
    label: &str,
) -> anyhow::Result<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>> {
    mac::alloc_shared(device, len, label)
}

/// Whether [`wrap_mmap_range`] can work on `device` (Metal on macOS, not disabled by `TLLM_WGPU_NO_METAL_NOCOPY`).
#[cfg(not(target_os = "macos"))]
pub(crate) fn no_copy_available(_device: &wgpu::Device) -> bool {
    false
}

/// See the macOS version; never available elsewhere.
#[cfg(not(target_os = "macos"))]
pub(crate) fn wrap_mmap_range(
    _device: &wgpu::Device,
    _ptr: *const u8,
    _len: usize,
    _label: &str,
) -> Option<wgpu::Buffer> {
    None
}

/// Whether [`wrap_mmap_range`] can work on `device` (Metal on macOS, not disabled by `TLLM_WGPU_NO_METAL_NOCOPY`).
#[cfg(target_os = "macos")]
pub(crate) fn no_copy_available(device: &wgpu::Device) -> bool {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
    !mac::disabled() && unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.is_some()
}

/// Wrap `[ptr, ptr + len)` (host-page aligned, `len` a page multiple, read-only file mapping) as one
/// shared-storage `MTLBuffer` without copying or wiring it: llama.cpp `ggml_backend_metal_buffer_from_ptr`
/// (`newBufferWithBytesNoCopy`, deallocator `nil` because the mmap outlives the buffer).
#[cfg(target_os = "macos")]
pub(crate) fn wrap_mmap_range(device: &wgpu::Device, ptr: *const u8, len: usize, label: &str) -> Option<wgpu::Buffer> {
    mac::wrap_mmap_range(device, ptr, len, label)
}

/// Upload `bytes` (padded to 4) as a storage buffer: no-copy / wired on Apple Silicon, plain copy elsewhere.
#[cfg(not(target_os = "macos"))]
pub(crate) fn upload_weight(device: &wgpu::Device, label: &str, bytes: &[u8], _backing: Backing) -> wgpu::Buffer {
    crate::shaders::upload_packed_weight(device, label, bytes)
}

/// Upload `bytes` (padded to 4) as a storage buffer: no-copy / wired on Apple Silicon, plain copy elsewhere.
#[cfg(target_os = "macos")]
pub(crate) fn upload_weight(device: &wgpu::Device, label: &str, bytes: &[u8], backing: Backing) -> wgpu::Buffer {
    match mac::try_wrap(device, label, bytes, backing) {
        Some(b) => b,
        None => crate::shaders::upload_packed_weight(device, label, bytes),
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::{Backing, CAP, NO_COPY, SLAB, WIRED};
    use block2::RcBlock;
    use objc2::rc::{autoreleasepool, Retained};
    use objc2::runtime::{AnyClass, NSObjectProtocol, ProtocolObject};
    // `MTLResidencySet` and `MTLResidencySetDescriptor` are enabled on Apple targets through
    // feature unification with `wgpu-hal`'s `metal` backend dependency on `objc2-metal 0.3.2`.
    use objc2_metal::{
        MTLBuffer, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor, MTLResource, MTLResourceOptions,
    };
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    /// Adapted from `magnitudedev/magnitude` (Apache-2.0),
    /// `inference/seismic/backends/metal/src/device.rs`.
    ///
    /// macOS lets a residency set's explicit `requestResidency()` lapse about 1 s
    /// after its last request, leaving allocations wired only opportunistically
    /// through queue attachment. Under display / WindowServer memory contention
    /// near `iogpu.wired_limit_mb` (macOS 27, #318), an un-renewed residency set
    /// can be un-wired mid-session, forcing a ~1 s synchronous re-wire stall on
    /// the next GPU command buffer. Renewing ten times inside that second keeps
    /// allocations explicitly wired through every gap; stopping wakes the renewer
    /// at once, so the interval adds no latency to an unload or exit.
    const RESIDENCY_RENEWAL: Duration = Duration::from_millis(100);

    /// Per-device residency tracking (Apache-2.0, ported from `magnitudedev/magnitude`).
    ///
    /// Uses an `MTLResidencySet` plus a 100 ms background renewer thread when the
    /// device and OS support it; degrades to a no-op on Intel Macs (`MTLIGAccelDevice`)
    /// or older macOS versions without `MTLResidencySet`.
    enum Residency {
        Set(Arc<SetResidency>),
        Unsupported,
    }

    struct SetResidency {
        state: Mutex<SetState>,
        stop: Condvar,
    }

    struct SetState {
        set: Retained<ProtocolObject<dyn MTLResidencySet>>,
        renewer: Option<JoinHandle<()>>,
        generation: u64,
    }

    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
    // The residency set is accessed only while holding `SetResidency::state`.
    unsafe impl Send for SetState {}

    impl SetState {
        /// The set changed: commit it, and request its residency again.
        fn changed(&mut self) {
            autoreleasepool(|_| self.set.commit());
            self.request();
        }

        /// Request the set's residency where it holds anything.
        fn request(&mut self) {
            autoreleasepool(|_| {
                if self.set.allocationCount() > 0 {
                    self.set.requestResidency();
                }
            });
        }
    }

    impl SetResidency {
        /// Renews residency every [`RESIDENCY_RENEWAL`] until `generation` is
        /// stopped. The initial request was already made synchronously by
        /// [`Residency::add`], so the first wait precedes the first background renewal.
        fn renew(&self, generation: u64) {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut next = Instant::now() + RESIDENCY_RENEWAL;
            while state.generation == generation {
                let now = Instant::now();
                if now < next {
                    let (guard, _) = self.stop.wait_timeout(state, next - now).unwrap_or_else(|e| e.into_inner());
                    state = guard;
                    continue;
                }
                let active = autoreleasepool(|_| {
                    if state.set.allocationCount() > 0 {
                        state.set.requestResidency();
                        true
                    } else {
                        false
                    }
                });
                if !active {
                    state.renewer = None;
                    break;
                }
                next = Instant::now() + RESIDENCY_RENEWAL;
            }
        }
    }

    impl Residency {
        fn set(set: Retained<ProtocolObject<dyn MTLResidencySet>>) -> Arc<Self> {
            Arc::new(Self::Set(Arc::new(SetResidency {
                state: Mutex::new(SetState { set, renewer: None, generation: 0 }),
                stop: Condvar::new(),
            })))
        }

        fn unsupported() -> Arc<Self> {
            Arc::new(Self::Unsupported)
        }

        /// Keep `buffer` explicitly resident and ensure the 100 ms background renewer is running.
        fn add(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
            let Self::Set(set_residency) = self else { return };
            let mut state = set_residency.state.lock().unwrap_or_else(|e| e.into_inner());
            autoreleasepool(|_| state.set.addAllocation(ProtocolObject::from_ref(buffer)));
            state.changed();
            if state.renewer.is_none() {
                let sr = Arc::clone(set_residency);
                let generation = state.generation;
                match std::thread::Builder::new()
                    .name("metal-residency".to_string())
                    .spawn(move || sr.renew(generation))
                {
                    Ok(renewer) => state.renewer = Some(renewer),
                    Err(err) => {
                        tracing::warn!(
                            %err,
                            "metal: could not start residency renewer thread; continuing without periodic renewal"
                        );
                    }
                }
            }
        }

        /// Remove all allocations from the residency set, commit, release residency,
        /// and stop/join the background renewer thread immediately.
        fn clear(&self) {
            let Self::Set(set_residency) = self else { return };
            let renewer = {
                let mut state = set_residency.state.lock().unwrap_or_else(|e| e.into_inner());
                autoreleasepool(|_| {
                    if state.set.allocationCount() > 0 {
                        state.set.removeAllAllocations();
                        state.set.commit();
                        state.set.endResidency();
                    }
                });
                state.generation = state.generation.wrapping_add(1);
                state.renewer.take()
            };
            if let Some(renewer) = renewer {
                set_residency.stop.notify_all();
                let _ = renewer.join();
            }
        }
    }

    fn registry() -> &'static Mutex<HashMap<u64, Arc<Residency>>> {
        static REG: OnceLock<Mutex<HashMap<u64, Arc<Residency>>>> = OnceLock::new();
        REG.get_or_init(|| Mutex::new(HashMap::new()))
    }

    struct SendMtlBuffer(Retained<ProtocolObject<dyn MTLBuffer>>);

    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory raw buffer retention
    // Retained `MTLBuffer` handles are immutable references to GPU-shared allocations; Metal command
    // encoding synchronizes access across threads.
    unsafe impl Send for SendMtlBuffer {}
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory raw buffer retention
    unsafe impl Sync for SendMtlBuffer {}

    fn raw_buffers() -> &'static Mutex<HashMap<wgpu::Buffer, SendMtlBuffer>> {
        static MAP: OnceLock<Mutex<HashMap<wgpu::Buffer, SendMtlBuffer>>> = OnceLock::new();
        MAP.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(super) fn register_raw(buf: &wgpu::Buffer, raw: Retained<ProtocolObject<dyn MTLBuffer>>) {
        let mut map = raw_buffers().lock().unwrap_or_else(|e| e.into_inner());
        map.insert(buf.clone(), SendMtlBuffer(raw));
    }

    pub(super) fn lookup_raw(buf: &wgpu::Buffer) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let map = raw_buffers().lock().unwrap_or_else(|e| e.into_inner());
        map.get(buf).map(|b| b.0.clone())
    }

    pub(super) fn alloc_shared(
        device: &ProtocolObject<dyn MTLDevice>,
        len: usize,
        label: &str,
    ) -> anyhow::Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let bytes = len.max(16);
        autoreleasepool(|_| {
            let raw = device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| anyhow::anyhow!("metal: newBufferWithLength({bytes}) returned nil for '{label}'"))?;
            raw.setLabel(Some(&objc2_foundation::NSString::from_str(label)));
            Ok(raw)
        })
    }

    /// Drop all allocations from every active residency set, clear retained raw buffer sidecars,
    /// and stop renewal threads. Called from [`super::configure`] at each model load so previous
    /// weights do not stay pinned.
    pub(super) fn clear_residency() {
        raw_buffers().lock().unwrap_or_else(|e| e.into_inner()).clear();
        let sets: Vec<Arc<Residency>> = {
            let map = registry().lock().unwrap_or_else(|e| e.into_inner());
            map.values().cloned().collect()
        };
        for residency in sets {
            residency.clear();
        }
    }

    /// Try to create a Metal residency set on `device`. Returns `None` where the
    /// runtime lacks `MTLResidencySetDescriptor` (older macOS), the device does not
    /// implement `newResidencySetWithDescriptor:error:`, or the driver refuses
    /// creation (e.g. Intel Mac `MTLIGAccelDevice`).
    fn try_new_residency_set(
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Option<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        autoreleasepool(|_| {
            if AnyClass::get(c"MTLResidencySetDescriptor").is_none() {
                return None;
            }
            if !device.respondsToSelector(objc2::sel!(newResidencySetWithDescriptor:error:)) {
                return None;
            }
            let desc = MTLResidencySetDescriptor::new();
            desc.setLabel(Some(&objc2_foundation::NSString::from_str("tllm-wgpu-weights")));
            let set = match device.newResidencySetWithDescriptor_error(&desc) {
                Ok(set) => set,
                Err(err) => {
                    tracing::debug!(
                        err = %err.localizedDescription(),
                        "metal: newResidencySetWithDescriptor refused"
                    );
                    return None;
                }
            };
            if !set.respondsToSelector(objc2::sel!(requestResidency))
                || !set.respondsToSelector(objc2::sel!(commit))
                || !set.respondsToSelector(objc2::sel!(addAllocation:))
                || !set.respondsToSelector(objc2::sel!(removeAllAllocations))
                || !set.respondsToSelector(objc2::sel!(allocationCount))
                || !set.respondsToSelector(objc2::sel!(endResidency))
            {
                return None;
            }
            Some(set)
        })
    }

    fn residency_for(raw_dev: &ProtocolObject<dyn MTLDevice>) -> Arc<Residency> {
        let id = raw_dev.registryID();
        {
            let map = registry().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&id) {
                return Arc::clone(existing);
            }
        }
        // Probe outside the registry lock so Metal calls never hold the global map mutex.
        let created = match try_new_residency_set(raw_dev) {
            Some(set) => Residency::set(set),
            None => {
                tracing::info!(
                    registry_id = id,
                    "metal: MTLResidencySet unavailable; continuing with mlock-only residency fallback"
                );
                Residency::unsupported()
            }
        };
        let mut map = registry().lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(map.entry(id).or_insert(created))
    }

    /// Metal requires no-copy ranges to be host-page aligned; never go below 16 KiB (Apple Silicon).
    fn page() -> usize {
        static P: OnceLock<usize> = OnceLock::new();
        *P.get_or_init(|| {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
            let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            (p.max(0) as usize).max(16 * 1024)
        })
    }

    /// The raw `MTLDevice` behind `device` (`None` on other backends).
    pub(super) fn raw_device(device: &wgpu::Device) -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }?;
        Some(hal.raw_device().clone())
    }

    pub(super) fn disabled() -> bool {
        static D: OnceLock<bool> = OnceLock::new();
        *D.get_or_init(|| std::env::var_os("TLLM_WGPU_NO_METAL_NOCOPY").is_some())
    }

    /// `mlock` `[ptr, ptr+len)` if it fits under the cap. Returns whether the range is now wired.
    fn wire(ptr: *const c_void, len: usize, label: &str) -> bool {
        let cap = CAP.load(Ordering::Relaxed);
        let len64 = len as u64;
        // Reserve first so concurrent uploads cannot jointly overshoot the cap.
        let mut cur = WIRED.load(Ordering::Relaxed);
        loop {
            if cur.saturating_add(len64) > cap {
                tracing::debug!(label, len, cap, "metal: wiring cap reached, leaving range unlocked");
                return false;
            }
            match WIRED.compare_exchange(cur, cur + len64, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(c) => cur = c,
            }
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
        if unsafe { libc::mlock(ptr, len) } == 0 {
            true
        } else {
            WIRED.fetch_sub(len64, Ordering::Relaxed);
            tracing::warn!(label, len, err = %std::io::Error::last_os_error(), "metal: mlock failed; range stays pageable");
            false
        }
    }

    pub(super) fn wrap_mmap_range(
        device: &wgpu::Device,
        ptr: *const u8,
        len: usize,
        label: &str,
    ) -> Option<wgpu::Buffer> {
        if len == 0 || (ptr as usize) % page() != 0 || len % page() != 0 {
            return None;
        }
        let raw_dev = raw_device(device)?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
        let raw = unsafe {
            raw_dev.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(ptr as *mut c_void)?,
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }?;
        raw.setLabel(Some(&objc2_foundation::NSString::from_str(label)));
        let raw_keep = raw.clone();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
        let hal = unsafe { wgpu::hal::metal::Device::buffer_from_raw(raw, len as u64) };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
        let buf = unsafe {
            device.create_buffer_from_hal::<wgpu::hal::api::Metal>(
                hal,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: len as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        register_raw(&buf, raw_keep);
        NO_COPY.fetch_add(len as u64, Ordering::Relaxed);
        Some(buf)
    }

    pub(super) fn try_wrap(device: &wgpu::Device, label: &str, bytes: &[u8], backing: Backing) -> Option<wgpu::Buffer> {
        if disabled() || bytes.is_empty() {
            return None;
        }
        let page = page();
        let padded = bytes.len().div_ceil(4) * 4;
        let map_len = bytes.len().div_ceil(page) * page;
        let in_place = backing == Backing::Mmap && (bytes.as_ptr() as usize) % page == 0;

        let raw_dev = raw_device(device)?;

        // Page-aligned base pointer of the memory to wrap.
        let base: *mut c_void = if in_place {
            bytes.as_ptr() as *mut c_void
        } else {
            // The shared kernels bind whole buffers, so the tensor must start at the buffer start: stage it.
            // An unwired slab gains nothing over the ordinary copy path, so respect the cap up front.
            if WIRED.load(Ordering::Relaxed).saturating_add(map_len as u64) > CAP.load(Ordering::Relaxed) {
                return None;
            }
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                return None;
            }
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len()) };
            p
        };

        let wired = wire(base, map_len, label);
        let dealloc = (!in_place).then(|| {
            RcBlock::new(move |p: NonNull<c_void>, l: usize| unsafe {
                if wired {
                    libc::munlock(p.as_ptr(), l);
                    WIRED.fetch_sub(l as u64, Ordering::Relaxed);
                }
                libc::munmap(p.as_ptr(), l);
            })
        });
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
        let raw = NonNull::new(base).and_then(|nn| unsafe {
            raw_dev.newBufferWithBytesNoCopy_length_options_deallocator(
                nn,
                map_len,
                MTLResourceOptions::StorageModeShared,
                dealloc.as_deref(),
            )
        });
        let Some(raw) = raw else {
            // Metal refused the range: undo and let the caller copy. (A slab's dealloc block is not
            // invoked for a null buffer, so release it here.)
            if wired {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
                unsafe { libc::munlock(base, map_len) };
                WIRED.fetch_sub(map_len as u64, Ordering::Relaxed);
            }
            if !in_place {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
                unsafe { libc::munmap(base, map_len) };
            }
            return None;
        };
        raw.setLabel(Some(&objc2_foundation::NSString::from_str(label)));
        if wired {
            residency_for(&raw_dev).add(&raw);
        }
        let raw_keep = raw.clone();
        // The hal buffer reports the 4-byte padded tensor size; the MTLBuffer itself spans whole pages.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
        let hal = unsafe { wgpu::hal::metal::Device::buffer_from_raw(raw, padded as u64) };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for Apple Silicon unified-memory zero-copy buffer mapping
        let buf = unsafe {
            device.create_buffer_from_hal::<wgpu::hal::api::Metal>(
                hal,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: padded as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        register_raw(&buf, raw_keep);
        if in_place {
            NO_COPY.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        } else {
            SLAB.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        }
        Some(buf)
    }
}
