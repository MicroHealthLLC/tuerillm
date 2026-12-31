//! Apple-Silicon unified-memory handling for GPU-tier weights (macOS only; every other OS, and any failure,
//! takes the ordinary `create_buffer_init` copy path).
//!
//! Ported from llama.cpp (`ggml_metal_buffer_map`: `newBufferWithBytesNoCopy` over the mmapped model),
//! colibri (`backend_metal.mm`: no-copy over 16 KiB-aligned slabs) and Strata (`runtime.cpp`, `stream.cpp`:
//! `mlock` the expert arena so macOS cannot compress/page it while the GPU idles).
//!
//! * A tensor whose bytes start on a host page boundary inside the GGUF mmap is wrapped *in place* as a
//!   shared-storage `MTLBuffer` (no second copy of the weights). Tensors whose offset is not page aligned
//!   cannot be bound at an offset by the shared kernels, so they are copied once into a page-aligned
//!   anonymous slab that is wrapped no-copy instead (shared storage, wire-able). Models written with
//!   `general.alignment = 16384` get the true in-place path for every tensor.
//! * Everything wrapped is `mlock`ed, up to a cap of the GPU budget, so the pages stay resident.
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

/// Reset the counters and set the wiring cap (the GPU memory budget). Call once per model load.
pub(crate) fn configure(cap_bytes: u64) {
    CAP.store(cap_bytes, Ordering::Relaxed);
    NO_COPY.store(0, Ordering::Relaxed);
    SLAB.store(0, Ordering::Relaxed);
    WIRED.store(0, Ordering::Relaxed);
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
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLBuffer, MTLDevice, MTLResource, MTLResourceOptions};
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::atomic::Ordering;
    use std::sync::OnceLock;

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
        if in_place {
            NO_COPY.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        } else {
            SLAB.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        }
        Some(buf)
    }
}
