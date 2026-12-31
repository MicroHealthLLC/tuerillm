//! Zero-copy import of the memory-mapped GGUF as host-visible storage buffers (`VK_EXT_external_memory_host`),
//! the way llama.cpp's Vulkan backend wraps host buffers. The host expert tier ([`crate::host_tier`]) reads missed
//! experts in place over PCIe, so its banks can simply *be* the page-cache pages of the model file: no second
//! copy of ~45 GB in pinned RAM, no minutes of page-faulting and `memcpy` into write-combined memory at load.
//!
//! wgpu cannot import host memory itself, so on Vulkan the device is created through wgpu-hal with the extension
//! enabled ([`open_device`]) and a buffer is bound to the imported allocation ([`import`]). Everything falls back
//! to the copying path when the adapter lacks the extension or the driver refuses the pointer.

#[cfg(not(target_vendor = "apple"))]
mod vk {
    use ash::ext::external_memory_host as ext;
    use ash::vk;
    use wgpu::hal::api::Vulkan;

    /// Why an import step fell back (printed with `TLLM_TIER_TRACE=1`).
    fn trace(what: &str, err: impl std::fmt::Debug) {
        if std::env::var_os("TLLM_TIER_TRACE").is_some() {
            eprintln!("host_import: {what}: {err:?}");
        }
    }

    /// `TLLM_HOST_IMPORT=0` disables the import (and the custom device creation it needs).
    pub(crate) fn enabled() -> bool {
        !std::env::var("TLLM_HOST_IMPORT").is_ok_and(|v| v == "0")
    }

    /// Open the Vulkan device with `VK_EXT_external_memory_host` enabled. `None` when the adapter is not Vulkan,
    /// lacks the extension, or device creation fails (the caller then takes the stock `request_device`).
    pub(crate) fn open_device(
        adapter: &wgpu::Adapter,
        desc: &wgpu::DeviceDescriptor<'_>,
    ) -> Option<(wgpu::Device, wgpu::Queue)> {
        if !enabled() {
            return None;
        }
        // SAFETY: the raw device is created from this adapter with the extensions and features wgpu-hal itself
        // asks for (mirrors `wgpu_hal::vulkan::Adapter::open`) plus one extension that only adds entry points.
        let open = unsafe {
            adapter.as_hal::<Vulkan, _, _>(|a| {
                let a = a?;
                let inst = a.shared_instance().raw_instance();
                let have = inst.enumerate_device_extension_properties(a.raw_physical_device()).ok()?;
                if !have.iter().any(|p| p.extension_name_as_c_str().is_ok_and(|n| n == ext::NAME)) {
                    trace("device lacks VK_EXT_external_memory_host", "");
                    return None;
                }
                let mut exts = a.required_device_extensions(desc.required_features);
                exts.push(ext::NAME);
                let mut phd = a.physical_device_features(&exts, desc.required_features);
                let family = vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0]);
                let fams = [family];
                let ptrs: Vec<_> = exts.iter().map(|s| s.as_ptr()).collect();
                let pre = vk::DeviceCreateInfo::default().queue_create_infos(&fams).enabled_extension_names(&ptrs);
                let info = phd.add_to_device_create(pre);
                let raw = inst
                    .create_device(a.raw_physical_device(), &info, None)
                    .inspect_err(|e| trace("vkCreateDevice", e))
                    .ok()?;
                a.device_from_raw(raw, None, &exts, desc.required_features, &desc.memory_hints, 0, 0)
                    .inspect_err(|e| trace("device_from_raw", e))
                    .ok()
            })
        }?;
        // SAFETY: `open` was just created from this adapter with the features in `desc`.
        unsafe { adapter.create_device_from_hal::<Vulkan>(open, desc, None) }
            .inspect_err(|e| trace("create_device_from_hal", e))
            .ok()
    }

    /// `minImportedHostPointerAlignment` of the device, `None` when the extension is not enabled.
    pub(crate) fn align(device: &wgpu::Device) -> Option<usize> {
        // SAFETY: read-only queries through the hal device.
        unsafe {
            device.as_hal::<Vulkan, _, _>(|d| {
                let d = d?;
                if !d.enabled_device_extensions().contains(&ext::NAME) {
                    trace("extension not enabled on this device", "");
                    return None;
                }
                let inst = d.shared_instance().raw_instance();
                let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
                inst.get_physical_device_properties2(d.raw_physical_device(), &mut p2);
                Some(hp.min_imported_host_pointer_alignment as usize)
            })
        }
    }

    /// A storage buffer over `len` bytes at `ptr` (both multiples of [`align`]) of host memory. The pages stay
    /// owned by the caller and must outlive the buffer and the device. The `VkDeviceMemory` is leaked on purpose:
    /// wgpu frees only the `VkBuffer`, and the import lives as long as the device.
    pub(crate) fn import(device: &wgpu::Device, ptr: *const u8, len: usize) -> Option<wgpu::Buffer> {
        // SAFETY: raw Vulkan calls on the device's own handles; every failure path releases what it created.
        let hal = unsafe {
            device.as_hal::<Vulkan, _, _>(|d| {
                let d = d?;
                let raw = d.raw_device();
                let inst = d.shared_instance().raw_instance();
                let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
                let hf = ext::Device::new(inst, raw);
                let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
                if (hf.fp().get_memory_host_pointer_properties_ext)(hf.device(), handle, ptr.cast(), &mut hp)
                    != vk::Result::SUCCESS
                {
                    trace("vkGetMemoryHostPointerPropertiesEXT", ptr);
                    return None;
                }
                let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
                let bi = vk::BufferCreateInfo::default()
                    .size(len as u64)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .push_next(&mut ebi);
                let buf = raw.create_buffer(&bi, None).ok()?;
                let req = raw.get_buffer_memory_requirements(buf);
                let mem_props = inst.get_physical_device_memory_properties(d.raw_physical_device());
                let bits = hp.memory_type_bits & req.memory_type_bits;
                // Host-visible types first, then whatever else the pointer allows.
                let mut cand: Vec<u32> = (0..mem_props.memory_type_count).filter(|&i| bits & (1 << i) != 0).collect();
                cand.sort_by_key(|&i| {
                    !mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                });
                let mut mem = None;
                for ty in cand {
                    let mut imp =
                        vk::ImportMemoryHostPointerInfoEXT::default().handle_type(handle).host_pointer(ptr as *mut _);
                    let ai = vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size.max(len as u64))
                        .memory_type_index(ty)
                        .push_next(&mut imp);
                    match raw.allocate_memory(&ai, None) {
                        Ok(m) => {
                            mem = Some(m);
                            break;
                        }
                        Err(e) => trace(&format!("vkAllocateMemory (import) type {ty} len {len}"), e),
                    }
                }
                let Some(mem) = mem else {
                    raw.destroy_buffer(buf, None);
                    return None;
                };
                if raw.bind_buffer_memory(buf, mem, 0).is_err() {
                    raw.destroy_buffer(buf, None);
                    raw.free_memory(mem, None);
                    return None;
                }
                Some(wgpu::hal::vulkan::Device::buffer_from_raw(buf))
            })
        }?;
        let desc = wgpu::BufferDescriptor {
            label: Some("host-import"),
            size: len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        };
        // SAFETY: `hal` is a live buffer of this device whose memory the caller keeps alive.
        Some(unsafe { device.create_buffer_from_hal::<Vulkan>(hal, &desc) })
    }
}

#[cfg(not(target_vendor = "apple"))]
pub(crate) use vk::{align, import, open_device};

#[cfg(target_vendor = "apple")]
pub(crate) fn open_device(
    _adapter: &wgpu::Adapter,
    _desc: &wgpu::DeviceDescriptor<'_>,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    None
}
#[cfg(target_vendor = "apple")]
pub(crate) fn align(_device: &wgpu::Device) -> Option<usize> {
    None
}
#[cfg(target_vendor = "apple")]
pub(crate) fn import(_device: &wgpu::Device, _ptr: *const u8, _len: usize) -> Option<wgpu::Buffer> {
    None
}

/// Developer hook for `examples/import_probe`: import `len` bytes at `ptr` and say whether the driver accepted them.
#[doc(hidden)]
pub fn probe_import(device: &wgpu::Device, ptr: *const u8, len: usize) -> bool {
    import(device, ptr, len).is_some()
}

/// Developer hook: `minImportedHostPointerAlignment` of the device, if the extension is enabled.
#[doc(hidden)]
pub fn probe_align(device: &wgpu::Device) -> Option<usize> {
    align(device)
}

/// Host-to-VRAM weight upload through two reusable imported staging buffers.
///
/// `create_buffer_init` makes wgpu allocate a fresh pinned staging buffer per weight, and on NVIDIA filling it costs
/// minutes of system time for a 22 GiB model. Here the bytes are copied into one of two anonymous-RAM staging
/// buffers imported once ([`import`]) and moved with `copy_buffer_to_buffer`, the copy of one piece overlapping
/// the `memcpy` of the next. `TLLM_STAGED_UPLOAD=0` turns it off.
#[cfg(not(target_vendor = "apple"))]
pub(crate) mod staged {
    use std::cell::RefCell;

    const PIECE: usize = 128 << 20;
    /// Weights smaller than this keep the plain path (the staging round trip is not worth it).
    const MIN_BYTES: usize = 4 << 20;

    struct Slot {
        buf: wgpu::Buffer,
        mem: memmap2::MmapMut,
        pending: Option<wgpu::SubmissionIndex>,
    }

    struct Staging {
        device: wgpu::Device,
        queue: wgpu::Queue,
        slots: Vec<Slot>,
        next: usize,
    }

    thread_local! {
        static STAGING: RefCell<Option<Staging>> = const { RefCell::new(None) };
    }

    /// While alive, [`upload`] on this thread goes through the staging buffers; dropping it waits for the copies.
    pub(crate) struct Guard;

    impl Guard {
        pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
            if !super::vk::enabled() || std::env::var("TLLM_STAGED_UPLOAD").is_ok_and(|v| v == "0") {
                return None;
            }
            let align = super::align(device)?;
            let size = PIECE.div_ceil(align) * align;
            let mut slots = Vec::new();
            for _ in 0..2 {
                let mem = memmap2::MmapMut::map_anon(size).ok()?;
                let buf = super::import(device, mem.as_ptr(), size)?;
                slots.push(Slot { buf, mem, pending: None });
            }
            let st = Staging { device: device.clone(), queue: queue.clone(), slots, next: 0 };
            STAGING.with(|s| *s.borrow_mut() = Some(st));
            Some(Guard)
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if let Some(st) = STAGING.with(|s| s.borrow_mut().take()) {
                let _ = st.device.poll(wgpu::Maintain::Wait);
            }
        }
    }

    /// A STORAGE | COPY_DST buffer holding `bytes` zero-padded to a multiple of 4, or `None` when no staging is
    /// active on this thread (or the weight is small).
    pub(crate) fn upload(device: &wgpu::Device, label: &str, bytes: &[u8]) -> Option<wgpu::Buffer> {
        if bytes.len() < MIN_BYTES {
            return None;
        }
        STAGING.with(|cell| {
            let mut guard = cell.borrow_mut();
            let st = guard.as_mut()?;
            let padded = bytes.len().div_ceil(4) * 4;
            let dst = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: padded as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut off = 0usize;
            while off < padded {
                let n = PIECE.min(padded - off);
                let i = st.next;
                st.next = (st.next + 1) % st.slots.len();
                if let Some(idx) = st.slots[i].pending.take() {
                    let _ = st.device.poll(wgpu::Maintain::WaitForSubmissionIndex(idx));
                }
                let real = n.min(bytes.len().saturating_sub(off));
                let slot = &mut st.slots[i];
                slot.mem[..real].copy_from_slice(&bytes[off..off + real]);
                slot.mem[real..n].fill(0);
                let mut enc = st.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&slot.buf, 0, &dst, off as u64, n as u64);
                slot.pending = Some(st.queue.submit(Some(enc.finish())));
                off += n;
            }
            Some(dst)
        })
    }
}

#[cfg(target_vendor = "apple")]
pub(crate) mod staged {
    pub(crate) struct Guard;
    impl Guard {
        pub(crate) fn new(_device: &wgpu::Device, _queue: &wgpu::Queue) -> Option<Self> {
            None
        }
    }
    pub(crate) fn upload(_device: &wgpu::Device, _label: &str, _bytes: &[u8]) -> Option<wgpu::Buffer> {
        None
    }
}
