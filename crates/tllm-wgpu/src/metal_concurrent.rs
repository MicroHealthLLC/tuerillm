//! Native `objc2-metal` concurrent compute encoder and safe-math MSL compilation helpers (macOS only).
//!
//! Adapted from Magnitude (`magnitudedev/magnitude`, Apache-2.0):
//! * `inference/seismic/backends/metal/src/direct.rs:546-630` (`GroupedState`): keeps a single
//!   [`MTLDispatchType::Concurrent`] compute encoder open across an entire command buffer and
//!   separates dependent layer groups with `memoryBarrierWithScope(MTLBarrierScope::Buffers)`
//!   instead of ending and reopening a `Serial` encoder at every dispatch boundary.
//!   `wgpu-hal-29.0.4/src/metal/command.rs` always opens a `Serial` `computeCommandEncoder()` and
//!   always compiles MSL with `fastMathEnabled = true`; on Apple Silicon (e.g. M2 Ultra), serial
//!   pass teardown across ~500–840 dispatches stalls throughput while fast-math overflows `tanh` /
//!   `exp` / `rsqrt` to `NaN`.
//! * `inference/seismic/backends/metal/src/profile.rs:522-545`: compiles MSL with
//!   `MTLMathMode::Safe` + `MTLMathFloatingPointFunctions::Precise` on macOS 15+, falling back to
//!   `setFastMathEnabled(false)` on older macOS releases.
//! * `inference/seismic/native-library/metal/packets.h:136-143`: [`METAL_BYTE_FLOATS_MSL`] exact
//!   byte-to-float unpacking primitive using the `| 0x64006400u` `half2` exponent trick.

use std::ffi::c_void;
use std::ptr::NonNull;

use anyhow::{anyhow, bail, Result};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::{sel, Message};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLDispatchType,
    MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode, MTLSize,
};

/// Exact byte-to-float MSL helper from Magnitude (`native-library/metal/packets.h:136-143`,
/// Apache-2.0).
///
/// Alternate bytes are placed into the low mantissa bits of a `half2` with exponent `1024.0h`
/// (`0x6400`), then one `half2` subtraction removes `offset`.
pub const METAL_BYTE_FLOATS_MSL: &str = r#"// The four bytes of `word` as exact floats, less `offset - 1024`: alternate
// bytes become the low mantissa bits of a half2 whose exponent makes each
// lane 1024 + byte, and one half subtraction removes `offset`.
inline float4 byte_floats(uint word, half offset) {
    half2 even = as_type<half2>((word & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    half2 odd = as_type<half2>(((word >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    return float4(even.x, odd.x, even.y, odd.y);
}
inline float4 unsigned_bytes(uint word) { return byte_floats(word, 1024.0h); }
"#;

/// Counters recorded by a [`ConcurrentEncoder`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConcurrentStats {
    /// Dispatches encoded via the helper methods on [`ConcurrentEncoder`].
    pub dispatches: usize,
    /// Groups encoded via [`ConcurrentEncoder::dispatch_group`] /
    /// [`ConcurrentEncoder::dispatch_group_with_indirect`].
    pub groups: usize,
    /// `MTLBarrierScope::Buffers` barriers emitted inside the concurrent encoder.
    pub barriers: usize,
}

/// Run `f` inside a fresh Objective-C autorelease pool so transient Metal objects are drained
/// promptly rather than accumulating across decode steps.
#[inline]
pub fn pooled<R>(f: impl FnOnce() -> R) -> R {
    autoreleasepool(|_pool| f())
}

/// Extract the underlying `MTLDevice` behind a `wgpu::Device`, or `None` for non-Metal backends.
pub fn raw_device(device: &wgpu::Device) -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for concurrent compute encoding
    let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }?;
    Some(hal.raw_device().clone())
}

/// Extract the underlying `MTLCommandQueue` behind a `wgpu::Queue`, or `None` for non-Metal backends.
pub fn raw_queue(queue: &wgpu::Queue) -> Option<Retained<ProtocolObject<dyn MTLCommandQueue>>> {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal HAL FFI for concurrent compute encoding
    let hal = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }?;
    Some(hal.as_raw().retain())
}

/// Create a dedicated `MTLCommandQueue` on `device`.
pub fn new_command_queue(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<Retained<ProtocolObject<dyn MTLCommandQueue>>> {
    pooled(|| device.newCommandQueue().ok_or_else(|| anyhow!("metal: MTLDevice::newCommandQueue returned nil")))
}

/// Compile MSL `source` with fast-math disabled so `tanh`, `exp`, and `rsqrt` cannot overflow to
/// `NaN` or lose ordering guarantees under aggressive reassociation.
///
/// On macOS 15+, selects `MTLMathMode::Safe` and `MTLMathFloatingPointFunctions::Precise`
/// (Magnitude `profile.rs:522-545`). On older macOS releases lacking those selectors, falls back
/// to `setFastMathEnabled(false)`.
pub fn compile_safe_msl_library(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    pooled(|| {
        let options = MTLCompileOptions::new();
        if options.respondsToSelector(sel!(setMathMode:))
            && options.respondsToSelector(sel!(setMathFloatingPointFunctions:))
        {
            options.setMathMode(MTLMathMode::Safe);
            options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        } else {
            #[allow(deprecated)]
            options.setFastMathEnabled(false);
        }
        let ns_source = NSString::from_str(source);
        device
            .newLibraryWithSource_options_error(&ns_source, Some(&options))
            .map_err(|err| anyhow!("metal: MSL compilation failed: {}", err.localizedDescription()))
    })
}

/// Compile MSL `source` with fast-math enabled so pure linear GEMV/MMA kernels can use AGX FMA
/// contraction and dot-product scheduling.
///
/// Only pass pure linear multiply-add kernels (never `tanh`, `exp`, `rsqrt`, `softcap`, or
/// `gelu_tanh_f32`) to this helper; nonlinear kernels must use [`compile_safe_msl_library`].
pub fn compile_fast_msl_library(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    pooled(|| {
        let options = MTLCompileOptions::new();
        if options.respondsToSelector(sel!(setMathMode:))
            && options.respondsToSelector(sel!(setMathFloatingPointFunctions:))
        {
            options.setMathMode(MTLMathMode::Fast);
            options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
        } else {
            #[allow(deprecated)]
            options.setFastMathEnabled(true);
        }
        let ns_source = NSString::from_str(source);
        device
            .newLibraryWithSource_options_error(&ns_source, Some(&options))
            .map_err(|err| anyhow!("metal: fast-math MSL compilation failed: {}", err.localizedDescription()))
    })
}

/// Build an `MTLComputePipelineState` for kernel function `entry` from a compiled `library`.
pub fn create_compute_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    entry: &str,
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    pooled(|| {
        let ns_entry = NSString::from_str(entry);
        let func = library
            .newFunctionWithName(&ns_entry)
            .ok_or_else(|| anyhow!("metal: kernel function '{entry}' not found in MTLLibrary"))?;
        device.newComputePipelineStateWithFunction_error(&func).map_err(|err| {
            anyhow!("metal: failed to create compute pipeline '{entry}': {}", err.localizedDescription())
        })
    })
}

/// A single `MTLCommandBuffer` keeping one [`MTLDispatchType::Concurrent`] compute encoder open
/// across consecutive launch groups, separating dependent groups with
/// `memoryBarrierWithScope(MTLBarrierScope::Buffers)` instead of ending and reopening compute
/// encoders (Magnitude `direct.rs:546-630`, Apache-2.0).
///
/// Always keeps every encoder in the command buffer on one dispatch type (`Concurrent`) to avoid
/// the AGX driver crash observed when mixing `Serial` and `Concurrent` encoders around indirect
/// dispatches. If dropped before [`Self::end_and_commit`], [`Drop`] ends the open encoder safely.
pub struct ConcurrentEncoder {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    /// Whether at least one launch has been encoded since opening or since the last barrier.
    dirty: bool,
    /// Whether the next launch must be preceded by a buffer memory barrier.
    barrier_pending: bool,
    /// Whether a buffer memory barrier has already been issued in the current group before an
    /// indirect dispatch (AGX requires one barrier in a fresh concurrent encoder before
    /// `dispatchThreadgroupsWithIndirectBuffer`).
    indirect_barrier_done: bool,
    stats: ConcurrentStats,
}

impl ConcurrentEncoder {
    /// Open a command buffer on `queue` and immediately begin a single
    /// [`MTLDispatchType::Concurrent`] compute encoder.
    pub fn begin(queue: &ProtocolObject<dyn MTLCommandQueue>, label: Option<&str>) -> Result<Self> {
        pooled(|| {
            let command_buffer =
                queue.commandBuffer().ok_or_else(|| anyhow!("metal: MTLCommandQueue::commandBuffer returned nil"))?;
            let encoder = command_buffer
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .ok_or_else(|| anyhow!("metal: computeCommandEncoderWithDispatchType(Concurrent) returned nil"))?;
            if let Some(name) = label {
                let ns_label = NSString::from_str(name);
                MTLCommandBuffer::setLabel(&*command_buffer, Some(&ns_label));
                MTLCommandEncoder::setLabel(&*encoder, Some(&ns_label));
            }
            Ok(Self {
                command_buffer,
                encoder: Some(encoder),
                dirty: false,
                barrier_pending: false,
                indirect_barrier_done: false,
                stats: ConcurrentStats::default(),
            })
        })
    }

    /// Underlying `MTLCommandBuffer` owned by this encoder.
    #[inline]
    pub fn command_buffer(&self) -> &ProtocolObject<dyn MTLCommandBuffer> {
        &self.command_buffer
    }

    /// Counters for dispatches, groups, and barriers encoded so far.
    #[inline]
    pub fn stats(&self) -> ConcurrentStats {
        self.stats
    }

    /// Request a `MTLBarrierScope::Buffers` barrier before the next dispatch/group.
    ///
    /// Coalesced lazily (no-op if no dispatches have been encoded since the previous barrier).
    #[inline]
    pub fn barrier(&mut self) {
        if self.dirty {
            self.barrier_pending = true;
            self.indirect_barrier_done = false;
        }
    }

    /// Emit a `MTLBarrierScope::Buffers` barrier immediately if any prior dispatch is pending.
    pub fn flush_barrier_now(&mut self) {
        if self.dirty {
            if let Some(encoder) = self.encoder.as_ref() {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                self.stats.barriers += 1;
            }
            self.dirty = false;
            self.barrier_pending = false;
            self.indirect_barrier_done = true;
        }
    }

    /// Obtain the active concurrent compute encoder, lazily reopening it if ended and emitting a
    /// buffer memory barrier when `barrier_pending` is set or when an indirect dispatch runs in a
    /// group that has not yet seen a barrier (Magnitude `direct.rs:593-629`).
    pub fn encoder(&mut self, indirect: bool) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>> {
        if self.encoder.is_none() {
            let enc = self
                .command_buffer
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .ok_or_else(|| anyhow!("metal: failed to reopen concurrent compute encoder"))?;
            self.dirty = false;
            self.barrier_pending = false;
            self.indirect_barrier_done = false;
            self.encoder = Some(enc);
        }
        let Some(encoder) = self.encoder.as_ref() else {
            bail!("metal: concurrent compute encoder unexpectedly closed");
        };
        if self.barrier_pending || (indirect && !self.indirect_barrier_done) {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            self.barrier_pending = false;
            self.indirect_barrier_done = true;
            self.stats.barriers += 1;
        }
        self.dirty = true;
        Ok(&**encoder)
    }

    /// Execute `f` as one concurrent launch group: emits any pending buffer barrier before `f`
    /// runs, lets all dispatches encoded inside `f` overlap on the GPU, and schedules a lazy
    /// buffer barrier before the next group.
    pub fn dispatch_group<F, R>(&mut self, f: F) -> Result<R>
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>) -> Result<R>,
    {
        self.dispatch_group_inner(false, f)
    }

    /// Like [`Self::dispatch_group`], but also applies the AGX indirect-dispatch barrier rule so
    /// prior buffer writes are visible to `dispatchThreadgroupsWithIndirectBuffer` even in a
    /// freshly opened concurrent encoder.
    pub fn dispatch_group_with_indirect<F, R>(&mut self, f: F) -> Result<R>
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>) -> Result<R>,
    {
        self.dispatch_group_inner(true, f)
    }

    fn dispatch_group_inner<F, R>(&mut self, indirect: bool, f: F) -> Result<R>
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>) -> Result<R>,
    {
        let enc = self.encoder(indirect)?;
        let res = f(enc);
        if res.is_ok() {
            self.stats.groups += 1;
            self.barrier();
        }
        res
    }

    /// Encode a single threadgroup dispatch into the current concurrent group.
    ///
    /// Call [`Self::barrier`] between dependent stages; consecutive calls without a barrier may
    /// execute concurrently on the GPU.
    ///
    /// # Safety
    ///
    /// Caller must ensure every buffer in `buffers` outlives the committed command buffer and that
    /// buffer indices, offsets, and `push_bytes` match the pipeline's Metal argument slots.
    pub unsafe fn dispatch_threadgroups(
        &mut self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        push_bytes: Option<(&[u8], usize)>,
        threadgroups: (usize, usize, usize),
        threads_per_group: (usize, usize, usize),
    ) -> Result<()> {
        let enc = self.encoder(false)?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees Metal buffer/slot validity
        unsafe { bind_pipeline_and_args(enc, pipeline, buffers, push_bytes) };
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(threadgroups), mtl_size(threads_per_group));
        self.stats.dispatches += 1;
        Ok(())
    }

    /// Encode a single indirect threadgroup dispatch into the current concurrent group, ensuring
    /// the AGX pre-indirect buffer barrier rule is satisfied.
    ///
    /// # Safety
    ///
    /// Caller must ensure every buffer (including `indirect_buffer`) outlives the committed
    /// command buffer, `indirect_offset` is in bounds and properly aligned for
    /// `MTLDispatchThreadgroupsIndirectArguments`, and all bindings match the pipeline signature.
    pub unsafe fn dispatch_indirect(
        &mut self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        push_bytes: Option<(&[u8], usize)>,
        indirect_buffer: &ProtocolObject<dyn MTLBuffer>,
        indirect_offset: usize,
        threads_per_group: (usize, usize, usize),
    ) -> Result<()> {
        let enc = self.encoder(true)?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees Metal buffer/slot validity
        unsafe {
            bind_pipeline_and_args(enc, pipeline, buffers, push_bytes);
            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                indirect_buffer,
                indirect_offset,
                mtl_size(threads_per_group),
            );
        }
        self.stats.dispatches += 1;
        Ok(())
    }

    /// Copy `size` bytes between buffers on the GPU using a blit encoder on this command buffer.
    ///
    /// Ends the currently open concurrent compute encoder (if any); the next compute dispatch
    /// lazily reopens a fresh concurrent compute encoder.
    ///
    /// # Safety
    ///
    /// Caller must ensure `src`/`dst` outlive the committed command buffer and the byte ranges are
    /// in bounds.
    pub unsafe fn blit_copy(
        &mut self,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_offset: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_offset: usize,
        size: usize,
    ) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        self.end_encoding();
        pooled(|| {
            let blit = self
                .command_buffer
                .blitCommandEncoder()
                .ok_or_else(|| anyhow!("metal: MTLCommandBuffer::blitCommandEncoder returned nil"))?;
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees Metal buffer range validity
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    src, src_offset, dst, dst_offset, size,
                );
            }
            blit.endEncoding();
            Ok(())
        })
    }

    /// End the currently open compute encoder (if any) without committing the command buffer.
    pub fn end_encoding(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            pooled(|| encoder.endEncoding());
        }
        self.dirty = false;
        self.barrier_pending = false;
        self.indirect_barrier_done = false;
    }

    /// End the open concurrent compute encoder, commit the command buffer to its queue, and
    /// return it so the caller can wait later or overlap host work with GPU execution.
    pub fn end_and_commit(mut self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        self.end_encoding();
        pooled(|| self.command_buffer.commit());
        self.command_buffer.clone()
    }

    /// End the open concurrent compute encoder, commit, wait synchronously for completion, and
    /// return an error if Metal reports [`MTLCommandBufferStatus::Error`].
    pub fn end_commit_and_wait(self) -> Result<()> {
        let cb = self.end_and_commit();
        pooled(|| {
            cb.waitUntilCompleted();
            if cb.status() == MTLCommandBufferStatus::Error {
                let detail = cb
                    .error()
                    .map(|e| e.localizedDescription().to_string())
                    .unwrap_or_else(|| "unknown Metal command buffer error".to_owned());
                bail!("metal: concurrent command buffer failed: {detail}");
            }
            Ok(())
        })
    }
}

impl Drop for ConcurrentEncoder {
    fn drop(&mut self) {
        self.end_encoding();
    }
}

#[inline]
fn mtl_size((width, height, depth): (usize, usize, usize)) -> MTLSize {
    MTLSize { width, height, depth }
}

/// Bind a single buffer slot on a compute encoder.
///
/// # Safety
///
/// Caller must ensure `buf` outlives the committed command buffer and `offset`/`idx` are valid.
#[inline]
pub unsafe fn set_buffer(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    buf: &ProtocolObject<dyn MTLBuffer>,
    offset: usize,
    idx: usize,
) {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal compute encoder buffer binding
    unsafe { enc.setBuffer_offset_atIndex(Some(buf), offset, idx) };
}

/// Bind inline bytes (`<= 4 KiB`) on a compute encoder without allocating a uniform ring slot.
///
/// # Safety
///
/// Caller must ensure `idx` matches the kernel's constant buffer binding slot.
#[inline]
pub unsafe fn set_bytes<T: bytemuck::Pod>(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, value: &T, idx: usize) {
    let bytes = bytemuck::bytes_of(value);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — non-empty Pod struct pointer passed to setBytes
    let ptr = unsafe { NonNull::new_unchecked(bytes.as_ptr() as *mut c_void) };
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal compute encoder inline byte binding
    unsafe { enc.setBytes_length_atIndex(ptr, bytes.len(), idx) };
}

/// Read `len` `f32` values directly from a `StorageModeShared` Metal buffer.
///
/// # Safety
///
/// Caller must ensure `buf` uses shared/managed CPU-readable storage, no GPU work writing to this
/// range is in flight, and `len * 4 <= buf.length()`.
#[inline]
pub unsafe fn contents_f32(buf: &ProtocolObject<dyn MTLBuffer>, len: usize) -> &[f32] {
    let ptr = buf.contents().as_ptr() as *const f32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees StorageModeShared synchronization and bounds
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

/// Mutable view of `len` `f32` values in a `StorageModeShared` Metal buffer.
///
/// # Safety
///
/// Caller must ensure `buf` uses shared/managed CPU-writable storage, no GPU work accessing this
/// range is in flight, and `len * 4 <= buf.length()`.
#[inline]
pub unsafe fn contents_f32_mut(buf: &ProtocolObject<dyn MTLBuffer>, len: usize) -> &mut [f32] {
    let ptr = buf.contents().as_ptr() as *mut f32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — caller guarantees StorageModeShared synchronization and bounds
    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
}

/// Bind compute pipeline, buffer slots (`0..buffers.len()`), and optional inline bytes.
///
/// # Safety
///
/// Same preconditions as [`ConcurrentEncoder::dispatch_threadgroups`].
unsafe fn bind_pipeline_and_args(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
    push_bytes: Option<(&[u8], usize)>,
) {
    enc.setComputePipelineState(pipeline);
    for (idx, &(buf, offset)) in buffers.iter().enumerate() {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal compute encoder buffer binding
        unsafe { enc.setBuffer_offset_atIndex(Some(buf), offset, idx) };
    }
    if let Some((bytes, idx)) = push_bytes {
        if !bytes.is_empty() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — non-empty slice pointer passed to setBytes
            let ptr = unsafe { NonNull::new_unchecked(bytes.as_ptr() as *mut c_void) };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal compute encoder inline byte binding
            unsafe { enc.setBytes_length_atIndex(ptr, bytes.len(), idx) };
        }
    }
}
